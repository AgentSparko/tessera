// MoE picked FITQ 1.0 CUDA kernels.
#include <tessera/1/core>
#include <tessera/1/trellis>
#include "fitq_decode.cuh"

#ifndef FITQ_SMEM
#define FITQ_SMEM 8224
#endif

extern "C" __global__ void fitq_moe_prep(
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint32_t* __restrict__ ids,
    uint8_t* __restrict__ prep,
    uint32_t rows,
    uint32_t k,
    uint32_t repeat,
    uint32_t first,
    uint32_t flags
) {
    uint32_t slot = blockIdx.x;
    if (slot >= rows) return;
    __shared__ float smem[FITQ_SMEM];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t experts = hdr[0];
    uint32_t n = hdr[1];
    uint32_t rot_in = hdr[3];

    uint32_t raw_id = ids[slot];
    if (raw_id < first || raw_id >= first + experts) return;
    uint32_t e = raw_id - first;

    const uint8_t* ent = w + 32u + (uint64_t)e * 16ull;
    uint64_t off = *reinterpret_cast<const uint64_t*>(ent);
    uint32_t code_id = *reinterpret_cast<const uint32_t*>(ent + 8);
    uint32_t stream_len = trellis::fitq::stream_bytes(code_id, n, k);
    const uint32_t* sign_in = reinterpret_cast<const uint32_t*>(w + off + stream_len + n * 2u);

    fitq_prep_row(
        x,
        slot / repeat,
        flags & FITQ_FLAG_X_BF16,
        k,
        rot_in,
        sign_in,
        prep,
        rows,
        slot,
        smem,
        threadIdx.x,
        blockDim.x
    );
}

extern "C" __global__ __launch_bounds__(FITQ_GEMM_THREADS) void fitq_moe_gemm(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    const uint32_t* __restrict__ ids,
    void* __restrict__ y,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t ob,
    uint32_t first,
    uint32_t flags
) {
    __shared__ float y_smem[128];
    __shared__ int32_t k_red[2][8][16];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t experts = hdr[0];
    uint32_t rot_in = hdr[3];
    uint32_t rot_out = hdr[4];

    uint32_t out_base = blockIdx.x * ob;
    uint32_t slot = blockIdx.y;
    if (out_base >= n || slot >= rows) return;

    uint32_t y_bf16 = flags & FITQ_FLAG_Y_BF16;
    uint32_t raw_id = ids[slot];
    if (raw_id < first || raw_id >= first + experts) {
        for (uint32_t lr = threadIdx.x; lr < ob; lr += blockDim.x) {
            fitq_store_y(y, slot * n + out_base + lr, 0.0f, y_bf16);
        }
        return;
    }
    uint32_t e = raw_id - first;
    const uint8_t* ent = w + 32u + (uint64_t)e * 16ull;
    uint64_t off = *reinterpret_cast<const uint64_t*>(ent);
    uint32_t code_id = *reinterpret_cast<const uint32_t*>(ent + 8);
    float unit = __uint_as_float(*reinterpret_cast<const uint32_t*>(ent + 12));

    uint32_t stream_len = trellis::fitq::stream_bytes(code_id, n, k);
    const uint8_t* streams = w + off;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    uint64_t a_bytes = (uint64_t)rows * (uint64_t)k;
    uint64_t meta_off = (a_bytes + 15ull) & ~15ull;

    uint32_t kt = k >> 4;
    switch (code_id) {
        case 0: fitq_packed_block<0, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 1: fitq_packed_block<1, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 2: fitq_packed_block<2, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 3: fitq_packed_block<3, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 4: fitq_packed_block<4, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 5: fitq_packed_block<5, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        case 6: fitq_packed_block<6, 1, false>(streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
        default: fitq_plain8_block<1, false>(streams, s_row, prep, meta_off, y, y_smem, nullptr, 0u, kt, slot, 1u, n, k, out_base, ob, rot_out, y_bf16); break;
    }

    if (rot_out > 1u) {
        fitq_rot_out_store(
            y_smem, out_signs, y, slot, 1u, n, out_base, ob, rot_out, y_bf16
        );
    }
}
