// MoE picked FITQ 1.0 CUDA kernels.
#include <tessera/1/core>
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
    uint32_t stream_len = fitq_stream_bytes(code_id, n, k);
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

extern "C" __global__ void fitq_moe_gemm(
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
    __shared__ float smem[128];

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

    uint32_t stream_len = fitq_stream_bytes(code_id, n, k);
    const uint8_t* streams = w + off;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    uint64_t a_bytes = (uint64_t)rows * (uint64_t)k;
    uint64_t meta_off = (a_bytes + 15ull) & ~15ull;
    float amax = *reinterpret_cast<const float*>(prep + meta_off + (uint64_t)slot * 8ull);
    int32_t suma = *reinterpret_cast<const int32_t*>(prep + meta_off + (uint64_t)slot * 8ull + 4ull);
    const uint32_t* a_ptr = reinterpret_cast<const uint32_t*>(prep + (uint64_t)slot * (uint64_t)k);

    uint32_t tid = threadIdx.x;
    uint32_t row_group = tid >> 2;
    uint32_t lane4 = tid & 3u;
    uint32_t kt = k >> 4;
    uint32_t tw = fitq_tile_words(code_id);
    int32_t c256 = fitq_centre256(code_id);

    for (uint32_t lr = row_group; lr < ob; lr += 32u) {
        uint32_t r = out_base + lr;
        int32_t acc = 0;
        if (code_id == 7u) {
            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
                streams + (uint64_t)r * (uint64_t)k
            );
            uint32_t k4 = k >> 2;
            for (uint32_t j = lane4; j < k4; j += 4u) {
                acc = fitq_dp4a_su(a_ptr[j], w_row[j], acc);
            }
        } else {
            uint32_t ti = r >> 4;
            uint32_t tile_r = r & 15u;
            uint32_t step = (tile_r << 2) | lane4;
            const uint32_t* tile_row = reinterpret_cast<const uint32_t*>(streams)
                + (uint64_t)ti * (uint64_t)kt * (uint64_t)tw;
            for (uint32_t tj = 0u; tj < kt; tj++) {
                uint32_t q4 = fitq_decode_step(code_id, tile_row + (uint64_t)tj * (uint64_t)tw, step);
                uint32_t col4 = (tj << 2) | lane4;
                acc = fitq_dp4a_su(a_ptr[col4], q4, acc);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        if (lane4 == 0u) {
            float y_tilde = fitq_epilogue(acc, suma, amax, code_id, c256, unit, fitq_f16(s_row[r]));
            if (rot_out > 1u) {
                smem[lr] = y_tilde;
            } else {
                fitq_store_y(y, slot * n + r, y_tilde, y_bf16);
            }
        }
    }

    if (rot_out > 1u) {
        for (uint32_t sub = 0u; sub < ob; sub += rot_out) {
            fitq_hadamard(smem + sub, rot_out, tid, blockDim.x);
        }
        if (tid < ob) {
            uint32_t r = out_base + tid;
            float val = smem[tid] * fitq_sign(out_signs, r);
            fitq_store_y(y, slot * n + r, val, y_bf16);
        }
    }
}
