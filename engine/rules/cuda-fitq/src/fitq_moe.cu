// MoE picked FITQ 1.0 CUDA kernels.
#include <tessera/1/core>
#include <tessera/1/trellis>
#include "fitq_decode.cuh"
#include "fitq_mma.cuh"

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

extern "C" __global__ void fitq_moe_bin(
    const uint32_t* __restrict__ ids,
    uint32_t* __restrict__ bin,
    uint32_t rows,
    uint32_t experts,
    uint32_t first,
    uint32_t bm
) {
    uint32_t tid = threadIdx.x;
    uint32_t nt = blockDim.x;
    uint32_t nb = experts + 1u;
    uint32_t* counts = bin + 1u;
    uint32_t* offsets = counts + nb;
    uint32_t* slots = offsets + nb;
    uint32_t* tiles = slots + rows;

    for (uint32_t e = tid; e < nb; e += nt) {
        counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t s = tid; s < rows; s += nt) {
        uint32_t raw = ids[s];
        uint32_t b = (raw >= first && raw < first + experts) ? (raw - first) : experts;
        atomicAdd(counts + b, 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t t_idx = 0u;
        for (uint32_t b = 0u; b < nb; b++) {
            uint32_t c = counts[b];
            offsets[b] = off;
            counts[b] = off;
            for (uint32_t p = 0u; p < c; p += bm) {
                uint32_t cnt = c - p;
                if (cnt > bm) cnt = bm;
                tiles[t_idx * 3u + 0u] = b;
                tiles[t_idx * 3u + 1u] = off + p;
                tiles[t_idx * 3u + 2u] = cnt;
                t_idx++;
            }
            off += c;
        }
        bin[0] = t_idx;
    }
    __syncthreads();

    for (uint32_t s = tid; s < rows; s += nt) {
        uint32_t raw = ids[s];
        uint32_t b = (raw >= first && raw < first + experts) ? (raw - first) : experts;
        uint32_t pos = atomicAdd(counts + b, 1u);
        slots[pos] = s;
    }
}

#ifndef FITQ_MOE_NT
#define FITQ_MOE_NT 4
#endif
#ifndef FITQ_MOE_MIN_BLOCKS
#define FITQ_MOE_MIN_BLOCKS 3
#endif

extern "C" __global__ __launch_bounds__(FITQ_GEMM_THREADS, FITQ_MOE_MIN_BLOCKS) void fitq_moe_mma(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    const uint32_t* __restrict__ bin,
    void* __restrict__ y,
    uint32_t rows,
    uint32_t experts,
    uint32_t n,
    uint32_t k,
    uint32_t flags
) {
    __shared__ FitqMmaSmem<FITQ_MOE_NT> smem;

    uint32_t total_tiles = bin[0];
    uint32_t tile_idx = blockIdx.y;
    uint32_t out_base = blockIdx.x * 128u;
    if (tile_idx >= total_tiles || out_base >= n) return;

    uint32_t nb = experts + 1u;
    const uint32_t* slots = bin + 1u + 2u * nb;
    const uint32_t* tiles = slots + rows;
    uint32_t b = tiles[tile_idx * 3u + 0u];
    uint32_t slot_start = tiles[tile_idx * 3u + 1u];
    uint32_t slot_cnt = tiles[tile_idx * 3u + 2u];
    uint32_t y_bf16 = flags & FITQ_FLAG_Y_BF16;

    if (b >= experts) {
        if (threadIdx.x < 128u) {
            for (uint32_t i = 0u; i < slot_cnt; i++) {
                uint32_t s = slots[slot_start + i];
                fitq_store_y(y, s * n + out_base + threadIdx.x, 0.0f, y_bf16);
            }
        }
        return;
    }

    const uint8_t* ent = w + 32u + (uint64_t)b * 16ull;
    uint32_t code_id = *reinterpret_cast<const uint32_t*>(ent + 8u);
    const uint32_t* tile_slots = slots + slot_start;

    switch (code_id) {
        case 0: fitq_mma_block<0, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 1: fitq_mma_block<1, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 2: fitq_mma_block<2, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 3: fitq_mma_block<3, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 4: fitq_mma_block<4, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 5: fitq_mma_block<5, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        case 6: fitq_mma_block<6, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
        default: fitq_mma_block<7, FITQ_MOE_NT, true>(w, prep, y, smem, rows, 0u, slot_cnt, n, k, out_base, y_bf16, b, tile_slots); break;
    }
}
