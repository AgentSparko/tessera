// Dense FITQ 1.0 CUDA kernels.
#include <tessera/1/core>
#include "fitq_decode.cuh"

#ifndef FITQ_SMEM
#define FITQ_SMEM 8224
#endif

extern "C" __global__ void fitq_dense_prep(
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    uint8_t* __restrict__ prep,
    uint32_t m,
    uint32_t k,
    uint32_t flags
) {
    uint32_t row = blockIdx.x;
    if (row >= m) return;
    __shared__ float smem[FITQ_SMEM];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t n = hdr[0];
    uint32_t rot_in = hdr[2];
    uint32_t code_id = hdr[5];
    uint32_t stream_len = fitq_stream_bytes(code_id, n, k);
    const uint32_t* sign_in = reinterpret_cast<const uint32_t*>(w + 32u + stream_len + n * 2u);

    fitq_prep_row(
        x,
        row,
        flags & FITQ_FLAG_X_BF16,
        k,
        rot_in,
        sign_in,
        prep,
        m,
        row,
        smem,
        threadIdx.x,
        blockDim.x
    );
}

#ifndef FITQ_BM
#define FITQ_BM 4
#endif

extern "C" __global__ void fitq_dense_gemm(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    void* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t ob,
    uint32_t flags
) {
    __shared__ float smem[FITQ_BM * 128];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t rot_in = hdr[2];
    uint32_t rot_out = hdr[3];
    float unit = __uint_as_float(hdr[4]);
    uint32_t code_id = hdr[5];

    uint32_t out_base = blockIdx.x * ob;
    if (out_base >= n) return;
    uint32_t m_base = blockIdx.y * FITQ_BM;
    if (m_base >= m) return;
    uint32_t m_cnt = m - m_base;
    if (m_cnt > FITQ_BM) m_cnt = FITQ_BM;

    uint32_t stream_len = fitq_stream_bytes(code_id, n, k);
    const uint8_t* streams = w + 32u;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    uint64_t a_bytes = (uint64_t)m * (uint64_t)k;
    uint64_t meta_off = (a_bytes + 15ull) & ~15ull;
    float amax[FITQ_BM];
    int32_t suma[FITQ_BM];
    const uint32_t* a_ptrs[FITQ_BM];
    #pragma unroll
    for (uint32_t b = 0u; b < FITQ_BM; b++) {
        uint32_t mr = (b < m_cnt) ? (m_base + b) : (m - 1u);
        amax[b] = *reinterpret_cast<const float*>(prep + meta_off + (uint64_t)mr * 8ull);
        suma[b] = *reinterpret_cast<const int32_t*>(prep + meta_off + (uint64_t)mr * 8ull + 4ull);
        a_ptrs[b] = reinterpret_cast<const uint32_t*>(prep + (uint64_t)mr * (uint64_t)k);
    }

    uint32_t tid = threadIdx.x;
    uint32_t row_group = tid >> 2;
    uint32_t lane4 = tid & 3u;
    uint32_t kt = k >> 4;
    uint32_t tw = fitq_tile_words(code_id);
    int32_t c256 = fitq_centre256(code_id);
    uint32_t y_bf16 = flags & FITQ_FLAG_Y_BF16;

    // 128 threads = 32 row groups of 4 threads each.
    for (uint32_t lr = row_group; lr < ob; lr += 32u) {
        uint32_t r = out_base + lr;
        int32_t acc[FITQ_BM];
        #pragma unroll
        for (uint32_t b = 0u; b < FITQ_BM; b++) acc[b] = 0;

        if (code_id == 7u) {
            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
                streams + (uint64_t)r * (uint64_t)k
            );
            uint32_t k4 = k >> 2;
            for (uint32_t j = lane4; j < k4; j += 4u) {
                uint32_t q4 = w_row[j];
                #pragma unroll
                for (uint32_t b = 0u; b < FITQ_BM; b++) {
                    acc[b] = fitq_dp4a_su(a_ptrs[b][j], q4, acc[b]);
                }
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
                #pragma unroll
                for (uint32_t b = 0u; b < FITQ_BM; b++) {
                    acc[b] = fitq_dp4a_su(a_ptrs[b][col4], q4, acc[b]);
                }
            }
        }

        float sr = fitq_f16(s_row[r]);
        #pragma unroll
        for (uint32_t b = 0u; b < FITQ_BM; b++) {
            int32_t v = acc[b];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if (lane4 == 0u) {
                float y_tilde = fitq_epilogue(v, suma[b], amax[b], code_id, c256, unit, sr);
                if (rot_out > 1u) {
                    smem[b * ob + lr] = y_tilde;
                } else if (b < m_cnt) {
                    fitq_store_y(y, (m_base + b) * n + r, y_tilde, y_bf16);
                }
            }
        }
    }

    if (rot_out > 1u) {
        __syncthreads();
        for (uint32_t b = 0u; b < m_cnt; b++) {
            float* row_s = smem + b * ob;
            for (uint32_t sub = 0u; sub < ob; sub += rot_out) {
                fitq_hadamard(row_s + sub, rot_out, tid, blockDim.x);
            }
            if (tid < ob) {
                uint32_t r = out_base + tid;
                float val = row_s[tid] * fitq_sign(out_signs, r);
                fitq_store_y(y, (m_base + b) * n + r, val, y_bf16);
            }
            __syncthreads();
        }
    }
}
