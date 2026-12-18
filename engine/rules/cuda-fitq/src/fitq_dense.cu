// Dense FITQ 1.0 CUDA kernels.
#include <tessera/1/core>
#include <tessera/1/trellis>
#include "fitq_decode.cuh"
#include "fitq_mma.cuh"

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
    uint32_t stream_len = trellis::fitq::stream_bytes(code_id, n, k);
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

#ifndef FITQ_CODE_ID
#define FITQ_CODE_ID 3
#endif

extern "C" __global__ __launch_bounds__(FITQ_GEMM_THREADS) void fitq_dense_gemm(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    void* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t ob,
    uint32_t flags
) {
    __shared__ float y_smem[FITQ_BM * 128];
    __shared__ int32_t k_red[2][8][16];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t rot_in = hdr[2];
    uint32_t rot_out = hdr[3];
    float unit = __uint_as_float(hdr[4]);

    uint32_t out_base = blockIdx.x * ob;
    if (out_base >= n) return;
    uint32_t m_base = blockIdx.y * FITQ_BM;
    if (m_base >= m) return;
    uint32_t m_cnt = m - m_base;
    if (m_cnt > FITQ_BM) m_cnt = FITQ_BM;

    uint32_t stream_len = trellis::fitq::stream_bytes(FITQ_CODE_ID, n, k);
    const uint8_t* streams = w + 32u;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    uint64_t a_bytes = (uint64_t)m * (uint64_t)k;
    uint64_t meta_off = (a_bytes + 15ull) & ~15ull;
    uint32_t y_bf16 = flags & FITQ_FLAG_Y_BF16;
#if FITQ_CODE_ID == 7
    fitq_plain8_block<FITQ_BM, false>(
        streams, s_row, prep, meta_off, y, y_smem, nullptr, 0u, k >> 4,
        m_base, m_cnt, n, k, out_base, ob, rot_out, y_bf16
    );
#else
    fitq_packed_block<FITQ_CODE_ID, FITQ_BM, false>(
        streams, s_row, prep, meta_off, unit, y, y_smem, k_red, nullptr, 0u, k >> 4,
        m_base, m_cnt, n, k, out_base, ob, rot_out, y_bf16
    );
#endif

    if (rot_out > 1u) {
        fitq_rot_out_store(
            y_smem, out_signs, y, m_base, m_cnt, n, out_base, ob, rot_out, y_bf16
        );
    }
}

extern "C" __global__ __launch_bounds__(FITQ_GEMM_THREADS, FITQ_MIN_BLOCKS) void fitq_dense_split(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    int32_t* __restrict__ part,
    uint32_t n,
    uint32_t k,
    uint32_t ob,
    uint32_t splits
) {
    __shared__ int32_t k_red[2][8][16];
    uint32_t out_base = blockIdx.x * ob;
    uint32_t sp = blockIdx.y;
    if (out_base >= n || sp >= splits) return;

    uint32_t kt = k >> 4;
    uint32_t kt_start = (kt * sp) / splits;
    uint32_t kt_end = (kt * (sp + 1u)) / splits;
    const uint8_t* streams = w + 32u;
    int32_t* part_out = part + (uint64_t)sp * (uint64_t)n;

#if FITQ_CODE_ID == 7
    fitq_plain8_block<1, true>(
        streams, nullptr, prep, 0ull, nullptr, nullptr, part_out, kt_start, kt_end,
        0u, 1u, n, k, out_base, ob, 1u, 0u
    );
#else
    fitq_packed_block<FITQ_CODE_ID, 1, true>(
        streams, nullptr, prep, 0ull, 1.0f, nullptr, nullptr, k_red, part_out,
        kt_start, kt_end, 0u, 1u, n, k, out_base, ob, 1u, 0u
    );
#endif
}

extern "C" __global__ void fitq_dense_reduce(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ part,
    void* __restrict__ y,
    uint32_t n,
    uint32_t k,
    uint32_t ob,
    uint32_t splits,
    uint32_t flags
) {
    __shared__ float y_smem[128];
    uint32_t out_base = blockIdx.x * ob;
    if (out_base >= n) return;
    uint32_t tid = threadIdx.x;

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t rot_in = hdr[2];
    uint32_t rot_out = hdr[3];
    float unit = __uint_as_float(hdr[4]);

    uint32_t stream_len = trellis::fitq::stream_bytes(FITQ_CODE_ID, n, k);
    const uint8_t* streams = w + 32u;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    uint64_t meta_off = ((uint64_t)k + 15ull) & ~15ull;
    float amax = *reinterpret_cast<const float*>(prep + meta_off);
    int32_t suma = *reinterpret_cast<const int32_t*>(prep + meta_off + 4ull);
    int32_t c256 = trellis::fitq::centre256(FITQ_CODE_ID);
    uint32_t y_bf16 = flags & FITQ_FLAG_Y_BF16;

    if (tid < ob) {
        uint32_t r = out_base + tid;
        int32_t sum = 0;
        for (uint32_t sp = 0u; sp < splits; sp++) {
            sum += part[(uint64_t)sp * (uint64_t)n + r];
        }
        float y_tilde = trellis::fitq::epilogue(sum, suma, amax, FITQ_CODE_ID, c256, unit, fitq_f16(s_row[r]));
        if (rot_out > 1u) {
            y_smem[tid] = y_tilde;
        } else {
            fitq_store_y(y, r, y_tilde, y_bf16);
        }
    }

    if (rot_out > 1u) {
        fitq_rot_out_store(y_smem, out_signs, y, 0u, 1u, n, out_base, ob, rot_out, y_bf16);
    }
}

#ifndef FITQ_MMA_NT
#define FITQ_MMA_NT 8
#endif
#ifndef FITQ_MMA_MIN_BLOCKS
#define FITQ_MMA_MIN_BLOCKS 3
#endif

extern "C" __global__ __launch_bounds__(FITQ_GEMM_THREADS, FITQ_MMA_MIN_BLOCKS) void fitq_dense_mma(
    const uint8_t* __restrict__ prep,
    const uint8_t* __restrict__ w,
    void* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t flags
) {
    __shared__ FitqMmaSmem<FITQ_MMA_NT> smem;

    uint32_t out_base = blockIdx.x * 128u;
    if (out_base >= n) return;
    uint32_t m_base = blockIdx.y * (FITQ_MMA_NT * 8u);
    if (m_base >= m) return;
    uint32_t m_cnt = m - m_base;
    if (m_cnt > FITQ_MMA_NT * 8u) m_cnt = FITQ_MMA_NT * 8u;

    fitq_mma_block<FITQ_CODE_ID, FITQ_MMA_NT>(
        w,
        prep,
        y,
        smem,
        m,
        m_base,
        m_cnt,
        n,
        k,
        out_base,
        flags & FITQ_FLAG_Y_BF16
    );
}
