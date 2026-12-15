// Warp-parallel lossless rANS-32 MXINT8 decode and GEMV kernels.

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace ling32_rans {

static constexpr uint32_t RANS_L = 1u << 16;
static constexpr uint32_t Q_PROB_BITS = 12u;
static constexpr uint32_t Q_PROB_SCALE = 1u << Q_PROB_BITS;
static constexpr uint32_t Q_PROB_MASK = Q_PROB_SCALE - 1u;
static constexpr uint32_t S_PROB_BITS = 10u;
static constexpr uint32_t S_PROB_SCALE = 1u << S_PROB_BITS;
static constexpr uint32_t S_PROB_MASK = S_PROB_SCALE - 1u;
static constexpr uint32_t WARP_LANES = 32u;
static constexpr uint32_t WARPS_PER_BLOCK = 4u;
static constexpr uint32_t BLOCK_THREADS = WARPS_PER_BLOCK * WARP_LANES;

struct __align__(16) RansTileDesc {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t q_word_off;
    uint32_t q_word_len;
    uint32_t s_word_off;
    uint32_t s_word_len;
    uint32_t s_init;
    uint32_t _pad;
    uint32_t q_init[WARP_LANES];
};

static_assert(sizeof(RansTileDesc) == 160, "RansTileDesc must be 160 bytes");
static_assert(alignof(RansTileDesc) == 16, "RansTileDesc must be 16-byte aligned");
static_assert(offsetof(RansTileDesc, row_start) == 0, "row_start offset mismatch");
static_assert(offsetof(RansTileDesc, row_count) == 4, "row_count offset mismatch");
static_assert(offsetof(RansTileDesc, q_word_off) == 8, "q_word_off offset mismatch");
static_assert(offsetof(RansTileDesc, q_word_len) == 12, "q_word_len offset mismatch");
static_assert(offsetof(RansTileDesc, s_word_off) == 16, "s_word_off offset mismatch");
static_assert(offsetof(RansTileDesc, s_word_len) == 20, "s_word_len offset mismatch");
static_assert(offsetof(RansTileDesc, s_init) == 24, "s_init offset mismatch");
static_assert(offsetof(RansTileDesc, q_init) == 32, "q_init offset mismatch");

enum RansStatus : int {
    RANS_OK = 0,
    RANS_ERR_NULL_PTR = 1,
    RANS_ERR_ALIGNMENT = 2,
    RANS_ERR_DIMS = 3,
    RANS_ERR_M_UNSUPPORTED = 4,
    RANS_ERR_EXTENT = 5,
    RANS_ERR_TILE_PARTITION = 6,
    RANS_ERR_STREAM_SPAN = 7,
    RANS_ERR_CUDA_LAUNCH = 8,
    RANS_ERR_CUDA_SYNC = 9,
};

__device__ __forceinline__ uint32_t lanemask_lt() {
    uint32_t mask;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(mask));
    return mask;
}

// OCP E8M0 to f32 matching `scalar.rs`.
__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
    const uint32_t bits =
        (e == 0u) ? 0x00400000u : ((e == 0xFFu) ? 0x7fc00000u : (e << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ void load_luts_smem(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    uint32_t* __restrict__ smem_q_lut,
    uint32_t* __restrict__ smem_s_lut) {
    for (uint32_t i = threadIdx.x; i < Q_PROB_SCALE; i += BLOCK_THREADS) {
        smem_q_lut[i] = g_q_lut[i];
    }
    for (uint32_t i = threadIdx.x; i < S_PROB_SCALE; i += BLOCK_THREADS) {
        smem_s_lut[i] = g_s_lut[i];
    }
    __syncthreads();
}

// Warp-parallel lossless unpack into planar `(Q, S)`.
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void rans32_decode_mxint8_kernel(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    int8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols) {
    if (blockDim.x != BLOCK_THREADS || blockDim.y != 1u || blockDim.z != 1u) {
        __trap();
    }
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        __trap();
    }

    __shared__ uint32_t smem_q_lut[Q_PROB_SCALE];
    __shared__ uint32_t smem_s_lut[S_PROB_SCALE];
    load_luts_smem(g_q_lut, g_s_lut, smem_q_lut, smem_s_lut);

    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tile_idx = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (tile_idx >= num_tiles) {
        return;
    }

    const RansTileDesc& td = tiles[tile_idx];
    const uint32_t q_end = td.q_word_off + td.q_word_len;
    const uint32_t s_end = td.s_word_off + td.s_word_len;
    if (td.row_start > rows || td.row_count > rows - td.row_start ||
        q_end < td.q_word_off || s_end < td.s_word_off) {
        __trap();
    }

    const uint32_t mask_lt = lanemask_lt();
    const uint32_t groups_per_row = cols >> 5;

    uint32_t st_q = td.q_init[lane];
    uint32_t ptr_q = td.q_word_off;
    uint32_t st_s = td.s_init;
    uint32_t ptr_s = td.s_word_off;

    for (uint32_t r_off = 0u; r_off < td.row_count; ++r_off) {
        const size_t r = (size_t)td.row_start + (size_t)r_off;
        int8_t* q_row = out_q + r * (size_t)cols;
        uint8_t* s_row = out_s + r * (size_t)groups_per_row;

        for (uint32_t g = 0u; g < groups_per_row; ++g) {
            if (lane == 0u) {
                const uint32_t se = smem_s_lut[st_s & S_PROB_MASK];
                const uint32_t s_sym = se >> 24;
                const uint32_t s_freq = ((se >> 12) & 0xFFFu) + 1u;
                const uint32_t s_bias = se & 0xFFFu;
                st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                if (st_s < RANS_L) {
                    if (ptr_s >= s_end) {
                        __trap();
                    }
                    st_s = (st_s << 16) | (uint32_t)__ldg(&s_words[ptr_s]);
                    ptr_s += 1u;
                }
                s_row[g] = (uint8_t)s_sym;
            }

            const uint32_t qe = smem_q_lut[st_q & Q_PROB_MASK];
            const int8_t q_sym = (int8_t)(qe >> 24);
            const uint32_t q_freq = ((qe >> 12) & 0xFFFu) + 1u;
            const uint32_t q_bias = qe & 0xFFFu;
            st_q = q_freq * (st_q >> Q_PROB_BITS) + q_bias;

            const bool need = (st_q < RANS_L);
            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, need);
            if (need) {
                const uint32_t rank = (uint32_t)__popc(ballot & mask_lt);
                if (rank >= q_end - ptr_q) {
                    __trap();
                }
                st_q = (st_q << 16) | (uint32_t)__ldg(&q_words[ptr_q + rank]);
            }
            ptr_q += (uint32_t)__popc(ballot);

            q_row[(size_t)(g << 5) + (size_t)lane] = q_sym;
        }
    }
    if (ptr_q != q_end || (lane == 0u && ptr_s != s_end) ||
        st_q != RANS_L || (lane == 0u && st_s != RANS_L)) {
        __trap();
    }
}

// Fused rANS-32 decode and warp-FMA GEMV.
template <uint32_t M_ROWS>
__device__ __forceinline__ void rans32_mxint8_gemv_impl(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols) {
    if (blockDim.x != BLOCK_THREADS || blockDim.y != 1u || blockDim.z != 1u) {
        __trap();
    }
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        __trap();
    }

    __shared__ uint32_t smem_q_lut[Q_PROB_SCALE];
    __shared__ uint32_t smem_s_lut[S_PROB_SCALE];
    load_luts_smem(g_q_lut, g_s_lut, smem_q_lut, smem_s_lut);

    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tile_idx = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (tile_idx >= num_tiles) {
        return;
    }

    const RansTileDesc& td = tiles[tile_idx];
    const uint32_t q_end = td.q_word_off + td.q_word_len;
    const uint32_t s_end = td.s_word_off + td.s_word_len;
    if (td.row_start > rows || td.row_count > rows - td.row_start ||
        q_end < td.q_word_off || s_end < td.s_word_off) {
        __trap();
    }

    const uint32_t mask_lt = lanemask_lt();
    const uint32_t groups_per_row = cols >> 5;
    const size_t cols_sz = (size_t)cols;
    const size_t rows_sz = (size_t)rows;

    uint32_t st_q = td.q_init[lane];
    uint32_t ptr_q = td.q_word_off;
    uint32_t st_s = td.s_init;
    uint32_t ptr_s = td.s_word_off;

    for (uint32_t r_off = 0u; r_off < td.row_count; ++r_off) {
        const size_t r = (size_t)td.row_start + (size_t)r_off;
        float acc[M_ROWS];
#pragma unroll
        for (uint32_t m = 0u; m < M_ROWS; ++m) {
            acc[m] = 0.0f;
        }

        for (uint32_t g = 0u; g < groups_per_row; ++g) {
            uint32_t s_sym = 0u;
            if (lane == 0u) {
                const uint32_t se = smem_s_lut[st_s & S_PROB_MASK];
                s_sym = se >> 24;
                const uint32_t s_freq = ((se >> 12) & 0xFFFu) + 1u;
                const uint32_t s_bias = se & 0xFFFu;
                st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                if (st_s < RANS_L) {
                    if (ptr_s >= s_end) {
                        __trap();
                    }
                    st_s = (st_s << 16) | (uint32_t)__ldg(&s_words[ptr_s]);
                    ptr_s += 1u;
                }
            }
            s_sym = __shfl_sync(0xFFFFFFFFu, s_sym, 0);
            const float scale = e8m0_to_f32(s_sym);

            const uint32_t qe = smem_q_lut[st_q & Q_PROB_MASK];
            const float q_f = (float)(int8_t)(qe >> 24);
            const uint32_t q_freq = ((qe >> 12) & 0xFFFu) + 1u;
            const uint32_t q_bias = qe & 0xFFFu;
            st_q = q_freq * (st_q >> Q_PROB_BITS) + q_bias;

            const bool need = (st_q < RANS_L);
            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, need);
            if (need) {
                const uint32_t rank = (uint32_t)__popc(ballot & mask_lt);
                if (rank >= q_end - ptr_q) {
                    __trap();
                }
                st_q = (st_q << 16) | (uint32_t)__ldg(&q_words[ptr_q + rank]);
            }
            ptr_q += (uint32_t)__popc(ballot);

            const float wv = scale * q_f;
            const size_t col = ((size_t)g << 5) + (size_t)lane;
#pragma unroll
            for (uint32_t m = 0u; m < M_ROWS; ++m) {
                acc[m] = fmaf(wv, __ldg(&x[(size_t)m * cols_sz + col]), acc[m]);
            }
        }

#pragma unroll
        for (uint32_t m = 0u; m < M_ROWS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
            }
            if (lane == 0u) {
                y[(size_t)m * rows_sz + r] = v;
            }
        }
    }
    if (ptr_q != q_end || (lane == 0u && ptr_s != s_end) ||
        st_q != RANS_L || (lane == 0u && st_s != RANS_L)) {
        __trap();
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void rans32_mxint8_gemv_m1_f32(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols) {
    rans32_mxint8_gemv_impl<1u>(
        g_q_lut, g_s_lut, tiles, q_words, s_words, x, y, num_tiles, rows, cols);
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void rans32_mxint8_gemv_m3_f32(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols) {
    rans32_mxint8_gemv_impl<3u>(
        g_q_lut, g_s_lut, tiles, q_words, s_words, x, y, num_tiles, rows, cols);
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void rans32_mxint8_gemv_m4_f32(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols) {
    rans32_mxint8_gemv_impl<4u>(
        g_q_lut, g_s_lut, tiles, q_words, s_words, x, y, num_tiles, rows, cols);
}

// Host-side checked validator and launcher enforcing the full descriptor/launch contract.
static inline bool ptr_aligned(const void* p, size_t align) {
    return ((uintptr_t)p & (align - 1u)) == 0u;
}

static inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

extern "C" int rans32_validate_host_tiles(
    const RansTileDesc* host_tiles,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t q_words_len,
    uint32_t s_words_len) {
    if (host_tiles == nullptr) {
        return RANS_ERR_NULL_PTR;
    }
    if (!ptr_aligned(host_tiles, alignof(RansTileDesc))) {
        return RANS_ERR_ALIGNMENT;
    }
    if (num_tiles == 0u || rows == 0u) {
        return RANS_ERR_DIMS;
    }
    uint32_t expected_row = 0u;
    for (uint32_t i = 0u; i < num_tiles; ++i) {
        const RansTileDesc& td = host_tiles[i];
        if (td.row_start != expected_row || td.row_count == 0u ||
            td.row_count > rows - expected_row) {
            return RANS_ERR_TILE_PARTITION;
        }
        expected_row += td.row_count;
        if (td.q_word_off > q_words_len || td.q_word_len > q_words_len - td.q_word_off) {
            return RANS_ERR_STREAM_SPAN;
        }
        if (td.s_word_off > s_words_len || td.s_word_len > s_words_len - td.s_word_off) {
            return RANS_ERR_STREAM_SPAN;
        }
        if (td.s_init < RANS_L) {
            return RANS_ERR_STREAM_SPAN;
        }
        for (uint32_t lane = 0u; lane < WARP_LANES; ++lane) {
            if (td.q_init[lane] < RANS_L) {
                return RANS_ERR_STREAM_SPAN;
            }
        }
    }
    if (expected_row != rows) {
        return RANS_ERR_TILE_PARTITION;
    }
    return RANS_OK;
}

extern "C" int rans32_launch_decode_mxint8(
    const uint32_t* d_q_lut,
    uint64_t q_lut_bytes,
    const uint32_t* d_s_lut,
    uint64_t s_lut_bytes,
    const RansTileDesc* host_tiles,
    const RansTileDesc* d_tiles,
    uint64_t tiles_bytes,
    const uint16_t* d_q_words,
    uint32_t q_words_len,
    uint64_t q_words_bytes,
    const uint16_t* d_s_words,
    uint32_t s_words_len,
    uint64_t s_words_bytes,
    int8_t* d_out_q,
    uint64_t out_q_bytes,
    uint8_t* d_out_s,
    uint64_t out_s_bytes,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream,
    int sync) {
    if (!d_q_lut || !d_s_lut || !d_tiles || !d_out_q || !d_out_s) {
        return RANS_ERR_NULL_PTR;
    }
    if ((q_words_len > 0u && !d_q_words) || (s_words_len > 0u && !d_s_words)) {
        return RANS_ERR_NULL_PTR;
    }
    if (!ptr_aligned(d_q_lut, 4u) || !ptr_aligned(d_s_lut, 4u) ||
        !ptr_aligned(d_tiles, alignof(RansTileDesc)) ||
        (d_q_words && !ptr_aligned(d_q_words, 2u)) ||
        (d_s_words && !ptr_aligned(d_s_words, 2u))) {
        return RANS_ERR_ALIGNMENT;
    }
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u || num_tiles == 0u) {
        return RANS_ERR_DIMS;
    }
    const int tile_rc =
        rans32_validate_host_tiles(host_tiles, num_tiles, rows, q_words_len, s_words_len);
    if (tile_rc != RANS_OK) {
        return tile_rc;
    }
    uint64_t need_tiles = 0u, need_qw = 0u, need_sw = 0u, need_q = 0u, need_s = 0u;
    if (!mul_u64_checked(num_tiles, sizeof(RansTileDesc), &need_tiles) ||
        !mul_u64_checked(q_words_len, sizeof(uint16_t), &need_qw) ||
        !mul_u64_checked(s_words_len, sizeof(uint16_t), &need_sw) ||
        !mul_u64_checked(rows, cols, &need_q) ||
        !mul_u64_checked(rows, cols >> 5, &need_s)) {
        return RANS_ERR_EXTENT;
    }
    if (q_lut_bytes < (uint64_t)Q_PROB_SCALE * sizeof(uint32_t) ||
        s_lut_bytes < (uint64_t)S_PROB_SCALE * sizeof(uint32_t) ||
        tiles_bytes < need_tiles || q_words_bytes < need_qw ||
        s_words_bytes < need_sw || out_q_bytes < need_q || out_s_bytes < need_s) {
        return RANS_ERR_EXTENT;
    }

    const uint32_t grid_x = (num_tiles + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    rans32_decode_mxint8_kernel<<<dim3(grid_x, 1u, 1u), dim3(BLOCK_THREADS, 1u, 1u), 0, stream>>>(
        d_q_lut, d_s_lut, d_tiles, d_q_words, d_s_words, d_out_q, d_out_s, num_tiles, rows, cols);
    if (cudaGetLastError() != cudaSuccess) {
        return RANS_ERR_CUDA_LAUNCH;
    }
    if (sync != 0 && cudaStreamSynchronize(stream) != cudaSuccess) {
        return RANS_ERR_CUDA_SYNC;
    }
    return RANS_OK;
}

extern "C" int rans32_launch_gemv_mxint8(
    const uint32_t* d_q_lut,
    uint64_t q_lut_bytes,
    const uint32_t* d_s_lut,
    uint64_t s_lut_bytes,
    const RansTileDesc* host_tiles,
    const RansTileDesc* d_tiles,
    uint64_t tiles_bytes,
    const uint16_t* d_q_words,
    uint32_t q_words_len,
    uint64_t q_words_bytes,
    const uint16_t* d_s_words,
    uint32_t s_words_len,
    uint64_t s_words_bytes,
    const float* d_x,
    uint64_t x_bytes,
    float* d_y,
    uint64_t y_bytes,
    uint32_t num_tiles,
    uint32_t rows,
    uint32_t cols,
    uint32_t m_rows,
    cudaStream_t stream,
    int sync) {
    if (!d_q_lut || !d_s_lut || !d_tiles || !d_x || !d_y) {
        return RANS_ERR_NULL_PTR;
    }
    if ((q_words_len > 0u && !d_q_words) || (s_words_len > 0u && !d_s_words)) {
        return RANS_ERR_NULL_PTR;
    }
    if (!ptr_aligned(d_q_lut, 4u) || !ptr_aligned(d_s_lut, 4u) ||
        !ptr_aligned(d_tiles, alignof(RansTileDesc)) ||
        (d_q_words && !ptr_aligned(d_q_words, 2u)) ||
        (d_s_words && !ptr_aligned(d_s_words, 2u)) ||
        !ptr_aligned(d_x, 4u) || !ptr_aligned(d_y, 4u)) {
        return RANS_ERR_ALIGNMENT;
    }
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u || num_tiles == 0u) {
        return RANS_ERR_DIMS;
    }
    if (m_rows != 1u && m_rows != 3u && m_rows != 4u) {
        return RANS_ERR_M_UNSUPPORTED;
    }
    const int tile_rc =
        rans32_validate_host_tiles(host_tiles, num_tiles, rows, q_words_len, s_words_len);
    if (tile_rc != RANS_OK) {
        return tile_rc;
    }
    uint64_t need_tiles = 0u, need_qw = 0u, need_sw = 0u;
    uint64_t x_elems = 0u, need_x = 0u, y_elems = 0u, need_y = 0u;
    if (!mul_u64_checked(num_tiles, sizeof(RansTileDesc), &need_tiles) ||
        !mul_u64_checked(q_words_len, sizeof(uint16_t), &need_qw) ||
        !mul_u64_checked(s_words_len, sizeof(uint16_t), &need_sw) ||
        !mul_u64_checked(m_rows, cols, &x_elems) ||
        !mul_u64_checked(x_elems, sizeof(float), &need_x) ||
        !mul_u64_checked(m_rows, rows, &y_elems) ||
        !mul_u64_checked(y_elems, sizeof(float), &need_y)) {
        return RANS_ERR_EXTENT;
    }
    if (q_lut_bytes < (uint64_t)Q_PROB_SCALE * sizeof(uint32_t) ||
        s_lut_bytes < (uint64_t)S_PROB_SCALE * sizeof(uint32_t) ||
        tiles_bytes < need_tiles || q_words_bytes < need_qw ||
        s_words_bytes < need_sw || x_bytes < need_x || y_bytes < need_y) {
        return RANS_ERR_EXTENT;
    }

    const uint32_t grid_x = (num_tiles + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    const dim3 grid(grid_x, 1u, 1u);
    const dim3 block(BLOCK_THREADS, 1u, 1u);
    if (m_rows == 1u) {
        rans32_mxint8_gemv_m1_f32<<<grid, block, 0, stream>>>(
            d_q_lut, d_s_lut, d_tiles, d_q_words, d_s_words, d_x, d_y, num_tiles, rows, cols);
    } else if (m_rows == 3u) {
        rans32_mxint8_gemv_m3_f32<<<grid, block, 0, stream>>>(
            d_q_lut, d_s_lut, d_tiles, d_q_words, d_s_words, d_x, d_y, num_tiles, rows, cols);
    } else {
        rans32_mxint8_gemv_m4_f32<<<grid, block, 0, stream>>>(
            d_q_lut, d_s_lut, d_tiles, d_q_words, d_s_words, d_x, d_y, num_tiles, rows, cols);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return RANS_ERR_CUDA_LAUNCH;
    }
    if (sync != 0 && cudaStreamSynchronize(stream) != cudaSuccess) {
        return RANS_ERR_CUDA_SYNC;
    }
    return RANS_OK;
}

} // namespace ling32_rans
