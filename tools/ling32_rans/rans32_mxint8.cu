// Warp-parallel lossless rANS-32 MXINT8 decode and GEMV kernels.

#include <stdint.h>

namespace ling32_rans {

static constexpr uint32_t RANS_L = 1u << 16;
static constexpr uint32_t Q_PROB_BITS = 12u;
static constexpr uint32_t Q_PROB_SCALE = 1u << Q_PROB_BITS;
static constexpr uint32_t Q_PROB_MASK = Q_PROB_SCALE - 1u;
static constexpr uint32_t S_PROB_BITS = 10u;
static constexpr uint32_t S_PROB_SCALE = 1u << S_PROB_BITS;
static constexpr uint32_t S_PROB_MASK = S_PROB_SCALE - 1u;
static constexpr int WARP_LANES = 32;
static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * WARP_LANES;

struct __align__(16) RansTileDesc {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t q_word_off;
    uint32_t s_word_off;
    uint32_t s_init;
    uint32_t _pad[3];
    uint32_t q_init[WARP_LANES];
};

__device__ __forceinline__ uint32_t lanemask_lt() {
    uint32_t mask;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(mask));
    return mask;
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
    return __uint_as_float(e << 23);
}

__device__ __forceinline__ void load_luts_smem(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    uint32_t* __restrict__ smem_q_lut,
    uint32_t* __restrict__ smem_s_lut) {
    for (int i = threadIdx.x; i < (int)Q_PROB_SCALE; i += BLOCK_THREADS) {
        smem_q_lut[i] = g_q_lut[i];
    }
    for (int i = threadIdx.x; i < (int)S_PROB_SCALE; i += BLOCK_THREADS) {
        smem_s_lut[i] = g_s_lut[i];
    }
    __syncthreads();
}

// Warp-parallel lossless unpack of `ec_mxint8` into planar `(Q, S)`.
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void rans32_decode_mxint8_kernel(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    int8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int num_tiles,
    int cols) {
    __shared__ uint32_t smem_q_lut[Q_PROB_SCALE];
    __shared__ uint32_t smem_s_lut[S_PROB_SCALE];
    load_luts_smem(g_q_lut, g_s_lut, smem_q_lut, smem_s_lut);

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (tile_idx >= num_tiles) {
        return;
    }

    const RansTileDesc& td = tiles[tile_idx];
    const uint32_t mask_lt = lanemask_lt();
    const int groups_per_row = cols >> 5;

    uint32_t st_q = td.q_init[lane];
    uint32_t ptr_q = td.q_word_off;
    uint32_t st_s = td.s_init;
    uint32_t ptr_s = td.s_word_off;

    for (uint32_t r_off = 0; r_off < td.row_count; ++r_off) {
        const int r = (int)(td.row_start + r_off);
        int8_t* q_row = out_q + (size_t)r * (size_t)cols;
        uint8_t* s_row = out_s + (size_t)r * (size_t)groups_per_row;

        for (int g = 0; g < groups_per_row; ++g) {
            if (lane == 0) {
                const uint32_t se = smem_s_lut[st_s & S_PROB_MASK];
                const uint32_t s_sym = se >> 24;
                const uint32_t s_freq = ((se >> 12) & 0xFFFu) + 1u;
                const uint32_t s_bias = se & 0xFFFu;
                st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                if (st_s < RANS_L) {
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
                st_q = (st_q << 16) | (uint32_t)__ldg(&q_words[ptr_q + rank]);
            }
            ptr_q += (uint32_t)__popc(ballot);

            q_row[(g << 5) + lane] = q_sym;
        }
    }
}

// Fused rANS-32 decode and MXINT8 GEMV in registers.
template <int M_ROWS>
__device__ __forceinline__ void rans32_mxint8_gemv_impl(
    const uint32_t* __restrict__ g_q_lut,
    const uint32_t* __restrict__ g_s_lut,
    const RansTileDesc* __restrict__ tiles,
    const uint16_t* __restrict__ q_words,
    const uint16_t* __restrict__ s_words,
    const float* __restrict__ x,
    float* __restrict__ y,
    int num_tiles,
    int rows,
    int cols) {
    __shared__ uint32_t smem_q_lut[Q_PROB_SCALE];
    __shared__ uint32_t smem_s_lut[S_PROB_SCALE];
    load_luts_smem(g_q_lut, g_s_lut, smem_q_lut, smem_s_lut);

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (tile_idx >= num_tiles) {
        return;
    }

    const RansTileDesc& td = tiles[tile_idx];
    const uint32_t mask_lt = lanemask_lt();
    const int groups_per_row = cols >> 5;

    uint32_t st_q = td.q_init[lane];
    uint32_t ptr_q = td.q_word_off;
    uint32_t st_s = td.s_init;
    uint32_t ptr_s = td.s_word_off;

    for (uint32_t r_off = 0; r_off < td.row_count; ++r_off) {
        const int r = (int)(td.row_start + r_off);
        float acc[M_ROWS];
#pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            acc[m] = 0.0f;
        }

        for (int g = 0; g < groups_per_row; ++g) {
            uint32_t s_sym = 0u;
            if (lane == 0) {
                const uint32_t se = smem_s_lut[st_s & S_PROB_MASK];
                s_sym = se >> 24;
                const uint32_t s_freq = ((se >> 12) & 0xFFFu) + 1u;
                const uint32_t s_bias = se & 0xFFFu;
                st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                if (st_s < RANS_L) {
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
                st_q = (st_q << 16) | (uint32_t)__ldg(&q_words[ptr_q + rank]);
            }
            ptr_q += (uint32_t)__popc(ballot);

            const float wv = scale * q_f;
            const int col = (g << 5) + lane;
#pragma unroll
            for (int m = 0; m < M_ROWS; ++m) {
                acc[m] = fmaf(wv, __ldg(&x[m * cols + col]), acc[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
            }
            if (lane == 0) {
                y[m * rows + r] = v;
            }
        }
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
    int num_tiles,
    int rows,
    int cols) {
    rans32_mxint8_gemv_impl<1>(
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
    int num_tiles,
    int rows,
    int cols) {
    rans32_mxint8_gemv_impl<3>(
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
    int num_tiles,
    int rows,
    int cols) {
    rans32_mxint8_gemv_impl<4>(
        g_q_lut, g_s_lut, tiles, q_words, s_words, x, y, num_tiles, rows, cols);
}

} // namespace ling32_rans
