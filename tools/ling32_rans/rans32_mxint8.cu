// Warp-parallel lossless rANS-32 MXINT8 decode and GEMV kernels.

#ifndef RANS32_HOST_STUB_TEST
#include <cuda_runtime.h>
#endif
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

struct alignas(16) RansTileDesc {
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
    RANS_ERR_LUT_INVALID = 10,
    RANS_ERR_ALIAS = 11,
    RANS_ERR_GRID_DIM = 12,
    RANS_ERR_CUDA_MEM = 13,
    RANS_ERR_HANDLE_IN_USE = 14,
};

// Owned device snapshot. Zero-init before upload, free before reuse.
struct Rans32DeviceMatrix {
    uint32_t rows;
    uint32_t cols;
    uint32_t num_tiles;
    uint32_t q_words_len;
    uint32_t s_words_len;
    uint32_t* d_q_lut;
    uint32_t* d_s_lut;
    RansTileDesc* d_tiles;
    uint16_t* d_q_words;
    uint16_t* d_s_words;
};

#ifndef RANS32_HOST_STUB_TEST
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
    uint32_t cols,
    uint32_t q_words_len,
    uint32_t s_words_len) {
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
    if (td.row_start >= rows || td.row_count == 0u || td.row_count > rows - td.row_start ||
        q_end < td.q_word_off || s_end < td.s_word_off ||
        q_end > q_words_len || s_end > s_words_len) {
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
    uint32_t cols,
    uint32_t q_words_len,
    uint32_t s_words_len) {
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
    if (td.row_start >= rows || td.row_count == 0u || td.row_count > rows - td.row_start ||
        q_end < td.q_word_off || s_end < td.s_word_off ||
        q_end > q_words_len || s_end > s_words_len) {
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
    uint32_t cols,
    uint32_t q_words_len,
    uint32_t s_words_len) {
    rans32_mxint8_gemv_impl<1u>(
        g_q_lut,
        g_s_lut,
        tiles,
        q_words,
        s_words,
        x,
        y,
        num_tiles,
        rows,
        cols,
        q_words_len,
        s_words_len);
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
    uint32_t cols,
    uint32_t q_words_len,
    uint32_t s_words_len) {
    rans32_mxint8_gemv_impl<3u>(
        g_q_lut,
        g_s_lut,
        tiles,
        q_words,
        s_words,
        x,
        y,
        num_tiles,
        rows,
        cols,
        q_words_len,
        s_words_len);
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
    uint32_t cols,
    uint32_t q_words_len,
    uint32_t s_words_len) {
    rans32_mxint8_gemv_impl<4u>(
        g_q_lut,
        g_s_lut,
        tiles,
        q_words,
        s_words,
        x,
        y,
        num_tiles,
        rows,
        cols,
        q_words_len,
        s_words_len);
}
#endif // RANS32_HOST_STUB_TEST

// Host-side checked validator, owned upload, and checked launcher.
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

static inline uint32_t grid_x_for_tiles(uint32_t num_tiles) {
    return (num_tiles / WARPS_PER_BLOCK) + ((num_tiles % WARPS_PER_BLOCK) != 0u ? 1u : 0u);
}

static inline bool ranges_disjoint(
    const void* a,
    uint64_t a_bytes,
    const void* b,
    uint64_t b_bytes) {
    if (a_bytes == 0u || b_bytes == 0u) {
        return true;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    if (a_bytes > (uint64_t)(UINTPTR_MAX - a0) || b_bytes > (uint64_t)(UINTPTR_MAX - b0)) {
        return false;
    }
    const uintptr_t a1 = a0 + (uintptr_t)a_bytes;
    const uintptr_t b1 = b0 + (uintptr_t)b_bytes;
    return a1 <= b0 || b1 <= a0;
}

extern "C" int rans32_validate_lut(const uint32_t* lut, uint32_t prob_scale) {
    if (lut == nullptr) {
        return RANS_ERR_NULL_PTR;
    }
    if (!ptr_aligned(lut, 4u)) {
        return RANS_ERR_ALIGNMENT;
    }
    if (prob_scale != Q_PROB_SCALE && prob_scale != S_PROB_SCALE) {
        return RANS_ERR_LUT_INVALID;
    }
    uint16_t sym_freq[256] = {0};
    uint16_t sym_seen[256] = {0};
    for (uint32_t slot = 0u; slot < prob_scale; ++slot) {
        const uint32_t e = lut[slot];
        const uint32_t sym = e >> 24;
        const uint32_t freq = ((e >> 12) & 0xFFFu) + 1u;
        const uint32_t bias = e & 0xFFFu;
        if (freq > prob_scale || bias >= freq) {
            return RANS_ERR_LUT_INVALID;
        }
        if (sym_freq[sym] == 0u) {
            sym_freq[sym] = (uint16_t)freq;
        } else if (sym_freq[sym] != (uint16_t)freq) {
            return RANS_ERR_LUT_INVALID;
        }
        if (bias != (uint32_t)sym_seen[sym]) {
            return RANS_ERR_LUT_INVALID;
        }
        sym_seen[sym] = (uint16_t)(sym_seen[sym] + 1u);
    }
    uint32_t total = 0u;
    for (uint32_t sym = 0u; sym < 256u; ++sym) {
        if (sym_seen[sym] != sym_freq[sym]) {
            return RANS_ERR_LUT_INVALID;
        }
        total += (uint32_t)sym_freq[sym];
    }
    return total == prob_scale ? RANS_OK : RANS_ERR_LUT_INVALID;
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

template <typename T>
static inline void free_dev_ptr(T*& p, int* status) {
    if (p != nullptr) {
        if (cudaFree(p) != cudaSuccess && *status == RANS_OK) {
            *status = RANS_ERR_CUDA_MEM;
        }
        p = nullptr;
    }
}

// Frees buffers and always clears `*mat`, even on error.
extern "C" int rans32_free_device_matrix(Rans32DeviceMatrix* mat) {
    if (mat == nullptr) {
        return RANS_ERR_NULL_PTR;
    }
    int status = RANS_OK;
    free_dev_ptr(mat->d_q_lut, &status);
    free_dev_ptr(mat->d_s_lut, &status);
    free_dev_ptr(mat->d_tiles, &status);
    free_dev_ptr(mat->d_q_words, &status);
    free_dev_ptr(mat->d_s_words, &status);
    *mat = Rans32DeviceMatrix{};
    return status;
}

// Validates and uploads into an empty handle without clobbering.
extern "C" int rans32_upload_checked(
    const uint32_t* h_q_lut,
    const uint32_t* h_s_lut,
    const RansTileDesc* h_tiles,
    uint32_t num_tiles,
    const uint16_t* h_q_words,
    uint32_t q_words_len,
    const uint16_t* h_s_words,
    uint32_t s_words_len,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream,
    Rans32DeviceMatrix* out) {
    if (out == nullptr) {
        return RANS_ERR_NULL_PTR;
    }
    if (out->d_q_lut != nullptr || out->d_s_lut != nullptr || out->d_tiles != nullptr ||
        out->d_q_words != nullptr || out->d_s_words != nullptr) {
        return RANS_ERR_HANDLE_IN_USE;
    }
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u || num_tiles == 0u) {
        return RANS_ERR_DIMS;
    }
    if (grid_x_for_tiles(num_tiles) > 0x7FFFFFFFu) {
        return RANS_ERR_GRID_DIM;
    }
    if ((q_words_len > 0u && h_q_words == nullptr) ||
        (s_words_len > 0u && h_s_words == nullptr)) {
        return RANS_ERR_NULL_PTR;
    }
    int rc = rans32_validate_lut(h_q_lut, Q_PROB_SCALE);
    if (rc != RANS_OK) {
        return rc;
    }
    rc = rans32_validate_lut(h_s_lut, S_PROB_SCALE);
    if (rc != RANS_OK) {
        return rc;
    }
    rc = rans32_validate_host_tiles(h_tiles, num_tiles, rows, q_words_len, s_words_len);
    if (rc != RANS_OK) {
        return rc;
    }
    uint64_t tiles_bytes = 0u, qw_bytes = 0u, sw_bytes = 0u, elem_count = 0u;
    if (!mul_u64_checked(num_tiles, sizeof(RansTileDesc), &tiles_bytes) ||
        !mul_u64_checked(q_words_len, sizeof(uint16_t), &qw_bytes) ||
        !mul_u64_checked(s_words_len, sizeof(uint16_t), &sw_bytes) ||
        !mul_u64_checked(rows, cols, &elem_count)) {
        return RANS_ERR_EXTENT;
    }

    Rans32DeviceMatrix m{};
    m.rows = rows;
    m.cols = cols;
    m.num_tiles = num_tiles;
    m.q_words_len = q_words_len;
    m.s_words_len = s_words_len;

    const size_t q_lut_sz = (size_t)Q_PROB_SCALE * sizeof(uint32_t);
    const size_t s_lut_sz = (size_t)S_PROB_SCALE * sizeof(uint32_t);
    if (cudaMalloc(&m.d_q_lut, q_lut_sz) != cudaSuccess ||
        cudaMalloc(&m.d_s_lut, s_lut_sz) != cudaSuccess ||
        cudaMalloc(&m.d_tiles, (size_t)tiles_bytes) != cudaSuccess ||
        (qw_bytes > 0u && cudaMalloc(&m.d_q_words, (size_t)qw_bytes) != cudaSuccess) ||
        (sw_bytes > 0u && cudaMalloc(&m.d_s_words, (size_t)sw_bytes) != cudaSuccess)) {
        cudaStreamSynchronize(stream);
        rans32_free_device_matrix(&m);
        return RANS_ERR_CUDA_MEM;
    }
    if (cudaMemcpyAsync(m.d_q_lut, h_q_lut, q_lut_sz, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(m.d_s_lut, h_s_lut, s_lut_sz, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(m.d_tiles, h_tiles, (size_t)tiles_bytes, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        (qw_bytes > 0u &&
         cudaMemcpyAsync(
             m.d_q_words, h_q_words, (size_t)qw_bytes, cudaMemcpyHostToDevice, stream) !=
             cudaSuccess) ||
        (sw_bytes > 0u &&
         cudaMemcpyAsync(
             m.d_s_words, h_s_words, (size_t)sw_bytes, cudaMemcpyHostToDevice, stream) !=
             cudaSuccess)) {
        cudaStreamSynchronize(stream);
        rans32_free_device_matrix(&m);
        return RANS_ERR_CUDA_MEM;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        rans32_free_device_matrix(&m);
        return RANS_ERR_CUDA_SYNC;
    }
    *out = m;
    return RANS_OK;
}

static inline bool check_matrix_valid(const Rans32DeviceMatrix* mat) {
    return mat != nullptr && mat->rows > 0u && mat->cols > 0u && (mat->cols & 31u) == 0u &&
           mat->num_tiles > 0u && mat->d_q_lut != nullptr && mat->d_s_lut != nullptr &&
           mat->d_tiles != nullptr && ptr_aligned(mat->d_q_lut, 4u) &&
           ptr_aligned(mat->d_s_lut, 4u) &&
           ptr_aligned(mat->d_tiles, alignof(RansTileDesc)) &&
           (mat->q_words_len == 0u ||
            (mat->d_q_words != nullptr && ptr_aligned(mat->d_q_words, 2u))) &&
           (mat->s_words_len == 0u ||
            (mat->d_s_words != nullptr && ptr_aligned(mat->d_s_words, 2u)));
}

static inline bool disjoint_from_matrix(
    const Rans32DeviceMatrix* mat,
    const void* ptr,
    uint64_t bytes) {
    const uint64_t q_lut_bytes = (uint64_t)Q_PROB_SCALE * sizeof(uint32_t);
    const uint64_t s_lut_bytes = (uint64_t)S_PROB_SCALE * sizeof(uint32_t);
    const uint64_t tiles_bytes = (uint64_t)mat->num_tiles * sizeof(RansTileDesc);
    const uint64_t qw_bytes = (uint64_t)mat->q_words_len * sizeof(uint16_t);
    const uint64_t sw_bytes = (uint64_t)mat->s_words_len * sizeof(uint16_t);
    return ranges_disjoint(ptr, bytes, mat->d_q_lut, q_lut_bytes) &&
           ranges_disjoint(ptr, bytes, mat->d_s_lut, s_lut_bytes) &&
           ranges_disjoint(ptr, bytes, mat->d_tiles, tiles_bytes) &&
           ranges_disjoint(ptr, bytes, mat->d_q_words, qw_bytes) &&
           ranges_disjoint(ptr, bytes, mat->d_s_words, sw_bytes);
}

// Launches decode from an owned validated device snapshot.
extern "C" int rans32_launch_decode_checked(
    const Rans32DeviceMatrix* mat,
    int8_t* d_out_q,
    uint64_t out_q_bytes,
    uint8_t* d_out_s,
    uint64_t out_s_bytes,
    cudaStream_t stream,
    int sync) {
    if (!check_matrix_valid(mat) || !d_out_q || !d_out_s) {
        return RANS_ERR_NULL_PTR;
    }
    uint64_t need_q = 0u, need_s = 0u;
    if (!mul_u64_checked(mat->rows, mat->cols, &need_q) ||
        !mul_u64_checked(mat->rows, mat->cols >> 5, &need_s)) {
        return RANS_ERR_EXTENT;
    }
    if (out_q_bytes < need_q || out_s_bytes < need_s) {
        return RANS_ERR_EXTENT;
    }
    if (!ranges_disjoint(d_out_q, need_q, d_out_s, need_s) ||
        !disjoint_from_matrix(mat, d_out_q, need_q) ||
        !disjoint_from_matrix(mat, d_out_s, need_s)) {
        return RANS_ERR_ALIAS;
    }

    const uint32_t grid_x = grid_x_for_tiles(mat->num_tiles);
    if (grid_x == 0u || grid_x > 0x7FFFFFFFu) {
        return RANS_ERR_GRID_DIM;
    }
#ifndef RANS32_HOST_STUB_TEST
    rans32_decode_mxint8_kernel<<<dim3(grid_x, 1u, 1u), dim3(BLOCK_THREADS, 1u, 1u), 0, stream>>>(
        mat->d_q_lut,
        mat->d_s_lut,
        mat->d_tiles,
        mat->d_q_words,
        mat->d_s_words,
        d_out_q,
        d_out_s,
        mat->num_tiles,
        mat->rows,
        mat->cols,
        mat->q_words_len,
        mat->s_words_len);
#endif
    if (cudaGetLastError() != cudaSuccess) {
        return RANS_ERR_CUDA_LAUNCH;
    }
    if (sync != 0 && cudaStreamSynchronize(stream) != cudaSuccess) {
        return RANS_ERR_CUDA_SYNC;
    }
    return RANS_OK;
}

// Launches GEMV from an owned validated device snapshot.
extern "C" int rans32_launch_gemv_checked(
    const Rans32DeviceMatrix* mat,
    const float* d_x,
    uint64_t x_bytes,
    float* d_y,
    uint64_t y_bytes,
    uint32_t m_rows,
    cudaStream_t stream,
    int sync) {
    if (!check_matrix_valid(mat) || !d_x || !d_y) {
        return RANS_ERR_NULL_PTR;
    }
    if (!ptr_aligned(d_x, 4u) || !ptr_aligned(d_y, 4u)) {
        return RANS_ERR_ALIGNMENT;
    }
    if (m_rows != 1u && m_rows != 3u && m_rows != 4u) {
        return RANS_ERR_M_UNSUPPORTED;
    }
    uint64_t x_elems = 0u, need_x = 0u, y_elems = 0u, need_y = 0u;
    if (!mul_u64_checked(m_rows, mat->cols, &x_elems) ||
        !mul_u64_checked(x_elems, sizeof(float), &need_x) ||
        !mul_u64_checked(m_rows, mat->rows, &y_elems) ||
        !mul_u64_checked(y_elems, sizeof(float), &need_y)) {
        return RANS_ERR_EXTENT;
    }
    if (x_bytes < need_x || y_bytes < need_y) {
        return RANS_ERR_EXTENT;
    }
    if (!ranges_disjoint(d_y, need_y, d_x, need_x) ||
        !disjoint_from_matrix(mat, d_y, need_y)) {
        return RANS_ERR_ALIAS;
    }

    const uint32_t grid_x = grid_x_for_tiles(mat->num_tiles);
    if (grid_x == 0u || grid_x > 0x7FFFFFFFu) {
        return RANS_ERR_GRID_DIM;
    }
#ifndef RANS32_HOST_STUB_TEST
    const dim3 grid(grid_x, 1u, 1u);
    const dim3 block(BLOCK_THREADS, 1u, 1u);
    if (m_rows == 1u) {
        rans32_mxint8_gemv_m1_f32<<<grid, block, 0, stream>>>(
            mat->d_q_lut,
            mat->d_s_lut,
            mat->d_tiles,
            mat->d_q_words,
            mat->d_s_words,
            d_x,
            d_y,
            mat->num_tiles,
            mat->rows,
            mat->cols,
            mat->q_words_len,
            mat->s_words_len);
    } else if (m_rows == 3u) {
        rans32_mxint8_gemv_m3_f32<<<grid, block, 0, stream>>>(
            mat->d_q_lut,
            mat->d_s_lut,
            mat->d_tiles,
            mat->d_q_words,
            mat->d_s_words,
            d_x,
            d_y,
            mat->num_tiles,
            mat->rows,
            mat->cols,
            mat->q_words_len,
            mat->s_words_len);
    } else {
        rans32_mxint8_gemv_m4_f32<<<grid, block, 0, stream>>>(
            mat->d_q_lut,
            mat->d_s_lut,
            mat->d_tiles,
            mat->d_q_words,
            mat->d_s_words,
            d_x,
            d_y,
            mat->num_tiles,
            mat->rows,
            mat->cols,
            mat->q_words_len,
            mat->s_words_len);
    }
#endif
    if (cudaGetLastError() != cudaSuccess) {
        return RANS_ERR_CUDA_LAUNCH;
    }
    if (sync != 0 && cudaStreamSynchronize(stream) != cudaSuccess) {
        return RANS_ERR_CUDA_SYNC;
    }
    return RANS_OK;
}

} // namespace ling32_rans
