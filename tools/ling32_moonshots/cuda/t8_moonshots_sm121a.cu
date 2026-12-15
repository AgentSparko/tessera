// Clean-room Blackwell sm_121a prototypes for Track 8 moonshots.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace t8 {

__device__ __constant__ float LM2_LUT[4] = {
    -1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};

constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

// Stateless Philox4x32 Gumbel(0, 1) matching `engine/hooks/src/gumbel/mod.rs`.
__device__ __forceinline__ double philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t c0 = id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(PHILOX_M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(PHILOX_M1) * c2;
        uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = static_cast<uint32_t>(p1);
        uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = static_cast<uint32_t>(p0);
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    uint64_t bits = ((static_cast<uint64_t>(c0) << 20) ^ (static_cast<uint64_t>(c1) >> 12)) &
                    ((1ull << 52) - 1ull);
    double u = (static_cast<double>(bits) + 0.5) * (1.0 / static_cast<double>(1ull << 52));
    return -log(-log(u));
}

// Register-only 64-point orthonormal FWHT across one warp (2 elems/lane).
__device__ __forceinline__ void warp_fwht64(float& v0, float& v1) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        unsigned mask = 0xffffffffu;
        float o0 = __shfl_xor_sync(mask, v0, d);
        float o1 = __shfl_xor_sync(mask, v1, d);
        bool hi = (threadIdx.x & d) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
}

__device__ __forceinline__ uint32_t float_to_ord(float z) {
    if (isnan(z) || z == -INFINITY) return 0u;
    uint32_t b = __float_as_uint(z);
    uint32_t mask = (b & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return b ^ mask;
}

// Packs `(logit, id, stop)` into 8B `u64 MAX` key.
__device__ __forceinline__ uint64_t pack_eos_key(float z, uint32_t id, uint32_t stop_flag) {
    uint64_t inv_id = (~static_cast<uint64_t>(id)) & 0x7fffffffull;
    if (stop_flag != 0u) {
        return 0xffffffff80000000ull | inv_id;
    }
    return (static_cast<uint64_t>(float_to_ord(z)) << 32) | inv_id;
}

}  // namespace t8

// Kernel 1: FWHT-64 transform and group L2 norms.
extern "C" __global__ __launch_bounds__(256, 4) void fwht64_norm_kernel(
    const float* __restrict__ x_perp,
    float* __restrict__ x_rot,
    float* __restrict__ g_norms,
    uint32_t hidden) {
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base = warp * 64u;
    if (base >= hidden) return;

    float v0 = x_perp[base + 2u * lane];
    float v1 = x_perp[base + 2u * lane + 1u];
    t8::warp_fwht64(v0, v1);
    x_rot[base + 2u * lane] = v0;
    x_rot[base + 2u * lane + 1u] = v1;

    float ss = v0 * v0 + v1 * v1;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, d);
    }
    if (lane == 0u) {
        atomicAdd(g_norms + (base >> 8), ss);
    }
}

// Kernel 2: PCA-256 + 2-bit FWHT screen and Gumbel bound.
extern "C" __global__ __launch_bounds__(256, 4) void pca256_gumbel_screen_kernel(
    const float* __restrict__ x_par,
    const float* __restrict__ x_rot,
    const float* __restrict__ g_norms,
    const int8_t* __restrict__ pca_q,
    const float* __restrict__ pca_scale,
    const float* __restrict__ pca_delta,
    const uint8_t* __restrict__ res_codes,
    const __half* __restrict__ res_scales,
    const uint8_t* __restrict__ res_errs,
    float* __restrict__ upper_out,
    uint32_t vocab_rank,
    uint32_t vocab_offset,
    uint32_t hidden,
    float mu_x,
    float x_par_norm,
    float err_step,
    float temp,
    uint64_t seed,
    uint64_t pos) {
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp >= vocab_rank) return;

    // 1. PCA-256 INT8 dot (8 elements per lane).
    const int8_t* pq = pca_q + static_cast<size_t>(warp) * 256u;
    float acc_par = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        uint32_t idx = lane + k * 32u;
        acc_par = fmaf(static_cast<float>(pq[idx]), x_par[idx], acc_par);
    }

// 2. 2-bit FWHT residual dot and group L2 bound.
    uint32_t groups = hidden >> 8;
    const uint8_t* rc = res_codes + static_cast<size_t>(warp) * (hidden >> 2);
    const __half* rs = res_scales + static_cast<size_t>(warp) * groups;
    const uint8_t* re = res_errs + static_cast<size_t>(warp) * groups;
    float acc_perp = 0.0f;
    float bnd_perp = 0.0f;
    for (uint32_t g = 0; g < groups; ++g) {
        float s = __half2float(rs[g]);
        uint32_t b_off = g * 64u + lane * 2u;
        uint16_t packed = static_cast<uint16_t>(rc[b_off]) |
                          (static_cast<uint16_t>(rc[b_off + 1u]) << 8);
        uint32_t x_off = g * 256u + lane * 8u;
        float g_dot = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t code = (packed >> (2u * j)) & 3u;
            g_dot = fmaf(t8::LM2_LUT[code], x_rot[x_off + j], g_dot);
        }
        acc_perp = fmaf(s, g_dot, acc_perp);
        if (lane == 0u) {
            float unit = fmaxf(fabsf(s), 1.0f / 4194304.0f) * err_step;
            bnd_perp = fmaf(unit * static_cast<float>(re[g]), sqrtf(g_norms[g]), bnd_perp);
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc_par += __shfl_xor_sync(0xffffffffu, acc_par, d);
        acc_perp += __shfl_xor_sync(0xffffffffu, acc_perp, d);
    }

    if (lane == 0u) {
        float est = mu_x + acc_par * pca_scale[warp] + acc_perp;
        float bnd = pca_delta[warp] * x_par_norm + bnd_perp;
        float g_term = (temp > 0.0f)
                           ? static_cast<float>(
                                 static_cast<double>(temp) *
                                 t8::philox_gumbel(seed, pos, vocab_offset + warp))
                           : 0.0f;
        upper_out[warp] = est + bnd + g_term;
    }
}

// Kernel 3: 1-warp 512-expert DFlash2 tail-intersection bitmask pruner.
extern "C" __global__ __launch_bounds__(32, 8) void tail_intersect_mask_kernel(
    const uint16_t* __restrict__ ids_in,
    const uint8_t* __restrict__ budgets,
    uint8_t* __restrict__ keep_mask,
    uint32_t m_rows,
    uint32_t top_k) {
    __shared__ uint32_t loaded[16];
    uint32_t lane = threadIdx.x;
    if (lane < 16u) loaded[lane] = 0u;
    __syncwarp();

    for (uint32_t r = 0; r < m_rows; ++r) {
        uint32_t b = budgets[r];
        uint32_t added = 0u;
        if (lane == 0u) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t e = ids_in[r * top_k + k];
                uint32_t w = e >> 5;
                uint32_t bit = 1u << (e & 31u);
                if ((loaded[w] & bit) != 0u) {
                    keep_mask[r * top_k + k] = 1u;
                } else if (added < b) {
                    loaded[w] |= bit;
                    keep_mask[r * top_k + k] = 1u;
                    added++;
                } else {
                    keep_mask[r * top_k + k] = 0u;
                }
            }
        }
        __syncwarp();
    }
}

// Kernel 4: Blackwell sm_121a conditional WHILE step + EOS-in-bit-31 AR packer.
extern "C" __global__ __launch_bounds__(32, 8) void while_eos_step_kernel(
    const uint64_t* __restrict__ reduced_key,
    uint64_t* __restrict__ next_send_key,
    uint32_t* __restrict__ iter_ptr,
    uint32_t* __restrict__ emitted_ptr,
    const uint32_t* __restrict__ host_cancel_ptr,
    uint32_t max_iters,
    uint32_t max_tokens,
    uint32_t eos_id,
    float local_best_logit,
    uint32_t local_best_id,
    cudaGraphConditionalHandle while_handle) {
    if (threadIdx.x != 0u) return;

    uint64_t key = *reduced_key;
    uint32_t remote_stop = static_cast<uint32_t>((key >> 31) & 1ull);
    uint32_t win_id = static_cast<uint32_t>((~key) & 0x7fffffffull);
    uint32_t iter = *iter_ptr + 1u;
    uint32_t emitted = *emitted_ptr + 1u;
    *iter_ptr = iter;
    *emitted_ptr = emitted;

    uint32_t stop = remote_stop | static_cast<uint32_t>(win_id == eos_id) |
                    static_cast<uint32_t>(emitted >= max_tokens) | (*host_cancel_ptr != 0u);
    *next_send_key = t8::pack_eos_key(local_best_logit, local_best_id, stop);

    unsigned int keep_going = (stop == 0u && iter < max_iters) ? 1u : 0u;
    cudaGraphSetConditional(while_handle, keep_going);
}
