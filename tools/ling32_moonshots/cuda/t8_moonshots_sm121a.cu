// Blackwell sm_121a prototypes for Track 8 moonshots.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace t8 {

__device__ __constant__ float LM2_LUT[4] = {
    -1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};

constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

// Outward Higham gamma_6^(32) bound for 6-stage FP32 FWHT.
constexpr float GAMMA_6_F32_UP = 3.576281e-7f;
// Outward Higham gamma_14^(32) bound for PCA warp dot.
constexpr float GAMMA_14_F32_UP = 8.344658e-7f;
// Outward Higham gamma_256^(32) bound for group-256 residual dot.
constexpr float GAMMA_256_F32_UP = 1.525903e-5f;
// Half of smallest positive FP32 subnormal (2^-150).
constexpr double ETA32_HALF_D = 7.006492321624085e-46;
// Smallest positive FP64 subnormal (2^-1074).
constexpr double ETA64_UP_D = 4.9406564584124654e-324;
// Collective cancel sentinel beating all normal keys.
constexpr uint64_t STOP_CANCEL_KEY = 0xffffffff80000000ull;
// Collective invalid-ID sentinel beating cancel and normal keys.
constexpr uint64_t STOP_INVALID_ID_KEY = 0xffffffffffffffffull;

__device__ __forceinline__ double next_up_k(double x, uint64_t k) {
    if (isnan(x) || x == INFINITY) return x;
    if (x == -INFINITY) return -1.7976931348623157e+308;
    if (x == 0.0) x = 0.0;
    uint64_t b = static_cast<uint64_t>(__double_as_longlong(x));
    constexpr uint64_t INF_BITS = 0x7ff0000000000000ull;
    if ((b & 0x8000000000000000ull) == 0ull) {
        uint64_t nb = (b + k >= INF_BITS) ? INF_BITS : (b + k);
        return __longlong_as_double(static_cast<long long>(nb));
    }
    uint64_t mag = b & 0x7fffffffffffffffull;
    uint64_t nb = (mag > k) ? (b - k) : (k - mag);
    return __longlong_as_double(static_cast<long long>(nb));
}

__device__ __forceinline__ double next_down_pos_k(double x, uint64_t k) {
    if (!isfinite(x) || !(x > 0.0)) return 0.0;
    uint64_t b = static_cast<uint64_t>(__double_as_longlong(x));
    if (b <= k) return 0.0;
    return __longlong_as_double(static_cast<long long>(b - k));
}

// Outward upper bound on engine Philox4x32 Gumbel(0, 1) noise.
__device__ __forceinline__ double philox_gumbel_upper(uint64_t seed, uint64_t pos, uint32_t id) {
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
    // Exact 52-bit midpoint in (0, 1), bit-identical to engine/hooks/src/gumbel/mod.rs.
    double u = (static_cast<double>(bits) + 0.5) * (1.0 / static_cast<double>(1ull << 52));
    // Lower bound on (-log(u)) produces an upper bound on -log(-log(u)).
    double neg_lu_lo = next_down_pos_k(-log(u), 4);
    if (!(neg_lu_lo > 0.0)) return INFINITY;
    return next_up_k(-log(neg_lu_lo), 4);
}

// Certified upper bound on engine `weight(z, max_z, temp)` matching sample.rs::weight.
__device__ __forceinline__ float engine_weight_upper(double upper_z, float max_z, float temp) {
    if (!isfinite(upper_z) || isinf(temp)) return 1.0f;
    float uz = __double2float_ru(upper_z);
    if (!isfinite(uz) || uz >= max_z) return 1.0f;
    float x_up = __fdiv_ru(__fsub_ru(uz, max_z), temp);
    double x_clamped = fmax(static_cast<double>(x_up), -87.0);
    double w_d = __dmul_ru(exp(x_clamped), 1.0001);
    float w_f = __double2float_ru(w_d);
    return fminf(w_f, 1.0f);
}

// Register-only 64-point orthonormal FWHT across one full warp (2 elems/lane).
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

// Order-preserving non-NaN F32 map (`-0.0f` -> `+0.0f`, `NaN` -> `0`).
__device__ __forceinline__ uint32_t float_to_ord(float z) {
    if (isnan(z) || z == -INFINITY) return 0u;
    if (z == 0.0f) z = 0.0f;
    uint32_t b = __float_as_uint(z);
    uint32_t mask = (b & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return b ^ mask;
}

// Packs `(logit, id, stop)` into 8B `u64 MAX` key.
__device__ __forceinline__ uint64_t pack_eos_key(float z, uint32_t id, uint32_t stop_flag) {
    if (id > 0x7fffffffu) {
        return STOP_INVALID_ID_KEY;
    }
    if (stop_flag != 0u) {
        return STOP_CANCEL_KEY;
    }
    uint64_t inv_id = (~static_cast<uint64_t>(id)) & 0x7fffffffull;
    return (static_cast<uint64_t>(float_to_ord(z)) << 32) | inv_id;
}

}  // namespace t8

// Kernel 1: FWHT-64 and outward group-256 norms (`blockDim.x == 256`, `256|H`).
extern "C" __global__ __launch_bounds__(256, 4) void fwht64_norm_kernel(
    const float* __restrict__ x_perp,
    float* __restrict__ x_rot,
    float* __restrict__ g_norms_up,
    float* __restrict__ g_fwht_err_up,
    uint32_t hidden) {
    if (blockDim.x != 256u || (hidden & 255u) != 0u) return;

    __shared__ float sm_rot_ss[8];
    __shared__ float sm_in_ss[8];

    uint32_t local_warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t global_warp =
        (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x) >> 5;
    size_t base = static_cast<size_t>(global_warp) * 64u;
    bool active = (base + 64u) <= static_cast<size_t>(hidden);

    float in_ss = 0.0f;
    float rot_ss = 0.0f;
    if (active) {
        float v0 = x_perp[base + 2u * lane];
        float v1 = x_perp[base + 2u * lane + 1u];
        in_ss = __fmaf_ru(v0, v0, __fmul_ru(v1, v1));
        t8::warp_fwht64(v0, v1);
        x_rot[base + 2u * lane] = v0;
        x_rot[base + 2u * lane + 1u] = v1;
        rot_ss = __fmaf_ru(v0, v0, __fmul_ru(v1, v1));
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        in_ss = __fadd_ru(in_ss, __shfl_xor_sync(0xffffffffu, in_ss, d));
        rot_ss = __fadd_ru(rot_ss, __shfl_xor_sync(0xffffffffu, rot_ss, d));
    }
    if (lane == 0u) {
        sm_in_ss[local_warp] = in_ss;
        sm_rot_ss[local_warp] = rot_ss;
    }
    __syncthreads();

    // Threads 0 and 128 finalize the 2 block groups.
    if (lane == 0u && (local_warp & 3u) == 0u && active) {
        size_t grp = base >> 8;
        float g_in = __fadd_ru(__fadd_ru(sm_in_ss[local_warp], sm_in_ss[local_warp + 1u]),
                               __fadd_ru(sm_in_ss[local_warp + 2u], sm_in_ss[local_warp + 3u]));
        float g_rot = __fadd_ru(__fadd_ru(sm_rot_ss[local_warp], sm_rot_ss[local_warp + 1u]),
                                __fadd_ru(sm_rot_ss[local_warp + 2u], sm_rot_ss[local_warp + 3u]));
        float in_norm_up = __fsqrt_ru(g_in);
        float rot_norm_up = __fsqrt_ru(g_rot);
        float fwht_err = __fadd_ru(__fmul_ru(t8::GAMMA_6_F32_UP, in_norm_up), __uint_as_float(8u));
        g_norms_up[grp] = __fadd_ru(rot_norm_up, fwht_err);
        g_fwht_err_up[grp] = fwht_err;
    }
}

// Kernel 2: Outward PCA-256 FWHT Gumbel screen (`32|blockDim.x`, `256|H`).
extern "C" __global__ __launch_bounds__(256, 4) void pca256_gumbel_screen_kernel(
    const float* __restrict__ x_par,
    const float* __restrict__ x_rot,
    const float* __restrict__ g_norms_up,
    const int8_t* __restrict__ pca_q,
    const float* __restrict__ pca_scale,
    const float* __restrict__ pca_delta_up,
    const float* __restrict__ row_dr_norm_up,
    const float* __restrict__ row_aux_norm_up,
    const float* __restrict__ row_norm_up,
    const uint8_t* __restrict__ row_force_rescore,
    const uint8_t* __restrict__ res_codes,
    const __half* __restrict__ res_scales,
    const uint8_t* __restrict__ res_errs,
    float* __restrict__ upper_logit_out,
    double* __restrict__ upper_gumbel_out,
    uint32_t vocab_rank,
    uint32_t vocab_offset,
    uint32_t hidden,
    double mu_x,
    double mu_x_err_up,
    double x_norm_up,
    double x_par_norm_up,
    double dx_total_up,
    double fp_gamma_h_up,
    float err_step,
    float max_z,
    float fixed_scale,
    float temp,
    uint64_t seed,
    uint64_t pos) {
    if ((blockDim.x & 31u) != 0u || (hidden & 255u) != 0u) return;

    uint64_t warp =
        (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp >= static_cast<uint64_t>(vocab_rank)) return;

    if (row_force_rescore[warp] != 0u) {
        if (lane == 0u) {
            upper_logit_out[warp] = INFINITY;
            if (upper_gumbel_out != nullptr) upper_gumbel_out[warp] = INFINITY;
        }
        return;
    }

    // 1. PCA-256 INT8 dot and outward abs-sum.
    const int8_t* pq = pca_q + static_cast<size_t>(warp) * 256u;
    float acc_par = 0.0f;
    float abs_par = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        uint32_t idx = lane + k * 32u;
        float qf = static_cast<float>(pq[idx]);
        float xv = x_par[idx];
        acc_par = fmaf(qf, xv, acc_par);
        abs_par = __fmaf_ru(fabsf(qf), fabsf(xv), abs_par);
    }

    // 2. 2-bit FWHT residual dot and outward group bound.
    uint32_t groups = hidden >> 8;
    const uint8_t* rc = res_codes + static_cast<size_t>(warp) * (hidden >> 2);
    const __half* rs = res_scales + static_cast<size_t>(warp) * groups;
    const uint8_t* re = res_errs + static_cast<size_t>(warp) * groups;
    float acc_perp = 0.0f;
    float abs_perp = 0.0f;
    double bnd_perp = 0.0;
    double scale_sum_up = 0.0;
    for (uint32_t g = 0; g < groups; ++g) {
        float s = __half2float(rs[g]);
        float as = fabsf(s);
        uint32_t b_off = g * 64u + lane * 2u;
        uint16_t packed = static_cast<uint16_t>(rc[b_off]) |
                          (static_cast<uint16_t>(rc[b_off + 1u]) << 8);
        uint32_t x_off = g * 256u + lane * 8u;
        float g_dot = 0.0f;
        float g_abs = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t code = (packed >> (2u * j)) & 3u;
            float lv = t8::LM2_LUT[code];
            float xr = x_rot[x_off + j];
            g_dot = fmaf(lv, xr, g_dot);
            g_abs = __fmaf_ru(fabsf(lv), fabsf(xr), g_abs);
        }
        acc_perp = fmaf(s, g_dot, acc_perp);
        abs_perp = __fmaf_ru(as, g_abs, abs_perp);
        if (lane == 0u) {
            scale_sum_up = __dadd_ru(scale_sum_up, static_cast<double>(as));
            double unit_up =
                __dmul_ru(fmax(static_cast<double>(as), 1.0 / 4194304.0), static_cast<double>(err_step));
            double g_bnd = __dmul_ru(__dmul_ru(unit_up, static_cast<double>(re[g])),
                                     static_cast<double>(g_norms_up[g]));
            bnd_perp = __dadd_ru(bnd_perp, g_bnd);
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc_par += __shfl_xor_sync(0xffffffffu, acc_par, d);
        acc_perp += __shfl_xor_sync(0xffffffffu, acc_perp, d);
        abs_par = __fadd_ru(abs_par, __shfl_xor_sync(0xffffffffu, abs_par, d));
        abs_perp = __fadd_ru(abs_perp, __shfl_xor_sync(0xffffffffu, abs_perp, d));
    }

    if (lane == 0u) {
        double ps = static_cast<double>(pca_scale[warp]);
        double a_par = static_cast<double>(acc_par) * ps;
        double a_perp = static_cast<double>(acc_perp);
        double s1 = mu_x + a_par;
        double est = s1 + a_perp;

        // Outward FP32/FP64 evaluation slack with pre-scale underflow bounds.
        constexpr double U64_UNIT_D = 1.1102230246251565e-16;
        double abs_acc_par_ps = __dmul_ru(fabs(static_cast<double>(acc_par)), fabs(ps));
        double err_a_par_d = __dadd_ru(__dmul_ru(U64_UNIT_D, abs_acc_par_ps), t8::ETA64_UP_D);
        double err_s1_d =
            __dadd_ru(__dmul_ru(U64_UNIT_D, __dadd_ru(fabs(mu_x), fabs(a_par))), t8::ETA64_UP_D);
        double err_est_d =
            __dadd_ru(__dmul_ru(U64_UNIT_D, __dadd_ru(fabs(s1), fabs(a_perp))), t8::ETA64_UP_D);
        double err_d_sum = __dadd_ru(err_a_par_d, __dadd_ru(err_s1_d, err_est_d));

        double eval_par_inner = __dadd_ru(
            __dmul_ru(static_cast<double>(t8::GAMMA_14_F32_UP), static_cast<double>(abs_par)),
            __dmul_ru(288.0, t8::ETA32_HALF_D));
        double eval_par = __dmul_ru(fabs(ps), eval_par_inner);

        double sub_ops_perp = __dadd_ru(__dmul_ru(256.0, scale_sum_up),
                                        static_cast<double>(32u * groups + 31u));
        double sub_perp = __dmul_ru(__dadd_ru(1.0, static_cast<double>(t8::GAMMA_256_F32_UP)),
                                    __dmul_ru(sub_ops_perp, t8::ETA32_HALF_D));
        double eval_perp = __dadd_ru(
            __dmul_ru(static_cast<double>(t8::GAMMA_256_F32_UP), static_cast<double>(abs_perp)),
            sub_perp);
        double b_par = __dmul_ru(static_cast<double>(pca_delta_up[warp]), x_par_norm_up);
        double wn = static_cast<double>(row_norm_up[warp]);
        double prod = __dmul_ru(wn, x_norm_up);
        double b_bf16 = __dadd_ru(
            __dmul_ru(fp_gamma_h_up, prod),
            __dmul_ru(__dadd_ru(1.0, fp_gamma_h_up),
                      __dmul_ru(static_cast<double>(hidden), t8::ETA32_HALF_D)));
        double b_orth = __dadd_ru(__dmul_ru(static_cast<double>(row_dr_norm_up[warp]), x_norm_up),
                                  __dmul_ru(static_cast<double>(row_aux_norm_up[warp]), dx_total_up));
        double total_b = __dadd_ru(
            __dadd_ru(b_par, bnd_perp),
            __dadd_ru(__dadd_ru(b_orth, b_bf16),
                      __dadd_ru(__dadd_ru(mu_x_err_up, err_d_sum), __dadd_ru(eval_par, eval_perp))));

        bool overflow_guard =
            (groups > 240u) || (__dmul_ru(prod, __dadd_ru(1.0, fp_gamma_h_up)) >= 3.4028234e38);
        double upper_z = (overflow_guard || !isfinite(est) || !isfinite(total_b))
                             ? INFINITY
                             : __dadd_ru(est, total_b);
        upper_logit_out[warp] = __double2float_ru(upper_z);

        if (upper_gumbel_out != nullptr) {
            if (!isfinite(upper_z) || !(temp > 0.0f) || isnan(temp)) {
                upper_gumbel_out[warp] = INFINITY;
            } else {
                float w_up = t8::engine_weight_upper(upper_z, max_z, temp);
                uint64_t q_up = static_cast<uint64_t>(w_up * fixed_scale);
                if (q_up == 0ull) {
                    upper_gumbel_out[warp] = -INFINITY;
                } else {
                    double log_q_up = t8::next_up_k(log(static_cast<double>(q_up)), 4);
                    double g_up =
                        t8::philox_gumbel_upper(seed, pos, vocab_offset + static_cast<uint32_t>(warp));
                    upper_gumbel_out[warp] = __dadd_ru(log_q_up, g_up);
                }
            }
        }
    }
}

// Kernel 3: 1-warp 512-expert weight-ordered pruner (`grid=1`, `block=32`, `top_k<=32`).
extern "C" __global__ __launch_bounds__(32, 8) void tail_intersect_mask_kernel(
    const uint16_t* __restrict__ ids_in,
    const float* __restrict__ probs_in,
    const uint8_t* __restrict__ budgets,
    uint8_t* __restrict__ keep_mask,
    uint32_t m_rows,
    uint32_t top_k) {
    if (blockIdx.x != 0u || blockDim.x != 32u || m_rows == 0u || top_k == 0u || top_k > 32u) {
        return;
    }

    __shared__ uint32_t loaded[16];
    uint32_t lane = threadIdx.x;
    if (lane < 16u) loaded[lane] = 0u;
    __syncwarp();

    for (uint32_t r = 0; r < m_rows; ++r) {
        uint32_t b = budgets[r];
        if (lane == 0u) {
            uint32_t miss_mask = 0u;
            size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(top_k);
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t e = ids_in[row_off + k];
                if (e >= 512u) {
                    keep_mask[row_off + k] = 0u;
                    continue;
                }
                uint32_t w = e >> 5;
                uint32_t bit = 1u << (e & 31u);
                if ((loaded[w] & bit) != 0u) {
                    keep_mask[row_off + k] = 1u;
                } else {
                    keep_mask[row_off + k] = 0u;
                    miss_mask |= (1u << k);
                }
            }
            // Admit highest-weight unseen experts up to budget `b`.
            for (uint32_t step = 0; step < b && miss_mask != 0u; ++step) {
                uint32_t best_k = 32u;
                float best_p = -INFINITY;
                uint32_t best_e = 512u;
                for (uint32_t k = 0; k < top_k; ++k) {
                    if ((miss_mask & (1u << k)) == 0u) continue;
                    float p = probs_in[row_off + k];
                    uint32_t e = ids_in[row_off + k];
                    if (best_k == 32u || p > best_p || (p == best_p && e < best_e)) {
                        best_k = k;
                        best_p = p;
                        best_e = e;
                    }
                }
                if (best_k == 32u) break;
                miss_mask &= ~(1u << best_k);
                loaded[best_e >> 5] |= (1u << (best_e & 31u));
                keep_mask[row_off + best_k] = 1u;
            }
        }
        __syncwarp();
    }
}

// Kernel 4a: Pre-AR 8B EOS/cancel packer (`grid=1`, thread 0).
extern "C" __global__ __launch_bounds__(32, 8) void while_pack_key_kernel(
    const float* __restrict__ local_best_logit_ptr,
    const uint32_t* __restrict__ local_best_id_ptr,
    const uint32_t* __restrict__ host_cancel_ptr,
    uint64_t* __restrict__ send_key_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t local_cancel = (*host_cancel_ptr != 0u) ? 1u : 0u;
    *send_key_out = t8::pack_eos_key(*local_best_logit_ptr, *local_best_id_ptr, local_cancel);
}

// Kernel 4b: Post-AR WHILE step under replicated drafts.
extern "C" __global__ __launch_bounds__(32, 8) void while_eos_step_kernel(
    const uint64_t* __restrict__ reduced_key,
    const uint32_t* __restrict__ accepted_drafts,
    uint32_t accepted_count,
    uint32_t* __restrict__ iter_ptr,
    uint32_t* __restrict__ emitted_ptr,
    uint32_t* __restrict__ step_emitted_out,
    uint32_t* __restrict__ err_flag_out,
    uint32_t max_iters,
    uint32_t max_tokens,
    uint32_t eos_id,
    cudaGraphConditionalHandle while_handle) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    uint64_t key = *reduced_key;
    uint32_t invalid_err = (key == t8::STOP_INVALID_ID_KEY || eos_id > 0x7fffffffu) ? 1u : 0u;
    if (err_flag_out != nullptr) *err_flag_out = invalid_err;
    if (invalid_err != 0u) {
        *step_emitted_out = 0u;
        cudaGraphSetConditional(while_handle, 0u);
        return;
    }

    uint32_t remote_stop = static_cast<uint32_t>((key >> 31) & 1ull);
    uint32_t win_id = static_cast<uint32_t>((~key) & 0x7fffffffull);

    uint32_t prev_emitted = *emitted_ptr;
    uint32_t remaining = (prev_emitted < max_tokens) ? (max_tokens - prev_emitted) : 0u;
    uint32_t step_emitted = 0u;
    uint32_t stop = remote_stop;
    uint32_t prefix_stopped = 0u;

    for (uint32_t i = 0; i < accepted_count; ++i) {
        if (step_emitted >= remaining) {
            stop = 1u;
            prefix_stopped = 1u;
            break;
        }
        uint32_t tok = accepted_drafts[i];
        step_emitted += 1u;
        if (tok == eos_id) {
            stop = 1u;
            prefix_stopped = 1u;
            break;
        }
    }

    // Discard sentinel payload on stop and emit bonus otherwise.
    if (prefix_stopped == 0u && remote_stop == 0u) {
        if (step_emitted < remaining) {
            step_emitted += 1u;
            if (win_id == eos_id) stop = 1u;
        } else {
            stop = 1u;
        }
    }

    // Saturating increments prevent u32 wraparound.
    uint32_t next_emitted =
        (prev_emitted > 0xffffffffu - step_emitted) ? 0xffffffffu : (prev_emitted + step_emitted);
    uint32_t prev_iter = *iter_ptr;
    uint32_t next_iter = (prev_iter == 0xffffffffu) ? 0xffffffffu : (prev_iter + 1u);

    *emitted_ptr = next_emitted;
    *iter_ptr = next_iter;
    *step_emitted_out = step_emitted;

    if (next_emitted >= max_tokens) stop = 1u;
    unsigned int keep_going = (stop == 0u && next_iter < max_iters) ? 1u : 0u;
    cudaGraphSetConditional(while_handle, keep_going);
}
