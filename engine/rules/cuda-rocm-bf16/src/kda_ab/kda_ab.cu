// Fused CUDA KDA vector-decay and b+f_a decode kernels.
#include <tessera/1/core>
#if defined(TESSERA_CUDA)

namespace {
using namespace tessera;

#ifndef KDA_DEC_WARPS
#define KDA_DEC_WARPS 2u
#endif
#ifndef KDA_DEC_BLK
#define KDA_DEC_BLK 4
#endif
#ifndef KDA_BFA_WARPS
#define KDA_BFA_WARPS 4u
#endif
#ifndef KDA_BFA_BLK
#define KDA_BFA_BLK 4
#endif
#ifndef KDA_BFA_ROWS
#define KDA_BFA_ROWS 1u
#endif
constexpr u32 KDA_DEC_THREADS = KDA_DEC_WARPS * 32u, KDA_BFA_THREADS = KDA_BFA_WARPS * 32u, KDA_SMEM_VECS = 36u;
constexpr u32 KD_X_BF16 = 1u, KD_BIAS_BF16 = 2u, KD_ALOG_BF16 = 4u, KD_OUT_BF16 = 8u, KD_R_EXP = 16u;
constexpr u32 KB_RATE_BF16 = 1u, KB_R_FA = 2u;

TESSERA_FN float kd_e8m0(u32 eb) {
    u32 bits = (eb == 0u) ? 0x00400000u : ((eb == 0xFFu) ? 0x7fc00000u : (eb << 23u));
    return __uint_as_float(bits);
}
TESSERA_FN float kd_round_bf16(float v) { return prim::from_bf16(prim::to_bf16(v)); }
TESSERA_FN float kd_ld1(const u8* p, u64 idx, bool bf16) {
    return bf16 ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(p) + idx))
                : __ldg(reinterpret_cast<const float*>(p) + idx);
}
TESSERA_FN float4 kd_bf16x4(uint2 r) {
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
}
TESSERA_FN float4 kd_ld4(const u8* p, u64 idx, bool bf16) {
    if (bf16) return kd_bf16x4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx)));
    return __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + idx));
}
TESSERA_FN void kd_st1(u8* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}
TESSERA_FN void kd_ld_mx8_8(const u8* q, bool safe_word, float sc, float4& w0, float4& w1) {
    u32 q0, q1;
    if (safe_word) {
        u64 addr = reinterpret_cast<u64>(q);
        const u32* ap = reinterpret_cast<const u32*>(addr & ~3ull);
        u32 sh = static_cast<u32>(addr & 3ull) << 3u;
        q0 = __ldg(ap);
        q1 = __ldg(ap + 1u);
        if (sh != 0u) {
            u32 t2 = __ldg(ap + 2u);
            q0 = __funnelshift_r(q0, q1, sh);
            q1 = __funnelshift_r(q1, t2, sh);
        }
    } else {
        q0 = u32(__ldg(q)) | (u32(__ldg(q + 1u)) << 8u) | (u32(__ldg(q + 2u)) << 16u) | (u32(__ldg(q + 3u)) << 24u);
        q1 = u32(__ldg(q + 4u)) | (u32(__ldg(q + 5u)) << 8u) | (u32(__ldg(q + 6u)) << 16u) | (u32(__ldg(q + 7u)) << 24u);
    }
    w0 = prim::from_e4m3x4(q0); w1 = prim::from_e4m3x4(q1);
    w0.x *= sc; w0.y *= sc; w0.z *= sc; w0.w *= sc;
    w1.x *= sc; w1.y *= sc; w1.z *= sc; w1.w *= sc;
}
TESSERA_FN void kd_ld_bf16_8(const u16* p, float4& w0, float4& w1) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    w0 = kd_bf16x4(make_uint2(raw.x, raw.y)); w1 = kd_bf16x4(make_uint2(raw.z, raw.w));
}
TESSERA_FN float kd_fma8(float acc, float4 w0, float4 w1, float4 x0, float4 x1) {
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc))));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
}
TESSERA_FN float kd_epilogue(float dot, float bias, float a_exp, float scale) {
    return (1.0f / (1.0f + expf(-((dot + bias) * a_exp)))) * scale;
}

template <bool W_MX8, u32 RM>
TESSERA_FN void kd_decay_body(
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ dt_bias,
    const u8* __restrict__ a_log, u8* __restrict__ out,
    u32 m, u32 n, u32 k, u32 head_dim, float scale, u32 flags) {
    __shared__ float4 sm_x[RM][KDA_SMEM_VECS];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 sub_col = lane >> 2u, sub_lane = lane & 3u;
    u64 col = u64(blockIdx.x) * u64(KDA_DEC_WARPS * 8u) + u64(warp * 8u + sub_col);
    u64 m0 = u64(blockIdx.y) * u64(RM);
    if (m0 >= u64(m)) return;
    u32 active_m = (RM == 1u) ? 1u : static_cast<u32>(min(u64(RM), u64(m) - m0));
    bool col_ok = col < u64(n), x_bf16 = (flags & KD_X_BF16) != 0u;
    u32 nblk = k >> 5u;
    u64 row_bytes = W_MX8 ? (u64(nblk) * 33ull) : (u64(k) * 2ull);
    const u8* w_row = col_ok ? (w + col * row_bytes) : nullptr;
    float acc[RM];
#pragma unroll
    for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;

    for (u64 k_base = 0ull; k_base < u64(k); k_base += 128ull) {
        u32 tile_k = static_cast<u32>(min(128ull, u64(k) - k_base));
        u32 vecs = tile_k >> 2u, total_vecs = active_m * vecs;
        for (u32 idx = tid; idx < total_vecs; idx += KDA_DEC_THREADS) {
            u32 r = idx / vecs, v = idx - r * vecs;
            u64 x_idx = (m0 + u64(r)) * u64(k) + k_base + u64(v << 2u);
            sm_x[r][(v >> 3u) * 9u + (v & 7u)] = kd_ld4(x, x_idx, x_bf16);
        }
        __syncthreads();
        if (col_ok) {
            if constexpr (W_MX8) {
                u32 g = static_cast<u32>(k_base >> 5u) + sub_lane;
                if (g < nblk) {
                    const u8* gp = w_row + u64(g) * 33ull;
                    float sc = kd_e8m0(__ldg(gp));
                    u32 sm_g = sub_lane * 9u;
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        bool safe = (col + 1ull < u64(n)) || (g + 1u < nblk) || (j < 3u);
                        float4 w0, w1;
                        kd_ld_mx8_8(gp + 1u + (j << 3u), safe, sc, w0, w1);
#pragma unroll
                        for (u32 r = 0u; r < RM; r++)
                            if (r < active_m) acc[r] = kd_fma8(acc[r], w0, w1, sm_x[r][sm_g + (j << 1u)], sm_x[r][sm_g + (j << 1u) + 1u]);
                    }
                }
            } else {
                const u16* wp = reinterpret_cast<const u16*>(w_row) + k_base;
                for (u32 j = sub_lane << 3u; j < tile_k; j += 32u) {
                    float4 w0, w1;
                    kd_ld_bf16_8(wp + j, w0, w1);
                    u32 sm_v = (j >> 5u) * 9u + ((j & 31u) >> 2u);
#pragma unroll
                    for (u32 r = 0u; r < RM; r++)
                        if (r < active_m) acc[r] = kd_fma8(acc[r], w0, w1, sm_x[r][sm_v], sm_x[r][sm_v + 1u]);
                }
            }
        }
        if (k_base + 128ull < u64(k)) __syncthreads();
    }
#pragma unroll
    for (u32 r = 0u; r < RM; r++) if (r < active_m) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
    }
    if (col_ok && sub_lane == 0u) {
        float bias = kd_ld1(dt_bias, col, (flags & KD_BIAS_BF16) != 0u);
        float a_exp = expf(kd_ld1(a_log, col / u64(head_dim), (flags & KD_ALOG_BF16) != 0u));
        if ((flags & KD_R_EXP) != 0u) a_exp = kd_round_bf16(a_exp);
        bool out_bf16 = (flags & KD_OUT_BF16) != 0u;
#pragma unroll
        for (u32 r = 0u; r < RM; r++)
            if (r < active_m) kd_st1(out, (m0 + u64(r)) * u64(n) + col, kd_epilogue(acc[r], bias, a_exp, scale), out_bf16);
    }
}

TESSERA_FN float kb_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

template <bool X_BF16, bool W_MX8>
TESSERA_FN void kb_run(
    const u8* __restrict__ x, const u8* __restrict__ w_fa, const u8* __restrict__ w_b,
    u8* __restrict__ fa_out, u8* __restrict__ rate_out, u32 n_fa, u32 n_b, u32 k, u32 flags) {
    __shared__ float sm[KDA_BFA_WARPS * KDA_BFA_ROWS];
    u64 bid = u64(blockIdx.x);
    if (bid >= u64(n_fa) + u64(n_b)) return;
    bool is_b = bid >= u64(n_fa);
    u64 col = is_b ? (bid - u64(n_fa)) : bid, cur_n = is_b ? u64(n_b) : u64(n_fa);
    const u8* w_raw = is_b ? w_b : w_fa;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float acc[KDA_BFA_ROWS];
#pragma unroll
    for (u32 r = 0u; r < KDA_BFA_ROWS; r++) acc[r] = 0.0f;

    if constexpr (W_MX8) {
        u32 nblk = k >> 5u, sub = lane & 3u, sub_off = sub << 3u;
        const u8* w_row = w_raw + col * (u64(nblk) * 33ull);
        u32 g_init = (warp << 3u) + (lane >> 2u), g_step = KDA_BFA_WARPS << 3u;
        for (u64 g = u64(g_init); g < u64(nblk); g += u64(g_step)) {
            const u8* gp = w_row + g * 33ull;
            float sc = kd_e8m0(__ldg(gp));
            bool safe = (col + 1ull < cur_n) || (g + 1ull < u64(nblk)) || (sub < 3u);
            float4 w0, w1;
            kd_ld_mx8_8(gp + 1u + sub_off, safe, sc, w0, w1);
            u64 k_off = (g << 5u) + u64(sub_off);
#pragma unroll
            for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
                u64 x_idx = u64(r) * u64(k) + k_off;
                acc[r] = kd_fma8(acc[r], w0, w1, kd_ld4(x, x_idx, X_BF16), kd_ld4(x, x_idx + 4ull, X_BF16));
            }
        }
    } else {
        const u16* w_row = reinterpret_cast<const u16*>(w_raw) + col * u64(k);
        u64 step = u64(KDA_BFA_THREADS) << 3u;
        for (u64 i = u64(tid) << 3u; i < u64(k); i += step) {
            float4 w0, w1;
            kd_ld_bf16_8(w_row + i, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
                u64 x_idx = u64(r) * u64(k) + i;
                acc[r] = kd_fma8(acc[r], w0, w1, kd_ld4(x, x_idx, X_BF16), kd_ld4(x, x_idx + 4ull, X_BF16));
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
        float ws = kb_warp_sum(acc[r]);
        if (lane == 0u) sm[warp * KDA_BFA_ROWS + r] = ws;
    }
    __syncthreads();
    if (tid < KDA_BFA_ROWS) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < KDA_BFA_WARPS; wi++) s += sm[wi * KDA_BFA_ROWS + tid];
        if (is_b) kd_st1(rate_out, u64(tid) * u64(n_b) + col, 1.0f / (1.0f + expf(-s)), (flags & KB_RATE_BF16) != 0u);
        else reinterpret_cast<float*>(fa_out)[u64(tid) * u64(n_fa) + col] = ((flags & KB_R_FA) != 0u) ? kd_round_bf16(s) : s;
    }
}
}  // namespace
using tessera::u32;
using tessera::u8;
#define KD_DEC_ENTRY(NAME, MX8, RM) extern "C" __global__ __launch_bounds__(KDA_DEC_THREADS, KDA_DEC_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ b, const u8* __restrict__ a, \
    u8* __restrict__ o, u32 m, u32 n, u32 k, u32 hd, float s, u32 f) { kd_decay_body<MX8, RM>(x, w, b, a, o, m, n, k, hd, s, f); }
KD_DEC_ENTRY(cuda_kda_dec_mx8_m1, true, 1u)
KD_DEC_ENTRY(cuda_kda_dec_mx8_m4, true, 4u)
KD_DEC_ENTRY(cuda_kda_dec_mx8_m8, true, 8u)
KD_DEC_ENTRY(cuda_kda_dec_bf16_m1, false, 1u)
KD_DEC_ENTRY(cuda_kda_dec_bf16_m4, false, 4u)
KD_DEC_ENTRY(cuda_kda_dec_bf16_m8, false, 8u)
#define KB_ENTRY(NAME, XBF, MX8) extern "C" __global__ __launch_bounds__(KDA_BFA_THREADS, KDA_BFA_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ wf, const u8* __restrict__ wb, u8* __restrict__ fo, \
    u8* __restrict__ ro, u32 nf, u32 nb, u32 k, u32 f) { kb_run<XBF, MX8>(x, wf, wb, fo, ro, nf, nb, k, f); }
KB_ENTRY(cuda_kda_bfa_mx8_f32, false, true)
KB_ENTRY(cuda_kda_bfa_mx8_bf16, true, true)
KB_ENTRY(cuda_kda_bfa_bf16_f32, false, false)
KB_ENTRY(cuda_kda_bfa_bf16_bf16, true, false)
#undef KD_DEC_ENTRY
#undef KB_ENTRY
#endif
