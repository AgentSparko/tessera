// Fused CUDA KDA vector-decay and b+f_a decode kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)

namespace {
using namespace tessera;

#ifndef KDA_DEC_WARPS
#define KDA_DEC_WARPS 2u
#endif
#ifndef KDA_DEC_BLK
#define KDA_DEC_BLK 4
#endif
#ifndef KDA_FAST_EXP
#define KDA_FAST_EXP 0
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
    w0 = prim::from_w8x4(q0); w1 = prim::from_w8x4(q1);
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
    float z = -((dot + bias) * a_exp);
#if KDA_FAST_EXP
    return __frcp_rn(1.0f + __expf(z)) * scale;
#else
    return (1.0f / (1.0f + expf(z))) * scale;
#endif
}

TESSERA_FN u32 kd_sw_k(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }
TESSERA_FN void kd_st2(u8* p, u64 idx, float v0, float v1, bool bf16) {
    if (bf16) *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(v0, v1);
    else *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + idx) = make_float2(v0, v1);
}

template <u32 TM, u32 NT, u32 BK>
TESSERA_FN void kd_decay_tc_body(
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ dt_bias,
    const u8* __restrict__ a_log, u8* __restrict__ out,
    u32 m, u32 n, u32 k, u32 head_dim, float scale, u32 flags) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr u32 BN = KDA_DEC_WARPS * 8u * NT, MT = TM / 16u;
    constexpr u32 Q4_ROW = BK >> 3u, Q4_SH = (BK == 128u) ? 4u : 3u, Q4_MK = Q4_ROW - 1u;
    constexpr u32 Q2_ROW = BK >> 1u, Q2_SH = (BK == 128u) ? 6u : 5u, Q2_MK = Q2_ROW - 1u;
    __shared__ alignas(16) u16 sm_x[TM][BK];
    __shared__ alignas(16) u16 sm_w[BN][BK];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 rg = lane >> 2u, col = (lane & 3u) << 1u;
    u64 m0 = u64(blockIdx.y) * u64(TM), n0 = u64(blockIdx.x) * u64(BN);
    if (m0 >= u64(m) || n0 >= u64(n)) return;
    u32 active_m = static_cast<u32>(min(u64(TM), u64(m) - m0));
    u32 active_n = static_cast<u32>(min(u64(BN), u64(n) - n0));
    bool x_bf16 = (flags & KD_X_BF16) != 0u;
    bool k_vec = ((k & 7u) == 0u);
    bool x_u4 = x_bf16 && k_vec && ((reinterpret_cast<u64>(x) & 15ull) == 0ull);
    bool w_u4 = k_vec && ((reinterpret_cast<u64>(w) & 15ull) == 0ull);
    float acc[MT][NT][4];
#pragma unroll
    for (u32 mt = 0u; mt < MT; mt++)
        for (u32 nt = 0u; nt < NT; nt++)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (u64 kb = 0ull; kb < u64(k); kb += u64(BK)) {
        u32 tk = static_cast<u32>(min(u64(BK), u64(k) - kb));
        if (tk == BK && x_u4) {
            uint4* sx4 = reinterpret_cast<uint4*>(sm_x);
            for (u32 q = tid; q < TM * Q4_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q4_SH, c8 = q & Q4_MK;
                uint4 v = (r < active_m)
                    ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(x) + (m0 + u64(r)) * u64(k) + kb + u64(c8 << 3u)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sx4[(r << Q4_SH) | (c8 ^ (r & 7u))] = v;
            }
        } else {
            for (u32 q = tid; q < TM * Q2_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q2_SH, c2 = (q & Q2_MK) << 1u;
                u32 pack = 0u;
                if (r < active_m && c2 < tk) {
                    u64 xi = (m0 + u64(r)) * u64(k) + kb + u64(c2);
                    float v0 = kd_ld1(x, xi, x_bf16);
                    float v1 = (c2 + 1u < tk) ? kd_ld1(x, xi + 1ull, x_bf16) : 0.0f;
                    pack = mma::f32x2_to_bf16x2(v0, v1);
                }
                *reinterpret_cast<u32*>(&sm_x[r][kd_sw_k(r, c2)]) = pack;
            }
        }
        if (tk == BK && w_u4) {
            uint4* sw4 = reinterpret_cast<uint4*>(sm_w);
            for (u32 q = tid; q < BN * Q4_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q4_SH, c8 = q & Q4_MK;
                uint4 v = (r < active_n)
                    ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(w) + (n0 + u64(r)) * u64(k) + kb + u64(c8 << 3u)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sw4[(r << Q4_SH) | (c8 ^ (r & 7u))] = v;
            }
        } else {
            for (u32 q = tid; q < BN * Q2_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q2_SH, c2 = (q & Q2_MK) << 1u;
                u32 pack = 0u;
                if (r < active_n && c2 < tk) {
                    const u16* wp = reinterpret_cast<const u16*>(w) + (n0 + u64(r)) * u64(k) + kb + u64(c2);
                    u16 h0 = __ldg(wp), h1 = (c2 + 1u < tk) ? __ldg(wp + 1u) : u16(0u);
                    pack = u32(h0) | (u32(h1) << 16u);
                }
                *reinterpret_cast<u32*>(&sm_w[r][kd_sw_k(r, c2)]) = pack;
            }
        }
        __syncthreads();
        u32 nsteps = (tk + 15u) >> 4u;
        for (u32 ks = 0u; ks < nsteps; ks++) {
            u32 k0 = (ks << 4u) + col, k8 = k0 + 8u;
            u32 b[NT][2];
#pragma unroll
            for (u32 nt = 0u; nt < NT; nt++) {
                u32 wr = (warp * NT + nt) * 8u + rg;
                b[nt][0] = *reinterpret_cast<const u32*>(&sm_w[wr][kd_sw_k(wr, k0)]);
                b[nt][1] = *reinterpret_cast<const u32*>(&sm_w[wr][kd_sw_k(wr, k8)]);
            }
#pragma unroll
            for (u32 mt = 0u; mt < MT; mt++) {
                u32 r0 = (mt << 4u) + rg, r1 = r0 + 8u;
                u32 a[4] = {
                    *reinterpret_cast<const u32*>(&sm_x[r0][kd_sw_k(r0, k0)]),
                    *reinterpret_cast<const u32*>(&sm_x[r1][kd_sw_k(r1, k0)]),
                    *reinterpret_cast<const u32*>(&sm_x[r0][kd_sw_k(r0, k8)]),
                    *reinterpret_cast<const u32*>(&sm_x[r1][kd_sw_k(r1, k8)])
                };
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) mma::mma_staged_m16n8k16(acc[mt][nt], a, b[nt]);
            }
        }
        if (kb + u64(BK) < u64(k)) __syncthreads();
    }
    bool bias_bf = (flags & KD_BIAS_BF16) != 0u, alog_bf = (flags & KD_ALOG_BF16) != 0u;
    bool out_bf = (flags & KD_OUT_BF16) != 0u, r_exp = (flags & KD_R_EXP) != 0u;
    bool vec_align = ((n & 1u) == 0u) && ((reinterpret_cast<u64>(out) & (out_bf ? 3ull : 7ull)) == 0ull);
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) {
        u64 c0 = n0 + u64((warp * NT + nt) * 8u + col), c1 = c0 + 1ull;
        if (c0 >= u64(n)) continue;
        float b0 = kd_ld1(dt_bias, c0, bias_bf);
        float ae0 = expf(kd_ld1(a_log, c0 / u64(head_dim), alog_bf));
        if (r_exp) ae0 = kd_round_bf16(ae0);
        bool has1 = (c1 < u64(n));
        float b1 = has1 ? kd_ld1(dt_bias, c1, bias_bf) : 0.0f;
        float ae1 = has1 ? ((c1 / u64(head_dim) == c0 / u64(head_dim)) ? ae0 : expf(kd_ld1(a_log, c1 / u64(head_dim), alog_bf))) : 0.0f;
        if (has1 && r_exp && (c1 / u64(head_dim) != c0 / u64(head_dim))) ae1 = kd_round_bf16(ae1);
        bool vec_out = has1 && vec_align;
#pragma unroll
        for (u32 mt = 0u; mt < MT; mt++) {
            u32 r0 = (mt << 4u) + rg, r1 = r0 + 8u;
            if (r0 < active_m) {
                float y0 = kd_epilogue(acc[mt][nt][0], b0, ae0, scale);
                float y1 = has1 ? kd_epilogue(acc[mt][nt][1], b1, ae1, scale) : 0.0f;
                u64 oi = (m0 + u64(r0)) * u64(n) + c0;
                if (vec_out) kd_st2(out, oi, y0, y1, out_bf);
                else { kd_st1(out, oi, y0, out_bf); if (has1) kd_st1(out, oi + 1ull, y1, out_bf); }
            }
            if (r1 < active_m) {
                float y0 = kd_epilogue(acc[mt][nt][2], b0, ae0, scale);
                float y1 = has1 ? kd_epilogue(acc[mt][nt][3], b1, ae1, scale) : 0.0f;
                u64 oi = (m0 + u64(r1)) * u64(n) + c0;
                if (vec_out) kd_st2(out, oi, y0, y1, out_bf);
                else { kd_st1(out, oi, y0, out_bf); if (has1) kd_st1(out, oi + 1ull, y1, out_bf); }
            }
        }
    }
#else
    (void)x; (void)w; (void)dt_bias; (void)a_log; (void)out;
    (void)m; (void)n; (void)k; (void)head_dim; (void)scale; (void)flags;
#endif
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
#define KD_TC_ENTRY(NAME, TM, NT, BK) extern "C" __global__ __launch_bounds__(KDA_DEC_THREADS, KDA_DEC_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ b, const u8* __restrict__ a, \
    u8* __restrict__ o, u32 m, u32 n, u32 k, u32 hd, float s, u32 f) { kd_decay_tc_body<TM, NT, BK>(x, w, b, a, o, m, n, k, hd, s, f); }
KD_TC_ENTRY(cuda_kda_dec_bf16_tc32, 32u, 1u, 128u)
KD_TC_ENTRY(cuda_kda_dec_bf16_tc64, 64u, 2u, 64u)
#undef KD_TC_ENTRY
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
