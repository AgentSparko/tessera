// CUDA split-D tensor-core ragged flash prefill for D=512.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#if defined(X_BF16) && defined(Y_BF16)
#define F512_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define F512_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define F512_NAME(BASE) bf16y_##BASE
#else
#define F512_NAME(BASE) BASE
#endif

namespace {

constexpr u32 F512_D = 512u;
constexpr u32 F512_DW = 128u;
constexpr u32 F512_DT = F512_DW / 8u;
constexpr u32 F512_BQ = 32u;
constexpr u32 F512_THREADS = 256u;
constexpr float F512_LOG2E = 1.4426950408889634f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
constexpr bool F512_HAS_FP8 = true;
#else
constexpr bool F512_HAS_FP8 = false;
#endif

template <bool FP8> struct F512Elem { using type = u16; };
template <> struct F512Elem<true> { using type = u8; };

template <bool USE_FP8>
struct F512Smem {
    using Elem = typename F512Elem<USE_FP8>::type;
    static constexpr u32 BK = USE_FP8 ? 32u : 16u;
    static constexpr u32 NT = BK / 8u;
    alignas(16) Elem s_k[BK][F512_D];
    alignas(16) Elem s_v[BK][F512_D];
    union {
        float sc[2][4][NT][4][32];
        float qmax[2][4][16];
    };
    u32 slot_s[F512_BQ], pos_s[F512_BQ], from_s[F512_BQ], to_s[F512_BQ];
    u32 uniq_s[F512_BQ], n_uniq;
};

struct F512Args {
    const mma::x_t* q;
    const u8 *k_buf, *v_buf, *k_host, *v_host;
    const u32 *slots, *positions, *page_table;
    const float* sinks;
    mma::y_t* out;
    float scale;
    u32 rows, keys, context, heads, kv_heads, before, after, page_shift, sink_mode;
};

TESSERA_FN bool f512_ninf(float v) { return __float_as_uint(v) == 0xff800000u; }
TESSERA_FN float f512_rmax4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
TESSERA_FN float f512_rsum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

TESSERA_FN u32 f512_swz16(u32 r, u32 c) { return (r << 10u) + ((c ^ (r & 7u)) << 4u); }
TESSERA_FN u32 f512_swz8(u32 r, u32 c) { return (r << 9u) + ((c ^ (r & 7u)) << 4u); }

TESSERA_FN u32 f512_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    (void)lo; (void)hi; return 0u;
#endif
}

TESSERA_FN u32 f512_e4m3x4(float a, float b, float c, float d) {
    return f512_e4m3x2(a, b) | (f512_e4m3x2(c, d) << 16u);
}

TESSERA_FN void f512_mma_fp8(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}

// KV_FMT: f32(0), bf16(1), fp8(2), nvfp4(4).
template <u32 KV_FMT>
TESSERA_FN uint4 f512_ld8_bf16(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 1u) {
        return *reinterpret_cast<const uint4*>(buf + (off << 1u));
    } else if constexpr (KV_FMT == 2u) {
        uint2 raw = *reinterpret_cast<const uint2*>(buf + off);
        float4 lo = prim::from_e4m3x4(raw.x), hi = prim::from_e4m3x4(raw.y);
        return make_uint4(prim::to_bf16x2(lo.x, lo.y), prim::to_bf16x2(lo.z, lo.w),
                          prim::to_bf16x2(hi.x, hi.y), prim::to_bf16x2(hi.z, hi.w));
    } else if constexpr (KV_FMT == 4u) {
        float4 lo = prim::load_nvfp4x4(buf, off), hi = prim::load_nvfp4x4(buf, off + 4ull);
        return make_uint4(prim::to_bf16x2(lo.x, lo.y), prim::to_bf16x2(lo.z, lo.w),
                          prim::to_bf16x2(hi.x, hi.y), prim::to_bf16x2(hi.z, hi.w));
    } else {
        const float* p = reinterpret_cast<const float*>(buf + (off << 2u));
        float4 lo = *reinterpret_cast<const float4*>(p), hi = *reinterpret_cast<const float4*>(p + 4u);
        return make_uint4(prim::to_bf16x2(lo.x, lo.y), prim::to_bf16x2(lo.z, lo.w),
                          prim::to_bf16x2(hi.x, hi.y), prim::to_bf16x2(hi.z, hi.w));
    }
}

// Stages one BKx512 key or value tile with bank swizzle.
template <u32 KV_FMT, bool USE_FP8>
TESSERA_FN void f512_stage(
    typename F512Elem<USE_FP8>::type (&dst)[USE_FP8 ? 32u : 16u][F512_D],
    const F512Args& a, const u8* dev_buf, const u8* host_buf,
    u32 slot, u32 kvh, u32 k0, u32 kv_end, u32 tid) {
    constexpr u32 BK = USE_FP8 ? 32u : 16u;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 kt = (k0 < kv_end) ? min(kv_end - k0, BK) : 0u;
    if constexpr (USE_FP8) {
        u32 c = lane;
#pragma unroll
        for (u32 st = 0u; st < 4u; st++) {
            u32 r = warp + st * 8u;
            bool live = (r < kt);
            u64 row = 0ull;
            bool is_host = false;
            if (live) {
                if (a.page_shift == 0u) {
                    row = u64(slot) * a.context + u64(k0 + r);
                } else {
                    if (lane == 0u) row = kv_row_tier(a.page_table, slot, k0 + r, a.context, a.page_shift, is_host);
                    row = __shfl_sync(0xffffffffu, row, 0);
                    is_host = __shfl_sync(0xffffffffu, u32(is_host), 0) != 0u;
                }
            }
            u64 off = (row * a.kv_heads + kvh) * u64(F512_D) + u64(c << 4u);
            u32 sc = (c ^ (r & 7u)) << 4u;
            if (live && is_host) {
                *reinterpret_cast<uint4*>(&dst[r][sc]) = *reinterpret_cast<const uint4*>(host_buf + off);
            } else {
                attn_cp_async16(&dst[r][sc], live ? (dev_buf + off) : dev_buf, live ? 16u : 0u);
            }
        }
    } else {
        u32 c = tid & 63u, r0 = tid >> 6u;
#pragma unroll
        for (u32 st = 0u; st < 4u; st++) {
            u32 r = r0 + st * 4u;
            bool live = (r < kt);
            u64 row = 0ull;
            bool is_host = false;
            if (live) {
                if (a.page_shift == 0u) {
                    row = u64(slot) * a.context + u64(k0 + r);
                } else {
                    if (lane == 0u) row = kv_row_tier(a.page_table, slot, k0 + r, a.context, a.page_shift, is_host);
                    row = __shfl_sync(0xffffffffu, row, 0);
                    is_host = __shfl_sync(0xffffffffu, u32(is_host), 0) != 0u;
                }
            }
            u64 off = (row * a.kv_heads + kvh) * u64(F512_D) + u64(c << 3u);
            u32 sc = (c ^ (r & 7u)) << 3u;
            if constexpr (KV_FMT == 1u) {
                if (live && is_host) {
                    *reinterpret_cast<uint4*>(&dst[r][sc]) = *reinterpret_cast<const uint4*>(host_buf + (off << 1u));
                } else {
                    attn_cp_async16(&dst[r][sc], live ? (dev_buf + (off << 1u)) : dev_buf, live ? 16u : 0u);
                }
            } else {
                uint4 v = live ? f512_ld8_bf16<KV_FMT>(is_host ? host_buf : dev_buf, off) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&dst[r][sc]) = v;
            }
        }
    }
}

TESSERA_FN float f512_inv(
    float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 hq, u64 list) {
    bool seen = (l_sum > 0.0f);
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(hq) : list];
        if (!f512_ninf(sk)) {
            float sk2 = sk * F512_LOG2E;
            float best = seen ? fmaxf(m_max, sk2) : sk2;
            float corr = seen ? attn_exp2(m_max - best) : 0.0f;
            float denom = fmaf(l_sum, corr, attn_exp2(sk2 - best));
            return (seen && denom > 0.0f) ? (corr / denom) : 0.0f;
        }
    }
    return seen ? (1.0f / l_sum) : 0.0f;
}

template <bool USE_FP8>
TESSERA_FN void f512_store_row(
    const F512Args& a, const float o_acc[F512_DT][4], u32 idx0, u32 row, u32 hq, u32 dw,
    u32 t, float m_max, float l_sum) {
    u64 list = u64(row) * a.heads + hq;
    float inv = f512_inv(m_max, l_sum, a.sinks, a.sink_mode, hq, list);
    mma::y_t* op = a.out + list * u64(F512_D) + dw * F512_DW;
    if constexpr (USE_FP8) {
        float s = inv * (1.0f / 256.0f);
#pragma unroll
        for (u32 dp = 0u; dp < F512_DT / 2u; dp++) {
            u32 dt = dp * 2u;
            mma::store_y4(op + dp * 16u + (t << 2u), make_float4(
                o_acc[dt][idx0] * s, o_acc[dt + 1u][idx0] * s,
                o_acc[dt][idx0 + 1u] * s, o_acc[dt + 1u][idx0 + 1u] * s));
        }
    } else {
#pragma unroll
        for (u32 dt = 0u; dt < F512_DT; dt++) {
            mma::store_y2(op + dt * 8u + (t << 1u), o_acc[dt][idx0] * inv, o_acc[dt][idx0 + 1u] * inv);
        }
    }
}

// Loads 128 Q dims per warp into MMA fragments.
template <bool USE_FP8>
TESSERA_FN void f512_load_q(
    F512Smem<USE_FP8>& sm, const F512Args& a, u32 q0, u32 hq, u32 rg, u32 dw,
    u32 g, u32 t, u32 slot, u32 q_a[USE_FP8 ? 4u : 8u][4], float& qi0, float& qi1) {
    u32 ql0 = rg * 16u + g, ql1 = ql0 + 8u;
    u32 r0 = q0 + ql0, r1 = q0 + ql1;
    bool ok0 = (r0 < a.rows) && (sm.slot_s[ql0] == slot);
    bool ok1 = (r1 < a.rows) && (sm.slot_s[ql1] == slot);
    u64 q_stride = u64(a.heads) * u64(F512_D);
    const mma::x_t* qp0 = a.q + u64(ok0 ? r0 : 0u) * q_stride + u64(hq) * u64(F512_D) + dw * F512_DW;
    const mma::x_t* qp1 = a.q + u64(ok1 ? r1 : 0u) * q_stride + u64(hq) * u64(F512_D) + dw * F512_DW;
    if constexpr (USE_FP8) {
        float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            u32 c0 = ks * 32u + (t << 2u), c1 = c0 + 16u;
            if (ok0) {
                float4 a0 = mma::load_x4(qp0 + c0), b0 = mma::load_x4(qp0 + c1);
                am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
            }
            if (ok1) {
                float4 a1 = mma::load_x4(qp1 + c0), b1 = mma::load_x4(qp1 + c1);
                am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
                am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            }
        }
        am0 = f512_rmax4(am0);
        am1 = f512_rmax4(am1);
        if (t == 0u) {
            sm.qmax[rg][dw][g] = am0;
            sm.qmax[rg][dw][g + 8u] = am1;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(rg + 1u) : "memory");
        float gm0 = fmaxf(fmaxf(sm.qmax[rg][0][g], sm.qmax[rg][1][g]),
                          fmaxf(sm.qmax[rg][2][g], sm.qmax[rg][3][g]));
        float gm1 = fmaxf(fmaxf(sm.qmax[rg][0][g + 8u], sm.qmax[rg][1][g + 8u]),
                          fmaxf(sm.qmax[rg][2][g + 8u], sm.qmax[rg][3][g + 8u]));
        float sc0 = (gm0 > 1e-30f) ? (448.0f / gm0) : 1.0f;
        float sc1 = (gm1 > 1e-30f) ? (448.0f / gm1) : 1.0f;
        qi0 = (gm0 > 1e-30f) ? (gm0 / 448.0f) : 1.0f;
        qi1 = (gm1 > 1e-30f) ? (gm1 / 448.0f) : 1.0f;
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            u32 c0 = ks * 32u + (t << 2u), c1 = c0 + 16u;
            float4 a0 = ok0 ? mma::load_x4(qp0 + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b0 = ok0 ? mma::load_x4(qp0 + c1) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a1 = ok1 ? mma::load_x4(qp1 + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b1 = ok1 ? mma::load_x4(qp1 + c1) : make_float4(0.f, 0.f, 0.f, 0.f);
            q_a[ks][0] = f512_e4m3x4(a0.x * sc0, a0.y * sc0, a0.z * sc0, a0.w * sc0);
            q_a[ks][1] = f512_e4m3x4(a1.x * sc1, a1.y * sc1, a1.z * sc1, a1.w * sc1);
            q_a[ks][2] = f512_e4m3x4(b0.x * sc0, b0.y * sc0, b0.z * sc0, b0.w * sc0);
            q_a[ks][3] = f512_e4m3x4(b1.x * sc1, b1.y * sc1, b1.z * sc1, b1.w * sc1);
        }
    } else {
        qi0 = 1.0f;
        qi1 = 1.0f;
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
            u32 c = ks * 16u + (t << 1u);
            q_a[ks][0] = ok0 ? attn_load_pack2<true>(qp0 + c) : 0u;
            q_a[ks][1] = ok1 ? attn_load_pack2<true>(qp1 + c) : 0u;
            q_a[ks][2] = ok0 ? attn_load_pack2<true>(qp0 + c + 8u) : 0u;
            q_a[ks][3] = ok1 ? attn_load_pack2<true>(qp1 + c + 8u) : 0u;
        }
    }
}

template <u32 KV_FMT, bool ALLOW_FP8>
TESSERA_FN void f512_body(const F512Args& a) {
    constexpr bool USE_FP8 = ALLOW_FP8 && (KV_FMT == 2u) && F512_HAS_FP8;
    constexpr bool ASYNC_KV = USE_FP8 || (KV_FMT == 1u);
    constexpr u32 BK = USE_FP8 ? 32u : 16u;
    constexpr u32 NT = BK / 8u;
    constexpr u32 KS = USE_FP8 ? 4u : 8u;

    extern __shared__ __align__(16) unsigned char f512_smem[];
    auto& sm = *reinterpret_cast<F512Smem<USE_FP8>*>(f512_smem);

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 rg = warp >> 2u, dw = warp & 3u, g = lane >> 2u, t = lane & 3u;
    u32 q0 = blockIdx.x * F512_BQ, hq = blockIdx.y;
    if (q0 >= a.rows || hq >= a.heads) return;
    u32 kvh = hq / (a.heads / a.kv_heads);
    u32 live_q = min(a.rows - q0, F512_BQ);

    if (tid < F512_BQ) {
        if (tid < live_q) {
            u32 pos = a.positions[q0 + tid];
            sm.slot_s[tid] = a.slots[q0 + tid];
            sm.pos_s[tid] = pos;
            sm.from_s[tid] = (pos > a.before) ? (pos - a.before) : 0u;
            sm.to_s[tid] = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
        } else {
            sm.slot_s[tid] = 0xffffffffu;
            sm.pos_s[tid] = 0u;
            sm.from_s[tid] = 0u;
            sm.to_s[tid] = 0u;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        u32 nu = 0u;
        for (u32 i = 0u; i < live_q; i++) {
            u32 s = sm.slot_s[i];
            bool dup = false;
            for (u32 j = 0u; j < nu; j++) {
                if (sm.uniq_s[j] == s) { dup = true; break; }
            }
            if (!dup) sm.uniq_s[nu++] = s;
        }
        sm.n_uniq = nu;
    }
    __syncthreads();

    const u32 ktile = u32(__cvta_generic_to_shared(sm.s_k));
    const u32 vtile = u32(__cvta_generic_to_shared(sm.s_v));
    const u32 ql0 = rg * 16u + g, ql1 = ql0 + 8u;
    const u32 r0 = q0 + ql0, r1 = q0 + ql1;
    const u32 n_uniq = sm.n_uniq;

    for (u32 ui = 0u; ui < n_uniq; ui++) {
        u32 slot = sm.uniq_s[ui];
        u32 u_from = a.keys, u_to = 0u;
        u32 rg_max_f = 0u, rg_min_t = a.keys;
        bool rg_on = false, rg_all = true;
        for (u32 i = 0u; i < live_q; i++) {
            if (sm.slot_s[i] == slot) {
                u32 rf = sm.from_s[i], rt = sm.to_s[i];
                if (rt > rf) { u_from = min(u_from, rf); u_to = max(u_to, rt); }
            }
        }
        for (u32 i = 0u; i < 16u; i++) {
            u32 idx = rg * 16u + i;
            if (idx < live_q && sm.slot_s[idx] == slot) {
                rg_on = true;
                rg_max_f = max(rg_max_f, sm.from_s[idx]);
                rg_min_t = min(rg_min_t, sm.to_s[idx]);
            } else {
                rg_all = false;
            }
        }
        u32 from0 = (r0 < a.rows && sm.slot_s[ql0] == slot) ? sm.from_s[ql0] : 0u;
        u32 to0 = (r0 < a.rows && sm.slot_s[ql0] == slot) ? sm.to_s[ql0] : 0u;
        u32 from1 = (r1 < a.rows && sm.slot_s[ql1] == slot) ? sm.from_s[ql1] : 0u;
        u32 to1 = (r1 < a.rows && sm.slot_s[ql1] == slot) ? sm.to_s[ql1] : 0u;

        u32 q_a[KS][4];
        float qi0 = 1.0f, qi1 = 1.0f;
        if (rg_on) f512_load_q<USE_FP8>(sm, a, q0, hq, rg, dw, g, t, slot, q_a, qi0, qi1);
        float sl0 = a.scale * F512_LOG2E * qi0, sl1 = a.scale * F512_LOG2E * qi1;

        float o_acc[F512_DT][4];
#pragma unroll
        for (u32 i = 0u; i < F512_DT; i++) o_acc[i][0] = o_acc[i][1] = o_acc[i][2] = o_acc[i][3] = 0.0f;
        float m0 = attn_neg_inf(), m1 = attn_neg_inf(), l0 = 0.0f, l1 = 0.0f;

        if (u_from < u_to) {
            f512_stage<KV_FMT, USE_FP8>(sm.s_k, a, a.k_buf, a.k_host, slot, kvh, u_from, u_to, tid);
            if constexpr (ASYNC_KV) { attn_cp_commit(); attn_cp_wait0(); }
            __syncthreads();

            for (u32 k0 = u_from; k0 < u_to; k0 += BK) {
                f512_stage<KV_FMT, USE_FP8>(sm.s_v, a, a.v_buf, a.v_host, slot, kvh, k0, u_to, tid);
                if constexpr (ASYNC_KV) attn_cp_commit();

                u32 p_a[4];
                if (rg_on) {
                    float sc[NT][4];
#pragma unroll
                    for (u32 nt = 0u; nt < NT; nt++) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
                    if constexpr (USE_FP8) {
#pragma unroll
                        for (u32 ks = 0u; ks < 4u; ks++) {
#pragma unroll
                            for (u32 np = 0u; np < 2u; np++) {
                                u32 kb[4];
                                u32 kr = np * 16u + (lane & 7u) + ((lane >> 4u) << 3u);
                                u32 ch = dw * 8u + ks * 2u + ((lane >> 3u) & 1u);
                                attn_ldm_x4_s(kb, ktile + f512_swz8(kr, ch));
                                f512_mma_fp8(sc[np * 2u], q_a[ks], kb);
                                f512_mma_fp8(sc[np * 2u + 1u], q_a[ks], kb + 2u);
                            }
                        }
                    } else {
#pragma unroll
                        for (u32 ks = 0u; ks < 8u; ks++) {
                            u32 kb[4];
                            u32 kr = (lane & 7u) + ((lane >> 4u) << 3u);
                            u32 ch = dw * 16u + ks * 2u + ((lane >> 3u) & 1u);
                            attn_ldm_x4_s(kb, ktile + f512_swz16(kr, ch));
                            mma::mma_bf16_m16n8k16(sc[0], q_a[ks], kb);
                            mma::mma_bf16_m16n8k16(sc[1], q_a[ks], kb + 2u);
                        }
                    }
#pragma unroll
                    for (u32 nt = 0u; nt < NT; nt++) {
#pragma unroll
                        for (u32 e = 0u; e < 4u; e++) sm.sc[rg][dw][nt][e][lane] = sc[nt][e];
                    }
                    asm volatile("bar.sync %0, 128;" :: "r"(rg + 1u) : "memory");
                    bool fast = rg_all && (k0 >= rg_max_f) && (k0 + BK <= rg_min_t);
#pragma unroll
                    for (u32 nt = 0u; nt < NT; nt++) {
                        float s0 = (sm.sc[rg][0][nt][0][lane] + sm.sc[rg][1][nt][0][lane] +
                                    sm.sc[rg][2][nt][0][lane] + sm.sc[rg][3][nt][0][lane]) * sl0;
                        float s1 = (sm.sc[rg][0][nt][1][lane] + sm.sc[rg][1][nt][1][lane] +
                                    sm.sc[rg][2][nt][1][lane] + sm.sc[rg][3][nt][1][lane]) * sl0;
                        float s2 = (sm.sc[rg][0][nt][2][lane] + sm.sc[rg][1][nt][2][lane] +
                                    sm.sc[rg][2][nt][2][lane] + sm.sc[rg][3][nt][2][lane]) * sl1;
                        float s3 = (sm.sc[rg][0][nt][3][lane] + sm.sc[rg][1][nt][3][lane] +
                                    sm.sc[rg][2][nt][3][lane] + sm.sc[rg][3][nt][3][lane]) * sl1;
                        if (!fast) {
                            u32 j0 = k0 + nt * 8u + (t << 1u), j1 = j0 + 1u;
                            if (j0 < from0 || j0 >= to0) s0 = attn_neg_inf();
                            if (j1 < from0 || j1 >= to0) s1 = attn_neg_inf();
                            if (j0 < from1 || j0 >= to1) s2 = attn_neg_inf();
                            if (j1 < from1 || j1 >= to1) s3 = attn_neg_inf();
                        }
                        sc[nt][0] = s0; sc[nt][1] = s1; sc[nt][2] = s2; sc[nt][3] = s3;
                    }
                    float mx0 = attn_neg_inf(), mx1 = attn_neg_inf();
#pragma unroll
                    for (u32 nt = 0u; nt < NT; nt++) {
                        mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
                        mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
                    }
                    mx0 = f512_rmax4(mx0);
                    mx1 = f512_rmax4(mx1);
                    float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
                    float u0 = f512_ninf(n0) ? 0.0f : n0, u1 = f512_ninf(n1) ? 0.0f : n1;
                    float a0 = f512_ninf(m0) ? 0.0f : attn_exp2(m0 - u0);
                    float a1 = f512_ninf(m1) ? 0.0f : attn_exp2(m1 - u1);
                    m0 = n0; m1 = n1;
                    l0 *= a0; l1 *= a1;
                    if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                        for (u32 i = 0u; i < F512_DT; i++) { o_acc[i][0] *= a0; o_acc[i][1] *= a0; }
                    }
                    if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                        for (u32 i = 0u; i < F512_DT; i++) { o_acc[i][2] *= a1; o_acc[i][3] *= a1; }
                    }
                    float u0e = USE_FP8 ? (u0 - 8.0f) : u0, u1e = USE_FP8 ? (u1 - 8.0f) : u1;
                    float rs0 = 0.0f, rs1 = 0.0f;
                    if constexpr (USE_FP8) {
#pragma unroll
                        for (u32 nt = 0u; nt < 4u; nt++) {
                            float p0 = f512_ninf(sc[nt][0]) ? 0.0f : attn_exp2(sc[nt][0] - u0e);
                            float p1 = f512_ninf(sc[nt][1]) ? 0.0f : attn_exp2(sc[nt][1] - u0e);
                            float p2 = f512_ninf(sc[nt][2]) ? 0.0f : attn_exp2(sc[nt][2] - u1e);
                            float p3 = f512_ninf(sc[nt][3]) ? 0.0f : attn_exp2(sc[nt][3] - u1e);
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            u32 hi = nt & 2u, e0 = f512_e4m3x2(p0, p1), e1 = f512_e4m3x2(p2, p3);
                            if ((nt & 1u) == 0u) { p_a[hi] = e0; p_a[hi + 1u] = e1; }
                            else { p_a[hi] |= e0 << 16u; p_a[hi + 1u] |= e1 << 16u; }
                        }
                        rs0 *= (1.0f / 256.0f); rs1 *= (1.0f / 256.0f);
                    } else {
#pragma unroll
                        for (u32 nt = 0u; nt < 2u; nt++) {
                            float p0 = f512_ninf(sc[nt][0]) ? 0.0f : attn_exp2(sc[nt][0] - u0e);
                            float p1 = f512_ninf(sc[nt][1]) ? 0.0f : attn_exp2(sc[nt][1] - u0e);
                            float p2 = f512_ninf(sc[nt][2]) ? 0.0f : attn_exp2(sc[nt][2] - u1e);
                            float p3 = f512_ninf(sc[nt][3]) ? 0.0f : attn_exp2(sc[nt][3] - u1e);
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            p_a[nt * 2u] = prim::to_bf16x2(p0, p1);
                            p_a[nt * 2u + 1u] = prim::to_bf16x2(p2, p3);
                        }
                    }
                    l0 += f512_rsum4(rs0);
                    l1 += f512_rsum4(rs1);
                }

                if constexpr (ASYNC_KV) attn_cp_wait0();
                __syncthreads();

                u32 kn = k0 + BK;
                bool has_next = (kn < u_to);
                if (has_next) {
                    f512_stage<KV_FMT, USE_FP8>(sm.s_k, a, a.k_buf, a.k_host, slot, kvh, kn, u_to, tid);
                    if constexpr (ASYNC_KV) attn_cp_commit();
                }

                if (rg_on) {
                    if constexpr (USE_FP8) {
#pragma unroll
                        for (u32 dp = 0u; dp < F512_DT / 2u; dp++) {
                            u32 raw[4];
                            attn_ldm_x4_ts(raw, vtile + f512_swz8(lane, dw * 8u + dp));
                            u32 vb0[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
                            f512_mma_fp8(o_acc[dp * 2u], p_a, vb0);
                            u32 vb1[2] = {__byte_perm(raw[0], raw[1], 0x7531u), __byte_perm(raw[2], raw[3], 0x7531u)};
                            f512_mma_fp8(o_acc[dp * 2u + 1u], p_a, vb1);
                        }
                    } else {
                        u32 mi = lane >> 3u;
                        u32 vr = (mi & 1u) * 8u + (lane & 7u);
#pragma unroll
                        for (u32 dp = 0u; dp < F512_DT / 2u; dp++) {
                            u32 vb[4];
                            u32 ch = dw * 16u + dp * 2u + (mi >> 1u);
                            attn_ldm_x4_ts(vb, vtile + f512_swz16(vr, ch));
                            mma::mma_bf16_m16n8k16(o_acc[dp * 2u], p_a, vb);
                            mma::mma_bf16_m16n8k16(o_acc[dp * 2u + 1u], p_a, vb + 2u);
                        }
                    }
                }

                if (has_next) {
                    if constexpr (ASYNC_KV) attn_cp_wait0();
                    __syncthreads();
                }
            }
        }

        if (r0 < a.rows && sm.slot_s[ql0] == slot) f512_store_row<USE_FP8>(a, o_acc, 0u, r0, hq, dw, t, m0, l0);
        if (r1 < a.rows && sm.slot_s[ql1] == slot) f512_store_row<USE_FP8>(a, o_acc, 2u, r1, hq, dw, t, m1, l1);
        if (ui + 1u < n_uniq) __syncthreads();
    }
}

}  // namespace

#define F512_ENTRY(BASE, FMT, FP8, MB)                                                        \
extern "C" __global__ __launch_bounds__(F512_THREADS, MB) void F512_NAME(BASE)(               \
    const mma::x_t* q, const u8* k_buf, const u8* v_buf,                                      \
    const u32* slots, const u32* positions, const float* sinks,                               \
    const u32* page_table, mma::y_t* out, const u8* k_host, const u8* v_host,                 \
    float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 kv_heads,                    \
    u32 before, u32 after, u32 page_shift, u32 sink_mode) {                                   \
    F512Args args{q, k_buf, v_buf, k_host, v_host, slots, positions, page_table, sinks, out,  \
                  scale, rows, keys, context, heads, kv_heads, before, after,                 \
                  page_shift, sink_mode};                                                     \
    f512_body<FMT, FP8>(args);                                                                \
}

#ifndef F512_MIN_BLOCKS
#define F512_MIN_BLOCKS 1
#endif
#ifndef F512_FP8_MIN_BLOCKS
#define F512_FP8_MIN_BLOCKS 1
#endif

F512_ENTRY(tessera_flash512_f32, 0u, false, F512_MIN_BLOCKS)
F512_ENTRY(tessera_flash512_bf16, 1u, false, F512_MIN_BLOCKS)
F512_ENTRY(tessera_flash512_fp8, 2u, true, F512_FP8_MIN_BLOCKS)
F512_ENTRY(tessera_flash512_fp8_bf16, 2u, false, F512_MIN_BLOCKS)
F512_ENTRY(tessera_flash512_nvfp4, 4u, false, F512_MIN_BLOCKS)

#endif
