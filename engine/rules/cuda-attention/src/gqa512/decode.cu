// CUDA split-K GQA decode, verify, and merge for D=512.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef G512_DEC4_MIN_BLOCKS
#define G512_DEC4_MIN_BLOCKS 4
#endif
#ifndef G512_DEC8_MIN_BLOCKS
#define G512_DEC8_MIN_BLOCKS 2
#endif
#ifndef G512_VER_MIN_BLOCKS
#define G512_VER_MIN_BLOCKS 4
#endif
#ifndef G512_DEC16_MIN_BLOCKS
#define G512_DEC16_MIN_BLOCKS 2
#endif
#ifndef G512_MERGE_MIN_BLOCKS
#define G512_MERGE_MIN_BLOCKS 4
#endif
#ifndef G512_FAST_EXP2
#define G512_FAST_EXP2 1
#endif

#if defined(X_BF16) && defined(Y_BF16)
#define G512_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define G512_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define G512_NAME(BASE) bf16y_##BASE
#else
#define G512_NAME(BASE) BASE
#endif

#if defined(Y_BF16)
#define G512_MERGE_NAME bf16_tessera_gqa512_merge
#else
#define G512_MERGE_NAME tessera_gqa512_merge
#endif

namespace {

constexpr u32 G512_D = 512u;
constexpr u32 G512_STRIDE = 516u;
constexpr u32 G512_DEC4_THREADS = 128u;
constexpr u32 G512_DEC8_THREADS = 256u;
constexpr u32 G512_VER_THREADS = 128u;
constexpr u32 G512_DEC16_THREADS = 256u;
constexpr u32 G512_MERGE_THREADS = 256u;
constexpr float G512_LOG2E = 1.4426950408889634f;

struct G512Args {
    const mma::x_t* q;
    const u8 *k_buf, *v_buf, *k_host, *v_host;
    const u32 *slots, *positions, *page_table;
    const float* sinks;
    mma::y_t* out;
    float scale;
    u32 rows, keys, context, heads, kv_heads, splits, before, after, page_shift, sink_mode;
};

TESSERA_FN bool g512_live(float v) { return (__float_as_uint(v) & 0x7fffffffu) != 0u; }
TESSERA_FN bool g512_ninf(float v) { return __float_as_uint(v) == 0xff800000u; }

TESSERA_FN float g512_exp2(float x) {
#if G512_FAST_EXP2
    return attn_exp2(x);
#else
    return exp2f(x);
#endif
}

TESSERA_FN float g512_wsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

TESSERA_FN void g512_span(u32 from, u32 to, u32 splits, u32 sp, u32& ks, u32& ke) {
    u32 n = (to > from) ? (to - from) : 0u;
    u32 chunk = (n + splits - 1u) / splits;
    ks = from + sp * chunk;
    ke = (ks < to) ? ((ks + chunk < to) ? (ks + chunk) : to) : ks;
}

TESSERA_FN void g512_win(const G512Args& a, u32 pos, u32& from, u32& to) {
    from = (pos > a.before) ? (pos - a.before) : 0u;
    to = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
}

TESSERA_FN void g512_u4(const u8* p, u32 raw[4]) { mma::ld_nc_v4(p, raw); }

TESSERA_FN uint2 g512_u2(const u8* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

// KV_FMT: f32(0), bf16(1), fp8(2), nvfp4(4).
template <u32 KV_FMT, u32 CW>
TESSERA_FN void g512_ldkv(const u8* buf, u64 off, float dst[CW]) {
    if constexpr (KV_FMT == 0u) {
        u32 raw[4];
        g512_u4(buf + (off << 2u), raw);
        dst[0] = __uint_as_float(raw[0]); dst[1] = __uint_as_float(raw[1]);
        dst[2] = __uint_as_float(raw[2]); dst[3] = __uint_as_float(raw[3]);
    } else if constexpr (KV_FMT == 1u) {
        u32 raw[4];
        g512_u4(buf + (off << 1u), raw);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            dst[2u * i] = __uint_as_float(raw[i] << 16u);
            dst[2u * i + 1u] = __uint_as_float(raw[i] & 0xffff0000u);
        }
    } else if constexpr (KV_FMT == 2u) {
        if constexpr (CW == 8u) {
            uint2 raw = g512_u2(buf + off);
            float4 a = prim::from_e4m3x4(raw.x), b = prim::from_e4m3x4(raw.y);
            dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
            dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
        } else {
            u32 raw[4];
            g512_u4(buf + off, raw);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float4 v = prim::from_e4m3x4(raw[i]);
                dst[4u * i] = v.x; dst[4u * i + 1u] = v.y;
                dst[4u * i + 2u] = v.z; dst[4u * i + 3u] = v.w;
            }
        }
    } else {
        const u8* p = buf + (off >> 4u) * 9ull;
        float sc = prim::from_e4m3(p[0]);
        u32 bo = 1u + (static_cast<u32>(off & 15u) >> 1u);
#pragma unroll
        for (u32 i = 0u; i < (CW >> 1u); i++) {
            u32 b = p[bo + i];
            dst[2u * i] = prim::from_e2m1(b & 0xfu) * sc;
            dst[2u * i + 1u] = prim::from_e2m1(b >> 4u) * sc;
        }
    }
}

template <u32 CW>
TESSERA_FN void g512_ldq(const mma::x_t* qp, u64 off, float qs, float dst[CW]) {
#pragma unroll
    for (u32 k = 0u; k < CW; k += 4u) {
        float4 v = mma::load_x4(qp + off + k);
        dst[k] = v.x * qs; dst[k + 1u] = v.y * qs;
        dst[k + 2u] = v.z * qs; dst[k + 3u] = v.w * qs;
    }
}

TESSERA_FN void g512_step(float score, float& m, float& l, float& corr, float& wt) {
    bool drop = g512_ninf(score);
    bool seen = g512_live(l);
    float next = seen ? fmaxf(m, score) : score;
    corr = seen ? g512_exp2(m - next) : 0.0f;
    wt = drop ? 0.0f : g512_exp2(score - next);
    m = next;
    l = fmaf(l, corr, wt);
}

template <u32 NTH>
TESSERA_FN void g512_empty(const G512Args& a, u32 row, u32 kvh, u32 gqa, u32 sp, u32 tid) {
    for (u32 g = 0u; g < gqa; g++) {
        u64 list = u64(row) * a.heads + u64(kvh * gqa + g);
        if (a.splits == 1u) {
            mma::y_t* base = a.out + list * u64(G512_D);
            for (u32 q = tid; q < (G512_D >> 2u); q += NTH) {
                mma::store_y4(base + (q << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
            }
        } else {
            u64 pb = (list * a.splits + sp) * u64(G512_STRIDE);
            if (tid == 0u) {
                mma::store_y(a.out, pb + G512_D, attn_neg_inf());
                mma::store_y(a.out, pb + G512_D + 1u, 0.0f);
            }
            for (u32 q = tid; q < (G512_D >> 2u); q += NTH) {
                mma::store_y4(a.out + pb + (q << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
            }
        }
    }
}

// Reduces four partial vectors in smem to output.
template <u32 NTH>
TESSERA_FN void g512_finish(
    const G512Args& a, u32 row, u32 qh, u32 sp, u32 tid,
    const float sm_o[4][G512_D], const float sm_m[4], const float sm_l[4]) {
    __syncthreads();
    u64 list = u64(row) * a.heads + qh;
    float sk2 = attn_neg_inf();
    bool has_sk = false;
    if (a.splits == 1u && a.sink_mode > 0u) {
        float sk = a.sinks[(a.sink_mode == 1u) ? u64(qh) : list];
        has_sk = !g512_ninf(sk);
        sk2 = sk * G512_LOG2E;
    }
    float best = attn_neg_inf();
    bool any = false;
#pragma unroll
    for (u32 w = 0u; w < 4u; w++) {
        if (g512_live(sm_l[w])) {
            best = any ? fmaxf(best, sm_m[w]) : sm_m[w];
            any = true;
        }
    }
    if (has_sk) best = any ? fmaxf(best, sk2) : sk2;
    float sc[4], denom = has_sk ? g512_exp2(sk2 - best) : 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 4u; w++) {
        sc[w] = g512_live(sm_l[w]) ? g512_exp2(sm_m[w] - best) : 0.0f;
        denom = fmaf(sm_l[w], sc[w], denom);
    }
    float inv = (any && g512_live(denom)) ? (1.0f / denom) : 0.0f;
    u64 pb = (list * a.splits + sp) * u64(G512_STRIDE);
    if (a.splits > 1u && tid == 0u) {
        mma::store_y(a.out, pb + G512_D, any ? best : attn_neg_inf());
        mma::store_y(a.out, pb + G512_D + 1u, denom);
    }
    mma::y_t* dst = (a.splits == 1u) ? (a.out + list * u64(G512_D)) : (a.out + pb);
    for (u32 p = tid; p < (G512_D >> 1u); p += NTH) {
        u32 d = p << 1u;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            s0 = fmaf(sm_o[w][d], sc[w], s0);
            s1 = fmaf(sm_o[w][d + 1u], sc[w], s1);
        }
        if (a.splits == 1u) {
            mma::store_y2(dst + d, s0 * inv, s1 * inv);
        } else {
            mma::store_y2(dst + d, s0, s1);
        }
    }
    __syncthreads();
}

template <bool DEC8> struct G512DecSmem {
    union alignas(16) {
        float q[8][8][64];
        float o[4][G512_D];
    };
    float dot[4][2][2][8];
    float m[4], l[4];
};

template <> struct G512DecSmem<false> {
    union alignas(16) {
        float q[4][16][32];
        float o[4][G512_D];
    };
    float m[4], l[4];
};

static_assert(sizeof(G512DecSmem<false>) == 8224u, "dec4 smem size");
static_assert(sizeof(G512DecSmem<true>) == 16928u, "dec8 smem size");

// Single-row decode: GC=4 warps or GC=8 pairs.
template <u32 KV_FMT, bool DEC8>
TESSERA_FN void g512_dec(const G512Args& a) {
    constexpr u32 GC = DEC8 ? 8u : 4u;
    constexpr u32 D_PER = DEC8 ? 8u : 16u;
    constexpr u32 THREADS = DEC8 ? G512_DEC8_THREADS : G512_DEC4_THREADS;
    constexpr u32 HALVES = DEC8 ? 2u : 1u;
    constexpr u32 CW = (KV_FMT == 0u) ? 4u : ((!DEC8 && KV_FMT >= 2u) ? 16u : 8u);
    constexpr u32 NC = D_PER / CW;
    __shared__ G512DecSmem<DEC8> sm;

    u32 sp = blockIdx.x % a.splits, rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads, row = rk / a.kv_heads;
    if (row >= a.rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 pair = DEC8 ? (warp >> 1u) : warp, half = DEC8 ? (warp & 1u) : 0u;
    u32 gqa = a.heads / a.kv_heads, slot = a.slots[row], pos = a.positions[row];
    u32 from, to, ks, ke;
    g512_win(a, pos, from, to);
    g512_span(from, to, a.splits, sp, ks, ke);
    if (ks >= ke) {
        g512_empty<THREADS>(a, row, kvh, gqa, sp, tid);
        return;
    }
    float qs = a.scale * G512_LOG2E;
    u32 qcol = (half << 5u) | lane;
    for (u32 g0 = 0u; g0 < gqa; g0 += GC) {
        u32 gn = (gqa - g0 < GC) ? (gqa - g0) : GC;
        if (warp < gn) {
            u64 qb = (u64(row) * a.heads + u64(kvh * gqa + g0 + warp)) * u64(G512_D);
            float tmp[CW];
#pragma unroll
            for (u32 h = 0u; h < HALVES; h++) {
#pragma unroll
                for (u32 c = 0u; c < NC; c++) {
                    g512_ldq<CW>(a.q, qb + u64(h * 256u + c * (32u * CW) + lane * CW), qs, tmp);
#pragma unroll
                    for (u32 i = 0u; i < CW; i++) sm.q[warp][c * CW + i][(h << 5u) | lane] = tmp[i];
                }
            }
        }
        __syncthreads();

        float acc[GC][D_PER], m_g[GC], l_g[GC];
#pragma unroll
        for (u32 g = 0u; g < GC; g++) {
            m_g[g] = attn_neg_inf();
            l_g[g] = 0.0f;
#pragma unroll
            for (u32 k = 0u; k < D_PER; k++) acc[g][k] = 0.0f;
        }
        u32 iter = 0u;
        for (u32 t = ks + pair; t < ke; t += 4u, iter++) {
            bool is_host = false;
            u64 kr = kv_row_tier(a.page_table, slot, t, a.context, a.page_shift, is_host);
            const u8 *ks_p = is_host ? a.k_host : a.k_buf, *vs_p = is_host ? a.v_host : a.v_buf;
            u64 kb = (kr * a.kv_heads + kvh) * u64(G512_D) + u64(half) * 256ull;
            float dot[GC];
#pragma unroll
            for (u32 g = 0u; g < GC; g++) dot[g] = 0.0f;
#pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                float kv[CW];
                g512_ldkv<KV_FMT, CW>(ks_p, kb + u64(c * (32u * CW) + lane * CW), kv);
#pragma unroll
                for (u32 g = 0u; g < GC; g++) {
                    if (g < gn) {
#pragma unroll
                        for (u32 i = 0u; i < CW; i++) dot[g] = fmaf(sm.q[g][c * CW + i][qcol], kv[i], dot[g]);
                    }
                }
            }
            float corr[GC], wt[GC];
            if constexpr (DEC8) {
                u32 buf = iter & 1u;
#pragma unroll
                for (u32 g = 0u; g < GC; g++) {
                    if (g < gn) {
                        float s = g512_wsum(dot[g]);
                        if (lane == 0u) sm.dot[pair][buf][half][g] = s;
                    }
                }
                asm volatile("bar.sync %0, 64;" :: "r"(pair + 1u) : "memory");
#pragma unroll
                for (u32 g = 0u; g < GC; g++) {
                    corr[g] = 1.0f; wt[g] = 0.0f;
                    if (g < gn) {
                        float sc = sm.dot[pair][buf][0][g] + sm.dot[pair][buf][1][g];
                        g512_step(sc, m_g[g], l_g[g], corr[g], wt[g]);
                    }
                }
            } else {
#pragma unroll
                for (u32 g = 0u; g < GC; g++) {
                    corr[g] = 1.0f; wt[g] = 0.0f;
                    if (g < gn) g512_step(g512_wsum(dot[g]), m_g[g], l_g[g], corr[g], wt[g]);
                }
            }
#pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                float vv[CW];
                g512_ldkv<KV_FMT, CW>(vs_p, kb + u64(c * (32u * CW) + lane * CW), vv);
#pragma unroll
                for (u32 g = 0u; g < GC; g++) {
                    if (g < gn) {
#pragma unroll
                        for (u32 i = 0u; i < CW; i++) {
                            u32 idx = c * CW + i;
                            acc[g][idx] = fmaf(vv[i], wt[g], acc[g][idx] * corr[g]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (u32 g = 0u; g < gn; g++) {
#pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                u32 d0 = half * 256u + c * (32u * CW) + lane * CW;
#pragma unroll
                for (u32 i = 0u; i < CW; i++) sm.o[pair][d0 + i] = acc[g][c * CW + i];
            }
            if (half == 0u && lane == 0u) { sm.m[pair] = m_g[g]; sm.l[pair] = l_g[g]; }
            g512_finish<THREADS>(a, row, kvh * gqa + g0 + g, sp, tid, sm.o, sm.m, sm.l);
        }
    }
}

template <u32 KV_FMT> TESSERA_FN void g512_dec4(const G512Args& a) { g512_dec<KV_FMT, false>(a); }
template <u32 KV_FMT> TESSERA_FN void g512_dec8(const G512Args& a) { g512_dec<KV_FMT, true>(a); }

template <u32 CW, u32 NC>
TESSERA_FN void g512_wwrite(
    const G512Args& a, u32 row, u32 qh, u32 sp, u32 lane, float mv, float lv, const float acc[16]) {
    u64 list = u64(row) * a.heads + qh;
    bool seen = g512_live(lv);
    if (a.splits == 1u) {
        float best = mv, denom = lv, corr = 1.0f;
        if (a.sink_mode > 0u) {
            float sk = a.sinks[(a.sink_mode == 1u) ? u64(qh) : list];
            if (!g512_ninf(sk)) {
                float sk2 = sk * G512_LOG2E;
                best = seen ? fmaxf(mv, sk2) : sk2;
                corr = seen ? g512_exp2(mv - best) : 0.0f;
                denom = fmaf(lv, corr, g512_exp2(sk2 - best));
            }
        }
        float sc = (seen && g512_live(denom)) ? (corr / denom) : 0.0f;
        mma::y_t* dst = a.out + list * u64(G512_D);
#pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 d0 = c * (32u * CW) + lane * CW;
#pragma unroll
            for (u32 i = 0u; i < CW; i += 4u) {
                u32 k = c * CW + i;
                mma::store_y4(dst + d0 + i,
                    make_float4(acc[k] * sc, acc[k + 1u] * sc, acc[k + 2u] * sc, acc[k + 3u] * sc));
            }
        }
    } else {
        u64 pb = (list * a.splits + sp) * u64(G512_STRIDE);
        if (lane == 0u) {
            mma::store_y(a.out, pb + G512_D, seen ? mv : attn_neg_inf());
            mma::store_y(a.out, pb + G512_D + 1u, lv);
        }
        mma::y_t* dst = a.out + pb;
#pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 d0 = c * (32u * CW) + lane * CW;
#pragma unroll
            for (u32 i = 0u; i < CW; i += 4u) {
                u32 k = c * CW + i;
                mma::store_y4(dst + d0 + i, make_float4(acc[k], acc[k + 1u], acc[k + 2u], acc[k + 3u]));
            }
        }
    }
}

template <u32 KV_FMT, u32 CW, u32 NC, bool FROM_SMEM>
TESSERA_FN void g512_ver_step(
    u32 gn, u32 lane, const float qv[2][16], const float* sk, const float* sv,
    const u8* ks_p, const u8* vs_p, u64 kb,
    float m_g[2], float l_g[2], float acc[2][16]) {
    float dot[2] = {0.f, 0.f};
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        u32 d0 = c * (32u * CW) + lane * CW;
        float kv[CW];
        if constexpr (FROM_SMEM) {
#pragma unroll
            for (u32 i = 0u; i < CW; i++) kv[i] = sk[d0 + i];
        } else {
            g512_ldkv<KV_FMT, CW>(ks_p, kb + u64(d0), kv);
        }
#pragma unroll
        for (u32 i = 0u; i < CW; i++) {
            u32 k = c * CW + i;
            dot[0] = fmaf(qv[0][k], kv[i], dot[0]);
            if (gn > 1u) dot[1] = fmaf(qv[1][k], kv[i], dot[1]);
        }
    }
    float corr[2], wt[2];
    g512_step(g512_wsum(dot[0]), m_g[0], l_g[0], corr[0], wt[0]);
    if (gn > 1u) g512_step(g512_wsum(dot[1]), m_g[1], l_g[1], corr[1], wt[1]);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        u32 d0 = c * (32u * CW) + lane * CW;
        float vv[CW];
        if constexpr (FROM_SMEM) {
#pragma unroll
            for (u32 i = 0u; i < CW; i++) vv[i] = sv[d0 + i];
        } else {
            g512_ldkv<KV_FMT, CW>(vs_p, kb + u64(d0), vv);
        }
#pragma unroll
        for (u32 i = 0u; i < CW; i++) {
            u32 k = c * CW + i;
            acc[0][k] = fmaf(vv[i], wt[0], acc[0][k] * corr[0]);
            if (gn > 1u) acc[1][k] = fmaf(vv[i], wt[1], acc[1][k] * corr[1]);
        }
    }
}

// Four-row shared-KV verify attention, one row per warp, GC=2.
template <u32 KV_FMT>
TESSERA_FN void g512_verify(const G512Args& a) {
    constexpr u32 CW = (KV_FMT == 0u) ? 4u : ((KV_FMT == 1u) ? 8u : 16u);
    constexpr u32 NC = 16u / CW;
    __shared__ float sm_k[4][G512_D];
    __shared__ float sm_v[4][G512_D];
    __shared__ u32 sm_slot[4], sm_pos[4];

    u32 sp = blockIdx.x % a.splits, rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads, row0 = (rk / a.kv_heads) * 4u;
    if (row0 >= a.rows) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 row = row0 + warp, rn = (a.rows - row0 < 4u) ? (a.rows - row0) : 4u;
    bool live = (warp < rn);
    if (lane == 0u) {
        sm_slot[warp] = live ? a.slots[row] : 0u;
        sm_pos[warp] = live ? a.positions[row] : 0u;
    }
    __syncthreads();

    u32 slot0 = sm_slot[0], u_from = a.keys, u_to = 0u;
    bool same = true;
    for (u32 w = 0u; w < rn; w++) {
        if (sm_slot[w] != slot0) same = false;
        u32 fw, tw;
        g512_win(a, sm_pos[w], fw, tw);
        if (fw < u_from) u_from = fw;
        if (tw > u_to) u_to = tw;
    }
    u32 gqa = a.heads / a.kv_heads, slot_w = sm_slot[warp], pos_w = sm_pos[warp];
    u32 my_from, my_to, ks, ke;
    g512_win(a, pos_w, my_from, my_to);
    g512_span(same ? u_from : my_from, same ? u_to : my_to, a.splits, sp, ks, ke);
    float qs = a.scale * G512_LOG2E;

    for (u32 g0 = 0u; g0 < gqa; g0 += 2u) {
        u32 gn = (gqa - g0 < 2u) ? (gqa - g0) : 2u;
        float qv[2][16], acc[2][16], m_g[2], l_g[2];
#pragma unroll
        for (u32 g = 0u; g < 2u; g++) {
            m_g[g] = attn_neg_inf(); l_g[g] = 0.0f;
#pragma unroll
            for (u32 k = 0u; k < 16u; k++) { qv[g][k] = 0.0f; acc[g][k] = 0.0f; }
            if (live && g < gn) {
                u64 qb = (u64(row) * a.heads + u64(kvh * gqa + g0 + g)) * u64(G512_D);
                float tmp[CW];
#pragma unroll
                for (u32 c = 0u; c < NC; c++) {
                    g512_ldq<CW>(a.q, qb + u64(c * (32u * CW) + lane * CW), qs, tmp);
#pragma unroll
                    for (u32 i = 0u; i < CW; i++) qv[g][c * CW + i] = tmp[i];
                }
            }
        }
        if (same) {
            for (u32 t0 = ks; t0 < ke; t0 += 4u) {
                u32 tk = t0 + warp;
                if (tk < ke) {
                    bool is_host = false;
                    u64 kr = kv_row_tier(a.page_table, slot0, tk, a.context, a.page_shift, is_host);
                    const u8 *ks_p = is_host ? a.k_host : a.k_buf, *vs_p = is_host ? a.v_host : a.v_buf;
                    u64 kb = (kr * a.kv_heads + kvh) * u64(G512_D);
                    float tmp[CW];
#pragma unroll
                    for (u32 c = 0u; c < NC; c++) {
                        u32 d0 = c * (32u * CW) + lane * CW;
                        g512_ldkv<KV_FMT, CW>(ks_p, kb + u64(d0), tmp);
#pragma unroll
                        for (u32 i = 0u; i < CW; i++) sm_k[warp][d0 + i] = tmp[i];
                        g512_ldkv<KV_FMT, CW>(vs_p, kb + u64(d0), tmp);
#pragma unroll
                        for (u32 i = 0u; i < CW; i++) sm_v[warp][d0 + i] = tmp[i];
                    }
                }
                __syncthreads();
                if (live) {
                    u32 tn = (ke - t0 < 4u) ? (ke - t0) : 4u;
                    for (u32 j = 0u; j < tn; j++) {
                        u32 t = t0 + j;
                        if (t < my_from || t >= my_to) continue;
                        g512_ver_step<KV_FMT, CW, NC, true>(
                            gn, lane, qv, sm_k[j], sm_v[j], nullptr, nullptr, 0ull, m_g, l_g, acc);
                    }
                }
                __syncthreads();
            }
        } else if (live) {
            for (u32 t = ks; t < ke; t++) {
                bool is_host = false;
                u64 kr = kv_row_tier(a.page_table, slot_w, t, a.context, a.page_shift, is_host);
                const u8 *ks_p = is_host ? a.k_host : a.k_buf, *vs_p = is_host ? a.v_host : a.v_buf;
                u64 kb = (kr * a.kv_heads + kvh) * u64(G512_D);
                g512_ver_step<KV_FMT, CW, NC, false>(
                    gn, lane, qv, nullptr, nullptr, ks_p, vs_p, kb, m_g, l_g, acc);
            }
        }
        if (live) {
            g512_wwrite<CW, NC>(a, row, kvh * gqa + g0, sp, lane, m_g[0], l_g[0], acc[0]);
            if (gn > 1u) g512_wwrite<CW, NC>(a, row, kvh * gqa + g0 + 1u, sp, lane, m_g[1], l_g[1], acc[1]);
        }
    }
}

// Single-pass 16-head GQA decode/verify sharing 4 KV tokens in SMEM.
template <u32 KV_FMT>
TESSERA_FN void g512_dec16(const G512Args& a) {
    constexpr u32 CW = (KV_FMT == 0u) ? 4u : ((KV_FMT == 1u) ? 8u : 16u);
    constexpr u32 NC = 16u / CW;
    __shared__ float sm_k[4][G512_D];
    __shared__ float sm_v[4][G512_D];

    u32 sp = blockIdx.x % a.splits, rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads, row = rk / a.kv_heads;
    if (row >= a.rows) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 gqa = a.heads / a.kv_heads, slot = a.slots[row], pos = a.positions[row];
    u32 from, to, ks, ke;
    g512_win(a, pos, from, to);
    g512_span(from, to, a.splits, sp, ks, ke);
    float qs = a.scale * G512_LOG2E;

    for (u32 g0 = 0u; g0 < gqa; g0 += 16u) {
        u32 wg0 = g0 + (warp << 1u);
        u32 gn = (wg0 < gqa) ? ((gqa - wg0 < 2u) ? (gqa - wg0) : 2u) : 0u;
        float qv[2][16], acc[2][16], m_g[2], l_g[2];
#pragma unroll
        for (u32 g = 0u; g < 2u; g++) {
            m_g[g] = attn_neg_inf(); l_g[g] = 0.0f;
#pragma unroll
            for (u32 k = 0u; k < 16u; k++) { qv[g][k] = 0.0f; acc[g][k] = 0.0f; }
            if (g < gn) {
                u64 qb = (u64(row) * a.heads + u64(kvh * gqa + wg0 + g)) * u64(G512_D);
                float tmp[CW];
#pragma unroll
                for (u32 c = 0u; c < NC; c++) {
                    g512_ldq<CW>(a.q, qb + u64(c * (32u * CW) + lane * CW), qs, tmp);
#pragma unroll
                    for (u32 i = 0u; i < CW; i++) qv[g][c * CW + i] = tmp[i];
                }
            }
        }
        for (u32 t0 = ks; t0 < ke; t0 += 4u) {
            u32 tk = t0 + (warp & 3u);
            if (tk < ke) {
                bool is_host = false;
                u64 kr = kv_row_tier(a.page_table, slot, tk, a.context, a.page_shift, is_host);
                const u8* buf = (warp < 4u) ? (is_host ? a.k_host : a.k_buf)
                                            : (is_host ? a.v_host : a.v_buf);
                float* dst_sm = (warp < 4u) ? sm_k[warp] : sm_v[warp - 4u];
                u64 kb = (kr * a.kv_heads + kvh) * u64(G512_D);
                float tmp[CW];
#pragma unroll
                for (u32 c = 0u; c < NC; c++) {
                    u32 d0 = c * (32u * CW) + lane * CW;
                    g512_ldkv<KV_FMT, CW>(buf, kb + u64(d0), tmp);
#pragma unroll
                    for (u32 i = 0u; i < CW; i++) dst_sm[d0 + i] = tmp[i];
                }
            }
            __syncthreads();
            if (gn > 0u) {
                u32 tn = (ke - t0 < 4u) ? (ke - t0) : 4u;
                for (u32 j = 0u; j < tn; j++) {
                    g512_ver_step<KV_FMT, CW, NC, true>(
                        gn, lane, qv, sm_k[j], sm_v[j], nullptr, nullptr, 0ull, m_g, l_g, acc);
                }
            }
            __syncthreads();
        }
        if (gn > 0u) {
            g512_wwrite<CW, NC>(a, row, kvh * gqa + wg0, sp, lane, m_g[0], l_g[0], acc[0]);
            if (gn > 1u) g512_wwrite<CW, NC>(a, row, kvh * gqa + wg0 + 1u, sp, lane, m_g[1], l_g[1], acc[1]);
        }
    }
}

}  // namespace

#define G512_ENTRY(BASE, BODY, FMT, TH, MB)                                                  \
extern "C" __global__ __launch_bounds__(TH, MB) void G512_NAME(BASE)(                        \
    const mma::x_t* q, const u8* k_buf, const u8* v_buf,                                     \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const u32* page_table, mma::y_t* out, const u8* k_host, const u8* v_host,                \
    float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 kv_heads,                   \
    u32 splits, u32 before, u32 after, u32 page_shift, u32 sink_mode) {                      \
    G512Args args{q, k_buf, v_buf, k_host, v_host, slots, positions, page_table, sinks, out, \
                  scale, rows, keys, context, heads, kv_heads, splits, before, after,        \
                  page_shift, sink_mode};                                                    \
    BODY<FMT>(args);                                                                         \
}

G512_ENTRY(tessera_gqa512_dec4_f32, g512_dec4, 0u, G512_DEC4_THREADS, G512_DEC4_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec4_bf16, g512_dec4, 1u, G512_DEC4_THREADS, G512_DEC4_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec4_fp8, g512_dec4, 2u, G512_DEC4_THREADS, G512_DEC4_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec4_nvfp4, g512_dec4, 4u, G512_DEC4_THREADS, G512_DEC4_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec8_f32, g512_dec8, 0u, G512_DEC8_THREADS, G512_DEC8_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec8_bf16, g512_dec8, 1u, G512_DEC8_THREADS, G512_DEC8_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec8_fp8, g512_dec8, 2u, G512_DEC8_THREADS, G512_DEC8_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec8_nvfp4, g512_dec8, 4u, G512_DEC8_THREADS, G512_DEC8_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_verify_f32, g512_verify, 0u, G512_VER_THREADS, G512_VER_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_verify_bf16, g512_verify, 1u, G512_VER_THREADS, G512_VER_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_verify_fp8, g512_verify, 2u, G512_VER_THREADS, G512_VER_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_verify_nvfp4, g512_verify, 4u, G512_VER_THREADS, G512_VER_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec16_f32, g512_dec16, 0u, G512_DEC16_THREADS, G512_DEC16_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec16_bf16, g512_dec16, 1u, G512_DEC16_THREADS, G512_DEC16_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec16_fp8, g512_dec16, 2u, G512_DEC16_THREADS, G512_DEC16_MIN_BLOCKS)
G512_ENTRY(tessera_gqa512_dec16_nvfp4, g512_dec16, 4u, G512_DEC16_THREADS, G512_DEC16_MIN_BLOCKS)

// Merges split-K partials and folds optional sinks.
extern "C" __global__ __launch_bounds__(G512_MERGE_THREADS, G512_MERGE_MIN_BLOCKS) void G512_MERGE_NAME(
    const float* parts, const float* sinks, mma::y_t* out,
    u32 lists, u32 heads, u32 splits, u32 sink_mode) {
    u32 list = blockIdx.x, d = threadIdx.x << 1u;
    if (list >= lists || d >= G512_D) return;
    u64 base = u64(list) * splits * u64(G512_STRIDE);
    float best = attn_neg_inf();
    bool any = false;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * u64(G512_STRIDE);
        if (g512_live(parts[p + G512_D + 1u])) {
            float m = parts[p + G512_D];
            best = any ? fmaxf(best, m) : m;
            any = true;
        }
    }
    float sk2 = attn_neg_inf();
    bool has_sk = false;
    if (sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(list % heads) : u64(list);
        float sk = sinks[sat];
        has_sk = !g512_ninf(sk);
        sk2 = sk * G512_LOG2E;
        if (has_sk) best = any ? fmaxf(best, sk2) : sk2;
    }
    float denom = has_sk ? g512_exp2(sk2 - best) : 0.0f;
    float s0 = 0.0f, s1 = 0.0f;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * u64(G512_STRIDE);
        float lv = parts[p + G512_D + 1u];
        if (g512_live(lv)) {
            float sc = g512_exp2(parts[p + G512_D] - best);
            denom = fmaf(lv, sc, denom);
            float2 v = *reinterpret_cast<const float2*>(parts + p + d);
            s0 = fmaf(v.x, sc, s0);
            s1 = fmaf(v.y, sc, s1);
        }
    }
    float inv = (any && g512_live(denom)) ? (1.0f / denom) : 0.0f;
    mma::store_y2(out + u64(list) * u64(G512_D) + d, s0 * inv, s1 * inv);
}

#endif
