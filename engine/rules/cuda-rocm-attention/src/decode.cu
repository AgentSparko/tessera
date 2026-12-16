// CUDA and RDNA 3/3.5 HIP GQA-shared split-K decode attention kernels.

#include <tessera/1/core>
#include "decode.cuh"
#include "decode_grp.cuh"
#include "decode_tc.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

TESSERA_FN float dec_xor(float v, u32 m) {
#if defined(TESSERA_CUDA)
    return __shfl_xor_sync(0xffffffffu, v, m);
#else
    return prim::wave_xor_f32(v, m);
#endif
}

TESSERA_FN float dec_warp_sum(float v) {
#if defined(TESSERA_CUDA)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#else
    return prim::wave_sum_f32(v);
#endif
}

TESSERA_FN u32 dec_ld_u32(const void* p) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const u32*>(p);
#endif
}

TESSERA_FN uint2 dec_ld_u32x2(const void* p) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    asm("ld.global.nc.L1::no_allocate.v2.b32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

TESSERA_FN uint4 dec_ld_u32x4(const void* p) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

// KV_FMT: f32(0), bf16(1), fp8(2), int4(3), nvfp4(4).
template <u32 CW, u32 KV_FMT>
TESSERA_FN void dec_load(const u8* buf, u64 off, float dst[CW]) {
    if constexpr (KV_FMT == 4u) {
        if constexpr (CW == 2u) {
            const u8* p = buf + (off >> 4u) * 9ull;
            float sc = prim::from_e4m3(p[0]);
            u32 b = p[1u + (static_cast<u32>(off & 15u) >> 1u)];
            dst[0] = prim::from_e2m1(b & 0xfu) * sc;
            dst[1] = prim::from_e2m1(b >> 4u) * sc;
        } else {
            float4 v = prim::load_nvfp4x4(buf, off);
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
    } else if constexpr (KV_FMT == 3u) {
        const u8* p = buf + (off >> 5u) * 18ull;
        float sc = prim::from_fp16(*reinterpret_cast<const u16*>(p));
        u32 bo = 2u + (static_cast<u32>(off & 31u) >> 1u);
        if constexpr (CW == 2u) {
            u8 b = p[bo];
            dst[0] = float(int(b & 0xfu) - 8) * sc;
            dst[1] = float(int(b >> 4u) - 8) * sc;
        } else {
            u16 w = *reinterpret_cast<const u16*>(p + bo);
            dst[0] = float(int(w & 0xfu) - 8) * sc;
            dst[1] = float(int((w >> 4u) & 0xfu) - 8) * sc;
            dst[2] = float(int((w >> 8u) & 0xfu) - 8) * sc;
            dst[3] = float(int(w >> 12u) - 8) * sc;
        }
    } else if constexpr (CW == 2u) {
        if constexpr (KV_FMT == 1u) {
            u32 w = dec_ld_u32(buf + (off << 1u));
            dst[0] = __uint_as_float(w << 16u);
            dst[1] = __uint_as_float(w & 0xffff0000u);
        } else if constexpr (KV_FMT == 2u) {
            u16 w = *reinterpret_cast<const u16*>(buf + off);
            float4 v = prim::from_e4m3x4(u32(w));
            dst[0] = v.x; dst[1] = v.y;
        } else {
            float2 v = *reinterpret_cast<const float2*>(buf + (off << 2u));
            dst[0] = v.x; dst[1] = v.y;
        }
    } else {
        if constexpr (KV_FMT == 1u) {
            uint2 w = dec_ld_u32x2(buf + (off << 1u));
            dst[0] = __uint_as_float(w.x << 16u);
            dst[1] = __uint_as_float(w.x & 0xffff0000u);
            dst[2] = __uint_as_float(w.y << 16u);
            dst[3] = __uint_as_float(w.y & 0xffff0000u);
        } else if constexpr (KV_FMT == 2u) {
            float4 v = prim::from_e4m3x4(dec_ld_u32(buf + off));
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        } else {
            float4 v = *reinterpret_cast<const float4*>(buf + (off << 2u));
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
    }
}

// Reduces warp partials in LDS to output or split.
template <u32 D>
TESSERA_FN void dec_finish(
    const float* sinks, float* out, u32 row, u32 qh, u32 heads, u32 splits, u32 sp,
    u32 sink_mode, u32 tid, float sm_o[DEC_WARPS][D], const float sm_m[DEC_WARPS],
    const float sm_l[DEC_WARPS]) {
    prim::block_sync();
    u64 list = u64(row) * heads + qh;
    float sk2 = dec_neg_inf();
    bool has_sk = false;
    if (splits == 1u && sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(qh) : list;
        float sk = sinks[sat];
        has_sk = !dec_neg_inf_bits(sk);
        sk2 = sk * DEC_LOG2E;
    }
    for (u32 d = tid; d < D; d += DEC_THREADS) {
        float best = dec_neg_inf();
        bool any = false;
        #pragma unroll
        for (u32 w = 0u; w < DEC_WARPS; w++) {
            if (dec_live(sm_l[w])) {
                best = any ? fmaxf(best, sm_m[w]) : sm_m[w];
                any = true;
            }
        }
        if (has_sk) {
            best = any ? fmaxf(best, sk2) : sk2;
        }
        float denom = 0.0f;
        float sum = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < DEC_WARPS; w++) {
            if (dec_live(sm_l[w])) {
                float sc = dec_exp2(sm_m[w] - best);
                denom = fmaf(sm_l[w], sc, denom);
                sum = fmaf(sm_o[w][d], sc, sum);
            }
        }
        if (splits == 1u) {
            if (has_sk) {
                denom += dec_exp2(sk2 - best);
            }
            float inv = (any && dec_live(denom)) ? (1.0f / denom) : 0.0f;
            out[list * u64(D) + d] = sum * inv;
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (d == 0u) {
                out[pbase] = any ? best : dec_neg_inf();
                out[pbase + 1u] = denom;
            }
            out[pbase + 2u + d] = sum;
        }
    }
    prim::block_sync();
}

TESSERA_FN float dec_rel_kb(const u8* rel_b, u32 dist, u32 rel_mode, u32 lane) {
    u64 kr_off = u64(dist) * DEC_REL_DIM + lane;
#if defined(TESSERA_CUDA)
    return (rel_mode == 1u)
        ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(rel_b) + kr_off))
        : __ldg(reinterpret_cast<const float*>(rel_b) + kr_off);
#else
    return (rel_mode == 1u)
        ? prim::from_bf16(reinterpret_cast<const u16*>(rel_b)[kr_off])
        : reinterpret_cast<const float*>(rel_b)[kr_off];
#endif
}

// Updates online softmax for one query head.
template <u32 NC, u32 CW>
TESSERA_FN void dec_score_head(
    const float qv[NC][CW], float rv, const float kv[NC][CW], const float* rel_a,
    u32 row, u32 kvh, u32 g0, u32 g, u32 gqa, u32 heads, u32 rel_win, u32 rel_mode,
    bool has_rel, u32 dist, float kb, float sb, float& m_g, float& l_g, float& corr, float& wt) {
    float dot = (has_rel && rel_mode > 0u) ? (rv * kb) : 0.0f;
    #pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        #pragma unroll
        for (u32 i = 0u; i < CW; i++) {
            dot = fmaf(qv[c][i], kv[c][i], dot);
        }
    }
    float score = dec_warp_sum(dot) + sb;
    if (has_rel && rel_mode == 0u) {
        u64 list = u64(row) * heads + u64(kvh * gqa + g0 + g);
        score += rel_a[list * rel_win + dist] * DEC_LOG2E;
    }
    bool dropped = dec_neg_inf_bits(score);
    bool seen = dec_live(l_g);
    float next = seen ? fmaxf(m_g, score) : score;
    corr = seen ? dec_exp2(m_g - next) : 0.0f;
    wt = dropped ? 0.0f : dec_exp2(score - next);
    m_g = next;
    l_g = fmaf(l_g, corr, wt);
}

// Updates online softmax for one key vector.
template <u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_score_k(
    const float qv[GC][NC][CW], const float rv[GC], const float kv[NC][CW],
    const float* rel_a, const u8* rel_b, u32 row, u32 pos, u32 t, u32 kvh, u32 g0, u32 gn,
    u32 gqa, u32 heads, u32 rel_win, u32 rel_mode, float sb, u32 lane,
    float m_g[GC], float l_g[GC], float corr_g[GC], float wt_g[GC]) {
    bool has_rel = (rel_win > 0u) && (t <= pos) && ((pos - t) < rel_win);
    u32 dist = pos - t;
    float kb = (has_rel && rel_mode > 0u && lane < DEC_REL_DIM)
        ? dec_rel_kb(rel_b, dist, rel_mode, lane) : 0.0f;
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        corr_g[g] = 1.0f;
        wt_g[g] = 0.0f;
        if (g < gn) {
            dec_score_head<NC, CW>(
                qv[g], rv[g], kv, rel_a, row, kvh, g0, g, gqa, heads, rel_win, rel_mode,
                has_rel, dist, kb, sb, m_g[g], l_g[g], corr_g[g], wt_g[g]);
        }
    }
}

// Accumulates one value vector with current softmax weights.
template <u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_accum_v(
    const float vv[NC][CW], u32 gn, const float corr_g[GC], const float wt_g[GC],
    float acc[GC][NC][CW]) {
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        if (g < gn) {
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    acc[g][c][i] = fmaf(vv[c][i], wt_g[g], acc[g][c][i] * corr_g[g]);
                }
            }
        }
    }
}

// Loads query and optional relative vector for one GQA group.
template <u32 D, u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_init_group(
    const float* q, const float* rel_a, u32 row, u32 kvh, u32 g0, u32 gn, u32 gqa, u32 heads,
    u32 rel_mode, u32 lane, float qscale, float qv[GC][NC][CW], float acc[GC][NC][CW],
    float rv[GC], float m_g[GC], float l_g[GC]) {
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        m_g[g] = dec_neg_inf();
        l_g[g] = 0.0f;
        rv[g] = 0.0f;
        if (g < gn) {
            u64 list = u64(row) * heads + u64(kvh * gqa + g0 + g);
            u64 qb = list * u64(D);
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                dec_load<CW, 0u>(
                    reinterpret_cast<const u8*>(q), qb + u64(c * 128u + lane * CW), qv[g][c]);
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    qv[g][c][i] *= qscale;
                    acc[g][c][i] = 0.0f;
                }
            }
            if (rel_mode > 0u && lane < DEC_REL_DIM) {
                rv[g] = rel_a[list * DEC_REL_DIM + lane] * DEC_LOG2E;
            }
        }
    }
}

// Accumulates one global-memory KV position into group state.
template <u32 D, u32 KV_FMT, u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_step_global(
    const DecArgs& a, const float qv[GC][NC][CW], const float rv[GC], u32 slot, u32 row, u32 pos,
    u32 t, u32 kvh, u32 g0, u32 gn, u32 gqa, u32 lane,
    float m_g[GC], float l_g[GC], float acc[GC][NC][CW]) {
    bool is_host = false;
    u64 kv_row = dec_kept_row(slot, t, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table, is_host);
    const u8 *k_src = is_host ? a.k_host : a.k_buf, *v_src = is_host ? a.v_host : a.v_buf;
    u64 kv_base = (kv_row * a.kv_heads + kvh) * u64(D);
    float kv[NC][CW], vv[NC][CW];
    #pragma unroll
    for (u32 c = 0u; c < NC; c++) dec_load<CW, KV_FMT>(k_src, kv_base + u64(c * 128u + lane * CW), kv[c]);
    #pragma unroll
    for (u32 c = 0u; c < NC; c++) dec_load<CW, KV_FMT>(v_src, kv_base + u64(c * 128u + lane * CW), vv[c]);
    float sb = dec_slot_bias(a, slot, t, kvh);
    bool has_rel = (a.rel_win > 0u) && (t <= pos) && ((pos - t) < a.rel_win);
    u32 dist = pos - t;
    float kb = (has_rel && a.rel_mode > 0u && lane < DEC_REL_DIM)
        ? dec_rel_kb(a.rel_b, dist, a.rel_mode, lane) : 0.0f;
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        if (g < gn) {
            float corr, wt;
            dec_score_head<NC, CW>(
                qv[g], rv[g], kv, a.rel_a, row, kvh, g0, g, gqa, a.heads, a.rel_win, a.rel_mode,
                has_rel, dist, kb, sb, m_g[g], l_g[g], corr, wt);
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    acc[g][c][i] = fmaf(vv[c][i], wt, acc[g][c][i] * corr);
                }
            }
        }
    }
}

template <u32 D>
struct DecDims {
    static constexpr u32 NC = (D == 256u) ? 2u : 1u;
    static constexpr u32 CW = (D == 64u) ? 2u : 4u;
    static constexpr u32 GC = (D == 256u) ? 2u : 4u;
};

TESSERA_FN float dec_bf8_dot(const float q[8], uint4 k) {
    float d = fmaf(q[0], __uint_as_float(k.x << 16u), q[1] * __uint_as_float(k.x & 0xffff0000u));
    d = fmaf(q[2], __uint_as_float(k.y << 16u), fmaf(q[3], __uint_as_float(k.y & 0xffff0000u), d));
    d = fmaf(q[4], __uint_as_float(k.z << 16u), fmaf(q[5], __uint_as_float(k.z & 0xffff0000u), d));
    d = fmaf(q[6], __uint_as_float(k.w << 16u), fmaf(q[7], __uint_as_float(k.w & 0xffff0000u), d));
    d += dec_xor(d, 4u); d += dec_xor(d, 2u); d += dec_xor(d, 1u);
    return d;
}

TESSERA_FN void dec_bf8_acc(float a[8], uint4 v, float w) {
    a[0] = fmaf(__uint_as_float(v.x << 16u), w, a[0]); a[1] = fmaf(__uint_as_float(v.x & 0xffff0000u), w, a[1]);
    a[2] = fmaf(__uint_as_float(v.y << 16u), w, a[2]); a[3] = fmaf(__uint_as_float(v.y & 0xffff0000u), w, a[3]);
    a[4] = fmaf(__uint_as_float(v.z << 16u), w, a[4]); a[5] = fmaf(__uint_as_float(v.z & 0xffff0000u), w, a[5]);
    a[6] = fmaf(__uint_as_float(v.w << 16u), w, a[6]); a[7] = fmaf(__uint_as_float(v.w & 0xffff0000u), w, a[7]);
}

TESSERA_FN void dec_sub8_add2(
    float& m, float& l, float acc[8], float s0, float s1, uint4 v0, uint4 v1, bool has1) {
    float bmax = has1 ? fmaxf(s0, s1) : s0;
    bool seen = dec_live(l);
    float next = seen ? fmaxf(m, bmax) : bmax;
    float corr = seen ? dec_exp2(m - next) : 0.0f;
    float w0 = dec_neg_inf_bits(s0) ? 0.0f : dec_exp2(s0 - next);
    float w1 = (has1 && !dec_neg_inf_bits(s1)) ? dec_exp2(s1 - next) : 0.0f;
    m = next; l = fmaf(l, corr, w0 + w1);
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) acc[i] *= corr;
    dec_bf8_acc(acc, v0, w0);
    if (has1) dec_bf8_acc(acc, v1, w1);
}

// 8-lane sub-warp 128-bit BF16 decode fast path for D=64, GQA<=2.
TESSERA_FN void dec_sunk_d64_sub8(
    const DecArgs& a, u32 row, u32 kvh, u32 sp, u32 slot, u32 gqa, u32 k_start, u32 k_end,
    u32 tid, u32 warp, u32 lane, float qscale,
    float sm_o[DEC_WARPS][64u], float sm_m[DEC_WARPS], float sm_l[DEC_WARPS]) {
    u32 sub = lane >> 3u, sl = lane & 7u;
    float qv[2][8], acc[2][8], m_g[2], l_g[2];
    #pragma unroll
    for (u32 g = 0u; g < 2u; g++) {
        m_g[g] = dec_neg_inf(); l_g[g] = 0.0f;
        if (g < gqa) {
            const float* qp = a.q + (u64(row) * a.heads + u64(kvh * gqa + g)) * 64ull + sl * 8u;
            float4 q0 = *reinterpret_cast<const float4*>(qp), q1 = *reinterpret_cast<const float4*>(qp + 4u);
            qv[g][0] = q0.x * qscale; qv[g][1] = q0.y * qscale; qv[g][2] = q0.z * qscale; qv[g][3] = q0.w * qscale;
            qv[g][4] = q1.x * qscale; qv[g][5] = q1.y * qscale; qv[g][6] = q1.z * qscale; qv[g][7] = q1.w * qscale;
        }
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) acc[g][i] = 0.0f;
    }
    u64 step16 = u64(16u * a.kv_heads) * 128ull;
    auto kv_off = [&](u32 pos_k, bool& is_host) -> u64 {
        u64 kr = (a.kept_mode == 0u) ? (is_host = false, u64(slot) * a.kept_param + pos_k)
            : dec_kept_row(slot, pos_k, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table, is_host);
        return ((kr * a.kv_heads + kvh) * 64ull + u64(sl * 8u)) << 1u;
    };
    u32 pw = k_start + warp * 4u;
    for (; pw + 19u < k_end; pw += 32u) {
        u32 pt = pw + sub;
        bool h0 = false, h1 = false;
        u64 o0 = kv_off(pt, h0), o1 = (a.kept_mode == 0u) ? (o0 + step16) : kv_off(pt + 16u, h1);
        uint4 k0 = dec_ld_u32x4((h0 ? a.k_host : a.k_buf) + o0), v0 = dec_ld_u32x4((h0 ? a.v_host : a.v_buf) + o0);
        uint4 k1 = dec_ld_u32x4((h1 ? a.k_host : a.k_buf) + o1), v1 = dec_ld_u32x4((h1 ? a.v_host : a.v_buf) + o1);
        #pragma unroll
        for (u32 g = 0u; g < 2u; g++) {
            if (g < gqa) {
                dec_sub8_add2(m_g[g], l_g[g], acc[g], dec_bf8_dot(qv[g], k0),
                              dec_bf8_dot(qv[g], k1), v0, v1, true);
            }
        }
    }
    for (; pw < k_end; pw += 16u) {
        u32 pt = pw + sub;
        bool valid = (pt < k_end), h0 = false;
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        u64 o0 = valid ? kv_off(pt, h0) : 0ull;
        uint4 k0 = valid ? dec_ld_u32x4((h0 ? a.k_host : a.k_buf) + o0) : z;
        uint4 v0 = valid ? dec_ld_u32x4((h0 ? a.v_host : a.v_buf) + o0) : z;
        #pragma unroll
        for (u32 g = 0u; g < 2u; g++) {
            if (g < gqa) {
                float s0 = dec_bf8_dot(qv[g], k0);
                if (valid) dec_sub8_add2(m_g[g], l_g[g], acc[g], s0, s0, v0, z, false);
            }
        }
    }
    for (u32 g = 0u; g < gqa; g++) {
        float mv = (g == 0u) ? m_g[0] : m_g[1], lv = (g == 0u) ? l_g[0] : l_g[1], av[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) av[i] = (g == 0u) ? acc[0][i] : acc[1][i];
        #pragma unroll
        for (u32 delta = 8u; delta <= 16u; delta <<= 1u) {
            float om = dec_xor(mv, delta), ol = dec_xor(lv, delta);
            bool a_live = dec_live(lv), b_live = dec_live(ol);
            float best = (a_live && b_live) ? fmaxf(mv, om) : (b_live ? om : mv);
            float ca = a_live ? dec_exp2(mv - best) : 0.0f;
            float cb = b_live ? dec_exp2(om - best) : 0.0f;
            mv = best; lv = lv * ca + ol * cb;
            #pragma unroll
            for (u32 i = 0u; i < 8u; i++) av[i] = av[i] * ca + dec_xor(av[i], delta) * cb;
        }
        if (sub == 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 8u; i++) sm_o[warp][sl * 8u + i] = av[i];
            if (sl == 0u) { sm_m[warp] = mv; sm_l[warp] = lv; }
        }
        dec_finish<64u>(a.sinks, a.out, row, kvh * gqa + g, a.heads, a.splits, sp, a.sink_mode, tid, sm_o, sm_m, sm_l);
    }
}

template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_sunk_body(const DecArgs& a) {
    using Dim = DecDims<D>;
    __shared__ float sm_o[DEC_WARPS][D];
    __shared__ float sm_m[DEC_WARPS];
    __shared__ float sm_l[DEC_WARPS];
    u32 sp = blockIdx.x % a.splits, rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads, row = rk / a.kv_heads;
    if (row >= a.rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 gqa = a.heads / a.kv_heads, slot = a.slots[row], pos = a.positions[row];
    u32 from, to;
    dec_window(a, pos, from, to);
    const u32* ids = reinterpret_cast<const u32*>(a.rel_a);
    u32 k_start, k_end;
    if (a.picks > 0u) {
        dec_split_span(0u, dec_pick_stop(ids, row, a.picks, a.keys), a.splits, sp, k_start, k_end);
    } else {
        dec_split_span(from, to, a.splits, sp, k_start, k_end);
    }
    if (k_start >= k_end) {
        dec_empty<D>(a.out, row, kvh, a.heads, gqa, a.splits, sp, tid);
        return;
    }
    float qscale = a.scale * DEC_LOG2E;
    if constexpr (D == 64u && KV_FMT == 1u) {
        if (a.picks == 0u && a.rel_win == 0u && a.bias_stride == 0u && gqa <= 2u) {
            dec_sunk_d64_sub8(a, row, kvh, sp, slot, gqa, k_start, k_end, tid, warp, lane, qscale, sm_o, sm_m, sm_l);
            return;
        }
    }
#if defined(DEC_SUNK_GC)
    constexpr u32 SUNK_GC = (D == 256u) ? DEC_SUNK_GC : Dim::GC;
#elif defined(__GFX12__)
    constexpr u32 SUNK_GC = (D == 256u) ? 8u : Dim::GC;
#else
    constexpr u32 SUNK_GC = Dim::GC;
#endif
    for (u32 g0 = 0u; g0 < gqa; g0 += SUNK_GC) {
        u32 gn = (gqa - g0 < SUNK_GC) ? (gqa - g0) : SUNK_GC;
        float qv[SUNK_GC][Dim::NC][Dim::CW], acc[SUNK_GC][Dim::NC][Dim::CW];
        float rv[SUNK_GC], m_g[SUNK_GC], l_g[SUNK_GC];
        dec_init_group<D, SUNK_GC, Dim::NC, Dim::CW>(
            a.q, a.rel_a, row, kvh, g0, gn, gqa, a.heads, a.rel_mode, lane, qscale, qv, acc, rv, m_g, l_g);
        for (u32 p = k_start + warp; p < k_end; p += DEC_WARPS) {
            u32 t = (a.picks > 0u) ? ids[u64(row) * a.picks + p] : p;
            if (a.picks == 0u || (t >= from && t < to)) {
                dec_step_global<D, KV_FMT, SUNK_GC, Dim::NC, Dim::CW>(
                    a, qv, rv, slot, row, pos, t, kvh, g0, gn, gqa, lane, m_g, l_g, acc);
            }
        }

        for (u32 g = 0u; g < gn; g++) {
            float mv = 0.0f;
            float lv = 0.0f;
            #pragma unroll
            for (u32 gi = 0u; gi < SUNK_GC; gi++) {
                if (gi != g) continue;
                mv = m_g[gi]; lv = l_g[gi];
                #pragma unroll
                for (u32 c = 0u; c < Dim::NC; c++) {
                    u32 base_d = c * 128u + lane * Dim::CW;
                    #pragma unroll
                    for (u32 i = 0u; i < Dim::CW; i++) sm_o[warp][base_d + i] = acc[gi][c][i];
                }
            }
            if (lane == 0u) { sm_m[warp] = mv; sm_l[warp] = lv; }
            dec_finish<D>(a.sinks, a.out, row, kvh * gqa + g0 + g, a.heads, a.splits, sp, a.sink_mode, tid, sm_o, sm_m, sm_l);
        }
    }
}

// Writes one warp result directly to output or split.
template <u32 D, u32 NC, u32 CW>
TESSERA_FN void dec_warp_write(
    const float* sinks, float* out, u32 row, u32 qh, u32 heads, u32 splits, u32 sp,
    u32 sink_mode, u32 lane, float mv, float lv, const float acc[NC][CW]) {
    u64 list = u64(row) * heads + qh;
    bool seen = dec_live(lv);
    if (splits == 1u) {
        float best = mv, denom = lv, corr = 1.0f;
        if (sink_mode > 0u) {
            float sk = sinks[(sink_mode == 1u) ? u64(qh) : list];
            if (!dec_neg_inf_bits(sk)) {
                float sk2 = sk * DEC_LOG2E;
                best = seen ? fmaxf(mv, sk2) : sk2;
                corr = seen ? dec_exp2(mv - best) : 0.0f;
                denom = fmaf(lv, corr, dec_exp2(sk2 - best));
            }
        }
        float sc = (seen && dec_live(denom)) ? (corr / denom) : 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 base_d = c * 128u + lane * CW;
            #pragma unroll
            for (u32 i = 0u; i < CW; i++) out[list * u64(D) + base_d + i] = acc[c][i] * sc;
        }
    } else {
        u64 pbase = (list * splits + sp) * u64(D + 2u);
        if (lane == 0u) { out[pbase] = seen ? mv : dec_neg_inf(); out[pbase + 1u] = lv; }
        #pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 base_d = c * 128u + lane * CW;
            #pragma unroll
            for (u32 i = 0u; i < CW; i++) out[pbase + 2u + base_d + i] = acc[c][i];
        }
    }
}

// Four-row shared-KV split-K verify attention, one row per warp.
template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_verify_body(const DecArgs& a) {
    using Dim = DecDims<D>;
    __shared__ union {
        struct {
            float k[DEC_WARPS][D];
            float v[DEC_WARPS][D];
        } f;
        struct {
            u32 k[(KV_FMT == 2u && D == 128u) ? 16u : 1u][32u];
            u32 v[(KV_FMT == 2u && D == 128u) ? 16u : 1u][32u];
        } p8;
    } sm;
    __shared__ u32 sm_slot[DEC_WARPS];
    __shared__ u32 sm_pos[DEC_WARPS];

    u32 sp = blockIdx.x % a.splits;
    u32 rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads;
    u32 row_base = (rk / a.kv_heads) * DEC_WARPS;
    if (row_base >= a.rows) return;

    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_base + warp;
    u32 rn = (a.rows - row_base < DEC_WARPS) ? (a.rows - row_base) : DEC_WARPS;
    bool live = (warp < rn);
    if (lane == 0u) {
        sm_slot[warp] = live ? a.slots[row] : 0u;
        sm_pos[warp] = live ? a.positions[row] : 0u;
    }
    prim::block_sync();

    u32 slot0 = sm_slot[0];
    bool shared_slot = true;
    u32 u_from = a.keys;
    u32 u_to = 0u;
    for (u32 w = 0u; w < rn; w++) {
        if (sm_slot[w] != slot0) shared_slot = false;
        u32 pw = sm_pos[w];
        u32 fw, tw;
        dec_window(a, pw, fw, tw);
        if (fw < u_from) u_from = fw;
        if (tw > u_to) u_to = tw;
    }

    u32 gqa = a.heads / a.kv_heads;
    u32 slot_w = sm_slot[warp];
    u32 pos_w = sm_pos[warp];
    u32 my_from, my_to;
    dec_window(a, pos_w, my_from, my_to);
    u32 k_start, k_end;
    dec_split_span(
        shared_slot ? u_from : my_from, shared_slot ? u_to : my_to, a.splits, sp, k_start, k_end);

    float qscale = a.scale * DEC_LOG2E;
    for (u32 g0 = 0u; g0 < gqa; g0 += Dim::GC) {
        u32 gn = (gqa - g0 < Dim::GC) ? (gqa - g0) : Dim::GC;
        float qv[Dim::GC][Dim::NC][Dim::CW];
        float acc[Dim::GC][Dim::NC][Dim::CW];
        float rv[Dim::GC];
        float m_g[Dim::GC];
        float l_g[Dim::GC];
        if (live) {
            dec_init_group<D, Dim::GC, Dim::NC, Dim::CW>(
                a.q, a.rel_a, row, kvh, g0, gn, gqa, a.heads, a.rel_mode, lane, qscale,
                qv, acc, rv, m_g, l_g);
        }

        if (shared_slot) {
            if constexpr (KV_FMT == 2u && D == 128u) {
                for (u32 t0 = k_start; t0 < k_end; t0 += 16u) {
                    u32 rk_v[4], rv_v[4];
                    #pragma unroll
                    for (u32 s = 0u; s < 4u; s++) {
                        u32 tk = t0 + s * DEC_WARPS + warp;
                        if (tk < k_end) {
                            bool is_host = false;
                            u64 kv_row = dec_kept_row(slot0, tk, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table, is_host);
                            u64 kv_base = (kv_row * a.kv_heads + kvh) * 128ull + u64(lane * 4u);
                            rk_v[s] = *reinterpret_cast<const u32*>((is_host ? a.k_host : a.k_buf) + kv_base);
                            rv_v[s] = *reinterpret_cast<const u32*>((is_host ? a.v_host : a.v_buf) + kv_base);
                        } else {
                            rk_v[s] = 0u; rv_v[s] = 0u;
                        }
                    }
                    #pragma unroll
                    for (u32 s = 0u; s < 4u; s++) {
                        sm.p8.k[s * DEC_WARPS + warp][lane] = rk_v[s];
                        sm.p8.v[s * DEC_WARPS + warp][lane] = rv_v[s];
                    }
                    prim::block_sync();
                    if (live) {
                        u32 tn = (k_end - t0 < 16u) ? (k_end - t0) : 16u;
                        for (u32 j0 = 0u; j0 < tn; j0 += 4u) {
                            u32 jn = (tn - j0 < 4u) ? (tn - j0) : 4u;
                            float sc[Dim::GC][4];
                            u32 vmask = 0u;
                            #pragma unroll
                            for (u32 q = 0u; q < 4u; q++) {
                                u32 j = j0 + q;
                                u32 t = t0 + j;
                                bool ok = (q < jn) && (t >= my_from) && (t < my_to);
                                if (ok) {
                                    vmask |= (1u << q);
                                    float4 kf = prim::from_e4m3x4(sm.p8.k[j][lane]);
                                    bool has_rel = (a.rel_win > 0u) && (t <= pos_w) && ((pos_w - t) < a.rel_win);
                                    u32 dist = pos_w - t;
                                    float kb = (has_rel && a.rel_mode > 0u && lane < DEC_REL_DIM)
                                        ? dec_rel_kb(a.rel_b, dist, a.rel_mode, lane) : 0.0f;
                                    float sb = dec_slot_bias(a, slot0, t, kvh);
                                    #pragma unroll
                                    for (u32 g = 0u; g < Dim::GC; g++) {
                                        if (g < gn) {
                                            float dot = (has_rel && a.rel_mode > 0u) ? (rv[g] * kb) : 0.0f;
                                            dot = fmaf(qv[g][0][0], kf.x, dot);
                                            dot = fmaf(qv[g][0][1], kf.y, dot);
                                            dot = fmaf(qv[g][0][2], kf.z, dot);
                                            dot = fmaf(qv[g][0][3], kf.w, dot);
                                            float score = dec_warp_sum(dot) + sb;
                                            if (has_rel && a.rel_mode == 0u) {
                                                u64 list = u64(row) * a.heads + u64(kvh * gqa + g0 + g);
                                                score += a.rel_a[list * a.rel_win + dist] * DEC_LOG2E;
                                            }
                                            sc[g][q] = score;
                                        }
                                    }
                                }
                            }
                            if (vmask == 0u) continue;
                            #pragma unroll
                            for (u32 g = 0u; g < Dim::GC; g++) {
                                if (g < gn) {
                                    float bmax = dec_neg_inf();
                                    #pragma unroll
                                    for (u32 q = 0u; q < 4u; q++) {
                                        if ((vmask & (1u << q)) != 0u) bmax = fmaxf(bmax, sc[g][q]);
                                    }
                                    bool seen = dec_live(l_g[g]);
                                    float next = seen ? fmaxf(m_g[g], bmax) : bmax;
                                    float corr = seen ? dec_exp2(m_g[g] - next) : 0.0f;
                                    m_g[g] = next;
                                    float ls = l_g[g] * corr;
                                    #pragma unroll
                                    for (u32 q = 0u; q < 4u; q++) {
                                        bool active = ((vmask & (1u << q)) != 0u) && !dec_neg_inf_bits(sc[g][q]);
                                        float w = active ? dec_exp2(sc[g][q] - next) : 0.0f;
                                        sc[g][q] = w;
                                        ls += w;
                                    }
                                    l_g[g] = ls;
                                    #pragma unroll
                                    for (u32 i = 0u; i < 4u; i++) acc[g][0][i] *= corr;
                                }
                            }
                            #pragma unroll
                            for (u32 q = 0u; q < 4u; q++) {
                                if ((vmask & (1u << q)) == 0u) continue;
                                float4 vf = prim::from_e4m3x4(sm.p8.v[j0 + q][lane]);
                                #pragma unroll
                                for (u32 g = 0u; g < Dim::GC; g++) {
                                    if (g < gn) {
                                        float w = sc[g][q];
                                        acc[g][0][0] = fmaf(vf.x, w, acc[g][0][0]);
                                        acc[g][0][1] = fmaf(vf.y, w, acc[g][0][1]);
                                        acc[g][0][2] = fmaf(vf.z, w, acc[g][0][2]);
                                        acc[g][0][3] = fmaf(vf.w, w, acc[g][0][3]);
                                    }
                                }
                            }
                        }
                    }
                    prim::block_sync();
                }
            } else {
            for (u32 t0 = k_start; t0 < k_end; t0 += DEC_WARPS) {
                u32 tk = t0 + warp;
                if (tk < k_end) {
                    bool is_host = false;
                    u64 kv_row = dec_kept_row(slot0, tk, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table, is_host);
                    const u8 *k_src = is_host ? a.k_host : a.k_buf, *v_src = is_host ? a.v_host : a.v_buf;
                    u64 kv_base = (kv_row * a.kv_heads + kvh) * u64(D);
                    float tmp[Dim::CW];
                    #pragma unroll
                    for (u32 c = 0u; c < Dim::NC; c++) {
                        u32 d0 = c * 128u + lane * Dim::CW;
                        dec_load<Dim::CW, KV_FMT>(k_src, kv_base + u64(d0), tmp);
                        #pragma unroll
                        for (u32 i = 0u; i < Dim::CW; i++) sm.f.k[warp][d0 + i] = tmp[i];
                        dec_load<Dim::CW, KV_FMT>(v_src, kv_base + u64(d0), tmp);
                        #pragma unroll
                        for (u32 i = 0u; i < Dim::CW; i++) sm.f.v[warp][d0 + i] = tmp[i];
                    }
                }
                prim::block_sync();
                if (live) {
                    u32 tn = (k_end - t0 < DEC_WARPS) ? (k_end - t0) : DEC_WARPS;
                    for (u32 j = 0u; j < tn; j++) {
                        u32 t = t0 + j;
                        if (t < my_from || t >= my_to) continue;
                        float kv[Dim::NC][Dim::CW];
                        #pragma unroll
                        for (u32 c = 0u; c < Dim::NC; c++) {
                            u32 d0 = c * 128u + lane * Dim::CW;
                            #pragma unroll
                            for (u32 i = 0u; i < Dim::CW; i++) {
                                kv[c][i] = sm.f.k[j][d0 + i];
                            }
                        }
                        float corr_g[Dim::GC];
                        float wt_g[Dim::GC];
                        float sb = dec_slot_bias(a, slot0, t, kvh);
                        dec_score_k<Dim::GC, Dim::NC, Dim::CW>(
                            qv, rv, kv, a.rel_a, a.rel_b, row, pos_w, t, kvh, g0, gn, gqa, a.heads,
                            a.rel_win, a.rel_mode, sb, lane, m_g, l_g, corr_g, wt_g);

                        float vv[Dim::NC][Dim::CW];
                        #pragma unroll
                        for (u32 c = 0u; c < Dim::NC; c++) {
                            u32 d0 = c * 128u + lane * Dim::CW;
                            #pragma unroll
                            for (u32 i = 0u; i < Dim::CW; i++) {
                                vv[c][i] = sm.f.v[j][d0 + i];
                            }
                        }
                        dec_accum_v<Dim::GC, Dim::NC, Dim::CW>(vv, gn, corr_g, wt_g, acc);
                    }
                }
                prim::block_sync();
            }
            }
        } else if (live) {
            for (u32 t = k_start; t < k_end; t++) {
                dec_step_global<D, KV_FMT, Dim::GC, Dim::NC, Dim::CW>(
                    a, qv, rv, slot_w, row, pos_w, t, kvh, g0, gn, gqa, lane, m_g, l_g, acc);
            }
        }

        if (live) {
            #pragma unroll
            for (u32 g = 0u; g < Dim::GC; g++) {
                if (g < gn) {
                    dec_warp_write<D, Dim::NC, Dim::CW>(
                        a.sinks, a.out, row, kvh * gqa + g0 + g, a.heads, a.splits, sp,
                        a.sink_mode, lane, m_g[g], l_g[g], acc[g]);
                }
            }
        }
    }
}

}  // namespace

constexpr u32 DEC_MERGE_THREADS = 256u;

#if defined(TESSERA_CUDA)
#ifndef DEC_CUDA_MIN_BLOCKS
#define DEC_CUDA_MIN_BLOCKS 4
#endif
#ifndef DEC_TC_MIN_BLOCKS
#define DEC_TC_MIN_BLOCKS 4
#endif
#define ROCM_DEC_BOUNDS __launch_bounds__(DEC_THREADS, DEC_CUDA_MIN_BLOCKS)
#define DEC_TC_BOUNDS __launch_bounds__(DEC_THREADS, DEC_TC_MIN_BLOCKS)
#else
#ifdef DEC_ROCM_WAVES
#define ROCM_DEC_BOUNDS \
    __launch_bounds__(DEC_THREADS) __attribute__((amdgpu_waves_per_eu(DEC_ROCM_WAVES, 16)))
#define ROCM_DEC_GRP_BOUNDS \
    __launch_bounds__(DEC_GRP_THREADS) __attribute__((amdgpu_waves_per_eu(DEC_ROCM_WAVES, 16)))
#else
#define ROCM_DEC_BOUNDS __launch_bounds__(DEC_THREADS)
#define ROCM_DEC_GRP_BOUNDS __launch_bounds__(DEC_GRP_THREADS)
#endif
#endif

#define ROCM_DEC_ENTRY(NAME, BODY, DIM, FMT) ROCM_DEC_ENTRY_AT(NAME, BODY, DIM, FMT, ROCM_DEC_BOUNDS)

#define ROCM_DEC_ENTRY_AT(NAME, BODY, DIM, FMT, BOUNDS)                                      \
extern "C" __global__ BOUNDS void NAME(                                                      \
    const float* q, const u8* k_buf, const u8* v_buf,                                        \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                  \
    const u8* k_host, const u8* v_host,                                                      \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 splits,                    \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                         \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, u32 picks,                 \
    const float* slot_bias, u32 bias_stride) {                                               \
    DecArgs args{                                                                            \
        q, k_buf, v_buf, k_host, v_host, slots, positions, page_table, sinks, rel_a, rel_b,  \
        out, scale, rows, keys, heads, kv_heads, splits, before, after, sink_mode,           \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask, picks,              \
        bias_stride, slot_bias};                                                             \
    BODY<DIM, FMT>(args);                                                                    \
}

ROCM_DEC_ENTRY(rocm_dec_sunk_v2_64_f32, dec_sunk_body, 64u, 0u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_64_bf16, dec_sunk_body, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_64_fp8, dec_sunk_body, 64u, 2u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_64_int4, dec_sunk_body, 64u, 3u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_64_nvfp4, dec_sunk_body, 64u, 4u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_128_f32, dec_sunk_body, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_128_bf16, dec_sunk_body, 128u, 1u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_128_fp8, dec_sunk_body, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_128_int4, dec_sunk_body, 128u, 3u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_128_nvfp4, dec_sunk_body, 128u, 4u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_256_f32, dec_sunk_body, 256u, 0u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_256_bf16, dec_sunk_body, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_256_fp8, dec_sunk_body, 256u, 2u) ROCM_DEC_ENTRY(rocm_dec_sunk_v2_256_int4, dec_sunk_body, 256u, 3u)
ROCM_DEC_ENTRY(rocm_dec_sunk_v2_256_nvfp4, dec_sunk_body, 256u, 4u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_64_f32, dec_verify_body, 64u, 0u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_64_bf16, dec_verify_body, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_64_fp8, dec_verify_body, 64u, 2u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_64_int4, dec_verify_body, 64u, 3u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_64_nvfp4, dec_verify_body, 64u, 4u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_128_f32, dec_verify_body, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_128_bf16, dec_verify_body, 128u, 1u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_128_fp8, dec_verify_body, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_128_int4, dec_verify_body, 128u, 3u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_128_nvfp4, dec_verify_body, 128u, 4u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_256_f32, dec_verify_body, 256u, 0u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_256_bf16, dec_verify_body, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_256_fp8, dec_verify_body, 256u, 2u) ROCM_DEC_ENTRY(rocm_dec_verify_v2_256_int4, dec_verify_body, 256u, 3u)
ROCM_DEC_ENTRY(rocm_dec_verify_v2_256_nvfp4, dec_verify_body, 256u, 4u)
#if defined(TESSERA_HIP)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_64_f32, dec_grp_body, 64u, 0u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_64_bf16, dec_grp_body, 64u, 1u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_64_fp8, dec_grp_body, 64u, 2u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_64_int4, dec_grp_body, 64u, 3u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_64_nvfp4, dec_grp_body, 64u, 4u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_128_f32, dec_grp_body, 128u, 0u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_128_bf16, dec_grp_body, 128u, 1u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_128_fp8, dec_grp_body, 128u, 2u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_128_int4, dec_grp_body, 128u, 3u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_128_nvfp4, dec_grp_body, 128u, 4u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_256_f32, dec_grp_body, 256u, 0u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_256_bf16, dec_grp_body, 256u, 1u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_256_fp8, dec_grp_body, 256u, 2u, ROCM_DEC_GRP_BOUNDS) ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_256_int4, dec_grp_body, 256u, 3u, ROCM_DEC_GRP_BOUNDS)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_v2_256_nvfp4, dec_grp_body, 256u, 4u, ROCM_DEC_GRP_BOUNDS)
#endif

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
ROCM_DEC_ENTRY_AT(
    cuda_dec_verify_tc_v2_128_fp8, dec_verify_tc_body, 128u, 2u, DEC_TC_BOUNDS)
#endif

// Merges split-K partials, folds optional sinks, and applies optional gate.
extern "C" __global__ __launch_bounds__(DEC_MERGE_THREADS) void rocm_dec_merge(
    const float* parts, const float* sinks, const void* gate, float* out, u32 lists, u32 heads,
    u32 width, u32 splits, u32 sink_mode, u32 gate_mode, u32 gate_stride, u32 gate_off,
    u32 gate_bf16) {
    u32 list = blockIdx.x;
    u32 d = threadIdx.x;
    if (list >= lists || d >= width) return;

    u64 stride = u64(width + 2u);
    u64 base = u64(list) * splits * stride;
    float best = dec_neg_inf();
    bool any = false;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        if (dec_live(parts[p + 1u])) {
            float m = parts[p];
            best = any ? fmaxf(best, m) : m;
            any = true;
        }
    }
    float sk2 = dec_neg_inf();
    bool has_sk = false;
    if (sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(list % heads) : u64(list);
        float sk = sinks[sat];
        has_sk = !dec_neg_inf_bits(sk);
        sk2 = sk * DEC_LOG2E;
        if (has_sk) {
            best = any ? fmaxf(best, sk2) : sk2;
        }
    }
    float denom = has_sk ? dec_exp2(sk2 - best) : 0.0f;
    float sum = 0.0f;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        float lv = parts[p + 1u];
        if (dec_live(lv)) {
            float sc = dec_exp2(parts[p] - best);
            denom = fmaf(lv, sc, denom);
            sum = fmaf(parts[p + 2u + d], sc, sum);
        }
    }
    float inv = (any && dec_live(denom)) ? (1.0f / denom) : 0.0f;
    float y = sum * inv;
    if (gate_mode > 0u) {
        u64 g_at = u64(list) * gate_stride + gate_off + d;
        float g = (gate_bf16 != 0u) ? prim::from_bf16(static_cast<const u16*>(gate)[g_at])
                                    : static_cast<const float*>(gate)[g_at];
        if (gate_mode == 2u) g = prim::fast_sigmoid(g);
        y *= g;
    }
    out[u64(list) * width + d] = y;
}

#endif  // defined(TESSERA_HIP)
