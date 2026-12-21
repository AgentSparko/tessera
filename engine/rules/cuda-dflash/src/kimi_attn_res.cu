// Fused weighted-RMS depth attention residual and output RMSNorm kernel.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

#ifndef KAR_WARPS
#define KAR_WARPS 16u
#endif
#ifndef KAR_TRIPS
#define KAR_TRIPS 4u
#endif
#ifndef KAR_MIN_GROUPS
#define KAR_MIN_GROUPS 1u
#endif

#if !defined(KAR_V8_WARPS)
#define KAR_V8_WARPS 28u
#endif
#if !defined(KAR_V8_MIN_GROUPS)
#define KAR_V8_MIN_GROUPS 1u
#endif
#if !defined(KAR_SLOTS)
#define KAR_SLOTS 1u
#endif
#if !defined(KAR_CACHE)
#define KAR_CACHE 9u
#endif
#if !defined(KAR_V8_J_BF16)
#define KAR_V8_J_BF16 1
#endif
#if !defined(KAR_V8_L_BF16)
#define KAR_V8_L_BF16 1
#endif

#if KAR_MIN_GROUPS > 0 && (KAR_WARPS * KAR_MIN_GROUPS <= 32u)
#define KAR_BOUNDS __launch_bounds__(KAR_WARPS * 32u, KAR_MIN_GROUPS)
#else
#define KAR_BOUNDS __launch_bounds__(KAR_WARPS * 32u)
#endif

#if KAR_V8_MIN_GROUPS > 0 && (KAR_V8_WARPS * KAR_V8_MIN_GROUPS <= 32u)
#define KAR_V8_BOUNDS __launch_bounds__(KAR_V8_WARPS * 32u, KAR_V8_MIN_GROUPS)
#else
#define KAR_V8_BOUNDS __launch_bounds__(KAR_V8_WARPS * 32u)
#endif

namespace {

using namespace tessera;

constexpr u32 KAR_TH = KAR_WARPS * 32u;
constexpr u32 KAR_V8_TH = KAR_V8_WARPS * 32u;
constexpr u32 KAR_F_JOINED_BF16 = 1u << 0u;
constexpr u32 KAR_F_LAST_BF16 = 1u << 1u;
constexpr u32 KAR_F_RNORM_BF16 = 1u << 2u;
constexpr u32 KAR_F_PROJ_BF16 = 1u << 3u;
constexpr u32 KAR_F_ONORM_BF16 = 1u << 4u;
constexpr u32 KAR_F_OUT_BF16 = 1u << 5u;
constexpr u32 KAR_F_HAS_ONORM = 1u << 6u;
constexpr u32 KAR_F_STATIC_W = 1u << 7u;

TESSERA_FN float kar_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float kar_dot4(float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

TESSERA_FN float4 kar_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

TESSERA_FN float4 kar_scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

TESSERA_FN float4 kar_fma4(float4 a, float s, float4 c) {
    return make_float4(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z), fmaf(a.w, s, c.w));
}

TESSERA_FN bool kar_w_ok(float w) {
    return isfinite(w) && fabsf(w) <= 1e12f;
}

TESSERA_FN bool kar_w4_ok(float4 w) {
    return kar_w_ok(w.x) && kar_w_ok(w.y) && kar_w_ok(w.z) && kar_w_ok(w.w);
}

TESSERA_FN float4 kar_unpack_bf16x4(uint2 packed) {
    return make_float4(
        prim::from_bf16(u16(packed.x)),
        prim::from_bf16(u16(packed.x >> 16u)),
        prim::from_bf16(u16(packed.y)),
        prim::from_bf16(u16(packed.y >> 16u)));
}

TESSERA_FN float4 kar_load4(const void* p, u64 off, bool bf16) {
    if (bf16) {
        return kar_unpack_bf16x4(*reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 kar_load_w4(const void* p, u32 col, bool bf16) {
    if (bf16) {
        return kar_unpack_bf16x4(
            __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + col)));
    }
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + col));
}

TESSERA_FN void kar_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        uint2 pk = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + off) = pk;
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + off) = v;
    }
}

template <u32 WARPS, bool SYNC_AFTER = true>
TESSERA_FN float kar_block_sum(float v, u32 sg, u32 lane, float (&rms_red)[WARPS]) {
    v = kar_warp_sum(v);
    if (lane == 0u) rms_red[sg] = v;
    prim::block_sync();
    float tot = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < WARPS; w++) tot += rms_red[w];
    if constexpr (SYNC_AFTER) prim::block_sync();
    return tot;
}

TESSERA_FN bool kar_score_needs_fallback(
    bool w_bad, float dot, float sq, float inv_w, float eps) {
    if (w_bad || !isfinite(dot) || !isfinite(sq) || sq == 0.0f) return true;
    float var = sq * inv_w + eps;
    if (!isfinite(var) || var < 1e-8f || var > 1e8f) return true;
    float s = dot * rsqrtf(var);
    return !isfinite(s) || fabsf(dot) < 1e-12f || fabsf(dot) > 1e12f;
}

template <u32 WARPS>
TESSERA_FN void kar_recompute_norm_first(
    const void* src,
    u64 base,
    const void* res_norm,
    const void* res_proj,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float eps,
    bool src_bf16,
    bool rn_bf16,
    bool rp_bf16,
    float (&rms_red)[WARPS],
    float& out_score) {
    constexpr u32 TH = WARPS * 32u;
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < width; c += TH * 4u) {
        float4 v = kar_load4(src, base + c, src_bf16);
        sq += kar_dot4(v, v);
    }
    float tot_sq = kar_block_sum(sq, sg, lane, rms_red);
    float inv_r = rsqrtf(tot_sq * inv_w + eps);
    float dot = 0.0f;
    for (u32 c = tid * 4u; c < width; c += TH * 4u) {
        float4 v = kar_scale4(kar_load4(src, base + c, src_bf16), inv_r);
        float4 rn = kar_load_w4(res_norm, c, rn_bf16);
        float4 rp = kar_load_w4(res_proj, c, rp_bf16);
        dot += kar_dot4(kar_mul4(v, rn), rp);
    }
    float tot_dot = kar_block_sum(dot, sg, lane, rms_red);
    if (tid == 0u) out_score = tot_dot;
}

TESSERA_FN void kar_warp_softmax(u32 lane, float sc, bool active, float (&s_wt)[32]) {
    float mx = sc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    float e = active ? __expf(sc - mx) : 0.0f;
    float sm = kar_warp_sum(e);
    if (active) s_wt[lane] = e * (1.0f / sm);
}

template <u32 WARPS>
TESSERA_FN void kar_write_warp_red(
    float dot, float sq, u32 sg, u32 lane, u32 d, float (&red_dot)[WARPS][32],
    float (&red_sq)[WARPS][32]) {
    dot = kar_warp_sum(dot);
    sq = kar_warp_sum(sq);
    if (lane == 0u) {
        red_dot[sg][d] = dot;
        red_sq[sg][d] = sq;
    }
}

template <u32 WARPS>
TESSERA_FN void kar_resolve_scores(
    const void* joined, const void* last, u64 j_row, u64 l_base, const void* res_norm,
    const void* res_proj, u32 prev, u32 width, u32 tid, u32 sg, u32 lane, float inv_w, float eps,
    u32 flags, float (&rms_red)[WARPS], float (&s_wt)[32], u32& s_bad_mask, bool active, float sc,
    bool need_fb) {
    u32 depth = prev + 1u;
    if (sg == 0u) {
        u32 mask = __ballot_sync(0xffffffffu, need_fb);
        if (lane == 0u) s_bad_mask = mask;
        if (mask == 0u) kar_warp_softmax(lane, sc, active, s_wt);
    }
    prim::block_sync();
    u32 mask = s_bad_mask;
    if (mask != 0u) {
        bool j_bf16 = (flags & KAR_F_JOINED_BF16) != 0u;
        bool l_bf16 = (flags & KAR_F_LAST_BF16) != 0u;
        bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
        bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
        for (u32 d = 0u; d < depth; d++) {
            if ((mask & (1u << d)) == 0u) continue;
            const void* src = (d == prev) ? last : joined;
            u64 base = (d == prev) ? l_base : (j_row + u64(d) * u64(width));
            bool s_bf16 = (d == prev) ? l_bf16 : j_bf16;
            kar_recompute_norm_first<WARPS>(
                src, base, res_norm, res_proj, width, tid, sg, lane, inv_w, eps, s_bf16, rn_bf16,
                rp_bf16, rms_red, s_wt[d]);
            prim::block_sync();
        }
        if (sg == 0u) {
            float fsc = active ? s_wt[lane] : -3.402823466e38f;
            kar_warp_softmax(lane, fsc, active, s_wt);
        }
        prim::block_sync();
    }
}

template <u32 WARPS>
TESSERA_FN void kar_finish_scores(
    const void* joined, const void* last, u64 j_row, u64 l_base, const void* res_norm,
    const void* res_proj, u32 prev, u32 width, u32 tid, u32 sg, u32 lane, float inv_w, float eps,
    u32 flags, const float (&red_dot)[WARPS][32], const float (&red_sq)[WARPS][32],
    float (&rms_red)[WARPS], float (&s_wt)[32], u32& s_bad_mask) {
    bool active = (lane < prev + 1u);
    float sc = -3.402823466e38f;
    bool need_fb = false;
    if (sg == 0u && active) {
        bool w_bad = false;
#pragma unroll
        for (u32 w = 0u; w < WARPS; w++) w_bad = w_bad || (rms_red[w] != 0.0f);
        float dot = 0.0f, sq = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < WARPS; w++) {
            dot += red_dot[w][lane];
            sq += red_sq[w][lane];
        }
        need_fb = kar_score_needs_fallback(w_bad, dot, sq, inv_w, eps);
        if (!need_fb) {
            sc = dot * rsqrtf(sq * inv_w + eps);
            s_wt[lane] = sc;
        }
    }
    kar_resolve_scores<WARPS>(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w, eps,
        flags, rms_red, s_wt, s_bad_mask, active, sc, need_fb);
}

template <u32 WARPS>
TESSERA_FN float kar_out_inv(
    float osq, u32 sg, u32 lane, float (&rms_red)[WARPS], float inv_w, float out_eps) {
    return rsqrtf(kar_block_sum<WARPS, false>(osq, sg, lane, rms_red) * inv_w + out_eps);
}

template <u32 WARPS, typename SqFn, typename StoreFn>
TESSERA_FN void kar_emit_common(
    u32 flags, u32 sg, u32 lane, float inv_w, float out_eps,
    float (&rms_red)[WARPS], SqFn sq_fn, StoreFn store_fn) {
    bool o_bf16 = (flags & KAR_F_OUT_BF16) != 0u;
    bool has_onorm = (flags & KAR_F_HAS_ONORM) != 0u;
    bool on_bf16 = (flags & KAR_F_ONORM_BF16) != 0u;
    float inv_o = has_onorm
        ? kar_out_inv(sq_fn(), sg, lane, rms_red, inv_w, out_eps)
        : 1.0f;
    TESSERA_PDL_GO();
    store_fn(has_onorm, on_bf16, o_bf16, inv_o);
}

TESSERA_FN void kar_emit_trips(
    float4 (&ov)[KAR_TRIPS], const void* out_norm, void* out, u64 l_base, u32 width,
    u32 tid, u32 sg, u32 lane, float inv_w, float out_eps, u32 flags,
    float (&rms_red)[KAR_WARPS]) {
    kar_emit_common(
        flags, sg, lane, inv_w, out_eps, rms_red,
        [&]() {
            float osq = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < KAR_TRIPS; t++) {
                u32 c = (tid + t * KAR_TH) * 4u;
                if (c < width) osq += kar_dot4(ov[t], ov[t]);
            }
            return osq;
        },
        [&](bool has_onorm, bool on_bf16, bool o_bf16, float inv_o) {
#pragma unroll
            for (u32 t = 0u; t < KAR_TRIPS; t++) {
                u32 c = (tid + t * KAR_TH) * 4u;
                if (c >= width) continue;
                float4 v = ov[t];
                if (has_onorm) v = kar_mul4(kar_scale4(v, inv_o), kar_load_w4(out_norm, c, on_bf16));
                kar_store4(out, l_base + c, v, o_bf16);
            }
        });
}

template <bool F32_IO>
TESSERA_FN float4 kar_load4_t(const void* p, u64 off, bool bf16) {
    if constexpr (F32_IO) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    } else {
        return kar_load4(p, off, bf16);
    }
}

template <bool F32_IO>
TESSERA_FN void kar_mix_reg(
    const void* joined,
    const void* last,
    const void* res_norm,
    const void* res_proj,
    const void* out_norm,
    void* out,
    u64 j_row,
    u64 l_base,
    u32 prev,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float res_eps,
    float out_eps,
    u32 flags,
    bool j_bf16,
    bool l_bf16,
    float (&red_dot)[KAR_WARPS][32],
    float (&red_sq)[KAR_WARPS][32],
    float (&rms_red)[KAR_WARPS],
    float (&s_wt)[32],
    u32& s_bad_mask) {
    {
        float4 gp[KAR_TRIPS];
        bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
        bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
        bool static_w = (flags & KAR_F_STATIC_W) != 0u;
        if (!static_w) TESSERA_PDL_WAIT();
        bool lane_ok = true;
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 rn = kar_load_w4(res_norm, c, rn_bf16);
                float4 rp = kar_load_w4(res_proj, c, rp_bf16);
                lane_ok = lane_ok && kar_w4_ok(rn) && kar_w4_ok(rp);
                gp[t] = kar_mul4(rn, rp);
            } else {
                gp[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        bool warp_bad = __any_sync(0xffffffffu, !lane_ok);
        if (lane == 0u) rms_red[sg] = warp_bad ? 1.0f : 0.0f;
        if (static_w) TESSERA_PDL_WAIT();
        for (u32 d = 0u; d < prev; d++) {
            u64 j_off = j_row + u64(d) * u64(width);
            float d_dot = 0.0f;
            float d_sq = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < KAR_TRIPS; t++) {
                u32 c = (tid + t * KAR_TH) * 4u;
                if (c < width) {
                    float4 jv = kar_load4_t<F32_IO>(joined, j_off + c, j_bf16);
                    d_dot += kar_dot4(jv, gp[t]);
                    d_sq += kar_dot4(jv, jv);
                }
            }
            kar_write_warp_red(d_dot, d_sq, sg, lane, d, red_dot, red_sq);
        }
        float p_dot = 0.0f;
        float p_sq = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 pv = kar_load4_t<F32_IO>(last, l_base + c, l_bf16);
                p_dot += kar_dot4(pv, gp[t]);
                p_sq += kar_dot4(pv, pv);
            }
        }
        kar_write_warp_red(p_dot, p_sq, sg, lane, prev, red_dot, red_sq);
    }
    prim::block_sync();
    kar_finish_scores(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w,
        res_eps, flags, red_dot, red_sq, rms_red, s_wt, s_bad_mask);
    float4 ov[KAR_TRIPS];
    float wp = s_wt[prev];
#pragma unroll
    for (u32 t = 0u; t < KAR_TRIPS; t++) {
        u32 c = (tid + t * KAR_TH) * 4u;
        if (c < width) {
            ov[t] = kar_scale4(kar_load4_t<F32_IO>(last, l_base + c, l_bf16), wp);
        } else {
            ov[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    for (u32 d = 0u; d < prev; d++) {
        u64 j_off = j_row + u64(d) * u64(width);
        float wd = s_wt[d];
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 jv = kar_load4_t<F32_IO>(joined, j_off + c, j_bf16);
                ov[t] = kar_fma4(jv, wd, ov[t]);
            }
        }
    }
    kar_emit_trips(ov, out_norm, out, l_base, width, tid, sg, lane, inv_w, out_eps, flags, rms_red);
}

#ifndef KAR_V8_STREAM_LD
#define KAR_V8_STREAM_LD 0
#endif

TESSERA_FN uint4 kar_ld_u4(const void* p) {
#if KAR_V8_STREAM_LD == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    u32 a, b, c, d;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p), "l"(pol));
    return make_uint4(a, b, c, d);
#elif KAR_V8_STREAM_LD == 1
    u32 a, b, c, d;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
    return make_uint4(a, b, c, d);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

struct KarSlotBf16 {
    uint4 v;
    TESSERA_FN static KarSlotBf16 load(const void* p, u64 off) {
        return {kar_ld_u4(static_cast<const u16*>(p) + off)};
    }
    TESSERA_FN void unpack(float4& lo, float4& hi) const {
        lo = kar_unpack_bf16x4(make_uint2(v.x, v.y));
        hi = kar_unpack_bf16x4(make_uint2(v.z, v.w));
    }
};

struct KarSlotF32 {
    float4 lo;
    float4 hi;
    TESSERA_FN static KarSlotF32 load(const void* p, u64 off) {
        const float* fp = static_cast<const float*>(p) + off;
        uint4 a = kar_ld_u4(fp), b = kar_ld_u4(fp + 4u);
        return {
            make_float4(__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z), __uint_as_float(a.w)),
            make_float4(__uint_as_float(b.x), __uint_as_float(b.y), __uint_as_float(b.z), __uint_as_float(b.w)),
        };
    }
    TESSERA_FN void unpack(float4& a, float4& b) const {
        a = lo;
        b = hi;
    }
};

TESSERA_FN void kar_load_w8(const void* p, u32 col, bool bf16, float4& lo, float4& hi) {
    if (bf16) {
        uint4 pk = __ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(p) + col));
        lo = kar_unpack_bf16x4(make_uint2(pk.x, pk.y));
        hi = kar_unpack_bf16x4(make_uint2(pk.z, pk.w));
    } else {
        const float* fp = static_cast<const float*>(p) + col;
        lo = __ldg(reinterpret_cast<const float4*>(fp));
        hi = __ldg(reinterpret_cast<const float4*>(fp + 4u));
    }
}

TESSERA_FN void kar_store8(void* p, u64 off, float4 lo, float4 hi, bool bf16) {
    if (bf16) {
        u32 a = prim::to_bf16x2(lo.x, lo.y);
        u32 b = prim::to_bf16x2(lo.z, lo.w);
        u32 c = prim::to_bf16x2(hi.x, hi.y);
        u32 d = prim::to_bf16x2(hi.z, hi.w);
        *reinterpret_cast<uint4*>(static_cast<u16*>(p) + off) = make_uint4(a, b, c, d);
    } else {
        kar_store4(p, off, lo, false);
        kar_store4(p, off + 4u, hi, false);
    }
}

template <typename Slot>
TESSERA_FN void kar_v8_score_depth(
    const void* src, u64 off, u32 d, u32 col_lo, u32 col_hi, u32 tid, u32 sg, u32 lane,
    const float4 (&gp_lo)[KAR_SLOTS], const float4 (&gp_hi)[KAR_SLOTS],
    float (&red_dot)[KAR_V8_WARPS][32], float (&red_sq)[KAR_V8_WARPS][32], Slot* dst_cache) {
    float d_dot = 0.0f, d_sq = 0.0f;
#pragma unroll
    for (u32 s = 0u; s < KAR_SLOTS; s++) {
        u32 c = col_lo + (tid + s * KAR_V8_TH) * 8u;
        if (c < col_hi) {
            Slot pk = Slot::load(src, off + c);
            if (dst_cache != nullptr) dst_cache[s] = pk;
            float4 lo, hi;
            pk.unpack(lo, hi);
            d_dot += kar_dot4(lo, gp_lo[s]) + kar_dot4(hi, gp_hi[s]);
            d_sq += kar_dot4(lo, lo) + kar_dot4(hi, hi);
        }
    }
    d_dot = kar_warp_sum(d_dot);
    d_sq = kar_warp_sum(d_sq);
    if (lane == 0u) {
        red_dot[sg][d] = d_dot;
        red_sq[sg][d] = d_sq;
    }
}

TESSERA_FN float kar_v8_sq(
    const float4 (&ov_lo)[KAR_SLOTS], const float4 (&ov_hi)[KAR_SLOTS], u32 tid, u32 width) {
    float osq = 0.0f;
#pragma unroll
    for (u32 s = 0u; s < KAR_SLOTS; s++) {
        u32 c = (tid + s * KAR_V8_TH) * 8u;
        if (c < width) osq += kar_dot4(ov_lo[s], ov_lo[s]) + kar_dot4(ov_hi[s], ov_hi[s]);
    }
    return osq;
}

TESSERA_FN void kar_v8_emit(
    const void* out_norm, void* out, u64 l_base, u32 width, u32 tid, u32 sg, u32 lane, float inv_w,
    float out_eps, u32 flags, const float4 (&ov_lo)[KAR_SLOTS], const float4 (&ov_hi)[KAR_SLOTS],
    float (&rms_red)[KAR_V8_WARPS]) {
    kar_emit_common(
        flags, sg, lane, inv_w, out_eps, rms_red,
        [&]() { return kar_v8_sq(ov_lo, ov_hi, tid, width); },
        [&](bool has_onorm, bool on_bf16, bool o_bf16, float inv_o) {
#pragma unroll
            for (u32 s = 0u; s < KAR_SLOTS; s++) {
                u32 c = (tid + s * KAR_V8_TH) * 8u;
                if (c >= width) continue;
                float4 lo = ov_lo[s], hi = ov_hi[s];
                if (has_onorm) {
                    float4 ow0, ow1;
                    kar_load_w8(out_norm, c, on_bf16, ow0, ow1);
                    lo = kar_mul4(kar_scale4(lo, inv_o), ow0);
                    hi = kar_mul4(kar_scale4(hi, inv_o), ow1);
                }
                kar_store8(out, l_base + c, lo, hi, o_bf16);
            }
        });
}

struct KarArgs {
    const void* joined;
    const void* last;
    const void* res_norm;
    const void* res_proj;
    const void* out_norm;
    void* out;
    u64 j_row;
    u64 l_base;
    u32 prev;
    u32 width;
    u32 tid;
    u32 sg;
    u32 lane;
    float inv_w;
    float res_eps;
    float out_eps;
    u32 flags;
};

template <typename JSlot, typename LSlot>
TESSERA_FN void kar_v8_body(
    const KarArgs& a,
    float (&red_dot)[KAR_V8_WARPS][32],
    float (&red_sq)[KAR_V8_WARPS][32],
    float (&rms_red)[KAR_V8_WARPS],
    float (&s_wt)[32],
    u32& s_bad_mask) {
#if KAR_CACHE > 0
    LSlot last_cache[KAR_SLOTS];
#endif
#if KAR_CACHE > 1
    JSlot j_cache[KAR_CACHE - 1u][KAR_SLOTS];
#endif
    const u32 width = a.width, prev = a.prev, tid = a.tid, sg = a.sg, lane = a.lane, flags = a.flags;
    {
        float4 gp_lo[KAR_SLOTS], gp_hi[KAR_SLOTS];
        bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
        bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
        bool static_w = (flags & KAR_F_STATIC_W) != 0u;
        if (!static_w) TESSERA_PDL_WAIT();
        bool lane_ok = true;
#pragma unroll
        for (u32 s = 0u; s < KAR_SLOTS; s++) {
            u32 c = (tid + s * KAR_V8_TH) * 8u;
            if (c < width) {
                float4 rn0, rn1, rp0, rp1;
                kar_load_w8(a.res_norm, c, rn_bf16, rn0, rn1);
                kar_load_w8(a.res_proj, c, rp_bf16, rp0, rp1);
                lane_ok = lane_ok && kar_w4_ok(rn0) && kar_w4_ok(rn1)
                    && kar_w4_ok(rp0) && kar_w4_ok(rp1);
                gp_lo[s] = kar_mul4(rn0, rp0);
                gp_hi[s] = kar_mul4(rn1, rp1);

            } else {
                gp_lo[s] = gp_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        bool warp_bad = __any_sync(0xffffffffu, !lane_ok);
        if (lane == 0u) rms_red[sg] = warp_bad ? 1.0f : 0.0f;
        if (static_w) TESSERA_PDL_WAIT();
#if KAR_CACHE > 1
#pragma unroll
        for (u32 d = 0u; d < KAR_CACHE - 1u; d++) {
            if (d < prev) {
                kar_v8_score_depth<JSlot>(
                    a.joined, a.j_row + u64(d) * u64(width), d, 0u, width, tid, sg, lane, gp_lo,
                    gp_hi, red_dot, red_sq, j_cache[d]);
            }
        }
#endif
        constexpr u32 CACHED_J = (KAR_CACHE > 1u) ? (KAR_CACHE - 1u) : 0u;
        for (u32 d = CACHED_J; d < prev; d++) {
            kar_v8_score_depth<JSlot>(
                a.joined, a.j_row + u64(d) * u64(width), d, 0u, width, tid, sg, lane, gp_lo, gp_hi,
                red_dot, red_sq, nullptr);
        }
#if KAR_CACHE > 0
        kar_v8_score_depth<LSlot>(
            a.last, a.l_base, prev, 0u, width, tid, sg, lane, gp_lo, gp_hi, red_dot, red_sq,
            last_cache);
#else
        kar_v8_score_depth<LSlot>(
            a.last, a.l_base, prev, 0u, width, tid, sg, lane, gp_lo, gp_hi, red_dot, red_sq,
            nullptr);
#endif
    }
    prim::block_sync();
    kar_finish_scores<KAR_V8_WARPS>(
        a.joined, a.last, a.j_row, a.l_base, a.res_norm, a.res_proj, prev, width, tid, sg, lane,
        a.inv_w, a.res_eps, flags, red_dot, red_sq, rms_red, s_wt, s_bad_mask);

    float4 ov_lo[KAR_SLOTS], ov_hi[KAR_SLOTS];
    float wp = s_wt[prev];
#pragma unroll
    for (u32 s = 0u; s < KAR_SLOTS; s++) {
        u32 c = (tid + s * KAR_V8_TH) * 8u;
        if (c < width) {
            float4 lo, hi;
#if KAR_CACHE > 0
            last_cache[s].unpack(lo, hi);
#else
            LSlot::load(a.last, a.l_base + c).unpack(lo, hi);
#endif
            ov_lo[s] = kar_scale4(lo, wp);
            ov_hi[s] = kar_scale4(hi, wp);
        } else {
            ov_lo[s] = ov_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
#if KAR_CACHE > 1
#pragma unroll
    for (u32 d = 0u; d < KAR_CACHE - 1u; d++) {
        if (d < prev) {
            float wd = s_wt[d];
#pragma unroll
            for (u32 s = 0u; s < KAR_SLOTS; s++) {
                u32 c = (tid + s * KAR_V8_TH) * 8u;
                if (c < width) {
                    float4 lo, hi;
                    j_cache[d][s].unpack(lo, hi);
                    ov_lo[s] = kar_fma4(lo, wd, ov_lo[s]);
                    ov_hi[s] = kar_fma4(hi, wd, ov_hi[s]);
                }
            }
        }
    }
#endif
    constexpr u32 CACHED_J = (KAR_CACHE > 1u) ? (KAR_CACHE - 1u) : 0u;
    for (u32 d = CACHED_J; d < prev; d++) {
        u64 j_off = a.j_row + u64(d) * u64(width);
        float wd = s_wt[d];
#pragma unroll
        for (u32 s = 0u; s < KAR_SLOTS; s++) {
            u32 c = (tid + s * KAR_V8_TH) * 8u;
            if (c < width) {
                float4 lo, hi;
                JSlot::load(a.joined, j_off + c).unpack(lo, hi);
                ov_lo[s] = kar_fma4(lo, wd, ov_lo[s]);
                ov_hi[s] = kar_fma4(hi, wd, ov_hi[s]);
            }
        }
    }

    kar_v8_emit(
        a.out_norm, a.out, a.l_base, width, tid, sg, lane, a.inv_w, a.out_eps, flags, ov_lo, ov_hi,
        rms_red);
}

}  // namespace

#define KAR_ENTRY(NAME, BOUNDS, WARPS)                                             \
    extern "C" __global__ BOUNDS void NAME(                                        \
        const void* __restrict__ joined, const void* __restrict__ last,            \
        const void* __restrict__ res_norm, const void* __restrict__ res_proj,      \
        const void* __restrict__ out_norm, void* __restrict__ out,                 \
        tessera::u32 rows, tessera::u32 prev, tessera::u32 width, float res_eps,   \
        float out_eps, tessera::u32 flags) {                                       \
        using namespace tessera;                                                   \
        u32 row = blockIdx.x;                                                      \
        if (row >= rows) return;                                                   \
        u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;                   \
        u64 l_base = u64(row) * u64(width);                                        \
        u64 j_row = u64(row) * u64(prev) * u64(width);                             \
        float inv_w = 1.0f / float(width);                                         \
        __shared__ float red_dot[WARPS][32];                                       \
        __shared__ float red_sq[WARPS][32];                                        \
        __shared__ float rms_red[WARPS];                                           \
        __shared__ float s_wt[32];                                                 \
        __shared__ u32 s_bad_mask;

#if KAR_V8_J_BF16
using KarJSlot = KarSlotBf16;
#else
using KarJSlot = KarSlotF32;
#endif
#if KAR_V8_L_BF16
using KarLSlot = KarSlotBf16;
#else
using KarLSlot = KarSlotF32;
#endif

KAR_ENTRY(kar_mix_v8, KAR_V8_BOUNDS, KAR_V8_WARPS)
    KarArgs args{joined, last, res_norm, res_proj, out_norm, out, j_row, l_base, prev, width,
                 tid, sg, lane, inv_w, res_eps, out_eps, flags};
    kar_v8_body<KarJSlot, KarLSlot>(args, red_dot, red_sq, rms_red, s_wt, s_bad_mask);
}

KAR_ENTRY(kar_mix, KAR_BOUNDS, KAR_WARPS)
    bool j_bf16 = (flags & KAR_F_JOINED_BF16) != 0u;
    bool l_bf16 = (flags & KAR_F_LAST_BF16) != 0u;

    if (width <= KAR_TH * 4u * KAR_TRIPS) {
        if (!j_bf16 && !l_bf16) {
            kar_mix_reg<true>(
                joined, last, res_norm, res_proj, out_norm, out, j_row, l_base, prev, width, tid,
                sg, lane, inv_w, res_eps, out_eps, flags, false, false, red_dot, red_sq, rms_red,
                s_wt, s_bad_mask);
        } else {
            kar_mix_reg<false>(
                joined, last, res_norm, res_proj, out_norm, out, j_row, l_base, prev, width, tid,
                sg, lane, inv_w, res_eps, out_eps, flags, j_bf16, l_bf16, red_dot, red_sq, rms_red,
                s_wt, s_bad_mask);
        }
        return;
    }

    // Streaming fallback for widths larger than the register cache.
    bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
    bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
    bool on_bf16 = (flags & KAR_F_ONORM_BF16) != 0u;
    bool o_bf16 = (flags & KAR_F_OUT_BF16) != 0u;
    bool has_onorm = (flags & KAR_F_HAS_ONORM) != 0u;
    TESSERA_PDL_WAIT();
    for (u32 d = 0u; d < prev; d++) {
        u64 j_off = j_row + u64(d) * u64(width);
        float d_dot = 0.0f;
        float d_sq = 0.0f;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 rn = kar_load_w4(res_norm, c, rn_bf16);
            float4 rp = kar_load_w4(res_proj, c, rp_bf16);
            float4 jv = kar_load4(joined, j_off + c, j_bf16);
            d_dot += kar_dot4(kar_mul4(jv, rn), rp);
            d_sq += kar_dot4(jv, jv);
        }
        kar_write_warp_red(d_dot, d_sq, sg, lane, d, red_dot, red_sq);
    }
    {
        float p_dot = 0.0f;
        float p_sq = 0.0f;
        bool lane_ok = true;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 rn = kar_load_w4(res_norm, c, rn_bf16);
            float4 rp = kar_load_w4(res_proj, c, rp_bf16);
            lane_ok = lane_ok && kar_w4_ok(rn) && kar_w4_ok(rp);
            float4 pv = kar_load4(last, l_base + c, l_bf16);
            p_dot += kar_dot4(kar_mul4(pv, rn), rp);
            p_sq += kar_dot4(pv, pv);
        }
        bool warp_bad = __any_sync(0xffffffffu, !lane_ok);
        if (lane == 0u) rms_red[sg] = warp_bad ? 1.0f : 0.0f;
        kar_write_warp_red(p_dot, p_sq, sg, lane, prev, red_dot, red_sq);
    }
    prim::block_sync();
    kar_finish_scores(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w,
        res_eps, flags, red_dot, red_sq, rms_red, s_wt, s_bad_mask);

    if (has_onorm) {
        float osq = 0.0f;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            osq += kar_dot4(acc, acc);
        }
        float inv_o = kar_out_inv(osq, sg, lane, rms_red, inv_w, out_eps);
        TESSERA_PDL_GO();
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            float4 ow = kar_load_w4(out_norm, c, on_bf16);
            kar_store4(out, l_base + c, kar_mul4(kar_scale4(acc, inv_o), ow), o_bf16);
        }
    } else {
        TESSERA_PDL_GO();
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            kar_store4(out, l_base + c, acc, o_bf16);
        }
    }
}

extern "C" __global__ KAR_V8_BOUNDS void kar_split_score(
    const void* __restrict__ joined, const void* __restrict__ last,
    const void* __restrict__ res_norm, const void* __restrict__ res_proj, float* __restrict__ part,
    tessera::u32 rows, tessera::u32 prev, tessera::u32 width, tessera::u32 splits,
    tessera::u32 flags) {
    using namespace tessera;
    u32 split = blockIdx.x, row = blockIdx.y;
    if (split >= splits || row >= rows) return;
    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 chunk_cols = (((width >> 3u) + splits - 1u) / splits) << 3u;
    u32 col_lo = split * chunk_cols, col_hi = col_lo + chunk_cols;
    if (col_hi > width) col_hi = width;
    u64 l_base = u64(row) * u64(width), j_row = u64(row) * u64(prev) * u64(width);
    __shared__ float red_dot[KAR_V8_WARPS][32], red_sq[KAR_V8_WARPS][32];
    __shared__ u32 s_w_bad;
    if (tid == 0u) s_w_bad = 0u;
    prim::block_sync();
    float4 gp_lo[KAR_SLOTS], gp_hi[KAR_SLOTS];
    bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u, rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
    bool static_w = (flags & KAR_F_STATIC_W) != 0u;
    if (!static_w) TESSERA_PDL_WAIT();
    bool lane_ok = true;
#pragma unroll
    for (u32 s = 0u; s < KAR_SLOTS; s++) {
        u32 c = col_lo + (tid + s * KAR_V8_TH) * 8u;
        if (c < col_hi) {
            float4 rn0, rn1, rp0, rp1;
            kar_load_w8(res_norm, c, rn_bf16, rn0, rn1);
            kar_load_w8(res_proj, c, rp_bf16, rp0, rp1);
            lane_ok = lane_ok && kar_w4_ok(rn0) && kar_w4_ok(rn1) && kar_w4_ok(rp0) && kar_w4_ok(rp1);
            gp_lo[s] = kar_mul4(rn0, rp0); gp_hi[s] = kar_mul4(rn1, rp1);
        } else {
            gp_lo[s] = gp_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (__any_sync(0xffffffffu, !lane_ok) && lane == 0u) atomicOr(&s_w_bad, 1u);
    if (static_w) TESSERA_PDL_WAIT();
    for (u32 d = 0u; d < prev; d++) {
        kar_v8_score_depth<KarJSlot>(
            joined, j_row + u64(d) * u64(width), d, col_lo, col_hi, tid, sg, lane, gp_lo, gp_hi,
            red_dot, red_sq, nullptr);
    }
    kar_v8_score_depth<KarLSlot>(
        last, l_base, prev, col_lo, col_hi, tid, sg, lane, gp_lo, gp_hi, red_dot, red_sq, nullptr);
    prim::block_sync();
    if (sg == 0u) {
        float* dst = part + (u64(row) * u64(splits) + u64(split)) * 65ull;
        if (lane < prev + 1u) {
            float dot = 0.0f, sq = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < KAR_V8_WARPS; w++) { dot += red_dot[w][lane]; sq += red_sq[w][lane]; }
            dst[lane] = dot; dst[32u + lane] = sq;
        }
        if (lane == 0u) dst[64u] = (s_w_bad != 0u) ? 1.0f : 0.0f;
    }
    TESSERA_PDL_GO();
}

extern "C" __global__ KAR_V8_BOUNDS void kar_split_finish(
    const void* __restrict__ joined, const void* __restrict__ last,
    const void* __restrict__ res_norm, const void* __restrict__ res_proj,
    const void* __restrict__ out_norm, const float* __restrict__ part, void* __restrict__ out,
    tessera::u32 rows, tessera::u32 prev, tessera::u32 width, tessera::u32 splits,
    float res_eps, float out_eps, tessera::u32 flags) {
    using namespace tessera;
    TESSERA_PDL_WAIT();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u64 l_base = u64(row) * u64(width), j_row = u64(row) * u64(prev) * u64(width);
    float inv_w = 1.0f / float(width);
    __shared__ float rms_red[KAR_V8_WARPS], s_wt[32];
    __shared__ u32 s_bad_mask;

    bool active = (lane < prev + 1u);
    float sc = -3.402823466e38f;
    bool need_fb = false;
    if (sg == 0u) {
        const float* rpart = part + u64(row) * u64(splits) * 65ull;
        bool w_bad = false;
        for (u32 sp = 0u; sp < splits; sp++) {
            if (rpart[u64(sp) * 65ull + 64ull] != 0.0f) w_bad = true;
        }
        if (active) {
            float dot = 0.0f, sq = 0.0f;
            for (u32 sp = 0u; sp < splits; sp++) {
                const float* p = rpart + u64(sp) * 65ull;
                dot += p[lane];
                sq += p[32u + lane];
            }
            need_fb = kar_score_needs_fallback(w_bad, dot, sq, inv_w, res_eps);
            if (!need_fb) {
                sc = dot * rsqrtf(sq * inv_w + res_eps);
                s_wt[lane] = sc;
            }
        }
    }
    kar_resolve_scores<KAR_V8_WARPS>(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w, res_eps,
        flags, rms_red, s_wt, s_bad_mask, active, sc, need_fb);

    float4 ov_lo[KAR_SLOTS], ov_hi[KAR_SLOTS];
    float wp = s_wt[prev];
#pragma unroll
    for (u32 s = 0u; s < KAR_SLOTS; s++) {
        u32 c = (tid + s * KAR_V8_TH) * 8u;
        if (c < width) {
            float4 lo, hi;
            KarLSlot::load(last, l_base + c).unpack(lo, hi);
            ov_lo[s] = kar_scale4(lo, wp);
            ov_hi[s] = kar_scale4(hi, wp);
        } else {
            ov_lo[s] = ov_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    for (u32 d = 0u; d < prev; d++) {
        u64 j_off = j_row + u64(d) * u64(width);
        float wd = s_wt[d];
#pragma unroll
        for (u32 s = 0u; s < KAR_SLOTS; s++) {
            u32 c = (tid + s * KAR_V8_TH) * 8u;
            if (c < width) {
                float4 lo, hi;
                KarJSlot::load(joined, j_off + c).unpack(lo, hi);
                ov_lo[s] = kar_fma4(lo, wd, ov_lo[s]);
                ov_hi[s] = kar_fma4(hi, wd, ov_hi[s]);
            }
        }
    }

    kar_v8_emit(
        out_norm, out, l_base, width, tid, sg, lane, inv_w, out_eps, flags, ov_lo, ov_hi, rms_red);
}

#undef KAR_ENTRY

#endif
