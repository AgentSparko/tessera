// Zero-shared-memory fused RMSNorm * gate(z) CUDA/HIP kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if defined(TESSERA_HIP)
#define NG_W1_THREADS 32
#define NG_W4_THREADS 128
#if defined(NG_WAVES)
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(NG_WAVES, 16)))
#else
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH)
#endif
#define ng_ldg(p) (*(p))
#define ng_ldcs(p) (*(p))
#else
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH, MG)
#define ng_ldg(p) __ldg(p)
#define ng_ldcs(p) __ldcs(p)
#endif

#ifndef NG_FAST_PATH
#define NG_FAST_PATH 1
#endif
#ifndef NG_SLOTS
#define NG_SLOTS 0
#endif
#if !defined(NG_POST_SLOTS)
#define NG_POST_SLOTS 4
#endif
#if !defined(NG_RESID_FLAGS)
#define NG_RESID_FLAGS 0
#endif

namespace {

TESSERA_FN float ng_warp_reduce(float val) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) val += __shfl_xor_sync(0xffffffffu, val, int(d));
    return val;
#else
    return prim::wave_sum_f32(val);
#endif
}

TESSERA_FN float ng_maxf(float a, float b) { return (a != a || b != b) ? (a + b) : fmaxf(a, b); }

TESSERA_FN float ng_warp_max(float val) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u)
#if defined(TESSERA_CUDA)
        val = ng_maxf(val, __shfl_xor_sync(0xffffffffu, val, int(d)));
#else
        val = ng_maxf(val, prim::wave_xor_f32(val, d));
#endif
    return val;
}

TESSERA_FN float ng_absmax4(float4 v) { return ng_maxf(ng_maxf(fabsf(v.x), fabsf(v.y)), ng_maxf(fabsf(v.z), fabsf(v.w))); }
TESSERA_FN float ng_gate_val(float z, u32 silu) {
#if defined(TESSERA_CUDA) && NG_FAST_PATH
    float s = __frcp_rn(1.0f + __expf(-z));
#else
    float s = 1.0f / (1.0f + expf(-z));
#endif
    return silu != 0u ? (z * s) : s;
}
TESSERA_FN float4 ng_unpack_bf16x4(uint2 p) {
    return make_float4(prim::from_bf16(u16(p.x)), prim::from_bf16(u16(p.x >> 16u)), prim::from_bf16(u16(p.y)), prim::from_bf16(u16(p.y >> 16u)));
}
TESSERA_FN uint4 ng_ld8_bf16(const void* p, u64 off, bool cs) {
    auto* q = reinterpret_cast<const uint4*>(static_cast<const u16*>(p) + off);
    return cs ? ng_ldcs(q) : ng_ldg(q);
}
TESSERA_FN void ng_st8_raw(void* p, u64 off, u32 v0, u32 v1, u32 v2, u32 v3) {
    auto* q = reinterpret_cast<uint4*>(static_cast<u16*>(p) + off);
#if defined(TESSERA_CUDA) && NG_FAST_PATH
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(q), "r"(v0), "r"(v1), "r"(v2), "r"(v3));
#else
    *q = make_uint4(v0, v1, v2, v3);
#endif
}

TESSERA_FN float4 ng_load4(const void* p, u64 off, bool bf16, bool cs = false) {
    if (bf16) { auto* q = reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off); return ng_unpack_bf16x4(cs ? ng_ldcs(q) : *q); }
    auto* q = reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    return cs ? ng_ldcs(q) : *q;
}
TESSERA_FN float4 ng_load_w4(const void* w, u32 col, bool bf16) {
    if (bf16) return ng_unpack_bf16x4(ng_ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(w) + col)));
    return ng_ldg(reinterpret_cast<const float4*>(static_cast<const float*>(w) + col));
}
TESSERA_FN void ng_store4(void* p, u64 off, float4 v, bool bf16, bool cs = true) {
    if (bf16) {
        u32 lo = prim::to_bf16x2(v.x, v.y), hi = prim::to_bf16x2(v.z, v.w);
        auto* q = reinterpret_cast<uint2*>(static_cast<u16*>(p) + off);
#if defined(TESSERA_CUDA) && NG_FAST_PATH
        if (cs) { asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(q), "r"(lo), "r"(hi)); return; }
#endif
        *q = make_uint2(lo, hi);
    } else {
        auto* q = reinterpret_cast<float4*>(static_cast<float*>(p) + off);
#if defined(TESSERA_CUDA) && NG_FAST_PATH
        if (cs) { asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); return; }
#endif
        *q = v;
    }
    (void)cs;
}

TESSERA_FN float4 ng_apply4(float4 xv, float4 wv, float4 zv, float inv, u32 silu) {
    return make_float4(((xv.x * inv) * wv.x) * ng_gate_val(zv.x, silu), ((xv.y * inv) * wv.y) * ng_gate_val(zv.y, silu),
                       ((xv.z * inv) * wv.z) * ng_gate_val(zv.z, silu), ((xv.w * inv) * wv.w) * ng_gate_val(zv.w, silu));
}
TESSERA_FN float ng_ss4(float4 v, float s) { return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s)))); }
TESSERA_FN float4 ng_div4(float4 v, float a) { return make_float4(v.x / a, v.y / a, v.z / a, v.w / a); }
TESSERA_FN float ng_ss8_bf16(uint4 r, float s) { return ng_ss4(ng_unpack_bf16x4(make_uint2(r.z, r.w)), ng_ss4(ng_unpack_bf16x4(make_uint2(r.x, r.y)), s)); }
TESSERA_FN float ng_max8_bf16(uint4 r, float m) { return ng_maxf(m, ng_maxf(ng_absmax4(ng_unpack_bf16x4(make_uint2(r.x, r.y))), ng_absmax4(ng_unpack_bf16x4(make_uint2(r.z, r.w))))); }
TESSERA_FN float ng_ss8_div(uint4 r, float a, float s) { return ng_ss4(ng_div4(ng_unpack_bf16x4(make_uint2(r.z, r.w)), a), ng_ss4(ng_div4(ng_unpack_bf16x4(make_uint2(r.x, r.y)), a), s)); }

template <typename MaxFn, typename Ss2Fn>
TESSERA_FN float ng_rms_inv(float ss, float inv_w, float eps, float& pre, MaxFn max_fn, Ss2Fn ss2_fn) {
    float mean_sq = ng_warp_reduce(ss) * inv_w + eps;
    pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) return rsqrtf(mean_sq);
    float amax = ng_warp_max(max_fn());
    if (amax > 0.0f && isfinite(amax)) {
        pre = amax;
        return rsqrtf(ng_warp_reduce(ss2_fn(amax)) * inv_w + (eps / amax) / amax);
    }
    return rsqrtf(mean_sq);
}

TESSERA_FN void ng_bf16_v8_emit(
    uint4 xr, const void* __restrict__ w, const void* __restrict__ z, void* __restrict__ out,
    u64 base, u32 c, float pre, float inv, u32 silu) {
    uint4 wr = ng_ld8_bf16(w, c, false), zr = ng_ld8_bf16(z, base + c, true);
    float4 xa = ng_unpack_bf16x4(make_uint2(xr.x, xr.y));
    if (pre != 0.0f) xa = ng_div4(xa, pre);
    float4 oa = ng_apply4(xa, ng_unpack_bf16x4(make_uint2(wr.x, wr.y)), ng_unpack_bf16x4(make_uint2(zr.x, zr.y)), inv, silu);
    u32 v0 = prim::to_bf16x2(oa.x, oa.y), v1 = prim::to_bf16x2(oa.z, oa.w);
    float4 xb = ng_unpack_bf16x4(make_uint2(xr.z, xr.w));
    if (pre != 0.0f) xb = ng_div4(xb, pre);
    float4 ob = ng_apply4(xb, ng_unpack_bf16x4(make_uint2(wr.z, wr.w)), ng_unpack_bf16x4(make_uint2(zr.z, zr.w)), inv, silu);
    ng_st8_raw(out, base + c, v0, v1, prim::to_bf16x2(ob.x, ob.y), prim::to_bf16x2(ob.z, ob.w));
}

template <u32 SLOTS>
TESSERA_FN void ng_run_bf16_v8_cached(
    const void* __restrict__ x, const void* __restrict__ w, const void* __restrict__ z,
    void* __restrict__ out, u64 base, u32 lane, u32 width, float inv_w, float eps, u32 act_silu) {
    uint4 xraw[SLOTS];
    float ss = 0.0f, pre = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < SLOTS; t++) {
        u32 c = (t << 8u) + (lane << 3u);
        if (c < width) { xraw[t] = ng_ld8_bf16(x, base + c, true); ss = ng_ss8_bf16(xraw[t], ss); }
    }
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < SLOTS; t++) if (((t << 8u) + (lane << 3u)) < width) m = ng_max8_bf16(xraw[t], m);
            return m; },
        [&](float s) { float s2 = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < SLOTS; t++) if (((t << 8u) + (lane << 3u)) < width) s2 = ng_ss8_div(xraw[t], s, s2);
            return s2; });
#pragma unroll
    for (u32 t = 0u; t < SLOTS; t++) {
        u32 c = (t << 8u) + (lane << 3u);
        if (c < width) ng_bf16_v8_emit(xraw[t], w, z, out, base, c, pre, inv, act_silu);
    }
}

template <u32 SLOTS, typename EvFn, typename PutFn>
TESSERA_FN void ng_cached_f4(u32 lane, u32 width, float inv_w, float eps, EvFn ev, PutFn put) {
    float4 buf[SLOTS];
    float ss = 0.0f, pre = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < SLOTS; t++) {
        u32 c = (t << 7u) + (lane << 2u);
        if (c < width) { buf[t] = ev(c); ss = ng_ss4(buf[t], ss); }
    }
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < SLOTS; t++) if (((t << 7u) + (lane << 2u)) < width) m = ng_maxf(m, ng_absmax4(buf[t]));
            return m; },
        [&](float a) { float s2 = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < SLOTS; t++) if (((t << 7u) + (lane << 2u)) < width) { buf[t] = ng_div4(buf[t], a); s2 = ng_ss4(buf[t], s2); }
            return s2; });
#pragma unroll
    for (u32 t = 0u; t < SLOTS; t++) if (((t << 7u) + (lane << 2u)) < width) put((t << 7u) + (lane << 2u), buf[t], inv);
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_run_row(
    const void* __restrict__ x, const void* __restrict__ w, const void* __restrict__ z,
    void* __restrict__ out, float eps, u32 rows, u32 width, u32 act_silu,
    bool x_bf16, bool w_bf16, bool z_bf16, bool o_bf16) {
    u32 row = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (row >= rows) return;
    u32 lane = threadIdx.x & 31u;
    u64 base = u64(row) * u64(width);
    float inv_w = 1.0f / static_cast<float>(width), pre = 0.0f;

    if (width == 128u) {
        u32 col = lane << 2u;
        float4 xv = ng_load4(x, base + col, x_bf16, true), zv = ng_load4(z, base + col, z_bf16, true);
        float4 wv = ng_load_w4(w, col, w_bf16);
        float inv = ng_rms_inv(ng_ss4(xv, 0.0f), inv_w, eps, pre, [&] { return ng_absmax4(xv); },
                               [&](float a) { xv = ng_div4(xv, a); return ng_ss4(xv, 0.0f); });
        ng_store4(out, base + col, ng_apply4(xv, wv, zv, inv, act_silu), o_bf16);
        return;
    }

#if defined(TESSERA_CUDA) && NG_FAST_PATH
    bool bf16_v8 = x_bf16 && w_bf16 && z_bf16 && o_bf16 && (width & 7u) == 0u &&
        ((reinterpret_cast<u64>(x) | reinterpret_cast<u64>(w) |
          reinterpret_cast<u64>(z) | reinterpret_cast<u64>(out)) & 15ull) == 0ull;
    if (bf16_v8) {
#if NG_SLOTS > 0
        if (width <= u32(NG_SLOTS) * 256u) {
            ng_run_bf16_v8_cached<u32(NG_SLOTS)>(x, w, z, out, base, lane, width, inv_w, eps, act_silu);
            return;
        }
#endif
        float ss = 0.0f;
        for (u32 c = lane << 3u; c < width; c += 256u) ss = ng_ss8_bf16(ng_ld8_bf16(x, base + c, false), ss);
        float inv = ng_rms_inv(
            ss, inv_w, eps, pre,
            [&] { float m = 0.0f; for (u32 c = lane << 3u; c < width; c += 256u) m = ng_max8_bf16(ng_ld8_bf16(x, base + c, false), m); return m; },
            [&](float s) { float s2 = 0.0f; for (u32 c = lane << 3u; c < width; c += 256u) s2 = ng_ss8_div(ng_ld8_bf16(x, base + c, false), s, s2); return s2; });
        for (u32 c = lane << 3u; c < width; c += 256u)
            ng_bf16_v8_emit(ng_ld8_bf16(x, base + c, false), w, z, out, base, c, pre, inv, act_silu);
        return;
    }
#if NG_SLOTS > 0
    if (width <= u32(NG_SLOTS) * 128u) {
        ng_cached_f4<u32(NG_SLOTS)>(
            lane, width, inv_w, eps, [&](u32 c) { return ng_load4(x, base + c, x_bf16, true); },
            [&](u32 c, float4 xv, float inv) {
                ng_store4(out, base + c, ng_apply4(xv, ng_load_w4(w, c, w_bf16), ng_load4(z, base + c, z_bf16, true), inv, act_silu), o_bf16);
            });
        return;
    }
#endif
#endif

    float ss = 0.0f;
    for (u32 c = lane << 2u; c < width; c += 128u) ss = ng_ss4(ng_load4(x, base + c, x_bf16), ss);
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) m = ng_maxf(m, ng_absmax4(ng_load4(x, base + c, x_bf16))); return m; },
        [&](float a) { float s2 = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) s2 = ng_ss4(ng_div4(ng_load4(x, base + c, x_bf16), a), s2); return s2; });
    for (u32 c = lane << 2u; c < width; c += 128u) {
        float4 xv = ng_load4(x, base + c, x_bf16);
        if (pre != 0.0f) xv = ng_div4(xv, pre);
        ng_store4(out, base + c, ng_apply4(xv, ng_load_w4(w, c, w_bf16), ng_load4(z, base + c, z_bf16, true), inv, act_silu), o_bf16);
    }
}

#if defined(TESSERA_CUDA)
TESSERA_FN float4 ng_post_eval4(
    const void* __restrict__ scan, const void* __restrict__ x, const void* __restrict__ d,
    const void* __restrict__ g, u64 base, u32 g0, u32 col, u32 head_dim, u32 hd_shift, u32 flags) {
    float4 yv = ng_load4(scan, base + col, (flags & 16u) != 0u, true);
    if ((flags & 4u) != 0u) {
        float4 xv = ng_load4(x, base + col, (flags & 32u) != 0u, true);
        u32 hi = hd_shift != 0u ? ((g0 + col) >> hd_shift) : ((g0 + col) / head_dim);
        float dv = (flags & 8u) != 0u ? prim::from_bf16(static_cast<const u16*>(d)[hi])
                                      : __ldg(static_cast<const float*>(d) + hi);
        yv = make_float4(fmaf(xv.x, dv, yv.x), fmaf(xv.y, dv, yv.y), fmaf(xv.z, dv, yv.z), fmaf(xv.w, dv, yv.w));
    }
    float4 gv = ng_load4(g, base + col, (flags & 64u) != 0u, true);
    u32 silu = flags & 1u;
    return make_float4(yv.x * ng_gate_val(gv.x, silu), yv.y * ng_gate_val(gv.y, silu),
                       yv.z * ng_gate_val(gv.z, silu), yv.w * ng_gate_val(gv.w, silu));
}

template <typename EvFn, typename PutFn>
TESSERA_FN void ng_stream_f4(u32 lane, u32 width, float inv_w, float eps, EvFn ev, PutFn put) {
    float ss = 0.0f, pre = 0.0f;
    for (u32 c = lane << 2u; c < width; c += 128u) ss = ng_ss4(ev(c), ss);
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) m = ng_maxf(m, ng_absmax4(ev(c))); return m; },
        [&](float a) { float s2 = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) s2 = ng_ss4(ng_div4(ev(c), a), s2); return s2; });
    for (u32 c = lane << 2u; c < width; c += 128u) { float4 v = ev(c); put(c, pre != 0.0f ? ng_div4(v, pre) : v, inv); }
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_post_row(
    const void* __restrict__ scan, const void* __restrict__ x, const void* __restrict__ d,
    const void* __restrict__ g, const void* __restrict__ w, void* __restrict__ out,
    float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags) {
    u32 gid = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (gid >= rows * groups) return;
    u32 lane = threadIdx.x & 31u, row = gid / groups, grp = gid % groups;
    u32 g0 = grp * width, hd_shift = ((head_dim & (head_dim - 1u)) == 0u) ? (31u - __clz(head_dim)) : 0u;
    u64 base = u64(row) * (u64(groups) * u64(width)) + u64(g0);
    bool wb = (flags & 2u) != 0u, ob = (flags & 128u) != 0u;
    float inv_w = 1.0f / static_cast<float>(width);
    auto ev = [&](u32 c) { return ng_post_eval4(scan, x, d, g, base, g0, c, head_dim, hd_shift, flags); };
    auto put = [&](u32 c, float4 v, float inv) {
        float4 wv = ng_load_w4(w, g0 + c, wb);
        ng_store4(out, base + c, make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w), ob);
    };
#if NG_POST_SLOTS > 0
    if (width <= u32(NG_POST_SLOTS) * 128u) { ng_cached_f4<u32(NG_POST_SLOTS)>(lane, width, inv_w, eps, ev, put); return; }
#endif
    ng_stream_f4(lane, width, inv_w, eps, ev, put);
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_resid_row(
    const void* __restrict__ y, const void* __restrict__ w, const void* __restrict__ res,
    const void* __restrict__ sc, void* __restrict__ out, float eps, float in_scale, u32 rows,
    u32 width) {
    u32 row = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u), lane = threadIdx.x & 31u;
    if (row >= rows) return;
    constexpr u32 F = NG_RESID_FLAGS;
    constexpr bool YB = F & 1u, WB = F & 2u, RB = F & 4u, SB = F & 8u, OB = F & 16u;
    constexpr bool HAS_IN = F & 32u, HAS_ADD = F & 64u, HAS_SC = F & 128u;
    u64 base = u64(row) * width;
    float out_s = 1.0f, inv_w = 1.0f / static_cast<float>(width);
    if constexpr (HAS_SC) out_s = SB ? prim::from_bf16(*static_cast<const u16*>(sc)) : *static_cast<const float*>(sc); else (void)sc;
    auto ev = [&](u32 c) {
        float4 v = ng_load4(y, base + c, YB, true);
        if constexpr (HAS_IN) return make_float4(v.x * in_scale, v.y * in_scale, v.z * in_scale, v.w * in_scale); else { (void)in_scale; return v; }
    };
    auto put = [&](u32 c, float4 v, float inv) {
        float4 wv = ng_load_w4(w, c, WB), o = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        if constexpr (HAS_ADD) { float4 r = ng_load4(res, base + c, RB, true); o.x += r.x; o.y += r.y; o.z += r.z; o.w += r.w; } else (void)res;
        if constexpr (HAS_SC) { o.x *= out_s; o.y *= out_s; o.z *= out_s; o.w *= out_s; }
        ng_store4(out, base + c, o, OB, false);
    };
#if NG_POST_SLOTS > 0
    float4 buf[NG_POST_SLOTS]; float ss = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(NG_POST_SLOTS); t++) { u32 c = (t << 7u) + (lane << 2u); if (c < width) { buf[t] = ev(c); ss = ng_ss4(buf[t], ss); } }
    float inv = rsqrtf(ng_warp_reduce(ss) * inv_w + eps);
#pragma unroll
    for (u32 t = 0u; t < u32(NG_POST_SLOTS); t++) { u32 c = (t << 7u) + (lane << 2u); if (c < width) put(c, buf[t], inv); }
#else
    ng_stream_f4(lane, width, inv_w, eps, ev, put);
#endif
}
#endif

}  // namespace

#define NG_ENTRY(NAME, WARPS, TH, MG, XB, WB, ZB, OB)                                              \
    extern "C" __global__ NG_BOUNDS(TH, MG) void NAME(                                             \
        const void* x, const void* w, const void* z, void* out, float eps, u32 rows, u32 width,    \
        u32 mode) {                                                                                \
        ng_run_row<WARPS>(x, w, z, out, eps, rows, width, mode & 1u, XB, WB, ZB, OB);              \
    }

NG_ENTRY(ng_w1_f32, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, false, false, false, false)
NG_ENTRY(ng_w1_wbf16, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, false, true, false, false)
NG_ENTRY(ng_w1_bf16, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, true, true, true, true)
NG_ENTRY(ng_w1_mixed, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, (mode & 2u) != 0u, (mode & 4u) != 0u,
         (mode & 8u) != 0u, (mode & 16u) != 0u)
NG_ENTRY(ng_w4_f32, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, false, false, false, false)
NG_ENTRY(ng_w4_wbf16, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, false, true, false, false)
NG_ENTRY(ng_w4_bf16, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, true, true, true, true)
NG_ENTRY(ng_w4_mixed, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, (mode & 2u) != 0u, (mode & 4u) != 0u,
         (mode & 8u) != 0u, (mode & 16u) != 0u)

#if defined(TESSERA_CUDA)
#define NG_POST_ENTRY(NAME, WARPS, TH, MG)                                                         \
    extern "C" __global__ NG_BOUNDS(TH, MG) void NAME(                                             \
        const void* scan, const void* x, const void* d, const void* g, const void* w, void* out,   \
        float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags) {                     \
        TESSERA_PDL();                                                                             \
        ng_post_row<WARPS>(scan, x, d, g, w, out, eps, rows, groups, width, head_dim, flags);      \
    }
NG_POST_ENTRY(ng_post_w1, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS)
NG_POST_ENTRY(ng_post_w4, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS)
#undef NG_POST_ENTRY
#define NG_RESID_ENTRY(NAME, WARPS, TH, MG)                                                        \
    extern "C" __global__ NG_BOUNDS(TH, MG) void NAME(                                             \
        const void* y, const void* w, const void* res, const void* sc, void* out, float eps,       \
        float in_scale, u32 rows, u32 width) {                                                     \
        TESSERA_PDL();                                                                             \
        ng_resid_row<WARPS>(y, w, res, sc, out, eps, in_scale, rows, width);                       \
    }
NG_RESID_ENTRY(ng_resid_w1, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS)
NG_RESID_ENTRY(ng_resid_w4, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS)
#undef NG_RESID_ENTRY
#endif

#undef NG_ENTRY
#undef NG_BOUNDS
#undef ng_ldg

#endif
