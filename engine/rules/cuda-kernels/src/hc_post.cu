// Fused CUDA HyperConn residual injection kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>

#ifndef HCP_THREADS
#define HCP_THREADS 256
#endif
#ifndef HCP_MIN_BLOCKS
#define HCP_MIN_BLOCKS 0
#endif
#if defined(TESSERA_HIP) && defined(HCP_WAVES)
#define HCP_BOUNDS __launch_bounds__(HCP_THREADS) __attribute__((amdgpu_waves_per_eu(HCP_WAVES, 16)))
#elif defined(TESSERA_HIP)
#define HCP_BOUNDS __launch_bounds__(HCP_THREADS)
#elif HCP_MIN_BLOCKS > 0
#define HCP_BOUNDS __launch_bounds__(HCP_THREADS, HCP_MIN_BLOCKS)
#else
#define HCP_BOUNDS __launch_bounds__(HCP_THREADS)
#endif

#ifndef HCP_NORM_THREADS
#define HCP_NORM_THREADS 320
#endif
#ifndef HCP_NORM_MIN_BLOCKS
#define HCP_NORM_MIN_BLOCKS 0
#endif
#if defined(TESSERA_HIP) && defined(HCP_NORM_WAVES)
#define HCP_NORM_BOUNDS __launch_bounds__(HCP_NORM_THREADS) __attribute__((amdgpu_waves_per_eu(HCP_NORM_WAVES, 16)))
#elif defined(TESSERA_HIP)
#define HCP_NORM_BOUNDS __launch_bounds__(HCP_NORM_THREADS)
#elif HCP_NORM_MIN_BLOCKS > 0
#define HCP_NORM_BOUNDS __launch_bounds__(HCP_NORM_THREADS, HCP_NORM_MIN_BLOCKS)
#else
#define HCP_NORM_BOUNDS __launch_bounds__(HCP_NORM_THREADS)
#endif
#if !defined(HCP_SLOTS)
#define HCP_SLOTS 1u
#endif
#ifndef HCP_NORM_INJ_MIN_BLOCKS
#define HCP_NORM_INJ_MIN_BLOCKS 3
#endif
#define HCP_INJ_BLK ((HCP_SLOTS > 2u) ? 1 : ((HCP_SLOTS > 1u && HCP_NORM_INJ_MIN_BLOCKS > 2) ? 2 : HCP_NORM_INJ_MIN_BLOCKS))
#if defined(TESSERA_HIP) && defined(HCP_NORM_INJ_WAVES)
#define HCP_NORM_INJ_BOUNDS __launch_bounds__(HCP_NORM_THREADS) __attribute__((amdgpu_waves_per_eu(HCP_NORM_INJ_WAVES, 16)))
#elif defined(TESSERA_HIP)
#define HCP_NORM_INJ_BOUNDS __launch_bounds__(HCP_NORM_THREADS)
#else
#define HCP_NORM_INJ_BOUNDS __launch_bounds__(HCP_NORM_THREADS, HCP_INJ_BLK)
#endif
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
using namespace tessera;
namespace {
constexpr u32 HCP_NORM_WARPS = HCP_NORM_THREADS >> 5u;

TESSERA_FN float4 hc_unpack4(u32 lo, u32 hi) {
    return make_float4(
        prim::from_bf16(u16(lo)), prim::from_bf16(u16(lo >> 16u)),
        prim::from_bf16(u16(hi)), prim::from_bf16(u16(hi >> 16u)));
}

TESSERA_FN float hc_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o]) : static_cast<const float*>(p)[o];
}
TESSERA_FN float4 hc_ld4(const void* p, u64 o, bool bf16) {
    if (bf16) { uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o); return hc_unpack4(u.x, u.y); }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
}

#if defined(TESSERA_HIP)
#ifndef HCP_NT_MODE
#define HCP_NT_MODE 5
#endif
#ifndef HCP_PIPE
#define HCP_PIPE 1
#endif
#ifndef HCP_FAST_SIG
#define HCP_FAST_SIG 1
#endif
constexpr bool HCP_NT_HYP = (HCP_NT_MODE & 1) != 0;
constexpr bool HCP_NT_HN = (HCP_NT_MODE & 2) != 0;
constexpr bool HCP_NT_LD = (HCP_NT_MODE & 4) != 0;
typedef u32 hc_u32x4 __attribute__((ext_vector_type(4)));
typedef float hc_f32x4 __attribute__((ext_vector_type(4)));
TESSERA_FN uint4 hc_ldcs(const uint4* p) {
    hc_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const hc_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
TESSERA_FN float4 hc_ldcs(const float4* p) {
    hc_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const hc_f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
TESSERA_FN void hc_stcs(uint4* p, uint4 v) {
    hc_u32x4 x = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(x, reinterpret_cast<hc_u32x4*>(p));
}
TESSERA_FN void hc_stcs(float4* p, float4 v) {
    hc_f32x4 x = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(x, reinterpret_cast<hc_f32x4*>(p));
}
#else
constexpr bool HCP_NT_HYP = true;
constexpr bool HCP_NT_HN = false;
constexpr bool HCP_NT_LD = true;
#define HCP_PIPE 0
#define HCP_FAST_SIG 0
#define hc_ldcs(p) __ldcs(p)
#define hc_stcs(p, v) __stcs((p), (v))
#endif

template <bool CS = false>
TESSERA_FN void hc_ld8(const void* p, u64 o, bool bf16, float4& a, float4& b) {
    if (bf16) {
        const uint4* q = reinterpret_cast<const uint4*>(static_cast<const u16*>(p) + o);
        uint4 u;
        if constexpr (CS) u = hc_ldcs(q); else u = *q;
        a = hc_unpack4(u.x, u.y);
        b = hc_unpack4(u.z, u.w);
    } else {
        const float4* f = reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
        if constexpr (CS) { a = hc_ldcs(&f[0]); b = hc_ldcs(&f[1]); } else { a = f[0]; b = f[1]; }
    }
}

TESSERA_FN void hc_st1(void* p, u64 o, bool bf16, float v) {
    if (bf16) static_cast<u16*>(p)[o] = prim::to_bf16(v); else static_cast<float*>(p)[o] = v;
}
TESSERA_FN float hc_st1_round(void* p, u64 o, bool bf16, float v) {
    if (bf16) { u16 bv = prim::to_bf16(v); static_cast<u16*>(p)[o] = bv; return prim::from_bf16(bv); }
    static_cast<float*>(p)[o] = v; return v;
}
template <bool CS = false>
TESSERA_FN void hc_st8(void* p, u64 o, bool bf16, float4 a, float4 b) {
    if (bf16) {
        uint4 u = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        uint4* q = reinterpret_cast<uint4*>(static_cast<u16*>(p) + o);
        if constexpr (CS) hc_stcs(q, u); else *q = u;
    } else {
        float4* f = reinterpret_cast<float4*>(static_cast<float*>(p) + o);
        if constexpr (CS) { hc_stcs(&f[0], a); hc_stcs(&f[1], b); } else { f[0] = a; f[1] = b; }
    }
}

template <bool CS = false>
TESSERA_FN void hc_st8_round(void* p, u64 o, bool bf16, float4& a, float4& b) {
    if (bf16) {
        uint4 u = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        uint4* q = reinterpret_cast<uint4*>(static_cast<u16*>(p) + o);
        if constexpr (CS) hc_stcs(q, u);
        else *q = u;
        a = hc_unpack4(u.x, u.y);
        b = hc_unpack4(u.z, u.w);
    } else {
        float4* f = reinterpret_cast<float4*>(static_cast<float*>(p) + o);
        if constexpr (CS) {
            hc_stcs(&f[0], a);
            hc_stcs(&f[1], b);
        } else {
            f[0] = a;
            f[1] = b;
        }
    }
}

TESSERA_FN float hc_sigmoid(float x) {
#if defined(TESSERA_HIP)
    if constexpr (HCP_FAST_SIG != 0) {
        float e;
        asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(-x * 1.4426950408889634f));
        return 1.0f / (1.0f + e);
    }
#endif
    return 1.0f / (1.0f + expf(-x));
}
TESSERA_FN float4 hc_axpy4(float4 a, float4 y, float iv) {
    return make_float4(a.x + y.x * iv, a.y + y.y * iv, a.z + y.z * iv, a.w + y.w * iv);
}
TESSERA_FN float4 hc_gain4(float4 o, float4 g, float inv) {
    return make_float4(fmaf(o.x * inv, g.x, o.x * inv), fmaf(o.y * inv, g.y, o.y * inv),
        fmaf(o.z * inv, g.z, o.z * inv), fmaf(o.w * inv, g.w, o.w * inv));
}
TESSERA_FN float hc_dot8_bf16(float4 n0, float4 n1, uint4 wv) {
    float4 wa = hc_unpack4(wv.x, wv.y), wb = hc_unpack4(wv.z, wv.w);
    float s = fmaf(wa.x, n0.x, fmaf(wa.y, n0.y, fmaf(wa.z, n0.z, wa.w * n0.w)));
    return fmaf(wb.x, n1.x, fmaf(wb.y, n1.y, fmaf(wb.z, n1.z, fmaf(wb.w, n1.w, s))));
}

TESSERA_FN float hc_block_sum(float v, float* ws, u32 warp, u32 lane) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
#else
    v = prim::wave_sum_f32(v);
#endif
    if (lane == 0u) ws[warp] = v;
    prim::block_sync();
    float tot = (lane < HCP_NORM_WARPS) ? ws[lane] : 0.0f;
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
#else
    tot = prim::wave_sum_f32(tot);
#endif
    return tot;
}

TESSERA_FN float hc_block_max(float v, float* ws, u32 warp, u32 lane) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
#else
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v = fmaxf(v, __shfl_xor(v, int(off)));
#endif
    if (lane == 0u) ws[warp] = v;
    prim::block_sync();
    float mx = (lane < HCP_NORM_WARPS) ? ws[lane] : 0.0f;
    prim::block_sync();
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
#else
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) mx = fmaxf(mx, __shfl_xor(mx, int(off)));
#endif
    return mx;
}

TESSERA_FN float hc_rms_inv_fast(
    float s, const float4 (&o0)[HCP_SLOTS], const float4 (&o1)[HCP_SLOTS], u32 tid, u32 hidden,
    float eps, float* ws, u32 warp, u32 lane) {
    float tot = hc_block_sum(s, ws, warp, lane);
    if (isfinite(tot)) return rsqrtf(tot / float(hidden) + eps);
    prim::block_sync();
    float am = 0.0f;
#pragma unroll
    for (u32 sl = 0u; sl < HCP_SLOTS; ++sl) {
        if (((tid + sl * HCP_NORM_THREADS) << 3u) < hidden) {
            am = fmaxf(am, fmaxf(
                fmaxf(fmaxf(fabsf(o0[sl].x), fabsf(o0[sl].y)), fmaxf(fabsf(o0[sl].z), fabsf(o0[sl].w))),
                fmaxf(fmaxf(fabsf(o1[sl].x), fabsf(o1[sl].y)), fmaxf(fabsf(o1[sl].z), fabsf(o1[sl].w)))));
        }
    }
    float amax = hc_block_max(am, ws, warp, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrtf(tot / float(hidden) + eps);
    float ia = 1.0f / amax, sc = 0.0f;
#pragma unroll
    for (u32 sl = 0u; sl < HCP_SLOTS; ++sl) {
        if (((tid + sl * HCP_NORM_THREADS) << 3u) < hidden) {
            float a0 = o0[sl].x * ia, a1 = o0[sl].y * ia, a2 = o0[sl].z * ia, a3 = o0[sl].w * ia;
            float b0 = o1[sl].x * ia, b1 = o1[sl].y * ia, b2 = o1[sl].z * ia, b3 = o1[sl].w * ia;
            sc += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
        }
    }
    return rsqrtf(hc_block_sum(sc, ws, warp, lane) / float(hidden) + eps * ia * ia) * ia;
}

TESSERA_FN float hc_rms_inv_slow(
    float s, const void* buf, u64 off_h, bool bf16, u32 tid, u32 hidden, float eps, float* ws,
    u32 warp, u32 lane) {
    float tot = hc_block_sum(s, ws, warp, lane);
    if (isfinite(tot)) return rsqrtf(tot / float(hidden) + eps);
    prim::block_sync();
    float am = 0.0f;
    for (u64 c = tid; c < hidden; c += HCP_NORM_THREADS) {
        am = fmaxf(am, fabsf(hc_ld1(buf, off_h + c, bf16)));
    }
    float amax = hc_block_max(am, ws, warp, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrtf(tot / float(hidden) + eps);
    float ia = 1.0f / amax, sc = 0.0f;
    for (u64 c = tid; c < hidden; c += HCP_NORM_THREADS) {
        float a = hc_ld1(buf, off_h + c, bf16) * ia;
        sc += a * a;
    }
    return rsqrtf(hc_block_sum(sc, ws, warp, lane) / float(hidden) + eps * ia * ia) * ia;
}

template <bool GATED>
TESSERA_FN void hc_post_body(
    const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,
    const void* __restrict__ y2, const void* __restrict__ gate, void* __restrict__ out, u32 rows,
    u32 hc, u32 hidden, bool h_bf16, bool y_bf16, bool i_bf16, bool o_bf16, bool y2_bf16,
    bool g2_bf16) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    if ((hidden & 7u) == 0u) {
        u32 h8 = hidden >> 3u;
        if (idx >= u64(rows) * h8) return;
        u64 r = idx / h8, c8 = idx - r * h8;
        float4 y0, y1;
        hc_ld8(y, idx << 3u, y_bf16, y0, y1);
        if constexpr (GATED) {
            float sg = hc_sigmoid(hc_ld1(gate, r, g2_bf16));
            float4 s0, s1;
            hc_ld8(y2, idx << 3u, y2_bf16, s0, s1);
            y0 = hc_axpy4(y0, s0, sg);
            y1 = hc_axpy4(y1, s1, sg);
        }
        if (hc == 4u) {
            float4 iv4 = hc_ld4(inj, r * 4u, i_bf16);
            float ivs[4] = {iv4.x, iv4.y, iv4.z, iv4.w};
            u64 base = (r * 4u) * hidden + (c8 << 3u);
            float4 h0[4], h1[4];
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) hc_ld8(hyper, base + u64(h) * hidden, h_bf16, h0[h], h1[h]);
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                hc_st8(out, base + u64(h) * hidden, o_bf16, hc_axpy4(h0[h], y0, ivs[h]),
                       hc_axpy4(h1[h], y1, ivs[h]));
            }
            return;
        }
        for (u32 h = 0u; h < hc; h++) {
            u64 off = (r * hc + h) * hidden + (c8 << 3u);
            float4 h0, h1;
            hc_ld8(hyper, off, h_bf16, h0, h1);
            float iv = hc_ld1(inj, r * hc + h, i_bf16);
            hc_st8(out, off, o_bf16, hc_axpy4(h0, y0, iv), hc_axpy4(h1, y1, iv));
        }
    } else if (idx < u64(rows) * hidden) {
        u64 r = idx / hidden, c = idx - r * hidden;
        float yv = hc_ld1(y, idx, y_bf16);
        if constexpr (GATED) yv += hc_ld1(y2, idx, y2_bf16) * hc_sigmoid(hc_ld1(gate, r, g2_bf16));
        for (u32 h = 0u; h < hc; h++) {
            u64 off = (r * hc + h) * hidden + c;
            hc_st1(out, off, o_bf16, hc_ld1(hyper, off, h_bf16) + yv * hc_ld1(inj, r * hc + h, i_bf16));
        }
    }
}

TESSERA_FN void hc_inj_accum8(float4& acc, float4 n0, float4 n1, const u16* __restrict__ w, u32 j0, u32 cnt, u32 k, u32 col) {
    u64 b = u64(j0) * k + col;
    if (cnt > 0u) acc.x += hc_dot8_bf16(n0, n1, __ldg(reinterpret_cast<const uint4*>(w + b)));
    if (cnt > 1u) acc.y += hc_dot8_bf16(n0, n1, __ldg(reinterpret_cast<const uint4*>(w + b + k)));
    if (cnt > 2u) acc.z += hc_dot8_bf16(n0, n1, __ldg(reinterpret_cast<const uint4*>(w + b + u64(k) * 2u)));
    if (cnt > 3u) acc.w += hc_dot8_bf16(n0, n1, __ldg(reinterpret_cast<const uint4*>(w + b + u64(k) * 3u)));
}
TESSERA_FN void hc_inj_accum1(float4& acc, float nv, const u16* __restrict__ w, u32 j0, u32 cnt, u32 k, u32 col) {
    u64 b = u64(j0) * k + col;
    if (cnt > 0u) acc.x = fmaf(prim::from_bf16(__ldg(w + b)), nv, acc.x);
    if (cnt > 1u) acc.y = fmaf(prim::from_bf16(__ldg(w + b + k)), nv, acc.y);
    if (cnt > 2u) acc.z = fmaf(prim::from_bf16(__ldg(w + b + u64(k) * 2u)), nv, acc.z);
    if (cnt > 3u) acc.w = fmaf(prim::from_bf16(__ldg(w + b + u64(k) * 3u)), nv, acc.w);
}
TESSERA_FN float hc_wr_sum(float v) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#else
    return prim::wave_sum_f32(v);
#endif
}
TESSERA_FN void hc_inj_reduce_store(float4 acc, float* ws, void* __restrict__ io, u64 dst, u32 cnt, float s1, float s2, u32 ifl, u32 tid, u32 warp, u32 lane) {
    prim::block_sync();
    if (cnt > 0u) { float v = hc_wr_sum(acc.x); if (lane == 0u) ws[warp * 4u + 0u] = v; }
    if (cnt > 1u) { float v = hc_wr_sum(acc.y); if (lane == 0u) ws[warp * 4u + 1u] = v; }
    if (cnt > 2u) { float v = hc_wr_sum(acc.z); if (lane == 0u) ws[warp * 4u + 2u] = v; }
    if (cnt > 3u) { float v = hc_wr_sum(acc.w); if (lane == 0u) ws[warp * 4u + 3u] = v; }
    prim::block_sync();
    if (tid < cnt) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < HCP_NORM_WARPS; ++wi) s += ws[wi * 4u + tid];
        if ((ifl & 2u) != 0u) s = prim::round_bf16(s);
        float t = s1 * s;
        if ((ifl & 4u) != 0u) t = prim::round_bf16(t);
        float v = hc_sigmoid(t);
        if ((ifl & 8u) != 0u) v = prim::round_bf16(v);
        hc_st1(io, dst + tid, (ifl & 1u) != 0u, s2 * v);
    }
}

// Fused HyperConn residual injection, RMSNorm, and optional inject projection.
template <bool GATED, bool INJECT>
TESSERA_FN void hc_norm_body(
    const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj_in,
    const void* __restrict__ gain, const u16* __restrict__ w_inj, const void* __restrict__ y2,
    const void* __restrict__ gate, void* __restrict__ inj_out, void* __restrict__ hn,
    void* __restrict__ hyper_next, u32 rows, u32 hc, u32 hidden, u32 n_inj, float eps, float s1,
    float s2, u32 flags, u32 inj_flags) {
    u32 r, h_lo;
    if constexpr (!INJECT) { u32 rh = blockIdx.x; r = rh / hc; h_lo = rh - r * hc; }
    else { r = blockIdx.x; h_lo = 0u; }
    if (r >= rows) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    constexpr u32 WS_COLS = INJECT ? 4u : 1u;
    __shared__ float ws[HCP_NORM_WARPS * WS_COLS];
    float sg = 0.0f;
    if constexpr (GATED) sg = hc_sigmoid(hc_ld1(gate, r, (flags & 128u) != 0u));
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if ((hidden & 7u) == 0u && hidden <= (HCP_NORM_THREADS * HCP_SLOTS << 3u)) {
        float4 y0[HCP_SLOTS], y1[HCP_SLOTS];
#pragma unroll
        for (u32 sl = 0u; sl < HCP_SLOTS; ++sl) {
            u32 c = (tid + sl * HCP_NORM_THREADS) << 3u;
            y0[sl] = y1[sl] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (c < hidden) {
                u64 off_y = u64(r) * hidden + c;
                hc_ld8<HCP_NT_LD>(y, off_y, (flags & 2u) != 0u, y0[sl], y1[sl]);
                if constexpr (GATED) {
                    float4 s0, s1;
                    hc_ld8<HCP_NT_LD>(y2, off_y, (flags & 64u) != 0u, s0, s1);
                    y0[sl] = hc_axpy4(y0[sl], s0, sg);
                    y1[sl] = hc_axpy4(y1[sl], s1, sg);
                }
            }
        }
        if constexpr (INJECT && HCP_SLOTS == 1u && HCP_PIPE != 0) {
            u32 c = tid << 3u;
            bool ok = (c < hidden);
            u64 r_base = u64(r) * hc * hidden;
            float4 hp0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hp1 = hp0;
            if (ok && hc > 0u) hc_ld8<HCP_NT_LD>(hyper, r_base + c, (flags & 1u) != 0u, hp0, hp1);
            for (u32 hi = 0u; hi < hc; ++hi) {
                float iv = hc_ld1(inj_in, u64(r) * hc + hi, (flags & 4u) != 0u);
                u64 off_h = r_base + u64(hi) * hidden;
                u64 col = u64(hi) * hidden + c;
                float4 o0[1] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f)}, o1[1] = {o0[0]};
                float4 ga = o0[0], gb = o0[0];
                float s = 0.0f;
                if (ok) {
                    o0[0] = hc_axpy4(hp0, y0[0], iv);
                    o1[0] = hc_axpy4(hp1, y1[0], iv);
                    hc_st8_round<HCP_NT_HYP>(hyper_next, off_h + c, (flags & 32u) != 0u, o0[0], o1[0]);
                    s = o0[0].x * o0[0].x + o0[0].y * o0[0].y + o0[0].z * o0[0].z + o0[0].w * o0[0].w
                      + o1[0].x * o1[0].x + o1[0].y * o1[0].y + o1[0].z * o1[0].z + o1[0].w * o1[0].w;
                    hc_ld8(gain, col, (flags & 8u) != 0u, ga, gb);
                }
                float inv = hc_rms_inv_fast(s, o0, o1, tid, hidden, eps, ws + (hi & 1u) * HCP_NORM_WARPS, warp, lane);
                if (ok) {
                    if (hi + 1u < hc) hc_ld8<HCP_NT_LD>(hyper, off_h + hidden + c, (flags & 1u) != 0u, hp0, hp1);
                    o0[0] = hc_gain4(o0[0], ga, inv);
                    o1[0] = hc_gain4(o1[0], gb, inv);
                    hc_st8_round<HCP_NT_HN>(hn, off_h + c, (flags & 16u) != 0u, o0[0], o1[0]);
                    hc_inj_accum8(acc, o0[0], o1[0], w_inj, 0u, n_inj, hc * hidden, u32(col));
                }
            }
        } else {
            for (u32 hi = 0u; hi < (INJECT ? hc : 1u); ++hi) {
                u32 h = h_lo + hi;
                float iv = hc_ld1(inj_in, u64(r) * hc + h, (flags & 4u) != 0u);
                u64 off_h = (u64(r) * hc + h) * hidden;
                float4 o0[HCP_SLOTS], o1[HCP_SLOTS];
                float s = 0.0f;
#pragma unroll
                for (u32 sl = 0u; sl < HCP_SLOTS; ++sl) {
                    u32 c = (tid + sl * HCP_NORM_THREADS) << 3u;
                    o0[sl] = o1[sl] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (c < hidden) {
                        float4 hp0, hp1;
                        hc_ld8<HCP_NT_LD>(hyper, off_h + c, (flags & 1u) != 0u, hp0, hp1);
                        o0[sl] = hc_axpy4(hp0, y0[sl], iv);
                        o1[sl] = hc_axpy4(hp1, y1[sl], iv);
                        hc_st8_round<HCP_NT_HYP>(hyper_next, off_h + c, (flags & 32u) != 0u, o0[sl], o1[sl]);
                        s += o0[sl].x * o0[sl].x + o0[sl].y * o0[sl].y + o0[sl].z * o0[sl].z + o0[sl].w * o0[sl].w
                           + o1[sl].x * o1[sl].x + o1[sl].y * o1[sl].y + o1[sl].z * o1[sl].z + o1[sl].w * o1[sl].w;
                    }
                }
                float* rws = INJECT ? (ws + (hi & 1u) * HCP_NORM_WARPS) : ws;
                float inv = hc_rms_inv_fast(s, o0, o1, tid, hidden, eps, rws, warp, lane);
#pragma unroll
                for (u32 sl = 0u; sl < HCP_SLOTS; ++sl) {
                    u32 c = (tid + sl * HCP_NORM_THREADS) << 3u;
                    if (c < hidden) {
                        u64 col = u64(h) * hidden + c;
                        float4 ga, gb;
                        hc_ld8(gain, col, (flags & 8u) != 0u, ga, gb);
                        o0[sl] = hc_gain4(o0[sl], ga, inv);
                        o1[sl] = hc_gain4(o1[sl], gb, inv);
                        if constexpr (!INJECT) {
#if defined(HCP_FOLD)
                            hc_st8_round<HCP_NT_HN>(hn, off_h + c, (flags & 16u) != 0u, o0[sl], o1[sl]);
#else
                            hc_st8<HCP_NT_HN>(hn, off_h + c, (flags & 16u) != 0u, o0[sl], o1[sl]);
#endif
                        } else {
                            hc_st8_round<HCP_NT_HN>(hn, off_h + c, (flags & 16u) != 0u, o0[sl], o1[sl]);
                            hc_inj_accum8(acc, o0[sl], o1[sl], w_inj, 0u, n_inj, hc * hidden, u32(col));
                        }
                    }
#if defined(HCP_FOLD)
                    // Matmul prep from `hn` values.
                    matmul::mx8_store8(inj_out, rows, hc * hidden, r, h * hidden + c, c < hidden, o0[sl], o1[sl]);
#endif
                }
            }
        }
    } else {
        u64 off_y = u64(r) * hidden;
        for (u32 hi = 0u; hi < (INJECT ? hc : 1u); ++hi) {
            u32 h = h_lo + hi;
            float iv = hc_ld1(inj_in, u64(r) * hc + h, (flags & 4u) != 0u);
            u64 off_h = (u64(r) * hc + h) * hidden;
            u64 off_g = u64(h) * hidden;
            float s = 0.0f;
            for (u64 c = tid; c < hidden; c += HCP_NORM_THREADS) {
                float yv = hc_ld1(y, off_y + c, (flags & 2u) != 0u);
                if constexpr (GATED) yv += hc_ld1(y2, off_y + c, (flags & 64u) != 0u) * sg;
                float v = hc_st1_round(
                    hyper_next, off_h + c, (flags & 32u) != 0u,
                    hc_ld1(hyper, off_h + c, (flags & 1u) != 0u) + yv * iv);
                s += v * v;
            }
            float* rws = INJECT ? (ws + (hi & 1u) * HCP_NORM_WARPS) : ws;
            float inv = hc_rms_inv_slow(
                s, hyper_next, off_h, (flags & 32u) != 0u, tid, hidden, eps, rws, warp, lane);
            for (u64 c = tid; c < hidden; c += HCP_NORM_THREADS) {
                float rv = hc_ld1(hyper_next, off_h + c, (flags & 32u) != 0u) * inv;
                float gv = hc_ld1(gain, off_g + c, (flags & 8u) != 0u);
                if constexpr (!INJECT) {
                    hc_st1(hn, off_h + c, (flags & 16u) != 0u, fmaf(rv, gv, rv));
                } else {
                    float nv = hc_st1_round(hn, off_h + c, (flags & 16u) != 0u, fmaf(rv, gv, rv));
                    hc_inj_accum1(acc, nv, w_inj, 0u, n_inj, hc * hidden, u32(off_g + c));
                }
            }
        }
    }

    if constexpr (INJECT) {
        u32 k_dim = hc * hidden;
        u64 dst_row = u64(r) * n_inj;
        hc_inj_reduce_store(
            acc, ws, inj_out, dst_row, n_inj < 4u ? n_inj : 4u, s1, s2, inj_flags, tid, warp, lane);
        for (u32 j0 = 4u; j0 < n_inj; j0 += 4u) {
            u32 cnt = (n_inj - j0 < 4u) ? (n_inj - j0) : 4u;
            acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u64 row_hn = u64(r) * k_dim;
            if ((k_dim & 7u) == 0u) {
                for (u64 k = u64(tid) << 3u; k < k_dim; k += u64(HCP_NORM_THREADS) << 3u) {
                    float4 n0, n1;
                    hc_ld8(hn, row_hn + k, (flags & 16u) != 0u, n0, n1);
                    hc_inj_accum8(acc, n0, n1, w_inj, j0, cnt, k_dim, u32(k));
                }
            } else {
                for (u64 k = tid; k < k_dim; k += HCP_NORM_THREADS) {
                    float nv = hc_ld1(hn, row_hn + k, (flags & 16u) != 0u);
                    hc_inj_accum1(acc, nv, w_inj, j0, cnt, k_dim, u32(k));
                }
            }
            hc_inj_reduce_store(
                acc, ws, inj_out, dst_row + j0, cnt, s1, s2, inj_flags, tid, warp, lane);
        }
    }
}

}  // namespace

#ifdef HCP_HC
#define HC_CNT u32(HCP_HC)
#else
#define HC_CNT hc
#endif
#ifdef HCP_N_INJ
#define HC_NI u32(HCP_N_INJ)
#else
#define HC_NI ni
#endif
#define HC_BIT(B) ((flags & (1u << (B))) != 0u)
#define HC_P(N, H, Y, I, O) \
    extern "C" __global__ HCP_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, void* __restrict__ o, u32 r, u32 hc, u32 hd, u32 flags) { TESSERA_PDL(); (void)flags; hc_post_body<false>(h, y, i, nullptr, nullptr, o, r, hc, hd, H, Y, I, O, false, false); }
#define HC_PG(N, H, Y, I, O, Y2, G2) \
    extern "C" __global__ HCP_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, const void* __restrict__ y2, const void* __restrict__ g, void* __restrict__ o, u32 r, u32 hc, u32 hd, u32 flags) { TESSERA_PDL(); (void)flags; hc_post_body<true>(h, y, i, y2, g, o, r, hc, hd, H, Y, I, O, Y2, G2); }
#define HC_PN(N, FL) \
    extern "C" __global__ HCP_NORM_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, const void* __restrict__ g, void* __restrict__ hn, void* __restrict__ o, void* __restrict__ xq, u32 r, u32 hc, u32 hd, float eps, u32 flags) { TESSERA_PDL(); (void)hc; (void)flags; hc_norm_body<false, false>(h, y, i, g, nullptr, nullptr, nullptr, xq, hn, o, r, HC_CNT, hd, 0u, eps, 1.0f, 1.0f, FL, 0u); }
#define HC_PNG(N, FL) \
    extern "C" __global__ HCP_NORM_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, const void* __restrict__ g, const void* __restrict__ y2, const void* __restrict__ gt, void* __restrict__ hn, void* __restrict__ o, void* __restrict__ xq, u32 r, u32 hc, u32 hd, float eps, u32 flags) { TESSERA_PDL(); (void)hc; (void)flags; hc_norm_body<true, false>(h, y, i, g, nullptr, y2, gt, xq, hn, o, r, HC_CNT, hd, 0u, eps, 1.0f, 1.0f, FL, 0u); }
#define HC_PNI(N, FL) \
    extern "C" __global__ HCP_NORM_INJ_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, const void* __restrict__ g, const u16* __restrict__ w, void* __restrict__ io, void* __restrict__ hn, void* __restrict__ o, u32 r, u32 hc, u32 hd, u32 ni, float eps, float s1, float s2, u32 flags, u32 ifl) { TESSERA_PDL(); (void)hc; (void)ni; (void)flags; hc_norm_body<false, true>(h, y, i, g, w, nullptr, nullptr, io, hn, o, r, HC_CNT, hd, HC_NI, eps, s1, s2, FL, ifl); }
#define HC_PNIG(N, FL) \
    extern "C" __global__ HCP_NORM_INJ_BOUNDS void N(const void* __restrict__ h, const void* __restrict__ y, const void* __restrict__ i, const void* __restrict__ g, const u16* __restrict__ w, const void* __restrict__ y2, const void* __restrict__ gt, void* __restrict__ io, void* __restrict__ hn, void* __restrict__ o, u32 r, u32 hc, u32 hd, u32 ni, float eps, float s1, float s2, u32 flags, u32 ifl) { TESSERA_PDL(); (void)hc; (void)ni; (void)flags; hc_norm_body<true, true>(h, y, i, g, w, y2, gt, io, hn, o, r, HC_CNT, hd, HC_NI, eps, s1, s2, FL, ifl); }

HC_P(cuda_hc_post_f32, false, false, false, false)
HC_P(cuda_hc_post_bf16, true, true, true, true)
HC_P(cuda_hc_post_mixed, HC_BIT(0), HC_BIT(1), HC_BIT(2), HC_BIT(3))
HC_PG(cuda_hc_post_gated_bf16, true, true, true, true, true, true)
HC_PG(cuda_hc_post_gated_mixed, HC_BIT(0), HC_BIT(1), HC_BIT(2), HC_BIT(3), HC_BIT(4), HC_BIT(5))
HC_PN(cuda_hc_post_norm_bf16, 0x3Fu)
HC_PN(cuda_hc_post_norm_f32, 0u)
#ifdef HCP_FLAGS
#define HC_MFL HCP_FLAGS
#else
#define HC_MFL flags
#endif
HC_PN(cuda_hc_post_norm_mixed, HC_MFL)
HC_PNG(cuda_hc_post_norm_gated_bf16, 0xFFu)
HC_PNG(cuda_hc_post_norm_gated_mixed, HC_MFL)
HC_PNI(cuda_hc_post_norm_inject_bf16, 0x3Fu)
HC_PNI(cuda_hc_post_norm_inject_f32, 0u)
HC_PNI(cuda_hc_post_norm_inject_mixed, HC_MFL)
HC_PNIG(cuda_hc_post_norm_inject_gated_bf16, 0xFFu)
HC_PNIG(cuda_hc_post_norm_inject_gated_mixed, HC_MFL)
#undef HC_MFL

#undef HC_CNT
#undef HC_NI
#undef HC_BIT
#undef HC_P
#undef HC_PG
#undef HC_PN
#undef HC_PNG
#undef HC_PNI
#undef HC_PNIG
#undef HCP_BOUNDS
#undef HCP_NORM_BOUNDS
#undef HCP_NORM_INJ_BOUNDS

#endif  // defined(TESSERA_CUDA)
