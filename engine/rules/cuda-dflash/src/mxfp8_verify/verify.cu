// Blackwell M=5..16 fused MXFP8 verify matmul kernel (BN=16, K_STEP=512).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#define MV_THREADS 128
#ifndef MV_M8_BLK
#define MV_M8_BLK 5
#endif
#ifndef MV_M16_BLK
#define MV_M16_BLK 4
#endif
#ifndef MV_SK_M8_BLK
#define MV_SK_M8_BLK 5
#endif
#ifndef MV_SK_M16_BLK
#define MV_SK_M16_BLK 4
#endif
#ifndef MV_EVICT
#define MV_EVICT 1
#endif
#ifndef MV_EARLY
#define MV_EARLY 0
#endif
#ifndef MV_K512
#define MV_K512 0
#endif
#ifndef MV_K256
#define MV_K256 0
#endif
#ifndef MV_ONE_CHUNK
#define MV_ONE_CHUNK 0
#endif
#ifndef MV_ONE_HALF
#define MV_ONE_HALF 0
#endif
#ifndef MV_PRE_X
#define MV_PRE_X 0
#endif
#ifndef MV_SHORT_K
#define MV_SHORT_K 0
#endif
#ifndef MV_PLANAR
#define MV_PLANAR 0
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define MV_BLACKWELL 1
#else
#define MV_BLACKWELL 0
#endif
#if MV_BLACKWELL
constexpr u32 MV_BN = 16u;
TESSERA_FN u64 mv_evict_pol() {
#if MV_EVICT == 1 || MV_EVICT == 3
    u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 mv_ld_nc4(const void* p) {
    u32 d[4]; mma::ld_nc_v4(static_cast<const u8*>(p), d); return make_uint4(d[0], d[1], d[2], d[3]);
}
#if MV_EVICT == 3
#define MV_EV_OP "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint."
#elif MV_EVICT == 1
#define MV_EV_OP "ld.global.L1::no_allocate.L2::cache_hint."
#endif
TESSERA_FN uint4 mv_ld_evict4(const void* p, u64 pol) {
#if defined(MV_EV_OP)
    uint4 v;
    asm(MV_EV_OP "v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#elif MV_EVICT == 2
    (void)pol; uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    (void)pol; return mv_ld_nc4(p);
#endif
}
#if !MV_K512 && !MV_PLANAR && !MV_K256
TESSERA_FN uint4 mv_safe_tail4(const u8* w, u64 ptr_off, u64 w_total) {
    if (ptr_off + 16ull <= w_total) return mv_ld_nc4(w + ptr_off);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (ptr_off < w_total) {
        u8* dst = reinterpret_cast<u8*>(&v); u32 rem = u32(w_total - ptr_off);
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) if (j < rem) dst[j] = w[ptr_off + j];
    }
    return v;
}
TESSERA_FN uint4 mv_safe_evict4(const u8* w, u64 ptr_off, u64 w_total, u64 pol) {
    return (ptr_off + 16ull <= w_total) ? mv_ld_evict4(w + ptr_off, pol) : mv_safe_tail4(w, ptr_off, w_total);
}
#endif
TESSERA_FN u32 mv_mx_scale(u32 uam, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(__uint_as_float(uam), 0.002232142857f));
    u32 sc = (u >> 23u) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
    bool is_sub = (u <= 0x00400000u);
    bool is_big = (sc >= 254u);
    sc = is_sub ? 0u : (is_big ? 254u : sc);
    u32 inv_bits = is_sub ? (254u << 23u) : (is_big ? 0x00400000u : ((254u - sc) << 23u));
    bool is_z = (uam == 0u);
    bool is_nan = (uam > 0x7F800000u);
    sc = is_nan ? 0xFFu : (is_z ? 127u : sc);
    inv = __uint_as_float((is_nan || is_z) ? 0x3F800000u : inv_bits);
    return sc;
}
#if defined(X_BF16)
TESSERA_FN u32 mv_bmax_nan(u32 a, u32 b) { u32 r; asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
TESSERA_FN u32 mv_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(a << 16u), inv), __fmul_rn(__uint_as_float(a & 0xFFFF0000u), inv));
    u16 q1 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(b << 16u), inv), __fmul_rn(__uint_as_float(b & 0xFFFF0000u), inv));
    return u32(q0) | (u32(q1) << 16u);
}
#else
TESSERA_FN u32 mv_f4_umax(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}
TESSERA_FN u32 mv_f4_e4m3(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv))) |
           (u32(mma::f2_e4m3x2(__fmul_rn(v.z, inv), __fmul_rn(v.w, inv))) << 16u);
}
#endif
template <u32 M_PAD, bool ONE_CH>
union alignas(16) MvSmem {
#if MV_ONE_HALF
    u32 sw[16][68];
#elif MV_PLANAR
    u32 sw[ONE_CH ? 1 : 2][16][132];
#elif MV_K512
    u32 sw[ONE_CH ? 1 : 2][16][140];
#elif MV_K256
    u32 sw[2][16][136];
#elif MV_SHORT_K
    struct {
        u32 sw[16][156];
        u8 w_ph[16];
    } s;
#else
    struct {
        u32 sw[2][16][140];
        u8 w_ph[2][16];
    } k;
#endif
    float red[4][M_PAD][17];
};
#if MV_PLANAR
TESSERA_FN const u8* mv_planar_scales(const u8* w) {
    return w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w));
}
TESSERA_FN uint4 mv_ld_wps(const u8* p, bool full, u64 pol) {
#if MV_K512
    (void)full; return mv_ld_evict4(p, pol);
#else
    (void)pol;
    auto ld2 = [&](const u8* q) -> uint2 {
#if defined(MV_EV_OP)
        uint2 v; asm(MV_EV_OP "v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(q), "l"(pol)); return v;
#elif MV_EVICT == 2
        uint2 v; asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(q)); return v;
#else
        return __ldg(reinterpret_cast<const uint2*>(q));
#endif
    };
    uint2 lo = ld2(p), hi = full ? ld2(p + 8u) : make_uint2(0u, 0u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
#endif
}
TESSERA_FN void mv_load_wp(const u8* __restrict__ wc, const u8* __restrict__ ws, u32 n0, u32 r_base,
                           u32 n, u32 k, u32 nblk, u32 ch, u32 nchunks, u32 lane, u64 pol, uint4 cur[5]) {
    (void)nchunks;
    u64 l16 = u64(lane) << 4u, coff = u64(ch) << 9u, soff = u64(ch) << 4u;
    bool full = (MV_K512 != 0) || (ch + 1u < nchunks);
    bool ok_c = full || (lane < 16u);
    if (n0 + 16u <= n && full) {
        const u8* cb = wc + u64(n0 + r_base) * u64(k) + coff;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) cur[r] = mv_ld_evict4(cb + u64(r) * u64(k) + l16, pol);
        if (lane < 4u) cur[4] = mv_ld_wps(ws + u64(n0 + r_base + lane) * u64(nblk) + soff, true, pol);
    } else {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            cur[r] = (gr < n && ok_c) ? mv_ld_evict4(wc + u64(gr) * u64(k) + coff + l16, pol)
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            cur[4] = (gr < n) ? mv_ld_wps(ws + u64(gr) * u64(nblk) + soff, full, pol)
                              : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}
#else
TESSERA_FN void mv_load_w(const u8* __restrict__ w, u32 n0, u32 r_base, u32 n, u32 nblk, u64 row_bytes,
                          u64 w_total, u32 ch, u32 nchunks, u32 lane, u64 pol, uint4 cur[5], u8& ph_out) {
#if MV_K512 || MV_K256
    (void)nblk; (void)w_total; (void)ph_out;
    u64 off = u64(ch) * 528ull, l16 = u64(lane) << 4u;
#if MV_K512
    (void)nchunks;
    if (n0 + 16u <= n) {
        const u8* wb = w + u64(n0 + r_base) * row_bytes + off;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) cur[r] = mv_ld_evict4(wb + u64(r) * row_bytes + l16, pol);
        if (lane < 4u) cur[4] = mv_ld_evict4(wb + u64(lane) * row_bytes + 512ull, pol);
    } else {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            cur[r] = (gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            cur[4] = (gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + 512ull, pol) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
#else
    bool full = (ch + 1u < nchunks);
    if (full && n0 + 16u <= n) {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u64 base = u64(n0 + r_base + r) * row_bytes + off;
            cur[r] = mv_ld_evict4(w + (base & ~15ull) + l16, pol);
        }
        if (lane < 8u) {
            u32 r = lane & 3u, tc = 32u + (lane >> 2u);
            u64 base = u64(n0 + r_base + r) * row_bytes + off;
            cur[4] = (tc == 32u || (r & 1u) != 0u)
                ? mv_ld_evict4(w + (base & ~15ull) + (u64(tc) << 4u), pol)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < n && (full || lane < 16u)) {
                u64 base = u64(gr) * row_bytes + off;
                v = mv_ld_evict4(w + (base & ~15ull) + l16, pol);
            }
            cur[r] = v;
        }
        uint4 tv = make_uint4(0u, 0u, 0u, 0u);
        if (lane < 8u) {
            u32 r = lane & 3u, gr = n0 + r_base + r, tc = 32u + (lane >> 2u);
            if (gr < n) {
                u64 base = u64(gr) * row_bytes + off;
                if (full) {
                    if (tc == 32u || (r & 1u) != 0u) tv = mv_ld_evict4(w + (base & ~15ull) + (u64(tc) << 4u), pol);
                } else if (tc == 32u) {
                    if ((r & 1u) != 0u) {
                        tv = mv_ld_evict4(w + (base & ~15ull) + 256ull, pol);
                    } else {
                        uint2 lo = __ldg(reinterpret_cast<const uint2*>(w + base + 256ull));
                        tv = make_uint4(lo.x, lo.y, 0u, 0u);
                    }
                }
            }
        }
        cur[4] = tv;
    }
#endif
#else
#if MV_SHORT_K
    (void)nblk; (void)ch; (void)nchunks;
    u32 bytes = u32(row_bytes);
    u64 l16 = u64(lane) << 4u;
#define MV_TAIL_LANES 28u
#define MV_ROW_BASE(GR) (u64(GR) * u64(bytes))
#define MV_FAST (n - n0 > 15u && u64(n - n0 - 15u) * u64(bytes) >= 624ull)
#else
    u32 b0 = ch << 4u, nb = min(16u, nblk - b0), bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull, l16 = u64(lane) << 4u;
#define MV_TAIL_LANES 8u
#define MV_ROW_BASE(GR) (u64(GR) * row_bytes + b_off)
#define MV_FAST (ch + 1u < nchunks && n0 + 16u <= n)
#endif
    if (MV_FAST) {
        if (lane < 4u) ph_out = u8(MV_ROW_BASE(n0 + r_base + lane) & 15ull);
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u64 base = MV_ROW_BASE(n0 + r_base + r);
            cur[r] = mv_ld_evict4(w + (base & ~15ull) + l16, pol);
        }
        if (lane < MV_TAIL_LANES) {
            u64 base = MV_ROW_BASE(n0 + r_base + (lane & 3u));
            cur[4] = mv_ld_evict4(w + (base & ~15ull) + (u64(32u + (lane >> 2u)) << 4u), pol);
        }
    } else {
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            ph_out = (gr < n) ? u8(MV_ROW_BASE(gr) & 15ull) : 0u;
        }
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r; uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < n) {
                u64 base = MV_ROW_BASE(gr);
                if (lane < ((u32(base & 15ull) + bytes + 15u) >> 4u))
                    v = mv_safe_evict4(w, (base & ~15ull) + l16, w_total, pol);
            }
            cur[r] = v;
        }
        uint4 tv = make_uint4(0u, 0u, 0u, 0u);
        if (lane < MV_TAIL_LANES) {
            u32 gr = n0 + r_base + (lane & 3u), tc = 32u + (lane >> 2u);
            if (gr < n) {
                u64 base = MV_ROW_BASE(gr);
                if (tc < ((u32(base & 15ull) + bytes + 15u) >> 4u))
#if MV_SHORT_K
                    tv = mv_safe_evict4(w, (base & ~15ull) + (u64(tc) << 4u), w_total, pol);
#else
                    tv = mv_safe_tail4(w, (base & ~15ull) + (u64(tc) << 4u), w_total);
#endif
            }
        }
        cur[4] = tv;
    }
#undef MV_FAST
#undef MV_ROW_BASE
#undef MV_TAIL_LANES
#endif
}
#endif
#if (MV_K512 || MV_K256) && !MV_PLANAR
template <u32 SH>
TESSERA_FN void mv_load_fa512(const u32* sw0, const u32* sw1, u32 w0, u32 (&fa)[4]) {
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
#endif
TESSERA_FN float mv_load_x1(const mma::x_t* p, u64 idx) {
#if defined(X_BF16)
    return __uint_as_float(u32(p[idx]) << 16u);
#else
    return p[idx];
#endif
}
TESSERA_FN float mv_e8m0_f32(u32 e) {
    return __uint_as_float(e == 0u ? 0x00400000u : (e == 0xFFu ? 0x7FC00000u : (e << 23u)));
}
TESSERA_FN float4 mv_inf_delta(u32 fa0, u32 fa1, u32 fa2, u32 fa3, u32 sa,
                               const mma::x_t* __restrict__ x, u32 m, u32 k,
                               u32 k0, u32 m0, u32 g, u32 t) {
    float sc0 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, g << 2u));
    float sc1 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, (g << 2u) | 1u));
    u32 r0 = m0 + (t << 1u);
    float4 d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (u32 ro = 0u; ro < 2u; ro++) {
        u32 mr = r0 + ro;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
        for (u32 st = 0u; st < 4u; st++) {
            u32 src = (g << 2u) | st;
            u32 w0l = __shfl_sync(0xFFFFFFFFu, fa0, src), w1l = __shfl_sync(0xFFFFFFFFu, fa1, src);
            u32 w0h = __shfl_sync(0xFFFFFFFFu, fa2, src), w1h = __shfl_sync(0xFFFFFFFFu, fa3, src);
            if (mr < m) {
                u64 xb = u64(mr) * u64(k) + u64(k0 + (st << 2u));
#pragma unroll 1
                for (u32 j = 0u; j < 4u; j++) {
                    float xl = mv_load_x1(x, xb + j), xh = mv_load_x1(x, xb + 16ull + j);
                    s0 += xl * (mma::e4m3_to_f32((w0l >> (j << 3u)) & 0xFFu) * sc0)
                        + xh * (mma::e4m3_to_f32((w0h >> (j << 3u)) & 0xFFu) * sc0);
                    s1 += xl * (mma::e4m3_to_f32((w1l >> (j << 3u)) & 0xFFu) * sc1)
                        + xh * (mma::e4m3_to_f32((w1h >> (j << 3u)) & 0xFFu) * sc1);
                }
            }
        }
        if (mr < m) {
            if (ro == 0u) { d.x = s0; d.z = s1; }
            else { d.y = s0; d.w = s1; }
        }
    }
    return d;
}
template <u32 NT>
TESSERA_FN void mv_quant_x(const mma::x_t* const x_row[NT], u32 m, u32 k_blk, u32 g,
                           u32 fb[NT][2], u32 sb[NT], u32 uam32[NT], bool& any_inf) {
#if defined(X_BF16)
    uint2 h0[NT], h1[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
        if (mr < m) {
            const u16* xp = x_row[ti] + k_blk;
            h0[ti] = __ldg(reinterpret_cast<const uint2*>(xp));
            h1[ti] = __ldg(reinterpret_cast<const uint2*>(xp + 16u));
        } else {
            h0[ti] = make_uint2(0u, 0u);
            h1[ti] = make_uint2(0u, 0u);
        }
    }
    any_inf = false;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mx = mv_bmax_nan(mv_bmax_nan(h0[ti].x & 0x7FFF7FFFu, h0[ti].y & 0x7FFF7FFFu),
                             mv_bmax_nan(h1[ti].x & 0x7FFF7FFFu, h1[ti].y & 0x7FFF7FFFu));
        u32 uam = max(mx & 0xFFFFu, mx >> 16u);
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        uam32[ti] = uam << 16u;
        any_inf = any_inf || (uam32[ti] == 0x7F800000u);
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float inv = 1.0f;
        sb[ti] = mv_mx_scale(uam32[ti], inv);
        fb[ti][0] = mv_bf4_e4m3(h0[ti].x, h0[ti].y, inv);
        fb[ti][1] = mv_bf4_e4m3(h1[ti].x, h1[ti].y, inv);
    }
#else
    float4 v0[NT], v1[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
        if (mr < m) {
            const float* xp = x_row[ti] + k_blk;
            v0[ti] = __ldg(reinterpret_cast<const float4*>(xp));
            v1[ti] = __ldg(reinterpret_cast<const float4*>(xp + 16u));
        } else {
            v0[ti] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v1[ti] = v0[ti];
        }
    }
    any_inf = false;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 u = max(mv_f4_umax(v0[ti]), mv_f4_umax(v1[ti]));
        u = max(u, __shfl_xor_sync(0xFFFFFFFFu, u, 1u, 4));
        u = max(u, __shfl_xor_sync(0xFFFFFFFFu, u, 2u, 4));
        uam32[ti] = u;
        any_inf = any_inf || (u == 0x7F800000u);
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float inv = 1.0f;
        sb[ti] = mv_mx_scale(uam32[ti], inv);
        fb[ti][0] = mv_f4_e4m3(v0[ti], inv);
        fb[ti][1] = mv_f4_e4m3(v1[ti], inv);
    }
#endif
}
template <u32 NT>
TESSERA_FN void mv_mma_issue(const u32 fa[4], u32 sa, const u32 fb[NT][2], const u32 sb[NT],
                             const u32 uam32[NT], bool any_inf, const mma::x_t* __restrict__ x,
                             u32 m, u32 k, u32 k_blk, u32 g, u32 t, float acc[NT][4]) {
    if (__any_sync(0xFFFFFFFFu, any_inf)) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (__any_sync(0xFFFFFFFFu, uam32[ti] == 0x7F800000u)) {
                float4 d = mv_inf_delta(fa[0], fa[1], fa[2], fa[3], sa, x, m, k, k_blk, ti << 3u, g, t);
                acc[ti][0] += d.x; acc[ti][1] += d.y; acc[ti][2] += d.z; acc[ti][3] += d.w;
            } else {
                mma::mma_mx8(acc[ti], fa, fb[ti], sa, sb[ti]);
            }
        }
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) mma::mma_mx8(acc[ti], fa, fb[ti], sa, sb[ti]);
    }
}
template <u32 NT>
TESSERA_FN void mv_mma_core(const u32 fa[4], u32 sa, const mma::x_t* __restrict__ x,
                            const mma::x_t* const x_row[NT], u32 m, u32 k, u32 k_blk, u32 g, u32 t,
                            float acc[NT][4]) {
    u32 fb[NT][2], sb[NT], uam32[NT]; bool any_inf;
    mv_quant_x<NT>(x_row, m, k_blk, g, fb, sb, uam32, any_inf);
    mv_mma_issue<NT>(fa, sa, fb, sb, uam32, any_inf, x, m, k, k_blk, g, t, acc);
}
template <u32 NT, u32 BLK>
TESSERA_FN void mv_mma_blk(const u32* sw0, const u32* sw1, u32 warp, u32 ph0, u32 ph1, u32 nb,
                           const mma::x_t* __restrict__ x, const mma::x_t* const x_row[NT], u32 m, u32 k, u32 ch_blk, u32 g, u32 t,
                           float acc[NT][4]) {
    u32 bidx = (MV_K512 || MV_K256) ? ((warp << 2u) + BLK) : (warp + (BLK << 2u));
    if (!MV_K512 && bidx >= nb) return;
    u32 fa[4], sa;
#if MV_PLANAR
    (void)ph0; (void)ph1; (void)nb;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[512u + bidx]);
    u32 w0 = (bidx << 3u) + t;
    fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
#elif MV_K512 || MV_K256
    (void)ph0; (void)ph1; (void)nb;
    constexpr u32 OFF = BLK * 33u, SH = ((OFF + 1u) & 3u) << 3u, W_ADD = (OFF + 1u) >> 2u;
    u32 ph_w = MV_K256 ? ((g & 1u) << 1u) : 0u;
    u32 bo = warp * 132u + OFF + (ph_w << 2u);
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
    mv_load_fa512<SH>(sw0, sw1, warp * 33u + W_ADD + ph_w + t, fa);
#else
    u32 bo0 = ph0 + bidx * 33u, bo1 = ph1 + bidx * 33u, q0 = bo0 + 1u, q1 = bo1 + 1u;
    u32 sbo = (t & 1u) ? bo1 : bo0;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[sbo]);
    u32 w0 = (q0 >> 2u) + t, w1 = (q1 >> 2u) + t, sh0 = (q0 & 3u) << 3u, sh1 = (q1 & 3u) << 3u;
    fa[0] = __funnelshift_r(sw0[w0], sw0[w0 + 1u], sh0);
    fa[1] = __funnelshift_r(sw1[w1], sw1[w1 + 1u], sh1);
    fa[2] = __funnelshift_r(sw0[w0 + 4u], sw0[w0 + 5u], sh0);
    fa[3] = __funnelshift_r(sw1[w1 + 4u], sw1[w1 + 5u], sh1);
#endif
    mv_mma_core<NT>(fa, sa, x, x_row, m, k, (ch_blk + bidx) << 5u, g, t, acc);
}
TESSERA_FN float mv_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 gc, u32 n) {
#if defined(MV_PLAIN)
    (void)mode; (void)other; (void)r; (void)gc; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(MV_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(gc))
                              : (epi::per_col(c) ? mma::load_o(other, u64(gc)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}
template <u32 NT, bool ONE_CH>
TESSERA_FN void mv_accum_tile(MvSmem<NT * 8u, ONE_CH>& sm, const mma::x_t* __restrict__ x,
                              const u8* __restrict__ w, u32 n0, u32 n, u32 m, u32 k,
                              u32 ch0, u32 ch1, u32 p, u32 warp, u32 lane, u32 g, u32 t) {
    u32 r_base = warp << 2u, nblk = k >> 5u, nchunks = (nblk + 15u) >> 4u;
#if MV_PLANAR
    const u8 *wc = w + 128ull, *ws = mv_planar_scales(w);
#else
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(n) * row_bytes;
    u8 cur_ph = 0u;
#endif
    u64 pol = mv_evict_pol();
    const mma::x_t* x_row[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) x_row[ti] = x + u64((ti << 3u) + g) * u64(k) + u64(t << 2u);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    uint4 cur[5];
#if MV_ONE_HALF && MV_K512 && !MV_PLANAR
    (void)ch0; (void)ch1;
    if (!MV_EARLY) TESSERA_PDL();
    u64 h_off = u64(p) * 264ull;
    u32 ph_w = (p & 1u) << 1u, sub = lane >> 4u, l16 = (lane & 15u) << 4u;
    uint4 hc[3];
    if (n0 + 16u <= n) {
        const u8* hb = w + u64(n0 + r_base) * row_bytes + (h_off & ~15ull);
        hc[0] = mv_ld_evict4(hb + u64(sub) * row_bytes + l16, pol);
        hc[1] = mv_ld_evict4(hb + u64(2u + sub) * row_bytes + l16, pol);
        if (lane < 4u) hc[2] = mv_ld_evict4(hb + u64(lane) * row_bytes + 256ull, pol);
    } else {
        u32 g0 = n0 + r_base + sub, g1 = g0 + 2u, g2 = n0 + r_base + lane;
        u64 ab = h_off & ~15ull;
        hc[0] = (g0 < n) ? mv_ld_evict4(w + u64(g0) * row_bytes + ab + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        hc[1] = (g1 < n) ? mv_ld_evict4(w + u64(g1) * row_bytes + ab + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        if (lane < 4u)
            hc[2] = (g2 < n) ? mv_ld_evict4(w + u64(g2) * row_bytes + ab + 256ull, pol) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (MV_EARLY) TESSERA_PDL();
    u32 ch_blk = p << 3u, xfb[2][NT][2], xsb[2][NT], xuam[2][NT]; bool xinf[2];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        mv_quant_x<NT>(x_row, m, (ch_blk + (warp << 1u) + blk) << 5u, g, xfb[blk], xsb[blk], xuam[blk], xinf[blk]);
    }
    *reinterpret_cast<uint4*>(&sm.sw[r_base + sub][(lane & 15u) << 2u]) = hc[0];
    *reinterpret_cast<uint4*>(&sm.sw[r_base + 2u + sub][(lane & 15u) << 2u]) = hc[1];
    if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[r_base + lane][64u]) = hc[2];
    prim::block_sync();
    const u32 *sw0 = sm.sw[g], *sw1 = sm.sw[g + 8u];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        u32 bidx = (warp << 1u) + blk, off = bidx * 33u;
        u32 sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[off + (ph_w << 2u)]);
        u32 w0 = ((off + 1u) >> 2u) + ph_w + t, fa[4];
        if (blk == 0u) {
            if ((warp & 1u) == 0u) mv_load_fa512<8u>(sw0, sw1, w0, fa);
            else mv_load_fa512<24u>(sw0, sw1, w0, fa);
        } else {
            if ((warp & 1u) == 0u) mv_load_fa512<16u>(sw0, sw1, w0, fa);
            else mv_load_fa512<0u>(sw0, sw1, w0, fa);
        }
        mv_mma_issue<NT>(fa, sa, xfb[blk], xsb[blk], xuam[blk], xinf[blk], x, m, k, (ch_blk + bidx) << 5u, g, t, acc);
    }
#elif !MV_K512 && MV_SHORT_K && !MV_PLANAR
    (void)ch0; (void)ch1; (void)p;
    if (!MV_EARLY) TESSERA_PDL();
    mv_load_w(w, n0, r_base, n, nblk, row_bytes, u64(n) * row_bytes, 0u, nchunks, lane, pol, cur, cur_ph);
    if (MV_EARLY) TESSERA_PDL();
    if (lane < 4u) sm.s.w_ph[r_base + lane] = cur_ph;
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.s.sw[r_base + r][lane << 2u]) = cur[r];
    if (lane < 28u) *reinterpret_cast<uint4*>(&sm.s.sw[r_base + (lane & 3u)][(32u + (lane >> 2u)) << 2u]) = cur[4];
    prim::block_sync();
    const u32 *sw0 = sm.s.sw[g], *sw1 = sm.s.sw[g + 8u];
    u32 ph0 = u32(sm.s.w_ph[g]), ph1 = u32(sm.s.w_ph[g + 8u]);
    mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 4u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
#else
    if constexpr (ONE_CH) {
#if MV_K512
        if (!MV_EARLY) TESSERA_PDL();
#if MV_PLANAR
        mv_load_wp(wc, ws, n0, r_base, n, k, nblk, p, nchunks, lane, pol, cur);
#else
        mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, p, nchunks, lane, pol, cur, cur_ph);
#endif
        if (MV_EARLY) TESSERA_PDL();
#if MV_PRE_X
        u32 ch_blk = p << 4u, xfb[4][NT][2], xsb[4][NT], xuam[4][NT]; bool xinf[4];
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            mv_quant_x<NT>(x_row, m, (ch_blk + (warp << 2u) + blk) << 5u, g, xfb[blk], xsb[blk], xuam[blk], xinf[blk]);
        }
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + lane][128u]) = cur[4];
        prim::block_sync();
        const u32 *sw0 = sm.sw[0][g], *sw1 = sm.sw[0][g + 8u];
        auto run_pre_fa = [&](u32 blk, u32 (&fa)[4], u32& sa) {
            u32 bidx = (warp << 2u) + blk;
#if MV_PLANAR
            sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[512u + bidx]);
            u32 w0 = (bidx << 3u) + t;
            fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
#else
            u32 off = blk * 33u;
            sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[warp * 132u + off]);
            u32 w0 = warp * 33u + ((off + 1u) >> 2u) + t;
            if (blk == 0u) mv_load_fa512<8u>(sw0, sw1, w0, fa);
            else if (blk == 1u) mv_load_fa512<16u>(sw0, sw1, w0, fa);
            else if (blk == 2u) mv_load_fa512<24u>(sw0, sw1, w0, fa);
            else mv_load_fa512<0u>(sw0, sw1, w0, fa);
#endif
        };
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 fa[4], sa;
            run_pre_fa(blk, fa, sa);
            mv_mma_issue<NT>(fa, sa, xfb[blk], xsb[blk], xuam[blk], xinf[blk], x, m, k, (ch_blk + (warp << 2u) + blk) << 5u, g, t, acc);
        }
#else
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + lane][128u]) = cur[4];
        prim::block_sync();
        const u32 *sw0 = sm.sw[0][g], *sw1 = sm.sw[0][g + 8u];
        u32 ch_blk = p << 4u;
        mv_mma_blk<NT, 0u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 1u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 2u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 3u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
#endif
#endif
    } else {
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < ch1) {
#if MV_PLANAR
        mv_load_wp(wc, ws, n0, r_base, n, k, nblk, ch0, nchunks, lane, pol, cur);
#else
        mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch0, nchunks, lane, pol, cur, cur_ph);
#endif
    }
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 buf = (ch - ch0) & 1u;
#if MV_PLANAR || MV_K512
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][128u]) = cur[4];
#elif MV_K256
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 8u) {
            u32 col = (ch + 1u < nchunks) ? (32u + (lane >> 2u)) : 16u;
            if (ch + 1u < nchunks || lane < 4u)
                *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + (lane & 3u)][col << 2u]) = cur[4];
        }
#else
        if (lane < 4u) sm.k.w_ph[buf][r_base + lane] = cur_ph;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.k.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 8u) *reinterpret_cast<uint4*>(&sm.k.sw[buf][r_base + (lane & 3u)][(32u + (lane >> 2u)) << 2u]) = cur[4];
#endif
        prim::block_sync();
        u32 nb = min(16u, nblk - (ch << 4u)), ch_blk = ch << 4u;
#if MV_PLANAR || MV_K512 || MV_K256
        const u32 *sw0 = sm.sw[buf][g], *sw1 = sm.sw[buf][g + 8u];
        u32 ph0 = 0u, ph1 = 0u;
#else
        const u32 *sw0 = sm.k.sw[buf][g], *sw1 = sm.k.sw[buf][g + 8u];
        u32 ph0 = u32(sm.k.w_ph[buf][g]), ph1 = u32(sm.k.w_ph[buf][g + 8u]);
#endif
        bool has_n = (ch + 1u < ch1);
        bool fast_n = has_n && (n0 + 16u <= n) && (MV_K512 || (ch + 2u < nchunks));
        u64 l16 = u64(lane) << 4u;
#if MV_PLANAR
        const u8* cb_n = wc + u64(n0 + r_base) * u64(k) + (u64(ch + 1u) << 9u);
        auto ld_row = [&](u32 r) -> uint4 { return mv_ld_evict4(cb_n + u64(r) * u64(k) + l16, pol); };
        if (fast_n) cur[0] = ld_row(0u);
#else
        u64 b_off_n = u64((ch + 1u) << 4u) * 33ull;
        const u8* wb_n = w + u64(n0 + r_base) * row_bytes + b_off_n;
        auto ld_row = [&](u32 r) -> uint4 {
            if constexpr (MV_K512 != 0) return mv_ld_evict4(wb_n + u64(r) * row_bytes + l16, pol);
            u64 base = u64(n0 + r_base + r) * row_bytes + b_off_n;
            return mv_ld_evict4(w + (base & ~15ull) + l16, pol);
        };
        if (fast_n) {
            if constexpr (MV_K512 == 0 && MV_K256 == 0) {
                if (lane < 4u) cur_ph = u8((u64(n0 + r_base + lane) * row_bytes + b_off_n) & 15ull);
            }
            cur[0] = ld_row(0u);
        }
#endif
        mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (fast_n) cur[1] = ld_row(1u);
        mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (fast_n) cur[2] = ld_row(2u);
        mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (has_n) {
            if (fast_n) {
                cur[3] = ld_row(3u);
#if MV_PLANAR
                if (lane < 4u)
                    cur[4] = mv_ld_wps(ws + u64(n0 + r_base + lane) * u64(nblk) + (u64(ch + 1u) << 4u), true, pol);
#elif MV_K512
                if (lane < 4u) cur[4] = mv_ld_evict4(wb_n + u64(lane) * row_bytes + 512ull, pol);
#else
                if (lane < 8u) {
                    u64 base = u64(n0 + r_base + (lane & 3u)) * row_bytes + b_off_n;
                    cur[4] = mv_ld_evict4(w + (base & ~15ull) + (u64(32u + (lane >> 2u)) << 4u), pol);
                }
#endif
            } else {
#if MV_PLANAR
                mv_load_wp(wc, ws, n0, r_base, n, k, nblk, ch + 1u, nchunks, lane, pol, cur);
#else
                mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch + 1u, nchunks, lane, pol, cur, cur_ph);
#endif
            }
        }
        mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
    }
    }
#endif
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
}
template <typename SM>
TESSERA_FN float mv_red_sum(const SM& sm, u32 tr, u32 col) {
    return sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
}
TESSERA_FN float mv_part_sum(const float* pb, u32 ks, u64 tile_elems) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    u32 sp = 0u;
    for (; sp + 4u <= ks; sp += 4u) {
        s0 += __ldcg(pb + u64(sp) * tile_elems);
        s1 += __ldcg(pb + u64(sp + 1u) * tile_elems);
        s2 += __ldcg(pb + u64(sp + 2u) * tile_elems);
        s3 += __ldcg(pb + u64(sp + 3u) * tile_elems);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; sp < ks; sp++) s += __ldcg(pb + u64(sp) * tile_elems);
    return s;
}
TESSERA_FN float4 mv_ld_cg4(const float* p) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
// Counts a finished split. True in the last block.
TESSERA_FN bool mv_split_done(u32* __restrict__ cnt, u32 ob, u32 total, u32 tid, u32& is_last) {
    prim::block_sync();
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + ob, 1u) + 1u;
        is_last = (done == total) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + ob, 0u);
    }
    prim::block_sync();
    return is_last != 0u;
}
// Writes this split's tile partials, then counts the split.
template <u32 NT, typename SM>
TESSERA_FN bool mv_split_last(const SM& sm, float* __restrict__ part, u32* __restrict__ cnt,
                              u64 p_base, u32 ob, u32 total, u32 m, u32 tid, u32& is_last) {
    constexpr u32 GRP_T = NT * 32u;
    if (tid < GRP_T) {
        u32 tr = tid >> 2u, c4 = (tid & 3u) << 2u;
        if (tr < m) {
            float4 v = make_float4(mv_red_sum(sm, tr, c4), mv_red_sum(sm, tr, c4 + 1u),
                                   mv_red_sum(sm, tr, c4 + 2u), mv_red_sum(sm, tr, c4 + 3u));
            *reinterpret_cast<float4*>(part + p_base + (u64(tr) << 4u) + u64(c4)) = v;
        }
    }
    return mv_split_done(cnt, ob, total, tid, is_last);
}
template <u32 NT, bool SPLIT>
TESSERA_FN void mv_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                       const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                       float* __restrict__ part, u32* __restrict__ cnt,
                       u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = (MV_K512 != 0) && (MV_ONE_CHUNK != 0) && SPLIT;
    __shared__ MvSmem<M_PAD, ONE_CH> sm; __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + MV_BN - 1u) >> 4u, ob = SPLIT ? (blockIdx.x % nb_tiles) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb_tiles) : 0u, n0 = ob << 4u;
    u32 nchunks = ((k >> 5u) + 15u) >> 4u;
    u32 ch0 = SPLIT ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
    u32 ch1 = SPLIT ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
    mv_accum_tile<NT, ONE_CH>(sm, x, w, n0, n, m, k, ch0, ch1, p, warp, lane, g, t);
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    if constexpr (!SPLIT) {
        (void)part; (void)cnt; (void)is_last;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n) {
                float v = mv_red_sum(sm, tr, col);
                mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_epi(v, mode, other, tr, gc, n));
            }
        }
    } else {
        u64 tile_elems = u64(m) << 4u, ob_base = u64(ob) * u64(ks) * tile_elems, p_base = ob_base + u64(p) * tile_elems;
        if (!mv_split_last<NT>(sm, part, cnt, p_base, ob, ks, m, tid, is_last)) return;
        constexpr u32 GRP_T = NT * 32u, NGRP = MV_THREADS / GRP_T;
        u32 grp = tid / GRP_T, ltid = tid % GRP_T, tr = ltid >> 2u, c4 = (ltid & 3u) << 2u;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tr < m) {
            const float* pb = part + ob_base + (u64(tr) << 4u) + u64(c4);
            for (u32 sp = grp; sp < ks; sp += NGRP) {
                float4 v = mv_ld_cg4(pb + u64(sp) * tile_elems);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            sm.red[grp][tr][c4] = s.x; sm.red[grp][tr][c4 + 1u] = s.y;
            sm.red[grp][tr][c4 + 2u] = s.z; sm.red[grp][tr][c4 + 3u] = s.w;
        }
        prim::block_sync();
        if (grp == 0u && tr < m) {
            float o4[4] = {sm.red[0][tr][c4], sm.red[0][tr][c4 + 1u], sm.red[0][tr][c4 + 2u], sm.red[0][tr][c4 + 3u]};
#pragma unroll
            for (u32 gi = 1u; gi < NGRP; gi++) {
                o4[0] += sm.red[gi][tr][c4]; o4[1] += sm.red[gi][tr][c4 + 1u];
                o4[2] += sm.red[gi][tr][c4 + 2u]; o4[3] += sm.red[gi][tr][c4 + 3u];
            }
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                u32 gcj = n0 + c4 + j;
                if (gcj < n)
                    mma::store_y(out, u64(tr) * u64(n) + u64(gcj), mv_epi(o4[j], mode, other, tr, gcj, n));
            }
        }
    }
}
#endif
}  // namespace
#if MV_BLACKWELL
#define MV_BODY(CALL, STUB) CALL
#else
#define MV_BODY(CALL, STUB) STUB
#endif
#define MV_CAT2(a, b) a##b
#define MV_CAT(a, b) MV_CAT2(a, b)
#if MV_PLANAR
#define MV_NAME(s) MV_CAT(cuda_mxfp8p_, s)
#define MV_HCDI_NAME(s) MV_CAT(cuda_hc_down_inject_mxfp8p_, s)
#else
#define MV_NAME(s) MV_CAT(cuda_mxfp8_, s)
#define MV_HCDI_NAME(s) MV_CAT(cuda_hc_down_inject_mxfp8_, s)
#endif
#ifndef MV_NO_ENTRIES
#define MV_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) { MV_BODY((mv_run<NT, false>(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode)); }
#define MV_SK_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 ks, float* __restrict__ part, u32* __restrict__ cnt) { MV_BODY((mv_run<NT, true>(x, w, other, out, part, cnt, m, n, k, mode, ks)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks, (void)part, (void)cnt)); }
MV_DEF(MV_NAME(verify_m8), 1u, MV_M8_BLK)
MV_DEF(MV_NAME(verify_m16), 2u, MV_M16_BLK)
MV_SK_DEF(MV_NAME(verify_m8_sk), 1u, MV_SK_M8_BLK)
MV_SK_DEF(MV_NAME(verify_m16_sk), 2u, MV_SK_M16_BLK)
#undef MV_DEF
#undef MV_SK_DEF
#undef MV_BODY
#endif
#endif
