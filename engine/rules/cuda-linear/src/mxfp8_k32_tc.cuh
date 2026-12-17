// Fast MXFP8 Tensor-Core 64x128 and 128x128 tile helpers.

#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#include "linear_util.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 MK_STR_WARPS = 4u;
constexpr u32 MK_STR_THREADS = MK_STR_WARPS * 32u;
constexpr u32 MK_M16_THREADS = 64u;
constexpr u32 MK_TC_THREADS = 128u;
constexpr u32 MK_MM_THREADS = 256u;

#ifndef MK_STR_MIN
#define MK_STR_MIN 8
#endif
#ifndef MK_M16_MIN
#define MK_M16_MIN 2
#endif
#ifndef MK_TC_MIN
#define MK_TC_MIN 2
#endif
#ifndef MK_N16_MIN
#define MK_N16_MIN 5
#endif

#define MK_M4_MIN ((MK_STR_MIN) > 6 ? 6 : (MK_STR_MIN))
#define MK_M8_MIN ((MK_STR_MIN) > 4 ? 4 : (MK_STR_MIN))

#if defined(TESSERA_MX_NATIVE)
#define MK_BLACKWELL 1
#define MK_128_MIN MK_TC_MIN
#define MK_N16_M16_BLK MK_N16_MIN
#define MK_N16_M32_BLK MK_N16_MIN
#define MK_N16_M64_BLK ((MK_N16_MIN) > 3 ? 3 : (MK_N16_MIN))
#else
#define MK_BLACKWELL 0
#define MK_128_MIN 1
#define MK_N16_M16_BLK ((MK_N16_MIN) > 2 ? 2 : (MK_N16_MIN))
#define MK_N16_M32_BLK ((MK_N16_MIN) > 2 ? 2 : (MK_N16_MIN))
#define MK_N16_M64_BLK ((MK_N16_MIN) > 2 ? 2 : (MK_N16_MIN))
#endif

constexpr u32 MK_X_BF16 = 1u << 0u;
constexpr u32 MK_HN_BF16 = 1u << 1u;
constexpr u32 MK_Y_BF16 = 1u << 2u;
constexpr u32 MK_R_MM = 1u << 3u;
constexpr u32 MK_R_SIG = 1u << 4u;
constexpr u32 MK_R_MUL = 1u << 5u;
constexpr u32 MK_EARLY = 1u << 6u;

TESSERA_FN float mk_r_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}

TESSERA_FN float mk_tc_mix_val(float dot, float hv, u32 flags) {
    if ((flags & MK_R_MM) != 0u) dot = mk_r_bf16(dot);
    float sig = 1.0f / (1.0f + __expf(-dot));
    if ((flags & MK_R_SIG) != 0u) sig = mk_r_bf16(sig);
    float prod = sig * hv;
    if ((flags & MK_R_MUL) != 0u) prod = mk_r_bf16(prod);
    return prod;
}

TESSERA_FN void mk_hc4_add4(float4& s, float4 lg, float4 hv, u32 flags) {
    s.x += mk_tc_mix_val(lg.x, hv.x, flags);
    s.y += mk_tc_mix_val(lg.y, hv.y, flags);
    s.z += mk_tc_mix_val(lg.z, hv.z, flags);
    s.w += mk_tc_mix_val(lg.w, hv.w, flags);
}
TESSERA_FN float4 mk_scale4(float4 s, float c) {
    return make_float4(s.x * c, s.y * c, s.z * c, s.w * c);
}

TESSERA_FN u16 mk_smem_u16(const u8* p, u32 off) {
    return u16(p[off]) | (u16(p[off + 1u]) << 8u);
}

TESSERA_FN uint4 mk_ld_stream4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void)pol;
    return lu_ld_cs4(p);
#else
    return lu_ld_evict4(p, pol);
#endif
}

TESSERA_FN uint4 mk_ld_evict4_safe(const u8* w, u64 p, u64 w_total, u64 pol) {
    if (p + 16ull <= w_total) return mk_ld_stream4(w + p, pol);
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    u32 rem = (p < w_total) ? u32(w_total - p) : 0u;
#pragma unroll 1
    for (u32 j = 0u; j < rem; j++) {
        u32 b = u32(__ldg(w + p + u64(j))) << ((j & 3u) << 3u);
        if (j < 4u) w0 |= b; else if (j < 8u) w1 |= b; else if (j < 12u) w2 |= b; else w3 |= b;
    }
    return make_uint4(w0, w1, w2, w3);
}

TESSERA_FN void mk_ld_cs8(const u8* p, u64 off, bool bf16, float4& a, float4& b) {
    if (bf16) {
        uint4 u = __ldcs(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + off));
        a = make_float4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                        __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
        b = make_float4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                        __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u));
    } else {
        const float* fp = reinterpret_cast<const float*>(p) + off;
        a = __ldcs(reinterpret_cast<const float4*>(fp));
        b = __ldcs(reinterpret_cast<const float4*>(fp + 4u));
    }
}

TESSERA_FN void mk_st_cs8(u8* p, u64 off, bool bf16, float4 a, float4 b) {
    if (bf16) {
        uint4 u = make_uint4(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
                             mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
        __stcs(reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + off), u);
    } else {
        float* fp = reinterpret_cast<float*>(p) + off;
        __stcs(reinterpret_cast<float4*>(fp), a);
        __stcs(reinterpret_cast<float4*>(fp + 4u), b);
    }
}

TESSERA_FN float4 mk_ld_cs4(const u8* p, u64 off, bool bf16) {
    if (bf16) {
        uint2 u = __ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off));
        return make_float4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return __ldcs(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + off));
}

TESSERA_FN void mk_st_cs4(u8* p, u64 off, bool bf16, float4 a) {
    if (bf16) {
        uint2 u = make_uint2(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w));
        __stcs(reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off), u);
    } else {
        __stcs(reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + off), a);
    }
}

// Shared 8-elem load with warp-4 amax and NaN reduce.
TESSERA_FN bool mk_load_grp(
    const u8* x,
    u32 m,
    u32 r0,
    u32 r,
    u32 k,
    u32 col,
    bool x_bf16,
    float4& v0,
    float4& v1,
    float& am,
    u32& nan_f) {
    u32 gr = r0 + r;
    bool ok = gr < m;
    v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (ok) {
        u64 off = u64(gr) * u64(k) + u64(col);
        if (x_bf16) {
            uint4 h = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(x) + off));
            v0 = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                             __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
            v1 = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                             __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
        } else {
            v0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + off));
            v1 = __ldg(
                reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + off + 4ull));
        }
    }
    nan_f = u32(isnan(v0.x) || isnan(v0.y) || isnan(v0.z) || isnan(v0.w) ||
                isnan(v1.x) || isnan(v1.y) || isnan(v1.z) || isnan(v1.w));
    am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    nan_f |= __shfl_xor_sync(0xffffffffu, nan_f, 1);
    nan_f |= __shfl_xor_sync(0xffffffffu, nan_f, 2);
    return ok;
}

TESSERA_FN float mk_f16_scale(float amax, float& inv) {
    if (amax == 0.0f) {
        inv = 1.0f;
        return 1.0f;
    }
    u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    inv = __uint_as_float(u32(127 - e) << 23u);
    return __uint_as_float(u32(127 + e) << 23u);
}

// Quantize tile to E4M3 on Blackwell or FP16 otherwise.
template <u32 BM, u32 SX_W, u32 SXS_W, u32 THREADS, typename S>
TESSERA_FN void mk_quant_tile(
    u32 (&sx)[BM][SX_W],
    S (&sxs)[BM][SXS_W],
    const u8* x,
    u32 m,
    u32 r0,
    u32 k,
    u32 b0,
    u32 dst_b0,
    u32 nb,
    bool x_bf16,
    u32 tid) {
    constexpr u32 ROWS_PER_IT = THREADS / 4u;
    constexpr u32 ITERS = (BM + ROWS_PER_IT - 1u) / ROWS_PER_IT;
    u32 row_base = tid >> 2u;
    u32 sub = tid & 3u;
    for (u32 bk = 0u; bk < nb; bk++) {
        u32 col = ((b0 + bk) << 5u) + (sub << 3u);
#pragma unroll
        for (u32 it = 0u; it < ITERS; it++) {
            u32 r = it * ROWS_PER_IT + row_base;
            if (r < BM) {
                float4 v0;
                float4 v1;
                float am;
                u32 nan_f;
                bool ok = mk_load_grp(x, m, r0, r, k, col, x_bf16, v0, v1, am, nan_f);
#if MK_BLACKWELL
                u32 dst = ((dst_b0 + bk) << 3u) + (sub << 1u);
                if (ok) {
                    float inv;
                    u32 sc = mma::mx_scale(am, inv);
                    if (nan_f != 0u) sc = 0xFFu;
                    u16 q0 = mma::f2_e4m3x2(v0.x * inv, v0.y * inv);
                    u16 q1 = mma::f2_e4m3x2(v0.z * inv, v0.w * inv);
                    u16 q2 = mma::f2_e4m3x2(v1.x * inv, v1.y * inv);
                    u16 q3 = mma::f2_e4m3x2(v1.z * inv, v1.w * inv);
                    sx[r][dst] = u32(q0) | (u32(q1) << 16u);
                    sx[r][dst + 1u] = u32(q2) | (u32(q3) << 16u);
                    if (sub == 0u) sxs[r][dst_b0 + bk] = u8(sc);
                } else {
                    sx[r][dst] = 0u;
                    sx[r][dst + 1u] = 0u;
                    if (sub == 0u) sxs[r][dst_b0 + bk] = 127u;
                }
#else
                (void)dst_b0;
                u32 dst = (bk << 4u) + (sub << 2u);
                if (ok) {
                    float inv;
                    float sc = mk_f16_scale(am, inv);
                    if (nan_f != 0u) sc = __uint_as_float(0x7fc00000u);
                    sx[r][dst] = mma::f32x2_to_f16x2(v0.x * inv, v0.y * inv);
                    sx[r][dst + 1u] = mma::f32x2_to_f16x2(v0.z * inv, v0.w * inv);
                    sx[r][dst + 2u] = mma::f32x2_to_f16x2(v1.x * inv, v1.y * inv);
                    sx[r][dst + 3u] = mma::f32x2_to_f16x2(v1.z * inv, v1.w * inv);
                    if (sub == 0u) sxs[r][bk] = sc;
                } else {
                    sx[r][dst] = 0u;
                    sx[r][dst + 1u] = 0u;
                    sx[r][dst + 2u] = 0u;
                    sx[r][dst + 3u] = 0u;
                    if (sub == 0u) sxs[r][bk] = 1.0f;
                }
#endif
            }
        }
    }
}

template <u32 BM, u32 BN_W = 128u, u32 SW_W = 28u, u32 OUT_R = 64u>
union alignas(16) MkFastSmem {
    struct {
#if MK_BLACKWELL
        u32 sx[2][BM][16];
        u32 sxs[2][BM];
#else
        u32 sx[BM][34];
        float sxs[BM][2];
#endif
        u32 sw[2][BN_W][SW_W];
        u8 w_ph[2][BN_W];
    } k;
    float out[OUT_R][BN_W + 4u];
};

#if MK_BLACKWELL

TESSERA_FN void mk_ld_bf16_16(const u8* x, u64 off, bool ok, uint4& h0, uint4& h1) {
    if (ok) {
        const u16* bp = reinterpret_cast<const u16*>(x) + off;
        h0 = __ldg(reinterpret_cast<const uint4*>(bp));
        h1 = __ldg(reinterpret_cast<const uint4*>(bp + 8u));
    } else {
        h0 = make_uint4(0u, 0u, 0u, 0u);
        h1 = make_uint4(0u, 0u, 0u, 0u);
    }
}

TESSERA_FN u32 mk_pack_bf16_16(uint4 h0, uint4 h1, bool ok, uint4& q) {
    u32 m0 = lu_bmax_nan(lu_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                         lu_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = lu_bmax_nan(lu_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                         lu_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = lu_bmax_nan(m0, m1);
    u32 uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xffffffffu, uam, 1));
    if (!ok) {
        q = make_uint4(0u, 0u, 0u, 0u);
        return 127u;
    }
    float inv = 1.0f;
    u32 sc = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
    q = make_uint4(lu_bf4_e4m3(h0.x, h0.y, inv), lu_bf4_e4m3(h0.z, h0.w, inv),
                   lu_bf4_e4m3(h1.x, h1.y, inv), lu_bf4_e4m3(h1.z, h1.w, inv));
    return sc;
}

TESSERA_FN u32 mk_quant_f32_16(const u8* x, u64 off, bool ok, uint4& q) {
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = v0;
    float4 v2 = v0;
    float4 v3 = v0;
    if (ok) {
        const float* fp = reinterpret_cast<const float*>(x) + off;
        v0 = __ldg(reinterpret_cast<const float4*>(fp));
        v1 = __ldg(reinterpret_cast<const float4*>(fp + 4u));
        v2 = __ldg(reinterpret_cast<const float4*>(fp + 8u));
        v3 = __ldg(reinterpret_cast<const float4*>(fp + 12u));
    }
    u32 uam = max(max(lu_f4_umax(v0), lu_f4_umax(v1)), max(lu_f4_umax(v2), lu_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xffffffffu, uam, 1));
    if (!ok) {
        q = make_uint4(0u, 0u, 0u, 0u);
        return 127u;
    }
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    q = make_uint4(lu_f4_e4m3(v0, inv), lu_f4_e4m3(v1, inv),
                   lu_f4_e4m3(v2, inv), lu_f4_e4m3(v3, inv));
    return sc;
}

template <u32 BM, u32 THREADS = 256u>
TESSERA_FN void mk_quant_fast(
    u32 (&sx)[BM][16],
    u32 (&sxs)[BM],
    const u8* x,
    u32 m,
    u32 r0,
    u32 k,
    u32 b0,
    u32 nb,
    bool x_bf16,
    u32 tid) {
    if constexpr ((BM << 2u) <= THREADS) {
        if (tid < (BM << 2u)) {
            u32 r = tid >> 2u;
            u32 bk = (tid >> 1u) & 1u;
            u32 sub = tid & 1u;
            bool ok = (r0 + r < m) && (bk < nb);
            u64 off = u64(r0 + r) * u64(k) + u64(((b0 + bk) << 5u) + (sub << 4u));
            uint4 q;
            u32 sc;
            if (x_bf16) {
                uint4 h0, h1;
                mk_ld_bf16_16(x, off, ok, h0, h1);
                sc = mk_pack_bf16_16(h0, h1, ok, q);
            } else {
                sc = mk_quant_f32_16(x, off, ok, q);
            }
            *reinterpret_cast<uint4*>(&sx[r][lu_swiz16(r, (bk << 1u) | sub)]) = q;
            u32 sc_hi = __shfl_xor_sync(0xffffffffu, sc, 2);
            if ((tid & 3u) == 0u) sxs[r] = (sc & 0xFFu) | ((sc_hi & 0xFFu) << 8u);
        }
    } else {
        u32 r = tid >> 1u;
        u32 sub = tid & 1u;
        bool r_ok = (r0 + r) < m;
        u64 row_off = u64(r0 + r) * u64(k) + u64((b0 << 5u) + (sub << 4u));
        u32 sc0;
        {
            uint4 q0;
            if (x_bf16) {
                uint4 h0, h1;
                mk_ld_bf16_16(x, row_off, r_ok, h0, h1);
                sc0 = mk_pack_bf16_16(h0, h1, r_ok, q0);
            } else {
                sc0 = mk_quant_f32_16(x, row_off, r_ok, q0);
            }
            *reinterpret_cast<uint4*>(&sx[r][lu_swiz16(r, sub)]) = q0;
        }
        u32 sc1;
        {
            uint4 q1;
            bool ok1 = r_ok && (nb > 1u);
            if (x_bf16) {
                uint4 h0, h1;
                mk_ld_bf16_16(x, row_off + 32ull, ok1, h0, h1);
                sc1 = mk_pack_bf16_16(h0, h1, ok1, q1);
            } else {
                sc1 = mk_quant_f32_16(x, row_off + 32ull, ok1, q1);
            }
            *reinterpret_cast<uint4*>(&sx[r][lu_swiz16(r, 2u | sub)]) = q1;
        }
        if (sub == 0u) sxs[r] = (sc0 & 0xFFu) | ((sc1 & 0xFFu) << 8u);
    }
}

template <u32 BM, u32 WM, u32 BN_W = 128u, u32 SW_W = 28u>
TESSERA_FN void mk_mma_mx8_fast(
    const u32 (&sx)[BM][16],
    const u32 (&sxs)[BM],
    const u32 (&sw)[BN_W][SW_W],
    const u8 (&w_ph)[BN_W],
    u32 nb,
    u32 n_base,
    u32 lane,
    float (&acc)[WM][2][4]) {
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 la_row = lane & 15u;
    u32 la_half = lane >> 4u;
    u32 rn0 = n_base + g;
    u32 rn1 = rn0 + 8u;
    u32 ph0 = u32(w_ph[rn0]);
    u32 ph1 = u32(w_ph[rn1]);
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 bk = 0u; bk < 2u; bk++) {
        if (bk >= nb) break;
        u32 bo0 = ph0 + bk * 33u;
        u32 sb0 = u32(reinterpret_cast<const u8*>(sw[rn0])[bo0]);
        u32 q0 = bo0 + 1u;
        u32 w0 = (q0 >> 2u) + t;
        u32 sh0 = (q0 & 3u) << 3u;
        u32 b0[2];
        b0[0] = sh0 ? __funnelshift_r(sw[rn0][w0], sw[rn0][w0 + 1u], sh0) : sw[rn0][w0];
        b0[1] = sh0 ? __funnelshift_r(sw[rn0][w0 + 4u], sw[rn0][w0 + 5u], sh0) : sw[rn0][w0 + 4u];

        u32 bo1 = ph1 + bk * 33u;
        u32 sb1 = u32(reinterpret_cast<const u8*>(sw[rn1])[bo1]);
        u32 q1 = bo1 + 1u;
        u32 w1 = (q1 >> 2u) + t;
        u32 sh1 = (q1 & 3u) << 3u;
        u32 b1[2];
        b1[0] = sh1 ? __funnelshift_r(sw[rn1][w1], sw[rn1][w1 + 1u], sh1) : sw[rn1][w1];
        b1[1] = sh1 ? __funnelshift_r(sw[rn1][w1 + 4u], sw[rn1][w1 + 5u], sh1) : sw[rn1][w1 + 4u];

        u32 a_buf[2][4];
        lu_ldm4(a_buf[0], &sx[la_row][lu_swiz16(la_row, (bk << 1u) | la_half)]);
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            if (mi + 1u < WM) {
                u32 mr_n = ((mi + 1u) << 4u) + la_row;
                lu_ldm4(a_buf[(mi + 1u) & 1u],
                        &sx[mr_n][lu_swiz16(mr_n, (bk << 1u) | la_half)]);
            }
            u32 sp = sxs[(mi << 4u) + sa_off];
            u32 sa = (bk == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
            mma::mma_mx8(acc[mi][0], a_buf[mi & 1u], b0, sa, sb0);
            mma::mma_mx8(acc[mi][1], a_buf[mi & 1u], b1, sa, sb1);
        }
    }
}

#else

template <u32 BM, u32 WM, u32 BN_W = 128u, u32 SW_W = 28u>
TESSERA_FN void mk_mma_f16_fast(
    const u32 (&sx)[BM][34],
    const float (&sxs)[BM][2],
    const u32 (&sw)[BN_W][SW_W],
    const u8 (&w_ph)[BN_W],
    u32 nb,
    u32 n_base,
    u32 g,
    u32 t,
    float (&acc)[WM][2][4]) {
    for (u32 bk = 0u; bk < nb; bk++) {
        u32 xk = bk << 4u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 rn = n_base + (ni << 3u) + g;
            const u8* swb = reinterpret_cast<const u8*>(sw[rn]);
            u32 qb = u32(w_ph[rn]) + bk * 33u + 1u + (t << 1u);
            u32 b0[2] = {
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb)),
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 8u)),
            };
            u32 b1[2] = {
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 16u)),
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 24u)),
            };
            u32 rn0 = n_base + (ni << 3u) + (t << 1u);
            u32 rn1 = rn0 + 1u;
            float sb0 = lu_e8m0(reinterpret_cast<const u8*>(sw[rn0])[u32(w_ph[rn0]) + bk * 33u]);
            float sb1 = lu_e8m0(reinterpret_cast<const u8*>(sw[rn1])[u32(w_ph[rn1]) + bk * 33u]);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                u32 rm0 = (mi << 4u) + g;
                u32 rm1 = rm0 + 8u;
                u32 a0[4] = {
                    sx[rm0][xk + t], sx[rm1][xk + t],
                    sx[rm0][xk + t + 4u], sx[rm1][xk + t + 4u],
                };
                u32 a1[4] = {
                    sx[rm0][xk + 8u + t], sx[rm1][xk + 8u + t],
                    sx[rm0][xk + 12u + t], sx[rm1][xk + 12u + t],
                };
                float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma::mma_m16n8k16(p, a0, b0);
                mma::mma_m16n8k16(p, a1, b1);
                float sa0 = sxs[rm0][bk];
                float sa1 = sxs[rm1][bk];
                acc[mi][ni][0] += (p[0] * sa0) * sb0;
                acc[mi][ni][1] += (p[1] * sa0) * sb1;
                acc[mi][ni][2] += (p[2] * sa1) * sb0;
                acc[mi][ni][3] += (p[3] * sa1) * sb1;
            }
        }
    }
}

#endif

TESSERA_FN void mk_cp_w_vec(u32* sw_row, u8& w_ph, const u8* w, u32 gr, bool ok, u64 row_bytes,
                            u64 b_off, u64 w_total, u32 bytes, u32 c) {
    u64 base = u64(gr) * row_bytes + b_off;
    u32 ph = u32(base & 15ull);
    if (c == 0u) w_ph = ok ? u8(ph) : 0u;
    if (c >= ((ph + bytes + 15u) >> 4u)) return;
    u64 p = (base & ~15ull) + (u64(c) << 4u);
    if (ok && p + 16ull <= w_total) {
        matmul::cp16(sw_row + (c << 2u), w + p, true);
    } else if (ok && p < w_total) {
        u8* dst = reinterpret_cast<u8*>(sw_row + (c << 2u));
        u32 rem = u32(w_total - p);
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) dst[j] = (j < rem) ? w[p + j] : 0u;
    } else {
        *reinterpret_cast<uint4*>(sw_row + (c << 2u)) = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool HC4>
TESSERA_FN void mk_stage_fast(
    u32 (&sw)[128][28],
    u8 (&w_ph)[128],
    const u8* w,
    u32 n0,
    u32 out_cols,
    u64 row_bytes,
    u64 w_total,
    u32 b0,
    u32 nb,
    u32 tid) {
    u32 bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull;
    auto load_vec = [&](u32 r, u32 c) {
        u32 gr;
        bool ok;
        if constexpr (HC4) {
            u32 gc = n0 + (r & 31u);
            ok = gc < out_cols;
            gr = (r >> 5u) * out_cols + gc;
        } else {
            gr = n0 + r;
            ok = gr < out_cols;
        }
        mk_cp_w_vec(sw[r], w_ph[r], w, gr, ok, row_bytes, b_off, w_total, bytes, c);
    };
    u32 r4 = tid >> 2u;
    u32 c4 = tid & 3u;
    if (nb == 2u || c4 < 3u) {
        load_vec(r4, c4);
        load_vec(r4 + 64u, c4);
    }
    if (nb == 2u) {
        load_vec(tid >> 1u, 4u + (tid & 1u));
    }
    matmul::cp_commit();
}

template <u32 WM, u32 ML_COUNT, u32 OUT_ROWS, u32 OUT_STRIDE>
TESSERA_FN void mk_scatter_acc(
    float (&sm_out)[OUT_ROWS][OUT_STRIDE], const float (&acc)[WM][2][4],
    u32 base_mi, u32 n_base, u32 g, u32 t) {
#pragma unroll
    for (u32 ml = 0u; ml < ML_COUNT; ml++) {
        u32 mi = base_mi + ml;
        u32 r0_s = (ml << 4u) + g;
        u32 r1_s = r0_s + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 c_s = n_base + (ni << 3u) + (t << 1u);
            *reinterpret_cast<float2*>(&sm_out[r0_s][c_s]) =
                make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(&sm_out[r1_s][c_s]) =
                make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

template <u32 HSHIFT, u32 OUT_ROWS, u32 OUT_STRIDE>
TESSERA_FN void mk_hc4_reduce8(
    const float (&sm_out)[OUT_ROWS][OUT_STRIDE], u32 sr, u32 sc, u32 row, u32 col,
    u32 m, u32 out_cols, const u8* hn, bool hn_bf16, u32 flags, u8* out, bool y_bf16) {
    if (row >= m || col >= out_cols) return;
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), s1 = s0;
    u64 hn_row = u64(row) * 4ull * u64(out_cols) + u64(col);
#pragma unroll
    for (u32 h = 0u; h < 4u; h++) {
        float4 lg0 = *reinterpret_cast<const float4*>(&sm_out[sr][(h << HSHIFT) + sc]);
        float4 lg1 = *reinterpret_cast<const float4*>(&sm_out[sr][(h << HSHIFT) + sc + 4u]);
        float4 hv0, hv1;
        mk_ld_cs8(hn, hn_row + u64(h) * u64(out_cols), hn_bf16, hv0, hv1);
        mk_hc4_add4(s0, lg0, hv0, flags);
        mk_hc4_add4(s1, lg1, hv1, flags);
    }
    mk_st_cs8(out, u64(row) * u64(out_cols) + u64(col), y_bf16,
              mk_scale4(s0, 0.25f), mk_scale4(s1, 0.25f));
}

// Swizzled tile origin. False when out of range.
template <u32 BM, u32 N_TILE>
TESSERA_FN bool mk_tile_at(u32 m, u32 out_cols, u32& n0, u32& r0) {
    u32 nb_tiles = (out_cols + N_TILE - 1u) / N_TILE;
    u32 mb_tiles = (m + BM - 1u) / BM;
    if (blockIdx.x >= nb_tiles || blockIdx.y >= mb_tiles) return false;
    u32 bx, by;
    matmul::swizzle(nb_tiles, mb_tiles, blockIdx.x, blockIdx.y, bx, by);
    n0 = bx * N_TILE;
    r0 = by * BM;
    return n0 < out_cols && r0 < m;
}

template <u32 WM>
TESSERA_FN void mk_acc_zero(float (&acc)[WM][2][4]) {
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
}

template <bool HC4, u32 BM>
TESSERA_FN void mk_tc_fast(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ hn,
    u8* __restrict__ out,
    u32 m,
    u32 out_cols,
    u32 k,
    u32 flags) {
    constexpr u32 WM = BM >> 4u;
    constexpr u32 N_TILE = HC4 ? 32u : 128u;
    u32 n0, r0;
    if (!mk_tile_at<BM, N_TILE>(m, out_cols, n0, r0)) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 n_base = warp << 4u;

    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 total_w_rows = HC4 ? (4u * out_cols) : out_cols;
    u64 w_total = u64(total_w_rows) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u;
    bool hn_bf16 = (flags & MK_HN_BF16) != 0u;
    bool y_bf16 = (flags & MK_Y_BF16) != 0u;

    float acc[WM][2][4];
    mk_acc_zero<WM>(acc);

    __shared__ MkFastSmem<BM> sm;
    u32 nchunks = (nblk + 1u) >> 1u;
    u32 st = 0u;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
    mk_stage_fast<HC4>(sm.k.sw[0], sm.k.w_ph[0], w, n0, out_cols, row_bytes, w_total, 0u,
                       min(2u, nblk), tid);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
#if MK_BLACKWELL
    mk_quant_fast<BM>(sm.k.sx[0], sm.k.sxs[0], x, m, r0, k, 0u, min(2u, nblk), x_bf16, tid);
#endif

    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 1u;
        u32 nb = min(2u, nblk - b0);
        bool has_next = (ch + 1u) < nchunks;
        u32 nxt_nb = has_next ? min(2u, nblk - (b0 + 2u)) : 0u;
        if (has_next) {
            mk_stage_fast<HC4>(sm.k.sw[st ^ 1u], sm.k.w_ph[st ^ 1u], w, n0, out_cols, row_bytes,
                               w_total, b0 + 2u, nxt_nb, tid);
        }
#if !MK_BLACKWELL
        mk_quant_tile<BM, 34u, 2u, 256u>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, 0u, nb, x_bf16, tid);
#endif
        if (has_next) matmul::cp_wait1();
        else matmul::cp_wait0();
        prim::block_sync();
#if MK_BLACKWELL
        mk_mma_mx8_fast<BM, WM>(sm.k.sx[st], sm.k.sxs[st], sm.k.sw[st], sm.k.w_ph[st], nb, n_base,
                                lane, acc);
        if (has_next) {
            mk_quant_fast<BM>(sm.k.sx[st ^ 1u], sm.k.sxs[st ^ 1u], x, m, r0, k, b0 + 2u, nxt_nb,
                              x_bf16, tid);
        }
#else
        mk_mma_f16_fast<BM, WM>(sm.k.sx, sm.k.sxs, sm.k.sw[st], sm.k.w_ph[st], nb, n_base, g, t,
                                acc);
#endif
        st ^= 1u;
        if (has_next) prim::block_sync();
    }

    constexpr u32 PASSES = BM >> 6u;
#pragma unroll
    for (u32 pass = 0u; pass < PASSES; pass++) {
        prim::block_sync();
        mk_scatter_acc<WM, 4u>(sm.out, acc, pass << 2u, n_base, g, t);
        prim::block_sync();
        if constexpr (HC4) {
            u32 sr = tid >> 2u, sc = (tid & 3u) << 3u;
            mk_hc4_reduce8<5u>(sm.out, sr, sc, r0 + (pass << 6u) + sr, n0 + sc,
                               m, out_cols, hn, hn_bf16, flags, out, y_bf16);
        } else {
            u32 tr = tid >> 4u;
            u32 sc = (tid & 15u) << 3u;
            u32 col = n0 + sc;
            if (col < out_cols) {
#pragma unroll
                for (u32 p = 0u; p < 4u; p++) {
                    u32 sr = tr + (p << 4u);
                    u32 row = r0 + (pass << 6u) + sr;
                    if (row < m) {
                        float4 v0 = *reinterpret_cast<const float4*>(&sm.out[sr][sc]);
                        float4 v1 = *reinterpret_cast<const float4*>(&sm.out[sr][sc + 4u]);
                        mk_st_cs8(out, u64(row) * u64(out_cols) + u64(col), y_bf16, v0, v1);
                    }
                }
            }
        }
    }
}

#if MK_BLACKWELL

template <u32 BM>
union alignas(16) MkN16Smem {
    struct {
        u32 sx[BM][64];
        u32 sxs[BM][2];
        u32 sw[4][8][76];
        u8 w_ph[4][8];
    } k;
    float out[BM][68];
};

template <u32 BM>
TESSERA_FN void mk_quant_k256(u32 (&sx)[BM][64], u32 (&sxs)[BM][2], const u8* x, u32 m, u32 r0,
                              u32 k, u32 b0, u32 nb, bool x_bf16, u32 tid) {
    u32 r_base = tid >> 4u, bk = (tid >> 1u) & 7u, sub = tid & 1u;
    bool k_ok = bk < nb;
    u32 col = ((b0 + bk) << 5u) + (sub << 4u);
#pragma unroll
    for (u32 it = 0u; it < (BM >> 3u); it++) {
        u32 r = (it << 3u) + r_base;
        bool ok = (r0 + r < m) && k_ok;
        u64 off = u64(r0 + r) * u64(k) + u64(col);
        uint4 q;
        u32 sc;
        if (x_bf16) {
            uint4 h0, h1;
            mk_ld_bf16_16(x, off, ok, h0, h1);
            sc = mk_pack_bf16_16(h0, h1, ok, q);
        } else {
            sc = mk_quant_f32_16(x, off, ok, q);
        }
        *reinterpret_cast<uint4*>(&sx[r][(((bk << 1u) | sub) ^ (r & 7u)) << 2u]) = q;
        u32 s1 = __shfl_xor_sync(0xffffffffu, sc, 2);
        u32 pair = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u);
        u32 pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
        if ((tid & 7u) == 0u) sxs[r][bk >> 2u] = pair | (pair_hi << 16u);
    }
}

TESSERA_FN void mk_ld_w8_k256(const u8* w, u32 row0, u32 n0_half, u32 out_cols, u64 row_bytes,
                              u64 w_total, u32 b0, u32 nb, u32 lane, u64 pol, uint4 (&buf)[5],
                              u8& ph_out) {
    u32 bytes = nb * 33u, rg = lane >> 4u, c = lane & 15u;
    u64 b_off = u64(b0) * 33ull;
    auto ld_one = [&](u32 r, u32 ci) -> uint4 {
        u32 gc = n0_half + r;
        if (gc >= out_cols) return make_uint4(0u, 0u, 0u, 0u);
        u64 base = u64(row0 + gc) * row_bytes + b_off;
        u32 ph = u32(base & 15ull);
        if (ci >= ((ph + bytes + 15u) >> 4u)) return make_uint4(0u, 0u, 0u, 0u);
        return mk_ld_evict4_safe(w, (base & ~15ull) + (u64(ci) << 4u), w_total, pol);
    };
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) buf[p] = ld_one((p << 1u) | rg, c);
    if (lane < 16u) buf[4] = ld_one(lane >> 1u, 16u + (lane & 1u));
    if (lane < 8u) {
        u32 gc = n0_half + lane;
        ph_out = (gc < out_cols) ? u8((u64(row0 + gc) * row_bytes + b_off) & 15ull) : 0u;
    }
}

TESSERA_FN void mk_st_w8_k256(u32 (&sw)[8][76], u8 (&w_ph)[8], const uint4 (&buf)[5], u8 ph_val,
                              u32 lane) {
    u32 rg = lane >> 4u, c = lane & 15u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) *reinterpret_cast<uint4*>(&sw[(p << 1u) | rg][c << 2u]) = buf[p];
    if (lane < 16u) *reinterpret_cast<uint4*>(&sw[lane >> 1u][(16u + (lane & 1u)) << 2u]) = buf[4];
    if (lane < 8u) w_ph[lane] = ph_val;
}

template <u32 BM, u32 WM, u32 NI>
TESSERA_FN void mk_mma_mx8_k256_half(const u32 (&sx)[BM][64], const u32 (&sxs)[BM][2],
                                     const u32 (&sw)[8][76], const u8 (&w_ph)[8], u32 nb, u32 lane,
                                     float (&acc)[WM][2][4]) {
    u32 g = lane >> 2u, t = lane & 3u, la_row = lane & 15u, la_half = lane >> 4u;
    u32 ph = u32(w_ph[g]), sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 bk = 0u; bk < 8u; bk++) {
        if (bk >= nb) break;
        u32 bo = ph + bk * 33u, sb = u32(reinterpret_cast<const u8*>(sw[g])[bo]);
        u32 q = bo + 1u, w = (q >> 2u) + t, sh = (q & 3u) << 3u;
        u32 b[2] = {
            sh ? __funnelshift_r(sw[g][w], sw[g][w + 1u], sh) : sw[g][w],
            sh ? __funnelshift_r(sw[g][w + 4u], sw[g][w + 5u], sh) : sw[g][w + 4u],
        };
        u32 a_buf[2][4], k_col = (bk << 1u) | la_half;
        lu_ldm4(a_buf[0], &sx[la_row][(k_col ^ (la_row & 7u)) << 2u]);
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            if (mi + 1u < WM) {
                u32 mr_n = ((mi + 1u) << 4u) + la_row;
                lu_ldm4(a_buf[(mi + 1u) & 1u], &sx[mr_n][(k_col ^ (mr_n & 7u)) << 2u]);
            }
            u32 sp = sxs[(mi << 4u) + sa_off][bk >> 2u];
            mma::mma_mx8(acc[mi][NI], a_buf[mi & 1u], b, (sp >> ((bk & 3u) << 3u)) & 0xFFu, sb);
        }
    }
}

#else

TESSERA_FN void mk_stage_fast_n16(u32 (&sw)[64][24], u8 (&w_ph)[64], const u8* w, u32 n0,
                                  u32 out_cols, u64 row_bytes, u64 w_total, u32 b0, u32 nb,
                                  u32 tid) {
    u32 bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull;
    auto load_vec = [&](u32 r, u32 c) {
        u32 gc = n0 + (r & 15u), gr = (r >> 4u) * out_cols + gc;
        mk_cp_w_vec(sw[r], w_ph[r], w, gr, gc < out_cols, row_bytes, b_off, w_total, bytes, c);
    };
    u32 r2 = tid >> 1u, c2 = tid & 1u;
    load_vec(r2, c2);
    if (nb == 2u || c2 == 0u) load_vec(r2, c2 + 2u);
    if (nb == 2u) load_vec(r2, c2 + 4u);
    matmul::cp_commit();
}

#endif

// 4-warp narrow-N (16-col) HyperConn-4 Tensor-Core tile for M <= 64.
template <u32 BM>
TESSERA_FN void mk_tc_fast_n16(const u8* __restrict__ x, const u8* __restrict__ w,
                               const u8* __restrict__ hn, u8* __restrict__ out, u32 m,
                               u32 out_cols, u32 k, u32 flags) {
    constexpr u32 WM = BM >> 4u;
    u32 n0, r0;
    if (!mk_tile_at<BM, 16u>(m, out_cols, n0, r0)) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 n_base = warp << 4u, nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(4u * out_cols) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u, hn_bf16 = (flags & MK_HN_BF16) != 0u,
         y_bf16 = (flags & MK_Y_BF16) != 0u;
    float acc[WM][2][4];
    mk_acc_zero<WM>(acc);

#if MK_BLACKWELL
    __shared__ MkN16Smem<BM> sm;
    u32 nchunks = (nblk + 7u) >> 3u, row0 = warp * out_cols;
    u64 pol = lu_evict_pol();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 3u, nb = min(8u, nblk - b0);
        uint4 cur[5], nxt[5];
        u8 cur_ph = 0u, nxt_ph = 0u;
        if (ch == 0u && (flags & MK_EARLY) == 0u) TESSERA_PDL();
        mk_ld_w8_k256(w, row0, n0, out_cols, row_bytes, w_total, b0, nb, lane, pol, cur, cur_ph);
        if (ch == 0u && (flags & MK_EARLY) != 0u) TESSERA_PDL();
        mk_quant_k256<BM>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, nb, x_bf16, tid);
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], cur, cur_ph, lane);
        prim::block_sync();
        mk_ld_w8_k256(w, row0, n0 + 8u, out_cols, row_bytes, w_total, b0, nb, lane, pol, nxt,
                      nxt_ph);
        mk_mma_mx8_k256_half<BM, WM, 0u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        __syncwarp();
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], nxt, nxt_ph, lane);
        __syncwarp();
        mk_mma_mx8_k256_half<BM, WM, 1u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        if (ch + 1u < nchunks) prim::block_sync();
    }
#else
    __shared__ MkFastSmem<BM, 64u, 24u, BM> sm;
    u32 nchunks = (nblk + 1u) >> 1u, st = 0u;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
    mk_stage_fast_n16(sm.k.sw[0], sm.k.w_ph[0], w, n0, out_cols, row_bytes, w_total, 0u,
                      min(2u, nblk), tid);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 1u, nb = min(2u, nblk - b0);
        bool has_next = (ch + 1u) < nchunks;
        if (has_next) {
            mk_stage_fast_n16(sm.k.sw[st ^ 1u], sm.k.w_ph[st ^ 1u], w, n0, out_cols, row_bytes,
                              w_total, b0 + 2u, min(2u, nblk - (b0 + 2u)), tid);
        }
        mk_quant_tile<BM, 34u, 2u, 128u>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, 0u, nb, x_bf16, tid);
        if (has_next) matmul::cp_wait1();
        else matmul::cp_wait0();
        prim::block_sync();
        mk_mma_f16_fast<BM, WM, 64u, 24u>(sm.k.sx, sm.k.sxs, sm.k.sw[st], sm.k.w_ph[st], nb,
                                          n_base, g, t, acc);
        st ^= 1u;
        if (has_next) prim::block_sync();
    }
#endif

    prim::block_sync();
    mk_scatter_acc<WM, WM>(sm.out, acc, 0u, n_base, g, t);
    prim::block_sync();

    if constexpr (BM == 64u) {
        u32 sr = tid >> 1u, sc = (tid & 1u) << 3u;
        mk_hc4_reduce8<4u>(sm.out, sr, sc, r0 + sr, n0 + sc,
                           m, out_cols, hn, hn_bf16, flags, out, y_bf16);
    } else {
        u32 sr = tid >> 2u, sc = (tid & 3u) << 2u, col = n0 + sc, row = r0 + sr;
        if (sr < BM && row < m && col < out_cols) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u64 hn_row = u64(row) * 4ull * u64(out_cols) + u64(col);
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                float4 lg = *reinterpret_cast<const float4*>(&sm.out[sr][(h << 4u) + sc]);
                float4 hv = mk_ld_cs4(hn, hn_row + u64(h) * u64(out_cols), hn_bf16);
                mk_hc4_add4(s0, lg, hv, flags);
            }
            mk_st_cs4(out, u64(row) * u64(out_cols) + u64(col), y_bf16, mk_scale4(s0, 0.25f));
        }
    }
}

}  // namespace

#endif
