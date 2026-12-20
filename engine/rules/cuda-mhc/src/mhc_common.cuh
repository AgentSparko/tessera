// Shared 4-stream mHC CUDA device helpers.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>

#ifndef TESSERA_MHC_COMMON_CUH
#define TESSERA_MHC_COMMON_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
TESSERA_FN float mhc_load_f(const void* p, u64 idx, u32 bf16) {
    return (bf16 != 0u) ? __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u)
                        : static_cast<const float*>(p)[idx];
}
TESSERA_FN void mhc_store_f(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN float4 mhc_u2_f4(u32 a, u32 b) {
    return make_float4(__uint_as_float(a << 16u), __uint_as_float(a & 0xFFFF0000u), __uint_as_float(b << 16u), __uint_as_float(b & 0xFFFF0000u));
}
TESSERA_FN uint2 mhc_f4_u2(float4 v) { return make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w)); }
TESSERA_FN float4 mhc_load4(const void* p, u64 idx, u32 bf16) {
    if (bf16 == 0u) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
    uint2 v = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
    return mhc_u2_f4(v.x, v.y);
}
TESSERA_FN uint4 mhc_ld_u4(const void* p) {
#if defined(MHC_STREAM)
    return __ldcs(reinterpret_cast<const uint4*>(p));
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
TESSERA_FN void mhc_st_keep(void* p, uint4 v) {
#if defined(MHC_STREAM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
TESSERA_FN void mhc_st_keep_pol(void* p, uint4 v, u64 pol) {
#if defined(MHC_STREAM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
TESSERA_FN void mhc_st_u4(void* p, uint4 v) {
#if defined(MHC_STREAM)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
TESSERA_FN float4 mhc_ld_s4(const void* p, u64 idx, u32 bf16) {
#if defined(MHC_STREAM)
    if (bf16 == 0u) return __ldcs(reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx));
    uint2 v = __ldcs(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx));
    return mhc_u2_f4(v.x, v.y);
#else
    return mhc_load4(p, idx, bf16);
#endif
}
TESSERA_FN void mhc_store4(void* p, u64 idx, float4 v, u32 bf16) {
    if (bf16 != 0u) *reinterpret_cast<uint2*>(static_cast<u16*>(p) + idx) = mhc_f4_u2(v);
    else *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = v;
}
TESSERA_FN float mhc_sig(float z) { return 1.0f / (1.0f + __expf(-z)); }
TESSERA_FN float4 mhc_lin4(float4 h0, float4 h1, float4 h2, float4 h3, float p0, float p1, float p2, float p3) {
    return make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))), fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                       fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))), fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
}
TESSERA_FN float4 mhc_mix4(const void* hyper, u64 hb, u64 dim, u32 h_b, float p0, float p1, float p2, float p3) {
    return mhc_lin4(mhc_load4(hyper, hb, h_b), mhc_load4(hyper, hb + dim, h_b), mhc_load4(hyper, hb + 2ull * dim, h_b), mhc_load4(hyper, hb + 3ull * dim, h_b), p0, p1, p2, p3);
}
template <bool StreamSt, bool PreMix = false, bool HasPol = false>
TESSERA_FN float mhc_mix8(
    const u16* hp, const u16* yp, u16* op, u64 dim, const float* sc, const float* sp,
    u32* sx_slot, u32 sx_stride, const float* sp_pre = nullptr, u16* opp = nullptr, u64 keep_pol = 0ull) {
    uint4 yu = mhc_ld_u4(yp);
    uint4 h0 = mhc_ld_u4(hp), h1 = mhc_ld_u4(hp + dim);
    uint4 h2 = mhc_ld_u4(hp + 2ull * dim), h3 = mhc_ld_u4(hp + 3ull * dim);
    float4 yl = mhc_u2_f4(yu.x, yu.y), yh = mhc_u2_f4(yu.z, yu.w);
    float4 h0l = mhc_u2_f4(h0.x, h0.y), h1l = mhc_u2_f4(h1.x, h1.y);
    float4 h2l = mhc_u2_f4(h2.x, h2.y), h3l = mhc_u2_f4(h3.x, h3.y);
    float4 h0h = mhc_u2_f4(h0.z, h0.w), h1h = mhc_u2_f4(h1.z, h1.w);
    float4 h2h = mhc_u2_f4(h2.z, h2.w), h3h = mhc_u2_f4(h3.z, h3.w);
    float4 pl = make_float4(0.0f, 0.0f, 0.0f, 0.0f), ph = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float pi = sp[s], c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
        float4 ol = mhc_lin4(h0l, h1l, h2l, h3l, c0, c1, c2, c3);
        ol = make_float4(fmaf(pi, yl.x, ol.x), fmaf(pi, yl.y, ol.y), fmaf(pi, yl.z, ol.z), fmaf(pi, yl.w, ol.w));
        float4 oh = mhc_lin4(h0h, h1h, h2h, h3h, c0, c1, c2, c3);
        oh = make_float4(fmaf(pi, yh.x, oh.x), fmaf(pi, yh.y, oh.y), fmaf(pi, yh.z, oh.z), fmaf(pi, yh.w, oh.w));
        uint2 lo = mhc_f4_u2(ol), hi = mhc_f4_u2(oh);
        uint4 ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
        u16* dst = op + u64(s) * dim;
        if (StreamSt) mhc_st_u4(dst, ov);
        else *reinterpret_cast<uint4*>(dst) = ov;
        if (sx_slot != nullptr) *reinterpret_cast<uint4*>(sx_slot + s * sx_stride) = ov;
        if constexpr (PreMix) {
            float pw = sp_pre[s];
            float4 ml = mhc_u2_f4(lo.x, lo.y), mh = mhc_u2_f4(hi.x, hi.y);
            pl = make_float4(fmaf(pw, ml.x, pl.x), fmaf(pw, ml.y, pl.y), fmaf(pw, ml.z, pl.z), fmaf(pw, ml.w, pl.w));
            ph = make_float4(fmaf(pw, mh.x, ph.x), fmaf(pw, mh.y, ph.y), fmaf(pw, mh.z, ph.z), fmaf(pw, mh.w, ph.w));
        }
    }
    if constexpr (PreMix) {
        uint2 plo = mhc_f4_u2(pl), phi = mhc_f4_u2(ph);
        if constexpr (HasPol) mhc_st_keep_pol(opp, make_uint4(plo.x, plo.y, phi.x, phi.y), keep_pol);
        else mhc_st_keep(opp, make_uint4(plo.x, plo.y, phi.x, phi.y));
        return fmaf(pl.x, pl.x, fmaf(pl.y, pl.y, fmaf(pl.z, pl.z, fmaf(pl.w, pl.w,
               fmaf(ph.x, ph.x, fmaf(ph.y, ph.y, fmaf(ph.z, ph.z, ph.w * ph.w)))))));
    }
    return 0.0f;
}
TESSERA_FN float mhc_sinkhorn_16(float v, u32 iters, float eps) {
    float mx = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1u)); mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u));
    float e = __expf(v - mx);
    float s = e + __shfl_xor_sync(0xFFFFFFFFu, e, 1u); s += __shfl_xor_sync(0xFFFFFFFFu, s, 2u); v = (e / s) + eps;
    float cs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u); cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8u); v /= (cs + eps);
    for (u32 it = 1u; it < iters; it++) {
        float rs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 1u); rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2u); v /= (rs + eps);
        float cs2 = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u); cs2 += __shfl_xor_sync(0xFFFFFFFFu, cs2, 8u); v /= (cs2 + eps);
    }
    return v;
}
TESSERA_FN float mhc_block_rsqrt(float ss, u32 tid, u32 dim, float eps, float* sm) {
    for (u32 o = 16u; o > 0u; o >>= 1u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = ss;
    __syncthreads();
    if (tid < 16u) {
        float v = sm[tid]; v += __shfl_xor_sync(0xFFFFu, v, 8u); v += __shfl_xor_sync(0xFFFFu, v, 4u);
        v += __shfl_xor_sync(0xFFFFu, v, 2u); v += __shfl_xor_sync(0xFFFFu, v, 1u);
        if (tid == 0u) sm[0] = rsqrtf(v / float(dim) + eps);
    }
    __syncthreads();
    return sm[0];
}
TESSERA_FN void mhc_store_norm4(void* out, const void* gain, u64 row_o, u64 off, float4 v, float inv, u32 g_b, u32 o_b) {
    float4 g = mhc_load4(gain, off, g_b);
    mhc_store4(out, row_o + off, make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w), o_b);
}
TESSERA_FN void mhc_rms_epilogue(
    const float (&acc)[3][4], float sq_lo, float sq_hi, u32 k, float eps,
    u32 gr_lo, u32 gr_hi, u32 rows, u32 tg,
    const void* scale, const void* base, void* out, u32 sc_b, u32 bs_b, u32 ob) {
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1u);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2u);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1u);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2u);
    float inv_lo = rsqrtf(sq_lo / float(k) + eps);
    float inv_hi = rsqrtf(sq_hi / float(k) + eps);
#pragma unroll
    for (u32 nt = 0u; nt < 3u; nt++) {
        u32 c0 = nt * 8u + (tg << 1u), c1 = c0 + 1u;
        u32 si = (c0 < 4u) ? 0u : ((c0 < 8u) ? 1u : 2u);
        float sv = mhc_load_f(scale, u64(si), sc_b);
        float b0 = mhc_load_f(base, u64(c0), bs_b);
        float b1 = mhc_load_f(base, u64(c1), bs_b);
        if (gr_lo < rows) {
            mhc_store_f(out, u64(gr_lo) * 24ull + u64(c0), fmaf(acc[nt][0] * inv_lo, sv, b0), ob);
            mhc_store_f(out, u64(gr_lo) * 24ull + u64(c1), fmaf(acc[nt][1] * inv_lo, sv, b1), ob);
        }
        if (gr_hi < rows) {
            mhc_store_f(out, u64(gr_hi) * 24ull + u64(c0), fmaf(acc[nt][2] * inv_hi, sv, b0), ob);
            mhc_store_f(out, u64(gr_hi) * 24ull + u64(c1), fmaf(acc[nt][3] * inv_hi, sv, b1), ob);
        }
    }
}
template <u32 Rows, u32 Pitch = 36u>
TESSERA_FN void mhc_rms_mma_k64(
    const u32 (&sx)[Rows][Pitch], const u32 (&sw)[24][Pitch], u32 r_lo, u32 r_hi, u32 g, u32 tg,
    float (&acc)[3][4], float& sq_lo, float& sq_hi, u32 swz = 0u) {
#pragma unroll
    for (u32 k16 = 0u; k16 < 4u; k16++) {
        u32 ku = k16 << 3u;
        u32 c0 = (ku + tg) ^ swz, c1 = (ku + tg + 4u) ^ swz;
        u32 a[4] = { sx[r_lo][c0], sx[r_hi][c0], sx[r_lo][c1], sx[r_hi][c1] };
        float4 flo = mhc_u2_f4(a[0], a[2]), fhi = mhc_u2_f4(a[1], a[3]);
        sq_lo = fmaf(flo.x, flo.x, fmaf(flo.y, flo.y, fmaf(flo.z, flo.z, fmaf(flo.w, flo.w, sq_lo))));
        sq_hi = fmaf(fhi.x, fhi.x, fmaf(fhi.y, fhi.y, fmaf(fhi.z, fhi.z, fmaf(fhi.w, fhi.w, sq_hi))));
#pragma unroll
        for (u32 nt = 0u; nt < 3u; nt++) {
            u32 b[2] = { sw[nt * 8u + g][c0], sw[nt * 8u + g][c1] };
            mma::mma_staged_m16n8k16(acc[nt], a, b);
        }
    }
}
TESSERA_FN void pr_norm_write(u16* p, uint4 vu, float4 gl, float4 gh, float inv) {
    float4 vl = mhc_u2_f4(vu.x, vu.y), vh = mhc_u2_f4(vu.z, vu.w);
    uint2 lo = mhc_f4_u2(make_float4(vl.x * inv * gl.x, vl.y * inv * gl.y, vl.z * inv * gl.z, vl.w * inv * gl.w));
    uint2 hi = mhc_f4_u2(make_float4(vh.x * inv * gh.x, vh.y * inv * gh.y, vh.z * inv * gh.z, vh.w * inv * gh.w));
    mhc_st_u4(p, make_uint4(lo.x, lo.y, hi.x, hi.y));
}
TESSERA_FN void pr_load_gain8(const void* pre_gain, u32 col, u32 pre_gb, float4& gl, float4& gh) {
    if (pre_gb != 0u) {
        uint4 gu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(pre_gain) + col);
        gl = mhc_u2_f4(gu.x, gu.y); gh = mhc_u2_f4(gu.z, gu.w);
    } else {
        gl = mhc_load4(pre_gain, u64(col), 0u);
        gh = mhc_load4(pre_gain, u64(col + 4u), 0u);
    }
}
TESSERA_FN void pr_stash_warp_acc(float* rb, u32 lane, const float (&acc)[3][4], float sq_lo, float sq_hi) {
#pragma unroll
    for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) rb[(nt * 4u + j) * 32u + lane] = acc[nt][j];
    rb[12u * 32u + lane] = sq_lo;
    rb[13u * 32u + lane] = sq_hi;
}
TESSERA_FN void pr_add_warp_acc(const float* rw, u32 lane, float (&acc)[3][4], float& sq_lo, float& sq_hi) {
#pragma unroll
    for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) acc[nt][j] += rw[(nt * 4u + j) * 32u + lane];
    sq_lo += rw[12u * 32u + lane];
    sq_hi += rw[13u * 32u + lane];
}
template <u32 R>
TESSERA_FN void pr_init_pre_sm(
    const void* pre_sc, u32 r0, u32 rows, u32 pre_stride, float pre_hc_eps, u32 pre_b, u32 tid,
    float (&sm_pre)[R][4]) {
    u32 rl = tid >> 2u, pi = tid & 3u, gr = r0 + rl;
    if (rl < R) {
        float pv = (gr < rows) ? mhc_load_f(pre_sc, u64(gr) * u64(pre_stride) + pi, pre_b) : 0.0f;
        sm_pre[rl][pi] = mhc_sig(pv) + pre_hc_eps;
    }
}
template <u32 R = 32u, u32 THREADS = 128u>
TESSERA_FN void pr_init_tables(
    const void* post, const void* comb_t, u32 r0, u32 rows, float scale_post, u32 fused,
    u32 sh_iters, float sh_eps, u32 sh_stride, u32 sh_off, u32 pb, u32 cb, u32 tid,
    float (&sm_c)[R][16], float (&sm_p)[R][4]) {
    constexpr u32 G = THREADS >> 4u;
    u32 gid = tid >> 4u, local = tid & 15u;
    for (u32 it = 0u; it < (R / G); it++) {
        u32 rl = it * G + gid, gr = r0 + rl;
        if (sh_iters > 0u) {
            float v = (gr < rows) ? mhc_load_f(comb_t, u64(gr) * u64(sh_stride) + u64(sh_off) + local, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, sh_iters, sh_eps);
            sm_c[rl][(local & 3u) * 4u + (local >> 2u)] = v;
        } else {
            sm_c[rl][local] = (gr < rows) ? mhc_load_f(comb_t, u64(gr) * 16ull + local, cb) : 0.0f;
        }
    }
    u32 rl = tid >> 2u, pi = tid & 3u, gr = r0 + rl;
    if (rl < R) {
        u64 p_base = (fused != 0u) ? (u64(gr) * 24ull + 4ull) : (u64(gr) * 4ull);
        float pv = (gr < rows) ? mhc_load_f(post, p_base + pi, pb) : 0.0f;
        sm_p[rl][pi] = (fused != 0u) ? (scale_post * mhc_sig(pv)) : pv;
    }
}
}  // namespace

#endif
#endif
