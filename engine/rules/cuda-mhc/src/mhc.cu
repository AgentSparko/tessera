// Fused 4-stream mHC CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if !defined(MHC_SINKHORN_THREADS)
#define MHC_SINKHORN_THREADS 128u
#define MHC_MIX_THREADS 256u
#define MHC_POST_THREADS 64u
#define MHC_PRE_THREADS 512u
#endif
#if !defined(MHC_FAST_PRE)
#define MHC_FAST_PRE 1
#endif
#if !defined(MHC_PRE_SLOTS)
#define MHC_PRE_SLOTS 2u
#endif

#if defined(MHC_SINKHORN_MIN_BLOCKS)
#define MHC_SINKHORN_BOUNDS __launch_bounds__(MHC_SINKHORN_THREADS, MHC_SINKHORN_MIN_BLOCKS)
#else
#define MHC_SINKHORN_BOUNDS __launch_bounds__(MHC_SINKHORN_THREADS)
#endif
#if defined(MHC_MIX_MIN_BLOCKS)
#define MHC_MIX_BOUNDS __launch_bounds__(MHC_MIX_THREADS, MHC_MIX_MIN_BLOCKS)
#define MHC_POST_BOUNDS __launch_bounds__(MHC_POST_THREADS, MHC_MIX_MIN_BLOCKS)
#if MHC_PRE_SLOTS > 1
#define MHC_PRE_BOUNDS __launch_bounds__(MHC_PRE_THREADS, (MHC_MIX_MIN_BLOCKS > 2 ? 2 : MHC_MIX_MIN_BLOCKS))
#else
#define MHC_PRE_BOUNDS __launch_bounds__(MHC_PRE_THREADS, (MHC_MIX_MIN_BLOCKS > 3 ? 3 : MHC_MIX_MIN_BLOCKS))
#endif
#else
#define MHC_MIX_BOUNDS __launch_bounds__(MHC_MIX_THREADS)
#define MHC_POST_BOUNDS __launch_bounds__(MHC_POST_THREADS)
#define MHC_PRE_BOUNDS __launch_bounds__(MHC_PRE_THREADS)
#endif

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
template <bool StreamSt, bool PreMix = false>
TESSERA_FN float mhc_mix8(
    const u16* hp, const u16* yp, u16* op, u64 dim, const float* sc, const float* sp,
    u32* sx_slot, u32 sx_stride, const float* sp_pre = nullptr, u16* opp = nullptr) {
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
        mhc_st_keep(opp, make_uint4(plo.x, plo.y, phi.x, phi.y));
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

}  // namespace

// 16 lanes per row, optional strided slice.
extern "C" __global__ MHC_SINKHORN_BOUNDS void tessera_mhc_sinkhorn(
    const void* src, void* dst, u32 rows, u32 iters, float eps, u32 stride, u32 off, u32 mask) {
    TESSERA_PDL();
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 8u + (tid >> 4u);
    u32 local = tid & 15u, r = local >> 2u, c = local & 3u;
    u32 in_b = mask & 1u, out_b = (mask >> 1u) & 1u;
    float v = (row < rows) ? mhc_load_f(src, u64(row) * u64(stride) + u64(off) + local, in_b) : 0.0f;
    v = mhc_sinkhorn_16(v, iters, eps);
    if (row < rows) mhc_store_f(dst, u64(row) * 16ull + u64(c * 4u + r), v, out_b);
}

// Vectorized 4-stream post-mix with fused sigmoid and Sinkhorn.
extern "C" __global__ MHC_POST_BOUNDS void tessera_mhc_post_mix(
    const void* hyper, const void* y, const void* post, const void* comb_t, void* out,
    u32 rows, u32 dim, float scale, u32 fused, u32 sh_iters, float sh_eps, u32 sh_stride,
    u32 sh_off, u32 mask) {
    TESSERA_PDL();
    __shared__ float sm_c[16], sm_p[4];
    u32 tid = threadIdx.x;
    u32 hb_f = mask & 1u, yb = (mask >> 1u) & 1u, pb = (mask >> 2u) & 1u, cb = (mask >> 3u) & 1u, ob = (mask >> 4u) & 1u;
    bool vec8 = (hb_f & yb & ob) != 0u && (dim & 7u) == 0u;
    u32 cnt = vec8 ? (dim >> 3u) : (dim >> 2u);
    u32 bpr = (cnt + 63u) >> 6u;
    u32 row = blockIdx.x / bpr, blk = blockIdx.x - row * bpr;
    if (row >= rows) return;

    if (tid < 32u) {
        if (sh_iters > 0u) {
            float v = (tid < 16u) ? mhc_load_f(comb_t, u64(row) * u64(sh_stride) + u64(sh_off) + tid, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, sh_iters, sh_eps);
            if (tid < 16u) sm_c[(tid & 3u) * 4u + (tid >> 2u)] = v;
        } else if (tid < 16u) {
            sm_c[tid] = mhc_load_f(comb_t, u64(row) * 16ull + tid, cb);
        }
        if (tid >= 16u && tid < 20u) {
            u32 pi = tid - 16u;
            u64 p_base = (fused != 0u) ? (u64(row) * 24ull + 4ull) : (u64(row) * 4ull);
            float pv = mhc_load_f(post, p_base + pi, pb);
            sm_p[pi] = (fused != 0u) ? (scale * mhc_sig(pv)) : pv;
        }
    }
    __syncthreads();

    u32 j = blk * 64u + tid;
    if (j >= cnt) return;
    if (vec8) {
        u32 d8 = j << 3u;
        const u16* hp = static_cast<const u16*>(hyper) + u64(row) * 4ull * u64(dim) + u64(d8);
        const u16* yp = static_cast<const u16*>(y) + u64(row) * u64(dim) + u64(d8);
        u16* op = static_cast<u16*>(out) + u64(row) * 4ull * u64(dim) + u64(d8);
        mhc_mix8<false>(hp, yp, op, u64(dim), sm_c, sm_p, nullptr, 0u);
    } else {
        u32 d4 = j << 2u;
        float4 yv = mhc_ld_s4(y, u64(row) * u64(dim) + u64(d4), yb);
        u64 hb = u64(row) * 4ull * u64(dim) + u64(d4);
        float4 h0 = mhc_ld_s4(hyper, hb + 0ull * u64(dim), hb_f), h1 = mhc_ld_s4(hyper, hb + 1ull * u64(dim), hb_f);
        float4 h2 = mhc_ld_s4(hyper, hb + 2ull * u64(dim), hb_f), h3 = mhc_ld_s4(hyper, hb + 3ull * u64(dim), hb_f);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float pi = sm_p[i];
            float4 o = mhc_lin4(h0, h1, h2, h3, sm_c[i * 4u], sm_c[i * 4u + 1u], sm_c[i * 4u + 2u], sm_c[i * 4u + 3u]);
            o = make_float4(fmaf(pi, yv.x, o.x), fmaf(pi, yv.y, o.y), fmaf(pi, yv.z, o.z), fmaf(pi, yv.w, o.w));
            mhc_store4(out, hb + u64(i) * u64(dim), o, ob);
        }
    }
}

// Fused mHC projection scale and bias kernel.
extern "C" __global__ MHC_MIX_BOUNDS void tessera_mhc_scale_bias(
    const void* proj, const void* scale, const void* base, void* out, u32 rows, u32 mask) {
    TESSERA_PDL();
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    if (idx >= u64(rows) * 24ull) return;
    u32 col = u32(idx % 24ull), si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float v = fmaf(mhc_load_f(proj, idx, mask & 1u), mhc_load_f(scale, u64(si), (mask >> 1u) & 1u),
                   mhc_load_f(base, u64(col), (mask >> 2u) & 1u));
    mhc_store_f(out, idx, v, (mask >> 3u) & 1u);
}

// Fused mHC pre-mix with sigmoid and shift.
extern "C" __global__ MHC_MIX_BOUNDS void tessera_mhc_pre_mix(
    const void* hyper, const void* scaled, void* out, u32 rows, u32 dim, float hc_eps, u32 stride, u32 mask) {
    TESSERA_PDL();
    u32 hb = mask & 1u, sb_f = (mask >> 1u) & 1u, ob = (mask >> 3u) & 1u;
#if MHC_FAST_PRE
    if ((hb & ob) != 0u && (dim & 7u) == 0u) {
        u32 d8_cnt = dim >> 3u;
        u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
        if (idx >= u64(rows) * u64(d8_cnt)) return;
        u32 row = u32(idx / d8_cnt), d8 = u32(idx - u64(row) * d8_cnt) << 3u;
        u64 sb = u64(row) * u64(stride);
        float p0 = mhc_sig(mhc_load_f(scaled, sb + 0u, sb_f)) + hc_eps;
        float p1 = mhc_sig(mhc_load_f(scaled, sb + 1u, sb_f)) + hc_eps;
        float p2 = mhc_sig(mhc_load_f(scaled, sb + 2u, sb_f)) + hc_eps;
        float p3 = mhc_sig(mhc_load_f(scaled, sb + 3u, sb_f)) + hc_eps;
        const u16* hp = static_cast<const u16*>(hyper) + u64(row) * 4ull * u64(dim) + u64(d8);
        uint4 h0 = mhc_ld_u4(hp), h1 = mhc_ld_u4(hp + dim);
        uint4 h2 = mhc_ld_u4(hp + 2ull * dim), h3 = mhc_ld_u4(hp + 3ull * dim);
        float4 vl = mhc_lin4(mhc_u2_f4(h0.x, h0.y), mhc_u2_f4(h1.x, h1.y), mhc_u2_f4(h2.x, h2.y), mhc_u2_f4(h3.x, h3.y), p0, p1, p2, p3);
        float4 vh = mhc_lin4(mhc_u2_f4(h0.z, h0.w), mhc_u2_f4(h1.z, h1.w), mhc_u2_f4(h2.z, h2.w), mhc_u2_f4(h3.z, h3.w), p0, p1, p2, p3);
        uint2 lo = mhc_f4_u2(vl), hi = mhc_f4_u2(vh);
        *reinterpret_cast<uint4*>(static_cast<u16*>(out) + u64(row) * u64(dim) + u64(d8)) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        return;
    }
#endif
    u32 d4_cnt = dim >> 2u;
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    if (idx >= u64(rows) * u64(d4_cnt)) return;
    u32 row = u32(idx / d4_cnt), d4 = u32(idx - u64(row) * d4_cnt) << 2u;
    u64 sb = u64(row) * u64(stride);
    float p0 = mhc_sig(mhc_load_f(scaled, sb + 0u, sb_f)) + hc_eps, p1 = mhc_sig(mhc_load_f(scaled, sb + 1u, sb_f)) + hc_eps;
    float p2 = mhc_sig(mhc_load_f(scaled, sb + 2u, sb_f)) + hc_eps, p3 = mhc_sig(mhc_load_f(scaled, sb + 3u, sb_f)) + hc_eps;
    float4 v = mhc_mix4(hyper, u64(row) * 4ull * u64(dim) + u64(d4), u64(dim), hb, p0, p1, p2, p3);
    mhc_store4(out, u64(row) * u64(dim) + u64(d4), v, ob);
}

// 512-thread fused mHC pre-mix and weighted RMS norm.
extern "C" __global__ MHC_PRE_BOUNDS void tessera_mhc_pre_norm(
    const void* hyper, const void* scaled, const void* gain, void* out,
    u32 rows, u32 dim, float hc_eps, float norm_eps, u32 stride, u32 mask) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, d4_cnt = dim >> 2u;
    u32 hb = mask & 1u, sb_f = (mask >> 1u) & 1u, gb = (mask >> 2u) & 1u, ob = (mask >> 3u) & 1u;
    u64 sb = u64(row) * u64(stride), row_h = u64(row) * 4ull * u64(dim), row_o = u64(row) * u64(dim);
    __shared__ float sm[16], sp[4];
    if (tid < 4u) sp[tid] = mhc_sig(mhc_load_f(scaled, sb + tid, sb_f)) + hc_eps;
    __syncthreads();
    float ss = 0.0f;

    if ((hb & gb & ob) != 0u && (dim & 7u) == 0u && dim <= MHC_PRE_SLOTS * 4096u) {
        float4 vl[MHC_PRE_SLOTS], vh[MHC_PRE_SLOTS];
#pragma unroll
        for (u32 s = 0u; s < MHC_PRE_SLOTS; s++) {
            u32 off = (s << 12u) + (tid << 3u);
            if (off < dim) {
                const u16* hp = static_cast<const u16*>(hyper) + row_h + u64(off);
                uint4 h0 = mhc_ld_u4(hp), h1 = mhc_ld_u4(hp + dim);
                uint4 h2 = mhc_ld_u4(hp + 2ull * dim), h3 = mhc_ld_u4(hp + 3ull * dim);
                vl[s] = mhc_lin4(mhc_u2_f4(h0.x, h0.y), mhc_u2_f4(h1.x, h1.y), mhc_u2_f4(h2.x, h2.y), mhc_u2_f4(h3.x, h3.y), sp[0], sp[1], sp[2], sp[3]);
                vh[s] = mhc_lin4(mhc_u2_f4(h0.z, h0.w), mhc_u2_f4(h1.z, h1.w), mhc_u2_f4(h2.z, h2.w), mhc_u2_f4(h3.z, h3.w), sp[0], sp[1], sp[2], sp[3]);
                ss = fmaf(vl[s].x, vl[s].x, fmaf(vl[s].y, vl[s].y, fmaf(vl[s].z, vl[s].z, fmaf(vl[s].w, vl[s].w, ss))));
                ss = fmaf(vh[s].x, vh[s].x, fmaf(vh[s].y, vh[s].y, fmaf(vh[s].z, vh[s].z, fmaf(vh[s].w, vh[s].w, ss))));
            }
        }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
#pragma unroll
        for (u32 s = 0u; s < MHC_PRE_SLOTS; s++) {
            u32 off = (s << 12u) + (tid << 3u);
            if (off < dim) {
                uint4 gu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(gain) + off);
                float4 gl = mhc_u2_f4(gu.x, gu.y), gh = mhc_u2_f4(gu.z, gu.w);
                uint2 lo = mhc_f4_u2(make_float4(vl[s].x*inv*gl.x, vl[s].y*inv*gl.y, vl[s].z*inv*gl.z, vl[s].w*inv*gl.w));
                uint2 hi = mhc_f4_u2(make_float4(vh[s].x*inv*gh.x, vh[s].y*inv*gh.y, vh[s].z*inv*gh.z, vh[s].w*inv*gh.w));
                *reinterpret_cast<uint4*>(static_cast<u16*>(out) + row_o + off) = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    } else if (d4_cnt <= MHC_PRE_SLOTS * 1024u) {
        constexpr u32 F4_SLOTS = MHC_PRE_SLOTS * 2u;
        float4 c[F4_SLOTS];
#pragma unroll
        for (u32 s = 0u; s < F4_SLOTS; s++) {
            u32 j = tid + (s << 9u);
            if (j < d4_cnt) {
                c[s] = mhc_mix4(hyper, row_h + u64(j << 2u), u64(dim), hb, sp[0], sp[1], sp[2], sp[3]);
                ss = fmaf(c[s].x, c[s].x, fmaf(c[s].y, c[s].y, fmaf(c[s].z, c[s].z, fmaf(c[s].w, c[s].w, ss))));
            }
        }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
#pragma unroll
        for (u32 s = 0u; s < F4_SLOTS; s++) {
            u32 j = tid + (s << 9u);
            if (j < d4_cnt) mhc_store_norm4(out, gain, row_o, u64(j << 2u), c[s], inv, gb, ob);
        }
    } else {
        for (u32 j = tid; j < d4_cnt; j += 512u) {
            float4 v = mhc_mix4(hyper, row_h + u64(j << 2u), u64(dim), hb, sp[0], sp[1], sp[2], sp[3]);
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
        for (u32 j = tid; j < d4_cnt; j += 512u) {
            u64 off = u64(j << 2u);
            mhc_store_norm4(out, gain, row_o, off, mhc_mix4(hyper, row_h + off, u64(dim), hb, sp[0], sp[1], sp[2], sp[3]), inv, gb, ob);
        }
    }
}

template <u32 RB>
static __device__ __forceinline__ void mhc_rms_proj_accum(
    const void* x, const void* w, u32 r0, u32 rows, u32 col, u32 k, u32 c0, u32 c1,
    u32 xb, u32 wb, float (&sm_d)[16][8], float (&sm_s)[16][8]) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u64 w_base = u64(col) * u64(k);
    float dot[RB], sq[RB];
#pragma unroll
    for (u32 j = 0u; j < RB; j++) { dot[j] = 0.0f; sq[j] = 0.0f; }
    for (u32 idx = c0 + tid; idx < c1; idx += 256u) {
        u32 i = idx << 3u;
        float4 w0, w1;
        if (wb != 0u) {
            uint4 wu = __ldcs(reinterpret_cast<const uint4*>(static_cast<const u16*>(w) + w_base + u64(i)));
            w0 = mhc_u2_f4(wu.x, wu.y); w1 = mhc_u2_f4(wu.z, wu.w);
        } else {
            const float* wp = static_cast<const float*>(w) + w_base + u64(i);
            w0 = __ldcs(reinterpret_cast<const float4*>(wp));
            w1 = __ldcs(reinterpret_cast<const float4*>(wp + 4u));
        }
#pragma unroll
        for (u32 j = 0u; j < RB; j++) {
            u32 row = r0 + j;
            if (row < rows) {
                float4 x0, x1;
                u64 x_base = u64(row) * u64(k) + u64(i);
                if (xb != 0u) {
                    uint4 xu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(x) + x_base);
                    x0 = mhc_u2_f4(xu.x, xu.y); x1 = mhc_u2_f4(xu.z, xu.w);
                } else {
                    const float* xp = static_cast<const float*>(x) + x_base;
                    x0 = *reinterpret_cast<const float4*>(xp);
                    x1 = *reinterpret_cast<const float4*>(xp + 4u);
                }
                dot[j] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x0.z, w0.z, fmaf(x0.w, w0.w, dot[j]))));
                dot[j] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, fmaf(x1.z, w1.z, fmaf(x1.w, w1.w, dot[j]))));
                sq[j] = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w, sq[j]))));
                sq[j] = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, sq[j]))));
            }
        }
    }
#pragma unroll
    for (u32 j = 0u; j < RB; j++) {
        float d = dot[j], s = sq[j];
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) {
            d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        }
        if (lane == 0u) { sm_d[j][warp] = d; sm_s[j][warp] = s; }
    }
    __syncthreads();
}

static __device__ __forceinline__ void mhc_rms_proj_warp_sum(
    const float (&sm_d)[16][8], const float (&sm_s)[16][8], u32 row_idx, float& dt, float& st) {
    dt = 0.0f; st = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) { dt += sm_d[row_idx][i]; st += sm_s[row_idx][i]; }
}

static __device__ __forceinline__ void mhc_rms_proj_store(
    void* out, const void* scale, const void* base, u32 row, u32 col, u32 k, float eps,
    float dt, float st, u32 mask) {
    float inv = rsqrtf(st / float(k) + eps);
    u32 si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float sv = mhc_load_f(scale, u64(si), (mask >> 2u) & 1u);
    float bv = mhc_load_f(base, u64(col), (mask >> 3u) & 1u);
    mhc_store_f(out, u64(row) * 24ull + u64(col), fmaf(dt * inv, sv, bv), (mask >> 4u) & 1u);
}

template <u32 RB>
static __device__ __forceinline__ void mhc_rms_proj_rb(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    u32 rows, u32 k, float eps, u32 mask, float (&sm_d)[16][8], float (&sm_s)[16][8]) {
    u32 r0 = blockIdx.x * RB, col = blockIdx.y;
    if (r0 >= rows || col >= 24u) return;
    mhc_rms_proj_accum<RB>(x, w, r0, rows, col, k, 0u, k >> 3u, mask & 1u, (mask >> 1u) & 1u, sm_d, sm_s);
    u32 tid = threadIdx.x;
    if (tid < RB) {
        u32 row = r0 + tid;
        if (row < rows) {
            float dt, st;
            mhc_rms_proj_warp_sum(sm_d, sm_s, tid, dt, st);
            mhc_rms_proj_store(out, scale, base, row, col, k, eps, dt, st, mask);
        }
    }
}

// Single-pass RMSNorm, 24-column bf16 projection, scale, and bias.
extern "C" __global__ __launch_bounds__(MHC_MIX_THREADS) void tessera_mhc_rms_proj(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    u32 rows, u32 k, float eps, u32 mask) {
    TESSERA_PDL();
    __shared__ float sm_d[16][8], sm_s[16][8];
    if (rows == 1u) mhc_rms_proj_rb<1u>(x, w, scale, base, out, rows, k, eps, mask, sm_d, sm_s);
    else if (rows >= 16u) mhc_rms_proj_rb<16u>(x, w, scale, base, out, rows, k, eps, mask, sm_d, sm_s);
    else if (rows >= 8u) mhc_rms_proj_rb<8u>(x, w, scale, base, out, rows, k, eps, mask, sm_d, sm_s);
    else mhc_rms_proj_rb<4u>(x, w, scale, base, out, rows, k, eps, mask, sm_d, sm_s);
}

template <u32 RB>
static __device__ __forceinline__ void mhc_rms_proj_sk_rb(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    float* part, u32* cnt, u32 rows, u32 k, u32 ks, float eps, u32 mask,
    float (&sm_d)[16][8], float (&sm_s)[16][8], u32& is_last) {
    u32 sp = blockIdx.x, col = blockIdx.y;
    if (sp >= ks || col >= 24u) return;
    u32 tid = threadIdx.x, k8 = k >> 3u;
    u32 c0 = static_cast<u32>((u64(k8) * sp) / ks), c1 = static_cast<u32>((u64(k8) * (sp + 1u)) / ks);
    mhc_rms_proj_accum<RB>(x, w, 0u, rows, col, k, c0, c1, mask & 1u, (mask >> 1u) & 1u, sm_d, sm_s);
    u64 stride = u64(2u * RB), c_base = u64(col) * u64(ks) * stride;
    if (tid < rows) {
        float dt, st;
        mhc_rms_proj_warp_sum(sm_d, sm_s, tid, dt, st);
        u64 p_off = c_base + u64(sp) * stride;
        part[p_off + tid] = dt;
        part[p_off + RB + tid] = st;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + col, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + col, 0u);
    }
    __syncthreads();
    if (!is_last) return;
    if (tid < rows) {
        float dt = 0.0f, st = 0.0f;
        for (u32 s = 0u; s < ks; s++) {
            u64 p_off = c_base + u64(s) * stride;
            dt += __ldcg(part + p_off + tid);
            st += __ldcg(part + p_off + RB + tid);
        }
        mhc_rms_proj_store(out, scale, base, tid, col, k, eps, dt, st, mask);
    }
}

// Split-K single-pass RMSNorm, 24-column projection, scale, and bias.
extern "C" __global__ __launch_bounds__(MHC_MIX_THREADS) void tessera_mhc_rms_proj_sk(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    float* part, u32* cnt, u32 rows, u32 k, u32 ks, float eps, u32 mask) {
    TESSERA_PDL();
    __shared__ float sm_d[16][8], sm_s[16][8];
    __shared__ u32 is_last;
    if (rows == 1u) mhc_rms_proj_sk_rb<1u>(x, w, scale, base, out, part, cnt, rows, k, ks, eps, mask, sm_d, sm_s, is_last);
    else if (rows <= 4u) mhc_rms_proj_sk_rb<4u>(x, w, scale, base, out, part, cnt, rows, k, ks, eps, mask, sm_d, sm_s, is_last);
    else if (rows <= 8u) mhc_rms_proj_sk_rb<8u>(x, w, scale, base, out, part, cnt, rows, k, ks, eps, mask, sm_d, sm_s, is_last);
    else mhc_rms_proj_sk_rb<16u>(x, w, scale, base, out, part, cnt, rows, k, ks, eps, mask, sm_d, sm_s, is_last);
}

static __device__ __forceinline__ void mhc_rms_epilogue(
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

static __device__ __forceinline__ void mhc_rms_wide_load(
    u32 (&sx)[3][64][36], u32 (&sw)[3][24][36], const u16* xp, const void* wp,
    u32 st, u32 r0, u32 rows, u32 k, u32 kb, u32 tid, u64 xpol) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 idx = tid + (i << 7u), r = idx >> 3u, c4 = idx & 7u, gr = r0 + r;
        matmul::cp16_evict(&sx[st][r][c4 << 2u], xp + u64(gr) * u64(k) + u64(kb + (c4 << 3u)), gr < rows, xpol);
    }
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 idx = tid + (i << 7u);
        if (idx < 192u) {
            u32 r = idx >> 3u, c4 = idx & 7u;
#if defined(MHC_W_F32)
            const float* fp = static_cast<const float*>(wp) + u64(r) * u64(k) + u64(kb + (c4 << 3u));
            uint2 lo = mhc_f4_u2(*reinterpret_cast<const float4*>(fp));
            uint2 hi = mhc_f4_u2(*reinterpret_cast<const float4*>(fp + 4u));
            *reinterpret_cast<uint4*>(&sw[st][r][c4 << 2u]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
            matmul::cp16(&sw[st][r][c4 << 2u], static_cast<const u16*>(wp) + u64(r) * u64(k) + u64(kb + (c4 << 3u)), true);
#endif
        }
    }
    matmul::cp_commit();
}

template <u32 Rows, u32 Pitch = 36u>
static __device__ __forceinline__ void mhc_rms_mma_k64(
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

template <bool SK>
static __device__ __forceinline__ void mhc_rms_wide_body(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    float* part, u32* cnt, u32 rows, u32 k, u32 ks, float eps, u32 mask) {
    u32 r_tile = blockIdx.x, sp = SK ? blockIdx.y : 0u, r0 = r_tile << 6u;
    if (r0 >= rows || (SK && sp >= ks)) return;
    __shared__ alignas(16) u32 sx[3][64][36];
    __shared__ alignas(16) u32 sw[3][24][36];
    __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, tg = lane & 3u;
    u32 sc_b = (mask >> 2u) & 1u, bs_b = (mask >> 3u) & 1u, ob = (mask >> 4u) & 1u;
    const u16* xp = static_cast<const u16*>(x);
    u64 xpol = matmul::evict_pol();
    u32 total = k >> 6u;
    u32 c0 = SK ? ((total * sp) / ks) : 0u, c1 = SK ? ((total * (sp + 1u)) / ks) : total;
    u32 chunks = c1 - c0;
    mhc_rms_wide_load(sx, sw, xp, w, 0u, r0, rows, k, c0 << 6u, tid, xpol);
    if (chunks > 1u) mhc_rms_wide_load(sx, sw, xp, w, 1u, r0, rows, k, (c0 + 1u) << 6u, tid, xpol);
    float acc[3][4] = {};
    float sq_lo = 0.0f, sq_hi = 0.0f;
    u32 r_lo = (warp << 4u) + g, r_hi = r_lo + 8u;
    u32 cur = 0u, load_st = 2u;
    for (u32 c = 0u; c < chunks; c++) {
        if (c + 1u < chunks) matmul::cp_wait1();
        else matmul::cp_wait0();
        __syncthreads();
        if (c + 2u < chunks) {
            mhc_rms_wide_load(sx, sw, xp, w, load_st, r0, rows, k, (c0 + c + 2u) << 6u, tid, xpol);
            load_st = (load_st == 2u) ? 0u : (load_st + 1u);
        }
        mhc_rms_mma_k64(sx[cur], sw[cur], r_lo, r_hi, g, tg, acc, sq_lo, sq_hi);
        cur = (cur == 2u) ? 0u : (cur + 1u);
    }
    if constexpr (SK) {
        u64 bp = (u64(r_tile) * u64(ks) + u64(sp)) * 1792ull;
#pragma unroll
        for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) part[bp + u64((nt * 4u + j) << 7u) + tid] = acc[nt][j];
        part[bp + 1536ull + tid] = sq_lo;
        part[bp + 1664ull + tid] = sq_hi;
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + r_tile, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + r_tile, 0u);
        }
        __syncthreads();
        if (!is_last) return;
#pragma unroll
        for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) acc[nt][j] = 0.0f;
        sq_lo = 0.0f; sq_hi = 0.0f;
        for (u32 s = 0u; s < ks; s++) {
            u64 sp_b = (u64(r_tile) * u64(ks) + u64(s)) * 1792ull;
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) acc[nt][j] += __ldcg(part + sp_b + u64((nt * 4u + j) << 7u) + tid);
            sq_lo += __ldcg(part + sp_b + 1536ull + tid);
            sq_hi += __ldcg(part + sp_b + 1664ull + tid);
        }
    }
    mhc_rms_epilogue(acc, sq_lo, sq_hi, k, eps, r0 + r_lo, r0 + r_hi, rows, tg, scale, base, out, sc_b, bs_b, ob);
}

// Single-pass BF16 tensor-core RMSNorm, 24-col projection, scale, and bias.
extern "C" __global__ __launch_bounds__(MHC_SINKHORN_THREADS) void tessera_mhc_rms_wide(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    u32 rows, u32 k, float eps, u32 mask) {
    TESSERA_PDL();
    mhc_rms_wide_body<false>(x, w, scale, base, out, nullptr, nullptr, rows, k, 1u, eps, mask);
}

// Split-K BF16 tensor-core RMSNorm, 24-col projection, scale, and bias.
extern "C" __global__ __launch_bounds__(MHC_SINKHORN_THREADS) void tessera_mhc_wide_sk(
    const void* x, const void* w, const void* scale, const void* base, void* out,
    float* part, u32* cnt, u32 rows, u32 k, u32 ks, float eps, u32 mask) {
    TESSERA_PDL();
    mhc_rms_wide_body<true>(x, w, scale, base, out, part, cnt, rows, k, ks, eps, mask);
}

#if defined(MHC_POST_RMS)
#define MHC_POST_RMS_THREADS 128u
#if defined(MHC_POST_RMS_MIN_BLOCKS)
#define MHC_POST_RMS_BOUNDS __launch_bounds__(MHC_POST_RMS_THREADS, MHC_POST_RMS_MIN_BLOCKS)
#else
#define MHC_POST_RMS_BOUNDS __launch_bounds__(MHC_POST_RMS_THREADS)
#endif

namespace {
template <u32 R = 32u>
TESSERA_FN void pr_init_tables(
    const void* post, const void* comb_t, u32 r0, u32 rows, float scale_post, u32 fused,
    u32 sh_iters, float sh_eps, u32 sh_stride, u32 sh_off, u32 pb, u32 cb, u32 tid,
    float (&sm_c)[R][16], float (&sm_p)[R][4]) {
    u32 gid = tid >> 4u, local = tid & 15u;
    for (u32 it = 0u; it < (R >> 3u); it++) {
        u32 rl = (it << 3u) + gid, gr = r0 + rl;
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
TESSERA_FN void pr_load_sw4(u32 (&sw)[4][24][32], const void* wp, u32 k, u32 dim, u32 kb, u32 tid) {
    u32 t_s = tid >> 6u, t_l = tid & 63u;
#pragma unroll
    for (u32 sh = 0u; sh < 2u; sh++) {
        u32 st = (sh << 1u) | t_s;
        u64 col_base = u64(st) * u64(dim) + u64(kb);
#pragma unroll
        for (u32 i = 0u; i < 3u; i++) {
            u32 idx = t_l + (i << 6u), wr = idx >> 3u, wc4 = idx & 7u;
            u32 swz = (wc4 ^ (wr & 7u)) << 2u;
#if defined(MHC_W_F32)
            const float* fp = static_cast<const float*>(wp) + u64(wr) * u64(k) + col_base + u64(wc4 << 3u);
            uint2 lo = mhc_f4_u2(*reinterpret_cast<const float4*>(fp));
            uint2 hi = mhc_f4_u2(*reinterpret_cast<const float4*>(fp + 4u));
            *reinterpret_cast<uint4*>(&sw[st][wr][swz]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
            matmul::cp16(&sw[st][wr][swz], static_cast<const u16*>(wp) + u64(wr) * u64(k) + col_base + u64(wc4 << 3u), true);
#endif
        }
    }
#if !defined(MHC_W_F32)
    matmul::cp_commit();
#endif
}
template <bool PRE = false, u32 R = 32u>
TESSERA_FN void pr_mix_chunk(
    const u16* hyper, const u16* y, u16* out_hyper, u32 r0, u32 rows, u32 dim, u32 kb, u32 tid,
    const float (&sm_c)[R][16], const float (&sm_p)[R][4], u32 (&sx)[4][R][32],
    const float (&sm_pre)[PRE ? R : 1][4], u16* out_pre, float& pss0, float& pss1) {
#pragma unroll
    for (u32 i = 0u; i < (R >> 4u); i++) {
        u32 idx = tid + (i << 7u), r = idx >> 3u, c4 = idx & 7u, gr = r0 + r, col = kb + (c4 << 3u);
        u32 swz = (c4 ^ (r & 7u)) << 2u;
        if (gr < rows) {
            const u16* hp = hyper + u64(gr) * 4ull * u64(dim) + u64(col);
            const u16* yp = y + u64(gr) * u64(dim) + u64(col);
            u16* op = out_hyper + u64(gr) * 4ull * u64(dim) + u64(col);
            const float* pr = PRE ? sm_pre[PRE ? r : 0u] : nullptr;
            u16* opp = PRE ? (out_pre + u64(gr) * u64(dim) + u64(col)) : nullptr;
            float ss = mhc_mix8<true, PRE>(hp, yp, op, u64(dim), sm_c[r], sm_p[r], &sx[0][r][swz], R * 32u, pr, opp);
            if constexpr (PRE) {
                if (i == 0u) pss0 += ss;
                else pss1 += ss;
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) *reinterpret_cast<uint4*>(&sx[s][r][swz]) = z;
        }
    }
}
TESSERA_FN void pr_norm_write(u16* p, uint4 vu, float4 gl, float4 gh, float inv) {
    float4 vl = mhc_u2_f4(vu.x, vu.y), vh = mhc_u2_f4(vu.z, vu.w);
    uint2 lo = mhc_f4_u2(make_float4(vl.x * inv * gl.x, vl.y * inv * gl.y, vl.z * inv * gl.z, vl.w * inv * gl.w));
    uint2 hi = mhc_f4_u2(make_float4(vh.x * inv * gh.x, vh.y * inv * gh.y, vh.z * inv * gh.z, vh.w * inv * gh.w));
    mhc_st_u4(p, make_uint4(lo.x, lo.y, hi.x, hi.y));
}
TESSERA_FN void pr_norm_pair(
    u16* p0, u16* p1, bool ok0, bool ok1, float4 gl, float4 gh, float inv0, float inv1) {
    uint4 u0 = ok0 ? mhc_ld_u4(p0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = ok1 ? mhc_ld_u4(p1) : make_uint4(0u, 0u, 0u, 0u);
    if (ok0) pr_norm_write(p0, u0, gl, gh, inv0);
    if (ok1) pr_norm_write(p1, u1, gl, gh, inv1);
}
}  // namespace

template <bool SK, bool PRE = false, u32 R = 32u>
static __device__ __forceinline__ void mhc_post_rms_body(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, void* out_proj, void* out_hyper,
    float* part, u32* cnt, u32 rows, u32 dim, u32 ks, float scale_post, u32 fused,
    u32 sh_iters, float sh_eps, u32 sh_stride, u32 sh_off, float rms_eps, u32 mask,
    const void* pre_sc = nullptr, const void* pre_gain = nullptr, void* out_pre = nullptr,
    float pre_hc_eps = 0.0f, float pre_norm_eps = 0.0f, u32 pre_stride = 0u) {
    u32 n_tiles = (rows + (R - 1u)) / R, sp = SK ? blockIdx.y : 0u;
    if (blockIdx.x >= n_tiles || (SK && sp >= ks)) return;
    __shared__ alignas(16) float sm_c[R][16];
    __shared__ alignas(16) float sm_p[R][4];
    __shared__ alignas(16) float sm_pre[PRE ? R : 1][4];
    __shared__ alignas(16) u32 sx[4][R][32];
    __shared__ alignas(16) u32 sw[4][24][32];
    __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, tg = lane & 3u;
    u32 warp_r = warp & 1u, warp_s = warp >> 1u;
    u32 pb = (mask >> 2u) & 1u, cb = (mask >> 3u) & 1u;
    u32 sc_b = (mask >> 4u) & 1u, bs_b = (mask >> 5u) & 1u, ob = (mask >> 6u) & 1u;
    const u16* hp = static_cast<const u16*>(hyper);
    const u16* yp = static_cast<const u16*>(y);
    u16* ohp = static_cast<u16*>(out_hyper);
    u16* opp = static_cast<u16*>(out_pre);
    u32 k = dim << 2u, r_lo = (R == 16u) ? g : ((warp_r << 4u) + g), r_hi = r_lo + 8u, s0 = warp_s << 1u;
    u32 total = dim >> 6u;
    u32 c0 = SK ? ((total * sp) / ks) : 0u, c1 = SK ? ((total * (sp + 1u)) / ks) : total;
    u32 r_step = PRE ? gridDim.x : n_tiles;
    for (u32 r_tile = blockIdx.x; r_tile < n_tiles; r_tile += r_step) {
        u32 r0 = r_tile * R;
        pr_init_tables<R>(post, comb_t, r0, rows, scale_post, fused, sh_iters, sh_eps, sh_stride, sh_off, pb, cb, tid, sm_c, sm_p);
        if constexpr (PRE) {
            u32 rl = tid >> 2u, pi = tid & 3u, gr = r0 + rl;
            if (rl < R) {
                float pv = (gr < rows) ? mhc_load_f(pre_sc, u64(gr) * u64(pre_stride) + pi, (mask >> 7u) & 1u) : 0.0f;
                sm_pre[rl][pi] = mhc_sig(pv) + pre_hc_eps;
            }
        }
        __syncthreads();
        float acc[3][4] = {};
        float sq_lo = 0.0f, sq_hi = 0.0f, pss0 = 0.0f, pss1 = 0.0f;
        for (u32 ci = c0; ci < c1; ci++) {
            u32 kb = ci << 6u;
            pr_load_sw4(sw, w, k, dim, kb, tid);
            pr_mix_chunk<PRE, R>(hp, yp, ohp, r0, rows, dim, kb, tid, sm_c, sm_p, sx, sm_pre, opp, pss0, pss1);
#if !defined(MHC_W_F32)
            matmul::cp_wait0();
#endif
            __syncthreads();
            if constexpr (R == 16u) {
                mhc_rms_mma_k64(sx[warp], sw[warp], r_lo, r_hi, g, tg, acc, sq_lo, sq_hi, g << 2u);
            } else {
                mhc_rms_mma_k64(sx[s0], sw[s0], r_lo, r_hi, g, tg, acc, sq_lo, sq_hi, g << 2u);
                mhc_rms_mma_k64(sx[s0 + 1u], sw[s0 + 1u], r_lo, r_hi, g, tg, acc, sq_lo, sq_hi, g << 2u);
            }
            if (ci + 1u < c1) __syncthreads();
        }
        float* rb = reinterpret_cast<float*>(&sx[(R == 16u) ? warp : 2u][(R == 16u) ? 0u : (warp_r << 4u)][0]);
        if ((R == 16u) ? (warp != 0u) : (warp_s != 0u)) {
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) rb[(nt * 4u + j) * 32u + lane] = acc[nt][j];
            rb[12u * 32u + lane] = sq_lo;
            rb[13u * 32u + lane] = sq_hi;
        }
        __syncthreads();
        if constexpr (!SK) {
            if ((R == 16u) ? (warp == 0u) : (warp_s == 0u)) {
                if constexpr (R == 16u) {
#pragma unroll
                    for (u32 w_i = 1u; w_i < 4u; w_i++) {
                        const float* rw = reinterpret_cast<const float*>(&sx[w_i][0][0]);
#pragma unroll
                        for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                            for (u32 j = 0u; j < 4u; j++) acc[nt][j] += rw[(nt * 4u + j) * 32u + lane];
                        sq_lo += rw[12u * 32u + lane];
                        sq_hi += rw[13u * 32u + lane];
                    }
                } else {
#pragma unroll
                    for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                        for (u32 j = 0u; j < 4u; j++) acc[nt][j] += rb[(nt * 4u + j) * 32u + lane];
                    sq_lo += rb[12u * 32u + lane];
                    sq_hi += rb[13u * 32u + lane];
                }
                mhc_rms_epilogue(acc, sq_lo, sq_hi, k, rms_eps, r0 + r_lo, r0 + r_hi, rows, tg, scale, base, out_proj, sc_b, bs_b, ob);
            }
            if constexpr (PRE) {
                for (u32 o = 1u; o < 8u; o <<= 1u) {
                    pss0 += __shfl_xor_sync(0xFFFFFFFFu, pss0, o);
                    if constexpr (R == 32u) pss1 += __shfl_xor_sync(0xFFFFFFFFu, pss1, o);
                }
                float inv0 = rsqrtf(pss0 / float(dim) + pre_norm_eps);
                float inv1 = (R == 32u) ? rsqrtf(pss1 / float(dim) + pre_norm_eps) : 0.0f;
                u32 gr0 = r0 + (tid >> 3u), gr1 = gr0 + 16u, c4 = tid & 7u, pre_gb = (mask >> 8u) & 1u;
                for (u32 ci = total; ci-- > 0u;) {
                    u32 col = (ci << 6u) + (c4 << 3u);
                    float4 gl, gh;
                    if (pre_gb != 0u) {
                        uint4 gu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(pre_gain) + col);
                        gl = mhc_u2_f4(gu.x, gu.y); gh = mhc_u2_f4(gu.z, gu.w);
                    } else {
                        gl = mhc_load4(pre_gain, u64(col), 0u);
                        gh = mhc_load4(pre_gain, u64(col + 4u), 0u);
                    }
                    pr_norm_pair(opp + u64(gr0) * u64(dim) + u64(col), opp + u64(gr1) * u64(dim) + u64(col),
                                 gr0 < rows, (R == 32u) && (gr1 < rows), gl, gh, inv0, inv1);
                }
                if (r_tile + r_step < n_tiles) __syncthreads();
            }
            continue;
        }
        u32 t64 = (warp_r << 5u) + lane;
        if (warp_s == 0u) {
            u64 bp = (u64(r_tile) * u64(ks) + u64(sp)) * 896ull;
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                for (u32 j = 0u; j < 4u; j++)
                    part[bp + u64((nt * 4u + j) << 6u) + t64] = acc[nt][j] + rb[(nt * 4u + j) * 32u + lane];
            part[bp + 768ull + t64] = sq_lo + rb[12u * 32u + lane];
            part[bp + 832ull + t64] = sq_hi + rb[13u * 32u + lane];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + r_tile, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + r_tile, 0u);
        }
        __syncthreads();
        if (!is_last || warp_s != 0u) return;
#pragma unroll
        for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) acc[nt][j] = 0.0f;
        sq_lo = 0.0f; sq_hi = 0.0f;
        for (u32 s = 0u; s < ks; s++) {
            u64 sp_b = (u64(r_tile) * u64(ks) + u64(s)) * 896ull;
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++)
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) acc[nt][j] += __ldcg(part + sp_b + u64((nt * 4u + j) << 6u) + t64);
            sq_lo += __ldcg(part + sp_b + 768ull + t64);
            sq_hi += __ldcg(part + sp_b + 832ull + t64);
        }
        mhc_rms_epilogue(acc, sq_lo, sq_hi, k, rms_eps, r0 + r_lo, r0 + r_hi, rows, tg, scale, base, out_proj, sc_b, bs_b, ob);
    }
}

// Single-pass 4-stream post-mix, RMSNorm, and 24-col BF16 projection.
extern "C" __global__ MHC_POST_RMS_BOUNDS void tessera_mhc_post_rms(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, void* out_proj, void* out_hyper,
    u32 rows, u32 dim, float scale_post, u32 fused, u32 sh_iters, float sh_eps,
    u32 sh_stride, u32 sh_off, float rms_eps, u32 mask) {
    TESSERA_PDL();
    mhc_post_rms_body<false>(hyper, y, post, comb_t, w, scale, base, out_proj, out_hyper,
                             nullptr, nullptr, rows, dim, 1u, scale_post, fused, sh_iters,
                             sh_eps, sh_stride, sh_off, rms_eps, mask);
}

// Split-K 4-stream post-mix, RMSNorm, and 24-col BF16 projection.
extern "C" __global__ MHC_POST_RMS_BOUNDS void tessera_mhc_prms_sk(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, void* out_proj, void* out_hyper,
    float* part, u32* cnt, u32 rows, u32 dim, u32 ks, float scale_post, u32 fused,
    u32 sh_iters, float sh_eps, u32 sh_stride, u32 sh_off, float rms_eps, u32 mask) {
    TESSERA_PDL();
    mhc_post_rms_body<true>(hyper, y, post, comb_t, w, scale, base, out_proj, out_hyper,
                            part, cnt, rows, dim, ks, scale_post, fused, sh_iters,
                            sh_eps, sh_stride, sh_off, rms_eps, mask);
}
#if defined(MHC_POST_PRE)
// Fused post-mix, RMSNorm projection, and pre-mix RMSNorm.
extern "C" __global__ MHC_POST_RMS_BOUNDS void tessera_mhc_prms_pre(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, const void* pre_sc, const void* pre_gain,
    void* out_pre, void* out_proj, void* out_hyper,
    u32 rows, u32 dim, float scale_post, u32 fused, u32 sh_iters, float sh_eps,
    u32 sh_stride, u32 sh_off, float rms_eps, float pre_hc_eps, float pre_norm_eps,
    u32 pre_stride, u32 mask) {
    TESSERA_PDL();
#if defined(MHC_PRE_R16)
    mhc_post_rms_body<false, true, 16u>(
        hyper, y, post, comb_t, w, scale, base, out_proj, out_hyper,
        nullptr, nullptr, rows, dim, 1u, scale_post, fused, sh_iters,
        sh_eps, sh_stride, sh_off, rms_eps, mask, pre_sc, pre_gain,
        out_pre, pre_hc_eps, pre_norm_eps, pre_stride);
#else
    mhc_post_rms_body<false, true, 32u>(
        hyper, y, post, comb_t, w, scale, base, out_proj, out_hyper,
        nullptr, nullptr, rows, dim, 1u, scale_post, fused, sh_iters,
        sh_eps, sh_stride, sh_off, rms_eps, mask, pre_sc, pre_gain,
        out_pre, pre_hc_eps, pre_norm_eps, pre_stride);
#endif
}
#endif
#endif

#endif
