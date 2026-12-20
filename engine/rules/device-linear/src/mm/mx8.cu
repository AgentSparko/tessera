#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_MX8 1
#define MX8_BODY(call, unused) call
#else
#define DTR_MX8 0
#define MX8_BODY(call, unused) unused
#endif

#define MM_MX8_THREADS 256
#ifndef MM_PREP_BLK
#define MM_PREP_BLK 4
#endif
#ifndef MM_MX8_BLK
#define MM_MX8_BLK 1
#endif
#ifndef MM_MX8_SK_BLK
#define MM_MX8_SK_BLK 1
#endif
#ifndef MM_MX8_R64_BLK
#define MM_MX8_R64_BLK 1
#endif
#ifndef MM_NORM_BLK
#define MM_NORM_BLK 2
#endif
#ifndef MM_MX8_EVICT
#define MM_MX8_EVICT 1
#endif

#if defined(O_MXFP8)
using mx8_o_t = u8;
static __device__ __forceinline__ float mx8_o_scale(const u8* p, u64 base) {
    u32 e = p[base]; return __uint_as_float(e == 0u ? 0x00400000u : (e << 23u));
}
static __device__ __forceinline__ float mx8_load_o(const u8* p, u64 idx) {
    u64 base = (idx >> 5u) * 33ull; return mx8_o_scale(p, base) * mma::e4m3_to_f32(p[base + 1u + (idx & 31u)]);
}
static __device__ __forceinline__ void mx8_load_o4(const u8* p, u64 idx, float o[4]) {
    u64 base = (idx >> 5u) * 33ull; float sc = mx8_o_scale(p, base); u32 q = 1u + u32(idx & 31u);
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) o[j] = sc * mma::e4m3_to_f32(p[base + q + j]);
}
#else
using mx8_o_t = mma::o_t;
static __device__ __forceinline__ float mx8_load_o(const mma::o_t* p, u64 idx) { return mma::load_o(p, idx); }
static __device__ __forceinline__ void mx8_load_o4(const mma::o_t* p, u64 idx, float o[4]) { mma::load_o4(p + idx, o); }
#endif

#if defined(Y_MXFP8)
using mx8_y_t = u8;
#else
using mx8_y_t = mma::y_t;
#endif

static __device__ __forceinline__ float mx8_epilogue(float v, const mx8_o_t* other, u64 off,
                                                     u32 col, u32 mode) {
    if ((mode >= EPI_GELU_TANH && mode <= EPI_BIAS_ADD) || mode == EPI_BIAS_SILU) return v;
    float o = 0.0f;
    if (epi::per_out(mode)) o = mx8_load_o(other, off);
    else if (epi::per_col(mode)) o = mx8_load_o(other, col);
    return epi::apply(v, mode, o);
}

static __device__ __forceinline__ float4 mx8_apply_epi4(
    float4 v, const mx8_o_t* other, u64 off, u32 col, u32 mode) {
    if ((mode >= EPI_GELU_TANH && mode <= EPI_BIAS_ADD) || mode == EPI_BIAS_SILU) return v;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (epi::per_out(mode)) mx8_load_o4(other, off, o);
    else if (epi::per_col(mode)) mx8_load_o4(other, col, o);
    return make_float4(epi::apply(v.x, mode, o[0]), epi::apply(v.y, mode, o[1]),
                       epi::apply(v.z, mode, o[2]), epi::apply(v.w, mode, o[3]));
}

#if DTR_MX8
#if MM_MX8_EVICT
#define MX8_LD(p) __ldcs(p)
#else
#define MX8_LD(p) (*(p))
#endif
static __device__ __forceinline__ float mx8_f4_amax(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
template <u32 STEP>
static __device__ __forceinline__ u32 mx8_pack_sc4(u32 e) {
    return (e & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, e, STEP) & 0xFFu) << 8u) |
           ((__shfl_down_sync(0xFFFFFFFFu, e, STEP * 2u) & 0xFFu) << 16u) |
           ((__shfl_down_sync(0xFFFFFFFFu, e, STEP * 3u) & 0xFFu) << 24u);
}

// Quantizes 32 values across 8 lanes into one mxfp8 block.
static __device__ __forceinline__ void mx8_store_blk4(
    float4 v, u8* out, u64 row, u32 nblk, u32 col, u32 sub, bool valid) {
    float amax = valid ? mx8_f4_amax(v) : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
    if (!valid) return;
    float inv;
    u32 e = mma::mx_scale(amax, inv), q = 1u + (sub << 2u);
    u16 p0 = mma::f2_e4m3x2(v.x * inv, v.y * inv), p1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    u8* dst = out + (row * u64(nblk) + u64(col >> 5u)) * 33ull;
    if (sub == 0u) dst[0] = u8(e);
    dst[q] = u8(p0 & 0xFFu); dst[q + 1u] = u8(p0 >> 8u);
    dst[q + 2u] = u8(p1 & 0xFFu); dst[q + 3u] = u8(p1 >> 8u);
}

#if defined(X_BF16)
static __device__ __forceinline__ u32 mx8_bf4(u32 a, u32 b, float inv) {
    u16 p0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv, __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 p1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv, __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(p0) | (u32(p1) << 16u);
}
static __device__ __forceinline__ u32 mx8_bmax(u32 a, u32 b) {
    u32 r; asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
template <bool FULL>
static __device__ __forceinline__ void mx8_prep_bf16(
    const u16* x, u8* xq, u8* xs, u64 total, u64 g0, u32 lane) {
    u32 sub = lane & 1u; u64 g = g0 + (lane >> 1u), idx = (g << 5u) + (sub << 4u);
    bool ok = FULL || g < total;
    uint4 h0 = ok ? MX8_LD(reinterpret_cast<const uint4*>(x + idx)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 h1 = ok ? MX8_LD(reinterpret_cast<const uint4*>(x + idx + 8u)) : make_uint4(0u, 0u, 0u, 0u);
    u32 m0 = mx8_bmax(mx8_bmax(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                      mx8_bmax(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = mx8_bmax(mx8_bmax(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                      mx8_bmax(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m = mx8_bmax(m0, m1);
    float inv, amax = fmaxf(__uint_as_float(m << 16u), __uint_as_float(m & 0xFFFF0000u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
    u32 e = mma::mx_scale(amax, inv);
    if (ok) *reinterpret_cast<uint4*>(xq + idx) = make_uint4(
        mx8_bf4(h0.x, h0.y, inv), mx8_bf4(h0.z, h0.w, inv),
        mx8_bf4(h1.x, h1.y, inv), mx8_bf4(h1.z, h1.w, inv));
    if constexpr (FULL) {
        u32 p0 = mx8_pack_sc4<2u>(e), p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u);
        u32 p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 16u), p3 = __shfl_down_sync(0xFFFFFFFFu, p0, 24u);
        if (lane == 0u) *reinterpret_cast<uint4*>(xs + g0) = make_uint4(p0, p1, p2, p3);
    } else if (ok && sub == 0u) xs[g] = u8(e);
}
#else
template <bool FULL>
static __device__ __forceinline__ void mx8_prep_f32(
    const float* x, u8* xq, u8* xs, u64 total, u64 g0, u32 lane) {
    u64 g = g0 + (lane >> 2u), idx = (g << 5u) + ((lane & 3u) << 3u);
    bool ok = FULL || g < total;
    float4 v0 = ok ? MX8_LD(reinterpret_cast<const float4*>(x + idx)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v1 = ok ? MX8_LD(reinterpret_cast<const float4*>(x + idx + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float inv, amax = fmaxf(mx8_f4_amax(v0), mx8_f4_amax(v1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
    u32 e = mma::mx_scale(amax, inv);
    if (ok) *reinterpret_cast<uint2*>(xq + idx) = make_uint2(
        u32(mma::f2_e4m3x2(v0.x * inv, v0.y * inv)) | (u32(mma::f2_e4m3x2(v0.z * inv, v0.w * inv)) << 16u),
        u32(mma::f2_e4m3x2(v1.x * inv, v1.y * inv)) | (u32(mma::f2_e4m3x2(v1.z * inv, v1.w * inv)) << 16u));
    if constexpr (FULL) {
        u32 p0 = mx8_pack_sc4<4u>(e), p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 16u);
        if (lane == 0u) *reinterpret_cast<uint2*>(xs + g0) = make_uint2(p0, p1);
    } else if (ok && (lane & 3u) == 0u) xs[g] = u8(e);
}
#endif
#endif

// Quantizes X[m, k] once to packed E4M3 and UE8M0 scales.
extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_PREP_BLK) void tessera_mm_mxfp8_prep(
    const mma::x_t* x, float* out, u32 m, u32 k) {
    TESSERA_PDL();
#if DTR_MX8
    u64 total = u64(m) * (k >> 5u); u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    u8* xq = reinterpret_cast<u8*>(out); u8* xs = xq + u64(m) * k;
#if defined(X_BF16)
    u64 g0 = (u64(blockIdx.x) * 8ull + warp) << 4u;
    if (g0 >= total) return;
    if (g0 + 16ull <= total) mx8_prep_bf16<true>(x, xq, xs, total, g0, lane);
    else mx8_prep_bf16<false>(x, xq, xs, total, g0, lane);
#else
    u64 g0 = (u64(blockIdx.x) * 8ull + warp) << 3u;
    if (g0 >= total) return;
    if (g0 + 8ull <= total) mx8_prep_f32<true>(x, xq, xs, total, g0, lane);
    else mx8_prep_f32<false>(x, xq, xs, total, g0, lane);
#endif
#else
    (void)x; (void)out; (void)m; (void)k;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mx8_ldm4(u32 (&r)[4], const void* smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

#if !defined(Y_MXFP8)
template <bool SPLIT>
static __device__ __forceinline__ void mx8_store_vec4(
    float4 v, const mx8_o_t* other, mma::y_t* out, u64 off, u32 col, u32 n, u32 mode,
    bool vec4) {
    if (vec4 && col + 3u < n) {
        if (!SPLIT && mode != 0u) v = mx8_apply_epi4(v, other, off, col, mode);
        mma::store_y4(out + off, v);
    } else {
        float vals[4] = {v.x, v.y, v.z, v.w};
        for (u32 j = 0u; j < 4u && col + j < n; j++)
            mma::store_y(out, off + j, SPLIT ? vals[j] : mx8_epilogue(vals[j], other, off + j, col + j, mode));
    }
}
#endif

template <u32 MI, bool SPLIT>
static __device__ __forceinline__ void mx8_epilogue_smem(
    float (*out_sm)[132], const float (&acc)[2][MI][4], const mx8_o_t* other,
    mx8_y_t* out, u32 m, u32 n, u32 r0, u32 n0, u32 p, u32 mode, u32 tid, u32 wm, u32 n_base,
    u32 g, u32 t) {
    constexpr u32 Q_ROWS = MI << 3u;
    constexpr u32 Q_SHIFT = (MI == 8u) ? 6u : 5u;
    u32 sr = tid >> 5u, sc4 = (tid & 31u) << 2u;
#if !defined(Y_MXFP8)
    bool vec4 = (n & 3u) == 0u;
#endif
#pragma unroll 1
    for (u32 q = 0u; q < 2u; q++) {
        if (wm == q) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 lc0 = n_base + (ni << 4u) + g, lc1 = lc0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) {
                    u32 lr = (mi << 3u) + (t << 1u);
                    out_sm[lr][lc0] = acc[ni][mi][0]; out_sm[lr][lc1] = acc[ni][mi][2];
                    out_sm[lr + 1u][lc0] = acc[ni][mi][1]; out_sm[lr + 1u][lc1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
        u32 col = n0 + sc4;
#pragma unroll 1
        for (u32 dr = 0u; dr < Q_ROWS; dr += 8u) {
            u32 row = r0 + (q << Q_SHIFT) + sr + dr;
#if defined(Y_MXFP8) && DTR_MX8
            bool valid = row < m && col < n;
            float4 v = valid ? *reinterpret_cast<const float4*>(&out_sm[sr + dr][sc4])
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid && !SPLIT && mode != 0u) v = mx8_apply_epi4(v, other, u64(row) * n + col, col, mode);
            mx8_store_blk4(v, out, row, n >> 5u, col, tid & 7u, valid);
#else
            if (row < m && col < n) {
                float4 v = *reinterpret_cast<const float4*>(&out_sm[sr + dr][sc4]);
                u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
                mx8_store_vec4<SPLIT>(v, other, out, off, col, n, mode, vec4);
            }
#endif
        }
        if (q == 0u) prim::block_sync();
    }
}
#endif

#if DTR_MX8
union alignas(16) mx8_128_smem {
    struct {
        u32 sw[2][128][36];
#if defined(X_MXFP8)
        u32 sx[2][128][36];
#else
        u32 sx[2][128][32];
        u32 sxs[2][128];
#endif
    } k;
    float out[64][132];
};

static __device__ __forceinline__ void mx8_cp4(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<u32*>(smem) = 0u;
}
static __device__ __forceinline__ void mx8_cp16(void* smem, const void* gmem, const void* base, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem)), sz = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(pred ? gmem : base), "r"(sz));
}

#if !defined(MM_MX8_PLANAR)
template <u32 SH>
static __device__ __forceinline__ void mx8_load_fa(
    const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
#endif

#if defined(X_MXFP8)
template <u32 SH>
static __device__ __forceinline__ void mx8_load_fb(
    const u32* sx, u32 w_base, u32 t, u32 (&fb)[2]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) { fb[0] = sx[w0]; fb[1] = sx[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fb[0]) : "r"(sx[w0]), "r"(sx[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fb[1]) : "r"(sx[w0 + 4u]), "r"(sx[w0 + 5u]), "n"(SH));
    }
}
#endif

template <bool FIRST = false>
static __device__ __forceinline__ void mx8_load_stage(
    mx8_128_smem& sm, u32 st, u32 ch128, const u8* xq, const u8* xs, const u8* w,
    u32 m, u32 n, u32 k, u32 nblk, u64 row_bytes, u32 n0, u32 r0, u32 tid, u32 r0_t, u32 col16,
    bool s512 = false) {
#if defined(MM_MX8_PLANAR)
    const u8 *wc = w + 128u, *ws = fg_mxfp8p_scales(w);
    u64 wk_off = u64(ch128) << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 128u; dr += 32u) {
        u32 nr = r0_t + dr;
        mx8_cp16(&sm.k.sw[st][nr][col16 << 2u],
                 wc + u64(n0 + nr) * k + wk_off + (col16 << 4u), wc, n0 + nr < n);
    }
    if (tid < 128u) {
        const u8* sp = ws + u64(n0 + tid) * nblk + (u64(s512 ? (ch128 & ~3u) : ch128) << 2u);
        if (s512) {
            if (FIRST || (ch128 & 3u) == 0u) mx8_cp16(&sm.k.sw[(ch128 >> 2u) & 1u][tid][32u], sp, ws, n0 + tid < n);
        } else mx8_cp4(&sm.k.sw[st][tid][32u], sp, n0 + tid < n);
    }
#if defined(X_MXFP8)
    u64 ch_off = u64(ch128) * 132ull;
#else
    (void)row_bytes;
#endif
#else
    (void)s512;
    u64 ch_off = u64(ch128) * 132ull;
#pragma unroll
    for (u32 dr = 0u; dr < 128u; dr += 32u) {
        u32 nr = r0_t + dr;
        u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
        mx8_cp16(&sm.k.sw[st][nr][col16 << 2u], w + aligned + (col16 << 4u), w, n0 + nr < n);
    }
    if (tid < 128u) {
        u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
        mx8_cp16(&sm.k.sw[st][tid][32u], w + aligned + 128u, w, n0 + tid < n);
    }
#endif
#if defined(X_MXFP8)
    (void)xs; (void)k; (void)nblk;
    u64 x_total = u64(m) * row_bytes;
#pragma unroll
    for (u32 dr = 0u; dr < 128u; dr += 32u) {
        u32 mr = r0_t + dr;
        u64 aligned = (u64(r0 + mr) * row_bytes + ch_off) & ~15ull;
        mx8_cp16(&sm.k.sx[st][mr][col16 << 2u], xq + aligned + (col16 << 4u), xq, r0 + mr < m);
    }
    if (tid < 128u) {
        bool ok = r0 + tid < m;
        u64 aligned = (u64(r0 + tid) * row_bytes + ch_off) & ~15ull;
        if (ok && aligned + 144ull > x_total) matmul::cp8(&sm.k.sx[st][tid][32u], xq + aligned + 128u, true);
        else mx8_cp16(&sm.k.sx[st][tid][32u], xq + aligned + 128u, xq, ok);
    }
#else
    u32 k_off = ch128 << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 128u; dr += 32u) {
        u32 mr = r0_t + dr;
        mx8_cp16(&sm.k.sx[st][mr][(col16 ^ (mr & 7u)) << 2u],
                 xq + u64(r0 + mr) * k + k_off + (col16 << 4u), xq, r0 + mr < m);
    }
    if (tid >= 128u) mx8_cp4(&sm.k.sxs[st][tid - 128u], xs + u64(r0 + tid - 128u) * nblk + (ch128 << 2u), r0 + tid - 128u < m);
#endif
    matmul::cp_commit();
}

template <u16 BB, u16 BA = 0u>
static __device__ __forceinline__ void mx8_mma_bb(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u, ba = BA, bb = BB;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(ba), "h"(z), "r"(sb), "h"(bb), "h"(z));
}

template <u32 PH, u32 BLK, bool USE_BB>
static __device__ __forceinline__ void mx8_run_blk(
#if defined(X_MXFP8)
    const u32 (*sw_st)[36], const u32* sa4, const u32 (*sx_st)[36], const u32* sb4,
#else
    const u32 (*sw_st)[36], const u32* sa4, const u32 (*sx_st)[32], const u32* sb4,
#endif
    u32 n_base, u32 m_base, u32 g, u32 t, u32 odd_g, u32 lb_row, u32 lb_half, float acc[2][8][4]) {
    constexpr u32 B_OFF0 = PH * 4u + BLK * 33u;
    constexpr u32 Q_BASE0 = B_OFF0 + 1u;
    constexpr u32 SH = (Q_BASE0 & 3u) << 3u;
    constexpr u32 W_BASE0 = Q_BASE0 >> 2u;
    u32 b_off = (PH < 2u) ? (B_OFF0 + (odd_g << 3u)) : (B_OFF0 - (odd_g << 3u));
    u32 w_base = (PH < 2u) ? (W_BASE0 + (odd_g << 1u)) : (W_BASE0 - (odd_g << 1u));
    u32 fb[8][2];
#if defined(X_MXFP8)
    u32 sb[8];
    (void)lb_row; (void)lb_half;
#pragma unroll
    for (u32 mi = 0u; mi < 8u; mi++) {
        const u32* sx_mr = sx_st[m_base + (mi << 3u) + g];
        sb[mi] = u32(reinterpret_cast<const u8*>(sx_mr)[b_off]);
        mx8_load_fb<SH>(sx_mr, w_base, t, fb[mi]);
    }
#else
    u32 sb[8];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 mr = m_base + (q << 4u) + lb_row, tmp[4];
        mx8_ldm4(tmp, &sx_st[mr][(((BLK << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
        fb[q << 1u][0] = tmp[0]; fb[q << 1u][1] = tmp[1];
        fb[(q << 1u) + 1u][0] = tmp[2]; fb[(q << 1u) + 1u][1] = tmp[3];
    }
    if constexpr (!USE_BB) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) sb[mi] = (sb4[mi] >> (BLK << 3u)) & 0xFFu;
    }
#endif

    u32 fa0[4], fa1[4], sa0, sa1;
#if defined(MM_MX8_PLANAR)
    (void)b_off; (void)w_base;
    u32 wp = (BLK << 3u) + t;
    const u32 *sw0 = sw_st[n_base + g], *sw1 = sw_st[n_base + g + 8u];
    fa0[0] = sw0[wp]; fa0[1] = sw1[wp]; fa0[2] = sw0[wp + 4u]; fa0[3] = sw1[wp + 4u];
    const u32 *sw2 = sw_st[n_base + 16u + g], *sw3 = sw_st[n_base + 24u + g];
    fa1[0] = sw2[wp]; fa1[1] = sw3[wp]; fa1[2] = sw2[wp + 4u]; fa1[3] = sw3[wp + 4u];
    sa0 = sa4[0]; sa1 = sa4[1];
#else
    (void)sa4;
    {
        u32 nr0 = n_base + g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa0 = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[b_off]);
        mx8_load_fa<SH>(sw0, sw1, w_base, t, fa0);
    }
    {
        u32 nr0 = n_base + 16u + g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa1 = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[b_off]);
        mx8_load_fa<SH>(sw0, sw1, w_base, t, fa1);
    }
#endif
#if defined(X_MXFP8)
    constexpr bool DO_BB = false; (void)sb4;
#else
    constexpr bool DO_BB = USE_BB;
#endif
#if defined(MM_MX8_PLANAR)
    constexpr u16 BA = BLK;
#else
    constexpr u16 BA = 0u;
#endif
    if constexpr (DO_BB) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) mx8_mma_bb<BLK, BA>(acc[0][mi], fa0, fb[mi], sa0, sb4[mi]);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) mx8_mma_bb<BLK, BA>(acc[1][mi], fa1, fb[mi], sa1, sb4[mi]);
    } else {
#if defined(MM_MX8_PLANAR)
        sa0 = (sa0 >> (BLK << 3u)) & 0xFFu; sa1 = (sa1 >> (BLK << 3u)) & 0xFFu;
#endif
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) mma::mma_mx8(acc[0][mi], fa0, fb[mi], sa0, sb[mi]);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) mma::mma_mx8(acc[1][mi], fa1, fb[mi], sa1, sb[mi]);
    }
}

template <u32 PH, bool USE_BB>
static __device__ __forceinline__ void mx8_phase_step(
    mx8_128_smem& sm, u32 st, u32 nxt_ch, bool has_nxt, bool s512,
    const u8* xq, const u8* xs, const u8* w, u32 m, u32 n, u32 k, u32 nblk, u64 row_bytes,
    u32 n0, u32 r0, u32 tid, u32 r0_t, u32 col16,
    u32 n_base, u32 m_base, u32 g, u32 t, u32 odd_g, u32 lb_row, u32 lb_half, float acc[2][8][4]) {
    if (has_nxt) {
        mx8_load_stage(sm, st ^ 1u, nxt_ch, xq, xs, w, m, n, k, nblk, row_bytes, n0, r0, tid, r0_t, col16, s512);
        matmul::cp_wait1();
    } else matmul::cp_wait0();
    prim::block_sync();
#if defined(X_MXFP8)
    const u32* sb4 = nullptr;
#else
    u32 sb4[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; mi++) sb4[mi] = sm.k.sxs[st][m_base + (mi << 3u) + g];
#endif
#if defined(MM_MX8_PLANAR)
    const u32 (*sw_sc)[36] = s512 ? sm.k.sw[((nxt_ch - 1u) >> 2u) & 1u] : sm.k.sw[st];
    u32 sc_w = 32u + (s512 ? PH : 0u), nr_o = (t & 1u) << 3u;
    u32 sa4[2] = {sw_sc[n_base + g + nr_o][sc_w], sw_sc[n_base + 16u + g + nr_o][sc_w]};
#else
    const u32* sa4 = nullptr;
#endif
    mx8_run_blk<PH, 0u, USE_BB>(sm.k.sw[st], sa4, sm.k.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    mx8_run_blk<PH, 1u, USE_BB>(sm.k.sw[st], sa4, sm.k.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    mx8_run_blk<PH, 2u, USE_BB>(sm.k.sw[st], sa4, sm.k.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    mx8_run_blk<PH, 3u, USE_BB>(sm.k.sw[st], sa4, sm.k.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    if (has_nxt) prim::block_sync();
}

template <bool SPLIT, bool USE_BB>
static __device__ __forceinline__ void fg_mxfp8_mx8(
    const float* xpre, const u8* w, const mx8_o_t* other, mx8_y_t* out,
    u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    extern __shared__ u8 raw_smem[];
    mx8_128_smem& sm = *reinterpret_cast<mx8_128_smem*>(raw_smem);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wn = warp & 3u, wm = warp >> 2u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 bx, by;
    matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << 7u, r0 = by << 7u;

    u32 chunks = k >> 8u, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 c2_0 = SPLIT ? (p * ch_per) : 0u, c2_1 = c2_0 + ch_per;
    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    const u8* xq = reinterpret_cast<const u8*>(xpre);
    const u8* xs = xq + u64(m) * k;
    u32 r0_t = tid >> 3u, col16 = tid & 7u;
    u32 n_base = wn << 5u, m_base = wm << 6u;
    u32 odd_g = ((k >> 8u) & 1u) & (g & 1u);
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;

    float acc[2][8][4];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    bool s512 = (k & 511u) == 0u;
    mx8_load_stage<true>(sm, 0u, c2_0 << 1u, xq, xs, w, m, n, k, nblk, row_bytes, n0, r0, tid, r0_t, col16, s512);
    for (u32 c2 = c2_0; c2 < c2_1; c2++) {
        u32 base = c2 << 1u;
        bool has_nxt = c2 + 1u < c2_1;
        if ((c2 & 1u) == 0u) {
            mx8_phase_step<0u, USE_BB>(sm, 0u, base + 1u, true, s512, xq, xs, w, m, n, k, nblk, row_bytes,
                               n0, r0, tid, r0_t, col16, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
            mx8_phase_step<1u, USE_BB>(sm, 1u, base + 2u, has_nxt, s512, xq, xs, w, m, n, k, nblk, row_bytes,
                               n0, r0, tid, r0_t, col16, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        } else {
            mx8_phase_step<2u, USE_BB>(sm, 0u, base + 1u, true, s512, xq, xs, w, m, n, k, nblk, row_bytes,
                               n0, r0, tid, r0_t, col16, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
            mx8_phase_step<3u, USE_BB>(sm, 1u, base + 2u, has_nxt, s512, xq, xs, w, m, n, k, nblk, row_bytes,
                               n0, r0, tid, r0_t, col16, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        }
    }
    prim::block_sync();
    mx8_epilogue_smem<8u, SPLIT>(sm.out, acc, other, out, m, n, r0, n0, p, mode, tid, wm, n_base, g, t);
}
#endif

#if defined(MM_MX8_PLANAR)
#define MX8_MM_DEF(NAME, BLK) extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, BLK) void NAME(const float* xpre, const u8* w, const mx8_o_t* other, mx8_y_t* out, u32 m, u32 n, u32 k, u32 mode) { TESSERA_PDL(); MX8_BODY((fg_mxfp8_mx8<false, (BLK < 2)>(xpre, w, other, out, m, n, k, mode, 1u)), ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode)); }
#define MX8_MM_SK_DEF(NAME, BLK) extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, BLK) void NAME(const float* xpre, const u8* w, const mx8_o_t* other, mx8_y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) { TESSERA_PDL(); MX8_BODY((fg_mxfp8_mx8<true, (BLK < 2)>(xpre, w, other, out, m, n, k, mode, ks)), ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks)); }
MX8_MM_DEF(tessera_mm_mxfp8p_mx8, MM_MX8_BLK)
MX8_MM_SK_DEF(tessera_mm_mxfp8p_mx8_sk, MM_MX8_SK_BLK)
#undef MX8_MM_DEF
#undef MX8_MM_SK_DEF
#else
// Blackwell native MXFP8 MMA matmul, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_BLK) void tessera_mm_mxfp8_mx8(
    const float* xpre, const u8* w, const mx8_o_t* other, mx8_y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    TESSERA_PDL(); MX8_BODY((fg_mxfp8_mx8<false, (MM_MX8_BLK < 2)>(xpre, w, other, out, m, n, k, mode, 1u)), ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode));
}
// Split-K Blackwell native MXFP8 MMA matmul, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_SK_BLK) void tessera_mm_mxfp8_mx8_sk(
    const float* xpre, const u8* w, const mx8_o_t* other, mx8_y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    TESSERA_PDL(); MX8_BODY((fg_mxfp8_mx8<true, (MM_MX8_SK_BLK < 2)>(xpre, w, other, out, m, n, k, mode, ks)), ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks));
}
#endif

// Split-K reduction with optional MXFP8 epilogue and output quantization.
extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_PREP_BLK) void tessera_mm_reduce_mx8(
    const float* part, const mx8_o_t* other, mx8_y_t* out, u32 m, u32 n, u32 ks, u32 mode) {
    TESSERA_PDL();
#if DTR_MX8
    u32 tid = threadIdx.x, row = blockIdx.y, col = (blockIdx.x * 256u + tid) << 2u;
    bool valid = row < m && col < n;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        u64 off = u64(row) * n + col, mn = u64(m) * n;
        for (u32 p = 0u; p < ks; p++) {
            float4 s = *reinterpret_cast<const float4*>(part + u64(p) * mn + off);
            v.x += s.x; v.y += s.y; v.z += s.z; v.w += s.w;
        }
        if (mode != 0u) v = mx8_apply_epi4(v, other, off, col, mode);
    }
#if defined(Y_MXFP8)
    mx8_store_blk4(v, out, row, n >> 5u, col, tid & 7u, valid);
#else
    if (valid) mma::store_y4(out + u64(row) * n + col, v);
#endif
#else
    (void)part; (void)other; (void)out; (void)m; (void)n; (void)ks; (void)mode;
#endif
}

#if defined(A_BF16)
using nmx_a_t = u16;
#else
using nmx_a_t = float;
#endif
#if defined(B_BF16)
using nmx_b_t = u16;
#else
using nmx_b_t = float;
#endif
#if defined(C_BF16)
using nmx_c_t = u16;
#else
using nmx_c_t = float;
#endif
#if defined(W_BF16)
using nmx_w_t = u16;
#else
using nmx_w_t = float;
#endif
#if defined(S_BF16)
using nmx_s_t = u16;
#else
using nmx_s_t = float;
#endif

static __device__ __forceinline__ float4 nmx_add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
static __device__ __forceinline__ float4 nmx_load_sum(
    const nmx_a_t* a, const nmx_b_t* b, const nmx_c_t* c, u64 off, u32 flags) {
    float4 s = mma::load_e4(a + off);
    if (flags & 1u) s = nmx_add4(s, mma::load_e4(b + off));
    if (flags & 2u) s = nmx_add4(s, mma::load_e4(c + off));
    return s;
}

// Fused RMS norm and optional add to OCP mxfp8.
extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_NORM_BLK) void tessera_norm_mxfp8(
    const nmx_a_t* a, const nmx_b_t* b, const nmx_c_t* c, const nmx_w_t* w, u8* out,
    nmx_s_t* sum_out, u32 rows, u32 width, float eps, u32 flags) {
    TESSERA_PDL();
#if DTR_MX8
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, trip = 0u;
    u64 row_off = u64(row) * width;
    float4 cache[8];
    float acc = 0.0f;
    for (u32 base = 0u; base < width; base += 1024u, trip++) {
        u32 col = base + (tid << 2u);
        if (col < width) {
            float4 s = nmx_load_sum(a, b, c, row_off + col, flags);
            if (flags & 8u) mma::store_e4(sum_out + row_off + col, s);
            if (trip < 8u) cache[trip] = s;
            acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        }
    }
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float wsum[8];
    if (lane == 0u) wsum[warp] = acc;
    prim::block_sync();
    float tot = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) tot += wsum[i];
    float inv = rsqrtf(tot / float(width) + eps);
    u32 nblk = width >> 5u;
    bool use_cache = width <= 8192u;
    trip = 0u;
    for (u32 base = 0u; base < width; base += 1024u, trip++) {
        u32 col = base + (tid << 2u);
        bool valid = col < width;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            if (use_cache) s = cache[trip];
            else if (flags & 16u) s = mma::load_e4(sum_out + row_off + col);
            else s = nmx_load_sum(a, b, c, row_off + col, flags);
            float4 gw = (flags & 4u) ? mma::load_e4(w + col) : make_float4(1.f, 1.f, 1.f, 1.f);
            s.x *= inv * gw.x; s.y *= inv * gw.y; s.z *= inv * gw.z; s.w *= inv * gw.w;
        }
        mx8_store_blk4(s, out, row, nblk, col, tid & 7u, valid);
    }
#else
    (void)a; (void)b; (void)c; (void)w; (void)out; (void)sum_out;
    (void)rows; (void)width; (void)eps; (void)flags;
#endif
}

#if DTR_MX8
struct alignas(16) mx8_r64_smem {
    union { u32 sw[64][132]; u32 sw128[2][64][36]; };
    u32 sx[2][64][32];
    u32 sxs[2][64];
};

static __device__ __forceinline__ void mx8_r64_load_sx_nc(
    u32 (*sx_buf)[32], u32* sxs_buf, const u8* xq, const u8* xs, u32 m, u32 k, u32 nblk,
    u32 r0, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    u32 k_off = st << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 mr = wr_row + dr;
        matmul::cp16(&sx_buf[mr][(wr_col ^ (mr & 7u)) << 2u],
                     xq + u64(r0 + mr) * k + k_off + (wr_col << 4u), r0 + mr < m);
    }
    if (tid < 64u) mx8_cp4(&sxs_buf[tid], xs + u64(r0 + tid) * nblk + (st << 2u), r0 + tid < m);
}

static __device__ __forceinline__ void mx8_r64_load_sx(
    u32 (*sx_buf)[32], u32* sxs_buf, const u8* xq, const u8* xs, u32 m, u32 k, u32 nblk,
    u32 r0, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    mx8_r64_load_sx_nc(sx_buf, sxs_buf, xq, xs, m, k, nblk, r0, st, tid, wr_row, wr_col);
    matmul::cp_commit();
}

template <u32 BLK>
static __device__ __forceinline__ void mx8_r64_blk(
    const u32* sw0, const u32* sw1, const u32 (*sx)[32], const u32 sxs_v[4],
    u32 base_w, u32 s_off, u32 m_base, u32 t, u32 lane, u32 lb_row, u32 lb_half, float acc[4][4]) {
    u32 a[4], fb[4][2];
#if defined(MM_MX8_PLANAR)
    u32 sa = u32(reinterpret_cast<const u8*>((lane & 1u) ? sw1 : sw0)[s_off + BLK]);
    u32 wp = base_w + (BLK << 3u) + t;
    a[0] = sw0[wp]; a[1] = sw1[wp]; a[2] = sw0[wp + 4u]; a[3] = sw1[wp + 4u];
#else
    (void)s_off;
    constexpr u32 OFF_B = BLK * 33u;
    constexpr u32 SH = ((OFF_B + 1u) & 3u) << 3u;
    constexpr u32 W_OFF = (OFF_B + 1u) >> 2u;
    u32 b_off = (base_w << 2u) + OFF_B;
    u32 sa = u32(reinterpret_cast<const u8*>((lane & 1u) ? sw1 : sw0)[b_off]);
    mx8_load_fa<SH>(sw0, sw1, base_w + W_OFF, t, a);
#endif
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 mr = m_base + (q << 4u) + lb_row, tmp[4];
        mx8_ldm4(tmp, &sx[mr][(((BLK << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
        fb[q << 1u][0] = tmp[0]; fb[q << 1u][1] = tmp[1];
        fb[(q << 1u) + 1u][0] = tmp[2]; fb[(q << 1u) + 1u][1] = tmp[3];
    }
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) mx8_mma_bb<BLK>(acc[ti], a, fb[ti], sa, sxs_v[ti]);
}

static __device__ __forceinline__ void mx8_r64_step(
    const u32* sw0, const u32* sw1, const u32 (*sx_buf)[32], const u32* sxs_buf, u32 base_w,
    u32 s_off, u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
    u32 sxs_v[4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) sxs_v[ti] = sxs_buf[m_base + (ti << 3u) + g];
    mx8_r64_blk<0u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<1u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<2u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<3u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
}

#if defined(MM_MX8_PLANAR)
static __device__ __forceinline__ void mx8_r64_load_swp(
    u32 (*sw_buf)[36], const u8* wc, const u8* ws, u32 n, u32 n0, u32 k, u32 nblk, u32 st,
    u32 tid, u32 wr_row, u32 wr_col) {
    u64 coff = (u64(st) << 7u) + (wr_col << 4u);
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = wr_row + dr;
        bool ok = n0 + nr < n;
        matmul::cp16(&sw_buf[nr][wr_col << 2u], ok ? (wc + u64(n0 + nr) * k + coff) : wc, ok);
    }
    if (tid < 64u) mx8_cp4(&sw_buf[tid][32u], ws + u64(n0 + tid) * nblk + (u64(st) << 2u), n0 + tid < n);
    matmul::cp_commit();
}

template <bool EVICT, bool K512>
static __device__ __forceinline__ void mx8_r64_load_s512p(
    const u8* wc, const u8* ws, u32 n0, u32 n, u32 k, u32 nblk, u32 ch, bool half, u32 tid,
    u32 warp, u32 lane, u64 pol, uint4 (&cur)[8], uint4& tail) {
    u64 coff = (u64(ch) << 8u) + (u64(lane) << 4u);
    bool col_ok = K512 || !half || (lane < 16u);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 nr = warp + (i << 3u);
        const u8* p = wc + u64(n0 + nr) * k + coff;
        cur[i] = (col_ok && n0 + nr < n) ? (EVICT ? matmul::ld_evict4(p, pol) : matmul::ld_nc4(p)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64u && n0 + tid < n) {
        const u8* tp = ws + u64(n0 + tid) * nblk + (u64(ch) << 3u);
        if constexpr (K512) tail = EVICT ? matmul::ld_evict4(tp, pol) : matmul::ld_nc4(tp);
        else {
            uint2 lo = matmul::ld_nc2(tp), hi = half ? make_uint2(0u, 0u) : matmul::ld_nc2(tp + 8u);
            tail = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else tail = make_uint4(0u, 0u, 0u, 0u);
}
#endif

static __device__ __forceinline__ void mx8_r64_load_stage(
    mx8_r64_smem& sm, u32 dst, const u8* xq, const u8* xs, const u8* w, u32 m, u32 n, u32 k,
    u32 nblk, u32 r0, u32 n0, u32 row_bytes, u64 w_total, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    mx8_r64_load_sx_nc(sm.sx[dst], sm.sxs[dst], xq, xs, m, k, nblk, r0, st, tid, wr_row, wr_col);
#if defined(MM_MX8_PLANAR)
    (void)row_bytes; (void)w_total;
    mx8_r64_load_swp(sm.sw128[dst], w + 128u, fg_mxfp8p_scales(w), n, n0, k, nblk, st, tid, wr_row, wr_col);
#else
    fg_mx64_load_sw(sm.sw128[dst], w, n, n0, row_bytes, w_total, st, tid, wr_row, wr_col);
#endif
}

static __device__ __forceinline__ void mx8_r64_sub(
    const u32* sw0, const u32* sw1, const u32 (*sx)[32], const u32* sxs, u32 sub,
    u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
#if defined(MM_MX8_PLANAR)
    mx8_r64_step(sw0, sw1, sx, sxs, sub << 5u, 512u + (sub << 2u), m_base, g, t, lane, lb_row, lb_half, acc);
#else
    mx8_r64_step(sw0, sw1, sx, sxs, sub * 33u, 0u, m_base, g, t, lane, lb_row, lb_half, acc);
#endif
}

static __device__ __forceinline__ void mx8_r64_k128(
    mx8_r64_smem& sm, const u8* xq, const u8* xs, const u8* w, u32 m, u32 n, u32 k, u32 nblk,
    u32 r0, u32 n0, u32 row_bytes, u32 ch0, u32 ch1, u32 tid, u32 wr_row, u32 wr_col, u32 n_base,
    u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
    u32 st0 = ch0 << 1u, st1 = ch1 << 1u;
    u64 w_total = u64(n) * row_bytes;
    u32 odd_g = ((k >> 8u) & 1u) & (g & 1u);
    mx8_r64_load_stage(sm, 0u, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, w_total, st0, tid, wr_row, wr_col);
    for (u32 s = st0; s < st1; s++) {
        u32 buf = (s - st0) & 1u;
        bool more = s + 1u < st1;
        if (more) {
            mx8_r64_load_stage(sm, buf ^ 1u, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, w_total, s + 1u, tid, wr_row, wr_col);
            matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if (r0 + m_base < m) {
            const u32 *b0 = sm.sw128[buf][n_base + g], *b1 = sm.sw128[buf][n_base + g + 8u];
#if defined(MM_MX8_PLANAR)
            (void)odd_g;
            u32 bw = 0u, so = 128u;
#else
            u32 bw = (s & 3u) ^ (odd_g << 1u), so = 0u;
#endif
            mx8_r64_step(b0, b1, sm.sx[buf], sm.sxs[buf], bw, so, m_base, g, t, lane, lb_row, lb_half, acc);
        }
        if (more) prim::block_sync();
    }
}

template <bool SPLIT, bool FUSED, bool K512>
static __device__ __forceinline__ void mx8_r64_s512(
    const float* xpre, const u8* w, const mma::o_t* other, mma::y_t* out, float* part, u32* cnt,
    u32 m, u32 n, u32 k, u32 mode, u32 ks, u32 bx = blockIdx.x) {
    extern __shared__ u8 raw_smem[];
    mx8_r64_smem& sm = *reinterpret_cast<mx8_r64_smem*>(raw_smem);
    __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, wn = warp & 3u, nb = (n + 63u) >> 6u, r0 = blockIdx.y << 6u;
    fg_mx_tile tl = fg_mx_tile_init<6u, SPLIT>(bx, nb, k, ks);
    u32 ob = tl.ob, p = tl.p, n0 = tl.n0, ch0 = tl.ch0, ch1 = tl.ch1, nblk = k >> 5u;
    u64 row_bytes = tl.row_bytes;
    const u8 *xq = reinterpret_cast<const u8*>(xpre), *xs = xq + u64(m) * k;
    u32 n_base = wn << 4u, m_base = wm << 5u, wr_row = tid >> 3u, wr_col = tid & 7u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    float acc[4][4] = {};
#if defined(MM_MX8_PLANAR)
    constexpr bool USE_K128 = !K512 && SPLIT;
#else
    constexpr bool USE_K128 = !K512;
#endif
    if constexpr (USE_K128) {
        mx8_r64_k128(sm, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, ch0, ch1, tid, wr_row, wr_col, n_base, m_base, g, t, lane, lb_row, lb_half, acc);
    } else {
        u64 pol = (MM_MX8_EVICT != 0) ? fg_evict_pol() : 0ull;
        uint4 cur[8], tail;
#if defined(MM_MX8_PLANAR)
        (void)row_bytes;
        const u8 *wc = w + 128u, *ws = fg_mxfp8p_scales(w);
        mx8_r64_load_s512p<(MM_MX8_EVICT != 0), K512>(wc, ws, n0, n, k, nblk, ch0, !K512 && (ch0 + 1u == ch1), tid, warp, lane, pol, cur, tail);
#else
        u64 off = u64(ch0 >> 1u) * 528ull;
        fg_mx64_load_s512<(MM_MX8_EVICT != 0)>(w, n0, n, row_bytes, off, tid, warp, lane, pol, cur, tail);
#endif
        const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
            bool half = !K512 && (ch + 1u == ch1);
            if (ch > ch0) prim::block_sync();
            fg_mx64_store_s512(sm.sw, tid, warp, lane, cur, tail);
            mx8_r64_load_sx(sm.sx[0], sm.sxs[0], xq, xs, m, k, nblk, r0, ch << 1u, tid, wr_row, wr_col);
            mx8_r64_load_sx(sm.sx[1], sm.sxs[1], xq, xs, m, k, nblk, r0, (ch << 1u) + 1u, tid, wr_row, wr_col);
            matmul::cp_wait1();
            prim::block_sync();
            if (ch + 2u < ch1) {
#if defined(MM_MX8_PLANAR)
                mx8_r64_load_s512p<(MM_MX8_EVICT != 0), K512>(wc, ws, n0, n, k, nblk, ch + 2u, !K512 && (ch + 3u == ch1), tid, warp, lane, pol, cur, tail);
#else
                fg_mx64_load_s512<(MM_MX8_EVICT != 0)>(w, n0, n, row_bytes, off += 528ull, tid, warp, lane, pol, cur, tail);
#endif
            }
            u32 base_st = ch << 1u;
            if (r0 + m_base < m) mx8_r64_sub(sw0, sw1, sm.sx[0], sm.sxs[0], 0u, m_base, g, t, lane, lb_row, lb_half, acc);
            if (half) {
                matmul::cp_wait0(); prim::block_sync();
                if (r0 + m_base < m) mx8_r64_sub(sw0, sw1, sm.sx[1], sm.sxs[1], 1u, m_base, g, t, lane, lb_row, lb_half, acc);
                break;
            }
#pragma unroll
            for (u32 sub = 1u; sub < 4u; sub++) {
                u32 xb = sub & 1u;
                if (sub < 3u) {
                    prim::block_sync();
                    mx8_r64_load_sx(sm.sx[xb ^ 1u], sm.sxs[xb ^ 1u], xq, xs, m, k, nblk, r0, base_st + sub + 1u, tid, wr_row, wr_col);
                    matmul::cp_wait1();
                } else matmul::cp_wait0();
                prim::block_sync();
                if (r0 + m_base < m) mx8_r64_sub(sw0, sw1, sm.sx[xb], sm.sxs[xb], sub, m_base, g, t, lane, lb_row, lb_half, acc);
            }
        }
    }
    fg_r64_store<SPLIT, FUSED>(acc, other, out, part, cnt, m, n, n0, r0, n_base, m_base, g, t, ob, nb, p, ks, mode, is_last);
}

template <bool SPLIT, bool K512>
static __device__ __forceinline__ void mx8_r64_multi_run(
    const float* xpre, fg_mx_pick pk, float* part, u32* cnt, u32 m, u32 k, u32 ks) {
    float* p_ptr = SPLIT ? (part + u64(pk.ob_base) * ks * (u64(m) << 6u)) : nullptr;
    u32* c_ptr = SPLIT ? (cnt + pk.ob_base) : nullptr;
    u32 bx_l = SPLIT ? (pk.p * (pk.n >> 6u) + pk.ob_l) : pk.ob_l;
    mx8_r64_s512<SPLIT, SPLIT, K512>(xpre, pk.w, nullptr, pk.y, p_ptr, c_ptr, m, pk.n, k, 0u, ks,
                                     bx_l);
}
#endif

#define MX8_R64_DEF(NAME, K512) \
    extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_R64_BLK) void NAME( \
        const float* xpre, const u8* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) { \
        TESSERA_PDL(); MX8_BODY((mx8_r64_s512<false, false, K512>(xpre, w, other, out, nullptr, nullptr, m, n, k, mode, 1u)), \
            ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode)); }
#define MX8_R64_SK_DEF(NAME, K512) \
    extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_R64_BLK) void NAME( \
        const float* xpre, const u8* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) { \
        TESSERA_PDL(); MX8_BODY((mx8_r64_s512<true, false, K512>(xpre, w, other, out, nullptr, nullptr, m, n, k, mode, ks)), \
            ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks)); }
// Pre-quantized 64x64 MXFP8 matmul for small batches.
#if defined(MM_MX8_PLANAR)
MX8_R64_DEF(tessera_mm_mxfp8p_r64_mx8, true)
MX8_R64_DEF(tessera_mm_mxfp8p_r64_mx8_k256, false)
MX8_R64_SK_DEF(tessera_mm_mxfp8p_r64_mx8_sk, true)
MX8_R64_SK_DEF(tessera_mm_mxfp8p_r64_mx8_k256_sk, false)
#else
MX8_R64_DEF(tessera_mm_mxfp8_r64_mx8, true)
MX8_R64_DEF(tessera_mm_mxfp8_r64_mx8_k256, false)
MX8_R64_SK_DEF(tessera_mm_mxfp8_r64_mx8_sk, true)
MX8_R64_SK_DEF(tessera_mm_mxfp8_r64_mx8_k256_sk, false)
#define MX8_R64_M2_DEF(NAME, SPLIT, K512, EP, PART, CNT, KS, EU) \
    extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_R64_BLK) void NAME( \
        const float* xpre, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1, u32 m, u32 n0, u32 n1, u32 k EP) { \
        MX8_BODY((mx8_r64_multi_run<SPLIT, K512>(xpre, fg_mx_pick_m2<6u, SPLIT>(w0, w1, y0, y1, n0, n1), PART, CNT, m, k, KS)), \
            ((void)xpre, (void)w0, (void)w1, (void)y0, (void)y1, (void)m, (void)n0, (void)n1, (void)k EU)); }
#define MX8_R64_M3_DEF(NAME, SPLIT, K512, EP, PART, CNT, KS, EU) \
    extern "C" __global__ __launch_bounds__(MM_MX8_THREADS, MM_MX8_R64_BLK) void NAME( \
        const float* xpre, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1, mma::y_t* y2, \
        u32 m, u32 n0, u32 n1, u32 n2, u32 k EP) { \
        MX8_BODY((mx8_r64_multi_run<SPLIT, K512>(xpre, fg_mx_pick_m3<6u, SPLIT>(w0, w1, w2, y0, y1, y2, n0, n1, n2), PART, CNT, m, k, KS)), \
            ((void)xpre, (void)w0, (void)w1, (void)w2, (void)y0, (void)y1, (void)y2, (void)m, (void)n0, (void)n1, (void)n2, (void)k EU)); }
#define MX8_R64_SK_P , u32 ks, float* part, u32* cnt
#define MX8_R64_SK_U , (void)ks, (void)part, (void)cnt
MX8_R64_M2_DEF(tessera_mm_mxfp8_r64_mx8_m2, false, true, , nullptr, nullptr, 1u, )
MX8_R64_M3_DEF(tessera_mm_mxfp8_r64_mx8_m3, false, true, , nullptr, nullptr, 1u, )
MX8_R64_M2_DEF(tessera_mm_mxfp8_r64_mx8_k256_m2, false, false, , nullptr, nullptr, 1u, )
MX8_R64_M3_DEF(tessera_mm_mxfp8_r64_mx8_k256_m3, false, false, , nullptr, nullptr, 1u, )
MX8_R64_M2_DEF(tessera_mm_mxfp8_r64_mx8_m2_sk, true, true, MX8_R64_SK_P, part, cnt, ks, MX8_R64_SK_U)
MX8_R64_M3_DEF(tessera_mm_mxfp8_r64_mx8_m3_sk, true, true, MX8_R64_SK_P, part, cnt, ks, MX8_R64_SK_U)
MX8_R64_M2_DEF(tessera_mm_mxfp8_r64_mx8_k256_m2_sk, true, false, MX8_R64_SK_P, part, cnt, ks, MX8_R64_SK_U)
MX8_R64_M3_DEF(tessera_mm_mxfp8_r64_mx8_k256_m3_sk, true, false, MX8_R64_SK_P, part, cnt, ks, MX8_R64_SK_U)
#undef MX8_R64_SK_U
#undef MX8_R64_SK_P
#undef MX8_R64_M3_DEF
#undef MX8_R64_M2_DEF
#endif
#undef MX8_R64_SK_DEF
#undef MX8_R64_DEF
#undef MX8_BODY

#endif
