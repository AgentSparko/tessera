// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MNG_LANES
#define MNG_LANES 32u
#endif

static inline float mng_load_1(device const uchar *w, uint idx, bool bf16) {
    if (bf16) {
        return as_type<float>(uint(((device const ushort *)w)[idx]) << 16u);
    }
    return ((device const float *)w)[idx];
}

static inline float4 mng_load_w4(device const uchar *w, uint col, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)w + col);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)w + col);
}

static inline float4 mng_gate4(float4 z, bool silu) {
    float4 sig = 1.0f / (1.0f + exp(-z));
    return silu ? (z * sig) : sig;
}

static inline float mng_absmax4(float4 v) {
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

#ifndef MNG_RESID_FLAGS
#define MNG_RESID_FLAGS 0u
#endif
#ifndef MNG_POST_SLOTS
#define MNG_POST_SLOTS 0u
#endif

static inline ushort4 mng_f32_to_bf16_4(float4 v) {
    uint4 u = as_type<uint4>(v);
    bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    uint4 bias = 0x7FFFu + ((u >> 16u) & 1u);
    uint4 rounded = (u + bias) >> 16u;
    return ushort4(select(rounded, (u >> 16u) | 0x0040u, is_nan));
}

template <uint FMT>
static inline float mng_load_fmt1(device const uchar *p) {
    if constexpr (FMT == 0u) return *(device const float *)p;
    else if constexpr (FMT == 1u) return as_type<float>(uint(*(device const ushort *)p) << 16u);
    else return float(*(device const half *)p);
}

template <uint FMT>
static inline float4 mng_load_fmt4(device const uchar *p, ulong idx) {
    if constexpr (FMT == 0u) return *(device const float4 *)((device const float *)p + idx);
    else if constexpr (FMT == 1u) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)p + idx);
        return as_type<float4>(uint4(u) << 16u);
    } else return float4(*(device const half4 *)((device const half *)p + idx));
}

template <uint FMT>
static inline void mng_store_fmt4(device uchar *p, ulong idx, float4 v) {
    if constexpr (FMT == 0u) {
        *(device float4 *)((device float *)p + idx) = v;
    } else if constexpr (FMT == 1u) {
        *(device ushort4 *)((device ushort *)p + idx) = mng_f32_to_bf16_4(v);
    } else {
        *(device half4 *)((device half *)p + idx) = half4(v);
    }
}

template <uint ITERS>
static inline float mng_safe_inv_reg(thread float4 (&v)[ITERS], float ss, float inv_w, float eps) {
    float mean_sq = simd_sum(ss) * inv_w + eps;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) return rsqrt(mean_sq);
    float am = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < ITERS; i++) am = max(am, mng_absmax4(v[i]));
    float amax = simd_max(am);
    if (amax > 0.0f && isfinite(amax)) {
        float ss2 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < ITERS; i++) {
            v[i] /= amax;
            ss2 += dot(v[i], v[i]);
        }
        return rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
    }
    return rsqrt(mean_sq);
}

template <uint SIMDS>
static inline void mng_body(
    device const float *x, device const uchar *w, device const float *z,
    device float *out, float eps, uint rows, uint width, uint flags,
    uint tg, uint tid) {
    uint row = tg * SIMDS + (tid >> 5u);
    if (row >= rows) return;
    uint lane = tid & 31u;
    ulong base = ulong(row) * width;
    float inv_w = 1.0f / float(width);
    bool silu = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;

    if (width == MNG_LANES * 4u) {
        uint col = lane << 2u;
        float4 xv = *(device const float4 *)(x + base + col);
        float4 zv = *(device const float4 *)(z + base + col);
        float4 wv = mng_load_w4(w, col, w_bf16);
        float mean_sq = simd_sum(dot(xv, xv)) * inv_w + eps;
        float inv;
        if (isfinite(mean_sq) && mean_sq > 1e-30f) {
            inv = rsqrt(mean_sq);
        } else {
            float amax = simd_max(mng_absmax4(xv));
            if (amax > 0.0f && isfinite(amax)) {
                xv /= amax;
                inv = rsqrt(simd_sum(dot(xv, xv)) * inv_w + (eps / amax) / amax);
            } else {
                inv = rsqrt(mean_sq);
            }
        }
        *(device float4 *)(out + base + col) = ((xv * inv) * wv) * mng_gate4(zv, silu);
        return;
    }

    float ss = 0.0f;
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = *(device const float4 *)(x + base + col);
        ss += dot(xv, xv);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv;
    float pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrt(mean_sq);
    } else {
        float am = 0.0f;
        for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
            am = max(am, mng_absmax4(*(device const float4 *)(x + base + col)));
        }
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
                float4 xv = *(device const float4 *)(x + base + col) / amax;
                ss2 += dot(xv, xv);
            }
            pre = amax;
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        } else {
            inv = rsqrt(mean_sq);
        }
    }
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = *(device const float4 *)(x + base + col);
        if (pre != 0.0f) xv /= pre;
        float4 zv = *(device const float4 *)(z + base + col);
        float4 wv = mng_load_w4(w, col, w_bf16);
        *(device float4 *)(out + base + col) = ((xv * inv) * wv) * mng_gate4(zv, silu);
    }
}

static inline float4 mng_post_elem(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, ulong idx, uint g_off, uint col, uint head_dim,
    bool silu, bool has_d, bool d_bf16) {
    float4 sv = *(device const float4 *)(scan + idx);
    if (has_d) {
        float dv = mng_load_1(d_vec, (g_off + col) / head_dim, d_bf16);
        sv = fma(*(device const float4 *)(x + idx), dv, sv);
    }
    return sv * mng_gate4(*(device const float4 *)(gate + idx), silu);
}

// Single-pass register-resident grouped norm-after-gate for small widths.
template <uint ITERS>
static inline void mng_post_reg(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, device const uchar *w, device float *out,
    ulong base, uint g_off, uint head_dim, float eps, float inv_w,
    uint lane, bool silu, bool w_bf16, bool has_d, bool d_bf16) {
    float4 v[ITERS];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < ITERS; i++) {
        uint col = i * (MNG_LANES * 4u) + (lane << 2u);
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        v[i] = prod;
        ss += dot(prod, prod);
    }
    float inv = mng_safe_inv_reg<ITERS>(v, ss, inv_w, eps);
    #pragma unroll
    for (uint i = 0u; i < ITERS; i++) {
        uint col = i * (MNG_LANES * 4u) + (lane << 2u);
        float4 wv = mng_load_w4(w, g_off + col, w_bf16);
        *(device float4 *)(out + base + col) = (v[i] * inv) * wv;
    }
}

// Fused grouped `rms((scan + x * D) * gate(z)) * w`.
template <uint SIMDS>
static inline void mng_post_body(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, device const uchar *w, device float *out,
    float eps, uint rows, uint groups, uint width, uint head_dim, uint flags,
    uint tg, uint tid) {
    uint gid = tg * SIMDS + (tid >> 5u);
    if (gid >= rows * groups) return;
    uint lane = tid & 31u;
    uint row = gid / groups;
    uint g = gid - row * groups;
    uint g_off = g * width;
    ulong base = ulong(row) * (groups * width) + g_off;
    float inv_w = 1.0f / float(width);
    bool silu = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;
    bool has_d = (flags & 4u) != 0u;
    bool d_bf16 = (flags & 8u) != 0u;

    if (width == MNG_LANES * 16u) {
        mng_post_reg<4u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }
    if (width == MNG_LANES * 8u) {
        mng_post_reg<2u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }
    if (width == MNG_LANES * 4u) {
        mng_post_reg<1u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }

    float ss = 0.0f;
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        ss += dot(prod, prod);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv;
    float pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrt(mean_sq);
    } else {
        float am = 0.0f;
        for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
            float4 prod = mng_post_elem(
                scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
            am = max(am, mng_absmax4(prod));
        }
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
                float4 p = mng_post_elem(
                    scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16) / amax;
                ss2 += dot(p, p);
            }
            pre = amax;
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        } else {
            inv = rsqrt(mean_sq);
        }
    }
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        if (pre != 0.0f) prod /= pre;
        float4 wv = mng_load_w4(w, g_off + col, w_bf16);
        *(device float4 *)(out + base + col) = (prod * inv) * wv;
    }
}

#define MNG_POST_ARGS                                                                        \
    device const float *scan [[buffer(0)]], device const float *x [[buffer(1)]],             \
    device const uchar *d_vec [[buffer(2)]], device const float *gate [[buffer(3)]],         \
    device const uchar *w [[buffer(4)]], device float *out [[buffer(5)]],                    \
    constant float &eps [[buffer(6)]], constant uint &rows [[buffer(7)]],                    \
    constant uint &groups [[buffer(8)]], constant uint &width [[buffer(9)]],                 \
    constant uint &head_dim [[buffer(10)]], constant uint &flags [[buffer(11)]],             \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void mng_post_w1(MNG_POST_ARGS) {
    mng_post_body<1u>(scan, x, d_vec, gate, w, out, eps, rows, groups, width, head_dim, flags, tg, tid);
}

kernel void mng_post_w4(MNG_POST_ARGS) {
    mng_post_body<4u>(scan, x, d_vec, gate, w, out, eps, rows, groups, width, head_dim, flags, tg, tid);
}

kernel void mng_w1(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const float *z [[buffer(2)]], device float *out [[buffer(3)]],
    constant float &eps [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &width [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mng_body<1u>(x, w, z, out, eps, rows, width, flags, tg, tid);
}

kernel void mng_w4(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const float *z [[buffer(2)]], device float *out [[buffer(3)]],
    constant float &eps [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &width [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mng_body<4u>(x, w, z, out, eps, rows, width, flags, tg, tid);
}

template <uint FLAGS>
static inline void mng_resid_write4(
    device const uchar *w, device const uchar *res, device uchar *out,
    ulong base, uint col, float4 normed, float sc) {
    float4 y = normed * mng_load_fmt4<(FLAGS >> 2u) & 3u>(w, col);
    if constexpr ((FLAGS & (1u << 11u)) != 0u) {
        y += mng_load_fmt4<(FLAGS >> 4u) & 3u>(res, base + col);
    }
    if constexpr ((FLAGS & (1u << 12u)) != 0u) y *= sc;
    mng_store_fmt4<(FLAGS >> 8u) & 3u>(out, base + col, y);
}

template <uint X_FMT, bool HAS_PRE>
static inline float4 mng_load_scaled4(device const uchar *x, ulong idx, float pre_scale) {
    float4 xv = mng_load_fmt4<X_FMT>(x, idx);
    if constexpr (HAS_PRE) xv *= pre_scale;
    return xv;
}

template <uint SIMDS, uint FLAGS, uint SLOTS>
static inline void mng_resid_body(
    device const uchar *x, device const uchar *w, device const uchar *res,
    device const uchar *scalar, device uchar *out, float eps, float pre_scale,
    uint rows, uint width, uint tg, uint tid) {
    uint row = tg * SIMDS + (tid >> 5u);
    if (row >= rows) return;
    uint lane = tid & 31u;
    ulong base = ulong(row) * width;
    float inv_w = 1.0f / float(width);
    constexpr uint X_FMT = FLAGS & 3u;
    constexpr bool HAS_PRE = (FLAGS & (1u << 10u)) != 0u;
    constexpr bool HAS_SC = (FLAGS & (1u << 12u)) != 0u;
    float sc = HAS_SC ? mng_load_fmt1<(FLAGS >> 6u) & 3u>(scalar) : 1.0f;
    if constexpr (SLOTS > 0u) {
        float4 v[SLOTS];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < SLOTS; i++) {
            uint col = i * (MNG_LANES * 4u) + (lane << 2u);
            float4 xv = mng_load_scaled4<X_FMT, HAS_PRE>(x, base + col, pre_scale);
            v[i] = xv;
            ss += dot(xv, xv);
        }
        float inv = mng_safe_inv_reg<SLOTS>(v, ss, inv_w, eps);
        #pragma unroll
        for (uint i = 0u; i < SLOTS; i++) {
            uint col = i * (MNG_LANES * 4u) + (lane << 2u);
            mng_resid_write4<FLAGS>(w, res, out, base, col, v[i] * inv, sc);
        }
        return;
    }
    float ss = 0.0f;
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = mng_load_scaled4<X_FMT, HAS_PRE>(x, base + col, pre_scale);
        ss += dot(xv, xv);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv = rsqrt(mean_sq);
    float norm_scale = 0.0f;
    if (!isfinite(mean_sq) || mean_sq <= 1e-30f) {
        float am = 0.0f;
        for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
            am = max(am, mng_absmax4(mng_load_scaled4<X_FMT, HAS_PRE>(x, base + col, pre_scale)));
        }
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
                float4 xv = mng_load_scaled4<X_FMT, HAS_PRE>(x, base + col, pre_scale) / amax;
                ss2 += dot(xv, xv);
            }
            norm_scale = amax;
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        }
    }
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = mng_load_scaled4<X_FMT, HAS_PRE>(x, base + col, pre_scale);
        if (norm_scale != 0.0f) xv /= norm_scale;
        mng_resid_write4<FLAGS>(w, res, out, base, col, xv * inv, sc);
    }
}

#define MNG_RESID_ARGS                                                                       \
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],                \
    device const uchar *res [[buffer(2)]], device const uchar *scalar [[buffer(3)]],         \
    device uchar *out [[buffer(4)]], constant float &eps [[buffer(5)]],                      \
    constant float &pre_scale [[buffer(6)]], constant uint &rows [[buffer(7)]],              \
    constant uint &width [[buffer(8)]],                                                      \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void mng_resid_w1(MNG_RESID_ARGS) {
    mng_resid_body<1u, MNG_RESID_FLAGS, MNG_POST_SLOTS>(
        x, w, res, scalar, out, eps, pre_scale, rows, width, tg, tid);
}

kernel void mng_resid_w4(MNG_RESID_ARGS) {
    mng_resid_body<4u, MNG_RESID_FLAGS, MNG_POST_SLOTS>(
        x, w, res, scalar, out, eps, pre_scale, rows, width, tg, tid);
}
