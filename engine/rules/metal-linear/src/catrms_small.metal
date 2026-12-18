#include <metal_stdlib>
using namespace metal;

template <uint NT>
static inline float cr_sum(float v, uint tid, threadgroup float *tmp) {
    constexpr uint NSG = NT / 32u;
    float s = simd_sum(v);
    if ((tid & 31u) == 0u) tmp[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = tmp[0];
    #pragma unroll
    for (uint i = 1u; i < NSG; i++) tot += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

template <uint NT>
static inline uint cr_max_u(uint v, uint tid, threadgroup uint *utmp) {
    constexpr uint NSG = NT / 32u;
    uint s = simd_max(v);
    if ((tid & 31u) == 0u) utmp[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = utmp[0];
    #pragma unroll
    for (uint i = 1u; i < NSG; i++) tot = max(tot, utmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// Bit test: fast math may fold `isfinite`.
static inline bool cr_finite(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

// Bit-level scale by 2^126 avoiding subnormal FTZ.
static inline float cr_scale_up126(float x) {
    uint u = as_type<uint>(x);
    uint sgn = u & 0x80000000u;
    uint mag = u & 0x7FFFFFFFu;
    if (mag == 0u) return 0.0f;
    if (mag < 0x00800000u) {
        float m = as_type<float>(0x3F800000u | mag) - 1.0f;
        return as_type<float>(sgn | as_type<uint>(m));
    }
    return as_type<float>(u + (126u << 23u));
}

static inline float4 cr_scale_up126_4(float4 v) {
    return float4(
        cr_scale_up126(v.x),
        cr_scale_up126(v.y),
        cr_scale_up126(v.z),
        cr_scale_up126(v.w));
}

static inline float cr_sqrt_eps(float eps) {
    uint u = as_type<uint>(eps);
    if ((u & 0x7FFFFFFFu) == 0u) return 0.0f;
    if (u < 0x00800000u) {
        float s = as_type<float>(0x3F800000u | u) - 1.0f;
        return precise::sqrt(s) * 1.0842021724855044e-19f;
    }
    return precise::sqrt(eps);
}

// Scaled dot for extreme overflow, underflow, or subnormal inputs.
template <uint NT>
static inline float cr_dot_scaled(
    device const float *xp,
    device const bfloat *wp,
    uint ks,
    float eps,
    uint tid,
    threadgroup float *tmp,
    threadgroup uint *utmp) {
    uint max_u = 0u;
    for (uint ko = tid * 4u; ko < ks; ko += NT * 4u) {
        float4 v = *(device const float4 *)(xp + ko);
        uint4 u = as_type<uint4>(v) & 0x7FFFFFFFu;
        max_u = max(max_u, max(max(u.x, u.y), max(u.z, u.w)));
    }
    uint rmx_u = cr_max_u<NT>(max_u, tid, utmp);
    if (rmx_u == 0u) {
        return ((as_type<uint>(eps) & 0x7FFFFFFFu) != 0u)
            ? 0.0f
            : as_type<float>(0x7FC00000u);
    }
    if (rmx_u >= 0x7F800000u) {
        return as_type<float>(0x7FC00000u);
    }
    bool tiny = (rmx_u < 0x20000000u);
    float rmx = as_type<float>(rmx_u);
    float rmx_s = tiny ? cr_scale_up126(rmx) : rmx;
    float sq = 0.0f;
    for (uint ko = tid * 4u; ko < ks; ko += NT * 4u) {
        float4 v = *(device const float4 *)(xp + ko);
        float4 vs = tiny ? cr_scale_up126_4(v) : v;
        float4 s = precise::divide(vs, rmx_s);
        sq += dot(s, s);
    }
    float rsq = cr_sum<NT>(sq, tid, tmp);
    float seps = cr_sqrt_eps(eps);
    bool eps_huge = tiny && (as_type<uint>(seps) >= 0x3F800000u);
    float seps_s = (tiny && !eps_huge) ? cr_scale_up126(seps) : seps;
    bool by_max = !eps_huge && (rmx_s >= seps_s);
    float norm_s = by_max ? rmx_s : seps_s;
    float scale;
    if (eps_huge) {
        scale = 1.17549435e-38f;
    } else if (by_max) {
        float r = precise::divide(seps_s, rmx_s);
        scale = precise::rsqrt(rsq / float(ks) + r * r);
    } else {
        float r = precise::divide(rmx_s, seps_s);
        scale = precise::rsqrt((rsq / float(ks)) * (r * r) + 1.0f);
    }
    float acc = 0.0f;
    for (uint ko = tid * 4u; ko < ks; ko += NT * 4u) {
        float4 v = *(device const float4 *)(xp + ko);
        float4 vs = tiny ? cr_scale_up126_4(v) : v;
        float4 xv = precise::divide(vs, norm_s) * scale;
        float4 wv = float4(*(device const bfloat4 *)(wp + ko));
        acc += dot(xv, wv);
    }
    return cr_sum<NT>(acc, tid, tmp);
}

// Single-pass 2D-grid small-M CatRms via RMS linearity.
template <uint NT>
static inline void catrms_small_body(
    device const float *xa,
    device const float *xb,
    device const bfloat *w,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint ka,
    uint post,
    float eps,
    uint a_off,
    uint a_stride,
    uint b_off,
    uint b_stride,
    uint3 tg,
    uint tid,
    threadgroup float *tmp,
    threadgroup uint *utmp,
    threadgroup float *red) {
    constexpr uint NSG = NT / 32u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col = tg.x;
    uint row = tg.y;
    if (col >= n || row >= m) return;
    uint kb = k - ka;
    device const float *xap = xa + ulong(row) * a_stride + a_off;
    device const float *xbp = xb + ulong(row) * b_stride + b_off;
    device const bfloat *wc = w + ulong(col) * k;

    float sq_a = 0.0f;
    float da = 0.0f;
    for (uint ko = tid * 4u; ko < ka; ko += NT * 4u) {
        float4 xv = *(device const float4 *)(xap + ko);
        float4 wv = float4(*(device const bfloat4 *)(wc + ko));
        sq_a += dot(xv, xv);
        da += dot(xv, wv);
    }
    float sq_b = 0.0f;
    float db = 0.0f;
    for (uint ko = tid * 4u; ko < kb; ko += NT * 4u) {
        float4 xv = *(device const float4 *)(xbp + ko);
        float4 wv = float4(*(device const bfloat4 *)(wc + ka + ko));
        sq_b += dot(xv, xv);
        db += dot(xv, wv);
    }

    float rsa = simd_sum(sq_a);
    float rsb = simd_sum(sq_b);
    float rda = simd_sum(da);
    float rdb = simd_sum(db);
    if (lane == 0u) {
        red[0u * NSG + sg] = rsa;
        red[1u * NSG + sg] = rsb;
        red[2u * NSG + sg] = rda;
        red[3u * NSG + sg] = rdb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ta = 0.0f;
    float tb = 0.0f;
    float va = 0.0f;
    float vb = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < NSG; i++) {
        ta += red[0u * NSG + i];
        tb += red[1u * NSG + i];
        va += red[2u * NSG + i];
        vb += red[3u * NSG + i];
    }
    float ma = ta / float(ka) + eps;
    float mb = tb / float(kb) + eps;
    bool ok_a = cr_finite(ta) && cr_finite(va) && cr_finite(ma) && ma >= 1.17549435e-38f;
    bool ok_b = cr_finite(tb) && cr_finite(vb) && cr_finite(mb) && mb >= 1.17549435e-38f;
    float pa;
    if (ok_a) {
        pa = va * rsqrt(ma);
    } else {
        pa = cr_dot_scaled<NT>(xap, wc, ka, eps, tid, tmp, utmp);
    }
    float pb;
    if (ok_b) {
        pb = vb * rsqrt(mb);
    } else {
        pb = cr_dot_scaled<NT>(xbp, wc + ka, kb, eps, tid, tmp, utmp);
    }
    if (tid == 0u) {
        out[ulong(row) * n + col] = ml_post(pa + pb, post, 1.0f, 1.0f, 0.0f);
    }
}

#define CATRMS_SMALL_KERNEL(NAME, NT)                                                        \
    kernel void NAME(                                                                        \
        device const float *xa [[buffer(0)]],                                                \
        device const float *xb [[buffer(1)]],                                                \
        device const bfloat *w [[buffer(2)]],                                                \
        device float *out [[buffer(3)]],                                                     \
        constant uint &m [[buffer(4)]],                                                      \
        constant uint &n [[buffer(5)]],                                                      \
        constant uint &k [[buffer(6)]],                                                      \
        constant uint &ka [[buffer(7)]],                                                     \
        constant uint &post [[buffer(8)]],                                                   \
        constant float &eps [[buffer(9)]],                                                   \
        constant uint &a_off [[buffer(10)]],                                                 \
        constant uint &a_stride [[buffer(11)]],                                              \
        constant uint &b_off [[buffer(12)]],                                                 \
        constant uint &b_stride [[buffer(13)]],                                              \
        uint3 tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]) {                                          \
        threadgroup float tmp[NT / 32u];                                                     \
        threadgroup uint utmp[NT / 32u];                                                     \
        threadgroup float red[4u * (NT / 32u)];                                              \
        catrms_small_body<NT>(                                                               \
            xa, xb, w, out, m, n, k, ka, post, eps, a_off, a_stride, b_off, b_stride,        \
            tg, tid, tmp, utmp, red);                                                        \
    }

CATRMS_SMALL_KERNEL(tiled_metal_catrms_small_64, 64u)
CATRMS_SMALL_KERNEL(tiled_metal_catrms_small_128, 128u)
