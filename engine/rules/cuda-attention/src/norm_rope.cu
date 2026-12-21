#include <tessera/1/core>
#if defined(TESSERA_CUDA)
using namespace tessera;

#if !defined(NR_CHUNKS)
#define NR_CHUNKS 0
#define NR_WEIGHTED 1
#define NR_W_BF16 1
#define NR_WARPS 8
#define NR_MIN_BLOCKS 4
#endif

static __device__ __forceinline__ u32 nr_pack_bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    auto one = [](float x) -> u32 {
        u32 u = __float_as_uint(x);
        return ((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u) & 0xFFFFu;
    };
    return one(a) | (one(b) << 16u);
#endif
}

#if defined(X_BF16) && X_BF16
using nr_x_t = u16;
#else
using nr_x_t = float;
#endif

#if defined(Y_BF16) && Y_BF16
using nr_y_t = u16;
#else
using nr_y_t = float;
#endif

#if NR_W_BF16
using nr_w_t = u16;
#else
using nr_w_t = float;
#endif

static __device__ __forceinline__ float nr_warp_sum(float v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

template <bool BF16>
static __device__ __forceinline__ void nr_load4(const void* base, u64 off, float v[4]) {
    if constexpr (BF16) {
        uint2 w = *reinterpret_cast<const uint2*>(static_cast<const u16*>(base) + off);
        v[0] = __uint_as_float(w.x << 16u);
        v[1] = __uint_as_float(w.x & 0xFFFF0000u);
        v[2] = __uint_as_float(w.y << 16u);
        v[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        float4 w = *reinterpret_cast<const float4*>(static_cast<const float*>(base) + off);
        v[0] = w.x; v[1] = w.y; v[2] = w.z; v[3] = w.w;
    }
}

template <bool BF16>
static __device__ __forceinline__ void nr_store4(void* base, u64 off, const float v[4]) {
    if constexpr (BF16) {
        u32 lo = nr_pack_bf16(v[0], v[1]);
        u32 hi = nr_pack_bf16(v[2], v[3]);
        *reinterpret_cast<uint2*>(static_cast<u16*>(base) + off) = make_uint2(lo, hi);
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(base) + off) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Cody-Waite phase mod 2pi matching rope_phase.
static __device__ __forceinline__ void nr_sincos(u32 pos, u32 pair, u32 turned, float log2_step,
                                                 float& cs, float& sn) {
    if (pair >= turned) {
        cs = 1.0f;
        sn = 0.0f;
        return;
    }
    float turn = exp2f(float(pair) * log2_step);
    float pf = float(pos);
    float ph = __uint_as_float(__float_as_uint(pf) & 0xFFFFF000u);
    float th = __uint_as_float(__float_as_uint(turn) & 0xFFFFF000u);
    float p_hi = pf * turn;
    float p_lo =
        (((ph * th - p_hi) + ph * (turn - th)) + (pf - ph) * th) + (pf - ph) * (turn - th);
    float k = float(u32(p_hi * 0.15915494f + 0.5f));
    float kh = __uint_as_float(__float_as_uint(k) & 0xFFFFF000u);
    float r = (p_hi - kh * 6.283203125f) - (k - kh) * 6.283203125f + p_lo;
    float ang = (r + kh * 1.7814338e-5f) + (k - kh) * 1.7814338e-5f + k * 3.4822065e-9f;
    __sincosf(ang, &sn, &cs);
}

// Vectorized RMS norm and half-split RoPE, multi-head per warp.
template <bool XB>
static __device__ __forceinline__ float nr_load_sq4(
    const nr_x_t* x, u64 base, u32 pairs, u32 p0, float (&x0)[4], float (&x1)[4]) {
    nr_load4<XB>(x, base + p0, x0);
    nr_load4<XB>(x, base + pairs + p0, x1);
    float sq = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) sq += x0[i] * x0[i] + x1[i] * x1[i];
    return sq;
}

template <bool XB, bool WB>
static __device__ __forceinline__ void nr_load_scaled4(
    const nr_x_t* x, const nr_w_t* weight, u64 base, u32 off, float inv, float scale,
    float (&v)[4]) {
    nr_load4<XB>(x, base + off, v);
    if constexpr (NR_WEIGHTED != 0) {
        float w[4];
        nr_load4<WB>(weight, off, w);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = ((v[i] * inv) * w[i]) * scale;
    } else {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = (v[i] * inv) * scale;
    }
}

template <bool YB>
static __device__ __forceinline__ void nr_emit4(
    nr_y_t* out, u64 base, u32 pairs, u32 p0, float inv, float scale, const float (&x0)[4], const float (&x1)[4],
    const float (&w0)[4], const float (&w1)[4], const float (&cs)[4], const float (&sn)[4]) {
    float o0[4], o1[4];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float y0 = x0[i] * inv;
        float y1 = x1[i] * inv;
        if constexpr (NR_WEIGHTED != 0) {
            y0 *= w0[i];
            y1 *= w1[i];
        }
        y0 *= scale;
        y1 *= scale;
        o0[i] = y0 * cs[i] - y1 * sn[i];
        o1[i] = y0 * sn[i] + y1 * cs[i];
    }
    nr_store4<YB>(out, base + p0, o0);
    nr_store4<YB>(out, base + pairs + p0, o1);
}

extern "C" __global__ __launch_bounds__(32 * NR_WARPS, NR_MIN_BLOCKS) void norm_rope_cuda_v2(
    const nr_x_t* x, const u32* positions, const nr_w_t* weight, nr_y_t* out, u32 npos, u32 heads,
    u32 width, u32 turned, u32 h_per_warp, float eps, float log2_step, float scale) {
    constexpr bool XB = sizeof(nr_x_t) == 2;
    constexpr bool YB = sizeof(nr_y_t) == 2;
    constexpr bool WB = NR_W_BF16 != 0;
    u32 lane = threadIdx.x & 31u;
    u32 wid = blockIdx.x * u32(NR_WARPS) + (threadIdx.x >> 5u);
    u32 groups = (heads + h_per_warp - 1u) / h_per_warp;
    u32 s = wid / groups;
    if (s >= npos) return;
    u32 h0 = (wid - s * groups) * h_per_warp;
    u32 h1 = min(heads, h0 + h_per_warp);
    u32 pos = positions[s];

#if NR_CHUNKS > 0
    (void)width;
    constexpr u32 W = 256u * NR_CHUNKS;
    constexpr u32 P = 128u * NR_CHUNKS;
    constexpr float INV_W = 1.0f / float(W);
    float w0[NR_CHUNKS][4], w1[NR_CHUNKS][4];
    float cs[NR_CHUNKS][4], sn[NR_CHUNKS][4];
#pragma unroll
    for (u32 c = 0u; c < NR_CHUNKS; c++) {
        u32 p0 = (c << 7u) + (lane << 2u);
        if constexpr (NR_WEIGHTED != 0) {
            nr_load4<WB>(weight, p0, w0[c]);
            nr_load4<WB>(weight, P + p0, w1[c]);
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            nr_sincos(pos, p0 + i, turned, log2_step, cs[c][i], sn[c][i]);
        }
    }
    u64 base0 = (u64(s) * heads + h0) * W + (lane << 2u);
    const nr_x_t* xp = x + base0;
    nr_y_t* yp = out + base0;
    u32 nh = h1 - h0;
    for (u32 h = 0u; h < nh; h++, xp += W, yp += W) {
        float x0[NR_CHUNKS][4], x1[NR_CHUNKS][4];
        float sq = 0.0f;
#pragma unroll
        for (u32 c = 0u; c < NR_CHUNKS; c++) {
            sq += nr_load_sq4<XB>(xp, 0u, P, c << 7u, x0[c], x1[c]);
        }
        float inv = rsqrtf(nr_warp_sum(sq) * INV_W + eps);
#pragma unroll
        for (u32 c = 0u; c < NR_CHUNKS; c++) {
            nr_emit4<YB>(yp, 0u, P, c << 7u, inv, scale, x0[c], x1[c], w0[c], w1[c], cs[c], sn[c]);
        }
    }
#else
    u32 pairs = width >> 1u;
    float inv_w = 1.0f / float(width);
    for (u32 h = h0; h < h1; h++) {
        u64 base = (u64(s) * heads + h) * width;
        float sq = 0.0f;
        for (u32 p0 = lane << 2u; p0 < pairs; p0 += 128u) {
            float x0[4], x1[4];
            sq += nr_load_sq4<XB>(x, base, pairs, p0, x0, x1);
        }
        float inv = rsqrtf(nr_warp_sum(sq) * inv_w + eps);
        for (u32 p0 = lane << 2u; p0 < pairs; p0 += 128u) {
            float x0[4], x1[4];
            nr_load_scaled4<XB, WB>(x, weight, base, p0, inv, scale, x0);
            nr_load_scaled4<XB, WB>(x, weight, base, pairs + p0, inv, scale, x1);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float cs, sn;
                nr_sincos(pos, p0 + i, turned, log2_step, cs, sn);
                float y0 = x0[i], y1 = x1[i];
                x0[i] = y0 * cs - y1 * sn;
                x1[i] = y0 * sn + y1 * cs;
            }
            nr_store4<YB>(out, base + p0, x0);
            nr_store4<YB>(out, base + pairs + p0, x1);
        }
    }
#endif
}
#endif
