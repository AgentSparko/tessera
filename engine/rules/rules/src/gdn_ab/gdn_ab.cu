// Fused CUDA/HIP GDN decay/rate BF16 decode GEMV.
#include <tessera/1/core>

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {
using namespace tessera;

#ifndef GAB_ROWS
#define GAB_ROWS 1u
#endif
#ifndef GAB_WARPS
#define GAB_WARPS 4u
#endif
#ifndef GAB_BLK
#define GAB_BLK 4
#endif
#if defined(TESSERA_HIP)
#if defined(GAB_WAVES)
#define GAB_BOUNDS __launch_bounds__(GAB_THREADS) __attribute__((amdgpu_waves_per_eu(GAB_WAVES, 16)))
#else
#define GAB_BOUNDS __launch_bounds__(GAB_THREADS)
#endif
#define gab_ldg(p) (*(p))
#define gab_fshr(a, b, sh) ((sh) == 0u ? (a) : (((a) >> (sh)) | ((b) << (32u - (sh)))))
#else
#define GAB_BOUNDS __launch_bounds__(GAB_THREADS, GAB_BLK)
#define gab_ldg(p) __ldg(p)
#define gab_fshr(a, b, sh) __funnelshift_r((a), (b), (sh))
#endif

constexpr u32 GAB_THREADS = GAB_WARPS * 32u;
constexpr u32 GAB_STEP = GAB_WARPS * 256u;

TESSERA_FN float gab_rd(const u8* p, u32 idx, bool is_bf16) {
    if (is_bf16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    }
    return reinterpret_cast<const float*>(p)[idx];
}

TESSERA_FN void gab_wr(u8* p, u64 idx, float v, bool is_bf16) {
    if (is_bf16) {
        reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else {
        reinterpret_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN float gab_dot8(const float xv[8], uint4 wv) {
    float s0 = xv[0] * __uint_as_float(wv.x << 16u);
    float s1 = xv[1] * __uint_as_float(wv.x & 0xFFFF0000u);
    s0 = fmaf(xv[2], __uint_as_float(wv.y << 16u), s0);
    s1 = fmaf(xv[3], __uint_as_float(wv.y & 0xFFFF0000u), s1);
    s0 = fmaf(xv[4], __uint_as_float(wv.z << 16u), s0);
    s1 = fmaf(xv[5], __uint_as_float(wv.z & 0xFFFF0000u), s1);
    s0 = fmaf(xv[6], __uint_as_float(wv.w << 16u), s0);
    s1 = fmaf(xv[7], __uint_as_float(wv.w & 0xFFFF0000u), s1);
    return s0 + s1;
}

TESSERA_FN void gab_load_mx8(const u8* row_p, u32 i, bool safe_word, float4& w0, float4& w1) {
    const u8* gp = row_p + u64(i >> 5u) * 33ull;
    u32 eb = gab_ldg(gp);
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
    const u8* q = gp + 1u + (i & 31u);
    u32 q0, q1;
    if (safe_word) {
        u64 addr = reinterpret_cast<u64>(q);
        const u32* ap = reinterpret_cast<const u32*>(addr & ~3ull);
        u32 sh = static_cast<u32>(addr & 3ull) * 8u;
        u32 t1 = gab_ldg(ap + 1u);
        q0 = gab_fshr(gab_ldg(ap), t1, sh);
        q1 = gab_fshr(t1, gab_ldg(ap + 2u), sh);
    } else {
        q0 = u32(gab_ldg(q)) | (u32(gab_ldg(q + 1u)) << 8u) | (u32(gab_ldg(q + 2u)) << 16u) |
             (u32(gab_ldg(q + 3u)) << 24u);
        q1 = u32(gab_ldg(q + 4u)) | (u32(gab_ldg(q + 5u)) << 8u) | (u32(gab_ldg(q + 6u)) << 16u) |
             (u32(gab_ldg(q + 7u)) << 24u);
    }
    w0 = prim::from_w8x4(q0);
    w1 = prim::from_w8x4(q1);
    w0.x *= sc; w0.y *= sc; w0.z *= sc; w0.w *= sc;
    w1.x *= sc; w1.y *= sc; w1.z *= sc; w1.w *= sc;
}

#if defined(GAB_PLANAR)
TESSERA_FN void gab_load_mx8p(const u8* codes, const u8* scales, u32 i, float4& w0, float4& w1) {
    u32 eb = gab_ldg(scales + (i >> 5u));
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
    uint2 q = gab_ldg(reinterpret_cast<const uint2*>(codes + i));
    w0 = prim::from_e4m3x4(q.x);
    w1 = prim::from_e4m3x4(q.y);
    w0.x *= sc; w0.y *= sc; w0.z *= sc; w0.w *= sc;
    w1.x *= sc; w1.y *= sc; w1.z *= sc; w1.w *= sc;
}
#endif

TESSERA_FN float gab_dot8_f(const float xv[8], float4 w0, float4 w1) {
    float s0 = xv[0] * w0.x;
    float s1 = xv[1] * w0.y;
    s0 = fmaf(xv[2], w0.z, s0);
    s1 = fmaf(xv[3], w0.w, s1);
    s0 = fmaf(xv[4], w1.x, s0);
    s1 = fmaf(xv[5], w1.y, s1);
    s0 = fmaf(xv[6], w1.z, s0);
    s1 = fmaf(xv[7], w1.w, s1);
    return s0 + s1;
}

template <bool X_BF16>
TESSERA_FN void gab_load_x8(const u8* __restrict__ x, u64 off, float xv[8]) {
    if constexpr (X_BF16) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + off * 2u);
        xv[0] = __uint_as_float(raw.x << 16u);
        xv[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        xv[2] = __uint_as_float(raw.y << 16u);
        xv[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        xv[4] = __uint_as_float(raw.z << 16u);
        xv[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        xv[6] = __uint_as_float(raw.w << 16u);
        xv[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    } else {
        float4 f0 = *reinterpret_cast<const float4*>(x + off * 4u);
        float4 f1 = *reinterpret_cast<const float4*>(x + (off + 4u) * 4u);
        xv[0] = f0.x; xv[1] = f0.y; xv[2] = f0.z; xv[3] = f0.w;
        xv[4] = f1.x; xv[5] = f1.y; xv[6] = f1.z; xv[7] = f1.w;
    }
}

TESSERA_FN float gab_warp_sum(float v) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
#else
    return prim::wave_sum_f32(v);
#endif
}

TESSERA_FN void gab_emit(bool is_b, u8* rate_out, u8* decay_out, const u8* dt_bias,
                         const u8* a_log, u32 row, u64 out_idx, float s, float decay_scale,
                         u32 flags) {
    if (is_b) {
        float y = 1.0f / (1.0f + expf(-s));
        gab_wr(rate_out, out_idx, y, (flags & 1u) != 0u);
    } else {
        float bias = gab_rd(dt_bias, row, (flags & 4u) != 0u);
        float alog = gab_rd(a_log, row, (flags & 8u) != 0u);
        float v = s + bias;
        float sp = fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)));
        float y = decay_scale * expf(alog) * sp;
        gab_wr(decay_out, out_idx, y, (flags & 2u) != 0u);
    }
}

template <bool X_BF16, bool W_MXFP8>
TESSERA_FN void gab_run(const u8* __restrict__ x, const u8* __restrict__ wa,
                        const u8* __restrict__ wb, const u8* __restrict__ dt_bias,
                        const u8* __restrict__ a_log, u8* __restrict__ rate_out,
                        u8* __restrict__ decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    __shared__ float sm[GAB_WARPS * GAB_ROWS];
    u32 bid = blockIdx.x;
#ifdef GAB_RATE
    u32 rate_n = GAB_RATE;
#else
    u32 rate_n = n;
#endif
    if (bid >= n + rate_n) return;
    bool is_b = bid >= n;
    u32 row = is_b ? (bid - n) : bid;
    const u8* w_raw = is_b ? wb : wa;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u64 wbase = u64(row) * u64(k);
#if defined(GAB_PLANAR)
    const u8* w_p_codes = w_raw + 128u + wbase;
    const u8* w_p_scales =
        w_raw + 128u + gab_ldg(reinterpret_cast<const unsigned long long*>(w_raw)) + (wbase >> 5u);
#else
    const u8* w_mx_row = w_raw + u64(row) * (u64(k >> 5u) * 33ull);
#endif

    if constexpr (GAB_ROWS == 1u) {
        float acc = 0.0f;
        for (u32 i = (warp * 32u + lane) << 3u; i < k; i += GAB_STEP) {
            float xv[8];
            gab_load_x8<X_BF16>(x, i, xv);
            if constexpr (W_MXFP8) {
                float4 w0, w1;
#if defined(GAB_PLANAR)
                gab_load_mx8p(w_p_codes, w_p_scales, i, w0, w1);
#else
                bool safe_word = (row + 1u < n) || (i + 8u < k);
                gab_load_mx8(w_mx_row, i, safe_word, w0, w1);
#endif
                acc += gab_dot8_f(xv, w0, w1);
            } else {
                const u16* w = reinterpret_cast<const u16*>(w_raw);
                uint4 wv = *reinterpret_cast<const uint4*>(w + wbase + i);
                acc += gab_dot8(xv, wv);
            }
        }
        acc = gab_warp_sum(acc);
        if (lane == 0u) sm[warp] = acc;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < GAB_WARPS) ? sm[lane] : 0.0f;
            s = gab_warp_sum(s);
            if (lane == 0u) {
                gab_emit(is_b, rate_out, decay_out, dt_bias, a_log, row, row, s, decay_scale,
                         flags);
            }
        }
    } else {
        float acc[GAB_ROWS];
#pragma unroll
        for (u32 r = 0u; r < GAB_ROWS; r++) acc[r] = 0.0f;
        for (u32 i = (warp * 32u + lane) << 3u; i < k; i += GAB_STEP) {
            if constexpr (W_MXFP8) {
                float4 w0, w1;
#if defined(GAB_PLANAR)
                gab_load_mx8p(w_p_codes, w_p_scales, i, w0, w1);
#else
                bool safe_word = (row + 1u < n) || (i + 8u < k);
                gab_load_mx8(w_mx_row, i, safe_word, w0, w1);
#endif
#pragma unroll
                for (u32 r = 0u; r < GAB_ROWS; r++) {
                    float xv[8];
                    gab_load_x8<X_BF16>(x, u64(r) * u64(k) + i, xv);
                    acc[r] += gab_dot8_f(xv, w0, w1);
                }
            } else {
                const u16* w = reinterpret_cast<const u16*>(w_raw);
                uint4 wv = *reinterpret_cast<const uint4*>(w + wbase + i);
#pragma unroll
                for (u32 r = 0u; r < GAB_ROWS; r++) {
                    float xv[8];
                    gab_load_x8<X_BF16>(x, u64(r) * u64(k) + i, xv);
                    acc[r] += gab_dot8(xv, wv);
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < GAB_ROWS; r++) {
            float ws = gab_warp_sum(acc[r]);
            if (lane == 0u) sm[warp * GAB_ROWS + r] = ws;
        }
        __syncthreads();
        if (threadIdx.x < GAB_ROWS) {
            u32 r = threadIdx.x;
            float s = 0.0f;
#pragma unroll
            for (u32 wi = 0u; wi < GAB_WARPS; wi++) s += sm[wi * GAB_ROWS + r];
            gab_emit(is_b, rate_out, decay_out, dt_bias, a_log, row, u64(r) * (is_b ? rate_n : n) + row, s,
                     decay_scale, flags);
        }
    }
}

#if defined(GAB_TILED) && (defined(__GFX11__) || defined(__GFX12__))
template <bool BF16>
TESSERA_FN prim::wmma_bf16 gab_frag(const u8* x, u64 off, u32 lane) {
    using Frag = prim::wmma_bf16;
    off += (lane >> 4u) * 8u;
    uint4 a;
    if constexpr (BF16) {
        a = *reinterpret_cast<const uint4*>(x + off * 2u);
    } else {
        const float4* p = reinterpret_cast<const float4*>(x + off * 4u);
        float4 lo = p[0], hi = p[1];
        a = make_uint4(prim::pack_bf16x2_rne(lo.x, lo.y), prim::pack_bf16x2_rne(lo.z, lo.w),
                       prim::pack_bf16x2_rne(hi.x, hi.y), prim::pack_bf16x2_rne(hi.z, hi.w));
    }
#if defined(__GFX12__)
    return __builtin_bit_cast(Frag, a);
#else
    // RDNA 3 duplicates each fragment across both half-waves.
    uint4 b = make_uint4(__shfl_xor(a.x, 16), __shfl_xor(a.y, 16),
                         __shfl_xor(a.z, 16), __shfl_xor(a.w, 16));
    uint4 v[2] = {lane < 16u ? a : b, lane < 16u ? b : a};
    return __builtin_bit_cast(Frag, v);
#endif
}

template <bool BF16>
TESSERA_FN void gab_mm(const u8* x, const u8* wa, const u8* wb, const u8* bias, const u8* alog,
                       u8* rate, u8* decay, u32 n, u32 k, float scale, u32 flags, u32 m) {
    // Waves split K within one 16x16 output tile.
    using Acc = prim::wmma_f32;
    __shared__ Acc sums[GAB_THREADS];
    u32 lane = threadIdx.x & 31u;
    u32 col = blockIdx.x * 16u + (lane & 15u);
    u32 first = blockIdx.y * 16u;
    bool beta = col >= n;
    u32 head = beta ? col - n : col;
    u32 width = beta ? GAB_RATE : n;
    u64 woff = u64(head < width ? head : 0u) * k;
    u32 row = first + (lane & 15u);
    u64 xoff = u64(row < m ? row : 0u) * k;
    Acc acc = {};
    for (u32 tile = threadIdx.x >> 5u; tile < k / 16u; tile += GAB_WARPS) {
        u32 i = tile * 16u;
        auto xf = gab_frag<BF16>(x, xoff + i, lane);
        auto wf = gab_frag<true>(beta ? wb : wa, woff + i, lane);
        acc = prim::mma_bf16(acc, xf, wf);
    }
    sums[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x >= 32u || head >= width) return;
#pragma unroll
    for (u32 w = 1; w < GAB_WARPS; ++w) acc += sums[w * 32u + lane];
#pragma unroll
    for (u32 i = 0; i < 8u; ++i) {
        u32 r = first + prim::wmma_row(lane >> 4u, i);
        if (r < m) {
            gab_emit(beta, rate, decay, bias, alog, head, u64(r) * width + head, acc[i], scale, flags);
        }
    }
}

#define GAB_MM(NAME, BF16) \
extern "C" __global__ GAB_BOUNDS void NAME( \
    const u8* x, const u8* wa, const u8* wb, const u8* bias, const u8* alog, \
    u8* rate, u8* decay, u32 n, u32 k, float scale, u32 flags, u32 m) { \
    gab_mm<BF16>(x, wa, wb, bias, alog, rate, decay, n, k, scale, flags, m); \
}
GAB_MM(rocm_gdn_ab_mm_f32, false)
GAB_MM(rocm_gdn_ab_mm_bf16, true)
#undef GAB_MM
#endif

}  // namespace

using tessera::u16;
using tessera::u32;
using tessera::u8;

extern "C" __global__ GAB_BOUNDS void cuda_gdn_ab_f32(
    const u8* __restrict__ x, const u16* __restrict__ wa, const u16* __restrict__ wb,
    const u8* __restrict__ dt_bias, const u8* __restrict__ a_log, u8* __restrict__ rate_out,
    u8* __restrict__ decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    gab_run<false, false>(x, reinterpret_cast<const u8*>(wa), reinterpret_cast<const u8*>(wb),
                          dt_bias, a_log, rate_out, decay_out, n, k, decay_scale, flags);
}

extern "C" __global__ GAB_BOUNDS void cuda_gdn_ab_bf16(
    const u8* __restrict__ x, const u16* __restrict__ wa, const u16* __restrict__ wb,
    const u8* __restrict__ dt_bias, const u8* __restrict__ a_log, u8* __restrict__ rate_out,
    u8* __restrict__ decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    gab_run<true, false>(x, reinterpret_cast<const u8*>(wa), reinterpret_cast<const u8*>(wb),
                         dt_bias, a_log, rate_out, decay_out, n, k, decay_scale, flags);
}

#if defined(GAB_PLANAR)
#define GAB_MX8_F32 gdn_ab_mxfp8p_f32
#define GAB_MX8_BF16 gdn_ab_mxfp8p_bf16
#else
#define GAB_MX8_F32 gdn_ab_mxfp8_f32
#define GAB_MX8_BF16 gdn_ab_mxfp8_bf16
#endif

extern "C" __global__ GAB_BOUNDS void GAB_MX8_F32(
    const u8* __restrict__ x, const u8* __restrict__ wa, const u8* __restrict__ wb,
    const u8* __restrict__ dt_bias, const u8* __restrict__ a_log, u8* __restrict__ rate_out,
    u8* __restrict__ decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    gab_run<false, true>(x, wa, wb, dt_bias, a_log, rate_out, decay_out, n, k, decay_scale, flags);
}

extern "C" __global__ GAB_BOUNDS void GAB_MX8_BF16(
    const u8* __restrict__ x, const u8* __restrict__ wa, const u8* __restrict__ wb,
    const u8* __restrict__ dt_bias, const u8* __restrict__ a_log, u8* __restrict__ rate_out,
    u8* __restrict__ decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    gab_run<true, true>(x, wa, wb, dt_bias, a_log, rate_out, decay_out, n, k, decay_scale, flags);
}

#undef GAB_BOUNDS
#undef gab_ldg
#undef gab_fshr

#endif
