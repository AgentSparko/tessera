// RDNA 3/3.5 HIP GEMV kernels.

#include <tessera/1/core>
#include "common.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

TESSERA_FN float f16_to_f32(u16 h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

TESSERA_FN float dot8_bf16(uint4 wv, const float* xp) {
    float wf[8];
    unpack8_bf16(wv, wf);
    return fma8(0.0f, wf, *reinterpret_cast<const float4*>(xp),
                *reinterpret_cast<const float4*>(xp + 4u));
}

// One 16-byte weight load against X at element kk.
TESSERA_FN float dot16(const u16* wr, const float* x, u32 kk) {
    return dot8_bf16(*reinterpret_cast<const uint4*>(wr + kk), x + kk);
}

TESSERA_FN float dot16(const u16* wr, const u16* x, u32 kk) {
    alignas(16) float v[8];
    unpack8_bf16(*reinterpret_cast<const uint4*>(x + kk), v);
    return dot8_bf16(*reinterpret_cast<const uint4*>(wr + kk), v);
}

TESSERA_FN float dot16(const float* wr, const float* x, u32 kk) {
    float4 wv = *reinterpret_cast<const float4*>(wr + kk);
    float4 xv = *reinterpret_cast<const float4*>(x + kk);
    return fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, wv.x * xv.x)));
}

template <bool Q4_0>
TESSERA_FN float dot_int4_blk(const u8* bp, const float* xp) {
    // Nibble step per lane, and the second float4 start nibble.
    constexpr u32 STEP = Q4_0 ? 2u : 1u;
    constexpr u32 HI = Q4_0 ? 1u : 4u;
    float sc = f16_to_f32(u16(bp[0]) | (u16(bp[1]) << 8u));
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4 = u32(bp[2u + q * 4u]) | (u32(bp[3u + q * 4u]) << 8u) |
                 (u32(bp[4u + q * 4u]) << 16u) | (u32(bp[5u + q * 4u]) << 24u);
        float4 x0 = *reinterpret_cast<const float4*>(xp + int4_elem<Q4_0>(q * 8u));
        float4 x1 = *reinterpret_cast<const float4*>(xp + int4_elem<Q4_0>(q * 8u + HI));
        part += float(int4_nib(w4, 0u)) * x0.x;
        part += float(int4_nib(w4, STEP)) * x0.y;
        part += float(int4_nib(w4, 2u * STEP)) * x0.z;
        part += float(int4_nib(w4, 3u * STEP)) * x0.w;
        part += float(int4_nib(w4, HI)) * x1.x;
        part += float(int4_nib(w4, HI + STEP)) * x1.y;
        part += float(int4_nib(w4, HI + 2u * STEP)) * x1.z;
        part += float(int4_nib(w4, HI + 3u * STEP)) * x1.w;
    }
    return sc * part;
}

TESSERA_FN float dot_mxfp8_blk(const u8* bp, const float* xp, const float* lut) {
    float sc = __uint_as_float(u32(bp[0]) << 23u);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        float4 xv = *reinterpret_cast<const float4*>(xp + q * 4u);
        part += lut[bp[1u + q * 4u]] * xv.x;
        part += lut[bp[2u + q * 4u]] * xv.y;
        part += lut[bp[3u + q * 4u]] * xv.z;
        part += lut[bp[4u + q * 4u]] * xv.w;
    }
    return sc * part;
}

template <bool Q4_0>
TESSERA_FN float gemv_int4_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 18u);
        for (u32 idx = lane; idx < 144u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 18u;
        sum += dot_int4_blk<Q4_0>(bp, x + ((g + lane) << 5u));
    }
    if (g + lane < ng) {
        sum += dot_int4_blk<Q4_0>(wr + u64(g + lane) * 18u, x + ((g + lane) << 5u));
    }
    return wave_sum(sum);
}

TESSERA_FN float gemv_mxfp8_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst,
                                const float* lut) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 33u);
        for (u32 idx = lane; idx < 264u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 33u;
        sum += dot_mxfp8_blk(bp, x + ((g + lane) << 5u), lut);
    }
    if (g + lane < ng) {
        sum += dot_mxfp8_blk(wr + u64(g + lane) * 33u, x + ((g + lane) << 5u), lut);
    }
    return wave_sum(sum);
}

// Rows per group, warps per row, loads per lane.
template <u32 G, u32 NW, u32 U, bool RELU2 = false, typename W, typename X, typename Y>
TESSERA_FN void gemv_coop_run(const X* __restrict__ x, const W* __restrict__ w,
                              const float* __restrict__ other, Y* __restrict__ y, u32 n, u32 k,
                              u32 mode, float a, float b) {
    constexpr u32 STEP = NW * 32u * (16u / sizeof(W));
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = warp / NW, w_in = warp % NW;
    __shared__ float sm[NW > 1u ? G : 1u][NW > 1u ? NW : 1u];
    if (u64(blockIdx.x) * G >= n) return;
    for (u32 base = blockIdx.x * G;; base += gridDim.x * G) {
        u32 row = base + g;
        if (row < n) {
            const W* wr = w + u64(row) * k;
            float s[U] = {};
            const u32 offset = (w_in * 32u + lane) * (16u / sizeof(W));
            const u32 count = offset < k ? (k - 1u - offset) / STEP + 1u : 0u;
            u32 i = 0u;
            for (; i + U <= count; i += U) {
#pragma unroll
                for (u32 u = 0u; u < U; u++) s[u] += dot16(wr, x, offset + (i + u) * STEP);
            }
#pragma unroll
            for (u32 u = 0u; u < U - 1u; u++) {
                if (u < count - i) s[0] += dot16(wr, x, offset + (i + u) * STEP);
            }
            float v = 0.0f;
#pragma unroll
            for (u32 u = 0u; u < U; u++) v += s[u];
            v = wave_sum(v);
            if constexpr (NW > 1u) {
                if (lane == 0u) sm[g][w_in] = v;
            } else {
                if (lane == 0u) y[row] = dl_gemv_act(v, mode, a, b, other, row);
            }
        }
        if constexpr (NW > 1u) {
            prim::block_sync();
            if (row < n && w_in == 0u && lane == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (u32 i = 0u; i < NW; i++) tot += sm[g][i];
                if constexpr (RELU2) {
                    if (mode != 0u) tot = prim::round_bf16(tot);
                    float t = fminf(fmaxf(a * tot, -8.0f), 8.0f);
                    float r = fmaxf(b * tanhf(t), 0.0f);
                    if constexpr (sizeof(Y) == 2) y[row] = prim::to_bf16(r * r);
                    else y[row] = r * r;
                } else {
                    y[row] = dl_gemv_act(tot, mode, a, b, other, row);
                }
            }
        }
        if (gridDim.x > (n - 1u - base) / G) break;
        if constexpr (NW > 1u) prim::block_sync();
    }
}

}  // namespace

#define ROCM_GEMV_64_THREADS 64
#ifdef ROCM_GEMV_WAVES
#define ROCM_GEMV_BOUNDS(TH) \
    __launch_bounds__((TH)) __attribute__((amdgpu_waves_per_eu(ROCM_GEMV_WAVES, 16)))
#else
#define ROCM_GEMV_BOUNDS(TH) __launch_bounds__((TH))
#endif

extern "C" __global__ ROCM_GEMV_BOUNDS(ROCM_GEMV_64_THREADS) void rocm_gemv_bf16(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    constexpr u32 RN = 4u, WG_ROWS = 2u * RN;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    for (u32 r0 = blockIdx.x * WG_ROWS + warp * RN; r0 < n; r0 += gridDim.x * WG_ROWS) {
        u32 cnt = (n - r0 > RN) ? RN : (n - r0);
        float s[RN] = {};
        for (u32 kk = lane * 8u; kk < k; kk += 256u) {
            float4 x0 = *reinterpret_cast<const float4*>(x + kk);
            float4 x1 = *reinterpret_cast<const float4*>(x + kk + 4u);
            uint4 wv[RN];
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) wv[r] = *reinterpret_cast<const uint4*>(w + u64(r0 + r) * k + kk);
            }
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) {
                    float wf[8];
                    unpack8_bf16(wv[r], wf);
                    s[r] = fma8(s[r], wf, x0, x1);
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float v = wave_sum(s[r]);
            if (lane == 0u && r < cnt) y[r0 + r] = dl_gemv_act(v, mode, a, b, other, r0 + r);
        }
    }
}

#define ROCM_COOP_DEF(NAME, WT, G, NW, U)                                                       \
    extern "C" __global__ ROCM_GEMV_BOUNDS((G) * (NW) * 32) void NAME(                          \
        const float* x, const WT* w, const float* other, float* y, u32 n, u32 k, u32 mode,      \
        float a, float b) {                                                                     \
        gemv_coop_run<G, NW, U>(x, w, other, y, n, k, mode, a, b);                              \
    }

ROCM_COOP_DEF(rocm_gemv_bf16_r2, u16, 4u, 1u, 2u)
ROCM_COOP_DEF(rocm_gemv_bf16_r4, u16, 2u, 4u, 2u)
ROCM_COOP_DEF(rocm_gemv_bf16_narrow, u16, 1u, 8u, 2u)
ROCM_COOP_DEF(rocm_gemv_bf16_narrow4, u16, 1u, 4u, 2u)
ROCM_COOP_DEF(rocm_gemv_f32_narrow, float, 1u, 8u, 1u)
ROCM_COOP_DEF(rocm_gemv_f32, float, 4u, 1u, 1u)
#undef ROCM_COOP_DEF

#define ROCM_RELU2_DEF(NAME, X, Y)                                                       \
    extern "C" __global__ ROCM_GEMV_BOUNDS(256) void NAME(                               \
        const X* x, const u16* w, Y* y, u32 n, u32 k, u32 mid_bf16, float inv, float cap) { \
        gemv_coop_run<2u, 4u, 2u, true>(x, w, nullptr, y, n, k, mid_bf16, inv, cap);     \
    }
ROCM_RELU2_DEF(rocm_gemv_bf16_relu2, float, float)
ROCM_RELU2_DEF(rocm_gemv_bf16_relu2_y, float, u16)
ROCM_RELU2_DEF(rocm_gemv_bf16_relu2_x, u16, float)
ROCM_RELU2_DEF(rocm_gemv_bf16_relu2_xy, u16, u16)
#undef ROCM_RELU2_DEF

#define ROCM_GEMV_INT4_DEF(NAME, Q4_0)                                                    \
    extern "C" __global__ ROCM_GEMV_BOUNDS(ROCM_GEMV_64_THREADS) void NAME(               \
        const float* x, const u8* w, const float* other, float* y, u32 n, u32 k, u32 mode,  \
        float a, float b) {                                                               \
        u32 warp = threadIdx.x >> 5u;                                                     \
        u32 lane = threadIdx.x & 31u;                                                     \
        u32 base = blockIdx.x * 16u + warp * 8u;                                          \
        u32 ng = k >> 5u;                                                                 \
        alignas(16) __shared__ u32 sb[2][144];                                            \
        for (u32 off = 0u; off < 8u; off++) {                                             \
            u32 row = base + off;                                                         \
            if (row >= n) return;                                                         \
            float s = gemv_int4_row<Q4_0>(x, w + u64(row) * ng * 18u, ng, lane, sb[warp]); \
            if (lane == 0u) y[row] = dl_gemv_act(s, mode, a, b, other, row);              \
        }                                                                                 \
    }

ROCM_GEMV_INT4_DEF(rocm_gemv_int4, false)
ROCM_GEMV_INT4_DEF(rocm_gemv_q4_0, true)
#undef ROCM_GEMV_INT4_DEF

extern "C" __global__ ROCM_GEMV_BOUNDS(ROCM_GEMV_64_THREADS) void rocm_gemv_mxfp8(
    const float* x, const u8* w, float* y, u32 n, u32 k) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    alignas(16) __shared__ u32 sb[2][264];
    __shared__ float lut[256];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        lut[i * 64u + tid] = prim::from_e4m3(static_cast<u8>(i * 64u + tid));
    }
    prim::block_sync();
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_mxfp8_row(x, w + u64(row) * ng * 33u, ng, lane, sb[warp], lut);
        if (lane == 0u) y[row] = s;
    }
}

#endif
