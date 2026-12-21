// Streaming multi-row narrow BF16 matmul with fused epilogues.

#include <tessera/1/core>

using namespace tessera;

#ifndef NM_THREADS
#define NM_THREADS 256
#endif
#ifndef NM_MIN_BLOCKS
#define NM_MIN_BLOCKS 0
#endif
#if NM_MIN_BLOCKS > 0
#define NM_BOUNDS __launch_bounds__(NM_THREADS, NM_MIN_BLOCKS)
#else
#define NM_BOUNDS __launch_bounds__(NM_THREADS)
#endif

#if defined(TESSERA_CUDA)

namespace {

static __device__ __forceinline__ float nm_warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

static __device__ __forceinline__ void nm_unpack2(u32 p, float& a, float& b) {
    a = __uint_as_float((p & 0xffffu) << 16u);
    b = __uint_as_float(p & 0xffff0000u);
}

static __device__ __forceinline__ float nm_dot8_f32(float4 x0, float4 x1, uint4 w) {
    float w0, w1, w2, w3, w4, w5, w6, w7;
    nm_unpack2(w.x, w0, w1);
    nm_unpack2(w.y, w2, w3);
    nm_unpack2(w.z, w4, w5);
    nm_unpack2(w.w, w6, w7);
    float s = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w)));
    return fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, s))));
}

static __device__ __forceinline__ float nm_dot8_bf16(uint4 x, uint4 w) {
    float x0, x1, x2, x3, x4, x5, x6, x7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    nm_unpack2(x.x, x0, x1);
    nm_unpack2(w.x, w0, w1);
    nm_unpack2(x.y, x2, x3);
    nm_unpack2(w.y, w2, w3);
    nm_unpack2(x.z, x4, x5);
    nm_unpack2(w.z, w4, w5);
    nm_unpack2(x.w, x6, x7);
    nm_unpack2(w.w, w6, w7);
    float s = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
    return fmaf(w4, x4, fmaf(w5, x5, fmaf(w6, x6, fmaf(w7, x7, s))));
}

static __device__ __forceinline__ float nm_load_other(const void* other, u64 idx, u32 o_bf16) {
    if (o_bf16 != 0u) {
        return prim::from_bf16(static_cast<const u16*>(other)[idx]);
    }
    return static_cast<const float*>(other)[idx];
}

static __device__ __forceinline__ float nm_apply(
    float s, const void* other, u64 idx, u32 col, u32 mode, float a, float b, u32 flags) {
    if ((flags & 2u) != 0u) s = prim::round_bf16(s);
    if (mode == 0u) return b * (a * s);
    if (mode <= 4u) {
        float t = a * s;
        if ((flags & 4u) != 0u) t = prim::round_bf16(t);
        float v = t;
        if (mode == 1u) {
            v = t / (1.0f + expf(-t));
        } else if (mode == 2u) {
            v = 1.0f / (1.0f + expf(-t));
        } else if (mode == 3u) {
            v = tanhf(t);
        } else {
            v = fmaxf(t, 0.0f);
        }
        if ((flags & 8u) != 0u) v = prim::round_bf16(v);
        return b * v;
    }
    if (mode == 5u) return s + nm_load_other(other, u64(col), flags & 1u);
    if (mode == 6u) return s + nm_load_other(other, idx, flags & 1u);
    return s;
}

template <bool Y_BF16>
static __device__ __forceinline__ void nm_store(void* out, u64 idx, float v) {
    if constexpr (Y_BF16) {
        static_cast<u16*>(out)[idx] = prim::to_bf16(v);
    } else {
        static_cast<float*>(out)[idx] = v;
    }
}

// Small-M path: one 256-thread block per output element.
template <bool X_BF16, bool Y_BF16>
static __device__ __forceinline__ void nm_elem_body(
    const void* __restrict__ xp, const u16* __restrict__ w, const void* __restrict__ other,
    void* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, float a, float b, u32 flags) {
    __shared__ float sm[8];
    u32 col = blockIdx.x;
    u32 row = blockIdx.y;
    if (row >= m || col >= n) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const u16* wr = w + u64(col) * k;
    float acc = 0.0f;
    for (u32 i = tid << 3u; i < k; i += 2048u) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + i));
        if constexpr (X_BF16) {
            const u16* xr = static_cast<const u16*>(xp) + u64(row) * k;
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + i));
            acc += nm_dot8_bf16(xv, wv);
        } else {
            const float* xr = static_cast<const float*>(xp) + u64(row) * k;
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + i));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + i + 4u));
            acc += nm_dot8_f32(x0, x1, wv);
        }
    }
    float ws = nm_warp_sum(acc);
    if (lane == 0u) sm[warp] = ws;
    prim::block_sync();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi];
        u64 idx = u64(row) * n + col;
        nm_store<Y_BF16>(out, idx, nm_apply(s, other, idx, col, mode, a, b, flags));
    }
}

// Large-M path: one 256-thread block per input row.
template <bool X_BF16, bool Y_BF16, u32 MAX_N>
static __device__ __forceinline__ void nm_row_body(
    const void* __restrict__ xp, const u16* __restrict__ w, const void* __restrict__ other,
    void* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, float a, float b, u32 flags) {
    __shared__ float sm[8][MAX_N];
    u32 row = blockIdx.x;
    if (row >= m) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    float acc[MAX_N];
#pragma unroll
    for (u32 c = 0u; c < MAX_N; c++) acc[c] = 0.0f;
    for (u32 i = tid << 3u; i < k; i += 2048u) {
        if constexpr (X_BF16) {
            const u16* xr = static_cast<const u16*>(xp) + u64(row) * k;
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + i));
#pragma unroll
            for (u32 c = 0u; c < MAX_N; c++) {
                if (c < n) {
                    uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + u64(c) * k + i));
                    acc[c] += nm_dot8_bf16(xv, wv);
                }
            }
        } else {
            const float* xr = static_cast<const float*>(xp) + u64(row) * k;
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + i));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + i + 4u));
#pragma unroll
            for (u32 c = 0u; c < MAX_N; c++) {
                if (c < n) {
                    uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + u64(c) * k + i));
                    acc[c] += nm_dot8_f32(x0, x1, wv);
                }
            }
        }
    }
#pragma unroll
    for (u32 c = 0u; c < MAX_N; c++) {
        if (c < n) {
            float ws = nm_warp_sum(acc[c]);
            if (lane == 0u) sm[warp][c] = ws;
        }
    }
    prim::block_sync();
    if (tid < n) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi][tid];
        u64 idx = u64(row) * n + tid;
        nm_store<Y_BF16>(out, idx, nm_apply(s, other, idx, tid, mode, a, b, flags));
    }
}

}  // namespace

#define NM_ELEM_DEF(NAME, XB, YB)                                                                 \
    extern "C" __global__ NM_BOUNDS void NAME(                                                    \
        const void* xp, const u16* w, const void* other, void* out, u32 m, u32 n, u32 k,          \
        u32 mode, float a, float b, u32 flags) {                                                  \
        nm_elem_body<XB, YB>(xp, w, other, out, m, n, k, mode, a, b, flags);                      \
    }

#define NM_ROW_DEF(NAME, XB, YB, MN)                                                              \
    extern "C" __global__ NM_BOUNDS void NAME(                                                    \
        const void* xp, const u16* w, const void* other, void* out, u32 m, u32 n, u32 k,          \
        u32 mode, float a, float b, u32 flags) {                                                  \
        nm_row_body<XB, YB, MN>(xp, w, other, out, m, n, k, mode, a, b, flags);                   \
    }

NM_ELEM_DEF(cuda_mm_bf16_narrow_elem_f32_f32, false, false)
NM_ELEM_DEF(cuda_mm_bf16_narrow_elem_f32_bf16, false, true)
NM_ELEM_DEF(cuda_mm_bf16_narrow_elem_bf16_f32, true, false)
NM_ELEM_DEF(cuda_mm_bf16_narrow_elem_bf16_bf16, true, true)

NM_ROW_DEF(cuda_mm_bf16_narrow_row4_f32_f32, false, false, 4u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row4_f32_bf16, false, true, 4u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row4_bf16_f32, true, false, 4u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row4_bf16_bf16, true, true, 4u)

NM_ROW_DEF(cuda_mm_bf16_narrow_row16_f32_f32, false, false, 16u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row16_f32_bf16, false, true, 16u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row16_bf16_f32, true, false, 16u)
NM_ROW_DEF(cuda_mm_bf16_narrow_row16_bf16_bf16, true, true, 16u)

#undef NM_ELEM_DEF
#undef NM_ROW_DEF
#undef NM_BOUNDS

#endif
