// One group of sixteen weights per lane.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {
constexpr u32 NV4_THREADS = NV4_WARPS * 32u;

TESSERA_FN float2 nv4_pair(u8 code, float scale) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 pair;
    asm("{.reg .b8 p; cvt.u8.u16 p,%1; cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(pair) : "h"(u16(code)));
    return make_float2(scale * mma::f16_to_f32(pair), scale * mma::f16_to_f32(pair >> 16));
#else
    return make_float2(scale * prim::from_e2m1(code & 15u), scale * prim::from_e2m1(code >> 4));
#endif
}

TESSERA_FN float4 nv4_input(const u8* x, u64 index, u32 flags) {
    if (!(flags & 1u)) return *reinterpret_cast<const float4*>(x + 4 * index);
    uint2 v = *reinterpret_cast<const uint2*>(x + 2 * index);
    return make_float4(prim::from_bf16(u16(v.x)), prim::from_bf16(u16(v.x >> 16)),
                       prim::from_bf16(u16(v.y)), prim::from_bf16(u16(v.y >> 16)));
}
} // namespace

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mm(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 lane = threadIdx.x % 32u;
    u64 col = u64(blockIdx.x) * NV4_WARPS + threadIdx.x / 32u;
    if (col >= n) return;
    u64 first = u64(blockIdx.y) * NV4_ROWS;
    u32 groups = k / 16u;
    const u8* row = w + 4 + col * groups * 9;
    float head = *reinterpret_cast<const float*>(w);
    float acc[NV4_ROWS] = {};
#pragma unroll 1
    for (u32 g = lane; g < groups; g += 32) {
        const u8* group = row + u64(g) * 9;
        float scale = prim::from_e4m3(group[0]) * head;
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            float2 a = nv4_pair(group[1 + 2 * i], scale);
            float2 b = nv4_pair(group[2 + 2 * i], scale);
#pragma unroll
            for (u32 r = 0; r < NV4_ROWS; r++) {
                if (first + r >= m) continue;
                u64 index = (first + r) * k + g * 16 + i * 4;
                float4 v = nv4_input(x, index, flags);
                acc[r] = fmaf(a.x, v.x, acc[r]);
                acc[r] = fmaf(a.y, v.y, acc[r]);
                acc[r] = fmaf(b.x, v.z, acc[r]);
                acc[r] = fmaf(b.y, v.w, acc[r]);
            }
        }
    }
#pragma unroll
    for (u32 r = 0; r < NV4_ROWS; r++) {
        float result = lu_warp_sum(acc[r]);
        if (lane != 0 || first + r >= m) continue;
        u64 index = (first + r) * n + col;
        if (flags & 2u) reinterpret_cast<u16*>(y)[index] = prim::to_bf16(result);
        else reinterpret_cast<float*>(y)[index] = result;
    }
}

namespace {
TESSERA_FN u32 nv4_x2(const u8* x, u64 index, u32 flags) {
    if (flags & 1u) return *reinterpret_cast<const u32*>(x + index * 2);
    float2 v = *reinterpret_cast<const float2*>(x + index * 4);
    return prim::to_bf16x2(v.x, v.y);
}
} // namespace

// Group products fit BF16. Apply the tensor scale after accumulation.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 lane = threadIdx.x % 32u, r = lane / 4, q = lane % 4;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + threadIdx.x / 32u) * 8;
    if (col >= n) return;
    u64 base = u64(blockIdx.y) * 16 * NV4_TILES;
    u64 src = col + r < n ? col + r : col;
    const u8* row = w + 4 + src * (k / 16u) * 9;
    float acc[NV4_TILES][4] = {};
#pragma unroll 2
    for (u32 i = 0; i < k / 16u; i++) {
        const u8* g = row + u64(i) * 9;
        float s = prim::from_e4m3(g[0]);
        float2 lo = nv4_pair(g[1 + q], s), hi = nv4_pair(g[5 + q], s);
        u32 b[2] = {prim::to_bf16x2(lo.x, lo.y), prim::to_bf16x2(hi.x, hi.y)};
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u64 rr = base + 16 * j + r;
            u64 pos = i * 16u + q * 2u;
            u64 a0 = (rr < m ? rr : base) * k + pos;
            u64 a1 = (rr + 8 < m ? rr + 8 : base) * k + pos;
            u32 a[4] = {nv4_x2(x, a0, flags), nv4_x2(x, a1, flags),
                        nv4_x2(x, a0 + 8, flags), nv4_x2(x, a1 + 8, flags)};
            mma::mma_bf16_m16n8k16(acc[j], a, b);
        }
    }
    float head = *reinterpret_cast<const float*>(w);
#pragma unroll
    for (u32 j = 0; j < NV4_TILES; j++) {
#pragma unroll
        for (u32 t = 0; t < 4; t++) {
            u64 rr = base + j * 16 + r + (t / 2) * 8, cc = col + q * 2 + t % 2;
            if (rr >= m || cc >= n) continue;
            float v = acc[j][t] * head;
            if (flags & 2u) reinterpret_cast<u16*>(y)[rr * n + cc] = prim::to_bf16(v);
            else reinterpret_cast<float*>(y)[rr * n + cc] = v;
        }
    }
}
#endif
