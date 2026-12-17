#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>
#include "a8.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA)
#define A8_PREP_THREADS 256
#ifndef A8_PREP_BLK
#if defined(A8_SINGLE_NBLK) && A8_SINGLE_NBLK > 8
#define A8_PREP_BLK 2
#else
#define A8_PREP_BLK 4
#endif
#endif

static __device__ __forceinline__ void a8_store_v4(uint4* dst, uint4 val) {
#if defined(A8_PREP_STREAM) && A8_PREP_STREAM
    trellis::store_cs_v4(dst, val);
#else
    *dst = val;
#endif
}

#if defined(A8_SINGLE_NBLK)
// Single-pass token-scale prep for 8 rows across all K blocks.
extern "C" __global__ __launch_bounds__(A8_PREP_THREADS, A8_PREP_BLK) void a8_prep(
    const trellis::x_t* x, const float* suh, u32* out, u32 m, u32 k, u32 phase) {
    (void)phase;
    constexpr u32 NB = A8_SINGLE_NBLK;
    constexpr u32 G = (NB % 4u == 0u) ? 4u : ((NB % 2u == 0u) ? 2u : 1u);
    u32 r0 = blockIdx.y << 3u, rt = blockIdx.y >> 3u, sub = blockIdx.y & 7u;
    u32 mt = (m + 63u) >> 6u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = r0 + j;
    float v[NB][4];
    float amax = 0.0f;
#pragma unroll
    for (u32 c0 = 0u; c0 < NB; c0++) {
        u32 col = (c0 << 7u) + (lane << 2u);
        v[c0][0] = v[c0][1] = v[c0][2] = v[c0][3] = 0.0f;
        if (r < m) {
            float sc[4];
            trellis::load4(suh + col, sc);
            trellis::load_x4(x + u64(r) * k + col, v[c0]);
            v[c0][0] *= sc[0]; v[c0][1] *= sc[1]; v[c0][2] *= sc[2]; v[c0][3] *= sc[3];
            trellis::wht128(v[c0], trellis::INV_SQRT128);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[c0][0]), fabsf(v[c0][1])),
                                     fmaxf(fabsf(v[c0][2]), fabsf(v[c0][3]))));
        }
    }
    amax = a8::warp_max(amax);
    __shared__ alignas(16) u32 tile[G][a8::TILE];
    __shared__ alignas(16) float sxs[8];
    if (lane == 0u) sxs[j] = amax / 127.0f;
#pragma unroll
    for (u32 cb = 0u; cb < NB; cb += G) {
        if (cb > 0u) prim::block_sync();
#pragma unroll
        for (u32 b = 0u; b < G; b++) a8::store_row(tile[b], j, lane, v[cb + b], amax);
        prim::block_sync();
        u32 b = tid >> 6u, idx = tid & 63u;
        if (b < G) {
            uint4* dst = reinterpret_cast<uint4*>(out + (u64(rt) * NB + cb + b) * 2048u + (sub << 8u));
            a8_store_v4(dst + idx, reinterpret_cast<const uint4*>(tile[b])[idx]);
        }
    }
    float* sx = reinterpret_cast<float*>(out + u64(mt) * NB * 2048u);
    if (tid < 2u) reinterpret_cast<uint4*>(sx + r0)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
}
#elif A8_GRAN == 2
// Single-pass block-scale prep, one 8-row tile per block.
extern "C" __global__ __launch_bounds__(A8_PREP_THREADS, A8_PREP_BLK) void a8_prep(
    const trellis::x_t* x, const float* suh, u32* out, u32 m, u32 k, u32 phase) {
    (void)phase;
    u32 c0 = blockIdx.x, r0 = blockIdx.y << 3u, rt = blockIdx.y >> 3u, sub = blockIdx.y & 7u;
    u32 nblk = k >> 7u, mt = (m + 63u) >> 6u, mpad = mt << 6u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = r0 + j;
    u32 col = (c0 << 7u) + (lane << 2u);
    __shared__ alignas(16) u32 tile[a8::TILE];
    __shared__ alignas(16) float sxs[8];
    float v[4] = {};
    if (r < m) {
        float sc[4];
        trellis::load4(suh + col, sc);
        trellis::load_x4(x + u64(r) * k + col, v);
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    float s = a8::store_row(tile, j, lane, v, a8::row_max(v));
    if (lane == 0u) sxs[j] = s;
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(out + (u64(rt) * nblk + c0) * 2048u + (sub << 8u));
    if (tid < 64u) a8_store_v4(dst + tid, reinterpret_cast<const uint4*>(tile)[tid]);
    float* sx = reinterpret_cast<float*>(out + u64(mt) * nblk * 2048u);
    if (tid < 2u) reinterpret_cast<uint4*>(sx + u64(c0) * mpad + r0)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
}
#else
// Phase 0 finds block maxima, phase 1 quantizes.
extern "C" __global__ __launch_bounds__(A8_PREP_THREADS, A8_PREP_BLK) void a8_prep(
    const trellis::x_t* x, const float* suh, u32* out, u32 m, u32 k, u32 phase) {
    u32 c0 = blockIdx.x, rt = blockIdx.y, r0 = rt << 6u, nblk = k >> 7u;
    u32 mt = (m + 63u) >> 6u, mpad = mt << 6u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, col = (c0 << 7u) + (lane << 2u);
    __shared__ alignas(16) u32 tile[8u * a8::TILE];
    __shared__ alignas(16) float sxs[64];
    float* sx = reinterpret_cast<float*>(out + u64(mt) * nblk * 2048u);
    float* part = sx + mpad;
    float sc[4];
    trellis::load4(suh + col, sc);
#pragma unroll 2
    for (u32 ti = 0u; ti < 8u; ti++) {
        u32 r = r0 + (ti << 3u) + j;
        float v[4] = {};
        if (r < m) {
            trellis::load_x4(x + u64(r) * k + col, v);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
            trellis::wht128(v, trellis::INV_SQRT128);
        }
        float amax = a8::row_max(v);
        if (phase == 0u) {
            if (lane == 0u && r < m) part[u64(r) * nblk + c0] = amax;
            continue;
        }
        amax = 0.0f;
        if (r < m) for (u32 i = lane; i < nblk; i += 32u) amax = fmaxf(amax, part[u64(r) * nblk + i]);
        amax = a8::warp_max(amax);
        float s = a8::store_row(tile + ti * a8::TILE, j, lane, v, amax);
        if (lane == 0u) sxs[(ti << 3u) + j] = s;
    }
    if (phase == 0u) return;
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(out + (u64(rt) * nblk + c0) * 2048u);
    for (u32 i = tid; i < 512u; i += 256u) a8_store_v4(dst + i, reinterpret_cast<const uint4*>(tile)[i]);
    float* sx_dst = sx + r0;
    if (tid < 16u && c0 == 0u) reinterpret_cast<uint4*>(sx_dst)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
}
#endif
#endif
