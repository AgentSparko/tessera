#include <tessera/1/core>
#include <tessera/1/trellis>
#include "a8.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA)
#define A8F_THREADS 256
#ifndef A8_PREP_BLK
#if defined(A8_FUSED_NBLK) && A8_FUSED_NBLK > 8 && A8_GRAN == 1
#define A8_PREP_BLK 2
#elif A8_GRAN == 2 && !A8_FUSED_NORM
#define A8_PREP_BLK 6
#else
#define A8_PREP_BLK 4
#endif
#endif

static __device__ __forceinline__ void af_st4(uint4* dst, uint4 val) {
#if defined(A8_PREP_STREAM) && A8_PREP_STREAM
    trellis::store_cs_v4(dst, val);
#else
    *dst = val;
#endif
}

static __device__ __forceinline__ void af_load4(const u8* p, u32 col, bool bf16, float v[4]) {
    if (bf16) {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + col);
        v[0] = __uint_as_float(w.x << 16u);
        v[1] = __uint_as_float(w.x & 0xFFFF0000u);
        v[2] = __uint_as_float(w.y << 16u);
        v[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        trellis::load4(reinterpret_cast<const float*>(p) + col, v);
    }
}

static __device__ __forceinline__ float af_warp_sum(float v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

static __device__ __forceinline__ void af_rot(float v[4], const float vn[4], const float* suh,
                                              u32 col, bool valid) {
    if (!valid) {
        v[0] = v[1] = v[2] = v[3] = 0.0f;
        return;
    }
    float sc[4];
    trellis::load4(suh + col, sc);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = vn[i] * sc[i];
    trellis::wht128(v, trellis::INV_SQRT128);
}

static __device__ __forceinline__ void af_apply_norm(float v[4], const u8* w_norm, const u8* b_norm,
                                                     u32 col, float mean, float inv, u32 flags) {
    float wv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if ((flags & 1u) != 0u) af_load4(w_norm, col, (flags & 2u) != 0u, wv);
    float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((flags & 4u) != 0u) af_load4(b_norm, col, (flags & 8u) != 0u, bv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = (v[i] - mean) * inv * wv[i] + bv[i];
}

// Fused norm and multi-suh int8 activation prep per 8-row tile.
extern "C" __global__ __launch_bounds__(A8F_THREADS, A8_PREP_BLK) void a8_prep_fused(
    const trellis::x_t* x, const u8* w_norm, const u8* b_norm, const float* suh0, const float* suh1,
    const float* suh2, const float* suh3, u32* out, u32 m, u32 k, float eps, u32 flags) {
    u32 r0 = blockIdx.y << 3u;
    if (r0 >= m) return;
    u32 rt = blockIdx.y >> 3u, sub = blockIdx.y & 7u, nblk = k >> 7u;
    u32 mt = (m + 63u) >> 6u, mpad = mt << 6u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = r0 + j;
    bool valid = r < m;
    u64 data_words = u64(mt) * nblk * 2048u;
    u64 slot_words = data_words + u64(mpad) * (A8_GRAN == 1 ? 1ull : u64(nblk));
    const float* suhs[4] = {suh0, suh1, suh2, suh3};

#if A8_GRAN == 2 && !A8_FUSED_NORM
    (void)w_norm; (void)b_norm; (void)eps; (void)flags;
    u32 c0 = blockIdx.x, col = (c0 << 7u) + (lane << 2u);
    float xn[4] = {};
    if (valid) trellis::load_x4(x + u64(r) * k + col, xn);
    __shared__ alignas(16) u32 tile[a8::TILE];
    __shared__ alignas(16) float sxs[8];
#pragma unroll
    for (u32 s = 0u; s < A8_FUSED_COUNT; s++) {
        if (s > 0u) prim::block_sync();
        float v[4];
        af_rot(v, xn, suhs[s], col, valid);
        float sc = a8::store_row(tile, j, lane, v, a8::row_max(v));
        if (lane == 0u) sxs[j] = sc;
        prim::block_sync();
        u32* dst_s = out + u64(s) * slot_words;
        uint4* dst = reinterpret_cast<uint4*>(dst_s + (u64(rt) * nblk + c0) * 2048u + (sub << 8u));
        if (tid < 64u) af_st4(dst + tid, reinterpret_cast<const uint4*>(tile)[tid]);
        float* sx_s = reinterpret_cast<float*>(dst_s + data_words);
        if (tid < 2u) {
            reinterpret_cast<uint4*>(sx_s + u64(c0) * mpad + r0)[tid] =
                reinterpret_cast<const uint4*>(sxs)[tid];
        }
    }
#else
    constexpr u32 NB = A8_FUSED_NBLK;
    constexpr u32 G = (NB % 4u == 0u) ? 4u : ((NB % 2u == 0u) ? 2u : 1u);
    constexpr bool CACHE_X = (NB <= 8u);
#if !A8_FUSED_NORM && defined(X_BF16)
    constexpr bool PACK_X = CACHE_X;
#else
    constexpr bool PACK_X = false;
#endif
#if A8_FUSED_NORM
    float mean = 0.0f, inv = 1.0f;
#else
    (void)w_norm; (void)b_norm; (void)eps; (void)flags;
#endif
    uint2 xp[PACK_X ? NB : 1u];
    float xn[(CACHE_X && !PACK_X) ? NB : 1u][4];
    if constexpr (PACK_X) {
#pragma unroll
        for (u32 c0 = 0u; c0 < NB; c0++) {
            if (valid) {
                xp[c0] = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const u16*>(x) + u64(r) * k + (c0 << 7u) + (lane << 2u));
            } else {
                xp[c0] = make_uint2(0u, 0u);
            }
        }
    } else if constexpr (CACHE_X) {
        float sum = 0.0f, sq = 0.0f;
#pragma unroll
        for (u32 c0 = 0u; c0 < NB; c0++) {
            xn[c0][0] = xn[c0][1] = xn[c0][2] = xn[c0][3] = 0.0f;
            if (valid) {
                trellis::load_x4(x + u64(r) * k + (c0 << 7u) + (lane << 2u), xn[c0]);
#if A8_FUSED_NORM
                sum += (xn[c0][0] + xn[c0][1]) + (xn[c0][2] + xn[c0][3]);
                sq = fmaf(xn[c0][0], xn[c0][0],
                          fmaf(xn[c0][1], xn[c0][1],
                               fmaf(xn[c0][2], xn[c0][2], fmaf(xn[c0][3], xn[c0][3], sq))));
#endif
            }
        }
#if A8_FUSED_NORM
        if (valid) {
            if ((flags & 16u) != 0u) {
                mean = af_warp_sum(sum) / float(k);
                sq = 0.0f;
#pragma unroll
                for (u32 c0 = 0u; c0 < NB; c0++) {
                    float d0 = xn[c0][0] - mean, d1 = xn[c0][1] - mean;
                    float d2 = xn[c0][2] - mean, d3 = xn[c0][3] - mean;
                    sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq))));
                }
            }
            inv = rsqrtf(af_warp_sum(sq) / float(k) + eps);
#pragma unroll
            for (u32 c0 = 0u; c0 < NB; c0++) {
                af_apply_norm(xn[c0], w_norm, b_norm, (c0 << 7u) + (lane << 2u), mean, inv, flags);
            }
        }
#endif
    } else {
#if A8_FUSED_NORM
        if (valid) {
            const trellis::x_t* xr = x + u64(r) * k + (lane << 2u);
            if ((flags & 16u) != 0u) {
                float sum = 0.0f;
                for (u32 c0 = 0u; c0 < NB; c0++) {
                    float t[4];
                    trellis::load_x4(xr + (c0 << 7u), t);
                    sum += (t[0] + t[1]) + (t[2] + t[3]);
                }
                mean = af_warp_sum(sum) / float(k);
            }
            float sq = 0.0f;
            for (u32 c0 = 0u; c0 < NB; c0++) {
                float t[4];
                trellis::load_x4(xr + (c0 << 7u), t);
                float d0 = t[0] - mean, d1 = t[1] - mean, d2 = t[2] - mean, d3 = t[3] - mean;
                sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq))));
            }
            inv = rsqrtf(af_warp_sum(sq) / float(k) + eps);
        }
#endif
    }

    auto read_norm = [&](u32 c0, float dst[4]) {
        if constexpr (PACK_X) {
            dst[0] = __uint_as_float(xp[c0].x << 16u);
            dst[1] = __uint_as_float(xp[c0].x & 0xFFFF0000u);
            dst[2] = __uint_as_float(xp[c0].y << 16u);
            dst[3] = __uint_as_float(xp[c0].y & 0xFFFF0000u);
        } else if constexpr (CACHE_X) {
            dst[0] = xn[c0][0]; dst[1] = xn[c0][1]; dst[2] = xn[c0][2]; dst[3] = xn[c0][3];
        } else if (valid) {
            u32 col = (c0 << 7u) + (lane << 2u);
            trellis::load_x4(x + u64(r) * k + col, dst);
#if A8_FUSED_NORM
            af_apply_norm(dst, w_norm, b_norm, col, mean, inv, flags);
#endif
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
        }
    };

    __shared__ alignas(16) u32 tile[G][a8::TILE];
#if A8_GRAN == 1
    __shared__ alignas(16) float sxs[8];
#else
    __shared__ alignas(16) float sxs[G][8];
#endif
    bool dirty = false;
#pragma unroll
    for (u32 s = 0u; s < A8_FUSED_COUNT; s++) {
        u32* dst_s = out + u64(s) * slot_words;
        float* sx_s = reinterpret_cast<float*>(dst_s + data_words);
#if A8_GRAN == 1
        float v[NB][4];
        float amax = 0.0f;
#pragma unroll
        for (u32 c0 = 0u; c0 < NB; c0++) {
            float vn[4];
            read_norm(c0, vn);
            af_rot(v[c0], vn, suhs[s], (c0 << 7u) + (lane << 2u), valid);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[c0][0]), fabsf(v[c0][1])),
                                     fmaxf(fabsf(v[c0][2]), fabsf(v[c0][3]))));
        }
        amax = a8::warp_max(amax);
        if (dirty) prim::block_sync();
        if (lane == 0u) sxs[j] = amax / 127.0f;
#pragma unroll
        for (u32 cb = 0u; cb < NB; cb += G) {
            if (cb > 0u) prim::block_sync();
#pragma unroll
            for (u32 b = 0u; b < G; b++) a8::store_row(tile[b], j, lane, v[cb + b], amax);
            prim::block_sync();
            u32 b = tid >> 6u, idx = tid & 63u;
            if (b < G) {
                uint4* dst = reinterpret_cast<uint4*>(dst_s + (u64(rt) * NB + cb + b) * 2048u + (sub << 8u));
                af_st4(dst + idx, reinterpret_cast<const uint4*>(tile[b])[idx]);
            }
            if (cb == 0u && tid < 2u) {
                reinterpret_cast<uint4*>(sx_s + r0)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
            }
        }
        dirty = true;
#else
#pragma unroll
        for (u32 cb = 0u; cb < NB; cb += G) {
            if (dirty) prim::block_sync();
#pragma unroll
            for (u32 b = 0u; b < G; b++) {
                u32 c0 = cb + b;
                float vn[4], v[4];
                read_norm(c0, vn);
                af_rot(v, vn, suhs[s], (c0 << 7u) + (lane << 2u), valid);
                float sc = a8::store_row(tile[b], j, lane, v, a8::row_max(v));
                if (lane == 0u) sxs[b][j] = sc;
            }
            prim::block_sync();
            u32 b = tid >> 6u, idx = tid & 63u;
            if (b < G) {
                uint4* dst = reinterpret_cast<uint4*>(dst_s + (u64(rt) * NB + cb + b) * 2048u + (sub << 8u));
                af_st4(dst + idx, reinterpret_cast<const uint4*>(tile[b])[idx]);
            }
            if (tid < 2u * G) {
                u32 sb = tid >> 1u, half = tid & 1u;
                reinterpret_cast<uint4*>(sx_s + u64(cb + sb) * mpad + r0)[half] =
                    reinterpret_cast<const uint4*>(sxs[sb])[half];
            }
            dirty = true;
        }
#endif
    }
#endif
}
#endif
