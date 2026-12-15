#include <tessera/1/core>
#include <tessera/1/trellis>
using namespace tessera;
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
#if defined(TESSERA_HIP)
constexpr u32 DTR_TILE = 512u;
#else
#if !defined(DTR_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_MX8 1
constexpr u32 DTR_TILE = trellis::MX8_TILE;
#else
#define DTR_MX8 0
constexpr u32 DTR_TILE = 512u;
#endif
#endif
#define DTR_THREADS 256
#ifndef DTR_PREP_BLK
#if defined(DTR_MX8) && DTR_MX8
#define DTR_PREP_BLK 6
#else
#define DTR_PREP_BLK 4
#endif
#endif
#if defined(TESSERA_HIP) && defined(DTR_PREP_WAVES)
#define DTR_PREP_BOUNDS __launch_bounds__(DTR_THREADS) __attribute__((amdgpu_waves_per_eu(DTR_PREP_WAVES, 16)))
#else
#define DTR_PREP_BOUNDS __launch_bounds__(DTR_THREADS, DTR_PREP_BLK)
#endif

constexpr u32 DTR_STRIDE = 8u * DTR_TILE;

static __device__ __forceinline__ void pf_store_frag(u32* tile, u32 row, u32 lane, bool valid,
                                                     const float v[4]) {
#if defined(TESSERA_HIP)
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    _Float16(*sh)[8][16] = reinterpret_cast<_Float16(*)[8][16]>(tile);
    u32 u = lane >> 2u, kk = (lane & 3u) << 2u;
    *reinterpret_cast<f16x4*>(&sh[u][row][kk]) =
        valid ? (f16x4){static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]),
                        static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])}
              : (f16x4){static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                        static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
#else
    trellis::store_frag<DTR_MX8>(tile, row, lane, valid, v);
#endif
}

static __device__ __forceinline__ void pf_write_v4(float* out, const u32* src, u64 slot_off,
                                                   u64 blk_off, u32 ti, u32 idx) {
#if defined(TESSERA_HIP)
    u32 su = idx >> 4u, sq = idx & 15u;
    u16* dst = reinterpret_cast<u16*>(out) + (slot_off + blk_off) * 2ull + u64(su) * 1024u +
               u64(ti) * 128u;
    reinterpret_cast<uint4*>(dst)[sq] = reinterpret_cast<const uint4*>(src)[idx];
#else
    uint4* dst =
        reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + slot_off + blk_off + ti * DTR_TILE);
#if defined(DTR_PREP_STREAM) && DTR_PREP_STREAM
    trellis::store_cs_v4(dst + idx, reinterpret_cast<const uint4*>(src)[idx]);
#else
    dst[idx] = reinterpret_cast<const uint4*>(src)[idx];
#endif
#endif
}

static __device__ __forceinline__ void pf_load4(const u8* p, u32 col, bool bf16, float v[4]) {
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

static __device__ __forceinline__ float pf_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
#if defined(TESSERA_HIP)
        v += __shfl_xor(v, static_cast<int>(off));
#else
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
    }
    return v;
}

static __device__ __forceinline__ void pf_rot(float t[4], const float vn[4], const float* suh,
                                              u32 col, bool valid, bool turned) {
    if (!valid) { t[0] = t[1] = t[2] = t[3] = 0.0f; return; }
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned) trellis::load4(suh + col, sc);
    for (u32 i = 0u; i < 4u; i++) t[i] = vn[i] * sc[i];
    if (turned) trellis::wht128(t, trellis::INV_SQRT128);
}

// Fused norm and multi-output trellis input rotation per 8-row tile.
#if !defined(TESSERA_HIP) && defined(DTR_FORCE_FP16)
extern "C" __global__ DTR_PREP_BOUNDS void dtr_prep_fused_f16(
#else
extern "C" __global__ DTR_PREP_BOUNDS void dtr_prep_fused(
#endif
    const trellis::x_t* x, const u8* w_norm, const u8* b_norm, const float* suh0, const float* suh1,
    const float* suh2, const float* suh3, float* out, u32 m, u32 k, float eps, u32 count,
    u32 flags) {
    u32 r0 = blockIdx.y << 3u, nblk = k >> 7u;
    bool do_norm = (flags & 32u) != 0u;
    bool split_silu = (flags & 128u) != 0u;
    if (r0 >= m || (!do_norm && blockIdx.x >= nblk)) return;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = r0 + j;
    bool valid = r < m;
    bool has_w = (flags & 1u) != 0u, w_bf16 = (flags & 2u) != 0u;
    bool has_b = (flags & 4u) != 0u, b_bf16 = (flags & 8u) != 0u;
    bool center = (flags & 16u) != 0u, turned = (flags & 64u) != 0u;
    float mean = 0.0f, inv = 1.0f;
    if (do_norm && valid) {
        const trellis::x_t* xr = x + u64(r) * k + (lane << 2u);
        if (center) {
            float s = 0.0f;
            for (u32 c0 = 0u; c0 < nblk; c0++) {
                float v[4];
                trellis::load_x4(xr + (c0 << 7u), v);
                s += (v[0] + v[1]) + (v[2] + v[3]);
            }
            mean = pf_warp_sum(s) / float(k);
        }
        float sq = 0.0f;
        for (u32 ci = 0u; ci < nblk; ci++) {
            u32 c0 = center ? (nblk - 1u - ci) : ci;
            float v[4];
            trellis::load_x4(xr + (c0 << 7u), v);
            v[0] -= mean;
            v[1] -= mean;
            v[2] -= mean;
            v[3] -= mean;
            sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], sq))));
        }
        inv = rsqrtf(pf_warp_sum(sq) / float(k) + eps);
    }
    __shared__ alignas(16) u32 sm[4][DTR_TILE];
    u32 rt = blockIdx.y >> 3u, ti = blockIdx.y & 7u, buf = 0u;
    u64 slot_stride = u64((m + 63u) >> 6u) * nblk * DTR_STRIDE;
    constexpr u32 NV4 = DTR_TILE >> 2u;
    u32 c_start = do_norm ? 0u : blockIdx.x, c_end = do_norm ? nblk : (blockIdx.x + 1u);
    bool rev = do_norm && !center;
    for (u32 ci = 0u; ci < c_end - c_start; ci++) {
        u32 c0 = rev ? (c_end - 1u - ci) : (c_start + ci);
        u32 col = (c0 << 7u) + (lane << 2u);
        float vn[4] = {};
        if (valid) {
            if (split_silu) {
                u64 row_base = u64(r) * (u64(k) << 1u) + col;
                float g[4], v[4];
                trellis::load_x4(x + row_base, g);
                trellis::load_x4(x + row_base + k, v);
                for (u32 i = 0u; i < 4u; i++) vn[i] = (g[i] / (1.0f + expf(-g[i]))) * v[i];
            } else {
                trellis::load_x4(x + u64(r) * k + col, vn);
                if (do_norm) {
                    for (u32 i = 0u; i < 4u; i++) vn[i] = (vn[i] - mean) * inv;
                    if (has_w) {
                        float w[4];
                        pf_load4(w_norm, col, w_bf16, w);
                        for (u32 i = 0u; i < 4u; i++) vn[i] *= w[i];
                    }
                    if (has_b) {
                        float b[4];
                        pf_load4(b_norm, col, b_bf16, b);
                        for (u32 i = 0u; i < 4u; i++) vn[i] += b[i];
                    }
                }
            }
        }
        u64 blk_off = (u64(rt) * nblk + c0) * DTR_STRIDE;
        if (count == 2u || count == 4u) {
            for (u32 pair = 0u; pair < (count >> 1u); pair++) {
                u32 base = buf << 1u;
                float t[4];
                pf_rot(t, vn, (pair == 0u) ? suh0 : suh2, col, valid, turned);
                pf_store_frag(sm[base], j, lane, valid, t);
                pf_rot(t, vn, (pair == 0u) ? suh1 : suh3, col, valid, turned);
                pf_store_frag(sm[base + 1u], j, lane, valid, t);
                prim::block_sync();
                u32 s = tid >> 7u, idx = tid & 127u;
                if (idx < NV4) {
                    pf_write_v4(out, sm[base + s], u64((pair << 1u) + s) * slot_stride, blk_off,
                                ti, idx);
                }
                buf ^= 1u;
            }
            continue;
        }
        for (u32 s = 0u; s < count; s++) {
            const float* suh_p = (s == 0u) ? suh0 : ((s == 1u) ? suh1 : ((s == 2u) ? suh2 : suh3));
            float t[4];
            pf_rot(t, vn, suh_p, col, valid, turned);
            pf_store_frag(sm[buf], j, lane, valid, t);
            prim::block_sync();
            if (tid < NV4) pf_write_v4(out, sm[buf], u64(s) * slot_stride, blk_off, ti, tid);
            buf ^= 1u;
        }
    }
}

#endif
