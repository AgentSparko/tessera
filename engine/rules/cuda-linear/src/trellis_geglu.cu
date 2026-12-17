#include <tessera/1/core>
#include <tessera/1/trellis>
#include "a8.cuh"
using namespace tessera;

#if defined(TESSERA_CUDA)

#if !defined(GEGLU_FMT)
#define GEGLU_FMT 0
#define GEGLU_MX8 0
#define GEGLU_SINGLE_NBLK 0
#define GEGLU_G_BF16 1
#define GEGLU_U_BF16 1
#define GEGLU_TURNED 1
#endif

#if !defined(GEGLU_STREAM)
#define GEGLU_STREAM 0
#endif

#if !defined(GEGLU_BLK)
#if GEGLU_FMT == 0
#if GEGLU_MX8
#define GEGLU_BLK 6
#else
#define GEGLU_BLK 4
#endif
#elif GEGLU_FMT == 2
#define GEGLU_BLK 6
#elif GEGLU_SINGLE_NBLK > 8
#define GEGLU_BLK 2
#elif GEGLU_SINGLE_NBLK > 4
#define GEGLU_BLK 4
#elif GEGLU_SINGLE_NBLK > 0
#define GEGLU_BLK 6
#else
#define GEGLU_BLK 4
#endif
#endif

namespace {

constexpr u32 GEGLU_THREADS = 256u;

static __device__ __forceinline__ float geglu_act(float g) {
    float c = fminf(fmaxf(0.7978846f * (g + 0.044715f * g * g * g), -8.0f), 8.0f);
    float t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(c));
#else
    t = tanhf(c);
#endif
    return 0.5f * g * (1.0f + t);
}

template <bool BF16>
static __device__ __forceinline__ void geglu_ld4(const u8* base, u64 off, float dst[4]) {
    if constexpr (BF16) {
        uint2 w;
        const u16* p = reinterpret_cast<const u16*>(base) + off;
        asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(w.x), "=r"(w.y) : "l"(p));
        dst[0] = __uint_as_float(w.x << 16u);
        dst[1] = __uint_as_float(w.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(w.y << 16u);
        dst[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        const float* p = reinterpret_cast<const float*>(base) + off;
        asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
            : "l"(p));
    }
}

static __device__ __forceinline__ void geglu_st4(uint4* dst, uint4 val) {
#if GEGLU_STREAM
    trellis::store_cs_v4(dst, val);
#else
    *dst = val;
#endif
}

static __device__ __forceinline__ void geglu_eval_rot(
    const u8* gate, const u8* up, const float* suh, u64 row_off, u32 col, float v[4]) {
    float g[4], u[4];
    geglu_ld4<GEGLU_G_BF16 != 0>(gate, row_off + col, g);
    geglu_ld4<GEGLU_U_BF16 != 0>(up, row_off + col, u);
#if GEGLU_TURNED
    float sc[4];
    trellis::load4(suh + col, sc);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = geglu_act(g[i]) * u[i] * sc[i];
    trellis::wht128(v, trellis::INV_SQRT128);
#else
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = geglu_act(g[i]) * u[i];
#endif
}

}  // namespace

#if GEGLU_FMT == 0
#if GEGLU_MX8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr bool GEGLU_USE_MX8 = true;
constexpr u32 GEGLU_TILE = trellis::MX8_TILE;
#else
constexpr bool GEGLU_USE_MX8 = false;
constexpr u32 GEGLU_TILE = 512u;
#endif
constexpr u32 GEGLU_STRIDE = 8u * GEGLU_TILE;
#endif

// Fused GeGLU activation and trellis prefill activation prep.
extern "C" __global__ __launch_bounds__(GEGLU_THREADS, GEGLU_BLK) void dtr_prep_geglu(
    const u8* gate, const u8* up, const float* suh, float* out, u32 m, u32 k, u32 phase) {
    const u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    const u32 c0 = blockIdx.x, nblk = k >> 7u;
#if GEGLU_FMT == 0
    (void)phase;
    u32 rt = blockIdx.y, r0 = rt << 6u;
    if (r0 >= m) return;
    u32 nr = min(64u, m - r0), active_ti = (nr + 7u) >> 3u;
    __shared__ alignas(16) u32 btab[GEGLU_STRIDE];
    u32 col = (c0 << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#if GEGLU_TURNED
    trellis::load4(suh + col, sc);
#endif
#pragma unroll
    for (u32 ti = 0u; ti < 8u; ti++) {
        if (ti >= active_ti) break;
        u32 r = (ti << 3u) + j;
        float v[4] = {};
        if (r < nr) {
            float g[4], u[4];
            u64 off = u64(r0 + r) * k + col;
            geglu_ld4<GEGLU_G_BF16 != 0>(gate, off, g);
            geglu_ld4<GEGLU_U_BF16 != 0>(up, off, u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = geglu_act(g[i]) * u[i] * sc[i];
#if GEGLU_TURNED
            trellis::wht128(v, trellis::INV_SQRT128);
#endif
        }
        trellis::store_frag<GEGLU_USE_MX8>(btab + ti * GEGLU_TILE, j, lane, r < nr, v);
    }
    prim::block_sync();
    u32 n_v4 = active_ti * (GEGLU_TILE >> 2u);
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + (u64(rt) * nblk + c0) * GEGLU_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(btab);
    for (u32 i = tid; i < n_v4; i += GEGLU_THREADS) geglu_st4(dst + i, src[i]);
#else
    const u32 mpad = ((m + 63u) >> 6u) << 6u;
    float* scales = out + u64(mpad >> 6u) * nblk * 8u * a8::TILE;
#if GEGLU_FMT == 1 && GEGLU_SINGLE_NBLK > 0
    (void)phase;
    (void)c0;
    constexpr u32 NB = GEGLU_SINGLE_NBLK;
    constexpr u32 G = (NB % 4u == 0u) ? 4u : ((NB % 2u == 0u) ? 2u : 1u);
    u32 row8 = blockIdx.y, r0 = row8 << 3u;
    if (r0 >= m) return;
    u32 rt = row8 >> 3u, ti = row8 & 7u, r = r0 + j;
    bool live = r < m;
    u64 row_off = u64(r) * k;
    float v[NB][4];
    float amax = 0.0f;
#pragma unroll
    for (u32 cb = 0u; cb < NB; cb++) {
        if (live) {
            geglu_eval_rot(gate, up, suh, row_off, (cb << 7u) + (lane << 2u), v[cb]);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[cb][0]), fabsf(v[cb][1])),
                                     fmaxf(fabsf(v[cb][2]), fabsf(v[cb][3]))));
        } else {
            v[cb][0] = v[cb][1] = v[cb][2] = v[cb][3] = 0.0f;
        }
    }
    amax = a8::warp_max(amax);
    __shared__ alignas(16) u32 tile[G][a8::TILE];
    u32* base = reinterpret_cast<u32*>(out) + u64(rt) * NB * 8u * a8::TILE + u64(ti) * a8::TILE;
    if (live && lane == 0u) scales[r] = amax / 127.0f;
    for (u32 cb = 0u; cb < NB; cb += G) {
#pragma unroll
        for (u32 b = 0u; b < G; b++) a8::store_row(tile[b], j, lane, v[cb + b], amax);
        prim::block_sync();
        for (u32 i = tid; i < G * 64u; i += GEGLU_THREADS) {
            u32 b = i >> 6u, idx = i & 63u;
            uint4* dst = reinterpret_cast<uint4*>(base + u64(cb + b) * 8u * a8::TILE);
            geglu_st4(dst + idx, reinterpret_cast<const uint4*>(tile[b])[idx]);
        }
        if (cb + G < NB) prim::block_sync();
    }
#elif GEGLU_FMT == 2
    (void)phase;
    u32 row8 = blockIdx.y, r0 = row8 << 3u;
    if (r0 >= m) return;
    u32 rt = row8 >> 3u, ti = row8 & 7u, r = r0 + j;
    __shared__ alignas(16) u32 tile[a8::TILE];
    float v[4] = {};
    if (r < m) geglu_eval_rot(gate, up, suh, u64(r) * k, (c0 << 7u) + (lane << 2u), v);
    float s = a8::store_row(tile, j, lane, v, a8::row_max(v));
    if (r < m && lane == 0u) scales[u64(c0) * mpad + r] = s;
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<u32*>(out) + ((u64(rt) * nblk + c0) * 8u + ti) * a8::TILE);
    if (tid < 64u) geglu_st4(dst + tid, reinterpret_cast<const uint4*>(tile)[tid]);
#else
    u32 rt = blockIdx.y, r0 = rt << 6u;
    if (r0 >= m) return;
    __shared__ alignas(16) u32 tile[8u * a8::TILE];
    float* part = scales + mpad;
    u32 col = (c0 << 7u) + (lane << 2u);
    for (u32 ti = 0u; ti < 8u; ti++) {
        u32 r = r0 + (ti << 3u) + j;
        float v[4] = {};
        if (r < m) geglu_eval_rot(gate, up, suh, u64(r) * k, col, v);
        if (phase == 0u) {
            float amax = a8::row_max(v);
            if (r < m && lane == 0u) part[u64(r) * nblk + c0] = amax;
            continue;
        }
        float amax = 0.0f;
        if (r < m) {
            const float* pr = part + u64(r) * nblk;
            for (u32 b = lane; b < nblk; b += 32u) amax = fmaxf(amax, pr[b]);
        }
        amax = a8::warp_max(amax);
        float s = a8::store_row(tile + ti * a8::TILE, j, lane, v, amax);
        if (c0 == 0u && r < m && lane == 0u) scales[r] = s;
    }
    if (phase == 0u) return;
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<u32*>(out) + (u64(rt) * nblk + c0) * 8u * a8::TILE);
    for (u32 i = tid; i < 512u; i += GEGLU_THREADS) {
        geglu_st4(dst + i, reinterpret_cast<const uint4*>(tile)[i]);
    }
#endif
#endif
}

#endif
