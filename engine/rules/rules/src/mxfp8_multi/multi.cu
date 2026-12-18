// Workgroups never cross projection boundaries.
#include <tessera/1/core>

#if defined(TESSERA_HIP)
using namespace tessera;

#ifndef MX_COLS
#define MX_COLS 1
#endif
#ifdef MX_WAVES
#define MX_BOUNDS(N) __launch_bounds__(N) __attribute__((amdgpu_waves_per_eu(MX_WAVES, 16)))
#else
#define MX_BOUNDS(N) __launch_bounds__(N)
#endif

namespace {

struct Projection {
    const u8* weights;
    u8* output;
    u32 n;
    u32 tile;
    u32 fmt;
    bool split;
};

template <bool BF>
TESSERA_FN float4 activation(const u8* x, u64 i) {
    if constexpr (!BF) return *reinterpret_cast<const float4*>(x + i * 4);
    const u16* p = reinterpret_cast<const u16*>(x) + i;
    return make_float4(prim::from_bf16(p[0]), prim::from_bf16(p[1]),
                       prim::from_bf16(p[2]), prim::from_bf16(p[3]));
}

// Stage one 33-byte block per lane.
TESSERA_FN void stage(u32* tile, const u8* w, u32 lane) {
    uint4* dst = reinterpret_cast<uint4*>(tile);
#pragma unroll
    for (u32 i = lane; i < 66; i += 32) {
        uint4 v;
        __builtin_memcpy(&v, w + 16 * i, sizeof(v));
        dst[i] = v;
    }
    asm volatile("" ::: "memory");
}

template <bool Tail>
TESSERA_FN float dot(const u32* tile, const u8* w, u32 lane, const float4 (&x)[8]) {
    u32 start = lane * 33;
    u32 pos = (start + 1) / 4;
    u32 prev = Tail ? 0 : tile[pos];
    u32 exp = Tail ? w[0] : (tile[start / 4] >> (8 * (start % 4))) & 255;
    float scale = __uint_as_float(exp == 0 ? 0x00400000u : exp == 255 ? 0x7fc00000u : exp << 23);
    float part = 0;
#pragma unroll
    for (u32 q = 0; q < 8; ++q) {
        u32 packed;
        if constexpr (Tail) {
            __builtin_memcpy(&packed, w + 1 + 4 * q, 4);
        } else {
            u32 next = tile[pos + q + 1];
            packed = __builtin_amdgcn_alignbyte(next, prev, (start + 1) % 4);
            prev = next;
        }
        float4 v = prim::scale4(prim::from_e4m3x4(packed), scale);
        part = fmaf(v.x, x[q].x, part);
        part = fmaf(v.y, x[q].y, part);
        part = fmaf(v.z, x[q].z, part);
        part = fmaf(v.w, x[q].w, part);
    }
    return part;
}

template <bool BF, bool Split, u32 Cols>
TESSERA_FN void project(const u8* x, u32 k, Projection p, u32* tile, float* partial) {
    u32 wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    u64 base = Split ? p.tile : (u64(p.tile) * 4 + wave) * Cols;
    if (base >= p.n) return;
    u64 groups = k / 32;
    const u8* w = p.weights + base * groups * 33;
    float sum[Cols] = {};
    if (lane == 0) tile[264] = 0;
    for (u64 g = Split ? wave * 32 : 0; g + 32 <= groups; g += Split ? 128 : 32) {
        float4 xv[8];
#pragma unroll
        for (u32 q = 0; q < 8; ++q) xv[q] = activation<BF>(x, (g + lane) * 32 + 4 * q);
#pragma unroll
        for (u32 c = 0; c < Cols; ++c) {
            if (base + c >= p.n) break;
            stage(tile, w + (c * groups + g) * 33, lane);
            sum[c] += dot<false>(tile, nullptr, lane, xv);
            asm volatile("" ::: "memory");
        }
    }
    u64 last = groups / 32 * 32 + lane;
    if ((!Split || wave == 0) && last < groups) {
        float4 xv[8];
#pragma unroll
        for (u32 q = 0; q < 8; ++q) xv[q] = activation<BF>(x, last * 32 + 4 * q);
#pragma unroll
        for (u32 c = 0; c < Cols; ++c) {
            if (base + c < p.n) sum[c] += dot<true>(tile, w + (c * groups + last) * 33, lane, xv);
        }
    }
#pragma unroll
    for (u32 c = 0; c < Cols; ++c) {
        float v = prim::wave_sum_f32(sum[c]);
        if constexpr (Split) {
            if (lane == 0) partial[wave] = v;
            prim::block_sync();
            if (wave != 0) return;
            v = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        }
        if (lane == 0 && base + c < p.n) prim::store_fmt(p.output, base + c, v, p.fmt);
    }
}

}  // namespace

#define MX_ARG(I) const u8* w##I, u8* y##I, u32 n##I, u32 end##I
#define MX_PICK(I, START)                                                                          \
    if (blockIdx.x < end##I)                                                                       \
        p = {w##I, y##I, n##I, blockIdx.x - START, (mask >> I) & 1u, bool((split >> I) & 1u)};

#define MX_ENTRY(NAME, BF)                                                                         \
    extern "C" __global__ MX_BOUNDS(128) void NAME(                                                \
        const u8* x, u32 k, u32 mask, u32 split, MX_ARG(0), MX_ARG(1), MX_ARG(2), MX_ARG(3),       \
        MX_ARG(4), MX_ARG(5)) {                                                                    \
        Projection p;                                                                              \
        MX_PICK(0, 0) else MX_PICK(1, end0) else MX_PICK(2, end1) else MX_PICK(3, end2)            \
            else MX_PICK(4, end3) else MX_PICK(5, end4) else return;                               \
        alignas(16) __shared__ u32 tiles[4][268];                                                  \
        __shared__ float partial[4];                                                               \
        u32* tile = tiles[threadIdx.x / 32];                                                       \
        if (p.split) project<BF, true, 1>(x, k, p, tile, partial);                                 \
        else project<BF, false, MX_COLS>(x, k, p, tile, partial);                                  \
    }

MX_ENTRY(rocm_mxfp8_multi_f32, false)
MX_ENTRY(rocm_mxfp8_multi_bf16, true)

#endif
