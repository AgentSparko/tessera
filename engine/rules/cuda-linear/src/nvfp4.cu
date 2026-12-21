// One group of sixteen weights per lane.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"

#if defined(TESSERA_CUDA)
using namespace tessera;

// No output tile straddles a matrix boundary.
#if NV4_MULTI
#define NV4_SLOT(i) , const u8* w##i, u8* y##i, u32 n##i
#define NV4_MORE NV4_SLOT(1) NV4_SLOT(2) NV4_SLOT(3)
#define NV4_NEXT(i) if (col >= n) { col -= n; w = w##i; y = y##i; n = n##i; }
#define NV4_SELECT NV4_NEXT(1) NV4_NEXT(2) NV4_NEXT(3)
#else
#define NV4_MORE
#define NV4_SELECT
#endif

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
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 lane = threadIdx.x % 32u;
    u64 col = u64(blockIdx.x) * NV4_WARPS + threadIdx.x / 32u;
    NV4_SELECT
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
        constexpr u32 pairs = NV4_MULTI ? 2 : 4;
#pragma unroll pairs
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

TESSERA_FN void nv4_store(const float acc[][4], u8* y, u64 base, u64 col,
                          u32 m, u32 n, u32 flags, float head, u32 r, u32 q) {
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
} // namespace

// Group products fit BF16. Apply the tensor scale after accumulation.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 lane = threadIdx.x % 32u, r = lane / 4, q = lane % 4;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + threadIdx.x / 32u) * 8;
    NV4_SELECT
    if (col >= n) return;
    u64 base = u64(blockIdx.y) * 16 * NV4_TILES;
    u64 src = col + r < n ? col + r : col;
    const u8* row = w + 4 + src * (k / 16u) * 9;
    float acc[NV4_TILES][4] = {};
    constexpr u32 unroll = NV4_MULTI ? 1 : 2;
#pragma unroll unroll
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
    nv4_store(acc, y, base, col, m, n, flags, head, r, q);
}
#endif

#if defined(TESSERA_CUDA) && NV4_A4 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
namespace {
struct Nv4Block {
    u32 p[8];
    u32 scales;
};

TESSERA_FN u32 nv4_encode(float x, float y) {
    u16 pair;
    asm("{.reg .b8 e; cvt.rn.satfinite.e2m1x2.f32 e,%1,%2; cvt.u16.u8 %0,e;}"
        : "=h"(pair) : "f"(y), "f"(x));
    return pair;
}

TESSERA_FN u32 nv4_scales(u32 mask, u32 s) {
    s |= __shfl_xor_sync(mask, s, 1, 4) << 8;
    return s | (__shfl_xor_sync(mask, s, 2, 4) << 16);
}

// Four lanes unpack nine words.
TESSERA_FN u32 nv4_weight(const u8* w, u32 q, u32& b0, u32& b1) {
    const u32* u = reinterpret_cast<const u32*>(w) + q * 2;
    u32 l = u[0], m = u[1], h = u[2];
    u32 x = q == 3 ? m : __funnelshift_r(l, m, 8 * (q + 1));
    u32 y = q == 3 ? h : __funnelshift_r(m, h, 8 * (q + 1));
    u32 p0 = __shfl_sync(0xffffffff, x, q / 2, 4);
    u32 p1 = __shfl_sync(0xffffffff, y, q / 2, 4);
    u32 p2 = __shfl_sync(0xffffffff, x, 2 + q / 2, 4);
    u32 p3 = __shfl_sync(0xffffffff, y, 2 + q / 2, 4);
    b0 = (q & 1) ? p1 : p0;
    b1 = (q & 1) ? p3 : p2;
    return nv4_scales(0xffffffff, (l >> (8 * q)) & 255);
}
} // namespace

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_pack(
    const u8* x, Nv4Block* out, u32 groups, u32 bf, float scale) {
    u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 mask = __ballot_sync(0xffffffff, i < groups);
    if (i >= groups) return;
    float v[16], mx = 0;
#pragma unroll
    for (u32 t = 0; t < 4; t++) {
        float4 a = nv4_input(x, 16ull * i + 4 * t, bf);
        v[4 * t] = a.x; v[4 * t + 1] = a.y; v[4 * t + 2] = a.z; v[4 * t + 3] = a.w;
    }
#pragma unroll
    for (u32 t = 0; t < 16; t++) mx = fmaxf(mx, fabsf(v[t]));
    u8 s = prim::to_e4m3(fminf(448.0f, (mx / 6.0f) / scale));
    float den = scale * prim::from_e4m3(s);
    u32 p[2] = {};
#pragma unroll
    for (u32 t = 0; t < 8; t++) {
        u32 code = s ? nv4_encode(v[2 * t] / den, v[2 * t + 1] / den) : 0;
        p[t / 4] |= code << (8 * (t % 4));
    }
    Nv4Block& r = out[i / 4];
    r.p[2 * (i % 4)] = p[0];
    r.p[2 * (i % 4) + 1] = p[1];
    u32 scales = nv4_scales(mask, s);
    if (i % 4 == 0) r.scales = scales;
}

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_a4(
    const Nv4Block* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    u32 lane = threadIdx.x % 32u, r = lane / 4, q = lane % 4;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + threadIdx.x / 32u) * 8;
    NV4_SELECT
    if (col >= n) return;
    u64 base = u64(blockIdx.y) * 16 * NV4_TILES;
    u64 src = col + r < n ? col + r : col;
    const u8* row = w + 4 + src * (k / 16u) * 9;
    float acc[NV4_TILES][4] = {};
#pragma unroll 1
    for (u32 i = 0; i < k / 64; i++) {
        u32 b0, b1;
        u32 sb = nv4_weight(row + 36ull * i, q, b0, b1);
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u64 rr = base + 16 * j + r;
            const Nv4Block& lo = x[(rr < m ? rr : base) * (k / 64) + i];
            const Nv4Block& hi = x[(rr + 8 < m ? rr + 8 : base) * (k / 64) + i];
            u32 sa = (q & 1) ? hi.scales : lo.scales;
            asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                : "r"(lo.p[q]), "r"(hi.p[q]), "r"(lo.p[4 + q]), "r"(hi.p[4 + q]),
                  "r"(b0), "r"(b1), "r"(sa), "r"(sb));
        }
    }
    float head = *reinterpret_cast<const float*>(w) * scale;
    nv4_store(acc, y, base, col, m, n, flags, head, r, q);
}
#endif
