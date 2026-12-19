// Streaming CUDA decode matmul for fp8_g128 weights.
#include <tessera/1/core>
#include <tessera/1/mma>
using namespace tessera;
#ifndef FG128_WARPS
#define FG128_WARPS 4u
#endif
#ifndef FG128_RN
#define FG128_RN 4u
#endif
#define FG128_THREADS (FG128_WARPS * 32u)

namespace {
TESSERA_FN float warp_sum_32(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
TESSERA_FN float4 load_x4(const u8* x, u64 idx, u32 flags) {
    if ((flags & 1u) == 0u) return *reinterpret_cast<const float4*>(x + idx * 4u);
    uint2 r = *reinterpret_cast<const uint2*>(x + idx * 2u);
    return make_float4(prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                       prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
}
TESSERA_FN void store_y(u8* y, u64 idx, float val, u32 flags) {
    if ((flags & 2u) != 0u) *reinterpret_cast<u16*>(y + idx * 2u) = prim::to_bf16(val);
    else *reinterpret_cast<float*>(y + idx * 4u) = val;
}
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN u32 ld_w_u32(const void* p) {
    u32 v; asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
TESSERA_FN uint4 ld_w_u4_cs(const void* p) {
    uint4 v; asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
#else
TESSERA_FN u32 ld_w_u32(const void* p) { return *reinterpret_cast<const u32*>(p); }
TESSERA_FN uint4 ld_w_u4_cs(const void* p) { return *reinterpret_cast<const uint4*>(p); }
#endif
template <u32 M_TILE>
TESSERA_FN void fp8_acc(const u8* x, u64 k_off, u32 m, u32 k, u32 flags, float sc, u32 qw, float (&acc)[M_TILE]) {
    float2 w01 = mma::e4m3x2_to_f32x2(qw), w23 = mma::e4m3x2_to_f32x2(qw >> 16u);
    if constexpr (M_TILE >= 8u) { w01.x *= sc; w01.y *= sc; w23.x *= sc; w23.y *= sc; }
#pragma unroll
    for (u32 mi = 0u; mi < M_TILE; mi++) {
        if (mi >= m) break;
        float4 xv = load_x4(x, u64(mi) * k + k_off, flags);
        if constexpr (M_TILE >= 8u) acc[mi] = fmaf(w23.y, xv.w, fmaf(w23.x, xv.z, fmaf(w01.y, xv.y, fmaf(w01.x, xv.x, acc[mi]))));
        else acc[mi] = fmaf(sc, fmaf(w23.y, xv.w, fmaf(w23.x, xv.z, fmaf(w01.y, xv.y, w01.x * xv.x))), acc[mi]);
    }
}
template <u32 M_TILE, u32 RN>
TESSERA_FN void fp8_g128_mv_run(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    alignas(16) __shared__ u32 sm[FG128_WARPS][264];
    u32 c0 = (blockIdx.x * FG128_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 cnt = (n - c0 > RN) ? RN : (n - c0), ng = k >> 7u;
    float acc[RN][M_TILE] = {};
    if (ng >= 8u && (ng & 7u) == 0u && (reinterpret_cast<u64>(w) & 15u) == 0u) {
        u32* wsm = sm[warp];
        uint4* wsm4 = reinterpret_cast<uint4*>(wsm);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) break;
            const u8* rw = w + u64(c0 + r) * ng * 132u;
            for (u32 g0 = 0u; g0 < ng; g0 += 8u) {
                const u8* cp = rw + u64(g0) * 132u;
                wsm4[lane] = ld_w_u4_cs(cp + u64(lane) * 16u);
                wsm4[32u + lane] = ld_w_u4_cs(cp + 512u + u64(lane) * 16u);
                if (lane < 2u) wsm4[64u + lane] = ld_w_u4_cs(cp + 1024u + u64(lane) * 16u);
                __syncwarp();
#pragma unroll 1
                for (u32 j = 0u; j < 8u; j++)
                    fp8_acc<M_TILE>(x, u64(g0 + j) * 128u + u64(lane) * 4u, m, k, flags,
                                    __uint_as_float(wsm[j * 33u]), wsm[j * 33u + 1u + lane], acc[r]);
                __syncwarp();
            }
        }
    } else
    for (u32 g = 0u; g < ng; g++) {
        u64 k_off = u64(g) * 128u + u64(lane) * 4u;
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) break;
            const u8* bp = w + (u64(c0 + r) * ng + g) * 132u;
            float sc = __uint_as_float(ld_w_u32(bp)); u32 qw = ld_w_u32(bp + 4u + u64(lane) * 4u);
            fp8_acc<M_TILE>(x, k_off, m, k, flags, sc, qw, acc[r]);
        }
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        if (r >= cnt) break;
#pragma unroll
        for (u32 mi = 0u; mi < M_TILE; mi++) {
            if (mi >= m) break;
            float v = warp_sum_32(acc[r][mi]);
            if (lane == 0u) store_y(y, u64(mi) * n + c0 + r, v, flags);
        }
    }
}
}  // namespace

#define FG128_DEF(NAME, M_TILE) \
    extern "C" __global__ __launch_bounds__(FG128_THREADS) void NAME( \
        const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) { \
        fp8_g128_mv_run<M_TILE, FG128_RN>(x, w, y, m, n, k, flags); }
FG128_DEF(tessera_fp8_g128_r1, 1u)
FG128_DEF(tessera_fp8_g128_r2, 2u)
FG128_DEF(tessera_fp8_g128_r4, 4u)
FG128_DEF(tessera_fp8_g128_r8, 8u)
FG128_DEF(tessera_fp8_g128_r16, 16u)
#undef FG128_DEF
