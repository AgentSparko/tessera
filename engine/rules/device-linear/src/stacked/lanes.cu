#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#ifndef TM_WARPS
#define TM_WARPS 8u
#endif
#ifndef ST_TC_BLK
#define ST_TC_BLK 4
#endif
#ifndef ST_LANES_BLK
#define ST_LANES_BLK 4
#endif

#if defined(TESSERA_CUDA)

constexpr u32 ST_TC_THREADS = 128u;
constexpr u32 ST_LANES_THREADS = 256u;

// Tensor-Core BF16 stacked matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(ST_TC_THREADS, ST_TC_BLK) void tessera_stacked_lanes_tc(
    const mma::x_t* x, const u16* w, mma::y_t* out, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    u32 rtiles = (rows + 15u) >> 4u;
    u32 batch = blockIdx.y / rtiles;
    u32 r0 = (blockIdx.y % rtiles) << 4u;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    const u16* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs + u64(r0) * o_rs;
    u32 nr = min(rows - r0, 16u);
    if ((k & 255u) == 0u && (col_step & 7u) == 0u && (reinterpret_cast<u64>(wb) & 15ull) == 0ull) {
        fg_bf16_coal16<false>(xb, wb, nullptr, ob, nr, n, k, col_step, x_rs, o_rs, 0u, 0u, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<2u, false>(xb, wb, nullptr, ob, nr, n, k, col_step, x_rs, o_rs, 0u, 0u, 1u,
                              sm.base);
    }
}

#if defined(ST_I8G) && ST_I8G > 0
using st_lw_t = u8;
static __device__ __forceinline__ u32 st_lanes_ld_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 v; asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
#else
    return __ldg(reinterpret_cast<const u32*>(p));
#endif
}
static __device__ __forceinline__ uint4 st_lanes_ld_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d[4]; mma::ld_nc_v4<true>(static_cast<const u8*>(p), d); return make_uint4(d[0], d[1], d[2], d[3]);
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
static __device__ __forceinline__ float st_lanes_dot4_u32(u32 qw, float4 x) {
    float d = static_cast<float>(static_cast<signed char>(qw & 0xFFu)) * x.x;
    d = fmaf(static_cast<float>(static_cast<signed char>((qw >> 8u) & 0xFFu)), x.y, d);
    d = fmaf(static_cast<float>(static_cast<signed char>((qw >> 16u) & 0xFFu)), x.z, d);
    return fmaf(static_cast<float>(static_cast<signed char>(qw >> 24u)), x.w, d);
}
#else
using st_lw_t = u16;
#endif

template <u32 M_TILE>
static __device__ __forceinline__ void st_lanes_run(
    const mma::x_t* x, const st_lw_t* w, mma::y_t* out, u32 len, u32 rows, u32 n, u32 k,
    u32 block, u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, idx = blockIdx.x * TM_WARPS + warp;
    if (idx >= len) return;
    u32 batch = idx / n, col = idx - batch * n, r0 = blockIdx.y * M_TILE, nr = min(rows - r0, M_TILE);
    const st_lw_t* wr = w + u64(batch) * block + first + u64(col) * col_step;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[M_TILE] = {};
    bool done = false;
#if defined(ST_I8G) && ST_I8G == 64
    __shared__ alignas(16) u8 sm[TM_WARPS][544];
    if ((k & 511u) == 0u && (reinterpret_cast<u64>(wr) & 15ull) == 0ull && (col_step & 15u) == 0u) {
        done = true;
        u8* buf = sm[warp];
        u32 chunks = k >> 9u, blk = lane >> 2u, q = lane & 3u;
        uint4 v0 = st_lanes_ld_v4(wr + u64(lane) * 16u);
        uint4 v1 = (lane == 0u) ? st_lanes_ld_v4(wr + 512u) : make_uint4(0u, 0u, 0u, 0u);
        bool full = (nr == M_TILE);
        for (u32 ch = 0u; ch < chunks; ch++) {
            __syncwarp();
            reinterpret_cast<uint4*>(buf)[lane] = v0;
            if (lane == 0u) reinterpret_cast<uint4*>(buf)[32u] = v1;
            __syncwarp();
            if (ch + 1u < chunks) {
                const u8* nxt = wr + u64(ch + 1u) * 528u;
                v0 = st_lanes_ld_v4(nxt + u64(lane) * 16u);
                if (lane == 0u) v1 = st_lanes_ld_v4(nxt + 512u);
            }
            const u8* bp = buf + blk * 66u, *qp = bp + 2u + (q << 4u);
            float sc = mma::f16_to_f32(*reinterpret_cast<const u16*>(bp)), part[M_TILE] = {};
            u32 base = (ch << 9u) + (blk << 6u) + (q << 4u);
#pragma unroll
            for (u32 e = 0u; e < 16u; e += 4u) {
                u32 lo = *reinterpret_cast<const u16*>(qp + e), hi = *reinterpret_cast<const u16*>(qp + e + 2u);
                float w0 = static_cast<float>(static_cast<signed char>(lo & 0xFFu));
                float w1 = static_cast<float>(static_cast<signed char>(lo >> 8u));
                float w2 = static_cast<float>(static_cast<signed char>(hi & 0xFFu));
                float w3 = static_cast<float>(static_cast<signed char>(hi >> 8u));
#pragma unroll
                for (u32 r = 0u; r < M_TILE; r++) {
                    if (full || r < nr) {
                        float4 xv = mma::load_x4(xb + u64(r) * x_rs + base + e);
                        part[r] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, part[r]))));
                    }
                }
            }
#pragma unroll
            for (u32 r = 0u; r < M_TILE; r++) acc[r] = fmaf(sc, part[r], acc[r]);
        }
    }
#endif
    if (!done) for (u32 i = lane << 3; i < k; i += 256u) {
#if defined(ST_I8G) && ST_I8G > 0
        constexpr u32 G = ST_I8G, BLK = G + 2u;
        u32 g = i / G, off = i - g * G;
        const u8* blk = wr + u64(g) * BLK, *p = blk + 2u + off;
        float sc = mma::f16_to_f32(__ldg(reinterpret_cast<const u16*>(blk)));
        u32 w0, w1;
        if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) {
            w0 = st_lanes_ld_u32(p); w1 = st_lanes_ld_u32(p + 4u);
        } else {
            u32 h0 = __ldg(reinterpret_cast<const u16*>(p)), mid = st_lanes_ld_u32(p + 2u);
            u32 h3 = __ldg(reinterpret_cast<const u16*>(p + 6u));
            w0 = h0 | (mid << 16u); w1 = (mid >> 16u) | (h3 << 16u);
        }
#pragma unroll
        for (u32 r = 0u; r < M_TILE; r++) {
            if (r >= nr) break;
            const mma::x_t* xp = xb + u64(r) * x_rs + i;
            acc[r] = fmaf(sc, st_lanes_dot4_u32(w0, mma::load_x4(xp))
                            + st_lanes_dot4_u32(w1, mma::load_x4(xp + 4u)), acc[r]);
        }
#else
        uint4 h = matmul::ld_nc4(wr + i);
        float a0 = __uint_as_float(h.x << 16), a1 = __uint_as_float(h.x & 0xFFFF0000u);
        float a2 = __uint_as_float(h.y << 16), a3 = __uint_as_float(h.y & 0xFFFF0000u);
        float a4 = __uint_as_float(h.z << 16), a5 = __uint_as_float(h.z & 0xFFFF0000u);
        float a6 = __uint_as_float(h.w << 16), a7 = __uint_as_float(h.w & 0xFFFF0000u);
#pragma unroll
        for (u32 r = 0u; r < M_TILE; r++) {
            if (r >= nr) break;
            const mma::x_t* xp = xb + u64(r) * x_rs + i;
            float4 x0 = mma::load_x4(xp), x1 = mma::load_x4(xp + 4u);
            acc[r] = fmaf(a0, x0.x, fmaf(a1, x0.y, fmaf(a2, x0.z, fmaf(a3, x0.w, acc[r]))));
            acc[r] = fmaf(a4, x1.x, fmaf(a5, x1.y, fmaf(a6, x1.z, fmaf(a7, x1.w, acc[r]))));
        }
#endif
    }
#pragma unroll
    for (u32 r = 0u; r < M_TILE; r++) {
        if (r >= nr) break;
        float s = matmul::warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(batch) * o_bs + u64(r0 + r) * o_rs + col, s);
    }
}

#define ST_LANES_DEF(NAME, MT)                                                                     \
    extern "C" __global__ __launch_bounds__(ST_LANES_THREADS, ST_LANES_BLK) void NAME(             \
        const mma::x_t* x, const st_lw_t* w, mma::y_t* out, u32 len, u32 rows, u32 n, u32 k,       \
        u32 block, u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {              \
        st_lanes_run<MT>(x, w, out, len, rows, n, k, block, first, col_step, x_bs, x_rs, o_bs,     \
                         o_rs);                                                                    \
    }

ST_LANES_DEF(tessera_stacked_lanes, 8u)
ST_LANES_DEF(tessera_stacked_lanes_r1, 1u)
ST_LANES_DEF(tessera_stacked_lanes_r2, 2u)
ST_LANES_DEF(tessera_stacked_lanes_r4, 4u)
#undef ST_LANES_DEF

#endif
