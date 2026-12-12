#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#ifndef ST_WIDE_BLK
#define ST_WIDE_BLK 6
#endif
#ifndef ST_I8G64_BN
#define ST_I8G64_BN 0
#endif
#ifndef ST_LANES64_BLK
#define ST_LANES64_BLK (ST_I8G64_BN == 128 ? 3 : 4)
#endif
#ifndef ST_WIDE64_BLK
#define ST_WIDE64_BLK (ST_I8G64_BN == 128 ? 3 : 4)
#endif
#ifndef ST_WDEC_BLK
#define ST_WDEC_BLK 2
#endif

TESSERA_FN u32 st_ld_cs_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 v; asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
#else
    return __ldg(reinterpret_cast<const u32*>(p));
#endif
}

TESSERA_FN void st_store_y4_cs(float* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    mma::store_y4(p, v);
#endif
}

TESSERA_FN void st_store_y4_cs(u16* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y), hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi) : "memory");
#else
    mma::store_y4(p, v);
#endif
}

TESSERA_FN void st_store_y8_cs(u16* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

template <bool EVICT = false>
TESSERA_FN uint4 st_ld_nc4(const void* p) {
    if constexpr (EVICT) {
        u32 d[4]; mma::ld_nc_v4<true>(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
    }
    return __ldg(reinterpret_cast<const uint4*>(p));
}

#if defined(ST_I8G) && ST_I8G > 0
using st_w_t = u8;
static __device__ __forceinline__ u32 st_i8_pair(u32 p, u32 s2, float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)s;
    u32 v = __byte_perm(p ^ 0x8080u, 0x64646464u, 0x4140u), out;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(s2));
    return mma::f32x2_to_bf16x2(mma::f16_to_f32(u16(out)), mma::f16_to_f32(u16(out >> 16u)));
#else
    (void)s2;
    return prim::to_fp16x2(static_cast<float>(static_cast<signed char>(p & 0xFFu)) * s,
                           static_cast<float>(static_cast<signed char>(p >> 8u)) * s);
#endif
}
TESSERA_FN u32 st_ld_u32_e(const void* p, bool evict) {
    return evict ? st_ld_cs_u32(p) : __ldg(reinterpret_cast<const u32*>(p));
}
template <bool EVICT = false>
TESSERA_FN uint4 st_ld_row8(const u8* wb, u32 row, u32 col, u32 step) {
    constexpr u32 G = ST_I8G, BLK = G + 2u;
    u32 g = col / G, off = col - g * G;
    const u8* blk = wb + u64(row) * step + u64(g) * BLK;
    u32 sh = __ldg(reinterpret_cast<const u16*>(blk)), s2 = sh | (sh << 16u);
    float s = mma::f16_to_f32(u16(sh));
    const u8* p = blk + 2u + off;
    u32 w0, w1;
    if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) {
        w0 = st_ld_u32_e(p, EVICT); w1 = st_ld_u32_e(p + 4u, EVICT);
    } else {
        u32 h0 = __ldg(reinterpret_cast<const u16*>(p)), mid = st_ld_u32_e(p + 2u, EVICT);
        u32 h3 = __ldg(reinterpret_cast<const u16*>(p + 6u));
        w0 = h0 | (mid << 16u); w1 = (mid >> 16u) | (h3 << 16u);
    }
    return make_uint4(st_i8_pair(w0 & 0xFFFFu, s2, s), st_i8_pair(w0 >> 16u, s2, s),
                      st_i8_pair(w1 & 0xFFFFu, s2, s), st_i8_pair(w1 >> 16u, s2, s));
}
#else
using st_w_t = u16;
template <bool EVICT = false>
static __device__ __forceinline__ uint4 st_ld_row8(const u16* wb, u32 row, u32 col, u32 step) {
    return dl_bf16_u4(st_ld_nc4<EVICT>(wb + u64(row) * step + col));
}
#endif

#if !defined(X_BF16)
TESSERA_FN void st_stacked_x_bf16(const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 k0, u32 r,
    u32 xc, u32 xw, u32 (*sxh)[18], u32 (*sxl)[18]) {
    dl_stage_bf16_x4(xb + u64(r0 + r) * x_rs + k0 + xc, r0 + r < rows, &sxh[r][xw], &sxl[r][xw]);
}
#endif
template <u32 SW_STRIDE, u32 XOR_MASK>
TESSERA_FN void st_stacked_w_t(u16 (*sw)[SW_STRIDE], u32 wc, u32 wk, uint4 cur) {
    bool hi = (wk & 1u) != 0u;
    u32 p0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? cur.x : cur.z, XOR_MASK);
    u32 p1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? cur.y : cur.w, XOR_MASK);
    u32 a0 = hi ? p0 : cur.x, a1 = hi ? p1 : cur.y, b0 = hi ? cur.z : p0, b1 = hi ? cur.w : p1;
    u32 row = wc + (hi ? 4u : 0u), col = wk & ~1u;
    *reinterpret_cast<u32*>(&sw[row + 0u][col]) = __byte_perm(a0, b0, 0x5410u);
    *reinterpret_cast<u32*>(&sw[row + 1u][col]) = __byte_perm(a0, b0, 0x7632u);
    *reinterpret_cast<u32*>(&sw[row + 2u][col]) = __byte_perm(a1, b1, 0x5410u);
    *reinterpret_cast<u32*>(&sw[row + 3u][col]) = __byte_perm(a1, b1, 0x7632u);
}
template <u32 BM, u32 BN, u32 SW_STRIDE>
struct alignas(16) st_tile_smem {
#if defined(X_BF16)
    u32 sxh[2][BM][18]; u16 sw[2][BN][SW_STRIDE];
#else
    u32 sxh[BM][18], sxl[BM][18]; u16 sw[BN][SW_STRIDE];
#endif
};
template <u32 NI, u32 SW_STRIDE>
TESSERA_FN void st_mma_step(const u32 (*sxh)[18], const u32 (*sxl)[18], const u16 (*sw)[SW_STRIDE],
    float (&acc)[NI][4], u32 m_base, u32 n_base, u32 g, u32 t) {
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 row = m_base + g, off = (ks << 3u) + t, wk0 = (ks << 4u) + (t << 1u);
        u32 ah[4] = {sxh[row][off], sxh[row + 8u][off], sxh[row][off + 4u], sxh[row + 8u][off + 4u]};
#if !defined(X_BF16)
        u32 al[4] = {sxl[row][off], sxl[row + 8u][off], sxl[row][off + 4u], sxl[row + 8u][off + 4u]};
#else
        (void)sxl;
#endif
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 col = n_base + (ni << 3u) + g;
            u32 b[2] = {*reinterpret_cast<const u32*>(&sw[col][wk0]),
                        *reinterpret_cast<const u32*>(&sw[col][wk0 + 8u])};
            dl_mma_bf16(acc[ni], ah, b);
#if !defined(X_BF16)
            dl_mma_bf16(acc[ni], al, b);
#endif
        }
    }
}
TESSERA_FN void st_rope_tail(const mma::o_t* rot, const u32* pos, mma::y_t* ob, u32 batch, u32 batches,
    u32 r0, u32 tile_rows, u32 rows, u32 o_rs, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta, u32 tid, u32 nthreads) {
    u32 pairs = rope_w >> 1u, total = min(rows - r0, tile_rows) * pairs;
    float log_theta = __logf(theta), inv_rw = -2.0f / float(rope_w);
    for (u32 i = tid; i < total; i += nthreads) {
        u32 r = i / pairs, pair = i - r * pairs, row = r0 + r;
        float ang = (pair < turned) ? float(pos[row]) * __expf(float(pair) * inv_rw * log_theta) : 0.0f;
        float sn = __sinf(ang), c = __cosf(ang);
        u32 a = adjacent ? (2u * pair) : pair, b = adjacent ? (a + 1u) : (pairs + pair);
        const mma::o_t* src = rot + (u64(row) * batches + batch) * rot_stride + rot_off;
        mma::y_t* dst = ob + u64(row) * o_rs + rope_out_off;
        float x0 = mma::load_o(src, a), x1 = mma::load_o(src, b);
        mma::store_y(dst, a, x0 * c - x1 * sn); mma::store_y(dst, b, x0 * sn + x1 * c);
    }
}
constexpr u32 ST_WIDE_THREADS = 128u, ST_64_THREADS = 256u;
template <u32 BM, u32 BN, u32 X_STEP, u32 NI, bool TRANSPOSED, bool EVICT, u32 SW_STRIDE>
TESSERA_FN void st_kloop(st_tile_smem<BM, BN, SW_STRIDE>& sm, float (&acc)[NI][4], const mma::x_t* xb,
    const st_w_t* wb, u32 r0, u32 rows, u32 n0, u32 k, u32 step, u32 x_rs, u32 m_base, u32 n_base) {
    constexpr u32 BN_SH = (BN == 32u) ? 2u : 3u, XOR_MASK = 1u << BN_SH;
    u32 tid = threadIdx.x, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 xr0 = tid >> 3u, xc = (tid & 7u) << 2u, xw = (tid & 7u) << 1u;
    u32 wr_r = tid >> 2u, wr_c = (tid & 3u) << 3u, wk = tid >> BN_SH, wc = (tid & (XOR_MASK - 1u)) << 3u;
    auto fetch_w = [&](u32 ko) {
        return TRANSPOSED ? st_ld_row8<EVICT>(wb, ko + wk, n0 + wc, step)
                          : st_ld_row8<EVICT>(wb, n0 + wr_r, ko + wr_c, step);
    };
    auto put_w = [&](u16 (*sw)[SW_STRIDE], uint4 v) {
        if constexpr (TRANSPOSED) st_stacked_w_t<SW_STRIDE, XOR_MASK>(sw, wc, wk, v);
        else *reinterpret_cast<uint4*>(&sw[wr_r][wr_c]) = v;
    };
    uint4 cur = fetch_w(0u);
#if defined(X_BF16)
    constexpr u32 NX = BM / X_STEP;
    uint2 xr[NX];
    auto fetch_x = [&](u32 ko) {
#pragma unroll
        for (u32 i = 0u; i < NX; i++) {
            u32 r = xr0 + i * X_STEP;
            xr[i] = (r0 + r < rows) ? *reinterpret_cast<const uint2*>(xb + u64(r0 + r) * x_rs + ko + xc) : make_uint2(0u, 0u);
        }
    };
    auto put_x = [&](u32 st) {
#pragma unroll
        for (u32 i = 0u; i < NX; i++) {
            u32 r = xr0 + i * X_STEP;
            sm.sxh[st][r][xw] = xr[i].x; sm.sxh[st][r][xw + 1u] = xr[i].y;
        }
    };
    fetch_x(0u); put_x(0u); put_w(sm.sw[0], cur); prim::block_sync();
    for (u32 k0 = 0u, st = 0u; k0 < k; k0 += 32u, st ^= 1u) {
        bool has_next = (k0 + 32u < k);
        if (has_next) { cur = fetch_w(k0 + 32u); fetch_x(k0 + 32u); }
        st_mma_step<NI, SW_STRIDE>(sm.sxh[st], nullptr, sm.sw[st], acc, m_base, n_base, g, t);
        if (has_next) { put_x(st ^ 1u); put_w(sm.sw[st ^ 1u], cur); prim::block_sync(); }
    }
#else
    for (u32 k0 = 0u; k0 < k; k0 += 32u) {
#pragma unroll
        for (u32 dr = 0u; dr < BM; dr += X_STEP)
            st_stacked_x_bf16(xb, r0, rows, x_rs, k0, xr0 + dr, xc, xw, sm.sxh, sm.sxl);
        put_w(sm.sw, cur); prim::block_sync();
        if (k0 + 32u < k) cur = fetch_w(k0 + 32u);
        st_mma_step<NI, SW_STRIDE>(sm.sxh, sm.sxl, sm.sw, acc, m_base, n_base, g, t);
        prim::block_sync();
    }
#endif
}
// Tensor-Core BF16 stacked matmul, 16x32 per CTA (non-transposed or transposed).
template <bool TRANSPOSED>
TESSERA_FN void st_stacked_16(const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos,
    mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    constexpr u32 SW_STRIDE = TRANSPOSED ? 34u : 40u;
    __shared__ st_tile_smem<16u, 32u, SW_STRIDE> sm;
    u32 tile = blockIdx.x, rtiles = (rows + 15u) >> 4u, batch = blockIdx.y / rtiles;
    u32 r0 = (blockIdx.y % rtiles) * 16u, n0 = tile << 5u, tid = threadIdx.x, wt = tid >> 5u;
    u32 lane = tid & 31u, g = lane >> 2u, t = lane & 3u, col = n0 + (wt << 3u) + (t << 1u);
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[1][4] = {};
    st_kloop<16u, 32u, 16u, 1u, TRANSPOSED, true>(sm, acc, x + u64(batch) * x_bs, w + u64(batch) * block + first,
        r0, rows, n0, k, step, x_rs, 0u, wt << 3u);
    if (r0 + g < rows) mma::store_y2(ob + u64(r0 + g) * o_rs + mat_off + col, acc[0][0], acc[0][1]);
    if (r0 + g + 8u < rows) mma::store_y2(ob + u64(r0 + g + 8u) * o_rs + mat_off + col, acc[0][2], acc[0][3]);
    if constexpr (TRANSPOSED) if (tile == 0u && rope_w > 0u)
        st_rope_tail(rot, pos, ob, batch, batches, r0, 16u, rows, o_rs, rope_w, rot_stride,
                     rot_off, rope_out_off, turned, adjacent, theta, tid, 128u);
}

extern "C" __global__ __launch_bounds__(ST_WIDE_THREADS, ST_WIDE_BLK) void tessera_stacked_wide(
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos, mma::y_t* out,
    u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step, u32 x_bs, u32 x_rs,
    u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off, u32 rope_out_off,
    u32 turned, u32 adjacent, float theta) {
    st_stacked_16<true>(x, w, rot, pos, out, batches, rows, n, k, block, first, k_step, x_bs, x_rs,
        o_bs, o_rs, mat_off, rope_w, rot_stride, rot_off, rope_out_off, turned, adjacent, theta);
}
extern "C" __global__ __launch_bounds__(ST_WIDE_THREADS, ST_WIDE_BLK) void tessera_stacked_lanes_16(
    const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    st_stacked_16<false>(x, w, nullptr, nullptr, out, 1u, rows, n, k, block, first, col_step, x_bs,
        x_rs, o_bs, o_rs, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
}
template <u32 BN, u32 STRIDE>
TESSERA_FN void st_flush_f32(const float (*sm_out)[STRIDE], mma::y_t* ob, u32 r0, u32 half, u32 rows,
    u32 o_rs, u32 o_bs, u32 mat_off, u32 n0, bool cs_out) {
    constexpr u32 RS = (BN == 128u) ? 5u : 4u, STEP = 256u >> RS;
    u32 sr = threadIdx.x >> RS, sc4 = (threadIdx.x & ((1u << RS) - 1u)) << 2u;
#pragma unroll
    for (u32 dr = 0u; dr < 32u; dr += STEP) {
        u32 r = r0 + (half << 5u) + sr + dr;
        if (r >= rows) continue;
        float4 v = *reinterpret_cast<const float4*>(&sm_out[sr + dr][sc4]);
        mma::y_t* d = ob + u64(r) * o_rs + mat_off + n0 + sc4;
        if (((o_rs | o_bs | mat_off) & 3u) == 0u) {
            if (cs_out) st_store_y4_cs(d, v); else mma::store_y4(d, v);
        } else {
            mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
            mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
        }
    }
}
// Widened 64x64 BF16 Tensor-Core stacked matmul (non-transposed or transposed).
template <bool TRANSPOSED>
TESSERA_FN void st_stacked_64(const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 batches, u32 rows,
    u32 n, u32 k, u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off,
    const mma::o_t* rot, const u32* pos, u32 rope_w, u32 rot_stride, u32 rot_off, u32 rope_out_off,
    u32 turned, u32 adjacent, float theta) {
    constexpr u32 SW_STRIDE = TRANSPOSED ? 34u : 40u;
    union alignas(16) st64_smem { st_tile_smem<64u, 64u, SW_STRIDE> k; float out[32][68]; };
    __shared__ st64_smem sm;
    u32 tile = blockIdx.x, rtiles = (rows + 63u) >> 6u, tid = threadIdx.x, warp = tid >> 5u;
    bool row_outer = (x_rs > x_bs || o_rs > o_bs) && u64(rows) * x_rs * sizeof(mma::x_t) >= (12ull << 20u);
    u32 batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
    u32 r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 6u, n0 = tile << 6u;
    u32 lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u;
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const st_w_t* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[4][4] = {};
    st_kloop<64u, 64u, 32u, 4u, TRANSPOSED, false>(sm.k, acc, xb, wb, r0, rows, n0, k, step, x_rs, wm << 4u, wn << 5u);
    prim::block_sync();
    bool cs_out = u64(rows) * batches * n * sizeof(mma::y_t) >= (8ull << 20u);
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        if ((wm >> 1u) == half) {
            u32 lr = ((wm & 1u) << 4u) + g;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 lc = (wn << 5u) + (ni << 3u) + (t << 1u);
                *reinterpret_cast<float2*>(&sm.out[lr][lc]) = make_float2(acc[ni][0], acc[ni][1]);
                *reinterpret_cast<float2*>(&sm.out[lr + 8u][lc]) = make_float2(acc[ni][2], acc[ni][3]);
            }
        }
        prim::block_sync();
        st_flush_f32<64u>(sm.out, ob, r0, half, rows, o_rs, o_bs, mat_off, n0, cs_out);
        if (half == 0u) prim::block_sync();
    }
    if constexpr (TRANSPOSED) if (tile == 0u && rope_w > 0u)
        st_rope_tail(rot, pos, ob, batch, batches, r0, 64u, rows, o_rs, rope_w, rot_stride,
                     rot_off, rope_out_off, turned, adjacent, theta, tid, 256u);
}

#if defined(ST_I8G) && ST_I8G == 64 && defined(X_BF16) &&                                          \
    (ST_I8G64_BN == 64 || ST_I8G64_BN == 128) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define ST_USE_I8G64_FAST 1

template <u32 SEL>
TESSERA_FN u32 st_i8_sbf2(u32 w, u32 s2) {
    u32 m = __byte_perm(w, 0u, SEL), a = (m & 0x007F007Fu) | 0x43004300u, c = (m & 0x00800080u) | 0xC300C300u, out;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(0x3F803F80u), "r"(c));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(out), "r"(s2), "r"(0u));
    return out;
}

TESSERA_FN uint4 st_ld_x8(const u16* xb, u32 r, u32 rows, u32 x_rs, u32 k0, u32 xc, bool x_al16, u64 xpol) {
    if (r >= rows) return make_uint4(0u, 0u, 0u, 0u);
    const u16* p = xb + u64(r) * x_rs + k0 + (xc << 3u);
    if (x_al16) return matmul::ld_evict4(p, xpol);
    uint2 lo = *reinterpret_cast<const uint2*>(p), hi = *reinterpret_cast<const uint2*>(p + 4u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

TESSERA_FN void st_ld_i8g64_q(const u8* blk, u32 sub, u32 q[4], u32& sh) {
    if ((reinterpret_cast<u64>(blk) & 3ull) == 0ull) {
        const u32* p = reinterpret_cast<const u32*>(blk) + (sub << 2u);
        u32 r0 = __ldg(p), r1 = __ldg(p + 1u), r2 = __ldg(p + 2u), r3 = __ldg(p + 3u);
        sh = r0 & 0xFFFFu;
        u32 nxt = __shfl_down_sync(0xFFFFFFFFu, r0, 1u);
        if (sub == 3u) nxt = __ldg(reinterpret_cast<const u16*>(blk + 64u));
        q[0] = __byte_perm(r0, r1, 0x5432u); q[1] = __byte_perm(r1, r2, 0x5432u);
        q[2] = __byte_perm(r2, r3, 0x5432u); q[3] = __byte_perm(r3, nxt, 0x5432u);
    } else {
        const u32* p = reinterpret_cast<const u32*>(blk + 2u) + (sub << 2u);
        if (sub == 0u) sh = __ldg(reinterpret_cast<const u16*>(blk));
        q[0] = __ldg(p); q[1] = __ldg(p + 1u); q[2] = __ldg(p + 2u); q[3] = __ldg(p + 3u);
    }
}

TESSERA_FN void st_deq_i8g64(u32 (*sw)[32], u32 wr, u32 sub, const u32 q[4], u32 sh) {
    float sf = mma::f16_to_f32(u16(__shfl_sync(0xFFFFFFFFu, sh, threadIdx.x & ~3u)));
    u32 s2 = mma::f32x2_to_bf16x2(sf, sf), b[8];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        b[i << 1u] = st_i8_sbf2<0x4140u>(q[i], s2); b[(i << 1u) + 1u] = st_i8_sbf2<0x4342u>(q[i], s2);
    }
    *reinterpret_cast<uint4*>(&sw[wr][((sub << 1u) ^ (wr & 7u)) << 2u]) = make_uint4(b[0], b[1], b[2], b[3]);
    *reinterpret_cast<uint4*>(&sw[wr][(((sub << 1u) | 1u) ^ (wr & 7u)) << 2u]) = make_uint4(b[4], b[5], b[6], b[7]);
}

template <u32 NI, u32 STRIDE, typename T>
TESSERA_FN void st_stage_acc(T (*dst)[STRIDE], const float acc[2][NI][4], u32 row_base, u32 wn, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 lr = row_base + (mi << 4u) + g;
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 lc = wn + (ni << 3u) + (t << 1u);
            if constexpr (sizeof(T) == 2u) {
                *reinterpret_cast<u32*>(&dst[lr][lc]) = mma::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                *reinterpret_cast<u32*>(&dst[lr + 8u][lc]) = mma::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
            } else {
                *reinterpret_cast<float2*>(&dst[lr][lc]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                *reinterpret_cast<float2*>(&dst[lr + 8u][lc]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

// 64xBNx64 BF16 Tensor-Core stacked matmul for int8_g64 weights.
template <bool TRANSPOSED, u32 BN>
TESSERA_FN void st_stacked_64_i8g64(
    const u16* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, const mma::o_t* rot,
    const u32* pos, u32 rope_w, u32 rot_stride, u32 rot_off, u32 rope_out_off, u32 turned,
    u32 adjacent, float theta) {
    constexpr u32 NW = BN >> 6u, NI = BN >> 5u;
    union alignas(16) sm_t {
        struct { u32 sx[64][32]; u32 sw[NW][64][32]; } k;
#if defined(Y_BF16)
        u16 out16[64][BN + 8u];
#else
        float out[32][BN + 4u];
#endif
    };
    __shared__ sm_t sm;
    u32 tile = blockIdx.x, rtiles = (rows + 63u) >> 6u, batch = blockIdx.y / rtiles;
    u32 r0 = (blockIdx.y % rtiles) << 6u, n0 = tile * BN, tid = threadIdx.x, warp = tid >> 5u;
    u32 lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = (warp >> 2u) << 5u;
    u32 wn = (warp & 3u) * (NI << 3u), wsub = (NW == 2u) ? (wn >> 6u) : 0u, wn_loc = wn & 63u;
    const u16* xb = x + u64(batch) * x_bs;
    const u8* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs;
    bool x_al16 = (((x_rs | x_bs) & 7u) == 0u) && ((reinterpret_cast<u64>(xb) & 15ull) == 0ull);
    u64 xpol = fg_evict_pol();
    u32 xr = tid >> 3u, xc = tid & 7u, wr = tid >> 2u, sub = tid & 3u;
    u32 a_r0 = wm + (lane & 15u), a_r1 = a_r0 + 16u, b_r0 = wn_loc + ((lane >> 4u) << 3u) + (lane & 7u);
    float acc[2][NI][4] = {};
    uint4 xv0, xv1; u32 wq[NW][4], sh[NW];
    auto fetch = [&](u32 k0) {
        xv0 = st_ld_x8(xb, r0 + xr, rows, x_rs, k0, xc, x_al16, xpol);
        xv1 = st_ld_x8(xb, r0 + xr + 32u, rows, x_rs, k0, xc, x_al16, xpol);
#pragma unroll
        for (u32 wi = 0u; wi < NW; wi++) {
            const u8* blk = TRANSPOSED ? (wb + u64(k0 + wr) * step + u64(tile * NW + wi) * 66u)
                                       : (wb + u64(n0 + (wi << 6u) + wr) * step + u64(k0 >> 6u) * 66u);
            st_ld_i8g64_q(blk, sub, wq[wi], sh[wi]);
        }
    };
    auto store_sm = [&]() {
        u32 sc = (xc ^ (xr & 7u)) << 2u;
        *reinterpret_cast<uint4*>(&sm.k.sx[xr][sc]) = xv0;
        *reinterpret_cast<uint4*>(&sm.k.sx[xr + 32u][sc]) = xv1;
#pragma unroll
        for (u32 wi = 0u; wi < NW; wi++) st_deq_i8g64(sm.k.sw[wi], wr, sub, wq[wi], sh[wi]);
    };
    fetch(0u); store_sm(); prim::block_sync();
    for (u32 k0 = 0u; k0 < k; k0 += 64u) {
        bool more = (k0 + 64u < k);
        if (more) fetch(k0 + 64u);
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            u32 a0[4], a1[4], a_ch = (ks << 1u) + (lane >> 4u);
            mma::ldmatrix_x4(a0, &sm.k.sx[a_r0][(a_ch ^ (a_r0 & 7u)) << 2u]);
            mma::ldmatrix_x4(a1, &sm.k.sx[a_r1][(a_ch ^ (a_r1 & 7u)) << 2u]);
#pragma unroll
            for (u32 bi = 0u; bi < (NI >> 1u); bi++) {
                u32 b[4];
                if constexpr (TRANSPOSED) {
                    u32 br = (ks << 4u) + (lane & 15u), bc = ((wn_loc + (bi << 4u)) >> 3u) + (lane >> 4u);
                    mma::ldmatrix_x4_trans(b, &sm.k.sw[wsub][br][(bc ^ (br & 7u)) << 2u]);
                } else {
                    u32 br = b_r0 + (bi << 4u), bc = (ks << 1u) + ((lane >> 3u) & 1u);
                    mma::ldmatrix_x4(b, &sm.k.sw[wsub][br][(bc ^ (br & 7u)) << 2u]);
                }
                dl_mma_bf16(acc[0][bi << 1u], a0, b); dl_mma_bf16(acc[0][(bi << 1u) + 1u], a0, b + 2u);
                dl_mma_bf16(acc[1][bi << 1u], a1, b); dl_mma_bf16(acc[1][(bi << 1u) + 1u], a1, b + 2u);
            }
        }
        if (more) { prim::block_sync(); store_sm(); prim::block_sync(); }
    }
    bool cs_out = u64(rows) * batches * n * sizeof(mma::y_t) >= (8ull << 20u);
    u32 al = o_rs | o_bs | mat_off;
#if defined(Y_BF16)
    prim::block_sync();
    st_stage_acc<NI>(sm.out16, acc, wm, wn, g, t);
    prim::block_sync();
    constexpr u32 RS = (BN == 128u) ? 4u : 3u, STEP = 256u >> RS;
    u32 sr = tid >> RS, sc8 = (tid & ((1u << RS) - 1u)) << 3u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += STEP) {
        u32 r = r0 + sr + dr;
        if (r >= rows) continue;
        uint4 v = *reinterpret_cast<const uint4*>(&sm.out16[sr + dr][sc8]);
        u16* d = ob + u64(r) * o_rs + mat_off + n0 + sc8;
        if ((al & 7u) == 0u) { if (cs_out) st_store_y8_cs(d, v); else *reinterpret_cast<uint4*>(d) = v; }
        else if ((al & 3u) == 0u) {
            *reinterpret_cast<uint2*>(d) = make_uint2(v.x, v.y); *reinterpret_cast<uint2*>(d + 4u) = make_uint2(v.z, v.w);
        } else { const u16* vp = reinterpret_cast<const u16*>(&v); for (u32 i = 0u; i < 8u; i++) d[i] = vp[i]; }
    }
#else
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        prim::block_sync();
        if ((warp >> 2u) == half) st_stage_acc<NI>(sm.out, acc, 0u, wn, g, t);
        prim::block_sync();
        st_flush_f32<BN>(sm.out, ob, r0, half, rows, o_rs, o_bs, mat_off, n0, cs_out);
    }
#endif
    if constexpr (TRANSPOSED) if (tile == 0u && rope_w > 0u)
        st_rope_tail(rot, pos, ob, batch, batches, r0, 64u, rows, o_rs, rope_w, rot_stride,
                     rot_off, rope_out_off, turned, adjacent, theta, tid, 256u);
}
#endif

extern "C" __global__ __launch_bounds__(ST_64_THREADS, ST_LANES64_BLK) void tessera_stacked_lanes_64(
    const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
#if defined(ST_USE_I8G64_FAST)
    st_stacked_64_i8g64<false, ST_I8G64_BN>(x, w, out, batches, rows, n, k, block, first, col_step,
        x_bs, x_rs, o_bs, o_rs, 0u, nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
#else
    st_stacked_64<false>(x, w, out, batches, rows, n, k, block, first, col_step, x_bs, x_rs, o_bs, o_rs,
        0u, nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
#endif
}

extern "C" __global__ __launch_bounds__(ST_64_THREADS, ST_WIDE64_BLK) void tessera_stacked_wide_64(
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos,
    mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
#if defined(ST_USE_I8G64_FAST)
    st_stacked_64_i8g64<true, ST_I8G64_BN>(x, w, out, batches, rows, n, k, block, first, k_step,
        x_bs, x_rs, o_bs, o_rs, mat_off, rot, pos, rope_w, rot_stride, rot_off, rope_out_off, turned, adjacent, theta);
#else
    st_stacked_64<true>(x, w, out, batches, rows, n, k, block, first, k_step, x_bs, x_rs, o_bs, o_rs,
        mat_off, rot, pos, rope_w, rot_stride, rot_off, rope_out_off, turned, adjacent, theta);
#endif
}

#if defined(ST_I8G) && ST_I8G == 64
template <u32 M_TILE>
TESSERA_FN void st_wide_i8g64_512(
    const mma::x_t* x, const u8* w, const mma::o_t* rot, const u32* pos, mma::y_t* out,
    u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    (void)n;
    constexpr bool SPLIT = (M_TILE == 8u);
    constexpr u32 K_GROUPS = SPLIT ? 4u : 8u, CPL = SPLIT ? 8u : 16u;
    union alignas(16) sm_t {
        u8 wbuf[K_GROUPS][544];
        float red[K_GROUPS][512];
    };
    __shared__ sm_t sm;
    u32 tile = blockIdx.x, rtiles = (rows + M_TILE - 1u) / M_TILE;
    u32 batch = blockIdx.y / rtiles, r0 = (blockIdx.y - batch * rtiles) * M_TILE;
    u32 nr = min(rows - r0, M_TILE), n0 = tile << 9u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 kg = SPLIT ? (warp >> 1u) : warp, half = SPLIT ? (warp & 1u) : 0u;
    u32 blk = SPLIT ? ((half << 2u) | (lane >> 3u)) : (lane >> 2u);
    u32 q = SPLIT ? (lane & 7u) : (lane & 3u);
    u32 col0 = (blk << 6u) + (q * CPL);
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    const u8* wb = w + u64(batch) * block + first + u64(tile) * 528u;
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[M_TILE][CPL];
#pragma unroll
    for (u32 r = 0u; r < M_TILE; r++)
#pragma unroll
        for (u32 j = 0u; j < CPL; j++) acc[r][j] = 0.f;
    bool full = (nr == M_TILE);
    u8* buf = sm.wbuf[kg];
    auto ld_row = [&](u32 kk, uint4& v0, uint4& v1) {
        const u8* wr = wb + u64(kk) * step;
        if constexpr (SPLIT) {
            if (half == 0u) v0 = st_ld_nc4<true>(wr + u64(lane) * 16u);
            else if (lane == 0u) v0 = st_ld_nc4<true>(wr + 512u);
        } else {
            v0 = st_ld_nc4<true>(wr + u64(lane) * 16u);
            if (lane == 0u) v1 = st_ld_nc4<true>(wr + 512u);
        }
    };
    if (kg < k) {
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0;
        ld_row(kg, v0, v1);
        for (u32 kk = kg; kk < k; kk += K_GROUPS) {
            if constexpr (SPLIT) {
                if (half == 0u) reinterpret_cast<uint4*>(buf)[lane] = v0;
                else if (lane == 0u) reinterpret_cast<uint4*>(buf)[32u] = v0;
                prim::block_sync();
            } else {
                __syncwarp();
                reinterpret_cast<uint4*>(buf)[lane] = v0;
                if (lane == 0u) reinterpret_cast<uint4*>(buf)[32u] = v1;
                __syncwarp();
            }
            if (kk + K_GROUPS < k) ld_row(kk + K_GROUPS, v0, v1);
            const u8* bp = buf + blk * 66u;
            const u8* qp = bp + 2u + (q * CPL);
            float sc = mma::f16_to_f32(*reinterpret_cast<const u16*>(bp));
            float xv[M_TILE];
#pragma unroll
            for (u32 r = 0u; r < M_TILE; r++)
                xv[r] = (full || r < nr) ? (mma::load_e(xb, u64(r) * x_rs + kk) * sc) : 0.f;
#pragma unroll
            for (u32 e = 0u; e < CPL; e += 4u) {
                u32 lo = *reinterpret_cast<const u16*>(qp + e);
                u32 hi = *reinterpret_cast<const u16*>(qp + e + 2u);
                float w0 = static_cast<float>(static_cast<signed char>(lo & 0xFFu));
                float w1 = static_cast<float>(static_cast<signed char>(lo >> 8u));
                float w2 = static_cast<float>(static_cast<signed char>(hi & 0xFFu));
                float w3 = static_cast<float>(static_cast<signed char>(hi >> 8u));
#pragma unroll
                for (u32 r = 0u; r < M_TILE; r++) {
                    if (full || r < nr) {
                        acc[r][e + 0u] = fmaf(xv[r], w0, acc[r][e + 0u]);
                        acc[r][e + 1u] = fmaf(xv[r], w1, acc[r][e + 1u]);
                        acc[r][e + 2u] = fmaf(xv[r], w2, acc[r][e + 2u]);
                        acc[r][e + 3u] = fmaf(xv[r], w3, acc[r][e + 3u]);
                    }
                }
            }
            if constexpr (SPLIT) prim::block_sync();
        }
    }
    for (u32 r = 0u; r < nr; r++) {
        prim::block_sync();
#pragma unroll
        for (u32 e = 0u; e < CPL; e += 4u)
            *reinterpret_cast<float4*>(&sm.red[kg][col0 + e]) =
                make_float4(acc[r][e], acc[r][e + 1u], acc[r][e + 2u], acc[r][e + 3u]);
        prim::block_sync();
        if (tid < 128u) {
            u32 c = tid << 2u;
            float4 s = *reinterpret_cast<const float4*>(&sm.red[0][c]);
#pragma unroll
            for (u32 wi = 1u; wi < K_GROUPS; wi++) {
                float4 qv = *reinterpret_cast<const float4*>(&sm.red[wi][c]);
                s.x += qv.x; s.y += qv.y; s.z += qv.z; s.w += qv.w;
            }
            mma::y_t* d = ob + u64(r0 + r) * o_rs + mat_off + n0 + c;
            if (((o_rs | o_bs | mat_off) & 3u) == 0u) mma::store_y4(d, s);
            else {
                mma::store_y(d, 0u, s.x); mma::store_y(d, 1u, s.y);
                mma::store_y(d, 2u, s.z); mma::store_y(d, 3u, s.w);
            }
        }
    }
    if (tile == 0u && rope_w > 0u)
        st_rope_tail(rot, pos, ob, batch, batches, r0, M_TILE, rows, o_rs, rope_w, rot_stride,
                     rot_off, rope_out_off, turned, adjacent, theta, tid, 256u);
}
#define ST_WDEC_DEF(NAME, MT) \
extern "C" __global__ __launch_bounds__(ST_64_THREADS, ST_WDEC_BLK) void NAME( \
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos, mma::y_t* out, \
    u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step, u32 x_bs, u32 x_rs, \
    u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off, u32 rope_out_off, \
    u32 turned, u32 adjacent, float theta) { \
    st_wide_i8g64_512<MT>(x, w, rot, pos, out, batches, rows, n, k, block, first, k_step, x_bs, \
        x_rs, o_bs, o_rs, mat_off, rope_w, rot_stride, rot_off, rope_out_off, turned, adjacent, theta); \
}
ST_WDEC_DEF(tessera_stacked_wide_i8_r1, 1u)
ST_WDEC_DEF(tessera_stacked_wide_i8_r2, 2u)
ST_WDEC_DEF(tessera_stacked_wide_i8_r4, 4u)
ST_WDEC_DEF(tessera_stacked_wide_i8_r8, 8u)
#undef ST_WDEC_DEF
#endif

#endif
