#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#ifndef MM_BF16_BLK
#define MM_BF16_BLK 6
#endif
#ifndef MM_F32_NARROW_BLK
#define MM_F32_NARROW_BLK 4
#endif
#ifndef MM_BF16_NARROW_BLK
#define MM_BF16_NARROW_BLK 4
#endif
#ifndef MM_BF16_KS2_BLK
#define MM_BF16_KS2_BLK 4
#endif
#ifndef MM_BF16_SK_BLK
#define MM_BF16_SK_BLK 4
#endif
#ifndef MM_MX_R8_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define MM_MX_R8_BLK 4
#elif defined(MM_MX_DBUF)
#define MM_MX_R8_BLK 5
#else
#define MM_MX_R8_BLK 6
#endif
#endif
#ifndef MM_MX_R8_SK_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define MM_MX_R8_SK_BLK 4
#else
#define MM_MX_R8_SK_BLK 5
#endif
#endif
#ifndef MM_MX_R16_BLK
#define MM_MX_R16_BLK 4
#endif
#ifndef MM_MX_R16_SK_BLK
#define MM_MX_R16_SK_BLK 4
#endif
#ifndef MM_MX_R32_BLK
#define MM_MX_R32_BLK 4
#endif
#ifndef MM_MX_R32_SK_BLK
#define MM_MX_R32_SK_BLK 4
#endif
#ifndef MM_MX_R64_BLK
#define MM_MX_R64_BLK 2
#endif
#ifndef MM_MX_R64_SK_BLK
#define MM_MX_R64_SK_BLK 2
#endif
#ifndef MM_MX_R64_DBUF_BLK
#define MM_MX_R64_DBUF_BLK 1
#endif
#ifndef MM_MX_R64_DBUF_SK_BLK
#define MM_MX_R64_DBUF_SK_BLK 1
#endif
#ifndef MM_RED_BLK
#define MM_RED_BLK 4
#endif

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ u16 fg_u16_odd(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2, out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"((byte_off & 3u) << 3));
    return static_cast<u16>(out);
}

static __device__ __forceinline__ u16 fg_u16_s(const u32* s, u32 byte_off) {
    if ((byte_off & 1u) == 0u) {
        return *reinterpret_cast<const u16*>(reinterpret_cast<const u8*>(s) + byte_off);
    }
    return fg_u16_odd(s, byte_off);
}

static __device__ __forceinline__ u32 fg_w8_f16(u16 q) {
    return mma::w8x2_to_f16x2(q);
}

static __device__ __forceinline__ u32 fg_w8_bf16(u16 q) {
    u32 h = mma::w8x2_to_f16x2(q);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 x = (h & 0x80008000u) | ((h >> 3u) & 0x0FFF0FFFu), out;
    u32 nan = ((h & 0x7FFF7FFFu) + 0x04000400u) & 0x80008000u;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(x), "r"(0x77807780u));
    return out | (nan - (nan >> 10u));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return mma::f32x2_to_bf16x2(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
#else
    return h;
#endif
}

constexpr u32 MM_BF16_THREADS = 128u;
constexpr u32 MM_RED_THREADS = 256u;
constexpr u32 MM_F32_NARROW_THREADS = 256u;

// Streaming BF16 Tensor-Core small-batch matmul.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_BLK) void tessera_mm_bf16(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<1u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<1u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Split-K BF16 Tensor-Core small-batch matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_KS2_BLK) void tessera_mm_bf16_ks2(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<2u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Cross-CTA split-K BF16 Tensor-Core matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_SK_BLK) void tessera_mm_bf16_sk(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u && ((k >> 8) % ks) == 0u) {
        fg_bf16_coal16<true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks,
                             sm.coal);
    } else {
        fg_bf16_mm<2u, true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks, sm.base);
    }
}

union alignas(16) fg_mx_smem {
    u32 sw[2][16][72];
#ifdef MM_MX_DBUF
    u32 sw5[2][16][140];
#else
    u32 sw5[1][16][140];
#endif
    float red[4][32][17];
};

template <u32 NT>
static __device__ __forceinline__ void fg_mx_mma_blk(
    const u32* sw0, const u32* sw1, u32 b_off, const mma::x_t* x, u32 m, u32 k, u32 r0,
    u32 k_col, u32 g, u32 t, u32 lane, float acc[NT][4]) {
    const u8* sb0 = reinterpret_cast<const u8*>(sw0);
    const u8* sb1 = reinterpret_cast<const u8*>(sw1);
#if defined(TESSERA_MX_NATIVE) && !defined(MM_MX_W8A16)
    u32 e0 = sb0[b_off], e1 = sb1[b_off];
    u32 sa = (lane & 1u) ? e1 : e0;
    u32 q_off = b_off + 1u + (t << 2);
    u32 a[4] = {matmul::unaligned_u32(sw0, q_off), matmul::unaligned_u32(sw1, q_off),
                matmul::unaligned_u32(sw0, q_off + 16u), matmul::unaligned_u32(sw1, q_off + 16u)};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3) + g;
        float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f}, amax;
#if defined(X_BF16)
        uint2 h0 = {0u, 0u}, h1 = {0u, 0u};
        if (tok < m) {
            const uint2* xp = reinterpret_cast<const uint2*>(x + u64(tok) * k + k_col);
            h0 = xp[0]; h1 = xp[4];
        }
        u32 mx0, mx1, mx;
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx0) : "r"(h0.x & 0x7FFF7FFFu), "r"(h0.y & 0x7FFF7FFFu));
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx1) : "r"(h1.x & 0x7FFF7FFFu), "r"(h1.y & 0x7FFF7FFFu));
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx) : "r"(mx0), "r"(mx1));
        amax = fmaxf(__uint_as_float(mx << 16u), __uint_as_float(mx & 0xFFFF0000u));
        v0[0] = __uint_as_float(h0.x << 16u); v0[1] = __uint_as_float(h0.x & 0xFFFF0000u);
        v0[2] = __uint_as_float(h0.y << 16u); v0[3] = __uint_as_float(h0.y & 0xFFFF0000u);
        v1[0] = __uint_as_float(h1.x << 16u); v1[1] = __uint_as_float(h1.x & 0xFFFF0000u);
        v1[2] = __uint_as_float(h1.y << 16u); v1[3] = __uint_as_float(h1.y & 0xFFFF0000u);
#else
        if (tok < m) {
            const mma::x_t* xp = x + u64(tok) * k + k_col;
            mma::load_x4(xp, v0); mma::load_x4(xp + 16u, v1);
        }
        amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3]))),
            fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
#endif
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u, 4));
        float inv; u32 sb = mma::mx_scale(amax, inv);
        u32 b[2] = {u32(mma::f2_e4m3x2(v0[0] * inv, v0[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v0[2] * inv, v0[3] * inv)) << 16u),
                    u32(mma::f2_e4m3x2(v1[0] * inv, v1[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v1[2] * inv, v1[3] * inv)) << 16u)};
        mma::mma_mx8(acc[ti], a, b, sa, sb);
    }
#else
    (void)lane;
    u32 e0 = sb0[b_off], e1 = sb1[b_off];
    float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 == 0xFFu ? 0x7FC00000u : (e0 << 23)));
    float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 == 0xFFu ? 0x7FC00000u : (e1 << 23)));
    u32 k_base = k_col - (t << 2) + (t << 1);
    u32 bh0_0[2] = {0u, 0u}, bh1_0[2] = {0u, 0u}, bl0_0[2] = {0u, 0u}, bl1_0[2] = {0u, 0u};
    if (r0 + g < m) {
        const mma::x_t* xp = x + u64(r0 + g) * k + k_base;
        fg_bf16_load_row(xp, bh0_0[0], bh0_0[1], bl0_0[0], bl0_0[1]);
        fg_bf16_load_row(xp + 16u, bh1_0[0], bh1_0[1], bl1_0[0], bl1_0[1]);
    }
    u32 q0 = b_off + 1u + (t << 1), q1 = q0 + 16u;
    u32 a0[4] = {fg_w8_bf16(fg_u16_s(sw0, q0)), fg_w8_bf16(fg_u16_s(sw1, q0)),
                 fg_w8_bf16(fg_u16_s(sw0, q0 + 8u)), fg_w8_bf16(fg_u16_s(sw1, q0 + 8u))};
    u32 a1[4] = {fg_w8_bf16(fg_u16_s(sw0, q1)), fg_w8_bf16(fg_u16_s(sw1, q1)),
                 fg_w8_bf16(fg_u16_s(sw0, q1 + 8u)), fg_w8_bf16(fg_u16_s(sw1, q1 + 8u))};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 bh0[2] = {0u, 0u}, bh1[2] = {0u, 0u}, bl0[2] = {0u, 0u}, bl1[2] = {0u, 0u};
        if (ti == 0u) {
            bh0[0] = bh0_0[0]; bh0[1] = bh0_0[1]; bh1[0] = bh1_0[0]; bh1[1] = bh1_0[1];
            bl0[0] = bl0_0[0]; bl0[1] = bl0_0[1]; bl1[0] = bl1_0[0]; bl1[1] = bl1_0[1];
        } else {
            u32 tok = r0 + (ti << 3u) + g;
            if (tok < m) {
                const mma::x_t* xp = x + u64(tok) * k + k_base;
                fg_bf16_load_row(xp, bh0[0], bh0[1], bl0[0], bl0[1]);
                fg_bf16_load_row(xp + 16u, bh1[0], bh1[1], bl1[0], bl1[1]);
            }
        }
        dl_mma_bf16(tmp, a0, bh0);
        dl_mma_bf16(tmp, a1, bh1);
#if !defined(X_BF16)
        dl_mma_bf16(tmp, a0, bl0);
        dl_mma_bf16(tmp, a1, bl1);
#endif
        acc[ti][0] = fmaf(sc0, tmp[0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0, tmp[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc1, tmp[2], acc[ti][2]);
        acc[ti][3] = fmaf(sc1, tmp[3], acc[ti][3]);
    }
#endif
}

template <u32 NT, bool SPLIT>
static __device__ __forceinline__ void fg_mxfp8_mm(const mma::x_t* x, const u8* w,
                                                   const mma::o_t* other, mma::y_t* out,
                                                   float* part, u32* cnt, u32 m, u32 n, u32 k,
                                                   u32 mode, u32 ks, fg_mx_smem& sm,
                                                   u32& is_last, u32 bx = blockIdx.x) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 r0 = blockIdx.y * (NT << 3), nb = n >> 4, r_base = warp << 2;
    fg_mx_tile tl = fg_mx_tile_init<4u, SPLIT>(bx, nb, k, ks);
    u32 ob = tl.ob, p = tl.p, n0 = tl.n0, ch0 = tl.ch0, ch1 = tl.ch1;
    u64 row_bytes = tl.row_bytes;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    u64 pol = fg_evict_pol();
    if (tl.k512) {
        const u8* w0 = w + u64(n0 + r_base) * row_bytes;
        u64 off = u64(ch0 >> 1) * 528ull;
        u64 l16 = u64(lane) << 4;
        uint4 cur0 = matmul::ld_evict4(w0 + off + l16, pol);
        uint4 cur1 = matmul::ld_evict4(w0 + row_bytes + off + l16, pol);
        uint4 cur2 = matmul::ld_evict4(w0 + 2ull * row_bytes + off + l16, pol);
        uint4 cur3 = matmul::ld_evict4(w0 + 3ull * row_bytes + off + l16, pol);
        uint4 cur4;
        if (lane < 4u) cur4 = matmul::ld_evict4(w0 + u64(lane) * row_bytes + off + 512u, pol);
        u32 warp_off = warp * 132u, x_off = warp << 7;
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
#ifdef MM_MX_DBUF
            u32 buf = ((ch - ch0) >> 1) & 1u;
#else
            u32 buf = 0u;
            if (ch > ch0) prim::block_sync();
#endif
            *reinterpret_cast<uint4*>(&sm.sw5[buf][r_base][lane << 2]) = cur0;
            *reinterpret_cast<uint4*>(&sm.sw5[buf][r_base + 1u][lane << 2]) = cur1;
            *reinterpret_cast<uint4*>(&sm.sw5[buf][r_base + 2u][lane << 2]) = cur2;
            *reinterpret_cast<uint4*>(&sm.sw5[buf][r_base + 3u][lane << 2]) = cur3;
            if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw5[buf][r_base + lane][128u]) = cur4;
            prim::block_sync();
            if (ch + 2u < ch1) {
                off += 528ull;
                cur0 = matmul::ld_evict4(w0 + off + l16, pol);
                cur1 = matmul::ld_evict4(w0 + row_bytes + off + l16, pol);
                cur2 = matmul::ld_evict4(w0 + 2ull * row_bytes + off + l16, pol);
                cur3 = matmul::ld_evict4(w0 + 3ull * row_bytes + off + l16, pol);
                if (lane < 4u) cur4 = matmul::ld_evict4(w0 + u64(lane) * row_bytes + off + 512u, pol);
            }
            const u32* sw0 = sm.sw5[buf][g];
            const u32* sw1 = sm.sw5[buf][g + 8u];
#pragma unroll
            for (u32 blk = 0u; blk < 4u; blk++) {
                u32 b_off = warp_off + blk * 33u;
                u32 k_col = (ch << 8) + x_off + (blk << 5) + (t << 2);
                fg_mx_mma_blk<NT>(sw0, sw1, b_off, x, m, k, r0, k_col, g, t, lane, acc);
            }
        }
    } else {
        u32 x_off = warp << 6;
        u32 h_row = lane >> 4, col16 = lane & 15u;
        u64 base01 = u64(n0 + r_base + h_row) * row_bytes;
        u64 base23 = u64(n0 + r_base + 2u + h_row) * row_bytes;
        u64 base_t = u64(n0 + r_base + (lane & 3u)) * row_bytes;
        u32 warp_off = warp * 66u;
        u32 odd_g = ((k >> 8) & 1u) & (g & 1u);
        u64 off0 = u64(ch0) * 264ull;
        uint4 cur0 = matmul::ld_evict4(w + ((base01 + off0) & ~15ull) + (col16 << 4), pol);
        uint4 cur1 = matmul::ld_evict4(w + ((base23 + off0) & ~15ull) + (col16 << 4), pol);
        uint4 cur2;
        if (lane < 4u) cur2 = matmul::ld_evict4(w + ((base_t + off0) & ~15ull) + 256u, pol);
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 buf = (ch - ch0) & 1u;
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + h_row][col16 << 2]) = cur0;
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + 2u + h_row][col16 << 2]) = cur1;
            if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][64u]) = cur2;
            prim::block_sync();
            if (ch + 1u < ch1) {
                u64 next_off = u64(ch + 1u) * 264ull;
                cur0 = matmul::ld_evict4(w + ((base01 + next_off) & ~15ull) + (col16 << 4), pol);
                cur1 = matmul::ld_evict4(w + ((base23 + next_off) & ~15ull) + (col16 << 4), pol);
                if (lane < 4u) cur2 = matmul::ld_evict4(w + ((base_t + next_off) & ~15ull) + 256u, pol);
            }
            const u32* sw0 = sm.sw[buf][g];
            const u32* sw1 = sm.sw[buf][g + 8u];
            u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                u32 b_off = row_shift + warp_off + blk * 33u;
                u32 k_col = (ch << 8) + x_off + (blk << 5) + (t << 2);
                fg_mx_mma_blk<NT>(sw0, sw1, b_off, x, m, k, r0, k_col, g, t, lane, acc);
            }
        }
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3) + (t << 1);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = threadIdx.x & 15u, tr0 = threadIdx.x >> 4;
    if constexpr (SPLIT) {
        u64 ob_base = u64(ob) * ks * (u64(m) << 4);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3);
            if (r0 + tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                          sm.red[3][tr][col];
                part[ob_base + (u64(p) * m + r0 + tr) * 16ull + col] = v;
            }
        }
        fg_splitk_reduce_tile<4u, 128u, false>(part, cnt, other, out, ob_base, ob, nb, ks, m, n, n0,
                                               r0, NT << 3, mode, is_last);
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3);
            if (r0 + tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                          sm.red[3][tr][col];
                u64 off = u64(r0 + tr) * n + n0 + col;
                mma::store_y(out, off, matmul::epilogue<false>(v, other, off, n0 + col, mode));
            }
        }
    }
}

#if defined(TESSERA_MX_NATIVE)
static __device__ __forceinline__ void fg_mx64_mma_sub(
    const u32* sw0, const u32* sw1, const u32 (*sx)[36], const u32* sxs,
    u32 base_off, u32 m_base, u32 g, u32 t, u32 lane, float acc[4][4]) {
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    u32 sxs_v[4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) sxs_v[ti] = sxs[m_base + (ti << 3u) + g];
#pragma unroll
    for (u32 blk = 0u; blk < 4u; blk++) {
        u32 b_off = base_off + blk * 33u;
        u32 sa = (lane & 1u) ? u32(sb1[b_off]) : u32(sb0[b_off]);
        u32 q_off = b_off + 1u + (t << 2u);
        u32 a[4] = {matmul::unaligned_u32(sw0, q_off), matmul::unaligned_u32(sw1, q_off),
                    matmul::unaligned_u32(sw0, q_off + 16u), matmul::unaligned_u32(sw1, q_off + 16u)};
        u32 xu = (blk << 3u) + t, s_sh = blk << 3u;
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 xr = m_base + (ti << 3u) + g;
            u32 b[2] = {sx[xr][xu], sx[xr][xu + 4u]};
            mma::mma_mx8(acc[ti], a, b, sa, (sxs_v[ti] >> s_sh) & 0xFFu);
        }
    }
}

static __device__ __forceinline__ void fg_mx64_quant_pair(
    fg_mx64_dbuf_smem& sm, const mma::x_t* x, u32 m, u32 k, u32 r0, u32 ch, u32 tid) {
    u32 k0 = ch << 8u;
    fg_mx64_quant_dbuf(sm.sx[0], sm.sxs[0], x, m, k, r0, k0, tid);
    fg_mx64_quant_dbuf(sm.sx[1], sm.sxs[1], x, m, k, r0, k0 + 128u, tid);
}

static __device__ __forceinline__ void fg_mx64_accum(
    const mma::x_t* x, const u8* w, u32 m, u32 n, u32 k, u32 r0, u32 n0, u32 ch0, u32 ch1,
    u64 row_bytes, bool /*k512*/, u32 tid, u32 /*warp*/, u32 lane, u32 g, u32 t, u32 n_base,
    u32 m_base, u32 odd_g, fg_mx64_dbuf_smem& sm, float acc[4][4]) {
    if (ch0 >= ch1) return;
    fg_mx64_load_sw256(sm.sw[0], w, n, n0, row_bytes, ch0, tid);
    fg_mx64_quant_pair(sm, x, m, k, r0, ch0, tid);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 cur = (ch - ch0) & 1u;
        bool more = ch + 1u < ch1;
        if (more) {
            fg_mx64_load_sw256(sm.sw[cur ^ 1u], w, n, n0, row_bytes, ch + 1u, tid);
        }
        const u32 *sw0 = sm.sw[cur][n_base + g], *sw1 = sm.sw[cur][n_base + g + 8u];
        u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
        if (r0 + m_base < m) {
            fg_mx64_mma_sub(sw0, sw1, sm.sx[0], sm.sxs[0], row_shift, m_base, g, t, lane, acc);
            fg_mx64_mma_sub(sw0, sw1, sm.sx[1], sm.sxs[1], row_shift + 132u, m_base, g, t, lane,
                            acc);
        }
        if (more) {
            prim::block_sync();
            fg_mx64_quant_pair(sm, x, m, k, r0, ch + 1u, tid);
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
}
#endif

static __device__ __forceinline__ void fg_mx64_accum(
    const mma::x_t* x, const u8* w, u32 m, u32 n, u32 k, u32 r0, u32 n0, u32 ch0, u32 ch1,
    u64 row_bytes, bool k512, u32 tid, u32 warp, u32 lane, u32 g, u32 t, u32 n_base, u32 m_base,
    u32 odd_g, fg_mx64_smem& sm, float acc[4][4]) {
#if defined(TESSERA_MX_NATIVE)
    if (k512) {
        u64 off = u64(ch0 >> 1u) * 528ull;
        uint4 cur[8], tail;
        fg_mx64_load_s512<false>(w, n0, n, row_bytes, off, tid, warp, lane, 0ull, cur, tail);
        const u32 *sw0 = sm.s512.sw[n_base + g], *sw1 = sm.s512.sw[n_base + g + 8u];
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
            if (ch > ch0) prim::block_sync();
            fg_mx64_store_s512(sm.s512.sw, tid, warp, lane, cur, tail);
            fg_mx64_quant_x(sm.s512.sx, sm.s512.sxs, x, m, k, r0, ch << 8u, tid);
            prim::block_sync();
            if (ch + 2u < ch1) {
                off += 528ull;
                fg_mx64_load_s512<false>(w, n0, n, row_bytes, off, tid, warp, lane, 0ull, cur, tail);
            }
#pragma unroll
            for (u32 sub = 0u; sub < 4u; sub++) {
                if (sub > 0u) {
                    prim::block_sync();
                    fg_mx64_quant_x(sm.s512.sx, sm.s512.sxs, x, m, k, r0,
                                    (ch << 8u) + (sub << 7u), tid);
                    prim::block_sync();
                }
                if (r0 + m_base < m) {
                    fg_mx64_mma_sub(sw0, sw1, sm.s512.sx, sm.s512.sxs, sub * 132u, m_base, g, t,
                                    lane, acc);
                }
            }
        }
    } else {
        u32 st0 = ch0 << 1u, st1 = ch1 << 1u, wr_row = tid >> 3u, wr_col = tid & 7u;
        u64 w_total = u64(n) * row_bytes;
        fg_mx64_load_sw(sm.s128.sw[0], w, n, n0, row_bytes, w_total, st0, tid, wr_row, wr_col);
        for (u32 s = st0; s < st1; s++) {
            u32 buf = (s - st0) & 1u;
            bool has_nxt = s + 1u < st1;
            fg_mx64_quant_x(sm.s128.sx, sm.s128.sxs, x, m, k, r0, s << 7u, tid);
            if (has_nxt) {
                fg_mx64_load_sw(sm.s128.sw[buf ^ 1u], w, n, n0, row_bytes, w_total, s + 1u, tid,
                                wr_row, wr_col);
                matmul::cp_wait1();
            } else {
                matmul::cp_wait0();
            }
            prim::block_sync();
            if (r0 + m_base < m) {
                fg_mx64_mma_sub(sm.s128.sw[buf][n_base + g], sm.s128.sw[buf][n_base + g + 8u],
                                sm.s128.sx, sm.s128.sxs, ((s & 3u) << 2u) ^ (odd_g << 3u), m_base,
                                g, t, lane, acc);
            }
            if (has_nxt) prim::block_sync();
        }
    }
#else
    u32 wr_row = tid >> 4, wr_col = tid & 15u, xr0 = tid >> 4, xc = (tid & 15u) << 2, xw = (tid & 15u) << 1;
    const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    for (u32 ch = ch0; ch < ch1; ch++) {
        u64 ch_off = u64(ch) * 264ull;
#pragma unroll
        for (u32 dr = 0u; dr < 64u; dr += 16u) {
            u32 nr = wr_row + dr;
            u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[nr][wr_col << 2]) =
                (n0 + nr < n) ? matmul::ld_nc4(w + aligned + (wr_col << 4)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[tid][64u]) =
                (n0 + tid < n) ? matmul::ld_nc4(w + aligned + 256u) : make_uint4(0u, 0u, 0u, 0u);
        }
        u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
        for (u32 sub = 0u; sub < 4u; sub++) {
            u32 k_sub = (ch << 8) + (sub << 6);
#pragma unroll
            for (u32 dr = 0u; dr < 64u; dr += 16u) {
                u32 r = xr0 + dr;
                uint2 hi = make_uint2(0u, 0u);
                if (r0 + r < m) {
                    float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    hi = make_uint2(mma::f32x2_to_f16x2(xv.x, xv.y), mma::f32x2_to_f16x2(xv.z, xv.w));
                }
                *reinterpret_cast<uint2*>(&sm.sxh[r][xw]) = hi;
            }
            prim::block_sync();
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                u32 b_off = row_shift + ((sub << 1) + blk) * 33u, e0 = sb0[b_off], e1 = sb1[b_off];
                float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 << 23));
                float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 << 23)), tmp[4][4];
#pragma unroll
                for (u32 ti = 0u; ti < 4u; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.0f;
#pragma unroll
                for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
                    u32 q_off = b_off + 1u + (ks_i << 4) + (t << 1), a[4];
                    if (blk == 0u) {
                        a[0] = fg_w8_f16(fg_u16_odd(sw0, q_off)); a[1] = fg_w8_f16(fg_u16_odd(sw1, q_off));
                        a[2] = fg_w8_f16(fg_u16_odd(sw0, q_off + 8u)); a[3] = fg_w8_f16(fg_u16_odd(sw1, q_off + 8u));
                    } else {
                        a[0] = fg_w8_f16(*reinterpret_cast<const u16*>(sb0 + q_off)); a[1] = fg_w8_f16(*reinterpret_cast<const u16*>(sb1 + q_off));
                        a[2] = fg_w8_f16(*reinterpret_cast<const u16*>(sb0 + q_off + 8u)); a[3] = fg_w8_f16(*reinterpret_cast<const u16*>(sb1 + q_off + 8u));
                    }
                    u32 xu = (blk << 4) + (ks_i << 3) + t;
#pragma unroll
                    for (u32 ti = 0u; ti < 4u; ti++) {
                        u32 xr = m_base + (ti << 3) + g, bh[2] = {sm.sxh[xr][xu], sm.sxh[xr][xu + 4u]};
                        mma::mma_m16n8k16(tmp[ti], a, bh);
                    }
                }
#pragma unroll
                for (u32 ti = 0u; ti < 4u; ti++) {
                    acc[ti][0] = fmaf(sc0, tmp[ti][0], acc[ti][0]); acc[ti][1] = fmaf(sc0, tmp[ti][1], acc[ti][1]);
                    acc[ti][2] = fmaf(sc1, tmp[ti][2], acc[ti][2]); acc[ti][3] = fmaf(sc1, tmp[ti][3], acc[ti][3]);
                }
            }
            prim::block_sync();
        }
    }
    (void)k512; (void)warp; (void)lane;
#endif
}

template <bool SPLIT, bool FUSED = false, typename Smem>
static __device__ __forceinline__ void fg_mxfp8_r64(const mma::x_t* x, const u8* w,
                                                    const mma::o_t* other, mma::y_t* out,
                                                    float* part, u32* cnt, u32 m, u32 n, u32 k,
                                                    u32 mode, u32 ks, Smem& sm, u32& is_last,
                                                    u32 bx = blockIdx.x) {
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    u32 wm = warp >> 2, wn = warp & 3u, nb = (n + 63u) >> 6, r0 = blockIdx.y << 6;
    fg_mx_tile tl = fg_mx_tile_init<6u, SPLIT>(bx, nb, k, ks);
    u32 n_base = wn << 4, m_base = wm << 5, odd_g = ((k >> 8) & 1u) & (g & 1u);
    float acc[4][4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    fg_mx64_accum(x, w, m, n, k, r0, tl.n0, tl.ch0, tl.ch1, tl.row_bytes, tl.k512, tid, warp, lane,
                  g, t, n_base, m_base, odd_g, sm, acc);
    fg_r64_store<SPLIT, FUSED>(acc, other, out, part, cnt, m, n, tl.n0, r0, n_base, m_base, g, t,
                               tl.ob, nb, tl.p, ks, mode, is_last);
}

// Sums split-K partials in order and applies matmul epilogue.
extern "C" __global__ __launch_bounds__(MM_RED_THREADS, MM_RED_BLK) void
#if defined(MM_ROW_SCALE_ADD)
tessera_mm_reduce_rsa(
#else
tessera_mm_reduce(
#endif
    const float* part, const mma::o_t* other, const u8* bias_p, mma::y_t* out, u32 m,
    u32 n, u32 ks, u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 mn = u64(m) * n;
    if (idx >= mn) return;
    float v = 0.0f;
    for (u32 p = 0u; p < ks; p++) {
        v += part[u64(p) * mn + idx];
    }
#if defined(MM_ROW_SCALE_ADD)
    mma::store_y(out, idx, v * matmul::load_b1(bias_p, u32(idx / n), epi::bias_bf16(mode)) + mma::load_o(other, idx));
#else
    mma::store_y(out, idx, matmul::epilogue(v, other, idx, u32(idx % n), mode, bias_p));
#endif
}

#define FG_MX_R_DEF(NAME, TH, BLK, SMEM, RUN)                                                \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        __shared__ SMEM sm;                                                                  \
        __shared__ u32 is_last;                                                              \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u, sm, is_last);             \
    }

#define FG_MX_FSK_DEF(NAME, TH, BLK, SMEM, RUN)                                              \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode, u32 ks, float* part, u32* cnt) {                      \
        __shared__ SMEM sm;                                                                  \
        __shared__ u32 is_last;                                                              \
        RUN(x, w, other, out, part, cnt, m, n, k, mode, ks, sm, is_last);                    \
    }

#define FG_MX_DEF(NAME, TH, BLK, SMEM, RUN)                                                  \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        __shared__ SMEM sm;                                                                  \
        u32 is_last = 0u;                                                                    \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u, sm, is_last);             \
    }

#define FG_MX_SK_DEF(NAME, TH, BLK, SMEM, RUN)                                               \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                             \
        __shared__ SMEM sm;                                                                  \
        u32 is_last = 0u;                                                                    \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, ks, sm, is_last);             \
    }

template <bool SPLIT>
static __device__ __forceinline__ void fg_mxfp8_r64_dbuf_run(
    const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k,
    u32 mode, u32 ks) {
#if defined(TESSERA_MX_NATIVE)
    extern __shared__ uint4 raw_smem[];
    fg_mx64_dbuf_smem& sm = *reinterpret_cast<fg_mx64_dbuf_smem*>(raw_smem);
    u32 is_last = 0u;
    fg_mxfp8_r64<SPLIT>(x, w, other, out, nullptr, nullptr, m, n, k, mode, ks, sm, is_last);
#else
    (void)x; (void)w; (void)other; (void)out; (void)m; (void)n; (void)k; (void)mode; (void)ks;
#endif
}

#define FG_MX_DBUF_DEF(NAME, TH, BLK)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,                \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        fg_mxfp8_r64_dbuf_run<false>(x, w, other, out, m, n, k, mode, 1u);                   \
    }

#define FG_MX_DBUF_SK_DEF(NAME, TH, BLK)                                                     \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,                \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                             \
        fg_mxfp8_r64_dbuf_run<true>(x, w, other, out, m, n, k, mode, ks);                    \
    }

template <u32 NT, bool SPLIT, bool R64, bool DBUF = false>
static __device__ __forceinline__ void fg_mxfp8_multi_run(
    const mma::x_t* x, const u8* w, mma::y_t* y, float* part, u32* cnt, u32 m, u32 n, u32 k,
    u32 ks, u32 p, u32 ob_base, u32 ob_l) {
    constexpr u32 SH = R64 ? 6u : 4u;
    __shared__ u32 is_last;
    float* p_ptr = SPLIT ? (part + u64(ob_base) * ks * (u64(m) << SH)) : nullptr;
    u32* c_ptr = SPLIT ? (cnt + ob_base) : nullptr;
    u32 bx_l = SPLIT ? (p * (n >> SH) + ob_l) : ob_l;
    if constexpr (DBUF) {
#if defined(TESSERA_MX_NATIVE)
        extern __shared__ uint4 raw_smem[];
        fg_mx64_dbuf_smem& sm = *reinterpret_cast<fg_mx64_dbuf_smem*>(raw_smem);
        fg_mxfp8_r64<SPLIT, SPLIT>(x, w, nullptr, y, p_ptr, c_ptr, m, n, k, 0u, ks, sm, is_last,
                                   bx_l);
#else
        (void)x; (void)w; (void)y; (void)p_ptr; (void)c_ptr; (void)m; (void)n; (void)k; (void)ks;
        (void)is_last; (void)bx_l;
#endif
    } else if constexpr (R64) {
        __shared__ fg_mx64_smem sm;
        fg_mxfp8_r64<SPLIT, SPLIT>(x, w, nullptr, y, p_ptr, c_ptr, m, n, k, 0u, ks, sm, is_last,
                                   bx_l);
    } else {
        __shared__ fg_mx_smem sm;
        fg_mxfp8_mm<NT, SPLIT>(x, w, nullptr, y, p_ptr, c_ptr, m, n, k, 0u, ks, sm, is_last, bx_l);
    }
}

template <u32 NT, bool SPLIT, bool R64 = false, bool DBUF = false>
static __device__ __forceinline__ void fg_mxfp8_m2(
    const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,
    float* part, u32* cnt, u32 m, u32 n0, u32 n1, u32 k, u32 ks) {
    fg_mx_pick pk = fg_mx_pick_m2<R64 ? 6u : 4u, SPLIT>(w0, w1, y0, y1, n0, n1);
    fg_mxfp8_multi_run<NT, SPLIT, R64, DBUF>(x, pk.w, pk.y, part, cnt, m, pk.n, k, ks, pk.p,
                                             pk.ob_base, pk.ob_l);
}

template <u32 NT, bool SPLIT, bool R64 = false, bool DBUF = false>
static __device__ __forceinline__ void fg_mxfp8_m3(
    const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,
    mma::y_t* y1, mma::y_t* y2, float* part, u32* cnt, u32 m, u32 n0, u32 n1, u32 n2,
    u32 k, u32 ks) {
    fg_mx_pick pk = fg_mx_pick_m3<R64 ? 6u : 4u, SPLIT>(w0, w1, w2, y0, y1, y2, n0, n1, n2);
    fg_mxfp8_multi_run<NT, SPLIT, R64, DBUF>(x, pk.w, pk.y, part, cnt, m, pk.n, k, ks, pk.p,
                                             pk.ob_base, pk.ob_l);
}

#define FG_MX_M2_DEF(NAME, TH, BLK, RUN)                                                           \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,                 \
        u32 m, u32 n0, u32 n1, u32 k) {                                                            \
        RUN(x, w0, w1, y0, y1, nullptr, nullptr, m, n0, n1, k, 1u);                                \
    }

#define FG_MX_M3_DEF(NAME, TH, BLK, RUN)                                                           \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,                 \
        mma::y_t* y1, mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k) {                        \
        RUN(x, w0, w1, w2, y0, y1, y2, nullptr, nullptr, m, n0, n1, n2, k, 1u);                    \
    }

#define FG_MX_M2_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,                 \
        u32 m, u32 n0, u32 n1, u32 k, u32 ks, float* part, u32* cnt) {                             \
        RUN(x, w0, w1, y0, y1, part, cnt, m, n0, n1, k, ks);                                       \
    }

#define FG_MX_M3_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,                 \
        mma::y_t* y1, mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks,                  \
        float* part, u32* cnt) {                                                                   \
        RUN(x, w0, w1, w2, y0, y1, y2, part, cnt, m, n0, n1, n2, k, ks);                           \
    }

// Streaming MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r8, 128, MM_MX_R8_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r8_sk, 128, MM_MX_R8_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, true>))
// Streaming MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r16, 128, MM_MX_R16_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r16_sk, 128, MM_MX_R16_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, true>))
// Streaming MXFP8 Tensor-Core matmul, up to 32 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r32, 128, MM_MX_R32_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 32 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r32_sk, 128, MM_MX_R32_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, true>))
// Multi-output streaming MXFP8 matmul sharing one input activation.
FG_MX_M2_DEF(tessera_mm_mxfp8_r8_m2, 128, MM_MX_R8_BLK, (fg_mxfp8_m2<1u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r8_m3, 128, MM_MX_R8_BLK, (fg_mxfp8_m3<1u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r16_m2, 128, MM_MX_R16_BLK, (fg_mxfp8_m2<2u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r16_m3, 128, MM_MX_R16_BLK, (fg_mxfp8_m3<2u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r32_m2, 128, MM_MX_R32_BLK, (fg_mxfp8_m2<4u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r32_m3, 128, MM_MX_R32_BLK, (fg_mxfp8_m3<4u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r64_m2, 256, MM_MX_R64_BLK, (fg_mxfp8_m2<1u, false, true, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r64_m3, 256, MM_MX_R64_BLK, (fg_mxfp8_m3<1u, false, true, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r64_dbuf_m2, 256, MM_MX_R64_DBUF_BLK, (fg_mxfp8_m2<1u, false, true, true>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r64_dbuf_m3, 256, MM_MX_R64_DBUF_BLK, (fg_mxfp8_m3<1u, false, true, true>))
// Split-K multi-output streaming MXFP8 matmul sharing one input activation.
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r8_m2_sk, 128, MM_MX_R8_SK_BLK, (fg_mxfp8_m2<1u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r8_m3_sk, 128, MM_MX_R8_SK_BLK, (fg_mxfp8_m3<1u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r16_m2_sk, 128, MM_MX_R16_SK_BLK, (fg_mxfp8_m2<2u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r16_m3_sk, 128, MM_MX_R16_SK_BLK, (fg_mxfp8_m3<2u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r32_m2_sk, 128, MM_MX_R32_SK_BLK, (fg_mxfp8_m2<4u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r32_m3_sk, 128, MM_MX_R32_SK_BLK, (fg_mxfp8_m3<4u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r64_m2_sk, 256, MM_MX_R64_SK_BLK, (fg_mxfp8_m2<1u, true, true, false>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r64_m3_sk, 256, MM_MX_R64_SK_BLK, (fg_mxfp8_m3<1u, true, true, false>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r64_dbuf_m2_sk, 256, MM_MX_R64_DBUF_SK_BLK, (fg_mxfp8_m2<1u, true, true, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r64_dbuf_m3_sk, 256, MM_MX_R64_DBUF_SK_BLK, (fg_mxfp8_m3<1u, true, true, true>))
// Staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_DEF(tessera_mm_mxfp8_r64, 256, MM_MX_R64_BLK, fg_mx64_smem, (fg_mxfp8_r64<false>))
// Split-K staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_SK_DEF(tessera_mm_mxfp8_r64_sk, 256, MM_MX_R64_SK_BLK, fg_mx64_smem, (fg_mxfp8_r64<true>))
// Double-buffered sm_120+ MXFP8 matmul, 64x64 per block.
FG_MX_DBUF_DEF(tessera_mm_mxfp8_r64_dbuf, 256, MM_MX_R64_DBUF_BLK)
// Split-K double-buffered sm_120+ MXFP8 matmul, 64x64 per block.
FG_MX_DBUF_SK_DEF(tessera_mm_mxfp8_r64_dbuf_sk, 256, MM_MX_R64_DBUF_SK_BLK)

#undef FG_MX_R_DEF
#undef FG_MX_FSK_DEF
#undef FG_MX_DEF
#undef FG_MX_SK_DEF
#undef FG_MX_DBUF_DEF
#undef FG_MX_DBUF_SK_DEF
#undef FG_MX_M2_DEF
#undef FG_MX_M3_DEF
#undef FG_MX_M2_SK_DEF
#undef FG_MX_M3_SK_DEF

static __device__ __forceinline__ void fg_mm_f32_narrow_body(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 k, u32 mode) {
    __shared__ float sm[8][16];
#ifdef RMS_EPS_BITS
    __shared__ float sm_ss[8];
#endif
    u32 row = blockIdx.x;
    if (row >= m) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const mma::x_t* xr = x + u64(row) * k;
    for (u32 c0 = 0u; c0 < n; c0 += 4u) {
        float acc[4];
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) acc[j] = 0.0f;
#ifdef RMS_EPS_BITS
        float ss = 0.0f;
#endif
        const float* wb = w + u64(c0) * k;
        for (u32 i = tid << 2u; i < k; i += 1024u) {
            float4 xv = mma::load_x4(xr + i);
#ifdef RMS_EPS_BITS
            if (c0 == 0u)
                ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
#endif
            const float* wc = wb + i;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                if (c0 + j < n) {
                    uint4 wv = matmul::ld_nc4(wc);
                    acc[j] = fmaf(__uint_as_float(wv.x), xv.x,
                                  fmaf(__uint_as_float(wv.y), xv.y,
                                       fmaf(__uint_as_float(wv.z), xv.z,
                                            fmaf(__uint_as_float(wv.w), xv.w, acc[j]))));
                }
                wc += k;
            }
        }
#ifdef RMS_EPS_BITS
        if (c0 == 0u) {
            float wss = matmul::warp_sum(ss);
            if (lane == 0u) sm_ss[warp] = wss;
        }
#endif
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            if (c0 + j < n) {
                float ws = matmul::warp_sum(acc[j]);
                if (lane == 0u) sm[warp][c0 + j] = ws;
            }
        }
    }
    prim::block_sync();
    if (tid < n) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi][tid];
#ifdef RMS_EPS_BITS
        float ss_sum = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) ss_sum += sm_ss[wi];
        s *= rsqrtf(ss_sum / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
#endif
        u64 idx = u64(row) * n + tid;
        mma::store_y(out, idx, matmul::epilogue<false>(s, other, idx, tid, mode));
    }
}

// Small-M 2D path: one 256-thread block per (col=blockIdx.x, row=blockIdx.y).
static __device__ __forceinline__ void fg_mm_f32_narrow_elem(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 k, u32 mode) {
    __shared__ float sm[8];
#ifdef RMS_EPS_BITS
    __shared__ float sm_ss[8];
#endif
    u32 col = blockIdx.x;
    u32 row = blockIdx.y;
    if (row >= m || col >= n) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const mma::x_t* xr = x + u64(row) * k;
    const float* wr = w + u64(col) * k;
    float acc = 0.0f;
#ifdef RMS_EPS_BITS
    float ss = 0.0f;
#endif
    for (u32 i = tid << 2u; i < k; i += 1024u) {
        float4 xv = mma::load_x4(xr + i);
#ifdef RMS_EPS_BITS
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
#endif
        uint4 wv = matmul::ld_nc4(wr + i);
        acc = fmaf(__uint_as_float(wv.x), xv.x,
                   fmaf(__uint_as_float(wv.y), xv.y,
                        fmaf(__uint_as_float(wv.z), xv.z,
                             fmaf(__uint_as_float(wv.w), xv.w, acc))));
    }
    float ws = matmul::warp_sum(acc);
    if (lane == 0u) sm[warp] = ws;
#ifdef RMS_EPS_BITS
    float wss = matmul::warp_sum(ss);
    if (lane == 0u) sm_ss[warp] = wss;
#endif
    prim::block_sync();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi];
#ifdef RMS_EPS_BITS
        float ss_sum = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) ss_sum += sm_ss[wi];
        s *= rsqrtf(ss_sum / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
#endif
        u64 idx = u64(row) * n + col;
        mma::store_y(out, idx, matmul::epilogue<false>(s, other, idx, col, mode));
    }
}

// Streaming narrow F32 matmul: 2D small-M, 1 block/row large-M.
extern "C" __global__ __launch_bounds__(MM_F32_NARROW_THREADS, MM_F32_NARROW_BLK) void tessera_mm_f32_narrow(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 k, u32 mode) {
    if (m <= 32u) {
        fg_mm_f32_narrow_elem(x, w, other, out, m, n, k, mode);
    } else {
        fg_mm_f32_narrow_body(x, w, other, out, m, n, k, mode);
    }
}

// Streaming 8-BF16 small-M narrow matmul with fused RMS norm.
extern "C" __global__ __launch_bounds__(MM_F32_NARROW_THREADS, MM_BF16_NARROW_BLK) void tessera_mm_bf16_narrow(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 k, u32 mode) {
    TESSERA_PDL();
    __shared__ float sm[8];
#ifdef RMS_EPS_BITS
    __shared__ float sm_ss[8];
#endif
    u32 col = blockIdx.x, row = blockIdx.y;
    if (row >= m || col >= n) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const mma::x_t* xr = x + u64(row) * k;
    const u16* wr = w + u64(col) * k;
    float acc = 0.0f;
#ifdef RMS_EPS_BITS
    float ss = 0.0f;
#endif
    for (u32 i = tid << 3u; i < k; i += 2048u) {
        uint4 wv = matmul::ld_nc4(wr + i);
        float4 x0 = mma::load_x4(xr + i), x1 = mma::load_x4(xr + i + 4u);
#ifdef RMS_EPS_BITS
        ss = fg_ss4(fg_ss4(ss, x0), x1);
#endif
        acc = fg_dot4_bf16(fg_dot4_bf16(acc, wv.x, wv.y, x0), wv.z, wv.w, x1);
    }
    float ws = matmul::warp_sum(acc);
    if (lane == 0u) sm[warp] = ws;
#ifdef RMS_EPS_BITS
    float wss = matmul::warp_sum(ss);
    if (lane == 0u) sm_ss[warp] = wss;
#endif
    prim::block_sync();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi];
#ifdef RMS_EPS_BITS
        float ss_sum = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < 8u; wi++) ss_sum += sm_ss[wi];
        s *= rsqrtf(ss_sum / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
#endif
        u64 idx = u64(row) * n + col;
        mma::store_y(out, idx, matmul::epilogue<false>(s, other, idx, col, mode));
    }
}

#endif
