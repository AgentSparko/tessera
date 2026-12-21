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

constexpr u32 MM_BF16_THREADS = 128u;
constexpr u32 MM_RED_THREADS = 256u;
constexpr u32 MM_F32_NARROW_THREADS = 256u;

// Streaming BF16 Tensor-Core small-batch matmul.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_BLK) void tessera_mm_bf16(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ union { fg_bf16_smem<1u> base; fg_bf16_coal_smem coal; } sm;
    if ((k & 255u) == 0u) fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.coal);
    else fg_bf16_mm<1u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
}

// Split-K BF16 Tensor-Core small-batch matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_KS2_BLK) void tessera_mm_bf16_ks2(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ union { fg_bf16_smem<2u> base; fg_bf16_coal_smem coal; } sm;
    if ((k & 255u) == 0u) fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.coal);
    else fg_bf16_mm<2u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
}

// Cross-CTA split-K BF16 Tensor-Core matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(MM_BF16_THREADS, MM_BF16_SK_BLK) void tessera_mm_bf16_sk(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ union { fg_bf16_smem<2u> base; fg_bf16_coal_smem coal; } sm;
    if ((k & 255u) == 0u && ((k >> 8) % ks) == 0u) fg_bf16_coal16<true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks, sm.coal);
    else fg_bf16_mm<2u, true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks, sm.base);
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

template <u32 NT, u32 NBLKS, bool PLANAR>
static __device__ __forceinline__ void fg_mx_mma_chunk(
    const u32* sw0, const u32* sw1, u32 base_off, u32 warp, const mma::x_t* x, u32 m, u32 k, u32 r0,
    u32 k_base, u32 g, u32 t, u32 lane, float acc[NT][4]) {
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
    for (u32 blk = 0u; blk < NBLKS; blk++) {
        u32 b_off = base_off + blk * 33u;
        u32 s_off = PLANAR ? (512u + (warp << 2) + blk) : b_off;
        u32 c_off = PLANAR ? ((warp << 7) + (blk << 5)) : (b_off + 1u);
        fg_mx_mma_blk<NT>(sw0, sw1, s_off, c_off, x, m, k, r0, k_base + (blk << 5), g, t, lane, acc);
    }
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
#if defined(MM_MX_PLANAR)
        // Each smem row: 512 codes, then 16 scales.
        row_bytes = k;
        const u8* w0 = w + 128u + u64(n0 + r_base) * row_bytes;
        const u8* st = fg_mxfp8p_scales(w) + u64(n0 + r_base + lane) * (k >> 5);
        u64 off = u64(ch0 >> 1) * 512ull;
#define FG_MX_TAIL(o) (st + ((o) >> 5))
#define FG_MX_STEP 512ull
        constexpr bool IS_PLANAR = true;
#else
        const u8* w0 = w + u64(n0 + r_base) * row_bytes;
        u64 off = u64(ch0 >> 1) * 528ull;
#define FG_MX_TAIL(o) (w0 + u64(lane) * row_bytes + (o) + 512u)
#define FG_MX_STEP 528ull
        constexpr bool IS_PLANAR = false;
#endif
        u64 l16 = u64(lane) << 4;
        uint4 cur0 = matmul::ld_evict4(w0 + off + l16, pol);
        uint4 cur1 = matmul::ld_evict4(w0 + row_bytes + off + l16, pol);
        uint4 cur2 = matmul::ld_evict4(w0 + 2ull * row_bytes + off + l16, pol);
        uint4 cur3 = matmul::ld_evict4(w0 + 3ull * row_bytes + off + l16, pol);
        uint4 cur4;
        if (lane < 4u) cur4 = matmul::ld_evict4(FG_MX_TAIL(off), pol);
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
                off += FG_MX_STEP;
                cur0 = matmul::ld_evict4(w0 + off + l16, pol);
                cur1 = matmul::ld_evict4(w0 + row_bytes + off + l16, pol);
                cur2 = matmul::ld_evict4(w0 + 2ull * row_bytes + off + l16, pol);
                cur3 = matmul::ld_evict4(w0 + 3ull * row_bytes + off + l16, pol);
                if (lane < 4u) cur4 = matmul::ld_evict4(FG_MX_TAIL(off), pol);
            }
            u32 k_base = (ch << 8) + x_off + (t << 2);
            fg_mx_mma_chunk<NT, 4u, IS_PLANAR>(
                sm.sw5[buf][g], sm.sw5[buf][g + 8u], warp_off, warp, x, m, k, r0, k_base, g, t, lane, acc);
        }
#undef FG_MX_TAIL
#undef FG_MX_STEP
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
            u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
            u32 k_base = (ch << 8) + x_off + (t << 2);
            fg_mx_mma_chunk<NT, 2u, false>(
                sm.sw[buf][g], sm.sw[buf][g + 8u], row_shift + warp_off, warp, x, m, k, r0, k_base, g, t, lane,
                acc);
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
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
                part[ob_base + (u64(p) * m + r0 + tr) * 16ull + col] = v;
            }
        }
        fg_splitk_reduce_tile<4u, 128u, false>(part, cnt, other, out, ob_base, ob, nb, ks, m, n, n0, r0, NT << 3, mode, is_last);
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3);
            if (r0 + tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
                u64 off = u64(r0 + tr) * n + n0 + col;
                mma::store_y(out, off, matmul::epilogue<false>(v, other, off, n0 + col, mode));
            }
        }
    }
}

#if defined(TESSERA_MX_NATIVE)
// Scales from `base_off`, codes from `c_off`, strides `SS`, `CS`.
template <u32 SS = 33u, u32 CS = 33u>
static __device__ __forceinline__ void fg_mx64_mma_sub(
    const u32* sw0, const u32* sw1, const u32 (*sx)[36], const u32* sxs,
    u32 base_off, u32 m_base, u32 g, u32 t, u32 lane, float acc[4][4], u32 c_off = ~0u) {
    if (c_off == ~0u) c_off = base_off + 1u;
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    u32 sxs_v[4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) sxs_v[ti] = sxs[m_base + (ti << 3u) + g];
#pragma unroll
    for (u32 blk = 0u; blk < 4u; blk++) {
        u32 b_off = base_off + blk * SS;
        u32 sa = (lane & 1u) ? u32(sb1[b_off]) : u32(sb0[b_off]);
        u32 q_off = c_off + blk * CS + (t << 2u);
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
#if defined(MM_MX_PLANAR)
    row_bytes = k;
#endif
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
#if defined(MM_MX_PLANAR)
        // Codes fill bytes 0-255, this chunk's 8 scales follow.
        if (r0 + m_base < m) {
            u32 sc = 256u + ((ch & 1u) << 3u);
            (void)row_shift;
            fg_mx64_mma_sub<1u, 32u>(sw0, sw1, sm.sx[0], sm.sxs[0], sc, m_base, g, t, lane, acc, 0u);
            fg_mx64_mma_sub<1u, 32u>(sw0, sw1, sm.sx[1], sm.sxs[1], sc + 4u, m_base, g, t, lane, acc,
                                     128u);
        }
#else
        if (r0 + m_base < m) {
            fg_mx64_mma_sub(sw0, sw1, sm.sx[0], sm.sxs[0], row_shift, m_base, g, t, lane, acc);
            fg_mx64_mma_sub(sw0, sw1, sm.sx[1], sm.sxs[1], row_shift + 132u, m_base, g, t, lane,
                            acc);
        }
#endif
        if (more) {
            prim::block_sync();
            fg_mx64_quant_pair(sm, x, m, k, r0, ch + 1u, tid);
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
}
#endif

#if !defined(TESSERA_MX_NATIVE)
template <bool TINY>
static __device__ __forceinline__ void fg_mx64_sub_mma(
    const fg_mx64_smem& sm, const u32* sw0, const u32* sw1, const u8* sb0, const u8* sb1,
    u32 row_shift, u32 ch, u32 sub, u32 blk, u32 m_base, u32 g, u32 t, float acc[4][4]) {
    constexpr float U64 = 5.421010862427522e-20f;
#if defined(MM_MX_PLANAR)
    (void)row_shift;
    u32 idx = (sub << 1u) + blk, b_off = 256u + ((ch & 1u) << 3u) + idx, c_off = idx << 5u;
#else
    (void)ch;
    u32 b_off = row_shift + ((sub << 1u) + blk) * 33u, c_off = b_off + 1u;
#endif
    u32 e0 = sb0[b_off], e1 = sb1[b_off], q0 = c_off + (t << 1u), q1 = q0 + 16u, a0[4], a1[4];
#if FG_W8_PRESCALE
    constexpr float pre0 = 0.0f, pre1 = 0.0f;
    float sc0 = TINY ? U64 : 1.0f, sc1 = sc0;
    fg_mx_a4(sw0, sw1, q0, e0, e1, 0.0f, 0.0f, false, a0); fg_mx_a4(sw0, sw1, q1, e0, e1, 0.0f, 0.0f, false, a1);
#elif FG_E4M3_SPLIT
    float pre0, sc0, pre1, sc1; fg_e4m3_split(e0, pre0, sc0); fg_e4m3_split(e1, pre1, sc1);
    if constexpr (TINY) { sc0 *= U64; sc1 *= U64; }
    fg_mx_a4(sw0, sw1, q0, e0, e1, pre0, pre1, false, a0); fg_mx_a4(sw0, sw1, q1, e0, e1, pre0, pre1, false, a1);
#else
    float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 == 0xFFu ? 0x7FC00000u : (e0 << 23u)));
    float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 == 0xFFu ? 0x7FC00000u : (e1 << 23u)));
    if constexpr (TINY) { sc0 *= U64; sc1 *= U64; }
    a0[0] = fg_w8_unscaled(fg_u16_s(sw0, q0)); a0[1] = fg_w8_unscaled(fg_u16_s(sw1, q0));
    a0[2] = fg_w8_unscaled(fg_u16_s(sw0, q0 + 8u)); a0[3] = fg_w8_unscaled(fg_u16_s(sw1, q0 + 8u));
    a1[0] = fg_w8_unscaled(fg_u16_s(sw0, q1)); a1[1] = fg_w8_unscaled(fg_u16_s(sw1, q1));
    a1[2] = fg_w8_unscaled(fg_u16_s(sw0, q1 + 8u)); a1[3] = fg_w8_unscaled(fg_u16_s(sw1, q1 + 8u));
#endif
    auto mma_k = [&](float dst[4], const u32 w[4], u32 xr, u32 xu) {
        u32 bh[2] = {sm.sxh[xr][xu], sm.sxh[xr][xu + 4u]}; dl_mma_bf16(dst, w, bh);
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        u32 bm[2] = {sm.sxm[xr][xu], sm.sxm[xr][xu + 4u]}; dl_mma_bf16(dst, w, bm);
#endif
#if !defined(X_BF16)
        u32 bl[2] = {sm.sxl[xr][xu], sm.sxl[xr][xu + 4u]}; dl_mma_bf16(dst, w, bl);
#endif
    };
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) {
        u32 xr = m_base + (ti << 3u) + g, xu = (blk << 4u) + t;
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        u32 sd = dl_ovf_init(tmp, acc[ti], sc0, sc1);
#endif
        mma_k(tmp, a0, xr, xu); mma_k(tmp, a1, xr, xu + 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (TINY) { dl_ovf_fold<false>(acc[ti], tmp, sc0, sc1, sd); } else {
            u32 ov = dl_ovf_fold(acc[ti], tmp, sc0, sc1, sd);
            if (__any_sync(0xFFFFFFFFu, ov != 0u)) {
                tmp[0] = tmp[1] = tmp[2] = tmp[3] = 0.0f;
#pragma unroll 1
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 as[4]; fg_mx_a4(sw0, sw1, q0 + (ks << 4u), e0, e1, pre0, pre1, true, as);
                    mma_k(tmp, as, xr, xu + (ks << 3u));
                }
                dl_ovf_fix(acc[ti], tmp, ov, dl_ovf_ps(e0, sc0), dl_ovf_ps(e1, sc1));
            }
        }
#else
        acc[ti][0] = fmaf(sc0, tmp[0], acc[ti][0]); acc[ti][1] = fmaf(sc0, tmp[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc1, tmp[2], acc[ti][2]); acc[ti][3] = fmaf(sc1, tmp[3], acc[ti][3]);
#endif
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
    if (ch0 >= ch1) return;
#if defined(MM_MX_PLANAR)
    row_bytes = k;
#endif
    u32 xr0 = tid >> 4u, xc = (tid & 15u) << 2u, xw = (tid & 15u) << 1u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
    fg_mx64_load_sw256(sm.sw[0], w, n, n0, row_bytes, ch0, tid);
    matmul::cp_wait0();
    prim::block_sync();
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    u32 wr_row = tid >> 4u, wr_col = tid & 15u;
#endif
    for (u32 ch = ch0; ch < ch1; ch++) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
        u32 cur = (ch - ch0) & 1u;
        bool more = ch + 1u < ch1;
        if (more) fg_mx64_load_sw256(sm.sw[cur ^ 1u], w, n, n0, row_bytes, ch + 1u, tid);
        const u32 *sw0 = sm.sw[cur][n_base + g], *sw1 = sm.sw[cur][n_base + g + 8u];
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        fg_mx64_load_sw256(sm.sw, w, n, n0, row_bytes, ch, tid);
        matmul::cp_wait0();
        const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
#else
        u64 ch_off = u64(ch) * 264ull;
#pragma unroll
        for (u32 dr = 0u; dr < 64u; dr += 16u) {
            u32 nr = wr_row + dr;
            u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[nr][wr_col << 2u]) =
                (n0 + nr < n) ? matmul::ld_nc4(w + aligned + (wr_col << 4u)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[tid][64u]) =
                (n0 + tid < n) ? matmul::ld_nc4(w + aligned + 256u) : make_uint4(0u, 0u, 0u, 0u);
        }
        const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
#endif
        const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
        u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
        for (u32 sub = 0u; sub < 4u; sub++) {
            u32 k_sub = (ch << 8u) + (sub << 6u);
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            bool tiny = false;
#endif
#pragma unroll
            for (u32 dr = 0u; dr < 64u; dr += 16u) {
                u32 r = xr0 + dr; uint2 hi = make_uint2(0u, 0u);
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint2 mi = make_uint2(0u, 0u), lo = make_uint2(0u, 0u);
#elif !defined(X_BF16)
                uint2 lo = make_uint2(0u, 0u);
#endif
                if (r0 + r < m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
                    hi = *reinterpret_cast<const uint2*>(x + u64(r0 + r) * k + k_sub + xc);
#elif defined(X_BF16)
                    float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    hi = make_uint2(mma::f32x2_to_f16x2(xv.x, xv.y), mma::f32x2_to_f16x2(xv.z, xv.w));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    dl_hilo3_norm(make_float2(xv.x, xv.y), hi.x, mi.x, lo.x, tiny);
                    dl_hilo3_norm(make_float2(xv.z, xv.w), hi.y, mi.y, lo.y, tiny);
#else
                    float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    dl_hilo2(make_float2(xv.x, xv.y), hi.x, lo.x); dl_hilo2(make_float2(xv.z, xv.w), hi.y, lo.y);
#endif
                }
                *reinterpret_cast<uint2*>(&sm.sxh[r][xw]) = hi;
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                *reinterpret_cast<uint2*>(&sm.sxm[r][xw]) = mi;
#endif
#if !defined(X_BF16)
                *reinterpret_cast<uint2*>(&sm.sxl[r][xw]) = lo;
#endif
            }
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            int any_tiny = __syncthreads_or(tiny ? 1 : 0);
#pragma unroll 1
            for (u32 blk = 0u; blk < 2u; blk++) {
                fg_mx64_sub_mma<false>(sm, sw0, sw1, sb0, sb1, row_shift, ch, sub, blk, m_base, g, t, acc);
                if (any_tiny) {
                    prim::block_sync();
                    if ((xw >> 4u) == blk) {
#pragma unroll
                        for (u32 dr = 0u; dr < 64u; dr += 16u) {
                            u32 r = xr0 + dr; uint2 hi = make_uint2(0u, 0u), mi = make_uint2(0u, 0u), lo = make_uint2(0u, 0u);
                            if (r0 + r < m) { float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc); dl_hilo3_tiny(make_float2(xv.x, xv.y), hi.x, mi.x, lo.x); dl_hilo3_tiny(make_float2(xv.z, xv.w), hi.y, mi.y, lo.y); }
                            *reinterpret_cast<uint2*>(&sm.sxh[r][xw]) = hi; *reinterpret_cast<uint2*>(&sm.sxm[r][xw]) = mi; *reinterpret_cast<uint2*>(&sm.sxl[r][xw]) = lo;
                        }
                    }
                    prim::block_sync();
                    fg_mx64_sub_mma<true>(sm, sw0, sw1, sb0, sb1, row_shift, ch, sub, blk, m_base, g, t, acc);
                }
            }
            prim::block_sync();
#else
            prim::block_sync();
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                fg_mx64_sub_mma<false>(sm, sw0, sw1, sb0, sb1, row_shift, ch, sub, blk, m_base, g, t, acc);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
            if (sub < 3u) prim::block_sync();
#else
            prim::block_sync();
#endif
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
        if (more) { matmul::cp_wait0(); prim::block_sync(); }
#endif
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
        u32 m, u32 n0, u32 n1, u32 k) { RUN(x, w0, w1, y0, y1, nullptr, nullptr, m, n0, n1, k, 1u); }
#define FG_MX_M3_DEF(NAME, TH, BLK, RUN)                                                           \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1,   \
        mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k) {                                      \
        RUN(x, w0, w1, w2, y0, y1, y2, nullptr, nullptr, m, n0, n1, n2, k, 1u); }
#define FG_MX_M2_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,                 \
        u32 m, u32 n0, u32 n1, u32 k, u32 ks, float* part, u32* cnt) {                             \
        RUN(x, w0, w1, y0, y1, part, cnt, m, n0, n1, k, ks); }
#define FG_MX_M3_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1,   \
        mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks, float* part, u32* cnt) {       \
        RUN(x, w0, w1, w2, y0, y1, y2, part, cnt, m, n0, n1, n2, k, ks); }

#define FG_CAT2(a, b) a##b
#define FG_CAT(a, b) FG_CAT2(a, b)
#if defined(MM_MX_PLANAR)
#define FG_MX_NAME(s) FG_CAT(tessera_mm_mxfp8p_, s)
#else
#define FG_MX_NAME(s) FG_CAT(tessera_mm_mxfp8_, s)
#endif

// Streaming and split-K MXFP8 Tensor-Core matmuls (8/16/32 rows).
FG_MX_R_DEF(FG_MX_NAME(r8), 128, MM_MX_R8_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, false>))
FG_MX_FSK_DEF(FG_MX_NAME(r8_sk), 128, MM_MX_R8_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, true>))
FG_MX_R_DEF(FG_MX_NAME(r16), 128, MM_MX_R16_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, false>))
FG_MX_FSK_DEF(FG_MX_NAME(r16_sk), 128, MM_MX_R16_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, true>))
FG_MX_R_DEF(FG_MX_NAME(r32), 128, MM_MX_R32_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, false>))
FG_MX_FSK_DEF(FG_MX_NAME(r32_sk), 128, MM_MX_R32_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, true>))
// Multi-output streaming and split-K MXFP8 matmuls.
#define FG_MX_M23(S, TH, BLK, ...) \
    FG_MX_M2_DEF(FG_MX_NAME(S##_m2), TH, BLK, (fg_mxfp8_m2<__VA_ARGS__>)) \
    FG_MX_M3_DEF(FG_MX_NAME(S##_m3), TH, BLK, (fg_mxfp8_m3<__VA_ARGS__>))
#define FG_MX_M23_SK(S, TH, BLK, ...) \
    FG_MX_M2_SK_DEF(FG_MX_NAME(S##_m2_sk), TH, BLK, (fg_mxfp8_m2<__VA_ARGS__>)) \
    FG_MX_M3_SK_DEF(FG_MX_NAME(S##_m3_sk), TH, BLK, (fg_mxfp8_m3<__VA_ARGS__>))
FG_MX_M23(r8, 128, MM_MX_R8_BLK, 1u, false)
FG_MX_M23(r16, 128, MM_MX_R16_BLK, 2u, false)
FG_MX_M23(r32, 128, MM_MX_R32_BLK, 4u, false)
FG_MX_M23(r64, 256, MM_MX_R64_BLK, 1u, false, true, false)
FG_MX_M23(r64_dbuf, 256, MM_MX_R64_DBUF_BLK, 1u, false, true, true)
FG_MX_M23_SK(r8, 128, MM_MX_R8_SK_BLK, 1u, true)
FG_MX_M23_SK(r16, 128, MM_MX_R16_SK_BLK, 2u, true)
FG_MX_M23_SK(r32, 128, MM_MX_R32_SK_BLK, 4u, true)
FG_MX_M23_SK(r64, 256, MM_MX_R64_SK_BLK, 1u, true, true, false)
FG_MX_M23_SK(r64_dbuf, 256, MM_MX_R64_DBUF_SK_BLK, 1u, true, true, true)
#undef FG_MX_M23
#undef FG_MX_M23_SK
// Staged-X and double-buffered 64x64 MXFP8 matmuls.
FG_MX_DEF(FG_MX_NAME(r64), 256, MM_MX_R64_BLK, fg_mx64_smem, (fg_mxfp8_r64<false>))
FG_MX_SK_DEF(FG_MX_NAME(r64_sk), 256, MM_MX_R64_SK_BLK, fg_mx64_smem, (fg_mxfp8_r64<true>))
FG_MX_DBUF_DEF(FG_MX_NAME(r64_dbuf), 256, MM_MX_R64_DBUF_BLK)
FG_MX_DBUF_SK_DEF(FG_MX_NAME(r64_dbuf_sk), 256, MM_MX_R64_DBUF_SK_BLK)
#undef FG_MX_NAME
#undef FG_CAT
#undef FG_CAT2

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

// Sums strided warp partials and stores out[row, col].
template <u32 STRIDE>
static __device__ __forceinline__ void fg_narrow_emit(
    const float* sm, const float* sm_ss, const mma::o_t* other, mma::y_t* out, u32 row, u32 col,
    u32 n, u32 k, u32 mode) {
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < 8u; wi++) s += sm[wi * STRIDE];
#ifdef RMS_EPS_BITS
    float ss_sum = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < 8u; wi++) ss_sum += sm_ss[wi];
    s *= rsqrtf(ss_sum / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
#else
    (void)sm_ss;
    (void)k;
#endif
    u64 idx = u64(row) * n + col;
    mma::store_y(out, idx, matmul::epilogue<false>(s, other, idx, col, mode));
}

static __device__ __forceinline__ void fg_mm_f32_narrow_body(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ float sm[8][16];
#ifdef RMS_EPS_BITS
    __shared__ float sm_ss[8];
#else
    const float* sm_ss = nullptr;
#endif
    u32 row = blockIdx.x; if (row >= m) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const mma::x_t* xr = x + u64(row) * k;
    for (u32 c0 = 0u; c0 < n; c0 += 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#ifdef RMS_EPS_BITS
        float ss = 0.0f;
#endif
        const float* wb = w + u64(c0) * k;
        for (u32 i = tid << 2u; i < k; i += 1024u) {
            float4 xv = mma::load_x4(xr + i);
#ifdef RMS_EPS_BITS
            if (c0 == 0u) ss = fg_ss4(ss, xv);
#endif
            const float* wc = wb + i;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                if (c0 + j < n) {
                    uint4 wv = matmul::ld_nc4(wc);
                    acc[j] = fmaf(__uint_as_float(wv.x), xv.x, fmaf(__uint_as_float(wv.y), xv.y,
                             fmaf(__uint_as_float(wv.z), xv.z, fmaf(__uint_as_float(wv.w), xv.w, acc[j]))));
                }
                wc += k;
            }
        }
#ifdef RMS_EPS_BITS
        if (c0 == 0u) { float wss = matmul::warp_sum(ss); if (lane == 0u) sm_ss[warp] = wss; }
#endif
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            if (c0 + j < n) { float ws = matmul::warp_sum(acc[j]); if (lane == 0u) sm[warp][c0 + j] = ws; }
        }
    }
    prim::block_sync();
    if (tid < n) fg_narrow_emit<16u>(&sm[0][tid], sm_ss, other, out, row, tid, n, k, mode);
}

// Block-sums `acc` and `ss`, then stores `out[row, col]`.
static __device__ __forceinline__ void fg_narrow_store(
    float acc, float ss, const mma::o_t* other, mma::y_t* out, u32 row, u32 col, u32 n, u32 k,
    u32 mode) {
    __shared__ float sm[8];
#ifdef RMS_EPS_BITS
    __shared__ float sm_ss[8];
#else
    const float* sm_ss = nullptr;
#endif
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float ws = matmul::warp_sum(acc);
    if (lane == 0u) sm[warp] = ws;
#ifdef RMS_EPS_BITS
    float wss = matmul::warp_sum(ss);
    if (lane == 0u) sm_ss[warp] = wss;
#else
    (void)ss;
#endif
    prim::block_sync();
    if (tid == 0u) fg_narrow_emit<1u>(sm, sm_ss, other, out, row, col, n, k, mode);
}

// Small-M 2D path: one 256-thread block per (col=blockIdx.x, row=blockIdx.y).
static __device__ __forceinline__ void fg_mm_f32_narrow_elem(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 k, u32 mode) {
    u32 col = blockIdx.x, row = blockIdx.y;
    if (row >= m || col >= n) return;
    u32 tid = threadIdx.x;
    const mma::x_t* xr = x + u64(row) * k;
    const float* wr = w + u64(col) * k;
    float acc = 0.0f, ss = 0.0f;
    for (u32 i = tid << 2u; i < k; i += 1024u) {
        float4 xv = mma::load_x4(xr + i);
#ifdef RMS_EPS_BITS
        ss = fg_ss4(ss, xv);
#endif
        uint4 wv = matmul::ld_nc4(wr + i);
        acc = fmaf(__uint_as_float(wv.x), xv.x, fmaf(__uint_as_float(wv.y), xv.y,
              fmaf(__uint_as_float(wv.z), xv.z, fmaf(__uint_as_float(wv.w), xv.w, acc))));
    }
    fg_narrow_store(acc, ss, other, out, row, col, n, k, mode);
}

// Streaming narrow F32 matmul: 2D small-M, 1 block/row large-M.
extern "C" __global__ __launch_bounds__(MM_F32_NARROW_THREADS, MM_F32_NARROW_BLK) void tessera_mm_f32_narrow(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    if (m <= 32u) fg_mm_f32_narrow_elem(x, w, other, out, m, n, k, mode);
    else fg_mm_f32_narrow_body(x, w, other, out, m, n, k, mode);
}

// Streaming 8-BF16 small-M narrow matmul with fused RMS norm.
extern "C" __global__ __launch_bounds__(MM_F32_NARROW_THREADS, MM_BF16_NARROW_BLK) void tessera_mm_bf16_narrow(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    TESSERA_PDL();
    u32 col = blockIdx.x, row = blockIdx.y;
    if (row >= m || col >= n) return;
    u32 tid = threadIdx.x;
    const mma::x_t* xr = x + u64(row) * k;
    const u16* wr = w + u64(col) * k;
    float acc = 0.0f, ss = 0.0f;
    for (u32 i = tid << 3u; i < k; i += 2048u) {
        uint4 wv = matmul::ld_nc4(wr + i);
        float4 x0 = mma::load_x4(xr + i), x1 = mma::load_x4(xr + i + 4u);
#ifdef RMS_EPS_BITS
        ss = fg_ss4(fg_ss4(ss, x0), x1);
#endif
        acc = fg_dot4_bf16(fg_dot4_bf16(acc, wv.x, wv.y, x0), wv.z, wv.w, x1);
    }
    fg_narrow_store(acc, ss, other, out, row, col, n, k, mode);
}

#endif
