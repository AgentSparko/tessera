#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)
#define MM_I4_SMALL_THREADS 128
#define MM_I4_R64_THREADS 256
#ifndef MM_I4_R8_BLK
#define MM_I4_R8_BLK 5
#endif
#ifndef MM_I4_R8_SK_BLK
#define MM_I4_R8_SK_BLK 5
#endif
#ifndef MM_I4_R16_BLK
#define MM_I4_R16_BLK 4
#endif
#ifndef MM_I4_R16_SK_BLK
#define MM_I4_R16_SK_BLK 4
#endif
#ifndef MM_I4_R64_BLK
#define MM_I4_R64_BLK 2
#endif
#ifndef MM_I4_R64_SK_BLK
#define MM_I4_R64_SK_BLK 2
#endif
#ifndef MM_I4_EVICT
#define MM_I4_SMALL_EVICT 0
#define MM_I4_R64_EVICT 1
#else
#define MM_I4_SMALL_EVICT (MM_I4_EVICT)
#define MM_I4_R64_EVICT (MM_I4_EVICT)
#endif
#ifndef MM_I4_FORM
#define MM_I4_FORM 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
static __device__ __forceinline__ uint4 i4_ld_w4(const void* p, u64 pol) {
    return MM_I4_SMALL_EVICT ? matmul::ld_evict4(p, pol) : ((void)pol, matmul::ld_nc4(p));
}
static __device__ __forceinline__ u64 i4_r64_pol(bool evict) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    if (evict) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    (void)evict;
    return 0ull;
#endif
}
static __device__ __forceinline__ uint4 i4_r64_ld4(const void* p, u64 pol) {
    return MM_I4_R64_EVICT ? matmul::ld_evict4(p, pol) : ((void)pol, matmul::ld_nc4(p));
}
static __device__ __forceinline__ void i4_ldm4(u32 (&r)[4], const void* p) { mma::ldmatrix_x4(r, p); }
static __device__ __forceinline__ u32 i4_dec(u32 b) {
    u32 p = b * 0x1001u, v, out;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;" : "=r"(v) : "r"(p));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x64086408u));
    return out;
}
static __device__ __forceinline__ u32 i4_dec_s(u32 b, u32 sc_h) {
    u32 v = i4_dec(b), out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(sc_h));
    return out;
}
#if MM_I4_FORM > 0
static __device__ __forceinline__ u32 rf_pair_s(const u8* bp, u32 off, u32 sh, float sc) {
#if MM_I4_FORM == 3
    u32 b = bp[off] >> sh;
    return mma::f32x2_to_f16x2(float(rocmfp2_code_i(b)) * sc, float(rocmfp2_code_i(b >> 2u)) * sc);
#else
    return mma::f32x2_to_f16x2(float(rocmfp4_code_i(bp[off] >> sh)) * sc, float(rocmfp4_code_i(bp[off + 1u] >> sh)) * sc);
#endif
}
static __device__ __forceinline__ float rf_scale(const u8* bp, u32 ks_i) {
    return rocmfpx_ue4m3(bp[MM_I4_FORM == 3 ? (8u + ks_i) : (16u + (MM_I4_FORM == 1 ? ks_i : 0u))]);
}
static __device__ __forceinline__ void rf_load_a(const u8* sb0, const u8* sb1, u32 b_off,
                                                 u32 ks_i, u32 t, float sc0, float sc1, u32 (&a)[4]) {
    u32 sh = MM_I4_FORM == 3 ? ((t & 1u) << 2u) : (ks_i << 2u);
    u32 off0 = b_off + (MM_I4_FORM == 3 ? ((ks_i << 2u) + (t >> 1u)) : (t << 1u));
    u32 off8 = off0 + (MM_I4_FORM == 3 ? 2u : 8u);
    a[0] = rf_pair_s(sb0, off0, sh, sc0); a[1] = rf_pair_s(sb1, off0, sh, sc1);
    a[2] = rf_pair_s(sb0, off8, sh, sc0); a[3] = rf_pair_s(sb1, off8, sh, sc1);
}
#endif
union alignas(16) i4_r8_smem { u32 sw[16][76]; float red[4][8][17]; };
union alignas(16) i4_r16_smem { u32 sw[16][76]; float red[4][16][17]; };

template <u32 NT, u32 N_BLKS>
static __device__ __forceinline__ void fg_int4_step(
    const mma::x_t* x, const u32 (&sw)[16][76], float acc[NT][4],
    u32 m, u32 k, u32 r0, u32 k_base, u32 warp, u32 g, u32 t) {
    constexpr u32 BLK_B = (MM_I4_FORM == 3) ? 10u : ((MM_I4_FORM == 2) ? 17u : 18u);
    const u8 *sb0 = reinterpret_cast<const u8*>(sw[g]), *sb1 = reinterpret_cast<const u8*>(sw[g + 8u]);
#pragma unroll
    for (u32 bl = 0u; bl < N_BLKS; bl++) {
        u32 blk = warp * N_BLKS + bl, b_off = blk * BLK_B;
#if MM_I4_FORM == 0
        float sc0 = mma::f16_to_f32(*reinterpret_cast<const u16*>(sb0 + b_off)), sc1 = mma::f16_to_f32(*reinterpret_cast<const u16*>(sb1 + b_off)), tmp[NT][4];
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.f;
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
            u32 q = b_off + 2u + (ks_i << 3u) + t, a[4] = {i4_dec(sb0[q]), i4_dec(sb1[q]), i4_dec(sb0[q + 4u]), i4_dec(sb1[q + 4u])};
            fg_f16_dual_mma_step<NT>(x, a, m, k, r0, k_base + (blk << 5u) + (ks_i << 4u) + (t << 1u), g, tmp);
        }
        fg_scale_acc<NT>(acc, tmp, sc0, sc1);
#else
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
            float tmp[NT][4]; u32 a[4];
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.f;
            rf_load_a(sb0, sb1, b_off, ks_i, t, 1.0f, 1.0f, a);
            fg_f16_dual_mma_step<NT>(x, a, m, k, r0, k_base + (blk << 5u) + (ks_i << 4u) + (t << 1u), g, tmp);
            fg_scale_acc<NT>(acc, tmp, rf_scale(sb0 + b_off, ks_i), rf_scale(sb1 + b_off, ks_i));
        }
#endif
    }
}

template <u32 NT, bool SPLIT, typename SM>
static __device__ __forceinline__ void fg_int4_small(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, SM& sm) {
    constexpr u32 BLK_B = (MM_I4_FORM == 3) ? 10u : ((MM_I4_FORM == 2) ? 17u : 18u);
    constexpr u64 CH_B = u64(BLK_B) * 8ull;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 r0 = blockIdx.y * (NT << 3u), nb = n >> 4u, r_base = warp << 2u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 4u, chunks = k >> 8u, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u, ch1 = ch0 + ch_per;
    u64 row_bytes = u64(k >> 5u) * u64(BLK_B);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.f;
#if MM_I4_FORM != 2
    u32 r_pair = lane >> 4u, c16 = lane & 15u;
    u64 w_pol = MM_I4_SMALL_EVICT ? fg_evict_pol() : 0ull;
#endif
    u32 ch = ch0;
#if MM_I4_FORM == 2
    auto ld_fast = [&](u64 off, u32 cols) {
        for (u32 idx = lane; idx < cols * 4u; idx += 32u) {
            u32 lr = idx / cols, lc = idx % cols;
            *reinterpret_cast<uint2*>(&sm.sw[r_base + lr][lc << 1u]) = __ldg(reinterpret_cast<const uint2*>(w + u64(n0 + r_base + lr) * row_bytes + off + (lc << 3u)));
        }
    };
    for (; ch + 1u < ch1; ch += 2u) {
        if (ch > ch0) prim::block_sync();
        ld_fast(u64(ch) * CH_B, 34u);
        prim::block_sync();
        fg_int4_step<NT, 4u>(x, sm.sw, acc, m, k, r0, ch << 8u, warp, g, t);
    }
    if (ch < ch1) {
        if (ch > ch0) prim::block_sync();
        ld_fast(u64(ch) * CH_B, 17u);
        prim::block_sync();
        fg_int4_step<NT, 2u>(x, sm.sw, acc, m, k, r0, ch << 8u, warp, g, t);
    }
#else
    if (ch + 1u < ch1) {
        constexpr u32 V4_2 = (MM_I4_FORM == 3) ? 10u : 16u;
        const u8 *wr0 = w + u64(n0 + r_base + r_pair) * row_bytes + (c16 << 4u), *wr2 = wr0 + 2ull * row_bytes;
        const u8* wt = w + u64(n0 + r_base + (lane >> 1u)) * row_bytes + 256u + ((lane & 1u) << 4u);
        uint4 cur0, cur1, cur2;
        auto fetch2 = [&](u64 off) {
            if (c16 < V4_2) { cur0 = i4_ld_w4(wr0 + off, w_pol); cur1 = i4_ld_w4(wr2 + off, w_pol); }
            if (MM_I4_FORM != 3 && lane < 8u) cur2 = i4_ld_w4(wt + off, w_pol);
        };
        fetch2(u64(ch) * CH_B);
        for (; ch + 1u < ch1; ch += 2u) {
            if (ch > ch0) prim::block_sync();
            if (c16 < V4_2) { *reinterpret_cast<uint4*>(&sm.sw[r_base + r_pair][c16 << 2u]) = cur0; *reinterpret_cast<uint4*>(&sm.sw[r_base + 2u + r_pair][c16 << 2u]) = cur1; }
            if (MM_I4_FORM != 3 && lane < 8u) *reinterpret_cast<uint4*>(&sm.sw[r_base + (lane >> 1u)][64u + ((lane & 1u) << 2u)]) = cur2;
            prim::block_sync();
            if (ch + 3u < ch1) fetch2(u64(ch + 2u) * CH_B);
            fg_int4_step<NT, 4u>(x, sm.sw, acc, m, k, r0, ch << 8u, warp, g, t);
        }
    }
    if (ch < ch1) {
        if (ch > ch0) prim::block_sync();
        u64 off = u64(ch) * CH_B;
        constexpr u32 V4_1 = (MM_I4_FORM == 3) ? 5u : 8u;
        u32 rl = lane >> 3u, cl = lane & 7u;
        if (cl < V4_1) *reinterpret_cast<uint4*>(&sm.sw[r_base + rl][cl << 2u]) = i4_ld_w4(w + u64(n0 + r_base + rl) * row_bytes + off + (cl << 4u), w_pol);
        if (MM_I4_FORM != 3 && lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[r_base + lane][32u]) = i4_ld_w4(w + u64(n0 + r_base + lane) * row_bytes + off + 128u, w_pol);
        prim::block_sync();
        fg_int4_step<NT, 2u>(x, sm.sw, acc, m, k, r0, ch << 8u, warp, g, t);
    }
#endif
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = tid & 15u, tr0 = tid >> 4u;
    for (u32 tr = tr0; tr < (NT << 3u); tr += 8u) {
        if (r0 + tr >= m) continue;
        float v = sm.red[0][tr][col] + sm.red[1][tr][col] +
                  sm.red[2][tr][col] + sm.red[3][tr][col];
        u64 off = u64(SPLIT ? (p * m + r0 + tr) : (r0 + tr)) * n + n0 + col;
        mma::store_y(out, off, SPLIT ? v : matmul::epilogue(v, other, off, n0 + col, mode, bias_p));
    }
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_int4_r8(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, i4_r8_smem& sm) {
    fg_int4_small<1u, SPLIT>(x, w, other, bias_p, out, m, n, k, mode, ks, sm);
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_int4_r16(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, i4_r16_smem& sm) {
    fg_int4_small<2u, SPLIT>(x, w, other, bias_p, out, m, n, k, mode, ks, sm);
}

union alignas(16) i4_r64_smem {
    struct {
        u32 sw[128][36];
        u32 sx[2][64][32];
    } k;
    float out[32][132];
};
static __device__ __forceinline__ void i4_load_x(
    u32 (*sx_st)[32], const mma::x_t* x, u32 r0, u32 k_sub, u32 m, u32 k, u32 r0_t, u32 col16) {
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 r = r0_t + dr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + r < m) {
            const mma::x_t* xp = x + u64(r0 + r) * k + k_sub + (col16 << 3u);
#if defined(X_BF16)
            uint4 b = __ldg(reinterpret_cast<const uint4*>(xp));
            v = make_uint4(
                mma::f32x2_to_f16x2(__uint_as_float(b.x << 16u), __uint_as_float(b.x & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(b.y << 16u), __uint_as_float(b.y & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(b.z << 16u), __uint_as_float(b.z & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(b.w << 16u), __uint_as_float(b.w & 0xFFFF0000u)));
#else
            float4 x0 = mma::load_x4(xp);
            float4 x1 = mma::load_x4(xp + 4u);
            v = make_uint4(mma::f32x2_to_f16x2(x0.x, x0.y),
                           mma::f32x2_to_f16x2(x0.z, x0.w),
                           mma::f32x2_to_f16x2(x1.x, x1.y),
                           mma::f32x2_to_f16x2(x1.z, x1.w));
#endif
        }
        *reinterpret_cast<uint4*>(&sx_st[r][(col16 ^ (r & 7u)) << 2u]) = v;
    }
}
static __device__ __forceinline__ void i4_r64_mma_sub(
    const u32 (*sw)[36], const u32 (*sx_st)[32], float acc[2][4][4],
    u32 sub, u32 n_base, u32 g, u32 mr0, u32 mr2, u32 lb_half, u32 t) {
    constexpr u32 BLK_B = (MM_I4_FORM == 3) ? 10u : ((MM_I4_FORM == 2) ? 17u : 18u);
    const u8* sb0[2] = {reinterpret_cast<const u8*>(sw[n_base + g]),
                        reinterpret_cast<const u8*>(sw[n_base + 16u + g])};
    const u8* sb1[2] = {reinterpret_cast<const u8*>(sw[n_base + g + 8u]),
                        reinterpret_cast<const u8*>(sw[n_base + 24u + g])};
#if MM_I4_FORM > 0
#pragma unroll 1
#else
#pragma unroll
#endif
    for (u32 bl = 0u; bl < 2u; bl++) {
        u32 b_off = ((sub << 1u) + bl) * BLK_B;
#if MM_I4_FORM == 0
        u32 sc0_h[2], sc1_h[2];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 s0 = *reinterpret_cast<const u16*>(sb0[ni] + b_off), s1 = *reinterpret_cast<const u16*>(sb1[ni] + b_off);
            sc0_h[ni] = s0 | (s0 << 16u); sc1_h[ni] = s1 | (s1 << 16u);
        }
#endif
#if MM_I4_FORM == 1 || MM_I4_FORM == 2
#pragma unroll 1
#else
#pragma unroll
#endif
        for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
            u32 k16 = (bl << 1u) + ks_i, fb[4][2], tmp[4];
            i4_ldm4(tmp, &sx_st[mr0][(((k16 << 1u) | lb_half) ^ (mr0 & 7u)) << 2u]);
            fb[0][0] = tmp[0]; fb[0][1] = tmp[1]; fb[1][0] = tmp[2]; fb[1][1] = tmp[3];
            i4_ldm4(tmp, &sx_st[mr2][(((k16 << 1u) | lb_half) ^ (mr2 & 7u)) << 2u]);
            fb[2][0] = tmp[0]; fb[2][1] = tmp[1]; fb[3][0] = tmp[2]; fb[3][1] = tmp[3];
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
#if MM_I4_FORM == 0
                u32 q_off = b_off + 2u + (ks_i << 3u) + t;
                u32 a[4] = {i4_dec_s(sb0[ni][q_off], sc0_h[ni]), i4_dec_s(sb1[ni][q_off], sc1_h[ni]),
                            i4_dec_s(sb0[ni][q_off + 4u], sc0_h[ni]), i4_dec_s(sb1[ni][q_off + 4u], sc1_h[ni])};
#else
                u32 a[4];
                rf_load_a(sb0[ni], sb1[ni], b_off, ks_i, t, rf_scale(sb0[ni] + b_off, ks_i), rf_scale(sb1[ni] + b_off, ks_i), a);
#endif
#pragma unroll
                for (u32 mi = 0u; mi < 4u; mi++) mma::mma_m16n8k16(acc[ni][mi], a, fb[mi]);
            }
        }
    }
}
static __device__ __forceinline__ void i4_r64_run_subs(
    i4_r64_smem& sm, const mma::x_t* x, float acc[2][4][4],
    u32 r0, u32 k_base, u32 m, u32 k, u32 r0_t, u32 col16,
    u32 n_base, u32 g, u32 mr0, u32 mr2, u32 lb_half, u32 t, bool active) {
#if MM_I4_FORM == 0
#pragma unroll
#else
#pragma unroll 1
#endif
    for (u32 sub = 0u; sub < 4u; sub += 2u) {
        if (active) i4_r64_mma_sub(sm.k.sw, sm.k.sx[0], acc, sub, n_base, g, mr0, mr2, lb_half, t);
        i4_load_x(sm.k.sx[1], x, r0, k_base + ((sub + 1u) << 6u), m, k, r0_t, col16);
        prim::block_sync();
        if (active) i4_r64_mma_sub(sm.k.sw, sm.k.sx[1], acc, sub + 1u, n_base, g, mr0, mr2, lb_half, t);
        if (sub == 0u) {
            i4_load_x(sm.k.sx[0], x, r0, k_base + 128u, m, k, r0_t, col16);
            prim::block_sync();
        }
    }
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_int4_r64(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, i4_r64_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wn = warp & 3u, wm = warp >> 2u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 63u) >> 6u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 bx, by;
    matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << 7u, r0 = by << 6u;
    constexpr u32 BLK_B = (MM_I4_FORM == 3) ? 10u : ((MM_I4_FORM == 2) ? 17u : 18u);
    constexpr u64 CH_B = u64(BLK_B) * 8ull;
    u32 chunks = k >> 8u, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u, ch1 = ch0 + ch_per;
    u64 row_bytes = u64(k >> 5u) * u64(BLK_B);
    u32 r0_t = tid >> 3u, col16 = tid & 7u, w_row0 = warp << 4u;
    u32 n_base = wn << 5u, m_base = wm << 5u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 mr0 = m_base + lb_row, mr2 = m_base + 16u + lb_row;
    bool active = r0 + m_base < m;
    float acc[2][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

#if MM_I4_FORM == 2
    for (u32 ch = ch0; ch < ch1; ch++) {
        if (ch > ch0) prim::block_sync();
        u64 ch_off = u64(ch) * CH_B;
        for (u32 idx = tid; idx < 2176u; idx += 256u) {
            u32 nr = idx / 17u, lc = idx % 17u;
            *reinterpret_cast<uint2*>(&sm.k.sw[nr][lc << 1u]) =
                (n0 + nr < n) ? __ldg(reinterpret_cast<const uint2*>(w + u64(n0 + nr) * row_bytes + ch_off + (lc << 3u)))
                              : make_uint2(0u, 0u);
        }
        i4_load_x(sm.k.sx[0], x, r0, ch << 8u, m, k, r0_t, col16);
        prim::block_sync();
        i4_r64_run_subs(sm, x, acc, r0, ch << 8u, m, k, r0_t, col16, n_base, g, mr0, mr2, lb_half, t, active);
    }
#else
    constexpr u32 V4_1 = (MM_I4_FORM == 3) ? 5u : 9u;
    constexpr u32 NW_IT = (MM_I4_FORM == 3) ? 3u : 5u;
    u64 w_pol = MM_I4_R64_EVICT ? i4_r64_pol(mb == 1u) : 0ull;
    const u8* w_ch = w + u64(n0 + w_row0) * row_bytes + u64(ch0) * CH_B;
    for (u32 ch = ch0; ch < ch1; ch++) {
        uint4 c[NW_IT];
#pragma unroll
        for (u32 i = 0u; i < NW_IT; i++) {
            u32 idx = lane + (i << 5u);
            if (i + 1u < NW_IT || lane < 16u) {
                u32 lr = idx / V4_1, lc = idx - lr * V4_1;
                c[i] = (n0 + w_row0 + lr < n)
                    ? i4_r64_ld4(w_ch + u64(lr * u32(row_bytes) + (lc << 4u)), w_pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        i4_load_x(sm.k.sx[0], x, r0, ch << 8u, m, k, r0_t, col16);
        if (ch > ch0) prim::block_sync();
#pragma unroll
        for (u32 i = 0u; i < NW_IT; i++) {
            u32 idx = lane + (i << 5u);
            if (i + 1u < NW_IT || lane < 16u) {
                if (MM_I4_FORM == 3) {
                    u32 lr = idx / V4_1, lc = idx - lr * V4_1;
                    *reinterpret_cast<uint4*>(&sm.k.sw[w_row0 + lr][lc << 2u]) = c[i];
                } else {
                    reinterpret_cast<uint4*>(sm.k.sw[w_row0])[idx] = c[i];
                }
            }
        }
        prim::block_sync();
        w_ch += CH_B;
        i4_r64_run_subs(sm, x, acc, r0, ch << 8u, m, k, r0_t, col16, n_base, g, mr0, mr2, lb_half, t, active);
    }
#endif
    prim::block_sync();
    u32 sr = tid >> 5u, sc4 = (tid & 31u) << 2u, col = n0 + sc4;
    for (u32 q = 0u; q < 2u; q++) {
        if (wm == q) {
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = n_base + (ni << 4u) + g;
                for (u32 mi = 0u; mi < 4u; mi++) {
                    u32 lr = (mi << 3u) + (t << 1u);
                    sm.out[lr][c0] = acc[ni][mi][0]; sm.out[lr][c0 + 8u] = acc[ni][mi][2];
                    sm.out[lr + 1u][c0] = acc[ni][mi][1]; sm.out[lr + 1u][c0 + 8u] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
        for (u32 dr = 0u; dr < 32u; dr += 8u) {
            u32 row = r0 + (q << 5u) + sr + dr;
            if (row >= m || col >= n) continue;
            float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
            u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
            if (!SPLIT && mode != 0u) {
                v.x = matmul::epilogue(v.x, other, off, col, mode, bias_p);
                v.y = matmul::epilogue(v.y, other, off + 1u, col + 1u, mode, bias_p);
                v.z = matmul::epilogue(v.z, other, off + 2u, col + 2u, mode, bias_p);
                v.w = matmul::epilogue(v.w, other, off + 3u, col + 3u, mode, bias_p);
            }
            mma::store_y4(out + off, v);
        }
        if (q == 0u) prim::block_sync();
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define I4_RUN(SM, FN, SPLIT, KS) \
    __shared__ SM sm; \
    FN<SPLIT>(x, w, other, bias_p, out, m, n, k, mode, KS, sm)
#else
#define I4_RUN(SM, FN, SPLIT, KS) \
    (void)x; (void)w; (void)other; (void)bias_p; (void)out; (void)m; (void)n; (void)k; (void)mode
#endif
#define I4_PAIR(TAG, TH, BLK, SK_BLK, SM, FN) \
    extern "C" __global__ __launch_bounds__(TH, BLK) void tessera_mm_int4_##TAG( \
        const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p, \
        mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) { \
        I4_RUN(SM, FN, false, 1u); \
    } \
    extern "C" __global__ __launch_bounds__(TH, SK_BLK) void tessera_mm_int4_##TAG##_sk( \
        const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p, \
        mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) { \
        (void)ks; \
        I4_RUN(SM, FN, true, ks); \
    }

// Streaming and staged-X INT4_G32 Tensor-Core matmul entries.
I4_PAIR(r8, MM_I4_SMALL_THREADS, MM_I4_R8_BLK, MM_I4_R8_SK_BLK, i4_r8_smem, fg_int4_r8)
I4_PAIR(r16, MM_I4_SMALL_THREADS, MM_I4_R16_BLK, MM_I4_R16_SK_BLK, i4_r16_smem, fg_int4_r16)
I4_PAIR(r64, MM_I4_R64_THREADS, MM_I4_R64_BLK, MM_I4_R64_SK_BLK, i4_r64_smem, fg_int4_r64)
#undef I4_PAIR
#undef I4_RUN

#endif
