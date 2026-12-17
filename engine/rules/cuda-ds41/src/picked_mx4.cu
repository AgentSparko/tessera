// Fused MXFP4 gate+up+SwiGLU and down+mix decode kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "picked_mx4_tc.cuh"

#if defined(TESSERA_CUDA)

constexpr u32 PMX4_SORT_THREADS = 256u;
constexpr u32 PMX4_SORT_BLK = 2u;
#ifndef PMX4_BLK
#define PMX4_BLK 4
#endif

namespace {

static __device__ __forceinline__ uint4 pmx4_ld_chunk(
    const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    u32 n_vec = (align_rem + nb * 17u + 15u) >> 4u;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (lane < n_vec) {
        v = pmx4_ld_safe(w, base_a + (u64(lane) << 4u), w_total);
    }
    return v;
}

static __device__ __forceinline__ void pmx4_stage_blks(
    u32* sm_u32, const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    u32 n_vec = (align_rem + nb * 17u + 15u) >> 4u;
    if (lane < n_vec) {
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) =
            pmx4_ld_safe(w, base_a + (u64(lane) << 4u), w_total);
    }
}

static __device__ __forceinline__ u32 pmx4_sm_u32(const u32* s, u32 wi, u32 sh) {
    return sh ? __funnelshift_r(s[wi], s[wi + 1u], sh) : s[wi];
}

static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    w0 = make_float4(mma::f16_to_f32(h0 & 0xFFFFu), mma::f16_to_f32(h0 >> 16u),
                     mma::f16_to_f32(h1 & 0xFFFFu), mma::f16_to_f32(h1 >> 16u));
    w1 = make_float4(mma::f16_to_f32(h2 & 0xFFFFu), mma::f16_to_f32(h2 >> 16u),
                     mma::f16_to_f32(h3 & 0xFFFFu), mma::f16_to_f32(h3 >> 16u));
#else
    u32 h04 = ((q & 0x00080008u) << 12u) | ((q & 0x00070007u) << 9u);
    u32 q1 = q >> 4u;
    u32 h15 = ((q1 & 0x00080008u) << 12u) | ((q1 & 0x00070007u) << 9u);
    u32 q2 = q >> 8u;
    u32 h26 = ((q2 & 0x00080008u) << 12u) | ((q2 & 0x00070007u) << 9u);
    u32 q3 = q >> 12u;
    u32 h37 = ((q3 & 0x00080008u) << 12u) | ((q3 & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h04) : "r"(h04), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h15) : "r"(h15), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h26) : "r"(h26), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h37) : "r"(h37), "r"(0x74007400u));
    w0 = make_float4(mma::f16_to_f32(h04 & 0xFFFFu), mma::f16_to_f32(h15 & 0xFFFFu),
                     mma::f16_to_f32(h26 & 0xFFFFu), mma::f16_to_f32(h37 & 0xFFFFu));
    w1 = make_float4(mma::f16_to_f32(h04 >> 16u), mma::f16_to_f32(h15 >> 16u),
                     mma::f16_to_f32(h26 >> 16u), mma::f16_to_f32(h37 >> 16u));
#endif
}

static __device__ __forceinline__ void pmx4_cp_x8(mma::x_t* dst, const mma::x_t* src) {
#if defined(X_BF16)
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#else
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
    *reinterpret_cast<float4*>(dst + 4u) = *reinterpret_cast<const float4*>(src + 4u);
#endif
}

static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b) {
#if defined(X_BF16)
    uint4 h = *reinterpret_cast<const uint4*>(p);
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
    a = *reinterpret_cast<const float4*>(p);
    b = *reinterpret_cast<const float4*>(p + 4u);
#endif
}

static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b) {
#if defined(X_BF16)
    uint4 h = __ldg(reinterpret_cast<const uint4*>(p));
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
    a = __ldg(reinterpret_cast<const float4*>(p));
    b = __ldg(reinterpret_cast<const float4*>(p + 4u));
#endif
}

static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb) {
    float d = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, w0.w * xa.w)));
    return fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, d))));
}

static __device__ __forceinline__ float pmx4_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ u32 pmx4_bucket(u32 raw, u32 first, u32 count) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

template <u32 W>
static __device__ __forceinline__ void pmx4_scan2(u32& a, u32& b, u32 lane) {
#pragma unroll
    for (u32 off = 1u; off < W; off <<= 1u) {
        u32 pa = __shfl_up_sync(0xFFFFFFFFu, a, off);
        u32 pb = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) { a += pa; b += pb; }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64 x_off[NR], const u8* wg, const u8* wu, u64 w_row, u32 count, u32 stride, u32 k,
    u32 lane) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = w_row * row_bytes;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* g8 = reinterpret_cast<const u8*>(sm_g);
    const u8* u8p = reinterpret_cast<const u8*>(sm_u);
    u32 rg = 0u, ru = 0u, nrg = 0u, nru = 0u;
    u32 nb0 = min(24u, k_blks);
    uint4 pg = pmx4_ld_chunk(wg, row_off, w_total, nb0, lane, rg);
    uint4 pu = pmx4_ld_chunk(wu, row_off, w_total, nb0, lane, ru);
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 24u) {
        u32 nb = min(24u, k_blks - b0);
        if (lane < 27u) {
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg;
            *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
        }
        __syncwarp();
        if (b0 + 24u < k_blks) {
            u32 nnb = min(24u, k_blks - (b0 + 24u));
            u64 ncoff = row_off + u64(b0 + 24u) * 17ull;
            pg = pmx4_ld_chunk(wg, ncoff, w_total, nnb, lane, nrg);
            pu = pmx4_ld_chunk(wu, ncoff, w_total, nnb, lane, nru);
        }
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            u32 bi = step * 8u + lb;
            if (bi < nb) {
                u32 go = rg + bi * 17u, uo = ru + bi * 17u;
                float sg = pmx4_e8m0(g8[go]), su = pmx4_e8m0(u8p[uo]);
                u32 gq_o = go + sub_off, uq_o = uo + sub_off;
                u32 gq = pmx4_sm_u32(sm_g, gq_o >> 2u, (gq_o & 3u) << 3u);
                u32 uq = pmx4_sm_u32(sm_u, uq_o >> 2u, (uq_o & 3u) << 3u);
                float4 wg0, wg1, wu0, wu1;
                pmx4_decode8_raw(gq, wg0, wg1);
                pmx4_decode8_raw(uq, wu0, wu1);
                u64 col = (u64(b0 + step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) {
                    float4 xa, xb;
                    pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
                    acc_g[r] = fmaf(sg, pmx4_dot8(wg0, wg1, xa, xb), acc_g[r]);
                    acc_u[r] = fmaf(su, pmx4_dot8(wu0, wu1, xa, xb), acc_u[r]);
                }
            }
        }
        rg = nrg;
        ru = nru;
        __syncwarp();
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x,
    const u8* wg, const u8* wu, u32 k, u64 w_row0, u32 count, u32 stride, float lim, u32 nc,
    u32 warp, u32 lane) {
    if (nc == 0u) return;
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) x_off[r] = sm_xoff[r];
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* g8 = reinterpret_cast<const u8*>(sm_g);
    const u8* u8p = reinterpret_cast<const u8*>(sm_u);
    u32 rg = 0u, ru = 0u, nrg = 0u, nru = 0u;
    u32 nb0 = min(24u, k_blks);
    uint4 pg = pmx4_ld_chunk(wg, w_row0 * row_bytes, w_total, nb0, lane, rg);
    uint4 pu = pmx4_ld_chunk(wu, w_row0 * row_bytes, w_total, nb0, lane, ru);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
        u64 row_off = (w_row0 + u64(c)) * row_bytes;
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 24u) {
            u32 nb = min(24u, k_blks - b0);
            if (lane < 27u) {
                *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg;
                *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
            }
            __syncwarp();
            if (b0 + 24u < k_blks) {
                u32 nnb = min(24u, k_blks - (b0 + 24u));
                u64 noff = row_off + u64(b0 + 24u) * 17ull;
                pg = pmx4_ld_chunk(wg, noff, w_total, nnb, lane, nrg);
                pu = pmx4_ld_chunk(wu, noff, w_total, nnb, lane, nru);
            } else if (c + 1u < nc) {
                u64 noff = (w_row0 + u64(c + 1u)) * row_bytes;
                pg = pmx4_ld_chunk(wg, noff, w_total, nb0, lane, nrg);
                pu = pmx4_ld_chunk(wu, noff, w_total, nb0, lane, nru);
            }
#pragma unroll
            for (u32 step = 0u; step < 3u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nb) {
                    u32 go = rg + bi * 17u, uo = ru + bi * 17u;
                    float sg = pmx4_e8m0(g8[go]), su = pmx4_e8m0(u8p[uo]);
                    u32 gq_o = go + sub_off, uq_o = uo + sub_off;
                    u32 gq = pmx4_sm_u32(sm_g, gq_o >> 2u, (gq_o & 3u) << 3u);
                    u32 uq = pmx4_sm_u32(sm_u, uq_o >> 2u, (uq_o & 3u) << 3u);
                    float4 wg0, wg1, wu0, wu1;
                    pmx4_decode8_raw(gq, wg0, wg1);
                    pmx4_decode8_raw(uq, wu0, wu1);
                    u64 col = (u64(b0 + step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb;
                        pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
                        acc_g[r] = fmaf(sg, pmx4_dot8(wg0, wg1, xa, xb), acc_g[r]);
                        acc_u[r] = fmaf(su, pmx4_dot8(wu0, wu1, xa, xb), acc_u[r]);
                    }
                }
            }
            rg = nrg;
            ru = nru;
            __syncwarp();
        }
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]);
            float u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_finish(
    u32* sm, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw, const mma::x_t* x,
    const u8* w, const u32* order, u32 start, u32 n, u32 k, u64 w_row_base, u32 count, u32 stride,
    u32 col_cta, u32 warp, u32 lane) {
    u32 col0 = col_cta + (warp << 4u);
    if (col0 >= n) return;
    u32 np = min(8u, (n - col0) >> 1u);
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    if (k_blks <= 18u) {
        u32 rb32 = static_cast<u32>(row_bytes);
        auto load_pair = [&](u32 p, uint4& pf0, uint4& pf1, u32& rem) {
            u64 off = (w_row_base + u64(p << 1u)) * row_bytes;
            rem = static_cast<u32>(off & 15ull);
            u64 base_a = off - u64(rem);
            u32 n_vec = (rem + (rb32 << 1u) + 15u) >> 4u;
            pf0 = make_uint4(0u, 0u, 0u, 0u);
            pf1 = make_uint4(0u, 0u, 0u, 0u);
            if (lane < n_vec) {
                pf0 = pmx4_ld_safe(w, base_a + (u64(lane) << 4u), w_total);
            }
            if (lane + 32u < n_vec) {
                pf1 = pmx4_ld_safe(w, base_a + (u64(lane + 32u) << 4u), w_total);
            }
        };
        uint4 pf0, pf1;
        u32 rem = 0u, nrem = 0u;
        load_pair(0u, pf0, pf1, rem);
#pragma unroll 1
        for (u32 p = 0u; p < np; p++) {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf0;
            if (lane < 9u) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf1;
            __syncwarp();
            if (p + 1u < np) load_pair(p + 1u, pf0, pf1, nrem);
            float acc0[NR], acc1[NR];
#pragma unroll
            for (u32 r = 0u; r < NR; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < k_blks) {
                    u32 bo0 = rem + bi * 17u, bo1 = bo0 + rb32;
                    float sc0 = pmx4_e8m0(sm8[bo0]), sc1 = pmx4_e8m0(sm8[bo1]);
                    u32 qo0 = bo0 + sub_off, qo1 = bo1 + sub_off;
                    u32 q0 = pmx4_sm_u32(sm, qo0 >> 2u, (qo0 & 3u) << 3u);
                    u32 q1 = pmx4_sm_u32(sm, qo1 >> 2u, (qo1 & 3u) << 3u);
                    float4 w0a, w0b, w1a, w1b;
                    pmx4_decode8_raw(q0, w0a, w0b);
                    pmx4_decode8_raw(q1, w1a, w1b);
                    u32 col_k = ((step * 8u) << 5u) + (lane << 3u);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb;
                        pmx4_ld_x8(&sm_x[r][col_k], xa, xb);
                        acc0[r] = fmaf(sc0, pmx4_dot8(w0a, w0b, xa, xb), acc0[r]);
                        acc1[r] = fmaf(sc1, pmx4_dot8(w1a, w1b, xa, xb), acc1[r]);
                    }
                }
            }
            if (k_blks > 16u && lane < 16u) {
                u32 is_r1 = lane >> 3u;
                u32 bi = 16u + ((lane & 7u) >> 2u);
                if (bi < k_blks) {
                    u32 bo = rem + bi * 17u + (is_r1 ? rb32 : 0u);
                    float sc = pmx4_e8m0(sm8[bo]);
                    u32 qo = bo + 1u + ((lane & 3u) << 2u);
                    u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                    float4 wa, wb;
                    pmx4_decode8_raw(q, wa, wb);
                    u32 col_k = (bi << 5u) + ((lane & 3u) << 3u);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb;
                        pmx4_ld_x8(&sm_x[r][col_k], xa, xb);
                        float d = sc * pmx4_dot8(wa, wb, xa, xb);
                        if (is_r1) acc1[r] += d;
                        else acc0[r] += d;
                    }
                }
            }
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float s0 = pmx4_warp_sum(acc0[r]);
                float s1 = pmx4_warp_sum(acc1[r]);
                if (lane == 0u) {
                    u32 oc = (warp << 4u) + (p << 1u);
                    sm_out[r][oc] = s0 * sm_gw[r];
                    sm_out[r][oc + 1u] = s1 * sm_gw[r];
                }
            }
            rem = nrem;
            __syncwarp();
        }
        return;
    }
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) x_off[r] = u64(order[start + r]) * u64(k);
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        float acc0[NR], acc1[NR];
#pragma unroll
        for (u32 r = 0u; r < NR; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
        u64 row0_off = (w_row_base + u64(p << 1u)) * row_bytes;
        u64 row1_off = row0_off + row_bytes;
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
            u32 nb = min(16u, k_blks - b0);
            u32 rem0, rem1;
            pmx4_stage_blks(sm, w, row0_off + u64(b0) * 17ull, w_total, nb, lane, rem0);
            pmx4_stage_blks(sm + 80u, w, row1_off + u64(b0) * 17ull, w_total, nb, lane, rem1);
            __syncwarp();
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nb) {
                    u32 bo0 = rem0 + bi * 17u, bo1 = 320u + rem1 + bi * 17u;
                    float sc0 = pmx4_e8m0(sm8[bo0]), sc1 = pmx4_e8m0(sm8[bo1]);
                    u32 qo0 = bo0 + sub_off, qo1 = bo1 + sub_off;
                    u32 q0 = pmx4_sm_u32(sm, qo0 >> 2u, (qo0 & 3u) << 3u);
                    u32 q1 = pmx4_sm_u32(sm, qo1 >> 2u, (qo1 & 3u) << 3u);
                    float4 w0a, w0b, w1a, w1b;
                    pmx4_decode8_raw(q0, w0a, w0b);
                    pmx4_decode8_raw(q1, w1a, w1b);
                    u64 col_k = (u64(b0 + step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb;
                        pmx4_ld_x8(x + x_off[r] + col_k, xa, xb);
                        acc0[r] = fmaf(sc0, pmx4_dot8(w0a, w0b, xa, xb), acc0[r]);
                        acc1[r] = fmaf(sc1, pmx4_dot8(w1a, w1b, xa, xb), acc1[r]);
                    }
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float s0 = pmx4_warp_sum(acc0[r]);
            float s1 = pmx4_warp_sum(acc1[r]);
            if (lane == 0u) {
                u32 oc = (warp << 4u) + (p << 1u);
                sm_out[r][oc] = s0 * sm_gw[r];
                sm_out[r][oc + 1u] = s1 * sm_gw[r];
            }
        }
    }
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 1
// Single-CTA expert grouper for BM=4 tiles.
extern "C" __global__ __launch_bounds__(PMX4_SORT_THREADS, PMX4_SORT_BLK) void ds41_pmx4_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 sh[2048];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += PMX4_SORT_THREADS) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        atomicAdd(counts + pmx4_bucket(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += PMX4_SORT_THREADS) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt_b = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
        pmx4_scan2<32u>(c_sc, t_sc, lane);
        if (lane == 31u) { wc_tot[warp] = c_sc; wt_tot[warp] = t_sc; }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u;
            u32 vt = (lane < 8u) ? wt_tot[lane] : 0u;
            pmx4_scan2<8u>(vc, vt, lane);
            if (lane < 8u) { wc_tot[lane] = vc; wt_tot[lane] = vt; }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * tbm;
                u32* d = tiles + 3u * (t_pre + i);
                d[0] = b; d[1] = c_pre + off; d[2] = min(tbm, c - off);
            }
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + PMX4_SORT_THREADS < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        order[atomicAdd(cursor + pmx4_bucket(ids[r], first, count), 1u)] = r;
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 2
// Direct warp-cooperative fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_gu(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* ids, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim) {
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][108];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][108];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 row = blockIdx.y, raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u64 w_row = u64(raw - first) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc_g[1], acc_u[1];
    pmx4_gu_accum<1u>(acc_g, acc_u, sm_g[warp], sm_u[warp], x, x_off, wg, wu, w_row, count, stride,
                      k, lane);
    float g = pmx4_warp_sum(acc_g[0]), u = pmx4_warp_sum(acc_u[0]);
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(g, u, lim));
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 3
// Expert-grouped BM=4 fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_grp(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim) {
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][108];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][108];
    __shared__ __align__(16) float sm_out[4][16];
    __shared__ __align__(8) u64 sm_xoff[4];
    __shared__ u32 sm_rid[4];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col_cta = blockIdx.x << 4u;
    if (col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (lane < 16u && col_cta + lane < n) {
            for (u32 r = warp; r < nr; r += PMX4_WARPS) {
                mma::store_y(out, u64(order[start + r]) * u64(n) + u64(col_cta + lane), 0.0f);
            }
        }
        return;
    }
    if (tid < nr) {
        u32 row = order[start + tid];
        sm_rid[tid] = row;
        sm_xoff[tid] = u64(row / repeat) * u64(k);
    }
    prim::block_sync();
    u32 col0 = col_cta + (warp << 2u);
    u32 nc = (col0 < n) ? min(4u, n - col0) : 0u;
    u64 w_row0 = u64(e) * u64(stride) + u64(offset) + u64(col0);
    if (nr == 1u) {
        pmx4_grp_finish<1u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, w_row0, count,
                            stride, lim, nc, warp, lane);
    } else if (nr == 2u) {
        pmx4_grp_finish<2u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, w_row0, count,
                            stride, lim, nc, warp, lane);
    } else if (nr == 3u) {
        pmx4_grp_finish<3u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, w_row0, count,
                            stride, lim, nc, warp, lane);
    } else {
        pmx4_grp_finish<4u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, w_row0, count,
                            stride, lim, nc, warp, lane);
    }
    prim::block_sync();
    if (warp < nr && lane < 16u && col_cta + lane < n) {
        mma::store_y(out, u64(sm_rid[warp]) * u64(n) + u64(col_cta + lane), sm_out[warp][lane]);
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 4
// Fused MXFP4 down_proj + top-k weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dmix(
    const mma::x_t* x, const u8* w, const u32* ids, const void* gates, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 first, u32 g_bf16) {
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][88];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 tok = blockIdx.y, k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    u32* sm = sm_w[warp];
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    float tot = 0.0f;
    if (k_blks <= 18u) {
        auto find_next = [&](u32 from) -> u32 {
            for (u32 j = from; j < top_k; j++) {
                u32 r = ids[tok * top_k + j];
                if (r >= first && (r - first) < count) return j;
            }
            return top_k;
        };
        u32 ki = find_next(0u);
        if (ki < top_k) {
            u32 p_idx = tok * top_k + ki;
            u64 w_row = u64(ids[p_idx] - first) * u64(stride) + u64(offset) + u64(col);
            u32 rem = 0u, nrem = 0u;
            uint4 cur = pmx4_ld_chunk(w, w_row * row_bytes, w_total, k_blks, lane, rem);
#pragma unroll 1
            while (ki < top_k) {
                if (lane < 21u) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = cur;
                __syncwarp();
                u32 nki = find_next(ki + 1u);
                if (nki < top_k) {
                    u32 np = tok * top_k + nki;
                    u64 nw = u64(ids[np] - first) * u64(stride) + u64(offset) + u64(col);
                    cur = pmx4_ld_chunk(w, nw * row_bytes, w_total, k_blks, lane, nrem);
                }
                float gw = g_bf16
                               ? __uint_as_float(u32(static_cast<const u16*>(gates)[p_idx]) << 16u)
                               : static_cast<const float*>(gates)[p_idx];
                const mma::x_t* xp = x + u64(p_idx) * u64(k);
                float acc = 0.0f;
#pragma unroll
                for (u32 step = 0u; step < 3u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < k_blks) {
                        u32 bo = rem + bi * 17u;
                        float sc = pmx4_e8m0(sm8[bo]);
                        u32 qo = bo + sub_off;
                        u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                        float4 w0, w1, xa, xb;
                        pmx4_decode8_raw(q, w0, w1);
                        pmx4_ld_x8(xp + (u64(step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
                    }
                }
                tot = fmaf(gw, pmx4_warp_sum(acc), tot);
                __syncwarp();
                ki = nki;
                p_idx = tok * top_k + ki;
                rem = nrem;
            }
        }
    } else {
#pragma unroll 1
        for (u32 ki = 0u; ki < top_k; ki++) {
            u32 p_idx = tok * top_k + ki;
            u32 raw = ids[p_idx];
            if (raw < first || (raw - first) >= count) continue;
            float gw = g_bf16 ? __uint_as_float(u32(static_cast<const u16*>(gates)[p_idx]) << 16u)
                              : static_cast<const float*>(gates)[p_idx];
            u64 w_row = u64(raw - first) * u64(stride) + u64(offset) + u64(col);
            u64 row_off = w_row * row_bytes;
            const mma::x_t* xp = x + u64(p_idx) * u64(k);
            float acc = 0.0f;
#pragma unroll 1
            for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
                u32 nb = min(16u, k_blks - b0);
                u32 rem;
                pmx4_stage_blks(sm, w, row_off + u64(b0) * 17ull, w_total, nb, lane, rem);
                __syncwarp();
#pragma unroll
                for (u32 step = 0u; step < 2u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < nb) {
                        u32 bo = rem + bi * 17u;
                        float sc = pmx4_e8m0(sm8[bo]);
                        u32 qo = bo + sub_off;
                        u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                        float4 w0, w1, xa, xb;
                        pmx4_decode8_raw(q, w0, w1);
                        pmx4_ld_x8(xp + (u64(b0 + step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
                    }
                }
                __syncwarp();
            }
            tot = fmaf(gw, pmx4_warp_sum(acc), tot);
        }
    }
    if (lane == 0u) mma::store_y(out, u64(tok) * u64(n) + u64(col), tot);
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 5
// Expert-grouped BM=4 MXFP4 down_proj + weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dgrp(
    const mma::x_t* x, const u8* w, const void* gates, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 max_tiles, u32 g_bf16) {
    if (top_k == 0u) {
        u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
#if defined(Y_BF16)
        u64 total_v4 = (u64(k) * n) >> 3u;
#else
        u64 total_v4 = (u64(k) * n) >> 2u;
#endif
        if (idx < total_v4) reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    __shared__ __align__(16) mma::x_t sm_x[4][576];
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
    __shared__ __align__(16) float sm_out[4][64];
    __shared__ u32 sm_tok[4];
    __shared__ float sm_gw[4];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col_cta = blockIdx.x << 6u;
    if (col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    if (e == count) return;
    u32 start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (tid < nr) {
        u32 p_idx = order[start + tid];
        sm_tok[tid] = p_idx / top_k;
        sm_gw[tid] = g_bf16
                         ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
                         : __ldg(static_cast<const float*>(gates) + p_idx);
    }
    if (k <= 576u) {
        u32 chunks8 = k >> 3u;
        for (u32 idx = tid; idx < nr * chunks8; idx += PMX4_THREADS) {
            u32 r = idx / chunks8, c8 = (idx - r * chunks8) << 3u;
            u32 p_idx = order[start + r];
            pmx4_cp_x8(&sm_x[r][c8], x + u64(p_idx) * u64(k) + c8);
        }
    }
    prim::block_sync();
    u64 w_row_base = u64(e) * u64(stride) + u64(offset) + u64(col_cta + (warp << 4u));
    if (nr == 1u) {
        pmx4_dgrp_finish<1u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, w_row_base,
                             count, stride, col_cta, warp, lane);
    } else if (nr == 2u) {
        pmx4_dgrp_finish<2u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, w_row_base,
                             count, stride, col_cta, warp, lane);
    } else if (nr == 3u) {
        pmx4_dgrp_finish<3u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, w_row_base,
                             count, stride, col_cta, warp, lane);
    } else {
        pmx4_dgrp_finish<4u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, w_row_base,
                             count, stride, col_cta, warp, lane);
    }
    prim::block_sync();
    if (warp < nr) {
        u64 base = u64(sm_tok[warp]) * u64(n) + u64(col_cta);
#if defined(Y_BF16)
        if (col_cta + (lane << 1u) < n) {
            pmx4_add2(out, base + u64(lane << 1u), sm_out[warp][lane << 1u],
                      sm_out[warp][(lane << 1u) + 1u]);
        }
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        u32 c4 = lane << 2u;
        if (lane < 16u && col_cta + c4 < n) {
            float4 v = *reinterpret_cast<const float4*>(&sm_out[warp][c4]);
            float* p = reinterpret_cast<float*>(out) + base + u64(c4);
            asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
#else
        for (u32 c = lane; c < 64u && col_cta + c < n; c += 32u) {
            float* p = reinterpret_cast<float*>(out) + base + u64(c);
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(sm_out[warp][c]) : "memory");
        }
#endif
#endif
    }
}
#endif

#endif
