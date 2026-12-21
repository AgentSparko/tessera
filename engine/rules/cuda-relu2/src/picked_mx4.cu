// Fused MXFP4 gate+up+SwiGLU and down+mix decode kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "picked_mx4_tc.cuh"
#include "picked_mx4_planar.cuh"

#if defined(TESSERA_CUDA)

constexpr u32 PMX4_SORT_THREADS = 256u;
constexpr u32 PMX4_SORT_BLK = 2u;
#if defined(PMX4_BLK)
#define PMX4_BLK_SET 1
#else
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

static __device__ __forceinline__ void pmx4_ld_pair(
    const u8* w, u64 off, u32 rb32, u64 w_total, u32 lane, uint4& pf0, uint4& pf1, u32& rem) {
    rem = static_cast<u32>(off & 15ull);
    u64 base_a = off - u64(rem);
    u32 n_vec = (rem + (rb32 << 1u) + 15u) >> 4u;
    pf0 = make_uint4(0u, 0u, 0u, 0u);
    pf1 = make_uint4(0u, 0u, 0u, 0u);
    if (lane < n_vec) pf0 = pmx4_ld_w4(w, base_a + (u64(lane) << 4u), w_total);
    if (lane + 32u < n_vec) pf1 = pmx4_ld_w4(w, base_a + (u64(lane + 32u) << 4u), w_total);
}

#if defined(PMX4_K32) && PMX4_K32 == 1
static __device__ __forceinline__ void pmx4_ld32(
    const u8* wg, const u8* wu, u64 off, u32 lane, uint4& pg, uint4& pu, u32& pt) {
    pg = pmx4_ld4(wg + off + (u64(lane) << 4u));
    pu = pmx4_ld4(wu + off + (u64(lane) << 4u));
    pt = 0u;
    if (lane < 16u) {
        const u8* tp = (lane < 8u) ? (wg + off) : (wu + off);
        pt = pmx4_ld1(tp + 512ull + (u64(lane & 7u) << 2u));
    }
}

static __device__ __forceinline__ void pmx4_st32(
    u32* sm_g, u32* sm_u, u32 lane, uint4 pg, uint4 pu, u32 pt) {
    *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg;
    *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
    if (lane < 8u) sm_g[128u + lane] = pt;
    else if (lane < 16u) sm_u[120u + lane] = pt;
}
#endif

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

static __device__ __forceinline__ float pmx4_ld_gate(const void* gates, u32 p_idx, u32 g_bf16) {
    return g_bf16 ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
                  : __ldg(static_cast<const float*>(gates) + p_idx);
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

template <u32 NR, u32 STEPS, bool ALIGNED = false, bool UNROLL = true, typename LoadXFn>
static __device__ __forceinline__ void pmx4_dual_steps(
    float acc0[NR], float acc1[NR], const u32* sm0, const u32* sm1,
    u32 base0, u32 base1, u32 b0, u32 nb, u32 lane, LoadXFn&& load_x) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* s8_0 = reinterpret_cast<const u8*>(sm0);
    const u8* s8_1 = reinterpret_cast<const u8*>(sm1);
    u32 aligned_sh = ((lb + 1u) & 3u) << 3u;
    if constexpr (ALIGNED) {
        (void)base0;
        (void)base1;
        (void)nb;
    }
    auto run_step = [&](u32 step) {
        u32 bi = step * 8u + lb;
        if constexpr (!ALIGNED) {
            if (bi >= nb) return;
        }
        u32 o0 = ALIGNED ? (bi * 17u) : (base0 + bi * 17u);
        u32 o1 = ALIGNED ? o0 : (base1 + bi * 17u);
        float sc0 = pmx4_e8m0(s8_0[o0]), sc1 = pmx4_e8m0(s8_1[o1]);
        u32 qo0 = o0 + sub_off, qo1 = o1 + sub_off;
        u32 q0 = pmx4_sm_u32(sm0, qo0 >> 2u, ALIGNED ? aligned_sh : ((qo0 & 3u) << 3u));
        u32 q1 = pmx4_sm_u32(sm1, qo1 >> 2u, ALIGNED ? aligned_sh : ((qo1 & 3u) << 3u));
        u32 col = ((b0 + step * 8u) << 5u) + (lane << 3u);
        float4 w0, w1;
        if constexpr (NR == 1u) {
            float4 xa, xb;
            load_x(0u, col, xa, xb);
            pmx4_decode8_raw(q0, w0, w1);
            acc0[0] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[0]);
            pmx4_decode8_raw(q1, w0, w1);
            acc1[0] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[0]);
        } else {
            pmx4_decode8_raw(q0, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                load_x(r, col, xa, xb);
                acc0[r] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[r]);
            }
            pmx4_decode8_raw(q1, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                load_x(r, col, xa, xb);
                acc1[r] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[r]);
            }
        }
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 step = 0u; step < STEPS; step++) run_step(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < STEPS; step++) run_step(step);
    }
}

struct Pmx4GuPrefetch {
    uint4 pg, pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    u32 pt;
#else
    u32 rg, ru;
#endif
};

static __device__ __forceinline__ void pmx4_gu_prefetch(
    const u8* wg, const u8* wu, u64 off, u64 w_total, u32 k_blks, u32 lane, Pmx4GuPrefetch& pf) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)w_total;
    (void)k_blks;
    pmx4_ld32(wg, wu, off, lane, pf.pg, pf.pu, pf.pt);
#else
    u32 nb0 = min(24u, k_blks);
    pf.pg = pmx4_ld_chunk(wg, off, w_total, nb0, lane, pf.rg);
    pf.pu = pmx4_ld_chunk(wu, off, w_total, nb0, lane, pf.ru);
#endif
}

template <u32 NR, bool GROUPED>
static __device__ __forceinline__ void pmx4_gu_row(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64* x_off, const u8* wg, const u8* wu, u64 row_off, u64 next_off, bool has_next_row,
    u64 w_total, u32 k_blks, u32 lane, Pmx4GuPrefetch& pf) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    auto load_x = [&](u32 r, u64 col, float4& xa, float4& xb) {
        pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
    };
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)w_total;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        pmx4_st32(sm_g, sm_u, lane, pf.pg, pf.pu, pf.pt);
        __syncwarp();
        if (b0 + 32u < k_blks) {
            pmx4_ld32(wg, wu, row_off + u64(b0 + 32u) * 17ull, lane, pf.pg, pf.pu, pf.pt);
        } else if (has_next_row) {
            pmx4_ld32(wg, wu, next_off, lane, pf.pg, pf.pu, pf.pt);
        }
        pmx4_dual_steps<NR, 4u, true, (!GROUPED || NR == 1u)>(
            acc_g, acc_u, sm_g, sm_u, 0u, 0u, b0, 32u, lane, load_x);
        __syncwarp();
    }
#else
    u32 nb0 = min(24u, k_blks), nrg = 0u, nru = 0u;
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 24u) {
        u32 nb = min(24u, k_blks - b0);
        if (lane < 27u) {
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pf.pg;
            *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pf.pu;
        }
        __syncwarp();
        if (b0 + 24u < k_blks) {
            u32 nnb = min(24u, k_blks - (b0 + 24u));
            u64 noff = row_off + u64(b0 + 24u) * 17ull;
            pf.pg = pmx4_ld_chunk(wg, noff, w_total, nnb, lane, nrg);
            pf.pu = pmx4_ld_chunk(wu, noff, w_total, nnb, lane, nru);
        } else if (has_next_row) {
            pf.pg = pmx4_ld_chunk(wg, next_off, w_total, nb0, lane, nrg);
            pf.pu = pmx4_ld_chunk(wu, next_off, w_total, nb0, lane, nru);
        }
        pmx4_dual_steps<NR, 3u, false, !GROUPED>(
            acc_g, acc_u, sm_g, sm_u, pf.rg, pf.ru, b0, nb, lane, load_x);
        pf.rg = nrg;
        pf.ru = nru;
        __syncwarp();
    }
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64 x_off[NR], const u8* wg, const u8* wu, u32 e, u32 row, u32 count, u32 stride, u32 k,
    u32 lane) {
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_gu_accum_planar<NR>(acc_g, acc_u, sm_g, sm_u, x, x_off, wg, wu, e, row, stride, k, lane);
#else
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = (u64(e) * u64(stride) + u64(row)) * row_bytes;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    Pmx4GuPrefetch pf{};
    pmx4_gu_prefetch(wg, wu, row_off, w_total, k_blks, lane, pf);
    pmx4_gu_row<NR, false>(acc_g, acc_u, sm_g, sm_u, x, x_off, wg, wu, row_off, 0ull, false,
                           w_total, k_blks, lane, pf);
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x,
    const u8* wg, const u8* wu, u32 k, u32 e, u32 row0, u32 count, u32 stride, float lim, u32 nc,
    u32 warp, u32 lane) {
    if (nc == 0u) return;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_grp_finish_planar<NR>(sm_g, sm_u, sm_out, sm_xoff, x, wg, wu, k, e, row0, stride, lim, nc,
                               warp, lane);
#else
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_row0 = u64(e) * u64(stride) + u64(row0);
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    Pmx4GuPrefetch pf{};
    pmx4_gu_prefetch(wg, wu, w_row0 * row_bytes, w_total, k_blks, lane, pf);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        u64 row_off = (w_row0 + u64(c)) * row_bytes;
        pmx4_gu_row<NR, true>(acc_g, acc_u, sm_g, sm_u, x, sm_xoff, wg, wu, row_off,
                              row_off + row_bytes, c + 1u < nc, w_total, k_blks, lane, pf);
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]);
            float u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_finish(
    u32* sm, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw, const mma::x_t* x,
    const u8* w, const u32* order, u32 start, u32 n, u32 k, u32 e, u32 row0, u32 count, u32 stride,
    u32 col_cta, u32 warp, u32 lane) {
    u32 col0 = col_cta + (warp << 4u);
    if (col0 >= n) return;
    u32 np = min(8u, (n - col0) >> 1u);
    u32 k_blks = k >> 5u;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    (void)x;
    (void)order;
    (void)start;
    (void)count;
    pmx4_dgrp_planar<NR>(sm, sm_x, sm_out, sm_gw, w, e, row0, stride, k_blks, np, warp, lane);
    return;
#else
    u64 w_row_base = u64(e) * u64(stride) + u64(row0);
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
#if defined(PMX4_K18) && PMX4_K18 == 1
    (void)x;
    (void)order;
    (void)start;
    {
#else
    if (k_blks <= 18u) {
#endif
        u32 rb32 = static_cast<u32>(row_bytes);
        uint4 pf0, pf1;
        u32 rem = 0u, nrem = 0u;
        pmx4_ld_pair(w, w_row_base * row_bytes, rb32, w_total, lane, pf0, pf1, rem);
#pragma unroll 1
        for (u32 p = 0u; p < np; p++) {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf0;
            if (lane < 9u) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf1;
            __syncwarp();
            if (p + 1u < np) {
                pmx4_ld_pair(
                    w, (w_row_base + u64((p + 1u) << 1u)) * row_bytes, rb32, w_total, lane,
                    pf0, pf1, nrem);
            }
            float acc0[NR], acc1[NR];
#pragma unroll
            for (u32 r = 0u; r < NR; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
            pmx4_dual_steps<NR, 2u, false, (NR == 1u)>(
                acc0, acc1, sm, sm, rem, rem + rb32, 0u, k_blks, lane,
                [&](u32 r, u64 col, float4& xa, float4& xb) {
                    pmx4_ld_x8(&sm_x[r][static_cast<u32>(col)], xa, xb);
                });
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
#if !defined(PMX4_K18) || PMX4_K18 == 0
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
            pmx4_dual_steps<NR, 2u>(
                acc0, acc1, sm, sm, rem0, 320u + rem1, b0, nb, lane,
                [&](u32 r, u64 col, float4& xa, float4& xb) {
                    pmx4_ld_x8(x + x_off[r] + col, xa, xb);
                });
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
#endif
#endif
}

struct Pmx4GroupBuf {
    u32* tiles;
    u32* order;
    u32* counts;
    u32* cursor;
    u32 buckets;
};

static __device__ __forceinline__ Pmx4GroupBuf pmx4_group_buf(
    u32* meta, u32* sh, u32 rows, u32 count, u32 bm) {
    u32 buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    bool in_smem = buckets <= 1024u;
    u32* counts = in_smem ? sh : (order + rows);
    u32* cursor = in_smem ? (sh + buckets) : (counts + buckets);
    return {tiles, order, counts, cursor, buckets};
}

static __device__ __forceinline__ void pmx4_block_scan(
    u32 c, u32 nt, u32* wc, u32* wt, u32 warp, u32 lane, u32& c_excl, u32& t_excl) {
    u32 c_sc = c, t_sc = nt;
    pmx4_scan2<32u>(c_sc, t_sc, lane);
    if (lane == 31u) { wc[warp] = c_sc; wt[warp] = t_sc; }
    prim::block_sync();
    if (warp == 0u) {
        u32 vc = (lane < 8u) ? wc[lane] : 0u;
        u32 vt = (lane < 8u) ? wt[lane] : 0u;
        pmx4_scan2<8u>(vc, vt, lane);
        if (lane < 8u) { wc[lane] = vc; wt[lane] = vt; }
    }
    prim::block_sync();
    c_excl = c_sc - c + (warp > 0u ? wc[warp - 1u] : 0u);
    t_excl = t_sc - nt + (warp > 0u ? wt[warp - 1u] : 0u);
}

static __device__ __forceinline__ void pmx4_emit_tiles(
    u32* tiles, u32 b, u32 c, u32 tbm, u32 nt, u32 c_pre, u32 t_pre) {
    for (u32 i = 0u; i < nt; i++) {
        u32 off = i * tbm;
        u32* d = tiles + 3u * (t_pre + i);
        d[0] = b;
        d[1] = c_pre + off;
        d[2] = min(tbm, c - off);
    }
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 1
// Single-CTA expert grouper for BM=4 tiles.
extern "C" __global__ __launch_bounds__(PMX4_SORT_THREADS, PMX4_SORT_BLK) void ds41_pmx4_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    TESSERA_PDL();
    __shared__ u32 sh[2048];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    Pmx4GroupBuf buf = pmx4_group_buf(meta, sh, rows, count, bm);
    for (u32 b = tid; b < buf.buckets; b += PMX4_SORT_THREADS) buf.counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        atomicAdd(buf.counts + pmx4_bucket(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buf.buckets; base += PMX4_SORT_THREADS) {
        u32 b = base + tid;
        u32 c = (b < buf.buckets) ? buf.counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_ex, t_ex;
        pmx4_block_scan(c, nt, wc_tot, wt_tot, warp, lane, c_ex, t_ex);
        if (b < buf.buckets) {
            u32 c_pre = c_carry + c_ex;
            buf.cursor[b] = c_pre;
            pmx4_emit_tiles(buf.tiles, b, c, tbm, nt, c_pre, t_carry + t_ex);
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + PMX4_SORT_THREADS < buf.buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        buf.order[atomicAdd(buf.cursor + pmx4_bucket(ids[r], first, count), 1u)] = r;
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 2
// Direct warp-cooperative fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_gu(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* ids, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][136];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][136];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 row = blockIdx.y, raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc_g[1], acc_u[1];
    pmx4_gu_accum<1u>(acc_g, acc_u, sm_g[warp], sm_u[warp], x, x_off, wg, wu, raw - first,
                      offset + col, count, stride, k, lane);
    float g = pmx4_warp_sum(acc_g[0]), u = pmx4_warp_sum(acc_u[0]);
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(g, u, lim));
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 3
// Expert-grouped BM=4 fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_grp(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][136];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][136];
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
    u32 row0 = offset + col0;
    if (nr == 1u) {
        pmx4_grp_finish<1u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, e, row0, count,
                            stride, lim, nc, warp, lane);
    } else if (nr == 2u) {
        pmx4_grp_finish<2u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, e, row0, count,
                            stride, lim, nc, warp, lane);
    } else if (nr == 3u) {
        pmx4_grp_finish<3u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, e, row0, count,
                            stride, lim, nc, warp, lane);
    } else {
        pmx4_grp_finish<4u>(sm_g[warp], sm_u[warp], sm_out, sm_xoff, x, wg, wu, k, e, row0, count,
                            stride, lim, nc, warp, lane);
    }
    prim::block_sync();
    if (warp < nr && lane < 16u && col_cta + lane < n) {
        mma::store_y(out, u64(sm_rid[warp]) * u64(n) + u64(col_cta + lane), sm_out[warp][lane]);
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 4
static __device__ __forceinline__ float pmx4_dmix_blk(
    const u32* sm, const u8* sm8, u32 bo, u32 sub_off, float4 xa, float4 xb) {
    float sc = pmx4_e8m0(sm8[bo]);
    u32 qo = bo + sub_off;
    float4 w0, w1;
    pmx4_decode8_raw(pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u), w0, w1);
    return sc * pmx4_dot8(w0, w1, xa, xb);
}

// Fused MXFP4 down_proj + top-k weighted mix, 2 rows/warp.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dmix(
    const mma::x_t* x, const u8* w, const u32* ids, const void* gates, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 first, u32 g_bf16) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col0 = (blockIdx.x << 3u) + (warp << 1u);
    if (col0 >= n) return;
    bool has_r1 = (col0 + 1u) < n;
    u32 tok = blockIdx.y;
    u32* sm = sm_w[warp];
    float tot0 = 0.0f, tot1 = 0.0f;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    pmx4_dmix_planar(sm, x, w, ids, gates, tok, k, count, stride, offset + col0, top_k, first,
                     g_bf16, lane, tot0, tot1);
#else
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    auto find_next = [&](u32 from) -> u32 {
        for (u32 j = from; j < top_k; j++) {
            u32 r = __ldg(ids + tok * top_k + j);
            if (r >= first && (r - first) < count) return j;
        }
        return top_k;
    };
#if defined(PMX4_K18) && PMX4_K18 == 1
    {
#else
    if (k_blks <= 18u && has_r1) {
#endif
        u32 rb32 = static_cast<u32>(row_bytes);
        auto row_off = [&](u32 p_idx) -> u64 {
            return (u64(__ldg(ids + p_idx) - first) * u64(stride) + u64(offset) + u64(col0))
                * row_bytes;
        };
        u32 ki = find_next(0u);
        if (ki < top_k) {
            u32 p_idx = tok * top_k + ki, rem = 0u, nrem = 0u;
            uint4 pf0, pf1;
            pmx4_ld_pair(w, row_off(p_idx), rb32, w_total, lane, pf0, pf1, rem);
#pragma unroll 1
            while (ki < top_k) {
                *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf0;
                if (lane < 9u) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf1;
                __syncwarp();
                u32 nki = find_next(ki + 1u);
                if (nki < top_k) {
                    pmx4_ld_pair(w, row_off(tok * top_k + nki), rb32, w_total, lane, pf0, pf1, nrem);
                }
                float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
                const mma::x_t* xp = x + u64(p_idx) * u64(k);
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (u32 step = 0u; step < 2u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < k_blks) {
                        u32 bo0 = rem + bi * 17u;
                        float4 xa, xb;
                        pmx4_ldg_x8(xp + (u64(step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc0 += pmx4_dmix_blk(sm, sm8, bo0, sub_off, xa, xb);
                        acc1 += pmx4_dmix_blk(sm, sm8, bo0 + rb32, sub_off, xa, xb);
                    }
                }
                if (k_blks > 16u && lane < 16u) {
                    u32 is_r1 = lane >> 3u;
                    u32 bi = 16u + ((lane & 7u) >> 2u);
                    if (bi < k_blks) {
                        u32 bo = rem + bi * 17u + (is_r1 ? rb32 : 0u);
                        float4 xa, xb;
                        pmx4_ldg_x8(xp + (u64(bi) << 5u) + u64((lane & 3u) << 3u), xa, xb);
                        float d = pmx4_dmix_blk(sm, sm8, bo, sub_off, xa, xb);
                        if (is_r1) acc1 += d;
                        else acc0 += d;
                    }
                }
                tot0 = fmaf(gw, acc0, tot0);
                tot1 = fmaf(gw, acc1, tot1);
                __syncwarp();
                ki = nki;
                p_idx = tok * top_k + ki;
                rem = nrem;
            }
        }
    }
#if !defined(PMX4_K18) || PMX4_K18 == 0
    else {
        u32 n_rows = has_r1 ? 2u : 1u;
#pragma unroll 1
        for (u32 ki = find_next(0u); ki < top_k; ki = find_next(ki + 1u)) {
            u32 p_idx = tok * top_k + ki;
            float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
            u64 base_row = u64(__ldg(ids + p_idx) - first) * u64(stride) + u64(offset) + u64(col0);
            const mma::x_t* xp = x + u64(p_idx) * u64(k);
#pragma unroll 1
            for (u32 ri = 0u; ri < n_rows; ri++) {
                u64 roff = (base_row + u64(ri)) * row_bytes;
                float acc = 0.0f;
#pragma unroll 1
                for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
                    u32 nb = min(16u, k_blks - b0), rem = 0u;
                    pmx4_stage_blks(sm, w, roff + u64(b0) * 17ull, w_total, nb, lane, rem);
                    __syncwarp();
#pragma unroll
                    for (u32 step = 0u; step < 2u; step++) {
                        u32 bi = step * 8u + lb;
                        if (bi < nb) {
                            float4 xa, xb;
                            pmx4_ldg_x8(xp + (u64(b0 + step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                            acc += pmx4_dmix_blk(sm, sm8, rem + bi * 17u, sub_off, xa, xb);
                        }
                    }
                    __syncwarp();
                }
                if (ri == 0u) tot0 = fmaf(gw, acc, tot0);
                else tot1 = fmaf(gw, acc, tot1);
            }
        }
    }
#endif
#endif
    tot0 = pmx4_warp_sum(tot0);
    tot1 = pmx4_warp_sum(tot1);
    if (lane == 0u) {
        mma::store_y(out, u64(tok) * u64(n) + u64(col0), tot0);
        if (has_r1) mma::store_y(out, u64(tok) * u64(n) + u64(col0) + 1ull, tot1);
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 5
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && defined(PMX4_DGRP_BN128) && PMX4_DGRP_BN128 == 1
#define PMX4_DGRP_WIDE 1
constexpr u32 PMX4_DGRP_THREADS = 256u;
#if defined(PMX4_BLK_SET)
constexpr u32 PMX4_DGRP_BLK = PMX4_BLK;
#else
constexpr u32 PMX4_DGRP_BLK = 2u;
#endif
#else
#define PMX4_DGRP_WIDE 0
constexpr u32 PMX4_DGRP_THREADS = PMX4_THREADS;
constexpr u32 PMX4_DGRP_BLK = PMX4_BLK;
#endif
// Expert-grouped BM=4 MXFP4 down_proj + weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_DGRP_THREADS, PMX4_DGRP_BLK) void ds41_pmx4_dgrp(
    const mma::x_t* x, const u8* w, const void* gates, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 max_tiles, u32 g_bf16) {
    TESSERA_PDL();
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
#if PMX4_DGRP_WIDE
    __shared__ __align__(16) u32 sm_q[8][16 * 18 * 4];
    __shared__ __align__(16) u8 sm_s[8][16 * 18];
#else
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
    __shared__ __align__(16) float sm_out[4][64];
#endif
    __shared__ u32 sm_tok[4];
    __shared__ float sm_gw[4];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col_cta = blockIdx.x << (PMX4_DGRP_WIDE ? 7u : 6u);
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
        for (u32 idx = tid; idx < nr * chunks8; idx += PMX4_DGRP_THREADS) {
            u32 r = idx / chunks8, c8 = (idx - r * chunks8) << 3u;
            u32 p_idx = order[start + r];
            pmx4_cp_x8(&sm_x[r][c8], x + u64(p_idx) * u64(k) + c8);
        }
    }
    prim::block_sync();
#if PMX4_DGRP_WIDE
    u32 col_w = col_cta + (warp << 4u), k_blks = k >> 5u, row0 = offset + col_w;
    if (nr == 1u) {
        pmx4_dgrp_bn128<1u>(sm_q[warp], sm_s[warp], sm_x, sm_tok, sm_gw, w, out, n, k_blks, e, row0,
                            stride, col_w, lane);
    } else if (nr == 2u) {
        pmx4_dgrp_bn128<2u>(sm_q[warp], sm_s[warp], sm_x, sm_tok, sm_gw, w, out, n, k_blks, e, row0,
                            stride, col_w, lane);
    } else if (nr == 3u) {
        pmx4_dgrp_bn128<3u>(sm_q[warp], sm_s[warp], sm_x, sm_tok, sm_gw, w, out, n, k_blks, e, row0,
                            stride, col_w, lane);
    } else {
        pmx4_dgrp_bn128<4u>(sm_q[warp], sm_s[warp], sm_x, sm_tok, sm_gw, w, out, n, k_blks, e, row0,
                            stride, col_w, lane);
    }
#else
    u32 row0 = offset + col_cta + (warp << 4u);
    if (nr == 1u) {
        pmx4_dgrp_finish<1u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, e, row0,
                             count, stride, col_cta, warp, lane);
    } else if (nr == 2u) {
        pmx4_dgrp_finish<2u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, e, row0,
                             count, stride, col_cta, warp, lane);
    } else if (nr == 3u) {
        pmx4_dgrp_finish<3u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, e, row0,
                             count, stride, col_cta, warp, lane);
    } else {
        pmx4_dgrp_finish<4u>(sm_w[warp], sm_x, sm_out, sm_gw, x, w, order, start, n, k, e, row0,
                             count, stride, col_cta, warp, lane);
    }
    prim::block_sync();
    if (warp < nr) {
        pmx4_add64(out, u64(sm_tok[warp]) * u64(n) + u64(col_cta), sm_out[warp], n - col_cta, lane);
    }
#endif
}
#endif

#endif
