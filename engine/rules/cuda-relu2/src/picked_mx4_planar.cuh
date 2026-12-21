// Per-expert planar MXFP4 decode helpers for Pmx4Gu.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1

namespace {
static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1);
static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb);
static __device__ __forceinline__ float pmx4_warp_sum(float v);
}

static __device__ __forceinline__ uint4 pmx4_planar_ld_q(const u8* q_row, u32 b) {
    const u8* p = q_row + (u64(b) << 4u);
#if defined(PMX4_ALIGN16) && PMX4_ALIGN16 == 1
    return pmx4_ld4(p);
#else
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
    u32 d0 = u32(p[0]) | (u32(p[1]) << 8u) | (u32(p[2]) << 16u) | (u32(p[3]) << 24u);
    u32 d1 = u32(p[4]) | (u32(p[5]) << 8u) | (u32(p[6]) << 16u) | (u32(p[7]) << 24u);
    u32 d2 = u32(p[8]) | (u32(p[9]) << 8u) | (u32(p[10]) << 16u) | (u32(p[11]) << 24u);
    u32 d3 = u32(p[12]) | (u32(p[13]) << 8u) | (u32(p[14]) << 16u) | (u32(p[15]) << 24u);
    return make_uint4(d0, d1, d2, d3);
#endif
}

struct Pmx4PlanarPf {
    uint4 pg, pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    u32 pt;
#else
    u8 sg, su;
#endif
};

static __device__ __forceinline__ void pmx4_planar_prefetch(
    const u8* qg, const u8* qu, const u8* sg, const u8* su, u32 b0, u32 k_blks, u32 lane,
    Pmx4PlanarPf& pf) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)k_blks;
    pf.pg = pmx4_ld4(qg + (u64(b0 + lane) << 4u));
    pf.pu = pmx4_ld4(qu + (u64(b0 + lane) << 4u));
    pf.pt = 0u;
    if (lane < 16u) {
        const u8* sp = (lane < 8u) ? sg : su;
        pf.pt = pmx4_ld1(sp + u64(b0) + (u64(lane & 7u) << 2u));
    }
#else
    u32 b = b0 + lane;
    if (b < k_blks) {
        pf.pg = pmx4_planar_ld_q(qg, b);
        pf.pu = pmx4_planar_ld_q(qu, b);
        pf.sg = __ldg(sg + b);
        pf.su = __ldg(su + b);
    } else {
        pf.pg = make_uint4(0u, 0u, 0u, 0u);
        pf.pu = make_uint4(0u, 0u, 0u, 0u);
        pf.sg = 0x7Fu;
        pf.su = 0x7Fu;
    }
#endif
}

static __device__ __forceinline__ void pmx4_planar_stage(
    u32* sm_g, u32* sm_u, u32 lane, const Pmx4PlanarPf& pf) {
    *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pf.pg;
    *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pf.pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    if (lane < 8u) sm_g[128u + lane] = pf.pt;
    else if (lane < 16u) sm_u[120u + lane] = pf.pt;
#else
    reinterpret_cast<u8*>(sm_g + 128u)[lane] = pf.sg;
    reinterpret_cast<u8*>(sm_u + 128u)[lane] = pf.su;
#endif
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_accum_pair(
    float acc0[NR], float acc1[NR], u32 q0, u32 q1, float sc0, float sc1, u32 col,
    LoadXFn&& load_x) {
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
}

template <u32 NR, bool ALIGNED, bool UNROLL>
static __device__ __forceinline__ void pmx4_planar_steps(
    float acc_g[NR], float acc_u[NR], const u32* sm_g, const u32* sm_u, const mma::x_t* x,
    const u64* x_off, u32 b0, u32 nb, u32 lane) {
    const u8* s8_g = reinterpret_cast<const u8*>(sm_g + 128u);
    const u8* s8_u = reinterpret_cast<const u8*>(sm_u + 128u);
    u32 lb = lane >> 2u;
    if constexpr (ALIGNED) (void)nb;
    auto run_step = [&](u32 step) {
        u32 bi = (step << 3u) + lb;
        if constexpr (!ALIGNED) {
            if (bi >= nb) return;
        }
        float sc_g = pmx4_e8m0(s8_g[bi]), sc_u = pmx4_e8m0(s8_u[bi]);
        u32 q0 = sm_g[(step << 5u) + lane], q1 = sm_u[(step << 5u) + lane];
        u32 col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
        pmx4_planar_accum_pair<NR>(
            acc_g, acc_u, q0, q1, sc_g, sc_u, col, [&](u32 r, u32 c, float4& xa, float4& xb) {
                pmx4_ldg_x8(x + x_off[r] + c, xa, xb);
            });
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) run_step(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < 4u; step++) run_step(step);
    }
}

template <u32 NR, bool GROUPED>
static __device__ __forceinline__ void pmx4_planar_row(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64* x_off,
    const u8* qg, const u8* qu, const u8* sg, const u8* su, u64 q_rb, u64 s_rb, bool has_next,
    u32 k_blks, u32 lane, Pmx4PlanarPf& pf) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }
#if defined(PMX4_K32) && PMX4_K32 == 1
    constexpr bool ALIGNED = true;
#else
    constexpr bool ALIGNED = false;
#endif
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        pmx4_planar_stage(sm_g, sm_u, lane, pf);
        __syncwarp();
        if (b0 + 32u < k_blks) {
            pmx4_planar_prefetch(qg, qu, sg, su, b0 + 32u, k_blks, lane, pf);
        } else if (has_next) {
            pmx4_planar_prefetch(qg + q_rb, qu + q_rb, sg + s_rb, su + s_rb, 0u, k_blks, lane, pf);
        }
        u32 nb = ALIGNED ? 32u : min(32u, k_blks - b0);
        pmx4_planar_steps<NR, ALIGNED, (!GROUPED || NR == 1u)>(
            acc_g, acc_u, sm_g, sm_u, x, x_off, b0, nb, lane);
        __syncwarp();
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum_planar(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64 x_off[NR],
    const u8* wg, const u8* wu, u32 e, u32 row, u32 stride, u32 k, u32 lane) {
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qg = wg + exp_off + u64(row) * q_rb;
    const u8* sg = wg + exp_off + q_exp + u64(row) * s_rb;
    const u8* qu = wu + exp_off + u64(row) * q_rb;
    const u8* su = wu + exp_off + q_exp + u64(row) * s_rb;
    Pmx4PlanarPf pf{};
    pmx4_planar_prefetch(qg, qu, sg, su, 0u, k_blks, lane, pf);
    pmx4_planar_row<NR, false>(acc_g, acc_u, sm_g, sm_u, x, x_off, qg, qu, sg, su, q_rb, s_rb,
                               false, k_blks, lane, pf);
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish_planar(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x, const u8* wg,
    const u8* wu, u32 k, u32 e, u32 row0, u32 stride, float lim, u32 nc, u32 warp, u32 lane) {
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qg = wg + exp_off + u64(row0) * q_rb;
    const u8* sg = wg + exp_off + q_exp + u64(row0) * s_rb;
    const u8* qu = wu + exp_off + u64(row0) * q_rb;
    const u8* su = wu + exp_off + q_exp + u64(row0) * s_rb;
    Pmx4PlanarPf pf{};
    pmx4_planar_prefetch(qg, qu, sg, su, 0u, k_blks, lane, pf);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        pmx4_planar_row<NR, true>(acc_g, acc_u, sm_g, sm_u, x, sm_xoff, qg, qu, sg, su, q_rb, s_rb,
                                  c + 1u < nc, k_blks, lane, pf);
        qg += q_rb;
        qu += q_rb;
        sg += s_rb;
        su += s_rb;
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]);
            float u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
}

struct Pmx4PairPf {
    uint4 q0, q1;
    u32 sc;
};

static __device__ __forceinline__ void pmx4_planar_ld_pair(
    const u8* q_ptr, const u8* s_ptr, u32 k_blks, u32 lane, Pmx4PairPf& pf) {
    u32 n_q = k_blks << 1u, n_s = k_blks >> 1u;
    pf.q0 = (lane < n_q) ? pmx4_ld4(q_ptr + (u64(lane) << 4u)) : make_uint4(0u, 0u, 0u, 0u);
    pf.q1 = (lane + 32u < n_q) ? pmx4_ld4(q_ptr + (u64(lane + 32u) << 4u))
                               : make_uint4(0u, 0u, 0u, 0u);
    pf.sc = (lane < n_s) ? pmx4_ld1(s_ptr + (u64(lane) << 2u)) : 0u;
}

static __device__ __forceinline__ void pmx4_planar_st_pair(
    u32* sm, u32 k_blks, u32 lane, const Pmx4PairPf& pf) {
    *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf.q0;
    if (lane + 32u < (k_blks << 1u)) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf.q1;
    if (lane < (k_blks >> 1u)) sm[144u + lane] = pf.sc;
}

template <u32 NR, bool UNROLL, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_dot_pair(
    float acc0[NR], float acc1[NR], const u32* sm, u32 k_blks, u32 lane, LoadXFn&& load_x) {
    const u8* s8 = reinterpret_cast<const u8*>(sm + 144u);
    u32 lb = lane >> 2u, q_str = k_blks << 2u;
    auto run = [&](u32 step) {
        u32 bi = (step << 3u) + lb;
        if (bi >= k_blks) return;
        float sc0 = pmx4_e8m0(s8[bi]), sc1 = pmx4_e8m0(s8[k_blks + bi]);
        u32 qi = (step << 5u) + lane, col = (step << 8u) + (lane << 3u);
        u32 q0 = sm[qi], q1 = sm[q_str + qi];
        pmx4_planar_accum_pair<NR>(acc0, acc1, q0, q1, sc0, sc1, col, load_x);
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 step = 0u; step < 2u; step++) run(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) run(step);
    }
    if (k_blks > 16u && lane < 16u) {
        u32 is_r1 = lane >> 3u, bi = 16u + ((lane & 7u) >> 2u), sub = lane & 3u;
        float sc = pmx4_e8m0(s8[(is_r1 ? k_blks : 0u) + bi]);
        u32 q = sm[(is_r1 ? q_str : 0u) + (bi << 2u) + sub];
        float4 wa, wb;
        pmx4_decode8_raw(q, wa, wb);
        u32 col = (bi << 5u) + (sub << 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            load_x(r, col, xa, xb);
            float d = sc * pmx4_dot8(wa, wb, xa, xb);
            if (is_r1) acc1[r] += d;
            else acc0[r] += d;
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_planar(
    u32* sm, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw, const u8* w,
    u32 e, u32 row0, u32 stride, u32 k_blks, u32 np, u32 warp, u32 lane) {
    if (np == 0u) return;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qp = w + exp_off + u64(row0) * q_rb;
    const u8* sp = w + exp_off + u64(stride) * q_rb + u64(row0) * s_rb;
    Pmx4PairPf pf{};
    pmx4_planar_ld_pair(qp, sp, k_blks, lane, pf);
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        __syncwarp();
        if (p + 1u < np) pmx4_planar_ld_pair(qp + (q_rb << 1u), sp + (s_rb << 1u), k_blks, lane, pf);
        qp += q_rb << 1u;
        sp += s_rb << 1u;
        float acc0[NR] = {}, acc1[NR] = {};
        pmx4_planar_dot_pair<NR, (NR == 1u)>(
            acc0, acc1, sm, k_blks, lane, [&](u32 r, u32 col, float4& xa, float4& xb) {
                pmx4_ld_x8(&sm_x[r][col], xa, xb);
            });
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float s0 = pmx4_warp_sum(acc0[r]), s1 = pmx4_warp_sum(acc1[r]);
            if (lane == 0u) {
                u32 oc = (warp << 4u) + (p << 1u);
                sm_out[r][oc] = s0 * sm_gw[r];
                sm_out[r][oc + 1u] = s1 * sm_gw[r];
            }
        }
        __syncwarp();
    }
}

static __device__ __forceinline__ void pmx4_red16(
    mma::y_t* out, u64 base, float v, u32 nc, u32 lane) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    u32 p0 = mma::f32x2_to_bf16x2(v, v1);
    u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 4u);
    u32 p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u);
    u32 p3 = __shfl_down_sync(0xFFFFFFFFu, p1, 8u);
    u32 c = lane >> 1u;
    if ((lane & 15u) == 0u && c < nc) {
        u16* dst = reinterpret_cast<u16*>(out) + base + u64(c);
        if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
            asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
        } else {
            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst), "r"(p0) : "memory");
            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 2u), "r"(p1) : "memory");
            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 4u), "r"(p2) : "memory");
            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 6u), "r"(p3) : "memory");
        }
    }
#else
    u32 c = lane >> 1u;
    if ((lane & 1u) == 0u && c < nc) mma::store_y(out, base + u64(c), v);
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    float v2 = __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    float v3 = __shfl_down_sync(0xFFFFFFFFu, v, 6u);
    u32 c = lane >> 1u;
    if ((lane & 7u) == 0u && c < nc) {
        float* dst = reinterpret_cast<float*>(out) + base + u64(c);
        if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
            asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "f"(v), "f"(v1), "f"(v2), "f"(v3) : "memory");
        } else {
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 1u), "f"(v1) : "memory");
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 2u), "f"(v2) : "memory");
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 3u), "f"(v3) : "memory");
        }
    }
#else
    u32 c = lane >> 1u;
    if ((lane & 1u) == 0u && c < nc) {
        float* dst = reinterpret_cast<float*>(out) + base + u64(c);
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
    }
#endif
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_bn128(
    u32* sm_q, u8* sm_s, const mma::x_t (*sm_x)[576], const u32* sm_tok, const float* sm_gw,
    const u8* w, mma::y_t* out, u32 n, u32 k_blks, u32 e, u32 row0, u32 stride, u32 col_w,
    u32 lane) {
    if (col_w >= n) return;
    u32 nc = min(16u, n - col_w);
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qp = w + exp_off + u64(row0) * q_rb;
    const u8* sp = w + exp_off + u64(stride) * q_rb + u64(row0) * s_rb;
    u32 n_qv4 = nc * k_blks, n_sv4 = n_qv4 >> 4u;
    uint4 sv = (lane < n_sv4) ? pmx4_planar_ld_q(sp, lane) : make_uint4(0u, 0u, 0u, 0u);
    u32 i = lane;
#pragma unroll 1
    for (; i + 64u < n_qv4; i += 96u) {
        uint4 v0 = pmx4_planar_ld_q(qp, i);
        uint4 v1 = pmx4_planar_ld_q(qp, i + 32u);
        uint4 v2 = pmx4_planar_ld_q(qp, i + 64u);
        *reinterpret_cast<uint4*>(sm_q + (i << 2u)) = v0;
        *reinterpret_cast<uint4*>(sm_q + ((i + 32u) << 2u)) = v1;
        *reinterpret_cast<uint4*>(sm_q + ((i + 64u) << 2u)) = v2;
    }
    for (; i < n_qv4; i += 32u) {
        *reinterpret_cast<uint4*>(sm_q + (i << 2u)) = pmx4_planar_ld_q(qp, i);
    }
    if (lane < n_sv4) *reinterpret_cast<uint4*>(sm_s + (lane << 4u)) = sv;
    __syncwarp();
    u32 c = lane >> 1u, half = lane & 1u;
    u32 row_blk = ((c < nc) ? c : 0u) * k_blks;
    float acc[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) acc[r] = 0.0f;
    u32 n_steps = k_blks >> 1u;
#pragma unroll 1
    for (u32 step = 0u; step < n_steps; step++) {
        u32 bi = (step << 1u) + half;
        u32 bidx = row_blk + bi;
        float sc = pmx4_e8m0(sm_s[bidx]);
        uint4 qv = *reinterpret_cast<const uint4*>(sm_q + (bidx << 2u));
        if (half) {
            u32 t0 = qv.x; qv.x = qv.z; qv.z = t0;
            u32 t1 = qv.y; qv.y = qv.w; qv.w = t1;
        }
        float bsum[NR];
#pragma unroll
        for (u32 r = 0u; r < NR; r++) bsum[r] = 0.0f;
        auto do_sub = [&](u32 q, u32 sub) {
            float4 w0, w1;
            pmx4_decode8_raw(q, w0, w1);
            u32 col = (bi << 5u) + ((sub ^ (half << 1u)) << 3u);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                pmx4_ld_x8(&sm_x[r][col], xa, xb);
                bsum[r] += pmx4_dot8(w0, w1, xa, xb);
            }
        };
        do_sub(qv.x, 0u);
        do_sub(qv.y, 1u);
        do_sub(qv.z, 2u);
        do_sub(qv.w, 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) acc[r] = fmaf(sc, bsum[r], acc[r]);
    }
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float v = (acc[r] + __shfl_xor_sync(0xFFFFFFFFu, acc[r], 1u)) * sm_gw[r];
        pmx4_red16(out, u64(sm_tok[r]) * u64(n) + u64(col_w), v, nc, lane);
    }
}

static __device__ __forceinline__ void pmx4_dmix_planar(
    u32* sm, const mma::x_t* x, const u8* w, const u32* ids, const void* gates, u32 tok, u32 k,
    u32 count, u32 stride, u32 row0, u32 top_k, u32 first, u32 g_bf16, u32 lane, float& tot0,
    float& tot1) {
    auto next_k = [&](u32 from) -> u32 {
        for (u32 j = from; j < top_k; j++) {
            u32 r = __ldg(ids + tok * top_k + j);
            if (r >= first && (r - first) < count) return j;
        }
        return top_k;
    };
    u32 ki = next_k(0u);
    if (ki >= top_k) return;
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb, eb = u64(stride) * (q_rb + s_rb);
    u64 rq = u64(row0) * q_rb, rs = q_exp + u64(row0) * s_rb;
    auto ld_pick = [&](u32 p_idx, Pmx4PairPf& pf) {
        u64 eo = u64(__ldg(ids + p_idx) - first) * eb;
        pmx4_planar_ld_pair(w + eo + rq, w + eo + rs, k_blks, lane, pf);
    };
    u32 p_idx = tok * top_k + ki;
    Pmx4PairPf pf{};
    ld_pick(p_idx, pf);
#pragma unroll 1
    while (ki < top_k) {
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        __syncwarp();
        u32 nki = next_k(ki + 1u);
        if (nki < top_k) ld_pick(tok * top_k + nki, pf);
        float gw = g_bf16
            ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
            : __ldg(static_cast<const float*>(gates) + p_idx);
        const mma::x_t* xp = x + u64(p_idx) * u64(k);
        float acc0[1] = {}, acc1[1] = {};
        pmx4_planar_dot_pair<1u, true>(
            acc0, acc1, sm, k_blks, lane, [&](u32, u32 col, float4& xa, float4& xb) {
                pmx4_ldg_x8(xp + col, xa, xb);
            });
        tot0 = fmaf(gw, acc0[0], tot0);
        tot1 = fmaf(gw, acc1[0], tot1);
        __syncwarp();
        ki = nki;
        p_idx = tok * top_k + ki;
    }
}

#endif
