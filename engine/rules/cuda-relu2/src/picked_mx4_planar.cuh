// Per-expert planar MXFP4 decode helpers for Pmx4Gu.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1

namespace {
static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1);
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
        float4 w0, w1;
        if constexpr (NR == 1u) {
            float4 xa, xb;
            pmx4_ldg_x8(x + x_off[0] + col, xa, xb);
            pmx4_decode8_raw(q0, w0, w1);
            acc_g[0] = fmaf(sc_g, pmx4_dot8(w0, w1, xa, xb), acc_g[0]);
            pmx4_decode8_raw(q1, w0, w1);
            acc_u[0] = fmaf(sc_u, pmx4_dot8(w0, w1, xa, xb), acc_u[0]);
        } else {
            pmx4_decode8_raw(q0, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
                acc_g[r] = fmaf(sc_g, pmx4_dot8(w0, w1, xa, xb), acc_g[r]);
            }
            pmx4_decode8_raw(q1, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                pmx4_ldg_x8(x + x_off[r] + col, xa, xb);
                acc_u[r] = fmaf(sc_u, pmx4_dot8(w0, w1, xa, xb), acc_u[r]);
            }
        }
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

#endif
