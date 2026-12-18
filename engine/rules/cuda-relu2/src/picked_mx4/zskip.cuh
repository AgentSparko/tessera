// FP32-accumulated zero-skipping MXFP4 down-mix kernels over mxfp4_kn.

#if defined(TESSERA_CUDA)
#if !defined(PMX4_KIND) || PMX4_KIND == 8 || PMX4_KIND == 9

#define PMX4_ZSKIP_WARPS 3u
#define PMX4_ZSKIP_THREADS (PMX4_ZSKIP_WARPS * 32u)
#if defined(PMX4_BLK_SET)
#define PMX4_ZSKIP_BLK PMX4_BLK
#define PMX4_ZSKIP_DGRP_BLK PMX4_BLK
#else
#define PMX4_ZSKIP_BLK 8u
#define PMX4_ZSKIP_DGRP_BLK 4u
#endif

namespace {

// Decode 8 E2M1 nibbles into 4 f16x2 regs.
static __device__ __forceinline__ void pmx4_e2m1_h4(u32 q, u32& h0, u32& h1, u32& h2, u32& h3) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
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
    h0 = (h04 & 0xFFFFu) | ((h15 & 0xFFFFu) << 16u);
    h1 = (h26 & 0xFFFFu) | ((h37 & 0xFFFFu) << 16u);
    h2 = (h04 >> 16u) | (h15 & 0xFFFF0000u);
    h3 = (h26 >> 16u) | (h37 & 0xFFFF0000u);
#endif
}

static __device__ __forceinline__ float pmx4_ldg_x1(const mma::x_t* p) {
#if defined(X_BF16)
    return __uint_as_float(u32(__ldg(reinterpret_cast<const u16*>(p))) << 16u);
#else
    return __ldg(p);
#endif
}

// FP32 pre-scale before FMA across 8 output columns.
static __device__ __forceinline__ void pmx4_zskip_fma8(
    u32 h0, u32 h1, u32 h2, u32 h3, uint2 sc_v, float xk, float acc[8]) {
    u32 hs[4] = {h0, h1, h2, h3};
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 scw = (j < 2u) ? sc_v.x : sc_v.y, sh = (j & 1u) << 4u;
        float sa = pmx4_e8m0((scw >> sh) & 0xFFu), sb = pmx4_e8m0((scw >> (sh + 8u)) & 0xFFu);
        acc[j * 2u] = fmaf(mma::f16_to_f32(hs[j] & 0xFFFFu) * sa, xk, acc[j * 2u]);
        acc[j * 2u + 1u] = fmaf(mma::f16_to_f32(hs[j] >> 16u) * sb, xk, acc[j * 2u + 1u]);
    }
}

static __device__ __forceinline__ void pmx4_zskip_st8(
    float* part, u64 off, const float acc[8], float gw) {
    float* p = part + off;
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        reinterpret_cast<float4*>(p)[0] =
            make_float4(acc[0] * gw, acc[1] * gw, acc[2] * gw, acc[3] * gw);
        reinterpret_cast<float4*>(p)[1] =
            make_float4(acc[4] * gw, acc[5] * gw, acc[6] * gw, acc[7] * gw);
    } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) p[j] = acc[j] * gw;
    }
}

static __device__ __forceinline__ void pmx4_zskip_zero8(
    float* part, u32 p_idx, u32 k_part, u32 ks, u32 n, u32 col_w) {
    float z[8] = {};
    pmx4_zskip_st8(
        part, (u64(p_idx) * u64(ks) + u64(k_part)) * u64(n) + (u64(col_w) << 3u), z, 1.0f);
}

template <u32 MAX_NR>
static __device__ __forceinline__ void pmx4_zskip_grp(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn, float* __restrict__ part,
    const u64* sm_xoff, const u32* sm_pidx, const float* sm_gw, u32 e, u32 nr, u32 n, u32 k,
    u32 ks, u32 tid) {
    u32 n_tile = blockIdx.x / ks, k_part = blockIdx.x - n_tile * ks, lane = tid & 31u;
    u32 n_words = n >> 3u, col_w = n_tile * PMX4_ZSKIP_THREADS + tid;
    if (n_tile * PMX4_ZSKIP_THREADS + (tid & ~31u) >= n_words) return;
    bool active = (col_w < n_words);
    u32 safe_cw = active ? col_w : 0u, col_n = safe_cw << 3u;
    u32 k_blks = k >> 5u, base = k_blks / ks, rem = k_blks - base * ks;
    u32 kb_beg = k_part * base + min(k_part, rem), kb_end = kb_beg + base + u32(k_part < rem);
    const u8* w_e = w_kn + u64(e) * u64(n) * u64(k_blks) * 17ull;
    const u32* q_exp = reinterpret_cast<const u32*>(w_e);
    const u8* s_exp = w_e + u64(k) * u64(n >> 1u);
    float acc[MAX_NR][8] = {};
#pragma unroll 1
    for (u32 kb = kb_beg; kb < kb_end; kb++) {
        float xv[MAX_NR];
        u32 u_mask = 0u;
#pragma unroll
        for (u32 r = 0u; r < MAX_NR; r++) {
            float v = (r < nr) ? pmx4_ldg_x1(x + sm_xoff[r] + (u64(kb) << 5u) + u64(lane)) : 0.0f;
            xv[r] = v;
            u_mask |= __ballot_sync(0xFFFFFFFFu, v != 0.0f);
        }
        if (u_mask == 0u) continue;
        uint2 sc_v = __ldg(reinterpret_cast<const uint2*>(s_exp + u64(kb) * u64(n) + u64(col_n)));
        const u32* q_blk = q_exp + (u64(kb) << 5u) * u64(n_words) + u64(safe_cw);
        u32 ki = __ffs(u_mask) - 1u;
        u_mask &= u_mask - 1u;
        u32 q_pf = pmx4_ld1(q_blk + u64(ki) * u64(n_words));
#pragma unroll 1
        while (true) {
            u32 q = q_pf, next_ki = 0u;
            bool has_next = (u_mask != 0u);
            if (has_next) {
                next_ki = __ffs(u_mask) - 1u;
                u_mask &= u_mask - 1u;
                q_pf = pmx4_ld1(q_blk + u64(next_ki) * u64(n_words));
            }
            u32 h0, h1, h2, h3;
            pmx4_e2m1_h4(q, h0, h1, h2, h3);
#pragma unroll
            for (u32 r = 0u; r < MAX_NR; r++)
                if (r < nr) {
                    float xk = __shfl_sync(0xFFFFFFFFu, xv[r], ki);
                    if (xk != 0.0f) pmx4_zskip_fma8(h0, h1, h2, h3, sc_v, xk, acc[r]);
                }
            if (!has_next) break;
            ki = next_ki;
        }
    }
    if (active) {
#pragma unroll
        for (u32 r = 0u; r < MAX_NR; r++)
            if (r < nr)
                pmx4_zskip_st8(
                    part, (u64(sm_pidx[r]) * u64(ks) + u64(k_part)) * u64(n) + u64(col_n), acc[r],
                    sm_gw[r]);
    }
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 8
// Split-K dynamic zero-skipping MXFP4 down kernel.
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_THREADS, PMX4_ZSKIP_BLK) void
ds41_pmx4_dmix_zskip(const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn,
                     const u32* __restrict__ ids, const void* __restrict__ gates,
                     float* __restrict__ part, u32 n, u32 k, u32 count, u32 first, u32 ks,
                     u32 g_bf16) {
    TESSERA_PDL();
    u32 p_idx = blockIdx.y, raw = __ldg(ids + p_idx);
    if (raw < first || (raw - first) >= count) {
        u32 nt = blockIdx.x / ks, kp = blockIdx.x - nt * ks,
            cw = nt * PMX4_ZSKIP_THREADS + threadIdx.x;
        if (cw < (n >> 3u)) pmx4_zskip_zero8(part, p_idx, kp, ks, n, cw);
        return;
    }
    u64 xoff[1] = {u64(p_idx) * u64(k)};
    u32 pidx[1] = {p_idx};
    float gw[1] = {pmx4_ld_gate(gates, p_idx, g_bf16)};
    pmx4_zskip_grp<1u>(x, w_kn, part, xoff, pidx, gw, raw - first, 1u, n, k, ks, threadIdx.x);
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 9
// Expert-grouped union-mask zero-skipping MXFP4 down kernel.
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_THREADS, PMX4_ZSKIP_DGRP_BLK) void
ds41_pmx4_dgrp_zskip(const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn,
                     const void* __restrict__ gates, const u32* __restrict__ meta,
                     float* __restrict__ part, u32 n, u32 k, u32 count, u32 max_tiles, u32 ks,
                     u32 g_bf16) {
    TESSERA_PDL();
    __shared__ __align__(8) u64 sm_xoff[4];
    __shared__ u32 sm_pidx[4];
    __shared__ float sm_gw[4];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx], tid = threadIdx.x;
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        u32 nt = blockIdx.x / ks, kp = blockIdx.x - nt * ks, cw = nt * PMX4_ZSKIP_THREADS + tid;
        if (cw < (n >> 3u))
            for (u32 r = 0u; r < nr; r++) pmx4_zskip_zero8(part, order[start + r], kp, ks, n, cw);
        return;
    }
    if (tid < nr) {
        u32 p_idx = order[start + tid];
        sm_pidx[tid] = p_idx;
        sm_xoff[tid] = u64(p_idx) * u64(k);
        sm_gw[tid] = pmx4_ld_gate(gates, p_idx, g_bf16);
    }
    prim::block_sync();
    if (nr == 1u) pmx4_zskip_grp<1u>(x, w_kn, part, sm_xoff, sm_pidx, sm_gw, e, 1u, n, k, ks, tid);
    else if (nr == 2u)
        pmx4_zskip_grp<2u>(x, w_kn, part, sm_xoff, sm_pidx, sm_gw, e, 2u, n, k, ks, tid);
    else pmx4_zskip_grp<4u>(x, w_kn, part, sm_xoff, sm_pidx, sm_gw, e, nr, n, k, ks, tid);
}
#endif

#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 10
#define PMX4_ZSKIP_RED_THREADS 128u
#define PMX4_ZSKIP_RED_BLK 4u
// Deterministic fixed-order reduction of zskip partials into out.
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_RED_THREADS, PMX4_ZSKIP_RED_BLK) void
ds41_pmx4_zskip_red(const float* __restrict__ part, mma::y_t* __restrict__ out, u32 n, u32 m_rows) {
    TESSERA_PDL();
    __shared__ __align__(16) float4 sm[8][16];
    u32 tid = threadIdx.x, lane = tid & 15u, grp = tid >> 4u, n4 = n >> 2u;
    u32 c4 = (blockIdx.x << 4u) + lane, tok = blockIdx.y;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c4 < n4) {
        u64 base = u64(tok) * u64(m_rows) * u64(n4) + u64(c4);
        bool al = (reinterpret_cast<u64>(part) & 15ull) == 0ull;
        const float4* p4 = reinterpret_cast<const float4*>(part);
#pragma unroll 1
        for (u32 m = grp; m < m_rows; m += 8u) {
            u64 o = base + u64(m) * u64(n4);
            float4 v = al ? p4[o]
                          : make_float4(part[o << 2u], part[(o << 2u) + 1ull],
                                        part[(o << 2u) + 2ull], part[(o << 2u) + 3ull]);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }
    sm[grp][lane] = acc;
    prim::block_sync();
    if (tid < 16u && c4 < n4) {
        float4 t = sm[0][lane];
#pragma unroll
        for (u32 g = 1u; g < 8u; g++) {
            float4 s = sm[g][lane];
            t.x += s.x;
            t.y += s.y;
            t.z += s.z;
            t.w += s.w;
        }
        u64 o = u64(tok) * u64(n) + (u64(c4) << 2u);
        if ((reinterpret_cast<u64>(out + o) & (sizeof(mma::y_t) * 4ull - 1ull)) == 0ull)
            mma::store_y4(out + o, t);
        else {
            mma::store_y(out, o, t.x);
            mma::store_y(out, o + 1ull, t.y);
            mma::store_y(out, o + 2ull, t.z);
            mma::store_y(out, o + 3ull, t.w);
        }
    }
}
#endif
#endif
