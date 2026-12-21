// FP32-accumulated zero-skipping MXFP4 down-mix kernels over mxfp4_kn.

#if defined(TESSERA_CUDA)
#if !defined(PMX4_KIND) || PMX4_KIND == 9 || PMX4_KIND == 10
namespace {

static __device__ __forceinline__ u32 pmx4_zskip_e2m1_h1(u32 b) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h;
    asm("{.reg .b8 bb; cvt.u8.u32 bb, %1; cvt.rn.f16x2.e2m1x2 %0, bb;}" : "=r"(h) : "r"(b));
    return h;
#else
    u32 v = (b & 0xFu) | ((b & 0xF0u) << 12u);
    u32 h = ((v & 0x00080008u) << 12u) | ((v & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(h), "r"(0x74007400u));
    return h;
#endif
}

}  // namespace
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 8 || PMX4_KIND == 9

#define PMX4_ZSKIP_THREADS 128u
#if defined(PMX4_BLK_SET)
#define PMX4_ZSKIP_BLK PMX4_BLK
#define PMX4_ZSKIP_DGRP_BLK PMX4_BLK
#else
#define PMX4_ZSKIP_BLK 8u
#define PMX4_ZSKIP_DGRP_BLK 8u
#endif

namespace {

static __device__ __forceinline__ uint2 pmx4_ld2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && PMX4_EVICT == 3
    uint2 d;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(d.x), "=r"(d.y)
        : "l"(p), "l"(pmx4_ev_pol()));
    return d;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT >= 2
    uint2 d;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(d.x), "=r"(d.y)
        : "l"(p), "l"(pmx4_ev_pol()));
    return d;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT != 0
    uint2 d;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(d.x), "=r"(d.y) : "l"(p));
    return d;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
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

#if defined(X_BF16)
static __device__ __forceinline__ uint2 pmx4_ld_x4_bf16(const u16* xp) {
    if ((reinterpret_cast<u64>(xp) & 7ull) == 0ull) {
        return __ldg(reinterpret_cast<const uint2*>(xp));
    }
    uint2 v2;
    v2.x = u32(__ldg(xp + 0)) | (u32(__ldg(xp + 1)) << 16u);
    v2.y = u32(__ldg(xp + 2)) | (u32(__ldg(xp + 3)) << 16u);
    return v2;
}
#else
static __device__ __forceinline__ float4 pmx4_ld_x4_f32(const float* xp) {
    if ((reinterpret_cast<u64>(xp) & 15ull) == 0ull) {
        return __ldg(reinterpret_cast<const float4*>(xp));
    }
    return make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
}
#endif

static __device__ __forceinline__ u32 pmx4_map_pos4(u32 idx, u32 c1, u32 c2, u32 c3) {
    if (idx < c1) return idx;
    if (idx < c2) return 128u + (idx - c1);
    if (idx < c3) return 256u + (idx - c2);
    return 384u + (idx - c3);
}

#if !defined(PMX4_KIND) || PMX4_KIND == 8 || PMX4_KIND == 9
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

#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 8
static __device__ __forceinline__ uint2 pmx4_ld_q2_sel(
    const u32* q_p0, u32 d1, bool fast_vec2) {
    if (fast_vec2) return pmx4_ld2(q_p0);
    return make_uint2(pmx4_ld1(q_p0), pmx4_ld1(q_p0 + d1));
}

static __device__ __forceinline__ uint4 pmx4_ld_sc4_sel(
    const u8* s_p0, u32 d1, bool fast_sc4) {
    if (fast_sc4) return pmx4_ld4(s_p0);
    uint2 a = pmx4_ld2(s_p0);
    uint2 b = pmx4_ld2(s_p0 + (d1 << 3u));
    return make_uint4(a.x, a.y, b.x, b.y);
}

struct Dmix4WSmem {
    union {
#if defined(X_BF16)
        u32 nz[512];
#else
        struct {
            u16 nz_k[512];
            float nz_x[512];
        } f;
#endif
        __align__(16) float red[3][16][16];
    } u;
    u32 n_nz[4];
};
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 9
struct Dgrp4WSmem {
    __align__(8) u64 xoff[4];
    u32 pidx[4];
    float gw[4];
    const u32* q_exp;
    const u8* s_exp;
    union {
        __align__(16) mma::x_t x[4][512];
        __align__(16) float red[3][8][32];
    } u;
    u16 nz_k[512];
    u8 nz_rm[512];
};

template <u32 MAX_NR>
static __device__ __forceinline__ void pmx4_zskip_dgrp_4w(
    const mma::x_t* __restrict__ x, float* __restrict__ part, Dgrp4WSmem& sm, u32 nr, u32 n, u32 k,
    u32 ks, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 n_tile = blockIdx.x / ks, k_part = blockIdx.x - n_tile * ks;
    u32 n_words = n >> 3u, col_w = n_tile * 32u + lane;
    if (n_tile * 32u >= n_words) return;
    u32 safe_cw = (col_w < n_words) ? col_w : 0u;
    u32 k_blks = k >> 5u, base = k_blks / ks, rem = k_blks - base * ks;
    u32 kb_beg = k_part * base + min(k_part, rem), kb_end = kb_beg + base + u32(k_part < rem);

    float acc[MAX_NR][8] = {};

#pragma unroll 1
    for (u32 kb0 = kb_beg; kb0 < kb_end; kb0 += 16u) {
        u32 n_kb = min(16u, kb_end - kb0);
        u32 chunk_k = n_kb << 5u;
        u32 k_off = tid << 2u;
        u32 rm_pack = 0u;
        if (k_off < chunk_k) {
#pragma unroll 1
            for (u32 r = 0u; r < nr; r++) {
                const mma::x_t* xp = x + sm.xoff[r] + (u64(kb0) << 5u) + u64(k_off);
                u32 bit = 1u << r;
#if defined(X_BF16)
                uint2 v2 = pmx4_ld_x4_bf16(xp);
                *reinterpret_cast<uint2*>(&sm.u.x[r][k_off]) = v2;
                if ((v2.x & 0x7FFFu) != 0u) rm_pack |= bit;
                if ((v2.x & 0x7FFF0000u) != 0u) rm_pack |= (bit << 4u);
                if ((v2.y & 0x7FFFu) != 0u) rm_pack |= (bit << 8u);
                if ((v2.y & 0x7FFF0000u) != 0u) rm_pack |= (bit << 12u);
#else
                float4 f0 = pmx4_ld_x4_f32(xp);
                *reinterpret_cast<float4*>(&sm.u.x[r][k_off]) = f0;
                if (f0.x != 0.0f) rm_pack |= bit;
                if (f0.y != 0.0f) rm_pack |= (bit << 4u);
                if (f0.z != 0.0f) rm_pack |= (bit << 8u);
                if (f0.w != 0.0f) rm_pack |= (bit << 12u);
#endif
            }
        }

        u32 cnt = u32((rm_pack & 0x000Fu) != 0u) + u32((rm_pack & 0x00F0u) != 0u) +
                  u32((rm_pack & 0x0F00u) != 0u) + u32((rm_pack & 0xF000u) != 0u);
        u32 inc = cnt;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 prev = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += prev;
        }
        u32 w_cnt = __shfl_sync(0xFFFFFFFFu, inc, 31u);
        u32 w_base = warp << 7u;
        if (cnt != 0u) {
            u32 pos = w_base + (inc - cnt);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                u32 rm = (rm_pack >> (i << 2u)) & 0xFu;
                if (rm != 0u) {
                    sm.nz_k[pos] = u16(k_off + i);
                    sm.nz_rm[pos] = u8(rm);
                    pos++;
                }
            }
        }
        __syncwarp();

        // Sum fixed 128-K sub-chunk in peer-independent ascending order.
        if (w_cnt != 0u) {
            const u32* q_chunk = sm.q_exp + (u64(kb0) << 5u) * u64(n_words) + u64(safe_cw);
            u32 rkb_cur = 0xFFFFFFFFu;
            uint2 sc_cur_v = make_uint2(0u, 0u);

            u32 q_pf0 = pmx4_ld1(q_chunk + u64(sm.nz_k[w_base]) * u64(n_words));
            u32 q_pf1 =
                (w_cnt > 1u) ? pmx4_ld1(q_chunk + u64(sm.nz_k[w_base + 1u]) * u64(n_words)) : 0u;

#pragma unroll 1
            for (u32 idx = 0u; idx < w_cnt; idx++) {
                u32 p_cur = w_base + idx;
                u32 k_rel = u32(sm.nz_k[p_cur]);
                u32 rm = u32(sm.nz_rm[p_cur]);
                u32 rkb = k_rel >> 5u;
                if (rkb != rkb_cur) {
                    rkb_cur = rkb;
                    sc_cur_v =
                        pmx4_ld2(sm.s_exp + u64(kb0 + rkb) * u64(n) + (u64(safe_cw) << 3u));
                }
                u32 q = q_pf0;
                q_pf0 = q_pf1;
                if (idx + 2u < w_cnt) {
                    q_pf1 = pmx4_ld1(q_chunk + u64(sm.nz_k[p_cur + 2u]) * u64(n_words));
                }

#if defined(X_BF16)
                u32 xk01 = 0u, xk23 = 0u;
                if (rm & 1u) xk01 |= u32(sm.u.x[0][k_rel]);
                if constexpr (MAX_NR >= 2u) {
                    if (rm & 2u) xk01 |= (u32(sm.u.x[1][k_rel]) << 16u);
                }
                if constexpr (MAX_NR >= 4u) {
                    if (rm & 4u) xk23 |= u32(sm.u.x[2][k_rel]);
                    if (rm & 8u) xk23 |= (u32(sm.u.x[3][k_rel]) << 16u);
                }
#endif
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 hj = pmx4_zskip_e2m1_h1((q >> (j << 3u)) & 0xFFu);
                    u32 scw = (j < 2u) ? sc_cur_v.x : sc_cur_v.y;
                    u32 sh = (j & 1u) << 4u;
                    float wa = mma::f16_to_f32(hj & 0xFFFFu) * pmx4_e8m0((scw >> sh) & 0xFFu);
                    float wb = mma::f16_to_f32(hj >> 16u) * pmx4_e8m0((scw >> (sh + 8u)) & 0xFFu);
#pragma unroll
                    for (u32 r = 0u; r < MAX_NR; r++) {
                        if (rm & (1u << r)) {
#if defined(X_BF16)
                            u32 xp = (r < 2u) ? xk01 : xk23;
                            float xk =
                                __uint_as_float(((r & 1u) ? (xp & 0xFFFF0000u) : (xp << 16u)));
#else
                            float xk = sm.u.x[r][k_rel];
#endif
                            acc[r][j * 2u] = fmaf(wa, xk, acc[r][j * 2u]);
                            acc[r][j * 2u + 1u] = fmaf(wb, xk, acc[r][j * 2u + 1u]);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    prim::block_sync();
    u32 tid_st = threadIdx.x, warp_st = tid_st >> 5u, lane_st = tid_st & 31u;
    u32 nt_st = blockIdx.x / ks, kp_st = blockIdx.x - nt_st * ks;
    u32 cw_st = nt_st * 32u + lane_st;
    bool active_st = (cw_st < (n >> 3u));
    u64 col_n = u64(cw_st) << 3u;
#pragma unroll
    for (u32 r = 0u; r < MAX_NR; r++) {
        if (r < nr) {
            if (warp_st > 0u) {
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) sm.u.red[warp_st - 1u][j][lane_st] = acc[r][j];
            }
            prim::block_sync();
            if (warp_st == 0u && active_st) {
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    acc[r][j] = (acc[r][j] + sm.u.red[0][j][lane_st]) +
                                (sm.u.red[1][j][lane_st] + sm.u.red[2][j][lane_st]);
                }
                pmx4_zskip_st8(part, (u64(sm.pidx[r]) * u64(ks) + u64(kp_st)) * u64(n) + col_n,
                               acc[r], sm.gw[r]);
            }
            if (r + 1u < nr) prim::block_sync();
        }
    }
}
#endif

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 8
// Split-K dynamic zero-skipping MXFP4 down kernel (4-warp, 8-subwarp 512-K chunking).
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_THREADS, PMX4_ZSKIP_BLK) void
ds41_pmx4_dmix_zskip_w4(const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn,
                        const u32* __restrict__ ids, const void* __restrict__ gates,
                        float* __restrict__ part, u32 n, u32 k, u32 count, u32 first, u32 ks,
                        u32 g_bf16) {
    TESSERA_PDL();
    __shared__ Dmix4WSmem sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 sw = tid >> 4u;
    u32 col16 = tid & 15u;
    u32 nt = blockIdx.x / ks;
    u32 kp = blockIdx.x - nt * ks;
    u32 n_words = n >> 3u;
    if (nt * 32u >= n_words) return;

    u32 cw0 = nt * 32u + (col16 << 1u);
    u32 cw1 = cw0 + 1u;
    u32 p_idx = blockIdx.y;
    u32 raw = __ldg(ids + p_idx);
    if (raw < first || (raw - first) >= count) {
        if (sw == 0u) {
            if (cw0 < n_words) pmx4_zskip_zero8(part, p_idx, kp, ks, n, cw0);
            if (cw1 < n_words) pmx4_zskip_zero8(part, p_idx, kp, ks, n, cw1);
        }
        return;
    }

    u32 e = raw - first;
    bool has0 = (cw0 < n_words);
    bool has1 = (cw1 < n_words);
    u32 scw0 = has0 ? cw0 : 0u;
    u32 d1 = u32(has1);

    u32 k_blks = k >> 5u;
    u32 base = k_blks / ks;
    u32 rem = k_blks - base * ks;
    u32 kb_beg = kp * base + min(kp, rem);
    u32 kb_end = kb_beg + base + u32(kp < rem);

    const u8* w_e = w_kn + u64(e) * u64(n) * u64(k_blks) * 17ull;
    const u32* q_exp = reinterpret_cast<const u32*>(w_e);
    const u8* s_exp = w_e + u64(k) * u64(n >> 1u);

    bool fast_vec2 =
        has1 && ((n_words & 1u) == 0u) && ((reinterpret_cast<u64>(q_exp) & 7ull) == 0ull);
    bool fast_sc4 = fast_vec2 && ((reinterpret_cast<u64>(s_exp) & 15ull) == 0ull);

    const u32* q_exp_c0 = q_exp + u64(scw0);
    const u8* s_exp_c0 = s_exp + (u64(scw0) << 3u);
    u32 k_off = tid << 2u;
    float acc[16] = {};

#pragma unroll 1
    for (u32 kb0 = kb_beg; kb0 < kb_end; kb0 += 16u) {
        u32 n_kb = min(16u, kb_end - kb0);
        u32 k_cnt = n_kb << 5u;
        u32 cnt = 0u;
#if defined(X_BF16)
        uint2 v2 = make_uint2(0u, 0u);
        if (k_off < k_cnt) {
            v2 = pmx4_ld_x4_bf16(x + u64(p_idx) * u64(k) + (u64(kb0) << 5u) + u64(k_off));
            cnt = u32((v2.x & 0x7FFFu) != 0u) + u32((v2.x & 0x7FFF0000u) != 0u) +
                  u32((v2.y & 0x7FFFu) != 0u) + u32((v2.y & 0x7FFF0000u) != 0u);
        }
#else
        float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k_off < k_cnt) {
            f0 = pmx4_ld_x4_f32(x + u64(p_idx) * u64(k) + (u64(kb0) << 5u) + u64(k_off));
            cnt = u32(f0.x != 0.0f) + u32(f0.y != 0.0f) + u32(f0.z != 0.0f) + u32(f0.w != 0.0f);
        }
#endif
        u32 scan = cnt;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += prev;
        }
        if (lane == 31u) sm.n_nz[warp] = scan;
        if (cnt != 0u) {
            u32 pos = (warp << 7u) + (scan - cnt);
#if defined(X_BF16)
            u32 b0 = v2.x & 0xFFFFu, b1 = v2.x >> 16u;
            u32 b2 = v2.y & 0xFFFFu, b3 = v2.y >> 16u;
            if ((b0 & 0x7FFFu) != 0u) sm.u.nz[pos++] = ((k_off + 0u) << 16u) | b0;
            if ((b1 & 0x7FFFu) != 0u) sm.u.nz[pos++] = ((k_off + 1u) << 16u) | b1;
            if ((b2 & 0x7FFFu) != 0u) sm.u.nz[pos++] = ((k_off + 2u) << 16u) | b2;
            if ((b3 & 0x7FFFu) != 0u) sm.u.nz[pos++] = ((k_off + 3u) << 16u) | b3;
#else
            if (f0.x != 0.0f) {
                sm.u.f.nz_k[pos] = u16(k_off + 0u);
                sm.u.f.nz_x[pos] = f0.x;
                pos++;
            }
            if (f0.y != 0.0f) {
                sm.u.f.nz_k[pos] = u16(k_off + 1u);
                sm.u.f.nz_x[pos] = f0.y;
                pos++;
            }
            if (f0.z != 0.0f) {
                sm.u.f.nz_k[pos] = u16(k_off + 2u);
                sm.u.f.nz_x[pos] = f0.z;
                pos++;
            }
            if (f0.w != 0.0f) {
                sm.u.f.nz_k[pos] = u16(k_off + 3u);
                sm.u.f.nz_x[pos] = f0.w;
                pos++;
            }
#endif
        }
        prim::block_sync();

        u32 c1 = sm.n_nz[0];
        u32 c2 = c1 + sm.n_nz[1];
        u32 c3 = c2 + sm.n_nz[2];
        u32 total_nz = c3 + sm.n_nz[3];
        if (sw < total_nz) {
            const u32* q_chunk0 = q_exp_c0 + (u64(kb0) << 5u) * u64(n_words);
            auto get_k = [&](u32 i) -> u32 {
                u32 p = pmx4_map_pos4(i, c1, c2, c3);
#if defined(X_BF16)
                return sm.u.nz[p] >> 16u;
#else
                return u32(sm.u.f.nz_k[p]);
#endif
            };
            uint2 q_pf0 = pmx4_ld_q2_sel(q_chunk0 + u64(get_k(sw)) * u64(n_words), d1, fast_vec2);
            uint2 q_pf1 = make_uint2(0u, 0u);
            if (sw + 8u < total_nz) {
                q_pf1 = pmx4_ld_q2_sel(
                    q_chunk0 + u64(get_k(sw + 8u)) * u64(n_words), d1, fast_vec2);
            }
            u32 rkb_cur = 0xFFu;
            uint4 sc_v = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
            for (u32 idx = sw; idx < total_nz; idx += 8u) {
                u32 p_cur = pmx4_map_pos4(idx, c1, c2, c3);
#if defined(X_BF16)
                u32 packed = sm.u.nz[p_cur];
                u32 k_rel = packed >> 16u;
                float xk = __uint_as_float((packed & 0xFFFFu) << 16u);
#else
                u32 k_rel = u32(sm.u.f.nz_k[p_cur]);
                float xk = sm.u.f.nz_x[p_cur];
#endif
                u32 rkb = k_rel >> 5u;
                if (rkb != rkb_cur) {
                    rkb_cur = rkb;
                    sc_v = pmx4_ld_sc4_sel(s_exp_c0 + u64(kb0 + rkb) * u64(n), d1, fast_sc4);
                }
                uint2 q = q_pf0;
                q_pf0 = q_pf1;
                if (idx + 16u < total_nz) {
                    q_pf1 = pmx4_ld_q2_sel(
                        q_chunk0 + u64(get_k(idx + 16u)) * u64(n_words), d1, fast_vec2);
                }
                u32 h0, h1, h2, h3;
                pmx4_e2m1_h4(q.x, h0, h1, h2, h3);
                pmx4_zskip_fma8(h0, h1, h2, h3, make_uint2(sc_v.x, sc_v.y), xk, &acc[0]);
                pmx4_e2m1_h4(q.y, h0, h1, h2, h3);
                pmx4_zskip_fma8(h0, h1, h2, h3, make_uint2(sc_v.z, sc_v.w), xk, &acc[8]);
            }
        }
        prim::block_sync();
    }

#pragma unroll
    for (u32 j = 0u; j < 16u; j++) {
        acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], 16u);
    }
    if (warp > 0u && lane < 16u) {
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) sm.u.red[warp - 1u][lane][j] = acc[j];
    }
    prim::block_sync();
    if (warp == 0u && lane < 16u) {
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) {
            acc[j] = (acc[j] + sm.u.red[0][lane][j]) +
                     (sm.u.red[1][lane][j] + sm.u.red[2][lane][j]);
        }
        float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
        u64 part_base = (u64(p_idx) * u64(ks) + u64(kp)) * u64(n);
        if (has0) pmx4_zskip_st8(part, part_base + (u64(cw0) << 3u), &acc[0], gw);
        if (has1) pmx4_zskip_st8(part, part_base + (u64(cw1) << 3u), &acc[8], gw);
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 9
// Expert-grouped union-mask zero-skipping MXFP4 down kernel (4-warp 512-K chunking).
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_THREADS, PMX4_ZSKIP_DGRP_BLK) void
ds41_pmx4_dgrp_zskip_w4(const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn,
                        const void* __restrict__ gates, const u32* __restrict__ meta,
                        float* __restrict__ part, u32 n, u32 k, u32 count, u32 max_tiles, u32 ks,
                        u32 g_bf16) {
    TESSERA_PDL();
    __shared__ Dgrp4WSmem sm;

    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx], tid = threadIdx.x;
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (tid < 32u) {
            u32 nt = blockIdx.x / ks, kp = blockIdx.x - nt * ks, cw = nt * 32u + tid;
            if (cw < (n >> 3u))
                for (u32 r = 0u; r < nr; r++)
                    pmx4_zskip_zero8(part, order[start + r], kp, ks, n, cw);
        }
        return;
    }
    if (tid < nr) {
        u32 p_idx = order[start + tid];
        sm.pidx[tid] = p_idx;
        sm.xoff[tid] = u64(p_idx) * u64(k);
        sm.gw[tid] = pmx4_ld_gate(gates, p_idx, g_bf16);
    } else if (tid == 4u) {
        u32 k_blks = k >> 5u;
        const u8* w_e = w_kn + u64(e) * u64(n) * u64(k_blks) * 17ull;
        sm.q_exp = reinterpret_cast<const u32*>(w_e);
        sm.s_exp = w_e + u64(k) * u64(n >> 1u);
    }
    prim::block_sync();
    if (nr == 1u) pmx4_zskip_dgrp_4w<1u>(x, part, sm, 1u, n, k, ks, tid);
    else if (nr == 2u) pmx4_zskip_dgrp_4w<2u>(x, part, sm, 2u, n, k, ks, tid);
    else pmx4_zskip_dgrp_4w<4u>(x, part, sm, nr, n, k, ks, tid);
}
#endif

#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 10
static __device__ __forceinline__ bool pmx4_zskip_red_nonfinite4(float4 v) {
#if defined(Y_BF16)
    constexpr u32 LIM = 0x7F7F8000u;
#else
    constexpr u32 LIM = 0x7F800000u;
#endif
    return ((__float_as_uint(v.x) & 0x7FFFFFFFu) >= LIM) ||
           ((__float_as_uint(v.y) & 0x7FFFFFFFu) >= LIM) ||
           ((__float_as_uint(v.z) & 0x7FFFFFFFu) >= LIM) ||
           ((__float_as_uint(v.w) & 0x7FFFFFFFu) >= LIM);
}

// Recomputes 4 columns in exact ascending-K and stride-8 order.
static __device__ __noinline__ float4 pmx4_zskip_red_exact4(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w_kn, const u32* __restrict__ ids,
    const void* __restrict__ gates, u32 tok, u32 c4, u32 n, u32 k, u32 top_k, u32 count, u32 first,
    u32 ks, u32 g_bf16) {
    u32 col_w = c4 >> 1u, hi4 = c4 & 1u, n_words = n >> 3u, k_blks = k >> 5u;
    u32 base = k_blks / ks, rem = k_blks - base * ks, m_rows = top_k * ks;
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (u32 g = 0u; g < 8u; g++) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
        for (u32 m = g; m < m_rows; m += 8u) {
            u32 p_loc = m / ks, k_part = m - p_loc * ks;
            u32 p_idx = tok * top_k + p_loc;
            u32 raw = __ldg(ids + p_idx);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (raw >= first && (raw - first) < count) {
                u32 e = raw - first;
                u32 kb_beg = k_part * base + min(k_part, rem);
                u32 kb_end = kb_beg + base + u32(k_part < rem);
                const u8* w_e = w_kn + u64(e) * u64(n) * u64(k_blks) * 17ull;
                const u32* q_exp = reinterpret_cast<const u32*>(w_e);
                const u8* s_exp = w_e + u64(k) * u64(n >> 1u);
                const mma::x_t* xp = x + u64(p_idx) * u64(k);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                for (u32 kb = kb_beg; kb < kb_end; kb++) {
                    const u8* sp = s_exp + u64(kb) * u64(n) + (u64(c4) << 2u);
                    float s0 = pmx4_e8m0(__ldg(sp + 0u)), s1 = pmx4_e8m0(__ldg(sp + 1u));
                    float s2 = pmx4_e8m0(__ldg(sp + 2u)), s3 = pmx4_e8m0(__ldg(sp + 3u));
                    const u32* q_blk = q_exp + (u64(kb) << 5u) * u64(n_words) + u64(col_w);
                    const mma::x_t* xb = xp + (u64(kb) << 5u);
#pragma unroll 1
                    for (u32 ki = 0u; ki < 32u; ki++) {
#if defined(X_BF16)
                        u16 rx = __ldg(xb + ki);
                        if ((rx & 0x7FFFu) == 0u) continue;
                        float xk = __uint_as_float(u32(rx) << 16u);
#else
                        float xk = __ldg(xb + ki);
                        if (xk == 0.0f) continue;
#endif
                        u32 q = __ldg(q_blk + u64(ki) * u64(n_words));
                        u32 q16 = hi4 ? (q >> 16u) : (q & 0xFFFFu);
                        u32 h0 = pmx4_zskip_e2m1_h1(q16 & 0xFFu), h1 = pmx4_zskip_e2m1_h1(q16 >> 8u);
                        a0 = fmaf(mma::f16_to_f32(h0 & 0xFFFFu) * s0, xk, a0);
                        a1 = fmaf(mma::f16_to_f32(h0 >> 16u) * s1, xk, a1);
                        a2 = fmaf(mma::f16_to_f32(h1 & 0xFFFFu) * s2, xk, a2);
                        a3 = fmaf(mma::f16_to_f32(h1 >> 16u) * s3, xk, a3);
                    }
                }
                float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
                v = make_float4(a0 * gw, a1 * gw, a2 * gw, a3 * gw);
            }
            s.x += v.x;
            s.y += v.y;
            s.z += v.z;
            s.w += v.w;
        }
        if (g == 0u) {
            tot = s;
        } else {
            tot.x += s.x;
            tot.y += s.y;
            tot.z += s.z;
            tot.w += s.w;
        }
    }
    return tot;
}

#define PMX4_ZSKIP_RED_THREADS 128u
#define PMX4_ZSKIP_RED_BLK 8u
// Deterministic fixed-order reduction of zskip partials into out.
extern "C" __global__ __launch_bounds__(PMX4_ZSKIP_RED_THREADS, PMX4_ZSKIP_RED_BLK) void
ds41_pmx4_zskip_red_w4(const float* __restrict__ part, const mma::x_t* __restrict__ x,
                       const u8* __restrict__ w_kn, const u32* __restrict__ ids,
                       const void* __restrict__ gates, mma::y_t* __restrict__ out, u32 n, u32 k,
                       u32 top_k, u32 count, u32 first, u32 ks, u32 g_bf16) {
    TESSERA_PDL();
    __shared__ __align__(16) float4 sm[4][16];
    u32 tid = threadIdx.x, lane = tid & 15u, grp = tid >> 4u, warp = tid >> 5u, n4 = n >> 2u;
    u32 c4 = (blockIdx.x << 4u) + lane, tok = blockIdx.y, m_rows = top_k * ks;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c4 < n4) {
        u64 base = u64(tok) * u64(m_rows) * u64(n4) + u64(c4);
        bool al = (reinterpret_cast<u64>(part) & 15ull) == 0ull;
        if (al) {
            const float4* p4 = reinterpret_cast<const float4*>(part);
            u32 m = grp;
            if (m_rows >= 16u) {
                u64 step8 = u64(n4) << 3u;
#pragma unroll 1
                for (; m + 8u < m_rows; m += 16u) {
                    u64 o0 = base + u64(m) * u64(n4);
                    float4 v0 = __ldg(p4 + o0);
                    float4 v1 = __ldg(p4 + o0 + step8);
                    acc.x += v0.x + v1.x;
                    acc.y += v0.y + v1.y;
                    acc.z += v0.z + v1.z;
                    acc.w += v0.w + v1.w;
                }
            }
#pragma unroll 1
            for (; m < m_rows; m += 8u) {
                float4 v = __ldg(p4 + base + u64(m) * u64(n4));
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
        } else {
#pragma unroll 1
            for (u32 m = grp; m < m_rows; m += 8u) {
                u64 o = (base + u64(m) * u64(n4)) << 2u;
                acc.x += __ldg(part + o);
                acc.y += __ldg(part + o + 1ull);
                acc.z += __ldg(part + o + 2ull);
                acc.w += __ldg(part + o + 3ull);
            }
        }
    }
    acc.x += __shfl_down_sync(0xFFFFFFFFu, acc.x, 16u);
    acc.y += __shfl_down_sync(0xFFFFFFFFu, acc.y, 16u);
    acc.z += __shfl_down_sync(0xFFFFFFFFu, acc.z, 16u);
    acc.w += __shfl_down_sync(0xFFFFFFFFu, acc.w, 16u);
    if ((tid & 16u) == 0u) sm[warp][lane] = acc;
    prim::block_sync();
    if (tid < 16u && c4 < n4) {
        float4 t = sm[0][lane];
#pragma unroll
        for (u32 w = 1u; w < 4u; w++) {
            float4 s = sm[w][lane];
            t.x += s.x;
            t.y += s.y;
            t.z += s.z;
            t.w += s.w;
        }
        if (__builtin_expect(pmx4_zskip_red_nonfinite4(t), 0)) {
            t = pmx4_zskip_red_exact4(x, w_kn, ids, gates, tok, c4, n, k, top_k, count, first, ks,
                                      g_bf16);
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
