// Warp-cooperative direct and expert-grouped MXFP4 picked matmul kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"
#include "picked_group/picked_group.cuh"

#define MX4_WIDE_THREADS 128
#ifndef MX4_WIDE_BLK
#if defined(MX4_K768) && MX4_K768 == 1
#define MX4_WIDE_BLK 8
#else
#define MX4_WIDE_BLK 6
#endif
#endif
#define MX4_NAR4_THREADS 128
#ifndef MX4_NAR4_BLK
#define MX4_NAR4_BLK 6
#endif
#define MX4_NAR8_THREADS 256
#ifndef MX4_NAR8_BLK
#define MX4_NAR8_BLK 3
#endif
#define MX4_GRP_THREADS 128
#ifndef MX4_GRP_BLK
#if defined(MX4_K768) && MX4_K768 == 1 && defined(X_BF16)
#define MX4_GRP_BLK 8
#else
#define MX4_GRP_BLK 4
#endif
#endif
#ifndef MX4_EVICT
#define MX4_EVICT 1
#endif

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

// E8M0 scale: raw exponent byte << 23 (0 -> 0.0, 255 -> +inf).
TESSERA_FN float mx4_e8m0(u32 eb) { return __uint_as_float(eb << 23u); }

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200) && !defined(MX4_FORCE_ALU)
#else
TESSERA_FN u32 mx4_nib2(u32 v) {
    u32 h = ((v & 0x00080008u) << 12u) | ((v & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(h), "r"(0x74007400u));
    return h;
}
#endif

// Decodes 8 E2M1 nibbles and applies E8M0 scale.
TESSERA_FN void mx4_decode8_scaled(u32 q, float sc, float4& w0, float4& w1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200) && !defined(MX4_FORCE_ALU)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    w0 = make_float4(mma::f16_to_f32(h0 & 0xFFFFu) * sc, mma::f16_to_f32(h0 >> 16u) * sc,
                     mma::f16_to_f32(h1 & 0xFFFFu) * sc, mma::f16_to_f32(h1 >> 16u) * sc);
    w1 = make_float4(mma::f16_to_f32(h2 & 0xFFFFu) * sc, mma::f16_to_f32(h2 >> 16u) * sc,
                     mma::f16_to_f32(h3 & 0xFFFFu) * sc, mma::f16_to_f32(h3 >> 16u) * sc);
#else
    u32 h04 = mx4_nib2(q), h15 = mx4_nib2(q >> 4u);
    u32 h26 = mx4_nib2(q >> 8u), h37 = mx4_nib2(q >> 12u);
    w0 = make_float4(mma::f16_to_f32(h04 & 0xFFFFu) * sc, mma::f16_to_f32(h15 & 0xFFFFu) * sc,
                     mma::f16_to_f32(h26 & 0xFFFFu) * sc, mma::f16_to_f32(h37 & 0xFFFFu) * sc);
    w1 = make_float4(mma::f16_to_f32(h04 >> 16u) * sc, mma::f16_to_f32(h15 >> 16u) * sc,
                     mma::f16_to_f32(h26 >> 16u) * sc, mma::f16_to_f32(h37 >> 16u) * sc);
#endif
}

TESSERA_FN void mx4_load_x8(const mma::x_t* __restrict__ p, float4& a, float4& b) {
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

TESSERA_FN float mx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb, float acc) {
    acc = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, fmaf(w0.w, xa.w, acc))));
    return fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, acc))));
}

TESSERA_FN float mx4_finish(float s) {
#if defined(MX4_RELU2)
#if defined(MID_BF16)
    s = __uint_as_float(u32(mma::f32_to_bf16(s)) << 16u);
#endif
#if defined(MX4_CLAMP_BITS)
    s = prim::softcap_bits(s, u32(MX4_CLAMP_BITS));
#endif
    float r = fmaxf(s, 0.0f);
    return r * r;
#else
    return s;
#endif
}

TESSERA_FN u32 mx4_ld_sm1(const u32* s, u32 wi, u32 sh) {
    if (sh == 0u) return s[wi];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[wi]), "r"(s[wi + 1u]), "r"(sh));
    return out;
}

TESSERA_FN uint4 mx4_ld_w4(const void* p, u64 pol) {
#if MX4_EVICT == 2
    (void)pol;
    return lu_ld_cs4(p);
#elif MX4_EVICT == 1
    return lu_ld_evict4(p, pol);
#else
    (void)pol;
    return lu_ld_nc4(p);
#endif
}

#if defined(MX4_K768) && MX4_K768 == 1
constexpr u32 MX4_K768_WIDE_COLS = 32u;
constexpr u32 MX4_K768_GRP_COLS = 64u;

template <typename T>
TESSERA_FN T mx4_k768_ld_w(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && MX4_EVICT >= 2
    T v;
    if constexpr (sizeof(T) == 16) {
        asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
    } else {
        asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y)
            : "l"(p), "l"(pol));
    }
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && MX4_EVICT == 1
    T v;
    if constexpr (sizeof(T) == 16) {
        return mx4_ld_w4(p, pol);
    } else {
        asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y)
            : "l"(p), "l"(pol));
        return v;
    }
#elif MX4_EVICT >= 1
    if constexpr (sizeof(T) == 16) {
        return mx4_ld_w4(p, pol);
    } else {
        (void)pol;
        uint2 v;
        asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
    }
#else
    (void)pol;
    return __ldg(reinterpret_cast<const T*>(p));
#endif
}

// Match the nested FMA order in mx4_dot8 within each four.
TESSERA_FN float mx4_fma_w4_x4(float4 w4, float4 x4, float acc) {
    acc = fmaf(w4.w, x4.w, acc);
    acc = fmaf(w4.z, x4.z, acc);
    acc = fmaf(w4.y, x4.y, acc);
    acc = fmaf(w4.x, x4.x, acc);
    return acc;
}

TESSERA_FN float mx4_fma_q8(u32 q, float sc, float4 xa, float4 xb, float acc) {
    float4 wa, wb;
    mx4_decode8_scaled(q, sc, wa, wb);
    acc = mx4_fma_w4_x4(wa, xa, acc);
    return mx4_fma_w4_x4(wb, xb, acc);
}

TESSERA_FN void mx4_store_pair(mma::y_t* out, u64 base, float y0, float y1) {
    if ((base & 1ull) == 0ull) {
        mma::store_y2(out + base, y0, y1);
    } else {
        mma::store_y(out, base, y0);
        mma::store_y(out, base + 1ull, y1);
    }
}

// Cooperative 16-row weight burst loader into sm_w[1636].
TESSERA_FN void mx4_cta_load_burst16(u32* __restrict__ sm_w, const u8* __restrict__ burst_wp,
                                     u32 rem_rows, u32 tid, u64 pol) {
    bool aligned16 = (reinterpret_cast<u64>(burst_wp) & 15ull) == 0ull;
    if (rem_rows == 16u && aligned16) {
        uint4* sm_w4 = reinterpret_cast<uint4*>(sm_w);
        uint4 v0 = mx4_k768_ld_w<uint4>(burst_wp + (u64(tid) << 4u), pol);
        uint4 v1 = mx4_k768_ld_w<uint4>(burst_wp + (u64(tid + 128u) << 4u), pol);
        uint4 v2 = mx4_k768_ld_w<uint4>(burst_wp + (u64(tid + 256u) << 4u), pol);
        uint4 v3 = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 24u) {
            v3 = mx4_k768_ld_w<uint4>(burst_wp + (u64(tid + 384u) << 4u), pol);
        }
        sm_w4[tid] = v0;
        sm_w4[tid + 128u] = v1;
        sm_w4[tid + 256u] = v2;
        if (tid < 24u) {
            sm_w4[tid + 384u] = v3;
        }
    } else if (aligned16) {
        uint4* sm_w4 = reinterpret_cast<uint4*>(sm_w);
        u32 burst_bytes = rem_rows * 408u;
        u32 n_v4 = burst_bytes >> 4u;
        for (u32 idx = tid; idx < n_v4; idx += 128u) {
            sm_w4[idx] = mx4_k768_ld_w<uint4>(burst_wp + (u64(idx) << 4u), pol);
        }
        if ((burst_bytes & 8u) && tid == 0u) {
            *reinterpret_cast<uint2*>(sm_w + (n_v4 << 2u)) =
                mx4_k768_ld_w<uint2>(burst_wp + (u64(n_v4) << 4u), pol);
        }
    } else {
        uint2* sm_w2 = reinterpret_cast<uint2*>(sm_w);
        u32 n_v2 = rem_rows * 51u;
        for (u32 idx = tid; idx < n_v2; idx += 128u) {
            sm_w2[idx] = mx4_k768_ld_w<uint2>(burst_wp + (u64(idx) << 3u), pol);
        }
    }
}

template <u32 MAX_NR>
TESSERA_FN void mx4_k768_accum_col(
    u32 q, float sc, const mma::x_t* __restrict__ x_sm, u32 step, u32 lane, float acc[MAX_NR]) {
    float4 wa, wb;
    mx4_decode8_scaled(q, sc, wa, wb);
#if defined(X_BF16)
    u64 col_k = (u64(step) << 8u) + u64(lane << 3u);
#endif
#pragma unroll
    for (u32 r = 0u; r < MAX_NR; r++) {
        float4 xa, xb;
#if defined(X_BF16)
        mx4_load_x8(x_sm + u64(r) * 768ull + col_k, xa, xb);
#else
        const float4* lo = reinterpret_cast<const float4*>(x_sm);
        const float4* hi = lo + 4u * 96u;
        xa = lo[r * 96u + step * 32u + lane];
        xb = hi[r * 96u + step * 32u + lane];
#endif
        acc[r] = mx4_fma_w4_x4(wa, xa, acc[r]);
        acc[r] = mx4_fma_w4_x4(wb, xb, acc[r]);
    }
}

template <u32 MAX_NR>
TESSERA_FN void mx4_k768_burst_run(
    u32* __restrict__ sm_w, const mma::x_t* __restrict__ x, const u8* __restrict__ cta_wp,
    mma::y_t* __restrict__ out, const u32* sm_rid, const u64* sm_xoff, u32 n_bursts, u32 n,
    u32 cta_col0, u32 tid, u32 warp, u32 lane, u64 pol, const mma::x_t* __restrict__ x_sm) {
    u32 lb = lane >> 2u;
    u32 sub_off = 1u + ((lane & 3u) << 2u);
    u32 sh = ((lb + 1u) & 3u) << 3u;
    if constexpr (MAX_NR == 1u) {
#if defined(X_BF16)
        uint4 xr[3];
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            u64 col_k = (u64(step) << 8u) + u64(lane << 3u);
            xr[step] = __ldg(reinterpret_cast<const uint4*>(x + sm_xoff[0] + col_k));
        }
#else
        float4 xa_reg[3], xb_reg[3];
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            u64 col_k = (u64(step) << 8u) + u64(lane << 3u);
            const mma::x_t* xp = x + sm_xoff[0] + col_k;
            xa_reg[step] = __ldg(reinterpret_cast<const float4*>(xp));
            xb_reg[step] = __ldg(reinterpret_cast<const float4*>(xp + 4u));
        }
#endif
        u64 out_row_base = u64(sm_rid[0]) * u64(n);
#pragma unroll 1
        for (u32 b = 0u; b < n_bursts; b++) {
            u32 burst_col0 = cta_col0 + (b << 4u);
            u32 rem_rows = min(16u, n - burst_col0);
            const u8* burst_wp = cta_wp + u64(b) * (16ull * 408ull);
            mx4_cta_load_burst16(sm_w, burst_wp, rem_rows, tid, pol);
            prim::block_sync();
#pragma unroll 1
            for (u32 p = 0u; p < 2u; p++) {
                u32 local_row0 = (warp << 2u) + (p << 1u);
                u32 col = burst_col0 + local_row0;
                if (col < n) {
                    const u32* sm_p = sm_w + local_row0 * 102u;
                    const u8* s8 = reinterpret_cast<const u8*>(sm_p);
                    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                    for (u32 step = 0u; step < 3u; step++) {
                        u32 bo0 = ((step << 3u) + lb) * 17u;
                        u32 wi0 = (bo0 + sub_off) >> 2u;
#if defined(X_BF16)
                        uint4 h = xr[step];
                        float4 xa = make_float4(__uint_as_float(h.x << 16u),
                                                __uint_as_float(h.x & 0xFFFF0000u),
                                                __uint_as_float(h.y << 16u),
                                                __uint_as_float(h.y & 0xFFFF0000u));
                        float4 xb = make_float4(__uint_as_float(h.z << 16u),
                                                __uint_as_float(h.z & 0xFFFF0000u),
                                                __uint_as_float(h.w << 16u),
                                                __uint_as_float(h.w & 0xFFFF0000u));
#else
                        float4 xa = xa_reg[step];
                        float4 xb = xb_reg[step];
#endif
                        acc0 = mx4_fma_q8(mx4_ld_sm1(sm_p, wi0, sh), mx4_e8m0(s8[bo0]), xa, xb,
                                          acc0);
                        acc1 = mx4_fma_q8(mx4_ld_sm1(sm_p, wi0 + 102u, sh),
                                          mx4_e8m0(s8[bo0 + 408u]), xa, xb, acc1);
                    }
                    float s0 = lu_warp_sum(acc0);
                    float s1 = lu_warp_sum(acc1);
                    if (lane == 0u) {
                        u64 out_base = out_row_base + u64(col);
                        if (col + 1u < n) {
                            mx4_store_pair(out, out_base, mx4_finish(s0), mx4_finish(s1));
                        } else {
                            mma::store_y(out, out_base, mx4_finish(s0));
                        }
                    }
                }
            }
            if (b + 1u < n_bursts) prim::block_sync();
        }
    } else {
#pragma unroll 1
        for (u32 b = 0u; b < n_bursts; b++) {
            u32 burst_col0 = cta_col0 + (b << 4u);
            u32 rem_rows = min(16u, n - burst_col0);
            const u8* burst_wp = cta_wp + u64(b) * (16ull * 408ull);
            mx4_cta_load_burst16(sm_w, burst_wp, rem_rows, tid, pol);
            prim::block_sync();
#pragma unroll 1
            for (u32 p = 0u; p < 2u; p++) {
                u32 local_row0 = (warp << 2u) + (p << 1u);
                u32 col = burst_col0 + local_row0;
                if (col < n) {
                    const u32* sm_p = sm_w + local_row0 * 102u;
                    const u8* s8 = reinterpret_cast<const u8*>(sm_p);
                    float acc0[MAX_NR], acc1[MAX_NR];
#pragma unroll
                    for (u32 r = 0u; r < MAX_NR; r++) {
                        acc0[r] = 0.0f;
                        acc1[r] = 0.0f;
                    }
#pragma unroll 1
                    for (u32 step = 0u; step < 3u; step++) {
                        u32 bo0 = ((step << 3u) + lb) * 17u;
                        u32 wi0 = (bo0 + sub_off) >> 2u;
                        mx4_k768_accum_col<MAX_NR>(mx4_ld_sm1(sm_p, wi0, sh), mx4_e8m0(s8[bo0]),
                                                   x_sm, step, lane, acc0);
                        mx4_k768_accum_col<MAX_NR>(mx4_ld_sm1(sm_p, wi0 + 102u, sh),
                                                   mx4_e8m0(s8[bo0 + 408u]), x_sm, step, lane,
                                                   acc1);
                    }
#pragma unroll
                    for (u32 r = 0u; r < MAX_NR; r++) {
                        float s0 = lu_warp_sum(acc0[r]);
                        float s1 = lu_warp_sum(acc1[r]);
                        if (lane == 0u) {
                            u64 out_base = u64(sm_rid[r]) * u64(n) + u64(col);
                            if (col + 1u < n) {
                                mx4_store_pair(out, out_base, mx4_finish(s0), mx4_finish(s1));
                            } else {
                                mma::store_y(out, out_base, mx4_finish(s0));
                            }
                        }
                    }
                }
            }
            if (b + 1u < n_bursts) prim::block_sync();
        }
    }
}
#else
template <u32 M>
TESSERA_FN void mx4_step8(float acc[M], const u32* sm_u32, const u8* sm_u8, u32 b_off, u32 sub_off,
                          const mma::x_t* __restrict__ x, const u64 x_off[M], u64 col) {
    float sc = mx4_e8m0(sm_u8[b_off]);
    u32 q_off = b_off + sub_off;
    u32 q = mx4_ld_sm1(sm_u32, q_off >> 2u, (q_off & 3u) << 3u);
    float4 w0, w1;
    mx4_decode8_scaled(q, sc, w0, w1);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xa, xb;
        mx4_load_x8(x + x_off[r] + col, xa, xb);
        acc[r] = mx4_dot8(w0, w1, xa, xb, acc[r]);
    }
}

#if !defined(MX4_NO_MAIN) || defined(MX4_K512)
// 8 elements/lane x STEPS for M rows sharing weights.
template <u32 M, u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN void mx4_accum8(float acc[M], const u32* sm_u32, const u8* sm_u8, u32 align_rem,
                           const mma::x_t* __restrict__ x, const u64 x_off[M], u64 k_off, u32 lane) {
    u32 b_base = align_rem + (lane >> 2u) * 17u;
    u32 sub_off = 1u + ((lane & 3u) << 2u);
    u64 col0 = k_off + u64(lane << 3u);
#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        mx4_step8<M>(acc, sm_u32, sm_u8, b_base + step * 136u, sub_off, x, x_off,
                     col0 + u64(step << 8u));
    }
}
#endif

#if !defined(MX4_K1024)
#if !defined(MX4_K512)
TESSERA_FN void mx4_ld_tail_vec(u32* dst4, const u8* __restrict__ w, u64 off, u64 w_total,
                                u64 pol) {
    if (off + 16ull <= w_total) {
        *reinterpret_cast<uint4*>(dst4) = mx4_ld_w4(w + off, pol);
    } else {
        u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
        u32 rem = (off < w_total) ? static_cast<u32>(w_total - off) : 0u;
#pragma unroll 1
        for (u32 j = 0u; j < rem; j++) {
            u32 b = u32(__ldg(w + off + u64(j))) << ((j & 3u) << 3u);
            if (j < 4u) v0 |= b;
            else if (j < 8u) v1 |= b;
            else if (j < 12u) v2 |= b;
            else v3 |= b;
        }
        *reinterpret_cast<uint4*>(dst4) = make_uint4(v0, v1, v2, v3);
    }
}
#endif

template <u32 M>
TESSERA_FN void mx4_tail_blocks(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x,
                                const u64 x_off[M], const u8* __restrict__ w, u64 row_off,
                                u64 w_total, u32 k, u32 lane, u64 pol) {
    u32 chunks = k >> 10u;
    u64 base_k = u64(chunks) << 10u;
#if defined(MX4_K512)
    (void)w_total;
    if ((k & 512u) != 0u) {
        const u8* p = w + row_off + u64(chunks) * 544ull;
        if (lane < 17u) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = mx4_ld_w4(p + (lane << 4u), pol);
        }
        __syncwarp();
        mx4_accum8<M, 2u, 2u>(acc, sm_u32, reinterpret_cast<const u8*>(sm_u32), 0u, x, x_off,
                              base_k, lane);
        __syncwarp();
    }
#else
    u32 rem_blks = (k & 1023u) >> 5u;
    if (rem_blks == 0u) return;
    u64 tail_off = row_off + u64(chunks) * 544ull;
    u32 align_rem = static_cast<u32>(tail_off & 15ull);
    u64 base_a = tail_off - u64(align_rem);
    u32 n_vec = (align_rem + rem_blks * 17u + 15u) >> 4u;
    if (lane < n_vec) {
        mx4_ld_tail_vec(sm_u32 + (lane << 2u), w, base_a + (u64(lane) << 4u), w_total, pol);
    }
    if (n_vec > 32u && lane < n_vec - 32u) {
        u32 idx = 32u + lane;
        mx4_ld_tail_vec(sm_u32 + (idx << 2u), w, base_a + (u64(idx) << 4u), w_total, pol);
    }
    __syncwarp();
    const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
    u32 lb = lane >> 2u;
    u32 sub_off = 1u + ((lane & 3u) << 2u);
#pragma unroll 1
    for (u32 blk0 = 0u; blk0 < rem_blks; blk0 += 8u) {
        if (blk0 + lb < rem_blks) {
            mx4_step8<M>(acc, sm_u32, sm_u8, align_rem + (blk0 + lb) * 17u, sub_off, x, x_off,
                         base_k + (u64(blk0) << 5u) + u64(lane << 3u));
        }
    }
    __syncwarp();
#endif
}
#endif

#if !defined(MX4_NO_MAIN)
TESSERA_FN void mx4_prefetch_544(const u8* w0_a, u32 ch, u32 lane, u32 tail_lanes, u64 pol,
                                 uint4& lo, uint4& hi) {
    const u8* p = w0_a + u64(ch) * 544ull;
    lo = mx4_ld_w4(p + (lane << 4u), pol);
    if (lane < tail_lanes) hi = mx4_ld_w4(p + 512u + (lane << 4u), pol);
}
#endif

// Streams strided 1024-elem (544B) MXFP4 weight chunks with software prefetch.
template <u32 M, u32 STRIDE>
TESSERA_FN void mx4_row_accum(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x,
                              const u64 x_off[M], const u8* __restrict__ w, u64 w_row, u32 count,
                              u32 stride, u32 k, u32 start_ch, u32 lane, bool do_tail) {
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    u64 row_bytes = u64(k >> 5u) * 17ull;
    u64 row_off = w_row * row_bytes;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
#if MX4_EVICT == 1
    u64 pol = lu_evict_pol();
#else
    u64 pol = 0ull;
#endif
#if !defined(MX4_NO_MAIN)
    u32 chunks = k >> 10u;
#if defined(MX4_K512)
    constexpr u32 align_rem = 0u;
    constexpr u32 tail_lanes = 2u;
    const u8* w0_a = w + row_off;
#else
    u32 align_rem = static_cast<u32>(row_off & 15ull);
    u32 tail_lanes = (align_rem == 0u) ? 2u : 3u;
    const u8* w0_a = w + (row_off - u64(align_rem));
#endif
    uint4 cur0, cur1;
    if (start_ch < chunks) mx4_prefetch_544(w0_a, start_ch, lane, tail_lanes, pol, cur0, cur1);
#pragma unroll 1
    for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = cur0;
        if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = cur1;
        __syncwarp();
        if (ch + STRIDE < chunks) {
            mx4_prefetch_544(w0_a, ch + STRIDE, lane, tail_lanes, pol, cur0, cur1);
        }
        mx4_accum8<M, 4u, (M <= 2u ? 4u : 1u)>(acc, sm_u32, reinterpret_cast<const u8*>(sm_u32),
                                               align_rem, x, x_off, u64(ch) << 10u, lane);
        __syncwarp();
    }
#else
    (void)start_ch;
#endif

#if !defined(MX4_K1024)
    if (do_tail) mx4_tail_blocks<M>(acc, sm_u32, x, x_off, w, row_off, w_total, k, lane, pol);
#else
    (void)do_tail;
    (void)w_total;
#endif
}

template <u32 WARPS>
TESSERA_FN void mx4_dec_nar_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                                const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n,
                                u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_buf[WARPS][140];
    __shared__ float sm_red[WARPS];
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 col = blockIdx.x;
    u32 row = blockIdx.y;
    if (col >= n) return;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (threadIdx.x == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u32 id = raw - first;
    u64 w_row = u64(id) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc[1];
    mx4_row_accum<1u, WARPS>(acc, sm_buf[warp], x, x_off, w, w_row, count, stride, k, warp, lane,
                             warp == 0u);
    float s = lu_warp_sum(acc[0]);
    if (lane == 0u) sm_red[warp] = s;
    prim::block_sync();
    if (warp == 0u) {
        float v = (lane < WARPS) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (u32 off = WARPS >> 1u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), mx4_finish(v));
    }
}

template <u32 NR>
TESSERA_FN void mx4_grp_finish(u32* sm_u32, const mma::x_t* __restrict__ x,
                               const u8* __restrict__ w, mma::y_t* __restrict__ out,
                               const u32* __restrict__ order, u32 start, u32 n, u32 k, u64 w_row,
                               u32 count, u32 stride, u32 repeat, u32 col, u32 lane) {
    u32 rids[NR];
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u32 row = order[start + r];
        rids[r] = row;
        x_off[r] = u64(row / repeat) * u64(k);
    }
    float acc[NR];
    mx4_row_accum<NR, 1u>(acc, sm_u32, x, x_off, w, w_row, count, stride, k, 0u, lane, true);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float s = lu_warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(rids[r]) * u64(n) + u64(col), mx4_finish(s));
    }
}
#endif

}  // namespace

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 1
// 4-warp direct MXFP4 picked decode with EP fast exit.
extern "C" __global__ __launch_bounds__(MX4_WIDE_THREADS, MX4_WIDE_BLK) void
cuda_picked_mxfp4_dec_wide(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    TESSERA_PDL();
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.y;
#if defined(MX4_K768) && MX4_K768 == 1
    (void)k;
    u32 tid = threadIdx.x;
    __shared__ __align__(16) u32 sm_w[1636];
    u32 cta_col0 = blockIdx.x * MX4_K768_WIDE_COLS;
    if (cta_col0 >= n) return;
    u32 cta_cols = min(MX4_K768_WIDE_COLS, n - cta_col0);
    u32 raw = __ldg(ids + row);
    if (raw < first || (raw - first) >= count) {
        if (tid < cta_cols) {
            mma::store_y(out, u64(row) * u64(n) + u64(cta_col0 + tid), 0.0f);
        }
        return;
    }
    u32 id = raw - first;
    u32 n_bursts = (cta_cols + 15u) >> 4u;
    u64 w_row0 = u64(id) * u64(stride) + u64(offset) + u64(cta_col0);
    const u8* cta_wp = w + w_row0 * 408ull;
    const u64 xoff = u64(row / repeat) * 768ull;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && MX4_EVICT >= 1) || MX4_EVICT == 1
    u64 pol = lu_evict_pol();
#else
    u64 pol = 0ull;
#endif
    mx4_k768_burst_run<1u>(sm_w, x, cta_wp, out, &row, &xoff, n_bursts, n, cta_col0, tid, warp,
                           lane, pol, nullptr);
#else
    __shared__ __align__(16) u32 sm_buf[4][140];
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u32 id = raw - first;
    u64 w_row = u64(id) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc[1];
    mx4_row_accum<1u, 1u>(acc, sm_buf[warp], x, x_off, w, w_row, count, stride, k, 0u, lane, true);
    float s = lu_warp_sum(acc[0]);
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), mx4_finish(s));
#endif
}
#endif

#if (!defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 2) && (!defined(MX4_K768) || MX4_K768 == 0)
// 4-warp split-K narrow-N direct MXFP4 picked decode.
extern "C" __global__ __launch_bounds__(MX4_NAR4_THREADS, MX4_NAR4_BLK) void
cuda_picked_mxfp4_dec_nar4(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    mx4_dec_nar_run<4u>(x, w, ids, out, n, k, count, stride, offset, repeat, first);
}
#endif

#if (!defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 3) && (!defined(MX4_K768) || MX4_K768 == 0)
// 8-warp split-K narrow-N direct MXFP4 picked decode.
extern "C" __global__ __launch_bounds__(MX4_NAR8_THREADS, MX4_NAR8_BLK) void
cuda_picked_mxfp4_dec_nar8(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    mx4_dec_nar_run<8u>(x, w, ids, out, n, k, count, stride, offset, repeat, first);
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 4
// Single-CTA expert grouper with bucket `count` for OOB rows.
extern "C" __global__ __launch_bounds__(PICKED_GROUP_THREADS, PICKED_GROUP_MIN_BLOCKS) void
cuda_picked_mxfp4_group(const u32* __restrict__ ids, u32* __restrict__ meta, u32 rows, u32 count,
                        u32 first, u32 bm) {
    TESSERA_PDL();
    __shared__ u32 sh[PICKED_GROUP_SH_WORDS], wc_tot[PICKED_GROUP_WARPS], wt_tot[PICKED_GROUP_WARPS];
    picked_group_run(sh, wc_tot, wt_tot, ids, meta, rows, count, first, bm);
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 5
// Expert-grouped BM=4 warp-cooperative MXFP4 picked matmul with EP OOB zero-fill.
#if defined(MX4_K768) && MX4_K768 == 1
extern "C" __global__ __launch_bounds__(MX4_GRP_THREADS, MX4_GRP_BLK) void
cuda_picked_mxfp4_grp4_k768(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            const u32* __restrict__ meta, mma::y_t* __restrict__ out, u32 n, u32 k,
                            u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles) {
#else
extern "C" __global__ __launch_bounds__(MX4_GRP_THREADS, MX4_GRP_BLK) void
cuda_picked_mxfp4_grp4(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                       const u32* __restrict__ meta, mma::y_t* __restrict__ out, u32 n, u32 k,
                       u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles) {
#endif
    TESSERA_PDL();
#if defined(MX4_K768) && MX4_K768 == 1
    (void)k;
    __shared__ __align__(16) u32 sm_w[1636];
    __shared__ __align__(8) u64 sm_xoff[4];
    __shared__ u32 sm_rid[4];
#if defined(X_BF16)
    __shared__ __align__(16) mma::x_t sm_x[4 * 768];
#else
    __shared__ __align__(16) float4 sm_x_planes[2 * 4 * 96];
#endif
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 cta_col0 = blockIdx.x * MX4_K768_GRP_COLS;
    u32 e = meta[1u + 3u * tile_idx];
    u32 start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (cta_col0 < n) {
            u32 cta_cols = min(MX4_K768_GRP_COLS, n - cta_col0);
            for (u32 r = 0u; r < nr; r++) {
                u32 row = __ldg(order + start + r);
                if (tid < cta_cols) {
                    mma::store_y(out, u64(row) * u64(n) + u64(cta_col0 + tid), 0.0f);
                }
            }
        }
        return;
    }
    if (cta_col0 >= n) return;
    if (tid < nr) {
        u32 row = __ldg(order + start + tid);
        sm_rid[tid] = row;
        sm_xoff[tid] = u64(row / repeat) * 768ull;
    }
    prim::block_sync();
    if (nr > 1u) {
#if defined(X_BF16)
        constexpr u32 vecs_per_row = 96u;
        for (u32 r = 0u; r < nr; r++) {
            if (tid < vecs_per_row) {
                const uint4* src = reinterpret_cast<const uint4*>(x + sm_xoff[r]);
                uint4* dst = reinterpret_cast<uint4*>(sm_x + u64(r) * 768ull);
                dst[tid] = src[tid];
            }
        }
#else
        constexpr u32 vecs_per_row = 192u;
        for (u32 r = 0u; r < nr; r++) {
            const uint4* src = reinterpret_cast<const uint4*>(x + sm_xoff[r]);
            float4* lo = sm_x_planes + r * 96;
            float4* hi = sm_x_planes + 4 * 96 + r * 96;
            for (u32 idx = tid; idx < vecs_per_row; idx += MX4_GRP_THREADS) {
                uint4 v = src[idx];
                if ((idx & 1u) == 0u) {
                    lo[idx >> 1u] = *reinterpret_cast<float4*>(&v);
                } else {
                    hi[idx >> 1u] = *reinterpret_cast<float4*>(&v);
                }
            }
        }
#endif
        prim::block_sync();
    }
    u32 cta_cols = min(MX4_K768_GRP_COLS, n - cta_col0);
    u32 n_bursts = (cta_cols + 15u) >> 4u;
    u64 w_row0 = u64(e) * u64(stride) + u64(offset) + u64(cta_col0);
    const u8* cta_wp = w + w_row0 * 408ull;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && MX4_EVICT >= 1) || MX4_EVICT == 1
    u64 pol = lu_evict_pol();
#else
    u64 pol = 0ull;
#endif
#if defined(X_BF16)
    const mma::x_t* x_sm_ptr = sm_x;
#else
    const mma::x_t* x_sm_ptr = reinterpret_cast<const mma::x_t*>(sm_x_planes);
#endif
    if (nr == 1u) {
        mx4_k768_burst_run<1u>(sm_w, x, cta_wp, out, sm_rid, sm_xoff, n_bursts, n, cta_col0, tid,
                               warp, lane, pol, x_sm_ptr);
    } else if (nr == 2u) {
        mx4_k768_burst_run<2u>(sm_w, x, cta_wp, out, sm_rid, sm_xoff, n_bursts, n, cta_col0, tid,
                               warp, lane, pol, x_sm_ptr);
    } else if (nr == 3u) {
        mx4_k768_burst_run<3u>(sm_w, x, cta_wp, out, sm_rid, sm_xoff, n_bursts, n, cta_col0, tid,
                               warp, lane, pol, x_sm_ptr);
    } else {
        mx4_k768_burst_run<4u>(sm_w, x, cta_wp, out, sm_rid, sm_xoff, n_bursts, n, cta_col0, tid,
                               warp, lane, pol, x_sm_ptr);
    }
#else
    __shared__ __align__(16) u32 sm_buf[4][140];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    u32 start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (lane < nr) {
            u32 row = order[start + lane];
            mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        }
        return;
    }
    u64 w_row = u64(e) * u64(stride) + u64(offset) + u64(col);
    switch (nr) {
        case 1u: mx4_grp_finish<1u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, count, stride, repeat, col, lane); break;
        case 2u: mx4_grp_finish<2u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, count, stride, repeat, col, lane); break;
        case 3u: mx4_grp_finish<3u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, count, stride, repeat, col, lane); break;
        default: mx4_grp_finish<4u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, count, stride, repeat, col, lane); break;
    }
#endif
}
#endif

#endif
