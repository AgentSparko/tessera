// Fused CUDA/HIP HyperConn down-inject and up-mix kernels.

#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#include "hc_mix/up_mix_q8.cuh"

using namespace tessera;

#ifndef HCM_THREADS
#define HCM_THREADS 256
#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

#if defined(TESSERA_CUDA)
TESSERA_FN void hc_ldm4(u32 (&r)[4], const void* smem_ptr) { mma::ldmatrix_x4(r, smem_ptr); }

TESSERA_FN void hc_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

TESSERA_FN void hc_cp16(void* dst, const void* src, bool pred) { matmul::cp16_bf16(dst, src, pred); }

TESSERA_FN void hc_cp_wait2() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
#endif
}

TESSERA_FN uint4 hc_pack_x8(float4 v0, float4 v1) {
    return make_uint4(
        mma::f32x2_to_bf16x2(v0.x, v0.y), mma::f32x2_to_bf16x2(v0.z, v0.w),
        mma::f32x2_to_bf16x2(v1.x, v1.y), mma::f32x2_to_bf16x2(v1.z, v1.w));
}
#endif

TESSERA_FN uint4 hc_pack_mma8(float4 v0, float4 v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return hc_pack_x8(v0, v1);
#else
    return make_uint4(
        prim::to_fp16x2(v0.x, v0.y), prim::to_fp16x2(v0.z, v0.w),
        prim::to_fp16x2(v1.x, v1.y), prim::to_fp16x2(v1.z, v1.w));
#endif
}

TESSERA_FN float hc_sig(float x) { return 1.0f / (1.0f + expf(-x)); }

TESSERA_FN void hc_store1(void* dst, u64 idx, float v, bool bf16) {
    if (bf16) {
#if defined(TESSERA_CUDA)
        reinterpret_cast<u16*>(dst)[idx] = mma::f32_to_bf16(v);
#else
        reinterpret_cast<u16*>(dst)[idx] = prim::to_bf16(v);
#endif
    } else {
        reinterpret_cast<float*>(dst)[idx] = v;
    }
}

TESSERA_FN float4 hc_ld_f4_cs(const float* p) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

TESSERA_FN uint4 hc_ld_u4_cs(const u16* p) {
#if defined(__CUDA_ARCH__)
    uint4 u;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p));
    return u;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

TESSERA_FN void hc_unpack8(uint4 u, float4& a, float4& b) {
    a = make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                    prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
    b = make_float4(prim::from_bf16(u16(u.z)), prim::from_bf16(u16(u.z >> 16u)),
                    prim::from_bf16(u16(u.w)), prim::from_bf16(u16(u.w >> 16u)));
}

TESSERA_FN float hc_dot8(float4 x0, float4 x1, float4 w0, float4 w1, float acc) {
    acc = fmaf(x0.w, w0.w, fmaf(x0.z, w0.z, fmaf(x0.y, w0.y, fmaf(x0.x, w0.x, acc))));
    return fmaf(x1.w, w1.w, fmaf(x1.z, w1.z, fmaf(x1.y, w1.y, fmaf(x1.x, w1.x, acc))));
}

#if defined(TESSERA_CUDA)
TESSERA_FN void hc_ld_hn8(const void* p, u64 off, bool bf16, float4& a, float4& b) {
    if (bf16) hc_unpack8(hc_ld_u4_cs(static_cast<const u16*>(p) + off), a, b);
    else {
        const float* fp = static_cast<const float*>(p) + off;
        a = hc_ld_f4_cs(fp);
        b = hc_ld_f4_cs(fp + 4u);
    }
}

TESSERA_FN void hc_st_out8(void* p, u64 off, bool bf16, float4 a, float4 b) {
    if (bf16) {
        u16* bp = static_cast<u16*>(p) + off;
        uint4 u = hc_pack_x8(a, b);
#if defined(__CUDA_ARCH__)
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(bp), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w));
#else
        *reinterpret_cast<uint4*>(bp) = u;
#endif
    } else {
        float* fp = static_cast<float*>(p) + off;
#if defined(__CUDA_ARCH__)
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(fp), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w));
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(fp + 4u), "f"(b.x), "f"(b.y), "f"(b.z), "f"(b.w));
#else
        *reinterpret_cast<float4*>(fp) = a;
        *reinterpret_cast<float4*>(fp + 4u) = b;
#endif
    }
}

TESSERA_FN u32 hc_swiz(u32 row, u32 c8, u32 mask) { return (c8 ^ (row & mask)) << 2u; }

template <u32 KS_N, u32 NI, u32 KSTRIDE, u32 MASK>
TESSERA_FN void hc_mma_tile(
    const u32 (*sx)[KSTRIDE], const u32 (*sw)[KSTRIDE], u32 m_base, u32 n_base, u32 lane,
    float acc[NI][4][4]) {
    u32 la_row = lane & 15u, la_half = lane >> 4u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 ks_i = 0u; ks_i < KS_N; ks_i++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = m_base + (q << 4u) + lb_row, tmp[4];
            hc_ldm4(tmp, &sx[br][hc_swiz(br, (ks_i << 1u) | lb_half, MASK)]);
            b[q << 1u][0] = tmp[0]; b[q << 1u][1] = tmp[1];
            b[(q << 1u) + 1u][0] = tmp[2]; b[(q << 1u) + 1u][1] = tmp[3];
        }
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 ar = n_base + (ni << 4u) + la_row, a[4];
            hc_ldm4(a, &sw[ar][hc_swiz(ar, (ks_i << 1u) | la_half, MASK)]);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) hc_mma_bf16(acc[ni][mi], a, b[mi]);
        }
    }
}

TESSERA_FN void hc_write_pack_pair(
    u32 (*sx)[32], u32 tr, u32 tsw, bool ok0, bool ok1,
    float4 v00, float4 v01, float4 v10, float4 v11) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sx[tr][tsw]) = ok0 ? hc_pack_mma8(v00, v01) : z;
    *reinterpret_cast<uint4*>(&sx[tr + 32u][tsw]) = ok1 ? hc_pack_mma8(v10, v11) : z;
}

template <bool X_IS_BF16>
TESSERA_FN void hc_down_inj_body(
    const void* __restrict__ x_ptr, const u16* __restrict__ w_down, const u16* __restrict__ w_inj,
    void* __restrict__ inj_out, void* __restrict__ down_out, u32 m, u32 k, u32 n_dn, u32 n_inj,
    float s1_dn, float s1_inj, float s2_inj, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u;
    u32 c0 = blockIdx.x << 7u, r0 = blockIdx.y << 7u;
    if (r0 >= m) return;

    __shared__ u32 sw[3][128][16];
    __shared__ u32 sx[3][128][16];
    u32 tr = tid >> 2u, tc = tid & 3u, tsw = hc_swiz(tr, tc, 3u);
    u32 m_base = wm << 5u, n_base = wn << 6u;

    float acc[4][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    u32 n_tot = n_dn + n_inj, gc0 = c0 + tr, gc1 = c0 + tr + 64u;
    bool w_ok0 = gc0 < n_tot, w_ok1 = gc1 < n_tot;
    const u16* w0_p = (gc0 < n_dn) ? (w_down + u64(gc0) * k + (tc << 3u))
        : (w_ok0 ? (w_inj + u64(gc0 - n_dn) * k + (tc << 3u)) : w_down);
    const u16* w1_p = (gc1 < n_dn) ? (w_down + u64(gc1) * k + (tc << 3u))
        : (w_ok1 ? (w_inj + u64(gc1 - n_dn) * k + (tc << 3u)) : w_down);

    bool x_ok0 = (r0 + tr < m), x_ok1 = (r0 + tr + 64u < m);
    u32 xr0 = x_ok0 ? (r0 + tr) : (m - 1u), xr1 = x_ok1 ? (r0 + tr + 64u) : (m - 1u);
    const u16* x_bf0 = static_cast<const u16*>(x_ptr) + u64(xr0) * k + (tc << 3u);
    const u16* x_bf1 = static_cast<const u16*>(x_ptr) + u64(xr1) * k + (tc << 3u);
    const float* x_f0 = static_cast<const float*>(x_ptr) + u64(xr0) * k + (tc << 3u);
    const float* x_f1 = static_cast<const float*>(x_ptr) + u64(xr1) * k + (tc << 3u);

    auto issue_stage = [&](u32 st, u32 s_idx) {
        u32 kb = s_idx << 5u;
        bool k_ok = (kb + (tc << 3u)) < k;
        u32 k_off = k_ok ? kb : 0u;
        hc_cp16(&sw[st][tr][tsw], w_ok0 ? (w0_p + k_off) : w_down, w_ok0 && k_ok);
        hc_cp16(&sw[st][tr + 64u][tsw], w_ok1 ? (w1_p + k_off) : w_down, w_ok1 && k_ok);
        if constexpr (X_IS_BF16) {
            hc_cp16(&sx[st][tr][tsw], x_bf0 + k_off, x_ok0 && k_ok);
            hc_cp16(&sx[st][tr + 64u][tsw], x_bf1 + k_off, x_ok1 && k_ok);
        } else {
            uint4 p0 = make_uint4(0u, 0u, 0u, 0u), p1 = p0;
            if (x_ok0 && k_ok) {
                const float* xp = x_f0 + kb;
                p0 = hc_pack_mma8(*reinterpret_cast<const float4*>(xp),
                                  *reinterpret_cast<const float4*>(xp + 4u));
            }
            *reinterpret_cast<uint4*>(&sx[st][tr][tsw]) = p0;
            if (x_ok1 && k_ok) {
                const float* xp = x_f1 + kb;
                p1 = hc_pack_mma8(*reinterpret_cast<const float4*>(xp),
                                  *reinterpret_cast<const float4*>(xp + 4u));
            }
            *reinterpret_cast<uint4*>(&sx[st][tr + 64u][tsw]) = p1;
        }
        matmul::cp_commit();
    };

    u32 steps = (k + 31u) >> 5u;
    if (steps > 0u) issue_stage(0u, 0u);
    if (steps > 1u) issue_stage(1u, 1u);

    for (u32 s = 0u; s < steps; s++) {
        u32 st = s % 3u;
        u32 nxt_s = s + 2u;
        if (nxt_s < steps) {
            issue_stage(nxt_s % 3u, nxt_s);
            hc_cp_wait2();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();

        hc_mma_tile<2u, 4u, 16u, 3u>(sx[st], sw[st], m_base, n_base, lane, acc);
        prim::block_sync();
    }

    bool inj_bf16 = (flags & 2u) != 0u;
    bool dn_bf16 = (flags & 4u) != 0u;

    auto emit_col = [&](u32 gc, u32 lr0, float v0, float v1) {
        if (gc < n_dn) {
            if (lr0 < m) {
                float x = v0 * s1_dn;
                hc_store1(down_out, u64(lr0) * n_dn + gc, x * hc_sig(x), dn_bf16);
            }
            if (lr0 + 1u < m) {
                float x = v1 * s1_dn;
                hc_store1(down_out, u64(lr0 + 1u) * n_dn + gc, x * hc_sig(x), dn_bf16);
            }
        } else if (gc < n_tot) {
            u32 ic = gc - n_dn;
            if (lr0 < m) {
                hc_store1(inj_out, u64(lr0) * n_inj + ic, s2_inj * hc_sig(v0 * s1_inj), inj_bf16);
            }
            if (lr0 + 1u < m) {
                hc_store1(inj_out, u64(lr0 + 1u) * n_inj + ic, s2_inj * hc_sig(v1 * s1_inj),
                          inj_bf16);
            }
        }
    };

#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 gc_a = c0 + n_base + (ni << 4u) + g;
        u32 gc_b = gc_a + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 lr0 = r0 + m_base + (mi << 3u) + (t << 1u);
            emit_col(gc_a, lr0, acc[ni][mi][0], acc[ni][mi][1]);
            emit_col(gc_b, lr0, acc[ni][mi][2], acc[ni][mi][3]);
        }
    }
}

union alignas(16) hum_smem {
    struct {
        u32 sw[2][128][32];
        u32 sx[2][64][32];
    } k;
    float out[64][132];
};

template <bool DOWN_BF16>
TESSERA_FN void hc_up_mix_body(
    const void* __restrict__ down_p, const u16* __restrict__ w_up, const void* __restrict__ hn_p,
    void* __restrict__ out_p, u32 m, u32 hidden, u32 k, bool hn_bf16, bool out_bf16, hum_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wm = warp >> 2u, wn = warp & 3u;
    u32 nb = hidden >> 5u, mb = (m + 63u) >> 6u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);

    u32 c0 = bx << 5u, r0 = by << 6u, n_base = wn << 5u, m_base = wm << 5u;
    u32 steps = (k + 63u) >> 6u, tr = tid >> 3u, tc = tid & 7u, tsw = hc_swiz(tr, tc, 7u);
    bool x_ok0 = (r0 + tr < m), x_ok1 = (r0 + tr + 32u < m);
    u32 xr0 = x_ok0 ? (r0 + tr) : (m - 1u), xr1 = x_ok1 ? (r0 + tr + 32u) : (m - 1u);

    float acc[2][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    auto issue_tile = [&](u32 st, u32 s_idx) {
        u32 kk = (s_idx << 6u) + (tc << 3u);
        bool k_ok = kk < k;
        u32 k_off = k_ok ? kk : 0u;
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u64 w_row = u64(h) * u64(hidden) + u64(c0 + tr);
            hc_cp16(&sm.k.sw[st][(h << 5u) + tr][tsw], w_up + w_row * k + k_off, k_ok);
        }
        if constexpr (DOWN_BF16) {
            const u16* x = static_cast<const u16*>(down_p);
            hc_cp16(&sm.k.sx[st][tr][tsw], x + u64(xr0) * k + k_off, x_ok0 && k_ok);
            hc_cp16(&sm.k.sx[st][tr + 32u][tsw], x + u64(xr1) * k + k_off, x_ok1 && k_ok);
        }
        matmul::cp_commit();
    };

    if (steps > 0u) {
        issue_tile(0u, 0u);
        if constexpr (!DOWN_BF16) {
            u32 kk = tc << 3u;
            bool k_ok = kk < k;
            const float* x = static_cast<const float*>(down_p);
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a0 = z, a1 = z, b0 = z, b1 = z;
            if (x_ok0 && k_ok) {
                const float* xp = x + u64(r0 + tr) * k + kk;
                a0 = *reinterpret_cast<const float4*>(xp);
                a1 = *reinterpret_cast<const float4*>(xp + 4u);
            }
            if (x_ok1 && k_ok) {
                const float* xp = x + u64(r0 + tr + 32u) * k + kk;
                b0 = *reinterpret_cast<const float4*>(xp);
                b1 = *reinterpret_cast<const float4*>(xp + 4u);
            }
            hc_write_pack_pair(sm.k.sx[0], tr, tsw, x_ok0 && k_ok, x_ok1 && k_ok, a0, a1, b0, b1);
        }
    }

    for (u32 s = 0u; s < steps; s++) {
        u32 st = s & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u < steps);
        if (has_nxt) {
            issue_tile(nxt, s + 1u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();

        float4 xv00 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), xv01 = xv00, xv10 = xv00, xv11 = xv00;
        u32 kn = ((s + 1u) << 6u) + (tc << 3u);
        bool kn_ok = has_nxt && (kn < k);
        if constexpr (!DOWN_BF16) {
            const float* x = static_cast<const float*>(down_p);
            if (kn_ok && x_ok0) {
                const float* xp = x + u64(r0 + tr) * k + kn;
                xv00 = *reinterpret_cast<const float4*>(xp);
                xv01 = *reinterpret_cast<const float4*>(xp + 4u);
            }
            if (kn_ok && x_ok1) {
                const float* xp = x + u64(r0 + tr + 32u) * k + kn;
                xv10 = *reinterpret_cast<const float4*>(xp);
                xv11 = *reinterpret_cast<const float4*>(xp + 4u);
            }
        }

        hc_mma_tile<4u, 2u, 32u, 7u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);

        if constexpr (!DOWN_BF16) {
            if (has_nxt) {
                hc_write_pack_pair(
                    sm.k.sx[nxt], tr, tsw, kn_ok && x_ok0, kn_ok && x_ok1, xv00, xv01, xv10, xv11);
            }
        }
        if (has_nxt) prim::block_sync();
    }

    prim::block_sync();
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 col0 = n_base + (ni << 4u) + g;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = m_base + (mi << 3u) + (t << 1u);
            sm.out[r][col0] = acc[ni][mi][0];
            sm.out[r + 1u][col0] = acc[ni][mi][1];
            sm.out[r][col0 + 8u] = acc[ni][mi][2];
            sm.out[r + 1u][col0 + 8u] = acc[ni][mi][3];
        }
    }
    prim::block_sync();

    u32 sr = tid >> 2u;
    u32 sc = (tid & 3u) << 3u;
    u32 row = r0 + sr;
    u32 col = c0 + sc;
    if (row < m) {
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        u64 hn_row = u64(row) * 4ull * u64(hidden) + u64(col);
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            float4 lg0 = *reinterpret_cast<const float4*>(&sm.out[sr][(h << 5u) + sc]);
            float4 lg1 = *reinterpret_cast<const float4*>(&sm.out[sr][(h << 5u) + sc + 4u]);
            float4 hv0, hv1;
            hc_ld_hn8(hn_p, hn_row + u64(h) * u64(hidden), hn_bf16, hv0, hv1);
            s0.x = fmaf(hv0.x, hc_sig(lg0.x), s0.x);
            s0.y = fmaf(hv0.y, hc_sig(lg0.y), s0.y);
            s0.z = fmaf(hv0.z, hc_sig(lg0.z), s0.z);
            s0.w = fmaf(hv0.w, hc_sig(lg0.w), s0.w);
            s1.x = fmaf(hv1.x, hc_sig(lg1.x), s1.x);
            s1.y = fmaf(hv1.y, hc_sig(lg1.y), s1.y);
            s1.z = fmaf(hv1.z, hc_sig(lg1.z), s1.z);
            s1.w = fmaf(hv1.w, hc_sig(lg1.w), s1.w);
        }
        s0.x *= 0.25f; s0.y *= 0.25f; s0.z *= 0.25f; s0.w *= 0.25f;
        s1.x *= 0.25f; s1.y *= 0.25f; s1.z *= 0.25f; s1.w *= 0.25f;
        hc_st_out8(out_p, u64(row) * u64(hidden) + u64(col), out_bf16, s0, s1);
    }
}
#elif defined(TESSERA_HIP)
TESSERA_FN u32 rocm_pack2(float a, float b) {
    u32 ba = __float_as_uint(a);
    u32 bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN prim::wmma_bf16 rocm_bf16_frag(const short row_p[64], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(prim::wmma_bf16, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(prim::wmma_bf16, v);
#endif
}

template <bool DOWN_BF16>
TESSERA_FN void rocm_up_mix(
    const void* __restrict__ down_p,
    const u16* __restrict__ w_up,
    const void* __restrict__ hn_p,
    void* __restrict__ out_p,
    u32 m,
    u32 hidden,
    u32 k,
    bool hn_bf16,
    bool out_bf16) {
    static_assert(HCM_THREADS == 256, "rocm_up_mix assumes 256 threads");
    alignas(16) __shared__ short s_x[64][64];
    alignas(16) __shared__ short s_w[128][64];

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm_id = warp >> 1u, wn_id = warp & 1u;
    u32 lane16 = lane & 15u, half_r = lane >> 4u;
    u32 c0 = blockIdx.x << 5u, r0 = blockIdx.y << 6u;
    if (r0 >= m) return;

    u32 x_tr = DOWN_BF16 ? (tid >> 3u) : (tid >> 4u);
    u32 x_tc = DOWN_BF16 ? ((tid & 7u) << 3u) : ((tid & 15u) << 2u);
    u32 w_tr = tid >> 3u, w_tc = (tid & 7u) << 3u;
    u32 lsw = (lane16 & 7u) << 3u;
    u32 xr = wm_id * 16u + lane16;
    u32 w_base = (wn_id << 6u) | lane16;

    prim::wmma_f32 acc[4] = {};
    float4 rx[4];
    uint4 rxb[2], rw[4];
    bool full_m = (r0 + 64u <= m);
    bool full_n = (c0 + 32u <= hidden);

    auto fetch = [&](u32 kb) {
        bool full_k = (kb + 64u <= k);
        if constexpr (DOWN_BF16) {
            const u16* xb = static_cast<const u16*>(down_p);
            if (full_m && full_k) {
                const u16* xp0 = xb + u64(r0 + x_tr) * k + kb + x_tc;
#pragma unroll
                for (u32 s = 0u; s < 2u; s++) {
                    rxb[s] = *reinterpret_cast<const uint4*>(xp0 + u64(s * 32u) * k);
                }
            } else {
#pragma unroll
                for (u32 s = 0u; s < 2u; s++) {
                    u32 row = r0 + s * 32u + x_tr, ck = kb + x_tc;
                    rxb[s] = (row < m && ck < k)
                        ? *reinterpret_cast<const uint4*>(xb + u64(row) * k + ck)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const float* xp = static_cast<const float*>(down_p);
            if (full_m && full_k) {
                const float* xp0 = xp + u64(r0 + x_tr) * k + kb + x_tc;
#pragma unroll
                for (u32 s = 0u; s < 4u; s++) {
                    rx[s] = *reinterpret_cast<const float4*>(xp0 + u64(s * 16u) * k);
                }
            } else {
#pragma unroll
                for (u32 s = 0u; s < 4u; s++) {
                    u32 row = r0 + s * 16u + x_tr, ck = kb + x_tc;
                    rx[s] = (row < m && ck < k)
                        ? *reinterpret_cast<const float4*>(xp + u64(row) * k + ck)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        if (full_n && full_k) {
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 cl = s * 32u + w_tr;
                u32 col = c0 + ((cl >> 6u) << 4u) + (cl & 15u);
                u32 hh = (cl >> 4u) & 3u;
                u64 wr = u64(hh) * u64(hidden) + u64(col);
                rw[s] = *reinterpret_cast<const uint4*>(w_up + wr * k + kb + w_tc);
            }
        } else {
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 cl = s * 32u + w_tr;
                u32 col = c0 + ((cl >> 6u) << 4u) + (cl & 15u);
                u32 hh = (cl >> 4u) & 3u, ck = kb + w_tc;
                u64 wr = u64(hh) * u64(hidden) + u64(col);
                rw[s] = (col < hidden && ck < k)
                    ? *reinterpret_cast<const uint4*>(w_up + wr * k + ck)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (k > 0u) fetch(0u);
    for (u32 kb = 0u; kb < k; kb += 64u) {
        if constexpr (DOWN_BF16) {
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                u32 rl = s * 32u + x_tr;
                *reinterpret_cast<uint4*>(&s_x[rl][x_tc ^ ((rl & 7u) << 3u)]) = rxb[s];
            }
        } else {
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 rl = s * 16u + x_tr;
                *reinterpret_cast<uint2*>(&s_x[rl][x_tc ^ ((rl & 7u) << 3u)]) = make_uint2(
                    rocm_pack2(rx[s].x, rx[s].y), rocm_pack2(rx[s].z, rx[s].w));
            }
        }
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            u32 cl = s * 32u + w_tr;
            *reinterpret_cast<uint4*>(&s_w[cl][w_tc ^ ((cl & 7u) << 3u)]) = rw[s];
        }
        prim::lds_barrier();
        bool has_nxt = kb + 64u < k;
        if (has_nxt) fetch(kb + 64u);
#pragma clang loop unroll(disable)
        for (u32 kk = 0u; kk < 64u; kk += 16u) {
            prim::wmma_bf16 xh = rocm_bf16_frag(s_x[xr], lsw, kk, lane);
#pragma unroll
            for (u32 hh = 0u; hh < 4u; hh++) {
                prim::wmma_bf16 wh = rocm_bf16_frag(s_w[w_base | (hh << 4u)], lsw, kk, lane);
                acc[hh] = prim::mma_bf16(acc[hh], xh, wh);
            }
        }
        if (has_nxt) prim::lds_barrier();
    }

    u32 col = c0 + (wn_id << 4u) + lane16;
    if (col < hidden) {
        u32 rm = r0 + (wm_id << 4u);
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 row = rm + prim::wmma_row(half_r, e);
            if (row < m) {
                u64 hb = u64(row) * 4ull * u64(hidden) + u64(col);
                float hv0, hv1, hv2, hv3;
                if (hn_bf16) {
                    const u16* hp = static_cast<const u16*>(hn_p) + hb;
                    hv0 = prim::from_bf16(q8_ld_hn1(hp));
                    hv1 = prim::from_bf16(q8_ld_hn1(hp + hidden));
                    hv2 = prim::from_bf16(q8_ld_hn1(hp + u64(hidden) * 2ull));
                    hv3 = prim::from_bf16(q8_ld_hn1(hp + u64(hidden) * 3ull));
                } else {
                    const float* hp = static_cast<const float*>(hn_p) + hb;
                    hv0 = q8_ld_hn1(hp);
                    hv1 = q8_ld_hn1(hp + hidden);
                    hv2 = q8_ld_hn1(hp + u64(hidden) * 2ull);
                    hv3 = q8_ld_hn1(hp + u64(hidden) * 3ull);
                }
                float sum = fmaf(hv3, q8_sig(acc[3][e]),
                            fmaf(hv2, q8_sig(acc[2][e]),
                            fmaf(hv1, q8_sig(acc[1][e]), hv0 * q8_sig(acc[0][e]))));
                hc_store1(out_p, u64(row) * u64(hidden) + u64(col), sum * 0.25f, out_bf16);
            }
        }
    }
}
#endif

TESSERA_FN uint4 hc_ld_u4_nc(const u16* p) {
    u32 d[4];
    mma::ld_nc_v4(reinterpret_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

TESSERA_FN float hc_dot8_w(uint4 w, float4 x0, float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16u), x0.x,
               fmaf(__uint_as_float(w.x & 0xFFFF0000u), x0.y,
                    fmaf(__uint_as_float(w.y << 16u), x0.z,
                         fmaf(__uint_as_float(w.y & 0xFFFF0000u), x0.w, acc))));
    return fmaf(__uint_as_float(w.z << 16u), x1.x,
                fmaf(__uint_as_float(w.z & 0xFFFF0000u), x1.y,
                     fmaf(__uint_as_float(w.w << 16u), x1.z,
                          fmaf(__uint_as_float(w.w & 0xFFFF0000u), x1.w, acc))));
}

template <bool DOWN_BF16>
TESSERA_FN float hc_dot8_m1(uint4 w, const void* down_p, u32 i, float acc) {
    float4 x0, x1;
    if constexpr (DOWN_BF16) {
#if defined(TESSERA_CUDA)
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(down_p) + i));
#else
        uint4 xv = *reinterpret_cast<const uint4*>(static_cast<const u16*>(down_p) + i);
#endif
        hc_unpack8(xv, x0, x1);
    } else {
        const float* dp = static_cast<const float*>(down_p) + i;
#if defined(TESSERA_CUDA)
        x0 = __ldg(reinterpret_cast<const float4*>(dp));
        x1 = __ldg(reinterpret_cast<const float4*>(dp + 4u));
#else
        x0 = *reinterpret_cast<const float4*>(dp);
        x1 = *reinterpret_cast<const float4*>(dp + 4u);
#endif
    }
    return hc_dot8_w(w, x0, x1, acc);
}

template <bool DOWN_BF16>
TESSERA_FN void hc_up_mix_dec_m1_body(
    const void* __restrict__ down_p,
    const u16* __restrict__ w_up,
    const void* __restrict__ hn_p,
    void* __restrict__ out_p,
    u32 hidden,
    u32 k,
    bool hn_bf16,
    bool out_bf16) {
    static_assert(HCM_THREADS == 256, "hc_up_mix_dec_m1 assumes 256 threads (8 warps)");
    __shared__ float sm[4][2];
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 h = warp >> 1u;
    u32 ec = warp & 1u;
    u32 c0 = blockIdx.x << 1u;
    u32 col = c0 + ec;

    const u16* wp = w_up + (u64(h) * u64(hidden) + u64(col)) * u64(k);
    float acc = 0.0f;
    for (u32 kb = 0u; kb < k; kb += 512u) {
        u32 i0 = kb + (lane << 3u);
        u32 i1 = i0 + 256u;
        bool ok0 = i0 < k;
        bool ok1 = i1 < k;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = w0;
        if (ok0) w0 = hc_ld_u4_nc(wp + i0);
        if (ok1) w1 = hc_ld_u4_nc(wp + i1);
        if (ok0) acc = hc_dot8_m1<DOWN_BF16>(w0, down_p, i0, acc);
        if (ok1) acc = hc_dot8_m1<DOWN_BF16>(w1, down_p, i1, acc);
    }

#if defined(TESSERA_CUDA)
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
#else
    acc = prim::wave_sum_f32(acc);
#endif
    if (lane == 0u) {
        u64 hi = u64(h) * u64(hidden) + u64(col);
        float hv = hn_bf16 ? prim::from_bf16(static_cast<const u16*>(hn_p)[hi])
                           : static_cast<const float*>(hn_p)[hi];
        sm[h][ec] = hv * hc_sig(acc);
    }
    prim::block_sync();

    if (tid < 2u) {
        float sum = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        hc_store1(out_p, u64(c0 + tid), sum * 0.25f, out_bf16);
    }
}

template <bool DOWN_BF16, u32 MR>
TESSERA_FN void hc_up_mix_dec_body(
    const void* __restrict__ down_p,
    const u16* __restrict__ w_up,
    const void* __restrict__ hn_p,
    void* __restrict__ out_p,
    u32 m,
    u32 hidden,
    u32 k,
    bool hn_bf16,
    bool out_bf16) {
    static_assert(HCM_THREADS == 256, "hc_up_mix_dec assumes 256 threads (8 warps)");
#if defined(TESSERA_HIP) && defined(__GFX12__)
    __shared__ union alignas(16) {
        float sx[MR][256];
        float sm[MR][4][8];
    } sh;
    auto& sm = sh.sm;
#else
    __shared__ float sm[MR][4][8];
#endif
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 h = lane >> 3u;
    u32 s = lane & 7u;
    u32 c0 = blockIdx.x << 3u;
    u32 col = c0 + warp;

    float acc[MR];
#pragma unroll
    for (u32 r = 0u; r < MR; r++) acc[r] = 0.0f;

    const u16* wp = w_up + (u64(h) * u64(hidden) + u64(col)) * u64(k);
#if defined(TESSERA_HIP) && defined(__GFX12__)
    if (k == 256u && m == MR) {
        // Stage [MR][256] down_p and prefetch 4 weight uint4s.
        u32 wbase = s << 3u;
        uint4 wv0 = hc_ld_u4_cs(wp + wbase);
        uint4 wv1 = hc_ld_u4_cs(wp + wbase + 64u);
        uint4 wv2 = hc_ld_u4_cs(wp + wbase + 128u);
        uint4 wv3 = hc_ld_u4_cs(wp + wbase + 192u);
        if constexpr (DOWN_BF16) {
            u32 sr = tid >> 5u, sc = (tid & 31u) << 3u;
            if (sr < MR) {
                float4 a, b;
                hc_unpack8(*reinterpret_cast<const uint4*>(
                               static_cast<const u16*>(down_p) + u64(sr) * 256u + sc),
                           a, b);
                *reinterpret_cast<float4*>(&sh.sx[sr][sc]) = a;
                *reinterpret_cast<float4*>(&sh.sx[sr][sc + 4u]) = b;
            }
        } else {
            u32 sr0 = tid >> 6u, sc = (tid & 63u) << 2u;
            const float* dp = static_cast<const float*>(down_p);
            for (u32 sr = sr0; sr < MR; sr += 4u) {
                *reinterpret_cast<float4*>(&sh.sx[sr][sc]) =
                    *reinterpret_cast<const float4*>(dp + u64(sr) * 256u + sc);
            }
        }
        prim::block_sync();
        uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) {
            float4 w0, w1;
            hc_unpack8(wvs[step], w0, w1);
            u32 kk = step * 64u + wbase;
#pragma unroll
            for (u32 r = 0u; r < MR; r++) {
                float4 x0 = *reinterpret_cast<const float4*>(&sh.sx[r][kk]);
                float4 x1 = *reinterpret_cast<const float4*>(&sh.sx[r][kk + 4u]);
                acc[r] = hc_dot8(x0, x1, w0, w1, acc[r]);
            }
        }
        prim::block_sync();
    } else
#endif
    {
        for (u32 kb = 0u; kb < k; kb += 64u) {
            u32 kk = kb + (s << 3u);
            if (kk < k) {
                float4 w0, w1;
                hc_unpack8(hc_ld_u4_cs(wp + kk), w0, w1);
#pragma unroll
                for (u32 r = 0u; r < MR; r++) {
                    if (r < m) {
                        u64 doff = u64(r) * u64(k) + u64(kk);
                        float4 x0, x1;
                        if constexpr (DOWN_BF16) {
#if defined(TESSERA_CUDA)
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                static_cast<const u16*>(down_p) + doff));
#else
                            uint4 xv = *reinterpret_cast<const uint4*>(
                                static_cast<const u16*>(down_p) + doff);
#endif
                            hc_unpack8(xv, x0, x1);
                        } else {
                            const float* dp = static_cast<const float*>(down_p) + doff;
#if defined(TESSERA_CUDA)
                            x0 = __ldg(reinterpret_cast<const float4*>(dp));
                            x1 = __ldg(reinterpret_cast<const float4*>(dp + 4u));
#else
                            x0 = *reinterpret_cast<const float4*>(dp);
                            x1 = *reinterpret_cast<const float4*>(dp + 4u);
#endif
                        }
                        acc[r] = hc_dot8(x0, x1, w0, w1, acc[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (u32 r = 0u; r < MR; r++) {
        if (r < m) {
            float v = acc[r];
#if defined(TESSERA_CUDA)
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
#elif defined(TESSERA_HIP) && defined(__GFX12__)
            v += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0xb1, 0xf, 0xf, true));
            v += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x4e, 0xf, 0xf, true));
            v += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), 0x141, 0xf, 0xf, true));
#else
            v += __shfl_down(v, 4);
            v += __shfl_down(v, 2);
            v += __shfl_down(v, 1);
#endif
            if (s == 0u) sm[r][h][warp] = v;
        }
    }
    prim::block_sync();

    u32 row = tid >> 3u;
    u32 ec = tid & 7u;
    if (row < m) {
        u32 c = c0 + ec;
        float sum = 0.0f;
#pragma unroll
        for (u32 hh = 0u; hh < 4u; hh++) {
            u64 hi = (u64(row) * 4ull + u64(hh)) * u64(hidden) + u64(c);
            float hv = hn_bf16 ? prim::from_bf16(static_cast<const u16*>(hn_p)[hi])
                               : static_cast<const float*>(hn_p)[hi];
            sum = fmaf(hv, hc_sig(sm[row][hh][ec]), sum);
        }
        hc_store1(out_p, u64(row) * u64(hidden) + u64(c), sum * 0.25f, out_bf16);
    }
}

}  // namespace

#if defined(TESSERA_CUDA)
#define HC_DOWN_INJ_DEF(NAME, DB)                                                                 \
    extern "C" __global__ __launch_bounds__(HCM_THREADS, HCM_GROUPS) void NAME(                   \
        const void* __restrict__ x, const u16* __restrict__ w_down,                               \
        const u16* __restrict__ w_inj, void* __restrict__ inj_out, void* __restrict__ down_out,   \
        u32 m, u32 k, u32 n_dn, u32 n_inj, float s1_dn, float s1_inj, float s2_inj, u32 flags) {  \
        TESSERA_PDL(); hc_down_inj_body<DB>(                                                      \
            x, w_down, w_inj, inj_out, down_out, m, k, n_dn, n_inj, s1_dn, s1_inj, s2_inj,        \
            flags);                                                                               \
    }

#define HC_UP_DEF(NAME, DB)                                                                       \
    extern "C" __global__ __launch_bounds__(HCM_THREADS, HCM_GROUPS) void NAME(                   \
        const void* __restrict__ down_p, const u16* __restrict__ w_up,                            \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        TESSERA_PDL(); __shared__ hum_smem sm;                                                    \
        hc_up_mix_body<DB>(                                                                       \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u,      \
            sm);                                                                                  \
    }

HC_DOWN_INJ_DEF(cuda_hc_down_inject_bf16, true)
HC_DOWN_INJ_DEF(cuda_hc_down_inject_f32, false)
HC_UP_DEF(cuda_hc_up_mix_f32, false)
HC_UP_DEF(cuda_hc_up_mix_bf16, true)

#ifndef HCM_DEC_GROUPS
#define HCM_DEC_GROUPS HCM_GROUPS
#endif
#define HC_UP_DEC_BOUNDS __launch_bounds__(HCM_THREADS, HCM_DEC_GROUPS)
#elif defined(HCM_DEC_WAVES)
#define HC_UP_DEC_BOUNDS __launch_bounds__(HCM_THREADS) __attribute__((amdgpu_waves_per_eu(HCM_DEC_WAVES, 16)))
#else
#define HC_UP_DEC_BOUNDS __launch_bounds__(HCM_THREADS)
#endif

#if defined(TESSERA_HIP)
#define HC_UP_ROCM_DEF(NAME, DB)                                                                  \
    extern "C" __global__ HC_UP_DEC_BOUNDS void NAME(                                             \
        const void* __restrict__ down_p, const u16* __restrict__ w_up,                            \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        rocm_up_mix<DB>(                                                                          \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);     \
    }
HC_UP_ROCM_DEF(cuda_hc_up_mix_f32, false)
HC_UP_ROCM_DEF(cuda_hc_up_mix_bf16, true)
#undef HC_UP_ROCM_DEF
#endif

#define HC_UP_DEC_M1_DEF(NAME, DB)                                                                \
    extern "C" __global__ HC_UP_DEC_BOUNDS void NAME(                                             \
        const void* __restrict__ down_p, const u16* __restrict__ w_up,                            \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        TESSERA_PDL(); (void)m;                                                                   \
        hc_up_mix_dec_m1_body<DB>(                                                                \
            down_p, w_up, hn_p, out_p, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);        \
    }

#define HC_UP_DEC_DEF(NAME, DB, MR)                                                               \
    extern "C" __global__ HC_UP_DEC_BOUNDS void NAME(                                             \
        const void* __restrict__ down_p, const u16* __restrict__ w_up,                            \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        TESSERA_PDL(); hc_up_mix_dec_body<DB, MR>(                                                \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);     \
    }

HC_UP_DEC_M1_DEF(cuda_hc_up_mix_dec_f32_m1, false)
HC_UP_DEC_DEF(cuda_hc_up_mix_dec_f32_m8, false, 8u)
HC_UP_DEC_M1_DEF(cuda_hc_up_mix_dec_bf16_m1, true)
HC_UP_DEC_DEF(cuda_hc_up_mix_dec_bf16_m8, true, 8u)
HC_UP_DEC_DEF(cuda_hc_up_mix_dec_bf16_m16, true, 16u)

#if defined(TESSERA_CUDA)
#undef HC_DOWN_INJ_DEF
#undef HC_UP_DEF
#endif
#undef HC_UP_DEC_BOUNDS
#undef HC_UP_DEC_M1_DEF
#undef HC_UP_DEC_DEF

#endif  // defined(TESSERA_CUDA) || defined(TESSERA_HIP)
