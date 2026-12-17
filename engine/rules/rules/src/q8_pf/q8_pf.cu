// Narrow-N ROCm Q8_0 prefill WMMA GEMM.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(Q8PF_WAVES)
#define Q8PF_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(Q8PF_WAVES, 16)))
#else
#define Q8PF_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

constexpr u32 Q8PF_BN = 256u;
constexpr u32 Q8PF_BK = 32u;
constexpr u32 Q8PF_BLK = 34u;

struct alignas(4) Q8U4 {
    u32 x, y, z, w;
};

TESSERA_FN uint4 q8pf_unpack8(u32 a, u32 b, f16x2 vsc) {
    f16x2 vbias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    auto p2 = [&](u32 u, u32 sel) {
        u32 bits = __builtin_amdgcn_perm(0x00640064u, u, sel);
        return __builtin_bit_cast(u32, (__builtin_bit_cast(f16x2, bits) + vbias) * vsc);
    };
    u32 xa = a ^ 0x80808080u, xb = b ^ 0x80808080u;
    return make_uint4(p2(xa, 0x04010400u), p2(xa, 0x04030402u), p2(xb, 0x04010400u),
                      p2(xb, 0x04030402u));
}

TESSERA_FN void q8pf_load_blk(const u8* w, u64 bidx, u64 total_blks, u16& sc, uint4& q0,
                              uint4& q1) {
    const u8* bp = w + bidx * Q8PF_BLK;
    if ((bidx & 1ull) != 0ull) {
        sc = *reinterpret_cast<const u16*>(bp);
        Q8U4 m0 = *reinterpret_cast<const Q8U4*>(bp + 2u);
        Q8U4 m1 = *reinterpret_cast<const Q8U4*>(bp + 18u);
        q0 = make_uint4(m0.x, m0.y, m0.z, m0.w);
        q1 = make_uint4(m1.x, m1.y, m1.z, m1.w);
    } else if (bidx + 1ull < total_blks) {
        u32 h0 = *reinterpret_cast<const u32*>(bp);
        Q8U4 m0 = *reinterpret_cast<const Q8U4*>(bp + 4u);
        Q8U4 m1 = *reinterpret_cast<const Q8U4*>(bp + 20u);
        sc = static_cast<u16>(h0);
        q0 = make_uint4(__builtin_amdgcn_alignbyte(m0.x, h0, 2u),
                        __builtin_amdgcn_alignbyte(m0.y, m0.x, 2u),
                        __builtin_amdgcn_alignbyte(m0.z, m0.y, 2u),
                        __builtin_amdgcn_alignbyte(m0.w, m0.z, 2u));
        q1 = make_uint4(__builtin_amdgcn_alignbyte(m1.x, m0.w, 2u),
                        __builtin_amdgcn_alignbyte(m1.y, m1.x, 2u),
                        __builtin_amdgcn_alignbyte(m1.z, m1.y, 2u),
                        __builtin_amdgcn_alignbyte(m1.w, m1.z, 2u));
    } else {
        __builtin_memcpy(&sc, bp, 2u);
        __builtin_memcpy(&q0, bp + 2u, 16u);
        __builtin_memcpy(&q1, bp + 18u, 16u);
    }
}

TESSERA_FN u32 q8pf_swiz(u32 idx) {
    return ((idx >> 1u) & 3u) << 3u;
}

TESSERA_FN u32 q8pf_pack2(float a, float b) {
    float ca = __builtin_amdgcn_fmed3f(a, -65504.0f, 65504.0f);
    float cb = __builtin_amdgcn_fmed3f(b, -65504.0f, 65504.0f);
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(ca, cb));
}

TESSERA_FN f16_frag q8pf_load_frag(const short row_p[Q8PF_BK], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(f16_frag, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(f16_frag, v);
#endif
}

TESSERA_FN void q8pf_unpack_blk(u16 rw_sc, uint4 rw0, uint4 rw1, short* row_dst, u32 k0, u32 rsw) {
    _Float16 hsc = __builtin_bit_cast(_Float16, rw_sc);
    f16x2 vsc = {hsc, hsc};
    u32 ws[8] = {rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w};
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        *reinterpret_cast<uint4*>(&row_dst[(k0 + q * 8u) ^ rsw]) =
            q8pf_unpack8(ws[q * 2u], ws[q * 2u + 1u], vsc);
    }
}

TESSERA_FN void q8pf_store_w(u16 rw_sc, uint4 rw0, uint4 rw1, short s_w[Q8PF_BN][Q8PF_BK], u32 tid) {
    q8pf_unpack_blk(rw_sc, rw0, rw1, s_w[tid], 0u, q8pf_swiz(tid));
}

TESSERA_FN float q8pf_act(float v, u32 mode, float a, float b) {
    if (mode == 1u) {
        float x = v * a;
        return x / (1.0f + expf(-x));
    }
    if (mode == 2u) return b / (1.0f + expf(-(v * a)));
    if (mode == 3u) return tanhf(v * a);
    return v;
}

template <u32 BM>
TESSERA_FN void q8pf_run(const float* __restrict__ x, const u8* __restrict__ w,
                         float* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, float a, float b) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = blockIdx.y * BM, c0 = blockIdx.x * Q8PF_BN, ng = k >> 5u;

    constexpr u32 WARPS_N = (BM == 16u) ? 8u : 4u;
    constexpr u32 WARPS_M = 8u / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = Q8PF_BN / (WARPS_N * 16u);
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 lane16 = lane & 15u, sw = q8pf_swiz(lane16);

    alignas(16) __shared__ short s_x[BM][Q8PF_BK];
    alignas(16) __shared__ short s_w[Q8PF_BN][Q8PF_BK];
    v8f acc[WM][WN] = {};

    u32 col = c0 + tid;
    bool col_ok = col < n;
    u64 w_b0 = u64(col) * ng;
    u64 total_blks = u64(n) * ng;
    bool full_m = r0 + BM <= m;

    u16 rw_sc = 0u;
    uint4 rw0 = make_uint4(0u, 0u, 0u, 0u), rw1 = make_uint4(0u, 0u, 0u, 0u);
    float2 rx16 = make_float2(0.0f, 0.0f);
    float4 rx4[BM >= 64u ? 2u : 1u];

    auto fetch = [&](u32 g) {
        u32 kb = g << 5u;
        if constexpr (BM == 16u) {
            u32 row = r0 + (tid >> 4u), ck = kb + ((tid & 15u) << 1u);
            rx16 = (full_m || row < m) ? *reinterpret_cast<const float2*>(x + u64(row) * k + ck)
                                       : make_float2(0.0f, 0.0f);
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 row = r0 + s * 32u + tr;
                rx4[s] = (full_m || row < m)
                    ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (col_ok) {
            q8pf_load_blk(w, w_b0 + g, total_blks, rw_sc, rw0, rw1);
        } else {
            rw_sc = 0u;
            rw0 = rw1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store = [&]() {
        if constexpr (BM == 16u) {
            u32 rl = tid >> 4u, tc = (tid & 15u) << 1u;
            *reinterpret_cast<u32*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) = q8pf_pack2(rx16.x, rx16.y);
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 rl = s * 32u + tr;
                *reinterpret_cast<uint2*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) =
                    make_uint2(q8pf_pack2(rx4[s].x, rx4[s].y), q8pf_pack2(rx4[s].z, rx4[s].w));
            }
        }
        q8pf_store_w(rw_sc, rw0, rw1, s_w, tid);
    };

    if (ng > 0u) {
        fetch(0u);
        store();
        prim::lds_barrier();
        for (u32 g = 0u; g < ng; g++) {
            if (g + 1u < ng) fetch(g + 1u);
#pragma unroll
            for (u32 kk = 0u; kk < Q8PF_BK; kk += 16u) {
                f16_frag xa[WM];
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
                    xa[mi] = q8pf_load_frag(s_x[(wm_id * WM + mi) * 16u + lane16], sw, kk, lane);
                }
#pragma unroll
                for (u32 ni = 0u; ni < WN; ni++) {
                    f16_frag wb = q8pf_load_frag(s_w[(wn_id * WN + ni) * 16u + lane16], sw, kk, lane);
#pragma unroll
                    for (u32 mi = 0u; mi < WM; mi++) {
                        acc[mi][ni] = prim::mma_f16(acc[mi][ni], xa[mi], wb);
                    }
                }
            }
            if (g + 1u < ng) {
                prim::lds_barrier();
                store();
                prim::lds_barrier();
            }
        }
    }

    u32 half_r = lane >> 4u;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 oc = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (oc < n) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    if (row < m) {
                        float v = acc[mi][ni][e];
                        y[u64(row) * n + oc] = (mode == 0u) ? v : q8pf_act(v, mode, a, b);
                    }
                }
            }
        }
    }
}

}  // namespace

#define Q8PF_ENTRY(BM)                                                                            \
    extern "C" __global__ Q8PF_BOUNDS(256) void rocm_q8_pf_bn256_m##BM(                           \
        const float* x, const u8* w, float* y, u32 m, u32 n, u32 k, u32 mode, float a, float b) { \
        q8pf_run<BM##u>(x, w, y, m, n, k, mode, a, b);                                            \
    }

Q8PF_ENTRY(16)
Q8PF_ENTRY(32)
Q8PF_ENTRY(64)

namespace {

constexpr u32 Q8MPF_BK = 64u;

TESSERA_FN u32 q8mpf_swiz(u32 idx) {
    return (idx & 7u) << 3u;
}

TESSERA_FN void q8mpf_swizzle(u32 group_m, u32& bm, u32& bn) {
    if (group_m <= 1u) {
        bn = blockIdx.x;
        bm = blockIdx.y;
        return;
    }
    u32 lin = blockIdx.y * gridDim.x + blockIdx.x;
    u32 m_tiles = gridDim.y, n_tiles = gridDim.x;
    u32 grp_sz = group_m * n_tiles;
    u32 grp = lin / grp_sz, rem = lin - grp * grp_sz;
    u32 m0 = grp * group_m;
    u32 gm = (m_tiles - m0 < group_m) ? (m_tiles - m0) : group_m;
    u32 q = rem / gm;
    bn = (grp & 1u) ? ((n_tiles - 1u) - q) : q;
    bm = m0 + (rem - q * gm);
}

template <u32 BN, u32 THREADS>
TESSERA_FN void q8mpf_stage_w(const Q8U4 rw[2], const u32 rtail[2], short s_w[BN][Q8MPF_BK],
                              u32 tid, u32 lane) {
    constexpr u32 CSTEP = THREADS >> 2u;
    u32 q4 = tid & 3u, cl0 = tid >> 2u;
#pragma unroll
    for (u32 s = 0u; s < 2u; s++) {
        Q8U4 v = rw[s];
        u32 nxt = __shfl_down(v.x, 1, 32);
        u32 sc_raw = (q4 == 0u) ? (v.x & 0xFFFFu) : ((q4 == 2u) ? (v.x >> 16u) : 0u);
        u32 sc_b = __shfl(sc_raw, static_cast<int>(lane & ~1u), 32);
        _Float16 hsc = __builtin_bit_cast(_Float16, static_cast<u16>(sc_b));
        f16x2 vsc = {hsc, hsc};
        u32 w0, w1, w2, w3;
        if (q4 < 2u) {
            w0 = __builtin_amdgcn_alignbyte(v.y, v.x, 2u);
            w1 = __builtin_amdgcn_alignbyte(v.z, v.y, 2u);
            w2 = __builtin_amdgcn_alignbyte(v.w, v.z, 2u);
            w3 = __builtin_amdgcn_alignbyte(nxt, v.w, 2u);
        } else {
            w0 = v.y;
            w1 = v.z;
            w2 = v.w;
            w3 = (q4 == 3u) ? rtail[s] : nxt;
        }
        u32 cl = s * CSTEP + cl0, rsw = q8mpf_swiz(cl);
        *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u) ^ rsw]) = q8pf_unpack8(w0, w1, vsc);
        *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u + 8u) ^ rsw]) = q8pf_unpack8(w2, w3, vsc);
    }
}

template <u32 BM, u32 X_ROWS, u32 X_S>
TESSERA_FN void q8mpf_stage_x(const float4 rx[X_S], short s_x[BM][Q8MPF_BK], u32 tid) {
    u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < X_S; s++) {
        u32 rl = s * X_ROWS + tr;
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ q8mpf_swiz(rl)]) =
            make_uint2(q8pf_pack2(rx[s].x, rx[s].y), q8pf_pack2(rx[s].z, rx[s].w));
    }
}

template <u32 BM, u32 BN, u32 THREADS, u32 WARPS_N, u32 WM, u32 WN>
TESSERA_FN void q8mpf_run(
    const float* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt,
    const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2,
    const u8* __restrict__ w3, const u8* __restrict__ w4, const u8* __restrict__ w5,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float* __restrict__ y3, float* __restrict__ y4, float* __restrict__ y5,
    u32 te0, u32 te1, u32 te2, u32 te3, u32 te4, u32 te5,
    u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5,
    u32 md0, u32 md1, u32 md2, u32 md3, u32 md4, u32 md5,
    float a0, float a1, float a2, float a3, float a4, float a5,
    float b0, float b1, float b2, float b3, float b4, float b5) {
    u32 bm, bn;
    q8mpf_swizzle(group_m, bm, bn);

    const u8* ws[6] = {w0, w1, w2, w3, w4, w5};
    float* ys[6] = {y0, y1, y2, y3, y4, y5};
    u32 tes[6] = {te0, te1, te2, te3, te4, te5};
    u32 ns[6] = {n0, n1, n2, n3, n4, n5};
    u32 mds[6] = {md0, md1, md2, md3, md4, md5};
    float as[6] = {a0, a1, a2, a3, a4, a5};
    float bs[6] = {b0, b1, b2, b3, b4, b5};

    u32 idx = 0u, prev_t = 0u;
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        if (i < count && bn >= tes[i]) {
            idx = i + 1u;
            prev_t = tes[i];
        }
    }
    if (idx >= count) return;

    const u8* __restrict__ w = ws[idx];
    float* __restrict__ y = ys[idx];
    u32 n = ns[idx], mode = mds[idx];
    float pa = as[idx], pb = bs[idx];

    constexpr u32 X_ROWS = THREADS / 16u;
    constexpr u32 X_S = BM / X_ROWS;
    constexpr u32 W_CSTEP = THREADS >> 2u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = bm * BM, c0 = (bn - prev_t) * BN, ng = k >> 5u;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N, lane16 = lane & 15u;
    u32 sw = q8mpf_swiz(lane16);
    u32 q4 = tid & 3u, cl0 = tid >> 2u;

    v8f acc[WM][WN] = {};
    alignas(16) __shared__ short s_x[BM][Q8MPF_BK];
    alignas(16) __shared__ short s_w[BN][Q8MPF_BK];

    if (ng > 0u) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        float4 rx[X_S];
        Q8U4 rw[2];
        u32 rtail[2];
        u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;

        auto fetch = [&](u32 gb) {
            u32 kb = gb << 5u;
#pragma unroll
            for (u32 s = 0u; s < X_S; s++) {
                u32 row = r0 + s * X_ROWS + tr;
                rx[s] = (full_m || row < m)
                    ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                u32 col = c0 + s * W_CSTEP + cl0;
                if (full_n || col < n) {
                    const u8* bp = w + (u64(col) * ng + gb) * Q8PF_BLK;
                    rw[s] = *reinterpret_cast<const Q8U4*>(bp + (q4 << 4u));
                    rtail[s] = (q4 == 3u) ? *reinterpret_cast<const u32*>(bp + 64u) : 0u;
                } else {
                    rw[s] = {0u, 0u, 0u, 0u};
                    rtail[s] = 0u;
                }
            }
        };

        fetch(0u);
        q8mpf_stage_x<BM, X_ROWS, X_S>(rx, s_x, tid);
        q8mpf_stage_w<BN, THREADS>(rw, rtail, s_w, tid, lane);
        prim::lds_barrier();

        for (u32 g = 0u; g < ng; g += 2u) {
            if (g + 2u < ng) fetch(g + 2u);
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < Q8MPF_BK; kk += 16u) {
                prim::wmma_kstep<WM, WN, true>(s_x, s_w, wm_id, wn_id, lane, sw, kk, acc);
            }
            if (g + 2u < ng) {
                prim::lds_barrier();
                q8mpf_stage_x<BM, X_ROWS, X_S>(rx, s_x, tid);
                q8mpf_stage_w<BN, THREADS>(rw, rtail, s_w, tid, lane);
                prim::lds_barrier();
            }
        }
    }

    u32 half_r = lane >> 4u;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 oc = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (oc < n) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    if (row < m) {
                        float v = acc[mi][ni][e];
                        if (mode != 0u) v = q8pf_act(v, mode, pa, pb);
                        u64 off = u64(row) * n + oc;
                        if (use_nt != 0u) __builtin_nontemporal_store(v, y + off);
                        else y[off] = v;
                    }
                }
            }
        }
    }
}

}  // namespace

#define Q8MPF_ENTRY(NAME, BM, BN, THREADS, WARPS_N, WM, WN)                                        \
    extern "C" __global__ Q8PF_BOUNDS(THREADS) void NAME(                                          \
        const float* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt,             \
        const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2,           \
        const u8* __restrict__ w3, const u8* __restrict__ w4, const u8* __restrict__ w5,           \
        float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,                    \
        float* __restrict__ y3, float* __restrict__ y4, float* __restrict__ y5,                    \
        u32 te0, u32 te1, u32 te2, u32 te3, u32 te4, u32 te5,                                      \
        u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5,                                            \
        u32 md0, u32 md1, u32 md2, u32 md3, u32 md4, u32 md5,                                      \
        float a0, float a1, float a2, float a3, float a4, float a5,                                \
        float b0, float b1, float b2, float b3, float b4, float b5) {                              \
        q8mpf_run<BM##u, BN##u, THREADS##u, WARPS_N##u, WM##u, WN##u>(                             \
            x, count, m, k, group_m, use_nt, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5,       \
            te0, te1, te2, te3, te4, te5, n0, n1, n2, n3, n4, n5, md0, md1, md2, md3, md4, md5,    \
            a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5);                                       \
    }

Q8MPF_ENTRY(rocm_q8mpf_r64x128, 64, 128, 256, 4, 2, 2)
Q8MPF_ENTRY(rocm_q8mpf_r16x64, 16, 64, 128, 4, 1, 1)
Q8MPF_ENTRY(rocm_q8mpf_r16x32, 16, 32, 64, 2, 1, 1)

#undef Q8MPF_ENTRY
#undef Q8PF_ENTRY
#undef Q8PF_BOUNDS

#endif  // defined(TESSERA_HIP)
