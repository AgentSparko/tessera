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
    f16x2 vbias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    u32 ws[8] = {rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w};
    auto p2 = [&](u32 u, u32 sel) {
        u32 bits = __builtin_amdgcn_perm(0x00640064u, u, sel);
        return __builtin_bit_cast(u32, (__builtin_bit_cast(f16x2, bits) + vbias) * vsc);
    };
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 a = ws[q * 2u] ^ 0x80808080u, b = ws[q * 2u + 1u] ^ 0x80808080u;
        *reinterpret_cast<uint4*>(&row_dst[(k0 + q * 8u) ^ rsw]) =
            make_uint4(p2(a, 0x04010400u), p2(a, 0x04030402u), p2(b, 0x04010400u),
                       p2(b, 0x04030402u));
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
    const u8* w_base = col_ok ? (w + u64(col) * ng * Q8PF_BLK) : nullptr;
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
            const u8* bp = w_base + u64(g) * Q8PF_BLK;
            __builtin_memcpy(&rw_sc, bp, 2u);
            __builtin_memcpy(&rw0, bp + 2u, 16u);
            __builtin_memcpy(&rw1, bp + 18u, 16u);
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
typedef float q8_f32x4 __attribute__((ext_vector_type(4)));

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
    bn = rem / gm;
    bm = m0 + (rem - bn * gm);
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

template <u32 WM, u32 WN, u32 EPI_STRIDE>
TESSERA_FN void q8mpf_store(const v8f acc[WM][WN], float epi[16u][EPI_STRIDE],
                            float* __restrict__ y, u32 r0, u32 c0, u32 wm_id, u32 wn_id, u32 m,
                            u32 n, u32 mode, float pa, float pb, bool use_nt, u32 lane) {
    constexpr u32 EPI_W = WN * 16u;
    constexpr u32 VEC_C = EPI_W / 4u;
    constexpr u32 R_STEP = 32u / VEC_C;
    u32 half_r = lane >> 4u, lane16 = lane & 15u;
    u32 r_lane = lane / VEC_C, c_off = (lane % VEC_C) << 2u;
    u32 cn = c0 + wn_id * EPI_W + c_off;
    bool aligned4 = ((n & 3u) == 0u) && (cn + 4u <= n);

    for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                float v = acc[mi][ni][e];
                if (mode != 0u) v = q8pf_act(v, mode, pa, pb);
                epi[prim::wmma_row(half_r, e)][ni * 16u + lane16] = v;
            }
        }
        prim::lds_wait();

        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 rs = 0u; rs < 16u; rs += R_STEP) {
            u32 rl = rs + r_lane;
            u32 row = rm + rl;
            if (row < m && cn < n) {
                q8_f32x4 fv = *reinterpret_cast<const q8_f32x4*>(&epi[rl][c_off]);
                float* yp = y + u64(row) * n + cn;
                if (aligned4) {
                    if (use_nt) __builtin_nontemporal_store(fv, reinterpret_cast<q8_f32x4*>(yp));
                    else *reinterpret_cast<q8_f32x4*>(yp) = fv;
                } else {
                    float vals[4] = {fv[0], fv[1], fv[2], fv[3]};
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        if (cn + j < n) yp[j] = vals[j];
                    }
                }
            }
        }
        if (mi + 1u < WM) prim::lds_wait();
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
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = bm * BM, c0 = (bn - prev_t) * BN, ng = k >> 5u;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N, lane16 = lane & 15u;
    u32 sw = q8mpf_swiz(lane16);
    u32 cl = tid >> 1u, part = tid & 1u, col = c0 + cl, k0 = part << 5u;
    u32 rsw = q8mpf_swiz(cl);

    constexpr u32 WARPS = THREADS / 32u;
    constexpr u32 EPI_STRIDE = WN * 16u + 4u;
    union Smem {
        struct {
            short x[BM][Q8MPF_BK];
            short w[BN][Q8MPF_BK];
        } t;
        float epi[WARPS][16u][EPI_STRIDE];
    };
    alignas(16) __shared__ Smem sm;
    static_assert(sizeof(sm.epi) <= sizeof(sm.t));
    v8f acc[WM][WN] = {};

    if (ng > 0u) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        float4 rx[X_S];
        uint4 rw0 = make_uint4(0u, 0u, 0u, 0u), rw1 = make_uint4(0u, 0u, 0u, 0u);
        u16 rw_sc = 0u;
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
            u32 g = gb + part;
            if ((full_n && gb + 2u <= ng) || (col < n && g < ng)) {
                const u8* bp = w + (u64(col) * ng + g) * Q8PF_BLK;
                __builtin_memcpy(&rw_sc, bp, 2u);
                __builtin_memcpy(&rw0, bp + 2u, 16u);
                __builtin_memcpy(&rw1, bp + 18u, 16u);
            } else {
                rw_sc = 0u;
                rw0 = rw1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        fetch(0u);
        q8mpf_stage_x<BM, X_ROWS, X_S>(rx, sm.t.x, tid);
        q8pf_unpack_blk(rw_sc, rw0, rw1, sm.t.w[cl], k0, rsw);
        prim::lds_barrier();

        for (u32 g = 0u; g < ng; g += 2u) {
            if (g + 2u < ng) fetch(g + 2u);
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < Q8MPF_BK; kk += 16u) {
                prim::wmma_kstep<WM, WN, true>(sm.t.x, sm.t.w, wm_id, wn_id, lane, sw, kk, acc);
            }
            if (g + 2u < ng) {
                prim::lds_barrier();
                q8mpf_stage_x<BM, X_ROWS, X_S>(rx, sm.t.x, tid);
                q8pf_unpack_blk(rw_sc, rw0, rw1, sm.t.w[cl], k0, rsw);
                prim::lds_barrier();
            }
        }
    }

    prim::lds_barrier();
    q8mpf_store<WM, WN, EPI_STRIDE>(acc, sm.epi[warp], y, r0, c0, wm_id, wn_id, m, n, mode, pa, pb,
                                    use_nt != 0u, lane);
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

Q8MPF_ENTRY(rocm_q8mpf_r128x128, 128, 128, 256, 4, 4, 2)
Q8MPF_ENTRY(rocm_q8mpf_r64x128, 64, 128, 256, 4, 2, 2)
Q8MPF_ENTRY(rocm_q8mpf_r16x64, 16, 64, 128, 4, 1, 1)
Q8MPF_ENTRY(rocm_q8mpf_r16x32, 16, 32, 64, 2, 1, 1)

#undef Q8MPF_ENTRY
#undef Q8PF_ENTRY
#undef Q8PF_BOUNDS

#endif  // defined(TESSERA_HIP)
