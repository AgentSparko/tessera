// Multi-output ROCm BF16 prefill WMMA GEMM sharing one activation.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(BMPF_WAVES)
#define BMPF_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(BMPF_WAVES, 16)))
#else
#define BMPF_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

using v8f = prim::wmma_f32;
typedef float bmpf_f32x4 __attribute__((ext_vector_type(4)));
typedef u32 bmpf_u32x2 __attribute__((ext_vector_type(2)));

constexpr u32 BMPF_BK = 64u;

TESSERA_FN u32 bmpf_swiz(u32 idx) {
    return (idx & 7u) << 3u;
}

TESSERA_FN u32 bmpf_pack2(float a, float b) {
    u32 ba = __float_as_uint(a), bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN float bmpf_act(float v, u32 mode, float a, float b) {
    if (mode == 1u) {
        float x = v * a;
        return x / (1.0f + expf(-x));
    }
    if (mode == 2u) return b / (1.0f + expf(-(v * a)));
    if (mode == 3u) return tanhf(v * a);
    return v;
}

TESSERA_FN void bmpf_swizzle(u32 group_m, u32& bm, u32& bn) {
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

template <u32 BN, u32 NT>
TESSERA_FN void bmpf_fetch_w(const u16* w, uint4 rw[BN / (NT / 8u)], u32 c0, u32 kb, u32 n, u32 k,
                             u32 tid, bool full_n, bool full_k) {
    constexpr u32 CSTEP = NT / 8u;
    u32 wr = tid >> 3u, wc = (tid & 7u) << 3u;
    u32 ck = kb + wc;
    if (full_n && full_k) {
#pragma unroll
        for (u32 s = 0u; s < BN / CSTEP; s++) {
            rw[s] = *reinterpret_cast<const uint4*>(w + u64(c0 + s * CSTEP + wr) * k + ck);
        }
        return;
    }
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 col = c0 + s * CSTEP + wr;
        rw[s] = (col < n && ck < k) ? *reinterpret_cast<const uint4*>(w + u64(col) * k + ck)
                                    : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 BN, u32 NT>
TESSERA_FN void bmpf_store_w(const uint4 rw[BN / (NT / 8u)], short s_w[BN][BMPF_BK], u32 tid) {
    constexpr u32 CSTEP = NT / 8u;
    u32 wr = tid >> 3u, wc = (tid & 7u) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 cl = s * CSTEP + wr;
        *reinterpret_cast<uint4*>(&s_w[cl][wc ^ bmpf_swiz(cl)]) = rw[s];
    }
}

template <u32 BM, u32 NT>
TESSERA_FN void bmpf_fetch_xf32(const float* x, float4 rx[BM / (NT / 16u)], u32 r0, u32 kb, u32 m,
                                u32 k, u32 tid, bool full_m, bool full_k) {
    constexpr u32 RSTEP = NT / 16u;
    u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;
    u32 ck = kb + tc;
    if (full_m && full_k) {
#pragma unroll
        for (u32 s = 0u; s < BM / RSTEP; s++) {
            rx[s] = *reinterpret_cast<const float4*>(x + u64(r0 + s * RSTEP + tr) * k + ck);
        }
        return;
    }
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 row = r0 + s * RSTEP + tr;
        rx[s] = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <u32 BM, u32 NT>
TESSERA_FN void bmpf_store_xf32(const float4 rx[BM / (NT / 16u)], short s_x[BM][BMPF_BK], u32 tid) {
    constexpr u32 RSTEP = NT / 16u;
    u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ bmpf_swiz(rl)]) =
            make_uint2(bmpf_pack2(rx[s].x, rx[s].y), bmpf_pack2(rx[s].z, rx[s].w));
    }
}

template <u32 BM, u32 NT, bool X_BF16>
struct BmpfXTile {
    uint4 rx[BM / (NT / 8u)];
    TESSERA_FN void fetch(const void* x, u32 r0, u32 kb, u32 m, u32 k, u32 tid, bool full_m,
                          bool full_k) {
        bmpf_fetch_w<BM, NT>(static_cast<const u16*>(x), rx, r0, kb, m, k, tid, full_m, full_k);
    }
    TESSERA_FN void store(short s_x[BM][BMPF_BK], u32 tid) const {
        bmpf_store_w<BM, NT>(rx, s_x, tid);
    }
};

template <u32 BM, u32 NT>
struct BmpfXTile<BM, NT, false> {
    float4 rx[BM / (NT / 16u)];
    TESSERA_FN void fetch(const void* x, u32 r0, u32 kb, u32 m, u32 k, u32 tid, bool full_m,
                          bool full_k) {
        bmpf_fetch_xf32<BM, NT>(static_cast<const float*>(x), rx, r0, kb, m, k, tid, full_m,
                                full_k);
    }
    TESSERA_FN void store(short s_x[BM][BMPF_BK], u32 tid) const {
        bmpf_store_xf32<BM, NT>(rx, s_x, tid);
    }
};

template <u32 WM, u32 WN, u32 EPI_STRIDE>
TESSERA_FN void bmpf_epilogue(const v8f acc[WM][WN], float epi[16u][EPI_STRIDE], u8* __restrict__ y,
                              u32 r0, u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n, u32 mode,
                              float pa, float pb, bool y_bf16, bool use_nt, u32 lane) {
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
                if (mode != 0u) v = bmpf_act(v, mode, pa, pb);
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
                bmpf_f32x4 fv = *reinterpret_cast<const bmpf_f32x4*>(&epi[rl][c_off]);
                if (y_bf16) {
                    u16* yp = reinterpret_cast<u16*>(y) + u64(row) * n + cn;
                    if (aligned4) {
                        bmpf_u32x2 pv = {bmpf_pack2(fv[0], fv[1]), bmpf_pack2(fv[2], fv[3])};
                        if (use_nt) __builtin_nontemporal_store(pv, reinterpret_cast<bmpf_u32x2*>(yp));
                        else *reinterpret_cast<bmpf_u32x2*>(yp) = pv;
                    } else {
                        float vals[4] = {fv[0], fv[1], fv[2], fv[3]};
#pragma unroll
                        for (u32 j = 0u; j < 4u; j++) {
                            if (cn + j < n) yp[j] = prim::to_bf16(vals[j]);
                        }
                    }
                } else {
                    float* yp = reinterpret_cast<float*>(y) + u64(row) * n + cn;
                    if (aligned4) {
                        if (use_nt) __builtin_nontemporal_store(fv, reinterpret_cast<bmpf_f32x4*>(yp));
                        else *reinterpret_cast<bmpf_f32x4*>(yp) = fv;
                    } else {
                        float vals[4] = {fv[0], fv[1], fv[2], fv[3]};
#pragma unroll
                        for (u32 j = 0u; j < 4u; j++) {
                            if (cn + j < n) yp[j] = vals[j];
                        }
                    }
                }
            }
        }
        if (mi + 1u < WM) prim::lds_wait();
    }
}

template <u32 BM, u32 BN, u32 THREADS, u32 WARPS_N, u32 WM, u32 WN, bool X_BF16>
TESSERA_FN void bmpf_run(
    const void* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt, u32 y_mask,
    const u16* __restrict__ w0, const u16* __restrict__ w1, const u16* __restrict__ w2,
    const u16* __restrict__ w3, const u16* __restrict__ w4, const u16* __restrict__ w5,
    u8* __restrict__ y0, u8* __restrict__ y1, u8* __restrict__ y2, u8* __restrict__ y3,
    u8* __restrict__ y4, u8* __restrict__ y5, u32 te0, u32 te1, u32 te2, u32 te3, u32 te4, u32 te5,
    u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 md0, u32 md1, u32 md2, u32 md3, u32 md4,
    u32 md5, float a0, float a1, float a2, float a3, float a4, float a5, float b0, float b1,
    float b2, float b3, float b4, float b5) {
    u32 bm, bn;
    bmpf_swizzle(group_m, bm, bn);

    const u16* ws[6] = {w0, w1, w2, w3, w4, w5};
    u8* ys[6] = {y0, y1, y2, y3, y4, y5};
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

    const u16* __restrict__ w = ws[idx];
    u8* __restrict__ y = ys[idx];
    u32 n = ns[idx], mode = mds[idx];
    float pa = as[idx], pb = bs[idx];
    bool y_bf16 = ((y_mask >> idx) & 1u) != 0u;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = bm * BM, c0 = (bn - prev_t) * BN;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 sw = bmpf_swiz(lane & 15u);

    constexpr u32 WARPS = THREADS / 32u;
    constexpr u32 EPI_STRIDE = WN * 16u + 4u;
    union Smem {
        struct {
            short x[BM][BMPF_BK];
            short w[BN][BMPF_BK];
        } t;
        float epi[WARPS][16u][EPI_STRIDE];
    };
    alignas(16) __shared__ Smem sm;
    static_assert(sizeof(sm.epi) <= sizeof(sm.t));

    v8f acc[WM][WN] = {};
    u32 k_steps = (k + BMPF_BK - 1u) / BMPF_BK;

    if (k_steps > 0u) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        uint4 rw[BN / (THREADS / 8u)];
        BmpfXTile<BM, THREADS, X_BF16> xt;
        bool fk0 = (BMPF_BK <= k);
        xt.fetch(x, r0, 0u, m, k, tid, full_m, fk0);
        bmpf_fetch_w<BN, THREADS>(w, rw, c0, 0u, n, k, tid, full_n, fk0);
        xt.store(sm.t.x, tid);
        bmpf_store_w<BN, THREADS>(rw, sm.t.w, tid);
        prim::lds_barrier();
        for (u32 st = 0u; st < k_steps; st++) {
            if (st + 1u < k_steps) {
                u32 kb = (st + 1u) * BMPF_BK;
                bool fk = (kb + BMPF_BK <= k);
                xt.fetch(x, r0, kb, m, k, tid, full_m, fk);
                bmpf_fetch_w<BN, THREADS>(w, rw, c0, kb, n, k, tid, full_n, fk);
            }
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < BMPF_BK; kk += 16u) {
                prim::wmma_kstep<WM, WN, false>(sm.t.x, sm.t.w, wm_id, wn_id, lane, sw, kk, acc);
            }
            if (st + 1u < k_steps) {
                prim::lds_barrier();
                xt.store(sm.t.x, tid);
                bmpf_store_w<BN, THREADS>(rw, sm.t.w, tid);
                prim::lds_barrier();
            }
        }
    }

    prim::lds_barrier();
    bmpf_epilogue<WM, WN, EPI_STRIDE>(acc, sm.epi[warp], y, r0, c0, wm_id, wn_id, m, n, mode, pa,
                                      pb, y_bf16, use_nt != 0u, lane);
}

}  // namespace

#define BMPF_ENTRY(NAME, BM, BN, THREADS, WARPS_N, WM, WN, XBF)                                    \
    extern "C" __global__ BMPF_BOUNDS(THREADS) void NAME(                                          \
        const void* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt, u32 y_mask,  \
        const u16* __restrict__ w0, const u16* __restrict__ w1, const u16* __restrict__ w2,        \
        const u16* __restrict__ w3, const u16* __restrict__ w4, const u16* __restrict__ w5,        \
        u8* __restrict__ y0, u8* __restrict__ y1, u8* __restrict__ y2, u8* __restrict__ y3,        \
        u8* __restrict__ y4, u8* __restrict__ y5, u32 te0, u32 te1, u32 te2, u32 te3, u32 te4,     \
        u32 te5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 md0, u32 md1, u32 md2,        \
        u32 md3, u32 md4, u32 md5, float a0, float a1, float a2, float a3, float a4, float a5,     \
        float b0, float b1, float b2, float b3, float b4, float b5) {                              \
        bmpf_run<BM##u, BN##u, THREADS##u, WARPS_N##u, WM##u, WN##u, XBF>(                         \
            x, count, m, k, group_m, use_nt, y_mask, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4,   \
            y5, te0, te1, te2, te3, te4, te5, n0, n1, n2, n3, n4, n5, md0, md1, md2, md3, md4,     \
            md5, a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5);                                  \
    }

BMPF_ENTRY(rocm_bmpf_r128x128_f32x, 128, 128, 256, 4, 4, 2, false)
BMPF_ENTRY(rocm_bmpf_r128x128_bf16x, 128, 128, 256, 4, 4, 2, true)
BMPF_ENTRY(rocm_bmpf_r64x128_f32x, 64, 128, 256, 4, 2, 2, false)
BMPF_ENTRY(rocm_bmpf_r64x128_bf16x, 64, 128, 256, 4, 2, 2, true)
BMPF_ENTRY(rocm_bmpf_r64x64_f32x, 64, 64, 128, 2, 2, 2, false)
BMPF_ENTRY(rocm_bmpf_r64x64_bf16x, 64, 64, 128, 2, 2, 2, true)
BMPF_ENTRY(rocm_bmpf_r32x64_f32x, 32, 64, 128, 4, 2, 1, false)
BMPF_ENTRY(rocm_bmpf_r32x64_bf16x, 32, 64, 128, 4, 2, 1, true)

#undef BMPF_ENTRY
#undef BMPF_BOUNDS

#endif  // defined(TESSERA_HIP)
