// RDNA 3/3.5/4 HIP double-buffered BK=32 WMMA near convolution.

#include <tessera/1/core>
#include <tessera/1/epilogue>

using namespace tessera;

#if defined(TESSERA_HIP)

#ifndef ROCM_NEAR_T128
#define ROCM_NEAR_T128 128u
#endif
#ifndef ROCM_NEAR_T256
#define ROCM_NEAR_T256 256u
#endif
#if defined(ROCM_NEAR_WAVES) && ROCM_NEAR_WAVES > 0
#define ROCM_NEAR_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_NEAR_WAVES, 16)))
#else
#define ROCM_NEAR_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
using bf16_frag = prim::wmma_bf16;

TESSERA_FN u32 pack2_bf16(float a, float b) {
    u32 ba = __float_as_uint(a), bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN _Float16 clamp_f16(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

TESSERA_FN u32 pack2_f16(float a, float b) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(u32, f16x2{clamp_f16(a), clamp_f16(b)});
}

TESSERA_FN float load_io_1(const u8* p, u64 idx, u32 fmt) {
    if (fmt == 0u) return reinterpret_cast<const float*>(p)[idx];
    if (fmt == 1u) return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return static_cast<float>(__builtin_bit_cast(_Float16, reinterpret_cast<const u16*>(p)[idx]));
}

TESSERA_FN void store_y_1(u8* p, u64 idx, float v, u32 fmt) {
    if (fmt == 0u) reinterpret_cast<float*>(p)[idx] = v;
    else if (fmt == 1u) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<u16*>(p)[idx] = __builtin_bit_cast(u16, clamp_f16(v));
}

template <bool F16>
TESSERA_FN uint2 load_x4_packed(const u8* base, u64 idx, u32 x_fmt) {
    if constexpr (F16) {
        if (x_fmt == 2u) {
            return *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(base) + idx);
        }
    } else {
        if (x_fmt == 1u) {
            return *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(base) + idx);
        }
    }
    if (x_fmt == 0u) {
        float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + idx);
        u32 p0 = F16 ? pack2_f16(f.x, f.y) : pack2_bf16(f.x, f.y);
        u32 p1 = F16 ? pack2_f16(f.z, f.w) : pack2_bf16(f.z, f.w);
        return make_uint2(p0, p1);
    }
    float f0 = load_io_1(base, idx, x_fmt), f1 = load_io_1(base, idx + 1u, x_fmt);
    float f2 = load_io_1(base, idx + 2u, x_fmt), f3 = load_io_1(base, idx + 3u, x_fmt);
    u32 p0 = F16 ? pack2_f16(f0, f1) : pack2_bf16(f0, f1);
    u32 p1 = F16 ? pack2_f16(f2, f3) : pack2_bf16(f2, f3);
    return make_uint2(p0, p1);
}

template <bool F16> struct NearFrag { using type = bf16_frag; };
template <> struct NearFrag<true> { using type = f16_frag; };

TESSERA_FN u32 swiz32(u32 idx) {
    return ((idx >> 1u) & 3u) << 3u;
}

template <typename V>
TESSERA_FN V load_frag32(const short row_p[32], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(V, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(V, v);
#endif
}

TESSERA_FN float load_bias(u32 mode, const u8* __restrict__ other,
                           const u8* __restrict__ bias_p, u32 col) {
    u32 code = epi::code(mode);
    u32 b_fmt = (mode >> 14u) & 3u;
    if (b_fmt == 0u && epi::bias_bf16(mode)) b_fmt = 1u;
    const u8* src = epi::per_col(code) ? other : (code == EPI_BIAS_ADD ? bias_p : nullptr);
    if (!src) return 0.0f;
    return load_io_1(src, u64(col), b_fmt);
}

template <u32 WM, u32 WN, u32 BM, u32 BN, bool F16>
TESSERA_FN void wmma_k32(const short s_x[BM][32], const short s_w[BN][32], u32 wm_id, u32 wn_id,
                         u32 lane, u32 sw, v8f (&acc)[WM][WN]) {
    using frag_t = typename NearFrag<F16>::type;
    u32 lane16 = lane & 15u;
#pragma unroll
    for (u32 kk = 0u; kk < 32u; kk += 16u) {
        frag_t wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = load_frag32<frag_t>(s_w[lc], sw, kk, lane);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            frag_t xh = load_frag32<frag_t>(s_x[lr], sw, kk, lane);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                if constexpr (F16) acc[mi][ni] = prim::mma_f16(acc[mi][ni], xh, wf[ni]);
                else acc[mi][ni] = prim::mma_bf16(acc[mi][ni], xh, wf[ni]);
            }
        }
    }
}

template <u32 WM, u32 WN, bool ADD_OTHER>
TESSERA_FN void store_bias(const v8f acc[WM][WN], const u8* __restrict__ other,
                           const u8* __restrict__ bias_p, u8* __restrict__ y, u32 r0, u32 c0,
                           u32 wm_id, u32 wn_id, u32 m, u32 n, u32 mode, u32 half_r, u32 lane16) {
    u32 y_fmt = (mode >> 10u) & 3u, o_fmt = (mode >> 12u) & 3u;
    float bv[WN];
#pragma unroll
    for (u32 ni = 0u; ni < WN; ni++) {
        u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
        bv[ni] = col < n ? load_bias(mode, other, bias_p, col) : 0.0f;
    }
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (col >= n) continue;
            float ov[8];
            if constexpr (ADD_OTHER) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    ov[e] = row < m ? load_io_1(other, u64(row) * n + col, o_fmt) : 0.0f;
                }
            }
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 row = rm + prim::wmma_row(half_r, e);
                if (row < m) {
                    float v = acc[mi][ni][e] + bv[ni];
                    if constexpr (ADD_OTHER) v += ov[e];
                    store_y_1(y, u64(row) * n + col, v, y_fmt);
                }
            }
        }
    }
}

template <u32 WM, u32 WN>
TESSERA_FN void store_out(const v8f acc[WM][WN], const u8* __restrict__ other,
                          const u8* __restrict__ bias_p, u8* __restrict__ y, u32 r0, u32 c0,
                          u32 wm_id, u32 wn_id, u32 m, u32 n, u32 mode, u32 lane) {
    u32 half_r = lane >> 4u, lane16 = lane & 15u, code = epi::code(mode);
    u32 y_fmt = (mode >> 10u) & 3u, o_fmt = (mode >> 12u) & 3u;
    if (code == 0u) {
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
                if (col >= n) continue;
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    if (row < m) store_y_1(y, u64(row) * n + col, acc[mi][ni][e], y_fmt);
                }
            }
        }
        return;
    }
    if (code == EPI_BIAS) {
        store_bias<WM, WN, false>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, half_r,
                                  lane16);
        return;
    }
    if (code == EPI_BIAS_ADD || code == EPI_ADD) {
        store_bias<WM, WN, true>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, half_r,
                                 lane16);
        return;
    }
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (col >= n) continue;
            float bv = load_bias(mode, other, bias_p, col);
#pragma clang loop unroll(disable)
            for (u32 e = 0u; e < 8u; e++) {
                u32 row = rm + prim::wmma_row(half_r, e);
                if (row < m) {
                    u64 idx = u64(row) * n + col;
                    float o = bv;
                    if (epi::per_out(code)) {
                        float oe = load_io_1(other, idx, o_fmt);
                        o = code == EPI_BIAS_ADD ? bv + oe : oe;
                    }
                    store_y_1(y, idx, epi::apply(acc[mi][ni][e], code, o), y_fmt);
                }
            }
        }
    }
}

template <u32 BM, u32 BN, u32 NT, bool F16>
TESSERA_FN void near_run(const u8* __restrict__ x, const u16* __restrict__ w,
                         const u32* __restrict__ ids, const u8* __restrict__ pre,
                         const u8* __restrict__ other, const u8* __restrict__ bias_p,
                         u8* __restrict__ y, u32 m, u32 n, u32 k, u32 pixels, u32 in_pixels,
                         u32 cin, u32 taps, u32 pre_pixels, u32 mode) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 bm = blockIdx.y, bn = blockIdx.x;
    if constexpr (BM >= 64u) {
        u32 tm = gridDim.y, tn = gridDim.x;
        if (tm >= 2u && tn >= 2u) {
            u32 lin = bm * tn + bn, gt = 3u * tm, g = lin / gt, rem = lin % gt;
            u32 gw = (g * 3u + 3u <= tn) ? 3u : (tn - g * 3u);
            bm = rem / gw;
            if (g & 1u) bm = (tm - 1u) - bm;
            bn = g * 3u + (rem % gw);
        }
    }
    u32 r0 = bm * BM, c0 = bn * BN, x_fmt = (mode >> 8u) & 3u;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BM <= 32u || BN == 128u) ? 4u : 2u;
    constexpr u32 WM = BM / ((WARPS / WN_W) * 16u), WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W, wn_id = warp % WN_W, sw = swiz32(lane & 15u);
    v8f acc[WM][WN] = {};
    alignas(16) __shared__ short s_x[2][BM][32];
    alignas(16) __shared__ short s_w[2][BN][32];

    constexpr u32 RSTEP = NT / 8u, SX = BM / RSTEP;
    constexpr u32 CSTEP = NT / 4u, SW = BN / CSTEP;
    u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
    u32 wr = tid >> 2u, wc = (tid & 3u) << 3u;
    u32 body = in_pixels - pre_pixels;
    u32 id_off[SX], base_b[SX], batch_s[SX];
    bool rok[SX];
#pragma unroll
    for (u32 s = 0u; s < SX; s++) {
        u32 row = r0 + s * RSTEP + tr;
        rok[s] = row < m;
        u32 b = row / pixels, p = row - b * pixels;
        id_off[s] = p * taps;
        batch_s[s] = b;
        base_b[s] = b * body;
    }

    if ((cin & 31u) == 0u) {
        u32 steps = k >> 5u, c_steps = cin >> 5u;
        uint2 rx[SX];
        uint4 rw[SW];
        auto fetch = [&](u32 si, u32 tap, u32 ci) {
            u32 coff = (ci << 5u) + tc, kb = si << 5u;
#pragma unroll
            for (u32 s = 0u; s < SX; s++) {
                u32 id = rok[s] ? ids[id_off[s] + tap] : in_pixels;
                if (id < in_pixels) {
                    const u8* base = (pre_pixels > 0u && id < pre_pixels) ? pre : x;
                    u64 idx = (pre_pixels > 0u && id < pre_pixels)
                                  ? (u64(batch_s[s] * pre_pixels + id) * cin + coff)
                                  : (u64(base_b[s] + (id - pre_pixels)) * cin + coff);
                    rx[s] = load_x4_packed<F16>(base, idx, x_fmt);
                } else {
                    rx[s] = make_uint2(0u, 0u);
                }
            }
#pragma unroll
            for (u32 s = 0u; s < SW; s++) {
                u32 col = c0 + s * CSTEP + wr;
                rw[s] = (col < n) ? *reinterpret_cast<const uint4*>(w + u64(col) * k + kb + wc)
                                  : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store = [&](u32 buf) {
#pragma unroll
            for (u32 s = 0u; s < SX; s++) {
                u32 rl = s * RSTEP + tr, rsw = swiz32(rl);
                *reinterpret_cast<uint2*>(&s_x[buf][rl][tc ^ rsw]) = rx[s];
            }
#pragma unroll
            for (u32 s = 0u; s < SW; s++) {
                u32 cl = s * CSTEP + wr, csw = swiz32(cl);
                *reinterpret_cast<uint4*>(&s_w[buf][cl][wc ^ csw]) = rw[s];
            }
        };
        if (steps > 0u) {
            u32 tap = 0u, ci = 0u;
            fetch(0u, 0u, 0u);
            store(0u);
            prim::lds_barrier();
            u32 cur = 0u;
            for (u32 si = 0u; si < steps; si++) {
                u32 nxt = cur ^ 1u;
                if (si + 1u < steps) {
                    if (++ci == c_steps) { ci = 0u; tap++; }
                    fetch(si + 1u, tap, ci);
                }
                wmma_k32<WM, WN, BM, BN, F16>(s_x[cur], s_w[cur], wm_id, wn_id, lane, sw, acc);
                if (si + 1u < steps) {
                    store(nxt);
                    prim::lds_barrier();
                }
                cur = nxt;
            }
        }
    } else {
        u32 steps = (k + 31u) >> 5u;
        bool cin4 = (cin & 3u) == 0u;
        bool cin3 = (cin == 3u && k < 16384u);
        bool k8 = (k & 7u) == 0u;
        for (u32 si = 0u; si < steps; si++) {
            u32 kb = si << 5u, kk0 = kb + tc;
#pragma unroll
            for (u32 s = 0u; s < SX; s++) {
                u32 rl = s * RSTEP + tr, rsw = swiz32(rl);
                uint2 xv = make_uint2(0u, 0u);
                if (rok[s] && kk0 < k) {
                    if (cin4) {
                        u32 tap = kk0 / cin, coff = kk0 - tap * cin;
                        u32 id = ids[id_off[s] + tap];
                        if (id < in_pixels) {
                            const u8* base = (pre_pixels > 0u && id < pre_pixels) ? pre : x;
                            u64 idx = (pre_pixels > 0u && id < pre_pixels)
                                          ? (u64(batch_s[s] * pre_pixels + id) * cin + coff)
                                          : (u64(base_b[s] + (id - pre_pixels)) * cin + coff);
                            xv = load_x4_packed<F16>(base, idx, x_fmt);
                        }
                    } else {
                        float fv[4] = {};
#pragma unroll
                        for (u32 j = 0u; j < 4u; j++) {
                            u32 kk = kk0 + j;
                            if (kk < k) {
                                u32 tap = cin3 ? ((kk * 0x5556u) >> 16u) : (kk / cin);
                                u32 ch = kk - tap * cin;
                                u32 id = ids[id_off[s] + tap];
                                if (id < in_pixels) {
                                    const u8* base = (pre_pixels > 0u && id < pre_pixels) ? pre : x;
                                    u64 idx = (pre_pixels > 0u && id < pre_pixels)
                                                  ? (u64(batch_s[s] * pre_pixels + id) * cin + ch)
                                                  : (u64(base_b[s] + (id - pre_pixels)) * cin + ch);
                                    fv[j] = load_io_1(base, idx, x_fmt);
                                }
                            }
                        }
                        u32 p0 = F16 ? pack2_f16(fv[0], fv[1]) : pack2_bf16(fv[0], fv[1]);
                        u32 p1 = F16 ? pack2_f16(fv[2], fv[3]) : pack2_bf16(fv[2], fv[3]);
                        xv = make_uint2(p0, p1);
                    }
                }
                *reinterpret_cast<uint2*>(&s_x[0][rl][tc ^ rsw]) = xv;
            }
#pragma unroll
            for (u32 s = 0u; s < SW; s++) {
                u32 cl = s * CSTEP + wr, csw = swiz32(cl), col = c0 + cl;
                u32 wk0 = kb + wc;
                uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                if (col < n && wk0 < k) {
                    const u16* wp = w + u64(col) * k + wk0;
                    if (k8) {
                        wv = *reinterpret_cast<const uint4*>(wp);
                    } else {
                        u16 h[8] = {};
#pragma unroll
                        for (u32 j = 0u; j < 8u; j++) h[j] = (wk0 + j < k) ? wp[j] : 0u;
                        wv = make_uint4(
                            u32(h[0]) | (u32(h[1]) << 16u), u32(h[2]) | (u32(h[3]) << 16u),
                            u32(h[4]) | (u32(h[5]) << 16u), u32(h[6]) | (u32(h[7]) << 16u));
                    }
                }
                *reinterpret_cast<uint4*>(&s_w[0][cl][wc ^ csw]) = wv;
            }
            prim::lds_barrier();
            wmma_k32<WM, WN, BM, BN, F16>(s_x[0], s_w[0], wm_id, wn_id, lane, sw, acc);
            if (si + 1u < steps) prim::lds_barrier();
        }
    }
    store_out<WM, WN>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, lane);
}

}  // namespace

#define ROCM_NEAR_DEF(NAME, BM, BN, NT, F16)                                                     \
    extern "C" __global__ ROCM_NEAR_BOUNDS(NT) void NAME(                                        \
        const u8* x, const u16* w, const u32* ids, const u8* pre, const u8* other,               \
        const u8* bias_p, u8* y, u32 m, u32 n, u32 k, u32 pixels, u32 in_pixels, u32 cin,        \
        u32 taps, u32 pre_pixels, u32 mode) {                                                    \
        near_run<BM, BN, NT, F16>(x, w, ids, pre, other, bias_p, y, m, n, k, pixels, in_pixels,  \
                                  cin, taps, pre_pixels, mode);                                  \
    }

#define ROCM_NEAR_PAIR(FNAME, BNAME, BM, BN, NT)  \
    ROCM_NEAR_DEF(FNAME, BM, BN, NT, true)        \
    ROCM_NEAR_DEF(BNAME, BM, BN, NT, false)

ROCM_NEAR_PAIR(rocm_near_f16_r16, rocm_near_bf16_r16, 16u, 64u, ROCM_NEAR_T128)
ROCM_NEAR_PAIR(rocm_near_f16_r32, rocm_near_bf16_r32, 32u, 64u, ROCM_NEAR_T128)
ROCM_NEAR_PAIR(rocm_near_f16_r64, rocm_near_bf16_r64, 64u, 64u, ROCM_NEAR_T128)
ROCM_NEAR_PAIR(rocm_near_f16_r64x128, rocm_near_bf16_r64x128, 64u, 128u, ROCM_NEAR_T256)
ROCM_NEAR_PAIR(rocm_near_f16_r128, rocm_near_bf16_r128, 128u, 128u, ROCM_NEAR_T256)
#undef ROCM_NEAR_PAIR
#undef ROCM_NEAR_DEF
#undef ROCM_NEAR_BOUNDS
#endif
