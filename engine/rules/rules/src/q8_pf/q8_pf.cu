// Narrow-N and multi-output ROCm Q8_0 prefill WMMA GEMMs.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(Q8PF_WAVES)
#define Q8PF_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(Q8PF_WAVES, 16)))
#else
#define Q8PF_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef float q8pf_f32x4 __attribute__((ext_vector_type(4)));
typedef u32 q8pf_u32x2 __attribute__((ext_vector_type(2)));

constexpr u32 Q8PF_BN = 256u;
constexpr u32 Q8PF_BK = 32u;
constexpr u32 Q8PF_BLK = 34u;
constexpr u32 Q8MPF_BK = 64u;

struct alignas(4) Q8U4 {
    u32 x, y, z, w;
};

template <int CTRL>
TESSERA_FN u32 q8pf_dpp(u32 v) {
    return static_cast<u32>(__builtin_amdgcn_mov_dpp(v, CTRL, 0xF, 0xF, true));
}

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

TESSERA_FN u32 q8pf_swiz(u32 idx) {
    return ((idx >> 1u) & 3u) << 3u;
}

TESSERA_FN u32 q8mpf_swiz(u32 idx) {
    return (idx & 7u) << 3u;
}

TESSERA_FN u32 q8pf_pack2(float a, float b) {
    float ca = __builtin_amdgcn_fmed3f(a, -65504.0f, 65504.0f);
    float cb = __builtin_amdgcn_fmed3f(b, -65504.0f, 65504.0f);
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(ca, cb));
}

TESSERA_FN u32 q8pf_bf16x2_to_f16x2(u32 p) {
    return q8pf_pack2(__uint_as_float(p << 16u), __uint_as_float(p & 0xFFFF0000u));
}

TESSERA_FN u32 q8pf_pack2_bf16(float a, float b) {
    u32 ba = __float_as_uint(a), bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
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

TESSERA_FN float q8pf_act(float v, u32 mode, float a, float b) {
    if (mode == 0u) return v;
    float vx = v * a;
    if (mode == 1u) return vx / (1.0f + expf(-vx));
    if (mode == 2u) return b / (1.0f + expf(-vx));
    return (mode == 3u) ? tanhf(vx) : v;
}

struct Q8PfOut {
    u8* __restrict__ y;
    u32 r0, c0, m, n, mode;
    float pa, pb;
    bool y_bf16, use_nt;
};

TESSERA_FN void q8pf_write4(u8* y, u64 off, q8pf_f32x4 fv, u32 rem, bool vec4, bool y_bf16,
                            bool use_nt) {
    if (y_bf16) {
        u16* yp = reinterpret_cast<u16*>(y) + off;
        if (vec4) {
            q8pf_u32x2 pv = {q8pf_pack2_bf16(fv[0], fv[1]), q8pf_pack2_bf16(fv[2], fv[3])};
            q8pf_u32x2* dst = reinterpret_cast<q8pf_u32x2*>(yp);
            if (use_nt) __builtin_nontemporal_store(pv, dst);
            else *dst = pv;
            return;
        }
        for (u32 j = 0u; j < 4u && j < rem; j++) yp[j] = prim::to_bf16(fv[j]);
        return;
    }
    float* yp = reinterpret_cast<float*>(y) + off;
    if (vec4) {
        q8pf_f32x4* dst = reinterpret_cast<q8pf_f32x4*>(yp);
        if (use_nt) __builtin_nontemporal_store(fv, dst);
        else *dst = fv;
        return;
    }
    for (u32 j = 0u; j < 4u && j < rem; j++) yp[j] = fv[j];
}

template <u32 WM, u32 WN, u32 EPI_WN>
TESSERA_FN void q8pf_store_out(const v8f acc[WM][WN], float epi[16u][EPI_WN * 16u + 4u],
                               const Q8PfOut& out, u32 wm_id, u32 wn_id, u32 lane) {
    constexpr u32 COLS4 = EPI_WN * 4u;
    constexpr u32 ROW_INC = 32u / COLS4;
    u32 half = lane >> 4u, l16 = lane & 15u;
    u32 r0_l = lane / COLS4, c_in = (lane % COLS4) << 2u;

#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row_base = out.r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 nb = 0u; nb < WN; nb += EPI_WN) {
#pragma unroll
            for (u32 ni = 0u; ni < EPI_WN; ni++) {
                u32 col_s = ni * 16u + l16;
                const v8f& tile = acc[mi][nb + ni];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    epi[prim::wmma_row(half, e)][col_s] =
                        q8pf_act(tile[e], out.mode, out.pa, out.pb);
                }
            }
            prim::lds_wait();

            u32 cn = out.c0 + (wn_id * WN + nb) * 16u + c_in;
            if (cn < out.n) {
                u32 rem = out.n - cn;
                bool vec4 = ((out.n & 3u) == 0u) && (rem >= 4u);
#pragma unroll
                for (u32 rl = r0_l; rl < 16u; rl += ROW_INC) {
                    u32 row = row_base + rl;
                    if (row < out.m) {
                        q8pf_f32x4 fv = *reinterpret_cast<const q8pf_f32x4*>(&epi[rl][c_in]);
                        q8pf_write4(out.y, u64(row) * out.n + cn, fv, rem, vec4, out.y_bf16,
                                    out.use_nt);
                    }
                }
            }
            if (nb + EPI_WN < WN || mi + 1u < WM) prim::lds_wait();
        }
    }
}

TESSERA_FN void q8pf_fetch_w(const u8* w, u64 bidx, u64 total_blks, bool col_ok, Q8U4& m0,
                             Q8U4& m1, u32& h0, bool& odd) {
    if (!col_ok) {
        odd = true;
        h0 = 0u;
        m0 = {0u, 0u, 0u, 0u};
        m1 = {0u, 0u, 0u, 0u};
        return;
    }
    const u8* bp = w + bidx * Q8PF_BLK;
    odd = (bidx & 1ull) != 0ull;
    if (odd) {
        h0 = u32(*reinterpret_cast<const u16*>(bp));
        m0 = *reinterpret_cast<const Q8U4*>(bp + 2u);
        m1 = *reinterpret_cast<const Q8U4*>(bp + 18u);
    } else {
        h0 = *reinterpret_cast<const u32*>(bp);
        m0 = *reinterpret_cast<const Q8U4*>(bp + 4u);
        if (bidx + 1ull < total_blks) {
            m1 = *reinterpret_cast<const Q8U4*>(bp + 20u);
        } else {
            m1 = {*reinterpret_cast<const u32*>(bp + 20u), *reinterpret_cast<const u32*>(bp + 24u),
                  *reinterpret_cast<const u32*>(bp + 28u),
                  u32(*reinterpret_cast<const u16*>(bp + 32u))};
        }
    }
}

TESSERA_FN void q8pf_stage_w(Q8U4 m0, Q8U4 m1, u32 h0, bool odd, short s_w[Q8PF_BN][Q8PF_BK],
                             u32 tid) {
    _Float16 hsc = __builtin_bit_cast(_Float16, static_cast<u16>(h0));
    f16x2 vsc = {hsc, hsc};
    u32 q0x = odd ? m0.x : __builtin_amdgcn_alignbyte(m0.x, h0, 2u);
    u32 q0y = odd ? m0.y : __builtin_amdgcn_alignbyte(m0.y, m0.x, 2u);
    u32 q0z = odd ? m0.z : __builtin_amdgcn_alignbyte(m0.z, m0.y, 2u);
    u32 q0w = odd ? m0.w : __builtin_amdgcn_alignbyte(m0.w, m0.z, 2u);
    u32 q1x = odd ? m1.x : __builtin_amdgcn_alignbyte(m1.x, m0.w, 2u);
    u32 q1y = odd ? m1.y : __builtin_amdgcn_alignbyte(m1.y, m1.x, 2u);
    u32 q1z = odd ? m1.z : __builtin_amdgcn_alignbyte(m1.z, m1.y, 2u);
    u32 q1w = odd ? m1.w : __builtin_amdgcn_alignbyte(m1.w, m1.z, 2u);
    u32 rsw = q8pf_swiz(tid);
    short* dst = s_w[tid];
    *reinterpret_cast<uint4*>(&dst[0u ^ rsw]) = q8pf_unpack8(q0x, q0y, vsc);
    *reinterpret_cast<uint4*>(&dst[8u ^ rsw]) = q8pf_unpack8(q0z, q0w, vsc);
    *reinterpret_cast<uint4*>(&dst[16u ^ rsw]) = q8pf_unpack8(q1x, q1y, vsc);
    *reinterpret_cast<uint4*>(&dst[24u ^ rsw]) = q8pf_unpack8(q1z, q1w, vsc);
}

template <bool X_BF16>
struct Q8PfXVal {
    using Elem = float;
    using V2 = float2;
    using V4 = float4;
    using MpfV = float4;
    using MpfOut = uint2;
    static constexpr u32 TR_SH = 4u, TC_MASK = 15u, TC_SH = 2u, ROW_DIV = 16u;
    static TESSERA_FN V2 zero2() { return make_float2(0.0f, 0.0f); }
    static TESSERA_FN V4 zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static TESSERA_FN MpfV zero_m() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static TESSERA_FN u32 pack2(V2 v) { return q8pf_pack2(v.x, v.y); }
    static TESSERA_FN uint2 pack4(V4 v) {
        return make_uint2(q8pf_pack2(v.x, v.y), q8pf_pack2(v.z, v.w));
    }
    static TESSERA_FN MpfOut pack_m(MpfV v) { return pack4(v); }
};

template <>
struct Q8PfXVal<true> {
    using Elem = u16;
    using V2 = u32;
    using V4 = uint2;
    using MpfV = uint4;
    using MpfOut = uint4;
    static constexpr u32 TR_SH = 3u, TC_MASK = 7u, TC_SH = 3u, ROW_DIV = 8u;
    static TESSERA_FN V2 zero2() { return 0u; }
    static TESSERA_FN V4 zero4() { return make_uint2(0u, 0u); }
    static TESSERA_FN MpfV zero_m() { return make_uint4(0u, 0u, 0u, 0u); }
    static TESSERA_FN u32 pack2(V2 v) { return q8pf_bf16x2_to_f16x2(v); }
    static TESSERA_FN uint2 pack4(V4 v) {
        return make_uint2(q8pf_bf16x2_to_f16x2(v.x), q8pf_bf16x2_to_f16x2(v.y));
    }
    static TESSERA_FN MpfOut pack_m(MpfV v) {
        return make_uint4(q8pf_bf16x2_to_f16x2(v.x), q8pf_bf16x2_to_f16x2(v.y),
                          q8pf_bf16x2_to_f16x2(v.z), q8pf_bf16x2_to_f16x2(v.w));
    }
};

template <u32 BM, bool X_BF16>
struct Q8PfX {
    using Val = Q8PfXVal<X_BF16>;
    typename Val::V2 rx16;
    typename Val::V4 rx4[BM >= 64u ? 2u : 1u];

    TESSERA_FN void fetch(const void* x, u32 r0, u32 kb, u32 m, u32 k, u32 tid, bool full_m) {
        const typename Val::Elem* xp = static_cast<const typename Val::Elem*>(x);
        if constexpr (BM == 16u) {
            u32 row = r0 + (tid >> 4u), ck = kb + ((tid & 15u) << 1u);
            rx16 = (full_m || row < m)
                ? *reinterpret_cast<const typename Val::V2*>(xp + u64(row) * k + ck)
                : Val::zero2();
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 row = r0 + s * 32u + tr;
                rx4[s] = (full_m || row < m)
                    ? *reinterpret_cast<const typename Val::V4*>(xp + u64(row) * k + kb + tc)
                    : Val::zero4();
            }
        }
    }

    TESSERA_FN void stage(short s_x[BM][Q8PF_BK], u32 tid) const {
        if constexpr (BM == 16u) {
            u32 rl = tid >> 4u, tc = (tid & 15u) << 1u;
            *reinterpret_cast<u32*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) = Val::pack2(rx16);
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 rl = s * 32u + tr;
                *reinterpret_cast<uint2*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) = Val::pack4(rx4[s]);
            }
        }
    }
};

template <u32 BM, u32 BN, u32 BK, u32 WARPS, u32 EPI_WN>
union Q8PfSmem {
    struct {
        short x[BM][BK];
        short w[BN][BK];
    } t;
    float epi[WARPS][16u][EPI_WN * 16u + 4u];
};

template <u32 BM, bool X_BF16>
TESSERA_FN void q8pf_run(const void* __restrict__ x, const u8* __restrict__ w,
                         u8* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, float a, float b,
                         u32 y_bf16) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = blockIdx.y * BM, c0 = blockIdx.x * Q8PF_BN, ng = k >> 5u;

    constexpr u32 WARPS_N = (BM == 16u) ? 8u : 4u;
    constexpr u32 WARPS_M = 8u / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = Q8PF_BN / (WARPS_N * 16u);
    constexpr u32 EPI_WN = (BM == 16u) ? 1u : 2u;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 lane16 = lane & 15u, sw = q8pf_swiz(lane16);

    alignas(16) __shared__ Q8PfSmem<BM, Q8PF_BN, Q8PF_BK, 8u, EPI_WN> sm;
    static_assert(sizeof(sm.epi) <= sizeof(sm.t));
    v8f acc[WM][WN] = {};

    if (ng > 0u) {
        u32 col = c0 + tid;
        bool col_ok = col < n, full_m = (r0 + BM <= m);
        u64 w_b0 = u64(col) * ng, total_blks = u64(n) * ng;
        Q8PfX<BM, X_BF16> xs;
        Q8U4 m0, m1;
        u32 h0;
        bool odd;

        xs.fetch(x, r0, 0u, m, k, tid, full_m);
        q8pf_fetch_w(w, w_b0, total_blks, col_ok, m0, m1, h0, odd);
        xs.stage(sm.t.x, tid);
        q8pf_stage_w(m0, m1, h0, odd, sm.t.w, tid);
        prim::lds_barrier();

        for (u32 g = 0u; g < ng; g++) {
            if (g + 1u < ng) {
                xs.fetch(x, r0, (g + 1u) << 5u, m, k, tid, full_m);
                q8pf_fetch_w(w, w_b0 + g + 1u, total_blks, col_ok, m0, m1, h0, odd);
            }
#pragma unroll
            for (u32 kk = 0u; kk < Q8PF_BK; kk += 16u) {
                f16_frag xa[WM];
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
                    xa[mi] = q8pf_load_frag(sm.t.x[(wm_id * WM + mi) * 16u + lane16], sw, kk, lane);
                }
#pragma unroll
                for (u32 ni = 0u; ni < WN; ni++) {
                    f16_frag wb =
                        q8pf_load_frag(sm.t.w[(wn_id * WN + ni) * 16u + lane16], sw, kk, lane);
#pragma unroll
                    for (u32 mi = 0u; mi < WM; mi++) {
                        acc[mi][ni] = prim::mma_f16(acc[mi][ni], xa[mi], wb);
                    }
                }
            }
            if (g + 1u < ng) {
                prim::lds_barrier();
                xs.stage(sm.t.x, tid);
                q8pf_stage_w(m0, m1, h0, odd, sm.t.w, tid);
                prim::lds_barrier();
            }
        }
    }

    prim::lds_barrier();
    Q8PfOut out{y, r0, c0, m, n, mode, a, b, y_bf16 != 0u, false};
    q8pf_store_out<WM, WN, EPI_WN>(acc, sm.epi[warp], out, wm_id, wn_id, lane);
}

TESSERA_FN void q8mpf_swizzle(u32 group_m, u32& bm, u32& bn) {
    u32 tx = blockIdx.x, ty = blockIdx.y;
    if (group_m <= 1u) {
        bn = tx;
        bm = ty;
        return;
    }
    u32 nx = gridDim.x, ny = gridDim.y;
    u32 lin = ty * nx + tx;
    u32 gsz = group_m * nx;
    u32 grp = lin / gsz, rem = lin - grp * gsz;
    u32 m0 = grp * group_m;
    u32 gm = (ny - m0 < group_m) ? (ny - m0) : group_m;
    u32 q = rem / gm;
    bn = (grp & 1u) ? ((nx - 1u) - q) : q;
    bm = m0 + (rem - q * gm);
}

template <u32 BM, u32 THREADS, bool X_BF16>
struct Q8MpfX {
    using Val = Q8PfXVal<X_BF16>;
    static constexpr u32 X_ROWS = THREADS / Val::ROW_DIV;
    static constexpr u32 X_S = BM / X_ROWS;
    typename Val::MpfV rx[X_S];

    TESSERA_FN void fetch(const void* x, u32 r0, u32 kb, u32 m, u32 k, u32 tid, bool full_m) {
        const typename Val::Elem* xp = static_cast<const typename Val::Elem*>(x);
        u32 tr = tid >> Val::TR_SH, tc = (tid & Val::TC_MASK) << Val::TC_SH;
#pragma unroll
        for (u32 s = 0u; s < X_S; s++) {
            u32 row = r0 + s * X_ROWS + tr;
            rx[s] = (full_m || row < m)
                ? *reinterpret_cast<const typename Val::MpfV*>(xp + u64(row) * k + kb + tc)
                : Val::zero_m();
        }
    }

    TESSERA_FN void stage(short s_x[BM][Q8MPF_BK], u32 tid) const {
        u32 tr = tid >> Val::TR_SH, tc = (tid & Val::TC_MASK) << Val::TC_SH;
#pragma unroll
        for (u32 s = 0u; s < X_S; s++) {
            u32 rl = s * X_ROWS + tr;
            *reinterpret_cast<typename Val::MpfOut*>(&s_x[rl][tc ^ q8mpf_swiz(rl)]) =
                Val::pack_m(rx[s]);
        }
    }
};

template <u32 BN, u32 THREADS>
TESSERA_FN void q8mpf_stage_w(const Q8U4 rw[2], const u32 rtail[2], short s_w[BN][Q8MPF_BK],
                              u32 tid) {
    constexpr u32 CSTEP = THREADS >> 2u;
    u32 q4 = tid & 3u, cl0 = tid >> 2u;
#pragma unroll
    for (u32 s = 0u; s < 2u; s++) {
        Q8U4 v = rw[s];
        u32 nxt = q8pf_dpp<0x39>(v.x);
        u32 sc_vx = q8pf_dpp<0xA0>(v.x);
        u32 w0, w1, w2, w3;
        u16 sc_u16;
        if (q4 < 2u) {
            sc_u16 = static_cast<u16>(sc_vx);
            w0 = __builtin_amdgcn_alignbyte(v.y, v.x, 2u);
            w1 = __builtin_amdgcn_alignbyte(v.z, v.y, 2u);
            w2 = __builtin_amdgcn_alignbyte(v.w, v.z, 2u);
            w3 = __builtin_amdgcn_alignbyte(nxt, v.w, 2u);
        } else {
            sc_u16 = static_cast<u16>(sc_vx >> 16u);
            w0 = v.y;
            w1 = v.z;
            w2 = v.w;
            w3 = (q4 == 3u) ? rtail[s] : nxt;
        }
        _Float16 hsc = __builtin_bit_cast(_Float16, sc_u16);
        f16x2 vsc = {hsc, hsc};
        u32 cl = s * CSTEP + cl0, rsw = q8mpf_swiz(cl);
        *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u) ^ rsw]) = q8pf_unpack8(w0, w1, vsc);
        *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u + 8u) ^ rsw]) = q8pf_unpack8(w2, w3, vsc);
    }
}

#define Q8MPF_PARAMS                                                                              \
    const void* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt, u32 y_mask,     \
        const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2,          \
        const u8* __restrict__ w3, const u8* __restrict__ w4, const u8* __restrict__ w5,          \
        u8* __restrict__ y0, u8* __restrict__ y1, u8* __restrict__ y2, u8* __restrict__ y3,       \
        u8* __restrict__ y4, u8* __restrict__ y5, u32 te0, u32 te1, u32 te2, u32 te3, u32 te4,    \
        u32 te5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 md0, u32 md1, u32 md2,       \
        u32 md3, u32 md4, u32 md5, float a0, float a1, float a2, float a3, float a4, float a5,    \
        float b0, float b1, float b2, float b3, float b4, float b5

#define Q8MPF_ARGS                                                                               \
    x, count, m, k, group_m, use_nt, y_mask, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5,     \
        te0, te1, te2, te3, te4, te5, n0, n1, n2, n3, n4, n5, md0, md1, md2, md3, md4, md5, a0,  \
        a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5

struct Q8MpfSlot {
    const u8* w;
    u8* y;
    u32 te, n, mode;
    float a, b;
};

template <u32 BM, u32 BN, u32 THREADS, u32 WARPS_N, u32 WM, u32 WN, bool X_BF16>
TESSERA_FN void q8mpf_run(Q8MPF_PARAMS) {
    u32 bm, bn;
    q8mpf_swizzle(group_m, bm, bn);

    const Q8MpfSlot slots[6] = {
        {w0, y0, te0, n0, md0, a0, b0}, {w1, y1, te1, n1, md1, a1, b1},
        {w2, y2, te2, n2, md2, a2, b2}, {w3, y3, te3, n3, md3, a3, b3},
        {w4, y4, te4, n4, md4, a4, b4}, {w5, y5, te5, n5, md5, a5, b5},
    };
    u32 idx = 0u, prev_t = 0u;
    Q8MpfSlot sl = slots[0];
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        if (i < count) {
            if (bn >= slots[i].te) {
                idx = i + 1u;
                prev_t = slots[i].te;
            }
            if (i == idx) sl = slots[i];
        }
    }
    if (idx >= count) return;

    const u8* __restrict__ w = sl.w;
    u8* __restrict__ y = sl.y;
    u32 n = sl.n, mode = sl.mode;
    float pa = sl.a, pb = sl.b;
    bool y_bf16 = ((y_mask >> idx) & 1u) != 0u;

    constexpr u32 WARPS = THREADS / 32u;
    constexpr u32 W_CSTEP = THREADS >> 2u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = bm * BM, c0 = (bn - prev_t) * BN, ng = k >> 5u;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 sw = q8mpf_swiz(lane & 15u);
    u32 q4 = tid & 3u, cl0 = tid >> 2u;

    alignas(16) __shared__ Q8PfSmem<BM, BN, Q8MPF_BK, WARPS, WN> sm;
    static_assert(sizeof(sm.epi) <= sizeof(sm.t));
    v8f acc[WM][WN] = {};

    if (ng > 0u) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        Q8MpfX<BM, THREADS, X_BF16> xs;
        Q8U4 rw[2];
        u32 rtail[2];

        auto fetch = [&](u32 gb) {
            xs.fetch(x, r0, gb << 5u, m, k, tid, full_m);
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
        xs.stage(sm.t.x, tid);
        q8mpf_stage_w<BN, THREADS>(rw, rtail, sm.t.w, tid);
        prim::lds_barrier();

        for (u32 g = 0u; g < ng; g += 2u) {
            if (g + 2u < ng) fetch(g + 2u);
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < Q8MPF_BK; kk += 16u) {
                prim::wmma_kstep<WM, WN, true>(sm.t.x, sm.t.w, wm_id, wn_id, lane, sw, kk, acc);
            }
            if (g + 2u < ng) {
                prim::lds_barrier();
                xs.stage(sm.t.x, tid);
                q8mpf_stage_w<BN, THREADS>(rw, rtail, sm.t.w, tid);
                prim::lds_barrier();
            }
        }
    }

    prim::lds_barrier();
    Q8PfOut out{y, r0, c0, m, n, mode, pa, pb, y_bf16, use_nt != 0u};
    q8pf_store_out<WM, WN, WN>(acc, sm.epi[warp], out, wm_id, wn_id, lane);
}

}  // namespace

#define Q8PF_ENTRY(NAME, BM, XBF, MINW)                                                         \
    extern "C" __global__ Q8PF_BOUNDS(256, MINW) void NAME(                                     \
        const void* __restrict__ x, const u8* __restrict__ w, u8* __restrict__ y, u32 m, u32 n, \
        u32 k, u32 mode, float a, float b, u32 y_bf16) {                                        \
        q8pf_run<BM##u, XBF>(x, w, y, m, n, k, mode, a, b, y_bf16);                             \
    }

Q8PF_ENTRY(rocm_q8_pf_bn256_m16, 16, false, 8)
Q8PF_ENTRY(rocm_q8_pf_bn256_m16_bf16x, 16, true, 8)
Q8PF_ENTRY(rocm_q8_pf_bn256_m32, 32, false, 8)
Q8PF_ENTRY(rocm_q8_pf_bn256_m32_bf16x, 32, true, 8)
Q8PF_ENTRY(rocm_q8_pf_bn256_m64, 64, false, 4)
Q8PF_ENTRY(rocm_q8_pf_bn256_m64_bf16x, 64, true, 4)

#define Q8MPF_ENTRY(NAME, BM, BN, THREADS, WARPS_N, WM, WN, XBF, MINW)            \
    extern "C" __global__ Q8PF_BOUNDS(THREADS, MINW) void NAME(Q8MPF_PARAMS) {    \
        q8mpf_run<BM##u, BN##u, THREADS##u, WARPS_N##u, WM##u, WN##u, XBF>(       \
            Q8MPF_ARGS);                                                          \
    }

Q8MPF_ENTRY(rocm_q8mpf_r64x128, 64, 128, 256, 4, 2, 2, false, 8)
Q8MPF_ENTRY(rocm_q8mpf_r64x128_bf16x, 64, 128, 256, 4, 2, 2, true, 8)
Q8MPF_ENTRY(rocm_q8mpf_r16x64, 16, 64, 128, 4, 1, 1, false, 8)
Q8MPF_ENTRY(rocm_q8mpf_r16x64_bf16x, 16, 64, 128, 4, 1, 1, true, 8)
Q8MPF_ENTRY(rocm_q8mpf_r16x32, 16, 32, 64, 2, 1, 1, false, 8)
Q8MPF_ENTRY(rocm_q8mpf_r16x32_bf16x, 16, 32, 64, 2, 1, 1, true, 8)

#undef Q8MPF_ENTRY
#undef Q8PF_ENTRY
#undef Q8MPF_ARGS
#undef Q8MPF_PARAMS
#undef Q8PF_BOUNDS

#endif  // defined(TESSERA_HIP)
