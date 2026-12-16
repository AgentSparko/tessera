// Shared epilogue, WMMA store, and swizzle helpers.

#if defined(TESSERA_HIP)

#ifndef ROCM_MM_X_BF16
#define ROCM_MM_X_BF16 0
#endif
#ifndef ROCM_MM_Y_BF16
#define ROCM_MM_Y_BF16 0
#endif
#ifndef ROCM_MM_O_BF16
#define ROCM_MM_O_BF16 0
#endif
#ifndef ROCM_MM_X_F16
#define ROCM_MM_X_F16 0
#endif
#ifndef ROCM_MM_Y_F16
#define ROCM_MM_Y_F16 0
#endif
#ifndef ROCM_MM_O_F16
#define ROCM_MM_O_F16 0
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
using bf16_frag = prim::wmma_bf16;

#if ROCM_MM_X_BF16 || ROCM_MM_X_F16
using mm_x_t = u16;
#else
using mm_x_t = float;
#endif
#if ROCM_MM_Y_BF16 || ROCM_MM_Y_F16
using mm_y_t = u16;
#else
using mm_y_t = float;
#endif
#if ROCM_MM_O_BF16 || ROCM_MM_O_F16
using mm_o_t = u16;
#else
using mm_o_t = float;
#endif

TESSERA_FN float load_o_elem(const float* p, u64 idx) { return p[idx]; }
#if ROCM_MM_O_F16
TESSERA_FN float load_o_elem(const u16* p, u64 idx) {
    return static_cast<float>(__builtin_bit_cast(_Float16, p[idx]));
}
#else
TESSERA_FN float load_o_elem(const u16* p, u64 idx) { return prim::from_bf16(p[idx]); }
#endif

template <bool NT = false>
TESSERA_FN void store_y_elem(float* y, u64 idx, float v) {
    if constexpr (NT) __builtin_nontemporal_store(v, &y[idx]);
    else y[idx] = v;
}

template <bool NT = false>
TESSERA_FN void store_y_elem(u16* y, u64 idx, float v) {
#if ROCM_MM_Y_F16
    u16 h = __builtin_bit_cast(u16, static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f)));
#else
    u16 h = prim::to_bf16(v);
#endif
    if constexpr (NT) __builtin_nontemporal_store(h, &y[idx]);
    else y[idx] = h;
}

template <bool NT = false>
TESSERA_FN void store_y_vec4(float* y, u64 idx, float4 v) {
    if constexpr (NT) {
        __builtin_nontemporal_store(v.x, &y[idx]);
        __builtin_nontemporal_store(v.y, &y[idx + 1u]);
        __builtin_nontemporal_store(v.z, &y[idx + 2u]);
        __builtin_nontemporal_store(v.w, &y[idx + 3u]);
    } else {
        *reinterpret_cast<float4*>(&y[idx]) = v;
    }
}

template <bool NT = false>
TESSERA_FN void store_y_vec4(u16* y, u64 idx, float4 v) {
#if ROCM_MM_Y_F16
    uint2 p = make_uint2(prim::to_fp16x2(v.x, v.y), prim::to_fp16x2(v.z, v.w));
#else
    uint2 p = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
#endif
    if constexpr (NT) {
        __builtin_nontemporal_store(p.x, reinterpret_cast<u32*>(&y[idx]));
        __builtin_nontemporal_store(p.y, reinterpret_cast<u32*>(&y[idx + 2u]));
    } else {
        *reinterpret_cast<uint2*>(&y[idx]) = p;
    }
}

TESSERA_FN float load_bias_1(const u8* p, u32 col, bool bf16) {
    return bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(p)[col])
                : reinterpret_cast<const float*>(p)[col];
}

template <typename O>
TESSERA_FN float apply_mm_act(float v, u32 mode, const O* other, const u8* bias_p, u64 idx,
                              u32 col) {
    u32 code = epi::code(mode);
    bool bf16 = epi::bias_bf16(mode);
    if (code == EPI_BIAS_ADD) v = v + load_bias_1(bias_p, col, bf16);
    float o = 0.0f;
    if (epi::per_out(code)) o = load_o_elem(other, idx);
    else if (epi::per_col(code)) {
#if ROCM_MM_O_F16
        o = load_o_elem(other, col);
#else
        o = load_bias_1(reinterpret_cast<const u8*>(other), col, bf16);
#endif
    }
    return epi::apply(v, code, o);
}

template <typename O>
TESSERA_FN float load_mm_bias(u32 mode, const O* other, const u8* bias_p, u32 col) {
    u32 code = epi::code(mode);
    bool bf16 = epi::bias_bf16(mode);
    if (epi::per_col(code)) {
#if ROCM_MM_O_F16
        return load_o_elem(other, col);
#else
        return load_bias_1(reinterpret_cast<const u8*>(other), col, bf16);
#endif
    }
    return code == EPI_BIAS_ADD ? load_bias_1(bias_p, col, bf16) : 0.0f;
}

// Bias and residual add before `v` for EPI_BIAS_ADD.
template <typename O>
TESSERA_FN float mm_act_val(float v, u32 code, float bv, const O* __restrict__ other, u64 idx) {
    float o = bv;
    if (epi::per_out(code)) o = code == EPI_BIAS_ADD ? bv + load_o_elem(other, idx) : load_o_elem(other, idx);
    return epi::apply(v, code, o);
}

template <typename O, typename Y>
TESSERA_FN void store_tile_act(v8f a, const O* __restrict__ other, const u8* __restrict__ bias_p,
                               Y* __restrict__ y, u32 rm, u32 col, u32 m, u32 n, u32 mode,
                               u32 half_r) {
    if (col >= n) return;
    u32 code = epi::code(mode);
    float bv = load_mm_bias(mode, other, bias_p, col);
#pragma clang loop unroll(disable)
    for (u32 e = 0u; e < 8u; e++) {
        u32 row = rm + prim::wmma_row(half_r, e);
        if (row < m) {
            u64 idx = u64(row) * n + col;
            store_y_elem(y, idx, mm_act_val(a[e], code, bv, other, idx));
        }
    }
}

template <u32 WM, u32 WN, bool ADD_OTHER, typename O, typename Y>
TESSERA_FN void store_wmma_bias(const v8f acc[WM][WN], const O* __restrict__ other,
                                const u8* __restrict__ bias_p, Y* __restrict__ y, u32 r0,
                                u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n, u32 mode, u32 half_r,
                                u32 lane16) {
    float bv[WN];
#pragma unroll
    for (u32 ni = 0u; ni < WN; ni++) {
        u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
        bv[ni] = col < n ? load_mm_bias(mode, other, bias_p, col) : 0.0f;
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
                    ov[e] = row < m ? load_o_elem(other, u64(row) * n + col) : 0.0f;
                }
            }
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 row = rm + prim::wmma_row(half_r, e);
                if (row < m) {
                    float v = acc[mi][ni][e] + bv[ni];
                    if constexpr (ADD_OTHER) v += ov[e];
                    store_y_elem(y, u64(row) * n + col, v);
                }
            }
        }
    }
}

#ifndef ROCM_MM_NT_MIN_ELEMS
#define ROCM_MM_NT_MIN_ELEMS 0u
#endif

template <u32 WM, u32 WN, bool SPLIT, bool NT, typename Y>
TESSERA_FN void store_wmma_plain(const v8f acc[WM][WN], Y* y, u32 r0, u32 c0, u32 wm_id,
                                 u32 wn_id, u32 m, u32 n, u32 split, u32 half_r, u32 lane16) {
    u64 base = SPLIT ? u64(split) * m : 0ull;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (col < n) {
                u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    if (row < m) store_y_elem<NT>(y, (base + row) * n + col, acc[mi][ni][e]);
                }
            }
        }
    }
}

template <u32 WM, u32 WN, bool SPLIT, bool ALLOW_NT = false, typename O = float, typename Y = float>
TESSERA_FN void store_wmma_grid(const v8f acc[WM][WN], const O* __restrict__ other,
                                const u8* __restrict__ bias_p, Y* __restrict__ y, u32 r0,
                                u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n, u32 mode, u32 split,
                                u32 lane) {
    u32 half_r = lane >> 4u;
    u32 lane16 = lane & 15u;
    if constexpr (SPLIT) {
        store_wmma_plain<WM, WN, true, false>(acc, y, r0, c0, wm_id, wn_id, m, n, split, half_r,
                                              lane16);
        return;
    } else {
        if (mode == 0u) {
            if constexpr (ALLOW_NT) {
                if ((ROCM_MM_NT_MIN_ELEMS > 0u) && (u64(m) * n >= u64(ROCM_MM_NT_MIN_ELEMS))) {
                    store_wmma_plain<WM, WN, false, true>(acc, y, r0, c0, wm_id, wn_id, m, n,
                                                          split, half_r, lane16);
                    return;
                }
            }
            store_wmma_plain<WM, WN, false, false>(acc, y, r0, c0, wm_id, wn_id, m, n, split,
                                                   half_r, lane16);
            return;
        }
        u32 code = epi::code(mode);
        if (code == EPI_BIAS) {
            store_wmma_bias<WM, WN, false>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n,
                                           mode, half_r, lane16);
            return;
        }
        if (code == EPI_BIAS_ADD || code == EPI_ADD) {
            store_wmma_bias<WM, WN, true>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode,
                                          half_r, lane16);
            return;
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
                u32 rm = r0 + (wm_id * WM + mi) * 16u;
                store_tile_act(acc[mi][ni], other, bias_p, y, rm, col, m, n, mode, half_r);
            }
        }
    }
}

template <u32 BK>
TESSERA_FN u32 bf16_swizzle(u32 idx) {
    return (BK >= 64u) ? ((idx & 7u) << 3u) : (((idx >> 1u) & 3u) << 3u);
}

TESSERA_FN u32 b8_swiz_off(u32 row, u32 sub) {
    return (sub ^ ((row >> 2u) & 3u)) << 3u;
}

// Loads one 16-bit WMMA fragment from swizzled LDS.
template <u32 BK, typename V = bf16_frag, typename E>
TESSERA_FN V load_bf16_frag(const E row_p[BK], u32 sw, u32 kk, u32 lane) {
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

TESSERA_FN void lds_sync() {
    prim::lds_barrier();
}

// Stages plain WMMA tiles in LDS for vector stores.
template <u32 WM, u32 WN, u32 BN, u32 NT, bool SPLIT, bool NT_STORE, u32 STRIDE, typename Y>
TESSERA_FN void store_wmma_lds(const v8f acc[WM][WN], float (*s_out)[STRIDE], Y* __restrict__ y,
                               u32 r0, u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n, u32 split,
                               u32 tid, u32 lane) {
    constexpr u32 WARPS_M = (NT / 32u) / (BN / (WN * 16u));
    constexpr u32 ROWS_P = WARPS_M * 16u;
    constexpr u32 VTP = BN / 4u;
    constexpr u32 RSTEP = NT / VTP;
    static_assert(NT % VTP == 0u && ROWS_P % RSTEP == 0u);
    u32 half_r = lane >> 4u, lane16 = lane & 15u;
    u32 tr = tid / VTP, tc = (tid & (VTP - 1u)) << 2u;
    u64 base = SPLIT ? u64(split) * m : 0ull;
    bool vec4 = (c0 + BN <= n) && ((n & 3u) == 0u) &&
                ((reinterpret_cast<u64>(y) & (sizeof(Y) * 4u - 1u)) == 0u);
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        lds_sync();
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 cl = (wn_id * WN + ni) * 16u + lane16;
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                s_out[wm_id * 16u + prim::wmma_row(half_r, e)][cl] = acc[mi][ni][e];
            }
        }
        lds_sync();
#pragma unroll
        for (u32 s = 0u; s < ROWS_P / RSTEP; s++) {
            u32 rl = s * RSTEP + tr;
            u32 row = r0 + ((rl >> 4u) * WM + mi) * 16u + (rl & 15u);
            if (row < m) {
                float4 v = *reinterpret_cast<const float4*>(&s_out[rl][tc]);
                if (vec4) {
                    store_y_vec4<NT_STORE>(y, (base + row) * n + c0 + tc, v);
                } else {
                    u32 col = c0 + tc;
                    u64 idx = (base + row) * n + col;
                    if (col < n) store_y_elem<NT_STORE>(y, idx, v.x);
                    if (col + 1u < n) store_y_elem<NT_STORE>(y, idx + 1u, v.y);
                    if (col + 2u < n) store_y_elem<NT_STORE>(y, idx + 2u, v.z);
                    if (col + 3u < n) store_y_elem<NT_STORE>(y, idx + 3u, v.w);
                }
            }
        }
    }
}

// GRP 0 skips swizzle. MIN_T: fewest tiles per axis.
template <u32 BM, bool SPLIT, u32 GRP, u32 MIN_T = 4u>
TESSERA_FN void swizzle_cta(u32 ks, u32& bm, u32& bn, u32& split) {
    u32 bx = blockIdx.x;
    bn = SPLIT ? bx / ks : bx;
    bm = blockIdx.y;
    split = SPLIT ? bx - bn * ks : 0u;
    if constexpr (!SPLIT && BM >= 64u && GRP > 0u) {
        u32 tm = gridDim.y, tn = gridDim.x;
        if (tm >= MIN_T && tn >= MIN_T) {
            u32 lin = bm * tn + bn;
            if (tm > tn) {
                constexpr u32 GM = 4u;
                u32 gt = GM * tn;
                u32 g = lin / gt, rem = lin % gt;
                u32 gh = (g * GM + GM <= tm) ? GM : (tm - g * GM);
                bn = rem / gh;
                if (g & 1u) bn = (tn - 1u) - bn;
                bm = g * GM + (rem % gh);
            } else {
                u32 gt = GRP * tm;
                u32 g = lin / gt, rem = lin % gt;
                u32 gw = (g * GRP + GRP <= tn) ? GRP : (tn - g * GRP);
                bm = rem / gw;
                if (g & 1u) bm = (tm - 1u) - bm;
                bn = g * GRP + (rem % gw);
            }
        }
    }
}

}  // namespace

#endif
