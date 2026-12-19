#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint MM_BK = 32u;
constant uint MM_BN = 64u;
constant uint MM_STRIDE = 36u;
// Row tiles that share one weight tile in cache.
constant uint MM_BAND = 16u;

enum MmKind : uint {
    MM_F16 = 0u, MM_FP8 = 1u, MM_MXFP8 = 2u, MM_Q8_0 = 3u,
    MM_INT4_G32 = 4u, MM_Q4_0 = 5u, MM_BF16 = 6u,
    MM_ROCMFP4 = 7u, MM_ROCMFP4_FAST = 8u, MM_ROCMFP2 = 9u,
    MM_MXFP4 = 10u,
};

// Branchless E4M3FN byte quad to float4.
static inline float4 mm_e4m3_4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return float4(select(norm, sub, abs(norm) < half4(0.015625h)));
}

// Loads 8 weights from row `r` at `k0`.
template <uint KIND>
static inline void mm_load_w8(
    device const uchar *w, uint r, uint k0, uint sub, uint k,
    thread float4 &v0, thread float4 &v1, threadgroup const float *lut = nullptr) {
    if constexpr (KIND == MM_F16) {
        device const half *p = (device const half *)w + ulong(r) * k + k0 + sub * 8u;
        v0 = float4(half4(*(device const packed_half4 *)(p)));
        v1 = float4(half4(*(device const packed_half4 *)(p + 4u)));
    } else if constexpr (KIND == MM_BF16) {
        device const ushort *p = (device const ushort *)w + ulong(r) * k + k0 + sub * 8u;
        v0 = as_type<float4>(uint4(ushort4(*(device const packed_ushort4 *)(p))) << 16u);
        v1 = as_type<float4>(uint4(ushort4(*(device const packed_ushort4 *)(p + 4u))) << 16u);
    } else if constexpr (KIND == MM_FP8) {
        device const uchar *p = w + ulong(r) * k + k0 + sub * 8u;
        uchar4 q0 = uchar4(*(device const packed_uchar4 *)(p));
        uchar4 q1 = uchar4(*(device const packed_uchar4 *)(p + 4u));
        v0 = lut ? float4(lut[q0.x], lut[q0.y], lut[q0.z], lut[q0.w]) : mm_e4m3_4(q0);
        v1 = lut ? float4(lut[q1.x], lut[q1.y], lut[q1.z], lut[q1.w]) : mm_e4m3_4(q1);
    } else if constexpr (KIND == MM_MXFP8) {
        device const uchar *b = w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 33ull;
        float sc = as_type<float>(uint(b[0]) << 23u);
        device const uchar *p = b + 1u + sub * 8u;
        uchar4 q0 = uchar4(*(device const packed_uchar4 *)(p));
        uchar4 q1 = uchar4(*(device const packed_uchar4 *)(p + 4u));
        v0 = (lut ? float4(lut[q0.x], lut[q0.y], lut[q0.z], lut[q0.w]) : mm_e4m3_4(q0)) * sc;
        v1 = (lut ? float4(lut[q1.x], lut[q1.y], lut[q1.z], lut[q1.w]) : mm_e4m3_4(q1)) * sc;
    } else if constexpr (KIND == MM_Q8_0) {
        device const uchar *b = w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 34u;
        float sc = float(*(device const half *)b);
        device const uchar *p = b + 2u + sub * 8u;
        v0 = float4(char4(*(device const packed_char4 *)(p))) * sc;
        v1 = float4(char4(*(device const packed_char4 *)(p + 4u))) * sc;
    } else if constexpr (KIND == MM_INT4_G32) {
        device const ushort *b = (device const ushort *)(w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 18u);
        float sc = float(as_type<half>(b[0]));
        uint p0 = b[1u + sub * 2u], p1 = b[2u + sub * 2u];
        v0 = (float4(p0 & 15u, (p0 >> 4u) & 15u, (p0 >> 8u) & 15u, p0 >> 12u) - 8.0f) * sc;
        v1 = (float4(p1 & 15u, (p1 >> 4u) & 15u, (p1 >> 8u) & 15u, p1 >> 12u) - 8.0f) * sc;
    } else if constexpr (KIND == MM_ROCMFP4 || KIND == MM_ROCMFP4_FAST) {
        constexpr uint BLK = (KIND == MM_ROCMFP4) ? 18u : 17u;
        device const uchar *b = w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * BLK;
        float sc;
        rf4_decode8<float4, KIND == MM_ROCMFP4>(b, sub, sc, v0, v1);
        v0 *= sc; v1 *= sc;
    } else if constexpr (KIND == MM_ROCMFP2) {
        device const uchar *b = w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 10u;
        float sc;
        rf2_decode8<float4>(b, sub, sc, v0, v1);
        v0 *= sc; v1 *= sc;
    } else if constexpr (KIND == MM_MXFP4) {
        device const uchar *b = w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 17ull;
        float sc;
        mx4_decode8<float4>(b, sub, sc, v0, v1);
        v0 *= sc; v1 *= sc;
    } else {
        device const ushort *b = (device const ushort *)(w + (ulong(r) * (k >> 5u) + (k0 >> 5u)) * 18u);
        float sc = float(as_type<half>(b[0]));
        uint sh = (sub >> 1u) * 4u, bo = 1u + (sub & 1u) * 4u;
        uint w0 = b[bo], w1 = b[bo + 1u], w2 = b[bo + 2u], w3 = b[bo + 3u];
        v0 = (float4((w0 >> sh) & 15u, (w0 >> (sh + 8u)) & 15u, (w1 >> sh) & 15u, (w1 >> (sh + 8u)) & 15u) - 8.0f) * sc;
        v1 = (float4((w2 >> sh) & 15u, (w2 >> (sh + 8u)) & 15u, (w3 >> sh) & 15u, (w3 >> (sh + 8u)) & 15u) - 8.0f) * sc;
    }
}

// Loads one scalar weight element for K-tail boundaries.
template <uint KIND>
static inline float mm_load_w1(device const uchar *w, ulong idx) {
    if constexpr (KIND == MM_F16) return float(((device const half *)w)[idx]);
    else if constexpr (KIND == MM_BF16) return as_type<float>(uint(((device const ushort *)w)[idx]) << 16u);
    else if constexpr (KIND == MM_FP8) return mm_e4m3_4(uchar4(w[idx], 0, 0, 0)).x;
    else return 0.0f;
}

// Computes one BK-slice MMA into `acc` using streamed operands.
template <typename ST, typename MT, uint TM, uint TN, uint BK, uint STRIDE>
static inline void mm_mma_step(
    threadgroup ST sa[][STRIDE], threadgroup ST sb[][STRIDE],
    uint wm, uint wn, thread simdgroup_float8x8 (&acc)[TM][TN]) {
    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
        if constexpr (TM >= TN) {
            MT tb[TN];
            #pragma unroll
            for (uint j = 0u; j < TN; j++) simdgroup_load(tb[j], &sb[wn + j * 8u][kk], STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0u; i < TM; i++) {
                MT ta; simdgroup_load(ta, &sa[wm + i * 8u][kk], STRIDE);
                #pragma unroll
                for (uint j = 0u; j < TN; j++) simdgroup_multiply_accumulate(acc[i][j], ta, tb[j], acc[i][j]);
            }
        } else {
            MT ta[TM];
            #pragma unroll
            for (uint i = 0u; i < TM; i++) simdgroup_load(ta[i], &sa[wm + i * 8u][kk], STRIDE);
            #pragma unroll
            for (uint j = 0u; j < TN; j++) {
                MT tb; simdgroup_load(tb, &sb[wn + j * 8u][kk], STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0u; i < TM; i++) simdgroup_multiply_accumulate(acc[i][j], ta[i], tb, acc[i][j]);
            }
        }
    }
}

// Writes interior tiles via simdgroup_store, or boundary tiles safely.
template <uint TM, uint TN>
static inline void mm_store_full(
    device float *out, uint n, uint row0, uint col0, uint wm, uint wn,
    thread simdgroup_float8x8 (&acc)[TM][TN]) {
    #pragma unroll
    for (uint i = 0u; i < TM; i++) for (uint j = 0u; j < TN; j++)
        simdgroup_store(acc[i][j], out + ulong(row0 + wm + i * 8u) * n + col0 + wn + j * 8u, n);
}

static inline float mm_epi_act(float v, uint epi, float cap) {
    if (epi & 4u) {
        float z = v * 0.7071067811865475f, a = fabs(z), t = 1.0f / (1.0f + 0.3275911f * a);
        float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return 0.5f * v * (1.0f + (z < 0.0f ? -(1.0f - p * exp(-(a * a))) : (1.0f - p * exp(-(a * a)))));
    }
    if (epi & 8u) return 0.5f * v * (1.0f + tanh(clamp(0.7978846f * (v + 0.044715f * v * v * v), -8.0f, 8.0f)));
    if (epi & 16u) return v / (1.0f + exp(clamp(-v, -80.0f, 80.0f)));
    if (epi & 64u) return mx4_post(v, 1u, cap);
    if (epi & 128u) return mx4_post(v, 2u, cap);
    return v;
}

// Round-to-nearest-even float to bf16 bits.
static inline ushort mm_to_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return ushort((b >> 16u) | 0x0040u);
    return ushort((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

// Stages acc through sa/sb to keep matrix registers hot.
template <uint TM, uint TN, uint BN, uint WM_WARPS, uint WN_WARPS, uint Y_FMT = 0u>
static inline void mm_store_tg(
    device uchar *out, device const uchar *other, threadgroup float *buf,
    uint m, uint n, uint row0, uint col0, uint sg, uint wn, uint tid, uint epi, float cap,
    thread simdgroup_float8x8 (&acc)[TM][TN]) {
    constexpr uint THREADS = WM_WARPS * WN_WARPS * 32u, H = TM * 8u;
    uint sg_m = sg / WN_WARPS, c = tid & (BN - 1u), r0 = tid / BN, rstep = THREADS / BN, gc = col0 + c;
    float bv = ((epi & 1u) && gc < n) ? ((epi & 256u) ? float(((device const half *)other)[gc])
        : ((epi & 32u) ? as_type<float>(uint(((device const ushort *)other)[gc]) << 16u)
                       : ((device const float *)other)[gc])) : 0.0f;
    for (uint hw = 0u; hw < WM_WARPS; hw++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == hw) {
            #pragma unroll
            for (uint i = 0u; i < TM; i++) for (uint j = 0u; j < TN; j++)
                simdgroup_store(acc[i][j], buf + (i * 8u) * BN + wn + j * 8u, BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gc < n) for (uint r = r0; r < H; r += rstep) {
            uint gr = row0 + hw * H + r;
            if (gr >= m) break;
            float v = buf[r * BN + c];
            ulong idx = ulong(gr) * n + gc;
            if (epi & 1u) v += bv;
            else if (epi & 2u) v += (epi & 256u) ? float(((device const half *)other)[idx])
                : ((epi & 32u) ? as_type<float>(uint(((device const ushort *)other)[idx]) << 16u)
                               : ((device const float *)other)[idx]);
            if (epi & 220u) v = mm_epi_act(v, epi, cap);
            if constexpr (Y_FMT == 1u) ((device half *)out)[idx] = half(clamp(v, -65504.0f, 65504.0f));
            else if constexpr (Y_FMT == 2u) ((device ushort *)out)[idx] = mm_to_bf16(v);
            else ((device float *)out)[idx] = v;
        }
    }
}

// Loads an N x MM_BK tile into threadgroup half memory.
template <uint N, bool K_ALIGNED, uint SRC_FMT>
static inline void mm_load_h16(
    device const uchar *src, threadgroup half dst[][40u], uint base, uint limit, uint k, uint k0,
    uint tid, uint row_step, uint c, bool ok_c) {
    for (uint r = tid >> 2u; r < N; r += row_step) {
        uint g = base + r;
        if (g < limit && ok_c) {
            ulong off = ulong(g) * k + k0 + c;
            if constexpr (SRC_FMT == 1u) {
                device const half *p = (device const half *)src + off;
                *(threadgroup half4 *)(&dst[r][c]) = half4(*(device const packed_half4 *)p);
                *(threadgroup half4 *)(&dst[r][c + 4u]) = half4(*(device const packed_half4 *)(p + 4u));
            } else if constexpr (SRC_FMT == 2u) {
                device const ushort *p = (device const ushort *)src + off;
                float4 f0 = as_type<float4>(uint4(ushort4(*(device const packed_ushort4 *)p)) << 16u);
                float4 f1 = as_type<float4>(uint4(ushort4(*(device const packed_ushort4 *)(p + 4u))) << 16u);
                *(threadgroup half4 *)(&dst[r][c]) = half4(clamp(f0, -65504.0f, 65504.0f));
                *(threadgroup half4 *)(&dst[r][c + 4u]) = half4(clamp(f1, -65504.0f, 65504.0f));
            } else {
                device const float *p = (device const float *)src + off;
                *(threadgroup half4 *)(&dst[r][c]) = half4(clamp(float4(*(device const packed_float4 *)p), -65504.0f, 65504.0f));
                *(threadgroup half4 *)(&dst[r][c + 4u]) = half4(clamp(float4(*(device const packed_float4 *)(p + 4u)), -65504.0f, 65504.0f));
            }
        } else if constexpr (K_ALIGNED) {
            *(threadgroup half4 *)(&dst[r][c]) = half4(0.0h);
            *(threadgroup half4 *)(&dst[r][c + 4u]) = half4(0.0h);
        } else {
            for (uint i = 0u; i < 8u; i++) {
                bool ok = g < limit && k0 + c + i < k;
                ulong off = ulong(g) * k + k0 + c + i;
                if constexpr (SRC_FMT == 1u) dst[r][c + i] = ok ? ((device const half *)src)[off] : half(0.0h);
                else if constexpr (SRC_FMT == 2u) dst[r][c + i] = ok ? half(clamp(as_type<float>(uint(((device const ushort *)src)[off]) << 16u), -65504.0f, 65504.0f)) : half(0.0h);
                else dst[r][c + i] = ok ? half(clamp(((device const float *)src)[off], -65504.0f, 65504.0f)) : half(0.0h);
            }
        }
    }
}

// Native FP16 simdgroup_half8x8 GEMM for half or bf16 weights.
template <uint BM, uint BN, uint WM_WARPS, uint WN_WARPS, bool K_ALIGNED, uint X_FMT, uint W_FMT, uint Y_FMT>
static inline void mm_body_h16(
    device const uchar *x, device const uchar *w, device uchar *out,
    uint m, uint n, uint k, uint epi, device const uchar *other, float cap, uint tg_id, uint tid,
    threadgroup uint *raw_u) {
    constexpr uint HSTRIDE = 40u, THREADS = WM_WARPS * WN_WARPS * 32u;
    constexpr uint TM = (BM / WM_WARPS) / 8u, TN = (BN / WN_WARPS) / 8u;
    threadgroup half (*sa)[HSTRIDE] = (threadgroup half (*)[HSTRIDE])raw_u;
    threadgroup half (*sb)[HSTRIDE] = (threadgroup half (*)[HSTRIDE])((threadgroup half *)raw_u + BM * HSTRIDE);
    uint2 origin = ml_tile_origin(tg_id, m, n, BM, BN, MM_BAND);
    uint row0 = origin.x, col0 = origin.y;
    if (row0 >= m || col0 >= n) return;
    uint sg = tid >> 5u, wm = (sg / WN_WARPS) * (TM * 8u), wn = (sg % WN_WARPS) * (TN * 8u);
    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint i = 0u; i < TM; i++) for (uint j = 0u; j < TN; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint row_step = THREADS >> 2u, c = (tid & 3u) * 8u;
    for (uint k0 = 0u; k0 < k; k0 += MM_BK) {
        bool ok_c = K_ALIGNED || (k0 + c + 8u <= k);
        mm_load_h16<BM, K_ALIGNED, X_FMT>(x, sa, row0, m, k, k0, tid, row_step, c, ok_c);
        mm_load_h16<BN, K_ALIGNED, W_FMT>(w, sb, col0, n, k, k0, tid, row_step, c, ok_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_mma_step<half, simdgroup_half8x8, TM, TN, MM_BK, HSTRIDE>(sa, sb, wm, wn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Y_FMT == 0u && epi == 0u && row0 + BM <= m && col0 + BN <= n) mm_store_full((device float *)out, n, row0, col0, wm, wn, acc);
    else mm_store_tg<TM, TN, BN, WM_WARPS, WN_WARPS, Y_FMT>(out, other, (threadgroup float *)raw_u, m, n, row0, col0, sg, wn, tid, epi, cap, acc);
}

// Sums bf16 weights in K steps of 16.
template <uint TM, uint TN, uint BM, uint BN, uint STRIDE, uint RSTEP4, bool FULL>
static inline void mm_bf16_k16(
    threadgroup float (*sa)[STRIDE], threadgroup float (*sb)[STRIDE],
    device const float *x, device const uchar *w, uint m, uint n, uint k,
    uint row0, uint col0, uint r0, uint c4, uint wm, uint wn,
    thread simdgroup_float8x8 (&acc)[TM][TN]) {
    for (uint k0 = 0u; k0 < k; k0 += 16u) {
        #pragma unroll
        for (uint r = r0; r < BM; r += RSTEP4)
            *(threadgroup float4 *)(&sa[r][c4]) = (FULL || row0 + r < m) ? *(device const float4 *)(x + ulong(row0 + r) * k + k0 + c4) : float4(0.0f);
        #pragma unroll
        for (uint r = r0; r < BN; r += RSTEP4) {
            ushort4 q = (FULL || col0 + r < n) ? ushort4(*(device const packed_ushort4 *)((device const ushort *)w + ulong(col0 + r) * k + k0 + c4)) : ushort4(0u);
            *(threadgroup float4 *)(&sb[r][c4]) = as_type<float4>(uint4(q) << 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_mma_step<float, simdgroup_float8x8, TM, TN, 16u, STRIDE>(sa, sb, wm, wn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Direct simdgroup_float8x8 tiled GEMM (max 8 accs/warp to avoid spills).
template <uint KIND, uint BM, uint BN, uint BK, uint STRIDE, uint WM_WARPS, uint WN_WARPS, bool K_ALIGNED>
static inline void mm_body(
    device const float *x, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint epi, device const float *other, float cap, uint tg_id, uint tid,
    threadgroup float *raw) {
    threadgroup float (*sa)[STRIDE] = (threadgroup float (*)[STRIDE])raw;
    threadgroup float (*sb)[STRIDE] = (threadgroup float (*)[STRIDE])(raw + BM * STRIDE);
    constexpr uint THREADS = WM_WARPS * WN_WARPS * 32u;
    constexpr uint TM = (BM / WM_WARPS) / 8u, TN = (BN / WN_WARPS) / 8u;
    constexpr uint SUB_SHIFT = (BK == 16u) ? 1u : 2u;
    uint2 origin = ml_tile_origin(tg_id, m, n, BM, BN, MM_BAND);
    uint row0 = origin.x, col0 = origin.y;
    if (row0 >= m || col0 >= n) return;

    uint sg = tid >> 5u;
    uint wm = (sg / WN_WARPS) * (TM * 8u), wn = (sg % WN_WARPS) * (TN * 8u);
    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint i = 0u; i < TM; i++)
        #pragma unroll
        for (uint j = 0u; j < TN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if constexpr (K_ALIGNED && KIND == MM_BF16 && BK == 16u) {
        constexpr uint RSTEP4 = THREADS >> 2u;
        uint r0 = tid >> 2u, c4 = (tid & 3u) * 4u;
        bool full = row0 + BM <= m && col0 + BN <= n;
        if (full) {
            if constexpr (BM == 64u && BN == 64u) {
                device const float *xp = x + ulong(row0 + r0) * k + c4;
                device const ushort *wp = (device const ushort *)w + ulong(col0 + r0) * k + c4;
                for (uint k0 = 0u; k0 < k; k0 += 16u) {
                    *(threadgroup float4 *)(&sa[r0][c4]) = *(device const float4 *)(xp + k0);
                    ushort4 q = ushort4(*(device const packed_ushort4 *)(wp + k0));
                    *(threadgroup float4 *)(&sb[r0][c4]) = as_type<float4>(uint4(q) << 16u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    mm_mma_step<float, simdgroup_float8x8, TM, TN, BK, STRIDE>(sa, sb, wm, wn, acc);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                mm_bf16_k16<TM, TN, BM, BN, STRIDE, RSTEP4, true>(sa, sb, x, w, m, n, k, row0, col0, r0, c4, wm, wn, acc);
            }
        } else {
            mm_bf16_k16<TM, TN, BM, BN, STRIDE, RSTEP4, false>(sa, sb, x, w, m, n, k, row0, col0, r0, c4, wm, wn, acc);
        }
        if (epi == 0u && full) mm_store_full(out, n, row0, col0, wm, wn, acc);
        else mm_store_tg<TM, TN, BN, WM_WARPS, WN_WARPS>((device uchar *)out, (device const uchar *)other, raw, m, n, row0, col0, sg, wn, tid, epi, cap, acc);
        return;
    }

    uint sub = tid & ((BK >> 3u) - 1u), row_step = THREADS >> SUB_SHIFT, c = sub * 8u;
    for (uint k0 = 0u; k0 < k; k0 += BK) {
        bool ok_c = K_ALIGNED || (k0 + c + 8u <= k);
        for (uint r = tid >> SUB_SHIFT; r < BM; r += row_step) {
            uint gr = row0 + r;
            if (gr < m && ok_c) {
                device const float *xp = x + ulong(gr) * k + k0 + c;
                if constexpr (K_ALIGNED) {
                    *(threadgroup float4 *)(&sa[r][c]) = *(device const float4 *)(xp);
                    *(threadgroup float4 *)(&sa[r][c + 4u]) = *(device const float4 *)(xp + 4u);
                } else {
                    *(threadgroup float4 *)(&sa[r][c]) = float4(*(device const packed_float4 *)(xp));
                    *(threadgroup float4 *)(&sa[r][c + 4u]) = float4(*(device const packed_float4 *)(xp + 4u));
                }
            } else if constexpr (K_ALIGNED) {
                *(threadgroup float4 *)(&sa[r][c]) = float4(0.0f);
                *(threadgroup float4 *)(&sa[r][c + 4u]) = float4(0.0f);
            } else {
                for (uint i = 0u; i < 8u; i++)
                    sa[r][c + i] = (gr < m && k0 + c + i < k) ? x[ulong(gr) * k + k0 + c + i] : 0.0f;
            }
        }
        for (uint r = tid >> SUB_SHIFT; r < BN; r += row_step) {
            uint gc = col0 + r;
            if (gc < n && ok_c) {
                float4 b0, b1;
                mm_load_w8<KIND>(w, gc, k0, sub, k, b0, b1);
                *(threadgroup float4 *)(&sb[r][c]) = b0;
                *(threadgroup float4 *)(&sb[r][c + 4u]) = b1;
            } else if constexpr (K_ALIGNED) {
                *(threadgroup float4 *)(&sb[r][c]) = float4(0.0f);
                *(threadgroup float4 *)(&sb[r][c + 4u]) = float4(0.0f);
            } else {
                for (uint i = 0u; i < 8u; i++)
                    sb[r][c + i] = (gc < n && k0 + c + i < k) ? mm_load_w1<KIND>(w, ulong(gc) * k + k0 + c + i) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_mma_step<float, simdgroup_float8x8, TM, TN, BK, STRIDE>(sa, sb, wm, wn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (epi == 0u && row0 + BM <= m && col0 + BN <= n) mm_store_full(out, n, row0, col0, wm, wn, acc);
    else mm_store_tg<TM, TN, BN, WM_WARPS, WN_WARPS>((device uchar *)out, (device const uchar *)other, raw, m, n, row0, col0, sg, wn, tid, epi, cap, acc);
}

#define MM_ARGS device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device float *out [[buffer(2)]], constant uint &m [[buffer(3)]], constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]], constant uint &epi [[buffer(6)]], device const float *other [[buffer(7)]], constant float &cap [[buffer(8)]], uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define MM_PAIR_BK(S, K, BK, ST, AL) \
kernel void mm32_##S(MM_ARGS) { threadgroup float raw[(32u + MM_BN) * ST]; mm_body<K, 32u, MM_BN, BK, ST, 2u, 2u, AL>(x, w, out, m, n, k, epi, other, cap, tg_id, tid, raw); } \
kernel void mm64_##S(MM_ARGS) { threadgroup float raw[(64u + MM_BN) * ST]; mm_body<K, 64u, MM_BN, BK, ST, 2u, 4u, AL>(x, w, out, m, n, k, epi, other, cap, tg_id, tid, raw); }
#define MM_DENSE(S, K, BK, ST) MM_PAIR_BK(S, K, BK, ST, true) MM_PAIR_BK(S##_tail, K, BK, ST, false)
#define MM_BLOCK(S, K) \
kernel void mm16_##S(MM_ARGS) { threadgroup float raw[(16u + 32u) * MM_STRIDE]; mm_body<K, 16u, 32u, MM_BK, MM_STRIDE, 1u, 4u, true>(x, w, out, m, n, k, epi, other, cap, tg_id, tid, raw); } \
MM_PAIR_BK(S, K, MM_BK, MM_STRIDE, true)

MM_DENSE(f16, MM_F16, MM_BK, MM_STRIDE)

#define MM_H16_ARGS device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device uchar *out [[buffer(2)]], constant uint &m [[buffer(3)]], constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]], constant uint &epi [[buffer(6)]], device const uchar *other [[buffer(7)]], constant float &cap [[buffer(8)]], uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define MM_H16_PAIR(P, S, AL, XF, WF, YF) \
kernel void mm32_##P##_##S(MM_H16_ARGS) { threadgroup uint u[((32u + MM_BN) * 40u) / 2u]; mm_body_h16<32u, MM_BN, 2u, 2u, AL, XF, WF, YF>(x, w, out, m, n, k, epi, other, cap, tg_id, tid, u); } \
kernel void mm64_##P##_##S(MM_H16_ARGS) { threadgroup uint u[((64u + MM_BN) * 40u) / 2u]; mm_body_h16<64u, MM_BN, 2u, 4u, AL, XF, WF, YF>(x, w, out, m, n, k, epi, other, cap, tg_id, tid, u); }
#define MM_H16_SET(P, S, XF, WF, YF) MM_H16_PAIR(P, S, true, XF, WF, YF) MM_H16_PAIR(P, S##_tail, false, XF, WF, YF)
MM_H16_SET(f16, xy16, 1u, 1u, 1u)
MM_H16_SET(f16, x16, 1u, 1u, 0u)
MM_H16_SET(f16, y16, 0u, 1u, 1u)
MM_H16_SET(bf16, h16, 0u, 2u, 0u)
MM_H16_SET(bf16, h16_ybf, 0u, 2u, 2u)
MM_H16_SET(bf16, h16_xbf, 2u, 2u, 0u)
MM_H16_SET(bf16, h16_xybf, 2u, 2u, 2u)
MM_DENSE(bf16, MM_BF16, 16u, 20u)
MM_DENSE(fp8, MM_FP8, MM_BK, MM_STRIDE)
MM_BLOCK(mxfp8, MM_MXFP8)
MM_BLOCK(q8_0, MM_Q8_0)
MM_BLOCK(int4_g32, MM_INT4_G32)
MM_BLOCK(q4_0, MM_Q4_0)
MM_BLOCK(rocmfp4, MM_ROCMFP4)
MM_BLOCK(rocmfp4_fast, MM_ROCMFP4_FAST)
MM_BLOCK(rocmfp2, MM_ROCMFP2)
MM_BLOCK(mxfp4, MM_MXFP4)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
constant uint MM_TX_STRIDE = 40u;
using MmTxDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using MmTxGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

// Metal 4 matmul2d with bfloat SMEM, LUT, split-K.
template <uint KIND, uint BM, uint BN, uint NSG>
static inline void mm_tx_body(
    device const float *x, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint epi, float cap, uint2 tg, uint tid,
    threadgroup bfloat sb[BN][MM_TX_STRIDE], threadgroup float *lut) {
    constexpr bool USE_LUT = (KIND == MM_MXFP8) || (KIND == MM_FP8);
    if constexpr (USE_LUT) {
        if (tid < 64u) { uint b = tid << 2u; *(threadgroup float4 *)(&lut[b]) = mm_e4m3_4(uchar4(b, b + 1u, b + 2u, b + 3u)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 origin = ml_tile_origin(tg.x, m, n, BM, BN, MM_BAND);
    uint row0 = origin.x, col0 = origin.y;
    if (row0 >= m || col0 >= n) return;
    uint rem_m = min(BM, m - row0), rem_n = min(BN, n - col0);
    uint nsteps = k / MM_BK, chunk = (nsteps + ks - 1u) / ks;
    uint s0 = tg.y * chunk, s1 = min(nsteps, s0 + chunk);
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, MM_BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<MmTxDevF, MmTxGrpB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    MmTxGrpB tb(&sb[0][0], dextents<int32_t, 2>(int(MM_BK), int(rem_n)), array<int32_t, 2>({1, int(MM_TX_STRIDE)}));
    uint sub = tid & 3u, c = sub * 8u, r0 = tid >> 2u;
    for (uint st = s0; st < s1; st++) {
        uint k0 = st * MM_BK;
        #pragma unroll
        for (uint r = r0; r < BN; r += NSG * 8u) {
            float4 b0 = 0.0f, b1 = 0.0f;
            if (col0 + r < n) mm_load_w8<KIND>(w, col0 + r, k0, sub, k, b0, b1, USE_LUT ? lut : nullptr);
            *(threadgroup bfloat4 *)(&sb[r][c]) = bfloat4(b0);
            *(threadgroup bfloat4 *)(&sb[r][c + 4u]) = bfloat4(b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MmTxDevF ta((device float *)(x + ulong(row0) * k + k0), dextents<int32_t, 2>(int(MM_BK), int(rem_m)), array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (epi != 0u) {
        uint post = (epi & 128u) ? 2u : 1u;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = mx4_post(acc[i], post, cap);
        }
    }
    device float *dst = out + ulong(tg.y) * ulong(m) * ulong(n);
    acc.store(MmTxDevF(dst + ulong(row0) * n + col0, dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(n)})));
}

#define MM_TX_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device float *out [[buffer(2)]], constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]], \
    constant uint &ks [[buffer(6)]], constant uint &epi [[buffer(7)]], \
    constant float &cap [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define MM_TX_ONE(NAME, K, BM, BN, NSG) \
kernel void NAME(MM_TX_ARGS) { \
    threadgroup bfloat sb[BN][MM_TX_STRIDE]; \
    threadgroup float lut[((K) == MM_MXFP8 || (K) == MM_FP8) ? 256u : 1u]; \
    mm_tx_body<K, BM, BN, NSG>(x, w, out, m, n, k, ks, epi, cap, tg, tid, sb, lut); \
}

#define MM_TX_TRIPLE(S, K) \
    MM_TX_ONE(mm_tx16_##S, K, 16u, 32u, 4u) \
    MM_TX_ONE(mm_tx32_##S, K, 32u, 64u, 4u) \
    MM_TX_ONE(mm_tx64_##S, K, 64u, 128u, 8u)

MM_TX_TRIPLE(f16, MM_F16)
MM_TX_TRIPLE(fp8, MM_FP8)
MM_TX_TRIPLE(mxfp8, MM_MXFP8)
MM_TX_TRIPLE(mxfp4, MM_MXFP4)
MM_TX_TRIPLE(q8_0, MM_Q8_0)
MM_TX_TRIPLE(int4_g32, MM_INT4_G32)
MM_TX_TRIPLE(q4_0, MM_Q4_0)
MM_TX_TRIPLE(rocmfp4, MM_ROCMFP4)
MM_TX_TRIPLE(rocmfp4_fast, MM_ROCMFP4_FAST)
MM_TX_TRIPLE(rocmfp2, MM_ROCMFP2)

// Coalesced MXFP8/FP8 to BF16 dequant for large-M prefill.
template <bool MX>
static inline void mm_dequant_e4m3(
    device const uchar *w, device bfloat4 *out, uint count, uint tg_id, uint tid, threadgroup float *lut) {
    if (tid < 64u) { uint b = tid << 2u; *(threadgroup float4 *)(&lut[b]) = mm_e4m3_4(uchar4(b, b + 1u, b + 2u, b + 3u)); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = tg_id * 2048u + tid;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        uint gid = base + j * 256u;
        if constexpr (MX) {
            uint blk = gid >> 3u, sub = gid & 7u;
            if (blk >= count) return;
            device const uchar *b = w + ulong(blk) * 33ull;
            float sc = as_type<float>(uint(b[0]) << 23u);
            uchar4 q = uchar4(*(device const packed_uchar4 *)(b + 1u + sub * 4u));
            out[ulong(blk) * 8ull + sub] = bfloat4(float4(lut[q.x], lut[q.y], lut[q.z], lut[q.w]) * sc);
        } else {
            if (gid >= count) return;
            uchar4 q = uchar4(*(device const packed_uchar4 *)(w + ulong(gid) * 4ull));
            out[gid] = bfloat4(float4(lut[q.x], lut[q.y], lut[q.z], lut[q.w]));
        }
    }
}
#define MM_DEQ_ENTRY(NAME, MX) \
kernel void NAME(device const uchar *w [[buffer(0)]], device bfloat4 *out [[buffer(1)]], \
    constant uint &cnt [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { threadgroup float lut[256]; mm_dequant_e4m3<MX>(w, out, cnt, tg_id, tid, lut); }
MM_DEQ_ENTRY(mm_dequant_mxfp8_bf16, true)
MM_DEQ_ENTRY(mm_dequant_fp8_bf16, false)

// Coalesced MXFP4 to BF16 dequant for large-M prefill.
kernel void mm_dequant_mxfp4_bf16(
    device const uchar *w [[buffer(0)]], device bfloat4 *out [[buffer(1)]],
    constant uint &cnt [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint base = tg_id * 2048u + tid;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        uint gid = base + j * 256u;
        uint blk = gid >> 3u, sub = gid & 7u;
        if (blk >= cnt) return;
        device const uchar *b = w + ulong(blk) * 17ull;
        float sc = as_type<float>(uint(b[0]) << 23u);
        uint bo = 1u + sub * 2u;
        half4 v = mx4_e2m1_2b(b[bo], b[bo + 1u]);
        out[ulong(blk) * 8ull + sub] = bfloat4(float4(v) * sc);
    }
}
#endif
