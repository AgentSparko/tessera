#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint BM_THREADS = 128u;

enum BmKind : uint {
    BM_MXFP8 = 0u,
    BM_Q8_0 = 1u,
    BM_INT4_G32 = 2u,
    BM_Q4_0 = 3u,
    BM_ROCMFP4 = 4u,
    BM_ROCMFP4_FAST = 5u,
    BM_ROCMFP2 = 6u,
};

// Packed uint2 E4M3 to half4 decode.
static inline half4 bm_e4m3_4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

// Builds a 256-entry half E4M3 lookup table.
static inline void bm_e4m3_lut(threadgroup half lut[256], uint tid) {
    if (tid < 64u) {
        uint b = tid << 2u;
        *(threadgroup half4 *)(&lut[b]) = bm_e4m3_4(uchar4(b, b + 1u, b + 2u, b + 3u));
    }
}

template <uint KIND>
static inline void bm_decode8(
    device const uchar *b, uint lane_sub, threadgroup const half *lut,
    thread float &scale, thread half4 &wa, thread half4 &wb) {
    if constexpr (KIND == BM_MXFP8) {
        scale = as_type<float>(uint(b[0]) << 23u);
        uint sub = lane_sub * 8u;
        uchar4 c0 = uchar4(*(device const packed_uchar4 *)(b + 1u + sub));
        uchar4 c1 = uchar4(*(device const packed_uchar4 *)(b + 5u + sub));
        wa = lut ? half4(lut[c0.x], lut[c0.y], lut[c0.z], lut[c0.w]) : bm_e4m3_4(c0);
        wb = lut ? half4(lut[c1.x], lut[c1.y], lut[c1.z], lut[c1.w]) : bm_e4m3_4(c1);
    } else if constexpr (KIND == BM_Q8_0) {
        scale = float(*(device const half *)b);
        uint sub = lane_sub * 8u;
        char4 c0 = char4(*(device const packed_char4 *)(b + 2u + sub));
        char4 c1 = char4(*(device const packed_char4 *)(b + 6u + sub));
        wa = half4(c0);
        wb = half4(c1);
    } else if constexpr (KIND == BM_INT4_G32) {
        scale = float(*(device const half *)b);
        ushort2 raw2 = *(device const packed_ushort2 *)(b + 2u + lane_sub * 4u);
        ushort2 lo0 = ushort2(raw2.x & 0xFu, (raw2.x >> 4u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi0 = ushort2((raw2.x >> 8u) & 0xFu, raw2.x >> 12u) | ushort2(0x6400u);
        ushort2 lo1 = ushort2(raw2.y & 0xFu, (raw2.y >> 4u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi1 = ushort2((raw2.y >> 8u) & 0xFu, raw2.y >> 12u) | ushort2(0x6400u);
        wa = half4(as_type<half2>(lo0), as_type<half2>(hi0)) - half4(1032.0h);
        wb = half4(as_type<half2>(lo1), as_type<half2>(hi1)) - half4(1032.0h);
    } else if constexpr (KIND == BM_ROCMFP4 || KIND == BM_ROCMFP4_FAST) {
        rf4_decode8<half4, KIND == BM_ROCMFP4>(b, lane_sub, scale, wa, wb);
    } else if constexpr (KIND == BM_ROCMFP2) {
        rf2_decode8<half4>(b, lane_sub, scale, wa, wb);
    } else {
        // Low nibbles hold elements 0..15, high hold 16..31.
        scale = float(*(device const half *)b);
        uint hi = lane_sub >> 1u;
        uint boff = (lane_sub & 1u) * 8u;
        ushort2 r0 = *(device const packed_ushort2 *)(b + 2u + boff);
        ushort2 r1 = *(device const packed_ushort2 *)(b + 6u + boff);
        ushort2 q0 = hi ? (r0 >> 4u) : r0;
        ushort2 q1 = hi ? (r1 >> 4u) : r1;
        ushort2 lo0 = ushort2(q0.x & 0xFu, (q0.x >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi0 = ushort2(q0.y & 0xFu, (q0.y >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 lo1 = ushort2(q1.x & 0xFu, (q1.x >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi1 = ushort2(q1.y & 0xFu, (q1.y >> 8u) & 0xFu) | ushort2(0x6400u);
        wa = half4(as_type<half2>(lo0), as_type<half2>(hi0)) - half4(1032.0h);
        wb = half4(as_type<half2>(lo1), as_type<half2>(hi1)) - half4(1032.0h);
    }
}

// Unpacks 8 Q4_0 bytes into low and high halves.
static inline void bm_q4_unpack8(
    ushort2 r0,
    ushort2 r1,
    thread half4 &lo_a,
    thread half4 &lo_b,
    thread half4 &hi_a,
    thread half4 &hi_b) {
    ushort2 l0 = ushort2(r0.x & 0xFu, (r0.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l1 = ushort2(r0.y & 0xFu, (r0.y >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l2 = ushort2(r1.x & 0xFu, (r1.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l3 = ushort2(r1.y & 0xFu, (r1.y >> 8u) & 0xFu) | ushort2(0x6400u);
    lo_a = half4(as_type<half2>(l0), as_type<half2>(l1)) - half4(1032.0h);
    lo_b = half4(as_type<half2>(l2), as_type<half2>(l3)) - half4(1032.0h);

    ushort2 s0 = r0 >> 4u;
    ushort2 s1 = r1 >> 4u;
    ushort2 h0 = ushort2(s0.x & 0xFu, (s0.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h1 = ushort2(s0.y & 0xFu, (s0.y >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h2 = ushort2(s1.x & 0xFu, (s1.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h3 = ushort2(s1.y & 0xFu, (s1.y >> 8u) & 0xFu) | ushort2(0x6400u);
    hi_a = half4(as_type<half2>(h0), as_type<half2>(h1)) - half4(1032.0h);
    hi_b = half4(as_type<half2>(h2), as_type<half2>(h3)) - half4(1032.0h);
}

template <uint KIND>
static inline constexpr uint bm_block_bytes() {
    if constexpr (KIND == BM_MXFP8) return 33u;
    else if constexpr (KIND == BM_Q8_0) return 34u;
    else if constexpr (KIND == BM_ROCMFP4_FAST) return 17u;
    else if constexpr (KIND == BM_ROCMFP2) return 10u;
    else return 18u;
}

static inline void bm_q4_half(
    device const uchar *bp,
    uint boff_in,
    thread float &sc,
    thread float4 &fla,
    thread float4 &flb,
    thread float4 &fha,
    thread float4 &fhb) {
    sc = float(*(device const half *)bp);
    ushort2 r0q = *(device const packed_ushort2 *)(bp + boff_in);
    ushort2 r1q = *(device const packed_ushort2 *)(bp + boff_in + 4u);
    half4 la, lb, ha, hb;
    bm_q4_unpack8(r0q, r1q, la, lb, ha, hb);
    fla = float4(la);
    flb = float4(lb);
    fha = float4(ha);
    fhb = float4(hb);
}

static inline void bm_int4_unpack4(ushort2 raw2, thread float4 &fa, thread float4 &fb) {
    ushort2 lo0 = ushort2(raw2.x & 0xFu, (raw2.x >> 4u) & 0xFu) | ushort2(0x6400u);
    ushort2 hi0 = ushort2((raw2.x >> 8u) & 0xFu, raw2.x >> 12u) | ushort2(0x6400u);
    ushort2 lo1 = ushort2(raw2.y & 0xFu, (raw2.y >> 4u) & 0xFu) | ushort2(0x6400u);
    ushort2 hi1 = ushort2((raw2.y >> 8u) & 0xFu, raw2.y >> 12u) | ushort2(0x6400u);
    fa = float4(half4(as_type<half2>(lo0), as_type<half2>(hi0)) - half4(1032.0h));
    fb = float4(half4(as_type<half2>(lo1), as_type<half2>(hi1)) - half4(1032.0h));
}

static inline void bm_int4_half(
    device const uchar *bp,
    uint boff_in,
    thread float &sc,
    thread float4 &f0,
    thread float4 &f1,
    thread float4 &f2,
    thread float4 &f3) {
    sc = float(*(device const half *)bp);
    ushort2 r0 = *(device const packed_ushort2 *)(bp + boff_in);
    ushort2 r1 = *(device const packed_ushort2 *)(bp + boff_in + 4u);
    bm_int4_unpack4(r0, f0, f1);
    bm_int4_unpack4(r1, f2, f3);
}

template <uint KIND>
static inline void bm_decode_half(
    device const uchar *bp,
    uint boff_in,
    thread float &sc,
    thread float4 &fla,
    thread float4 &flb,
    thread float4 &fha,
    thread float4 &fhb) {
    if constexpr (KIND == BM_Q4_0) {
        bm_q4_half(bp, boff_in, sc, fla, flb, fha, fhb);
    } else {
        bm_int4_half(bp, boff_in, sc, fla, flb, fha, fhb);
    }
}

// NC output columns per warp, MT rows per tile.
template <uint KIND, uint MT, uint NC, bool SPLIT_K = false>
static inline void bm_dec_body(
    device const float *x, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint2 tg, uint tid, threadgroup half *lut) {
    if constexpr (KIND == BM_MXFP8) {
        bm_e4m3_lut(lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint BB = bm_block_bytes<KIND>();
    constexpr bool HALF_BLK = (KIND == BM_Q4_0) || (KIND == BM_INT4_G32);
    constexpr uint BLK_STRIDE = HALF_BLK ? 16u : 8u;
    uint sg = tid >> 5u, lane = tid & 31u, col0 = (tg.x * 4u + sg) * NC;
    uint r0 = SPLIT_K ? 0u : (tg.y * MT);
    if (col0 >= n || r0 >= m) return;

    uint nblk = k >> 5u;
    ulong row_bytes = ulong(nblk) * ulong(BB);
    uint b0 = HALF_BLK ? (lane >> 1u) : (lane >> 2u);
    uint lane_sub = HALF_BLK ? (lane & 1u) : (lane & 3u);
    uint elem_sub = (KIND == BM_INT4_G32) ? (lane_sub * 16u) : (lane_sub * 8u);
    uint boff_in = 2u + lane_sub * 8u;
    device const uchar *p0 = w + ulong(col0) * row_bytes;
    uint blk_start = 0u, blk_end = nblk;
    if constexpr (SPLIT_K) {
        uint chunk = (nblk + ks - 1u) / ks;
        blk_start = tg.y * chunk;
        blk_end = min(nblk, blk_start + chunk);
    }

    ulong xrow[MT];
    #pragma unroll
    for (uint r = 0u; r < MT; r++) xrow[r] = ulong(min(r0 + r, m - 1u)) * ulong(k);

    float acc[NC][MT];
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) acc[c][r] = 0.0f;
    }

    for (uint blk = blk_start + b0; blk < blk_end; blk += BLK_STRIDE) {
        ulong boff = ulong(blk) * ulong(BB);
        uint xoff = (blk << 5u) + elem_sub;

        if constexpr (HALF_BLK) {
            uint xoff_hi = xoff + ((KIND == BM_Q4_0) ? 16u : 8u);
            if constexpr (MT <= 2u) {
                float4 xla[MT], xlb[MT], xha[MT], xhb[MT];
                #pragma unroll
                for (uint r = 0u; r < MT; r++) {
                    device const float *xl = x + xrow[r] + ulong(xoff);
                    device const float *xh = x + xrow[r] + ulong(xoff_hi);
                    xla[r] = *(device const float4 *)(xl);
                    xlb[r] = *(device const float4 *)(xl + 4u);
                    xha[r] = *(device const float4 *)(xh);
                    xhb[r] = *(device const float4 *)(xh + 4u);
                }
                #pragma unroll
                for (uint c = 0u; c < NC; c++) {
                    if (c == 0u || col0 + c < n) {
                        float sc;
                        float4 fla, flb, fha, fhb;
                        bm_decode_half<KIND>(p0 + ulong(c) * row_bytes + boff, boff_in, sc, fla, flb, fha, fhb);
                        #pragma unroll
                        for (uint r = 0u; r < MT; r++) {
                            float d = dot(xla[r], fla) + dot(xlb[r], flb) + dot(xha[r], fha) + dot(xhb[r], fhb);
                            acc[c][r] = fma(sc, d, acc[c][r]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint c = 0u; c < NC; c++) {
                    if (c == 0u || col0 + c < n) {
                        float sc;
                        float4 fla, flb, fha, fhb;
                        bm_decode_half<KIND>(p0 + ulong(c) * row_bytes + boff, boff_in, sc, fla, flb, fha, fhb);
                        #pragma unroll
                        for (uint r = 0u; r < MT; r++) {
                            device const float *xl = x + xrow[r] + ulong(xoff);
                            device const float *xh = x + xrow[r] + ulong(xoff_hi);
                            float d = dot(*(device const float4 *)(xl), fla)
                                + dot(*(device const float4 *)(xl + 4u), flb)
                                + dot(*(device const float4 *)(xh), fha)
                                + dot(*(device const float4 *)(xh + 4u), fhb);
                            acc[c][r] = fma(sc, d, acc[c][r]);
                        }
                    }
                }
            }
        } else if constexpr (MT <= 2u) {
            float4 xa[MT], xb[MT];
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                device const float *xr = x + xrow[r] + ulong(xoff);
                xa[r] = *(device const float4 *)(xr);
                xb[r] = *(device const float4 *)(xr + 4u);
            }
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) {
                    float sc;
                    half4 wa, wb;
                    bm_decode8<KIND>(p0 + ulong(c) * row_bytes + boff, lane_sub, lut, sc, wa, wb);
                    float4 fa = float4(wa);
                    float4 fb = float4(wb);
                    #pragma unroll
                    for (uint r = 0u; r < MT; r++) {
                        acc[c][r] = fma(sc, dot(xa[r], fa) + dot(xb[r], fb), acc[c][r]);
                    }
                }
            }
        } else {
            // Stream x from L1 cache to keep registers unspilled.
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) {
                    float sc;
                    half4 wa, wb;
                    bm_decode8<KIND>(p0 + ulong(c) * row_bytes + boff, lane_sub, lut, sc, wa, wb);
                    float4 fa = float4(wa);
                    float4 fb = float4(wb);
                    #pragma unroll
                    for (uint r = 0u; r < MT; r++) {
                        device const float *xr = x + xrow[r] + ulong(xoff);
                        float4 xa = *(device const float4 *)(xr);
                        float4 xb = *(device const float4 *)(xr + 4u);
                        acc[c][r] = fma(sc, dot(xa, fa) + dot(xb, fb), acc[c][r]);
                    }
                }
            }
        }
    }

    device float *dst = SPLIT_K ? (out + ulong(tg.y) * ulong(m) * ulong(n)) : out;
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        float sums[NC];
        #pragma unroll
        for (uint c = 0u; c < NC; c++) {
            sums[c] = simd_sum(acc[c][r]);
        }
        if (lane == 0u && r0 + r < m) {
            ulong ob = ulong(r0 + r) * ulong(n) + ulong(col0);
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) dst[ob + c] = sums[c];
            }
        }
    }
}

// Runs four 8x8 FP32 MMA steps across 32 inputs.
static inline void bm_mma64_step(
    threadgroup const float xs[8][36],
    threadgroup const float ws[64][36],
    uint sg,
    thread simdgroup_float8x8 &acc0,
    thread simdgroup_float8x8 &acc1) {
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_float8x8 ta, tb0, tb1;
        simdgroup_load(ta, &xs[0][kk], 36u);
        simdgroup_load(tb0, &ws[sg * 16u][kk], 36u, ulong2(0, 0), true);
        simdgroup_load(tb1, &ws[sg * 16u + 8u][kk], 36u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, ta, tb0, acc0);
        simdgroup_multiply_accumulate(acc1, ta, tb1, acc1);
    }
}

// Scatters two 8x8 MMA accumulators to global output.
template <uint MT>
static inline void bm_mma64_store(
    simdgroup_float8x8 acc0,
    simdgroup_float8x8 acc1,
    threadgroup float ws[64][36],
    device float *out,
    uint col0_tg,
    uint sg,
    uint lane,
    uint n,
    uint split_id) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc0, &ws[sg * 16u][0], 36u);
    simdgroup_store(acc1, &ws[sg * 16u + 8u][0], 36u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint c_lane = lane & 7u;
    uint r_base = lane >> 3u;
    device float *dst = out + ulong(split_id) * ulong(MT) * ulong(n);
    for (uint t = 0u; t < 2u; t++) {
        uint c_out = col0_tg + sg * 16u + t * 8u + c_lane;
        uint wr = sg * 16u + t * 8u;
        if (c_out < n) {
            if (r_base < MT) dst[ulong(r_base) * ulong(n) + ulong(c_out)] = ws[wr + r_base][c_lane];
            if (r_base + 4u < MT) dst[ulong(r_base + 4u) * ulong(n) + ulong(c_out)] = ws[wr + r_base + 4u][c_lane];
        }
    }
}

// FP32 64-column MMA decode for 5..=8 rows.
template <uint KIND, uint MT>
static inline void bm_mma64_body(
    device const float *x,
    device const uchar *w,
    device float *out,
    uint n,
    uint k,
    uint ks,
    uint2 tg,
    uint tid,
    threadgroup float xs[8][36],
    threadgroup float ws[64][36]) {
    constexpr uint BB = bm_block_bytes<KIND>();
    uint col0_tg = tg.x * 64u;
    if (col0_tg >= n) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint wc = tid >> 1u;
    uint hblk = tid & 1u;
    uint xr = tid >> 4u;
    uint xc = (tid & 15u) << 1u;
    uint nblk = k >> 5u;
    uint chunk = (nblk + ks - 1u) / ks;
    uint b0 = tg.y * chunk;
    uint b1 = min(nblk, b0 + chunk);
    ulong row_bytes = ulong(nblk) * ulong(BB);
    uint wcol = col0_tg + wc;
    bool w_ok = (wcol < n);
    device const uchar *wp = w + ulong(w_ok ? wcol : (n - 1u)) * row_bytes;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = b0; blk < b1; blk++) {
        if (blk > b0) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = blk << 5u;
        float2 xv = (xr < MT)
            ? *(device const float2 *)(x + ulong(xr) * ulong(k) + ulong(k_base + xc))
            : float2(0.0f);
        *(threadgroup float2 *)(&xs[xr][xc]) = xv;

        if (w_ok) {
            device const uchar *b = wp + ulong(blk) * ulong(BB);
            if constexpr (KIND == BM_Q4_0) {
                float sc = float(*(device const half *)b);
                ushort2 r0 = *(device const packed_ushort2 *)(b + 2u + hblk * 8u);
                ushort2 r1 = *(device const packed_ushort2 *)(b + 6u + hblk * 8u);
                half4 la, lb, ha, hb;
                bm_q4_unpack8(r0, r1, la, lb, ha, hb);
                uint lo_off = hblk * 8u;
                uint hi_off = 16u + hblk * 8u;
                *(threadgroup float4 *)(&ws[wc][lo_off]) = float4(la) * sc;
                *(threadgroup float4 *)(&ws[wc][lo_off + 4u]) = float4(lb) * sc;
                *(threadgroup float4 *)(&ws[wc][hi_off]) = float4(ha) * sc;
                *(threadgroup float4 *)(&ws[wc][hi_off + 4u]) = float4(hb) * sc;
            } else if constexpr (KIND == BM_INT4_G32) {
                float sc;
                float4 f0, f1, f2, f3;
                bm_int4_half(b, 2u + hblk * 8u, sc, f0, f1, f2, f3);
                uint off = hblk * 16u;
                *(threadgroup float4 *)(&ws[wc][off]) = f0 * sc;
                *(threadgroup float4 *)(&ws[wc][off + 4u]) = f1 * sc;
                *(threadgroup float4 *)(&ws[wc][off + 8u]) = f2 * sc;
                *(threadgroup float4 *)(&ws[wc][off + 12u]) = f3 * sc;
            } else {
                float sc0, sc1;
                half4 wa0, wb0, wa1, wb1;
                uint sub0 = hblk * 2u;
                bm_decode8<KIND>(b, sub0, nullptr, sc0, wa0, wb0);
                bm_decode8<KIND>(b, sub0 + 1u, nullptr, sc1, wa1, wb1);
                uint off = hblk * 16u;
                *(threadgroup float4 *)(&ws[wc][off]) = float4(wa0) * sc0;
                *(threadgroup float4 *)(&ws[wc][off + 4u]) = float4(wb0) * sc0;
                *(threadgroup float4 *)(&ws[wc][off + 8u]) = float4(wa1) * sc1;
                *(threadgroup float4 *)(&ws[wc][off + 12u]) = float4(wb1) * sc1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bm_mma64_step(xs, ws, sg, acc0, acc1);
    }

    bm_mma64_store<MT>(acc0, acc1, ws, out, col0_tg, sg, lane, n, tg.y);
}

// Coalesced 32-lane decode for 128-element fp8 blocks.
template <uint MT>
static inline void bm_g128_dec_body(
    device const float *x,
    device const uchar *w,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint2 tg,
    uint tid,
    threadgroup half lut[256]) {
    bm_e4m3_lut(lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = (tg.x * 4u + sg) * 4u;
    uint r0 = tg.y * MT;
    if (col0 >= n || r0 >= m) return;

    uint nblk = k >> 7u;
    ulong row_bytes = ulong(nblk) * 132ul;
    uint xlane = lane << 2u;
    device const uchar *wp[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; c++) {
        wp[c] = w + ulong(min(col0 + c, n - 1u)) * row_bytes;
    }
    device const float *xp[MT];
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        xp[r] = x + ulong(min(r0 + r, m - 1u)) * ulong(k) + ulong(xlane);
    }
    float acc[4][MT];
    #pragma unroll
    for (uint c = 0u; c < 4u; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) acc[c][r] = 0.0f;
    }

    for (uint blk = 0u; blk < nblk; blk++) {
        ulong boff = ulong(blk) * 132ul;
        ulong xoff = ulong(blk) << 7u;
        float4 xf[MT];
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            xf[r] = *(device const float4 *)(xp[r] + xoff);
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {
            device const uchar *bp = wp[c] + boff;
            float sc = *(device const float *)bp;
            uchar4 q = *(device const uchar4 *)(bp + 4u + xlane);
            float4 wf = float4(lut[q.x], lut[q.y], lut[q.z], lut[q.w]);
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                acc[c][r] = fma(sc, dot(xf[r], wf), acc[c][r]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {
            float sum = simd_sum(acc[c][r]);
            if (lane == 0u && r0 + r < m && col0 + c < n) {
                out[ulong(r0 + r) * ulong(n) + ulong(col0 + c)] = sum;
            }
        }
    }
}

// FP32 64-column MMA decode for fp8_g128 rows.
template <uint MT>
static inline void bm_g128_mma64_body(
    device const float *x,
    device const uchar *w,
    device float *out,
    uint n,
    uint k,
    uint ks,
    uint2 tg,
    uint tid,
    threadgroup half lut[256],
    threadgroup float xs[8][36],
    threadgroup float ws[64][36]) {
    uint col0_tg = tg.x * 64u;
    if (col0_tg >= n) return;

    bm_e4m3_lut(lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint grp = tid >> 3u;
    uint gl = tid & 7u;
    uint xr = tid >> 4u;
    uint xc = (tid & 15u) << 1u;
    uint nblk = k >> 7u;
    uint chunk = (nblk + ks - 1u) / ks;
    uint b0 = tg.y * chunk;
    uint b1 = min(nblk, b0 + chunk);
    ulong row_bytes = ulong(nblk) * 132ul;

    device const uchar *wp[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        uint wcol = min(col0_tg + grp * 4u + j, n - 1u);
        wp[j] = w + ulong(wcol) * row_bytes;
    }

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = b0; blk < b1; blk++) {
        ulong boff = ulong(blk) * 132ul;
        float sc[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            sc[j] = *(device const float *)(wp[j] + boff);
        }
        #pragma unroll
        for (uint sub = 0u; sub < 4u; sub++) {
            if (blk > b0 || sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k_base = (blk << 7u) + (sub << 5u);
            float2 xv = (xr < MT)
                ? *(device const float2 *)(x + ulong(xr) * ulong(k) + ulong(k_base + xc))
                : float2(0.0f);
            *(threadgroup float2 *)(&xs[xr][xc]) = xv;

            uint sub_off = 4u + (sub << 5u) + (gl << 2u);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uchar4 qc = *(device const uchar4 *)(wp[j] + boff + sub_off);
                float4 wf = float4(lut[qc.x], lut[qc.y], lut[qc.z], lut[qc.w]) * sc[j];
                *(threadgroup float4 *)(&ws[grp * 4u + j][gl << 2u]) = wf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bm_mma64_step(xs, ws, sg, acc0, acc1);
        }
    }

    bm_mma64_store<MT>(acc0, acc1, ws, out, col0_tg, sg, lane, n, tg.y);
}

// Sums `splits` partial `[m, n]` slices into `out[m, n]`.
kernel void bm_reduce(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    constant uint &splits [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint idx = (tg_x * BM_THREADS + tid) * 4u;
    if (idx + 3u < total) {
        float4 sum = float4(*(device const packed_float4 *)(partials + idx));
        for (uint s = 1u; s < splits; s++) {
            sum += float4(*(device const packed_float4 *)(partials + ulong(s) * ulong(total) + ulong(idx)));
        }
        *(device packed_float4 *)(out + idx) = packed_float4(sum);
    } else {
        for (uint j = 0u; j < 4u && idx + j < total; j++) {
            float sum = partials[idx + j];
            for (uint s = 1u; s < splits; s++) {
                sum += partials[ulong(s) * ulong(total) + ulong(idx + j)];
            }
            out[idx + j] = sum;
        }
    }
}

#define BM_ARGS_BASE \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device float *out [[buffer(2)]], constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]]
#define BM_GRID uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define BM_ARGS BM_ARGS_BASE, BM_GRID
#define BM_ARGS_SK BM_ARGS_BASE, constant uint &ks [[buffer(6)]], BM_GRID

#define BM_DEF(NAME, KIND, MT, NC) \
kernel void NAME(BM_ARGS) { bm_dec_body<KIND, MT, NC, false>(x, w, out, m, n, k, 1u, tg, tid, nullptr); }
#define BM_DEF_MX(NAME, KIND, MT, NC) \
kernel void NAME(BM_ARGS) { threadgroup half lut[256]; bm_dec_body<KIND, MT, NC, false>(x, w, out, m, n, k, 1u, tg, tid, lut); }
#define BM_DEF_MX_SK(NAME, KIND, MT) \
kernel void NAME(BM_ARGS_SK) { threadgroup half lut[256]; bm_dec_body<KIND, MT, 4u, true>(x, w, out, m, n, k, ks, tg, tid, lut); }
#define BM_DEF_MMA(NAME, KIND, MT) \
kernel void NAME(BM_ARGS_SK) { \
    (void)m; threadgroup float xs[8][36], ws[64][36]; \
    bm_mma64_body<KIND, MT>(x, w, out, n, k, ks, tg, tid, xs, ws); \
}

#define BM_FORM(PRE, KIND, NC1, LO, HI) \
    LO(PRE##_m1, KIND, 1u, NC1) LO(PRE##_m2, KIND, 2u, 4u) \
    LO(PRE##_m3, KIND, 3u, 4u)  LO(PRE##_m4, KIND, 4u, 4u) \
    HI(PRE##_m5, KIND, 5u)      HI(PRE##_m6, KIND, 6u) \
    HI(PRE##_m7, KIND, 7u)      HI(PRE##_m8, KIND, 8u)

BM_FORM(bm_mxfp8, BM_MXFP8, 4u, BM_DEF_MX, BM_DEF_MX_SK)
BM_DEF_MX_SK(bm_mxfp8_m1_sk, BM_MXFP8, 1u) BM_DEF_MX_SK(bm_mxfp8_m2_sk, BM_MXFP8, 2u)
BM_DEF_MX_SK(bm_mxfp8_m3_sk, BM_MXFP8, 3u) BM_DEF_MX_SK(bm_mxfp8_m4_sk, BM_MXFP8, 4u)
BM_FORM(bm_q8_0, BM_Q8_0, 4u, BM_DEF, BM_DEF_MMA)
BM_DEF(bm_int4_g32_m1_c2, BM_INT4_G32, 1u, 2u)
BM_FORM(bm_int4_g32, BM_INT4_G32, 8u, BM_DEF, BM_DEF_MMA)
BM_DEF(bm_q4_0_m1_c2, BM_Q4_0, 1u, 2u)
BM_FORM(bm_q4_0, BM_Q4_0, 8u, BM_DEF, BM_DEF_MMA)
BM_FORM(bm_rocmfp4, BM_ROCMFP4, 4u, BM_DEF, BM_DEF_MMA)
BM_FORM(bm_rocmfp4_fast, BM_ROCMFP4_FAST, 4u, BM_DEF, BM_DEF_MMA)
BM_FORM(bm_rocmfp2, BM_ROCMFP2, 4u, BM_DEF, BM_DEF_MMA)

#define BM_DEF_G128(NAME, MT) \
kernel void NAME(BM_ARGS) { threadgroup half lut[256]; bm_g128_dec_body<MT>(x, w, out, m, n, k, tg, tid, lut); }
#define BM_DEF_G128_MMA(NAME, MT) \
kernel void NAME(BM_ARGS_SK) { \
    (void)m; threadgroup half lut[256]; threadgroup float xs[8][36], ws[64][36]; \
    bm_g128_mma64_body<MT>(x, w, out, n, k, ks, tg, tid, lut, xs, ws); \
}

BM_DEF_G128(bm_fp8_g128_m1, 1u) BM_DEF_G128(bm_fp8_g128_m2, 2u)
BM_DEF_G128(bm_fp8_g128_m3, 3u) BM_DEF_G128(bm_fp8_g128_m4, 4u)
BM_DEF_G128_MMA(bm_fp8_g128_m5, 5u) BM_DEF_G128_MMA(bm_fp8_g128_m6, 6u)
BM_DEF_G128_MMA(bm_fp8_g128_m7, 7u) BM_DEF_G128_MMA(bm_fp8_g128_m8, 8u)
