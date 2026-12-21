// Trellis form dispatch and scalar element decoding.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_ELEM_H
#define TESSERA_TRELLIS_ELEM_H

// Width and book selection for CUDA trellis MMA.

#if defined(TESSERA_CUDA)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define TESSERA_TRELLIS_NATIVE_MX8 1
#else
#define TESSERA_TRELLIS_NATIVE_MX8 0
#endif
namespace tessera::trellis {
template <template <u32, u32> class Run, u32 BOOK, bool PAIRS = false, class... A>
static __device__ void by_width(u32 k2, A&&... a) {
    if constexpr (PAIRS) {
        if constexpr (BOOK == BOOK_MUL1_F16) {
            if constexpr (runtime_words >= 3072u) {
                if (k2 == 12u) { Run<12u, BOOK>::run(static_cast<A&&>(a)...); return; }
            }
            if constexpr (runtime_words >= 2560u) {
                if (k2 == 10u) { Run<10u, BOOK>::run(static_cast<A&&>(a)...); return; }
            }
        } else {
            if (k2 == 3u) { Run<3u, BOOK>::run(static_cast<A&&>(a)...); return; }
            if (k2 == 5u) { Run<5u, BOOK>::run(static_cast<A&&>(a)...); return; }
            if constexpr (BOOK == BOOK_PMUL1X_F16 && runtime_words >= 2304u) {
                if (k2 == 9u) { Run<9u, BOOK>::run(static_cast<A&&>(a)...); return; }
            }
        }
    }
    if (k2 == 4u) Run<4u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 6u) Run<6u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 8u) Run<8u, BOOK>::run(static_cast<A&&>(a)...);
    else __trap();
}

template <template <u32, u32> class Run, bool PAIRS = false, bool SCALAR = true, class... A>
static __device__ void by_book(u32 k2, u32 book, A&&... a) {
    if (book == BOOK_PMCGX) { by_width<Run, BOOK_PMCGX, PAIRS>(k2, static_cast<A&&>(a)...); return; }
    if (book == BOOK_PMUL1X) { by_width<Run, BOOK_PMUL1X, PAIRS>(k2, static_cast<A&&>(a)...); return; }
    if constexpr (PAIRS) {
        if (book == BOOK_PMUL1X_F16) { by_width<Run, BOOK_PMUL1X_F16, true>(k2, static_cast<A&&>(a)...); return; }
        if (book == BOOK_MUL1_F16) { by_width<Run, BOOK_MUL1_F16, true>(k2, static_cast<A&&>(a)...); return; }
    }
    if constexpr (SCALAR) {
        if (book == BOOK_MCG) { by_width<Run, BOOK_MCG>(k2, static_cast<A&&>(a)...); return; }
        if (book == BOOK_MUL1) { by_width<Run, BOOK_MUL1>(k2, static_cast<A&&>(a)...); return; }
    }
    __trap();
}
}  // namespace tessera::trellis
#endif

namespace tessera {
namespace trellis {

// Portable scalar decode of element `(row, col)` in matrix `m`.
TESSERA_FN float scalar_elem(const u8* base, u32 in_dim, u32 out_dim, u32 k, u32 book, u64 m,
                             u32 row, u32 col) {
    bool input_side = (*reinterpret_cast<const u32*>(base + 8u) & SIDE_MASK) == INPUT_SIDE;
    u32 ti = row >> 4u, to = col >> 4u;
    u64 local = input_side
                    ? u64(ti >> 3u) * (out_dim >> 1u) + u64(to >> 3u) * 64u + (ti & 7u) * 8u +
                          (to & 7u)
                    : u64(to >> 3u) * (in_dim >> 1u) + u64(ti) * 8u + (to & 7u);
    u64 first = m * (u64(in_dim >> 4u) * (out_dim >> 4u));
    const u32* words = reinterpret_cast<const u32*>(base + HEAD + (first + local) * (32u * k));
    u32 r = row & 15u, c = col & 15u;
    u32 j = 8u * (4u * (c & 7u) + ((r & 7u) >> 1u)) + 4u * (c >= 8u) + 2u * (r >= 8u) + (r & 1u);
    u32 ring = 256u * k, wcount = 8u * k;
    bool pair_book = e4m3_pair(book) || book == BOOK_PMUL1X_F16;
    u32 start = pair_book ? (2u * k * ((j >> 1u) + 1u) + ring - 20u) % ring
                          : (k * (j + 1u) + ring - 16u) % ring;
    u32 q = start >> 5u, sh = start & 31u;
    u32 w0 = words[q], w1 = words[(q + 1u) % wcount];
    u32 win = sh == 0u ? w0 : (w0 << sh) | (w1 >> (32u - sh));
    if (book == BOOK_PMUL1X_F16 || book == BOOK_PMUL1X) {
        u32 st = win >> 12u;
        u32 x1 = st * PMUL1X_1, x2 = st * PMUL1X_2;
        u32 s = (j & 1u) ? (((x1 >> 16u) & 255u) + (x1 >> 24u) + (x2 & 255u) + ((x2 >> 8u) & 255u))
                         : ((x1 & 255u) + ((x1 >> 8u) & 255u) + ((x2 >> 16u) & 255u) + (x2 >> 24u));
        if (book == BOOK_PMUL1X) return narrow_f32(float(1024u + s) * MUL1_SCALE + MUL1_OFFSET);
        return float(int(s) - 510) * MUL1_SCALE;
    }
    if (book == BOOK_PMCGX) {
        u32 st = win >> 12u;
        u32 x = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        u32 y = ((st * PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        float raw = (j & 1u) ? (half_to_f32(x >> 16u) + half_to_f32(y & 0xFFFFu))
                             : (half_to_f32(x & 0xFFFFu) + half_to_f32(y >> 16u));
        return narrow_f32(raw);
    }
    u32 st = win >> 16u;
    if (book == BOOK_MUL1 || book == BOOK_MUL1_F16) {
        u32 z = st * MUL1;
        u32 sum = (z & 255u) + ((z >> 8u) & 255u) + ((z >> 16u) & 255u) + (z >> 24u);
        if (book == BOOK_MUL1_F16) return float(int(sum) - 510) * MUL1_SCALE;
        return narrow_f32(float(1024u + sum) * MUL1_SCALE + MUL1_OFFSET);
    }
    u32 x = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return narrow_f32(half_to_f32(x & 0xFFFFu) + half_to_f32(x >> 16u));
}

#if TESSERA_TRELLIS_NATIVE_MX8
constexpr u32 MX8_TILE = 272u;

TESSERA_FN u32 h2_e4m3x2(u32 h2) {
    u32 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r)
        : "r"(h2));
    return r;
}

// Packs two f16x2 pairs into four e4m3 bytes.
TESSERA_FN u32 h2x2_e4m3x4(u32 h0, u32 h1) {
    u32 r;
    asm("{.reg .b16 q0, q1; cvt.rn.satfinite.e4m3x2.f16x2 q0, %1; "
        "cvt.rn.satfinite.e4m3x2.f16x2 q1, %2; mov.b32 %0, {q0, q1};}"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
}

// Half-scaled mul1-f16 pair in [-255, +255] for SA=128.
TESSERA_FN u32 decode_mul1_f16_half(u32 a, u32 b) {
    u32 sx, sy;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sx) : "r"(a * MUL1), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sy) : "r"(b * MUL1), "r"(0x01010101u), "r"(0x6400u));
    return fma_f16x2(prmt(sx, sy, 0x5410u), 0x38003800u, 0xE1FEE1FEu);
}

template <u32 BOOK>
TESSERA_FN u32 decode_pair_e4m3_h2(u32 a, u32 b) {
    if constexpr (BOOK == BOOK_MUL1_F16) return decode_mul1_f16_half(a, b);
    return decode_pair_f16x2<BOOK>(a, b);
}

template <u32 BOOK>
TESSERA_FN u32 decode_pair_e4m3(u32 a, u32 b) {
    return h2_e4m3x2(decode_pair_e4m3_h2<BOOK>(a, b));
}

template <u32 K, u32 S>
TESSERA_FN u32 wide_st_e4m3(u32 hi, u32 lo) {
    if constexpr (K * S <= 32u) return word_at<16u>(hi, lo, K * S);
    else return (lo >> (48u - K * S)) & 0xFFFFu;
}

template <u32 K, u32 BOOK, u32 BASE>
TESSERA_FN u32 decode_wide_quad_e4m3(u32 hi, u32 lo) {
    return h2x2_e4m3x4(
        decode_pair_e4m3_h2<BOOK>(wide_st_e4m3<K, BASE>(hi, lo), wide_st_e4m3<K, BASE + 1u>(hi, lo)),
        decode_pair_e4m3_h2<BOOK>(wide_st_e4m3<K, BASE + 2u>(hi, lo), wide_st_e4m3<K, BASE + 3u>(hi, lo)));
}

template <u32 K, u32 BOOK>
TESSERA_FN void decode_wide_e4m3(const u32* tw, const word_map& wm, u32& r_lo, u32& r_hi) {
    constexpr u32 TW = 8u * K;
    u32 a = tw[wm.i0], b = tw[wm.i1], c = tw[(wm.i1 + 1u == TW) ? 0u : (wm.i1 + 1u)];
    u32 hi = shf_l(b, a, wm.sh), lo = shf_l(c, b, wm.sh);
    r_lo = decode_wide_quad_e4m3<K, BOOK, 0u>(hi, lo);
    r_hi = decode_wide_quad_e4m3<K, BOOK, 4u>(hi, lo);
}

template <u32 BOOK>
TESSERA_FN u32 decode_state_e4m3_h2(u32 w) {
    if constexpr (BOOK == BOOK_PMUL1X_F16) {
        return fma_f16x2(pmul1x_sums(w), 0x38003800u, 0xE1FEE1FEu);
    }
    return decode_state_f16x2<BOOK>(w);
}

template <u32 BOOK>
TESSERA_FN u32 decode_state_e4m3(u32 w) {
    return h2_e4m3x2(decode_state_e4m3_h2<BOOK>(w));
}

template <u32 K, u32 BOOK>
TESSERA_FN void decode_word_e4m3(u32 raw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, wm.i0);
    u32 b = (K == 4u) ? raw : __shfl_sync(0xFFFFFFFFu, raw, wm.i1);
    u32 s0 = (K == 4u) ? 20u : wm.sh;
    if constexpr (e4m3_pair(BOOK) || BOOK == BOOK_PMUL1X_F16) {
        u32 sp = s0 - (4u - K), hi = shf_l(b, a, sp), lo = b << sp;
        r_lo = h2x2_e4m3x4(decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 0u)),
                           decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 2u * K)));
        r_hi = h2x2_e4m3x4(decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 4u * K)),
                           decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 6u * K)));
    } else {
        u32 hi = shf_l(b, a, s0), lo = b << s0, st[8];
#pragma unroll
        for (u32 s = 0u; s < 8u; s++) st[s] = word_at<16u>(hi, lo, K * s);
        r_lo = h2x2_e4m3x4(decode_pair_e4m3_h2<BOOK>(st[0], st[1]),
                           decode_pair_e4m3_h2<BOOK>(st[2], st[3]));
        r_hi = h2x2_e4m3x4(decode_pair_e4m3_h2<BOOK>(st[4], st[5]),
                           decode_pair_e4m3_h2<BOOK>(st[6], st[7]));
    }
}

// Quantizes one 128-vector into permuted-K MXFP8 B-fragments.
TESSERA_FN void store_bfrag_mx8(u32* tile, u32 row, u32 lane, const float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), inv;
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    u32 sb = mx_scale(amax, inv), ks32 = lane >> 3u, sub = lane & 7u;
    u16 q0 = f2_e4m3x2(v[0] * inv, v[1] * inv), q1 = f2_e4m3x2(v[2] * inv, v[3] * inv);
    u32 reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u16* p = reinterpret_cast<u16*>(tile + ((ks32 * 32u + row * 4u + t0) * 2u + reg));
    p[hi_half] = q0; p[4u + hi_half] = q1;
    if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = u8(sb);
}

// MXFP4 UE8M0 scale for max magnitude 6.0.
TESSERA_FN u32 mx4_scale(float amax, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(amax, 0.16666667f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (amax == 0.0f) e = 0;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    inv = __uint_as_float(u32(127 - e) << 23u);
    return u32(e + 127);
}

// Converts two floats to packed E2M1 nibbles.
TESSERA_FN u8 f2_e2m1x2(float a, float b) {
    u32 r;
    asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b32 %0, {q, q, q, q};}"
        : "=r"(r) : "f"(a), "f"(b));
    return u8(r & 0xFFu);
}

// Quantizes one 128-vector into permuted-K MXFP4 B-fragments.
TESSERA_FN void store_bfrag_mx4(u32* tile, u32 row, u32 lane, const float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), inv;
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    u32 sb = mx4_scale(amax, inv), ks32 = lane >> 3u, sub = lane & 7u;
    u8 q0 = f2_e2m1x2(v[0] * inv, v[1] * inv), q1 = f2_e2m1x2(v[2] * inv, v[3] * inv);
    u32 p_idx = ks32 >> 1u, k_reg = ks32 & 1u, reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u8* bp = reinterpret_cast<u8*>(tile + ((p_idx * 32u + row * 4u + t0) * 2u + k_reg));
    bp[reg * 2u + hi_half] = q0;
    bp[8u + reg * 2u + hi_half] = q1;
    if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = u8(sb);
}

// Converts two floats to packed signed INT8 bytes.
TESSERA_FN u16 f2_s8x2(float a, float b) {
    int ia = min(max(__float2int_rn(a), -127), 127), ib = min(max(__float2int_rn(b), -127), 127);
    return u16(u8(ia)) | (u16(u8(ib)) << 8u);
}

// Quantizes one 128-vector into permuted-K INT8 B-fragments.
TESSERA_FN void store_bfrag_s8(u32* tile, u32 row, u32 lane, const float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    float sc = amax * (1.0f / 127.0f), inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    u16 q0 = f2_s8x2(v[0] * inv, v[1] * inv), q1 = f2_s8x2(v[2] * inv, v[3] * inv);
    u32 reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u16* p = reinterpret_cast<u16*>(tile + ((ks32 * 32u + row * 4u + t0) * 2u + reg));
    p[hi_half] = q0; p[4u + hi_half] = q1;
    if (sub == 0u) reinterpret_cast<u16*>(tile + 256u)[ks32 * 8u + row] = f32_to_bf16(sc);
}

// Blackwell m16n8k64 MXFP4 MMA with 2X scale selectors.
TESSERA_FN void mma_mxf4_k64_bt(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid, u16 tid) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bid), "h"(tid));
}

// Signed INT8 m16n8k32 tensor core MMA.
TESSERA_FN void mma_s8_k32(int d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Blackwell m16n8k32 MXFP8 MMA with scale byte/lane selectors.
#define TESSERA_MMA_MX8_BT(AT)                                                                      \
    const u16 z = 0u;                                                                               \
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32." AT        \
        ".e4m3.f32.ue8m0 "                                                                          \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};" \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])                                            \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),                         \
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bid), "h"(tid))

TESSERA_FN void mma_mx8_bt(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid, u16 tid) {
    TESSERA_MMA_MX8_BT("e4m3");
}

// Blackwell m16n8k32 E2M1xE4M3 MMA with scale byte/lane selectors.
TESSERA_FN void mma_mx8_e2m1_bt(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid, u16 tid) {
    TESSERA_MMA_MX8_BT("e2m1");
}
#undef TESSERA_MMA_MX8_BT

// Preloads and transposes 4-K-slice scale words across quad lanes.
template <u32 NT, bool PARTIAL = false>
TESSERA_FN void load_sb4_mx8(const u32* btab, u32 lane, u32 sb4[(NT + 3u) >> 2u], u32 active_ti = NT) {
    u32 g = lane >> 2u, t = lane & 3u, g_lo = g & 3u, g_hi = g >> 2u;
    u32 base = lane & 19u, sel = 0x0040u + g_lo * 0x0011u, woff = (g_lo << 1u) + g_hi;
#pragma unroll
    for (u32 q = 0u; q < ((NT + 3u) >> 2u); q++) {
        u32 ti = (q << 2u) + t;
        u32 w = (ti < NT && (!PARTIAL || ti < active_ti)) ? (btab + ti * MX8_TILE + 256u)[woff] : 0u;
        u32 w0 = __shfl_sync(0xFFFFFFFFu, w, base), w1 = __shfl_sync(0xFFFFFFFFu, w, base | 4u);
        u32 w2 = __shfl_sync(0xFFFFFFFFu, w, base | 8u), w3 = __shfl_sync(0xFFFFFFFFu, w, base | 12u);
        sb4[q] = prmt(prmt(w0, w1, sel), prmt(w2, w3, sel), 0x5410u);
    }
}

// Decodes a half-bit pair-codebook tile into two E4M3x4 registers.
template <u32 K2, u32 BOOK>
TESSERA_FN void decode_word_k2_e4m3(u32 raw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, wm.i0);
    u32 b = __shfl_sync(0xFFFFFFFFu, raw, wm.i1);
    u32 hi = shf_l(b, a, wm.sh), lo = b << wm.sh;
    r_lo = h2x2_e4m3x4(decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 0u)),
                       decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, K2)));
    r_hi = h2x2_e4m3x4(decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 2u * K2)),
                       decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, 3u * K2)));
}

template <u32 K2, u32 BOOK, u32 BASE>
TESSERA_FN u32 decode_wide_k2_quad_e4m3(u32 hi, u32 lo) {
    return h2x2_e4m3x4(decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, BASE * K2)),
                       decode_state_e4m3_h2<BOOK>(word_at<12u>(hi, lo, (BASE + 1u) * K2)));
}

template <u32 K2, u32 BOOK>
TESSERA_FN void decode_wide_k2_e4m3(const u32* tw, const word_map& wm, u32& r_lo, u32& r_hi) {
    constexpr u32 TW = 4u * K2;
    u32 a = tw[wm.i0], b = tw[wm.i1];
    u32 hi = shf_l(b, a, wm.sh);
    if constexpr (K2 <= 12u) {
        r_lo = decode_wide_k2_quad_e4m3<K2, BOOK, 0u>(hi, 0u);
    }
    u32 c = tw[(wm.i1 + 1u == TW) ? 0u : (wm.i1 + 1u)];
    u32 lo = shf_l(c, b, wm.sh);
    if constexpr (K2 > 12u) {
        r_lo = decode_wide_k2_quad_e4m3<K2, BOOK, 0u>(hi, lo);
    }
    r_hi = decode_wide_k2_quad_e4m3<K2, BOOK, 2u>(hi, lo);
}

// Decodes one staged 64-tile block with Blackwell m16n8k32 MXFP8 MMA.
template <u32 K, u32 BOOK, u32 NT, bool PARTIAL = false, bool HALF_K = false, bool PIPE_W = false>
TESSERA_FN void blk_mma_mx8(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                            const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    constexpr u32 TW = HALF_K ? (4u * K) : (8u * K), NQ = (NT + 3u) >> 2u;
    constexpr bool WIDE = TW > 32u;
    constexpr u32 SA = (BOOK == BOOK_PMUL1X_F16 || BOOK == BOOK_MUL1_F16) ? 128u : 127u;
    u32 sb4[NQ];
    load_sb4_mx8<NT, PARTIAL>(btab, lane, sb4, active_ti);
    auto dec_tile = [&](const u32* tw, u32& lo_out, u32& hi_out) {
        if constexpr (HALF_K) decode_wide_k2_e4m3<K, BOOK>(tw, wm, lo_out, hi_out);
        else decode_wide_e4m3<K, BOOK>(tw, wm, lo_out, hi_out);
    };
    if constexpr (WIDE && !PARTIAL && (NT == 8u || NT == 16u)) {
        auto dec_q0 = [&](u32 hi, u32 lo) {
            if constexpr (HALF_K) return decode_wide_k2_quad_e4m3<K, BOOK, 0u>(hi, lo);
            else return decode_wide_quad_e4m3<K, BOOK, 0u>(hi, lo);
        };
        auto dec_q1 = [&](u32 hi, u32 lo) {
            if constexpr (HALF_K) return decode_wide_k2_quad_e4m3<K, BOOK, 2u>(hi, lo);
            else return decode_wide_quad_e4m3<K, BOOK, 4u>(hi, lo);
        };
        u32 fa[4];
        dec_tile(wtiles + j * TW, fa[0], fa[1]);
        dec_tile(wtiles + (8u + j) * TW, fa[2], fa[3]);
        u32 i0 = wm.i0, i1 = wm.i1, i2 = (i1 + 1u == TW) ? 0u : (i1 + 1u), sh = wm.sh;
        constexpr u32 S_MUL = (NT == 16u) ? 2u : 1u;
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            u32 fa_n[4], a0 = 0u, b0 = 0u, c0 = 0u, hi0 = 0u, lo0 = 0u;
            const u32* tw0 = wtiles + (((p + 1u) * 2u) * 8u + j) * TW;
            const u32* tw1 = tw0 + 8u * TW;
            u32 step = 0u;
#pragma unroll
            for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
                for (u32 q = 0u; q < NQ; q++) {
                    u32 ti = (q << 2u) + t_i;
                    const u32* tile = btab + ti * MX8_TILE;
                    uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
                    u32 fb[2] = {b2.x, b2.y};
                    mma_mx8_bt(acc[ti], fa, fb, SA, sb4[q], u16(p), u16(t_i));
                    if (p < 3u) {
                        if (step == 0u) {
                            a0 = tw0[i0]; b0 = tw0[i1];
                            if constexpr (!HALF_K) c0 = tw0[i2];
                        }
                        if (step == 1u * S_MUL) {
                            hi0 = shf_l(b0, a0, sh);
                            lo0 = shf_l(HALF_K ? tw0[i2] : c0, b0, sh);
                        }
                        if (step == 2u * S_MUL) fa_n[0] = dec_q0(hi0, lo0);
                        if (step == 3u * S_MUL) {
                            fa_n[1] = dec_q1(hi0, lo0);
                            a0 = tw1[i0]; b0 = tw1[i1];
                            if constexpr (!HALF_K) c0 = tw1[i2];
                        }
                        if (step == 4u * S_MUL) {
                            hi0 = shf_l(b0, a0, sh);
                            lo0 = shf_l(HALF_K ? tw1[i2] : c0, b0, sh);
                        }
                        if (step == 5u * S_MUL) fa_n[2] = dec_q0(hi0, lo0);
                        if (step == 6u * S_MUL) fa_n[3] = dec_q1(hi0, lo0);
                    }
                    step++;
                }
            }
            if (p < 3u) { fa[0] = fa_n[0]; fa[1] = fa_n[1]; fa[2] = fa_n[2]; fa[3] = fa_n[3]; }
        }
        return;
    }
    constexpr bool DO_PIPE = PIPE_W && !WIDE;
    bool ok_k = (!HALF_K && K == 4u) || lane < TW;
    u32 raw0 = 0u, raw1 = 0u;
    if constexpr (DO_PIPE) {
        if (ok_k) {
            raw0 = wtiles[j * TW + lane];
            raw1 = wtiles[(8u + j) * TW + lane];
        }
    }
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 u0 = p << 1u, u1 = u0 + 1u, fa[4];
        if constexpr (WIDE) {
            dec_tile(wtiles + (u0 * 8u + j) * TW, fa[0], fa[1]);
            dec_tile(wtiles + (u1 * 8u + j) * TW, fa[2], fa[3]);
        } else {
            if constexpr (!DO_PIPE) {
                raw0 = ok_k ? wtiles[(u0 * 8u + j) * TW + lane] : 0u;
                raw1 = ok_k ? wtiles[(u1 * 8u + j) * TW + lane] : 0u;
            }
            if constexpr (HALF_K) {
                decode_word_k2_e4m3<K, BOOK>(raw0, wm, fa[0], fa[1]);
                decode_word_k2_e4m3<K, BOOK>(raw1, wm, fa[2], fa[3]);
            } else {
                decode_word_e4m3<K, BOOK>(raw0, wm, fa[0], fa[1]);
                decode_word_e4m3<K, BOOK>(raw1, wm, fa[2], fa[3]);
            }
            if constexpr (DO_PIPE) {
                if (p < 3u && ok_k) {
                    u32 nu0 = (p + 1u) << 1u;
                    raw0 = wtiles[(nu0 * 8u + j) * TW + lane];
                    raw1 = wtiles[((nu0 + 1u) * 8u + j) * TW + lane];
                }
            }
        }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT || (PARTIAL && ti >= active_ti)) continue;
                const u32* tile = btab + ti * MX8_TILE;
                uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mx8_bt(acc[ti], fa, fb, SA, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

// Decodes one half-bit 64-tile block with MXFP8 MMA.
template <u32 K2, u32 BOOK, u32 NT, bool PARTIAL = false, bool PIPE_W = false>
TESSERA_FN void blk_mma_mx8_k2(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                               const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    blk_mma_mx8<K2, BOOK, NT, PARTIAL, true, PIPE_W>(wtiles, btab, j, lane, wm, acc, active_ti);
}
#endif

#if defined(TESSERA_CUDA)

// Matrix `e` base pointer and half-bit width.
static __device__ __forceinline__ const u8* expert_mat(const u8* w, u32 n, u32 k, u32 bits, u32 e,
                                                       u32& ek) {
    if (bits == 0u) {
        const u8* row = w + MIX_TABLE + u64(e) * MIX_ROW;
        ek = 2u * (*reinterpret_cast<const u32*>(row + 8u));
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = bits;
    if (word(w, 8u) & PAGED) {
        return w + *reinterpret_cast<const u64*>(w + TABLE + u64(e) * 8u);
    }
    return w + HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * bits);
}

// Word map for one codebook and tile format.
template <u32 K2, u32 BOOK, bool MX8 = false>
static __device__ __forceinline__ word_map book_map(u32 lane) {
    if constexpr ((!MX8 || (K2 % 2u) != 0u) && (e4m3_pair(BOOK) || BOOK == BOOK_PMUL1X_F16)) {
        return map_word_pair<K2>(lane);
    } else {
        return map_word<K2 / 2u>(lane);
    }
}

// Applies an integer codebook's scale.
template <u32 BOOK, u32 NT>
static __device__ __forceinline__ void scale_acc(float acc[NT][4]) {
    if constexpr (book_scale<BOOK>() != 1.0f) {
        constexpr float s = book_scale<BOOK>();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            acc[ti][0] *= s; acc[ti][1] *= s; acc[ti][2] *= s; acc[ti][3] *= s;
        }
    }
}

// Loads four BF16 or F32 elements.
static __device__ __forceinline__ void load_e4_as(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else load_e4(reinterpret_cast<const float*>(p) + off, v);
}

// Streaming global store of four words.
static __device__ __forceinline__ void store_cs_v4(uint4* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *dst = v;
#endif
}

// Stores a B fragment, or zeros when invalid.
template <bool MX8>
static __device__ __forceinline__ void store_frag(u32* tile, u32 row, u32 lane, bool valid,
                                                  const float v[4]) {
    if constexpr (MX8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        (void)valid;
        store_bfrag_mx8(tile, row, lane, v);
#else
        static_assert(!MX8, "MXFP8 fragments need sm_120");
#endif
    } else {
        if (valid) store_bfrag(tile, row, lane, v);
        else {
            float z[4] = {};
            store_bfrag(tile, row, lane, z);
        }
    }
}

#endif

#if TESSERA_TRELLIS_NATIVE_MX8

// L2 eviction policy for repeated vs single-tile experts.
TESSERA_FN u64 w_cache_pol(bool keep_l2) {
    u64 pol;
    if (keep_l2) {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    return pol;
}

// Loads one u32 weight with L2 cache hint.
TESSERA_FN u32 ld_w_u32(const u8* p, u64 pol) {
    u32 out;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out)
                 : "l"(p), "l"(pol));
    return out;
}

// Decodes one 16x16 k2 mul1 tile half in registers.
TESSERA_FN void decode_k2_mul1_half(u32 raw, u32 i0, u32 i1, u32 sh, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
    u32 b = __shfl_sync(0xFFFFFFFFu, raw, i1);
    u32 hi = shf_l(b, a, sh);
    u32 s0 = hi >> 16u, t0 = prmt(hi, 0u, 0x4421u);
    hi = shf_l(0u, hi, 2u);
    u32 h01 = decode_pair_f16x2<BOOK_MUL1>(s0, hi >> 16u);
    u32 h45 = decode_pair_f16x2<BOOK_MUL1>(t0, prmt(hi, 0u, 0x4421u));
    hi = shf_l(0u, hi, 2u);
    u32 s1 = hi >> 16u, t1 = prmt(hi, 0u, 0x4421u);
    hi = shf_l(0u, hi, 2u);
    u32 h23 = decode_pair_f16x2<BOOK_MUL1>(s1, hi >> 16u);
    r_lo = h2x2_e4m3x4(h01, h23);
    u32 h67 = decode_pair_f16x2<BOOK_MUL1>(t1, prmt(hi, 0u, 0x4421u));
    r_hi = h2x2_e4m3x4(h45, h67);
}

// Decodes one k2 mul1 block with interleaved prefetch.
template <u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_k2_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                    u32 lane, u32 i0, u32 i1, u32 sh, u32 raw[4], float acc[][4],
                                    u32 active_ti = NT_EFF) {
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u;
    u32 sb4[NQ];
    load_sb4_mx8<NT_EFF, PARTIAL>(btab, lane, sb4, active_ti);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4];
        decode_k2_mul1_half(raw[p], i0, i1, sh, fa[0], fa[1]);
        decode_k2_mul1_half(raw[p], i0 | 16u, i1 | 16u, sh, fa[2], fa[3]);
        if (has_nxt) raw[p] = ld_w_u32(wg_nxt + (p << 10u), pol);
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT_EFF || (PARTIAL && ti >= active_ti)) continue;
                const u32* tile = btab + ti * MX8_TILE;
                uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

// Decodes one 16x16 k3 mul1 tile in registers.
TESSERA_FN void decode_k3_mul1_tile(u32 raw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, wm.i0);
    u32 b = __shfl_sync(0xFFFFFFFFu, raw, wm.i1);
    u32 hi = shf_l(b, a, wm.sh), lo = b << wm.sh, st[8];
#pragma unroll
    for (u32 s = 0u; s < 8u; s++) st[s] = word_at<16u>(hi, lo, 3u * s);
    r_lo = h2x2_e4m3x4(decode_pair_f16x2<BOOK_MUL1>(st[0], st[1]),
                       decode_pair_f16x2<BOOK_MUL1>(st[2], st[3]));
    r_hi = h2x2_e4m3x4(decode_pair_f16x2<BOOK_MUL1>(st[4], st[5]),
                       decode_pair_f16x2<BOOK_MUL1>(st[6], st[7]));
}

// Decodes one k3 or k4 mul1 block with interleaved prefetch.
template <u32 BITS, u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                 u32 lane, const word_map& wm, u32 raw0[4], u32 raw1[4],
                                 float acc[][4], u32 active_ti = NT_EFF) {
    static_assert(BITS == 3u || BITS == 4u, "BITS must be 3 or 4");
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u;
    constexpr u32 STEP = (BITS == 3u) ? 1536u : 2048u;
    constexpr u32 HALF = STEP >> 1u;
    u32 sb4[NQ];
    load_sb4_mx8<NT_EFF, PARTIAL>(btab, lane, sb4, active_ti);
    bool w_ok = (BITS == 4u) || (lane < 24u);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4];
        if constexpr (BITS == 3u) {
            decode_k3_mul1_tile(raw0[p], wm, fa[0], fa[1]);
            decode_k3_mul1_tile(raw1[p], wm, fa[2], fa[3]);
        } else {
            decode_word_e4m3<4u, BOOK_MUL1>(raw0[p], wm, fa[0], fa[1]);
            decode_word_e4m3<4u, BOOK_MUL1>(raw1[p], wm, fa[2], fa[3]);
        }
        if (has_nxt && w_ok) {
            raw0[p] = ld_w_u32(wg_nxt + p * STEP, pol);
            raw1[p] = ld_w_u32(wg_nxt + p * STEP + HALF, pol);
        }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT_EFF || (PARTIAL && ti >= active_ti)) continue;
                const u32* tile = btab + ti * MX8_TILE;
                uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

// Dispatches L2-streamed k3 or k4 mul1 MXFP8 MMA.
template <u32 BITS, u32 NT, bool NT16_SPEC = false>
TESSERA_FN void run_mma_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                 u32 lane, const word_map& wm, u32 active_ti, u32 raw0[4],
                                 u32 raw1[4], float acc[NT][4]) {
    if constexpr (NT == 16u && NT16_SPEC) {
        if (active_ti <= 4u) {
            blk_mma_mul1_mx8<BITS, 4u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        } else if (active_ti <= 8u) {
            blk_mma_mul1_mx8<BITS, 8u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        } else if (active_ti <= 12u) {
            blk_mma_mul1_mx8<BITS, 12u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        } else {
            blk_mma_mul1_mx8<BITS, 16u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
        }
    } else if (active_ti < NT) {
        blk_mma_mul1_mx8<BITS, NT, true>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc,
                                         active_ti);
    } else {
        blk_mma_mul1_mx8<BITS, NT, false>(wg_nxt, has_nxt, pol, btab, lane, wm, raw0, raw1, acc);
    }
}

// Dispatches L2-streamed k3 mul1 MXFP8 MMA.
template <u32 NT, bool NT16_SPEC = false>
TESSERA_FN void run_mma_k3_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                    u32 lane, const word_map& wm, u32 active_ti, u32 raw0[4],
                                    u32 raw1[4], float acc[NT][4]) {
    run_mma_mul1_mx8<3u, NT, NT16_SPEC>(wg_nxt, has_nxt, pol, btab, lane, wm, active_ti, raw0,
                                        raw1, acc);
}

// Dispatches L2-streamed k4 mul1 MXFP8 MMA.
template <u32 NT, bool NT16_SPEC = false>
TESSERA_FN void run_mma_k4_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                    u32 lane, const word_map& wm, u32 active_ti, u32 raw0[4],
                                    u32 raw1[4], float acc[NT][4]) {
    run_mma_mul1_mx8<4u, NT, NT16_SPEC>(wg_nxt, has_nxt, pol, btab, lane, wm, active_ti, raw0,
                                        raw1, acc);
}

// Dispatches L2-streamed k2 mul1 MXFP8 MMA.
template <u32 NT, bool NT16_SPEC = false>
TESSERA_FN void run_mma_k2_mul1_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                    u32 lane, u32 i0, u32 i1, u32 sh, u32 active_ti, u32 raw[4],
                                    float acc[NT][4]) {
    if constexpr (NT == 8u) {
        if (active_ti <= 2u) {
            blk_mma_k2_mul1_mx8<2u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else if (active_ti <= 4u) {
            blk_mma_k2_mul1_mx8<4u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else if (active_ti <= 6u) {
            blk_mma_k2_mul1_mx8<6u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else {
            blk_mma_k2_mul1_mx8<8u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        }
    } else if constexpr (NT == 16u && NT16_SPEC) {
        if (active_ti <= 4u) {
            blk_mma_k2_mul1_mx8<4u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else if (active_ti <= 8u) {
            blk_mma_k2_mul1_mx8<8u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else if (active_ti <= 12u) {
            blk_mma_k2_mul1_mx8<12u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        } else {
            blk_mma_k2_mul1_mx8<16u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        }
    } else if (active_ti < NT) {
        blk_mma_k2_mul1_mx8<NT, true>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc,
                                      active_ti);
    } else {
        blk_mma_k2_mul1_mx8<NT, false>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
    }
}

#if defined(TESSERA_CAP_MATMUL)
// L2-streamed K-loop for k2 mul1 MXFP8.
template <u32 NT, typename LoadX, typename PreMma>
TESSERA_FN void kloop_k2_mul1_mx8(const u8* gb, u64 sG, u32 blk_per, u32 active_ti, u32 j,
                                  u32 lane, bool keep_l2, u32 btab[2][NT * MX8_TILE],
                                  float acc[NT][4], LoadX load_x, PreMma&& pre) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    u32 w_off = (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u);
    const u8* wg = gb + w_off;
    u32 i0 = ((lane + 31u) >> 1u) & 15u, i1 = ((lane + 1u) >> 1u) & 15u;
    u32 sh = (lane & 1u) ? 2u : 18u;
    u64 pol = w_cache_pol(keep_l2);
    load_x(btab[0], 0u);
    matmul::cp_commit();
    u32 raw[4];
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) raw[p] = ld_w_u32(wg + (p << 10u), pol);
    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 bst = c0 & 1u;
        bool has_nxt = (c0 + 1u < blk_per);
        matmul::cp_wait0();
        prim::block_sync();
        if (has_nxt) {
            load_x(btab[bst ^ 1u], c0 + 1u);
            matmul::cp_commit();
            wg += sG;
        }
        pre(c0, acc);
        run_mma_k2_mul1_mx8<NT>(wg, has_nxt, pol, btab[bst], lane, i0, i1, sh, active_ti, raw, acc);
    }
}
#endif

#endif

// Keeps accumulators in units of the block's scale ratio.
template <u32 NT>
struct block_rescale {
    const float* su;
    const float* sd;
    u32 blocks;
    float cur = 1.0f, nxt = 1.0f;
    TESSERA_FN float at(u32 c) const { return su[c << 7u] / sd[c << 7u]; }
    TESSERA_FN block_rescale(const float* p, const float* d, u32 n) : su(p), sd(d), blocks(n) {
        if (su != nullptr) nxt = at(0u);
    }
    TESSERA_FN void operator()(u32 c0, float acc[NT][4]) {
        if (su == nullptr) return;
        float s = nxt;
        if (c0 + 1u < blocks) nxt = at(c0 + 1u);
        s = (s == 0.0f) ? 1e-20f : s;
        float r = cur / s;
        cur = s;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            acc[ti][0] *= r; acc[ti][1] *= r; acc[ti][2] *= r; acc[ti][3] *= r;
        }
    }
    TESSERA_FN void finish(float acc[NT][4]) {
        if (su == nullptr) return;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            acc[ti][0] *= cur; acc[ti][1] *= cur; acc[ti][2] *= cur; acc[ti][3] *= cur;
        }
    }
};

template <u32 NT>
TESSERA_FN void no_rescale(u32, float[NT][4]) {}

#if defined(TESSERA_CUDA)
// Streams `nb` 64-tile blocks through double-buffered `wtiles`.
template <u32 K2, u32 BOOK, u32 NT, u32 WW, bool EVICT = false, typename Acc>
TESSERA_FN void blk_stream_db_k2(const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j,
                                 bool aligned, const word_map& wm, u32* nw,
                                 u32 wtiles[2][WW], u32& buf, const u32* xb, u32 xts,
                                 Acc* acc) {
    for (u32 g = 0u; g < nb; g++) {
        blk_store_k2<K2>(nw, tid, wtiles[buf]);
        prim::block_sync();
        if (c0 + g + 1u < total) {
            gb += sG;
            blk_load_k2<K2, EVICT>(gb, tid, aligned, nw);
        }
        blk_mma_k2<K2, BOOK, NT>(wtiles[buf], xb + g * 512u, xts, j, wm, acc);
        buf ^= 1u;
    }
}

// Loads one K=4 tile word with L2 evict-first.
TESSERA_FN u32 ld_k4_evict(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out) : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return ld_nc_u32(p);
#endif
}

// Rotates a 128-vector if TURNED and stores B.
template <bool TURNED>
TESSERA_FN void stage_row(const x_t* xp, const float (&sc)[4], u32* tab, u32 row, u32 lane) {
    float v[4];
    load_x4(xp, v);
    if constexpr (TURNED) {
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        wht128(v, INV_SQRT128);
    }
    store_bfrag(tab, row, lane, v);
}

// Stages nr rows of block ib into btab.
template <bool TURNED, typename RowOf>
TESSERA_FN void stage_direct(const x_t* x, const float* su, u32 ib, u32 k, u32 nr, u32 j, u32 lane,
                             RowOf&& row_of, u32* btab) {
    if (j >= nr) return;
    u32 col = (ib << 7u) + (lane << 2u);
    float sc[4];
    if constexpr (TURNED) load4(su + col, sc);
    for (u32 r = j; r < nr; r += 8u) {
        stage_row<TURNED>(x + u64(row_of(r)) * k + col, sc, btab + (r >> 3u) * 512u, r & 7u, lane);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
using AccTile = Sm70Acc;
#else
using AccTile = float[4];
#endif

// Runs body with SM70 or fp32 accumulators.
template <u32 BOOK, u32 NT, typename Body>
TESSERA_FN void with_acc(float acc[NT][4], u32 lane, Body&& body) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    Sm70Acc acc_q[NT];
    sm70_zero<NT>(acc_q);
    body(acc_q);
    sm70_flush<NT>(acc_q, acc, lane);
#else
    (void)lane;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    body(acc);
#endif
    scale_acc<BOOK, NT>(acc);
}

// Runs one K=4 MMA step across NT tiles.
template <u32 NT, typename Acc>
TESSERA_FN void btab_mma(const u32 fa[4], const u32* xb, u32 u, u32 lane, Acc* acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    sm70_btab_mma<NT>(fa, xb, 512u, u * 64u, lane, acc);
#else
    (void)lane;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
        u32 fb[2] = {b2.x, b2.y}; mma_m16n8k16(acc[ti], fa, fb);
    }
#endif
}

// Single-block K=4 direct-warp MMA without SMEM weight staging.
template <u32 BOOK, u32 NT, bool EVICT = true, typename StageX, typename Acc>
TESSERA_FN void blk_direct_k4(const u8* gb, u32 j, u32 lane, const word_map& wm,
                              const u32* btab, StageX&& stage_x, Acc* acc) {
    u64 pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    auto ld = [&](const u8* p) -> u32 {
        if constexpr (EVICT) return ld_k4_evict(p, pol);
        return ld_nc_u32(p);
    };
    const u8* wg = gb + (j << 7u) + (lane << 2u);
    u32 raw[4];
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) raw[u] = ld(wg + (u << 10u));
    stage_x();
    prim::block_sync();
    const u32* xb = btab + (lane << 1u);
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 wv = raw[u & 3u], fa[4];
        if (u < 4u) raw[u] = ld(wg + ((u + 4u) << 10u));
        decode_word<4u, BOOK>(wv, wm, fa);
        btab_mma<NT>(fa, xb, u, lane, acc);
    }
}
#endif

#if defined(TESSERA_HIP)
// Accumulates two f16x2 weight rows against two f16x2 inputs.
TESSERA_FN void dot_frag_f16(const u32 fa[4], const f16x2* x, float& acc0, float& acc1) {
    for (u32 i = 0u; i < 4u; i++) {
        float& acc = (i & 1u) ? acc1 : acc0;
        auto w = __builtin_bit_cast(f16x2, fa[i]);
        acc = __builtin_amdgcn_fdot2(w, x[i >> 1u], acc, false);
    }
}
#endif

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_ELEM_H
