// Trellis tile loads, codebook decode, WHT128, and f16 MMA.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_H
#define TESSERA_TRELLIS_H

namespace tessera {
namespace trellis {

using namespace ::tessera::mma;
using ::tessera::mma::store_y;

constexpr u32 HEAD = 16u;
constexpr u32 INPUT_SIDE = 2u;
constexpr u32 SIDE_MASK = 0xFFFFu;
constexpr u32 PAGED = 0x80000000u;
constexpr u32 TABLE = 24u;
constexpr u32 MIX_TABLE = 24u;
constexpr u32 MIX_ROW = 16u;
constexpr u32 MCG = 0xCBAC1FEDu;
constexpr u32 MUL1 = 0x83DCD12Du;
constexpr u32 PMCG2 = 0xBCA14C51u;
constexpr u32 PMUL1X_1 = 0x13755EC1u;
constexpr u32 PMUL1X_2 = 0xF8D9B559u;
constexpr float INV_SQRT128 = 0.08838834764831844f;
constexpr float MUL1_SCALE = 1774.0f / 262144.0f;
constexpr float MUL1_OFFSET = -1329.0f / 128.0f;

// The u32 at byte `at`, such as a head word.
TESSERA_FN u32 word(const u8* p, u32 at) {
    return *reinterpret_cast<const u32*>(p + at);
}

enum codebook : u32 {
    BOOK_MCG = 0u,
    BOOK_MUL1 = 1u,
    BOOK_PMCGX = 2u,
    BOOK_PMUL1X_F16 = 3u,
    BOOK_PMUL1X = 4u,
    BOOK_MUL1_F16 = 5u, BOOK_Q7X = 6u, BOOK_FITQ = 7u,
};

// Whether `book` holds two E4M3 weights in each 20-bit state.
TESSERA_FN constexpr bool e4m3_pair(u32 book) {
    return book == BOOK_PMCGX || book == BOOK_PMUL1X;
}

// Accumulator scale factor for codebook `BOOK`.
template <u32 BOOK>
TESSERA_FN constexpr float book_scale() {
    return (BOOK == BOOK_PMUL1X_F16 || BOOK == BOOK_MUL1_F16) ? MUL1_SCALE : 1.0f;
}

// Decodes a trellis `form_kind` into half-bits `2*k` and codebook.
TESSERA_FN bool from_form_kind_k2(u32 form_kind, u32* k2_out, u32* book_out) {
    if (form_kind >= FORM_TRELLIS_K2 && form_kind <= FORM_TRELLIS_K4_PMCGX) {
        u32 offset = form_kind - FORM_TRELLIS_K2;
        *k2_out = 2u * (2u + offset % 3u);
        *book_out = offset / 3u;
        return true;
    }
    if (form_kind >= FORM_TRELLIS_K2_PMUL1X_F16 && form_kind <= FORM_TRELLIS_K4_PMUL1X_F16) {
        *k2_out = 2u * (2u + (form_kind - FORM_TRELLIS_K2_PMUL1X_F16));
        *book_out = BOOK_PMUL1X_F16;
        return true;
    }
    if (form_kind == FORM_TRELLIS_K1P5_PMCGX || form_kind == FORM_TRELLIS_K2P5_PMCGX) {
        *k2_out = (form_kind == FORM_TRELLIS_K1P5_PMCGX) ? 3u : 5u;
        *book_out = BOOK_PMCGX;
        return true;
    }
    if (form_kind == FORM_TRELLIS_K1P5_PMUL1X_F16 || form_kind == FORM_TRELLIS_K2P5_PMUL1X_F16) {
        *k2_out = (form_kind == FORM_TRELLIS_K1P5_PMUL1X_F16) ? 3u : 5u;
        *book_out = BOOK_PMUL1X_F16;
        return true;
    }
    if (form_kind >= FORM_TRELLIS_K2_PMUL1X && form_kind <= FORM_TRELLIS_K2P5_PMUL1X) {
        const u32 k2s[5] = {4u, 6u, 8u, 3u, 5u};
        *k2_out = k2s[form_kind - FORM_TRELLIS_K2_PMUL1X];
        *book_out = BOOK_PMUL1X;
        return true;
    }
    if (form_kind == FORM_TRELLIS_K4P5_PMUL1X_F16) {
        *k2_out = 9u;
        *book_out = BOOK_PMUL1X_F16;
        return true;
    }
    if (form_kind < FORM_TRELLIS_K2_MUL1_F16 || form_kind > FORM_TRELLIS_K6_MUL1_F16) return false;
    *k2_out = 2u * (2u + (form_kind - FORM_TRELLIS_K2_MUL1_F16));
    *book_out = BOOK_MUL1_F16;
    return true;
}

// Decodes a trellis `form_kind` into bit width and codebook.
TESSERA_FN bool from_form_kind(u32 form_kind, u32* k_out, u32* book_out) {
    if (form_kind < FORM_TRELLIS_K2 || form_kind > FORM_TRELLIS_K4_PMCGX) return false;
    u32 offset = form_kind - FORM_TRELLIS_K2;
    *k_out = 2u + offset % 3u;
    *book_out = offset / 3u;
    return true;
}

// Pointer to 8 tiles at `ti`, `ob` (half-bit `K2`).
template <u32 K2>
TESSERA_FN const u8* tile_ptr_k2(const u8* base, u32 in_dim, u32 out_dim, u32 m, u32 ti, u32 ob,
                                 bool input_side) {
    u64 local = input_side ? u64(ti / 8u) * (out_dim / 2u) + u64(ob) * 64u + (ti % 8u) * 8u
                           : u64(ob) * (in_dim / 2u) + u64(ti) * 8u;
    u32 side = *reinterpret_cast<const u32*>(base + 8u);
    if (side & PAGED) {
        u64 delta = *reinterpret_cast<const u64*>(base + TABLE + u64(m) * 8u);
        u64 addr = reinterpret_cast<u64>(base) + delta;
        return reinterpret_cast<const u8*>(addr) + local * (16u * K2);
    }
    u64 first = u64(m) * (in_dim / 16u) * (out_dim / 16u);
    return base + HEAD + (first + local) * (16u * K2);
}

// Pointer to 8 tiles at input tile `ti`, block `ob`.
template <u32 K>
TESSERA_FN const u8* tile_ptr(const u8* base, u32 in_dim, u32 out_dim, u32 m, u32 ti, u32 ob,
                              bool input_side) {
    return tile_ptr_k2<2u * K>(base, in_dim, out_dim, m, ti, ob, input_side);
}

// Records one activation of expert `m` when `base` is paged.
TESSERA_FN void note_hit(const u8* base, u32 m) {
    u32 side = *reinterpret_cast<const u32*>(base + 8u);
    if (side & PAGED) {
        u64 hits = *reinterpret_cast<const u64*>(base + HEAD);
        if (hits != 0ull) {
#if defined(TESSERA_HIP)
            prim::fetch_add_gpu(reinterpret_cast<u32*>(hits) + m, 1u);
#else
            atomicAdd(reinterpret_cast<u32*>(hits) + m, 1u);
#endif
        }
    }
}

// Shuffle indices and bit shift for direct tile decode.
struct word_map {
    u32 i0, i1, sh;
};

template <u32 K>
TESSERA_FN word_map map_word(u32 lane) {
    u32 b0 = (lane * 8u + 1u) * K + 256u * K - 16u;
    u32 i0 = (b0 >> 5u) % (8u * K);
    return {i0, (i0 + 1u) % (8u * K), b0 & 31u};
}

// Shuffle indices and bit shift for pair codebooks (`K2`).
template <u32 K2>
TESSERA_FN word_map map_word_pair(u32 lane) {
    constexpr u32 ring = 128u * K2, words = 4u * K2;
    u32 b0 = (K2 * (4u * lane + 1u) + ring - 20u) % ring;
    u32 i0 = b0 >> 5u;
    return {i0, (i0 + 1u) % words, b0 & 31u};
}

// Weight words per 64-tile block, selected at compile time.
#if defined(TRELLIS_K6)
constexpr u32 runtime_words = 256u * 12u;
#elif defined(TRELLIS_K5)
constexpr u32 runtime_words = 256u * 10u;
#elif defined(TRELLIS_K4P5)
constexpr u32 runtime_words = 256u * 9u;
#else
constexpr u32 runtime_words = 256u * 8u;
#endif

// Registers one thread loads of a 64-tile block (`K2`).
template <u32 K2>
constexpr u32 blk_regs = 4u * ((K2 + 3u) / 4u);

// Whether thread `tid` holds 16 bytes of chunk `c` (`K2`).
template <u32 K2>
TESSERA_FN bool blk_part(u32 c, u32 tid) {
    return 64u * K2 >= 256u * (c + 1u) || tid + 256u * c < 64u * K2;
}

// Stores one cooperatively loaded 64-tile block (half-bit width `K2`).
template <u32 K2>
TESSERA_FN void blk_store_k2(const u32* reg, u32 tid, u32* smem) {
    uint4* dst = reinterpret_cast<uint4*>(smem);
#pragma unroll
    for (u32 c = 0u; c < blk_regs<K2> / 4u; c++) {
        const u32* r = reg + 4u * c;
        if (blk_part<K2>(c, tid)) dst[256u * c + tid] = make_uint4(r[0], r[1], r[2], r[3]);
    }
}

// Stores one cooperatively loaded 64-tile block into shared memory.
template <u32 K>
TESSERA_FN void blk_store(const u32 reg[8], u32 tid, u32* smem) {
    blk_store_k2<2u * K>(reg, tid, smem);
}

#if defined(TESSERA_CUDA)

// Packed f16x2 max of two non-negative values.
TESSERA_FN u32 max_f16x2(u32 a, u32 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out; asm("max.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b)); return out;
#else
    return ((a & 0xffffu) > (b & 0xffffu) ? (a & 0xffffu) : (b & 0xffffu)) | ((a & ~0xffffu) > (b & ~0xffffu) ? (a & ~0xffffu) : (b & ~0xffffu));
#endif
}

TESSERA_FN u32 fma_f16x2(u32 a, u32 b, u32 c) {
    u32 out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

#elif defined(TESSERA_HIP)

using v8f = prim::wmma_f32;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
using wmma_frag = prim::wmma_f16;
typedef u16 u16x2 __attribute__((ext_vector_type(2)));

// Packed f16x2 max of two non-negative values, as integers.
TESSERA_FN u32 max_f16x2(u32 a, u32 b) {
    return __builtin_bit_cast(
        u32, __builtin_elementwise_max(__builtin_bit_cast(u16x2, a), __builtin_bit_cast(u16x2, b)));
}

TESSERA_FN u32 fma_f16x2(u32 a, u32 b, u32 c) {
    return __builtin_bit_cast(
        u32, __builtin_elementwise_fma(__builtin_bit_cast(f16x2, a), __builtin_bit_cast(f16x2, b),
                                       __builtin_bit_cast(f16x2, c)));
}

#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

// Rounds two codebook f16 values, |v| < 512, to E4M3.
template <bool SIGNED_ZERO = true>
TESSERA_FN u32 narrow_f16x2_e4m3_sw(u32 h) {
    u32 c = max_f16x2(h & 0x7C007C00u, 0x24002400u);
    u32 r = fma_f16x2(c, 0xDA00DA00u, fma_f16x2(c, 0x5A005A00u, h));
    return SIGNED_ZERO ? r | (h & 0x80008000u) : r;
}

#endif

#if defined(TESSERA_CUDA)

// Rounds two codebook f16 values to E4M3.
TESSERA_FN u32 narrow_f16x2_e4m3(u32 h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 out;
    asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f16x2 q, %1; cvt.rn.f16x2.e4m3x2 %0, q;}"
        : "=r"(out)
        : "r"(h));
    return out;
#else
    return narrow_f16x2_e4m3_sw(h);
#endif
}

TESSERA_FN u8 f32_to_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u16 out;
    asm("{.reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, %1, %1; mov.b16 %0, tmp;}"
        : "=h"(out)
        : "f"(v));
    return static_cast<u8>(out & 0xFFu);
#else
    return prim::to_e4m3(v);
#endif
}

TESSERA_FN u32 shf_l(u32 lo, u32 hi, u32 shift) {
    u32 out;
    asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

TESSERA_FN u32 shfl_u32(u32 v, u32 src) {
    return __shfl_sync(0xFFFFFFFFu, v, src);
}

TESSERA_FN float shfl_xor_f32(float v, u32 mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}

TESSERA_FN u32 prmt(u32 a, u32 b, u32 sel) {
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// `ld_nc_u32` lives in `tessera::mma`.

TESSERA_FN float4 ld_cg_f4(const float* p) {
    float4 out;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(p));
    return out;
}

template <u32 BOOK>
TESSERA_FN u32 decode_pair_f16x2(u32 a, u32 b) {
    if constexpr (BOOK == BOOK_MUL1) {
        u32 sx, sy, v;
        asm("dp4a.u32.u32 %0, %1, %2, %3;"
            : "=r"(sx)
            : "r"(a * MUL1), "r"(0x01010101u), "r"(0x6400u));
        asm("dp4a.u32.u32 %0, %1, %2, %3;"
            : "=r"(sy)
            : "r"(b * MUL1), "r"(0x01010101u), "r"(0x6400u));
        asm("fma.rn.f16x2 %0, %1, %2, %3;"
            : "=r"(v)
            : "r"(prmt(sx, sy, 0x5410u)), "r"(0x1EEE1EEEu), "r"(0xC931C931u));
        return v;
    } else {
        u32 x = a * MCG, y = b * MCG, sum;
        asm("lop3.b32 %0, %1, %2, %3, 0x6A;"
            : "=r"(x)
            : "r"(x), "r"(0x8FFF8FFFu), "r"(0x3B603B60u));
        asm("lop3.b32 %0, %1, %2, %3, 0x6A;"
            : "=r"(y)
            : "r"(y), "r"(0x8FFF8FFFu), "r"(0x3B603B60u));
        // Pair sums use FMA, not ALU: this decode is ALU-bound.
        asm("{.reg .b16 xl, xh, yl, yh; .reg .b32 xhh, yll, yhh;\n"
            " mov.b32 {xl, xh}, %1; mov.b32 {yl, yh}, %2;\n"
            " mov.b32 xhh, {xh, xh}; mov.b32 yll, {yl, yl}; mov.b32 yhh, {yh, yh};\n"
            " fma.rn.f16x2 %0, xhh, %3, %1;\n"
            " fma.rn.f16x2 %0, yll, %4, %0;\n"
            " fma.rn.f16x2 %0, yhh, %4, %0;}"
            : "=r"(sum)
            : "r"(x), "r"(y), "r"(0xBC003C00u), "r"(0x3C000000u));
        return sum;
    }
}

TESSERA_FN u32 decode_pmcgx_f16x2(u32 w) {
    u32 x = w * MCG, y = w * PMCG2, sum;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;"
        : "=r"(x)
        : "r"(x), "r"(0x8FFF8FFFu), "r"(0x3B603B60u));
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;"
        : "=r"(y)
        : "r"(y), "r"(0x8FFF8FFFu), "r"(0x3B603B60u));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(sum) : "r"(x), "r"(prmt(y, y, 0x1032u)));
    return sum;
}

// One pmul1x state's pair as fp16x2 `1024 + S_j`.
TESSERA_FN u32 pmul1x_sums(u32 w) {
    u32 x1 = w * PMUL1X_1, x2 = w * PMUL1X_2;
    u32 b0 = prmt(x1, x2, 0x7610u), b1 = prmt(x1, x2, 0x5432u);
    u32 s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(b0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(b1), "r"(0x01010101u), "r"(0x6400u));
    return prmt(s0, s1, 0x5410u);
}

// Decodes one pmul1x-f16 state to exact fp16x2 integers `S_j - 510`.
TESSERA_FN u32 decode_pmul1x_f16_int_f16x2(u32 w) {
    u32 out;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(pmul1x_sums(w)), "r"(0x65FE65FEu));
    return out;
}

// Decodes two mul1-f16 states to exact fp16x2 integers `sum - 510`.
TESSERA_FN u32 decode_mul1_f16_int_f16x2(u32 a, u32 b) {
    u32 sx, sy, out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sx) : "r"(a * MUL1), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sy) : "r"(b * MUL1), "r"(0x01010101u), "r"(0x6400u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(prmt(sx, sy, 0x5410u)), "r"(0x65FE65FEu));
    return out;
}

// Decodes one pmul1x state to fp16x2, as mul1 does.
TESSERA_FN u32 decode_pmul1x_f16x2(u32 w) {
    return fma_f16x2(pmul1x_sums(w), 0x1EEE1EEEu, 0xC931C931u);
}

template <bool SIGNED_ZERO = true>
TESSERA_FN u32 narrow_pair_e4m3(u32 h) { return narrow_f16x2_e4m3(h); }

TESSERA_FN float narrow_f32_sw(float v) {
    return prim::from_e4m3(prim::to_e4m3(f16_to_f32(f32x2_to_f16x2(v, v) & 0xFFFFu)));
}

TESSERA_FN float narrow_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return f16_to_f32(narrow_f16x2_e4m3(f32x2_to_f16x2(v, v)) & 0xFFFFu);
#else
    return narrow_f32_sw(v);
#endif
}

#elif defined(TESSERA_HIP)

TESSERA_FN u32 shf_l(u32 lo, u32 hi, u32 shift) {
    return (shift == 0u) ? hi : __builtin_amdgcn_alignbit(hi, lo, 32u - shift);
}

// Low word of `w * C`, `w` < 2^24, without v_mul_lo_u32.
template <u32 C>
TESSERA_FN u32 mul_u24_const(u32 w) {
    u32 lo, out;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(lo) : "n"(C & 0x00FFFFFFu), "v"(w));
    asm("v_mad_u32_u24 %0, %1, %2, %3"
        : "=v"(out)
        : "v"(w << 16u), "n"((C >> 24u) << 8u), "v"(lo));
    return out;
}

TESSERA_FN u32 shfl_u32(u32 v, u32 src) {
    return static_cast<u32>(
        __builtin_amdgcn_ds_bpermute(static_cast<int>(src << 2u), static_cast<int>(v)));
}

TESSERA_FN float shfl_xor_f32(float v, u32 mask) {
    return prim::wave_xor_f32(v, mask);
}

TESSERA_FN u32 ld_nc_u32(const u8* p) {
    return *reinterpret_cast<const u32*>(p);
}

template <bool SIGNED_ZERO = true>
TESSERA_FN u32 narrow_pair_e4m3(u32 h) { return narrow_f16x2_e4m3_sw<SIGNED_ZERO>(h); }

// fp16x2 of `1024 + byte sum` of `lo` and of `hi`.
TESSERA_FN u32 byte_sums_f16x2(u32 lo, u32 hi) {
    return __builtin_amdgcn_sad_hi_u8(hi, 0u, __builtin_amdgcn_sad_u8(lo, 0u, 0x64006400u));
}

// Decodes two mul1-f16 states to exact fp16x2 integers `sum - 510`.
TESSERA_FN u32 decode_mul1_f16_int_f16x2(u32 a, u32 b) {
    u32 pk = byte_sums_f16x2(mul_u24_const<MUL1>(a & 0xFFFFu), mul_u24_const<MUL1>(b & 0xFFFFu));
    return __builtin_bit_cast(u32, __builtin_bit_cast(f16x2, pk) - __builtin_bit_cast(f16x2, 0x65FE65FEu));
}

// Rounds one f16 value to E4M3, saturated at 448.
TESSERA_FN float narrow_f32(float v) {
    u16 h = f32_to_f16(v);
    u32 sign = h & 0x8000u, mag = h & 0x7FFFu;
    if (mag > 0x7C00u) return f16_to_f32(sign | 0x7E00u);
    if (mag >= 0x5F00u) return f16_to_f32(sign | 0x5F00u);
    u32 res = narrow_f16x2_e4m3_sw(u32(h)) & 0xFFFFu;
    return f16_to_f32((res & 0x7FFFu) >= 0x5F00u ? (sign | 0x5F00u) : res);
}

template <u32 BOOK>
TESSERA_FN u32 decode_pair_f16x2(u32 a, u32 b) {
    if constexpr (BOOK == BOOK_MUL1) {
        u32 pk = byte_sums_f16x2(mul_u24_const<MUL1>(a), mul_u24_const<MUL1>(b));
        return fma_f16x2(pk, 0x1EEE1EEEu, 0xC931C931u);
    } else {
        u32 x = (mul_u24_const<MCG>(a) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        u32 y = (mul_u24_const<MCG>(b) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        f16x2 sum = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(y, x, 0x05040100u)) +
                    __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(y, x, 0x07060302u));
        return __builtin_bit_cast(u32, sum);
    }
}

TESSERA_FN u32 decode_pmcgx_f16x2(u32 w) {
    u32 x = (mul_u24_const<MCG>(w) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    u32 y = (mul_u24_const<PMCG2>(w) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    f16x2 yv = __builtin_bit_cast(f16x2, y);
    f16x2 sum = __builtin_bit_cast(f16x2, x) + __builtin_shufflevector(yv, yv, 1, 0);
    return __builtin_bit_cast(u32, sum);
}

// A pmul1x pair: `S_j - 510`, or mul1's fp16 value.
template <bool INT>
TESSERA_FN u32 pmul1x_pair(u32 w) {
    u32 x1 = mul_u24_const<PMUL1X_1>(w), x2 = mul_u24_const<PMUL1X_2>(w);
    u32 pk = byte_sums_f16x2(__builtin_amdgcn_perm(x2, x1, 0x07060100u),
                             __builtin_amdgcn_perm(x2, x1, 0x05040302u));
    if constexpr (INT) return __builtin_bit_cast(u32, __builtin_bit_cast(f16x2, pk) - __builtin_bit_cast(f16x2, 0x65FE65FEu));
    return fma_f16x2(pk, 0x1EEE1EEEu, 0xC931C931u);
}

// Decodes one pmul1x-f16 state to exact fp16x2 integers `S_j - 510`.
TESSERA_FN u32 decode_pmul1x_f16_int_f16x2(u32 w) { return pmul1x_pair<true>(w); }

// Decodes one pmul1x state to fp16x2, as mul1 does.
TESSERA_FN u32 decode_pmul1x_f16x2(u32 w) { return pmul1x_pair<false>(w); }

TESSERA_FN v8f wmma_f16(v8f acc, wmma_frag a, wmma_frag b) {
    return prim::mma_f16(acc, a, b);
}

#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

// Register-only 128-point Walsh-Hadamard transform over one warp.
TESSERA_FN void wht128(float v[4], float scale) {
    u32 lane = threadIdx.x & 31u;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (u32 mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[i] = shfl_xor_f32(v[i], mask) + sign * v[i];
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= scale;
}

template <u32 BOOK, bool SIGNED_ZERO = true>
TESSERA_FN u32 decode_pair(u32 a, u32 b) {
    if constexpr (BOOK == BOOK_MUL1_F16) return decode_mul1_f16_int_f16x2(a, b);
    else return narrow_pair_e4m3<SIGNED_ZERO>(decode_pair_f16x2<BOOK>(a, b));
}

TESSERA_FN u32 decode_pmcgx(u32 w) {
    return narrow_pair_e4m3(decode_pmcgx_f16x2(w));
}

// One pair state to fp16x2, before E4M3 rounding.
template <u32 BOOK>
TESSERA_FN u32 decode_state_f16x2(u32 w) {
    if constexpr (BOOK == BOOK_PMUL1X) return decode_pmul1x_f16x2(w);
    else if constexpr (BOOK == BOOK_PMUL1X_F16) return decode_pmul1x_f16_int_f16x2(w);
    else return decode_pmcgx_f16x2(w);
}

// One E4M3 pair state, rounded to E4M3, as fp16x2.
template <u32 BOOK>
TESSERA_FN u32 decode_state(u32 w) {
    return narrow_pair_e4m3(decode_state_f16x2<BOOK>(w));
}

// A pair state as fp16x2: pmul1x-f16 integers, else E4M3.
template <u32 BOOK>
TESSERA_FN u32 decode_pair_state(u32 w) {
    if constexpr (BOOK == BOOK_PMUL1X_F16) return decode_pmul1x_f16_int_f16x2(w);
    else return decode_state<BOOK>(w);
}

// Loads one 64-tile block (1024*K2 bytes) cooperatively.
template <u32 K2, bool EVICT = false>
TESSERA_FN void blk_load_k2(const u8* blk, u32 tid, bool aligned, u32* reg) {
    auto load16 = [&](const u8* p, u32* dst) {
        if (aligned) {
            ld_nc_v4<EVICT>(p, dst);
        } else {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) dst[i] = ld_nc_u32(p + (i << 2u));
        }
    };
#pragma unroll
    for (u32 c = 0u; c < blk_regs<K2> / 4u; c++) {
        if (blk_part<K2>(c, tid)) load16(blk + 4096u * c + (tid << 4u), reg + 4u * c);
    }
}

// Loads one 64-tile block (2048*K bytes) cooperatively.
template <u32 K, bool EVICT = false>
TESSERA_FN void blk_load(const u8* blk, u32 tid, bool aligned, u32 reg[8]) {
    blk_load_k2<2u * K, EVICT>(blk, tid, aligned, reg);
}

// W-bit code at funnel offset n.
template <u32 W>
TESSERA_FN u32 word_at(u32 hi, u32 lo, u32 n) {
    if (n <= W) return (hi >> (W - n)) & ((1u << (32u - W)) - 1u);
    return shf_l(lo, hi, n) >> W;
}
// Decodes tile words `a` and `b` into four f16x2 pairs.
template <u32 K, u32 BOOK, bool NARROW = true>
TESSERA_FN void decode_words(u32 a, u32 b, const word_map& wm, u32 frag[4]) {
    u32 s0 = (K == 4u) ? 20u : wm.sh;
    if constexpr (e4m3_pair(BOOK) || BOOK == BOOK_PMUL1X_F16) {
#if defined(TESSERA_HIP)
        u32 e0, e1, e2, e3;
        if constexpr (K == 4u) {
            e0 = __builtin_amdgcn_alignbit(a, b, 24u) & 0xFFFFFu;
            e1 = __builtin_amdgcn_alignbit(a, b, 16u) & 0xFFFFFu;
            e2 = __builtin_amdgcn_ubfe(b, 8u, 20u);
            e3 = b & 0xFFFFFu;
        } else if constexpr (K == 3u) {
            u32 sp = s0 - 1u;
            u32 hi = __builtin_amdgcn_alignbit(a, b, 32u - sp);
            e0 = hi >> 12u;
            e1 = __builtin_amdgcn_ubfe(hi, 6u, 20u);
            e2 = hi & 0xFFFFFu;
            e3 = __builtin_amdgcn_alignbit(a, b, 26u - sp) & 0xFFFFFu;
        } else {
            u32 sp = s0 - 2u;
            u32 hi = (sp == 0u) ? a : __builtin_amdgcn_alignbit(a, b, 16u);
            e0 = hi >> 12u;
            e1 = __builtin_amdgcn_ubfe(hi, 8u, 20u);
            e2 = __builtin_amdgcn_ubfe(hi, 4u, 20u);
            e3 = hi & 0xFFFFFu;
        }
        // Matmul products ignore the sign of zero.
        constexpr bool NR = NARROW && BOOK != BOOK_PMUL1X_F16;
        u32 d0 = decode_state_f16x2<BOOK>(e0), d1 = decode_state_f16x2<BOOK>(e1);
        u32 d2 = decode_state_f16x2<BOOK>(e2), d3 = decode_state_f16x2<BOOK>(e3);
        frag[0] = NR ? narrow_f16x2_e4m3_sw<false>(d0) : d0;
        frag[2] = NR ? narrow_f16x2_e4m3_sw<false>(d1) : d1;
        frag[1] = NR ? narrow_f16x2_e4m3_sw<false>(d2) : d2;
        frag[3] = NR ? narrow_f16x2_e4m3_sw<false>(d3) : d3;
#else
        u32 sp = s0 - (4u - K), hi = shf_l(b, a, (K == 4u) ? 20u : sp), lo = (K == 4u) ? 0u : (b << sp);
        auto st = [&](u32 n) { return (K == 4u) ? ((n == 0u) ? (hi >> 12u) : (n == 8u) ? ((hi >> 4u) & 0xFFFFFu) : (n == 16u) ? ((b >> 8u) & 0xFFFFFu) : (b & 0xFFFFFu)) : word_at<12u>(hi, lo, n); };
        frag[0] = decode_pair_state<BOOK>(st(0u)); frag[2] = decode_pair_state<BOOK>(st(2u * K));
        frag[1] = decode_pair_state<BOOK>(st(4u * K)); frag[3] = decode_pair_state<BOOK>(st(6u * K));
#endif
    } else {
        u32 st[8];
#if defined(TESSERA_HIP)
        if constexpr (K == 4u) {
            u32 hi = __builtin_amdgcn_alignbit(a, b, 12u), mid = __builtin_amdgcn_alignbit(hi, b << 20u, 16u);
            st[0] = hi >> 16u; st[1] = __builtin_amdgcn_ubfe(hi, 12u, 16u);
            st[2] = __builtin_amdgcn_ubfe(hi, 8u, 16u); st[3] = __builtin_amdgcn_ubfe(hi, 4u, 16u);
            st[4] = hi & 0xFFFFu; st[5] = __builtin_amdgcn_ubfe(mid, 12u, 16u);
            st[6] = __builtin_amdgcn_ubfe(mid, 8u, 16u); st[7] = __builtin_amdgcn_ubfe(mid, 4u, 16u);
        } else
#endif
        {
            u32 hi = shf_l(b, a, s0), lo = b << s0;
#pragma unroll
            for (u32 s = 0u; s < 8u; s++) st[s] = word_at<16u>(hi, lo, K * s);
        }
        frag[0] = decode_pair<BOOK, false>(st[0], st[1]); frag[1] = decode_pair<BOOK, false>(st[4], st[5]);
        frag[2] = decode_pair<BOOK, false>(st[2], st[3]); frag[3] = decode_pair<BOOK, false>(st[6], st[7]);
    }
}

// Decodes one warp-held tile word into four f16x2 pairs.
template <u32 K, u32 BOOK, bool NARROW = true>
TESSERA_FN void decode_word(u32 raw, const word_map& wm, u32 frag[4]) {
    decode_words<K, BOOK, NARROW>(shfl_u32(raw, wm.i0), (K == 4u) ? raw : shfl_u32(raw, wm.i1), wm, frag);
}

// Decodes the staged tile `tw` into four f16x2 pairs.
template <u32 K, u32 BOOK>
TESSERA_FN void decode_tile(const u32* tw, const word_map& wm, u32 frag[4]) {
    decode_words<K, BOOK>(tw[wm.i0], tw[wm.i1], wm, frag);
}

// Decodes a K5 or K6 tile `tw` from three words.
template <u32 K2, u32 BOOK>
TESSERA_FN void decode_tile_wide(const u32* tw, const word_map& wm, u32 frag[4]) {
    constexpr u32 K = K2 / 2u;
    u32 a = tw[wm.i0], b = tw[wm.i1], c = tw[(wm.i1 + 1u) % (8u * K)], st[8];
    u32 hi = shf_l(b, a, wm.sh), lo = shf_l(c, b, wm.sh);
#pragma unroll
    for (u32 s = 0u; s < 8u; s++) {
        st[s] = (K * s <= 32u) ? word_at<16u>(hi, lo, K * s) : (lo >> (48u - K * s)) & 0xFFFFu;
    }
    frag[0] = decode_pair<BOOK>(st[0], st[1]);
    frag[1] = decode_pair<BOOK>(st[4], st[5]);
    frag[2] = decode_pair<BOOK>(st[2], st[3]);
    frag[3] = decode_pair<BOOK>(st[6], st[7]);
}

// Decodes pair words `a`, `b` and, at `K2` 9, `c`.
template <u32 K2, u32 BOOK>
TESSERA_FN void decode_pair_words(u32 a, u32 b, u32 c, const word_map& wm, u32 frag[4]) {
    u32 hi = shf_l(b, a, (K2 == 8u) ? 20u : wm.sh);
    u32 lo = (K2 == 8u) ? 0u : ((K2 == 9u) ? shf_l(c, b, wm.sh) : (b << wm.sh));
    auto st = [&](u32 n) { return (K2 == 8u) ? ((n == 0u) ? (hi >> 12u) : (n == 8u) ? ((hi >> 4u) & 0xFFFFFu) : (n == 16u) ? ((b >> 8u) & 0xFFFFFu) : (b & 0xFFFFFu)) : word_at<12u>(hi, lo, n); };
    frag[0] = decode_pair_state<BOOK>(st(0u)); frag[2] = decode_pair_state<BOOK>(st(K2));
    frag[1] = decode_pair_state<BOOK>(st(2u * K2)); frag[3] = decode_pair_state<BOOK>(st(3u * K2));
}

// Decodes the staged tile `tw` (`K2`) into four f16x2 pairs.
template <u32 K2, u32 BOOK>
TESSERA_FN void decode_tile_k2(const u32* tw, const word_map& wm, u32 frag[4]) {
    if constexpr (K2 > 8u && BOOK == BOOK_MUL1_F16) {
        decode_tile_wide<K2, BOOK>(tw, wm, frag);
    } else if constexpr (e4m3_pair(BOOK) || BOOK == BOOK_PMUL1X_F16) {
        u32 c = (K2 == 9u) ? tw[(wm.i1 + 1u) % (4u * K2)] : 0u;
        decode_pair_words<K2, BOOK>(tw[wm.i0], tw[wm.i1], c, wm, frag);
    } else {
        decode_tile<K2 / 2u, BOOK>(tw, wm, frag);
    }
}

TESSERA_FN float half_to_f32(u32 h) {
    return f16_to_f32(h);
}

// Applies rotated picked epilogue with WHT128, `sv`, and `post`.
template <typename LoadEx>
TESSERA_FN void picked_post(float v[4], const float* sv, u32 n, u32 e, u32 r, u32 base, u32 post,
                            float cap, LoadEx load_ex) {
    float sc[4], ex[4];
    wht128(v, INV_SQRT128);
    load4(sv + u64(e) * n + base, sc);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
    if (post == 0u) return;
    if (post == 1u) load_ex(u64(base), ex);
    else if (post == 2u || post == 4u || post == 7u) load_ex(u64(r) * n + base, ex);
    float inv = (post == 3u || post == 4u) ? (1.0f / cap) : 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float x = v[i];
        if (post == 1u) v[i] = x * ex[i];
        else if (post == 2u) v[i] = (x * ::tessera::prim::fast_sigmoid(x)) * ex[i];
        else if (post == 3u) v[i] = cap * ::tessera::prim::fast_tanh(x * inv);
        else if (post == 4u) { float h = (cap * ::tessera::prim::fast_tanh(x * inv)) * 0.5f; v[i] = (h + h * ::tessera::prim::fast_tanh(0.5f * x)) * ex[i]; }
        else if (post == 5u) { float rel = fmaxf(x, 0.0f); v[i] = rel * rel; }
        else if (post == 6u) v[i] = fminf(fmaxf(x, -cap), cap);
        else if (post == 7u) { float g = fminf(x, cap); v[i] = (g * ::tessera::prim::fast_sigmoid(g)) * ex[i]; }
    }
}

// Stages one picked row and runs optional rotated epilogue.
template <bool TURNED, typename LoadEx, typename Store1, typename Store4>
TESSERA_FN void picked_epilogue(float sm_out[128], float a0, float a1, const float* sv, u32 n,
                                u32 post, float cap, u32 e, u32 ob, u32 r, u32 j, u32 lane,
                                LoadEx load_ex, Store1 store1, Store4 store4) {
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (!TURNED) {
        if (c == 0u) {
            u64 at = u64(r) * n + (ob << 7u) + col;
            store1(at, a0); store1(at + 8u, a1);
        }
        return;
    }
    prim::block_sync();
    if (c == 0u) { sm_out[col] = a0; sm_out[col + 8u] = a1; }
    prim::block_sync();
    if (j == 0u) {
        u32 base = (ob << 7u) + (lane << 2u);
        float v[4];
        load4(sm_out + (lane << 2u), v);
        picked_post(v, sv, n, e, r, base, post, cap, load_ex);
        store4(u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
    }
}

#endif

#if defined(TESSERA_CUDA)

template <u32 K>
TESSERA_FN void tile_load(const u8* p, u32 lane, bool wide, u32 reg[8]) {
    if (wide) {
        ld_nc_v4(p + 16u * lane, reg);
        if constexpr (K > 2u) {
            if (lane < 16u * K - 32u) ld_nc_v4(p + 512u + 16u * lane, reg + 4u);
        }
        return;
    }
#pragma unroll
    for (u32 mt = 0u; mt < 8u; mt++) {
        reg[mt] = lane < 8u * K ? ld_nc_u32(p + 4u * (mt * 8u * K + lane)) : 0u;
    }
}

template <u32 K>
TESSERA_FN void tile_store(const u32 reg[8], u32 lane, bool wide, u32* smem) {
    if (wide) {
        uint4* dst = reinterpret_cast<uint4*>(smem);
        dst[lane] = make_uint4(reg[0], reg[1], reg[2], reg[3]);
        if constexpr (K > 2u) {
            if (lane < 16u * K - 32u) {
                dst[32u + lane] = make_uint4(reg[4], reg[5], reg[6], reg[7]);
            }
        }
        return;
    }
    if (lane >= 8u * K) return;
#pragma unroll
    for (u32 mt = 0u; mt < 8u; mt++) smem[mt * 8u * K + lane] = reg[mt];
}

// Word offsets and bit shift for one warp lane.
struct lane_map {
    u32 q0, q1, q2, shift;
};

template <u32 K, u32 BOOK>
TESSERA_FN lane_map map_lane(u32 lane) {
    constexpr u32 words = 8u * K;
    constexpr u32 ring = 256u * K;
    u32 start = e4m3_pair(BOOK) ? (2u * K * (4u * lane + 1u) + ring - 20u) % ring
                                : (K * (8u * lane + 1u) + ring - 16u) % ring;
    u32 q = start >> 5u;
    return {q, (q + 1u) % words, (q + 2u) % words, start & 31u};
}

// Stores one 128-vector into an MMA B fragment table.
TESSERA_FN void store_bfrag(u32* tab, u32 row, u32 lane, const float v[4]) {
    u32 ks = lane >> 2u;
    u32 q = lane & 3u;
    u32 reg = q >> 1u;
    u32 c = (q & 1u) << 1u;
    u32* p = tab + ((ks * 32u + row * 4u + c) * 2u + reg);
    p[0] = f32x2_to_f16x2(v[0], v[1]);
    p[2] = f32x2_to_f16x2(v[2], v[3]);
}

// Decodes one 16x16 tile into an MMA A fragment.
template <u32 K, u32 BOOK>
TESSERA_FN void decode_frag(const u32* words, const lane_map& lm, u32 frag[4]) {
    u32 w0 = words[lm.q0], w1 = words[lm.q1], w2 = words[lm.q2];
    u32 hi = shf_l(w1, w0, lm.shift);
    u32 lo = shf_l(w2, w1, lm.shift);
    if constexpr (e4m3_pair(BOOK)) {
        u32 p[4];
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) p[q] = decode_state<BOOK>(word_at<12u>(hi, lo, 2u * K * q));
        frag[0] = p[0];
        frag[1] = p[2];
        frag[2] = p[1];
        frag[3] = p[3];
    } else {
        u32 st[8];
#pragma unroll
        for (u32 s = 0u; s < 8u; s++) st[s] = word_at<16u>(hi, lo, K * s);
        frag[0] = decode_pair<BOOK>(st[0], st[1]);
        frag[1] = decode_pair<BOOK>(st[4], st[5]);
        frag[2] = decode_pair<BOOK>(st[2], st[3]);
        frag[3] = decode_pair<BOOK>(st[6], st[7]);
    }
}

// Loads hi+lo f16 MMA B fragment for step `ks`.
TESSERA_FN void act_frag(const float* buf, u32 n, u32 ks, u32 lane, u32 b[2]) {
    u32 col = lane >> 2u;
    u32 row = col >> 1u;
    if (row >= n) {
        b[0] = 0u;
        b[1] = 0u;
        return;
    }
    const float* src = buf + row * 128u + ks * 16u + 2u * (lane & 3u);
    bool is_lo = (col & 1u) != 0u;
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        float x0 = src[8u * h], x1 = src[8u * h + 1u];
        u32 hi = f32x2_to_f16x2(x0, x1);
        b[h] = is_lo ? f32x2_to_f16x2(x0 - f16_to_f32(hi & 0xFFFFu), x1 - f16_to_f32(hi >> 16u))
                     : hi;
    }
}

// Decodes one 64-tile block (`K2`) into `NT` MMA tiles.
template <u32 K2, u32 BOOK, u32 NT, typename Acc>
TESSERA_FN void blk_mma_k2(const u32* wtiles, const u32* xb, u32 xts, u32 j, const word_map& wm,
                           Acc* acc) {
    constexpr u32 TW = 4u * K2;
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4]; decode_tile_k2<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        sm70_btab_mma<NT>(fa, xb, xts, u * 64u, threadIdx.x & 31u, acc);
#else
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * xts + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; mma_m16n8k16(acc[ti], fa, fb);
        }
#endif
    }
}

// Decodes one staged 64-tile block into `NT` MMA tiles.
template <u32 K, u32 BOOK, u32 NT, typename Acc>
TESSERA_FN void blk_mma(const u32* wtiles, const u32* xb, u32 xts, u32 j, u32 lane,
                        const word_map& wm, Acc* acc) {
    constexpr u32 TW = 8u * K;
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 raw = (K == 4u || lane < TW) ? wtiles[(u * 8u + j) * TW + lane] : 0u, fa[4];
        decode_word<K, BOOK>(raw, wm, fa);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        sm70_btab_mma<NT>(fa, xb, xts, u * 64u, lane, acc);
#else
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * xts + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; mma_m16n8k16(acc[ti], fa, fb);
        }
#endif
    }
}

// Loop body shared by the single-buffer `blk_stream*` functions.
#define TESSERA_BLK_STREAM(STORE, LOAD, MMA) \
    for (u32 g = 0u; g < nb; g++) {          \
        if (g > 0u) prim::block_sync();      \
        STORE;                               \
        prim::block_sync();                  \
        if (c0 + g + 1u < total) {           \
            gb += sG;                        \
            LOAD;                            \
        }                                    \
        MMA;                                 \
        xb += 512u;                          \
    }

// Streams `nb` 64-tile blocks (`K2`) through shared memory.
template <u32 K2, u32 BOOK, u32 NT, bool EVICT = false, typename Acc>
TESSERA_FN void blk_stream_k2(const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j,
                              bool aligned, const word_map& wm, u32 nw[8], u32* wtiles,
                              const u32* xb, u32 xts, Acc* acc) {
    TESSERA_BLK_STREAM(blk_store_k2<K2>(nw, tid, wtiles),
                       (blk_load_k2<K2, EVICT>(gb, tid, aligned, nw)),
                       (blk_mma_k2<K2, BOOK, NT>(wtiles, xb, xts, j, wm, acc)))
}

// Streams `nb` 64-tile blocks through shared memory into MMA.
template <u32 K, u32 BOOK, u32 NT, bool EVICT = false, typename Acc>
TESSERA_FN void blk_stream(const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j,
                           u32 lane, bool aligned, const word_map& wm, u32 nw[8], u32* wtiles,
                           const u32* xb, u32 xts, Acc* acc) {
    TESSERA_BLK_STREAM(blk_store<K>(nw, tid, wtiles), (blk_load<K, EVICT>(gb, tid, aligned, nw)),
                       (blk_mma<K, BOOK, NT>(wtiles, xb, xts, j, lane, wm, acc)))
}

// Sums hi+lo accumulators for `n` rows into `buf`.
TESSERA_FN void store_acc(const float acc[8][4], u32 n, u32 lane, float* buf) {
    u32 r = lane & 3u;
    u32 g = lane >> 2u;
    if (r >= n) return;
    float* dst = buf + r * 128u;
#pragma unroll
    for (u32 mt = 0u; mt < 8u; mt++) {
        dst[mt * 16u + g] = acc[mt][0] + acc[mt][1];
        dst[mt * 16u + g + 8u] = acc[mt][2] + acc[mt][3];
    }
}

// Staged codebook and `W` weight words, or the output `Out`.
template <typename Out, u32 W = 2048u>
union alignas(16) stage_smem {
    struct { u32 btab[2048]; u32 wtiles[W]; } k;
    Out out;
};

// Stores a trellis MMA accumulator tile directly to `out`.
template <u32 NT>
TESSERA_FN void store_tile(y_t* out, u32 r0, u32 m, u32 stride, u32 col0, u32 col, u32 rc,
                           const float acc[NT][4]) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 r = r0 + (ti << 3u) + rc;
        if (r < m) { store_y(out, u64(r) * stride + col0 + col, acc[ti][0]); store_y(out, u64(r) * stride + col0 + col + 8u, acc[ti][2]); }
        if (r + 1u < m) { store_y(out, u64(r + 1u) * stride + col0 + col, acc[ti][1]); store_y(out, u64(r + 1u) * stride + col0 + col + 8u, acc[ti][3]); }
    }
}

#elif !defined(TESSERA_HIP)

TESSERA_FN float half_to_f32(u32 h) {
    u32 sign = (h & 0x8000u) << 16u, exp = (h >> 10u) & 31u, mant = h & 1023u;
    if (exp == 0u) { float v = float(mant) * (1.0f / 16777216.0f); return sign ? -v : v; }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 13u));
    return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

TESSERA_FN float round_narrow(float x, u32 e, u32 m, float top) {
    float a = x < 0.0f ? -x : x, sign = x < 0.0f ? -1.0f : 1.0f;
    u32 half_bias = 1u << (e - 1u), bits = __float_as_uint(a), shift = 23u - m;
    float steps = __uint_as_float((125u + half_bias + m) << 23u);
    float least = __uint_as_float((129u - half_bias) << 23u);
    float small = (a * steps + 8388608.0f) - 8388608.0f;
    u32 nudge = ((1u << (shift - 1u)) - 1u) + ((bits >> shift) & 1u);
    float r = __uint_as_float((bits + nudge) & ~((1u << shift) - 1u)), big = r > top ? top : r;
    return sign * (a < least ? small / steps : big);
}

TESSERA_FN float narrow_f32(float v) { return round_narrow(round_narrow(v, 5u, 10u, 65504.0f), 4u, 3u, 448.0f); }

#endif

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_H
