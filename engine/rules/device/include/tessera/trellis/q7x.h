// Quad q7x codebook decode, loads, and unified book dispatch.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_Q7X_H
#define TESSERA_TRELLIS_Q7X_H

namespace tessera {
namespace trellis {

// Decodes a trellis form_kind into quarter-bits 4*k and codebook.
TESSERA_FN bool from_form_kind_k4(u32 form_kind, u32* k4_out, u32* book_out) {
    if (form_kind == FORM_TRELLIS_K0P75_Q7X) {
        *k4_out = 3u;
        *book_out = BOOK_Q7X;
        return true;
    }
    if (form_kind == FORM_TRELLIS_K1_Q7X) {
        *k4_out = 4u;
        *book_out = BOOK_Q7X;
        return true;
    }
    if (form_kind == FORM_TRELLIS_K1P25_Q7X) {
        *k4_out = 5u;
        *book_out = BOOK_Q7X;
        return true;
    }
    u32 k2 = 0u;
    if (!from_form_kind_k2(form_kind, &k2, book_out)) return false;
    *k4_out = 2u * k2;
    return true;
}

// Portable scalar decode of q7x element (row, col).
TESSERA_FN float scalar_elem_q7x(const u8* base, u32 in_dim, u32 out_dim, u32 k4, u64 m, u32 row,
                                 u32 col) {
    bool input_side = (*reinterpret_cast<const u32*>(base + 8u) & SIDE_MASK) == INPUT_SIDE;
    u32 ti = row >> 4u, to = col >> 4u;
    u64 local = input_side
                    ? u64(ti >> 3u) * (out_dim >> 1u) + u64(to >> 3u) * 64u + (ti & 7u) * 8u +
                          (to & 7u)
                    : u64(to >> 3u) * (in_dim >> 1u) + u64(ti) * 8u + (to & 7u);
    u64 first = m * (u64(in_dim >> 4u) * (out_dim >> 4u));
    const u32* words = reinterpret_cast<const u32*>(base + HEAD + (first + local) * (8u * k4));
    u32 r = row & 15u, c = col & 15u;
    u32 j = 8u * (4u * (c & 7u) + ((r & 7u) >> 1u)) + 4u * (c >= 8u) + 2u * (r >= 8u) + (r & 1u);
    u32 ring = 64u * k4, wcount = 2u * k4;
    u32 start = (k4 * ((j >> 2u) + 1u) + ring - 20u) % ring;
    u32 q = start >> 5u, sh = start & 31u;
    u32 w0 = words[q], w1 = words[(q + 1u) % wcount];
    u32 win = sh == 0u ? w0 : (w0 << sh) | (w1 >> (32u - sh));
    u64 x = u64(win & 0xFFFFF000u);
    u32 lane = j & 3u;
    u32 mult = (lane >= 2u) ? PMUL1X_2 : PMUL1X_1;
    u32 w = static_cast<u32>((x * u64(mult)) >> 32u);
    u32 b = (((lane & 1u) != 0u) ? (w >> 8u) : w) & 0x3Fu;
    u32 s = (b & 0x09u) + ((b >> 1u) & 0x09u) + ((b >> 2u) & 0x09u);
    return float(int((s + (s >> 3u)) & 0x07u) - 3);
}

template <u32 K, u32 BOOK>
constexpr u32 tile_bytes_b = (BOOK == BOOK_Q7X) ? (8u * K) : (16u * K);

template <u32 K, u32 BOOK>
constexpr u32 tile_words_b = (BOOK == BOOK_Q7X) ? (2u * K) : (4u * K);

template <u32 K, u32 BOOK>
constexpr u32 blk_words_b = (BOOK == BOOK_Q7X) ? (128u * K) : (256u * K);

template <u32 K, u32 BOOK>
constexpr u32 blk_regs_b = (BOOK == BOOK_Q7X) ? 4u : blk_regs<K>;

template <u32 K, u32 BOOK>
TESSERA_FN bool blk_part_b(u32 c, u32 tid) {
    if constexpr (BOOK == BOOK_Q7X) return c == 0u && tid < 32u * K;
    else return blk_part<K>(c, tid);
}

// Pointer to 8 tiles at ti, ob for BOOK.
template <u32 K, u32 BOOK>
TESSERA_FN const u8* tile_ptr_b(const u8* base, u32 in_dim, u32 out_dim, u32 m, u32 ti, u32 ob,
                                bool input_side) {
    constexpr u32 TB = tile_bytes_b<K, BOOK>;
    u64 local = input_side ? u64(ti / 8u) * (out_dim / 2u) + u64(ob) * 64u + (ti % 8u) * 8u
                           : u64(ob) * (in_dim / 2u) + u64(ti) * 8u;
    u32 side = *reinterpret_cast<const u32*>(base + 8u);
    if (side & PAGED) {
        u64 delta = *reinterpret_cast<const u64*>(base + TABLE + u64(m) * 8u);
        u64 addr = reinterpret_cast<u64>(base) + delta;
        return reinterpret_cast<const u8*>(addr) + local * TB;
    }
    u64 first = u64(m) * (in_dim / 16u) * (out_dim / 16u);
    return base + HEAD + (first + local) * TB;
}

// Word offsets and bit shift for q7x quad tiles.
template <u32 K4>
TESSERA_FN word_map map_word_q7x(u32 lane) {
    constexpr u32 ring = 64u * K4, tw = 2u * K4;
    u32 b0 = (K4 * (2u * lane + 1u) + ring - 20u) % ring;
    u32 i0 = b0 >> 5u;
    return {i0, (i0 + 1u == tw) ? 0u : (i0 + 1u), b0 & 31u};
}

// Stores one cooperatively loaded 64-tile q7x block into shared memory.
template <u32 K4>
TESSERA_FN void blk_store_q7x(const u32* reg, u32 tid, u32* smem) {
    if (tid < 32u * K4) {
        reinterpret_cast<uint4*>(smem)[tid] = make_uint4(reg[0], reg[1], reg[2], reg[3]);
    }
}

template <u32 K, u32 BOOK>
TESSERA_FN void blk_store_b(const u32* reg, u32 tid, u32* smem) {
    if constexpr (BOOK == BOOK_Q7X) blk_store_q7x<K>(reg, tid, smem);
    else blk_store_k2<K>(reg, tid, smem);
}

#if defined(TESSERA_CUDA)

// POPC-free SWAR 6-bit popcounts of four q7x hash bytes.
TESSERA_FN u32 swar3_counts(u32 x) {
    u32 w1 = __umulhi(x, PMUL1X_1), w2 = __umulhi(x, PMUL1X_2);
    u32 r = prmt(w1, w2, 0x5410u);
    u32 s = (r & 0x09090909u) + ((r >> 1u) & 0x09090909u) + ((r >> 2u) & 0x09090909u);
    return (s + (s >> 3u)) & 0x07070707u;
}

// POPC-based 6-bit popcounts into two f16x2 pairs.
TESSERA_FN void decode_q7x_popc(u32 x, u32& h01, u32& h23) {
    u32 w1 = __umulhi(x, PMUL1X_1), w2 = __umulhi(x, PMUL1X_2);
    u32 c0 = __popc(w1 & 0x3Fu), c1 = __popc(w1 & 0x3F00u);
    u32 c2 = __popc(w2 & 0x3Fu), c3 = __popc(w2 & 0x3F00u);
    h01 = (c0 + (c1 << 16u)) | 0x64006400u;
    h23 = (c2 + (c3 << 16u)) | 0x64006400u;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(h01), "r"(0x64036403u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(h23), "r"(0x64036403u));
}

// Decodes one shifted q7x state into two f16x2 pairs.
TESSERA_FN void decode_q7x_f16(u32 x, u32& h01, u32& h23) {
    u32 c = swar3_counts(x);
    h01 = prmt(c, 0x64646464u, 0x4140u);
    h23 = prmt(c, 0x64646464u, 0x4342u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(h01), "r"(0x64036403u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(h23), "r"(0x64036403u));
}

// Decodes one staged q7x tile into four f16x2 pairs.
template <u32 K4>
TESSERA_FN void decode_tile_q7x(const u32* tw, const word_map& wm, u32 frag[4]) {
    u32 a = tw[wm.i0], b = tw[wm.i1];
    u32 hi = shf_l(b, a, wm.sh);
#if defined(TESSERA_Q7X_POPC) ? TESSERA_Q7X_POPC : (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    decode_q7x_popc(hi & 0xFFFFF000u, frag[0], frag[2]);
#else
    decode_q7x_f16(hi & 0xFFFFF000u, frag[0], frag[2]);
#endif
    decode_q7x_f16((hi << K4) & 0xFFFFF000u, frag[1], frag[3]);
}

template <u32 K, u32 BOOK>
TESSERA_FN void decode_tile_b(const u32* tw, const word_map& wm, u32 frag[4]) {
    if constexpr (BOOK == BOOK_Q7X) decode_tile_q7x<K>(tw, wm, frag);
    else decode_tile_k2<K, BOOK>(tw, wm, frag);
}

// Loads one 64-tile q7x block cooperatively.
template <u32 K4, bool EVICT = false>
TESSERA_FN void blk_load_q7x(const u8* blk, u32 tid, bool aligned, u32* reg) {
    if (tid >= 32u * K4) return;
    const u8* p = blk + (tid << 4u);
    if (aligned) {
        ld_nc_v4<EVICT>(p, reg);
    } else {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) reg[i] = ld_nc_u32(p + (i << 2u));
    }
}

template <u32 K, u32 BOOK, bool EVICT = false>
TESSERA_FN void blk_load_b(const u8* blk, u32 tid, bool aligned, u32* reg) {
    if constexpr (BOOK == BOOK_Q7X) blk_load_q7x<K, EVICT>(blk, tid, aligned, reg);
    else blk_load_k2<K, EVICT>(blk, tid, aligned, reg);
}

template <u32 K, u32 BOOK, bool MX8 = false>
static __device__ __forceinline__ word_map book_map_b(u32 lane) {
    if constexpr (BOOK == BOOK_Q7X) return map_word_q7x<K>(lane);
    else return book_map<K, BOOK, MX8>(lane);
}

// Matrix e base pointer and width for any book.
static __device__ __forceinline__ const u8* expert_mat_b(const u8* w, u32 n, u32 k, u32 bits,
                                                         u32 book, u32 e, u32& ek) {
    if (bits == 0u) {
        const u8* row = w + MIX_TABLE + u64(e) * MIX_ROW;
        u32 raw = *reinterpret_cast<const u32*>(row + 8u);
        ek = (book == BOOK_Q7X) ? raw : (2u * raw);
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = bits;
    if (word(w, 8u) & PAGED) {
        return w + *reinterpret_cast<const u64*>(w + TABLE + u64(e) * 8u);
    }
    u64 tb = (book == BOOK_Q7X) ? u64(8u * bits) : u64(16u * bits);
    return w + HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * tb;
}

// L2 eviction policy for direct warp-register q7x loads.
TESSERA_FN u64 q7x_wpol(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u64 pol;
    if (keep_l2) {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    return pol;
#else
    (void)keep_l2;
    return 0ull;
#endif
}

// Loads one q7x u32 with L1 bypass and L2::256B.
TESSERA_FN u32 ld_q7x_u32(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out)
                 : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return ld_nc_u32(p);
#endif
}

template <u32 K4>
constexpr u32 q7x_reg_count = (K4 == 5u) ? 3u : 2u;

// Per-lane base pointer in a 64-tile q7x block.
template <u32 K4>
TESSERA_FN const u8* q7x_warp_ptr(const u8* blk, u32 j, u32 lane) {
    static_assert(K4 == 3u || K4 == 4u || K4 == 5u, "K4 must be 3, 4, or 5");
    if constexpr (K4 == 4u) {
        return blk + (j << 5u) + ((lane >> 3u) << 8u) + ((lane & 7u) << 2u);
    } else if constexpr (K4 == 3u) {
        u32 u_sub = lane / 6u, w = lane - u_sub * 6u;
        return blk + j * 24u + u_sub * 192u + (w << 2u);
    } else {
        u32 u_sub = lane / 10u, w = lane - u_sub * 10u;
        return blk + j * 40u + u_sub * 320u + (w << 2u);
    }
}

// Loads register part R of one q7x block.
template <u32 K4, u32 R>
TESSERA_FN u32 q7x_load_part(const u8* wg, u32 lane, u64 pol) {
    if constexpr (K4 == 4u) {
        (void)lane;
        return ld_q7x_u32(wg + R * 1024u, pol);
    } else if constexpr (K4 == 3u) {
        return (lane < 24u) ? ld_q7x_u32(wg + R * 768u, pol) : 0u;
    } else {
        constexpr u32 LIM = (R < 2u) ? 30u : 20u;
        return (lane < LIM) ? ld_q7x_u32(wg + R * 960u, pol) : 0u;
    }
}

// Loads all register parts of one q7x block.
template <u32 K4>
TESSERA_FN void q7x_load_blk(const u8* wg, u32 lane, u64 pol, u32 raw[]) {
    raw[0] = q7x_load_part<K4, 0u>(wg, lane, pol);
    raw[1] = q7x_load_part<K4, 1u>(wg, lane, pol);
    if constexpr (K4 == 5u) raw[2] = q7x_load_part<K4, 2u>(wg, lane, pol);
}

// Fetches shifted 32-bit q7x window from warp registers.
template <u32 K4>
TESSERA_FN u32 q7x_shfl_hi(const u32 raw[], u32 u, const word_map& wm) {
    if constexpr (K4 == 4u) {
        u32 reg = (u < 4u) ? raw[0] : raw[1];
        u32 base = (u & 3u) << 3u;
        u32 a = __shfl_sync(0xFFFFFFFFu, reg, base | wm.i0);
        u32 b = __shfl_sync(0xFFFFFFFFu, reg, base | wm.i1);
        return shf_l(b, a, wm.sh);
    } else if constexpr (K4 == 3u) {
        u32 reg = (u < 4u) ? raw[0] : raw[1];
        u32 base = (u & 3u) * 6u;
        u32 a = __shfl_sync(0xFFFFFFFFu, reg, base + wm.i0);
        u32 b = __shfl_sync(0xFFFFFFFFu, reg, base + wm.i1);
        return shf_l(b, a, wm.sh);
    } else {
        u32 reg = (u < 3u) ? raw[0] : ((u < 6u) ? raw[1] : raw[2]);
        u32 base = ((u < 3u) ? u : ((u < 6u) ? (u - 3u) : (u - 6u))) * 10u;
        u32 a = __shfl_sync(0xFFFFFFFFu, reg, base + wm.i0);
        u32 b = __shfl_sync(0xFFFFFFFFu, reg, base + wm.i1);
        return shf_l(b, a, wm.sh);
    }
}

// Decodes one warp-register q7x tile into four f16x2 pairs.
template <u32 K4>
TESSERA_FN void decode_tile_q7x_reg(const u32 raw[], u32 u, const word_map& wm, u32 frag[4]) {
    u32 hi = q7x_shfl_hi<K4>(raw, u, wm);
#if defined(TESSERA_Q7X_POPC) ? TESSERA_Q7X_POPC : (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    decode_q7x_popc(hi & 0xFFFFF000u, frag[0], frag[2]);
#else
    decode_q7x_f16(hi & 0xFFFFF000u, frag[0], frag[2]);
#endif
    decode_q7x_f16((hi << K4) & 0xFFFFF000u, frag[1], frag[3]);
}

// Direct warp-register q7x FP16 MMA with interleaved next-block prefetch.
template <u32 K4, u32 NT, bool COMPACT = false, bool PARTIAL = false, typename Acc>
TESSERA_FN void blk_mma_q7x_direct(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* xb, u32 xts,
                                   u32 lane, const word_map& wm, u32 raw[], Acc* acc,
                                   u32 active_ti = NT) {
    bool act = !COMPACT || (lane < 4u);
    auto step = [&](u32 u) {
        u32 fa[4];
        decode_tile_q7x_reg<K4>(raw, u, wm, fa);
        if (has_nxt) {
            if constexpr (K4 == 5u) {
                if (u == 2u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
                if (u == 5u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
                if (u == 7u) raw[2] = q7x_load_part<K4, 2u>(wg_nxt, lane, pol);
            } else {
                if (u == 3u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
                if (u == 7u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        if constexpr (COMPACT) {
            uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * 8u) : make_uint2(0u, 0u);
            u32 fb[2] = {b2.x, b2.y};
            mma_m16n8k16(acc[0], fa, fb);
        } else {
            sm70_btab_mma<NT>(fa, xb, xts, u * 64u, lane, acc);
        }
#else
        if constexpr (COMPACT) {
            (void)xts;
            (void)active_ti;
            uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * 8u) : make_uint2(0u, 0u);
            u32 fb[2] = {b2.x, b2.y};
            mma_m16n8k16(acc[0], fa, fb);
        } else {
            (void)act;
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                if (PARTIAL && ti >= active_ti) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * xts + u * 64u);
                u32 fb[2] = {b2.x, b2.y};
                mma_m16n8k16(acc[ti], fa, fb);
            }
        }
#endif
    };
    if constexpr (NT >= 16u) {
#pragma unroll 1
        for (u32 u = 0u; u < 8u; u++) step(u);
    } else {
TESSERA_SM70_U1
        for (u32 u = 0u; u < 8u; u++) step(u);
    }
}

// Streams nb direct warp-register q7x FP16 MMA blocks.
template <u32 K4, u32 NT, typename Acc>
TESSERA_FN void blk_stream_q7x(const u8*& wg, u64 sG, u32 c0, u32 nb, u32 blk_end, u64 pol,
                               const u32* btab, u32 xts, u32 lane, const word_map& wm, u32 raw[],
                               Acc* acc) {
    prim::block_sync();
    for (u32 g = 0u; g < nb; g++) {
        bool has_nxt = (c0 + g + 1u < blk_end);
        if (has_nxt) wg += sG;
        blk_mma_q7x_direct<K4, NT>(wg, has_nxt, pol, btab + g * 512u, xts, lane, wm, raw, acc);
    }
}

// Decodes one 64-tile q7x block into NT MMA tiles.
template <u32 K4, u32 NT, typename Acc>
TESSERA_FN void blk_mma_q7x(const u32* wtiles, const u32* xb, u32 xts, u32 j, const word_map& wm,
                            Acc* acc) {
    constexpr u32 TW = 2u * K4;
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        decode_tile_q7x<K4>(wtiles + (u * 8u + j) * TW, wm, fa);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        sm70_btab_mma<NT>(fa, xb, xts, u * 64u, threadIdx.x & 31u, acc);
#else
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * xts + u * 64u);
            u32 fb[2] = {b2.x, b2.y};
            mma_m16n8k16(acc[ti], fa, fb);
        }
#endif
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
template <u32 K, u32 BOOK>
TESSERA_FN void sm70_blk_mma1(
    const u32* wtiles, const u32* xb, u32 j, const word_map& wm, float acc[4]) {
    constexpr u32 TW = tile_words_b<K, BOOK>;
    u32 lane = threadIdx.x & 31u;
    Sm70Acc t;
    t.zero();
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4], qa[4], qb[2];
        decode_tile_b<K, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        sm70_prep_a(fa, qa, lane);
        sm70_btab_b(xb, u * 64u, lane, qb);
        t.mma_qp(qa, qb);
    }
    t.flush_add(acc, lane);
}

template <u32 K, u32 BOOK, u32 NT, u32 U_MAX, bool CHECK>
TESSERA_FN void sm70_blk_mma_batched(const u32* wtiles, const u32* xb, u32 xts, u32 j,
                                     u32 active_ti, const word_map& wm, float (*acc)[4]) {
    constexpr u32 TW = tile_words_b<K, BOOK>;
    u32 lane = threadIdx.x & 31u;
TESSERA_SM70_U1
    for (u32 u0 = 0u; u0 < U_MAX; u0 += 4u) {
        u32 qa[4][4];
#pragma unroll
        for (u32 du = 0u; du < 4u; du++) {
            u32 fa[4];
            decode_tile_b<K, BOOK>(wtiles + ((u0 + du) * 8u + j) * TW, wm, fa);
            sm70_prep_a(fa, qa[du], lane);
        }
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if constexpr (CHECK) { if (ti >= active_ti) break; }
            Sm70Acc t;
            t.zero();
#pragma unroll
            for (u32 du = 0u; du < 4u; du++) {
                u32 qb[2];
                sm70_btab_b(xb, ti * xts + (u0 + du) * 64u, lane, qb);
                t.mma_qp(qa[du], qb);
            }
            t.flush_add(acc[ti], lane);
        }
    }
}

template <u32 K, u32 BOOK, u32 NT>
TESSERA_FN void blk_mma_b(const u32* wtiles, const u32* xb, u32 xts, u32 j, const word_map& wm,
                          float (*acc)[4]) {
    if constexpr (NT == 1u) {
        (void)xts;
        sm70_blk_mma1<K, BOOK>(wtiles, xb, j, wm, acc[0]);
    } else {
        sm70_blk_mma_batched<K, BOOK, NT, 8u, false>(wtiles, xb, xts, j, NT, wm, acc);
    }
}
#endif

template <u32 K, u32 BOOK, u32 NT, typename Acc>
TESSERA_FN void blk_mma_b(const u32* wtiles, const u32* xb, u32 xts, u32 j, const word_map& wm,
                          Acc* acc) {
    if constexpr (BOOK == BOOK_Q7X) blk_mma_q7x<K, NT>(wtiles, xb, xts, j, wm, acc);
    else blk_mma_k2<K, BOOK, NT>(wtiles, xb, xts, j, wm, acc);
}

// Streams nb 64-tile blocks for any codebook.
template <u32 K, u32 BOOK, u32 NT, bool EVICT = false, typename Acc>
TESSERA_FN void blk_stream_b(const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j,
                             bool aligned, const word_map& wm, u32* nw, u32* wtiles, const u32* xb,
                             u32 xts, Acc* acc) {
    TESSERA_BLK_STREAM((blk_store_b<K, BOOK>(nw, tid, wtiles)),
                       (blk_load_b<K, BOOK, EVICT>(gb, tid, aligned, nw)),
                       (blk_mma_b<K, BOOK, NT>(wtiles, xb, xts, j, wm, acc)))
}

// Streams nb 64-tile blocks through double-buffered wtiles.
template <u32 K, u32 BOOK, u32 NT, u32 WW, bool EVICT = false, typename Acc>
TESSERA_FN void blk_stream_db_b(const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j,
                                bool aligned, const word_map& wm, u32* nw, u32 wtiles[2][WW],
                                u32& buf, const u32* xb, u32 xts, Acc* acc) {
    for (u32 g = 0u; g < nb; g++) {
        blk_store_b<K, BOOK>(nw, tid, wtiles[buf]);
        prim::block_sync();
        if (c0 + g + 1u < total) {
            gb += sG;
            blk_load_b<K, BOOK, EVICT>(gb, tid, aligned, nw);
        }
        blk_mma_b<K, BOOK, NT>(wtiles[buf], xb + g * 512u, xts, j, wm, acc);
        buf ^= 1u;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void by_q7x(u32 k4, A&&... a) {
    if (k4 == 3u) Run<3u, BOOK_Q7X>::run(static_cast<A&&>(a)...);
    else if (k4 == 4u) Run<4u, BOOK_Q7X>::run(static_cast<A&&>(a)...);
    else if (k4 == 5u) Run<5u, BOOK_Q7X>::run(static_cast<A&&>(a)...);
    else __trap();
}

#if TESSERA_TRELLIS_NATIVE_MX8

// Packs four 6-bit popcounts into E4M3 or E2M1 bytes.
template <bool E2M1 = false>
TESSERA_FN u32 pack_q7x_mx(u32 c) {
    u32 t = c | (c >> 4u);
    if constexpr (E2M1) return prmt(0x00283034u, 0x00141008u, prmt(t, 0u, 0x4420u));
    return prmt(0x00B8C0C4u, 0x00444038u, prmt(t, 0u, 0x4420u));
}

// Packs four 6-bit popcounts into four E4M3 bytes.
TESSERA_FN u32 pack_q7x_e4m3(u32 c) { return pack_q7x_mx<false>(c); }

// Decodes one shifted q7x state with POPC on sm_120+.
template <bool E2M1 = false>
TESSERA_FN u32 decode_q7x_mx_lo(u32 x0) {
#if defined(TESSERA_Q7X_POPC) ? TESSERA_Q7X_POPC : (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    u32 w1 = __umulhi(x0, PMUL1X_1), w2 = __umulhi(x0, PMUL1X_2);
    u32 c = __popc(w1 & 0x3Fu) | (__popc(w1 & 0x3F00u) << 8u) |
            (__popc(w2 & 0x3Fu) << 16u) | (__popc(w2 & 0x3F00u) << 24u);
    return pack_q7x_mx<E2M1>(c);
#else
    return pack_q7x_mx<E2M1>(swar3_counts(x0));
#endif
}

// Decodes one shifted q7x state into four E4M3 bytes.
TESSERA_FN u32 decode_q7x_e4m3x4(u32 x) { return pack_q7x_mx<false>(swar3_counts(x)); }

// Decodes one warp-register q7x tile into two MX8/E2M1 registers.
template <u32 K4, bool E2M1 = true>
TESSERA_FN void decode_tile_q7x_e4m3_reg(const u32 raw[], u32 u, const word_map& wm, u32& r_lo,
                                         u32& r_hi) {
    u32 hi = q7x_shfl_hi<K4>(raw, u, wm);
    r_lo = decode_q7x_mx_lo<E2M1>(hi & 0xFFFFF000u);
    r_hi = pack_q7x_mx<E2M1>(swar3_counts((hi << K4) & 0xFFFFF000u));
}

// Packs four 6-bit popcounts into low-16-bit E2M1 nibbles.
TESSERA_FN u32 pack_q7x_e2m1_n4(u32 c) {
    u32 t = c | (c >> 4u);
    u32 b = prmt(0x000A0C0Du, 0x00050402u, prmt(t, 0u, 0x4420u));
    return (b & 0xFu) | ((b >> 4u) & 0xF0u) | ((b >> 8u) & 0xF00u) | ((b >> 12u) & 0xF000u);
}

// Direct warp-register q7x MXFP4 MMA with interleaved next-block prefetch.
template <u32 K4, u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_mx4_q7x_direct(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                       u32 lane, const word_map& wm, u32 raw[], float acc[][4],
                                       u32 active_ti = NT_EFF) {
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u;
    u32 sb4[NQ];
    load_sb4_mx8<NT_EFF, PARTIAL>(btab, lane, sb4, active_ti);
    auto dec = [&](u32 u, u32& n_lo, u32& n_hi) {
        u32 hi = q7x_shfl_hi<K4>(raw, u, wm);
        n_lo = pack_q7x_e2m1_n4(swar3_counts(hi & 0xFFFFF000u));
        n_hi = pack_q7x_e2m1_n4(swar3_counts((hi << K4) & 0xFFFFF000u));
    };
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 u0 = p << 2u, l0, h0, l1, h1, l2, h2, l3, h3;
        dec(u0 + 0u, l0, h0);
        dec(u0 + 1u, l1, h1);
        dec(u0 + 2u, l2, h2);
        if (has_nxt && K4 == 5u && p == 0u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
        if (has_nxt && K4 == 5u && p == 1u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
        dec(u0 + 3u, l3, h3);
        if (has_nxt) {
            if constexpr (K4 == 5u) {
                if (p == 1u) raw[2] = q7x_load_part<K4, 2u>(wg_nxt, lane, pol);
            } else {
                if (p == 0u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
                if (p == 1u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
            }
        }
        u32 fa[4] = { l0 | (l1 << 16u), h0 | (h1 << 16u), l2 | (l3 << 16u), h2 | (h3 << 16u) };
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT_EFF || (PARTIAL && ti >= active_ti)) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mxf4_k64_bt(acc[ti], fa, fb, 0x7F7F7F7Fu, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

template <u32 K4>
TESSERA_FN void q7x_prefetch_p4(const u8* wg_nxt, u32 lane, u64 pol, u32 p, u32 raw[]) {
    if constexpr (K4 == 5u) {
        if (p == 1u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
        if (p == 2u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
        if (p == 3u) raw[2] = q7x_load_part<K4, 2u>(wg_nxt, lane, pol);
    } else {
        if (p == 1u) raw[0] = q7x_load_part<K4, 0u>(wg_nxt, lane, pol);
        if (p == 3u) raw[1] = q7x_load_part<K4, 1u>(wg_nxt, lane, pol);
    }
}

// Direct warp-register q7x INT8 MMA with interleaved next-block prefetch.
template <u32 K4, u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_s8_q7x_direct(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                      u32 lane, const word_map& wm, u32 raw[], float acc[][4],
                                      u32 active_ti = NT_EFF) {
    u32 t = lane & 3u;
    auto dec = [&](u32 u, u32& r_lo, u32& r_hi) {
        u32 hi = q7x_shfl_hi<K4>(raw, u, wm);
        r_lo = (swar3_counts(hi & 0xFFFFF000u) + 0x7D7D7D7Du) ^ 0x80808080u;
        r_hi = (swar3_counts((hi << K4) & 0xFFFFF000u) + 0x7D7D7D7Du) ^ 0x80808080u;
    };
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 u0 = p << 1u, fa[4];
        dec(u0, fa[0], fa[1]);
        dec(u0 + 1u, fa[2], fa[3]);
        if (has_nxt) q7x_prefetch_p4<K4>(wg_nxt, lane, pol, p, raw);
#pragma unroll
        for (u32 ti = 0u; ti < NT_EFF; ti++) {
            if (PARTIAL && ti >= active_ti) continue;
            const u32* tile = btab + ti * MX8_TILE;
            uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y};
            int id[4] = {0, 0, 0, 0};
            mma_s8_k32(id, fa, fb);
            u32 sp = (tile + 256u)[p * 4u + t];
            float sc0 = __uint_as_float((sp & 0xFFFFu) << 16u);
            float sc1 = __uint_as_float(sp & 0xFFFF0000u);
            acc[ti][0] += float(id[0]) * sc0; acc[ti][1] += float(id[1]) * sc1;
            acc[ti][2] += float(id[2]) * sc0; acc[ti][3] += float(id[3]) * sc1;
        }
    }
}

// Direct warp-register q7x MXFP8/E2M1xE4M3 MMA with interleaved next-block prefetch.
template <u32 K4, u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_mx8_q7x_direct(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                       u32 lane, const word_map& wm, u32 raw[], float acc[][4],
                                       u32 active_ti = NT_EFF) {
#if defined(TESSERA_Q7X_E2M1)
    constexpr bool E2M1 = (TESSERA_Q7X_E2M1 != 0);
#else
    constexpr bool E2M1 = true;
#endif
    constexpr u32 NQ = (NT_EFF + 3u) >> 2u;
    u32 sb4[NQ];
    load_sb4_mx8<NT_EFF, PARTIAL>(btab, lane, sb4, active_ti);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 u0 = p << 1u, u1 = u0 + 1u, fa[4];
        decode_tile_q7x_e4m3_reg<K4, E2M1>(raw, u0, wm, fa[0], fa[1]);
        decode_tile_q7x_e4m3_reg<K4, E2M1>(raw, u1, wm, fa[2], fa[3]);
        if (has_nxt) q7x_prefetch_p4<K4>(wg_nxt, lane, pol, p, raw);
#pragma unroll
        for (u32 q = 0u; q < NQ; q++) {
#pragma unroll
            for (u32 t_i = 0u; t_i < 4u; t_i++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT_EFF || (PARTIAL && ti >= active_ti)) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                if constexpr (E2M1) mma_mx8_e2m1_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
                else mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

// Dispatches direct warp-register q7x MXFP8/MXFP4/INT8 MMA.
template <u32 K4, u32 NT_EFF, bool PARTIAL = false>
TESSERA_FN void blk_mma_q7x_direct_act(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab,
                                       u32 lane, const word_map& wm, u32 raw[], float acc[][4],
                                       u32 active_ti = NT_EFF) {
#if defined(PF_Q7X_ACT) && PF_Q7X_ACT == 1
    blk_mma_mx4_q7x_direct<K4, NT_EFF, PARTIAL>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc, active_ti);
#elif defined(PF_Q7X_ACT) && PF_Q7X_ACT == 2
    blk_mma_s8_q7x_direct<K4, NT_EFF, PARTIAL>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc, active_ti);
#else
    blk_mma_mx8_q7x_direct<K4, NT_EFF, PARTIAL>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc, active_ti);
#endif
}

// Dispatches direct warp-register q7x MXFP8 MMA.
template <u32 K4, u32 NT, bool PADDED_TI = false>
TESSERA_FN void run_mma_q7x_mx8(const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane,
                                const word_map& wm, u32 active_ti, u32 raw[], float acc[NT][4]) {
    if constexpr (PADDED_TI && (NT == 2u || NT == 4u || NT == 8u || NT == 16u)) {
        constexpr u32 S = (NT >= 8u) ? (NT >> 2u) : 1u;
        if (active_ti <= S) blk_mma_q7x_direct_act<K4, S>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
        else if constexpr (NT == 2u) blk_mma_q7x_direct_act<K4, 2u>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
        else if (active_ti <= 2u * S) blk_mma_q7x_direct_act<K4, 2u * S>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
        else if (active_ti <= 3u * S) blk_mma_q7x_direct_act<K4, 3u * S>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
        else blk_mma_q7x_direct_act<K4, NT>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
    } else if (active_ti < NT) {
        blk_mma_q7x_direct_act<K4, NT, true>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc, active_ti);
    } else {
        blk_mma_q7x_direct_act<K4, NT, false>(wg_nxt, has_nxt, pol, btab, lane, wm, raw, acc);
    }
}

#if defined(TESSERA_CAP_MATMUL)
// Direct warp-register K-loop for q7x MXFP8 with zero wtiles SMEM.
template <u32 K4, u32 NT, typename LoadX, typename PreMma>
TESSERA_FN void kloop_q7x_mx8(const u8* gb, u64 sG, u32 blk_per, u32 active_ti, u32 j, u32 lane,
                              bool keep_l2, u32 btab[2][NT * MX8_TILE], float acc[NT][4],
                              LoadX load_x, PreMma&& pre) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    const u8* wg = q7x_warp_ptr<K4>(gb, j, lane);
    word_map wm = map_word_q7x<K4>(lane);
    u64 pol = q7x_wpol(keep_l2);
    load_x(btab[0], 0u);
    matmul::cp_commit();
    u32 raw[q7x_reg_count<K4>];
    q7x_load_blk<K4>(wg, lane, pol, raw);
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
        run_mma_q7x_mx8<K4, NT>(wg, has_nxt, pol, btab[bst], lane, wm, active_ti, raw, acc);
    }
}
#endif

// Decodes one staged q7x tile into two MX8/E2M1 registers.
template <u32 K4, bool E2M1 = false>
TESSERA_FN void decode_tile_q7x_e4m3(const u32* tw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 hi = shf_l(tw[wm.i1], tw[wm.i0], wm.sh);
    r_lo = decode_q7x_mx_lo<E2M1>(hi & 0xFFFFF000u);
    r_hi = pack_q7x_mx<E2M1>(swar3_counts((hi << K4) & 0xFFFFF000u));
}

// Decodes one q7x tile into low-16-bit E2M1 nibbles.
template <u32 K4>
TESSERA_FN void decode_tile_q7x_e2m1_n4(const u32* tw, const word_map& wm, u32& n_lo, u32& n_hi) {
    u32 hi = shf_l(tw[wm.i1], tw[wm.i0], wm.sh);
    n_lo = pack_q7x_e2m1_n4(swar3_counts(hi & 0xFFFFF000u));
    n_hi = pack_q7x_e2m1_n4(swar3_counts((hi << K4) & 0xFFFFF000u));
}

// Decodes one q7x tile into two signed INT8 registers.
template <u32 K4>
TESSERA_FN void decode_tile_q7x_s8(const u32* tw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 hi = shf_l(tw[wm.i1], tw[wm.i0], wm.sh);
    r_lo = (swar3_counts(hi & 0xFFFFF000u) + 0x7D7D7D7Du) ^ 0x80808080u;
    r_hi = (swar3_counts((hi << K4) & 0xFFFFF000u) + 0x7D7D7D7Du) ^ 0x80808080u;
}

// Decodes one 64-tile q7x block with MXFP4 MMA.
template <u32 K4, u32 NT, bool PARTIAL = false>
TESSERA_FN void blk_mma_mx4_q7x(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                                const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    constexpr u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
    u32 sb4[NQ];
    load_sb4_mx8<NT, PARTIAL>(btab, lane, sb4, active_ti);
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 u0 = p << 2u, l0, h0, l1, h1, l2, h2, l3, h3;
        decode_tile_q7x_e2m1_n4<K4>(wtiles + ((u0 + 0u) * 8u + j) * TW, wm, l0, h0);
        decode_tile_q7x_e2m1_n4<K4>(wtiles + ((u0 + 1u) * 8u + j) * TW, wm, l1, h1);
        decode_tile_q7x_e2m1_n4<K4>(wtiles + ((u0 + 2u) * 8u + j) * TW, wm, l2, h2);
        decode_tile_q7x_e2m1_n4<K4>(wtiles + ((u0 + 3u) * 8u + j) * TW, wm, l3, h3);
        u32 fa[4] = { l0 | (l1 << 16u), h0 | (h1 << 16u), l2 | (l3 << 16u), h2 | (h3 << 16u) };
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT || (PARTIAL && ti >= active_ti)) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mxf4_k64_bt(acc[ti], fa, fb, 0x7F7F7F7Fu, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

// Decodes one 64-tile q7x block with INT8 MMA.
template <u32 K4, u32 NT, bool PARTIAL = false>
TESSERA_FN void blk_mma_s8_q7x(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                               const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    constexpr u32 TW = 2u * K4;
    u32 t = lane & 3u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 u0 = p << 1u, fa[4];
        decode_tile_q7x_s8<K4>(wtiles + (u0 * 8u + j) * TW, wm, fa[0], fa[1]);
        decode_tile_q7x_s8<K4>(wtiles + ((u0 + 1u) * 8u + j) * TW, wm, fa[2], fa[3]);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (PARTIAL && ti >= active_ti) continue;
            const u32* tile = btab + ti * MX8_TILE;
            uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y};
            int id[4] = {0, 0, 0, 0};
            mma_s8_k32(id, fa, fb);
            u32 sp = (tile + 256u)[p * 4u + t];
            float sc0 = __uint_as_float((sp & 0xFFFFu) << 16u);
            float sc1 = __uint_as_float(sp & 0xFFFF0000u);
            acc[ti][0] += float(id[0]) * sc0; acc[ti][1] += float(id[1]) * sc1;
            acc[ti][2] += float(id[2]) * sc0; acc[ti][3] += float(id[3]) * sc1;
        }
    }
}

// Runs one interleaved q7x unpack stage during pipelined MMA.
template <u32 K4, bool E2M1, u32 NT>
TESSERA_FN void q7x_pipe_step(u32 step, const u32* tw0, const u32* tw1, const word_map& wm,
                              u32& hi0, u32& hi1, u32 fa_n[4]) {
    if (step == 0u) hi0 = shf_l(tw0[wm.i1], tw0[wm.i0], wm.sh);
    if (step == 1u) fa_n[0] = decode_q7x_mx_lo<E2M1>(hi0 & 0xFFFFF000u);
    if (step == 2u) {
        fa_n[1] = pack_q7x_mx<E2M1>(swar3_counts((hi0 << K4) & 0xFFFFF000u));
        hi1 = shf_l(tw1[wm.i1], tw1[wm.i0], wm.sh);
    }
    if (step == 3u) {
        fa_n[2] = decode_q7x_mx_lo<E2M1>(hi1 & 0xFFFFF000u);
        if constexpr (NT == 4u)
            fa_n[3] = pack_q7x_mx<E2M1>(swar3_counts((hi1 << K4) & 0xFFFFF000u));
    }
    if constexpr (NT > 4u) {
        if (step == 4u) fa_n[3] = pack_q7x_mx<E2M1>(swar3_counts((hi1 << K4) & 0xFFFFF000u));
    }
}

// Decodes one 64-tile q7x block with MXFP8/E2M1xE4M3 MMA.
template <u32 K4, u32 NT, bool PARTIAL = false, bool PIPE_W = false>
TESSERA_FN void blk_mma_mx8_q7x(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                                const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
#if defined(TESSERA_Q7X_E2M1)
    constexpr bool E2M1 = (TESSERA_Q7X_E2M1 != 0);
#else
    constexpr bool E2M1 = true;
#endif
    constexpr u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
    constexpr bool DO_PIPE = PIPE_W && !PARTIAL && NT >= 4u;
    u32 sb4[NQ], fa[4];
    load_sb4_mx8<NT, PARTIAL>(btab, lane, sb4, active_ti);
    if constexpr (DO_PIPE) {
        decode_tile_q7x_e4m3<K4, E2M1>(wtiles + j * TW, wm, fa[0], fa[1]);
        decode_tile_q7x_e4m3<K4, E2M1>(wtiles + (8u + j) * TW, wm, fa[2], fa[3]);
    }
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa_n[4], hi0 = 0u, hi1 = 0u, step = 0u;
        const u32* tw_next = wtiles + (((p + 1u) << 1u) * 8u + j) * TW;
        if constexpr (!DO_PIPE) {
            u32 u0 = p << 1u;
            decode_tile_q7x_e4m3<K4, E2M1>(wtiles + (u0 * 8u + j) * TW, wm, fa[0], fa[1]);
            decode_tile_q7x_e4m3<K4, E2M1>(wtiles + ((u0 + 1u) * 8u + j) * TW, wm, fa[2], fa[3]);
        }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT || (PARTIAL && ti >= active_ti)) continue;
                uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * MX8_TILE + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                if constexpr (E2M1) mma_mx8_e2m1_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
                else mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
                if constexpr (DO_PIPE) {
                    if (p < 3u) q7x_pipe_step<K4, E2M1, NT>(step, tw_next, tw_next + 8u * TW, wm, hi0, hi1, fa_n);
                    step++;
                }
            }
        }
        if constexpr (DO_PIPE) {
            if (p < 3u) { fa[0] = fa_n[0]; fa[1] = fa_n[1]; fa[2] = fa_n[2]; fa[3] = fa_n[3]; }
        }
    }
}

template <u32 K, u32 BOOK, u32 NT, bool PARTIAL = false, bool PIPE_W = false>
TESSERA_FN void blk_mma_mx8_b(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                              const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    if constexpr (BOOK == BOOK_Q7X) {
#if defined(PF_Q7X_ACT) && PF_Q7X_ACT == 1
        blk_mma_mx4_q7x<K, NT, PARTIAL>(wtiles, btab, j, lane, wm, acc, active_ti);
#elif defined(PF_Q7X_ACT) && PF_Q7X_ACT == 2
        blk_mma_s8_q7x<K, NT, PARTIAL>(wtiles, btab, j, lane, wm, acc, active_ti);
#else
        blk_mma_mx8_q7x<K, NT, PARTIAL, PIPE_W>(wtiles, btab, j, lane, wm, acc, active_ti);
#endif
    } else if constexpr ((K % 2u) == 0u) {
        blk_mma_mx8<K / 2u, BOOK, NT, PARTIAL, false, PIPE_W>(wtiles, btab, j, lane, wm, acc,
                                                              active_ti);
    } else if constexpr (BOOK == BOOK_PMUL1X_F16 || e4m3_pair(BOOK)) {
        blk_mma_mx8_k2<K, BOOK, NT, PARTIAL, PIPE_W>(wtiles, btab, j, lane, wm, acc, active_ti);
    }
}

#endif

#if defined(TESSERA_CAP_MATMUL)
// Direct warp-register q7x prefill K-loop.
template <u32 K4, u32 NT, u32 BS, bool MX8, u32 BW, typename LoadX, typename PreMma>
TESSERA_FN void kloop_q7x_pre(const u8* gb, u64 sG, u32 blk_per, u32 active_ti, u32 j, u32 lane,
                              const word_map& wm, u32 btab[BS][BW], float acc[NT][4],
                              LoadX load_x, PreMma&& pre) {
    const u8* wg = q7x_warp_ptr<K4>(gb, j, lane);
    u64 w_pol = q7x_wpol(false);
    u32 raw[q7x_reg_count<K4>];
    q7x_load_blk<K4>(wg, lane, w_pol, raw);
    if constexpr (BS == 2u) { load_x(btab[0], 0u); matmul::cp_commit(); }
    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 bst = (BS == 2u) ? (c0 & 1u) : 0u;
        bool has_nxt = (c0 + 1u < blk_per);
        if constexpr (BS == 1u) { load_x(btab[0], c0); matmul::cp_commit(); }
        matmul::cp_wait0();
        prim::block_sync();
        if (has_nxt) { wg += sG; if constexpr (BS == 2u) { load_x(btab[bst ^ 1u], c0 + 1u); matmul::cp_commit(); } }
        pre(c0, acc);
        if constexpr (MX8) {
#if TESSERA_TRELLIS_NATIVE_MX8
            run_mma_q7x_mx8<K4, NT>(wg, has_nxt, w_pol, btab[bst], lane, wm, active_ti, raw, acc);
#endif
        } else {
            const u32* xb = btab[bst] + (lane << 1u);
            if (NT >= 2u && active_ti < NT) blk_mma_q7x_direct<K4, NT, false, true>(wg, has_nxt, w_pol, xb, 512u, lane, wm, raw, acc, active_ti);
            else blk_mma_q7x_direct<K4, NT>(wg, has_nxt, w_pol, xb, 512u, lane, wm, raw, acc);
        }
        if constexpr (BS == 1u) { if (has_nxt) prim::block_sync(); }
    }
}
#endif

#endif  // TESSERA_CUDA

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_Q7X_H
