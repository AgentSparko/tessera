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

// Packs four 6-bit popcounts into four E4M3 bytes.
TESSERA_FN u32 pack_q7x_e4m3(u32 c) {
    u32 t = c | (c >> 4u);
    return prmt(0x00B8C0C4u, 0x00444038u, prmt(t, 0u, 0x4420u));
}

// Decodes one shifted q7x state into four E4M3 bytes.
TESSERA_FN u32 decode_q7x_e4m3x4(u32 x) {
    return pack_q7x_e4m3(swar3_counts(x));
}

// Decodes one staged q7x tile into two E4M3x4 registers.
template <u32 K4>
TESSERA_FN void decode_tile_q7x_e4m3(const u32* tw, const word_map& wm, u32& r_lo, u32& r_hi) {
    u32 a = tw[wm.i0], b = tw[wm.i1];
    u32 hi = shf_l(b, a, wm.sh);
#if defined(TESSERA_Q7X_POPC) ? TESSERA_Q7X_POPC : (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    u32 x0 = hi & 0xFFFFF000u;
    u32 w1 = __umulhi(x0, PMUL1X_1), w2 = __umulhi(x0, PMUL1X_2);
    u32 c = __popc(w1 & 0x3Fu) | (__popc(w1 & 0x3F00u) << 8u) |
            (__popc(w2 & 0x3Fu) << 16u) | (__popc(w2 & 0x3F00u) << 24u);
    r_lo = pack_q7x_e4m3(c);
#else
    r_lo = decode_q7x_e4m3x4(hi & 0xFFFFF000u);
#endif
    r_hi = decode_q7x_e4m3x4((hi << K4) & 0xFFFFF000u);
}

// Decodes one 64-tile q7x block with MXFP8 MMA.
template <u32 K4, u32 NT, bool PARTIAL = false>
TESSERA_FN void blk_mma_mx8_q7x(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                                const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    constexpr u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
    u32 sb4[NQ];
    load_sb4_mx8<NT, PARTIAL>(btab, lane, sb4, active_ti);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 u0 = p << 1u, u1 = u0 + 1u, fa[4];
        decode_tile_q7x_e4m3<K4>(wtiles + (u0 * 8u + j) * TW, wm, fa[0], fa[1]);
        decode_tile_q7x_e4m3<K4>(wtiles + (u1 * 8u + j) * TW, wm, fa[2], fa[3]);
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                u32 ti = (q << 2u) + t_i;
                if (ti >= NT || (PARTIAL && ti >= active_ti)) continue;
                const u32* tile = btab + ti * MX8_TILE;
                uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
                u32 fb[2] = {b2.x, b2.y};
                mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
            }
        }
    }
}

template <u32 K, u32 BOOK, u32 NT, bool PARTIAL = false, bool PIPE_W = false>
TESSERA_FN void blk_mma_mx8_b(const u32* wtiles, const u32* btab, u32 j, u32 lane,
                              const word_map& wm, float acc[NT][4], u32 active_ti = NT) {
    if constexpr (BOOK == BOOK_Q7X) {
        blk_mma_mx8_q7x<K, NT, PARTIAL>(wtiles, btab, j, lane, wm, acc, active_ti);
    } else if constexpr ((K % 2u) == 0u) {
        blk_mma_mx8<K / 2u, BOOK, NT, PARTIAL, false, PIPE_W>(wtiles, btab, j, lane, wm, acc,
                                                              active_ti);
    } else if constexpr (BOOK == BOOK_PMUL1X_F16 || e4m3_pair(BOOK)) {
        blk_mma_mx8_k2<K, BOOK, NT, PARTIAL, PIPE_W>(wtiles, btab, j, lane, wm, acc, active_ti);
    }
}

#endif

#endif  // TESSERA_CUDA

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_Q7X_H
