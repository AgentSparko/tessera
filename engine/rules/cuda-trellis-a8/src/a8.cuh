#pragma once
// Prefill smem and entry names, int8 or 16-bit.
#if defined(DTR_A8)
#define DTR_PK2_SM(NT) a8::smem<NT, PRE_ONLY_K2, DTR_A8 == 1>
#define DTR_PMUL_N2(K2) dtr_pre_pmul_i8_k##K2
#else
#define DTR_A8 0
#define DTR_PK2_SM(NT) dtr_pre_smem<NT, DTR_PK2_W, DTR_PK2_SPLIT>
#define DTR_PMUL_N2(K2) dtr_pre_pmul_k##K2
#endif
#if defined(TESSERA_CUDA)
namespace a8 {
using namespace tessera;
constexpr u32 TILE = 256u;
constexpr float W_SCALE = 4.0f * trellis::MUL1_SCALE;

// Int8 weights of one state, ties toward zero.
static __device__ __forceinline__ void pair(u32 w, int& q0, int& q1) {
    u32 x1 = w * trellis::PMUL1X_1, x2 = w * trellis::PMUL1X_2;
    u32 b0 = trellis::prmt(x1, x2, 0x7610u), b1 = trellis::prmt(x1, x2, 0x5432u);
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(q0) : "r"(b0), "r"(0x01010101u), "r"(0xFFFFFE03u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(q1) : "r"(b1), "r"(0x01010101u), "r"(0xFFFFFE03u));
    q0 = (q0 - (q0 >> 31)) >> 2; q1 = (q1 - (q1 >> 31)) >> 2;
}

// Packs the low bytes of four codes, low first.
static __device__ __forceinline__ u32 pack4(int v0, int v1, int v2, int v3) {
    u32 lo = trellis::prmt(u32(v0), u32(v1), 0x0040u), hi = trellis::prmt(u32(v2), u32(v3), 0x0040u);
    return trellis::prmt(lo, hi, 0x5410u);
}

// Decodes one tile to int8 A words, two rows.
template <u32 K2>
static __device__ __forceinline__ void tile(const u32* tw, const trellis::word_map& wm, u32& lo8, u32& hi8) {
    u32 a = tw[wm.i0], b = tw[wm.i1];
    u32 hi = trellis::shf_l(b, a, (K2 == 8u) ? 20u : wm.sh), lo = (K2 == 8u) ? 0u : (b << wm.sh);
    auto st = [&](u32 n) {
        if constexpr (K2 == 8u) {
            return (n == 0u) ? (hi >> 12u) : (n == 8u) ? ((hi >> 4u) & 0xFFFFFu)
                 : (n == 16u) ? ((b >> 8u) & 0xFFFFFu) : (b & 0xFFFFFu);
        }
        return trellis::word_at<12u>(hi, lo, n);
    };
    int q[8];
    pair(st(0u), q[0], q[1]);
    pair(st(K2), q[2], q[3]);
    pair(st(2u * K2), q[4], q[5]);
    pair(st(3u * K2), q[6], q[7]);
    lo8 = pack4(q[0], q[1], q[2], q[3]);
    hi8 = pack4(q[4], q[5], q[6], q[7]);
}

template <bool UNSIGNED_A = false>
static __device__ __forceinline__ void mma(int d[4], const u32 a[4], uint2 b) {
    tessera::trellis::mma_i8_m16n8k32<UNSIGNED_A>(d, a, b);
}

// Staged-B codebook policy for PMUL1X int8 weights.
template <u32 K2>
struct Pmul1xBook {
    static constexpr bool UNSIGNED_A = false;
    static constexpr u32 TILE_WORDS = 4u * K2;
    static constexpr float SCALE = W_SCALE;

    static __device__ __forceinline__ void decode_pair(
        const u32* tw, const trellis::word_map& wm, u32& lo8, u32& hi8) {
        tile<K2>(tw, wm, lo8, hi8);
    }
};

// One block's int8 sums, decoding ahead by one k32 slice.
template <typename Book, u32 NT, bool CHECK = true>
static __device__ __forceinline__ void stream_book(const u32* wt, const u32* xb, u32 j, u32 active_ti,
                                                   const trellis::word_map& wm, int ia[NT][4]) {
    constexpr u32 TW = Book::TILE_WORDS;
    u32 fa[4], fn[4];
    Book::decode_pair(wt + j * TW, wm, fa[0], fa[1]);
    Book::decode_pair(wt + (8u + j) * TW, wm, fa[2], fa[3]);
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (!CHECK || ti < active_ti) {
                mma<Book::UNSIGNED_A>(ia[ti], fa, *reinterpret_cast<const uint2*>(xb + ti * TILE + (kk << 6u)));
            }
            if (kk < 3u && ti == 0u) Book::decode_pair(wt + (((kk + 1u) << 4u) + j) * TW, wm, fn[0], fn[1]);
            if (kk < 3u && ti == NT / 2u) Book::decode_pair(wt + (((kk + 1u) << 4u) + 8u + j) * TW, wm, fn[2], fn[3]);
        }
        if (kk < 3u) { fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3]; }
    }
}

template <u32 K2, u32 NT, bool CHECK = true>
static __device__ __forceinline__ void stream(const u32* wt, const u32* xb, u32 j, u32 active_ti,
                                              const trellis::word_map& wm, int ia[NT][4]) {
    stream_book<Pmul1xBook<K2>, NT, CHECK>(wt, xb, j, active_ti, wm, ia);
}

// A words of one 128-input block for warp `j`.
template <typename Book>
static __device__ __forceinline__ void decode_book(const u32* wtiles, u32 j, const trellis::word_map& wm, u32 fa[4][4]) {
    constexpr u32 TW = Book::TILE_WORDS;
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
        Book::decode_pair(wtiles + ((kk << 4u) + j) * TW, wm, fa[kk][0], fa[kk][1]);
        Book::decode_pair(wtiles + ((kk << 4u) + 8u + j) * TW, wm, fa[kk][2], fa[kk][3]);
    }
}

template <u32 K2>
static __device__ __forceinline__ void decode(const u32* wtiles, u32 j, const trellis::word_map& wm, u32 fa[4][4]) {
    decode_book<Pmul1xBook<K2>>(wtiles, j, wm, fa);
}

// Adds scaled int8 sums, `CHUNK` tiles at a time.
template <u32 NT, u32 CHUNK = 4u, bool CHECK = true, bool UNSIGNED_A = false>
static __device__ __forceinline__ void mma_scaled(const u32 fa[4][4], const u32* btab, const float* sx, u32 lane,
                                                  u32 active_ti, float acc[NT][4]) {
    const u32* xb = btab + (lane << 1u);
    constexpr u32 CH = NT < CHUNK ? NT : CHUNK;
#pragma unroll
    for (u32 t0 = 0u; t0 < NT; t0 += CH) {
        if (CHECK && t0 >= active_ti) break;
        int t[CH][4] = {};
#pragma unroll
        for (u32 kk = 0u; kk < 4u; kk++) {
#pragma unroll
            for (u32 c = 0u; c < CH; c++) {
                if (!CHECK || t0 + c < active_ti) mma<UNSIGNED_A>(t[c], fa[kk], *reinterpret_cast<const uint2*>(xb + (t0 + c) * TILE + (kk << 6u)));
            }
        }
#pragma unroll
        for (u32 c = 0u; c < CH; c++) {
            if (CHECK && t0 + c >= active_ti) break;
            float2 s = *reinterpret_cast<const float2*>(sx + ((t0 + c) << 3u) + ((lane & 3u) << 1u));
            acc[t0 + c][0] += float(t[c][0]) * s.x; acc[t0 + c][1] += float(t[c][1]) * s.y;
            acc[t0 + c][2] += float(t[c][2]) * s.x; acc[t0 + c][3] += float(t[c][3]) * s.y;
        }
    }
}

// One staged block. `STREAM` holds NT more int sums.
template <typename Book, u32 NT, bool STREAM = (NT <= 8u), u32 CHUNK = 4u, bool CHECK = true>
static __device__ __forceinline__ void block_book(const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
                                                  const trellis::word_map& wm, float acc[NT][4]) {
    const float* sx = reinterpret_cast<const float*>(btab + NT * TILE);
    if constexpr (STREAM) {
        int t[NT][4] = {};
        stream_book<Book, NT, CHECK>(wtiles, btab + (lane << 1u), j, active_ti, wm, t);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (CHECK && ti >= active_ti) break;
            float2 s = *reinterpret_cast<const float2*>(sx + (ti << 3u) + ((lane & 3u) << 1u));
            acc[ti][0] += float(t[ti][0]) * s.x; acc[ti][1] += float(t[ti][1]) * s.y;
            acc[ti][2] += float(t[ti][2]) * s.x; acc[ti][3] += float(t[ti][3]) * s.y;
        }
    } else {
        u32 fa[4][4];
        decode_book<Book>(wtiles, j, wm, fa);
        mma_scaled<NT, CHUNK, CHECK, Book::UNSIGNED_A>(fa, btab, sx, lane, active_ti, acc);
    }
}

template <u32 K2, u32 NT, bool STREAM = (NT <= 8u), u32 CHUNK = 4u, bool CHECK = true>
static __device__ __forceinline__ void block(const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
                                             const trellis::word_map& wm, float acc[NT][4]) {
    block_book<Pmul1xBook<K2>, NT, STREAM, CHUNK, CHECK>(wtiles, btab, j, lane, active_ti, wm, acc);
}

static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v = fmaxf(v, trellis::shfl_xor(v, static_cast<int>(o)));
    return v;
}

static __device__ __forceinline__ u32 q2(float a, float b, float s) {
    int qa = trellis::clamp127(a * s);
    int qb = trellis::clamp127(b * s);
    return (u32(qa) & 0xFFu) | ((u32(qb) & 0xFFu) << 8u);
}

// Quantizes one warp-held row into a tile row.
static __device__ __forceinline__ float store_row(u32* tile, u32 row, u32 lane, const float v[4], float amax) {
    float s = amax > 0.0f ? 127.0f / amax : 0.0f;
    u32 q = lane & 3u, c = (q & 1u) << 1u, w = ((((lane >> 3u) << 5u) + (row << 2u) + c) << 1u) + ((lane >> 2u) & 1u);
    u16* t16 = reinterpret_cast<u16*>(tile);
    t16[(w << 1u) + (q >> 1u)] = u16(q2(v[0], v[1], s));
    t16[((w + 2u) << 1u) + (q >> 1u)] = u16(q2(v[2], v[3], s));
    return amax / 127.0f;
}

static __device__ __forceinline__ float abs_max4(const float v[4]) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

static __device__ __forceinline__ float row_max(const float v[4]) {
    return warp_max(abs_max4(v));
}

static __device__ __forceinline__ void store_v4(uint4* dst, uint4 val) {
#if defined(A8_PREP_STREAM) && A8_PREP_STREAM
    trellis::store_cs_v4(dst, val);
#else
    *dst = val;
#endif
}

// Quantizes one row with its own block scale.
static __device__ __forceinline__ void quant_row(u32* tile, float* sxs, u32 j, u32 lane, const float v[4]) {
    float s = store_row(tile, j, lane, v, row_max(v));
    if (lane == 0u) sxs[j] = s;
}

// Writes G shared tiles, 64 threads each.
template <u32 G>
static __device__ __forceinline__ void store_tiles(const u32* tile, u32* dst_s, u64 blk, u32 sub, u32 tid) {
    u32 b = tid >> 6u, idx = tid & 63u;
    if (b < G) {
        uint4* dst = reinterpret_cast<uint4*>(dst_s + (blk + b) * 2048u + (sub << 8u));
        store_v4(dst + idx, reinterpret_cast<const uint4*>(tile + b * TILE)[idx]);
    }
}

// Writes G block-scaled tiles and their scales.
template <u32 G>
static __device__ __forceinline__ void flush_block(const u32* tile, const float* sxs, u32* dst_s, float* sx_s,
                                                   u64 blk, u32 c0, u32 mpad, u32 r0, u32 sub, u32 tid) {
    store_tiles<G>(tile, dst_s, blk, sub, tid);
    if (tid < 2u * G) {
        u32 sb = tid >> 1u, half = tid & 1u;
        reinterpret_cast<uint4*>(sx_s + u64(c0 + sb) * mpad + r0)[half] =
            reinterpret_cast<const uint4*>(sxs + (sb << 3u))[half];
    }
}

// Quantizes and writes NB token-scaled tiles through G shared slots.
template <u32 NB, u32 G>
static __device__ __forceinline__ void flush_token(
    u32 tile[G][TILE], float sxs[8], u32* dst_s, float* sx_s, u32 tid, u32 j, u32 lane, u32 rt,
    u32 sub, u32 r0, const float v[NB][4], float amax, bool sync_before) {
    amax = warp_max(amax);
    if (sync_before) prim::block_sync();
    if (lane == 0u) sxs[j] = amax / 127.0f;
#pragma unroll
    for (u32 cb = 0u; cb < NB; cb += G) {
        if (cb > 0u) prim::block_sync();
#pragma unroll
        for (u32 b = 0u; b < G; b++) store_row(tile[b], j, lane, v[cb + b], amax);
        prim::block_sync();
        store_tiles<G>(tile[0], dst_s, u64(rt) * NB + cb, sub, tid);
        if (cb == 0u && tid < 2u) {
            reinterpret_cast<uint4*>(sx_s + r0)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
        }
    }
}

template <u32 NT, u32 K2, bool TOKEN>
union alignas(16) smem {
    static constexpr u32 SLOT = NT * TILE + (TOKEN ? 0u : 8u * NT), W = 256u * K2;
    static constexpr u32 WS = (TOKEN && (2u * SLOT + 2u * W) * 4u <= 49152u) ? 2u : 1u;
    static constexpr u32 K_BYTES = (2u * SLOT + WS * W) * 4u;
    static constexpr u32 EP_STEP = (NT % 8u == 0u && K_BYTES >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (K_BYTES >= 32u * 132u * 4u) ? 132u : 128u;
    struct { u32 btab[2][SLOT]; u32 wtiles[WS][W]; } k;
    float ep[EP_STEP * 8u][EP_STRIDE];
};

// Dense int8 K loop with token or block scales.
template <u32 K2, u32 NT, bool TOKEN, typename S>
static __device__ __forceinline__ void dense(
    const u8* gb, u64 sG, bool aligned, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, float acc[NT][4], const float* xpre, u32 m, u32 blk_total,
    u32 r0, u32 ib0) {
    u32 mpad = ((m + 63u) >> 6u) << 6u, g0 = r0 >> 3u, sl = (lane & 3u) << 1u;
    const u32* xq = reinterpret_cast<const u32*>(xpre);
    const float* sx = xpre + u64(mpad >> 6u) * blk_total * 2048u;
    int ia[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if constexpr (!TOKEN) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
        ia[ti][0] = ia[ti][1] = ia[ti][2] = ia[ti][3] = 0;
    }
    auto load_x = [&](u32 b, u32 c0) {
        for (u32 i = tid; i < active_ti * 64u; i += 256u) {
            u32 s = i >> 6u, off = (i & 63u) << 2u, g = g0 + s;
            const u32* src = xq + (u64(g >> 3u) * blk_total + c0) * 2048u + ((g & 7u) << 8u) + off;
            matmul::cp16(sm.k.btab[b] + (s << 8u) + off, src, true);
        }
        if (!TOKEN && tid < 2u * active_ti) matmul::cp16(sm.k.btab[b] + NT * TILE + (tid << 2u), sx + u64(c0) * mpad + r0 + (tid << 2u), true);
    };
    u64 pol = matmul::evict_pol();
    auto load_w = [&](u32* dst, const u8* src) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
            if (!trellis::blk_part<K2>(c, tid)) continue;
            u32* p = dst + 1024u * c + (tid << 2u);
            asm volatile("" : "+l"(p));
            if (aligned) matmul::cp16_evict(p, src + 4096u * c + (tid << 4u), true, pol);
            else for (u32 i = 0u; i < 4u; i++) p[i] = trellis::ld_nc_u32(src + 4096u * c + (tid << 4u) + (i << 2u));
        }
    };
    auto compute = [&](const u32* wt, u32 b) {
        if constexpr (TOKEN) {
            if (active_ti == NT) stream<K2, NT, false>(wt, sm.k.btab[b] + (lane << 1u), j, NT, wm, ia);
            else stream<K2, NT, true>(wt, sm.k.btab[b] + (lane << 1u), j, active_ti, wm, ia);
        } else {
            block<K2, NT>(wt, sm.k.btab[b], j, lane, active_ti, wm, acc);
        }
    };
    if constexpr (S::WS == 2u) {
        load_w(sm.k.wtiles[0], gb);
        load_x(0u, ib0);
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            matmul::cp_wait0();
            prim::block_sync();
            if (c0 + 1u < blk_per) {
                gb += sG;
                load_w(sm.k.wtiles[b ^ 1u], gb);
                load_x(b ^ 1u, ib0 + c0 + 1u);
                matmul::cp_commit();
            }
            compute(sm.k.wtiles[b], b);
        }
    } else {
        u32 nw[trellis::blk_regs<K2>];
        trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
        load_x(0u, ib0);
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            bool nxt = c0 + 1u < blk_per;
            trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
            if (nxt) {
                gb += sG;
                trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
                load_x(b ^ 1u, ib0 + c0 + 1u);
                matmul::cp_commit(); matmul::cp_wait1();
            } else matmul::cp_wait0();
            prim::block_sync();
            compute(sm.k.wtiles[0], b);
            if (nxt) prim::block_sync();
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if (!TOKEN && ti >= active_ti) break;
        float2 s = make_float2(W_SCALE, W_SCALE);
        if constexpr (TOKEN) {
            s = ti < active_ti ? *reinterpret_cast<const float2*>(sx + r0 + (ti << 3u) + sl) : make_float2(0.0f, 0.0f);
            s.x *= W_SCALE; s.y *= W_SCALE;
            acc[ti][0] = float(ia[ti][0]); acc[ti][1] = float(ia[ti][1]);
            acc[ti][2] = float(ia[ti][2]); acc[ti][3] = float(ia[ti][3]);
        }
        acc[ti][0] *= s.x; acc[ti][1] *= s.y; acc[ti][2] *= s.x; acc[ti][3] *= s.y;
    }
}
}  // namespace a8
#endif
