// Fused single-CTA gate+up decode kernel for split-K = 1.

#ifndef TESSERA_MOE_DECODE_GU_CUH
#define TESSERA_MOE_DECODE_GU_CUH

#if defined(TESSERA_CUDA) && (!defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 4)

struct dec_gu_prep {
    const void* gate_sv;
    const void* up_sv;
    const void* down_su;
    u32* down_btab;
    u32 ffn, flags, c, slot, raw, nr;
    float up_cap, gate_cap;
};

static __device__ __noinline__ void dec_gu_finish(const dec_gu_prep* pa, u32* sm_btab) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 ffn = pa->ffn, flags = pa->flags, c = pa->c, slot = pa->slot, raw = pa->raw, nr = pa->nr;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool compact = !grouped || ((flags & DEC_COMPACT_ONE) != 0u && nr == 1u);
    u32 bstride = dec_btab_words(grouped);
    float (*sm_g)[128] = reinterpret_cast<float (*)[128]>(sm_btab);
    float (*sm_u)[128] = reinterpret_cast<float (*)[128]>(sm_btab + 1024u);
    float a[4];
    if (j < nr) {
        u32 base = (c << 7u) + (lane << 2u);
        u64 sv_off = u64(raw) * ffn + base;
        bool in_bf16 = (flags & DEC_INNER_BF16) != 0u;
        float gv[4], uv[4], gsc[4], usc[4], dsu[4];
        trellis::load4(&sm_g[j][lane << 2u], gv);
        trellis::load4(&sm_u[j][lane << 2u], uv);
        dec_load_scale4(pa->down_su, sv_off, (flags >> DEC_DSU_SHIFT) & 3u, dsu);
        trellis::wht128(gv, trellis::INV_SQRT128);
        trellis::wht128(uv, trellis::INV_SQRT128);
        dec_load_scale4(pa->gate_sv, sv_off, (flags >> DEC_GSV_SHIFT) & 3u, gsc);
        dec_load_scale4(pa->up_sv, sv_off, (flags >> DEC_USV_SHIFT) & 3u, usc);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { gv[i] *= gsc[i]; uv[i] *= usc[i]; }
        float up_cap = pa->up_cap, gate_cap = pa->gate_cap;
        if ((flags & DEC_UP_SOFTCAP) != 0u) {
            float inv = 1.0f / up_cap;
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) uv[i] = up_cap * tanhf(uv[i] * inv);
        } else if ((flags & DEC_UP_CLAMP) != 0u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) uv[i] = fminf(fmaxf(uv[i], -up_cap), up_cap);
        }
        if ((flags & DEC_UP_Y_BF16) != 0u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) uv[i] = prim::round_bf16(uv[i]);
        }
        bool soft = (flags & DEC_GATE_SOFTCAP) != 0u, gclamp = (flags & DEC_GATE_CLAMP) != 0u;
        float inv_cap = soft ? (1.0f / gate_cap) : 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float act;
            if (soft) {
                float half_v = (gate_cap * tanhf(gv[i] * inv_cap)) * 0.5f;
                act = (half_v + half_v * tanhf(0.5f * gv[i])) * uv[i];
            } else {
                float t = gclamp ? fminf(gv[i], gate_cap) : gv[i];
                act = dec_silu(t) * uv[i];
            }
            if (in_bf16) act = prim::round_bf16(act);
            a[i] = act * dsu[i];
        }
        trellis::wht128(a, trellis::INV_SQRT128);
    }
    prim::block_sync();
    if (j < nr) {
        if (!compact) trellis::store_bfrag(sm_btab, j, lane, a);
        else dec_store_compact(sm_btab, lane, a);
    }
    prim::block_sync();
    u32 n_v4 = compact ? 16u : 128u;
    if (tid < n_v4) {
        u32* bdst = pa->down_btab + (u64(slot) * chunks + c) * bstride;
        reinterpret_cast<uint4*>(bdst)[tid] = reinterpret_cast<const uint4*>(sm_btab)[tid];
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map dec_gu_map(u32 ek, u32 lane) {
    if constexpr (K2 != 0u) { (void)ek; return trellis::book_map_b<K2, BOOK>(lane); }
    else {
        if (ek == 4u) return trellis::book_map_b<4u, BOOK>(lane);
        if (ek == 6u) return trellis::book_map_b<6u, BOOK>(lane);
        if (ek == 8u) return trellis::book_map_b<8u, BOOK>(lane);
        __trap();
        return trellis::book_map_b<8u, BOOK>(lane);
    }
}

template <u32 K2, u32 BOOK, bool EVICT>
static __device__ __forceinline__ void dec_gu_load(u32 ek, const u8* p, u32 tid, bool aln, u32* nw) {
    if constexpr (K2 != 0u) { (void)ek; trellis::blk_load_b<K2, BOOK, EVICT>(p, tid, aln, nw); }
    else {
        if (ek == 4u) trellis::blk_load_b<4u, BOOK, EVICT>(p, tid, aln, nw);
        else if (ek == 6u) trellis::blk_load_b<6u, BOOK, EVICT>(p, tid, aln, nw);
        else if (ek == 8u) trellis::blk_load_b<8u, BOOK, EVICT>(p, tid, aln, nw);
        else __trap();
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_gu_store(u32 ek, const u32* nw, u32 tid, u32* sm) {
    if constexpr (K2 != 0u) { (void)ek; trellis::blk_store_b<K2, BOOK>(nw, tid, sm); }
    else {
        if (ek == 4u) trellis::blk_store_b<4u, BOOK>(nw, tid, sm);
        else if (ek == 6u) trellis::blk_store_b<6u, BOOK>(nw, tid, sm);
        else if (ek == 8u) trellis::blk_store_b<8u, BOOK>(nw, tid, sm);
        else __trap();
    }
}

template <u32 K2, u32 BOOK, bool C_ONE>
static __device__ __forceinline__ void dec_gu_mma(
    u32 ek, const u32* wt, const u32* xb, u32 nb, u32 j, u32 lane, const trellis::word_map& wm,
    float acc[1][4]) {
    if constexpr (K2 != 0u) {
        (void)ek;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        (void)nb;
        dec_mma_sm70<K2, BOOK>(wt, xb, j, lane, C_ONE, wm, acc);
#else
        if constexpr (C_ONE) { (void)nb; dec_mma_compact<K2, BOOK>(wt, xb, j, lane, wm, acc); }
        else { (void)lane; trellis::blk_mma_b<K2, BOOK, 1u>(wt, xb, nb * 512u, j, wm, acc); }
#endif
    } else {
        if (ek == 4u) dec_gu_mma<4u, BOOK, C_ONE>(4u, wt, xb, nb, j, lane, wm, acc);
        else if (ek == 6u) dec_gu_mma<6u, BOOK, C_ONE>(6u, wt, xb, nb, j, lane, wm, acc);
        else if (ek == 8u) dec_gu_mma<8u, BOOK, C_ONE>(8u, wt, xb, nb, j, lane, wm, acc);
    }
}

template <u32 K2, u32 BOOK, u32 WT_WORDS, bool C_ONE>
static __device__ __forceinline__ void dec_gu_kstep(
    u32 gek, u32 uek, const u8*& gb, const u8*& ub, u32 gsG, u32 usG, u32 c0, u32 nb, u32 blk_per,
    u32 tid, u32 j, u32 lane, bool aln, const trellis::word_map& wmg, const trellis::word_map& wmu,
    u32* nw, dec_fc1_smem<WT_WORDS>& sm, float acc_g[1][4], float acc_u[1][4]) {
    constexpr bool EVICT = DEC_EVICT != 0;
    constexpr u32 STEP = C_ONE ? 64u : 512u;
    for (u32 g = 0u; g < nb; g++) {
        dec_gu_store<K2, BOOK>(gek, nw, tid, sm.k.wtiles[0]);
        prim::block_sync();
        dec_gu_load<K2, BOOK, EVICT>(uek, ub, tid, aln, nw);
        ub += usG;
        const u32* xbg = sm.k.btab + g * STEP + (C_ONE ? 0u : (lane << 1u));
        dec_gu_mma<K2, BOOK, C_ONE>(gek, sm.k.wtiles[0], xbg, nb, j, lane, wmg, acc_g);
        dec_gu_store<K2, BOOK>(uek, nw, tid, sm.k.wtiles[1]);
        prim::block_sync();
        if (c0 + g + 1u < blk_per) {
            gb += gsG;
            dec_gu_load<K2, BOOK, EVICT>(gek, gb, tid, aln, nw);
        }
        const u32* xbu = sm.k.btab + 1024u + g * STEP + (C_ONE ? 0u : (lane << 1u));
        dec_gu_mma<K2, BOOK, C_ONE>(uek, sm.k.wtiles[1], xbu, nb, j, lane, wmu, acc_u);
    }
}

static __device__ __forceinline__ void dec_gu_stage_x(
    const void* x, const void* signs_in, const void* gate_su, const void* up_su, u32 hidden,
    u32 repeat, u32 flags, u32 slot, u32 raw, u32 nr, u32 my_rid, u32 c0, u32 nb,
    bool c_one, u32 j, u32 lane, u32* btab) {
    u32 wpb = c_one ? 1u : (8u / nb);
    u32 sub = j / wpb, r_base = j - sub * wpb;
    if (sub >= nb || r_base >= nr) return;
    u32 col = ((c0 + sub) << 7u) + (lane << 2u);
    u64 su_off = u64(raw) * hidden + col;
    u32 gsu_m = (flags >> DEC_GSU_SHIFT) & 3u, usu_m = (flags >> DEC_USU_SHIFT) & 3u;
    bool has_sg = (flags & DEC_HAS_SIGNS_IN) != 0u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool x_bf16 = (flags & DEC_X_BF16) != 0u;
    bool x_rnd = (flags & DEC_X_ROUND_BF16) != 0u;
    bool both_b128 = (gsu_m == 2u && usu_m == 2u);
    float gsu4[4], usu4[4];
    dec_load_scale4(gate_su, su_off, gsu_m, gsu4);
    dec_load_scale4(up_su, su_off, usu_m, usu4);
    for (u32 r = r_base; r < nr; r += wpb) {
        u32 rid = __shfl_sync(0xFFFFFFFFu, my_rid, r);
        u32 xr = (grouped ? rid : slot) / repeat;
        float v[4];
        trellis::load_e4_as(x, u64(xr) * hidden + col, x_bf16, v);
        if (has_sg) {
            float sg4[4];
            trellis::load_e4_as(signs_in, col, (flags & DEC_SIGNS_IN_BF16) != 0u, sg4);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                v[i] *= sg4[i];
                if (x_rnd) v[i] = prim::round_bf16(v[i]);
            }
        }
        if (both_b128) {
            trellis::wht128(v, trellis::INV_SQRT128);
            float t[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) t[i] = v[i] * gsu4[0];
            if (c_one) dec_store_compact(btab + sub * 64u, lane, t);
            else trellis::store_bfrag(btab + sub * 512u, r, lane, t);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) t[i] = v[i] * usu4[0];
            if (c_one) dec_store_compact(btab + 1024u + sub * 64u, lane, t);
            else trellis::store_bfrag(btab + 1024u + sub * 512u, r, lane, t);
        } else {
            float t[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) t[i] = v[i] * gsu4[i];
            trellis::wht128(t, trellis::INV_SQRT128);
            if (c_one) dec_store_compact(btab + sub * 64u, lane, t);
            else trellis::store_bfrag(btab + sub * 512u, r, lane, t);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) t[i] = v[i] * usu4[i];
            trellis::wht128(t, trellis::INV_SQRT128);
            if (c_one) dec_store_compact(btab + 1024u + sub * 64u, lane, t);
            else trellis::store_bfrag(btab + 1024u + sub * 512u, r, lane, t);
        }
    }
}

#if DEC_GU_PAR && DEC_WIDE_PAR
template <u32 K2, u32 BOOK, u32 WT_WORDS, bool C_ONE>
static __device__ __forceinline__ u32 dec_gu_kstep_par2(
    const u8*& wb, u32 wsG, u32 c0, u32 nb, u32 blk_per, u32 ltid, u32 u_off, u32 j, u32 lane,
    bool aln, const trellis::word_map& wm, u32* nw0, u32* nw1, u32 wbuf,
    dec_fc1_smem<WT_WORDS>& sm, float acc_g[1][4], float acc_u[1][4]) {
    constexpr bool EVICT = DEC_EVICT != 0;
    constexpr u32 STEP = C_ONE ? 64u : 512u;
    u32* wt_base = &sm.k.wtiles[0][0];
    u32 g = 0u;
#pragma unroll 1
    for (; g + 1u < nb; g += 2u) {
        u32* wg_sm = wt_base + wbuf * (4u * WT_WORDS);
        trellis::blk_store_b<K2, BOOK>(nw0, ltid, wg_sm + u_off);
        trellis::blk_store_b<K2, BOOK>(nw1, ltid, wg_sm + 2u * WT_WORDS + u_off);
        prim::block_sync();
        if (c0 + g + 2u < blk_per) {
            wb += 2u * wsG;
            trellis::blk_load_b<K2, BOOK, EVICT>(wb, ltid, aln, nw0);
            if (c0 + g + 3u < blk_per) {
                trellis::blk_load_b<K2, BOOK, EVICT>(wb + wsG, ltid, aln, nw1);
            }
        }
        const u32* xbg = sm.k.btab + g * STEP + (C_ONE ? 0u : (lane << 1u));
        if constexpr (C_ONE) {
            dec_mma_compact_pair<K2, BOOK>(wg_sm, wg_sm + WT_WORDS, xbg, xbg + 1024u, j, lane, wm,
                                           acc_g, acc_u);
            dec_mma_compact_pair<K2, BOOK>(wg_sm + 2u * WT_WORDS, wg_sm + 3u * WT_WORDS,
                                           xbg + STEP, xbg + STEP + 1024u, j, lane, wm, acc_g,
                                           acc_u);
        } else {
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm, xbg, nb, j, lane, wm, acc_g);
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm + WT_WORDS, xbg + 1024u, nb, j, lane, wm, acc_u);
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm + 2u * WT_WORDS, xbg + STEP, nb, j, lane, wm, acc_g);
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm + 3u * WT_WORDS, xbg + STEP + 1024u, nb, j, lane, wm, acc_u);
        }
        wbuf ^= 1u;
    }
    if (g < nb) {
        u32* wg_sm = wt_base + wbuf * (4u * WT_WORDS);
        trellis::blk_store_b<K2, BOOK>(nw0, ltid, wg_sm + u_off);
        prim::block_sync();
        const u32* xbg = sm.k.btab + g * STEP + (C_ONE ? 0u : (lane << 1u));
        if constexpr (C_ONE) {
            dec_mma_compact_pair<K2, BOOK>(wg_sm, wg_sm + WT_WORDS, xbg, xbg + 1024u, j, lane, wm,
                                           acc_g, acc_u);
        } else {
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm, xbg, nb, j, lane, wm, acc_g);
            dec_gu_mma<K2, BOOK, false>(K2, wg_sm + WT_WORDS, xbg + 1024u, nb, j, lane, wm, acc_u);
        }
        wbuf ^= 1u;
    }
    return wbuf;
}
#elif DEC_GU_PAR
template <u32 K2, u32 BOOK, u32 WT_WORDS, bool C_ONE>
static __device__ __forceinline__ u32 dec_gu_kstep_par(
    const u8*& wb, u32 wsG, u32 c0, u32 nb, u32 blk_per, u32 ltid, u32 u_off, u32 j, u32 lane,
    bool aln, const trellis::word_map& wm, u32* nw, u32 wbuf, dec_fc1_smem<WT_WORDS>& sm,
    float acc_g[1][4], float acc_u[1][4]) {
    constexpr bool EVICT = DEC_EVICT != 0;
    constexpr u32 STEP = C_ONE ? 64u : 512u;
    u32* wt_base = &sm.k.wtiles[0][0];
#pragma unroll 1
    for (u32 g = 0u; g < nb; g++) {
        u32* wg_sm = wt_base + wbuf * (2u * WT_WORDS);
        trellis::blk_store_b<K2, BOOK>(nw, ltid, wg_sm + u_off);
        prim::block_sync();
        if (c0 + g + 1u < blk_per) {
            wb += wsG;
            trellis::blk_load_b<K2, BOOK, EVICT>(wb, ltid, aln, nw);
        }
        const u32* xbg = sm.k.btab + g * STEP + (C_ONE ? 0u : (lane << 1u));
        dec_gu_mma<K2, BOOK, C_ONE>(K2, wg_sm, xbg, nb, j, lane, wm, acc_g);
        dec_gu_mma<K2, BOOK, C_ONE>(K2, wg_sm + WT_WORDS, xbg + 1024u, nb, j, lane, wm, acc_u);
        wbuf ^= 1u;
    }
    return wbuf;
}
#endif

template <u32 K2, u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_gu_body(
    u32 gek, u32 uek, const void* x, const void* signs_in, const u8* gate_w, const u8* gate_mat,
    const void* gate_su, const u8* up_w, const u8* up_mat, const void* up_su, u32 hidden, u32 ffn,
    u32 repeat, u32 flags, u32 c, u32 slot, u32 raw, u32 nr, u32 my_rid,
    dec_fc1_smem<WT_WORDS>& sm) {
    constexpr bool EVICT = DEC_EVICT != 0;
    constexpr u32 REGS = (K2 == 0u) ? trellis::blk_regs_b<8u, BOOK> : trellis::blk_regs_b<K2, BOOK>;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool c_one = (flags & DEC_COMPACT_ONE) != 0u && nr == 1u;
    u32 blk_per = hidden >> 7u;
    bool g_in = (trellis::word(gate_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    bool u_in = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u32 g_tb = (K2 == 0u) ? (gek << 4u) : trellis::tile_bytes_b<K2, BOOK>;
    u32 u_tb = (K2 == 0u) ? (uek << 4u) : trellis::tile_bytes_b<K2, BOOK>;
    u32 gsG = (g_in ? (ffn >> 1u) : 64u) * g_tb;
    u32 usG = (u_in ? (ffn >> 1u) : 64u) * u_tb;
    const u8* gb = gate_mat + (g_in ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u))) * g_tb;
    const u8* ub = up_mat + (u_in ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u))) * u_tb;
    bool aln = ((reinterpret_cast<u64>(gb) | reinterpret_cast<u64>(ub)) & 15ull) == 0ull;
    trellis::word_map wmg = dec_gu_map<K2, BOOK>(gek, lane);
    trellis::word_map wmu = (K2 != 0u || uek == gek) ? wmg : dec_gu_map<K2, BOOK>(uek, lane);
    u32 step_k = c_one ? 8u : 2u;
    u32 nw[REGS];
#if DEC_GU_PAR && DEC_WIDE_PAR
    u32 nw1[REGS];
    u32 u_off = (tid >= 128u) ? WT_WORDS : 0u;
    u32 ltid = tid & 127u, wbuf = 0u;
    const u8* wb = (tid >= 128u) ? ub : gb;
    u32 wsG = (tid >= 128u) ? usG : gsG;
    trellis::blk_load_b<K2, BOOK, EVICT>(wb, ltid, aln, nw);
    if (1u < blk_per) trellis::blk_load_b<K2, BOOK, EVICT>(wb + wsG, ltid, aln, nw1);
#elif DEC_GU_PAR
    u32 u_off = (tid >= 128u) ? WT_WORDS : 0u;
    u32 ltid = tid & 127u, wbuf = 0u;
    const u8* wb = (tid >= 128u) ? ub : gb;
    u32 wsG = (tid >= 128u) ? usG : gsG;
    trellis::blk_load_b<K2, BOOK, EVICT>(wb, ltid, aln, nw);
#else
    dec_gu_load<K2, BOOK, EVICT>(gek, gb, tid, aln, nw);
#endif
    float acc_g[1][4] = {}, acc_u[1][4] = {};
    for (u32 c0 = 0u; c0 < blk_per; c0 += step_k) {
        u32 nb = min(step_k, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        dec_gu_stage_x(x, signs_in, gate_su, up_su, hidden, repeat, flags, slot, raw, nr, my_rid,
                       c0, nb, c_one, j, lane, sm.k.btab);
#if DEC_GU_PAR && DEC_WIDE_PAR
        if (c_one) {
            wbuf = dec_gu_kstep_par2<K2, BOOK, WT_WORDS, true>(
                wb, wsG, c0, nb, blk_per, ltid, u_off, j, lane, aln, wmg, nw, nw1, wbuf, sm, acc_g,
                acc_u);
        } else {
            wbuf = dec_gu_kstep_par2<K2, BOOK, WT_WORDS, false>(
                wb, wsG, c0, nb, blk_per, ltid, u_off, j, lane, aln, wmg, nw, nw1, wbuf, sm, acc_g,
                acc_u);
        }
#elif DEC_GU_PAR
        if (c_one) {
            wbuf = dec_gu_kstep_par<K2, BOOK, WT_WORDS, true>(
                wb, wsG, c0, nb, blk_per, ltid, u_off, j, lane, aln, wmg, nw, wbuf, sm, acc_g,
                acc_u);
        } else {
            wbuf = dec_gu_kstep_par<K2, BOOK, WT_WORDS, false>(
                wb, wsG, c0, nb, blk_per, ltid, u_off, j, lane, aln, wmg, nw, wbuf, sm, acc_g,
                acc_u);
        }
#else
        if (c_one) {
            dec_gu_kstep<K2, BOOK, WT_WORDS, true>(
                gek, uek, gb, ub, gsG, usG, c0, nb, blk_per, tid, j, lane, aln, wmg, wmu, nw, sm,
                acc_g, acc_u);
        } else {
            dec_gu_kstep<K2, BOOK, WT_WORDS, false>(
                gek, uek, gb, ub, gsG, usG, c0, nb, blk_per, tid, j, lane, aln, wmg, wmu, nw, sm,
                acc_g, acc_u);
        }
#endif
    }
    trellis::scale_acc<BOOK, 1u>(acc_g);
    trellis::scale_acc<BOOK, 1u>(acc_u);
    float (*sm_g)[128] = reinterpret_cast<float (*)[128]>(sm.k.btab);
    float (*sm_u)[128] = reinterpret_cast<float (*)[128]>(sm.k.btab + 1024u);
    u32 col = (j << 4u) + (lane >> 2u), r2 = (lane & 3u) << 1u;
    prim::block_sync();
    if (r2 < nr) {
        sm_g[r2][col] = acc_g[0][0]; sm_g[r2][col + 8u] = acc_g[0][2];
        sm_u[r2][col] = acc_u[0][0]; sm_u[r2][col + 8u] = acc_u[0][2];
    }
    if (r2 + 1u < nr) {
        sm_g[r2 + 1u][col] = acc_g[0][1]; sm_g[r2 + 1u][col + 8u] = acc_g[0][3];
        sm_u[r2 + 1u][col] = acc_u[0][1]; sm_u[r2 + 1u][col + 8u] = acc_u[0][3];
    }
    prim::block_sync();
}

#define DEC_GU_ARGS                                                                              \
    const void* x, const u32* meta, const u8* gate_w, const void* gate_su, const void* gate_sv,  \
    const u8* up_w, const void* up_su, const void* up_sv, const void* down_su,                   \
    const void* signs_in, u32* down_btab, u32 total_rows, u32 hidden, u32 ffn, u32 count,        \
    u32 repeat, u32 first, u32 flags, float up_cap, float gate_cap

#define DEC_FC1_GU_FAST(NAME, K2, BOOK, WT_WORDS, BLK)                                           \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_GU_ARGS) {           \
        TESSERA_PDL();                                                                           \
        __shared__ dec_fc1_smem<WT_WORDS> sm;                                                    \
        u32 c = blockIdx.x, slot = blockIdx.y; dec_slot dsg;                                     \
        bool grouped = (flags & DEC_GROUPED) != 0u;                                              \
        if (!dec_resolve_slot(gate_w, meta, slot, c == 0u, total_rows, ffn, hidden, count,       \
                              first, K2, BOOK, grouped, nullptr, dsg))                           \
            return;                                                                              \
        u32 lane = threadIdx.x & 31u, my_rid = 0u;                                               \
        if (grouped && lane < dsg.nr) {                                                          \
            u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);                        \
            my_rid = meta[1u + 3u * max_t + dsg.row0 + lane];                                    \
        }                                                                                        \
        u32 uek;                                                                                 \
        const u8* umat = trellis::expert_mat_b(up_w, ffn, hidden, K2, BOOK, dsg.b, uek);         \
        if constexpr ((K2) != 0u) {                                                              \
            if (c == 0u && threadIdx.x == 0u) trellis::note_hit(up_w, dsg.b);                    \
        }                                                                                        \
        dec_gu_body<K2, BOOK, WT_WORDS>(                                                         \
            dsg.ek, uek, x, signs_in, gate_w, dsg.mat, gate_su, up_w, umat, up_su, hidden, ffn,  \
            repeat, flags, c, slot, dsg.raw, dsg.nr, my_rid, sm);                                \
        dec_gu_prep* sm_pa = reinterpret_cast<dec_gu_prep*>(sm.k.wtiles);                        \
        if (threadIdx.x == 0u) {                                                                 \
            *sm_pa = {gate_sv, up_sv, down_su, down_btab, ffn, flags, c, slot, dsg.raw, dsg.nr,  \
                      up_cap, gate_cap};                                                         \
        }                                                                                        \
        prim::block_sync();                                                                      \
        dec_gu_finish(sm_pa, sm.k.btab);                                                         \
    }

#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 0 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _mcg_v3), DEC_ONLY_K2, trellis::BOOK_MCG,
                256u * DEC_ONLY_K2, (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _mul1_v3), DEC_ONLY_K2, trellis::BOOK_MUL1,
                256u * DEC_ONLY_K2, (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _pmcgx_v3), DEC_ONLY_K2, trellis::BOOK_PMCGX,
                256u * DEC_ONLY_K2, (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && DEC_ONLY_K2 == 3
DEC_FC1_GU_FAST(dec_fc1_gu_k1p5_pmul1x_f16_v3, 3u, trellis::BOOK_PMUL1X_F16, 768u, DEC_FC1_GU_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _pmul1x_f16_v3), DEC_ONLY_K2,
                trellis::BOOK_PMUL1X_F16, 256u * DEC_ONLY_K2,
                (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && DEC_ONLY_K2 == 9
DEC_FC1_GU_FAST(dec_fc1_gu_k4p5_pmul1x_f16_v3, 9u, trellis::BOOK_PMUL1X_F16, 2304u,
                DEC_FC1_GU_WIDE_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _pmul1x_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X,
                256u * DEC_ONLY_K2, (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 5 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_k, DEC_ONLY_K, _mul1_f16_v3), DEC_ONLY_K2,
                trellis::BOOK_MUL1_F16, 256u * DEC_ONLY_K2,
                (DEC_ONLY_K2 >= 8 ? DEC_FC1_GU_WIDE_BLK : DEC_FC1_GU_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
DEC_FC1_GU_FAST(DEC_NAME3(dec_fc1_gu_, DEC_Q7X_TAG, _q7x_v3), DEC_ONLY_K2, trellis::BOOK_Q7X,
                128u * DEC_ONLY_K2, DEC_FC1_GU_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && !defined(DEC_ONLY_K2)
DEC_FC1_GU_FAST(dec_fc1_gu_mul1_v3, 0u, trellis::BOOK_MUL1, 2048u, DEC_FC1_GU_WIDE_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && !defined(DEC_ONLY_K2)
DEC_FC1_GU_FAST(dec_fc1_gu_pmcgx_v3, 0u, trellis::BOOK_PMCGX, 2048u, DEC_FC1_GU_WIDE_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && !defined(DEC_ONLY_K2)
DEC_FC1_GU_FAST(dec_fc1_gu_pmul1x_v3, 0u, trellis::BOOK_PMUL1X, 2048u, DEC_FC1_GU_WIDE_BLK)
#endif
#undef DEC_FC1_GU_FAST
#undef DEC_GU_ARGS

#endif  // TESSERA_CUDA && DEC_ONLY_KIND == 4
#endif  // TESSERA_MOE_DECODE_GU_CUH
