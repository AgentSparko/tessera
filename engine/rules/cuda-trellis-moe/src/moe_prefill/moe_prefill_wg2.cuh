#pragma once
// 512-thread BM=128 Blackwell MXFP8 MoE prefill kernels.
#if defined(TESSERA_CUDA) && PF_WG2

static __device__ __forceinline__ void pf_wg_sync(u32 wg) {
    u32 bar = wg + 1u;
    asm volatile("bar.sync %0, 256;" :: "r"(bar) : "memory");
}

static __device__ __forceinline__ void pf_cp_btab_512(u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (PF_TILE >> 2u);
    if (active_ti == PF_NT) {
        constexpr u32 FULL_V4 = PF_NT * (PF_TILE >> 2u);
#pragma unroll
        for (u32 i = tid; i < FULL_V4; i += 512u) pf_cp16(dst + (i << 2u), src + (i << 2u), true);
        matmul::cp_commit();
        return;
    }
    u32 tot_ti = (active_ti + 3u) & ~3u;
    for (u32 i = tid; i < tot_ti * (PF_TILE >> 2u); i += 512u) pf_cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    matmul::cp_commit();
}

template <u32 K2, u32 BOOK, bool IS_DOWN>
static __device__ __forceinline__ void pf_wg2_legacy_loop(
    u32 (&btab)[2][PF_STRIDE], const u32* xslot, u32* wt0, u32* wt1, const u8* mat,
    const u8* base, u64 stride, u32 nblk, bool keep_l2, u64 wpol, u32 active_ti,
    u32 wg, u32 tid, u32 wtid, u32 j, u32 lane, bool active_wg, float acc[PF_NT][4]) {
    auto cp_b = [&](u32 slot, u32 blk) {
        if constexpr (IS_DOWN) pf_cp_btab_512(btab[slot], xslot + u64(blk) * PF_STRIDE, tid, active_ti);
        else pf_cp_btab(btab[slot], xslot + (u64(blk) * 2ull + wg) * PF_STRIDE, wtid, active_ti);
    };
    auto sync_wg = [&]() {
        if constexpr (IS_DOWN) prim::block_sync();
        else pf_wg_sync(wg);
    };
    bool aln = (reinterpret_cast<u64>(mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map_b<K2, BOOK, true>(lane);
    u32 pref[trellis::blk_regs_b<K2, BOOK>];
    cp_b(0u, 0u);
    if (active_wg) {
        pf_ld_w<K2, BOOK>(base, wtid, aln, keep_l2, wpol, pref);
        trellis::blk_store_b<K2, BOOK>(pref, wtid, wt0);
    }
    matmul::cp_wait0();
    sync_wg();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u, nxt = cur ^ 1u;
        bool more = blk + 1u < nblk;
        if (more) {
            cp_b(nxt, blk + 1u);
            if (active_wg) {
                base += stride;
                pf_ld_w<K2, BOOK>(base, wtid, aln, keep_l2, wpol, pref);
            }
        }
        if (active_wg) pf_run_mma<K2, BOOK>((IS_DOWN && cur) ? wt1 : wt0, btab[cur], j, lane, active_ti, wm, acc);
        if (more) {
            if constexpr (!IS_DOWN) pf_wg_sync(wg);
            if (active_wg) trellis::blk_store_b<K2, BOOK>(pref, wtid, (IS_DOWN && nxt) ? wt1 : wt0);
            matmul::cp_wait0();
            sync_wg();
        }
    }
}

template <u32 K2, bool IS_DOWN>
static __device__ __forceinline__ void pf_wg2_mul1_loop(
    u32 (&btab)[2][PF_STRIDE], const u32* xslot, const u8* base, u64 stride, u32 nblk,
    u64 wpol, u32 active_ti, u32 wg, u32 tid, u32 wtid, u32 j, u32 lane,
    bool active_wg, float acc[PF_NT][4]) {
    auto cp_b = [&](u32 slot, u32 blk) {
        if constexpr (IS_DOWN) pf_cp_btab_512(btab[slot], xslot + u64(blk) * PF_STRIDE, tid, active_ti);
        else pf_cp_btab(btab[slot], xslot + (u64(blk) * 2ull + wg) * PF_STRIDE, wtid, active_ti);
    };
    cp_b(0u, 0u);
    constexpr bool IS_K2 = (K2 == 4u), IS_K3 = (K2 == 6u);
    constexpr u32 ROW_B = IS_K3 ? 96u : 128u, STEP = IS_K3 ? 1536u : 2048u, HALF = IS_K3 ? 768u : 1024u;
    const u8* wg_p = IS_K2
        ? (base + (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u))
        : (base + j * ROW_B + (lane << 2u));
    u32 i0 = ((lane + 31u) >> 1u) & 15u, i1 = ((lane + 1u) >> 1u) & 15u, sh = (lane & 1u) ? 2u : 18u;
    trellis::word_map wm = trellis::map_word<IS_K3 ? 3u : 4u>(lane);
    u32 raw0[4], raw1[4];
    bool w_ok = !IS_K3 || (lane < 24u);
    if (active_wg) {
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            if constexpr (IS_K2) raw0[p] = trellis::ld_w_u32(wg_p + (p << 10u), wpol);
            else {
                raw0[p] = w_ok ? trellis::ld_w_u32(wg_p + p * STEP, wpol) : 0u;
                raw1[p] = w_ok ? trellis::ld_w_u32(wg_p + p * STEP + HALF, wpol) : 0u;
            }
        }
    }
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u;
        bool more = blk + 1u < nblk;
        matmul::cp_wait0();
        if constexpr (IS_DOWN) prim::block_sync();
        else pf_wg_sync(wg);
        if (more) { cp_b(cur ^ 1u, blk + 1u); wg_p += stride; }
        if (active_wg) {
            if constexpr (IS_K2)
                trellis::run_mma_k2_mul1_mx8<PF_NT, true>(wg_p, more, wpol, btab[cur], lane, i0, i1, sh, active_ti, raw0, acc);
            else if constexpr (IS_K3)
                trellis::run_mma_k3_mul1_mx8<PF_NT, true>(wg_p, more, wpol, btab[cur], lane, wm, active_ti, raw0, raw1, acc);
            else
                trellis::run_mma_k4_mul1_mx8<PF_NT, true>(wg_p, more, wpol, btab[cur], lane, wm, active_ti, raw0, raw1, acc);
        }
    }
}

template <u32 K4, bool IS_DOWN>
static __device__ __forceinline__ void pf_wg2_q7x_loop(
    u32 (&btab)[2][PF_STRIDE], const u32* xslot, const u8* base, u64 stride, u32 nblk,
    u64 wpol, u32 active_ti, u32 wg, u32 tid, u32 wtid, u32 j, u32 lane,
    bool active_wg, float acc[PF_NT][4]) {
    auto cp_b = [&](u32 slot, u32 blk) {
        if constexpr (IS_DOWN) pf_cp_btab_512(btab[slot], xslot + u64(blk) * PF_STRIDE, tid, active_ti);
        else pf_cp_btab(btab[slot], xslot + (u64(blk) * 2ull + wg) * PF_STRIDE, wtid, active_ti);
    };
    cp_b(0u, 0u);
    const u8* wg_p = trellis::q7x_warp_ptr<K4>(base, j, lane);
    trellis::word_map wm = trellis::map_word_q7x<K4>(lane);
    u32 raw[trellis::q7x_reg_count<K4>];
    if (active_wg) trellis::q7x_load_blk<K4>(wg_p, lane, wpol, raw);
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u;
        bool more = blk + 1u < nblk;
        matmul::cp_wait0();
        if constexpr (IS_DOWN) prim::block_sync();
        else pf_wg_sync(wg);
        if (more) { cp_b(cur ^ 1u, blk + 1u); wg_p += stride; }
        if (active_wg) {
            trellis::run_mma_q7x_mx8<K4, PF_NT, true>(wg_p, more, wpol, btab[cur], lane, wm, active_ti, raw, acc);
        }
    }
}

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 2

template <u32 WW> union alignas(16) pf_fc1_wg2_smem {
    struct { u32 btab[2][2][PF_STRIDE]; u32 wtiles[2][WW]; } k;
    struct { u32 prep_out[PF_STRIDE]; float g[16][132], u[16][132]; } ep;
};
template <> union alignas(16) pf_fc1_wg2_smem<0u> {
    struct { u32 btab[2][2][PF_STRIDE]; } k;
    struct { u32 prep_out[PF_STRIDE]; float g[16][132], u[16][132]; } ep;
};

// One warp-group runs gate or up with independent barriers.
template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_half(
    const pf_fc1_tile& pt, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 wg,
    u32 wtid, u32 j, u32 lane, pf_fc1_wg2_smem<WW>& sm, float acc[PF_NT][4]) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    u32 nblk = hidden >> 7u;
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* base = mat + (in_side ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    u64 wpol = pf_wpol(pt.keep_l2);
    if constexpr (BOOK == trellis::BOOK_MUL1 && (K2 == 4u || K2 == 6u || K2 == 8u)) {
        pf_wg2_mul1_loop<K2, false>(
            sm.k.btab[wg], pt.xslot, base, stride, nblk, wpol, pt.active_ti, wg, 0u, wtid, j, lane, true, acc);
    } else if constexpr (BOOK == trellis::BOOK_Q7X) {
        pf_wg2_q7x_loop<K2, false>(
            sm.k.btab[wg], pt.xslot, base, stride, nblk, wpol, pt.active_ti, wg, 0u, wtid, j, lane, true, acc);
    } else {
        pf_wg2_legacy_loop<K2, BOOK, false>(
            sm.k.btab[wg], pt.xslot, sm.k.wtiles[wg], sm.k.wtiles[wg], mat, base, stride, nblk,
            pt.keep_l2, wpol, pt.active_ti, wg, 0u, wtid, j, lane, true, acc);
    }
    trellis::scale_acc<BOOK, PF_NT>(acc);
}

#define PF_WG2_HP const pf_fc1_tile& pt, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 wg, u32 wtid, u32 j, u32 lane, pf_fc1_wg2_smem<trellis::runtime_words>& sm, float acc[PF_NT][4]
#define PF_WG2_HA pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_run(PF_WG2_HP) {
    pf_fc1_wg2_half<K2, BOOK, trellis::runtime_words>(PF_WG2_HA);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_bits(u32 ek, PF_WG2_HP) {
    if constexpr (BOOK == trellis::BOOK_Q7X) {
        if (ek == 3u) pf_fc1_wg2_run<3u, BOOK>(PF_WG2_HA);
        else if (ek == 4u) pf_fc1_wg2_run<4u, BOOK>(PF_WG2_HA);
        else if (ek == 5u) pf_fc1_wg2_run<5u, BOOK>(PF_WG2_HA);
        else __trap();
    } else {
        if (ek == 4u) pf_fc1_wg2_run<4u, BOOK>(PF_WG2_HA);
        else if (ek == 6u) pf_fc1_wg2_run<6u, BOOK>(PF_WG2_HA);
        else if (ek == 8u) pf_fc1_wg2_run<8u, BOOK>(PF_WG2_HA);
        else __trap();
    }
}

template <u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_epilogue(
    const float acc[PF_NT][4], const void* gate_sv, const void* up_sv, const void* down_su,
    float* down_pre, const pf_fc1_tile& pt, u32 c, u32 ffn, u32 flags, float up_cap,
    float gate_cap, u32 tid, u32 wg, u32 j, u32 lane, pf_fc1_wg2_smem<WW>& sm) {
    prim::block_sync();
    u32 chunks = ffn >> 7u, off_c = (c << 7u) + (lane << 2u);
    u64 ev_off = u64(pt.raw) * ffn + off_c;
    float gsv[4], usv[4], dsu[4];
    pf_load_scale4(gate_sv, ev_off, (flags >> PF_GSV_SHIFT) & 3u, gsv);
    pf_load_scale4(up_sv, ev_off, (flags >> PF_USV_SHIFT) & 3u, usv);
    pf_load_scale4(down_su, ev_off, (flags >> PF_DSU_SHIFT) & 3u, dsu);
    bool up_soft = (flags & PF_UP_SOFTCAP) != 0u, up_clamp = (flags & PF_UP_CLAMP) != 0u, up_bf16 = (flags & PF_UP_Y_BF16) != 0u;
    bool gate_soft = (flags & PF_GATE_SOFTCAP) != 0u, gate_clamp = (flags & PF_GATE_CLAMP) != 0u, inner_bf16 = (flags & PF_INNER_BF16) != 0u;
    float inv_ucap = up_soft ? (1.0f / up_cap) : 0.0f, inv_gcap = gate_soft ? (1.0f / gate_cap) : 0.0f;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u, warp = tid >> 5u;
    float (*dst_ep)[132] = (wg == 0u) ? sm.ep.g : sm.ep.u;
#pragma unroll
    for (u32 ti0 = 0u; ti0 < PF_NT; ti0 += 2u) {
        if (ti0 >= pt.active_ti) break;
        if (ti0 > 0u) prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < 2u; dt++) {
            u32 ti = ti0 + dt, lr = (dt << 3u) + rc;
            if (ti < pt.active_ti) {
                dst_ep[lr][col] = acc[ti][0];
                dst_ep[lr][col + 8u] = acc[ti][2];
                dst_ep[lr + 1u][col] = acc[ti][1];
                dst_ep[lr + 1u][col + 8u] = acc[ti][3];
            }
        }
        prim::block_sync();
        u32 ti = ti0 + (warp >> 3u);
        if (ti < pt.active_ti) {
            u32 r = (ti0 << 3u) + warp;
            float a[4] = {};
            if (r < pt.nr) {
                float gv[4], uv[4];
                trellis::load4(&sm.ep.g[warp][lane << 2u], gv);
                trellis::load4(&sm.ep.u[warp][lane << 2u], uv);
                trellis::wht128(gv, trellis::INV_SQRT128);
                trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    float gs = gv[i] * gsv[i], us = uv[i] * usv[i];
                    if (up_soft) us = up_cap * pf_tanh(us * inv_ucap);
                    else if (up_clamp) us = fminf(fmaxf(us, -up_cap), up_cap);
                    if (up_bf16) us = prim::round_bf16(us);
                    float act;
                    if (gate_soft) {
                        float half = (gate_cap * pf_tanh(gs * inv_gcap)) * 0.5f;
                        act = (half + half * pf_tanh(0.5f * gs)) * us;
                    } else if (gate_clamp) act = pf_silu(fminf(gs, gate_cap)) * us;
                    else act = pf_silu(gs) * us;
                    if (inner_bf16) act = prim::round_bf16(act);
                    a[i] = act * dsu[i];
                }
                trellis::wht128(a, trellis::INV_SQRT128);
            }
            pf_store_frag(sm.ep.prep_out + ti * PF_TILE, warp & 7u, lane, r < pt.nr, a);
        }
    }
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + c) * PF_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.prep_out);
    for (u32 i = tid; i < pt.active_ti * (PF_TILE >> 2u); i += 512u) dst[i] = src[i];
}

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_fast(
    const u8* gate_w, const u8* up_w, const void* gate_sv, const void* up_sv,
    const void* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_wg2_smem<WW>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    pf_fc1_wg2_half<K2, BOOK, WW>(pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc);
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_same_book(
    const u8* gate_w, const u8* up_w, const void* gate_sv, const void* up_sv,
    const void* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_wg2_smem<trellis::runtime_words>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    u32 ek = (wg == 0u) ? pt.g_ek : pt.u_ek;
    pf_fc1_wg2_bits<BOOK>(ek, pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc);
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

static __device__ __forceinline__ void pf_fc1_wg2_gen(
    const u8* gate_w, const u8* up_w, const void* gate_sv, const void* up_sv,
    const void* down_su, float* down_pre, u32 hidden, u32 ffn, u32 gbook, u32 ubook,
    u32 flags, float up_cap, float gate_cap, const pf_fc1_tile& pt,
    pf_fc1_wg2_smem<trellis::runtime_words>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    u32 ek = (wg == 0u) ? pt.g_ek : pt.u_ek, book = (wg == 0u) ? gbook : ubook;
#define PF_WG2_GB(B) pf_fc1_wg2_bits<B>(ek, pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc)
    PF_W4_BOOKS(book, PF_WG2_GB);
#undef PF_WG2_GB
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 4

template <u32 WW> union alignas(16) pf_down_wg2_smem {
    struct { u32 btab[2][PF_STRIDE]; u32 wtiles[2][2][WW]; } k;
    struct { float out[2][64][132]; u32 rids[PF_BM]; float wts[PF_BM]; } e;
};
template <> union alignas(16) pf_down_wg2_smem<0u> {
    struct { u32 btab[2][PF_STRIDE]; } k;
    struct { float out[2][64][132]; u32 rids[PF_BM]; float wts[PF_BM]; } e;
};

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_down_wg2_body(
    const float* down_pre_f, const u8* down_w, const void* down_sv, const void* wts,
    const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags,
    const pf_down_tile& pt, pf_down_wg2_smem<WW>& sm, const pf_order& o) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    float acc[PF_NT][4] = {};
    {
        u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
        u32 chunks = ffn >> 7u;
        bool active_wg = (wg == 0u) || pt.has1;
        const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * PF_STRIDE;
        bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
        u32 stride = (in_side ? (n >> 1u) : 64u) * TB;
        u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB);
        const u8* base = pt.mat + u64(pt.ob0 + wg) * ob_step;
        u64 wpol = pf_wpol(pt.keep_l2);
        if constexpr (BOOK == trellis::BOOK_MUL1 && (K2 == 4u || K2 == 6u || K2 == 8u)) {
            pf_wg2_mul1_loop<K2, true>(
                sm.k.btab, dslot, base, stride, chunks, wpol, pt.active_ti, wg, tid, wtid, j, lane, active_wg, acc);
        } else if constexpr (BOOK == trellis::BOOK_Q7X) {
            pf_wg2_q7x_loop<K2, true>(
                sm.k.btab, dslot, base, stride, chunks, wpol, pt.active_ti, wg, tid, wtid, j, lane, active_wg, acc);
        } else {
            pf_wg2_legacy_loop<K2, BOOK, true>(
                sm.k.btab, dslot, sm.k.wtiles[wg][0], sm.k.wtiles[wg][1], pt.mat, base, stride, chunks,
                pt.keep_l2, wpol, pt.active_ti, wg, tid, wtid, j, lane, active_wg, acc);
        }
        if (active_wg) trellis::scale_acc<BOOK, PF_NT>(acc);
    }

    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    bool active_wg = (wg == 0u) || pt.has1;
    u32 ob = pt.ob0 + wg;
    bool order = (flags & PF_ORDER) != 0u, down_bf16 = (flags & PF_DOWN_Y_BF16) != 0u;
    bool fcast = !order && (flags & PF_FCAST) != 0u;
    prim::block_sync();
    if (tid < pt.nr) {
        u32 rid = pt.rids[tid];
        sm.e.rids[tid] = order ? rid : rid / k_top;
        sm.e.wts[tid] = ((flags & PF_W_BF16) != 0u)
            ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
            : reinterpret_cast<const float*>(wts)[rid];
    }
    if (fcast) {
        pf_cast_wait(o, pt.ob0, n);
        if (pt.has1) pf_cast_wait(o, pt.ob0 + 1u, n);
    } else {
        prim::block_sync();
    }
    u32 base_col = (ob << 7u) + (lane << 2u), col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    u64 fcast_off = fcast ? (u64(ob) * (o.rows / o.k_top) * 128ull + (lane << 2u)) : 0ull;
    float sc[4] = {};
    if (active_wg) {
        pf_load_scale4(down_sv, u64(pt.raw) * n + base_col, (flags >> PF_DSV_SHIFT) & 3u, sc);
        if ((flags & PF_HAS_SIGNS_OUT) != 0u) {
            float sg[4];
            trellis::load_e4_as(signs_out, base_col, (flags & PF_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) sc[i] *= sg[i];
        }
    }
    for (u32 half = 0u; half < 2u; half++) {
        u32 r_off = half << 6u;
        if (r_off >= pt.nr) break;
        u32 cnt = min(64u, pt.nr - r_off);
        if (half > 0u) pf_wg_sync(wg);
        if (active_wg) {
#pragma unroll
            for (u32 ti = 0u; ti < 8u; ti++) {
                u32 lr = (ti << 3u) + rc;
                sm.e.out[wg][lr][col] = acc[(half << 3u) + ti][0];
                sm.e.out[wg][lr][col + 8u] = acc[(half << 3u) + ti][2];
                sm.e.out[wg][lr + 1u][col] = acc[(half << 3u) + ti][1];
                sm.e.out[wg][lr + 1u][col + 8u] = acc[(half << 3u) + ti][3];
            }
        }
        pf_wg_sync(wg);
        if (active_wg) {
            for (u32 r = j; r < cnt; r += 8u) {
                u32 sr = r_off + r, tok = sm.e.rids[sr];
                float wt = sm.e.wts[sr], v[4];
                trellis::load4(&sm.e.out[wg][r][lane << 2u], v);
                trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    v[i] *= sc[i];
                    if (down_bf16) v[i] = prim::round_bf16(v[i]);
                }
                float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
                if (order) {
                    pf_order_st(o.pick + (u64(ob) * o.rows + tok) * 128u + (lane << 2u), make_float4(r0, r1, r2, r3));
                    continue;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if ((flags & PF_F16_PICK) != 0u) {
                    u32 h0 = prim::to_fp16x2(r0, r1), h1 = prim::to_fp16x2(r2, r3);
                    u16* hdst = reinterpret_cast<u16*>(o.pick) + fcast_off + u64(tok) * 128ull;
                    asm volatile("red.relaxed.gpu.global.add.noftz.v2.f16x2 [%0], {%1,%2};" :: "l"(hdst), "r"(h0), "r"(h1) : "memory");
                } else if ((flags & PF_BF16_DIRECT) != 0u) {
                    u32 b0 = prim::to_bf16x2(r0, r1), b1 = prim::to_bf16x2(r2, r3);
                    u16* bdst = reinterpret_cast<u16*>(out) + u64(tok) * n + base_col;
                    asm volatile("red.relaxed.gpu.global.add.noftz.v2.bf16x2 [%0], {%1,%2};" :: "l"(bdst), "r"(b0), "r"(b1) : "memory");
                } else {
                    float* dst = fcast ? (o.pick + fcast_off + u64(tok) * 128ull) : (out + u64(tok) * n + base_col);
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
                }
#else
                float* dst = fcast ? (o.pick + fcast_off + u64(tok) * 128ull) : (out + u64(tok) * n + base_col);
                atomicAdd(dst + 0u, r0); atomicAdd(dst + 1u, r1); atomicAdd(dst + 2u, r2); atomicAdd(dst + 3u, r3);
#endif
            }
        }
    }
    if (order) {
        prim::block_sync();
        pf_order_finish(o, pt.ob0, sm.e.rids, pt.nr, out, n, (flags & PF_OUT_BF16) != 0u);
        if (pt.has1) {
            prim::block_sync();
            pf_order_finish(o, pt.ob0 + 1u, sm.e.rids, pt.nr, out, n, (flags & PF_OUT_BF16) != 0u);
        }
    } else if (fcast) {
        prim::block_sync();
    }
}

#define PF_DN_WG2_P const float* down_pre_f, const u8* down_w, const void* down_sv, const void* wts, const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags, const pf_down_tile& pt, pf_down_wg2_smem<2048u>& sm, const pf_order& o
#define PF_DN_WG2_A down_pre_f, down_w, down_sv, wts, signs_out, out, n, ffn, k_top, flags, pt, sm, o

template <u32 K2, u32 BOOK>
static __device__ __noinline__ void pf_down_wg2_run(PF_DN_WG2_P) {
    pf_down_wg2_body<K2, BOOK, 2048u>(PF_DN_WG2_A);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_down_wg2_bits(PF_DN_WG2_P) {
    if constexpr (BOOK == trellis::BOOK_Q7X) {
        if (pt.ek == 3u) pf_down_wg2_run<3u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 4u) pf_down_wg2_run<4u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 5u) pf_down_wg2_run<5u, BOOK>(PF_DN_WG2_A);
        else __trap();
    } else {
        if (pt.ek == 4u) pf_down_wg2_run<4u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 6u) pf_down_wg2_run<6u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 8u) pf_down_wg2_run<8u, BOOK>(PF_DN_WG2_A);
        else __trap();
    }
}

#endif

#endif  // TESSERA_CUDA && PF_WG2
