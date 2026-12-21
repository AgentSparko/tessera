#include <tessera/1/core>
#include <tessera/1/trellis>
#include "moe_decode_common.cuh"
#include "moe_decode_gu.cuh"

#if defined(TESSERA_CUDA)

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1

static __device__ __forceinline__ void dec_load_mid(
    const float* mid_part, float sm_out[8][128], u64 base, u32 j, u32 lane, u32 sk, bool reuse,
    float dst[4]) {
    if (reuse) {
        trellis::load4(&sm_out[j][lane << 2u], dst);
        return;
    }
    dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
    for (u32 s = 0u; s < sk; s++) {
        float4 t = trellis::ld_cg_f4(mid_part + base + u64(s) * 128u);
        dst[0] += t.x; dst[1] += t.y; dst[2] += t.z; dst[3] += t.w;
    }
}

static __device__ __noinline__ void dec_fc1_prep(
    const void* gate_sv, const void* up_sv, const void* down_su, const float* mid_part,
    u32* down_btab, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap, float gate_cap,
    u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab, float sm_out[8][128]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u, plain = (flags & DEC_PLAIN_RELU2) != 0u;
    bool c_one = (flags & DEC_COMPACT_ONE) != 0u, reuse = c_one && sk == 1u;
    bool compact = !grouped || (c_one && nr == 1u);
    u32 bstride = dec_btab_words(grouped);
    float a[4];
    if (j < nr) {
        u64 row = u64(row0) + j;
        u32 base = (c << 7u) + (lane << 2u);
        u64 sv_off = u64(raw) * ffn + base;
        bool in_bf16 = (flags & DEC_INNER_BF16) != 0u;
        float dsu[4];
        dec_load_scale4(down_su, sv_off, (flags >> DEC_DSU_SHIFT) & 3u, dsu);
        if (plain) {
            u64 g0 = ((u64(c) * total_rows + row) * sk) * 128u + (lane << 2u);
            float gv[4], gsc[4];
            dec_load_mid(mid_part, sm_out, g0, j, lane, sk, reuse, gv);
            trellis::wht128(gv, trellis::INV_SQRT128);
            dec_load_scale4(gate_sv, sv_off, (flags >> DEC_GSV_SHIFT) & 3u, gsc);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float r = fmaxf(gv[i] * gsc[i], 0.0f), act = r * r;
                if (in_bf16) act = prim::round_bf16(act);
                a[i] = act * dsu[i];
            }
        } else {
            u64 g0 = ((u64(c) * 2u * total_rows + row) * sk) * 128u + (lane << 2u);
            u64 u0 = (((u64(c) * 2u + 1u) * total_rows + row) * sk) * 128u + (lane << 2u);
            float gv[4], uv[4], gsc[4], usc[4];
            dec_load_mid(mid_part, sm_out, g0, j, lane, sk, reuse && mat_id == 0u, gv);
            dec_load_mid(mid_part, sm_out, u0, j, lane, sk, reuse && mat_id != 0u, uv);
            trellis::wht128(gv, trellis::INV_SQRT128);
            trellis::wht128(uv, trellis::INV_SQRT128);
            dec_load_scale4(gate_sv, sv_off, (flags >> DEC_GSV_SHIFT) & 3u, gsc);
            dec_load_scale4(up_sv, sv_off, (flags >> DEC_USV_SHIFT) & 3u, usc);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) { gv[i] *= gsc[i]; uv[i] *= usc[i]; }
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
                    float half = (gate_cap * tanhf(gv[i] * inv_cap)) * 0.5f;
                    act = (half + half * tanhf(0.5f * gv[i])) * uv[i];
                } else {
                    float t = gclamp ? fminf(gv[i], gate_cap) : gv[i];
                    act = dec_silu(t) * uv[i];
                }
                if (in_bf16) act = prim::round_bf16(act);
                a[i] = act * dsu[i];
            }
        }
        trellis::wht128(a, trellis::INV_SQRT128);
    }
    if (reuse) prim::block_sync();
    if (j < nr) {
        if (!compact) trellis::store_bfrag(sm_btab, j, lane, a);
        else dec_store_compact(sm_btab, lane, a);
    }
    prim::block_sync();
    u32 n_v4 = compact ? 16u : 128u;
    if (tid < n_v4) {
        u32* bdst = down_btab + (u64(slot) * chunks + c) * bstride;
        reinterpret_cast<uint4*>(bdst)[tid] = reinterpret_cast<const uint4*>(sm_btab)[tid];
    }
}

static __device__ __forceinline__ void dec_fc1_arrive(
    const void* gate_sv, const void* up_sv, const void* down_su, const float* mid_part,
    u32* down_btab, u32* cnt, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap,
    float gate_cap, u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab,
    float sm_out[8][128], u32& sm_last) {
    u32 tid = threadIdx.x;
    u32 chunks = ffn >> 7u;
    prim::block_sync();
    if (tid == 0u) {
        u32 cidx = slot * chunks + c;
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        u32 need = ((flags & DEC_PLAIN_RELU2) != 0u) ? sk : (2u * sk);
        sm_last = (done == need) ? 1u : 0u;
        if (sm_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!sm_last) return;
    dec_fc1_prep(gate_sv, up_sv, down_su, mid_part, down_btab, total_rows, ffn, sk, flags, up_cap,
                 gate_cap, c, mat_id, slot, raw, row0, nr, sm_btab, sm_out);
}

template <u32 K2, u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_fc1_body(
    const void* x, const void* signs_in, const u8* w, const u8* mat, const void* su,
    float* mid_part, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c,
    u32 mat_id, u32 sk_idx, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
    dec_fc1_smem<WT_WORDS>& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>, CHUNK = DEC_CHUNK;
    constexpr bool EVICT = DEC_EVICT != 0;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool x_bf16 = (flags & DEC_X_BF16) != 0u;
    bool has_sg = (flags & DEC_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & DEC_SIGNS_IN_BF16) != 0u;
    bool x_rnd = (flags & DEC_X_ROUND_BF16) != 0u;

    u32 blk_per = hidden >> 7u;
    u32 k_per = (blk_per + sk - 1u) / sk;
    u32 k_start = sk_idx * k_per;
    u32 k_end = min(blk_per, k_start + k_per);
    float acc[1][4] = {};
    if (k_start < k_end) {
        bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
        u64 local = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
        u64 sG = (input_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
        const u8* gb = mat + local * TB + u64(k_start) * sG;
        trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);

        u64 su_row = u64(raw) * hidden;
        u32 su_mode = (flags >> (mat_id ? DEC_USU_SHIFT : DEC_GSU_SHIFT)) & 3u;
        bool c_one = (flags & DEC_COMPACT_ONE) != 0u && nr == 1u;
        u32 step_k = c_one ? DEC_COMPACT_CHUNK : CHUNK;
        constexpr bool Q7X = (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM == 0);
        constexpr bool FC1_PAR = (DEC_FC1_PAR != 0) && (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM != 0) && (K2 <= 4u);
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull && (!FC1_PAR || (sG & 15ull) == 0ull);
        u32 nw[Q7X ? 1u : trellis::blk_regs_b<K2, BOOK>]; u32 buf = 0u;
        const u8* wg = nullptr; u64 pol = 0ull; u32 raw_w[Q7X ? trellis::q7x_reg_count<K2> : 1u];
        bool fhi = (tid >= 128u);
        u32 fltid = tid & 127u;
        u32 f_pairs = ((step_k & 1u) == 0u) ? ((k_end - k_start) & ~1u) : 0u;
        const u8* fgb = gb + (fhi ? sG : 0ull);
        if constexpr (Q7X) {
            wg = trellis::q7x_warp_ptr<K2>(gb, j, lane); pol = trellis::q7x_wpol(!EVICT);
            trellis::q7x_load_blk<K2>(wg, lane, pol, raw_w);
        } else if constexpr (FC1_PAR) {
            if (f_pairs > 0u) trellis::blk_load_b<K2, BOOK, EVICT>(fgb, fltid, aligned, nw);
        } else trellis::blk_load_b<K2, BOOK, EVICT>(gb, tid, aligned, nw);
        for (u32 c0 = k_start; c0 < k_end; c0 += step_k) {
            u32 nb = min(step_k, k_end - c0);
            if (c0 > k_start) prim::block_sync();
            u32 wpb = c_one ? 1u : ((nb <= 2u) ? (8u / nb) : 2u);
            u32 sub = j / wpb, r_base = j - sub * wpb;
            if (sub < nb && r_base < nr) {
                u32 col = ((c0 + sub) << 7u) + (lane << 2u);
                float su4[4], sg4[4];
                dec_load_scale4(su, su_row + col, su_mode, su4);
                if (has_sg) trellis::load_e4_as(signs_in, col, sg_bf16, sg4);
                for (u32 r = r_base; r < nr; r += wpb) {
                    u32 xr = (grouped ? sm_rids[r] : slot) / repeat;
                    float v[4];
                    trellis::load_e4_as(x, u64(xr) * hidden + col, x_bf16, v);
                    if (has_sg) {
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) { v[i] *= sg4[i]; if (x_rnd) v[i] = prim::round_bf16(v[i]); }
                    }
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) v[i] *= su4[i];
                    trellis::wht128(v, trellis::INV_SQRT128);
                    if (c_one) dec_store_compact(sm.k.btab + sub * 64u, lane, v);
                    else trellis::store_bfrag(sm.k.btab + sub * 512u, r, lane, v);
                }
            }
            if constexpr (Q7X) {
                prim::block_sync();
                const u32* xb = sm.k.btab + (lane << 1u);
                for (u32 g = 0u; g < nb; g++) {
                    bool has_nxt = (c0 + g + 1u < k_end); if (has_nxt) wg += sG;
                    if (c_one) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg, has_nxt, pol, xb, 64u, lane, wm, raw_w, acc);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg, has_nxt, pol, xb, nb * 512u, lane, wm, raw_w, acc);
                    xb += c_one ? 64u : 512u;
                }
            } else if constexpr (FC1_PAR) {
                const u32* xb = sm.k.btab + (c_one ? 0u : (lane << 1u));
                u32 xstep = c_one ? 64u : 512u;
                u32 g = 0u;
                for (; g + 1u < nb && (c0 - k_start) + g < f_pairs; g += 2u) {
                    u32* w0 = sm.k.wtiles[buf];
                    u32* w1 = w0 + WT_WORDS;
                    trellis::blk_store_b<K2, BOOK>(nw, fltid, fhi ? w1 : w0);
                    prim::block_sync();
                    if ((c0 - k_start) + g + 2u < f_pairs) {
                        fgb += 2ull * sG;
                        trellis::blk_load_b<K2, BOOK, EVICT>(fgb, fltid, aligned, nw);
                    }
                    if (c_one) {
                        dec_mma_compact<K2, BOOK>(w0, xb, j, lane, wm, acc);
                        dec_mma_compact<K2, BOOK>(w1, xb + xstep, j, lane, wm, acc);
                    } else {
                        trellis::blk_mma_b<K2, BOOK, 1u>(w0, xb, nb * 512u, j, wm, acc);
                        trellis::blk_mma_b<K2, BOOK, 1u>(w1, xb + xstep, nb * 512u, j, wm, acc);
                    }
                    xb += 2u * xstep;
                    buf ^= 1u;
                }
                for (; g < nb; g++) {
                    if (g > 0u) prim::block_sync();
                    trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64((c0 - k_start) + g) * sG, tid, aligned, nw);
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[0]);
                    prim::block_sync();
                    if (c_one) dec_mma_compact<K2, BOOK>(sm.k.wtiles[0], xb, j, lane, wm, acc);
                    else trellis::blk_mma_b<K2, BOOK, 1u>(sm.k.wtiles[0], xb, nb * 512u, j, wm, acc);
                    xb += xstep;
                }
            } else {
                const u32* xb = sm.k.btab + (c_one ? 0u : (lane << 1u));
                for (u32 g = 0u; g < nb; g++) {
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[buf]);
                    prim::block_sync();
                    if (c0 + g + 1u < k_end) { gb += sG; trellis::blk_load_b<K2, BOOK, EVICT>(gb, tid, aligned, nw); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
                    dec_mma_sm70<K2, BOOK>(sm.k.wtiles[buf], xb, j, lane, c_one, wm, acc);
#else
                    if (c_one) dec_mma_compact<K2, BOOK>(sm.k.wtiles[buf], xb, j, lane, wm, acc);
                    else trellis::blk_mma_b<K2, BOOK, 1u>(sm.k.wtiles[buf], xb, nb * 512u, j, wm, acc);
#endif
                    xb += c_one ? 64u : 512u;
                    buf ^= 1u;
                }
            }
        }
        trellis::scale_acc<BOOK, 1u>(acc);
    }
    dec_stage_acc(acc, nr, j, lane, sm.out);
    if (j < nr) {
        u32 mats = ((flags & DEC_PLAIN_RELU2) != 0u) ? 1u : 2u;
        u64 mrow = ((u64(c) * mats + mat_id) * total_rows + row0 + j) * sk + sk_idx;
        float v[4];
        trellis::load4(&sm.out[j][lane << 2u], v);
        *reinterpret_cast<float4*>(mid_part + mrow * 128u + (lane << 2u)) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <u32 K2, u32 BOOK>
struct dec_fc1_run {
    static __device__ __noinline__ void run(
        const void* x, const void* signs_in, const u8* w, const u8* mat, const void* su,
        float* mid_part, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c,
        u32 mat_id, u32 sk_idx, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
        dec_fc1_smem<trellis::runtime_words>& sm) {
        dec_fc1_body<K2, BOOK, trellis::runtime_words>(x, signs_in, w, mat, su, mid_part, total_rows, hidden, ffn,
                                      repeat, sk, flags, c, mat_id, sk_idx, slot, raw, row0, nr,
                                      sm_rids, sm);
    }
};

#define DEC_FC1_ARGS                                                                             \
    const void* x, const u32* meta, const u8* gate_w, const void* gate_su, const void* gate_sv,  \
    const u8* up_w, const void* up_su, const void* up_sv, const void* down_su,                   \
    const void* signs_in, u32* down_btab, float* mid_part, u32* cnt, u32 total_rows, u32 hidden, \
    u32 ffn, u32 count, u32 repeat, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2, u32 ubook,   \
    u32 flags, float up_cap, float gate_cap

static __device__ __forceinline__ bool dec_fc1_setup(
    const u32* meta, const u8* gate_w, const void* gate_su, const u8* up_w, const void* up_su,
    u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2,
    u32 ubook, u32 flags, u32& c, u32& mat_id, u32& sk_idx, u32& slot, u32& book, const u8*& w,
    const void*& su, u32 sm_rids[8], dec_slot& ds) {
    u32 chunks = ffn >> 7u;
    bool plain = (flags & DEC_PLAIN_RELU2) != 0u;
    u32 n_cm = plain ? chunks : (chunks * 2u);
    sk_idx = blockIdx.x / n_cm;
    if (sk_idx >= sk) return false;
    u32 cm = blockIdx.x - sk_idx * n_cm;
    c = plain ? cm : (cm % chunks);
    mat_id = plain ? 0u : (cm / chunks);
    slot = blockIdx.y;
    w = mat_id ? up_w : gate_w;
    su = mat_id ? up_su : gate_su;
    u32 k2 = mat_id ? uk2 : gk2;
    book = mat_id ? ubook : gbook;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    return dec_resolve_slot(w, meta, slot, c == 0u && sk_idx == 0u, total_rows, ffn, hidden, count,
                            first, k2, book, grouped, sm_rids, ds);
}

#define DEC_FC1_KERNEL(NAME, BLK, WW, GK2, GBOOK, UK2, UBOOK, CALL)                             \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_FC1_ARGS) {          \
        TESSERA_PDL(); (void)gk2; (void)gbook; (void)uk2; (void)ubook;                           \
        __shared__ dec_fc1_smem<WW> sm; __shared__ u32 sm_rids[8]; __shared__ u32 sm_last;       \
        u32 c, mat_id, sk_idx, slot, book; const u8* w; const void* su; dec_slot ds;             \
        if (!dec_fc1_setup(meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count,   \
                           first, sk, GK2, GBOOK, UK2, UBOOK, flags, c, mat_id, sk_idx, slot,    \
                           book, w, su, sm_rids, ds)) return;                                    \
        CALL;                                                                                    \
        dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk,   \
                       flags, up_cap, gate_cap, c, mat_id, slot, ds.raw, ds.row0, ds.nr,         \
                       sm.k.btab, sm.out, sm_last);                                              \
    }
#define DEC_FC1_DISPATCH(NAME, BLK, GBOOK, UBOOK, CALL)                                          \
    DEC_FC1_KERNEL(NAME, BLK, trellis::runtime_words, gk2, GBOOK, uk2, UBOOK, CALL)
#define DEC_FC1_CALL_ARGS                                                                        \
    x, signs_in, w, ds.mat, su, mid_part, total_rows, hidden, ffn, repeat, sk, flags, c, mat_id, \
    sk_idx, slot, ds.raw, ds.row0, ds.nr, sm_rids, sm
#if !defined(DEC_ONLY_K2_GEN)
#define DEC_FC1_FAST(NAME, K2, BOOK, WT_WORDS, BLK)                                              \
    DEC_FC1_KERNEL(NAME, BLK, WT_WORDS, K2, BOOK, K2, BOOK,                                      \
                   (dec_fc1_body<K2, BOOK, WT_WORDS>(DEC_FC1_CALL_ARGS)))

// Fused decode split-K gate, up, and activation prep.
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 0 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mcg_v3), DEC_ONLY_K2, trellis::BOOK_MCG, 256u * DEC_ONLY_K2, (DEC_ONLY_K2 == 8 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mul1_v3), DEC_ONLY_K2, trellis::BOOK_MUL1, 256u * DEC_ONLY_K2, (DEC_ONLY_K2 == 8 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmcgx_v3), DEC_ONLY_K2, trellis::BOOK_PMCGX, 256u * DEC_ONLY_K2, (DEC_ONLY_K2 == 8 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 3))
DEC_FC1_FAST(dec_fc1_k1p5_pmul1x_f16_v3, 3u, trellis::BOOK_PMUL1X_F16, 768u, DEC_FC1_K3_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmul1x_f16_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X_F16,
             256u * DEC_ONLY_K2, DEC_FC1_K3_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 9))
DEC_FC1_FAST(dec_fc1_k4p5_pmul1x_f16_v3, 9u, trellis::BOOK_PMUL1X_F16, 2304u, DEC_GEN_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmul1x_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X,
             256u * DEC_ONLY_K2, (DEC_ONLY_K2 == 8 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 5 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mul1_f16_v3), DEC_ONLY_K2, trellis::BOOK_MUL1_F16,
             256u * DEC_ONLY_K2, (DEC_ONLY_K2 >= 10 ? DEC_GEN_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_, DEC_Q7X_TAG, _q7x_v3), DEC_ONLY_K2, trellis::BOOK_Q7X,
             DEC_Q7X_WT(DEC_ONLY_K2), DEC_FC1_K3_BLK)
#endif
#undef DEC_FC1_FAST

#define DEC_FC1_BOOK(NAME, BLK, B) DEC_FC1_DISPATCH(NAME, BLK, B, B, (trellis::by_width<dec_fc1_run, B>(ds.ek, DEC_FC1_CALL_ARGS)))
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 1 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_mul1_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK), trellis::BOOK_MUL1)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 2 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_pmcgx_v3, DEC_PMCGX_BLK, trellis::BOOK_PMCGX)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 4 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_pmul1x_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK), trellis::BOOK_PMUL1X)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 6 && !defined(DEC_ONLY_K2))
DEC_FC1_DISPATCH(dec_fc1_q7x_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK),
                 trellis::BOOK_Q7X, trellis::BOOK_Q7X, (trellis::by_q7x<dec_fc1_run>(ds.ek, DEC_FC1_CALL_ARGS)))
#endif
#undef DEC_FC1_BOOK
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 0 && !defined(DEC_ONLY_K2))
DEC_FC1_DISPATCH(dec_fc1_gen_v3, DEC_GEN_BLK, gbook, ubook,
                 (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_fc1_run>(ds.ek, DEC_FC1_CALL_ARGS)
                                            : trellis::by_book<dec_fc1_run>(ds.ek, book, DEC_FC1_CALL_ARGS)))
#endif
#else
DEC_FC1_DISPATCH(dec_fc1_k2_gen_v3, DEC_GEN_BLK, gbook, ubook,
                 (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_fc1_run>(ds.ek, DEC_FC1_CALL_ARGS)
                                            : trellis::by_book<dec_fc1_run, true>(ds.ek, book, DEC_FC1_CALL_ARGS)))
#endif
#undef DEC_FC1_DISPATCH
#undef DEC_FC1_KERNEL
#undef DEC_FC1_CALL_ARGS
#endif // FC1

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3

// Atomic mix: first launch zeroes the token rows.
static __device__ __forceinline__ bool dec_maybe_zero(
    float* out, u32 total_rows, u32 k_top, u32 out_dim, u32 flags) {
    if ((flags & DEC_ZERO_PHASE) == 0u) return false;
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 n_v4 = (u64(total_rows / k_top) * out_dim) >> 2u;
    if (idx < n_v4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(reinterpret_cast<uint4*>(out) + idx), "r"(0u), "r"(0u), "r"(0u), "r"(0u)
                     : "memory");
#else
        reinterpret_cast<float4*>(out)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
    }
    return true;
}

static __device__ __forceinline__ void dec_store4(void* dst, u64 off, const float v[4], bool bf16) {
    if (bf16) *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(dst) + off) =
        make_uint2(prim::to_bf16x2(v[0], v[1]), prim::to_bf16x2(v[2], v[3]));
    else *reinterpret_cast<float4*>(reinterpret_cast<float*>(dst) + off) = make_float4(v[0], v[1], v[2], v[3]);
}

static __device__ __noinline__ void dec_fixed_mix_reduce(
    const void* pick_buf, const void* wts, float* out, u32 out_dim, u32 k_top, u32 flags,
    u32 ob, u32 tok, u32 lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.gpu;" ::: "memory");
#else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
    u32 base = (ob << 7u) + (lane << 2u), base_rid = tok * k_top;
    bool w_bf16 = (flags & DEC_W_BF16) != 0u, y_bf16 = (flags & DEC_DOWN_Y_BF16) != 0u;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 ki = 0u; ki < k_top; ki++) {
        u32 r_i = base_rid + ki;
        float wt = w_bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[r_i])
                          : reinterpret_cast<const float*>(wts)[r_i];
        u64 off = u64(r_i) * out_dim + base;
        float4 p;
        if (y_bf16) {
            uint2 b2;
            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(b2.x), "=r"(b2.y)
                         : "l"(reinterpret_cast<const u16*>(pick_buf) + off));
            p = make_float4(prim::from_bf16(u16(b2.x)), prim::from_bf16(u16(b2.x >> 16u)),
                            prim::from_bf16(u16(b2.y)), prim::from_bf16(u16(b2.y >> 16u)));
        } else {
            p = trellis::ld_cg_f4(reinterpret_cast<const float*>(pick_buf) + off);
        }
        s[0] = fmaf(p.x, wt, s[0]); s[1] = fmaf(p.y, wt, s[1]);
        s[2] = fmaf(p.z, wt, s[2]); s[3] = fmaf(p.w, wt, s[3]);
    }
    dec_store4(out, u64(tok) * out_dim + base, s, (flags & DEC_OUT_BF16) != 0u);
}

static __device__ __forceinline__ void dec_fixed_mix_arrive(
    const void* pick_buf, const void* wts, float* out, u32* cnt, u32 out_dim, u32 k_top,
    u32 flags, u32 ob, u32 rid, u32 lane) {
    __syncwarp();
    u32 tok = rid / k_top, last = 0u;
    if (lane == 0u) {
        u32 cidx = tok * (out_dim >> 7u) + ob, old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt + cidx) : "memory");
        last = (old + 1u == k_top) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    if (__shfl_sync(0xFFFFFFFFu, last, 0) != 0u)
        dec_fixed_mix_reduce(pick_buf, wts, out, out_dim, k_top, flags, ob, tok, lane);
}

// Off-rank picks get zero rows, so the sum skips them.
template <bool DUAL>
static __device__ __forceinline__ void dec_zero_off(
    const u32* meta, const void* wts, float* out, void* pick_buf, u32* cnt, u32 total_rows,
    u32 out_dim, u32 count, u32 k_top, u32 first, u32 flags) {
    u32 ob0 = DUAL ? (blockIdx.x << 1u) : blockIdx.x, slot = blockIdx.y, n_ob = out_dim >> 7u;
    if ((flags & (DEC_NO_MIX | DEC_FIXED_MIX)) == 0u || ob0 >= n_ob) return;
    u32 nr = 1u;
    const u32* rids = nullptr;
    if ((flags & DEC_GROUPED) != 0u) {
        if (slot >= meta[0]) return;
        u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
        const u32* td = meta + 1u + 3u * slot;
        if (td[0] < count) return;
        rids = meta + 1u + 3u * max_t + td[1];
        nr = td[2];
    } else {
        if (slot >= total_rows) return;
        u32 raw = meta[slot];
        if (raw >= first && raw - first < count) return;
    }
    if ((flags & DEC_FIXED_MIX) != 0u) {
        u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        if (j < nr) {
            u32 rid = rids != nullptr ? rids[j] : slot, n_pass = (DUAL && ob0 + 1u < n_ob) ? 2u : 1u;
            bool y_bf16 = (flags & DEC_DOWN_Y_BF16) != 0u;
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 p = 0u; p < n_pass; p++) {
                u32 ob = ob0 + p;
                dec_store4(pick_buf, u64(rid) * out_dim + (ob << 7u) + (lane << 2u), z, y_bf16);
                dec_fixed_mix_arrive(pick_buf, wts, out, cnt, out_dim, k_top, flags, ob, rid, lane);
            }
        }
        return;
    }
    u32 cols = (DUAL && ob0 + 1u < n_ob) ? 256u : 128u;
    bool bf16 = (flags & DEC_OUT_BF16) != 0u;
    if ((flags & DEC_DOWN_COMPACT_ONE) != 0u && (reinterpret_cast<u64>(out) & 15ull) == 0ull &&
        (out_dim & 7u) == 0u) {
        u32 vpr = bf16 ? (cols >> 3u) : (cols >> 2u);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (u32 i = threadIdx.x; i < nr * vpr; i += DEC_THREADS) {
            u32 r = i / vpr, v = i - r * vpr, rid = rids != nullptr ? rids[r] : slot;
            u64 off = (u64(rid) * out_dim + (ob0 << 7u)) >> (bf16 ? 3u : 2u);
            reinterpret_cast<uint4*>(out)[off + v] = z;
        }
        return;
    }
    for (u32 i = threadIdx.x; i < nr * cols; i += DEC_THREADS) {
        u32 rid = rids != nullptr ? rids[i / cols] : slot;
        u64 off = u64(rid) * out_dim + (ob0 << 7u) + i % cols;
        if (bf16) reinterpret_cast<u16*>(out)[off] = 0u;
        else out[off] = 0.0f;
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_down_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, bool grouped,
    const trellis::word_map& wm, float acc[1][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    dec_mma_sm70<K2, BOOK>(wtiles, grouped ? (btab + (lane << 1u)) : btab, j, lane, !grouped, wm, acc);
#else
    if (grouped) trellis::blk_mma_b<K2, BOOK, 1u>(wtiles, btab + (lane << 1u), 512u, j, wm, acc);
    else dec_mma_compact<K2, BOOK>(wtiles, btab, j, lane, wm, acc);
#endif
}

static __device__ __forceinline__ void dec_down_epilogue(
    const float acc[1][4], const void* down_sv, const void* signs_out, const void* wts,
    float* out, void* pick_buf, u32* cnt, u32 out_dim, u32 k_top, u32 flags, u32 slot, u32 ob,
    u32 raw, u32 nr, const u32 sm_rids[8], u32 j, u32 lane, float sm_out[8][128]) {
    dec_stage_acc(acc, nr, j, lane, sm_out);
    if (j >= nr) return;
    u32 base = (ob << 7u) + (lane << 2u);
    float v[4], sv[4];
    trellis::load4(&sm_out[j][lane << 2u], v);
    trellis::wht128(v, trellis::INV_SQRT128);
    dec_load_scale4(down_sv, u64(raw) * out_dim + base, (flags >> DEC_DSV_SHIFT) & 3u, sv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    if ((flags & DEC_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        trellis::load_e4_as(signs_out, base, (flags & DEC_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    bool grouped = (flags & DEC_GROUPED) != 0u;
    u32 rid = grouped ? sm_rids[j] : slot;
    if ((flags & DEC_NO_MIX) != 0u) {
        dec_store4(out, u64(rid) * out_dim + base, v, (flags & DEC_OUT_BF16) != 0u);
        return;
    }
    if ((flags & DEC_FIXED_MIX) != 0u) {
        dec_store4(pick_buf, u64(rid) * out_dim + base, v, (flags & DEC_DOWN_Y_BF16) != 0u);
        dec_fixed_mix_arrive(pick_buf, wts, out, cnt, out_dim, k_top, flags, ob, rid, lane);
        return;
    }
    if ((flags & DEC_DOWN_Y_BF16) != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
    }
    u32 tok = rid / k_top;
    float wt = ((flags & DEC_W_BF16) != 0u)
                   ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
                   : reinterpret_cast<const float*>(wts)[rid];
    float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
    float* dst = out + u64(tok) * out_dim + base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
    atomicAdd(dst + 0u, r0);
    atomicAdd(dst + 1u, r1);
    atomicAdd(dst + 2u, r2);
    atomicAdd(dst + 3u, r3);
#endif
}

template <u32 K2, u32 BOOK, u32 WT_WORDS, bool PRELOAD>
static __device__ __forceinline__ void dec_down_par(
    const u8* base0, const u32* bbase, u64 sG, u32 bstride, u32 blk_chunks, u32 chunks, u32 n_v4,
    bool hi, u32 ltid, bool aln_p, bool compact, u32 j, u32 lane, const trellis::word_map& wm,
    dec_down_smem<WT_WORDS>& sm, float acc0[1][4]) {
    constexpr u32 S = DEC_WIDE_PAR ? 2u : 1u, STEP = 2u * S;
    constexpr bool EVICT = DEC_EVICT != 0;
    u32 nw[S][trellis::blk_regs_b<K2, BOOK>];
    uint4 bv[PRELOAD ? 1u : S];
    if constexpr (PRELOAD) {
        u32 ck = threadIdx.x >> 4u, sub = threadIdx.x & 15u;
        if (ck < chunks) {
            reinterpret_cast<uint4*>(sm.k.btab[0] + ck * 64u)[sub] =
                reinterpret_cast<const uint4*>(bbase + u64(ck) * bstride)[sub];
        }
    }
    const u8* gb = base0 + (hi ? sG : 0ull);
#pragma unroll
    for (u32 q = 0u; q < S; q++) {
        trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64(2u * q) * sG, ltid, aln_p, nw[q]);
        if constexpr (!PRELOAD) {
            bv[q] = (ltid < n_v4)
                ? reinterpret_cast<const uint4*>(bbase + u64(2u * q + u32(hi)) * bstride)[ltid]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    u32 bbuf = 0u;
    for (u32 c = 0u; c < blk_chunks; c += STEP) {
        u32* w0 = sm.k.wtiles[bbuf];
        u32* b0 = sm.k.btab[bbuf];
#pragma unroll
        for (u32 q = 0u; q < S; q++) {
            trellis::blk_store_b<K2, BOOK>(nw[q], ltid, w0 + (2u * q + u32(hi)) * WT_WORDS);
            if constexpr (!PRELOAD) {
                if (ltid < n_v4) reinterpret_cast<uint4*>(b0 + (2u * q + u32(hi)) * 512u)[ltid] = bv[q];
            }
        }
        prim::block_sync();
        if (c + STEP < blk_chunks) {
            gb += u64(STEP) * sG;
#pragma unroll
            for (u32 q = 0u; q < S; q++) {
                trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64(2u * q) * sG, ltid, aln_p, nw[q]);
                if constexpr (!PRELOAD) {
                    if (ltid < n_v4) {
                        bv[q] = reinterpret_cast<const uint4*>(
                            bbase + u64(c + STEP + 2u * q + u32(hi)) * bstride)[ltid];
                    }
                }
            }
        }
#pragma unroll
        for (u32 m = 0u; m < STEP; m++) {
            if constexpr (PRELOAD) {
                dec_mma_compact<K2, BOOK>(w0 + m * WT_WORDS, sm.k.btab[0] + (c + m) * 64u, j, lane, wm, acc0);
            } else {
                dec_down_mma<K2, BOOK>(w0 + m * WT_WORDS, b0 + m * 512u, j, lane, !compact, wm, acc0);
            }
        }
        bbuf ^= 1u;
    }
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_body(
    const u32* down_btab, const u8* down_w, const u8* mat, const void* down_sv, const void* wts,
    const void* signs_out, float* out, void* pick_buf, u32* cnt, u32 out_dim, u32 ffn, u32 k_top,
    u32 flags, u32 ob0, bool has1, u32 slot, u32 raw, u32 nr, const u32 sm_rids[8],
    dec_down_smem<WT_WORDS>& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    constexpr bool EVICT = DEC_EVICT != 0;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool input_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(out_dim >> 1u) : 64ull) * u64(TB);
    u64 local0 = input_side ? (u64(ob0) * 64u) : (u64(ob0) * (ffn >> 1u));
    const u8* base0 = mat + local0 * TB;
    bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);
    u32 bstride = dec_btab_words(grouped);
    bool c_one = (flags & DEC_DOWN_COMPACT_ONE) != 0u;
    bool compact = !grouped || (c_one && nr == 1u);
    u32 n_v4 = compact ? 16u : 128u;
    const u32* bbase = down_btab + u64(slot) * chunks * bstride;

    uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!(DEC_DOWN_PAR != 0 && BOOK == trellis::BOOK_Q7X && DEC_Q7X_SMEM != 0 && K2 <= 4u && !DUAL)) {
        if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase)[tid];
    }
    u32 ob1 = ob0 + 1u;
    u64 local1 = (DUAL && has1) ? (input_side ? (u64(ob1) * 64u) : (u64(ob1) * (ffn >> 1u))) : local0;
    const u8* gb0 = base0;
    const u8* gb1 = mat + local1 * TB;
    float acc0[1][4] = {}, acc1[1][4] = {};
    u32 bbuf = 0u;
    if constexpr (BOOK == trellis::BOOK_Q7X && DEC_Q7X_SMEM == 0) {
        (void)aln0;
        const u8* wg0 = trellis::q7x_warp_ptr<K2>(gb0, j, lane);
        const u8* wg1 = trellis::q7x_warp_ptr<K2>(gb1, j, lane);
        u64 pol = trellis::q7x_wpol(!EVICT);
        u32 raw_w[trellis::q7x_reg_count<K2>];
        trellis::q7x_load_blk<K2>(wg0, lane, pol, raw_w);
        for (u32 c = 0u; c < chunks; c++) {
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            bool more = (c + 1u < chunks);
            if (more && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bstride)[tid];
            }
            const u32* xb = sm.k.btab[bbuf] + (lane << 1u);
            if constexpr (DUAL) {
                if (has1) {
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg1, true, pol, xb, 64u, lane, wm, raw_w, acc0);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg1, true, pol, xb, 512u, lane, wm, raw_w, acc0);
                    wg1 += sG;
                    if (more) wg0 += sG;
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc1);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc1);
                } else {
                    if (more) wg0 += sG;
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc0);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc0);
                }
            } else {
                if (more) wg0 += sG;
                if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc0);
                else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc0);
            }
            bbuf ^= 1u;
        }
    } else if constexpr (DEC_DOWN_PAR != 0 && !DUAL && BOOK == trellis::BOOK_Q7X && DEC_Q7X_SMEM != 0 && K2 <= 4u) {
        constexpr u32 STEP = DEC_WIDE_PAR ? 4u : 2u;
        bool hi = (tid >= 128u), aln_p = aln0 && ((sG & 15ull) == 0ull);
        u32 ltid = tid & 127u, blk_chunks = chunks & ~(STEP - 1u);
        if (blk_chunks > 0u) {
            if (DEC_WIDE_PAR && compact && chunks <= 16u) {
                dec_down_par<K2, BOOK, WT_WORDS, true>(
                    base0, bbase, sG, bstride, blk_chunks, chunks, n_v4, hi, ltid, aln_p, compact,
                    j, lane, wm, sm, acc0);
            } else {
                dec_down_par<K2, BOOK, WT_WORDS, false>(
                    base0, bbase, sG, bstride, blk_chunks, chunks, n_v4, hi, ltid, aln_p, compact,
                    j, lane, wm, sm, acc0);
            }
        }
        u32 nw_tail[trellis::blk_regs_b<K2, BOOK>];
        for (u32 c = blk_chunks; c < chunks; c++) {
            if (blk_chunks > 0u || c > blk_chunks) prim::block_sync();
            trellis::blk_load_b<K2, BOOK, EVICT>(base0 + u64(c) * sG, tid, aln0, nw_tail);
            if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase + u64(c) * bstride)[tid];
            trellis::blk_store_b<K2, BOOK>(nw_tail, tid, sm.k.wtiles[0]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[0])[tid] = b4;
            prim::block_sync();
            dec_down_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab[0], j, lane, !compact, wm, acc0);
        }
    } else {
        u32 nw[trellis::blk_regs_b<K2, BOOK>];
        trellis::blk_load_b<K2, BOOK, EVICT>(base0, tid, aln0, nw);
        bool aln1 = DUAL && has1 && ((reinterpret_cast<u64>(gb1) & 15ull) == 0ull);
        for (u32 c = 0u; c < chunks; c++) {
            u32 wslot = DUAL ? 0u : bbuf;
            trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[wslot]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            if (DUAL && has1) {
                trellis::blk_load_b<K2, BOOK, EVICT>(gb1, tid, aln1, nw);
                gb1 += sG;
            } else if (c + 1u < chunks) {
                gb0 += sG;
                trellis::blk_load_b<K2, BOOK, EVICT>(gb0, tid, aln0, nw);
            }
            if (c + 1u < chunks && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bstride)[tid];
            }
            dec_down_mma<K2, BOOK>(sm.k.wtiles[wslot], sm.k.btab[bbuf], j, lane, !compact, wm, acc0);
            if constexpr (DUAL) {
                if (has1) {
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[1]);
                    prim::block_sync();
                    if (c + 1u < chunks) {
                        gb0 += sG;
                        trellis::blk_load_b<K2, BOOK, EVICT>(gb0, tid, aln0, nw);
                    }
                    dec_down_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab[bbuf], j, lane, !compact, wm, acc1);
                } else if (c + 1u < chunks) {
                    prim::block_sync();
                }
            }
            bbuf ^= 1u;
        }
    }
    trellis::scale_acc<BOOK, 1u>(acc0);
    dec_down_epilogue(acc0, down_sv, signs_out, wts, out, pick_buf, cnt, out_dim, k_top, flags,
                      slot, ob0, raw, nr, sm_rids, j, lane, sm.out);
    if constexpr (DUAL) {
        if (has1) {
            trellis::scale_acc<BOOK, 1u>(acc1);
            dec_down_epilogue(acc1, down_sv, signs_out, wts, out, pick_buf, cnt, out_dim, k_top,
                              flags, slot, ob1, raw, nr, sm_rids, j, lane, sm.out);
        }
    }
}

template <bool DUAL>
struct dec_down_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const u32* down_btab, const u8* down_w, const u8* mat, const void* down_sv,
            const void* wts, const void* signs_out, float* out, void* pick_buf, u32* cnt,
            u32 out_dim, u32 ffn, u32 k_top, u32 flags, u32 ob0, bool has1, u32 slot, u32 raw,
            u32 nr, const u32 sm_rids[8], dec_down_smem<trellis::runtime_words>& sm) {
            dec_down_body<K2, BOOK, DUAL, trellis::runtime_words>(down_btab, down_w, mat, down_sv, wts, signs_out,
                                                 out, pick_buf, cnt, out_dim, ffn, k_top, flags,
                                                 ob0, has1, slot, raw, nr, sm_rids, sm);
        }
    };
};

#define DEC_DOWN_ARGS                                                                            \
    const u32* down_btab, const u32* meta, const u8* down_w, const void* down_sv,                \
    const void* wts, const void* signs_out, float* out, void* pick_buf, u32* cnt,                \
    u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 k_top, u32 first, u32 k2, u32 book,     \
    u32 flags

template <bool DUAL>
static __device__ __forceinline__ bool dec_down_setup(
    const u32* meta, const u8* down_w, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,
    u32 k2, u32 book, u32 flags, u32& ob0, bool& has1, u32& slot, u32 sm_rids[8], dec_slot& ds) {
    u32 n_ob = out_dim >> 7u;
    ob0 = DUAL ? (blockIdx.x << 1u) : blockIdx.x;
    has1 = DUAL && (ob0 + 1u) < n_ob;
    if (ob0 >= n_ob) return false;
    slot = blockIdx.y;
    return dec_resolve_slot(down_w, meta, slot, ob0 == 0u, total_rows, out_dim, ffn, count, first,
                            k2, book, (flags & DEC_GROUPED) != 0u, sm_rids, ds);
}

#define DEC_DOWN_KERNEL(NAME, DUAL, K2ARG, BOOKARG, WW, BLK, CALL)                              \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_DOWN_ARGS) {         \
        TESSERA_PDL(); (void)k2; (void)book;                                                     \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_down_smem<WW> sm; __shared__ u32 sm_rids[8];                              \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, K2ARG,   \
                                  BOOKARG, flags, ob0, has1, slot, sm_rids, ds)) {               \
            dec_zero_off<DUAL>(meta, wts, out, pick_buf, cnt, total_rows, out_dim, count, k_top, \
                               first, flags);                                                    \
            return;                                                                              \
        }                                                                                        \
        CALL;                                                                                    \
    }
#define DEC_DOWN_CALL_ARGS                                                                       \
    down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, pick_buf, cnt, out_dim, ffn, k_top, \
    flags, ob0, has1, slot, ds.raw, ds.nr, sm_rids, sm
#define DEC_DOWN_FAST(NAME, K2, BOOK, DUAL, WT_WORDS)                                            \
    DEC_DOWN_KERNEL(NAME, DUAL, K2, BOOK, WT_WORDS, ((K2) >= 10u ? DEC_GEN_BLK : DEC_K3_BLK),    \
                    (dec_down_body<K2, BOOK, DUAL, WT_WORDS>(DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_WRAP(NAME, DUAL, BOOKARG, BLK, CALL)                                            \
    DEC_DOWN_KERNEL(NAME, DUAL, k2, BOOKARG, trellis::runtime_words, BLK, CALL)
#define DEC_DOWN_BOOK(NAME, BOOK, DUAL, BLK)                                                     \
    DEC_DOWN_WRAP(NAME, DUAL, BOOK, BLK, (trellis::by_width<dec_down_run<DUAL>::at, BOOK>(ds.ek, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_Q7X(NAME, DUAL, BLK)                                                            \
    DEC_DOWN_WRAP(NAME, DUAL, trellis::BOOK_Q7X, BLK, (trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_GEN(NAME, DUAL)                                                                 \
    DEC_DOWN_WRAP(NAME, DUAL, book, DEC_GEN_BLK, (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS) : trellis::by_book<dec_down_run<DUAL>::at>(ds.ek, book, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_K2_GEN(NAME, DUAL)                                                              \
    DEC_DOWN_WRAP(NAME, DUAL, book, DEC_GEN_BLK, (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS) : trellis::by_book<dec_down_run<DUAL>::at, true>(ds.ek, book, DEC_DOWN_CALL_ARGS)))

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2
#define DEC_DN_S(...) __VA_ARGS__
#else
#define DEC_DN_S(...)
#endif
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 3
#define DEC_DN_D(...) __VA_ARGS__
#else
#define DEC_DN_D(...)
#endif
#if !defined(DEC_ONLY_K2_GEN)
#define DEC_DN_EMIT(S, K2, B, W) DEC_DN_S(DEC_DOWN_FAST(dec_down_s_##S, K2, B, false, W)) DEC_DN_D(DEC_DOWN_FAST(dec_down_d_##S, K2, B, true, W))
#define DEC_DN_BOOK2(T, B, SBLK, DBLK) DEC_DN_S(DEC_DOWN_BOOK(dec_down_s_##T##_v3, B, false, SBLK)) DEC_DN_D(DEC_DOWN_BOOK(dec_down_d_##T##_v3, B, true, DBLK))
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 0 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mcg_v3), DEC_ONLY_K2, trellis::BOOK_MCG, 256u * DEC_ONLY_K2)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mul1_v3), DEC_ONLY_K2, trellis::BOOK_MUL1, 256u * DEC_ONLY_K2)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmcgx_v3), DEC_ONLY_K2, trellis::BOOK_PMCGX, 256u * DEC_ONLY_K2)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 3))
DEC_DN_EMIT(k1p5_pmul1x_f16_v3, 3u, trellis::BOOK_PMUL1X_F16, 768u)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmul1x_f16_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X_F16, 256u * DEC_ONLY_K2)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 9))
DEC_DN_EMIT(k4p5_pmul1x_f16_v3, 9u, trellis::BOOK_PMUL1X_F16, 2304u)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmul1x_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X, 256u * DEC_ONLY_K2)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 5 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mul1_f16_v3), DEC_ONLY_K2, trellis::BOOK_MUL1_F16, 256u * DEC_ONLY_K2)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(DEC_Q7X_TAG, _q7x, _v3), DEC_ONLY_K2, trellis::BOOK_Q7X,
             DEC_Q7X_WT(DEC_ONLY_K2))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 1 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(mul1, trellis::BOOK_MUL1, DEC_PMUL1X_BLK, DEC_PMUL1X_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 2 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(pmcgx, trellis::BOOK_PMCGX, DEC_PMCGX_BLK, DEC_PMCGX_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 4 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(pmul1x, trellis::BOOK_PMUL1X, DEC_K3_BLK, DEC_PMUL1X_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 6 && !defined(DEC_ONLY_K2))
DEC_DN_S(DEC_DOWN_Q7X(dec_down_s_q7x_v3, false, DEC_K3_BLK)) DEC_DN_D(DEC_DOWN_Q7X(dec_down_d_q7x_v3, true, DEC_PMUL1X_BLK))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 0 && !defined(DEC_ONLY_K2))
DEC_DN_S(DEC_DOWN_GEN(dec_down_s_gen_v3, false)) DEC_DN_D(DEC_DOWN_GEN(dec_down_d_gen_v3, true))
#endif
#else
// Fused decode down/Mix for half-bit forms.
DEC_DN_S(DEC_DOWN_K2_GEN(dec_down_s_k2_gen_v3, false)) DEC_DN_D(DEC_DOWN_K2_GEN(dec_down_d_k2_gen_v3, true))
#endif

#endif // DOWN

#endif
