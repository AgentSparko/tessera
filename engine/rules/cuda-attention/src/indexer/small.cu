// Query-tiled indexer kernels for 4 and 8 heads.
#if defined(TESSERA_CUDA)

static __device__ __forceinline__ void idx_qt_small_store_pair(
    mma::y_t* out, u64 out_off, u32 j0, u32 j_end, u32 my_to, u32 g_loc, u32 t, float q0, float q1) {
    u32 c = ((g_loc & 1u) << 1u) | (g_loc >> 1u);
    u32 k0 = j0 + (c << 3u) + (t << 1u);
    float neg = attn_neg_inf();
    if (k0 + 1u < j_end && ((out_off + k0) & 1ull) == 0ull) {
        idx_store_y2(out + out_off + k0, (k0 < my_to) ? q0 : neg,
                     (k0 + 1u < my_to) ? q1 : neg);
    } else {
        if (k0 < j_end) mma::store_y(out, out_off + k0, (k0 < my_to) ? q0 : neg);
        if (k0 + 1u < j_end) mma::store_y(out, out_off + k0 + 1u, (k0 + 1u < my_to) ? q1 : neg);
    }
}

template <u32 H>
static __device__ __forceinline__ void idx_qt_small_reduce_store(
    const float acc[8], mma::y_t* out, u64 out_off, u32 j0, u32 j_end,
    u32 my_to, bool row_active, u32 g, u32 t) {
    bool hi1 = (g & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (g & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    if constexpr (H == 8u) {
        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);
        if (g >= 4u) return;
    }
    if (row_active) idx_qt_small_store_pair(out, out_off, j0, j_end, my_to, g & 3u, t, q0, q1);
}

static __device__ __forceinline__ void idx_qt_small_acc4(
    float lo[4], float hi[4], const float s0[4], const float s1[4], float w0, float w1) {
    lo[0] = fmaxf(s0[0], 0.f) * w0; lo[1] = fmaxf(s0[1], 0.f) * w0;
    lo[2] = fmaxf(s1[0], 0.f) * w0; lo[3] = fmaxf(s1[1], 0.f) * w0;
    hi[0] = fmaxf(s0[2], 0.f) * w1; hi[1] = fmaxf(s0[3], 0.f) * w1;
    hi[2] = fmaxf(s1[2], 0.f) * w1; hi[3] = fmaxf(s1[3], 0.f) * w1;
}

struct alignas(16) idx_qt_small_hdr {
    u32 max_to, n_groups, j_begin, j_end;
    u32 grp_slot[32], grp_mask[32], grp_lim[32], row_to[32];
};
static_assert(sizeof(idx_qt_small_hdr) == 528u, "idx_qt_small_hdr size mismatch");

template <u32 H>
static __device__ __forceinline__ bool idx_qt_init_small(
    idx_qt_small_hdr& h, const idx_qt_args& a, u32 tid, u32 row_base, u32 lane) {
    constexpr u32 RPW = 16u / H, CTA_ROWS = 8u * RPW;
    u32 r0 = blockIdx.y * CTA_ROWS;
    u32 j_begin = blockIdx.x * a.tile_keys, j_end = min(j_begin + a.tile_keys, a.out_keys);
    if (r0 >= a.rows || j_begin >= j_end) return false;
    u32 nr = min(a.rows - r0, CTA_ROWS);
    if (tid == 0u) {
        u32 max_to = 0u, ng = 0u;
        for (u32 i = 0u; i < nr; i++) {
            u32 r = r0 + i, s = a.slots[r];
            u32 to = (a.masked == 1u && a.positions[r] < a.live_keys) ? (a.positions[r] + 1u) : a.live_keys;
            h.row_to[i] = to;
            if (to > max_to) max_to = to;
            u32 g = 0u;
            for (; g < ng; g++) if (h.grp_slot[g] == s) break;
            if (g == ng) { h.grp_slot[ng] = s; h.grp_mask[ng] = 1u << i; h.grp_lim[ng] = to; ng++; }
            else { h.grp_mask[g] |= 1u << i; if (to > h.grp_lim[g]) h.grp_lim[g] = to; }
        }
        h.max_to = max_to; h.n_groups = ng; h.j_begin = j_begin; h.j_end = j_end;
    }
    prim::block_sync();
    if (h.j_begin >= h.max_to) {
#pragma unroll
        for (u32 ri = 0u; ri < RPW; ri++)
            if (row_base + ri < a.rows) idx_fill_neg_inf(a.out, u64(row_base + ri) * a.out_keys, h.j_begin, h.j_end, lane, 32u);
        return false;
    }
    return true;
}

template <u32 RPW>
static __device__ __forceinline__ u32 idx_qt_small_wmax(const idx_qt_small_hdr& h, u32 warp, u32 w_mask) {
    u32 m = 0u;
#pragma unroll
    for (u32 ri = 0u; ri < RPW; ri++) if ((w_mask >> ri) & 1u) m = max(m, h.row_to[warp * RPW + ri]);
    return m;
}
struct idx_qt_small_group {
    u32 slot, limit, mask, last;
    bool lo, hi;
};

template <u32 RPW>
static __device__ __forceinline__ idx_qt_small_group idx_qt_small_group_for(
    const idx_qt_small_hdr& h, u32 pass, u32 warp, u32 lo, u32 hi) {
    u32 mask = (h.grp_mask[pass] >> (warp * RPW)) & ((1u << RPW) - 1u);
    return {h.grp_slot[pass], h.grp_lim[pass], mask, idx_qt_small_wmax<RPW>(h, warp, mask),
            ((mask >> lo) & 1u) != 0u, ((mask >> hi) & 1u) != 0u};
}

template <u32 RPW>
static __device__ __forceinline__ void idx_qt_small_neg32(
    mma::y_t* out, u32 row_base, u32 out_keys, u32 w_mask, u32 j0, u32 je, u32 lane) {
    if (j0 + lane >= je) return;
#pragma unroll
    for (u32 ri = 0u; ri < RPW; ri++)
        if ((w_mask >> ri) & 1u) mma::store_y(out, u64(row_base + ri) * out_keys + j0 + lane, attn_neg_inf());
}
template <u32 RPW>
static __device__ __forceinline__ void idx_qt_small_tail(
    mma::y_t* out, u32 row_base, u32 out_keys, u32 w_mask, u32 j0, u32 je, u32 lane) {
    if (w_mask == 0u || j0 >= je) return;
#pragma unroll
    for (u32 ri = 0u; ri < RPW; ri++)
        if ((w_mask >> ri) & 1u) idx_fill_neg_inf(out, u64(row_base + ri) * out_keys, j0, je, lane, 32u);
}
template <u32 H>
static __device__ __forceinline__ void idx_qt_small_load_q_bf16(
    const idx_qt_args& a, u32 r_lo, u32 r_hi, u32 hd, u32 t, u32 q_reg[8][4]) {
    const mma::x_t* q0 = (r_lo < a.rows) ? (a.q + (u64(r_lo) * H + hd) * 128ull) : nullptr;
    const mma::x_t* q8 = (r_hi < a.rows) ? (a.q + (u64(r_hi) * H + hd) * 128ull) : nullptr;
#pragma unroll
    for (u32 ds = 0u; ds < 8u; ds++) {
        u32 k0 = ds * 16u + (t << 1u);
        q_reg[ds][0] = (q0 != nullptr) ? attn_load_pack2<true>(q0 + k0) : 0u;
        q_reg[ds][1] = (q8 != nullptr) ? attn_load_pack2<true>(q8 + k0) : 0u;
        q_reg[ds][2] = (q0 != nullptr) ? attn_load_pack2<true>(q0 + k0 + 8u) : 0u;
        q_reg[ds][3] = (q8 != nullptr) ? attn_load_pack2<true>(q8 + k0 + 8u) : 0u;
    }
}

struct alignas(16) idx_qt_small_smem { u16 k[2][32][136]; idx_qt_small_hdr h; };
static_assert(sizeof(idx_qt_small_smem) == 17936u, "idx_qt_small_smem size mismatch");

template <typename Key, u32 Stages>
struct alignas(16) idx_qt_small_pipeline {
    idx_qt_small_hdr h;
    Key k[Stages][64][128];
};
using idx_qt_small_bf16_smem = idx_qt_small_pipeline<u16, 2>;
static_assert(sizeof(idx_qt_small_bf16_smem) == 33296u, "idx_qt_small_bf16_smem size mismatch");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
using idx_qt_small_fp8_smem = idx_qt_small_pipeline<u8, 3>;
static_assert(sizeof(idx_qt_small_fp8_smem) == 25104u, "idx_qt_small_fp8_smem size mismatch");
#endif

template <u32 H, typename Key>
static __device__ __forceinline__ void idx_qt_small_score32(
    const Key tile[32][128], const u32 q_reg[][4], u32 q_sa, float w0, float w1, u32 lane, mma::y_t* out,
    u64 out_lo, u64 out_hi, u32 j0, u32 je, u32 my_to_lo, u32 my_to_hi, bool act_lo, bool act_hi) {
    u32 g = lane >> 2u, t = lane & 3u, l_row7 = lane & 7u, l_ch = (lane >> 3u) & 1u;
    u32 krow0 = ((lane >> 4u) << 3u) + l_row7, kb[4], kbn[4];
    float acc_lo[8], acc_hi[8];
    constexpr u32 shift = sizeof(Key) == 1 ? 4u : 3u;
    attn_ldm_x4(kb, &tile[krow0][(l_ch ^ l_row7) << shift]);
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        float s0[4] = {}, s1[4] = {};
        u32 kr = krow0 + (half << 4u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if constexpr (sizeof(Key) == 1) {
    #pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 sa = q_sa >> (ds << 3u);
                mma::mma_mx8(s0, q_reg[ds], kb, sa, 0x7F7F7F7Fu);
                mma::mma_mx8(s1, q_reg[ds], kb + 2u, sa, 0x7F7F7F7Fu);
                if (ds < 3u) attn_ldm_x4(kb, &tile[kr][((((ds + 1u) << 1u) | l_ch) ^ l_row7) << 4u]);
                else if (half == 0u) attn_ldm_x4(kb, &tile[krow0 + 16u][(l_ch ^ l_row7) << 4u]);
            }
        } else
#endif
        {
    #pragma unroll
            for (u32 ds = 0u; ds < 8u; ds++) {
                if (ds < 7u) attn_ldm_x4(kbn, &tile[kr][((((ds + 1u) << 1u) | l_ch) ^ l_row7) << 3u]);
                else if (half == 0u) attn_ldm_x4(kbn, &tile[krow0 + 16u][(l_ch ^ l_row7) << 3u]);
                attn_mma<true>(s0, q_reg[ds], kb); attn_mma<true>(s1, q_reg[ds], kb + 2u);
                if (ds < 7u || half == 0u) { kb[0] = kbn[0]; kb[1] = kbn[1]; kb[2] = kbn[2]; kb[3] = kbn[3]; }
            }
        }
        idx_qt_small_acc4(acc_lo + (half << 2u), acc_hi + (half << 2u), s0, s1, w0, w1);
    }
    idx_qt_small_reduce_store<H>(acc_lo, out, out_lo, j0, je, my_to_lo, act_lo, g, t);
    idx_qt_small_reduce_store<H>(acc_hi, out, out_hi, j0, je, my_to_hi, act_hi, g, t);
}

template <u32 H, u32 KV_FMT, typename Storage>
static __device__ __forceinline__ void idx_qtile_small_body(const idx_qt_args& a, Storage& sm) {
    constexpr u32 RPW = 16u / H, CTA_ROWS = 8u * RPW;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 sub = (H == 4u) ? (g >> 2u) : 0u, hd = g & (H - 1u), ri_lo = sub, ri_hi = (RPW >> 1u) + sub;
    u32 row_base = blockIdx.y * CTA_ROWS + warp * RPW, r_lo = row_base + ri_lo, r_hi = row_base + ri_hi;
    if (!idx_qt_init_small<H>(sm.h, a, tid, row_base, lane)) return;
    float w0 = (r_lo < a.rows) ? mma::load_o(a.weights, u64(r_lo) * H + hd) : 0.0f;
    float w1 = (r_hi < a.rows) ? mma::load_o(a.weights, u64(r_hi) * H + hd) : 0.0f;
    u32 q_reg[8][4];
    u32 q_sa = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (KV_FMT == 3u) {
        const mma::x_t* q0 = (r_lo < a.rows) ? (a.q + (u64(r_lo) * H + hd) * 128ull) : nullptr;
        const mma::x_t* q8 = (r_hi < a.rows) ? (a.q + (u64(r_hi) * H + hd) * 128ull) : nullptr;
    #pragma unroll
        for (u32 ds = 0u; ds < 4u; ds++) {
            u32 k0 = (ds << 5u) + (t << 2u);
            float inv0, inv1;
            float4 a0 = (q0 != nullptr) ? mma::load_x4(q0 + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b0 = (q0 != nullptr) ? mma::load_x4(q0 + k0 + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a1 = (q8 != nullptr) ? mma::load_x4(q8 + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b1 = (q8 != nullptr) ? mma::load_x4(q8 + k0 + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
            u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
            q_sa |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (ds << 3u);
            q_reg[ds][0] = mla_pack4_fp8(a0, inv0); q_reg[ds][1] = mla_pack4_fp8(a1, inv1);
            q_reg[ds][2] = mla_pack4_fp8(b0, inv0); q_reg[ds][3] = mla_pack4_fp8(b1, inv1);
        }
    } else
#endif
    {
        idx_qt_small_load_q_bf16<H>(a, r_lo, r_hi, hd, t, q_reg);
    }
    u32 my_to_lo = (r_lo < a.rows) ? sm.h.row_to[warp * RPW + ri_lo] : 0u;
    u32 my_to_hi = (r_hi < a.rows) ? sm.h.row_to[warp * RPW + ri_hi] : 0u;
    u64 out_lo = u64(r_lo) * a.out_keys, out_hi = u64(r_hi) * a.out_keys;
    for (u32 pass = 0u; pass < sm.h.n_groups; pass++) {
        auto group = idx_qt_small_group_for<RPW>(sm.h, pass, warp, ri_lo, ri_hi);
        u32 cur_slot = group.slot, lim = group.limit, w_mask = group.mask, w_max_to = group.last;
        bool act_lo = group.lo, act_hi = group.hi;
        u32 je = sm.h.j_end, j_lim = min(lim, je), st = 0u, j0 = sm.h.j_begin;
        if constexpr (KV_FMT == 1u || KV_FMT == 3u) {
            constexpr u32 stages = KV_FMT == 3u ? 3u : 2u;
            constexpr u32 ahead = (stages - 1u) * 64u;
            if (j0 < j_lim) idx_qt_stage64(a.k_ptr, sm.k[0], cur_slot, a.context, j0, lim, a.page_table, a.page_shift, tid);
            if (stages == 3u && j0 + 64u < j_lim) idx_qt_stage64(a.k_ptr, sm.k[1], cur_slot, a.context, j0 + 64u, lim, a.page_table, a.page_shift, tid);
            for (; j0 < j_lim; j0 += 64u) {
                if (stages == 3u && j0 + 64u < j_lim) attn_cp_wait1();
                else attn_cp_wait0();
                prim::block_sync();
                u32 wr = st == 0u ? stages - 1u : st - 1u;
                if (j0 + ahead < j_lim) idx_qt_stage64(a.k_ptr, sm.k[wr], cur_slot, a.context, j0 + ahead, lim, a.page_table, a.page_shift, tid);
                if (w_mask != 0u) {
#pragma unroll
                    for (u32 offset = 0u; offset < 64u; offset += 32u) {
                        u32 j = j0 + offset;
                        if (j >= je) continue;
                        if (j < w_max_to) idx_qt_small_score32<H>(sm.k[st] + offset, q_reg, q_sa, w0, w1, lane,
                            a.out, out_lo, out_hi, j, je, my_to_lo, my_to_hi, act_lo, act_hi);
                        else idx_qt_small_neg32<RPW>(a.out, row_base, a.out_keys, w_mask, j, je, lane);
                    }
                }
                st = st + 1u == stages ? 0u : st + 1u;
            }
        } else {
            u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), kcol = ((lane >> 3u) & 1u) * 8u;
            if (j0 < j_lim) idx_qt_load_k<KV_FMT>(a.k_ptr, sm.k[0], cur_slot, a.context, j0, lim, a.page_table, a.page_shift, tid);
            prim::block_sync();
            for (; j0 < j_lim; j0 += 32u) {
                u32 nst = st ^ 1u;
                bool has_next = (j0 + 32u < j_lim);
                if (has_next) idx_qt_load_k<KV_FMT>(a.k_ptr, sm.k[nst], cur_slot, a.context, j0 + 32u, lim, a.page_table, a.page_shift, tid);
                if (w_mask != 0u) {
                    if (j0 >= w_max_to) idx_qt_small_neg32<RPW>(a.out, row_base, a.out_keys, w_mask, j0, je, lane);
                    else {
                        float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {}, acc_lo[8], acc_hi[8];
    #pragma unroll
                        for (u32 ds = 0u; ds < 8u; ds++) {
                            u32 b[4];
                            attn_ldm_x4(b, &sm.k[st][krow0][ds * 16u + kcol]);
                            attn_mma<true>(s0, q_reg[ds], b); attn_mma<true>(s1, q_reg[ds], b + 2u);
                            attn_ldm_x4(b, &sm.k[st][krow0 + 16u][ds * 16u + kcol]);
                            attn_mma<true>(s2, q_reg[ds], b); attn_mma<true>(s3, q_reg[ds], b + 2u);
                        }
                        idx_qt_small_acc4(acc_lo, acc_hi, s0, s1, w0, w1);
                        idx_qt_small_acc4(acc_lo + 4u, acc_hi + 4u, s2, s3, w0, w1);
                        idx_qt_small_reduce_store<H>(acc_lo, a.out, out_lo, j0, je, my_to_lo, act_lo, g, t);
                        idx_qt_small_reduce_store<H>(acc_hi, a.out, out_hi, j0, je, my_to_hi, act_hi, g, t);
                    }
                }
                if (has_next) prim::block_sync();
                st = nst;
            }
        }
        idx_qt_small_tail<RPW>(a.out, row_base, a.out_keys, w_mask, j0, je, lane);
        if (pass + 1u < sm.h.n_groups) prim::block_sync();
    }
}

#define IDX_QT_SMALL_DEF(NAME, H, FMT) \
    extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDX_QT_MIN_BLOCKS) void NAME(IDX_PARAMS) { \
        (void)heads; (void)dim; __shared__ idx_qt_small_smem sm; idx_qtile_small_body<H, FMT>(IDX_QT_ARGS, sm); \
    }

IDX_QT_SMALL_DEF(tessera_indexer_qt4_fp8, 4u, 0u)
IDX_QT_SMALL_DEF(tessera_indexer_qt8_fp8, 8u, 0u)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt4_mx8(IDX_PARAMS) {
    (void)heads; (void)dim; __shared__ idx_qt_small_fp8_smem sm; idx_qtile_small_body<4u, 3u>(IDX_QT_ARGS, sm);
}
extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt8_mx8(IDX_PARAMS) {
    (void)heads; (void)dim; __shared__ idx_qt_small_fp8_smem sm; idx_qtile_small_body<8u, 3u>(IDX_QT_ARGS, sm);
}
#else
IDX_QT_SMALL_DEF(tessera_indexer_qt4_mx8, 4u, 0u)
IDX_QT_SMALL_DEF(tessera_indexer_qt8_mx8, 8u, 0u)
#endif
extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt4_bf16(IDX_PARAMS) {
    (void)heads; (void)dim; __shared__ idx_qt_small_bf16_smem sm; idx_qtile_small_body<4u, 1u>(IDX_QT_ARGS, sm);
}
extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt8_bf16(IDX_PARAMS) {
    (void)heads; (void)dim; __shared__ idx_qt_small_bf16_smem sm; idx_qtile_small_body<8u, 1u>(IDX_QT_ARGS, sm);
}
IDX_QT_SMALL_DEF(tessera_indexer_qt4_f32, 4u, 2u)
IDX_QT_SMALL_DEF(tessera_indexer_qt8_f32, 8u, 2u)

#endif
