// CUDA tree-verify compressed group DSA indexer kernels.

#include "group_index_common.cuh"

#if defined(TESSERA_CUDA)

constexpr u32 GI_TREE_SCORE_THREADS = 128u;
constexpr u32 GI_TREE_SCORE_WARPS = GI_TREE_SCORE_THREADS >> 5u;

struct alignas(16) gi_tree_score_smem {
    float pool[128];
    float sum[GI_TREE_SCORE_WARPS];
    u32 chain[GI_TREE_MAX_NODES];
    u32 n_anc;
    u32 base;
};

struct alignas(16) gi_tree_topk_smem {
    gi_topk_smem radix;
    u32 chain[GI_TREE_MAX_NODES];
    u32 n_anc;
    u32 base;
};

static __device__ __forceinline__ void gi_walk_chain(
    const u32* slots, const u32* rope_pos, const u32* parents, u32 m, u32 seqs,
    u32* chain, u32& n_anc, u32& base) {
    u32 s = slots[m];
    if (s >= seqs) {
        n_anc = 0u;
        base = 0u;
        return;
    }
    u32 n = 0u;
    u32 cur = m;
    for (u32 st = 0u; st < GI_TREE_MAX_NODES; st++) {
        chain[n++] = cur;
        u32 pa = parents[cur];
        if (pa == 0xFFFFFFFFu) {
            for (u32 i = 0u; i < (n >> 1u); i++) {
                u32 tmp = chain[i];
                chain[i] = chain[n - 1u - i];
                chain[n - 1u - i] = tmp;
            }
            n_anc = n;
            base = rope_pos[chain[0]];
            return;
        }
        if (pa >= cur || slots[pa] != s) {
            n_anc = 0u;
            base = 0u;
            return;
        }
        cur = pa;
    }
    n_anc = 0u;
    base = 0u;
}

static __device__ __forceinline__ void gi_tree_emit(
    u32* dst, u32 out_base, u32 g, u32 base, u32 p, u32 n_anc, u32 ratio, u32 cand_topk,
    const u32* chain, const u32* kv_pos) {
    for (u32 sub = 0u; sub < ratio; sub++) {
        if (out_base + sub < cand_topk) {
            u32 t = g * ratio + sub;
            u32 v = 0xFFFFFFFFu;
            if (t < base) {
                v = t;
            } else if (t <= p && (t - base) < n_anc) {
                v = kv_pos[chain[t - base]];
            }
            dst[out_base + sub] = v;
        }
    }
}

static __device__ __forceinline__ void gi_tree_score_body(
    gi_tree_score_smem& sm, const void* q, const void* hw, const void* kv, const void* kg,
    const void* ape, const void* kn, const float* raw_in, const u32* slots, const u32* rope_pos,
    const u32* parents, float* scores, u32 m0, u32 nm, u32 seqs, u32 max_groups, u32 ratio,
    u32 heads, u32 dim, u32 rope, u32 group_topk, u32 q_bf16, u32 hw_bf16, u32 kv_bf16,
    u32 kg_bf16, u32 ape_bf16, u32 kn_bf16, u32 g_fmt, float eps, float theta) {
    u32 lm = blockIdx.x;
    if (blockDim.x != GI_TREE_SCORE_THREADS || lm >= nm || dim > 128u) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    if (tid == 0u) {
        gi_walk_chain(slots, rope_pos, parents, m, seqs, sm.chain, sm.n_anc, sm.base);
    }
    prim::block_sync();
    u32 n_anc = sm.n_anc;
    if (n_anc == 0u) return;
    u32 base = sm.base;
    u32 p = rope_pos[m];
    u32 base_g = min(base / ratio, max_groups);
    u32 cur_g = p / ratio;
    u32 complete = min(cur_g, max_groups);
    if (complete < group_topk || base_g >= complete) return;

    u32 s = slots[m];
    u64 raw_slot = u64(s) * u64(ratio) * 2ull * u64(dim);
    u64 qbase = u64(m) * u64(heads) * u64(dim);
    u64 hwbase = u64(m) * u64(heads);
    u32 start = dim - rope;
    u32 pairs = rope >> 1u;
    bool do_norm = (eps >= 0.0f);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    for (u32 g = base_g; g < complete; g++) {
        float local_sq = 0.0f;
        for (u32 d = tid; d < dim; d += GI_TREE_SCORE_THREADS) {
            float mg = attn_neg_inf();
            for (u32 k = 0u; k < ratio; k++) {
                u32 t = g * ratio + k;
                float kg_v = 0.0f;
                if (t < base) {
                    kg_v = raw_in[raw_slot + u64(k) * 2ull * u64(dim) + u64(dim + d)];
                } else if (t - base < n_anc) {
                    u32 nd = sm.chain[t - base];
                    kg_v = gi_load_f(kg, u64(nd) * u64(dim) + u64(d), kg_bf16);
                }
                float v = kg_v + gi_load_f(ape, u64(k) * u64(dim) + u64(d), ape_bf16);
                if (v > mg) mg = v;
            }
            float sum_e = 0.0f, acc = 0.0f;
            for (u32 k = 0u; k < ratio; k++) {
                u32 t = g * ratio + k;
                float kv_v = 0.0f, kg_v = 0.0f;
                if (t < base) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    kv_v = raw_in[kb + u64(d)];
                    kg_v = raw_in[kb + u64(dim + d)];
                } else if (t - base < n_anc) {
                    u32 nd = sm.chain[t - base];
                    kv_v = gi_load_f(kv, u64(nd) * u64(dim) + u64(d), kv_bf16);
                    kg_v = gi_load_f(kg, u64(nd) * u64(dim) + u64(d), kg_bf16);
                }
                float e = __expf(kg_v + gi_load_f(ape, u64(k) * u64(dim) + u64(d), ape_bf16) - mg);
                sum_e += e;
                acc += e * kv_v;
            }
            float pooled = acc / sum_e;
            sm.pool[d] = pooled;
            local_sq += pooled * pooled;
        }
        float inv = 1.0f;
        if (do_norm) {
            for (u32 o = 16u; o > 0u; o >>= 1u) {
                local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, o);
            }
            if (lane == 0u) sm.sum[warp] = local_sq;
            prim::block_sync();
            inv = rsqrtf((sm.sum[0] + sm.sum[1] + sm.sum[2] + sm.sum[3]) / float(dim) + eps);
        } else {
            prim::block_sync();
        }
        for (u32 d = tid; d < start; d += GI_TREE_SCORE_THREADS) {
            float v = do_norm ? (sm.pool[d] * inv * gi_load_f(kn, d, kn_bf16)) : sm.pool[d];
            sm.pool[d] = gi_round_f(v, g_fmt);
        }
        float gpos = float(g * ratio);
        for (u32 pr = tid; pr < pairs; pr += GI_TREE_SCORE_THREADS) {
            u32 i0 = start + (pr << 1u);
            u32 i1 = i0 + 1u;
            float x0 = do_norm ? (sm.pool[i0] * inv * gi_load_f(kn, i0, kn_bf16)) : sm.pool[i0];
            float x1 = do_norm ? (sm.pool[i1] * inv * gi_load_f(kn, i1, kn_bf16)) : sm.pool[i1];
            float ang = gpos * powf(theta, -float(pr << 1u) / float(rope));
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            sm.pool[i0] = gi_round_f(x0 * cs - x1 * sn, g_fmt);
            sm.pool[i1] = gi_round_f(x1 * cs + x0 * sn, g_fmt);
        }
        prim::block_sync();
        float warp_tot = 0.0f;
        for (u32 h = warp; h < heads; h += GI_TREE_SCORE_WARPS) {
            u64 qh = qbase + u64(h) * u64(dim);
            float dot = 0.0f;
            for (u32 d = lane; d < dim; d += 32u) {
                dot += gi_load_f(q, qh + u64(d), q_bf16) * sm.pool[d];
            }
            for (u32 o = 16u; o > 0u; o >>= 1u) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
            if (lane == 0u && dot > 0.0f) {
                warp_tot += gi_load_f(hw, hwbase + u64(h), hw_bf16) * dot;
            }
        }
        if (lane == 0u) sm.sum[warp] = warp_tot;
        prim::block_sync();
        if (tid == 0u) {
            scores[u64(lm) * u64(max_groups) + u64(g)] =
                (sm.sum[0] + sm.sum[1]) + (sm.sum[2] + sm.sum[3]);
        }
        prim::block_sync();
    }
}

static __device__ __forceinline__ void gi_tree_topk_body(
    gi_tree_topk_smem& sm, const float* scores, const u32* slots, const u32* rope_pos,
    const u32* kv_pos, const u32* parents, u32* out, u32 m0, u32 nm, u32 seqs, u32 max_groups,
    u32 ratio, u32 group_topk, u32 cand_topk) {
    u32 lm = blockIdx.x;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32* dst = out + u64(m) * u64(cand_topk);
    for (u32 i = tid; i < cand_topk; i += 256u) dst[i] = 0xFFFFFFFFu;
    if (tid == 0u) {
        gi_walk_chain(slots, rope_pos, parents, m, seqs, sm.chain, sm.n_anc, sm.base);
    }
    prim::block_sync();
    u32 n_anc = sm.n_anc;
    if (n_anc == 0u) return;
    u32 base = sm.base;
    u32 p = rope_pos[m];
    u32 cur_g = p / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    if (complete < group_topk) {
        u32 total_g = complete + 1u;
        for (u32 i = tid; i < total_g; i += 256u) {
            u32 g = (i < complete) ? i : cur_g;
            gi_tree_emit(dst, i * ratio, g, base, p, n_anc, ratio, cand_topk, sm.chain, kv_pos);
        }
        return;
    }
    u32 take = (group_topk > 1u) ? (group_topk - 1u) : 0u;
    const float* sc = scores + u64(lm) * u64(max_groups);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 thr = 0u;
    gi_radix_select(sm.radix, sc, complete, take, tid, warp, lane, thr);
    u32 cnt = 0u;
    for (int pass = 0; pass < 2 && cnt < take; pass++) {
        for (u32 g0 = 0u; g0 < complete && cnt < take; g0 += 256u) {
            u32 g = g0 + tid;
            u32 ord = (g < complete) ? gi_f32_order(sc[g]) : 0u;
            u32 hit = (g < complete && (pass == 0 ? ord > thr : ord == thr)) ? 1u : 0u;
            u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
            u32 w_off = __popc(bmask & ((1u << lane) - 1u));
            if (lane == 31u) sm.radix.s_scan[warp] = __popc(bmask);
            prim::block_sync();
            u32 w_base = 0u;
            for (u32 w = 0u; w < warp; w++) w_base += sm.radix.s_scan[w];
            u32 tile_tot = 0u;
            for (u32 w = 0u; w < 8u; w++) tile_tot += sm.radix.s_scan[w];
            if (hit != 0u) {
                u32 slot_i = cnt + w_base + w_off;
                if (slot_i < take) {
                    gi_tree_emit(
                        dst, slot_i * ratio, g, base, p, n_anc, ratio, cand_topk, sm.chain, kv_pos);
                }
            }
            cnt += tile_tot;
            prim::block_sync();
        }
    }
    if (tid == 0u) {
        u32 ob = (cnt < take ? cnt : take) * ratio;
        gi_tree_emit(dst, ob, cur_g, base, p, n_anc, ratio, cand_topk, sm.chain, kv_pos);
    }
}

#define GI_TREE_THREADS 256
#ifdef GI_BATCH_MIN_BLOCKS
#define GI_TREE_BOUNDS __launch_bounds__(GI_TREE_THREADS, GI_BATCH_MIN_BLOCKS)
#else
#define GI_TREE_BOUNDS __launch_bounds__(GI_TREE_THREADS)
#endif
#define GI_TREE_ENTRY(NAME, SM_TY, SCORE_BODY)                                                     \
    extern "C" __global__ GI_TREE_BOUNDS void NAME(                                                \
        const void* q, const void* hw, const void* kv, const void* kg, const void* ape,            \
        const void* kn, const void* grp, const float* raw_in, const u32* slots,                    \
        const u32* rope_pos, const u32* kv_pos, const u32* parents, float* scores, u32* out,       \
        const u32* page_table, u32 mode, u32 m0, u32 nm, u32 seqs, u32 max_groups, u32 ratio,      \
        u32 heads, u32 dim, u32 rope, u32 group_topk, u32 cand_topk, u32 tile_groups,              \
        u32 ctx_param, u32 page_shift, u32 bf16_flags, u32 g_fmt, float eps, float theta) {        \
        __shared__ union {                                                                         \
            SM_TY prefix;                                                                          \
            gi_tree_score_smem tree_sc;                                                            \
            gi_tree_topk_smem topk;                                                                \
        } sm;                                                                                      \
        if (mode == 0u) {                                                                          \
            u32 q_bf16 = (bf16_flags >> 0u) & 1u;                                                  \
            u32 hw_bf16 = (bf16_flags >> 1u) & 1u;                                                 \
            SCORE_BODY;                                                                            \
        } else if (mode == 1u) {                                                                   \
            gi_score_gen_body<true>(q, hw, grp, slots, rope_pos, parents, scores, page_table, m0,  \
                                    nm, max_groups, ratio, heads, dim, group_topk, ctx_param,      \
                                    page_shift, (bf16_flags >> 0u) & 1u, (bf16_flags >> 1u) & 1u,  \
                                    g_fmt);                                                        \
        } else if (mode == 2u) {                                                                   \
            gi_tree_score_body(sm.tree_sc, q, hw, kv, kg, ape, kn, raw_in, slots, rope_pos,        \
                               parents, scores, m0, nm, seqs, max_groups, ratio, heads, dim, rope, \
                               group_topk, (bf16_flags >> 0u) & 1u, (bf16_flags >> 1u) & 1u,       \
                               (bf16_flags >> 2u) & 1u, (bf16_flags >> 3u) & 1u,                   \
                               (bf16_flags >> 4u) & 1u, (bf16_flags >> 5u) & 1u, g_fmt, eps,       \
                               theta);                                                             \
        } else {                                                                                   \
            gi_tree_topk_body(sm.topk, scores, slots, rope_pos, kv_pos, parents, out, m0, nm,      \
                              seqs, max_groups, ratio, group_topk, cand_topk);                     \
        }                                                                                          \
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define GI_TREE_MX8_SM gi_qt_mx8_smem
#define GI_TREE_MX8_CALL                                                                           \
    gi_score_mx8_body<true>(sm.prefix, q, hw, grp, slots, rope_pos, parents, scores, page_table,   \
                            m0, nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param,  \
                            page_shift, q_bf16, hw_bf16)
#else
#define GI_TREE_MX8_SM gi_qt_smem
#define GI_TREE_MX8_CALL                                                                           \
    gi_score_tc_body<true>(sm.prefix, q, hw, grp, slots, rope_pos, parents, scores, page_table,    \
                           m0, nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param,   \
                           page_shift, q_bf16, hw_bf16, g_fmt)
#endif

GI_TREE_ENTRY(
    tessera_group_tree_batch, gi_qt_smem,
    gi_score_tc_body<true>(sm.prefix, q, hw, grp, slots, rope_pos, parents, scores, page_table, m0,
                           nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param,
                           page_shift, q_bf16, hw_bf16, g_fmt))
GI_TREE_ENTRY(tessera_group_tree_batch_mx8, GI_TREE_MX8_SM, GI_TREE_MX8_CALL)

#endif
