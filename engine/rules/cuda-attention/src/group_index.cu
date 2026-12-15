#include "group_index_common.cuh"

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ int gi_find_row(
    const u32* slots, const u32* positions, u32 s, u32 r, u32 base_p, u32 k, const int* s_row_idx) {
    if (k < 16u) return s_row_idx[k];
    u32 want = base_p + k;
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] != s) continue;
        u32 pj = positions[j];
        if (pj == want) return j;
        if (pj < base_p) break;
    }
    return -1;
}

static __device__ __forceinline__ void gi_norm_rope_group(
    float* s_pool, float* s_sum, void* grp, u64 dst, const void* kn,
    u32 tid, u32 dim, u32 start, u32 rope, u32 base_p, u32 kn_bf16, u32 g_bf16,
    float eps, float theta, float local_sq) {
    float inv = 1.0f;
    bool do_norm = (eps >= 0.0f);
    if (do_norm) {
        for (u32 o = 16u; o > 0u; o >>= 1u) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, o);
        if ((tid & 31u) == 0u) s_sum[tid >> 5u] = local_sq;
        prim::block_sync();
        inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(dim) + eps);
    }
    for (u32 d = tid; d < start; d += 128u) {
        float base_v = (dim <= 128u) ? s_pool[d] : gi_load_f(grp, dst + d, g_bf16);
        float out_v = do_norm ? (base_v * inv * gi_load_f(kn, d, kn_bf16)) : base_v;
        if (do_norm || dim <= 128u) gi_store_f(grp, dst + d, out_v, g_bf16);
    }
    float gpos = float(base_p);
    u32 pairs = rope >> 1u;
    for (u32 pr = tid; pr < pairs; pr += 128u) {
        u32 i0 = start + (pr << 1u);
        u32 i1 = i0 + 1u;
        float b0 = (dim <= 128u) ? s_pool[i0] : gi_load_f(grp, dst + i0, g_bf16);
        float b1 = (dim <= 128u) ? s_pool[i1] : gi_load_f(grp, dst + i1, g_bf16);
        float x0 = do_norm ? (b0 * inv * gi_load_f(kn, i0, kn_bf16)) : b0;
        float x1 = do_norm ? (b1 * inv * gi_load_f(kn, i1, kn_bf16)) : b1;
        float ang = gpos * powf(theta, -float(pr << 1u) / float(rope));
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        gi_store_f(grp, dst + i0, x0 * cs - x1 * sn, g_bf16);
        gi_store_f(grp, dst + i1, x1 * cs + x0 * sn, g_bf16);
    }
}

static __device__ __forceinline__ void gi_pool_write_group(
    const void* kv, const void* kg, const void* ape, const void* kn,
    const float* raw_src, void* grp, u64 dst, u64 raw_slot,
    const u32* slots, const u32* positions, u32 s, u32 r, u32 g,
    u32 ratio, u32 dim, u32 rope, u32 kv_bf16, u32 kg_bf16, u32 ape_bf16,
    u32 kn_bf16, u32 g_bf16, float eps, float theta, bool contig,
    float* s_sum, float* s_pool, const int* s_row_idx) {
    u32 tid = threadIdx.x;
    u32 start = dim - rope;
    u32 base_p = g * ratio;
    float local_sq = 0.0f;
    for (u32 d = tid; d < dim; d += 128u) {
        float mg = attn_neg_inf();
        for (u32 k = 0u; k < ratio; k++) {
            float kg_v;
            if (contig) {
                u32 rk = r - (ratio - 1u - k);
                kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
            } else if (k + 1u == ratio) {
                kg_v = gi_load_f(kg, u64(r) * dim + d, kg_bf16);
            } else {
                int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                kg_v = (rk >= 0) ? gi_load_f(kg, u64(rk) * dim + d, kg_bf16)
                                 : raw_src[raw_slot + u64(k) * 2ull * dim + dim + d];
            }
            float v = kg_v + gi_load_f(ape, u64(k) * dim + d, ape_bf16);
            if (v > mg) mg = v;
        }
        float sum_e = 0.0f, acc = 0.0f;
        for (u32 k = 0u; k < ratio; k++) {
            float kv_v, kg_v;
            if (contig) {
                u32 rk = r - (ratio - 1u - k);
                kv_v = gi_load_f(kv, u64(rk) * dim + d, kv_bf16);
                kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
            } else if (k + 1u == ratio) {
                kv_v = gi_load_f(kv, u64(r) * dim + d, kv_bf16);
                kg_v = gi_load_f(kg, u64(r) * dim + d, kg_bf16);
            } else {
                int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                if (rk >= 0) {
                    kv_v = gi_load_f(kv, u64(rk) * dim + d, kv_bf16);
                    kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
                } else {
                    u64 kb = raw_slot + u64(k) * 2ull * dim;
                    kv_v = raw_src[kb + d];
                    kg_v = raw_src[kb + dim + d];
                }
            }
            float e = __expf(kg_v + gi_load_f(ape, u64(k) * dim + d, ape_bf16) - mg);
            sum_e += e;
            acc += e * kv_v;
        }
        float pooled = acc / sum_e;
        if (dim <= 128u) s_pool[d] = pooled;
        else gi_store_f(grp, dst + d, pooled, g_bf16);
        local_sq += pooled * pooled;
    }
    gi_norm_rope_group(
        s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, base_p, kn_bf16, g_bf16, eps, theta,
        local_sq);
}

#define GI_POOL_THREADS 128
#ifdef GI_POOL_MIN_BLOCKS
#define GI_POOL_BOUNDS __launch_bounds__(GI_POOL_THREADS, GI_POOL_MIN_BLOCKS)
#else
#define GI_POOL_BOUNDS __launch_bounds__(GI_POOL_THREADS)
#endif

extern "C" __global__ GI_POOL_BOUNDS void tessera_group_pool(
    const void* kv, const void* kg, const void* ape, const void* kn,
    const u32* slots, const u32* positions, const float* raw_in, float* raw_out, void* grp,
    const u32* page_table, u32 mode, u32 seqs, u32 rows, u32 max_groups,
    u32 ratio, u32 dim, u32 rope, u32 ctx_param, u32 page_shift,
    u32 kv_bf16, u32 kg_bf16, u32 ape_bf16, u32 kn_bf16, u32 g_bf16,
    float eps, float theta) {
    u32 tid = threadIdx.x;
    u32 row_w = dim / ratio;
    u64 raw_elems = u64(ratio) * 2ull * u64(dim);

    if (mode == 1u) {
        u32 r = blockIdx.x;
        if (r >= rows) return;
        u32 p = positions[r];
        if ((p % ratio) + 1u != ratio) return;
        u32 g = p / ratio;
        if (g >= max_groups) return;
        u32 s = slots[r];
        if (s >= seqs) return;
        // Only the last of repeated rows writes.
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == p) return;
        __shared__ float s_sum[4];
        __shared__ float s_pool[128];
        __shared__ int s_row_idx[16];
        __shared__ u32 s_contig;
        if (tid == 0u) {
            u32 ok = (r + 1u >= ratio) ? 1u : 0u;
            if (ok != 0u) {
                for (u32 d = 1u; d < ratio; d++) {
                    if (slots[r - d] != s || positions[r - d] + d != p) {
                        ok = 0u;
                        break;
                    }
                }
            }
            s_contig = ok;
            if (ok == 0u) {
                u32 lim = (ratio - 1u < 16u) ? (ratio - 1u) : 16u;
                for (u32 k = 0u; k < lim; k++) s_row_idx[k] = -1;
                u32 found = 0u;
                u32 base_p = g * ratio;
                for (int j = int(r) - 1; j >= 0 && found < lim; j--) {
                    if (slots[j] != s) continue;
                    u32 pj = positions[j];
                    if (pj < base_p) break;
                    if (pj < p) {
                        u32 k = pj - base_p;
                        if (k < lim && s_row_idx[k] < 0) {
                            s_row_idx[k] = j;
                            found++;
                        }
                    }
                }
            }
        }
        prim::block_sync();
        u64 dst = kv_row_at(page_table, s, g * ratio, ctx_param, page_shift) * u64(row_w);
        gi_pool_write_group(
            kv, kg, ape, kn, raw_in, grp, dst, u64(s) * raw_elems,
            slots, positions, s, r, g, ratio, dim, rope,
            kv_bf16, kg_bf16, ape_bf16, kn_bf16, g_bf16, eps, theta,
            s_contig != 0u, s_sum, s_pool, s_row_idx);
        return;
    }

    if (mode == 2u) {
        u32 s = blockIdx.x;
        if (s >= seqs) return;
        u64 raw_slot = u64(s) * raw_elems;
        if (raw_out != raw_in) {
            for (u64 i = tid; i < raw_elems; i += 128u) {
                raw_out[raw_slot + i] = raw_in[raw_slot + i];
            }
            prim::block_sync();
        }
        if (ratio <= 64u) {
            u64 seen = 0ull;
            u32 left = ratio;
            for (int r = int(rows) - 1; r >= 0 && left > 0u; r--) {
                if (slots[r] != s) continue;
                if (u32(r) + 1u < rows && slots[r + 1] == s && positions[r + 1] == positions[r]) continue;
                u32 sub = positions[r] % ratio;
                u64 bit = 1ull << sub;
                if ((seen & bit) != 0ull) continue;
                seen |= bit;
                left--;
                u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
                u64 src = u64(r) * u64(dim);
                for (u32 d = tid; d < dim; d += 128u) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
                }
            }
        } else {
            for (u32 r = 0u; r < rows; r++) {
                if (slots[r] != s) continue;
                if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
                u32 sub = positions[r] % ratio;
                u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
                u64 src = u64(r) * u64(dim);
                for (u32 d = tid; d < dim; d += 128u) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
                }
            }
        }
        return;
    }

    u32 s = blockIdx.x;
    if (s >= seqs) return;
    u64 raw_slot = u64(s) * raw_elems;
    if (raw_out != raw_in) {
        for (u64 i = tid; i < raw_elems; i += 128u) {
            raw_out[raw_slot + i] = raw_in[raw_slot + i];
        }
        prim::block_sync();
    }
    u32 start = dim - rope;
    __shared__ float s_sum[4];
    __shared__ float s_pool[128];
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
        u32 p = positions[r];
        u32 sub = p % ratio;
        u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
        u64 src = u64(r) * u64(dim);
        for (u32 d = tid; d < dim; d += 128u) {
            raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
            raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
        }
        prim::block_sync();
        u32 g = p / ratio;
        if (sub + 1u == ratio && g < max_groups) {
            u64 dst = kv_row_at(page_table, s, g * ratio, ctx_param, page_shift) * u64(row_w);
            float local_sq = 0.0f;
            for (u32 d = tid; d < dim; d += 128u) {
                float mg = attn_neg_inf();
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float v = raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16);
                    if (v > mg) mg = v;
                }
                float sum_e = 0.0f, acc = 0.0f;
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float e = __expf(raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16) - mg);
                    sum_e += e;
                    acc += e * raw_out[kb + d];
                }
                float pooled = acc / sum_e;
                if (dim <= 128u) s_pool[d] = pooled;
                else gi_store_f(grp, dst + d, pooled, g_bf16);
                local_sq += pooled * pooled;
            }
            gi_norm_rope_group(
                s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, g * ratio, kn_bf16, g_bf16, eps,
                theta, local_sq);
            prim::block_sync();
        }
    }
}

static __device__ __forceinline__ void gi_topk_body(
    gi_topk_smem& sm, const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 max_groups, u32 ratio, u32 group_topk, u32 cand_topk) {
    u32 lm = blockIdx.x;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    u32* dst = out + u64(m) * u64(cand_topk);
    for (u32 i = tid; i < cand_topk; i += 256u) dst[i] = 0xFFFFFFFFu;
    prim::block_sync();
    if (complete < group_topk) {
        u32 total_g = complete + 1u;
        for (u32 i = tid; i < total_g; i += 256u) {
            u32 g = (i < complete) ? i : cur_g;
            u32 base = i * ratio;
            for (u32 sub = 0u; sub < ratio; sub++) {
                if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
            }
        }
        return;
    }
    u32 take = (group_topk > 1u) ? (group_topk - 1u) : 0u;
    const float* sc = scores + u64(lm) * u64(max_groups);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 thr = 0u;
    gi_radix_select(sm, sc, complete, take, tid, warp, lane, thr);
    u32 cnt = 0u;
    for (int pass = 0; pass < 2 && cnt < take; pass++) {
        for (u32 g0 = 0u; g0 < complete && cnt < take; g0 += 256u) {
            u32 g = g0 + tid;
            u32 ord = (g < complete) ? gi_f32_order(sc[g]) : 0u;
            u32 hit = (g < complete && (pass == 0 ? ord > thr : ord == thr)) ? 1u : 0u;
            u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
            u32 w_off = __popc(bmask & ((1u << lane) - 1u));
            if (lane == 31u) sm.s_scan[warp] = __popc(bmask);
            prim::block_sync();
            u32 w_base = 0u;
            for (u32 w = 0u; w < warp; w++) w_base += sm.s_scan[w];
            u32 tile_tot = 0u;
            for (u32 w = 0u; w < 8u; w++) tile_tot += sm.s_scan[w];
            if (hit != 0u) {
                u32 slot_i = cnt + w_base + w_off;
                if (slot_i < take) {
                    u32 base = slot_i * ratio;
                    for (u32 sub = 0u; sub < ratio; sub++) {
                        if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
                    }
                }
            }
            cnt += tile_tot;
            prim::block_sync();
        }
    }
    if (tid == 0u) {
        u32 base = (cnt < take ? cnt : take) * ratio;
        for (u32 sub = 0u; sub < ratio; sub++) {
            if (base + sub < cand_topk) dst[base + sub] = cur_g * ratio + sub;
        }
    }
}

#define GI_BATCH_THREADS 256
#ifdef GI_BATCH_MIN_BLOCKS
#define GI_BATCH_BOUNDS __launch_bounds__(GI_BATCH_THREADS, GI_BATCH_MIN_BLOCKS)
#else
#define GI_BATCH_BOUNDS __launch_bounds__(GI_BATCH_THREADS)
#endif
#define GI_BATCH_ENTRY(NAME, SM_TY, SCORE_BODY)                                                    \
    extern "C" __global__ GI_BATCH_BOUNDS void NAME(                                               \
        const void* q, const void* hw, const void* grp, const u32* slots, const u32* positions,    \
        float* scores, u32* out, const u32* page_table, u32 mode, u32 m0, u32 nm, u32 max_groups,  \
        u32 ratio, u32 heads, u32 dim, u32 group_topk, u32 cand_topk, u32 tile_groups,             \
        u32 ctx_param, u32 page_shift, u32 q_bf16, u32 hw_bf16, u32 g_bf16) {                      \
        __shared__ union {                                                                         \
            SM_TY score;                                                                           \
            gi_topk_smem topk;                                                                     \
        } sm;                                                                                      \
        if (mode == 0u) {                                                                          \
            SCORE_BODY;                                                                            \
        } else if (mode == 1u) {                                                                   \
            gi_score_gen_body<false>(q, hw, grp, slots, positions, nullptr, scores, page_table,    \
                                     m0, nm, max_groups, ratio, heads, dim, group_topk, ctx_param, \
                                     page_shift, q_bf16, hw_bf16, g_bf16);                         \
        } else {                                                                                   \
            gi_topk_body(sm.topk, scores, positions, out, m0, nm, max_groups, ratio, group_topk,   \
                         cand_topk);                                                               \
        }                                                                                          \
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define GI_MX8_SM_TY gi_qt_mx8_smem
#define GI_MX8_SCORE_CALL                                                                          \
    gi_score_mx8_body<false>(sm.score, q, hw, grp, slots, positions, nullptr, scores, page_table,  \
                             m0, nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param, \
                             page_shift, q_bf16, hw_bf16)
#else
#define GI_MX8_SM_TY gi_qt_smem
#define GI_MX8_SCORE_CALL                                                                          \
    gi_score_tc_body<false>(sm.score, q, hw, grp, slots, positions, nullptr, scores, page_table,   \
                            m0, nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param,  \
                            page_shift, q_bf16, hw_bf16, g_bf16)
#endif

GI_BATCH_ENTRY(
    tessera_group_batch, gi_qt_smem,
    gi_score_tc_body<false>(sm.score, q, hw, grp, slots, positions, nullptr, scores, page_table,
                            m0, nm, max_groups, ratio, heads, group_topk, tile_groups, ctx_param,
                            page_shift, q_bf16, hw_bf16, g_bf16))
GI_BATCH_ENTRY(tessera_group_batch_mx8, GI_MX8_SM_TY, GI_MX8_SCORE_CALL)

#endif
