// Tiled bfloat16 SIMD-group MMA tree GQA attention.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint MTM_BQ = 16u;
constant uint MTM_BK = 32u;
constant uint MTM_NONE = 0xFFFFFFFFu;
constant float MTM_LOG2E = 1.4426950408889634f;
constant float MTM_LN2 = 0.6931471805599453f;

static inline float mtm_neg_inf() {
    return as_type<float>(0xFF800000u);
}

static inline float mtm_bf16_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

static inline ushort mtm_f32_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

static inline bfloat4 mtm_to_bf4(float4 v) {
    bool4 nonfin = (as_type<uint4>(v) & uint4(0x7F800000u)) == uint4(0x7F800000u);
    float4 clamped = clamp(v, float4(-3.38953139e38f), float4(3.38953139e38f));
    return bfloat4(select(clamped, v, nonfin));
}

// Decodes four E4M3 bytes to half4.
static inline half4 mtm_fp8_h4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

static inline float mtm_load_scalar(device const uchar *p, ulong idx, uint is_bf16) {
    if (is_bf16 != 0u) return mtm_bf16_f32(((device const ushort *)p)[idx]);
    return ((device const float *)p)[idx];
}

// Loads 8 KV elements as packed bfloat16 ulong2.
template <uint KV_FMT>
static inline ulong2 mtm_load8_kv(device const uchar *src, ulong off) {
    if constexpr (KV_FMT == 0u) {
        uchar4 r0 = *(device const uchar4 *)(src + off);
        uchar4 r1 = *(device const uchar4 *)(src + off + 4ul);
        bfloat4 b0 = bfloat4(float4(mtm_fp8_h4(r0)));
        bfloat4 b1 = bfloat4(float4(mtm_fp8_h4(r1)));
        return ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    } else {
        return *(device const ulong2 *)((device const bfloat *)src + off);
    }
}

static inline ulong mtm_kept_row(
    device const uint *pt, uint slot, uint pos, uint ctx, uint sh) {
    if (sh == 0u) return ulong(slot) * ulong(ctx) + ulong(pos);
    if (sh == 32u) return ulong(slot) * ulong(ctx) + ulong(pos % ctx);
    uint pg = pt[ulong(slot) * ulong(ctx) + ulong(pos >> sh)];
    return (ulong(pg & 0x3FFFFFFFu) << sh) | ulong(pos & ((1u << sh) - 1u));
}

static inline bool mtm_key_vis(uint key, uint from, uint keys, uint base, ulong anc) {
    if (key < from || key >= keys) return false;
    if (key < base) return true;
    uint off = key - base;
    return (off < 64u) && (((anc >> off) & 1ul) != 0ul);
}

static inline float mtm_exp2_diff(float x, float m_max) {
    return (x == m_max) ? 1.0f : exp2(x - m_max);
}

template <uint D, uint NSG, uint KV_FMT>
static inline void mtm_stage_dense(
    threadgroup bfloat dst[MTM_BK][D], device const uchar *src, uint slot, uint kvh,
    uint kv_heads, uint ctx, uint sh, device const uint *pt, uint k0, uint live, uint tid) {
    constexpr uint T_PER_ROW = D / 8u;
    constexpr uint STEP = (NSG * 32u) / T_PER_ROW;
    uint d8 = (tid & (T_PER_ROW - 1u)) << 3u;
    uint t0 = tid / T_PER_ROW;
    #pragma unroll
    for (uint t = t0; t < MTM_BK; t += STEP) {
        ulong2 v8 = ulong2(0ul);
        if (t < live) {
            ulong kv_row = mtm_kept_row(pt, slot, k0 + t, ctx, sh);
            ulong off = (kv_row * ulong(kv_heads) + ulong(kvh)) * ulong(D) + ulong(d8);
            v8 = mtm_load8_kv<KV_FMT>(src, off);
        }
        *(threadgroup ulong2 *)(&dst[t][d8]) = v8;
    }
}

template <uint D, uint NSG, uint KV_FMT>
static inline void mtm_stage_listed(
    threadgroup bfloat dst[MTM_BK][D], device const uchar *src, uint slot, uint kvh,
    uint kv_heads, uint ctx, uint sh, device const uint *pt,
    threadgroup const uint *cand_s, uint tid) {
    constexpr uint T_PER_ROW = D / 8u;
    constexpr uint STEP = (NSG * 32u) / T_PER_ROW;
    uint d8 = (tid & (T_PER_ROW - 1u)) << 3u;
    uint t0 = tid / T_PER_ROW;
    #pragma unroll
    for (uint t = t0; t < MTM_BK; t += STEP) {
        ulong2 v8 = ulong2(0ul);
        uint cand = cand_s[t];
        if (cand != MTM_NONE) {
            ulong kv_row = mtm_kept_row(pt, slot, cand, ctx, sh);
            ulong off = (kv_row * ulong(kv_heads) + ulong(kvh)) * ulong(D) + ulong(d8);
            v8 = mtm_load8_kv<KV_FMT>(src, off);
        }
        *(threadgroup ulong2 *)(&dst[t][d8]) = v8;
    }
}

template <uint D, uint NSG>
static inline void mtm_qk_mma(
    threadgroup const bfloat q_s[MTM_BQ][D], threadgroup const bfloat kv_s[MTM_BK][D],
    threadgroup float p_s[MTM_BQ][MTM_BK], uint simd, uint live_q) {
    constexpr uint D_SG = NSG / 2u;
    uint sg_q = simd / D_SG;
    uint sg_d = simd % D_SG;
    uint qr8 = sg_q * 8u;
    if (qr8 >= live_q) return;

    if constexpr (D_SG == 2u) {
        uint kc16 = sg_d * 16u;
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = s0;
        #pragma unroll
        for (uint d = 0u; d < D; d += 8u) {
            simdgroup_bfloat8x8 ta, tb0, tb1;
            simdgroup_load(ta, &q_s[qr8][d], D);
            simdgroup_load(tb0, &kv_s[kc16 + 0u][d], D, ulong2(0ul), true);
            simdgroup_load(tb1, &kv_s[kc16 + 8u][d], D, ulong2(0ul), true);
            simdgroup_multiply_accumulate(s0, ta, tb0, s0);
            simdgroup_multiply_accumulate(s1, ta, tb1, s1);
        }
        simdgroup_store(s0, &p_s[qr8][kc16 + 0u], MTM_BK);
        simdgroup_store(s1, &p_s[qr8][kc16 + 8u], MTM_BK);
    } else {
        uint kc8 = sg_d * 8u;
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0u; d < D; d += 8u) {
            simdgroup_bfloat8x8 ta, tb0;
            simdgroup_load(ta, &q_s[qr8][d], D);
            simdgroup_load(tb0, &kv_s[kc8][d], D, ulong2(0ul), true);
            simdgroup_multiply_accumulate(s0, ta, tb0, s0);
        }
        simdgroup_store(s0, &p_s[qr8][kc8], MTM_BK);
    }
}

template <uint D, uint NSG, uint NT>
static inline void mtm_pv_mma(
    threadgroup const bfloat w_s[MTM_BQ][MTM_BK], threadgroup const bfloat kv_s[MTM_BK][D],
    threadgroup const float *alpha_s, uint simd, uint lane, uint live_q,
    thread simdgroup_float8x8 o[NT]) {
    constexpr uint D_SG = NSG / 2u;
    uint sg_q = simd / D_SG;
    uint sg_d = simd % D_SG;
    uint qr8 = sg_q * 8u;
    if (qr8 >= live_q) return;

    uint dc = sg_d * (NT * 8u);
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    float a = alpha_s[qr8 + lr];
    #pragma unroll
    for (uint j = 0u; j < NT; j++) {
        o[j].thread_elements()[0] *= a;
        o[j].thread_elements()[1] *= a;
    }
    #pragma unroll
    for (uint k8 = 0u; k8 < MTM_BK; k8 += 8u) {
        simdgroup_bfloat8x8 tw;
        simdgroup_load(tw, &w_s[qr8][k8], MTM_BK);
        #pragma unroll
        for (uint j = 0u; j < NT; j++) {
            simdgroup_bfloat8x8 tv;
            simdgroup_load(tv, &kv_s[k8][dc + j * 8u], D);
            simdgroup_multiply_accumulate(o[j], tw, tv, o[j]);
        }
    }
}

template <uint D>
struct MtmSmem {
    alignas(16) bfloat q_s[MTM_BQ][D];
    alignas(16) bfloat kv_s[MTM_BK][D];
    alignas(16) float p_s[MTM_BQ][MTM_BK];
    alignas(16) bfloat w_s[MTM_BQ][MTM_BK];
    float m_s[MTM_BQ];
    float l_s[MTM_BQ];
    float alpha_s[MTM_BQ];
    uint from_s[MTM_BQ];
    uint base_s[MTM_BQ];
    uint hi_s[MTM_BQ];
    uint slot_s[MTM_BQ];
    uint list_s[MTM_BQ];
    uint anc_lo_s[MTM_BQ];
    uint anc_hi_s[MTM_BQ];
    uint cand_s[MTM_BK];
    uint any_vis_s;
};

template <uint D, uint NSG, uint KV_FMT>
static inline void mtm_body(
    threadgroup MtmSmem<D> &sm,
    device const uchar *q_ptr, device const uchar *k_ptr, device const uchar *v_ptr,
    device const uint *ids, device const uint *slots, device const uint *positions,
    device const uchar *sinks_ptr, device const uint *tree_meta, device uchar *out_ptr,
    float scale, uint rows, uint keys, uint context, uint heads, uint kv_heads,
    uint picks, uint from_list, uint back_win, uint splits, device const uint *page_table,
    uint page_shift, uint sink_mode, uint q_bf16, uint sink_bf16, uint y_bf16,
    uint3 tg, uint tid) {
    constexpr uint D_SG = NSG / 2u;
    constexpr uint NT = D / (D_SG * 8u);
    constexpr uint THREADS = NSG * 32u;
    constexpr uint ROWS_SG = MTM_BQ / NSG;

    uint group = heads / kv_heads;
    uint sp = tg.y;
    if (sp >= splits || rows == 0u) return;

    uint kvh = 0u;
    uint q0 = 0u;
    uint live_q = 0u;
    uint row_fixed = 0u;
    if (from_list != 0u) {
        uint q_blks = (group + MTM_BQ - 1u) / MTM_BQ;
        uint rk_blks = kv_heads * q_blks;
        row_fixed = tg.x / rk_blks;
        uint rem = tg.x % rk_blks;
        kvh = rem / q_blks;
        uint qb = rem % q_blks;
        if (row_fixed >= rows) return;
        q0 = qb * MTM_BQ;
        live_q = min(MTM_BQ, group - q0);
    } else {
        uint total_q = rows * group;
        uint q_blks = (total_q + MTM_BQ - 1u) / MTM_BQ;
        kvh = tg.x / q_blks;
        uint qb = tg.x % q_blks;
        if (kvh >= kv_heads) return;
        q0 = qb * MTM_BQ;
        live_q = (q0 < total_q) ? min(MTM_BQ, total_q - q0) : 0u;
    }
    if (live_q == 0u) return;

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    float qscale = scale * MTM_LOG2E;

    if (tid < MTM_BQ) {
        if (tid < live_q) {
            uint row = (from_list != 0u) ? row_fixed : ((q0 + tid) / group);
            uint head = kvh * group + ((from_list != 0u) ? (q0 + tid) : ((q0 + tid) % group));
            uint sl = slots[row];
            uint pos = positions[row];
            uint from = (back_win < 0xFFFFFFFFu && pos > back_win) ? (pos - back_win) : 0u;
            ulong moff = ulong(row) * 3ul;
            uint base = tree_meta[moff];
            uint hi = (base <= 0xFFFFFFBFu && base + 64u < keys) ? (base + 64u) : keys;
            sm.slot_s[tid] = sl;
            sm.list_s[tid] = row * heads + head;
            sm.from_s[tid] = from;
            sm.base_s[tid] = base;
            sm.hi_s[tid] = hi;
            sm.anc_lo_s[tid] = tree_meta[moff + 1ul];
            sm.anc_hi_s[tid] = tree_meta[moff + 2ul];
        } else {
            sm.slot_s[tid] = MTM_NONE;
            sm.list_s[tid] = 0u;
            sm.from_s[tid] = 0u;
            sm.base_s[tid] = 0u;
            sm.hi_s[tid] = 0u;
            sm.anc_lo_s[tid] = 0u;
            sm.anc_hi_s[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage queries into bfloat16 threadgroup memory.
    {
        constexpr uint T_PER_ROW = D / 8u;
        constexpr uint STEP = THREADS / T_PER_ROW;
        uint d8 = (tid & (T_PER_ROW - 1u)) << 3u;
        uint r0 = tid / T_PER_ROW;
        #pragma unroll
        for (uint r = r0; r < MTM_BQ; r += STEP) {
            ulong2 q8 = ulong2(0ul);
            if (r < live_q) {
                ulong off = ulong(sm.list_s[r]) * ulong(D) + ulong(d8);
                if (q_bf16 != 0u) {
                    q8 = *(device const ulong2 *)((device const bfloat *)q_ptr + off);
                } else {
                    float4 f0 = *(device const float4 *)((device const float *)q_ptr + off);
                    float4 f1 = *(device const float4 *)((device const float *)q_ptr + off + 4ul);
                    q8 = ulong2(as_type<ulong>(mtm_to_bf4(f0)), as_type<ulong>(mtm_to_bf4(f1)));
                }
            }
            *(threadgroup ulong2 *)(&sm.q_s[r][d8]) = q8;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_passes = 1u;
    if (from_list == 0u) {
        uint slot0 = sm.slot_s[0];
        bool same_slot = true;
        for (uint j = 1u; j < live_q; j++) {
            if (sm.slot_s[j] != slot0) same_slot = false;
        }
        max_passes = same_slot ? 1u : live_q;
    }

    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = sm.slot_s[pass];
        if (slot != MTM_NONE) {
            for (uint j = 0u; j < pass; j++) {
                if (sm.slot_s[j] == slot) slot = MTM_NONE;
            }
        }
        if (slot == MTM_NONE) continue;

        if (tid < MTM_BQ) {
            float m_init = mtm_neg_inf();
            float l_init = 0.0f;
            if (tid < live_q && sm.slot_s[tid] == slot && sink_mode != 0u && sp == 0u) {
                uint lst = sm.list_s[tid];
                ulong s_idx = (sink_mode == 2u) ? ulong(lst) : ulong(lst % heads);
                float sv = mtm_load_scalar(sinks_ptr, s_idx, sink_bf16);
                if (sv > mtm_neg_inf()) {
                    m_init = sv * MTM_LOG2E;
                    l_init = 1.0f;
                }
            }
            sm.m_s[tid] = m_init;
            sm.l_s[tid] = l_init;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo = 0u;
        uint hi = picks;
        if (from_list == 0u) {
            lo = keys;
            hi = 0u;
            for (uint r = 0u; r < live_q; r++) {
                if (sm.slot_s[r] == slot && sm.hi_s[r] > sm.from_s[r]) {
                    lo = min(lo, sm.from_s[r]);
                    hi = max(hi, sm.hi_s[r]);
                }
            }
        }
        uint n_tiles = (hi > lo) ? ((hi - lo + MTM_BK - 1u) / MTM_BK) : 0u;
        uint tiles_per_sp = (n_tiles + splits - 1u) / splits;
        uint t_start = sp * tiles_per_sp;
        uint t_end = min(t_start + tiles_per_sp, n_tiles);

        simdgroup_float8x8 o[NT];
        #pragma unroll
        for (uint j = 0u; j < NT; j++) {
            o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        uint fl_from = sm.from_s[0];
        uint fl_base = sm.base_s[0];
        ulong fl_anc = ulong(sm.anc_lo_s[0]) | (ulong(sm.anc_hi_s[0]) << 32u);

        for (uint ti = t_start; ti < t_end; ti++) {
            uint k0 = lo + ti * MTM_BK;
            uint live = min(MTM_BK, hi - k0);

            if (from_list != 0u) {
                if (simd == 0u) {
                    uint cand = MTM_NONE;
                    if (lane < live) {
                        uint raw = ids[ulong(row_fixed) * ulong(picks) + ulong(k0 + lane)];
                        if (mtm_key_vis(raw, fl_from, keys, fl_base, fl_anc)) cand = raw;
                    }
                    sm.cand_s[lane] = cand;
                    uint any_v = simd_or((cand != MTM_NONE) ? 1u : 0u);
                    if (lane == 0u) sm.any_vis_s = any_v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sm.any_vis_s == 0u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }
                mtm_stage_listed<D, NSG, KV_FMT>(
                    sm.kv_s, k_ptr, slot, kvh, kv_heads, context, page_shift, page_table,
                    sm.cand_s, tid);
            } else {
                mtm_stage_dense<D, NSG, KV_FMT>(
                    sm.kv_s, k_ptr, slot, kvh, kv_heads, context, page_shift, page_table, k0, live,
                    tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mtm_qk_mma<D, NSG>(sm.q_s, sm.kv_s, sm.p_s, simd, live_q);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Softmax over 32 keys, then stage V before barrier.
            #pragma unroll
            for (uint ri = 0u; ri < ROWS_SG; ri++) {
                uint r = simd * ROWS_SG + ri;
                bool seen = false;
                if (r < live_q && sm.slot_s[r] == slot && lane < live) {
                    if (from_list != 0u) {
                        seen = (sm.cand_s[lane] != MTM_NONE);
                    } else {
                        ulong anc = ulong(sm.anc_lo_s[r]) | (ulong(sm.anc_hi_s[r]) << 32u);
                        seen = mtm_key_vis(k0 + lane, sm.from_s[r], keys, sm.base_s[r], anc);
                    }
                }
                float score = seen ? (sm.p_s[r][lane] * qscale) : mtm_neg_inf();
                float top = simd_max(score);
                if (top == mtm_neg_inf()) {
                    sm.w_s[r][lane] = bfloat(0.0bf);
                    if (lane == 0u) sm.alpha_s[r] = 1.0f;
                    continue;
                }
                float m_old = sm.m_s[r];
                float l_old = sm.l_s[r];
                float m_new = max(m_old, top);
                float alpha = (m_old > mtm_neg_inf()) ? mtm_exp2_diff(m_old, m_new) : 0.0f;
                float w = (seen && score > mtm_neg_inf()) ? mtm_exp2_diff(score, m_new) : 0.0f;
                float psum = simd_sum(w);
                sm.w_s[r][lane] = bfloat(w);
                if (lane == 0u) {
                    sm.m_s[r] = m_new;
                    sm.l_s[r] = fma(l_old, alpha, psum);
                    sm.alpha_s[r] = alpha;
                }
            }

            if (from_list != 0u) {
                mtm_stage_listed<D, NSG, KV_FMT>(
                    sm.kv_s, v_ptr, slot, kvh, kv_heads, context, page_shift, page_table,
                    sm.cand_s, tid);
            } else {
                mtm_stage_dense<D, NSG, KV_FMT>(
                    sm.kv_s, v_ptr, slot, kvh, kv_heads, context, page_shift, page_table, k0, live,
                    tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mtm_pv_mma<D, NSG, NT>(sm.w_s, sm.kv_s, sm.alpha_s, simd, lane, live_q, o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reuse kv_s as float[16][D] output staging buffer.
        threadgroup float *o_s = (threadgroup float *)&sm.kv_s[0][0];
        uint sg_q = simd / D_SG;
        uint sg_d = simd % D_SG;
        uint qr8 = sg_q * 8u;
        uint dc = sg_d * (NT * 8u);
        if (qr8 < live_q) {
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                simdgroup_store(o[j], o_s + qr8 * D + dc + j * 8u, D);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint W2 = D / 2u;
        for (uint idx = tid; idx < live_q * W2; idx += THREADS) {
            uint r = idx / W2;
            uint c = (idx % W2) << 1u;
            if (sm.slot_s[r] != slot) continue;
            uint lst = sm.list_s[r];
            float2 ov = *(threadgroup const float2 *)(o_s + r * D + c);
            if (splits == 1u) {
                float inv_l = (sm.l_s[r] > 0.0f) ? (1.0f / sm.l_s[r]) : 0.0f;
                float2 res = ov * inv_l;
                ulong o_off = ulong(lst) * ulong(D) + ulong(c);
                if (y_bf16 != 0u) {
                    ((device ushort *)out_ptr)[o_off] = mtm_f32_bf16(res.x);
                    ((device ushort *)out_ptr)[o_off + 1ul] = mtm_f32_bf16(res.y);
                } else {
                    *(device float2 *)((device float *)out_ptr + o_off) = res;
                }
            } else {
                device float *part = (device float *)out_ptr;
                ulong stride = ulong(D + 2u);
                ulong p_base = (ulong(lst) * ulong(splits) + ulong(sp)) * stride;
                *(device float2 *)(part + p_base + ulong(c)) = ov;
                if (c == 0u) {
                    part[p_base + ulong(D)] =
                        (sm.l_s[r] > 0.0f) ? (sm.m_s[r] * MTM_LN2) : mtm_neg_inf();
                    part[p_base + ulong(D) + 1ul] = sm.l_s[r];
                }
            }
        }
        if (pass + 1u < max_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MTM_ARGS                                                                          \
    device const uchar *q_ptr [[buffer(0)]],                                              \
    device const uchar *k_ptr [[buffer(1)]],                                              \
    device const uchar *v_ptr [[buffer(2)]],                                              \
    device const uint *ids [[buffer(3)]],                                                 \
    device const uint *slots [[buffer(4)]],                                               \
    device const uint *positions [[buffer(5)]],                                           \
    device const uchar *sinks_ptr [[buffer(6)]],                                          \
    device const uint *tree_meta [[buffer(7)]],                                           \
    device uchar *out_ptr [[buffer(8)]],                                                  \
    constant float &scale [[buffer(9)]],                                                  \
    constant uint &rows [[buffer(10)]],                                                   \
    constant uint &keys [[buffer(11)]],                                                   \
    constant uint &context [[buffer(12)]],                                                \
    constant uint &heads [[buffer(13)]],                                                  \
    constant uint &kv_heads [[buffer(14)]],                                               \
    constant uint &picks [[buffer(15)]],                                                  \
    constant uint &from_list [[buffer(16)]],                                              \
    constant uint &back_win [[buffer(17)]],                                               \
    constant uint &splits [[buffer(18)]],                                                 \
    device const uint *page_table [[buffer(19)]],                                         \
    constant uint &page_shift [[buffer(20)]],                                             \
    constant uint &sink_mode [[buffer(21)]],                                              \
    constant uint &q_bf16 [[buffer(22)]],                                                 \
    constant uint &sink_bf16 [[buffer(23)]],                                              \
    constant uint &y_bf16 [[buffer(24)]],                                                 \
    uint3 tg [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]]

#define MTM_ENTRY(NAME, D, NSG, FMT)                                                      \
    kernel void NAME(MTM_ARGS) {                                                          \
        threadgroup MtmSmem<D> sm;                                                        \
        mtm_body<D, NSG, FMT>(                                                            \
            sm, q_ptr, k_ptr, v_ptr, ids, slots, positions, sinks_ptr, tree_meta,         \
            out_ptr, scale, rows, keys, context, heads, kv_heads, picks, from_list,       \
            back_win, splits, page_table, page_shift, sink_mode, q_bf16, sink_bf16,       \
            y_bf16, tg, tid);                                                             \
    }

MTM_ENTRY(mt_mma_fp8_d64, 64u, 4u, 0u)
MTM_ENTRY(mt_mma_bf16_d64, 64u, 4u, 1u)
MTM_ENTRY(mt_mma_fp8_d128, 128u, 4u, 0u)
MTM_ENTRY(mt_mma_bf16_d128, 128u, 4u, 1u)
MTM_ENTRY(mt_mma_fp8_d256, 256u, 8u, 0u)
MTM_ENTRY(mt_mma_bf16_d256, 256u, 8u, 1u)
