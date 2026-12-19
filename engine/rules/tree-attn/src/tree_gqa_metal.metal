// Metal SIMD-group tree GQA attention and split-K reduce.

#include <metal_stdlib>
using namespace metal;

constant uint MT_GQA_THREADS = 128u;
constant uint MT_RED_THREADS = 256u;

static inline float mt_neg_inf() {
    return as_type<float>(0xFF800000u);
}

static inline float mt_bf16_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

static inline ushort mt_f32_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

// Decodes one E4M3 byte to float32.
static inline float mt_e4m3_f32(uchar b) {
    uint s = (uint(b) >> 7u) << 31u;
    uint e = (uint(b) >> 3u) & 0xFu;
    uint m = uint(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return as_type<float>(s);
        float v = float(m) * (1.0f / 512.0f);
        return (s != 0u) ? -v : v;
    }
    if (e == 15u && m == 7u) return as_type<float>(s | 0x7FC00000u);
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

static inline float mt_load_io(device const uchar *p, ulong idx, uint is_bf16) {
    if (is_bf16 != 0u) {
        return mt_bf16_f32(((device const ushort *)p)[idx]);
    }
    return ((device const float *)p)[idx];
}

static inline void mt_store_io(device uchar *p, ulong idx, float v, uint is_bf16) {
    if (is_bf16 != 0u) {
        ((device ushort *)p)[idx] = mt_f32_bf16(v);
    } else {
        ((device float *)p)[idx] = v;
    }
}

// KV_FMT: 0 FP8, 1 BF16, 2 F32, 3 F16.
template <uint KV_FMT>
static inline float mt_load_kv(device const uchar *p, ulong idx) {
    if constexpr (KV_FMT == 0u) {
        return mt_e4m3_f32(p[idx]);
    } else if constexpr (KV_FMT == 1u) {
        return mt_bf16_f32(((device const ushort *)p)[idx]);
    } else if constexpr (KV_FMT == 3u) {
        return float(((device const half *)p)[idx]);
    } else {
        return ((device const float *)p)[idx];
    }
}

static inline ulong mt_kept_row(
    device const uint *pt, uint slot, uint pos, uint ctx, uint sh) {
    if (sh == 0u) return ulong(slot) * ulong(ctx) + ulong(pos);
    if (sh == 32u) return ulong(slot) * ulong(ctx) + ulong(pos % ctx);
    uint pg = pt[ulong(slot) * ulong(ctx) + ulong(pos >> sh)];
    return (ulong(pg & 0x3FFFFFFFu) << sh) | ulong(pos & ((1u << sh) - 1u));
}

static inline bool mt_key_vis(uint key, uint from, uint keys, uint base, ulong anc) {
    if (key < from || key >= keys) return false;
    if (key < base) return true;
    uint off = key - base;
    return (off < 64u) && (((anc >> off) & 1ul) != 0ul);
}

static inline float mt_exp_diff(float x, float m_max) {
    return (x == m_max) ? 1.0f : exp(x - m_max);
}

template <uint KV_FMT>
static inline void mt_vec_body(
    device const uchar *q_ptr, device const uchar *k_ptr, device const uchar *v_ptr,
    device const uint *ids, device const uint *slots, device const uint *positions,
    device const uchar *sinks_ptr, device const uint *tree_meta, device uchar *out_ptr,
    float scale, uint rows, uint keys, uint context, uint heads, uint kv_heads,
    uint k_dim, uint v_dim, uint picks, uint from_list, uint back_win, uint splits,
    device const uint *page_table, uint page_shift, uint sink_mode, uint q_bf16,
    uint sink_bf16, uint y_bf16, uint3 tg, uint tid) {
    uint h_blocks = (heads + 3u) >> 2u;
    uint row = tg.x / h_blocks;
    uint h = ((tg.x % h_blocks) << 2u) + (tid >> 5u);
    uint split = tg.y;
    uint lane = tid & 31u;
    if (row >= rows || split >= splits || h >= heads) return;

    uint kvh = h / (heads / kv_heads);
    uint slot = slots[row];
    uint pos = positions[row];
    uint from = (back_win < 0xFFFFFFFFu && pos > back_win) ? (pos - back_win) : 0u;
    ulong moff = ulong(row) * 3ul;
    uint base = tree_meta[moff];
    ulong anc = ulong(tree_meta[moff + 1ul]) | (ulong(tree_meta[moff + 2ul]) << 32u);

    uint range_lo = 0u;
    uint total = picks;
    if (from_list == 0u) {
        uint hi = (base <= 0xFFFFFFBFu && base + 64u < keys) ? (base + 64u) : keys;
        range_lo = from;
        total = (hi > from) ? (hi - from) : 0u;
    }
    uint chunk = (total / splits) + uint((total % splits) != 0u);
    ulong beg = min(ulong(split) * ulong(chunk), ulong(total));
    ulong end = min(beg + ulong(chunk), ulong(total));
    uint p_begin = uint(beg);
    uint p_end = uint(end);

    float q_reg[8];
    float acc[8];
    ulong q_base = (ulong(row) * ulong(heads) + ulong(h)) * ulong(k_dim);
    #pragma unroll
    for (uint i = 0u; i < 8u; i++) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < k_dim) ? mt_load_io(q_ptr, q_base + ulong(d), q_bf16) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = mt_neg_inf();
    float l = 0.0f;
    if (sink_mode != 0u && split == 0u) {
        ulong s_idx = (sink_mode == 2u) ? (ulong(row) * ulong(heads) + ulong(h)) : ulong(h);
        float sv = mt_load_io(sinks_ptr, s_idx, sink_bf16);
        if (sv > mt_neg_inf()) {
            m = sv;
            l = 1.0f;
        }
    }

    for (uint p = p_begin; p < p_end; p++) {
        uint cand = (from_list != 0u) ? ids[ulong(row) * ulong(picks) + ulong(p)] : (range_lo + p);
        if (!mt_key_vis(cand, from, keys, base, anc)) continue;

        ulong kv_row = mt_kept_row(page_table, slot, cand, context, page_shift);
        ulong k_base = (kv_row * ulong(kv_heads) + ulong(kvh)) * ulong(k_dim);
        float dot_v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            uint d = lane + i * 32u;
            if (d < k_dim) {
                dot_v = fma(q_reg[i], mt_load_kv<KV_FMT>(k_ptr, k_base + ulong(d)), dot_v);
            }
        }
        float score = simd_sum(dot_v) * scale;
        if (score == mt_neg_inf()) continue;

        float m_new = max(m, score);
        float alpha = (m > mt_neg_inf()) ? mt_exp_diff(m, m_new) : 0.0f;
        float w = mt_exp_diff(score, m_new);
        l = fma(l, alpha, w);
        m = m_new;

        ulong v_base = (kv_row * ulong(kv_heads) + ulong(kvh)) * ulong(v_dim);
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            uint d = lane + i * 32u;
            if (d < v_dim) {
                acc[i] = fma(acc[i], alpha, w * mt_load_kv<KV_FMT>(v_ptr, v_base + ulong(d)));
            }
        }
    }

    if (splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        ulong o_base = (ulong(row) * ulong(heads) + ulong(h)) * ulong(v_dim);
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            uint d = lane + i * 32u;
            if (d < v_dim) {
                mt_store_io(out_ptr, o_base + ulong(d), acc[i] * inv_l, y_bf16);
            }
        }
    } else {
        device float *part = (device float *)out_ptr;
        ulong stride = ulong(v_dim + 2u);
        ulong p_base = ((ulong(row) * ulong(heads) + ulong(h)) * ulong(splits) + ulong(split)) * stride;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            uint d = lane + i * 32u;
            if (d < v_dim) part[p_base + ulong(d)] = acc[i];
        }
        if (lane == 0u) {
            part[p_base + ulong(v_dim)] = m;
            part[p_base + ulong(v_dim) + 1ul] = l;
        }
    }
}

#define MT_VEC_ARGS                                                                       \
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
    constant uint &k_dim [[buffer(15)]],                                                  \
    constant uint &v_dim [[buffer(16)]],                                                  \
    constant uint &picks [[buffer(17)]],                                                  \
    constant uint &from_list [[buffer(18)]],                                              \
    constant uint &back_win [[buffer(19)]],                                               \
    constant uint &splits [[buffer(20)]],                                                 \
    device const uint *page_table [[buffer(21)]],                                         \
    constant uint &page_shift [[buffer(22)]],                                             \
    constant uint &sink_mode [[buffer(23)]],                                              \
    constant uint &q_bf16 [[buffer(24)]],                                                 \
    constant uint &sink_bf16 [[buffer(25)]],                                              \
    constant uint &y_bf16 [[buffer(26)]],                                                 \
    uint3 tg [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]]

#define MT_VEC_ENTRY(NAME, FMT)                                                           \
    kernel void NAME(MT_VEC_ARGS) {                                                       \
        mt_vec_body<FMT>(                                                                 \
            q_ptr, k_ptr, v_ptr, ids, slots, positions, sinks_ptr, tree_meta, out_ptr,    \
            scale, rows, keys, context, heads, kv_heads, k_dim, v_dim, picks, from_list,  \
            back_win, splits, page_table, page_shift, sink_mode, q_bf16, sink_bf16,       \
            y_bf16, tg, tid);                                                             \
    }

MT_VEC_ENTRY(mt_tree_gqa_fp8, 0u)
MT_VEC_ENTRY(mt_tree_gqa_bf16, 1u)
MT_VEC_ENTRY(mt_tree_gqa_f32, 2u)
MT_VEC_ENTRY(mt_tree_gqa_f16, 3u)

// Combines split-K partials into final f32 or bf16 output.
kernel void mt_tree_reduce(
    device const float *part [[buffer(0)]],
    device uchar *out_ptr [[buffer(1)]],
    constant uint &total_heads [[buffer(2)]],
    constant uint &splits [[buffer(3)]],
    constant uint &v_dim [[buffer(4)]],
    constant uint &y_bf16 [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint hid = tg.x;
    if (hid >= total_heads || tid >= v_dim) return;
    ulong stride = ulong(v_dim + 2u);
    ulong base = ulong(hid) * ulong(splits) * stride;

    float best = mt_neg_inf();
    for (uint s = 0u; s < splits; s++) {
        ulong p = base + ulong(s) * stride;
        float l = part[p + ulong(v_dim) + 1ul];
        if (l > 0.0f) best = max(best, part[p + ulong(v_dim)]);
    }
    float denom = 0.0f;
    float sum = 0.0f;
    for (uint s = 0u; s < splits; s++) {
        ulong p = base + ulong(s) * stride;
        float l = part[p + ulong(v_dim) + 1ul];
        if (l > 0.0f) {
            float sc = mt_exp_diff(part[p + ulong(v_dim)], best);
            denom = fma(l, sc, denom);
            sum = fma(part[p + ulong(tid)], sc, sum);
        }
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    mt_store_io(out_ptr, ulong(hid) * ulong(v_dim) + ulong(tid), sum * inv, y_bf16);
}
