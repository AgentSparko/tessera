// Listed-key attention on simdgroup and Metal 4 tensor ops.

constant uint LM_THREADS = 256u;
constant uint LM_BK = 8u;
constant uint LM_TX_BK = 32u;

struct LmCtx {
    device const uchar *q_buf, *k_buf, *v_buf;
    device const uint *ids, *slots, *positions, *page_table;
    device uchar *out_buf;
    float scale;
    uint rows, keys, heads, kv_heads, picks, before, after, splits;
    uint kept_param, page_shift, page_mask, flags;
};

template <uint D>
struct LmSmem {
    float k_s[LM_BK * (D + 4u)], v_s[LM_BK * (D + 4u)];
    float s_red[8][8][LM_BK], p_s[8u * LM_BK];
    float m_s[8], l_s[8], corr_s[8];
    uint valid_s[LM_BK], stop_s;
};

// Base-2 online softmax for legacy 8-head tiles.
template <uint D>
static inline void lm_softmax(threadgroup LmSmem<D> &sm, float qscale, float lg_f, uint tid) {
    if (tid >= 8u * LM_BK) return;
    uint sh = tid >> 3u, sk = tid & 7u;
    bool ok = sm.valid_s[sk] != 0u;
    float score = -INFINITY;
    if (ok) {
        score = (sm.s_red[0][sh][sk] + sm.s_red[1][sh][sk] + sm.s_red[2][sh][sk] +
                 sm.s_red[3][sh][sk] + sm.s_red[4][sh][sk] + sm.s_red[5][sh][sk] +
                 sm.s_red[6][sh][sk] + sm.s_red[7][sh][sk]) * qscale;
    }
    float tmax = score;
    for (uint off = 1u; off <= 4u; off <<= 1u) tmax = max(tmax, simd_shuffle_xor(tmax, off));
    float old_m = sm.m_s[sh], old_l = sm.l_s[sh];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float next_m = max(old_m, tmax), safe = (next_m == -INFINITY) ? 0.0f : next_m;
    float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
    float pv = ok ? exp2(score - safe - lg_f) : 0.0f, psum = pv;
    for (uint off = 1u; off <= 4u; off <<= 1u) psum += simd_shuffle_xor(psum, off);
    sm.p_s[sh * LM_BK + sk] = pv;
    if (sk == 0u) { sm.m_s[sh] = next_m; sm.l_s[sh] = old_l * corr + psum; sm.corr_s[sh] = corr; }
}

template <uint D, uint FMT>
static inline void lm_body(thread const LmCtx &c, uint3 tg, uint tid, threadgroup LmSmem<D> &sm) {
    constexpr uint STRIDE = D + 4u, DS = D / 8u, NT = DS / 8u, QUADS = D / 4u;
    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = (group + 7u) >> 3u, split = tg.y;
    uint row = tg.x / (c.kv_heads * hgroups), rest = tg.x - row * (c.kv_heads * hgroups);
    uint kvh = rest / hgroups, hg = rest - kvh * hgroups;
    if (row >= c.rows || split >= c.splits) return;
    uint h0 = kvh * group + hg * 8u, nh = min(8u, group - hg * 8u);
    uint slot = c.slots[row], pos = c.positions[row];
    uint from = (pos > c.before) ? (pos - c.before) : 0u;
    uint to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
    uint start = (from_list == 0u) ? from : 0u;
    float qscale = c.scale * MLA_LOG2E;
    float lg_f = float(32u - clz(max(c.picks, 1u) - 1u));
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
    if (tid < 8u) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    for (uint i = tid; i < 8u * QUADS; i += LM_THREADS) {
        uint h = i / QUADS, d = (i - h * QUADS) * 4u;
        float4 qv = (h < nh) ? kv_load4_plain(c.q_buf, (ulong(row) * c.heads + h0 + h) * D + d, q_fmt)
                             : float4(0.0f);
        *(threadgroup float4 *)(sm.k_s + h * STRIDE + d) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
    uint tiles = total / LM_BK + ((total % LM_BK) != 0u ? 1u : 0u);
    uint per = (tiles + c.splits - 1u) / c.splits;
    ulong span = ulong(per) * LM_BK;
    uint p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
    uint p_end = uint(min(ulong(p_begin) + span, ulong(stop)));

    uint simd = tid >> 5u, lane = tid & 31u, col_base = simd * DS;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    simdgroup_float8x8 q_mat[NT], o_acc[NT];
    for (uint s = 0u; s < NT; s++) {
        simdgroup_load(q_mat[s], sm.k_s + col_base + s * 8u, STRIDE);
        o_acc[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p0 = p_begin; p0 < p_end; p0 += LM_BK) {
        uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + simd, p_end);
        if (lane == 0u) sm.valid_s[simd] = (j_id != 0xFFFFFFFFu) ? 1u : 0u;
        if (j_id != 0xFFFFFFFFu) {
            uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            ulong base = (ulong(kv_row) * c.kv_heads + kvh) * D;
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.k_buf, base + q4 * 4u);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.v_buf, base + q4 * 4u);
            }
        } else {
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint s = 0u; s < NT; s++) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, sm.k_s + col_base + s * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_mat[s], kb, s_acc);
        }
        simdgroup_store(s_acc, &sm.s_red[simd][0][0], LM_BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        lm_softmax<D>(sm, qscale, lg_f, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_corr = sm.corr_s[tile_row];
        simdgroup_float8x8 pm;
        simdgroup_load(pm, sm.p_s, LM_BK);
        for (uint j = 0u; j < NT; j++) {
            simdgroup_float8x8 vb, part;
            simdgroup_load(vb, sm.v_s + col_base + j * 8u, STRIDE);
            simdgroup_multiply(part, pm, vb);
            for (uint e = 0u; e < 2u; e++) {
                o_acc[j].thread_elements()[e] = o_acc[j].thread_elements()[e] * row_corr + part.thread_elements()[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint h = tile_row;
    bool whole = c.splits == 1u;
    ulong stride = whole ? ulong(D) : ulong(D + 2u);
    ulong lead = ((ulong(row) * c.heads + h0 + h) * c.splits + split) * stride;
    if (!whole && tid < nh) {
        ulong at = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * stride;
        ((device float *)c.out_buf)[at] = sm.m_s[tid];
        ((device float *)c.out_buf)[at + 1u] = sm.l_s[tid];
    }
    if (h >= nh) return;
    float l = sm.l_s[h], norm = whole ? ((l > 0.0f) ? (1.0f / l) : 0.0f) : 1.0f;
    ulong at = lead + (whole ? 0ul : 2ul) + col_base + tile_col;
    for (uint j = 0u; j < NT; j++)
        mla_store2(c.out_buf, at + j * 8u, float2(o_acc[j].thread_elements()[0], o_acc[j].thread_elements()[1]) * norm, whole ? out_fmt : uint(KV_F32));
}

#define LM_ARGS device const uchar *q_buf [[buffer(0)]], device const uchar *k_buf [[buffer(1)]], \
    device const uchar *v_buf [[buffer(2)]], device const uint *ids [[buffer(3)]], \
    device const uint *slots [[buffer(4)]], device const uint *positions [[buffer(5)]], \
    device const uint *page_table [[buffer(6)]], device uchar *out_buf [[buffer(7)]], \
    constant float &scale [[buffer(8)]], constant uint &rows [[buffer(9)]], constant uint &keys [[buffer(10)]], \
    constant uint &heads [[buffer(11)]], constant uint &kv_heads [[buffer(12)]], constant uint &picks [[buffer(13)]], \
    constant uint &before [[buffer(14)]], constant uint &after [[buffer(15)]], constant uint &splits [[buffer(16)]], \
    constant uint &kept_param [[buffer(17)]], constant uint &page_shift [[buffer(18)]], \
    constant uint &page_mask [[buffer(19)]], constant uint &flags [[buffer(20)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define LM_CTX_INIT LmCtx c = {q_buf, k_buf, v_buf, ids, slots, positions, page_table, out_buf, scale, rows, keys, heads, kv_heads, picks, before, after, splits, kept_param, page_shift, page_mask, flags}

#define LM_ENTRY(NAME, D, FMT) kernel void NAME(LM_ARGS) { \
    LM_CTX_INIT; threadgroup LmSmem<D> sm; lm_body<D, FMT>(c, tg, tid, sm); }

#define LM_DIM(D) LM_ENTRY(lm_##D##_f32, D##u, KV_F32) LM_ENTRY(lm_##D##_bf16, D##u, KV_BF16) \
    LM_ENTRY(lm_##D##_f16, D##u, KV_F16) LM_ENTRY(lm_##D##_fp8, D##u, KV_FP8)

LM_DIM(64)
LM_DIM(128)
LM_DIM(192)
LM_DIM(256)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using LmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using LmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using LmTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using LmTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

template <uint D, uint GH>
struct LmTxSmem {
    bfloat kv_s[LM_TX_BK * (D + 8u)];
    float s_s[GH * LM_TX_BK];
    bfloat p_s[GH * LM_TX_BK];
    float m_s[GH], l_s[GH], corr_s[GH];
    uint valid_s[LM_TX_BK], stop_s;
    atomic_uint any_corr;
};

template <uint FMT>
static inline ulong2 lm_load8_bf16(device const uchar *buf, ulong off) {
    if constexpr (FMT == KV_BF16) {
        return *(device const ulong2 *)(buf + (off << 1u));
    } else if constexpr (FMT == KV_F16) {
        half4 h0 = *(device const half4 *)(buf + (off << 1u));
        half4 h1 = *(device const half4 *)(buf + ((off + 4ul) << 1u));
        return ulong2(as_type<ulong>(bfloat4(float4(h0))), as_type<ulong>(bfloat4(float4(h1))));
    } else {
        float4 f0 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off)));
        float4 f1 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off + 4ul)));
        return ulong2(as_type<ulong>(bfloat4(f0)), as_type<ulong>(bfloat4(f1)));
    }
}

template <uint D, uint GH>
static inline void lm_tx_softmax(
    threadgroup LmTxSmem<D, GH> &sm,
    uint nh,
    float qscale,
    float lg_f,
    uint simd,
    uint lane,
    uint sgs) {
    for (uint sh = simd; sh < GH; sh += sgs) {
        bool ok = (sh < nh) && (sm.valid_s[lane] != 0u);
        float score = ok ? (sm.s_s[sh * LM_TX_BK + lane] * qscale) : -INFINITY;
        float tmax = simd_max(score);
        float old_m = sm.m_s[sh], old_l = sm.l_s[sh];
        float next_m = max(old_m, tmax);
        float safe = (next_m == -INFINITY) ? 0.0f : next_m;
        float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
        float pv = ok ? exp2(score - safe - lg_f) : 0.0f;
        float psum = simd_sum(pv);
        sm.p_s[sh * LM_TX_BK + lane] = bfloat(pv);
        if (lane == 0u) {
            sm.m_s[sh] = next_m;
            sm.l_s[sh] = old_l * corr + psum;
            sm.corr_s[sh] = corr;
            if (old_l > 0.0f && corr != 1.0f) {
                atomic_store_explicit(&sm.any_corr, 1u, memory_order_relaxed);
            }
        }
    }
}

template <typename CoOp>
static inline void lm_tx_zero(thread CoOp &o) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) o[i] = 0.0f;
    }
}

template <typename CoOp>
static inline void lm_tx_write(
    thread const CoOp &o,
    uint col0,
    thread const LmCtx &c,
    threadgroup const float *l_s,
    uint row,
    uint h0,
    uint nh,
    uint split,
    uint out_fmt,
    uint d_width) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        auto at = o.get_multidimensional_index(i);
        uint col = col0 + uint(at[0]), h = uint(at[1]);
        if (h >= nh) continue;
        if (c.splits == 1u) {
            float inv = (l_s[h] > 0.0f) ? (1.0f / l_s[h]) : 0.0f;
            kv_store1(c.out_buf, (ulong(row) * c.heads + h0 + h) * d_width + col, o[i] * inv, out_fmt);
        } else {
            ulong ob = ((ulong(row) * c.heads + h0 + h) * c.splits + split) * ulong(d_width + 2u);
            ((device float *)c.out_buf)[ob + 2ull + col] = o[i];
        }
    }
}

// Metal 4 matmul2d listed attention.
template <uint D, uint FMT, uint GH, uint SGS>
static inline void lm_tx_body(
    thread const LmCtx &c,
    uint3 tg,
    uint tid,
    threadgroup LmTxSmem<D, GH> &sm) {
    constexpr uint NTH = SGS * 32u, STRIDE = D + 8u;
    constexpr uint VD = (D == 128u || D == 256u) ? 128u : 64u;
    constexpr uint NC = D / VD;
    constexpr uint LPR = NTH / LM_TX_BK;
    constexpr uint E8 = D / 8u;
    constexpr uint VSTEP = E8 / LPR;

    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = (group + GH - 1u) / GH, split = tg.y;
    uint row = tg.x / (c.kv_heads * hgroups), rest = tg.x - row * (c.kv_heads * hgroups);
    uint kvh = rest / hgroups, hg = rest - kvh * hgroups;
    if (row >= c.rows || split >= c.splits) return;
    uint h0 = kvh * group + hg * GH, nh = min(GH, group - hg * GH);
    uint slot = c.slots[row], pos = c.positions[row];
    uint from = (pos > c.before) ? (pos - c.before) : 0u;
    uint to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
    uint start = (from_list == 0u) ? from : 0u;
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
    if (tid < GH) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
    uint tiles = (total + LM_TX_BK - 1u) / LM_TX_BK;
    uint per = (tiles + c.splits - 1u) / c.splits;
    ulong span = ulong(per) * LM_TX_BK;
    uint p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
    uint p_end = uint(min(ulong(p_begin) + span, ulong(stop)));
    if (p_begin >= p_end) {
        mla_store_empty<NTH>(
            c.out_buf, c.q_buf, 0u, 0u, out_fmt, row, c.heads, h0, nh, D, split, c.splits, tid);
        return;
    }

    constexpr auto qk_desc = matmul2d_descriptor(
        GH, LM_TX_BK, int(D), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        GH, int(VD), LM_TX_BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;
    auto o0 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    lm_tx_zero(o0);
    if constexpr (NC >= 2u) lm_tx_zero(o1);
    if constexpr (NC >= 3u) lm_tx_zero(o2);

    ulong q_off = (ulong(row) * c.heads + h0) * D;
    LmDevF tqf((device float *)(c.q_buf + q_off * 4ull), dextents<int32_t, 2>(int(D), int(nh)), array<int32_t, 2>({1, int(D)}));
    LmDevB tqb((device bfloat *)(c.q_buf + q_off * 2ull), dextents<int32_t, 2>(int(D), int(nh)), array<int32_t, 2>({1, int(D)}));
    LmTgB tk(sm.kv_s, dextents<int32_t, 2>(int(D), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
    LmTgF ts(sm.s_s, dextents<int32_t, 2>(int(LM_TX_BK), int(nh)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    LmTgB tp(sm.p_s, dextents<int32_t, 2>(int(LM_TX_BK), int(GH)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    LmTgB tv0(sm.kv_s, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));

    uint kr = tid / LPR, kt = tid - kr * LPR, simd = tid >> 5u, lane = tid & 31u;
    float qscale = c.scale * MLA_LOG2E;
    float lg_f = float(32u - clz(max(c.picks, 1u) - 1u));

    for (uint p0 = p_begin; p0 < p_end; p0 += LM_TX_BK) {
        if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
        uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + kr, p_end);
        bool ok = (j_id != 0xFFFFFFFFu);
        ulong kv_base = 0ul;
        if (kt == 0u) sm.valid_s[kr] = ok ? 1u : 0u;
        if (ok) {
            uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            kv_base = (ulong(kv_row) * c.kv_heads + kvh) * D;
            #pragma unroll
            for (uint s = 0u; s < VSTEP; s++) {
                uint q8 = kt + s * LPR;
                *(threadgroup ulong2 *)(sm.kv_s + kr * STRIDE + q8 * 8u) = lm_load8_bf16<FMT>(c.k_buf, kv_base + q8 * 8u);
            }
        } else {
            #pragma unroll
            for (uint s = 0u; s < VSTEP; s++) {
                uint q8 = kt + s * LPR;
                *(threadgroup ulong2 *)(sm.kv_s + kr * STRIDE + q8 * 8u) = ulong2(0ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_fmt == KV_BF16) { qk_op.run(tqb, tk, ts); } else { qk_op.run(tqf, tk, ts); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ok) {
            #pragma unroll
            for (uint s = 0u; s < VSTEP; s++) {
                uint q8 = kt + s * LPR;
                *(threadgroup ulong2 *)(sm.kv_s + kr * STRIDE + q8 * 8u) = lm_load8_bf16<FMT>(c.v_buf, kv_base + q8 * 8u);
            }
        } else {
            #pragma unroll
            for (uint s = 0u; s < VSTEP; s++) {
                uint q8 = kt + s * LPR;
                *(threadgroup ulong2 *)(sm.kv_s + kr * STRIDE + q8 * 8u) = ulong2(0ul);
            }
        }

        lm_tx_softmax<D, GH>(sm, nh, qscale, lg_f, simd, lane, SGS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p0 > p_begin && atomic_load_explicit(&sm.any_corr, memory_order_relaxed) != 0u) {
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    float rc = sm.corr_s[uint(o0.get_multidimensional_index(i)[1])];
                    if (rc != 1.0f) {
                        o0[i] *= rc;
                        if constexpr (NC >= 2u) o1[i] *= rc;
                        if constexpr (NC >= 3u) o2[i] *= rc;
                    }
                }
            }
        }
        pv_op.run(tp, tv0, o0);
        if constexpr (NC >= 2u) {
            LmTgB tv1(sm.kv_s + VD, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
            pv_op.run(tp, tv1, o1);
        }
        if constexpr (NC >= 3u) {
            LmTgB tv2(sm.kv_s + 2u * VD, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
            pv_op.run(tp, tv2, o2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    lm_tx_write(o0, 0u, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if constexpr (NC >= 2u) lm_tx_write(o1, VD, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if constexpr (NC >= 3u) lm_tx_write(o2, 2u * VD, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if (c.splits > 1u && tid < nh) {
        ulong ob = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * ulong(D + 2u);
        ((device float *)c.out_buf)[ob] = sm.m_s[tid];
        ((device float *)c.out_buf)[ob + 1u] = sm.l_s[tid];
    }
}

#define LM_TX_ENTRY(NAME, D, FMT, GH, SGS) kernel void NAME(LM_ARGS) { \
    LM_CTX_INIT; threadgroup LmTxSmem<D, GH> sm; lm_tx_body<D, FMT, GH, SGS>(c, tg, tid, sm); }

#define LM_TX_DIM(D) \
    LM_TX_ENTRY(lm_tx_##D##_bf16, D##u, KV_BF16, 16u, 8u) \
    LM_TX_ENTRY(lm_tx_##D##_f16, D##u, KV_F16, 16u, 8u) \
    LM_TX_ENTRY(lm_tx_##D##_fp8, D##u, KV_FP8, 16u, 8u)

LM_TX_DIM(64)
LM_TX_DIM(128)
LM_TX_DIM(192)
LM_TX_DIM(256)
#endif
