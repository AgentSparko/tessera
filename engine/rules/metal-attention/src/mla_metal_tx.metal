#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using MlaDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using MlaDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using MlaTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using MlaTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

template <uint GH, uint BK, uint STRIDE>
struct MlaTxSmem {
    bfloat kv_s[BK * STRIDE];
    float s_s[GH * BK];
    bfloat p_s[GH * BK];
    float m_s[GH], l_s[GH], corr_s[GH];
    uint valid_s[BK], stop_s;
    atomic_uint any_corr;
};

template <uint KV_FMT, uint D, uint GH, uint BK, uint SGS>
static inline void mla_tx_body(
    thread const MlaCtx &c,
    uint3 tg,
    uint tid,
    threadgroup MlaTxSmem<GH, BK, (BK == 32u ? 264u : (D + 8u))> &sm) {
    constexpr uint NTH = SGS * 32u, OUT_W = 512u, STRIDE = (BK == 32u) ? 264u : (D + 8u);
    constexpr uint QK_K = (BK == 32u) ? 256u : D;
    MlaRange r;
    r.kept_mode = c.flags & 3u;
    r.from_list = (c.flags >> 2u) & 1u;
    r.has_sinks = (c.flags >> 3u) & 1u;
    r.q_fmt = (c.flags >> 4u) & 3u;
    r.out_fmt = (c.flags >> 6u) & 3u;
    r.sinks_fmt = (c.flags >> 8u) & 3u;
    uint hgroups = (c.heads + GH - 1u) / GH, split = tg.x;
    r.row = tg.y / hgroups;
    uint hg = tg.y - r.row * hgroups;
    if (r.row >= c.rows || split >= c.splits) return;
    r.h0 = hg * GH; r.nh = min(GH, c.heads - r.h0); r.slot = c.slots[r.row];
    uint pos = c.positions[r.row];
    r.from = (pos > c.before) ? (pos - c.before) : 0u;
    r.to = (pos + c.after < c.keys) ? (pos + c.after + 1u) : c.keys;
    uint start = (r.from_list == 0u) ? r.from : 0u;
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, r.row, c.keys, c.picks, r.from_list, r.to);
    if (tid < GH) {
        float m = -INFINITY, l = 0.0f;
        if (tid < r.nh) mla_init_state(m, l, c.sinks, r.has_sinks, r.sinks_fmt, split, r.h0 + tid);
        sm.m_s[tid] = m; sm.l_s[tid] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total_p = (stop > start) ? (stop - start) : 0u;
    uint per_tiles = ((total_p + BK - 1u) / BK + c.splits - 1u) / c.splits;
    r.p_begin = min(start + split * per_tiles * BK, stop);
    r.p_end = min(r.p_begin + per_tiles * BK, stop);
    if (r.p_begin >= r.p_end) {
        mla_store_empty<NTH>(
            c.out_buf, c.sinks, r.has_sinks, r.sinks_fmt, r.out_fmt, r.row, c.heads, r.h0, r.nh,
            OUT_W, split, c.splits, tid);
        return;
    }
    constexpr auto qk_desc = matmul2d_descriptor(
        GH, BK, int(QK_K), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        GH, 128, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;
    auto o0 = pv_op.template get_destination_cooperative_tensor<MlaTgB, MlaTgB, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<MlaTgB, MlaTgB, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<MlaTgB, MlaTgB, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<MlaTgB, MlaTgB, float>();
    #define MLA_TX_ZERO(O) for (uint16_t i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) O[i] = 0.0f
    MLA_TX_ZERO(o0); MLA_TX_ZERO(o1); MLA_TX_ZERO(o2); MLA_TX_ZERO(o3);
    #undef MLA_TX_ZERO

    ulong q_off = (ulong(r.row) * c.heads + r.h0) * D;
    MlaDevF tqf((device float *)(c.q_buf + q_off * 4ull), dextents<int32_t, 2>(int(QK_K), int(r.nh)), array<int32_t, 2>({1, int(D)}));
    MlaDevB tqb((device bfloat *)(c.q_buf + q_off * 2ull), dextents<int32_t, 2>(int(QK_K), int(r.nh)), array<int32_t, 2>({1, int(D)}));
    MlaTgB tk(sm.kv_s, dextents<int32_t, 2>(int(QK_K), int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
    MlaTgF ts(sm.s_s, dextents<int32_t, 2>(int(BK), int(r.nh)), array<int32_t, 2>({1, int(BK)}));
    MlaTgB tp(sm.p_s, dextents<int32_t, 2>(int(BK), int(GH)), array<int32_t, 2>({1, int(BK)}));
    constexpr uint LPR = NTH / BK;
    uint kr = tid / LPR, kt = tid - kr * LPR;
    float qscale = c.scale * MLA_LOG2E;
    for (uint p0 = r.p_begin; p0 < r.p_end; p0 += BK) {
        if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
        if constexpr (BK == 32u) {
            constexpr auto qk_acc_desc = matmul2d_descriptor(
                GH, 32, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<qk_acc_desc, execution_simdgroups<SGS>> qk_acc_op;
            MlaDevF tqf1((device float *)(c.q_buf + (q_off + 256ull) * 4ull), dextents<int32_t, 2>(256, int(r.nh)), array<int32_t, 2>({1, int(D)}));
            MlaDevB tqb1((device bfloat *)(c.q_buf + (q_off + 256ull) * 2ull), dextents<int32_t, 2>(256, int(r.nh)), array<int32_t, 2>({1, int(D)}));
            mla_stage_kv<KV_FMT, bfloat, bfloat4, D, STRIDE, LPR, 0u, 0u>(c, r, p0, kr, kt, sm.kv_s, sm.valid_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r.q_fmt == KV_BF16) { qk_op.run(tqb, tk, ts); } else { qk_op.run(tqf, tk, ts); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mla_stage_kv<KV_FMT, bfloat, bfloat4, D, STRIDE, LPR, 1u, 0u>(c, r, p0, kr, kt, sm.kv_s, sm.valid_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r.q_fmt == KV_BF16) { qk_acc_op.run(tqb1, tk, ts); } else { qk_acc_op.run(tqf1, tk, ts); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            mla_stage_kv<KV_FMT, bfloat, bfloat4, D, STRIDE, LPR>(c, r, p0, kr, kt, sm.kv_s, sm.valid_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r.q_fmt == KV_BF16) { qk_op.run(tqb, tk, ts); } else { qk_op.run(tqf, tk, ts); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint idx = tid; idx < GH * BK; idx += NTH) {
            uint sh = (BK == 32u) ? (idx >> 5u) : (idx >> 4u);
            uint sk = idx & (BK - 1u);
            bool ok = (sh < r.nh) && (sm.valid_s[sk] != 0u);
            float score = ok ? (sm.s_s[idx] * qscale) : -INFINITY;
            float tmax = score;
            if constexpr (BK == 32u) {
                tmax = simd_max(score);
            } else {
                for (uint d = 1u; d <= 8u; d <<= 1u) tmax = max(tmax, simd_shuffle_xor(tmax, d));
            }
            float old_m = sm.m_s[sh], old_l = sm.l_s[sh], next_m = max(old_m, tmax);
            float safe = (next_m == -INFINITY) ? 0.0f : next_m;
            float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
            float pv = ok ? exp2(score - safe) : 0.0f, psum = pv;
            if constexpr (BK == 32u) {
                psum = simd_sum(pv);
            } else {
                for (uint d = 1u; d <= 8u; d <<= 1u) psum += simd_shuffle_xor(psum, d);
            }
            sm.p_s[idx] = bfloat(pv);
            if (sk == 0u) {
                sm.m_s[sh] = next_m; sm.l_s[sh] = old_l * corr + psum; sm.corr_s[sh] = corr;
                if (old_l > 0.0f && corr != 1.0f) atomic_store_explicit(&sm.any_corr, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p0 > r.p_begin && atomic_load_explicit(&sm.any_corr, memory_order_relaxed) != 0u) {
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    float rc = sm.corr_s[uint(o0.get_multidimensional_index(i)[1])];
                    if (rc != 1.0f) { o0[i] *= rc; o1[i] *= rc; o2[i] *= rc; o3[i] *= rc; }
                }
            }
        }
        #define MLA_TX_PV(O, VC) { MlaTgB tv(sm.kv_s + (VC) * 128u, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)})); pv_op.run(tp, tv, O); }
        if constexpr (BK == 32u) {
            MLA_TX_PV(o2, 0u); MLA_TX_PV(o3, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mla_stage_kv<KV_FMT, bfloat, bfloat4, D, STRIDE, LPR, 0u, 0u>(c, r, p0, kr, kt, sm.kv_s, sm.valid_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLA_TX_PV(o0, 0u); MLA_TX_PV(o1, 1u);
        } else {
            MLA_TX_PV(o0, 0u); MLA_TX_PV(o1, 1u); MLA_TX_PV(o2, 2u); MLA_TX_PV(o3, 3u);
        }
        #undef MLA_TX_PV
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #define MLA_TX_STORE(O, VC)                                                                      \
        for (uint16_t i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) {                 \
            auto at = O.get_multidimensional_index(i);                                               \
            uint col = (VC) * 128u + uint(at[0]), h = uint(at[1]);                                   \
            if (h < r.nh) {                                                                          \
                if (c.splits == 1u) {                                                                \
                    float inv = (sm.l_s[h] > 0.0f) ? (1.0f / sm.l_s[h]) : 0.0f;                      \
                    kv_store1(c.out_buf, (ulong(r.row) * c.heads + r.h0 + h) * OUT_W + col, O[i] * inv, r.out_fmt); \
                } else {                                                                             \
                    ((device float *)c.out_buf)[((ulong(r.row) * c.heads + r.h0 + h) * c.splits + split) * ulong(OUT_W + 2u) + 2ull + col] = O[i]; \
                }                                                                                    \
            }                                                                                        \
        }
    MLA_TX_STORE(o0, 0u); MLA_TX_STORE(o1, 1u); MLA_TX_STORE(o2, 2u); MLA_TX_STORE(o3, 3u);
    #undef MLA_TX_STORE
    if (c.splits > 1u && tid < r.nh) {
        ulong ob = ((ulong(r.row) * c.heads + r.h0 + tid) * c.splits + split) * ulong(OUT_W + 2u);
        ((device float *)c.out_buf)[ob] = sm.m_s[tid];
        ((device float *)c.out_buf)[ob + 1u] = sm.l_s[tid];
    }
}

#define MLA_TX_ENTRY(NAME, FMT, D, GH, SGS)                                                          \
    kernel void NAME(MLA_ARGS) {                                                                     \
        MLA_BUILD_CTX; threadgroup MlaTxSmem<GH, 16u, (D) + 8u> sm;                                  \
        mla_tx_body<FMT, D, GH, 16u, SGS>(c, tg, tid, sm);                                           \
    }
#define MLA_TX_BK32_ENTRY(NAME, FMT)                                                                 \
    kernel void NAME(MLA_ARGS) {                                                                     \
        MLA_BUILD_CTX; threadgroup MlaTxSmem<64u, 32u, 264u> sm;                                     \
        mla_tx_body<FMT, 512u, 64u, 32u, 16u>(c, tg, tid, sm);                                       \
    }

MLA_TX_ENTRY(mla_tx_512_bf16, KV_BF16, 576u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_512_f16, KV_F16, 576u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_512_fp8, KV_FP8, 576u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_512_int4, KV_INT4, 576u, 64u, 16u)
MLA_TX_ENTRY(mla_tx32_512_bf16, KV_BF16, 576u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_512_f16, KV_F16, 576u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_512_fp8, KV_FP8, 576u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_512_int4, KV_INT4, 576u, 32u, 8u)
MLA_TX_ENTRY(mla_tx_nope_512_bf16, KV_BF16, 512u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_nope_512_f16, KV_F16, 512u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_nope_512_fp8, KV_FP8, 512u, 64u, 16u)
MLA_TX_ENTRY(mla_tx_nope_512_int4, KV_INT4, 512u, 64u, 16u)
MLA_TX_BK32_ENTRY(mla_tx_nope_512_bk32_bf16, KV_BF16)
MLA_TX_BK32_ENTRY(mla_tx_nope_512_bk32_f16, KV_F16)
MLA_TX_BK32_ENTRY(mla_tx_nope_512_bk32_fp8, KV_FP8)
MLA_TX_BK32_ENTRY(mla_tx_nope_512_bk32_int4, KV_INT4)
MLA_TX_ENTRY(mla_tx32_nope_512_bf16, KV_BF16, 512u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_nope_512_f16, KV_F16, 512u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_nope_512_fp8, KV_FP8, 512u, 32u, 8u)
MLA_TX_ENTRY(mla_tx32_nope_512_int4, KV_INT4, 512u, 32u, 8u)
kernel void mla_cast_q_bf16(
    device const float4 *src [[buffer(0)]], device bfloat4 *dst [[buffer(1)]],
    constant uint &n4 [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = bfloat4(src[gid]);
}
#endif
