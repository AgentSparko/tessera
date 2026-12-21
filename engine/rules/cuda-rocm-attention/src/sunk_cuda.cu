// CUDA BF16 and FP8 MMA ragged prefill attention.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "sunk_cuda.cuh"

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

template <u32 D, bool USE_FP8>
struct CsSmem {
    static constexpr u32 BK = CS_BK_V<D, USE_FP8>;
    static constexpr bool FAST_STAGE = USE_FP8;
    static constexpr u32 Q_SK = USE_FP8 ? ((D >= 256u) ? 1u : (CS_HAVE_FP8_256 ? 0u : (D / 32u)))
                                        : ((D >= 256u) ? 12u : 0u);
    static constexpr u32 Q_RK = (USE_FP8 ? (D / 32u) : (D / 16u)) - Q_SK;
    alignas(16) typename CsKvElem<USE_FP8>::type s_k[BK][D], s_v[BK][D];
    alignas(16) u16 kr[CS_HAS_REL ? (CS_BQ + BK) : 1u][CS_HAS_REL ? CS_RD : 1u];
    u32 slot_s[CS_BQ], pos_s[CS_BQ], from_s[CS_BQ], to_s[CS_BQ]; u64 krow_s[BK]; float sb_s[BK]; u8 khost_s[BK];
    alignas(16) u32 q_s[Q_SK > 0u ? CS_WARPS : 1u][Q_SK > 0u ? Q_SK : 1u][Q_SK > 0u ? 32u : 1u][Q_SK > 0u ? 4u : 1u];
    alignas(16) u32 r_s[(USE_FP8 && CS_HAS_REL) ? CS_WARPS : 1u][(USE_FP8 && CS_HAS_REL) ? 32u : 1u][(USE_FP8 && CS_HAS_REL) ? 4u : 1u];
    float q_inv_s[USE_FP8 ? CS_BQ : 1u];
    u32 meta_s[16];
    u32 wspan_s[CS_WARPS][4];
};

struct CsSpan {
    u32 kv_start, kv_end;
    int block_p0;
    bool contig;
    u32 w_lo, w_hi, w_max_f, w_min_t;
};

template <u32 D, bool USE_FP8>
TESSERA_FN CsSpan cs_pass_span(
    CsSmem<D, USE_FP8>& sm, const u32* positions, u32 q0, u32 live_q, u32 slot, u32 keys,
    u32 before, u32 after, u32 rel_mode, u32 rel_win, u32 warp, u32 tid) {
    if (tid < CS_BQ) {
        bool mine = (tid < live_q) && (sm.slot_s[tid] == slot);
        u32 p = mine ? positions[q0 + tid] : 0u;
        u32 rf = (p > before) ? (p - before) : 0u;
        u32 rt = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
        sm.pos_s[tid] = p; sm.from_s[tid] = mine ? rf : 0u; sm.to_s[tid] = mine ? rt : 0u;
    }
    __syncthreads();
    CsSpan sp = {keys, 0u, 0, (rel_mode > 0u) && (rel_win > 0u), keys, 0u, 0u, 0xffffffffu};
    bool have_p = false;
    for (u32 r = 0u; r < CS_BQ; r++) {
        u32 rf = sm.from_s[r], rt = sm.to_s[r];
        if (rt > rf) {
            sp.kv_start = min(sp.kv_start, rf); sp.kv_end = max(sp.kv_end, rt);
            int p0 = int(sm.pos_s[r]) - int(r);
            if (!have_p) { sp.block_p0 = p0; have_p = true; }
            else if (p0 != sp.block_p0) sp.contig = false;
        }
    }
    for (u32 r = 0u; r < 16u; r++) {
        u32 idx = warp * 16u + r, rf = sm.from_s[idx], rt = sm.to_s[idx];
        if (rt > rf) { sp.w_lo = min(sp.w_lo, rf); sp.w_hi = max(sp.w_hi, rt); }
        if (idx < live_q) { sp.w_max_f = max(sp.w_max_f, rf); sp.w_min_t = min(sp.w_min_t, rt); }
    }
    return sp;
}

template <u32 D, u32 KV_FMT, bool USE_FP8, bool RESOLVE>
TESSERA_FN void cs_stage_kv(typename CsKvElem<USE_FP8>::type (&dst)[CS_BK_V<D, USE_FP8>][D], u64 (&krow_s)[CS_BK_V<D, USE_FP8>], u8 (&khost_s)[CS_BK_V<D, USE_FP8>], const u8* buf, const u8* host_buf, u32 slot, u32 hkv, u32 kv_heads, u32 k0, u32 kv_end, u32 ring_k0, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, const u32* page_table, u32 tid, u64 fast_row0, bool use_fast_row0) {
    constexpr u32 BK = CS_BK_V<D, USE_FP8>, ELEMS = USE_FP8 ? 16u : 8u, VECS = D / ELEMS;
    constexpr u32 ROWS_STEP = CS_THREADS / VECS, STEPS = BK / ROWS_STEP;
    u32 kt = (k0 < kv_end) ? min(kv_end - k0, BK) : 0u;
    u32 vec_id = tid & (VECS - 1u), kc = vec_id * ELEMS, base_kr = tid / VECS, leader = (tid & 31u) & ~(VECS - 1u);
    if constexpr (USE_FP8 || KV_FMT == 1u) {
        if (use_fast_row0) {
            constexpr u64 EB = USE_FP8 ? 1ull : 2ull;
            u64 stride = u64(ROWS_STEP) * kv_heads * u64(D) * EB;
            const u8* ptr = buf + (((fast_row0 + base_kr) * kv_heads + hkv) * u64(D) + kc) * EB;
            if (kt == BK) {
#pragma unroll
                for (u32 st = 0u; st < STEPS; st++) {
                    u32 kr = base_kr + st * ROWS_STEP;
                    u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
                    cs_cp_async16(&dst[kr][sc], ptr);
                    ptr += stride;
                }
                return;
            }
#pragma unroll 1
            for (u32 st = 0u; st < STEPS; st++) {
                u32 kr = base_kr + st * ROWS_STEP;
                u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
                cs_cp_async(&dst[kr][sc], (kr < kt) ? ptr : buf, (kr < kt) ? 16u : 0u);
                ptr += stride;
            }
            return;
        }
    }
    auto stage_one = [&](u32 st) {
        u32 kr = base_kr + st * ROWS_STEP; u64 row = 0ull; bool is_host = false;
        if (kept_mode == 0u) { row = (kr < kt) ? (u64(slot) * kept_param + k0 + kr) : 0ull; }
        else if constexpr (RESOLVE) {
            if (vec_id == 0u) {
                if (kr < kt) {
                    if (kept_mode == 1u && kept_param >= BK) { u32 rp = ring_k0 + kr; row = u64(slot) * kept_param + ((rp >= kept_param) ? (rp - kept_param) : rp); }
                    else { row = cs_kept_row(slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table, is_host); }
                }
                krow_s[kr] = row; khost_s[kr] = u8(is_host);
            }
            row = __shfl_sync(0xffffffffu, row, leader); is_host = __shfl_sync(0xffffffffu, u32(is_host), leader) != 0u;
        } else { row = krow_s[kr]; is_host = khost_s[kr] != 0u; }
        u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
        u64 off = (row * kv_heads + hkv) * u64(D) + kc; const u8* src = is_host ? host_buf : buf;
        if constexpr (USE_FP8) {
            if (kr < kt && is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = *reinterpret_cast<const uint4*>(src + off);
            else cs_cp_async(&dst[kr][sc], (kr < kt) ? (buf + off) : buf, (kr < kt) ? 16u : 0u);
        } else if constexpr (KV_FMT == 1u) {
            if (kr < kt && is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = cs_load8_bf16<1u>(src, off);
            else cs_cp_async(&dst[kr][sc], (kr < kt) ? (buf + (off << 1u)) : buf, (kr < kt) ? 16u : 0u);
        } else { *reinterpret_cast<uint4*>(&dst[kr][sc]) = (kr < kt) ? cs_load8_bf16<KV_FMT>(src, off) : make_uint4(0u, 0u, 0u, 0u); }
    };
#pragma unroll 1
    for (u32 st = 0u; st < STEPS; st++) stage_one(st);
}
template <u32 BK>
TESSERA_FN void cs_stage_sb(float (&sb_s)[BK], const float* sb, u32 stride, u32 slot, u32 hkv, u32 kvh, u32 k0, u32 end, u32 tid) {
    if (tid < BK) sb_s[tid] = (k0 + tid < end) ? cs_slot_bias(sb, stride, slot, k0 + tid, kvh, hkv) : 0.0f;
}
template <u32 BK, typename Kr>
TESSERA_FN void cs_stage_kr(Kr& kr, const u8* rel_b, int d_base, u32 rel_win, u32 rel_mode, u32 tid) {
    for (u32 idx = tid; idx < (CS_BQ + BK); idx += CS_THREADS) {
        int dist = d_base + int(idx); bool ok = (dist >= 0 && dist < int(rel_win));
        u64 base = ok ? (u64(dist) * CS_RD) : 0ull;
        if (rel_mode == 1u) { u32 bytes = ok ? 16u : 0u; cs_cp_async(&kr[idx][0u], rel_b + (base << 1u), bytes); cs_cp_async(&kr[idx][8u], rel_b + ((base + 8u) << 1u), bytes); }
        else { *reinterpret_cast<uint4*>(&kr[idx][0u]) = ok ? cs_load8_bf16<0u>(rel_b, base) : make_uint4(0u, 0u, 0u, 0u); *reinterpret_cast<uint4*>(&kr[idx][8u]) = ok ? cs_load8_bf16<0u>(rel_b, base + 8u) : make_uint4(0u, 0u, 0u, 0u); }
    }
}
template <u32 NT_K>
TESSERA_FN void cs_apply_rb(float sc[NT_K][4], const float rb[4], u32 rt, bool odd0, bool hi0, bool hi1, u32 src0, u32 src1) {
    float v0 = __shfl_sync(0xffffffffu, odd0 ? rb[1] : rb[0], src0), v1 = __shfl_sync(0xffffffffu, odd0 ? rb[0] : rb[1], src1);
    float v2 = __shfl_sync(0xffffffffu, odd0 ? rb[3] : rb[2], src0), v3 = __shfl_sync(0xffffffffu, odd0 ? rb[2] : rb[3], src1);
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        u32 s = nt + rt;
        if (s == (hi0 ? NT_K : (NT_K - 1u))) sc[nt][0] += v0;
        if (s == (hi1 ? NT_K : (NT_K - 1u))) sc[nt][1] += v1;
        if (s == (hi0 ? (NT_K + 1u) : NT_K)) sc[nt][2] += v2;
        if (s == (hi1 ? (NT_K + 1u) : NT_K)) sc[nt][3] += v3;
    }
}
// Add Toeplitz relative bias directly via quad shuffles.
template <u32 BK, bool UNROLL_TOEP = true, typename Kr>
TESSERA_FN void cs_add_toep(float sc[BK / 8u][4], const Kr& kr, const u32 (&r_a)[4], u32 warp, u32 lane) {
    constexpr u32 NT_K = BK / 8u;
    u32 g = lane >> 2u, l = lane & 3u, d0 = 7u + g - (l << 1u), d1 = d0 - 1u;
    bool odd0 = (d0 & 1u) != 0u, hi0 = d0 >= 8u, hi1 = d1 >= 8u;
    u32 src0 = (g << 2u) | ((d0 & 7u) >> 1u), src1 = (g << 2u) | ((d1 & 7u) >> 1u);
    auto step = [&](u32 bt) {
        u32 kr_row = warp * 16u + (bt + (lane >> 4u)) * 8u + (lane & 7u), kb[4];
        cs_ldm_x4(kb, &kr[kr_row][lane & 8u]);
        float rb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        cs_mma_bf16(rb, r_a, kb); cs_apply_rb<NT_K>(sc, rb, bt, odd0, hi0, hi1, src0, src1);
        rb[0] = rb[1] = rb[2] = rb[3] = 0.0f;
        cs_mma_bf16(rb, r_a, kb + 2u); cs_apply_rb<NT_K>(sc, rb, bt + 1u, odd0, hi0, hi1, src0, src1);
    };
    if constexpr (UNROLL_TOEP) {
#pragma unroll
        for (u32 bt = 0u; bt < (NT_K + 2u); bt += 2u) step(bt);
    } else {
#pragma unroll 1
        for (u32 bt = 0u; bt < (NT_K + 2u); bt += 2u) step(bt);
    }
}
template <u32 D, bool USE_FP8, typename OutElem>
TESSERA_FN void cs_store_row(OutElem* out, const float (&o_acc)[D / 8u][4], u32 idx0, u32 row, u32 hq, u32 heads, float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 l) {
    constexpr u32 DT = D / 8u; u64 list = u64(row) * heads + hq;
    float inv = cs_sink_inv(m_max, l_sum, sinks, sink_mode, hq, list); OutElem* op = out + list * u64(D);
    if constexpr (USE_FP8) {
        float s = inv * (1.0f / 256.0f);
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt += 2u) cs_store_out4(op + dt * 8u + (l << 2u), o_acc[dt][idx0] * s, o_acc[dt + 1u][idx0] * s, o_acc[dt][idx0 + 1u] * s, o_acc[dt + 1u][idx0 + 1u] * s);
    } else {
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) cs_store_out2(op + dt * 8u + (l << 1u), o_acc[dt][idx0] * inv, o_acc[dt][idx0 + 1u] * inv);
    }
}
template <u32 D, typename QElem>
TESSERA_FN float cs_load_q_fp8(const QElem* qp, u32 (&q_a)[D / 32u][4], u32 dst, float sc_l2, u32 l) {
    constexpr u32 KS = D / 32u; float qm = 1e-6f;
    if (qp != nullptr) {
#pragma unroll
        for (u32 ks = 0u; ks < KS; ks++) {
            float4 a0 = cs_load_q4(qp + ks * 32u + (l << 2u)), a2 = cs_load_q4(qp + ks * 32u + (l << 2u) + 16u);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
        }
    }
    float qs = 128.0f / cs_row_max4(qm);
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        q_a[ks][dst] = q_a[ks][dst + 2u] = 0u;
        if (qp != nullptr) {
            float4 a0 = cs_load_q4(qp + ks * 32u + (l << 2u)), a2 = cs_load_q4(qp + ks * 32u + (l << 2u) + 16u);
            q_a[ks][dst] = cs_pack_e4m3x4(a0.x * qs, a0.y * qs, a0.z * qs, a0.w * qs);
            q_a[ks][dst + 2u] = cs_pack_e4m3x4(a2.x * qs, a2.y * qs, a2.z * qs, a2.w * qs);
        }
    }
    return sc_l2 / qs;
}

template <u32 D, u32 KV_FMT, bool USE_FP8, typename OutElem>
TESSERA_FN void cs_attend_slot(
    CsSmem<D, USE_FP8>& sm,
    const u32 (&q_a)[CsSmem<D, USE_FP8>::Q_RK > 0u ? CsSmem<D, USE_FP8>::Q_RK : 1u][4],
    const u32 (&r_a)[4],
    const u8* k_buf, const u8* v_buf, const u8* k_host, const u8* v_host, const u32* positions, const float* sinks,
    const float* rel_a, const u8* rel_b, const u32* page_table, OutElem* out,
    u32 slot, u32 rows, u32 keys, u32 heads, u32 kv_heads,
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,
    const float* slot_bias, u32 bias_stride, u32 tid) {
    constexpr u32 BK = CS_BK_V<D, USE_FP8>, KS = USE_FP8 ? (D / 32u) : (D / 16u), DT = D / 8u, NT_K = BK / 8u;
    constexpr u32 P_KS = USE_FP8 ? (BK / 32u) : (BK / 16u);
    constexpr bool ASYNC_KV = (KV_FMT == 1u) || USE_FP8;
    constexpr bool FAST_STAGE = CsSmem<D, USE_FP8>::FAST_STAGE;
    constexpr bool FAST_KV = USE_FP8 || (KV_FMT == 1u);
    u32 warp = tid >> 5u, lane = tid & 31u, l = lane & 3u;
    CsSpan sp = cs_pass_span<D, USE_FP8>(
        sm, positions, sm.meta_s[1], sm.meta_s[2], slot, keys, before, after, rel_mode, rel_win, warp, tid);
    if (lane == 0u) {
        sm.wspan_s[warp][0] = sp.w_lo; sm.wspan_s[warp][1] = sp.w_hi;
        sm.wspan_s[warp][2] = sp.w_max_f; sm.wspan_s[warp][3] = sp.w_min_t;
    }
    if (tid == 0u) { sm.meta_s[5] = u32(sp.contig); sm.meta_s[6] = sp.kv_end; sm.meta_s[7] = u32(sp.block_p0); sm.meta_s[8] = slot; }
    __syncthreads();
    __syncwarp();
    float o_acc[DT][4];
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m_max0 = CS_FLOOR, m_max1 = CS_FLOOR, l_sum0 = 0.0f, l_sum1 = 0.0f;
    if (sp.kv_start < sp.kv_end) {
        {
            u32 ring_k0 = (kept_mode == 1u && kept_param >= BK) ? (sp.kv_start % kept_param) : 0u;
            int d_base = sp.block_p0 - int(sp.kv_start + BK - 1u);
            bool use_toep = CS_HAS_REL && sp.contig && (d_base + int(CS_BQ + BK) > 0) && (d_base < int(rel_win));
            u64 frow_cur = 0ull;
            bool use_fcur = FAST_KV && cs_fast_row0(
                sm.meta_s[8], sp.kv_start, BK, ring_k0, kept_mode, kept_param,
                page_shift, page_mask, page_table, frow_cur);
            cs_stage_kv<D, KV_FMT, USE_FP8, true>(
                sm.s_k, sm.krow_s, sm.khost_s, k_buf, k_host, sm.meta_s[8], sm.meta_s[4], kv_heads, sp.kv_start, sp.kv_end, ring_k0,
                kept_mode, kept_param, page_shift, page_mask, page_table, tid, frow_cur, use_fcur);
            if constexpr (CS_HAS_REL) { if (use_toep) cs_stage_kr<BK>(sm.kr, rel_b, d_base, rel_win, rel_mode, tid); }
            if (bias_stride > 0u) cs_stage_sb<BK>(sm.sb_s, slot_bias, bias_stride, sm.meta_s[8], sm.meta_s[4], kv_heads, sp.kv_start, sp.kv_end, tid);
            if (tid == 0u) {
                sm.meta_s[11] = u32(frow_cur);
                sm.meta_s[12] = u32(frow_cur >> 32u);
                sm.meta_s[13] = u32(use_fcur) | (u32(use_toep) << 1u);
                sm.meta_s[15] = ring_k0;
            }
            if (ASYNC_KV || (use_toep && rel_mode == 1u)) { cs_cp_commit(); cs_cp_wait(); }
        }
        __syncthreads();
        for (u32 k0 = sp.kv_start; k0 < sm.meta_s[6]; k0 += BK) {
            // Overlap V tile staging with QK and softmax.
            if (tid == 0u) sm.meta_s[14] = sm.meta_s[15];
            u64 frow_cur = u64(sm.meta_s[11]) | (u64(sm.meta_s[12]) << 32u);
            bool use_fcur = (sm.meta_s[13] & 1u) != 0u;
            cs_stage_kv<D, KV_FMT, USE_FP8, false>(
                sm.s_v, sm.krow_s, sm.khost_s, v_buf, v_host, sm.meta_s[8], sm.meta_s[4], kv_heads, k0, sm.meta_s[6], 0u,
                kept_mode, kept_param, 0u, 0u, nullptr, tid, frow_cur, use_fcur);
            if constexpr (ASYNC_KV) cs_cp_commit();
            u32 w_lo = sm.wspan_s[warp][0], w_hi = sm.wspan_s[warp][1];
            bool warp_on = (w_lo < w_hi) && (k0 + BK > w_lo) && (k0 < w_hi);
            u32 p_a[P_KS][4];
            if (warp_on) {
                u32 ql0 = warp * 16u + (lane >> 2u), ql1 = ql0 + 8u;
                bool use_toep = (sm.meta_s[13] & 2u) != 0u;
                bool all_in = (k0 >= sm.wspan_s[warp][2]) && (k0 + BK <= sm.wspan_s[warp][3]);
                float sc[NT_K][4];
                constexpr u32 Q_RK = CsSmem<D, USE_FP8>::Q_RK;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
                if constexpr (!USE_FP8) {
                    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        u32 kr = nt * 8u + r;
                        mma::Sm70Acc t; t.zero();
#pragma unroll
                        for (u32 ks = 0u; ks < KS; ks++) {
                            u32 qa_cur[4];
                            if constexpr (Q_RK < KS) {
                                if (ks >= Q_RK) {
                                    uint4 qv = *reinterpret_cast<const uint4*>(sm.q_s[warp][ks - Q_RK][lane]);
                                    qa_cur[0] = qv.x; qa_cur[1] = qv.y; qa_cur[2] = qv.z; qa_cur[3] = qv.w;
                                }
                            }
                            const u32* qa = (Q_RK == KS || ks < Q_RK) ? q_a[ks] : qa_cur;
                            uint2 bv = *reinterpret_cast<const uint2*>(&sm.s_k[kr][cs_swiz(kr, ks * 16u + (qp << 2u))]);
                            u32 qb[2] = {bv.x, bv.y};
                            t.mma_qp(qa, qb);
                        }
                        t.flush_store(sc[nt], lane);
                    }
                }
#else
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
                for (u32 ks = 0u; ks < KS; ks++) {
                    u32 qa_cur[4];
                    if constexpr (Q_RK < KS) {
                        if (ks >= Q_RK) {
                            uint4 qv = *reinterpret_cast<const uint4*>(sm.q_s[warp][ks - Q_RK][lane]);
                            qa_cur[0] = qv.x; qa_cur[1] = qv.y; qa_cur[2] = qv.z; qa_cur[3] = qv.w;
                        }
                    }
                    const u32* qp_cur = (Q_RK == KS || ks < Q_RK) ? q_a[ks] : qa_cur;
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt += 2u) {
                        u32 kr = (nt + (lane >> 4u)) * 8u + (lane & 7u), kb[4];
                        if constexpr (USE_FP8) {
                            cs_ldm_x4(kb, &sm.s_k[kr][cs_swiz8<D>(kr, ks * 32u + ((lane & 8u) << 1u))]);
                            cs_mma_fp8(sc[nt], qp_cur, kb); cs_mma_fp8(sc[nt + 1u], qp_cur, kb + 2u);
                        } else {
                            cs_ldm_x4(kb, &sm.s_k[kr][cs_swiz(kr, ks * 16u + (lane & 8u))]);
                            cs_mma_bf16(sc[nt], qp_cur, kb); cs_mma_bf16(sc[nt + 1u], qp_cur, kb + 2u);
                        }
                    }
                }
#endif
                bool warp_full = (sm.meta_s[1] + warp * 16u + 16u) <= rows;
                bool fast_tile = all_in && warp_full && (!CS_HAS_REL || rel_win == 0u || (sm.meta_s[5] != 0u));
                float qi0 = 1.0f, qi1 = 1.0f;
                if constexpr (USE_FP8 && !FAST_STAGE) { qi0 = sm.q_inv_s[ql0]; qi1 = sm.q_inv_s[ql1]; }
                bool defer_qinv = USE_FP8 && !FAST_STAGE && fast_tile && !use_toep && (bias_stride == 0u);
                if constexpr (FAST_STAGE) {
                    float fqi0 = sm.q_inv_s[ql0], fqi1 = sm.q_inv_s[ql1];
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        sc[nt][0] *= fqi0; sc[nt][1] *= fqi0; sc[nt][2] *= fqi1; sc[nt][3] *= fqi1;
                    }
                } else if constexpr (USE_FP8) {
                    if (!defer_qinv) {
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            sc[nt][0] *= qi0; sc[nt][1] *= qi0; sc[nt][2] *= qi1; sc[nt][3] *= qi1;
                        }
                    }
                }
                if constexpr (CS_HAS_REL) {
                    if (use_toep) {
                        if constexpr (USE_FP8) {
                            uint4 rv = *reinterpret_cast<const uint4*>(sm.r_s[warp][lane]);
                            u32 ra_cur[4] = {rv.x, rv.y, rv.z, rv.w};
                            cs_add_toep<BK, !FAST_STAGE>(sc, sm.kr, ra_cur, warp, lane);
                        } else {
                            cs_add_toep<BK, true>(sc, sm.kr, r_a, warp, lane);
                        }
                    }
                }
                if (bias_stride > 0u) {
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        u32 col = nt * 8u + (l << 1u);
                        float sb0 = sm.sb_s[col], sb1 = sm.sb_s[col + 1u];
                        sc[nt][0] += sb0; sc[nt][1] += sb1; sc[nt][2] += sb0; sc[nt][3] += sb1;
                    }
                }
                if (!fast_tile) {
                    u32 s_hq = sm.meta_s[0], s_q0 = sm.meta_s[1];
                    u32 s_r0 = s_q0 + ql0, s_r1 = s_q0 + ql1;
                    bool act0 = (s_r0 < rows) && (sm.slot_s[ql0] == sm.meta_s[8]);
                    bool act1 = (s_r1 < rows) && (sm.slot_s[ql1] == sm.meta_s[8]);
                    u32 from0 = sm.from_s[ql0], to0 = sm.to_s[ql0];
                    u32 from1 = sm.from_s[ql1], to1 = sm.to_s[ql1];
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                        for (u32 e = 0u; e < 2u; e++) {
                            u32 kp = k0 + nt * 8u + (l << 1u) + e;
                            if (!(act0 && (all_in || (kp >= from0 && kp < to0)))) sc[nt][e] = CS_FLOOR;
                            if (!(act1 && (all_in || (kp >= from1 && kp < to1)))) sc[nt][2u + e] = CS_FLOOR;
                        }
                    }
                    if constexpr (CS_HAS_REL) if ((sm.meta_s[5] == 0u) && rel_win > 0u) {
                        u32 pos0 = sm.pos_s[ql0], pos1 = sm.pos_s[ql1];
                        u64 list0 = u64(s_r0) * heads + s_hq, list1 = u64(s_r1) * heads + s_hq;
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                            for (u32 e = 0u; e < 2u; e++) {
                                u32 kp = k0 + nt * 8u + (l << 1u) + e;
                                if (sc[nt][e] > CS_CUT && kp <= pos0 && (pos0 - kp) < rel_win)
                                    sc[nt][e] += (rel_mode == 0u) ? (rel_a[list0 * rel_win + (pos0 - kp)] * CS_LOG2E)
                                                                  : cs_rel_dot(rel_a, rel_b, list0 * CS_RD, pos0 - kp, rel_mode);
                                if (sc[nt][2u + e] > CS_CUT && kp <= pos1 && (pos1 - kp) < rel_win)
                                    sc[nt][2u + e] += (rel_mode == 0u) ? (rel_a[list1 * rel_win + (pos1 - kp)] * CS_LOG2E)
                                                                       : cs_rel_dot(rel_a, rel_b, list1 * CS_RD, pos1 - kp, rel_mode);
                            }
                        }
                    }
                }
                float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
                }
                float rtm0 = cs_row_max4(tm0), rtm1 = cs_row_max4(tm1);
                if (defer_qinv) { rtm0 *= qi0; rtm1 *= qi1; }
                float nm0 = fmaxf(m_max0, rtm0), nm1 = fmaxf(m_max1, rtm1);
                float ms0 = fast_tile ? nm0 : ((nm0 > CS_CUT) ? nm0 : 0.0f);
                float ms1 = fast_tile ? nm1 : ((nm1 > CS_CUT) ? nm1 : 0.0f);
                float a0 = (m_max0 > CS_CUT) ? cs_exp2(m_max0 - ms0) : 0.0f;
                float a1 = (m_max1 > CS_CUT) ? cs_exp2(m_max1 - ms1) : 0.0f;
                if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) { o_acc[dt][0] *= a0; o_acc[dt][1] *= a0; }
                }
                if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) { o_acc[dt][2] *= a1; o_acc[dt][3] *= a1; }
                }
                float rs0 = 0.0f, rs1 = 0.0f;
                float ms0_e = USE_FP8 ? (ms0 - 8.0f) : ms0, ms1_e = USE_FP8 ? (ms1 - 8.0f) : ms1;
                if constexpr (USE_FP8) {
                    if (defer_qinv) {
                        float nms0 = -ms0_e, nms1 = -ms1_e;
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            float p0 = cs_exp2(fmaf(sc[nt][0], qi0, nms0)), p1 = cs_exp2(fmaf(sc[nt][1], qi0, nms0));
                            float p2 = cs_exp2(fmaf(sc[nt][2], qi1, nms1)), p3 = cs_exp2(fmaf(sc[nt][3], qi1, nms1));
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            u32 ks = nt >> 2u, hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
                            if ((nt & 1u) == 0u) { p_a[ks][hi] = e0; p_a[ks][hi + 1u] = e1; }
                            else { p_a[ks][hi] |= e0 << 16u; p_a[ks][hi + 1u] |= e1 << 16u; }
                        }
                    } else {
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            float p0 = (fast_tile || sc[nt][0] > CS_CUT) ? cs_exp2(sc[nt][0] - ms0_e) : 0.0f;
                            float p1 = (fast_tile || sc[nt][1] > CS_CUT) ? cs_exp2(sc[nt][1] - ms0_e) : 0.0f;
                            float p2 = (fast_tile || sc[nt][2] > CS_CUT) ? cs_exp2(sc[nt][2] - ms1_e) : 0.0f;
                            float p3 = (fast_tile || sc[nt][3] > CS_CUT) ? cs_exp2(sc[nt][3] - ms1_e) : 0.0f;
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            u32 ks = nt >> 2u, hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
                            if ((nt & 1u) == 0u) { p_a[ks][hi] = e0; p_a[ks][hi + 1u] = e1; }
                            else { p_a[ks][hi] |= e0 << 16u; p_a[ks][hi + 1u] |= e1 << 16u; }
                        }
                    }
                } else {
                    if (fast_tile) {
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            float p0 = cs_exp2(sc[nt][0] - ms0_e), p1 = cs_exp2(sc[nt][1] - ms0_e);
                            float p2 = cs_exp2(sc[nt][2] - ms1_e), p3 = cs_exp2(sc[nt][3] - ms1_e);
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            u32 ks = nt >> 1u, hi = (nt & 1u) << 1u;
                            p_a[ks][hi] = cs_pack_mma(p0, p1); p_a[ks][hi + 1u] = cs_pack_mma(p2, p3);
                        }
                    } else {
#pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            float p0 = (sc[nt][0] > CS_CUT) ? cs_exp2(sc[nt][0] - ms0_e) : 0.0f;
                            float p1 = (sc[nt][1] > CS_CUT) ? cs_exp2(sc[nt][1] - ms0_e) : 0.0f;
                            float p2 = (sc[nt][2] > CS_CUT) ? cs_exp2(sc[nt][2] - ms1_e) : 0.0f;
                            float p3 = (sc[nt][3] > CS_CUT) ? cs_exp2(sc[nt][3] - ms1_e) : 0.0f;
                            rs0 += p0 + p1; rs1 += p2 + p3;
                            u32 ks = nt >> 1u, hi = (nt & 1u) << 1u;
                            p_a[ks][hi] = cs_pack_mma(p0, p1); p_a[ks][hi + 1u] = cs_pack_mma(p2, p3);
                        }
                    }
                }
                if constexpr (USE_FP8) { rs0 *= (1.0f / 256.0f); rs1 *= (1.0f / 256.0f); }
                l_sum0 = fmaf(l_sum0, a0, cs_row_sum4(rs0)); l_sum1 = fmaf(l_sum1, a1, cs_row_sum4(rs1));
                m_max0 = nm0; m_max1 = nm1;
            }
            if constexpr (ASYNC_KV) cs_cp_wait();
            __syncthreads();
            // Overlap next K and rel tile staging with PV.
            u32 kn = k0 + BK; bool has_next = (kn < sm.meta_s[6]);
            if (has_next) {
                u32 ring_n = sm.meta_s[14];
                if (kept_mode == 1u && kept_param >= BK) { ring_n += BK; if (ring_n >= kept_param) ring_n -= kept_param; }
                int next_d = int(sm.meta_s[7]) - int(kn + BK - 1u);
                bool next_toep = CS_HAS_REL && (sm.meta_s[5] != 0u) && (next_d + int(CS_BQ + BK) > 0) && (next_d < int(rel_win));
                u64 frow_nxt = 0ull;
                bool use_fnxt = FAST_KV && cs_fast_row0(sm.meta_s[8], kn, BK, ring_n, kept_mode, kept_param, page_shift, page_mask, page_table, frow_nxt);
                cs_stage_kv<D, KV_FMT, USE_FP8, true>(sm.s_k, sm.krow_s, sm.khost_s, k_buf, k_host, sm.meta_s[8], sm.meta_s[4], kv_heads, kn, sm.meta_s[6], ring_n, kept_mode, kept_param, page_shift, page_mask, page_table, tid, frow_nxt, use_fnxt);
                if constexpr (CS_HAS_REL) { if (next_toep) cs_stage_kr<BK>(sm.kr, rel_b, next_d, rel_win, rel_mode, tid); }
                if (bias_stride > 0u) cs_stage_sb<BK>(sm.sb_s, slot_bias, bias_stride, sm.meta_s[8], sm.meta_s[4], kv_heads, kn, sm.meta_s[6], tid);
                if (tid == 0u) {
                    sm.meta_s[11] = u32(frow_nxt);
                    sm.meta_s[12] = u32(frow_nxt >> 32u);
                    sm.meta_s[13] = u32(use_fnxt) | (u32(next_toep) << 1u);
                    sm.meta_s[15] = ring_n;
                }
                if (ASYNC_KV || (next_toep && rel_mode == 1u)) cs_cp_commit();
            }
            if (warp_on) {
                if constexpr (USE_FP8) {
#pragma unroll
                    for (u32 ks = 0u; ks < P_KS; ks++) {
                        u32 vr = ks * 32u + lane;
#pragma unroll
                        for (u32 dt = 0u; dt < DT; dt += 2u) {
                            u32 raw[4];
                            cs_ldm_x4_t(raw, &sm.s_v[vr][cs_swiz8<D>(vr, dt * 8u)]);
                            u32 vb[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
                            cs_mma_fp8(o_acc[dt], p_a[ks], vb);
                            vb[0] = __byte_perm(raw[0], raw[1], 0x7531u);
                            vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
                            cs_mma_fp8(o_acc[dt + 1u], p_a[ks], vb);
                        }
                    }
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
                    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
#pragma unroll
                    for (u32 ks = 0u; ks < P_KS; ks++) mma::sm70_prep_a(p_a[ks], p_a[ks], lane);
#pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) {
                        u32 dc = dt * 8u + r;
                        mma::Sm70Acc t; t.zero();
#pragma unroll
                        for (u32 ks = 0u; ks < P_KS; ks++) {
                            u32 vr = ks * 16u + (qp << 2u);
                            u32 v0 = sm.s_v[vr][cs_swiz(vr, dc)];
                            u32 v1 = sm.s_v[vr + 1u][cs_swiz(vr + 1u, dc)];
                            u32 v2 = sm.s_v[vr + 2u][cs_swiz(vr + 2u, dc)];
                            u32 v3 = sm.s_v[vr + 3u][cs_swiz(vr + 3u, dc)];
                            u32 qb[2] = {v0 | (v1 << 16u), v2 | (v3 << 16u)};
                            t.mma_qp(p_a[ks], qb);
                        }
                        t.flush_add(o_acc[dt], lane);
                    }
#else
#pragma unroll
                    for (u32 ks = 0u; ks < P_KS; ks++) {
                        u32 vr = ks * 16u + (lane & 15u);
#pragma unroll
                        for (u32 dt = 0u; dt < DT; dt += 2u) {
                            u32 vc = cs_swiz(vr, (dt + (lane >> 4u)) * 8u), vb[4];
                            cs_ldm_x4_t(vb, &sm.s_v[vr][vc]);
                            cs_mma_bf16(o_acc[dt], p_a[ks], vb); cs_mma_bf16(o_acc[dt + 1u], p_a[ks], vb + 2u);
                        }
                    }
#endif
                }
            }
            if (has_next) {
                if (ASYNC_KV || rel_mode == 1u) cs_cp_wait();
                __syncthreads();
            }
        }
    }
    asm volatile("" ::: "memory");
    u32 e_hq = sm.meta_s[0], e_q0 = sm.meta_s[1], e_slot = sm.meta_s[8];
    u32 e_ql0 = (tid >> 5u) * 16u + ((tid & 31u) >> 2u), e_ql1 = e_ql0 + 8u;
    u32 e_row0 = e_q0 + e_ql0, e_row1 = e_q0 + e_ql1;
    if ((e_row0 < rows) && (sm.slot_s[e_ql0] == e_slot))
        cs_store_row<D, USE_FP8>(out, o_acc, 0u, e_row0, e_hq, heads, m_max0, l_sum0, sinks, sink_mode, tid & 3u);
    if ((e_row1 < rows) && (sm.slot_s[e_ql1] == e_slot))
        cs_store_row<D, USE_FP8>(out, o_acc, 2u, e_row1, e_hq, heads, m_max1, l_sum1, sinks, sink_mode, tid & 3u);
}

// Whether row `r` starts a slot inside its query block.
TESSERA_FN bool cs_inner_start(const u32* slots, u32 rows, u32 r) {
    return (r < rows) && (r % CS_BQ != 0u) && (slots[r] != slots[r - 1u]);
}

// Inner starts below row `end`, counted by the whole block.
TESSERA_FN u32 cs_count_starts(const u32* slots, u32 rows, u32 end, u32 tid) {
    u32 n = 0u;
    for (u64 b = 0u; b < end; b += CS_THREADS) {
        u32 r = u32(b) + tid;
        n += u32(__syncthreads_count((r < end) && cs_inner_start(slots, rows, r)));
    }
    return n;
}

// Row of inner start `e`, or CS_NONE when absent.
TESSERA_FN u32 cs_nth_start(const u32* slots, u32 rows, u32 e, u32* scratch, u32 tid) {
    u32 seen = 0u;
    for (u64 b = 0u; b < rows; b += CS_THREADS) {
        u32 r = u32(b) + tid;
        bool hit = cs_inner_start(slots, rows, r);
        u32 n = u32(__syncthreads_count(hit));
        if (seen + n > e) {
            u32 warp = tid >> 5u, lane = tid & 31u, ball = __ballot_sync(0xffffffffu, hit);
            if (lane == 0u) scratch[warp] = __popc(ball);
            __syncthreads();
            u32 rank = seen + __popc(ball & ((1u << lane) - 1u));
            for (u32 w = 0u; w < warp; w++) rank += scratch[w];
            if (hit && rank == e) scratch[CS_WARPS] = r;
            __syncthreads();
            return scratch[CS_WARPS];
        }
        seen += n;
    }
    return CS_NONE;
}

template <u32 D, u32 KV_FMT, bool ALLOW_FP8 = true, typename QElem = float, typename OutElem = float>
TESSERA_FN void cs_sunk_body(
    const QElem* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions,
    const float* sinks, const float* rel_a, const u8* rel_b, const u32* page_table, OutElem* out,
    const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 before, u32 after,
    u32 sink_mode, u32 rel_win, u32 rel_mode, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,
    const float* slot_bias, u32 bias_stride, u32 extra) {
    constexpr bool USE_FP8 = ALLOW_FP8 && (KV_FMT == 2u) && ((D >= 256u) ? CS_HAVE_FP8_256 : CS_HAVE_FP8);
    constexpr u32 KS = USE_FP8 ? (D / 32u) : (D / 16u);
    constexpr u32 Q_RK = CsSmem<D, USE_FP8>::Q_RK;
    __shared__ __align__(16) CsSmem<D, USE_FP8> sm;
    if (rows == 0u) return;
    u32 n_qblk = (rows + CS_BQ - 1u) / CS_BQ, tid = threadIdx.x;
    // Blocks past the query blocks take inner slot passes.
    u32 tiles = gridDim.x / heads - extra, at = blockIdx.x / heads, own = 0u;
    u32 q_rev, hq, hkv;
    if (at >= tiles) {
        hq = blockIdx.x % heads;
        hkv = hq / (heads / kv_heads);
        u32 r = cs_nth_start(slots, rows, at - tiles, sm.meta_s, tid);
        if (r == CS_NONE) return;
        q_rev = (n_qblk - 1u) - r / CS_BQ;
        own = r % CS_BQ + 1u;
    } else if constexpr (USE_FP8 && (D >= 256u)) {
        u32 gqa = heads / kv_heads, per_kv = n_qblk * gqa;
        hkv = blockIdx.x / per_kv;
        if (hkv >= kv_heads) return;
        u32 rem = blockIdx.x - hkv * per_kv;
        q_rev = rem / gqa;
        hq = hkv * gqa + (rem - q_rev * gqa);
    } else {
        q_rev = blockIdx.x / heads;
        if (q_rev >= n_qblk) return;
        hq = blockIdx.x - q_rev * heads;
        hkv = hq / (heads / kv_heads);
    }
    u32 q0 = ((n_qblk - 1u) - q_rev) * CS_BQ, live_q = (q0 < rows) ? min(rows - q0, CS_BQ) : 0u;
    if (live_q == 0u) return;
    u32 warp = tid >> 5u, lane = tid & 31u, l = lane & 3u;
    u32 row0 = q0 + warp * 16u + (lane >> 2u), row1 = row0 + 8u;
    if (tid < CS_BQ) sm.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : CS_NONE;
    __syncthreads();
    float sc_l2 = scale * CS_LOG2E;
    const QElem* qp0 = (row0 < rows) ? (q + (u64(row0) * heads + hq) * u64(D)) : nullptr;
    const QElem* qp1 = (row1 < rows) ? (q + (u64(row1) * heads + hq) * u64(D)) : nullptr;
    u32 q_a[Q_RK > 0u ? Q_RK : 1u][4];
    if constexpr (USE_FP8) {
        if constexpr (Q_RK == KS) {
            float q_inv0 = cs_load_q_fp8<D>(qp0, q_a, 0u, sc_l2, l);
            float q_inv1 = cs_load_q_fp8<D>(qp1, q_a, 1u, sc_l2, l);
            if (l == 0u) {
                sm.q_inv_s[warp * 16u + (lane >> 2u)] = q_inv0;
                sm.q_inv_s[warp * 16u + (lane >> 2u) + 8u] = q_inv1;
            }
        } else {
            u32 q_tmp[KS][4];
            float q_inv0 = cs_load_q_fp8<D>(qp0, q_tmp, 0u, sc_l2, l);
            float q_inv1 = cs_load_q_fp8<D>(qp1, q_tmp, 1u, sc_l2, l);
            if (l == 0u) {
                sm.q_inv_s[warp * 16u + (lane >> 2u)] = q_inv0;
                sm.q_inv_s[warp * 16u + (lane >> 2u) + 8u] = q_inv1;
            }
#pragma unroll
            for (u32 ks = 0u; ks < KS; ks++) {
                if constexpr (Q_RK > 0u) {
                    if (ks < Q_RK) {
                        q_a[ks][0] = q_tmp[ks][0]; q_a[ks][1] = q_tmp[ks][1];
                        q_a[ks][2] = q_tmp[ks][2]; q_a[ks][3] = q_tmp[ks][3];
                    } else {
                        *reinterpret_cast<uint4*>(sm.q_s[warp][ks - Q_RK][lane]) =
                            make_uint4(q_tmp[ks][0], q_tmp[ks][1], q_tmp[ks][2], q_tmp[ks][3]);
                    }
                } else {
                    *reinterpret_cast<uint4*>(sm.q_s[warp][ks][lane]) =
                        make_uint4(q_tmp[ks][0], q_tmp[ks][1], q_tmp[ks][2], q_tmp[ks][3]);
                }
            }
            if constexpr (Q_RK == 0u) { q_a[0][0] = q_a[0][1] = q_a[0][2] = q_a[0][3] = 0u; }
        }
    } else {
#pragma unroll
        for (u32 ks = 0u; ks < KS; ks++) {
            u32 c0 = ks * 16u + (l << 1u), c1 = c0 + 8u;
            u32 qv[4] = {0u, 0u, 0u, 0u};
            if (qp0 != nullptr) {
                float2 a0 = cs_load_q2(qp0 + c0), a2 = cs_load_q2(qp0 + c1);
                qv[0] = cs_pack_mma(a0.x * sc_l2, a0.y * sc_l2); qv[2] = cs_pack_mma(a2.x * sc_l2, a2.y * sc_l2);
            }
            if (qp1 != nullptr) {
                float2 a1 = cs_load_q2(qp1 + c0), a3 = cs_load_q2(qp1 + c1);
                qv[1] = cs_pack_mma(a1.x * sc_l2, a1.y * sc_l2); qv[3] = cs_pack_mma(a3.x * sc_l2, a3.y * sc_l2);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            mma::sm70_prep_a(qv, qv, lane);
#endif
            if (ks < Q_RK) {
                q_a[ks][0] = qv[0]; q_a[ks][1] = qv[1]; q_a[ks][2] = qv[2]; q_a[ks][3] = qv[3];
            } else {
                *reinterpret_cast<uint4*>(sm.q_s[warp][ks - Q_RK][lane]) =
                    make_uint4(qv[0], qv[1], qv[2], qv[3]);
            }
        }
    }
    u32 r_a[4] = {0u, 0u, 0u, 0u};
    if constexpr (CS_HAS_REL) if (rel_mode > 0u) {
        u32 c0 = l << 1u, c1 = c0 + 8u;
        if (row0 < rows) {
            const float* rp = rel_a + (u64(row0) * heads + hq) * CS_RD;
            float2 v0 = *reinterpret_cast<const float2*>(rp + c0), v2 = *reinterpret_cast<const float2*>(rp + c1);
            r_a[0] = cs_pack_mma(v0.x * CS_LOG2E, v0.y * CS_LOG2E); r_a[2] = cs_pack_mma(v2.x * CS_LOG2E, v2.y * CS_LOG2E);
        }
        if (row1 < rows) {
            const float* rp = rel_a + (u64(row1) * heads + hq) * CS_RD;
            float2 v1 = *reinterpret_cast<const float2*>(rp + c0), v3 = *reinterpret_cast<const float2*>(rp + c1);
            r_a[1] = cs_pack_mma(v1.x * CS_LOG2E, v1.y * CS_LOG2E); r_a[3] = cs_pack_mma(v3.x * CS_LOG2E, v3.y * CS_LOG2E);
        }
    }
    if constexpr (USE_FP8 && CS_HAS_REL) {
        *reinterpret_cast<uint4*>(sm.r_s[warp][lane]) = make_uint4(r_a[0], r_a[1], r_a[2], r_a[3]);
    }
    bool uniform_slot = true;
    for (u32 j = 1u; j < live_q; j++) uniform_slot = uniform_slot && (sm.slot_s[j] == sm.slot_s[0]);
    u32 limit = (own > 0u) ? own : (uniform_slot ? 1u : live_q);
    // Next inner start index. Lower ones belong to extra blocks.
    u32 next = (own == 0u && limit > 1u && extra > 0u) ? cs_count_starts(slots, rows, q0, tid) : extra;
    if (tid == 0u) { sm.meta_s[0] = hq; sm.meta_s[1] = q0; sm.meta_s[2] = live_q; sm.meta_s[3] = limit; sm.meta_s[4] = hkv; sm.meta_s[9] = (own > 0u) ? own - 1u : 0u; sm.meta_s[10] = next; }
    __syncthreads();
    while (sm.meta_s[9] < sm.meta_s[3]) {
        u32 pass = sm.meta_s[9];
        u32 slot = sm.slot_s[pass];
        bool seen_before = false;
        for (u32 j = 0u; j < pass; j++) seen_before = seen_before || (sm.slot_s[j] == slot);
        bool start = (pass > 0u) && (slot != sm.slot_s[pass - 1u]);
        if (slot != CS_NONE && !seen_before && (!start || sm.meta_s[10] >= extra)) {
            cs_attend_slot<D, KV_FMT, USE_FP8>(
                sm, q_a, r_a, k_buf, v_buf, k_host, v_host, positions, sinks, rel_a, rel_b, page_table,
                out, slot, rows, keys, heads, kv_heads, before, after,
                sink_mode, rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask,
                slot_bias, bias_stride, tid);
        }
        __syncthreads();
        if (tid == 0u) { sm.meta_s[9] = pass + 1u; sm.meta_s[10] += u32(start); }
        __syncthreads();
    }
}

}  // namespace
#define CS_SUNK_ENTRY_IO(NAME, DIM, FMT, MINB, ALLOW_FP8, QELEM, OUTELEM)                       \
extern "C" __global__ __launch_bounds__(CS_THREADS, MINB) void NAME(                            \
    const QELEM* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions,   \
    const float* sinks, const float* rel_a, const u8* rel_b, const u32* page_table, OUTELEM* out,\
    const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,\
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode, u32 kept_mode, u32 kept_param,\
    u32 page_shift, u32 page_mask, const float* slot_bias, u32 bias_stride, u32 extra) {        \
    cs_sunk_body<DIM, FMT, ALLOW_FP8, QELEM, OUTELEM>(q, k_buf, v_buf, slots, positions, sinks, \
        rel_a, rel_b, page_table, out, k_host, v_host, scale, rows, keys, heads, kv_heads,      \
        before, after, sink_mode, rel_win, rel_mode, kept_mode, kept_param, page_shift,         \
        page_mask, slot_bias, bias_stride, extra);                                              \
}
#define CS_SUNK_ENTRY_OPT(NAME, DIM, FMT, MINB, ALLOW_FP8) \
    CS_SUNK_ENTRY_IO(NAME, DIM, FMT, MINB, ALLOW_FP8, float, float)
#define CS_SUNK_ENTRY(NAME, DIM, FMT, MINB) CS_SUNK_ENTRY_OPT(NAME, DIM, FMT, MINB, true)
#define CS_SUNK_ENTRY_ALL_IO(BASE, DIM, FMT, MINB)                                     \
    CS_SUNK_ENTRY_IO(BASE, DIM, FMT, MINB, true, float, float)                         \
    CS_SUNK_ENTRY_IO(BASE##_xbf16, DIM, FMT, MINB, true, u16, float)                   \
    CS_SUNK_ENTRY_IO(BASE##_ybf16, DIM, FMT, MINB, true, float, u16)                   \
    CS_SUNK_ENTRY_IO(BASE##_xbf16_ybf16, DIM, FMT, MINB, true, u16, u16)

CS_SUNK_ENTRY(cuda_flash_sunk_v2_64_f32, 64u, 0u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_64_bf16, 64u, 1u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY(cuda_flash_sunk_v2_64_fp8, 64u, 2u, CS_FP8_MIN_BLOCKS)
CS_SUNK_ENTRY_OPT(cuda_flash_sunk_v2_64_nvfp4, 64u, 4u, CS_MIN_BLOCKS, false)
CS_SUNK_ENTRY(cuda_flash_sunk_v2_128_f32, 128u, 0u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_128_bf16, 128u, 1u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_128_fp8, 128u, 2u, CS_FP8_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_128_nvfp4, 128u, 4u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY(cuda_flash_sunk_v2_256_f32, 256u, 0u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_256_bf16, 256u, 1u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_ALL_IO(cuda_flash_sunk_v2_256_fp8, 256u, 2u, CS_MIN_BLOCKS)
CS_SUNK_ENTRY_OPT(cuda_flash_sunk_v2_256_fp8_bf16, 256u, 2u, CS_MIN_BLOCKS, false)
CS_SUNK_ENTRY_OPT(cuda_flash_sunk_v2_256_nvfp4, 256u, 4u, CS_MIN_BLOCKS, false)
#endif  // defined(TESSERA_CUDA)
