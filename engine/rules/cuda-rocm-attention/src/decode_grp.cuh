// RDNA 3/3.5 WMMA shared-KV split-K verify attention.

#include <tessera/1/core>
#include "decode.cuh"
#include "rocm_flash.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 DEC_GRP_WARPS = 4u;
constexpr u32 DEC_GRP_THREADS = DEC_GRP_WARPS * 32u;
constexpr u32 DEC_GRP_BQ = DEC_GRP_WARPS * 16u;
constexpr u32 DEC_GRP_BR = 8u;

template <bool MAX>
TESSERA_FN u32 dec_pick16(u32 v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        u32 o = prim::wave_xor_u32(v, u32(off));
        if (MAX ? (o > v) : (o < v)) v = o;
    }
    return v;
}

// Q stays in LDS. K, rb and V^T share stage.
template <u32 D>
struct DecGrpSmem {
    static constexpr u32 BK = flash_bk<D>();
    _Float16 s_q[DEC_GRP_BQ][D + 8u];
    union {
        _Float16 s_k[BK][D + 8u];
        _Float16 s_vt[D][BK];
        float rb[DEC_GRP_WARPS][16u][BK];
    } stage;
};

// Writes one WMMA-owned query output or split-K partial.
template <u32 D, u32 DT>
TESSERA_FN void dec_grp_store(const DecArgs& a, u64 list, u32 qh, u32 sp, u32 half, float m_max,
                              float l_sum, const flash_f32x8 o_acc[DT]) {
    if (a.splits == 1u) {
        float inv = flash_sink_inv(a.sinks, list, qh, a.sink_mode, m_max, l_sum);
        flash_write<DT>(a.out + list * u64(D), o_acc, inv, half);
        return;
    }
    u64 pbase = (list * a.splits + sp) * u64(D + 2u);
    if (half == 0u) {
        a.out[pbase] = (l_sum > 0.0f) ? m_max : dec_neg_inf();
        a.out[pbase + 1u] = l_sum;
    }
    flash_write<DT>(a.out + pbase + 2u, o_acc, 1.0f, half);
}

// Stages up to 32 scaled queries of one row run.
template <u32 D>
TESSERA_FN void dec_grp_stage_q(DecGrpSmem<D>& sm, const DecArgs& a, u32 r_base, u32 kvh, u32 gqa,
                                u32 q0, u32 q_live, u32 tid) {
    constexpr u32 Q_VECS = D / 4u;
    float qscale = a.scale * DEC_LOG2E;
    #pragma nounroll
    for (u32 idx = tid; idx < DEC_GRP_BQ * Q_VECS; idx += DEC_GRP_THREADS) {
        u32 qr = idx / Q_VECS;
        u32 qc = (idx % Q_VECS) * 4u;
        u32 q01 = 0u;
        u32 q23 = 0u;
        if (qr < q_live) {
            u32 qi = q0 + qr;
            u64 list = u64(r_base + qi / gqa) * a.heads + u64(kvh * gqa + qi % gqa);
            float4 fv = *reinterpret_cast<const float4*>(a.q + list * u64(D) + qc);
            q01 = flash_pack_f16(fv.x * qscale, fv.y * qscale);
            q23 = flash_pack_f16(fv.z * qscale, fv.w * qscale);
        }
        *reinterpret_cast<uint2*>(&sm.s_q[qr][qc]) = make_uint2(q01, q23);
    }
}

// Packs up to 8 same-slot rows into WMMA tiles.
template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_grp_body(const DecArgs& a) {
    constexpr u32 DT = D / 16u;
    constexpr u32 BK = DecGrpSmem<D>::BK;
    constexpr u32 NT_K = BK / 16u;

    alignas(16) __shared__ DecGrpSmem<D> sm;
    FlashKept kept{a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table};

    u32 sp = blockIdx.x % a.splits;
    u32 gk = blockIdx.x / a.splits;
    u32 kvh = gk % a.kv_heads;
    u32 r0 = (gk / a.kv_heads) * DEC_GRP_BR;
    if (r0 >= a.rows) return;
    u32 rn = (a.rows - r0 < DEC_GRP_BR) ? (a.rows - r0) : DEC_GRP_BR;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;
    u32 gqa = a.heads / a.kv_heads;

    u32 sub = 0u;
    while (sub < rn) {
        u32 run_slot = a.slots[r0 + sub];
        u32 run_len = 1u;
        while (sub + run_len < rn && a.slots[r0 + sub + run_len] == run_slot) {
            run_len++;
        }
        u32 r_base = r0 + sub;
        u32 run_from = a.keys;
        u32 run_to = 0u;
        u32 run_min_pos = 0xffffffffu;
        u32 run_max_pos = 0u;
        for (u32 i = 0u; i < run_len; i++) {
            u32 p = a.positions[r_base + i];
            u32 f, t;
            dec_window(a, p, f, t);
            if (p < run_min_pos) run_min_pos = p;
            if (p > run_max_pos) run_max_pos = p;
            if (f < t) {
                if (f < run_from) run_from = f;
                if (t > run_to) run_to = t;
            }
        }
        u32 k_start, k_end;
        dec_split_span(run_from, run_to, a.splits, sp, k_start, k_end);

        if (k_start >= k_end) {
            for (u32 i = 0u; i < run_len; i++) {
                dec_empty<D, DEC_GRP_THREADS>(
                    a.out, r_base + i, kvh, a.heads, gqa, a.splits, sp, tid);
            }
            sub += run_len;
            continue;
        }

        u32 n_q = run_len * gqa;
        for (u32 q0 = 0u; q0 < n_q; q0 += DEC_GRP_BQ) {
            u32 q_live = (n_q - q0 < DEC_GRP_BQ) ? (n_q - q0) : DEC_GRP_BQ;
            dec_grp_stage_q<D>(sm, a, r_base, kvh, gqa, q0, q_live, tid);
            flash_sync();

            u32 q_local = warp * 16u + col16;
            u32 my_qi = q0 + q_local;
            FlashRow row{0u, 0u, 0u, 0u, my_qi < n_q};
            u32 my_qh = 0u;
            if (row.active) {
                u32 my_rr = r_base + my_qi / gqa;
                my_qh = kvh * gqa + my_qi % gqa;
                row.list = u64(my_rr) * a.heads + u64(my_qh);
                row.pos = a.positions[my_rr];
                dec_window(a, row.pos, row.from, row.to);
            }
            bool live = row.active && row.to > row.from;
            u32 w_lo = dec_pick16<false>(live ? row.from : a.keys);
            u32 w_hi = dec_pick16<true>(live ? row.to : 0u);
            u32 w_max_f = dec_pick16<true>(row.from);
            u32 w_min_t = dec_pick16<false>(row.active ? row.to : 0xffffffffu);

            flash_f32x8 o_acc[DT];
            #pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (flash_f32x8){0, 0, 0, 0, 0, 0, 0, 0};
            float m_max = FLASH_FLOOR;
            float l_sum = 0.0f;

            for (u32 t0 = k_start; t0 < k_end; t0 += BK) {
                flash_stage<D, BK, DEC_GRP_THREADS, KV_FMT, false>(
                    sm.stage.s_k, sm.stage.s_vt, a.k_buf, a.k_host, kept, run_slot, kvh, a.kv_heads,
                    t0, k_end, tid);
                flash_sync();

                bool warp_on = (w_lo < w_hi) && (t0 + BK > w_lo) && (t0 < w_hi);
                flash_f32x8 sc[NT_K];
                flash_qk<D, NT_K, DEC_GRP_BQ, BK>(
                    sm.s_q, sm.stage.s_k, q_local, lane, warp_on, sc);
                // Release stage.s_k before rb or stage.s_vt.
                flash_sync();
                if (warp_on) flash_add_slot_bias<NT_K>(sc, a.slot_bias, a.bias_stride, run_slot, kvh, a.kv_heads, t0, k_end, half);

                bool tile_rel = (a.rel_win > 0u) && (t0 <= run_max_pos) &&
                                (u64(t0) + u64(BK) + u64(a.rel_win) > u64(run_min_pos) + 1u);
                bool full_in = (t0 >= w_max_f) && (t0 + BK <= w_min_t) &&
                               (t0 + BK <= k_end);
                if (tile_rel) {
                    if (warp_on) {
                        flash_rel_bias<NT_K, BK>(
                            sm.stage.rb[warp], sc, a.rel_a, a.rel_b, row, t0, k_end, full_in,
                            a.rel_win, a.rel_mode, col16, half);
                    }
                    flash_sync();
                } else if (warp_on && (!full_in || !row.active)) {
                    flash_mask<NT_K>(sc, row, t0, k_end, half);
                }

                flash_stage<D, BK, DEC_GRP_THREADS, KV_FMT, true>(
                    sm.stage.s_k, sm.stage.s_vt, a.v_buf, a.v_host, kept, run_slot, kvh, a.kv_heads,
                    t0, k_end, tid);
                flash_sync();

                if (warp_on) {
                    rocm_flash_pv<NT_K, DT, FlashSoft>(sc, o_acc, m_max, l_sum, sel0, sel1,
                                                       sm.stage.s_vt, lane);
                }
                if (t0 + BK < k_end) flash_sync();
            }

            if (row.active) {
                dec_grp_store<D, DT>(a, row.list, my_qh, sp, half, m_max, l_sum, o_acc);
            }
            if (q0 + DEC_GRP_BQ < n_q) flash_sync();
        }
        if (sub + run_len < rn) flash_sync();
        sub += run_len;
    }
}

}  // namespace

#endif
