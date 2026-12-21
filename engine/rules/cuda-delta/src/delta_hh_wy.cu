// Chunkwise WY prefill for multi-Householder GDP.

#include <tessera/1/core>
#include "delta_hh_wy_prep.cuh"
#include "delta_hh_wy_v8.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_V16_TILE = 16u;
constexpr u32 HH_V16_NT = 2u;

struct alignas(128) RecSmem64 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    union {
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            u32 buf_s[2][HH_V16_TILE][HH_STRIDE_K];
        } s12;
        struct {
            float rhs[HH_CHUNK][HH_V16_TILE];
            float u_f32[HH_CHUNK][HH_V16_TILE];
            u32 u_hilo[3][HH_V16_TILE][HH_STRIDE_U64];
        } s34;
        SeqSmem64T<HH_V16_TILE> seq;
    } w;
};
static_assert(sizeof(RecSmem64) == 47104u, "RecSmem64 size");

TESSERA_FN u32 hh_rhs16_col(u32 r, u32 vc) {
    return vc ^ ((r & 2u) << 2u);
}

template <bool DO_Q>
TESSERA_FN void hh_gemm_kq_s_v16(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s_hi, u32 a_s_lo, u32 a_s_rem,
    u32 mb, u32 nb, u32 lane) {
    u32 ar_k = mb + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar_k << 8u);
    u32 ar_q = (mb == 16u) ? (16u + (lane & 7u)) : (lane & 15u);
    u32 aq_row = a_q + (ar_q << 8u);
    u32 bs_hi = a_s_hi + (br << 8u);
    u32 bs_lo = a_s_lo + (br << 8u);
    u32 bs_rem = a_s_rem + (br << 8u);
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 fb[2], ka[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(ka, ak_row + a_off);
        hh_ldm2(fb, bs_hi + b_off);
        hh_mma(pk, ka, fb);
        if constexpr (DO_Q) {
            u32 qa[4];
            hh_ldm4(qa, aq_row + a_off);
            hh_mma(pq, qa, fb);
            hh_ldm2(fb, bs_lo + b_off);
            hh_mma(pk, ka, fb);
            hh_mma(pq, qa, fb);
            hh_ldm2(fb, bs_rem + b_off);
            hh_mma(pk, ka, fb);
            hh_mma(pq, qa, fb);
        } else {
            hh_ldm2(fb, bs_lo + b_off);
            hh_mma(pk, ka, fb);
            hh_ldm2(fb, bs_rem + b_off);
            hh_mma(pk, ka, fb);
        }
    }
}

TESSERA_FN void hh_state_upd_v16(
    float s_reg[HH_V16_NT][4], u32 a_k, u32 a_ud_hi, u32 a_ud_lo, u32 a_ud_rem,
    u32 warp, u32 lane, u32 k_steps) {
    u32 u_loc = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 k_c4 = (warp << 1u) | ((lane >> 3u) & 1u);
    u32 k_off = (k_c4 ^ (u_loc & 7u)) << 4u;
    u32 br = u_loc;
    u32 b_sw = br & 7u, b_c0 = (lane >> 3u) & 1u;
    u32 rb_hi = a_ud_hi + (br << 7u);
    u32 rb_lo = a_ud_lo + (br << 7u);
    u32 rb_rem = a_ud_rem + (br << 7u);
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 u_row = (step << 4u) + u_loc;
        u32 ka[4], u0[4];
        hh_ldm4_trans(ka, a_k + (u_row << 8u) + k_off);
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(u0, rb_hi + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
        hh_ldm4(u0, rb_lo + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
        hh_ldm4(u0, rb_rem + b_off);
        hh_mma(s_reg[0], ka, u0);
        hh_mma(s_reg[1], ka, u0 + 2u);
    }
}

}  // namespace

// Standard 16-column Householder WY recurrence stage.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_v16(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state,
    const u32* __restrict__ scan_buf, const SlimChunkPrep64* __restrict__ preps,
    float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    TESSERA_PDL();
    u32 pair = blockIdx.y;
    u32 seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 v_base = blockIdx.x * HH_V16_TILE;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 kh, gqa_grp, tmp;
    hh_divmod_small(heads, kv_heads, gqa_grp, tmp);
    hh_divmod_small(head, gqa_grp, kh, tmp);

    __shared__ RecSmem64 sm;

    if (scan_buf[1] != 0u) {
        hh_seq_fallback<HH_V16_TILE, HH_V16_NT>(
            sm.w.seq, q, k, v, decay, rate, slots, positions, state, out, keep,
            scale, heads, kv_heads, width, rows, store, pair, seq, head, kh,
            v_base, tid, warp, g, t);
        return;
    }

    const u32* seq_head = hh_scan_heads(scan_buf);
    const SlimChunkDesc64* descs = hh_scan_descs(scan_buf, seqs);
    u32 cid = seq_head[seq];
    if (cid == 0xFFFFFFFFu) return;

    u32 hh = store >> 8u;
    bool fast_async = ((store & 6u) == 6u)
        && ((reinterpret_cast<u64>(k) & 15ull) == 0ull)
        && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    u32 wm = warp >> 1u, wn = warp & 1u;
    u32 r0 = (wm << 4u) + g;
    u32 vc = (wn << 3u) + (t << 1u);

    u32 ts_r01;
    {
        u32 tk0, m0, tk1, m1;
        hh_divmod_small(r0, hh, tk0, m0);
        hh_divmod_small(r0 + 8u, hh, tk1, m1);
        if (tk0 >= HH_MAX_TOKS_CAP) tk0 = HH_MAX_TOKS_CAP - 1u;
        if (tk1 >= HH_MAX_TOKS_CAP) tk1 = HH_MAX_TOKS_CAP - 1u;
        ts_r01 = (tk0 << 8u) | m0 | (tk1 << 24u) | (m1 << 16u);
    }
    u32 k_step_pack = hh_make_k_step(tid, hh);

    float s_reg[HH_V16_NT][4];
    hh_zero_s<HH_V16_NT>(s_reg);
    u32 prev_row = 0xFFFFFFFFu;
    // Flags: stage, k_ready, loaded (bit 4), async (bit 5).
    u32 fl = fast_async ? 32u : 0u;

    if (descs[cid].dup_r == 0xFFFFFFFFu && descs[cid].cnt > 0u && descs[cid].action == 1u) {
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base);
        hh_load_s<HH_V16_TILE, HH_V16_NT>(s_reg, state, state_base, width, v_base, warp, g, t);
    }

    while (cid != 0xFFFFFFFFu) {
        const SlimChunkDesc64& desc = descs[cid];
        u32 cnt = desc.cnt;
        u32 action = desc.action;
        u32 dup_r = desc.dup_r;
        u32 next_cid = desc.next_cid;

        if (dup_r != 0xFFFFFFFFu) {
            hh_dup_row<HH_V16_TILE>(out, dup_r, prev_row, heads, head, width,
                                    v_base, (store & 64u) != 0u, tid);
            fl &= ~2u;
            cid = next_cid;
            continue;
        }
        if (cnt == 0u) break;

        fl |= 16u;
        prev_row = desc.row_idx[cnt - 1u];
        if (action == 2u) {
            hh_zero_s<HH_V16_NT>(s_reg);
        }

        const SlimChunkPrep64& prep = preps[u64(cid) * u64(heads) + u64(head)];
        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || (__ldg(&prep.bad) != 0u);

        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rhs00 = 0.0f, rhs01 = 0.0f, rhs10 = 0.0f, rhs11 = 0.0f;
        float bv00 = 0.0f, bv01 = 0.0f, bv10 = 0.0f, bv11 = 0.0f;
        bool prefetch_next = false;
        u32 proj_exp = 0u;

        if (!use_seq) {
            u32 stage = fl & 1u;
            bool do_async = (fl & 32u) != 0u;
            if (do_async) {
                if ((fl & 2u) == 0u) {
                    rec_issue_k_async(sm.buf_k[stage], desc.row_idx, k_step_pack,
                                      k, kv_heads, kh, hh, L, tid);
                }
                rec_issue_q_async(sm.w.s12.buf_q, desc.row_idx, q, kv_heads, kh, cnt, tid);
            } else {
                if ((fl & 2u) == 0u) {
                    rec_load_k_sync(sm.buf_k[stage], desc.row_idx, k, kv_heads, kh,
                                    hh, L, (store & 4u) != 0u, tid);
                }
                rec_load_q_sync(sm.w.s12.buf_q, desc.row_idx, q, kv_heads, kh,
                                cnt, (store & 2u) != 0u, tid);
            }
            bool bad = hh_pack_s0_hilo3<HH_V16_TILE, HH_V16_NT>(
                sm.w.s12.buf_s[0], sm.w.s12.buf_s[1], sm.buf_k[stage ^ 1u], s_reg, warp, g, t);
            if (do_async) hh_cp_async_wait<0>();
            __syncthreads();

            float2 v0 = make_float2(0.0f, 0.0f), v1 = make_float2(0.0f, 0.0f);
            {
                bool bf_v = (store & 8u) != 0u;
                bool v_in0 = (v_base + vc < width);
                bool v_in1 = (v_base + vc + 1u < width);
                if (r0 < L && v_in0) {
                    u32 ts0 = ts_r01 & 0xFFFFu, tk0 = ts0 >> 8u, mm0 = ts0 & 255u;
                    u64 v_row0 = ((u64(__ldg(&desc.row_idx[tk0])) * u64(heads) + u64(head)) * u64(hh) + u64(mm0)) * u64(width) + u64(v_base + vc);
                    v0 = v_in1 ? hh_ld2(v, v_row0, bf_v) : make_float2(hh_ld1(v, v_row0, bf_v), 0.0f);
                }
                if (r0 + 8u < L && v_in0) {
                    u32 ts1 = ts_r01 >> 16u, tk1 = ts1 >> 8u, mm1 = ts1 & 255u;
                    u64 v_row1 = ((u64(__ldg(&desc.row_idx[tk1])) * u64(heads) + u64(head)) * u64(hh) + u64(mm1)) * u64(width) + u64(v_base + vc);
                    v1 = v_in1 ? hh_ld2(v, v_row1, bf_v) : make_float2(hh_ld1(v, v_row1, bf_v), 0.0f);
                }
            }

            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                u32 a_k = hh_smem_addr(&sm.buf_k[stage][0][0]);
                u32 a_q = hh_smem_addr(&sm.w.s12.buf_q[0][0]);
                u32 a_s_hi = hh_smem_addr(&sm.w.s12.buf_s[0][0][0]);
                u32 a_s_lo = hh_smem_addr(&sm.w.s12.buf_s[1][0][0]);
                u32 a_s_rem = hh_smem_addr(&sm.buf_k[stage ^ 1u][0][0]);
                u32 mb = wm << 4u, nb = wn << 3u;
                if (wm < 2u) {
                    hh_gemm_kq_s_v16<true>(
                        pk, pq_reg, a_k, a_q, a_s_hi, a_s_lo, a_s_rem, mb, nb, lane);
                    float e0 = __ldg(&prep.exp_g[r0]), e1 = __ldg(&prep.exp_g[r0 + 8u]);
                    pq_reg[0] *= e0; pq_reg[1] *= e0;
                    pq_reg[2] *= e1; pq_reg[3] *= e1;
                } else {
                    hh_gemm_kq_s_v16<false>(
                        pk, pq_reg, a_k, 0u, a_s_hi, a_s_lo, a_s_rem, mb, nb, lane);
                }
            }

#pragma unroll 1
            for (u32 half = 0u; half < 2u; half++) {
                u32 rr = r0 + (half << 3u);
                u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
                float pk0 = (half == 0u) ? pk[0] : pk[2];
                float pk1 = (half == 0u) ? pk[1] : pk[3];
                float vx = (half == 0u) ? v0.x : v1.x;
                float vy = (half == 0u) ? v0.y : v1.y;
                float r_x = 0.0f, r_y = 0.0f, bvx = 0.0f, bvy = 0.0f;
                if (rr < L && v_base + vc < width) {
                    float br = __ldg(&prep.beta[rr]), eg = __ldg(&prep.exp_g[tk]);
                    float be = -br * eg, px = be * pk0;
                    bvx = br * vx;
                    r_x = fmaf(be, pk0, bvx);
                    if (hh_rhs_bad(px, bvx, r_x, proj_exp, half << 1u)) bad = true;
                    if (v_base + vc + 1u < width) {
                        float py = be * pk1;
                        bvy = br * vy;
                        r_y = fmaf(be, pk1, bvy);
                        if (hh_rhs_bad(py, bvy, r_y, proj_exp, (half << 1u) | 1u)) bad = true;
                    }
                }
                if (half == 0u) { rhs00 = r_x; rhs01 = r_y; bv00 = bvx; bv01 = bvy; }
                else { rhs10 = r_x; rhs11 = r_y; bv10 = bvx; bv11 = bvy; }
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        u32 ks_l = (L + 15u) >> 4u;
        if (!use_seq) {
            prefetch_next = ((fl & 32u) != 0u) && hh_is_wy_chunk(descs, preps, next_cid, heads, head);
            if (prefetch_next) {
                const SlimChunkDesc64& nd = descs[next_cid];
                rec_issue_k_async(sm.buf_k[(fl & 1u) ^ 1u], nd.row_idx, k_step_pack,
                                  k, kv_heads, kh, hh, nd.cnt * hh, tid);
            }
            *reinterpret_cast<float2*>(&sm.w.s34.rhs[r0][hh_rhs16_col(r0, vc)]) = make_float2(rhs00, rhs01);
            *reinterpret_cast<float2*>(&sm.w.s34.rhs[r0 + 8u][hh_rhs16_col(r0 + 8u, vc)]) = make_float2(rhs10, rhs11);
            __syncthreads();

            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_peak[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if ((wm << 4u) < L) {
                hh_solve_t_rhs_tf32<HH_V16_TILE>(
                    u_acc, u_peak, prep.t_frag, sm.w.s34.rhs, wm, wn << 3u, lane);
            }
            bool bad_u = false;
#pragma unroll 1
            for (u32 half = 0u; half < 2u; half++) {
                u32 rr = r0 + (half << 3u);
                float u0 = (rr < L) ? ((half == 0u) ? u_acc[0] : u_acc[2]) : 0.0f;
                float u1 = (rr < L) ? ((half == 0u) ? u_acc[1] : u_acc[3]) : 0.0f;
                if (rr < L && v_base + vc < width) {
                    float bvx = (half == 0u) ? bv00 : bv10;
                    float bvy = (half == 0u) ? bv01 : bv11;
                    float pk0 = (half == 0u) ? u_peak[0] : u_peak[2];
                    float pk1 = (half == 0u) ? u_peak[1] : u_peak[3];
                    if (hh_u_bad(proj_exp, half << 1u, u0, pk0, bvx)) bad_u = true;
                    if (v_base + vc + 1u < width
                        && hh_u_bad(proj_exp, (half << 1u) | 1u, u1, pk1, bvy))
                        bad_u = true;
                }
                *reinterpret_cast<float2*>(&sm.w.s34.u_f32[rr][hh_rhs16_col(rr, vc)]) = make_float2(u0, u1);
                u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
                float ee = (rr < L) ? __ldg(&prep.exp_last[tk]) : 0.0f;
                hh_store_u_hilo3_pair<HH_V16_TILE>(
                    sm.w.s34.u_hilo[0], sm.w.s34.u_hilo[1], sm.w.s34.u_hilo[2], vc, rr >> 1u, g, u0 * ee, u1 * ee);
            }
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;
            if (!use_seq) {
                bool bad_o = false;
                if (wm < 2u && (wm << 4u) < cnt) {
                    bad_o = hh_solve_cq_u_tf32<HH_V16_TILE>(
                        pq_reg, prep.cq0_frag, prep.cq1_frag, sm.w.s34.u_f32, wm, wn << 3u, lane, cnt, hh,
                        v_base + vc < width, v_base + vc + 1u < width);
                }
                if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
            }
        }

        if (use_seq) {
            if (prefetch_next) {
                hh_cp_async_wait<0>();
                __syncthreads();
            }
            fl &= ~2u;
            u32 io = (store >> 1u) & 63u;
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token<HH_V16_TILE, HH_V16_NT>(
                    sm.w.seq, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                    width, hh, head, kh, v_base, desc.row_idx[step], io, tid, warp, g, t);
            }
            cid = next_cid;
            continue;
        }

        if (wm < 2u && (wm << 4u) < cnt) {
            bool bf_o = (store & 64u) != 0u;
#pragma unroll 1
            for (u32 half = 0u; half < 2u; half++) {
                u32 rr = r0 + (half << 3u);
                float o0 = (half == 0u) ? pq_reg[0] : pq_reg[2];
                float o1 = (half == 0u) ? pq_reg[1] : pq_reg[3];
                if (rr < cnt && v_base + vc < width) {
                    u64 o_off = (u64(__ldg(&desc.row_idx[rr])) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc);
                    if (v_base + vc + 1u < width) hh_st2(out, o_off, o0 * scale, o1 * scale, bf_o);
                    else hh_st1(out, o_off, o0 * scale, bf_o);
                }
            }
        }

        hh_scale_s<HH_V16_NT>(s_reg, __ldg(&prep.exp_g[cnt - 1u]));
        hh_state_upd_v16(
            s_reg,
            hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
            hh_smem_addr(&sm.w.s34.u_hilo[0][0][0]),
            hh_smem_addr(&sm.w.s34.u_hilo[1][0][0]),
            hh_smem_addr(&sm.w.s34.u_hilo[2][0][0]),
            warp, lane, ks_l);

        if (prefetch_next) {
            hh_cp_async_wait<0>();
            fl = (fl ^ 1u) | 2u;
        } else {
            fl &= ~2u;
        }
        __syncthreads();

        cid = next_cid;
    }

    if ((fl & 16u) != 0u && (store & 1u) != 0u) {
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base);
        hh_store_s<HH_V16_TILE, HH_V16_NT>(s_reg, keep, state_base, width, v_base, warp, g, t);
    }
}

#endif
