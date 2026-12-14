// CUDA tensor-core split-K verify attention for D=128 FP8.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "decode.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
namespace {
#if __CUDA_ARCH__ < 800
constexpr float DEC_P_SCALE = 32768.0f;
constexpr float DEC_P_INV = 1.0f / 32768.0f;
#endif
TESSERA_FN u32 dec_pack_bf16x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    u32 o;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(lo), "f"(hi));
    return o;
#else
    return prim::to_fp16x2(lo, hi);
#endif
}
TESSERA_FN u32 dec_e4m3x2_bf16x2(u16 q) {
#if __CUDA_ARCH__ >= 890
    u32 h2;
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.rn.f16x2.e4m3x2 %0, t;}" : "=r"(h2) : "h"(q));
    float lo, hi;
    asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(h2));
    return dec_pack_bf16x2(lo, hi);
#elif __CUDA_ARCH__ >= 800
    float4 f = prim::from_e4m3x4(u32(q));
    return dec_pack_bf16x2(f.x, f.y);
#else
    return mma::e4m3x2_to_f16x2(q);
#endif
}
TESSERA_FN void dec_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}
#ifndef DEC_TC_KV_L1
#define DEC_TC_KV_L1 0
#endif
TESSERA_FN void dec_cp_async16(void* dst, const void* src, u32 bytes) {
#if __CUDA_ARCH__ >= 800
    u32 addr = u32(__cvta_generic_to_shared(dst));
#if DEC_TC_KV_L1
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(bytes) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(bytes) : "memory");
#endif
#else
    *reinterpret_cast<uint4*>(dst) =
        (bytes == 16u) ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
struct alignas(16) DecTcSmem {
    u8 k[2u][32u][128u];
    u8 v[2u][32u][128u];
    float s[2u][2u][16u][32u];
    u32 slot[8u];
    u32 pos[8u];
    u32 from[8u];
    u32 to[8u];
};
TESSERA_FN void dec_tc_stage_tile(
    DecTcSmem& sm, u32 buf, const DecArgs& a, u32 slot, u32 kvh, u32 t_base, u32 k_end, u32 tid) {
    u32 col16 = tid & 7u;
    u32 base_r = tid >> 3u;
    u32 leader = (tid & 31u) & ~7u;
    #pragma unroll
    for (u32 st = 0u; st < 2u; st++) {
        u32 kr = base_r + st * 16u;
        u32 tk = t_base + kr;
        bool valid = (tk < k_end);
        u64 kv_row = 0ull; bool is_host = false;
        if (col16 == 0u && valid) {
            kv_row = dec_kept_row(slot, tk, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table, is_host);
        }
        kv_row = __shfl_sync(0xffffffffu, kv_row, leader);
        is_host = __shfl_sync(0xffffffffu, u32(is_host), leader) != 0u;
        u32 sc = (col16 ^ (kr & 7u)) << 4u;
        u64 off = (kv_row * a.kv_heads + kvh) * 128ull + u64(col16 << 4u);
        if (valid && is_host) {
            *reinterpret_cast<uint4*>(&sm.k[buf][kr][sc]) = *reinterpret_cast<const uint4*>(a.k_host + off);
            *reinterpret_cast<uint4*>(&sm.v[buf][kr][sc]) = *reinterpret_cast<const uint4*>(a.v_host + off);
        } else {
            dec_cp_async16(&sm.k[buf][kr][sc], valid ? (a.k_buf + off) : a.k_buf, valid ? 16u : 0u);
            dec_cp_async16(&sm.v[buf][kr][sc], valid ? (a.v_buf + off) : a.v_buf, valid ? 16u : 0u);
        }
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
TESSERA_FN float dec_tc_rel_bias(const DecArgs& a, u64 list, u32 pos, u32 tk) {
    if (tk > pos) return 0.0f;
    u32 dist = pos - tk;
    if (dist >= a.rel_win) return 0.0f;
    if (a.rel_mode == 0u) {
        return __ldg(a.rel_a + list * u64(a.rel_win) + u64(dist)) * DEC_LOG2E;
    }
    const float* ra = a.rel_a + list * u64(DEC_REL_DIM);
    u64 rb_off = u64(dist) * u64(DEC_REL_DIM);
    float dot = 0.0f;
    if (a.rel_mode == 1u) {
        const u16* rb = reinterpret_cast<const u16*>(a.rel_b) + rb_off;
        #pragma unroll
        for (u32 k = 0u; k < DEC_REL_DIM; k++) {
            dot = fmaf(__ldg(ra + k), prim::from_bf16(__ldg(rb + k)), dot);
        }
    } else {
        const float* rb = reinterpret_cast<const float*>(a.rel_b) + rb_off;
        #pragma unroll
        for (u32 k = 0u; k < DEC_REL_DIM; k++) {
            dot = fmaf(__ldg(ra + k), __ldg(rb + k), dot);
        }
    }
    return dot * DEC_LOG2E;
}
TESSERA_FN void dec_tc_write_row(
    const DecArgs& a, u32 row, u32 qh, u32 sp, u32 w_d, u32 t, u32 d_base,
    float mv, float lv, const float acc[8][4], u32 q_pair) {
    u64 list = u64(row) * a.heads + qh;
    bool seen = dec_live(lv);
    if (a.splits == 1u) {
        float best = mv;
        float denom = lv;
        float corr = 1.0f;
        if (a.sink_mode > 0u) {
            u64 sat = (a.sink_mode == 1u) ? u64(qh) : list;
            float sk = a.sinks[sat];
            if (!dec_neg_inf_bits(sk)) {
                float sk2 = sk * DEC_LOG2E;
                best = seen ? fmaxf(mv, sk2) : sk2;
                corr = seen ? dec_exp2(mv - best) : 0.0f;
                denom = fmaf(lv, corr, dec_exp2(sk2 - best));
            }
        }
        float sc = (seen && dec_live(denom)) ? (corr / denom) : 0.0f;
#if __CUDA_ARCH__ < 800
        sc *= DEC_P_INV;
#endif
        u64 ob = list * 128ull + u64(d_base) + u64(2u * t);
        #pragma unroll
        for (u32 dn = 0u; dn < 8u; dn++) {
            a.out[ob + u64(dn * 8u)] = acc[dn][q_pair * 2u] * sc;
            a.out[ob + u64(dn * 8u + 1u)] = acc[dn][q_pair * 2u + 1u] * sc;
        }
    } else {
        u64 pbase = (list * a.splits + sp) * 130ull;
        if (w_d == 0u && t == 0u) {
            a.out[pbase] = seen ? mv : dec_neg_inf();
            a.out[pbase + 1u] = lv;
        }
        u64 ob = pbase + 2ull + u64(d_base) + u64(2u * t);
        #pragma unroll
        for (u32 dn = 0u; dn < 8u; dn++) {
#if __CUDA_ARCH__ < 800
            a.out[ob + u64(dn * 8u)] = acc[dn][q_pair * 2u] * DEC_P_INV;
            a.out[ob + u64(dn * 8u + 1u)] = acc[dn][q_pair * 2u + 1u] * DEC_P_INV;
#else
            a.out[ob + u64(dn * 8u)] = acc[dn][q_pair * 2u];
            a.out[ob + u64(dn * 8u + 1u)] = acc[dn][q_pair * 2u + 1u];
#endif
        }
    }
}
// Tensor-core shared-KV split-K verify attention for D=128 FP8.
template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_verify_tc_body(const DecArgs& a) {
    __shared__ DecTcSmem sm;
    u32 gqa = a.heads / a.kv_heads;
    u32 row_step = (gqa <= 4u) ? 8u : (gqa <= 8u) ? 4u : (gqa <= 16u) ? 2u : 1u;
    u32 sp = blockIdx.x % a.splits;
    u32 rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads;
    u32 row_base = (rk / a.kv_heads) * row_step;
    if (row_base >= a.rows) return;
    u32 rn = (a.rows - row_base < row_step) ? (a.rows - row_base) : row_step;
    u32 nq = rn * gqa;
    u32 tid = threadIdx.x;
    if (tid < 8u) {
        bool live_r = (tid < rn);
        u32 sl = live_r ? a.slots[row_base + tid] : 0xffffffffu;
        u32 ps = live_r ? a.positions[row_base + tid] : 0u;
        u32 rf = (ps > a.before) ? (ps - a.before) : 0u;
        u32 rt = (u64(ps) + u64(a.after) < u64(a.keys)) ? (ps + a.after + 1u) : a.keys;
        sm.slot[tid] = sl;
        sm.pos[tid] = ps;
        sm.from[tid] = live_r ? rf : 0u;
        sm.to[tid] = live_r ? rt : 0u;
    }
    prim::block_sync();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 w_m = warp >> 1u;
    u32 w_d = warp & 1u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 d_base = w_d * 64u;
    u32 q0 = w_m * 16u + g;
    u32 q1 = q0 + 8u;
    u32 r0 = (q0 < nq) ? (q0 / gqa) : 0u;
    u32 r1 = (q1 < nq) ? (q1 / gqa) : 0u;
    u32 qr[4][4];
    const float* qp0 = (q0 < nq)
        ? (a.q + (u64(row_base + r0) * a.heads + u64(kvh * gqa + q0 % gqa)) * 128ull + d_base)
        : nullptr;
    const float* qp1 = (q1 < nq)
        ? (a.q + (u64(row_base + r1) * a.heads + u64(kvh * gqa + q1 % gqa)) * 128ull + d_base)
        : nullptr;
    #pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
        u32 c0 = kk * 16u + 2u * t;
        u32 c1 = c0 + 8u;
        qr[kk][0] = qp0 ? dec_pack_bf16x2(qp0[c0], qp0[c0 + 1u]) : 0u;
        qr[kk][1] = qp1 ? dec_pack_bf16x2(qp1[c0], qp1[c0 + 1u]) : 0u;
        qr[kk][2] = qp0 ? dec_pack_bf16x2(qp0[c1], qp0[c1 + 1u]) : 0u;
        qr[kk][3] = qp1 ? dec_pack_bf16x2(qp1[c1], qp1[c1 + 1u]) : 0u;
    }
    float qscale = a.scale * DEC_LOG2E;
    bool wm_live = (w_m * 16u < nq);

    for (u32 si = 0u; si < rn; si++) {
        u32 cur_slot = sm.slot[si];
        bool dup = false;
        for (u32 sj = 0u; sj < si; sj++) {
            if (sm.slot[sj] == cur_slot) dup = true;
        }
        if (dup) continue;

        u32 u_from = a.keys;
        u32 u_to = 0u;
        u32 min_pos = 0xffffffffu;
        u32 max_pos = 0u;
        for (u32 r = 0u; r < rn; r++) {
            if (sm.slot[r] == cur_slot) {
                if (sm.from[r] < u_from) u_from = sm.from[r];
                if (sm.to[r] > u_to) u_to = sm.to[r];
                if (sm.pos[r] < min_pos) min_pos = sm.pos[r];
                if (sm.pos[r] > max_pos) max_pos = sm.pos[r];
            }
        }
        u32 k_start, k_end;
        dec_split_span(u_from, u_to, a.splits, sp, k_start, k_end);

        bool mine0 = (q0 < nq) && (sm.slot[r0] == cur_slot);
        bool mine1 = (q1 < nq) && (sm.slot[r1] == cur_slot);
        u32 f0 = mine0 ? sm.from[r0] : 0u;
        u32 e0 = mine0 ? sm.to[r0] : 0u;
        u32 f1 = mine1 ? sm.from[r1] : 0u;
        u32 e1 = mine1 ? sm.to[r1] : 0u;
        u32 p0 = mine0 ? sm.pos[r0] : 0u;
        u32 p1 = mine1 ? sm.pos[r1] : 0u;

        float acc[8][4];
        #pragma unroll
        for (u32 dn = 0u; dn < 8u; dn++) {
            acc[dn][0] = 0.0f; acc[dn][1] = 0.0f; acc[dn][2] = 0.0f; acc[dn][3] = 0.0f;
        }
        float m0 = dec_neg_inf(), l0 = 0.0f;
        float m1 = dec_neg_inf(), l1 = 0.0f;

        if (k_start < k_end) {
            u32 buf = 0u;
            dec_tc_stage_tile(sm, 0u, a, cur_slot, kvh, k_start, k_end, tid);
            for (u32 t0 = k_start; t0 < k_end; t0 += 32u) {
                if (t0 + 32u < k_end) {
                    dec_tc_stage_tile(sm, buf ^ 1u, a, cur_slot, kvh, t0 + 32u, k_end, tid);
#if __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
                }
                prim::block_sync();

                if (wm_live) {
                    float sd[4][4];
                    #pragma unroll
                    for (u32 nt = 0u; nt < 4u; nt++) {
                        sd[nt][0] = 0.0f; sd[nt][1] = 0.0f; sd[nt][2] = 0.0f; sd[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (u32 kk = 0u; kk < 4u; kk++) {
                        u32 c16 = (d_base >> 4u) + kk;
                        #pragma unroll
                        for (u32 nt = 0u; nt < 4u; nt++) {
                            u32 kr = nt * 8u + g;
                            u32 sw = (c16 ^ (kr & 7u)) << 4u;
                            u16 k0 = *reinterpret_cast<const u16*>(&sm.k[buf][kr][sw + 2u * t]);
                            u16 k1 = *reinterpret_cast<const u16*>(&sm.k[buf][kr][sw + 2u * t + 8u]);
                            u32 kb[2] = { dec_e4m3x2_bf16x2(k0), dec_e4m3x2_bf16x2(k1) };
                            dec_mma_bf16(sd[nt], qr[kk], kb);
                        }
                    }
                    #pragma unroll
                    for (u32 nt = 0u; nt < 4u; nt++) {
                        u32 col = nt * 8u + 2u * t;
                        sm.s[w_m][w_d][g][col] = sd[nt][0];
                        sm.s[w_m][w_d][g][col + 1u] = sd[nt][1];
                        sm.s[w_m][w_d][g + 8u][col] = sd[nt][2];
                        sm.s[w_m][w_d][g + 8u][col + 1u] = sd[nt][3];
                    }
                }
                prim::block_sync();

                if (wm_live) {
                    float s_v[4][4];
                    float bmax0 = dec_neg_inf();
                    float bmax1 = dec_neg_inf();
                    bool tile_has_rel = (a.rel_win > 0u) && (t0 <= max_pos)
                        && (u64(t0) + 31ull + u64(a.rel_win) > u64(min_pos));
                    u64 list0 = u64(row_base + r0) * a.heads + u64(kvh * gqa + q0 % gqa);
                    u64 list1 = u64(row_base + r1) * a.heads + u64(kvh * gqa + q1 % gqa);
                    #pragma unroll
                    for (u32 nt = 0u; nt < 4u; nt++) {
                        u32 col = nt * 8u + 2u * t;
                        u32 tk0 = t0 + col;
                        u32 tk1 = tk0 + 1u;
                        bool v00 = (tk0 < k_end) && (tk0 >= f0) && (tk0 < e0);
                        bool v01 = (tk1 < k_end) && (tk1 >= f0) && (tk1 < e0);
                        bool v10 = (tk0 < k_end) && (tk0 >= f1) && (tk0 < e1);
                        bool v11 = (tk1 < k_end) && (tk1 >= f1) && (tk1 < e1);
                        float x00 = v00 ? (sm.s[w_m][0][g][col] + sm.s[w_m][1][g][col]) * qscale : dec_neg_inf();
                        float x01 = v01 ? (sm.s[w_m][0][g][col + 1u] + sm.s[w_m][1][g][col + 1u]) * qscale : dec_neg_inf();
                        float x10 = v10 ? (sm.s[w_m][0][g + 8u][col] + sm.s[w_m][1][g + 8u][col]) * qscale : dec_neg_inf();
                        float x11 = v11 ? (sm.s[w_m][0][g + 8u][col + 1u] + sm.s[w_m][1][g + 8u][col + 1u]) * qscale : dec_neg_inf();
                        if (a.bias_stride > 0u) {
                            if (v00 || v10) { float sb0 = dec_slot_bias(a, cur_slot, tk0, kvh); if (v00) x00 += sb0; if (v10) x10 += sb0; }
                            if (v01 || v11) { float sb1 = dec_slot_bias(a, cur_slot, tk1, kvh); if (v01) x01 += sb1; if (v11) x11 += sb1; }
                        }
                        if (tile_has_rel) {
                            if (v00) x00 += dec_tc_rel_bias(a, list0, p0, tk0);
                            if (v01) x01 += dec_tc_rel_bias(a, list0, p0, tk1);
                            if (v10) x10 += dec_tc_rel_bias(a, list1, p1, tk0);
                            if (v11) x11 += dec_tc_rel_bias(a, list1, p1, tk1);
                        }
                        s_v[nt][0] = x00; s_v[nt][1] = x01; s_v[nt][2] = x10; s_v[nt][3] = x11;
                        bmax0 = fmaxf(bmax0, fmaxf(x00, x01));
                        bmax1 = fmaxf(bmax1, fmaxf(x10, x11));
                    }
                    bmax0 = fmaxf(bmax0, __shfl_xor_sync(0xffffffffu, bmax0, 1));
                    bmax0 = fmaxf(bmax0, __shfl_xor_sync(0xffffffffu, bmax0, 2));
                    bmax1 = fmaxf(bmax1, __shfl_xor_sync(0xffffffffu, bmax1, 1));
                    bmax1 = fmaxf(bmax1, __shfl_xor_sync(0xffffffffu, bmax1, 2));

                    bool seen0 = dec_live(l0), has0 = !dec_neg_inf_bits(bmax0);
                    float next0 = seen0 ? (has0 ? fmaxf(m0, bmax0) : m0) : bmax0;
                    float corr0 = (seen0 && has0) ? dec_exp2(m0 - next0) : (seen0 ? 1.0f : 0.0f);
                    m0 = next0;
                    bool seen1 = dec_live(l1), has1 = !dec_neg_inf_bits(bmax1);
                    float next1 = seen1 ? (has1 ? fmaxf(m1, bmax1) : m1) : bmax1;
                    float corr1 = (seen1 && has1) ? dec_exp2(m1 - next1) : (seen1 ? 1.0f : 0.0f);
                    m1 = next1;

                    #pragma unroll
                    for (u32 dn = 0u; dn < 8u; dn++) {
                        acc[dn][0] *= corr0; acc[dn][1] *= corr0;
                        acc[dn][2] *= corr1; acc[dn][3] *= corr1;
                    }

                    u32 p_frag[2][4];
                    float ls0 = 0.0f, ls1 = 0.0f;
                    #pragma unroll
                    for (u32 nt = 0u; nt < 4u; nt++) {
                        float p00 = (!dec_neg_inf_bits(s_v[nt][0])) ? dec_exp2(s_v[nt][0] - next0) : 0.0f;
                        float p01 = (!dec_neg_inf_bits(s_v[nt][1])) ? dec_exp2(s_v[nt][1] - next0) : 0.0f;
                        float p10 = (!dec_neg_inf_bits(s_v[nt][2])) ? dec_exp2(s_v[nt][2] - next1) : 0.0f;
                        float p11 = (!dec_neg_inf_bits(s_v[nt][3])) ? dec_exp2(s_v[nt][3] - next1) : 0.0f;
                        ls0 += p00 + p01;
                        ls1 += p10 + p11;
                        u32 kk = nt >> 1u;
                        u32 off = (nt & 1u) * 2u;
#if __CUDA_ARCH__ < 800
                        p_frag[kk][off] = dec_pack_bf16x2(p00 * DEC_P_SCALE, p01 * DEC_P_SCALE);
                        p_frag[kk][off + 1u] = dec_pack_bf16x2(p10 * DEC_P_SCALE, p11 * DEC_P_SCALE);
#else
                        p_frag[kk][off] = dec_pack_bf16x2(p00, p01);
                        p_frag[kk][off + 1u] = dec_pack_bf16x2(p10, p11);
#endif
                    }
                    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
                    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
                    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
                    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
                    l0 = fmaf(l0, corr0, ls0);
                    l1 = fmaf(l1, corr1, ls1);

                    #pragma unroll
                    for (u32 kk = 0u; kk < 2u; kk++) {
                        u32 r_lo = kk * 16u + 2u * t;
                        u32 r_hi = r_lo + 8u;
                        u32 r_lo0 = r_lo & 7u, r_lo1 = (r_lo + 1u) & 7u;
                        u32 r_hi0 = r_hi & 7u, r_hi1 = (r_hi + 1u) & 7u;
                        #pragma unroll
                        for (u32 dn = 0u; dn < 8u; dn++) {
                            u32 d = d_base + dn * 8u + g;
                            u32 c16 = d >> 4u;
                            u32 b16 = d & 15u;
                            u8 v00 = sm.v[buf][r_lo][((c16 ^ r_lo0) << 4u) + b16];
                            u8 v01 = sm.v[buf][r_lo + 1u][((c16 ^ r_lo1) << 4u) + b16];
                            u8 v10 = sm.v[buf][r_hi][((c16 ^ r_hi0) << 4u) + b16];
                            u8 v11 = sm.v[buf][r_hi + 1u][((c16 ^ r_hi1) << 4u) + b16];
                            u32 vb[2] = {
                                dec_e4m3x2_bf16x2(u16(v00) | (u16(v01) << 8u)),
                                dec_e4m3x2_bf16x2(u16(v10) | (u16(v11) << 8u)),
                            };
                            dec_mma_bf16(acc[dn], p_frag[kk], vb);
                        }
                    }
                }
                buf ^= 1u;
                prim::block_sync();
            }
        }

        if (mine0) {
            dec_tc_write_row(
                a, row_base + r0, kvh * gqa + q0 % gqa, sp, w_d, t, d_base, m0, l0, acc, 0u);
        }
        if (mine1) {
            dec_tc_write_row(
                a, row_base + r1, kvh * gqa + q1 % gqa, sp, w_d, t, d_base, m1, l1, acc, 1u);
        }
        if (si + 1u < rn) prim::block_sync();
    }
}
}  // namespace

#endif
