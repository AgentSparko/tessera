// CUDA Blackwell Tensor-Core sparse indexer + radix top-k for DeepSeek-V4.1.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "index_mx8.cuh"
#include "index_sel11.cuh"

#if defined(TESSERA_CUDA)

namespace {

struct alignas(16) DsIdxTcSmem {
    u16 k[2][32][136];
    u8 valid[2][32];
    float red[4][16];
};

// Tensor-Core scorer for id==128, ih%16==0 (4 warps per CTA).
TESSERA_FN void dsi_score_tc_sm(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off, u32 cand_len,
    u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt,
    DsIdxTcSmem& sm, u32 col_off = 0u, u32 sc_stride = 0u) {
    u32 stride = (sc_stride != 0u) ? sc_stride : max_cols;
    u32 lm = blockIdx.y;
    u32 c_begin = col_off + blockIdx.x * tile_cols;
    u32 c_end = min(c_begin + tile_cols, min(col_off + stride, max_cols));
    u32 m = m0 + lm;
    if (lm >= nm || m >= live_rows || c_begin >= c_end) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 s = (ragged != 0u) ? slots[m] : (m / live_ctx);
    u32 p = (ragged != 0u) ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
    float* sc_dst = scores + u64(lm) * u64(stride);
    if (klen == 0u || (has_cand == 0u && c_begin >= klen)) {
        if (has_cand != 0u) {
            for (u32 c = c_begin + tid; c < c_end; c += DS_IDX_SCORE_THREADS) {
                sc_dst[c - col_off] = attn_neg_inf();
            }
        }
        return;
    }
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    u32 c_lim = (has_cand != 0u) ? c_end : min(c_end, klen);
    if (has_cand != 0u) {
        u32 cb0 = c_begin / bs;
        u32 cb1 = min((c_end + bs - 1u) / bs, cand_len);
        u32 last = c_begin;
        for (u32 cb = cb0 + tid; cb < cb1; cb += DS_IDX_SCORE_THREADS) {
            u32 b = cand[c_row + cb];
            if (b != 0xFFFFFFFFu && u64(b) * u64(bs) < u64(klen)) {
                last = max(last, min((cb + 1u) * bs, c_end));
            }
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) last = max(last, __shfl_xor_sync(0xFFFFFFFFu, last, o));
        if (lane == 0u) sm.red[warp][0] = __uint_as_float(last);
        prim::block_sync();
        c_lim = max(max(__float_as_uint(sm.red[0][0]), __float_as_uint(sm.red[1][0])),
                    max(__float_as_uint(sm.red[2][0]), __float_as_uint(sm.red[3][0])));
        if (c_lim < c_end) {
            for (u32 c = c_lim + tid; c < c_end; c += DS_IDX_SCORE_THREADS) {
                sc_dst[c - col_off] = attn_neg_inf();
            }
        }
        if (c_lim <= c_begin) return;
        prim::block_sync();
    }

    u32 rg = lane >> 2u, t = lane & 3u, col = t << 1u;
    u32 h_part = (ih >= 32u) ? (warp & 1u) : 0u;
    u32 k_half = warp >> 1u;
    u32 h_step = (ih >= 32u) ? 32u : 16u;
    u32 qr[8][4];
    float w0 = 0.0f, w8 = 0.0f;
    u64 qbase0 = u64(m) * u64(ih) * 128ull + u64(h_part * 16u) * 128ull;
    u64 qr0 = qbase0 + u64(rg) * 128ull;
    u64 qr8 = qbase0 + u64(rg + 8u) * 128ull;
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 k0 = ks * 16u + col;
        u32 k8 = k0 + 8u;
        qr[ks][0] = dsi_ld_bf16x2(q, qr0 + k0, q_fmt);
        qr[ks][1] = dsi_ld_bf16x2(q, qr8 + k0, q_fmt);
        qr[ks][2] = dsi_ld_bf16x2(q, qr0 + k8, q_fmt);
        qr[ks][3] = dsi_ld_bf16x2(q, qr8 + k8, q_fmt);
    }
    w0 = dsi_ld_f(w, u64(m) * u64(ih) + h_part * 16u + rg, w_fmt);
    w8 = dsi_ld_f(w, u64(m) * u64(ih) + h_part * 16u + rg + 8u, w_fmt);

    auto load_tile = [&](u32 st, u32 j0) {
        u32 kr = tid >> 3u;
        u32 c8 = tid & 7u;
#pragma unroll 1
        for (u32 rep = 0u; rep < 2u; rep++) {
            u32 row_k = kr + rep * 16u;
            u32 cc = j0 + row_k;
            u32 tok = 0u;
            bool ok = (cc < c_lim) && dsi_resolve_col(cc, klen, has_cand, cand, c_row, cand_len, bs, tok);
            if (c8 == 0u) sm.valid[st][row_k] = ok ? 1u : 0u;
            u32* d = reinterpret_cast<u32*>(sm.k[st][row_k]) + c8 * 8u;
            if (ok) {
                u64 prow = dsi_krow(ragged, pt, s, tok, ratio, ctx_param, pshift);
                dsi_load_k16_bf16(k_buf, d, prow, c8, kd, k_fmt);
            } else {
                *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(d + 4u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u) + k_half * 16u;
    u32 kcol = ((lane >> 3u) & 1u) * 8u;
    u32 st = 0u;
    load_tile(0u, c_begin);
    prim::block_sync();

    for (u32 j0 = c_begin; j0 < c_lim; j0 += 32u) {
        u32 nst = st ^ 1u;
        bool has_next = (j0 + 32u < c_lim);
        if (has_next) load_tile(nst, j0 + 32u);

        float s0[4] = {}, s1[4] = {};
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
            u32 b[4];
            attn_ldm_x4(b, &sm.k[st][krow0][ks * 16u + kcol]);
            attn_mma<true>(s0, qr[ks], b);
            attn_mma<true>(s1, qr[ks], b + 2u);
        }
        float acc[4];
        dsi_relu_pair(acc + 0u, s0, w0, w8);
        dsi_relu_pair(acc + 2u, s1, w0, w8);

#pragma unroll 1
        for (u32 h0 = h_step + h_part * 16u; h0 < ih; h0 += h_step) {
            u64 hb = u64(m) * u64(ih) * 128ull + u64(h0) * 128ull;
            float t0[4] = {}, t1[4] = {};
#pragma unroll 1
            for (u32 ks = 0u; ks < 8u; ks++) {
                u32 k0 = ks * 16u + col;
                u32 k8 = k0 + 8u;
                u32 qh[4] = {
                    dsi_ld_bf16x2(q, hb + u64(rg) * 128ull + k0, q_fmt),
                    dsi_ld_bf16x2(q, hb + u64(rg + 8u) * 128ull + k0, q_fmt),
                    dsi_ld_bf16x2(q, hb + u64(rg) * 128ull + k8, q_fmt),
                    dsi_ld_bf16x2(q, hb + u64(rg + 8u) * 128ull + k8, q_fmt)
                };
                u32 b[4];
                attn_ldm_x4(b, &sm.k[st][krow0][ks * 16u + kcol]);
                attn_mma<true>(t0, qh, b);
                attn_mma<true>(t1, qh, b + 2u);
            }
            float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
            float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
            dsi_relu_pair_acc(acc + 0u, t0, hw0, hw8, false);
            dsi_relu_pair_acc(acc + 2u, t1, hw0, hw8, false);
        }

        // Reduce across 8 row-groups within each warp.
        bool hi1 = (rg & 1u) != 0u;
        float p0 = (hi1 ? acc[2] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[2], 4u);
        float p1 = (hi1 ? acc[3] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[3], 4u);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8u);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8u);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16u);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16u);
        if (rg < 2u) {
            u32 kidx = (rg << 3u) + (t << 1u);
            sm.red[warp][kidx] = p0;
            sm.red[warp][kidx + 1u] = p1;
        }
        prim::block_sync();
        if (tid < 32u) {
            u32 cc = j0 + tid;
            if (cc < c_lim) {
                if (sm.valid[st][tid] != 0u) {
                    u32 kh = tid >> 4u;
                    u32 ki = tid & 15u;
                    float v = sm.red[kh * 2u][ki];
                    if (ih >= 32u) v += sm.red[kh * 2u + 1u][ki];
                    sc_dst[cc - col_off] = v;
                } else {
                    sc_dst[cc - col_off] = attn_neg_inf();
                }
            }
        }
        if (has_next) prim::block_sync();
        st = nst;
    }
}

TESSERA_FN void dsi_score_tc(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off, u32 cand_len,
    u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt,
    u32 col_off = 0u, u32 sc_stride = 0u) {
    __shared__ DsIdxTcSmem sm;
    dsi_score_tc_sm(q, w, k_buf, cand, slots, positions, scores, pt, m0, nm, live_rows, seqs,
                    live_ctx, max_cols, tile_cols, ih, ratio, kd, has_cand, cand_stride, cand_off,
                    cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt, sm, col_off,
                    sc_stride);
}

// Scalar scorer for arbitrary shapes.
TESSERA_FN void dsi_score_gen(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ih, u32 id, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off,
    u32 cand_len, u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt,
    u32 col_off = 0u, u32 sc_stride = 0u) {
    u32 stride = (sc_stride != 0u) ? sc_stride : max_cols;
    u32 lm = blockIdx.y, c = col_off + blockIdx.x * DS_IDX_SCORE_THREADS + threadIdx.x, m = m0 + lm;
    if (lm >= nm || m >= live_rows || c >= min(col_off + stride, max_cols)) return;
    u64 out_off = u64(lm) * u64(stride) + u64(c - col_off);
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) { if (has_cand) scores[out_off] = attn_neg_inf(); return; }
    u32 klen = (p + 1u) / ratio, tok = 0u;
    if (!has_cand && c >= klen) return;
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    if (!dsi_resolve_col(c, klen, has_cand, cand, c_row, cand_len, bs, tok)) { scores[out_off] = attn_neg_inf(); return; }
    u64 k_base = dsi_krow(ragged, pt, s, tok, ratio, ctx_param, pshift) * u64(kd);
    u64 q_base = u64(m) * u64(ih * id), w_base = u64(m) * u64(ih);
    float tot = 0.0f;
    for (u32 h = 0u; h < ih; h++) {
        u64 qh = q_base + u64(h) * u64(id); float dot = 0.0f;
        for (u32 d = 0u; d < id; d++) {
            float kv;
            if (k_fmt == 4u) {
                u64 o = k_base + d; const u8* pb = static_cast<const u8*>(k_buf) + (o >> 4u) * 9ull;
                u32 sub = u32(o & 15u), b = pb[1u + (sub >> 1u)];
                kv = prim::from_e2m1((sub & 1u) ? (b >> 4u) : (b & 0xFu)) * mma::e4m3_to_f32(pb[0]);
            } else kv = dsi_ld_f(k_buf, k_base + d, k_fmt);
            dot += dsi_ld_f(q, qh + d, q_fmt) * kv;
        }
        if (dot > 0.0f) tot += dot * dsi_ld_f(w, w_base + h, w_fmt);
    }
    scores[out_off] = tot;
}

// 4-pass 8-bit MSB radix top-k selection + ascending bitonic sort.
template <bool KNOWN_VALID, typename FetchVal, typename FetchId>
TESSERA_FN void dsi_radix_topk(
    u32 count, u32 limit_k, u32* dst, u32 tid,
    u32 hist[256], u32 s_scan[8], u32 s_pick[DS_IDX_MAX_PICK],
    u32& s_prefix, u32& s_rem, u32& s_valid, FetchVal fetch_val, FetchId fetch_id) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 n_valid = count;
    if (!KNOWN_VALID) {
        if (tid == 0u) s_valid = 0u;
        prim::block_sync();
        // Count valid (non -inf) entries.
        u32 my_v = 0u;
        for (u32 i = tid; i < count; i += DS_IDX_SEL_THREADS) {
            if (fetch_val(i) != attn_neg_inf()) my_v++;
        }
        for (u32 o = 16u; o > 0u; o >>= 1u) my_v += __shfl_xor_sync(0xFFFFFFFFu, my_v, o);
        if (lane == 0u) s_scan[warp] = my_v;
        prim::block_sync();
        if (tid == 0u) {
            u32 tot = 0u;
            for (u32 w = 0u; w < 8u; w++) tot += s_scan[w];
            s_valid = tot;
        }
        prim::block_sync();
        n_valid = s_valid;
    }
    if (n_valid == 0u) return;
    u32 take = min(n_valid, limit_k);
    auto compact_hit = [&](bool hit, u32 i, u32& cnt) {
        dsi_tile_compact(hit, hit ? fetch_id(i) : 0u, take, s_pick, s_scan, tid, cnt);
    };
    if (n_valid <= limit_k) {
        if (KNOWN_VALID) {
            for (u32 i = tid; i < take; i += DS_IDX_SEL_THREADS) s_pick[i] = fetch_id(i);
            prim::block_sync();
        } else {
            u32 cnt = 0u;
            for (u32 i0 = 0u; i0 < count; i0 += DS_IDX_SEL_THREADS) {
                u32 i = i0 + tid;
                bool ok = (i < count) && (fetch_val(i) != attn_neg_inf());
                compact_hit(ok, i, cnt);
            }
        }
    } else {
        if (tid == 0u) {
            s_prefix = 0u;
            s_rem = take;
        }
        prim::block_sync();
        for (u32 pass = 0u; pass < 4u; pass++) {
            u32 shift = 24u - pass * 8u;
            u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
            hist[tid] = 0u;
            prim::block_sync();
            u32 pref = s_prefix;
            for (u32 i0 = 0u; i0 < count; i0 += DS_IDX_SEL_THREADS) {
                u32 i = i0 + tid;
                bool ok = false;
                u32 bkt = 0u;
                if (i < count) {
                    float v = fetch_val(i);
                    if (v != attn_neg_inf()) {
                        u32 k = dsi_f32_order(v);
                        if ((k & mask) == pref) {
                            ok = true;
                            bkt = (k >> shift) & 0xFFu;
                        }
                    }
                }
                u32 active = __ballot_sync(0xFFFFFFFFu, ok);
                if (ok) {
                    u32 eq = __match_any_sync(active, bkt);
                    if (lane == (__ffs(eq) - 1u)) atomicAdd(&hist[bkt], __popc(eq));
                }
            }
            prim::block_sync();
            u32 c = hist[255u - tid];
            u32 wsum = c;
#pragma unroll
            for (u32 o = 1u; o < 32u; o <<= 1u) {
                u32 v = __shfl_up_sync(0xFFFFFFFFu, wsum, o);
                if (lane >= o) wsum += v;
            }
            if (lane == 31u) s_scan[warp] = wsum;
            u32 rem = s_rem;
            prim::block_sync();
            u32 wb = 0u;
#pragma unroll
            for (u32 w = 0u; w < 8u; w++) if (w < warp) wb += s_scan[w];
            u32 incl = wb + wsum;
            u32 excl = incl - c;
            if (rem == 0u ? (tid == 0u) : (excl < rem && rem <= incl)) {
                s_prefix = pref | ((255u - tid) << shift);
                s_rem = (rem == 0u) ? 0u : (rem - excl);
            }
            prim::block_sync();
            if (s_rem == 0u) break;
        }
        u32 thr = s_prefix;
        u32 cnt = 0u;
        for (u32 pass = 0u; pass < 2u && cnt < take; pass++) {
            for (u32 i0 = 0u; i0 < count && cnt < take; i0 += DS_IDX_SEL_THREADS) {
                u32 i = i0 + tid;
                bool hit = false;
                if (i < count) {
                    float v = fetch_val(i);
                    if (v != attn_neg_inf()) {
                        u32 ord = dsi_f32_order(v);
                        hit = (pass == 0u) ? (ord > thr) : (ord == thr);
                    }
                }
                compact_hit(hit, i, cnt);
            }
        }
    }
    dsi_bitonic_sort(s_pick, take, tid);
    for (u32 i = tid; i < take; i += DS_IDX_SEL_THREADS) dst[i] = s_pick[i];
    prim::block_sync();
}

struct alignas(16) DsIdxSel8Smem {
    u32 hist[256], s_scan[8], s_scan2[8], s_scan3[8], s_pick[DS_IDX_MAX_PICK];
    u32 s_prefix, s_rem, s_valid, s_flags;
};

TESSERA_FN void dsi_select_sm(
    const float* scores, float* scores_mut, const u32* cand, const u32* slots, const u32* positions,
    u32* out, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs, u32 ragged,
    DsIdxSel8Smem& s8, u32 pre_done = 0u) {
    u32 lm = blockIdx.x, m = m0 + lm;
    if (lm >= nm || m >= live_rows) return;
    u32 tid = threadIdx.x, out_w = topk + ctopk;
    u32* dst = out + u64(m) * u64(out_w);
    if (pre_done == 0u) { for (u32 i = tid; i < out_w; i += DS_IDX_SEL_THREADS) dst[i] = 0xFFFFFFFFu; prim::block_sync(); }
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) return;
    u32 klen = (p + 1u) / ratio;
    if (klen == 0u) return;
    u32* hist = s8.hist, *s_pick = s8.s_pick;
    u32 (&s_scan)[8] = s8.s_scan, (&s_scan2)[8] = s8.s_scan2, (&s_scan3)[8] = s8.s_scan3;
    u32 &s_prefix = s8.s_prefix, &s_rem = s8.s_rem, &s_valid = s8.s_valid, &s_flags = s8.s_flags;

    const float* sc = scores + u64(lm) * u64(max_cols);
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    u32 n_cols = min(klen, max_cols);
    bool is_id = (has_cand == 0u);
    bool compact = (has_cand == 0u);
    bool pow2_bs = (bs & (bs - 1u)) == 0u;
    u32 bs_sh = pow2_bs ? (__ffs(bs) - 1u) : 0u;
    u32 bs_mask = bs - 1u;
    if (has_cand != 0u) {
        u32 clen = (max_cols + bs - 1u) / bs;
        u32 last = 0u, max_v1 = 0u, min_b1 = clen + 1u, id_ok = 1u;
        for (u32 cb = tid; cb < clen; cb += DS_IDX_SEL_THREADS) {
            u32 b = cand[c_row + cb];
            if (b != 0xFFFFFFFFu && u64(b) * u64(bs) < u64(klen)) {
                u32 in_blk = static_cast<u32>(min(u64(bs), u64(klen) - u64(b) * u64(bs)));
                last = max(last, min(cb * bs + in_blk, max_cols));
                max_v1 = max(max_v1, cb + 1u);
                if (in_blk < bs) min_b1 = min(min_b1, cb + 1u);
                if (b != cb) id_ok = 0u;
            } else {
                min_b1 = min(min_b1, cb + 1u);
                if (u64(cb) * u64(bs) < u64(klen)) id_ok = 0u;
            }
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) {
            last = max(last, __shfl_xor_sync(0xFFFFFFFFu, last, o));
            max_v1 = max(max_v1, __shfl_xor_sync(0xFFFFFFFFu, max_v1, o));
            min_b1 = min(min_b1, __shfl_xor_sync(0xFFFFFFFFu, min_b1, o));
            id_ok &= __shfl_xor_sync(0xFFFFFFFFu, id_ok, o);
        }
        if ((tid & 31u) == 0u) {
            u32 w = tid >> 5u;
            s_scan[w] = last; s_scan2[w] = max_v1; s_scan3[w] = (min_b1 << 1u) | id_ok;
        }
        prim::block_sync();
        if (tid == 0u) {
            u32 mx = 0u, mv = 0u, mb = clen + 1u, id_all = 1u;
            for (u32 w = 0u; w < 8u; w++) {
                mx = max(mx, s_scan[w]); mv = max(mv, s_scan2[w]);
                mb = min(mb, s_scan3[w] >> 1u); id_all &= (s_scan3[w] & 1u);
            }
            s_valid = mx; s_flags = id_all | ((mb >= mv) ? 2u : 0u);
        }
        prim::block_sync();
        n_cols = s_valid; is_id = (s_flags & 1u) != 0u; compact = (s_flags & 2u) != 0u;
    }

    auto cand_id = [&](u32 c) -> u32 {
        if (is_id) return c;
        u32 cb = pow2_bs ? (c >> bs_sh) : (c / bs), rem = pow2_bs ? (c & bs_mask) : (c % bs);
        return cand[c_row + cb] * bs + rem;
    };
    if (pre_done == 0u) {
        if (is_id && n_cols <= topk) {
            for (u32 i = tid; i < n_cols; i += DS_IDX_SEL_THREADS) dst[i] = i;
            prim::block_sync();
        } else if (n_cols > 0u) {
            if (compact) {
                dsi_radix_topk<true>(n_cols, topk, dst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                    [&](u32 c) { return sc[c]; }, cand_id);
            } else {
                dsi_radix_topk<false>(n_cols, topk, dst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                    [&](u32 c) {
                        u32 cb = pow2_bs ? (c >> bs_sh) : (c / bs), rem = pow2_bs ? (c & bs_mask) : (c % bs);
                        u32 b = cand[c_row + cb];
                        return (b == 0xFFFFFFFFu || u64(b) * u64(bs) + u64(rem) >= u64(klen)) ? attn_neg_inf() : sc[c];
                    }, cand_id);
            }
        }
    }

    if (ctopk > 0u) {
        u32 nblk = (klen + bs - 1u) / bs;
        u32* cdst = dst + topk;
        if (nblk <= ctopk) {
            for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) cdst[b] = b;
        } else if (pre_done != 0u) {
            dsi_radix_topk<true>(
                nblk, ctopk, cdst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                [&](u32 b) { return sc[b]; }, [&](u32 b) { return b; });
        } else if (scores_mut != nullptr && bs >= 2u) {
            float* scm = scores_mut + u64(lm) * u64(max_cols);
            dsi_reduce_blk_max(sc, scm, n_cols, nblk, bs, true, tid);
            dsi_radix_topk<true>(
                nblk, ctopk, cdst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                [&](u32 b) { return scm[b]; }, [&](u32 b) { return b; });
        } else {
            dsi_radix_topk<true>(
                nblk, ctopk, cdst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                [&](u32 b) {
                    if (b + 1u == nblk) return __uint_as_float(0x7F800000u);
                    float mx = attn_neg_inf();
                    for (u32 o = 0u; o < bs; o++) {
                        u32 j = b * bs + o;
                        if (j < n_cols) mx = fmaxf(mx, sc[j]);
                    }
                    return mx;
                },
                [&](u32 b) { return b; });
        }
    }
}

TESSERA_FN void dsi_select(const float* scores, float* scores_mut, const u32* cand, const u32* slots, const u32* positions, u32* out, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs, u32 ragged, u32 pre_done = 0u) {
    __shared__ DsIdxSel8Smem s8;
    dsi_select_sm(scores, scores_mut, cand, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged, s8, pre_done);
}

template <bool ALLOW_M5>
TESSERA_FN u32 dsi_run_sel11(
    u32 mode, float* scores, const u32* slots, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 bs, u32 ragged, DsIdxSel11Smem& s11) {
    u32 done = 0u;
    if constexpr (ALLOW_M5) {
        if (mode == 5u) done = dsi_select_11b<true>(scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, bs, ragged, s11);
    }
    if (done == 0u) done = dsi_select_11b<false>(scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, bs, ragged, s11);
    return done;
}

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
TESSERA_FN bool dsi_nvf4_need_full(
    const u32* slots, const u32* positions, u32 m0, u32 nm, u32 live_rows,
    u32 seqs, u32 live_ctx, u32 ratio, u32 ragged, u32 lm) {
    u32 r0 = lm & ~7u, nr = (r0 < nm) ? min(nm - r0, 8u) : 0u, s0 = 0xFFFFFFFFu;
    bool same = true;
    for (u32 i = 0u; i < nr && (m0 + r0 + i) < live_rows; i++) {
        u32 mi = m0 + r0 + i, si = ragged ? slots[mi] : (mi / live_ctx), pi = ragged ? positions[mi] : (mi % live_ctx);
        if (si < seqs && pi < live_ctx && ((pi + 1u) / ratio) > 0u) {
            if (s0 == 0xFFFFFFFFu) s0 = si; else if (si != s0) same = false;
        }
    }
    return !same && lm < nm && (m0 + lm) < live_rows;
}
#endif

}  // namespace

#define DSI_BATCH_ARGS                                                                             \
    const void* q, const void* w, const void* k_buf, const u32* cand,                              \
    const u32* slots, const u32* positions, u32* out, float* scores, const u32* pt,                \
    u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,                 \
    u32 tile_cols, u32 ih, u32 id, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 has_cand,           \
    u32 cand_stride, u32 cand_off, u32 cand_len, u32 bs, u32 ragged, u32 ctx_param,                \
    u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt

#define DSI_GEN_BRANCH(CAND, HC, CS, COF, CL, CO, SS)                                              \
    if (mode == 1u) {                                                                              \
        dsi_score_gen(q, w, k_buf, CAND, slots, positions, scores, pt, m0, nm, live_rows, seqs,    \
                      live_ctx, max_cols, ih, id, ratio, kd, HC, CS, COF, CL, bs, ragged,          \
                      ctx_param, pshift, q_fmt, w_fmt, k_fmt, CO, SS);                             \
        return;                                                                                    \
    }

#define DSI_BATCH_DEF(NAME, SCORE_CALL, GEN_BRANCH, ALLOW_M5)                                      \
    extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void NAME(DSI_BATCH_ARGS) {        \
        (void)id;                                                                                  \
        if (mode == 0u) { SCORE_CALL; return; }                                                    \
        GEN_BRANCH                                                                                 \
        u32 done = 0u;                                                                             \
        if (mode == 3u || (ALLOW_M5 && mode == 5u)) {                                              \
            extern __shared__ uint4 dsi_raw_smem[];                                                \
            done = dsi_run_sel11<ALLOW_M5>(mode, scores, slots, positions, out, m0, nm, live_rows, \
                seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, bs, ragged,                \
                *reinterpret_cast<DsIdxSel11Smem*>(dsi_raw_smem));                                 \
            if (done == 2u) return;                                                                \
        }                                                                                          \
        dsi_select(scores, scores, cand, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, \
                   max_cols, ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged, done);\
    }

constexpr u32 DSI_MIN_BLK = 2u;

#define DSI_TILED_DEF(NAME, SCORE_CALL, GEN_BRANCH)                                                \
    extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS, DSI_MIN_BLK) void NAME(            \
        DSI_BATCH_ARGS, u32 col_off, u32 sc_stride) {                                              \
        (void)id; (void)cand; (void)has_cand; (void)cand_stride; (void)cand_off; (void)cand_len;   \
        extern __shared__ uint4 dsi_raw_smem[];                                                    \
        static_assert(sizeof(DsIdxTcSmem) <= DSI_SEL11_SMEM, "tc smem");                           \
        if (mode == 0u) { SCORE_CALL; return; }                                                    \
        GEN_BRANCH                                                                                 \
        dsi_select_tiled(scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx,         \
            max_cols, col_off, sc_stride, ratio, topk, ctopk, bs, ragged,                          \
            *reinterpret_cast<DsIdxSel11Smem*>(dsi_raw_smem));                                     \
    }

#define DSI_BATCH_ENTRY(NAME, SCORE_CALL)                                                          \
    DSI_BATCH_DEF(NAME, SCORE_CALL, DSI_GEN_BRANCH(cand, has_cand, cand_stride, cand_off, cand_len, 0u, 0u), false)
#define DSI_BATCH_MX8_ENTRY(NAME, SCORE_CALL) DSI_BATCH_DEF(NAME, SCORE_CALL, , true)
#define DSI_TILED_ENTRY(NAME, SCORE_CALL)                                                          \
    DSI_TILED_DEF(NAME, SCORE_CALL, DSI_GEN_BRANCH(nullptr, 0u, 0u, 0u, 0u, col_off, sc_stride))
#define DSI_TILED_MX8_ENTRY(NAME, SCORE_CALL) DSI_TILED_DEF(NAME, SCORE_CALL, )

#define DSI_TC_CALL(M0, CO, SS)                                                                    \
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt, M0, nm, live_rows, seqs,         \
                 live_ctx, max_cols, tile_cols, ih, ratio, kd, has_cand, cand_stride, cand_off,    \
                 cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt, CO, SS)

#define DSI_TILED_TC_CALL(M0, CO, SS)                                                              \
    dsi_score_tc_sm(q, w, k_buf, nullptr, slots, positions, scores, pt, M0, nm, live_rows, seqs,   \
                    live_ctx, max_cols, tile_cols, ih, ratio, kd, 0u, 0u, 0u, 0u, bs, ragged,      \
                    ctx_param, pshift, q_fmt, w_fmt, k_fmt,                                        \
                    *reinterpret_cast<DsIdxTcSmem*>(dsi_raw_smem), CO, SS)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DSI_MX8_CALL(M0, CO, SS)                                                                   \
    dsi_score_mx8(q, w, k_buf, slots, positions, scores, pt, M0, nm, live_rows, seqs, live_ctx,    \
                  max_cols, tile_cols, ih, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt,     \
                  k_fmt, CO, SS)
#define DSI_TILED_MX8_CALL(M0, CO, SS) DSI_MX8_CALL(M0, CO, SS)
#define DSI_CAND_MX8_CALL(M0)                                                                      \
    dsi_score_cand_mx8(q, w, k_buf, cand, slots, positions, scores, pt, M0, nm, live_rows, seqs,   \
                       live_ctx, max_cols, tile_cols, ih, ratio, kd, cand_stride, cand_off,        \
                       cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt)
#define DSI_BATCH_MX8_DEF DSI_BATCH_MX8_ENTRY
#define DSI_TILED_MX8_DEF DSI_TILED_MX8_ENTRY
#else
#define DSI_MX8_CALL(M0, CO, SS) DSI_TC_CALL(M0, CO, SS)
#define DSI_TILED_MX8_CALL(M0, CO, SS) DSI_TILED_TC_CALL(M0, CO, SS)
#define DSI_CAND_MX8_CALL(M0) DSI_TC_CALL(M0, 0u, 0u)
#define DSI_BATCH_MX8_DEF DSI_BATCH_ENTRY
#define DSI_TILED_MX8_DEF DSI_TILED_ENTRY
#endif

#if !defined(DSI_ONLY) || defined(DSI_ONLY_BATCH_TC)
DSI_BATCH_ENTRY(tessera_ds41_idx_batch, DSI_TC_CALL(m0, 0u, 0u))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_BATCH_MX8)
DSI_BATCH_MX8_DEF(tessera_ds41_idx_batch_mx8, DSI_MX8_CALL(m0, 0u, 0u))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_BATCH_CAND_MX8)
DSI_BATCH_MX8_DEF(tessera_ds41_idx_batch_cand_mx8, DSI_CAND_MX8_CALL(m0))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_TILED_TC)
DSI_TILED_ENTRY(tessera_dsi_tiled_tc, DSI_TILED_TC_CALL(m0, col_off, sc_stride))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_TILED_MX8)
DSI_TILED_MX8_DEF(tessera_dsi_tiled_mx8, DSI_TILED_MX8_CALL(m0, col_off, sc_stride))
#endif

#if !defined(DSI_ONLY) || defined(DSI_ONLY_BATCH_NVF4)
extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS, DSI_MIN_BLK) void tessera_dsi_batch_nvf4(DSI_BATCH_ARGS) {
    (void)ih; (void)id; (void)cand_len; (void)k_fmt;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ uint4 dsi_raw[];
    if (mode == 0u || mode == 4u) {
        dsi_score_nvf4<false>(q, w, k_buf, slots, positions, scores, pt, m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, mode == 4u, *reinterpret_cast<DsIdxNvf4Smem*>(dsi_raw));
        return;
    }
    static_assert(DSI_SEL11_SMEM + sizeof(DsIdxNvf4Stage) <= DSI_NVF4_SMEM, "nvf4 sel+stage");
    static_assert(sizeof(DsIdxNvf4Smem) <= DSI_NVF4_SMEM && sizeof(DsIdxSel8Smem) <= DSI_NVF4_SMEM, "nvf4 smem");
    auto& s11 = *reinterpret_cast<DsIdxSel11Smem*>(dsi_raw);
    auto& st = *reinterpret_cast<DsIdxNvf4Stage*>(reinterpret_cast<u8*>(dsi_raw) + DSI_SEL11_SMEM);
    u32 lm = blockIdx.x, done = 0u;
    bool need_full = dsi_nvf4_need_full(slots, positions, m0, nm, live_rows, seqs, live_ctx, ratio, ragged, lm);
    if (!need_full && mode == 6u) {
        if (dsi_select_o16_nvf4(q, w, k_buf, pt, scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, kd, topk, ctopk, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, s11, st)) return;
        need_full = true;
    }
    if (need_full) {
        prim::block_sync();
        u32 m = m0 + lm, sl = ragged ? slots[m] : (m / live_ctx), pm = ragged ? positions[m] : (m % live_ctx);
        u32 kl = (sl < seqs && pm < live_ctx) ? min((pm + 1u) / ratio, max_cols) : 0u;
        if (kl > 0u) dsi_nvf4_rescore(q, w, k_buf, pt, m, sl, kl, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, st, nullptr, scores + u64(lm) * u64(max_cols), kl, 2u);
        if (mode != 2u) { done = dsi_select_11b<false>(scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, bs, ragged, s11); if (done == 2u) return; }
    } else if (mode == 3u || mode == 5u) {
        done = dsi_run_sel11<true>(mode, scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, bs, ragged, s11);
        if (done == 2u) return;
    }
    prim::block_sync();
    dsi_select_sm(scores, scores, cand, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged, *reinterpret_cast<DsIdxSel8Smem*>(dsi_raw), done);
#else
    (void)q; (void)w; (void)k_buf; (void)cand; (void)slots; (void)positions; (void)out; (void)scores; (void)pt; (void)mode; (void)m0; (void)nm; (void)live_rows; (void)seqs; (void)live_ctx; (void)max_cols; (void)tile_cols; (void)ratio; (void)kd; (void)topk; (void)ctopk; (void)has_cand; (void)cand_stride; (void)cand_off; (void)bs; (void)ragged; (void)ctx_param; (void)pshift; (void)q_fmt; (void)w_fmt;
#endif
}
#endif

#if !defined(DSI_ONLY) || defined(DSI_ONLY_TILED_NVF4)
extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS, DSI_MIN_BLK) void tessera_dsi_tiled_nvf4(DSI_BATCH_ARGS, u32 col_off, u32 sc_stride) {
    (void)ih; (void)id; (void)cand; (void)has_cand; (void)cand_stride; (void)cand_off; (void)cand_len; (void)k_fmt;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ uint4 dsi_raw[];
    if (mode == 0u) {
        dsi_score_nvf4<true>(q, w, k_buf, slots, positions, scores, pt, m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, false, *reinterpret_cast<DsIdxNvf4Smem*>(dsi_raw), col_off, sc_stride);
        return;
    }
    auto& s11 = *reinterpret_cast<DsIdxSel11Smem*>(dsi_raw);
    auto& st = *reinterpret_cast<DsIdxNvf4Stage*>(reinterpret_cast<u8*>(dsi_raw) + DSI_SEL11_SMEM);
    u32 lm = blockIdx.x;
    if (dsi_nvf4_need_full(slots, positions, m0, nm, live_rows, seqs, live_ctx, ratio, ragged, lm)) {
        prim::block_sync();
        u32 m = m0 + lm, sl = ragged ? slots[m] : (m / live_ctx), pm = ragged ? positions[m] : (m % live_ctx);
        u32 kl = (sl < seqs && pm < live_ctx) ? min((pm + 1u) / ratio, max_cols) : 0u;
        if (kl > col_off) {
            u32 tlen = min(kl - col_off, sc_stride);
            dsi_nvf4_rescore(q, w, k_buf, pt, m, sl, kl, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, st, nullptr, scores + u64(lm) * u64(sc_stride), tlen, 2u, col_off);
        }
    }
    prim::block_sync();
    dsi_select_tiled(scores, slots, positions, out, m0, nm, live_rows, seqs, live_ctx, max_cols, col_off, sc_stride, ratio, topk, ctopk, bs, ragged, s11);
#else
    (void)q; (void)w; (void)k_buf; (void)slots; (void)positions; (void)out; (void)scores; (void)pt; (void)mode; (void)m0; (void)nm; (void)live_rows; (void)seqs; (void)live_ctx; (void)max_cols; (void)tile_cols; (void)ratio; (void)kd; (void)topk; (void)ctopk; (void)bs; (void)ragged; (void)ctx_param; (void)pshift; (void)q_fmt; (void)w_fmt; (void)col_off; (void)sc_stride;
#endif
}
#endif

#define DSI_SCORE_ENTRY(NAME, THREADS, CALL)                                                       \
    extern "C" __global__ __launch_bounds__(THREADS) void NAME(                                    \
        const void* q, const void* w, const void* k_buf, const u32* cand,                          \
        const u32* slots, const u32* positions, float* scores, const u32* pt,                      \
        u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,                \
        u32 ih, u32 id, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off,            \
        u32 cand_len, u32 bs, u32 ragged, u32 ctx_param, u32 pshift,                               \
        u32 q_fmt, u32 w_fmt, u32 k_fmt) {                                                         \
        CALL;                                                                                      \
    }

#if !defined(DSI_ONLY) || defined(DSI_ONLY_SCORE_TC)
DSI_SCORE_ENTRY(tessera_ds41_idx_score_tc, DS_IDX_SCORE_THREADS, DSI_TC_CALL(0u, 0u, 0u))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_SCORE_GEN)
DSI_SCORE_ENTRY(tessera_ds41_idx_score_gen, DS_IDX_SCORE_THREADS, dsi_score_gen(q, w, k_buf, cand, slots, positions, scores, pt, 0u, nm, live_rows, seqs, live_ctx, max_cols, ih, id, ratio, kd, has_cand, cand_stride, cand_off, cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_SCORE_MX8)
DSI_SCORE_ENTRY(tessera_ds41_idx_score_mx8, DS_IDX_MX8_THREADS, DSI_MX8_CALL(0u, 0u, 0u))
#endif
#if !defined(DSI_ONLY) || defined(DSI_ONLY_SCORE_CAND_MX8)
DSI_SCORE_ENTRY(tessera_ds41_idx_score_cand_mx8, DS_IDX_MX8_THREADS, DSI_CAND_MX8_CALL(0u))
#endif

#if !defined(DSI_ONLY) || defined(DSI_ONLY_SELECT)
extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void tessera_ds41_idx_select(const float* scores, const u32* cand, const u32* slots, const u32* positions, u32* out, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs, u32 ragged) {
    dsi_select(scores, nullptr, cand, slots, positions, out, 0u, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged);
}
#endif

#endif
