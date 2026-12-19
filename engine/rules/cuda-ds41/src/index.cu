// CUDA Blackwell Tensor-Core sparse indexer + radix top-k for DeepSeek-V4.1.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "index_mx8.cuh"

#if defined(TESSERA_CUDA)

namespace {

struct alignas(16) DsIdxTcSmem {
    u16 k[2][32][136];
    u8 valid[2][32];
    float red[4][16];
};

// Tensor-Core scorer for id==128, ih%16==0 (4 warps per CTA).
TESSERA_FN void dsi_score_tc(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off, u32 cand_len,
    u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {
    __shared__ DsIdxTcSmem sm;
    u32 lm = blockIdx.y;
    u32 c_begin = blockIdx.x * tile_cols;
    u32 c_end = min(c_begin + tile_cols, max_cols);
    u32 m = m0 + lm;
    if (lm >= nm || m >= live_rows || c_begin >= c_end) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 s = (ragged != 0u) ? slots[m] : (m / live_ctx);
    u32 p = (ragged != 0u) ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
    u64 sc_base = u64(lm) * u64(max_cols);
    if (klen == 0u || (has_cand == 0u && c_begin >= klen)) {
        if (has_cand != 0u) {
            for (u32 c = c_begin + tid; c < c_end; c += DS_IDX_SCORE_THREADS) {
                scores[sc_base + c] = attn_neg_inf();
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
                scores[sc_base + c] = attn_neg_inf();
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

        for (u32 h0 = h_step + h_part * 16u; h0 < ih; h0 += h_step) {
            u64 hb = u64(m) * u64(ih) * 128ull + u64(h0) * 128ull;
            u64 hr0 = hb + u64(rg) * 128ull;
            u64 hr8 = hb + u64(rg + 8u) * 128ull;
            float t0[4] = {}, t1[4] = {};
#pragma unroll
            for (u32 ks = 0u; ks < 8u; ks++) {
                u32 k0 = ks * 16u + col;
                u32 k8 = k0 + 8u;
                u32 qh[4] = {
                    dsi_ld_bf16x2(q, hr0 + k0, q_fmt), dsi_ld_bf16x2(q, hr8 + k0, q_fmt),
                    dsi_ld_bf16x2(q, hr0 + k8, q_fmt), dsi_ld_bf16x2(q, hr8 + k8, q_fmt)
                };
                u32 b[4];
                attn_ldm_x4(b, &sm.k[st][krow0][ks * 16u + kcol]);
                attn_mma<true>(t0, qh, b);
                attn_mma<true>(t1, qh, b + 2u);
            }
            float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
            float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
            float part[4];
            dsi_relu_pair(part + 0u, t0, hw0, hw8);
            dsi_relu_pair(part + 2u, t1, hw0, hw8);
#pragma unroll
            for (u32 u = 0u; u < 4u; u++) acc[u] += part[u];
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
                    scores[sc_base + cc] = v;
                } else {
                    scores[sc_base + cc] = attn_neg_inf();
                }
            }
        }
        if (has_next) prim::block_sync();
        st = nst;
    }
}

// Scalar scorer for arbitrary shapes.
TESSERA_FN void dsi_score_gen(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ih, u32 id, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off,
    u32 cand_len, u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {
    u32 lm = blockIdx.y, c = blockIdx.x * DS_IDX_SCORE_THREADS + threadIdx.x, m = m0 + lm;
    if (lm >= nm || m >= live_rows || c >= max_cols) return;
    u64 out_off = u64(lm) * u64(max_cols) + u64(c);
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

constexpr u32 DSI_R11_BINS = 2048u;
constexpr u32 DSI_R11_TIE = 2048u;
constexpr u32 DSI_WIN_LO = 120u << 6u;

TESSERA_FN u32 dsi_win_bin16(u32 o16) {
    if (o16 < 0x8000u) return 0u;
    u32 key = (o16 - 0x8000u) >> 1u;
    if (key <= DSI_WIN_LO) return 0u;
    u32 b = key - DSI_WIN_LO;
    return (b >= 2047u) ? 2047u : b;
}

template <bool WIN> TESSERA_FN u32 dsi_r11_bin(u32 o) {
    return WIN ? dsi_win_bin16(o >> 16u) : (o >> 21u);
}

struct alignas(16) DsIdxSel11Smem {
    union {
        struct { u32 hist[DSI_R11_BINS], hist_c[DSI_R11_BINS]; };
        u64 tie[DSI_R11_TIE];
    };
    u32 pick[DS_IDX_MAX_PICK], scan[8];
    u32 tb, gt, cnt_gt, cnt_eq, tb_c, gt_c, ok_f, ok_c;
};
constexpr u32 DSI_SEL11_SMEM = 24640u;
constexpr u32 DSI_NVF4_SMEM = 29248u;
static_assert(sizeof(DsIdxSel11Smem) <= DSI_SEL11_SMEM, "sel11 smem");

TESSERA_FN void dsi_r11_find(const u32 hist[DSI_R11_BINS], u32 scan[8], u32 tid, u32 rem, u32& out_tb, u32& out_gt, u32& out_cnt) {
    u32 vals[8], sum = 0u, base = tid << 3u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) { vals[i] = hist[2047u - (base + i)]; sum += vals[i]; }
    u32 lane = tid & 31u, warp = tid >> 5u, wsum = sum;
#pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1u) { u32 t = __shfl_up_sync(0xFFFFFFFFu, wsum, o); if (lane >= o) wsum += t; }
    if (lane == 31u) scan[warp] = wsum;
    prim::block_sync();
    u32 wb = 0u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) if (w < warp) wb += scan[w];
    u32 excl = wb + wsum - sum, incl = wb + wsum;
    if (excl < rem && rem <= incl) {
        u32 acc = excl;
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            if (acc + vals[i] >= rem) { out_tb = 2047u - (base + i); out_gt = acc; out_cnt = vals[i]; break; }
            acc += vals[i];
        }
    }
    prim::block_sync();
}

TESSERA_FN void dsi_r11_emit(DsIdxSel11Smem& sm, u32* dst, u32 k, u32 gt, u32 tid) {
    u32 rem = k - gt, neq = sm.cnt_eq;
    if (rem > 0u && neq > 0u) {
        dsi_bitonic_t<u64>(sm.tie, neq, tid, 0xFFFFFFFFFFFFFFFFull);
        for (u32 i = tid; i < rem; i += DS_IDX_SEL_THREADS) sm.pick[gt + i] = static_cast<u32>(sm.tie[i]);
        prim::block_sync();
    }
    dsi_bitonic_sort(sm.pick, k, tid);
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = sm.pick[i];
}

TESSERA_FN void dsi_hist_add(u32* hist, u32 bin, bool ok, u32 lane) {
    u32 act = __ballot_sync(0xFFFFFFFFu, ok);
    if (!ok) return;
    u32 eq = __match_any_sync(act, bin);
    if (lane == (__ffs(eq) - 1u)) atomicAdd(&hist[bin], __popc(eq));
}

template <bool WIN>
TESSERA_FN void dsi_hist_f32(
    const float* sc, u32 n_cols, u32 nblk, bool do_c, bool l2, u32 tid, u32 lane, DsIdxSel11Smem& sm) {
    const float4* sp4 = reinterpret_cast<const float4*>(sc);
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        u32 b = b0 + tid, j0 = b << 3u, mx = 0x007FFFFFu;
        float vs[8];
        bool full = (b < nblk) && (j0 + 8u <= n_cols);
        if (full) {
            float4 a = l2 ? sp4[b << 1u] : __ldcs(&sp4[b << 1u]);
            float4 d = l2 ? sp4[(b << 1u) | 1u] : __ldcs(&sp4[(b << 1u) | 1u]);
            vs[0] = a.x; vs[1] = a.y; vs[2] = a.z; vs[3] = a.w; vs[4] = d.x; vs[5] = d.y; vs[6] = d.z; vs[7] = d.w;
        }
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            bool ok = full || (b < nblk && (j0 + i < n_cols));
            float v = ok ? (full ? vs[i] : (l2 ? sc[j0 + i] : __ldcs(&sc[j0 + i]))) : attn_neg_inf();
            bool v_ok = ok && (v != attn_neg_inf());
            u32 o = v_ok ? dsi_f32_order(v) : 0u;
            dsi_hist_add(sm.hist, v_ok ? dsi_r11_bin<WIN>(o) : 0u, v_ok, lane);
            if (do_c && v_ok) mx = max(mx, o);
        }
        if (do_c) {
            if (b + 1u == nblk) mx = 0xFF800000u;
            bool c_ok = (b < nblk) && (mx != 0x007FFFFFu);
            dsi_hist_add(sm.hist_c, c_ok ? dsi_r11_bin<WIN>(mx) : 0u, c_ok, lane);
        }
    }
}

// Two-pass 11-bit radix select returning 0, 1, or 2.
template <bool WIN = false>
TESSERA_FN u32 dsi_select_11b(
    float* scores, const u32* slots, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 bs, u32 ragged, DsIdxSel11Smem& sm) {
    u32 lm = blockIdx.x, m = m0 + lm;
    if (lm >= nm || m >= live_rows) return 2u;
    if (has_cand != 0u || bs != 8u || topk == 0u || topk > DS_IDX_MAX_PICK || ctopk > DS_IDX_MAX_PICK) return 0u;
    u32 tid = threadIdx.x, lane = tid & 31u, out_w = topk + ctopk;
    u32* dst = out + u64(m) * u64(out_w);
    u32 s = (ragged != 0u) ? slots[m] : (m / live_ctx), p = (ragged != 0u) ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) {
        for (u32 i = tid; i < out_w; i += DS_IDX_SEL_THREADS) dst[i] = 0xFFFFFFFFu;
        return 2u;
    }
    u32 klen = (p + 1u) / ratio;
    float* sc = scores + u64(lm) * u64(max_cols);
    if (klen <= topk || klen > max_cols || ((reinterpret_cast<u64>(sc) & 15ull) != 0ull)) return 0u;
    u32 n_cols = klen, nblk = (n_cols + 7u) >> 3u;
    bool do_c = (ctopk > 0u && nblk > ctopk);
    for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) { sm.hist[i] = 0u; if (do_c) sm.hist_c[i] = 0u; }
    if (tid == 0u) { sm.cnt_gt = sm.cnt_eq = sm.tb = sm.gt = sm.tb_c = sm.gt_c = 0u; sm.ok_f = sm.ok_c = 0xFFFFFFFFu; }
    prim::block_sync();
    const float4* sp4 = reinterpret_cast<const float4*>(sc);
    dsi_hist_f32<WIN>(sc, n_cols, nblk, do_c, u64(nm) * u64(max_cols) <= (6ull << 20u), tid, lane, sm);
    prim::block_sync();
    dsi_r11_find(sm.hist, sm.scan, tid, topk, sm.tb, sm.gt, sm.ok_f);
    if (sm.ok_f == 0xFFFFFFFFu) return 0u;
    if constexpr (WIN) if (sm.tb == 0u || sm.tb == 2047u || sm.ok_f > DSI_R11_TIE) return 0u;
    if (do_c) dsi_r11_find(sm.hist_c, sm.scan, tid, ctopk, sm.tb_c, sm.gt_c, sm.ok_c);
    u32 tb = sm.tb, gt = sm.gt, ok_f = sm.ok_f, shift = 21u, tb_c = sm.tb_c, gt_c = sm.gt_c, ok_c = sm.ok_c;
    if (!WIN && ok_f > 1024u) {
        u32 tb0 = tb; prim::block_sync();
        for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) sm.hist[i] = 0u;
        if (tid == 0u) sm.ok_f = 0xFFFFFFFFu;
        prim::block_sync();
        for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) {
            u32 j0 = b << 3u;
            auto rv = [&](float v) { if (v == attn_neg_inf()) return; u32 o = dsi_f32_order(v); if ((o >> 21u) == tb0) atomicAdd(&sm.hist[(o >> 10u) & 2047u], 1u); };
            if (j0 + 8u <= n_cols) { float4 a = sp4[b << 1u], d = sp4[(b << 1u) | 1u]; rv(a.x); rv(a.y); rv(a.z); rv(a.w); rv(d.x); rv(d.y); rv(d.z); rv(d.w); }
            else for (u32 i = 0u; i < 8u && j0 + i < n_cols; i++) rv(sc[j0 + i]);
        }
        prim::block_sync();
        dsi_r11_find(sm.hist, sm.scan, tid, topk - gt, sm.tb, sm.gt, sm.ok_f);
        if (sm.ok_f > DSI_R11_TIE) return 0u;
        tb = (tb0 << 11u) | sm.tb; gt += sm.gt; shift = 10u;
    }
    u32 next_safe = DS_IDX_SEL_THREADS << 3u;
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        if (do_c && b0 == next_safe) { prim::block_sync(); next_safe <<= 3u; }
        u32 b = b0 + tid; float mx_f = attn_neg_inf();
        if (b < nblk) {
            u32 j0 = b << 3u;
            auto push_v = [&](float v, u32 idx) {
                if (v == attn_neg_inf()) return;
                u32 o = dsi_f32_order(v), bk = WIN ? dsi_win_bin16(o >> 16u) : (o >> shift);
                if (bk > tb) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < topk) sm.pick[pi] = idx; }
                else if (bk == tb) { u32 pi = atomicAdd(&sm.cnt_eq, 1u); if (pi < DSI_R11_TIE) sm.tie[pi] = (u64(~o) << 32u) | u64(idx); }
                if (do_c) mx_f = fmaxf(mx_f, v);
            };
            if (j0 + 8u <= n_cols) { float4 a = __ldcs(&sp4[b << 1u]), d = __ldcs(&sp4[(b << 1u) | 1u]); push_v(a.x, j0); push_v(a.y, j0 + 1u); push_v(a.z, j0 + 2u); push_v(a.w, j0 + 3u); push_v(d.x, j0 + 4u); push_v(d.y, j0 + 5u); push_v(d.z, j0 + 6u); push_v(d.w, j0 + 7u); }
            else for (u32 i = 0u; i < 8u && j0 + i < n_cols; i++) push_v(__ldcs(&sc[j0 + i]), j0 + i);
            if (do_c && b + 1u == nblk) mx_f = __uint_as_float(0x7F800000u);
        }
        if (do_c && b0 == 0u) prim::block_sync();
        if (do_c && b < nblk) sc[b] = mx_f;
    }
    prim::block_sync();
    dsi_r11_emit(sm, dst, topk, gt, tid);
    if (ctopk == 0u) return 2u;
    u32* cdst = dst + topk;
    for (u32 i = tid; i < ctopk; i += DS_IDX_SEL_THREADS) cdst[i] = 0xFFFFFFFFu;
    if (nblk <= ctopk) {
        for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) cdst[b] = b;
        return 2u;
    }
    if (ok_c == 0xFFFFFFFFu) return 1u;
    if constexpr (WIN) if (tb_c == 0u || tb_c == 2047u || ok_c > DSI_R11_TIE) return 1u;
    u32 shift_c = 21u;
    if (!WIN && ok_c > 1024u) {
        u32 tbc0 = tb_c; prim::block_sync();
        for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) sm.hist_c[i] = 0u;
        if (tid == 0u) sm.ok_c = 0xFFFFFFFFu;
        prim::block_sync();
        for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) {
            float bv = sc[b]; if (bv == attn_neg_inf()) continue;
            u32 o = dsi_f32_order(bv);
            if ((o >> 21u) == tbc0) atomicAdd(&sm.hist_c[(o >> 10u) & 2047u], 1u);
        }
        prim::block_sync();
        dsi_r11_find(sm.hist_c, sm.scan, tid, ctopk - gt_c, sm.tb_c, sm.gt_c, sm.ok_c);
        if (sm.ok_c > DSI_R11_TIE) return 1u;
        tb_c = (tbc0 << 11u) | sm.tb_c; gt_c += sm.gt_c; shift_c = 10u;
    }
    prim::block_sync();
    if (tid == 0u) sm.cnt_gt = sm.cnt_eq = 0u;
    prim::block_sync();
    for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) {
        float bv = sc[b]; if (bv == attn_neg_inf()) continue;
        u32 o = dsi_f32_order(bv), bk = WIN ? dsi_win_bin16(o >> 16u) : (o >> shift_c);
        if (bk > tb_c) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < ctopk) sm.pick[pi] = b; }
        else if (bk == tb_c) { u32 pi = atomicAdd(&sm.cnt_eq, 1u); if (pi < DSI_R11_TIE) sm.tie[pi] = (u64(~o) << 32u) | u64(b); }
    }
    prim::block_sync();
    dsi_r11_emit(sm, cdst, ctopk, gt_c, tid);
    return 2u;
}

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
TESSERA_FN void dsi_o16_emit(
    const void* q, const void* w, const void* k_buf, const u32* pt, u32 m, u32 slot,
    u32 n_cols, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt,
    DsIdxSel11Smem& sm, DsIdxNvf4Stage& st, u32* out, u32 topk, u32 ctopk, u32 k, u32 tb, u32 gt, u32 tid, bool is_blk) {
    u32 neq = sm.cnt_eq;
    if (gt < k && neq > 0u) {
        if (gt + neq == k) {
            for (u32 i = tid; i < neq; i += DS_IDX_SEL_THREADS) sm.pick[gt + i] = u32(sm.tie[i]);
            prim::block_sync();
        } else {
            dsi_bitonic_t<u64>(sm.tie, neq, tid, 0xFFFFFFFFFFFFFFFFull);
            u32 hi_inv = (~(0x8000u + ((DSI_WIN_LO + tb) << 1u) + 1u)) & 0xFFFFu, loc = 0u;
            for (u32 i = tid; i < neq; i += DS_IDX_SEL_THREADS) if (u32(sm.tie[i] >> 32u) == hi_inv) loc++;
            for (u32 o = 16u; o > 0u; o >>= 1u) loc += __shfl_xor_sync(0xFFFFFFFFu, loc, o);
            if ((tid & 31u) == 0u) sm.scan[tid >> 5u] = loc;
            prim::block_sync();
            u32 n_hi = sm.scan[0] + sm.scan[1] + sm.scan[2] + sm.scan[3] + sm.scan[4] + sm.scan[5] + sm.scan[6] + sm.scan[7];
            u32 off = 0u, tn = n_hi;
            if (gt + n_hi <= k) {
                for (u32 i = tid; i < n_hi; i += DS_IDX_SEL_THREADS) sm.pick[gt + i] = u32(sm.tie[i]);
                gt += n_hi; off = n_hi; tn = neq - n_hi;
            }
            if (tid == 0u) { sm.cnt_gt = off; sm.cnt_eq = tn; sm.ok_f = gt; }
            prim::block_sync();
            if (sm.ok_f < k) {
                dsi_nvf4_rescore(q, w, k_buf, pt, m, slot, n_cols, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, st, sm.tie + sm.cnt_gt, nullptr, sm.cnt_eq, is_blk ? 1u : 0u);
                u32 o2 = sm.cnt_gt, t2 = sm.cnt_eq, g2 = sm.ok_f;
                dsi_bitonic_t<u64>(sm.tie + o2, t2, tid, 0xFFFFFFFFFFFFFFFFull);
                for (u32 i = tid; i < k - g2; i += DS_IDX_SEL_THREADS) sm.pick[g2 + i] = u32(sm.tie[o2 + i]);
                prim::block_sync();
            }
        }
    }
    dsi_bitonic_sort(sm.pick, k, tid);
    u32* dst = out + u64(m) * u64(topk + ctopk) + (is_blk ? topk : 0u);
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = sm.pick[i];
}

TESSERA_FN bool dsi_select_o16_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* pt, float* scores,
    const u32* slots, const u32* positions, u32* out, u32 m0, u32 nm, u32 live_rows, u32 seqs,
    u32 live_ctx, u32 max_cols, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 bs, u32 ragged,
    u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, DsIdxSel11Smem& sm, DsIdxNvf4Stage& st) {
    u32 lm = blockIdx.x, m = m0 + lm, tid = threadIdx.x;
    if (lm >= nm || m >= live_rows) return true;
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) {
        u32* dst = out + u64(m) * u64(topk + ctopk);
        for (u32 i = tid; i < topk + ctopk; i += DS_IDX_SEL_THREADS) dst[i] = 0xFFFFFFFFu;
        return true;
    }
    u32 klen = (p + 1u) / ratio, nblk = (klen + 7u) >> 3u, lane = tid & 31u;
    if (klen <= topk && (ctopk == 0u || nblk <= ctopk)) {
        u32* dst = out + u64(m) * u64(topk + ctopk);
        for (u32 i = tid; i < topk; i += DS_IDX_SEL_THREADS) dst[i] = (i < klen) ? i : 0xFFFFFFFFu;
        for (u32 i = tid; i < ctopk; i += DS_IDX_SEL_THREADS) dst[topk + i] = (i < nblk) ? i : 0xFFFFFFFFu;
        return true;
    }
    u16* sc16 = reinterpret_cast<u16*>(scores + u64(lm) * u64(max_cols));
    if (bs != 8u || topk == 0u || topk > DS_IDX_MAX_PICK || ctopk > DS_IDX_MAX_PICK
        || klen <= topk || klen > max_cols || ((reinterpret_cast<u64>(sc16) & 15ull) != 0ull)) return false;
    bool do_c = (ctopk > 0u && nblk > ctopk), l2 = u64(nm) * u64(max_cols) <= (12ull << 20u);
    for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) { sm.hist[i] = 0u; if (do_c) sm.hist_c[i] = 0u; }
    if (tid == 0u) { sm.cnt_gt = sm.cnt_eq = sm.tb = sm.gt = sm.tb_c = sm.gt_c = 0u; sm.ok_f = sm.ok_c = 0xFFFFFFFFu; }
    prim::block_sync();
    const uint4* sp8 = reinterpret_cast<const uint4*>(sc16);
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        u32 b = b0 + tid, j0 = b << 3u, mx = 0x007Fu, vs[8];
        bool full = (b < nblk) && (j0 + 8u <= klen);
        if (full) { uint4 v = l2 ? sp8[b] : __ldcs(&sp8[b]); vs[0] = v.x & 0xFFFFu; vs[1] = v.x >> 16u; vs[2] = v.y & 0xFFFFu; vs[3] = v.y >> 16u; vs[4] = v.z & 0xFFFFu; vs[5] = v.z >> 16u; vs[6] = v.w & 0xFFFFu; vs[7] = v.w >> 16u; }
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            bool ok = full || (b < nblk && (j0 + i < klen));
            u32 o = ok ? (full ? vs[i] : u32(l2 ? sc16[j0 + i] : __ldcs(&sc16[j0 + i]))) : 0x007Fu;
            bool v_ok = ok && (o != 0x007Fu);
            dsi_hist_add(sm.hist, v_ok ? dsi_win_bin16(o) : 0u, v_ok, lane);
            if (do_c && v_ok) mx = max(mx, o);
        }
        if (do_c) { if (b + 1u == nblk) mx = 0xFF80u; bool c_ok = (b < nblk) && (mx != 0x007Fu); dsi_hist_add(sm.hist_c, c_ok ? dsi_win_bin16(mx) : 0u, c_ok, lane); }
    }
    prim::block_sync();
    dsi_r11_find(sm.hist, sm.scan, tid, topk, sm.tb, sm.gt, sm.ok_f);
    if (sm.tb == 0u || sm.tb == 2047u || sm.ok_f > DSI_R11_TIE) return false;
    if (do_c) {
        dsi_r11_find(sm.hist_c, sm.scan, tid, ctopk, sm.tb_c, sm.gt_c, sm.ok_c);
        if (sm.tb_c == 0u || sm.tb_c == 2047u || sm.ok_c > DSI_R11_TIE) return false;
    }
    u32 tb = sm.tb;
    for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) {
        u32 j0 = b << 3u, mx = 0x007Fu;
        auto push = [&](u32 o, u32 idx) {
            if (o == 0x007Fu) return;
            u32 bk = dsi_win_bin16(o);
            if (bk > tb) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < topk) sm.pick[pi] = idx; }
            else if (bk == tb) { u32 pi = atomicAdd(&sm.cnt_eq, 1u); if (pi < DSI_R11_TIE) sm.tie[pi] = (u64((~o) & 0xFFFFu) << 32u) | u64(idx); }
            if (do_c) mx = max(mx, o);
        };
        if (j0 + 8u <= klen) {
            uint4 v = __ldcs(&sp8[b]);
            push(v.x & 0xFFFFu, j0); push(v.x >> 16u, j0 + 1u); push(v.y & 0xFFFFu, j0 + 2u); push(v.y >> 16u, j0 + 3u);
            push(v.z & 0xFFFFu, j0 + 4u); push(v.z >> 16u, j0 + 5u); push(v.w & 0xFFFFu, j0 + 6u); push(v.w >> 16u, j0 + 7u);
        } else for (u32 i = 0u; i < 8u && j0 + i < klen; i++) push(__ldcs(&sc16[j0 + i]), j0 + i);
        if (do_c) sc16[max_cols + b] = u16((b + 1u == nblk) ? 0xFF80u : mx);
    }
    prim::block_sync();
    dsi_o16_emit(q, w, k_buf, pt, m, s, klen, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, sm, st, out, topk, ctopk, topk, sm.tb, sm.gt, tid, false);
    if (ctopk == 0u) return true;
    { u32* cdst = out + u64(m) * u64(topk + ctopk) + topk;
      for (u32 i = tid; i < ctopk; i += DS_IDX_SEL_THREADS) cdst[i] = 0xFFFFFFFFu;
      if (nblk <= ctopk) { for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) cdst[b] = b; return true; } }
    prim::block_sync();
    if (tid == 0u) sm.cnt_gt = sm.cnt_eq = 0u;
    prim::block_sync();
    u32 tb_c = sm.tb_c;
    for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) {
        u32 o = sc16[max_cols + b]; if (o == 0x007Fu) continue;
        u32 bk = dsi_win_bin16(o);
        if (bk > tb_c) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < ctopk) sm.pick[pi] = b; }
        else if (bk == tb_c) { u32 pi = atomicAdd(&sm.cnt_eq, 1u); if (pi < DSI_R11_TIE) sm.tie[pi] = (u64((~o) & 0xFFFFu) << 32u) | u64(b); }
    }
    prim::block_sync();
    dsi_o16_emit(q, w, k_buf, pt, m, s, klen, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, sm, st, out, topk, ctopk, ctopk, sm.tb_c, sm.gt_c, tid, true);
    return true;
}
#endif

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
        if (!__syncthreads_or(hit)) return;
        u32 bmask = __ballot_sync(0xFFFFFFFFu, hit);
        u32 w_off = __popc(bmask & ((1u << lane) - 1u));
        if (lane == 31u) s_scan[warp] = __popc(bmask);
        prim::block_sync();
        u32 wb = 0u, tot = 0u;
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) wb += s_scan[w];
            tot += s_scan[w];
        }
        if (hit) {
            u32 slot_i = cnt + wb + w_off;
            if (slot_i < take) s_pick[slot_i] = fetch_id(i);
        }
        cnt += tot;
        prim::block_sync();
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
            for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
                u32 b = b0 + tid;
                float mx = attn_neg_inf();
                if (b + 1u == nblk) {
                    mx = __uint_as_float(0x7F800000u);
                } else if (b < nblk) {
                    u32 j0 = b * bs;
                    if (j0 + 8u <= n_cols && bs == 8u && ((reinterpret_cast<u64>(sc + j0) & 15ull) == 0ull)) {
                        const float4* sp4 = reinterpret_cast<const float4*>(sc + j0);
                        float4 a = sp4[0], d = sp4[1];
                        mx = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)),
                                   fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                    } else {
                        for (u32 o = 0u; o < bs; o++) {
                            if (j0 + o < n_cols) mx = fmaxf(mx, sc[j0 + o]);
                        }
                    }
                }
                prim::block_sync();
                if (b < nblk) scm[b] = mx;
            }
            prim::block_sync();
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

}  // namespace

#define DSI_BATCH_ARGS                                                                             \
    const void* q, const void* w, const void* k_buf, const u32* cand,                              \
    const u32* slots, const u32* positions, u32* out, float* scores, const u32* pt,                \
    u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,                 \
    u32 tile_cols, u32 ih, u32 id, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 has_cand,           \
    u32 cand_stride, u32 cand_off, u32 cand_len, u32 bs, u32 ragged, u32 ctx_param,                \
    u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt

#define DSI_BATCH_GEN_BRANCH                                                                       \
    if (mode == 1u) {                                                                              \
        dsi_score_gen(q, w, k_buf, cand, slots, positions, scores, pt, m0, nm, live_rows, seqs,    \
                      live_ctx, max_cols, ih, id, ratio, kd, has_cand, cand_stride, cand_off,      \
                      cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt);               \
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

#define DSI_BATCH_ENTRY(NAME, SCORE_CALL) DSI_BATCH_DEF(NAME, SCORE_CALL, DSI_BATCH_GEN_BRANCH, false)
#define DSI_BATCH_MX8_ENTRY(NAME, SCORE_CALL) DSI_BATCH_DEF(NAME, SCORE_CALL, , true)

#define DSI_TC_CALL(M0)                                                                            \
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt, M0, nm, live_rows, seqs,         \
                 live_ctx, max_cols, tile_cols, ih, ratio, kd, has_cand, cand_stride, cand_off,    \
                 cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DSI_MX8_CALL(M0)                                                                           \
    dsi_score_mx8(q, w, k_buf, slots, positions, scores, pt, M0, nm, live_rows, seqs, live_ctx,    \
                  max_cols, tile_cols, ih, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt)
#define DSI_CAND_MX8_CALL(M0)                                                                      \
    dsi_score_cand_mx8(q, w, k_buf, cand, slots, positions, scores, pt, M0, nm, live_rows, seqs,   \
                       live_ctx, max_cols, tile_cols, ih, ratio, kd, cand_stride, cand_off,        \
                       cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt)
#define DSI_BATCH_MX8_DEF DSI_BATCH_MX8_ENTRY
#else
#define DSI_MX8_CALL(M0) DSI_TC_CALL(M0)
#define DSI_CAND_MX8_CALL(M0) DSI_TC_CALL(M0)
#define DSI_BATCH_MX8_DEF DSI_BATCH_ENTRY
#endif

DSI_BATCH_ENTRY(tessera_ds41_idx_batch, DSI_TC_CALL(m0))
DSI_BATCH_MX8_DEF(tessera_ds41_idx_batch_mx8, DSI_MX8_CALL(m0))
DSI_BATCH_MX8_DEF(tessera_ds41_idx_batch_cand_mx8, DSI_CAND_MX8_CALL(m0))

constexpr u32 DSI_NVF4_MIN_BLK = 2u;
extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS, DSI_NVF4_MIN_BLK) void tessera_dsi_batch_nvf4(DSI_BATCH_ARGS) {
    (void)ih; (void)id; (void)cand_len; (void)k_fmt;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ uint4 dsi_raw[];
    if (mode == 0u || mode == 4u) {
        dsi_score_nvf4(q, w, k_buf, slots, positions, scores, pt, m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, mode == 4u, *reinterpret_cast<DsIdxNvf4Smem*>(dsi_raw));
        return;
    }
    static_assert(DSI_SEL11_SMEM + sizeof(DsIdxNvf4Stage) <= DSI_NVF4_SMEM, "nvf4 sel+stage");
    static_assert(sizeof(DsIdxNvf4Smem) <= DSI_NVF4_SMEM && sizeof(DsIdxSel8Smem) <= DSI_NVF4_SMEM, "nvf4 smem");
    auto& s11 = *reinterpret_cast<DsIdxSel11Smem*>(dsi_raw);
    auto& st = *reinterpret_cast<DsIdxNvf4Stage*>(reinterpret_cast<u8*>(dsi_raw) + DSI_SEL11_SMEM);
    u32 lm = blockIdx.x, r0 = lm & ~7u, nr = (r0 < nm) ? min(nm - r0, 8u) : 0u, s0 = 0xFFFFFFFFu;
    bool same = true;
    for (u32 i = 0u; i < nr && (m0 + r0 + i) < live_rows; i++) {
        u32 mi = m0 + r0 + i, si = ragged ? slots[mi] : (mi / live_ctx), pi = ragged ? positions[mi] : (mi % live_ctx);
        if (si < seqs && pi < live_ctx && ((pi + 1u) / ratio) > 0u) {
            if (s0 == 0xFFFFFFFFu) s0 = si; else if (si != s0) same = false;
        }
    }
    u32 done = 0u;
    bool need_full = !same && lm < nm && (m0 + lm) < live_rows;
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

DSI_SCORE_ENTRY(tessera_ds41_idx_score_tc, DS_IDX_SCORE_THREADS, DSI_TC_CALL(0u))
DSI_SCORE_ENTRY(tessera_ds41_idx_score_gen, DS_IDX_SCORE_THREADS, dsi_score_gen(q, w, k_buf, cand, slots, positions, scores, pt, 0u, nm, live_rows, seqs, live_ctx, max_cols, ih, id, ratio, kd, has_cand, cand_stride, cand_off, cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
DSI_SCORE_ENTRY(tessera_ds41_idx_score_mx8, DS_IDX_MX8_THREADS, DSI_MX8_CALL(0u))
DSI_SCORE_ENTRY(tessera_ds41_idx_score_cand_mx8, DS_IDX_MX8_THREADS, DSI_CAND_MX8_CALL(0u))

extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void tessera_ds41_idx_select(const float* scores, const u32* cand, const u32* slots, const u32* positions, u32* out, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs, u32 ragged) {
    dsi_select(scores, nullptr, cand, slots, positions, out, 0u, nm, live_rows, seqs, live_ctx, max_cols, ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged);
}

#endif
