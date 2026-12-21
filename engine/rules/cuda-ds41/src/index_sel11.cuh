// 11-bit and 16-bit radix top-k helpers for DeepSeek-V4.1 sparse index.
#if defined(TESSERA_CUDA)
namespace {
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

template <u32 PER_T>
TESSERA_FN void dsi_rx_find(const u32* hist, u32 scan[8], u32 tid, u32 rem, u32& out_tb, u32& out_gt, u32& out_cnt) {
    constexpr u32 TOP = PER_T * DS_IDX_SEL_THREADS - 1u;
    u32 vals[PER_T], sum = 0u, base = tid * PER_T;
#pragma unroll
    for (u32 i = 0u; i < PER_T; i++) { vals[i] = hist[TOP - (base + i)]; sum += vals[i]; }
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
        for (u32 i = 0u; i < PER_T; i++) {
            if (acc + vals[i] >= rem) { out_tb = TOP - (base + i); out_gt = acc; out_cnt = vals[i]; break; }
            acc += vals[i];
        }
    }
    prim::block_sync();
}

TESSERA_FN void dsi_r11_find(const u32 hist[DSI_R11_BINS], u32 scan[8], u32 tid, u32 rem, u32& out_tb, u32& out_gt, u32& out_cnt) {
    dsi_rx_find<8u>(hist, scan, tid, rem, out_tb, out_gt, out_cnt);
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
    u32 warp_off = tid & ~31u, n_full = n_cols >> 3u;
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        u32 wb = b0 + warp_off;
        if (wb + 32u <= n_full) {
            const float4* wp = sp4 + (wb << 1u);
            float4 a = l2 ? wp[lane] : __ldcs(&wp[lane]);
            float4 d = l2 ? wp[lane + 32u] : __ldcs(&wp[lane + 32u]);
            auto acc4 = [&](float4 fv) -> u32 {
                u32 mx = 0x007FFFFFu;
                float xs[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    bool v_ok = (xs[i] != attn_neg_inf());
                    u32 o = v_ok ? dsi_f32_order(xs[i]) : 0u;
                    dsi_hist_add(sm.hist, v_ok ? dsi_r11_bin<WIN>(o) : 0u, v_ok, lane);
                    if (do_c && v_ok) mx = max(mx, o);
                }
                return mx;
            };
            u32 m0 = acc4(a), m1 = acc4(d);
            if (do_c) {
                m0 = max(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1u));
                m1 = max(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1u));
                u32 s0 = __shfl_sync(0xFFFFFFFFu, m0, (lane & 15u) << 1u);
                u32 s1 = __shfl_sync(0xFFFFFFFFu, m1, (lane & 15u) << 1u);
                u32 mx = (lane < 16u) ? s0 : s1;
                if (wb + lane + 1u == nblk) mx = 0xFF800000u;
                bool c_ok = (mx != 0x007FFFFFu);
                dsi_hist_add(sm.hist_c, c_ok ? dsi_r11_bin<WIN>(mx) : 0u, c_ok, lane);
            }
            continue;
        }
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
    if (has_cand != 0u || (ctopk != 0u && bs != 8u) || topk == 0u || topk > DS_IDX_MAX_PICK || ctopk > DS_IDX_MAX_PICK) return 0u;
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
    u32 next_safe = DS_IDX_SEL_THREADS << 3u, warp_off = tid & ~31u, n_full = n_cols >> 3u;
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        if (do_c && b0 == next_safe) { prim::block_sync(); next_safe <<= 3u; }
        u32 wb = b0 + warp_off, b = b0 + tid; float mx_f = attn_neg_inf();
        auto push_v = [&](float v, u32 idx, float& mf) {
            if (v == attn_neg_inf()) return;
            u32 o = dsi_f32_order(v), bk = WIN ? dsi_win_bin16(o >> 16u) : (o >> shift);
            if (bk > tb) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < topk) sm.pick[pi] = idx; }
            else if (bk == tb) { u32 pi = atomicAdd(&sm.cnt_eq, 1u); if (pi < DSI_R11_TIE) sm.tie[pi] = (u64(~o) << 32u) | u64(idx); }
            if (do_c) mf = fmaxf(mf, v);
        };
        if (wb + 32u <= n_full) {
            const float4* wp = sp4 + (wb << 1u);
            float4 a = __ldcs(&wp[lane]), d = __ldcs(&wp[lane + 32u]);
            float m0 = attn_neg_inf(), m1 = attn_neg_inf();
            u32 i0 = (wb << 3u) + (lane << 2u), i1 = i0 + 128u;
            push_v(a.x, i0, m0); push_v(a.y, i0 + 1u, m0); push_v(a.z, i0 + 2u, m0); push_v(a.w, i0 + 3u, m0);
            push_v(d.x, i1, m1); push_v(d.y, i1 + 1u, m1); push_v(d.z, i1 + 2u, m1); push_v(d.w, i1 + 3u, m1);
            if (do_c) {
                m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1u));
                m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1u));
                float s0 = __shfl_sync(0xFFFFFFFFu, m0, (lane & 15u) << 1u);
                float s1 = __shfl_sync(0xFFFFFFFFu, m1, (lane & 15u) << 1u);
                mx_f = (lane < 16u) ? s0 : s1;
                if (b + 1u == nblk) mx_f = __uint_as_float(0x7F800000u);
            }
        } else if (b < nblk) {
            u32 j0 = b << 3u;
            if (j0 + 8u <= n_cols) { float4 a = __ldcs(&sp4[b << 1u]), d = __ldcs(&sp4[(b << 1u) | 1u]); push_v(a.x, j0, mx_f); push_v(a.y, j0 + 1u, mx_f); push_v(a.z, j0 + 2u, mx_f); push_v(a.w, j0 + 3u, mx_f); push_v(d.x, j0 + 4u, mx_f); push_v(d.y, j0 + 5u, mx_f); push_v(d.z, j0 + 6u, mx_f); push_v(d.w, j0 + 7u, mx_f); }
            else for (u32 i = 0u; i < 8u && j0 + i < n_cols; i++) push_v(__ldcs(&sc[j0 + i]), j0 + i, mx_f);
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
    if ((ctopk != 0u && bs != 8u) || topk == 0u || topk > DS_IDX_MAX_PICK || ctopk > DS_IDX_MAX_PICK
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

// Appends matching values in ascending thread order up to limit.
TESSERA_FN void dsi_tile_compact(
    bool hit, u32 val, u32 limit, u32* dst, u32 scan[8], u32 tid, u32& cnt) {
    if (!__syncthreads_or(hit)) return;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 bmask = __ballot_sync(0xFFFFFFFFu, hit);
    u32 w_off = __popc(bmask & ((1u << lane) - 1u));
    if (lane == 31u) scan[warp] = __popc(bmask);
    prim::block_sync();
    u32 wb = 0u, tot = 0u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        if (w < warp) wb += scan[w];
        tot += scan[w];
    }
    if (hit) {
        u32 slot = cnt + wb + w_off;
        if (slot < limit) dst[slot] = val;
    }
    cnt += tot;
    prim::block_sync();
}

// Warp-aggregated push of surviving u64 keys into smem buffer.
TESSERA_FN void dsi_tile_push_u64(
    bool hit, u64 key, u32& cnt, u64* dst, u32 cap, u32 lane) {
    u32 mask = __ballot_sync(0xFFFFFFFFu, hit);
    if (!mask) return;
    u32 lead = __ffs(mask) - 1u, base = 0u;
    if (lane == lead) base = atomicAdd(&cnt, __popc(mask));
    base = __shfl_sync(0xFFFFFFFFu, base, lead);
    if (hit) {
        u32 pos = base + __popc(mask & ((1u << lane) - 1u));
        if (pos < cap) dst[pos] = key;
    }
}

TESSERA_FN u64 dsi_block_max_u64(u64 v, u32 pick[DS_IDX_MAX_PICK], u32 tid) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) {
        u64 t = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (t > v) v = t;
    }
    u64* wb = reinterpret_cast<u64*>(pick);
    if ((tid & 31u) == 0u) wb[tid >> 5u] = v;
    prim::block_sync();
    u64 mx = wb[0];
#pragma unroll
    for (u32 w = 1u; w < 8u; w++) if (wb[w] > mx) mx = wb[w];
    prim::block_sync();
    return mx;
}

// Visits every float in sc[0..len) uniformly across warps.
template <typename Fn>
TESSERA_FN void dsi_tile_visit(const float* sc, u32 len, u32 tid, Fn&& fn) {
    bool al16 = ((reinterpret_cast<u64>(sc) & 15ull) == 0ull);
    u32 v4 = al16 ? (len >> 2u) : 0u;
    const float4* sp4 = reinterpret_cast<const float4*>(sc);
    for (u32 i0 = 0u; i0 < v4; i0 += DS_IDX_SEL_THREADS) {
        u32 i = i0 + tid;
        bool ok = i < v4;
        float4 fv = ok ? sp4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        u32 j0 = i << 2u;
        fn(ok, j0, fv.x);
        fn(ok, j0 + 1u, fv.y);
        fn(ok, j0 + 2u, fv.z);
        fn(ok, j0 + 3u, fv.w);
    }
    u32 tail = v4 << 2u;
    for (u32 j0 = tail; j0 < len; j0 += DS_IDX_SEL_THREADS) {
        u32 j = j0 + tid;
        bool ok = j < len;
        fn(ok, j, ok ? sc[j] : 0.f);
    }
}

// Coalesced bs=8 float4 visit with per-element and per-block callbacks.
template <typename OnVal, typename OnBlk>
TESSERA_FN void dsi_tile_visit_bs8(
    const float* sc, u32 len, u32 tile_nblk, bool last_inf, u32 tid, OnVal&& on_val, OnBlk&& on_blk) {
    u32 lane = tid & 31u, warp_off = tid & ~31u;
    bool al16 = ((reinterpret_cast<u64>(sc) & 15ull) == 0ull);
    u32 n_full = al16 ? (len >> 3u) : 0u;
    const float4* sp4 = reinterpret_cast<const float4*>(sc);
    for (u32 b0 = 0u; b0 < tile_nblk; b0 += DS_IDX_SEL_THREADS) {
        u32 wb = b0 + warp_off;
        if (wb + 32u <= n_full) {
            const float4* wp = sp4 + (wb << 1u);
            float4 a = wp[lane], d = wp[lane + 32u];
            u32 ja = (wb << 3u) + (lane << 2u), jd = ja + 128u;
            auto do4 = [&](float4 fv, u32 jb) -> u32 {
                u32 mx = 0x007FFFFFu;
                float xs[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    bool ok = (xs[i] != attn_neg_inf());
                    u32 o = ok ? dsi_f32_order(xs[i]) : 0u;
                    on_val(ok, jb + i, o);
                    if (ok) mx = max(mx, o);
                }
                return mx;
            };
            u32 m0 = do4(a, ja), m1 = do4(d, jd);
            m0 = max(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1u));
            m1 = max(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1u));
            u32 s0 = __shfl_sync(0xFFFFFFFFu, m0, (lane & 15u) << 1u);
            u32 s1 = __shfl_sync(0xFFFFFFFFu, m1, (lane & 15u) << 1u);
            u32 mx = (lane < 16u) ? s0 : s1, b = wb + lane;
            if (last_inf && b + 1u == tile_nblk) mx = 0xFF800000u;
            on_blk(true, b, mx);
            continue;
        }
        u32 b = b0 + tid, j0 = b << 3u, mx = 0x007FFFFFu;
        bool b_in = (b < tile_nblk), full = al16 && b_in && (j0 + 8u <= len);
        float vs[8];
        if (full) {
            float4 a = sp4[b << 1u], d = sp4[(b << 1u) | 1u];
            vs[0] = a.x; vs[1] = a.y; vs[2] = a.z; vs[3] = a.w; vs[4] = d.x; vs[5] = d.y; vs[6] = d.z; vs[7] = d.w;
        }
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            bool ok = full || (b_in && (j0 + i < len));
            float v = ok ? (full ? vs[i] : sc[j0 + i]) : attn_neg_inf();
            bool v_ok = ok && (v != attn_neg_inf());
            u32 o = v_ok ? dsi_f32_order(v) : 0u;
            on_val(v_ok, j0 + i, o);
            if (v_ok) mx = max(mx, o);
        }
        if (last_inf && b_in && b + 1u == tile_nblk) mx = 0xFF800000u;
        on_blk(b_in, b, mx);
    }
}

// Exact 3-stage radix extractor into sm.pick.
TESSERA_FN u32 dsi_tile_extract_topk(
    const float* sc, u32 len, u32 id_base, u32 k, u32 tid, DsIdxSel11Smem& sm,
    u64* c_init = nullptr, u32 ctopk = 0u) {
    u32 lane = tid & 31u, warp = tid >> 5u, my_v = 0u;
    for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) sm.hist[i] = 0u;
    if (tid == 0u) { sm.tb = sm.gt = sm.cnt_gt = sm.cnt_eq = 0u; sm.ok_f = 0xFFFFFFFFu; }
    prim::block_sync();
    if (c_init != nullptr) {
        u32 tile_nblk = (len + 7u) >> 3u;
        u64 c_max = 0ull;
        dsi_tile_visit_bs8(sc, len, tile_nblk, false, tid,
            [&](bool ok, u32, u32 o) { dsi_hist_add(sm.hist, ok ? (o >> 21u) : 0u, ok, lane); if (ok) my_v++; },
            [&](bool b_ok, u32 b, u32 mx) {
                if (!b_ok) return;
                u64 ck = (mx != 0x007FFFFFu) ? ((u64(~mx) << 32u) | u64(b)) : 0xFFFFFFFFFFFFFFFFull;
                c_init[b] = ck; if (ck > c_max) c_max = ck;
            });
        for (u32 b = tile_nblk + tid; b < ctopk; b += DS_IDX_SEL_THREADS) { c_init[b] = 0xFFFFFFFFFFFFFFFFull; c_max = 0xFFFFFFFFFFFFFFFFull; }
        u64 cm = dsi_block_max_u64(c_max, sm.pick, tid);
        if (tid == 0u) c_init[ctopk] = cm;
    } else {
        dsi_tile_visit(sc, len, tid, [&](bool ok, u32, float v) {
            bool v_ok = ok && (v != attn_neg_inf());
            dsi_hist_add(sm.hist, v_ok ? (dsi_f32_order(v) >> 21u) : 0u, v_ok, lane);
            if (v_ok) my_v++;
        });
    }
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) my_v += __shfl_xor_sync(0xFFFFFFFFu, my_v, o);
    if (lane == 0u) sm.scan[warp] = my_v;
    prim::block_sync();
    u32 n_val = sm.scan[0] + sm.scan[1] + sm.scan[2] + sm.scan[3] + sm.scan[4] + sm.scan[5] + sm.scan[6] + sm.scan[7];
    if (n_val == 0u) return 0u;
    if (n_val <= k) {
        if (n_val == len) {
            for (u32 i = tid; i < len; i += DS_IDX_SEL_THREADS) sm.pick[i] = id_base + i;
            prim::block_sync();
        } else {
            u32 cnt = 0u;
            for (u32 j0 = 0u; j0 < len; j0 += DS_IDX_SEL_THREADS) {
                u32 j = j0 + tid;
                dsi_tile_compact((j < len) && (sc[j] != attn_neg_inf()), id_base + j, n_val, sm.pick, sm.scan, tid, cnt);
            }
        }
        return n_val;
    }
    dsi_r11_find(sm.hist, sm.scan, tid, k, sm.tb, sm.gt, sm.ok_f);
    u32 tb = sm.tb, gt = sm.gt, ok_f = sm.ok_f, shift = 21u;
    for (u32 st = 0u; st < 2u && gt + ok_f > k && ok_f > 512u; st++) {
        u32 prev = tb, psh = shift, nsh = (st == 0u) ? 10u : 0u, bm = (st == 0u) ? 2047u : 1023u;
        prim::block_sync();
        for (u32 i = tid; i < DSI_R11_BINS; i += DS_IDX_SEL_THREADS) sm.hist[i] = 0u;
        prim::block_sync();
        dsi_tile_visit(sc, len, tid, [&](bool ok, u32, float v) {
            bool v_ok = ok && (v != attn_neg_inf());
            u32 o = v_ok ? dsi_f32_order(v) : 0u;
            bool m = v_ok && ((o >> psh) == prev);
            dsi_hist_add(sm.hist, m ? ((o >> nsh) & bm) : 0u, m, lane);
        });
        prim::block_sync();
        dsi_r11_find(sm.hist, sm.scan, tid, k - gt, sm.tb, sm.gt, sm.ok_f);
        tb = (prev << ((st == 0u) ? 11u : 10u)) | sm.tb; gt += sm.gt; shift = nsh; ok_f = sm.ok_f;
    }
    prim::block_sync();
    if (tid == 0u) sm.cnt_gt = sm.cnt_eq = 0u;
    prim::block_sync();
    if (gt + ok_f == k) {
        dsi_tile_visit(sc, len, tid, [&](bool ok, u32 j, float v) {
            if (ok && v != attn_neg_inf() && (dsi_f32_order(v) >> shift) >= tb) {
                u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) sm.pick[pi] = id_base + j;
            }
        });
        prim::block_sync();
        return k;
    }
    if (shift > 0u) {
        dsi_tile_visit(sc, len, tid, [&](bool ok, u32 j, float v) {
            bool v_ok = ok && (v != attn_neg_inf());
            u32 o = v_ok ? dsi_f32_order(v) : 0u, bk = o >> shift;
            if (v_ok && bk > tb) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) sm.pick[pi] = id_base + j; }
            dsi_tile_push_u64(v_ok && (bk == tb), (u64(~o) << 32u) | u64(id_base + j), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
        });
        prim::block_sync();
        u32 rem = k - gt, neq = sm.cnt_eq;
        if (rem > 0u && neq > 0u) {
            dsi_bitonic_t<u64>(sm.tie, neq, tid, 0xFFFFFFFFFFFFFFFFull);
            for (u32 i = tid; i < rem; i += DS_IDX_SEL_THREADS) sm.pick[gt + i] = u32(sm.tie[i]);
            prim::block_sync();
        }
    } else {
        dsi_tile_visit(sc, len, tid, [&](bool ok, u32 j, float v) {
            if (ok && v != attn_neg_inf() && dsi_f32_order(v) > tb) {
                u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) sm.pick[pi] = id_base + j;
            }
        });
        prim::block_sync();
        u32 cnt = gt;
        for (u32 j0 = 0u; j0 < len && cnt < k; j0 += DS_IDX_SEL_THREADS) {
            u32 j = j0 + tid;
            dsi_tile_compact((j < len) && (sc[j] != attn_neg_inf()) && (dsi_f32_order(sc[j]) == tb), id_base + j, k, sm.pick, sm.scan, tid, cnt);
        }
    }
    return k;
}

TESSERA_FN u32 dsi_tile_extract_keys(
    const float* sc, u32 len, u32 id_base, u32 k, u32 tid, DsIdxSel11Smem& sm) {
    u32 m = dsi_tile_extract_topk(sc, len, id_base, k, tid, sm);
    for (u32 i = tid; i < m; i += DS_IDX_SEL_THREADS) {
        u32 id = sm.pick[i];
        sm.tie[i] = (u64(~dsi_f32_order(sc[id - id_base])) << 32u) | u64(id);
    }
    prim::block_sync();
    return m;
}

// Emits final sorted ascending IDs from unsorted u64 state[0..k).
TESSERA_FN void dsi_state_emit_final(
    const u64* state, u32 k, u32* dst, u32 tid, DsIdxSel11Smem& sm) {
    if (tid == 0u) sm.cnt_gt = 0u;
    prim::block_sync();
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) {
        u64 kv = state[i];
        if (kv != 0xFFFFFFFFFFFFFFFFull) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) sm.pick[pi] = u32(kv); }
    }
    prim::block_sync();
    u32 n = sm.cnt_gt;
    dsi_bitonic_sort(sm.pick, n, tid);
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = (i < n) ? sm.pick[i] : 0xFFFFFFFFu;
    prim::block_sync();
}

// Histograms matching keys across state and B.
template <u32 BINS>
TESSERA_FN u32 dsi_radix_hist_ab(
    u32* hist, const u64* state, u32 k, const u64* B, u32 nB,
    u64 pmask, u64 pref, u32 sh, u32 bm, u32 tid, u32 lane) {
    for (u32 i = tid; i < BINS; i += DS_IDX_SEL_THREADS) hist[i] = 0u;
    prim::block_sync();
    u32 my_sent = 0u;
    for (u32 i0 = 0u; i0 < k; i0 += DS_IDX_SEL_THREADS) {
        u32 i = i0 + tid; bool ok = i < k;
        u64 kv = ok ? state[i] : 0xFFFFFFFFFFFFFFFFull, desc = ~kv;
        bool v_ok = ok && (kv != 0xFFFFFFFFFFFFFFFFull);
        if (ok && !v_ok) my_sent++;
        bool m = v_ok && ((desc & pmask) == pref);
        dsi_hist_add(hist, m ? u32((desc >> sh) & u64(bm)) : 0u, m, lane);
    }
    for (u32 j0 = 0u; j0 < nB; j0 += DS_IDX_SEL_THREADS) {
        u32 j = j0 + tid; bool ok = j < nB;
        u64 desc = ok ? ~B[j] : 0ull;
        bool m = ok && ((desc & pmask) == pref);
        dsi_hist_add(hist, m ? u32((desc >> sh) & u64(bm)) : 0u, m, lane);
    }
    prim::block_sync();
    return my_sent;
}

// In-place radix merge of state and smem B.
template <u32 PER_T = 8u>
TESSERA_FN void dsi_radix_replace(
    u64* state, u32 k, const u64* B, u32 nB, bool is_last, u32* dst, u32 tid,
    DsIdxSel11Smem& sm, u32* work, u32 work_u32) {
    constexpr u32 BINS = PER_T * DS_IDX_SEL_THREADS;
    constexpr u32 BITS = (PER_T == 8u) ? 11u : 9u;
    u32 lane = tid & 31u, warp = tid >> 5u, tie_cap = 1u;
    while ((tie_cap << 2u) <= work_u32) tie_cap <<= 1u;
    u32 my_sent = dsi_radix_hist_ab<BINS>(work, state, k, B, nB, 0ull, 0ull, 64u - BITS, BINS - 1u, tid, lane);
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) my_sent += __shfl_xor_sync(0xFFFFFFFFu, my_sent, o);
    if (lane == 0u) sm.scan[warp] = my_sent;
    prim::block_sync();
    u32 n_sent = sm.scan[0] + sm.scan[1] + sm.scan[2] + sm.scan[3] + sm.scan[4] + sm.scan[5] + sm.scan[6] + sm.scan[7];
    prim::block_sync();

    u64 thr_key = 0xFFFFFFFFFFFFFFFEull;
    if (nB > n_sent) {
        dsi_rx_find<PER_T>(work, sm.scan, tid, k, sm.tb, sm.gt, sm.ok_f);
        u32 cur_sh = 64u - BITS, gt = sm.gt, cnt_tb = sm.ok_f;
        u64 pref = u64(sm.tb) << cur_sh;
        bool found = false;
        while (gt + cnt_tb > k && cur_sh > 0u) {
            if (cnt_tb <= tie_cap) {
                prim::block_sync();
                if (tid == 0u) sm.cnt_gt = 0u;
                prim::block_sync();
                u64* tbuf = reinterpret_cast<u64*>(work);
                u64 pmask = ~((1ull << cur_sh) - 1ull);
                for (u32 i0 = 0u; i0 < k; i0 += DS_IDX_SEL_THREADS) {
                    u32 i = i0 + tid; bool ok = i < k;
                    u64 kv = ok ? state[i] : 0xFFFFFFFFFFFFFFFFull;
                    dsi_tile_push_u64(ok && kv != 0xFFFFFFFFFFFFFFFFull && ((~kv & pmask) == pref), kv, sm.cnt_gt, tbuf, tie_cap, lane);
                }
                for (u32 j0 = 0u; j0 < nB; j0 += DS_IDX_SEL_THREADS) {
                    u32 j = j0 + tid; bool ok = j < nB;
                    u64 kv = ok ? B[j] : 0xFFFFFFFFFFFFFFFFull;
                    dsi_tile_push_u64(ok && ((~kv & pmask) == pref), kv, sm.cnt_gt, tbuf, tie_cap, lane);
                }
                prim::block_sync();
                u32 nt = min(sm.cnt_gt, tie_cap);
                dsi_bitonic_t<u64>(tbuf, nt, tid, 0xFFFFFFFFFFFFFFFFull);
                thr_key = tbuf[k - gt - 1u];
                prim::block_sync();
                found = true;
                break;
            }
            u32 w = min(BITS, cur_sh), sh = cur_sh - w, bm = (1u << w) - 1u;
            prim::block_sync();
            dsi_radix_hist_ab<BINS>(work, state, k, B, nB, ~((1ull << cur_sh) - 1ull), pref, sh, bm, tid, lane);
            dsi_rx_find<PER_T>(work, sm.scan, tid, k - gt, sm.tb, sm.gt, sm.ok_f);
            pref |= u64(sm.tb) << sh; gt += sm.gt; cnt_tb = sm.ok_f; cur_sh = sh;
        }
        if (!found) thr_key = ~pref;
        prim::block_sync();
    }
    if (tid == 0u) sm.cnt_gt = 0u;
    prim::block_sync();
    if (is_last) {
        for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) { u64 kv = state[i]; if (kv <= thr_key) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) work[pi] = u32(kv); } }
        for (u32 j = tid; j < nB; j += DS_IDX_SEL_THREADS) { u64 kv = B[j]; if (kv <= thr_key) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) work[pi] = u32(kv); } }
        prim::block_sync();
        u32 tot = min(sm.cnt_gt, k);
        dsi_bitonic_sort(work, tot, tid);
        for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = (i < tot) ? work[i] : 0xFFFFFFFFu;
        prim::block_sync();
        return;
    }
    for (u32 j = tid; j < nB; j += DS_IDX_SEL_THREADS) { if (B[j] <= thr_key) { u32 pi = atomicAdd(&sm.cnt_gt, 1u); if (pi < k) work[pi] = j; } }
    prim::block_sync();
    u32 n_in = sm.cnt_gt;
    prim::block_sync();
    if (tid == 0u) sm.cnt_gt = 0u;
    prim::block_sync();
    u64 my_max = 0ull;
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) {
        u64 kv = state[i];
        if (kv > thr_key) { u32 r = atomicAdd(&sm.cnt_gt, 1u); if (r < n_in) { kv = B[work[r]]; state[i] = kv; } }
        if (kv > my_max) my_max = kv;
    }
    prim::block_sync();
    u64 bm = dsi_block_max_u64(my_max, work, tid);
    if (tid == 0u) state[k] = bm;
    prim::block_sync();
}

// Stores extracted tile top-k and cutoff into state.
TESSERA_FN void dsi_tile_init_state(
    const float* sc, u32 id_base, u32 m, u32 k, u64* state, u32 tid, DsIdxSel11Smem& sm) {
    u64 my_max = 0ull;
    for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) {
        u64 kv = 0xFFFFFFFFFFFFFFFFull;
        if (i < m) { u32 id = sm.pick[i]; kv = (u64(~dsi_f32_order(sc[id - id_base])) << 32u) | u64(id); }
        state[i] = kv; if (kv > my_max) my_max = kv;
    }
    prim::block_sync();
    u64 bm = dsi_block_max_u64(my_max, sm.pick, tid);
    if (tid == 0u) state[k] = bm;
    prim::block_sync();
}

// Merges one L2-resident tile into running unsorted top-k state.
TESSERA_FN void dsi_tile_merge_1d(
    const float* sc, u32 len, u32 id_base, u32 k, bool is_first, bool is_last,
    u64* state, u32* dst, u32 tid, DsIdxSel11Smem& sm, u64* c_init = nullptr, u32 ctopk = 0u) {
    u32 lane = tid & 31u;
    if (is_first) {
        if (is_last) {
            u32 m = dsi_tile_extract_topk(sc, len, id_base, k, tid, sm);
            dsi_bitonic_sort(sm.pick, m, tid);
            for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = (i < m) ? sm.pick[i] : 0xFFFFFFFFu;
            prim::block_sync();
            return;
        }
        u32 m = dsi_tile_extract_topk(sc, len, id_base, k, tid, sm, c_init, ctopk);
        dsi_tile_init_state(sc, id_base, m, k, state, tid, sm);
        return;
    }
    if (tid == 0u) { reinterpret_cast<u64*>(sm.scan)[0] = state[k]; sm.cnt_eq = 0u; }
    prim::block_sync();
    u64 cut_key = reinterpret_cast<u64*>(sm.scan)[0];
    bool cut_sent = (cut_key == 0xFFFFFFFFFFFFFFFFull);
    u32 cut_ord = cut_sent ? 0u : ~u32(cut_key >> 32u);
    bool al16 = ((reinterpret_cast<u64>(sc) & 15ull) == 0ull);
    u32 v4 = al16 ? (len >> 2u) : 0u;
    const float4* sp4 = reinterpret_cast<const float4*>(sc);
    for (u32 i0 = 0u; i0 < v4; i0 += DS_IDX_SEL_THREADS) {
        u32 i = i0 + tid, j0 = i << 2u; bool ok = i < v4;
        float4 fv = ok ? sp4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        u32 o0 = (ok && fv.x != attn_neg_inf()) ? dsi_f32_order(fv.x) : 0u;
        u32 o1 = (ok && fv.y != attn_neg_inf()) ? dsi_f32_order(fv.y) : 0u;
        u32 o2 = (ok && fv.z != attn_neg_inf()) ? dsi_f32_order(fv.z) : 0u;
        u32 o3 = (ok && fv.w != attn_neg_inf()) ? dsi_f32_order(fv.w) : 0u;
        bool h0 = ok && fv.x != attn_neg_inf() && (cut_sent || o0 > cut_ord);
        bool h1 = ok && fv.y != attn_neg_inf() && (cut_sent || o1 > cut_ord);
        bool h2 = ok && fv.z != attn_neg_inf() && (cut_sent || o2 > cut_ord);
        bool h3 = ok && fv.w != attn_neg_inf() && (cut_sent || o3 > cut_ord);
        if (__any_sync(0xFFFFFFFFu, h0 || h1 || h2 || h3)) {
            dsi_tile_push_u64(h0, (u64(~o0) << 32u) | u64(id_base + j0), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
            dsi_tile_push_u64(h1, (u64(~o1) << 32u) | u64(id_base + j0 + 1u), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
            dsi_tile_push_u64(h2, (u64(~o2) << 32u) | u64(id_base + j0 + 2u), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
            dsi_tile_push_u64(h3, (u64(~o3) << 32u) | u64(id_base + j0 + 3u), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
        }
    }
    for (u32 j0 = v4 << 2u; j0 < len; j0 += DS_IDX_SEL_THREADS) {
        u32 j = j0 + tid; bool ok = j < len; float v = ok ? sc[j] : attn_neg_inf();
        bool v_ok = ok && (v != attn_neg_inf());
        u32 o = v_ok ? dsi_f32_order(v) : 0u;
        dsi_tile_push_u64(v_ok && (cut_sent || o > cut_ord), (u64(~o) << 32u) | u64(id_base + j), sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
    }
    prim::block_sync();
    u32 n_surv = sm.cnt_eq;
    if (n_surv == 0u) { if (is_last) dsi_state_emit_final(state, k, dst, tid, sm); return; }
    if (n_surv > DSI_R11_TIE) n_surv = dsi_tile_extract_keys(sc, len, id_base, k, tid, sm);
    dsi_radix_replace<8u>(state, k, sm.tie, n_surv, is_last, dst, tid, sm, sm.pick, DS_IDX_MAX_PICK);
}

// Reduces bs-sized score blocks to max in-place.
TESSERA_FN void dsi_reduce_blk_max(
    const float* sc, float* dst, u32 len, u32 nblk, u32 bs, bool last_inf, u32 tid) {
    for (u32 b0 = 0u; b0 < nblk; b0 += DS_IDX_SEL_THREADS) {
        u32 b = b0 + tid; float mx = attn_neg_inf();
        if (b < nblk) {
            if (last_inf && b + 1u == nblk) mx = __uint_as_float(0x7F800000u);
            else {
                u32 j0 = b * bs;
                if (bs == 8u && j0 + 8u <= len && ((reinterpret_cast<u64>(sc + j0) & 15ull) == 0ull)) {
                    const float4* sp4 = reinterpret_cast<const float4*>(sc + j0);
                    float4 a = sp4[0], d = sp4[1];
                    mx = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                } else for (u32 o = 0u; o < bs && j0 + o < len; o++) mx = fmaxf(mx, sc[j0 + o]);
            }
        }
        prim::block_sync();
        if (b < nblk) dst[b] = mx;
    }
    prim::block_sync();
}

// L2-resident bit-exact tiled streaming top-k and block-max selector.
TESSERA_FN void dsi_select_tiled(
    float* scores, const u32* slots, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 col_off, u32 sc_stride, u32 ratio, u32 topk, u32 ctopk, u32 bs, u32 ragged,
    DsIdxSel11Smem& sm) {
    u32 lm = blockIdx.x, m = m0 + lm;
    if (lm >= nm || m >= live_rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, out_w = topk + ctopk;
    u32* dst = out + u64(m) * u64(out_w);
    bool is_first = (col_off == 0u);
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? min((p + 1u) / ratio, max_cols) : 0u;
    if (klen == 0u) { if (is_first) for (u32 i = tid; i < out_w; i += DS_IDX_SEL_THREADS) dst[i] = 0xFFFFFFFFu; return; }
    if (col_off >= klen) return;
    u32 nblk = (ctopk > 0u) ? ((klen + bs - 1u) / bs) : 0u;
    bool is_last = (col_off + sc_stride >= klen), do_c = (ctopk > 0u && nblk > ctopk);
    u32 len = min(klen - col_off, sc_stride);
    float* sc = scores + u64(lm) * u64(sc_stride);
    u64 sc_words = (u64(nm) * u64(sc_stride) + 3ull) & ~3ull;
    u64* f_state = reinterpret_cast<u64*>(scores + sc_words) + u64(lm) * u64(topk + 1u);
    u32 tile_nblk = do_c ? ((len + bs - 1u) / bs) : 0u, b_base = do_c ? (col_off / bs) : 0u;
    u64* c_state = do_c ? (reinterpret_cast<u64*>(scores + sc_words) + u64(nm) * u64(topk + 1u) + u64(lm) * u64(ctopk + 1u)) : nullptr;

    // Fused single-pass bs=8 path for subsequent tiles.
    if (!is_first && klen > topk && do_c && bs == 8u) {
        if (tid == 0u) { reinterpret_cast<u64*>(sm.scan)[0] = f_state[topk]; reinterpret_cast<u64*>(sm.scan)[1] = c_state[ctopk]; sm.cnt_gt = sm.cnt_eq = 0u; }
        prim::block_sync();
        u64 f_cut = reinterpret_cast<u64*>(sm.scan)[0], c_cut = reinterpret_cast<u64*>(sm.scan)[1];
        bool f_sent = (f_cut == 0xFFFFFFFFFFFFFFFFull), c_sent = (c_cut == 0xFFFFFFFFFFFFFFFFull);
        u32 f_ord = f_sent ? 0u : ~u32(f_cut >> 32u), c_ord = c_sent ? 0u : ~u32(c_cut >> 32u);
        bool split = (topk <= 512u);
        u64* f_buf = split ? reinterpret_cast<u64*>(sm.pick) : sm.tie;
        u64* c_buf = split ? sm.tie : (sm.tie + 1024u);
        u32 f_cap = split ? 768u : 1024u, c_cap = split ? DSI_R11_TIE : 1024u;
        dsi_tile_visit_bs8(sc, len, tile_nblk, is_last, tid,
            [&](bool ok, u32 j, u32 o) {
                bool h = ok && (f_sent || o > f_ord);
                dsi_tile_push_u64(h, h ? ((u64(~o) << 32u) | u64(col_off + j)) : 0ull, sm.cnt_gt, f_buf, f_cap, lane);
            },
            [&](bool b_ok, u32 b, u32 mx) {
                bool h = b_ok && (mx != 0x007FFFFFu) && (c_sent || mx > c_ord);
                dsi_tile_push_u64(h, h ? ((u64(~mx) << 32u) | u64(b_base + b)) : 0ull, sm.cnt_eq, c_buf, c_cap, lane);
            });
        prim::block_sync();
        u32 f_surv = sm.cnt_gt, c_surv = sm.cnt_eq;
        if (f_surv == 0u) { if (is_last) dsi_state_emit_final(f_state, topk, dst, tid, sm); }
        else if (f_surv <= f_cap) {
            if (split) dsi_radix_replace<2u>(f_state, topk, f_buf, f_surv, is_last, dst, tid, sm, sm.pick + 1536u, 512u);
            else dsi_radix_replace<8u>(f_state, topk, f_buf, f_surv, is_last, dst, tid, sm, sm.pick, DS_IDX_MAX_PICK);
        } else {
            c_surv = 0xFFFFFFFFu;
            u32 fm = dsi_tile_extract_keys(sc, len, col_off, topk, tid, sm);
            dsi_radix_replace<8u>(f_state, topk, sm.tie, fm, is_last, dst, tid, sm, sm.pick, DS_IDX_MAX_PICK);
        }
        u32* cdst = dst + topk;
        if (c_surv == 0u) { if (is_last) dsi_state_emit_final(c_state, ctopk, cdst, tid, sm); }
        else if (c_surv <= c_cap) dsi_radix_replace<8u>(c_state, ctopk, c_buf, c_surv, is_last, cdst, tid, sm, sm.pick, DS_IDX_MAX_PICK);
        else if (tile_nblk <= DSI_R11_TIE) {
            if (tid == 0u) sm.cnt_eq = 0u;
            prim::block_sync();
            dsi_tile_visit_bs8(sc, len, tile_nblk, is_last, tid, [](bool, u32, u32) {},
                [&](bool b_ok, u32 b, u32 mx) {
                    bool h = b_ok && (mx != 0x007FFFFFu) && (c_sent || mx > c_ord);
                    dsi_tile_push_u64(h, h ? ((u64(~mx) << 32u) | u64(b_base + b)) : 0ull, sm.cnt_eq, sm.tie, DSI_R11_TIE, lane);
                });
            prim::block_sync();
            u32 nc = sm.cnt_eq;
            if (nc == 0u) { if (is_last) dsi_state_emit_final(c_state, ctopk, cdst, tid, sm); }
            else dsi_radix_replace<8u>(c_state, ctopk, sm.tie, nc, is_last, cdst, tid, sm, sm.pick, DS_IDX_MAX_PICK);
        } else {
            dsi_reduce_blk_max(sc, sc, len, tile_nblk, 8u, is_last, tid);
            dsi_tile_merge_1d(sc, tile_nblk, b_base, ctopk, false, is_last, c_state, cdst, tid, sm);
        }
        return;
    }

    bool fused_c0 = (is_first && !is_last && klen > topk && do_c && bs == 8u && tile_nblk <= ctopk);
    if (klen <= topk) { if (is_first) for (u32 i = tid; i < topk; i += DS_IDX_SEL_THREADS) dst[i] = (i < klen) ? i : 0xFFFFFFFFu; }
    else dsi_tile_merge_1d(sc, len, col_off, topk, is_first, is_last, f_state, dst, tid, sm, fused_c0 ? c_state : nullptr, fused_c0 ? ctopk : 0u);
    if (ctopk == 0u || fused_c0) return;
    u32* cdst = dst + topk;
    if (!do_c) { if (is_first) for (u32 b = tid; b < ctopk; b += DS_IDX_SEL_THREADS) cdst[b] = (b < nblk) ? b : 0xFFFFFFFFu; return; }
    dsi_reduce_blk_max(sc, sc, len, tile_nblk, bs, is_last, tid);
    dsi_tile_merge_1d(sc, tile_nblk, b_base, ctopk, is_first, is_last, c_state, cdst, tid, sm);
}
}  // namespace
#endif
