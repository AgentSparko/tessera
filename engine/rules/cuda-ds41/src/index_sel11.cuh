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
}  // namespace
#endif
