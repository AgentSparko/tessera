// CUDA Blackwell Tensor-Core sparse indexer + radix top-k for DeepSeek-V4.1.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "index_mx8.cuh"

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN u32 dsi_ld_bf16x2(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) return *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + idx);
    float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + idx);
    return attn_pack2<true>(v.x, v.y);
}

TESSERA_FN u32 dsi_e4m3x2_bf16x2(u16 q) {
    u32 h = attn_e4m3_f16x2(q);
    return attn_pack2<true>(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
}

TESSERA_FN u32 dsi_f32_order(float v) {
    u32 b = __float_as_uint(isnan(v) ? attn_neg_inf() : v);
    u32 mask = ((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

TESSERA_FN void dsi_load_k16_bf16(
    const void* k_buf, u32* dst_u32, u64 kr, u32 c8, u32 kd, u32 k_fmt) {
    if (k_fmt == 4u) {
        u64 off = kr * u64(kd) + u64(c8) * 16ull;
        const u8* p = static_cast<const u8*>(k_buf) + (off >> 4u) * 9ull;
        float sc = mma::e4m3_to_f32(p[0]);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 b = p[1u + i];
            float v0 = prim::from_e2m1(b & 0xFu) * sc;
            float v1 = prim::from_e2m1(b >> 4u) * sc;
            dst_u32[i] = attn_pack2<true>(v0, v1);
        }
    } else if (k_fmt == 2u) {
        u64 off = kr * u64(kd) + u64(c8) * 16ull;
        uint4 r = *reinterpret_cast<const uint4*>(static_cast<const u8*>(k_buf) + off);
        *reinterpret_cast<uint4*>(dst_u32) = make_uint4(
            dsi_e4m3x2_bf16x2(u16(r.x)), dsi_e4m3x2_bf16x2(u16(r.x >> 16u)),
            dsi_e4m3x2_bf16x2(u16(r.y)), dsi_e4m3x2_bf16x2(u16(r.y >> 16u)));
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = make_uint4(
            dsi_e4m3x2_bf16x2(u16(r.z)), dsi_e4m3x2_bf16x2(u16(r.z >> 16u)),
            dsi_e4m3x2_bf16x2(u16(r.w)), dsi_e4m3x2_bf16x2(u16(r.w >> 16u)));
    } else if (k_fmt == 1u) {
        u64 off = kr * u64(kd) + u64(c8) * 16ull;
        const u16* p = static_cast<const u16*>(k_buf) + off;
        *reinterpret_cast<uint4*>(dst_u32) = *reinterpret_cast<const uint4*>(p);
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = *reinterpret_cast<const uint4*>(p + 8u);
    } else {
        u64 off = kr * u64(kd) + u64(c8) * 16ull;
        const float* p = static_cast<const float*>(k_buf) + off;
        float4 v0 = *reinterpret_cast<const float4*>(p);
        float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
        float4 v2 = *reinterpret_cast<const float4*>(p + 8u);
        float4 v3 = *reinterpret_cast<const float4*>(p + 12u);
        *reinterpret_cast<uint4*>(dst_u32) = make_uint4(
            attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
            attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = make_uint4(
            attn_pack2<true>(v2.x, v2.y), attn_pack2<true>(v2.z, v2.w),
            attn_pack2<true>(v3.x, v3.y), attn_pack2<true>(v3.z, v3.w));
    }
}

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

// Scalar/general scorer for arbitrary (ih, id) shapes.
TESSERA_FN void dsi_score_gen(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ih, u32 id, u32 ratio, u32 kd, u32 has_cand, u32 cand_stride, u32 cand_off,
    u32 cand_len, u32 bs, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {
    u32 lm = blockIdx.y;
    u32 c = blockIdx.x * DS_IDX_SCORE_THREADS + threadIdx.x;
    u32 m = m0 + lm;
    if (lm >= nm || m >= live_rows || c >= max_cols) return;
    u64 out_off = u64(lm) * u64(max_cols) + u64(c);
    u32 s = (ragged != 0u) ? slots[m] : (m / live_ctx);
    u32 p = (ragged != 0u) ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) {
        if (has_cand != 0u) scores[out_off] = attn_neg_inf();
        return;
    }
    u32 klen = (p + 1u) / ratio;
    if (has_cand == 0u && c >= klen) return;
    u32 tok = 0u;
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    if (!dsi_resolve_col(c, klen, has_cand, cand, c_row, cand_len, bs, tok)) {
        scores[out_off] = attn_neg_inf();
        return;
    }
    u64 prow = dsi_krow(ragged, pt, s, tok, ratio, ctx_param, pshift);
    u64 k_base = prow * u64(kd);
    u64 q_base = u64(m) * u64(ih * id);
    u64 w_base = u64(m) * u64(ih);
    float tot = 0.0f;
    for (u32 h = 0u; h < ih; h++) {
        u64 qh = q_base + u64(h) * u64(id);
        float dot = 0.0f;
        for (u32 d = 0u; d < id; d++) {
            float kv;
            if (k_fmt == 4u) {
                u64 o = k_base + d;
                const u8* pb = static_cast<const u8*>(k_buf) + (o >> 4u) * 9ull;
                u32 sub = u32(o & 15u);
                u32 b = pb[1u + (sub >> 1u)];
                kv = prim::from_e2m1(((sub & 1u) != 0u) ? (b >> 4u) : (b & 0xFu)) * mma::e4m3_to_f32(pb[0]);
            } else {
                kv = dsi_ld_f(k_buf, k_base + d, k_fmt);
            }
            dot += dsi_ld_f(q, qh + d, q_fmt) * kv;
        }
        if (dot > 0.0f) tot += dot * dsi_ld_f(w, w_base + h, w_fmt);
    }
    scores[out_off] = tot;
}

// In-place shared-memory bitonic sort ascending for n <= 2048.
TESSERA_FN void dsi_bitonic_sort(u32* arr, u32 n, u32 tid) {
    if (n <= 1u) return;
    u32 pow2 = 1u;
    while (pow2 < n) pow2 <<= 1u;
    for (u32 i = n + tid; i < pow2; i += DS_IDX_SEL_THREADS) arr[i] = 0xFFFFFFFFu;
    prim::block_sync();
    for (u32 k = 2u; k <= pow2; k <<= 1u) {
        for (u32 j = k >> 1u; j > 0u; j >>= 1u) {
            for (u32 i = tid; i < pow2; i += DS_IDX_SEL_THREADS) {
                u32 ixj = i ^ j;
                if (ixj > i) {
                    u32 a = arr[i], b = arr[ixj];
                    bool asc = (i & k) == 0u;
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            prim::block_sync();
        }
    }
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
    if (n_valid <= limit_k) {
        if (KNOWN_VALID) {
            for (u32 i = tid; i < take; i += DS_IDX_SEL_THREADS) s_pick[i] = fetch_id(i);
            prim::block_sync();
        } else {
            u32 cnt = 0u;
            for (u32 i0 = 0u; i0 < count; i0 += DS_IDX_SEL_THREADS) {
                u32 i = i0 + tid;
                bool ok = (i < count) && (fetch_val(i) != attn_neg_inf());
                u32 bmask = __ballot_sync(0xFFFFFFFFu, ok);
                u32 w_off = __popc(bmask & ((1u << lane) - 1u));
                if (lane == 31u) s_scan[warp] = __popc(bmask);
                prim::block_sync();
                u32 wb = 0u, tot = 0u;
                for (u32 w = 0u; w < 8u; w++) {
                    if (w < warp) wb += s_scan[w];
                    tot += s_scan[w];
                }
                if (ok) {
                    u32 slot_i = cnt + wb + w_off;
                    if (slot_i < take) s_pick[slot_i] = fetch_id(i);
                }
                cnt += tot;
                prim::block_sync();
            }
        }
        dsi_bitonic_sort(s_pick, take, tid);
        for (u32 i = tid; i < take; i += DS_IDX_SEL_THREADS) dst[i] = s_pick[i];
        prim::block_sync();
        return;
    }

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
        }
    }
    dsi_bitonic_sort(s_pick, take, tid);
    for (u32 i = tid; i < take; i += DS_IDX_SEL_THREADS) dst[i] = s_pick[i];
    prim::block_sync();
}

TESSERA_FN void dsi_select(
    const float* scores, const u32* cand, const u32* slots, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs, u32 ragged) {
    u32 lm = blockIdx.x;
    u32 m = m0 + lm;
    if (lm >= nm || m >= live_rows) return;
    u32 tid = threadIdx.x;
    u32 out_w = topk + ctopk;
    u32* dst = out + u64(m) * u64(out_w);
    for (u32 i = tid; i < out_w; i += DS_IDX_SEL_THREADS) dst[i] = 0xFFFFFFFFu;
    prim::block_sync();

    u32 s = (ragged != 0u) ? slots[m] : (m / live_ctx);
    u32 p = (ragged != 0u) ? positions[m] : (m % live_ctx);
    if (s >= seqs || p >= live_ctx) return;
    u32 klen = (p + 1u) / ratio;
    if (klen == 0u) return;

    __shared__ u32 hist[256];
    __shared__ u32 s_scan[8], s_scan2[8], s_scan3[8];
    __shared__ u32 s_pick[DS_IDX_MAX_PICK];
    __shared__ u32 s_prefix, s_rem, s_valid, s_flags;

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
            s_scan[w] = last;
            s_scan2[w] = max_v1;
            s_scan3[w] = (min_b1 << 1u) | id_ok;
        }
        prim::block_sync();
        if (tid == 0u) {
            u32 mx = 0u, mv = 0u, mb = clen + 1u, id_all = 1u;
            for (u32 w = 0u; w < 8u; w++) {
                mx = max(mx, s_scan[w]);
                mv = max(mv, s_scan2[w]);
                mb = min(mb, s_scan3[w] >> 1u);
                id_all &= (s_scan3[w] & 1u);
            }
            s_valid = mx;
            s_flags = id_all | ((mb >= mv) ? 2u : 0u);
        }
        prim::block_sync();
        n_cols = s_valid;
        is_id = (s_flags & 1u) != 0u;
        compact = (s_flags & 2u) != 0u;
    }

    auto cand_id = [&](u32 c) -> u32 {
        if (is_id) return c;
        u32 cb = pow2_bs ? (c >> bs_sh) : (c / bs);
        u32 rem = pow2_bs ? (c & bs_mask) : (c % bs);
        return cand[c_row + cb] * bs + rem;
    };
    if (is_id && n_cols <= topk) {
        for (u32 i = tid; i < n_cols; i += DS_IDX_SEL_THREADS) dst[i] = i;
        prim::block_sync();
    } else if (n_cols > 0u) {
        if (compact) {
            dsi_radix_topk<true>(
                n_cols, topk, dst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                [&](u32 c) { return sc[c]; }, cand_id);
        } else {
            dsi_radix_topk<false>(
                n_cols, topk, dst, tid, hist, s_scan, s_pick, s_prefix, s_rem, s_valid,
                [&](u32 c) {
                    u32 cb = pow2_bs ? (c >> bs_sh) : (c / bs);
                    u32 rem = pow2_bs ? (c & bs_mask) : (c % bs);
                    u32 b = cand[c_row + cb];
                    if (b == 0xFFFFFFFFu || u64(b) * u64(bs) + u64(rem) >= u64(klen)) {
                        return attn_neg_inf();
                    }
                    return sc[c];
                },
                cand_id);
        }
    }

    if (ctopk > 0u) {
        u32 nblk = (klen + bs - 1u) / bs;
        u32* cdst = dst + topk;
        if (nblk <= ctopk) {
            for (u32 b = tid; b < nblk; b += DS_IDX_SEL_THREADS) cdst[b] = b;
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

}  // namespace

#define DSI_BATCH_ENTRY(NAME, SCORE_CALL)                                                          \
    extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void NAME(                         \
        const void* q, const void* w, const void* k_buf, const u32* cand,                          \
        const u32* slots, const u32* positions, u32* out, float* scores, const u32* pt,            \
        u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,             \
        u32 tile_cols, u32 ih, u32 id, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 has_cand,       \
        u32 cand_stride, u32 cand_off, u32 cand_len, u32 bs, u32 ragged, u32 ctx_param,            \
        u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {                                             \
        if (mode == 0u) {                                                                          \
            SCORE_CALL;                                                                            \
        } else if (mode == 1u) {                                                                   \
            dsi_score_gen(q, w, k_buf, cand, slots, positions, scores, pt,                         \
                          m0, nm, live_rows, seqs, live_ctx, max_cols,                             \
                          ih, id, ratio, kd, has_cand, cand_stride, cand_off,                      \
                          cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt);           \
        } else {                                                                                   \
            dsi_select(scores, cand, slots, positions, out,                                        \
                       m0, nm, live_rows, seqs, live_ctx, max_cols,                                \
                       ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged);           \
        }                                                                                          \
    }

#define DSI_BATCH_MX8_ENTRY(NAME, SCORE_CALL)                                                      \
    extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void NAME(                         \
        const void* q, const void* w, const void* k_buf, const u32* cand,                          \
        const u32* slots, const u32* positions, u32* out, float* scores, const u32* pt,            \
        u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,             \
        u32 tile_cols, u32 ih, u32 id, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 has_cand,       \
        u32 cand_stride, u32 cand_off, u32 cand_len, u32 bs, u32 ragged, u32 ctx_param,            \
        u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {                                             \
        (void)id;                                                                                  \
        if (mode == 0u) {                                                                          \
            SCORE_CALL;                                                                            \
        } else {                                                                                   \
            dsi_select(scores, cand, slots, positions, out,                                        \
                       m0, nm, live_rows, seqs, live_ctx, max_cols,                                \
                       ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged);           \
        }                                                                                          \
    }

DSI_BATCH_ENTRY(
    tessera_ds41_idx_batch,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
DSI_BATCH_MX8_ENTRY(
    tessera_ds41_idx_batch_mx8,
    dsi_score_mx8(q, w, k_buf, slots, positions, scores, pt,
                  m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                  ih, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
DSI_BATCH_MX8_ENTRY(
    tessera_ds41_idx_batch_cand_mx8,
    dsi_score_cand_mx8(q, w, k_buf, cand, slots, positions, scores, pt,
                       m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                       ih, ratio, kd, cand_stride, cand_off, cand_len, bs,
                       ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
#else
DSI_BATCH_ENTRY(
    tessera_ds41_idx_batch_mx8,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
DSI_BATCH_ENTRY(
    tessera_ds41_idx_batch_cand_mx8,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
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

DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_tc, DS_IDX_SCORE_THREADS,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 0u, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))

DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_gen, DS_IDX_SCORE_THREADS,
    dsi_score_gen(q, w, k_buf, cand, slots, positions, scores, pt,
                  0u, nm, live_rows, seqs, live_ctx, max_cols,
                  ih, id, ratio, kd, has_cand, cand_stride, cand_off,
                  cand_len, bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_mx8, DS_IDX_MX8_THREADS,
    dsi_score_mx8(q, w, k_buf, slots, positions, scores, pt,
                  0u, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                  ih, ratio, kd, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_cand_mx8, DS_IDX_MX8_THREADS,
    dsi_score_cand_mx8(q, w, k_buf, cand, slots, positions, scores, pt,
                       0u, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                       ih, ratio, kd, cand_stride, cand_off, cand_len, bs,
                       ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
#else
DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_mx8, DS_IDX_MX8_THREADS,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 0u, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
DSI_SCORE_ENTRY(
    tessera_ds41_idx_score_cand_mx8, DS_IDX_MX8_THREADS,
    dsi_score_tc(q, w, k_buf, cand, slots, positions, scores, pt,
                 0u, nm, live_rows, seqs, live_ctx, max_cols, tile_cols,
                 ih, ratio, kd, has_cand, cand_stride, cand_off, cand_len,
                 bs, ragged, ctx_param, pshift, q_fmt, w_fmt, k_fmt))
#endif

extern "C" __global__ __launch_bounds__(DS_IDX_SEL_THREADS) void tessera_ds41_idx_select(
    const float* scores, const u32* cand, const u32* slots, const u32* positions, u32* out,
    u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 topk, u32 ctopk, u32 has_cand, u32 cand_stride, u32 cand_off, u32 bs,
    u32 ragged) {
    dsi_select(scores, cand, slots, positions, out,
               0u, nm, live_rows, seqs, live_ctx, max_cols,
               ratio, topk, ctopk, has_cand, cand_stride, cand_off, bs, ragged);
}

#endif
