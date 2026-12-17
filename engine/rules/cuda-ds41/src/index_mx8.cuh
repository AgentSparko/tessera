// Blackwell sm_120+ MXFP8 Tensor-Core sparse indexer scorers.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DS_IDX_SCORE_THREADS = 128u;
constexpr u32 DS_IDX_MX8_THREADS = 256u;
constexpr u32 DS_IDX_SEL_THREADS = 256u;
constexpr u32 DS_IDX_MAX_PICK = 2048u;

TESSERA_FN float dsi_ld_f(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) return __int_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    if (fmt == 2u) return mma::e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 dsi_ld_f4(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
        return make_float4(__int_as_float(u.x << 16u), __int_as_float(u.x & 0xFFFF0000u),
                           __int_as_float(u.y << 16u), __int_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
}

TESSERA_FN void dsi_relu_pair(float out[2], const float s[4], float w0, float w8) {
    out[0] = fmaxf(s[0], 0.0f) * w0 + fmaxf(s[2], 0.0f) * w8;
    out[1] = fmaxf(s[1], 0.0f) * w0 + fmaxf(s[3], 0.0f) * w8;
}

TESSERA_FN void dsi_relu_pair_acc(
    float* out, const float s[4], float w0, float w8, bool first) {
    float r0 = fmaxf(s[0], 0.0f) * w0 + fmaxf(s[2], 0.0f) * w8;
    float r1 = fmaxf(s[1], 0.0f) * w0 + fmaxf(s[3], 0.0f) * w8;
    out[0] = first ? r0 : (out[0] + r0);
    out[1] = first ? r1 : (out[1] + r1);
}

TESSERA_FN bool dsi_resolve_col(
    u32 col, u32 klen, u32 has_cand, const u32* cand, u64 c_row, u32 cand_len, u32 bs, u32& tok) {
    if (has_cand == 0u) {
        tok = col;
        return col < klen;
    }
    u32 cb, rem;
    if ((bs & (bs - 1u)) == 0u) {
        u32 sh = __ffs(bs) - 1u;
        cb = col >> sh;
        rem = col & (bs - 1u);
    } else {
        cb = col / bs;
        rem = col % bs;
    }
    if (cb >= cand_len) return false;
    u32 b = cand[c_row + cb];
    if (b == 0xFFFFFFFFu) return false;
    tok = b * bs + rem;
    return tok < klen;
}

TESSERA_FN u64 dsi_krow(
    u32 ragged, const u32* pt, u32 slot, u32 tok, u32 ratio, u32 ctx_param, u32 pshift) {
    if (ragged != 0u) return kv_row_at(pt, slot, tok * ratio, ctx_param, pshift);
    return u64(slot) * u64(ctx_param) + u64(tok * ratio + ratio - 1u);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct alignas(16) DsIdxMx8Smem {
    u8 k[2][32][128];
    u8 ksc[2][32][4];
    u32 my_klen[8], my_slot[8], max_klen, same_slot, cur_slot, c_lim;
};

struct alignas(16) DsIdxCandMx8Smem {
    u8 k[2][64][128];
    u8 ksc[2][64][4];
    u8 valid[2][64];
    u32 my_klen[8], my_slot[8], row_lim[8];
    u64 my_crow[8];
    u32 max_klen, same_slot, cur_slot, c_lim, shared_mode, ident;
    u64 cur_crow;
};

TESSERA_FN u32 dsi_pack4_e2m1(u32 q16, u32 se_h2, float se) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    (void)se;
    u32 r;
    asm("{.reg .b8 b0, b1; .reg .b16 lo, hi, q0, q1; .reg .b32 h0, h1; "
        "mov.b32 {lo, hi}, %1; mov.b16 {b0, b1}, lo; "
        "cvt.rn.f16x2.e2m1x2 h0, b0; cvt.rn.f16x2.e2m1x2 h1, b1; "
        "mul.rn.f16x2 h0, h0, %2; mul.rn.f16x2 h1, h1, %2; "
        "cvt.rn.satfinite.e4m3x2.f16x2 q0, h0; cvt.rn.satfinite.e4m3x2.f16x2 q1, h1; "
        "mov.b32 %0, {q0, q1};}"
        : "=r"(r)
        : "r"(q16), "r"(se_h2));
    return r;
#else
    (void)se_h2;
    return mla_pack4_fp8(
        make_float4(prim::from_e2m1(q16 & 0xFu), prim::from_e2m1((q16 >> 4u) & 0xFu),
                    prim::from_e2m1((q16 >> 8u) & 0xFu), prim::from_e2m1((q16 >> 12u) & 0xFu)),
        se);
#endif
}

TESSERA_FN void dsi_load_k16_mx8(
    const void* k_buf, u8 k_dst[128], u8 ksc_dst[4], u32 kr, u32 c, bool ok,
    u64 prow, u32 kd, u32 k_fmt) {
    u32 ds = c >> 1u;
    u32 sw = (c ^ (kr & 7u)) << 4u;
    if (k_fmt == 2u) {
        uint4 v = ok ? __ldg(reinterpret_cast<const uint4*>(
                           static_cast<const u8*>(k_buf) + prow * u64(kd) + u64(c) * 16ull))
                     : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&k_dst[sw]) = v;
        if ((c & 1u) == 0u) ksc_dst[ds] = 0x7Fu;
    } else if (k_fmt == 4u) {
        u32 b_lo = 0u, b_hi = 0u, mx = 0u;
        float sc = 0.0f, amax = 0.0f;
        if (ok) {
            u64 off = prow * u64(kd) + u64(c) * 16ull;
            const u8* p = static_cast<const u8*>(k_buf) + (off >> 4u) * 9ull;
            sc = mma::e4m3_to_f32(p[0]);
            b_lo = u32(p[1]) | (u32(p[2]) << 8u) | (u32(p[3]) << 16u) | (u32(p[4]) << 24u);
            b_hi = u32(p[5]) | (u32(p[6]) << 8u) | (u32(p[7]) << 16u) | (u32(p[8]) << 24u);
#pragma unroll
            for (u32 sh = 0u; sh < 32u; sh += 4u) {
                mx = max(mx, (b_lo >> sh) & 7u);
                mx = max(mx, (b_hi >> sh) & 7u);
            }
            amax = prim::from_e2m1(mx) * sc;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
        float inv;
        u32 sb = mma::mx_scale(amax, inv);
        float se = (ok && mx != 0u) ? (sc * inv) : 0.0f;
        u32 se_h2 = 0u;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
        asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(se_h2) : "f"(se));
#endif
        u32* dst4 = reinterpret_cast<u32*>(&k_dst[sw]);
        dst4[0] = dsi_pack4_e2m1(b_lo, se_h2, se);
        dst4[1] = dsi_pack4_e2m1(b_lo >> 16u, se_h2, se);
        dst4[2] = dsi_pack4_e2m1(b_hi, se_h2, se);
        dst4[3] = dsi_pack4_e2m1(b_hi >> 16u, se_h2, se);
        if ((c & 1u) == 0u) ksc_dst[ds] = u8(sb);
    } else {
        float amax = 0.0f;
        u64 off = 0ull;
        if (ok) {
            off = prow * u64(kd) + u64(c) * 16ull;
#pragma unroll
            for (u32 g4 = 0u; g4 < 4u; g4++) {
                float4 fv = dsi_ld_f4(k_buf, off + g4 * 4u, k_fmt);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)),
                                         fmaxf(fabsf(fv.z), fabsf(fv.w))));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
        float inv;
        u32 sb = mma::mx_scale(amax, inv);
        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            pk = make_uint4(
                mla_pack4_fp8(dsi_ld_f4(k_buf, off, k_fmt), inv),
                mla_pack4_fp8(dsi_ld_f4(k_buf, off + 4u, k_fmt), inv),
                mla_pack4_fp8(dsi_ld_f4(k_buf, off + 8u, k_fmt), inv),
                mla_pack4_fp8(dsi_ld_f4(k_buf, off + 12u, k_fmt), inv));
        }
        *reinterpret_cast<uint4*>(&k_dst[sw]) = pk;
        if ((c & 1u) == 0u) ksc_dst[ds] = u8(sb);
    }
}

TESSERA_FN void dsi_load_q_mx8_ds(
    const void* q, u32 m, u32 ih, u32 h0, u32 ds, u32 rg, u32 t, u32 lane,
    u32 q_fmt, u32 qr[4], u32& qsc) {
    u64 qb = u64(m) * u64(ih) * 128ull + u64(h0) * 128ull;
    u32 k0 = (ds << 5u) + (t << 2u);
    float4 a0 = dsi_ld_f4(q, qb + u64(rg) * 128ull + k0, q_fmt);
    float4 b0 = dsi_ld_f4(q, qb + u64(rg) * 128ull + k0 + 16u, q_fmt);
    float4 a1 = dsi_ld_f4(q, qb + u64(rg + 8u) * 128ull + k0, q_fmt);
    float4 b1 = dsi_ld_f4(q, qb + u64(rg + 8u) * 128ull + k0 + 16u, q_fmt);
    float inv0, inv1;
    u32 sc0 = mla_max4_scale(a0, b0, inv0);
    u32 sc1 = mla_max4_scale(a1, b1, inv1);
    qsc = (lane & 1u) ? sc1 : sc0;
    qr[0] = mla_pack4_fp8(a0, inv0);
    qr[1] = mla_pack4_fp8(a1, inv1);
    qr[2] = mla_pack4_fp8(b0, inv0);
    qr[3] = mla_pack4_fp8(b1, inv1);
}

TESSERA_FN void dsi_load_q_mx8(
    const void* q, const void* w, u32 m, u32 ih, u32 h0, u32 rg, u32 t, u32 lane,
    u32 q_fmt, u32 w_fmt, u32 qr[4][4], u32 qsc[4], float& w0, float& w8) {
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qr[ds], qsc[ds]);
    }
    w0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
    w8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
}

TESSERA_FN void dsi_mma_mx8_16h(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4],
    const u32 qr[4][4], const u32 qsc[4], float w0, float w8,
    u32 krow0, u32 k_ch_bit, u32 l_row7, u32 rg, float acc[8], bool first) {
    float s0[4] = {}, s1[4] = {};
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
        u32 kb[4];
        attn_ldm_x4(kb, &k_smem[krow0][k_sw]);
        mma::mma_mx8(s0, qr[ds], kb, qsc[ds], u32(ksc_smem[rg][ds]));
        mma::mma_mx8(s1, qr[ds], kb + 2u, qsc[ds], u32(ksc_smem[8u + rg][ds]));
    }
    dsi_relu_pair_acc(acc + 0u, s0, w0, w8, first);
    dsi_relu_pair_acc(acc + 2u, s1, w0, w8, first);
    s0[0] = s0[1] = s0[2] = s0[3] = 0.0f;
    s1[0] = s1[1] = s1[2] = s1[3] = 0.0f;
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
        u32 kb[4];
        attn_ldm_x4(kb, &k_smem[krow0 + 16u][k_sw]);
        mma::mma_mx8(s0, qr[ds], kb, qsc[ds], u32(ksc_smem[16u + rg][ds]));
        mma::mma_mx8(s1, qr[ds], kb + 2u, qsc[ds], u32(ksc_smem[24u + rg][ds]));
    }
    dsi_relu_pair_acc(acc + 4u, s0, w0, w8, first);
    dsi_relu_pair_acc(acc + 6u, s1, w0, w8, first);
}

TESSERA_FN void dsi_mx8_reduce_store(
    const float acc[8], float* scores, u64 sc_base, u32 j0, u32 lim, u32 rg, u32 t) {
    bool hi1 = (rg & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (rg & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
    q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);
    if (rg >= 4u) return;
    u32 c = ((rg & 1u) << 1u) | (rg >> 1u);
    u32 k0 = j0 + (c << 3u) + (t << 1u);
    if (k0 + 1u < lim && ((sc_base + k0) & 1ull) == 0ull) {
        *reinterpret_cast<float2*>(scores + sc_base + k0) = make_float2(q0, q1);
    } else {
        if (k0 < lim) scores[sc_base + k0] = q0;
        if (k0 + 1u < lim) scores[sc_base + k0 + 1u] = q1;
    }
}

// Blackwell 8-row mma_mx8 scorer for has_cand==0, id==128, ih%16==0.
TESSERA_FN void dsi_score_mx8(
    const void* q, const void* w, const void* k_buf,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, u32 k_fmt) {
    __shared__ DsIdxMx8Smem sm;
    u32 r0 = blockIdx.y << 3u;
    u32 c_begin = blockIdx.x * tile_cols;
    u32 c_end = min(c_begin + tile_cols, max_cols);
    if (r0 >= nm || c_begin >= c_end) return;
    u32 nr = min(nm - r0, 8u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (tid < 8u) {
        bool ok = tid < nr && (m0 + r0 + tid) < live_rows;
        u32 m = m0 + r0 + tid;
        u32 s = ok ? ((ragged != 0u) ? slots[m] : (m / live_ctx)) : 0u;
        u32 p = ok ? ((ragged != 0u) ? positions[m] : (m % live_ctx)) : 0u;
        sm.my_klen[tid] = (ok && s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
        sm.my_slot[tid] = s;
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 mk = 0u, same = 1u, s0 = 0xFFFFFFFFu;
        for (u32 i = 0u; i < nr; i++) {
            u32 kl = sm.my_klen[i];
            if (kl > 0u) {
                if (s0 == 0xFFFFFFFFu) s0 = sm.my_slot[i];
                else if (sm.my_slot[i] != s0) same = 0u;
                mk = max(mk, kl);
            }
        }
        sm.max_klen = mk;
        sm.same_slot = same;
    }
    prim::block_sync();

    if (sm.max_klen == 0u || c_begin >= sm.max_klen) return;
    u32 lm = r0 + warp;
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    u64 sc_base = u64(lm) * u64(max_cols);

    u32 rg = lane >> 2u, t = lane & 3u;
    u32 qr[2][4][4], qsc[2][4];
    float w0[2] = {}, w8[2] = {};
    if (my_klen > c_begin) {
        u32 m = m0 + lm;
        dsi_load_q_mx8(q, w, m, ih, 0u, rg, t, lane, q_fmt, w_fmt, qr[0], qsc[0], w0[0], w8[0]);
        if (ih >= 32u) {
            dsi_load_q_mx8(q, w, m, ih, 16u, rg, t, lane, q_fmt, w_fmt, qr[1], qsc[1], w0[1], w8[1]);
        }
    }
    auto load_k = [&](u32 st, u32 j0) {
        u32 kr = tid >> 3u, c = tid & 7u;
        u32 cc = j0 + kr;
        bool ok = cc < sm.c_lim;
        u32 pr_lo = 0u, pr_hi = 0u;
        if (c == 0u && ok) {
            u64 pr = dsi_krow(ragged, pt, sm.cur_slot, cc, ratio, ctx_param, pshift);
            pr_lo = u32(pr);
            pr_hi = u32(pr >> 32u);
        }
        u32 src = lane & 24u;
        pr_lo = __shfl_sync(0xFFFFFFFFu, pr_lo, src);
        pr_hi = __shfl_sync(0xFFFFFFFFu, pr_hi, src);
        u64 prow = u64(pr_lo) | (u64(pr_hi) << 32u);
        dsi_load_k16_mx8(k_buf, sm.k[st][kr], sm.ksc[st][kr], kr, c, ok, prow, kd, k_fmt);
    };

    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch_bit = (lane >> 3u) & 1u;
    u32 l_row7 = lane & 7u;
    u32 passes = sm.same_slot ? 1u : nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        if (pass > 0u) prim::block_sync();
        if (tid == 0u) {
            u32 s_use = sm.my_slot[pass];
            if (sm.same_slot) {
                for (u32 i = 0u; i < nr; i++) {
                    if (sm.my_klen[i] > 0u) { s_use = sm.my_slot[i]; break; }
                }
            }
            sm.cur_slot = s_use;
            u32 lim = sm.same_slot ? sm.max_klen : sm.my_klen[pass];
            sm.c_lim = min(lim, c_end);
        }
        prim::block_sync();
        if (c_begin >= sm.c_lim) continue;
        u32 st = 0u;
        load_k(0u, c_begin);
        prim::block_sync();
        for (u32 j0 = c_begin; j0 < sm.c_lim; j0 += 32u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 32u < sm.c_lim);
            if (has_next) load_k(nst, j0 + 32u);
            bool active = sm.same_slot ? (j0 < my_klen) : (warp == pass && j0 < my_klen);
            if (active) {
                float acc[8];
                dsi_mma_mx8_16h(sm.k[st], sm.ksc[st], qr[0], qsc[0], w0[0], w8[0],
                                krow0, k_ch_bit, l_row7, rg, acc, true);
                if (ih >= 32u) {
                    dsi_mma_mx8_16h(sm.k[st], sm.ksc[st], qr[1], qsc[1], w0[1], w8[1],
                                    krow0, k_ch_bit, l_row7, rg, acc, false);
                }
                if (ih > 32u) {
                    u32 m = m0 + lm;
#pragma unroll 1
                    for (u32 h0 = 32u; h0 < ih; h0 += 16u) {
                        float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
                        float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
                        float s0[4] = {}, s1[4] = {};
#pragma unroll 1
                        for (u32 ds = 0u; ds < 4u; ds++) {
                            u32 qh[4], hsc, kb[4];
                            dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                            u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                            attn_ldm_x4(kb, &sm.k[st][krow0][k_sw]);
                            mma::mma_mx8(s0, qh, kb, hsc, u32(sm.ksc[st][rg][ds]));
                            mma::mma_mx8(s1, qh, kb + 2u, hsc, u32(sm.ksc[st][8u + rg][ds]));
                        }
                        dsi_relu_pair_acc(acc + 0u, s0, hw0, hw8, false);
                        dsi_relu_pair_acc(acc + 2u, s1, hw0, hw8, false);
                        s0[0] = s0[1] = s0[2] = s0[3] = 0.0f;
                        s1[0] = s1[1] = s1[2] = s1[3] = 0.0f;
#pragma unroll 1
                        for (u32 ds = 0u; ds < 4u; ds++) {
                            u32 qh[4], hsc, kb[4];
                            dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                            u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                            attn_ldm_x4(kb, &sm.k[st][krow0 + 16u][k_sw]);
                            mma::mma_mx8(s0, qh, kb, hsc, u32(sm.ksc[st][16u + rg][ds]));
                            mma::mma_mx8(s1, qh, kb + 2u, hsc, u32(sm.ksc[st][24u + rg][ds]));
                        }
                        dsi_relu_pair_acc(acc + 4u, s0, hw0, hw8, false);
                        dsi_relu_pair_acc(acc + 6u, s1, hw0, hw8, false);
                    }
                }
                dsi_mx8_reduce_store(acc, scores, sc_base, j0, min(my_klen, c_end), rg, t);
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
    }
}

// Blackwell 8-row mma_mx8 scorer for has_cand==1, id==128, ih%16==0.
TESSERA_FN void dsi_score_cand_mx8(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 cand_stride, u32 cand_off, u32 cand_len, u32 bs,
    u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, u32 k_fmt) {
    __shared__ DsIdxCandMx8Smem sm;
    u32 r0 = blockIdx.y << 3u;
    u32 c_begin = blockIdx.x * tile_cols;
    u32 c_end = min(c_begin + tile_cols, max_cols);
    if (r0 >= nm || c_begin >= c_end) return;
    u32 nr = min(nm - r0, 8u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;

    if (tid < 8u) {
        bool ok = tid < nr && (m0 + r0 + tid) < live_rows;
        u32 m = m0 + r0 + tid;
        u32 s = ok ? ((ragged != 0u) ? slots[m] : (m / live_ctx)) : 0u;
        u32 p = ok ? ((ragged != 0u) ? positions[m] : (m % live_ctx)) : 0u;
        sm.my_klen[tid] = (ok && s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
        sm.my_slot[tid] = s;
        sm.my_crow[tid] = ok ? (u64(m) * u64(cand_stride) + u64(cand_off)) : 0ull;
        sm.row_lim[tid] = c_begin;
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 mk = 0u, same = 1u, s0 = 0xFFFFFFFFu;
        u64 cr0 = 0ull;
        for (u32 i = 0u; i < nr; i++) {
            u32 kl = sm.my_klen[i];
            if (kl > 0u) {
                if (s0 == 0xFFFFFFFFu) {
                    s0 = sm.my_slot[i];
                    cr0 = sm.my_crow[i];
                } else if (sm.my_slot[i] != s0) {
                    same = 0u;
                }
                mk = max(mk, kl);
            }
        }
        sm.max_klen = mk;
        sm.same_slot = same;
        sm.cur_slot = (s0 == 0xFFFFFFFFu) ? 0u : s0;
        sm.cur_crow = cr0;
        sm.ident = (same != 0u && nr >= 2u) ? 1u : 0u;
        sm.shared_mode = (same != 0u && nr >= 2u) ? 1u : 0u;
    }
    prim::block_sync();
    if (sm.max_klen == 0u) return;

    u32 cb0 = c_begin / bs;
    u32 cb1 = min((c_end + bs - 1u) / bs, cand_len);
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    u64 my_crow = (warp < nr) ? sm.my_crow[warp] : 0ull;
    u32 last = c_begin, is_id = 1u, is_same = 1u;
    if (my_klen > 0u) {
        u64 cr0 = sm.cur_crow;
        for (u32 cb = cb0 + lane; cb < cb1; cb += 32u) {
            u32 b = cand[my_crow + cb];
            if (b != 0xFFFFFFFFu && u64(b) * u64(bs) < u64(my_klen)) {
                last = max(last, min((cb + 1u) * bs, c_end));
                if (b != cb) is_id = 0u;
            } else if (u64(cb) * u64(bs) < u64(my_klen)) {
                is_id = 0u;
            }
            if (sm.shared_mode != 0u && b != cand[cr0 + cb]) is_same = 0u;
        }
    }
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) {
        last = max(last, __shfl_xor_sync(0xFFFFFFFFu, last, o));
        is_id &= __shfl_xor_sync(0xFFFFFFFFu, is_id, o);
        is_same &= __shfl_xor_sync(0xFFFFFFFFu, is_same, o);
    }
    if (lane == 0u) {
        sm.row_lim[warp] = last;
        if (my_klen > 0u) {
            if (is_id == 0u) atomicAnd(&sm.ident, 0u);
            if (is_same == 0u) atomicAnd(&sm.shared_mode, 0u);
        }
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 cl = c_begin;
        for (u32 i = 0u; i < nr; i++) cl = max(cl, sm.row_lim[i]);
        sm.c_lim = cl;
    }
    prim::block_sync();
    if (sm.c_lim <= c_begin) return;

    u32 rg = lane >> 2u, t = lane & 3u;
    u32 k_ch_bit = (lane >> 3u) & 1u;
    u32 l_row7 = lane & 7u;

    if (sm.ident != 0u || sm.shared_mode != 0u) {
        u32 lm = r0 + warp;
        u32 my_lim = (warp < nr) ? sm.row_lim[warp] : c_begin;
        u64 sc_base = u64(lm) * u64(max_cols);
        u32 qr[2][4][4], qsc[2][4];
        float w0[2] = {}, w8[2] = {};
        if (my_lim > c_begin) {
            u32 m = m0 + lm;
            dsi_load_q_mx8(q, w, m, ih, 0u, rg, t, lane, q_fmt, w_fmt, qr[0], qsc[0], w0[0], w8[0]);
            if (ih >= 32u) {
                dsi_load_q_mx8(q, w, m, ih, 16u, rg, t, lane, q_fmt, w_fmt, qr[1], qsc[1], w0[1],
                               w8[1]);
            }
        }
        bool ident = (sm.ident != 0u);
        auto load_k = [&](u32 st, u32 j0) {
            u32 kr = tid >> 3u, c = tid & 7u, src = lane & 24u;
            u32 cc = j0 + kr;
            u32 ok_u = 0u, pr_lo = 0u, pr_hi = 0u;
            if (c == 0u) {
                u32 tok = cc;
                bool ok = (cc < sm.c_lim)
                    && (ident ? (cc < sm.max_klen)
                              : dsi_resolve_col(cc, sm.max_klen, 1u, cand, sm.cur_crow, cand_len,
                                                bs, tok));
                ok_u = ok ? 1u : 0u;
                if (ok) {
                    u64 pr = dsi_krow(ragged, pt, sm.cur_slot, tok, ratio, ctx_param, pshift);
                    pr_lo = u32(pr);
                    pr_hi = u32(pr >> 32u);
                }
            }
            ok_u = __shfl_sync(0xFFFFFFFFu, ok_u, src);
            pr_lo = __shfl_sync(0xFFFFFFFFu, pr_lo, src);
            pr_hi = __shfl_sync(0xFFFFFFFFu, pr_hi, src);
            u64 prow = u64(pr_lo) | (u64(pr_hi) << 32u);
            dsi_load_k16_mx8(k_buf, sm.k[st][kr], sm.ksc[st][kr], kr, c, ok_u != 0u, prow, kd,
                             k_fmt);
        };
        u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
        u32 st = 0u;
        load_k(0u, c_begin);
        prim::block_sync();
        u32 store_lim = ident ? min(my_klen, c_end) : my_lim;
        for (u32 j0 = c_begin; j0 < sm.c_lim; j0 += 32u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 32u < sm.c_lim);
            if (has_next) load_k(nst, j0 + 32u);
            if (j0 < store_lim) {
                float acc[8];
                dsi_mma_mx8_16h(sm.k[st], sm.ksc[st], qr[0], qsc[0], w0[0], w8[0], krow0, k_ch_bit,
                                l_row7, rg, acc, true);
                if (ih >= 32u) {
                    dsi_mma_mx8_16h(sm.k[st], sm.ksc[st], qr[1], qsc[1], w0[1], w8[1], krow0,
                                    k_ch_bit, l_row7, rg, acc, false);
                }
                if (ih > 32u) {
                    u32 m = m0 + lm;
#pragma unroll 1
                    for (u32 h0 = 32u; h0 < ih; h0 += 16u) {
                        float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
                        float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
                        float s0[4] = {}, s1[4] = {};
#pragma unroll 1
                        for (u32 ds = 0u; ds < 4u; ds++) {
                            u32 qh[4], hsc, kb[4];
                            dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                            u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                            attn_ldm_x4(kb, &sm.k[st][krow0][k_sw]);
                            mma::mma_mx8(s0, qh, kb, hsc, u32(sm.ksc[st][rg][ds]));
                            mma::mma_mx8(s1, qh, kb + 2u, hsc, u32(sm.ksc[st][8u + rg][ds]));
                        }
                        dsi_relu_pair_acc(acc + 0u, s0, hw0, hw8, false);
                        dsi_relu_pair_acc(acc + 2u, s1, hw0, hw8, false);
                        s0[0] = s0[1] = s0[2] = s0[3] = 0.0f;
                        s1[0] = s1[1] = s1[2] = s1[3] = 0.0f;
#pragma unroll 1
                        for (u32 ds = 0u; ds < 4u; ds++) {
                            u32 qh[4], hsc, kb[4];
                            dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                            u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                            attn_ldm_x4(kb, &sm.k[st][krow0 + 16u][k_sw]);
                            mma::mma_mx8(s0, qh, kb, hsc, u32(sm.ksc[st][16u + rg][ds]));
                            mma::mma_mx8(s1, qh, kb + 2u, hsc, u32(sm.ksc[st][24u + rg][ds]));
                        }
                        dsi_relu_pair_acc(acc + 4u, s0, hw0, hw8, false);
                        dsi_relu_pair_acc(acc + 6u, s1, hw0, hw8, false);
                    }
                }
                dsi_mx8_reduce_store(acc, scores, sc_base, j0, store_lim, rg, t);
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
        return;
    }

    // Diverse candidates: 8 warps score 64 keys per step.
    u32 kbase = warp << 3u;
    u32 krow2 = kbase + l_row7;
    for (u32 pass = 0u; pass < nr; pass++) {
        u32 p_lim = sm.row_lim[pass];
        if (p_lim <= c_begin) continue;
        u32 m = m0 + r0 + pass;
        u32 p_klen = sm.my_klen[pass], p_slot = sm.my_slot[pass];
        u64 p_crow = sm.my_crow[pass];
        u64 sc_base = u64(r0 + pass) * u64(max_cols);
        u32 qr[2][4][4], qsc[2][4];
        float w0[2] = {}, w8[2] = {};
        dsi_load_q_mx8(q, w, m, ih, 0u, rg, t, lane, q_fmt, w_fmt, qr[0], qsc[0], w0[0], w8[0]);
        if (ih >= 32u) {
            dsi_load_q_mx8(q, w, m, ih, 16u, rg, t, lane, q_fmt, w_fmt, qr[1], qsc[1], w0[1],
                           w8[1]);
        }
        auto load_k_row = [&](u32 st, u32 j0) {
            u32 kr0 = tid >> 3u, c = tid & 7u, src = lane & 24u;
#pragma unroll
            for (u32 rep = 0u; rep < 2u; rep++) {
                u32 kr = kr0 + (rep << 5u);
                u32 cc = j0 + kr;
                u32 ok_u = 0u, pr_lo = 0u, pr_hi = 0u;
                if (c == 0u) {
                    u32 tok = 0u;
                    bool ok = (cc < p_lim)
                        && dsi_resolve_col(cc, p_klen, 1u, cand, p_crow, cand_len, bs, tok);
                    sm.valid[st][kr] = ok ? 1u : 0u;
                    ok_u = ok ? 1u : 0u;
                    if (ok) {
                        u64 pr = dsi_krow(ragged, pt, p_slot, tok, ratio, ctx_param, pshift);
                        pr_lo = u32(pr);
                        pr_hi = u32(pr >> 32u);
                    }
                }
                ok_u = __shfl_sync(0xFFFFFFFFu, ok_u, src);
                pr_lo = __shfl_sync(0xFFFFFFFFu, pr_lo, src);
                pr_hi = __shfl_sync(0xFFFFFFFFu, pr_hi, src);
                u64 prow = u64(pr_lo) | (u64(pr_hi) << 32u);
                dsi_load_k16_mx8(k_buf, sm.k[st][kr], sm.ksc[st][kr], kr, c, ok_u != 0u, prow, kd,
                                 k_fmt);
            }
        };
        u32 st = 0u;
        load_k_row(0u, c_begin);
        prim::block_sync();
        for (u32 j0 = c_begin; j0 < p_lim; j0 += 64u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 64u < p_lim);
            if (has_next) load_k_row(nst, j0 + 64u);
            if (j0 + kbase < p_lim) {
                float s0[4] = {};
#pragma unroll
                for (u32 ds = 0u; ds < 4u; ds++) {
                    u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                    u32 kb[2];
                    mma::ldmatrix_x2(kb, &sm.k[st][krow2][k_sw]);
                    mma::mma_mx8(s0, qr[0][ds], kb, qsc[0][ds], u32(sm.ksc[st][kbase + rg][ds]));
                }
                float acc2[2];
                dsi_relu_pair_acc(acc2, s0, w0[0], w8[0], true);
                if (ih >= 32u) {
                    s0[0] = s0[1] = s0[2] = s0[3] = 0.0f;
#pragma unroll
                    for (u32 ds = 0u; ds < 4u; ds++) {
                        u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                        u32 kb[2];
                        mma::ldmatrix_x2(kb, &sm.k[st][krow2][k_sw]);
                        mma::mma_mx8(s0, qr[1][ds], kb, qsc[1][ds],
                                     u32(sm.ksc[st][kbase + rg][ds]));
                    }
                    dsi_relu_pair_acc(acc2, s0, w0[1], w8[1], false);
                }
                if (ih > 32u) {
#pragma unroll 1
                    for (u32 h0 = 32u; h0 < ih; h0 += 16u) {
                        float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
                        float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
                        s0[0] = s0[1] = s0[2] = s0[3] = 0.0f;
#pragma unroll 1
                        for (u32 ds = 0u; ds < 4u; ds++) {
                            u32 qh[4], hsc, kb[2];
                            dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                            u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                            mma::ldmatrix_x2(kb, &sm.k[st][krow2][k_sw]);
                            mma::mma_mx8(s0, qh, kb, hsc, u32(sm.ksc[st][kbase + rg][ds]));
                        }
                        dsi_relu_pair_acc(acc2, s0, hw0, hw8, false);
                    }
                }
                acc2[0] += __shfl_xor_sync(0xFFFFFFFFu, acc2[0], 4u);
                acc2[1] += __shfl_xor_sync(0xFFFFFFFFu, acc2[1], 4u);
                acc2[0] += __shfl_xor_sync(0xFFFFFFFFu, acc2[0], 8u);
                acc2[1] += __shfl_xor_sync(0xFFFFFFFFu, acc2[1], 8u);
                acc2[0] += __shfl_xor_sync(0xFFFFFFFFu, acc2[0], 16u);
                acc2[1] += __shfl_xor_sync(0xFFFFFFFFu, acc2[1], 16u);
                if (rg == 0u) {
                    u32 k0 = kbase + (t << 1u);
                    u32 cc0 = j0 + k0;
                    float v0 = (sm.valid[st][k0] != 0u) ? acc2[0] : attn_neg_inf();
                    float v1 = (sm.valid[st][k0 + 1u] != 0u) ? acc2[1] : attn_neg_inf();
                    if (cc0 + 1u < p_lim && ((sc_base + cc0) & 1ull) == 0ull) {
                        *reinterpret_cast<float2*>(scores + sc_base + cc0) = make_float2(v0, v1);
                    } else {
                        if (cc0 < p_lim) scores[sc_base + cc0] = v0;
                        if (cc0 + 1u < p_lim) scores[sc_base + cc0 + 1u] = v1;
                    }
                }
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
        if (pass + 1u < nr) prim::block_sync();
    }
}

#endif

} // namespace

#endif
