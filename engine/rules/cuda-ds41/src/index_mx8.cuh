// Blackwell sm_120+ MXFP8 Tensor-Core sparse indexer scorers.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DS_IDX_SCORE_THREADS = 128u;
constexpr u32 DS_IDX_MX8_THREADS = 256u;
constexpr u32 DS_IDX_SEL_THREADS = 256u;
constexpr u32 DS_IDX_MAX_PICK = 2048u;

TESSERA_FN u32 dsi_f32_order(float v) {
    u32 b = __float_as_uint(isnan(v) ? attn_neg_inf() : v);
    return b ^ (((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u);
}

TESSERA_FN u32 dsi_ld_bf16x2(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) return *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + idx);
    float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + idx);
    return attn_pack2<true>(v.x, v.y);
}

TESSERA_FN u32 dsi_e4m3x2_bf16x2(u16 q) {
    u32 h = attn_e4m3_f16x2(q);
    return attn_pack2<true>(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
}

TESSERA_FN void dsi_load_k16_bf16(
    const void* k_buf, u32* dst_u32, u64 kr, u32 c8, u32 kd, u32 k_fmt) {
    u64 off = kr * u64(kd) + u64(c8) * 16ull;
    if (k_fmt == 4u) {
        const u8* p = static_cast<const u8*>(k_buf) + (off >> 4u) * 9ull;
        float sc = mma::e4m3_to_f32(p[0]);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 b = p[1u + i];
            dst_u32[i] = attn_pack2<true>(prim::from_e2m1(b & 0xFu) * sc, prim::from_e2m1(b >> 4u) * sc);
        }
    } else if (k_fmt == 2u) {
        uint4 r = *reinterpret_cast<const uint4*>(static_cast<const u8*>(k_buf) + off);
        *reinterpret_cast<uint4*>(dst_u32) = make_uint4(
            dsi_e4m3x2_bf16x2(u16(r.x)), dsi_e4m3x2_bf16x2(u16(r.x >> 16u)),
            dsi_e4m3x2_bf16x2(u16(r.y)), dsi_e4m3x2_bf16x2(u16(r.y >> 16u)));
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = make_uint4(
            dsi_e4m3x2_bf16x2(u16(r.z)), dsi_e4m3x2_bf16x2(u16(r.z >> 16u)),
            dsi_e4m3x2_bf16x2(u16(r.w)), dsi_e4m3x2_bf16x2(u16(r.w >> 16u)));
    } else if (k_fmt == 1u) {
        const u16* p = static_cast<const u16*>(k_buf) + off;
        *reinterpret_cast<uint4*>(dst_u32) = *reinterpret_cast<const uint4*>(p);
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = *reinterpret_cast<const uint4*>(p + 8u);
    } else {
        const float* p = static_cast<const float*>(k_buf) + off;
        float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
        *reinterpret_cast<uint4*>(dst_u32) = make_uint4(
            attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
            attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
        v0 = *reinterpret_cast<const float4*>(p + 8u);
        v1 = *reinterpret_cast<const float4*>(p + 12u);
        *reinterpret_cast<uint4*>(dst_u32 + 4u) = make_uint4(
            attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
            attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
    }
}

template <typename Sm>
TESSERA_FN void dsi_init_8row(
    Sm& sm, const u32* slots, const u32* positions, u32 m0, u32 r0, u32 nr,
    u32 live_rows, u32 seqs, u32 live_ctx, u32 ratio, u32 ragged, u32 tid) {
    if (tid < 8u) {
        bool ok = tid < nr && (m0 + r0 + tid) < live_rows;
        u32 m = m0 + r0 + tid;
        u32 s = ok ? (ragged ? slots[m] : (m / live_ctx)) : 0u;
        u32 p = ok ? (ragged ? positions[m] : (m % live_ctx)) : 0u;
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
        sm.cur_slot = (s0 == 0xFFFFFFFFu) ? 0u : s0;
    }
    prim::block_sync();
}

template <typename Sm>
TESSERA_FN bool dsi_begin_8row(Sm& sm, const u32* slots, const u32* positions, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols, u32 ratio, u32 ragged, u32 col_off, u32 stride, u32 r0, u32 blk_c, u32 tid, u32& nr, u32& c_begin, u32& c_end) {
    c_begin = col_off + blk_c * tile_cols;
    c_end = min(c_begin + tile_cols, min(col_off + stride, max_cols));
    if (r0 >= nm || c_begin >= c_end) return false;
    nr = min(nm - r0, 8u);
    dsi_init_8row(sm, slots, positions, m0, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid);
    return sm.max_klen != 0u && c_begin < sm.max_klen;
}

template <typename Sm>
TESSERA_FN void dsi_pick_pass(Sm& sm, u32 pass, u32 nr, u32 c_end, u32 tid) {
    if (pass > 0u) prim::block_sync();
    if (tid == 0u) {
        u32 su = sm.my_slot[pass];
        if (sm.same_slot) {
            for (u32 i = 0u; i < nr; i++) if (sm.my_klen[i] > 0u) { su = sm.my_slot[i]; break; }
        }
        sm.cur_slot = su;
        sm.c_lim = min(sm.same_slot ? sm.max_klen : sm.my_klen[pass], c_end);
    }
    prim::block_sync();
}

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

struct DsiKPref { uint2 v, vt; u32 flags; };
TESSERA_FN DsiKPref dsi_pref_blk9(const void* k_buf, u32 c, bool ok, u64 prow, u32 kd) {
    const u8* row_p = static_cast<const u8*>(k_buf) + ((prow * u64(kd)) >> 4u) * 9ull;
    bool al8 = ok && (reinterpret_cast<u64>(row_p) & 7ull) == 0ull;
    uint2 v = make_uint2(0u, 0u), vt = make_uint2(0u, 0u);
    if (al8) {
        v = __ldg(reinterpret_cast<const uint2*>(row_p) + c);
        if (c == 7u) vt = __ldg(reinterpret_cast<const uint2*>(row_p) + 8u);
    } else if (ok) {
        const u8* p = row_p + u64(c) * 9ull;
        vt.x = u32(__ldg(p));
        v.x = u32(__ldg(p + 1)) | (u32(__ldg(p + 2)) << 8u) | (u32(__ldg(p + 3)) << 16u) | (u32(__ldg(p + 4)) << 24u);
        v.y = u32(__ldg(p + 5)) | (u32(__ldg(p + 6)) << 8u) | (u32(__ldg(p + 7)) << 16u) | (u32(__ldg(p + 8)) << 24u);
    }
    return {v, vt, (ok ? 1u : 0u) | (al8 ? 2u : 0u)};
}
TESSERA_FN void dsi_unpack_blk9(const DsiKPref& pf, u32 c, u32& s_b, u32& b_lo, u32& b_hi) {
    s_b = b_lo = b_hi = 0u;
    u32 nl = (c < 7u) ? ((threadIdx.x & 24u) + c + 1u) : (threadIdx.x & 31u);
    u32 nx = __shfl_sync(0xFFFFFFFFu, pf.v.x, nl), ny = __shfl_sync(0xFFFFFFFFu, pf.v.y, nl);
    if (c == 7u) { nx = pf.vt.x; ny = pf.vt.y; }
    if ((pf.flags & 2u) != 0u) {
        u32 w0 = (c < 4u) ? pf.v.x : pf.v.y, w1 = (c < 4u) ? pf.v.y : nx, w2 = (c < 4u) ? nx : ny;
        u32 sh = (c & 3u) << 3u;
        u32 p0 = sh ? __funnelshift_r(w0, w1, sh) : w0;
        u32 p1 = sh ? __funnelshift_r(w1, w2, sh) : w1;
        u32 p2 = sh ? (w2 >> sh) : w2;
        s_b = p0 & 0xFFu;
        b_lo = __funnelshift_r(p0, p1, 8u);
        b_hi = __funnelshift_r(p1, p2, 8u);
    } else if ((pf.flags & 1u) != 0u) {
        s_b = pf.vt.x; b_lo = pf.v.x; b_hi = pf.v.y;
    }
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

TESSERA_FN void dsi_load_q2(
    const void* q, const void* w, u32 m, u32 ih, u32 rg, u32 t, u32 lane,
    u32 q_fmt, u32 w_fmt, u32 qr[2][4][4], u32 qsc[2][4], float w0[2], float w8[2]) {
    dsi_load_q_mx8(q, w, m, ih, 0u, rg, t, lane, q_fmt, w_fmt, qr[0], qsc[0], w0[0], w8[0]);
    if (ih >= 32u) {
        dsi_load_q_mx8(q, w, m, ih, 16u, rg, t, lane, q_fmt, w_fmt, qr[1], qsc[1], w0[1], w8[1]);
    }
}

template <bool X4>
TESSERA_FN void dsi_mx8_step(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4], const u32 qh[4], u32 qsc,
    u32 kr, u32 kb0, u32 ds, u32 k_ch_bit, u32 l_row7, u32 rg, float s0[4], float s1[4]) {
    u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
    if constexpr (X4) {
        u32 kb[4];
        attn_ldm_x4(kb, &k_smem[kr][k_sw]);
        mma::mma_mx8(s0, qh, kb, qsc, u32(ksc_smem[kb0 + rg][ds]));
        mma::mma_mx8(s1, qh, kb + 2u, qsc, u32(ksc_smem[kb0 + 8u + rg][ds]));
    } else {
        (void)s1;
        u32 kb[2];
        mma::ldmatrix_x2(kb, &k_smem[kr][k_sw]);
        mma::mma_mx8(s0, qh, kb, qsc, u32(ksc_smem[kb0 + rg][ds]));
    }
}

template <bool X4>
TESSERA_FN void dsi_mx8_q(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4], const u32 qr[4][4], const u32 qsc[4],
    float w0, float w8, u32 kr, u32 kb0, u32 k_ch_bit, u32 l_row7, u32 rg,
    float* acc, bool first) {
    float s0[4] = {}, s1[4] = {};
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        dsi_mx8_step<X4>(k_smem, ksc_smem, qr[ds], qsc[ds], kr, kb0, ds, k_ch_bit, l_row7, rg, s0, s1);
    }
    dsi_relu_pair_acc(acc, s0, w0, w8, first);
    if constexpr (X4) dsi_relu_pair_acc(acc + 2u, s1, w0, w8, first);
}

template <bool X4>
TESSERA_FN void dsi_mx8_tail(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4], const void* q, const void* w,
    u32 m, u32 ih, u32 q_fmt, u32 w_fmt, u32 krow, u32 kbase, u32 k_ch_bit, u32 l_row7,
    u32 rg, u32 t, u32 lane, float* acc) {
    constexpr u32 HALVES = X4 ? 2u : 1u;
#pragma unroll 1
    for (u32 h0 = 32u; h0 < ih; h0 += 16u) {
        float hw0 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg, w_fmt);
        float hw8 = dsi_ld_f(w, u64(m) * u64(ih) + h0 + rg + 8u, w_fmt);
#pragma unroll
        for (u32 half = 0u; half < HALVES; half++) {
            u32 kb0 = X4 ? (half << 4u) : kbase;
            u32 kr = X4 ? (krow + kb0) : krow;
            float s0[4] = {}, s1[4] = {};
#pragma unroll 1
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 qh[4], hsc;
                dsi_load_q_mx8_ds(q, m, ih, h0, ds, rg, t, lane, q_fmt, qh, hsc);
                dsi_mx8_step<X4>(k_smem, ksc_smem, qh, hsc, kr, kb0, ds, k_ch_bit, l_row7, rg, s0, s1);
            }
            dsi_relu_pair_acc(acc + (half << 2u), s0, hw0, hw8, false);
            if constexpr (X4) dsi_relu_pair_acc(acc + (half << 2u) + 2u, s1, hw0, hw8, false);
        }
    }
}

TESSERA_FN void dsi_mma_mx8_16h(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4],
    const u32 qr[4][4], const u32 qsc[4], float w0, float w8,
    u32 krow0, u32 k_ch_bit, u32 l_row7, u32 rg, float acc[8], bool first) {
    dsi_mx8_q<true>(k_smem, ksc_smem, qr, qsc, w0, w8, krow0, 0u, k_ch_bit, l_row7, rg, acc, first);
    dsi_mx8_q<true>(k_smem, ksc_smem, qr, qsc, w0, w8, krow0 + 16u, 16u, k_ch_bit, l_row7, rg,
                    acc + 4u, first);
}

TESSERA_FN void dsi_mx8_reduce_store(
    const float acc[8], float* scores, u64 sc_base, u32 j0, u32 lim, u32 rg, u32 t, u32 col_off = 0u) {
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
    u32 k0 = j0 + (c << 3u) + (t << 1u), lk0 = k0 - col_off;
    if (k0 + 1u < lim && ((sc_base + lk0) & 1ull) == 0ull) {
        *reinterpret_cast<float2*>(scores + sc_base + lk0) = make_float2(q0, q1);
    } else {
        if (k0 < lim) scores[sc_base + lk0] = q0;
        if (k0 + 1u < lim) scores[sc_base + lk0 + 1u] = q1;
    }
}

TESSERA_FN void dsi_score_tile(
    const u8 (*k_smem)[128], const u8 (*ksc_smem)[4], const void* q, const void* w,
    u32 m, u32 ih, u32 q_fmt, u32 w_fmt, const u32 qr[2][4][4], const u32 qsc[2][4],
    const float w0[2], const float w8[2], u32 krow0, u32 k_ch_bit, u32 l_row7,
    u32 rg, u32 t, u32 lane, float* scores, u64 sc_base, u32 j0, u32 lim, u32 col_off = 0u) {
    float acc[8];
    dsi_mma_mx8_16h(k_smem, ksc_smem, qr[0], qsc[0], w0[0], w8[0],
                    krow0, k_ch_bit, l_row7, rg, acc, true);
    if (ih >= 32u) {
        dsi_mma_mx8_16h(k_smem, ksc_smem, qr[1], qsc[1], w0[1], w8[1],
                        krow0, k_ch_bit, l_row7, rg, acc, false);
    }
    if (ih > 32u) {
        dsi_mx8_tail<true>(k_smem, ksc_smem, q, w, m, ih, q_fmt, w_fmt,
                           krow0, 0u, k_ch_bit, l_row7, rg, t, lane, acc);
    }
    dsi_mx8_reduce_store(acc, scores, sc_base, j0, lim, rg, t, col_off);
}

TESSERA_FN void dsi_stage_krow(
    const void* k_buf, u8 k_dst[128], u8 ksc_dst[4], u8* valid_dst,
    u32 kr, u32 c, u32 lane, u32 cc, u32 lim, u32 klen, bool ident,
    const u32* cand, u64 crow, u32 cand_len, u32 bs,
    u32 ragged, const u32* pt, u32 slot, u32 ratio, u32 ctx_param, u32 pshift,
    u32 kd, u32 k_fmt) {
    u32 src = lane & 24u;
    u32 ok_u = 0u, pr_lo = 0u, pr_hi = 0u;
    if (c == 0u) {
        u32 tok = cc;
        bool ok = (cc < lim)
            && (ident ? (cc < klen)
                      : dsi_resolve_col(cc, klen, 1u, cand, crow, cand_len, bs, tok));
        if (valid_dst != nullptr) *valid_dst = ok ? 1u : 0u;
        ok_u = ok ? 1u : 0u;
        if (ok) {
            u64 pr = dsi_krow(ragged, pt, slot, tok, ratio, ctx_param, pshift);
            pr_lo = u32(pr);
            pr_hi = u32(pr >> 32u);
        }
    }
    ok_u = __shfl_sync(0xFFFFFFFFu, ok_u, src);
    pr_lo = __shfl_sync(0xFFFFFFFFu, pr_lo, src);
    pr_hi = __shfl_sync(0xFFFFFFFFu, pr_hi, src);
    u64 prow = u64(pr_lo) | (u64(pr_hi) << 32u);
    dsi_load_k16_mx8(k_buf, k_dst, ksc_dst, kr, c, ok_u != 0u, prow, kd, k_fmt);
}

template <u32 K_CAP, typename LoadKFn, typename ActiveFn>
TESSERA_FN void dsi_run_k32(
    u32 c_begin, u32 c_lim, u32 store_lim, LoadKFn&& load_k, ActiveFn&& is_active,
    const u8 (&k_buf_sm)[2][K_CAP][128], const u8 (&ksc_sm)[2][K_CAP][4], const void* q,
    const void* w, u32 m, u32 ih, u32 q_fmt, u32 w_fmt, const u32 qr[2][4][4], const u32 qsc[2][4],
    const float w0[2], const float w8[2], u32 lane, float* scores, u64 sc_base, u32 col_off = 0u) {
    u32 rg = lane >> 2u, t = lane & 3u;
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch_bit = (lane >> 3u) & 1u, l_row7 = lane & 7u;
    u32 st = 0u;
    load_k(0u, c_begin);
    prim::block_sync();
    for (u32 j0 = c_begin; j0 < c_lim; j0 += 32u) {
        u32 nst = st ^ 1u;
        bool has_next = (j0 + 32u < c_lim);
        if (has_next) load_k(nst, j0 + 32u);
        if (is_active(j0)) {
            dsi_score_tile(k_buf_sm[st], ksc_sm[st], q, w, m, ih, q_fmt, w_fmt,
                           qr, qsc, w0, w8, krow0, k_ch_bit, l_row7, rg, t, lane,
                           scores, sc_base, j0, store_lim, col_off);
        }
        if (has_next) prim::block_sync();
        st = nst;
    }
}

// Blackwell 8-row mma_mx8 scorer for has_cand==0, id==128, ih%16==0.
TESSERA_FN void dsi_score_mx8(
    const void* q, const void* w, const void* k_buf,
    const u32* slots, const u32* positions, float* scores, const u32* pt,
    u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols, u32 tile_cols,
    u32 ih, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, u32 k_fmt, u32 col_off = 0u, u32 sc_stride = 0u) {
    __shared__ DsIdxMx8Smem sm;
    u32 stride = (sc_stride != 0u) ? sc_stride : max_cols, r0 = blockIdx.y << 3u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, nr, c_begin, c_end;
    if (!dsi_begin_8row(sm, slots, positions, m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols, ratio, ragged, col_off, stride, r0, blockIdx.x, tid, nr, c_begin, c_end)) return;
    u32 lm = r0 + warp;
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    u64 sc_base = u64(lm) * u64(stride);

    u32 qr[2][4][4], qsc[2][4];
    float w0[2] = {}, w8[2] = {};
    if (my_klen > c_begin) {
        dsi_load_q2(q, w, m0 + lm, ih, lane >> 2u, lane & 3u, lane, q_fmt, w_fmt, qr, qsc, w0, w8);
    }
    auto load_k = [&](u32 st, u32 j0) {
        u32 kr = tid >> 3u, c = tid & 7u;
        dsi_stage_krow(k_buf, sm.k[st][kr], sm.ksc[st][kr], nullptr, kr, c, lane, j0 + kr,
                       sm.c_lim, sm.c_lim, true, nullptr, 0ull, 0u, 1u,
                       ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd, k_fmt);
    };
    u32 passes = sm.same_slot ? 1u : nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        dsi_pick_pass(sm, pass, nr, c_end, tid);
        if (c_begin >= sm.c_lim) continue;
        dsi_run_k32(c_begin, sm.c_lim, min(my_klen, c_end), load_k,
                    [&](u32 j0) { return sm.same_slot ? (j0 < my_klen) : (warp == pass && j0 < my_klen); },
                    sm.k, sm.ksc, q, w, m0 + lm, ih, q_fmt, w_fmt, qr, qsc, w0, w8,
                    lane, scores, sc_base, col_off);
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
        sm.my_crow[tid] = ok ? (u64(m) * u64(cand_stride) + u64(cand_off)) : 0ull;
        sm.row_lim[tid] = c_begin;
    }
    dsi_init_8row(sm, slots, positions, m0, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid);
    if (sm.max_klen == 0u) return;
    if (tid == 0u) {
        u64 cr0 = 0ull;
        for (u32 i = 0u; i < nr; i++) if (sm.my_klen[i] > 0u) { cr0 = sm.my_crow[i]; break; }
        sm.cur_crow = cr0;
        u32 sh = (sm.same_slot != 0u && nr >= 2u) ? 1u : 0u;
        sm.ident = sh;
        sm.shared_mode = sh;
    }
    prim::block_sync();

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
            dsi_load_q2(q, w, m0 + lm, ih, rg, t, lane, q_fmt, w_fmt, qr, qsc, w0, w8);
        }
        bool ident = (sm.ident != 0u);
        u32 store_lim = ident ? min(my_klen, c_end) : my_lim;
        auto load_k = [&](u32 st, u32 j0) {
            u32 kr = tid >> 3u, c = tid & 7u;
            dsi_stage_krow(k_buf, sm.k[st][kr], sm.ksc[st][kr], nullptr, kr, c, lane, j0 + kr,
                           sm.c_lim, sm.max_klen, ident, cand, sm.cur_crow, cand_len, bs,
                           ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd, k_fmt);
        };
        dsi_run_k32(c_begin, sm.c_lim, store_lim, load_k,
                    [&](u32 j0) { return j0 < store_lim; },
                    sm.k, sm.ksc,
                    q, w, m0 + lm, ih, q_fmt, w_fmt, qr, qsc, w0, w8, lane, scores, sc_base);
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
        dsi_load_q2(q, w, m, ih, rg, t, lane, q_fmt, w_fmt, qr, qsc, w0, w8);
        auto load_k_row = [&](u32 st, u32 j0) {
            u32 kr0 = tid >> 3u, c = tid & 7u;
#pragma unroll
            for (u32 rep = 0u; rep < 2u; rep++) {
                u32 kr = kr0 + (rep << 5u);
                dsi_stage_krow(k_buf, sm.k[st][kr], sm.ksc[st][kr], &sm.valid[st][kr],
                               kr, c, lane, j0 + kr, p_lim, p_klen, false,
                               cand, p_crow, cand_len, bs,
                               ragged, pt, p_slot, ratio, ctx_param, pshift, kd, k_fmt);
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
                float acc2[2];
                dsi_mx8_q<false>(sm.k[st], sm.ksc[st], qr[0], qsc[0], w0[0], w8[0],
                                 krow2, kbase, k_ch_bit, l_row7, rg, acc2, true);
                if (ih >= 32u) {
                    dsi_mx8_q<false>(sm.k[st], sm.ksc[st], qr[1], qsc[1], w0[1], w8[1],
                                     krow2, kbase, k_ch_bit, l_row7, rg, acc2, false);
                }
                if (ih > 32u) {
                    dsi_mx8_tail<false>(sm.k[st], sm.ksc[st], q, w, m, ih, q_fmt, w_fmt,
                                        krow2, kbase, k_ch_bit, l_row7, rg, t, lane, acc2);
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

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
struct alignas(16) DsIdxNvf4Stage { u32 k[64][16]; u8 ksc[64][8]; };
struct alignas(16) DsIdxNvf4Smem {
    DsIdxNvf4Stage st[2];
    u32 my_klen[8], my_slot[8], max_klen, same_slot, cur_slot, c_lim;
};
struct DsiNvf4QReg { u32 qa0[2][2][4], qa1[2][2][4], qs[2][2][2]; float qw[2][2]; };
TESSERA_FN void dsi_st_cs_u32(u32* p, u32 v) { asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
TESSERA_FN void dsi_st_cs_f2(float* p, float a, float b) { asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }
TESSERA_FN u32 dsi_f2_e2m1x2(float a, float b) {
    u32 r;
    asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b32 %0, {q, q, q, q};}" : "=r"(r) : "f"(a), "f"(b));
    return r & 0xFFu;
}
TESSERA_FN void dsi_mma_nvf4(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}
TESSERA_FN u32 dsi_q8_nvf4(float4 lo, float4 hi, u32& sb, float& sf) {
    u32 m = max(mma::umax4(lo), mma::umax4(hi));
    m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1u));
    float am = __uint_as_float(m);
    if (am == 0.0f) { sb = 0u; sf = 0.0f; return 0u; }
    float tgt = fminf(am * (1.0f / 6.0f), 448.0f);
    sb = min(mma::f2_e4m3x2(tgt, 0.0f) & 0x7Fu, 0x7Eu);
    sf = mma::e4m3_to_f32(sb);
    if (sf < tgt && sb < 0x7Eu) { sb++; sf = mma::e4m3_to_f32(sb); }
    if (sf == 0.0f) { sb = 0u; return 0u; }
    float iv = 1.0f / sf;
    return dsi_f2_e2m1x2(lo.x * iv, lo.y * iv) | (dsi_f2_e2m1x2(lo.z * iv, lo.w * iv) << 8u)
         | (dsi_f2_e2m1x2(hi.x * iv, hi.y * iv) << 16u) | (dsi_f2_e2m1x2(hi.z * iv, hi.w * iv) << 24u);
}
TESSERA_FN u32 dsi_q8_res_nvf4(float4 lo, float4 hi, u32 pk, float sf, u32& sb) {
    float4 rl = make_float4(lo.x - prim::from_e2m1(pk & 15u) * sf, lo.y - prim::from_e2m1((pk >> 4u) & 15u) * sf,
                            lo.z - prim::from_e2m1((pk >> 8u) & 15u) * sf, lo.w - prim::from_e2m1((pk >> 12u) & 15u) * sf);
    float4 rh = make_float4(hi.x - prim::from_e2m1((pk >> 16u) & 15u) * sf, hi.y - prim::from_e2m1((pk >> 20u) & 15u) * sf,
                            hi.z - prim::from_e2m1((pk >> 24u) & 15u) * sf, hi.w - prim::from_e2m1((pk >> 28u) & 15u) * sf);
    float s2; return dsi_q8_nvf4(rl, rh, sb, s2);
}
TESSERA_FN u32 dsi_pack4_sc(u32 sa, u32 sb, u32 grp) {
    return __shfl_sync(0xFFFFFFFFu, sa, grp) | (__shfl_sync(0xFFFFFFFFu, sa, grp + 2u) << 8u)
         | (__shfl_sync(0xFFFFFFFFu, sb, grp) << 16u) | (__shfl_sync(0xFFFFFFFFu, sb, grp + 2u) << 24u);
}
TESSERA_FN void dsi_q2_nvf4(
    const void* q, u64 base, u32 q_fmt, float g, u32& out0, u32& out1, u32& sb0, u32& sb1) {
    float4 l = dsi_ld_f4(q, base, q_fmt), h = dsi_ld_f4(q, base + 4u, q_fmt);
    l = make_float4(l.x * g, l.y * g, l.z * g, l.w * g);
    h = make_float4(h.x * g, h.y * g, h.z * g, h.w * g);
    float sf;
    out0 = dsi_q8_nvf4(l, h, sb0, sf);
    out1 = dsi_q8_res_nvf4(l, h, out0, sf, sb1);
}
TESSERA_FN void dsi_load_q_nvf4(
    const void* q, const void* w, u32 m, u32 rg, u32 t, u32 q_fmt, u32 w_fmt, DsiNvf4QReg& qr) {
    u32 grp = rg << 2u, odd = t & 1u;
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u64 b0 = u64(m) * 4096ull + u64(h * 16u + rg) * 128ull;
        u32 m0 = 0u, m8 = 0u;
#pragma unroll 1
        for (u32 s = 0u; s < 4u; s++) {
            u32 o = (s << 5u) + (t << 3u);
            m0 = max(m0, max(mma::umax4(dsi_ld_f4(q, b0 + o, q_fmt)), mma::umax4(dsi_ld_f4(q, b0 + o + 4u, q_fmt))));
            m8 = max(m8, max(mma::umax4(dsi_ld_f4(q, b0 + 1024u + o, q_fmt)), mma::umax4(dsi_ld_f4(q, b0 + 1024u + o + 4u, q_fmt))));
        }
        m0 = max(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1u)); m0 = max(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2u));
        m8 = max(m8, __shfl_xor_sync(0xFFFFFFFFu, m8, 1u)); m8 = max(m8, __shfl_xor_sync(0xFFFFFFFFu, m8, 2u));
        float a0 = (m0 > 0u && m0 < 0x7F800000u) ? __uint_as_float(m0) : 0.0f;
        float a8 = (m8 > 0u && m8 < 0x7F800000u) ? __uint_as_float(m8) : 0.0f;
        float g0 = a0 > 0.0f ? (64.0f / a0) : 0.0f, g8 = a8 > 0.0f ? (64.0f / a8) : 0.0f;
        float w0 = (t == 0u) ? (dsi_ld_f(w, u64(m) * 32ull + h * 16u + rg, w_fmt) * (a0 * (1.0f / 64.0f))) : 0.0f;
        float w8 = (t == 0u) ? (dsi_ld_f(w, u64(m) * 32ull + h * 16u + rg + 8u, w_fmt) * (a8 * (1.0f / 64.0f))) : 0.0f;
        qr.qw[h][0] = __shfl_sync(0xFFFFFFFFu, w0, grp);
        qr.qw[h][1] = __shfl_sync(0xFFFFFFFFu, w8, grp);
#pragma unroll
        for (u32 k = 0u; k < 2u; k++) {
            u32 o = (k << 6u) + (t << 3u), sa, sb, ra, rb;
            dsi_q2_nvf4(q, b0 + o, q_fmt, g0, qr.qa0[h][k][0], qr.qa1[h][k][0], sa, ra);
            dsi_q2_nvf4(q, b0 + o + 32u, q_fmt, g0, qr.qa0[h][k][2], qr.qa1[h][k][2], sb, rb);
            u32 p0 = dsi_pack4_sc(sa, sb, grp), q0 = dsi_pack4_sc(ra, rb, grp);
            dsi_q2_nvf4(q, b0 + 1024u + o, q_fmt, g8, qr.qa0[h][k][1], qr.qa1[h][k][1], sa, ra);
            dsi_q2_nvf4(q, b0 + 1024u + o + 32u, q_fmt, g8, qr.qa0[h][k][3], qr.qa1[h][k][3], sb, rb);
            u32 p8 = dsi_pack4_sc(sa, sb, grp), q8 = dsi_pack4_sc(ra, rb, grp);
            qr.qs[0][h][k] = odd ? p8 : p0;
            qr.qs[1][h][k] = odd ? q8 : q0;
        }
    }
}
TESSERA_FN DsiKPref dsi_pref_k_nvf4(
    const void* k_buf, u32 c, u32 lane, u32 tok, bool ok_in,
    u32 ragged, const u32* pt, u32 slot, u32 ratio, u32 ctx_param, u32 pshift, u32 kd) {
    u32 src = lane & 24u, ok_u = 0u, lo = 0u, hi = 0u;
    if (c == 0u && ok_in) {
        ok_u = 1u;
        u64 pr = dsi_krow(ragged, pt, slot, tok, ratio, ctx_param, pshift);
        lo = u32(pr); hi = u32(pr >> 32u);
    }
    ok_u = __shfl_sync(0xFFFFFFFFu, ok_u, src);
    u64 prow = u64(__shfl_sync(0xFFFFFFFFu, lo, src)) | (u64(__shfl_sync(0xFFFFFFFFu, hi, src)) << 32u);
    return dsi_pref_blk9(k_buf, c, ok_u != 0u, prow, kd);
}
TESSERA_FN void dsi_commit_k_nvf4(const DsiKPref& pf, DsIdxNvf4Stage& st, u32 kr, u32 c) {
    u32 sb, blo, bhi;
    dsi_unpack_blk9(pf, c, sb, blo, bhi);
    u32 cw = (c ^ (kr & 6u)) << 1u;
    *reinterpret_cast<uint2*>(&st.k[kr][cw]) = make_uint2(blo, bhi);
    st.ksc[kr][c] = u8(((pf.flags & 1u) != 0u && sb < 0x7Fu) ? sb : 0u);
}
TESSERA_FN void dsi_nvf4_finish(
    const float s0[4], const float s1[4], const DsiNvf4QReg& qr, float out2[2]) {
    float w00 = qr.qw[0][0], w08 = qr.qw[0][1], w10 = qr.qw[1][0], w18 = qr.qw[1][1];
    out2[0] = (fmaxf(s0[0], 0.0f) * w00 + fmaxf(s0[2], 0.0f) * w08) + (fmaxf(s1[0], 0.0f) * w10 + fmaxf(s1[2], 0.0f) * w18);
    out2[1] = (fmaxf(s0[1], 0.0f) * w00 + fmaxf(s0[3], 0.0f) * w08) + (fmaxf(s1[1], 0.0f) * w10 + fmaxf(s1[3], 0.0f) * w18);
}
TESSERA_FN void dsi_nvf4_dot8(
    const DsIdxNvf4Stage& st, const DsiNvf4QReg& qr, u32 kb, u32 lane, float out2[2]) {
    u32 b_all[4], r_ld = (kb & ~7u) + (lane & 7u);
    mma::ldmatrix_x4(b_all, &st.k[r_ld][((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u)]);
    uint2 ks = *reinterpret_cast<const uint2*>(st.ksc[kb]);
    float s0[4] = {}, s1[4] = {};
    dsi_mma_nvf4(s0, qr.qa0[0][0], b_all, qr.qs[0][0][0], ks.x); dsi_mma_nvf4(s1, qr.qa0[1][0], b_all, qr.qs[0][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa0[0][1], b_all + 2u, qr.qs[0][0][1], ks.y); dsi_mma_nvf4(s1, qr.qa0[1][1], b_all + 2u, qr.qs[0][1][1], ks.y);
    dsi_mma_nvf4(s0, qr.qa1[0][0], b_all, qr.qs[1][0][0], ks.x); dsi_mma_nvf4(s1, qr.qa1[1][0], b_all, qr.qs[1][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa1[0][1], b_all + 2u, qr.qs[1][0][1], ks.y); dsi_mma_nvf4(s1, qr.qa1[1][1], b_all + 2u, qr.qs[1][1][1], ks.y);
    dsi_nvf4_finish(s0, s1, qr, out2);
}
TESSERA_FN void dsi_nvf4_dot16(
    const DsIdxNvf4Stage& st, const DsiNvf4QReg& qr, u32 kb, u32 lane, float a2[2], float b2[2]) {
    u32 ba[4], bb[4], r0 = (kb & ~7u) + (lane & 7u), c = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    mma::ldmatrix_x4(ba, &st.k[r0][c]); mma::ldmatrix_x4(bb, &st.k[r0 + 8u][c]);
    uint2 ka = *reinterpret_cast<const uint2*>(st.ksc[kb]), ks = *reinterpret_cast<const uint2*>(st.ksc[kb + 8u]);
    float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
    dsi_mma_nvf4(s0, qr.qa0[0][0], ba, qr.qs[0][0][0], ka.x); dsi_mma_nvf4(s1, qr.qa0[1][0], ba, qr.qs[0][1][0], ka.x);
    dsi_mma_nvf4(s2, qr.qa0[0][0], bb, qr.qs[0][0][0], ks.x); dsi_mma_nvf4(s3, qr.qa0[1][0], bb, qr.qs[0][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa0[0][1], ba + 2u, qr.qs[0][0][1], ka.y); dsi_mma_nvf4(s1, qr.qa0[1][1], ba + 2u, qr.qs[0][1][1], ka.y);
    dsi_mma_nvf4(s2, qr.qa0[0][1], bb + 2u, qr.qs[0][0][1], ks.y); dsi_mma_nvf4(s3, qr.qa0[1][1], bb + 2u, qr.qs[0][1][1], ks.y);
    dsi_mma_nvf4(s0, qr.qa1[0][0], ba, qr.qs[1][0][0], ka.x); dsi_mma_nvf4(s1, qr.qa1[1][0], ba, qr.qs[1][1][0], ka.x);
    dsi_mma_nvf4(s2, qr.qa1[0][0], bb, qr.qs[1][0][0], ks.x); dsi_mma_nvf4(s3, qr.qa1[1][0], bb, qr.qs[1][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa1[0][1], ba + 2u, qr.qs[1][0][1], ka.y); dsi_mma_nvf4(s1, qr.qa1[1][1], ba + 2u, qr.qs[1][1][1], ka.y);
    dsi_mma_nvf4(s2, qr.qa1[0][1], bb + 2u, qr.qs[1][0][1], ks.y); dsi_mma_nvf4(s3, qr.qa1[1][1], bb + 2u, qr.qs[1][1][1], ks.y);
    dsi_nvf4_finish(s0, s1, qr, a2); dsi_nvf4_finish(s2, s3, qr, b2);
}
TESSERA_FN void dsi_nvf4_rescore(
    const void* q, const void* w, const void* k_buf, const u32* pt, u32 m, u32 slot,
    u32 n_cols, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt,
    DsIdxNvf4Stage& st, u64* tie_ptr, float* full_dst, u32 count, u32 kind, u32 col_off = 0u) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, rg = lane >> 2u, t = lane & 3u;
    DsiNvf4QReg qr;
    dsi_load_q_nvf4(q, w, m, rg, t, q_fmt, w_fmt, qr);
    u32 step = (kind == 1u) ? 8u : 64u, kr0 = tid >> 3u, c = tid & 7u;
    for (u32 base = 0u; base < count; base += step) {
#pragma unroll
        for (u32 rep = 0u; rep < 2u; rep++) {
            u32 kr = kr0 + (rep << 5u), ti = base + ((kind == 1u) ? (kr >> 3u) : kr);
            bool ok = ti < count;
            u32 tok = !ok ? 0u : (kind == 2u ? (col_off + ti) : (kind == 1u ? ((u32(tie_ptr[ti]) << 3u) + (kr & 7u)) : u32(tie_ptr[ti])));
            DsiKPref pf = dsi_pref_k_nvf4(k_buf, c, lane, tok, ok && tok < n_cols, ragged, pt, slot, ratio, ctx_param, pshift, kd);
            dsi_commit_k_nvf4(pf, st, kr, c);
        }
        prim::block_sync();
        float a[2];
        dsi_nvf4_dot8(st, qr, (warp << 3u) + rg, lane, a);
        a[0] += __shfl_xor_sync(0xFFFFFFFFu, a[0], 4u); a[1] += __shfl_xor_sync(0xFFFFFFFFu, a[1], 4u);
        a[0] += __shfl_xor_sync(0xFFFFFFFFu, a[0], 8u); a[1] += __shfl_xor_sync(0xFFFFFFFFu, a[1], 8u);
        a[0] += __shfl_xor_sync(0xFFFFFFFFu, a[0], 16u); a[1] += __shfl_xor_sync(0xFFFFFFFFu, a[1], 16u);
        if (kind == 1u) {
            u32 bi = base + warp, b = (bi < count) ? u32(tie_ptr[bi]) : 0u, k0 = (b << 3u) + (t << 1u);
            u32 mx = (bi < count && k0 < n_cols) ? dsi_f32_order(a[0]) : 0x007FFFFFu;
            if (bi < count && k0 + 1u < n_cols) mx = max(mx, dsi_f32_order(a[1]));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1u));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u));
            if (lane == 0u && bi < count) tie_ptr[bi] = (u64(~mx) << 32u) | u64(b);
        } else if (rg == 0u) {
            u32 i0 = base + (warp << 3u) + (t << 1u);
            if (kind == 2u) {
                if (i0 < count) full_dst[i0] = a[0];
                if (i0 + 1u < count) full_dst[i0 + 1u] = a[1];
            } else {
                if (i0 < count) tie_ptr[i0] = (u64(~dsi_f32_order(a[0])) << 32u) | u64(u32(tie_ptr[i0]));
                if (i0 + 1u < count) tie_ptr[i0 + 1u] = (u64(~dsi_f32_order(a[1])) << 32u) | u64(u32(tie_ptr[i0 + 1u]));
            }
        }
        prim::block_sync();
    }
}
template <bool TILED = false>
TESSERA_FN void dsi_score_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    float* scores, const u32* pt, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 tile_cols, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, bool ord16, DsIdxNvf4Smem& sm, u32 col_off = 0u, u32 sc_stride = 0u) {
    u32 co = TILED ? col_off : 0u, stride = TILED ? sc_stride : max_cols, r0 = blockIdx.x << 3u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, nr, c_begin, c_end;
    if (!dsi_begin_8row(sm, slots, positions, m0, nm, live_rows, seqs, live_ctx, max_cols, tile_cols, ratio, ragged, co, stride, r0, blockIdx.y, tid, nr, c_begin, c_end) || sm.same_slot == 0u) return;
    u32 rg = lane >> 2u, t = lane & 3u, my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    DsiNvf4QReg qr;
    if (my_klen > c_begin) dsi_load_q_nvf4(q, w, m0 + r0 + warp, rg, t, q_fmt, w_fmt, qr);
    dsi_pick_pass(sm, 0u, nr, c_end, tid);
    if (c_begin >= sm.c_lim) return;
    u32 kr0 = tid >> 3u, c = tid & 7u, slim = min(my_klen, c_end);
    bool l2 = TILED || (u64(nm) * u64(stride) <= (ord16 ? (12ull << 20u) : (6ull << 20u)));
    u64 sb = u64(r0 + warp) * u64(stride);
    auto pref = [&](u32 j0, DsiKPref& p0, DsiKPref& p1) {
        p0 = dsi_pref_k_nvf4(k_buf, c, lane, j0 + kr0, j0 + kr0 < sm.c_lim, ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd);
        p1 = dsi_pref_k_nvf4(k_buf, c, lane, j0 + kr0 + 32u, j0 + kr0 + 32u < sm.c_lim, ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd);
    };
    DsiKPref p0, p1;
    pref(c_begin, p0, p1);
    dsi_commit_k_nvf4(p0, sm.st[0], kr0, c); dsi_commit_k_nvf4(p1, sm.st[0], kr0 + 32u, c);
    prim::block_sync();
    u32 cur = 0u;
    for (u32 j0 = c_begin; j0 < sm.c_lim; j0 += 64u) {
        bool has_nxt = (j0 + 64u) < sm.c_lim;
        if (has_nxt) pref(j0 + 64u, p0, p1);
        if (j0 < my_klen) {
            const DsIdxNvf4Stage& st = sm.st[cur];
            float w0 = 0.0f, w1 = 0.0f;
            u32 slot = rg >> 1u;
#pragma unroll
            for (u32 kt = 0u; kt < 4u; kt++) {
                float a[2], b[2];
                dsi_nvf4_dot16(st, qr, (kt << 4u) + rg, lane, a, b);
                bool hi1 = (rg & 1u) != 0u;
                float s0 = (hi1 ? b[0] : a[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[0] : b[0], 4u);
                float s1 = (hi1 ? b[1] : a[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[1] : b[1], 4u);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8u); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8u);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16u); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16u);
                if (slot == kt) { w0 = s0; w1 = s1; }
            }
            u32 kc = j0 + (lane << 1u), lc = TILED ? (kc - co) : kc;
            if (!TILED && ord16) {
                u16* d16 = reinterpret_cast<u16*>(scores + sb);
                u32 o0 = dsi_f32_order(w0) >> 16u, o1 = dsi_f32_order(w1) >> 16u, pk = o0 | (o1 << 16u);
                if (kc + 1u < slim) { if (l2) *reinterpret_cast<u32*>(d16 + lc) = pk; else dsi_st_cs_u32(reinterpret_cast<u32*>(d16 + lc), pk); }
                else if (kc < slim) d16[lc] = u16(o0);
            } else if (kc + 1u < slim && ((sb + lc) & 1ull) == 0ull) {
                if (l2) *reinterpret_cast<float2*>(scores + sb + lc) = make_float2(w0, w1); else dsi_st_cs_f2(scores + sb + lc, w0, w1);
            } else { if (kc < slim) scores[sb + lc] = w0; if (kc + 1u < slim) scores[sb + lc + 1u] = w1; }
        }
        if (has_nxt) {
            u32 nxt = cur ^ 1u;
            dsi_commit_k_nvf4(p0, sm.st[nxt], kr0, c); dsi_commit_k_nvf4(p1, sm.st[nxt], kr0 + 32u, c);
            prim::block_sync(); cur = nxt;
        }
    }
}
#endif
#endif

template <typename Val>
TESSERA_FN void dsi_bitonic_t(Val* arr, u32 n, u32 tid, Val pad) {
    if (n <= 1u) return;
    u32 pow2 = 1u; while (pow2 < n) pow2 <<= 1u;
    for (u32 i = n + tid; i < pow2; i += DS_IDX_SEL_THREADS) arr[i] = pad;
    prim::block_sync();
    for (u32 k = 2u; k <= pow2; k <<= 1u) for (u32 j = k >> 1u; j > 0u; j >>= 1u) {
        for (u32 i = tid; i < pow2; i += DS_IDX_SEL_THREADS) {
            u32 ixj = i ^ j;
            if (ixj > i) { Val a = arr[i], b = arr[ixj]; if (((i & k) == 0u) ? (a > b) : (a < b)) { arr[i] = b; arr[ixj] = a; } }
        }
        prim::block_sync();
    }
}
TESSERA_FN void dsi_bitonic_sort(u32* arr, u32 n, u32 tid) { dsi_bitonic_t<u32>(arr, n, tid, 0xFFFFFFFFu); }
} // namespace
#endif
