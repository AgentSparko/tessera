// Blackwell sm_120+ MXFP8 Tensor-Core DualAttend kernel (D==512, BK=32).
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA_D = 512u;
constexpr u32 DA_STRIDE = 516u;
constexpr u32 DA_THREADS = 256u;
constexpr u32 DA_BK = 16u;
constexpr float DA_LOG2E = 1.4426950408889634f;

struct DaArgs {
    const void* q;
    const u8 *swa, *comp;
    const u32 *ids, *slots, *positions, *swa_pt, *comp_pt;
    const float* sinks;
    void* out;
    float scale;
    u32 seqs, rows, live_ctx, heads, splits, window, ratio, id_stride, topk, dim, cd;
    u32 swa_mode, swa_stride, swa_pshift, comp_ctx, comp_pshift, ragged, packed_ids;
    u32 q_fmt, swa_fmt, comp_fmt, out_fmt;
};

TESSERA_FN bool da_live(float v) { return (__float_as_uint(v) & 0x7fffffffu) != 0u; }
TESSERA_FN bool da_ninf(float v) { return __float_as_uint(v) == 0xff800000u; }
TESSERA_FN float da_exp2(float x) { return attn_exp2(x); }

TESSERA_FN float da_ld_f(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) return __int_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    if (fmt == 2u) return mma::e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void da_st_f(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN void da_st2(void* p, u64 idx, float a, float b, u32 fmt) {
    if (fmt == 1u) *reinterpret_cast<u32*>(static_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(a, b);
    else *reinterpret_cast<float2*>(static_cast<float*>(p) + idx) = make_float2(a, b);
}

TESSERA_FN void da_st4(void* p, u64 idx, float4 v, u32 fmt) {
    if (fmt == 1u) {
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + idx) =
            make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = v;
    }
}

TESSERA_FN bool da_resolve_key(
    const DaArgs& a, u32 s, u32 lo, u32 n_swa, u32 klen, u64 id_base, u32 idx,
    const u8*& ptr, u64& elem_off, u32& fmt) {
    if (idx < n_swa) {
        u32 t = lo + idx;
        u64 sr;
        if (a.ragged == 0u) sr = u64(s) * u64(a.live_ctx) + u64(t);
        else if (a.swa_mode == 0u) sr = u64(s) * u64(a.swa_stride) + u64(t % a.swa_stride);
        else if (a.swa_mode == 1u) sr = u64(t) * u64(a.seqs) + u64(s);
        else sr = kv_row_at(a.swa_pt, s, t, a.swa_stride, a.swa_pshift);
        ptr = a.swa;
        elem_off = sr * u64(a.dim);
        fmt = a.swa_fmt;
        return true;
    }
    u32 j = a.ids[id_base + u64(idx - n_swa)];
    if (j >= klen) return false;
    u64 cr = (a.ragged != 0u)
        ? kv_row_at(a.comp_pt, s, j * a.ratio, a.comp_ctx, a.comp_pshift)
        : (u64(s) * u64(a.live_ctx) + u64(j * a.ratio + a.ratio - 1u));
    ptr = a.comp;
    elem_off = cr * u64((a.ragged != 0u) ? a.cd : a.dim);
    fmt = a.comp_fmt;
    return true;
}

TESSERA_FN void da_span(u32 total, u32 splits, u32 sp, u32& ks, u32& ke) {
    u32 chunk = (total + splits - 1u) / splits;
    ks = sp * chunk;
    ke = (ks < total) ? min(ks + chunk, total) : ks;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 KV_FMT>
struct alignas(16) DaMx8Smem {
    static constexpr u32 BUF = (KV_FMT == 2u) ? 2u : 1u;
    static constexpr u32 RBUF = (KV_FMT == 4u) ? 2u : 1u;
    static constexpr u32 VBUF = (KV_FMT == 2u || KV_FMT == 4u) ? 2u : 1u;
    u8 nope[BUF][32u][DA_D];
    u32 raw[RBUF][KV_FMT == 4u ? 32u : 1u][KV_FMT == 4u ? 76u : 1u];
    alignas(16) float red[1u][4u][16u][32u];
    u16 p8[1u][16u][16u];
    u32 p_sc[1u][16u];
    u8 kv_sc[16u];
    float m[16u], l[16u], corr[16u];
    u8 valid_b[VBUF][32u];
};

TESSERA_FN float4 da_ld_q4(const void* q, u64 off, u32 fmt) {
    if (fmt == 1u) {
        uint2 h = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(q) + off));
        return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                           __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    }
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(q) + off));
}

TESSERA_FN uint2 da_pack8_e2m1(u32 q32, u32 se_h2, float se) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    (void)se;
    u32 lo, hi;
    asm("{.reg .b8 b0, b1, b2, b3; .reg .b16 e0, e1, e2, e3; .reg .b32 f0, f1, f2, f3; "
        "mov.b32 {b0, b1, b2, b3}, %2; "
        "cvt.rn.f16x2.e2m1x2 f0, b0; mul.rn.f16x2 f0, f0, %3; cvt.rn.satfinite.e4m3x2.f16x2 e0, f0; "
        "cvt.rn.f16x2.e2m1x2 f1, b1; mul.rn.f16x2 f1, f1, %3; cvt.rn.satfinite.e4m3x2.f16x2 e1, f1; "
        "cvt.rn.f16x2.e2m1x2 f2, b2; mul.rn.f16x2 f2, f2, %3; cvt.rn.satfinite.e4m3x2.f16x2 e2, f2; "
        "cvt.rn.f16x2.e2m1x2 f3, b3; mul.rn.f16x2 f3, f3, %3; cvt.rn.satfinite.e4m3x2.f16x2 e3, f3; "
        "mov.b32 %0, {e0, e1}; mov.b32 %1, {e2, e3};}"
        : "=r"(lo), "=r"(hi)
        : "r"(q32), "r"(se_h2));
    return make_uint2(lo, hi);
#else
    (void)se_h2;
    u32 out[2];
#pragma unroll
    for (u32 w = 0u; w < 2u; w++) {
        u32 v = q32 >> (w << 4u);
        out[w] = mla_pack4_fp8(
            make_float4(prim::from_e2m1(v & 0xFu), prim::from_e2m1((v >> 4u) & 0xFu),
                        prim::from_e2m1((v >> 8u) & 0xFu), prim::from_e2m1((v >> 12u) & 0xFu)),
            se);
    }
    return make_uint2(out[0], out[1]);
#endif
}

template <u32 KV_FMT, u32 R_SHIFT = 2u, typename Smem>
TESSERA_FN void da_mx8_stage(
    Smem& sm, const DaArgs& a, u32 s, u32 lo, u32 n_swa, u32 klen, u64 id_base,
    u32 k0, u32 ke, u32 warp, u32 lane, u32 buf) {
    constexpr u32 RPW = 1u << R_SHIFT;
    u32 kt = (k0 < ke) ? min(ke - k0, 32u) : 0u;
    const u8* kp = a.swa;
    u64 kb = 0ull;
    u32 kf = 0u;
    bool ok = false;
    if (lane < RPW) {
        u32 idx = (warp << R_SHIFT) + lane;
        ok = (idx < kt) && da_resolve_key(a, s, lo, n_swa, klen, id_base, k0 + idx, kp, kb, kf);
        sm.valid_b[buf][idx] = ok ? 1u : 0u;
    }
    u64 kp_u = reinterpret_cast<u64>(kp);
#pragma unroll
    for (u32 j = 0u; j < RPW; j++) {
        u32 r = (warp << R_SHIFT) + j;
        const u8* kpj = reinterpret_cast<const u8*>(__shfl_sync(0xFFFFFFFFu, kp_u, j));
        u64 kbj = __shfl_sync(0xFFFFFFFFu, kb, j);
        bool okj = __shfl_sync(0xFFFFFFFFu, u32(ok), j) != 0u;
        if constexpr (KV_FMT == 4u) {
            const u8* rp = kpj + (kbj >> 4u) * 9ull;
            if (!okj) {
                if (lane < 18u) attn_cp_async16(&sm.raw[buf][r][lane << 2u], a.swa, 0u);
            } else if ((reinterpret_cast<u64>(rp) & 15ull) == 0ull) {
                if (lane < 18u) attn_cp_async16(&sm.raw[buf][r][lane << 2u], rp + (lane << 4u), 16u);
            } else {
                u8* dst = reinterpret_cast<u8*>(sm.raw[buf][r]) + lane * 9u;
                const u8* src = rp + lane * 9u;
#pragma unroll
                for (u32 b = 0u; b < 9u; b++) dst[b] = __ldg(src + b);
            }
        } else {
            u32 sw = (lane ^ (r & 7u)) << 4u;
            const u8* src = okj ? (kpj + kbj + (lane << 4u)) : a.swa;
            attn_cp_async16(&sm.nope[buf][r][sw], src, okj ? 16u : 0u);
        }
    }
    attn_cp_commit();
}

template <u32 ROW_LANES, typename Smem>
TESSERA_FN void da_mx8_unpack_nv4(Smem& sm, u32 tid, u32 mask, u32 rbuf) {
    constexpr u32 ROWS = 32u / ROW_LANES;
    u32 db = tid / ROW_LANES, rl = tid & (ROW_LANES - 1u), bo0 = db * 18u;
    u32 mx = 0u, sp[ROWS] = {};
#pragma unroll
    for (u32 h = 0u; h < ROWS; h++) {
        u32 r = rl + h * ROW_LANES;
        if ((mask >> r) & 1u) {
            const u8* sb = reinterpret_cast<const u8*>(sm.raw[rbuf][r]);
            u32 s0 = sb[bo0], s1 = sb[bo0 + 9u];
            sp[h] = s0 | (s1 << 8u);
            mx = max(mx, max((s0 < 0x7Fu) ? s0 : 0u, (s1 < 0x7Fu) ? s1 : 0u));
        }
    }
#pragma unroll
    for (u32 off = ROW_LANES >> 1u; off > 0u; off >>= 1u) {
        mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float inv;
    u32 sc_b = mma::mx_scale(6.0f * mma::e4m3_to_f32(mx), inv);
    if (rl == 0u) sm.kv_sc[db] = u8(sc_b);
    u32 ch0 = db << 1u;
#pragma unroll
    for (u32 h = 0u; h < ROWS; h++) {
        u32 r = rl + h * ROW_LANES;
        u32 r7 = r & 7u;
        if (((mask >> r) & 1u) == 0u) {
            *reinterpret_cast<uint4*>(&sm.nope[0][r][(ch0 ^ r7) << 4u]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.nope[0][r][((ch0 | 1u) ^ r7) << 4u]) =
                make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const u32* rw = sm.raw[rbuf][r];
        float2 sc2 = mma::e4m3x2_to_f32x2(sp[h]);
#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            float se = ((sub == 0u) ? sc2.x : sc2.y) * inv;
            u32 se_h2 = 0u;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
            asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(se_h2) : "f"(se));
#endif
            u32 b1 = bo0 + sub * 9u + 1u, w0 = b1 >> 2u, sh = (b1 & 3u) << 3u;
            u32 v0 = rw[w0], v1 = rw[w0 + 1u], v2 = sh ? rw[w0 + 2u] : 0u;
            u32 q0 = sh ? __funnelshift_r(v0, v1, sh) : v0;
            u32 q1 = sh ? __funnelshift_r(v1, v2, sh) : v1;
            uint2 p0 = da_pack8_e2m1(q0, se_h2, se);
            uint2 p1 = da_pack8_e2m1(q1, se_h2, se);
            *reinterpret_cast<uint4*>(&sm.nope[0][r][((ch0 | sub) ^ r7) << 4u]) =
                make_uint4(p0.x, p0.y, p1.x, p1.y);
        }
    }
}

template <u32 KV_FMT>
struct DaMx8Qk16 {
    static TESSERA_FN void run(
        DaMx8Smem<KV_FMT>& sm, u32 cur, u32 warp, u32 lane, u32 wg, u32 wl, u32 g, u32 t,
        const u32 qa[4][4], u32 q_sa, u32 krow0, u32 kcol, u32 mask, float scale2) {
        u32 krow = (wg << 4u) + krow0;
        float s0[4] = {}, s1[4] = {};
        u32 kb[4], kbn[4];
        auto ldm_k = [&](u32 dst[4], u32 st) {
            u32 kk = (wl * 4u + st) << 5u;
            attn_ldm_x4(dst, mla_nope_at(sm, cur, krow, kk + kcol));
        };
        ldm_k(kb, 0u);
#pragma unroll
        for (u32 st = 0u; st < 4u; st++) {
            if (st + 1u < 4u) ldm_k(kbn, st + 1u);
            u32 b0[2] = {kb[0], kb[1]}, b1[2] = {kb[2], kb[3]};
            u32 sb = (KV_FMT == 4u) ? u32(sm.kv_sc[wl * 4u + st]) : 127u;
            mma::mma_mx8(s0, qa[st], b0, q_sa, sb, u16(st));
            mma::mma_mx8(s1, qa[st], b1, q_sa, sb, u16(st));
            if (st + 1u < 4u) { kb[0] = kbn[0]; kb[1] = kbn[1]; kb[2] = kbn[2]; kb[3] = kbn[3]; }
        }
        u32 cb = wg << 4u, rsw_g = mla_red_swz(g);
        u32 rc0 = (cb + t * 2u) ^ rsw_g, rc1 = (cb + 8u + t * 2u) ^ rsw_g;
        *reinterpret_cast<float2*>(&sm.red[0][wl][g][rc0]) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&sm.red[0][wl][g + 8u][rc0]) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(&sm.red[0][wl][g][rc1]) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(&sm.red[0][wl][g + 8u][rc1]) = make_float2(s1[2], s1[3]);
        prim::block_sync();

        mla_mx8_softmax(sm, 0u, 0u, warp, lane, mask, scale2);
        prim::block_sync();
    }
};

template <u32 KV_FMT, u32 HEADS, u32 NTH, typename QkFn, typename Smem>
TESSERA_FN void da_mx8_run(const DaArgs& a, Smem& sm) {
    constexpr bool IS64 = (HEADS == 64u);
    constexpr u32 H_SHIFT = IS64 ? 6u : 4u;
    constexpr u32 R_SHIFT = IS64 ? 1u : 2u;
    constexpr u32 ROW_LANES = IS64 ? 32u : 16u;
    constexpr u32 NT = IS64 ? 16u : 8u;
    static_assert(HEADS == 16u || HEADS == 64u, "da heads");
    static_assert(!IS64 || KV_FMT == 4u, "da64 kv fmt");

    u32 hg_count = a.heads >> H_SHIFT;
    u32 sp = blockIdx.x % a.splits;
    u32 rh = blockIdx.x / a.splits;
    u32 hb = rh % hg_count;
    u32 row = rh / hg_count;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    if (row >= limit) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 h0 = hb << H_SHIFT;
    u32 s = (a.ragged != 0u) ? a.slots[row] : (row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[row] : (row % a.live_ctx);
    bool valid_row = (a.ragged == 0u) || (s < a.seqs && p < a.live_ctx);
    u32 lo = (valid_row && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    u32 n_swa = valid_row ? (p + 1u - lo) : 0u;
    u32 klen = valid_row ? ((p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, klen) : a.topk);
    u32 total_k = valid_row ? (n_swa + eff_topk) : 0u;
    u32 ks = 0u, ke = 0u;
    da_span(total_k, a.splits, sp, ks, ke);

    if (!valid_row || ks >= ke) {
        for (u32 h = 0u; h < HEADS; h++) {
            u64 list = u64(row) * a.heads + u64(h0 + h);
            if (a.splits == 1u) {
                if constexpr (NTH == DA_D) {
                    da_st_f(a.out, list * DA_D + tid, 0.0f, a.out_fmt);
                } else {
                    for (u32 d = tid; d < DA_D; d += NTH) {
                        da_st_f(a.out, list * DA_D + d, 0.0f, a.out_fmt);
                    }
                }
            } else {
                u64 pb = (list * a.splits + sp) * u64(DA_STRIDE);
                if (tid == 0u) {
                    da_st_f(a.out, pb + DA_D, attn_neg_inf(), 0u);
                    da_st_f(a.out, pb + DA_D + 1u, 0.0f, 0u);
                }
                if constexpr (NTH == DA_D) {
                    da_st_f(a.out, pb + tid, 0.0f, 0u);
                } else {
                    for (u32 d = tid; d < DA_D; d += NTH) da_st_f(a.out, pb + d, 0.0f, 0u);
                }
            }
        }
        return;
    }

    if (tid < HEADS) {
        float sv = (a.splits == 1u) ? a.sinks[h0 + tid] : attn_neg_inf();
        bool has_sv = (a.splits == 1u) && !da_ninf(sv);
        sm.m[tid] = has_sv ? (sv * DA_LOG2E) : attn_neg_inf();
        sm.l[tid] = has_sv ? 1.0f : 0.0f;
        if constexpr (KV_FMT == 2u) sm.kv_sc[tid] = 127u;
    }

    // Load and MXFP8-quantize Q[16, 128] per wl into registers.
    u32 wg = warp >> 2u, wl = warp & 3u, g = lane >> 2u, t = lane & 3u;
    u32 hg = IS64 ? wg : 0u;
    u32 gh0 = h0 + (hg << 4u);
    u32 qa[4][4], q_sa = 0u;
    u64 qb = u64(row) * a.heads * u64(DA_D);
    u64 qr0 = qb + u64(gh0 + g) * u64(DA_D);
    u64 qr8 = qb + u64(gh0 + g + 8u) * u64(DA_D);
#pragma unroll
    for (u32 st = 0u; st < 4u; st++) {
        u32 off = ((wl * 4u + st) << 5u) + (t << 2u);
        float4 a0 = da_ld_q4(a.q, qr0 + off, a.q_fmt);
        float4 b0 = da_ld_q4(a.q, qr0 + off + 16u, a.q_fmt);
        float4 a1 = da_ld_q4(a.q, qr8 + off, a.q_fmt);
        float4 b1 = da_ld_q4(a.q, qr8 + off + 16u, a.q_fmt);
        float inv0, inv1;
        u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
        q_sa |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (st << 3u);
        qa[st][0] = mla_pack4_fp8(a0, inv0);
        qa[st][1] = mla_pack4_fp8(a1, inv1);
        qa[st][2] = mla_pack4_fp8(b0, inv0);
        qa[st][3] = mla_pack4_fp8(b1, inv1);
    }

    float o[NT][4] = {};
    u64 id_base = u64(row) * u64(a.id_stride);
    float scale2 = a.scale * DA_LOG2E;
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kcol = ((lane >> 3u) & 1u) << 4u;
    u32 d_base = IS64 ? (wl << 7u) : (warp << 6u), vrow = lane;

    da_mx8_stage<KV_FMT, R_SHIFT>(sm, a, s, lo, n_swa, klen, id_base, ks, ke, warp, lane, 0u);
    u32 bi = 0u;
    for (u32 k0 = ks; k0 < ke; k0 += 32u, bi++) {
        u32 cur = (KV_FMT == 2u) ? (bi & 1u) : 0u;
        u32 vcur = (KV_FMT == 2u || KV_FMT == 4u) ? (bi & 1u) : 0u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        if (k0 + 32u < ke) {
            da_mx8_stage<KV_FMT, R_SHIFT>(
                sm, a, s, lo, n_swa, klen, id_base, k0 + 32u, ke, warp, lane, vcur ^ 1u);
        }
        if (mask == 0u) continue;
        if constexpr (KV_FMT == 4u) {
            da_mx8_unpack_nv4<ROW_LANES>(sm, tid, mask, vcur);
            prim::block_sync();
        }

        QkFn::run(sm, cur, warp, lane, wg, wl, g, t, qa, q_sa, krow0, kcol, mask, scale2);

        mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
        u32 pa[4] = {
            *reinterpret_cast<const u32*>(&sm.p8[hg][g][t << 1u]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][t << 1u]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g][8u + (t << 1u)]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][8u + (t << 1u)]),
        };
        u32 sa = sm.p_sc[hg][g + ((lane & 1u) << 3u)];
        u32 sb0 = d_base >> 5u;
        u32 vsb0 = 0u, vsb1 = 0u;
        if constexpr (KV_FMT == 4u) {
            if constexpr (IS64) {
                vsb0 = *reinterpret_cast<const u32*>(&sm.kv_sc[sb0]);
            } else {
                vsb0 = u32(sm.kv_sc[sb0]);
                vsb1 = u32(sm.kv_sc[sb0 + 1u]);
            }
        }
        u32 raw[4], raw_n[4];
        attn_ldm_x4_t(raw, mla_nope_at(sm, cur, vrow, d_base));
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt += 2u) {
            if (nt + 2u < NT) {
                attn_ldm_x4_t(raw_n, mla_nope_at(sm, cur, vrow, d_base + (nt + 2u) * 8u));
            }
            u32 even[2] = {mla_prmt(raw[0], raw[1], 0x6420u), mla_prmt(raw[2], raw[3], 0x6420u)};
            u32 odd[2] = {mla_prmt(raw[0], raw[1], 0x7531u), mla_prmt(raw[2], raw[3], 0x7531u)};
            u32 vsb = 127u;
            if constexpr (KV_FMT == 4u) {
                if constexpr (IS64) vsb = (vsb0 >> ((nt >> 2u) << 3u)) & 0xFFu;
                else vsb = (nt < 4u) ? vsb0 : vsb1;
            }
            mma::mma_mx8(o[nt], pa, even, sa, vsb);
            mma::mma_mx8(o[nt + 1u], pa, odd, sa, vsb);
            if (nt + 2u < NT) { raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3]; }
        }
    }

    if (a.splits > 1u && tid < HEADS) {
        u64 list = u64(row) * a.heads + u64(h0 + tid);
        u64 pb = (list * a.splits + sp) * u64(DA_STRIDE);
        da_st_f(a.out, pb + DA_D, sm.m[tid], 0u);
        da_st_f(a.out, pb + DA_D + 1u, sm.l[tid], 0u);
    }
    u32 ofmt = (a.splits == 1u) ? a.out_fmt : 0u;
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 head = (hg << 4u) + g + (hi << 3u);
        float inv = (a.splits == 1u && da_live(sm.l[head])) ? (1.0f / sm.l[head]) : 1.0f;
        u64 list = u64(row) * a.heads + u64(h0 + head);
        u64 ob = (a.splits == 1u) ? (list * DA_D) : ((list * a.splits + sp) * DA_STRIDE);
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt += 2u) {
            u32 col = d_base + nt * 8u + (t << 2u);
            da_st4(a.out, ob + col, make_float4(
                o[nt][hi * 2u] * inv, o[nt + 1u][hi * 2u] * inv,
                o[nt][hi * 2u + 1u] * inv, o[nt + 1u][hi * 2u + 1u] * inv), ofmt);
        }
    }
}

template <u32 KV_FMT>
TESSERA_FN void da_tc512_mx8(const DaArgs& a) {
    __shared__ DaMx8Smem<KV_FMT> sm;
    da_mx8_run<KV_FMT, 16u, DA_THREADS, DaMx8Qk16<KV_FMT>>(a, sm);
}

#else

template <u32 KV_FMT>
TESSERA_FN void da_tc512_mx8(const DaArgs&) {}

#endif

}  // namespace

#endif
