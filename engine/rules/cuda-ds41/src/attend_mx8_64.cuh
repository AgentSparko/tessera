// Blackwell 64-head/CTA 8-warp MXFP8 DualAttend kernel for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA64_THREADS = DA_THREADS;
constexpr u32 DA64_SMEM_B = 71u * 1024u;
#ifndef DA64_MIN_BLOCKS
#define DA64_MIN_BLOCKS 1
#endif

struct alignas(16) DaMx8Smem64 {
    u8 q[64u][DA_D];
    u8 nope[1u][32u][DA_D];
    u32 raw[2u][32u][76u];
    u16 p8[4u][16u][16u];
    float red[4u][16u][2u];
    alignas(4) u8 kv_sc[16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][32u];
};
static_assert(sizeof(DaMx8Smem64) <= DA64_SMEM_B, "da64 smem");

struct DaRopeArgs {
    const void *cos_buf, *sin_buf;
    u32 flags, cos_off;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN float2 da64_ld_cs2(const void* p, u64 off, u32 bf16) {
    if (bf16 != 0u) {
        u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + off);
        return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 da64_rot4(float4 v, float2 c, float2 s, float sign) {
    return make_float4(
        fmaf(sign * s.x, v.y, v.x * c.x), fmaf(-sign * s.x, v.x, v.y * c.x),
        fmaf(sign * s.y, v.w, v.z * c.y), fmaf(-sign * s.y, v.z, v.w * c.y));
}

TESSERA_FN void da_bar64(u32 hg) {
    asm volatile("bar.sync %0, 64;" :: "r"(hg + 1u) : "memory");
}

TESSERA_FN void da_tc512_mx8_64(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64& sm) {
    u32 hb_cnt = a.heads >> 6u;
    u32 sp = blockIdx.x % a.splits, rh = blockIdx.x / a.splits;
    u32 hb = rh % hb_cnt, row = rh / hb_cnt;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    if (row >= limit) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, h0 = hb << 6u;
    u32 s = (a.ragged != 0u) ? a.slots[row] : (row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[row] : (row % a.live_ctx);
    bool valid_row = (a.ragged == 0u) || (s < a.seqs && p < a.live_ctx);
    u32 lo = (valid_row && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    u32 n_swa = valid_row ? (p + 1u - lo) : 0u;
    u32 klen = valid_row ? ((p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, klen) : a.topk);
    u32 ks = 0u, ke = 0u;
    da_span(valid_row ? (n_swa + eff_topk) : 0u, a.splits, sp, ks, ke);
    if (!valid_row || ks >= ke) {
        da_mx8_zero<64u>(a, row, h0, sp, tid);
        return;
    }

    u64 id_base = u64(row) * u64(a.id_stride);
    da_mx8_stage<4u>(sm, a, s, lo, n_swa, klen, id_base, ks, ke, warp, lane, 0u);

    // Quantize Q[64, 512] into swizzled shared MXFP8 and scales.
    u32 g = lane >> 2u, t = lane & 3u;
    {
        u64 qb = u64(row) * a.heads * u64(DA_D);
        bool fuse_q = (rp.flags & 1u) != 0u;
        u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
        u64 cs_row = u64(rp.cos_off + row) * 32ull;
        float2 q_ca = make_float2(1.0f, 1.0f), q_sa = make_float2(0.0f, 0.0f);
        float2 q_cb = make_float2(1.0f, 1.0f), q_sb = make_float2(0.0f, 0.0f);
        if (fuse_q && g >= 6u) {
            u32 pa = ((g - 6u) << 4u) + (t << 1u);
            q_ca = da64_ld_cs2(rp.cos_buf, cs_row + pa, c_bf16);
            q_sa = da64_ld_cs2(rp.sin_buf, cs_row + pa, s_bf16);
            q_cb = da64_ld_cs2(rp.cos_buf, cs_row + pa + 8u, c_bf16);
            q_sb = da64_ld_cs2(rp.sin_buf, cs_row + pa + 8u, s_bf16);
        }
#pragma unroll
        for (u32 hi = 0u; hi < 8u; hi++) {
            u32 lh = (warp << 3u) + hi, h7 = lh & 7u;
            u64 qr = qb + u64(h0 + lh) * u64(DA_D);
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                u32 st = (half << 3u) + g, off = (st << 5u) + (t << 2u), ch0 = st << 1u;
                float4 va = da_ld_q4(a.q, qr + off, a.q_fmt);
                float4 vb = da_ld_q4(a.q, qr + off + 16u, a.q_fmt);
                if (fuse_q && half == 1u && g >= 6u) {
                    va = da64_rot4(va, q_ca, q_sa, -1.0f);
                    vb = da64_rot4(vb, q_cb, q_sb, -1.0f);
                }
                float inv;
                u32 sc = mla_max4_scale(va, vb, inv);
                *reinterpret_cast<u32*>(&sm.q[lh][((ch0 ^ h7) << 4u) + (t << 2u)]) =
                    mla_pack4_fp8(va, inv);
                *reinterpret_cast<u32*>(&sm.q[lh][(((ch0 | 1u) ^ h7) << 4u) + (t << 2u)]) =
                    mla_pack4_fp8(vb, inv);
                if (t == 0u) sm.q_sc[lh][st] = u8(sc);
            }
        }
    }
    prim::block_sync();

    u32 hg = warp >> 1u, sw = warp & 1u, gh0 = hg << 4u;
    u32 q_sa[4];
    const u32* qsc_p = reinterpret_cast<const u32*>(&sm.q_sc[gh0 + g + ((lane & 1u) << 3u)][0]);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) q_sa[i] = qsc_p[i];

    float sv0 = (a.splits == 1u) ? a.sinks[h0 + gh0 + g] : attn_neg_inf();
    float sv1 = (a.splits == 1u) ? a.sinks[h0 + gh0 + g + 8u] : attn_neg_inf();
    bool has_o0 = (a.splits == 1u) && !da_ninf(sv0);
    bool has_o1 = (a.splits == 1u) && !da_ninf(sv1);
    float old_m0 = has_o0 ? (sv0 * DA_LOG2E) : attn_neg_inf();
    float old_m1 = has_o1 ? (sv1 * DA_LOG2E) : attn_neg_inf();
    float old_l0 = (sw == 0u && has_o0) ? 1.0f : 0.0f;
    float old_l1 = (sw == 0u && has_o1) ? 1.0f : 0.0f;

    float o[32][4] = {};
    float scale2 = a.scale * DA_LOG2E;
    u32 q_row = gh0 + (lane & 15u), q_ch = lane >> 4u, qr7 = q_row & 7u;
    u32 k_row = (sw << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch = (lane >> 3u) & 1u, kr7 = k_row & 7u;
    u32 d_base = sw << 8u, sb0 = sw << 3u, vr7 = lane & 7u;
    u32 q_base_s = u32(__cvta_generic_to_shared(&sm.q[q_row][0]));
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));
    u32 v_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][lane][0]));

    u32 bi = 0u;
    for (u32 k0 = ks; k0 < ke; k0 += 32u, bi++) {
        u32 vcur = bi & 1u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        if (k0 + 32u < ke) {
            da_mx8_stage<4u>(
                sm, a, s, lo, n_swa, klen, id_base, k0 + 32u, ke, warp, lane, vcur ^ 1u);
        }
        if (mask == 0u) continue;
        da_mx8_unpack_nv4(sm, tid, mask, vcur);
        prim::block_sync();

        float s0[4] = {}, s1[4] = {};
        u32 qa[4], qan[4], kw[4], kwn[4];
        attn_ldm_x4_s(qa, q_base_s + ((q_ch ^ qr7) << 4u));
        attn_ldm_x4_s(kw, k_base_s + ((k_ch ^ kr7) << 4u));
#pragma unroll
        for (u32 st = 0u; st < 16u; st++) {
            if (st + 1u < 16u) {
                u32 nst = st + 1u;
                attn_ldm_x4_s(qan, q_base_s + ((((nst << 1u) | q_ch) ^ qr7) << 4u));
                attn_ldm_x4_s(kwn, k_base_s + ((((nst << 1u) | k_ch) ^ kr7) << 4u));
            }
            u32 sb = u32(sm.kv_sc[st]);
            u32 b0[2] = {kw[0], kw[1]}, b1[2] = {kw[2], kw[3]};
            mma::mma_mx8(s0, qa, b0, q_sa[st >> 2u], sb, u16(st & 3u));
            mma::mma_mx8(s1, qa, b1, q_sa[st >> 2u], sb, u16(st & 3u));
            if (st + 1u < 16u) {
                qa[0] = qan[0]; qa[1] = qan[1]; qa[2] = qan[2]; qa[3] = qan[3];
                kw[0] = kwn[0]; kw[1] = kwn[1]; kw[2] = kwn[2]; kw[3] = kwn[3];
            }
        }

        // In-register softmax across the two warps per head group.
        u32 m16 = (mask >> (sw << 4u)) & 0xFFFFu;
        float x00 = s0[0] * scale2, x01 = s0[1] * scale2;
        float x02 = s1[0] * scale2, x03 = s1[1] * scale2;
        float x10 = s0[2] * scale2, x11 = s0[3] * scale2;
        float x12 = s1[2] * scale2, x13 = s1[3] * scale2;
        if (m16 != 0xFFFFu) {
            if (!((m16 >> (t << 1u)) & 1u)) { x00 = attn_neg_inf(); x10 = attn_neg_inf(); }
            if (!((m16 >> ((t << 1u) + 1u)) & 1u)) { x01 = attn_neg_inf(); x11 = attn_neg_inf(); }
            if (!((m16 >> (8u + (t << 1u))) & 1u)) { x02 = attn_neg_inf(); x12 = attn_neg_inf(); }
            if (!((m16 >> (9u + (t << 1u))) & 1u)) { x03 = attn_neg_inf(); x13 = attn_neg_inf(); }
        }
        float mx0 = fmaxf(fmaxf(x00, x01), fmaxf(x02, x03));
        float mx1 = fmaxf(fmaxf(x10, x11), fmaxf(x12, x13));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1u, 4));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2u, 4));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1u, 4));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2u, 4));
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar64(hg);
        mx0 = fmaxf(mx0, sm.red[hg][g][sw ^ 1u]);
        mx1 = fmaxf(mx1, sm.red[hg][g + 8u][sw ^ 1u]);

        float nm0 = fmaxf(old_m0, mx0), nm1 = fmaxf(old_m1, mx1);
        float c0 = has_o0 ? ((nm0 > old_m0) ? attn_exp2(old_m0 - nm0) : 1.0f) : 0.0f;
        float c1 = has_o1 ? ((nm1 > old_m1) ? attn_exp2(old_m1 - nm1) : 1.0f) : 0.0f;
        has_o0 |= (mx0 > attn_neg_inf());
        has_o1 |= (mx1 > attn_neg_inf());
        old_m0 = nm0; old_m1 = nm1;

        float p00 = (x00 > attn_neg_inf()) ? attn_exp2(x00 - nm0) : 0.0f;
        float p01 = (x01 > attn_neg_inf()) ? attn_exp2(x01 - nm0) : 0.0f;
        float p02 = (x02 > attn_neg_inf()) ? attn_exp2(x02 - nm0) : 0.0f;
        float p03 = (x03 > attn_neg_inf()) ? attn_exp2(x03 - nm0) : 0.0f;
        float p10 = (x10 > attn_neg_inf()) ? attn_exp2(x10 - nm1) : 0.0f;
        float p11 = (x11 > attn_neg_inf()) ? attn_exp2(x11 - nm1) : 0.0f;
        float p12 = (x12 > attn_neg_inf()) ? attn_exp2(x12 - nm1) : 0.0f;
        float p13 = (x13 > attn_neg_inf()) ? attn_exp2(x13 - nm1) : 0.0f;
        float ps0 = p00 + p01 + p02 + p03, ps1 = p10 + p11 + p12 + p13;
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1u, 4);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2u, 4);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1u, 4);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2u, 4);
        old_l0 = old_l0 * c0 + ps0;
        old_l1 = old_l1 * c1 + ps1;

        float pinv0, pinv1;
        u32 psc0 = mma::mx_scale((mx0 >= nm0) ? 1.0f : attn_exp2(mx0 - nm0), pinv0);
        u32 psc1 = mma::mx_scale((mx1 >= nm1) ? 1.0f : attn_exp2(mx1 - nm1), pinv1);
        u32 po = (sw << 3u) + (t << 1u);
        *reinterpret_cast<u32*>(&sm.p8[hg][g][po]) =
            u32(mma::f2_e4m3x2(p00 * pinv0, p01 * pinv0)) |
            (u32(mma::f2_e4m3x2(p02 * pinv0, p03 * pinv0)) << 16u);
        *reinterpret_cast<u32*>(&sm.p8[hg][g + 8u][po]) =
            u32(mma::f2_e4m3x2(p10 * pinv1, p11 * pinv1)) |
            (u32(mma::f2_e4m3x2(p12 * pinv1, p13 * pinv1)) << 16u);
        da_bar64(hg);

        if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
            for (u32 nt = 0u; nt < 32u; nt++) {
                o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
            }
        }
        u32 pa[4] = {
            *reinterpret_cast<const u32*>(&sm.p8[hg][g][t << 1u]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][t << 1u]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g][8u + (t << 1u)]),
            *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][8u + (t << 1u)]),
        };
        u32 sa = (lane & 1u) ? psc1 : psc0;
        u32 raw[4], raw_n[4];
        attn_ldm_x4_ts(raw, v_base_s + (((d_base >> 4u) ^ vr7) << 4u));
#pragma unroll
        for (u32 nt = 0u; nt < 32u; nt += 2u) {
            if (nt + 2u < 32u) {
                attn_ldm_x4_ts(
                    raw_n, v_base_s + ((((d_base + (nt + 2u) * 8u) >> 4u) ^ vr7) << 4u));
            }
            u32 ev[2] = {mla_prmt(raw[0], raw[1], 0x6420u), mla_prmt(raw[2], raw[3], 0x6420u)};
            u32 od[2] = {mla_prmt(raw[0], raw[1], 0x7531u), mla_prmt(raw[2], raw[3], 0x7531u)};
            u32 vb = u32(sm.kv_sc[sb0 + (nt >> 2u)]);
            mma::mma_mx8(o[nt], pa, ev, sa, vb);
            mma::mma_mx8(o[nt + 1u], pa, od, sa, vb);
            if (nt + 2u < 32u) {
                raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3];
            }
        }
    }

    if (t == 0u) {
        sm.red[hg][g][sw] = old_l0;
        sm.red[hg][g + 8u][sw] = old_l1;
    }
    da_bar64(hg);
    float tot_l0 = sm.red[hg][g][0] + sm.red[hg][g][1];
    float tot_l1 = sm.red[hg][g + 8u][0] + sm.red[hg][g + 8u][1];
    u32 ofmt = (a.splits == 1u) ? a.out_fmt : 0u;
    u64 l0 = u64(row) * a.heads + h0 + gh0 + g, l1 = l0 + 8u;
    if (a.splits > 1u && sw == 0u && t == 0u) {
        u64 pb0 = (l0 * a.splits + sp) * u64(DA_STRIDE);
        u64 pb1 = (l1 * a.splits + sp) * u64(DA_STRIDE);
        da_st_f(a.out, pb0 + DA_D, old_m0, 0u);
        da_st_f(a.out, pb0 + DA_D + 1u, tot_l0, 0u);
        da_st_f(a.out, pb1 + DA_D, old_m1, 0u);
        da_st_f(a.out, pb1 + DA_D + 1u, tot_l1, 0u);
    }
    float inv0 = (a.splits == 1u && da_live(tot_l0)) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = (a.splits == 1u && da_live(tot_l1)) ? (1.0f / tot_l1) : 1.0f;
    u64 ob0 = (a.splits == 1u) ? (l0 * DA_D) : ((l0 * a.splits + sp) * DA_STRIDE);
    u64 ob1 = (a.splits == 1u) ? (l1 * DA_D) : ((l1 * a.splits + sp) * DA_STRIDE);
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
#pragma unroll
    for (u32 nt = 0u; nt < 32u; nt += 2u) {
        u32 col = d_base + nt * 8u + (t << 2u);
        float4 vo0 = make_float4(
            o[nt][0] * inv0, o[nt + 1u][0] * inv0, o[nt][1] * inv0, o[nt + 1u][1] * inv0);
        float4 vo1 = make_float4(
            o[nt][2] * inv1, o[nt + 1u][2] * inv1, o[nt][3] * inv1, o[nt + 1u][3] * inv1);
        if (fuse_o && col >= 448u) {
            u32 po = (col - 448u) >> 1u;
            float2 co = da64_ld_cs2(rp.cos_buf, cs_row + po, c_bf16);
            float2 so = da64_ld_cs2(rp.sin_buf, cs_row + po, s_bf16);
            vo0 = da64_rot4(vo0, co, so, 1.0f);
            vo1 = da64_rot4(vo1, co, so, 1.0f);
        }
        da_st4(a.out, ob0 + col, vo0, ofmt);
        da_st4(a.out, ob1 + col, vo1, ofmt);
    }
}

#else

TESSERA_FN void da_tc512_mx8_64(const DaArgs&, const DaRopeArgs&, DaMx8Smem64&) {}

#endif

}  // namespace

#endif
