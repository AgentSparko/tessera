// Blackwell 64-head/CTA MXFP8 DualAttend kernels for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA64_THREADS = DA_THREADS;
constexpr u32 DA64_SMEM_B = 71u * 1024u;
constexpr u32 DA64_W16_THREADS = 512u;
constexpr u32 DA64_W16_SMEM_B = 92u * 1024u;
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

struct alignas(16) DaMx8Smem64W16 {
    u8 q[64u][DA_D];
    u8 nope[2u][32u][DA_D];
    u32 raw[64u][76u];
    u16 p8[4u][16u][32u];
    alignas(16) float red[4u][16u][4u];
    alignas(4) u8 kv_sc[2u][16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][64u];
};
static_assert(sizeof(DaMx8Smem64W16) <= DA64_W16_SMEM_B, "da64 w16 smem");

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

template <u32 HPW, typename Smem>
TESSERA_FN void da64_quant_q(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, u32 row, u32 h0,
    u32 warp, u32 g, u32 t) {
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
    for (u32 hi = 0u; hi < HPW; hi++) {
        u32 lh = warp * HPW + hi, h7 = lh & 7u;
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
    prim::block_sync();
}

template <u32 NT_LIM>
TESSERA_FN void da64_rescale_o(float (&o)[NT_LIM][4], float c0, float c1) {
    if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_LIM; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
    }
}

TESSERA_FN u32 da64_kv_sc(const DaMx8Smem64& sm, u32, u32 idx) {
    return u32(sm.kv_sc[idx]);
}

TESSERA_FN u32 da64_kv_sc(const DaMx8Smem64W16& sm, u32 half, u32 idx) {
    return u32(sm.kv_sc[half][idx]);
}

template <u32 NT_LIM, u32 P_OFF, u32 HALF, typename Smem>
TESSERA_FN void da64_pv_mma_k32(
    const Smem& sm, float (&o)[NT_LIM][4], u32 hg, u32 g, u32 t, u32 lane, u32 d_base,
    u32 sb0, u32 vr7, u32 v_base_s, u32 psc0, u32 psc1) {
    u32 pa[4] = {
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + 8u + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + 8u + (t << 1u)]),
    };
    u32 sa = (lane & 1u) ? psc1 : psc0;
    u32 raw[4], raw_n[4];
    attn_ldm_x4_ts(raw, v_base_s + (((d_base >> 4u) ^ vr7) << 4u));
#pragma unroll
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
        if (nt + 2u < NT_LIM) {
            attn_ldm_x4_ts(
                raw_n, v_base_s + ((((d_base + (nt + 2u) * 8u) >> 4u) ^ vr7) << 4u));
        }
        u32 ev[2] = {mla_prmt(raw[0], raw[1], 0x6420u), mla_prmt(raw[2], raw[3], 0x6420u)};
        u32 od[2] = {mla_prmt(raw[0], raw[1], 0x7531u), mla_prmt(raw[2], raw[3], 0x7531u)};
        u32 vb = da64_kv_sc(sm, HALF, sb0 + (nt >> 2u));
        mma::mma_mx8(o[nt], pa, ev, sa, vb);
        mma::mma_mx8(o[nt + 1u], pa, od, sa, vb);
        if (nt + 2u < NT_LIM) {
            raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3];
        }
    }
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 sp, u32 d_base, float old_m0, float old_m1,
    float tot_l0, float tot_l1) {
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
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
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

template <u32 NTH>
TESSERA_FN void da64_zero_mx8(const DaArgs& a, u32 row, u32 h0, u32 tid) {
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32* d_p = reinterpret_cast<u32*>(row_p + u64(h0) * 512ull);
    for (u32 i = tid; i < 64u * 128u; i += NTH) d_p[i] = 0u;
    u32* s_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(h0) * 16ull);
    for (u32 i = tid; i < 64u * 4u; i += NTH) s_p[i] = 0x7F7F7F7Fu;
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o_mx8(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 d_base, float tot_l0, float tot_l1) {
    float inv0 = da_live(tot_l0) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = da_live(tot_l1) ? (1.0f / tot_l1) : 1.0f;
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32 lh0 = h0 + gh0 + g, lh1 = lh0 + 8u;
    u8* d0_p = row_p + u64(lh0) * 512ull;
    u8* d1_p = row_p + u64(lh1) * 512ull;
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
    u32 sc0_pk[NT_LIM >> 4u] = {}, sc1_pk[NT_LIM >> 4u] = {};
#pragma unroll
    for (u32 bi = 0u; bi < (NT_LIM >> 2u); bi++) {
        u32 nt = bi << 2u;
        u32 col_a = d_base + nt * 8u + (t << 2u), col_b = col_a + 16u;
        float4 v0a = make_float4(
            o[nt][0] * inv0, o[nt + 1u][0] * inv0, o[nt][1] * inv0, o[nt + 1u][1] * inv0);
        float4 v1a = make_float4(
            o[nt][2] * inv1, o[nt + 1u][2] * inv1, o[nt][3] * inv1, o[nt + 1u][3] * inv1);
        float4 v0b = make_float4(
            o[nt + 2u][0] * inv0, o[nt + 3u][0] * inv0, o[nt + 2u][1] * inv0, o[nt + 3u][1] * inv0);
        float4 v1b = make_float4(
            o[nt + 2u][2] * inv1, o[nt + 3u][2] * inv1, o[nt + 2u][3] * inv1, o[nt + 3u][3] * inv1);
        if (fuse_o && col_a >= 448u) {
            u32 po = (col_a - 448u) >> 1u;
            float2 co = da64_ld_cs2(rp.cos_buf, cs_row + po, c_bf16);
            float2 so = da64_ld_cs2(rp.sin_buf, cs_row + po, s_bf16);
            v0a = da64_rot4(v0a, co, so, 1.0f);
            v1a = da64_rot4(v1a, co, so, 1.0f);
            float2 cob = da64_ld_cs2(rp.cos_buf, cs_row + po + 8u, c_bf16);
            float2 sob = da64_ld_cs2(rp.sin_buf, cs_row + po + 8u, s_bf16);
            v0b = da64_rot4(v0b, cob, sob, 1.0f);
            v1b = da64_rot4(v1b, cob, sob, 1.0f);
        }
        float qi0, qi1;
        u32 s0 = mla_max4_scale(v0a, v0b, qi0) & 0xFFu;
        u32 s1 = mla_max4_scale(v1a, v1b, qi1) & 0xFFu;
        *reinterpret_cast<u32*>(d0_p + col_a) = mla_pack4_fp8(v0a, qi0);
        *reinterpret_cast<u32*>(d0_p + col_b) = mla_pack4_fp8(v0b, qi0);
        *reinterpret_cast<u32*>(d1_p + col_a) = mla_pack4_fp8(v1a, qi1);
        *reinterpret_cast<u32*>(d1_p + col_b) = mla_pack4_fp8(v1b, qi1);
        sc0_pk[bi >> 2u] |= s0 << ((bi & 3u) << 3u);
        sc1_pk[bi >> 2u] |= s1 << ((bi & 3u) << 3u);
    }
    if (t == 0u) {
        u32* s0_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(lh0) * 16ull);
        u32* s1_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(lh1) * 16ull);
        u32 sw_w = sw * (NT_LIM >> 4u);
#pragma unroll
        for (u32 w = 0u; w < (NT_LIM >> 4u); w++) {
            s0_p[sw_w + w] = sc0_pk[w];
            s1_p[sw_w + w] = sc1_pk[w];
        }
    }
}

TESSERA_FN void da_bar64(u32 hg) {
    asm volatile("bar.sync %0, 64;" :: "r"(hg + 1u) : "memory");
}

TESSERA_FN void da_bar128(u32 hg) {
    asm volatile("bar.sync %0, 128;" :: "r"(hg + 1u) : "memory");
}

struct Da64State {
    u32 sp, h0, row, s, lo, n_swa, klen, ks, ke;
    u32 q_sa[4], q_base_s, v_base_s;
    bool has_o0, has_o1;
    float old_m0, old_m1, old_l0, old_l1;
};

TESSERA_FN bool da64_init_row(const DaArgs& a, Da64State& st, bool& in_bounds) {
    u32 hb_cnt = a.heads >> 6u;
    st.sp = blockIdx.x % a.splits;
    u32 rh = blockIdx.x / a.splits;
    st.h0 = (rh % hb_cnt) << 6u;
    st.row = rh / hb_cnt;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    in_bounds = (st.row < limit);
    if (!in_bounds) return false;
    st.s = (a.ragged != 0u) ? a.slots[st.row] : (st.row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[st.row] : (st.row % a.live_ctx);
    bool valid_row = (a.ragged == 0u) || (st.s < a.seqs && p < a.live_ctx);
    st.lo = (valid_row && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    st.n_swa = valid_row ? (p + 1u - st.lo) : 0u;
    st.klen = valid_row ? ((p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (st.klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, st.klen) : a.topk);
    st.ks = 0u; st.ke = 0u;
    da_span(valid_row ? (st.n_swa + eff_topk) : 0u, a.splits, st.sp, st.ks, st.ke);
    return valid_row && (st.ks < st.ke);
}

template <u32 HPW, typename Smem>
TESSERA_FN void da64_prep_q_sinks(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st,
    u32 gh0, u32 warp, u32 lane, u32 g, u32 t, u32 sw) {
    da64_quant_q<HPW>(a, rp, sm, st.row, st.h0, warp, g, t);
    const u32* qsc_p = reinterpret_cast<const u32*>(&sm.q_sc[gh0 + g + ((lane & 1u) << 3u)][0]);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) st.q_sa[i] = qsc_p[i];
    float sv0 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g] : attn_neg_inf();
    float sv1 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g + 8u] : attn_neg_inf();
    st.has_o0 = (a.splits == 1u) && !da_ninf(sv0);
    st.has_o1 = (a.splits == 1u) && !da_ninf(sv1);
    st.old_m0 = st.has_o0 ? (sv0 * DA_LOG2E) : attn_neg_inf();
    st.old_m1 = st.has_o1 ? (sv1 * DA_LOG2E) : attn_neg_inf();
    st.old_l0 = (sw == 0u && st.has_o0) ? 1.0f : 0.0f;
    st.old_l1 = (sw == 0u && st.has_o1) ? 1.0f : 0.0f;
    st.q_base_s = u32(__cvta_generic_to_shared(&sm.q[gh0 + (lane & 15u)][0]));
    st.v_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][lane][0]));
}

TESSERA_FN void da64_softmax_rescale(
    float mx0, float mx1, Da64State& st,
    float& c0, float& c1, float& pinv0, float& pinv1, u32& psc0, u32& psc1) {
    float nm0 = fmaxf(st.old_m0, mx0), nm1 = fmaxf(st.old_m1, mx1);
    c0 = st.has_o0 ? ((nm0 > st.old_m0) ? attn_exp2(st.old_m0 - nm0) : 1.0f) : 0.0f;
    c1 = st.has_o1 ? ((nm1 > st.old_m1) ? attn_exp2(st.old_m1 - nm1) : 1.0f) : 0.0f;
    st.has_o0 |= (mx0 > attn_neg_inf());
    st.has_o1 |= (mx1 > attn_neg_inf());
    st.old_m0 = nm0; st.old_m1 = nm1;
    psc0 = mma::mx_scale((mx0 >= nm0) ? 1.0f : attn_exp2(mx0 - nm0), pinv0);
    psc1 = mma::mx_scale((mx1 >= nm1) ? 1.0f : attn_exp2(mx1 - nm1), pinv1);
}

TESSERA_FN void da64_copy_nv4_row(
    u32* dst, const u8* dummy, const u8* src_buf, u64 elem_off, bool valid, u32 lane) {
    if (!valid) {
        if (lane < 18u) attn_cp_async16(&dst[lane << 2u], dummy, 0u);
        return;
    }
    const u8* rp = src_buf + (elem_off >> 4u) * 9ull;
    if ((reinterpret_cast<u64>(rp) & 15ull) == 0ull) {
        if (lane < 18u) attn_cp_async16(&dst[lane << 2u], rp + (lane << 4u), 16u);
        return;
    }
    u8* out_b = reinterpret_cast<u8*>(dst) + lane * 9u;
    const u8* in_b = rp + lane * 9u;
#pragma unroll
    for (u32 b = 0u; b < 9u; b++) out_b[b] = __ldg(in_b + b);
}

TESSERA_FN void da64_stage_w16_bk64(
    DaMx8Smem64W16& sm, const DaArgs& a, const Da64State& st, u64 id_base,
    u32 k0, u32 warp, u32 lane, u32 vbuf) {
    u32 kt = (k0 < st.ke) ? min(st.ke - k0, 64u) : 0u;
    const u8* kp = a.swa;
    u64 kb = 0ull;
    u32 kf = 0u;
    bool ok = false;
    u32 base_r = warp << 2u;
    if (lane < 4u) {
        u32 idx = base_r + lane;
        ok = (idx < kt) && da_resolve_key(a, st.s, st.lo, st.n_swa, st.klen, id_base, k0 + idx, kp, kb, kf);
        sm.valid_b[vbuf][idx] = ok ? 1u : 0u;
    }
    u64 kp_u = reinterpret_cast<u64>(kp);
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        da64_copy_nv4_row(
            sm.raw[base_r + j], a.swa,
            reinterpret_cast<const u8*>(__shfl_sync(0xFFFFFFFFu, kp_u, j)),
            __shfl_sync(0xFFFFFFFFu, kb, j),
            __shfl_sync(0xFFFFFFFFu, u32(ok), j) != 0u, lane);
    }
    attn_cp_commit();
}

TESSERA_FN uint4 da64_decode16_nv4(const u32* rw, u32 byte_off, float sc_val) {
    u32 se_h2 = 0u;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(se_h2) : "f"(sc_val));
#endif
    u32 wi = byte_off >> 2u, sh = (byte_off & 3u) << 3u;
    u32 a = rw[wi], b = rw[wi + 1u], c = sh ? rw[wi + 2u] : 0u;
    u32 lo = sh ? __funnelshift_r(a, b, sh) : a;
    u32 hi = sh ? __funnelshift_r(b, c, sh) : b;
    uint2 p0 = da_pack8_e2m1(lo, se_h2, sc_val);
    uint2 p1 = da_pack8_e2m1(hi, se_h2, sc_val);
    return make_uint4(p0.x, p0.y, p1.x, p1.y);
}

TESSERA_FN void da64_unpack_nv4_half(
    DaMx8Smem64W16& sm, u32 warp, u32 lane, u32 mask, u32 half) {
    u32 db = warp, r = (half << 5u) + lane, bo0 = db * 18u;
    u32 mx = 0u, sp = 0u;
    bool valid = ((mask >> lane) & 1u) != 0u;
    if (valid) {
        const u8* sb = reinterpret_cast<const u8*>(sm.raw[r]);
        u32 s0 = sb[bo0], s1 = sb[bo0 + 9u];
        sp = s0 | (s1 << 8u);
        mx = max((s0 < 0x7Fu) ? s0 : 0u, (s1 < 0x7Fu) ? s1 : 0u);
    }
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    float inv;
    u32 sc_b = mma::mx_scale(6.0f * mma::e4m3_to_f32(mx), inv);
    if (lane == 0u) sm.kv_sc[half][db] = u8(sc_b);
    u32 ch0 = db << 1u, r7 = lane & 7u;
    u32 off0 = (ch0 ^ r7) << 4u, off1 = ((ch0 | 1u) ^ r7) << 4u;
    if (!valid) {
        *reinterpret_cast<uint4*>(&sm.nope[half][lane][off0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.nope[half][lane][off1]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const u32* rw = sm.raw[r];
    float2 sc2 = mma::e4m3x2_to_f32x2(sp);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off0]) = da64_decode16_nv4(rw, bo0 + 1u, sc2.x * inv);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off1]) = da64_decode16_nv4(rw, bo0 + 10u, sc2.y * inv);
}

template <typename Smem>
TESSERA_FN void da64_qk_k16(
    const u32 q_sa[4], const Smem& sm, u32 k_half, u32 q_base_s, u32 k_base_s,
    u32 q_ch, u32 qr7, u32 k_ch, u32 kr7, float s0[4], float s1[4]) {
    u32 qa[4], qan[4], kw[4], kwn[4];
    attn_ldm_x4_s(qa, q_base_s + ((q_ch ^ qr7) << 4u));
    attn_ldm_x4_s(kw, k_base_s + ((k_ch ^ kr7) << 4u));
#pragma unroll
    for (u32 kst = 0u; kst < 16u; kst++) {
        if (kst + 1u < 16u) {
            u32 nst = kst + 1u;
            attn_ldm_x4_s(qan, q_base_s + ((((nst << 1u) | q_ch) ^ qr7) << 4u));
            attn_ldm_x4_s(kwn, k_base_s + ((((nst << 1u) | k_ch) ^ kr7) << 4u));
        }
        u32 sb = da64_kv_sc(sm, k_half, kst);
        u32 b0[2] = {kw[0], kw[1]}, b1[2] = {kw[2], kw[3]};
        mma::mma_mx8(s0, qa, b0, q_sa[kst >> 2u], sb, u16(kst & 3u));
        mma::mma_mx8(s1, qa, b1, q_sa[kst >> 2u], sb, u16(kst & 3u));
        if (kst + 1u < 16u) {
            qa[0] = qan[0]; qa[1] = qan[1]; qa[2] = qan[2]; qa[3] = qan[3];
            kw[0] = kwn[0]; kw[1] = kwn[1]; kw[2] = kwn[2]; kw[3] = kwn[3];
        }
    }
}

TESSERA_FN void da64_scores_m16(
    const float s0[4], const float s1[4], float scale2, u32 m16, u32 t,
    float x0[4], float x1[4], float& mx0, float& mx1) {
    x0[0] = s0[0] * scale2; x0[1] = s0[1] * scale2;
    x1[0] = s0[2] * scale2; x1[1] = s0[3] * scale2;
    x0[2] = s1[0] * scale2; x0[3] = s1[1] * scale2;
    x1[2] = s1[2] * scale2; x1[3] = s1[3] * scale2;
    if (m16 != 0xFFFFu) {
        if (!((m16 >> (t << 1u)) & 1u)) { x0[0] = attn_neg_inf(); x1[0] = attn_neg_inf(); }
        if (!((m16 >> ((t << 1u) + 1u)) & 1u)) { x0[1] = attn_neg_inf(); x1[1] = attn_neg_inf(); }
        if (!((m16 >> (8u + (t << 1u))) & 1u)) { x0[2] = attn_neg_inf(); x1[2] = attn_neg_inf(); }
        if (!((m16 >> (9u + (t << 1u))) & 1u)) { x0[3] = attn_neg_inf(); x1[3] = attn_neg_inf(); }
    }
    mx0 = fmaxf(fmaxf(x0[0], x0[1]), fmaxf(x0[2], x0[3]));
    mx1 = fmaxf(fmaxf(x1[0], x1[1]), fmaxf(x1[2], x1[3]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1u, 4));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2u, 4));
}

template <typename Smem>
TESSERA_FN void da64_pack_p8(
    Smem& sm, const float x0[4], const float x1[4],
    float m0, float m1, float pinv0, float pinv1,
    u32 hg, u32 g, u32 po, float& ps0, float& ps1) {
    float p00 = (x0[0] > attn_neg_inf()) ? attn_exp2(x0[0] - m0) : 0.0f;
    float p01 = (x0[1] > attn_neg_inf()) ? attn_exp2(x0[1] - m0) : 0.0f;
    float p02 = (x0[2] > attn_neg_inf()) ? attn_exp2(x0[2] - m0) : 0.0f;
    float p03 = (x0[3] > attn_neg_inf()) ? attn_exp2(x0[3] - m0) : 0.0f;
    float p10 = (x1[0] > attn_neg_inf()) ? attn_exp2(x1[0] - m1) : 0.0f;
    float p11 = (x1[1] > attn_neg_inf()) ? attn_exp2(x1[1] - m1) : 0.0f;
    float p12 = (x1[2] > attn_neg_inf()) ? attn_exp2(x1[2] - m1) : 0.0f;
    float p13 = (x1[3] > attn_neg_inf()) ? attn_exp2(x1[3] - m1) : 0.0f;
    *reinterpret_cast<u32*>(&sm.p8[hg][g][po]) =
        u32(mma::f2_e4m3x2(p00 * pinv0, p01 * pinv0)) |
        (u32(mma::f2_e4m3x2(p02 * pinv0, p03 * pinv0)) << 16u);
    *reinterpret_cast<u32*>(&sm.p8[hg][g + 8u][po]) =
        u32(mma::f2_e4m3x2(p10 * pinv1, p11 * pinv1)) |
        (u32(mma::f2_e4m3x2(p12 * pinv1, p13 * pinv1)) << 16u);
    ps0 = (p00 + p01) + (p02 + p03);
    ps1 = (p10 + p11) + (p12 + p13);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1u, 4);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2u, 4);
}

template <u32 NTH, bool OUT_MX8>
TESSERA_FN bool da64_start(const DaArgs& a, Da64State& st, u32 tid) {
    bool in_bounds = false;
    if (da64_init_row(a, st, in_bounds)) return true;
    if (in_bounds) {
        if constexpr (OUT_MX8) da64_zero_mx8<NTH>(a, st.row, st.h0, tid);
        else if (tid < DA_THREADS) da_mx8_zero<64u>(a, st.row, st.h0, st.sp, tid);
    }
    return false;
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_start<DA64_THREADS, OUT_MX8>(a, st, tid)) return;
    u64 id_base = u64(st.row) * u64(a.id_stride);
    da_mx8_stage<4u>(sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, st.ks, st.ke, warp, lane, 0u);

    u32 g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 1u, sw = warp & 1u, gh0 = hg << 4u;
    da64_prep_q_sinks<8u>(a, rp, sm, st, gh0, warp, lane, g, t, sw);

    float o[32][4] = {};
    float scale2 = a.scale * DA_LOG2E;
    u32 q_ch = lane >> 4u, qr7 = (gh0 + (lane & 15u)) & 7u;
    u32 k_row = (sw << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch = (lane >> 3u) & 1u, kr7 = k_row & 7u;
    u32 d_base = sw << 8u, sb0 = sw << 3u, vr7 = lane & 7u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 32u, bi++) {
        u32 vcur = bi & 1u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        if (k0 + 32u < st.ke) {
            da_mx8_stage<4u>(
                sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, k0 + 32u, st.ke, warp, lane,
                vcur ^ 1u);
        }
        if (mask == 0u) continue;
        da_mx8_unpack_nv4(sm, tid, mask, vcur);
        prim::block_sync();

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (mask >> (sw << 4u)) & 0xFFFFu;
        da64_qk_k16(st.q_sa, sm, 0u, st.q_base_s, k_base_s, q_ch, qr7, k_ch, kr7, s0, s1);
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar64(hg);
        mx0 = fmaxf(mx0, sm.red[hg][g][sw ^ 1u]);
        mx1 = fmaxf(mx1, sm.red[hg][g + 8u][sw ^ 1u]);

        float c0, c1, pinv0, pinv1, ps0, ps1;
        u32 psc0, psc1;
        da64_softmax_rescale(mx0, mx1, st, c0, c1, pinv0, pinv1, psc0, psc1);
        da64_pack_p8(sm, x0, x1, st.old_m0, st.old_m1, pinv0, pinv1, hg, g, (sw << 3u) + (t << 1u), ps0, ps1);
        st.old_l0 = st.old_l0 * c0 + ps0;
        st.old_l1 = st.old_l1 * c1 + ps1;

        da_bar64(hg);
        da64_rescale_o<32u>(o, c0, c1);
        da64_pv_mma_k32<32u, 0u, 0u>(sm, o, hg, g, t, lane, d_base, sb0, vr7, st.v_base_s, psc0, psc1);
    }

    if (t == 0u) {
        sm.red[hg][g][sw] = st.old_l0;
        sm.red[hg][g + 8u][sw] = st.old_l1;
    }
    da_bar64(hg);
    float tot_l0 = sm.red[hg][g][0] + sm.red[hg][g][1];
    float tot_l1 = sm.red[hg][g + 8u][0] + sm.red[hg][g + 8u][1];
    if constexpr (OUT_MX8) {
        da64_store_o_mx8<32u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    } else {
        da64_store_o<32u>(
            a, rp, o, st.row, st.h0, gh0, g, t, sw, st.sp, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
    }
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64W16& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_start<DA64_W16_THREADS, OUT_MX8>(a, st, tid)) return;
    u64 id_base = u64(st.row) * u64(a.id_stride);
    da64_stage_w16_bk64(sm, a, st, id_base, st.ks, warp, lane, 0u);

    u32 g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, sw = warp & 3u, gh0 = hg << 4u;
    da64_prep_q_sinks<4u>(a, rp, sm, st, gh0, warp, lane, g, t, sw);

    float o[16][4] = {};
    float scale2 = a.scale * DA_LOG2E;
    u32 q_ch = lane >> 4u, qr7 = (gh0 + (lane & 15u)) & 7u;
    u32 k_half = sw >> 1u;
    u32 k_row = ((sw & 1u) << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch = (lane >> 3u) & 1u, kr7 = k_row & 7u;
    u32 d_base = sw << 7u, sb0 = sw << 2u, vr7 = lane & 7u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[k_half][k_row][0]));
    u32 v_base_s1 = u32(__cvta_generic_to_shared(&sm.nope[1u][lane][0]));

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 64u, bi++) {
        u32 vcur = bi & 1u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask_lo = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        u32 mask_hi = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][32u + lane] != 0u);
        if ((mask_lo | mask_hi) == 0u) {
            if (k0 + 64u < st.ke) {
                da64_stage_w16_bk64(sm, a, st, id_base, k0 + 64u, warp, lane, vcur ^ 1u);
            }
            continue;
        }
        if (mask_lo != 0u) da64_unpack_nv4_half(sm, warp, lane, mask_lo, 0u);
        if (mask_hi != 0u) da64_unpack_nv4_half(sm, warp, lane, mask_hi, 1u);
        prim::block_sync();
        if (k0 + 64u < st.ke) {
            da64_stage_w16_bk64(sm, a, st, id_base, k0 + 64u, warp, lane, vcur ^ 1u);
        }

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (((k_half == 0u) ? mask_lo : mask_hi) >> ((sw & 1u) << 4u)) & 0xFFFFu;
        if (m16 != 0u) {
            da64_qk_k16(
                st.q_sa, sm, k_half, st.q_base_s, k_base_s, q_ch, qr7, k_ch, kr7, s0, s1);
        }
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar128(hg);
        float4 r0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
        float4 r1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
        float mx0_lo = fmaxf(r0.x, r0.y), mx0_hi = fmaxf(r0.z, r0.w);
        float mx1_lo = fmaxf(r1.x, r1.y), mx1_hi = fmaxf(r1.z, r1.w);

        // Sequential 32-key updates match BK=32 E4M3 quantization bit-for-bit.
        float c0_lo, c1_lo, pinv0_lo, pinv1_lo;
        u32 psc0_lo, psc1_lo;
        da64_softmax_rescale(mx0_lo, mx1_lo, st, c0_lo, c1_lo, pinv0_lo, pinv1_lo, psc0_lo, psc1_lo);
        float nm0_lo = st.old_m0, nm1_lo = st.old_m1;
        float c0_hi, c1_hi, pinv0_hi, pinv1_hi;
        u32 psc0_hi, psc1_hi;
        da64_softmax_rescale(mx0_hi, mx1_hi, st, c0_hi, c1_hi, pinv0_hi, pinv1_hi, psc0_hi, psc1_hi);

        float m_use0 = (k_half == 0u) ? nm0_lo : st.old_m0;
        float m_use1 = (k_half == 0u) ? nm1_lo : st.old_m1;
        float pinv0 = (k_half == 0u) ? pinv0_lo : pinv0_hi;
        float pinv1 = (k_half == 0u) ? pinv1_lo : pinv1_hi;
        float ps0, ps1;
        da64_pack_p8(sm, x0, x1, m_use0, m_use1, pinv0, pinv1, hg, g, (sw << 3u) + (t << 1u), ps0, ps1);
        if (k_half == 0u) {
            st.old_l0 = (st.old_l0 * c0_lo + ps0) * c0_hi;
            st.old_l1 = (st.old_l1 * c1_lo + ps1) * c1_hi;
        } else {
            st.old_l0 = st.old_l0 * (c0_lo * c0_hi) + ps0;
            st.old_l1 = st.old_l1 * (c1_lo * c1_hi) + ps1;
        }

        da_bar128(hg);
        da64_rescale_o<16u>(o, c0_lo, c1_lo);
        if (mask_lo != 0u) {
            da64_pv_mma_k32<16u, 0u, 0u>(
                sm, o, hg, g, t, lane, d_base, sb0, vr7, st.v_base_s, psc0_lo, psc1_lo);
        }
        da64_rescale_o<16u>(o, c0_hi, c1_hi);
        if (mask_hi != 0u) {
            da64_pv_mma_k32<16u, 16u, 1u>(
                sm, o, hg, g, t, lane, d_base, sb0, vr7, v_base_s1, psc0_hi, psc1_hi);
        }
    }

    if (t == 0u) {
        sm.red[hg][g][sw] = st.old_l0;
        sm.red[hg][g + 8u][sw] = st.old_l1;
    }
    da_bar128(hg);
    float4 l0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
    float4 l1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
    float tot_l0 = (l0.x + l0.y) + (l0.z + l0.w);
    float tot_l1 = (l1.x + l1.y) + (l1.z + l1.w);
    if constexpr (OUT_MX8) {
        da64_store_o_mx8<16u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    } else {
        da64_store_o<16u>(
            a, rp, o, st.row, st.h0, gh0, g, t, sw, st.sp, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
    }
}

#else

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs&, const DaRopeArgs&, DaMx8Smem64&) {}
template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs&, const DaRopeArgs&, DaMx8Smem64W16&) {}

#endif

}  // namespace

#endif
