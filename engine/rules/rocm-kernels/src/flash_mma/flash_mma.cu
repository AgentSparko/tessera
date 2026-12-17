// RDNA 3/3.5/4 Wave32 BF16 WMMA whole-sequence attention.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_HIP)

using namespace tessera;

namespace {

#ifndef RFLASH_D
#define RFLASH_D 128
#endif
#ifndef RFLASH_T128
#define RFLASH_T128 128u
#endif
#ifndef RFLASH_T256
#define RFLASH_T256 256u
#endif
#ifndef RFLASH_T512
#define RFLASH_T512 512u
#endif
#ifndef RFLASH_D256_BK
#define RFLASH_D256_BK 32u
#endif
#ifndef RFLASH_D512_BK
#define RFLASH_D512_BK 32u
#endif
#if defined(RFLASH_WAVES) && RFLASH_WAVES > 0
#define RFLASH_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(RFLASH_WAVES, 16)))
#else
#define RFLASH_BOUNDS(NT) __launch_bounds__(NT)
#endif

using rf_f32x8 = prim::wmma_f32;
using rf_bf16 = prim::wmma_bf16;
typedef u32 rf_u32x4 __attribute__((ext_vector_type(4)));
typedef u32 rf_u32x8 __attribute__((ext_vector_type(8)));

constexpr float RF_FLOOR = -1e30f;
constexpr float RF_CUT = -1e20f;
constexpr float RF_LOG2E = 1.4426950408889634f;

TESSERA_FN float rf_exp2(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

TESSERA_FN u32 rf_xor16_u32(u32 x) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
    return prim::wave_xor_u32(x, 16u);
#endif
}

TESSERA_FN float rf_xor16_f32(float x) {
    return __uint_as_float(rf_xor16_u32(__float_as_uint(x)));
}

template <u32 D>
TESSERA_FN u32 rf_swiz_d(u32 r, u32 c) {
    constexpr u32 MASK = ((D >> 4u) < 8u ? (D >> 4u) : 8u) - 1u;
    return c ^ ((r & MASK) << 3u);
}

template <u32 BK>
TESSERA_FN u32 rf_swiz_v(u32 d) {
    return (((d >> 1u) ^ (d >> 3u)) & ((BK >> 3u) - 1u)) << 3u;
}

template <u32 R, u32 D>
TESSERA_FN rf_bf16 rf_frag(const u16 (&mat)[R][D], u32 row, u32 ks, u32 lane) {
#if defined(__GFX12__)
    rf_u32x4 v = *reinterpret_cast<const rf_u32x4*>(
        &mat[row][rf_swiz_d<D>(row, ks * 16u + prim::wmma_koff(lane))]);
    return __builtin_bit_cast(rf_bf16, v);
#else
    (void)lane;
    rf_u32x4 lo = *reinterpret_cast<const rf_u32x4*>(&mat[row][rf_swiz_d<D>(row, ks * 16u)]);
    rf_u32x4 hi = *reinterpret_cast<const rf_u32x4*>(&mat[row][rf_swiz_d<D>(row, ks * 16u + 8u)]);
    return __builtin_bit_cast(
        rf_bf16, rf_u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
#endif
}

TESSERA_FN rf_bf16 rf_frag_glb(const u16* row_ptr, u32 ks, bool active, u32 lane) {
    if (!active) return rf_bf16{};
#if defined(__GFX12__)
    rf_u32x4 v = *reinterpret_cast<const rf_u32x4*>(row_ptr + ks * 16u + prim::wmma_koff(lane));
    return __builtin_bit_cast(rf_bf16, v);
#else
    (void)lane;
    rf_u32x4 lo = *reinterpret_cast<const rf_u32x4*>(row_ptr + ks * 16u);
    rf_u32x4 hi = *reinterpret_cast<const rf_u32x4*>(row_ptr + ks * 16u + 8u);
    return __builtin_bit_cast(
        rf_bf16, rf_u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
#endif
}

template <u32 D, u32 BK>
TESSERA_FN void rf_store_vt_pair(u16 (&s_vt)[D][BK], u32 kr_pair, u32 kc, u32 half, u32 sel,
                                 uint4 vp) {
    u32 vals[4] = {vp.x, vp.y, vp.z, vp.w};
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 peer = rf_xor16_u32(vals[i]);
        u32 packed = __builtin_amdgcn_perm(peer, vals[i], sel);
        u32 d = kc + i * 2u + half;
        *reinterpret_cast<u32*>(&s_vt[d][kr_pair ^ rf_swiz_v<BK>(d)]) = packed;
    }
}

template <u32 D, u32 BK>
TESSERA_FN rf_bf16 rf_vf(const u16 (&s_vt)[D][BK], u32 dt, u32 nt, u32 lane) {
    u32 d = dt * 16u + (lane & 15u);
    u32 sw = rf_swiz_v<BK>(d);
#if defined(__GFX12__)
    rf_u32x4 v = *reinterpret_cast<const rf_u32x4*>(
        &s_vt[d][(nt * 16u + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(rf_bf16, v);
#else
    rf_u32x4 lo = *reinterpret_cast<const rf_u32x4*>(&s_vt[d][(nt * 16u) ^ sw]);
    rf_u32x4 hi = *reinterpret_cast<const rf_u32x4*>(&s_vt[d][(nt * 16u + 8u) ^ sw]);
    return __builtin_bit_cast(
        rf_bf16, rf_u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
#endif
}

TESSERA_FN rf_bf16 rf_prob_frag(rf_f32x8 sv, float m_safe, u32 sel0, u32 sel1, float& rsum) {
    float p0 = (sv[0] > RF_CUT) ? rf_exp2(sv[0] - m_safe) : 0.0f;
    float p1 = (sv[1] > RF_CUT) ? rf_exp2(sv[1] - m_safe) : 0.0f;
    float p2 = (sv[2] > RF_CUT) ? rf_exp2(sv[2] - m_safe) : 0.0f;
    float p3 = (sv[3] > RF_CUT) ? rf_exp2(sv[3] - m_safe) : 0.0f;
    float p4 = (sv[4] > RF_CUT) ? rf_exp2(sv[4] - m_safe) : 0.0f;
    float p5 = (sv[5] > RF_CUT) ? rf_exp2(sv[5] - m_safe) : 0.0f;
    float p6 = (sv[6] > RF_CUT) ? rf_exp2(sv[6] - m_safe) : 0.0f;
    float p7 = (sv[7] > RF_CUT) ? rf_exp2(sv[7] - m_safe) : 0.0f;
    rsum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    u32 u0 = prim::to_bf16x2(p0, p1), u1 = prim::to_bf16x2(p2, p3);
    u32 u2 = prim::to_bf16x2(p4, p5), u3 = prim::to_bf16x2(p6, p7);
#if defined(__GFX12__)
    (void)sel0;
    (void)sel1;
    return __builtin_bit_cast(rf_bf16, rf_u32x4{u0, u1, u2, u3});
#else
    u32 q0p = rf_xor16_u32(u0), q1p = rf_xor16_u32(u1);
    u32 q2p = rf_xor16_u32(u2), q3p = rf_xor16_u32(u3);
    rf_u32x8 pw = {
        __builtin_amdgcn_perm(q0p, u0, sel0), __builtin_amdgcn_perm(q0p, u0, sel1),
        __builtin_amdgcn_perm(q1p, u1, sel0), __builtin_amdgcn_perm(q1p, u1, sel1),
        __builtin_amdgcn_perm(q2p, u2, sel0), __builtin_amdgcn_perm(q2p, u2, sel1),
        __builtin_amdgcn_perm(q3p, u3, sel0), __builtin_amdgcn_perm(q3p, u3, sel1),
    };
    return __builtin_bit_cast(rf_bf16, pw);
#endif
}

template <u32 D, u32 BQ, u32 BK, u32 THREADS>
struct RfCtx {
    const u16 *qh, *kh, *vh;
    mma::y_t* oh;
    u64 q_stride, kv_stride;
    u32 q0, live_q, solid_lo, solid_hi, kb_lo, kb_hi;
    u32 past, back, ahead, keys;

    TESSERA_FN u32 lo_of(u32 r) const { u32 p = past + r; return p > back ? p - back : 0u; }
    TESSERA_FN u32 hi_of(u32 r) const {
        if (keys == 0u) return 0u;
        u32 p = past + r;
        return (keys - 1u - min(p, keys - 1u) > ahead) ? (p + ahead + 1u) : keys;
    }

    TESSERA_FN bool init(
        const u16* q, const u16* k, const u16* v, mma::y_t* out, u32 queries, u32 n_keys,
        u32 eff_keys, u32 n_past, u32 heads, u32 kv_heads, u32 n_back, u32 n_ahead, u32 tid) {
        past = n_past;
        back = n_back;
        ahead = n_ahead;
        keys = eff_keys;
        u32 head = blockIdx.y % heads, seq = blockIdx.y / heads;
        u32 kvh = head / (heads / kv_heads);
        q0 = blockIdx.x * BQ;
        q_stride = u64(heads) * D;
        kv_stride = u64(kv_heads) * D;
        qh = q + u64(seq) * queries * q_stride + u64(head) * D;
        kh = k + u64(seq) * n_keys * kv_stride + u64(kvh) * D;
        vh = v + u64(seq) * n_keys * kv_stride + u64(kvh) * D;
        oh = out + u64(seq) * queries * q_stride + u64(head) * D;
        live_q = (q0 < queries) ? min(BQ, queries - q0) : 0u;
        if (live_q == 0u) return false;
        u32 last_row = q0 + live_q - 1u;
        u32 cta_lo = lo_of(q0), cta_hi = hi_of(last_row);
        solid_lo = lo_of(last_row);
        solid_hi = hi_of(q0);
        kb_lo = cta_lo / BK;
        kb_hi = (min(cta_hi, eff_keys) + BK - 1u) / BK;
        if (kb_hi <= kb_lo) {
            mma::y_t* base = oh + u64(q0) * q_stride;
            for (u32 i = tid; i < live_q * D; i += THREADS) {
                mma::store_y(base, u64(i / D) * q_stride + (i % D), 0.f);
            }
            return false;
        }
        return true;
    }

    TESSERA_FN void stage_q(u16 (&s_q)[BQ][D], u32 tid) const {
        constexpr u32 VECS = D / 8u;
        for (u32 idx = tid; idx < BQ * VECS; idx += THREADS) {
            u32 qr = idx / VECS, qc = (idx % VECS) * 8u;
            uint4 p = (qr < live_q)
                          ? *reinterpret_cast<const uint4*>(qh + u64(q0 + qr) * q_stride + qc)
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_q[qr][rf_swiz_d<D>(qr, qc)]) = p;
        }
        prim::lds_barrier();
    }

    TESSERA_FN void stage_k(u16 (&s_k)[BK][D], u32 k0, u32 kt, u32 tid) const {
        constexpr u32 VECS = D / 8u;
        for (u32 idx = tid; idx < BK * VECS; idx += THREADS) {
            u32 kr = idx / VECS, kc = (idx % VECS) * 8u;
            uint4 kp = (kr < kt) ? *reinterpret_cast<const uint4*>(kh + u64(k0 + kr) * kv_stride + kc)
                                 : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_k[kr][rf_swiz_d<D>(kr, kc)]) = kp;
        }
    }

    TESSERA_FN void stage_vt(u16 (&s_vt)[D][BK], u32 k0, u32 kt, u32 tid) const {
        constexpr u32 NWARPS = THREADS / 32u, R_TILES = BK / 8u, C_TILES = D / 32u;
        u32 warp = tid >> 5u, lane = tid & 31u, half = lane >> 4u;
        u32 lane_r = (lane >> 2u) & 3u, lane_c = lane & 3u;
        u32 sel = (half == 0u) ? 0x05040100u : 0x03020706u;
        for (u32 t = warp; t < R_TILES * C_TILES; t += NWARPS) {
            u32 kr_pair = (t / C_TILES) * 8u + lane_r * 2u;
            u32 kr = kr_pair + half;
            u32 kc = (t % C_TILES) * 32u + lane_c * 8u;
            uint4 vp = (kr < kt) ? *reinterpret_cast<const uint4*>(vh + u64(k0 + kr) * kv_stride + kc)
                                 : make_uint4(0u, 0u, 0u, 0u);
            rf_store_vt_pair<D, BK>(s_vt, kr_pair, kc, half, sel, vp);
        }
    }
};

struct RfRowState {
    u32 q_local, my_row, my_from, my_to, sel0, sel1;
    bool active;
    float sl, m_max, l_sum;

    template <u32 D, u32 BQ, u32 BK, u32 THREADS>
    TESSERA_FN void init(
        const RfCtx<D, BQ, BK, THREADS>& ctx, u32 ql, u32 half, float scale, u32 queries) {
        q_local = ql;
        my_row = ctx.q0 + ql;
        active = my_row < queries;
        my_from = active ? ctx.lo_of(my_row) : 0u;
        my_to = active ? ctx.hi_of(my_row) : 0u;
        sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
        sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;
        sl = scale * RF_LOG2E;
        m_max = RF_FLOOR;
        l_sum = 0.0f;
    }

    TESSERA_FN float step_max(float rm, float& m_safe) {
        rm = fmaxf(rm, rf_xor16_f32(rm));
        float m_new = fmaxf(m_max, rm);
        m_safe = (m_new > RF_CUT) ? m_new : 0.0f;
        float alpha = (m_max > RF_CUT) ? rf_exp2(m_max - m_safe) : 0.0f;
        m_max = m_new;
        return alpha;
    }

    TESSERA_FN void step_sum(float alpha, float rsum) {
        rsum += rf_xor16_f32(rsum);
        l_sum = fmaf(l_sum, alpha, rsum);
    }
};

template <u32 N>
TESSERA_FN void rf_zero(rf_f32x8 arr[N]) {
#pragma unroll
    for (u32 i = 0u; i < N; i++) arr[i] = (rf_f32x8){0, 0, 0, 0, 0, 0, 0, 0};
}

template <u32 D, u32 BK, u32 DT>
TESSERA_FN void rf_accum_v(
    rf_f32x8 o_acc[DT], float alpha, bool do_scale, const u16 (&s_vt)[D][BK],
    u32 dt_base, u32 nt, u32 lane, rf_bf16 pf) {
    if (do_scale) {
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
        }
    }
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
        o_acc[dt] = prim::mma_bf16(o_acc[dt], rf_vf<D, BK>(s_vt, dt_base + dt, nt, lane), pf);
        if ((dt & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
    }
}

template <u32 DT>
TESSERA_FN void rf_store_out(
    mma::y_t* op, const rf_f32x8 o_acc[DT], float l_sum, u32 half) {
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            mma::store_y(op, u64(dt * 16u + prim::wmma_row(half, e)), o_acc[dt][e] * inv);
        }
    }
}

template <u32 D, u32 BK>
struct RfSmem {
    u16 s_q[64u][D];
    u16 s_k[BK][D];
    u16 s_vt[D][BK];
};

template <u32 D, u32 BK, u32 RG_CNT, u32 DW_CNT>
struct RfSplitSmem {
    union {
        u16 s_k[BK][D];
        float sc[RG_CNT][DW_CNT][BK / 16u][16u][16u];
    } ks;
    u16 s_vt[D][BK];
};

template <u32 BQ, u32 BK, u32 D, u32 NT_K, u32 KS_CNT, bool NO_UNROLL>
TESSERA_FN void rf_qk_mma(rf_f32x8 (&acc)[NT_K], const u16 (&s_q)[BQ][D], const u16 (&s_k)[BK][D],
                          u32 q_local, u32 col16, u32 ks0, u32 lane) {
    rf_zero<NT_K>(acc);
    auto step = [&](u32 ks) {
        u32 k_slice = ks0 + ks;
        rf_bf16 qf = rf_frag<BQ, D>(s_q, q_local, k_slice, lane);
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
            rf_bf16 kf = rf_frag<BK, D>(s_k, nt * 16u + col16, k_slice, lane);
            acc[nt] = prim::mma_bf16(acc[nt], kf, qf);
        }
    };
    if constexpr (NO_UNROLL) {
#pragma clang loop unroll(disable)
        for (u32 ks = 0u; ks < KS_CNT; ks++) step(ks);
    } else {
        for (u32 ks = 0u; ks < KS_CNT; ks++) step(ks);
    }
}

#if defined(RFLASH_LISTED) && RFLASH_LISTED
template <u32 THREADS>
TESSERA_FN bool rf_listed_prefix(
    u32* sm_pref, const u32* ids, u32 seq, u32 queries, u32 keys, u32 picks, u32 q0, u32 live_q,
    u32 tid, u32& prefix_out) {
    u32 cap = min(picks, keys);
    if (tid == 0u) {
        sm_pref[0] = cap;
        sm_pref[1] = 1u;
    }
    prim::lds_barrier();
    const u32* row0 = ids + (u64(seq) * queries + q0) * picks;
    for (u32 p = tid; p < cap; p += THREADS) {
        if (row0[p] != p) atomicMin(&sm_pref[0], p);
    }
    prim::lds_barrier();
    u32 pref = sm_pref[0];
    u64 total = u64(live_q) * picks;
    for (u64 idx = tid; idx < total; idx += THREADS) {
        u32 qr = static_cast<u32>(idx / picks);
        u32 p = static_cast<u32>(idx - u64(qr) * picks);
        u32 val = ids[(u64(seq) * queries + q0 + qr) * picks + p];
        if ((p < pref) ? (val != p) : (val < keys)) sm_pref[1] = 0u;
    }
    prim::lds_barrier();
    prefix_out = pref;
    bool ok = sm_pref[1] != 0u;
    prim::lds_barrier();
    return ok;
}

template <u32 D, u32 BQ, u32 THREADS>
TESSERA_FN void rf_listed_fallback(
    const u16* q, const u16* k, const u16* v, const u32* ids, mma::y_t* out, float scale,
    u32 queries, u32 keys, u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead, u32 picks,
    u32 tid) {
    constexpr u32 NWARPS = THREADS / 32u, PER = D / 32u;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 head = blockIdx.y % heads, seq = blockIdx.y / heads;
    u32 kvh = head / (heads / kv_heads);
    u32 q0 = blockIdx.x * BQ;
    u32 live_q = (q0 < queries) ? min(BQ, queries - q0) : 0u;
    u64 q_stride = u64(heads) * D, kv_stride = u64(kv_heads) * D;
    const u16* qh = q + u64(seq) * queries * q_stride + u64(head) * D;
    const u16* kh = k + u64(seq) * keys * kv_stride + u64(kvh) * D;
    const u16* vh = v + u64(seq) * keys * kv_stride + u64(kvh) * D;
    mma::y_t* oh = out + u64(seq) * queries * q_stride + u64(head) * D;
    for (u32 qr = warp; qr < live_q; qr += NWARPS) {
        u32 row = q0 + qr;
        u32 pos = past + row;
        u32 from = (pos > back) ? (pos - back) : 0u;
        u32 to = (keys > 0u && keys - 1u - min(pos, keys - 1u) > ahead) ? (pos + ahead + 1u) : keys;
        const u16* qp = qh + u64(row) * q_stride;
        float qv[PER], ov[PER];
#pragma unroll
        for (u32 c = 0u; c < PER; c++) {
            qv[c] = prim::from_bf16(qp[c * 32u + lane]);
            ov[c] = 0.0f;
        }
        const u32* id_row = ids + (u64(seq) * queries + row) * picks;
        float m_max = RF_FLOOR, l_sum = 0.0f;
        for (u32 p = 0u; p < picks; p++) {
            u32 j = id_row[p];
            if (j >= keys || j < from || j >= to) continue;
            const u16* kp = kh + u64(j) * kv_stride;
            float dot = 0.0f;
#pragma unroll
            for (u32 c = 0u; c < PER; c++) dot = fmaf(qv[c], prim::from_bf16(kp[c * 32u + lane]), dot);
#pragma unroll
            for (u32 off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, static_cast<int>(off));
            float s = dot * scale;
            float m_new = fmaxf(m_max, s);
            float alpha = (m_max > RF_CUT) ? expf(m_max - m_new) : 0.0f;
            float w = expf(s - m_new);
            m_max = m_new;
            l_sum = fmaf(l_sum, alpha, w);
            const u16* vp = vh + u64(j) * kv_stride;
#pragma unroll
            for (u32 c = 0u; c < PER; c++) {
                ov[c] = fmaf(ov[c], alpha, w * prim::from_bf16(vp[c * 32u + lane]));
            }
        }
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        mma::y_t* op = oh + u64(row) * q_stride;
#pragma unroll
        for (u32 c = 0u; c < PER; c++) mma::store_y(op, u64(c * 32u + lane), ov[c] * inv);
    }
}
#endif

template <u32 D, typename Smem>
TESSERA_FN void rf_run_mma(
    Smem& sm, const u16* q, const u16* k, const u16* v, mma::y_t* out, float scale, u32 queries,
    u32 keys, u32 eff_keys, u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead) {
    constexpr u32 BQ = 64u;
    constexpr u32 BK = (D == 512u) ? RFLASH_D512_BK : ((D == 256u) ? RFLASH_D256_BK : 32u);
    constexpr u32 NT_K = BK / 16u;
    constexpr u32 DT = (D < 256u) ? (D / 16u) : 8u;
    constexpr u32 DW_CNT = (D < 256u) ? 1u : (D / 128u);
    constexpr u32 THREADS = (D == 512u) ? 512u : ((D == 256u) ? 256u : 128u);
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const u32 col16 = lane & 15u, half = lane >> 4u;
    const u32 rg = warp / DW_CNT, dw = warp % DW_CNT;

    RfCtx<D, BQ, BK, THREADS> ctx;
    if (!ctx.init(q, k, v, out, queries, keys, eff_keys, past, heads, kv_heads, back, ahead, tid)) {
        return;
    }
    if constexpr (D < 256u) ctx.stage_q(sm.s_q, tid);

    RfRowState st;
    st.init(ctx, rg * 16u + col16, half, scale, queries);
    const u16* q_row = ctx.qh + u64(st.my_row) * ctx.q_stride;
    rf_f32x8 o_acc[DT];
    rf_zero<DT>(o_acc);

    for (u32 kb = ctx.kb_lo; kb < ctx.kb_hi; kb++) {
        const u32 k0 = kb * BK, kt = (k0 < eff_keys) ? min(BK, eff_keys - k0) : 0u;
        if constexpr (D < 256u) ctx.stage_k(sm.s_k, k0, kt, tid);
        else ctx.stage_k(sm.ks.s_k, k0, kt, tid);
        ctx.stage_vt(sm.s_vt, k0, kt, tid);
        prim::lds_barrier();

        rf_f32x8 sv[NT_K];
        if constexpr (D < 256u) {
            rf_qk_mma<BQ, BK, D, NT_K, D / 16u, false>(sv, sm.s_q, sm.s_k, st.q_local, col16, 0u,
                                                       lane);
        } else {
            rf_f32x8 part[NT_K];
            rf_zero<NT_K>(part);
#pragma clang loop unroll(disable)
            for (u32 ks = 0u; ks < DT; ks++) {
                u32 k_sl = dw * DT + ks;
                rf_bf16 qf = rf_frag_glb(q_row, k_sl, st.active, lane);
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    rf_bf16 kf = rf_frag<BK, D>(sm.ks.s_k, nt * 16u + col16, k_sl, lane);
                    part[nt] = prim::mma_bf16(part[nt], kf, qf);
                }
            }
            prim::lds_barrier();
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    sm.ks.sc[rg][dw][nt][prim::wmma_row(half, e)][col16] = part[nt][e];
                }
            }
            prim::lds_barrier();
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 r = prim::wmma_row(half, e);
                    float v_sum = 0.0f;
#pragma unroll
                    for (u32 dwi = 0u; dwi < DW_CNT; dwi++) v_sum += sm.ks.sc[rg][dwi][nt][r][col16];
                    sv[nt][e] = v_sum;
                }
            }
        }

        const bool masked = (k0 < ctx.solid_lo) || (k0 + BK > ctx.solid_hi) || !st.active;
        float rm = RF_FLOOR;
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                float s = sv[nt][e] * st.sl;
                if (masked) {
                    u32 kp = k0 + nt * 16u + prim::wmma_row(half, e);
                    if (!st.active || kp < st.my_from || kp >= st.my_to) s = RF_FLOOR;
                }
                sv[nt][e] = s;
                rm = fmaxf(rm, s);
            }
        }
        float m_safe = 0.0f;
        const float alpha = st.step_max(rm, m_safe);
        float rsum = 0.0f;
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
            rf_bf16 pf = rf_prob_frag(sv[nt], m_safe, st.sel0, st.sel1, rsum);
            rf_accum_v<D, BK, DT>(o_acc, alpha, nt == 0u, sm.s_vt, dw * DT, nt, lane, pf);
        }
        st.step_sum(alpha, rsum);
        if (kb + 1u < ctx.kb_hi) prim::lds_barrier();
    }
    if (st.active) {
        rf_store_out<DT>(
            ctx.oh + u64(st.my_row) * ctx.q_stride + u64(dw) * 128u, o_acc, st.l_sum, half);
    }
}

}  // namespace

#if RFLASH_D == 512
#define RFLASH_THREADS RFLASH_T512
using rf_smem_t = RfSplitSmem<512u, RFLASH_D512_BK, 4u, 4u>;
#elif RFLASH_D == 256
#define RFLASH_THREADS RFLASH_T256
using rf_smem_t = RfSplitSmem<256u, RFLASH_D256_BK, 4u, 2u>;
#else
#define RFLASH_THREADS RFLASH_T128
using rf_smem_t = RfSmem<RFLASH_D, 32u>;
#endif

#if defined(RFLASH_LISTED) && RFLASH_LISTED
// BF16 WMMA listed-key attention with contiguous-prefix fast path.
extern "C" __global__ RFLASH_BOUNDS(RFLASH_THREADS) void tessera_rocm_flash_mma_listed(
    const u16* q, const u16* k, const u16* v, const u32* ids, mma::y_t* out, float scale,
    u32 queries, u32 keys, u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead, u32 picks) {
    constexpr u32 D = RFLASH_D, BQ = 64u;
    constexpr u32 THREADS = (D == 512u) ? 512u : ((D == 256u) ? 256u : 128u);
    alignas(16) __shared__ rf_smem_t sm;
    u32 tid = threadIdx.x, seq = blockIdx.y / heads, q0 = blockIdx.x * BQ;
    u32 live_q = (q0 < queries) ? min(BQ, queries - q0) : 0u;
    if (live_q == 0u) return;
    u32 eff_keys = 0u;
    if (rf_listed_prefix<THREADS>(reinterpret_cast<u32*>(&sm), ids, seq, queries, keys, picks, q0,
                                  live_q, tid, eff_keys)) {
        rf_run_mma<D>(sm, q, k, v, out, scale, queries, keys, eff_keys, past, heads, kv_heads, back,
                      ahead);
    } else {
        rf_listed_fallback<D, BQ, THREADS>(q, k, v, ids, out, scale, queries, keys, past, heads,
                                           kv_heads, back, ahead, picks, tid);
    }
}
#else
// BF16 WMMA whole-sequence attention for D=64..512.
extern "C" __global__ RFLASH_BOUNDS(RFLASH_THREADS) void tessera_rocm_flash_mma(
    const u16* q, const u16* k, const u16* v, mma::y_t* out, float scale, u32 queries, u32 keys,
    u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead) {
    alignas(16) __shared__ rf_smem_t sm;
    rf_run_mma<RFLASH_D>(sm, q, k, v, out, scale, queries, keys, keys, past, heads, kv_heads, back,
                         ahead);
}
#endif

#endif
