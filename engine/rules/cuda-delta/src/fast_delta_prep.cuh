// BF16 tensor-core helpers for fast_delta_prep.
#include <tessera/1/core>
#include <tessera/1/mma>
using namespace tessera;
#if defined(TESSERA_CUDA)
namespace {

// Keeps exp(+-tot/2) within FP32 and BF16 normal range.
constexpr float KDA_EXP_MIN = -140.0f;

TESSERA_FN float delta_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }
TESSERA_FN u16 delta_f2mma(float v) { return mma::f32_to_bf16(v); }
TESSERA_FN float delta_mma2f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }
TESSERA_FN u32 delta_pack_bf16(float a, float b) { return mma::f32x2_to_bf16x2(a, b); }
TESSERA_FN u32 delta_u32(const u16* p) { return *reinterpret_cast<const u32*>(p); }
TESSERA_FN void delta_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}
TESSERA_FN void delta_store_pair(u32* dst32, u32 r, u32 c0, u32 c_len, u32 lim, float v0, float v1) {
    u32 pack = 0u;
    if (r < c_len && c0 < lim) pack = delta_pack_bf16(v0, (c0 + 1u < lim) ? v1 : 0.0f);
    dst32[r * 64u + ((c0 ^ ((r & 7u) << 3u)) >> 1u)] = pack;
}
TESSERA_FN void delta_unpack_u2(uint2 v, float out[4]) {
    out[0] = __uint_as_float(v.x << 16u); out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16u); out[3] = __uint_as_float(v.y & 0xFFFF0000u);
}
TESSERA_FN u32 delta_sw_k(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }
TESSERA_FN u32 delta_sw32(u32 row, u32 col) { return col ^ (((row >> 1u) & 3u) << 3u); }
#if defined(FAST_DELTA_PREP_STREAM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN u64 delta_pol_evict() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
TESSERA_FN uint2 delta_ld_stream(const uint2* p, u64 pol) {
    uint2 o;
    asm("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(o.x), "=r"(o.y) : "l"(p), "l"(pol));
    return o;
}
TESSERA_FN uint4 delta_ld_stream4(const uint4* p, u64 pol) {
    uint4 o;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w) : "l"(p), "l"(pol));
    return o;
}
#else
TESSERA_FN u64 delta_pol_evict() { return 0ull; }
TESSERA_FN uint2 delta_ld_stream(const uint2* p, u64) { return __ldg(p); }
TESSERA_FN uint4 delta_ld_stream4(const uint4* p, u64) { return __ldg(p); }
#endif

template <bool KDA, bool IS_A>
TESSERA_FN void delta_emit_pa_tile(
    const float acc[4], const float* s_cs, const float s_rate[32],
    u16 s_p[32][32], float s_A[31][32], u32 m0, u32 n0, u32 rg, u32 col, u32 c_len) {
    u32 r0 = m0 + rg, r1 = r0 + 8u, c0 = n0 + col, c1 = c0 + 1u;
    float csr0 = 0.0f, csr1 = 0.0f, csc0 = 0.0f, csc1 = 0.0f;
    if constexpr (!KDA) { csr0 = s_cs[r0]; csr1 = s_cs[r1]; csc0 = s_cs[c0]; csc1 = s_cs[c1]; }
    float br0 = IS_A ? s_rate[r0] : 0.0f, br1 = IS_A ? s_rate[r1] : 0.0f;
    auto emit = [&](u32 r, u32 c, float csr, float csc, float br, float v) {
        if constexpr (!IS_A) {
            bool ok = (r < c_len) && (c <= r);
            if constexpr (KDA) s_p[r][c] = ok ? delta_f2mma(v) : u16(0u);
            else s_p[r][c] = ok ? delta_f2mma(v * __expf(csr - csc)) : u16(0u);
        } else if (r > 0u) {
            bool ok = (r < c_len) && (c < r);
            if constexpr (KDA) s_A[r - 1u][c] = ok ? (br * v) : 0.0f;
            else s_A[r - 1u][c] = ok ? (br * v * __expf(csr - csc)) : 0.0f;
        }
    };
    emit(r0, c0, csr0, csc0, br0, acc[0]);
    emit(r0, c1, csr0, csc1, br0, acc[1]);
    emit(r1, c0, csr1, csc0, br1, acc[2]);
    emit(r1, c1, csr1, csc1, br1, acc[3]);
}

TESSERA_FN void delta_ld_a16(const u16 s[32][128], u32 r0, u32 k0, u32 k8, u32 a[4]) {
    u32 r1 = r0 + 8u;
    a[0] = delta_u32(&s[r0][delta_sw_k(r0, k0)]);
    a[1] = delta_u32(&s[r1][delta_sw_k(r1, k0)]);
    a[2] = delta_u32(&s[r0][delta_sw_k(r0, k8)]);
    a[3] = delta_u32(&s[r1][delta_sw_k(r1, k8)]);
}

TESSERA_FN void delta_ld_b8(const u16 s[32][128], u32 rn, u32 k0, u32 k8, u32 b[2]) {
    b[0] = delta_u32(&s[rn][delta_sw_k(rn, k0)]);
    b[1] = delta_u32(&s[rn][delta_sw_k(rn, k8)]);
}

template <bool KDA, u32 M0, u32 N0, u32 N1, bool FIRST_A>
TESSERA_FN void delta_pa_pair(
    const u16 s_q[32][128], const u16 s_ka[32][128], const u16 s_kb[32][128],
    const float* s_cs, const float s_rate[32],
    u16 s_p[32][32], float s_A[31][32], u32 rg, u32 col, u32 c_len) {
    float acc0[4] = {0.0f}, acc1[4] = {0.0f}, acc2[4] = {0.0f};
    #pragma unroll 2
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 k0 = (ks << 4u) + col, k8 = k0 + 8u, qa[4], ka[4], kb0[2], kb1[2];
        delta_ld_a16(s_q, M0 + rg, k0, k8, qa);
        delta_ld_a16(s_ka, M0 + rg, k0, k8, ka);
        delta_ld_b8(s_kb, N0 + rg, k0, k8, kb0);
        delta_ld_b8(s_kb, N1 + rg, k0, k8, kb1);
        delta_mma_bf16(acc0, FIRST_A ? ka : qa, kb0);
        delta_mma_bf16(acc1, FIRST_A ? qa : ka, FIRST_A ? kb1 : kb0);
        delta_mma_bf16(acc2, FIRST_A ? ka : qa, kb1);
    }
    delta_emit_pa_tile<KDA, FIRST_A>(acc0, s_cs, s_rate, s_p, s_A, M0, N0, rg, col, c_len);
    delta_emit_pa_tile<KDA, !FIRST_A>(acc1, s_cs, s_rate, s_p, s_A, M0, FIRST_A ? N1 : N0, rg, col, c_len);
    delta_emit_pa_tile<KDA, FIRST_A>(acc2, s_cs, s_rate, s_p, s_A, M0, N1, rg, col, c_len);
}

template <bool KDA>
TESSERA_FN void delta_prep_tc_pa(
    const u16 s_q[32][128], const u16 s_ka[32][128], const u16 s_kb[32][128],
    const float* s_cs, const float s_rate[32],
    u16 s_p[32][32], float s_A[31][32], u32 warp, u32 lane, u32 c_len) {
    u32 rg = lane >> 2u, col = (lane & 3u) << 1u;
    // All 4 warps compute 3 lower-triangular tiles each.
    if (warp == 0u) {
        delta_pa_pair<KDA, 0u, 0u, 8u, false>(s_q, s_ka, s_kb, s_cs, s_rate, s_p, s_A, rg, col, c_len);
    } else if (warp == 1u) {
        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 c0 = 16u + (ni << 3u) + col, r0 = rg, r1 = rg + 8u;
            s_p[r0][c0] = 0u; s_p[r0][c0 + 1u] = 0u;
            s_p[r1][c0] = 0u; s_p[r1][c0 + 1u] = 0u;
            if (r0 > 0u) { s_A[r0 - 1u][c0] = 0.0f; s_A[r0 - 1u][c0 + 1u] = 0.0f; }
            s_A[r1 - 1u][c0] = 0.0f; s_A[r1 - 1u][c0 + 1u] = 0.0f;
        }
        float acc0[4] = {0.0f}, acc1[4] = {0.0f}, acc2[4] = {0.0f};
        #pragma unroll 2
        for (u32 ks = 0u; ks < 8u; ks++) {
            u32 k0 = (ks << 4u) + col, k8 = k0 + 8u, ka0[4], qa1[4], ka1[4], kb0[2], kb1[2];
            delta_ld_a16(s_ka, rg, k0, k8, ka0);
            delta_ld_b8(s_kb, 8u + rg, k0, k8, kb1);
            delta_mma_bf16(acc0, ka0, kb1);
            delta_ld_a16(s_q, 16u + rg, k0, k8, qa1);
            delta_ld_a16(s_ka, 16u + rg, k0, k8, ka1);
            delta_ld_b8(s_kb, rg, k0, k8, kb0);
            delta_mma_bf16(acc1, qa1, kb0);
            delta_mma_bf16(acc2, ka1, kb0);
        }
        delta_emit_pa_tile<KDA, true>(acc0, s_cs, s_rate, s_p, s_A, 0u, 8u, rg, col, c_len);
        delta_emit_pa_tile<KDA, false>(acc1, s_cs, s_rate, s_p, s_A, 16u, 0u, rg, col, c_len);
        delta_emit_pa_tile<KDA, true>(acc2, s_cs, s_rate, s_p, s_A, 16u, 0u, rg, col, c_len);
    } else if (warp == 2u) {
        delta_pa_pair<KDA, 16u, 8u, 16u, false>(s_q, s_ka, s_kb, s_cs, s_rate, s_p, s_A, rg, col, c_len);
    } else {
        delta_pa_pair<KDA, 16u, 16u, 24u, true>(s_q, s_ka, s_kb, s_cs, s_rate, s_p, s_A, rg, col, c_len);
    }
}

template <bool SWIZZLE_OUT>
TESSERA_FN void delta_tri_tc(
    const u16 s_t16[32][32], const u16 s_gt[128][32], u16 s_out[32][128], u16* dst,
    u32 c_len, u32 lim, u32 tid, u32 warp, u32 lane) {
    u32 rg = lane >> 2u, col = (lane & 3u) << 1u, n_base = warp << 5u;
    u32* sm32 = reinterpret_cast<u32*>(s_out);
    #pragma unroll
    for (u32 mh = 0u; mh < 2u; mh++) {
        u32 r0 = (mh << 4u) + rg, r1 = r0 + 8u;
        float acc[4][4] = {{0.0f}};
        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) if (ks <= mh) {
            u32 k0 = (ks << 4u) + col, k8 = k0 + 8u;
            u32 a[4] = {
                delta_u32(&s_t16[r0][delta_sw32(r0, k0)]), delta_u32(&s_t16[r1][delta_sw32(r1, k0)]),
                delta_u32(&s_t16[r0][delta_sw32(r0, k8)]), delta_u32(&s_t16[r1][delta_sw32(r1, k8)])
            };
            #pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 rn = n_base + (ni << 3u) + rg;
                u32 b[2] = {
                    delta_u32(&s_gt[rn][delta_sw32(rn, k0)]),
                    delta_u32(&s_gt[rn][delta_sw32(rn, k8)])
                };
                delta_mma_bf16(acc[ni], a, b);
            }
        }
        #pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 nc = n_base + (ni << 3u) + col;
            delta_store_pair(sm32, r0, nc, c_len, lim, acc[ni][0], acc[ni][1]);
            delta_store_pair(sm32, r1, nc, c_len, lim, acc[ni][2], acc[ni][3]);
        }
    }
    prim::block_sync();
    const uint4* in = reinterpret_cast<const uint4*>(s_out);
    uint4* out = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 q = tid + i * 128u;
        if constexpr (SWIZZLE_OUT) {
            out[q] = in[q];
        } else {
            u32 tile = q >> 7u, rem = q & 127u, row = rem >> 2u, c8 = (tile << 2u) | (rem & 3u);
            out[q] = in[(row << 4u) | (c8 ^ (row & 7u))];
        }
    }
}

TESSERA_FN uint4 delta_pack8(const float v[8]) {
    return make_uint4(
        delta_pack_bf16(v[0], v[1]), delta_pack_bf16(v[2], v[3]),
        delta_pack_bf16(v[4], v[5]), delta_pack_bf16(v[6], v[7]));
}
TESSERA_FN void delta_unpack8(uint4 v, float out[8]) {
    out[0] = __uint_as_float(v.x << 16u); out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16u); out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float(v.z << 16u); out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float(v.w << 16u); out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

TESSERA_FN void delta_kda_stage(
    const void* q, const void* k, const uint4 d_raw[4],
    const float lp[8], const float tot[8],
    u16 s_qp[32][128], u16 s_kp[32][128], u16 s_kmo[32][128],
    u16* dst_QG, float* dst_glast,
    u32 r0, u32 c_len, u32 kv_heads, u32 kh, u32 hw, u32 hl, u64 pol) {
    u32 t_base = hw << 2u, c8 = hl << 3u;
    float mid[8], em[8], cs[8];
    #pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        mid[e] = 0.5f * tot[e];
        em[e] = __expf(mid[e]);
        cs[e] = lp[e];
    }
    #pragma unroll
    for (u32 dt = 0u; dt < 4u; dt++) {
        u32 t = t_base + dt, sw = delta_sw_k(t, c8);
        uint4* qg_dst = reinterpret_cast<uint4*>(dst_QG + t * 128u + sw);
        if (t < c_len) {
            u64 qk_base = u64((r0 + t) * kv_heads + kh) * 128ull + c8;
            float df[8], qf[8], kf[8], qpo[8], kpo[8], kmo[8], qgo[8];
            delta_unpack8(d_raw[dt], df);
            delta_unpack8(delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(q) + qk_base), pol), qf);
            delta_unpack8(delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(k) + qk_base), pol), kf);
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                cs[e] += df[e];
                float dx = cs[e] - mid[e];
                float ef = __expf(dx), ei;
#if defined(__CUDA_ARCH__)
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(ei) : "f"(ef));
#else
                ei = __expf(-dx);
#endif
                qpo[e] = qf[e] * ef; kpo[e] = kf[e] * ef;
                kmo[e] = kf[e] * ei; qgo[e] = qpo[e] * em[e];
            }
            *reinterpret_cast<uint4*>(&s_qp[t][sw]) = delta_pack8(qpo);
            *reinterpret_cast<uint4*>(&s_kp[t][sw]) = delta_pack8(kpo);
            *reinterpret_cast<uint4*>(&s_kmo[t][sw]) = delta_pack8(kmo);
            *qg_dst = delta_pack8(qgo);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_qp[t][sw]) = z; *reinterpret_cast<uint4*>(&s_kp[t][sw]) = z;
            *reinterpret_cast<uint4*>(&s_kmo[t][sw]) = z; *qg_dst = z;
        }
    }
    if (hw == 7u) {
        *reinterpret_cast<float4*>(dst_glast + c8) = make_float4(em[0] * em[0], em[1] * em[1], em[2] * em[2], em[3] * em[3]);
        *reinterpret_cast<float4*>(dst_glast + c8 + 4u) = make_float4(em[4] * em[4], em[5] * em[5], em[6] * em[6], em[7] * em[7]);
    }
}
TESSERA_FN void delta_pack_kupd_kbg_kda(
    const u16 s_kmo[32][128], const u16 s_kp[32][128], const float s_rate[32],
    float exp_half, u32 tid, u32 c_len, u32 p_off, u32 kupd_p[16], u32 kbg_p[16]) {
    auto eval = [&](u32 t, float& h, float& g) {
        if (t >= c_len) { h = 0.0f; g = 0.0f; return; }
        u32 sw = delta_sw_k(t, tid);
        h = delta_bf162f(s_kmo[t][sw]) * exp_half;
        g = delta_bf162f(s_kp[t][sw]) * exp_half * s_rate[t];
    };
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        u32 p = (i + p_off) & 15u;
        float h0, h1, g0, g1;
        eval(p * 2u, h0, g0); eval(p * 2u + 1u, h1, g1);
        kupd_p[i] = delta_pack_bf16(h0, h1);
        kbg_p[i] = delta_pack_bf16(g0, g1);
    }
}
TESSERA_FN void delta_pack_kupd_kbg_gen(
    const u16 s_k[32][128], const float s_g[32][128], const float s_sc[32], const float s_rate[32],
    bool sc_tc, u32 decay_step, u32 key_width, u32 tid, u32 c_len, u32 kupd_p[16], u32 kbg_p[16]) {
    auto step_kupd = [&](u32 t, float& suf) -> u16 {
        if (t >= c_len) return 0u;
        float kt = (tid < key_width) ? delta_bf162f(s_k[t][sc_tc ? delta_sw_k(t, tid) : tid]) : 0.0f;
        u16 out = delta_f2mma(kt * suf);
        if (t > 0u) suf *= (decay_step == 0u) ? s_sc[t] : s_g[t][tid];
        return out;
    };
    auto step_kbg = [&](u32 t, float& pre) -> u16 {
        if (t >= c_len || tid >= key_width) return 0u;
        pre *= (decay_step == 0u) ? s_sc[t] : s_g[t][tid];
        return delta_f2mma(delta_bf162f(s_k[t][sc_tc ? delta_sw_k(t, tid) : tid]) * pre * s_rate[t]);
    };
    float suf = 1.0f, pre = 1.0f;
    #pragma unroll
    for (int p = 15; p >= 0; p--) {
        u16 h1 = step_kupd(u32(p) * 2u + 1u, suf), h0 = step_kupd(u32(p) * 2u, suf);
        kupd_p[p] = u32(h0) | (u32(h1) << 16u);
    }
    #pragma unroll
    for (u32 p = 0u; p < 16u; p++) {
        u16 g0 = step_kbg(p * 2u, pre), g1 = step_kbg(p * 2u + 1u, pre);
        kbg_p[p] = u32(g0) | (u32(g1) << 16u);
    }
}

}  // namespace
#endif
