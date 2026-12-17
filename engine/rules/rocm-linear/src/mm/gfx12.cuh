// RDNA 4 BK=64 MXFP8 and INT4/Q4_0 WMMA GEMM helpers.

#if defined(TESSERA_HIP)

namespace {

template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void fetch_x_fast(const float* __restrict__ x, float4 rx[BM / (NT / (BK / 4u))], u32 r0,
                             u32 kb, u32 m, u32 k, u32 tid, bool full_m) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
    if (full_m && kb + BK <= k) {
        const float* xp = x + u64(r0 + tr) * k + kb + tc;
#pragma unroll
        for (u32 s = 0u; s < BM / RSTEP; s++) {
            rx[s] = *reinterpret_cast<const float4*>(xp + u64(s * RSTEP) * k);
        }
    } else {
#pragma unroll
        for (u32 s = 0u; s < BM / RSTEP; s++) {
            u32 row = r0 + s * RSTEP + tr, ck = kb + tc;
            rx[s] = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
TESSERA_FN uint2 i8x4_to_f16x4(u32 p, _Float16 h) {
    f16x2 s2 = {h, h};
    f16x2 a = f16x2{_Float16(static_cast<signed char>(p & 0xFFu)), _Float16(static_cast<signed char>((p >> 8u) & 0xFFu))} * s2;
    f16x2 b = f16x2{_Float16(static_cast<signed char>((p >> 16u) & 0xFFu)), _Float16(static_cast<signed char>(p >> 24u))} * s2;
    return make_uint2(__builtin_bit_cast(u32, a), __builtin_bit_cast(u32, b));
}
// KIND: 0=int4, 1=q4_0, 2=fp4, 3=fast, 4=fp2.
template <u32 KIND>
TESSERA_FN void fetch_blk_one(const u8* __restrict__ w, u32 col, u32 g, u32 ng, uint4& rw_q, u16& rw_sc) {
    constexpr u32 BLK = (KIND == 4u) ? 10u : (KIND == 3u ? 17u : 18u);
    const u8* bp = w + (u64(col) * ng + g) * BLK;
    if constexpr (KIND <= 1u) { rw_sc = *reinterpret_cast<const u16*>(bp); __builtin_memcpy(&rw_q, bp + 2u, 16u); }
    else if constexpr (KIND == 4u) {
        u32 q0, q1; __builtin_memcpy(&q0, bp, 4u); __builtin_memcpy(&q1, bp + 4u, 4u);
        rw_q = make_uint4(q0, q1, 0u, 0u); rw_sc = u16(bp[8u]) | (u16(bp[9u]) << 8u);
    } else {
        __builtin_memcpy(&rw_q, bp, 16u);
        rw_sc = (KIND == 2u) ? (u16(bp[16u]) | (u16(bp[17u]) << 8u)) : u16(bp[16u]);
    }
}
template <u32 KIND>
TESSERA_FN void unpack_int4_lds(uint4 rw_q, u16 rw_sc, _Float16* row_dst, u32 k0, u32 rsw) {
    auto st4 = [&](u32 o, u32 a, u32 b, u32 c, u32 d) {
        *reinterpret_cast<uint4*>(&row_dst[(k0 + o) ^ rsw]) = make_uint4(a, b, c, d);
    };
    u32 ws[4] = {rw_q.x, rw_q.y, rw_q.z, rw_q.w};
    if constexpr (KIND >= 2u) {
        _Float16 h0 = _Float16(rocm_ue4m3(rw_sc & 0xFFu));
        _Float16 h1 = (KIND == 3u) ? h0 : _Float16(rocm_ue4m3(rw_sc >> 8u));
        uint2 lo[4], hi[4];
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if constexpr (KIND == 4u) {
                lo[q] = i8x4_to_f16x4(rocmfp2_unpack4_i8((rw_q.x >> (q * 8u)) & 0xFFu), h0);
                hi[q] = i8x4_to_f16x4(rocmfp2_unpack4_i8((rw_q.y >> (q * 8u)) & 0xFFu), h1);
            } else {
                uint2 lh = rocmfp4_unpack8_i8(ws[q]);
                lo[q] = i8x4_to_f16x4(lh.x, h0); hi[q] = i8x4_to_f16x4(lh.y, h1);
            }
        }
        st4(0u, lo[0].x, lo[0].y, lo[1].x, lo[1].y); st4(8u, lo[2].x, lo[2].y, lo[3].x, lo[3].y);
        st4(16u, hi[0].x, hi[0].y, hi[1].x, hi[1].y); st4(24u, hi[2].x, hi[2].y, hi[3].x, hi[3].y);
        return;
    }
    _Float16 hsc = __builtin_bit_cast(_Float16, rw_sc);
    f16x2 hsc2 = {hsc, hsc}, bias = {_Float16(1032.0f), _Float16(1032.0f)};
    auto sc2 = [&](u32 b) -> u32 { return __builtin_bit_cast(u32, (__builtin_bit_cast(f16x2, b) - bias) * hsc2); };
    u32 lo_p[8], hi_p[8];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4 = ws[q];
        u32 s0 = sc2((w4 & 0x000F000Fu) | 0x64006400u), s1 = sc2(((w4 >> 4u) & 0x000F000Fu) | 0x64006400u);
        u32 s2 = sc2(((w4 >> 8u) & 0x000F000Fu) | 0x64006400u), s3 = sc2(((w4 >> 12u) & 0x000F000Fu) | 0x64006400u);
        if constexpr (KIND == 1u) {
            lo_p[q * 2u] = __builtin_amdgcn_perm(s2, s0, 0x05040100u);
            lo_p[q * 2u + 1u] = __builtin_amdgcn_perm(s2, s0, 0x07060302u);
            hi_p[q * 2u] = __builtin_amdgcn_perm(s3, s1, 0x05040100u);
            hi_p[q * 2u + 1u] = __builtin_amdgcn_perm(s3, s1, 0x07060302u);
        } else {
            st4(q * 8u, __builtin_amdgcn_perm(s1, s0, 0x05040100u), __builtin_amdgcn_perm(s3, s2, 0x05040100u),
                __builtin_amdgcn_perm(s1, s0, 0x07060302u), __builtin_amdgcn_perm(s3, s2, 0x07060302u));
        }
    }
    if constexpr (KIND == 1u) {
        st4(0u, lo_p[0], lo_p[1], lo_p[2], lo_p[3]); st4(8u, lo_p[4], lo_p[5], lo_p[6], lo_p[7]);
        st4(16u, hi_p[0], hi_p[1], hi_p[2], hi_p[3]); st4(24u, hi_p[4], hi_p[5], hi_p[6], hi_p[7]);
    }
}

#if defined(__GFX12__)
template <u32 BM, u32 NT>
TESSERA_FN void fetch_x_mxfp8_g12(const float* x, float4 rx0[(BM + NT / 4u - 1u) / (NT / 4u)],
                                  float4 rx1[(BM + NT / 4u - 1u) / (NT / 4u)], u32 r0, u32 kb,
                                  u32 m, u32 k, u32 tid) {
    constexpr u32 RSTEP = NT / 4u;
    constexpr u32 ITERS = (BM + RSTEP - 1u) / RSTEP;
    u32 tr = tid >> 2u;
    u32 sub = tid & 3u;
    u32 ck = kb + (sub << 3u);
#pragma unroll
    for (u32 s = 0u; s < ITERS; s++) {
        u32 rl = tr + s * RSTEP;
        u32 row = r0 + rl;
        if (rl < BM && row < m && ck < k) {
            const float* xp = x + u64(row) * k + ck;
            rx0[s] = *reinterpret_cast<const float4*>(xp);
            rx1[s] = *reinterpret_cast<const float4*>(xp + 4u);
        } else {
            rx0[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rx1[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <u32 BM, u32 NT>
TESSERA_FN void store_x_mxfp8_g12(const float4 rx0[(BM + NT / 4u - 1u) / (NT / 4u)],
                                  const float4 rx1[(BM + NT / 4u - 1u) / (NT / 4u)],
                                  u8 s_x[BM][32], float s_xsc[BM], u32 tid) {
    constexpr u32 RSTEP = NT / 4u;
    constexpr u32 ITERS = (BM + RSTEP - 1u) / RSTEP;
    u32 tr = tid >> 2u;
    u32 sub = tid & 3u;
#pragma unroll
    for (u32 s = 0u; s < ITERS; s++) {
        u32 rl = tr + s * RSTEP;
        if (rl < BM) {
            float amax = fmaxf(prim::max4_abs(rx0[s]), prim::max4_abs(rx1[s]));
            amax = fmaxf(amax, prim::wave_xor_f32(amax, 1u));
            amax = fmaxf(amax, prim::wave_xor_f32(amax, 2u));
            float inv = (amax > 1e-35f) ? (448.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
            u32 p0 = prim::to_e4m3x4(prim::scale4(rx0[s], inv));
            u32 p1 = prim::to_e4m3x4(prim::scale4(rx1[s], inv));
            *reinterpret_cast<uint2*>(&s_x[rl][b8_swiz_off(rl, sub)]) = make_uint2(p0, p1);
            if (sub == 0u) s_xsc[rl] = amax * (1.0f / 448.0f);
        }
    }
}

template <u32 WM, u32 WN, u32 BM, u32 BN>
TESSERA_FN void wmma_fp8_grp(const u8 s_x[BM][32], const u8 s_w[BN][32], const float s_xsc[BM],
                             const float s_wsc[BN], u32 wm_id, u32 wn_id, u32 lane16, u32 half_r,
                             u32 koff_sub, v8f (&acc)[WM][WN]) {
    v8f tmp[WM][WN] = {};
#pragma unroll
    for (u32 ksub = 0u; ksub < 4u; ksub += 2u) {
        u32 sub = ksub + koff_sub;
        prim::wmma_fp8 wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = *reinterpret_cast<const prim::wmma_fp8*>(&s_w[lc][b8_swiz_off(lc, sub)]);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            prim::wmma_fp8 xh =
                *reinterpret_cast<const prim::wmma_fp8*>(&s_x[lr][b8_swiz_off(lr, sub)]);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) tmp[mi][ni] = prim::mma_fp8(tmp[mi][ni], xh, wf[ni]);
        }
    }
    float wsc[WN];
#pragma unroll
    for (u32 ni = 0u; ni < WN; ni++) wsc[ni] = s_wsc[(wn_id * WN + ni) * 16u + lane16];
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = (wm_id * WM + mi) * 16u + half_r * 8u;
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            float xs = s_xsc[rm + e];
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                acc[mi][ni][e] = fmaf(tmp[mi][ni][e], xs * wsc[ni], acc[mi][ni][e]);
            }
        }
    }
}

template <u32 BM, u32 BN, u32 NT, bool SPLIT>
TESSERA_FN void mm_mxfp8_g12_run(const float* __restrict__ x, const u8* __restrict__ w,
                                 const float* other, const u8* bias_p, float* __restrict__ y, u32 m,
                                 u32 n, u32 k, u32 mode, u32 ks) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 bm, bn, split;
    swizzle_cta<BM, SPLIT, 3u>(ks, bm, bn, split);
    u32 r0 = bm * BM, c0 = bn * BN, ng = k >> 5u;
    u32 g0 = SPLIT ? (split * ng) / ks : 0u;
    u32 g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

    constexpr u32 WARPS_N = (BM == 16u) ? 4u : (BN == 128u ? 4u : 2u);
    constexpr u32 WARPS_M = (NT / 32u) / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = BN / (WARPS_N * 16u);
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 lane16 = lane & 15u, half_r = lane >> 4u, koff_sub = prim::wmma_koff(lane) >> 3u;
    v8f acc[WM][WN] = {};

    static_assert(NT == BN * 2u);
    constexpr u32 XITERS = (BM + NT / 4u - 1u) / (NT / 4u);
    // BK=64 stages two MXFP8 groups per barrier.
    alignas(16) __shared__ u8 s_x[2][2][BM][32];
    alignas(16) __shared__ u8 s_w[2][2][BN][32];
    __shared__ float s_xsc[2][2][BM];
    __shared__ float s_wsc[2][2][BN];

    u32 cl = tid >> 1u, sg_w = tid & 1u, col = c0 + cl;
    bool col_ok = (col < n);
    const u8* wrow = w + u64(col_ok ? col : 0u) * u64(ng) * 33u;
    float4 rx0[2][XITERS], rx1[2][XITERS];
    uint4 rw0, rw1;
    u8 rwsc = 0u;

    auto fetch_pair = [&](u32 gb) {
        fetch_x_mxfp8_g12<BM, NT>(x, rx0[0], rx1[0], r0, gb << 5u, m, k, tid);
        if (gb + 1u < g1) {
            fetch_x_mxfp8_g12<BM, NT>(x, rx0[1], rx1[1], r0, (gb + 1u) << 5u, m, k, tid);
        }
        u32 gw = gb + sg_w;
        if (col_ok && gw < g1) {
            const u8* bp = wrow + u64(gw) * 33u;
            rwsc = bp[0];
            __builtin_memcpy(&rw0, bp + 1u, 16u);
            __builtin_memcpy(&rw1, bp + 17u, 16u);
        } else {
            rwsc = 0u;
            rw0 = make_uint4(0u, 0u, 0u, 0u);
            rw1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_pair = [&](u32 buf, u32 gb) {
        store_x_mxfp8_g12<BM, NT>(rx0[0], rx1[0], s_x[buf][0], s_xsc[buf][0], tid);
        if (gb + 1u < g1) {
            store_x_mxfp8_g12<BM, NT>(rx0[1], rx1[1], s_x[buf][1], s_xsc[buf][1], tid);
        }
        s_wsc[buf][sg_w][cl] = __uint_as_float(u32(rwsc) << 23u);
        *reinterpret_cast<uint2*>(&s_w[buf][sg_w][cl][b8_swiz_off(cl, 0u)]) =
            make_uint2(rw0.x, rw0.y);
        *reinterpret_cast<uint2*>(&s_w[buf][sg_w][cl][b8_swiz_off(cl, 1u)]) =
            make_uint2(rw0.z, rw0.w);
        *reinterpret_cast<uint2*>(&s_w[buf][sg_w][cl][b8_swiz_off(cl, 2u)]) =
            make_uint2(rw1.x, rw1.y);
        *reinterpret_cast<uint2*>(&s_w[buf][sg_w][cl][b8_swiz_off(cl, 3u)]) =
            make_uint2(rw1.z, rw1.w);
    };

    if (g0 < g1) {
        fetch_pair(g0);
        store_pair(0u, g0);
        lds_sync();
    }
    u32 cur = 0u;
    for (u32 gb = g0; gb < g1; gb += 2u) {
        u32 nxt = cur ^ 1u;
        bool has_nxt = (gb + 2u < g1);
        if (has_nxt) fetch_pair(gb + 2u);
        u32 nsub = (gb + 1u < g1) ? 2u : 1u;
#pragma unroll
        for (u32 sg = 0u; sg < 2u; sg++) {
            if (sg >= nsub) break;
            wmma_fp8_grp<WM, WN, BM, BN>(s_x[cur][sg], s_w[cur][sg], s_xsc[cur][sg],
                                         s_wsc[cur][sg], wm_id, wn_id, lane16, half_r, koff_sub,
                                         acc);
        }
        if (has_nxt) {
            store_pair(nxt, gb + 2u);
            lds_sync();
            cur = nxt;
        }
    }
    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void store_x_f16(const float4 rx[BM / (NT / (BK / 4u))], _Float16 s_x[BM][BK], u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 sw = bf16_swizzle<BK>(rl);
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ sw]) = make_uint2(
            prim::pack_f16x2_rtz(rx[s].x, rx[s].y), prim::pack_f16x2_rtz(rx[s].z, rx[s].w));
    }
}

template <u32 BN, u32 NT, u32 KIND>
TESSERA_FN void fetch_w_k64(const u8* __restrict__ w, uint4& rw_q, u16& rw_sc, u32 c0, u32 g_base,
                            u32 g1, u32 ng, u32 n, u32 tid, bool full_n) {
    static_assert(NT == BN * 2u);
    u32 cl = tid >> 1u, part = tid & 1u, col = c0 + cl, g = g_base + part;
    if ((full_n && g_base + 2u <= g1) || (col < n && g < g1)) {
        fetch_blk_one<KIND>(w, col, g, ng, rw_q, rw_sc);
    } else {
        rw_sc = 0u;
        rw_q = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 BN, u32 NT, u32 KIND>
TESSERA_FN void store_w_k64(uint4 rw_q, u16 rw_sc, _Float16 s_w[BN][64], u32 tid) {
    u32 cl = tid >> 1u, part = tid & 1u;
    unpack_int4_lds<KIND>(rw_q, rw_sc, s_w[cl], part << 5u, bf16_swizzle<64u>(cl));
}

template <u32 WM, u32 WN, u32 BM, u32 BN, u32 BK>
TESSERA_FN void wmma_f16_k(const _Float16 s_x[BM][BK], const _Float16 s_w[BN][BK], u32 wm_id,
                           u32 wn_id, u32 lane, u32 sw, v8f (&acc)[WM][WN]) {
    u32 lane16 = lane & 15u;
#pragma unroll
    for (u32 kk = 0u; kk < BK; kk += 16u) {
        f16_frag wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = load_bf16_frag<BK, f16_frag>(s_w[lc], sw, kk, lane);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            f16_frag xh = load_bf16_frag<BK, f16_frag>(s_x[lr], sw, kk, lane);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) acc[mi][ni] = prim::mma_f16(acc[mi][ni], xh, wf[ni]);
        }
    }
}

template <u32 BM, u32 BN, u32 NT, bool SPLIT, u32 KIND>
TESSERA_FN void mm_int4_k64_run(const float* __restrict__ x, const u8* __restrict__ w,
                                const float* other, const u8* bias_p, float* __restrict__ y, u32 m,
                                u32 n, u32 k, u32 mode, u32 ks) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 bm, bn, split;
    swizzle_cta<BM, SPLIT, 3u>(ks, bm, bn, split);
    u32 r0 = bm * BM, c0 = bn * BN, ng = k >> 5u;
    u32 g0 = SPLIT ? (split * ng) / ks : 0u;
    u32 g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BN == 128u) ? 4u : 2u;
    constexpr u32 WM_W = WARPS / WN_W;
    constexpr u32 WM = BM / (WM_W * 16u);
    constexpr u32 WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W, wn_id = warp % WN_W;
    v8f acc[WM][WN] = {};
    u32 sw = bf16_swizzle<64u>(lane & 15u);
    alignas(16) __shared__ _Float16 s_x[BM][64];
    alignas(16) __shared__ _Float16 s_w[BN][64];

    if (g0 < g1) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        float4 rx[BM / (NT / 16u)];
        uint4 rw_q;
        u16 rw_sc = 0u;
        fetch_x_fast<BM, 64u, NT>(x, rx, r0, g0 << 5u, m, k, tid, full_m);
        fetch_w_k64<BN, NT, KIND>(w, rw_q, rw_sc, c0, g0, g1, ng, n, tid, full_n);
        store_x_f16<BM, 64u, NT>(rx, s_x, tid);
        store_w_k64<BN, NT, KIND>(rw_q, rw_sc, s_w, tid);
        lds_sync();
        for (u32 g = g0; g < g1; g += 2u) {
            if (g + 2u < g1) {
                fetch_x_fast<BM, 64u, NT>(x, rx, r0, (g + 2u) << 5u, m, k, tid, full_m);
                fetch_w_k64<BN, NT, KIND>(w, rw_q, rw_sc, c0, g + 2u, g1, ng, n, tid, full_n);
            }
            wmma_f16_k<WM, WN, BM, BN, 64u>(s_x, s_w, wm_id, wn_id, lane, sw, acc);
            if (g + 2u < g1) {
                lds_sync();
                store_x_f16<BM, 64u, NT>(rx, s_x, tid);
                store_w_k64<BN, NT, KIND>(rw_q, rw_sc, s_w, tid);
                lds_sync();
            }
        }
    }
    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <u32 BM, bool SPLIT, u32 KIND>
TESSERA_FN void mm_int4_k128_g12(const float* __restrict__ x, const u8* __restrict__ w,
                                 const float* other, const u8* bias_p, float* __restrict__ y, u32 m,
                                 u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 BN = 64u, BK = 128u, WM = BM / 16u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, lane16 = lane & 15u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM, ng = k >> 5u, k_chunks = (ng + 3u) >> 2u;
    u32 s0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 s1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;
    alignas(16) __shared__ _Float16 s_x[BM][BK];
    alignas(16) __shared__ _Float16 s_w[BN][BK];
    v8f acc[WM][1] = {};
    u32 sw = bf16_swizzle<BK>(lane16);
    if (s0 < s1) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        float4 rx[BM / 4u];
        uint4 rw_q[2];
        u16 rw_sc[2];
        auto fetch = [&](u32 ch) {
            u32 g0 = ch * 4u, kb = g0 << 5u;
            fetch_x_fast<BM, BK, 128u>(x, rx, r0, kb, m, k, tid, full_m);
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 gid = p * 128u + tid, cl = gid >> 2u, gi = gid & 3u;
                u32 col = c0 + cl, g = g0 + gi;
                if ((full_n && g0 + 4u <= ng) || (col < n && g < ng)) {
                    fetch_blk_one<KIND>(w, col, g, ng, rw_q[p], rw_sc[p]);
                } else {
                    rw_sc[p] = 0u;
                    rw_q[p] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store = [&]() {
            store_x_f16<BM, BK, 128u>(rx, s_x, tid);
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 gid = p * 128u + tid, cl = gid >> 2u, gi = gid & 3u;
                unpack_int4_lds<KIND>(rw_q[p], rw_sc[p], s_w[cl], gi << 5u, bf16_swizzle<BK>(cl));
            }
        };
        fetch(s0);
        store();
        lds_sync();
        for (u32 ch = s0; ch < s1; ch++) {
            if (ch + 1u < s1) fetch(ch + 1u);
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < BK; kk += 16u) {
                f16_frag wf = load_bf16_frag<BK, f16_frag>(s_w[warp * 16u + lane16], sw, kk, lane);
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
                    f16_frag xh =
                        load_bf16_frag<BK, f16_frag>(s_x[mi * 16u + lane16], sw, kk, lane);
                    acc[mi][0] = prim::mma_f16(acc[mi][0], xh, wf);
                }
            }
            if (ch + 1u < s1) {
                lds_sync();
                store();
                lds_sync();
            }
        }
    }
    store_wmma_grid<WM, 1u, SPLIT>(acc, other, bias_p, y, r0, c0, 0u, warp, m, n, mode, split, lane);
}
#endif

}  // namespace

#endif
