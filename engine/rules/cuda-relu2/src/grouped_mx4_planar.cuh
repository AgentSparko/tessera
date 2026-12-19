// Planar MXFP4 grouped gate+up+SwiGLU kernel (per-expert [codes, scales]).
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct alignas(16) mx4_smem_gu96_p {
    union {
        struct {
            u32 a_q[3][2][128][16];
            u32 w_q[3][192][16];
            u32 w_s[3][192];
        };
        float ep[32][100];
    };
    u32 a_s[3][128];
    u32 rows[128];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_gu96_p) <= 91136u, "gu96_p smem");

static __device__ __forceinline__ u64 mx4_p_evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void mx4_st_u2_ef(void* ptr, uint2 v, u64 pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

// 3-stage BM=128 BN=96 planar gate+up+SwiGLU with MXFP8 quantized output.
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS_96, DS41_MX4_MIN_BLK_96) void
ds41_mx4_guq_bn96p(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32 stride, u32 repeat, float lim) {
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 gm = u32(DS41_MX4_GM);
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 mg = linear / (gm * n_tiles), rem = linear - mg * (gm * n_tiles);
    u32 gm_size = min(total_m - mg * gm, gm);
    u32 n_tile = rem / gm_size, m_tile = mg * gm + (rem - n_tile * gm_size);
    u32 e = tile_meta[1u + 2u * m_tile], m0 = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start, n0 = n_tile * 96u;
    extern __shared__ u32 sm_raw[];
    mx4_smem_gu96_p& sm = *reinterpret_cast<mx4_smem_gu96_p*>(sm_raw);
    u32 tid = threadIdx.x;
    if (tid == 0u) sm.epi = {oq, os, nullptr, perm, start, n_tok, m0, n0, n, 1u, 0u, lim};
    if (tid < 128u) {
        u32 tr = m0 + tid;
        sm.rows[tid] = (tr < n_tok) ? (perm[start + tr] / repeat) : 0xFFFFFFFFu;
    }
    prim::block_sync();

    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u;
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), t_word = t4 >> 1u, t_sh = (t4 & 1u) << 4u;
    u32 m_mask = 0u, wm0 = m0 + (wm << 6u);
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if (wm0 + (mi << 4u) < n_tok) m_mask |= (1u << mi);
    }
    float acc[4][4][4] = {};

    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* wg_q = wg + exp_off;
    const u8* wg_s = wg_q + q_exp;
    const u8* wu_q = wu + exp_off;
    const u8* wu_s = wu_q + q_exp;
    u32 wr0 = tid >> 2u, wc0 = tid & 3u, wr1 = wr0 + 96u;
    const u8* wp0 = wg_q + u64(n0 + wr0) * q_rb + (wc0 << 4u);
    const u8* wp1 = wu_q + u64(n0 + wr0) * q_rb + (wc0 << 4u);
    const u8* wsp = (tid < 192u)
        ? ((tid < 96u) ? (wg_s + u64(n0 + tid) * s_rb) : (wu_s + u64(n0 + tid - 96u) * s_rb))
        : nullptr;
    const u8* ap[3] = {};
    u32 akh[3] = {}, ar[3] = {}, asw[3] = {};
#pragma unroll
    for (u32 j = 0u; j < 3u; j++) {
        u32 u = tid + j * 384u;
        if (u < 1024u) {
            u32 r = u >> 3u, c16 = u & 7u, sr = sm.rows[r];
            akh[j] = c16 >> 2u;
            ar[j] = r;
            asw[j] = mx4_swiz16(r, c16 & 3u);
            if (sr != 0xFFFFFFFFu) {
                ap[j] = x_q + u64(sr) * k + (c16 << 4u);
            } else {
                for (u32 s = 0u; s < 3u; s++) {
                    *reinterpret_cast<uint4*>(&sm.a_q[s][akh[j]][r][asw[j]]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    const u8* xsp = (tid < 128u && sm.rows[tid] != 0xFFFFFFFFu)
        ? (x_s + u64(sm.rows[tid]) * s_rb)
        : nullptr;
    if (tid < 128u && !xsp) {
        for (u32 s = 0u; s < 3u; s++) sm.a_s[s][tid] = 0x7F7F7F7Fu;
    }
    uint4 ws_buf = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    uint4 xs_buf = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

    auto issue = [&](u32 st, u32 ks) {
        u32 qoff = ks << 6u, aoff = ks << 7u;
        matmul::cp16(&sm.w_q[st][wr0][wc0 << 2u], wp0 + qoff, true);
        matmul::cp16(&sm.w_q[st][wr1][wc0 << 2u], wp1 + qoff, true);
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            if (ap[j]) matmul::cp16(&sm.a_q[st][akh[j]][ar[j]][asw[j]], ap[j] + aoff, true);
        }
        matmul::cp_commit();
        u32 sub = ks & 3u;
        if (wsp) {
            if (sub == 0u) ws_buf = __ldg(reinterpret_cast<const uint4*>(wsp + (ks << 2u)));
            sm.w_s[st][tid] = (sub == 0u) ? ws_buf.x
                            : ((sub == 1u) ? ws_buf.y : ((sub == 2u) ? ws_buf.z : ws_buf.w));
        }
        if (xsp) {
            if (sub == 0u) xs_buf = __ldg(reinterpret_cast<const uint4*>(xsp + (ks << 2u)));
            sm.a_s[st][tid] = (sub == 0u) ? xs_buf.x
                            : ((sub == 1u) ? xs_buf.y : ((sub == 2u) ? xs_buf.z : xs_buf.w));
        }
    };
    auto comp = [&](u32 st) {
        if (m_mask == 0u) return;
        u32 sa[4], wri[4], swp[4];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            sa[i] = ((m_mask >> i) & 1u) ? sm.a_s[st][(((wm << 2u) + i) << 4u) + sa_off]
                                         : 0x7F7F7F7Fu;
            wri[i] = (i >> 1u) * 96u + (wn << 4u) + ((i & 1u) << 3u) + g;
            swp[i] = sm.w_s[st][wri[i]];
        }
#pragma unroll
        for (u32 sb = 0u; sb < 4u; sb++) {
            u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, qb = (sb << 2u) + t_word, bsh = sb << 3u;
            u32 bw[4][2], sb_w[4];
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 wr = wri[ni];
                bw[ni][0] = mma::e2m1x4_b8(sm.w_q[st][wr][qb] >> t_sh);
                bw[ni][1] = mma::e2m1x4_b8(sm.w_q[st][wr][qb + 2u] >> t_sh);
                sb_w[ni] = (swp[ni] >> bsh) & 0xFFu;
            }
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                if ((m_mask >> mi) & 1u) {
                    u32 r0 = (((wm << 2u) + mi) << 4u) + a_ld_r, af[4];
                    mma::ldmatrix_x4(af, &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        mma::mma_mx8_mx4(acc[mi][ni], af, bw[ni], sa[mi], sb_w[ni], u16(sb));
                    }
                }
            }
        }
    };

    issue(0u, 0u);
    if (k_steps > 1u) issue(1u, 1u);
    u32 ks = 0u;
#pragma unroll 1
    for (; ks + 3u <= k_steps; ks += 3u) {
        matmul::cp_wait1(); prim::block_sync(); if (ks + 2u < k_steps) issue(2u, ks + 2u); comp(0u);
        matmul::cp_wait1(); prim::block_sync(); if (ks + 3u < k_steps) issue(0u, ks + 3u); comp(1u);
        if (ks + 3u < k_steps) matmul::cp_wait1(); else matmul::cp_wait0();
        prim::block_sync(); if (ks + 4u < k_steps) issue(1u, ks + 4u); comp(2u);
    }
    for (u32 cur = 0u, iss = 2u; ks < k_steps; ks++) {
        if (ks + 1u < k_steps) matmul::cp_wait1(); else matmul::cp_wait0();
        prim::block_sync();
        if (ks + 2u < k_steps) { issue(iss, ks + 2u); iss = (iss == 2u) ? 0u : (iss + 1u); }
        comp(cur); cur = (cur == 2u) ? 0u : (cur + 1u);
    }
    prim::block_sync();

    u64 ef = mx4_p_evict_pol();
    u32 n_blks = n >> 5u, rr = tid / 12u, blk = (tid - rr * 12u) >> 2u, sub4 = tid & 3u;
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm << 4u) + g, lr1 = lr0 + 8u;
            u32 t_r0 = m0 + ((wm * 4u + mi) << 4u) + g, t_r1 = t_r0 + 8u;
            bool ok0 = t_r0 < n_tok, ok1 = t_r1 < n_tok;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c = (wn << 4u) + (ni << 3u) + (t4 << 1u);
                if (ok0) {
                    *reinterpret_cast<float2*>(&sm.ep[lr0][c]) = make_float2(
                        mx4_swiglu(acc[mi][ni][0], acc[mi][ni + 2u][0], lim),
                        mx4_swiglu(acc[mi][ni][1], acc[mi][ni + 2u][1], lim));
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(&sm.ep[lr1][c]) = make_float2(
                        mx4_swiglu(acc[mi][ni][2], acc[mi][ni + 2u][2], lim),
                        mx4_swiglu(acc[mi][ni][3], acc[mi][ni + 2u][3], lim));
                }
            }
        }
        prim::block_sync();
        u32 t_r = m0 + (((rr >> 4u) * 4u + mi) << 4u) + (rr & 15u);
        u32 col0 = (blk << 5u) + (sub4 << 3u);
        bool ok = t_r < n_tok;
        float4 v0 = ok ? *reinterpret_cast<const float4*>(&sm.ep[rr][col0])
                       : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = ok ? *reinterpret_cast<const float4*>(&sm.ep[rr][col0 + 4u])
                       : make_float4(0.f, 0.f, 0.f, 0.f);
        u32 uam = max(mx4_u4(v0), mx4_u4(v1));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        if (ok) {
            float inv = 1.0f;
            u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            u64 s_row = u64(start + t_r);
            uint2 pk = make_uint2(mx4_pack4(v0, inv), mx4_pack4(v1, inv));
            mx4_st_u2_ef(oq + s_row * u64(n) + u64(n0 + col0), pk, ef);
            if (sub4 == 0u) os[s_row * u64(n_blks) + u64((n0 >> 5u) + blk)] = static_cast<u8>(sc);
        }
        prim::block_sync();
    }
}

#elif defined(TESSERA_CUDA)
extern "C" __global__ void ds41_mx4_guq_bn96p(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*, u32,
    u32, u32, u32, float) {}
#endif
