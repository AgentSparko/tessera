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

// 3-stage BM=128 BN=96 planar gate+up+SwiGLU with MXFP8 quantized output.
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS_96, DS41_MX4_MIN_BLK_96) void
ds41_mx4_guq_bn96p(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32 stride, u32 repeat, float lim) {
    extern __shared__ u32 sm_raw[];
    mx4_smem_gu96_p& sm = *reinterpret_cast<mx4_smem_gu96_p*>(sm_raw);
    mx4_gu_q_exec<128u, 96u, 32u, 100u, 3u, true>(
        wg, wu, offsets, perm, tile_meta, oq, os, n, k, stride, repeat, lim, sm,
        [&](const Mx4GuTile& tile, u32 tid, u32 wm, u32 wn, u32 lane, u32 m_mask,
            float acc[4][4][4]) {
            u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
            u32 sa_off = g + ((t4 & 1u) << 3u), t_word = t4 >> 1u, t_sh = (t4 & 1u) << 4u;
            u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
            u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
            u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
            const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
            const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
            u32 wr0 = tid >> 2u, wc0 = tid & 3u, wr1 = wr0 + 96u, wsw = mx4_swiz16(wr0, wc0);
            const u8* wp0 = wg_q + u64(tile.n0 + wr0) * q_rb + (wc0 << 4u);
            const u8* wp1 = wu_q + u64(tile.n0 + wr0) * q_rb + (wc0 << 4u);
            const u8* sp = nullptr;
            if (tid < 96u) {
                sp = wg_s + u64(tile.n0 + tid) * s_rb;
            } else if (tid < 192u) {
                sp = wu_s + u64(tile.n0 + tid - 96u) * s_rb;
            } else if (tid < 320u) {
                u32 xr = tid - 192u, sr = sm.rows[xr];
                if (sr != 0xFFFFFFFFu) {
                    sp = x_s + u64(sr) * mx4_xs_stride(k_blks);
                } else {
                    for (u32 s = 0u; s < 3u; s++) sm.a_s[s][xr] = 0x7F7F7F7Fu;
                }
            }
            uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 s_nxt = s_cur;
            if (k_steps > 0u && sp) s_cur = __ldg(reinterpret_cast<const uint4*>(sp));
            const u8* ap[3] = {};
            u32 akh[3] = {}, ar[3] = {}, asw[3] = {};
#pragma unroll
            for (u32 j = 0u; j < 3u; j++) {
                u32 u = tid + j * 384u;
                if (u < 1024u) {
                    u32 r = u >> 3u, c16 = u & 7u, sr = sm.rows[r];
                    akh[j] = c16 >> 2u; ar[j] = r; asw[j] = mx4_swiz16(r, c16 & 3u);
                    if (sr != 0xFFFFFFFFu) {
                        ap[j] = x_q + u64(sr) * mx4_xq_stride(k) + (c16 << 4u);
                    } else {
                        for (u32 s = 0u; s < 3u; s++)
                            *reinterpret_cast<uint4*>(&sm.a_q[s][akh[j]][r][asw[j]]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }

            auto issue = [&](u32 st, u32 ks) {
                u32 qoff = ks << 6u, aoff = ks << 7u;
                matmul::cp16(&sm.w_q[st][wr0][wsw], wp0 + qoff, true);
                matmul::cp16(&sm.w_q[st][wr1][wsw], wp1 + qoff, true);
#pragma unroll
                for (u32 j = 0u; j < 3u; j++) {
                    if (ap[j]) matmul::cp16(&sm.a_q[st][akh[j]][ar[j]][asw[j]], ap[j] + aoff, true);
                }
                matmul::cp_commit();
                if (sp) {
                    u32 sub = ks & 3u;
                    u32 sv = (sub == 0u) ? s_cur.x
                        : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
                    if (tid < 192u) sm.w_s[st][tid] = sv;
                    else sm.a_s[st][tid - 192u] = sv;
                    if (sub == 0u && ks + 4u < k_steps) {
                        s_nxt = __ldg(reinterpret_cast<const uint4*>(sp + ((ks + 4u) << 2u)));
                    }
                    if (sub == 3u) s_cur = s_nxt;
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
                    u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, qb = mx4_swiz16(g, sb) + t_word, bsh = sb << 3u;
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

            mx4_s3_loop(k_steps, issue, [&](u32 st, u32) { comp(st); });
        });
}

#elif defined(TESSERA_CUDA)
extern "C" __global__ void ds41_mx4_guq_bn96p(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*, u32,
    u32, u32, u32, float) {}
#endif
