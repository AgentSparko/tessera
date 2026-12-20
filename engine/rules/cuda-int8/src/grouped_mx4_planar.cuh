// Planar MXFP4 grouped gate+up+SwiGLU kernel (per-expert [codes, scales]).
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef DS41_MX4_GU_BM
#define DS41_MX4_GU_BM 128u
#endif

#if DS41_MX4_GU_BM == 64u
#define DS41_MX4_PL_THR DS41_MX4_THREADS
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLOCKS
#else
#define DS41_MX4_PL_THR DS41_MX4_THREADS_96
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLK_96
#endif

template <u32 ST, u32 BM>
struct alignas(16) mx4_smem_pl {
    union {
        struct {
            u32 a_q[ST][2][BM][16];
            u32 w_q[ST][192][16];
            u32 w_s[ST][192];
        };
        float ep[64][100];
    };
    u32 a_s[ST][BM];
    u32 rows[BM];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_pl<2u, 64u>) <= 43520u, "gu96_p64 smem");
static_assert(sizeof(mx4_smem_pl<3u, 128u>) <= 91136u, "gu96_p smem");

static __device__ __forceinline__ void mx4_mma_bid(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(bid), "h"(z), "r"(sb), "h"(bid), "h"(z));
}

template <u32 ST, u32 BM>
static __device__ __forceinline__ const u8* mx4_pl_scale(
    u32 tid, u32 n0, u64 s_rb, u32 k_blks, const u8* wg_s, const u8* wu_s, const u8* x_s,
    const u32 (&rows)[BM], u32 (&a_s)[ST][BM]) {
    if (tid < 96u) return wg_s + u64(n0 + tid) * s_rb;
    if (tid < 192u) return wu_s + u64(n0 + tid - 96u) * s_rb;
    if (tid < 192u + BM) {
        u32 xr = tid - 192u, sr = rows[xr];
        if (sr != 0xFFFFFFFFu) return x_s + u64(sr) * mx4_xs_stride(k_blks);
#pragma unroll
        for (u32 s = 0u; s < ST; s++) a_s[s][xr] = 0x7F7F7F7Fu;
    }
    return nullptr;
}

static __device__ __forceinline__ void mx4_pl_scwr(
    u32 tid, u32 ks, u32 k_steps, const u8* sp, uint4& s_cur, uint4& s_nxt, u32* w_s, u32* a_s) {
    if (!sp) return;
    u32 sub = ks & 3u;
    u32 sv = (sub == 0u) ? s_cur.x
        : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
    if (tid < 192u) w_s[tid] = sv;
    else a_s[tid - 192u] = sv;
    if (sub == 0u && ks + 4u < k_steps) {
        s_nxt = __ldg(reinterpret_cast<const uint4*>(sp + ((ks + 4u) << 2u)));
    }
    if (sub == 3u) s_cur = s_nxt;
}

struct Mx4PlInit {
    u32 k_steps;
    u64 q_rb;
    const u8 *wg_q, *wu_q, *sp;
    uint4 s_cur, s_nxt;
};

template <u32 ST, u32 BM>
static __device__ __forceinline__ Mx4PlInit mx4_pl_init(
    u32 tid, u32 k, u32 stride, const Mx4GuTile& tile, const u8* wg, const u8* wu, const u8* x_s,
    const u32 (&rows)[BM], u32 (&a_s)[ST][BM]) {
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
    const u8* sp = mx4_pl_scale(tid, tile.n0, s_rb, k_blks, wg_s, wu_s, x_s, rows, a_s);
    uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (k_steps > 0u && sp) s_cur = __ldg(reinterpret_cast<const uint4*>(sp));
    return {k_steps, q_rb, wg_q, wu_q, sp, s_cur, s_cur};
}

template <u32 ST, u32 BM, u32 THR, u32 NA>
static __device__ __forceinline__ void mx4_pl_init_a(
    u32 tid, u32 k, const u8* x_q, const u32 (&rows)[BM], u32 (&a_q)[ST][2][BM][16],
    const u8* (&ap)[NA], u32 (&a_off)[NA]) {
    constexpr u32 KH_SH = (BM == 64u) ? 10u : 11u;
#pragma unroll
    for (u32 j = 0u; j < NA; j++) {
        u32 u = tid + j * THR;
        if (u < (BM << 3u)) {
            u32 r = u >> 3u, c16 = u & 7u, sr = rows[r];
            a_off[j] = ((c16 >> 2u) << KH_SH) | (r << 4u) | mx4_swiz16(r, c16 & 3u);
            if (sr != 0xFFFFFFFFu) {
                ap[j] = x_q + u64(sr) * mx4_xq_stride(k) + (c16 << 4u);
            } else {
#pragma unroll
                for (u32 s = 0u; s < ST; s++) {
                    *reinterpret_cast<uint4*>(&a_q[s][0][0][0] + a_off[j]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
}

// Quantizes 16 floats to MXFP8 and writes with evict-first hint.
static __device__ __forceinline__ void mx4_pl_q16(
    const float4* src, u8* oq, u8* os, u64 s_row, u32 col, u32 n, u32 blk, u32 sub, bool ok,
    u64 ef) {
    float4 v[4] = {};
    u32 uam = 0u;
    if (ok) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            v[j] = src[j];
            uam = max(uam, mx4_u4(v[j]));
        }
    }
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    if (!ok) return;
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    uint4 pk = make_uint4(mx4_pack4(v[0], inv), mx4_pack4(v[1], inv),
                          mx4_pack4(v[2], inv), mx4_pack4(v[3], inv));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(oq + s_row * u64(n) + u64(col)), "r"(pk.x), "r"(pk.y), "r"(pk.z),
                    "r"(pk.w), "l"(ef)
                 : "memory");
    if (sub == 0u) os[s_row * u64(n >> 5u) + u64(blk)] = static_cast<u8>(sc);
}

// Single-pass SwiGLU and MXFP8 epilogue for BM=64 BN=96.
static __device__ __forceinline__ void mx4_gu96_epi64(
    float (&ep_sm)[64][100], const float acc[2][6][4], const volatile Mx4Epi* ep, u32 m_mask) {
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = mx4_fresh_tid(), warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u, g = lane >> 2u, t4 = lane & 3u;
    u32 c_base = wn * 24u + (t4 << 1u);
    u64 ef = mx4_evict_pol();
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm << 5u) + (mi << 4u) + g, t_r0 = e_m0 + lr0;
            auto st_row = [&](u32 lr, u32 idx) {
                float* dst = &ep_sm[lr][c_base];
#pragma unroll
                for (u32 ni = 0u; ni < 3u; ni++) {
                    float v0 = mx4_swiglu(acc[mi][ni][idx], acc[mi][ni + 3u][idx], e_lim);
                    float v1 = mx4_swiglu(acc[mi][ni][idx + 1u], acc[mi][ni + 3u][idx + 1u], e_lim);
                    *reinterpret_cast<float2*>(dst + (ni << 3u)) = make_float2(v0, v1);
                }
            };
            if (t_r0 < e_ntok) st_row(lr0, 0u);
            if (t_r0 + 8u < e_ntok) st_row(lr0 + 8u, 2u);
        }
    }
    prim::block_sync();
    if (tid < 192u) {
        u32 r0 = tid / 6u, u = tid - r0 * 6u, blk = u >> 1u, sub = u & 1u;
        u32 col0 = (blk << 5u) + (sub << 4u);
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 rr = r0 + (p << 5u), t_r = e_m0 + rr;
            mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                       u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                       t_r < e_ntok, ef);
        }
    }
}

// Two-pass 384-thread SwiGLU and MXFP8 epilogue for BM=128 BN=96.
static __device__ __forceinline__ void mx4_gu96_epi128(
    float (&ep_sm)[64][100], const float acc[4][4][4], const volatile Mx4Epi* ep, u32 m_mask) {
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = mx4_fresh_tid(), warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u, g = lane >> 2u, t4 = lane & 3u;
    u32 c_base = (wn << 4u) + (t4 << 1u);
    u32 rr = tid / 6u, u = tid - rr * 6u, blk = u >> 1u, sub = u & 1u;
    u32 col0 = (blk << 5u) + (sub << 4u);
    u64 ef = mx4_evict_pol();
    prim::block_sync();
#pragma unroll
    for (u32 hp = 0u; hp < 2u; hp++) {
#pragma unroll
        for (u32 d = 0u; d < 2u; d++) {
            u32 mi = (hp << 1u) | d;
            if ((m_mask >> mi) & 1u) {
                u32 lr0 = (wm << 5u) + (d << 4u) + g;
                u32 t_r0 = e_m0 + ((wm * 4u + mi) << 4u) + g;
                auto st_row = [&](u32 lr, u32 idx) {
                    float* dst = &ep_sm[lr][c_base];
#pragma unroll
                    for (u32 ni = 0u; ni < 2u; ni++) {
                        float v0 = mx4_swiglu(acc[mi][ni][idx], acc[mi][ni + 2u][idx], e_lim);
                        float v1 = mx4_swiglu(acc[mi][ni][idx + 1u], acc[mi][ni + 2u][idx + 1u], e_lim);
                        *reinterpret_cast<float2*>(dst + (ni << 3u)) = make_float2(v0, v1);
                    }
                };
                if (t_r0 < e_ntok) st_row(lr0, 0u);
                if (t_r0 + 8u < e_ntok) st_row(lr0 + 8u, 2u);
            }
        }
        prim::block_sync();
        u32 t_r = e_m0 + ((((rr >> 5u) << 2u) + (hp << 1u) + ((rr >> 4u) & 1u)) << 4u) + (rr & 15u);
        mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                   u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                   t_r < e_ntok, ef);
        if (hp == 0u) prim::block_sync();
    }
}

// 2-stage BM=64 BN=96 planar gate+up+SwiGLU with L2 evict-first weights.
static __device__ __forceinline__ void mx4_guq_bn96p64_body(
    const u8* x_q, u32 k, const Mx4GuTile& tile, Mx4PlInit& p, mx4_smem_pl<2u, 64u>& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u, warp_m0 = tile.m0 + (wm << 5u), m_mask = 0u;
    if (warp_m0 < tile.n_tok) m_mask |= 1u;
    if (warp_m0 + 16u < tile.n_tok) m_mask |= 2u;
    u32 wr0 = tid >> 2u, wc0 = tid & 3u, wsw = mx4_swiz16(wr0, wc0);
    const u8* wp[3] = {
        p.wg_q + u64(tile.n0 + wr0) * p.q_rb + (wc0 << 4u),
        (wr0 < 32u ? (p.wg_q + u64(tile.n0 + wr0 + 64u) * p.q_rb)
                   : (p.wu_q + u64(tile.n0 + wr0 - 32u) * p.q_rb)) + (wc0 << 4u),
        p.wu_q + u64(tile.n0 + wr0 + 32u) * p.q_rb + (wc0 << 4u),
    };
    const u8* ap[2] = {};
    u32 a_off[2] = {};
    mx4_pl_init_a<2u, 64u, 256u, 2u>(tid, k, x_q, sm.rows, sm.a_q, ap, a_off);
    u64 w_pol = mx4_evict_pol();
    uint4 rw[3];
    auto issue = [&](u32 st, u32 ks) {
        u32 qoff = ks << 6u, aoff = ks << 7u, *aq_st = &sm.a_q[st][0][0][0];
#pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            if (ap[j]) matmul::cp16(aq_st + a_off[j], ap[j] + aoff, true);
        }
        matmul::cp_commit();
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) rw[j] = mx4_ld_evict4(wp[j] + qoff, w_pol);
        mx4_pl_scwr(tid, ks, p.k_steps, p.sp, p.s_cur, p.s_nxt, sm.w_s[st], sm.a_s[st]);
    };
    auto commit = [&](u32 st) {
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            *reinterpret_cast<uint4*>(&sm.w_q[st][wr0 + (j << 6u)][wsw]) = mx4_dmr_pack_ldsm(rw[j]);
        }
        matmul::cp_wait0();
        prim::block_sync();
    };
    float acc[2][6][4] = {};
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), wn24 = wn * 24u;
    u32 wr_ld0 = (lane < 24u) ? (wn24 + lane) : (96u + wn24 + (lane - 24u));
    u32 wr_ld1 = 96u + wn24 + 8u + (lane & 15u);
    auto comp = [&](u32 st) {
        if (m_mask == 0u) return;
        u32 sa[2], swp[6];
        sa[0] = (m_mask & 1u) ? sm.a_s[st][(wm << 5u) + sa_off] : 0x7F7F7F7Fu;
        sa[1] = (m_mask & 2u) ? sm.a_s[st][(wm << 5u) + 16u + sa_off] : 0x7F7F7F7Fu;
#pragma unroll
        for (u32 i = 0u; i < 3u; i++) {
            swp[i] = sm.w_s[st][wn24 + (i << 3u) + g];
            swp[i + 3u] = sm.w_s[st][96u + wn24 + (i << 3u) + g];
        }
#pragma unroll
        for (u32 sb = 0u; sb < 4u; sb++) {
            u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, af[2][4], wq0[4], wq1[2];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                if ((m_mask >> mi) & 1u) {
                    u32 r0 = (((wm << 1u) + mi) << 4u) + a_ld_r;
                    mma::ldmatrix_x4(af[mi], &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
                }
            }
            mma::ldmatrix_x4(wq0, &sm.w_q[st][wr_ld0][mx4_swiz16(wr_ld0, sb)]);
            mma::ldmatrix_x2(wq1, &sm.w_q[st][wr_ld1][mx4_swiz16(wr_ld1, sb)]);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 bw[2];
                mx4_dmr_b_frag(wq0[ni], bw);
                if (m_mask & 1u) mx4_mma_bid(acc[0][ni], af[0], bw, sa[0], swp[ni], u16(sb));
                if (m_mask & 2u) mx4_mma_bid(acc[1][ni], af[1], bw, sa[1], swp[ni], u16(sb));
            }
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 bw[2];
                mx4_dmr_b_frag(wq1[ni], bw);
                if (m_mask & 1u) mx4_mma_bid(acc[0][ni + 4u], af[0], bw, sa[0], swp[ni + 4u], u16(sb));
                if (m_mask & 2u) mx4_mma_bid(acc[1][ni + 4u], af[1], bw, sa[1], swp[ni + 4u], u16(sb));
            }
        }
    };
    if (p.k_steps > 0u) {
        issue(0u, 0u);
        commit(0u);
    }
#pragma unroll 1
    for (u32 ks = 0u; ks < p.k_steps; ks++) {
        u32 st = ks & 1u, nxt = st ^ 1u;
        bool has_nxt = (ks + 1u) < p.k_steps;
        if (has_nxt) issue(nxt, ks + 1u);
        comp(st);
        if (has_nxt) commit(nxt);
    }
    mx4_gu96_epi64(sm.ep, acc, &sm.epi, m_mask);
}

// 3-stage BM=128 BN=96 planar gate+up+SwiGLU with PRMT unpack.
static __device__ __forceinline__ void mx4_guq_bn96p128_body(
    const u8* x_q, u32 k, const Mx4GuTile& tile, Mx4PlInit& p, mx4_smem_pl<3u, 128u>& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u;
    u32 warp_m0 = tile.m0 + (wm << 6u), m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if (warp_m0 + (mi << 4u) < tile.n_tok) m_mask |= (1u << mi);
    }
    u32 wr0 = tid >> 2u, wc0 = tid & 3u, wr1 = wr0 + 96u, wsw = mx4_swiz16(wr0, wc0);
    const u8* wp0 = p.wg_q + u64(tile.n0 + wr0) * p.q_rb + (wc0 << 4u);
    const u8* wp1 = p.wu_q + u64(tile.n0 + wr0) * p.q_rb + (wc0 << 4u);
    const u8* ap[3] = {};
    u32 a_off[3] = {};
    mx4_pl_init_a<3u, 128u, 384u, 3u>(tid, k, x_q, sm.rows, sm.a_q, ap, a_off);
    auto issue = [&](u32 st, u32 ks) {
        u32 qoff = ks << 6u, aoff = ks << 7u, *aq_st = &sm.a_q[st][0][0][0];
        matmul::cp16(&sm.w_q[st][wr0][wsw], wp0 + qoff, true);
        matmul::cp16(&sm.w_q[st][wr1][wsw], wp1 + qoff, true);
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            if (ap[j]) matmul::cp16(aq_st + a_off[j], ap[j] + aoff, true);
        }
        matmul::cp_commit();
        mx4_pl_scwr(tid, ks, p.k_steps, p.sp, p.s_cur, p.s_nxt, sm.w_s[st], sm.a_s[st]);
    };
    float acc[4][4][4] = {};
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), t_word = t4 >> 1u;
    u32 t_sel = (t4 & 1u) ? 0x7632u : 0x5410u;
    auto comp = [&](u32 st, u32) {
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
            u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, qb = mx4_swiz16(g, sb) + t_word;
            u32 af[2][4], lo[4], hi[4], bw[4][2];
            if (m_mask & 1u) {
                u32 r0 = (wm << 6u) + a_ld_r;
                mma::ldmatrix_x4(af[0], &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
            }
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 wr = wri[ni];
                lo[ni] = sm.w_q[st][wr][qb];
                hi[ni] = sm.w_q[st][wr][qb + 2u];
            }
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                mx4_dmr_b_frag(__byte_perm(lo[ni], hi[ni], t_sel), bw[ni]);
            }
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                if (mi + 1u < 4u && ((m_mask >> (mi + 1u)) & 1u)) {
                    u32 rn = (((wm << 2u) + mi + 1u) << 4u) + a_ld_r;
                    mma::ldmatrix_x4(af[(mi + 1u) & 1u],
                                     &sm.a_q[st][kh][rn][mx4_swiz16(rn, cb | half_c)]);
                }
                if ((m_mask >> mi) & 1u) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        mx4_mma_bid(acc[mi][ni], af[mi & 1u], bw[ni], sa[mi], swp[ni], u16(sb));
                    }
                }
            }
        }
    };
    mx4_s3_loop(p.k_steps, issue, comp);
    mx4_gu96_epi128(sm.ep, acc, &sm.epi, m_mask);
}

extern "C" __global__ __launch_bounds__(DS41_MX4_PL_THR, DS41_MX4_PL_MB) void
ds41_mx4_guq_bn96p(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32 stride, u32 repeat, float lim) {
    extern __shared__ u32 sm_raw[];
    constexpr u32 ST = (DS41_MX4_GU_BM == 64u) ? 2u : 3u;
    auto& sm = *reinterpret_cast<mx4_smem_pl<ST, DS41_MX4_GU_BM>*>(sm_raw);
    Mx4GuTile tile;
    if (!mx4_gu_q_setup<DS41_MX4_GU_BM, 96u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                             stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    auto p = mx4_pl_init(threadIdx.x, k, stride, tile, wg, wu, x_s, sm.rows, sm.a_s);
#if DS41_MX4_GU_BM == 64u
    mx4_guq_bn96p64_body(x_q, k, tile, p, sm);
#else
    mx4_guq_bn96p128_body(x_q, k, tile, p, sm);
#endif
}

#elif defined(TESSERA_CUDA)
extern "C" __global__ void ds41_mx4_guq_bn96p(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*, u32,
    u32, u32, u32, float) {}
#endif
