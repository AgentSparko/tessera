// Resident-weight BN=128/256 unpacked down_proj kernel with BM=64/128 2-stage 1-sync tiling.
#if defined(TESSERA_CUDA)
constexpr u32 DS41_MX4_DMR_CAP = 1024u;
#endif
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#ifndef DS41_MX4_DMIX_EVICT
#define DS41_MX4_DMIX_EVICT 0u
#endif
#ifndef DS41_MX4_DMR_BM
#define DS41_MX4_DMR_BM 128u
#endif
#ifndef DS41_MX4_DMHQ_SPLIT
#define DS41_MX4_DMHQ_SPLIT 0u
#endif
constexpr u32 DS41_MX4_THR_R256 = 512u;
constexpr u32 DS41_MX4_THR_R128 = 256u;
constexpr u32 DS41_MX4_HQ_MB64 = 2u;

static __device__ __forceinline__ u64 mx4_evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint4 mx4_ld_evict4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

template <u32 BM, bool SORTED_X>
static __device__ __forceinline__ void mx4_fill_rows(
    u32 (&rows)[BM], const u32* perm, u32 start, u32 n_tok, u32 m0, u32 repeat, u32 shift) {
    if (threadIdx.x < BM) {
        u32 t = m0 + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            if constexpr (SORTED_X) r = start + t;
            else { u32 p = perm[start + t]; r = shift < 32u ? (p >> shift) : (p / repeat); }
        }
        rows[threadIdx.x] = r;
    }
    prim::block_sync();
}

static __device__ __forceinline__ u64 mx4_norm_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ u32 mx4_dmr_swiz(u32 wr, u32 kb) {
    return (kb ^ ((wr >> 2u) & 1u)) << 2u;
}

static __device__ __forceinline__ u32 mx4_swiz8(u32 r, u32 c16) {
    return (c16 ^ ((r >> 2u) & 1u)) << 2u;
}

// Repacks a 16B K-block for `ldmatrix.m8n8.x4` B-fragment unpack.
static __device__ __forceinline__ uint4 mx4_dmr_pack_ldsm(uint4 q) {
    return make_uint4(
        __byte_perm(q.x, q.z, 0x5410u), __byte_perm(q.x, q.z, 0x7632u),
        __byte_perm(q.y, q.w, 0x5410u), __byte_perm(q.y, q.w, 0x7632u));
}

// Unpacks one `ldmatrix_x4` word into MXFP4 MMA B-fragment pair.
static __device__ __forceinline__ void mx4_dmr_b_frag(u32 q, u32 b[2]) {
    u32 s_lo = (q << 2u) & 0x3C3C3C3Cu, s_hi = (q >> 2u) & 0x3C3C3C3Cu;
    b[0] = __byte_perm(s_lo, s_hi, 0x5140u);
    b[1] = __byte_perm(s_lo, s_hi, 0x7362u);
}

static __device__ __forceinline__ u32 mx4_div_tk(u32 p, u32 top_k) {
    if (top_k == 10u) return static_cast<u32>((u64(p) * 0xCCCCCCCDull) >> 35u);
    if (top_k == 6u) return static_cast<u32>((u64(p) * 0xAAAAAAABull) >> 34u);
    if (top_k == 1u) return p;
    return p / top_k;
}

struct alignas(16) Mx4DmrMeta {
    const u8* x_q;
    const u8* x_s;
    const void* gates;
    const u32* perm;
    u16* out_ptr;
    u64 x_pol;
    u32 start, n_tok, n0, n, k, k_blks, repeat, shift, g_bf16, top_k;
};

template <u32 BN>
struct alignas(16) mx4_smem_dmr {
    static constexpr u32 BM = u32(DS41_MX4_DMR_BM);
    static constexpr u32 BK_BLKS = (BM == 64u || BN == 256u) ? 2u : 1u;
    union {
        u32 w_raw[BN * 77u];
        struct {
            u32 w_q[BN][72];
            u8 w_s[BN][20];
        };
    };
    union {
        struct {
            u32 a_q[2][BM][8u * BK_BLKS];
            union {
                u16 a_s[2][BM];
                u8 a_s8[2][BM][2];
                u8 a_s_all[BM == 64u ? 64u : 1u][20];
            };
        };
        struct {
            u16 ep_bf16[32][BN + 8u];
            float ep_g[BM];
        };
    };
    u32 rows[BM];
    Mx4DmrMeta meta;
};
static_assert(sizeof(mx4_smem_dmr<256u>) <= 97024u, "dmr256 smem");
static_assert(sizeof(mx4_smem_dmr<128u>) <= 49408u, "dmr128 smem");

// Loads packed MXFP4 tile and unpacks to planar layout.
template <u32 BN>
static __device__ __forceinline__ void mx4_dmr_unpack(
    mx4_smem_dmr<BN>& sm, const u8* wb0, u32 k_blks, u32 rb, u64 w_pol) {
    constexpr u32 THR = BN << 1u;
    u32 tid = threadIdx.x, rem0 = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull);
    u32 tot_b = rem0 + BN * rb, n_v4 = (tot_b + 15u) >> 4u;
    const u8* base_a = wb0 - rem0;
    for (u32 i = tid; i + 1u < n_v4; i += THR)
        *reinterpret_cast<uint4*>(&sm.w_raw[i << 2u]) = mx4_ld_evict4(base_a + (u64(i) << 4u), w_pol);
    if (tid == 0u) {
        u32 last = n_v4 - 1u, nb = tot_b - (last << 4u);
        u8* dst = reinterpret_cast<u8*>(&sm.w_raw[last << 2u]);
        for (u32 j = 0u; j < nb; j++) dst[j] = __ldg(base_a + (u64(last) << 4u) + j);
    }
    prim::block_sync();
    const u8* w8 = reinterpret_cast<const u8*>(sm.w_raw);
    uint4 qv[9];
    u8 sv[9];
    u32 d_wr = THR / k_blks, d_kb = THR - d_wr * k_blks;
    u32 wr0 = tid / k_blks, kb0 = tid - wr0 * k_blks;
    auto step_bk = [&](u32& wr, u32& kb) {
        kb += d_kb;
        if (kb >= k_blks) { kb -= k_blks; wr++; }
        wr += d_wr;
    };
    u32 wr = wr0, kb = kb0;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            u32 bo = rem0 + wr * rb + kb * DS41_MX4_BLK_B, p0 = bo + 1u, wi = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sm.w_raw[wi], r1 = sm.w_raw[wi + 1u], r2 = sm.w_raw[wi + 2u], r3 = sm.w_raw[wi + 3u];
            sv[j] = w8[bo];
            qv[j] = sh ? make_uint4(__funnelshift_r(r0, r1, sh), __funnelshift_r(r1, r2, sh),
                                    __funnelshift_r(r2, r3, sh), __funnelshift_r(r3, sm.w_raw[wi + 4u], sh))
                       : make_uint4(r0, r1, r2, r3);
        }
        step_bk(wr, kb);
    }
    prim::block_sync();
    wr = wr0;
    kb = kb0;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_ldsm(qv[j]);
            sm.w_s[wr][kb] = sv[j];
        }
        step_bk(wr, kb);
    }
    prim::block_sync();
}

// Loads planar MXFP4 tile directly into swizzled shared layout.
template <u32 BN>
static __device__ __forceinline__ void mx4_dmr_load_planar(
    mx4_smem_dmr<BN>& sm, const u8* wq0, const u8* ws0, u32 k_blks, u64 w_pol) {
    constexpr u32 THR = BN << 1u, THR_SH = (BN == 256u) ? 9u : 8u;
    u32 tid = threadIdx.x;
    u32 d_wr = THR / k_blks, d_kb = THR - d_wr * k_blks;
    u32 wr = tid / k_blks, kb = tid - wr * k_blks;
#pragma unroll
    for (u32 j = 0u; j < 9u; j++) {
        if (wr < BN) {
            u32 i = tid + (j << THR_SH);
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) =
                mx4_dmr_pack_ldsm(mx4_ld_evict4(wq0 + (u64(i) << 4u), w_pol));
            sm.w_s[wr][kb] = __ldg(ws0 + i);
        }
        kb += d_kb;
        if (kb >= k_blks) { kb -= k_blks; wr++; }
        wr += d_wr;
    }
    prim::block_sync();
}

// Reads threadIdx.x without hoisting across register-heavy loops.
static __device__ __forceinline__ u32 mx4_fresh_tid() {
    u32 t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// Runs one K-block MMA step with hoisted MXFP4 B-fragments.
template <u32 A_STRIDE, u32 WS_STRIDE>
static __device__ __forceinline__ void mx4_dm64_mma_sub(
    const u32 (*a_q)[A_STRIDE], const u8 (*a_s)[20], const u32* wq_ptr, const u8 (*w_s)[WS_STRIDE],
    u32 wm, u32 wn, u32 g, u32 a_ld_r, u32 half_c, u32 sa_off, u32 m_mask, u32 a_pair_off,
    u32 sub, u32 kbi, u32 ws_col, float acc[2][4][4]) {
    u32 wq_raw[4], b_w[4][2], sw_v[4], af[4];
    mma::ldmatrix_x4(wq_raw, wq_ptr);
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        sw_v[ni] = u32(w_s[(wn << 5u) + (ni << 3u) + g][ws_col]);
        mx4_dmr_b_frag(wq_raw[ni], b_w[ni]);
    }
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 r0 = (((wm << 1u) + mi) << 4u) + a_ld_r;
            mma::ldmatrix_x4(af, &a_q[r0][a_pair_off | mx4_swiz16(r0, (sub << 1u) | half_c)]);
            u32 sa = u32(a_s[(((wm << 1u) + mi) << 4u) + sa_off][kbi]);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                mma::mma_mx8_mx4(acc[mi][ni], af, b_w[ni], sa, sw_v[ni]);
            }
        }
    }
}

// Writes scaled BF16 epilogue tiles with global bf16x2 reductions.
template <u32 BN, u32 MI>
static __device__ __forceinline__ void mx4_dmr_emit_ep(
    u16 (&ep_bf16)[32][BN + 8u], const u32* rows, const float* ep_g, const float acc[MI][4][4],
    u16* out_ptr, u32 m0, u32 n0, u32 n, u32 n_tok, u32 m_mask, bool more_iters) {
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    u32 te = mx4_fresh_tid(), warp = te >> 5u, lane = te & 31u;
    u32 wm_e = warp >> WN_SH, wn = warp & WN_MSK, g = lane >> 2u, t4 = lane & 3u;
    bool v4_ok = (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (m0 + (mi << 4u) >= n_tok) break;
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm_e << 4u) + g, lm = (((wm_e * MI) + mi) << 4u) + g, t_r0 = m0 + lm;
            bool ok0 = t_r0 < n_tok, ok1 = t_r0 + 8u < n_tok;
            float g0 = ep_g[lm], g1 = ep_g[lm + 8u];
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                if (ok0) *reinterpret_cast<u32*>(&ep_bf16[lr0][c]) = mma::f32x2_to_bf16x2(acc[mi][ni][0] * g0, acc[mi][ni][1] * g0);
                if (ok1) *reinterpret_cast<u32*>(&ep_bf16[lr0 + 8u][c]) = mma::f32x2_to_bf16x2(acc[mi][ni][2] * g1, acc[mi][ni][3] * g1);
            }
        }
        prim::block_sync();
        mx4_red_ep_bf16<BN, MI, true>(ep_bf16, out_ptr, nullptr, rows, 0u, n_tok,
                                      m0, n0, n, 1u, warp, lane, mi, v4_ok);
        if (mi + 1u < MI || more_iters) prim::block_sync();
    }
}

template <u32 BN, bool SORTED_X>
static __device__ __forceinline__ void mx4_dmr_loop(mx4_smem_dmr<BN>& sm) {
    constexpr u32 BM = u32(DS41_MX4_DMR_BM), MI = BM >> 5u, WM_SH = (BM == 128u) ? 6u : 5u;
    constexpr u32 BK_BLKS = (BM == 64u || BN == 256u) ? 2u : 1u;
    constexpr u32 A_THR = (BM == 64u) ? 256u : ((BN == 256u) ? 512u : 256u);
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    constexpr bool EV_X = (DS41_MX4_DMIX_EVICT >= 1u) || (BM == 64u);
    const volatile Mx4DmrMeta* mp = &sm.meta;
    u32 tid = threadIdx.x;
    auto a_dst = [&](u32 st) -> u32* {
        u32 lr = (BK_BLKS == 2u) ? (tid >> 2u) : (tid >> 1u);
        u32 c16 = (BK_BLKS == 2u) ? (tid & 3u) : (tid & 1u);
        return &sm.a_q[st][lr][(BK_BLKS == 2u) ? mx4_swiz16(lr, c16) : mx4_swiz8(lr, c16)];
    };
    for (u32 m0 = 0u; m0 < mp->n_tok; m0 += BM) {
        if constexpr (!SORTED_X) {
            mx4_fill_rows<BM, false>(
                sm.rows, mp->perm, mp->start, mp->n_tok, m0, mp->repeat, mp->shift);
        }
        u32 wm = (tid >> 5u) >> WN_SH, e_ntok = mp->n_tok;
        u32 wm0 = m0 + (wm << WM_SH), m_mask = 0u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if (wm0 + (mi << 4u) < e_ntok) m_mask |= (1u << mi);
        }
        auto src_row = [&](u32 lr) -> u32 {
            if constexpr (SORTED_X) {
                return (m0 + lr < mp->n_tok) ? (mp->start + m0 + lr) : 0xFFFFFFFFu;
            } else {
                return sm.rows[lr];
            }
        };
        const u8* a_base = nullptr;
        {
            u32 ta = mx4_fresh_tid();
            if (ta < A_THR) {
                u32 lr = (BK_BLKS == 2u) ? (ta >> 2u) : (ta >> 1u);
                u32 c16 = (BK_BLKS == 2u) ? (ta & 3u) : (ta & 1u);
                u32 sr = src_row(lr);
                if (sr != 0xFFFFFFFFu) a_base = mp->x_q + u64(sr) * mp->k + (c16 << 4u);
            }
        }
        float acc[MI][4][4] = {};
        auto run_mma = [&](u32 kb, u32 st) {
            if (m_mask == 0u) return;
            u32 warp = tid >> 5u, lane = tid & 31u, wm = warp >> WN_SH, wn = warp & WN_MSK;
            u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
            u32 sa_off = g + ((t4 & 1u) << 3u), wr_ld = (wn << 5u) + lane;
            auto run_sub = [&](u32 kb, u32 st, u32 sub) {
                u32 kbi = kb + sub;
                if constexpr (BM == 64u) {
                    mx4_dm64_mma_sub<8u * BK_BLKS, 20u>(
                        sm.a_q[st], sm.a_s_all, &sm.w_q[wr_ld][mx4_dmr_swiz(wr_ld, kbi)], sm.w_s,
                        wm, wn, g, a_ld_r, half_c, sa_off, m_mask, 0u, sub, kbi, kbi, acc);
                } else {
                    u32 wq_raw[4], af[4];
                    mma::ldmatrix_x4(wq_raw, &sm.w_q[wr_ld][mx4_dmr_swiz(wr_ld, kbi)]);
#pragma unroll
                    for (u32 mi = 0u; mi < 4u; mi++) {
                        if ((m_mask >> mi) & 1u) {
                            u32 r0 = (((wm << 2u) + mi) << 4u) + a_ld_r;
                            u32 ac = (BK_BLKS == 2u) ? mx4_swiz16(r0, (sub << 1u) | half_c)
                                                     : mx4_swiz8(r0, half_c);
                            mma::ldmatrix_x4(af, &sm.a_q[st][r0][ac]);
                            u32 sa = u32(sm.a_s8[st][(((wm << 2u) + mi) << 4u) + sa_off][sub]);
#pragma unroll
                            for (u32 ni = 0u; ni < 4u; ni++) {
                                u32 bw[2];
                                mx4_dmr_b_frag(wq_raw[ni], bw);
                                u32 sw = u32(sm.w_s[(wn << 5u) + (ni << 3u) + g][kbi]);
                                mma::mma_mx8_mx4(acc[mi][ni], af, bw, sa, sw);
                            }
                        }
                    }
                }
            };
            if constexpr (BM == 64u) {
#pragma unroll
                for (u32 sub = 0u; sub < 2u; sub++) run_sub(kb, st, sub);
            } else {
#pragma unroll 1
                for (u32 sub = 0u; sub < BK_BLKS; sub++) run_sub(kb, st, sub);
            }
        };
        u32 k_blks = mp->k_blks;
        if constexpr (BM == 64u) {
            u64 x_pol = mp->x_pol;
            const u8* x_s = mp->x_s;
            constexpr u32 AS_SH = (BN == 256u) ? 3u : 2u, AS_ST = 1u << AS_SH;
            uint4 rx = make_uint4(0u, 0u, 0u, 0u);
            if (k_blks > 0u) {
                if (tid < A_THR && a_base) rx = mx4_ld_evict4(a_base, x_pol);
                u32 sr_l = tid >> AS_SH, sr = src_row(sr_l);
                for (u32 c = tid & (AS_ST - 1u); c < k_blks; c += AS_ST) {
                    sm.a_s_all[sr_l][c] = (sr != 0xFFFFFFFFu) ? __ldg(x_s + u64(sr) * k_blks + c) : 127u;
                }
                if (tid < A_THR) *reinterpret_cast<uint4*>(a_dst(0u)) = rx;
                prim::block_sync();
            }
            for (u32 kb = 0u, st = 0u; kb < k_blks; kb += 2u, st ^= 1u) {
                bool has_nxt = (kb + 2u) < k_blks;
                if (has_nxt && tid < A_THR) {
                    rx = a_base ? mx4_ld_evict4(a_base + (u64(kb + 2u) << 5u), x_pol)
                                : make_uint4(0u, 0u, 0u, 0u);
                }
                run_mma(kb, st);
                if (has_nxt) {
                    if (tid < A_THR) *reinterpret_cast<uint4*>(a_dst(st ^ 1u)) = rx;
                    prim::block_sync();
                }
            }
        } else {
            auto ld_as = [&](u32 kb) -> u16 {
                u32 sr = src_row(tid);
                if (sr == 0xFFFFFFFFu) return (BK_BLKS == 2u) ? u16(0x7F7Fu) : u16(0x007Fu);
                const u8* p = mp->x_s + u64(sr) * mp->k_blks + kb;
                if constexpr (BK_BLKS == 2u) return __ldg(reinterpret_cast<const u16*>(p));
                else return u16(__ldg(p));
            };
            if constexpr (EV_X) {
                if (k_blks > 0u) {
                    if (tid < A_THR) {
                        *reinterpret_cast<uint4*>(a_dst(0u)) =
                            a_base ? mx4_ld_evict4(a_base, mp->x_pol) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (tid < BM) sm.a_s[0][tid] = ld_as(0u);
                    prim::block_sync();
                }
#pragma unroll 1
                for (u32 kb = 0u; kb < k_blks; kb += BK_BLKS) {
                    u32 st = (BK_BLKS == 2u) ? ((kb >> 1u) & 1u) : (kb & 1u);
                    bool has_nxt = (kb + BK_BLKS) < k_blks;
                    uint4 x_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (has_nxt) {
                        if (tid < A_THR && a_base) {
                            x_nxt = mx4_ld_evict4(a_base + (u64(kb + BK_BLKS) << 5u), mp->x_pol);
                        }
                        if (tid < BM) sm.a_s[st ^ 1u][tid] = ld_as(kb + BK_BLKS);
                    }
                    run_mma(kb, st);
                    if (has_nxt) {
                        if (tid < A_THR) *reinterpret_cast<uint4*>(a_dst(st ^ 1u)) = x_nxt;
                        prim::block_sync();
                    }
                }
            } else {
                auto load_a = [&](u32 kb, u32 st) {
                    if (tid < A_THR) {
                        matmul::cp16(a_dst(st),
                                     a_base ? (a_base + (u64(kb) << 5u)) : mp->x_q,
                                     a_base != nullptr);
                        matmul::cp_commit();
                    }
                    if (tid < BM) sm.a_s[st][tid] = ld_as(kb);
                };
                if (k_blks > 0u) load_a(0u, 0u);
#pragma unroll 1
                for (u32 kb = 0u; kb < k_blks; kb += BK_BLKS) {
                    u32 st = (BK_BLKS == 2u) ? ((kb >> 1u) & 1u) : (kb & 1u);
                    if (tid < A_THR) matmul::cp_wait0();
                    prim::block_sync();
                    if (kb + BK_BLKS < k_blks) load_a(kb + BK_BLKS, st ^ 1u);
                    run_mma(kb, st);
                }
            }
        }
        prim::block_sync();
        u32 te = mx4_fresh_tid();
        if (te < BM) {
            u32 tr = m0 + te;
            if (tr < mp->n_tok) {
                u32 p = __ldg(mp->perm + mp->start + tr);
                sm.rows[te] = mx4_div_tk(p, mp->top_k);
                sm.ep_g[te] = mx4_ld_g(mp->gates, p, mp->g_bf16);
            } else {
                sm.rows[te] = 0u;
                sm.ep_g[te] = 0.0f;
            }
        }
        prim::block_sync();
        u32 n_tok = mp->n_tok;
        mx4_dmr_emit_ep<BN, MI>(sm.ep_bf16, sm.rows, sm.ep_g, acc, mp->out_ptr, m0, mp->n0,
                                mp->n, n_tok, m_mask, m0 + BM < n_tok);
    }
}

template <u32 BN, bool SORTED_X, bool PLANAR = false>
static __device__ __forceinline__ void mx4_dmr_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode, mx4_smem_dmr<BN>& sm) {
    if (repeat == 0u) { mx4_init_out<false>(out_ptr, bias, bias_mode, k, n); return; }
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    constexpr u32 DEF_GN = (BN == 128u) ? 4u : 2u;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN)
                                     : ((total_m <= 512u) ? DEF_GN : (DEF_GN >> 1u));
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_tiles - ng * gn, gn), mt = rem / gn_size, in_g = rem - mt * gn_size;
    u32 n_tile = ng * gn + in_g, e = tile_meta[1u + 2u * mt], m_base = tile_meta[2u + 2u * mt];
    u32 start0 = offsets[e], e_tok = offsets[e + 1u] - start0;
    if (m_base >= e_tok) return;
    constexpr u32 N_SH = (BN == 256u) ? 8u : 7u;
    u32 n0 = n_tile << N_SH, k_blks = k >> 5u;
    u32 shift = SORTED_X ? 0u : (((repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u);
    if (threadIdx.x == 0u) {
        u64 x_pol = (DS41_MX4_DMIX_EVICT >= 1u || in_g + 1u >= gn_size) ? mx4_evict_pol() : mx4_norm_pol();
        sm.meta = {x_q, x_s, gates, perm, static_cast<u16*>(out_ptr), x_pol,
                   start0 + m_base, min(e_tok - m_base, DS41_MX4_DMR_CAP),
                   n0, n, k, k_blks, repeat, shift, g_bf16, top_k};
    }
    {
        constexpr bool EV_W = (DS41_MX4_DMIX_EVICT >= 2u);
        u64 w_pol = (!EV_W && gn > 1u && m_base + DS41_MX4_DMR_CAP < e_tok) ? mx4_norm_pol() : mx4_evict_pol();
        if constexpr (PLANAR) {
            u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), r0 = u64(w_off + n0);
            u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
            mx4_dmr_load_planar<BN>(
                sm, w0 + exp_off + r0 * q_rb, w0 + exp_off + u64(stride) * q_rb + r0 * s_rb, k_blks,
                w_pol);
        } else {
            u32 rb = k_blks * DS41_MX4_BLK_B;
            const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * u64(rb);
            mx4_dmr_unpack<BN>(sm, wb0, k_blks, rb, w_pol);
        }
    }
    mx4_dmr_loop<BN, SORTED_X>(sm);
}

struct alignas(16) Mx4HqMeta {
    const u8* wq_exp;
    const u8* ws_exp;
    u16* out_ptr;
    u64 w_pol, q_rb, s_rb;
    u32 n_base, n_end, n, k_blks, w_off, m0, n_tok, m_mask;
};

template <u32 BM, u32 BN_SUB>
struct alignas(16) mx4_smem_dmhq {
    u32 a_q[BM][144];
    u8 a_s[BM][20];
    union {
        struct {
            u32 w_q[2][BN_SUB][8];
            u8 w_s[2][BN_SUB][2];
        };
        u16 ep_bf16[32][BN_SUB + 8u];
    };
    u32 rows[BM];
    float ep_g[BM];
    Mx4HqMeta meta;
};
static_assert(sizeof(mx4_smem_dmhq<64u, 128u>) <= 48128u, "dmhq64 smem");

// H_q-resident planar down_proj streaming W across N-panels.
template <u32 BM, u32 BN_SUB, bool SORTED_X>
static __device__ __forceinline__ void mx4_dmhq_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode,
    mx4_smem_dmhq<BM, BN_SUB>& sm) {
    if (repeat == 0u) { mx4_init_out<false>(out_ptr, bias, bias_mode, k, n); return; }
    constexpr u32 M_SPLIT = (BM == 64u && DS41_MX4_DMHQ_SPLIT != 0u) ? 2u : 1u;
    u32 total_m = tile_meta[0] * M_SPLIT;
    if (blockIdx.y >= total_m) return;
    u32 n_stripes = gridDim.x, linear = blockIdx.y * n_stripes + blockIdx.x;
    constexpr u32 DEF_GN = (M_SPLIT == 2u) ? 5u : 10u;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? min(u32(DS41_MX4_DMIX_GN), n_stripes)
                                     : min(DEF_GN, n_stripes);
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_stripes - ng * gn, gn), mt = rem / gn_size, in_g = rem - mt * gn_size;
    u32 stripe = ng * gn + in_g;
    u32 raw_m = (M_SPLIT == 2u) ? (mt >> 1u) : mt;
    u32 sub_m = (M_SPLIT == 2u) ? ((mt & 1u) << 6u) : 0u;
    u32 e = tile_meta[1u + 2u * raw_m], m0 = tile_meta[2u + 2u * raw_m] + sub_m;
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start;
    if (m0 >= n_tok) return;
    u32 stripe_cols = (((n + n_stripes - 1u) / n_stripes) + BN_SUB - 1u) & ~(BN_SUB - 1u);
    u32 n_base = stripe * stripe_cols, n_end = min(n_base + stripe_cols, n);
    if (n_base >= n_end) return;

    u32 shift = SORTED_X ? 0u : (((repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u);
    if constexpr (!SORTED_X) {
        mx4_fill_rows<BM, false>(sm.rows, perm, start, n_tok, m0, repeat, shift);
    }
    u32 tid = threadIdx.x, k_blks = k >> 5u, k_pairs = k_blks >> 1u;
    u32 lr = tid >> 2u, c16 = tid & 3u;
    u32 sr = SORTED_X ? ((m0 + lr < n_tok) ? (start + m0 + lr) : 0xFFFFFFFFu) : sm.rows[lr];
    bool r_ok = (sr != 0xFFFFFFFFu);
    const u8* a_base = r_ok ? (x_q + u64(sr) * u64(k) + (u64(c16) << 4u)) : x_q;
    u32 a_sw = mx4_swiz16(lr, c16);
    for (u32 pair = 0u; pair < k_pairs; pair++) {
        matmul::cp16(&sm.a_q[lr][(pair << 4u) | a_sw], a_base + (u64(pair) << 6u), r_ok);
    }
    matmul::cp_commit();
    const u8* xs_row = r_ok ? (x_s + u64(sr) * u64(k_blks)) : nullptr;
    for (u32 c = c16; c < k_blks; c += 4u) {
        sm.a_s[lr][c] = xs_row ? __ldg(xs_row + c) : 127u;
    }
    if constexpr (!SORTED_X) prim::block_sync();
    if (tid < BM) {
        u32 tr = m0 + tid;
        if (tr < n_tok) {
            u32 p = __ldg(perm + start + tr);
            sm.rows[tid] = mx4_div_tk(p, top_k);
            sm.ep_g[tid] = mx4_ld_g(gates, p, g_bf16);
        } else {
            sm.rows[tid] = 0u;
            sm.ep_g[tid] = 0.0f;
        }
    }
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    bool share_w = (DS41_MX4_DMIX_EVICT < 2u) && (m0 + BM < n_tok);
    u64 w_pol = share_w ? mx4_norm_pol() : mx4_evict_pol();
    const u8* wq_e = w0 + exp_off;
    const u8* ws_e = wq_e + u64(stride) * q_rb;
    if (tid == 0u) {
        sm.meta = {wq_e, ws_e, static_cast<u16*>(out_ptr),
                   w_pol, q_rb, s_rb, n_base, n_end, n, k_blks, w_off, m0, n_tok, 0u};
    }
    if (k_blks > 0u) {
        u32 wr0 = tid >> 1u, wc0 = tid & 1u;
        uint4 rw0 = mx4_ld_evict4(wq_e + u64(w_off + n_base + wr0) * q_rb + (u64(wc0) << 4u), w_pol);
        u16 rs0 = (tid < BN_SUB)
            ? __ldg(reinterpret_cast<const u16*>(ws_e + u64(w_off + n_base + tid) * s_rb))
            : u16(0x7F7Fu);
        *reinterpret_cast<uint4*>(&sm.w_q[0][wr0][mx4_dmr_swiz(wr0, wc0)]) = mx4_dmr_pack_ldsm(rw0);
        if (tid < BN_SUB) *reinterpret_cast<u16*>(&sm.w_s[0][tid][0]) = rs0;
    }
    matmul::cp_wait0();
    prim::block_sync();

    constexpr u32 MI = BM >> 5u, WM_SH = (BM == 128u) ? 6u : 5u;
    constexpr u32 WN_SH = (BN_SUB == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    const volatile Mx4HqMeta* mp = &sm.meta;
    u32 n_lim = mp->n_end;
    for (u32 n0 = mp->n_base; n0 < n_lim; n0 += BN_SUB) {
        u32 t = mx4_fresh_tid(), wr = t >> 1u, wc = t & 1u;
        u32 kb_tot = mp->k_blks, w_sw = mx4_dmr_swiz(wr, wc);
        u64 q_rb = mp->q_rb, s_rb = mp->s_rb, w_pol = mp->w_pol;
        const u8* wq_row = mp->wq_exp + u64(mp->w_off + n0 + wr) * q_rb + (u64(wc) << 4u);
        const u8* ws_row = (t < BN_SUB) ? (mp->ws_exp + u64(mp->w_off + n0 + t) * s_rb) : nullptr;
        auto ld_w = [&](u32 kb, uint4& rw, u16& rs) {
            rw = mx4_ld_evict4(wq_row + (u64(kb) << 4u), w_pol);
            if (ws_row) rs = __ldg(reinterpret_cast<const u16*>(ws_row + kb));
        };
        auto st_w = [&](u32 st, uint4 rw, u16 rs) {
            *reinterpret_cast<uint4*>(&sm.w_q[st][wr][w_sw]) = mx4_dmr_pack_ldsm(rw);
            if (ws_row) *reinterpret_cast<u16*>(&sm.w_s[st][t][0]) = rs;
        };
        u32 warp = t >> 5u, lane = t & 31u, wm = warp >> WN_SH, wn = warp & WN_MSK;
        u32 wm0 = mp->m0 + (wm << WM_SH), e_ntok = mp->n_tok, m_mask = 0u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if (wm0 + (mi << 4u) < e_ntok) m_mask |= (1u << mi);
        }
        float acc[MI][4][4] = {};
        uint4 rw = make_uint4(0u, 0u, 0u, 0u);
        u16 rs = 0x7F7Fu;
        u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
        u32 sa_off = g + ((t4 & 1u) << 3u), wr_ld = (wn << 5u) + lane;
#pragma unroll 1
        for (u32 kb = 0u, st = 0u; kb < kb_tot; kb += 2u, st ^= 1u) {
            bool has_nxt = (kb + 2u) < kb_tot;
            if (has_nxt) ld_w(kb + 2u, rw, rs);
            if (m_mask != 0u) {
                u32 pair_off = (kb >> 1u) << 4u;
#pragma unroll
                for (u32 sub = 0u; sub < 2u; sub++) {
                    mx4_dm64_mma_sub<144u, 2u>(
                        sm.a_q, sm.a_s, &sm.w_q[st][wr_ld][mx4_dmr_swiz(wr_ld, sub)], sm.w_s[st],
                        wm, wn, g, a_ld_r, half_c, sa_off, m_mask, pair_off, sub, kb + sub, sub,
                        acc);
                }
            }
            if (has_nxt) {
                st_w(st ^ 1u, rw, rs);
                prim::block_sync();
            }
        }
        bool has_nxt_n = (n0 + BN_SUB) < n_lim;
        if (has_nxt_n && kb_tot > 0u) {
            rw = mx4_ld_evict4(wq_row + u64(BN_SUB) * q_rb, w_pol);
            if (ws_row) rs = __ldg(reinterpret_cast<const u16*>(ws_row + u64(BN_SUB) * s_rb));
        }
        prim::block_sync();
        mx4_dmr_emit_ep<BN_SUB, MI>(sm.ep_bf16, sm.rows, sm.ep_g, acc, mp->out_ptr, mp->m0, n0,
                                    mp->n, mp->n_tok, m_mask, has_nxt_n);
        if (has_nxt_n && kb_tot > 0u) {
            st_w(0u, rw, rs);
            prim::block_sync();
        }
    }
}
#endif
