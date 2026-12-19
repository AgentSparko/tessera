// Resident-weight BN=128/256 unpacked down_proj kernel with split-M tiling.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#ifndef DS41_MX4_DMIX_EVICT
#define DS41_MX4_DMIX_EVICT 0u
#endif
constexpr u32 DS41_MX4_THR_R256 = 512u;
constexpr u32 DS41_MX4_THR_R128 = 256u;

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

static __device__ __forceinline__ u32 mx4_div_tk(u32 p, u32 top_k) {
    if (top_k == 6u) return static_cast<u32>((u64(p) * 0xAAAAAAABull) >> 34u);
    return p / top_k;
}

template <u32 BN>
struct alignas(16) mx4_smem_dmr {
    union {
        u32 w_raw[BN * 77u];
        struct { u32 w_q[BN][72]; u8 w_s[BN][20]; };
    };
    union {
        struct { u32 a_q[2][64][16]; u8 a_s[64][20]; };
        struct { u16 ep_bf16[32][BN + 8u]; u32 ep_tok[64]; float ep_g[64]; };
    };
    u32 rows[64];
};
static_assert(sizeof(mx4_smem_dmr<256u>) <= 96768u, "dmr256 smem");
static_assert(sizeof(mx4_smem_dmr<128u>) <= 49152u, "dmr128 smem");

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
            *reinterpret_cast<uint4*>(&sm.w_q[wr][mx4_dmr_swiz(wr, kb)]) = qv[j];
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
                mx4_ld_evict4(wq0 + (u64(i) << 4u), w_pol);
            sm.w_s[wr][kb] = __ldg(ws0 + i);
        }
        kb += d_kb;
        if (kb >= k_blks) { kb -= k_blks; wr++; }
        wr += d_wr;
    }
    prim::block_sync();
}

template <u32 BN, bool SORTED_X>
static __device__ __forceinline__ void mx4_dmr_loop(
    mx4_smem_dmr<BN>& sm, const u8* x_q, const u8* x_s, const void* gates, const u32* perm,
    u16* out_ptr, u32 start, u32 n_tok, u32 n0, u32 n, u32 k, u32 k_blks, u32 repeat, u32 shift,
    u32 g_bf16, u32 top_k, u64 x_pol) {
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    constexpr u32 AS_SH = (BN == 256u) ? 3u : 2u, AS_ST = 1u << AS_SH;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> WN_SH, wn = warp & WN_MSK;
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), t_word = t4 >> 1u, t_sh = (t4 & 1u) << 4u;
    bool v4_ok = (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
    for (u32 m0 = 0u; m0 < n_tok; m0 += 64u) {
        if constexpr (!SORTED_X) {
            mx4_fill_rows<64u, false>(sm.rows, perm, start, n_tok, m0, repeat, shift);
        }
        u32 wm0 = m0 + (wm << 5u), m_mask = (wm0 < n_tok ? 1u : 0u) | ((wm0 + 16u < n_tok) ? 2u : 0u);
        float acc[2][4][4] = {};
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
        auto src_row = [&](u32 lr) -> u32 {
            if constexpr (SORTED_X) return (m0 + lr < n_tok) ? (start + m0 + lr) : 0xFFFFFFFFu;
            else return sm.rows[lr];
        };
        auto load_a = [&](u32 kb) {
            if (BN == 128u || tid < 256u) {
                u32 sr = src_row(tid >> 2u);
                rx0 = (sr != 0xFFFFFFFFu)
                    ? mx4_ld_evict4(x_q + u64(sr) * k + u64((kb << 5u) + ((tid & 3u) << 4u)), x_pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto commit_a = [&](u32 st) {
            if (BN == 128u || tid < 256u)
                *reinterpret_cast<uint4*>(&sm.a_q[st][tid >> 2u][mx4_swiz16(tid >> 2u, tid & 3u)]) = rx0;
            prim::block_sync();
        };
        load_a(0u);
        {
            u32 sr_l = tid >> AS_SH, sr = src_row(sr_l);
            for (u32 c = tid & (AS_ST - 1u); c < k_blks; c += AS_ST) {
                sm.a_s[sr_l][c] = (sr != 0xFFFFFFFFu) ? __ldg(x_s + u64(sr) * k_blks + c) : 127u;
            }
        }
        commit_a(0u);
        for (u32 kb = 0u, st = 0u; kb < k_blks; kb += 2u) {
            bool hn = (kb + 2u < k_blks);
            if (hn) load_a(kb + 2u);
            if (m_mask != 0u) {
#pragma unroll
                for (u32 sb = 0u; sb < 2u; sb++) {
                    u32 a_frag[2][4], sa[2], bidx = kb + sb, qbase = mx4_dmr_swiz(g, bidx) + t_word;
#pragma unroll
                    for (u32 mi = 0u; mi < 2u; mi++) if ((m_mask >> mi) & 1u) {
                        u32 mb = ((wm << 1u) + mi) << 4u, r0 = mb + a_ld_r;
                        mma::ldmatrix_x4(a_frag[mi], &sm.a_q[st][r0][mx4_swiz16(r0, (sb << 1u) | half_c)]);
                        sa[mi] = u32(sm.a_s[mb + sa_off][bidx]);
                    }
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        u32 wr = (wn << 5u) + (ni << 3u) + g, sb_w = u32(sm.w_s[wr][bidx]);
                        u32 b_w[2] = {mma::e2m1x4_b8(sm.w_q[wr][qbase] >> t_sh),
                                      mma::e2m1x4_b8(sm.w_q[wr][qbase + 2u] >> t_sh)};
#pragma unroll
                        for (u32 mi = 0u; mi < 2u; mi++) if ((m_mask >> mi) & 1u)
                            mma::mma_mx8_mx4(acc[mi][ni], a_frag[mi], b_w, sa[mi], sb_w);
                    }
                }
            }
            if (hn) { commit_a(st ^ 1u); st ^= 1u; }
        }
        prim::block_sync();
        if (tid < 64u) {
            u32 tr = m0 + tid;
            if (tr < n_tok) {
                u32 p = __ldg(perm + start + tr);
                sm.ep_tok[tid] = mx4_div_tk(p, top_k);
                sm.ep_g[tid] = mx4_ld_g(gates, p, g_bf16);
            } else {
                sm.ep_tok[tid] = 0u;
                sm.ep_g[tid] = 0.0f;
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 lr0 = (wm << 4u) + g, l64 = (((wm << 1u) + mi) << 4u) + g, t_r0 = m0 + l64;
                bool ok0 = t_r0 < n_tok, ok1 = t_r0 + 8u < n_tok;
                float g0 = sm.ep_g[l64], g1 = sm.ep_g[l64 + 8u];
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                    if (ok0) *reinterpret_cast<u32*>(&sm.ep_bf16[lr0][c]) = mma::f32x2_to_bf16x2(acc[mi][ni][0] * g0, acc[mi][ni][1] * g0);
                    if (ok1) *reinterpret_cast<u32*>(&sm.ep_bf16[lr0 + 8u][c]) = mma::f32x2_to_bf16x2(acc[mi][ni][2] * g1, acc[mi][ni][3] * g1);
                }
            }
            prim::block_sync();
            mx4_red_ep_bf16<BN, 2u, true>(sm.ep_bf16, out_ptr, perm, sm.ep_tok, start, n_tok,
                                          m0, n0, n, top_k, warp, lane, mi, v4_ok);
            if (mi == 0u || m0 + 64u < n_tok) prim::block_sync();
        }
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
    if ((m_base & 511u) != 0u) return;
    u32 start0 = offsets[e], e_tok = offsets[e + 1u] - start0;
    if (m_base >= e_tok) return;
    constexpr u32 N_SH = (BN == 256u) ? 8u : 7u;
    u32 n0 = n_tile << N_SH, k_blks = k >> 5u;
    u64 ef = mx4_evict_pol(), en = mx4_norm_pol();
    u64 w_pol = (gn > 1u && m_base + 512u < e_tok) ? en : ef;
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
    u32 shift = ((repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    u64 x_pol = (DS41_MX4_DMIX_EVICT >= 1u || in_g + 1u >= gn_size) ? ef : en;
    mx4_dmr_loop<BN, SORTED_X>(
        sm, x_q, x_s, gates, perm, static_cast<u16*>(out_ptr), start0 + m_base,
        min(e_tok - m_base, 512u), n0, n, k, k_blks, repeat, shift, g_bf16, top_k, x_pol);
}
#endif
