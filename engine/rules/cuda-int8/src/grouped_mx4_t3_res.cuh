// Resident BM=64 ReLU^2+MXFP8-quant and sorted FP32 down-mix kernels.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef DS41_MX4_RES_GM
#define DS41_MX4_RES_GM 2u
#endif

static __device__ __forceinline__ float mx4_relu2(float v, float cap, u32 flags);

static __device__ __forceinline__ uint4 mx4_res_ld_ev256_4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ void mx4_res_st_ev2(void* dst, uint2 pk, u64 pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(dst), "r"(pk.x), "r"(pk.y), "l"(pol)
                 : "memory");
}

template <typename LdFn>
static __device__ __forceinline__ void mx4_res_burst_2176(uint4* dst4, u32 tid, LdFn ld_at) {
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        u32 i0 = tid + (pass << 10u);
        uint4 a0 = ld_at(i0), a1 = ld_at(i0 + 256u);
        uint4 a2 = ld_at(i0 + 512u), a3 = ld_at(i0 + 768u);
        dst4[i0] = a0;
        dst4[i0 + 256u] = a1;
        dst4[i0 + 512u] = a2;
        dst4[i0 + 768u] = a3;
    }
    if (tid < 128u) dst4[tid + 2048u] = ld_at(tid + 2048u);
}

static __device__ __forceinline__ void mx4_res_unpack_blk17(
    const u32* w_raw, const u8* w8, u32 bo, u8& sv, uint4& qv) {
    u32 p0 = bo + 1u, wi = p0 >> 2u, sh = (p0 & 3u) << 3u;
    u32 r0 = w_raw[wi], r1 = w_raw[wi + 1u], r2 = w_raw[wi + 2u], r3 = w_raw[wi + 3u];
    sv = w8[bo];
    qv = sh ? make_uint4(__funnelshift_r(r0, r1, sh), __funnelshift_r(r1, r2, sh),
                         __funnelshift_r(r2, r3, sh), __funnelshift_r(r3, w_raw[wi + 4u], sh))
            : make_uint4(r0, r1, r2, r3);
}

// Hoisted burst loader and SMEM unpack for resident tiles.
template <u32 CHUNK_N, u32 MAX_KBLKS, u32 MAX_ITERS, bool TRAILING_SYNC = true>
static __device__ __forceinline__ void mx4_res_load_unpack_w(
    u32* __restrict__ w_raw, u32 (&w_q)[CHUNK_N][MAX_KBLKS * 4u], u8 (&w_s)[CHUNK_N][MAX_KBLKS],
    const u8* wb_chunk, u32 rows_chunk, u32 k0, u32 seg_kblks, u32 rb, bool full_k, u64 w_pol) {
    u32 tid = threadIdx.x;
    u32 rem0 = 0u;
    u32 row_stride = rb;
    bool exact_fast = full_k && (rows_chunk == CHUNK_N) && (seg_kblks == MAX_KBLKS) &&
                      ((reinterpret_cast<u64>(wb_chunk) & 15ull) == 0ull);
    if (exact_fast) {
        uint4* dst4 = reinterpret_cast<uint4*>(w_raw);
        if constexpr (CHUNK_N == 64u && MAX_KBLKS == 24u) {
            uint4 a0 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid) << 4u), w_pol);
            uint4 a1 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 256u) << 4u), w_pol);
            uint4 a2 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 512u) << 4u), w_pol);
            dst4[tid] = a0;
            dst4[tid + 256u] = a1;
            dst4[tid + 512u] = a2;
            uint4 b0 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 768u) << 4u), w_pol);
            uint4 b1 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 1024u) << 4u), w_pol);
            uint4 b2 = mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 1280u) << 4u), w_pol);
            uint4 b3 = (tid < 96u) ? mx4_res_ld_ev256_4(wb_chunk + (u64(tid + 1536u) << 4u), w_pol)
                                   : make_uint4(0u, 0u, 0u, 0u);
            dst4[tid + 768u] = b0;
            dst4[tid + 1024u] = b1;
            dst4[tid + 1280u] = b2;
            if (tid < 96u) dst4[tid + 1536u] = b3;
        } else if constexpr (CHUNK_N == 32u && MAX_KBLKS == 64u) {
            mx4_res_burst_2176(dst4, tid, [&](u32 idx) -> uint4 {
                return mx4_res_ld_ev256_4(wb_chunk + (u64(idx) << 4u), w_pol);
            });
        }
        prim::block_sync();
    } else if (full_k) {
        rem0 = static_cast<u32>(reinterpret_cast<u64>(wb_chunk) & 15ull);
        u32 tot_b = rem0 + rows_chunk * rb;
        u32 n_v4 = (tot_b + 15u) >> 4u;
        const u8* base_a = wb_chunk - rem0;
        for (u32 i = tid; i + 1u < n_v4; i += 256u) {
            *reinterpret_cast<uint4*>(&w_raw[i << 2u]) =
                mx4_res_ld_ev256_4(base_a + (u64(i) << 4u), w_pol);
        }
        if (tid == 0u && n_v4 > 0u) {
            u32 last = n_v4 - 1u;
            u32 nb = tot_b - (last << 4u);
            u8* dst = reinterpret_cast<u8*>(&w_raw[last << 2u]);
            const u8* src = base_a + (u64(last) << 4u);
            for (u32 j = 0u; j < nb; j++) dst[j] = __ldg(src + j);
        }
        prim::block_sync();
    } else {
        u32 seg_b = seg_kblks * DS41_MX4_BLK_B;
        row_stride = (seg_b + 3u) & ~3u;
        u64 k_byte = u64(k0) * u64(DS41_MX4_BLK_B);
        u8* dst8 = reinterpret_cast<u8*>(w_raw);
        u32 tot_bytes = rows_chunk * seg_b;
        for (u32 idx = tid; idx < tot_bytes; idx += 256u) {
            u32 r = idx / seg_b;
            u32 b = idx - r * seg_b;
            dst8[r * row_stride + b] = __ldg(wb_chunk + u64(r) * u64(rb) + k_byte + u64(b));
        }
        prim::block_sync();
    }

    const u8* w8 = reinterpret_cast<const u8*>(w_raw);
    uint4 qv[MAX_ITERS];
    u32 sv_lo = 0u, sv_hi = 0u;
    auto put_s = [&](u32 j, u8 s) {
        if (j < 4u) sv_lo |= u32(s) << (j << 3u);
        else sv_hi |= u32(s) << ((j - 4u) << 3u);
    };
    auto get_s = [&](u32 j) -> u8 {
        return static_cast<u8>((j < 4u ? (sv_lo >> (j << 3u)) : (sv_hi >> ((j - 4u) << 3u))) &
                               0xFFu);
    };
    if (exact_fast) {
#pragma unroll
        for (u32 j = 0u; j < MAX_ITERS; j++) {
            u32 idx = tid + (j << 8u);
            u32 wr = idx / MAX_KBLKS;
            u32 kb = idx - wr * MAX_KBLKS;
            u32 bo = wr * (MAX_KBLKS * DS41_MX4_BLK_B) + kb * DS41_MX4_BLK_B;
            u8 s = 0u;
            mx4_res_unpack_blk17(w_raw, w8, bo, s, qv[j]);
            put_s(j, s);
        }
        prim::block_sync();
#pragma unroll
        for (u32 j = 0u; j < MAX_ITERS; j++) {
            u32 idx = tid + (j << 8u);
            u32 wr = idx / MAX_KBLKS;
            u32 kb = idx - wr * MAX_KBLKS;
            *reinterpret_cast<uint4*>(&w_q[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_ldsm(qv[j]);
            w_s[wr][kb] = get_s(j);
        }
    } else {
        u32 d_wr = 256u / seg_kblks, d_kb = 256u - d_wr * seg_kblks;
        u32 wr0 = tid / seg_kblks, kb0 = tid - wr0 * seg_kblks;
        auto step_bk = [&](u32& wr, u32& kb) {
            kb += d_kb;
            if (kb >= seg_kblks) {
                kb -= seg_kblks;
                wr++;
            }
            wr += d_wr;
        };
        u32 wr = wr0, kb = kb0;
#pragma unroll
        for (u32 j = 0u; j < MAX_ITERS; j++) {
            if (wr < rows_chunk) {
                u32 bo = rem0 + wr * row_stride + kb * DS41_MX4_BLK_B;
                u8 s = 0u;
                mx4_res_unpack_blk17(w_raw, w8, bo, s, qv[j]);
                put_s(j, s);
            } else {
                qv[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            step_bk(wr, kb);
        }
        prim::block_sync();
        wr = wr0;
        kb = kb0;
#pragma unroll
        for (u32 j = 0u; j < MAX_ITERS; j++) {
            if (wr < rows_chunk) {
                *reinterpret_cast<uint4*>(&w_q[wr][mx4_dmr_swiz(wr, kb)]) =
                    mx4_dmr_pack_ldsm(qv[j]);
                w_s[wr][kb] = get_s(j);
            }
            step_bk(wr, kb);
        }
    }
    if constexpr (TRAILING_SYNC) prim::block_sync();
}

static __device__ __forceinline__ void mx4_res_fill_rows64(
    u32 (&rows)[64], const u32* perm, u32 start, u32 n_tok, u32 bm, u32 repeat, u32 shift) {
    if (threadIdx.x < 64u) {
        u32 t = bm + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            u32 p = __ldg(perm + start + t);
            r = (shift < 32u) ? (p >> shift) : mx4_div_tk(p, repeat);
        }
        rows[threadIdx.x] = r;
    }
    prim::block_sync();
}

static __device__ __forceinline__ void mx4_res_ld_a64_bk128(
    const u8* x_q, const u32 rows[64], u32 kb, u32 nb, u32 k, u64 x_pol, uint4& rx0, uint4& rx1) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c0 = tid & 3u;
    u32 sr = rows[r];
    bool r_ok = (sr != 0xFFFFFFFFu);
    bool ok0 = r_ok && (c0 < (nb << 1u));
    bool ok1 = r_ok && ((c0 + 4u) < (nb << 1u));
    rx0 = ok0 ? mx4_ld_evict4(mx4_x_q_ptr(x_q, sr, kb, c0, k), x_pol)
              : make_uint4(0u, 0u, 0u, 0u);
    rx1 = ok1 ? mx4_ld_evict4(mx4_x_q_ptr(x_q, sr, kb + 2u, c0, k), x_pol)
              : make_uint4(0u, 0u, 0u, 0u);
}

static __device__ __forceinline__ void mx4_res_st_a64_bk128(
    u32 (&a_q)[2][64][16], uint4 rx0, uint4 rx1) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c0 = tid & 3u;
    u32 sw = mx4_swiz16(r, c0);
    *reinterpret_cast<uint4*>(&a_q[0][r][sw]) = rx0;
    *reinterpret_cast<uint4*>(&a_q[1][r][sw]) = rx1;
}

static __device__ __forceinline__ uint4 mx4_res_ld_a64_sorted(
    const u8* x_q, u32 start, u32 n_tok, u32 bm, u32 kb, u32 nb, u32 k, u64 x_pol) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c16 = tid & 3u;
    bool ok = (bm + r < n_tok) && (c16 < (nb << 1u));
    return ok ? mx4_ld_evict4(mx4_x_q_ptr(x_q, start + bm + r, kb, c16, k), x_pol)
              : make_uint4(0u, 0u, 0u, 0u);
}

static __device__ __forceinline__ void mx4_res_st_a64(u32 (&a_q)[64][16], uint4 rx) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c16 = tid & 3u;
    *reinterpret_cast<uint4*>(&a_q[r][mx4_swiz16(r, c16)]) = rx;
}

// Resident BK=128 ReLU^2+MXFP8-quant (44,368 B SMEM).
constexpr u32 MX4_R2Q_RES_MAX_KB = 24u;
constexpr u32 MX4_R2Q_RES_CAP = 256u;

struct alignas(16) mx4_smem_r2q_res {
    union {
        u32 w_raw[6532];
        struct {
            u32 w_q[64][MX4_R2Q_RES_MAX_KB * 4u];
            u8 w_s[64][MX4_R2Q_RES_MAX_KB];
        };
    };
    union {
        u32 a_q[2][2][64][16];
        float ep[32][68];
    };
    u8 a_s_all[64][MX4_R2Q_RES_MAX_KB];
    u32 rows[64];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_r2q_res) == 44368u, "r2q_bm64 res SMEM must match SMEM_R2Q_BM64");

template <u32 MAX_KB>
static __device__ __forceinline__ void mx4_res_ld_xs_row(
    u8 (&a_s_all)[64][MAX_KB], const u8* x_s, u32 r, u32 c4, u32 sr, u32 k0, u32 seg_kb,
    u32 k_blks) {
#if DS41_MX4_TILED_X != 0u
    u32 by = sr >> 7u, ri = sr & 127u, np = k_blks >> 2u;
    for (u32 kb = c4; kb < seg_kb; kb += 4u) {
        u32 gkb = k0 + kb;
        u32 sc4 =
            __ldg(reinterpret_cast<const u32*>(x_s) + (u64(by) * np + (gkb >> 2u)) * 128ull + ri);
        a_s_all[r][kb] = static_cast<u8>((sc4 >> ((gkb & 3u) << 3u)) & 0xFFu);
    }
#else
    u64 row_off = u64(sr) * mx4_xs_stride(k_blks) + u64(k0);
    for (u32 kb = c4; kb < seg_kb; kb += 4u) {
        a_s_all[r][kb] = __ldg(x_s + row_off + u64(kb));
    }
#endif
}

static __device__ __forceinline__ void mx4_res_preload_as_unsorted(
    u8 (&a_s_all)[64][MX4_R2Q_RES_MAX_KB], const u8* x_s, const u32 rows[64], u32 k0, u32 seg_kb,
    u32 k_blks) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c0 = tid & 3u;
    u32 sr = rows[r];
    if (sr == 0xFFFFFFFFu) {
        for (u32 kb = c0; kb < seg_kb; kb += 4u) a_s_all[r][kb] = 127u;
        return;
    }
    mx4_res_ld_xs_row(a_s_all, x_s, r, c0, sr, k0, seg_kb, k_blks);
}

template <u32 W_ROWS, u32 W_KB, u32 AS_KB, u32 SB_MAX, u32 NI_MAX, bool CHECK_NB>
static __device__ __forceinline__ void mx4_res_mma_tile(
    const u32 (*a_q)[64][16], const u8 a_s_all[64][AS_KB], const u32 w_q[W_ROWS][W_KB * 4u],
    const u8 w_s[W_ROWS][W_KB], u32 as_base, u32 kbi0, u32 nb, u32 wm, u32 wn, u32 lane,
    float acc[NI_MAX][4]) {
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_row = (wm << 4u) + g + ((t4 & 1u) << 3u);
    u32 r0 = (wm << 4u) + a_ld_r;
    u32 wr_ld = (W_ROWS == 64u) ? ((wn << 5u) + lane) : lane;
#pragma unroll
    for (u32 sb = 0u; sb < SB_MAX; sb++) {
        if constexpr (CHECK_NB) {
            if (sb >= nb) break;
        }
        u32 kbi = kbi0 + sb;
        u32 kh = (SB_MAX > 2u) ? (sb >> 1u) : 0u;
        u32 c_base = (sb & 1u) << 1u;
        u32 wq_raw[4], a_frag[4];
        mma::ldmatrix_x4(wq_raw, &w_q[wr_ld][mx4_dmr_swiz(wr_ld, kbi)]);
        mma::ldmatrix_x4(a_frag, &a_q[kh][r0][mx4_swiz16(r0, c_base | half_c)]);
        u32 sa = u32(a_s_all[sa_row][as_base + kbi]);
#pragma unroll
        for (u32 ni = 0u; ni < NI_MAX; ni++) {
            u32 wq;
            if constexpr (NI_MAX == 4u) {
                wq = wq_raw[ni];
            } else {
                wq = wn ? wq_raw[ni + 2u] : wq_raw[ni];
            }
            u32 bw[2];
            mx4_dmr_b_frag(wq, bw);
            u32 row_shift = (NI_MAX == 4u) ? 5u : 4u;
            u32 sb_w = u32(w_s[(wn << row_shift) + (ni << 3u) + g][kbi]);
            mma::mma_mx8_mx4(acc[ni], a_frag, bw, sa, sb_w);
        }
    }
}

struct Mx4ResCta {
    u32 e, m0, start, n_tok, m_end, n0, k_blks, rb, pos, gn_size;
    const u8* wb_base;
};

template <u32 CAP, u32 N_SHIFT, bool SWIZZLE_N>
static __device__ __forceinline__ bool mx4_res_cta_init(
    const u8* w0, const u32* offsets, const u32* tile_meta, u32 n, u32 k, u32 stride, u32 w_off,
    Mx4ResCta& c) {
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return false;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 m_tile, n_tile;
    if constexpr (SWIZZLE_N) {
        u32 gn = min(n_tiles, (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN) : 3u);
        u32 ng = linear / (gn * total_m), rem_l = linear - ng * (gn * total_m);
        c.gn_size = min(n_tiles - ng * gn, gn);
        m_tile = rem_l / c.gn_size;
        c.pos = rem_l - m_tile * c.gn_size;
        n_tile = ng * gn + c.pos;
    } else {
        u32 gm = min(total_m, (DS41_MX4_RES_GM > 0u) ? u32(DS41_MX4_RES_GM) : 2u);
        u32 mg = linear / (gm * n_tiles), rem_l = linear - mg * (gm * n_tiles);
        u32 gm_size = min(total_m - mg * gm, gm);
        n_tile = rem_l / gm_size;
        m_tile = mg * gm + (rem_l - n_tile * gm_size);
        c.pos = 0u;
        c.gn_size = 1u;
    }
    c.e = tile_meta[1u + 2u * m_tile];
    c.m0 = tile_meta[2u + 2u * m_tile];
    if ((c.m0 & (CAP - 1u)) != 0u) return false;
    c.start = offsets[c.e];
    c.n_tok = offsets[c.e + 1u] - c.start;
    if (c.m0 >= c.n_tok) return false;
    c.m_end = min(c.m0 + CAP, c.n_tok);
    c.n0 = n_tile << N_SHIFT;
    if (c.n0 >= n) return false;
    c.k_blks = k >> 5u;
    c.rb = c.k_blks * DS41_MX4_BLK_B;
    c.wb_base = w0 + (u64(c.e) * stride + w_off + c.n0) * u64(c.rb);
    return true;
}

template <typename XformFn>
static __device__ __forceinline__ void mx4_res_ep64_store(
    float (&ep)[32][68], const float acc[4][4], u32 bm, u32 m_end, u32 half, bool warp_m_ok,
    u32 wm, u32 wn, u32 lane, XformFn xform) {
    if ((wm >> 1u) == half && warp_m_ok) {
        u32 g = lane >> 2u, t4 = lane & 3u;
        u32 lr0 = ((wm & 1u) << 4u) + g, lr1 = lr0 + 8u;
        u32 gm0 = (wm << 4u) + g, gm1 = gm0 + 8u;
        bool ok0 = (bm + gm0) < m_end, ok1 = (bm + gm1) < m_end;
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 col = (wn << 5u) + (ni << 3u) + (t4 << 1u);
            if (ok0)
                *reinterpret_cast<float2*>(&ep[lr0][col]) =
                    make_float2(xform(acc[ni][0], gm0), xform(acc[ni][1], gm0));
            if (ok1)
                *reinterpret_cast<float2*>(&ep[lr1][col]) =
                    make_float2(xform(acc[ni][2], gm1), xform(acc[ni][3], gm1));
        }
    }
    prim::block_sync();
}

struct Mx4AQ4 {
    uint4 a, b;
};

template <u32 STEP, typename LoadFn, typename PreloadFn, typename StoreFn, typename MmaFn>
static __device__ __forceinline__ void mx4_res_dbuf_kloop(
    u32 seg_kb, bool warp_m_ok, LoadFn load_fn, PreloadFn preload_fn, StoreFn store_fn,
    MmaFn mma_fn) {
    u32 stage = 0u;
    u32 nb0 = min(STEP, seg_kb);
    auto rx = load_fn(0u, nb0);
    preload_fn();
    store_fn(0u, rx);
    prim::block_sync();
#pragma unroll 1
    for (u32 kb = 0u; kb < seg_kb; kb += STEP) {
        u32 next = stage ^ 1u;
        u32 nb = min(STEP, seg_kb - kb);
        bool has_next = (kb + STEP < seg_kb);
        decltype(rx) rx_n = {};
        if (has_next) {
            u32 nb_n = min(STEP, seg_kb - (kb + STEP));
            rx_n = load_fn(kb + STEP, nb_n);
        }
        if (warp_m_ok) mma_fn(stage, kb, nb);
        if (has_next) {
            store_fn(next, rx_n);
            prim::block_sync();
        }
        stage = next;
    }
}

static __device__ __forceinline__ void mx4_r2q_bm64_res_body(
    const u8* x_q, const u8* x_s, const u8* w0, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* out_ptr, void* out_s_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, float cap, u32 flags, mx4_smem_r2q_res& sm) {
    if (repeat == 0u) {
        mx4_init_out<false>(out_ptr, nullptr, 0u, k, n);
        return;
    }
    Mx4ResCta c;
    if (!mx4_res_cta_init<MX4_R2Q_RES_CAP, 7u, false>(w0, offsets, tile_meta, n, k, stride, w_off,
                                                      c))
        return;
    u32 m0 = c.m0, start = c.start, m_end = c.m_end, n0 = c.n0, k_blks = c.k_blks, rb = c.rb;
    bool full_k = (k_blks <= MX4_R2Q_RES_MAX_KB);
    bool single_m_full_k = ((m_end - m0) <= 64u) && full_k;
    const u8* wb_base = c.wb_base;
    u32 shift =
        (repeat > 0u && (repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u;

    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, out_s_ptr, nullptr, perm, start, c.n_tok, m0, n0, n, 1u, flags, cap};
    }

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 1u, wn = warp & 1u;
    u64 w_pol = mx4_evict_pol();
    u64 x_pol = mx4_norm_pol();

    if (single_m_full_k) {
        mx4_res_fill_rows64(sm.rows, perm, start, m_end, m0, repeat, shift);
        mx4_res_preload_as_unsorted(sm.a_s_all, x_s, sm.rows, 0u, k_blks, k_blks);
    }

    u32 n_halves = (n0 + 64u < n) ? 2u : 1u;

    for (u32 nh = 0u; nh < n_halves; nh++) {
        u32 col_base = n0 + (nh << 6u);
        u32 rows_chunk = min(64u, n - col_base);
        const u8* wb_chunk = wb_base + u64(nh << 6u) * u64(rb);

        if (single_m_full_k) {
            mx4_res_load_unpack_w<64u, MX4_R2Q_RES_MAX_KB, 6u, false>(
                sm.w_raw, sm.w_q, sm.w_s, wb_chunk, rows_chunk, 0u, k_blks, rb, true, w_pol);
        } else if (full_k) {
            mx4_res_load_unpack_w<64u, MX4_R2Q_RES_MAX_KB, 6u, true>(
                sm.w_raw, sm.w_q, sm.w_s, wb_chunk, rows_chunk, 0u, k_blks, rb, true, w_pol);
        }

        for (u32 bm = m0; bm < m_end; bm += 64u) {
            if (!single_m_full_k) {
                mx4_res_fill_rows64(sm.rows, perm, start, m_end, bm, repeat, shift);
            }
            bool warp_m_ok = (bm + (wm << 4u)) < m_end;
            float acc[4][4] = {};

            for (u32 k0 = 0u; k0 < k_blks; k0 += MX4_R2Q_RES_MAX_KB) {
                u32 seg_kb = min(MX4_R2Q_RES_MAX_KB, k_blks - k0);
                if (!full_k) {
                    mx4_res_load_unpack_w<64u, MX4_R2Q_RES_MAX_KB, 6u, true>(
                        sm.w_raw, sm.w_q, sm.w_s, wb_chunk, rows_chunk, k0, seg_kb, rb, false,
                        w_pol);
                }

                mx4_res_dbuf_kloop<4u>(
                    seg_kb, warp_m_ok,
                    [&](u32 dk, u32 nb) {
                        Mx4AQ4 v;
                        mx4_res_ld_a64_bk128(x_q, sm.rows, k0 + dk, nb, k, x_pol, v.a, v.b);
                        return v;
                    },
                    [&]() {
                        if (!single_m_full_k) {
                            mx4_res_preload_as_unsorted(sm.a_s_all, x_s, sm.rows, k0, seg_kb,
                                                        k_blks);
                        }
                    },
                    [&](u32 st, Mx4AQ4 v) { mx4_res_st_a64_bk128(sm.a_q[st], v.a, v.b); },
                    [&](u32 st, u32 kb, u32 nb) {
                        mx4_res_mma_tile<64u, MX4_R2Q_RES_MAX_KB, MX4_R2Q_RES_MAX_KB, 4u, 4u, true>(
                            sm.a_q[st], sm.a_s_all, sm.w_q, sm.w_s, 0u, kb, nb, wm, wn, lane, acc);
                    });
                if (!full_k && (k0 + MX4_R2Q_RES_MAX_KB < k_blks)) prim::block_sync();
            }

            const volatile Mx4Epi* ep = &sm.epi;
            u8* oq = static_cast<u8*>(ep->out_ptr);
            u8* os = static_cast<u8*>(ep->out_s_ptr);
            u32 e_start = ep->start, e_n = ep->n, e_flags = ep->g_bf16, n_blks = e_n >> 5u;
            float e_cap = ep->swiglu_lim;

            prim::block_sync();
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                if ((bm + (half << 5u)) >= m_end) break;
                mx4_res_ep64_store(sm.ep, acc, bm, m_end, half, warp_m_ok, wm, wn, lane,
                                   [&](float v, u32) { return mx4_relu2(v, e_cap, e_flags); });

                u32 rr = tid >> 3u;
                u32 blk = (tid >> 2u) & 1u;
                u32 sub4 = tid & 3u;
                u32 col_l = (blk << 5u) + (sub4 << 3u);
                u32 t_r = bm + (half << 5u) + rr;
                bool ok = (t_r < m_end) && (col_base + col_l < e_n);
                float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
                if (ok) {
                    const float* src = &sm.ep[rr][col_l];
                    v0 = *reinterpret_cast<const float4*>(src);
                    v1 = *reinterpret_cast<const float4*>(src + 4u);
                }
                u32 uam = max(mx4_u4(v0), mx4_u4(v1));
                uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
                uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
                if (ok) {
                    u64 s_row = u64(e_start + t_r);
                    u8* dst_q = oq + s_row * u64(e_n) + u64(col_base + col_l);
                    if (uam == 0u) {
                        mx4_res_st_ev2(dst_q, make_uint2(0u, 0u), w_pol);
                        if (sub4 == 0u) os[s_row * u64(n_blks) + u64((col_base >> 5u) + blk)] = 127u;
                    } else {
                        float inv = 1.0f;
                        u32 sc =
                            (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
                        mx4_res_st_ev2(dst_q, make_uint2(mx4_pack4(v0, inv), mx4_pack4(v1, inv)),
                                       w_pol);
                        if (sub4 == 0u)
                            os[s_row * u64(n_blks) + u64((col_base >> 5u) + blk)] =
                                static_cast<u8>(sc);
                    }
                }
                prim::block_sync();
            }
        }
    }
}

// Hybrid resident sorted down-mix FP32 (47,184 B SMEM).
constexpr u32 MX4_DM_RES_MAX_KB = 64u;
constexpr u32 MX4_DM_RES_CAP = 256u;

struct alignas(16) mx4_smem_dm256_res {
    union {
        u32 w_raw[8708];
        struct {
            u32 w_q64[64][32u * 4u];
            u8 w_s64[64][32u];
        };
        struct {
            u32 w_q32[32][MX4_DM_RES_MAX_KB * 4u];
            u8 w_s32[32][MX4_DM_RES_MAX_KB];
        };
    };
    union {
        struct {
            u32 a_q[2][64][16];
            u8 a_s_all[64][MX4_DM_RES_MAX_KB];
        };
        struct {
            union {
                float ep64[32][68];
                float ep32[64][36];
            };
            u32 ep_tok[64];
            float ep_g[64];
        };
    };
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_dm256_res) == 47184u,
              "dm256_sqm64_f32 res SMEM must match SMEM_DM256_SQM64");

static __device__ __forceinline__ void mx4_res_preload_as_sorted64(
    u8 (&a_s_all)[64][MX4_DM_RES_MAX_KB], const u8* x_s, u32 start, u32 m_end, u32 bm, u32 k0,
    u32 seg_kb, u32 k_blks) {
    u32 tid = threadIdx.x;
    u32 r = tid >> 2u, c4 = tid & 3u;
    bool row_ok = (bm + r < m_end);
#if DS41_MX4_TILED_X == 0u && DS41_MX4_FLAT_ROW == 0u
    if (seg_kb == 64u && (k_blks & 15u) == 0u && (k0 & 15u) == 0u &&
        ((reinterpret_cast<u64>(x_s) & 15ull) == 0ull)) {
        u32 col16 = c4 << 4u;
        uint4 v = row_ok ? __ldg(reinterpret_cast<const uint4*>(
                               x_s + u64(start + bm + r) * u64(k_blks) + u64(k0 + col16)))
                         : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        *reinterpret_cast<uint4*>(&a_s_all[r][col16]) = v;
        return;
    }
    if (seg_kb == 32u && (k_blks & 7u) == 0u && (k0 & 7u) == 0u &&
        ((reinterpret_cast<u64>(x_s) & 7ull) == 0ull)) {
        u32 col8 = c4 << 3u;
        uint2 v = row_ok ? __ldg(reinterpret_cast<const uint2*>(
                               x_s + u64(start + bm + r) * u64(k_blks) + u64(k0 + col8)))
                         : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        *reinterpret_cast<uint2*>(&a_s_all[r][col8]) = v;
        return;
    }
#endif
    if (!row_ok) {
        for (u32 kb = c4; kb < seg_kb; kb += 4u) a_s_all[r][kb] = 127u;
        return;
    }
    mx4_res_ld_xs_row(a_s_all, x_s, r, c4, start + bm + r, k0, seg_kb, k_blks);
}

// Coalesced 64x544B burst loader and unpack without trailing sync.
static __device__ __forceinline__ void mx4_res_load_unpack_dm64x32_nosync(
    mx4_smem_dm256_res& sm, const u8* wb_chunk, u32 k_seg, u32 rb, u64 w_pol) {
    u32 tid = threadIdx.x;
    const u8* base = wb_chunk + u64(k_seg) * 544ull;
    u64 rb64 = u64(rb);
    mx4_res_burst_2176(reinterpret_cast<uint4*>(sm.w_raw), tid, [&](u32 idx) -> uint4 {
        u32 wr = idx / 34u;
        u32 c = idx - wr * 34u;
        return mx4_res_ld_ev256_4(base + u64(wr) * rb64 + (u64(c) << 4u), w_pol);
    });
    prim::block_sync();

    const u8* w8 = reinterpret_cast<const u8*>(sm.w_raw);
    uint4 qv[8];
    u32 sv_lo = 0u, sv_hi = 0u;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 idx = tid + (j << 8u);
        u32 wr = idx >> 5u;
        u32 kb = idx & 31u;
        u8 s = 0u;
        mx4_res_unpack_blk17(sm.w_raw, w8, wr * 544u + kb * DS41_MX4_BLK_B, s, qv[j]);
        if (j < 4u) sv_lo |= u32(s) << (j << 3u);
        else sv_hi |= u32(s) << ((j - 4u) << 3u);
    }
    prim::block_sync();
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 idx = tid + (j << 8u);
        u32 wr = idx >> 5u;
        u32 kb = idx & 31u;
        *reinterpret_cast<uint4*>(&sm.w_q64[wr][mx4_dmr_swiz(wr, kb)]) = mx4_dmr_pack_ldsm(qv[j]);
        sm.w_s64[wr][kb] = static_cast<u8>((j < 4u ? (sv_lo >> (j << 3u))
                                                   : (sv_hi >> ((j - 4u) << 3u))) &
                                           0xFFu);
    }
}

// Register-prefetched BK=128 K-loop for 64x32 tiles.
static __device__ __forceinline__ void mx4_res_dm_kloop64_bk128(
    mx4_smem_dm256_res& sm, const u8* x_q, u32 start, u32 m_end, u32 bm, u32 k0, u32 as_off,
    u32 k, u64 x_pol, bool warp_m_ok, u32 wm, u32 wn, u32 lane, float acc[4][4]) {
    uint4 rx0 = mx4_res_ld_a64_sorted(x_q, start, m_end, bm, k0, 2u, k, x_pol);
    uint4 rx1 = mx4_res_ld_a64_sorted(x_q, start, m_end, bm, k0 + 2u, 2u, k, x_pol);
    mx4_res_st_a64(sm.a_q[0], rx0);
    mx4_res_st_a64(sm.a_q[1], rx1);
    prim::block_sync();
#pragma unroll 1
    for (u32 kb = 0u; kb < 32u; kb += 4u) {
        bool has_next = (kb + 4u < 32u);
        uint4 rx0_n =
            has_next ? mx4_res_ld_a64_sorted(x_q, start, m_end, bm, k0 + kb + 4u, 2u, k, x_pol)
                     : make_uint4(0u, 0u, 0u, 0u);
        uint4 rx1_n =
            has_next ? mx4_res_ld_a64_sorted(x_q, start, m_end, bm, k0 + kb + 6u, 2u, k, x_pol)
                     : make_uint4(0u, 0u, 0u, 0u);
        if (warp_m_ok) {
            mx4_res_mma_tile<64u, 32u, MX4_DM_RES_MAX_KB, 4u, 4u, false>(
                sm.a_q, sm.a_s_all, sm.w_q64, sm.w_s64, as_off, kb, 4u, wm, wn, lane, acc);
        }
        if (has_next) {
            prim::block_sync();
            mx4_res_st_a64(sm.a_q[0], rx0_n);
            mx4_res_st_a64(sm.a_q[1], rx1_n);
            prim::block_sync();
        }
    }
}

static __device__ __forceinline__ void mx4_res_dm_kloop32_gen(
    mx4_smem_dm256_res& sm, const u8* x_q, const u8* x_s, u32 start, u32 m_end, u32 bm, u32 k0,
    u32 seg_kb, u32 k, u32 k_blks, u64 x_pol, bool warp_m_ok, u32 wm, u32 wn, u32 lane,
    float acc[2][4]) {
    mx4_res_dbuf_kloop<2u>(
        seg_kb, warp_m_ok,
        [&](u32 dk, u32 nb) {
            return mx4_res_ld_a64_sorted(x_q, start, m_end, bm, k0 + dk, nb, k, x_pol);
        },
        [&]() {
            mx4_res_preload_as_sorted64(sm.a_s_all, x_s, start, m_end, bm, k0, seg_kb, k_blks);
        },
        [&](u32 st, uint4 rx) { mx4_res_st_a64(sm.a_q[st], rx); },
        [&](u32 st, u32 kb, u32 nb) {
            mx4_res_mma_tile<32u, MX4_DM_RES_MAX_KB, MX4_DM_RES_MAX_KB, 2u, 2u, true>(
                &sm.a_q[st], sm.a_s_all, sm.w_q32, sm.w_s32, 0u, kb, nb, wm, wn, lane, acc);
        });
}

static __device__ __forceinline__ void mx4_res_dm_load_ep_meta(
    mx4_smem_dm256_res& sm, u32 bm, u32 m_end, u32 tid, float*& out32, u32& e_n, u32& e_n0) {
    const volatile Mx4Epi* ep = &sm.epi;
    out32 = static_cast<float*>(ep->out_ptr);
    const void* e_gates = ep->gates;
    const u32* e_perm = ep->perm;
    u32 e_start = ep->start, e_topk = ep->top_k, e_gbf16 = ep->g_bf16;
    e_n = ep->n;
    e_n0 = ep->n0;
    prim::block_sync();
    if (tid < 64u) {
        u32 tr = bm + tid;
        if (tr < m_end) {
            u32 p = __ldg(e_perm + e_start + tr);
            sm.ep_tok[tid] = mx4_div_tk(p, e_topk);
            sm.ep_g[tid] = mx4_ld_g(e_gates, p, e_gbf16);
        } else {
            sm.ep_tok[tid] = 0u;
            sm.ep_g[tid] = 0.0f;
        }
    }
    prim::block_sync();
}

static __device__ __forceinline__ void mx4_res_dm_ep64_emit(
    mx4_smem_dm256_res& sm, const float acc[4][4], u32 bm, u32 m_end, u32 nc, bool warp_m_ok,
    u32 wm, u32 wn, u32 lane, u32 tid) {
    float* out32 = nullptr;
    u32 e_n = 0u, e_n0 = 0u;
    mx4_res_dm_load_ep_meta(sm, bm, m_end, tid, out32, e_n, e_n0);
    u32 col_base = e_n0 + (nc << 6u);

#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        if ((bm + (half << 5u)) >= m_end) break;
        mx4_res_ep64_store(sm.ep64, acc, bm, m_end, half, warp_m_ok, wm, wn, lane,
                           [&](float v, u32 gm) { return v * sm.ep_g[gm]; });

        u32 rr0 = tid >> 4u;
        u32 c4 = (tid & 15u) << 2u;
#pragma unroll
        for (u32 p2 = 0u; p2 < 2u; p2++) {
            u32 lr = rr0 + (p2 << 4u);
            u32 gm_r = (half << 5u) + lr;
            if (bm + gm_r < m_end) {
                u64 off = u64(sm.ep_tok[gm_r]) * u64(e_n) + u64(col_base + c4);
                float4 v = *reinterpret_cast<const float4*>(&sm.ep64[lr][c4]);
                asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                             :: "l"(out32 + off), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                             : "memory");
            }
        }
        prim::block_sync();
    }
}

static __device__ __forceinline__ u64 mx4_res_dm_w_pol() {
#if DS41_MX4_DMIX_EVICT == 1
    return mx4_norm_pol();
#else
    return mx4_evict_pol();
#endif
}

static __device__ __forceinline__ bool mx4_res_dm_evict_x(bool keep_x_l2) {
#if DS41_MX4_DMIX_EVICT >= 1
    (void)keep_x_l2;
    return true;
#else
    return !keep_x_l2;
#endif
}

static __device__ __forceinline__ void mx4_dm256_sqm64_f32_res_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode, mx4_smem_dm256_res& sm) {
    if (repeat == 0u) {
        mx4_init_out<true>(out_ptr, bias, bias_mode, k, n);
        return;
    }
    Mx4ResCta c;
    if (!mx4_res_cta_init<MX4_DM_RES_CAP, 8u, true>(w0, offsets, tile_meta, n, k, stride, w_off, c))
        return;
    u32 m0 = c.m0, start = c.start, m_end = c.m_end, n0 = c.n0, k_blks = c.k_blks, rb = c.rb;
    bool has_next_gn = (c.pos + 1u < c.gn_size);
    const u8* wb_base = c.wb_base;

    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, nullptr, gates, perm, start, c.n_tok, m0, n0, n, top_k, g_bf16, 0.0f};
    }

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 1u, wn = warp & 1u;
    u64 w_pol = mx4_res_dm_w_pol();

    // K%1024==0 aligned 64x32 BK=128 fast path for single-M tiles.
    if (k_blks >= 32u && (k_blks & 31u) == 0u && ((n - n0) >= 256u) && ((m_end - m0) <= 64u) &&
        ((reinterpret_cast<u64>(wb_base) & 15ull) == 0ull)) {
        u32 n_kseg = k_blks >> 5u;
        bool warp_m_ok = (m0 + (wm << 4u)) < m_end;
#pragma unroll 1
        for (u32 nc = 0u; nc < 4u; nc++) {
            const u8* wb_chunk = wb_base + u64(nc << 6u) * u64(rb);
            u64 x_pol = mx4_res_dm_evict_x((nc + 1u < 4u) || has_next_gn) ? mx4_evict_pol()
                                                                          : mx4_norm_pol();
            float acc[4][4] = {};
#pragma unroll 1
            for (u32 k_seg = 0u; k_seg < n_kseg; k_seg++) {
                u32 k0 = k_seg << 5u;
                if ((k_seg & 1u) == 0u) {
                    u32 as_kb = (k_seg + 1u < n_kseg) ? 64u : 32u;
                    mx4_res_preload_as_sorted64(sm.a_s_all, x_s, start, m_end, m0, k0, as_kb,
                                                k_blks);
                }
                mx4_res_load_unpack_dm64x32_nosync(sm, wb_chunk, k_seg, rb, w_pol);
                mx4_res_dm_kloop64_bk128(sm, x_q, start, m_end, m0, k0, (k_seg & 1u) << 5u, k,
                                         x_pol, warp_m_ok, wm, wn, lane, acc);
                if (k_seg + 1u < n_kseg) prim::block_sync();
            }
            mx4_res_dm_ep64_emit(sm, acc, m0, m_end, nc, warp_m_ok, wm, wn, lane, tid);
        }
        return;
    }

    // General CAP=256 weight-resident 32x64 path.
    bool full_k = (k_blks <= MX4_DM_RES_MAX_KB);
    u32 rem_n = min(256u, n - n0);
    u32 n_chunks = (rem_n + 31u) >> 5u;
    for (u32 nc = 0u; nc < n_chunks; nc++) {
        u32 col_base = n0 + (nc << 5u);
        u32 rows_chunk = min(32u, n - col_base);
        const u8* wb_chunk = wb_base + u64(nc << 5u) * u64(rb);
        bool evict_x = mx4_res_dm_evict_x((nc + 1u < n_chunks) || has_next_gn);
        u64 x_pol = evict_x ? mx4_evict_pol() : mx4_norm_pol();
        if (full_k) {
            mx4_res_load_unpack_w<32u, MX4_DM_RES_MAX_KB, 8u, true>(
                sm.w_raw, sm.w_q32, sm.w_s32, wb_chunk, rows_chunk, 0u, k_blks, rb, true, w_pol);
        }
        for (u32 bm = m0; bm < m_end; bm += 64u) {
            bool warp_m_ok = (bm + (wm << 4u)) < m_end;
            float acc[2][4] = {};
            for (u32 k0 = 0u; k0 < k_blks; k0 += MX4_DM_RES_MAX_KB) {
                u32 seg_kb = min(MX4_DM_RES_MAX_KB, k_blks - k0);
                if (!full_k) {
                    mx4_res_load_unpack_w<32u, MX4_DM_RES_MAX_KB, 8u, true>(
                        sm.w_raw, sm.w_q32, sm.w_s32, wb_chunk, rows_chunk, k0, seg_kb, rb, false,
                        w_pol);
                }
                mx4_res_dm_kloop32_gen(sm, x_q, x_s, start, m_end, bm, k0, seg_kb, k, k_blks, x_pol,
                                       warp_m_ok, wm, wn, lane, acc);
                if (!full_k && (k0 + MX4_DM_RES_MAX_KB < k_blks)) prim::block_sync();
            }

            float* out32 = nullptr;
            u32 e_n = 0u, e_n0 = 0u;
            mx4_res_dm_load_ep_meta(sm, bm, m_end, tid, out32, e_n, e_n0);
            u32 ep_col_base = e_n0 + (nc << 5u);
            if (warp_m_ok) {
                u32 g = lane >> 2u, t4 = lane & 3u;
                u32 lr0 = (wm << 4u) + g, lr1 = lr0 + 8u;
                bool ok0 = (bm + lr0) < m_end, ok1 = (bm + lr1) < m_end;
                float g0 = sm.ep_g[lr0], g1 = sm.ep_g[lr1];
#pragma unroll
                for (u32 ni = 0u; ni < 2u; ni++) {
                    u32 col = (wn << 4u) + (ni << 3u) + (t4 << 1u);
                    if (ok0)
                        *reinterpret_cast<float2*>(&sm.ep32[lr0][col]) =
                            make_float2(acc[ni][0] * g0, acc[ni][1] * g0);
                    if (ok1)
                        *reinterpret_cast<float2*>(&sm.ep32[lr1][col]) =
                            make_float2(acc[ni][2] * g1, acc[ni][3] * g1);
                }
            }
            prim::block_sync();
            u32 r_lo = tid >> 3u, c4 = (tid & 7u) << 2u;
            if (ep_col_base + c4 < e_n) {
#pragma unroll
                for (u32 half = 0u; half < 2u; half++) {
                    u32 lr = r_lo + (half << 5u);
                    if (bm + lr < m_end) {
                        u64 off = u64(sm.ep_tok[lr]) * u64(e_n) + u64(ep_col_base + c4);
                        float4 v = *reinterpret_cast<const float4*>(&sm.ep32[lr][c4]);
                        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                                     :: "l"(out32 + off), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                                     : "memory");
                    }
                }
            }
            prim::block_sync();
        }
    }
}

#endif
