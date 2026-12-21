#pragma once
#if defined(TESSERA_CUDA) && DTR_MX8 && !DTR_A8 && !defined(PTR_PREFILL) \
    && !defined(PRE_ONLY_DTR_K4) && !defined(PRE_ONLY_K2_GEN) && !defined(PRE_ONLY_SPLIT) \
    && !defined(PRE_ONLY_ROT) && defined(PRE_ONLY_BOOK) && PRE_ONLY_BOOK == 2 \
    && defined(PRE_ONLY_K2) && PRE_ONLY_K2 == 8 && defined(PRE_ONLY_NT) \
    && (PRE_ONLY_NT == 8 || PRE_ONLY_NT == 16)
#define DTR_PMCGX_PRE 1

namespace pmcgx_pre {

static constexpr u32 TILE = trellis::MX8_TILE;
static constexpr u32 STRIDE = 8u * TILE;
static constexpr u32 TILE_V4 = TILE >> 2u;
static constexpr u32 SUB_V4 = 8u * TILE_V4;
static constexpr u32 EP_STRIDE = 132u;

template <u32 NT>
union alignas(16) smem {
    static constexpr u32 E_STEP = NT >> 1u;
    u32 btab[2][NT * TILE];
    float ep[E_STEP * 8u][EP_STRIDE];
};

// Non-hoistable thread id to prevent LICM register growth.
static __device__ __forceinline__ u32 read_tid() {
    u32 t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

static __device__ __forceinline__ void decode_e4m3(
    u32 raw, u32 i0, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
    u32 hi = trellis::shf_l(raw, a, 20u);
    r_lo = trellis::h2x2_e4m3x4(
        trellis::decode_pmcgx_f16x2(hi >> 12u),
        trellis::decode_pmcgx_f16x2((hi >> 4u) & 0xFFFFFu));
    r_hi = trellis::h2x2_e4m3x4(
        trellis::decode_pmcgx_f16x2((raw >> 8u) & 0xFFFFFu),
        trellis::decode_pmcgx_f16x2(raw & 0xFFFFFu));
}

static __device__ __forceinline__ void cp_full_sub(u32* d, const u32* s, u32 tid) {
    u32 off = tid << 2u;
    matmul::cp16(d + off, s + off, true);
    matmul::cp16(d + off + 1024u, s + off + 1024u, true);
    if (tid < (SUB_V4 - 512u)) matmul::cp16(d + off + 2048u, s + off + 2048u, true);
}

template <u32 NT, bool PARTIAL>
static __device__ __forceinline__ void load_x(
    u32* dst_base, const u32* x_src0, u64 x_sub_stride, u32 active_ti) {
    u32 tid = (NT == 8u) ? read_tid() : threadIdx.x;
    if constexpr (!PARTIAL) {
        cp_full_sub(dst_base, x_src0, tid);
        if constexpr (NT == 16u) cp_full_sub(dst_base + STRIDE, x_src0 + x_sub_stride, tid);
    } else {
        u32 n0 = min(active_ti, 8u) * TILE_V4;
        for (u32 i = tid; i < n0; i += 256u) {
            matmul::cp16(dst_base + (i << 2u), x_src0 + (i << 2u), true);
        }
        if constexpr (NT == 16u) {
            if (active_ti > 8u) {
                u32 n1 = (active_ti - 8u) * TILE_V4;
                const u32* x_src1 = x_src0 + x_sub_stride;
                u32* dst1 = dst_base + STRIDE;
                for (u32 i = tid; i < n1; i += 256u) {
                    matmul::cp16(dst1 + (i << 2u), x_src1 + (i << 2u), true);
                }
            }
        }
    }
}

template <bool PARTIAL>
static __device__ __forceinline__ void load_sb4_nt8(
    const u32* btab, u32 sb4[2], u32 active_ti) {
    u32 lane = read_tid() & 31u;
    u32 g = lane >> 2u, t = lane & 3u, g_lo = g & 3u, g_hi = g >> 2u;
    u32 base = lane & 19u, sel = 0x0040u + g_lo * 0x0011u, woff = (g_lo << 1u) + g_hi;
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 ti = (q << 2u) + t;
        u32 w = (!PARTIAL || ti < active_ti) ? (btab + ti * TILE + 256u)[woff] : 0u;
        u32 w0 = __shfl_sync(0xFFFFFFFFu, w, base);
        u32 w1 = __shfl_sync(0xFFFFFFFFu, w, base | 4u);
        u32 w2 = __shfl_sync(0xFFFFFFFFu, w, base | 8u);
        u32 w3 = __shfl_sync(0xFFFFFFFFu, w, base | 12u);
        sb4[q] = trellis::prmt(trellis::prmt(w0, w1, sel), trellis::prmt(w2, w3, sel), 0x5410u);
    }
}

template <u32 NT>
static __device__ __forceinline__ void mma_part_p(
    const u32 fa[4], const u32* bp, const u32* sb4, u32 p, u32 active_ti, float acc[NT][4]) {
    constexpr u32 QN = NT >> 2u;
#pragma unroll
    for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
        for (u32 q = 0u; q < QN; q++) {
            u32 ti = (q << 2u) + t_i;
            if (ti >= active_ti) continue;
            uint2 b2 = *reinterpret_cast<const uint2*>(bp + ti * TILE);
            u32 fb[2] = {b2.x, b2.y};
            trellis::mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
        }
    }
}

static __device__ __forceinline__ void dec_step(
    u32 raw, u32 i0, u32 phase, u32& hi_n, u32& h_n, u32& dst) {
    if (phase == 0u) {
        u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
        hi_n = trellis::shf_l(raw, a, 20u);
        h_n = trellis::decode_pmcgx_f16x2(hi_n >> 12u);
    } else if (phase == 1u) {
        dst = trellis::h2x2_e4m3x4(h_n, trellis::decode_pmcgx_f16x2((hi_n >> 4u) & 0xFFFFFu));
    } else if (phase == 2u) {
        h_n = trellis::decode_pmcgx_f16x2((raw >> 8u) & 0xFFFFFu);
    } else {
        dst = trellis::h2x2_e4m3x4(h_n, trellis::decode_pmcgx_f16x2(raw & 0xFFFFFu));
    }
}

template <u32 NT>
static __device__ __forceinline__ void mma_full(
    const u8*& wg, u64 sG, bool has_nxt, u64 pol, const u32* btab,
    u32 lane_in, u32 raw0[(NT == 16u) ? 4u : 2u], u32 raw1[(NT == 16u) ? 4u : 2u],
    float acc[NT][4]) {
    constexpr u32 QN = NT >> 2u, QSH = (NT == 16u) ? 2u : 1u, QM = QN - 1u;
    u32 sb4[QN];
    u32 lane = lane_in;
    if constexpr (NT == 16u) {
        trellis::load_sb4_mx8<16u, false>(btab, lane, sb4);
    } else {
        load_sb4_nt8<false>(btab, sb4, 8u);
        lane = read_tid() & 31u;
    }
    u32 i0 = (lane + 31u) & 31u, fa[4];
    decode_e4m3(raw0[0], i0, fa[0], fa[1]);
    decode_e4m3(raw1[0], i0, fa[2], fa[3]);
    if constexpr (NT == 16u) {
        if (has_nxt) {
            raw0[0] = trellis::ld_w_u32(wg, pol);
            raw1[0] = trellis::ld_w_u32(wg + 1024u, pol);
        }
    } else {
        raw0[0] = trellis::ld_w_u32(wg + 4096u, pol);
        raw1[0] = trellis::ld_w_u32(wg + 5120u, pol);
    }
    const u32* btab_lane = btab + (lane << 1u);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 slot = (NT == 16u) ? (p + 1u) : ((p + 1u) & 1u);
        u32 fa_n[4], hi_n = 0u, h_n = 0u;
        const u32* bp = btab_lane + (p << 6u);
#pragma unroll
        for (u32 step = 0u; step < NT; step++) {
            u32 t_i = step >> QSH, q = step & QM, ti = (q << 2u) + t_i;
            uint2 b2 = *reinterpret_cast<const uint2*>(bp + ti * TILE);
            u32 fb[2] = {b2.x, b2.y};
            trellis::mma_mx8_bt(acc[ti], fa, fb, 127u, sb4[q], u16(p), u16(t_i));
            if (p < 3u) {
                if constexpr (NT == 16u) {
                    if ((step & 1u) == 0u) {
                        u32 sub = step >> 1u;
                        dec_step((sub < 4u) ? raw0[slot] : raw1[slot], i0, sub & 3u, hi_n, h_n,
                                 fa_n[sub >> 1u]);
                    } else if (step == 15u && has_nxt) {
                        raw0[slot] = trellis::ld_w_u32(wg + slot * 2048u, pol);
                        raw1[slot] = trellis::ld_w_u32(wg + slot * 2048u + 1024u, pol);
                    }
                } else {
                    dec_step((step < 4u) ? raw0[slot] : raw1[slot], i0, step & 3u, hi_n, h_n,
                             fa_n[step >> 1u]);
                    if (step == 3u) {
                        if (p == 0u) raw0[1] = trellis::ld_w_u32(wg + 6144u, pol);
                        else if (has_nxt) raw0[p - 1u] = trellis::ld_w_u32(wg + (p - 1u) * 2048u, pol);
                    } else if (step == 7u) {
                        if (p == 0u) {
                            raw1[1] = trellis::ld_w_u32(wg + 7168u, pol);
                            if (has_nxt) wg += sG;
                        } else if (has_nxt) {
                            raw1[p - 1u] = trellis::ld_w_u32(wg + (p - 1u) * 2048u + 1024u, pol);
                        }
                    }
                }
            }
        }
        if (p < 3u) {
            fa[0] = fa_n[0];
            fa[1] = fa_n[1];
            fa[2] = fa_n[2];
            fa[3] = fa_n[3];
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void mma_part(
    const u8*& wg, u64 sG, bool has_nxt, u64 pol, const u32* btab,
    u32 lane_in, u32 active_ti, u32 raw0[(NT == 16u) ? 4u : 2u], u32 raw1[(NT == 16u) ? 4u : 2u],
    float acc[NT][4]) {
    u32 sb4[NT >> 2u];
    u32 lane = lane_in;
    if constexpr (NT == 16u) {
        trellis::load_sb4_mx8<16u, true>(btab, lane, sb4, active_ti);
    } else {
        load_sb4_nt8<true>(btab, sb4, active_ti);
        lane = read_tid() & 31u;
    }
    u32 i0 = (lane + 31u) & 31u;
    const u32* btab_lane = btab + (lane << 1u);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 slot = (NT == 16u) ? p : (p & 1u), fa[4];
        decode_e4m3(raw0[slot], i0, fa[0], fa[1]);
        decode_e4m3(raw1[slot], i0, fa[2], fa[3]);
        if constexpr (NT == 16u) {
            if (has_nxt) {
                raw0[p] = trellis::ld_w_u32(wg + p * 2048u, pol);
                raw1[p] = trellis::ld_w_u32(wg + p * 2048u + 1024u, pol);
            }
        } else if (p == 0u) {
            raw0[0] = trellis::ld_w_u32(wg + 4096u, pol);
            raw1[0] = trellis::ld_w_u32(wg + 5120u, pol);
        } else if (p == 1u) {
            raw0[1] = trellis::ld_w_u32(wg + 6144u, pol);
            raw1[1] = trellis::ld_w_u32(wg + 7168u, pol);
            if (has_nxt) wg += sG;
        } else if (has_nxt) {
            u32 off = (p - 2u) * 2048u;
            raw0[slot] = trellis::ld_w_u32(wg + off, pol);
            raw1[slot] = trellis::ld_w_u32(wg + off + 1024u, pol);
        }
        mma_part_p<NT>(fa, btab_lane + (p << 6u), sb4, p, active_ti, acc);
    }
}

template <u32 NT, bool PARTIAL>
static __device__ __forceinline__ void kloop(
    const u8* wg, u64 sG, const u32* x_src0, u64 x_sub_stride,
    u32 blk_total, u32 active_ti, u32 lane, u32 btab[2][NT * TILE], float acc[NT][4]) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = 0.0f;
        acc[ti][1] = 0.0f;
        acc[ti][2] = 0.0f;
        acc[ti][3] = 0.0f;
    }
    if (blk_total == 0u) return;
    u64 pol = trellis::w_cache_pol(true);
    load_x<NT, PARTIAL>(btab[0], x_src0, x_sub_stride, active_ti);
    matmul::cp_commit();
    constexpr u32 NR = (NT == 16u) ? 4u : 2u;
    u32 raw0[NR], raw1[NR];
#pragma unroll
    for (u32 p = 0u; p < NR; p++) {
        raw0[p] = trellis::ld_w_u32(wg + p * 2048u, pol);
        raw1[p] = trellis::ld_w_u32(wg + p * 2048u + 1024u, pol);
    }
    for (u32 c0 = 0u; c0 < blk_total; c0++) {
        u32 bst = c0 & 1u;
        bool has_nxt = (c0 + 1u < blk_total);
        matmul::cp_wait0();
        prim::block_sync();
        if (has_nxt) {
            x_src0 += STRIDE;
            load_x<NT, PARTIAL>(btab[bst ^ 1u], x_src0, x_sub_stride, active_ti);
            matmul::cp_commit();
            if constexpr (NT == 16u) wg += sG;
        }
        if constexpr (!PARTIAL) {
            mma_full<NT>(wg, sG, has_nxt, pol, btab[bst], lane, raw0, raw1, acc);
        } else {
            mma_part<NT>(wg, sG, has_nxt, pol, btab[bst], lane, active_ti, raw0, raw1, acc);
        }
    }
}

template <u32 NT, u32 SWIZZLE, u32 STREAM_MB>
static __device__ __forceinline__ void run(
    const float* xpre_f, const u8* w, const float* svh, const trellis::o_t* other,
    const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k, bool turned, u32 mode, u32 ks,
    smem<NT>& sm) {
    constexpr u32 ROWS = 8u * NT, RSH = (NT == 16u) ? 7u : 6u, E_STEP = smem<NT>::E_STEP;
    u32 nblk = n >> 7u, mb = (m + ROWS - 1u) >> RSH;
    if (blockIdx.x >= nblk || ks == 0u || blockIdx.y >= mb) return;
    u32 ob = blockIdx.x, rblk = blockIdx.y;
    matmul::swizzle(nblk, mb, blockIdx.x, blockIdx.y, ob, rblk, SWIZZLE);
    u32 r0 = rblk << RSH;
    if (r0 >= m) return;
    u32 nr = min(ROWS, m - r0), active_ti = (nr + 7u) >> 3u;
    u32 tid = (NT == 8u) ? read_tid() : threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_total = k >> 7u, xslot = (mode >> EPI_SLOT_SHIFT) & 3u;
    u64 x_sub_stride = u64(blk_total) * STRIDE;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f)
        + u64(xslot) * u64((m + 63u) >> 6u) * x_sub_stride;
    const u32* x_src0 = xpre + u64(rblk << (NT == 16u ? 1u : 0u)) * x_sub_stride;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * 128ull;
    const u8* gb = trellis::tile_ptr_b<8u, trellis::BOOK_PMCGX>(w, k, n, 0u, 0u, ob, input_side);
    const u8* wg = gb + (j << 7u) + (lane << 2u);
    float acc[NT][4];
    if (active_ti == NT) {
        kloop<NT, false>(wg, sG, x_src0, x_sub_stride, blk_total, NT, lane, sm.btab, acc);
    } else {
        kloop<NT, true>(wg, sG, x_src0, x_sub_stride, blk_total, active_ti, lane, sm.btab, acc);
    }
    // Recompute coordinates after K-loop to cap live registers.
    ob = blockIdx.x;
    rblk = blockIdx.y;
    matmul::swizzle(nblk, mb, blockIdx.x, blockIdx.y, ob, rblk, SWIZZLE);
    r0 = rblk << RSH;
    nr = min(ROWS, m - r0);
    active_ti = (nr + 7u) >> 3u;
    tid = (NT == 8u) ? read_tid() : threadIdx.x;
    lane = tid & 31u;
    j = tid >> 5u;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    if (!turned) {
        u32 ob0 = ob << 7u, c0 = ob0 + col, c1 = c0 + 8u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 r = r0 + (ti << 3u) + rc;
            if (r < m) {
                u64 o0 = u64(r) * n;
                trellis::store_y(out, o0 + c0, matmul::epilogue(acc[ti][0], other, o0 + c0, c0, mode, bias_p));
                trellis::store_y(out, o0 + c1, matmul::epilogue(acc[ti][2], other, o0 + c1, c1, mode, bias_p));
            }
            if (r + 1u < m) {
                u64 o1 = u64(r + 1u) * n;
                trellis::store_y(out, o1 + c0, matmul::epilogue(acc[ti][1], other, o1 + c0, c0, mode, bias_p));
                trellis::store_y(out, o1 + c1, matmul::epilogue(acc[ti][3], other, o1 + c1, c1, mode, bias_p));
            }
        }
        return;
    }
    u32 base = (ob << 7u) + (lane << 2u), eb = epi::code(mode);
    float sc[4], bias[4] = {};
    trellis::load4(svh + base, sc);
    if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
    else if (eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
    bool cs_out = (STREAM_MB > 0u) && ((u64(m) * n * sizeof(trellis::y_t)) >> 20u) >= STREAM_MB;
#pragma unroll
    for (u32 h = 0u; h < NT; h += E_STEP) {
        if (h >= active_ti) break;
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < E_STEP; ti++) {
            u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc;
            if (r < nr) {
                sm.ep[lr][col] = acc[h + ti][0];
                sm.ep[lr][col + 8u] = acc[h + ti][2];
            }
            if (r + 1u < nr) {
                sm.ep[lr + 1u][col] = acc[h + ti][1];
                sm.ep[lr + 1u][col + 8u] = acc[h + ti][3];
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 ti = 0u; ti < E_STEP; ti++) {
            u32 r = ((h + ti) << 3u) + j;
            if (r < nr) {
                float v[4];
                trellis::load4(&sm.ep[(ti << 3u) + j][lane << 2u], v);
                trellis::wht128(v, trellis::INV_SQRT128);
                v[0] *= sc[0];
                v[1] *= sc[1];
                v[2] *= sc[2];
                v[3] *= sc[3];
                u64 off = u64(r0 + r) * n + base;
                if (eb != 0u) dtr_apply_epi4(other, off, bias, v, mode, cs_out);
                if (cs_out) dtr_store_y4_cs(out + off, make_float4(v[0], v[1], v[2], v[3]));
                else trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
            }
        }
    }
}

}  // namespace pmcgx_pre

#undef DTR_PK2_SM
#define DTR_PK2_SM(NT) pmcgx_pre::smem<NT>
#else
#define DTR_PMCGX_PRE 0
#endif
