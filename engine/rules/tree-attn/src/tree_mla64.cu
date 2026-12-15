// Tensor-Core 16/32/64-head tree MLA attention (FP8/BF16/INT4 KV, sm_80+).

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef TREE_MLA_MX8
#define TREE_MLA_MX8 1
#endif

namespace {

struct tree_mla_meta {
    u32 valid_mask, slot, from, range_lo, base, anc_lo, anc_hi;
};

template <u32 HG>
struct alignas(16) tree_mla_tc_smem {
    u16 kv[2][16][584];
    float red[HG][4][16][36];
    u32 p16[HG][16][16];
    float m[HG * 16u], l[HG * 16u], corr[HG * 16u];
    tree_mla_meta meta;
};

static_assert(sizeof(tree_mla_tc_smem<1u>) == 47840u, "tree_mla16_smem size mismatch");
static_assert(sizeof(tree_mla_tc_smem<2u>) == 58272u, "tree_mla32_smem size mismatch");
static_assert(sizeof(tree_mla_tc_smem<4u>) == 79136u, "tree_mla64_smem size mismatch");

template <u32 HG>
struct alignas(16) tree_mla_mx8_smem {
    u8 nope[2][32][512];
    u8 rope[2][32][64];
    alignas(16) float red[HG][4][16][32];
    u16 p8[HG][16][16];
    u32 p_sc[HG][16];
    float m[HG * 16u], l[HG * 16u], corr[HG * 16u];
    u64 row_ptrs[128];
    u32 valid_masks[4];
    tree_mla_meta meta;
};

static_assert(sizeof(tree_mla_mx8_smem<1u>) <= sizeof(tree_mla_tc_smem<1u>), "mx8 smem 16");
static_assert(sizeof(tree_mla_mx8_smem<2u>) <= sizeof(tree_mla_tc_smem<2u>), "mx8 smem 32");
static_assert(sizeof(tree_mla_mx8_smem<4u>) <= sizeof(tree_mla_tc_smem<4u>), "mx8 smem 64");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

#ifndef TREE_KV_L1
#define TREE_KV_L1 0
#endif

TESSERA_FN void t64_cp_async16(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
#if TREE_KV_L1
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a), "l"(src), "r"(bytes) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a), "l"(src), "r"(bytes) : "memory");
#endif
}

TESSERA_FN void t64_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
TESSERA_FN void t64_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
TESSERA_FN void t64_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

TESSERA_FN void t64_unpack_fp8(uint4 r, u32* d) {
    *reinterpret_cast<uint4*>(d) = make_uint4(
        mma::e4m3x2_to_f16x2(u16(r.x)), mma::e4m3x2_to_f16x2(u16(r.x >> 16u)),
        mma::e4m3x2_to_f16x2(u16(r.y)), mma::e4m3x2_to_f16x2(u16(r.y >> 16u)));
    *reinterpret_cast<uint4*>(d + 4u) = make_uint4(
        mma::e4m3x2_to_f16x2(u16(r.z)), mma::e4m3x2_to_f16x2(u16(r.z >> 16u)),
        mma::e4m3x2_to_f16x2(u16(r.w)), mma::e4m3x2_to_f16x2(u16(r.w >> 16u)));
}

TESSERA_FN void t64_unpack_int4(u32 w, float sc, u32* d) {
    float x0 = float(int(w & 0xFu) - 8) * sc;
    float x1 = float(int((w >> 4u) & 0xFu) - 8) * sc;
    float x2 = float(int((w >> 8u) & 0xFu) - 8) * sc;
    float x3 = float(int((w >> 12u) & 0xFu) - 8) * sc;
    float x4 = float(int((w >> 16u) & 0xFu) - 8) * sc;
    float x5 = float(int((w >> 20u) & 0xFu) - 8) * sc;
    float x6 = float(int((w >> 24u) & 0xFu) - 8) * sc;
    float x7 = float(int((w >> 28u) & 0xFu) - 8) * sc;
    *reinterpret_cast<uint4*>(d) = make_uint4(
        tree_pack2<true>(x0, x1), tree_pack2<true>(x2, x3),
        tree_pack2<true>(x4, x5), tree_pack2<true>(x6, x7));
}

TESSERA_FN u32 t64_pick_id(
    const u32* ids, u32 row, u32 picks, u32 from_list, u32 keys, const tree_mla_meta& mt, u32 p,
    u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    u32 cand = (from_list != 0u) ? ids[u64(row) * u64(picks) + u64(p)] : (mt.range_lo + p);
    u64 anc = u64(mt.anc_lo) | (u64(mt.anc_hi) << 32u);
    return tree_key_visible(cand, mt.from, keys, mt.base, anc) ? cand : 0xFFFFFFFFu;
}

template <u32 K_DIM>
TESSERA_FN void t64_stage_fp8(
    const void* kv, const void* kv_host, const u32* pt, u32 slot, u32 j, u32 ctx, u32 sh,
    u32 l32, u32* d) {
    const u8* r = nullptr;
    if (j != 0xFFFFFFFFu) {
        bool is_host = false;
        u64 row = tree_kv_row_tier(pt, slot, j, ctx, sh, is_host);
        r = static_cast<const u8*>(tree_tier_ptr(kv, kv_host, is_host)) + row * u64(K_DIM);
    }
    if (r != nullptr) {
        uint4 pb = __ldg(reinterpret_cast<const uint4*>(r + u64(l32) * 16ull));
        t64_unpack_fp8(pb, d + l32 * 8u);
    } else {
        *reinterpret_cast<uint4*>(d + l32 * 8u) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + l32 * 8u + 4u) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (K_DIM > 512u) {
        if (l32 < 4u) {
            u64 off = u64(l32 + 32u) * 16ull;
            uint4 pb = (r != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r + off))
                                      : make_uint4(0u, 0u, 0u, 0u);
            t64_unpack_fp8(pb, d + (l32 + 32u) * 8u);
        }
    }
}

template <u32 K_DIM>
TESSERA_FN void t64_stage_bf16(
    const void* kv, const void* kv_host, const u32* pt, u32 slot, u32 j, u32 ctx, u32 sh,
    u32 l32, u16* dst) {
    constexpr u32 Q8 = K_DIM >> 3u;
    bool is_host = false;
    const u16* row_p = static_cast<const u16*>(kv);
    if (j != 0xFFFFFFFFu) {
        u64 row = tree_kv_row_tier(pt, slot, j, ctx, sh, is_host);
        row_p = static_cast<const u16*>(tree_tier_ptr(kv, kv_host, is_host)) + row * u64(K_DIM);
    }
    if (is_host) {
#pragma unroll
        for (u32 q8 = l32; q8 < Q8; q8 += 32u) {
            *reinterpret_cast<uint4*>(dst + q8 * 8u) =
                *reinterpret_cast<const uint4*>(row_p + u64(q8) * 8ull);
        }
    } else {
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 q8 = l32; q8 < Q8; q8 += 32u) {
            t64_cp_async16(dst + q8 * 8u, row_p + u64(q8) * 8ull, bytes);
        }
    }
}

template <u32 K_DIM>
TESSERA_FN void t64_stage_int4(
    const void* kv, const void* kv_host, const u32* pt, u32 slot, u32 j, u32 ctx, u32 sh,
    u32 l32, u32* d) {
    constexpr u64 ROW_BYTES = (K_DIM == 512u) ? 288ull : 416ull;
    const u8* r = nullptr;
    bool is_host = false;
    if (j != 0xFFFFFFFFu) {
        u64 row = tree_kv_row_tier(pt, slot, j, ctx, sh, is_host);
        r = static_cast<const u8*>(tree_tier_ptr(kv, kv_host, is_host)) + row * ROW_BYTES;
    }
    if (r != nullptr) {
        const uint2* wp = reinterpret_cast<const uint2*>(r + u64(l32) * 8ull);
        const u16* sp = reinterpret_cast<const u16*>(r + 256ull + u64(l32 >> 1u) * 2ull);
        uint2 cw = is_host ? *wp : __ldg(wp);
        float sc = tree_f16_to_f32(is_host ? *sp : __ldg(sp));
        t64_unpack_int4(cw.x, sc, d + l32 * 8u);
        t64_unpack_int4(cw.y, sc, d + l32 * 8u + 4u);
    } else {
        *reinterpret_cast<uint4*>(d + l32 * 8u) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + l32 * 8u + 4u) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (K_DIM > 512u) {
        if (l32 < 8u) {
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r != nullptr) {
                const uint4* rp = reinterpret_cast<const uint4*>(r + 288ull + u64(l32) * 16ull);
                val = is_host ? *rp : __ldg(rp);
            }
            *reinterpret_cast<uint4*>(d + 256u + l32 * 4u) = val;
        }
    }
}

template <bool USE_BF16, u32 K_DIM>
TESSERA_FN void t64_qk_half(
    const u16 (*kv)[584], const u32 q_reg[K_DIM >> 6u][4], float red[16][36], u32 c_off,
    u32 wl, u32 krow, u32 kcol, u32 g, u32 t) {
    constexpr u32 K_STEPS = K_DIM >> 6u;
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u32 bk[4];
        tree_ldm_x4(bk, &kv[krow][(wl * K_STEPS + s) * 16u + kcol]);
        u32 a0[2] = {bk[0], bk[2]}, a1[2] = {bk[1], bk[3]};
        tree_mma16<USE_BF16>(s0, q_reg[s], a0);
        tree_mma16<USE_BF16>(s1, q_reg[s], a1);
    }
    *reinterpret_cast<float2*>(&red[g][c_off + t * 2u]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + t * 2u]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[g][c_off + 8u + t * 2u]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + 8u + t * 2u]) = make_float2(s1[2], s1[3]);
}

template <bool MX8>
TESSERA_FN float t64_safe_exp(float x, float m_max) {
    if constexpr (MX8) return (x == m_max) ? 1.0f : tree_exp2(x - m_max);
    return (x == m_max) ? 1.0f : __expf(x - m_max);
}

template <u32 KV_FMT, u32 K_DIM, u32 N_WARPS>
TESSERA_FN void t64_stage_half(
    const void* kv_ptr, const void* kv_host, const u32* ids, const u32* pt, u32 row, u32 picks,
    u32 from_list, u32 keys, const tree_mla_meta& mt, u32 p_base, u32 p_end, u32 ctx, u32 sh,
    u32 warp, u32 lane, u16 (*dst)[584]) {
#pragma unroll
    for (u32 kr = warp; kr < 16u; kr += N_WARPS) {
        u32 j = t64_pick_id(ids, row, picks, from_list, keys, mt, p_base + kr, p_end);
        if constexpr (KV_FMT == 1u) {
            t64_stage_bf16<K_DIM>(kv_ptr, kv_host, pt, mt.slot, j, ctx, sh, lane, dst[kr]);
        } else if constexpr (KV_FMT == 3u) {
            t64_stage_int4<K_DIM>(kv_ptr, kv_host, pt, mt.slot, j, ctx, sh, lane,
                                  reinterpret_cast<u32*>(dst[kr]));
        } else {
            t64_stage_fp8<K_DIM>(kv_ptr, kv_host, pt, mt.slot, j, ctx, sh, lane,
                                 reinterpret_cast<u32*>(dst[kr]));
        }
    }
}

template <bool USE_BF16, bool MX8, u32 HG, typename SM>
TESSERA_FN void t64_softmax(SM& sm, u32 vmask, float scale, u32 tid) {
    u32 sh = tid >> 3u, sp = tid & 7u, shg = sh >> 4u, shl = sh & 15u, c0 = sp << 1u;
    u32 rsw = MX8 ? ((shl & 7u) << 1u) : 0u;
    u32 sc0 = c0 ^ rsw, sc1 = (c0 + 16u) ^ rsw;
    float2 sum0 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][sc0]);
    float2 sum1 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][sc1]);
#pragma unroll
    for (u32 w = 1u; w < 4u; w++) {
        float2 t0 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][sc0]);
        float2 t1 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][sc1]);
        sum0.x += t0.x; sum0.y += t0.y; sum1.x += t1.x; sum1.y += t1.y;
    }
    float neg = tree_neg_inf();
    bool ok0 = ((vmask >> c0) & 1u) != 0u, ok1 = ((vmask >> (c0 + 1u)) & 1u) != 0u;
    bool ok2 = ((vmask >> (c0 + 16u)) & 1u) != 0u, ok3 = ((vmask >> (c0 + 17u)) & 1u) != 0u;
    float v0 = ok0 ? sum0.x * scale : neg, v1 = ok1 ? sum0.y * scale : neg;
    float v2 = ok2 ? sum1.x * scale : neg, v3 = ok3 ? sum1.y * scale : neg;
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    for (u32 d = 1u; d <= 4u; d <<= 1u) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, d));
    float om = sm.m[sh], ol = sm.l[sh], nm = fmaxf(om, tmax);
    float cv = (ol > 0.0f && om > neg) ? t64_safe_exp<MX8>(om, nm) : 0.0f;
    float pv0 = (ok0 && v0 > neg) ? t64_safe_exp<MX8>(v0, nm) : 0.0f;
    float pv1 = (ok1 && v1 > neg) ? t64_safe_exp<MX8>(v1, nm) : 0.0f;
    float pv2 = (ok2 && v2 > neg) ? t64_safe_exp<MX8>(v2, nm) : 0.0f;
    float pv3 = (ok3 && v3 > neg) ? t64_safe_exp<MX8>(v3, nm) : 0.0f;
    float ps = (pv0 + pv1) + (pv2 + pv3);
    for (u32 d = 1u; d <= 4u; d <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, d);
    if constexpr (MX8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        float pmax = (tmax >= nm) ? 1.0f : ((tmax > neg) ? tree_exp2(tmax - nm) : 0.0f), pinv;
        u32 pscale = mma::mx_scale(pmax, pinv), pidx = ((sp & 3u) << 1u) | (sp >> 2u);
        sm.p8[shg][shl][pidx] = mma::f2_e4m3x2(pv0 * pinv, pv1 * pinv);
        sm.p8[shg][shl][pidx | 8u] = mma::f2_e4m3x2(pv2 * pinv, pv3 * pinv);
        if (sp == 0u) sm.p_sc[shg][shl] = pscale;
#endif
    } else {
        sm.p16[shg][shl][sp] = tree_pack2<USE_BF16>(pv0, pv1);
        sm.p16[shg][shl][8u + sp] = tree_pack2<USE_BF16>(pv2, pv3);
    }
    if (sp == 0u) { sm.m[sh] = nm; sm.l[sh] = ol * cv + ps; sm.corr[sh] = cv; }
}

template <bool USE_BF16, u32 NT>
TESSERA_FN void t64_pv_half(
    const u16 (*kv)[584], const u32 (*p16)[16], u32 p_off, u32 d_base, u32 vrow, u32 vcol,
    u32 g, u32 t, float o[NT][4]) {
    u32 ap[4] = {p16[g][p_off + t], p16[g + 8u][p_off + t],
                 p16[g][p_off + t + 4u], p16[g + 8u][p_off + t + 4u]};
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt += 2u) {
        u32 bv[4];
        tree_ldm_x4_t(bv, &kv[vrow][d_base + nt * 8u + vcol]);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        tree_mma16<USE_BF16>(o[nt], ap, b0);
        tree_mma16<USE_BF16>(o[nt + 1u], ap, b1);
    }
}

struct Mla64Args {
    const void* q_ptr;
    const void* kv_ptr;
    const void* kv_host;
    const u32* ids;
    const u32* slots;
    const u32* positions;
    const void* sinks_ptr;
    const u32* tree_meta;
    void* out_ptr;
    float scale;
    u32 rows;
    u32 keys;
    u32 context;
    u32 heads;
    u32 picks;
    u32 from_list;
    u32 back_win;
    u32 splits;
    const u32* page_table;
    u32 page_shift;
    u32 sink_mode;
    u32 q_bf16;
    u32 sink_bf16;
    u32 y_bf16;
};

template <u32 HG, u32 OUT_W, typename SM>
TESSERA_FN bool t64_init_tile(
    const Mla64Args& a, SM& sm, u32& row, u32& h0, u32& p_begin, u32& p_end) {
    constexpr u32 H_BLK = HG * 16u;
    constexpr u32 N_THREADS = HG * 128u;
    constexpr u32 H_SHIFT = (HG == 1u) ? 4u : ((HG == 2u) ? 5u : 6u);
    constexpr u32 PART_STRIDE = OUT_W + 2u;
    u32 split = blockIdx.x, hgroups = a.heads >> H_SHIFT;
    row = blockIdx.y / hgroups;
    h0 = (blockIdx.y % hgroups) << H_SHIFT;
    if (row >= a.rows || split >= a.splits) return false;
    u32 tid = threadIdx.x;
    u32 slot = a.slots[row], pos = a.positions[row];
    u32 from = (a.back_win < 0xFFFFFFFFu && pos > a.back_win) ? (pos - a.back_win) : 0u;
    u32 base = a.tree_meta[u64(row) * 3ull];
    u32 anc_lo = a.tree_meta[u64(row) * 3ull + 1ull];
    u32 anc_hi = a.tree_meta[u64(row) * 3ull + 2ull];
    u32 range_lo = 0u, total = 0u;
    tree_range_bounds(a.from_list, a.picks, from, a.keys, base, range_lo, total);
    if (tid == 0u) {
        sm.meta.slot = slot;
        sm.meta.from = from;
        sm.meta.range_lo = range_lo;
        sm.meta.base = base;
        sm.meta.anc_lo = anc_lo;
        sm.meta.anc_hi = anc_hi;
    }
    if (tid < H_BLK) {
        sm.m[tid] = tree_neg_inf();
        sm.l[tid] = 0.0f;
        if (a.sink_mode != 0u && split == 0u) {
            u64 s_idx =
                (a.sink_mode == 2u) ? (u64(row) * u64(a.heads) + u64(h0 + tid)) : u64(h0 + tid);
            float sv = tree_load_f32_or_bf16(a.sinks_ptr, s_idx, a.sink_bf16);
            if (sv > tree_neg_inf()) {
                sm.m[tid] = sv;
                sm.l[tid] = 1.0f;
            }
        }
    }
    u32 tiles = (total + 31u) >> 5u;
    u32 per_tiles = (tiles / a.splits) + u32((tiles % a.splits) != 0u);
    u64 beg64 = u64(split) * u64(per_tiles) * 32ull;
    u64 end64 = beg64 + u64(per_tiles) * 32ull;
    if (beg64 > u64(total)) beg64 = u64(total);
    if (end64 > u64(total)) end64 = u64(total);
    p_begin = u32(beg64);
    p_end = u32(end64);
    prim::block_sync();
    if (p_begin >= p_end) {
        if (a.splits == 1u) {
            u64 ob = u64(row * a.heads + h0) * u64(OUT_W);
            for (u32 i = tid; i < H_BLK * OUT_W; i += N_THREADS) {
                tree_store_f32_or_bf16(a.out_ptr, ob + u64(i), 0.0f, a.y_bf16);
            }
        } else {
            float* part = static_cast<float*>(a.out_ptr);
            for (u32 i = tid; i < H_BLK * OUT_W; i += N_THREADS) {
                u32 lh = i / OUT_W, d = i % OUT_W;
                u64 pb = (u64(row * a.heads + h0 + lh) * u64(a.splits) + u64(split)) *
                         u64(PART_STRIDE);
                part[pb + u64(d)] = 0.0f;
            }
            if (tid < H_BLK) {
                u64 pb = (u64(row * a.heads + h0 + tid) * u64(a.splits) + u64(split)) *
                         u64(PART_STRIDE);
                part[pb + u64(OUT_W)] = sm.m[tid];
                part[pb + u64(OUT_W) + 1ull] = sm.l[tid];
            }
        }
        return false;
    }
    return true;
}

template <u32 OUT_W, u32 HG, bool MX8, typename SM>
TESSERA_FN void t64_store_o(
    const Mla64Args& a, const SM& sm, const float o[OUT_W >> 5u][4], u32 row, u32 h0, u32 d_base,
    u32 hg, u32 g, u32 t, u32 tid) {
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 H_BLK = HG * 16u;
    constexpr u32 PART_STRIDE = OUT_W + 2u;
    if (a.splits == 1u) {
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 lh = (hg << 4u) + g + (hi << 3u);
            float lv = sm.l[lh], inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            u64 ob = u64(row * a.heads + h0 + lh) * u64(OUT_W);
            if constexpr (MX8) {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt += 2u) {
                    u32 dc = d_base + nt * 8u + (t << 2u);
                    float v0 = o[nt][hi * 2u] * inv, v1 = o[nt + 1u][hi * 2u] * inv;
                    float v2 = o[nt][hi * 2u + 1u] * inv, v3 = o[nt + 1u][hi * 2u + 1u] * inv;
                    if (a.y_bf16 != 0u) {
                        *reinterpret_cast<uint2*>(static_cast<u16*>(a.out_ptr) + ob + u64(dc)) =
                            make_uint2(tree_pack2<true>(v0, v1), tree_pack2<true>(v2, v3));
                    } else {
                        *reinterpret_cast<float4*>(static_cast<float*>(a.out_ptr) + ob + u64(dc)) =
                            make_float4(v0, v1, v2, v3);
                    }
                }
            } else {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) {
                    u32 dc = d_base + nt * 8u + (t << 1u);
                    tree_store_f32_or_bf16(a.out_ptr, ob + u64(dc), o[nt][hi * 2u] * inv, a.y_bf16);
                    tree_store_f32_or_bf16(a.out_ptr, ob + u64(dc + 1u), o[nt][hi * 2u + 1u] * inv,
                                           a.y_bf16);
                }
            }
        }
    } else {
        float* part = static_cast<float*>(a.out_ptr);
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 lh = (hg << 4u) + g + (hi << 3u);
            u64 pb = (u64(row * a.heads + h0 + lh) * u64(a.splits) + u64(blockIdx.x)) *
                     u64(PART_STRIDE);
            if constexpr (MX8) {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt += 2u) {
                    u32 dc = d_base + nt * 8u + (t << 2u);
                    *reinterpret_cast<float2*>(part + pb + u64(dc)) =
                        make_float2(o[nt][hi * 2u], o[nt + 1u][hi * 2u]);
                    *reinterpret_cast<float2*>(part + pb + u64(dc + 2u)) =
                        make_float2(o[nt][hi * 2u + 1u], o[nt + 1u][hi * 2u + 1u]);
                }
            } else {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) {
                    u32 dc = d_base + nt * 8u + (t << 1u);
                    part[pb + u64(dc)] = o[nt][hi * 2u];
                    part[pb + u64(dc + 1u)] = o[nt][hi * 2u + 1u];
                }
            }
        }
        if (tid < H_BLK) {
            u64 pb = (u64(row * a.heads + h0 + tid) * u64(a.splits) + u64(blockIdx.x)) *
                     u64(PART_STRIDE);
            part[pb + u64(OUT_W)] = sm.m[tid];
            part[pb + u64(OUT_W) + 1ull] = sm.l[tid];
        }
    }
}

template <u32 KV_FMT, u32 K_DIM, u32 OUT_W, u32 HG>
TESSERA_FN void tree_mla_tc_body(const Mla64Args& a, tree_mla_tc_smem<HG>& sm) {
    constexpr bool USE_BF16 = (KV_FMT == 1u || KV_FMT == 3u);
    constexpr u32 K_STEPS = K_DIM >> 6u;
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 N_WARPS = HG * 4u;
    const void* q_ptr = a.q_ptr;
    const void* kv_ptr = a.kv_ptr;
    const void* kv_host = a.kv_host;
    const u32* ids = a.ids;
    float scale = a.scale;
    u32 keys = a.keys, context = a.context, heads = a.heads;
    u32 picks = a.picks, from_list = a.from_list;
    const u32* page_table = a.page_table;
    u32 page_shift = a.page_shift, q_bf16 = a.q_bf16;

    u32 row = 0u, h0 = 0u, p_begin = 0u, p_end = 0u;
    if (!t64_init_tile<HG, OUT_W>(a, sm, row, h0, p_begin, p_end)) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, hg = warp >> 2u, wl = warp & 3u;

    u32 q_reg[K_STEPS][4];
    u32 qh0 = h0 + (hg << 4u) + g;
    u64 qb0 = (u64(row) * u64(heads) + u64(qh0)) * u64(K_DIM);
    u64 qb8 = qb0 + u64(8u) * u64(K_DIM);
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u32 off = (wl * K_STEPS + s) * 16u + (t << 1u);
        q_reg[s][0] = tree_load_q2<USE_BF16>(q_ptr, qb0 + u64(off), q_bf16);
        q_reg[s][1] = tree_load_q2<USE_BF16>(q_ptr, qb8 + u64(off), q_bf16);
        q_reg[s][2] = tree_load_q2<USE_BF16>(q_ptr, qb0 + u64(off + 8u), q_bf16);
        q_reg[s][3] = tree_load_q2<USE_BF16>(q_ptr, qb8 + u64(off + 8u), q_bf16);
    }

    float o[NT][4];
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

    if constexpr (KV_FMT == 1u) {
        t64_stage_half<1u, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks, from_list,
                                           keys, sm.meta, p_begin, p_end, context, page_shift, warp,
                                           lane, sm.kv[0]);
        t64_cp_commit();
    }

    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool has_hi = (p0 + 16u < p_end), has_next = (p0 + 32u < p_end);
        if (tid < 32u) {
            bool ok = t64_pick_id(ids, row, picks, from_list, keys, sm.meta, p0 + tid, p_end)
                      != 0xFFFFFFFFu;
            u32 bm = __ballot_sync(0xFFFFFFFFu, ok);
            if (tid == 0u) sm.meta.valid_mask = bm;
        }
        if constexpr (KV_FMT == 1u) {
            if (has_hi) {
                t64_stage_half<1u, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks,
                                                   from_list, keys, sm.meta, p0 + 16u, p_end,
                                                   context, page_shift, warp, lane, sm.kv[1]);
                t64_cp_commit();
                t64_cp_wait1();
            } else {
                t64_cp_wait0();
            }
        } else {
            t64_stage_half<KV_FMT, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks,
                                                   from_list, keys, sm.meta, p0, p_end, context,
                                                   page_shift, warp, lane, sm.kv[0]);
            if (has_hi) {
                t64_stage_half<KV_FMT, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks,
                                                       from_list, keys, sm.meta, p0 + 16u, p_end,
                                                       context, page_shift, warp, lane, sm.kv[1]);
            }
        }
        prim::block_sync();
        u32 vmask = sm.meta.valid_mask;
        if (vmask == 0u) {
            if constexpr (KV_FMT == 1u) {
                if (has_hi) t64_cp_wait0();
            }
            if (has_next) {
                prim::block_sync();
                if constexpr (KV_FMT == 1u) {
                    t64_stage_half<1u, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks,
                                                       from_list, keys, sm.meta, p0 + 32u, p_end,
                                                       context, page_shift, warp, lane, sm.kv[0]);
                    t64_cp_commit();
                }
            }
            continue;
        }
        u32 krow = lane & 15u, kcol = (lane >> 4u) << 3u;
        if ((vmask & 0xFFFFu) != 0u)
            t64_qk_half<USE_BF16, K_DIM>(sm.kv[0], q_reg, sm.red[hg][wl], 0u, wl, krow, kcol, g, t);
        if (has_hi) {
            if constexpr (KV_FMT == 1u) {
                t64_cp_wait0();
                prim::block_sync();
            }
            if ((vmask >> 16u) != 0u)
                t64_qk_half<USE_BF16, K_DIM>(sm.kv[1], q_reg, sm.red[hg][wl], 16u, wl, krow, kcol,
                                             g, t);
        }
        prim::block_sync();
        t64_softmax<USE_BF16, false, HG>(sm, vmask, scale, tid);
        prim::block_sync();
        float c0 = sm.corr[(hg << 4u) + g], c1 = sm.corr[(hg << 4u) + g + 8u];
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
        if ((vmask & 0xFFFFu) != 0u)
            t64_pv_half<USE_BF16, NT>(sm.kv[0], sm.p16[hg], 0u, wl * (NT * 8u), krow, kcol, g, t,
                                      o);
        if constexpr (KV_FMT == 1u) {
            if (has_next) {
                prim::block_sync();
                t64_stage_half<1u, K_DIM, N_WARPS>(kv_ptr, kv_host, ids, page_table, row, picks,
                                                   from_list, keys, sm.meta, p0 + 32u, p_end,
                                                   context, page_shift, warp, lane, sm.kv[0]);
                t64_cp_commit();
            }
        }
        if ((vmask >> 16u) != 0u)
            t64_pv_half<USE_BF16, NT>(sm.kv[1], sm.p16[hg], 8u, wl * (NT * 8u), krow, kcol, g, t,
                                      o);
        if (has_next) prim::block_sync();
    }

    t64_store_o<OUT_W, HG, false>(a, sm, o, row, h0, wl * (NT * 8u), hg, g, t, tid);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 HG>
TESSERA_FN const u8* t64_nope_at(const tree_mla_mx8_smem<HG>& sm, u32 b, u32 r, u32 col) {
    return &sm.nope[b][r][(((col >> 4u) ^ (r & 7u)) << 4u) + (col & 15u)];
}

template <u32 K_DIM>
TESSERA_FN void t64_mx8_load_ptrs(
    const Mla64Args& a, const tree_mla_meta& mt, u32 row, u32 p0, u32 p_end, u32 tid,
    u64* row_ptrs, u32* masks) {
    if (tid < 128u) {
        u32 j = t64_pick_id(a.ids, row, a.picks, a.from_list, a.keys, mt, p0 + tid, p_end);
        bool valid = (j != 0xFFFFFFFFu), is_host = false;
        const u8* ptr = static_cast<const u8*>(a.kv_ptr);
        if (valid) {
            u64 kv_row = tree_kv_row_tier(a.page_table, mt.slot, j, a.context, a.page_shift, is_host);
            ptr = static_cast<const u8*>(tree_tier_ptr(a.kv_ptr, a.kv_host, is_host)) +
                  kv_row * u64(K_DIM);
        }
        row_ptrs[tid] = reinterpret_cast<u64>(ptr) | (valid ? u64(is_host) : 2ull);
        u32 bm = __ballot_sync(0xFFFFFFFFu, valid);
        if ((tid & 31u) == 0u) masks[tid >> 5u] = bm;
    }
}

template <u32 HG, u32 K_DIM, bool DEV_ONLY>
TESSERA_FN void t64_mx8_stage_kv(tree_mla_mx8_smem<HG>& sm, u32 b, u32 ptr_off, u32 tid) {
    constexpr u32 TPR = 4u * HG;
    constexpr u32 STEP = 32u / TPR;
    u32 r = tid / TPR, ls = tid & (TPR - 1u);
    u64 raw = sm.row_ptrs[ptr_off + r];
    const u8* src = reinterpret_cast<const u8*>(raw & ~3ull);
    if (!DEV_ONLY && (raw & 1ull) != 0ull) {
        if constexpr (K_DIM > 512u) {
            if (ls < 4u)
                *reinterpret_cast<uint4*>(&sm.rope[b][r][ls << 4u]) =
                    *reinterpret_cast<const uint4*>(src + 512u + (ls << 4u));
        }
#pragma unroll
        for (u32 i = 0u; i < STEP; i++) {
            u32 ch = ls + i * TPR;
            *reinterpret_cast<uint4*>(&sm.nope[b][r][(ch ^ (r & 7u)) << 4u]) =
                *reinterpret_cast<const uint4*>(src + (ch << 4u));
        }
    } else {
        u32 bytes = ((raw & 2ull) == 0ull) ? 16u : 0u;
        if constexpr (K_DIM > 512u) {
            if (ls < 4u) t64_cp_async16(&sm.rope[b][r][ls << 4u], src + 512u + (ls << 4u), bytes);
        }
#pragma unroll
        for (u32 i = 0u; i < STEP; i++) {
            u32 ch = ls + i * TPR;
            t64_cp_async16(&sm.nope[b][r][(ch ^ (r & 7u)) << 4u], src + (ch << 4u), bytes);
        }
    }
    t64_cp_commit();
}

template <u32 HG, u32 K_DIM>
TESSERA_FN void t64_mx8_qk_half(
    const tree_mla_mx8_smem<HG>& sm, u32 cur, u32 wg, const u32 qa[5][4], u32 q_sa0, u32 q_sa4,
    float red[16][32], u32 wl, u32 lane, u32 g, u32 t) {
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    u32 krow = (wg << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kcol = ((lane >> 3u) & 1u) << 4u;
    auto ldm_k = [&](u32 d[4], u32 st) {
        if (st < 4u) {
            u32 kk = (wl * 4u + st) << 5u;
            tree_ldm_x4(d, t64_nope_at(sm, cur, krow, kk + kcol));
        } else {
            tree_ldm_x4(d, &sm.rope[cur][krow][(wl << 5u) + kcol]);
        }
    };
    float s0[4] = {}, s1[4] = {};
    u32 kb[4], kbn[4];
    ldm_k(kb, 0u);
#pragma unroll
    for (u32 s = 0u; s < Q_STEPS; s++) {
        if constexpr (K_DIM > 512u) if (s == 4u && wl >= 2u) continue;
        if (s + 1u < Q_STEPS && !(K_DIM > 512u && s + 1u == 4u && wl >= 2u)) ldm_k(kbn, s + 1u);
        u32 b0[2] = {kb[0], kb[1]}, b1[2] = {kb[2], kb[3]};
        u32 sa = (s < 4u) ? q_sa0 : q_sa4;
        u16 bid_a = (s < 4u) ? u16(s) : 0u;
        mma::mma_mx8(s0, qa[s], b0, sa, 127u, bid_a);
        mma::mma_mx8(s1, qa[s], b1, sa, 127u, bid_a);
        if (s + 1u < Q_STEPS) {
            kb[0] = kbn[0]; kb[1] = kbn[1]; kb[2] = kbn[2]; kb[3] = kbn[3];
        }
    }
    u32 cb = wg << 4u, rsw = (g & 7u) << 1u;
    u32 rc0 = (cb + t * 2u) ^ rsw, rc1 = (cb + 8u + t * 2u) ^ rsw;
    *reinterpret_cast<float2*>(&red[g][rc0]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][rc0]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[g][rc1]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][rc1]) = make_float2(s1[2], s1[3]);
}

template <u32 K_DIM, u32 OUT_W, u32 HG>
TESSERA_FN void tree_mla_mx8_body(const Mla64Args& a, tree_mla_mx8_smem<HG>& sm) {
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 H_BLK = HG * 16u;
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;

    u32 row = 0u, h0 = 0u, p_begin = 0u, p_end = 0u;
    if (!t64_init_tile<HG, OUT_W>(a, sm, row, h0, p_begin, p_end)) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, hg = warp >> 2u, wl = warp & 3u;
    if (a.sink_mode != 0u && blockIdx.x == 0u && tid < H_BLK && sm.m[tid] > tree_neg_inf()) {
        sm.m[tid] *= LOG2E;
    }

    u32 qa[5][4] = {}, q_sc[5] = {};
    u64 qb0 = (u64(row) * u64(a.heads) + u64(h0 + (hg << 4u) + g)) * u64(K_DIM);
    u64 qb8 = qb0 + u64(8u) * u64(K_DIM);
#pragma unroll
    for (u32 s = 0u; s < Q_STEPS; s++) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a0 = z, b0 = z, a1 = z, b1 = z;
        if (s < 4u || (K_DIM > 512u && wl < 2u)) {
            u32 off = (s < 4u ? ((wl * 4u + s) << 5u) : (512u + (wl << 5u))) + (t << 2u);
            a0 = tree_load_q4(a.q_ptr, qb0 + u64(off), a.q_bf16);
            b0 = tree_load_q4(a.q_ptr, qb0 + u64(off + 16u), a.q_bf16);
            a1 = tree_load_q4(a.q_ptr, qb8 + u64(off), a.q_bf16);
            b1 = tree_load_q4(a.q_ptr, qb8 + u64(off + 16u), a.q_bf16);
        }
        float inv0, inv1;
        u32 sc0 = tree_mx_scale4(a0, b0, inv0) * 0x01010101u, sc1 = tree_mx_scale4(a1, b1, inv1) * 0x01010101u;
        q_sc[s] = (lane & 1u) ? sc1 : sc0;
        qa[s][0] = tree_pack4_fp8(a0, inv0); qa[s][1] = tree_pack4_fp8(a1, inv1);
        qa[s][2] = tree_pack4_fp8(b0, inv0); qa[s][3] = tree_pack4_fp8(b1, inv1);
    }
    u32 q_sa0 = (q_sc[0] & 0xFFu) | ((q_sc[1] & 0xFFu) << 8u) |
                ((q_sc[2] & 0xFFu) << 16u) | ((q_sc[3] & 0xFFu) << 24u);
    u32 q_sa4 = (K_DIM > 512u) ? q_sc[4] : 127u;

    float o[NT][4] = {};
    bool dev_only = (a.kv_host == nullptr);
    auto stage_kv = [&](u32 b, u32 ptr_off) {
        if (dev_only) t64_mx8_stage_kv<HG, K_DIM, true>(sm, b, ptr_off, tid);
        else t64_mx8_stage_kv<HG, K_DIM, false>(sm, b, ptr_off, tid);
    };
    t64_mx8_load_ptrs<K_DIM>(a, sm.meta, row, p_begin, p_end, tid, sm.row_ptrs, sm.valid_masks);
    prim::block_sync();
    stage_kv(0u, 0u);

    float scale2 = a.scale * LOG2E;
    u32 bi = 0u, d_base = wl * (NT * 8u), vrow = lane;
    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool has_next = (p0 + 32u < p_end);
        u32 cur = bi & 1u, nxt = cur ^ 1u, nbi = (bi + 1u) & 3u, vmask = sm.valid_masks[bi];
        t64_cp_wait0();
        prim::block_sync();
        if (has_next) {
            if (nbi == 0u) {
                t64_mx8_load_ptrs<K_DIM>(a, sm.meta, row, p0 + 32u, p_end, tid, sm.row_ptrs,
                                         sm.valid_masks);
                prim::block_sync();
            }
            stage_kv(nxt, nbi << 5u);
        }
        if (vmask == 0u) { bi = nbi; continue; }
        if ((vmask & 0xFFFFu) != 0u)
            t64_mx8_qk_half<HG, K_DIM>(sm, cur, 0u, qa, q_sa0, q_sa4, sm.red[hg][wl], wl, lane, g,
                                       t);
        if ((vmask >> 16u) != 0u)
            t64_mx8_qk_half<HG, K_DIM>(sm, cur, 1u, qa, q_sa0, q_sa4, sm.red[hg][wl], wl, lane, g,
                                       t);
        prim::block_sync();
        t64_softmax<false, true, HG>(sm, vmask, scale2, tid);
        prim::block_sync();
        float c0 = sm.corr[(hg << 4u) + g], c1 = sm.corr[(hg << 4u) + g + 8u];
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
        u32 pa[4] = {*reinterpret_cast<const u32*>(&sm.p8[hg][g][t << 1u]),
                     *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][t << 1u]),
                     *reinterpret_cast<const u32*>(&sm.p8[hg][g][8u + (t << 1u)]),
                     *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][8u + (t << 1u)])};
        u32 sa = sm.p_sc[hg][g + ((lane & 1u) << 3u)];
        u32 raw[4], raw_n[4];
        tree_ldm_x4_t(raw, t64_nope_at(sm, cur, vrow, d_base));
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt += 2u) {
            if (nt + 2u < NT) tree_ldm_x4_t(raw_n, t64_nope_at(sm, cur, vrow, d_base + (nt + 2u) * 8u));
            u32 even[2] = {tree_prmt(raw[0], raw[1], 0x6420u), tree_prmt(raw[2], raw[3], 0x6420u)};
            u32 odd[2] = {tree_prmt(raw[0], raw[1], 0x7531u), tree_prmt(raw[2], raw[3], 0x7531u)};
            mma::mma_mx8(o[nt], pa, even, sa, 127u);
            mma::mma_mx8(o[nt + 1u], pa, odd, sa, 127u);
            if (nt + 2u < NT) {
                raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3];
            }
        }
        bi = nbi;
    }

    if (a.splits > 1u) {
        if (tid < H_BLK && sm.m[tid] > tree_neg_inf()) sm.m[tid] *= LN2;
        prim::block_sync();
    }
    t64_store_o<OUT_W, HG, true>(a, sm, o, row, h0, d_base, hg, g, t, tid);
}

#endif  // __CUDA_ARCH__ >= 1200

#endif  // __CUDA_ARCH__ >= 800

}  // namespace

#define DEFINE_TREE_MLA_TC(NAME, FMT, KDIM, OUTW, HG, THREADS, MINBLK)                            \
    extern "C" __global__ __launch_bounds__(THREADS, MINBLK) void                                 \
    NAME(const void* q, const void* kv, const void* kv_host, const u32* ids, const u32* slots,    \
         const u32* positions, const void* sinks, const u32* tree_meta, void* out, float scale,   \
         u32 rows, u32 keys, u32 context, u32 heads, u32 picks, u32 from_list, u32 back_win,      \
         u32 splits, const u32* page_table, u32 page_shift, u32 sink_mode, u32 q_bf16,            \
         u32 sink_bf16, u32 y_bf16) {                                                             \
        (void)q; (void)kv; (void)kv_host; (void)ids; (void)slots; (void)positions; (void)sinks;   \
        (void)tree_meta; (void)out; (void)scale; (void)rows; (void)keys; (void)context;           \
        (void)heads; (void)picks; (void)from_list; (void)back_win; (void)splits;                  \
        (void)page_table; (void)page_shift; (void)sink_mode; (void)q_bf16; (void)sink_bf16;       \
        (void)y_bf16;                                                                             \
        IF_SM80_CALL(FMT, KDIM, OUTW, HG);                                                        \
    }

#define MLA64_ARGS                                                                                \
    extern __shared__ u8 raw_smem[];                                                              \
    Mla64Args args = {q, kv, kv_host, ids, slots, positions, sinks, tree_meta, out, scale, rows,  \
                      keys, context, heads, picks, from_list, back_win, splits, page_table,       \
                      page_shift, sink_mode, q_bf16, sink_bf16, y_bf16};
#define MLA64_TC(FMT, KDIM, OUTW, HG) \
    tree_mla_tc_body<FMT, KDIM, OUTW, HG>(args, *reinterpret_cast<tree_mla_tc_smem<HG>*>(raw_smem))
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && TREE_MLA_MX8
#define IF_SM80_CALL(FMT, KDIM, OUTW, HG)                                                         \
    MLA64_ARGS                                                                                    \
    if constexpr ((FMT) == 0u) {                                                                  \
        tree_mla_mx8_body<KDIM, OUTW, HG>(                                                        \
            args, *reinterpret_cast<tree_mla_mx8_smem<HG>*>(raw_smem));                           \
    } else {                                                                                      \
        MLA64_TC(FMT, KDIM, OUTW, HG);                                                            \
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define IF_SM80_CALL(FMT, KDIM, OUTW, HG) MLA64_ARGS MLA64_TC(FMT, KDIM, OUTW, HG)
#else
#define IF_SM80_CALL(FMT, KDIM, OUTW, HG) do {} while (0)
#endif

#define DEFINE_TREE_MLA_GROUP(PFX, HG, THREADS, MINBLK)                                           \
    DEFINE_TREE_MLA_TC(PFX##_fp8_v512, 0u, 576u, 512u, HG, THREADS, MINBLK)                       \
    DEFINE_TREE_MLA_TC(PFX##_bf16_v512, 1u, 576u, 512u, HG, THREADS, MINBLK)                      \
    DEFINE_TREE_MLA_TC(PFX##_int4_v512, 3u, 576u, 512u, HG, THREADS, MINBLK)                      \
    DEFINE_TREE_MLA_TC(PFX##_fp8_l512, 0u, 512u, 512u, HG, THREADS, MINBLK)                       \
    DEFINE_TREE_MLA_TC(PFX##_bf16_l512, 1u, 512u, 512u, HG, THREADS, MINBLK)                      \
    DEFINE_TREE_MLA_TC(PFX##_int4_l512, 3u, 512u, 512u, HG, THREADS, MINBLK)

DEFINE_TREE_MLA_GROUP(tree_mla16_attend, 1u, TREE_MLA16_THREADS, TREE_MLA16_MIN_BLOCKS)
DEFINE_TREE_MLA_GROUP(tree_mla32_attend, 2u, TREE_MLA32_THREADS, TREE_MLA32_MIN_BLOCKS)
DEFINE_TREE_MLA_GROUP(tree_mla64_attend, 4u, TREE_MLA64_THREADS, TREE_MLA64_MIN_BLOCKS)

#endif
