// Shared device helpers for tree-topology attention, indexing, and KV compaction.

#include <tessera/1/core>
#include <tessera/1/mma>

#define TREE_MLA_THREADS 256
#ifndef TREE_MLA_MIN_BLOCKS
#define TREE_MLA_MIN_BLOCKS 2
#endif
#define TREE_MLA16_THREADS 128
#ifndef TREE_MLA16_MIN_BLOCKS
#define TREE_MLA16_MIN_BLOCKS 1
#endif
#define TREE_MLA32_THREADS 256
#define TREE_MLA32_MIN_BLOCKS 1
#define TREE_MLA64_THREADS 512
#define TREE_MLA64_MIN_BLOCKS 1
#define TREE_GQA_THREADS 128
#ifndef TREE_GQA_MIN_BLOCKS
#define TREE_GQA_MIN_BLOCKS 2
#endif
#define TREE_RED_THREADS 256
#define TREE_RED_MIN_BLOCKS 2
#define TREE_IDX_THREADS 128
#ifndef TREE_IDX_MIN_BLOCKS
#define TREE_IDX_MIN_BLOCKS 2
#endif
#define TREE_IDX_QT_THREADS 256
#ifndef TREE_IDX_QT_MIN_BLOCKS
#define TREE_IDX_QT_MIN_BLOCKS 2
#endif
#define TREE_CAUSAL_THREADS 256
#define TREE_CAUSAL_MIN_BLOCKS 2
#define TREE_COMPACT_THREADS 64
#define TREE_COMPACT_MIN_BLOCKS 2
#define TREE_COMPACT_MAX_ROWS 64

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float tree_neg_inf() { return __int_as_float(0xFF800000u); }

TESSERA_FN float tree_bf16_to_f32(u16 b) { return __uint_as_float(u32(b) << 16u); }

TESSERA_FN float tree_f16_to_f32(u16 h) {
    float r;
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(r) : "h"(h));
    return r;
}

TESSERA_FN u16 tree_f32_to_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

TESSERA_FN float tree_e4m3_to_f32(u8 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h;
    u16 pair = u16(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
    float r;
    u16 lo = u16(h & 0xFFFFu);
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(r) : "h"(lo));
    return r;
#else
    u32 s = (u32(b) >> 7u) << 31u;
    u32 e = (u32(b) >> 3u) & 0xFu;
    u32 m = u32(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float v = float(m) * (1.0f / 512.0f);
        return (s != 0u) ? -v : v;
    }
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7FC00000u);
    u32 f = s | ((e + 120u) << 23u) | (m << 20u);
    return __uint_as_float(f);
#endif
}

TESSERA_FN float tree_load_f32_or_bf16(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) return tree_bf16_to_f32(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void tree_store_f32_or_bf16(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = tree_f32_to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

// KV_FMT: 0 FP8, 1 BF16, 2 F32, 3 INT4.
template <u32 KV_FMT>
TESSERA_FN float tree_load_kv(const void* p, u64 idx) {
    if constexpr (KV_FMT == 0u) {
        return tree_e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    } else if constexpr (KV_FMT == 1u) {
        return tree_bf16_to_f32(static_cast<const u16*>(p)[idx]);
    } else {
        return static_cast<const float*>(p)[idx];
    }
}

template <u32 KV_FMT, u32 K_DIM>
TESSERA_FN float tree_load_kv_row(const void* p, u64 row, u32 d) {
    if constexpr (KV_FMT == 3u) {
        constexpr u64 ROW_BYTES = (K_DIM == 512u) ? 288ull : 416ull;
        const u8* base = static_cast<const u8*>(p) + row * ROW_BYTES;
        if (d < 512u) {
            u8 byte = base[d >> 1u];
            int nib = int((byte >> ((d & 1u) << 2u)) & 0xFu) - 8;
            u16 sc_h = *reinterpret_cast<const u16*>(base + 256u + (d >> 5u) * 2u);
            return float(nib) * tree_f16_to_f32(sc_h);
        }
        u16 b = *reinterpret_cast<const u16*>(base + 288u + (d - 512u) * 2u);
        return tree_bf16_to_f32(b);
    } else {
        return tree_load_kv<KV_FMT>(p, row * u64(K_DIM) + u64(d));
    }
}

TESSERA_FN void tree_meta_load(const u32* meta, u32 row, u32& base, u64& anc_mask) {
    u64 off = u64(row) * 3ull;
    base = meta[off];
    u64 lo = u64(meta[off + 1ull]);
    u64 hi = u64(meta[off + 2ull]);
    anc_mask = lo | (hi << 32u);
}

TESSERA_FN bool tree_key_visible(u32 key, u32 from, u32 keys, u32 base, u64 anc_mask) {
    if (key < from || key >= keys) return false;
    if (key < base) return true;
    u32 off = key - base;
    return (off < 64u) && (((anc_mask >> off) & 1ull) != 0ull);
}

TESSERA_FN u64 tree_kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u) {
        is_host = false;
        return u64(slot) * u64(ctx) + u64(pos);
    }
    if (sh == 32u) {
        is_host = false;
        return u64(slot) * u64(ctx) + u64(pos % ctx);
    }
    u32 entry = pt[u64(slot) * u64(ctx) + u64(pos >> sh)];
    is_host = (entry >> 30u) != 0u;
    return (u64(entry & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

TESSERA_FN const void* tree_tier_ptr(const void* dev, const void* host, bool is_host) {
    return (is_host && host != nullptr) ? host : dev;
}

TESSERA_FN u8* tree_tier_ptr_mut(u8* dev, u8* host, bool is_host) {
    return (is_host && host != nullptr) ? host : dev;
}

TESSERA_FN void tree_range_bounds(
    u32 from_list, u32 picks, u32 from, u32 keys, u32 base, u32& range_lo, u32& total) {
    if (from_list != 0u) {
        range_lo = 0u;
        total = picks;
    } else {
        u32 hi = (base <= 0xFFFFFFBFu && base + 64u < keys) ? (base + 64u) : keys;
        range_lo = from;
        total = (hi > from) ? (hi - from) : 0u;
    }
}

TESSERA_FN void tree_split_bounds(u32 total, u32 splits, u32 split, u32& p_begin, u32& p_end) {
    u32 chunk = (total / splits) + u32((total % splits) != 0u);
    u64 beg = u64(split) * u64(chunk);
    u64 end = beg + u64(chunk);
    if (beg > u64(total)) beg = u64(total);
    if (end > u64(total)) end = u64(total);
    p_begin = u32(beg);
    p_end = u32(end);
}

struct TreeGridPos {
    u32 row;
    u32 h;
    u32 split;
    u32 tid;
    u32 lane;
};

template <u32 HEAD_SHIFT>
TESSERA_FN bool tree_grid_pos(u32 heads, u32 rows, u32 splits, TreeGridPos& gp) {
    u32 mask = (1u << HEAD_SHIFT) - 1u;
    u32 h_blocks = (heads + mask) >> HEAD_SHIFT;
    gp.row = blockIdx.x / h_blocks;
    u32 h0 = (blockIdx.x % h_blocks) << HEAD_SHIFT;
    gp.split = blockIdx.y;
    if (gp.row >= rows || gp.split >= splits) return false;
    gp.tid = threadIdx.x;
    gp.lane = gp.tid & 31u;
    gp.h = h0 + (gp.tid >> 5u);
    return true;
}

struct TreeRowCtx {
    u32 slot;
    u32 from;
    u32 base;
    u32 range_lo;
    u32 p_begin;
    u32 p_end;
    u64 anc_mask;
};

TESSERA_FN TreeRowCtx tree_row_ctx(
    const u32* slots, const u32* positions, const u32* tree_meta, u32 row, u32 back_win,
    u32 from_list, u32 picks, u32 keys, u32 splits, u32 split) {
    TreeRowCtx c;
    c.slot = slots[row];
    u32 pos = positions[row];
    c.from = (back_win < 0xFFFFFFFFu && pos > back_win) ? (pos - back_win) : 0u;
    tree_meta_load(tree_meta, row, c.base, c.anc_mask);
    u32 total = 0u;
    tree_range_bounds(from_list, picks, c.from, keys, c.base, c.range_lo, total);
    tree_split_bounds(total, splits, split, c.p_begin, c.p_end);
    return c;
}

TESSERA_FN float tree_safe_exp_diff(float x, float m_max) {
    if (x == m_max) return 1.0f;
    return expf(x - m_max);
}

// Updates online softmax safely on extreme logits.
TESSERA_FN bool tree_softmax_step(float score, float& m, float& l, float& alpha, float& w) {
    if (score == tree_neg_inf()) return false;
    float m_new = fmaxf(m, score);
    alpha = (m > tree_neg_inf()) ? tree_safe_exp_diff(m, m_new) : 0.0f;
    w = tree_safe_exp_diff(score, m_new);
    l = fmaf(l, alpha, w);
    m = m_new;
    return true;
}

TESSERA_FN float tree_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1u);
    return v;
}

#ifndef TREE_FAST_EXP2
#define TREE_FAST_EXP2 1
#endif
TESSERA_FN float tree_exp2(float x) {
#if TREE_FAST_EXP2
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN void tree_ldm_x4(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

TESSERA_FN void tree_ldm_x4_t(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

template <bool BF16>
TESSERA_FN u32 tree_pack2(float lo, float hi) {
    if constexpr (BF16) {
        u32 o;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(lo), "f"(hi));
        return o;
    }
    return mma::f32x2_to_f16x2(lo, hi);
}

template <bool BF16>
TESSERA_FN u32 tree_load_q2(const void* q, u64 idx, u32 q_bf16) {
    if constexpr (BF16) {
        if (q_bf16 != 0u) return *reinterpret_cast<const u32*>(static_cast<const u16*>(q) + idx);
    }
    return tree_pack2<BF16>(
        tree_load_f32_or_bf16(q, idx, q_bf16), tree_load_f32_or_bf16(q, idx + 1ull, q_bf16));
}

template <bool BF16>
TESSERA_FN void tree_mma16(float d[4], const u32 a[4], const u32 b[2]) {
    if constexpr (BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        mma::mma_m16n8k16(d, a, b);
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN float4 tree_load_q4(const void* q, u64 idx, u32 q_bf16) {
    if (q_bf16 != 0u) {
        uint2 v = *reinterpret_cast<const uint2*>(static_cast<const u16*>(q) + idx);
        return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                           __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(q) + idx);
}

TESSERA_FN u32 tree_pack4_fp8(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(v.x * inv, v.y * inv)) |
           (u32(mma::f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}

TESSERA_FN u32 tree_mx_scale4(float4 a, float4 b, float& inv) {
    float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1u, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u, 4));
    return mma::mx_scale(mx, inv);
}

TESSERA_FN u32 tree_prmt(u32 a, u32 b, u32 sel) {
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

#endif

}  // namespace

#endif
