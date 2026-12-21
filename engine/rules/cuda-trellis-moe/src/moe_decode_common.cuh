// Shared definitions and helpers for CUDA decode trellis MoE.

#ifndef TESSERA_MOE_DECODE_COMMON_CUH
#define TESSERA_MOE_DECODE_COMMON_CUH

#if defined(TESSERA_CUDA)
using namespace tessera;
#if defined(TRELLIS_K6)
#define dec_fc1_k2_gen_v3 dec_fc1_k6_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k6_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k6_gen_v3
#elif defined(TRELLIS_K5)
#define dec_fc1_k2_gen_v3 dec_fc1_k5_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k5_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k5_gen_v3
#elif defined(TRELLIS_K4P5)
#define dec_fc1_k2_gen_v3 dec_fc1_k4p5_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k4p5_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k4p5_gen_v3
#endif
namespace {
constexpr u32 DEC_THREADS = 256u;
constexpr u32 DEC_GROUPED = 1u << 0u;
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1 || DEC_ONLY_KIND == 4
constexpr u32 DEC_X_BF16 = 1u << 1u, DEC_HAS_SIGNS_IN = 1u << 2u, DEC_SIGNS_IN_BF16 = 1u << 3u;
constexpr u32 DEC_X_ROUND_BF16 = 1u << 4u, DEC_UP_SOFTCAP = 1u << 5u, DEC_UP_Y_BF16 = 1u << 6u;
constexpr u32 DEC_GATE_SOFTCAP = 1u << 7u, DEC_INNER_BF16 = 1u << 8u, DEC_PLAIN_RELU2 = 1u << 9u;
constexpr u32 DEC_UP_CLAMP = 1u << 10u, DEC_GATE_CLAMP = 1u << 11u, DEC_COMPACT_ONE = 1u << 12u;
constexpr u32 DEC_GSU_SHIFT = 13u, DEC_GSV_SHIFT = 15u, DEC_USU_SHIFT = 17u, DEC_USV_SHIFT = 19u, DEC_DSU_SHIFT = 21u;
#endif
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3
constexpr u32 DEC_HAS_SIGNS_OUT = 1u << 3u, DEC_SIGNS_OUT_BF16 = 1u << 4u;
constexpr u32 DEC_DOWN_Y_BF16 = 1u << 5u, DEC_W_BF16 = 1u << 6u, DEC_NO_MIX = 1u << 7u;
constexpr u32 DEC_OUT_BF16 = 1u << 8u, DEC_DOWN_COMPACT_ONE = 1u << 9u;
constexpr u32 DEC_FIXED_MIX = 1u << 10u, DEC_DSV_SHIFT = 11u, DEC_ZERO_PHASE = 1u << 24u;
#endif
}  // namespace

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_sm70(
    const u32* wtiles, const u32* xb, u32 j, u32 lane, bool compact,
    const trellis::word_map& wm, float acc[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    u32 boff = (lane & 4u) | ((lane >> 3u) & 1u);
    trellis::Sm70Acc t;
    t.zero();
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4], qa[4], qb[2] = {0u, 0u};
        trellis::decode_tile_b<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        trellis::sm70_prep_a(fa, qa, lane);
        if (compact) {
            if ((lane & 19u) == 0u) {
                const u32* bp = xb + u * 8u + boff;
                qb[0] = bp[0];
                qb[1] = bp[2];
            }
        } else {
            trellis::sm70_btab_b(xb, u * 64u, lane, qb);
        }
        t.mma_qp(qa, qb);
    }
    t.flush_add(acc[0], lane);
}
#endif

static __device__ __forceinline__ void dec_load_scale4(const void* p, u64 off, u32 mode, float dst[4]) {
    if (mode == 2u) {
        float s = prim::from_fp16(reinterpret_cast<const u16*>(p)[off >> 7u]);
        dst[0] = dst[1] = dst[2] = dst[3] = s;
    } else if (mode == 1u) {
        uint2 h = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
        dst[0] = prim::from_fp16(u16(h.x));
        dst[1] = prim::from_fp16(u16(h.x >> 16u));
        dst[2] = prim::from_fp16(u16(h.y));
        dst[3] = prim::from_fp16(u16(h.y >> 16u));
    } else {
        trellis::load4(reinterpret_cast<const float*>(p) + off, dst);
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_compact(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, const trellis::word_map& wm,
    float acc[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    bool act = (lane < 4u);
    const u32* xb = btab + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        trellis::decode_tile_b<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * 8u) : make_uint2(0u, 0u);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[0], fa, fb);
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_compact_pair(
    const u32* wg, const u32* wu, const u32* xbg, const u32* xbu, u32 j, u32 lane,
    const trellis::word_map& wm, float acc_g[1][4], float acc_u[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    bool act = (lane < 4u);
    const u32* pg = xbg + (lane << 1u);
    const u32* pu = xbu + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fg[4], fu[4];
        trellis::decode_tile_b<K2, BOOK>(wg + (u * 8u + j) * TW, wm, fg);
        uint2 bg = act ? *reinterpret_cast<const uint2*>(pg + u * 8u) : make_uint2(0u, 0u);
        u32 fbg[2] = {bg.x, bg.y};
        trellis::mma_m16n8k16(acc_g[0], fg, fbg);
        trellis::decode_tile_b<K2, BOOK>(wu + (u * 8u + j) * TW, wm, fu);
        uint2 bu = act ? *reinterpret_cast<const uint2*>(pu + u * 8u) : make_uint2(0u, 0u);
        u32 fbu[2] = {bu.x, bu.y};
        trellis::mma_m16n8k16(acc_u[0], fu, fbu);
    }
}

static __device__ __forceinline__ void dec_store_compact(u32* tab, u32 lane, const float v[4]) {
    u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
    u32* p = tab + (ks * 8u + cl * 2u + reg);
    p[0] = trellis::f32x2_to_f16x2(v[0], v[1]);
    p[2] = trellis::f32x2_to_f16x2(v[2], v[3]);
}

#ifndef DEC_CHUNK
#define DEC_CHUNK 4u
#endif
#ifndef DEC_COMPACT_CHUNK
#define DEC_COMPACT_CHUNK 8u
#endif
#ifndef DEC_K3_BLK
#define DEC_K3_BLK (DEC_WIDE_PAR ? 3 : 4)
#endif
#ifndef DEC_FC1_K3_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define DEC_FC1_K3_BLK 3
#else
#define DEC_FC1_K3_BLK 4
#endif
#endif
#ifndef DEC_FC1_GU_BLK
#define DEC_FC1_GU_BLK 3
#endif
#ifndef DEC_FC1_GU_WIDE_BLK
#define DEC_FC1_GU_WIDE_BLK 1
#endif
#ifndef DEC_PMCGX_BLK
#define DEC_PMCGX_BLK 2
#endif
#ifndef DEC_PMUL1X_BLK
#define DEC_PMUL1X_BLK 3
#endif
#ifndef DEC_GEN_BLK
#define DEC_GEN_BLK 2
#endif
#ifndef DEC_EVICT
#define DEC_EVICT 1
#endif
#ifndef DEC_Q7X_SMEM
#define DEC_Q7X_SMEM 0
#endif
#ifndef DEC_FAST_MATH
#define DEC_FAST_MATH 0
#endif
#ifndef DEC_GU_PAR
#define DEC_GU_PAR 0
#endif
#ifndef DEC_DOWN_PAR
#define DEC_DOWN_PAR 0
#endif
#ifndef DEC_FC1_PAR
#define DEC_FC1_PAR 0
#endif
#ifndef DEC_WIDE_PAR
#define DEC_WIDE_PAR 0
#endif
#define DEC_Q7X_WT(K2) (DEC_Q7X_SMEM ? (128u * (K2)) : 0u)
// Names a hand entry from `DEC_ONLY_K`, as `dec_fc1_k4_pmul1x_v3`.
#define DEC_CAT3(a, b, c) a##b##c
#define DEC_NAME3(a, b, c) DEC_CAT3(a, b, c)
#define DEC_DN_EMITX(S, K2, B, W) DEC_DN_EMIT(S, K2, B, W)
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
#if DEC_ONLY_K2 == 3
#define DEC_Q7X_TAG k0p75
#elif DEC_ONLY_K2 == 4
#define DEC_Q7X_TAG k1
#else
#define DEC_Q7X_TAG k1p25
#endif
#endif

#if DEC_GU_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 4
#define DEC_FC1_WT_M (DEC_WIDE_PAR ? 4u : 2u)
#elif DEC_FC1_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 1
#define DEC_FC1_WT_M 2u
#else
#define DEC_FC1_WT_M 1u
#endif
#if DEC_DOWN_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 2
#define DEC_DN_WT_M (DEC_WIDE_PAR ? 4u : 2u)
#define DEC_DN_BT_M (DEC_WIDE_PAR ? 4u : 2u)
#else
#define DEC_DN_WT_M 1u
#define DEC_DN_BT_M 1u
#endif

template <u32 WT_WORDS>
union alignas(16) dec_fc1_smem {
    struct { u32 btab[2048], wtiles[2][DEC_FC1_WT_M * WT_WORDS]; } k;
    float out[8][128];
};
template <>
union alignas(16) dec_fc1_smem<0u> {
    struct { u32 btab[2048]; } k;
    float out[8][128];
};

template <u32 WT_WORDS>
union alignas(16) dec_down_smem {
    struct { u32 wtiles[2][DEC_DN_WT_M * WT_WORDS], btab[2][DEC_DN_BT_M * 512u]; } k;
    float out[8][128];
};
template <>
union alignas(16) dec_down_smem<0u> {
    struct { u32 btab[2][512]; } k;
    float out[8][128];
};

static __device__ __forceinline__ u32 dec_btab_words(bool grouped) { return grouped ? 512u : 64u; }

struct dec_slot { u32 b, raw, row0, nr, ek; const u8* mat; };

static __device__ __forceinline__ bool dec_resolve_slot(
    const u8* w, const u32* meta, u32 slot, bool mark_hit, u32 total_rows, u32 n, u32 k, u32 count,
    u32 first, u32 k2, u32 book, bool grouped, u32 sm_rids[8], dec_slot& ds) {
    u32 tid = threadIdx.x;
    if (grouped) {
        if (slot >= meta[0]) return false;
        u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0], off = td[1], nr = td[2];
        if (b >= count) return false;
        const u32* rids = meta + 1u + 3u * max_t + off;
        if (sm_rids != nullptr) {
            if (tid < nr) sm_rids[tid] = rids[tid];
            prim::block_sync();
        }
        ds.b = b; ds.raw = b; ds.row0 = off; ds.nr = nr;
        if (k2 != 0u && mark_hit && tid == 0u && (slot == 0u || td[-3] != b)) trellis::note_hit(w, b);
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) return false;
        u32 b = raw - first;
        ds.b = b; ds.raw = b; ds.row0 = slot; ds.nr = 1u;
        if (k2 != 0u && mark_hit && tid == 0u) trellis::note_hit(w, b);
    }
    ds.mat = trellis::expert_mat_b(w, n, k, k2, book, ds.b, ds.ek);
    return true;
}

static __device__ __forceinline__ void dec_stage_acc(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    u32 col = (j << 4u) + (lane >> 2u), r2 = (lane & 3u) << 1u;
    prim::block_sync();
    if (r2 < nr) { out[r2][col] = acc[0][0]; out[r2][col + 8u] = acc[0][2]; }
    if (r2 + 1u < nr) { out[r2 + 1u][col] = acc[0][1]; out[r2 + 1u][col + 8u] = acc[0][3]; }
    prim::block_sync();
}

static __device__ __forceinline__ float dec_silu(float t) {
#if DEC_FAST_MATH
    return t * __frcp_rn(1.0f + __expf(-t));
#else
    return t / (1.0f + expf(-t));
#endif
}

#endif  // TESSERA_CUDA
#endif  // TESSERA_MOE_DECODE_COMMON_CUH
