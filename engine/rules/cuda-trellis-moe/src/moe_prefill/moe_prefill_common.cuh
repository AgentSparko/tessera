#pragma once
// Shared constants, tile metadata, and helpers for prefill MoE.
#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef PF_FAST_MATH
#define PF_FAST_MATH 1
#endif
static __device__ __forceinline__ float pf_tanh(float x) {
#if PF_FAST_MATH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return tanhf(x);
#endif
}
static __device__ __forceinline__ float pf_silu(float x) {
#if PF_FAST_MATH
    return x * __frcp_rn(1.0f + __expf(-x));
#else
    return x / (1.0f + expf(-x));
#endif
}

#if !defined(PF_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PF_MX8 1
constexpr u32 PF_TILE = trellis::MX8_TILE;
#else
#define PF_MX8 0
constexpr u32 PF_TILE = 512u;
#endif
#define PF_WG2 (PF_MX8 && PF_BM == 128u && PF_THREADS == 512u)
constexpr u32 PF_NT = PF_BM >> 3u, PF_STRIDE = PF_NT * PF_TILE;
template <u32 WW>
constexpr bool pf_wt_db = (PF_MX8 != 0) || (PF_NT <= 4u) || ((2u * PF_STRIDE + 2u * WW) * 4u + 1024u <= 40960u);
#define PF_K_SMEM(WW) struct { u32 btab[2][PF_STRIDE]; u32 wtiles[pf_wt_db<WW> ? 2u : 1u][WW]; } k;
#ifndef PF_PREP_BLK
#define PF_PREP_BLK (PF_MX8 ? 6 : 4)
#endif
#ifndef PF_FC1_BLK
#if PF_WG2 || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && ((defined(PF_K2_BITS) && PF_K2_BITS >= 9) || (defined(PF_ONLY_K2) && PF_ONLY_K2 >= 9) || (defined(PF_FUSE_PREP) && defined(PF_K2_BOOK) && PF_K2_BOOK == 5)))
#define PF_FC1_BLK 1
#else
#define PF_FC1_BLK 2
#endif
#endif
#ifndef PF_DN1_BLK
#ifdef PF_DOWN_BLK
#define PF_DN1_BLK PF_DOWN_BLK
#elif defined(PF_ONLY_K2) && PF_ONLY_K2 > 8
#define PF_DN1_BLK 2
#else
#define PF_DN1_BLK (PF_MX8 ? 3 : 2)
#endif
#endif
#ifndef PF_DOWN_BLK
#define PF_DOWN_BLK (PF_WG2 ? 1 : 2)
#endif
#ifndef PF_PIPE_W
#define PF_PIPE_W 0
#endif
namespace {
constexpr u32 PF_X_BF16 = 1u << 0u, PF_HAS_SIGNS_IN = 1u << 1u, PF_SIGNS_IN_BF16 = 1u << 2u, PF_X_ROUND_BF16 = 1u << 3u;
constexpr u32 PF_GSU_SHIFT = 4u, PF_USU_SHIFT = 6u;
constexpr u32 PF_UP_SOFTCAP = 1u << 0u, PF_UP_Y_BF16 = 1u << 1u, PF_GATE_SOFTCAP = 1u << 2u, PF_INNER_BF16 = 1u << 3u, PF_UP_CLAMP = 1u << 4u, PF_GATE_CLAMP = 1u << 5u;
constexpr u32 PF_GSV_SHIFT = 6u, PF_USV_SHIFT = 8u, PF_DSU_SHIFT = 10u;
constexpr u32 PF_HAS_SIGNS_OUT = 1u << 0u, PF_SIGNS_OUT_BF16 = 1u << 1u, PF_DOWN_Y_BF16 = 1u << 2u, PF_W_BF16 = 1u << 3u, PF_DSV_SHIFT = 11u;
}
static __device__ __forceinline__ void pf_load_scale4(const void* p, u64 off, u32 mode, float dst[4]) {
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
#define PF_W4_BOOKS(B, CALL) \
    if ((B) == trellis::BOOK_PMCGX) CALL(trellis::BOOK_PMCGX); else if ((B) == trellis::BOOK_PMUL1X) CALL(trellis::BOOK_PMUL1X); \
    else if ((B) == trellis::BOOK_MUL1) CALL(trellis::BOOK_MUL1); else if ((B) == trellis::BOOK_Q7X) CALL(trellis::BOOK_Q7X); else CALL(trellis::BOOK_MCG)

static __device__ __forceinline__ void pf_store_frag(u32* tile, u32 row, u32 lane, bool valid, const float v[4]) {
#if PF_MX8
    (void)valid;
#if defined(PF_Q7X_ACT) && PF_Q7X_ACT == 1
    trellis::store_bfrag_mx4(tile, row, lane, v);
#elif defined(PF_Q7X_ACT) && PF_Q7X_ACT == 2
    trellis::store_bfrag_s8(tile, row, lane, v);
#else
    trellis::store_bfrag_mx8(tile, row, lane, v);
#endif
#else
    if (valid) trellis::store_bfrag(tile, row, lane, v); else { float z[4] = {}; trellis::store_bfrag(tile, row, lane, z); }
#endif
}
static __device__ __forceinline__ const u8* pf_mat(const u8* w, u32 n, u32 k, u32 k2, u32 book, u32 e, u32& ek) {
    return trellis::expert_mat_b(w, n, k, k2, book, e, ek);
}
static __device__ __forceinline__ void pf_cp16(void* dst, const void* src, bool pred) {
#if defined(PF_BTAB_CA) && PF_BTAB_CA != 0 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    matmul::cp16(dst, src, pred);
#endif
}
template <bool SPLIT_TI = true> static __device__ __forceinline__ void pf_cp_btab(u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (PF_TILE >> 2u);
#if PF_MX8
    if (active_ti == PF_NT) {
        constexpr u32 FULL_V4 = PF_NT * (PF_TILE >> 2u);
#pragma unroll
        for (u32 i = tid; i < FULL_V4; i += 256u) pf_cp16(dst + (i << 2u), src + (i << 2u), true);
        matmul::cp_commit();
        return;
    }
    u32 tot_ti = (PF_NT <= 4u) ? active_ti : (PF_NT == 16u ? ((active_ti + 3u) & ~3u) : ((active_ti + 1u) & ~1u));
    for (u32 i = tid; i < tot_ti * (PF_TILE >> 2u); i += 256u) pf_cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    matmul::cp_commit();
#else
    for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
    matmul::cp_commit();
    if constexpr (!SPLIT_TI) for (u32 i = n_v4 + tid; i < PF_NT * (PF_TILE >> 2u); i += 256u) reinterpret_cast<uint4*>(dst)[i] = make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <u32 K2, u32 BOOK, bool SPLIT_TI = true>
static __device__ __forceinline__ void pf_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[PF_NT][4]) {
#if PF_MX8
    if constexpr (BOOK == trellis::BOOK_Q7X || (K2 % 2u) == 0u || trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        #define PF_MM(N) trellis::blk_mma_mx8_b<K2, BOOK, N, false, (PF_PIPE_W != 0)>(wtiles, btab, j, lane, wm, acc)
        if constexpr (PF_NT == 2u) { if (active_ti <= 1u) PF_MM(1u); else PF_MM(2u); }
        else if constexpr (PF_NT == 4u) {
            if (active_ti <= 1u) PF_MM(1u); else if (active_ti == 2u) PF_MM(2u);
            else if (active_ti == 3u) PF_MM(3u); else PF_MM(4u);
        } else if constexpr (PF_NT == 16u) {
            if (active_ti <= 4u) PF_MM(4u); else if (active_ti <= 8u) PF_MM(8u);
            else if (active_ti <= 12u) PF_MM(12u); else PF_MM(16u);
        } else {
            if (active_ti <= 2u) PF_MM(2u); else if (active_ti <= 4u) PF_MM(4u);
            else if (active_ti <= 6u) PF_MM(6u); else PF_MM(8u);
        }
        #undef PF_MM
    }
#else
    const u32* xb = btab + (lane << 1u);
    #define PF_MK(N) trellis::blk_mma_b<K2, BOOK, N>(wtiles, xb, 512u, j, wm, acc)
    if constexpr (!SPLIT_TI) { (void)active_ti; PF_MK(PF_NT); }
    else if (active_ti <= 1u) PF_MK(1u); else if (active_ti <= 2u) PF_MK(2u);
    else if constexpr (PF_NT == 4u) { if (active_ti == 3u) PF_MK(3u); else PF_MK(4u); }
    else if constexpr (PF_NT == 8u) {
        if (active_ti == 3u) PF_MK(3u); else if (active_ti == 4u) PF_MK(4u);
        else if (active_ti == 5u) PF_MK(5u); else if (active_ti == 6u) PF_MK(6u);
        else if (active_ti == 7u) PF_MK(7u); else PF_MK(8u);
    }
    #undef PF_MK
#endif
}

template <u32 K4, bool SPLIT_TI = true>
static __device__ __forceinline__ void pf_run_mma_q7x(
    const u8* wg_nxt, bool has_nxt, u64 wpol, const u32* btab, u32 lane, u32 active_ti,
    const trellis::word_map& wm, u32 raw[], float acc[PF_NT][4]) {
#if PF_MX8
    (void)SPLIT_TI;
    trellis::run_mma_q7x_mx8<K4, PF_NT, true>(wg_nxt, has_nxt, wpol, btab, lane, wm, active_ti, raw, acc);
#else
    const u32* xb = btab + (lane << 1u);
    #define PF_MQ(N) trellis::blk_mma_q7x_direct<K4, N>(wg_nxt, has_nxt, wpol, xb, 512u, lane, wm, raw, acc)
    if constexpr (!SPLIT_TI) { (void)active_ti; PF_MQ(PF_NT); }
    else if (active_ti <= 1u) PF_MQ(1u); else if (active_ti <= 2u) PF_MQ(2u);
    else if constexpr (PF_NT == 4u) { if (active_ti == 3u) PF_MQ(3u); else PF_MQ(4u); }
    else if constexpr (PF_NT == 8u) {
        if (active_ti == 3u) PF_MQ(3u); else if (active_ti == 4u) PF_MQ(4u);
        else if (active_ti == 5u) PF_MQ(5u); else if (active_ti == 6u) PF_MQ(6u);
        else if (active_ti == 7u) PF_MQ(7u); else PF_MQ(8u);
    }
    #undef PF_MQ
#endif
}

// Weight L2 evict: unset auto, 0 normal, 1 first.
#ifdef PF_W_EVICT
#define PF_HALF_EVICT (PF_W_EVICT != 0)
static __device__ __forceinline__ bool pf_keep_l2(bool) { return PF_W_EVICT == 0; }
#else
#define PF_HALF_EVICT true
static __device__ __forceinline__ bool pf_keep_l2(bool keep_l2) { return keep_l2; }
#endif
static __device__ __forceinline__ u64 pf_wpol(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u64 pol;
    if (pf_keep_l2(keep_l2)) asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    (void)keep_l2; return 0ull;
#endif
}

template <u32 K2, u32 BOOK> static __device__ __forceinline__ void pf_ld_w(const u8* base, u32 tid, bool aligned, bool keep_l2, u64 pol, u32* pref) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (aligned) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs_b<K2, BOOK> / 4u; c++) {
            if (!trellis::blk_part_b<K2, BOOK>(c, tid)) continue;
            u32* d = pref + 4u * c;
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(base + 4096u * c + (tid << 4u)), "l"(pol));
        }
        return;
    }
#endif
    (void)pol;
    if (pf_keep_l2(keep_l2)) trellis::blk_load_b<K2, BOOK, false>(base, tid, aligned, pref);
    else trellis::blk_load_b<K2, BOOK, true>(base, tid, aligned, pref);
}
struct pf_fc1_tile { u32 c, t, b, raw, g_ek, u_ek; u16 nr; u8 active_ti; bool keep_l2; const u8 *g_mat, *u_mat; const u32* xslot; };
struct pf_down_tile { u32 ob0, t, b, raw, nr, active_ti, ek, num_t; bool has1, keep_l2, off, in_grid; const u8* mat; const u32* rids; };

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1 || defined(PF_FUSE_PREP)
static __device__ __forceinline__ void pf_load_su1(
    const void* su_p, const void* signs_in, u32 raw, u32 hidden, u32 col, u32 flags, u32 mode, bool has_sg, bool x_rnd, float su[4]) {
    pf_load_scale4(su_p, u64(raw) * hidden + col, mode, su);
    if (has_sg && !x_rnd) {
        float sg[4]; trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) su[i] *= sg[i];
    }
}
static __device__ __forceinline__ void pf_load_su(
    const void* gate_su, const void* up_su, const void* signs_in, u32 raw, u32 hidden, u32 col,
    u32 flags, bool has_sg, bool x_rnd, float gsu[4], float usu[4]) {
    pf_load_su1(gate_su, signs_in, raw, hidden, col, flags, (flags >> PF_GSU_SHIFT) & 3u, has_sg, x_rnd, gsu);
    pf_load_su1(up_su, signs_in, raw, hidden, col, flags, (flags >> PF_USU_SHIFT) & 3u, has_sg, x_rnd, usu);
}
static __device__ __forceinline__ void pf_load_x(
    const void* x, const void* signs_in, u32 rid, u32 hidden, u32 col, u32 flags, bool x_bf16, bool x_rnd, float xv[4]) {
    trellis::load_e4_as(x, u64(rid) * hidden + col, x_bf16, xv);
    if (x_rnd) {
        float sg[4]; trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) xv[i] = prim::round_bf16(xv[i] * sg[i]);
    }
}
static __device__ __forceinline__ void pf_scale_rot(const float xv[4], const float su[4], float v[4]) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = xv[i] * su[i];
    trellis::wht128(v, trellis::INV_SQRT128);
}
#endif
#if defined(PF_FUSE_PREP)
#define PF_FP_P , const void* x_in, const void* gate_su, const void* up_su, const void* signs_in, u32 repeat, u32 pflags
#define PF_FP_A , xpre_f, gate_su, up_su, signs_in, repeat, pflags
#define PF_FP_G , const void* gate_su, const void* up_su, const void* signs_in, u32 repeat, u32 pflags
#else
#define PF_FP_P
#define PF_FP_A
#define PF_FP_G
#endif

#if defined(PF_Q7X_SMEM) && PF_Q7X_SMEM != 0
constexpr bool PF_Q7X_DIRECT = false;
#define PF_Q7X_WW(K2) (128u * (K2))
#else
constexpr bool PF_Q7X_DIRECT = true;
#define PF_Q7X_WW(K2) 0u
#endif
template <u32 K2>
static __device__ __forceinline__ const u8* pf_q7x_open(const u8* base, u32 j, u32 lane, u64 wpol, u32 raw[]) {
    const u8* wg = trellis::q7x_warp_ptr<K2>(base, j, lane);
    trellis::q7x_load_blk<K2>(wg, lane, wpol, raw);
    return wg;
}
template <u32 K2>
static __device__ __forceinline__ void pf_ld_q7x2(
    const u8* p0, const u8* p1, bool has1, u32 tid, bool aln0, bool aln1, bool keep_l2, u64 pol, u32 pref[4]) {
    bool hi = tid >= 128u;
    u32 lt = tid & 127u;
    if (lt >= 32u * K2 || (hi && !has1)) return;
    pf_ld_w<K2, trellis::BOOK_Q7X>(hi ? p1 : p0, lt, hi ? aln1 : aln0, keep_l2, pol, pref);
}
template <u32 K2>
static __device__ __forceinline__ void pf_st_q7x_half(const u32 pref[4], u32 tid, bool want_hi, u32* dst) {
    if ((tid >= 128u) != want_hi) return;
    trellis::blk_store_q7x<K2>(pref, tid & 127u, dst);
}
template <u32 K2>
static __device__ __forceinline__ void pf_st_q7x2(const u32 pref[4], u32 tid, bool has1, u32* dst0, u32* dst1) {
    pf_st_q7x_half<K2>(pref, tid, false, dst0);
    if (has1) pf_st_q7x_half<K2>(pref, tid, true, dst1);
}
// Runs paired q7x SMEM weight loads with double-buffered MMA.
template <u32 K2, u32 BOOK, bool EVEN>
static __device__ __forceinline__ void pf_q7x_pair_loop(
    const u8* p0, const u8* p1, u64 step0, u64 step1, bool aln0, bool aln1,
    const u32* slot, u32 n, u32 tid, u32 j, u32 lane, u32 active_ti, bool keep_l2, u64 wpol,
    const trellis::word_map& wm, u32* w0, u32* w1, u32* b0, u32* b1,
    float acc0[PF_NT][4], float acc1[PF_NT][4]) {
    u32 pref[4];
    bool init1 = EVEN || (n > 1u);
    pf_ld_q7x2<K2>(p0, p1, init1, tid, aln0, aln1, keep_l2, wpol, pref);
    pf_st_q7x2<K2>(pref, tid, init1, w0, w1);
    matmul::cp_wait0(); prim::block_sync();
    for (u32 i = 0u; i < n; i += 2u) {
        bool has1 = EVEN || (i + 1u < n), has2 = i + 2u < n, has3 = EVEN ? has2 : (i + 3u < n);
        if (has1) pf_cp_btab(b1, slot + u64(i + 1u) * PF_STRIDE, tid, active_ti);
        if (has2) {
            p0 += step0; p1 += step1;
            pf_ld_q7x2<K2>(p0, p1, has3, tid, aln0, aln1, keep_l2, wpol, pref);
        }
        pf_run_mma<K2, BOOK>(w0, b0, j, lane, active_ti, wm, acc0);
        if (!has1) continue;
        matmul::cp_wait0(); prim::block_sync();
        if (has2) {
            pf_st_q7x_half<K2>(pref, tid, false, w0);
            pf_cp_btab(b0, slot + u64(i + 2u) * PF_STRIDE, tid, active_ti);
        }
        pf_run_mma<K2, BOOK>(w1, b1, j, lane, active_ti, wm, acc1);
        if (has2) {
            matmul::cp_wait0(); prim::block_sync();
            if (has3) pf_st_q7x_half<K2>(pref, tid, true, w1);
        }
    }
}
// Runs dual-OB q7x SMEM weight loads with double-buffered MMA.
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void pf_q7x_dual_loop(
    const u8* base0, u64 stride, u64 ob_step, bool aln, const u32* dslot, u32 chunks,
    u32 tid, u32 j, u32 lane, u32 active_ti, bool keep_l2, u64 wpol, const trellis::word_map& wm,
    u32* w0, u32* w1, u32* b0, u32* b1, float acc0[PF_NT][4], float acc1[PF_NT][4]) {
    u32 pref[4];
    pf_ld_q7x2<K2>(base0, base0 + ob_step, true, tid, aln, aln, keep_l2, wpol, pref);
    pf_st_q7x2<K2>(pref, tid, true, w0, w1);
    matmul::cp_wait0(); prim::block_sync();
    for (u32 c = 0u; c < chunks; c++) {
        u32* bcur = (c & 1u) ? b1 : b0;
        u32* bnxt = (c & 1u) ? b0 : b1;
        bool more = c + 1u < chunks;
        if (more) {
            pf_cp_btab(bnxt, dslot + u64(c + 1u) * PF_STRIDE, tid, active_ti);
            base0 += stride;
            pf_ld_q7x2<K2>(base0, base0 + ob_step, true, tid, aln, aln, keep_l2, wpol, pref);
        }
        pf_run_mma<K2, BOOK>(w0, bcur, j, lane, active_ti, wm, acc0);
        pf_run_mma<K2, BOOK>(w1, bcur, j, lane, active_ti, wm, acc1);
        if (more) {
            prim::block_sync();
            pf_st_q7x2<K2>(pref, tid, true, w0, w1);
            matmul::cp_wait0(); prim::block_sync();
        }
    }
}

#endif  // TESSERA_CUDA
