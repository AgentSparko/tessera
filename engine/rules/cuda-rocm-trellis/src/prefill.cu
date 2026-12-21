#include <tessera/1/core>
#include <tessera/1/trellis>
#include <tessera/1/matmul>
#include "prefill_wide.cuh"
#include "a8.cuh"
#include "pmcgx_pre.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA)
#if DTR_MX8
#define PTR_T16_BLK DTR_T16_BLK
#else
#define PTR_T16_BLK 1
#endif
#if DTR_MX8 || !defined(PTR_PREFILL)
#define PTR_GEN16_BLK DTR_GEN16_BLK
#else
#define PTR_GEN16_BLK 1
#endif
template <u32 K2, u32 BOOK, u32 NT, bool HALF = false, bool PIPE_W = false>
static __device__ __forceinline__ void dtr_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[NT][4]) {
#if DTR_MX8
    if constexpr (NT >= 2u) if (active_ti < NT) { trellis::blk_mma_mx8_b<K2, BOOK, NT, true, PIPE_W>(wtiles, btab, j, lane, wm, acc, active_ti); return; }
    trellis::blk_mma_mx8_b<K2, BOOK, NT, false, PIPE_W>(wtiles, btab, j, lane, wm, acc);
    (void)active_ti;
#else
    const u32* xb = btab + (lane << 1u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if constexpr (NT >= 2u) trellis::sm70_blk_mma_batched<K2, BOOK, NT, HALF ? 4u : 8u, true>(wtiles, xb, HALF ? 256u : 512u, j, active_ti, wm, acc);
    else { (void)active_ti; trellis::blk_mma_b<K2, BOOK, NT>(wtiles, xb, 512u, j, wm, acc); }
#else
    if constexpr (NT >= 2u) if (active_ti < NT) { dtr_mma_loop<K2, BOOK, NT, HALF, true>(wtiles, xb, j, active_ti, wm, acc); return; }
    (void)active_ti;
    if constexpr (HALF && K2 > 8u && BOOK == trellis::BOOK_MUL1_F16 && (NT == 8u || NT == 16u)) {
        dtr_mma_wide_pipe<K2, NT>(wtiles, xb, j, wm, acc);
    } else if constexpr (HALF) dtr_mma_loop<K2, BOOK, NT, true, false>(wtiles, xb, j, NT, wm, acc);
    else trellis::blk_mma_b<K2, BOOK, NT>(wtiles, xb, 512u, j, wm, acc);
#endif
#endif
}
#if !defined(PTR_PREFILL)
// Rotates and quantizes dense inputs once per 64x128 block.
#if defined(DTR_FORCE_FP16)
extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep_f16(
#else
extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep(
#endif
    const trellis::x_t* x, const float* suh, float* out, u32 m, u32 k, u32 turned) {
    u32 c0 = blockIdx.x, rt = blockIdx.y, r0 = rt << 6u;
    if (r0 >= m) return;
    u32 nr = min(64u, m - r0), active_ti = (nr + 7u) >> 3u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    __shared__ u32 btab[DTR_STRIDE];
    u32 col = (c0 << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned != 0u) trellis::load4(suh + col, sc);
#pragma unroll
    for (u32 ti = 0u; ti < 8u; ti++) {
        if (ti >= active_ti) break;
        u32 r = (ti << 3u) + j;
        float v[4] = {};
        if (r < nr) {
            trellis::load_x4(x + u64(r0 + r) * k + col, v);
            if (turned != 0u) {
                v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                trellis::wht128(v, trellis::INV_SQRT128);
            }
        }
        trellis::store_frag<DTR_MX8>(btab + ti * DTR_TILE, j, lane, r < nr, v);
    }
    prim::block_sync();
    u32 nblk = k >> 7u, n_v4 = active_ti * (DTR_TILE >> 2u);
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) +
                                          (u64(rt) * nblk + c0) * DTR_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(btab);
    for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i];
}
#endif
template <u32 K2, u32 BOOK, bool HALF = false>
static __device__ __forceinline__ void dtr_load_w(u32* dst, const u8* gb, u32 half, bool aligned, u32 tid, u64 w_pol) {
    if constexpr (HALF) {
        constexpr u32 HW = trellis::blk_words_b<K2, BOOK> / 2u, CH = HW / 4u;
        const u8* src = gb + half * (HW * 4u);
        if (aligned) {
#pragma unroll
            for (u32 c = 0u; c < (CH + 255u) / 256u; c++) {
                u32 i = c * 256u + tid;
                if (i < CH) { u32* p = dst + (i << 2u); asm volatile("" : "+l"(p)); matmul::cp16_evict(p, src + (i << 4u), true, w_pol); }
            }
            return;
        }
        for (u32 i = tid; i < HW; i += 256u) dst[i] = trellis::ld_nc_u32(src + (i << 2u));
        return;
    }
    (void)half;
    if (aligned) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs_b<K2, BOOK> / 4u; c++) {
            if (!trellis::blk_part_b<K2, BOOK>(c, tid)) continue;
            u32* p = dst + 1024u * c + (tid << 2u);
            // Keep sm_120 ptxas from folding smem base into LDGSTS.
            asm volatile("" : "+l"(p));
            matmul::cp16_evict(p, gb + 4096u * c + (tid << 4u), true, w_pol);
        }
        return;
    }
    u32 reg[trellis::blk_regs_b<K2, BOOK>];
    trellis::blk_load_b<K2, BOOK>(gb, tid, false, reg);
    trellis::blk_store_b<K2, BOOK>(reg, tid, dst);
}
template <u32 K2, u32 BOOK, u32 NT, u32 BS, u32 WW = 2048u, bool HALF = false, u32 BW = NT * DTR_TILE, typename LoadX, typename PreMma>
static __device__ __forceinline__ void dtr_kloop(
    const u8* gb, u64 sG, bool aligned, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane, const trellis::word_map& wm,
#if defined(PTR_PREFILL)
    u32 wtiles[WW],
#else
    u32 (*wtiles)[WW],
#endif
    u32 btab[BS][BW], float acc[NT][4], LoadX load_x, PreMma&& pre, bool keep_l2 = false) {
    (void)keep_l2;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if constexpr (BOOK == trellis::BOOK_Q7X) {
#if defined(PTR_PREFILL)
        auto lx = [&](u32* dst, u32 blk) { load_x(dst, blk); };
#else
        auto lx = [&](u32* dst, u32 blk) { load_x(dst, blk, 0u); };
#endif
        trellis::kloop_q7x_pre<K2, NT, BS, (DTR_MX8 != 0), BW>(gb, sG, blk_per, active_ti, j, lane, wm, btab, acc, lx, pre);
#if !defined(PTR_PREFILL) && DTR_MX8
    } else if constexpr (BOOK == trellis::BOOK_MUL1 && BS == 2u && (K2 == 4u || K2 == 6u || K2 == 8u)) {
        if constexpr (K2 == 4u) {
            auto lx = [&](u32* dst, u32 blk) { load_x(dst, blk, 0u); };
            trellis::kloop_k2_mul1_mx8<NT>(gb, sG, blk_per, active_ti, j, lane, keep_l2, btab, acc, lx, pre);
        } else {
            constexpr u32 TB = 16u * K2, STEP = 256u * K2, HALF = 128u * K2;
            const u8* wg = gb + j * TB + (lane << 2u); u64 pol = trellis::w_cache_pol(keep_l2);
            load_x(btab[0], 0u, 0u); matmul::cp_commit();
            u32 raw0[4], raw1[4]; bool w_ok = (K2 == 8u) || (lane < 24u);
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) {
                raw0[p] = w_ok ? trellis::ld_w_u32(wg + p * STEP, pol) : 0u;
                raw1[p] = w_ok ? trellis::ld_w_u32(wg + p * STEP + HALF, pol) : 0u;
            }
            for (u32 c0 = 0u; c0 < blk_per; c0++) {
                u32 bst = c0 & 1u; bool has_nxt = (c0 + 1u < blk_per);
                matmul::cp_wait0(); prim::block_sync();
                if (has_nxt) { load_x(btab[bst ^ 1u], c0 + 1u, 0u); matmul::cp_commit(); wg += sG; }
                pre(c0, acc);
                if constexpr (K2 == 6u) trellis::run_mma_k3_mul1_mx8<NT, true>(wg, has_nxt, pol, btab[bst], lane, wm, active_ti, raw0, raw1, acc);
                else trellis::run_mma_k4_mul1_mx8<NT, true>(wg, has_nxt, pol, btab[bst], lane, wm, active_ti, raw0, raw1, acc);
            }
        }
#endif
    } else {
#if defined(PTR_PREFILL)
    if constexpr (BS == 1u) {
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            load_x(btab[0], c0); matmul::cp_commit();
            { u32 nw[trellis::blk_regs_b<K2, BOOK>]; trellis::blk_load_b<K2, BOOK, true>(gb, tid, aligned, nw); trellis::blk_store_b<K2, BOOK>(nw, tid, wtiles); }
            matmul::cp_wait0(); prim::block_sync(); pre(c0, acc); dtr_run_mma<K2, BOOK, NT>(wtiles, btab[0], j, lane, active_ti, wm, acc);
            if (c0 + 1u < blk_per) { gb += sG; prim::block_sync(); }
        }
    } else
#else
    u64 w_pol = matmul::evict_pol();
    if constexpr (HALF) {
        u32 total_h = blk_per * 2u;
        if (total_h > 0u) { load_x(btab[0], 0u, 0u); dtr_load_w<K2, BOOK, true>(wtiles[0], gb, 0u, aligned, tid, w_pol); matmul::cp_commit(); }
        for (u32 h = 0u; h < total_h; h++) {
            matmul::cp_wait0(); prim::block_sync();
            u32 st = h & 1u, nxt = h + 1u;
            if (nxt < total_h) {
                u32 nh = nxt & 1u; if (nh == 0u) gb += sG;
                load_x(btab[st ^ 1u], nxt >> 1u, nh); dtr_load_w<K2, BOOK, true>(wtiles[st ^ 1u], gb, nh, aligned, tid, w_pol); matmul::cp_commit();
            }
            dtr_run_mma<K2, BOOK, NT, true>(wtiles[st], btab[st], j, lane, active_ti, wm, acc);
        }
    } else
#endif
    {
#if defined(PTR_PREFILL)
        u32 nw[trellis::blk_regs_b<K2, BOOK>]; trellis::blk_load_b<K2, BOOK, true>(gb, tid, aligned, nw); load_x(btab[0], 0u);
#else
        constexpr bool W_DIR = (WW == 4u);
        if constexpr (!W_DIR) dtr_load_w<K2, BOOK>(wtiles[0], gb, 0u, aligned, tid, w_pol);
        if constexpr (BS == 2u) load_x(btab[0], 0u, 0u);
#endif
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 st = c0 & 1u, bst = (BS == 2u) ? st : 0u; bool has_nxt = (c0 + 1u < blk_per);
#if defined(PTR_PREFILL)
            trellis::blk_store_b<K2, BOOK>(nw, tid, wtiles);
#else
            const u8* gb_cur = gb; if constexpr (BS == 1u) { load_x(btab[0], c0, 0u); matmul::cp_commit(); }
#endif
            if (has_nxt) {
                gb += sG;
#if defined(PTR_PREFILL)
                trellis::blk_load_b<K2, BOOK, true>(gb, tid, aligned, nw); load_x(btab[bst ^ 1u], c0 + 1u);
#else
                if constexpr (!W_DIR) dtr_load_w<K2, BOOK>(wtiles[st ^ 1u], gb, 0u, aligned, tid, w_pol);
                if constexpr (BS == 2u) load_x(btab[st ^ 1u], c0 + 1u, 0u);
#endif
                matmul::cp_commit(); matmul::cp_wait1();
            } else matmul::cp_wait0();
            prim::block_sync(); pre(c0, acc);
#if defined(PTR_PREFILL)
            dtr_run_mma<K2, BOOK, NT>(wtiles, btab[bst], j, lane, active_ti, wm, acc);
#else
            dtr_run_mma<K2, BOOK, NT, false, W_DIR>(W_DIR ? reinterpret_cast<const u32*>(gb_cur) : wtiles[st], btab[bst], j, lane, active_ti, wm, acc);
#endif
            if (has_nxt) prim::block_sync();
        }
    }
    }
    if constexpr (trellis::book_scale<BOOK>() != 1.0f) { constexpr float s = trellis::book_scale<BOOK>();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) { acc[ti][0] *= s; acc[ti][1] *= s; acc[ti][2] *= s; acc[ti][3] *= s; } }
}
#if !defined(PTR_PREFILL)
template <u32 K2, u32 BOOK, u32 NT, bool TURNED, bool SPLIT, bool ROT_OUT = false, typename S>
static __device__ __forceinline__ void dtr_pre_body(const float* xpre_f, const u8* w, const float* svh, const trellis::o_t* other, const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, S& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    u32 blk_total = k >> 7u, xslot = (mode >> EPI_SLOT_SHIFT) & 3u;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f) + u64(xslot) * u64((m + 63u) >> 6u) * blk_total * DTR_STRIDE;
    u32 nblk = n >> 7u, mb = (m + 8u * NT - 1u) / (8u * NT);
    u32 ob_in = SPLIT ? (blockIdx.x % nblk) : blockIdx.x, p = SPLIT ? (blockIdx.x / nblk) : 0u;
    if (ob_in >= nblk || p >= ks || blockIdx.y >= mb) return;
    u32 ob = ob_in, rblk = blockIdx.y;
    if constexpr (!SPLIT) matmul::swizzle(nblk, mb, ob_in, blockIdx.y, ob, rblk, DTR_PRE_SWIZZLE);
    u32 r0 = rblk * (8u * NT);
    if (r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), active_ti = (nr + 7u) >> 3u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = SPLIT ? (blk_total / ks) : blk_total, ib0 = SPLIT ? (p * blk_per) : 0u;
    bool aligned = (reinterpret_cast<u64>(w + trellis::HEAD) & 15ull) == 0ull;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = trellis::tile_ptr_b<K2, BOOK>(w, k, n, 0u, ib0 << 3u, ob, input_side);
    trellis::word_map wm = trellis::book_map_b<K2, BOOK, DTR_MX8>(lane);
    float acc[NT][4];
    if constexpr (DTR_A8 != 0) {
        u64 a8_slot = u64((m + 63u) >> 6u) * (u64(blk_total) * 2048u + (DTR_A8 == 1 ? 64u : 64u * blk_total));
        a8::dense<K2, NT, DTR_A8 == 1>(gb, sG, aligned, blk_per, active_ti, tid, j, lane, wm, sm, acc, xpre_f + u64(xslot) * a8_slot, m, blk_total, r0, ib0);
    }
    else {
        constexpr bool FOLD_RBLK = (NT >= 8u && NT % 8u == 0u);
        u64 x_off = FOLD_RBLK ? (u64(rblk) * (NT / 8u) * blk_total + ib0) : u64(ib0);
        const u32* xpre_k = xpre + x_off * DTR_STRIDE;
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
        bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
        bool keep_l2 = (mb > 1u);
#else
        bool keep_l2 = false;
#endif
        dtr_kloop<K2, BOOK, NT, S::BS, S::WW, S::HALF, S::BW>(gb, sG, aligned, blk_per, active_ti, tid, j, lane, wm, sm.k.wtiles, sm.k.btab, acc, [&](u32* dst, u32 c0, u32 half) {
            dtr_load_x<NT, S::HALF>(dst, xpre_k, c0, half, blk_total, FOLD_RBLK ? 0u : rblk, active_ti, tid);
        }, trellis::no_rescale<NT>, keep_l2);
    }
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    if constexpr (SPLIT) {
        u32 nblk_s = n >> 7u, ob_s = blockIdx.x % nblk_s, p_s = blockIdx.x / nblk_s, r0_s = blockIdx.y * (8u * NT);
        trellis::y_t* pp = out + (u64(ob_s) * ks + p_s) * m * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 r = r0_s + (ti << 3u) + rc;
            if (r < m) { trellis::store_y(pp, u64(r) * 128u + col, acc[ti][0]); trellis::store_y(pp, u64(r) * 128u + col + 8u, acc[ti][2]); }
            if (r + 1u < m) { trellis::store_y(pp, u64(r + 1u) * 128u + col, acc[ti][1]); trellis::store_y(pp, u64(r + 1u) * 128u + col + 8u, acc[ti][3]); }
        }
        return;
    }
    if constexpr (!TURNED) {
        u32 ob0 = ob << 7u, c0 = ob0 + col, c1 = c0 + 8u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 r = r0 + (ti << 3u) + rc;
            if (r < m) { u64 off0 = u64(r) * n; trellis::store_y(out, off0 + c0, matmul::epilogue(acc[ti][0], other, off0 + c0, c0, mode, bias_p)); trellis::store_y(out, off0 + c1, matmul::epilogue(acc[ti][2], other, off0 + c1, c1, mode, bias_p)); }
            if (r + 1u < m) { u64 off1 = u64(r + 1u) * n; trellis::store_y(out, off1 + c0, matmul::epilogue(acc[ti][1], other, off1 + c0, c0, mode, bias_p)); trellis::store_y(out, off1 + c1, matmul::epilogue(acc[ti][3], other, off1 + c1, c1, mode, bias_p)); }
        }
        return;
    }
    u32 base = (ob << 7u) + (lane << 2u), eb = epi::code(mode);
    float sc[4], bias[4] = {}, suh_n[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    trellis::load4(svh + base, sc);
    if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
    else if constexpr (!ROT_OUT) {
        if (eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
    }
    if constexpr (ROT_OUT) trellis::load4(reinterpret_cast<const float*>(bias_p) + base, suh_n);
    constexpr u32 E_STEP = ROT_OUT ? ((NT < 4u) ? NT : 4u) : S::EP_STEP;
    bool cs_out = !ROT_OUT && (DTR_OUT_STREAM_MB > 0u) &&
        ((u64(m) * n * sizeof(trellis::y_t)) >> 20u) >= DTR_OUT_STREAM_MB;
#pragma unroll
    for (u32 h = 0u; h < NT; h += E_STEP) {
        if (h >= active_ti) break;
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < E_STEP; ti++) {
            u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc;
            if constexpr (ROT_OUT) {
                if (r < nr) { sm.e.out[lr][col] = acc[h + ti][0]; sm.e.out[lr][col + 8u] = acc[h + ti][2]; }
                if (r + 1u < nr) { sm.e.out[lr + 1u][col] = acc[h + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[h + ti][3]; }
            } else {
                if (r < nr) { sm.ep[lr][col] = acc[h + ti][0]; sm.ep[lr][col + 8u] = acc[h + ti][2]; }
                if (r + 1u < nr) { sm.ep[lr + 1u][col] = acc[h + ti][1]; sm.ep[lr + 1u][col + 8u] = acc[h + ti][3]; }
            }
        }
        prim::block_sync();
        if constexpr (ROT_OUT) {
            u32 n_ti = min(E_STEP, active_ti - h);
#pragma unroll
            for (u32 ti = 0u; ti < E_STEP; ti++) {
                if (ti >= n_ti) break;
                u32 r = ((h + ti) << 3u) + j;
                float v[4] = {};
                if (r < nr) {
                    trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128);
                    v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                    matmul::apply_epi4(other, u64(r0 + r) * n + base, bias, v, mode);
                    v[0] *= suh_n[0]; v[1] *= suh_n[1]; v[2] *= suh_n[2]; v[3] *= suh_n[3];
                    trellis::wht128(v, trellis::INV_SQRT128);
                }
                trellis::store_frag<DTR_MX8>(sm.e.rot + ti * DTR_TILE, j, lane, r < nr, v);
            }
            prim::block_sync();
            u32 g = (r0 >> 3u) + h, rt = g >> 3u, sub_ti = g & 7u, n_v4 = n_ti * (DTR_TILE >> 2u);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + (u64(rt) * nblk + ob) * DTR_STRIDE + sub_ti * DTR_TILE);
            const uint4* src = reinterpret_cast<const uint4*>(sm.e.rot);
            for (u32 i = tid; i < n_v4; i += 256u) trellis::store_cs_v4(dst + i, src[i]);
        } else {
#pragma unroll 1
            for (u32 ti = 0u; ti < E_STEP; ti++) {
                u32 r = ((h + ti) << 3u) + j;
                if (r < nr) {
                    float v[4];
                    trellis::load4(&sm.ep[(ti << 3u) + j][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128);
                    v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                    u64 off = u64(r0 + r) * n + base;
                    if (eb != 0u) dtr_apply_epi4(other, off, bias, v, mode, cs_out);
                    if (cs_out) dtr_store_y4_cs(out + off, make_float4(v[0], v[1], v[2], v[3]));
                    else trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
                }
            }
        }
    }
}
#define DTR_PRE_P                                                                              \
    const float* xpre, const u8* w, const float* svh, const trellis::o_t* other,               \
    const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k
#define DTR_PRE_A xpre, w, svh, other, bias_p, out, m, n, k

template <u32 K, u32 BOOK, u32 NT, bool SPLIT, typename SM>
static __device__ __forceinline__ void dtr_pre_k(DTR_PRE_P, u32 turned, u32 mode, u32 ks, SM& sm) {
    if constexpr (SPLIT) dtr_pre_body<K, BOOK, NT, false, true>(DTR_PRE_A, mode, ks, sm);
    else if (turned != 0u) dtr_pre_body<K, BOOK, NT, true, false>(DTR_PRE_A, mode, ks, sm);
    else dtr_pre_body<K, BOOK, NT, false, false>(DTR_PRE_A, mode, ks, sm);
}
#if !defined(PRE_ONLY_DTR_GEN)
#define DTR_PRE_DEF(NAME, NT, SPLIT, ROT, MIN_BLK)                                              \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, MIN_BLK) void NAME(                    \
        const float* xpre, const u8* w, const float* svh, const trellis::o_t* other,            \
        const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k, u32 bits, u32 book,           \
        u32 turned, u32 mode, u32 ks) {                                                         \
        (void)bits; (void)book; (void)turned;                                                   \
        __shared__ dtr_pre_smem<NT, 2048u, SPLIT> sm;                                           \
        dtr_pre_body<8u, trellis::BOOK_MCG, NT, true, SPLIT, ROT>(                              \
            xpre, w, svh, other, bias_p, out, m, n, k, mode, ks, sm);                           \
    }
DTR_PRE_DEF(dtr_pre_k4_t4, 4u, false, false, DTR_T4_BLK)
DTR_PRE_DEF(dtr_pre_k4_t4s, 4u, true, false, DTR_T4_BLK)
DTR_PRE_DEF(dtr_pre_k4_t4r, 4u, false, true, DTR_T4_BLK)
DTR_PRE_DEF(dtr_pre_k4_t8, 8u, false, false, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t8s, 8u, true, false, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t8r, 8u, false, true, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t12, 12u, false, false, DTR_T12_BLK)
DTR_PRE_DEF(dtr_pre_k4_t12s, 12u, true, false, DTR_T12_BLK)
DTR_PRE_DEF(dtr_pre_k4_t12r, 12u, false, true, DTR_T12_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16, 16u, false, false, DTR_T16_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16s, 16u, true, false, DTR_T16_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16r, 16u, false, true, DTR_T16_BLK)
#endif
#if !defined(PRE_ONLY_DTR_K4)
#if defined(PRE_ONLY_BOOK) && defined(PRE_ONLY_K2) \
    && (PRE_ONLY_BOOK == 6 || (DTR_MX8 && PRE_ONLY_BOOK == 1 && (PRE_ONLY_K2 == 4 || PRE_ONLY_K2 == 6 || PRE_ONLY_K2 == 8)))
#define DTR_PK2_W 0u
#elif defined(PRE_ONLY_K2) && PRE_ONLY_K2 > 8
#define DTR_PK2_W 3072u
#elif defined(PRE_ONLY_K2_GEN) && defined(PRE_ONLY_K2) && (PRE_ONLY_K2 == 3 || PRE_ONLY_K2 == 4)
#define DTR_PK2_W (256u * PRE_ONLY_K2)
#else
#define DTR_PK2_W 2048u
#endif
#if defined(PRE_ONLY_SPLIT)
#define DTR_PK2_SPLIT true
#define DTR_SFX2(A, B) A##B
#define DTR_PK2_SFX(NAME) DTR_SFX2(NAME, s)
#elif defined(PRE_ONLY_ROT)
#define DTR_PK2_SPLIT false
#define DTR_SFX2(A, B) A##B
#define DTR_PK2_SFX(NAME) DTR_SFX2(NAME, r)
#else
#define DTR_PK2_SPLIT false
#define DTR_PK2_SFX(NAME) NAME
#endif
#if DTR_PK2_W <= 1024u
#define DTR_PK2_16_BLK ((__CUDA_ARCH__ == 750) ? 1 : (DTR_GEN16_BLK < 2 ? DTR_GEN16_BLK : 2))
#else
#define DTR_PK2_16_BLK PTR_GEN16_BLK
#endif
#if PRE_ONLY_NT == 16
#define DTR_PK2_BLK DTR_PK2_16_BLK
#elif PRE_ONLY_NT == 12
#define DTR_PK2_BLK DTR_GEN12_BLK
#elif PRE_ONLY_NT == 8
#if defined(DTR_GEN8_DEFAULT) && !DTR_MX8 && DTR_PK2_W > 2048u && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DTR_PK2_BLK 3
#elif defined(DTR_GEN8_DEFAULT) && DTR_PMCGX_PRE
#define DTR_PK2_BLK 4
#elif defined(DTR_GEN8_DEFAULT) && DTR_MX8 && PRE_ONLY_BOOK == 1 && (PRE_ONLY_K2 == 4 || PRE_ONLY_K2 == 6 || PRE_ONLY_K2 == 8)
#define DTR_PK2_BLK 3
#else
#define DTR_PK2_BLK DTR_GEN8_BLK
#endif
#else
#if defined(DTR_GEN4_DEFAULT) && DTR_MX8 && PRE_ONLY_BOOK == 1 && (PRE_ONLY_K2 == 4 || PRE_ONLY_K2 == 6 || PRE_ONLY_K2 == 8)
#define DTR_PK2_BLK 3
#else
#define DTR_PK2_BLK DTR_GEN4_BLK
#endif
#endif
#if defined(PRE_ONLY_ROT)
#define DTR_PK2_BODY(K2, BOOK, NT) dtr_pre_body<K2, BOOK, NT, true, false, true>(DTR_PRE_A, mode, ks, sm)
#elif DTR_PMCGX_PRE
#if defined(PRE_ONLY_TURNED)
#define DTR_PK2_BODY(K2, BOOK, NT) pmcgx_pre::run<NT, DTR_PRE_SWIZZLE, DTR_OUT_STREAM_MB>(DTR_PRE_A, PRE_ONLY_TURNED != 0, mode, ks, sm)
#else
#define DTR_PK2_BODY(K2, BOOK, NT) pmcgx_pre::run<NT, DTR_PRE_SWIZZLE, DTR_OUT_STREAM_MB>(DTR_PRE_A, turned != 0u, mode, ks, sm)
#endif
#elif defined(PRE_ONLY_TURNED)
#define DTR_PK2_BODY(K2, BOOK, NT) dtr_pre_body<K2, BOOK, NT, !DTR_PK2_SPLIT && (PRE_ONLY_TURNED != 0), DTR_PK2_SPLIT>(DTR_PRE_A, mode, ks, sm)
#else
#define DTR_PK2_BODY(K2, BOOK, NT) dtr_pre_k<K2, BOOK, NT, DTR_PK2_SPLIT>(DTR_PRE_A, turned, mode, ks, sm)
#endif
#define DTR_PK2_DEF(NAME, K2, BOOK, NT, BLK)                                                    \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void DTR_PK2_SFX(NAME)(           \
        DTR_PRE_P, u32 bits, u32 book, u32 turned, u32 mode, u32 ks) {                          \
        (void)bits; (void)book; (void)turned; __shared__ DTR_PK2_SM(NT) sm;                     \
        DTR_PK2_BODY(K2, BOOK, NT);                                                             \
    }
#if !defined(PRE_ONLY_K2_GEN) && defined(PRE_ONLY_BOOK)
#define DTR_PGEN_CAT(NT, K2, BOOK) dtr_pre_gen##NT##_k##K2##_b##BOOK
#define DTR_PGEN_NAME(NT, K2, BOOK) DTR_PGEN_CAT(NT, K2, BOOK)
// Only the `bits` and `book` branch of this launch.
DTR_PK2_DEF(DTR_PGEN_NAME(PRE_ONLY_NT, PRE_ONLY_K2, PRE_ONLY_BOOK), PRE_ONLY_K2, PRE_ONLY_BOOK,
            PRE_ONLY_NT, DTR_PK2_BLK)
#elif defined(PRE_ONLY_K2_GEN) && (!DTR_MX8 || PRE_ONLY_BOOK == 3 || PRE_ONLY_BOOK == 5)
#define DTR_PK2_N2(P, NT) P##_##NT
#define DTR_PK2_N(P, NT) DTR_PK2_N2(P, NT)
#define DTR_PK2_T(P, K2, BOOK) DTR_PK2_DEF(DTR_PK2_N(P, PRE_ONLY_NT), K2, BOOK, PRE_ONLY_NT, DTR_PK2_BLK)
#define DTR_PMUL_N(K2) DTR_PMUL_N2(K2)
#if PRE_ONLY_BOOK == 3
DTR_PK2_T(DTR_PMUL_N(PRE_ONLY_K2), PRE_ONLY_K2, trellis::BOOK_PMUL1X_F16)
#elif PRE_ONLY_BOOK == 4 && PRE_ONLY_K2 == 3
DTR_PK2_T(dtr_pre_pmul1x_k3, 3u, trellis::BOOK_PMUL1X)
#elif PRE_ONLY_BOOK == 4
DTR_PK2_T(dtr_pre_pmul1x_k5, 5u, trellis::BOOK_PMUL1X)
#elif PRE_ONLY_BOOK == 5
DTR_PK2_T(dtr_pre_m1f, PRE_ONLY_K2, trellis::BOOK_MUL1_F16)
#elif PRE_ONLY_K2 == 3
DTR_PK2_T(dtr_pre_pmcgx_k3, 3u, trellis::BOOK_PMCGX)
#else
DTR_PK2_T(dtr_pre_pmcgx_k5, 5u, trellis::BOOK_PMCGX)
#endif
#endif
#endif
// Sums split-K partials with output rotation and fused epilogue.
extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_RED_BLK) void dtr_reduce_epi(
    const float* part, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 m, u32 n, u32 ks, u32 turned, u32 mode) {
    u32 ob = blockIdx.x, nblk = n >> 7u;
    if (ob >= nblk) return;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = (blockIdx.y << 3u) + j;
    bool rot_out = epi::rot_out(mode);
    if (!rot_out && r >= m) return;
    u32 base = (ob << 7u) + (lane << 2u), eb = epi::code(mode);
    float v[4] = {};
    if (r < m) {
        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f}, bias[4] = {};
        if (turned != 0u) trellis::load4(svh + base, sc);
        if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
        else if (!rot_out && eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
        const float* pb = part + u64(ob) * ks * m * 128u + u64(r) * 128u + (lane << 2u);
        for (u32 p = 0u; p < ks; p++) {
            float4 w = trellis::ld_cg_f4(pb + u64(p) * m * 128u);
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        if (turned != 0u) {
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        }
        u64 off = u64(r) * n + base;
        matmul::apply_epi4(other, off, bias, v, mode);
        if (!rot_out) {
            trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
            return;
        }
        float suh_n[4];
        trellis::load4(reinterpret_cast<const float*>(bias_p) + base, suh_n);
        v[0] *= suh_n[0]; v[1] *= suh_n[1]; v[2] *= suh_n[2]; v[3] *= suh_n[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    __shared__ u32 sm_rot[DTR_TILE];
    trellis::store_frag<DTR_MX8>(sm_rot, j, lane, r < m, v);
    prim::block_sync();
    constexpr u32 NV4 = DTR_TILE >> 2u;
    if (tid < NV4) {
        u32 rt = blockIdx.y >> 3u, ti = blockIdx.y & 7u;
        uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) +
                                              (u64(rt) * nblk + ob) * DTR_STRIDE + ti * DTR_TILE);
        dst[tid] = reinterpret_cast<const uint4*>(sm_rot)[tid];
    }
}
#elif defined(PTR_CAST_ONLY)
// Vectorized F32-to-BF16 cast after F32-accumulated MoE Mix.
#ifdef PTR_CAST_BLK
#define PTR_CAST_BOUNDS __launch_bounds__(DTR_THREADS, PTR_CAST_BLK)
#else
#define PTR_CAST_BOUNDS __launch_bounds__(DTR_THREADS)
#endif
extern "C" __global__ PTR_CAST_BOUNDS void ptr_cast_bf16(const float* __restrict__ src, u16* __restrict__ dst, u32 n_v4) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_v4) { float4 v = reinterpret_cast<const float4*>(src)[i]; reinterpret_cast<uint2*>(dst)[i] = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w)); }
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template <u32 NT, bool K2_L2 = false>
union alignas(16) ptr_pre_smem {
    static constexpr u32 BS_K23 = DTR_MX8 ? 2u : 1u, BS_K4 = (NT == 8u && DTR_MX8) ? 2u : 1u;
    struct { u32 btab[BS_K23][NT * DTR_TILE]; u32 wtiles[1536]; } k23;
    struct { u32 btab[BS_K4][NT * DTR_TILE]; u32 wtiles[trellis::runtime_words]; } k4;
    struct { float out[32][128]; u32 rot[4u * DTR_TILE]; u32 rids[8u * NT]; float wts[8u * NT]; } e;
};
template <u32 NT>
union alignas(16) ptr_pre_smem<NT, true> {
    struct { u32 btab[2][NT * DTR_TILE]; } k23;
    struct { float out[32][128]; u32 rot[4u * DTR_TILE]; u32 rids[8u * NT]; float wts[8u * NT]; } e;
};
constexpr u32 PTR_XSLOT1 = 8u, PTR_TILE_OUT = 16u, PTR_TILE_EXTRA = 32u, PTR_ROT_OUT = 64u, PTR_MIX_OUT = 128u;
constexpr u32 PTR_ZERO_PHASE = 1u << 24u, PTR_MIX_W_BF16 = 1u << 25u, PTR_MIX_IN_BF16 = 1u << 26u;
constexpr u32 PTR_SU_IN = 1u << 27u;
#if DTR_MX8 && defined(X_BF16)
#define PTR_PREP_FN ptr_prep_bf16
#define PTR_PREP2_FN ptr_prep2_bf16
#elif DTR_MX8
#define PTR_PREP_FN ptr_prep
#define PTR_PREP2_FN ptr_prep2
#elif defined(X_BF16)
#define PTR_PREP_FN ptr_prep_f16_bf16
#define PTR_PREP2_FN ptr_prep2_f16_bf16
#else
#define PTR_PREP_FN ptr_prep_f16
#define PTR_PREP2_FN ptr_prep2_f16
#endif
#if DTR_MX8
static __device__ __forceinline__ void ptr_store_cs_u32(u32* dst, u32 v) { asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory"); }
static __device__ __forceinline__ void ptr_store_mx8_direct(u32* g_tile, u8* sm_sb, u32 row, u32 lane, const float v[4]) {
    float inv, amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    u32 sb = trellis::mx_scale(amax, inv), ks32 = lane >> 3u, sub = lane & 7u;
    u32 q0 = trellis::f2_e4m3x2(v[0] * inv, v[1] * inv), q1 = trellis::f2_e4m3x2(v[2] * inv, v[3] * inv);
    u32 q0_m = __shfl_xor_sync(0xFFFFFFFFu, q0, 2), q1_m = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 word = ((sub >> 1u) & 1u) ? (q1_m | (q1 << 16u)) : (q0 | (q0_m << 16u));
    ptr_store_cs_u32(g_tile + ks32 * 64u + row * 8u + sub, __shfl_sync(0xFFFFFFFFu, word, (ks32 << 3u) | ((sub & 1u) << 2u) | (sub & 2u) | (sub >> 2u)));
    if (sub == 0u) sm_sb[ks32 * 8u + row] = u8(sb);
}
#endif
static __device__ __forceinline__ bool ptr_prep_tile(
    const u32* meta, u32 rows, u32 k, u32 count, u32 repeat, u32 bm, u32& c0, u32& t, u32& max_t, u32& b, u32& nr, u32* sm_rids) {
    c0 = blockIdx.x; t = blockIdx.y;
    if (c0 >= (k >> 7u) || t >= meta[0]) return false;
    max_t = min(rows, (rows / bm) + count + 1u);
    const u32 *tiles = meta + 1u, *order = tiles + 3u * max_t;
    b = tiles[3u * t]; nr = tiles[3u * t + 2u];
    if (b >= count) return false;
    if (threadIdx.x < nr) sm_rids[threadIdx.x] = order[tiles[3u * t + 1u] + threadIdx.x] / repeat;
    prim::block_sync();
    return true;
}
// Scales and rotates with the contraction of grouped `stage_row`.
static __device__ __forceinline__ void ptr_rot(float v[4], const float* s) {
    v[0] *= s[0]; v[1] = __fmul_rn(v[1], s[1]); v[2] = __fmul_rn(v[2], s[2]); v[3] *= s[3];
    trellis::wht128(v, trellis::INV_SQRT128);
}
template <bool DUAL>
static __device__ __forceinline__ void ptr_prep_body(
    const trellis::x_t* x, const u32* meta, const float* su0, const float* su1, float* out,
    u32 rows, u32 k, u32 count, u32 repeat, u32 first, u32 bm, u32 turned) {
#if DTR_MX8
    __shared__ u32 sm_rids[128]; __shared__ alignas(16) u8 sm_sb[DUAL ? 2u : 1u][16][32];
#else
    __shared__ u32 btab[DUAL ? 2u : 1u][DTR_STRIDE], sm_rids[128];
#endif
    u32 c0, t, max_t, b, nr, tid = threadIdx.x, nblk = k >> 7u;
    if (!ptr_prep_tile(meta, rows, k, count, repeat, bm, c0, t, max_t, b, nr, sm_rids)) return;
    u32 lane = tid & 31u, j = tid >> 5u, col = (c0 << 7u) + (lane << 2u), nt = bm >> 3u;
    (void)first; u64 su_off = u64(b) * k + col, slot_stride = u64(max_t) * nblk * (nt * DTR_TILE);
    float sc0[4] = {1.0f, 1.0f, 1.0f, 1.0f}, sc1[4];
    if (DUAL || turned != 0u) trellis::load4(su0 + su_off, sc0);
    if constexpr (DUAL) trellis::load4(su1 + su_off, sc1);
    u32* base_out = reinterpret_cast<u32*>(out) + (u64(t) * nblk + c0) * (nt * DTR_TILE);
    auto load_rot = [&](u32 rid, float v0[4], float v1[4]) {
        trellis::load_x4(x + u64(rid) * k + col, v0);
        if constexpr (DUAL) { for (u32 i = 0u; i < 4u; i++) v1[i] = v0[i]; ptr_rot(v1, sc1); }
        if (DUAL || turned != 0u) ptr_rot(v0, sc0);
    };
#if DTR_MX8
    u32 active_ti = (nr + 7u) >> 3u, ti_s = tid >> 3u, w = tid & 7u;
    for (u32 ti = 0u; ti < active_ti; ti++) {
        u32 lr = (ti << 3u) + j; float v0[4] = {}, v1[4] = {};
        if (lr < nr) load_rot(sm_rids[lr], v0, v1);
        ptr_store_mx8_direct(base_out + ti * DTR_TILE, sm_sb[0][ti], j, lane, v0);
        if constexpr (DUAL) ptr_store_mx8_direct(base_out + slot_stride + ti * DTR_TILE, sm_sb[1][ti], j, lane, v1);
    }
    prim::block_sync();
    if (ti_s < active_ti) {
        ptr_store_cs_u32(base_out + ti_s * DTR_TILE + 256u + w, reinterpret_cast<const u32*>(sm_sb[0][ti_s])[w]);
        if constexpr (DUAL) ptr_store_cs_u32(base_out + slot_stride + ti_s * DTR_TILE + 256u + w, reinterpret_cast<const u32*>(sm_sb[1][ti_s])[w]);
    }
#else
    for (u32 s = 0u; s < (bm >> 6u); s++) {
        u32 r0 = s << 6u; if (r0 >= nr) break;
        u32 snr = min(64u, nr - r0), active_ti = (snr + 7u) >> 3u;
        if (s > 0u) prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 8u; ti++) {
            if (ti >= active_ti) break;
            u32 lr = (ti << 3u) + j; float v0[4] = {}, v1[4] = {};
            if (lr < snr) load_rot(sm_rids[r0 + lr], v0, v1);
            trellis::store_frag<DTR_MX8>(btab[0] + ti * DTR_TILE, j, lane, lr < snr, v0);
            if constexpr (DUAL) trellis::store_frag<DTR_MX8>(btab[1] + ti * DTR_TILE, j, lane, lr < snr, v1);
        }
        prim::block_sync();
        u32 n_v4 = active_ti * (DTR_TILE >> 2u);
        uint4* dst0 = reinterpret_cast<uint4*>(base_out + s * DTR_STRIDE);
        for (u32 i = tid; i < n_v4; i += 256u) trellis::store_cs_v4(dst0 + i, reinterpret_cast<const uint4*>(btab[0])[i]);
        if constexpr (DUAL) {
            uint4* dst1 = reinterpret_cast<uint4*>(base_out + slot_stride + s * DTR_STRIDE);
            for (u32 i = tid; i < n_v4; i += 256u) trellis::store_cs_v4(dst1 + i, reinterpret_cast<const uint4*>(btab[1])[i]);
        }
    }
#endif
}
// Rotates and quantizes routed inputs once per tile block.
extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void PTR_PREP_FN(
    const trellis::x_t* x, const u32* meta, const float* su, float* out, u32 rows, u32 k, u32 count, u32 repeat, u32 first, u32 bm, u32 turned) {
    ptr_prep_body<false>(x, meta, su, su, out, rows, k, count, repeat, first, bm, turned);
}
// Rotates and quantizes routed inputs once into two sign slots.
extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void PTR_PREP2_FN(
    const trellis::x_t* x, const u32* meta, const float* su0, const float* su1, float* out, u32 rows, u32 k, u32 count, u32 repeat, u32 first, u32 bm) {
    ptr_prep_body<true>(x, meta, su0, su1, out, rows, k, count, repeat, first, bm, 1u);
}
template <u32 NT>
static __device__ __forceinline__ void ptr_pre_load_x(
    u32* dst, const u32* xpre, u32 t, u32 c0, u32 blk_total, u32 active_ti, u32 tid) {
    u32 n_v4 = active_ti * (DTR_TILE >> 2u);
    const u32* src = xpre + (u64(t) * blk_total + c0) * (NT * DTR_TILE);
    for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
}
struct ptr_tile {
    u32 ob, t, off, raw, nr, ek, max_t; const u8* mat; const u32* rids; bool keep_l2; const float* su; const float* sd;
};
static __device__ __forceinline__ bool ptr_maybe_zero(
    trellis::y_t* out, u32 rows, u32 n, u32 post) {
    if ((post & PTR_ZERO_PHASE) == 0u) return false;
#if !defined(Y_BF16)
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x, n_el = u64(rows / ((post >> 8u) & 0xFFFFu)) * n;
    if (idx < (n_el >> 2u)) reinterpret_cast<float4*>(out)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
    return true;
}
template <u32 NT>
static __device__ __forceinline__ bool ptr_pre_start(
    const u8* w, const u32* meta, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 first,
    u32 bits, u32 book, u32 post, u32* sm_rids, ptr_tile& pt, const float* su_in, const float* su_div) {
    u32 nblk = n >> 7u, num_t = meta[0];
    if (blockIdx.x >= nblk || blockIdx.y >= num_t) return false;
    if ((post & PTR_MIX_OUT) != 0u) {
        matmul::swizzle(nblk, num_t, blockIdx.x, blockIdx.y, pt.ob, pt.t, 4u);
    } else { pt.ob = blockIdx.x; pt.t = blockIdx.y; }
    u32 tid = threadIdx.x;
    pt.max_t = min(rows, (rows / (8u * NT)) + count + 1u);
    const u32* td = meta + 1u + 3u * pt.t;
    u32 b = td[0];
    pt.off = td[1]; pt.nr = td[2];
    pt.rids = meta + 1u + 3u * pt.max_t + pt.off;
    if (b >= count) {
        if ((post & (PTR_ROT_OUT | PTR_MIX_OUT)) != 0u) return false;
        u32 col = (pt.ob << 7u) + (tid & 127u);
        if ((post & PTR_TILE_OUT) != 0u) {
            for (u32 r = tid >> 7u; r < pt.nr; r += 2u) trellis::store_y(out, u64(pt.off + r) * n + col, 0.0f);
            return false;
        }
        if (tid < pt.nr) sm_rids[tid] = pt.rids[tid];
        prim::block_sync();
        for (u32 r = tid >> 7u; r < pt.nr; r += 2u) trellis::store_y(out, u64(sm_rids[r]) * n + col, 0.0f);
        return false;
    }
    (void)first; pt.raw = b;
    pt.keep_l2 = (pt.t + 1u < num_t && td[3] == b);
    if (bits != 0u && tid == 0u && pt.ob == 0u && (pt.t == 0u || td[-3] != b)) trellis::note_hit(w, b);
    pt.mat = trellis::expert_mat_b(w, n, k, bits, book, b, pt.ek);
    bool su = (post & PTR_SU_IN) != 0u;
    pt.su = su ? su_in + u64(pt.raw) * k : nullptr;
    pt.sd = su ? su_div + u64(pt.raw) * k : nullptr;
    return true;
}
template <u32 K2, u32 BOOK, u32 NT, bool TURNED, bool K2_L2 = false>
static __device__ __forceinline__ void ptr_pre_body(
    const float* xpre_f, const u8* w, const float* sv, const trellis::o_t* extra,
    const float* aux, trellis::y_t* out, u32 n, u32 k, u32 post, float cap, ptr_tile pt,
    ptr_pre_smem<NT, K2_L2>& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    u32 blk_total = k >> 7u, active_ti = (pt.nr + 7u) >> 3u;
    u64 slot_off = ((post & PTR_XSLOT1) != 0u) ? (u64(pt.max_t) * blk_total * (NT * DTR_TILE)) : 0ull;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f) + slot_off;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(pt.ob) * 64u) : (u64(pt.ob) * (k >> 1u));
    const u8* gb = pt.mat + local * TB;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    float acc[NT][4];
    auto load_x = [&](u32* dst, u32 c0) { ptr_pre_load_x<NT>(dst, xpre, pt.t, c0, blk_total, active_ti, tid); };
    trellis::block_rescale<NT> pre(pt.su, pt.sd, blk_total);
#if DTR_MX8
    if constexpr (K2_L2 && K2 == 4u && BOOK == trellis::BOOK_MUL1) {
        trellis::kloop_k2_mul1_mx8<NT>(gb, sG, blk_total, active_ti, j, lane, pt.keep_l2, sm.k23.btab, acc, load_x, pre);
    } else if constexpr (K2_L2 && BOOK == trellis::BOOK_Q7X) {
        trellis::kloop_q7x_mx8<K2, NT>(gb, sG, blk_total, active_ti, j, lane, pt.keep_l2, sm.k23.btab, acc, load_x, pre);
    } else
#endif
    {
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
        trellis::word_map wm = trellis::book_map_b<K2, BOOK, DTR_MX8>(lane);
        if constexpr (K2 <= 6u || BOOK == trellis::BOOK_Q7X) dtr_kloop<K2, BOOK, NT, ptr_pre_smem<NT, K2_L2>::BS_K23, 1536u>(gb, sG, aligned, blk_total, active_ti, tid, j, lane, wm, sm.k23.wtiles, sm.k23.btab, acc, load_x, pre);
        else dtr_kloop<K2, BOOK, NT, ptr_pre_smem<NT, K2_L2>::BS_K4, trellis::runtime_words>(gb, sG, aligned, blk_total, active_ti, tid, j, lane, wm, sm.k4.wtiles, sm.k4.btab, acc, load_x, pre);
    }
    pre.finish(acc);
    prim::block_sync();
    bool tile_out = (post & PTR_TILE_OUT) != 0u, tile_extra = (post & PTR_TILE_EXTRA) != 0u;
    bool rot_out = (post & PTR_ROT_OUT) != 0u, mix_out = (post & PTR_MIX_OUT) != 0u;
    u32 post_op = post & 7u, k_top = (post >> 8u) & 0xFFFFu;
    if (!tile_out && (!rot_out || !tile_extra)) {
        if (tid < pt.nr) {
            u32 rid = pt.rids[tid];
            sm.e.rids[tid] = mix_out ? (rid / k_top) : rid;
            if (mix_out) sm.e.wts[tid] = ((post & PTR_MIX_W_BF16) != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(aux)[rid]) : aux[rid];
        }
        prim::block_sync();
    }
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    if constexpr (!TURNED) {
        u32 ob0 = pt.ob << 7u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 lr = (ti << 3u) + rc;
            if (lr < pt.nr) { u64 at = u64(sm.e.rids[lr]) * n + ob0 + col; trellis::store_y(out, at, acc[ti][0]); trellis::store_y(out, at + 8u, acc[ti][2]); }
            if (lr + 1u < pt.nr) { u64 at = u64(sm.e.rids[lr + 1u]) * n + ob0 + col; trellis::store_y(out, at, acc[ti][1]); trellis::store_y(out, at + 8u, acc[ti][3]); }
        }
        return;
    }
    u32 base = (pt.ob << 7u) + (lane << 2u), nblk = n >> 7u;
    float su_n[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (rot_out) trellis::load4(aux + u64(pt.raw) * n + base, su_n);
#pragma unroll
    for (u32 h = 0u; h < NT; h += 4u) {
        if (h >= active_ti) break;
        if (h > 0u) prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 lr = ((h + ti) << 3u) + rc, sr = (ti << 3u) + rc;
            if (lr < pt.nr) { sm.e.out[sr][col] = acc[h + ti][0]; sm.e.out[sr][col + 8u] = acc[h + ti][2]; }
            if (lr + 1u < pt.nr) { sm.e.out[sr + 1u][col] = acc[h + ti][1]; sm.e.out[sr + 1u][col + 8u] = acc[h + ti][3]; }
        }
        prim::block_sync();
        if (rot_out) {
            u32 n_ti = min(4u, active_ti - h);
#pragma unroll
            for (u32 ti = 0u; ti < 4u; ti++) {
                if (ti >= n_ti) break;
                u32 lr = ((h + ti) << 3u) + j;
                float v[4] = {};
                if (lr < pt.nr) {
                    u32 ex_row = tile_extra ? (pt.off + lr) : sm.e.rids[lr];
                    trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v);
                    trellis::picked_post(v, sv, n, pt.raw, ex_row, base, post_op, cap,
                                         [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
                    ptr_rot(v, su_n);
                }
                trellis::store_frag<DTR_MX8>(sm.e.rot + ti * DTR_TILE, j, lane, lr < pt.nr, v);
            }
            prim::block_sync();
            u32 n_v4 = n_ti * (DTR_TILE >> 2u);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + (u64(pt.t) * nblk + pt.ob) * (NT * DTR_TILE) + h * DTR_TILE);
            const uint4* src = reinterpret_cast<const uint4*>(sm.e.rot);
            for (u32 i = tid; i < n_v4; i += 256u) trellis::store_cs_v4(dst + i, src[i]);
        } else {
#pragma unroll
            for (u32 ti = 0u; ti < 4u; ti++) {
                u32 lr = ((h + ti) << 3u) + j;
                if (lr < pt.nr) {
                    u32 row_id = tile_out ? (pt.off + lr) : sm.e.rids[lr];
                    u32 ex_row = tile_extra ? (pt.off + lr) : row_id;
                    float v[4];
                    trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v);
                    trellis::picked_post(v, sv, n, pt.raw, ex_row, base, post_op, cap,
                                         [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
                    if (mix_out) {
#if !defined(Y_BF16)
                        if ((post & PTR_MIX_IN_BF16) != 0u) for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
                        float wt = sm.e.wts[lr];
                        float a0 = v[0] * wt, a1 = v[1] * wt, a2 = v[2] * wt, a3 = v[3] * wt;
                        float* dst = reinterpret_cast<float*>(out) + u64(row_id) * n + base;
                        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
#endif
                    } else trellis::store_y4(out + u64(row_id) * n + base, make_float4(v[0], v[1], v[2], v[3]));
                }
            }
        }
    }
}
#define PTR_PRE_P const float* xpre, const u8* w, const float* sv, const trellis::o_t* extra, const float* aux, trellis::y_t* out, u32 n, u32 k
#define PTR_PRE_A xpre, w, sv, extra, aux, out, n, k
template <u32 K, u32 NT>
static __device__ __noinline__ void ptr_pre_pmcgx_k(PTR_PRE_P, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    ptr_pre_body<K, trellis::BOOK_PMCGX, NT, true>(PTR_PRE_A, post, cap, pt, sm);
}
template <u32 NT>
static __device__ void ptr_pre_pmcgx_go(PTR_PRE_P, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if (pt.ek == 4u) ptr_pre_pmcgx_k<4u, NT>(PTR_PRE_A, post, cap, pt, sm);
    else if (pt.ek == 6u) ptr_pre_pmcgx_k<6u, NT>(PTR_PRE_A, post, cap, pt, sm);
    else ptr_pre_pmcgx_k<8u, NT>(PTR_PRE_A, post, cap, pt, sm);
}
#define PTR_CAT2(a, b) a##b
#define PTR_CAT(a, b) PTR_CAT2(a, b)
#if defined(PTR_MIX_W_BF16_KEY) && defined(O_BF16)
#define PTR_SYM(n) PTR_CAT(n, _omwb)
#elif defined(PTR_MIX_W_BF16_KEY)
#define PTR_SYM(n) PTR_CAT(n, _mwb)
#elif defined(Y_BF16) && defined(O_BF16)
#define PTR_SYM(n) PTR_CAT(n, _yob)
#elif defined(Y_BF16)
#define PTR_SYM(n) PTR_CAT(n, _yb)
#elif defined(O_BF16)
#define PTR_SYM(n) PTR_CAT(n, _ob)
#else
#define PTR_SYM(n) n
#endif
#define PTR_PRE_ARGS const float* xpre, const u8* w, const u32* meta, const float* sv, const trellis::o_t* extra, const float* aux, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap, const float* su_in, const float* su_div
#define PTR_PRE_FAST(NAME, K, BOOK, NT, BLK) extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void PTR_SYM(NAME)(PTR_PRE_ARGS) { \
    (void)bits; (void)book; (void)turned; if (ptr_maybe_zero(out, rows, n, post)) return; \
    constexpr bool L2 = DTR_MX8 && (((K) == 4u && (BOOK) == trellis::BOOK_MUL1 && ((NT) == 8u ? (BLK) < 4 : (BLK) < 3)) || (BOOK) == trellis::BOOK_Q7X); \
    __shared__ ptr_pre_smem<NT, L2> sm; ptr_tile pt; \
    if (!ptr_pre_start<NT>(w, meta, out, rows, n, k, count, first, K, BOOK, post, sm.e.rids, pt, su_in, su_div)) return; \
    ptr_pre_body<K, BOOK, NT, true, L2>(PTR_PRE_A, post, cap, pt, sm); }
#define PTR_PRE_PMCGX(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void PTR_SYM(NAME)(PTR_PRE_ARGS) { \
    (void)book; (void)turned; if (ptr_maybe_zero(out, rows, n, post)) return; \
    __shared__ ptr_pre_smem<NT> sm; ptr_tile pt; \
    if (!ptr_pre_start<NT>(w, meta, out, rows, n, k, count, first, 2u * bits, trellis::BOOK_PMCGX, post, sm.e.rids, pt, su_in, su_div)) return; \
    ptr_pre_pmcgx_go<NT>(PTR_PRE_A, post, cap, pt, sm); }
#if !defined(PTR_PRE_ONLY_GEN) && !defined(PTR_PRE_ONLY_MUL1)
PTR_PRE_FAST(ptr_pre8_t, 6u, trellis::BOOK_PMCGX, 8u, DTR_T8_BLK)
PTR_PRE_FAST(ptr_pre8_k4_t, 8u, trellis::BOOK_PMCGX, 8u, DTR_T8_BLK)
PTR_PRE_PMCGX(ptr_pre8_pmcgx_t, 8u, DTR_T8_BLK)
PTR_PRE_FAST(ptr_pre16_t, 6u, trellis::BOOK_PMCGX, 16u, PTR_T16_BLK)
PTR_PRE_FAST(ptr_pre16_k4_t, 8u, trellis::BOOK_PMCGX, 16u, PTR_T16_BLK)
PTR_PRE_PMCGX(ptr_pre16_pmcgx_t, 16u, PTR_T16_BLK)
#elif defined(PTR_PRE_ONLY_MUL1)
#if PRE_ONLY_BOOK == 4
#define PTR_M1_S _pmul1x_t
#define PTR_M1_BOOK trellis::BOOK_PMUL1X
#elif PRE_ONLY_BOOK == 0
#define PTR_M1_S _mcg_t
#define PTR_M1_BOOK trellis::BOOK_MCG
#elif PRE_ONLY_BOOK == 6
#define PTR_M1_S _q7x_t
#define PTR_M1_BOOK trellis::BOOK_Q7X
#else
#define PTR_M1_S _mul1_t
#define PTR_M1_BOOK trellis::BOOK_MUL1
#endif
#if PRE_ONLY_NT == 16
#define PTR_M1(N, K) PTR_PRE_FAST(PTR_CAT(ptr_pre16_##N, PTR_M1_S), K, PTR_M1_BOOK, 16u, PTR_T16_BLK)
#else
#define PTR_M1(N, K) PTR_PRE_FAST(PTR_CAT(ptr_pre8_##N, PTR_M1_S), K, PTR_M1_BOOK, 8u, ((K == 4u && PRE_ONLY_BOOK == 1) ? DTR_T8_K2_BLK : DTR_T8_BLK))
#endif
#if PRE_ONLY_BOOK == 6 && PRE_ONLY_K2 == 3
PTR_M1(k0p75, 3u)
#elif PRE_ONLY_BOOK == 6 && PRE_ONLY_K2 == 4
PTR_M1(k1, 4u)
#elif PRE_ONLY_BOOK == 6
PTR_M1(k1p25, 5u)
#elif PRE_ONLY_K2 == 4
PTR_M1(k2, 4u)
#elif PRE_ONLY_K2 == 6
PTR_M1(k3, 6u)
#else
PTR_M1(k4, 8u)
#endif
#endif
#if !defined(PTR_PRE_ONLY_PMCGX) && !defined(PTR_PRE_ONLY_MUL1)
template <u32 K2, u32 BOOK, u32 NT>
static __device__ __noinline__ void ptr_pre_k(PTR_PRE_P, u32 turned, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if (turned != 0u) ptr_pre_body<K2, BOOK, NT, true>(PTR_PRE_A, post, cap, pt, sm);
    else ptr_pre_body<K2, BOOK, NT, false>(PTR_PRE_A, 0u, 0.0f, pt, sm);
}
template <u32 BOOK, u32 NT>
static __device__ void ptr_pre_book(PTR_PRE_P, u32 turned, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if constexpr (BOOK == trellis::BOOK_Q7X) {
        if (pt.ek == 3u) ptr_pre_k<3u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else if (pt.ek == 4u) ptr_pre_k<4u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
        else if (pt.ek == 5u) ptr_pre_k<5u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else __trap();
    } else if (pt.ek == 4u) ptr_pre_k<4u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else if (pt.ek == 6u) ptr_pre_k<6u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (pt.ek == 8u) ptr_pre_k<8u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else __trap();
}
#if !DTR_MX8
template <u32 BOOK, u32 NT>
static __device__ void ptr_pre_k2_book(PTR_PRE_P, u32 turned, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 && trellis::runtime_words >= 2304u) {
        if (pt.ek != 9u) __trap();
        ptr_pre_k<9u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    } else if (pt.ek == 3u) ptr_pre_k<3u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else if (pt.ek == 4u) ptr_pre_k<4u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (pt.ek == 5u) ptr_pre_k<5u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else if (pt.ek == 6u) ptr_pre_k<6u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (pt.ek == 8u) ptr_pre_k<8u, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm); else __trap();
}
template <u32 BOOK, u32 NT>
static __device__ void ptr_pre_k2_one(PTR_PRE_P, u32, u32 turned, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if constexpr (BOOK == trellis::BOOK_MUL1_F16 && trellis::runtime_words >= 2560u) {
        constexpr u32 WK = trellis::runtime_words >= 3072u ? 12u : 10u;
        if (pt.ek != WK) __trap();
        ptr_pre_k<WK, BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    } else if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK)) ptr_pre_k2_book<BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else ptr_pre_book<BOOK, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
}
#endif
template <u32 NT>
static __device__ void ptr_pre_gen_dispatch(PTR_PRE_P, u32 book, u32 turned, u32 post, float cap, const ptr_tile& pt, ptr_pre_smem<NT>& sm) {
    if (book == trellis::BOOK_PMCGX) ptr_pre_book<trellis::BOOK_PMCGX, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (book == trellis::BOOK_PMUL1X) ptr_pre_book<trellis::BOOK_PMUL1X, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (book == trellis::BOOK_MUL1) ptr_pre_book<trellis::BOOK_MUL1, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (book == trellis::BOOK_Q7X) ptr_pre_book<trellis::BOOK_Q7X, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
    else if (book == trellis::BOOK_MCG) ptr_pre_book<trellis::BOOK_MCG, NT>(PTR_PRE_A, turned, post, cap, pt, sm);
}
#define PTR_PRE_GEN(NAME, FN, BARG, NT, BLK) extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void PTR_SYM(NAME)(PTR_PRE_ARGS) { \
    if (ptr_maybe_zero(out, rows, n, post)) return; __shared__ ptr_pre_smem<NT> sm; ptr_tile pt; \
    if (!ptr_pre_start<NT>(w, meta, out, rows, n, k, count, first, BARG, book, post, sm.e.rids, pt, su_in, su_div)) return; \
    FN(PTR_PRE_A, book, turned, post, cap, pt, sm); }
#if !defined(PRE_ONLY_K2_GEN)
#if !defined(PRE_ONLY_NT) || PRE_ONLY_NT == 8
PTR_PRE_GEN(ptr_pre8_gen, ptr_pre_gen_dispatch<8u>, book == trellis::BOOK_Q7X ? bits : 2u * bits, 8u, DTR_GEN8_BLK)
#endif
#if !defined(PRE_ONLY_NT) || PRE_ONLY_NT == 16
PTR_PRE_GEN(ptr_pre16_gen, ptr_pre_gen_dispatch<16u>, book == trellis::BOOK_Q7X ? bits : 2u * bits, 16u, PTR_GEN16_BLK)
#endif
#elif !DTR_MX8
#if PRE_ONLY_NT == 16
#define PTR_PK2(N, B) PTR_PRE_GEN(ptr_pre16_##N, (ptr_pre_k2_one<B, 16u>), bits, 16u, PTR_GEN16_BLK)
#else
#define PTR_PK2(N, B) PTR_PRE_GEN(ptr_pre8_##N, (ptr_pre_k2_one<B, 8u>), bits, 8u, DTR_GEN8_BLK)
#endif
#if defined(TRELLIS_K6)
PTR_PK2(m1f_k12, trellis::BOOK_MUL1_F16)
#elif defined(TRELLIS_K5)
PTR_PK2(m1f_k10, trellis::BOOK_MUL1_F16)
#elif defined(TRELLIS_K4P5)
PTR_PK2(pmul_k9, trellis::BOOK_PMUL1X_F16)
#elif PRE_ONLY_BOOK == 5
PTR_PK2(m1f_k2, trellis::BOOK_MUL1_F16)
#elif PRE_ONLY_BOOK == 3
PTR_PK2(pmul_k2, trellis::BOOK_PMUL1X_F16)
#elif PRE_ONLY_BOOK == 4
PTR_PK2(pmul1x_k2, trellis::BOOK_PMUL1X)
#elif PRE_ONLY_BOOK == 2
PTR_PK2(pmcgx_k2, trellis::BOOK_PMCGX)
#elif PRE_ONLY_BOOK == 1
PTR_PK2(mul1_f16, trellis::BOOK_MUL1)
#elif PRE_ONLY_BOOK == 6
PTR_PK2(q7x_f16, trellis::BOOK_Q7X)
#else
PTR_PK2(mcg_f16, trellis::BOOK_MCG)
#endif
#endif
#endif
#endif
#endif
