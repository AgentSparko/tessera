// 256-thread BK=128 rows16=2 mHC post-rms-pre CUDA kernel.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "mhc_common.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define MHC_PRE_BK128_THREADS 256u
#if defined(MHC_POST_RMS_MIN_BLOCKS)
#define MHC_PRE_BK128_BOUNDS __launch_bounds__(MHC_PRE_BK128_THREADS, MHC_POST_RMS_MIN_BLOCKS)
#else
#define MHC_PRE_BK128_BOUNDS __launch_bounds__(MHC_PRE_BK128_THREADS)
#endif

namespace {
TESSERA_FN u64 mhc_keep_pol() {
#if defined(MHC_STREAM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN void pr_load_sw8(u32 (&sw)[8][24][32], const void* wp, u32 k, u32 dim, u32 kb, u32 tid) {
    u32 sl = tid >> 5u, st = sl >> 1u, half = sl & 1u, t_l = tid & 31u;
    u64 col_base = u64(st) * u64(dim) + u64(kb) + u64(half << 6u);
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        u32 idx = t_l + (i << 5u), wr = idx >> 3u, wc4 = idx & 7u;
        u32 swz = (wc4 ^ (wr & 7u)) << 2u;
        u64 off = u64(wr) * u64(k) + col_base + u64(wc4 << 3u);
#if defined(MHC_W_F32)
        const float* fp = static_cast<const float*>(wp) + off;
        uint2 lo = mhc_f4_u2(*reinterpret_cast<const float4*>(fp));
        uint2 hi = mhc_f4_u2(*reinterpret_cast<const float4*>(fp + 4u));
        *reinterpret_cast<uint4*>(&sw[sl][wr][swz]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        matmul::cp16(&sw[sl][wr][swz], static_cast<const u16*>(wp) + off, true);
#endif
    }
#if !defined(MHC_W_F32)
    matmul::cp_commit();
#endif
}
TESSERA_FN void pr_mix_chunk_bk128(
    const u16* hyper, const u16* y, u16* out_hyper, u32 r0, u32 rows, u32 dim, u32 kb, u32 tid,
    const float (&sm_c)[16][16], const float (&sm_p)[16][4], u32 (&sx)[8][16][32],
    const float (&sm_pre)[16][4], u16* out_pre, float& pss0, u64 keep_pol) {
    u32 r = tid >> 4u, c_lane = tid & 15u, half = c_lane >> 3u, c4 = c_lane & 7u;
    u32 gr = r0 + r, col = kb + (c_lane << 3u), swz = (c4 ^ (r & 7u)) << 2u;
    if (gr < rows) {
        const u16* hp = hyper + u64(gr) * 4ull * u64(dim) + u64(col);
        const u16* yp = y + u64(gr) * u64(dim) + u64(col);
        u16* op = out_hyper + u64(gr) * 4ull * u64(dim) + u64(col);
        u16* opp = out_pre + u64(gr) * u64(dim) + u64(col);
        pss0 += mhc_mix8<true, true, true>(hp, yp, op, u64(dim), sm_c[r], sm_p[r],
                                           &sx[half][r][swz], 1024u, sm_pre[r], opp, keep_pol);
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) *reinterpret_cast<uint4*>(&sx[(s << 1u) | half][r][swz]) = z;
    }
}
}  // namespace

// Fused post-mix, RMSNorm projection, and pre-mix RMSNorm (R=16, BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_prms_pre(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, const void* pre_sc, const void* pre_gain,
    void* out_pre, void* out_proj, void* out_hyper,
    u32 rows, u32 dim, float scale_post, u32 fused, u32 sh_iters, float sh_eps,
    u32 sh_stride, u32 sh_off, float rms_eps, float pre_hc_eps, float pre_norm_eps,
    u32 pre_stride, u32 mask) {
    TESSERA_PDL();
    u32 n_tiles = (rows + 15u) >> 4u;
    if (blockIdx.x >= n_tiles) return;
    __shared__ alignas(16) float sm_c[16][16], sm_p[16][4], sm_pre[16][4];
    __shared__ alignas(16) u32 sx[8][16][32], sw[8][24][32];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, tg = lane & 3u;
    u32 pb = (mask >> 2u) & 1u, cb = (mask >> 3u) & 1u;
    u32 sc_b = (mask >> 4u) & 1u, bs_b = (mask >> 5u) & 1u, ob = (mask >> 6u) & 1u;
    const u16 *hp = static_cast<const u16*>(hyper), *yp = static_cast<const u16*>(y);
    u16 *ohp = static_cast<u16*>(out_hyper), *opp = static_cast<u16*>(out_pre);
    u32 k = dim << 2u, r_lo = g, r_hi = g + 8u, total = dim >> 7u, r_step = gridDim.x;
    u64 keep_pol = mhc_keep_pol();
    for (u32 r_tile = blockIdx.x; r_tile < n_tiles; r_tile += r_step) {
        u32 r0 = r_tile << 4u;
        pr_init_tables<16u, 256u>(post, comb_t, r0, rows, scale_post, fused, sh_iters, sh_eps,
                                  sh_stride, sh_off, pb, cb, tid, sm_c, sm_p);
        pr_init_pre_sm<16u>(pre_sc, r0, rows, pre_stride, pre_hc_eps, (mask >> 7u) & 1u, tid, sm_pre);
        __syncthreads();
        float acc[3][4] = {};
        float sq_lo = 0.0f, sq_hi = 0.0f, pss0 = 0.0f;
        for (u32 ci = 0u; ci < total; ci++) {
            u32 kb = ci << 7u;
            pr_load_sw8(sw, w, k, dim, kb, tid);
            pr_mix_chunk_bk128(hp, yp, ohp, r0, rows, dim, kb, tid, sm_c, sm_p, sx, sm_pre, opp, pss0, keep_pol);
#if !defined(MHC_W_F32)
            matmul::cp_wait0();
#endif
            __syncthreads();
            mhc_rms_mma_k64(sx[warp], sw[warp], r_lo, r_hi, g, tg, acc, sq_lo, sq_hi, g << 2u);
            if (ci + 1u < total) __syncthreads();
        }
        if (warp != 0u) pr_stash_warp_acc(reinterpret_cast<float*>(&sx[warp][0][0]), lane, acc, sq_lo, sq_hi);
        __syncthreads();
        if (warp == 0u) {
#pragma unroll
            for (u32 w_i = 1u; w_i < 8u; w_i++) {
                pr_add_warp_acc(reinterpret_cast<const float*>(&sx[w_i][0][0]), lane, acc, sq_lo, sq_hi);
            }
            mhc_rms_epilogue(acc, sq_lo, sq_hi, k, rms_eps, r0 + r_lo, r0 + r_hi, rows, tg, scale, base, out_proj, sc_b, bs_b, ob);
        }
        for (u32 o = 1u; o < 16u; o <<= 1u) pss0 += __shfl_xor_sync(0xFFFFFFFFu, pss0, o);
        float inv0 = rsqrtf(pss0 / float(dim) + pre_norm_eps);
        u32 gr0 = r0 + (tid >> 4u), c4 = tid & 15u, pre_gb = (mask >> 8u) & 1u;
        bool ok0 = gr0 < rows;
        u32 ci = total;
        for (; ci >= 2u; ci -= 2u) {
            u32 col0 = ((ci - 1u) << 7u) + (c4 << 3u), col1 = ((ci - 2u) << 7u) + (c4 << 3u);
            u16 *pa = opp + u64(gr0) * u64(dim) + u64(col0), *pb_p = opp + u64(gr0) * u64(dim) + u64(col1);
            if (ok0) {
                uint4 ua = mhc_ld_u4(pa), ub = mhc_ld_u4(pb_p);
                float4 gla, gha, glb, ghb;
                pr_load_gain8(pre_gain, col0, pre_gb, gla, gha);
                pr_load_gain8(pre_gain, col1, pre_gb, glb, ghb);
                pr_norm_write(pa, ua, gla, gha, inv0);
                pr_norm_write(pb_p, ub, glb, ghb, inv0);
            }
        }
        for (; ci-- > 0u;) {
            u32 col = (ci << 7u) + (c4 << 3u);
            float4 gl, gh;
            pr_load_gain8(pre_gain, col, pre_gb, gl, gh);
            if (ok0) {
                u16* pa = opp + u64(gr0) * u64(dim) + u64(col);
                pr_norm_write(pa, mhc_ld_u4(pa), gl, gh, inv0);
            }
        }
        if (r_tile + r_step < n_tiles) __syncthreads();
    }
}

#endif
