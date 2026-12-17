// Blackwell M=5..16 fused MXFP8 SwiGLU verify matmul kernel.
#include "verify.cu"
#if defined(TESSERA_CUDA)
#ifndef MV_SG_MID_BF16
#define MV_SG_MID_BF16 0
#endif
namespace {
#if MV_BLACKWELL
TESSERA_FN float mv_r_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}
template <u32 NT>
TESSERA_FN void mv_swiglu_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate,
                              const u8* __restrict__ w_up, mma::y_t* __restrict__ out,
                              float* __restrict__ part, u32* __restrict__ cnt,
                              u32 m, u32 n, u32 k, u32 ks, float clamp_lim) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = (MV_K512 != 0) && (MV_ONE_CHUNK != 0);
    __shared__ MvSmem<M_PAD, ONE_CH> sm; __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + MV_BN - 1u) >> 4u;
    u32 half_blocks = nb_tiles * ks;
    u32 half = blockIdx.x / half_blocks;
    u32 rem = blockIdx.x - half * half_blocks;
    u32 ob = rem % nb_tiles, p = rem / nb_tiles, n0 = ob << 4u;
    const u8* w = (half == 0u) ? w_gate : w_up;
    u32 nchunks = ((k >> 5u) + 15u) >> 4u;
    u32 ch0 = (ks > 1u) ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
    u32 ch1 = (ks > 1u) ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
    mv_accum_tile<NT, ONE_CH>(sm, x, w, n0, n, m, k, ch0, ch1, p, warp, lane, g, t);
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    u64 tile_elems = u64(m) << 4u;
    u64 ob_base = u64(ob) * u64(2u * ks) * tile_elems;
    u64 p_base = ob_base + u64(half * ks + p) * tile_elems;
    if (!mv_split_last<NT>(sm, part, cnt, p_base, ob, 2u * ks, m, tid, is_last)) return;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = tr0 + (ti << 3u);
        if (tr < m && gc < n) {
            float gv = 0.0f, uv = 0.0f;
            const float* pb_g = part + ob_base + (u64(tr) << 4u) + u64(col);
            const float* pb_u = pb_g + u64(ks) * tile_elems;
            for (u32 sp = 0u; sp < ks; sp++) {
                gv += __ldcg(pb_g + u64(sp) * tile_elems);
                uv += __ldcg(pb_u + u64(sp) * tile_elems);
            }
#if (MV_SG_MID_BF16 & 1)
            gv = mv_r_bf16(gv);
#endif
            if (clamp_lim > 0.0f) {
                gv = fminf(gv, clamp_lim);
#if (MV_SG_MID_BF16 & 8)
                gv = mv_r_bf16(gv);
#endif
            }
            float sg = gv / (1.0f + expf(-gv));
#if (MV_SG_MID_BF16 & 2)
            sg = mv_r_bf16(sg);
#endif
#if (MV_SG_MID_BF16 & 4)
            uv = mv_r_bf16(uv);
#endif
            if (clamp_lim > 0.0f) {
                uv = fmaxf(fminf(uv, clamp_lim), -clamp_lim);
#if (MV_SG_MID_BF16 & 16)
                uv = mv_r_bf16(uv);
#endif
            }
            mma::store_y(out, u64(tr) * u64(n) + u64(gc), sg * uv);
        }
    }
}
#endif
}  // namespace
#define MV_SG_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate, const u8* __restrict__ w_up, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 ks, float* __restrict__ part, u32* __restrict__ cnt, float clamp_lim) { MV_BODY((mv_swiglu_run<NT>(x, w_gate, w_up, out, part, cnt, m, n, k, ks, clamp_lim)), ((void)x, (void)w_gate, (void)w_up, (void)out, (void)m, (void)n, (void)k, (void)ks, (void)part, (void)cnt, (void)clamp_lim)); }
MV_SG_DEF(cuda_mxfp8_verify_swiglu_m8, 1u, MV_SK_M8_BLK)
MV_SG_DEF(cuda_mxfp8_verify_swiglu_m16, 2u, MV_SK_M16_BLK)
#undef MV_SG_DEF
#undef MV_BODY
#endif
