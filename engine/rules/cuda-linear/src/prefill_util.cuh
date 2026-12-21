// Shared prefill MMA, async copy, and epilogue store helpers.

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "linear_util.cuh"

#ifndef TESSERA_PREFILL_UTIL_CUH
#define TESSERA_PREFILL_UTIL_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
TESSERA_FN void prefill_cp4(void* smem, const void* gmem, bool pred) {
#if __CUDA_ARCH__ >= 800
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<u32*>(smem) = 0u;
#else
    *reinterpret_cast<u32*>(smem) = pred ? *reinterpret_cast<const u32*>(gmem) : 0u;
#endif
}
TESSERA_FN void prefill_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

TESSERA_FN void prefill_st_l2_4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}
TESSERA_FN void prefill_st_cs4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi));
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}
TESSERA_FN void prefill_epi_st4(
    mma::y_t* out, const mma::o_t* other, u64 off, const float b[4], float4 v, u32 mode) {
    float vals[4] = {v.x, v.y, v.z, v.w};
    if (mode != 0u) matmul::apply_epi4(other, off, b, vals, mode);
    prefill_st_cs4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
}

template <u32 NI, u32 MI, u32 STRIDE, u32 PASS_ROWS, u32 DR_STEP, u32 OUT_MODE, bool SPLIT, u32 PASSES = 2u>
TESSERA_FN void prefill_store_2pass(
    float (*out_sm)[STRIDE],
    const float acc[NI][MI][4],
    const mma::o_t* other,
    const u8* bias_p,
    mma::y_t* out,
    u32 m,
    u32 n,
    u32 r0,
    u32 n0,
    u32 p,
    u32 wm,
    u32 n_base,
    u32 g,
    u32 t,
    u32 sr,
    u32 sc4,
    u32 mode) {
    u32 col = n0 + sc4;
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (OUT_MODE == 2u && !SPLIT) {
        if (col < n && mode != 0u) {
            u32 code = epi::code(mode);
            if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
            else if (epi::per_col(code)) mma::load_o4(other + col, b);
        }
    }
#pragma unroll 1
    for (u32 pass = 0u; pass < PASSES; pass++) {
        prim::block_sync();
        bool mine = (PASSES == 2u) ? ((wm >> 1u) == pass) : (wm == pass);
        if (mine) {
            u32 ro = (PASSES == 2u) ? ((wm & 1u) * (MI << 3u)) : 0u;
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 c0 = n_base + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) {
                    u32 lr = ro + (mi << 3u) + (t << 1u);
                    out_sm[lr][c0] = acc[ni][mi][0];
                    out_sm[lr][c1] = acc[ni][mi][2];
                    out_sm[lr + 1u][c0] = acc[ni][mi][1];
                    out_sm[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 dr = 0u; dr < PASS_ROWS; dr += DR_STEP) {
            u32 row = r0 + pass * PASS_ROWS + sr + dr;
            if (row < m && col < n) {
                float4 v = *reinterpret_cast<const float4*>(&out_sm[sr + dr][sc4]);
                u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
                if constexpr (SPLIT) {
                    prefill_st_l2_4(out + off, v);
                } else if constexpr (OUT_MODE == 0u) {
                    prefill_st_cs4(out + off, v);
                } else if constexpr (OUT_MODE == 1u) {
                    v.x = epi::apply(v.x, EPI_SIGMOID, 0.0f);
                    v.y = epi::apply(v.y, EPI_SIGMOID, 0.0f);
                    v.z = epi::apply(v.z, EPI_SIGMOID, 0.0f);
                    v.w = epi::apply(v.w, EPI_SIGMOID, 0.0f);
                    prefill_st_cs4(out + off, v);
                } else {
                    prefill_epi_st4(out, other, off, b, v, mode);
                }
            }
        }
    }
}

#endif

}  // namespace

#endif
#endif  // TESSERA_PREFILL_UTIL_CUH
