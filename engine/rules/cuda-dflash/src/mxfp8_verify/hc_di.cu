// Blackwell M=5..16 fused MXFP8 down + BF16 inject HyperConn pre-mix kernel.
#include "verify.cu"
#if defined(TESSERA_CUDA)
#ifndef DN_BF16
#define DN_BF16 0
#endif
#ifndef INJ_BF16
#define INJ_BF16 0
#endif
namespace {
#if MV_BLACKWELL
template <bool BF16>
TESSERA_FN void mv_store_hc(void* __restrict__ dst, u64 idx, float v) {
    if constexpr (BF16) static_cast<u16*>(dst)[idx] = mma::f32_to_bf16(v);
    else static_cast<float*>(dst)[idx] = v;
}
TESSERA_FN float mv_silu_scaled(float s, float scale) {
    float v = scale * s;
    return v / (1.0f + expf(-v));
}
TESSERA_FN float mv_sig_scaled(float s, float scale, float gain) {
    return gain / (1.0f + expf(-(scale * s)));
}
template <u32 NT, bool SPLIT>
__device__ __noinline__ void mv_inj_tile(const mma::x_t* __restrict__ x, const u16* __restrict__ w_inj,
                                         void* __restrict__ inj_out, float* __restrict__ part,
                                         u32* __restrict__ cnt, u32 m, u32 n_inj, u32 k, u32 inj_n0,
                                         u32 ob, u32 p, u32 ks, u32 ch0, u32 ch1,
                                         float s1_inj, float s2_inj, u32& inj_last) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 k0 = ch0 << 9u, k1 = min(ch1 << 9u, k);
    u32 cols = min(MV_BN, n_inj - inj_n0);
    u64 tile_elems = u64(m) << 4u;
    u64 ob_base = u64(ob) * u64(ks) * tile_elems;
    u64 p_base = ob_base + u64(p) * tile_elems;
    constexpr u32 M_PAD = NT * 8u;
    for (u32 c0 = 0u; c0 < cols; c0 += 4u) {
        u32 col = c0 + warp;
        if (col < cols) {
            const u16* wr = w_inj + u64(inj_n0 + col) * u64(k);
            float acc[M_PAD];
#pragma unroll
            for (u32 tr = 0u; tr < M_PAD; tr++) acc[tr] = 0.0f;
            for (u32 kk = k0 + (lane << 2u); kk < k1; kk += 128u) {
                uint2 wv = __ldg(reinterpret_cast<const uint2*>(wr + kk));
                float w0 = __uint_as_float(wv.x << 16u);
                float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
                float w2 = __uint_as_float(wv.y << 16u);
                float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
#pragma unroll
                for (u32 tr = 0u; tr < M_PAD; tr++) {
                    if (tr < m) {
                        const mma::x_t* xr = x + u64(tr) * u64(k) + u64(kk);
#if defined(X_BF16)
                        uint2 xv = __ldg(reinterpret_cast<const uint2*>(xr));
                        acc[tr] = fmaf(__uint_as_float(xv.x << 16u), w0, acc[tr]);
                        acc[tr] = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, acc[tr]);
                        acc[tr] = fmaf(__uint_as_float(xv.y << 16u), w2, acc[tr]);
                        acc[tr] = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, acc[tr]);
#else
                        float4 xv = __ldg(reinterpret_cast<const float4*>(xr));
                        acc[tr] = fmaf(xv.x, w0, acc[tr]);
                        acc[tr] = fmaf(xv.y, w1, acc[tr]);
                        acc[tr] = fmaf(xv.z, w2, acc[tr]);
                        acc[tr] = fmaf(xv.w, w3, acc[tr]);
#endif
                    }
                }
            }
#pragma unroll
            for (u32 tr = 0u; tr < M_PAD; tr++) {
                if (tr < m) {
                    float sum = acc[tr];
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16u);
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8u);
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4u);
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2u);
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1u);
                    if (lane == 0u) {
                        if constexpr (!SPLIT) {
                            mv_store_hc<INJ_BF16 != 0>(inj_out, u64(tr) * u64(n_inj) + u64(inj_n0 + col),
                                                       mv_sig_scaled(sum, s1_inj, s2_inj));
                        } else {
                            part[p_base + (u64(tr) << 4u) + u64(col)] = sum;
                        }
                    }
                }
            }
        }
    }
    if constexpr (!SPLIT) {
        (void)cnt; (void)inj_last; return;
    } else {
        if (!mv_split_done(cnt, ob, ks, tid, inj_last)) return;
        u32 col = tid & 15u, tr0 = tid >> 4u, gc = inj_n0 + col;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && col < cols) {
                float s = mv_part_sum(part + ob_base + (u64(tr) << 4u) + u64(col), ks, tile_elems);
                mv_store_hc<INJ_BF16 != 0>(inj_out, u64(tr) * u64(n_inj) + u64(gc),
                                           mv_sig_scaled(s, s1_inj, s2_inj));
            }
        }
    }
}
template <u32 NT, bool SPLIT>
TESSERA_FN void mv_hc_di_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w_dn,
                             const u16* __restrict__ w_inj, void* __restrict__ down_out,
                             void* __restrict__ inj_out, float* __restrict__ part,
                             u32* __restrict__ cnt, u32 m, u32 n_dn, u32 n_inj, u32 k,
                             float s1_dn, float s1_inj, float s2_inj, u32 ks) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = (MV_K512 != 0) && (MV_ONE_CHUNK != 0) && SPLIT;
    u32 nb_dn = (n_dn + MV_BN - 1u) >> 4u, nb_inj = (n_inj + MV_BN - 1u) >> 4u;
    u32 nb_all = nb_dn + nb_inj;
    u32 ob = SPLIT ? (blockIdx.x % nb_all) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb_all) : 0u;
    u32 nchunks = ((k >> 5u) + 15u) >> 4u;
    u32 ch0 = SPLIT ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
    u32 ch1 = SPLIT ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
    __shared__ MvSmem<M_PAD, ONE_CH> sm; __shared__ u32 is_last;
    if (ob >= nb_dn) {
        TESSERA_PDL();
        mv_inj_tile<NT, SPLIT>(x, w_inj, inj_out, part, cnt, m, n_inj, k, (ob - nb_dn) << 4u,
                               ob, p, ks, ch0, ch1, s1_inj, s2_inj, is_last);
        return;
    }
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 n0 = ob << 4u;
    mv_accum_tile<NT, ONE_CH>(sm, x, w_dn, n0, n_dn, m, k, ch0, ch1, p, warp, lane, g, t);
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    if constexpr (!SPLIT) {
        (void)part; (void)cnt; (void)is_last;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n_dn) {
                float v = mv_red_sum(sm, tr, col);
                mv_store_hc<DN_BF16 != 0>(down_out, u64(tr) * u64(n_dn) + u64(gc), mv_silu_scaled(v, s1_dn));
            }
        }
    } else {
        u64 tile_elems = u64(m) << 4u, ob_base = u64(ob) * u64(ks) * tile_elems, p_base = ob_base + u64(p) * tile_elems;
        if (!mv_split_last<NT>(sm, part, cnt, p_base, ob, ks, m, tid, is_last)) return;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n_dn) {
                float s = mv_part_sum(part + ob_base + (u64(tr) << 4u) + u64(col), ks, tile_elems);
                mv_store_hc<DN_BF16 != 0>(down_out, u64(tr) * u64(n_dn) + u64(gc), mv_silu_scaled(s, s1_dn));
            }
        }
    }
}
#endif
}  // namespace
#define MV_HCDI_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w_dn, const u16* __restrict__ w_inj, void* __restrict__ down_out, void* __restrict__ inj_out, u32 m, u32 n_dn, u32 n_inj, u32 k, float s1_dn, float s1_inj, float s2_inj) { MV_BODY((mv_hc_di_run<NT, false>(x, w_dn, w_inj, down_out, inj_out, nullptr, nullptr, m, n_dn, n_inj, k, s1_dn, s1_inj, s2_inj, 1u)), ((void)x, (void)w_dn, (void)w_inj, (void)down_out, (void)inj_out, (void)m, (void)n_dn, (void)n_inj, (void)k, (void)s1_dn, (void)s1_inj, (void)s2_inj)); }
#define MV_HCDI_SK_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w_dn, const u16* __restrict__ w_inj, void* __restrict__ down_out, void* __restrict__ inj_out, u32 m, u32 n_dn, u32 n_inj, u32 k, float s1_dn, float s1_inj, float s2_inj, u32 ks, float* __restrict__ part, u32* __restrict__ cnt) { MV_BODY((mv_hc_di_run<NT, true>(x, w_dn, w_inj, down_out, inj_out, part, cnt, m, n_dn, n_inj, k, s1_dn, s1_inj, s2_inj, ks)), ((void)x, (void)w_dn, (void)w_inj, (void)down_out, (void)inj_out, (void)m, (void)n_dn, (void)n_inj, (void)k, (void)s1_dn, (void)s1_inj, (void)s2_inj, (void)ks, (void)part, (void)cnt)); }
MV_HCDI_DEF(cuda_hc_down_inject_mxfp8_m8, 1u, MV_M8_BLK)
MV_HCDI_DEF(cuda_hc_down_inject_mxfp8_m16, 2u, MV_M16_BLK)
MV_HCDI_SK_DEF(cuda_hc_down_inject_mxfp8_m8_sk, 1u, MV_SK_M8_BLK)
MV_HCDI_SK_DEF(cuda_hc_down_inject_mxfp8_m16_sk, 2u, MV_SK_M16_BLK)
#undef MV_HCDI_DEF
#undef MV_HCDI_SK_DEF
#undef MV_BODY
#endif
