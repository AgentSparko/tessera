// RDNA 4 W4A8 iu8 WMMA prefill and Q8_256 quantizer.

#include <tessera/1/core>
#include "common.cuh"
#include "rocmfpx.cuh"
#include <tessera/1/epilogue>
#include "mm_common.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Unpacks 8 int4 weights into even/odd signed int8s.
TESSERA_FN uint2 unpack8_int4(u32 raw, u32 rqa, u32 bias2) {
    u32 e04 = ((raw & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 e26 = (((raw >> 8u) & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 o15 = (((raw >> 4u) & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 o37 = (((raw >> 12u) & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 evens = __builtin_amdgcn_perm(e26, e04, 0x06020400u);
    u32 odds = __builtin_amdgcn_perm(o37, o15, 0x06020400u);
    return make_uint2(evens, odds);
}

// Unpacks 8 q4_0 weights into even/odd signed int8s.
TESSERA_FN uint2 unpack8_q40(u32 w0, u32 w1, u32 rqa, u32 bias2) {
    u32 e02 = ((w0 & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 o13 = (((w0 >> 8u) & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 e46 = ((w1 & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 o57 = (((w1 >> 8u) & 0x000F000Fu) * rqa + bias2) ^ 0x00800080u;
    u32 evens = __builtin_amdgcn_perm(e46, e02, 0x06040200u);
    u32 odds = __builtin_amdgcn_perm(o57, o13, 0x06040200u);
    return make_uint2(evens, odds);
}

TESSERA_FN uint2 rocmfp2_unpack8_eo(u32 w, u32 lut) {
    u32 se = (w & 3u) | (((w >> 4u) & 3u) << 8u) | (((w >> 8u) & 3u) << 16u) | (((w >> 12u) & 3u) << 24u);
    u32 so = ((w >> 2u) & 3u) | (((w >> 6u) & 3u) << 8u) | (((w >> 10u) & 3u) << 16u) | (((w >> 14u) & 3u) << 24u);
    return make_uint2(__builtin_amdgcn_perm(0u, lut, se), __builtin_amdgcn_perm(0u, lut, so));
}

template <u32 KIND>
TESSERA_FN void unpack_scaled_lds(uint4 q, u32 r0_raw, u32 r1_raw, u8 dst[32], u32 cl) {
    if constexpr (KIND <= 1u) {
        int r_signed = static_cast<int>(static_cast<signed char>(r0_raw & 0xFFu));
        bool neg = (r_signed < 0);
        u32 rqa = static_cast<u32>(neg ? -r_signed : r_signed);
        u32 b = neg ? (128u - 7u * rqa) : (128u - 8u * rqa);
        u32 bias2 = b | (b << 16u);
        u32 xm = neg ? 0xFFFFFFFFu : 0u;
        u32 w0 = q.x ^ xm, w1 = q.y ^ xm, w2 = q.z ^ xm, w3 = q.w ^ xm;
        auto st = [&](u32 s, uint2 v) { *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, s)]) = v; };
        if constexpr (KIND == 1u) {
            st(0u, unpack8_q40(w0, w1, rqa, bias2)); st(1u, unpack8_q40(w2, w3, rqa, bias2));
            st(2u, unpack8_q40(w0 >> 4u, w1 >> 4u, rqa, bias2)); st(3u, unpack8_q40(w2 >> 4u, w3 >> 4u, rqa, bias2));
        } else {
            st(0u, unpack8_int4(w0, rqa, bias2)); st(1u, unpack8_int4(w1, rqa, bias2));
            st(2u, unpack8_int4(w2, rqa, bias2)); st(3u, unpack8_int4(w3, rqa, bias2));
        }
    } else {
        auto st = [&](u32 s, uint2 v) { *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, s)]) = v; };
        if constexpr (KIND == 4u) {
            u32 l0 = rocmfp2_scaled_lut(r0_raw & 0xFFu), l1 = rocmfp2_scaled_lut(r1_raw & 0xFFu);
            st(0u, rocmfp2_unpack8_eo(q.x, l0)); st(1u, rocmfp2_unpack8_eo(q.x >> 16u, l0));
            st(2u, rocmfp2_unpack8_eo(q.y, l1)); st(3u, rocmfp2_unpack8_eo(q.y >> 16u, l1));
        } else {
            RocmFp4Lut l0 = rocmfp4_scaled_lut(r0_raw & 0xFFu);
            RocmFp4Lut l1 = (KIND == 2u) ? rocmfp4_scaled_lut(r1_raw & 0xFFu) : l0;
            u32 e0 = __builtin_amdgcn_perm(q.y, q.x, 0x06040200u), o0 = __builtin_amdgcn_perm(q.y, q.x, 0x07050301u);
            u32 e1 = __builtin_amdgcn_perm(q.w, q.z, 0x06040200u), o1 = __builtin_amdgcn_perm(q.w, q.z, 0x07050301u);
            st(0u, make_uint2(rocmfp4_unpack4_lut(e0, l0), rocmfp4_unpack4_lut(o0, l0)));
            st(1u, make_uint2(rocmfp4_unpack4_lut(e1, l0), rocmfp4_unpack4_lut(o1, l0)));
            st(2u, make_uint2(rocmfp4_unpack4_lut(e0 >> 4u, l1), rocmfp4_unpack4_lut(o0 >> 4u, l1)));
            st(3u, make_uint2(rocmfp4_unpack4_lut(e1 >> 4u, l1), rocmfp4_unpack4_lut(o1 >> 4u, l1)));
        }
    }
}

template <u32 KIND>
TESSERA_FN void load_iu8_qs(const u8* __restrict__ wrow, u32 g, uint4& rq) {
    if constexpr (KIND == 4u) { u32 q0, q1; __builtin_memcpy(&q0, wrow + u64(g) * 10u, 4u); __builtin_memcpy(&q1, wrow + u64(g) * 10u + 4u, 4u); rq = make_uint4(q0, q1, 0u, 0u); }
    else { __builtin_memcpy(&rq, wrow + u64(g) * ((KIND == 3u) ? 17u : 18u) + ((KIND <= 1u) ? 2u : 0u), 16u); }
}

// Quantizes activations into planar G=256 Q8_0 blocks.
TESSERA_FN void quant_q8_run(const float* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.y * 8u + (tid >> 5u);
    u32 lane = tid & 31u;
    u32 g256 = blockIdx.x;
    u32 ng256 = k >> 8u;
    if (row >= m || g256 >= ng256) return;

    const float* xp = x + u64(row) * k + u64(g256) * 256u + lane * 8u;
    float4 a = *reinterpret_cast<const float4*>(xp);
    float4 b = *reinterpret_cast<const float4*>(xp + 4u);
    float amax = prim::wave_max_f32(fmaxf(prim::max4_abs(a), prim::max4_abs(b)));
#if defined(__GFX12__)
    float inv = (amax > 1e-35f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
#else
    float inv = (amax > 1e-35f) ? (127.0f / amax) : 0.0f;
#endif
    float sc = amax * (1.0f / 127.0f);

    auto q8 = [&](float v) -> u32 {
        return u32(max(-127, min(127, static_cast<int>(__builtin_rintf(v * inv))))) & 0xFFu;
    };
    u32 evens = q8(a.x) | (q8(a.z) << 8u) | (q8(b.x) << 16u) | (q8(b.z) << 24u);
    u32 odds = q8(a.y) | (q8(a.w) << 8u) | (q8(b.y) << 16u) | (q8(b.w) << 24u);

    uint2* xq = reinterpret_cast<uint2*>(out);
    float* xs = out + u64(m) * (k >> 2u);
    xq[u64(row) * (k >> 3u) + u64(g256) * 32u + lane] = make_uint2(evens, odds);
    if (lane == 0u) xs[u64(row) * ng256 + g256] = sc;
}

// Folded-scale W4A8/W2A8 iu8 WMMA GEMM over G=256.
template <u32 BM, u32 BN, u32 NT, bool SPLIT, u32 KIND>
TESSERA_FN void mm_int4_iu8_run(const float* __restrict__ x_q8, const u8* __restrict__ w,
                                const float* other, const u8* bias_p, float* __restrict__ y, u32 m,
                                u32 n, u32 k, u32 mode, u32 ks) {
#if !defined(__GFX12__)
    (void)x_q8;
    (void)w;
    (void)other;
    (void)bias_p;
    (void)y;
    (void)m;
    (void)n;
    (void)k;
    (void)mode;
    (void)ks;
#else
    constexpr u32 BLK = (KIND == 4u) ? 10u : ((KIND == 3u) ? 17u : 18u);
    constexpr bool DUAL_SC = (KIND == 2u || KIND == 4u);
    constexpr float MAX_R = (KIND <= 1u) ? 15.0f : ((KIND == 4u) ? 124.0f : 100.0f);
    constexpr float INV_WSC =
        (KIND <= 1u) ? (1.0f / 15.0f) : ((KIND == 4u) ? (4.0f / 124.0f) : (8.0f / 100.0f));
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 bm, bn, split;
    swizzle_cta<BM, SPLIT, 4u>(ks, bm, bn, split);
    u32 r0 = bm * BM, c0 = bn * BN, ng = k >> 5u, ng256 = k >> 8u;
    u32 b0 = SPLIT ? (split * ng256) / ks : 0u;
    u32 b1 = SPLIT ? ((split + 1u) * ng256) / ks : ng256;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BM == 128u && BN == 128u) ? 2u : (BN == 128u ? 4u : 2u);
    constexpr u32 WM_W = WARPS / WN_W;
    constexpr u32 WM = BM / (WM_W * 16u);
    constexpr u32 WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W, wn_id = warp % WN_W;
    u32 lane16 = lane & 15u, half_r = lane >> 4u, koff_sub = prim::wmma_koff(lane) >> 3u;
    v8f acc[WM][WN] = {};

    const u32* xq = reinterpret_cast<const u32*>(x_q8);
    const float* xs = x_q8 + u64(m) * (k >> 2u);
    alignas(16) __shared__ u8 s_x[2][BM][32];
    alignas(16) __shared__ u8 s_w[2][BN][32];
    __shared__ float s_xsc[BM];
    __shared__ float s_wsc[BN];

    u32 cl = tid >> 1u, sg_w = tid & 1u, col = c0 + cl;
    bool col_ok = (col < n);
    const u8* wrow = w + u64(col_ok ? col : 0u) * u64(ng) * BLK;

    constexpr bool X_HALF = (NT == BM * 4u);
    u32 rl = X_HALF ? (tid >> 2u) : (tid >> 1u);
    u32 sg_x = X_HALF ? ((tid >> 1u) & 1u) : (tid & 1u);
    u32 hx = X_HALF ? (tid & 1u) : 0u;
    u32 row = r0 + rl;
    bool row_ok = (row < m);
    const u32* xq_row = xq + u64(row_ok ? row : 0u) * (k >> 2u);
    const float* xs_row = xs + u64(row_ok ? row : 0u) * ng256;
    const prim::wmma_i32 zero_i32 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (u32 g256 = b0; g256 < b1; g256++) {
        u32 gb0 = g256 << 3u;
        float sc0[4], sc1[4], amax = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            u32 gidx = gb0 + q * 2u + sg_w;
            if constexpr (KIND <= 1u) {
                u16 sb = 0u; if (col_ok) __builtin_memcpy(&sb, wrow + u64(gidx) * 18u, 2u);
                sc0[q] = float(__builtin_bit_cast(_Float16, sb)); sc1[q] = 0.0f; amax = fmaxf(amax, fabsf(sc0[q]));
            } else {
                constexpr u32 SC_OFF = (KIND == 4u) ? 8u : 16u;
                const u8* bp = col_ok ? (wrow + u64(gidx) * BLK + SC_OFF) : nullptr;
                sc0[q] = bp ? rocm_ue4m3(bp[0]) : 0.0f;
                sc1[q] = bp ? (DUAL_SC ? rocm_ue4m3(bp[1]) : sc0[q]) : 0.0f;
                amax = fmaxf(amax, fmaxf(sc0[q], sc1[q]));
            }
        }
        amax = fmaxf(amax, prim::wave_xor_f32(amax, 1u));
        float inv_max = (amax > 0.0f) ? (MAX_R * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        u32 rq_pack = 0u, rq_pack1 = 0u;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            rq_pack |= (u32(int(__builtin_rintf(sc0[q] * inv_max)) & 0xFF) << (q * 8u));
            if constexpr (DUAL_SC) rq_pack1 |= (u32(int(__builtin_rintf(sc1[q] * inv_max)) & 0xFF) << (q * 8u));
        }
        if (sg_w == 0u) s_wsc[cl] = amax * INV_WSC;
        if (sg_x == 0u && hx == 0u) s_xsc[rl] = row_ok ? xs_row[g256] : 0.0f;

        prim::wmma_i32 iacc[WM][WN];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) iacc[mi][ni] = zero_i32;
        }

        uint4 rq = make_uint4(0u, 0u, 0u, 0u);
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u), rx1 = make_uint4(0u, 0u, 0u, 0u);
        if (col_ok) load_iu8_qs<KIND>(wrow, gb0 + sg_w, rq);
        if (row_ok) {
            const uint4* qp = reinterpret_cast<const uint4*>(xq_row + u64(gb0 + sg_x) * 8u);
            if constexpr (X_HALF) { rx0 = qp[hx]; } else { rx0 = qp[0]; rx1 = qp[1]; }
        }

#pragma clang loop unroll(disable)
        for (u32 q = 0u; q < 4u; q++) {
            if constexpr (X_HALF) {
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, hx * 2u)]) =
                    make_uint2(rx0.x, rx0.y);
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, hx * 2u + 1u)]) =
                    make_uint2(rx0.z, rx0.w);
            } else {
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, 0u)]) =
                    make_uint2(rx0.x, rx0.y);
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, 1u)]) =
                    make_uint2(rx0.z, rx0.w);
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, 2u)]) =
                    make_uint2(rx1.x, rx1.y);
                *reinterpret_cast<uint2*>(&s_x[sg_x][rl][b8_swiz_off(rl, 3u)]) =
                    make_uint2(rx1.z, rx1.w);
            }
            u32 r0 = rq_pack & 0xFFu;
            u32 r1 = DUAL_SC ? (rq_pack1 & 0xFFu) : r0;
            rq_pack >>= 8u;
            if constexpr (DUAL_SC) rq_pack1 >>= 8u;
            unpack_scaled_lds<KIND>(rq, r0, r1, s_w[sg_w][cl], cl);
            lds_sync();

            if (q + 1u < 4u) {
                u32 nw = gb0 + (q + 1u) * 2u + sg_w;
                u32 nx = gb0 + (q + 1u) * 2u + sg_x;
                if (col_ok) load_iu8_qs<KIND>(wrow, nw, rq);
                if (row_ok) {
                    const uint4* qp = reinterpret_cast<const uint4*>(xq_row + u64(nx) * 8u);
                    if constexpr (X_HALF) {
                        rx0 = qp[hx];
                    } else {
                        rx0 = qp[0];
                        rx1 = qp[1];
                    }
                }
            }

#pragma clang loop unroll(disable)
            for (u32 s = 0u; s < 2u; s++) {
#pragma unroll
                for (u32 ksub = 0u; ksub < 4u; ksub += 2u) {
                    u32 sub = ksub + koff_sub;
                    prim::wmma_i8 wf[WN];
#pragma unroll
                    for (u32 ni = 0u; ni < WN; ni++) {
                        u32 lc = (wn_id * WN + ni) * 16u + lane16;
                        wf[ni] =
                            *reinterpret_cast<const prim::wmma_i8*>(&s_w[s][lc][b8_swiz_off(lc, sub)]);
                    }
#pragma unroll
                    for (u32 mi = 0u; mi < WM; mi++) {
                        u32 lr = (wm_id * WM + mi) * 16u + lane16;
                        prim::wmma_i8 xh =
                            *reinterpret_cast<const prim::wmma_i8*>(&s_x[s][lr][b8_swiz_off(lr, sub)]);
#pragma unroll
                        for (u32 ni = 0u; ni < WN; ni++) {
                            iacc[mi][ni] = prim::mma_iu8(iacc[mi][ni], xh, wf[ni]);
                        }
                    }
                }
            }
            if (q + 1u < 4u) lds_sync();
        }

        float wsc[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) wsc[ni] = s_wsc[(wn_id * WN + ni) * 16u + lane16];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm = (wm_id * WM + mi) * 16u;
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                float xs_e = s_xsc[rm + prim::wmma_row(half_r, e)];
#pragma unroll
                for (u32 ni = 0u; ni < WN; ni++) {
                    acc[mi][ni][e] = fmaf(static_cast<float>(iacc[mi][ni][e]), xs_e * wsc[ni],
                                          acc[mi][ni][e]);
                }
            }
        }
        if (g256 + 1u < b1) lds_sync();
    }
    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
#endif
}

}  // namespace

#define ROCM_Q8_THREADS 256
#ifdef ROCM_MM_WAVES
#define ROCM_IU8_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#define ROCM_Q8_BOUNDS \
    __launch_bounds__(ROCM_Q8_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#else
#define ROCM_IU8_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#define ROCM_Q8_BOUNDS __launch_bounds__(ROCM_Q8_THREADS)
#endif

extern "C" __global__ ROCM_Q8_BOUNDS void rocm_quant_q8(const float* __restrict__ x,
                                                        float* __restrict__ out, u32 m, u32 k) {
    quant_q8_run(x, out, m, k);
}

#define ROCM_MM_IU8_DEF(NAME, BM, BN, NT, SPLIT, KIND, MINW)                             \
    extern "C" __global__ ROCM_IU8_BOUNDS(NT, MINW) void NAME(                           \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y,     \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                         \
        mm_int4_iu8_run<BM, BN, NT, SPLIT, KIND>(x, w, other, bias_p, y, m, n, k, mode,  \
                                                 ks);                                    \
    }

#define ROCM_MM_IU8_P(N, BM, BN, NT, K, MW) ROCM_MM_IU8_DEF(N, BM, BN, NT, false, K, MW) ROCM_MM_IU8_DEF(N##_sk, BM, BN, NT, true, K, MW)
#define ROCM_MM_IU8_FORM(PRE, K) ROCM_MM_IU8_P(PRE##_iu8_r64, 64u, 64u, 128u, K, 4) ROCM_MM_IU8_P(PRE##_iu8_r64x128, 64u, 128u, 256u, K, 4) ROCM_MM_IU8_P(PRE##_iu8_r128, 128u, 128u, 256u, K, 2)
ROCM_MM_IU8_FORM(rocm_mm_int4, 0u)
ROCM_MM_IU8_FORM(rocm_mm_q4_0, 1u)
ROCM_MM_IU8_FORM(rocm_mm_rocmfp4, 2u)
ROCM_MM_IU8_FORM(rocm_mm_rocmfp4_fast, 3u)
ROCM_MM_IU8_FORM(rocm_mm_rocmfp2, 4u)
#undef ROCM_MM_IU8_FORM
#undef ROCM_MM_IU8_P
#undef ROCM_MM_IU8_DEF
#undef ROCM_IU8_BOUNDS
#undef ROCM_Q8_BOUNDS
#undef ROCM_Q8_THREADS


// Zero-LDS gfx12 BF16 GEMV for small-M (5..8) decode.
namespace {

TESSERA_FN float bf16_dot4(float acc, u32 h0, u32 h1, float4 x) {
    return fmaf(__uint_as_float(h0 << 16u), x.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), x.y,
                     fmaf(__uint_as_float(h1 << 16u), x.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), x.w, acc))));
}

TESSERA_FN void bf16_load_x8(const mm_x_t* __restrict__ xp, float4& x0, float4& x1) {
#if ROCM_MM_X_BF16
    uint4 u = *reinterpret_cast<const uint4*>(xp);
    x0 = make_float4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    x1 = make_float4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                     __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u));
#else
    x0 = *reinterpret_cast<const float4*>(xp);
    x1 = *reinterpret_cast<const float4*>(xp + 4u);
#endif
}

template <bool FULL_M>
TESSERA_FN void mv8_accum2(const mm_x_t* __restrict__ x, u32 m, u32 k, u32 kk, uint4 w0, uint4 w1,
                           float (&acc0)[8], float (&acc1)[8]) {
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (FULL_M || r < m) {
            float4 x0, x1;
            bf16_load_x8(x + u64(r) * k + kk, x0, x1);
            acc0[r] = bf16_dot4(acc0[r], w0.x, w0.y, x0);
            acc0[r] = bf16_dot4(acc0[r], w0.z, w0.w, x1);
            acc1[r] = bf16_dot4(acc1[r], w1.x, w1.y, x0);
            acc1[r] = bf16_dot4(acc1[r], w1.z, w1.w, x1);
        }
    }
}

template <bool FULL_M>
TESSERA_FN void mv8_loop(const mm_x_t* __restrict__ x, const u16* __restrict__ wp0,
                         const u16* __restrict__ wp1, u32 m, u32 k, u32 lane, float (&acc0)[8],
                         float (&acc1)[8]) {
    u32 kk = lane << 3u;
    for (; kk + 256u < k; kk += 512u) {
        uint4 w0a = *reinterpret_cast<const uint4*>(wp0 + kk);
        uint4 w1a = *reinterpret_cast<const uint4*>(wp1 + kk);
        uint4 w0b = *reinterpret_cast<const uint4*>(wp0 + kk + 256u);
        uint4 w1b = *reinterpret_cast<const uint4*>(wp1 + kk + 256u);
        mv8_accum2<FULL_M>(x, m, k, kk, w0a, w1a, acc0, acc1);
        mv8_accum2<FULL_M>(x, m, k, kk + 256u, w0b, w1b, acc0, acc1);
    }
    if (kk < k) {
        uint4 w0 = *reinterpret_cast<const uint4*>(wp0 + kk);
        uint4 w1 = *reinterpret_cast<const uint4*>(wp1 + kk);
        mv8_accum2<FULL_M>(x, m, k, kk, w0, w1, acc0, acc1);
    }
}

}  // namespace

#define ROCM_MM_MV8_THREADS 64
#define ROCM_MM_MV8_W8_THREADS 256
#ifdef ROCM_MM_WAVES
#define ROCM_MM_MV8_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#else
#define ROCM_MM_MV8_BOUNDS(NT) __launch_bounds__(NT)
#endif

extern "C" __global__ ROCM_MM_MV8_BOUNDS(ROCM_MM_MV8_THREADS) void rocm_mm_bf16_mv8(
    const mm_x_t* __restrict__ x, const u16* __restrict__ w, const mm_o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mm_y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 c0 = (blockIdx.x * 2u + warp) * 2u;
    if (c0 >= n) return;
    bool has1 = (c0 + 1u < n);
    const u16* wp0 = w + u64(c0) * k;
    const u16* wp1 = has1 ? (wp0 + k) : wp0;

    float acc0[8] = {}, acc1[8] = {};
    if (m == 8u) {
        mv8_loop<true>(x, wp0, wp1, 8u, k, lane, acc0, acc1);
    } else {
        mv8_loop<false>(x, wp0, wp1, m, k, lane, acc0, acc1);
    }

    float my_v = 0.0f;
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (r < m) {
            float v0 = wave_sum(acc0[r]);
            if (lane == r) my_v = v0;
            if (has1) {
                float v1 = wave_sum(acc1[r]);
                if (lane == 8u + r) my_v = v1;
            }
        }
    }
    if (lane < 16u) {
        u32 r = lane & 7u;
        u32 col = c0 + (lane >> 3u);
        if (r < m && col < n) {
            u64 out_i = u64(r) * n + col;
            if (mode == 0u) {
                store_y_elem(y, out_i, my_v);
            } else {
                float bv = load_mm_bias(mode, other, bias_p, col);
                store_y_elem(y, out_i, mm_act_val(my_v, epi::code(mode), bv, other, out_i));
            }
        }
    }
}

// 1-col/warp zero-LDS BF16 GEMV for large m=5..8 projections.
extern "C" __global__ ROCM_MM_MV8_BOUNDS(ROCM_MM_MV8_W8_THREADS) void rocm_mm_bf16_mv8_w8(
    const mm_x_t* __restrict__ x, const u16* __restrict__ w, const mm_o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mm_y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col = blockIdx.x * 8u + warp;
    if (col >= n) return;
    const u16* wp = w + u64(col) * k;

    float acc[8] = {};
    if (m == 8u) {
        for (u32 kk = lane << 3u; kk < k; kk += 256u) {
            uint4 h = *reinterpret_cast<const uint4*>(wp + kk);
#pragma unroll
            for (u32 r = 0u; r < 8u; r++) {
                float4 x0, x1;
                bf16_load_x8(x + u64(r) * k + kk, x0, x1);
                acc[r] = bf16_dot4(acc[r], h.x, h.y, x0);
                acc[r] = bf16_dot4(acc[r], h.z, h.w, x1);
            }
        }
    } else {
        for (u32 kk = lane << 3u; kk < k; kk += 256u) {
            uint4 h = *reinterpret_cast<const uint4*>(wp + kk);
#pragma unroll
            for (u32 r = 0u; r < 8u; r++) {
                if (r < m) {
                    float4 x0, x1;
                    bf16_load_x8(x + u64(r) * k + kk, x0, x1);
                    acc[r] = bf16_dot4(acc[r], h.x, h.y, x0);
                    acc[r] = bf16_dot4(acc[r], h.z, h.w, x1);
                }
            }
        }
    }

    float my_v = 0.0f;
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (r < m) {
            float v = wave_sum(acc[r]);
            if (lane == r) my_v = v;
        }
    }
    if (lane < m) {
        u64 out_i = u64(lane) * n + col;
        if (mode == 0u) {
            store_y_elem(y, out_i, my_v);
        } else {
            float bv = load_mm_bias(mode, other, bias_p, col);
            store_y_elem(y, out_i, mm_act_val(my_v, epi::code(mode), bv, other, out_i));
        }
    }
}

#undef ROCM_MM_MV8_BOUNDS
#undef ROCM_MM_MV8_W8_THREADS
#undef ROCM_MM_MV8_THREADS

#endif
