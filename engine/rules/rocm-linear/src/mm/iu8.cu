// RDNA 4 W4A8 iu8 WMMA prefill and Q8_256 quantizer.

#include <tessera/1/core>
#include "common.cuh"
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

template <bool Q4_0>
TESSERA_FN void unpack_scaled_lds(uint4 q, int r_signed, u8 dst[32], u32 cl) {
    bool neg = (r_signed < 0);
    u32 rqa = static_cast<u32>(neg ? -r_signed : r_signed);
    u32 b = neg ? (128u - 7u * rqa) : (128u - 8u * rqa);
    u32 bias2 = b | (b << 16u);
    u32 xm = neg ? 0xFFFFFFFFu : 0u;
    u32 w0 = q.x ^ xm, w1 = q.y ^ xm, w2 = q.z ^ xm, w3 = q.w ^ xm;
    if constexpr (Q4_0) {
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 0u)]) = unpack8_q40(w0, w1, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 1u)]) = unpack8_q40(w2, w3, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 2u)]) =
            unpack8_q40(w0 >> 4u, w1 >> 4u, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 3u)]) =
            unpack8_q40(w2 >> 4u, w3 >> 4u, rqa, bias2);
    } else {
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 0u)]) = unpack8_int4(w0, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 1u)]) = unpack8_int4(w1, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 2u)]) = unpack8_int4(w2, rqa, bias2);
        *reinterpret_cast<uint2*>(&dst[b8_swiz_off(cl, 3u)]) = unpack8_int4(w3, rqa, bias2);
    }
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

// Folded-scale W4A8 iu8 WMMA GEMM over G=256 groups.
template <u32 BM, u32 BN, u32 NT, bool SPLIT, bool Q4_0>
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
    const u8* wrow = w + u64(col_ok ? col : 0u) * u64(ng) * 18u;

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
        float sc[4], amax = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            u16 sb = 0u;
            if (col_ok) __builtin_memcpy(&sb, wrow + u64(gb0 + q * 2u + sg_w) * 18u, 2u);
            sc[q] = static_cast<float>(__builtin_bit_cast(_Float16, sb));
            amax = fmaxf(amax, fabsf(sc[q]));
        }
        amax = fmaxf(amax, prim::wave_xor_f32(amax, 1u));
        float inv_max = (amax > 0.0f) ? (15.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        u32 rq_pack = 0u;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            int r = static_cast<int>(__builtin_rintf(sc[q] * inv_max));
            rq_pack |= (u32(r & 0xFF) << (q * 8u));
        }
        if (sg_w == 0u) s_wsc[cl] = amax * (1.0f / 15.0f);
        if (sg_x == 0u && hx == 0u) s_xsc[rl] = row_ok ? xs_row[g256] : 0.0f;

        prim::wmma_i32 iacc[WM][WN];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) iacc[mi][ni] = zero_i32;
        }

        uint4 rq = make_uint4(0u, 0u, 0u, 0u);
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u), rx1 = make_uint4(0u, 0u, 0u, 0u);
        if (col_ok) __builtin_memcpy(&rq, wrow + u64(gb0 + sg_w) * 18u + 2u, 16u);
        if (row_ok) {
            const uint4* qp = reinterpret_cast<const uint4*>(xq_row + u64(gb0 + sg_x) * 8u);
            if constexpr (X_HALF) {
                rx0 = qp[hx];
            } else {
                rx0 = qp[0];
                rx1 = qp[1];
            }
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
            int rs = static_cast<int>(static_cast<signed char>(rq_pack & 0xFFu));
            rq_pack >>= 8u;
            unpack_scaled_lds<Q4_0>(rq, rs, s_w[sg_w][cl], cl);
            lds_sync();

            if (q + 1u < 4u) {
                u32 nw = gb0 + (q + 1u) * 2u + sg_w;
                u32 nx = gb0 + (q + 1u) * 2u + sg_x;
                if (col_ok) __builtin_memcpy(&rq, wrow + u64(nw) * 18u + 2u, 16u);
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

#define ROCM_MM_IU8_DEF(NAME, BM, BN, NT, SPLIT, Q4_0, MINW)                             \
    extern "C" __global__ ROCM_IU8_BOUNDS(NT, MINW) void NAME(                           \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y,     \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                         \
        mm_int4_iu8_run<BM, BN, NT, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode,  \
                                                 ks);                                    \
    }

#define ROCM_MM_IU8_FORM(PRE, Q4_0)                                           \
    ROCM_MM_IU8_DEF(PRE##_iu8_r64, 64u, 64u, 128u, false, Q4_0, 4)            \
    ROCM_MM_IU8_DEF(PRE##_iu8_r64_sk, 64u, 64u, 128u, true, Q4_0, 4)          \
    ROCM_MM_IU8_DEF(PRE##_iu8_r64x128, 64u, 128u, 256u, false, Q4_0, 4)       \
    ROCM_MM_IU8_DEF(PRE##_iu8_r64x128_sk, 64u, 128u, 256u, true, Q4_0, 4)     \
    ROCM_MM_IU8_DEF(PRE##_iu8_r128, 128u, 128u, 256u, false, Q4_0, 2)         \
    ROCM_MM_IU8_DEF(PRE##_iu8_r128_sk, 128u, 128u, 256u, true, Q4_0, 2)

ROCM_MM_IU8_FORM(rocm_mm_int4, false)
ROCM_MM_IU8_FORM(rocm_mm_q4_0, true)
#undef ROCM_MM_IU8_FORM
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
