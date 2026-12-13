// RDNA 3/3.5/4 HIP WMMA and LDS-tiled batched matmul.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

#ifndef ROCM_BM_THREADS
#define ROCM_BM_THREADS 128u
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
using bf16_frag = prim::wmma_bf16;

TESSERA_FN _Float16 bm_clamp_f16(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

TESSERA_FN u32 bm_pack2_f16(float a, float b) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(u32, f16x2{bm_clamp_f16(a), bm_clamp_f16(b)});
}

TESSERA_FN u32 bm_pack2_bf16(float a, float b) {
    u32 ba = __float_as_uint(a), bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN float bm_load_1(const u8* p, u64 idx, u32 fmt) {
    if (fmt == 0u) return reinterpret_cast<const float*>(p)[idx];
    if (fmt == 1u) return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return static_cast<float>(__builtin_bit_cast(_Float16, reinterpret_cast<const u16*>(p)[idx]));
}

TESSERA_FN void bm_store_1(u8* p, u64 idx, float v, u32 fmt) {
    if (fmt == 0u) reinterpret_cast<float*>(p)[idx] = v;
    else if (fmt == 1u) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<u16*>(p)[idx] = __builtin_bit_cast(u16, bm_clamp_f16(v));
}

template <bool F16>
TESSERA_FN uint2 bm_load4_half(const u8* p, u64 row_off, u32 ck, u32 k, u32 fmt) {
    if (ck + 4u <= k && (k & 3u) == 0u) {
        if constexpr (F16) {
            if (fmt == 2u) {
                return *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + row_off + ck);
            }
        } else {
            if (fmt == 1u) {
                return *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + row_off + ck);
            }
        }
        if (fmt == 0u) {
            float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + row_off + ck);
            return make_uint2(F16 ? bm_pack2_f16(f.x, f.y) : bm_pack2_bf16(f.x, f.y),
                              F16 ? bm_pack2_f16(f.z, f.w) : bm_pack2_bf16(f.z, f.w));
        }
    }
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        if (ck + i < k) v[i] = bm_load_1(p, row_off + ck + i, fmt);
    }
    return make_uint2(F16 ? bm_pack2_f16(v[0], v[1]) : bm_pack2_bf16(v[0], v[1]),
                      F16 ? bm_pack2_f16(v[2], v[3]) : bm_pack2_bf16(v[2], v[3]));
}

template <bool F16> struct BmFrag { using type = bf16_frag; };
template <> struct BmFrag<true> { using type = f16_frag; };

TESSERA_FN u32 bm_swiz32(u32 idx) { return ((idx >> 1u) & 3u) << 3u; }

template <typename V>
TESSERA_FN V bm_load_frag(const short row_p[32], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(V, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(V, v);
#endif
}

template <u32 BM, u32 BN, bool F16>
TESSERA_FN void bm_wmma_run(const u8* __restrict__ x, const u8* __restrict__ w,
                            u8* __restrict__ out, u32 m, u32 n, u32 k, u32 x_div, u32 batches,
                            u32 fmts) {
    constexpr u32 WM = BM / 32u, WN = BN / 32u;
    using frag_t = typename BmFrag<F16>::type;
    u32 rtiles = (m + BM - 1u) / BM;
    u32 b = blockIdx.y / rtiles, bm = blockIdx.y - b * rtiles;
    if (b >= batches) return;
    u32 r0 = bm * BM, c0 = blockIdx.x * BN;
    if (r0 >= m || c0 >= n) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm_id = warp >> 1u, wn_id = warp & 1u;
    u32 x_fmt = fmts & 3u, w_fmt = (fmts >> 2u) & 3u, y_fmt = (fmts >> 4u) & 3u;
    u32 lane16 = lane & 15u, half_r = lane >> 4u, sw = bm_swiz32(lane16);
    u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;

    alignas(16) __shared__ short s_x[2][BM][32];
    alignas(16) __shared__ short s_w[2][BN][32];
    v8f acc[WM][WN] = {};
    u64 wbase = u64(b) * u64(n) * u64(k);
    u32 steps = (k + 31u) >> 5u;

    auto load_stage = [&](u32 st, u32 kb) {
        u32 ck = kb + tc;
#pragma unroll
        for (u32 s = 0u; s < BM / 16u; s++) {
            u32 rl = s * 16u + tr;
            u32 gr = r0 + rl;
            uint2 v = make_uint2(0u, 0u);
            if (gr < m && ck < k) {
                u64 xr = ((u64(b) * m + gr) / x_div) * k;
                v = bm_load4_half<F16>(x, xr, ck, k, x_fmt);
            }
            *reinterpret_cast<uint2*>(&s_x[st][rl][tc ^ bm_swiz32(rl)]) = v;
        }
#pragma unroll
        for (u32 s = 0u; s < BN / 16u; s++) {
            u32 cl = s * 16u + tr;
            u32 gc = c0 + cl;
            uint2 v = make_uint2(0u, 0u);
            if (gc < n && ck < k) {
                v = bm_load4_half<F16>(w, wbase + u64(gc) * k, ck, k, w_fmt);
            }
            *reinterpret_cast<uint2*>(&s_w[st][cl][tc ^ bm_swiz32(cl)]) = v;
        }
    };

    if (steps > 0u) {
        load_stage(0u, 0u);
        prim::lds_barrier();
        for (u32 st = 0u; st < steps; st++) {
            u32 cur = st & 1u, nxt = cur ^ 1u;
            if (st + 1u < steps) load_stage(nxt, (st + 1u) << 5u);
#pragma unroll
            for (u32 kk = 0u; kk < 32u; kk += 16u) {
                frag_t wf[WN];
#pragma unroll
                for (u32 ni = 0u; ni < WN; ni++) {
                    u32 lc = (wn_id * WN + ni) * 16u + lane16;
                    wf[ni] = bm_load_frag<frag_t>(s_w[cur][lc], sw, kk, lane);
                }
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
                    u32 lr = (wm_id * WM + mi) * 16u + lane16;
                    frag_t xh = bm_load_frag<frag_t>(s_x[cur][lr], sw, kk, lane);
#pragma unroll
                    for (u32 ni = 0u; ni < WN; ni++) {
                        if constexpr (F16) acc[mi][ni] = prim::mma_f16(acc[mi][ni], xh, wf[ni]);
                        else acc[mi][ni] = prim::mma_bf16(acc[mi][ni], xh, wf[ni]);
                    }
                }
            }
            if (st + 1u < steps) prim::lds_barrier();
        }
    }

    u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (col >= n) continue;
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 row = rm + prim::wmma_row(half_r, e);
                if (row < m) bm_store_1(out, obase + u64(row) * n + col, acc[mi][ni][e], y_fmt);
            }
        }
    }
}

TESSERA_FN void bm_f32_run(const float* __restrict__ x, const float* __restrict__ w,
                           float* __restrict__ out, u32 m, u32 n, u32 k, u32 x_div, u32 batches) {
    constexpr u32 BM = 32u, BN = 32u, BK = 32u;
    u32 rtiles = (m + BM - 1u) >> 5u;
    u32 b = blockIdx.y / rtiles, bm = blockIdx.y - b * rtiles;
    if (b >= batches) return;
    u32 r0 = bm << 5u, c0 = blockIdx.x << 5u;
    if (r0 >= m || c0 >= n) return;

    u32 tid = threadIdx.x, ty = tid >> 3u, tx = tid & 7u, tc = tx << 2u;
    __shared__ float s_x[BM][BK + 1u];
    __shared__ float s_w[BN][BK + 1u];
    float acc[2][4] = {};
    u64 wbase = u64(b) * u64(n) * u64(k);
    u32 k_tiles = (k + BK - 1u) >> 5u;
    bool k4 = (k & 3u) == 0u;

    for (u32 t = 0u; t < k_tiles; t++) {
        u32 kb = t << 5u, ck = kb + tc;
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            u32 rl = ty + s * 16u, row = r0 + rl, col = c0 + rl;
            if (row < m && ck + 4u <= k && k4) {
                u64 xr = ((u64(b) * m + row) / x_div) * k + ck;
                float4 xv = *reinterpret_cast<const float4*>(x + xr);
                s_x[rl][tc] = xv.x; s_x[rl][tc + 1u] = xv.y;
                s_x[rl][tc + 2u] = xv.z; s_x[rl][tc + 3u] = xv.w;
            } else {
                u64 xr = row < m ? ((u64(b) * m + row) / x_div) * k : 0ull;
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    s_x[rl][tc + j] = (row < m && ck + j < k) ? x[xr + ck + j] : 0.0f;
                }
            }
            if (col < n && ck + 4u <= k && k4) {
                float4 wv = *reinterpret_cast<const float4*>(w + wbase + u64(col) * k + ck);
                s_w[rl][tc] = wv.x; s_w[rl][tc + 1u] = wv.y;
                s_w[rl][tc + 2u] = wv.z; s_w[rl][tc + 3u] = wv.w;
            } else {
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    s_w[rl][tc + j] = (col < n && ck + j < k) ? w[wbase + u64(col) * k + ck + j] : 0.0f;
                }
            }
        }
        prim::block_sync();
#pragma unroll 4
        for (u32 kk = 0u; kk < BK; kk++) {
            float x0 = s_x[ty][kk], x1 = s_x[ty + 16u][kk];
            float ws[4] = {s_w[tc][kk], s_w[tc + 1u][kk], s_w[tc + 2u][kk], s_w[tc + 3u][kk]};
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                acc[0][j] = fmaf(x0, ws[j], acc[0][j]);
                acc[1][j] = fmaf(x1, ws[j], acc[1][j]);
            }
        }
        prim::block_sync();
    }

    u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 row = r0 + ty + i * 16u;
        if (row >= m) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 col = c0 + tc + j;
            if (col < n) out[obase + u64(row) * n + col] = acc[i][j];
        }
    }
}

}  // namespace

#define ROCM_BM_WMMA_DEF(NAME, BM, BN, F16)                                                      \
    extern "C" __global__ __launch_bounds__(ROCM_BM_THREADS) void NAME(                          \
        const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 x_div, u32 batches,          \
        u32 fmts) {                                                                              \
        bm_wmma_run<BM, BN, F16>(x, w, out, m, n, k, x_div, batches, fmts);                      \
    }

ROCM_BM_WMMA_DEF(rocm_batched_f16_r32, 32u, 64u, true)
ROCM_BM_WMMA_DEF(rocm_batched_f16_r64, 64u, 64u, true)
ROCM_BM_WMMA_DEF(rocm_batched_bf16_r32, 32u, 64u, false)
ROCM_BM_WMMA_DEF(rocm_batched_bf16_r64, 64u, 64u, false)
#undef ROCM_BM_WMMA_DEF

extern "C" __global__ __launch_bounds__(ROCM_BM_THREADS) void rocm_batched_f32_r32(
    const float* x, const float* w, float* out, u32 m, u32 n, u32 k, u32 x_div, u32 batches,
    u32) {
    bm_f32_run(x, w, out, m, n, k, x_div, batches);
}

#endif
