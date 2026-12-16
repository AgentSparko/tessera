// Narrow-N ROCm Q8_0 prefill WMMA GEMM.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(Q8PF_WAVES)
#define Q8PF_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(Q8PF_WAVES, 16)))
#else
#define Q8PF_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

using v8f = prim::wmma_f32;
using f16_frag = prim::wmma_f16;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

constexpr u32 Q8PF_BN = 256u;
constexpr u32 Q8PF_BK = 32u;
constexpr u32 Q8PF_BLK = 34u;

TESSERA_FN u32 q8pf_swiz(u32 idx) {
    return ((idx >> 1u) & 3u) << 3u;
}

TESSERA_FN _Float16 q8pf_f16_safe(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

TESSERA_FN u32 q8pf_pack2(float a, float b) {
    return __builtin_bit_cast(u32, f16x2{q8pf_f16_safe(a), q8pf_f16_safe(b)});
}

TESSERA_FN f16_frag q8pf_load_frag(const short row_p[Q8PF_BK], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(f16_frag, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(f16_frag, v);
#endif
}

TESSERA_FN void q8pf_store_w(u16 rw_sc, uint4 rw0, uint4 rw1, short s_w[Q8PF_BN][Q8PF_BK], u32 tid) {
    _Float16 hsc = __builtin_bit_cast(_Float16, rw_sc);
    f16x2 vsc = {hsc, hsc};
    u32 rsw = q8pf_swiz(tid);
    u32 ws[8] = {rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w};
    auto p2 = [&](u32 w4, u32 sh) {
        f16x2 v = {static_cast<_Float16>(static_cast<signed char>(w4 >> sh)),
                   static_cast<_Float16>(static_cast<signed char>(w4 >> (sh + 8u)))};
        return __builtin_bit_cast(u32, v * vsc);
    };
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 a = ws[q * 2u], b = ws[q * 2u + 1u];
        *reinterpret_cast<uint4*>(&s_w[tid][(q * 8u) ^ rsw]) =
            make_uint4(p2(a, 0u), p2(a, 16u), p2(b, 0u), p2(b, 16u));
    }
}

TESSERA_FN float q8pf_act(float v, u32 mode, float a, float b) {
    if (mode == 1u) {
        float x = v * a;
        return x / (1.0f + expf(-x));
    }
    if (mode == 2u) return b / (1.0f + expf(-(v * a)));
    if (mode == 3u) return tanhf(v * a);
    return v;
}

template <u32 BM>
TESSERA_FN void q8pf_run(const float* __restrict__ x, const u8* __restrict__ w,
                         float* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, float a, float b) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = blockIdx.y * BM, c0 = blockIdx.x * Q8PF_BN, ng = k >> 5u;

    constexpr u32 WARPS_N = (BM == 16u) ? 8u : 4u;
    constexpr u32 WARPS_M = 8u / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = Q8PF_BN / (WARPS_N * 16u);
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 lane16 = lane & 15u, sw = q8pf_swiz(lane16);

    alignas(16) __shared__ short s_x[BM][Q8PF_BK];
    alignas(16) __shared__ short s_w[Q8PF_BN][Q8PF_BK];
    v8f acc[WM][WN] = {};

    u32 col = c0 + tid;
    bool col_ok = col < n;
    const u8* w_base = col_ok ? (w + u64(col) * ng * Q8PF_BLK) : nullptr;
    bool full_m = r0 + BM <= m;

    u16 rw_sc = 0u;
    uint4 rw0 = make_uint4(0u, 0u, 0u, 0u), rw1 = make_uint4(0u, 0u, 0u, 0u);
    float2 rx16 = make_float2(0.0f, 0.0f);
    float4 rx4[BM >= 64u ? 2u : 1u];

    auto fetch = [&](u32 g) {
        u32 kb = g << 5u;
        if constexpr (BM == 16u) {
            u32 row = r0 + (tid >> 4u), ck = kb + ((tid & 15u) << 1u);
            rx16 = (full_m || row < m) ? *reinterpret_cast<const float2*>(x + u64(row) * k + ck)
                                       : make_float2(0.0f, 0.0f);
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 row = r0 + s * 32u + tr;
                rx4[s] = (full_m || row < m)
                    ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (col_ok) {
            const u8* bp = w_base + u64(g) * Q8PF_BLK;
            __builtin_memcpy(&rw_sc, bp, 2u);
            __builtin_memcpy(&rw0, bp + 2u, 16u);
            __builtin_memcpy(&rw1, bp + 18u, 16u);
        } else {
            rw_sc = 0u;
            rw0 = rw1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store = [&]() {
        if constexpr (BM == 16u) {
            u32 rl = tid >> 4u, tc = (tid & 15u) << 1u;
            *reinterpret_cast<u32*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) = q8pf_pack2(rx16.x, rx16.y);
        } else {
            u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
            for (u32 s = 0u; s < BM / 32u; s++) {
                u32 rl = s * 32u + tr;
                *reinterpret_cast<uint2*>(&s_x[rl][tc ^ q8pf_swiz(rl)]) =
                    make_uint2(q8pf_pack2(rx4[s].x, rx4[s].y), q8pf_pack2(rx4[s].z, rx4[s].w));
            }
        }
        q8pf_store_w(rw_sc, rw0, rw1, s_w, tid);
    };

    if (ng > 0u) {
        fetch(0u);
        store();
        prim::lds_barrier();
        for (u32 g = 0u; g < ng; g++) {
            if (g + 1u < ng) fetch(g + 1u);
#pragma unroll
            for (u32 kk = 0u; kk < Q8PF_BK; kk += 16u) {
                f16_frag xa[WM];
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
                    xa[mi] = q8pf_load_frag(s_x[(wm_id * WM + mi) * 16u + lane16], sw, kk, lane);
                }
#pragma unroll
                for (u32 ni = 0u; ni < WN; ni++) {
                    f16_frag wb = q8pf_load_frag(s_w[(wn_id * WN + ni) * 16u + lane16], sw, kk, lane);
#pragma unroll
                    for (u32 mi = 0u; mi < WM; mi++) {
                        acc[mi][ni] = prim::mma_f16(acc[mi][ni], xa[mi], wb);
                    }
                }
            }
            if (g + 1u < ng) {
                prim::lds_barrier();
                store();
                prim::lds_barrier();
            }
        }
    }

    u32 half_r = lane >> 4u;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 oc = c0 + (wn_id * WN + ni) * 16u + lane16;
            if (oc < n) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = rm + prim::wmma_row(half_r, e);
                    if (row < m) {
                        float v = acc[mi][ni][e];
                        y[u64(row) * n + oc] = (mode == 0u) ? v : q8pf_act(v, mode, a, b);
                    }
                }
            }
        }
    }
}

}  // namespace

#define Q8PF_ENTRY(BM)                                                                            \
    extern "C" __global__ Q8PF_BOUNDS(256) void rocm_q8_pf_bn256_m##BM(                           \
        const float* x, const u8* w, float* y, u32 m, u32 n, u32 k, u32 mode, float a, float b) { \
        q8pf_run<BM##u>(x, w, y, m, n, k, mode, a, b);                                            \
    }

Q8PF_ENTRY(16)
Q8PF_ENTRY(32)
Q8PF_ENTRY(64)

#undef Q8PF_ENTRY
#undef Q8PF_BOUNDS

#endif  // defined(TESSERA_HIP)
