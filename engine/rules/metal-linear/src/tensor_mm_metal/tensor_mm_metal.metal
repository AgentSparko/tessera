// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint TMM_BAND = 8u;

using TmmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TmmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

static inline float tmm_post(float v, uint post, float s0, float s1, float ov) {
    switch (post) {
        case 1u: return tanh(clamp(v, -10.0f, 10.0f));
        case 2u: return 1.0f / (1.0f + exp(-v));
        case 3u: return (1.0f / (1.0f + exp(-v))) * ov;
        case 4u: return tanh(clamp(v, -10.0f, 10.0f)) * ov;
        case 5u: {
            float x = v * s0;
            return x / (1.0f + exp(-x));
        }
        case 6u: return (1.0f / (1.0f + exp(-(v * s0)))) * s1;
        case 7u: return (v / (1.0f + exp(-v))) * ov;
        case 8u: return v + ov;
        case 9u: return v * ov;
        default: return v;
    }
}

// Band-swizzled tile origin for L2 weight reuse.
static inline uint2 tmm_tile_origin(uint group, uint m, uint n, uint bm, uint bn) {
    uint tiles_m = (m + bm - 1u) / bm;
    uint band = (n >= 2u * m) ? tiles_m : min(TMM_BAND, tiles_m);
    uint per_band = band * ((n + bn - 1u) / bn);
    uint first = (group / per_band) * band;
    uint height = min(band, tiles_m - first);
    uint row0 = (first + (group % per_band) % height) * bm;
    uint col0 = ((group % per_band) / height) * bn;
    return uint2(row0, col0);
}

kernel void tmm_cast_bf16(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]) {
    ulong lim = ulong(total);
    ulong step = ulong(gsz) * 4ul;
    for (ulong i = ulong(gid) * 4ul; i < lim; i += step) {
        if (i + 4ul <= lim) {
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        } else {
            for (ulong j = i; j < lim; j++) y[j] = bfloat(x[j]);
        }
    }
}

template <uint BM, uint BN, bool HAS_OTHER>
static inline void tmm_body(
    device const bfloat *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint post,
    float s0,
    float s1,
    uint group) {
    uint2 origin = tmm_tile_origin(group, m, n, BM, BN);
    uint row0 = origin.x;
    uint col0 = origin.y;
    uint rem_m = min(BM, m - row0);
    uint rem_n = min(BN, n - col0);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    TmmDevB ta(
        (device bfloat *)(x + ulong(row0) * k),
        dextents<int32_t, 2>(int(k), int(rem_m)),
        array<int32_t, 2>({1, int(k)}));
    TmmDevB tb(
        (device bfloat *)(w + ulong(col0) * k),
        dextents<int32_t, 2>(int(k), int(rem_n)),
        array<int32_t, 2>({1, int(k)}));
    TmmDevF tc(
        out + ulong(row0) * n + col0,
        dextents<int32_t, 2>(int(rem_n), int(rem_m)),
        array<int32_t, 2>({1, int(n)}));

    if constexpr (!HAS_OTHER) {
        if (post == 0u) {
            op.run(ta, tb, tc);
            return;
        }
    }
    auto acc = op.template get_destination_cooperative_tensor<TmmDevB, TmmDevB, float>();
    op.run(ta, tb, acc);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            float ov = 0.0f;
            if constexpr (HAS_OTHER) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]);
                uint row = uint(at[1]);
                if (row < rem_m && col < rem_n) {
                    ov = other[ulong(row0 + row) * n + col0 + col];
                }
            }
            acc[i] = tmm_post(acc[i], post, s0, s1, ov);
        }
    }
    acc.store(tc);
}

#define TMM_KERNEL(NAME, BM, BN)                                                           \
    kernel void NAME(                                                                      \
        device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],        \
        device float *out [[buffer(2)]],                                                   \
        constant uint &m [[buffer(3)]], constant uint &n [[buffer(4)]],                    \
        constant uint &k [[buffer(5)]], constant uint &post [[buffer(6)]],                 \
        constant float &s0 [[buffer(7)]], constant float &s1 [[buffer(8)]],                \
        uint group [[threadgroup_position_in_grid]]) {                                     \
        tmm_body<BM, BN, false>(x, w, nullptr, out, m, n, k, post, s0, s1, group);         \
    }

#define TMM_GATE_KERNEL(NAME, BM, BN)                                                      \
    kernel void NAME(                                                                      \
        device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],        \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],          \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                    \
        constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                 \
        constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],                \
        uint group [[threadgroup_position_in_grid]]) {                                     \
        tmm_body<BM, BN, true>(x, w, other, out, m, n, k, post, s0, s1, group);            \
    }

TMM_KERNEL(tmm_bf16_64x128, 64u, 128u)
TMM_GATE_KERNEL(tmm_bf16_64x128_gate, 64u, 128u)
TMM_KERNEL(tmm_bf16_32x64, 32u, 64u)
TMM_GATE_KERNEL(tmm_bf16_32x64_gate, 32u, 64u)
