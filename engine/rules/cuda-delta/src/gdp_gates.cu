// Fused CUDA GDP decay and beta projection kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef GDP_WARPS
#define GDP_WARPS 4u
#endif
#ifndef GDP_MIN_BLOCKS
#define GDP_MIN_BLOCKS 4
#endif

constexpr u32 GDP_THREADS = GDP_WARPS * 32u;
constexpr u32 GDP_STEP_K = GDP_THREADS * 8u;

namespace {

TESSERA_FN float gdp_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down_sync(0xffffffffu, v, int(off));
    }
    return v;
}

TESSERA_FN uint4 gdp_ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(reinterpret_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

TESSERA_FN float4 gdp_load_x4(const void* xp, u64 off, bool x_bf16) {
    if (x_bf16) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(xp) + off));
        return make_float4(
            __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(xp) + off));
}

TESSERA_FN float gdp_dot4(float acc, u32 h0, u32 h1, float4 xv) {
    return fmaf(__uint_as_float(h0 << 16u), xv.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), xv.y,
                     fmaf(__uint_as_float(h1 << 16u), xv.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), xv.w, acc))));
}

TESSERA_FN float gdp_load_scalar(const void* p, u32 idx, bool bf16) {
    if (bf16) return prim::from_bf16(__ldg(static_cast<const u16*>(p) + idx));
    return __ldg(static_cast<const float*>(p) + idx);
}

TESSERA_FN void gdp_store_scalar(void* p, u64 idx, float v, bool bf16) {
    if (bf16) {
        static_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN float gdp_round(float v, bool bf16) {
    return bf16 ? __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u) : v;
}

TESSERA_FN float gdp_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

TESSERA_FN float gdp_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Bitmask `flags`: bits 0..13 toggle BF16 rounding and lower clamp.
template <u32 TILE_M, bool X_BF16>
TESSERA_FN void gdp_decay_beta_run(
    const void* __restrict__ x,
    const u16* __restrict__ w_decay,
    const void* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    const u16* __restrict__ w_beta,
    void* __restrict__ y_decay,
    void* __restrict__ y_beta,
    u32 rows,
    u32 n_decay,
    u32 n_beta,
    u32 k,
    float decay_lower,
    u32 flags) {
    TESSERA_PDL();
    u32 col = blockIdx.x;
    u32 r0 = blockIdx.y * TILE_M;
    if (col >= n_decay + n_beta || r0 >= rows) return;

    bool is_decay = col < n_decay;
    u32 local = is_decay ? col : (col - n_decay);
    const u16* wr = (is_decay ? w_decay : w_beta) + u64(local) * u64(k);
    u32 m_rem = (rows - r0 < TILE_M) ? (rows - r0) : TILE_M;

    float acc[TILE_M];
#pragma unroll
    for (u32 r = 0u; r < TILE_M; r++) acc[r] = 0.0f;

    u32 tid = threadIdx.x;
    for (u32 i = tid << 3u; i < k; i += GDP_STEP_K) {
        uint4 h = gdp_ld_nc4(wr + i);
#pragma unroll
        for (u32 r = 0u; r < TILE_M; r++) {
            if (r < m_rem) {
                u64 xoff = u64(r0 + r) * u64(k) + u64(i);
                acc[r] = gdp_dot4(acc[r], h.x, h.y, gdp_load_x4(x, xoff, X_BF16));
                acc[r] = gdp_dot4(acc[r], h.z, h.w, gdp_load_x4(x, xoff + 4ull, X_BF16));
            }
        }
    }

    __shared__ float sm[GDP_WARPS][TILE_M];
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
#pragma unroll
    for (u32 r = 0u; r < TILE_M; r++) {
        float ws = gdp_warp_sum(acc[r]);
        if (lane == 0u) sm[warp][r] = ws;
    }
    prim::block_sync();

    if (tid >= m_rem) return;
    float dot = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < GDP_WARPS; w++) dot += sm[w][tid];

    u64 row = u64(r0 + tid);
    if (is_decay) {
        float v = gdp_round(dot, (flags & (1u << 5u)) != 0u);
        float db = gdp_load_scalar(dt_bias, local, (flags & (1u << 1u)) != 0u);
        float sum = gdp_round(v + db, (flags & (1u << 6u)) != 0u);
        float sp = gdp_round(gdp_softplus(sum), (flags & (1u << 7u)) != 0u);
        float al = gdp_load_scalar(a_log, local, (flags & (1u << 2u)) != 0u);
        float an = gdp_round(-expf(al), (flags & (1u << 8u)) != 0u);
        float out = __fmul_rn(sp, an);
        if ((flags & (1u << 10u)) != 0u) {
            out = gdp_round(out, (flags & (1u << 11u)) != 0u);
            out = gdp_round(out - decay_lower, (flags & (1u << 12u)) != 0u);
            out = gdp_round(fmaxf(out, 0.0f), (flags & (1u << 13u)) != 0u);
            out += decay_lower;
        }
        gdp_store_scalar(y_decay, row * u64(n_decay) + u64(local), out, (flags & (1u << 3u)) != 0u);
    } else {
        float v = gdp_round(dot, (flags & (1u << 9u)) != 0u);
        float out = gdp_sigmoid(v);
        gdp_store_scalar(y_beta, row * u64(n_beta) + u64(local), out, (flags & (1u << 4u)) != 0u);
    }
}

}  // namespace

#define GDP_ENTRY(NAME, TILE_M, X_BF16)                                                      \
    extern "C" __global__ __launch_bounds__(GDP_THREADS, GDP_MIN_BLOCKS) void NAME(          \
        const void* x, const u16* w_decay, const void* dt_bias, const void* a_log,           \
        const u16* w_beta, void* y_decay, void* y_beta,                                      \
        u32 rows, u32 n_decay, u32 n_beta, u32 k, float decay_lower, u32 flags) {            \
        gdp_decay_beta_run<TILE_M, X_BF16>(                                                  \
            x, w_decay, dt_bias, a_log, w_beta, y_decay, y_beta,                             \
            rows, n_decay, n_beta, k, decay_lower, flags);                                   \
    }

GDP_ENTRY(tessera_gdp_decay_beta_m1_bf16, 1u, true)
GDP_ENTRY(tessera_gdp_decay_beta_m1_f32, 1u, false)
GDP_ENTRY(tessera_gdp_decay_beta_m4_bf16, 4u, true)
GDP_ENTRY(tessera_gdp_decay_beta_m4_f32, 4u, false)
#undef GDP_ENTRY

#endif
