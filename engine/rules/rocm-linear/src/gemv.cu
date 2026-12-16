// RDNA 3/3.5/4 vectorized INT4, Q4_0, MXFP8, and Q8_0 GEMV.

#include <tessera/1/core>
#include "common.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

template <u32 FORM>
struct G12Spec {
    static constexpr bool Q8_0 = (FORM == 3u);
    static constexpr bool MXFP8 = (FORM == 2u);
    static constexpr bool Q4_0 = (FORM == 1u);
    static constexpr bool BYTE8 = MXFP8 || Q8_0;
    static constexpr u32 BLK = Q8_0 ? 34u : (MXFP8 ? 33u : 18u);
    static constexpr u32 SB_WORDS = Q8_0 ? 276u : (MXFP8 ? 268u : 148u);
    static constexpr u32 V2_LANES = Q8_0 ? 4u : (MXFP8 ? 2u : 0u);
};

struct G12Tile {
    uint4 v0;
    uint4 v1;
    uint4 v2;
};

TESSERA_FN float f16_f32(u16 bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

template <bool Q4_0>
TESSERA_FN float dot_int4_tail(const u8* bp, const float* xp) {
    u16 sb;
    __builtin_memcpy(&sb, bp, 2u);
    float sc = f16_f32(sb);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4;
        __builtin_memcpy(&w4, bp + 2u + q * 4u, 4u);
#pragma unroll
        for (u32 t = 0u; t < 8u; t++) {
            part += float(int4_nib(w4, t)) * xp[int4_elem<Q4_0>(q * 8u + t)];
        }
    }
    return sc * part;
}

struct StagedCursor {
    float sc;
    u32 d0;
    u32 drem;
    u32 cur;

    TESSERA_FN u32 next(const u32* dst, u32 q) {
        u32 nxt = dst[d0 + q + 1u];
        u32 w4 = __builtin_amdgcn_alignbyte(nxt, cur, drem);
        cur = nxt;
        return w4;
    }
};

template <u32 FORM>
TESSERA_FN StagedCursor open_staged(const u32* dst, u32 lane) {
    using S = G12Spec<FORM>;
    u32 byte0 = lane * S::BLK;
    u32 raw = dst[byte0 >> 2u] >> ((byte0 & 3u) << 3u);
    float sc = S::MXFP8 ? __uint_as_float((raw & 0xFFu) << 23u) : f16_f32(static_cast<u16>(raw));
    u32 byte1 = byte0 + (S::MXFP8 ? 1u : 2u);
    u32 d0 = byte1 >> 2u;
    return {sc, d0, byte1 & 3u, dst[d0]};
}

template <bool Q4_0>
TESSERA_FN float dot_int4_x(const u32* dst, u32 lane, const float4 xv[8], float xsum) {
    constexpr u32 STEP = Q4_0 ? 2u : 1u;
    constexpr u32 HI = Q4_0 ? 1u : 4u;
    StagedCursor st = open_staged<0u>(dst, lane);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4 = st.next(dst, q);
        const float4& x0 = Q4_0 ? xv[q] : xv[2u * q];
        const float4& x1 = Q4_0 ? xv[4u + q] : xv[2u * q + 1u];
        part = fmaf(float((w4) & 15u), x0.x, part);
        part = fmaf(float((w4 >> (4u * STEP)) & 15u), x0.y, part);
        part = fmaf(float((w4 >> (8u * STEP)) & 15u), x0.z, part);
        part = fmaf(float((w4 >> (12u * STEP)) & 15u), x0.w, part);
        part = fmaf(float((w4 >> (4u * HI)) & 15u), x1.x, part);
        part = fmaf(float((w4 >> (4u * (HI + STEP))) & 15u), x1.y, part);
        part = fmaf(float((w4 >> (4u * (HI + 2u * STEP))) & 15u), x1.z, part);
        part = fmaf(float((w4 >> (4u * (HI + 3u * STEP))) & 15u), x1.w, part);
    }
    return st.sc * fmaf(-8.0f, xsum, part);
}

template <bool Q8_0>
TESSERA_FN float4 unpack4_b8(u32 w4) {
    if constexpr (Q8_0) {
        return make_float4(float(static_cast<signed char>(w4)),
                           float(static_cast<signed char>(w4 >> 8u)),
                           float(static_cast<signed char>(w4 >> 16u)),
                           float(static_cast<signed char>(w4 >> 24u)));
    }
    return prim::from_e4m3x4(w4);
}

template <u32 FORM>
TESSERA_FN float dot_byte8_x(const u32* dst, u32 lane, const float4 xv[8]) {
    StagedCursor st = open_staged<FORM>(dst, lane);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        float4 wv = unpack4_b8<G12Spec<FORM>::Q8_0>(st.next(dst, q));
        part = fmaf(wv.x, xv[q].x, part);
        part = fmaf(wv.y, xv[q].y, part);
        part = fmaf(wv.z, xv[q].z, part);
        part = fmaf(wv.w, xv[q].w, part);
    }
    return st.sc * part;
}

template <bool Q8_0>
TESSERA_FN float dot_byte8_tail(const u8* bp, const float* xp) {
    float sc;
    if constexpr (Q8_0) {
        u16 sb;
        __builtin_memcpy(&sb, bp, 2u);
        sc = f16_f32(sb);
    } else {
        sc = __uint_as_float(u32(bp[0]) << 23u);
    }
    constexpr u32 OFF = Q8_0 ? 2u : 1u;
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        u32 w4;
        __builtin_memcpy(&w4, bp + OFF + q * 4u, 4u);
        float4 wv = unpack4_b8<Q8_0>(w4);
        float4 xv = *reinterpret_cast<const float4*>(xp + q * 4u);
        part = fmaf(wv.x, xv.x, part);
        part = fmaf(wv.y, xv.y, part);
        part = fmaf(wv.z, xv.z, part);
        part = fmaf(wv.w, xv.w, part);
    }
    return sc * part;
}

template <u32 FORM>
TESSERA_FN float load_x_tile(const float* x, u32 g, u32 lane, float4 (&xv)[8]) {
    const float* xp = x + ((g + lane) << 5u);
    float xsum = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        xv[q] = *reinterpret_cast<const float4*>(xp + q * 4u);
        if constexpr (!G12Spec<FORM>::BYTE8) xsum += (xv[q].x + xv[q].y) + (xv[q].z + xv[q].w);
    }
    return xsum;
}

TESSERA_FN uint4 ld16(const u8* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16u);
    return v;
}

template <u32 FORM>
TESSERA_FN G12Tile load_w_tile(const u8* wp, u32 lane) {
    using S = G12Spec<FORM>;
    G12Tile t;
    t.v0 = ld16(wp + lane * 16u);
    t.v1 = (S::BYTE8 || lane < 4u) ? ld16(wp + (lane + 32u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
    t.v2 = (S::V2_LANES > 0u && lane < S::V2_LANES) ? ld16(wp + (lane + 64u) * 16u)
                                                    : make_uint4(0u, 0u, 0u, 0u);
    return t;
}

template <u32 FORM>
TESSERA_FN void store_w_tile(u32* dst, u32 lane, const G12Tile& t) {
    using S = G12Spec<FORM>;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[lane] = t.v0;
    if (S::BYTE8 || lane < 4u) dst4[lane + 32u] = t.v1;
    if constexpr (S::V2_LANES > 0u) {
        if (lane < S::V2_LANES) dst4[lane + 64u] = t.v2;
    }
}

template <u32 FORM>
TESSERA_FN float dot_w_tile(const u32* dst, u32 lane, const float4 (&xv)[8], float xsum) {
    asm volatile("" ::: "memory");
    if constexpr (G12Spec<FORM>::BYTE8) {
        return dot_byte8_x<FORM>(dst, lane, xv);
    }
    return dot_int4_x<G12Spec<FORM>::Q4_0>(dst, lane, xv, xsum);
}

template <u32 FORM>
TESSERA_FN float dot_w_tail(const u8* bp, const float* xp) {
    if constexpr (G12Spec<FORM>::BYTE8) {
        return dot_byte8_tail<G12Spec<FORM>::Q8_0>(bp, xp);
    }
    return dot_int4_tail<G12Spec<FORM>::Q4_0>(bp, xp);
}

template <u32 RN, u32 FORM>
TESSERA_FN void gemv_row_run(const float* x, const u8* w, const float* other, float* y, u32 n,
                             u32 k, u32 mode, float a, float b) {
    using S = G12Spec<FORM>;
    u32 warp = threadIdx.x >> 5u;
    u32 base = blockIdx.x * (2u * RN) + warp * RN;
    if (base >= n) return;
    u32 lane = threadIdx.x & 31u;
    u32 cnt = (n - base > RN) ? RN : (n - base);
    u32 ng = k >> 5u;
    alignas(16) __shared__ u32 sb[2][S::SB_WORDS];
    u32* dst = sb[warp];
    if (lane == 0u) dst[S::SB_WORDS - 4u] = 0u;
    float sum[RN] = {};
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        float4 xv[8];
        float xsum = load_x_tile<FORM>(x, g, lane, xv);
        G12Tile cur = load_w_tile<FORM>(w + (u64(base) * ng + g) * S::BLK, lane);
        for (u32 off = 0u; off < cnt; off++) {
            store_w_tile<FORM>(dst, lane, cur);
            if (off + 1u < cnt) {
                cur = load_w_tile<FORM>(w + (u64(base + off + 1u) * ng + g) * S::BLK, lane);
            }
            sum[off] += dot_w_tile<FORM>(dst, lane, xv, xsum);
        }
    }
    if (g + lane < ng) {
        const float* xp = x + ((g + lane) << 5u);
        for (u32 off = 0u; off < cnt; off++) {
            sum[off] += dot_w_tail<FORM>(w + (u64(base + off) * ng + g + lane) * S::BLK, xp);
        }
    }
#pragma unroll
    for (u32 off = 0u; off < RN; off++) {
        if (off < cnt) {
            float v = wave_sum(sum[off]);
            if (lane == 0u) y[base + off] = dl_gemv_act(v, mode, a, b, other, base + off);
        }
    }
}

template <u32 FORM>
TESSERA_FN void gemv_narrow_run(const float* x, const u8* w, const float* other, float* y, u32 n,
                                u32 k, u32 mode, float a, float b) {
    if (blockIdx.x >= n) return;
    using S = G12Spec<FORM>;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 ng = k >> 5u;
    alignas(16) __shared__ u32 sb[4][S::SB_WORDS];
    __shared__ float sm[4];
    u32* dst = sb[warp];
    if (lane == 0u) dst[S::SB_WORDS - 4u] = 0u;
    const u8* wr = w + u64(blockIdx.x) * ng * S::BLK;
    float sum = 0.0f;
    for (u32 g = warp * 32u; g + 32u <= ng; g += 128u) {
        float4 xv[8];
        float xsum = load_x_tile<FORM>(x, g, lane, xv);
        store_w_tile<FORM>(dst, lane, load_w_tile<FORM>(wr + u64(g) * S::BLK, lane));
        sum += dot_w_tile<FORM>(dst, lane, xv, xsum);
    }
    u32 g_tail = ng & ~31u;
    if (warp == 0u && g_tail + lane < ng) {
        sum += dot_w_tail<FORM>(wr + u64(g_tail + lane) * S::BLK, x + ((g_tail + lane) << 5u));
    }
    float v = wave_sum(sum);
    if (lane == 0u) sm[warp] = v;
    prim::block_sync();
    if (warp == 0u && lane == 0u) {
        y[blockIdx.x] = dl_gemv_act((sm[0] + sm[1]) + (sm[2] + sm[3]), mode, a, b, other, blockIdx.x);
    }
}

}  // namespace

#define ROCM_G12_ROW_THREADS 64
#define ROCM_G12_NARROW_THREADS 128
#ifdef ROCM_G12_WAVES
#define ROCM_G12_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_G12_WAVES, 16)))
#else
#define ROCM_G12_BOUNDS(NT) __launch_bounds__(NT)
#endif

#define ROCM_G12_ROW_DEF(NAME, RN, FORM)                                                       \
    extern "C" __global__ ROCM_G12_BOUNDS(ROCM_G12_ROW_THREADS) void NAME(                     \
        const float* x, const u8* w, const float* other, float* y, u32 n, u32 k, u32 mode,     \
        float a, float b) {                                                                    \
        gemv_row_run<RN, FORM>(x, w, other, y, n, k, mode, a, b);                              \
    }

#define ROCM_G12_FORM_DEF(PREFIX, FORM)                                                        \
    ROCM_G12_ROW_DEF(PREFIX, 4u, FORM)                                                         \
    ROCM_G12_ROW_DEF(PREFIX##_r4, 2u, FORM)                                                    \
    ROCM_G12_ROW_DEF(PREFIX##_r2, 1u, FORM)                                                    \
    extern "C" __global__ ROCM_G12_BOUNDS(ROCM_G12_NARROW_THREADS) void PREFIX##_narrow(       \
        const float* x, const u8* w, const float* other, float* y, u32 n, u32 k, u32 mode,     \
        float a, float b) {                                                                    \
        gemv_narrow_run<FORM>(x, w, other, y, n, k, mode, a, b);                               \
    }

ROCM_G12_FORM_DEF(rocm_g12_int4, 0u)
ROCM_G12_FORM_DEF(rocm_g12_q40, 1u)
ROCM_G12_FORM_DEF(rocm_g12_mxfp8, 2u)
ROCM_G12_FORM_DEF(rocm_g12_q80, 3u)

#undef ROCM_G12_FORM_DEF
#undef ROCM_G12_ROW_DEF

#endif
