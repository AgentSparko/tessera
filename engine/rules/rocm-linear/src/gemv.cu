// RDNA 3/3.5/4 vectorized INT4, Q4_0, MXFP8, and Q8_0 GEMV.

#include <tessera/1/core>
#include "common.cuh"
#include "rocmfpx.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

template <u32 FORM>
struct G12Spec {
    static constexpr bool Q4_0 = (FORM == 1u), MXFP8 = (FORM == 2u), Q8_0 = (FORM == 3u), BYTE8 = MXFP8 || Q8_0;
    static constexpr bool ROCMFP4 = (FORM == 4u), ROCMFP4_FAST = (FORM == 5u), ROCMFP2 = (FORM == 6u), NEEDS_XSUM = (FORM <= 1u);
    static constexpr u32 BLK = Q8_0 ? 34u : (MXFP8 ? 33u : (ROCMFP2 ? 10u : (ROCMFP4_FAST ? 17u : 18u)));
    static constexpr u32 SB_WORDS = Q8_0 ? 276u : (MXFP8 ? 268u : (ROCMFP2 ? 84u : (ROCMFP4_FAST ? 140u : 148u)));
    static constexpr u32 V1_LANES = BYTE8 ? 32u : (ROCMFP2 ? 0u : (ROCMFP4_FAST ? 2u : 4u));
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

TESSERA_FN float dot4_i8_f32(u32 p, float4 x, float a) {
    a = fmaf(float(static_cast<signed char>(p & 0xFFu)), x.x, a);
    a = fmaf(float(static_cast<signed char>((p >> 8u) & 0xFFu)), x.y, a);
    a = fmaf(float(static_cast<signed char>((p >> 16u) & 0xFFu)), x.z, a);
    return fmaf(float(static_cast<signed char>(p >> 24u)), x.w, a);
}
template <bool FAST>
TESSERA_FN float dot_rf4_w(const u32 w[4], u32 e0, u32 e1, const float4 xv[8]) {
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        uint2 lh = rocmfp4_unpack8_i8(w[q]);
        p0 = dot4_i8_f32(lh.x, xv[q], p0); p1 = dot4_i8_f32(lh.y, xv[4u + q], p1);
    }
    return FAST ? rocm_ue4m3(e0) * (p0 + p1) : (rocm_ue4m3(e0) * p0 + rocm_ue4m3(e1) * p1);
}
template <bool FAST>
TESSERA_FN float dot_rocmfp4_x(const u32* dst, u32 lane, const float4 xv[8]) {
    u32 b0 = lane * (FAST ? 17u : 18u), d0 = b0 >> 2u, rem = b0 & 3u, cur = dst[d0], w[4];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) { u32 n = dst[d0 + q + 1u]; w[q] = __builtin_amdgcn_alignbyte(n, cur, rem); cur = n; }
    u32 es = FAST ? (cur >> (rem << 3u)) : __builtin_amdgcn_alignbyte(dst[d0 + 5u], cur, rem);
    return dot_rf4_w<FAST>(w, es & 0xFFu, (es >> 8u) & 0xFFu, xv);
}
template <bool FAST>
TESSERA_FN float dot_rocmfp4_tail(const u8* bp, const float* xp) {
    u32 w[4]; float4 xv[8]; __builtin_memcpy(w, bp, 16u); __builtin_memcpy(xv, xp, 128u);
    return dot_rf4_w<FAST>(w, bp[16u], FAST ? bp[16u] : bp[17u], xv);
}
TESSERA_FN float dot_rf2_w(u32 q0, u32 q1, u32 e0, u32 e1, const float4 xv[8]) {
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (u32 b = 0u; b < 4u; b++) {
        p0 = dot4_i8_f32(rocmfp2_unpack4_i8((q0 >> (b << 3u)) & 0xFFu), xv[b], p0);
        p1 = dot4_i8_f32(rocmfp2_unpack4_i8((q1 >> (b << 3u)) & 0xFFu), xv[4u + b], p1);
    }
    return rocm_ue4m3(e0) * p0 + rocm_ue4m3(e1) * p1;
}
TESSERA_FN float dot_rocmfp2_x(const u32* dst, u32 lane, const float4 xv[8]) {
    u32 b0 = lane * 10u, d0 = b0 >> 2u, rem = b0 & 3u, n0 = dst[d0], n1 = dst[d0 + 1u], n2 = dst[d0 + 2u];
    return dot_rf2_w(__builtin_amdgcn_alignbyte(n1, n0, rem), __builtin_amdgcn_alignbyte(n2, n1, rem),
                     __builtin_amdgcn_alignbyte(dst[d0 + 3u], n2, rem) & 0xFFu,
                     (__builtin_amdgcn_alignbyte(dst[d0 + 3u], n2, rem) >> 8u) & 0xFFu, xv);
}
TESSERA_FN float dot_rocmfp2_tail(const u8* bp, const float* xp) {
    u32 q0, q1; float4 xv[8]; __builtin_memcpy(&q0, bp, 4u); __builtin_memcpy(&q1, bp + 4u, 4u); __builtin_memcpy(xv, xp, 128u);
    return dot_rf2_w(q0, q1, bp[8u], bp[9u], xv);
}

template <u32 FORM>
TESSERA_FN float load_x_tile(const float* x, u32 g, u32 lane, float4 (&xv)[8]) {
    const float* xp = x + ((g + lane) << 5u);
    float xsum = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        xv[q] = *reinterpret_cast<const float4*>(xp + q * 4u);
        if constexpr (G12Spec<FORM>::NEEDS_XSUM) xsum += (xv[q].x + xv[q].y) + (xv[q].z + xv[q].w);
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
    t.v0 = (!S::ROCMFP2 || lane < 20u) ? ld16(wp + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
    t.v1 = (lane < S::V1_LANES) ? ld16(wp + (lane + 32u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
    t.v2 = (S::V2_LANES > 0u && lane < S::V2_LANES) ? ld16(wp + (lane + 64u) * 16u)
                                                    : make_uint4(0u, 0u, 0u, 0u);
    return t;
}

template <u32 FORM>
TESSERA_FN void store_w_tile(u32* dst, u32 lane, const G12Tile& t) {
    using S = G12Spec<FORM>;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    if (!S::ROCMFP2 || lane < 20u) dst4[lane] = t.v0;
    if constexpr (S::V1_LANES > 0u) if (lane < S::V1_LANES) dst4[lane + 32u] = t.v1;
    if constexpr (S::V2_LANES > 0u) if (lane < S::V2_LANES) dst4[lane + 64u] = t.v2;
}

template <u32 FORM>
TESSERA_FN float dot_w_tile(const u32* dst, u32 lane, const float4 (&xv)[8], float xsum) {
    asm volatile("" ::: "memory");
    if constexpr (G12Spec<FORM>::BYTE8) return dot_byte8_x<FORM>(dst, lane, xv);
    if constexpr (G12Spec<FORM>::ROCMFP4) return dot_rocmfp4_x<false>(dst, lane, xv);
    if constexpr (G12Spec<FORM>::ROCMFP4_FAST) return dot_rocmfp4_x<true>(dst, lane, xv);
    if constexpr (G12Spec<FORM>::ROCMFP2) return dot_rocmfp2_x(dst, lane, xv);
    return dot_int4_x<G12Spec<FORM>::Q4_0>(dst, lane, xv, xsum);
}

template <u32 FORM>
TESSERA_FN float dot_w_tail(const u8* bp, const float* xp) {
    if constexpr (G12Spec<FORM>::BYTE8) return dot_byte8_tail<G12Spec<FORM>::Q8_0>(bp, xp);
    if constexpr (G12Spec<FORM>::ROCMFP4) return dot_rocmfp4_tail<false>(bp, xp);
    if constexpr (G12Spec<FORM>::ROCMFP4_FAST) return dot_rocmfp4_tail<true>(bp, xp);
    if constexpr (G12Spec<FORM>::ROCMFP2) return dot_rocmfp2_tail(bp, xp);
    return dot_int4_tail<G12Spec<FORM>::Q4_0>(bp, xp);
}

template <u32 RN, u32 FORM, bool ACT>
TESSERA_FN void gemv_rows_body(const float* xr, const u8* w, u64 w_row0, u32 base, u32 cnt, u32 ng,
                               const float* other, float* y_row, u32 mode, float a, float b) {
    using S = G12Spec<FORM>;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    alignas(16) __shared__ u32 sb[2][S::SB_WORDS];
    u32* dst = sb[warp];
    if (lane == 0u) dst[S::SB_WORDS - 4u] = 0u;
    float sum[RN] = {};
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        float4 xv[8];
        float xsum = load_x_tile<FORM>(xr, g, lane, xv);
        G12Tile cur = load_w_tile<FORM>(w + (w_row0 * ng + g) * S::BLK, lane);
        for (u32 off = 0u; off < cnt; off++) {
            store_w_tile<FORM>(dst, lane, cur);
            if (off + 1u < cnt) cur = load_w_tile<FORM>(w + ((w_row0 + off + 1u) * ng + g) * S::BLK, lane);
            sum[off] += dot_w_tile<FORM>(dst, lane, xv, xsum);
        }
    }
    if (g + lane < ng) {
        const float* xp = xr + ((g + lane) << 5u);
        for (u32 off = 0u; off < cnt; off++) sum[off] += dot_w_tail<FORM>(w + ((w_row0 + off) * ng + g + lane) * S::BLK, xp);
    }
#pragma unroll
    for (u32 off = 0u; off < RN; off++) if (off < cnt) {
        float v = wave_sum(sum[off]);
        if (lane == 0u) y_row[base + off] = ACT ? dl_gemv_act(v, mode, a, b, other, base + off) : v;
    }
}
template <u32 RN, u32 FORM>
TESSERA_FN void gemv_row_run(const float* x, const u8* w, const float* other, float* y, u32 n,
                             u32 k, u32 mode, float a, float b) {
    u32 base = blockIdx.x * (2u * RN) + (threadIdx.x >> 5u) * RN;
    if (base >= n) return;
    u32 cnt = (n - base > RN) ? RN : (n - base);
    gemv_rows_body<RN, FORM, true>(x, w, u64(base), base, cnt, k >> 5u, other, y, mode, a, b);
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

template <u32 RN, u32 FORM>
TESSERA_FN void picked_row_run(const float* x, const u8* w, const u32* ids, float* y, u32 rows,
                               u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    u32 row = blockIdx.y, base = blockIdx.x * (2u * RN) + (threadIdx.x >> 5u) * RN;
    if (row >= rows || base >= n) return;
    u32 cnt = (n - base > RN) ? RN : (n - base), raw_id = ids[row];
    float* y_row = y + u64(row) * n;
    if (raw_id < first || (raw_id - first) >= count) {
        if ((threadIdx.x & 31u) == 0u) for (u32 o = 0u; o < cnt; o++) y_row[base + o] = 0.0f;
        return;
    }
    u64 w0 = u64(raw_id - first) * u64(stride) + u64(offset) + u64(base);
    gemv_rows_body<RN, FORM, false>(x + u64(row / repeat) * u64(k), w, w0, base, cnt, k >> 5u,
                                    nullptr, y_row, 0u, 0.0f, 0.0f);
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

#define ROCM_G12_PICK_DEF(NAME, FORM) extern "C" __global__ ROCM_G12_BOUNDS(ROCM_G12_ROW_THREADS) void NAME(const float* x, const u8* w, const u32* ids, float* y, u32 rows, u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) { picked_row_run<2u, FORM>(x, w, ids, y, rows, n, k, count, stride, offset, repeat, first); }

ROCM_G12_FORM_DEF(rocm_g12_int4, 0u)
ROCM_G12_FORM_DEF(rocm_g12_q40, 1u)
ROCM_G12_FORM_DEF(rocm_g12_mxfp8, 2u)
ROCM_G12_FORM_DEF(rocm_g12_q80, 3u)
ROCM_G12_FORM_DEF(rocm_g12_rocmfp4, 4u)
ROCM_G12_FORM_DEF(rocm_g12_rocmfp4_fast, 5u)
ROCM_G12_FORM_DEF(rocm_g12_rocmfp2, 6u)
ROCM_G12_PICK_DEF(rocm_pick_rocmfp4, 4u)
ROCM_G12_PICK_DEF(rocm_pick_rocmfp4_fast, 5u)
ROCM_G12_PICK_DEF(rocm_pick_rocmfp2, 6u)

#undef ROCM_G12_PICK_DEF
#undef ROCM_G12_FORM_DEF
#undef ROCM_G12_ROW_DEF

#endif
