// Multi-output ROCm Q8_0 decode GEMV sharing one activation matrix.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(Q8M_WAVES)
#define Q8M_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(Q8M_WAVES, 16)))
#else
#define Q8M_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

constexpr u32 Q8M_BLK = 34u;
constexpr u32 Q8M_SB_WORDS = 276u;

struct Q8Tile {
    uint4 v0;
    uint4 v1;
    uint4 v2;
};

struct Q8Slot {
    const u8* w;
    float* y;
    u32 local;
    u32 n;
    u32 mode;
    float a;
    float b;
};

TESSERA_FN float q8m_f16_f32(u16 bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

TESSERA_FN float4 q8m_unpack4(u32 w4) {
    return make_float4(float(static_cast<signed char>(w4)),
                       float(static_cast<signed char>(w4 >> 8u)),
                       float(static_cast<signed char>(w4 >> 16u)),
                       float(static_cast<signed char>(w4 >> 24u)));
}

TESSERA_FN uint4 q8m_ld16(const u8* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16u);
    return v;
}

TESSERA_FN Q8Tile q8m_load_tile(const u8* wp, u32 lane) {
    Q8Tile t;
    t.v0 = q8m_ld16(wp + lane * 16u);
    t.v1 = q8m_ld16(wp + (lane + 32u) * 16u);
    t.v2 = (lane < 4u) ? q8m_ld16(wp + (lane + 64u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
    return t;
}

TESSERA_FN void q8m_store_tile(u32* dst, u32 lane, const Q8Tile& t) {
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[lane] = t.v0;
    dst4[lane + 32u] = t.v1;
    if (lane < 4u) dst4[lane + 64u] = t.v2;
}

TESSERA_FN float q8m_act(float v, u32 mode, float a, float b) {
    if (mode == 1u) {
        float x = v * a;
        return x / (1.0f + expf(-x));
    }
    if (mode == 2u) return b / (1.0f + expf(-(v * a)));
    if (mode == 3u) return tanhf(v * a);
    return v;
}

TESSERA_FN Q8Slot q8m_pick(
    u32 col, u32 count, const u8* w0, const u8* w1, const u8* w2, const u8* w3, const u8* w4,
    const u8* w5, float* y0, float* y1, float* y2, float* y3, float* y4, float* y5, u32 n0, u32 n1,
    u32 n2, u32 n3, u32 n4, u32 n5, u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, float a0,
    float a1, float a2, float a3, float a4, float a5, float b0, float b1, float b2, float b3,
    float b4, float b5) {
    if (col < n0 || count == 1u) return {w0, y0, col, n0, m0, a0, b0};
    col -= n0;
    if (col < n1 || count == 2u) return {w1, y1, col, n1, m1, a1, b1};
    col -= n1;
    if (col < n2 || count == 3u) return {w2, y2, col, n2, m2, a2, b2};
    col -= n2;
    if (col < n3 || count == 4u) return {w3, y3, col, n3, m3, a3, b3};
    col -= n3;
    if (col < n4 || count == 5u) return {w4, y4, col, n4, m4, a4, b4};
    col -= n4;
    return {w5, y5, col, n5, m5, a5, b5};
}

template <u32 M>
TESSERA_FN void q8m_fma4(u32 w4, const float* x, u32 kb, u32 k, float (&part)[M]) {
    float4 wv = q8m_unpack4(w4);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xv = *reinterpret_cast<const float4*>(x + u64(r) * k + kb);
        part[r] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, part[r]))));
    }
}

template <u32 M, bool USE_LDS = false>
TESSERA_FN void q8m_dot_staged(
    const u32* dst, u32 lane, const float* x, const float4 (&xv0)[8],
    const float4 (&sx)[USE_LDS ? M : 1u][8][33], u32 g, u32 k, float (&sum)[M]) {
    asm volatile("" ::: "memory");
    u32 byte0 = lane * Q8M_BLK;
    u32 raw = dst[byte0 >> 2u] >> ((byte0 & 3u) << 3u);
    float sc = q8m_f16_f32(static_cast<u16>(raw));
    u32 byte1 = byte0 + 2u, d0 = byte1 >> 2u, drem = byte1 & 3u;
    u32 cur = dst[d0];
    float part[M] = {};
    u32 kb = (g + lane) << 5u;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        u32 nxt = dst[d0 + q + 1u];
        u32 w4 = __builtin_amdgcn_alignbyte(nxt, cur, drem);
        cur = nxt;
        if constexpr (USE_LDS) {
            float4 wv = q8m_unpack4(w4);
#pragma unroll
            for (u32 r = 0u; r < M; r++) {
                float4 xv = sx[r][q][lane];
                part[r] = fmaf(wv.x, xv.x,
                               fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, part[r]))));
            }
        } else if constexpr (M == 1u) {
            float4 wv = q8m_unpack4(w4);
            part[0] = fmaf(wv.x, xv0[q].x,
                           fmaf(wv.y, xv0[q].y,
                                fmaf(wv.z, xv0[q].z, fmaf(wv.w, xv0[q].w, part[0]))));
        } else {
            q8m_fma4<M>(w4, x, kb + q * 4u, k, part);
        }
    }
#pragma unroll
    for (u32 r = 0u; r < M; r++) sum[r] = fmaf(sc, part[r], sum[r]);
}

template <u32 M>
TESSERA_FN void q8m_dot_tail(const u8* bp, const float* x, u32 kb, u32 k, float (&sum)[M]) {
    u16 sb;
    __builtin_memcpy(&sb, bp, 2u);
    float sc = q8m_f16_f32(sb), part[M] = {};
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        u32 w4;
        __builtin_memcpy(&w4, bp + 2u + q * 4u, 4u);
        q8m_fma4<M>(w4, x, kb + q * 4u, k, part);
    }
#pragma unroll
    for (u32 r = 0u; r < M; r++) sum[r] = fmaf(sc, part[r], sum[r]);
}

template <u32 RN, u32 M>
TESSERA_FN void q8m_wide_run(
    const float* x, u32 count, u32 total_n, u32 k, const u8* w0, const u8* w1, const u8* w2,
    const u8* w3, const u8* w4, const u8* w5, float* y0, float* y1, float* y2, float* y3,
    float* y4, float* y5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 m0, u32 m1, u32 m2,
    u32 m3, u32 m4, u32 m5, float a0, float a1, float a2, float a3, float a4, float a5, float b0,
    float b1, float b2, float b3, float b4, float b5) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 base = (blockIdx.x * 2u + warp) * RN;
    if (base >= total_n) return;
    u32 cnt = (total_n - base > RN) ? RN : (total_n - base);
    u32 ng = k >> 5u;
    alignas(16) __shared__ u32 sb[2][Q8M_SB_WORDS];
    u32* dst = sb[warp];
    if (lane == 0u) dst[Q8M_SB_WORDS - 4u] = 0u;
    const u8* wr[RN];
#pragma unroll
    for (u32 off = 0u; off < RN; off++) {
        u32 c = (off < cnt) ? (base + off) : 0u;
        Q8Slot sl = q8m_pick(c, count, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5, n0, n1, n2,
                             n3, n4, n5, m0, m1, m2, m3, m4, m5, a0, a1, a2, a3, a4, a5, b0, b1, b2,
                             b3, b4, b5);
        wr[off] = sl.w + u64(sl.local) * ng * Q8M_BLK;
    }
    float sum[RN][M] = {};
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        float4 xv0[8];
        if constexpr (M == 1u) {
            const float* xp = x + ((g + lane) << 5u);
#pragma unroll
            for (u32 q = 0u; q < 8u; q++) xv0[q] = *reinterpret_cast<const float4*>(xp + q * 4u);
        }
        Q8Tile cur = q8m_load_tile(wr[0] + u64(g) * Q8M_BLK, lane);
#pragma unroll
        for (u32 off = 0u; off < RN; off++) {
            if (off < cnt) {
                q8m_store_tile(dst, lane, cur);
                if (off + 1u < cnt) cur = q8m_load_tile(wr[off + 1u] + u64(g) * Q8M_BLK, lane);
                q8m_dot_staged<M, false>(
                    dst, lane, x, xv0, *reinterpret_cast<const float4 (*)[1][8][33]>(dst), g, k,
                    sum[off]);
            }
        }
    }
    if (g + lane < ng) {
        u32 kb = (g + lane) << 5u;
#pragma unroll
        for (u32 off = 0u; off < RN; off++) {
            if (off < cnt) q8m_dot_tail<M>(wr[off] + u64(g + lane) * Q8M_BLK, x, kb, k, sum[off]);
        }
    }
#pragma unroll
    for (u32 off = 0u; off < RN; off++) {
        if (off < cnt) {
            Q8Slot sl = q8m_pick(base + off, count, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5,
                                 n0, n1, n2, n3, n4, n5, m0, m1, m2, m3, m4, m5, a0, a1, a2, a3,
                                 a4, a5, b0, b1, b2, b3, b4, b5);
#pragma unroll
            for (u32 r = 0u; r < M; r++) {
                float v = prim::wave_sum_f32(sum[off][r]);
                if (lane == 0u) {
                    sl.y[u64(r) * sl.n + sl.local] = q8m_act(v, sl.mode, sl.a, sl.b);
                }
            }
        }
    }
}

template <u32 M>
TESSERA_FN void q8m_narrow_run(
    const float* x, u32 count, u32 total_n, u32 k, const u8* w0, const u8* w1, const u8* w2,
    const u8* w3, const u8* w4, const u8* w5, float* y0, float* y1, float* y2, float* y3,
    float* y4, float* y5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 m0, u32 m1, u32 m2,
    u32 m3, u32 m4, u32 m5, float a0, float a1, float a2, float a3, float a4, float a5, float b0,
    float b1, float b2, float b3, float b4, float b5) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, ng = k >> 5u;
    alignas(16) __shared__ u32 sb[4][Q8M_SB_WORDS];
    u32* dst = sb[warp];
    if (lane == 0u) dst[Q8M_SB_WORDS - 4u] = 0u;
    if constexpr (M == 1u) {
        if (blockIdx.x >= total_n) return;
        __shared__ float sm[4];
        Q8Slot sl = q8m_pick(blockIdx.x, count, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5,
                             n0, n1, n2, n3, n4, n5, m0, m1, m2, m3, m4, m5, a0, a1, a2, a3, a4,
                             a5, b0, b1, b2, b3, b4, b5);
        const u8* wr = sl.w + u64(sl.local) * ng * Q8M_BLK;
        float sum[1] = {};
        u32 g0 = warp * 32u;
        if (g0 + 32u <= ng) {
            Q8Tile cur = q8m_load_tile(wr + u64(g0) * Q8M_BLK, lane);
            for (u32 g = g0; g + 32u <= ng; g += 128u) {
                float4 xv0[8];
                const float* xp = x + ((g + lane) << 5u);
#pragma unroll
                for (u32 q = 0u; q < 8u; q++) xv0[q] = *reinterpret_cast<const float4*>(xp + q * 4u);
                q8m_store_tile(dst, lane, cur);
                if (g + 160u <= ng) cur = q8m_load_tile(wr + u64(g + 128u) * Q8M_BLK, lane);
                q8m_dot_staged<1u, false>(
                    dst, lane, x, xv0, *reinterpret_cast<const float4 (*)[1][8][33]>(dst), g, k,
                    sum);
            }
        }
        u32 g_tail = ng & ~31u;
        if (warp == 0u && g_tail + lane < ng) {
            q8m_dot_tail<1u>(wr + u64(g_tail + lane) * Q8M_BLK, x, (g_tail + lane) << 5u, k, sum);
        }
        float v = prim::wave_sum_f32(sum[0]);
        if (lane == 0u) sm[warp] = v;
        prim::block_sync();
        if (warp == 0u && lane == 0u) {
            float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
            sl.y[sl.local] = q8m_act(tot, sl.mode, sl.a, sl.b);
        }
        return;
    }
    alignas(16) __shared__ float4 sx[M][8][33];
    u32 col = blockIdx.x * 4u + warp;
    bool live = (col < total_n);
    Q8Slot sl = q8m_pick(live ? col : 0u, count, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5,
                         n0, n1, n2, n3, n4, n5, m0, m1, m2, m3, m4, m5, a0, a1, a2, a3, a4, a5,
                         b0, b1, b2, b3, b4, b5);
    const u8* wr = sl.w + u64(sl.local) * ng * Q8M_BLK;
    float sum[M] = {};
    u32 blk0 = tid >> 3u, q0 = tid & 7u;
    Q8Tile cur;
    if (live && 32u <= ng) cur = q8m_load_tile(wr, lane);
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        u32 kbase = g << 5u;
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            const float* xp = x + u64(r) * k + kbase;
            sx[r][q0][blk0] = *reinterpret_cast<const float4*>(xp + tid * 4u);
            sx[r][q0][blk0 + 16u] = *reinterpret_cast<const float4*>(xp + (tid + 128u) * 4u);
        }
        if (live) q8m_store_tile(dst, lane, cur);
        prim::lds_barrier();
        if (live) {
            if (g + 64u <= ng) cur = q8m_load_tile(wr + u64(g + 32u) * Q8M_BLK, lane);
            float4 dummy[8];
            q8m_dot_staged<M, true>(dst, lane, x, dummy, sx, g, k, sum);
        }
        if (g + 64u <= ng) prim::lds_barrier();
    }
    if (live && g + lane < ng) {
        q8m_dot_tail<M>(wr + u64(g + lane) * Q8M_BLK, x, (g + lane) << 5u, k, sum);
    }
    if (live) {
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float v = prim::wave_sum_f32(sum[r]);
            if (lane == 0u) sl.y[u64(r) * sl.n + sl.local] = q8m_act(v, sl.mode, sl.a, sl.b);
        }
    }
}

}  // namespace

#define Q8M_ARGS                                                                                  \
    const float* x, u32 count, u32 total_n, u32 k, const u8* w0, const u8* w1, const u8* w2,      \
        const u8* w3, const u8* w4, const u8* w5, float* y0, float* y1, float* y2, float* y3,     \
        float* y4, float* y5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 m0, u32 m1,     \
        u32 m2, u32 m3, u32 m4, u32 m5, float a0, float a1, float a2, float a3, float a4,         \
        float a5, float b0, float b1, float b2, float b3, float b4, float b5

#define Q8M_PASS                                                                                  \
    x, count, total_n, k, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5, n0, n1, n2, n3, n4, n5, \
        m0, m1, m2, m3, m4, m5, a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5

#define Q8M_PAIR(M, RN)                                                                           \
    extern "C" __global__ Q8M_BOUNDS(64) void rocm_q8m_wide_m##M(Q8M_ARGS) {                      \
        q8m_wide_run<RN, M##u>(Q8M_PASS);                                                         \
    }                                                                                             \
    extern "C" __global__ Q8M_BOUNDS(128) void rocm_q8m_narrow_m##M(Q8M_ARGS) {                   \
        q8m_narrow_run<M##u>(Q8M_PASS);                                                           \
    }

Q8M_PAIR(1, 2u)
Q8M_PAIR(2, 1u)
Q8M_PAIR(3, 1u)
Q8M_PAIR(4, 1u)

#undef Q8M_PAIR
#undef Q8M_PASS
#undef Q8M_ARGS
#undef Q8M_BOUNDS

#endif  // defined(TESSERA_HIP)
