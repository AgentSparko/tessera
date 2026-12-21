// High-occupancy direct-FMA MXFP8 thin-decode kernels (M = 1..4).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include "linear_util.cuh"
#ifndef MXD_EVICT
#define MXD_EVICT 1
#endif
#ifndef MXD_EARLY
#define MXD_EARLY 0
#endif
#ifndef MXD_WIDE_WARPS
#define MXD_WIDE_WARPS 4
#endif
#define MXD_WIDE_THREADS (MXD_WIDE_WARPS * 32)
#ifndef MXD_WIDE_M1_BLK
#define MXD_WIDE_M1_BLK ((32 / MXD_WIDE_WARPS) > 16 ? 16 : (32 / MXD_WIDE_WARPS))
#endif
#ifndef MXD_WIDE_MN_BLK
#define MXD_WIDE_MN_BLK ((24 / MXD_WIDE_WARPS) > 16 ? 16 : (24 / MXD_WIDE_WARPS))
#endif
#define MXD_NAR4_THREADS 128
#ifndef MXD_NAR4_BLK
#define MXD_NAR4_BLK 8
#endif
#define MXD_NAR8_THREADS 256
#ifndef MXD_NAR8_BLK
#define MXD_NAR8_BLK 4
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
struct MxdStream {
    u64 pol;
    TESSERA_FN MxdStream() : pol(0ull) {
#if MXD_EVICT == 1
        pol = lu_evict_pol();
#endif
    }
    TESSERA_FN uint4 load4(const void* ptr) const {
#if MXD_EVICT == 2
        return lu_ld_cs4(ptr);
#elif MXD_EVICT == 1
        return lu_ld_evict4(ptr, pol);
#else
        return lu_ld_nc4(ptr);
#endif
    }
    TESSERA_FN uint2 load2(const void* ptr) const {
#if MXD_EVICT == 2
        uint2 v;
        asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
        return v;
#elif MXD_EVICT == 1 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
        return v;
#else
        return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
    }
};
TESSERA_FN uint2 mxd_ld_sm2(const u32* s, u32 w, u32 sh) {
    if (sh == 0u) return make_uint2(s[w], s[w + 1u]);
    u32 a = s[w], b = s[w + 1u], c = s[w + 2u], o0, o1;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o0) : "r"(a), "r"(b), "r"(sh));
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o1) : "r"(b), "r"(c), "r"(sh));
    return make_uint2(o0, o1);
}
TESSERA_FN float2 mxd_scale2(float2 v, float sc) { return make_float2(v.x * sc, v.y * sc); }
TESSERA_FN float mxd_fma4(float2 a, float2 b, u32 x0, u32 x1, float acc) {
    return fmaf(a.x, __uint_as_float(x0 << 16u), fmaf(a.y, __uint_as_float(x0 & 0xFFFF0000u),
                fmaf(b.x, __uint_as_float(x1 << 16u), fmaf(b.y, __uint_as_float(x1 & 0xFFFF0000u), acc))));
}
// 8 elements/lane from two packed words under one shared scale.
template <u32 M, bool LDG>
TESSERA_FN void mxd_accum8_pair(float acc[M], const mma::x_t* __restrict__ x, u64 col, u32 k, u32 w0, u32 w1, float sc) {
#if defined(X_BF16)
    (void)LDG;
    uint4 xh[M];
#pragma unroll
    for (u32 r = 0u; r < M; r++) xh[r] = __ldg(reinterpret_cast<const uint4*>(x + u64(r) * u64(k) + col));
    float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(w0), sc), wa1 = mxd_scale2(mma::w8x2_to_f32x2(w0 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = mxd_fma4(wa0, wa1, xh[r].x, xh[r].y, acc[r]);
    float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(w1), sc), wb1 = mxd_scale2(mma::w8x2_to_f32x2(w1 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = mxd_fma4(wb0, wb1, xh[r].z, xh[r].w, acc[r]);
#else
    float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(w0), sc), wa1 = mxd_scale2(mma::w8x2_to_f32x2(w0 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        const float4* pa = reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col);
        float4 xa = LDG ? __ldg(pa) : *pa;
        acc[r] = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, fmaf(wa1.y, xa.w, acc[r]))));
    }
    float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(w1), sc), wb1 = mxd_scale2(mma::w8x2_to_f32x2(w1 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        const float4* pb = reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u);
        float4 xb = LDG ? __ldg(pb) : *pb;
        acc[r] = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, fmaf(wb1.y, xb.w, acc[r]))));
    }
#endif
}
TESSERA_FN float mxd_fma4_asc(float2 a, float2 b, u32 x0, u32 x1, float acc) {
    return fmaf(b.y, __uint_as_float(x1 & 0xFFFF0000u), fmaf(b.x, __uint_as_float(x1 << 16u),
                fmaf(a.y, __uint_as_float(x0 & 0xFFFF0000u), fmaf(a.x, __uint_as_float(x0 << 16u), acc))));
}
// 8 elements/lane (256 elements per step).
template <u32 M, u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN void mxd_accum8(float acc[M], const u32* sm_u32, const u8* sm_u8, u32 mis, const mma::x_t* __restrict__ x, u64 k_off, u32 k, u32 lane, uint2 pq = make_uint2(0u, 0u), u32 pe = 0u) {
    u32 b_off0 = mis + (lane >> 2) * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3);
    u32 w0_idx = q_off0 >> 2, sh = (q_off0 & 3u) << 3;
    u64 col0 = k_off + u64(lane << 3);
#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
#if defined(MXD_PLANAR)
        (void)sm_u32; (void)sm_u8; (void)w0_idx; (void)sh;
        float sc = lu_e8m0(pe);
        uint2 qw = pq;
#else
        (void)pq; (void)pe;
        u32 eb = sm_u8[b_off0 + step * 264u];
        float sc = lu_e8m0(eb);
        uint2 qw = mxd_ld_sm2(sm_u32, w0_idx + step * 66u, sh);
#endif
        u64 col = col0 + u64(step << 8);
        mxd_accum8_pair<M, false>(acc, x, col, k, qw.x, qw.y, sc);
    }
}
#if !defined(MXD_NO_T256)
// Tail for non-512-multiple K (k % 32 == 0, k % 512 != 0).
template <u32 M>
TESSERA_FN void mxd_tail_k32(float acc[M], const mma::x_t* __restrict__ x, const u8* __restrict__ w, u32 row, u32 k, u32 lane) {
    u32 k_base = k & ~511u;
    u32 rem_groups = (k & 511u) >> 5u;
    u64 row_off = u64(row) * (u64(k >> 5u) * 33ull);
    u32 grp_in_step = lane >> 2u;
    u32 oct = lane & 3u;
#pragma unroll 1
    for (u32 gb = 0u; gb < rem_groups; gb += 8u) {
        u32 g = gb + grp_in_step;
        if (g >= rem_groups) continue;
        const u8* bp = w + row_off + u64((k_base >> 5u) + g) * 33ull;
        float sc = lu_e8m0(__ldg(bp));
        const u8* qp = bp + 1u + (oct << 3u);
        u32 q0 = u32(__ldg(qp)) | (u32(__ldg(qp + 1u)) << 8u)
               | (u32(__ldg(qp + 2u)) << 16u) | (u32(__ldg(qp + 3u)) << 24u);
        u32 q1 = u32(__ldg(qp + 4u)) | (u32(__ldg(qp + 5u)) << 8u)
               | (u32(__ldg(qp + 6u)) << 16u) | (u32(__ldg(qp + 7u)) << 24u);
        u64 col = u64(k_base) + u64(g << 5u) + u64(oct << 3u);
        float2 wa0 = mxd_scale2(mma::w8x2_to_f32x2(q0), sc);
        float2 wa1 = mxd_scale2(mma::w8x2_to_f32x2(q0 >> 16u), sc);
        float2 wb0 = mxd_scale2(mma::w8x2_to_f32x2(q1), sc);
        float2 wb1 = mxd_scale2(mma::w8x2_to_f32x2(q1 >> 16u), sc);
#if defined(X_BF16)
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            uint4 xh = __ldg(reinterpret_cast<const uint4*>(x + u64(r) * u64(k) + col));
            acc[r] = mxd_fma4_asc(wa0, wa1, xh.x, xh.y, acc[r]);
            acc[r] = mxd_fma4_asc(wb0, wb1, xh.z, xh.w, acc[r]);
        }
#else
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col);
            float4 xb = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u);
            acc[r] = fmaf(wa1.y, xa.w, fmaf(wa1.x, xa.z, fmaf(wa0.y, xa.y, fmaf(wa0.x, xa.x, acc[r]))));
            acc[r] = fmaf(wb1.y, xb.w, fmaf(wb1.x, xb.z, fmaf(wb0.y, xb.y, fmaf(wb0.x, xb.x, acc[r]))));
        }
#endif
    }

}
#endif
TESSERA_FN float mxd_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row, u32 n) {
#if defined(MXD_PLAIN)
    (void)mode; (void)other; (void)r; (void)row; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(MXD_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(row)) : (epi::per_col(c) ? mma::load_o(other, u64(row)) : 0.0f);
#if defined(MXD_ACT_BF16)
    if (c == EPI_SILU_MUL) {
        float a = __uint_as_float(u32(mma::f32_to_bf16(epi::silu(v))) << 16u);
        return a * o;
    }
#endif
    return epi::apply(v, c, o);
#endif
}
#if defined(MXD_PLANAR)
// 16 elements/lane (one 32-element MXFP8 scale block per lane pair).
template <u32 M>
TESSERA_FN void mxd_accum16_planar(float acc[M], const mma::x_t* __restrict__ x, u64 col, u32 k, uint4 q, u32 e) {
    float sc = lu_e8m0(e);
    mxd_accum8_pair<M, true>(acc, x, col, k, q.x, q.y, sc);
    mxd_accum8_pair<M, true>(acc, x, col + 8u, k, q.z, q.w, sc);
}
// Accumulates strided 512-elem chunks and optional 256-elem planar tail.
template <u32 M, u32 STRIDE, bool PREFETCH>
TESSERA_FN void mxd_row_accum(float acc[M], u32*, const mma::x_t* __restrict__ x, const u8* __restrict__ w, u32 row, u32 k, u32 start_ch, u32 lane, bool do_t256) {
    (void)PREFETCH;
    u32 chunks = k >> 9;
    const u8* cp4 = w + 128u + u64(row) * u64(k) + u64(lane << 4);
    const u8* sp4 = w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w)) + u64(row) * u64(k >> 5) + u64(lane >> 1);
    MxdStream stream;
    uint4 q0;
    u32 e0;
    auto load = [&](u32 ch) {
        q0 = stream.load4(cp4 + (u64(ch) << 9));
        e0 = __ldg(sp4 + (u64(ch) << 4));
    };
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    if (MXD_EARLY && start_ch < chunks) load(start_ch);
    TESSERA_PDL();
    if (!MXD_EARLY && start_ch < chunks) load(start_ch);
    for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
        uint4 c0 = q0;
        u32 s0 = e0;
        if (ch + STRIDE < chunks) load(ch + STRIDE);
        u64 col = (u64(ch) << 9) + u64(lane << 4);
        mxd_accum16_planar<M>(acc, x, col, k, c0, s0);
    }
#if !defined(MXD_NO_T256)
    if (do_t256 && (k & 256u) != 0u) {
        u64 col = u64(chunks) << 9;
        const u8* cp2 = w + 128u + u64(row) * u64(k) + (u64(chunks) << 9) + u64(lane << 3);
        const u8* sp2 = w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w)) + u64(row) * u64(k >> 5) + (u64(chunks) << 4) + u64(lane >> 2);
        uint2 tc = stream.load2(cp2);
        u32 ts = __ldg(sp2);
        mxd_accum8<M, 1u>(acc, nullptr, nullptr, 0u, x, col, k, lane, tc, ts);
    }
#else
    (void)do_t256;
#endif
}
#else
// Accumulates strided 512-elem chunks and optional K%32 tail.
template <u32 M, u32 STRIDE, bool PREFETCH>
TESSERA_FN void mxd_row_accum(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x, const u8* __restrict__ w, u32 row, u32 k, u32 start_ch, u32 lane, bool do_tail) {
    u32 chunks = k >> 9;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    u32 mis = static_cast<u32>(row_off & 15ull);
    const u8* w0_a = w + (row_off & ~15ull);
    u32 tail_lanes = (mis == 0u) ? 1u : 2u;
    const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
#if defined(X_BF16)
    constexpr u32 UNR = (M >= 3u && PREFETCH) ? 1u : 2u;
#else
    constexpr u32 UNR = 1u;
#endif
    MxdStream stream;
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    if constexpr (PREFETCH) {
        uint4 cur0, cur1;
        auto prefetch = [&](u32 ch) {
            const u8* p = w0_a + u64(ch) * 528ull; cur0 = stream.load4(p + (lane << 4));
            if (lane < tail_lanes) cur1 = stream.load4(p + 512u + (lane << 4));
        };
        if (MXD_EARLY && start_ch < chunks) prefetch(start_ch);
        TESSERA_PDL(); if (!MXD_EARLY && start_ch < chunks) prefetch(start_ch);
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
            __syncwarp(); if (ch + STRIDE < chunks) prefetch(ch + STRIDE);
            mxd_accum8<M, 2u, UNR>(acc, sm_u32, sm_u8, mis, x, u64(ch) << 9, k, lane); __syncwarp();
        }
    } else {
        TESSERA_PDL();
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            const u8* p = w0_a + u64(ch) * 528ull; *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = stream.load4(p + (lane << 4));
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = stream.load4(p + 512u + (lane << 4));
            __syncwarp(); mxd_accum8<M, 2u, UNR>(acc, sm_u32, sm_u8, mis, x, u64(ch) << 9, k, lane); __syncwarp();
        }
    }
#if !defined(MXD_NO_T256)
    if (do_tail && (k & 511u) != 0u) mxd_tail_k32<M>(acc, x, w, row, k, lane);
#else
    (void)do_tail;
#endif
}
#endif
// MXD_WIDE_WARPS-warp direct-L1 MXFP8 decode (zero K-loop block_sync).
template <u32 M>
TESSERA_FN void mxd_wide_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
#if !defined(MXD_PLANAR)
    __shared__ __align__(16) u32 sm_buf[MXD_WIDE_WARPS][136];
#endif
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * MXD_WIDE_WARPS + warp;
    if (row >= n) return;
    float acc[M];
#if defined(MXD_PLANAR)
    mxd_row_accum<M, 1u, true>(acc, nullptr, x, w, row, k, 0u, lane, true);
#else
    mxd_row_accum<M, 1u, true>(acc, sm_buf[warp], x, w, row, k, 0u, lane, true);
#endif
#pragma unroll
    for (u32 r = 0u; r < M; r++) { float s = lu_warp_sum(acc[r]); if (lane == 0u) mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n)); }
}
// 1-row/CTA, W_WARPS K-split MXFP8 narrow decode (zero global atomics).
template <u32 M, u32 W_WARPS>
TESSERA_FN void mxd_nar_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
#if !defined(MXD_PLANAR)
    __shared__ __align__(16) u32 sm_buf[W_WARPS][136];
#endif
    __shared__ float part[M][W_WARPS];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u; if (row >= n) return;
    float acc[M];
#if defined(MXD_PLANAR)
    mxd_row_accum<M, W_WARPS, (W_WARPS == 4u)>(acc, nullptr, x, w, row, k, warp, lane, warp == 0u);
#else
    mxd_row_accum<M, W_WARPS, (W_WARPS == 4u)>(acc, sm_buf[warp], x, w, row, k, warp, lane, warp == 0u);
#endif
#pragma unroll
    for (u32 r = 0u; r < M; r++) { float ws = lu_warp_sum(acc[r]); if (lane == 0u) part[r][warp] = ws; }
    prim::block_sync();
    if (threadIdx.x >= M) return;
    u32 r = threadIdx.x; float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < W_WARPS; wi++) s += part[r][wi];
    mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n));
}
template <u32 M, u32 C>
TESSERA_FN void mxd_wide_multi_run(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w0, const u8* __restrict__ w1,
    const u8* __restrict__ w2, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1,
    mma::y_t* __restrict__ y2, u32 n0, u32 n1, u32 n2, u32 k) {
#if !defined(MXD_PLANAR)
    __shared__ __align__(16) u32 sm_buf[MXD_WIDE_WARPS][136];
#endif
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, idx = blockIdx.x * MXD_WIDE_WARPS + warp;
    const u8* w = w0; mma::y_t* out = y0; u32 row = idx, n = n0;
    if (idx >= n0) {
        if constexpr (C == 3u) {
            if (idx >= n0 + n1) { w = w2; out = y2; row = idx - n0 - n1; n = n2; }
            else { w = w1; out = y1; row = idx - n0; n = n1; }
        } else {
            w = w1; out = y1; row = idx - n0; n = n1;
        }
    }
    if (row >= n) return;
    float acc[M];
#if defined(MXD_PLANAR)
    mxd_row_accum<M, 1u, true>(acc, nullptr, x, w, row, k, 0u, lane, true);
#else
    mxd_row_accum<M, 1u, true>(acc, sm_buf[warp], x, w, row, k, 0u, lane, true);
#endif
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float s = lu_warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(r) * u64(n) + u64(row), s);
    }
}
}  // namespace
#define MXD_WIDE_DEF(NAME, M, BLK) extern "C" __global__ __launch_bounds__(MXD_WIDE_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { mxd_wide_run<M>(x, w, other, out, n, k, mode); }
#define MXD_NAR_DEF(NAME, M, W, THREADS, BLK) extern "C" __global__ __launch_bounds__(THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { mxd_nar_run<M, W>(x, w, other, out, n, k, mode); }
#define MXD_MULTI_DEF(NAME, M, C) extern "C" __global__ __launch_bounds__(MXD_WIDE_THREADS, MXD_WIDE_MN_BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 n0, u32 n1, u32 n2, u32 k) { mxd_wide_multi_run<M, C>(x, w0, w1, w2, y0, y1, y2, n0, n1, n2, k); }
#define MXD_CAT2(a, b) a##b
#define MXD_CAT(a, b) MXD_CAT2(a, b)
#if defined(MXD_PLANAR)
#define MXD_NAME(s) MXD_CAT(cuda_mxfp8p_, s)
#else
#define MXD_NAME(s) MXD_CAT(cuda_mxfp8_, s)
#endif
MXD_WIDE_DEF(MXD_NAME(dec_wide_m1), 1u, MXD_WIDE_M1_BLK)
MXD_WIDE_DEF(MXD_NAME(dec_wide_m2), 2u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(MXD_NAME(dec_wide_m3), 3u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(MXD_NAME(dec_wide_m4), 4u, MXD_WIDE_MN_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar4_m2), 2u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar4_m3), 3u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar4_m4), 4u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar8_m2), 2u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar8_m3), 3u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(MXD_NAME(dec_nar8_m4), 4u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_MULTI_DEF(MXD_NAME(dec_m2_c2), 2u, 2u)
MXD_MULTI_DEF(MXD_NAME(dec_m3_c2), 3u, 2u)
MXD_MULTI_DEF(MXD_NAME(dec_m4_c2), 4u, 2u)
MXD_MULTI_DEF(MXD_NAME(dec_m2_c3), 2u, 3u)
MXD_MULTI_DEF(MXD_NAME(dec_m3_c3), 3u, 3u)
MXD_MULTI_DEF(MXD_NAME(dec_m4_c3), 4u, 3u)
#endif
