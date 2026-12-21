// Zero-smem 128B-aligned Planar-SoA MXINT8 GEMV kernels (M = 1..4).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include "linear_util.cuh"
#ifndef SOA_EVICT
#define SOA_EVICT 1
#endif
#ifndef SOA_EARLY
#define SOA_EARLY 0
#endif
#ifndef SOA_WIDE_WARPS
#define SOA_WIDE_WARPS 4
#endif
#define SOA_WIDE_THREADS (SOA_WIDE_WARPS * 32)
#define SOA_NAR4_THREADS 128
#ifndef SOA_WIDE_BLK
#define SOA_WIDE_BLK 10
#endif
#ifndef SOA_NAR4_BLK
#define SOA_NAR4_BLK 10
#endif
#if defined(X_BF16)
#define SOA_WIDE_MN_BLK SOA_WIDE_BLK
#define SOA_NAR4_MN_BLK SOA_NAR4_BLK
#else
#define SOA_WIDE_MN_BLK ((SOA_WIDE_BLK) > 6 ? 6 : (SOA_WIDE_BLK))
#define SOA_NAR4_MN_BLK ((SOA_NAR4_BLK) > 6 ? 6 : (SOA_NAR4_BLK))
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
struct SoaStream {
    u64 pol;
    TESSERA_FN SoaStream() : pol(0ull) {
#if SOA_EVICT == 1
        pol = lu_evict_pol();
#endif
    }
    TESSERA_FN uint4 load4(const void* ptr) const {
#if SOA_EVICT == 2
        return lu_ld_cs4(ptr);
#elif SOA_EVICT == 1
        return lu_ld_evict4(ptr, pol);
#else
        return lu_ld_nc4(ptr);
#endif
    }
};
TESSERA_FN float2 soa_scale2(float2 v, float sc) { return make_float2(v.x * sc, v.y * sc); }
template <u32 M>
TESSERA_FN void soa_accum4(float acc[M], u32 q4, float sc, const mma::x_t* __restrict__ x, u64 col, u32 k) {
    float2 w0 = soa_scale2(mma::w8x2_to_f32x2(q4), sc), w1 = soa_scale2(mma::w8x2_to_f32x2(q4 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
#if defined(X_BF16)
        uint2 xh = __ldg(reinterpret_cast<const uint2*>(x + u64(r) * u64(k) + col));
        acc[r] = fmaf(w0.x, __uint_as_float(xh.x << 16u), acc[r]); acc[r] = fmaf(w0.y, __uint_as_float(xh.x & 0xFFFF0000u), acc[r]);
        acc[r] = fmaf(w1.x, __uint_as_float(xh.y << 16u), acc[r]); acc[r] = fmaf(w1.y, __uint_as_float(xh.y & 0xFFFF0000u), acc[r]);
#else
        float4 xf = __ldg(reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col));
        acc[r] = fmaf(w0.x, xf.x, acc[r]); acc[r] = fmaf(w0.y, xf.y, acc[r]);
        acc[r] = fmaf(w1.x, xf.z, acc[r]); acc[r] = fmaf(w1.y, xf.w, acc[r]);
#endif
    }
}
template <u32 M>
TESSERA_FN void soa_accum16(float acc[M], uint4 qv, u32 eb, const mma::x_t* __restrict__ x, u64 col, u32 k) {
    float sc = lu_e8m0(eb);
    soa_accum4<M>(acc, qv.x, sc, x, col, k); soa_accum4<M>(acc, qv.y, sc, x, col + 4ull, k);
    soa_accum4<M>(acc, qv.z, sc, x, col + 8ull, k); soa_accum4<M>(acc, qv.w, sc, x, col + 12ull, k);
}
TESSERA_FN float soa_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row, u32 n) {
#if defined(SOA_PLAIN)
    (void)mode; (void)other; (void)r; (void)row; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(SOA_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(row)) : (epi::per_col(c) ? mma::load_o(other, u64(row)) : 0.0f);
#if defined(SOA_ACT_BF16)
    if (c == EPI_SILU_MUL) return __uint_as_float(u32(mma::f32_to_bf16(epi::silu(v))) << 16u) * o;
#endif
    return epi::apply(v, c, o);
#endif
}
TESSERA_FN float soa_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
TESSERA_FN bool soa_need_replay(float s, float m) { return !isfinite(s) || fabsf(s) < m * 0x1p-10f; }
// Cold-path Neumaier f64 replay on non-finite or cancelled row sums.
TESSERA_FN float soa_row_f64(const mma::x_t* __restrict__ x, const u8* __restrict__ q_row, const u8* __restrict__ s_row, u32 r, u32 k) {
    const mma::x_t* xr = x + u64(r) * u64(k); double sum = 0.0, comp = 0.0;
#pragma unroll 1
    for (u32 c = 0u; c < k; c += 32u) {
        double sc = double(lu_e8m0(u32(__ldg(s_row + (c >> 5u)))));
#pragma unroll 1
        for (u32 j = 0u; j < 32u; j++) {
            double w = double(static_cast<signed char>(__ldg(q_row + c + j))) * sc;
#if defined(X_BF16)
            double xv = double(__uint_as_float(u32(__ldg(reinterpret_cast<const u16*>(xr + c + j))) << 16u));
#else
            double xv = double(__ldg(xr + c + j));
#endif
            double term = w * xv, t = sum + term;
            if (isfinite(t)) comp += (fabs(sum) >= fabs(term)) ? ((sum - t) + term) : ((term - t) + sum);
            sum = t;
        }
    }
    return float(sum + comp);
}
TESSERA_FN void soa_row_ptrs(const u8* __restrict__ w, u32 row, u32 k, const u8*& q_row, const u8*& s_row) {
#if !SOA_EARLY
    TESSERA_PDL();
#endif
    q_row = w + *reinterpret_cast<const u64*>(w + 16u) + u64(row) * u64(k);
    s_row = w + *reinterpret_cast<const u64*>(w + 24u) + u64(row) * u64(k >> 5u);
}
// Zero-smem planar row accumulator with 128B coalesced bursts.
template <u32 M, u32 STRIDE>
TESSERA_FN void soa_row_accum(float acc[M], const mma::x_t* __restrict__ x, const u8* __restrict__ q_row, const u8* __restrict__ s_row, u32 k, u32 start_ch, u32 lane, bool do_tail) {
    u32 chunks = k >> 9u, cur_s = 0u, rem = k & 511u; SoaStream stream; uint4 cur_q;
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    auto prefetch = [&](u32 ch) { cur_q = stream.load4(q_row + (u64(ch) << 9u) + u64(lane << 4u)); cur_s = u32(__ldg(s_row + (u64(ch) << 4u) + u64(lane >> 1u))); };
    if (start_ch < chunks) prefetch(start_ch);
#if SOA_EARLY
    TESSERA_PDL();
#endif
#pragma unroll 1
    for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
        uint4 qv = cur_q; u32 sb = cur_s; if (ch + STRIDE < chunks) prefetch(ch + STRIDE);
        soa_accum16<M>(acc, qv, sb, x, (u64(ch) << 9u) + u64(lane << 4u), k);
    }
    if (do_tail && rem != 0u && lane < (rem >> 4u)) { u64 b = u64(chunks) << 9u; soa_accum16<M>(acc, stream.load4(q_row + b + u64(lane << 4u)), u32(__ldg(s_row + (b >> 5u) + u64(lane >> 1u))), x, b + u64(lane << 4u), k); }
}
template <u32 M>
TESSERA_FN void soa_wide_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, row = blockIdx.x * SOA_WIDE_WARPS + warp, bad = 0u;
    if (row >= n) return;
    const u8 *q_row, *s_row; soa_row_ptrs(w, row, k, q_row, s_row); float acc[M]; soa_row_accum<M, 1u>(acc, x, q_row, s_row, k, 0u, lane, true);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float s = lu_warp_sum(acc[r]), m = soa_warp_max(fabsf(acc[r]));
        if (lane == 0u) { if (soa_need_replay(s, m)) bad |= 1u << r; else mma::store_y(out, u64(r) * u64(n) + u64(row), soa_epi(s, mode, other, r, row, n)); }
    }
    if (lane == 0u && bad != 0u) {
#pragma unroll 1
        for (u32 r = 0u; r < M; r++) if (bad & (1u << r)) mma::store_y(out, u64(r) * u64(n) + u64(row), soa_epi(soa_row_f64(x, q_row, s_row, r, k), mode, other, r, row, n));
    }
}
template <u32 M>
TESSERA_FN void soa_nar4_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) {
    __shared__ float part[M][4]; u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (row >= n) return;
    const u8 *q_row, *s_row; soa_row_ptrs(w, row, k, q_row, s_row); float acc[M]; soa_row_accum<M, 4u>(acc, x, q_row, s_row, k, warp, lane, warp == 0u);
#pragma unroll
    for (u32 r = 0u; r < M; r++) { float ws = lu_warp_sum(acc[r]), wm = soa_warp_max(fabsf(acc[r])); if (lane == 0u) part[r][warp] = soa_need_replay(ws, wm) ? __int_as_float(0x7fc00000) : ws; }
    prim::block_sync();
    if (threadIdx.x >= M) return;
    u32 r = threadIdx.x; float s = (part[r][0] + part[r][1]) + (part[r][2] + part[r][3]);
    float m = fmaxf(fmaxf(fabsf(part[r][0]), fabsf(part[r][1])), fmaxf(fabsf(part[r][2]), fabsf(part[r][3])));
    if (soa_need_replay(s, m)) s = soa_row_f64(x, q_row, s_row, r, k);
    mma::store_y(out, u64(r) * u64(n) + u64(row), soa_epi(s, mode, other, r, row, n));
}
}  // namespace
#define SOA_WIDE_DEF(NAME, M, BLK) extern "C" __global__ __launch_bounds__(SOA_WIDE_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { soa_wide_run<M>(x, w, other, out, n, k, mode); }
#define SOA_NAR4_DEF(NAME, M) extern "C" __global__ __launch_bounds__(SOA_NAR4_THREADS, SOA_NAR4_MN_BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { soa_nar4_run<M>(x, w, other, out, n, k, mode); }
SOA_WIDE_DEF(cuda_mxint8_soa_wide_m1, 1u, SOA_WIDE_BLK)
SOA_WIDE_DEF(cuda_mxint8_soa_wide_m2, 2u, SOA_WIDE_MN_BLK)
SOA_WIDE_DEF(cuda_mxint8_soa_wide_m3, 3u, SOA_WIDE_MN_BLK)
SOA_WIDE_DEF(cuda_mxint8_soa_wide_m4, 4u, SOA_WIDE_MN_BLK)
SOA_NAR4_DEF(cuda_mxint8_soa_nar4_m2, 2u)
SOA_NAR4_DEF(cuda_mxint8_soa_nar4_m3, 3u)
SOA_NAR4_DEF(cuda_mxint8_soa_nar4_m4, 4u)
#endif
