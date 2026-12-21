// Narrow MXFP8 decode GEMV, one block per output row.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"
#ifndef MN_WARPS
#define MN_WARPS 8u
#endif
#ifndef MN_BLK
#define MN_BLK 2u
#endif
#ifndef MN_LOAD
#define MN_LOAD 0u
#endif
#ifndef MN_UNROLL
#define MN_UNROLL 8u
#endif
#ifndef MN_EPI
#define MN_EPI 0u
#endif
#ifndef MN_MID_BF16
#define MN_MID_BF16 0u
#endif
#ifndef MM_WARPS
#define MM_WARPS 8u
#endif
#ifndef MM_BLK
#define MM_BLK 2u
#endif
#ifndef MM_UNROLL
#define MM_UNROLL 4u
#endif
namespace mn {
using namespace tessera;
TESSERA_FN uint4 ld4(const void* p, u64 pol) {
#if MN_LOAD == 1
    (void)pol; return lu_ld_cs4(p);
#elif MN_LOAD == 2
    return lu_ld_evict4(p, pol);
#else
    (void)pol; return lu_ld_nc4(p);
#endif
}
#if defined(MN_PLANAR)
TESSERA_FN u32 ld1(const void* p, u64 pol) {
    u32 v;
#if MN_LOAD == 1
    (void)pol; asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#elif MN_LOAD == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
#else
    (void)pol; asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}
#endif
#if !defined(MN_K1024)
TESSERA_FN uint2 ld2(const void* p, u64 pol) {
#if MN_LOAD == 1
    (void)pol; uint2 v; asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
#elif MN_LOAD == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v; asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol)); return v;
#else
    (void)pol; return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}
TESSERA_FN void load_tail512(u32* s, const u8* p, bool a16, u32 lane, u64 pol) {
    *reinterpret_cast<uint4*>(s + (lane << 2u)) = ld4(p + (lane << 4u), pol);
    if (lane < (a16 ? 1u : 2u)) *reinterpret_cast<uint4*>(s + 128u + (lane << 2u)) = ld4(p + 512u + (lane << 4u), pol);
}
TESSERA_FN void load_tail256(u32* s, const u8* p, bool a16, u32 lane, u64 pol) {
    if (lane < (a16 ? 16u : 17u)) *reinterpret_cast<uint4*>(s + (lane << 2u)) = ld4(p + (lane << 4u), pol);
    if (a16 && lane == 0u) *reinterpret_cast<uint2*>(s + 64u) = ld2(p + 256u, pol);
}
#endif
struct RowPtr {
    const u8* w0_a; u32* sm_u32; u8* sm_u8; u32 tail_lanes; bool align16;
    TESSERA_FN RowPtr(const u8* w, u32* sm, u32 row, u32 k) {
        u64 off = u64(row) * u64(k >> 5u) * 33ull;
#if defined(MN_K1024)
        align16 = true; w0_a = w + off; sm_u32 = sm; tail_lanes = 2u;
#else
        align16 = (off & 15ull) == 0ull; w0_a = w + (align16 ? off : (off - 8ull));
        sm_u32 = align16 ? sm : (sm + 2u); tail_lanes = align16 ? 2u : 3u;
#endif
        sm_u8 = reinterpret_cast<u8*>(sm_u32);
    }
    TESSERA_FN void load_chunk(u32* sm, u32 ch, u32 lane, u64 pol) const {
        const u8* p = w0_a + u64(ch) * 1056ull;
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) = ld4(p + (lane << 4u), pol);
        *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) = ld4(p + 512u + (lane << 4u), pol);
        if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm + 256u + (lane << 2u)) = ld4(p + 1024u + (lane << 4u), pol);
    }
};
TESSERA_FN u32 unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2u, sh = (byte_off & 3u) << 3u, out;
    if (sh == 0u) return s[w];
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}
TESSERA_FN float r_bf16(float v) { return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u); }
TESSERA_FN float mxfp8_dot4(float acc, u32 eb, u32 qw, float4 xv) {
    float sc = lu_e8m0(eb);
    float2 w0 = mma::w8x2_to_f32x2(qw), w1 = mma::w8x2_to_f32x2(qw >> 16u);
    float d = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, w1.y * xv.w)));
    if (!isfinite(d) && eb != 0xFFu) {
        float p = 0x1.0p-12f;
        d = fmaf(w0.x * p, xv.x, fmaf(w0.y * p, xv.y, fmaf(w1.x * p, xv.z, (w1.y * p) * xv.w)));
        if (eb <= 242u) sc = lu_e8m0(eb + 12u); else d *= 4096.0f;
    }
    return fmaf(sc, d, acc);
}
TESSERA_FN float mxfp8_dot(float acc, const u32* sm_u32, const u8* sm_u8, float4 xv, u32 step, u32 lane) {
    u32 b_off = ((step << 2u) + (lane >> 3u)) * 33u;
    return mxfp8_dot4(acc, sm_u8[b_off], unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2u)), xv);
}
#if defined(MN_PLANAR)
struct Planar {
    const u8* cp; const u8* sp;
    TESSERA_FN Planar(const u8* w, u32 row, u32 k, u32 lane)
        : cp(w + 128u + u64(row) * u64(k) + (lane << 2u)),
          sp(w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w)) + u64(row) * u64(k >> 5u) + (lane >> 3u)) {}
    template <u32 S> TESSERA_FN void load(u32 k_off, u64 pol, u32 q[S], u32 e[S]) const {
#pragma unroll
        for (u32 s = 0u; s < S; s++) {
            q[s] = ld1(cp + u64(k_off) + (s << 7u), pol);
            e[s] = __ldg(sp + u64(k_off >> 5u) + (s << 2u));
        }
    }
};
#endif
template <u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN float dot_sm(float acc, const RowPtr& rp, const float* x_f, u32 lane) {
#pragma unroll UNROLL
    for (u32 s = 0u; s < STEPS; s++) acc = mxfp8_dot(acc, rp.sm_u32, rp.sm_u8, *reinterpret_cast<const float4*>(x_f + (s << 7u) + (lane << 2u)), s, lane);
    return acc;
}
template <u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN float dot_g(float acc, const RowPtr& rp, const mma::x_t* x, u32 xb, u32 lane) {
#pragma unroll UNROLL
    for (u32 s = 0u; s < STEPS; s++) acc = mxfp8_dot(acc, rp.sm_u32, rp.sm_u8, mma::load_x4(x + xb + (s << 7u) + (lane << 2u)), s, lane);
    return acc;
}
template <u32 WARPS>
TESSERA_FN void stage_x(u32* x_h, const mma::x_t* x, u32 base, u32 count = 256u) {
    constexpr u32 THREADS = WARPS * 32u;
    for (u32 t = threadIdx.x; t < count; t += THREADS) *reinterpret_cast<float4*>(x_h + (t << 2u)) = mma::load_x4(x + base + (t << 2u));
    if constexpr (THREADS > 32u) prim::block_sync(); else __syncwarp();
}
template <u32 WARPS>
TESSERA_FN void multi_run(const mma::x_t* x, const u8* w, mma::y_t* out, u32 row, u32 n, u32 k) {
    __shared__ __align__(16) u32 x_h[1024];
    u32 lane = threadIdx.x & 31u, chunks = k >> 10u;
    bool live = row < n;
    u64 pol = (MN_LOAD == 2u) ? lu_evict_pol() : 0ull;
    float acc = 0.0f;
    const float* x_f = reinterpret_cast<const float*>(x_h);
#if defined(MN_PLANAR)
    Planar pw(w, row, k, lane);
    u32 q[8], e[8];
    if (live && chunks > 0u) pw.load<8u>(0u, pol, q, e);
    for (u32 ch = 0u; ch < chunks; ch++) {
        stage_x<WARPS>(x_h, x, ch << 10u);
        if (live) {
            u32 cq[8], ce[8];
#pragma unroll
            for (u32 s = 0u; s < 8u; s++) cq[s] = q[s], ce[s] = e[s];
            if (ch + 1u < chunks) pw.load<8u>((ch + 1u) << 10u, pol, q, e);
#pragma unroll MM_UNROLL
            for (u32 s = 0u; s < 8u; s++) acc = mxfp8_dot4(acc, ce[s], cq[s], *reinterpret_cast<const float4*>(x_f + (s << 7u) + (lane << 2u)));
        }
        if constexpr (WARPS > 1u) prim::block_sync();
    }
#if !defined(MN_K1024)
    if ((k & 512u) != 0u) {
        stage_x<WARPS>(x_h, x, chunks << 10u, 128u);
        if (live) {
            u32 tq[4], te[4];
            pw.load<4u>(chunks << 10u, pol, tq, te);
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) acc = mxfp8_dot4(acc, te[s], tq[s], *reinterpret_cast<const float4*>(x_f + (s << 7u) + (lane << 2u)));
        }
        if constexpr (WARPS > 1u) {
            if ((k & 256u) != 0u) prim::block_sync();
        }
    }
    if ((k & 256u) != 0u) {
        u32 off = (chunks << 10u) + (k & 512u);
        stage_x<WARPS>(x_h, x, off, 64u);
        if (live) {
            u32 tq[2], te[2];
            pw.load<2u>(off, pol, tq, te);
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) acc = mxfp8_dot4(acc, te[s], tq[s], *reinterpret_cast<const float4*>(x_f + (s << 7u) + (lane << 2u)));
        }
    }
#endif
#else
    __shared__ __align__(16) u32 sm_buf[WARPS][268];
    u32 warp = threadIdx.x >> 5u, *sm_u32 = sm_buf[warp];
    RowPtr rp(w, sm_u32, row, k);
    uint4 cur0, cur1, cur2;
    auto prefetch = [&](u32 ch) {
        const u8* p = rp.w0_a + u64(ch) * 1056ull;
        cur0 = ld4(p + (lane << 4u), pol); cur1 = ld4(p + 512u + (lane << 4u), pol); if (lane < rp.tail_lanes) cur2 = ld4(p + 1024u + (lane << 4u), pol);
    };
    if (live && chunks > 0u) prefetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        stage_x<WARPS>(x_h, x, ch << 10u);
        if (live) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = cur0; *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = cur1;
            if (lane < rp.tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2u)) = cur2;
            __syncwarp(); if (ch + 1u < chunks) prefetch(ch + 1u);
            acc = dot_sm<8u, MM_UNROLL>(acc, rp, x_f, lane);
        }
        if constexpr (WARPS > 1u) prim::block_sync();
    }
#if !defined(MN_K1024)
    if ((k & 512u) != 0u) {
        stage_x<WARPS>(x_h, x, chunks << 10u, 128u);
        if (live) {
            load_tail512(sm_u32, rp.w0_a + u64(chunks) * 1056ull, rp.align16, lane, pol);
            __syncwarp();
            acc = dot_sm<4u>(acc, rp, x_f, lane);
        }
        if constexpr (WARPS > 1u) {
            if ((k & 256u) != 0u) prim::block_sync();
        }
    }
    if ((k & 256u) != 0u) {
        stage_x<WARPS>(x_h, x, (chunks << 10u) + (k & 512u), 64u);
        if (live) {
            load_tail256(sm_u32, rp.w0_a + u64(chunks) * 1056ull + ((k & 512u) ? 528ull : 0ull), rp.align16, lane, pol);
            __syncwarp();
            acc = dot_sm<2u>(acc, rp, x_f, lane);
        }
    }
#endif
#endif
    if (live) { float s = lu_warp_sum(acc); if (lane == 0u) mma::store_y(out, row, s); }
}
}  // namespace mn
using namespace tessera;
namespace mn {
TESSERA_FN float narrow_row_dot(u32* sm_u32, const mma::x_t* x, const u8* w, u32 row, u32 k, u32 warp, u32 lane) {
    u32 chunks = k >> 10u;
    u64 pol = (MN_LOAD == 2u) ? lu_evict_pol() : 0ull;
    float acc = 0.0f;
#if defined(MN_PLANAR)
    (void)sm_u32;
    Planar pw(w, row, k, lane);
    for (u32 ch = warp; ch < chunks; ch += MN_WARPS) {
        u32 q[8], e[8];
        pw.load<8u>(ch << 10u, pol, q, e);
#pragma unroll MN_UNROLL
        for (u32 s = 0u; s < 8u; s++) acc = mxfp8_dot4(acc, e[s], q[s], mma::load_x4(x + (ch << 10u) + (s << 7u) + (lane << 2u)));
    }
#if !defined(MN_K1024)
    if ((k & 512u) != 0u && warp == (chunks % MN_WARPS)) {
        u32 tq[4], te[4];
        pw.load<4u>(chunks << 10u, pol, tq, te);
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) acc = mxfp8_dot4(acc, te[s], tq[s], mma::load_x4(x + (chunks << 10u) + (s << 7u) + (lane << 2u)));
    }
    if ((k & 256u) != 0u && warp == ((chunks + ((k >> 9u) & 1u)) % MN_WARPS)) {
        u32 tq[2], te[2], off = (chunks << 10u) + (k & 512u);
        pw.load<2u>(off, pol, tq, te);
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) acc = mxfp8_dot4(acc, te[s], tq[s], mma::load_x4(x + off + (s << 7u) + (lane << 2u)));
    }
#endif
#else
    RowPtr rp(w, sm_u32, row, k);
    for (u32 ch = warp; ch < chunks; ch += MN_WARPS) {
        if (ch >= MN_WARPS) __syncwarp();
        rp.load_chunk(sm_u32, ch, lane, pol);
        __syncwarp();
        acc = dot_g<8u, MN_UNROLL>(acc, rp, x, ch << 10u, lane);
    }
#if !defined(MN_K1024)
    if ((k & 512u) != 0u && warp == (chunks % MN_WARPS)) {
        __syncwarp();
        load_tail512(sm_u32, rp.w0_a + u64(chunks) * 1056ull, rp.align16, lane, pol);
        __syncwarp();
        acc = dot_g<4u>(acc, rp, x, chunks << 10u, lane);
    }
    if ((k & 256u) != 0u && warp == ((chunks + ((k >> 9u) & 1u)) % MN_WARPS)) {
        __syncwarp();
        load_tail256(sm_u32, rp.w0_a + u64(chunks) * 1056ull + ((k & 512u) ? 528ull : 0ull), rp.align16, lane, pol);
        __syncwarp();
        acc = dot_g<2u>(acc, rp, x, (chunks << 10u) + (k & 512u), lane);
    }
#endif
#endif
    return lu_warp_sum(acc);
}
TESSERA_FN float bf16_row_dot(const mma::x_t* x, const u16* w, u32 row, u32 k, u32 warp, u32 lane) {
    u32 steps = k >> 8u;
    const u16* wr = w + u64(row) * u64(k);
    float acc = 0.0f;
    for (u32 st = warp; st < steps; st += MN_WARPS) {
        u32 idx = (st << 8u) + (lane << 3u);
        uint4 h = *reinterpret_cast<const uint4*>(wr + idx);
        float4 x0 = mma::load_x4(x + idx);
        float4 x1 = mma::load_x4(x + idx + 4u);
        acc = fmaf(__uint_as_float(h.x << 16u), x0.x,
              fmaf(__uint_as_float(h.x & 0xFFFF0000u), x0.y,
              fmaf(__uint_as_float(h.y << 16u), x0.z,
              fmaf(__uint_as_float(h.y & 0xFFFF0000u), x0.w, acc))));
        acc = fmaf(__uint_as_float(h.z << 16u), x1.x,
              fmaf(__uint_as_float(h.z & 0xFFFF0000u), x1.y,
              fmaf(__uint_as_float(h.w << 16u), x1.z,
              fmaf(__uint_as_float(h.w & 0xFFFF0000u), x1.w, acc))));
    }
    return lu_warp_sum(acc);
}
template <bool BF16>
TESSERA_FN void store_elem(void* p, u32 idx, float v) {
    if constexpr (BF16) reinterpret_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}
}  // namespace mn
#if defined(MN_PLANAR)
#define MN_NARROW_ENTRY tessera_mxfp8p_narrow
#define MN_MULTI2_ENTRY tessera_mxfp8p_multi2
#define MN_MULTI3_ENTRY tessera_mxfp8p_multi3
#else
#define MN_NARROW_ENTRY tessera_mxfp8_narrow
#define MN_MULTI2_ENTRY tessera_mxfp8_multi2
#define MN_MULTI3_ENTRY tessera_mxfp8_multi3
#endif
extern "C" __global__ __launch_bounds__(MN_WARPS * 32u, MN_BLK) void MN_NARROW_ENTRY(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 n, u32 k
#if MN_EPI != 0
    , float ep_a, float ep_b
#endif
) {
    TESSERA_PDL();
#if !defined(MN_PLANAR)
    __shared__ __align__(16) u32 sm_buf[MN_WARPS][268];
#endif
    __shared__ float part[MN_WARPS];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (row >= n) return;
#if defined(MN_PLANAR)
    float ws = mn::narrow_row_dot(nullptr, x, w, row, k, warp, lane);
#else
    float ws = mn::narrow_row_dot(sm_buf[warp], x, w, row, k, warp, lane);
#endif
    if (lane == 0u) part[warp] = ws;
    prim::block_sync();
    if (threadIdx.x != 0u) return;
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < MN_WARPS; wi++) s += part[wi];
#if MN_MID_BF16 & 1u
    s = mn::r_bf16(s);
#endif
#if MN_EPI != 0
    float v = ep_a * s;
#if MN_MID_BF16 & 2u
    v = mn::r_bf16(v);
#endif
#if MN_EPI == 1
    s = v / (1.0f + expf(-v));
#elif MN_EPI == 2
    s = 1.0f / (1.0f + expf(-v));
#if MN_MID_BF16 & 4u
    s = mn::r_bf16(s);
#endif
    s = ep_b * s;
#endif
#endif
    mma::store_y(out, row, s);
}
extern "C" __global__ __launch_bounds__(MM_WARPS * 32u, MM_BLK) void MN_MULTI2_ENTRY(
    const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1, u32 n0, u32 n1, u32 k) {
    TESSERA_PDL(); u32 row0 = blockIdx.x * MM_WARPS, warp = threadIdx.x >> 5u; bool a = row0 < n0;
    mn::multi_run<MM_WARPS>(x, a ? w0 : w1, a ? y0 : y1, (a ? row0 : row0 - n0) + warp, a ? n0 : n1, k);
}
extern "C" __global__ __launch_bounds__(MM_WARPS * 32u, MM_BLK) void MN_MULTI3_ENTRY(
    const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1, mma::y_t* y2, u32 n0, u32 n1, u32 n2, u32 k) {
    TESSERA_PDL(); u32 row0 = blockIdx.x * MM_WARPS, warp = threadIdx.x >> 5u; bool a = row0 < n0, b = !a && row0 < n0 + n1;
    mn::multi_run<MM_WARPS>(x, a ? w0 : (b ? w1 : w2), a ? y0 : (b ? y1 : y2), (a ? row0 : (b ? row0 - n0 : row0 - n0 - n1)) + warp, a ? n0 : (b ? n1 : n2), k);
}

#ifndef DN_BF16
#define DN_BF16 0
#endif
#ifndef INJ_BF16
#define INJ_BF16 0
#endif
extern "C" __global__ __launch_bounds__(MN_WARPS * 32u, MN_BLK) void tessera_mxfp8_hc_down_inject(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w_dn, const u16* __restrict__ w_inj,
    void* __restrict__ down_out, void* __restrict__ inj_out,
    u32 n_dn, u32 n_inj, u32 k, float s1_dn, float s1_inj, float s2_inj) {
    TESSERA_PDL(); __shared__ __align__(16) u32 sm_buf[MN_WARPS][268];
    __shared__ float part[MN_WARPS];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (row >= n_dn + n_inj) return;
    bool is_dn = row < n_dn;
    float ws = is_dn
        ? mn::narrow_row_dot(sm_buf[warp], x, w_dn, row, k, warp, lane)
        : mn::bf16_row_dot(x, w_inj, row - n_dn, k, warp, lane);
    if (lane == 0u) part[warp] = ws;
    prim::block_sync();
    if (threadIdx.x != 0u) return;
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < MN_WARPS; wi++) s += part[wi];
    if (is_dn) {
        float v = s1_dn * s;
        mn::store_elem<DN_BF16 != 0>(down_out, row, v / (1.0f + expf(-v)));
    } else {
        float y = s2_inj / (1.0f + expf(-(s1_inj * s)));
        mn::store_elem<INJ_BF16 != 0>(inj_out, row - n_dn, y);
    }
}
