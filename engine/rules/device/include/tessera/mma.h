// Element loads, conversions, and warp MMA for matmul kernels.

#ifndef TESSERA_CAP_MMA
#error "import <tessera/1/mma>"
#endif

#ifndef TESSERA_MMA_H
#define TESSERA_MMA_H

namespace tessera {
namespace mma {

// Reads four floats from 16-byte aligned `p`.
TESSERA_FN void load4(const float* p, float v[4]) {
    float4 f = *reinterpret_cast<const float4*>(p);
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}

#if defined(TESSERA_CUDA)

// Native MX Tensor-Core paths take E4M3 weight codes only.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && !defined(W_I8)
#define TESSERA_MX_NATIVE 1
#endif

template <bool EVICT = false>
TESSERA_FN void ld_nc_v4(const u8* p, u32 dst[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT) {
        u64 pol;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                     : "l"(p), "l"(pol));
        return;
    }
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(p));
#else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(p));
#endif
}

TESSERA_FN u32 ld_nc_u32(const u8* p) {
    u32 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(p));
#else
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(p));
#endif
    return out;
}


TESSERA_FN float f16_to_f32(u32 h) {
    float out;
    u16 bits = static_cast<u16>(h);
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits));
    return out;
}

TESSERA_FN u16 f32_to_f16(float v) {
    u16 h;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h) : "f"(v));
    return h;
}

TESSERA_FN u32 f32x2_to_f16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 packed;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    u16 h0, h1;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h0) : "f"(lo));
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h1) : "f"(hi));
    return u32(h0) | (u32(h1) << 16u);
#endif
}

TESSERA_FN u32 e4m3x2_to_f16x2(u16 q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h;
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.rn.f16x2.e4m3x2 %0, tmp;}" : "=r"(h) : "h"(q));
    return h;
#else
    u32 p, h, out;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(p) : "r"(u32(q)));
    h = ((p << 8u) & 0x80008000u) | ((p << 7u) & 0x3F803F80u);
    u32 nan = ((p & 0x007F007Fu) + 0x00010001u) & 0x00800080u;
    h |= ((nan << 7u) - nan) << 1u;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(0x5C005C00u));
    return out;
#endif
}

TESSERA_FN float2 e4m3x2_to_f32x2(u32 packed) {
    u32 h = e4m3x2_to_f16x2(static_cast<u16>(packed));
    return make_float2(f16_to_f32(h & 0xFFFFu), f16_to_f32(h >> 16u));
}

TESSERA_FN float e4m3_to_f32(u32 byte) {
    return e4m3x2_to_f32x2(byte & 0xFFu).x;
}

// Two signed bytes as f16x2, exact for every byte.
TESSERA_FN u32 i8x2_to_f16x2(u16 q) {
    // 0x64XX is 1024 + XX: flipped bytes give 1152 + value.
    u32 h, out;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(h) : "r"(u32(q) ^ 0x8080u), "r"(0x64646464u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(0x64806480u));
    return out;
}

// Two weight codes as f16x2: E4M3, or `W_I8` bytes.
TESSERA_FN u32 w8x2_to_f16x2(u16 q) {
#if defined(W_I8)
    return i8x2_to_f16x2(q);
#else
    return e4m3x2_to_f16x2(q);
#endif
}

// Two weight codes as floats.
TESSERA_FN float2 w8x2_to_f32x2(u32 packed) {
#if defined(W_I8)
    u32 v = packed ^ 0x8080u;
    const float bias = 8388736.0f;
    return make_float2(__uint_as_float(0x4B000000u | (v & 0xFFu)) - bias,
                       __uint_as_float(0x4B000000u | ((v >> 8u) & 0xFFu)) - bias);
#else
    return e4m3x2_to_f32x2(packed);
#endif
}

// One weight code as a float.
TESSERA_FN float w8_to_f32(u32 byte) {
    return w8x2_to_f32x2(byte & 0xFFu).x;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define TESSERA_SM70_U1 _Pragma("unroll 1")
#else
#define TESSERA_SM70_U1 _Pragma("unroll")
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
TESSERA_FN u32 sm70_qp_r(u32 lane) { return (lane & 3u) | ((lane & 16u) >> 2u); }
TESSERA_FN u32 sm70_qp_id(u32 lane) { return (lane >> 2u) & 3u; }

TESSERA_FN void sm70_prep_b(const u32 b[2], u32 qb[2], u32 lane) {
    constexpr u32 FULL = 0xFFFFFFFFu;
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane);
    u32 src0 = (r << 2u) | ((qp & 1u) << 1u), src1 = src0 | 1u;
    bool hi = qp >= 2u;
    u32 b00 = __shfl_sync(FULL, b[0], src0), b10 = __shfl_sync(FULL, b[1], src0);
    u32 b01 = __shfl_sync(FULL, b[0], src1), b11 = __shfl_sync(FULL, b[1], src1);
    qb[0] = hi ? b10 : b00;
    qb[1] = hi ? b11 : b01;
}

TESSERA_FN void sm70_prep_a(const u32 a[4], u32 qa[4], u32 lane) {
    constexpr u32 FULL = 0xFFFFFFFFu;
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane);
    u32 src0 = (r << 2u) | ((qp & 1u) << 1u), src1 = src0 | 1u;
    bool hi = qp >= 2u;
    u32 a00 = __shfl_sync(FULL, a[0], src0), a20 = __shfl_sync(FULL, a[2], src0);
    u32 a01 = __shfl_sync(FULL, a[0], src1), a21 = __shfl_sync(FULL, a[2], src1);
    u32 a10 = __shfl_sync(FULL, a[1], src0), a30 = __shfl_sync(FULL, a[3], src0);
    u32 a11 = __shfl_sync(FULL, a[1], src1), a31 = __shfl_sync(FULL, a[3], src1);
    qa[0] = hi ? a20 : a00;
    qa[1] = hi ? a21 : a01;
    qa[2] = hi ? a30 : a10;
    qa[3] = hi ? a31 : a11;
}

TESSERA_FN void sm70_mma_qp(float d[8], u32 a0, u32 a1, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __noinline__ float2 sm70_red_val(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, u32 lane) {
    constexpr u32 FULL = 0xFFFFFFFFu;
    u32 qp = sm70_qp_id(lane), hi4 = qp & 1u, hi8 = qp >> 1u;
    u32 rg = lane >> 2u, cg = lane & 3u;
    u32 src_d = ((rg & 4u) << 2u) | ((rg & 2u) << 2u) | ((cg & 2u) << 1u) | ((cg & 1u) << 1u) | (rg & 1u);
    float p0 = (hi4 ? v4 : v0) + __shfl_xor_sync(FULL, hi4 ? v0 : v4, 4);
    float p1 = (hi4 ? v5 : v1) + __shfl_xor_sync(FULL, hi4 ? v1 : v5, 4);
    float p2 = (hi4 ? v6 : v2) + __shfl_xor_sync(FULL, hi4 ? v2 : v6, 4);
    float p3 = (hi4 ? v7 : v3) + __shfl_xor_sync(FULL, hi4 ? v3 : v7, 4);
    float q0 = (hi8 ? p2 : p0) + __shfl_xor_sync(FULL, hi8 ? p0 : p2, 8);
    float q1 = (hi8 ? p3 : p1) + __shfl_xor_sync(FULL, hi8 ? p1 : p3, 8);
    return make_float2(__shfl_sync(FULL, q0, src_d), __shfl_sync(FULL, q1, src_d));
}

TESSERA_FN void sm70_reduce_qp(const float v[8], float& o0, float& o1, u32 lane) {
    float2 r = sm70_red_val(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], lane);
    o0 = r.x; o1 = r.y;
}

// Deferred Volta quadpair accumulator for m16n8k16 chains.
struct Sm70Acc {
    float d0[8];
    float d1[8];
    TESSERA_FN void zero() {
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) { d0[i] = 0.0f; d1[i] = 0.0f; }
    }
    TESSERA_FN void mma_qp(const u32 qa[4], const u32 qb[2]) {
        sm70_mma_qp(d0, qa[0], qa[1], qb[0], qb[1]);
        sm70_mma_qp(d1, qa[2], qa[3], qb[0], qb[1]);
    }
    TESSERA_FN void flush_store(float acc[4], u32 lane) const {
        sm70_reduce_qp(d0, acc[0], acc[1], lane);
        sm70_reduce_qp(d1, acc[2], acc[3], lane);
    }
    TESSERA_FN void flush_add(float acc[4], u32 lane) const {
        float t[4];
        flush_store(t, lane);
        acc[0] += t[0]; acc[1] += t[1]; acc[2] += t[2]; acc[3] += t[3];
    }
};

template <u32 N>
TESSERA_FN void sm70_zero(Sm70Acc* a) {
#pragma unroll
    for (u32 i = 0u; i < N; i++) a[i].zero();
}

template <u32 N>
TESSERA_FN void sm70_flush(const Sm70Acc* a, float (*out)[4], u32 lane) {
#pragma unroll
    for (u32 i = 0u; i < N; i++) a[i].flush_store(out[i], lane);
}

// Reads Volta quadpair B fragment directly from trellis btab.
TESSERA_FN void sm70_btab_b(const u32* xb, u32 off, u32 lane, u32 qb[2]) {
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane);
    u32 src0 = (r << 2u) | ((qp & 1u) << 1u);
    const u32* base = (xb - (lane << 1u)) + off + (src0 << 1u) + (qp >> 1u);
    qb[0] = base[0];
    qb[1] = base[2];
}

// Loads unswizzled shared u16 A or B quadpair tile.
template <u32 S>
TESSERA_FN void sm70_ld_a(const u16 (*m)[S], u32 row, u32 kc, u32 qa[4]) {
    uint2 v0 = *reinterpret_cast<const uint2*>(&m[row][kc]);
    uint2 v1 = *reinterpret_cast<const uint2*>(&m[row + 8u][kc]);
    qa[0] = v0.x; qa[1] = v0.y; qa[2] = v1.x; qa[3] = v1.y;
}

template <u32 S>
TESSERA_FN void sm70_ld_b(const u16 (*m)[S], u32 row, u32 kc, u32 qb[2]) {
    uint2 v = *reinterpret_cast<const uint2*>(&m[row][kc]);
    qb[0] = v.x; qb[1] = v.y;
}

template <u32 KS>
TESSERA_FN uint2 sm70_swiz_ld(const u32 (*s)[KS], u32 r, u32 ch, u32 wo) {
    u32 sw = (ch ^ (KS == 32u ? (r & 7u) : ((r >> 1u) & 3u))) << 2u;
    return *reinterpret_cast<const uint2*>(&s[r][sw + wo]);
}

// Volta direct-load MMA stage for swizzled bf16 tiles.
template <u32 KS>
TESSERA_FN void sm70_swiz_a(const u32 (*s)[KS], u32 r, u32 ch, u32 wo, u32 qa[4]) {
    uint2 v0 = sm70_swiz_ld<KS>(s, r, ch, wo), v1 = sm70_swiz_ld<KS>(s, r + 8u, ch, wo);
    qa[0] = v0.x; qa[1] = v0.y; qa[2] = v1.x; qa[3] = v1.y;
}
template <u32 KS_N, u32 NI, u32 KS>
TESSERA_FN void sm70_swiz_mma(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, Sm70Acc acc[NI][4]) {
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane), wo = (qp & 1u) << 1u;
#pragma unroll
    for (u32 k = 0u; k < KS_N; k++) {
        u32 ch = (k << 1u) | (qp >> 1u), qb[4][2];
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            uint2 v = sm70_swiz_ld<KS>(sx, mb + (mi << 3u) + r, ch, wo);
            qb[mi][0] = v.x; qb[mi][1] = v.y;
        }
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 qa[4]; sm70_swiz_a<KS>(sw, nb + (ni << 4u) + r, ch, wo, qa);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) acc[ni][mi].mma_qp(qa, qb[mi]);
        }
    }
}
template <u32 KS_N, u32 KS>
TESSERA_FN void sm70_swiz_row(
    const u32 (*sx)[KS], const u32 qa[KS_N][4], u32 br, u32 qp, u32 wo, u32 lane, float acc[4]) {
    Sm70Acc t; t.zero();
#pragma unroll
    for (u32 k = 0u; k < KS_N; k++) {
        uint2 v = sm70_swiz_ld<KS>(sx, br, (k << 1u) | (qp >> 1u), wo);
        u32 qb[2] = {v.x, v.y}; t.mma_qp(qa[k], qb);
    }
    t.flush_add(acc, lane);
}
template <u32 KS_N, u32 NI, u32 KS>
TESSERA_FN void sm70_swiz_mma(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, float acc[NI][4][4]) {
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane), wo = (qp & 1u) << 1u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 ar = nb + (ni << 4u) + r, qa[KS_N][4];
#pragma unroll
        for (u32 k = 0u; k < KS_N; k++) sm70_swiz_a<KS>(sw, ar, (k << 1u) | (qp >> 1u), wo, qa[k]);
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) sm70_swiz_row<KS_N, KS>(sx, qa, mb + (mi << 3u) + r, qp, wo, lane, acc[ni][mi]);
    }
}

// Volta direct-load MMA step for grouped u16 tiles.
template <u32 MI, bool FUSED, u32 S>
TESSERA_FN void sm70_u16_mma(
    const u16 (*sa)[S], const u16 (*sb)[S], u32 wm, u32 wn, u32 lane,
    Sm70Acc* acc_q, float acc[MI][8][4]) {
    u32 r = sm70_qp_r(lane), qp = sm70_qp_id(lane), ar = (wm * MI << 4u) + r;
    auto b_row = [&](u32 ni) {
        return FUSED ? (((ni >> 2u) << 6u) + (wn << 5u) + ((ni & 3u) << 3u))
                     : ((wn << 6u) + (ni << 3u));
    };
    if constexpr (MI == 1u) {
        (void)acc;
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 kc = (ks << 4u) + (qp << 2u), qa[4];
            sm70_ld_a(sa, ar, kc, qa);
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ni++) {
                u32 qb[2];
                sm70_ld_b(sb, b_row(ni) + r, kc, qb);
                acc_q[ni].mma_qp(qa, qb);
            }
        }
    } else {
        (void)acc_q;
        u32 qa[2][2][4];
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 kc = (ks << 4u) + (qp << 2u);
            sm70_ld_a(sa, ar, kc, qa[ks][0]);
            sm70_ld_a(sa, ar + 16u, kc, qa[ks][1]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < 8u; ni++) {
            u32 br = b_row(ni) + r;
            Sm70Acc t0, t1;
            t0.zero(); t1.zero();
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 qb[2];
                sm70_ld_b(sb, br, (ks << 4u) + (qp << 2u), qb);
                t0.mma_qp(qa[ks][0], qb);
                t1.mma_qp(qa[ks][1], qb);
            }
            t0.flush_add(acc[0][ni], lane);
            t1.flush_add(acc[1][ni], lane);
        }
    }
}

// Volta direct-btab MMA step for trellis tiles.
template <u32 NT>
TESSERA_FN void sm70_btab_mma(
    const u32 fa[4], const u32* xb, u32 xts, u32 u_off, u32 lane, Sm70Acc* acc) {
    u32 qa[4];
    sm70_prep_a(fa, qa, lane);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 qb[2];
        sm70_btab_b(xb, ti * xts + u_off, lane, qb);
        acc[ti].mma_qp(qa, qb);
    }
}

static __device__ __noinline__ float4 sm70_mma_one(
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    u32 lane = threadIdx.x & 31u, qa[4] = {a0, a1, a2, a3}, qb[2] = {b0, b1};
    Sm70Acc acc; acc.zero(); acc.mma_qp(qa, qb);
    float r[4]; acc.flush_store(r, lane);
    return make_float4(r[0], r[1], r[2], r[3]);
}

template <u32 NT>
TESSERA_FN void sm70_btab_mma(
    const u32 fa[4], const u32* xb, u32 xts, u32 u_off, u32 lane, float (*acc)[4]) {
    u32 qa[4];
    sm70_prep_a(fa, qa, lane);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 qb[2];
        sm70_btab_b(xb, ti * xts + u_off, lane, qb);
        float4 r = sm70_mma_one(qa[0], qa[1], qa[2], qa[3], qb[0], qb[1]);
        acc[ti][0] += r.x; acc[ti][1] += r.y; acc[ti][2] += r.z; acc[ti][3] += r.w;
    }
}

// Volta m8n8k4 tensor-core implementation of m16n8k16 f16 MMA.
static __device__ __noinline__ float4 mma_m16n8k16_sm70(
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    u32 lane = threadIdx.x & 31u;
    u32 a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1}, qa[4], qb[2];
    sm70_prep_b(b, qb, lane);
    sm70_prep_a(a, qa, lane);
    return sm70_mma_one(qa[0], qa[1], qa[2], qa[3], qb[0], qb[1]);
}
#endif

// One m16n8k16 MMA with f32 sums and `TY` inputs.
#define TESSERA_MMA_16816(TY)                                                     \
    asm("mma.sync.aligned.m16n8k16.row.col.f32." TY "." TY ".f32 "               \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"                   \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])                          \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

TESSERA_FN void mma_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TESSERA_MMA_16816("f16");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    float4 r = mma_m16n8k16_sm70(a[0], a[1], a[2], a[3], b[0], b[1]);
    d[0] += r.x; d[1] += r.y; d[2] += r.z; d[3] += r.w;
#else
    (void)d; (void)a; (void)b;
#endif
}

// Clamped bf16x2 to f16x2 conversion for pre-Ampere MMA.
TESSERA_FN u32 bf16x2_to_f16x2(u32 b2) {
    return prim::to_fp16x2(__uint_as_float(b2 << 16u), __uint_as_float(b2 & 0xFFFF0000u));
}

TESSERA_FN uint4 bf16x8_to_f16x8(uint4 v) {
    return make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Double-buffered Volta K-loop overlapping global loads with HMMA.
template <u32 BN, bool X_BF>
TESSERA_FN void sm70_bf_tile(
    const void* x, const u16* w, u32 (*sw)[BN][32], u32 (*sx)[64][32],
    u32 n0, u32 r0, u32 m, u32 n, u32 k, u32 s0, u32 s1, u32 tr, u32 tc, u32 tsw,
    u32 m_base, u32 n_base, u32 lane, float acc[BN >> 6u][4][4]) {
    constexpr u32 NI = BN >> 6u, NW = BN >> 5u;
    bool w_ok[NW];
#pragma unroll
    for (u32 q = 0u; q < NW; q++) w_ok[q] = n0 + tr + (q << 5u) < n;
    bool x0 = r0 + tr < m, x1 = r0 + tr + 32u < m;
    Sm70Acc acc_q[NI][4];
    sm70_zero<NI * 4u>(&acc_q[0][0]);
    auto ld_w = [&](u32 si, uint4 wv[NW]) {
        u32 kk = (si << 6u) + (tc << 3u); bool kok = kk < k;
#pragma unroll
        for (u32 q = 0u; q < NW; q++) {
            u32 d[4] = {0u, 0u, 0u, 0u};
            if (w_ok[q] && kok) ld_nc_v4(reinterpret_cast<const u8*>(w + u64(n0 + tr + (q << 5u)) * k + kk), d);
            wv[q] = make_uint4(d[0], d[1], d[2], d[3]);
        }
    };
    auto st_w = [&](u32 st, const uint4 wv[NW]) {
#pragma unroll
        for (u32 q = 0u; q < NW; q++) {
#if defined(W_F16)
            *reinterpret_cast<uint4*>(&sw[st][tr + (q << 5u)][tsw]) = wv[q];
#else
            *reinterpret_cast<uint4*>(&sw[st][tr + (q << 5u)][tsw]) = bf16x8_to_f16x8(wv[q]);
#endif
        }
    };
    auto ld_x = [&](u32 si, float4 xv[4], uint4 xb[2]) {
        u32 kk = (si << 6u) + (tc << 3u); bool kok = kk < k;
        if constexpr (X_BF) {
            const u16* xp = static_cast<const u16*>(x);
            xb[0] = (x0 && kok) ? *reinterpret_cast<const uint4*>(xp + u64(r0 + tr) * k + kk) : make_uint4(0u, 0u, 0u, 0u);
            xb[1] = (x1 && kok) ? *reinterpret_cast<const uint4*>(xp + u64(r0 + tr + 32u) * k + kk) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            const float* xp = static_cast<const float*>(x);
            if (x0 && kok) { const float* p = xp + u64(r0 + tr) * k + kk; xv[0] = *reinterpret_cast<const float4*>(p); xv[1] = *reinterpret_cast<const float4*>(p + 4u); }
            else { xv[0] = xv[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
            if (x1 && kok) { const float* p = xp + u64(r0 + tr + 32u) * k + kk; xv[2] = *reinterpret_cast<const float4*>(p); xv[3] = *reinterpret_cast<const float4*>(p + 4u); }
            else { xv[2] = xv[3] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
    };
    auto st_x = [&](u32 st, const float4 xv[4], const uint4 xb[2]) {
        if constexpr (X_BF) {
            *reinterpret_cast<uint4*>(&sx[st][tr][tsw]) = bf16x8_to_f16x8(xb[0]);
            *reinterpret_cast<uint4*>(&sx[st][tr + 32u][tsw]) = bf16x8_to_f16x8(xb[1]);
        } else {
            *reinterpret_cast<uint4*>(&sx[st][tr][tsw]) = make_uint4(prim::to_fp16x2(xv[0].x, xv[0].y), prim::to_fp16x2(xv[0].z, xv[0].w), prim::to_fp16x2(xv[1].x, xv[1].y), prim::to_fp16x2(xv[1].z, xv[1].w));
            *reinterpret_cast<uint4*>(&sx[st][tr + 32u][tsw]) = make_uint4(prim::to_fp16x2(xv[2].x, xv[2].y), prim::to_fp16x2(xv[2].z, xv[2].w), prim::to_fp16x2(xv[3].x, xv[3].y), prim::to_fp16x2(xv[3].z, xv[3].w));
        }
    };
    if (s0 < s1) { uint4 wv[NW]; float4 xv[4]; uint4 xb[2]; ld_w(s0, wv); ld_x(s0, xv, xb); st_w(0u, wv); st_x(0u, xv, xb); prim::block_sync(); }
    for (u32 s = s0; s < s1; s++) {
        u32 st = (s - s0) & 1u, nxt = st ^ 1u; bool hn = s + 1u < s1;
        uint4 wv[NW]; float4 xv[4]; uint4 xb[2];
        if constexpr (BN == 128u) {
            if (hn) { ld_w(s + 1u, wv); ld_x(s + 1u, xv, xb); }
            sm70_swiz_mma<4u, NI, 32u>(sx[st], sw[st], m_base, n_base, lane, acc_q);
            if (hn) { st_w(nxt, wv); st_x(nxt, xv, xb); prim::block_sync(); }
        } else {
            if (hn) { ld_w(s + 1u, wv); st_w(nxt, wv); ld_x(s + 1u, xv, xb); st_x(nxt, xv, xb); }
            sm70_swiz_mma<4u, NI, 32u>(sx[st], sw[st], m_base, n_base, lane, acc_q);
            if (hn) prim::block_sync();
        }
    }
    sm70_flush<NI * 4u>(&acc_q[0][0], &acc[0][0], lane);
}
#endif

TESSERA_FN void mma_bf16_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TESSERA_MMA_16816("bf16");
#else
    u32 fa[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]),
                 bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    u32 fb[2] = {bf16x2_to_f16x2(b[0]), bf16x2_to_f16x2(b[1])};
    mma_m16n8k16(d, fa, fb);
#endif
}

// Staged m16n8k16 MMA: BF16 on sm_80+, FP16 on sm_70/sm_75.
TESSERA_FN void mma_staged_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TESSERA_MMA_16816("bf16");
#else
    mma_m16n8k16(d, a, b);
#endif
}
#undef TESSERA_MMA_16816

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
template <u32 N, bool TRANS>
TESSERA_FN void ldmatrix_sw(u32 d[N], u32 s) {
    u32 lane = threadIdx.x & 31u, g = lane >> 2u;
#pragma unroll
    for (u32 i = 0u; i < N; i++) {
        u32 base = i << 3u;
        if constexpr (TRANS) {
            u32 c2 = (lane & 3u) << 1u, off = g << 1u;
            u32 p0 = __shfl_sync(0xFFFFFFFFu, s, base + c2) + off;
            u32 p1 = __shfl_sync(0xFFFFFFFFu, s, base + c2 + 1u) + off;
            u16 lo, hi;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(p0));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(p1));
            d[i] = u32(lo) | (u32(hi) << 16u);
        } else {
            u32 addr = __shfl_sync(0xFFFFFFFFu, s, base + g) + ((lane & 3u) << 2u);
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[i]) : "r"(addr));
        }
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define TESSERA_LDM_X2(SFX, d, s) \
    asm volatile("ldmatrix.sync.aligned.m8n8.x2" SFX ".shared.b16 {%0,%1}, [%2];" \
                 : "=r"((d)[0]), "=r"((d)[1]) : "r"(s))
#define TESSERA_LDM_X4(SFX, d, s) \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4" SFX ".shared.b16 {%0,%1,%2,%3}, [%4];" \
                 : "=r"((d)[0]), "=r"((d)[1]), "=r"((d)[2]), "=r"((d)[3]) : "r"(s))
#endif

template <u32 N, bool TRANS>
TESSERA_FN void ldmatrix_n(u32 d[N], const void* smem) {
    u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (N == 2u && !TRANS) { TESSERA_LDM_X2("", d, s); }
    else if constexpr (N == 4u && !TRANS) { TESSERA_LDM_X4("", d, s); }
    else if constexpr (N == 2u && TRANS) { TESSERA_LDM_X2(".trans", d, s); }
    else { TESSERA_LDM_X4(".trans", d, s); }
#else
    ldmatrix_sw<N, TRANS>(d, s);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#undef TESSERA_LDM_X2
#undef TESSERA_LDM_X4
#endif

TESSERA_FN void ldmatrix_x2(u32 d[2], const void* smem) { ldmatrix_n<2u, false>(d, smem); }
TESSERA_FN void ldmatrix_x4(u32 d[4], const void* smem) { ldmatrix_n<4u, false>(d, smem); }
TESSERA_FN void ldmatrix_x2_trans(u32 d[2], const void* smem) { ldmatrix_n<2u, true>(d, smem); }
TESSERA_FN void ldmatrix_x4_trans(u32 d[4], const void* smem) { ldmatrix_n<4u, true>(d, smem); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TESSERA_FN u32 mx_scale(float amax, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (amax == 0.0f) e = 0;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    inv = __uint_as_float(u32(127 - e) << 23u);
    return u32(e + 127);
}

TESSERA_FN u16 f2_e4m3x2(float a, float b) {
    u16 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t;}"
        : "=h"(r)
        : "f"(a), "f"(b));
    return r;
}

// The largest magnitude's bits. NaN sorts above infinity.
TESSERA_FN u32 umax4(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}

TESSERA_FN u32 e4m3x4(float4 v, float inv) {
    return u32(f2_e4m3x2(v.x * inv, v.y * inv)) | (u32(f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}

// Scale bytes from lanes 0, `STEP`, 2x and 3x down.
template <u32 STEP> TESSERA_FN u32 pack_sc4(u32 e) {
    return (e & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, e, STEP) & 0xFFu) << 8u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 2u * STEP) & 0xFFu) << 16u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 3u * STEP) & 0xFFu) << 24u);
}

// Eight E4M3 codes. Four lanes share one group scale.
TESSERA_FN uint2 mx8_quant8(float4 a, float4 b, u32& e) {
    u32 m = max(umax4(a), umax4(b));
    m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1u));
    m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2u));
    float inv = 1.0f;
    e = m > 0x7F800000u ? 0xFFu : mx_scale(__uint_as_float(m), inv);
    return make_uint2(e4m3x4(a, inv), e4m3x4(b, inv));
}

// Block-scaled m16n8k32 MMA: E4M3 A, `BT` B, UE8M0 scales.
#define TESSERA_MMA_MX(BT)                                                                          \
    const u16 z = 0u;                                                                               \
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3." BT \
        ".f32.ue8m0 "                                                                               \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};" \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])                                            \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),                         \
          "r"(sa), "h"(bid_a), "h"(z), "r"(sb), "h"(bid_b), "h"(z))

TESSERA_FN void mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid_a = 0u, u16 bid_b = 0u) {
    TESSERA_MMA_MX("e4m3");
}

// Spreads four packed E2M1 nibbles into bits 5..2 per byte.
TESSERA_FN u32 e2m1x4_b8(u32 q) {
    u32 p = __byte_perm(q, 0u, 0x4140u);
    return ((p << 2u) & 0x003C003Cu) | ((p << 6u) & 0x3C003C00u);
}

TESSERA_FN void mma_mx8_mx4(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid_a = 0u, u16 bid_b = 0u) {
    TESSERA_MMA_MX("e2m1");
}
#undef TESSERA_MMA_MX
#endif

#elif defined(TESSERA_HIP)

template <bool EVICT = false>
TESSERA_FN void ld_nc_v4(const u8* p, u32 dst[4]) {
    uint4 v = *reinterpret_cast<const uint4*>(p);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

TESSERA_FN float f16_to_f32(u32 h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<u16>(h)));
}

TESSERA_FN u16 f32_to_f16(float v) {
    return __builtin_bit_cast(u16, static_cast<_Float16>(v));
}

TESSERA_FN u32 f32x2_to_f16x2(float lo, float hi) {
    return u32(f32_to_f16(lo)) | (u32(f32_to_f16(hi)) << 16u);
}

#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

TESSERA_FN u16 f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u16 out;
    asm("{.reg .b16 tmp; cvt.rn.bf16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v));
    return out;
#else
    return prim::to_bf16(v);
#endif
}

#if defined(X_BF16) || defined(X_F16)
using x_t = u16;
#else
using x_t = float;
#endif
#if defined(Y_BF16) || defined(Y_F16)
using y_t = u16;
#else
using y_t = float;
#endif
#if defined(O_BF16) || defined(O_F16)
using o_t = u16;
#else
using o_t = float;
#endif

// Reads one element as float.
TESSERA_FN float load_e(const float* p, u64 idx) { return p[idx]; }
TESSERA_FN float load_e(const u16* p, u64 idx) { return __uint_as_float(u32(p[idx]) << 16u); }

// Reads two elements as float2.
TESSERA_FN float2 load_e2(const float* p) { return *reinterpret_cast<const float2*>(p); }
TESSERA_FN float2 load_e2(const u16* p) {
    u32 h = *reinterpret_cast<const u32*>(p);
    return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xFFFF0000u));
}

// Reads four elements as float4.
TESSERA_FN float4 load_e4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN float4 load_e4(const u16* p) {
    uint2 h = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
}

template <typename E>
TESSERA_FN void load_e4(const E* p, float v[4]) {
    float4 f = load_e4(p);
    v[0] = f.x;
    v[1] = f.y;
    v[2] = f.z;
    v[3] = f.w;
}

TESSERA_FN u32 f32x2_to_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return prim::to_bf16x2(lo, hi);
#endif
}

// Stores one, two, or four output elements.
TESSERA_FN void store_e(float* p, u64 idx, float v) { p[idx] = v; }
TESSERA_FN void store_e(u16* p, u64 idx, float v) { p[idx] = f32_to_bf16(v); }
TESSERA_FN void store_e2(float* p, float v0, float v1) {
    *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
}
TESSERA_FN void store_e2(u16* p, float v0, float v1) {
    *reinterpret_cast<u32*>(p) = f32x2_to_bf16x2(v0, v1);
}
TESSERA_FN void store_e4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
TESSERA_FN void store_e4(u16* p, float4 v) {
    *reinterpret_cast<uint2*>(p) =
        make_uint2(f32x2_to_bf16x2(v.x, v.y), f32x2_to_bf16x2(v.z, v.w));
}

TESSERA_FN float2 load_f16_2(const u16* p) { u32 h = *reinterpret_cast<const u32*>(p); return make_float2(f16_to_f32(h & 0xFFFFu), f16_to_f32(h >> 16u)); }
TESSERA_FN float4 load_f16_4(const u16* p) { uint2 h = *reinterpret_cast<const uint2*>(p); return make_float4(f16_to_f32(h.x & 0xFFFFu), f16_to_f32(h.x >> 16u), f16_to_f32(h.y & 0xFFFFu), f16_to_f32(h.y >> 16u)); }
#if defined(X_F16)
TESSERA_FN float2 load_x2(const x_t* p) { return load_f16_2(p); }
TESSERA_FN float4 load_x4(const x_t* p) { return load_f16_4(p); }
#else
TESSERA_FN float2 load_x2(const x_t* p) { return load_e2(p); }
TESSERA_FN float4 load_x4(const x_t* p) { return load_e4(p); }
#endif
TESSERA_FN void load_x4(const x_t* p, float v[4]) { float4 f = load_x4(p); v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w; }
#if defined(O_F16)
TESSERA_FN float load_o(const o_t* p, u64 idx) { return f16_to_f32(p[idx]); }
TESSERA_FN float2 load_o2(const o_t* p) { return load_f16_2(p); }
TESSERA_FN void load_o4(const o_t* p, float v[4]) { float4 f = load_f16_4(p); v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w; }
#else
TESSERA_FN float load_o(const o_t* p, u64 idx) { return load_e(p, idx); }
TESSERA_FN float2 load_o2(const o_t* p) { return load_e2(p); }
TESSERA_FN void load_o4(const o_t* p, float v[4]) { load_e4(p, v); }
#endif
#if defined(Y_F16)
TESSERA_FN void store_y(y_t* p, u64 idx, float v) { p[idx] = f32_to_f16(v); }
TESSERA_FN void store_y2(y_t* p, float v0, float v1) { *reinterpret_cast<u32*>(p) = f32x2_to_f16x2(v0, v1); }
TESSERA_FN void store_y4(y_t* p, float4 v) { *reinterpret_cast<uint2*>(p) = make_uint2(f32x2_to_f16x2(v.x, v.y), f32x2_to_f16x2(v.z, v.w)); }
#else
TESSERA_FN void store_y(y_t* p, u64 idx, float v) { store_e(p, idx, v); }
TESSERA_FN void store_y2(y_t* p, float v0, float v1) { store_e2(p, v0, v1); }
TESSERA_FN void store_y4(y_t* p, float4 v) { store_e4(p, v); }
#endif

#if defined(TESSERA_CUDA)
TESSERA_FN float wht_shfl4(float x, u32 t) {
    float s1 = (t & 1u) ? -1.0f : 1.0f, s2 = (t & 2u) ? -1.0f : 1.0f;
    x = __shfl_xor_sync(0xFFFFFFFFu, x, 1u) + s1 * x;
    return __shfl_xor_sync(0xFFFFFFFFu, x, 2u) + s2 * x;
}

template <u32 STEP, u32 N, u32 P>
TESSERA_FN void wht_pass(float v[N][P]) {
#pragma unroll
    for (u32 i = 0u; i < N; i += (STEP << 1u)) {
#pragma unroll
        for (u32 j = 0u; j < STEP; j++) {
#pragma unroll
            for (u32 p = 0u; p < P; p++) {
                float a = v[i + j][p], b = v[i + j + STEP][p];
                v[i + j][p] = a + b;
                v[i + j + STEP][p] = a - b;
            }
        }
    }
}

template <u32 N, u32 P>
TESSERA_FN void wht_radix(float v[N][P], float sc) {
    static_assert(N <= 16u && (N & (N - 1u)) == 0u, "wht_radix requires power-of-two N <= 16");
    if constexpr (N >= 2u) wht_pass<1u, N, P>(v);
    if constexpr (N >= 4u) wht_pass<2u, N, P>(v);
    if constexpr (N >= 8u) wht_pass<4u, N, P>(v);
    if constexpr (N >= 16u) wht_pass<8u, N, P>(v);
#pragma unroll
    for (u32 u = 0u; u < N; u++) {
#pragma unroll
        for (u32 p = 0u; p < P; p++) v[u][p] *= sc;
    }
}

template <u32 N>
TESSERA_FN void wht_p2(float v[N][2], u32 t, float sc) {
#pragma unroll
    for (u32 u = 0u; u < N; u++) {
        float a = v[u][0], b = v[u][1];
        v[u][0] = wht_shfl4(a + b, t);
        v[u][1] = wht_shfl4(a - b, t);
    }
    wht_radix<N, 2u>(v, sc);
}

template <u32 N>
TESSERA_FN void wht_p4(float v[N][4], u32 t, float sc) {
#pragma unroll
    for (u32 u = 0u; u < N; u++) {
        float a0 = v[u][0] + v[u][1], a1 = v[u][0] - v[u][1];
        float a2 = v[u][2] + v[u][3], a3 = v[u][2] - v[u][3];
        v[u][0] = wht_shfl4(a0 + a2, t); v[u][1] = wht_shfl4(a1 + a3, t);
        v[u][2] = wht_shfl4(a0 - a2, t); v[u][3] = wht_shfl4(a1 - a3, t);
    }
    wht_radix<N, 4u>(v, sc);
}

// 128-point WHT across four lanes, 16 pairs each.
TESSERA_FN void wht128_q2(float v[16][2], u32 t) { wht_p2<16u>(v, t, 0.08838834764831845f); }

TESSERA_FN void wht_q2_load(bool ok, const x_t* qp, u32 wl, u32 t, float v[16][2]) {
#pragma unroll
    for (u32 u = 0u; u < 16u; u++) {
        float2 f = ok ? load_x2(qp + wl * 128u + u * 8u + (t << 1)) : make_float2(0.f, 0.f);
        v[u][0] = f.x; v[u][1] = f.y;
    }
    wht128_q2(v, t);
}

// 128-point WHT across four lanes, eight quads each.
TESSERA_FN void wht128_q4(float v[8][4], u32 t) { wht_p4<8u>(v, t, 0.08838834764831845f); }

TESSERA_FN void wht_q4_load(bool ok, const x_t* qp, u32 wl, u32 t, float v[8][4]) {
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        float4 f = ok ? load_x4(qp + wl * 128u + u * 16u + (t << 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        v[u][0] = f.x; v[u][1] = f.y; v[u][2] = f.z; v[u][3] = f.w;
    }
    wht128_q4(v, t);
}

// 64-point WHT across four lanes, eight pairs each.
TESSERA_FN void wht64_o2(float v[8][2], u32 t, float sc) { wht_p2<8u>(v, t, sc * 0.08838834764831845f); }

// 64-point WHT across four lanes, four quads each.
TESSERA_FN void wht64_o4(float v[4][4], u32 t, float sc) { wht_p4<4u>(v, t, sc * 0.08838834764831845f); }

// 128-point WHT across one warp, four floats per lane.
TESSERA_FN void wht128_red(float v[4]) {
    u32 lane = threadIdx.x & 31u;
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (u32 mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask) + sign * v[i];
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= 0.08838834764831845f;
}

// Final 64-stride butterfly from shared scratch to global output.
TESSERA_FN void wht128_emit(
    const float* s_out, y_t* part, u32 row, u32 heads, u32 h0, u32 nh, u32 tid, u32 nth) {
    for (u32 idx = tid; idx < nh * 64u; idx += nth) {
        u32 gh = idx >> 6u, blk = (idx >> 4u) & 3u, q4 = idx & 15u;
        u32 off = blk * 128u + (q4 << 2u);
        float4 lo = load_e4(s_out + gh * 512u + off);
        float4 hi = load_e4(s_out + gh * 512u + off + 64u);
        y_t* pg = part + u64(row * heads + h0 + gh) * 512ull;
        store_y4(pg + off, make_float4(lo.x + hi.x, lo.y + hi.y, lo.z + hi.z, lo.w + hi.w));
        store_y4(pg + off + 64u, make_float4(lo.x - hi.x, lo.y - hi.y, lo.z - hi.z, lo.w - hi.w));
    }
}

// Fused WHT-128 epilogue for 16-head MLA accumulators.
TESSERA_FN void wht_o2_store(
    float* s_out, y_t* part, const float o[8][4], const float* l,
    u32 row, u32 heads, u32 h0, u32 nh, u32 d_base, u32 g, u32 t, u32 tid) {
    prim::block_sync();
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 gh = g + (h << 3u);
        float sc = (gh < nh && l[gh] > 0.0f) ? (1.0f / l[gh]) : 0.0f;
        float v[8][2];
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) { v[nt][0] = o[nt][h * 2u]; v[nt][1] = o[nt][h * 2u + 1u]; }
        wht64_o2(v, t, sc);
        if (gh < nh) {
            float* dst = s_out + gh * 512u + d_base;
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++)
                *reinterpret_cast<float2*>(dst + nt * 8u + (t << 1)) = make_float2(v[nt][0], v[nt][1]);
        }
    }
    prim::block_sync();
    wht128_emit(s_out, part, row, heads, h0, nh, tid, 256u);
}

// Fused WHT-128 epilogue for MXFP8 MLA accumulators.
template <u32 HG, u32 NTH>
TESSERA_FN void wht_o4_store(
    float* s_out, y_t* part, const float o[8][4], const float* l, u32 row, u32 heads,
    u32 win_h0, u32 hg, u32 d_base, u32 g, u32 t, u32 tid) {
#pragma unroll
    for (u32 gp = 0u; gp < HG; gp++) {
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            prim::block_sync();
            u32 ph0 = win_h0 + (gp << 4u) + (hi << 3u);
            if (hg == gp) {
                u32 gh = ph0 + g, li = (gp << 4u) + (hi << 3u) + g;
                float sc = (gh < heads && l[li] > 0.0f) ? (1.0f / l[li]) : 0.0f;
                float v[4][4];
#pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 nt = k << 1u;
                    v[k][0] = o[nt][hi * 2u]; v[k][1] = o[nt + 1u][hi * 2u];
                    v[k][2] = o[nt][hi * 2u + 1u]; v[k][3] = o[nt + 1u][hi * 2u + 1u];
                }
                wht64_o4(v, t, sc);
                if (gh < heads) {
                    float* dst = s_out + g * 512u + d_base;
#pragma unroll
                    for (u32 k = 0u; k < 4u; k++)
                        *reinterpret_cast<float4*>(dst + k * 16u + (t << 2)) =
                            make_float4(v[k][0], v[k][1], v[k][2], v[k][3]);
                }
            }
            prim::block_sync();
            u32 pnh = (ph0 < heads) ? ((heads - ph0 < 8u) ? (heads - ph0) : 8u) : 0u;
            wht128_emit(s_out, part, row, heads, ph0, pnh, tid, NTH);
        }
    }
}
#endif

#endif

}  // namespace mma
}  // namespace tessera

#endif  // TESSERA_MMA_H
