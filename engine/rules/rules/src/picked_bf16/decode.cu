// Warp-cooperative CUDA BF16 and MXFP8 picked decode kernels.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)
using namespace tessera;

#ifndef PBF16_DEC_WARPS
#define PBF16_DEC_WARPS 4u
#endif
#ifndef PBF16_DEC_RN
#define PBF16_DEC_RN 1u
#endif
#ifndef PBF16_DEC_RM
#define PBF16_DEC_RM 1u
#endif
#ifndef PBF16_DEC_MIN_BLK
#define PBF16_DEC_MIN_BLK 4
#endif
#ifndef PBF16_DEC_X_BF16
#define PBF16_DEC_X_BF16 0
#endif
#ifndef PBF16_DEC_Y_BF16
#define PBF16_DEC_Y_BF16 0
#endif
#ifndef PBF16_DEC_G_BF16
#define PBF16_DEC_G_BF16 0
#endif
#ifndef PBF16_DEC_W_MXFP8
#define PBF16_DEC_W_MXFP8 0
#endif
#ifndef PBF16_DEC_EVICT
#define PBF16_DEC_EVICT 0
#endif
#ifndef PBF16_GRP_RN
#define PBF16_GRP_RN 1u
#endif
#ifndef PBF16_SORT_THREADS
#define PBF16_SORT_THREADS 256u
#endif
#ifndef PBF16_SORT_BLK
#define PBF16_SORT_BLK 2
#endif

static constexpr u32 PBF16_DEC_THREADS = PBF16_DEC_WARPS * 32u;

namespace {

TESSERA_FN float pbf16_lo(u32 pair) { return __uint_as_float(pair << 16u); }
TESSERA_FN float pbf16_hi(u32 pair) { return __uint_as_float(pair & 0xFFFF0000u); }
TESSERA_FN float pbf16_silu(float v) { return v / (1.0f + expf(-v)); }
TESSERA_FN float pbf16_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <bool X_BF16>
TESSERA_FN void pbf16_load_x8(const u8* __restrict__ x, u64 off, float xv[8]) {
    if constexpr (X_BF16) {
        uint4 r = *reinterpret_cast<const uint4*>(x + off * 2u);
        xv[0] = pbf16_lo(r.x); xv[1] = pbf16_hi(r.x); xv[2] = pbf16_lo(r.y); xv[3] = pbf16_hi(r.y);
        xv[4] = pbf16_lo(r.z); xv[5] = pbf16_hi(r.z); xv[6] = pbf16_lo(r.w); xv[7] = pbf16_hi(r.w);
    } else {
        float4 f0 = *reinterpret_cast<const float4*>(x + off * 4u), f1 = *reinterpret_cast<const float4*>(x + (off + 4u) * 4u);
        xv[0] = f0.x; xv[1] = f0.y; xv[2] = f0.z; xv[3] = f0.w;
        xv[4] = f1.x; xv[5] = f1.y; xv[6] = f1.z; xv[7] = f1.w;
    }
}

TESSERA_FN void pbf16_fma8(float& a0, float& a1, const float xv[8], uint4 wv) {
    a0 = fmaf(xv[0], pbf16_lo(wv.x), fmaf(xv[2], pbf16_lo(wv.y), fmaf(xv[4], pbf16_lo(wv.z), fmaf(xv[6], pbf16_lo(wv.w), a0))));
    a1 = fmaf(xv[1], pbf16_hi(wv.x), fmaf(xv[3], pbf16_hi(wv.y), fmaf(xv[5], pbf16_hi(wv.z), fmaf(xv[7], pbf16_hi(wv.w), a1))));
}

TESSERA_FN float pbf16_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
}

TESSERA_FN u64 pbf16_evict_pol() {
    u64 pol = 0ull;
#if PBF16_DEC_EVICT == 1 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN uint4 pbf16_ld4(const u8* ptr, u64 pol) {
#if PBF16_DEC_EVICT == 2
    (void)pol;
    uint4 out;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#elif PBF16_DEC_EVICT == 1 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 out;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol));
    return out;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

TESSERA_FN uint2 pbf16_sm_u64(const u32* sm, u32 idx, u32 sh) {
    u32 a = sm[idx];
    u32 b = sm[idx + 1u];
    if (sh == 0u) return make_uint2(a, b);
    u32 c = sm[idx + 2u];
    return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
}

struct Pbf16Mx512 { uint4 c0, c1; u32 rc; };
TESSERA_FN Pbf16Mx512 pbf16_mx8_pre512(const u8* __restrict__ p, u32 lane, u64 pol) {
    u64 a = reinterpret_cast<u64>(p), al = a & ~15ull;
    u32 rem = static_cast<u32>(a - al), ch = (rem + 543u) >> 4u;
    const u8* b = reinterpret_cast<const u8*>(al);
    Pbf16Mx512 r; r.rc = rem | (ch << 8u); r.c0 = pbf16_ld4(b + u64(lane) * 16ull, pol);
    if (lane + 32u < ch) r.c1 = pbf16_ld4(b + u64(lane + 32u) * 16ull, pol);
    return r;
}
TESSERA_FN void pbf16_mx8_st512(const Pbf16Mx512& p, u32 lane, u32* sm) {
    *reinterpret_cast<uint4*>(sm + (lane << 2u)) = p.c0;
    if (lane + 32u < (p.rc >> 8u)) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = p.c1;
    __syncwarp();
}
TESSERA_FN void pbf16_mx8_dot256(float& a0, float& a1, const float xv[8], const u32* sm, u32 off0, u32 lane) {
    u32 b_off = off0 + (lane >> 2u) * 33u, q_off = b_off + 1u + ((lane & 3u) << 3u);
    float sc = pbf16_e8m0(reinterpret_cast<const u8*>(sm)[b_off]);
    uint2 qw = pbf16_sm_u64(sm, q_off >> 2u, (q_off & 3u) << 3u);
    float2 w0 = mma::e4m3x2_to_f32x2(qw.x), w1 = mma::e4m3x2_to_f32x2(qw.x >> 16u);
    float2 w2 = mma::e4m3x2_to_f32x2(qw.y), w3 = mma::e4m3x2_to_f32x2(qw.y >> 16u);
    a0 = fmaf(fmaf(xv[0], w0.x, fmaf(xv[2], w1.x, fmaf(xv[4], w2.x, xv[6] * w3.x))), sc, a0);
    a1 = fmaf(fmaf(xv[1], w0.y, fmaf(xv[3], w1.y, fmaf(xv[5], w2.y, xv[7] * w3.y))), sc, a1);
}
TESSERA_FN void pbf16_mx8_step(float& a0, float& a1, const float xv[8], const u8* __restrict__ ptr,
                               u32 n_bytes, u32 lane, bool active, u32* sm, u64 pol) {
    u64 addr = reinterpret_cast<u64>(ptr), aligned = addr & ~15ull;
    u32 rem = static_cast<u32>(addr - aligned), chunks = (rem + n_bytes + 15u) >> 4u;
    if (lane < chunks) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pbf16_ld4(reinterpret_cast<const u8*>(aligned) + u64(lane) * 16ull, pol);
    __syncwarp();
    if (active) pbf16_mx8_dot256(a0, a1, xv, sm, rem, lane);
    __syncwarp();
}

template <bool Y_BF16>
TESSERA_FN void pbf16_store_y(u8* __restrict__ out, u64 off, float v) {
    if constexpr (Y_BF16) *reinterpret_cast<u16*>(out + off * 2u) = prim::to_bf16(v);
    else *reinterpret_cast<float*>(out + off * 4u) = v;
}

template <bool X_BF16, bool W_MXFP8, bool FUSED, u32 RN>
TESSERA_FN void pbf16_accum_k(const u8* __restrict__ x, u64 x_row, const u8* __restrict__ w0,
                              const u8* __restrict__ w1, u64 base_row, u32 c0, u32 n, u32 k,
                              u32 lane, u32* sm_w, float g0[RN], float g1[RN], float u0[RN],
                              float u1[RN]) {
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        g0[r] = g1[r] = 0.0f;
        if constexpr (FUSED) u0[r] = u1[r] = 0.0f;
    }
    if constexpr (W_MXFP8) {
        u64 pol = pbf16_evict_pol(), row_bytes = u64(k >> 5u) * 33ull;
        u32 k512 = k & ~511u;
        if (k512 > 0u) {
            Pbf16Mx512 cur = pbf16_mx8_pre512(w0 + base_row * row_bytes, lane, pol);
            for (u32 i0 = 0u; i0 < k512; i0 += 512u) {
                u64 blk_off = u64(i0 >> 5u) * 33ull;
                float xv[8];
#pragma unroll
                for (u32 r = 0u; r < RN; r++) if (c0 + r < n) {
                    u64 w_off = (base_row + r) * row_bytes + blk_off;
                    if constexpr (RN > 1u) if (r > 0u || i0 > 0u) cur = pbf16_mx8_pre512(w0 + w_off, lane, pol);
                    pbf16_mx8_st512(cur, lane, sm_w);
                    Pbf16Mx512 nxt;
                    if constexpr (FUSED) nxt = pbf16_mx8_pre512(w1 + w_off, lane, pol);
                    else if constexpr (RN == 1u) if (i0 + 512u < k512) nxt = pbf16_mx8_pre512(w0 + w_off + 528ull, lane, pol);
                    pbf16_load_x8<X_BF16>(x, x_row + i0 + (lane << 3u), xv);
                    pbf16_mx8_dot256(g0[r], g1[r], xv, sm_w, (cur.rc & 255u), lane);
                    pbf16_load_x8<X_BF16>(x, x_row + i0 + 256u + (lane << 3u), xv);
                    pbf16_mx8_dot256(g0[r], g1[r], xv, sm_w, (cur.rc & 255u) + 264u, lane);
                    __syncwarp();
                    if constexpr (FUSED) {
                        pbf16_mx8_st512(nxt, lane, sm_w);
                        if constexpr (RN == 1u) if (i0 + 512u < k512) cur = pbf16_mx8_pre512(w0 + w_off + 528ull, lane, pol);
                        pbf16_mx8_dot256(u0[r], u1[r], xv, sm_w, (nxt.rc & 255u) + 264u, lane);
                        pbf16_load_x8<X_BF16>(x, x_row + i0 + (lane << 3u), xv);
                        pbf16_mx8_dot256(u0[r], u1[r], xv, sm_w, (nxt.rc & 255u), lane);
                        __syncwarp();
                    } else if constexpr (RN == 1u) cur = nxt;
                }
            }
        }
        for (u32 i0 = k512; i0 < k; i0 += 256u) {
            u32 i = i0 + (lane << 3u), n_bytes = (min(k - i0, 256u) >> 5u) * 33u;
            bool active = i < k;
            float xv[8];
            if (active) pbf16_load_x8<X_BF16>(x, x_row + i, xv);
            u64 blk_off = u64(i0 >> 5u) * 33ull;
#pragma unroll
            for (u32 r = 0u; r < RN; r++) if (c0 + r < n) {
                u64 w_off = (base_row + r) * row_bytes + blk_off;
                pbf16_mx8_step(g0[r], g1[r], xv, w0 + w_off, n_bytes, lane, active, sm_w, pol);
                if constexpr (FUSED) pbf16_mx8_step(u0[r], u1[r], xv, w1 + w_off, n_bytes, lane, active, sm_w, pol);
            }
        }
    } else {
        (void)sm_w;
        u64 row_bytes = u64(k) * 2ull;
        for (u32 i = lane << 3u; i < k; i += 256u) {
            float xv[8];
            pbf16_load_x8<X_BF16>(x, x_row + i, xv);
            u64 blk_off = u64(i) * 2ull;
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (c0 + r < n) {
                    u64 w_off = (base_row + r) * row_bytes + blk_off;
                    uint4 wg = *reinterpret_cast<const uint4*>(w0 + w_off);
                    pbf16_fma8(g0[r], g1[r], xv, wg);
                    if constexpr (FUSED) {
                        uint4 wu = *reinterpret_cast<const uint4*>(w1 + w_off);
                        pbf16_fma8(u0[r], u1[r], xv, wu);
                    }
                }
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool W_MXFP8, bool FUSED, u32 RN>
TESSERA_FN void pbf16_dec_run(const u8* __restrict__ x, const u8* __restrict__ w0,
                              const u8* __restrict__ w1, const u32* __restrict__ ids,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 repeat, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
#if PBF16_DEC_W_MXFP8
    __shared__ alignas(16) u32 sm_buf[PBF16_DEC_WARPS][136];
    u32* sm_w = sm_buf[warp];
#else
    u32* sm_w = nullptr;
#endif
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 row = blockIdx.y;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) {
#pragma unroll
            for (u32 r = 0u; r < RN; r++) if (c0 + r < n) pbf16_store_y<Y_BF16>(out, u64(row) * n + c0 + r, 0.0f);
        }
        return;
    }
    u32 id = raw - first;
    u64 base_row = u64(id) * u64(stride) + u64(offset) + u64(c0);
    u64 x_row = u64(repeat == 1u ? row : (row / repeat)) * u64(k);
    float g0[RN], g1[RN], u0[RN], u1[RN];
    pbf16_accum_k<X_BF16, W_MXFP8, FUSED, RN>(x, x_row, w0, w1, base_row, c0, n, k, lane, sm_w, g0,
                                              g1, u0, u1);
#pragma unroll
    for (u32 r = 0u; r < RN; r++) if (c0 + r < n) {
        float gs = pbf16_warp_sum(g0[r] + g1[r]);
        if constexpr (FUSED) {
            float us = pbf16_warp_sum(u0[r] + u1[r]);
            if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(row) * n + c0 + r, pbf16_silu(gs) * us);
        } else if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(row) * n + c0 + r, gs);
    }
}

template <bool X_BF16, bool Y_BF16, bool G_BF16, bool W_MXFP8, u32 RN>
TESSERA_FN void pbf16_mix_run(const u8* __restrict__ x, const u8* __restrict__ w,
                              const u32* __restrict__ ids, const u8* __restrict__ gates,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 topk, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
#if PBF16_DEC_W_MXFP8
    __shared__ alignas(16) u32 sm_buf[PBF16_DEC_WARPS][136];
    u32* sm_w = sm_buf[warp];
#else
    u32* sm_w = nullptr;
#endif
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 tok = blockIdx.y;
    float sum[RN];
#pragma unroll
    for (u32 r = 0u; r < RN; r++) sum[r] = 0.0f;
    if constexpr (W_MXFP8 && RN == 1u) if (k == 512u) {
        u64 pol = pbf16_evict_pol();
        auto next_valid = [&](u32 idx) { while (idx < topk) { u32 r = ids[tok * topk + idx]; if (r >= first && (r - first) < count) break; idx++; } return idx; };
        u32 s = next_valid(0u);
        if (s < topk) {
            auto wptr = [&](u32 idx) { return w + (u64(ids[tok * topk + idx] - first) * u64(stride) + u64(offset) + u64(c0)) * 528ull; };
            Pbf16Mx512 cur = pbf16_mx8_pre512(wptr(s), lane, pol);
            while (s < topk) {
                u32 row = tok * topk + s, ns = next_valid(s + 1u);
                float gate = G_BF16 ? prim::from_bf16(reinterpret_cast<const u16*>(gates)[row]) : reinterpret_cast<const float*>(gates)[row];
                pbf16_mx8_st512(cur, lane, sm_w);
                Pbf16Mx512 nxt = (ns < topk) ? pbf16_mx8_pre512(wptr(ns), lane, pol) : cur;
                float a0 = 0.0f, a1 = 0.0f, xv[8];
                pbf16_load_x8<X_BF16>(x, u64(row) * 512ull + (lane << 3u), xv);
                pbf16_mx8_dot256(a0, a1, xv, sm_w, (cur.rc & 255u), lane);
                pbf16_load_x8<X_BF16>(x, u64(row) * 512ull + 256u + (lane << 3u), xv);
                pbf16_mx8_dot256(a0, a1, xv, sm_w, (cur.rc & 255u) + 264u, lane);
                __syncwarp();
                sum[0] = fmaf(gate, a0 + a1, sum[0]); cur = nxt; s = ns;
            }
        }
        goto mix_store;
    }
    for (u32 s = 0u; s < topk; s++) {
        u32 row = tok * topk + s, raw = ids[row];
        if (raw < first || (raw - first) >= count) continue;
        float gate = G_BF16 ? prim::from_bf16(reinterpret_cast<const u16*>(gates)[row]) : reinterpret_cast<const float*>(gates)[row];
        u64 base_row = u64(raw - first) * u64(stride) + u64(offset) + u64(c0);
        float a0[RN], a1[RN];
        pbf16_accum_k<X_BF16, W_MXFP8, false, RN>(x, u64(row) * u64(k), w, nullptr, base_row, c0, n, k, lane, sm_w, a0, a1, a0, a1);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) if (c0 + r < n) sum[r] = fmaf(gate, a0[r] + a1[r], sum[r]);
    }
mix_store:
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        u32 col = c0 + r;
        if (col < n) {
            float total = pbf16_warp_sum(sum[r]);
            if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(tok) * n + col, total);
        }
    }
}

template <bool X_BF16, bool Y_BF16, u32 RN, u32 RM>
TESSERA_FN void pbf16_dec_batch_run(const u8* __restrict__ x, const u8* __restrict__ w0,
                                    const u32* __restrict__ ids, u8* __restrict__ out, u32 n,
                                    u32 k, u32 count, u32 stride, u32 offset, u32 rows,
                                    u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 r0 = blockIdx.y * RM;
    if (r0 >= rows) return;
    u32 m_here = min(RM, rows - r0);
    u32 raw0 = ids[r0];
    bool same = true;
    for (u32 m = 1u; m < m_here; m++) {
        if (ids[r0 + m] != raw0) same = false;
    }
    if (same) {
        if (raw0 < first || (raw0 - first) >= count) {
            if (lane == 0u) {
                for (u32 m = 0u; m < m_here; m++) {
#pragma unroll
                    for (u32 r = 0u; r < RN; r++)
                        if (c0 + r < n) pbf16_store_y<Y_BF16>(out, u64(r0 + m) * n + c0 + r, 0.0f);
                }
            }
            return;
        }
        u64 base_row = u64(raw0 - first) * u64(stride) + u64(offset) + u64(c0);
        u64 row_bytes = u64(k) * 2ull;
        float g0[RN][RM], g1[RN][RM];
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
#pragma unroll
            for (u32 m = 0u; m < RM; m++) g0[r][m] = g1[r][m] = 0.0f;
        }
        for (u32 i = lane << 3u; i < k; i += 256u) {
            u64 blk_off = u64(i) * 2ull;
            uint4 wg[RN];
#pragma unroll
            for (u32 r = 0u; r < RN; r++)
                if (c0 + r < n) wg[r] = *reinterpret_cast<const uint4*>(w0 + (base_row + r) * row_bytes + blk_off);
#pragma unroll
            for (u32 m = 0u; m < RM; m++) {
                if (m < m_here) {
                    float xv[8];
                    pbf16_load_x8<X_BF16>(x, u64(r0 + m) * u64(k) + i, xv);
#pragma unroll
                    for (u32 r = 0u; r < RN; r++)
                        if (c0 + r < n) pbf16_fma8(g0[r][m], g1[r][m], xv, wg[r]);
                }
            }
        }
#pragma unroll
        for (u32 m = 0u; m < RM; m++) {
            if (m < m_here) {
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (c0 + r < n) {
                        float gs = pbf16_warp_sum(g0[r][m] + g1[r][m]);
                        if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(r0 + m) * n + c0 + r, gs);
                    }
                }
            }
        }
        return;
    }
    for (u32 m = 0u; m < m_here; m++) {
        u32 row = r0 + m, raw = ids[row];
        if (raw < first || (raw - first) >= count) {
            if (lane == 0u) {
#pragma unroll
                for (u32 r = 0u; r < RN; r++)
                    if (c0 + r < n) pbf16_store_y<Y_BF16>(out, u64(row) * n + c0 + r, 0.0f);
            }
            continue;
        }
        u64 base_row = u64(raw - first) * u64(stride) + u64(offset) + u64(c0);
        float g0[RN], g1[RN], u0[RN], u1[RN];
        pbf16_accum_k<X_BF16, false, false, RN>(x, u64(row) * u64(k), w0, nullptr, base_row, c0, n,
                                                k, lane, nullptr, g0, g1, u0, u1);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (c0 + r < n) {
                float gs = pbf16_warp_sum(g0[r] + g1[r]);
                if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(row) * n + c0 + r, gs);
            }
        }
    }
}

template <bool X_BF16, u32 NR>
TESSERA_FN void pbf16_mx8_dot256_nr(float acc[NR], const u8* __restrict__ x, const u32 x_row[NR],
                                    u32 k, u32 k_col, const u32* sm, u32 off0, u32 lane) {
    u32 b_off = off0 + (lane >> 2u) * 33u, q_off = b_off + 1u + ((lane & 3u) << 3u);
    float sc = pbf16_e8m0(reinterpret_cast<const u8*>(sm)[b_off]);
    uint2 qw = pbf16_sm_u64(sm, q_off >> 2u, (q_off & 3u) << 3u);
    float2 w0 = mma::e4m3x2_to_f32x2(qw.x), w1 = mma::e4m3x2_to_f32x2(qw.x >> 16u);
    float2 w2 = mma::e4m3x2_to_f32x2(qw.y), w3 = mma::e4m3x2_to_f32x2(qw.y >> 16u);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float xv[8];
        pbf16_load_x8<X_BF16>(x, u64(x_row[r]) * u64(k) + u64(k_col), xv);
        float s0 = fmaf(xv[0], w0.x, fmaf(xv[2], w1.x, fmaf(xv[4], w2.x, xv[6] * w3.x)));
        float s1 = fmaf(xv[1], w0.y, fmaf(xv[3], w1.y, fmaf(xv[5], w2.y, xv[7] * w3.y)));
        acc[r] = fmaf(s0 + s1, sc, acc[r]);
    }
}

template <bool X_BF16, u32 NR>
TESSERA_FN void pbf16_mx8_step_nr(float acc[NR], const u8* __restrict__ x, const u32 x_row[NR],
                                  u32 k, u32 k_col, const u8* __restrict__ ptr, u32 n_bytes,
                                  u32 lane, bool active, u32* sm, u64 pol) {
    u64 addr = reinterpret_cast<u64>(ptr), aligned = addr & ~15ull;
    u32 rem = static_cast<u32>(addr - aligned), chunks = (rem + n_bytes + 15u) >> 4u;
    if (lane < chunks) {
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) =
            pbf16_ld4(reinterpret_cast<const u8*>(aligned) + u64(lane) * 16ull, pol);
    }
    __syncwarp();
    if (active) pbf16_mx8_dot256_nr<X_BF16, NR>(acc, x, x_row, k, k_col, sm, rem, lane);
    __syncwarp();
}

template <bool X_BF16, bool Y_BF16, bool FUSED, u32 NR>
TESSERA_FN void pbf16_mx8_grp_finish(u32* sm_w, const u8* __restrict__ x, const u8* __restrict__ w0,
                                     const u8* __restrict__ w1, u8* __restrict__ out,
                                     const u32* __restrict__ order, u32 start, u32 n, u32 k,
                                     u64 w_row, u32 repeat, u32 col, u32 lane) {
    constexpr u32 GRP_RN = FUSED ? 1u : PBF16_GRP_RN;
    u32 x_row[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u32 row = order[start + r];
        x_row[r] = (repeat == 1u) ? row : (row / repeat);
    }
    u64 pol = pbf16_evict_pol(), row_bytes = u64(k >> 5u) * 33ull;
    u32 k512 = k & ~511u;
    bool pipe_cols = !FUSED && (GRP_RN > 1u) && (k512 == k);
    Pbf16Mx512 cur;
    if (k512 > 0u) cur = pbf16_mx8_pre512(w0 + w_row * row_bytes, lane, pol);
#pragma unroll 1
    for (u32 cr = 0u; cr < GRP_RN; cr++) {
        u32 col_r = col + cr;
        if (col_r >= n) break;
        u64 base_off = (w_row + u64(cr)) * row_bytes;
        float ga[NR], ua[NR];
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            ga[r] = 0.0f;
            if constexpr (FUSED) ua[r] = 0.0f;
        }
        if (k512 > 0u) {
            if (cr > 0u && !pipe_cols) cur = pbf16_mx8_pre512(w0 + base_off, lane, pol);
#pragma unroll 1
            for (u32 i0 = 0u; i0 < k512; i0 += 512u) {
                u64 w_off = base_off + u64(i0 >> 5u) * 33ull;
                pbf16_mx8_st512(cur, lane, sm_w);
                Pbf16Mx512 nxt;
                if constexpr (FUSED) nxt = pbf16_mx8_pre512(w1 + w_off, lane, pol);
                else if (i0 + 512u < k512) nxt = pbf16_mx8_pre512(w0 + w_off + 528ull, lane, pol);
                else if (pipe_cols && (cr + 1u < GRP_RN) && (col_r + 1u < n)) {
                    nxt = pbf16_mx8_pre512(w0 + base_off + row_bytes, lane, pol);
                }
                pbf16_mx8_dot256_nr<X_BF16, NR>(ga, x, x_row, k, i0 + (lane << 3u), sm_w,
                                                cur.rc & 255u, lane);
                pbf16_mx8_dot256_nr<X_BF16, NR>(ga, x, x_row, k, i0 + 256u + (lane << 3u), sm_w,
                                                (cur.rc & 255u) + 264u, lane);
                __syncwarp();
                if constexpr (FUSED) {
                    pbf16_mx8_st512(nxt, lane, sm_w);
                    if (i0 + 512u < k512) cur = pbf16_mx8_pre512(w0 + w_off + 528ull, lane, pol);
                    pbf16_mx8_dot256_nr<X_BF16, NR>(ua, x, x_row, k, i0 + 256u + (lane << 3u), sm_w,
                                                    (nxt.rc & 255u) + 264u, lane);
                    pbf16_mx8_dot256_nr<X_BF16, NR>(ua, x, x_row, k, i0 + (lane << 3u), sm_w,
                                                    nxt.rc & 255u, lane);
                    __syncwarp();
                } else {
                    cur = nxt;
                }
            }
        }
        for (u32 i0 = k512; i0 < k; i0 += 256u) {
            u32 i = i0 + (lane << 3u), n_bytes = (min(k - i0, 256u) >> 5u) * 33u;
            bool active = i < k;
            u64 w_off = base_off + u64(i0 >> 5u) * 33ull;
            pbf16_mx8_step_nr<X_BF16, NR>(ga, x, x_row, k, i, w0 + w_off, n_bytes, lane, active,
                                          sm_w, pol);
            if constexpr (FUSED) {
                pbf16_mx8_step_nr<X_BF16, NR>(ua, x, x_row, k, i, w1 + w_off, n_bytes, lane, active,
                                              sm_w, pol);
            }
        }
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float gs = pbf16_warp_sum(ga[r]);
            if constexpr (FUSED) {
                float us = pbf16_warp_sum(ua[r]);
                if (lane == 0u) {
                    pbf16_store_y<Y_BF16>(out, u64(order[start + r]) * u64(n) + u64(col_r),
                                          pbf16_silu(gs) * us);
                }
            } else if (lane == 0u) {
                pbf16_store_y<Y_BF16>(out, u64(order[start + r]) * u64(n) + u64(col_r), gs);
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool FUSED>
TESSERA_FN void pbf16_mx8_grp4_body(const u8* __restrict__ x, const u8* __restrict__ w0,
                                    const u8* __restrict__ w1, const u32* __restrict__ meta,
                                    u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                                    u32 offset, u32 repeat, u32 max_tiles) {
    constexpr u32 GRP_RN = FUSED ? 1u : PBF16_GRP_RN;
    __shared__ alignas(16) u32 sm_buf[PBF16_DEC_WARPS][136];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x * PBF16_DEC_WARPS + warp) * GRP_RN;
    if (col >= n) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (lane < nr) {
            u64 row_off = u64(order[start + lane]) * u64(n);
            for (u32 cr = 0u; cr < GRP_RN; cr++) {
                if (col + cr < n) pbf16_store_y<Y_BF16>(out, row_off + u64(col + cr), 0.0f);
            }
        }
        return;
    }
    u64 w_row = u64(e) * u64(stride) + u64(offset) + u64(col);
    if (nr == 1u) pbf16_mx8_grp_finish<X_BF16, Y_BF16, FUSED, 1u>(sm_buf[warp], x, w0, w1, out, order, start, n, k, w_row, repeat, col, lane);
    else if (nr == 2u) pbf16_mx8_grp_finish<X_BF16, Y_BF16, FUSED, 2u>(sm_buf[warp], x, w0, w1, out, order, start, n, k, w_row, repeat, col, lane);
    else if (nr == 3u) pbf16_mx8_grp_finish<X_BF16, Y_BF16, FUSED, 3u>(sm_buf[warp], x, w0, w1, out, order, start, n, k, w_row, repeat, col, lane);
    else pbf16_mx8_grp_finish<X_BF16, Y_BF16, FUSED, 4u>(sm_buf[warp], x, w0, w1, out, order, start, n, k, w_row, repeat, col, lane);
}

TESSERA_FN u32 pbf16_bucket(u32 raw, u32 first, u32 count) {
    return (raw >= first && (raw - first) < count) ? (raw - first) : count;
}

template <u32 W>
TESSERA_FN void pbf16_scan2(u32& a, u32& b, u32 lane) {
#pragma unroll
    for (u32 off = 1u; off < W; off <<= 1u) {
        u32 pa = __shfl_up_sync(0xFFFFFFFFu, a, off), pb = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) { a += pa; b += pb; }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_dec(const u8* __restrict__ x, const u8* __restrict__ w,
                     const u32* __restrict__ ids, u8* __restrict__ out, u32 n, u32 k, u32 count,
                     u32 stride, u32 offset, u32 repeat, u32 first, u32 rows) {
    if constexpr (PBF16_DEC_RM > 1u && PBF16_DEC_W_MXFP8 == 0) {
        (void)repeat;
        pbf16_dec_batch_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_RN,
                            PBF16_DEC_RM>(x, w, ids, out, n, k, count, stride, offset, rows, first);
    } else {
        (void)rows;
        pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_W_MXFP8 != 0, false,
                      PBF16_DEC_RN>(x, w, nullptr, ids, out, n, k, count, stride, offset, repeat,
                                    first);
    }
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_gu(const u8* __restrict__ x, const u8* __restrict__ wg,
                    const u8* __restrict__ wu, const u32* __restrict__ ids, u8* __restrict__ out,
                    u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_W_MXFP8 != 0, true,
                  PBF16_DEC_RN>(x, wg, wu, ids, out, n, k, count, stride, offset, repeat, first);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_mix(const u8* __restrict__ x, const u8* __restrict__ w,
                     const u32* __restrict__ ids, const u8* __restrict__ gates,
                     u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset,
                     u32 topk, u32 first) {
    pbf16_mix_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_G_BF16 != 0,
                  PBF16_DEC_W_MXFP8 != 0, PBF16_DEC_RN>(x, w, ids, gates, out, n, k, count, stride,
                                                        offset, topk, first);
}

extern "C" __global__ __launch_bounds__(PBF16_SORT_THREADS, PBF16_SORT_BLK) void
cuda_picked_mxfp8_group(const u32* __restrict__ ids, u32* __restrict__ meta, u32 rows, u32 count,
                        u32 first, u32 bm) {
    __shared__ u32 sh[2048], wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += PBF16_SORT_THREADS) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PBF16_SORT_THREADS) {
        atomicAdd(counts + pbf16_bucket(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += PBF16_SORT_THREADS) {
        u32 b = base + tid, c = (b < buckets) ? counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt_b = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
        pbf16_scan2<32u>(c_sc, t_sc, lane);
        if (lane == 31u) { wc_tot[warp] = c_sc; wt_tot[warp] = t_sc; }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u, vt = (lane < 8u) ? wt_tot[lane] : 0u;
            pbf16_scan2<8u>(vc, vt, lane);
            if (lane < 8u) { wc_tot[lane] = vc; wt_tot[lane] = vt; }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * tbm, *dst = tiles + 3u * (t_pre + i);
                dst[0] = b; dst[1] = c_pre + off; dst[2] = min(tbm, c - off);
            }
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + PBF16_SORT_THREADS < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PBF16_SORT_THREADS) {
        order[atomicAdd(cursor + pbf16_bucket(ids[r], first, count), 1u)] = r;
    }
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_mxfp8_grp4(const u8* __restrict__ x, const u8* __restrict__ w,
                       const u32* __restrict__ meta, u8* __restrict__ out, u32 n, u32 k, u32 count,
                       u32 stride, u32 offset, u32 repeat, u32 max_tiles) {
    pbf16_mx8_grp4_body<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, false>(
        x, w, nullptr, meta, out, n, k, count, stride, offset, repeat, max_tiles);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_mxfp8_gu_grp4(const u8* __restrict__ x, const u8* __restrict__ wg,
                          const u8* __restrict__ wu, const u32* __restrict__ meta,
                          u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset,
                          u32 repeat, u32 max_tiles) {
    pbf16_mx8_grp4_body<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, true>(
        x, wg, wu, meta, out, n, k, count, stride, offset, repeat, max_tiles);
}

#endif
