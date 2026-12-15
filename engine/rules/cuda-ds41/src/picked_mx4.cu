// Fused MXFP4 gate+up+SwiGLU and down+mix decode kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

constexpr u32 PMX4_THREADS = 128u;
constexpr u32 PMX4_WARPS = 4u;
constexpr u32 PMX4_SORT_THREADS = 256u;
#ifndef PMX4_BLK
#define PMX4_BLK 4
#endif
#ifndef PMX4_EVICT
#define PMX4_EVICT 1
#endif

namespace {

static __device__ __forceinline__ float pmx4_e8m0(u32 eb) {
    return __uint_as_float(eb << 23u);
}

static __device__ __forceinline__ uint4 pmx4_ld4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT != 0
    u32 d0, d1, d2, d3;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "l"(p));
    return make_uint4(d0, d1, d2, d3);
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

static __device__ __forceinline__ void pmx4_add2(mma::y_t* out, u64 off, float v0, float v1) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 pk = mma::f32x2_to_bf16x2(v0, v1);
    u16* p = reinterpret_cast<u16*>(out) + off;
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(pk) : "memory");
#else
    mma::store_y(out, off, v0);
    mma::store_y(out, off + 1ull, v1);
#endif
#else
    float* p = reinterpret_cast<float*>(out) + off;
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v0) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p + 1u), "f"(v1) : "memory");
#endif
}

static __device__ __forceinline__ void pmx4_ld_safe(u32* dst4, const u8* w, u64 off, u64 w_total) {
    if (off + 16ull <= w_total) {
        *reinterpret_cast<uint4*>(dst4) = pmx4_ld4(w + off);
        return;
    }
    u32 v[4] = {0u, 0u, 0u, 0u};
    u32 rem = (off < w_total) ? static_cast<u32>(w_total - off) : 0u;
#pragma unroll 1
    for (u32 j = 0u; j < rem; j++) {
        v[j >> 2u] |= u32(__ldg(w + off + u64(j))) << ((j & 3u) << 3u);
    }
    *reinterpret_cast<uint4*>(dst4) = make_uint4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ uint4 pmx4_ld_chunk(
    const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    u32 n_vec = (align_rem + nb * 17u + 15u) >> 4u;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (lane < n_vec) {
        pmx4_ld_safe(reinterpret_cast<u32*>(&v), w, base_a + (u64(lane) << 4u), w_total);
    }
    return v;
}

static __device__ __forceinline__ void pmx4_stage_blks(
    u32* sm_u32, const u8* w, u64 chunk_off, u64 w_total, u32 nb, u32 lane, u32& align_rem) {
    align_rem = static_cast<u32>(chunk_off & 15ull);
    u64 base_a = chunk_off - u64(align_rem);
    u32 n_vec = (align_rem + nb * 17u + 15u) >> 4u;
    if (lane < n_vec) pmx4_ld_safe(sm_u32 + (lane << 2u), w, base_a + (u64(lane) << 4u), w_total);
}

static __device__ __forceinline__ u32 pmx4_sm_u32(const u32* s, u32 wi, u32 sh) {
    return sh ? __funnelshift_r(s[wi], s[wi + 1u], sh) : s[wi];
}

static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    w0 = make_float4(mma::f16_to_f32(h0 & 0xFFFFu), mma::f16_to_f32(h0 >> 16u),
                     mma::f16_to_f32(h1 & 0xFFFFu), mma::f16_to_f32(h1 >> 16u));
    w1 = make_float4(mma::f16_to_f32(h2 & 0xFFFFu), mma::f16_to_f32(h2 >> 16u),
                     mma::f16_to_f32(h3 & 0xFFFFu), mma::f16_to_f32(h3 >> 16u));
#else
    u32 h04 = ((q & 0x00080008u) << 12u) | ((q & 0x00070007u) << 9u);
    u32 q1 = q >> 4u;
    u32 h15 = ((q1 & 0x00080008u) << 12u) | ((q1 & 0x00070007u) << 9u);
    u32 q2 = q >> 8u;
    u32 h26 = ((q2 & 0x00080008u) << 12u) | ((q2 & 0x00070007u) << 9u);
    u32 q3 = q >> 12u;
    u32 h37 = ((q3 & 0x00080008u) << 12u) | ((q3 & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h04) : "r"(h04), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h15) : "r"(h15), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h26) : "r"(h26), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h37) : "r"(h37), "r"(0x74007400u));
    w0 = make_float4(mma::f16_to_f32(h04 & 0xFFFFu), mma::f16_to_f32(h15 & 0xFFFFu),
                     mma::f16_to_f32(h26 & 0xFFFFu), mma::f16_to_f32(h37 & 0xFFFFu));
    w1 = make_float4(mma::f16_to_f32(h04 >> 16u), mma::f16_to_f32(h15 >> 16u),
                     mma::f16_to_f32(h26 >> 16u), mma::f16_to_f32(h37 >> 16u));
#endif
}

static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b) {
#if defined(X_BF16)
    uint4 h = *reinterpret_cast<const uint4*>(p);
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
    a = *reinterpret_cast<const float4*>(p);
    b = *reinterpret_cast<const float4*>(p + 4u);
#endif
}

static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb) {
    float d = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, w0.w * xa.w)));
    return fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, d))));
}

static __device__ __forceinline__ float pmx4_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ float pmx4_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fmaxf(fminf(u, lim), -lim);
    }
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ u32 pmx4_bucket(u32 raw, u32 first, u32 count) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

template <u32 W>
static __device__ __forceinline__ void pmx4_scan2(u32& a, u32& b, u32 lane) {
#pragma unroll
    for (u32 off = 1u; off < W; off <<= 1u) {
        u32 pa = __shfl_up_sync(0xFFFFFFFFu, a, off);
        u32 pb = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) { a += pa; b += pb; }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x,
    const u64 x_off[NR], const u8* wg, const u8* wu, u64 w_row, u32 count, u32 stride, u32 k,
    u32 lane) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = w_row * row_bytes;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* g8 = reinterpret_cast<const u8*>(sm_g);
    const u8* u8p = reinterpret_cast<const u8*>(sm_u);
    u32 rg = 0u, ru = 0u, nrg = 0u, nru = 0u;
    u32 nb0 = min(16u, k_blks);
    uint4 pg = pmx4_ld_chunk(wg, row_off, w_total, nb0, lane, rg);
    uint4 pu = pmx4_ld_chunk(wu, row_off, w_total, nb0, lane, ru);
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
        u32 nb = min(16u, k_blks - b0);
        if (lane < 18u) {
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg;
            *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
        }
        __syncwarp();
        if (b0 + 16u < k_blks) {
            u32 nnb = min(16u, k_blks - (b0 + 16u));
            u64 ncoff = row_off + u64(b0 + 16u) * 17ull;
            pg = pmx4_ld_chunk(wg, ncoff, w_total, nnb, lane, nrg);
            pu = pmx4_ld_chunk(wu, ncoff, w_total, nnb, lane, nru);
        }
#pragma unroll
        for (u32 step = 0u; step < 2u; step++) {
            u32 bi = step * 8u + lb;
            if (bi < nb) {
                u32 go = rg + bi * 17u, uo = ru + bi * 17u;
                float sg = pmx4_e8m0(g8[go]), su = pmx4_e8m0(u8p[uo]);
                u32 gq_o = go + sub_off, uq_o = uo + sub_off;
                u32 gq = pmx4_sm_u32(sm_g, gq_o >> 2u, (gq_o & 3u) << 3u);
                u32 uq = pmx4_sm_u32(sm_u, uq_o >> 2u, (uq_o & 3u) << 3u);
                float4 wg0, wg1, wu0, wu1;
                pmx4_decode8_raw(gq, wg0, wg1);
                pmx4_decode8_raw(uq, wu0, wu1);
                u64 col = (u64(b0 + step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) {
                    float4 xa, xb;
                    pmx4_ld_x8(x + x_off[r] + col, xa, xb);
                    acc_g[r] = fmaf(sg, pmx4_dot8(wg0, wg1, xa, xb), acc_g[r]);
                    acc_u[r] = fmaf(su, pmx4_dot8(wu0, wu1, xa, xb), acc_u[r]);
                }
            }
        }
        rg = nrg;
        ru = nru;
        __syncwarp();
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_finish(
    u32* sm_g, u32* sm_u, const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out,
    const u32* order, u32 start, u32 n, u32 k, u64 w_row, u32 count, u32 stride, u32 repeat,
    float lim, u32 col, u32 lane) {
    u32 rids[NR];
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u32 row = order[start + r];
        rids[r] = row;
        x_off[r] = u64(row / repeat) * u64(k);
    }
    float acc_g[NR], acc_u[NR];
    pmx4_gu_accum<NR>(acc_g, acc_u, sm_g, sm_u, x, x_off, wg, wu, w_row, count, stride, k, lane);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float g = pmx4_warp_sum(acc_g[r]);
        float u = pmx4_warp_sum(acc_u[r]);
        if (lane == 0u) mma::store_y(out, u64(rids[r]) * u64(n) + u64(col), pmx4_swiglu(g, u, lim));
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_finish(
    u32* sm, const mma::x_t* x, const u8* w, const void* gates, mma::y_t* out, const u32* order,
    u32 start, u32 n, u32 k, u64 w_row, u32 count, u32 stride, u32 top_k, u32 g_bf16, u32 col,
    u32 lane) {
    u32 rids[NR];
    u64 x_off[NR];
    float acc0[NR], acc1[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u32 p_idx = order[start + r];
        rids[r] = p_idx;
        x_off[r] = u64(p_idx) * u64(k);
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }
    u32 k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u64 row0_off = w_row * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    if (k_blks <= 18u) {
        u32 rem = static_cast<u32>(row0_off & 15ull);
        u64 base_a = row0_off - u64(rem);
        u32 rb32 = static_cast<u32>(row_bytes);
        u32 n_vec = (rem + (rb32 << 1u) + 15u) >> 4u;
        if (lane < n_vec) pmx4_ld_safe(sm + (lane << 2u), w, base_a + (u64(lane) << 4u), w_total);
        if (lane + 32u < n_vec) {
            pmx4_ld_safe(sm + ((lane + 32u) << 2u), w, base_a + (u64(lane + 32u) << 4u), w_total);
        }
        __syncwarp();
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            u32 bi = step * 8u + lb;
            if (bi < k_blks) {
                u32 bo0 = rem + bi * 17u, bo1 = bo0 + rb32;
                float sc0 = pmx4_e8m0(sm8[bo0]), sc1 = pmx4_e8m0(sm8[bo1]);
                u32 qo0 = bo0 + sub_off, qo1 = bo1 + sub_off;
                u32 q0 = pmx4_sm_u32(sm, qo0 >> 2u, (qo0 & 3u) << 3u);
                u32 q1 = pmx4_sm_u32(sm, qo1 >> 2u, (qo1 & 3u) << 3u);
                float4 w0a, w0b, w1a, w1b;
                pmx4_decode8_raw(q0, w0a, w0b);
                pmx4_decode8_raw(q1, w1a, w1b);
                u64 col_k = (u64(step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) {
                    float4 xa, xb;
                    pmx4_ld_x8(x + x_off[r] + col_k, xa, xb);
                    acc0[r] = fmaf(sc0, pmx4_dot8(w0a, w0b, xa, xb), acc0[r]);
                    acc1[r] = fmaf(sc1, pmx4_dot8(w1a, w1b, xa, xb), acc1[r]);
                }
            }
        }
        __syncwarp();
    } else {
        u64 row1_off = row0_off + row_bytes;
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
            u32 nb = min(16u, k_blks - b0);
            u32 rem0, rem1;
            pmx4_stage_blks(sm, w, row0_off + u64(b0) * 17ull, w_total, nb, lane, rem0);
            pmx4_stage_blks(sm + 80u, w, row1_off + u64(b0) * 17ull, w_total, nb, lane, rem1);
            __syncwarp();
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nb) {
                    u32 bo0 = rem0 + bi * 17u, bo1 = 320u + rem1 + bi * 17u;
                    float sc0 = pmx4_e8m0(sm8[bo0]), sc1 = pmx4_e8m0(sm8[bo1]);
                    u32 qo0 = bo0 + sub_off, qo1 = bo1 + sub_off;
                    u32 q0 = pmx4_sm_u32(sm, qo0 >> 2u, (qo0 & 3u) << 3u);
                    u32 q1 = pmx4_sm_u32(sm, qo1 >> 2u, (qo1 & 3u) << 3u);
                    float4 w0a, w0b, w1a, w1b;
                    pmx4_decode8_raw(q0, w0a, w0b);
                    pmx4_decode8_raw(q1, w1a, w1b);
                    u64 col_k = (u64(b0 + step * 8u) << 5u) + u64(lane << 3u);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        float4 xa, xb;
                        pmx4_ld_x8(x + x_off[r] + col_k, xa, xb);
                        acc0[r] = fmaf(sc0, pmx4_dot8(w0a, w0b, xa, xb), acc0[r]);
                        acc1[r] = fmaf(sc1, pmx4_dot8(w1a, w1b, xa, xb), acc1[r]);
                    }
                }
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float s0 = pmx4_warp_sum(acc0[r]);
        float s1 = pmx4_warp_sum(acc1[r]);
        if (lane == 0u) {
            u32 p_idx = rids[r];
            float gw = g_bf16
                           ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
                           : __ldg(static_cast<const float*>(gates) + p_idx);
            u32 tok = p_idx / top_k;
            pmx4_add2(out, u64(tok) * u64(n) + u64(col), s0 * gw, s1 * gw);
        }
    }
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 1
// Single-CTA expert grouper for BM=4 tiles.
extern "C" __global__ __launch_bounds__(PMX4_SORT_THREADS, 2) void ds41_pmx4_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 sh[2048];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += PMX4_SORT_THREADS) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        atomicAdd(counts + pmx4_bucket(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += PMX4_SORT_THREADS) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt_b = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
        pmx4_scan2<32u>(c_sc, t_sc, lane);
        if (lane == 31u) { wc_tot[warp] = c_sc; wt_tot[warp] = t_sc; }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u;
            u32 vt = (lane < 8u) ? wt_tot[lane] : 0u;
            pmx4_scan2<8u>(vc, vt, lane);
            if (lane < 8u) { wc_tot[lane] = vc; wt_tot[lane] = vt; }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * tbm;
                u32* d = tiles + 3u * (t_pre + i);
                d[0] = b; d[1] = c_pre + off; d[2] = min(tbm, c - off);
            }
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + PMX4_SORT_THREADS < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PMX4_SORT_THREADS) {
        order[atomicAdd(cursor + pmx4_bucket(ids[r], first, count), 1u)] = r;
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 2
// Direct warp-cooperative fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_gu(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* ids, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim) {
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][72];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][72];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 row = blockIdx.y, raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u64 w_row = u64(raw - first) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc_g[1], acc_u[1];
    pmx4_gu_accum<1u>(acc_g, acc_u, sm_g[warp], sm_u[warp], x, x_off, wg, wu, w_row, count, stride,
                      k, lane);
    float g = pmx4_warp_sum(acc_g[0]), u = pmx4_warp_sum(acc_u[0]);
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(g, u, lim));
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 3
// Expert-grouped BM=4 fused MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_grp(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim) {
    __shared__ __align__(16) u32 sm_g[PMX4_WARPS][72];
    __shared__ __align__(16) u32 sm_u[PMX4_WARPS][72];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (lane < nr) mma::store_y(out, u64(order[start + lane]) * u64(n) + u64(col), 0.0f);
        return;
    }
    u64 w_row = u64(e) * u64(stride) + u64(offset) + u64(col);
    if (nr == 1u) {
        pmx4_gu_finish<1u>(sm_g[warp], sm_u[warp], x, wg, wu, out, order, start, n, k, w_row,
                           count, stride, repeat, lim, col, lane);
    } else if (nr == 2u) {
        pmx4_gu_finish<2u>(sm_g[warp], sm_u[warp], x, wg, wu, out, order, start, n, k, w_row,
                           count, stride, repeat, lim, col, lane);
    } else if (nr == 3u) {
        pmx4_gu_finish<3u>(sm_g[warp], sm_u[warp], x, wg, wu, out, order, start, n, k, w_row,
                           count, stride, repeat, lim, col, lane);
    } else {
        pmx4_gu_finish<4u>(sm_g[warp], sm_u[warp], x, wg, wu, out, order, start, n, k, w_row,
                           count, stride, repeat, lim, col, lane);
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 4
// Fused MXFP4 down_proj + top-k weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dmix(
    const mma::x_t* x, const u8* w, const u32* ids, const void* gates, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 first, u32 g_bf16) {
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][88];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 tok = blockIdx.y, k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    u32* sm = sm_w[warp];
    const u8* sm8 = reinterpret_cast<const u8*>(sm);
    float tot = 0.0f;
    if (k_blks <= 18u) {
        auto find_next = [&](u32 from) -> u32 {
            for (u32 j = from; j < top_k; j++) {
                u32 r = ids[tok * top_k + j];
                if (r >= first && (r - first) < count) return j;
            }
            return top_k;
        };
        u32 ki = find_next(0u);
        if (ki < top_k) {
            u32 p_idx = tok * top_k + ki;
            u64 w_row = u64(ids[p_idx] - first) * u64(stride) + u64(offset) + u64(col);
            u32 rem = 0u, nrem = 0u;
            uint4 cur = pmx4_ld_chunk(w, w_row * row_bytes, w_total, k_blks, lane, rem);
#pragma unroll 1
            while (ki < top_k) {
                if (lane < 21u) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = cur;
                __syncwarp();
                u32 nki = find_next(ki + 1u);
                if (nki < top_k) {
                    u32 np = tok * top_k + nki;
                    u64 nw = u64(ids[np] - first) * u64(stride) + u64(offset) + u64(col);
                    cur = pmx4_ld_chunk(w, nw * row_bytes, w_total, k_blks, lane, nrem);
                }
                float gw = g_bf16
                               ? __uint_as_float(u32(static_cast<const u16*>(gates)[p_idx]) << 16u)
                               : static_cast<const float*>(gates)[p_idx];
                const mma::x_t* xp = x + u64(p_idx) * u64(k);
                float acc = 0.0f;
#pragma unroll
                for (u32 step = 0u; step < 3u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < k_blks) {
                        u32 bo = rem + bi * 17u;
                        float sc = pmx4_e8m0(sm8[bo]);
                        u32 qo = bo + sub_off;
                        u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                        float4 w0, w1, xa, xb;
                        pmx4_decode8_raw(q, w0, w1);
                        pmx4_ld_x8(xp + (u64(step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
                    }
                }
                tot = fmaf(gw, pmx4_warp_sum(acc), tot);
                __syncwarp();
                ki = nki;
                p_idx = tok * top_k + ki;
                rem = nrem;
            }
        }
    } else {
#pragma unroll 1
        for (u32 ki = 0u; ki < top_k; ki++) {
            u32 p_idx = tok * top_k + ki;
            u32 raw = ids[p_idx];
            if (raw < first || (raw - first) >= count) continue;
            float gw = g_bf16 ? __uint_as_float(u32(static_cast<const u16*>(gates)[p_idx]) << 16u)
                              : static_cast<const float*>(gates)[p_idx];
            u64 w_row = u64(raw - first) * u64(stride) + u64(offset) + u64(col);
            u64 row_off = w_row * row_bytes;
            const mma::x_t* xp = x + u64(p_idx) * u64(k);
            float acc = 0.0f;
#pragma unroll 1
            for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
                u32 nb = min(16u, k_blks - b0);
                u32 rem;
                pmx4_stage_blks(sm, w, row_off + u64(b0) * 17ull, w_total, nb, lane, rem);
                __syncwarp();
#pragma unroll
                for (u32 step = 0u; step < 2u; step++) {
                    u32 bi = step * 8u + lb;
                    if (bi < nb) {
                        u32 bo = rem + bi * 17u;
                        float sc = pmx4_e8m0(sm8[bo]);
                        u32 qo = bo + sub_off;
                        u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                        float4 w0, w1, xa, xb;
                        pmx4_decode8_raw(q, w0, w1);
                        pmx4_ld_x8(xp + (u64(b0 + step * 8u) << 5u) + u64(lane << 3u), xa, xb);
                        acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
                    }
                }
                __syncwarp();
            }
            tot = fmaf(gw, pmx4_warp_sum(acc), tot);
        }
    }
    if (lane == 0u) mma::store_y(out, u64(tok) * u64(n) + u64(col), tot);
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 5
// Expert-grouped BM=4 MXFP4 down_proj + weighted mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_BLK) void ds41_pmx4_dgrp(
    const mma::x_t* x, const u8* w, const void* gates, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 max_tiles, u32 g_bf16) {
    if (top_k == 0u) {
        u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
#if defined(Y_BF16)
        u64 total_v4 = (u64(k) * n) >> 3u;
#else
        u64 total_v4 = (u64(k) * n) >> 2u;
#endif
        if (idx < total_v4) reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    __shared__ __align__(16) u32 sm_w[PMX4_WARPS][164];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 3u) + (warp << 1u);
    if (col >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    if (e == count) return;
    u32 start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    u64 w_row = u64(e) * u64(stride) + u64(offset) + u64(col);
    if (nr == 1u) {
        pmx4_dgrp_finish<1u>(sm_w[warp], x, w, gates, out, order, start, n, k, w_row, count, stride,
                             top_k, g_bf16, col, lane);
    } else if (nr == 2u) {
        pmx4_dgrp_finish<2u>(sm_w[warp], x, w, gates, out, order, start, n, k, w_row, count, stride,
                             top_k, g_bf16, col, lane);
    } else if (nr == 3u) {
        pmx4_dgrp_finish<3u>(sm_w[warp], x, w, gates, out, order, start, n, k, w_row, count, stride,
                             top_k, g_bf16, col, lane);
    } else {
        pmx4_dgrp_finish<4u>(sm_w[warp], x, w, gates, out, order, start, n, k, w_row, count, stride,
                             top_k, g_bf16, col, lane);
    }
}
#endif

#endif
