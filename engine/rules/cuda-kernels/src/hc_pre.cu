// Fused CUDA iHC pre-mix/head-mix and RMSNorm kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

#ifndef HC_PRE_THREADS
#define HC_PRE_THREADS 256u
#endif
#ifndef HC_PRE_MIN_BLOCKS
#define HC_PRE_MIN_BLOCKS 4
#endif
#ifndef HC_PRE_SLOTS
#define HC_PRE_SLOTS 3u
#endif
#ifndef HC_PRE_COUNT
#define HC_PRE_COUNT 4u
#endif

#if defined(TESSERA_CUDA)
#define HC_PRE_BOUNDS __launch_bounds__(HC_PRE_THREADS, HC_PRE_MIN_BLOCKS)

using namespace tessera;

namespace {

TESSERA_FN float hc_ld1(const void* p, u64 idx, u32 bf16) {
    return (bf16 != 0u) ? __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u)
                        : static_cast<const float*>(p)[idx];
}

TESSERA_FN void hc_st1(void* p, u64 idx, u32 bf16, float v) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float4 hc_u2_f4(uint2 u) {
    return make_float4(
        __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
        __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
}

TESSERA_FN uint2 hc_f4_u2(float4 v) {
    return make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w));
}

TESSERA_FN float4 hc_ld4(const void* p, u64 idx, u32 bf16) {
    if (bf16 == 0u) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
    return hc_u2_f4(*reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx));
}

TESSERA_FN float4 hc_ld4_s(const void* p, u64 idx, u32 bf16) {
#if defined(HC_PRE_STREAM)
    if (bf16 == 0u) return __ldcs(reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx));
    return hc_u2_f4(__ldcs(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx)));
#else
    return hc_ld4(p, idx, bf16);
#endif
}

TESSERA_FN void hc_st4(void* p, u64 idx, u32 bf16, float4 v) {
    if (bf16 != 0u) *reinterpret_cast<uint2*>(static_cast<u16*>(p) + idx) = hc_f4_u2(v);
    else *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = v;
}

TESSERA_FN float4 hc_mix4(
    const void* __restrict__ hyper, u64 row_h, u64 col, u32 dim, u32 hb, const float* sp) {
    if constexpr (HC_PRE_COUNT == 4u) {
        u64 b = row_h + col;
        float4 h0 = hc_ld4_s(hyper, b, hb);
        float4 h1 = hc_ld4_s(hyper, b + u64(dim), hb);
        float4 h2 = hc_ld4_s(hyper, b + u64(dim) * 2ull, hb);
        float4 h3 = hc_ld4_s(hyper, b + u64(dim) * 3ull, hb);
        float p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3];
        return make_float4(
            fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))),
            fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
            fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))),
            fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
    } else {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 c = 0u; c < HC_PRE_COUNT; c++) {
            float p = sp[c];
            float4 h = hc_ld4_s(hyper, row_h + u64(c) * u64(dim) + col, hb);
            a.x = fmaf(p, h.x, a.x);
            a.y = fmaf(p, h.y, a.y);
            a.z = fmaf(p, h.z, a.z);
            a.w = fmaf(p, h.w, a.w);
        }
        return a;
    }
}

TESSERA_FN float hc_blk_sum(float v, float* sm, u32 warp, u32 lane) {
    constexpr u32 WARPS = HC_PRE_THREADS >> 5u;
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (lane == 0u) sm[warp] = v;
    __syncthreads();
    float tot = (lane < WARPS) ? sm[lane] : 0.0f;
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
    return tot;
}

TESSERA_FN float hc_blk_max(float v, float* sm, u32 warp, u32 lane) {
    constexpr u32 WARPS = HC_PRE_THREADS >> 5u;
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (lane == 0u) sm[warp] = v;
    __syncthreads();
    float mx = (lane < WARPS) ? sm[lane] : 0.0f;
    __syncthreads();
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    return mx;
}

TESSERA_FN float hc_v4_max(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

TESSERA_FN float hc_v4_ss(float4 v, float s) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
}

template <bool CACHED>
TESSERA_FN float hc_pre_inv(
    float ss, const float4 (&acc)[HC_PRE_SLOTS], const void* __restrict__ hyper, u64 row_h,
    u32 dim, u32 d4, u32 hb, const float* sp, u32 tid, float norm_eps, float* sm, u32 warp,
    u32 lane) {
    float tot = hc_blk_sum(ss, sm, warp, lane);
    if (isfinite(tot)) return rsqrtf(tot / float(dim) + norm_eps);
    __syncthreads();
    float am = 0.0f;
    if constexpr (CACHED) {
#pragma unroll
        for (u32 s = 0u; s < HC_PRE_SLOTS; s++) {
            if (tid + s * HC_PRE_THREADS < d4) am = fmaxf(am, hc_v4_max(acc[s]));
        }
    } else {
        for (u32 j = tid; j < d4; j += HC_PRE_THREADS) {
            am = fmaxf(am, hc_v4_max(hc_mix4(hyper, row_h, u64(j) << 2u, dim, hb, sp)));
        }
    }
    float amax = hc_blk_max(am, sm, warp, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrtf(tot / float(dim) + norm_eps);
    float ia = 1.0f / amax, sc = 0.0f;
    if constexpr (CACHED) {
#pragma unroll
        for (u32 s = 0u; s < HC_PRE_SLOTS; s++) {
            if (tid + s * HC_PRE_THREADS < d4) {
                float4 q = make_float4(acc[s].x * ia, acc[s].y * ia, acc[s].z * ia, acc[s].w * ia);
                sc = hc_v4_ss(q, sc);
            }
        }
    } else {
        for (u32 j = tid; j < d4; j += HC_PRE_THREADS) {
            float4 v = hc_mix4(hyper, row_h, u64(j) << 2u, dim, hb, sp);
            float4 q = make_float4(v.x * ia, v.y * ia, v.z * ia, v.w * ia);
            sc = hc_v4_ss(q, sc);
        }
    }
    return rsqrtf(hc_blk_sum(sc, sm, warp, lane) / float(dim) + norm_eps * ia * ia) * ia;
}

template <bool HAS_POST>
TESSERA_FN void hc_pre_body(
    const void* __restrict__ hyper, const void* __restrict__ mixes,
    const void* __restrict__ scale, const void* __restrict__ base,
    const void* __restrict__ gain, void* __restrict__ out, void* __restrict__ post_out,
    u32 rows, u32 dim,
    float pre_eps, float post_mag, float post_eps, float norm_eps, u32 mask) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 hb = mask & 1u, mx_b = (mask >> 1u) & 1u, sc_b = (mask >> 2u) & 1u;
    u32 bs_b = (mask >> 3u) & 1u, gb = (mask >> 4u) & 1u, ob = (mask >> 5u) & 1u;
    u32 po_b = (mask >> 6u) & 1u;

    __shared__ float sm[HC_PRE_THREADS >> 5u], sp[HC_PRE_COUNT];
    u64 m_row = u64(row) * u64(HAS_POST ? (HC_PRE_COUNT << 1u) : HC_PRE_COUNT);
    float s0 = hc_ld1(scale, 0ull, sc_b);
    for (u32 t = tid; t < HC_PRE_COUNT; t += HC_PRE_THREADS) {
        float z = fmaf(hc_ld1(mixes, m_row + u64(t), mx_b), s0, hc_ld1(base, u64(t), bs_b));
        sp[t] = 1.0f / (1.0f + expf(-z)) + pre_eps;
    }
    if constexpr (HAS_POST) {
        float s1 = hc_ld1(scale, 1ull, sc_b);
        u64 p_row = u64(row) * u64(HC_PRE_COUNT);
        for (u32 t = tid; t < HC_PRE_COUNT; t += HC_PRE_THREADS) {
            u32 idx = HC_PRE_COUNT + t;
            float z = fmaf(hc_ld1(mixes, m_row + u64(idx), mx_b), s1, hc_ld1(base, u64(idx), bs_b));
            float sig = 1.0f / (1.0f + expf(-z));
            hc_st1(post_out, p_row + u64(t), po_b, fmaf(sig, post_mag, post_eps));
        }
    }
    __syncthreads();

    u32 d4 = dim >> 2u;
    u64 row_h = u64(row) * u64(HC_PRE_COUNT) * u64(dim);
    u64 row_o = u64(row) * u64(dim);

    if (d4 <= HC_PRE_SLOTS * HC_PRE_THREADS) {
        float4 acc[HC_PRE_SLOTS];
        float ss = 0.0f;
#pragma unroll
        for (u32 s = 0u; s < HC_PRE_SLOTS; s++) {
            u32 j = tid + s * HC_PRE_THREADS;
            if (j < d4) {
                acc[s] = hc_mix4(hyper, row_h, u64(j) << 2u, dim, hb, sp);
                ss = hc_v4_ss(acc[s], ss);
            }
        }
        float inv = hc_pre_inv<true>(
            ss, acc, hyper, row_h, dim, d4, hb, sp, tid, norm_eps, sm, warp, lane);
#pragma unroll
        for (u32 s = 0u; s < HC_PRE_SLOTS; s++) {
            u32 j = tid + s * HC_PRE_THREADS;
            if (j < d4) {
                u64 col = u64(j) << 2u;
                float4 g = hc_ld4(gain, col, gb);
                float4 v = acc[s];
                hc_st4(out, row_o + col, ob,
                    make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w));
            }
        }
        return;
    }

    float4 unused[HC_PRE_SLOTS];
    float ss = 0.0f;
    for (u32 j = tid; j < d4; j += HC_PRE_THREADS) {
        ss = hc_v4_ss(hc_mix4(hyper, row_h, u64(j) << 2u, dim, hb, sp), ss);
    }
    float inv = hc_pre_inv<false>(
        ss, unused, hyper, row_h, dim, d4, hb, sp, tid, norm_eps, sm, warp, lane);
    for (u32 j = tid; j < d4; j += HC_PRE_THREADS) {
        u64 col = u64(j) << 2u;
        float4 v = hc_mix4(hyper, row_h, col, dim, hb, sp);
        float4 g = hc_ld4(gain, col, gb);
        hc_st4(out, row_o + col, ob,
            make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w));
    }
}

}  // namespace

extern "C" __global__ HC_PRE_BOUNDS void tessera_hc_pre_norm(
    const void* __restrict__ hyper, const void* __restrict__ mixes,
    const void* __restrict__ scale, const void* __restrict__ base,
    const void* __restrict__ gain, void* __restrict__ out, void* __restrict__ post_out,
    u32 rows, u32 dim,
    float pre_eps, float post_mag, float post_eps, float norm_eps, u32 mask) {
    hc_pre_body<true>(
        hyper, mixes, scale, base, gain, out, post_out, rows, dim,
        pre_eps, post_mag, post_eps, norm_eps, mask);
}

extern "C" __global__ HC_PRE_BOUNDS void tessera_hc_head_norm(
    const void* __restrict__ hyper, const void* __restrict__ mixes,
    const void* __restrict__ scale, const void* __restrict__ base,
    const void* __restrict__ gain, void* __restrict__ out,
    u32 rows, u32 dim, float pre_eps, float norm_eps, u32 mask) {
    hc_pre_body<false>(
        hyper, mixes, scale, base, gain, out, nullptr, rows, dim,
        pre_eps, 0.0f, 0.0f, norm_eps, mask);
}

#endif  // defined(TESSERA_CUDA)
