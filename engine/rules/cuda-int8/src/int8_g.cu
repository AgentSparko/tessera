// CUDA decode and Tensor-Core matmul for int8 group weights.

#include "prefill_util.cuh"

#ifndef I8G_G
#define I8G_G 64u
#endif

#ifndef I8G_WARPS
#define I8G_WARPS 4u
#endif

#ifndef I8G_RN
#define I8G_RN 4u
#endif

#ifndef I8G_SW
#define I8G_SW 8u
#endif

#ifndef I8G_MM_THREADS
#define I8G_MM_THREADS 256
#endif

#ifndef I8G_MM_BLK
#define I8G_MM_BLK 1
#endif

#ifndef I8G_FAST_PIPE
#define I8G_FAST_PIPE 1u
#endif

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 BLK = I8G_G + 2u;

TESSERA_FN float i8g_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Scales apply to group sums, so weights stay exact.
TESSERA_FN float i8g_scale(const u8* p) {
    return mma::f16_to_f32(*reinterpret_cast<const u16*>(p));
}

// Four codes at a 2-byte aligned `p`, unpacked to f32.
TESSERA_FN float4 i8g_load4(const u8* p) {
    u32 lo = *reinterpret_cast<const u16*>(p), hi = *reinterpret_cast<const u16*>(p + 2u);
    return make_float4(static_cast<float>(static_cast<signed char>(lo & 0xFFu)),
                       static_cast<float>(static_cast<signed char>(lo >> 8u)),
                       static_cast<float>(static_cast<signed char>(hi & 0xFFu)),
                       static_cast<float>(static_cast<signed char>(hi >> 8u)));
}

// Four codes at a 2-byte aligned `p`, dotted with `x`.
TESSERA_FN float i8g_dot4(const u8* p, float4 x) {
    u32 lo = *reinterpret_cast<const u16*>(p), hi = *reinterpret_cast<const u16*>(p + 2u);
    float d = static_cast<float>(static_cast<signed char>(lo & 0xFFu)) * x.x;
    d = fmaf(static_cast<float>(static_cast<signed char>(lo >> 8u)), x.y, d);
    d = fmaf(static_cast<float>(static_cast<signed char>(hi & 0xFFu)), x.z, d);
    return fmaf(static_cast<float>(static_cast<signed char>(hi >> 8u)), x.w, d);
}

// Decode: one warp reads RN rows, eight blocks a step.
template <u32 MT, u32 RN>
TESSERA_FN void i8g_mv(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {
    constexpr u32 CHB = 8u * BLK, CHV = CHB / 16u, TOT = RN * CHV, PER = (TOT + 31u) / 32u;
    constexpr u32 SPAN = I8G_G / 4u;
    __shared__ __align__(16) u8 sm[I8G_WARPS][RN * CHB];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 r0 = (blockIdx.x * I8G_WARPS + warp) * RN;
    if (r0 >= n) return;
    u64 row_bytes = u64(k / I8G_G) * BLK;
    u32 chunks = k / (8u * I8G_G);
    u8* buf = sm[warp];
    uint4 cur[PER];
    auto fetch = [&](u32 ch) {
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            u32 idx = lane + 32u * i;
            if (idx >= TOT) continue;
            u32 row = min(r0 + idx / CHV, n - 1u);
            const u8* src = w + u64(row) * row_bytes + u64(ch) * CHB + (idx % CHV) * 16u;
            cur[i] = __ldg(reinterpret_cast<const uint4*>(src));
        }
    };
    float acc[MT][RN] = {};
    u32 blk = lane >> 2u, q = lane & 3u;
    fetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        __syncwarp();
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            u32 idx = lane + 32u * i;
            if (idx < TOT) *reinterpret_cast<uint4*>(buf + idx * 16u) = cur[i];
        }
        __syncwarp();
        if (ch + 1u < chunks) fetch(ch + 1u);
        u64 base = u64(ch) * 8u * I8G_G + blk * I8G_G + q * SPAN;
        float part[MT][RN] = {};
#if I8G_FAST_PIPE && !defined(X_BF16)
        constexpr bool HOIST_W = (MT >= 8u && I8G_G == 32u);
#else
        constexpr bool HOIST_W = false;
#endif
        if constexpr (HOIST_W) {
#pragma unroll
            for (u32 e = 0u; e < SPAN; e += 4u) {
                float4 xv[MT];
#pragma unroll
                for (u32 mi = 0u; mi < MT; mi++) {
                    xv[mi] = mi < m ? mma::load_x4(x + u64(mi) * k + base + e)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                u32 woff = blk * BLK + 2u + q * SPAN + e;
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    float4 wv = i8g_load4(buf + r * CHB + woff);
#pragma unroll
                    for (u32 mi = 0u; mi < MT; mi++) {
                        float p = fmaf(wv.x, xv[mi].x, part[mi][r]);
                        p = fmaf(wv.y, xv[mi].y, p);
                        p = fmaf(wv.z, xv[mi].z, p);
                        part[mi][r] = fmaf(wv.w, xv[mi].w, p);
                    }
                }
            }
        } else {
#pragma unroll
            for (u32 e = 0u; e < SPAN; e += 4u) {
#pragma unroll
                for (u32 mi = 0u; mi < MT; mi++) {
                    float4 xv = mi < m ? mma::load_x4(x + u64(mi) * k + base + e)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (u32 r = 0u; r < RN; r++) {
                        part[mi][r] += i8g_dot4(buf + r * CHB + blk * BLK + 2u + q * SPAN + e, xv);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float sc = i8g_scale(buf + r * CHB + blk * BLK);
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) acc[mi][r] = fmaf(sc, part[mi][r], acc[mi][r]);
        }
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
#pragma unroll
        for (u32 mi = 0u; mi < MT; mi++) {
            float v = i8g_warp_sum(acc[mi][r]);
            if (lane == 0u && mi < m && r0 + r < n) mma::store_y(y, u64(mi) * n + r0 + r, v);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Matmul tile: 128 rows, 128 outputs, 128 inputs a stage.
constexpr u32 CB = 128u + 256u / I8G_G;
// Copies start 8-byte aligned, so rows may shift by 4.
constexpr u32 RS = (CB % 8u == 0u) ? CB : (CB + 11u) / 8u * 8u;
// Raw x words one thread stages per sx slice.
constexpr u32 I8G_STAGES = I8G_FAST_PIPE ? 2u : 1u;
constexpr u32 SX_W = I8G_FAST_PIPE ? 32u : 64u;
constexpr u32 XV = sizeof(mma::x_t) * (I8G_FAST_PIPE ? 2u : 4u);

union alignas(16) i8g_smem {
    struct {
        u8 sw[I8G_STAGES][128][RS];
        u32 sx[128][SX_W];
    } k;
    float out[64][132];
};

// Two codes times a scale as f16x2, via exponent 1024.
TESSERA_FN u32 i8g_f16x2(const u8* p, u32 s2) {
    u32 v = *reinterpret_cast<const u16*>(p) ^ 0x8080u, out;
    v = __byte_perm(v, 0x64646464u, 0x4140u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(s2));
    return out;
}

TESSERA_FN u32 i8g_scale2(const u8* p) {
    u32 s = *reinterpret_cast<const u16*>(p);
    return s | (s << 16u);
}

// Starts copying one stage of 128 weight rows.
TESSERA_FN void i8g_load_w(u8 (*sw)[RS], const u8* w, u32 n0, u32 n, u64 row_bytes, u32 ch, u32 tid) {
#if I8G_FAST_PIPE
    if constexpr (CB % 8u == 0u) {
        constexpr u32 V = RS / 8u;
        for (u32 i = tid; i < 128u * V; i += 256u) {
            u32 nr = i / V, lo = (i % V) * 8u;
            if (n0 + nr >= n) continue;
            matmul::cp8(&sw[nr][lo], w + u64(n0 + nr) * row_bytes + u64(ch) * CB + lo, true);
        }
        matmul::cp_commit();
        return;
    }
#endif
    for (u32 i = tid; i < 128u * (RS / 8u); i += 256u) {
        u32 nr = i / (RS / 8u), lo = (i % (RS / 8u)) * 8u;
        u64 at = u64(n0 + nr) * row_bytes + u64(ch) * CB;
        u32 span = u32(at & 7u) + CB;
        if (n0 + nr >= n || lo >= span) continue;
        const u8* src = w + (at & ~7ull) + lo;
        if (lo + 8u <= span) matmul::cp8(&sw[nr][lo], src, true);
        else prefill_cp4(&sw[nr][lo], src, true);
    }
    matmul::cp_commit();
}

// One thread's raw inputs of x from `at`.
TESSERA_FN void i8g_fetch_x(uint4 (&xr)[XV], const mma::x_t* x, u32 r0, u32 m, u32 k, u32 at, u32 tid) {
    u32 r = tid >> 1u;
    constexpr u32 HALF_SH = I8G_FAST_PIPE ? 5u : 6u;
    const uint4* p = reinterpret_cast<const uint4*>(x + u64(r0 + r) * k + at + ((tid & 1u) << HALF_SH));
#pragma unroll
    for (u32 i = 0u; i < XV; i++) xr[i] = r0 + r < m ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
}

// Writes fetched x into the stage as swizzled f16.
TESSERA_FN void i8g_store_x(u32 (*sx)[SX_W], const uint4 (&xr)[XV], u32 tid) {
    u32 r = tid >> 1u;
    constexpr u32 NC = I8G_FAST_PIPE ? 4u : 8u;
    constexpr u32 CSH = I8G_FAST_PIPE ? 2u : 3u;
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        const mma::x_t* e = reinterpret_cast<const mma::x_t*>(xr) + c * 8u;
        float4 a = mma::load_x4(e), b = mma::load_x4(e + 4u);
        uint4 v = make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                             mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
        u32 chunk = ((tid & 1u) << CSH) + c;
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = v;
    }
}

// Stage slice: each warp makes 32 outputs for 64 rows.
template <u32 K0, u32 NK>
TESSERA_FN void i8g_stage(const u8 (*sw)[RS], const u32 (*sx)[SX_W], const u32 (&sh)[2][2],
                          u32 n_base, u32 m_base, u32 lane, float (&acc)[2][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo[2];
    const u8* hi[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 sh0 = (I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][0];
        u32 sh1 = (I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][1];
        lo[ni] = sw[n_base + (ni << 4u) + g] + sh0;
        hi[ni] = sw[n_base + (ni << 4u) + g + 8u] + sh1;
    }
    u32 s_lo[2], s_hi[2];
#pragma unroll
    for (u32 kl = 0u; kl < NK; kl++) {
        u32 kk = K0 + kl;
        u32 fb[8][2];
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 mr = m_base + (h << 4u) + lb_row, f[4];
            lu_ldm4(f, &sx[mr][((((kl << 1u) | lb_half)) ^ (mr & 7u)) << 2u]);
            fb[h * 2u][0] = f[0]; fb[h * 2u][1] = f[1];
            fb[h * 2u + 1u][0] = f[2]; fb[h * 2u + 1u][1] = f[3];
        }
        u32 c = (kk << 4u) + (t << 1u), sb = c / I8G_G * BLK;
        u32 b0 = sb + 2u + c % I8G_G, b1 = b0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            if (!I8G_FAST_PIPE || kl == 0u || (kk & ((I8G_G >> 4u) - 1u)) == 0u) {
                s_lo[ni] = i8g_scale2(lo[ni] + sb);
                s_hi[ni] = i8g_scale2(hi[ni] + sb);
            }
            u32 a[4] = {i8g_f16x2(lo[ni] + b0, s_lo[ni]), i8g_f16x2(hi[ni] + b0, s_hi[ni]),
                        i8g_f16x2(lo[ni] + b1, s_lo[ni]), i8g_f16x2(hi[ni] + b1, s_hi[ni])};
#pragma unroll
            for (u32 mi = 0u; mi < 8u; mi++) mma::mma_m16n8k16(acc[ni][mi], a, fb[mi]);
        }
    }
}

TESSERA_FN void i8g_mm(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k,
                       i8g_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp & 3u, wm = warp >> 2u;
    u32 bx, by;
    matmul::swizzle((n + 127u) >> 7u, (m + 127u) >> 7u, blockIdx.x, blockIdx.y, bx, by, I8G_SW);
    u32 n0 = bx << 7u, r0 = by << 7u;
    u32 n_base = wn << 5u, m_base = wm << 6u, chunks = k >> 7u;
    u64 row_bytes = u64(chunks) * CB;
    float acc[2][8][4] = {};
    uint4 xr[XV];
    u32 row_sh[2][2] = {};
    if constexpr (CB % 8u != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u64 row = n0 + n_base + ((i >> 1u) << 4u) + (lane >> 2u) + ((i & 1u) << 3u);
            row_sh[i >> 1u][i & 1u] = u32((row * row_bytes) & 7u);
        }
    }
    auto calc_sh = [&](u32 ch, u32 (&sh)[2][2]) {
        if constexpr (CB % 8u != 0u) {
            u32 ch_sh = u32((u64(ch) * CB) & 7u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) sh[i >> 1u][i & 1u] = (row_sh[i >> 1u][i & 1u] + ch_sh) & 7u;
        }
    };
    constexpr bool FAST = (I8G_FAST_PIPE != 0u);
    if constexpr (FAST) i8g_load_w(sm.k.sw[0], w, n0, n, row_bytes, 0u, tid);
    i8g_fetch_x(xr, x, r0, m, k, 0u, tid);
    for (u32 ch = 0u; ch < chunks; ch++) {
        u32 cur = FAST ? (ch & 1u) : 0u;
        if constexpr (!FAST) i8g_load_w(sm.k.sw[0], w, n0, n, row_bytes, ch, tid);
        i8g_store_x(sm.k.sx, xr, tid);
        if constexpr (FAST) {
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 64u, tid);
        } else if (ch + 1u < chunks) {
            i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
        }
        matmul::cp_wait0();
        prim::block_sync();
        if constexpr (FAST) {
            if (ch + 1u < chunks) i8g_load_w(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
        }
        u32 sh[2][2] = {};
        calc_sh(ch, sh);
        i8g_stage<0u, FAST ? 4u : 8u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
        prim::block_sync();
        if constexpr (FAST) {
            i8g_store_x(sm.k.sx, xr, tid);
            if (ch + 1u < chunks) i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
            prim::block_sync();
            i8g_stage<4u, 4u>(sm.k.sw[cur], sm.k.sx, sh, n_base, m_base, lane, acc);
            if (ch + 1u < chunks) prim::block_sync();
        }
    }
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, 0u, false>(
        sm.out, acc, nullptr, nullptr, y, m, n, r0, n0, 0u, wm << 1u, n_base, lane >> 2u,
        lane & 3u, tid >> 5u, (tid & 31u) << 2u, 0u);
}

#endif

}  // namespace

#define I8G_MV(NAME, MT, BLK)                                                                    \
    extern "C" __global__ __launch_bounds__(I8G_WARPS * 32u, BLK) void NAME(                     \
        const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {                      \
        i8g_mv<MT, I8G_RN>(x, w, y, m, n, k);                                                    \
    }

I8G_MV(tessera_i8g_mv_r1, 1u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r2, 2u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r4, 4u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r8, 8u, 8u / I8G_WARPS)
#undef I8G_MV

extern "C" __global__ __launch_bounds__(I8G_MM_THREADS, I8G_MM_BLK) void tessera_i8g_mm(
    const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) u8 raw_smem[];
    i8g_mm(x, w, y, m, n, k, *reinterpret_cast<i8g_smem*>(raw_smem));
#else
    (void)x; (void)w; (void)y; (void)m; (void)n; (void)k;
#endif
}

#endif
