// CUDA decode and Tensor-Core matmul for int8 group weights.

#include "prefill_util.cuh"
#include "int8_g_a8.cuh"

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

#ifndef I8G_MV_STREAM
#define I8G_MV_STREAM 0u
#endif

#ifndef I8G_SM_WARPS
#define I8G_SM_WARPS 4u
#endif

#ifndef I8G_SM_BLK
#define I8G_SM_BLK 1
#endif

#ifndef I8G_SM_CS
#define I8G_SM_CS 0u
#endif

#ifndef I8G_SM_HALF_X
#define I8G_SM_HALF_X 0u
#endif

#ifndef I8G_TAIL
#define I8G_TAIL 0
#endif

#ifndef I8G_A8
#define I8G_A8 0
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

// Loads 16 bytes from any 2-byte aligned address.
TESSERA_FN uint4 i8g_load_u4(const u8* p) {
    u64 a = reinterpret_cast<u64>(p);
    if ((a & 15ull) == 0ull) return __ldg(reinterpret_cast<const uint4*>(p));
    if ((a & 7ull) == 0ull) {
        const uint2* d = reinterpret_cast<const uint2*>(p);
        uint2 lo = __ldg(d), hi = __ldg(d + 1u);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    if ((a & 3ull) == 0ull) {
        const u32* q = reinterpret_cast<const u32*>(p);
        return make_uint4(__ldg(q), __ldg(q + 1u), __ldg(q + 2u), __ldg(q + 3u));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    u32 h0 = __ldg(h), h1 = __ldg(h + 1u), h2 = __ldg(h + 2u), h3 = __ldg(h + 3u);
    u32 h4 = __ldg(h + 4u), h5 = __ldg(h + 5u), h6 = __ldg(h + 6u), h7 = __ldg(h + 7u);
    return make_uint4(h0 | (h1 << 16u), h2 | (h3 << 16u), h4 | (h5 << 16u), h6 | (h7 << 16u));
}

// Decode: one warp reads RN rows, eight blocks a step.
template <u32 MT, u32 RN, bool SPLIT>
TESSERA_FN void i8g_mv(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,
                       float* part, u32* cnt) {
    constexpr u32 CHB = 8u * BLK, CHV = CHB / 16u, TOT = RN * CHV, PER = (TOT + 31u) / 32u;
    constexpr u32 SPAN = I8G_G / 4u;
    __shared__ __align__(16) u8 sm[I8G_WARPS][RN * CHB];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 nblk = (n + I8G_WARPS * RN - 1u) / (I8G_WARPS * RN);
    u32 bx = SPLIT ? (blockIdx.x % nblk) : blockIdx.x;
    u32 sp = SPLIT ? (blockIdx.x / nblk) : 0u;
    u32 r0 = (bx * I8G_WARPS + warp) * RN;
    if (!SPLIT && r0 >= n) return;
    u32 ng = k / I8G_G;
    u64 row_bytes = u64(ng) * BLK;
    u32 chunks = ng >> 3u;
    u32 ch0 = SPLIT ? (chunks * sp) / ks : 0u;
    u32 ch1 = SPLIT ? (chunks * (sp + 1u)) / ks : chunks;
#if I8G_TAIL
    u32 rem = ng & 7u;
    bool aligned = ((reinterpret_cast<u64>(w) | row_bytes) & 15ull) == 0ull;
#endif
    u8* buf = sm[warp];
    uint4 cur[PER];
    auto fetch = [&](u32 ch) {
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            u32 idx = lane + 32u * i;
            if (idx >= TOT) continue;
            u32 row = min(r0 + idx / CHV, n - 1u);
            const u8* src = w + u64(row) * row_bytes + u64(ch) * CHB + (idx % CHV) * 16u;
#if I8G_TAIL
            cur[i] = aligned ? __ldg(reinterpret_cast<const uint4*>(src)) : i8g_load_u4(src);
#elif I8G_MV_STREAM
            cur[i] = lu_ld_cs4(src);
#else
            cur[i] = __ldg(reinterpret_cast<const uint4*>(src));
#endif
        }
    };
    float acc[MT][RN] = {};
    u32 blk = lane >> 2u, q = lane & 3u;
    auto mv_accum = [&](u64 base) {
        float part_g[MT][RN] = {};
#if I8G_FAST_PIPE && !defined(X_BF16)
        constexpr bool HOIST_W = (MT >= 2u && (MT <= 4u || I8G_G == 32u));
#elif I8G_FAST_PIPE
        constexpr bool HOIST_W = (MT >= 2u && MT <= 4u);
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
                        float p = fmaf(wv.x, xv[mi].x, part_g[mi][r]);
                        p = fmaf(wv.y, xv[mi].y, p);
                        p = fmaf(wv.z, xv[mi].z, p);
                        part_g[mi][r] = fmaf(wv.w, xv[mi].w, p);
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
                        part_g[mi][r] +=
                            i8g_dot4(buf + r * CHB + blk * BLK + 2u + q * SPAN + e, xv);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float sc = i8g_scale(buf + r * CHB + blk * BLK);
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) acc[mi][r] = fmaf(sc, part_g[mi][r], acc[mi][r]);
        }
    };
    if (r0 < n) {
        if (ch0 < ch1) fetch(ch0);
        for (u32 ch = ch0; ch < ch1; ch++) {
            __syncwarp();
#pragma unroll
            for (u32 i = 0u; i < PER; i++) {
                u32 idx = lane + 32u * i;
                if (idx < TOT) *reinterpret_cast<uint4*>(buf + idx * 16u) = cur[i];
            }
            __syncwarp();
            if (ch + 1u < ch1) fetch(ch + 1u);
            mv_accum(u64(ch) * 8u * I8G_G + blk * I8G_G + q * SPAN);
        }
#if I8G_TAIL
        if (rem > 0u && (!SPLIT || sp + 1u == ks)) {
            u32 rem_h = (rem * BLK) >> 1u, tot_h = RN * rem_h;
            __syncwarp();
            for (u32 idx = lane; idx < tot_h; idx += 32u) {
                u32 ri = idx / rem_h, hi = idx % rem_h, row = min(r0 + ri, n - 1u);
                const u8* src = w + u64(row) * row_bytes + u64(chunks) * CHB + hi * 2u;
                *reinterpret_cast<u16*>(buf + ri * CHB + hi * 2u) =
                    __ldg(reinterpret_cast<const u16*>(src));
            }
            __syncwarp();
            if (blk < rem) mv_accum(u64(chunks) * 8u * I8G_G + blk * I8G_G + q * SPAN);
        }
#endif
    }
    if constexpr (!SPLIT) {
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) {
                float v = i8g_warp_sum(acc[mi][r]);
                if (lane == 0u && mi < m && r0 + r < n) {
                    mma::store_y(y, u64(mi) * n + r0 + r, v);
                }
            }
        }
        return;
    }
    u64 p_stride = u64(m) * n;
    if (r0 < n) {
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
#pragma unroll
            for (u32 mi = 0u; mi < MT; mi++) {
                float v = i8g_warp_sum(acc[mi][r]);
                if (lane == 0u && mi < m && r0 + r < n) {
                    part[u64(sp) * p_stride + u64(mi) * n + r0 + r] = v;
                }
            }
        }
    }
    __threadfence();
    prim::block_sync();
    if (threadIdx.x == 0u) {
        u32 last = (prim::fetch_add_gpu(cnt + bx, 1u) + 1u == ks) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + bx, 0u);
        *reinterpret_cast<u32*>(sm[0]) = last;
    }
    prim::block_sync();
    if (!*reinterpret_cast<u32*>(sm[0]) || r0 >= n) return;
    for (u32 r = 0u; r < RN; r++) {
        if (r0 + r >= n) continue;
        for (u32 mi = 0u; mi < MT; mi++) {
            if (mi >= m) continue;
            float sum = 0.0f;
            for (u32 s = lane; s < ks; s += 32u) {
                sum += part[u64(s) * p_stride + u64(mi) * n + r0 + r];
            }
            sum = i8g_warp_sum(sum);
            if (lane == 0u) mma::store_y(y, u64(mi) * n + r0 + r, sum);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Matmul tile: 128 rows, 128 outputs, 128 inputs a stage.
constexpr u32 CB = 128u + 256u / I8G_G;
// Copies start 8-byte aligned. Rows shift up to 6.
constexpr u32 RS = (!I8G_TAIL && CB % 8u == 0u) ? CB : (CB + 11u) / 8u * 8u;
// Raw x words one thread stages per sx slice.
constexpr u32 I8G_STAGES = I8G_FAST_PIPE ? 2u : 1u;
constexpr u32 SX_W = I8G_A8 ? 32u : (I8G_FAST_PIPE ? 32u : 64u);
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

// Starts copying one stage of weight rows.
template <u32 ROWS, u32 THREADS>
TESSERA_FN void i8g_load_w(u8 (*sw)[RS], const u8* w, u32 n0, u32 n, u64 row_bytes, u32 ch, u32 tid) {
#if I8G_TAIL
    u64 off = u64(ch) * CB;
    if (off + CB > row_bytes) {
        constexpr u32 H = CB >> 1u;
        u32 bytes = u32(row_bytes - off);
        for (u32 i = tid; i < ROWS * H; i += THREADS) {
            u32 nr = i / H, lo = (i % H) << 1u;
            u16 v = (n0 + nr < n && lo < bytes)
                        ? __ldg(reinterpret_cast<const u16*>(w + u64(n0 + nr) * row_bytes + off + lo))
                        : 0u;
            *reinterpret_cast<u16*>(&sw[nr][lo]) = v;
        }
        matmul::cp_commit();
        return;
    }
    constexpr u32 VT = RS / 8u;
    for (u32 i = tid; i < ROWS * VT; i += THREADS) {
        u32 nr = i / VT, lo = (i % VT) * 8u;
        u64 at = u64(n0 + nr) * row_bytes + off;
        if (n0 + nr >= n || lo >= u32(at & 7u) + CB) continue;
        matmul::cp8(&sw[nr][lo], w + (at & ~7ull) + lo, true);
    }
    matmul::cp_commit();
    return;
#endif
    constexpr u32 V = RS / 8u;
    if constexpr (CB % 8u == 0u) {
        for (u32 i = tid; i < ROWS * V; i += THREADS) {
            u32 nr = i / V, lo = (i % V) * 8u;
            if (n0 + nr >= n) continue;
            matmul::cp8(&sw[nr][lo], w + u64(n0 + nr) * row_bytes + u64(ch) * CB + lo, true);
        }
        matmul::cp_commit();
        return;
    }
    for (u32 i = tid; i < ROWS * V; i += THREADS) {
        u32 nr = i / V, lo = (i % V) * 8u;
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
    constexpr u32 EL = 16u / sizeof(mma::x_t);
    u32 col = at + ((tid & 1u) << HALF_SH);
    const uint4* p = reinterpret_cast<const uint4*>(x + u64(r0 + r) * k + col);
#pragma unroll
    for (u32 i = 0u; i < XV; i++) {
        bool ok = r0 + r < m && (!I8G_TAIL || col + i * EL < k);
        xr[i] = ok ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
    }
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
        u32 sh0 = (!I8G_TAIL && I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][0];
        u32 sh1 = (!I8G_TAIL && I8G_FAST_PIPE && CB % 8u == 0u) ? 0u : sh[ni][1];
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
    u32 n_base = wn << 5u, m_base = wm << 6u, chunks = (k + 127u) >> 7u;
    u64 row_bytes = I8G_TAIL ? u64(k / I8G_G) * BLK : u64(chunks) * CB;
    float acc[2][8][4] = {};
#if !I8G_A8
    uint4 xr[XV];
#endif
    u32 row_sh[2][2] = {};
    if constexpr (I8G_TAIL || CB % 8u != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u64 row = n0 + n_base + ((i >> 1u) << 4u) + (lane >> 2u) + ((i & 1u) << 3u);
            row_sh[i >> 1u][i & 1u] = u32((row * row_bytes) & 7u);
        }
    }
    auto calc_sh = [&](u32 ch, u32 (&sh)[2][2]) {
        if constexpr (I8G_TAIL || CB % 8u != 0u) {
            if (I8G_TAIL && u64(ch) * CB + CB > row_bytes) return;
            u32 ch_sh = u32((u64(ch) * CB) & 7u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) sh[i >> 1u][i & 1u] = (row_sh[i >> 1u][i & 1u] + ch_sh) & 7u;
        }
    };
    constexpr bool FAST = (I8G_FAST_PIPE != 0u);
#if I8G_A8
    u32 k_pad = chunks << 7u;
    const u8* xq = reinterpret_cast<const u8*>(x);
    const float* xs = reinterpret_cast<const float*>(xq + u64(m) * k_pad);
    uint4 axr[4];
    if constexpr (FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, 0u, tid);
    i8g_a8_fetch_x(axr, xq, r0, m, k_pad, 0u, tid);
    for (u32 ch = 0u; ch < chunks; ch++) {
        u32 cur = FAST ? (ch & 1u) : 0u;
        if constexpr (!FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, ch, tid);
        i8g_a8_store_x(sm.k.sx, axr, tid);
        if (ch + 1u < chunks) i8g_a8_fetch_x(axr, xq, r0, m, k_pad, (ch + 1u) << 7u, tid);
        matmul::cp_wait0();
        prim::block_sync();
        if constexpr (FAST) {
            if (ch + 1u < chunks) {
                i8g_load_w<128u, 256u>(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
            }
        }
        u32 sh[2][2] = {};
        calc_sh(ch, sh);
        i8g_a8_stage_mm<RS>(sm.k.sw[cur], 0u, sm.k.sx, sh, n_base, m_base, lane, acc);
        if (ch + 1u < chunks) prim::block_sync();
    }
    {
        u32 t = lane & 3u;
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) {
            u32 mr0 = r0 + m_base + (mi << 3u) + (t << 1u);
            float s0 = (mr0 < m) ? __ldg(xs + mr0) : 0.0f;
            float s1 = (mr0 + 1u < m) ? __ldg(xs + mr0 + 1u) : 0.0f;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                acc[ni][mi][0] *= s0; acc[ni][mi][1] *= s1;
                acc[ni][mi][2] *= s0; acc[ni][mi][3] *= s1;
            }
        }
    }
#else
    if constexpr (FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, 0u, tid);
    i8g_fetch_x(xr, x, r0, m, k, 0u, tid);
    for (u32 ch = 0u; ch < chunks; ch++) {
        u32 cur = FAST ? (ch & 1u) : 0u;
        if constexpr (!FAST) i8g_load_w<128u, 256u>(sm.k.sw[0], w, n0, n, row_bytes, ch, tid);
        i8g_store_x(sm.k.sx, xr, tid);
        if constexpr (FAST) {
            i8g_fetch_x(xr, x, r0, m, k, (ch << 7u) + 64u, tid);
        } else if (ch + 1u < chunks) {
            i8g_fetch_x(xr, x, r0, m, k, (ch + 1u) << 7u, tid);
        }
        matmul::cp_wait0();
        prim::block_sync();
        if constexpr (FAST) {
            if (ch + 1u < chunks) {
                i8g_load_w<128u, 256u>(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
            }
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
#endif
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, 0u, false>(
        sm.out, acc, nullptr, nullptr, y, m, n, r0, n0, 0u, wm << 1u, n_base, lane >> 2u,
        lane & 3u, tid >> 5u, (tid & 31u) << 2u, 0u);
}

// Small-M tile: MT rows, SM_N outputs, optional split-K.
constexpr u32 SM_W = I8G_SM_WARPS;
constexpr u32 SM_N = SM_W * 16u;
constexpr u32 SM_S = SM_N + 4u;

TESSERA_FN void i8g_st_cg4(float* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

TESSERA_FN float4 i8g_ld_cg4(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

constexpr u32 SM_SW_N = (I8G_SM_CS == 0u) ? 2u : 1u;
constexpr u32 SM_SW_S = (I8G_SM_CS == 2u) ? (2u * CB) : RS;
constexpr u32 SM_SX_W = I8G_SM_HALF_X ? 32u : 64u;

template <bool WIDE> struct i8g_cs_vec { using type = uint2; };
template <> struct i8g_cs_vec<true> { using type = uint4; };

template <u32 ROWS, u32 THREADS, bool WIDE>
TESSERA_FN void i8g_fetch_cs(
    typename i8g_cs_vec<WIDE>::type (&wr)[(ROWS * (WIDE ? (2u * CB / 16u) : (RS / 8u)) + THREADS - 1u) / THREADS],
    const u8* w, u32 n0, u32 n, u64 row_bytes, u32 ch, u32 tid) {
    constexpr u32 STEP = WIDE ? (2u * CB) : CB;
    constexpr u32 V = WIDE ? (2u * CB / 16u) : (RS / 8u);
    constexpr u32 PER = (ROWS * V + THREADS - 1u) / THREADS;
#pragma unroll
    for (u32 j = 0u; j < PER; j++) {
        u32 i = tid + j * THREADS;
        if (i >= ROWS * V) continue;
        u32 nr = i / V, lo = (i % V) * (WIDE ? 16u : 8u);
        if (n0 + nr < n) {
            const void* src = w + u64(n0 + nr) * row_bytes + u64(ch) * STEP + lo;
            if constexpr (WIDE) {
                uint4 v;
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
                wr[j] = v;
            } else {
                uint2 v;
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                             : "=r"(v.x), "=r"(v.y) : "l"(src));
                wr[j] = v;
            }
        }
    }
}

template <u32 ROWS, u32 THREADS, bool WIDE>
TESSERA_FN void i8g_store_cs(
    u8 (*sw)[SM_SW_S],
    const typename i8g_cs_vec<WIDE>::type (&wr)[(ROWS * (WIDE ? (2u * CB / 16u) : (RS / 8u)) + THREADS - 1u) / THREADS],
    u32 tid) {
    using vec_t = typename i8g_cs_vec<WIDE>::type;
    constexpr u32 V = WIDE ? (2u * CB / 16u) : (RS / 8u);
    constexpr u32 PER = (ROWS * V + THREADS - 1u) / THREADS;
#pragma unroll
    for (u32 j = 0u; j < PER; j++) {
        u32 i = tid + j * THREADS;
        if (i >= ROWS * V) continue;
        u32 nr = i / V, lo = (i % V) * (WIDE ? 16u : 8u);
        *reinterpret_cast<vec_t*>(&sw[nr][lo]) = wr[j];
    }
}

template <u32 MT, u32 RK_W>
union alignas(16) i8g_sm_buf {
    struct {
        u8 sw[SM_SW_N][SM_N][SM_SW_S];
        u32 sx[MT][I8G_A8 ? 32u : SM_SX_W];
    } k;
    float out[RK_W * MT][SM_S];
};

template <u32 MT, u32 THREADS>
TESSERA_FN void i8g_load_xs(u32 (*sx)[SM_SX_W], const mma::x_t* x, u32 r0, u32 m, u32 k, u32 at,
                            u32 tid) {
    constexpr u32 NC = SM_SX_W >> 2u;
    constexpr u32 NSH = I8G_SM_HALF_X ? 3u : 4u;
    for (u32 i = tid; i < MT * NC; i += THREADS) {
        u32 r = i >> NSH, chunk = i & (NC - 1u);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + r < m && (!I8G_TAIL || at + (chunk << 3u) < k)) {
            const mma::x_t* p = x + u64(r0 + r) * k + at + (chunk << 3u);
#if defined(X_BF16)
            uint4 h = __ldg(reinterpret_cast<const uint4*>(p));
            v = make_uint4(
                mma::f32x2_to_f16x2(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u)),
                mma::f32x2_to_f16x2(__uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u)));
#else
            float4 a = mma::load_x4(p), b = mma::load_x4(p + 4u);
            v = make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                           mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
#endif
        }
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = v;
    }
}

template <u32 K0, u32 NK, u32 MI, u32 SW_S>
TESSERA_FN void i8g_stage_s(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[SM_SX_W],
                            const u32 (&sh)[2], u32 n_base, u32 m_base, u32 lane,
                            float (&acc)[MI][4]) {
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo = sw[n_base + g] + sw_off + ((!I8G_TAIL && CB % 8u == 0u) ? 0u : sh[0]);
    const u8* hi = sw[n_base + g + 8u] + sw_off + ((!I8G_TAIL && CB % 8u == 0u) ? 0u : sh[1]);
    u32 s_lo = 0u, s_hi = 0u;
#pragma unroll
    for (u32 kl = 0u; kl < NK; kl++) {
        u32 kk = K0 + kl, xk = I8G_SM_HALF_X ? kl : kk;
        u32 fb[MI][2];
#pragma unroll
        for (u32 h = 0u; h < MI / 2u; h++) {
            u32 mr = m_base + (h << 4u) + lb_row, f[4];
            lu_ldm4(f, &sx[mr][(((xk << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
            fb[h * 2u][0] = f[0]; fb[h * 2u][1] = f[1];
            fb[h * 2u + 1u][0] = f[2]; fb[h * 2u + 1u][1] = f[3];
        }
        if constexpr ((MI & 1u) != 0u) {
            u32 mr = m_base + ((MI - 1u) << 3u) + (lane & 7u), f2[2];
            mma::ldmatrix_x2(f2, &sx[mr][(((xk << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
            fb[MI - 1u][0] = f2[0]; fb[MI - 1u][1] = f2[1];
        }
        u32 c = (kk << 4u) + (t << 1u), sb = c / I8G_G * BLK;
        u32 b0 = sb + 2u + c % I8G_G, b1 = b0 + 8u;
        if (kl == 0u || (kk & ((I8G_G >> 4u) - 1u)) == 0u) {
            s_lo = i8g_scale2(lo + sb);
            s_hi = i8g_scale2(hi + sb);
        }
        u32 a[4] = {i8g_f16x2(lo + b0, s_lo), i8g_f16x2(hi + b0, s_hi),
                    i8g_f16x2(lo + b1, s_lo), i8g_f16x2(hi + b1, s_hi)};
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) mma::mma_m16n8k16(acc[mi], a, fb[mi]);
    }
}

template <u32 MT, u32 RM_W, u32 RK_W, bool SPLIT>
TESSERA_FN void i8g_sm(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,
                       float* part, u32* cnt) {
    constexpr u32 THREADS = SM_W * RM_W * RK_W * 32u;
    constexpr u32 MI = (MT / RM_W) / 8u;
    __shared__ i8g_sm_buf<MT, RK_W> sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp % SM_W, wp = warp / SM_W;
    u32 wm = (RM_W > 1u) ? wp : 0u, wk = (RK_W > 1u) ? wp : 0u;
    u32 nblk = (n + SM_N - 1u) / SM_N, mblk = (m + MT - 1u) / MT;
    u32 bx, by, sp = 0u;
    if constexpr (SPLIT) {
        bx = blockIdx.x % nblk;
        sp = blockIdx.x / nblk;
        by = blockIdx.y;
    } else {
        matmul::swizzle(nblk, mblk, blockIdx.x, blockIdx.y, bx, by, I8G_SW);
    }
    u32 n0 = bx * SM_N, r0 = by * MT;
    u32 n_base = wn << 4u, m_base = wm * (MT / RM_W);
    u32 chunks = (I8G_SM_CS == 2u) ? (k >> 8u) : ((k + 127u) >> 7u);
    u32 ch0 = SPLIT ? (chunks * sp) / ks : 0u;
    u32 ch1 = SPLIT ? (chunks * (sp + 1u)) / ks : chunks;
    u64 row_bytes = I8G_TAIL ? u64(k / I8G_G) * BLK : u64(k >> 7u) * CB;
    float acc[MI][4] = {};
    u32 row_sh[2] = {};
    if constexpr (I8G_TAIL || CB % 8u != 0u) {
        u64 r_lo = n0 + n_base + (lane >> 2u);
        row_sh[0] = u32((r_lo * row_bytes) & 7u);
        row_sh[1] = u32(((r_lo + 8u) * row_bytes) & 7u);
    }
#if I8G_A8
    u32 k_pad = (k + 127u) & ~127u;
    const u8* xq = reinterpret_cast<const u8*>(x);
    const float* xs = reinterpret_cast<const float*>(xq + u64(m) * k_pad);
#endif
    auto load_x_stage = [&](u32 xk0) {
#if I8G_A8
        i8g_a8_load_xs<MT, THREADS>(sm.k.sx, xq, r0, m, k_pad, xk0, tid);
#else
        i8g_load_xs<MT, THREADS>(sm.k.sx, x, r0, m, k, xk0, tid);
#endif
    };
    auto run_stage = [&](const u8 (*sw)[SM_SW_S], u32 sw_off, u32 xk0, const u32 (&sh)[2]) {
#if I8G_A8
        (void)xk0;
        if constexpr (RK_W == 2u) {
            if (wk == 0u) i8g_a8_stage_s<0u, 2u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
            else i8g_a8_stage_s<2u, 2u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
        } else {
            i8g_a8_stage_s<0u, 4u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
        }
#else
        if constexpr (I8G_SM_HALF_X) {
            i8g_stage_s<0u, 4u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
            prim::block_sync();
            i8g_load_xs<MT, THREADS>(sm.k.sx, x, r0, m, k, xk0 + 64u, tid);
            prim::block_sync();
            i8g_stage_s<4u, 4u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
        } else if constexpr (RK_W == 2u) {
            if (wk == 0u) i8g_stage_s<0u, 4u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
            else i8g_stage_s<4u, 4u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
        } else {
            i8g_stage_s<0u, 8u, MI, SM_SW_S>(sw, sw_off, sm.k.sx, sh, n_base, m_base, lane, acc);
        }
#endif
    };
    if constexpr (I8G_SM_CS != 0u) {
        constexpr bool WIDE = (I8G_SM_CS == 2u);
        constexpr u32 V = WIDE ? (2u * CB / 16u) : (RS / 8u);
        constexpr u32 WPER = (SM_N * V + THREADS - 1u) / THREADS;
        typename i8g_cs_vec<WIDE>::type wr[WPER];
        u32 sh[2] = {};
        if (ch0 < ch1) i8g_fetch_cs<SM_N, THREADS, WIDE>(wr, w, n0, n, row_bytes, ch0, tid);
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 base_k = WIDE ? (ch << 8u) : (ch << 7u);
            load_x_stage(base_k);
            i8g_store_cs<SM_N, THREADS, WIDE>(sm.k.sw[0], wr, tid);
            prim::block_sync();
            if (ch + 1u < ch1) {
                i8g_fetch_cs<SM_N, THREADS, WIDE>(wr, w, n0, n, row_bytes, ch + 1u, tid);
            }
            run_stage(sm.k.sw[0], 0u, base_k, sh);
            if constexpr (WIDE) {
                prim::block_sync();
                load_x_stage(base_k + 128u);
                prim::block_sync();
                run_stage(sm.k.sw[0], CB, base_k + 128u, sh);
            }
            if (ch + 1u < ch1) prim::block_sync();
        }
    } else {
        if (ch0 < ch1) i8g_load_w<SM_N, THREADS>(sm.k.sw[0], w, n0, n, row_bytes, ch0, tid);
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 cur = (ch - ch0) & 1u;
            load_x_stage(ch << 7u);
            matmul::cp_wait0();
            prim::block_sync();
            if (ch + 1u < ch1) {
                i8g_load_w<SM_N, THREADS>(sm.k.sw[cur ^ 1u], w, n0, n, row_bytes, ch + 1u, tid);
            }
            u32 sh[2] = {};
            if constexpr (I8G_TAIL || CB % 8u != 0u) {
                if (!I8G_TAIL || u64(ch) * CB + CB <= row_bytes) {
                    u32 ch_sh = u32((u64(ch) * CB) & 7u);
                    sh[0] = (row_sh[0] + ch_sh) & 7u;
                    sh[1] = (row_sh[1] + ch_sh) & 7u;
                }
            }
            run_stage(sm.k.sw[cur], 0u, ch << 7u, sh);
            if (ch + 1u < ch1) prim::block_sync();
        }
    }
    prim::block_sync();
    u32 g = lane >> 2u, t = lane & 3u, out_off = wk * MT + m_base;
    u32 c0 = n_base + g, c1 = c0 + 8u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        u32 lr = out_off + (mi << 3u) + (t << 1u);
#if I8G_A8
        u32 mr0 = r0 + m_base + (mi << 3u) + (t << 1u);
        float s0 = (mr0 < m) ? __ldg(xs + mr0) : 0.0f;
        float s1 = (mr0 + 1u < m) ? __ldg(xs + mr0 + 1u) : 0.0f;
        sm.out[lr][c0] = acc[mi][0] * s0;
        sm.out[lr][c1] = acc[mi][2] * s0;
        sm.out[lr + 1u][c0] = acc[mi][1] * s1;
        sm.out[lr + 1u][c1] = acc[mi][3] * s1;
#else
        sm.out[lr][c0] = acc[mi][0];
        sm.out[lr][c1] = acc[mi][2];
        sm.out[lr + 1u][c0] = acc[mi][1];
        sm.out[lr + 1u][c1] = acc[mi][3];
#endif
    }
    prim::block_sync();
    constexpr u32 COLS4 = SM_N >> 2u;
    if constexpr (!SPLIT) {
        for (u32 i = tid; i < MT * COLS4; i += THREADS) {
            u32 lr = i / COLS4, sc4 = (i % COLS4) << 2u;
            u32 row = r0 + lr, col = n0 + sc4;
            if (row < m && col < n) {
                float4 v = *reinterpret_cast<const float4*>(&sm.out[lr][sc4]);
                if constexpr (RK_W == 2u) {
                    float4 v1 = *reinterpret_cast<const float4*>(&sm.out[MT + lr][sc4]);
                    v.x += v1.x; v.y += v1.y; v.z += v1.z; v.w += v1.w;
                }
                prefill_st_cs4(y + u64(row) * n + col, v);
            }
        }
        return;
    }
    u64 p_stride = u64(m) * n;
    for (u32 i = tid; i < MT * COLS4; i += THREADS) {
        u32 lr = i / COLS4, sc4 = (i % COLS4) << 2u;
        u32 row = r0 + lr, col = n0 + sc4;
        if (row < m && col < n) {
            float4 v = *reinterpret_cast<const float4*>(&sm.out[lr][sc4]);
            if constexpr (RK_W == 2u) {
                float4 v1 = *reinterpret_cast<const float4*>(&sm.out[MT + lr][sc4]);
                v.x += v1.x; v.y += v1.y; v.z += v1.z; v.w += v1.w;
            }
            i8g_st_cg4(part + u64(sp) * p_stride + u64(row) * n + col, v);
        }
    }
    __threadfence();
    prim::block_sync();
    u32 cidx = by * nblk + bx;
    if (tid == 0u) {
        u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == ks) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
        reinterpret_cast<u32*>(&sm.out[0][0])[0] = last;
    }
    prim::block_sync();
    if (!reinterpret_cast<u32*>(&sm.out[0][0])[0]) return;
    for (u32 i = tid; i < MT * COLS4; i += THREADS) {
        u32 lr = i / COLS4, sc4 = (i % COLS4) << 2u;
        u32 row = r0 + lr, col = n0 + sc4;
        if (row < m && col < n) {
            u64 off = u64(row) * n + col;
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (u32 s = 0u; s < ks; s++) {
                float4 pw = i8g_ld_cg4(part + u64(s) * p_stride + off);
                sum.x += pw.x; sum.y += pw.y; sum.z += pw.z; sum.w += pw.w;
            }
            prefill_st_cs4(y + off, sum);
        }
    }
}

#endif

}  // namespace

#define I8G_MV(NAME, SK_NAME, MT, BLK)                                                           \
    extern "C" __global__ __launch_bounds__(I8G_WARPS * 32u, BLK) void NAME(                     \
        const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {                      \
        i8g_mv<MT, I8G_RN, false>(x, w, y, m, n, k, 1u, nullptr, nullptr);                       \
    }                                                                                            \
    extern "C" __global__ __launch_bounds__(I8G_WARPS * 32u, BLK) void SK_NAME(                  \
        const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks, float* part,   \
        u32* cnt) {                                                                              \
        i8g_mv<MT, I8G_RN, true>(x, w, y, m, n, k, ks, part, cnt);                               \
    }

I8G_MV(tessera_i8g_mv_r1, tessera_i8g_mv_r1_sk, 1u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r2, tessera_i8g_mv_r2_sk, 2u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r4, tessera_i8g_mv_r4_sk, 4u, 16u / I8G_WARPS)
I8G_MV(tessera_i8g_mv_r8, tessera_i8g_mv_r8_sk, 8u, 8u / I8G_WARPS)
#undef I8G_MV

template <u32 MT, u32 RM_W, u32 RK_W, bool SPLIT>
TESSERA_FN void i8g_sm_call(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k,
                            u32 ks, float* part, u32* cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    i8g_sm<MT, RM_W, RK_W, SPLIT>(x, w, y, m, n, k, ks, part, cnt);
#else
    (void)x; (void)w; (void)y; (void)m; (void)n; (void)k; (void)ks; (void)part; (void)cnt;
#endif
}

#define I8G_SM(NAME, SK_NAME, MT, RM_W, RK_W)                                                    \
    extern "C" __global__ __launch_bounds__(I8G_SM_WARPS * RM_W * RK_W * 32u, I8G_SM_BLK)        \
        void NAME(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k) {            \
        i8g_sm_call<MT, RM_W, RK_W, false>(x, w, y, m, n, k, 1u, nullptr, nullptr);              \
    }                                                                                            \
    extern "C" __global__ __launch_bounds__(I8G_SM_WARPS * RM_W * RK_W * 32u, I8G_SM_BLK)        \
        void SK_NAME(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 ks,   \
                     float* part, u32* cnt) {                                                    \
        i8g_sm_call<MT, RM_W, RK_W, true>(x, w, y, m, n, k, ks, part, cnt);                      \
    }

I8G_SM(tessera_i8g_sm16, tessera_i8g_sm16_sk, 16u, 1u, 2u)
I8G_SM(tessera_i8g_sm32, tessera_i8g_sm32_sk, 32u, 2u, 1u)
I8G_SM(tessera_i8g_sm48, tessera_i8g_sm48_sk, 48u, 2u, 1u)
I8G_SM(tessera_i8g_sm64, tessera_i8g_sm64_sk, 64u, 2u, 1u)
#undef I8G_SM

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
