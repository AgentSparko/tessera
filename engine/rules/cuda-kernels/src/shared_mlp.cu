// Fused CUDA SharedMlp SwiGLU, SiTU (M=1..8), and down+residual GEMV kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef SMLP_DOWN_MIN_GROUPS
#define SMLP_DOWN_MIN_GROUPS 8
#endif
#ifndef SMLP_EVICT
#define SMLP_EVICT 0
#endif

namespace {

constexpr u32 SMLP_WARPS = 2u;
constexpr u32 SMLP_THREADS = SMLP_WARPS * 32u;
constexpr u32 SMLP_WIDE_WARPS = 4u;
constexpr u32 SMLP_WIDE_THREADS = SMLP_WIDE_WARPS * 32u;
#ifndef SMLP_EARLY
#define SMLP_EARLY 0
#endif

TESSERA_FN float smlp_warp_sum(float v) {
#pragma unroll
    for (u32 delta = 16u; delta > 0u; delta >>= 1u) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(delta));
    }
    return v;
}

TESSERA_FN u64 smlp_evict_pol() {
#if SMLP_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

TESSERA_FN uint4 smlp_ld_w4(const void* ptr, u64 pol) {
#if SMLP_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

TESSERA_FN float smlp_e8m0(u32 eb) {
    if (eb == 0u) return __uint_as_float(0x00400000u);
    if (eb == 0xFFu) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(eb << 23u);
}

TESSERA_FN float smlp_silu(float v) {
    return v / (1.0f + expf(-v));
}

TESSERA_FN float smlp_clamped_tanh(float v) {
    return tanhf(fminf(fmaxf(v, -8.0f), 8.0f));
}

TESSERA_FN float smlp_situ_eval(
    float g,
    float u,
    float g_inv,
    float g_half,
    float u_inv,
    float u_cap,
    u32 io_flags) {
    if ((io_flags & 4u) != 0u) g = prim::round_bf16(g);
    if ((io_flags & 8u) != 0u) u = prim::round_bf16(u);
    float t0 = smlp_clamped_tanh(g * g_inv);
    float half = ((io_flags & 32u) != 0u) ? ((t0 * g_half) * 0.5f) : (t0 * g_half);
    if ((io_flags & 16u) != 0u) half = prim::round_bf16(half);
    float ga = half + half * smlp_clamped_tanh(g * 0.5f);
    if ((io_flags & 128u) != 0u) ga = prim::round_bf16(ga);
    float ua = (u_cap > 0.0f) ? (smlp_clamped_tanh(u * u_inv) * u_cap) : u;
    if ((io_flags & 64u) != 0u) ua = prim::round_bf16(ua);
    return ga * ua;
}

TESSERA_FN float smlp_load_e(const void* p, u64 idx, bool bf16) {
    if (bf16) return prim::from_bf16(__ldg(static_cast<const u16*>(p) + idx));
    return __ldg(static_cast<const float*>(p) + idx);
}

template <bool X_BF16>
TESSERA_FN float4 smlp_load_e4_t(const void* p, u64 idx) {
    if constexpr (X_BF16) {
        uint2 h = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
        return make_float4(
            __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
            __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    } else {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
    }
}

TESSERA_FN float4 smlp_load_e4(const void* p, u64 idx, bool bf16) {
    return bf16 ? smlp_load_e4_t<true>(p, idx) : smlp_load_e4_t<false>(p, idx);
}

TESSERA_FN void smlp_store_e(void* p, u64 idx, float v, bool bf16) {
    if (bf16) {
        static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN float smlp_dot8_bf16(float acc, uint4 wv, float4 x0, float4 x1) {
    acc = fmaf(__uint_as_float(wv.x << 16u), x0.x,
               fmaf(__uint_as_float(wv.x & 0xffff0000u), x0.y,
                    fmaf(__uint_as_float(wv.y << 16u), x0.z,
                         fmaf(__uint_as_float(wv.y & 0xffff0000u), x0.w, acc))));
    return fmaf(__uint_as_float(wv.z << 16u), x1.x,
                fmaf(__uint_as_float(wv.z & 0xffff0000u), x1.y,
                     fmaf(__uint_as_float(wv.w << 16u), x1.z,
                          fmaf(__uint_as_float(wv.w & 0xffff0000u), x1.w, acc))));
}

TESSERA_FN float smlp_dot4_bf16(float acc, uint2 wv, float4 xv) {
    return fmaf(__uint_as_float(wv.x << 16u), xv.x,
                fmaf(__uint_as_float(wv.x & 0xffff0000u), xv.y,
                     fmaf(__uint_as_float(wv.y << 16u), xv.z,
                          fmaf(__uint_as_float(wv.y & 0xffff0000u), xv.w, acc))));
}

TESSERA_FN float smlp_dot4_nibbles(float acc, u32 packed, float sc, float4 xv) {
    float w0 = static_cast<float>(static_cast<int>(packed & 0xfu) - 8) * sc;
    float w1 = static_cast<float>(static_cast<int>((packed >> 4u) & 0xfu) - 8) * sc;
    float w2 = static_cast<float>(static_cast<int>((packed >> 8u) & 0xfu) - 8) * sc;
    float w3 = static_cast<float>(static_cast<int>((packed >> 12u) & 0xfu) - 8) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}

TESSERA_FN uint2 smlp_load_u8x8(const u8* q, bool safe_word) {
    if (safe_word) {
        u64 a = reinterpret_cast<u64>(q);
        u32 sh = static_cast<u32>(a & 3ull) << 3u;
        const u32* ap = reinterpret_cast<const u32*>(a & ~3ull);
        u32 w0 = __ldg(ap);
        u32 w1 = __ldg(ap + 1u);
        u32 w2 = __ldg(ap + 2u);
        return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
    }
    u32 lo = 0u;
    u32 hi = 0u;
#pragma unroll
    for (u32 b = 0u; b < 4u; b++) {
        lo |= u32(__ldg(q + b)) << (b << 3u);
        hi |= u32(__ldg(q + 4u + b)) << (b << 3u);
    }
    return make_uint2(lo, hi);
}

TESSERA_FN uint2 smlp_ld_sm2_pre(const u32* s, u32 wi, u32 sh) {
    u32 a = s[wi];
    u32 b = s[wi + 1u];
    if (sh == 0u) return make_uint2(a, b);
    u32 c = s[wi + 2u];
    return make_uint2(__funnelshift_rc(a, b, sh), __funnelshift_rc(b, c, sh));
}

TESSERA_FN float smlp_fma4(float acc, float4 w, float4 xv) {
    return fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, acc))));
}

TESSERA_FN float4 smlp_scale4(float4 v, float sc) {
    return make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
}

TESSERA_FN float smlp_dot8_mxfp8(
    float acc,
    const u8* gp,
    u32 elem_oct,
    float4 x0,
    float4 x1,
    bool safe_word) {
    float sc = smlp_e8m0(__ldg(gp));
    uint2 q = smlp_load_u8x8(gp + 1u + (elem_oct << 3u), safe_word);
    float4 w0 = smlp_scale4(prim::from_w8x4(q.x), sc);
    float4 w1 = smlp_scale4(prim::from_w8x4(q.y), sc);
    acc = smlp_fma4(acc, w0, x0);
    return smlp_fma4(acc, w1, x1);
}

// MXFP8P scales: after the 128-byte header and every code.
TESSERA_FN const u8* smlp_scales(const u8* w) {
    return w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w));
}

// MXFP8P: codes after the header, scales at `sp`.
TESSERA_FN float smlp_dot8_mxfp8p(
    float acc, const u8* w, const u8* sp, u32 k, u32 row, u32 g, u32 col, float4 x0, float4 x1) {
    u32 eb = __ldg(sp + u64(row) * u64(k >> 5u) + g);
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
    uint2 q = __ldg(reinterpret_cast<const uint2*>(w + 128u + u64(row) * u64(k) + col));
    float4 w0 = prim::from_e4m3x4(q.x);
    float4 w1 = prim::from_e4m3x4(q.y);
    acc = fmaf(w0.x * sc, x0.x,
               fmaf(w0.y * sc, x0.y,
                    fmaf(w0.z * sc, x0.z, fmaf(w0.w * sc, x0.w, acc))));
    return fmaf(w1.x * sc, x1.x,
                fmaf(w1.y * sc, x1.y,
                     fmaf(w1.z * sc, x1.z, fmaf(w1.w * sc, x1.w, acc))));
}

TESSERA_FN float smlp_dot8_int4(
    float acc,
    const u8* gp,
    u32 elem_oct,
    float4 x0,
    float4 x1) {
    float sc = prim::from_fp16(__ldg(reinterpret_cast<const u16*>(gp)));
    u32 n0 = __ldg(reinterpret_cast<const u16*>(gp + 2u + (elem_oct << 2u)));
    u32 n1 = __ldg(reinterpret_cast<const u16*>(gp + 4u + (elem_oct << 2u)));
    acc = smlp_dot4_nibbles(acc, n0, sc, x0);
    return smlp_dot4_nibbles(acc, n1, sc, x1);
}

template <bool DUAL>
TESSERA_FN void smlp_finish(
    float acc0,
    float acc1,
    const float* scale,
    const float* residual,
    float* out,
    u32 row,
    u32 lane,
    u32 has_res) {
    float s0 = smlp_warp_sum(acc0);
    if constexpr (DUAL) {
        float s1 = smlp_warp_sum(acc1);
        if (lane == 0u) out[row] = smlp_silu(s0) * s1;
    } else if (lane == 0u) {
        float val = s0 * __ldg(scale);
        out[row] = has_res != 0u ? (val + residual[row]) : val;
    }
}

template <bool DUAL>
TESSERA_FN void smlp_bf16_gemv(
    const float* __restrict__ x,
    const u16* __restrict__ w0,
    const u16* __restrict__ w1,
    const float* __restrict__ scale,
    const float* __restrict__ residual,
    float* __restrict__ out,
    u32 n,
    u32 k,
    u32 has_res) {
    u32 row = blockIdx.x * SMLP_WARPS + (threadIdx.x >> 5u);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    u64 row_off = u64(row) * u64(k);
    const u16* r0 = w0 + row_off;
    const u16* r1 = DUAL ? (w1 + row_off) : nullptr;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    u32 i = 0u;
    for (; k - i >= 256u; i += 256u) {
        u32 col = i + (lane << 3u);
        float4 x0 = __ldg(reinterpret_cast<const float4*>(x + col));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(x + col + 4u));
        acc0 = smlp_dot8_bf16(acc0, __ldg(reinterpret_cast<const uint4*>(r0 + col)), x0, x1);
        if constexpr (DUAL) {
            acc1 = smlp_dot8_bf16(acc1, __ldg(reinterpret_cast<const uint4*>(r1 + col)), x0, x1);
        }
    }
    if (k - i >= 128u) {
        u32 col = i + (lane << 2u);
        float4 xv = __ldg(reinterpret_cast<const float4*>(x + col));
        acc0 = smlp_dot4_bf16(acc0, __ldg(reinterpret_cast<const uint2*>(r0 + col)), xv);
        if constexpr (DUAL) {
            acc1 = smlp_dot4_bf16(acc1, __ldg(reinterpret_cast<const uint2*>(r1 + col)), xv);
        }
        i += 128u;
    }
    for (; i < k; i += 32u) {
        u32 col = i + lane;
        float xv = __ldg(x + col);
        acc0 = fmaf(prim::from_bf16(__ldg(r0 + col)), xv, acc0);
        if constexpr (DUAL) {
            acc1 = fmaf(prim::from_bf16(__ldg(r1 + col)), xv, acc1);
        }
    }
    smlp_finish<DUAL>(acc0, acc1, scale, residual, out, row, lane, has_res);
}

template <bool INT4, bool DUAL, bool PLANAR = false>
TESSERA_FN void smlp_group_gemv(
    const float* __restrict__ x,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ scale,
    const float* __restrict__ residual,
    float* __restrict__ out,
    u32 n,
    u32 k,
    u32 has_res) {
    u32 row = blockIdx.x * SMLP_WARPS + (threadIdx.x >> 5u);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    u32 total_groups = k >> 5u;
    constexpr u64 GRP_BYTES = INT4 ? 18ull : 33ull;
    u64 row_bytes = u64(total_groups) * GRP_BYTES;
    const u8* r0 = w0 + u64(row) * row_bytes;
    const u8* r1 = DUAL ? (w1 + u64(row) * row_bytes) : nullptr;
    u32 grp_in_step = lane >> 2u;
    u32 elem_oct = lane & 3u;
    bool not_last_row = (row + 1u) < n;
    const u8* sp0 = nullptr;
    const u8* sp1 = nullptr;
    if constexpr (PLANAR) {
        sp0 = smlp_scales(w0);
        if constexpr (DUAL) sp1 = smlp_scales(w1);
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (u32 g_base = 0u; g_base < total_groups; g_base += 8u) {
        u32 g = g_base + grp_in_step;
        if (g < total_groups) {
            u32 x_off = (g << 5u) + (elem_oct << 3u);
            float4 x0 = __ldg(reinterpret_cast<const float4*>(x + x_off));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(x + x_off + 4u));
            u64 g_off = u64(g) * GRP_BYTES;
            bool safe_word = not_last_row || (g + 1u < total_groups) || (elem_oct < 3u);
            if constexpr (INT4) {
                acc0 = smlp_dot8_int4(acc0, r0 + g_off, elem_oct, x0, x1);
                if constexpr (DUAL) {
                    acc1 = smlp_dot8_int4(acc1, r1 + g_off, elem_oct, x0, x1);
                }
            } else if constexpr (PLANAR) {
                acc0 = smlp_dot8_mxfp8p(acc0, w0, sp0, k, row, g, x_off, x0, x1);
                if constexpr (DUAL) {
                    acc1 = smlp_dot8_mxfp8p(acc1, w1, sp1, k, row, g, x_off, x0, x1);
                }
            } else {
                acc0 = smlp_dot8_mxfp8(acc0, r0 + g_off, elem_oct, x0, x1, safe_word);
                if constexpr (DUAL) {
                    acc1 = smlp_dot8_mxfp8(acc1, r1 + g_off, elem_oct, x0, x1, safe_word);
                }
            }
        }
    }
    smlp_finish<DUAL>(acc0, acc1, scale, residual, out, row, lane, has_res);
}

struct SituCfg {
    u32 m;
    u32 n;
    u32 k;
    float g_inv;
    float g_half;
    float u_inv;
    float u_cap;
    u32 io_flags;
};

template <u32 MCAP>
TESSERA_FN void smlp_situ_finish(
    const float (&ag)[MCAP],
    const float (&au)[MCAP],
    void* out,
    u32 row,
    u32 lane,
    SituCfg c) {
    bool y_bf16 = (c.io_flags & 2u) != 0u;
#pragma unroll
    for (u32 r = 0u; r < MCAP; r++) {
        if (MCAP == 1u || r < c.m) {
            float sg = smlp_warp_sum(ag[r]);
            float su = smlp_warp_sum(au[r]);
            if (lane == 0u) {
                float val =
                    smlp_situ_eval(sg, su, c.g_inv, c.g_half, c.u_inv, c.u_cap, c.io_flags);
                smlp_store_e(out, u64(r) * u64(c.n) + u64(row), val, y_bf16);
            }
        }
    }
}

template <bool INT4, u32 MCAP>
TESSERA_FN void smlp_situ_groups(
    const void* __restrict__ x,
    const u8* __restrict__ rg,
    const u8* __restrict__ ru,
    float (&ag)[MCAP],
    float (&au)[MCAP],
    u32 g_start,
    u32 total_groups,
    u32 row,
    u32 lane,
    u32 m,
    u32 n,
    u32 k,
    bool x_bf16) {
    constexpr u64 GRP_BYTES = INT4 ? 18ull : 33ull;
    u32 grp_in_step = lane >> 2u;
    u32 elem_oct = lane & 3u;
    bool not_last_row = (row + 1u) < n;
    for (u32 gb = g_start; gb < total_groups; gb += 8u) {
        u32 g = gb + grp_in_step;
        if (g >= total_groups) continue;
        u32 x_off = (g << 5u) + (elem_oct << 3u);
        u64 g_off = u64(g) * GRP_BYTES;
        bool safe_word = not_last_row || (g + 1u < total_groups) || (elem_oct < 3u);
        if constexpr (INT4) {
            const u8* gpg = rg + g_off;
            const u8* gpu = ru + g_off;
            float scg = prim::from_fp16(__ldg(reinterpret_cast<const u16*>(gpg)));
            u32 ng0 = __ldg(reinterpret_cast<const u16*>(gpg + 2u + (elem_oct << 2u)));
            u32 ng1 = __ldg(reinterpret_cast<const u16*>(gpg + 4u + (elem_oct << 2u)));
            float scu = prim::from_fp16(__ldg(reinterpret_cast<const u16*>(gpu)));
            u32 nu0 = __ldg(reinterpret_cast<const u16*>(gpu + 2u + (elem_oct << 2u)));
            u32 nu1 = __ldg(reinterpret_cast<const u16*>(gpu + 4u + (elem_oct << 2u)));
#pragma unroll
            for (u32 r = 0u; r < MCAP; r++) {
                if (MCAP == 1u || r < m) {
                    u64 base = u64(r) * u64(k) + u64(x_off);
                    float4 x0 = smlp_load_e4(x, base, x_bf16);
                    float4 x1 = smlp_load_e4(x, base + 4ull, x_bf16);
                    ag[r] = smlp_dot4_nibbles(smlp_dot4_nibbles(ag[r], ng0, scg, x0), ng1, scg, x1);
                    au[r] = smlp_dot4_nibbles(smlp_dot4_nibbles(au[r], nu0, scu, x0), nu1, scu, x1);
                }
            }
        } else {
            float scg = smlp_e8m0(__ldg(rg + g_off));
            uint2 qg = smlp_load_u8x8(rg + g_off + 1u + (elem_oct << 3u), safe_word);
            float4 ga = smlp_scale4(prim::from_w8x4(qg.x), scg);
            float4 gb_w = smlp_scale4(prim::from_w8x4(qg.y), scg);
            float scu = smlp_e8m0(__ldg(ru + g_off));
            uint2 qu = smlp_load_u8x8(ru + g_off + 1u + (elem_oct << 3u), safe_word);
            float4 ua = smlp_scale4(prim::from_w8x4(qu.x), scu);
            float4 ub_w = smlp_scale4(prim::from_w8x4(qu.y), scu);
#pragma unroll
            for (u32 r = 0u; r < MCAP; r++) {
                if (MCAP == 1u || r < m) {
                    u64 base = u64(r) * u64(k) + u64(x_off);
                    float4 x0 = smlp_load_e4(x, base, x_bf16);
                    float4 x1 = smlp_load_e4(x, base + 4ull, x_bf16);
                    ag[r] = smlp_fma4(smlp_fma4(ag[r], ga, x0), gb_w, x1);
                    au[r] = smlp_fma4(smlp_fma4(au[r], ua, x0), ub_w, x1);
                }
            }
        }
    }
}

// 4-warp dual-SMEM MXFP8 gate+up+SiTU kernel for k % 512 == 0.
template <u32 MCAP, bool X_BF16, u32 NW>
TESSERA_FN void smlp_mx8_chunks(
    float acc[NW][MCAP],
    u32* sms[NW],
    const void* __restrict__ x,
    const u8* w_rows[NW],
    u32 m,
    u32 k,
    u32 lane) {
    u32 chunks = k >> 9u;
    u32 b_off0 = (lane >> 2u) * 33u;
    u32 q_off0 = b_off0 + 1u + ((lane & 3u) << 3u);
    u32 w_idx = q_off0 >> 2u;
    u32 sh = (q_off0 & 3u) << 3u;
#pragma unroll
    for (u32 j = 0u; j < NW; j++) {
#pragma unroll
        for (u32 r = 0u; r < MCAP; r++) acc[j][r] = 0.0f;
    }
    u64 pol = smlp_evict_pol();
    uint4 c0[NW], c1[NW];
    auto prefetch = [&](u32 ch) {
#pragma unroll
        for (u32 j = 0u; j < NW; j++) {
            const u8* p = w_rows[j] + u64(ch) * 528ull;
            c0[j] = smlp_ld_w4(p + (lane << 4u), pol);
            if (lane == 0u) c1[j] = smlp_ld_w4(p + 512u, pol);
        }
    };
    // Constant weights may load before the wait.
    if (SMLP_EARLY) prefetch(0u);
    TESSERA_PDL();
    if (!SMLP_EARLY) prefetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
#pragma unroll
        for (u32 j = 0u; j < NW; j++) {
            *reinterpret_cast<uint4*>(sms[j] + (lane << 2u)) = c0[j];
            if (lane == 0u) *reinterpret_cast<uint4*>(sms[j] + 128u) = c1[j];
        }
        __syncwarp();
        if (ch + 1u < chunks) prefetch(ch + 1u);
        u32 col0 = (ch << 9u) + (lane << 3u);
        constexpr u32 STEP_UNROLL = (MCAP <= 4u) ? 2u : 1u;
#pragma unroll STEP_UNROLL
        for (u32 step = 0u; step < 2u; step++) {
            float4 wa[NW], wb[NW];
#pragma unroll
            for (u32 j = 0u; j < NW; j++) {
                const u8* sm_u8 = reinterpret_cast<const u8*>(sms[j]);
                float sc = smlp_e8m0(sm_u8[b_off0 + step * 264u]);
                uint2 qw = smlp_ld_sm2_pre(sms[j], w_idx + step * 66u, sh);
                wa[j] = smlp_scale4(prim::from_w8x4(qw.x), sc);
                wb[j] = smlp_scale4(prim::from_w8x4(qw.y), sc);
            }
            u32 col = col0 + (step << 8u);
#pragma unroll
            for (u32 r = 0u; r < MCAP; r++) {
                u32 rr = (MCAP == 1u || r < m) ? r : 0u;
                float4 xa = smlp_load_e4_t<X_BF16>(x, u64(rr) * u64(k) + u64(col));
#pragma unroll
                for (u32 j = 0u; j < NW; j++) acc[j][r] = smlp_fma4(acc[j][r], wa[j], xa);
            }
#pragma unroll
            for (u32 r = 0u; r < MCAP; r++) {
                u32 rr = (MCAP == 1u || r < m) ? r : 0u;
                float4 xb = smlp_load_e4_t<X_BF16>(x, u64(rr) * u64(k) + u64(col) + 4ull);
#pragma unroll
                for (u32 j = 0u; j < NW; j++) acc[j][r] = smlp_fma4(acc[j][r], wb[j], xb);
            }
        }
        __syncwarp();
    }
}

template <u32 MCAP, bool X_BF16>
TESSERA_FN void smlp_situ_mxfp8_run(
    const void* __restrict__ x,
    const u8* __restrict__ wg,
    const u8* __restrict__ wu,
    void* __restrict__ out,
    SituCfg c) {
    __shared__ __align__(16) u32 sm_g[SMLP_WIDE_WARPS][136];
    __shared__ __align__(16) u32 sm_u[SMLP_WIDE_WARPS][136];
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * SMLP_WIDE_WARPS + warp;
    if (row >= c.n) return;

    u64 row_off = u64(row) * u64(c.k >> 5u) * 33ull;
    const u8* w_rows[2] = {wg + row_off, wu + row_off};
    u32* sms[2] = {sm_g[warp], sm_u[warp]};
    float acc[2][MCAP];
    smlp_mx8_chunks<MCAP, X_BF16, 2u>(acc, sms, x, w_rows, c.m, c.k, lane);
    smlp_situ_finish<MCAP>(acc[0], acc[1], out, row, lane, c);
}

// Group-quantized gate+up+SiTU kernel (INT4 or unaligned MXFP8).
template <bool INT4, u32 MCAP>
TESSERA_FN void smlp_situ_group_run(
    const void* __restrict__ x,
    const u8* __restrict__ wg,
    const u8* __restrict__ wu,
    void* __restrict__ out,
    SituCfg c) {
    TESSERA_PDL();
    constexpr u64 GRP_BYTES = INT4 ? 18ull : 33ull;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * SMLP_WIDE_WARPS + warp;
    if (row >= c.n) return;
    u32 total_groups = c.k >> 5u;
    u64 row_off = u64(row) * u64(total_groups) * GRP_BYTES;
    float ag[MCAP];
    float au[MCAP];
#pragma unroll
    for (u32 r = 0u; r < MCAP; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    smlp_situ_groups<INT4, MCAP>(
        x, wg + row_off, wu + row_off, ag, au, 0u, total_groups, row, lane, c.m, c.n, c.k,
        (c.io_flags & 1u) != 0u);
    smlp_situ_finish<MCAP>(ag, au, out, row, lane, c);
}

template <u32 MCAP>
TESSERA_FN void smlp_situ_bf16_run(
    const void* __restrict__ x,
    const u16* __restrict__ wg,
    const u16* __restrict__ wu,
    void* __restrict__ out,
    SituCfg c) {
    TESSERA_PDL();
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * SMLP_WIDE_WARPS + warp;
    if (row >= c.n) return;
    bool x_bf16 = (c.io_flags & 1u) != 0u;
    u32 m = c.m;
    u32 k = c.k;
    u64 row_off = u64(row) * u64(k);
    const u16* rg = wg + row_off;
    const u16* ru = wu + row_off;
    float ag[MCAP];
    float au[MCAP];
#pragma unroll
    for (u32 r = 0u; r < MCAP; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    u32 i = 0u;
    for (; k - i >= 256u; i += 256u) {
        u32 col = i + (lane << 3u);
        uint4 wgv = __ldg(reinterpret_cast<const uint4*>(rg + col));
        uint4 wuv = __ldg(reinterpret_cast<const uint4*>(ru + col));
#pragma unroll
        for (u32 r = 0u; r < MCAP; r++) {
            u32 rr = (MCAP == 1u || r < m) ? r : 0u;
            u64 base = u64(rr) * u64(k) + u64(col);
            float4 x0 = smlp_load_e4(x, base, x_bf16);
            float4 x1 = smlp_load_e4(x, base + 4ull, x_bf16);
            ag[r] = smlp_dot8_bf16(ag[r], wgv, x0, x1);
            au[r] = smlp_dot8_bf16(au[r], wuv, x0, x1);
        }
    }
    if (k - i >= 128u) {
        u32 col = i + (lane << 2u);
        uint2 wgv = __ldg(reinterpret_cast<const uint2*>(rg + col));
        uint2 wuv = __ldg(reinterpret_cast<const uint2*>(ru + col));
#pragma unroll
        for (u32 r = 0u; r < MCAP; r++) {
            u32 rr = (MCAP == 1u || r < m) ? r : 0u;
            float4 xv = smlp_load_e4(x, u64(rr) * u64(k) + u64(col), x_bf16);
            ag[r] = smlp_dot4_bf16(ag[r], wgv, xv);
            au[r] = smlp_dot4_bf16(au[r], wuv, xv);
        }
        i += 128u;
    }
    for (; i < k; i += 32u) {
        u32 col = i + lane;
        float wgv = prim::from_bf16(__ldg(rg + col));
        float wuv = prim::from_bf16(__ldg(ru + col));
#pragma unroll
        for (u32 r = 0u; r < MCAP; r++) {
            u32 rr = (MCAP == 1u || r < m) ? r : 0u;
            float xv = smlp_load_e(x, u64(rr) * u64(k) + u64(col), x_bf16);
            ag[r] = fmaf(wgv, xv, ag[r]);
            au[r] = fmaf(wuv, xv, au[r]);
        }
    }
    smlp_situ_finish<MCAP>(ag, au, out, row, lane, c);
}

template <u32 MCAP>
TESSERA_FN void smlp_down_add_finish(
    const float (&acc)[MCAP],
    const void* residual,
    void* out,
    u32 m,
    u32 n,
    u32 row,
    u32 lane,
    u32 io_flags) {
    bool y_bf16 = (io_flags & 2u) != 0u;
    bool res_bf16 = (io_flags & 4u) != 0u;
    bool mid_bf16 = (io_flags & 8u) != 0u;
#pragma unroll
    for (u32 r = 0u; r < MCAP; r++) {
        if (MCAP == 1u || r < m) {
            float s = smlp_warp_sum(acc[r]);
            if (lane == 0u) {
                if (mid_bf16) s = prim::round_bf16(s);
                u64 idx = u64(r) * u64(n) + u64(row);
                float res = smlp_load_e(residual, idx, res_bf16);
                smlp_store_e(out, idx, s + res, y_bf16);
            }
        }
    }
}

}  // namespace

#ifndef SMLP_MIN_GROUPS
#define SMLP_MIN_GROUPS 8
#endif

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_bf16(
    const float* x, const u16* w_gate, const u16* w_up, float* out, u32 n, u32 k) {
    TESSERA_PDL();
    smlp_bf16_gemv<true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_mxfp8(
    const float* x, const u8* w_gate, const u8* w_up, float* out, u32 n, u32 k) {
    TESSERA_PDL();
    smlp_group_gemv<false, true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_mxfp8p(
    const float* x, const u8* w_gate, const u8* w_up, float* out, u32 n, u32 k) {
    TESSERA_PDL();
    smlp_group_gemv<false, true, true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_int4(
    const float* x, const u8* w_gate, const u8* w_up, float* out, u32 n, u32 k) {
    TESSERA_PDL();
    smlp_group_gemv<true, true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_DOWN_MIN_GROUPS) void smlp_down_bf16(
    const float* x, const u16* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    TESSERA_PDL();
    smlp_bf16_gemv<false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_DOWN_MIN_GROUPS) void smlp_down_mxfp8(
    const float* x, const u8* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    TESSERA_PDL();
    smlp_group_gemv<false, false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_DOWN_MIN_GROUPS) void smlp_down_mxfp8p(
    const float* x, const u8* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    TESSERA_PDL();
    smlp_group_gemv<false, false, true>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_DOWN_MIN_GROUPS) void smlp_down_int4(
    const float* x, const u8* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    TESSERA_PDL();
    smlp_group_gemv<true, false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

#ifndef SMLP_SITU_M1_BLK
#define SMLP_SITU_M1_BLK 4
#endif
#ifndef SMLP_SITU_M4_BLK
#define SMLP_SITU_M4_BLK 4
#endif
#ifndef SMLP_SITU_B_M4_BLK
#define SMLP_SITU_B_M4_BLK SMLP_SITU_M4_BLK
#endif
#ifndef SMLP_SITU_M8_BLK
#define SMLP_SITU_M8_BLK 2
#endif
#ifndef SMLP_DOWN_ADD_BLK
#define SMLP_DOWN_ADD_BLK 4
#endif

#define SMLP_SITU_MX_DEF(NAME, XBF, MCAP, BLK) \
extern "C" __global__ __launch_bounds__(SMLP_WIDE_THREADS, BLK) void NAME( \
    const void* __restrict__ x, const u8* __restrict__ wg, const u8* __restrict__ wu, \
    void* __restrict__ out, u32 m, u32 n, u32 k, \
    float g_inv, float g_half, float u_inv, float u_cap, u32 io_flags) { \
    SituCfg c{m, n, k, g_inv, g_half, u_inv, u_cap, io_flags}; \
    smlp_situ_mxfp8_run<MCAP, XBF>(x, wg, wu, out, c); \
}

SMLP_SITU_MX_DEF(smlp_situ_mxfp8_m1, false, 1u, SMLP_SITU_M1_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_m2, false, 2u, SMLP_SITU_M1_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_m4, false, 4u, SMLP_SITU_M4_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_m8, false, 8u, SMLP_SITU_M8_BLK)

SMLP_SITU_MX_DEF(smlp_situ_mxfp8_b_m1, true, 1u, SMLP_SITU_M1_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_b_m2, true, 2u, SMLP_SITU_M1_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_b_m4, true, 4u, SMLP_SITU_B_M4_BLK)
SMLP_SITU_MX_DEF(smlp_situ_mxfp8_b_m8, true, 8u, SMLP_SITU_M8_BLK)

#define SMLP_SITU_DEF(NAME, WTYPE, RUN, MCAP, BLK) \
extern "C" __global__ __launch_bounds__(SMLP_WIDE_THREADS, BLK) void NAME( \
    const void* __restrict__ x, const WTYPE* __restrict__ wg, const WTYPE* __restrict__ wu, \
    void* __restrict__ out, u32 m, u32 n, u32 k, \
    float g_inv, float g_half, float u_inv, float u_cap, u32 io_flags) { \
    SituCfg c{m, n, k, g_inv, g_half, u_inv, u_cap, io_flags}; \
    RUN<MCAP>(x, wg, wu, out, c); \
}

#define SMLP_SITU_GRP_DEF(NAME, INT4, MCAP, BLK) \
extern "C" __global__ __launch_bounds__(SMLP_WIDE_THREADS, BLK) void NAME( \
    const void* __restrict__ x, const u8* __restrict__ wg, const u8* __restrict__ wu, \
    void* __restrict__ out, u32 m, u32 n, u32 k, \
    float g_inv, float g_half, float u_inv, float u_cap, u32 io_flags) { \
    SituCfg c{m, n, k, g_inv, g_half, u_inv, u_cap, io_flags}; \
    smlp_situ_group_run<INT4, MCAP>(x, wg, wu, out, c); \
}

SMLP_SITU_GRP_DEF(smlp_situ_mxfp8_g_m1, false, 1u, SMLP_SITU_M1_BLK)
SMLP_SITU_GRP_DEF(smlp_situ_mxfp8_g_m4, false, 4u, SMLP_SITU_M4_BLK)
SMLP_SITU_GRP_DEF(smlp_situ_mxfp8_g_m8, false, 8u, SMLP_SITU_M8_BLK)

SMLP_SITU_DEF(smlp_situ_bf16_m1, u16, smlp_situ_bf16_run, 1u, SMLP_SITU_M1_BLK)
SMLP_SITU_DEF(smlp_situ_bf16_m4, u16, smlp_situ_bf16_run, 4u, SMLP_SITU_M4_BLK)
SMLP_SITU_DEF(smlp_situ_bf16_m8, u16, smlp_situ_bf16_run, 8u, SMLP_SITU_M8_BLK)

SMLP_SITU_GRP_DEF(smlp_situ_int4_m1, true, 1u, SMLP_SITU_M1_BLK)
SMLP_SITU_GRP_DEF(smlp_situ_int4_m4, true, 4u, SMLP_SITU_M4_BLK)
SMLP_SITU_GRP_DEF(smlp_situ_int4_m8, true, 8u, SMLP_SITU_M8_BLK)

template <u32 MCAP, bool X_BF16>
TESSERA_FN void smlp_down_add_mxfp8_run(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    const void* __restrict__ residual,
    void* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 io_flags) {
    __shared__ __align__(16) u32 sm[SMLP_WIDE_WARPS][136];
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * SMLP_WIDE_WARPS + warp;
    if (row >= n) return;
    const u8* w_rows[1] = {w + u64(row) * u64(k >> 5u) * 33ull};
    u32* sms[1] = {sm[warp]};
    float acc[1][MCAP];
    smlp_mx8_chunks<MCAP, X_BF16, 1u>(acc, sms, x, w_rows, m, k, lane);
    smlp_down_add_finish<MCAP>(acc[0], residual, out, m, n, row, lane, io_flags);
}

template <u32 MCAP>
TESSERA_FN void smlp_down_add_mxfp8_g_run(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    const void* __restrict__ residual,
    void* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 io_flags) {
    TESSERA_PDL();
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * SMLP_WIDE_WARPS + warp;
    if (row >= n) return;
    bool x_bf16 = (io_flags & 1u) != 0u;
    u32 total_groups = k >> 5u;
    const u8* rp = w + u64(row) * u64(total_groups) * 33ull;
    u32 grp_in_step = lane >> 2u;
    u32 elem_oct = lane & 3u;
    bool not_last_row = (row + 1u) < n;
    float acc[MCAP];
#pragma unroll
    for (u32 r = 0u; r < MCAP; r++) acc[r] = 0.0f;
    for (u32 gb = 0u; gb < total_groups; gb += 8u) {
        u32 g = gb + grp_in_step;
        if (g < total_groups) {
            u32 x_off = (g << 5u) + (elem_oct << 3u);
            u64 g_off = u64(g) * 33ull;
            bool safe_word = not_last_row || (g + 1u < total_groups) || (elem_oct < 3u);
            float sc = smlp_e8m0(__ldg(rp + g_off));
            uint2 qw = smlp_load_u8x8(rp + g_off + 1u + (elem_oct << 3u), safe_word);
            float4 wa = smlp_scale4(prim::from_w8x4(qw.x), sc);
            float4 wb = smlp_scale4(prim::from_w8x4(qw.y), sc);
#pragma unroll
            for (u32 r = 0u; r < MCAP; r++) {
                if (MCAP == 1u || r < m) {
                    u64 base = u64(r) * u64(k) + u64(x_off);
                    float4 x0 = smlp_load_e4(x, base, x_bf16);
                    float4 x1 = smlp_load_e4(x, base + 4ull, x_bf16);
                    acc[r] = smlp_fma4(smlp_fma4(acc[r], wa, x0), wb, x1);
                }
            }
        }
    }
    smlp_down_add_finish<MCAP>(acc, residual, out, m, n, row, lane, io_flags);
}

#define SMLP_DOWN_ADD_DEF(NAME, XBF, MCAP) \
extern "C" __global__ __launch_bounds__(SMLP_WIDE_THREADS, SMLP_DOWN_ADD_BLK) void NAME( \
    const void* __restrict__ x, const u8* __restrict__ w, const void* __restrict__ residual, \
    void* __restrict__ out, u32 m, u32 n, u32 k, u32 io_flags) { \
    smlp_down_add_mxfp8_run<MCAP, XBF>(x, w, residual, out, m, n, k, io_flags); \
}

#define SMLP_DOWN_ADD_G_DEF(NAME, MCAP) \
extern "C" __global__ __launch_bounds__(SMLP_WIDE_THREADS, SMLP_DOWN_ADD_BLK) void NAME( \
    const void* __restrict__ x, const u8* __restrict__ w, const void* __restrict__ residual, \
    void* __restrict__ out, u32 m, u32 n, u32 k, u32 io_flags) { \
    smlp_down_add_mxfp8_g_run<MCAP>(x, w, residual, out, m, n, k, io_flags); \
}

SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8, false, 1u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m2, false, 2u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m4, false, 4u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m8, false, 8u)

SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_b, true, 1u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m2_b, true, 2u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m4_b, true, 4u)
SMLP_DOWN_ADD_DEF(smlp_down_add_mxfp8_m8_b, true, 8u)

SMLP_DOWN_ADD_G_DEF(smlp_down_add_mxfp8_g, 1u)
SMLP_DOWN_ADD_G_DEF(smlp_down_add_mxfp8_g_m4, 4u)
SMLP_DOWN_ADD_G_DEF(smlp_down_add_mxfp8_g_m8, 8u)

#endif
