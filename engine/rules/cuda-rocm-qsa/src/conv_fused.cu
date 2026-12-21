// Fused CUDA/HIP decode causal conv with SiLU and RMS.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

constexpr u32 CF_THREADS = 32u;
#ifndef CF_MIN_BLOCKS
#define CF_MIN_BLOCKS 8
#endif
#ifndef CF_FAST_MATH
#define CF_FAST_MATH 0
#endif
#if defined(TESSERA_HIP) && defined(CF_WAVES)
#define CF_BOUNDS __launch_bounds__(CF_THREADS) __attribute__((amdgpu_waves_per_eu(CF_WAVES, 16)))
#elif defined(TESSERA_HIP)
#define CF_BOUNDS __launch_bounds__(CF_THREADS)
#else
#define CF_BOUNDS __launch_bounds__(CF_THREADS, CF_MIN_BLOCKS)
#endif

namespace {

constexpr u32 WARP_SZ = 32u;

TESSERA_FN float4 zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN float4 ld_f4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void st_f4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

template <bool W_BF16>
TESSERA_FN float load_tap(const u8* w, u64 idx) {
    if constexpr (W_BF16) return prim::from_bf16(reinterpret_cast<const u16*>(w)[idx]);
    return reinterpret_cast<const float*>(w)[idx];
}

// Four taps of channels c..c+3.
template <bool W_BF16>
struct Tap4;

template <>
struct Tap4<true> {
    uint4 q0, q1;
    TESSERA_FN void load(const u8* w, u32 c) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + (u64(c) << 3u));
        q0 = wp[0]; q1 = wp[1];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        return make_float4(
            prim::dot4_bf16_u2(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x),
            prim::dot4_bf16_u2(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y),
            prim::dot4_bf16_u2(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z),
            prim::dot4_bf16_u2(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w));
    }
};

template <>
struct Tap4<false> {
    float4 t0, t1, t2, t3;
    TESSERA_FN void load(const u8* w, u32 c) {
        const float4* wp = reinterpret_cast<const float4*>(w) + c;
        t0 = wp[0]; t1 = wp[1]; t2 = wp[2]; t3 = wp[3];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        return make_float4(
            fmaf(cur.x, t0.w, fmaf(h2.x, t0.z, fmaf(h1.x, t0.y, h0.x * t0.x))),
            fmaf(cur.y, t1.w, fmaf(h2.y, t1.z, fmaf(h1.y, t1.y, h0.y * t1.x))),
            fmaf(cur.z, t2.w, fmaf(h2.z, t2.z, fmaf(h1.z, t2.y, h0.z * t2.x))),
            fmaf(cur.w, t3.w, fmaf(h2.w, t3.z, fmaf(h1.w, t3.y, h0.w * t3.x))));
    }
};

TESSERA_FN float apply_silu(float v) {
#if defined(TESSERA_CUDA) && CF_FAST_MATH
    return __fmul_rn(v, __frcp_rn(1.0f + __expf(-v)));
#else
    return v / (1.0f + expf(-v));
#endif
}

TESSERA_FN float4 add_bias4(float4 s, const u8* bias, u32 c, u32 bm) {
    if (bm == 0u) return s;
    float4 b;
    if (bm == 2u) {
        uint2 p = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(bias) + c);
        b = make_float4(__uint_as_float(p.x << 16u), __uint_as_float(p.x & 0xffff0000u),
                        __uint_as_float(p.y << 16u), __uint_as_float(p.y & 0xffff0000u));
    } else {
        b = ld_f4(reinterpret_cast<const float*>(bias) + c);
    }
    return make_float4(s.x + b.x, s.y + b.y, s.z + b.z, s.w + b.w);
}

template <bool POST_RMS>
TESSERA_FN float4 finish_post(float4 sum, float eps, float scale, u32 rms_dim, float inv_rms) {
    float4 y = make_float4(
        apply_silu(sum.x), apply_silu(sum.y), apply_silu(sum.z), apply_silu(sum.w));
    if constexpr (!POST_RMS) return y;
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    for (u32 off = rms_dim >> 3u; off > 0u; off >>= 1u) {
#if defined(TESSERA_CUDA)
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, int(off));
#else
        ss += prim::wave_xor_f32(ss, off);
#endif
    }
    float inv = rsqrtf(ss * inv_rms + eps);
    return make_float4(
        __fmul_rn(__fmul_rn(y.x, inv), scale), __fmul_rn(__fmul_rn(y.y, inv), scale),
        __fmul_rn(__fmul_rn(y.z, inv), scale), __fmul_rn(__fmul_rn(y.w, inv), scale));
}

// Shifts kept conv history for one decoded row.
TESSERA_FN void shift_history(
    const float* state, float* keep, u64 base, u32 width, u32 hist, u32 pos, float4 cur) {
    for (u32 k = 0u; k + 1u < hist; k++)
        st_f4(keep + base + u64(k) * width,
              (pos == 0u) ? zero4() : ld_f4(state + base + u64(k + 1u) * width));
    st_f4(keep + base + u64(hist - 1u) * width, cur);
}

template <bool W_BF16>
TESSERA_FN float4 fma_tap4(float4 acc, float4 v, const u8* w, u32 c, u32 taps, u32 tap) {
    acc.x = fmaf(v.x, load_tap<W_BF16>(w, u64(c + 0u) * taps + tap), acc.x);
    acc.y = fmaf(v.y, load_tap<W_BF16>(w, u64(c + 1u) * taps + tap), acc.y);
    acc.z = fmaf(v.z, load_tap<W_BF16>(w, u64(c + 2u) * taps + tap), acc.z);
    acc.w = fmaf(v.w, load_tap<W_BF16>(w, u64(c + 3u) * taps + tap), acc.w);
    return acc;
}

// Single-row zero-smem decode kernel launching only active channel CTAs.
template <bool W_BF16, bool POST_RMS, bool IO_BF16, bool HAS_BIAS = false, bool PEEK = false>
TESSERA_FN void row1_fused_impl(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim,
    u32 cta_x, const u8* __restrict__ bias = nullptr, u32 b_mode = 0u) {
    if (rows == 0u) return;
    u32 s = slots[0], c = (cta_x * WARP_SZ + threadIdx.x) << 2u;
    if (s >= seqs || c >= width) return;
    u32 pos = positions[0], hist = (taps - 1u) * dilation;
    float inv_rms = POST_RMS ? (1.0f / float(rms_dim)) : 0.0f;
    u64 base = (u64(s) * hist) * width + c;
    float4 cur = prim::load_io4<IO_BF16>(x, u64(c)), sum = zero4();
    if (taps == 4u) {
        float4 h0 = zero4(), h1 = zero4(), h2 = zero4();
        if (pos != 0u) {
            u64 st = u64(dilation) * width;
            h0 = ld_f4(state + base); h1 = ld_f4(state + base + st); h2 = ld_f4(state + base + 2ull * st);
        }
        Tap4<W_BF16> taps4;
        taps4.load(w, c);
        sum = taps4.sum(h0, h1, h2, cur);
        if constexpr (HAS_BIAS) sum = add_bias4(sum, bias, c, b_mode);
        prim::store_io4<IO_BF16>(out, u64(c), finish_post<POST_RMS>(sum, eps, scale, rms_dim, inv_rms));
        if constexpr (!PEEK) {
            if (dilation == 1u) {
                st_f4(keep + base, h1); st_f4(keep + base + width, h2); st_f4(keep + base + 2ull * width, cur);
            } else {
                shift_history(state, keep, base, width, hist, pos, cur);
            }
        }
        return;
    }
    if (pos != 0u) {
        for (u32 j = 0u; j + 1u < taps; j++)
            sum = fma_tap4<W_BF16>(sum, ld_f4(state + base + u64(j * dilation) * width), w, c, taps, j);
    }
    sum = fma_tap4<W_BF16>(sum, cur, w, c, taps, taps - 1u);
    if constexpr (HAS_BIAS) sum = add_bias4(sum, bias, c, b_mode);
    prim::store_io4<IO_BF16>(out, u64(c), finish_post<POST_RMS>(sum, eps, scale, rms_dim, inv_rms));
    if constexpr (!PEEK) {
        shift_history(state, keep, base, width, hist, pos, cur);
    }
}

// Padding repeats the last row.
TESSERA_FN u32 dense_rows(const u32* slots, const u32* positions, u32 rows, u32 seqs, u32& s0) {
    if (!rows || gridDim.y < 2u) return 0u;
    s0 = slots[0];
    if (s0 >= seqs || slots[rows - 1u] != s0) return 0u;
    u64 start = positions[0], last = positions[rows - 1u];
    if (last < start || last - start >= rows) return 0u;
    u32 count = u32(last - start + 1u);
    if (count < 6u) return 0u;
    for (u64 b = 0; b < rows; b += WARP_SZ) {
        u64 r = b + threadIdx.x;
        u64 pos = r < count ? start + r : last;
        bool bad = r < rows && (slots[r] != s0 || positions[r] != pos);
#if defined(TESSERA_CUDA)
        if (__ballot_sync(0xFFFFFFFFu, bad)) return 0u;
#else
        if (__builtin_amdgcn_ballot_w32(bad)) return 0u;
#endif
    }
    return count;
}

template <bool W_BF16, bool POST_RMS, bool IO_BF16, bool HAS_BIAS, bool PEEK>
TESSERA_FN void dense_tile(
    const float* x, const u8* w, const float* state, float* out, float* keep,
    float eps, float scale, u32 rows, u32 width, u32 rms_dim, u32 c, u32 s0, u32 pos, u32 count,
    const u8* bias, u32 b_mode) {
    u32 ay = min(gridDim.y, count / 3u);
    if (blockIdx.y >= ay || c >= width) return;
    u64 base = (u64(s0) * 3ull) * width + c;
    u64 first = u64(count) * blockIdx.y / ay;
    u64 end = u64(count) * (blockIdx.y + 1u) / ay;
    float inv_rms = POST_RMS ? (1.0f / float(rms_dim)) : 0.0f;
    auto history = [&](u32 j) {
        if (first) return prim::load_io4<IO_BF16>(x, (first - 3u + j) * width + c);
        return pos ? ld_f4(state + base + u64(j) * width) : zero4();
    };
    float4 h0 = history(0), h1 = history(1), h2 = history(2);
    Tap4<W_BF16> taps4;
    taps4.load(w, c);
    float4 bv = zero4();
    if constexpr (HAS_BIAS) bv = add_bias4(zero4(), bias, c, b_mode);
    float4 y = zero4();
    for (u64 r = first; r < end; ++r) {
        u64 off = r * width + c;
        float4 cur = prim::load_io4<IO_BF16>(x, off);
        float4 sum = taps4.sum(h0, h1, h2, cur);
        if constexpr (HAS_BIAS)
            sum = make_float4(sum.x + bv.x, sum.y + bv.y, sum.z + bv.z, sum.w + bv.w);
        y = finish_post<POST_RMS>(sum, eps, scale, rms_dim, inv_rms);
        prim::store_io4<IO_BF16>(out, off, y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    if (end == count) {
        for (u64 r = end; r < rows; ++r) prim::store_io4<IO_BF16>(out, r * width + c, y);
    }
    // Only the first tile reads and replaces in-place history.
    if (!PEEK && !first) {
        for (u64 j = 0; j < 3u; ++j)
            st_f4(keep + base + j * width, prim::load_io4<IO_BF16>(x, (count - 3u + j) * width + c));
    }
}

// Commits only the final three history rows for slot `s`.
template <bool IO_BF16>
TESSERA_FN void commit_fused_impl(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 cta_x, u32 s) {
    if (s >= seqs) return;
    u32 lane = threadIdx.x, c = (cta_x * WARP_SZ + lane) << 2u;
    bool on = c < width;
    constexpr u64 K_ZERO = ~0ull, K_ST1 = ~1ull, K_ST2 = ~2ull;
    u64 k0 = K_ZERO, k1 = K_ZERO, k2 = K_ZERO;
    u32 prev = 0u;
    bool seen = false;
    for (u64 b = 0ull; b < rows; b += WARP_SZ) {
        u64 idx = b + lane;
        bool hit = (idx < rows) && (slots[idx] == s);
#if defined(TESSERA_CUDA)
        u32 pos_l = hit ? positions[idx] : 0u;
        u32 mask = __ballot_sync(0xFFFFFFFFu, hit);
#else
        u32 mask = __builtin_amdgcn_ballot_w32(hit);
#endif
        while (mask != 0u) {
#if defined(TESSERA_HIP)
            u64 r = b + u64(__builtin_ctz(mask));
            u32 pos = positions[r];
#else
            u32 off_l = u32(__ffs(mask) - 1);
            u64 r = b + u64(off_l);
            u32 pos = __shfl_sync(0xFFFFFFFFu, pos_l, int(off_l));
#endif
            mask &= mask - 1u;
            if (seen && pos == prev) continue;
            if (!seen && pos != 0u) { k1 = K_ST1; k2 = K_ST2; }
            if (pos == 0u) { k0 = k1 = k2 = K_ZERO; }
            k0 = k1; k1 = k2; k2 = r;
            prev = pos; seen = true;
        }
    }
    if (!seen || !on) return;
    u64 base = (u64(s) * 3ull) * width + c;
    auto load_k = [&](u64 k) -> float4 {
        if (k == K_ZERO) return zero4();
        if (k == K_ST1) return ld_f4(state + base + width);
        if (k == K_ST2) return ld_f4(state + base + 2ull * width);
        return prim::load_io4<IO_BF16>(x, k * width + c);
    };
    float4 h0 = load_k(k0), h1 = load_k(k1), h2 = load_k(k2);
    st_f4(keep + base, h0);
    st_f4(keep + base + width, h1);
    st_f4(keep + base + 2ull * width, h2);
}

// Walks the rows of slot `s`. Repeats copy prior output.
template <bool W_BF16, bool POST_RMS, bool COMMIT, bool IO_BF16, bool HAS_BIAS = false, bool PEEK = false>
TESSERA_FN void rows_fused_impl(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 rms_dim, u32 cta_x, u32 s,
    const u8* __restrict__ bias = nullptr, u32 b_mode = 0u) {
    if constexpr (!COMMIT) {
#if defined(TESSERA_CUDA)
        bool try_dense = gridDim.y > 1u;
#else
        bool try_dense = !HAS_BIAS && gridDim.y > seqs;
#endif
        u32 s0 = 0u;
        u32 count = try_dense ? dense_rows(slots, positions, rows, seqs, s0) : 0u;
        if (count) {
            dense_tile<W_BF16, POST_RMS, IO_BF16, HAS_BIAS, PEEK>(
                x, w, state, out, keep, eps, scale, rows, width, rms_dim,
                (cta_x * WARP_SZ + threadIdx.x) << 2u, s0, positions[0], count, bias, b_mode);
            return;
        }
    }
    if (s >= seqs) return;
    u32 lane = threadIdx.x, c = (cta_x * WARP_SZ + lane) << 2u, prev = 0u;
    float inv_rms = POST_RMS ? (1.0f / float(rms_dim)) : 0.0f;
    bool on = c < width, seen = false;
    u64 base = (u64(s) * 3ull) * width + c;
#if defined(TESSERA_HIP)
    Tap4<W_BF16> taps4{};
#else
    Tap4<W_BF16> taps4;
#endif
    float4 h0 = zero4(), h1 = zero4(), h2 = zero4(), y = zero4(), bv = zero4();
    for (u64 b = 0ull; b < rows; b += WARP_SZ) {
        bool hit = (b + lane < rows) && (slots[b + lane] == s);
#if defined(TESSERA_CUDA)
        u32 mask = __ballot_sync(0xFFFFFFFFu, hit);
#else
        u32 mask = __builtin_amdgcn_ballot_w32(hit);
#endif
        while (mask != 0u) {
#if defined(TESSERA_HIP)
            u64 r = b + u64(__builtin_ctz(mask)), off = r * width + c;
#else
            u64 r = b + u64(__ffs(mask) - 1), off = r * width + c;
#endif
            mask &= mask - 1u;
            u32 pos = positions[r];
            if (seen && pos == prev) {
                if (!COMMIT && on) prim::store_io4<IO_BF16>(out, off, y);
                continue;
            }
            // Idle slots skip the tap loads.
            if constexpr (!COMMIT) {
                if (!seen && on) {
                    taps4.load(w, c);
                    if constexpr (HAS_BIAS) bv = add_bias4(zero4(), bias, c, b_mode);
                }
            }
            if (!seen && pos != 0u && on) {
                h0 = ld_f4(state + base); h1 = ld_f4(state + base + width);
                h2 = ld_f4(state + base + 2ull * width);
            }
            if (pos == 0u) h0 = h1 = h2 = zero4();
            float4 cur = on ? prim::load_io4<IO_BF16>(x, off) : zero4();
            if constexpr (!COMMIT) {
                float4 sum = taps4.sum(h0, h1, h2, cur);
                if constexpr (HAS_BIAS)
                    sum = make_float4(sum.x + bv.x, sum.y + bv.y, sum.z + bv.z, sum.w + bv.w);
                y = finish_post<POST_RMS>(sum, eps, scale, rms_dim, inv_rms);
                if (on) prim::store_io4<IO_BF16>(out, off, y);
            }
            h0 = h1; h1 = h2; h2 = cur; prev = pos; seen = true;
        }
    }
    if constexpr (!PEEK) {
        if (!seen || !on) return;
        st_f4(keep + base, h0); st_f4(keep + base + width, h1); st_f4(keep + base + 2ull * width, h2);
    }
}

// Picks the single-row or the multi-row body.
template <bool W_BF16, bool POST_RMS, bool ROWS, bool IO_BF16, bool HAS_BIAS = false, bool PEEK = false>
TESSERA_FN void fused_body(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim,
    u32 cta_x, const u8* __restrict__ bias = nullptr, u32 b_mode = 0u) {
    if constexpr (ROWS)
        rows_fused_impl<W_BF16, POST_RMS, false, IO_BF16, HAS_BIAS, PEEK>(
            x, w, slots, positions, state, out, keep, eps, scale, rows, seqs, width, rms_dim, cta_x,
            blockIdx.y, bias, b_mode);
    else
        row1_fused_impl<W_BF16, POST_RMS, IO_BF16, HAS_BIAS, PEEK>(
            x, w, slots, positions, state, out, keep, eps, scale, rows, seqs, width, taps, dilation,
            rms_dim, cta_x, bias, b_mode);
}

}  // namespace

#define CF_COMMIT_ENTRY(NAME, ROWS, IO_BF16)                                                       \
extern "C" __global__ CF_BOUNDS void NAME(                                                         \
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions, \
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist) {                    \
    TESSERA_PDL();                                                                                 \
    if constexpr (ROWS) {                                                                          \
        (void)hist;                                                                                \
        commit_fused_impl<IO_BF16>(                                                                \
            x, slots, positions, state, keep, rows, seqs, width, blockIdx.x, blockIdx.y);          \
    } else {                                                                                       \
        if (rows == 0u) return;                                                                    \
        u32 s = slots[0], c = (blockIdx.x * WARP_SZ + threadIdx.x) << 2u;                          \
        if (s >= seqs || c >= width) return;                                                       \
        shift_history(state, keep, (u64(s) * hist) * width + c, width, hist, positions[0],         \
                      prim::load_io4<IO_BF16>(x, u64(c)));                                                 \
    }                                                                                              \
}
#define CF_COMMIT_PAIR(B, R) CF_COMMIT_ENTRY(B, R, false) CF_COMMIT_ENTRY(B##_io, R, true)

CF_COMMIT_PAIR(cf_row1_commit, false)
CF_COMMIT_PAIR(cf_rows_commit, true)

#define CF_FUSED_ENTRY(NAME, W_BF16, POST_RMS, ROWS, IO_BF16, PEEK)                                \
extern "C" __global__ CF_BOUNDS void NAME(                                                         \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,          \
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,   \
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim) {  \
    TESSERA_PDL();                                                                                 \
    fused_body<W_BF16, POST_RMS, ROWS, IO_BF16, false, PEEK>(                                      \
        x, w, slots, positions, state, out, keep, eps, scale, rows, seqs, width, taps, dilation,   \
        rms_dim, blockIdx.x);                                                                      \
}
#define CF_FUSED_PAIR(B, W, P, R)                                                                  \
    CF_FUSED_ENTRY(B, W, P, R, false, false) CF_FUSED_ENTRY(B##_io, W, P, R, true, false)          \
    CF_FUSED_ENTRY(B##_peek, W, P, R, false, true) CF_FUSED_ENTRY(B##_peek_io, W, P, R, true, true)

CF_FUSED_PAIR(cf_row1_silu_f32, false, false, false)
CF_FUSED_PAIR(cf_row1_silu_bf16, true, false, false)
CF_FUSED_PAIR(cf_row1_rms_f32, false, true, false)
CF_FUSED_PAIR(cf_row1_rms_bf16, true, true, false)
CF_FUSED_PAIR(cf_rows_silu_f32, false, false, true)
CF_FUSED_PAIR(cf_rows_silu_bf16, true, false, true)
CF_FUSED_PAIR(cf_rows_rms_f32, false, true, true)
CF_FUSED_PAIR(cf_rows_rms_bf16, true, true, true)

#define CF_BFUSED_ENTRY(NAME, W_BF16, ROWS, IO_BF16, PEEK)                                         \
extern "C" __global__ CF_BOUNDS void NAME(                                                         \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,          \
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,   \
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim,    \
    const u8* __restrict__ bias, u32 b_mode) {                                                     \
    TESSERA_PDL();                                                                                 \
    fused_body<W_BF16, false, ROWS, IO_BF16, true, PEEK>(                                          \
        x, w, slots, positions, state, out, keep, eps, scale, rows, seqs, width, taps, dilation,   \
        rms_dim, blockIdx.x, bias, b_mode);                                                        \
}
#define CF_BFUSED_PAIR(B, W, R)                                                                    \
    CF_BFUSED_ENTRY(B, W, R, false, false) CF_BFUSED_ENTRY(B##_io, W, R, true, false)              \
    CF_BFUSED_ENTRY(B##_peek, W, R, false, true) CF_BFUSED_ENTRY(B##_peek_io, W, R, true, true)

CF_BFUSED_PAIR(cf_row1_bsilu_f32, false, false)
CF_BFUSED_PAIR(cf_row1_bsilu_bf16, true, false)
CF_BFUSED_PAIR(cf_rows_bsilu_f32, false, true)
CF_BFUSED_PAIR(cf_rows_bsilu_bf16, true, true)

template <bool W_BF16, bool ROWS, bool IO_BF16, bool HAS_BIAS = false, bool PEEK = false>
TESSERA_FN void tri_impl(
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ x0, const u8* __restrict__ w0, float* st0,
    const float* __restrict__ x1, const u8* __restrict__ w1, float* st1,
    const float* __restrict__ x2, const u8* __restrict__ w2, float* st2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    float eps0, float sc0, float eps1, float sc1, float eps2, float sc2,
    u32 rows, u32 seqs, u32 taps, u32 dilation,
    u32 w_0, u32 w_1, u32 w_2, u32 r_0, u32 r_1, u32 r_2, u32 b0, u32 b1,
    const u8* __restrict__ bias0 = nullptr, const u8* __restrict__ bias1 = nullptr,
    const u8* __restrict__ bias2 = nullptr, u32 b_modes = 0u) {
    u32 b = blockIdx.x, wid, rms, lb, bm;
    const float* x; const u8 *w, *bias; float *st, *out; float eps, sc;
    if (b < b0) { x = x0; w = w0; st = st0; out = out0; eps = eps0; sc = sc0; wid = w_0; rms = r_0; lb = b; bias = bias0; bm = b_modes & 3u; }
    else if (b < b0 + b1) { x = x1; w = w1; st = st1; out = out1; eps = eps1; sc = sc1; wid = w_1; rms = r_1; lb = b - b0; bias = bias1; bm = (b_modes >> 2u) & 3u; }
    else { x = x2; w = w2; st = st2; out = out2; eps = eps2; sc = sc2; wid = w_2; rms = r_2; lb = b - b0 - b1; bias = bias2; bm = (b_modes >> 4u) & 3u; }
    if (rms > 0u)
        fused_body<W_BF16, true, ROWS, IO_BF16, HAS_BIAS, PEEK>(
            x, w, slots, positions, st, out, st, eps, sc, rows, seqs, wid, taps, dilation, rms, lb, bias, bm);
    else
        fused_body<W_BF16, false, ROWS, IO_BF16, HAS_BIAS, PEEK>(
            x, w, slots, positions, st, out, st, 0.0f, 1.0f, rows, seqs, wid, taps, dilation, 0u, lb, bias, bm);
}

template <bool ROWS, bool IO_BF16>
TESSERA_FN void tri_commit_impl(
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ x0, float* st0,
    const float* __restrict__ x1, float* st1,
    const float* __restrict__ x2, float* st2,
    u32 rows, u32 seqs, u32 hist,
    u32 w_0, u32 w_1, u32 w_2, u32 b0, u32 b1) {
    u32 b = blockIdx.x, wid, lb;
    const float* x; float* st;
    if (b < b0) { x = x0; st = st0; wid = w_0; lb = b; }
    else if (b < b0 + b1) { x = x1; st = st1; wid = w_1; lb = b - b0; }
    else { x = x2; st = st2; wid = w_2; lb = b - b0 - b1; }
    if constexpr (ROWS) {
        (void)hist;
        commit_fused_impl<IO_BF16>(x, slots, positions, st, st, rows, seqs, wid, lb, blockIdx.y);
    } else {
        if (rows == 0u) return;
        u32 s = slots[0], c = (lb * WARP_SZ + threadIdx.x) << 2u;
        if (s >= seqs || c >= wid) return;
        shift_history(st, st, (u64(s) * hist) * wid + c, wid, hist, positions[0],
                      prim::load_io4<IO_BF16>(x, u64(c)));
    }
}

#define CF_TRI_COMMIT_ENTRY(NAME, ROWS, IO_BF16)                                                   \
extern "C" __global__ CF_BOUNDS void NAME(                                                         \
    const u32* __restrict__ slots, const u32* __restrict__ positions,                              \
    const float* __restrict__ x0, float* st0,                                                      \
    const float* __restrict__ x1, float* st1,                                                      \
    const float* __restrict__ x2, float* st2,                                                      \
    u32 rows, u32 seqs, u32 hist,                                                                  \
    u32 w_0, u32 w_1, u32 w_2, u32 b0, u32 b1) {                                                   \
    TESSERA_PDL();                                                                                 \
    tri_commit_impl<ROWS, IO_BF16>(                                                                \
        slots, positions, x0, st0, x1, st1, x2, st2, rows, seqs, hist, w_0, w_1, w_2, b0, b1);     \
}
#define CF_TRI_COMMIT_PAIR(B, R) CF_TRI_COMMIT_ENTRY(B, R, false) CF_TRI_COMMIT_ENTRY(B##_io, R, true)

CF_TRI_COMMIT_PAIR(cf_row1_tri_commit, false)
CF_TRI_COMMIT_PAIR(cf_rows_tri_commit, true)

#define CF_TRI_PARAMS                                                                              \
    const u32* __restrict__ slots, const u32* __restrict__ positions,                              \
    const float* __restrict__ x0, const u8* __restrict__ w0, float* st0,                           \
    const float* __restrict__ x1, const u8* __restrict__ w1, float* st1,                           \
    const float* __restrict__ x2, const u8* __restrict__ w2, float* st2,                           \
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,                  \
    float eps0, float sc0, float eps1, float sc1, float eps2, float sc2,                           \
    u32 rows, u32 seqs, u32 taps, u32 dilation,                                                    \
    u32 w_0, u32 w_1, u32 w_2, u32 r_0, u32 r_1, u32 r_2, u32 b0, u32 b1

#define CF_TRI_ARGS                                                                                \
    slots, positions, x0, w0, st0, x1, w1, st1, x2, w2, st2, out0, out1, out2,                     \
    eps0, sc0, eps1, sc1, eps2, sc2, rows, seqs, taps, dilation,                                   \
    w_0, w_1, w_2, r_0, r_1, r_2, b0, b1

#define CF_TRI_ENTRY(NAME, W_BF16, ROWS, IO_BF16, PEEK)                                            \
extern "C" __global__ CF_BOUNDS void NAME(CF_TRI_PARAMS) {                                         \
    TESSERA_PDL();                                                                                 \
    tri_impl<W_BF16, ROWS, IO_BF16, false, PEEK>(CF_TRI_ARGS);                                     \
}
#define CF_TRI_PAIR(B, W, R)                                                                       \
    CF_TRI_ENTRY(B, W, R, false, false) CF_TRI_ENTRY(B##_io, W, R, true, false)                    \
    CF_TRI_ENTRY(B##_peek, W, R, false, true) CF_TRI_ENTRY(B##_peek_io, W, R, true, true)

CF_TRI_PAIR(cf_row1_tri_f32, false, false)
CF_TRI_PAIR(cf_row1_tri_bf16, true, false)
CF_TRI_PAIR(cf_rows_tri_f32, false, true)
CF_TRI_PAIR(cf_rows_tri_bf16, true, true)

#define CF_BTRI_ENTRY(NAME, W_BF16, ROWS, IO_BF16, PEEK)                                           \
extern "C" __global__ CF_BOUNDS void NAME(                                                         \
    CF_TRI_PARAMS, const u8* __restrict__ bias0, const u8* __restrict__ bias1,                     \
    const u8* __restrict__ bias2, u32 b_modes) {                                                   \
    TESSERA_PDL();                                                                                 \
    tri_impl<W_BF16, ROWS, IO_BF16, true, PEEK>(CF_TRI_ARGS, bias0, bias1, bias2, b_modes);        \
}
#define CF_BTRI_PAIR(B, W, R)                                                                      \
    CF_BTRI_ENTRY(B, W, R, false, false) CF_BTRI_ENTRY(B##_io, W, R, true, false)                  \
    CF_BTRI_ENTRY(B##_peek, W, R, false, true) CF_BTRI_ENTRY(B##_peek_io, W, R, true, true)

CF_BTRI_PAIR(cf_row1_btri_f32, false, false)
CF_BTRI_PAIR(cf_row1_btri_bf16, true, false)
CF_BTRI_PAIR(cf_rows_btri_f32, false, true)
CF_BTRI_PAIR(cf_rows_btri_bf16, true, true)

#undef CF_BOUNDS
#undef CF_COMMIT_ENTRY
#undef CF_COMMIT_PAIR
#undef CF_FUSED_ENTRY
#undef CF_FUSED_PAIR
#undef CF_BFUSED_ENTRY
#undef CF_BFUSED_PAIR
#undef CF_TRI_COMMIT_ENTRY
#undef CF_TRI_COMMIT_PAIR
#undef CF_TRI_PARAMS
#undef CF_TRI_ARGS
#undef CF_TRI_ENTRY
#undef CF_TRI_PAIR
#undef CF_BTRI_ENTRY
#undef CF_BTRI_PAIR

#endif
