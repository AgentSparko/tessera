// Vectorized CUDA ragged causal convolution span kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef CC_SPAN_WARPS
#define CC_SPAN_WARPS 2
#endif
#ifndef CC_SPAN_RTILE
#define CC_SPAN_RTILE 16
#endif
#ifndef CC_SPAN_BLK
#define CC_SPAN_BLK 8
#endif
#ifndef CC_ROWS_BLK
#define CC_ROWS_BLK 8
#endif
#ifndef CC_SPAN_CUSTOM
#define CC_SPAN_CUSTOM 0
#endif
#ifndef CC_IO_ABI
#define CC_IO_ABI 0
#endif
#ifndef CC_POST_RMS
#define CC_POST_RMS 0
#endif
#define CC_CAT2_INNER(a, b) a##b
#define CC_CAT2(a, b) CC_CAT2_INNER(a, b)
#define CC_CAT_INNER(a, b, c) a##_w##b##_r##c
#define CC_CAT(a, b, c) CC_CAT_INNER(a, b, c)
#if CC_IO_ABI
#define CC_IO_NAME(base) CC_CAT2(base, _io)
#else
#define CC_IO_NAME(base) base
#endif
#if CC_POST_RMS
#define CC_RMS_NAME(base) CC_CAT2(base, _rms)
#else
#define CC_RMS_NAME(base) base
#endif
#if CC_SPAN_CUSTOM
#define CC_SPAN_NAME(base) CC_IO_NAME(CC_RMS_NAME(CC_CAT(base, CC_SPAN_WARPS, CC_SPAN_RTILE)))
#else
#define CC_SPAN_NAME(base) CC_IO_NAME(CC_RMS_NAME(base))
#endif
namespace {
constexpr u32 CC_THREADS = u32(CC_SPAN_WARPS) * 32u, CC_ROWS_THREADS = 32u, CC_ROWS_MAX = 64u;
constexpr u32 CC_RTILE = u32(CC_SPAN_RTILE), CC_MAX_HIST = 16u;
static_assert(CC_THREADS * u32(CC_SPAN_BLK) <= 1024u, "conv_span exceeds SM thread cap");

TESSERA_FN float4 cc_f4_zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN float4 cc_ld_f4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void cc_st_f4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
TESSERA_FN float4 cc_ld_bf16_4(const float* p, u64 off) {
    uint2 r = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xffff0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xffff0000u));
}
TESSERA_FN void cc_st_bf16_4(float* p, u64 off, float4 v) {
    *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off) =
        make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}
TESSERA_FN float4 cc_ld4(const float* p, u64 off, bool bf16) {
    return bf16 ? cc_ld_bf16_4(p, off) : *reinterpret_cast<const float4*>(p + off);
}
TESSERA_FN void cc_st4(float* p, u64 off, float4 v, bool bf16) {
    if (bf16) cc_st_bf16_4(p, off, v); else *reinterpret_cast<float4*>(p + off) = v;
}
TESSERA_FN float4 cc_ld_hist(int idx, const float* x, const float* st, u64 base, u32 width, u32 c, bool x_bf16) {
    if (idx >= 0) return cc_ld4(x, u64(idx) * width + c, x_bf16);
    return (idx <= -2) ? cc_ld_f4(st + base + u64(-2 - idx) * width) : cc_f4_zero();
}
TESSERA_FN void cc_ld_st3(const float* st, u64 base, u32 width, bool ok, float4& h0, float4& h1, float4& h2) {
    h0 = ok ? cc_ld_f4(st + base) : cc_f4_zero();
    h1 = ok ? cc_ld_f4(st + base + width) : cc_f4_zero();
    h2 = ok ? cc_ld_f4(st + base + 2ull * width) : cc_f4_zero();
}
TESSERA_FN void cc_st_st3(float* keep, u64 base, u32 width, float4 k0, float4 k1, float4 k2) {
    cc_st_f4(keep + base, k0); cc_st_f4(keep + base + width, k1); cc_st_f4(keep + base + 2ull * width, k2);
}
template <bool W_BF16>
TESSERA_FN float cc_ld_w(const u8* w, u64 off) {
    if constexpr (W_BF16) return prim::from_bf16(reinterpret_cast<const u16*>(w)[off]);
    return reinterpret_cast<const float*>(w)[off];
}
template <bool W_BF16>
TESSERA_FN float4 cc_ld_wt(const u8* w, u64 wc_base, u32 taps, u32 j) {
    return make_float4(cc_ld_w<W_BF16>(w, (wc_base + 0u) * taps + j), cc_ld_w<W_BF16>(w, (wc_base + 1u) * taps + j),
                       cc_ld_w<W_BF16>(w, (wc_base + 2u) * taps + j), cc_ld_w<W_BF16>(w, (wc_base + 3u) * taps + j));
}
// Loads 4 channels x 4 taps into tap-major float4s.
template <bool W_BF16>
TESSERA_FN void cc_ld_w4(const u8* w, u64 c_off, float4& w0, float4& w1, float4& w2, float4& w3) {
    if constexpr (W_BF16) {
        const u32* p = reinterpret_cast<const u32*>(w + (c_off << 3u));
        uint4 a = __ldg(reinterpret_cast<const uint4*>(p)), b = __ldg(reinterpret_cast<const uint4*>(p + 4u));
        auto lo = [](u32 u) { return __uint_as_float(u << 16u); };
        auto hi = [](u32 u) { return __uint_as_float(u & 0xffff0000u); };
        w0 = make_float4(lo(a.x), lo(a.z), lo(b.x), lo(b.z)); w1 = make_float4(hi(a.x), hi(a.z), hi(b.x), hi(b.z));
        w2 = make_float4(lo(a.y), lo(a.w), lo(b.y), lo(b.w)); w3 = make_float4(hi(a.y), hi(a.w), hi(b.y), hi(b.w));
    } else {
        const float* p = reinterpret_cast<const float*>(w) + (c_off << 2u);
        float4 r0 = __ldg(reinterpret_cast<const float4*>(p)), r1 = __ldg(reinterpret_cast<const float4*>(p + 4u));
        float4 r2 = __ldg(reinterpret_cast<const float4*>(p + 8u)), r3 = __ldg(reinterpret_cast<const float4*>(p + 12u));
        w0 = make_float4(r0.x, r1.x, r2.x, r3.x); w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
        w2 = make_float4(r0.z, r1.z, r2.z, r3.z); w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}
TESSERA_FN float4 cc_fma4(float4 a, float4 b, float4 c) {
    return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
}
TESSERA_FN float4 cc_tap4(float4 h0, float4 h1, float4 h2, float4 cur, float4 w0, float4 w1, float4 w2, float4 w3) {
    return cc_fma4(cur, w3, cc_fma4(h2, w2, cc_fma4(h1, w1, cc_fma4(h0, w0, cc_f4_zero()))));
}
TESSERA_FN float4 cc_round_bf16_4(float4 v) {
    return make_float4(prim::round_bf16(v.x), prim::round_bf16(v.y), prim::round_bf16(v.z), prim::round_bf16(v.w));
}
#if !defined(CC_FAST_MATH)
#define CC_FAST_MATH 1
#endif
TESSERA_FN float cc_silu(float v) {
#if CC_FAST_MATH
    return v * __frcp_rn(1.0f + __expf(-v));
#else
    return v / (1.0f + expf(-v));
#endif
}
TESSERA_FN float4 cc_silu4(float4 v) { return make_float4(cc_silu(v.x), cc_silu(v.y), cc_silu(v.z), cc_silu(v.w)); }
TESSERA_FN float4 cc_add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

TESSERA_FN float4 cc_apply_post(float4 sum, float4 xv, float4 rv, float scale, u32 post, u32 io) {
    if (post == 0u) return sum;
    if ((io & 8u) != 0u) sum = cc_round_bf16_4(sum);
    if (post == 3u || post == 4u) {
        sum = cc_silu4(sum);
        if (post == 3u) sum = cc_add4(((io & 16u) != 0u) ? cc_round_bf16_4(sum) : sum, rv);
        return sum;
    }
    sum = cc_add4(xv, sum);
    if ((io & 16u) != 0u) sum = cc_round_bf16_4(sum);
    sum = make_float4(sum.x * scale, sum.y * scale, sum.z * scale, sum.w * scale);
    if (post == 2u) sum = cc_add4(((io & 32u) != 0u) ? cc_round_bf16_4(sum) : sum, rv);
    return sum;
}
TESSERA_FN float4 cc_post4_cur(
    float4 sum, float4 xv, const float* __restrict__ res, u64 row_off, float scale, u32 post, u32 io) {
    if (post == 0u) return sum;
    if (post == 4u) return cc_silu4(((io & 8u) != 0u) ? cc_round_bf16_4(sum) : sum);
    float4 rv = (post == 2u || post == 3u) ? cc_ld4(res, row_off, (io & 2u) != 0u) : cc_f4_zero();
    return cc_apply_post(sum, xv, rv, scale, post, io);
}
TESSERA_FN float4 cc_post4(
    float4 sum, const float* __restrict__ x, const float* __restrict__ res, u64 row_off,
    float scale, u32 post, u32 io) {
    if (post == 0u) return sum;
    float4 xv = (post == 3u || post == 4u) ? cc_f4_zero() : cc_ld4(x, row_off, (io & 1u) != 0u);
    return cc_post4_cur(sum, xv, res, row_off, scale, post, io);
}
#if CC_POST_RMS
TESSERA_FN float4 cc_silu_rms4(float4 sum, float eps, float scale, u32 rms_dim, u32 io) {
    float4 y = cc_silu4(((io & 8u) != 0u) ? cc_round_bf16_4(sum) : sum);
    if ((io & 16u) != 0u) y = cc_round_bf16_4(y);
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    for (u32 off = rms_dim >> 3u; off > 0u; off >>= 1u)
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, int(off));
    float inv = rsqrtf(ss / float(rms_dim) + eps);
    y = make_float4(__fmul_rn(y.x, inv), __fmul_rn(y.y, inv),
                    __fmul_rn(y.z, inv), __fmul_rn(y.w, inv));
    if ((io & 32u) != 0u) y = cc_round_bf16_4(y);
    if (scale != 1.0f)
        y = make_float4(__fmul_rn(y.x, scale), __fmul_rn(y.y, scale),
                        __fmul_rn(y.z, scale), __fmul_rn(y.w, scale));
    return y;
}
#endif

// Advances backwards lag scan by one matching row.
TESSERA_FN bool cc_step_back(
    u32 i, u32 p, u32 hist_len, int* dst, u32& m, u32& have, u32& cand, u32& cpos, u32& fresh) {
    if (!have) { have = 1u; cand = i; cpos = p; return false; }
    if (p == cpos) { cand = i; return false; }
    dst[m] = int(cand);
    if (cpos == 0u || m == hist_len) { fresh = 1u; have = 0u; return true; }
    m++; cand = i; cpos = p;
    return false;
}
// Block-parallel backwards scan for one slot over [0, limit).
TESSERA_FN void cc_scan_back_slot(
    const u32* __restrict__ slots, const u32* __restrict__ positions, u32 limit, u32 s,
    u32 hist_len, u32 init_have, u32 init_cand, u32 init_cpos, u32 init_m, u32 tid,
    int sm_st[CC_MAX_HIST + 1u], u32 sm_mask[CC_SPAN_WARPS], u32& sm_done, u32& sm_flag) {
    u32 warp = tid >> 5u, lane = tid & 31u, m = init_m, have = init_have, cand = init_cand, cpos = init_cpos, fresh = 0u;
    if (tid == 0u) { for (u32 l = 0u; l <= hist_len; l++) sm_st[l] = -1; sm_done = 0u; }
    prim::block_sync();
    for (u32 rem = limit; rem > 0u;) {
        u32 chunk = (rem >= CC_THREADS) ? CC_THREADS : rem, b_row = rem - chunk;
        rem = b_row;
        u32 mask = __ballot_sync(0xFFFFFFFFu, (tid < chunk) && (slots[b_row + tid] == s));
        if (lane == 0u) sm_mask[warp] = mask;
        prim::block_sync();
        if (tid == 0u) {
            u32 any = 0u;
            for (u32 w = 0u; w < CC_SPAN_WARPS; w++) any |= sm_mask[w];
            if (any != 0u) {
                for (int w = int(CC_SPAN_WARPS) - 1; w >= 0 && !fresh; w--)
                    for (u32 wm = sm_mask[w]; wm != 0u;) {
                        u32 bit = 31u - u32(__clz(wm)), i = b_row + (u32(w) << 5u) + bit;
                        wm &= ~(1u << bit);
                        if (cc_step_back(i, positions[i], hist_len, sm_st, m, have, cand, cpos, fresh)) break;
                    }
                if (fresh) sm_done = 1u;
            }
        }
        prim::block_sync();
        if (sm_done != 0u) break;
    }
    if (tid == 0u) {
        if (have) { sm_st[m] = int(cand); if (cpos == 0u || m == hist_len) fresh = 1u; }
        u32 touched = (have != 0u || m > init_m || fresh != 0u) ? 1u : 0u;
        if (touched && !fresh) for (u32 l = m + 1u; l <= hist_len; l++) sm_st[l] = -2 - int(hist_len + m - l);
        sm_flag = touched;
    }
    prim::block_sync();
}
// Resolves lag sources for one row into shared memory.
TESSERA_FN void cc_resolve_row(
    const u32* __restrict__ slots, const u32* __restrict__ positions, u32 r, u32 hist_len,
    int lag[CC_MAX_HIST + 1u], u32& taps_row, u32& out_slot) {
    u32 s = slots[r], m = 0u, have = 0u, cand = 0u, cpos = 0u, fresh = 0u;
    out_slot = s;
    for (u32 l = 0u; l <= hist_len; l++) lag[l] = -1;
    for (u32 back = 0u; back <= r; back++)
        if (slots[r - back] == s && cc_step_back(r - back, positions[r - back], hist_len, lag, m, have, cand, cpos, fresh)) break;
    if (have) { lag[m] = int(cand); if (cpos == 0u || m == hist_len) fresh = 1u; }
    taps_row = (lag[0] >= 0) ? u32(lag[0]) : r;
    if (!fresh) for (u32 l = m + 1u; l <= hist_len; l++) lag[l] = -2 - int(hist_len + m - l);
}
// Updates per-slot kept history after output phase finishes.
TESSERA_FN void cc_state_body(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len, bool x_bf16,
    int sm_st[CC_MAX_HIST + 1u], u32 sm_mask[CC_SPAN_WARPS], u32& sm_done, u32& sm_have) {
    u32 c_blocks = (width + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u);
    u32 cb = blockIdx.x % c_blocks, s = blockIdx.x / c_blocks;
    if (s >= seqs) return;
    u32 tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 2u;
    u64 base = (u64(s) * hist_len) * width + c;
    // Fast path for contiguous tail ending on this slot.
    bool fast_ok = false;
    if (rows > hist_len && slots[rows - 1u] == s && positions[rows - 1u] >= hist_len) {
        u32 p_last = positions[rows - 1u], idx = rows - 1u - tid;
        fast_ok = (tid > hist_len) || ((slots[idx] == s) && (positions[idx] == p_last - tid));
    }
    if (__syncthreads_and(fast_ok)) {
        if (c < width)
            for (u32 k = 0u; k < hist_len; k++)
                cc_st_f4(keep + base + u64(k) * width, cc_ld4(x, u64(rows - hist_len + k) * width + c, x_bf16));
        return;
    }
    // Vectorized early exit when slot never appears in batch.
    bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) {
        u32 vec_n = rows & ~3u;
        for (u32 i = tid << 2u; i < vec_n; i += CC_THREADS << 2u) {
            uint4 sv = *reinterpret_cast<const uint4*>(slots + i);
            if (sv.x == s || sv.y == s || sv.z == s || sv.w == s) hit = true;
        }
        if (vec_n + tid < rows && slots[vec_n + tid] == s) hit = true;
    } else {
        for (u32 i = tid; i < rows; i += CC_THREADS) if (slots[i] == s) hit = true;
    }
    if (!__syncthreads_or(hit)) return;
    cc_scan_back_slot(slots, positions, rows, s, hist_len, 0u, 0u, 0u, 1u, tid, sm_st, sm_mask, sm_done, sm_have);
    if (!sm_have || c >= width) return;
    for (u32 k = 0u; k < hist_len; k++)
        cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_st[hist_len - k], x, state, base, width, c, x_bf16));
}

template <bool W_BF16, bool DYNAMIC>
TESSERA_FN void cc_span_body(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state,
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width,
    u32 taps, u32 dilation, u32 post, u32 phase, float eps) {
    u32 io_flags = (post >> 8u) & 0xffu;
#if CC_POST_RMS
    u32 rms_dim = (post >> 16u) & 0xffu;
#else
    (void)eps;
#endif
    post &= 0xffu;
    bool x_bf16 = (io_flags & 1u) != 0u, out_bf16 = (io_flags & 4u) != 0u;
    __shared__ int sm_lag[CC_RTILE][CC_MAX_HIST + 1u];
    __shared__ u32 sm_trow[CC_RTILE], sm_slot[CC_RTILE], sm_mask[CC_SPAN_WARPS], sm_flag;
    u32 hist_len = (taps - 1u) * dilation;
    if (phase != 0u) {
        cc_state_body(x, slots, positions, state, keep, rows, seqs, width, hist_len, x_bf16,
                      sm_lag[0], sm_mask, sm_slot[0], sm_flag);
        return;
    }
    u32 c_blocks = (width + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u);
    u32 cb = blockIdx.x % c_blocks, rb = blockIdx.x / c_blocks, r0 = rb * CC_RTILE;
    if (r0 >= rows) return;
    u32 rn = (rows - r0 < CC_RTILE) ? (rows - r0) : CC_RTILE, tid = threadIdx.x, c = (cb * CC_THREADS + tid) << 2u;
    u32 s0 = slots[r0], p0 = positions[r0];
    bool ok_tile = (s0 < seqs) && (0xFFFFFFFFu - p0 >= rn - 1u);
    if (ok_tile) for (u32 i = tid; i < rn; i += CC_THREADS)
        if (slots[r0 + i] != s0 || positions[r0 + i] != p0 + i) ok_tile = false;
    bool ok_prev = ok_tile && (r0 >= hist_len) && (p0 >= hist_len);
    if (ok_prev) {
        u32 base_r = r0 - hist_len, base_p = p0 - hist_len;
        for (u32 i = tid; i < hist_len; i += CC_THREADS)
            if (slots[base_r + i] != s0 || positions[base_r + i] != base_p + i) ok_prev = false;
        if (tid == 0u && base_r > 0u)
            ok_prev = ok_prev && (slots[base_r - 1u] == s0) && (positions[base_r - 1u] != base_p);
    }
    bool contig = (__syncthreads_and(ok_prev) != 0), contig_tile = false;
    if (!contig) {
        contig_tile = (__syncthreads_and(ok_tile) != 0);
        if (contig_tile) {
            if (r0 == 0u) {
                if (tid == 0u) {
                    sm_lag[0][0] = 0;
                    for (u32 l = 1u; l <= hist_len; l++) sm_lag[0][l] = (p0 == 0u) ? -1 : (-2 - int(hist_len - l));
                }
                prim::block_sync();
            } else {
                cc_scan_back_slot(slots, positions, r0, s0, hist_len, 1u, r0, p0, 0u, tid,
                                  sm_lag[0], sm_mask, sm_slot[0], sm_flag);
                // Fall back when earlier row shares position p0.
                if (sm_lag[0][0] != int(r0)) contig_tile = false;
                prim::block_sync();
            }
        }
        if (!contig_tile) {
            for (u32 i = tid; i < rn; i += CC_THREADS)
                cc_resolve_row(slots, positions, r0 + i, hist_len, sm_lag[i], sm_trow[i], sm_slot[i]);
            prim::block_sync();
        }
    }
    if (c >= width) return;
    if ((contig || contig_tile) && taps == 4u && dilation == 1u) {
        float4 w0, w1, w2, w3, h0, h1, h2;
        if constexpr (!DYNAMIC) cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        u64 st_base = (u64(s0) * 3ull) * width + c;
        h0 = contig ? cc_ld4(x, u64(r0 - 3u) * width + c, x_bf16) : cc_ld_hist(sm_lag[0][3], x, state, st_base, width, c, x_bf16);
        h1 = contig ? cc_ld4(x, u64(r0 - 2u) * width + c, x_bf16) : cc_ld_hist(sm_lag[0][2], x, state, st_base, width, c, x_bf16);
        h2 = contig ? cc_ld4(x, u64(r0 - 1u) * width + c, x_bf16) : cc_ld_hist(sm_lag[0][1], x, state, st_base, width, c, x_bf16);
        if constexpr (!DYNAMIC) if (x_bf16 && out_bf16 && (post == 4u || post == 5u)) {
            bool mid_bf16 = (io_flags & 8u) != 0u;
            for (u32 rt = 0u; rt < rn; rt++) {
                u64 row_off = u64(r0 + rt) * width + c;
                float4 cur = cc_ld_bf16_4(x, row_off), sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
#if CC_POST_RMS
                float4 y = (post == 5u) ? cc_silu_rms4(sum, eps, scale, rms_dim, io_flags)
                                        : cc_silu4(mid_bf16 ? cc_round_bf16_4(sum) : sum);
#else
                float4 y = cc_silu4(mid_bf16 ? cc_round_bf16_4(sum) : sum);
#endif
                cc_st_bf16_4(out, row_off, y);
                h0 = h1; h1 = h2; h2 = cur;
            }
            return;
        }
        for (u32 rt = 0u; rt < rn; rt++) {
            u64 row_off = u64(r0 + rt) * width + c;
            float4 cur = cc_ld4(x, row_off, x_bf16);
            if constexpr (DYNAMIC) cc_ld_w4<W_BF16>(w, row_off, w0, w1, w2, w3);
            float4 sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
#if CC_POST_RMS
            float4 y = (post == 5u) ? cc_silu_rms4(sum, eps, scale, rms_dim, io_flags)
                                    : cc_post4_cur(sum, cur, res, row_off, scale, post, io_flags);
#else
            float4 y = cc_post4_cur(sum, cur, res, row_off, scale, post, io_flags);
#endif
            cc_st4(out, row_off, y, out_bf16);
            h0 = h1; h1 = h2; h2 = cur;
        }
        return;
    }
    if constexpr (!DYNAMIC) if ((contig || contig_tile) && taps == 4u) {
        float4 w0, w1, w2, w3;
        cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        u64 st_base = (u64(s0) * hist_len) * width + c;
        auto ld_at = [&](u32 rt, u32 l) -> float4 {
            return (contig || rt >= l) ? cc_ld4(x, u64(r0 + rt - l) * width + c, x_bf16)
                                       : cc_ld_hist(sm_lag[0][l - rt], x, state, st_base, width, c, x_bf16);
        };
        for (u32 rt = 0u; rt < rn; rt++) {
            u64 row_off = u64(r0 + rt) * width + c;
            float4 cur = cc_ld4(x, row_off, x_bf16);
            float4 sum = cc_tap4(ld_at(rt, 3u * dilation), ld_at(rt, 2u * dilation), ld_at(rt, dilation), cur, w0, w1, w2, w3);
#if CC_POST_RMS
            float4 y = (post == 5u) ? cc_silu_rms4(sum, eps, scale, rms_dim, io_flags)
                                    : cc_post4_cur(sum, cur, res, row_off, scale, post, io_flags);
#else
            float4 y = cc_post4_cur(sum, cur, res, row_off, scale, post, io_flags);
#endif
            cc_st4(out, row_off, y, out_bf16);
        }
        return;
    }
    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt, s = (contig || contig_tile) ? s0 : sm_slot[rt];
        u64 row_off = u64(r) * width + c, st_base = (u64(s) * hist_len) * width + c;
        u64 wc_base = DYNAMIC ? (u64((contig || contig_tile) ? r : sm_trow[rt]) * width + c) : u64(c);
        float4 sum = cc_f4_zero();
        for (u32 j = 0u; j < taps; j++) {
            u32 l = (taps - 1u - j) * dilation;
            float4 xv = cc_f4_zero();
            if (contig || (contig_tile && rt >= l)) xv = cc_ld4(x, u64(r - l) * width + c, x_bf16);
            else if (contig_tile) xv = cc_ld_hist(sm_lag[0][l - rt], x, state, st_base, width, c, x_bf16);
            else {
                int idx = sm_lag[rt][l];
                if (idx >= 0) xv = cc_ld4(x, u64(idx) * width + c, x_bf16);
                else if (idx <= -2 && s < seqs) xv = cc_ld_f4(state + st_base + u64(-2 - idx) * width);
            }
            sum = cc_fma4(xv, cc_ld_wt<W_BF16>(w, wc_base, taps, j), sum);
        }
#if CC_POST_RMS
        float4 y = (post == 5u) ? cc_silu_rms4(sum, eps, scale, rms_dim, io_flags)
                                : cc_post4(sum, x, res, row_off, scale, post, io_flags);
#else
        float4 y = cc_post4(sum, x, res, row_off, scale, post, io_flags);
#endif
        cc_st4(out, row_off, y, out_bf16);
    }
}

// Warp-parallel scan of matching slot rows (rows <= 64).
TESSERA_FN u32 cc_scan_slot_rows(
    const u32* __restrict__ slots, const u32* __restrict__ positions, u32 rows, u32 s, u32 tid,
    u32 sm_row[CC_ROWS_MAX], u32 sm_pos[CC_ROWS_MAX]) {
    bool h0 = (tid < rows) && (slots[tid] == s), h1 = (rows > 32u) && (tid + 32u < rows) && (slots[tid + 32u] == s);
    u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = (rows > 32u) ? __ballot_sync(0xFFFFFFFFu, h1) : 0u;
    if ((m0 | m1) == 0u) return 0u;
    u32 p0 = h0 ? positions[tid] : 0u, p1 = h1 ? positions[tid + 32u] : 0u;
    u32 c0 = __popc(m0), n_hit = c0 + __popc(m1), lane_mask = (1u << tid) - 1u;
    if (h0) { u32 idx = __popc(m0 & lane_mask); sm_row[idx] = tid; sm_pos[idx] = p0; }
    if (h1) { u32 idx = c0 + __popc(m1 & lane_mask); sm_row[idx] = tid + 32u; sm_pos[idx] = p1; }
    __syncwarp();
    return n_hit;
}
// Resolves slot and channel offset for single-row launches.
TESSERA_FN bool cc_row1_loc(const u32* __restrict__ slots, u32 seqs, u32 width, u32 c_blocks, u32 tid, u32& s, u32& c) {
    u32 cb = (gridDim.x == c_blocks) ? blockIdx.x : (blockIdx.x % c_blocks);
    s = slots[0];
    if (s >= seqs || (gridDim.x != c_blocks && (blockIdx.x / c_blocks) != s)) return false;
    c = (cb * CC_ROWS_THREADS + tid) << 2u;
    return c < width;
}
// Commit kept state from scanned rows.
TESSERA_FN void cc_commit_core(
    const float* __restrict__ x, const float* state, float* keep, u32 n_hit, u32 tid, u32 s,
    u32 c, u32 width, u32 hist_len, bool x_bf16, const u32* sm_row, const u32* sm_pos, int* sm_h) {
    if (tid == 0u) {
        for (u32 k = 0u; k < hist_len; k++) sm_h[k] = -1;
        u32 got = 0u, cand = sm_row[n_hit - 1u], cpos = sm_pos[n_hit - 1u];
        bool fresh = false;
        for (int i = int(n_hit) - 2; i >= 0; i--) {
            u32 p = sm_pos[i];
            if (p == cpos) { cand = sm_row[i]; }
            else {
                sm_h[hist_len - 1u - got++] = int(cand);
                if (cpos == 0u || got == hist_len) { fresh = true; break; }
                cand = sm_row[i]; cpos = p;
            }
        }
        if (!fresh) { sm_h[hist_len - 1u - got++] = int(cand); fresh = (cpos == 0u || got == hist_len); }
        if (!fresh) for (u32 k = 0u; k < hist_len - got; k++) sm_h[k] = -2 - int(k + got);
    }
    __syncwarp();
    if (c >= width) return;
    u64 base = (u64(s) * hist_len) * width + c;
    if (hist_len == 3u) {
        cc_st_st3(keep, base, width, cc_ld_hist(sm_h[0], x, state, base, width, c, x_bf16),
                  cc_ld_hist(sm_h[1], x, state, base, width, c, x_bf16),
                  cc_ld_hist(sm_h[2], x, state, base, width, c, x_bf16));
        return;
    }
    for (u32 k = 0u; k < hist_len; k++)
        cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, state, base, width, c, x_bf16));
}
// Single-warp vectorized per-slot commit for short batches.
TESSERA_FN void cc_commit_body(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len) {
    bool x_bf16 = ((hist_len >> 8u) & 1u) != 0u;
    hist_len &= 0xffu;
    if (rows == 0u) return;
    u32 c_blocks = (width + 127u) >> 7u, tid = threadIdx.x;
    if (rows == 1u) {
        u32 s, c;
        if (!cc_row1_loc(slots, seqs, width, c_blocks, tid, s, c)) return;
        u32 pos = positions[0];
        u64 base = (u64(s) * hist_len) * width + c;
        float4 cur = cc_ld4(x, u64(c), x_bf16);
        if (hist_len == 3u) {
            float4 h1 = (pos == 0u) ? cc_f4_zero() : cc_ld_f4(state + base + width);
            float4 h2 = (pos == 0u) ? cc_f4_zero() : cc_ld_f4(state + base + 2ull * width);
            cc_st_st3(keep, base, width, h1, h2, cur);
            return;
        }
        for (u32 k = 0u; k + 1u < hist_len; k++)
            cc_st_f4(keep + base + u64(k) * width, (pos == 0u) ? cc_f4_zero() : cc_ld_f4(state + base + u64(k + 1u) * width));
        cc_st_f4(keep + base + u64(hist_len - 1u) * width, cur);
        return;
    }
    u32 cb = blockIdx.x % c_blocks, s = blockIdx.x / c_blocks;
    if (s >= seqs) return;
    __shared__ u32 sm_row[CC_ROWS_MAX], sm_pos[CC_ROWS_MAX];
    __shared__ int sm_h[CC_MAX_HIST];
    u32 n_hit = cc_scan_slot_rows(slots, positions, rows, s, tid, sm_row, sm_pos);
    if (n_hit == 0u) return;
    cc_commit_core(x, state, keep, n_hit, tid, s, (cb * CC_ROWS_THREADS + tid) << 2u, width, hist_len, x_bf16, sm_row, sm_pos, sm_h);
}
// Single-warp vectorized per-slot scan for short batches.
template <bool W_BF16, bool DYNAMIC>
TESSERA_FN void cc_rows_body(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state,
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps,
    u32 dilation, u32 post, u32 mode) {
    if (rows == 0u) return;
    u32 io_flags = post >> 8u;
    post &= 0xffu;
    bool x_bf16 = (io_flags & 1u) != 0u, out_bf16 = (io_flags & 4u) != 0u;
    u32 c_blocks = (width + 127u) >> 7u, tid = threadIdx.x, hist_len = (taps - 1u) * dilation;
    // Zero-SMEM single-row fast path.
    if (rows == 1u && mode != 2u && taps == 4u && dilation == 1u) {
        u32 s, c;
        if (!cc_row1_loc(slots, seqs, width, c_blocks, tid, s, c)) return;
        u64 base = (u64(s) * 3ull) * width + c;
        float4 w0, w1, w2, w3, h0, h1, h2, cur = cc_ld4(x, u64(c), x_bf16);
        cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        cc_ld_st3(state, base, width, positions[0] != 0u, h0, h1, h2);
        float4 sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
        cc_st4(out, u64(c), cc_post4_cur(sum, cur, res, u64(c), scale, post, io_flags), out_bf16);
        if (mode == 0u) cc_st_st3(keep, base, width, h1, h2, cur);
        return;
    }
    bool compact1 = (gridDim.x == c_blocks && rows == 1u);
    u32 cb = compact1 ? blockIdx.x : (blockIdx.x % c_blocks), s = compact1 ? slots[0] : (blockIdx.x / c_blocks);
    if (s >= seqs) return;
    __shared__ u32 sm_row[CC_ROWS_MAX], sm_pos[CC_ROWS_MAX];
    __shared__ int sm_h[CC_MAX_HIST];
    u32 n_hit = cc_scan_slot_rows(slots, positions, rows, s, tid, sm_row, sm_pos);
    if (n_hit == 0u) return;
    u32 c = (cb * CC_ROWS_THREADS + tid) << 2u;
    if (mode == 2u) { cc_commit_core(x, state, keep, n_hit, tid, s, c, width, hist_len, x_bf16, sm_row, sm_pos, sm_h); return; }
    u64 base = (u64(s) * hist_len) * width + c;
    if (taps == 4u && dilation == 1u) {
        bool fast_mono = false;
        if constexpr (!DYNAMIC) if (n_hit <= 32u)
            fast_mono = __all_sync(0xFFFFFFFFu, (tid >= n_hit) || tid == 0u || (sm_pos[tid] != 0u && sm_pos[tid] != sm_pos[tid - 1u]));
        if (c >= width) return;
        float4 w0, w1, w2, w3, h0, h1, h2;
        if constexpr (!DYNAMIC) cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        cc_ld_st3(state, base, width, sm_pos[0] != 0u, h0, h1, h2);
        if constexpr (!DYNAMIC) if (fast_mono) {
            if (x_bf16 && out_bf16 && post == 4u) {
                bool mid_bf16 = (io_flags & 8u) != 0u;
                u64 off = u64(sm_row[0]) * width + c;
                float4 cur = cc_ld_bf16_4(x, off);
                for (u32 i = 0u; i < n_hit; i++) {
                    u64 next_off = (i + 1u < n_hit) ? (u64(sm_row[i + 1u]) * width + c) : off;
                    float4 nxt = (i + 1u < n_hit) ? cc_ld_bf16_4(x, next_off) : cur;
                    float4 sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
                    cc_st_bf16_4(out, off, cc_silu4(mid_bf16 ? cc_round_bf16_4(sum) : sum));
                    h0 = h1; h1 = h2; h2 = cur; cur = nxt; off = next_off;
                }
            } else {
                for (u32 i = 0u; i < n_hit; i++) {
                    u64 off = u64(sm_row[i]) * width + c;
                    float4 cur = cc_ld4(x, off, x_bf16), sum = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
                    cc_st4(out, off, cc_post4_cur(sum, cur, res, off, scale, post, io_flags), out_bf16);
                    h0 = h1; h1 = h2; h2 = cur;
                }
            }
            if (mode == 0u) cc_st_st3(keep, base, width, h0, h1, h2);
            return;
        }
        u32 prev = 0u;
        float4 last = cc_f4_zero();
        for (u32 i = 0u; i < n_hit; i++) {
            u32 r = sm_row[i], pos = sm_pos[i];
            if (i > 0u && pos == 0u && prev != 0u) h0 = h1 = h2 = cc_f4_zero();
            u64 row_off = u64(r) * width + c;
            if (i == 0u || pos != prev) {
                if constexpr (DYNAMIC) cc_ld_w4<W_BF16>(w, row_off, w0, w1, w2, w3);
                float4 cur = cc_ld4(x, row_off, x_bf16);
                last = cc_tap4(h0, h1, h2, cur, w0, w1, w2, w3);
                h0 = h1; h1 = h2; h2 = cur; prev = pos;
                cc_st4(out, row_off, cc_post4_cur(last, cur, res, row_off, scale, post, io_flags), out_bf16);
            } else {
                cc_st4(out, row_off, cc_post4(last, x, res, row_off, scale, post, io_flags), out_bf16);
            }
        }
        if (mode == 0u) cc_st_st3(keep, base, width, h0, h1, h2);
        return;
    }
    u32 prev = 0u;
    float4 last = cc_f4_zero();
    for (u32 i = 0u; i < n_hit; i++) {
        u32 r = sm_row[i], pos = sm_pos[i];
        if (tid == 0u) {
            if (i == 0u) for (u32 k = 0u; k < hist_len; k++) sm_h[k] = (pos == 0u) ? -1 : (-2 - int(k));
            else if (pos == 0u && prev != 0u) for (u32 k = 0u; k < hist_len; k++) sm_h[k] = -1;
        }
        __syncwarp();
        u64 row_off = u64(r) * width + c;
        if (i == 0u || pos != prev) {
            if (c < width) {
                u64 wc_base = DYNAMIC ? row_off : u64(c);
                float4 sum = cc_f4_zero();
                for (u32 j = 0u; j + 1u < taps; j++)
                    sum = cc_fma4(cc_ld_hist(sm_h[j * dilation], x, state, base, width, c, x_bf16),
                                  cc_ld_wt<W_BF16>(w, wc_base, taps, j), sum);
                sum = cc_fma4(cc_ld4(x, row_off, x_bf16), cc_ld_wt<W_BF16>(w, wc_base, taps, taps - 1u), sum);
                last = sum;
            }
            __syncwarp();
            if (tid == 0u) { for (u32 k = 0u; k + 1u < hist_len; k++) sm_h[k] = sm_h[k + 1u]; sm_h[hist_len - 1u] = int(r); }
            prev = pos;
        }
        if (c < width) cc_st4(out, row_off, cc_post4(last, x, res, row_off, scale, post, io_flags), out_bf16);
    }
    if (mode == 0u) {
        __syncwarp();
        if (c < width) for (u32 k = 0u; k < hist_len; k++)
            cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, state, base, width, c, x_bf16));
    }
}

}  // namespace
#if CC_POST_RMS
#define CUDA_CONV_SPAN_ENTRY(NAME, W_BF16, DYNAMIC) \
extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(NAME)( \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, \
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state, \
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, \
    u32 taps, u32 dilation, u32 post, u32 phase, float eps) { \
    TESSERA_PDL(); \
    cc_span_body<W_BF16, DYNAMIC>(x, w, slots, positions, res, state, out, keep, scale, rows, seqs, width, taps, dilation, post, phase, eps); \
}
#else
#define CUDA_CONV_SPAN_ENTRY(NAME, W_BF16, DYNAMIC) \
extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(NAME)( \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, \
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state, \
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, \
    u32 taps, u32 dilation, u32 post, u32 phase) { \
    TESSERA_PDL(); \
    cc_span_body<W_BF16, DYNAMIC>(x, w, slots, positions, res, state, out, keep, scale, rows, seqs, width, taps, dilation, post, phase, 0.0f); \
}
#endif
#define CUDA_CONV_ROWS_ENTRY(NAME, W_BF16, DYNAMIC) \
extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void CC_IO_NAME(NAME)( \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots, \
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state, \
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps, \
    u32 dilation, u32 post, u32 mode) { \
    TESSERA_PDL(); \
    cc_rows_body<W_BF16, DYNAMIC>(x, w, slots, positions, res, state, out, keep, scale, rows, seqs, width, taps, dilation, post, mode); \
}
extern "C" __global__ __launch_bounds__(CC_ROWS_THREADS, CC_ROWS_BLK) void CC_IO_NAME(cc_commit32)(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len) {
    TESSERA_PDL();
    cc_commit_body(x, slots, positions, state, keep, rows, seqs, width, hist_len);
}
CUDA_CONV_SPAN_ENTRY(cc_span64_f32_s, false, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_s, true, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_f32_d, false, true)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_d, true, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_s, false, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_s, true, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_d, false, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_d, true, true)
#endif
