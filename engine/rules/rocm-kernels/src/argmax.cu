// Wave32 HIP argmax and fused norm-RoPE kernels.

#include <tessera/1/core>
#include "peaks.cuh"

using namespace tessera;

#if defined(NR_ANGLES) || defined(NR_MODE)

namespace {

TESSERA_FN void nr_sincos_pair(u32 pos, u32 pair, u32 turned, float freq_step, float& c, float& s) {
    if (pair >= turned) {
        c = 1.0f;
        s = 0.0f;
        return;
    }
    float turn = exp2f(float(pair) * freq_step);
    float pf = float(pos);
    float phase;
    if (pos < 2048u) {
        phase = pf * turn;
    } else {
        float p_hi = pf * turn;
        float p_lo = fmaf(pf, turn, -p_hi);
        float k = float(u32(p_hi * 0.15915494f + 0.5f));
        float kh = __uint_as_float(__float_as_uint(k) & 0xfffff000u);
        float r = (p_hi - kh * 6.283203125f) - (k - kh) * 6.283203125f + p_lo;
        phase = (r + kh * 1.7814338e-5f) + (k - kh) * 1.7814338e-5f + k * 3.4822065e-9f;
    }
    sincosf(phase, &s, &c);
}

}  // namespace

#endif

#ifdef NR_ANGLES

#define NR_ANG_BOUNDS __launch_bounds__(NR_ANG_THREADS)

// Shared cosine/sine table per position and pair as float2.
extern "C" __global__ NR_ANG_BOUNDS void rocm_rope_angles_k(
    const u32* __restrict__ pos, float2* __restrict__ out, u32 positions, u32 pairs, u32 turned,
    float freq_step) {
    u64 gid = u64(blockIdx.x) * NR_ANG_THREADS + threadIdx.x;
    u64 total = u64(positions) * pairs;
    if (gid >= total) return;
    u32 s = u32(gid / pairs);
    u32 pair = u32(gid - u64(s) * pairs);
    float c, sn;
    nr_sincos_pair(pos[s], pair, turned, freq_step, c, sn);
    out[gid] = make_float2(c, sn);
}

#elif defined(NR_MODE)

#if defined(NR_WAVES) && NR_WAVES > 0
#define NR_BOUNDS __launch_bounds__(NR_WARPS * 32u) __attribute__((amdgpu_waves_per_eu(NR_WAVES, 16)))
#else
#define NR_BOUNDS __launch_bounds__(NR_WARPS * 32u)
#endif

namespace {

template <bool BF16>
TESSERA_FN float nr_rd1(const u8* p, u64 idx) {
    if constexpr (BF16) return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

template <bool BF16>
TESSERA_FN void nr_wr1(u8* p, u64 idx, float v) {
    if constexpr (BF16) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}

TESSERA_FN void nr_unpack2(u32 raw, float* dst) {
    dst[0] = prim::from_bf16(u16(raw));
    dst[1] = prim::from_bf16(u16(raw >> 16u));
}

template <bool BF16, u32 PPL>
TESSERA_FN void nr_rd_vec(const u8* p, u64 off, float (&dst)[PPL]) {
    if constexpr (BF16) {
        const u16* bp = reinterpret_cast<const u16*>(p) + off;
        if constexpr (PPL == 8u) {
            uint4 v = *reinterpret_cast<const uint4*>(bp);
            nr_unpack2(v.x, dst);
            nr_unpack2(v.y, dst + 2);
            nr_unpack2(v.z, dst + 4);
            nr_unpack2(v.w, dst + 6);
        } else if constexpr (PPL == 4u) {
            uint2 v = *reinterpret_cast<const uint2*>(bp);
            nr_unpack2(v.x, dst);
            nr_unpack2(v.y, dst + 2);
        } else {
            nr_unpack2(*reinterpret_cast<const u32*>(bp), dst);
        }
    } else {
        const float* fp = reinterpret_cast<const float*>(p) + off;
        if constexpr (PPL == 8u) {
            float4 a = *reinterpret_cast<const float4*>(fp);
            float4 b = *reinterpret_cast<const float4*>(fp + 4);
            dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
            dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
        } else if constexpr (PPL == 4u) {
            float4 a = *reinterpret_cast<const float4*>(fp);
            dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        } else {
            float2 a = *reinterpret_cast<const float2*>(fp);
            dst[0] = a.x; dst[1] = a.y;
        }
    }
}

template <bool BF16, u32 PPL>
TESSERA_FN void nr_wr_vec(u8* p, u64 off, const float (&src)[PPL]) {
    if constexpr (BF16) {
        u16* bp = reinterpret_cast<u16*>(p) + off;
        if constexpr (PPL == 8u) {
            *reinterpret_cast<uint4*>(bp) = make_uint4(
                prim::to_bf16x2(src[0], src[1]), prim::to_bf16x2(src[2], src[3]),
                prim::to_bf16x2(src[4], src[5]), prim::to_bf16x2(src[6], src[7]));
        } else if constexpr (PPL == 4u) {
            *reinterpret_cast<uint2*>(bp) = make_uint2(
                prim::to_bf16x2(src[0], src[1]), prim::to_bf16x2(src[2], src[3]));
        } else {
            *reinterpret_cast<u32*>(bp) = prim::to_bf16x2(src[0], src[1]);
        }
    } else {
        float* fp = reinterpret_cast<float*>(p) + off;
        if constexpr (PPL == 8u) {
            *reinterpret_cast<float4*>(fp) = make_float4(src[0], src[1], src[2], src[3]);
            *reinterpret_cast<float4*>(fp + 4) = make_float4(src[4], src[5], src[6], src[7]);
        } else if constexpr (PPL == 4u) {
            *reinterpret_cast<float4*>(fp) = make_float4(src[0], src[1], src[2], src[3]);
        } else {
            *reinterpret_cast<float2*>(fp) = make_float2(src[0], src[1]);
        }
    }
}

template <u32 PPL>
TESSERA_FN void nr_rd_freqs(const float* freqs, u64 f_off, float (&cs)[PPL], float (&sn)[PPL]) {
    const float4* fp = reinterpret_cast<const float4*>(freqs + f_off);
#pragma unroll
    for (u32 i = 0u; i < PPL / 2u; i++) {
        float4 v = fp[i];
        cs[2u * i] = v.x;
        sn[2u * i] = v.y;
        cs[2u * i + 1u] = v.z;
        sn[2u * i + 1u] = v.w;
    }
}

template <u32 PPL>
TESSERA_FN void nr_run_fast(const u8* x, const u8* aux, const u8* w, u8* out, u32 heads, u32 width,
                            u32 turned, u32 src_stride, u32 col_off, float eps, float freq_step,
                            u32 s, u32 h_beg, u32 h_end, u32 lane) {
    constexpr bool X_BF = NR_X_BF16 != 0;
    constexpr bool W_BF = NR_W_BF16 != 0;
    constexpr bool Y_BF = NR_Y_BF16 != 0;
    constexpr bool WGT = NR_WGT != 0;
    constexpr bool OTF = NR_OTF != 0;
    constexpr u32 PAIRS = 32u * PPL;
    u32 p0 = lane * PPL;
    float cs[PPL], sn[PPL];
    if constexpr (OTF) {
        u32 pos_s = reinterpret_cast<const u32*>(aux)[s];
#pragma unroll
        for (u32 i = 0u; i < PPL; i++) {
            nr_sincos_pair(pos_s, p0 + i, turned, freq_step, cs[i], sn[i]);
        }
    } else {
        nr_rd_freqs<PPL>(reinterpret_cast<const float*>(aux), u64(s) * width + u64(p0) * 2u, cs,
                         sn);
    }
    float wa[PPL], wb[PPL];
    if constexpr (WGT) {
        nr_rd_vec<W_BF, PPL>(w, p0, wa);
        nr_rd_vec<W_BF, PPL>(w, PAIRS + p0, wb);
    }
    float inv_w = 1.0f / float(width);
    for (u32 h = h_beg; h < h_end; h++) {
        u64 src_off = u64(s) * src_stride + col_off + u64(h) * width;
        u64 dst_off = (u64(s) * heads + h) * width;
        float xa[PPL], xb[PPL];
        nr_rd_vec<X_BF, PPL>(x, src_off + p0, xa);
        nr_rd_vec<X_BF, PPL>(x, src_off + PAIRS + p0, xb);
        float sq = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < PPL; i++) {
            sq = fmaf(xa[i], xa[i], sq);
            sq = fmaf(xb[i], xb[i], sq);
        }
        float inv = rsqrtf(prim::wave_sum_f32(sq) * inv_w + eps);
        float oa[PPL], ob[PPL];
#pragma unroll
        for (u32 i = 0u; i < PPL; i++) {
            float a = xa[i] * inv;
            float b = xb[i] * inv;
            if constexpr (WGT) {
                a *= wa[i];
                b *= wb[i];
            }
            oa[i] = fmaf(-b, sn[i], a * cs[i]);
            ob[i] = fmaf(b, cs[i], a * sn[i]);
        }
        nr_wr_vec<Y_BF, PPL>(out, dst_off + p0, oa);
        nr_wr_vec<Y_BF, PPL>(out, dst_off + PAIRS + p0, ob);
    }
}

}  // namespace

// Wave32 vectorized fused RMSNorm and rotary embedding kernel.
extern "C" __global__ NR_BOUNDS void rocm_norm_rope_k(
    const u8* x, const u8* aux, const u8* w, u8* out, u32 positions, u32 heads, u32 width,
    u32 turned, u32 src_stride, u32 col_off, float eps, float freq_step) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 wid = blockIdx.x * NR_WARPS + (tid >> 5u);
    u32 s, h_beg, h_end;
    if constexpr (NR_MULTI != 0) {
        if (wid >= positions) return;
        s = wid;
        h_beg = 0u;
        h_end = heads;
    } else {
        if (wid >= positions * heads) return;
        s = wid / heads;
        h_beg = wid - s * heads;
        h_end = h_beg + 1u;
    }
#if NR_PPL > 0
    nr_run_fast<NR_PPL>(x, aux, w, out, heads, width, turned, src_stride, col_off, eps, freq_step,
                        s, h_beg, h_end, lane);
#else
    constexpr bool X_BF = NR_X_BF16 != 0;
    constexpr bool W_BF = NR_W_BF16 != 0;
    constexpr bool Y_BF = NR_Y_BF16 != 0;
    constexpr bool WGT = NR_WGT != 0;
    constexpr bool ADJ = NR_ADJ != 0;
    constexpr bool OTF = NR_OTF != 0;
    u32 pairs = width >> 1u;
    float inv_w = 1.0f / float(width);
    u32 pos_s = OTF ? reinterpret_cast<const u32*>(aux)[s] : 0u;
    const float2* fp = reinterpret_cast<const float2*>(aux) + u64(s) * pairs;
    for (u32 h = h_beg; h < h_end; h++) {
        u64 src_off = u64(s) * src_stride + col_off + u64(h) * width;
        u64 dst_off = (u64(s) * heads + h) * width;
        float sq = 0.0f;
        for (u32 c = lane; c < width; c += 32u) {
            float v = nr_rd1<X_BF>(x, src_off + c);
            sq = fmaf(v, v, sq);
        }
        float inv = rsqrtf(prim::wave_sum_f32(sq) * inv_w + eps);
        for (u32 p = lane; p < pairs; p += 32u) {
            u32 ca = ADJ ? (2u * p) : p;
            u32 cb = ADJ ? (ca + 1u) : (pairs + p);
            float a = nr_rd1<X_BF>(x, src_off + ca) * inv;
            float b = nr_rd1<X_BF>(x, src_off + cb) * inv;
            if constexpr (WGT) {
                a *= nr_rd1<W_BF>(w, ca);
                b *= nr_rd1<W_BF>(w, cb);
            }
            float cs, sn;
            if constexpr (OTF) {
                nr_sincos_pair(pos_s, p, turned, freq_step, cs, sn);
            } else {
                float2 f = fp[p];
                cs = f.x;
                sn = f.y;
            }
            nr_wr1<Y_BF>(out, dst_off + ca, fmaf(-b, sn, a * cs));
            nr_wr1<Y_BF>(out, dst_off + cb, fmaf(b, cs, a * sn));
        }
    }
#endif
}

#else

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ARGMAX_WARPS = ARGMAX_THREADS / 32u;

// Vectorized 16-byte aligned f32 scan over [from, to).
TESSERA_FN void scan_f32(
    const float* row_ptr, u32 from, u32 to, u32 tid, float& best, u32& arg) {
    u32 count = to - from;
    unsigned long long addr = reinterpret_cast<unsigned long long>(row_ptr + from);
    u32 rem = static_cast<u32>((addr & 15u) >> 2u);
    u32 lead = (rem == 0u) ? 0u : (4u - rem);
    if (lead > count) lead = count;
    if (tid < lead) {
        u32 i = from + tid;
        argmax_update(row_ptr[i], i, best, arg);
    }
    u32 vstart = from + lead;
    u32 vcount = (to - vstart) >> 2u;
    const float4* vptr = reinterpret_cast<const float4*>(row_ptr + vstart);
    for (u32 v = tid; v < vcount; v += ARGMAX_THREADS) {
        float4 d = vptr[v];
        u32 base = vstart + (v << 2u);
        argmax_update(d.x, base + 0u, best, arg);
        argmax_update(d.y, base + 1u, best, arg);
        argmax_update(d.z, base + 2u, best, arg);
        argmax_update(d.w, base + 3u, best, arg);
    }
    u32 tstart = vstart + (vcount << 2u);
    if (tstart + tid < to) {
        u32 i = tstart + tid;
        argmax_update(row_ptr[i], i, best, arg);
    }
}

// Vectorized 16-byte aligned bf16 scan over [from, to).
TESSERA_FN void scan_bf16(
    const u16* row_ptr, u32 from, u32 to, u32 tid, float& best, u32& arg) {
    u32 count = to - from;
    unsigned long long addr = reinterpret_cast<unsigned long long>(row_ptr + from);
    u32 rem = static_cast<u32>((addr & 15u) >> 1u);
    u32 lead = (rem == 0u) ? 0u : (8u - rem);
    if (lead > count) lead = count;
    if (tid < lead) {
        u32 i = from + tid;
        argmax_update(prim::from_bf16(row_ptr[i]), i, best, arg);
    }
    u32 vstart = from + lead;
    u32 vcount = (to - vstart) >> 3u;
    const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr + vstart);
    for (u32 v = tid; v < vcount; v += ARGMAX_THREADS) {
        uint4 d = vptr[v];
        u32 base = vstart + (v << 3u);
        u32 words[4] = {d.x, d.y, d.z, d.w};
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 w = words[k];
            argmax_update(prim::from_bf16(static_cast<u16>(w & 0xffffu)), base + 2u * k, best, arg);
            argmax_update(prim::from_bf16(static_cast<u16>(w >> 16u)), base + 2u * k + 1u, best, arg);
        }
    }
    u32 tstart = vstart + (vcount << 3u);
    if (tstart + tid < to) {
        u32 i = tstart + tid;
        argmax_update(prim::from_bf16(row_ptr[i]), i, best, arg);
    }
}

// Scans row elements [from, to) of `x` in either form.
TESSERA_FN void scan_row(
    const u8* x, u64 off, u32 from, u32 to, u32 is_bf16, float& best, u32& arg) {
    u32 tid = threadIdx.x;
    if (is_bf16 != 0u) {
        scan_bf16(reinterpret_cast<const u16*>(x) + off, from, to, tid, best, arg);
    } else {
        scan_f32(reinterpret_cast<const float*>(x) + off, from, to, tid, best, arg);
    }
}

TESSERA_FN float load_elem(const u8* x, u64 at, u32 is_bf16) {
    if (is_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(x)[at]);
    }
    return reinterpret_cast<const float*>(x)[at];
}

}  // namespace

// Single-launch vectorized argmax: one 256-thread block per row.
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_row(
    const u8* x,
    u32* out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 is_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    float best = argmax_neg_inf();
    u32 arg = width;
    scan_row(x, u64(row) * width, 0u, width, is_bf16, best, arg);
    arg = argmax_block<ARGMAX_WARPS>(best, arg, width);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Stage 1 split-width argmax: one 256-thread block per (row, part).
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_part(
    const u8* x,
    u32* peaks,
    u32 rows,
    u32 width,
    u32 parts,
    u32 is_bf16) {
    u32 part = blockIdx.x;
    u32 row = blockIdx.y;
    if (part >= parts || row >= rows) return;
    u32 span = (width + parts - 1u) / parts;
    u32 from = part * span;
    u32 to = from + span;
    if (to > width) to = width;
    float best = argmax_neg_inf();
    u32 arg = width;
    if (from < to) scan_row(x, u64(row) * width, from, to, is_bf16, best, arg);
    arg = argmax_block<ARGMAX_WARPS>(best, arg, width);
    if (threadIdx.x == 0u) {
        peaks[u64(row) * parts + part] = arg;
    }
}

// Stage 2 split-width argmax reduction across chunk peaks.
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_fin(
    const u8* x,
    const u32* peaks,
    u32* out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole,
    u32 is_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u64 off = u64(row) * width;
    const u32* row_p = peaks + u64(row) * parts;
    auto peak = [&](u32 p, float& v) {
        u32 i = row_p[p];
        if (i < width) v = load_elem(x, off + i, is_bf16);
        return i;
    };
    argmax_peaks<ARGMAX_WARPS>(peak, out, row, width, parts, first, whole);
}

#endif
#endif
