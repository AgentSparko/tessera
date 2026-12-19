// Fused CUDA DSpark Markov and confidence head kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DM_THREADS
#define DM_THREADS 128u
#endif
#ifndef DM_STEP_MIN_BLOCKS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define DM_STEP_MIN_BLOCKS 4u
#else
#define DM_STEP_MIN_BLOCKS 6u
#endif
#endif

#define DM_WARPS (DM_THREADS >> 5u)
#define DM_NEG_INF (__uint_as_float(0xff800000u))

namespace {

TESSERA_FN float dm_ld1(const void* p, u64 o, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[o]);
    }
    return static_cast<const float*>(p)[o];
}

TESSERA_FN float4 dm_ld4(const void* p, u64 o, bool bf16) {
    if (bf16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
        return make_float4(
            prim::from_bf16(u16(raw.x)),
            prim::from_bf16(u16(raw.x >> 16u)),
            prim::from_bf16(u16(raw.y)),
            prim::from_bf16(u16(raw.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
}

TESSERA_FN float dm_maybe_bf16(float x, bool round) {
    return round ? prim::round_bf16(x) : x;
}

TESSERA_FN float4 dm_maybe_bf16_4(float4 v, bool round) {
    if (!round) {
        return v;
    }
    return make_float4(prim::round_bf16(v.x), prim::round_bf16(v.y),
                       prim::round_bf16(v.z), prim::round_bf16(v.w));
}

TESSERA_FN u32 dm_f2u(float f) {
    if (!(f >= 0.0f)) {
        return 0u;
    }
    return (f >= 4294967296.0f) ? 0xffffffffu : static_cast<u32>(f);
}

TESSERA_FN void dm_chunk_bounds(
    u32 width, u32 parts, u32 part, bool aligned4, u32& from, u32& to) {
    if (aligned4) {
        const u64 w4 = static_cast<u64>(width >> 2u);
        const u64 span4 = (w4 + static_cast<u64>(parts) - 1ull) / static_cast<u64>(parts);
        const u64 f4 = static_cast<u64>(part) * span4;
        const u64 t4 = (f4 + span4 < w4) ? (f4 + span4) : w4;
        from = static_cast<u32>((f4 < w4 ? f4 : w4) << 2u);
        to = static_cast<u32>(t4 << 2u);
    } else {
        const u64 w = static_cast<u64>(width);
        const u64 span = (w + static_cast<u64>(parts) - 1ull) / static_cast<u64>(parts);
        const u64 f = static_cast<u64>(part) * span;
        const u64 t = (f + span < w) ? (f + span) : w;
        from = static_cast<u32>(f < w ? f : w);
        to = static_cast<u32>(t);
    }
}

TESSERA_FN float dm_warp_sum0(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float dm_dot_bf16x8_x(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
    uint4 xv, float acc) {
    acc = fmaf(w0, prim::from_bf16(u16(xv.x)), acc);
    acc = fmaf(w1, prim::from_bf16(u16(xv.x >> 16u)), acc);
    acc = fmaf(w2, prim::from_bf16(u16(xv.y)), acc);
    acc = fmaf(w3, prim::from_bf16(u16(xv.y >> 16u)), acc);
    acc = fmaf(w4, prim::from_bf16(u16(xv.z)), acc);
    acc = fmaf(w5, prim::from_bf16(u16(xv.z >> 16u)), acc);
    acc = fmaf(w6, prim::from_bf16(u16(xv.w)), acc);
    return fmaf(w7, prim::from_bf16(u16(xv.w >> 16u)), acc);
}

TESSERA_FN void dm_better(float& bv, u32& bi, float v, u32 i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

TESSERA_FN void dm_warp_max(float& v, u32& i) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
        const u32 oi = __shfl_xor_sync(0xffffffffu, i, static_cast<int>(d));
        dm_better(v, i, ov, oi);
    }
}

TESSERA_FN void dm_block_max(float& v, u32& i, float* smem_v, u32* smem_i) {
    dm_warp_max(v, i);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    if (lane == 0u) {
        smem_v[warp] = v;
        smem_i[warp] = i;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < DM_WARPS) ? smem_v[lane] : DM_NEG_INF;
        u32 wi = (lane < DM_WARPS) ? smem_i[lane] : 0xffffffffu;
        dm_warp_max(wv, wi);
        if (lane == 0u) {
            smem_v[0] = wv;
            smem_i[0] = wi;
        }
    }
    __syncthreads();
    v = smem_v[0];
    i = smem_i[0];
}

TESSERA_FN void dm_scan_range(
    const void* x,
    u64 row_off,
    u32 from,
    u32 to,
    u32 width,
    bool bf16,
    bool aligned4,
    float& best,
    u32& arg) {
    const u32 tid = threadIdx.x;
    best = DM_NEG_INF;
    arg = width;
    if (aligned4) {
        for (u32 i = from + tid * 4u; i < to; i += DM_THREADS * 4u) {
            const float4 v = dm_ld4(x, row_off + static_cast<u64>(i), bf16);
            if (v.x > best) {
                best = v.x;
                arg = i;
            }
            if (v.y > best) {
                best = v.y;
                arg = i + 1u;
            }
            if (v.z > best) {
                best = v.z;
                arg = i + 2u;
            }
            if (v.w > best) {
                best = v.w;
                arg = i + 3u;
            }
        }
    } else {
        for (u32 i = from + tid; i < to; i += DM_THREADS) {
            const float v = dm_ld1(x, row_off + static_cast<u64>(i), bf16);
            if (v > best) {
                best = v;
                arg = i;
            }
        }
    }
}

TESSERA_FN const void* dm_pick16(
    u32 idx,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    const void* p4,
    const void* p5,
    const void* p6,
    const void* p7,
    const void* p8,
    const void* p9,
    const void* p10,
    const void* p11,
    const void* p12,
    const void* p13,
    const void* p14,
    const void* p15) {
    switch (idx) {
        case 0u: return p0;
        case 1u: return p1;
        case 2u: return p2;
        case 3u: return p3;
        case 4u: return p4;
        case 5u: return p5;
        case 6u: return p6;
        case 7u: return p7;
        case 8u: return p8;
        case 9u: return p9;
        case 10u: return p10;
        case 11u: return p11;
        case 12u: return p12;
        case 13u: return p13;
        case 14u: return p14;
        default: return p15;
    }
}

}  // namespace

// Gathers only slot-0 anchor embeddings from block tokens.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_anchor(
    const void* __restrict__ table,
    const u32* __restrict__ block_tokens,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 vocab,
    u32 first,
    u32 flags) {
    const u32 r4 = rank >> 2u;
    const u32 gid = blockIdx.x * DM_THREADS + threadIdx.x;
    if (gid >= picks * r4) {
        return;
    }
    const u32 p = gid / r4;
    const u32 c = (gid % r4) << 2u;
    const u32 id = block_tokens[p * block];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (id >= first && (id - first) < vocab) {
        const u64 src = static_cast<u64>(id - first) * static_cast<u64>(rank) + c;
        v = dm_ld4(table, src, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u && (flags & 1u) == 0u) {
            v = dm_maybe_bf16_4(v, true);
        }
    }
    const u64 dst = static_cast<u64>(p) * static_cast<u64>(rank) + c;
    if ((flags & 2u) != 0u) {
        *reinterpret_cast<uint2*>(static_cast<u16*>(out) + dst) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + dst) = v;
    }
}

// Single-stage argmax over BF16 or F32 rows.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_argmax(
    const void* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, 0u, width, width, x_bf16, (width & 3u) == 0u, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Single-stage argmax emitting `[val, global_idx_f32]` pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_argmax_pair(
    const void* __restrict__ x,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool val_bf16 = (flags & 2u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, 0u, width, width, x_bf16, (width & 3u) == 0u, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        const u64 dst = static_cast<u64>(row) * 2ull;
        if (arg < width) {
            out[dst] = dm_maybe_bf16(best, val_bf16);
            out[dst + 1ull] = static_cast<float>(first + arg);
        } else {
            out[dst] = DM_NEG_INF;
            out[dst + 1ull] = static_cast<float>(whole);
        }
    }
}

// Stage-1 chunked peaks writing raw `(val_bits, idx)` pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_peaks(
    const void* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 flags) {
    const u32 blk = blockIdx.x;
    const u32 row = blk / parts;
    const u32 part = blk % parts;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool aligned4 = (width & 3u) == 0u;
    u32 from;
    u32 to;
    dm_chunk_bounds(width, parts, part, aligned4, from, to);
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, from, to, width, x_bf16, aligned4, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        const u64 dst = (static_cast<u64>(row) * static_cast<u64>(parts) + part) * 2ull;
        out[dst] = __float_as_uint(best);
        out[dst + 1ull] = arg;
    }
}

__device__ __forceinline__ void dm_reduce_peaks(
    const u32* __restrict__ peaks,
    u32 row,
    u32 width,
    u32 parts,
    float& best,
    u32& arg) {
    const u64 base = static_cast<u64>(row) * static_cast<u64>(parts);
    best = DM_NEG_INF;
    arg = width;
    for (u32 p = threadIdx.x; p < parts; p += DM_THREADS) {
        const u64 at = (base + p) * 2ull;
        const u32 idx = peaks[at + 1ull];
        if (idx < width) {
            dm_better(best, arg, __uint_as_float(peaks[at]), idx);
        }
    }
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
}

// Stage-2 reduction from raw `(val_bits, idx)` peaks to `u32`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_reduce(
    const u32* __restrict__ peaks,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    dm_reduce_peaks(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Stage-2 reduction from raw peaks to `[val, global_idx_f32]`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_reduce_pair(
    const u32* __restrict__ peaks,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    dm_reduce_peaks(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        const u64 dst = static_cast<u64>(row) * 2ull;
        if (arg < width) {
            out[dst] = dm_maybe_bf16(best, (flags & 2u) != 0u);
            out[dst + 1ull] = static_cast<float>(first + arg);
        } else {
            out[dst] = DM_NEG_INF;
            out[dst + 1ull] = static_cast<float>(whole);
        }
    }
}

// Selects global winning token id across gathered rank pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_winner(
    const float* __restrict__ gathered,
    u32* __restrict__ out,
    u32 rows,
    u32 ranks,
    u32 pad_bits,
    u32 flags) {
    const u32 p = blockIdx.x * DM_THREADS + threadIdx.x;
    if (p >= rows) {
        return;
    }
    const bool val_bf16 = (flags & 1u) != 0u;
    const u64 val_base = static_cast<u64>(p) * 2ull * static_cast<u64>(ranks);
    const u64 idx_base = val_base + static_cast<u64>(ranks);
    float best = DM_NEG_INF;
    u32 best_r = ranks;
    for (u32 r = 0u; r < ranks; ++r) {
        const float v = dm_maybe_bf16(gathered[val_base + r], val_bf16);
        if (v > best) {
            best = v;
            best_r = r;
        }
    }
    u32 tok = 0u;
    if (best_r < ranks) {
        tok = dm_f2u(gathered[idx_base + best_r]);
    } else if ((flags & 2u) != 0u) {
        const float first = dm_maybe_bf16(gathered[idx_base], (flags & 8u) != 0u);
        const float pad_v =
            dm_maybe_bf16(first * 0.0f + __uint_as_float(pad_bits), (flags & 4u) != 0u);
        tok = dm_f2u(pad_v);
    }
    out[p] = tok;
}

// Packs up to 16 per-step token vectors into `[picks * steps]`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_pack(
    const u32* __restrict__ p0,
    const u32* __restrict__ p1,
    const u32* __restrict__ p2,
    const u32* __restrict__ p3,
    const u32* __restrict__ p4,
    const u32* __restrict__ p5,
    const u32* __restrict__ p6,
    const u32* __restrict__ p7,
    const u32* __restrict__ p8,
    const u32* __restrict__ p9,
    const u32* __restrict__ p10,
    const u32* __restrict__ p11,
    const u32* __restrict__ p12,
    const u32* __restrict__ p13,
    const u32* __restrict__ p14,
    const u32* __restrict__ p15,
    u32* __restrict__ out,
    u32 picks,
    u32 steps) {
    const u32 gid = blockIdx.x * DM_THREADS + threadIdx.x;
    if (gid >= picks * steps) {
        return;
    }
    const u32 p = gid / steps;
    const u32 s = gid % steps;
    const u32* src = static_cast<const u32*>(dm_pick16(
        s, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15));
    out[gid] = dm_f2u(static_cast<float>(src[p]));
}

// Fused confidence head over draft hidden states and Markov embeddings.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_conf(
    const void* __restrict__ draft,
    const void* __restrict__ proj,
    const void* __restrict__ bias,
    const void* __restrict__ e0,
    const void* __restrict__ e1,
    const void* __restrict__ e2,
    const void* __restrict__ e3,
    const void* __restrict__ e4,
    const void* __restrict__ e5,
    const void* __restrict__ e6,
    const void* __restrict__ e7,
    const void* __restrict__ e8,
    const void* __restrict__ e9,
    const void* __restrict__ e10,
    const void* __restrict__ e11,
    const void* __restrict__ e12,
    const void* __restrict__ e13,
    const void* __restrict__ e14,
    const void* __restrict__ e15,
    void* __restrict__ out,
    u32 picks,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= picks * steps) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 p = row / steps;
    const u32 s = row % steps;
    const bool draft_bf16 = (flags & 1u) != 0u;
    const bool emb_bf16 = (flags & 2u) != 0u;
    const bool proj_bf16 = (flags & 4u) != 0u;
    const bool bias_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool dot_bf16 = (flags & 32u) != 0u;
    const bool feat_bf16 = (flags & 128u) != 0u;

    const u64 d_off = static_cast<u64>(row) * static_cast<u64>(hidden);
    float acc = 0.0f;
    for (u32 c = tid * 4u; c < hidden; c += DM_THREADS * 4u) {
        const float4 dv = dm_maybe_bf16_4(dm_ld4(draft, d_off + c, draft_bf16), feat_bf16 && !draft_bf16);
        const float4 pv = dm_ld4(proj, static_cast<u64>(c), proj_bf16);
        acc = fmaf(dv.x, pv.x, fmaf(dv.y, pv.y, fmaf(dv.z, pv.z, fmaf(dv.w, pv.w, acc))));
    }
    if (rank > 0u) {
        const void* emb = dm_pick16(
            s, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15);
        const u64 e_off = static_cast<u64>(p) * static_cast<u64>(rank);
        const u64 p_base = static_cast<u64>(hidden);
        for (u32 c = tid * 4u; c < rank; c += DM_THREADS * 4u) {
            const float4 ev = dm_maybe_bf16_4(dm_ld4(emb, e_off + c, emb_bf16), feat_bf16 && !emb_bf16);
            const float4 pv = dm_ld4(proj, p_base + c, proj_bf16);
            acc = fmaf(ev.x, pv.x, fmaf(ev.y, pv.y, fmaf(ev.z, pv.z, fmaf(ev.w, pv.w, acc))));
        }
    }
    __shared__ float smem[DM_WARPS];
    const float wsum = dm_warp_sum0(acc);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5u] = wsum;
    }
    __syncthreads();
    if (tid < 32u) {
        const float tot = dm_warp_sum0((tid < DM_WARPS) ? smem[tid] : 0.0f);
        if (tid == 0u) {
            const float d = (picks * steps > 1u) ? dm_maybe_bf16(tot, dot_bf16) : tot;
            const float b = dm_ld1(bias, 0ull, bias_bf16);
            const float prob = __frcp_rn(1.0f + __expf(-(d + b)));
            if (out_bf16) {
                static_cast<u16*>(out)[row] = prim::to_bf16(prob);
            } else {
                static_cast<float*>(out)[row] = prob;
            }
        }
    }
}

struct DmStepArgs {
    const void* emb;
    const u16* w2;
    const void* base3;
    u32* out;
    u32 p0, p_cnt, part, from, to, width, rank, n_steps, step_idx, parts, flags;
};

template <u32 PT>
TESSERA_FN void dm_step_peaks_body(const DmStepArgs& a, const u16* smem_x) {
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const bool base_bf16 = (a.flags & 2u) != 0u, out_bf16 = (a.flags & 8u) != 0u;
    u32 g_shift = 0u;
    while (g_shift < 5u && (8u << g_shift) < a.rank) g_shift++;
    const u32 g = 1u << g_shift, rows_per_warp = 32u >> g_shift;
    const u32 stride_v = DM_WARPS * rows_per_warp;
    const u32 row_in_warp = lane >> g_shift, sub_lane = lane & (g - 1u);
    const u32 c_init = sub_lane << 3u, c_stride = g << 3u;

    float best[PT];
    u32 arg[PT];
#pragma unroll
    for (u32 ip = 0u; ip < PT; ip++) { best[ip] = DM_NEG_INF; arg[ip] = a.width; }

    for (u32 v_base = a.from + warp * rows_per_warp; v_base < a.to; v_base += stride_v) {
        const u32 v = v_base + row_in_warp;
        const bool active = (v < a.to);
        float acc[PT];
#pragma unroll
        for (u32 ip = 0u; ip < PT; ip++) acc[ip] = 0.0f;
        if (active) {
            const u64 w_row = static_cast<u64>(v) * static_cast<u64>(a.rank);
            for (u32 c = c_init; c < a.rank; c += c_stride) {
                const uint4 raw = *reinterpret_cast<const uint4*>(a.w2 + w_row + c);
                const float w0 = prim::from_bf16(u16(raw.x)), w1 = prim::from_bf16(u16(raw.x >> 16u));
                const float w2v = prim::from_bf16(u16(raw.y)), w3 = prim::from_bf16(u16(raw.y >> 16u));
                const float w4 = prim::from_bf16(u16(raw.z)), w5 = prim::from_bf16(u16(raw.z >> 16u));
                const float w6 = prim::from_bf16(u16(raw.w)), w7 = prim::from_bf16(u16(raw.w >> 16u));
#pragma unroll
                for (u32 ip = 0u; ip < PT; ip++) if (ip < a.p_cnt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        smem_x + static_cast<u64>(ip) * static_cast<u64>(a.rank) + c);
                    acc[ip] = dm_dot_bf16x8_x(w0, w1, w2v, w3, w4, w5, w6, w7, xv, acc[ip]);
                }
            }
        }
        for (u32 off = 1u; off < g; off <<= 1u) {
#pragma unroll
            for (u32 ip = 0u; ip < PT; ip++) {
                acc[ip] += __shfl_down_sync(0xffffffffu, acc[ip], static_cast<int>(off));
            }
        }
        if (sub_lane == 0u && active) {
#pragma unroll
            for (u32 ip = 0u; ip < PT; ip++) if (ip < a.p_cnt) {
                const u64 b_off =
                    (static_cast<u64>(a.p0 + ip) * static_cast<u64>(a.n_steps) +
                     static_cast<u64>(a.step_idx)) * static_cast<u64>(a.width) + v;
                const float val = dm_maybe_bf16(dm_ld1(a.base3, b_off, base_bf16) + acc[ip], out_bf16);
                if (val > best[ip]) { best[ip] = val; arg[ip] = v; }
            }
        }
    }

    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
#pragma unroll
    for (u32 ip = 0u; ip < PT; ip++) if (ip < a.p_cnt) {
        dm_block_max(best[ip], arg[ip], smem_v, smem_i);
        if (tid == 0u) {
            const u64 dst = (static_cast<u64>(a.p0 + ip) * static_cast<u64>(a.parts) + a.part) * 2ull;
            a.out[dst] = __float_as_uint(best[ip]);
            a.out[dst + 1ull] = arg[ip];
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 dm_smem_ptr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

TESSERA_FN u64 dm_evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

TESSERA_FN uint4 dm_ld_evict4(const void* p, u64 pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

TESSERA_FN void dm_ldm_x4(u32 a[4], const void* p) {
    u32 addr = dm_smem_ptr(p);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

TESSERA_FN void dm_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <u32 KC>
TESSERA_FN u32 dm_swz(u32 r, u32 c) {
    if constexpr (KC == 64u) return c ^ (r & 7u);
    if constexpr (KC == 32u) return c ^ ((r >> 1u) & 3u);
    return c;
}

TESSERA_FN void dm_tc_update(
    const DmStepArgs& a, u32 pick_off, u32 v0, u32 v1, bool ok0, bool ok1,
    float d0, float d1, bool base_bf16, bool out_bf16, float& best, u32& arg) {
    if (pick_off >= a.p_cnt) return;
    const u64 row_base =
        (static_cast<u64>(a.p0 + pick_off) * static_cast<u64>(a.n_steps) +
         static_cast<u64>(a.step_idx)) * static_cast<u64>(a.width);
    if (ok0) {
        const float val = dm_maybe_bf16(dm_ld1(a.base3, row_base + v0, base_bf16) + d0, out_bf16);
        if (val > best) { best = val; arg = v0; }
    }
    if (ok1) {
        const float val = dm_maybe_bf16(dm_ld1(a.base3, row_base + v1, base_bf16) + d1, out_bf16);
        if (val > best) { best = val; arg = v1; }
    }
}

template <u32 NT, u32 KC>
TESSERA_FN void dm_step_peaks_tc(
    const DmStepArgs& a, u8* raw_smem, float smem_v[DM_WARPS][16], u32 smem_i[DM_WARPS][16]) {
    constexpr u32 P_PAD = NT * 8u, W_STRIDE = (KC == 16u) ? 24u : KC;
    constexpr u32 W_STAGE_ELEMS = DM_WARPS * 16u * W_STRIDE;
    constexpr u32 C8 = KC >> 3u, ROWS_PER_CP = 32u / C8, N_LD = 16u / ROWS_PER_CP;
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const u32 g = lane >> 2u, t = lane & 3u;
    const bool emb_bf16 = (a.flags & 1u) != 0u, base_bf16 = (a.flags & 2u) != 0u;
    const bool out_bf16 = (a.flags & 8u) != 0u;

    u16* sm_w = reinterpret_cast<u16*>(raw_smem);
    u32* sm_x32 = reinterpret_cast<u32*>(raw_smem + W_STAGE_ELEMS * sizeof(u16));
    const u32 rank_u32 = a.rank >> 1u, x_stride = rank_u32 + 1u, total_x = P_PAD * rank_u32;
    for (u32 idx = tid; idx < total_x; idx += DM_THREADS) {
        const u32 ip = idx / rank_u32, c2 = idx - ip * rank_u32;
        u32 val = 0u;
        if (ip < a.p_cnt) {
            const u64 e_off = static_cast<u64>(a.p0 + ip) * static_cast<u64>(a.rank) + (c2 << 1u);
            if (emb_bf16) {
                val = *reinterpret_cast<const u32*>(static_cast<const u16*>(a.emb) + e_off);
            } else {
                const float* ef = static_cast<const float*>(a.emb) + e_off;
                val = prim::to_bf16x2(ef[0], ef[1]);
            }
        }
        sm_x32[ip * x_stride + c2] = val;
    }
    __syncthreads();

    float best[NT * 2u];
    u32 arg[NT * 2u];
#pragma unroll
    for (u32 i = 0u; i < NT * 2u; i++) { best[i] = DM_NEG_INF; arg[i] = a.width; }

    const u32 stride_v = DM_WARPS * 16u;
    const u32 cp_r0 = lane / C8, cp_c = lane & (C8 - 1u);
    const u32 ldm_row = lane & 15u, ldm_cbit = lane >> 4u;
    u16* w_warp = sm_w + warp * 16u * W_STRIDE;
    const u64 pol = dm_evict_pol();
    const bool keep_l2 = (a.step_idx + 1u < a.n_steps) &&
        (static_cast<u64>(a.width) * static_cast<u64>(a.rank) * 2ull <= (20ull << 20u));
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto load_w = [&](u32 vb, u32 k, uint4 cur[N_LD]) {
#pragma unroll
        for (u32 i = 0u; i < N_LD; i++) {
            const u32 vr = vb + i * ROWS_PER_CP + cp_r0;
            const u16* src =
                a.w2 + static_cast<u64>(vr) * static_cast<u64>(a.rank) + k + (cp_c << 3u);
            if (vr >= a.to) {
                cur[i] = z4;
            } else if (keep_l2) {
                cur[i] = *reinterpret_cast<const uint4*>(src);
            } else {
                cur[i] = dm_ld_evict4(src, pol);
            }
        }
    };

    const u32 v_init = a.from + warp * 16u;
    uint4 cur[N_LD];
    if (v_init < a.to) load_w(v_init, 0u, cur);

    for (u32 v_base = v_init; v_base < a.to; v_base += stride_v) {
        float acc[NT][4] = {};
        for (u32 k = 0u; k < a.rank; k += KC) {
#pragma unroll
            for (u32 i = 0u; i < N_LD; i++) {
                const u32 r = i * ROWS_PER_CP + cp_r0, sc = dm_swz<KC>(r, cp_c);
                *reinterpret_cast<uint4*>(w_warp + r * W_STRIDE + (sc << 3u)) = cur[i];
            }
            __syncwarp();
            if (k + KC < a.rank) load_w(v_base, k + KC, cur);
            else if (v_base + stride_v < a.to) load_w(v_base + stride_v, 0u, cur);

            const u16* w_row = w_warp + ldm_row * W_STRIDE;
#pragma unroll
            for (u32 ks = 0u; ks < (KC >> 4u); ks++) {
                const u32 lc = dm_swz<KC>(ldm_row, (ks << 1u) + ldm_cbit);
                u32 av[4];
                dm_ldm_x4(av, w_row + (lc << 3u));
                const u32 kc2 = ((k + (ks << 4u)) >> 1u) + t;
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) {
                    const u32 p_row = nt * 8u + g;
                    const u32 b[2] = {
                        sm_x32[p_row * x_stride + kc2],
                        sm_x32[p_row * x_stride + kc2 + 4u],
                    };
                    dm_mma_bf16(acc[nt], av, b);
                }
            }
            __syncwarp();
        }
        const u32 v0 = v_base + g, v1 = v0 + 8u;
        const bool ok0 = (v0 < a.to), ok1 = (v1 < a.to);
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) {
            const u32 pa = nt * 8u + (t << 1u);
            dm_tc_update(a, pa, v0, v1, ok0, ok1, acc[nt][0], acc[nt][2],
                         base_bf16, out_bf16, best[nt * 2u], arg[nt * 2u]);
            dm_tc_update(a, pa + 1u, v0, v1, ok0, ok1, acc[nt][1], acc[nt][3],
                         base_bf16, out_bf16, best[nt * 2u + 1u], arg[nt * 2u + 1u]);
        }
    }

#pragma unroll
    for (u32 i = 0u; i < NT * 2u; i++) {
        float bv = best[i];
        u32 bi = arg[i];
#pragma unroll
        for (u32 d = 4u; d <= 16u; d <<= 1u) {
            dm_better(bv, bi, __shfl_xor_sync(0xffffffffu, bv, static_cast<int>(d)),
                      __shfl_xor_sync(0xffffffffu, bi, static_cast<int>(d)));
        }
        if (g == 0u) {
            const u32 ip = (i >> 1u) * 8u + (t << 1u) + (i & 1u);
            smem_v[warp][ip] = bv;
            smem_i[warp][ip] = bi;
        }
    }
    __syncthreads();
    if (tid < a.p_cnt) {
        float bv = smem_v[0][tid];
        u32 bi = smem_i[0][tid];
#pragma unroll
        for (u32 w = 1u; w < DM_WARPS; w++) dm_better(bv, bi, smem_v[w][tid], smem_i[w][tid]);
        const u64 dst = (static_cast<u64>(a.p0 + tid) * static_cast<u64>(a.parts) + a.part) * 2ull;
        a.out[dst] = __float_as_uint(bv);
        a.out[dst + 1ull] = bi;
    }
}

template <u32 KC>
TESSERA_FN void dm_dispatch_tc(
    const DmStepArgs& a, u8* raw_smem, float smem_v[DM_WARPS][16], u32 smem_i[DM_WARPS][16]) {
    if (a.p_cnt <= 8u) dm_step_peaks_tc<1u, KC>(a, raw_smem, smem_v, smem_i);
    else dm_step_peaks_tc<2u, KC>(a, raw_smem, smem_v, smem_i);
}

#endif

// Fused Markov BF16 GEMV, base add, and chunked peaks.
extern "C" __global__ __launch_bounds__(DM_THREADS, DM_STEP_MIN_BLOCKS) void cuda_dspark_step_peaks(
    const void* __restrict__ emb,
    const void* __restrict__ w2,
    const void* __restrict__ base3,
    u32* __restrict__ out,
    u32 picks,
    u32 width,
    u32 rank,
    u32 n_steps,
    u32 step_idx,
    u32 parts,
    u32 p_tile,
    u32 flags) {
    const u32 blk = blockIdx.x, p_blk = blk / parts, part = blk % parts;
    const u32 p0 = p_blk * p_tile;
    if (p0 >= picks) return;
    const u32 p_cnt = (p0 + p_tile <= picks) ? p_tile : (picks - p0);

    extern __shared__ u8 raw_smem[];
    __shared__ float smem_v[DM_WARPS][16];
    __shared__ u32 smem_i[DM_WARPS][16];
    u32 from, to;
    dm_chunk_bounds(width, parts, part, false, from, to);
    DmStepArgs a{emb, static_cast<const u16*>(w2), base3, out, p0, p_cnt, part, from, to,
                 width, rank, n_steps, step_idx, parts, flags};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((rank & 15u) == 0u && p_cnt >= 2u && p_cnt <= 16u) {
        const u32 tiles = (width + 63u) >> 6u;
        const u32 base_t = tiles / parts, rem_t = tiles % parts;
        const u32 t0 = part * base_t + ((part < rem_t) ? part : rem_t);
        const u32 t1 = t0 + base_t + ((part < rem_t) ? 1u : 0u);
        a.from = (t0 << 6u < width) ? (t0 << 6u) : width;
        a.to = (t1 << 6u < width) ? (t1 << 6u) : width;
        if ((rank & 63u) == 0u) dm_dispatch_tc<64u>(a, raw_smem, smem_v, smem_i);
        else if ((rank & 31u) == 0u) dm_dispatch_tc<32u>(a, raw_smem, smem_v, smem_i);
        else dm_dispatch_tc<16u>(a, raw_smem, smem_v, smem_i);
        return;
    }
#endif

    u16* smem_x = reinterpret_cast<u16*>(raw_smem);
    const u32 tid = threadIdx.x, total = p_cnt * rank;
    if ((flags & 1u) != 0u) {
        const uint4* emb_u4 = reinterpret_cast<const uint4*>(
            static_cast<const u16*>(emb) + static_cast<u64>(p0) * static_cast<u64>(rank));
        uint4* sm_u4 = reinterpret_cast<uint4*>(smem_x);
        for (u32 idx = tid; idx < (total >> 3u); idx += DM_THREADS) sm_u4[idx] = emb_u4[idx];
    } else {
        const float* emb_f =
            static_cast<const float*>(emb) + static_cast<u64>(p0) * static_cast<u64>(rank);
        for (u32 idx = tid; idx < total; idx += DM_THREADS) smem_x[idx] = prim::to_bf16(emb_f[idx]);
    }
    __syncthreads();

    if (p_cnt == 1u) {
        dm_step_peaks_body<1u>(a, smem_x);
    } else {
        for (u32 off = 0u; off < p_cnt; off += 4u) {
            DmStepArgs sub = a;
            sub.p0 = p0 + off;
            sub.p_cnt = (off + 4u <= p_cnt) ? 4u : (p_cnt - off);
            dm_step_peaks_body<4u>(sub, smem_x + static_cast<u64>(off) * static_cast<u64>(rank));
        }
    }
}

#endif
