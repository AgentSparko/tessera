// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MWR_THREADS
#define MWR_THREADS 256u
#endif

constant constexpr uint MWR_WARPS = MWR_THREADS >> 5u;

static inline float mwr_sig(float z) {
    return 1.0f / (1.0f + exp(-z));
}

static inline float mwr_load1(device const uchar *p, uint idx, bool bf16) {
    if (bf16) {
        return as_type<float>(uint(((device const ushort *)p)[idx]) << 16u);
    }
    return ((device const float *)p)[idx];
}

static inline float4 mwr_load4(device const uchar *p, ulong off, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)p + off);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)p + off);
}

static inline ushort4 mwr_pack_bf16(float4 v) {
    uint4 u = as_type<uint4>(v);
    bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    uint4 bias = 0x7FFFu + ((u >> 16u) & 1u);
    uint4 rounded = (u + bias) >> 16u;
    return ushort4(select(rounded, (u >> 16u) | 0x0040u, is_nan));
}

static inline void mwr_store4(device uchar *p, ulong off, float4 v, bool bf16) {
    if (bf16) {
        *(device ushort4 *)((device ushort *)p + off) = mwr_pack_bf16(v);
    } else {
        *(device float4 *)((device float *)p + off) = v;
    }
}

static inline float mwr_absmax4(float4 v) {
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

static inline float mwr_group_sum(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tot);
}

static inline float mwr_group_max(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_max(mx);
}

static inline float4 mwr_mix_vec(
    device const uchar *streams, ulong row_s, ulong off, ulong dim,
    uint s_cnt, bool sb, float rw_lane, bool ok
) {
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < s_cnt; s++) {
        float rw = simd_shuffle(rw_lane, ushort(s));
        if (ok) {
            float4 v = mwr_load4(streams, row_s + ulong(s) * dim + off, sb);
            acc = fma(v, float4(rw), acc);
        }
    }
    return acc;
}

template <bool HasRead>
static inline float4 mwr_write_vec(
    device const uchar *streams, device const uchar *upd, device uchar *s_out,
    ulong row_s, ulong row_u, ulong off, ulong dim, uint s_cnt,
    bool sb, bool ub, bool sob, bool emit_out,
    float ww_lane, float ret_lane, float rw_lane, bool ok
) {
    float4 u = ok ? mwr_load4(upd, row_u + off, ub) : float4(0.0f);
    float4 acc = float4(0.0f);
    ulong so = row_s + off;
    for (uint s = 0u; s < s_cnt; s++, so += dim) {
        float ww = simd_shuffle(ww_lane, ushort(s));
        float ret = simd_shuffle(ret_lane, ushort(s));
        float rw = HasRead ? simd_shuffle(rw_lane, ushort(s)) : 0.0f;
        if (ok) {
            float4 st = mwr_load4(streams, so, sb);
            float4 ns = fma(st, float4(ret), u * float4(ww));
            if (emit_out) {
                if (sob) {
                    ushort4 pk = mwr_pack_bf16(ns);
                    *(device ushort4 *)((device ushort *)s_out + so) = pk;
                    ns = as_type<float4>(uint4(pk) << 16u);
                } else {
                    *(device float4 *)((device float *)s_out + so) = ns;
                }
            }
            if constexpr (HasRead) {
                acc = fma(ns, float4(rw), acc);
            }
        }
    }
    return acc;
}

static inline void mwr_store_norm(
    device uchar *out, device const uchar *gain, ulong row_u, ulong off,
    float4 v, float inv, bool gb, bool ob
) {
    float4 g = mwr_load4(gain, off, gb);
    mwr_store4(out, row_u + off, v * inv * g, ob);
}

template <bool HasWrite, uint SLOTS>
static inline void mwr_norm_cached(
    device const uchar *streams, device const uchar *upd, device const uchar *gain,
    device uchar *out, device uchar *s_out, threadgroup float *ws,
    ulong row_s, ulong row_u, uint s_cnt, uint dim, uint d4,
    float eps, bool sb, bool ub, bool sob, bool gb, bool ob, bool emit,
    float ww_lane, float ret_lane, float rw_lane, uint tid, uint sg, uint lane
) {
    float4 cache[SLOTS];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < SLOTS; k++) {
        uint j = tid + k * MWR_THREADS;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        float4 v = HasWrite
            ? mwr_write_vec<true>(
                streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                sb, ub, sob, emit, ww_lane, ret_lane, rw_lane, ok)
            : mwr_mix_vec(streams, row_s, off, ulong(dim), s_cnt, sb, rw_lane, ok);
        cache[k] = v;
        if (ok) ss += dot(v, v);
    }
    float tot = mwr_group_sum(ss, ws, sg, lane);
    float inv;
    if (isfinite(tot)) {
        inv = rsqrt(tot / float(dim) + eps);
    } else {
        float am = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < SLOTS; k++) {
            if (tid + k * MWR_THREADS < d4) am = max(am, mwr_absmax4(cache[k]));
        }
        float amax = mwr_group_max(am, ws, sg, lane);
        if (amax > 0.0f && isfinite(amax)) {
            float ia = 1.0f / amax;
            float sc = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < SLOTS; k++) {
                if (tid + k * MWR_THREADS < d4) {
                    float4 sv = cache[k] * ia;
                    sc += dot(sv, sv);
                }
            }
            inv = rsqrt(mwr_group_sum(sc, ws, sg, lane) / float(dim) + eps * ia * ia) * ia;
        } else {
            inv = rsqrt(tot / float(dim) + eps);
        }
    }
    #pragma unroll
    for (uint k = 0u; k < SLOTS; k++) {
        uint j = tid + k * MWR_THREADS;
        if (j < d4) {
            mwr_store_norm(out, gain, row_u, ulong(j) << 2u, cache[k], inv, gb, ob);
        }
    }
}

template <bool HasWrite>
static inline void mwr_norm_body(
    device const uchar *streams, device const uchar *upd,
    device const uchar *w_logit, device const uchar *r_logit,
    device const uchar *read_logit, device const uchar *gain,
    device uchar *out, device uchar *s_out, threadgroup float *ws,
    uint rows, uint s_cnt, uint dim, float w_scale, float max_forget, float eps,
    uint emit_out, uint mask, uint row, uint tid
) {
    if (row >= rows) return;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool sb = (mask & 1u) != 0u;
    bool ub = HasWrite && (((mask >> 1u) & 1u) != 0u);
    bool sob = HasWrite && (((mask >> 7u) & 1u) != 0u);
    bool gb = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
    bool ob = ((mask >> (HasWrite ? 6u : 3u)) & 1u) != 0u;
    bool emit = HasWrite && (emit_out != 0u);

    bool rlb = ((mask >> (HasWrite ? 4u : 1u)) & 1u) != 0u;
    float rw_lane = (lane < s_cnt) ? mwr_sig(mwr_load1(read_logit, lane, rlb)) : 0.0f;
    float ww_lane = 0.0f;
    float ret_lane = 0.0f;
    if constexpr (HasWrite) {
        bool wb = ((mask >> 2u) & 1u) != 0u;
        bool rb = ((mask >> 3u) & 1u) != 0u;
        if (lane < s_cnt) {
            ww_lane = w_scale * mwr_sig(mwr_load1(w_logit, lane, wb));
            ret_lane = 1.0f - max_forget * mwr_sig(-mwr_load1(r_logit, lane, rb));
        }
    }

    uint d4 = dim >> 2u;
    ulong row_u = ulong(row) * ulong(dim);
    ulong row_s = row_u * ulong(s_cnt);

    if (d4 <= MWR_THREADS) {
        mwr_norm_cached<HasWrite, 1u>(
            streams, upd, gain, out, s_out, ws, row_s, row_u, s_cnt, dim, d4,
            eps, sb, ub, sob, gb, ob, emit, ww_lane, ret_lane, rw_lane, tid, sg, lane);
        return;
    }
    if (d4 <= MWR_THREADS * 3u) {
        mwr_norm_cached<HasWrite, 3u>(
            streams, upd, gain, out, s_out, ws, row_s, row_u, s_cnt, dim, d4,
            eps, sb, ub, sob, gb, ob, emit, ww_lane, ret_lane, rw_lane, tid, sg, lane);
        return;
    }

    float ss = 0.0f;
    for (uint base = 0u; base < d4; base += MWR_THREADS) {
        uint j = base + tid;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        float4 v = HasWrite
            ? mwr_write_vec<true>(
                streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                sb, ub, sob, emit, ww_lane, ret_lane, rw_lane, ok)
            : mwr_mix_vec(streams, row_s, off, ulong(dim), s_cnt, sb, rw_lane, ok);
        if (ok) ss += dot(v, v);
    }
    float tot = mwr_group_sum(ss, ws, sg, lane);
    float inv;
    if (isfinite(tot)) {
        inv = rsqrt(tot / float(dim) + eps);
    } else {
        float am = 0.0f;
        for (uint base = 0u; base < d4; base += MWR_THREADS) {
            uint j = base + tid;
            bool ok = j < d4;
            ulong off = ulong(j) << 2u;
            float4 v = (HasWrite && emit)
                ? mwr_mix_vec(s_out, row_s, off, ulong(dim), s_cnt, sob, rw_lane, ok)
                : (HasWrite
                    ? mwr_write_vec<true>(
                        streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                        sb, ub, sob, false, ww_lane, ret_lane, rw_lane, ok)
                    : mwr_mix_vec(streams, row_s, off, ulong(dim), s_cnt, sb, rw_lane, ok));
            if (ok) am = max(am, mwr_absmax4(v));
        }
        float amax = mwr_group_max(am, ws, sg, lane);
        if (amax > 0.0f && isfinite(amax)) {
            float ia = 1.0f / amax;
            float sc = 0.0f;
            for (uint base = 0u; base < d4; base += MWR_THREADS) {
                uint j = base + tid;
                bool ok = j < d4;
                ulong off = ulong(j) << 2u;
                float4 v = (HasWrite && emit)
                    ? mwr_mix_vec(s_out, row_s, off, ulong(dim), s_cnt, sob, rw_lane, ok)
                    : (HasWrite
                        ? mwr_write_vec<true>(
                            streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                            sb, ub, sob, false, ww_lane, ret_lane, rw_lane, ok)
                        : mwr_mix_vec(streams, row_s, off, ulong(dim), s_cnt, sb, rw_lane, ok));
                if (ok) {
                    float4 sv = v * ia;
                    sc += dot(sv, sv);
                }
            }
            inv = rsqrt(mwr_group_sum(sc, ws, sg, lane) / float(dim) + eps * ia * ia) * ia;
        } else {
            inv = rsqrt(tot / float(dim) + eps);
        }
    }
    for (uint base = 0u; base < d4; base += MWR_THREADS) {
        uint j = base + tid;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        float4 v = (HasWrite && emit)
            ? mwr_mix_vec(s_out, row_s, off, ulong(dim), s_cnt, sob, rw_lane, ok)
            : (HasWrite
                ? mwr_write_vec<true>(
                    streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                    sb, ub, sob, false, ww_lane, ret_lane, rw_lane, ok)
                : mwr_mix_vec(streams, row_s, off, ulong(dim), s_cnt, sb, rw_lane, ok));
        if (ok) {
            mwr_store_norm(out, gain, row_u, off, v, inv, gb, ob);
        }
    }
}

// Weighted sum across wide-residual streams.
kernel void mwr_read(
    device const uchar *streams [[buffer(0)]], device const uchar *read_logit [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant uint &rows [[buffer(3)]],
    constant uint &s_cnt [[buffer(4)]], constant uint &dim [[buffer(5)]],
    constant uint &mask [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    uint row = tg.y;
    if (row >= rows) return;
    uint lane = tid & 31u;
    uint d4 = dim >> 2u;
    uint j = tg.x * tpg.x + tid;
    bool ok = j < d4;
    float rw_lane = (lane < s_cnt)
        ? mwr_sig(mwr_load1(read_logit, lane, ((mask >> 1u) & 1u) != 0u))
        : 0.0f;
    ulong row_u = ulong(row) * ulong(dim);
    ulong off = ulong(j) << 2u;
    float4 v = mwr_mix_vec(
        streams, row_u * ulong(s_cnt), off, ulong(dim), s_cnt,
        (mask & 1u) != 0u, rw_lane, ok);
    if (ok) {
        mwr_store4(out, row_u + off, v, ((mask >> 2u) & 1u) != 0u);
    }
}

// Fused wide-residual stream read and RMSNorm.
kernel void mwr_read_norm(
    device const uchar *streams [[buffer(0)]], device const uchar *read_logit [[buffer(1)]],
    device const uchar *gain [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &s_cnt [[buffer(5)]],
    constant uint &dim [[buffer(6)]], constant float &eps [[buffer(7)]],
    constant uint &mask [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MWR_WARPS];
    mwr_norm_body<false>(
        streams, nullptr, nullptr, nullptr, read_logit, gain, out, nullptr, ws,
        rows, s_cnt, dim, 0.0f, 0.0f, eps, 0u, mask, tg, tid);
}

// Gated wide-residual stream retention and update write.
kernel void mwr_write(
    device const uchar *streams [[buffer(0)]], device const uchar *upd [[buffer(1)]],
    device const uchar *w_logit [[buffer(2)]], device const uchar *r_logit [[buffer(3)]],
    device uchar *out [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &s_cnt [[buffer(6)]], constant uint &dim [[buffer(7)]],
    constant float &w_scale [[buffer(8)]], constant float &max_forget [[buffer(9)]],
    constant uint &mask [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    uint row = tg.y;
    if (row >= rows) return;
    uint lane = tid & 31u;
    uint d4 = dim >> 2u;
    uint j = tg.x * tpg.x + tid;
    bool ok = j < d4;
    float ww_lane = (lane < s_cnt)
        ? (w_scale * mwr_sig(mwr_load1(w_logit, lane, ((mask >> 2u) & 1u) != 0u)))
        : 0.0f;
    float ret_lane = (lane < s_cnt)
        ? (1.0f - max_forget * mwr_sig(-mwr_load1(r_logit, lane, ((mask >> 3u) & 1u) != 0u)))
        : 0.0f;
    ulong row_u = ulong(row) * ulong(dim);
    ulong off = ulong(j) << 2u;
    (void)mwr_write_vec<false>(
        streams, upd, out, row_u * ulong(s_cnt), row_u, off, ulong(dim), s_cnt,
        (mask & 1u) != 0u, ((mask >> 1u) & 1u) != 0u, ((mask >> 4u) & 1u) != 0u,
        true, ww_lane, ret_lane, 0.0f, ok);
}

// Fused wide-residual write, next-sublayer read, and RMSNorm.
kernel void mwr_wr_norm(
    device const uchar *streams [[buffer(0)]], device const uchar *upd [[buffer(1)]],
    device const uchar *w_logit [[buffer(2)]], device const uchar *r_logit [[buffer(3)]],
    device const uchar *read_logit [[buffer(4)]], device const uchar *gain [[buffer(5)]],
    device uchar *out_norm [[buffer(6)]], device uchar *streams_out [[buffer(7)]],
    constant uint &rows [[buffer(8)]], constant uint &s_cnt [[buffer(9)]],
    constant uint &dim [[buffer(10)]], constant float &w_scale [[buffer(11)]],
    constant float &max_forget [[buffer(12)]], constant float &eps [[buffer(13)]],
    constant uint &emit_out [[buffer(14)]], constant uint &mask [[buffer(15)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MWR_WARPS];
    mwr_norm_body<true>(
        streams, upd, w_logit, r_logit, read_logit, gain, out_norm, streams_out, ws,
        rows, s_cnt, dim, w_scale, max_forget, eps, emit_out, mask, tg, tid);
}
