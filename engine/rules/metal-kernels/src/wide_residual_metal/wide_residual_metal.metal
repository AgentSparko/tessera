// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MWR_THREADS
#define MWR_THREADS 256u
#endif

constant constexpr uint MWR_WARPS = (MWR_THREADS + 31u) >> 5u;
constant constexpr bool MWR_FULL_WARPS = (MWR_THREADS % 32u) == 0u;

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

template <bool TailBarrier>
static inline float mwr_group_sum(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot;
    if constexpr (MWR_FULL_WARPS) {
        float t = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tot = simd_sum(t);
    } else {
        tot = 0.0f;
        for (uint w = 0u; w < MWR_WARPS; w++) tot += ws[w];
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return tot;
}

template <bool TailBarrier>
static inline float mwr_group_max(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx;
    if constexpr (MWR_FULL_WARPS) {
        float m = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        mx = simd_max(m);
    } else {
        mx = 0.0f;
        for (uint w = 0u; w < MWR_WARPS; w++) mx = max(mx, ws[w]);
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return mx;
}

template <bool TailBarrier>
static inline float2 mwr_group_sum2(float2 v, threadgroup float *ws, uint sg, uint lane) {
    float2 s = float2(simd_sum(v.x), simd_sum(v.y));
    if (lane == 0u) {
        ws[sg] = s.x;
        ws[MWR_WARPS + sg] = s.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 tot;
    if constexpr (MWR_FULL_WARPS) {
        float tx = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
        float ty = (lane < MWR_WARPS) ? ws[MWR_WARPS + lane] : 0.0f;
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tot = float2(simd_sum(tx), simd_sum(ty));
    } else {
        tot = float2(0.0f);
        for (uint w = 0u; w < MWR_WARPS; w++) {
            tot.x += ws[w];
            tot.y += ws[MWR_WARPS + w];
        }
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return tot;
}

template <bool TailBarrier>
static inline float2 mwr_group_max2(float2 v, threadgroup float *ws, uint sg, uint lane) {
    float2 s = float2(simd_max(v.x), simd_max(v.y));
    if (lane == 0u) {
        ws[sg] = s.x;
        ws[MWR_WARPS + sg] = s.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 mx;
    if constexpr (MWR_FULL_WARPS) {
        float mx0 = (lane < MWR_WARPS) ? ws[lane] : 0.0f;
        float mx1 = (lane < MWR_WARPS) ? ws[MWR_WARPS + lane] : 0.0f;
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        mx = float2(simd_max(mx0), simd_max(mx1));
    } else {
        mx = float2(0.0f);
        for (uint w = 0u; w < MWR_WARPS; w++) {
            mx.x = max(mx.x, ws[w]);
            mx.y = max(mx.y, ws[MWR_WARPS + w]);
        }
        if constexpr (TailBarrier) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return mx;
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

struct mwr_dual {
    float4 a;
    float4 b;
};

template <bool HasRead>
static inline mwr_dual mwr_write_vec2(
    device const uchar *streams, device const uchar *upd, device uchar *s_out,
    ulong row_s, ulong row_u, ulong off, ulong dim, uint s_cnt,
    bool sb, bool ub, bool sob, bool emit_out,
    float ww_lane, float ret_lane, float rwa_lane, float rwb_lane, bool ok
) {
    float4 u = ok ? mwr_load4(upd, row_u + off, ub) : float4(0.0f);
    mwr_dual acc = { float4(0.0f), float4(0.0f) };
    ulong so = row_s + off;
    for (uint s = 0u; s < s_cnt; s++, so += dim) {
        float ww = simd_shuffle(ww_lane, ushort(s));
        float ret = simd_shuffle(ret_lane, ushort(s));
        float rwa = simd_shuffle(rwa_lane, ushort(s));
        float rwb = HasRead ? simd_shuffle(rwb_lane, ushort(s)) : 0.0f;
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
            acc.a = fma(ns, float4(rwa), acc.a);
            if constexpr (HasRead) {
                acc.b = fma(ns, float4(rwb), acc.b);
            }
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
    return mwr_write_vec2<HasRead>(
        streams, upd, s_out, row_s, row_u, off, dim, s_cnt,
        sb, ub, sob, emit_out, ww_lane, ret_lane, HasRead ? rw_lane : 0.0f, 0.0f, ok).a;
}

static inline bool mwr_bit(uint mask, uint bit) {
    return ((mask >> bit) & 1u) != 0u;
}

static inline float2 mwr_gate_lanes(
    device const uchar *w_logit, device const uchar *r_logit,
    uint lane, uint s_cnt, bool wb, bool rb, float w_scale, float max_forget
) {
    if (lane >= s_cnt) return float2(0.0f);
    float ww = w_scale * mwr_sig(mwr_load1(w_logit, lane, wb));
    float ret = 1.0f - max_forget * mwr_sig(-mwr_load1(r_logit, lane, rb));
    return float2(ww, ret);
}

static inline void mwr_store_norm(
    device uchar *out, device const uchar *gain, ulong row_u, ulong off,
    float4 v, float inv, bool gb, bool ob
) {
    float4 g = mwr_load4(gain, off, gb);
    mwr_store4(out, row_u + off, v * inv * g, ob);
}

static inline mwr_dual mwr_dual_vec(
    device const uchar *streams, device const uchar *upd, device uchar *s_out,
    ulong row_s, ulong row_u, ulong off, ulong dim, uint s_cnt,
    bool sb, bool ub, bool sob, bool emit_out,
    float ww_lane, float ret_lane, float rwa_lane, float rwb_lane, bool ok
) {
    if (emit_out) {
        mwr_dual acc = { float4(0.0f), float4(0.0f) };
        ulong so = row_s + off;
        for (uint s = 0u; s < s_cnt; s++, so += dim) {
            float rwa = simd_shuffle(rwa_lane, ushort(s));
            float rwb = simd_shuffle(rwb_lane, ushort(s));
            if (ok) {
                float4 v = mwr_load4(s_out, so, sob);
                acc.a = fma(v, float4(rwa), acc.a);
                acc.b = fma(v, float4(rwb), acc.b);
            }
        }
        return acc;
    }
    return mwr_write_vec2<true>(
        streams, upd, s_out, row_s, row_u, off, dim, s_cnt,
        sb, ub, sob, false, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
}

template <uint SLOTS>
static inline void mwr_norm2_cached(
    device const uchar *streams, device const uchar *upd,
    device const uchar *gain_a, device const uchar *gain_b,
    device uchar *out_a, device uchar *out_b, device uchar *s_out,
    threadgroup float *ws,
    ulong row_s, ulong row_u, uint s_cnt, uint dim, uint d4,
    float eps_a, float eps_b, bool sb, bool ub, bool sob,
    bool gba, bool gbb, bool oba, bool obb, bool emit,
    float ww_lane, float ret_lane, float rwa_lane, float rwb_lane,
    uint tid, uint sg, uint lane
) {
    mwr_dual cache[SLOTS];
    float ssa = 0.0f;
    float ssb = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < SLOTS; k++) {
        uint j = tid + k * MWR_THREADS;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        mwr_dual v = mwr_write_vec2<true>(
            streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
            sb, ub, sob, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
        cache[k] = v;
        if (ok) {
            ssa += dot(v.a, v.a);
            ssb += dot(v.b, v.b);
        }
    }
    float2 tot = mwr_group_sum2<false>(float2(ssa, ssb), ws, sg, lane);
    float inv_a;
    float inv_b;
    if (isfinite(tot.x) && isfinite(tot.y)) {
        inv_a = rsqrt(tot.x / float(dim) + eps_a);
        inv_b = rsqrt(tot.y / float(dim) + eps_b);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ama = 0.0f;
        float amb = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < SLOTS; k++) {
            if (tid + k * MWR_THREADS < d4) {
                ama = max(ama, mwr_absmax4(cache[k].a));
                amb = max(amb, mwr_absmax4(cache[k].b));
            }
        }
        float2 amax = mwr_group_max2<true>(float2(ama, amb), ws, sg, lane);
        float ia = (amax.x > 0.0f && isfinite(amax.x)) ? 1.0f / amax.x : 0.0f;
        float ib = (amax.y > 0.0f && isfinite(amax.y)) ? 1.0f / amax.y : 0.0f;
        float sca = 0.0f;
        float scb = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < SLOTS; k++) {
            if (tid + k * MWR_THREADS < d4) {
                float4 sa = cache[k].a * ia;
                float4 sbv = cache[k].b * ib;
                sca += dot(sa, sa);
                scb += dot(sbv, sbv);
            }
        }
        float2 sc = mwr_group_sum2<false>(float2(sca, scb), ws, sg, lane);
        inv_a = (ia > 0.0f)
            ? rsqrt(sc.x / float(dim) + eps_a * ia * ia) * ia
            : rsqrt(tot.x / float(dim) + eps_a);
        inv_b = (ib > 0.0f)
            ? rsqrt(sc.y / float(dim) + eps_b * ib * ib) * ib
            : rsqrt(tot.y / float(dim) + eps_b);
    }
    #pragma unroll
    for (uint k = 0u; k < SLOTS; k++) {
        uint j = tid + k * MWR_THREADS;
        if (j < d4) {
            ulong off = ulong(j) << 2u;
            mwr_store_norm(out_a, gain_a, row_u, off, cache[k].a, inv_a, gba, oba);
            mwr_store_norm(out_b, gain_b, row_u, off, cache[k].b, inv_b, gbb, obb);
        }
    }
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
    float tot = mwr_group_sum<false>(ss, ws, sg, lane);
    float inv;
    if (isfinite(tot)) {
        inv = rsqrt(tot / float(dim) + eps);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float am = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < SLOTS; k++) {
            if (tid + k * MWR_THREADS < d4) am = max(am, mwr_absmax4(cache[k]));
        }
        float amax = mwr_group_max<true>(am, ws, sg, lane);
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
            inv = rsqrt(mwr_group_sum<false>(sc, ws, sg, lane) / float(dim) + eps * ia * ia) * ia;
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
    bool sb = mwr_bit(mask, 0u);
    bool ub = HasWrite && mwr_bit(mask, 1u);
    bool sob = HasWrite && mwr_bit(mask, 7u);
    bool gb = mwr_bit(mask, HasWrite ? 5u : 2u);
    bool ob = mwr_bit(mask, HasWrite ? 6u : 3u);
    bool emit = HasWrite && (emit_out != 0u);

    bool rlb = mwr_bit(mask, HasWrite ? 4u : 1u);
    float rw_lane = (lane < s_cnt) ? mwr_sig(mwr_load1(read_logit, lane, rlb)) : 0.0f;
    float ww_lane = 0.0f;
    float ret_lane = 0.0f;
    if constexpr (HasWrite) {
        bool wb = mwr_bit(mask, 2u);
        bool rb = mwr_bit(mask, 3u);
        float2 g = mwr_gate_lanes(w_logit, r_logit, lane, s_cnt, wb, rb, w_scale, max_forget);
        ww_lane = g.x;
        ret_lane = g.y;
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
    float tot = mwr_group_sum<false>(ss, ws, sg, lane);
    float inv;
    if (isfinite(tot)) {
        inv = rsqrt(tot / float(dim) + eps);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        float amax = mwr_group_max<true>(am, ws, sg, lane);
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
            inv = rsqrt(mwr_group_sum<false>(sc, ws, sg, lane) / float(dim) + eps * ia * ia) * ia;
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

static inline void mwr_norm2_body(
    device const uchar *streams, device const uchar *upd,
    device const uchar *w_logit, device const uchar *r_logit,
    device const uchar *read_logit_a, device const uchar *gain_a,
    device const uchar *read_logit_b, device const uchar *gain_b,
    device uchar *out_a, device uchar *out_b, device uchar *s_out,
    threadgroup float *ws,
    uint rows, uint s_cnt, uint dim, float w_scale, float max_forget,
    float eps_a, float eps_b, uint emit_out, uint mask, uint row, uint tid
) {
    if (row >= rows) return;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool sb = mwr_bit(mask, 0u);
    bool ub = mwr_bit(mask, 1u);
    bool wb = mwr_bit(mask, 2u);
    bool rb = mwr_bit(mask, 3u);
    bool rlba = mwr_bit(mask, 4u);
    bool gba = mwr_bit(mask, 5u);
    bool rlbb = mwr_bit(mask, 6u);
    bool gbb = mwr_bit(mask, 7u);
    bool obb = mwr_bit(mask, 8u);
    bool oba = mwr_bit(mask, 9u);
    bool sob = mwr_bit(mask, 10u);
    bool emit = emit_out != 0u;

    float rwa_lane = (lane < s_cnt) ? mwr_sig(mwr_load1(read_logit_a, lane, rlba)) : 0.0f;
    float rwb_lane = (lane < s_cnt) ? mwr_sig(mwr_load1(read_logit_b, lane, rlbb)) : 0.0f;
    float2 g = mwr_gate_lanes(w_logit, r_logit, lane, s_cnt, wb, rb, w_scale, max_forget);
    float ww_lane = g.x;
    float ret_lane = g.y;

    uint d4 = dim >> 2u;
    ulong row_u = ulong(row) * ulong(dim);
    ulong row_s = row_u * ulong(s_cnt);

    if (d4 <= MWR_THREADS) {
        mwr_norm2_cached<1u>(
            streams, upd, gain_a, gain_b, out_a, out_b, s_out, ws,
            row_s, row_u, s_cnt, dim, d4, eps_a, eps_b, sb, ub, sob,
            gba, gbb, oba, obb, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, tid, sg, lane);
        return;
    }
    if (d4 <= MWR_THREADS * 3u) {
        mwr_norm2_cached<3u>(
            streams, upd, gain_a, gain_b, out_a, out_b, s_out, ws,
            row_s, row_u, s_cnt, dim, d4, eps_a, eps_b, sb, ub, sob,
            gba, gbb, oba, obb, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, tid, sg, lane);
        return;
    }

    float ssa = 0.0f;
    float ssb = 0.0f;
    for (uint base = 0u; base < d4; base += MWR_THREADS) {
        uint j = base + tid;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        mwr_dual v = mwr_write_vec2<true>(
            streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
            sb, ub, sob, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
        if (ok) {
            ssa += dot(v.a, v.a);
            ssb += dot(v.b, v.b);
        }
    }
    float2 tot = mwr_group_sum2<false>(float2(ssa, ssb), ws, sg, lane);
    float inv_a;
    float inv_b;
    if (isfinite(tot.x) && isfinite(tot.y)) {
        inv_a = rsqrt(tot.x / float(dim) + eps_a);
        inv_b = rsqrt(tot.y / float(dim) + eps_b);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ama = 0.0f;
        float amb = 0.0f;
        for (uint base = 0u; base < d4; base += MWR_THREADS) {
            uint j = base + tid;
            bool ok = j < d4;
            ulong off = ulong(j) << 2u;
            mwr_dual v = mwr_dual_vec(
                streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                sb, ub, sob, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
            if (ok) {
                ama = max(ama, mwr_absmax4(v.a));
                amb = max(amb, mwr_absmax4(v.b));
            }
        }
        float2 amax = mwr_group_max2<true>(float2(ama, amb), ws, sg, lane);
        float ia = (amax.x > 0.0f && isfinite(amax.x)) ? 1.0f / amax.x : 0.0f;
        float ib = (amax.y > 0.0f && isfinite(amax.y)) ? 1.0f / amax.y : 0.0f;
        float sca = 0.0f;
        float scb = 0.0f;
        for (uint base = 0u; base < d4; base += MWR_THREADS) {
            uint j = base + tid;
            bool ok = j < d4;
            ulong off = ulong(j) << 2u;
            mwr_dual v = mwr_dual_vec(
                streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
                sb, ub, sob, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
            if (ok) {
                float4 sa = v.a * ia;
                float4 sbv = v.b * ib;
                sca += dot(sa, sa);
                scb += dot(sbv, sbv);
            }
        }
        float2 sc = mwr_group_sum2<false>(float2(sca, scb), ws, sg, lane);
        inv_a = (ia > 0.0f)
            ? rsqrt(sc.x / float(dim) + eps_a * ia * ia) * ia
            : rsqrt(tot.x / float(dim) + eps_a);
        inv_b = (ib > 0.0f)
            ? rsqrt(sc.y / float(dim) + eps_b * ib * ib) * ib
            : rsqrt(tot.y / float(dim) + eps_b);
    }
    for (uint base = 0u; base < d4; base += MWR_THREADS) {
        uint j = base + tid;
        bool ok = j < d4;
        ulong off = ulong(j) << 2u;
        mwr_dual v = mwr_dual_vec(
            streams, upd, s_out, row_s, row_u, off, ulong(dim), s_cnt,
            sb, ub, sob, emit, ww_lane, ret_lane, rwa_lane, rwb_lane, ok);
        if (ok) {
            mwr_store_norm(out_a, gain_a, row_u, off, v.a, inv_a, gba, oba);
            mwr_store_norm(out_b, gain_b, row_u, off, v.b, inv_b, gbb, obb);
        }
    }
}

// Fused wide-residual write and dual read RMSNorm.
kernel void mwr_wr_norm2(
    device const uchar *streams [[buffer(0)]], device const uchar *upd [[buffer(1)]],
    device const uchar *w_logit [[buffer(2)]], device const uchar *r_logit [[buffer(3)]],
    device const uchar *read_logit_a [[buffer(4)]], device const uchar *gain_a [[buffer(5)]],
    device const uchar *read_logit_b [[buffer(6)]], device const uchar *gain_b [[buffer(7)]],
    device uchar *out_a [[buffer(8)]], device uchar *out_b [[buffer(9)]],
    device uchar *streams_out [[buffer(10)]],
    constant uint &rows [[buffer(11)]], constant uint &s_cnt [[buffer(12)]],
    constant uint &dim [[buffer(13)]], constant float &w_scale [[buffer(14)]],
    constant float &max_forget [[buffer(15)]], constant float &eps_a [[buffer(16)]],
    constant float &eps_b [[buffer(17)]], constant uint &emit_out [[buffer(18)]],
    constant uint &mask [[buffer(19)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[2u * MWR_WARPS];
    mwr_norm2_body(
        streams, upd, w_logit, r_logit, read_logit_a, gain_a, read_logit_b, gain_b,
        out_a, out_b, streams_out, ws,
        rows, s_cnt, dim, w_scale, max_forget, eps_a, eps_b, emit_out, mask, tg, tid);
}
