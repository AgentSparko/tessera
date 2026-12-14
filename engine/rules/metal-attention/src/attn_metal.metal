#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint AM_THREADS = 256u;
constant uint AM_WARPS = 8u;
constant uint AM_BQ = 16u;
constant uint AM_BK = 32u;
constant float AM_LOG2E = 1.4426950408889634f;
constant float AM_LN2 = 0.6931471805599453f;

enum AmFmt : uint {
    AM_F32 = 0u,
    AM_BF16 = 1u,
    AM_F16 = 2u,
    AM_FP8 = 3u,
    AM_NVFP4 = 4u,
};

constant half AM_E2M1_LUT[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

static inline uint am_kept_row(
    uint slot,
    uint pos,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table) {
    return kept_mode == 0u
        ? slot * kept_param + pos
        : (page_table[slot * kept_param + (pos >> page_shift)] << page_shift) | (pos & page_mask);
}

static inline float am_slot_bias(
    device const float *sb, uint stride, uint slot, uint pos, uint kv_heads, uint kvh) {
    return (stride > 0u && pos < stride)
        ? sb[(ulong(slot) * stride + pos) * kv_heads + kvh] * AM_LOG2E
        : 0.0f;
}

static inline float2 am_slot_bias2(
    device const float *sb, uint stride, uint slot, uint pos, uint kv_heads, uint kvh) {
    return float2(
        am_slot_bias(sb, stride, slot, pos, kv_heads, kvh),
        am_slot_bias(sb, stride, slot, pos + 1u, kv_heads, kvh));
}

// Decodes two E4M3 bytes to half2.
static inline half2 am_fp8_pair(uchar2 raw) {
    uint bits = uint(raw.x) | (uint(raw.y) << 16u);
    uint shifted = ((bits & 0x00800080u) << 8u) | ((bits & 0x007F007Fu) << 7u);
    return as_type<half2>(shifted) * half2(256.0h);
}

template <uint FMT>
static inline half4 am_load4_half(device const uchar *base, ulong off) {
    if constexpr (FMT == AM_NVFP4) {
        device const uchar *p = base + (off >> 4ul) * 9ul;
        half sc = am_fp8_pair(uchar2(p[0], 0u)).x;
        uint bo = 1u + (uint(off & 15ul) >> 1u);
        uint b0 = p[bo];
        uint b1 = p[bo + 1u];
        return half4(
            AM_E2M1_LUT[b0 & 0xFu],
            AM_E2M1_LUT[b0 >> 4u],
            AM_E2M1_LUT[b1 & 0xFu],
            AM_E2M1_LUT[b1 >> 4u]) * sc;
    } else if constexpr (FMT == AM_FP8) {
        uchar4 raw = *(device const uchar4 *)(base + off);
        return half4(am_fp8_pair(raw.xy), am_fp8_pair(raw.zw));
    } else if constexpr (FMT == AM_F16) {
        return *(device const half4 *)(base + (off << 1u));
    } else if constexpr (FMT == AM_BF16) {
        ushort4 bits = *(device const ushort4 *)(base + (off << 1u));
        return half4(as_type<float4>(uint4(bits) << 16u));
    } else {
        return half4(*(device const float4 *)(base + (off << 2u)));
    }
}

// Reduces warp partials in threadgroup memory and writes output.
template <uint D>
static inline void am_dec_finish(
    device float *out, uint row, uint qh, uint heads, uint splits, uint sp, uint tid,
    threadgroup float sm_o[AM_WARPS][D], threadgroup float sm_m[AM_WARPS],
    threadgroup float sm_l[AM_WARPS]) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        float best = -INFINITY;
        for (uint w = 0u; w < AM_WARPS; w++) {
            if (sm_l[w] > 0.0f) best = max(best, sm_m[w]);
        }
        float denom = 0.0f, sum = 0.0f;
        for (uint w = 0u; w < AM_WARPS; w++) {
            if (sm_l[w] > 0.0f) {
                float sc = exp2(sm_m[w] - best);
                denom += sm_l[w] * sc;
                sum += sm_o[w][tid] * sc;
            }
        }
        if (splits == 1u) {
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            out[(ulong(row) * heads + qh) * ulong(D) + tid] = sum * inv;
        } else {
            ulong pbase = ((ulong(row) * heads + qh) * splits + sp) * ulong(D + 2u);
            if (tid == 0u) {
                out[pbase] = (best == -INFINITY) ? -INFINITY : (best * AM_LN2);
                out[pbase + 1u] = denom;
            }
            out[pbase + 2u + tid] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-pass GQA=6 decode for D=256 with Q in threadgroup memory.
template <uint FMT>
static inline void am_dec_g6(
    device const float *q, device const uchar *k_buf, device const uchar *v_buf,
    device const uint *page_table, device const float *slot_bias, device float *out, float scale,
    uint row, uint kvh, uint sp, uint heads, uint kv_heads, uint splits, uint slot, uint k_start,
    uint k_end, uint kept_mode, uint kept_param, uint page_shift, uint page_mask, uint bias_stride,
    uint tid, threadgroup half sm_q[6][256], threadgroup float sm_o[AM_WARPS][256],
    threadgroup float sm_m[AM_WARPS], threadgroup float sm_l[AM_WARPS]) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    float qscale = scale * AM_LOG2E;
    #pragma unroll
    for (uint g = 0u; g < 6u; g++) {
        uint qh = kvh * 6u + g;
        sm_q[g][tid] = half(q[(ulong(row) * heads + qh) * 256ull + tid] * qscale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_g[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_g[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float4 a0[6], a1[6];
    #pragma unroll
    for (uint g = 0u; g < 6u; g++) {
        a0[g] = float4(0.0f);
        a1[g] = float4(0.0f);
    }

    uint d0 = lane * 4u;
    uint d1 = 128u + lane * 4u;
    for (uint t = k_start + simd; t < k_end; t += AM_WARPS) {
        uint kv_row = am_kept_row(slot, t, kept_mode, kept_param, page_shift, page_mask, page_table);
        ulong kv_base = (ulong(kv_row) * kv_heads + kvh) * 256ull;
        half4 kv0 = am_load4_half<FMT>(k_buf, kv_base + d0);
        half4 kv1 = am_load4_half<FMT>(k_buf, kv_base + d1);
        float sb = am_slot_bias(slot_bias, bias_stride, slot, t, kv_heads, kvh);
        float corr_g[6], wt_g[6];
        #pragma unroll
        for (uint g = 0u; g < 6u; g++) {
            half4 q0 = *(threadgroup const half4 *)(&sm_q[g][d0]);
            half4 q1 = *(threadgroup const half4 *)(&sm_q[g][d1]);
            float d = float(dot(q0, kv0) + dot(q1, kv1));
            float score = simd_sum(d) + sb;
            float next = max(m_g[g], score);
            float corr = (l_g[g] > 0.0f) ? exp2(m_g[g] - next) : 0.0f;
            float wt = exp2(score - next);
            m_g[g] = next;
            l_g[g] = l_g[g] * corr + wt;
            corr_g[g] = corr;
            wt_g[g] = wt;
        }
        float4 vv0 = float4(am_load4_half<FMT>(v_buf, kv_base + d0));
        float4 vv1 = float4(am_load4_half<FMT>(v_buf, kv_base + d1));
        #pragma unroll
        for (uint g = 0u; g < 6u; g++) {
            a0[g] = fma(vv0, float4(wt_g[g]), a0[g] * corr_g[g]);
            a1[g] = fma(vv1, float4(wt_g[g]), a1[g] * corr_g[g]);
        }
    }

    #pragma unroll
    for (uint g = 0u; g < 6u; g++) {
        uint qh = kvh * 6u + g;
        if (lane == 0u) {
            sm_m[simd] = m_g[g];
            sm_l[simd] = l_g[g];
        }
        *(threadgroup float4 *)(&sm_o[simd][d0]) = a0[g];
        *(threadgroup float4 *)(&sm_o[simd][d1]) = a1[g];
        am_dec_finish<256u>(out, row, qh, heads, splits, sp, tid, sm_o, sm_m, sm_l);
    }
}

struct AmDecCtx {
    device const float *q;
    device const uchar *k_buf;
    device const uchar *v_buf;
    device const uint *page_table;
    device const float *slot_bias;
    device float *out;
    float qscale;
    uint row, kvh, sp, heads, kv_heads, gqa, splits, slot;
    uint k_start, k_end, kept_mode, kept_param, page_shift, page_mask, bias_stride;
};

// Sub-warp coalesced GQA split-K decode for G heads.
template <uint D, uint FMT, uint G>
static inline void am_dec_group(
    thread const AmDecCtx &c, uint g0, uint tid, threadgroup float sm_o[AM_WARPS][D],
    threadgroup float sm_m[AM_WARPS], threadgroup float sm_l[AM_WARPS]) {
    constexpr uint SUB = D / 8u;
    constexpr uint TOKS = 32u / SUB;
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint sub = lane / SUB;
    uint sl = lane & (SUB - 1u);
    uint d0 = sl << 3u;
    float m_g[G], l_g[G];
    half4 q0[G], q1[G];
    float4 a0[G], a1[G];
    #pragma unroll
    for (uint g = 0u; g < G; g++) {
        uint qh = c.kvh * c.gqa + g0 + g;
        ulong qb = (ulong(c.row) * c.heads + qh) * ulong(D) + d0;
        q0[g] = half4(*(device const float4 *)(c.q + qb) * c.qscale);
        q1[g] = half4(*(device const float4 *)(c.q + qb + 4u) * c.qscale);
        a0[g] = float4(0.0f);
        a1[g] = float4(0.0f);
        m_g[g] = -INFINITY;
        l_g[g] = 0.0f;
    }
    uint per_w = (c.k_end - c.k_start + AM_WARPS - 1u) / AM_WARPS;
    uint t_beg = min(c.k_start + simd * per_w + sub, c.k_end);
    uint t_lim = min(c.k_start + (simd + 1u) * per_w, c.k_end);
    for (uint t = t_beg; t < t_lim; t += TOKS) {
        uint kv_row = am_kept_row(c.slot, t, c.kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
        ulong kb = (ulong(kv_row) * c.kv_heads + c.kvh) * ulong(D) + d0;
        half4 k0 = am_load4_half<FMT>(c.k_buf, kb);
        half4 k1 = am_load4_half<FMT>(c.k_buf, kb + 4u);
        float sb = am_slot_bias(c.slot_bias, c.bias_stride, c.slot, t, c.kv_heads, c.kvh);
        float corr_g[G], wt_g[G];
        #pragma unroll
        for (uint g = 0u; g < G; g++) {
            float d = float(dot(q0[g], k0) + dot(q1[g], k1));
            #pragma unroll
            for (uint s = 1u; s < SUB; s <<= 1u) d += simd_shuffle_xor(d, ushort(s));
            d += sb;
            float next = max(m_g[g], d);
            float corr = (l_g[g] > 0.0f) ? exp2(m_g[g] - next) : 0.0f;
            float wt = exp2(d - next);
            m_g[g] = next;
            l_g[g] = l_g[g] * corr + wt;
            corr_g[g] = corr;
            wt_g[g] = wt;
        }
        float4 v0 = float4(am_load4_half<FMT>(c.v_buf, kb));
        float4 v1 = float4(am_load4_half<FMT>(c.v_buf, kb + 4u));
        #pragma unroll
        for (uint g = 0u; g < G; g++) {
            a0[g] = fma(v0, float4(wt_g[g]), a0[g] * corr_g[g]);
            a1[g] = fma(v1, float4(wt_g[g]), a1[g] * corr_g[g]);
        }
    }
    #pragma unroll
    for (uint g = 0u; g < G; g++) {
        #pragma unroll
        for (uint s = SUB; s < 32u; s <<= 1u) {
            float mp = simd_shuffle_xor(m_g[g], ushort(s));
            float lp = simd_shuffle_xor(l_g[g], ushort(s));
            float best = max(m_g[g], mp);
            float s0 = (l_g[g] > 0.0f) ? exp2(m_g[g] - best) : 0.0f;
            float s1 = (lp > 0.0f) ? exp2(mp - best) : 0.0f;
            m_g[g] = best;
            l_g[g] = l_g[g] * s0 + lp * s1;
            a0[g] = a0[g] * s0 + simd_shuffle_xor(a0[g], ushort(s)) * s1;
            a1[g] = a1[g] * s0 + simd_shuffle_xor(a1[g], ushort(s)) * s1;
        }
        uint qh = c.kvh * c.gqa + g0 + g;
        if (sub == 0u) {
            if (sl == 0u) {
                sm_m[simd] = m_g[g];
                sm_l[simd] = l_g[g];
            }
            *(threadgroup float4 *)(&sm_o[simd][d0]) = a0[g];
            *(threadgroup float4 *)(&sm_o[simd][d0 + 4u]) = a1[g];
        }
        am_dec_finish<D>(c.out, c.row, qh, c.heads, c.splits, c.sp, tid, sm_o, sm_m, sm_l);
    }
}

template <uint D, uint FMT>
static inline void am_dec_body(
    device const float *q, device const uchar *k_buf, device const uchar *v_buf,
    device const uint *slots, device const uint *positions, device const uint *page_table,
    device const float *slot_bias, device float *out, float scale, uint rows, uint keys, uint heads,
    uint kv_heads, uint splits, uint kept_mode, uint kept_param, uint page_shift, uint page_mask,
    uint bias_stride, uint tg_x, uint tid,
    threadgroup half sm_q[(D == 256u) ? 6u : 1u][(D == 256u) ? D : 1u], threadgroup float sm_o[AM_WARPS][D],
    threadgroup float sm_m[AM_WARPS], threadgroup float sm_l[AM_WARPS]) {
    uint sp = tg_x % splits;
    uint rk = tg_x / splits;
    uint kvh = rk % kv_heads;
    uint row = rk / kv_heads;
    if (row >= rows) return;

    uint gqa = heads / kv_heads;
    uint slot = slots[row];
    uint pos = positions[row];
    uint nkeys = min(pos + 1u, keys);

    uint chunk = (nkeys + splits - 1u) / splits;
    uint k_start = min(sp * chunk, nkeys);
    uint k_end = min(k_start + chunk, nkeys);

    if constexpr (D == 256u) {
        if (gqa == 6u) {
            am_dec_g6<FMT>(
                q, k_buf, v_buf, page_table, slot_bias, out, scale, row, kvh, sp, heads, kv_heads,
                splits, slot, k_start, k_end, kept_mode, kept_param, page_shift, page_mask,
                bias_stride, tid, sm_q, sm_o, sm_m, sm_l);
            return;
        }
    }
    AmDecCtx ctx = {
        q, k_buf, v_buf, page_table, slot_bias, out, scale * AM_LOG2E,
        row, kvh, sp, heads, kv_heads, gqa, splits, slot,
        k_start, k_end, kept_mode, kept_param, page_shift, page_mask, bias_stride
    };
    (void)sm_q;
    if ((gqa % 3u) == 0u) {
        for (uint g0 = 0u; g0 < gqa; g0 += 3u) {
            am_dec_group<D, FMT, 3u>(ctx, g0, tid, sm_o, sm_m, sm_l);
        }
    } else if ((gqa & 3u) == 0u) {
        for (uint g0 = 0u; g0 < gqa; g0 += 4u) {
            am_dec_group<D, FMT, 4u>(ctx, g0, tid, sm_o, sm_m, sm_l);
        }
    } else if ((gqa & 1u) == 0u) {
        for (uint g0 = 0u; g0 < gqa; g0 += 2u) {
            am_dec_group<D, FMT, 2u>(ctx, g0, tid, sm_o, sm_m, sm_l);
        }
    } else {
        for (uint g0 = 0u; g0 < gqa; g0 += 1u) {
            am_dec_group<D, FMT, 1u>(ctx, g0, tid, sm_o, sm_m, sm_l);
        }
    }
}

// Combines split-K partials into final output.
kernel void am_dec_reduce(
    device const float *part [[buffer(0)]], device float *out [[buffer(1)]],
    constant uint &lists [[buffer(2)]], constant uint &splits [[buffer(3)]],
    constant uint &width [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint list = tg.x;
    if (list >= lists || tid >= width) return;
    ulong stride = ulong(width + 2u);
    ulong base = ulong(list) * splits * stride;

    float best = -INFINITY;
    for (uint s = 0u; s < splits; s++) {
        float l = part[base + ulong(s) * stride + 1u];
        if (l > 0.0f) {
            best = max(best, part[base + ulong(s) * stride]);
        }
    }
    float denom = 0.0f;
    float sum = 0.0f;
    for (uint s = 0u; s < splits; s++) {
        float l = part[base + ulong(s) * stride + 1u];
        if (l > 0.0f) {
            float m = part[base + ulong(s) * stride];
            float sc = exp(m - best);
            denom += l * sc;
            sum += part[base + ulong(s) * stride + 2u + tid] * sc;
        }
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    out[ulong(list) * width + tid] = sum * inv;
}

// Returns the longest key limit, sets the shortest nonzero one.
static inline uint am_live_span(threadgroup const uint *to_s, uint n, thread uint &min_live) {
    uint last = 0u;
    min_live = 0xFFFFFFFFu;
    for (uint i = 0u; i < n; i++) {
        uint lim = to_s[i];
        last = max(last, lim);
        if (lim > 0u) min_live = min(min_live, lim);
    }
    if (min_live == 0xFFFFFFFFu) min_live = 0u;
    return last;
}

template <uint DTILES>
static inline void am_store_o(
    device float *row_out, uint cbase, thread simdgroup_float8x8 o_acc[DTILES], float inv) {
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        row_out[cbase + j * 8u] = o_acc[j].thread_elements()[0] * inv;
        row_out[cbase + j * 8u + 1u] = o_acc[j].thread_elements()[1] * inv;
    }
}

// Runs one [k_start, k_end) MMA attention pass over BQ=16 queries.
template <uint D, uint FMT, uint DTILES>
static inline void am_mma_kv_loop(
    device const uchar *k_buf, device const uchar *v_buf, device const uint *page_table,
    device const float *slot_bias, uint bias_stride, uint slot, uint kvh, uint kv_heads,
    uint k_start, uint k_end, uint min_live, uint kept_mode, uint kept_param, uint page_shift,
    uint page_mask, uint tid, uint simd, uint lane, uint qg, uint dg, uint tile_row,
    threadgroup half *qs, threadgroup half *kvs, threadgroup float *ss, threadgroup half *ps,
    threadgroup float *alpha_s, threadgroup float *m_s, threadgroup float *l_s,
    threadgroup uint *to_s, threadgroup float *diag_s, thread simdgroup_float8x8 o_acc[DTILES]) {
    constexpr uint STRIDE = D + 8u;
    constexpr uint PER_T = D / 8u;
    uint kr = tid >> 3u;
    uint kt = tid & 7u;
    uint col0 = dg * (D / 4u);
    if (tid < 128u) diag_s[tid] = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = k_start; k0 < k_end; k0 += AM_BK) {
        uint k_pos = k0 + kr;
        uint kv_row = (k_pos < k_end)
                          ? am_kept_row(slot, k_pos, kept_mode, kept_param, page_shift, page_mask, page_table)
                          : 0u;
        ulong kv_base = (ulong(kv_row) * kv_heads + kvh) * D + kt * PER_T;

        if (k_pos < k_end) {
            #pragma unroll
            for (uint d = 0u; d < PER_T; d += 4u) {
                *(threadgroup half4 *)(kvs + kr * STRIDE + kt * PER_T + d) =
                    am_load4_half<FMT>(k_buf, kv_base + d);
            }
        } else {
            #pragma unroll
            for (uint d = 0u; d < PER_T; d += 4u) {
                *(threadgroup half4 *)(kvs + kr * STRIDE + kt * PER_T + d) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < D; d += 8u) {
            simdgroup_half8x8 qa, kb;
            simdgroup_load(qa, qs + (qg * 8u) * STRIDE + d, STRIDE);
            simdgroup_load(kb, kvs + (dg * 8u) * STRIDE + d, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, qa, kb, s_acc);
        }
        simdgroup_store(s_acc, ss + (qg * 8u) * 36u + dg * 8u, 36u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_interior = (k0 + AM_BK <= min_live) && (k0 + AM_BK <= k_end);
        uint kp = k0 + lane;
        float sb = (kp < k_end) ? am_slot_bias(slot_bias, bias_stride, slot, kp, kv_heads, kvh) : 0.0f;
        #pragma unroll
        for (uint ri = 0u; ri < 2u; ri++) {
            uint r = simd * 2u + ri;
            uint lim = to_s[r];
            bool seen = (full_interior && lim > 0u) || ((kp < lim) && (kp < k_end));
            float val = seen ? (ss[r * 36u + lane] + sb) : -INFINITY;
            float rmax = simd_max(val);
            float m_old = m_s[r];
            float m_new = max(m_old, rmax);
            float safe = (m_new == -INFINITY) ? 0.0f : m_new;
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - safe);
            float p = seen ? exp2(val - safe) : 0.0f;
            float psum = simd_sum(p);
            ps[r * 36u + lane] = half(p);
            if (lane == 0u) {
                m_s[r] = m_new;
                l_s[r] = l_s[r] * alpha + psum;
                alpha_s[r] = alpha;
                diag_s[(r >> 3u) * 64u + (r & 7u) * 9u] = alpha;
            }
        }
        if (k_pos < k_end) {
            #pragma unroll
            for (uint d = 0u; d < PER_T; d += 4u) {
                *(threadgroup half4 *)(kvs + kr * STRIDE + kt * PER_T + d) =
                    am_load4_half<FMT>(v_buf, kv_base + d);
            }
        } else {
            #pragma unroll
            for (uint d = 0u; d < PER_T; d += 4u) {
                *(threadgroup half4 *)(kvs + kr * STRIDE + kt * PER_T + d) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a = alpha_s[qg * 8u + tile_row];
        if (simd_any(a != 1.0f)) {
            simdgroup_float8x8 da;
            simdgroup_load(da, diag_s + qg * 64u, 8u);
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                simdgroup_multiply(o_acc[j], da, o_acc[j]);
            }
        }
        for (uint k8 = 0u; k8 < AM_BK; k8 += 8u) {
            simdgroup_half8x8 pa;
            simdgroup_load(pa, ps + (qg * 8u) * 36u + k8, 36u);
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, kvs + k8 * STRIDE + col0 + j * 8u, STRIDE);
                simdgroup_multiply_accumulate(o_acc[j], pa, vb, o_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Native Metal FlashAttention-2 prefill for causal ragged attention.
template <uint D, uint FMT>
static inline void am_pf_body(
    device const float *q, device const uchar *k_buf, device const uchar *v_buf,
    device const uint *slots, device const uint *positions, device const uint *page_table,
    device const float *slot_bias, device float *out, float scale, uint rows, uint keys, uint heads,
    uint kv_heads, uint kept_mode, uint kept_param, uint page_shift, uint page_mask,
    uint bias_stride, uint tg_x, uint tid, threadgroup half *qs, threadgroup half *kvs,
    threadgroup float *ss, threadgroup half *ps, threadgroup float *alpha_s, threadgroup float *m_s,
    threadgroup float *l_s, threadgroup uint *to_s, threadgroup float *diag_s) {
    constexpr uint STRIDE = D + 8u;
    constexpr uint DTILES = D / 32u;
    constexpr uint Q_ELEMS = AM_BQ * D;

    uint head = tg_x % heads;
    uint qb = tg_x / heads;
    uint q0 = qb * AM_BQ;
    if (q0 >= rows) return;

    uint kvh = head / (heads / kv_heads);
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint qg = simd >> 2u;   // 0..1 (8 rows each)
    uint dg = simd & 3u;    // 0..3 (8 keys in S, D/4 cols in O)
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    float qscale = scale * AM_LOG2E;

    for (uint idx = tid * 4u; idx < Q_ELEMS; idx += AM_THREADS * 4u) {
        uint r = idx / D;
        uint d = idx % D;
        half4 qh = half4(0.0h);
        if (q0 + r < rows) {
            ulong q_off = (ulong(q0 + r) * heads + head) * D + d;
            qh = half4(*(device const float4 *)(q + q_off) * qscale);
        }
        *(threadgroup half4 *)(qs + r * STRIDE + d) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < AM_BQ; pass++) {
        uint lead = q0 + pass;
        bool live = (lead < rows);
        uint slot = live ? slots[lead] : 0u;
        bool fresh = live;
        if (live) {
            for (uint j = 0u; j < pass; j++) {
                if (slots[q0 + j] == slot) {
                    fresh = false;
                    break;
                }
            }
        }
        if (!fresh) continue;

        if (tid < AM_BQ) {
            uint r = q0 + tid;
            uint lim = (r < rows && slots[r] == slot) ? min(positions[r] + 1u, keys) : 0u;
            to_s[tid] = lim;
            m_s[tid] = -INFINITY;
            l_s[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint min_live;
        uint last = am_live_span(to_s, AM_BQ, min_live);
        simdgroup_float8x8 o_acc[DTILES];
        am_mma_kv_loop<D, FMT, DTILES>(
            k_buf, v_buf, page_table, slot_bias, bias_stride, slot, kvh, kv_heads, 0u, last,
            min_live, kept_mode, kept_param, page_shift, page_mask, tid, simd, lane, qg, dg,
            tile_row, qs, kvs, ss, ps, alpha_s, m_s, l_s, to_s, diag_s, o_acc);

        uint r = qg * 8u + tile_row;
        if (to_s[r] > 0u) {
            float inv = (l_s[r] > 0.0f) ? (1.0f / l_s[r]) : 0.0f;
            device float *row_out = out + (ulong(q0 + r) * heads + head) * D;
            am_store_o<DTILES>(row_out, dg * (D / 4u) + tile_col, o_acc, inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct AmPfCtx {
    device const float *q;
    device const uchar *k_buf;
    device const uchar *v_buf;
    device const uint *slots;
    device const uint *positions;
    device const uint *page_table;
    device const float *slot_bias;
    device float *out;
    float qscale;
    uint rows, keys, heads, kv_heads, kept_mode, kept_param, page_shift, page_mask, bias_stride;
};

template <uint DTILES, uint STRIDE>
static inline void am_pf64_pv(
    float alpha, threadgroup const float *my_diag, threadgroup const half *p_warp,
    threadgroup const half *vs, thread simdgroup_float8x8 (&o)[DTILES]) {
    if (simd_any(alpha != 1.0f)) {
        simdgroup_float8x8 da;
        simdgroup_load(da, my_diag, 8u);
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) simdgroup_multiply(o[j], da, o[j]);
    }
    simdgroup_half8x8 pa[4];
    #pragma unroll
    for (uint k8 = 0u; k8 < 4u; k8++) simdgroup_load(pa[k8], p_warp + k8 * 8u, 36u);
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; k8++) {
            simdgroup_half8x8 vb;
            simdgroup_load(vb, vs + (k8 * 8u) * STRIDE + j * 8u, STRIDE);
            simdgroup_multiply_accumulate(o[j], pa[k8], vb, o[j]);
        }
    }
}

// BQ=64 8-warp register-Q prefill with combined K/V staging.
template <uint D, uint FMT>
static inline void am_pf64_body(
    thread const AmPfCtx &c, uint tg_x, uint tid, threadgroup half *kv, threadgroup half *ps,
    threadgroup float *diag_s, threadgroup uint *to_s, threadgroup uint *slot_s) {
    constexpr uint BQ64 = 64u, STRIDE = D + 8u, DTILES = D / 8u;
    constexpr uint VECS = D / 4u, ROWS_STEP = AM_THREADS / VECS;

    // Dispatch slot-boundary block 0 first, then longest causal blocks first.
    uint n_qblk = (c.rows + BQ64 - 1u) / BQ64;
    uint q_ord = tg_x / c.heads;
    uint qb = (q_ord == 0u) ? 0u : (n_qblk - q_ord);
    uint head = tg_x % c.heads;
    uint kvh = head / (c.heads / c.kv_heads);
    uint q0 = qb * BQ64;
    if (q0 >= c.rows) return;

    uint simd = tid >> 5u, lane = tid & 31u;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint lc = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint my_row = simd * 8u + lr;
    uint d0 = (tid & (VECS - 1u)) << 2u;
    uint r_base = tid / VECS;
    #pragma unroll
    for (uint r = r_base; r < BQ64; r += ROWS_STEP) {
        half4 qh = half4(0.0h);
        if (q0 + r < c.rows) {
            qh = half4(*(device const float4 *)(c.q + (ulong(q0 + r) * c.heads + head) * D + d0) * c.qscale);
        }
        *(threadgroup half4 *)(kv + r * STRIDE + d0) = qh;
    }
    diag_s[tid] = 0.0f;
    diag_s[tid + AM_THREADS] = 0.0f;
    uint live_q = min(BQ64, c.rows - q0);
    if (tid < BQ64) slot_s[tid] = (tid < live_q) ? c.slots[q0 + tid] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[DTILES];
    #pragma unroll
    for (uint d = 0u; d < DTILES; d++) {
        simdgroup_load(q_reg[d], kv + (simd * 8u) * STRIDE + d * 8u, STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool same_slot = true;
    for (uint j = 1u; j < live_q; j++) {
        if (slot_s[j] != slot_s[0]) same_slot = false;
    }
    uint max_passes = same_slot ? 1u : live_q;
    threadgroup half *ks = kv;
    threadgroup half *vs = kv + AM_BK * STRIDE;
    threadgroup float *my_diag = diag_s + simd * 64u;
    threadgroup half *p_warp = ps + (simd * 8u) * 36u;

    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = slot_s[pass];
        if (slot != 0xFFFFFFFFu) {
            for (uint j = 0u; j < pass; j++) {
                if (slot_s[j] == slot) slot = 0xFFFFFFFFu;
            }
        }
        if (slot == 0xFFFFFFFFu) continue;
        if (tid < BQ64) {
            to_s[tid] = (tid < live_q && slot_s[tid] == slot) ? min(c.positions[q0 + tid] + 1u, c.keys) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint min_live;
        uint last = am_live_span(to_s, BQ64, min_live);
        bool all_live = (to_s[my_row] > 0u);
        bool warp_live = simd_any(all_live);
        float m_cur = -INFINITY, l_cur = 0.0f;
        simdgroup_float8x8 o[DTILES];
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < last; k0 += AM_BK) {
            #pragma unroll
            for (uint kr = r_base; kr < AM_BK; kr += ROWS_STEP) {
                uint kp = k0 + kr;
                half4 kh = half4(0.0h), vh = half4(0.0h);
                if (kp < last) {
                    uint kv_row = am_kept_row(
                        slot, kp, c.kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
                    ulong off = (ulong(kv_row) * c.kv_heads + kvh) * D + d0;
                    kh = am_load4_half<FMT>(c.k_buf, off);
                    vh = am_load4_half<FMT>(c.v_buf, off);
                }
                *(threadgroup half4 *)(ks + kr * STRIDE + d0) = kh;
                *(threadgroup half4 *)(vs + kr * STRIDE + d0) = vh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_live) {
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = s0, s2 = s0, s3 = s0;
                #pragma unroll
                for (uint d = 0u; d < DTILES; d++) {
                    simdgroup_half8x8 kt;
                    simdgroup_load(kt, ks + 0u * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, q_reg[d], kt, s0);
                    simdgroup_load(kt, ks + 8u * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s1, q_reg[d], kt, s1);
                    simdgroup_load(kt, ks + 16u * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s2, q_reg[d], kt, s2);
                    simdgroup_load(kt, ks + 24u * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s3, q_reg[d], kt, s3);
                }

                float2 q0 = float2(s0.thread_elements()[0], s0.thread_elements()[1]);
                float2 q1 = float2(s1.thread_elements()[0], s1.thread_elements()[1]);
                float2 q2 = float2(s2.thread_elements()[0], s2.thread_elements()[1]);
                float2 q3 = float2(s3.thread_elements()[0], s3.thread_elements()[1]);
                if (c.bias_stride > 0u) {
                    q0 += am_slot_bias2(c.slot_bias, c.bias_stride, slot, k0 + lc, c.kv_heads, kvh);
                    q1 += am_slot_bias2(c.slot_bias, c.bias_stride, slot, k0 + lc + 8u, c.kv_heads, kvh);
                    q2 += am_slot_bias2(c.slot_bias, c.bias_stride, slot, k0 + lc + 16u, c.kv_heads, kvh);
                    q3 += am_slot_bias2(c.slot_bias, c.bias_stride, slot, k0 + lc + 24u, c.kv_heads, kvh);
                }
                if (!all_live || k0 + AM_BK > min_live) {
                    uint2 lim = uint2(to_s[my_row]);
                    uint2 col = uint2(k0 + lc, k0 + lc + 1u);
                    q0 = select(float2(-INFINITY), q0, col < lim);
                    q1 = select(float2(-INFINITY), q1, col + 8u < lim);
                    q2 = select(float2(-INFINITY), q2, col + 16u < lim);
                    q3 = select(float2(-INFINITY), q3, col + 24u < lim);
                }
                float2 rm2 = max(max(q0, q1), max(q2, q3));
                float rmax = max(rm2.x, rm2.y);
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                float m_new = max(m_cur, rmax);
                float safe = (m_new == -INFINITY) ? 0.0f : m_new;
                float alpha = (m_cur == -INFINITY) ? 0.0f : exp2(m_cur - safe);
                float2 w0 = exp2(q0 - safe), w1 = exp2(q1 - safe);
                float2 w2 = exp2(q2 - safe), w3 = exp2(q3 - safe);
                float2 ws2 = (w0 + w1) + (w2 + w3);
                float psum = ws2.x + ws2.y;
                psum += simd_shuffle_xor(psum, 1u);
                psum += simd_shuffle_xor(psum, 8u);
                l_cur = l_cur * alpha + psum;
                m_cur = m_new;

                if (lc == 0u) my_diag[lr * 9u] = alpha;
                threadgroup half *prow = p_warp + lr * 36u + lc;
                *(threadgroup half2 *)(prow + 0u) = half2(w0);
                *(threadgroup half2 *)(prow + 8u) = half2(w1);
                *(threadgroup half2 *)(prow + 16u) = half2(w2);
                *(threadgroup half2 *)(prow + 24u) = half2(w3);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                am_pf64_pv<DTILES, STRIDE>(alpha, my_diag, p_warp, vs, o);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (to_s[my_row] > 0u) {
            float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            am_store_o<DTILES>(c.out + (ulong(q0 + my_row) * c.heads + head) * D, lc, o, inv);
        }
        if (pass + 1u < max_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define AM_DEC_ARGS                                                                          \
    device const float *q [[buffer(0)]],                                                     \
    device const uchar *k_buf [[buffer(1)]],                                                 \
    device const uchar *v_buf [[buffer(2)]],                                                 \
    device const uint *slots [[buffer(3)]],                                                  \
    device const uint *positions [[buffer(4)]],                                              \
    device const uint *page_table [[buffer(5)]],                                             \
    device float *out [[buffer(6)]],                                                         \
    constant float &scale [[buffer(7)]],                                                     \
    constant uint &rows [[buffer(8)]],                                                       \
    constant uint &keys [[buffer(9)]],                                                       \
    constant uint &heads [[buffer(10)]],                                                     \
    constant uint &kv_heads [[buffer(11)]],                                                  \
    constant uint &splits [[buffer(12)]],                                                    \
    constant uint &kept_mode [[buffer(13)]],                                                 \
    constant uint &kept_param [[buffer(14)]],                                                \
    constant uint &page_shift [[buffer(15)]],                                                \
    constant uint &page_mask [[buffer(16)]],                                                 \
    constant uint &seqs [[buffer(17)]],                                                      \
    device const float *slot_bias [[buffer(18)]],                                            \
    constant uint &bias_stride [[buffer(19)]],                                               \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define AM_MMA_SCRATCH(D)                                                                    \
    threadgroup half qs[AM_BQ * (D + 8u)];                                                   \
    threadgroup half kvs[AM_BK * (D + 8u)];                                                  \
    threadgroup float ss[AM_BQ * 36u];                                                       \
    threadgroup half ps[AM_BQ * 36u];                                                        \
    threadgroup float alpha_s[AM_BQ];                                                        \
    threadgroup float m_s[AM_BQ];                                                            \
    threadgroup float l_s[AM_BQ];                                                            \
    threadgroup uint to_s[AM_BQ];                                                            \
    threadgroup float diag_s[128u];

// Batched-query shared-KV split-K MMA decode for D=256, GQA=6.
template <uint FMT>
kernel void am_dec_m256(AM_DEC_ARGS) {
    AM_MMA_SCRATCH(256u)
    threadgroup uint sm_r[AM_BQ];
    threadgroup uint sm_pos[AM_BQ];
    threadgroup uint sm_cnt;
    constexpr uint STRIDE = 264u;
    uint q_blocks = (rows * 6u + AM_BQ - 1u) / AM_BQ;
    uint sp = tg.x % splits;
    uint rem = tg.x / splits;
    uint qb = rem % q_blocks;
    uint sk = rem / q_blocks;
    uint kvh = sk % kv_heads;
    uint slot = sk / kv_heads;
    if (slot >= seqs || rows == 0u) return;

    if (tid == 0u) {
        uint cnt = 0u;
        for (uint r = 0u; r < rows && cnt < AM_BQ; r++) {
            if (slots[r] == slot) {
                sm_r[cnt] = r;
                sm_pos[cnt] = positions[r];
                cnt++;
            }
        }
        sm_cnt = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_q = sm_cnt * 6u;
    uint q_base = qb * AM_BQ;
    if (q_base >= total_q) return;
    uint chunk_q = min(AM_BQ, total_q - q_base);

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint qg = simd >> 2u;
    uint dg = simd & 3u;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    float qscale = scale * AM_LOG2E;

    for (uint idx = tid * 4u; idx < AM_BQ * 256u; idx += AM_THREADS * 4u) {
        uint qi = idx >> 8u;
        uint d = idx & 255u;
        half4 qh = half4(0.0h);
        if (qi < chunk_q) {
            uint gidx = q_base + qi;
            uint row = sm_r[gidx / 6u];
            uint qh_idx = kvh * 6u + (gidx % 6u);
            ulong q_off = (ulong(row) * heads + qh_idx) * 256ull + d;
            qh = half4(*(device const float4 *)(q + q_off) * qscale);
        }
        *(threadgroup half4 *)(qs + qi * STRIDE + d) = qh;
    }
    if (tid < AM_BQ) {
        if (tid < chunk_q) {
            uint gidx = q_base + tid;
            to_s[tid] = min(sm_pos[gidx / 6u] + 1u, keys);
        } else {
            to_s[tid] = 0u;
        }
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_live;
    uint max_lim = am_live_span(to_s, chunk_q, min_live);
    uint k_chunk = (max_lim + splits - 1u) / splits;
    uint k_start = min(sp * k_chunk, max_lim);
    uint k_end = min(k_start + k_chunk, max_lim);

    simdgroup_float8x8 o_acc[8];
    am_mma_kv_loop<256u, FMT, 8u>(
        k_buf, v_buf, page_table, slot_bias, bias_stride, slot, kvh, kv_heads, k_start, k_end,
        min_live, kept_mode, kept_param, page_shift, page_mask, tid, simd, lane, qg, dg, tile_row,
        qs, kvs, ss, ps, alpha_s, m_s, l_s, to_s, diag_s, o_acc);

    uint r = qg * 8u + tile_row;
    if (r < chunk_q) {
        uint gidx = q_base + r;
        uint row = sm_r[gidx / 6u];
        uint qh_idx = kvh * 6u + (gidx % 6u);
        uint cbase = dg * 64u + tile_col;
        if (splits == 1u) {
            float inv = (l_s[r] > 0.0f) ? (1.0f / l_s[r]) : 0.0f;
            am_store_o<8u>(out + (ulong(row) * heads + qh_idx) * 256ull, cbase, o_acc, inv);
        } else {
            ulong pbase = ((ulong(row) * heads + qh_idx) * splits + sp) * 258ull;
            if (dg == 0u && tile_col == 0u) {
                out[pbase] = (l_s[r] > 0.0f) ? (m_s[r] * AM_LN2) : -INFINITY;
                out[pbase + 1u] = l_s[r];
            }
            am_store_o<8u>(out + pbase + 2u, cbase, o_acc, 1.0f);
        }
    }
}

#define AM_DEC_ENTRY(NAME, D, FMT)                                                           \
    kernel void NAME(AM_DEC_ARGS) {                                                          \
        (void)seqs;                                                                          \
        threadgroup half sm_q[(D == 256u) ? 6u : 1u][(D == 256u) ? D : 1u];                  \
        threadgroup float sm_o[AM_WARPS][D];                                                 \
        threadgroup float sm_m[AM_WARPS];                                                    \
        threadgroup float sm_l[AM_WARPS];                                                    \
        am_dec_body<D, FMT>(                                                                 \
            q, k_buf, v_buf, slots, positions, page_table, slot_bias, out, scale, rows, keys,\
            heads, kv_heads, splits, kept_mode, kept_param, page_shift, page_mask,           \
            bias_stride, tg.x, tid, sm_q, sm_o, sm_m, sm_l);                                 \
    }

#define AM_DEC_DIM(D) \
    AM_DEC_ENTRY(am_dec_##D##_f32, D##u, AM_F32) \
    AM_DEC_ENTRY(am_dec_##D##_bf16, D##u, AM_BF16) \
    AM_DEC_ENTRY(am_dec_##D##_f16, D##u, AM_F16) \
    AM_DEC_ENTRY(am_dec_##D##_fp8, D##u, AM_FP8) \
    AM_DEC_ENTRY(am_dec_##D##_nvfp4, D##u, AM_NVFP4)

AM_DEC_DIM(64)
AM_DEC_DIM(128)
AM_DEC_DIM(256)

#define AM_DEC_MULTI_ENTRY(NAME, FMT) \
    template [[host_name(#NAME)]] kernel void am_dec_m256<FMT>(AM_DEC_ARGS);

AM_DEC_MULTI_ENTRY(am_dec_m256_f32, AM_F32)
AM_DEC_MULTI_ENTRY(am_dec_m256_bf16, AM_BF16)
AM_DEC_MULTI_ENTRY(am_dec_m256_f16, AM_F16)
AM_DEC_MULTI_ENTRY(am_dec_m256_fp8, AM_FP8)
AM_DEC_MULTI_ENTRY(am_dec_m256_nvfp4, AM_NVFP4)

#define AM_PF64_ENTRY(NAME, D, FMT)                                                          \
    kernel void NAME(AM_DEC_ARGS) {                                                          \
        (void)splits; (void)seqs;                                                            \
        threadgroup half kv[2u * AM_BK * (D + 8u)], ps[64u * 36u];                           \
        threadgroup float diag_s[AM_WARPS * 64u];                                            \
        threadgroup uint to_s[64u], slot_s[64u];                                             \
        AmPfCtx ctx = {                                                                      \
            q, k_buf, v_buf, slots, positions, page_table, slot_bias, out, scale * AM_LOG2E, \
            rows, keys, heads, kv_heads, kept_mode, kept_param, page_shift, page_mask,       \
            bias_stride                                                                      \
        };                                                                                   \
        am_pf64_body<D, FMT>(ctx, tg.x, tid, kv, ps, diag_s, to_s, slot_s);                  \
    }

#define AM_PF_ENTRY(NAME, D, FMT)                                                            \
    kernel void NAME(AM_DEC_ARGS) {                                                          \
        (void)splits; (void)seqs;                                                            \
        AM_MMA_SCRATCH(D)                                                                    \
        am_pf_body<D, FMT>(                                                                  \
            q, k_buf, v_buf, slots, positions, page_table, slot_bias, out, scale, rows, keys,\
            heads, kv_heads, kept_mode, kept_param, page_shift, page_mask, bias_stride,      \
            tg.x, tid, qs, kvs, ss, ps, alpha_s, m_s, l_s, to_s, diag_s);                    \
    }

#define AM_PF_DIM(MACRO, D) \
    MACRO(am_pf_##D##_f32, D##u, AM_F32) \
    MACRO(am_pf_##D##_bf16, D##u, AM_BF16) \
    MACRO(am_pf_##D##_f16, D##u, AM_F16) \
    MACRO(am_pf_##D##_fp8, D##u, AM_FP8) \
    MACRO(am_pf_##D##_nvfp4, D##u, AM_NVFP4)

AM_PF_DIM(AM_PF64_ENTRY, 64)
AM_PF_DIM(AM_PF64_ENTRY, 128)
AM_PF_DIM(AM_PF_ENTRY, 256)
