#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint PM_THREADS = 256u;
constant uint PM_WARPS = 8u;
constant uint PM_BQ = 64u;
constant uint PM_BK = 32u;
constant uint PM_PS_STRIDE = 36u;
constant float PM_LOG2E = 1.4426950408889634f;

enum PmFmt : uint {
    PM_F32 = 0u,
    PM_BF16 = 1u,
    PM_F16 = 2u,
};

template <uint FMT>
static inline half4 pm_load4_half(device const uchar *base, ulong off) {
    if constexpr (FMT == PM_F32) {
        return half4(*(device const float4 *)(base + (off << 2u)));
    } else if constexpr (FMT == PM_BF16) {
        ushort4 bits = *(device const ushort4 *)(base + (off << 1u));
        return half4(as_type<float4>(uint4(bits) << 16u));
    } else {
        return *(device const half4 *)(base + (off << 1u));
    }
}

// Stages one K/V tile block into threadgroup memory.
template <uint D, uint FMT, uint STRIDE>
static inline void pm_stage_kv(
    device const uchar *k_ptr,
    device const uchar *v_ptr,
    uint k0,
    uint blk_to,
    uint k_stride,
    uint v_stride,
    uint tid,
    threadgroup half *ks,
    threadgroup half *vs) {
    constexpr uint VECS = D / 4u;
    constexpr uint KV_VECS = PM_BK * VECS;
    constexpr uint KV_STEPS = (KV_VECS + PM_THREADS - 1u) / PM_THREADS;
    #pragma unroll
    for (uint s = 0u; s < KV_STEPS; s++) {
        uint idx = tid + s * PM_THREADS;
        if (idx < KV_VECS) {
            uint kr = idx / VECS;
            uint d = (idx - kr * VECS) << 2u;
            uint kp = k0 + kr;
            bool ok = kp < blk_to;
            *(threadgroup half4 *)(ks + kr * STRIDE + d) =
                ok ? pm_load4_half<FMT>(k_ptr, ulong(kp) * k_stride + d) : half4(0.0h);
            *(threadgroup half4 *)(vs + kr * STRIDE + d) =
                ok ? pm_load4_half<FMT>(v_ptr, ulong(kp) * v_stride + d) : half4(0.0h);
        }
    }
}

// Rescales output tiles and accumulates one V block.
template <uint DTILES, uint STRIDE>
static inline void pm_rescale_accum(
    thread simdgroup_float8x8 *o,
    float alpha,
    threadgroup const float *my_diag,
    threadgroup const half *ps_row,
    threadgroup const half *vs) {
    if (simd_any(alpha != 1.0f)) {
        simdgroup_float8x8 da;
        simdgroup_load(da, my_diag, 8u);
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) {
            simdgroup_multiply(o[j], da, o[j]);
        }
    }
    simdgroup_half8x8 pa[4];
    #pragma unroll
    for (uint k8 = 0u; k8 < 4u; k8++) {
        simdgroup_load(pa[k8], ps_row + k8 * 8u, PM_PS_STRIDE);
    }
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

// Half-MMA FlashAttention-2 over packed variable-length sequences.
template <uint D, uint FMT, bool CAUSAL>
static inline void pm_body(
    device const float *q,
    device const uchar *k_buf,
    device const uchar *v_buf,
    device const uint *bounds,
    device float *out,
    float scale,
    uint rows,
    uint heads,
    uint kv_heads,
    uint q_stride,
    uint q_col,
    uint k_stride,
    uint k_col,
    uint v_stride,
    uint v_col,
    uint tg_x,
    uint tid,
    threadgroup half *kv,
    threadgroup half *ps,
    threadgroup float *diag_s,
    threadgroup uint *from_s,
    threadgroup uint *to_s) {
    constexpr uint STRIDE = D + 8u;
    constexpr uint DTILES = D / 8u;
    constexpr uint VECS = D / 4u;
    constexpr uint Q_VECS = PM_BQ * VECS;
    constexpr uint KV_SHIFT = (FMT == PM_F32) ? 2u : 1u;

    // Keep Q blocks inner to share K/V in cache.
    uint n_qblk = (rows + PM_BQ - 1u) / PM_BQ;
    uint head = tg_x / n_qblk;
    uint qb = tg_x - head * n_qblk;
    uint q0 = qb * PM_BQ;
    if (head >= heads || q0 >= rows) return;
    uint kvh = head / (heads / kv_heads);

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint lc = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint my_row = simd * 8u + lr;
    float qscale = scale * PM_LOG2E;

    diag_s[tid] = 0.0f;
    diag_s[tid + PM_THREADS] = 0.0f;
    if (tid < PM_BQ) {
        uint r = q0 + tid;
        uint f = 0u, t = 0u;
        if (r < rows) {
            f = bounds[ulong(r) * 2u];
            uint end = bounds[ulong(r) * 2u + 1u];
            t = (CAUSAL && r + 1u < end) ? (r + 1u) : end;
            t = min(t, rows);
            f = min(f, t);
        }
        from_s[tid] = f;
        to_s[tid] = t;
    }

    // Stage Q into kv before the K/V loop reuses it.
    device const float *q_ptr = q + ulong(q_col) + ulong(head) * D;
    for (uint idx = tid; idx < Q_VECS; idx += PM_THREADS) {
        uint r = idx / VECS;
        uint d = (idx - r * VECS) << 2u;
        half4 qh = half4(0.0h);
        if (q0 + r < rows) {
            qh = half4(*(device const float4 *)(q_ptr + ulong(q0 + r) * q_stride + d) * qscale);
        }
        *(threadgroup half4 *)(kv + r * STRIDE + d) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blk_from = rows, max_from = 0u, min_to = rows, blk_to = 0u;
    uint live_q = min(PM_BQ, rows - q0);
    for (uint r = 0u; r < live_q; r++) {
        uint f = from_s[r], t = to_s[r];
        if (f < t) {
            blk_from = min(blk_from, f);
            max_from = max(max_from, f);
            min_to = min(min_to, t);
            blk_to = max(blk_to, t);
        }
    }
    if (blk_from >= blk_to) {
        if (q0 + my_row < rows) {
            device float *row_out = out + (ulong(q0 + my_row) * heads + head) * D;
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                *(device float2 *)(row_out + j * 8u + lc) = float2(0.0f);
            }
        }
        return;
    }

    simdgroup_half8x8 q_reg[DTILES];
    #pragma unroll
    for (uint d = 0u; d < DTILES; d++) {
        simdgroup_load(q_reg[d], kv + (simd * 8u) * STRIDE + d * 8u, STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool uniform = !CAUSAL && (blk_from == max_from) && (min_to == blk_to)
        && (from_s[my_row] < to_s[my_row]);
    device const uchar *k_ptr = k_buf + ((ulong(k_col) + ulong(kvh) * D) << KV_SHIFT);
    device const uchar *v_ptr = v_buf + ((ulong(v_col) + ulong(kvh) * D) << KV_SHIFT);

    threadgroup half *ks = kv;
    threadgroup half *vs = kv + PM_BK * STRIDE;
    threadgroup float *my_diag = diag_s + simd * 64u;
    float m_cur = -INFINITY, l_cur = 0.0f;
    simdgroup_float8x8 o[DTILES];
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = blk_from; k0 < blk_to; k0 += PM_BK) {
        pm_stage_kv<D, FMT, STRIDE>(k_ptr, v_ptr, k0, blk_to, k_stride, v_stride, tid, ks, vs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        float v00 = s0.thread_elements()[0], v01 = s0.thread_elements()[1];
        float v10 = s1.thread_elements()[0], v11 = s1.thread_elements()[1];
        float v20 = s2.thread_elements()[0], v21 = s2.thread_elements()[1];
        float v30 = s3.thread_elements()[0], v31 = s3.thread_elements()[1];
        if (!uniform || k0 + PM_BK > blk_to) {
            uint my_from = from_s[my_row];
            uint my_to = to_s[my_row];
            uint c0 = k0 + lc;
            v00 = (c0 + 0u >= my_from && c0 + 0u < my_to) ? v00 : -INFINITY;
            v01 = (c0 + 1u >= my_from && c0 + 1u < my_to) ? v01 : -INFINITY;
            v10 = (c0 + 8u >= my_from && c0 + 8u < my_to) ? v10 : -INFINITY;
            v11 = (c0 + 9u >= my_from && c0 + 9u < my_to) ? v11 : -INFINITY;
            v20 = (c0 + 16u >= my_from && c0 + 16u < my_to) ? v20 : -INFINITY;
            v21 = (c0 + 17u >= my_from && c0 + 17u < my_to) ? v21 : -INFINITY;
            v30 = (c0 + 24u >= my_from && c0 + 24u < my_to) ? v30 : -INFINITY;
            v31 = (c0 + 25u >= my_from && c0 + 25u < my_to) ? v31 : -INFINITY;
        }
        float rmax = max(max(max(v00, v01), max(v10, v11)), max(max(v20, v21), max(v30, v31)));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float m_new = max(m_cur, rmax);
        float safe = (m_new == -INFINITY) ? 0.0f : m_new;
        float alpha = (m_cur == -INFINITY) ? 0.0f : exp2(m_cur - safe);
        float p00 = exp2(v00 - safe), p01 = exp2(v01 - safe);
        float p10 = exp2(v10 - safe), p11 = exp2(v11 - safe);
        float p20 = exp2(v20 - safe), p21 = exp2(v21 - safe);
        float p30 = exp2(v30 - safe), p31 = exp2(v31 - safe);
        float psum = ((p00 + p01) + (p10 + p11)) + ((p20 + p21) + (p30 + p31));
        psum += simd_shuffle_xor(psum, 1u);
        psum += simd_shuffle_xor(psum, 8u);
        l_cur = l_cur * alpha + psum;
        m_cur = m_new;

        if (lc == 0u) my_diag[lr * 9u] = alpha;
        threadgroup half *prow = ps + my_row * PM_PS_STRIDE + lc;
        *(threadgroup half2 *)(prow + 0u) = half2(p00, p01);
        *(threadgroup half2 *)(prow + 8u) = half2(p10, p11);
        *(threadgroup half2 *)(prow + 16u) = half2(p20, p21);
        *(threadgroup half2 *)(prow + 24u) = half2(p30, p31);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        pm_rescale_accum<DTILES, STRIDE>(o, alpha, my_diag, ps + (simd * 8u) * PM_PS_STRIDE, vs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q0 + my_row < rows) {
        float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        device float *row_out = out + (ulong(q0 + my_row) * heads + head) * D;
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) {
            float o0 = o[j].thread_elements()[0] * inv;
            float o1 = o[j].thread_elements()[1] * inv;
            *(device float2 *)(row_out + j * 8u + lc) = float2(o0, o1);
        }
    }
}

#define PM_ARGS                                                                              \
    device const float *q [[buffer(0)]],                                                     \
    device const uchar *k_buf [[buffer(1)]],                                                 \
    device const uchar *v_buf [[buffer(2)]],                                                 \
    device const uint *bounds [[buffer(3)]],                                                 \
    device float *out [[buffer(4)]],                                                         \
    constant float &scale [[buffer(5)]],                                                     \
    constant uint &rows [[buffer(6)]],                                                       \
    constant uint &heads [[buffer(7)]],                                                      \
    constant uint &kv_heads [[buffer(8)]],                                                   \
    constant uint &q_stride [[buffer(9)]],                                                   \
    constant uint &q_col [[buffer(10)]],                                                     \
    constant uint &k_stride [[buffer(11)]],                                                  \
    constant uint &k_col [[buffer(12)]],                                                     \
    constant uint &v_stride [[buffer(13)]],                                                  \
    constant uint &v_col [[buffer(14)]],                                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define PM_DEF(NAME, D, FMT, CAUSAL)                                                         \
    kernel void NAME(PM_ARGS) {                                                              \
        threadgroup half kv[2u * PM_BK * (D + 8u)];                                          \
        threadgroup half ps[PM_BQ * PM_PS_STRIDE];                                           \
        threadgroup float diag_s[PM_WARPS * 64u];                                            \
        threadgroup uint from_s[PM_BQ];                                                      \
        threadgroup uint to_s[PM_BQ];                                                        \
        pm_body<D, FMT, CAUSAL>(                                                             \
            q, k_buf, v_buf, bounds, out, scale, rows, heads, kv_heads,                      \
            q_stride, q_col, k_stride, k_col, v_stride, v_col, tg.x, tid,                    \
            kv, ps, diag_s, from_s, to_s);                                                   \
    }

#define PM_WIDTH(D)                                                                          \
    PM_DEF(pm_full_##D##_f32, D##u, PM_F32, false)                                           \
    PM_DEF(pm_full_##D##_bf16, D##u, PM_BF16, false)                                         \
    PM_DEF(pm_full_##D##_f16, D##u, PM_F16, false)                                           \
    PM_DEF(pm_causal_##D##_f32, D##u, PM_F32, true)                                          \
    PM_DEF(pm_causal_##D##_bf16, D##u, PM_BF16, true)                                        \
    PM_DEF(pm_causal_##D##_f16, D##u, PM_F16, true)

PM_WIDTH(64)
PM_WIDTH(72)
PM_WIDTH(80)
PM_WIDTH(96)
PM_WIDTH(128)
