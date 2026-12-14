#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef FM_THREADS
#define FM_THREADS 256u
#endif
constant uint FM_WARPS = 8u;
constant uint FM_BQ = 64u;
constant uint FM_BK = 32u;
constant uint FM_PS_STRIDE = 36u;
constant float FM_LOG2E = 1.4426950408889634f;

enum FmFmt : uint {
    FM_F32 = 0u,
    FM_BF16 = 1u,
    FM_F16 = 2u,
};

template <uint FMT>
static inline half4 fm_load4_half(device const uchar *base, ulong off) {
    if constexpr (FMT == FM_F32) {
        return half4(clamp(*(device const float4 *)(base + (off << 2u)), -65504.0f, 65504.0f));
    } else if constexpr (FMT == FM_BF16) {
        ushort4 bits = *(device const ushort4 *)(base + (off << 1u));
        return half4(clamp(as_type<float4>(uint4(bits) << 16u), -65504.0f, 65504.0f));
    } else {
        return *(device const half4 *)(base + (off << 1u));
    }
}

template <uint FMT>
static inline half4 fm_load4_scaled(device const uchar *base, ulong off, float qscale) {
    if constexpr (FMT == FM_F32) {
        return half4(clamp(*(device const float4 *)(base + (off << 2u)) * qscale, -65504.0f, 65504.0f));
    } else if constexpr (FMT == FM_BF16) {
        ushort4 bits = *(device const ushort4 *)(base + (off << 1u));
        return half4(clamp(as_type<float4>(uint4(bits) << 16u) * qscale, -65504.0f, 65504.0f));
    } else {
        return half4(clamp(float4(*(device const half4 *)(base + (off << 1u))) * qscale, -65504.0f, 65504.0f));
    }
}

static inline ushort fm_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint lsb = (bits >> 16u) & 1u;
    return ((bits & 0x7FFFFFFFu) > 0x7F800000u)
        ? ushort((bits >> 16u) | 0x0040u)
        : ushort((bits + 0x7FFFu + lsb) >> 16u);
}

template <uint OFMT>
static inline void fm_store2(device uchar *base, ulong off, float v0, float v1) {
    if constexpr (OFMT == FM_F32) {
        *(device float2 *)(base + (off << 2u)) = float2(v0, v1);
    } else if constexpr (OFMT == FM_BF16) {
        *(device ushort2 *)(base + (off << 1u)) = ushort2(fm_to_bf16(v0), fm_to_bf16(v1));
    } else {
        *(device half2 *)(base + (off << 1u)) = half2(clamp(float2(v0, v1), -65504.0f, 65504.0f));
    }
}

// Whole-sequence half-MMA FlashAttention-2 with window and rectangular KV.
template <uint D, uint QFMT, uint KVFMT, uint OFMT>
static inline void fm_body(
    device const uchar *q_buf,
    device const uchar *k_buf,
    device const uchar *v_buf,
    device uchar *out_buf,
    float scale,
    uint queries,
    uint keys,
    uint past,
    uint heads,
    uint kv_heads,
    uint back,
    uint ahead,
    uint q_stride,
    uint q_col,
    uint k_stride,
    uint k_col,
    uint v_stride,
    uint v_col,
    uint3 tg,
    uint tid,
    threadgroup half *kv,
    threadgroup half *ps,
    threadgroup float *diag_s,
    threadgroup uint *from_s,
    threadgroup uint *to_s) {
    constexpr uint Q_SHIFT = (QFMT == FM_F32) ? 2u : 1u;
    constexpr uint KV_SHIFT = (KVFMT == FM_F32) ? 2u : 1u;
    constexpr uint O_SHIFT = (OFMT == FM_F32) ? 2u : 1u;
    constexpr uint STRIDE = D + 8u;
    constexpr uint DTILES = D / 8u;
    constexpr uint VECS = D / 4u;
    constexpr uint Q_VECS = FM_BQ * VECS;
    constexpr uint KV_VECS = FM_BK * VECS;
    constexpr uint KV_STEPS = (KV_VECS + FM_THREADS - 1u) / FM_THREADS;

    uint n_qblk = (queries + FM_BQ - 1u) / FM_BQ;
    uint head = tg.x / n_qblk;
    uint qb = tg.x - head * n_qblk;
    uint q0 = qb * FM_BQ;
    uint seq = tg.y;
    if (head >= heads || q0 >= queries) return;
    uint kvh = head / (heads / kv_heads);

    if (tid < FM_BQ) {
        uint r = q0 + tid;
        uint f = 0u, t = 0u;
        if (r < queries && keys > 0u) {
            uint p = past + r;
            f = (p > back) ? (p - back) : 0u;
            uint pc = min(p, keys - 1u);
            t = ((keys - 1u - pc) > ahead) ? (p + ahead + 1u) : keys;
            f = min(f, t);
        }
        from_s[tid] = f;
        to_s[tid] = t;
    }

    uint out_stride = heads * D;
    ulong q_seq = ulong(seq) * queries * q_stride;
    ulong k_seq = ulong(seq) * keys * k_stride;
    ulong v_seq = ulong(seq) * keys * v_stride;
    ulong o_seq = ulong(seq) * queries * out_stride;
    device const uchar *q_ptr = q_buf + ((q_seq + ulong(q_col) + ulong(head) * D) << Q_SHIFT);
    device const uchar *k_ptr = k_buf + ((k_seq + ulong(k_col) + ulong(kvh) * D) << KV_SHIFT);
    device const uchar *v_ptr = v_buf + ((v_seq + ulong(v_col) + ulong(kvh) * D) << KV_SHIFT);
    device uchar *out_ptr = out_buf + ((o_seq + ulong(head) * D) << O_SHIFT);

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint lc = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint my_row = simd * 8u + lr;
    float qscale = scale * FM_LOG2E;

    diag_s[tid] = 0.0f;
    diag_s[tid + FM_THREADS] = 0.0f;

    // Stage Q into kv before the K/V loop reuses it.
    for (uint idx = tid; idx < Q_VECS; idx += FM_THREADS) {
        uint r = idx / VECS;
        uint d = (idx - r * VECS) << 2u;
        half4 qh = half4(0.0h);
        if (q0 + r < queries) {
            qh = fm_load4_scaled<QFMT>(q_ptr, ulong(q0 + r) * q_stride + d, qscale);
        }
        *(threadgroup half4 *)(kv + r * STRIDE + d) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blk_from = keys, max_from = 0u, min_to = keys, blk_to = 0u;
    uint live_q = min(FM_BQ, queries - q0);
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
        if (q0 + my_row < queries) {
            ulong off = ulong(q0 + my_row) * out_stride;
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                fm_store2<OFMT>(out_ptr, off + j * 8u + lc, 0.0f, 0.0f);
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

    bool my_empty = from_s[my_row] >= to_s[my_row];
    threadgroup half *ks = kv;
    threadgroup half *vs = kv + FM_BK * STRIDE;
    threadgroup float *my_diag = diag_s + simd * 64u;
    float m_cur = -INFINITY, l_cur = 0.0f;
    simdgroup_float8x8 o[DTILES];
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = blk_from; k0 < blk_to; k0 += FM_BK) {
        #pragma unroll
        for (uint s = 0u; s < KV_STEPS; s++) {
            uint idx = tid + s * FM_THREADS;
            if (idx < KV_VECS) {
                uint kr = idx / VECS;
                uint d = (idx - kr * VECS) << 2u;
                uint kp = k0 + kr;
                half4 kh = half4(0.0h), vh = half4(0.0h);
                if (kp < blk_to) {
                    kh = fm_load4_half<KVFMT>(k_ptr, ulong(kp) * k_stride + d);
                    vh = fm_load4_half<KVFMT>(v_ptr, ulong(kp) * v_stride + d);
                }
                *(threadgroup half4 *)(ks + kr * STRIDE + d) = kh;
                *(threadgroup half4 *)(vs + kr * STRIDE + d) = vh;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[4];
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; k8++) {
            s[k8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint d = 0u; d < DTILES; d++) {
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; k8++) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, ks + (k8 * 8u) * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[k8], q_reg[d], kt, s[k8]);
            }
        }

        bool masked = k0 < max_from || k0 + FM_BK > min_to || my_empty;
        uint my_from = masked ? from_s[my_row] : 0u;
        uint my_to = masked ? to_s[my_row] : keys;
        float sc[8];
        float rmax = -INFINITY;
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; k8++) {
            float e0 = s[k8].thread_elements()[0];
            float e1 = s[k8].thread_elements()[1];
            if (masked) {
                uint c = k0 + lc + k8 * 8u;
                e0 = (c >= my_from && c < my_to) ? e0 : -INFINITY;
                e1 = (c + 1u >= my_from && c + 1u < my_to) ? e1 : -INFINITY;
            }
            sc[k8 * 2u] = e0;
            sc[k8 * 2u + 1u] = e1;
            rmax = max(rmax, max(e0, e1));
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float m_new = max(m_cur, rmax);
        float safe = (m_new == -INFINITY) ? 0.0f : m_new;
        float alpha = (m_cur == -INFINITY) ? 0.0f : exp2(m_cur - safe);
        float psum = 0.0f;
        threadgroup half *prow = ps + my_row * FM_PS_STRIDE + lc;
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; k8++) {
            float p0 = exp2(sc[k8 * 2u] - safe);
            float p1 = exp2(sc[k8 * 2u + 1u] - safe);
            psum += p0 + p1;
            *(threadgroup half2 *)(prow + k8 * 8u) = half2(p0, p1);
        }
        psum += simd_shuffle_xor(psum, 1u);
        psum += simd_shuffle_xor(psum, 8u);
        l_cur = l_cur * alpha + psum;
        m_cur = m_new;

        if (lc == 0u) my_diag[lr * 9u] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Diagonal matrix rescale keeps O tiles in matrix registers.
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
            simdgroup_load(pa[k8], ps + (simd * 8u) * FM_PS_STRIDE + k8 * 8u, FM_PS_STRIDE);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q0 + my_row < queries) {
        float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        ulong off = ulong(q0 + my_row) * out_stride;
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) {
            float o0 = o[j].thread_elements()[0] * inv;
            float o1 = o[j].thread_elements()[1] * inv;
            fm_store2<OFMT>(out_ptr, off + j * 8u + lc, o0, o1);
        }
    }
}

#define FM_SHARED(D)                                                                         \
    threadgroup half kv[2u * FM_BK * (D + 8u)];                                              \
    threadgroup half ps[FM_BQ * FM_PS_STRIDE];                                               \
    threadgroup float diag_s[FM_WARPS * 64u];                                                \
    threadgroup uint from_s[FM_BQ];                                                          \
    threadgroup uint to_s[FM_BQ];

#define FM_ARGS                                                                              \
    device const uchar *q [[buffer(0)]],                                                     \
    device const uchar *k_buf [[buffer(1)]],                                                 \
    device const uchar *v_buf [[buffer(2)]],                                                 \
    device uchar *out [[buffer(3)]],                                                         \
    constant float &scale [[buffer(4)]],                                                     \
    constant uint &queries [[buffer(5)]],                                                    \
    constant uint &keys [[buffer(6)]],                                                       \
    constant uint &past [[buffer(7)]],                                                       \
    constant uint &heads [[buffer(8)]],                                                      \
    constant uint &kv_heads [[buffer(9)]],                                                   \
    constant uint &back [[buffer(10)]],                                                      \
    constant uint &ahead [[buffer(11)]],                                                     \
    constant uint &q_stride [[buffer(12)]],                                                  \
    constant uint &q_col [[buffer(13)]],                                                     \
    constant uint &k_stride [[buffer(14)]],                                                  \
    constant uint &k_col [[buffer(15)]],                                                     \
    constant uint &v_stride [[buffer(16)]],                                                  \
    constant uint &v_col [[buffer(17)]],                                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define FM_DEF(NAME, D, QFMT, KVFMT, OFMT)                                                   \
    kernel void NAME(FM_ARGS) {                                                              \
        FM_SHARED(D)                                                                         \
        fm_body<D, QFMT, KVFMT, OFMT>(                                                       \
            q, k_buf, v_buf, out, scale, queries, keys, past, heads, kv_heads,               \
            back, ahead, q_stride, q_col, k_stride, k_col, v_stride, v_col,                  \
            tg, tid, kv, ps, diag_s, from_s, to_s);                                          \
    }

#define FM_WIDTH(D)                                                                          \
    FM_DEF(fm_##D##_f32_f32_f32, D##u, FM_F32, FM_F32, FM_F32)                               \
    FM_DEF(fm_##D##_f32_f32_bf16, D##u, FM_F32, FM_F32, FM_BF16)                             \
    FM_DEF(fm_##D##_f32_bf16_f32, D##u, FM_F32, FM_BF16, FM_F32)                             \
    FM_DEF(fm_##D##_f32_f16_f32, D##u, FM_F32, FM_F16, FM_F32)                               \
    FM_DEF(fm_##D##_bf16_bf16_bf16, D##u, FM_BF16, FM_BF16, FM_BF16)                         \
    FM_DEF(fm_##D##_bf16_bf16_f32, D##u, FM_BF16, FM_BF16, FM_F32)

FM_WIDTH(64)
FM_WIDTH(72)
FM_WIDTH(80)
FM_WIDTH(96)
FM_WIDTH(128)
