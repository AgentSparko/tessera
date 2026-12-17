#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef FM_THREADS
#define FM_THREADS 256u
#endif
constant uint FM_WARPS = 8u;
constant float FM_LOG2E = 1.4426950408889634f;

enum FmFmt : uint {
    FM_F32 = 0u,
    FM_BF16 = 1u,
    FM_F16 = 2u,
};

template <typename E, uint FMT>
static inline vec<E, 4> fm_load4(device const uchar *base, ulong off) {
    if constexpr (sizeof(E) == 4u) {
        return *(device const float4 *)(base + (off << 2u));
    } else if constexpr (FMT == FM_F32) {
        return half4(clamp(*(device const float4 *)(base + (off << 2u)), -65504.0f, 65504.0f));
    } else if constexpr (FMT == FM_BF16) {
        ushort4 bits = *(device const ushort4 *)(base + (off << 1u));
        return half4(clamp(as_type<float4>(uint4(bits) << 16u), -65504.0f, 65504.0f));
    } else {
        return *(device const half4 *)(base + (off << 1u));
    }
}

template <typename E, uint FMT>
static inline vec<E, 4> fm_load4_scaled(device const uchar *base, ulong off, float qscale) {
    if constexpr (sizeof(E) == 4u) {
        return *(device const float4 *)(base + (off << 2u)) * qscale;
    } else if constexpr (FMT == FM_F32) {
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

template <uint FMT>
static inline float fm_load1(device const uchar *base, ulong off) {
    if constexpr (FMT == FM_F32) {
        return *(device const float *)(base + (off << 2u));
    } else if constexpr (FMT == FM_BF16) {
        return as_type<float>(uint(*(device const ushort *)(base + (off << 1u))) << 16u);
    } else {
        return float(*(device const half *)(base + (off << 1u)));
    }
}

template <uint OFMT>
static inline void fm_store1(device uchar *base, ulong off, float v) {
    if constexpr (OFMT == FM_F32) {
        *(device float *)(base + (off << 2u)) = v;
    } else if constexpr (OFMT == FM_BF16) {
        *(device ushort *)(base + (off << 1u)) = fm_to_bf16(v);
    } else {
        *(device half *)(base + (off << 1u)) = half(clamp(v, -65504.0f, 65504.0f));
    }
}

static inline void fm_row_window(
    uint r, uint queries, uint keys, uint past, uint back, uint ahead,
    thread uint &f, thread uint &t) {
    f = 0u;
    t = 0u;
    if (r < queries && keys > 0u) {
        uint p = past + r;
        f = (p > back) ? (p - back) : 0u;
        uint pc = min(p, keys - 1u);
        t = ((keys - 1u - pc) > ahead) ? (p + ahead + 1u) : keys;
        f = min(f, t);
    }
}

// Exact online-softmax fallback for non-contiguous listed key indices.
template <uint D, uint BQ, uint QFMT, uint KVFMT, uint OFMT>
static inline void fm_listed_slow(
    device const uchar *q_ptr, device const uchar *k_ptr, device const uchar *v_ptr,
    device uchar *out_ptr, device const uint *ids_buf, float qscale,
    uint queries, uint keys, uint past, uint back, uint ahead, uint picks,
    uint q_stride, uint k_stride, uint v_stride, uint out_stride,
    uint seq, uint q0, uint tid) {
    constexpr uint PER_LANE = (D + 31u) / 32u;
    uint simd = tid >> 5u, lane = tid & 31u;
    uint live_q = min(BQ, queries - q0);
    for (uint r = simd; r < live_q; r += FM_WARPS) {
        uint row = q0 + r;
        uint w_from, w_to;
        fm_row_window(row, queries, keys, past, back, ahead, w_from, w_to);
        float qv[PER_LANE], ov[PER_LANE];
        ulong q_off = ulong(row) * q_stride;
        #pragma unroll
        for (uint i = 0u; i < PER_LANE; i++) {
            uint d = lane + i * 32u;
            qv[i] = (d < D) ? (fm_load1<QFMT>(q_ptr, q_off + d) * qscale) : 0.0f;
            ov[i] = 0.0f;
        }
        device const uint *row_ids = ids_buf + (ulong(seq) * queries + row) * picks;
        float m_cur = -INFINITY, l_cur = 0.0f;
        for (uint pi = 0u; pi < picks; pi++) {
            uint j = row_ids[pi];
            if (j < w_from || j >= w_to) continue;
            ulong k_off = ulong(j) * k_stride;
            float dot = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < PER_LANE; i++) {
                uint d = lane + i * 32u;
                if (d < D) dot += qv[i] * fm_load1<KVFMT>(k_ptr, k_off + d);
            }
            dot = simd_sum(dot);
            float m_new = max(m_cur, dot);
            float a = (m_cur == -INFINITY) ? 0.0f : exp2(m_cur - m_new);
            float w = exp2(dot - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            ulong v_off = ulong(j) * v_stride;
            #pragma unroll
            for (uint i = 0u; i < PER_LANE; i++) {
                uint d = lane + i * 32u;
                if (d < D) ov[i] = ov[i] * a + w * fm_load1<KVFMT>(v_ptr, v_off + d);
            }
        }
        float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        ulong o_off = ulong(row) * out_stride;
        #pragma unroll
        for (uint i = 0u; i < PER_LANE; i++) {
            uint d = lane + i * 32u;
            if (d < D) fm_store1<OFMT>(out_ptr, o_off + d, ov[i] * inv);
        }
    }
}

template <typename E, uint KVFMT, uint D, uint STRIDE>
static inline void fm_stage_rows(
    device const uchar *src,
    uint k_start,
    uint rows,
    uint blk_to,
    uint stride_dev,
    uint tid,
    threadgroup E *dst) {
    constexpr uint VECS = D / 4u;
    uint total = rows * VECS;
    for (uint idx = tid; idx < total; idx += FM_THREADS) {
        uint kr = idx / VECS;
        uint d = (idx - kr * VECS) << 2u;
        uint kp = k_start + kr;
        vec<E, 4> v = (kp < blk_to) ? fm_load4<E, KVFMT>(src, ulong(kp) * stride_dev + d) : vec<E, 4>(0);
        *(threadgroup vec<E, 4> *)(dst + kr * STRIDE + d) = v;
    }
}

template <uint DTILES, typename E, typename Ptr>
static inline void fm_qk_row(
    Ptr k_src,
    uint row_stride,
    uint d_base,
    thread simdgroup_matrix<E, 8, 8> (&q_reg)[DTILES],
    thread simdgroup_float8x8 &s_tile) {
    #pragma unroll
    for (uint d = 0u; d < DTILES; d++) {
        simdgroup_matrix<E, 8, 8> kt;
        simdgroup_load(kt, k_src + d_base + d * 8u, row_stride, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_tile, q_reg[d], kt, s_tile);
    }
}

template <uint DTILES, typename E, typename Ptr>
static inline void fm_pv_row(
    Ptr v_src,
    uint row_stride,
    uint d_base,
    simdgroup_matrix<E, 8, 8> pa_tile,
    thread simdgroup_float8x8 (&o)[DTILES]) {
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        simdgroup_matrix<E, 8, 8> vb;
        simdgroup_load(vb, v_src + d_base + j * 8u, row_stride);
        simdgroup_multiply_accumulate(o[j], pa_tile, vb, o[j]);
    }
}

// Whole-sequence MMA FlashAttention-2 with window and rectangular KV.
template <uint D, uint BQ, uint BK, uint D_WARPS, uint KV_ROWS, bool DOUBLE_KV, typename E, uint QFMT, uint KVFMT, uint OFMT>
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
    device const uint *ids_buf,
    uint picks,
    uint3 tg,
    uint tid,
    threadgroup E *kv,
    threadgroup E *ps,
    threadgroup float *diag_s,
    threadgroup uint *rescale_s,
    threadgroup uint *from_s,
    threadgroup uint *to_s) {
    constexpr uint Q_SHIFT = (QFMT == FM_F32) ? 2u : 1u;
    constexpr uint KV_SHIFT = (KVFMT == FM_F32) ? 2u : 1u;
    constexpr uint O_SHIFT = (OFMT == FM_F32) ? 2u : 1u;
    constexpr uint Q_WARPS = FM_WARPS / D_WARPS;
    constexpr uint LOCAL_D = D / D_WARPS;
    constexpr uint DTILES = LOCAL_D / 8u;
    constexpr uint KTILES = BK / 8u;
    constexpr uint STRIDE = D + ((sizeof(E) == 2u) ? 8u : 4u);
    constexpr uint PS_STRIDE = BK + 4u;
    constexpr uint VECS = D / 4u;
    constexpr bool DIRECT_KV = (sizeof(E) == 4u) && (KVFMT == FM_F32);
    threadgroup float *ss = (threadgroup float *)kv;

    uint n_qblk = (queries + BQ - 1u) / BQ;
    uint head = tg.x / n_qblk;
    uint qb = tg.x - head * n_qblk;
    uint q0 = qb * BQ;
    uint seq = tg.y;
    if (head >= heads || q0 >= queries) return;
    uint kvh = head / (heads / kv_heads);

    uint out_stride = heads * D;
    ulong q_seq = ulong(seq) * queries * q_stride;
    ulong k_seq = ulong(seq) * keys * k_stride;
    ulong v_seq = ulong(seq) * keys * v_stride;
    ulong o_seq = ulong(seq) * queries * out_stride;
    device const uchar *q_ptr = q_buf + ((q_seq + ulong(q_col) + ulong(head) * D) << Q_SHIFT);
    device const uchar *k_ptr = k_buf + ((k_seq + ulong(k_col) + ulong(kvh) * D) << KV_SHIFT);
    device const uchar *v_ptr = v_buf + ((v_seq + ulong(v_col) + ulong(kvh) * D) << KV_SHIFT);
    device uchar *out_ptr = out_buf + ((o_seq + ulong(head) * D) << O_SHIFT);
    float qscale = scale * FM_LOG2E;

    if (picks > 0u) {
        if (tid == 0u) rescale_s[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < BQ) {
        uint r = q0 + tid;
        uint f, t;
        fm_row_window(r, queries, keys, past, back, ahead, f, t);
        if (picks > 0u && f < t) {
            device const uint *row_ids = ids_buf + (ulong(seq) * queries + r) * picks;
            uint lo = 0u, hi = 0u, cnt = 0u;
            bool ok = true;
            for (uint i = 0u; i < picks; i++) {
                uint j = row_ids[i];
                if (j >= f && j < t) {
                    if (cnt == 0u) {
                        lo = j;
                        hi = j + 1u;
                    } else if (j == hi) {
                        hi += 1u;
                    } else {
                        ok = false;
                        break;
                    }
                    cnt += 1u;
                }
            }
            if (!ok) {
                rescale_s[0] = 1u;
            } else if (cnt == 0u) {
                f = 0u;
                t = 0u;
            } else {
                f = lo;
                t = hi;
            }
        }
        from_s[tid] = f;
        to_s[tid] = t;
    }
    if (picks > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale_s[0] != 0u) {
            fm_listed_slow<D, BQ, QFMT, KVFMT, OFMT>(
                q_ptr, k_ptr, v_ptr, out_ptr, ids_buf, qscale,
                queries, keys, past, back, ahead, picks,
                q_stride, k_stride, v_stride, out_stride, seq, q0, tid);
            return;
        }
    }

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint qg = simd / D_WARPS;
    uint dg = simd - qg * D_WARPS;
    uint d_base = dg * LOCAL_D;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint lc = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint my_row = qg * 8u + lr;

    for (uint i = tid; i < Q_WARPS * 64u; i += FM_THREADS) diag_s[i] = 0.0f;

    // Stage Q in chunks that fit `kv`.
    simdgroup_matrix<E, 8, 8> q_reg[DTILES];
    constexpr uint Q_CHUNK = DOUBLE_KV ? (2u * BK) : KV_ROWS;
    for (uint r0 = 0u; r0 < BQ; r0 += Q_CHUNK) {
        uint chunk = min(Q_CHUNK, BQ - r0);
        uint total = chunk * VECS;
        for (uint idx = tid; idx < total; idx += FM_THREADS) {
            uint r = idx / VECS;
            uint d = (idx - r * VECS) << 2u;
            vec<E, 4> qv = (q0 + r0 + r < queries)
                ? fm_load4_scaled<E, QFMT>(q_ptr, ulong(q0 + r0 + r) * q_stride + d, qscale)
                : vec<E, 4>(0);
            *(threadgroup vec<E, 4> *)(kv + r * STRIDE + d) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qg * 8u >= r0 && qg * 8u < r0 + chunk) {
            #pragma unroll
            for (uint d = 0u; d < DTILES; d++) {
                simdgroup_load(q_reg[d], kv + (qg * 8u - r0) * STRIDE + d_base + d * 8u, STRIDE);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint blk_from = keys, max_from = 0u, min_to = keys, blk_to = 0u;
    uint live_q = min(BQ, queries - q0);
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
            ulong off = ulong(q0 + my_row) * out_stride + d_base;
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                fm_store2<OFMT>(out_ptr, off + j * 8u + lc, 0.0f, 0.0f);
            }
        }
        return;
    }

    bool my_empty = from_s[my_row] >= to_s[my_row];
    threadgroup E *ks = kv;
    threadgroup E *vs = kv + (DOUBLE_KV ? (BK * STRIDE) : 0u);
    threadgroup float *my_diag = diag_s + qg * 64u;
    float m_cur = -INFINITY, l_cur = 0.0f;
    simdgroup_float8x8 o[DTILES];
    #pragma unroll
    for (uint j = 0u; j < DTILES; j++) {
        o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = blk_from; k0 < blk_to; k0 += BK) {
        simdgroup_float8x8 s[KTILES];
        #pragma unroll
        for (uint k8 = 0u; k8 < KTILES; k8++) {
            s[k8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        if constexpr (DIRECT_KV) {
            device const E *kd = (device const E *)k_ptr;
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                uint kr0 = k0 + k8 * 8u;
                if (kr0 + 8u <= blk_to) {
                    fm_qk_row<DTILES>(kd + ulong(kr0) * k_stride, k_stride, d_base, q_reg, s[k8]);
                } else if (kr0 < blk_to) {
                    fm_stage_rows<E, KVFMT, D, STRIDE>(k_ptr, kr0, 8u, blk_to, k_stride, tid, ks);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    fm_qk_row<DTILES>(ks, STRIDE, d_base, q_reg, s[k8]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if constexpr (DOUBLE_KV) {
            constexpr uint KV_VECS = BK * VECS;
            constexpr uint KV_STEPS = (KV_VECS + FM_THREADS - 1u) / FM_THREADS;
            #pragma unroll
            for (uint st = 0u; st < KV_STEPS; st++) {
                uint idx = tid + st * FM_THREADS;
                if (idx < KV_VECS) {
                    uint kr = idx / VECS;
                    uint d = (idx - kr * VECS) << 2u;
                    uint kp = k0 + kr;
                    vec<E, 4> kh = vec<E, 4>(0), vh = vec<E, 4>(0);
                    if (kp < blk_to) {
                        kh = fm_load4<E, KVFMT>(k_ptr, ulong(kp) * k_stride + d);
                        vh = fm_load4<E, KVFMT>(v_ptr, ulong(kp) * v_stride + d);
                    }
                    *(threadgroup vec<E, 4> *)(ks + kr * STRIDE + d) = kh;
                    *(threadgroup vec<E, 4> *)(vs + kr * STRIDE + d) = vh;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                fm_qk_row<DTILES>(ks + (k8 * 8u) * STRIDE, STRIDE, d_base, q_reg, s[k8]);
            }
        } else {
            constexpr uint K_CHUNKS = BK / KV_ROWS;
            constexpr uint SUB_TILES = KV_ROWS / 8u;
            #pragma unroll
            for (uint kc = 0u; kc < K_CHUNKS; kc++) {
                uint ko = kc * KV_ROWS;
                if (k0 + ko < blk_to) {
                    fm_stage_rows<E, KVFMT, D, STRIDE>(k_ptr, k0 + ko, KV_ROWS, blk_to, k_stride, tid, ks);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint sub = 0u; sub < SUB_TILES; sub++) {
                        fm_qk_row<DTILES>(
                            ks + (sub * 8u) * STRIDE, STRIDE, d_base, q_reg, s[kc * SUB_TILES + sub]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if constexpr (D_WARPS > 1u) {
            if (dg > 0u) {
                threadgroup float *srow = ss + ((dg - 1u) * BQ + my_row) * PS_STRIDE + lc;
                #pragma unroll
                for (uint k8 = 0u; k8 < KTILES; k8++) {
                    *(threadgroup float2 *)(srow + k8 * 8u) =
                        float2(s[k8].thread_elements()[0], s[k8].thread_elements()[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float alpha = 1.0f;
        if (dg == 0u) {
            bool masked = k0 < max_from || k0 + BK > min_to || my_empty;
            uint my_from = masked ? from_s[my_row] : 0u;
            uint my_to = masked ? to_s[my_row] : keys;
            float sc[2u * KTILES];
            float rmax = -INFINITY;
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                float e0 = s[k8].thread_elements()[0];
                float e1 = s[k8].thread_elements()[1];
                if constexpr (D_WARPS > 1u) {
                    #pragma unroll
                    for (uint dw = 1u; dw < D_WARPS; dw++) {
                        float2 part = *(threadgroup float2 *)(
                            ss + ((dw - 1u) * BQ + my_row) * PS_STRIDE + lc + k8 * 8u);
                        e0 += part.x;
                        e1 += part.y;
                    }
                }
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
            alpha = (m_cur == -INFINITY) ? 0.0f : exp2(m_cur - safe);
            float psum = 0.0f;
            threadgroup E *prow = ps + my_row * PS_STRIDE + lc;
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                float p0 = exp2(sc[k8 * 2u] - safe);
                float p1 = exp2(sc[k8 * 2u + 1u] - safe);
                psum += p0 + p1;
                *(threadgroup vec<E, 2> *)(prow + k8 * 8u) = vec<E, 2>(E(p0), E(p1));
            }
            psum += simd_shuffle_xor(psum, 1u);
            psum += simd_shuffle_xor(psum, 8u);
            l_cur = l_cur * alpha + psum;
            m_cur = m_new;

            if (lc == 0u) my_diag[lr * 9u] = alpha;
            if constexpr (D_WARPS > 1u) {
                bool need = simd_any(alpha != 1.0f);
                if (lane == 0u) rescale_s[qg] = need ? 1u : 0u;
            }
        }
        if constexpr (D_WARPS > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Diagonal matrix rescale keeps O tiles in matrix registers.
        bool do_rescale = (k0 > blk_from)
            && ((D_WARPS > 1u) ? (rescale_s[qg] != 0u) : simd_any(alpha != 1.0f));
        if (do_rescale) {
            simdgroup_float8x8 da;
            simdgroup_load(da, my_diag, 8u);
            #pragma unroll
            for (uint j = 0u; j < DTILES; j++) {
                simdgroup_multiply(o[j], da, o[j]);
            }
        }

        if constexpr (DIRECT_KV) {
            device const E *vd = (device const E *)v_ptr;
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                uint kr0 = k0 + k8 * 8u;
                simdgroup_matrix<E, 8, 8> pa_tile;
                simdgroup_load(pa_tile, ps + (qg * 8u) * PS_STRIDE + k8 * 8u, PS_STRIDE);
                if (kr0 + 8u <= blk_to) {
                    fm_pv_row<DTILES>(vd + ulong(kr0) * v_stride, v_stride, d_base, pa_tile, o);
                } else if (kr0 < blk_to) {
                    fm_stage_rows<E, KVFMT, D, STRIDE>(v_ptr, kr0, 8u, blk_to, v_stride, tid, vs);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    fm_pv_row<DTILES>(vs, STRIDE, d_base, pa_tile, o);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if constexpr (DOUBLE_KV) {
            #pragma unroll
            for (uint k8 = 0u; k8 < KTILES; k8++) {
                simdgroup_matrix<E, 8, 8> pa_tile;
                simdgroup_load(pa_tile, ps + (qg * 8u) * PS_STRIDE + k8 * 8u, PS_STRIDE);
                fm_pv_row<DTILES>(vs + (k8 * 8u) * STRIDE, STRIDE, d_base, pa_tile, o);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            constexpr uint K_CHUNKS = BK / KV_ROWS;
            constexpr uint SUB_TILES = KV_ROWS / 8u;
            #pragma unroll
            for (uint kc = 0u; kc < K_CHUNKS; kc++) {
                uint ko = kc * KV_ROWS;
                if (k0 + ko < blk_to) {
                    fm_stage_rows<E, KVFMT, D, STRIDE>(v_ptr, k0 + ko, KV_ROWS, blk_to, v_stride, tid, vs);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint sub = 0u; sub < SUB_TILES; sub++) {
                        simdgroup_matrix<E, 8, 8> pa_tile;
                        simdgroup_load(
                            pa_tile, ps + (qg * 8u) * PS_STRIDE + (kc * SUB_TILES + sub) * 8u, PS_STRIDE);
                        fm_pv_row<DTILES>(vs + (sub * 8u) * STRIDE, STRIDE, d_base, pa_tile, o);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    float inv = 0.0f;
    if constexpr (D_WARPS > 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *inv_s = (threadgroup float *)from_s;
        if (dg == 0u && lc == 0u) inv_s[my_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = inv_s[my_row];
    } else {
        inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }

    if (q0 + my_row < queries) {
        ulong off = ulong(q0 + my_row) * out_stride + d_base;
        #pragma unroll
        for (uint j = 0u; j < DTILES; j++) {
            float o0 = o[j].thread_elements()[0] * inv;
            float o1 = o[j].thread_elements()[1] * inv;
            fm_store2<OFMT>(out_ptr, off + j * 8u + lc, o0, o1);
        }
    }
}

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
    device const uint *ids_buf [[buffer(18)]],                                               \
    constant uint &picks [[buffer(19)]],                                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define FM_DEF(NAME, D, BQ, BK, DW, KVR, DBL, E, QFMT, KVFMT, OFMT)                         \
    kernel void NAME(FM_ARGS) {                                                              \
        constexpr uint STRIDE = (D) + ((sizeof(E) == 2u) ? 8u : 4u);                         \
        constexpr uint PS_S = (BK) + 4u;                                                     \
        constexpr uint QW = FM_WARPS / (DW);                                                 \
        threadgroup E kv[((DBL) ? (2u * (BK)) : (KVR)) * STRIDE];                            \
        threadgroup E ps[(BQ) * PS_S];                                                       \
        threadgroup float diag_s[QW * 64u];                                                  \
        threadgroup uint rescale_s[QW];                                                      \
        threadgroup uint from_s[BQ];                                                         \
        threadgroup uint to_s[BQ];                                                           \
        fm_body<D, BQ, BK, DW, KVR, DBL, E, QFMT, KVFMT, OFMT>(                              \
            q, k_buf, v_buf, out, scale, queries, keys, past, heads, kv_heads,               \
            back, ahead, q_stride, q_col, k_stride, k_col, v_stride, v_col,                  \
            ids_buf, picks, tg, tid, kv, ps, diag_s, rescale_s, from_s, to_s);               \
    }

#define FM_HALF_SET(D, BQ, BK, DW, KVR, DBL)                                                 \
    FM_DEF(fm_##D##_f32_f32_f32, D##u, BQ, BK, DW, KVR, DBL, half, FM_F32, FM_F32, FM_F32)  \
    FM_DEF(fm_##D##_f32_f32_bf16, D##u, BQ, BK, DW, KVR, DBL, half, FM_F32, FM_F32, FM_BF16)\
    FM_DEF(fm_##D##_f32_bf16_f32, D##u, BQ, BK, DW, KVR, DBL, half, FM_F32, FM_BF16, FM_F32)\
    FM_DEF(fm_##D##_f32_f16_f32, D##u, BQ, BK, DW, KVR, DBL, half, FM_F32, FM_F16, FM_F32)  \
    FM_DEF(fm_##D##_bf16_bf16_bf16, D##u, BQ, BK, DW, KVR, DBL, half, FM_BF16, FM_BF16, FM_BF16)\
    FM_DEF(fm_##D##_bf16_bf16_f32, D##u, BQ, BK, DW, KVR, DBL, half, FM_BF16, FM_BF16, FM_F32)

#define FM_EXACT_ONE(D, BQ, DW)                                                              \
    FM_DEF(fm_##D##_f32_exact, D##u, BQ, 32u, DW, 8u, false, float, FM_F32, FM_F32, FM_F32)

#define FM_NARROW(D)                                                                         \
    FM_HALF_SET(D, 64u, 32u, 1u, 32u, true)                                                  \
    FM_EXACT_ONE(D, 64u, 1u)

FM_NARROW(64)
FM_NARROW(72)
FM_NARROW(80)
FM_NARROW(96)
FM_NARROW(128)
FM_HALF_SET(256, 32u, 32u, 2u, 16u, false)
FM_EXACT_ONE(256, 32u, 2u)
FM_HALF_SET(512, 16u, 16u, 4u, 8u, false)
FM_EXACT_ONE(512, 16u, 4u)
