// Loads 8 bfloats in one 128-bit read as two float4s.
static inline void lm_load8(device const bfloat *p, thread float4 &w0, thread float4 &w1) {
    ulong2 raw = *(device const ulong2 *)p;
    w0 = float4(as_type<bfloat4>(raw.x));
    w1 = float4(as_type<bfloat4>(raw.y));
}

// Dot product of 16 contiguous bfloats against four float4s.
static inline float lm_dot16(
    float4 x0, float4 x1, float4 x2, float4 x3, device const bfloat *p) {
    ulong2 ra = *(device const ulong2 *)p;
    ulong2 rb = *(device const ulong2 *)(p + 8u);
    return dot(x0, float4(as_type<bfloat4>(ra.x))) + dot(x1, float4(as_type<bfloat4>(ra.y)))
        + dot(x2, float4(as_type<bfloat4>(rb.x))) + dot(x3, float4(as_type<bfloat4>(rb.y)));
}

// Applies optional post-op and writes one output element.
template <bool HAS_OTHER>
static inline void lm_store(
    device const float *other, device float *out,
    ulong idx, float v, uint post, float s0, float s1) {
    float ov = 0.0f;
    if constexpr (HAS_OTHER) {
        if (ml_has_other(post)) ov = other[idx];
    }
    out[idx] = (post == 0u) ? v : ml_post(v, post, s0, s1, ov);
}

// Single-row wide-N BF16 GEMV (C=1|2|4 cols/SIMD), 16 bfloats/lane.
template <uint C>
static inline void lm_m1_body(
    device const float *x, device const bfloat *w, device const float *other,
    device float *out, uint n, uint k, uint post, float s0, float s1,
    uint tg, uint tid, uint tgsz) {
    uint sg = tid >> 5u, lane = tid & 31u, n_sg = tgsz >> 5u;
    uint col0 = (tg * n_sg + sg) * C;
    if (col0 >= n) return;
    device const bfloat *w0 = w + ulong(col0) * k;
    device const bfloat *w1 = w + ulong(min(col0 + 1u, n - 1u)) * k;
    device const bfloat *w2 = w + ulong(min(col0 + 2u, n - 1u)) * k;
    device const bfloat *w3 = w + ulong(min(col0 + 3u, n - 1u)) * k;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint i = lane * 16u;
    for (; i + 8u < k; i += 512u) {
        float4 x0 = *(device const float4 *)(x + i);
        float4 x1 = *(device const float4 *)(x + i + 4u);
        float4 x2 = *(device const float4 *)(x + i + 8u);
        float4 x3 = *(device const float4 *)(x + i + 12u);
        a0 += lm_dot16(x0, x1, x2, x3, w0 + i);
        if constexpr (C >= 2u) {
            a1 += lm_dot16(x0, x1, x2, x3, w1 + i);
        }
        if constexpr (C >= 4u) {
            a2 += lm_dot16(x0, x1, x2, x3, w2 + i);
            a3 += lm_dot16(x0, x1, x2, x3, w3 + i);
        }
    }
    if (i < k) {
        float4 x0 = *(device const float4 *)(x + i);
        float4 x1 = *(device const float4 *)(x + i + 4u);
        float4 p0, p1;
        lm_load8(w0 + i, p0, p1);
        a0 += dot(x0, p0) + dot(x1, p1);
        if constexpr (C >= 2u) {
            lm_load8(w1 + i, p0, p1);
            a1 += dot(x0, p0) + dot(x1, p1);
        }
        if constexpr (C >= 4u) {
            lm_load8(w2 + i, p0, p1);
            a2 += dot(x0, p0) + dot(x1, p1);
            lm_load8(w3 + i, p0, p1);
            a3 += dot(x0, p0) + dot(x1, p1);
        }
    }
    float v0 = simd_sum(a0);
    if (lane == 0u) lm_store<true>(other, out, ulong(col0), v0, post, s0, s1);
    if constexpr (C >= 2u) {
        float v1 = simd_sum(a1);
        if (lane == 0u && col0 + 1u < n) lm_store<true>(other, out, ulong(col0 + 1u), v1, post, s0, s1);
    }
    if constexpr (C >= 4u) {
        float v2 = simd_sum(a2);
        float v3 = simd_sum(a3);
        if (lane == 0u && col0 + 2u < n) lm_store<true>(other, out, ulong(col0 + 2u), v2, post, s0, s1);
        if (lane == 0u && col0 + 3u < n) lm_store<true>(other, out, ulong(col0 + 3u), v3, post, s0, s1);
    }
}

// Multi-row wide-N GEMV (M=2..9): 2 cols/SIMD, zero spills.
template <uint M, bool HAS_OTHER>
static inline void lm_mrow2c_body(
    device const float *x, device const bfloat *w, device const float *other,
    device float *out, uint n, uint k, uint post, float s0, float s1,
    uint tg, uint tid, uint tgsz) {
    uint sg = tid >> 5u, lane = tid & 31u, n_sg = tgsz >> 5u;
    uint col0 = (tg * n_sg + sg) * 2u;
    if (col0 >= n) return;
    uint col1 = min(col0 + 1u, n - 1u);
    device const bfloat *w0 = w + ulong(col0) * k;
    device const bfloat *w1 = w + ulong(col1) * k;
    float a0[M], a1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint i = lane * 8u; i < k; i += 256u) {
        float4 p0, p1, q0, q1;
        lm_load8(w0 + i, p0, p1);
        lm_load8(w1 + i, q0, q1);
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            device const float *xp = x + ulong(r) * k + i;
            float4 x0 = *(device const float4 *)xp;
            float4 x1 = *(device const float4 *)(xp + 4u);
            a0[r] += dot(x0, p0) + dot(x1, p1);
            a1[r] += dot(x0, q0) + dot(x1, q1);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        float v0 = simd_sum(a0[r]);
        float v1 = simd_sum(a1[r]);
        if (lane == 0u) {
            lm_store<HAS_OTHER>(other, out, ulong(r) * n + col0, v0, post, s0, s1);
            if (col0 + 1u < n) {
                lm_store<HAS_OTHER>(other, out, ulong(r) * n + col0 + 1u, v1, post, s0, s1);
            }
        }
    }
}

// Cooperative TG-per-column BF16 GEMV for small N.
template <uint M>
static inline void lm_sn_body(
    device const float *x, device const bfloat *w, device const float *other,
    device float *out, uint n, uint k, uint post, float s0, float s1,
    uint tg, uint tid, uint tgsz, threadgroup float *smem) {
    uint col = tg;
    if (col >= n) return;
    uint sg = tid >> 5u, lane = tid & 31u, n_sg = tgsz >> 5u;
    device const bfloat *wp = w + ulong(col) * k;
    float acc[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) acc[r] = 0.0f;
    uint step = tgsz * 8u;
    for (uint i = tid * 8u; i < k; i += step) {
        float4 w0, w1;
        lm_load8(wp + i, w0, w1);
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            device const float *xp = x + ulong(r) * k + i;
            float4 x0 = *(device const float4 *)xp;
            float4 x1 = *(device const float4 *)(xp + 4u);
            acc[r] += dot(x0, w0) + dot(x1, w1);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0u) smem[r * 8u + sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            float v = (lane < n_sg) ? smem[r * 8u + lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) lm_store<true>(other, out, ulong(r) * n + col, v, post, s0, s1);
        }
    }
}

#define LM_ARGS                                                                               \
    device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],                \
    device const float *other [[buffer(2)]], device float *out [[buffer(3)]],                 \
    constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]],                           \
    constant uint &post [[buffer(6)]], constant float &s0 [[buffer(7)]],                      \
    constant float &s1 [[buffer(8)]],                                                         \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
    uint tgsz [[threads_per_threadgroup]]

#define LM_M1(C)                                                                              \
    kernel void lm_m1_##C##c(LM_ARGS) {                                                       \
        lm_m1_body<C##u>(x, w, other, out, n, k, post, s0, s1, tg, tid, tgsz);                \
    }

#define LM_MROW(M)                                                                            \
    kernel void lm_mrow##M(LM_ARGS) {                                                         \
        lm_mrow2c_body<M##u, false>(x, w, other, out, n, k, post, s0, s1, tg, tid, tgsz);      \
    }                                                                                         \
    kernel void lm_mrow##M##_o(LM_ARGS) {                                                     \
        lm_mrow2c_body<M##u, true>(x, w, other, out, n, k, post, s0, s1, tg, tid, tgsz);       \
    }

#define LM_SN(M)                                                                              \
    kernel void lm_sn##M(LM_ARGS) {                                                           \
        threadgroup float smem[8u * M##u];                                                    \
        lm_sn_body<M##u>(x, w, other, out, n, k, post, s0, s1, tg, tid, tgsz, smem);          \
    }

LM_M1(1) LM_M1(2) LM_M1(4)
LM_MROW(2) LM_MROW(3) LM_MROW(4) LM_MROW(5) LM_MROW(6) LM_MROW(7) LM_MROW(8) LM_MROW(9)
LM_SN(1) LM_SN(2) LM_SN(3) LM_SN(4) LM_SN(5) LM_SN(6) LM_SN(7) LM_SN(8) LM_SN(9)
