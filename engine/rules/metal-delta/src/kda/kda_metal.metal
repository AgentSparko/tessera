constant uint KDA_CHUNK = 16u;

static inline ushort kda_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    uint rnd = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + rnd) >> 16u);
}

static inline float kda_load1(device const uchar *p, ulong off, uint is_bf16) {
    if (is_bf16) {
        ushort bits = *(device const ushort *)(p + (off << 1u));
        return as_type<float>(uint(bits) << 16u);
    }
    return *(device const float *)(p + (off << 2u));
}

static inline float4 kda_load4(device const uchar *p, ulong off, uint is_bf16) {
    if (is_bf16) {
        ushort4 raw = *(device const ushort4 *)(p + (off << 1u));
        return as_type<float4>(uint4(raw) << 16u);
    }
    return *(device const float4 *)(p + (off << 2u));
}

static inline void kda_store4(device uchar *p, ulong off, float4 v, uint is_bf16) {
    if (is_bf16) {
        *(device ushort4 *)(p + (off << 1u)) = ushort4(
            kda_f32_to_bf16(v.x), kda_f32_to_bf16(v.y),
            kda_f32_to_bf16(v.z), kda_f32_to_bf16(v.w));
    } else {
        *(device float4 *)(p + (off << 2u)) = v;
    }
}

static inline float4 kda_group_sum(float4 x) {
    x += simd_shuffle_xor(x, ushort(2u));
    x += simd_shuffle_xor(x, ushort(4u));
    x += simd_shuffle_xor(x, ushort(8u));
    x += simd_shuffle_xor(x, ushort(16u));
    return x;
}

template <uint I_PER>
static inline float4 kda_step(
    thread float4 S[I_PER],
    threadgroup const float *k_row,
    threadgroup const float *q_row,
    threadgroup const float *g_row,
    float4 v_in,
    float beta,
    float scale) {
    constexpr uint N4 = I_PER / 4u;
    float4 kv[N4];
    float4 pred = float4(0.0f);
    #pragma unroll
    for (uint g = 0u; g < N4; g++) {
        float4 g4 = *(threadgroup const float4 *)(g_row + g * 4u);
        float4 k4 = *(threadgroup const float4 *)(k_row + g * 4u);
        kv[g] = k4;
        uint b = g * 4u;
        S[b] *= g4.x;
        S[b + 1u] *= g4.y;
        S[b + 2u] *= g4.z;
        S[b + 3u] *= g4.w;
        float4 a = fma(S[b], float4(k4.x), S[b + 1u] * float4(k4.y));
        pred = fma(S[b + 2u], float4(k4.z), fma(S[b + 3u], float4(k4.w), pred + a));
    }
    float4 delta = (v_in - kda_group_sum(pred)) * beta;
    float4 out = float4(0.0f);
    #pragma unroll
    for (uint g = 0u; g < N4; g++) {
        float4 k4 = kv[g];
        float4 q4 = *(threadgroup const float4 *)(q_row + g * 4u);
        uint b = g * 4u;
        S[b] = fma(float4(k4.x), delta, S[b]);
        S[b + 1u] = fma(float4(k4.y), delta, S[b + 1u]);
        S[b + 2u] = fma(float4(k4.z), delta, S[b + 2u]);
        S[b + 3u] = fma(float4(k4.w), delta, S[b + 3u]);
        float4 a = fma(S[b], float4(q4.x), S[b + 1u] * float4(q4.y));
        out = fma(S[b + 2u], float4(q4.z), fma(S[b + 3u], float4(q4.w), out + a));
    }
    return kda_group_sum(out) * scale;
}

template <uint DK>
struct KdaSmem {
    uint first_sg[8];
    uint r[KDA_CHUNK];
    uint pos[KDA_CHUNK];
    float rate[KDA_CHUNK];
    float k[KDA_CHUNK][DK];
    float q[KDA_CHUNK][DK];
    float g[KDA_CHUNK][DK];
    uint cnt;
    uint next;
};

template <uint DK>
static inline void kda_stage_chunk(
    device const uchar *q,
    device const uchar *k,
    device const uchar *decay,
    device const uchar *rate,
    uint cnt,
    uint heads,
    uint kv_heads,
    uint h,
    uint kh,
    uint bf16_mask,
    uint tid,
    uint sg,
    uint lane,
    uint sgs,
    threadgroup KdaSmem<DK> &sm) {
    constexpr uint DK4 = DK / 4u;
    if (tid < cnt) {
        sm.rate[tid] = kda_load1(rate, ulong(sm.r[tid]) * ulong(heads) + ulong(h), (bf16_mask >> 4u) & 1u);
    }
    if (lane < DK4) {
        uint qb = bf16_mask & 1u, kb = (bf16_mask >> 1u) & 1u, db = (bf16_mask >> 3u) & 1u;
        for (uint c = sg; c < cnt; c += sgs) {
            uint rr = sm.r[c];
            ulong kq_off = ulong(rr * kv_heads + kh) * ulong(DK) + ulong(lane * 4u);
            ulong dec_off = ulong(rr * heads + h) * ulong(DK) + ulong(lane * 4u);
            *(threadgroup float4 *)(&sm.k[c][lane * 4u]) = kda_load4(k, kq_off, kb);
            *(threadgroup float4 *)(&sm.q[c][lane * 4u]) = kda_load4(q, kq_off, qb);
            *(threadgroup float4 *)(&sm.g[c][lane * 4u]) = exp(kda_load4(decay, dec_off, db));
        }
    }
}

template <uint DK>
static inline void kda_rows_body(
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device uchar *out,
    device float *keep,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint rows,
    uint write_keep,
    uint bf16_mask,
    uint tg_x,
    uint tid,
    uint threads,
    threadgroup KdaSmem<DK> &sm) {
    constexpr uint I_PER = DK / 16u;
    uint sgs = threads >> 5u;
    SlotTile t;
    if (!slot_begin_tile(
            slots, seqs, heads, kv_heads, width, rows, DK, I_PER, 1u, 4u, sgs * 8u,
            tg_x, tid, threads, sm.first_sg, t)) return;
    uint v_bf16 = (bf16_mask >> 2u) & 1u, o_bf16 = (bf16_mask >> 5u) & 1u;

    SLOT_SCAN_LOOP(
        float4,
        I_PER,
        KDA_CHUNK,
        t,
        (kda_stage_chunk<DK>(
            q, k, decay, rate, cnt, heads, kv_heads, t.h, t.kh, bf16_mask, tid, t.sg, t.lane,
            sgs, sm)),
        (kda_step<I_PER>(
            S, &sm.k[c][t.i_base], &sm.q[c][t.i_base], &sm.g[c][t.i_base],
            kda_load4(v, vo, v_bf16), sm.rate[c], scale)),
        kda_store4(out, vo, last_v, o_bf16));
}

#define KDA_ROWS_ENTRY(NAME, DK)                                                   \
kernel void NAME(                                                                  \
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],      \
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],  \
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]],\
    device const uint *positions [[buffer(6)]],                                    \
    device const float *state [[buffer(7)]], device uchar *out [[buffer(8)]],      \
    device float *keep [[buffer(9)]], constant float &scale [[buffer(10)]],        \
    constant uint &seqs [[buffer(11)]], constant uint &heads [[buffer(12)]],       \
    constant uint &kv_heads [[buffer(13)]], constant uint &width [[buffer(14)]],   \
    constant uint &rows [[buffer(15)]], constant uint &write_keep [[buffer(16)]],  \
    constant uint &bf16_mask [[buffer(17)]],                                       \
    uint tg_x [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]],                                      \
    uint threads [[threads_per_threadgroup]]) {                                    \
    threadgroup KdaSmem<DK> sm;                                                    \
    kda_rows_body<DK>(                                                             \
        q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs,     \
        heads, kv_heads, width, rows, write_keep, bf16_mask, tg_x, tid, threads,   \
        sm);                                                                       \
}

KDA_ROWS_ENTRY(kda_rows_64, 64u)
KDA_ROWS_ENTRY(kda_rows_128, 128u)
