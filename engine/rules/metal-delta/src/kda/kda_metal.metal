#include <metal_stdlib>

using namespace metal;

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

static inline uint kda_collect_chunk(
    device const uint *slots,
    device const uint *positions,
    uint s,
    uint cursor,
    uint rows,
    threadgroup uint *r_out,
    threadgroup uint *pos_out,
    threadgroup uint &next_out) {
    uint cnt = 0u;
    uint r = cursor;
    while (r < rows && cnt < KDA_CHUNK) {
        if (slots[r] == s) {
            r_out[cnt] = r;
            pos_out[cnt] = positions[r];
            cnt++;
        }
        r++;
    }
    next_out = r;
    return cnt;
}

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

template <uint I_PER>
static inline void kda_load_state(
    device const float *state,
    ulong base,
    uint i_base,
    uint width,
    uint j_col,
    bool zero_init,
    thread float4 S[I_PER]) {
    if (zero_init) {
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) S[u] = float4(0.0f);
    } else {
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            S[u] = *(device const float4 *)(state + base + ulong(i_base + u) * ulong(width) + ulong(j_col));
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
    uint v_tile_w = sgs * 8u;
    uint j_tiles = (width + v_tile_w - 1u) / v_tile_w;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    uint s = sh / heads;
    uint h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    if (tid < 8u) sm.first_sg[tid] = rows;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_first = rows;
    for (uint r = tid; r < rows; r += threads) {
        if (slots[r] == s) {
            my_first = r;
            break;
        }
    }
    uint sg_first = simd_min(my_first);
    if (lane == 0u) sm.first_sg[sg] = sg_first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c0 = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
    uint c1 = min(min(sm.first_sg[4], sm.first_sg[5]), min(sm.first_sg[6], sm.first_sg[7]));
    uint cursor = min(c0, c1);
    if (cursor >= rows) return;

    uint v_bf16 = (bf16_mask >> 2u) & 1u;
    uint o_bf16 = (bf16_mask >> 5u) & 1u;
    uint kh = h / (heads / kv_heads);
    uint j_sub = lane & 1u;
    uint i_part = lane >> 1u;
    uint i_base = i_part * I_PER;
    uint j_col = j_tile * v_tile_w + sg * 8u + j_sub * 4u;
    bool active_j = (j_col < width);
    ulong state_base = ulong(sh) * ulong(DK) * ulong(width);

    float4 S[I_PER];
    bool loaded = false;
    uint prev = 0xFFFFFFFFu;
    float4 last4 = float4(0.0f);

    while (cursor < rows) {
        if (tid == 0u) {
            sm.cnt = kda_collect_chunk(slots, positions, s, cursor, rows, sm.r, sm.pos, sm.next);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        kda_stage_chunk<DK>(
            q, k, decay, rate, cnt, heads, kv_heads, h, kh, bf16_mask, tid, sg, lane, sgs, sm);
        if (!loaded) {
            loaded = true;
            if (active_j) kda_load_state<I_PER>(state, state_base, i_base, width, j_col, sm.pos[0] == 0u, S);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_j) {
            for (uint c = 0u; c < cnt; c++) {
                uint r = sm.r[c], pos = sm.pos[c];
                if ((c > 0u || prev != 0xFFFFFFFFu) && pos == 0u && prev != 0u) {
                    kda_load_state<I_PER>(state, state_base, i_base, width, j_col, true, S);
                }
                ulong vo = ulong(r * heads + h) * ulong(width) + ulong(j_col);
                if (pos != prev) {
                    float4 v4 = kda_load4(v, vo, v_bf16);
                    last4 = kda_step<I_PER>(
                        S, &sm.k[c][i_base], &sm.q[c][i_base], &sm.g[c][i_base],
                        v4, sm.rate[c], scale);
                    prev = pos;
                }
                if (i_part == 0u) kda_store4(out, vo, last4, o_bf16);
            }
        }
        if (cursor < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_keep && loaded && active_j) {
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            *(device float4 *)(keep + state_base + ulong(i_base + u) * ulong(width) + ulong(j_col)) = S[u];
        }
    }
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
