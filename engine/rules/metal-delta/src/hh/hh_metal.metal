constant uint MDH_REC_CHUNK = 16u;
constant uint MDH_V1_STEPS = 24u;

#define MDH_KERNEL_ARGS                                                           \
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],     \
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]], \
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]],\
    device const uint *positions [[buffer(6)]],                                   \
    device const float *state [[buffer(7)]], device uchar *out [[buffer(8)]],     \
    device float *keep [[buffer(9)]], constant float &scale [[buffer(10)]],       \
    constant uint &seqs [[buffer(11)]], constant uint &heads [[buffer(12)]],      \
    constant uint &kv_heads [[buffer(13)]], constant uint &width [[buffer(14)]],  \
    constant uint &rows [[buffer(15)]], constant uint &store [[buffer(16)]]

static inline float4 mdh_sg8_sum(float4 x) {
    x += simd_shuffle_xor(x, ushort(4u));
    x += simd_shuffle_xor(x, ushort(8u));
    x += simd_shuffle_xor(x, ushort(16u));
    return x;
}

template <uint I_PER>
static inline void mdh_load_v(device const uchar *p, ulong off, uint bf, thread float dst[I_PER]) {
    if constexpr (I_PER == 4u) {
        float4 v = slot_load4(p, off, bf);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        float2 v = slot_load2(p, off, bf);
        dst[0] = v.x; dst[1] = v.y;
    }
}

template <uint DK>
static inline float4 mdh_token_hh(
    thread float4 S[DK / 32u],
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *rate, ulong k_base, ulong q_off, ulong h_base,
    uint width, uint i_base, uint j_col, uint hh, float fade, float scale, uint io,
    uint skip_out) {
    constexpr uint I_PER = DK / 32u;
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u, bb = (io >> 4u) & 1u;
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) S[u] *= fade;
    for (uint step = 0u; step < hh; step++) {
        ulong k_off = (k_base + ulong(step)) * ulong(DK) + ulong(i_base);
        float4 v_in = slot_load4(v, (h_base + ulong(step)) * ulong(width) + ulong(j_col), vb);
        float beta = slot_load1(rate, h_base + ulong(step), bb);
        float kv[I_PER];
        mdh_load_v<I_PER>(k, k_off, kb, kv);
        float4 p = float4(0.0f);
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) p = fma(S[u], float4(kv[u]), p);
        float4 chg = (v_in - simd_sum(p)) * beta;
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) S[u] = fma(float4(kv[u]), chg, S[u]);
    }
    if (skip_out != 0u) return float4(0.0f);
    float qv[I_PER];
    mdh_load_v<I_PER>(q, q_off, qb, qv);
    float4 o = float4(0.0f);
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) o = fma(S[u], float4(qv[u]), o);
    return simd_sum(o) * scale;
}

template <uint DK>
static inline void mdh_one_body(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate,
    device const uint *slots, device const uint *positions,
    device const float *state, device uchar *out, device float *keep,
    float scale, uint seqs, uint heads, uint kv_heads, uint width, uint rows,
    uint store, uint tg_x, uint tid, threadgroup float4 (&red)[2][4][4]) {
    constexpr uint I_PER = DK / 32u;
    uint j_tiles = (width + 15u) >> 4u;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    uint commit = store & 1u, io = (store >> 1u) & 63u;
    uint skip_out = (store >> 7u) & 1u, packed = (store >> 8u) & 1u, hh = store >> 9u;
    uint h = sh % heads;
    uint s = slot_resolve(slots, seqs, rows, sh / heads, packed);
    if (s >= seqs || rows == 0u || slots[0] != s) return;

    uint sg = tid >> 5u, lane = tid & 31u;
    uint col_g = lane & 3u, row_in_sg = lane >> 2u;
    uint j_col = j_tile * 16u + col_g * 4u;
    bool active_j = (j_col < width);
    uint i_base = ((sg << 3u) | row_in_sg) * I_PER;
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    uint kh = h / (heads / kv_heads);
    ulong st_base = ulong(s * heads + h) * ulong(DK) * ulong(width);

    float4 S[I_PER];
    float fade = exp(slot_load1(decay, ulong(h), db));
    if (active_j) {
        slot_load_state<I_PER>(state, st_base, i_base, width, j_col, positions[0] == 0u, S);
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) S[u] *= fade;
    }

    ulong k_base = ulong(kh) * ulong(hh);
    ulong h_base = ulong(h) * ulong(hh);
    for (uint step = 0u; step < hh; step++) {
        uint buf = step & 1u;
        ulong k_off = (k_base + ulong(step)) * ulong(DK) + ulong(i_base);
        float kv[I_PER];
        float4 p = float4(0.0f);
        if (active_j) {
            mdh_load_v<I_PER>(k, k_off, kb, kv);
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) p = fma(S[u], float4(kv[u]), p);
        }
        p = mdh_sg8_sum(p);
        if (row_in_sg == 0u) red[buf][sg][col_g] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_j) {
            float4 sum_p = red[buf][0][col_g] + red[buf][1][col_g]
                + red[buf][2][col_g] + red[buf][3][col_g];
            float4 v_in = slot_load4(v, (h_base + ulong(step)) * ulong(width) + ulong(j_col), vb);
            float beta = slot_load1(rate, h_base + ulong(step), bb);
            float4 chg = (v_in - sum_p) * beta;
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) S[u] = fma(float4(kv[u]), chg, S[u]);
        }
    }

    if (!skip_out) {
        uint obuf = hh & 1u;
        float4 o = float4(0.0f);
        if (active_j) {
            ulong q_off = ulong(kh) * ulong(DK) + ulong(i_base);
            float qv[I_PER];
            mdh_load_v<I_PER>(q, q_off, qb, qv);
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) o = fma(S[u], float4(qv[u]), o);
        }
        o = mdh_sg8_sum(o);
        if (row_in_sg == 0u) red[obuf][sg][col_g] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && row_in_sg == 0u && active_j) {
            float4 y = (red[obuf][0][col_g] + red[obuf][1][col_g]
                + red[obuf][2][col_g] + red[obuf][3][col_g]) * scale;
            slot_store4(out, ulong(h) * ulong(width) + ulong(j_col), y, ob);
        }
    }
    if (commit && active_j) slot_store_state<I_PER>(keep, st_base, i_base, width, j_col, S);
}

struct MdhV1Smem {
    uint first_sg[8];
    uint r[8];
    uint pos[8];
    float fade[8];
    float beta[MDH_V1_STEPS];
    float v[MDH_V1_STEPS][8];
    float k[MDH_V1_STEPS][128];
    uint cnt;
    uint next;
};

static inline void mdh_v1_hh_step(
    thread float S[4], float4 k4, float v_in, float beta) {
    float p = fma(S[0], k4.x, fma(S[1], k4.y, fma(S[2], k4.z, S[3] * k4.w)));
    float chg = (v_in - simd_sum(p)) * beta;
    S[0] = fma(k4.x, chg, S[0]);
    S[1] = fma(k4.y, chg, S[1]);
    S[2] = fma(k4.z, chg, S[2]);
    S[3] = fma(k4.w, chg, S[3]);
}

kernel void mdh_rec_v1_128(
    MDH_KERNEL_ARGS,
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup MdhV1Smem sm;
    uint j_tiles = (width + 7u) >> 3u;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    uint commit = store & 1u, io = (store >> 1u) & 63u;
    uint skip_out = (store >> 7u) & 1u, packed = (store >> 8u) & 1u, hh = store >> 9u;
    uint h = sh % heads;
    uint s = slot_resolve(slots, seqs, rows, sh / heads, packed);
    if (s >= seqs || rows == 0u) return;

    uint sg = tid >> 5u, lane = tid & 31u;
    uint cursor = slot_first_row(slots, s, rows, tid, 256u, sg, lane, 8u, sm.first_sg);
    if (cursor >= rows) return;

    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    uint kh = h / (heads / kv_heads);
    uint j_base = j_tile * 8u, j_col = j_base + sg;
    bool active_j = (j_col < width);
    uint i_base = lane * 4u;
    ulong st_base = ulong(s * heads + h) * 128ull * ulong(width);
    uint max_toks = min(8u, MDH_V1_STEPS / hh);

    // Precompute step-to-token maps once outside the chunk loop.
    uint b_tk = tid / hh, b_m = tid % hh;
    uint v_st = tid >> 3u, v_vc = tid & 7u, v_tk = v_st / hh, v_m = v_st % hh;
    uint v_col = j_base + v_vc;
    uint k_c4 = (tid & 31u) << 2u;
    uint k_st[3], k_tk[3], k_m[3];
    #pragma unroll
    for (uint it = 0u; it < 3u; it++) {
        uint st = (tid + (it << 8u)) >> 5u;
        k_st[it] = st;
        k_tk[it] = st / hh;
        k_m[it] = st % hh;
    }

    float S[4];
    float last_v = 0.0f;
    bool loaded = false, has_prev = false;
    uint prev = 0u;

    while (cursor < rows) {
        if (sg == 0u) {
            uint n = 0u, idx = cursor;
            if (max_toks <= rows - cursor) {
                bool ok = (lane >= max_toks) || (slots[cursor + lane] == s);
                if (simd_all(ok)) {
                    if (lane < max_toks) {
                        sm.r[lane] = cursor + lane;
                        sm.pos[lane] = positions[cursor + lane];
                    }
                    if (lane == 0u) { sm.cnt = max_toks; sm.next = cursor + max_toks; }
                    n = max_toks;
                }
            }
            if (n == 0u && lane == 0u) {
                sm.cnt = slot_collect_chunk(
                    slots, positions, s, idx, rows, max_toks, sm.r, sm.pos, sm.next);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        uint L = cnt * hh;
        if (tid < cnt) {
            sm.fade[tid] = exp(slot_load1(decay, ulong(sm.r[tid]) * ulong(heads) + ulong(h), db));
        }
        if (tid < L) {
            sm.beta[tid] = slot_load1(
                rate, (ulong(sm.r[b_tk]) * ulong(heads) + ulong(h)) * ulong(hh) + ulong(b_m), bb);
        }
        if (tid < (L << 3u)) {
            sm.v[v_st][v_vc] = (v_col < width)
                ? slot_load1(
                    v,
                    ((ulong(sm.r[v_tk]) * ulong(heads) + ulong(h)) * ulong(hh) + ulong(v_m))
                        * ulong(width) + ulong(v_col),
                    vb)
                : 0.0f;
        }
        #pragma unroll
        for (uint it = 0u; it < 3u; it++) {
            uint st = k_st[it];
            if (st < L) {
                ulong k_off = ((ulong(sm.r[k_tk[it]]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                    + ulong(k_m[it])) * 128ull + ulong(k_c4);
                *(threadgroup float4 *)(&sm.k[st][k_c4]) = slot_load4(k, k_off, kb);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active_j) {
                slot_load_state<4u>(state, st_base, i_base, width, j_col, sm.pos[0] == 0u, S);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_j) {
            for (uint c = 0u; c < cnt; c++) {
                uint r = sm.r[c], pos = sm.pos[c];
                if (pos == 0u && has_prev && prev != 0u) {
                    slot_load_state<4u>(state, st_base, i_base, width, j_col, true, S);
                }
                if (!has_prev || pos != prev) {
                    float fade = sm.fade[c];
                    S[0] *= fade; S[1] *= fade; S[2] *= fade; S[3] *= fade;
                    uint st0 = c * hh;
                    ulong q_off = (ulong(r) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(i_base);
                    float4 q4 = float4(0.0f);
                    if (hh == 3u) {
                        float4 k0 = *(threadgroup const float4 *)(&sm.k[st0][i_base]);
                        float4 k1 = *(threadgroup const float4 *)(&sm.k[st0 + 1u][i_base]);
                        float4 k2 = *(threadgroup const float4 *)(&sm.k[st0 + 2u][i_base]);
                        if (!skip_out) q4 = slot_load4(q, q_off, qb);
                        mdh_v1_hh_step(S, k0, sm.v[st0][sg], sm.beta[st0]);
                        mdh_v1_hh_step(S, k1, sm.v[st0 + 1u][sg], sm.beta[st0 + 1u]);
                        mdh_v1_hh_step(S, k2, sm.v[st0 + 2u][sg], sm.beta[st0 + 2u]);
                    } else {
                        for (uint step = 0u; step < hh; step++) {
                            float4 k4 = *(threadgroup const float4 *)(&sm.k[st0 + step][i_base]);
                            mdh_v1_hh_step(S, k4, sm.v[st0 + step][sg], sm.beta[st0 + step]);
                        }
                        if (!skip_out) q4 = slot_load4(q, q_off, qb);
                    }
                    if (!skip_out) {
                        float o = fma(S[0], q4.x, fma(S[1], q4.y, fma(S[2], q4.z, S[3] * q4.w)));
                        last_v = simd_sum(o) * scale;
                    }
                    prev = pos;
                    has_prev = true;
                }
                if (!skip_out && lane == 0u) {
                    slot_store1(
                        out, (ulong(r) * ulong(heads) + ulong(h)) * ulong(width) + ulong(j_col),
                        last_v, ob);
                }
            }
        }
        if (cursor < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (commit && loaded && active_j) {
        slot_store_state<4u>(keep, st_base, i_base, width, j_col, S);
    }
}

struct MdhRecSmem {
    uint first_sg[8];
    uint r[MDH_REC_CHUNK];
    uint pos[MDH_REC_CHUNK];
    float fade[MDH_REC_CHUNK];
    uint cnt;
    uint next;
};

template <uint DK>
static inline void mdh_rec_body(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate,
    device const uint *slots, device const uint *positions,
    device const float *state, device uchar *out, device float *keep,
    float scale, uint seqs, uint heads, uint kv_heads, uint width, uint rows,
    uint store, uint tg_x, uint tid, uint threads, threadgroup MdhRecSmem &sm) {
    constexpr uint I_PER = DK / 32u;
    uint sgs = threads >> 5u;
    bool write_keep = (store & 1u) != 0u;
    uint io = (store >> 1u) & 63u, skip_out = (store >> 7u) & 1u;
    uint packed = (store >> 8u) & 1u, hh = store >> 9u;
    SlotTile t;
    if (!slot_begin_tile(
            slots, seqs, heads, kv_heads, width, rows, DK, I_PER, 0u, 4u, sgs * 4u,
            tg_x, tid, threads, sm.first_sg, t, 4u, packed)) return;

    uint db = (io >> 3u) & 1u, ob = (io >> 5u) & 1u;

    SLOT_SCAN_LOOP(
        float4,
        I_PER,
        MDH_REC_CHUNK,
        t,
        if (tid < cnt) {
            sm.fade[tid] = exp(slot_load1(decay, ulong(sm.r[tid]) * ulong(heads) + ulong(t.h), db));
        },
        (mdh_token_hh<DK>(
            S, q, k, v, rate,
            (ulong(r) * ulong(kv_heads) + ulong(t.kh)) * ulong(hh),
            (ulong(r) * ulong(kv_heads) + ulong(t.kh)) * ulong(DK) + ulong(t.i_base),
            (ulong(r) * ulong(heads) + ulong(t.h)) * ulong(hh),
            width, t.i_base, t.j_col, hh, sm.fade[c], scale, io, skip_out)),
        if (!skip_out) slot_store4(out, vo, last_v, ob));
}

#define MDH_ONE_ENTRY(NAME, DK)                                                   \
kernel void NAME(                                                                 \
    MDH_KERNEL_ARGS,                                                              \
    uint tg_x [[threadgroup_position_in_grid]],                                   \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup float4 red[2][4][4];                                              \
    mdh_one_body<DK>(                                                             \
        q, k, v, decay, rate, slots, positions, state, out, keep,                 \
        scale, seqs, heads, kv_heads, width, rows, store, tg_x, tid, red);        \
}

#define MDH_REC_ENTRY(NAME, DK)                                                   \
kernel void NAME(                                                                 \
    MDH_KERNEL_ARGS,                                                              \
    uint tg_x [[threadgroup_position_in_grid]],                                   \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint threads [[threads_per_threadgroup]]) {                                   \
    threadgroup MdhRecSmem sm;                                                    \
    mdh_rec_body<DK>(                                                             \
        q, k, v, decay, rate, slots, positions, state, out, keep,                 \
        scale, seqs, heads, kv_heads, width, rows, store, tg_x, tid, threads, sm);\
}

MDH_ONE_ENTRY(mdh_one_128, 128u)
MDH_ONE_ENTRY(mdh_one_64, 64u)
MDH_REC_ENTRY(mdh_rec_128, 128u)
MDH_REC_ENTRY(mdh_rec_64, 64u)
