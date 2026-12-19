constant uint DM_THREADS = 128u;
constant uint DM_DEC_THREADS = 256u;
constant uint DM_CHUNK = 8u;
constant uint CM_MAX_TAPS = 16u;
constant uint CM_BR = 16u;

template <typename V>
static inline V dm_group_sum(V x) {
    x += simd_shuffle_xor(x, ushort(4u));
    x += simd_shuffle_xor(x, ushort(8u));
    x += simd_shuffle_xor(x, ushort(16u));
    return x;
}

template <typename V, uint I_PER>
static inline V dm_step(
    thread V S[I_PER],
    threadgroup const float *k_row,
    threadgroup const float *q_row,
    V v_in,
    float fade,
    float beta,
    float scale) {
    float4 kv[I_PER / 4u];
    V p0 = V(0.0f), p1 = V(0.0f);
    #pragma unroll
    for (uint g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *(threadgroup const float4 *)(k_row + g * 4u);
        kv[g] = k4;
        S[g * 4u + 0u] *= fade;
        S[g * 4u + 1u] *= fade;
        S[g * 4u + 2u] *= fade;
        S[g * 4u + 3u] *= fade;
        p0 = fma(S[g * 4u + 0u], V(k4.x), fma(S[g * 4u + 1u], V(k4.y), p0));
        p1 = fma(S[g * 4u + 2u], V(k4.z), fma(S[g * 4u + 3u], V(k4.w), p1));
    }
    V chg = (v_in - dm_group_sum(p0 + p1)) * beta;

    V r0 = V(0.0f), r1 = V(0.0f);
    #pragma unroll
    for (uint g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = kv[g];
        float4 q4 = *(threadgroup const float4 *)(q_row + g * 4u);
        S[g * 4u + 0u] = fma(V(k4.x), chg, S[g * 4u + 0u]);
        S[g * 4u + 1u] = fma(V(k4.y), chg, S[g * 4u + 1u]);
        S[g * 4u + 2u] = fma(V(k4.z), chg, S[g * 4u + 2u]);
        S[g * 4u + 3u] = fma(V(k4.w), chg, S[g * 4u + 3u]);
        r0 = fma(S[g * 4u + 0u], V(q4.x), fma(S[g * 4u + 1u], V(q4.y), r0));
        r1 = fma(S[g * 4u + 2u], V(q4.z), fma(S[g * 4u + 3u], V(q4.w), r1));
    }
    return dm_group_sum(r0 + r1) * scale;
}

template <uint DK>
struct DmSmem {
    uint first_sg[4];
    uint r[DM_CHUNK];
    uint pos[DM_CHUNK];
    float fade[DM_CHUNK];
    float rate[DM_CHUNK];
    float k[DM_CHUNK][DK];
    float q[DM_CHUNK][DK];
    uint cnt;
    uint next;
};

template <uint DK, uint SG_STEP>
static inline void dm_stage_chunk(
    device const float *k,
    device const float *q,
    device const float *decay,
    device const float *rate,
    threadgroup const uint *sm_r,
    uint cnt,
    uint heads,
    uint kv_heads,
    uint h,
    uint kh,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float *sm_fade,
    threadgroup float *sm_rate,
    threadgroup float (*sm_k)[DK],
    threadgroup float (*sm_q)[DK]) {
    if (tid < cnt) {
        ulong rh = ulong(sm_r[tid]) * ulong(heads) + ulong(h);
        sm_fade[tid] = exp(decay[rh]);
        sm_rate[tid] = rate[rh];
    }
    constexpr uint DK4 = DK / 4u;
    if (lane < DK4) {
        for (uint c = sg; c < cnt; c += SG_STEP) {
            ulong kq_off = ulong(sm_r[c] * kv_heads + kh) * ulong(DK) + ulong(lane * 4u);
            *(threadgroup float4 *)(&sm_k[c][lane * 4u]) = *(device const float4 *)(k + kq_off);
            *(threadgroup float4 *)(&sm_q[c][lane * 4u]) = *(device const float4 *)(q + kq_off);
        }
    }
}

// Prefill and general ragged Gated DeltaNet recurrence.
template <uint DK>
static inline void dm_delta_body(
    device const float *q,
    device const float *k,
    device const float *v,
    device const float *decay,
    device const float *rate,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device float *out,
    device float *keep,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint rows,
    uint write_keep,
    uint tg_x,
    uint tid,
    threadgroup DmSmem<DK> &sm) {
    constexpr uint I_PER = DK / 8u;
    SlotTile t;
    if (!slot_begin_tile(
            slots, seqs, heads, kv_heads, width, rows, DK, I_PER, 2u, 2u, 32u,
            tg_x, tid, DM_THREADS, sm.first_sg, t)) return;

    SLOT_SCAN_LOOP(
        float2,
        I_PER,
        DM_CHUNK,
        t,
        (dm_stage_chunk<DK, 4u>(
            k, q, decay, rate, sm.r, cnt, heads, kv_heads, t.h, t.kh, tid, t.sg, t.lane,
            sm.fade, sm.rate, sm.k, sm.q)),
        (dm_step<float2, I_PER>(
            S, &sm.k[c][t.i_base], &sm.q[c][t.i_base], *(device const float2 *)(v + vo),
            sm.fade[c], sm.rate[c], scale)),
        (*(device float2 *)(out + vo) = last_v));
}

// Coalesced float4 decode kernel for 128-wide keys.
kernel void dm_dec_128(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *decay [[buffer(3)]],
    device const float *rate [[buffer(4)]],
    device const uint *slots [[buffer(5)]],
    device const uint *positions [[buffer(6)]],
    device const float *state [[buffer(7)]],
    device float *out [[buffer(8)]],
    device float *keep [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &seqs [[buffer(11)]],
    constant uint &heads [[buffer(12)]],
    constant uint &kv_heads [[buffer(13)]],
    constant uint &width [[buffer(14)]],
    constant uint &rows [[buffer(15)]],
    constant uint &write_keep [[buffer(16)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sm_r[16];
    threadgroup uint sm_pos[16];
    threadgroup float sm_fade[16];
    threadgroup float sm_rate[16];
    threadgroup float sm_k[16][128];
    threadgroup float sm_q[16][128];
    threadgroup uint sm_cnt;
    threadgroup uint sm_next;

    uint j_tiles = (width + 127u) >> 7u;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    uint s = sh / heads;
    uint h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    if (tid == 0u) {
        sm_cnt = slot_collect_chunk(slots, positions, s, 0u, rows, 16u, sm_r, sm_pos, sm_next);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = sm_cnt;
    if (cnt == 0u) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint kh = h / (heads / kv_heads);

    dm_stage_chunk<128u, 8u>(
        k, q, decay, rate, sm_r, cnt, heads, kv_heads, h, kh, tid, sg, lane,
        sm_fade, sm_rate, sm_k, sm_q);

    uint j_sub = lane & 3u;
    uint i_part = lane >> 2u;
    uint i_base = i_part * 16u;
    uint j_col = j_tile * 128u + sg * 16u + j_sub * 4u;
    bool active_j = (j_col < width);
    ulong state_base = ulong(sh) * 128ull * ulong(width);

    float4 S[16];
    if (active_j) {
        if (sm_pos[0] == 0u) {
            #pragma unroll
            for (uint u = 0u; u < 16u; u++) S[u] = float4(0.0f);
        } else {
            #pragma unroll
            for (uint u = 0u; u < 16u; u++) {
                S[u] = *(device const float4 *)(state + state_base + ulong(i_base + u) * ulong(width) + ulong(j_col));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active_j) return;

    uint prev = 0xFFFFFFFFu;
    float4 last4 = float4(0.0f);
    for (uint c = 0u; c < cnt; c++) {
        uint r = sm_r[c];
        uint pos = sm_pos[c];
        if (c > 0u && pos == 0u && prev != 0u) {
            #pragma unroll
            for (uint u = 0u; u < 16u; u++) S[u] = float4(0.0f);
        }
        ulong vo = ulong(r * heads + h) * ulong(width) + ulong(j_col);
        if (pos == prev) {
            if (i_part == 0u) *(device float4 *)(out + vo) = last4;
        } else {
            float4 v4 = *(device const float4 *)(v + vo);
            last4 = dm_step<float4, 16u>(
                S, &sm_k[c][i_base], &sm_q[c][i_base], v4, sm_fade[c], sm_rate[c], scale);
            prev = pos;
            if (i_part == 0u) *(device float4 *)(out + vo) = last4;
        }
    }

    if (write_keep) {
        #pragma unroll
        for (uint u = 0u; u < 16u; u++) {
            *(device float4 *)(keep + state_base + ulong(i_base + u) * ulong(width) + ulong(j_col)) = S[u];
        }
    }
}

#define DM_DELTA_ENTRY(NAME, DK)                                                   \
kernel void NAME(                                                                  \
    device const float *q [[buffer(0)]],                                           \
    device const float *k [[buffer(1)]],                                           \
    device const float *v [[buffer(2)]],                                           \
    device const float *decay [[buffer(3)]],                                       \
    device const float *rate [[buffer(4)]],                                        \
    device const uint *slots [[buffer(5)]],                                        \
    device const uint *positions [[buffer(6)]],                                    \
    device const float *state [[buffer(7)]],                                       \
    device float *out [[buffer(8)]],                                               \
    device float *keep [[buffer(9)]],                                              \
    constant float &scale [[buffer(10)]],                                          \
    constant uint &seqs [[buffer(11)]],                                            \
    constant uint &heads [[buffer(12)]],                                           \
    constant uint &kv_heads [[buffer(13)]],                                        \
    constant uint &width [[buffer(14)]],                                           \
    constant uint &rows [[buffer(15)]],                                            \
    constant uint &write_keep [[buffer(16)]],                                      \
    uint tg_x [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup DmSmem<DK> sm;                                                     \
    dm_delta_body<DK>(                                                             \
        q, k, v, decay, rate, slots, positions, state, out, keep,                  \
        scale, seqs, heads, kv_heads, width, rows, write_keep, tg_x, tid, sm);     \
}

DM_DELTA_ENTRY(dm_delta_64, 64u)
DM_DELTA_ENTRY(dm_delta_128, 128u)

// Native Metal causal conv1d for f32 and bf16 weights.
static inline float cm_load_w(device const uchar *w_raw, ulong idx, uint w_bf16) {
    if (w_bf16) {
        ushort bits = ((device const ushort *)w_raw)[idx];
        return as_type<float>(uint(bits) << 16u);
    }
    return ((device const float *)w_raw)[idx];
}

template <uint MT>
static inline void cm_load_taps(
    device const uchar *w_raw,
    uint c0,
    uint taps,
    uint w_bf16,
    thread float4 tw[MT]) {
    if constexpr (MT == 4u) {
        if (taps == 4u) {
            float4 r0, r1, r2, r3;
            if (w_bf16) {
                const device ushort4 *wb = (const device ushort4 *)w_raw;
                ushort4 u0 = wb[c0 + 0u], u1 = wb[c0 + 1u], u2 = wb[c0 + 2u], u3 = wb[c0 + 3u];
                r0 = as_type<float4>(uint4(u0) << 16u);
                r1 = as_type<float4>(uint4(u1) << 16u);
                r2 = as_type<float4>(uint4(u2) << 16u);
                r3 = as_type<float4>(uint4(u3) << 16u);
            } else {
                const device float4 *wf = (const device float4 *)w_raw;
                r0 = wf[c0 + 0u];
                r1 = wf[c0 + 1u];
                r2 = wf[c0 + 2u];
                r3 = wf[c0 + 3u];
            }
            tw[0] = float4(r0.x, r1.x, r2.x, r3.x);
            tw[1] = float4(r0.y, r1.y, r2.y, r3.y);
            tw[2] = float4(r0.z, r1.z, r2.z, r3.z);
            tw[3] = float4(r0.w, r1.w, r2.w, r3.w);
            return;
        }
    }
    for (uint j = 0u; j < taps; j++) {
        tw[j] = float4(
            cm_load_w(w_raw, ulong(c0 + 0u) * ulong(taps) + j, w_bf16),
            cm_load_w(w_raw, ulong(c0 + 1u) * ulong(taps) + j, w_bf16),
            cm_load_w(w_raw, ulong(c0 + 2u) * ulong(taps) + j, w_bf16),
            cm_load_w(w_raw, ulong(c0 + 3u) * ulong(taps) + j, w_bf16));
    }
}

template <uint MT>
static inline float4 cm_step(
    float4 cur,
    thread float4 hist[MT],
    thread const float4 tw[MT],
    uint taps,
    uint dilation,
    uint hist_len) {
    if constexpr (MT == 4u) {
        if (taps == 4u && dilation == 1u) {
            float4 sum = fma(hist[0], tw[0], fma(hist[1], tw[1], fma(hist[2], tw[2], cur * tw[3])));
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = cur;
            return sum;
        }
    }
    float4 sum = cur * tw[taps - 1u];
    for (uint j = 0u; j < taps - 1u; j++) {
        sum = fma(hist[j * dilation], tw[j], sum);
    }
    for (uint k = 0u; k < hist_len - 1u; k++) hist[k] = hist[k + 1u];
    hist[hist_len - 1u] = cur;
    return sum;
}

template <uint MT>
static inline void cm_build_hist(
    device const uchar *x,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    uint s,
    uint r_start,
    uint c0,
    uint width,
    uint hist_len,
    uint x_bf16,
    bool include_cur,
    thread float4 hist[MT],
    thread uint &eff_r) {
    uint rec_r[MT + 1u];
    uint rec_pos[MT + 1u];
    uint want = include_cur ? hist_len : (hist_len + 1u);
    uint cnt = 0u;
    bool hit_zero = false;

    for (int p = int(r_start); p >= 0; p--) {
        if (slots[p] != s) continue;
        uint pp = positions[p];
        if (cnt > 0u && pp == rec_pos[cnt - 1u]) {
            rec_r[cnt - 1u] = uint(p);
        } else {
            if (cnt > 0u && rec_pos[cnt - 1u] == 0u) {
                hit_zero = true;
                break;
            }
            if (cnt == want) break;
            rec_r[cnt] = uint(p);
            rec_pos[cnt] = pp;
            cnt++;
        }
    }
    if (cnt > 0u && rec_pos[cnt - 1u] == 0u) {
        hit_zero = true;
    }

    uint skip = include_cur ? 0u : 1u;
    eff_r = (cnt > 0u) ? rec_r[0] : r_start;
    uint have_hist = (cnt > skip) ? (cnt - skip) : 0u;
    if (have_hist > hist_len) have_hist = hist_len;

    for (uint k = 0u; k < have_hist; k++) {
        uint rr = rec_r[skip + k];
        hist[hist_len - 1u - k] = slot_load4(x, ulong(rr) * ulong(width) + ulong(c0), x_bf16);
    }
    uint need = hist_len - have_hist;
    if (need > 0u) {
        if (hit_zero) {
            for (uint k = 0u; k < need; k++) hist[k] = float4(0.0f);
        } else {
            ulong sbase = ulong(s) * ulong(hist_len) * ulong(width) + ulong(c0);
            for (uint k = 0u; k < need; k++) {
                hist[k] = *(device const float4 *)(state + sbase + ulong(k + have_hist) * ulong(width));
            }
        }
    }
}

static inline float4 cm_silu4(float4 v) {
    return v / (1.0f + exp(-v));
}

static inline float4 cm_post(
    float4 last4, float4 cur, device const uchar *res, ulong at,
    uint post_mode, float post_scale, float eps, uint rms_dim, uint io) {
    if (post_mode == 0u) return last4;
    if ((io & 8u) != 0u) last4 = slot_round_bf16_4(last4);
    if (post_mode == 4u) return cm_silu4(last4);
    if (post_mode == 3u) {
        float4 y = cm_silu4(last4);
        if ((io & 16u) != 0u) y = slot_round_bf16_4(y);
        return y + slot_load4(res, at, (io >> 1u) & 1u);
    }
    if (post_mode == 5u) {
        float4 y = cm_silu4(last4);
        if ((io & 16u) != 0u) y = slot_round_bf16_4(y);
        float ss = dot(y, y);
        for (uint off = rms_dim >> 3u; off > 0u; off >>= 1u) {
            ss += simd_shuffle_xor(ss, ushort(off));
        }
        y *= rsqrt(ss / float(rms_dim) + eps);
        if ((io & 32u) != 0u) y = slot_round_bf16_4(y);
        return (post_scale != 1.0f) ? (y * post_scale) : y;
    }
    float4 val = cur + last4;
    if ((io & 16u) != 0u) val = slot_round_bf16_4(val);
    val *= post_scale;
    if (post_mode == 2u) {
        if ((io & 32u) != 0u) val = slot_round_bf16_4(val);
        val += slot_load4(res, at, (io >> 1u) & 1u);
    }
    return val;
}

static inline float4 cm_step4(
    float4 cur, thread float4 &h0, thread float4 &h1, thread float4 &h2,
    float4 tw0, float4 tw1, float4 tw2, float4 tw3) {
    float4 y = fma(h0, tw0, fma(h1, tw1, fma(h2, tw2, cur * tw3)));
    h0 = h1; h1 = h2; h2 = cur;
    return y;
}

struct CmHistMeta {
    uint rec_r[4];
    uint eff_r;
    uint fast_slot;
    uint flags;
};

static inline void cm_scan_hist(
    device const uint *slots, device const uint *positions,
    uint s, uint r_start, bool include_cur, threadgroup CmHistMeta &sm) {
    uint rec_pos[4];
    uint want = include_cur ? 3u : 4u, cnt = 0u;
    bool hit_zero = false;
    for (int p = int(r_start); p >= 0; p--) {
        if (slots[p] != s) continue;
        uint pp = positions[p];
        if (cnt > 0u && pp == rec_pos[cnt - 1u]) {
            sm.rec_r[cnt - 1u] = uint(p);
        } else {
            if (cnt > 0u && rec_pos[cnt - 1u] == 0u) { hit_zero = true; break; }
            if (cnt == want) break;
            sm.rec_r[cnt] = uint(p);
            rec_pos[cnt] = pp;
            cnt++;
        }
    }
    if (cnt > 0u && rec_pos[cnt - 1u] == 0u) hit_zero = true;
    uint skip = include_cur ? 0u : 1u;
    sm.eff_r = (cnt > 0u) ? sm.rec_r[0] : r_start;
    uint have = (cnt > skip) ? (cnt - skip) : 0u;
    if (have > 3u) have = 3u;
    sm.flags = have | (hit_zero ? 4u : 0u);
}

static inline void cm_fill_h4(
    device const uchar *x, device const float *state, uint s, uint c0, uint width,
    uint x_bf16, bool include_cur, threadgroup const CmHistMeta &sm,
    thread float4 &h0, thread float4 &h1, thread float4 &h2) {
    uint skip = include_cur ? 0u : 1u;
    uint have = sm.flags & 3u, need = 3u - have;
    ulong sbase = ulong(s) * 3ull * ulong(width) + ulong(c0);
    bool hz = (sm.flags & 4u) != 0u;
    h0 = (0u < need)
        ? (hz ? float4(0.0f) : *(device const float4 *)(state + sbase + ulong(have) * ulong(width)))
        : slot_load4(x, ulong(sm.rec_r[skip + 2u]) * ulong(width) + ulong(c0), x_bf16);
    h1 = (1u < need)
        ? (hz ? float4(0.0f) : *(device const float4 *)(state + sbase + ulong(1u + have) * ulong(width)))
        : slot_load4(x, ulong(sm.rec_r[skip + 1u]) * ulong(width) + ulong(c0), x_bf16);
    h2 = (2u < need)
        ? (hz ? float4(0.0f) : *(device const float4 *)(state + sbase + ulong(2u + have) * ulong(width)))
        : slot_load4(x, ulong(sm.rec_r[skip + 0u]) * ulong(width) + ulong(c0), x_bf16);
}

// Scalar-register fast path for taps=4, dilation=1.
static inline void cm_t4_body(
    device const uchar *x, device const uchar *w_raw,
    device const uint *slots, device const uint *positions,
    device const float *state, device const uchar *res,
    device uchar *out, device float *keep,
    uint seqs, uint width, uint rows, uint mode, uint flags,
    float post_scale, float eps,
    uint2 tg, uint tid, uint tg_threads,
    threadgroup int tg_last_sg[8], threadgroup CmHistMeta &sm) {
    uint c0 = (tg.x * tg_threads + tid) * 4u;
    if (rows == 0u) return;
    uint io = flags & 63u, x_bf16 = io & 1u, out_bf16 = (io >> 2u) & 1u;
    uint w_bf16 = (flags >> 6u) & 1u, packed = (flags >> 7u) & 1u;
    uint write_keep = (flags >> 8u) & 1u;
    uint rms_dim = (flags >> 9u) & 255u, post_mode = (flags >> 17u) & 7u;

    if (mode == 2u) {
        uint s = slot_resolve(slots, seqs, rows, tg.y, packed);
        if (s >= seqs || c0 >= width) return;
        if (rows == 1u) {
            if (slots[0] != s) return;
            float4 tw[4];
            cm_load_taps<4u>(w_raw, c0, 4u, w_bf16, tw);
            ulong sbase = ulong(s) * 3ull * ulong(width) + ulong(c0);
            float4 h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            if (positions[0] != 0u) {
                h0 = *(device const float4 *)(state + sbase);
                h1 = *(device const float4 *)(state + sbase + ulong(width));
                h2 = *(device const float4 *)(state + sbase + ulong(2u) * ulong(width));
            }
            float4 cur = slot_load4(x, ulong(c0), x_bf16);
            float4 y = cm_step4(cur, h0, h1, h2, tw[0], tw[1], tw[2], tw[3]);
            slot_store4(out, ulong(c0), cm_post(y, cur, res, ulong(c0), post_mode, post_scale, eps, rms_dim, io), out_bf16);
            if (write_keep) {
                *(device float4 *)(keep + sbase) = h0;
                *(device float4 *)(keep + sbase + ulong(width)) = h1;
                *(device float4 *)(keep + sbase + ulong(2u) * ulong(width)) = h2;
            }
            return;
        }
        bool any = false;
        for (uint r = 0u; r < rows; r++) {
            if (slots[r] == s) { any = true; break; }
        }
        if (!any) return;

        float4 tw[4];
        cm_load_taps<4u>(w_raw, c0, 4u, w_bf16, tw);
        float4 tw0 = tw[0], tw1 = tw[1], tw2 = tw[2], tw3 = tw[3];
        ulong sbase = ulong(s) * 3ull * ulong(width) + ulong(c0);
        float4 h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, last4 = 0.0f;
        bool loaded = false;
        uint prev = 0xFFFFFFFFu;

        for (uint r = 0u; r < rows; r++) {
            if (slots[r] != s) continue;
            uint pos = positions[r];
            if (!loaded) {
                loaded = true;
                if (pos != 0u) {
                    h0 = *(device const float4 *)(state + sbase);
                    h1 = *(device const float4 *)(state + sbase + ulong(width));
                    h2 = *(device const float4 *)(state + sbase + ulong(2u) * ulong(width));
                }
            } else if (pos == 0u && prev != 0u) {
                h0 = 0.0f; h1 = 0.0f; h2 = 0.0f;
            }
            ulong at = ulong(r) * ulong(width) + ulong(c0);
            float4 cur = 0.0f;
            if (pos != prev) {
                cur = slot_load4(x, at, x_bf16);
                last4 = cm_step4(cur, h0, h1, h2, tw0, tw1, tw2, tw3);
                prev = pos;
            } else if (post_mode == 1u || post_mode == 2u) {
                cur = slot_load4(x, at, x_bf16);
            }
            slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
        }
        if (write_keep && loaded) {
            *(device float4 *)(keep + sbase) = h0;
            *(device float4 *)(keep + sbase + ulong(width)) = h1;
            *(device float4 *)(keep + sbase + ulong(2u) * ulong(width)) = h2;
        }
        return;
    }

    if (mode == 0u) {
        uint r0 = tg.y * CM_BR;
        if (r0 >= rows) return;
        uint r1 = min(rows, r0 + CM_BR);
        bool active = (c0 < width);

        if (tid == 0u) {
            uint s0 = slots[r0], p0 = positions[r0];
            uint ok = (s0 < seqs && p0 < 0xFFFFFFF0u) ? 1u : 0u;
            for (uint r = r0 + 1u; ok && r < r1; r++) {
                if (slots[r] != s0 || positions[r] != p0 + (r - r0)) ok = 0u;
            }
            sm.fast_slot = ok ? s0 : seqs;
            if (ok) cm_scan_hist(slots, positions, s0, r0, false, sm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 tw0 = 0.0f, tw1 = 0.0f, tw2 = 0.0f, tw3 = 0.0f;
        if (active) {
            float4 tw[4];
            cm_load_taps<4u>(w_raw, c0, 4u, w_bf16, tw);
            tw0 = tw[0]; tw1 = tw[1]; tw2 = tw[2]; tw3 = tw[3];
        }

        if (sm.fast_slot < seqs) {
            if (!active) return;
            float4 h0, h1, h2;
            cm_fill_h4(x, state, sm.fast_slot, c0, width, x_bf16, false, sm, h0, h1, h2);
            ulong at = ulong(r0) * ulong(width) + ulong(c0);
            float4 eff_cur = slot_load4(x, ulong(sm.eff_r) * ulong(width) + ulong(c0), x_bf16);
            float4 last4 = cm_step4(eff_cur, h0, h1, h2, tw0, tw1, tw2, tw3);
            float4 cur = (sm.eff_r == r0 || (post_mode != 1u && post_mode != 2u))
                ? eff_cur
                : slot_load4(x, at, x_bf16);
            slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
            for (uint r = r0 + 1u; r < r1; r++) {
                at += ulong(width);
                float4 c = slot_load4(x, at, x_bf16);
                float4 y = cm_step4(c, h0, h1, h2, tw0, tw1, tw2, tw3);
                slot_store4(out, at, cm_post(y, c, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
            }
            return;
        }

        uint cur_s = 0xFFFFFFFFu, prev = 0xFFFFFFFFu;
        float4 h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, last4 = 0.0f;
        for (uint r = r0; r < r1; r++) {
            uint s = slots[r];
            if (s >= seqs) continue;
            uint pos = positions[r];
            ulong at = ulong(r) * ulong(width) + ulong(c0);
            if (s != cur_s) {
                if (tid == 0u) cm_scan_hist(slots, positions, s, r, false, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    cm_fill_h4(x, state, s, c0, width, x_bf16, false, sm, h0, h1, h2);
                    float4 eff_cur = slot_load4(x, ulong(sm.eff_r) * ulong(width) + ulong(c0), x_bf16);
                    last4 = cm_step4(eff_cur, h0, h1, h2, tw0, tw1, tw2, tw3);
                    float4 cur = (sm.eff_r == r || (post_mode != 1u && post_mode != 2u))
                        ? eff_cur
                        : slot_load4(x, at, x_bf16);
                    slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
                }
                prev = pos; cur_s = s;
                if (r + 1u < r1) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (active) {
                    if (pos == 0u && prev != 0u) { h0 = 0.0f; h1 = 0.0f; h2 = 0.0f; }
                    float4 cur = 0.0f;
                    if (pos != prev) {
                        cur = slot_load4(x, at, x_bf16);
                        last4 = cm_step4(cur, h0, h1, h2, tw0, tw1, tw2, tw3);
                    } else if (post_mode == 1u || post_mode == 2u) {
                        cur = slot_load4(x, at, x_bf16);
                    }
                    slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
                }
                prev = pos;
            }
        }
        return;
    }

    if (!write_keep) return;
    uint s = slot_resolve(slots, seqs, rows, tg.y, packed);
    if (s >= seqs) return;
    if (rows == 1u) {
        if (c0 >= width || slots[0] != s) return;
        ulong sbase = ulong(s) * 3ull * ulong(width) + ulong(c0);
        float4 cur = slot_load4(x, ulong(c0), x_bf16);
        float4 h0 = 0.0f, h1 = 0.0f;
        if (positions[0] != 0u) {
            h0 = *(device const float4 *)(state + sbase + ulong(width));
            h1 = *(device const float4 *)(state + sbase + ulong(2u) * ulong(width));
        }
        *(device float4 *)(keep + sbase) = h0;
        *(device float4 *)(keep + sbase + ulong(width)) = h1;
        *(device float4 *)(keep + sbase + ulong(2u) * ulong(width)) = cur;
        return;
    }
    int my_last = -1;
    for (int r = int(rows) - 1 - int(tid); r >= 0; r -= int(tg_threads)) {
        if (slots[r] == s) { my_last = r; break; }
    }
    int sg_last = simd_max(my_last);
    uint n_sg = tg_threads >> 5u;
    if ((tid & 31u) == 0u) tg_last_sg[tid >> 5u] = sg_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r_last = -1;
    for (uint i = 0u; i < n_sg; i++) r_last = max(r_last, tg_last_sg[i]);
    if (r_last < 0) return;

    if (tid == 0u) cm_scan_hist(slots, positions, s, uint(r_last), true, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c0 >= width) return;
    float4 h0, h1, h2;
    cm_fill_h4(x, state, s, c0, width, x_bf16, true, sm, h0, h1, h2);
    ulong sbase = ulong(s) * 3ull * ulong(width) + ulong(c0);
    *(device float4 *)(keep + sbase) = h0;
    *(device float4 *)(keep + sbase + ulong(width)) = h1;
    *(device float4 *)(keep + sbase + ulong(2u) * ulong(width)) = h2;
}

template <uint MT>
static inline void cm_emit_step(
    device const uchar *x, device const uchar *res, device uchar *out,
    ulong at, uint pos, thread uint &prev, thread float4 hist[MT],
    const thread float4 tw[MT], uint taps, uint dilation, uint hist_len,
    uint post_mode, float post_scale, float eps, uint rms_dim, uint io, thread float4 &last4) {
    float4 cur = float4(0.0f);
    if (pos != prev) {
        cur = slot_load4(x, at, io & 1u);
        last4 = cm_step<MT>(cur, hist, tw, taps, dilation, hist_len);
        prev = pos;
    } else if (post_mode == 1u || post_mode == 2u) {
        cur = slot_load4(x, at, io & 1u);
    }
    slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), (io >> 2u) & 1u);
}

template <uint MT>
static inline void cm_conv_body(
    device const uchar *x,
    device const uchar *w_raw,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device const uchar *res,
    device uchar *out,
    device float *keep,
    uint seqs,
    uint width,
    uint taps,
    uint dilation,
    uint rows,
    uint mode,
    uint flags,
    float post_scale,
    float eps,
    uint2 tg,
    uint tid,
    uint tg_threads,
    threadgroup int tg_last_sg[8],
    threadgroup CmHistMeta &sm) {
    if constexpr (MT == 4u) {
        if (taps == 4u && dilation == 1u) {
            cm_t4_body(
                x, w_raw, slots, positions, state, res, out, keep, seqs, width,
                rows, mode, flags, post_scale, eps,
                tg, tid, tg_threads, tg_last_sg, sm);
            return;
        }
    }
    uint hist_len = (taps - 1u) * dilation;
    uint c0 = (tg.x * tg_threads + tid) * 4u;
    if (rows == 0u) return;
    uint io = flags & 63u, x_bf16 = io & 1u, out_bf16 = (io >> 2u) & 1u;
    uint w_bf16 = (flags >> 6u) & 1u, packed = (flags >> 7u) & 1u;
    uint write_keep = (flags >> 8u) & 1u;
    uint rms_dim = (flags >> 9u) & 255u, post_mode = (flags >> 17u) & 7u;

    if (mode == 2u) {
        uint s = slot_resolve(slots, seqs, rows, tg.y, packed);
        if (s >= seqs || c0 >= width) return;
        bool any = false;
        for (uint r = 0u; r < rows; r++) {
            if (slots[r] == s) {
                any = true;
                break;
            }
        }
        if (!any) return;

        float4 tw[MT];
        cm_load_taps<MT>(w_raw, c0, taps, w_bf16, tw);

        ulong sbase = ulong(s) * ulong(hist_len) * ulong(width) + ulong(c0);
        float4 hist[MT];
        bool loaded = false;
        uint prev = 0xFFFFFFFFu;
        float4 last4 = float4(0.0f);

        for (uint r = 0u; r < rows; r++) {
            if (slots[r] != s) continue;
            uint pos = positions[r];
            if (!loaded) {
                loaded = true;
                if (pos == 0u) {
                    for (uint k = 0u; k < hist_len; k++) hist[k] = float4(0.0f);
                } else {
                    for (uint k = 0u; k < hist_len; k++) {
                        hist[k] = *(device const float4 *)(state + sbase + ulong(k) * ulong(width));
                    }
                }
            } else if (pos == 0u && prev != 0u) {
                for (uint k = 0u; k < hist_len; k++) hist[k] = float4(0.0f);
            }
            ulong at = ulong(r) * ulong(width) + ulong(c0);
            cm_emit_step<MT>(
                x, res, out, at, pos, prev, hist, tw, taps, dilation, hist_len,
                post_mode, post_scale, eps, rms_dim, io, last4);
        }
        if (write_keep && loaded) {
            for (uint k = 0u; k < hist_len; k++) {
                *(device float4 *)(keep + sbase + ulong(k) * ulong(width)) = hist[k];
            }
        }
        return;
    }

    if (mode == 0u) {
        if (c0 >= width) return;
        uint r0 = tg.y * CM_BR;
        if (r0 >= rows) return;
        uint r1 = min(rows, r0 + CM_BR);

        float4 tw[MT];
        cm_load_taps<MT>(w_raw, c0, taps, w_bf16, tw);

        uint cur_s = 0xFFFFFFFFu;
        uint prev = 0xFFFFFFFFu;
        float4 hist[MT];
        float4 last4 = float4(0.0f);

        for (uint r = r0; r < r1; r++) {
            uint s = slots[r];
            if (s >= seqs) continue;
            uint pos = positions[r];
            ulong at = ulong(r) * ulong(width) + ulong(c0);
            if (s != cur_s) {
                uint eff_r = r;
                cm_build_hist<MT>(x, slots, positions, state, s, r, c0, width, hist_len, x_bf16, false, hist, eff_r);
                float4 eff_cur = slot_load4(x, ulong(eff_r) * ulong(width) + ulong(c0), x_bf16);
                last4 = cm_step<MT>(eff_cur, hist, tw, taps, dilation, hist_len);
                float4 cur = (eff_r == r || (post_mode != 1u && post_mode != 2u))
                    ? eff_cur
                    : slot_load4(x, at, x_bf16);
                slot_store4(out, at, cm_post(last4, cur, res, at, post_mode, post_scale, eps, rms_dim, io), out_bf16);
                prev = pos;
                cur_s = s;
            } else {
                if (pos == 0u && prev != 0u) {
                    for (uint k = 0u; k < hist_len; k++) hist[k] = float4(0.0f);
                }
                cm_emit_step<MT>(
                    x, res, out, at, pos, prev, hist, tw, taps, dilation, hist_len,
                    post_mode, post_scale, eps, rms_dim, io, last4);
            }
        }
        return;
    }

    if (!write_keep) return;
    // Mode 1 writes each slot's final kept history.
    uint s = slot_resolve(slots, seqs, rows, tg.y, packed);
    if (s >= seqs) return;
    int my_last = -1;
    for (int r = int(rows) - 1 - int(tid); r >= 0; r -= int(tg_threads)) {
        if (slots[r] == s) {
            my_last = r;
            break;
        }
    }
    int sg_last = simd_max(my_last);
    uint n_sg = tg_threads >> 5u;
    if ((tid & 31u) == 0u) tg_last_sg[tid >> 5u] = sg_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r_last = -1;
    for (uint i = 0u; i < n_sg; i++) r_last = max(r_last, tg_last_sg[i]);
    if (r_last < 0 || c0 >= width) return;

    float4 hist[MT];
    uint eff_r = uint(r_last);
    cm_build_hist<MT>(x, slots, positions, state, s, uint(r_last), c0, width, hist_len, x_bf16, true, hist, eff_r);
    ulong sbase = ulong(s) * ulong(hist_len) * ulong(width) + ulong(c0);
    for (uint k = 0u; k < hist_len; k++) {
        *(device float4 *)(keep + sbase + ulong(k) * ulong(width)) = hist[k];
    }
}

#define CM_CONV_ENTRY(NAME, MT)                                                    \
kernel void NAME(                                                                  \
    device const uchar *x [[buffer(0)]],                                           \
    device const uchar *w_raw [[buffer(1)]],                                       \
    device const uint *slots [[buffer(2)]],                                        \
    device const uint *positions [[buffer(3)]],                                    \
    device const float *state [[buffer(4)]],                                       \
    device const uchar *res [[buffer(5)]],                                         \
    device uchar *out [[buffer(6)]],                                               \
    device float *keep [[buffer(7)]],                                              \
    constant uint &seqs [[buffer(8)]],                                             \
    constant uint &width [[buffer(9)]],                                            \
    constant uint &taps [[buffer(10)]],                                            \
    constant uint &dilation [[buffer(11)]],                                        \
    constant uint &rows [[buffer(12)]],                                            \
    constant uint &mode [[buffer(13)]],                                            \
    constant uint &flags [[buffer(14)]],                                           \
    constant float &post_scale [[buffer(15)]],                                     \
    constant float &eps [[buffer(16)]],                                            \
    uint2 tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                      \
    uint2 tg_threads [[threads_per_threadgroup]]) {                                \
    threadgroup int tg_last_sg[8];                                                 \
    threadgroup CmHistMeta sm;                                                     \
    cm_conv_body<MT>(                                                              \
        x, w_raw, slots, positions, state, res, out, keep, seqs, width, taps,      \
        dilation, rows, mode, flags, post_scale, eps,                              \
        tg, tid, tg_threads.x, tg_last_sg, sm);                                    \
}

CM_CONV_ENTRY(cm_conv_t4, 4u)
CM_CONV_ENTRY(cm_conv_rows, CM_MAX_TAPS)
