constant uint TCM_THREADS = 128u;
constant uint TCM_MAX_NODES = 64u;
constant uint TCM_MAX_HIST = 8u;

#define TCM_KERNEL_ARGS                                                            \
    device const uchar *x [[buffer(0)]], device const uchar *w_raw [[buffer(1)]],  \
    device const uint *slots [[buffer(2)]],                                        \
    device const uint *positions [[buffer(3)]],                                    \
    device const uint *parents [[buffer(4)]],                                      \
    device const float *state [[buffer(5)]], device uchar *out [[buffer(6)]],      \
    device float *keep [[buffer(7)]], constant uint &seqs [[buffer(8)]],           \
    constant uint &rows [[buffer(9)]], constant uint &max_rows [[buffer(10)]],     \
    constant uint &width [[buffer(11)]], constant uint &taps [[buffer(12)]],       \
    constant uint &flags [[buffer(13)]], constant float &post_scale [[buffer(14)]],\
    constant float &eps [[buffer(15)]]

struct TcmPlan {
    ulong active;
    ulong zero_mask;
    uint last_r;
    uchar lag_src[TCM_MAX_NODES][TCM_MAX_HIST];
    uchar keep_src[TCM_MAX_HIST];
};

static inline void tcm_plan_tree(
    device const uint *slots, device const uint *positions, device const uint *parents,
    uint s, uint seqs, uint lim, uint hist, threadgroup TcmPlan &pl) {
    ulong active = 0ull;
    ulong zero_mask = 0ull;
    uint last_r = 0xFFFFFFFFu;
    for (uint r = 0u; r < lim; r++) {
        uint rs = slots[r];
        if (rs != s) {
            if (s == 0u && rs >= seqs) zero_mask |= (1ull << r);
            continue;
        }
        uint p = parents[r];
        if (p == 0xFFFFFFFFu || (p < r && ((active >> p) & 1ull) != 0ull)) {
            active |= (1ull << r);
            last_r = r;
            uint cur = r, in_tree = 1u, root_pos = 0u, live_off = 0u;
            for (uint lag = 1u; lag <= hist; lag++) {
                uchar src = 255u;
                if (in_tree != 0u) {
                    uint pp = parents[cur];
                    if (pp < cur) {
                        cur = pp;
                        src = uchar(cur);
                    } else {
                        in_tree = 0u;
                        root_pos = positions[cur];
                    }
                }
                if (in_tree == 0u) {
                    live_off++;
                    if (root_pos != 0u) {
                        src = uchar(128u + (hist - live_off));
                    }
                }
                pl.lag_src[r][hist - lag] = src;
            }
        } else {
            zero_mask |= (1ull << r);
        }
    }
    pl.active = active;
    pl.zero_mask = zero_mask;
    pl.last_r = last_r;
    if (last_r != 0xFFFFFFFFu) {
        for (uint k = 0u; k < hist; k++) {
            pl.keep_src[k] = (k + 1u < hist) ? pl.lag_src[last_r][k + 1u] : uchar(last_r);
        }
    }
}

static inline float4 tcm_tap4(device const uchar *w_raw, uint c0, uint taps, uint j, uint w_bf) {
    return float4(
        slot_load1(w_raw, ulong(c0 + 0u) * ulong(taps) + ulong(j), w_bf),
        slot_load1(w_raw, ulong(c0 + 1u) * ulong(taps) + ulong(j), w_bf),
        slot_load1(w_raw, ulong(c0 + 2u) * ulong(taps) + ulong(j), w_bf),
        slot_load1(w_raw, ulong(c0 + 3u) * ulong(taps) + ulong(j), w_bf));
}

static inline float4 tcm_src4(
    uchar src, device const uchar *x, device const float *state,
    ulong st_base, uint c0, uint width, uint x_bf) {
    if (src < 64u) return slot_load4(x, ulong(src) * ulong(width) + ulong(c0), x_bf);
    if (src == 255u) return float4(0.0f);
    return *(device const float4 *)(state + st_base + ulong(src - 128u) * ulong(width));
}

static inline float4 tcm_post4(
    float4 y, uint post_mode, float post_scale, float eps, uint rms_dim, uint io) {
    if (post_mode == 0u) return y;
    if ((io & 8u) != 0u) y = slot_round_bf16_4(y);
    y = y / (1.0f + exp(-y));
    if (post_mode == 4u) return y;
    if ((io & 16u) != 0u) y = slot_round_bf16_4(y);
    float ss = dot(y, y);
    for (uint off = rms_dim >> 3u; off > 0u; off >>= 1u) {
        ss += simd_shuffle_xor(ss, ushort(off));
    }
    y *= rsqrt(ss / float(rms_dim) + eps);
    if ((io & 32u) != 0u) y = slot_round_bf16_4(y);
    return (post_scale != 1.0f) ? (y * post_scale) : y;
}

static inline bool tcm_begin(
    device const uint *slots, device const uint *positions, device const uint *parents,
    uint s, uint seqs, uint rows, uint max_rows, uint hist, uint tid,
    threadgroup TcmPlan &pl) {
    uint lim = min(min(rows, max_rows), TCM_MAX_NODES);
    if (s >= seqs || lim == 0u || hist == 0u || hist > TCM_MAX_HIST) return false;
    if (tid == 0u) {
        tcm_plan_tree(slots, positions, parents, s, seqs, lim, hist, pl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

kernel void tcm_tree_v4(
    TCM_KERNEL_ARGS,
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup TcmPlan pl;
    threadgroup float4 s_keep[TCM_MAX_HIST][TCM_THREADS];

    uint hist = taps - 1u;
    uint s = tg.y;
    if (!tcm_begin(slots, positions, parents, s, seqs, rows, max_rows, hist, tid, pl)) return;

    uint c0 = (tg.x * TCM_THREADS + tid) * 4u;
    if (c0 >= width) return;

    uint io = flags & 63u;
    uint x_bf = io & 1u, out_bf = (io >> 2u) & 1u;
    uint w_bf = (flags >> 6u) & 1u;
    uint store = (flags >> 7u) & 1u;
    uint skip_out = (flags >> 8u) & 1u;
    uint rms_dim = (flags >> 9u) & 255u;
    uint post_mode = (flags >> 17u) & 7u;

    ulong zm = pl.zero_mask;
    if (zm != 0ull && skip_out == 0u) {
        while (zm != 0ull) {
            uint zr = uint(ctz(zm));
            zm &= zm - 1ull;
            slot_store4(out, ulong(zr) * ulong(width) + ulong(c0), float4(0.0f), out_bf);
        }
    }

    ulong active = pl.active;
    if (active == 0ull) return;
    ulong st_base = ulong(s) * ulong(hist) * ulong(width) + ulong(c0);

    if (skip_out == 0u) {
        if (taps == 4u) {
            float4 r0 = slot_load4(w_raw, ulong(c0 + 0u) * 4ull, w_bf);
            float4 r1 = slot_load4(w_raw, ulong(c0 + 1u) * 4ull, w_bf);
            float4 r2 = slot_load4(w_raw, ulong(c0 + 2u) * 4ull, w_bf);
            float4 r3 = slot_load4(w_raw, ulong(c0 + 3u) * 4ull, w_bf);
            float4 tw0 = float4(r0.x, r1.x, r2.x, r3.x);
            float4 tw1 = float4(r0.y, r1.y, r2.y, r3.y);
            float4 tw2 = float4(r0.z, r1.z, r2.z, r3.z);
            float4 tw3 = float4(r0.w, r1.w, r2.w, r3.w);
            ulong act = active;
            while (act != 0ull) {
                uint r = uint(ctz(act));
                act &= act - 1ull;
                ulong at = ulong(r) * ulong(width) + ulong(c0);
                float4 cur = slot_load4(x, at, x_bf);
                float4 h0 = tcm_src4(pl.lag_src[r][0], x, state, st_base, c0, width, x_bf);
                float4 h1 = tcm_src4(pl.lag_src[r][1], x, state, st_base, c0, width, x_bf);
                float4 h2 = tcm_src4(pl.lag_src[r][2], x, state, st_base, c0, width, x_bf);
                float4 sum = fma(h0, tw0, fma(h1, tw1, fma(h2, tw2, cur * tw3)));
                float4 y = tcm_post4(sum, post_mode, post_scale, eps, rms_dim, io);
                slot_store4(out, at, y, out_bf);
            }
        } else {
            float4 tw_cur = tcm_tap4(w_raw, c0, taps, hist, w_bf);
            ulong act = active;
            while (act != 0ull) {
                uint r = uint(ctz(act));
                act &= act - 1ull;
                ulong at = ulong(r) * ulong(width) + ulong(c0);
                float4 sum = slot_load4(x, at, x_bf) * tw_cur;
                for (uint j = 0u; j < hist; j++) {
                    float4 hj = tcm_src4(pl.lag_src[r][j], x, state, st_base, c0, width, x_bf);
                    sum = fma(hj, tcm_tap4(w_raw, c0, taps, j, w_bf), sum);
                }
                float4 y = tcm_post4(sum, post_mode, post_scale, eps, rms_dim, io);
                slot_store4(out, at, y, out_bf);
            }
        }
    }

    if (store != 0u && pl.last_r != 0xFFFFFFFFu) {
        for (uint k = 0u; k < hist; k++) {
            s_keep[k][tid] = tcm_src4(pl.keep_src[k], x, state, st_base, c0, width, x_bf);
        }
        for (uint k = 0u; k < hist; k++) {
            *(device float4 *)(keep + st_base + ulong(k) * ulong(width)) = s_keep[k][tid];
        }
    }
}

kernel void tcm_tree_s1(
    TCM_KERNEL_ARGS,
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup TcmPlan pl;
    threadgroup float s_keep[TCM_MAX_HIST][TCM_THREADS];

    uint hist = taps - 1u;
    uint s = tg.y;
    if (!tcm_begin(slots, positions, parents, s, seqs, rows, max_rows, hist, tid, pl)) return;

    uint c = tg.x * TCM_THREADS + tid;
    if (c >= width) return;

    uint io = flags & 63u;
    uint x_bf = io & 1u, out_bf = (io >> 2u) & 1u;
    uint w_bf = (flags >> 6u) & 1u;
    uint store = (flags >> 7u) & 1u;
    uint skip_out = (flags >> 8u) & 1u;
    uint post_mode = (flags >> 17u) & 7u;

    ulong zm = pl.zero_mask;
    if (zm != 0ull && skip_out == 0u) {
        while (zm != 0ull) {
            uint zr = uint(ctz(zm));
            zm &= zm - 1ull;
            slot_store1(out, ulong(zr) * ulong(width) + ulong(c), 0.0f, out_bf);
        }
    }

    ulong active = pl.active;
    if (active == 0ull) return;
    ulong st_base = ulong(s) * ulong(hist) * ulong(width) + ulong(c);
    ulong w_base = ulong(c) * ulong(taps);

    if (skip_out == 0u) {
        float w_cur = slot_load1(w_raw, w_base + ulong(hist), w_bf);
        ulong act = active;
        while (act != 0ull) {
            uint r = uint(ctz(act));
            act &= act - 1ull;
            ulong at = ulong(r) * ulong(width) + ulong(c);
            float sum = slot_load1(x, at, x_bf) * w_cur;
            for (uint j = 0u; j < hist; j++) {
                uchar src = pl.lag_src[r][j];
                float v = (src < 64u) ? slot_load1(x, ulong(src) * ulong(width) + ulong(c), x_bf)
                    : (src == 255u) ? 0.0f
                    : state[st_base + ulong(src - 128u) * ulong(width)];
                sum = fma(v, slot_load1(w_raw, w_base + ulong(j), w_bf), sum);
            }
            if (post_mode == 4u) {
                if ((io & 8u) != 0u) sum = as_type<float>(uint(slot_to_bf16(sum)) << 16u);
                sum = sum / (1.0f + exp(-sum));
            }
            slot_store1(out, at, sum, out_bf);
        }
    }

    if (store != 0u && pl.last_r != 0xFFFFFFFFu) {
        for (uint k = 0u; k < hist; k++) {
            uchar src = pl.keep_src[k];
            s_keep[k][tid] = (src < 64u) ? slot_load1(x, ulong(src) * ulong(width) + ulong(c), x_bf)
                : (src == 255u) ? 0.0f
                : state[st_base + ulong(src - 128u) * ulong(width)];
        }
        for (uint k = 0u; k < hist; k++) {
            keep[st_base + ulong(k) * ulong(width)] = s_keep[k][tid];
        }
    }
}
