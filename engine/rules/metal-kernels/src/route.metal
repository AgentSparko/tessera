// tessera:safe_math
// Native Metal fused MoE router and small-width top-k kernels.

#include <metal_stdlib>

using namespace metal;

#ifndef ROUTE_MAX_K
#define ROUTE_MAX_K 32u
#endif
#ifndef ROUTE_PER_LANE
#define ROUTE_PER_LANE 8u
#endif
#ifndef ROUTE_WIDE_WARPS
#define ROUTE_WIDE_WARPS 8u
#endif
#ifndef ROUTE_WAVE512_WARPS
#define ROUTE_WAVE512_WARPS 4u
#endif

constant constexpr uint MR_WIDE_THREADS = ROUTE_WIDE_WARPS * 32u;
constant constexpr bool MR_CONTIG256 = (ROUTE_PER_LANE >= 8u) && (ROUTE_PER_LANE <= 64u);

static inline float mr_neg_inf() { return as_type<float>(0xff800000u); }
static inline float mr_pos_inf() { return as_type<float>(0x7f800000u); }
static inline float mr_nan() { return as_type<float>(0x7fc00000u); }

static inline float mr_from_bf16(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

static inline ushort mr_to_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return ushort((b >> 16u) | 0x0040u);
    uint lsb = (b >> 16u) & 1u;
    return ushort((b + 0x7fffu + lsb) >> 16u);
}

static inline float mr_round_bf16(float v) {
    return mr_from_bf16(mr_to_bf16(v));
}

static inline float mr_bias_at(device const uchar *bias, uint idx, uint bias_bf16) {
    return (bias_bf16 != 0u)
        ? mr_from_bf16(((device const ushort *)bias)[idx])
        : ((device const float *)bias)[idx];
}

static inline float mr_score_at(device const float *scores, ulong idx, uint scores_bf16) {
    return (scores_bf16 != 0u)
        ? mr_from_bf16(((device const ushort *)scores)[idx])
        : scores[idx];
}

static inline float mr_add_bias(
    float sc, device const uchar *bias, uint idx, uint bias_bf16, uint add_bf16) {
    float v = sc + mr_bias_at(bias, idx, bias_bf16);
    return (add_bf16 != 0u) ? mr_round_bf16(v) : v;
}

static inline void mr_store_gate(device float *out_gates, ulong idx, float v, uint out_bf16) {
    if (out_bf16 != 0u) ((device ushort *)out_gates)[idx] = mr_to_bf16(v);
    else out_gates[idx] = v;
}

static inline void mr_store_norm_gate(
    device float *out_gates, ulong idx, float sc, float sum, float route_scale,
    uint unit_bf16, uint out_bf16) {
    float g = (sum == 0.0f) ? 0.0f : (sc / sum);
    if (unit_bf16 != 0u) g = mr_round_bf16(g);
    mr_store_gate(out_gates, idx, g * route_scale, out_bf16);
}

static inline uint mr_f32_ord(float v) {
    uint b = as_type<uint>(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline bool mr_better(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

static inline void mr_wave_best(thread float &val, thread uint &idx) {
    #pragma unroll
    for (ushort mask = 16u; mask > 0u; mask >>= 1u) {
        float ov = simd_shuffle_xor(val, mask);
        uint oi = simd_shuffle_xor(idx, mask);
        if (mr_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

static inline void mr_emit_poison(
    device float *out_gates, device uint *out_ids, ulong out_base, uint lane,
    uint k, uint whole, uint write_ids, uint out_bf16) {
    if (lane < k) {
        if (write_ids != 0u) out_ids[out_base + lane] = whole;
        mr_store_gate(out_gates, out_base + lane, mr_nan(), out_bf16);
    }
}

static inline void mr_store_wave_gates(
    device float *out_gates, ulong out_base, uint lane, uint k, float my_sc,
    bool my_valid, float max_sc, float route_scale, uint route_mode,
    uint unit_bf16, uint out_bf16) {
    bool active = (lane < k) && (my_valid || route_mode == 2u);
    float w = active ? ((route_mode >= 2u) ? exp(my_sc - max_sc) : my_sc) : 0.0f;
    float sum = simd_sum(w);
    if (lane < k) {
        mr_store_norm_gate(
            out_gates, out_base + lane, w, sum, route_scale, unit_bf16, out_bf16);
    }
}

static inline ulong mr_pack_key(float v, uint idx, float neg_inf) {
    return (v > neg_inf)
        ? ((ulong(mr_f32_ord(v)) << 32u) | ulong(0xffffffffu - idx))
        : 0ul;
}

static inline void mr_shfl_max64(thread ulong &key, thread float &sc, ushort start_mask) {
    for (ushort mask = start_mask; mask > 0u; mask >>= 1u) {
        uint lo = uint(key);
        uint hi = uint(key >> 32u);
        uint olo = simd_shuffle_xor(lo, mask);
        uint ohi = simd_shuffle_xor(hi, mask);
        float osc = simd_shuffle_xor(sc, mask);
        ulong okey = (ulong(ohi) << 32u) | ulong(olo);
        if (okey > key) {
            key = okey;
            sc = osc;
        }
    }
}

template <uint SLOTS>
static inline void mr_strided_wave(
    device const float *scores, device const uchar *bias,
    device float *out_gates, device uint *out_ids,
    float route_scale, uint width, uint k, uint first, uint whole,
    uint has_bias, uint bias_bf16, uint route_mode, uint write_ids,
    uint scores_bf16, uint out_bf16, uint add_bf16, uint unit_bf16,
    ulong base, ulong out_base, uint lane) {
    float neg_inf = mr_neg_inf();
    float pos_inf = mr_pos_inf();
    float reg_val[SLOTS];
    bool lane_bad = false;
    #pragma unroll
    for (uint j = 0u; j < SLOTS; j++) {
        uint idx = j * 32u + lane;
        if (idx < width) {
            float sc = mr_score_at(scores, base + idx, scores_bf16);
            if (!(sc < pos_inf)) lane_bad = true;
            reg_val[j] = (has_bias != 0u) ? mr_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
        } else {
            reg_val[j] = neg_inf;
        }
    }
    if (route_mode == 3u && simd_any(lane_bad)) {
        mr_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    float my_sc = 0.0f, max_sc = neg_inf;
    bool my_valid = false;
    for (uint p = 0u; p < k; p++) {
        float bv = neg_inf;
        uint bi = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < SLOTS; j++) {
            uint idx = j * 32u + lane;
            float v = reg_val[j];
            if (v > neg_inf && mr_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        mr_wave_best(bv, bi);
        bool valid = (bi < width);
        if (valid && lane == (bi & 31u)) {
            uint win_slot = bi >> 5u;
            #pragma unroll
            for (uint j = 0u; j < SLOTS; j++) {
                if (j == win_slot) reg_val[j] = neg_inf;
            }
        }
        if (route_mode != 0u) {
            float wsc = !valid ? 0.0f : (has_bias == 0u) ? bv
                : simd_shuffle(
                    (lane == 0u) ? mr_score_at(scores, base + bi, scores_bf16) : 0.0f, 0u);
            if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
            if (lane == p) {
                my_valid = valid;
                my_sc = wsc;
            }
        }
        if (lane == 0u && write_ids != 0u) {
            out_ids[out_base + p] = valid ? (first + bi) : whole;
        }
    }
    if (route_mode != 0u) {
        mr_store_wave_gates(
            out_gates, out_base, lane, k, my_sc, my_valid, max_sc,
            route_scale, route_mode, unit_bf16, out_bf16);
    }
}

template <bool EXT_BF16>
static inline void mr_wave_body(
    device const float *scores, device const uchar *bias,
    device float *out_gates, device uint *out_ids,
    float route_scale, uint rows, uint width, uint k, uint first, uint whole,
    uint has_bias, uint bias_bf16, uint mode_flags, uint write_ids,
    uint row, uint lane) {
    if (row >= rows) return;
    uint scores_bf16 = EXT_BF16 ? ((mode_flags >> 8u) & 1u) : 0u;
    uint out_bf16 = EXT_BF16 ? ((mode_flags >> 9u) & 1u) : 0u;
    uint add_bf16 = EXT_BF16 ? ((mode_flags >> 10u) & 1u) : 0u;
    uint unit_bf16 = EXT_BF16 ? ((mode_flags >> 11u) & 1u) : 0u;
    uint route_mode = EXT_BF16 ? (mode_flags & 0xffu) : mode_flags;
    float neg_inf = mr_neg_inf();
    float pos_inf = mr_pos_inf();
    ulong base = ulong(row) * width;
    ulong out_base = ulong(row) * k;

    if (MR_CONTIG256 && width == 256u) {
        float reg_sc[8];
        uint reg_ord[8];
        uint idx_base = lane << 3u;
        uint cur_ord = 0u, cur_idx = 0xffffffffu, cur_slot = 0u, my_idx = whole;
        float cur_sc = 0.0f, my_sc = 0.0f, max_sc = neg_inf;
        bool lane_bad = false, my_valid = false;
        if (EXT_BF16 && scores_bf16 != 0u) {
            device const ushort *sp = ((device const ushort *)scores) + base + idx_base;
            #pragma unroll
            for (uint i = 0u; i < 8u; i++) reg_sc[i] = mr_from_bf16(sp[i]);
        } else {
            device const float *sp = scores + base + idx_base;
            float4 v0 = *(device const packed_float4 *)sp;
            float4 v1 = *(device const packed_float4 *)(sp + 4u);
            reg_sc[0] = v0.x; reg_sc[1] = v0.y; reg_sc[2] = v0.z; reg_sc[3] = v0.w;
            reg_sc[4] = v1.x; reg_sc[5] = v1.y; reg_sc[6] = v1.z; reg_sc[7] = v1.w;
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            uint idx = idx_base + j;
            float sc = reg_sc[j];
            if (!(sc < pos_inf)) lane_bad = true;
            float v = (has_bias != 0u) ? mr_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
            reg_ord[j] = (v > neg_inf) ? mr_f32_ord(v) : 0u;
            if (reg_ord[j] > cur_ord) {
                cur_ord = reg_ord[j];
                cur_idx = idx;
                cur_sc = sc;
                cur_slot = j;
            }
        }
        if (route_mode == 3u && simd_any(lane_bad)) {
            mr_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
            return;
        }
        for (uint p = 0u; p < k; p++) {
            uint max_ord = simd_max(cur_ord);
            bool valid = (max_ord != 0u);
            uint win_idx = valid
                ? simd_min((cur_ord == max_ord) ? cur_idx : 0xffffffffu)
                : 0xffffffffu;
            float win_sc = valid ? simd_shuffle(cur_sc, ushort(win_idx >> 3u)) : 0.0f;
            if (valid && cur_ord == max_ord && cur_idx == win_idx) {
                uint old_slot = cur_slot;
                cur_ord = 0u; cur_idx = 0xffffffffu; cur_sc = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) {
                    if (j == old_slot) reg_ord[j] = 0u;
                    if (reg_ord[j] > cur_ord) {
                        cur_ord = reg_ord[j];
                        cur_idx = idx_base + j;
                        cur_sc = reg_sc[j];
                        cur_slot = j;
                    }
                }
            }
            if ((valid || route_mode == 2u) && win_sc > max_sc) max_sc = win_sc;
            if (lane == p) {
                my_valid = valid;
                my_sc = win_sc;
                my_idx = valid ? (first + win_idx) : whole;
            }
        }
        if (write_ids != 0u && lane < k) out_ids[out_base + lane] = my_idx;
        if (route_mode != 0u) {
            mr_store_wave_gates(
                out_gates, out_base, lane, k, my_sc, my_valid, max_sc,
                route_scale, route_mode, unit_bf16, out_bf16);
        }
        return;
    }

    mr_strided_wave<ROUTE_PER_LANE>(
        scores, bias, out_gates, out_ids, route_scale, width, k, first, whole,
        has_bias, bias_bf16, route_mode, write_ids, scores_bf16, out_bf16,
        add_bf16, unit_bf16, base, out_base, lane);
}

#define MR_PARAMS                                                                   \
    device const float *scores [[buffer(0)]], device const uchar *bias [[buffer(1)]], \
    device float *out_gates [[buffer(2)]], device uint *out_ids [[buffer(3)]],      \
    constant float &route_scale [[buffer(4)]], constant uint &rows [[buffer(5)]],   \
    constant uint &width [[buffer(6)]], constant uint &k [[buffer(7)]],             \
    constant uint &first [[buffer(8)]], constant uint &whole [[buffer(9)]],         \
    constant uint &has_bias [[buffer(10)]], constant uint &bias_bf16 [[buffer(11)]],\
    constant uint &mode_flags [[buffer(12)]], constant uint &write_ids [[buffer(13)]]

kernel void metal_route_wave(
    MR_PARAMS,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mr_wave_body<false>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole,
        has_bias, bias_bf16, mode_flags, write_ids, tg, tid);
}

kernel void metal_route_wave_bf16(
    MR_PARAMS,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mr_wave_body<true>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole,
        has_bias, bias_bf16, mode_flags, write_ids, tg, tid);
}

// 1-wave/row or 4-wave/row fused router for 256 < width <= 512.
kernel void metal_route_wave512(
    MR_PARAMS,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]], uint grid_x [[threadgroups_per_grid]]) {
    threadgroup ulong sm_k[4][ROUTE_MAX_K];
    threadgroup float sm_s[4][ROUTE_MAX_K];
    threadgroup uint sm_nan[4];
    uint scores_bf16 = (mode_flags >> 8u) & 1u;
    uint out_bf16 = (mode_flags >> 9u) & 1u;
    uint add_bf16 = (mode_flags >> 10u) & 1u;
    uint unit_bf16 = (mode_flags >> 11u) & 1u;
    uint route_mode = mode_flags & 0xffu;
    uint n_warps = tgsz >> 5u;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    float neg_inf = mr_neg_inf();
    float pos_inf = mr_pos_inf();

    bool fast512 = (width == 512u) && (scores_bf16 != 0u) && (has_bias == 0u);
    if (!fast512 && grid_x == rows && n_warps == 4u && k <= ROUTE_MAX_K) {
        if (tg >= rows) return;
        ulong base = ulong(tg) * width;
        ulong rk[4];
        float rs[4];
        bool lane_bad = false;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + (j << 7u);
            if (idx < width) {
                float sc = mr_score_at(scores, base + idx, scores_bf16);
                if (!(sc < pos_inf)) lane_bad = true;
                float v = (has_bias != 0u)
                    ? mr_add_bias(sc, bias, idx, bias_bf16, add_bf16)
                    : sc;
                rk[j] = mr_pack_key(v, idx, neg_inf);
                rs[j] = sc;
            } else {
                rk[j] = 0ul;
                rs[j] = 0.0f;
            }
        }
        bool w_bad = simd_any(lane_bad);
        if (lane == 0u) sm_nan[warp] = w_bad ? 1u : 0u;
        #define MR_SWAP(a, b) if (rk[b] > rk[a]) { \
            ulong tk = rk[a]; rk[a] = rk[b]; rk[b] = tk; \
            float ts = rs[a]; rs[a] = rs[b]; rs[b] = ts; \
        }
        MR_SWAP(0, 1); MR_SWAP(2, 3); MR_SWAP(0, 2); MR_SWAP(1, 3); MR_SWAP(1, 2);
        #undef MR_SWAP
        uint head = 0u;
        for (uint p = 0u; p < k; p++) {
            ulong bk = (head == 0u) ? rk[0] : (head == 1u) ? rk[1]
                : (head == 2u) ? rk[2] : (head == 3u) ? rk[3] : 0ul;
            float bs = (head == 0u) ? rs[0] : (head == 1u) ? rs[1]
                : (head == 2u) ? rs[2] : (head == 3u) ? rs[3] : 0.0f;
            ulong mk = bk;
            float ms = bs;
            mr_shfl_max64(mk, ms, 16u);
            if (bk == mk && mk != 0ul) head++;
            if (lane == 0u) {
                sm_k[warp][p] = mk;
                sm_s[warp][p] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp != 0u) return;
        ulong out_base = ulong(tg) * k;
        if (route_mode == 3u && (sm_nan[0] | sm_nan[1] | sm_nan[2] | sm_nan[3]) != 0u) {
            mr_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
            return;
        }
        uint ptr = 0u;
        float my_sc = 0.0f, max_sc = neg_inf;
        bool my_valid = false;
        for (uint p = 0u; p < k; p++) {
            ulong ck = (lane < 4u && ptr < k) ? sm_k[lane][ptr] : 0ul;
            float cs = (lane < 4u && ptr < k) ? sm_s[lane][ptr] : 0.0f;
            ulong mk = ck;
            float ms = cs;
            mr_shfl_max64(mk, ms, 2u);
            if (lane < 4u && ck == mk && mk != 0ul) ptr++;
            bool valid = (simd_shuffle((mk != 0ul) ? 1.0f : 0.0f, 0u) != 0.0f);
            float wsc = simd_shuffle((mk != 0ul) ? ms : 0.0f, 0u);
            if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
            if (lane == p) {
                my_valid = valid;
                my_sc = wsc;
            }
            uint bi = (mk != 0ul) ? (0xffffffffu - uint(mk)) : 0xffffffffu;
            if (lane == 0u && write_ids != 0u) {
                out_ids[out_base + p] = (bi < width) ? (first + bi) : whole;
            }
        }
        if (route_mode != 0u) {
            mr_store_wave_gates(
                out_gates, out_base, lane, k, my_sc, my_valid, max_sc,
                route_scale, route_mode, unit_bf16, out_bf16);
        }
        return;
    }

    uint row = tg * ROUTE_WAVE512_WARPS + warp;
    if (row >= rows) return;
    mr_strided_wave<16u>(
        scores, bias, out_gates, out_ids, route_scale, width, k, first, whole,
        has_bias, bias_bf16, route_mode, write_ids, scores_bf16, out_bf16,
        add_bf16, unit_bf16, ulong(row) * width, ulong(row) * k, lane);
}

template <bool EXT_BF16>
static inline void mr_wide_body(
    device const float *scores, device const uchar *bias,
    device float *out_gates, device uint *out_ids,
    float route_scale, uint rows, uint width, uint k, uint first, uint whole,
    uint has_bias, uint bias_bf16, uint mode_flags, uint write_ids,
    uint row, uint tid,
    threadgroup float *sm_v, threadgroup float *sm_sc,
    threadgroup uint *sm_i, threadgroup uint *sm_nan, threadgroup uint *sm_pick) {
    if (row >= rows) return;
    uint scores_bf16 = EXT_BF16 ? ((mode_flags >> 8u) & 1u) : 0u;
    uint out_bf16 = EXT_BF16 ? ((mode_flags >> 9u) & 1u) : 0u;
    uint add_bf16 = EXT_BF16 ? ((mode_flags >> 10u) & 1u) : 0u;
    uint unit_bf16 = EXT_BF16 ? ((mode_flags >> 11u) & 1u) : 0u;
    uint route_mode = EXT_BF16 ? (mode_flags & 0xffu) : mode_flags;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    float neg_inf = mr_neg_inf();
    float pos_inf = mr_pos_inf();
    ulong base = ulong(row) * width;

    for (uint p = 0u; p < k; p++) {
        float bv = neg_inf;
        uint bi = 0xffffffffu;
        bool lane_bad = false;
        for (uint idx = tid; idx < width; idx += MR_WIDE_THREADS) {
            bool used = false;
            for (uint prev = 0u; prev < p; prev++) {
                if (sm_pick[prev] == idx) { used = true; break; }
            }
            if (!used) {
                float sc = EXT_BF16
                    ? mr_score_at(scores, base + idx, scores_bf16)
                    : scores[base + idx];
                if (p == 0u && !(sc < pos_inf)) lane_bad = true;
                float v = sc;
                if (has_bias != 0u) {
                    v = EXT_BF16
                        ? mr_add_bias(sc, bias, idx, bias_bf16, add_bf16)
                        : (sc + mr_bias_at(bias, idx, bias_bf16));
                }
                if (v > neg_inf && mr_better(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
        }
        bool w_bad = (p == 0u) && simd_any(lane_bad);
        mr_wave_best(bv, bi);
        if (lane == 0u) {
            sm_v[warp] = bv;
            sm_i[warp] = bi;
            if (p == 0u) sm_nan[warp] = w_bad ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float wv = (lane < ROUTE_WIDE_WARPS) ? sm_v[lane] : neg_inf;
            uint wi = (lane < ROUTE_WIDE_WARPS) ? sm_i[lane] : 0xffffffffu;
            mr_wave_best(wv, wi);
            if (lane == 0u) {
                sm_pick[p] = wi;
                sm_sc[p] = (wi < width)
                    ? (EXT_BF16 ? mr_score_at(scores, base + wi, scores_bf16) : scores[base + wi])
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && route_mode != 0u) {
        bool poison = false;
        if (route_mode == 3u) {
            for (uint w = 0u; w < ROUTE_WIDE_WARPS; w++) poison |= (sm_nan[w] != 0u);
        }
        float sum = 0.0f;
        if (poison) {
            for (uint p = 0u; p < k; p++) {
                sm_pick[p] = width;
                sm_sc[p] = mr_nan();
            }
            sum = 1.0f;
        } else if (route_mode >= 2u) {
            float mx = neg_inf;
            for (uint p = 0u; p < k; p++) {
                if ((sm_pick[p] < width || route_mode == 2u) && sm_sc[p] > mx) mx = sm_sc[p];
            }
            for (uint p = 0u; p < k; p++) {
                float w = (sm_pick[p] < width || route_mode == 2u) ? exp(sm_sc[p] - mx) : 0.0f;
                sm_sc[p] = w;
                sum += w;
            }
        } else {
            for (uint p = 0u; p < k; p++) sum += sm_sc[p];
        }
        sm_v[0] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < k) {
        ulong out_base = ulong(row) * k;
        uint wi = sm_pick[tid];
        if (write_ids != 0u) out_ids[out_base + tid] = (wi < width) ? (first + wi) : whole;
        if (route_mode != 0u) {
            if (EXT_BF16) {
                mr_store_norm_gate(
                    out_gates, out_base + tid, sm_sc[tid], sm_v[0],
                    route_scale, unit_bf16, out_bf16);
            } else {
                out_gates[out_base + tid] = ((sm_v[0] == 0.0f) ? 0.0f : (sm_sc[tid] / sm_v[0])) * route_scale;
            }
        }
    }
}

kernel void metal_route_wide(
    MR_PARAMS,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_v[ROUTE_WIDE_WARPS], sm_sc[ROUTE_MAX_K];
    threadgroup uint sm_i[ROUTE_WIDE_WARPS], sm_nan[ROUTE_WIDE_WARPS], sm_pick[ROUTE_MAX_K];
    mr_wide_body<false>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole,
        has_bias, bias_bf16, mode_flags, write_ids, tg, tid, sm_v, sm_sc, sm_i, sm_nan, sm_pick);
}

kernel void metal_route_wide_bf16(
    MR_PARAMS,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_v[ROUTE_WIDE_WARPS], sm_sc[ROUTE_MAX_K];
    threadgroup uint sm_i[ROUTE_WIDE_WARPS], sm_nan[ROUTE_WIDE_WARPS], sm_pick[ROUTE_MAX_K];
    mr_wide_body<true>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole,
        has_bias, bias_bf16, mode_flags, write_ids, tg, tid, sm_v, sm_sc, sm_i, sm_nan, sm_pick);
}
