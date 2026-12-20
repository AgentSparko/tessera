// Wave32 CUDA and HIP fused MoE router and top-k kernels.

#include <tessera/1/core>

using namespace tessera;

// The rule defines TESSERA_LANES and each ROUTE_ name here.
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

constexpr u32 ROUTE_WIDE_THREADS = ROUTE_WIDE_WARPS * 32u;

// Value of `v` held by `lane` in this wave.
TESSERA_FN float route_lane(float v, u32 lane) {
#if defined(TESSERA_CUDA)
    return __shfl_sync(0xffffffffu, v, static_cast<int>(lane));
#else
    return __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(int(lane << 2u), __builtin_bit_cast(int, v)));
#endif
}

TESSERA_FN float route_neg_inf() { return __uint_as_float(0xff800000u); }
TESSERA_FN float route_pos_inf() { return __uint_as_float(0x7f800000u); }
TESSERA_FN float route_nan() { return __uint_as_float(0x7fc00000u); }

TESSERA_FN float route_bias_at(const u8* bias, u32 idx, u32 bias_bf16) {
    return (bias_bf16 != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx])
                             : reinterpret_cast<const float*>(bias)[idx];
}

TESSERA_FN float route_score_at(const float* scores, u64 idx, u32 scores_bf16) {
    return (scores_bf16 != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(scores)[idx])
                               : scores[idx];
}

TESSERA_FN float route_add_bias(float sc, const u8* bias, u32 idx, u32 bias_bf16, u32 add_bf16) {
    float v = sc + route_bias_at(bias, idx, bias_bf16);
    return (add_bf16 != 0u) ? prim::round_bf16(v) : v;
}

TESSERA_FN void route_store_gate(float* out_gates, u64 idx, float v, u32 out_bf16) {
    if (out_bf16 != 0u) reinterpret_cast<u16*>(out_gates)[idx] = prim::to_bf16(v);
    else out_gates[idx] = v;
}

TESSERA_FN void route_store_norm_gate(
    float* out_gates, u64 idx, float sc, float sum, float route_scale, u32 unit_bf16, u32 out_bf16) {
    float g = (sum == 0.0f) ? 0.0f : (sc / sum);
    if (unit_bf16 != 0u) g = prim::round_bf16(g);
    route_store_gate(out_gates, idx, g * route_scale, out_bf16);
}

TESSERA_FN float route_warp_sum_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
#else
        v += __shfl_xor(v, mask);
#endif
    }
    return v;
}

template <bool IS_MIN>
TESSERA_FN u32 route_warp_ext_u32(u32 v) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return IS_MIN ? __reduce_min_sync(0xffffffffu, v) : __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        u32 o = __shfl_xor_sync(0xffffffffu, v, mask);
#else
        u32 o = __shfl_xor(v, mask);
#endif
        if (IS_MIN ? (o < v) : (o > v)) v = o;
    }
    return v;
#endif
}

TESSERA_FN u32 route_f32_ord(float v) {
    u32 b = __float_as_uint(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

TESSERA_FN bool route_warp_any(bool p) {
#if defined(TESSERA_CUDA)
    return __any_sync(0xffffffffu, p);
#else
    return route_warp_ext_u32<false>(p ? 1u : 0u) != 0u;
#endif
}

TESSERA_FN void route_emit_poison(
    float* out_gates, u32* out_ids, u64 out_base, u32 lane, u32 k, u32 whole, u32 write_ids,
    u32 out_bf16) {
    if (lane < k) {
        if (write_ids != 0u) out_ids[out_base + lane] = whole;
        route_store_gate(out_gates, out_base + lane, route_nan(), out_bf16);
    }
}

TESSERA_FN u32 route_pack_bf16_key(u32 b, u32 idx) {
    bool bad = ((b & 0x7fffu) > 0x7f80u) || (b == 0xff80u);
    if (b == 0x8000u) b = 0u;
    u32 ord = (b & 0x8000u) ? ((~b) & 0xffffu) : (b | 0x8000u);
    return bad ? 0u : ((ord << 16u) | (0xffffu - idx));
}

TESSERA_FN float route_unpack_bf16_val(u32 key) {
    u32 ord = key >> 16u;
    u32 b = (ord & 0x8000u) ? (ord & 0x7fffu) : ((~ord) & 0xffffu);
    return prim::from_bf16(u16(b));
}

TESSERA_FN void route_store_wave_gates(
    float* out_gates, u64 out_base, u32 lane, u32 k, float my_sc, bool my_valid,
    float max_sc, float route_scale, u32 route_mode, u32 unit_bf16, u32 out_bf16) {
    bool active = (lane < k) && (my_valid || route_mode == 2u);
    float w = active ? ((route_mode >= 2u) ? expf(my_sc - max_sc) : my_sc) : 0.0f;
    float sum = route_warp_sum_f32(w);
    if (lane < k) route_store_norm_gate(out_gates, out_base + lane, w, sum, route_scale, unit_bf16, out_bf16);
}

TESSERA_FN bool route_better(float av, u32 ai, float bv, u32 bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Reduces (val, idx) across a wave32 with lowest-index tie break.
TESSERA_FN void route_wave_best(float& val, u32& idx) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        float ov = __shfl_xor_sync(0xffffffffu, val, mask);
        u32 oi = __shfl_xor_sync(0xffffffffu, idx, mask);
#else
        float ov = prim::wave_xor_f32(val, static_cast<u32>(mask));
        u32 oi = prim::wave_xor_u32(idx, static_cast<u32>(mask));
#endif
        if (route_better(ov, oi, val, idx)) { val = ov; idx = oi; }
    }
}

}  // namespace

// Shared kernel parameter list for all router entry points.
#define ROUTE_PARAMS                                                     \
    const float* scores, const u8* bias, float* out_gates, u32* out_ids, \
    float route_scale, u32 rows, u32 width, u32 k, u32 first, u32 whole, \
    u32 has_bias, u32 bias_bf16, u32 route_mode, u32 write_ids

namespace {

template <u32 N_U4>
TESSERA_FN void route_fast_bf16(const float* scores, float* out_gates, u32* out_ids, float route_scale, u32 k, u32 first,
    u32 whole, u32 route_mode, u32 write_ids, u32 unit_bf16, u32 out_bf16, u64 base, u64 out_base, u32 lane) {
    constexpr u32 N_EL = N_U4 * 8u;
    const u16* s16 = reinterpret_cast<const u16*>(scores) + base;
    u32 rk[N_EL], top1 = 0u, top2 = 0u;
    bool lane_bad = false, my_valid = false;
#pragma unroll
    for (u32 h = 0u; h < N_U4; h++) {
        u32 off = (h << 8u) + (lane << 3u);
        uint4 v = *reinterpret_cast<const uint4*>(s16 + off);
        u32 words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            u32 idx0 = off + (w << 1u), b0 = words[w] & 0xffffu, b1 = words[w] >> 16u;
            if ((b0 != 0xff80u && (b0 & 0x7fffu) >= 0x7f80u) || (b1 != 0xff80u && (b1 & 0x7fffu) >= 0x7f80u)) lane_bad = true;
            u32 k0 = route_pack_bf16_key(b0, idx0), k1 = route_pack_bf16_key(b1, idx0 + 1u);
            rk[(h << 3u) + (w << 1u)] = k0; rk[(h << 3u) + (w << 1u) + 1u] = k1;
            u32 hi = (k0 > k1) ? k0 : k1, lo = (k0 > k1) ? k1 : k0;
            if (hi > top1) { top2 = (top1 > lo) ? top1 : lo; top1 = hi; }
            else if (hi > top2) top2 = hi;
        }
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) return route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
    u32 cur = top1, wins = 0u, my_idx = whole;
    float my_sc = 0.0f, max_sc = 0.0f;
    for (u32 p = 0u; p < k; p++) {
        u32 win = route_warp_ext_u32<false>(cur);
        if (cur == win && win != 0u) {
            if (wins == 0u) cur = top2;
            else {
                u32 nc = 0u;
#pragma unroll
                for (u32 j = 0u; j < N_EL; j++) if (rk[j] < win && rk[j] > nc) nc = rk[j];
                cur = nc;
            }
            wins++;
        }
        bool valid = (win != 0u);
        float wval = valid ? route_unpack_bf16_val(win) : 0.0f;
        if (p == 0u) max_sc = wval;
        else if (route_mode == 2u && !valid && 0.0f > max_sc) max_sc = 0.0f;
        if (lane == p) { my_valid = valid; my_sc = wval; my_idx = valid ? (first + (0xffffu - (win & 0xffffu))) : whole; }
    }
    // Reload a zero winner to keep its sign bit.
    if constexpr (N_U4 == 1u) if (my_valid && my_sc == 0.0f) my_sc = prim::from_bf16(s16[my_idx - first]);
    if (write_ids != 0u && lane < k) out_ids[out_base + lane] = my_idx;
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

// Slot counts that take the contiguous width-256 path.
constexpr bool ROUTE_CONTIG = (ROUTE_PER_LANE >= 8u) && (ROUTE_PER_LANE <= 64u);


template <bool EXT_BF16>
TESSERA_FN void route_wave_body(ROUTE_PARAMS) {
    u32 scores_bf16 = 0u, out_bf16 = 0u, add_bf16 = 0u, unit_bf16 = 0u;
    if constexpr (EXT_BF16) {
        scores_bf16 = (route_mode >> 8u) & 1u; out_bf16 = (route_mode >> 9u) & 1u;
        add_bf16 = (route_mode >> 10u) & 1u; unit_bf16 = (route_mode >> 11u) & 1u;
        route_mode &= 0xffu;
    }
    u32 row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width, out_base = u64(row) * k;
    if constexpr (ROUTE_CONTIG) if (width == 256u && (reinterpret_cast<u64>(scores) & 15u) == 0u) {
        if (EXT_BF16 && scores_bf16 != 0u && has_bias == 0u)
            return route_fast_bf16<1u>(scores, out_gates, out_ids, route_scale, k, first, whole, route_mode, write_ids, unit_bf16, out_bf16, base, out_base, lane);
        float reg_sc[8], cur_sc = 0.0f, my_sc = 0.0f, max_sc = neg_inf;
        u32 reg_ord[8], cur_ord = 0u, cur_idx = 0xffffffffu, cur_slot = 0u, idx_base = lane << 3u, my_idx = whole;
        bool lane_bad = false, my_valid = false;
        if (EXT_BF16 && scores_bf16 != 0u) {
            uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(scores) + base + idx_base);
            u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) reg_sc[i] = prim::from_bf16(u16(w[i >> 1u] >> ((i & 1u) << 4u)));
        } else {
            float4 v[2] = {*reinterpret_cast<const float4*>(scores + base + idx_base), *reinterpret_cast<const float4*>(scores + base + idx_base + 4u)};
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) reg_sc[i] = reinterpret_cast<const float*>(v)[i];
        }
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            u32 idx = idx_base + j;
            float sc = reg_sc[j];
            if (!(sc < route_pos_inf())) lane_bad = true;
            float v = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
            reg_ord[j] = (v > neg_inf) ? route_f32_ord(v) : 0u;
            if (reg_ord[j] > cur_ord) { cur_ord = reg_ord[j]; cur_idx = idx; cur_sc = sc; cur_slot = j; }
        }
        if (route_mode == 3u && route_warp_any(lane_bad))
            return route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        for (u32 p = 0u; p < k; p++) {
            u32 max_ord = route_warp_ext_u32<false>(cur_ord);
            bool valid = (max_ord != 0u);
            u32 win_idx = valid ? route_warp_ext_u32<true>((cur_ord == max_ord) ? cur_idx : 0xffffffffu) : 0xffffffffu;
            // Raw winner score, since the key drops the zero sign.
            float win_sc = valid ? route_lane(cur_sc, win_idx >> 3u) : 0.0f;
            if (valid && cur_ord == max_ord && cur_idx == win_idx) {
                u32 old_slot = cur_slot; cur_ord = 0u; cur_idx = 0xffffffffu; cur_sc = 0.0f;
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    if (j == old_slot) reg_ord[j] = 0u;
                    if (reg_ord[j] > cur_ord) { cur_ord = reg_ord[j]; cur_idx = idx_base + j; cur_sc = reg_sc[j]; cur_slot = j; }
                }
            }
            if ((valid || route_mode == 2u) && win_sc > max_sc) max_sc = win_sc;
            if (lane == p) { my_valid = valid; my_sc = win_sc; my_idx = valid ? (first + win_idx) : whole; }
        }
        if (write_ids != 0u && lane < k) out_ids[out_base + lane] = my_idx;
        if (route_mode != 0u)
            route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
        return;
    }
    float reg_val[ROUTE_PER_LANE], reg_sc[ROUTE_PER_LANE];
    bool lane_bad = false;
#pragma unroll
    for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = route_score_at(scores, base + idx, scores_bf16);
            if (!(sc < route_pos_inf())) lane_bad = true;
            reg_sc[j] = sc;
            reg_val[j] = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
        } else {
            reg_sc[j] = 0.0f;
            reg_val[j] = neg_inf;
        }
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) {
        route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    float my_sc = 0.0f, max_sc = neg_inf;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
#pragma unroll
        for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
            float v = reg_val[j];
            u32 idx = j * 32u + lane;
            if (v > neg_inf && route_better(v, idx, bv, bi)) { bv = v; bi = idx; }
        }
        route_wave_best(bv, bi);
        u32 win_lane = bi & 31u, win_slot = bi >> 5u;
        float my_cand = 0.0f;
        if (bi < width && lane == win_lane) {
#pragma unroll
            for (u32 j = 0u; j < ROUTE_PER_LANE; j++) if (j == win_slot) { my_cand = reg_sc[j]; reg_val[j] = neg_inf; }
        }
        float win_sc = route_lane(my_cand, win_lane);
        bool valid = (bi < width);
        float sc_p = valid ? win_sc : 0.0f;
        if ((valid || route_mode == 2u) && sc_p > max_sc) max_sc = sc_p;
        if (lane == p) { my_valid = valid; my_sc = sc_p; }
        if (lane == 0u && write_ids != 0u) out_ids[out_base + p] = valid ? (first + bi) : whole;
    }
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

}  // namespace

#define ROUTE_ARGS \
    scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole, has_bias, \
    bias_bf16, route_mode, write_ids

// Register-resident 1-wave/row fused router or top-k for narrow F32 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave(ROUTE_PARAMS) {
    route_wave_body<false>(ROUTE_ARGS);
}

// 1-wave/row fused router or top-k for narrow BF16 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave_bf16(ROUTE_PARAMS) {
    route_wave_body<true>(ROUTE_ARGS);
}

namespace {

TESSERA_FN u64 route_pack_key(float v, u32 idx, float neg_inf) {
    return (v > neg_inf) ? ((u64(route_f32_ord(v)) << 32u) | u64(0xffffffffu - idx)) : 0ull;
}

TESSERA_FN void route_shfl_max64(u64& key, float& sc, int start_mask) {
#pragma unroll
    for (int mask = start_mask; mask > 0; mask >>= 1) {
        u32 lo = u32(key), hi = u32(key >> 32u);
#if defined(TESSERA_CUDA)
        u32 olo = __shfl_xor_sync(0xffffffffu, lo, mask);
        u32 ohi = __shfl_xor_sync(0xffffffffu, hi, mask);
        float osc = __shfl_xor_sync(0xffffffffu, sc, mask);
#else
        u32 olo = __shfl_xor(lo, mask);
        u32 ohi = __shfl_xor(hi, mask);
        float osc = __shfl_xor(sc, mask);
#endif
        u64 okey = (u64(ohi) << 32u) | u64(olo);
        if (okey > key) { key = okey; sc = osc; }
    }
}

template <u32 WARPS>
struct RouteBlockSmem {
    u64 k[ROUTE_MAX_K][WARPS];
    float s[ROUTE_MAX_K][WARPS];
    u32 nan[WARPS];
};

template <u32 WARPS>
struct RouteStreamSmem {
    float v[WARPS], sc[ROUTE_MAX_K];
    u32 i[WARPS], nan[WARPS], pick[ROUTE_MAX_K];
};

template <u32 THREADS, bool EXT_BF16, bool KEEP_SC>
TESSERA_FN bool route_block_load4(
    const float* scores, const u8* bias, u64 base, u32 tid, u32 width, u32 has_bias,
    u32 bias_bf16, u32 scores_bf16, u32 add_bf16, float neg_inf, u64 (&rk)[4], float (&rs)[4]) {
    bool lane_bad = false;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 idx = tid + j * THREADS;
        if (idx < width) {
            float sc = EXT_BF16 ? route_score_at(scores, base + idx, scores_bf16) : scores[base + idx];
            if (!(sc < route_pos_inf())) lane_bad = true;
            float v = (has_bias != 0u)
                ? (EXT_BF16 ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : (sc + route_bias_at(bias, idx, bias_bf16)))
                : sc;
            rk[j] = route_pack_key(v, idx, neg_inf);
            if constexpr (KEEP_SC) rs[j] = sc;
        } else {
            rk[j] = 0ull;
            if constexpr (KEEP_SC) rs[j] = 0.0f;
        }
    }
#define ROUTE_SWAP4(a, b) if (rk[b] > rk[a]) { u64 tk = rk[a]; rk[a] = rk[b]; rk[b] = tk; if constexpr (KEEP_SC) { float ts = rs[a]; rs[a] = rs[b]; rs[b] = ts; } }
    ROUTE_SWAP4(0, 1); ROUTE_SWAP4(2, 3); ROUTE_SWAP4(0, 2); ROUTE_SWAP4(1, 3); ROUTE_SWAP4(1, 2);
#undef ROUTE_SWAP4
    return route_warp_any(lane_bad);
}

#if defined(TESSERA_CUDA)
TESSERA_FN u64 route_shfl_xor_u64(u64 val, int mask) {
    u32 lo = __shfl_xor_sync(0xffffffffu, u32(val), mask);
    u32 hi = __shfl_xor_sync(0xffffffffu, u32(val >> 32u), mask);
    return (u64(hi) << 32u) | u64(lo);
}

TESSERA_FN u64 route_shfl_idx_u64(u64 val, u32 src) {
    u32 lo = __shfl_sync(0xffffffffu, u32(val), src);
    u32 hi = __shfl_sync(0xffffffffu, u32(val >> 32u), src);
    return (u64(hi) << 32u) | u64(lo);
}

TESSERA_FN void route_bitonic_merge32_desc(u64& val, u32 lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        u64 o = route_shfl_xor_u64(val, stride);
        val = ((lane & u32(stride)) == 0u) ? ((o > val) ? o : val) : ((o < val) ? o : val);
    }
}

TESSERA_FN void route_bitonic_sort32_desc(u64& val, u32 lane) {
#pragma unroll
    for (u32 size = 2u; size <= 32u; size <<= 1u) {
        bool asc = (lane & size) != 0u;
#pragma unroll
        for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
            u64 o = route_shfl_xor_u64(val, int(stride));
            val = (((lane & stride) == 0u) ^ asc) ? ((o > val) ? o : val) : ((o < val) ? o : val);
        }
    }
}

TESSERA_FN void route_bitonic_sort16_asc(u64& val, u32 lane) {
#pragma unroll
    for (u32 size = 2u; size <= 16u; size <<= 1u) {
        bool desc = ((lane & 15u) & size) != 0u;
#pragma unroll
        for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
            u64 o = route_shfl_xor_u64(val, int(stride));
            val = (((lane & stride) == 0u) ^ desc) ? ((o < val) ? o : val) : ((o > val) ? o : val);
        }
    }
}

template <u32 WARPS, bool EXT_BF16>
TESSERA_FN void route_bitonic_emit(
    RouteBlockSmem<WARPS>& sm, const float* scores, float* out_gates, u32* out_ids,
    float route_scale, u32 width, u32 k, u32 first, u32 whole, u32 route_mode, u32 write_ids,
    u32 scores_bf16, u32 out_bf16, u32 unit_bf16, u64 base, u64 out_base, u32 lane) {
    if (route_mode == 3u && route_warp_any((lane < WARPS) && (sm.nan[lane] != 0u)))
        return route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, EXT_BF16 ? out_bf16 : 0u);
    u64 my_k = (lane < k) ? sm.k[lane][0] : 0ull;
    bool my_valid = (my_k != 0ull);
    u32 bi = my_valid ? (0xffffffffu - u32(my_k)) : 0xffffffffu;
    if (lane < k && write_ids != 0u) out_ids[out_base + lane] = (bi < width) ? (first + bi) : whole;
    if (route_mode == 0u) return;
    float my_sc = (my_valid && bi < width)
        ? (EXT_BF16 ? route_score_at(scores, base + bi, scores_bf16) : scores[base + bi])
        : 0.0f;
    if (route_mode == 1u) {
        float ordered_sum = 0.0f;
        for (u32 p = 0u; p < k; p++) ordered_sum += route_lane(my_valid ? my_sc : 0.0f, p);
        if (lane < k)
            route_store_norm_gate(
                out_gates, out_base + lane, my_valid ? my_sc : 0.0f, ordered_sum, route_scale,
                EXT_BF16 ? unit_bf16 : 0u, EXT_BF16 ? out_bf16 : 0u);
        return;
    }
    float max_sc = (lane < k && (my_valid || route_mode == 2u)) ? my_sc : route_neg_inf();
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, max_sc, mask);
        if (o > max_sc) max_sc = o;
    }
    route_store_wave_gates(
        out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode,
        EXT_BF16 ? unit_bf16 : 0u, EXT_BF16 ? out_bf16 : 0u);
}

// Warp-bitonic top-16 selection and tree merge for k in 6..=16.
template <u32 WARPS, bool EXT_BF16>
TESSERA_FN void route_block_topk_bitonic(
    RouteBlockSmem<WARPS>& sm, const float* scores, const u8* bias, float* out_gates, u32* out_ids,
    float route_scale, u32 width, u32 k, u32 first, u32 whole, u32 has_bias,
    u32 bias_bf16, u32 route_mode, u32 write_ids, u32 scores_bf16, u32 out_bf16,
    u32 add_bf16, u32 unit_bf16, u32 row) {
    constexpr u32 THREADS = WARPS * 32u;
    constexpr u32 POW2 = (WARPS <= 1u) ? 1u : (WARPS <= 2u) ? 2u : (WARPS <= 4u) ? 4u : (WARPS <= 8u) ? 8u : (WARPS <= 16u) ? 16u : 32u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width, rk[4];
    float rs_unused[4];
    bool w_bad = route_block_load4<THREADS, EXT_BF16, false>(
        scores, bias, base, tid, width, has_bias, bias_bf16, scores_bf16, add_bf16, neg_inf,
        rk, rs_unused);
    if (lane == 0u) sm.nan[warp] = w_bad ? 1u : 0u;
    u64 top = rk[0];
    route_bitonic_sort32_desc(top, lane);
    u32 src = (top != 0ull) ? ((0xffffffffu - u32(top)) & 31u) : 32u;
    u32 partner = __shfl_sync(0xffffffffu, src, 31u - lane);
#pragma unroll
    for (u32 j = 1u; j < 4u; j++) {
        if (width > j * THREADS) {
            u64 cand = route_shfl_idx_u64(rk[j], partner & 31u);
            if (partner >= 32u) cand = 0ull;
            route_bitonic_sort16_asc(cand, lane);
            u64 val = (lane < 16u) ? top : cand;
            route_bitonic_merge32_desc(val, lane);
            top = val;
        }
    }
    if (lane < 16u) sm.k[lane][warp] = top;
    prim::block_sync();
#pragma unroll
    for (u32 step = POW2 >> 1u; step > 0u; step >>= 1u) {
        if (warp < step && (warp + step) < WARPS) {
            u64 a = (lane < 16u) ? sm.k[lane][warp] : sm.k[31u - lane][warp + step];
            route_bitonic_merge32_desc(a, lane);
            if (lane < 16u) sm.k[lane][warp] = a;
        }
        prim::block_sync();
    }
    if (warp == 0u)
        route_bitonic_emit<WARPS, EXT_BF16>(
            sm, scores, out_gates, out_ids, route_scale, width, k, first, whole, route_mode,
            write_ids, scores_bf16, out_bf16, unit_bf16, base, u64(row) * k, lane);
}
#endif

// Register-resident multi-warp single-row top-k for width <= WARPS * 128.
template <u32 WARPS, bool EXT_BF16>
TESSERA_FN void route_block_topk(
    RouteBlockSmem<WARPS>& sm, const float* scores, const u8* bias, float* out_gates, u32* out_ids,
    float route_scale, u32 width, u32 k, u32 first, u32 whole, u32 has_bias,
    u32 bias_bf16, u32 route_mode, u32 write_ids, u32 scores_bf16, u32 out_bf16,
    u32 add_bf16, u32 unit_bf16, u32 row) {
#if defined(TESSERA_CUDA)
    if constexpr (WARPS > 4u) {
        if (k >= 6u && k <= 16u) {
            route_block_topk_bitonic<WARPS, EXT_BF16>(
                sm, scores, bias, out_gates, out_ids, route_scale, width, k, first, whole, has_bias,
                bias_bf16, route_mode, write_ids, scores_bf16, out_bf16, add_bf16, unit_bf16, row);
            return;
        }
    }
#endif
    constexpr u32 THREADS = WARPS * 32u;
    constexpr int MERGE_MASK = (WARPS <= 1u) ? 0 : (WARPS <= 2u) ? 1 : (WARPS <= 4u) ? 2 : (WARPS <= 8u) ? 4 : (WARPS <= 16u) ? 8 : 16;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width;
    u64 rk[4];
    float rs[4];
    bool w_bad = route_block_load4<THREADS, EXT_BF16, true>(
        scores, bias, base, tid, width, has_bias, bias_bf16, scores_bf16, add_bf16, neg_inf,
        rk, rs);
    if (lane == 0u) sm.nan[warp] = w_bad ? 1u : 0u;
    u32 head = 0u;
    for (u32 p = 0u; p < k; p++) {
        u64 bk = (head == 0u) ? rk[0] : (head == 1u) ? rk[1] : (head == 2u) ? rk[2] : (head == 3u) ? rk[3] : 0ull, mk = bk;
        float bs = (head == 0u) ? rs[0] : (head == 1u) ? rs[1] : (head == 2u) ? rs[2] : (head == 3u) ? rs[3] : 0.0f, ms = bs;
        route_shfl_max64(mk, ms, 16);
        if (bk == mk && mk != 0ull) head++;
        if (lane == 0u) { sm.k[p][warp] = mk; sm.s[p][warp] = ms; }
    }
    prim::block_sync();
    if (warp != 0u) return;
    u64 out_base = u64(row) * k;
    if (route_mode == 3u && route_warp_any((lane < WARPS) && (sm.nan[lane] != 0u)))
        return route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, EXT_BF16 ? out_bf16 : 0u);
    u32 ptr = 0u;
    float my_sc = 0.0f, max_sc = neg_inf, ordered_sum = 0.0f;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        u64 ck = (lane < WARPS && ptr < k) ? sm.k[ptr][lane] : 0ull, mk = ck;
        float cs = (lane < WARPS && ptr < k) ? sm.s[ptr][lane] : 0.0f, ms = cs;
        route_shfl_max64(mk, ms, MERGE_MASK);
        if (lane < WARPS && ck == mk && mk != 0ull) ptr++;
        bool valid = (route_lane((mk != 0ull) ? 1.0f : 0.0f, 0u) != 0.0f);
        float wsc = route_lane((mk != 0ull) ? ms : 0.0f, 0u);
        if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
        ordered_sum += wsc;
        if (lane == p) { my_valid = valid; my_sc = wsc; }
        u32 bi = (mk != 0ull) ? (0xffffffffu - u32(mk)) : 0xffffffffu;
        if (lane == 0u && write_ids != 0u) out_ids[out_base + p] = (bi < width) ? (first + bi) : whole;
    }
    if (route_mode == 1u) {
        if (lane < k)
            route_store_norm_gate(
                out_gates, out_base + lane, my_valid ? my_sc : 0.0f, ordered_sum, route_scale,
                EXT_BF16 ? unit_bf16 : 0u, EXT_BF16 ? out_bf16 : 0u);
    } else if (route_mode != 0u) {
        route_store_wave_gates(
            out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode,
            EXT_BF16 ? unit_bf16 : 0u, EXT_BF16 ? out_bf16 : 0u);
    }
}

}  // namespace

// Safe launch bound across wave512_warps 1..=8 (max 256 threads).
constexpr u32 ROUTE_WAVE512_MAX_WARPS = ROUTE_WAVE512_WARPS > 8u ? ROUTE_WAVE512_WARPS : 8u;

// Register-resident 1-wave/row or 4-warp/row router for 256 < width <= 512.
extern "C" __global__ __launch_bounds__(ROUTE_WAVE512_MAX_WARPS * TESSERA_LANES) void
rocm_route_wave512(ROUTE_PARAMS) {
    __shared__ RouteBlockSmem<4u> sm_blk;
    u32 scores_bf16 = (route_mode >> 8u) & 1u, out_bf16 = (route_mode >> 9u) & 1u;
    u32 add_bf16 = (route_mode >> 10u) & 1u, unit_bf16 = (route_mode >> 11u) & 1u;
    route_mode &= 0xffu;
    bool fast512 = (width == 512u) && (scores_bf16 != 0u) && (has_bias == 0u) && ((reinterpret_cast<u64>(scores) & 15u) == 0u);
    if (!fast512 && gridDim.x == rows && (blockDim.x >> 5u) == 4u && k <= ROUTE_MAX_K) {
        if (blockIdx.x < rows)
            route_block_topk<4u, true>(sm_blk, scores, bias, out_gates, out_ids, route_scale, width, k, first, whole, has_bias,
                bias_bf16, route_mode, write_ids, scores_bf16, out_bf16, add_bf16, unit_bf16, blockIdx.x);
        return;
    }
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= rows) return;
    u64 base = u64(row) * width, out_base = u64(row) * k;
    if (fast512) {
        route_fast_bf16<2u>(scores, out_gates, out_ids, route_scale, k, first, whole, route_mode, write_ids, unit_bf16, out_bf16, base, out_base, lane);
        return;
    }
    float neg_inf = route_neg_inf(), reg_val[16];
    bool lane_bad = false;
#pragma unroll
    for (u32 j = 0u; j < 16u; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = route_score_at(scores, base + idx, scores_bf16);
            if (!(sc < route_pos_inf())) lane_bad = true;
            reg_val[j] = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
        } else reg_val[j] = neg_inf;
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) return route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
    float my_gate_sc = 0.0f, max_sc = neg_inf;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) {
            u32 idx = j * 32u + lane;
            float v = reg_val[j];
            if (v > neg_inf && route_better(v, idx, bv, bi)) { bv = v; bi = idx; }
        }
        route_wave_best(bv, bi);
        bool valid = (bi < width);
        if (valid && lane == (bi & 31u)) {
            u32 win_slot = bi >> 5u;
#pragma unroll
            for (u32 j = 0u; j < 16u; j++) if (j == win_slot) reg_val[j] = neg_inf;
        }
        if (route_mode != 0u) {
            float wsc = !valid ? 0.0f : (has_bias == 0u) ? bv
                : route_lane((lane == 0u) ? route_score_at(scores, base + bi, scores_bf16) : 0.0f, 0u);
            if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
            if (lane == p) { my_valid = valid; my_gate_sc = wsc; }
        }
        if (lane == 0u && write_ids != 0u) out_ids[out_base + p] = valid ? (first + bi) : whole;
    }
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_gate_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

#define ROUTE_WIDE_ENTRY(NAME, EXT_BF16)                                                        \
extern "C" __global__ __launch_bounds__(ROUTE_WIDE_WARPS * TESSERA_LANES) void NAME(            \
    ROUTE_PARAMS) {                                                                             \
    u32 scores_bf16 = (EXT_BF16) ? ((route_mode >> 8u) & 1u) : 0u, out_bf16 = (EXT_BF16) ? ((route_mode >> 9u) & 1u) : 0u; \
    u32 add_bf16 = (EXT_BF16) ? ((route_mode >> 10u) & 1u) : 0u, unit_bf16 = (EXT_BF16) ? ((route_mode >> 11u) & 1u) : 0u; \
    if (EXT_BF16) route_mode &= 0xffu;                                                          \
    u32 row = blockIdx.x;                                                                       \
    if (row >= rows) return;                                                                    \
    __shared__ union {                                                                          \
        RouteBlockSmem<ROUTE_WIDE_WARPS> blk;                                                   \
        RouteStreamSmem<ROUTE_WIDE_WARPS> st;                                                   \
    } sm;                                                                                       \
    if constexpr (ROUTE_WIDE_WARPS <= 32u) {                                                    \
        if (width <= ROUTE_WIDE_THREADS * 4u && k <= ROUTE_MAX_K) {                             \
            route_block_topk<ROUTE_WIDE_WARPS, (EXT_BF16)>(                                     \
                sm.blk, scores, bias, out_gates, out_ids, route_scale, width, k, first, whole,  \
                has_bias, bias_bf16, route_mode, write_ids, scores_bf16, out_bf16, add_bf16,    \
                unit_bf16, row);                                                                \
            return;                                                                             \
        }                                                                                       \
    }                                                                                           \
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;                                  \
    float neg_inf = route_neg_inf();                                                            \
    u64 base = u64(row) * width;                                                                \
    for (u32 p = 0u; p < k; p++) {                                                              \
        float bv = neg_inf;                                                                     \
        u32 bi = 0xffffffffu;                                                                   \
        bool lane_bad = false;                                                                  \
        for (u32 idx = tid; idx < width; idx += ROUTE_WIDE_THREADS) {                           \
            bool used = false;                                                                  \
            for (u32 prev = 0u; prev < p; prev++) if (sm.st.pick[prev] == idx) { used = true; break; } \
            if (!used) {                                                                        \
                float sc = (EXT_BF16) ? route_score_at(scores, base + idx, scores_bf16) : scores[base + idx]; \
                if (p == 0u && !(sc < route_pos_inf())) lane_bad = true;                        \
                float v = sc;                                                                   \
                if (has_bias != 0u) {                                                           \
                    v = (EXT_BF16) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16)         \
                                   : (sc + route_bias_at(bias, idx, bias_bf16));                \
                }                                                                               \
                if (v > neg_inf && route_better(v, idx, bv, bi)) { bv = v; bi = idx; }          \
            }                                                                                   \
        }                                                                                       \
        bool w_bad = (p == 0u) && route_warp_any(lane_bad);                                     \
        route_wave_best(bv, bi);                                                                \
        if (lane == 0u) { sm.st.v[warp] = bv; sm.st.i[warp] = bi; if (p == 0u) sm.st.nan[warp] = w_bad ? 1u : 0u; } \
        prim::block_sync();                                                                     \
        if (warp == 0u) {                                                                       \
            float wv = (lane < ROUTE_WIDE_WARPS) ? sm.st.v[lane] : neg_inf;                     \
            u32 wi = (lane < ROUTE_WIDE_WARPS) ? sm.st.i[lane] : 0xffffffffu;                   \
            route_wave_best(wv, wi);                                                            \
            if (lane == 0u) {                                                                   \
                sm.st.pick[p] = wi;                                                             \
                sm.st.sc[p] = (wi < width) ? ((EXT_BF16) ? route_score_at(scores, base + wi, scores_bf16) : scores[base + wi]) : 0.0f; \
            }                                                                                   \
        }                                                                                       \
        prim::block_sync();                                                                     \
    }                                                                                           \
    if (tid == 0u && route_mode != 0u) {                                                        \
        bool poison = false;                                                                    \
        if (route_mode == 3u) for (u32 w = 0u; w < ROUTE_WIDE_WARPS; w++) poison |= (sm.st.nan[w] != 0u); \
        float sum = 0.0f;                                                                       \
        if (poison) {                                                                           \
            for (u32 p = 0u; p < k; p++) { sm.st.pick[p] = width; sm.st.sc[p] = route_nan(); }  \
            sum = 1.0f;                                                                         \
        } else if (route_mode >= 2u) {                                                          \
            float mx = neg_inf;                                                                 \
            for (u32 p = 0u; p < k; p++) {                                                      \
                if ((sm.st.pick[p] < width || route_mode == 2u) && sm.st.sc[p] > mx) mx = sm.st.sc[p]; \
            }                                                                                   \
            for (u32 p = 0u; p < k; p++) {                                                      \
                float w = (sm.st.pick[p] < width || route_mode == 2u) ? expf(sm.st.sc[p] - mx) : 0.0f; \
                sm.st.sc[p] = w; sum += w;                                                      \
            }                                                                                   \
        } else for (u32 p = 0u; p < k; p++) sum += sm.st.sc[p];                                 \
        sm.st.v[0] = sum;                                                                       \
    }                                                                                           \
    prim::block_sync();                                                                         \
    if (tid < k) {                                                                              \
        u64 out_base = u64(row) * k;                                                            \
        u32 wi = sm.st.pick[tid];                                                               \
        if (write_ids != 0u) out_ids[out_base + tid] = (wi < width) ? (first + wi) : whole;     \
        if (route_mode != 0u) {                                                                 \
            if (EXT_BF16) route_store_norm_gate(out_gates, out_base + tid, sm.st.sc[tid], sm.st.v[0], route_scale, unit_bf16, out_bf16); \
            else out_gates[out_base + tid] = ((sm.st.v[0] == 0.0f) ? 0.0f : (sm.st.sc[tid] / sm.st.v[0])) * route_scale;        \
        }                                                                                       \
    }                                                                                           \
}

// Streaming fused router or top-k for arbitrary F32 width.
ROUTE_WIDE_ENTRY(rocm_route_wide, false)

// Streaming fused router or top-k for wide BF16 rows.
ROUTE_WIDE_ENTRY(rocm_route_wide_bf16, true)

#endif
