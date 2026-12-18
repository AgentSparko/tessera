// Wave32 HIP fused router GEMV and routing.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

constexpr u32 RG_THREADS = RG_WARPS * 32u;
constexpr u32 RG_STEP = RG_WARPS << 8u;
constexpr u32 RG_MAX_ROWS = 8u;
constexpr u32 RG_SIGMOID_SCORE = 4u;
constexpr u32 RG_SIGMOID_LOGIT = 5u;

#if RG_WAVES > 0
#define RG_BOUNDS \
    __launch_bounds__(RG_THREADS) __attribute__((amdgpu_waves_per_eu(RG_WAVES, 16)))
#else
#define RG_BOUNDS __launch_bounds__(RG_THREADS)
#endif

namespace {

TESSERA_FN float4 rg_load_x4(const void* xp, u32 idx, bool x_bf16) {
    if (x_bf16) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(xp) + idx);
        return make_float4(
            __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(xp) + idx);
}

TESSERA_FN float rg_dot4(float acc, u32 p0, u32 p1, float4 x) {
    acc = fmaf(__uint_as_float(p0 << 16u), x.x, acc);
    acc = fmaf(__uint_as_float(p0 & 0xFFFF0000u), x.y, acc);
    acc = fmaf(__uint_as_float(p1 << 16u), x.z, acc);
    return fmaf(__uint_as_float(p1 & 0xFFFF0000u), x.w, acc);
}

TESSERA_FN void rg_store_f(void* dst, u64 idx, float v, bool bf16) {
    if (bf16) static_cast<u16*>(dst)[idx] = prim::to_bf16(v);
    else static_cast<float*>(dst)[idx] = v;
}

TESSERA_FN float rg_lane_f32(float v, u32 lane) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(int(lane << 2u), __builtin_bit_cast(int, v)));
}

TESSERA_FN bool rg_better(float av, u32 ai, float bv, u32 bi) {
    return (av > bv) || (av == bv && ai < bi);
}

TESSERA_FN float rg_sigmoid(float v, u32 flags) {
    float score = 1.0f / (1.0f + expf(-v));
    return (flags & 32768u) ? prim::round_bf16(score) : score;
}

template <u32 SLOTS>
TESSERA_FN void rg_route_row(
    const float* scores, const u8* bias, void* out_gates, u32* out_ids, float route_scale,
    u32 r, u32 width, u32 top_k, u32 flags, u32 lane) {
    u32 mode = flags & 7u;
    bool write_ids = (flags & 8u) != 0u;
    bool has_bias = (flags & 16u) != 0u;
    bool bias_bf16 = (flags & 32u) != 0u;
    bool add_bf16 = (flags & 64u) != 0u;
    bool unit_bf16 = (flags & 128u) != 0u;
    bool out_bf16 = (flags & 256u) != 0u;

    float neg_inf = __uint_as_float(0xff800000u);
    float pos_inf = __uint_as_float(0x7f800000u);
    u64 base = u64(r) * u64(width);
    u64 out_base = u64(r) * u64(top_k);

    float reg_val[SLOTS], reg_sc[SLOTS];
    float row_max = neg_inf;
    bool bad = false;
#pragma unroll
    for (u32 j = 0u; j < SLOTS; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = scores[base + idx];
            if (!(sc < pos_inf)) bad = true;
            reg_sc[j] = sc;
            if (sc > row_max) row_max = sc;
        } else {
            reg_sc[j] = 0.0f;
        }
    }

    if (mode == 3u) {
        u32 any_bad = bad ? 1u : 0u;
#pragma unroll
        for (u32 m = 16u; m > 0u; m >>= 1u) {
            any_bad |= prim::wave_xor_u32(any_bad, m);
            float om = prim::wave_xor_f32(row_max, m);
            if (om > row_max) row_max = om;
        }
        if (any_bad != 0u || !(row_max > neg_inf)) {
            if (lane < top_k) {
                if (write_ids) out_ids[out_base + lane] = width;
                rg_store_f(out_gates, out_base + lane, __uint_as_float(0x7fc00000u), out_bf16);
            }
            return;
        }
        float z = 0.0f;
#pragma unroll
        for (u32 j = 0u; j < SLOTS; j++) {
            u32 idx = j * 32u + lane;
            if (idx < width) {
                float e = expf(reg_sc[j] - row_max);
                reg_sc[j] = e;
                z += e;
            }
        }
        z = prim::wave_sum_f32(z);
        float inv_z = 1.0f / z;
#pragma unroll
        for (u32 j = 0u; j < SLOTS; j++) {
            if (j * 32u + lane < width) reg_sc[j] *= inv_z;
        }
    }

#pragma unroll
    for (u32 j = 0u; j < SLOTS; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = reg_sc[j];
            if (has_bias) {
                float bv = bias_bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx])
                                     : reinterpret_cast<const float*>(bias)[idx];
                float v = sc + bv;
                reg_val[j] = add_bf16 ? prim::round_bf16(v) : v;
            } else {
                reg_val[j] = sc;
            }
        } else {
            reg_val[j] = neg_inf;
        }
    }

    float my_sc = 0.0f, max_sc = neg_inf;
    u32 my_idx = width;
    bool my_valid = false;
    for (u32 p = 0u; p < top_k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
#pragma unroll
        for (u32 j = 0u; j < SLOTS; j++) {
            u32 idx = j * 32u + lane;
            if (reg_val[j] > neg_inf && rg_better(reg_val[j], idx, bv, bi)) {
                bv = reg_val[j];
                bi = idx;
            }
        }
#pragma unroll
        for (u32 m = 16u; m > 0u; m >>= 1u) {
            float ov = prim::wave_xor_f32(bv, m);
            u32 oi = prim::wave_xor_u32(bi, m);
            if (rg_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        bool valid = (bi < width);
        u32 win_lane = bi & 31u, win_slot = bi >> 5u;
        float cand = 0.0f;
        if (valid && lane == win_lane) {
#pragma unroll
            for (u32 j = 0u; j < SLOTS; j++) {
                if (j == win_slot) {
                    cand = reg_sc[j];
                    reg_val[j] = neg_inf;
                }
            }
        }
        float win_sc = valid ? rg_lane_f32(cand, win_lane) : 0.0f;
        if ((valid || mode == 2u) && win_sc > max_sc) max_sc = win_sc;
        if (lane == p) {
            my_valid = valid;
            my_sc = win_sc;
            my_idx = valid ? bi : width;
        }
    }

    if (write_ids && lane < top_k) out_ids[out_base + lane] = my_idx;
    bool active = (lane < top_k) && (my_valid || mode == 2u);
    float w = active ? ((mode == 2u) ? expf(my_sc - max_sc) : my_sc) : 0.0f;
    float sum = prim::wave_sum_f32(w);
    if (lane < top_k) {
        float g = (sum == 0.0f) ? 0.0f : (w / sum);
        if (unit_bf16) g = prim::round_bf16(g);
        rg_store_f(out_gates, out_base + lane, g * route_scale, out_bf16);
    }
}

template <u32 SLOTS>
TESSERA_FN void rg_sigmoid_row(
    const float* scores, const u8* bias, void* out_gates, u32* out_ids, float route_scale,
    u32 width, u32 top_k, u32 flags, u32 lane) {
    bool has_bias = (flags & 16u) != 0u;
    bool bias_bf16 = (flags & 32u) != 0u;
    bool add_bf16 = (flags & 64u) != 0u;
    float neg_inf = __uint_as_float(0xff800000u);
    float keys[SLOTS], values[SLOTS];
    u32 base = lane * SLOTS;
    if (width == SLOTS * 32u && has_bias && !bias_bf16 && !add_bf16) {
#pragma unroll
        for (u32 j = 0; j < SLOTS; j++) {
            values[j] = scores[base + j];
            keys[j] = values[j] + reinterpret_cast<const float*>(bias)[base + j];
        }
    } else {
#pragma unroll
        for (u32 j = 0; j < SLOTS; j++) {
            u32 idx = base + j;
            float sc = idx < width ? scores[idx] : neg_inf;
            values[j] = sc;
            if (idx < width && has_bias) {
                sc += bias_bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx])
                                : reinterpret_cast<const float*>(bias)[idx];
                if (add_bf16) sc = prim::round_bf16(sc);
            }
            keys[j] = sc;
        }
    }

    float sum = 0.0f, weight = 0.0f;
    u32 id = width;
    for (u32 p = 0; p < top_k; p++) {
        float local = neg_inf;
#pragma unroll
        for (u32 j = 0; j < SLOTS; j++) local = fmaxf(local, keys[j]);
        float best = prim::wave_max_f32(local);
        if (!(best > neg_inf)) break;

        // The first winning lane owns the lowest tied ID.
        u32 winner = __builtin_ctz(__builtin_amdgcn_ballot_w32(best == local));
        u32 slot = SLOTS;
#pragma unroll
        for (u32 j = SLOTS; j-- > 0;) {
            if (keys[j] == best) slot = j;
        }
        u32 idx = winner * SLOTS + __builtin_amdgcn_ds_bpermute(winner << 2u, slot);
        float cand = 0.0f;
#pragma unroll
        for (u32 j = 0; j < SLOTS; j++) {
            if (slot == j) cand = values[j];
            if (slot == j && lane == winner) keys[j] = neg_inf;
        }
        float sc = rg_lane_f32(cand, winner);
        if ((flags & 7u) == RG_SIGMOID_LOGIT) sc = rg_sigmoid(sc, flags);
        sum += sc;
        if (lane == p) {
            id = idx;
            weight = sc;
        }
    }
    if (lane < top_k) {
        if (flags & 8u) out_ids[lane] = id;
        float g = (sum == 0.0f) ? 0.0f : (weight / sum);
        if (flags & 128u) g = prim::round_bf16(g);
        rg_store_f(out_gates, lane, g * route_scale, (flags & 256u) != 0u);
    }
}

TESSERA_FN void rg_route_dispatch(
    const float* scores, const u8* bias, void* out_gates, u32* out_ids, float route_scale, u32 r,
    u32 width, u32 top_k, u32 flags, u32 lane) {
    if (width <= 256u) {
        rg_route_row<8u>(scores, bias, out_gates, out_ids, route_scale, r, width, top_k, flags,
                         lane);
    } else {
        rg_route_row<16u>(scores, bias, out_gates, out_ids, route_scale, r, width, top_k, flags,
                          lane);
    }
}

TESSERA_FN const void* rg_x_row(const void* xp, u32 r, u32 k_dim, bool x_bf16) {
    if (x_bf16) return static_cast<const u16*>(xp) + u64(r) * u64(k_dim);
    return static_cast<const float*>(xp) + u64(r) * u64(k_dim);
}

TESSERA_FN float rg_dot8_one(float acc, uint4 h, const void* xr, u32 idx, bool x_bf16) {
    acc = rg_dot4(acc, h.x, h.y, rg_load_x4(xr, idx, x_bf16));
    return rg_dot4(acc, h.z, h.w, rg_load_x4(xr, idx + 4u, x_bf16));
}

TESSERA_FN void rg_dot8_pair(
    float& ag, float& au, uint4 hg, uint4 hu, const void* xr, u32 idx, bool x_bf16) {
    float4 x0 = rg_load_x4(xr, idx, x_bf16);
    float4 x1 = rg_load_x4(xr, idx + 4u, x_bf16);
    ag = rg_dot4(ag, hg.x, hg.y, x0);
    ag = rg_dot4(ag, hg.z, hg.w, x1);
    au = rg_dot4(au, hu.x, hu.y, x0);
    au = rg_dot4(au, hu.z, hu.w, x1);
}

template <bool X_BF16, u32 MAX_M, bool EXACT_M>
TESSERA_FN void rg_dot1(
    const void* __restrict__ xp, const u16* __restrict__ wr, u32 rows, u32 k_dim, u32 tid,
    float (&acc)[MAX_M]) {
    float a0[MAX_M] = {};
    float a1 = 0.0f;
    u32 i = tid << 3u;
    for (; i + RG_STEP < k_dim; i += RG_STEP << 1u) {
        uint4 h0 = *reinterpret_cast<const uint4*>(wr + i);
        uint4 h1 = *reinterpret_cast<const uint4*>(wr + i + RG_STEP);
        if constexpr (MAX_M == 1u) {
            a0[0] = rg_dot8_one(a0[0], h0, xp, i, X_BF16);
            a1 = rg_dot8_one(a1, h1, xp, i + RG_STEP, X_BF16);
        } else {
#pragma unroll
            for (u32 r = 0u; r < MAX_M; r++) {
                if (!EXACT_M && r >= rows) break;
                const void* xr = rg_x_row(xp, r, k_dim, X_BF16);
                a0[r] = rg_dot8_one(a0[r], h0, xr, i, X_BF16);
                a0[r] = rg_dot8_one(a0[r], h1, xr, i + RG_STEP, X_BF16);
            }
        }
    }
    if (i < k_dim) {
        uint4 h0 = *reinterpret_cast<const uint4*>(wr + i);
#pragma unroll
        for (u32 r = 0u; r < MAX_M; r++) {
            if (!EXACT_M && r >= rows) break;
            a0[r] = rg_dot8_one(a0[r], h0, rg_x_row(xp, r, k_dim, X_BF16), i, X_BF16);
        }
    }
    if constexpr (MAX_M == 1u) {
        acc[0] = a0[0] + a1;
    } else {
#pragma unroll
        for (u32 r = 0u; r < MAX_M; r++) acc[r] = a0[r];
    }
}

template <bool X_BF16, u32 MAX_M, bool EXACT_M>
TESSERA_FN void rg_dot2(
    const void* __restrict__ xp, const u16* __restrict__ wrg, const u16* __restrict__ wru,
    u32 rows, u32 k_dim, u32 tid, float (&ag)[MAX_M], float (&au)[MAX_M]) {
    float g0[MAX_M] = {}, u0[MAX_M] = {};
    float g1 = 0.0f, u1 = 0.0f;
    u32 i = tid << 3u;
    for (; i + RG_STEP < k_dim; i += RG_STEP << 1u) {
        uint4 hg0 = *reinterpret_cast<const uint4*>(wrg + i);
        uint4 hu0 = *reinterpret_cast<const uint4*>(wru + i);
        uint4 hg1 = *reinterpret_cast<const uint4*>(wrg + i + RG_STEP);
        uint4 hu1 = *reinterpret_cast<const uint4*>(wru + i + RG_STEP);
        if constexpr (MAX_M == 1u) {
            rg_dot8_pair(g0[0], u0[0], hg0, hu0, xp, i, X_BF16);
            rg_dot8_pair(g1, u1, hg1, hu1, xp, i + RG_STEP, X_BF16);
        } else {
#pragma unroll
            for (u32 r = 0u; r < MAX_M; r++) {
                if (!EXACT_M && r >= rows) break;
                const void* xr = rg_x_row(xp, r, k_dim, X_BF16);
                rg_dot8_pair(g0[r], u0[r], hg0, hu0, xr, i, X_BF16);
                rg_dot8_pair(g0[r], u0[r], hg1, hu1, xr, i + RG_STEP, X_BF16);
            }
        }
    }
    if (i < k_dim) {
        uint4 hg = *reinterpret_cast<const uint4*>(wrg + i);
        uint4 hu = *reinterpret_cast<const uint4*>(wru + i);
#pragma unroll
        for (u32 r = 0u; r < MAX_M; r++) {
            if (!EXACT_M && r >= rows) break;
            rg_dot8_pair(g0[r], u0[r], hg, hu, rg_x_row(xp, r, k_dim, X_BF16), i, X_BF16);
        }
    }
    if constexpr (MAX_M == 1u) {
        ag[0] = g0[0] + g1;
        au[0] = u0[0] + u1;
    } else {
#pragma unroll
        for (u32 r = 0u; r < MAX_M; r++) {
            ag[r] = g0[r];
            au[r] = u0[r];
        }
    }
}

// Match cooperative GEMV accumulation order.
template <bool X_BF16, bool W_BF16>
TESSERA_FN float rg_router_dot(const void* x, const void* w, u32 row, u32 k, u32 tid) {
    constexpr u32 VEC = W_BF16 ? 8u : 4u;
    u32 vectors = k / VEC;
    auto dot = [&](u32 slot) {
        u32 at = slot * VEC;
        u64 offset = u64(row) * k + at;
        if constexpr (W_BF16) {
            uint4 h = *reinterpret_cast<const uint4*>(static_cast<const u16*>(w) + offset);
            return rg_dot8_one(0.0f, h, x, at, X_BF16);
        } else {
            float4 a = rg_load_x4(x, at, X_BF16);
            float4 b = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + offset);
            return fmaf(b.w, a.w, fmaf(b.z, a.z, fmaf(b.y, a.y, b.x * a.x)));
        }
    };
    // Issue the pair and its tail together.
    if (vectors == 3u * RG_THREADS) {
        return (dot(tid) + dot(tid + 2u * RG_THREADS)) + dot(tid + RG_THREADS);
    }
    float sums[2] = {};
    u32 i = tid;
    for (; i + RG_THREADS < vectors; i += 2u * RG_THREADS) {
        sums[0] += dot(i);
        sums[1] += dot(i + RG_THREADS);
    }
    if (i < vectors) sums[0] += dot(i);
    return sums[0] + sums[1];
}

template <bool X_BF16, u32 MAX_M, bool EXACT_M, u32 SLOTS, bool SIGMOID>
TESSERA_FN void rg_body(
    const void* __restrict__ xp, const void* __restrict__ w_router, const u8* __restrict__ bias,
    const u16* __restrict__ w_scale, const u16* __restrict__ w_gate, const u16* __restrict__ w_up,
    void* __restrict__ out_gates, u32* __restrict__ out_ids, void* __restrict__ out_scale,
    void* __restrict__ out_swi, float* __restrict__ scratch, u32* __restrict__ cnt,
    float route_scale, u32 rows, u32 width, u32 swi_n, u32 k_dim, u32 top_k, u32 flags) {
    __shared__ float part[2u * RG_WARPS * MAX_M];
    __shared__ u32 sm_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x;
    u32 swi_base = width + ((flags & 512u) != 0u ? 1u : 0u);
    bool swi_bf16 = (flags & 4096u) != 0u;
    u32 n_rows = EXACT_M ? MAX_M : rows;

    if (row >= swi_base) {
        u32 swi_grid = gridDim.x - swi_base;
        for (u32 col = row - swi_base; col < swi_n; col += swi_grid) {
            const u16* wrg = w_gate + u64(col) * u64(k_dim);
            const u16* wru = w_up + u64(col) * u64(k_dim);
            float ag[MAX_M], au[MAX_M];
            rg_dot2<X_BF16, MAX_M, EXACT_M>(xp, wrg, wru, rows, k_dim, tid, ag, au);
#pragma unroll
            for (u32 r = 0u; r < MAX_M; r++) {
                if (!EXACT_M && r >= rows) break;
                float wg = prim::wave_sum_f32(ag[r]);
                float wu = prim::wave_sum_f32(au[r]);
                if (lane == 0u) {
                    part[warp * MAX_M + r] = wg;
                    part[(RG_WARPS + warp) * MAX_M + r] = wu;
                }
            }
            prim::block_sync();
            if (tid < n_rows) {
                float vg = 0.0f, vu = 0.0f;
#pragma unroll
                for (u32 wi = 0u; wi < RG_WARPS; wi++) {
                    vg += part[wi * MAX_M + tid];
                    vu += part[(RG_WARPS + wi) * MAX_M + tid];
                }
                rg_store_f(
                    out_swi, u64(tid) * u64(swi_n) + col, (vg / (1.0f + expf(-vg))) * vu,
                    swi_bf16);
            }
            if (col + swi_grid < swi_n) prim::block_sync();
        }
        return;
    }

    bool is_scale = (row == width);
    bool scale_bf16 = (flags & 1024u) != 0u;
    bool scale_sig = (flags & 2048u) != 0u;
    float acc[MAX_M];
    if (SIGMOID && !is_scale) {
        acc[0] = (flags & 8192u) ? rg_router_dot<X_BF16, false>(xp, w_router, row, k_dim, tid)
                                 : rg_router_dot<X_BF16, true>(xp, w_router, row, k_dim, tid);
    } else {
        const u16* wr = is_scale ? w_scale : static_cast<const u16*>(w_router) + u64(row) * k_dim;
        rg_dot1<X_BF16, MAX_M, EXACT_M>(xp, wr, rows, k_dim, tid, acc);
    }
#pragma unroll
    for (u32 r = 0u; r < MAX_M; r++) {
        if (!EXACT_M && r >= rows) break;
        float ws = prim::wave_sum_f32(acc[r]);
        if (lane == 0u) part[warp * MAX_M + r] = ws;
    }
    prim::block_sync();
    if (tid < n_rows) {
        float v = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < RG_WARPS; wi++) v += part[wi * MAX_M + tid];
        if (is_scale) {
            float sv = scale_sig ? (1.0f / (1.0f + expf(-v))) : v;
            rg_store_f(out_scale, tid, sv, scale_bf16);
        } else {
            if constexpr (SIGMOID) {
                if (flags & 16384u) v = prim::round_bf16(v);
                if ((flags & 7u) == RG_SIGMOID_SCORE) v = rg_sigmoid(v, flags);
            }
            scratch[u64(tid) * u64(width) + row] = v;
        }
    }
    if constexpr (MAX_M > 1u) prim::block_sync();
    if (tid == 0u) {
        if (is_scale) {
            sm_last = 0u;
        } else {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            u32 last = (prim::fetch_add_gpu(cnt, 1u) + 1u == width) ? 1u : 0u;
            if (last != 0u) prim::store_relaxed_gpu(cnt, 0u);
            sm_last = last;
        }
    }
    prim::block_sync();
    if (sm_last == 0u) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    for (u32 r = warp; r < n_rows; r += RG_WARPS) {
        if constexpr (SIGMOID) {
            rg_sigmoid_row<SLOTS>(scratch, bias, out_gates, out_ids, route_scale, width, top_k,
                                  flags, lane);
        } else if constexpr (SLOTS > 0u) {
            rg_route_row<SLOTS>(scratch, bias, out_gates, out_ids, route_scale, r,
                                width, top_k, flags, lane);
        } else {
            rg_route_dispatch(scratch, bias, out_gates, out_ids, route_scale, r, width, top_k,
                              flags, lane);
        }
    }
}

}  // namespace

#define RG_ENTRY(NAME, CALL)                                                                      \
    extern "C" __global__ RG_BOUNDS void NAME(                                                    \
        const void* __restrict__ xp, const void* __restrict__ w_router,                           \
        const u8* __restrict__ bias, const u16* __restrict__ w_scale,                             \
        const u16* __restrict__ w_gate, const u16* __restrict__ w_up,                             \
        void* __restrict__ out_gates, u32* __restrict__ out_ids, void* __restrict__ out_scale,    \
        void* __restrict__ out_swi, float* __restrict__ scratch, u32* __restrict__ cnt,           \
        float route_scale, u32 rows, u32 width, u32 swi_n, u32 k_dim, u32 top_k, u32 flags) {     \
        CALL;                                                                                     \
    }

#define RG_PAIR(BASE, MAX_M, EXACT_M, SLOTS, SIGMOID)                                             \
    RG_ENTRY(BASE##_f32,                                                                          \
             (rg_body<false, MAX_M, EXACT_M, SLOTS, SIGMOID>(                                     \
                 xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids, out_scale,        \
                 out_swi, scratch, cnt, route_scale, rows, width, swi_n, k_dim, top_k, flags)))   \
    RG_ENTRY(BASE##_bf16,                                                                         \
             (rg_body<true, MAX_M, EXACT_M, SLOTS, SIGMOID>(                                      \
                 xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids, out_scale,        \
                 out_swi, scratch, cnt, route_scale, rows, width, swi_n, k_dim, top_k, flags)))

RG_PAIR(rocm_route_gemv, 1u, true, 8u, false)
RG_PAIR(rocm_route_wide, 1u, true, 16u, false)
RG_PAIR(rocm_route_m2, 2u, true, 8u, false)
RG_PAIR(rocm_route_m4, 4u, true, 8u, false)
RG_PAIR(rocm_route_many, RG_MAX_ROWS, false, 0u, false)
RG_PAIR(rocm_route_sigmoid, 1u, true, 16u, true)

#undef RG_PAIR
#undef RG_ENTRY

#undef RG_BOUNDS

#endif  // defined(TESSERA_HIP)
