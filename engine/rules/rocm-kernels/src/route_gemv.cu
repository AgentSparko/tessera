// Wave32 HIP fused BF16 router GEMV and routing.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

constexpr u32 RG_THREADS = RG_WARPS * 32u;
constexpr u32 RG_STEP = RG_WARPS << 8u;
constexpr u32 RG_MAX_ROWS = 8u;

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

TESSERA_FN float rg_dot8(float acc, const void* xp, const u16* wr, u32 i, bool x_bf16) {
    uint4 h = *reinterpret_cast<const uint4*>(wr + i);
    acc = rg_dot4(acc, h.x, h.y, rg_load_x4(xp, i, x_bf16));
    return rg_dot4(acc, h.z, h.w, rg_load_x4(xp, i + 4u, x_bf16));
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
        float g = w / sum;
        if (unit_bf16) g = prim::round_bf16(g);
        rg_store_f(out_gates, out_base + lane, g * route_scale, out_bf16);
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

template <bool X_BF16, u32 SLOTS>
TESSERA_FN void rg_body_1(
    const void* __restrict__ xp, const u16* __restrict__ w_router, const u8* __restrict__ bias,
    const u16* __restrict__ w_scale, const u16* __restrict__ w_gate, const u16* __restrict__ w_up,
    void* __restrict__ out_gates, u32* __restrict__ out_ids, void* __restrict__ out_scale,
    void* __restrict__ out_swi, float* __restrict__ scratch, u32* __restrict__ cnt,
    float route_scale, u32 width, u32 swi_n, u32 k_dim, u32 top_k, u32 flags) {
    __shared__ float part[2u * RG_WARPS];
    __shared__ u32 sm_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x;
    u32 swi_base = width + ((flags & 512u) != 0u ? 1u : 0u);
    bool swi_bf16 = (flags & 4096u) != 0u;

    if (row >= swi_base) {
        u32 swi_grid = gridDim.x - swi_base;
        for (u32 col = row - swi_base; col < swi_n; col += swi_grid) {
            const u16* wrg = w_gate + u64(col) * u64(k_dim);
            const u16* wru = w_up + u64(col) * u64(k_dim);
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            u32 i = tid << 3u;
            for (; i + RG_STEP < k_dim; i += RG_STEP << 1u) {
                uint4 hg0 = *reinterpret_cast<const uint4*>(wrg + i);
                uint4 hu0 = *reinterpret_cast<const uint4*>(wru + i);
                uint4 hg1 = *reinterpret_cast<const uint4*>(wrg + i + RG_STEP);
                uint4 hu1 = *reinterpret_cast<const uint4*>(wru + i + RG_STEP);
                float4 x0 = rg_load_x4(xp, i, X_BF16);
                float4 x1 = rg_load_x4(xp, i + 4u, X_BF16);
                float4 x2 = rg_load_x4(xp, i + RG_STEP, X_BF16);
                float4 x3 = rg_load_x4(xp, i + RG_STEP + 4u, X_BF16);
                ag0 = rg_dot4(ag0, hg0.x, hg0.y, x0);
                ag0 = rg_dot4(ag0, hg0.z, hg0.w, x1);
                au0 = rg_dot4(au0, hu0.x, hu0.y, x0);
                au0 = rg_dot4(au0, hu0.z, hu0.w, x1);
                ag1 = rg_dot4(ag1, hg1.x, hg1.y, x2);
                ag1 = rg_dot4(ag1, hg1.z, hg1.w, x3);
                au1 = rg_dot4(au1, hu1.x, hu1.y, x2);
                au1 = rg_dot4(au1, hu1.z, hu1.w, x3);
            }
            if (i < k_dim) {
                uint4 hg = *reinterpret_cast<const uint4*>(wrg + i);
                uint4 hu = *reinterpret_cast<const uint4*>(wru + i);
                float4 x0 = rg_load_x4(xp, i, X_BF16);
                float4 x1 = rg_load_x4(xp, i + 4u, X_BF16);
                ag0 = rg_dot4(ag0, hg.x, hg.y, x0);
                ag0 = rg_dot4(ag0, hg.z, hg.w, x1);
                au0 = rg_dot4(au0, hu.x, hu.y, x0);
                au0 = rg_dot4(au0, hu.z, hu.w, x1);
            }
            float wg = prim::wave_sum_f32(ag0 + ag1);
            float wu = prim::wave_sum_f32(au0 + au1);
            if (lane == 0u) {
                part[warp] = wg;
                part[RG_WARPS + warp] = wu;
            }
            prim::block_sync();
            if (tid == 0u) {
                float vg = 0.0f, vu = 0.0f;
#pragma unroll
                for (u32 wi = 0u; wi < RG_WARPS; wi++) {
                    vg += part[wi];
                    vu += part[RG_WARPS + wi];
                }
                rg_store_f(out_swi, col, (vg / (1.0f + expf(-vg))) * vu, swi_bf16);
            }
            if (col + swi_grid < swi_n) prim::block_sync();
        }
        return;
    }

    bool is_scale = (row == width);
    const u16* wr = is_scale ? w_scale : (w_router + u64(row) * u64(k_dim));
    bool scale_bf16 = (flags & 1024u) != 0u;
    bool scale_sig = (flags & 2048u) != 0u;
    float s0 = 0.0f, s1 = 0.0f;
    u32 i = tid << 3u;
    for (; i + RG_STEP < k_dim; i += RG_STEP << 1u) {
        uint4 h0 = *reinterpret_cast<const uint4*>(wr + i);
        uint4 h1 = *reinterpret_cast<const uint4*>(wr + i + RG_STEP);
        s0 = rg_dot4(s0, h0.x, h0.y, rg_load_x4(xp, i, X_BF16));
        s0 = rg_dot4(s0, h0.z, h0.w, rg_load_x4(xp, i + 4u, X_BF16));
        s1 = rg_dot4(s1, h1.x, h1.y, rg_load_x4(xp, i + RG_STEP, X_BF16));
        s1 = rg_dot4(s1, h1.z, h1.w, rg_load_x4(xp, i + RG_STEP + 4u, X_BF16));
    }
    if (i < k_dim) s0 = rg_dot8(s0, xp, wr, i, X_BF16);
    float ws = prim::wave_sum_f32(s0 + s1);
    if (lane == 0u) part[warp] = ws;
    prim::block_sync();
    if (tid == 0u) {
        float v = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < RG_WARPS; wi++) v += part[wi];
        if (is_scale) {
            float sv = scale_sig ? (1.0f / (1.0f + expf(-v))) : v;
            rg_store_f(out_scale, 0u, sv, scale_bf16);
            sm_last = 0u;
        } else {
            scratch[row] = v;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            u32 last = (prim::fetch_add_gpu(cnt, 1u) + 1u == width) ? 1u : 0u;
            if (last != 0u) prim::store_relaxed_gpu(cnt, 0u);
            sm_last = last;
        }
    }
    prim::block_sync();
    if (sm_last == 0u) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (warp == 0u) {
        rg_route_row<SLOTS>(scratch, bias, out_gates, out_ids, route_scale, 0u, width, top_k, flags,
                            lane);
    }
}

template <bool X_BF16, bool FULL_R>
TESSERA_FN void rg_accum_pair(
    const void* __restrict__ xp, const u16* __restrict__ wr0, const u16* __restrict__ wr1,
    bool has1, u32 rows, u32 k_dim, u32 tid, float (&acc0)[RG_MAX_ROWS],
    float (&acc1)[RG_MAX_ROWS]) {
#pragma unroll
    for (u32 r = 0u; r < RG_MAX_ROWS; r++) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }
    for (u32 i = tid << 3u; i < k_dim; i += RG_STEP) {
        uint4 h0 = *reinterpret_cast<const uint4*>(wr0 + i);
        uint4 h1 = has1 ? *reinterpret_cast<const uint4*>(wr1 + i) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (u32 r = 0u; r < RG_MAX_ROWS; r++) {
            if (!FULL_R && r >= rows) break;
            const void* xr = X_BF16
                ? static_cast<const void*>(static_cast<const u16*>(xp) + u64(r) * u64(k_dim))
                : static_cast<const void*>(static_cast<const float*>(xp) + u64(r) * u64(k_dim));
            float4 x0 = rg_load_x4(xr, i, X_BF16);
            float4 x1 = rg_load_x4(xr, i + 4u, X_BF16);
            acc0[r] = rg_dot4(acc0[r], h0.x, h0.y, x0);
            acc0[r] = rg_dot4(acc0[r], h0.z, h0.w, x1);
            acc1[r] = rg_dot4(acc1[r], h1.x, h1.y, x0);
            acc1[r] = rg_dot4(acc1[r], h1.z, h1.w, x1);
        }
    }
}

template <bool X_BF16>
TESSERA_FN void rg_body_m(
    const void* __restrict__ xp, const u16* __restrict__ w_router, const u8* __restrict__ bias,
    const u16* __restrict__ w_scale, const u16* __restrict__ w_gate, const u16* __restrict__ w_up,
    void* __restrict__ out_gates, u32* __restrict__ out_ids, void* __restrict__ out_scale,
    void* __restrict__ out_swi, float* __restrict__ scratch, u32* __restrict__ cnt,
    float route_scale, u32 rows, u32 width, u32 swi_n, u32 k_dim, u32 top_k, u32 flags) {
    __shared__ float part[2u * RG_WARPS * RG_MAX_ROWS];
    __shared__ u32 sm_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 bid = blockIdx.x, gdim = gridDim.x;
    u32 swi_base = width + ((flags & 512u) != 0u ? 1u : 0u);
    u32 router_g = (swi_base + 1u) >> 1u;
    bool scale_bf16 = (flags & 1024u) != 0u;
    bool scale_sig = (flags & 2048u) != 0u;
    bool swi_bf16 = (flags & 4096u) != 0u;

    u32 done_r = 0u;
    for (u32 pair = bid; pair < router_g; pair += gdim) {
        u32 r0 = pair << 1u;
        u32 r1 = r0 + 1u;
        bool has1 = (r1 < swi_base);
        bool is_scale0 = (r0 == width);
        bool is_scale1 = has1 && (r1 == width);
        const u16* wr0 = is_scale0 ? w_scale : (w_router + u64(r0) * u64(k_dim));
        const u16* wr1 = is_scale1 ? w_scale : (has1 ? (w_router + u64(r1) * u64(k_dim)) : wr0);
        float acc0[RG_MAX_ROWS], acc1[RG_MAX_ROWS];
        if (rows == RG_MAX_ROWS) {
            rg_accum_pair<X_BF16, true>(xp, wr0, wr1, has1, RG_MAX_ROWS, k_dim, tid, acc0, acc1);
        } else {
            rg_accum_pair<X_BF16, false>(xp, wr0, wr1, has1, rows, k_dim, tid, acc0, acc1);
        }
#pragma unroll
        for (u32 r = 0u; r < RG_MAX_ROWS; r++) {
            if (r >= rows) break;
            float w0 = prim::wave_sum_f32(acc0[r]);
            if (lane == 0u) part[warp * RG_MAX_ROWS + r] = w0;
            if (has1) {
                float w1 = prim::wave_sum_f32(acc1[r]);
                if (lane == 0u) part[(RG_WARPS + warp) * RG_MAX_ROWS + r] = w1;
            }
        }
        prim::block_sync();
        if (tid < rows) {
            float v0 = 0.0f;
#pragma unroll
            for (u32 wi = 0u; wi < RG_WARPS; wi++) v0 += part[wi * RG_MAX_ROWS + tid];
            if (is_scale0) {
                float sv = scale_sig ? (1.0f / (1.0f + expf(-v0))) : v0;
                rg_store_f(out_scale, tid, sv, scale_bf16);
            } else {
                scratch[u64(tid) * u64(width) + r0] = v0;
            }
            if (has1) {
                float v1 = 0.0f;
#pragma unroll
                for (u32 wi = 0u; wi < RG_WARPS; wi++) {
                    v1 += part[(RG_WARPS + wi) * RG_MAX_ROWS + tid];
                }
                if (is_scale1) {
                    float sv = scale_sig ? (1.0f / (1.0f + expf(-v1))) : v1;
                    rg_store_f(out_scale, tid, sv, scale_bf16);
                } else {
                    scratch[u64(tid) * u64(width) + r1] = v1;
                }
            }
        }
        if (tid == 0u) {
            if (!is_scale0) done_r++;
            if (has1 && !is_scale1) done_r++;
        }
        prim::block_sync();
    }
    if (tid == 0u) {
        u32 last = 0u;
        if (done_r > 0u) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            last = (prim::fetch_add_gpu(cnt, done_r) + done_r == width) ? 1u : 0u;
            if (last != 0u) prim::store_relaxed_gpu(cnt, 0u);
        }
        sm_last = last;
    }
    prim::block_sync();
    if (sm_last != 0u) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        for (u32 r = warp; r < rows; r += RG_WARPS) {
            rg_route_dispatch(scratch, bias, out_gates, out_ids, route_scale, r, width, top_k,
                              flags, lane);
        }
        if (swi_n > 0u) prim::block_sync();
    }
    for (u32 col = bid; col < swi_n; col += gdim) {
        const u16* wrg = w_gate + u64(col) * u64(k_dim);
        const u16* wru = w_up + u64(col) * u64(k_dim);
        float ag[RG_MAX_ROWS], au[RG_MAX_ROWS];
        if (rows == RG_MAX_ROWS) {
            rg_accum_pair<X_BF16, true>(xp, wrg, wru, true, RG_MAX_ROWS, k_dim, tid, ag, au);
        } else {
            rg_accum_pair<X_BF16, false>(xp, wrg, wru, true, rows, k_dim, tid, ag, au);
        }
#pragma unroll
        for (u32 r = 0u; r < RG_MAX_ROWS; r++) {
            if (r >= rows) break;
            float wg = prim::wave_sum_f32(ag[r]);
            float wu = prim::wave_sum_f32(au[r]);
            if (lane == 0u) {
                part[warp * RG_MAX_ROWS + r] = wg;
                part[(RG_WARPS + warp) * RG_MAX_ROWS + r] = wu;
            }
        }
        prim::block_sync();
        if (tid < rows) {
            float vg = 0.0f, vu = 0.0f;
#pragma unroll
            for (u32 wi = 0u; wi < RG_WARPS; wi++) {
                vg += part[wi * RG_MAX_ROWS + tid];
                vu += part[(RG_WARPS + wi) * RG_MAX_ROWS + tid];
            }
            rg_store_f(
                out_swi, u64(tid) * u64(swi_n) + col, (vg / (1.0f + expf(-vg))) * vu, swi_bf16);
        }
        if (col + gdim < swi_n) prim::block_sync();
    }
}

}  // namespace

#define RG_ENTRY(NAME, CALL)                                                                      \
    extern "C" __global__ RG_BOUNDS void NAME(                                                    \
        const void* __restrict__ xp, const u16* __restrict__ w_router,                            \
        const u8* __restrict__ bias, const u16* __restrict__ w_scale,                             \
        const u16* __restrict__ w_gate, const u16* __restrict__ w_up,                             \
        void* __restrict__ out_gates, u32* __restrict__ out_ids, void* __restrict__ out_scale,    \
        void* __restrict__ out_swi, float* __restrict__ scratch, u32* __restrict__ cnt,           \
        float route_scale, u32 rows, u32 width, u32 swi_n, u32 k_dim, u32 top_k, u32 flags) {     \
        (void)rows;                                                                               \
        CALL;                                                                                     \
    }

RG_ENTRY(rocm_route_gemv_f32,
         (rg_body_1<false, 8u>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids,
                               out_scale, out_swi, scratch, cnt, route_scale, width, swi_n, k_dim,
                               top_k, flags)))
RG_ENTRY(rocm_route_gemv_bf16,
         (rg_body_1<true, 8u>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids,
                              out_scale, out_swi, scratch, cnt, route_scale, width, swi_n, k_dim,
                              top_k, flags)))
RG_ENTRY(rocm_route_wide_f32,
         (rg_body_1<false, 16u>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids,
                                out_scale, out_swi, scratch, cnt, route_scale, width, swi_n, k_dim,
                                top_k, flags)))
RG_ENTRY(rocm_route_wide_bf16,
         (rg_body_1<true, 16u>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids,
                               out_scale, out_swi, scratch, cnt, route_scale, width, swi_n, k_dim,
                               top_k, flags)))
RG_ENTRY(rocm_route_many_f32,
         (rg_body_m<false>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids,
                           out_scale, out_swi, scratch, cnt, route_scale, rows, width, swi_n, k_dim,
                           top_k, flags)))
RG_ENTRY(rocm_route_many_bf16,
         (rg_body_m<true>(xp, w_router, bias, w_scale, w_gate, w_up, out_gates, out_ids, out_scale,
                          out_swi, scratch, cnt, route_scale, rows, width, swi_n, k_dim, top_k,
                          flags)))

#undef RG_ENTRY

#undef RG_BOUNDS

#endif  // defined(TESSERA_HIP)
