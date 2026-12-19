// CUDA fused sqrt-softplus MoE router for DeepSeek-V4.1.
#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float dsr_ld(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void dsr_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float dsr_rnd(float v, u32 bf16) {
    return (bf16 != 0u) ? prim::round_bf16(v) : v;
}

TESSERA_FN u32 dsr_ord(float v) {
    u32 b = __float_as_uint(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

TESSERA_FN void dsr_shfl_max(u64& key, float& sc) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        u32 olo = __shfl_xor_sync(0xffffffffu, u32(key), mask);
        u32 ohi = __shfl_xor_sync(0xffffffffu, u32(key >> 32u), mask);
        float osc = __shfl_xor_sync(0xffffffffu, sc, mask);
        u64 okey = (u64(ohi) << 32u) | u64(olo);
        if (okey > key) {
            key = okey;
            sc = osc;
        }
    }
}

TESSERA_FN float dsr_gm(
    const void* guard_src, u32 row, u32 bos_token, u32 flags, u32 tok_off) {
    if (((flags >> 14u) & 1u) == 0u) return 0.0f;
    if (((flags >> 15u) & 1u) != 0u) {
        u32 tok = static_cast<const u32*>(guard_src)[u64(row) + u64(tok_off)];
        return (tok == bos_token) ? 0.0f : 1.0f;
    }
    return dsr_ld(guard_src, u64(row), (flags >> 16u) & 1u);
}

TESSERA_FN void dsr_eval(
    const void* raw, const void* bias_t, const void* bias_v, const void* guard,
    u64 base, u32 idx, float inv_temp, float sqrt_up, float sqrt_dn,
    float tm, float vm, float gm, u32 flags, float neg_inf, u32& ord, float& sc) {
    float x = dsr_ld(raw, base + u64(idx), flags & 1u);
    if (inv_temp != 1.0f) x *= inv_temp;
    float ax = fabsf(x);
    float sp = fmaxf(x, 0.0f) + log1pf(expf(-ax));
    float s = sp * sqrt_up;
    sc = (s > 0.0f) ? (sqrtf(fmaxf(s, 1e-6f)) * sqrt_dn) : 0.0f;
    sc = dsr_rnd(sc, (flags >> 1u) & 1u);
    u32 add_bf16 = (flags >> 5u) & 1u;
    float bt = dsr_rnd(sc + dsr_ld(bias_t, u64(idx), (flags >> 2u) & 1u), add_bf16);
    float v = bt;
    if (((flags >> 10u) & 1u) != 0u) {
        float bv = dsr_rnd(sc + dsr_ld(bias_v, u64(idx), (flags >> 3u) & 1u), add_bf16);
        u32 mul_bf16 = (flags >> 6u) & 1u;
        float pt = dsr_rnd(bt * tm, mul_bf16);
        float pv = dsr_rnd(bv * vm, mul_bf16);
        v = dsr_rnd(pt + pv, (flags >> 7u) & 1u);
    }
    if (((flags >> 14u) & 1u) != 0u) {
        float g = dsr_ld(guard, u64(idx), (flags >> 17u) & 1u);
        float gp = dsr_rnd(gm * g, (flags >> 18u) & 1u);
        v = dsr_rnd(v + gp, (flags >> 19u) & 1u);
    }
    ord = (v > neg_inf) ? dsr_ord(v) : 0u;
}

TESSERA_FN void dsr_store(
    void* out_gates, u32* out_ids, u32 row, u32 lane, u32 k, u32 my_idx,
    float my_sc, float ordered_sum, float route_scale, u32 flags) {
    if (lane < k) {
        u64 out_base = u64(row) * u64(k) + u64(lane);
        if (((flags >> 12u) & 1u) != 0u) out_ids[out_base] = my_idx;
        float g = (((flags >> 11u) & 1u) != 0u)
            ? ((ordered_sum == 0.0f) ? 0.0f : (my_sc / ordered_sum))
            : my_sc;
        g = dsr_rnd(g, (flags >> 8u) & 1u);
        dsr_st(out_gates, out_base, g * route_scale, (flags >> 9u) & 1u);
    }
}

template <u32 SLOTS>
TESSERA_FN void ds41_route_body(
    const void* raw, const void* bias_t, const void* bias_v, const void* mask,
    const void* guard, const void* guard_src, void* out_gates, u32* out_ids,
    float inv_temp, float sqrt_up, float sqrt_dn, float route_scale,
    u32 rows, u32 width, u32 k, u32 flags, u32 bos_token, u32 tok_off) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 warps_per_cta = blockDim.x >> 5u;
    u32 row = blockIdx.x * warps_per_cta + warp;
    if (row >= rows) return;

    float tm = 1.0f;
    float vm = 0.0f;
    if (((flags >> 10u) & 1u) != 0u) {
        tm = dsr_ld(mask, u64(row), (flags >> 4u) & 1u);
        vm = dsr_rnd(1.0f - tm, (flags >> 13u) & 1u);
    }
    float gm = dsr_gm(guard_src, row, bos_token, flags, tok_off);

    float neg_inf = __uint_as_float(0xff800000u);
    u64 base = u64(row) * u64(width);
    u32 ro[SLOTS];
    float rs[SLOTS];
    u32 best_ord = 0u;
    u32 best_idx = 0xffffffffu;
    u32 best_slot = 0u;
    float best_sc = 0.0f;

#pragma unroll
    for (u32 j = 0u; j < SLOTS; j++) {
        u32 idx = j * 32u + lane;
        u32 ord = 0u;
        float sc = 0.0f;
        if (idx < width) {
            dsr_eval(raw, bias_t, bias_v, guard, base, idx, inv_temp, sqrt_up,
                     sqrt_dn, tm, vm, gm, flags, neg_inf, ord, sc);
        }
        ro[j] = ord;
        rs[j] = sc;
        if (ord > best_ord) {
            best_ord = ord;
            best_idx = idx;
            best_slot = j;
            best_sc = sc;
        }
    }

    float my_sc = 0.0f;
    float ordered_sum = 0.0f;
    u32 my_idx = width;
    for (u32 p = 0u; p < k; p++) {
        u64 cur_k = (best_ord != 0u)
            ? ((u64(best_ord) << 32u) | u64(0xffffffffu - best_idx))
            : 0ull;
        u64 mk = cur_k;
        float ms = best_sc;
        dsr_shfl_max(mk, ms);
        bool valid = (mk != 0ull);
        if (valid && cur_k == mk) {
            u32 old = best_slot;
            best_ord = 0u;
            best_idx = 0xffffffffu;
            best_slot = 0u;
            best_sc = 0.0f;
#pragma unroll
            for (u32 j = 0u; j < SLOTS; j++) {
                if (j == old) ro[j] = 0u;
                if (ro[j] > best_ord) {
                    best_ord = ro[j];
                    best_idx = j * 32u + lane;
                    best_slot = j;
                    best_sc = rs[j];
                }
            }
        }
        if (valid) ordered_sum += ms;
        if (lane == p) {
            my_sc = valid ? ms : 0.0f;
            my_idx = valid ? (0xffffffffu - u32(mk)) : width;
        }
    }
    dsr_store(out_gates, out_ids, row, lane, k, my_idx, my_sc, ordered_sum, route_scale, flags);
}

template <u32 WARPS>
TESSERA_FN void ds41_route_wide(
    const void* raw, const void* bias_t, const void* bias_v, const void* mask,
    const void* guard, const void* guard_src, void* out_gates, u32* out_ids,
    float inv_temp, float sqrt_up, float sqrt_dn, float route_scale,
    u32 rows, u32 width, u32 k, u32 flags, u32 bos_token, u32 tok_off) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 idx = threadIdx.x;
    u32 warp = idx >> 5u;
    u32 lane = idx & 31u;
    float tm = 1.0f;
    float vm = 0.0f;
    if (((flags >> 10u) & 1u) != 0u) {
        tm = dsr_ld(mask, u64(row), (flags >> 4u) & 1u);
        vm = dsr_rnd(1.0f - tm, (flags >> 13u) & 1u);
    }
    float gm = dsr_gm(guard_src, row, bos_token, flags, tok_off);
    float neg_inf = __uint_as_float(0xff800000u);
    u32 ord = 0u;
    float sc = 0.0f;
    if (idx < width) {
        dsr_eval(raw, bias_t, bias_v, guard, u64(row) * u64(width), idx, inv_temp,
                 sqrt_up, sqrt_dn, tm, vm, gm, flags, neg_inf, ord, sc);
    }
    u64 key = (ord != 0u) ? ((u64(ord) << 32u) | u64(0xffffffffu - idx)) : 0ull;
    __shared__ u64 sm_key[WARPS * 32u];
    __shared__ float sm_sc[WARPS * 32u];
    for (u32 p = 0u; p < k; p++) {
        u64 mk = key;
        float ms = sc;
        dsr_shfl_max(mk, ms);
        if (mk != 0ull && key == mk) key = 0ull;
        if (lane == 0u) {
            sm_key[warp * k + p] = mk;
            sm_sc[warp * k + p] = ms;
        }
    }
    __syncthreads();
    if (warp != 0u) return;
    u32 pos = 0u;
    u64 cur_k = (lane < WARPS) ? sm_key[lane * k] : 0ull;
    float cur_s = (lane < WARPS) ? sm_sc[lane * k] : 0.0f;
    float my_sc = 0.0f;
    float ordered_sum = 0.0f;
    u32 my_idx = width;
    for (u32 p = 0u; p < k; p++) {
        u64 mk = cur_k;
        float ms = cur_s;
        dsr_shfl_max(mk, ms);
        bool valid = (mk != 0ull);
        if (valid && lane < WARPS && cur_k == mk) {
            pos++;
            cur_k = (pos < k) ? sm_key[lane * k + pos] : 0ull;
            cur_s = (pos < k) ? sm_sc[lane * k + pos] : 0.0f;
        }
        if (valid) ordered_sum += ms;
        if (lane == p) {
            my_sc = valid ? ms : 0.0f;
            my_idx = valid ? (0xffffffffu - u32(mk)) : width;
        }
    }
    dsr_store(out_gates, out_ids, row, lane, k, my_idx, my_sc, ordered_sum, route_scale, flags);
}

}  // namespace

#define DS41_ROUTE_PARAMS                                                    \
    const void* raw, const void* bias_t, const void* bias_v,                 \
        const void* mask, const void* guard, const void* guard_src,          \
        void* out_gates, u32* out_ids, float inv_temp, float sqrt_up,        \
        float sqrt_dn, float route_scale, u32 rows, u32 width, u32 k,        \
        u32 flags, u32 bos_token, u32 tok_off

#define DS41_ROUTE_ARGS                                                      \
    raw, bias_t, bias_v, mask, guard, guard_src, out_gates, out_ids,         \
        inv_temp, sqrt_up, sqrt_dn, route_scale, rows, width, k, flags,      \
        bos_token, tok_off

#define DS41_ROUTE_THREADS 128
#define DS41_ROUTE_W256_THREADS 256
#define DS41_ROUTE_W384_THREADS 384
#define DS41_ROUTE_W512_THREADS 512

#define DS41_ROUTE_KERNEL(NAME, THREADS, IMPL, VAL) \
    extern "C" __global__ __launch_bounds__(THREADS) void NAME(DS41_ROUTE_PARAMS) { \
        IMPL<VAL>(DS41_ROUTE_ARGS); \
    }

DS41_ROUTE_KERNEL(tessera_ds41_route_128, DS41_ROUTE_THREADS, ds41_route_body, 4u)
DS41_ROUTE_KERNEL(tessera_ds41_route_256, DS41_ROUTE_THREADS, ds41_route_body, 8u)
DS41_ROUTE_KERNEL(tessera_ds41_route_384, DS41_ROUTE_THREADS, ds41_route_body, 12u)
DS41_ROUTE_KERNEL(tessera_ds41_route_512, DS41_ROUTE_THREADS, ds41_route_body, 16u)
DS41_ROUTE_KERNEL(tessera_ds41_route_w128, DS41_ROUTE_THREADS, ds41_route_wide, 4u)
DS41_ROUTE_KERNEL(tessera_ds41_route_w256, DS41_ROUTE_W256_THREADS, ds41_route_wide, 8u)
DS41_ROUTE_KERNEL(tessera_ds41_route_w384, DS41_ROUTE_W384_THREADS, ds41_route_wide, 12u)
DS41_ROUTE_KERNEL(tessera_ds41_route_w512, DS41_ROUTE_W512_THREADS, ds41_route_wide, 16u)

#endif
