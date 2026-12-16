// RDNA 3/3.5 HIP causal conv1d kernels with fused epilogues.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

#ifndef RCV_BR
#define RCV_BR 64u
#endif
constexpr u32 RCV_MAX_H = 16u;
constexpr u32 RCV_THREADS = 256u;

TESSERA_FN float4 rcv_bf16x4(uint2 u) {
    return make_float4(
        __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xffff0000u));
}

TESSERA_FN float4 rcv_load4(const u8* p, u64 at, bool bf16) {
    if (bf16) {
        return rcv_bf16x4(*reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + at));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + at);
}

TESSERA_FN void rcv_store4(u8* p, u64 at, float4 v, bool bf16) {
    if (bf16) {
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + at) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + at) = v;
    }
}

TESSERA_FN float4 rcv_fma4(float4 a, float4 b, float4 c) {
    return make_float4(
        fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y),
        fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
}

TESSERA_FN float4 rcv_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

TESSERA_FN float4 rcv_add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

TESSERA_FN float4 rcv_load_bias4(const u8* res, u32 c0, u32 post_mode) {
    if (post_mode == 4u) return rcv_load4(res, c0, false);
    if (post_mode == 5u) return rcv_load4(res, c0, true);
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float4 rcv_post(float4 last4, float4 cur, const u8* res, u64 at,
                           u32 post_mode, float post_scale, float4 bias4, bool res_bf16) {
    if (post_mode >= 3u) {
        if (post_mode >= 4u) last4 = rcv_add4(last4, bias4);
        return make_float4(
            last4.x / (1.0f + expf(-last4.x)), last4.y / (1.0f + expf(-last4.y)),
            last4.z / (1.0f + expf(-last4.z)), last4.w / (1.0f + expf(-last4.w)));
    }
    if (post_mode == 0u) return last4;
    float4 s = make_float4(post_scale, post_scale, post_scale, post_scale);
    float4 val = rcv_mul4(rcv_add4(cur, last4), s);
    if (post_mode == 2u) {
        val = rcv_add4(val, rcv_load4(res, at, res_bf16));
    }
    return val;
}

template <u32 TAPS>
TESSERA_FN void rcv_load_taps_const(const u8* w_raw, u32 c0, bool w_bf16, float4 tw[TAPS]) {
    if constexpr (TAPS == 4u) {
        float4 r0, r1, r2, r3;
        if (w_bf16) {
            const uint4* wb = reinterpret_cast<const uint4*>(w_raw + (u64(c0) << 3u));
            uint4 q0 = wb[0], q1 = wb[1];
            r0 = rcv_bf16x4(make_uint2(q0.x, q0.y));
            r1 = rcv_bf16x4(make_uint2(q0.z, q0.w));
            r2 = rcv_bf16x4(make_uint2(q1.x, q1.y));
            r3 = rcv_bf16x4(make_uint2(q1.z, q1.w));
        } else {
            const float4* wf = reinterpret_cast<const float4*>(w_raw);
            r0 = wf[c0]; r1 = wf[c0 + 1u]; r2 = wf[c0 + 2u]; r3 = wf[c0 + 3u];
        }
        tw[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        tw[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
        tw[2] = make_float4(r0.z, r1.z, r2.z, r3.z);
        tw[3] = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}

template <u32 HLEN>
TESSERA_FN void rcv_store_keep(float* keep, u32 s, u32 width, u32 c0, const float4 hist[HLEN]) {
    u64 sbase = u64(s) * u64(HLEN) * u64(width) + u64(c0);
#pragma unroll
    for (u32 k = 0u; k < HLEN; k++) {
        *reinterpret_cast<float4*>(keep + sbase + u64(k) * u64(width)) = hist[k];
    }
}

// Block-parallel check whether `target` appears in `[from, rows)`.
TESSERA_FN bool rcv_slot_after(
    const u32* slots, u32 from, u32 rows, u32 target, int tg_sg[8]) {
    if (from >= rows) return false;
    if (slots[from] == target) return true;
    u32 tid = threadIdx.x;
    int found = 0;
    for (u32 p = from + 1u + tid; p < rows; p += blockDim.x) {
        if (slots[p] == target) { found = 1; break; }
    }
    int sg = prim::wave_max_i32(found);
    u32 n_sg = blockDim.x >> 5u;
    if ((tid & 31u) == 0u) tg_sg[tid >> 5u] = sg;
    prim::block_sync();
    int any = 0;
    for (u32 i = 0u; i < n_sg; i++) any |= tg_sg[i];
    prim::block_sync();
    return any != 0;
}

struct RcvHistMeta {
    u32 rec_r[RCV_MAX_H + 1u];
    u32 rec_pos[RCV_MAX_H + 1u];
    u32 eff_r;
    u32 have_hist;
    u32 hit_zero;
};

// Uniform scan: tid 0 builds recent row indices in LDS.
TESSERA_FN void rcv_scan_hist_lds(
    const u32* slots, const u32* positions, u32 s, u32 r_start,
    u32 hist_len, bool include_cur, RcvHistMeta& sm) {
    if (threadIdx.x == 0u) {
        u32 want = include_cur ? hist_len : (hist_len + 1u);
        u32 cnt = 0u;
        bool hit_zero = false;
        for (int p = static_cast<int>(r_start); p >= 0; p--) {
            if (slots[p] != s) continue;
            u32 pp = positions[p];
            if (cnt > 0u && pp == sm.rec_pos[cnt - 1u]) {
                sm.rec_r[cnt - 1u] = static_cast<u32>(p);
            } else {
                if (cnt > 0u && sm.rec_pos[cnt - 1u] == 0u) { hit_zero = true; break; }
                if (cnt == want) break;
                sm.rec_r[cnt] = static_cast<u32>(p);
                sm.rec_pos[cnt] = pp;
                cnt++;
            }
        }
        if (cnt > 0u && sm.rec_pos[cnt - 1u] == 0u) hit_zero = true;
        u32 skip = include_cur ? 0u : 1u;
        sm.eff_r = (cnt > 0u) ? sm.rec_r[0] : r_start;
        u32 have = (cnt > skip) ? (cnt - skip) : 0u;
        sm.have_hist = (have > hist_len) ? hist_len : have;
        sm.hit_zero = hit_zero ? 1u : 0u;
    }
    prim::block_sync();
}

// Compile-time specialized taps=4, dilation=DIL (hist_len = 3*DIL).
template <u32 DIL>
TESSERA_FN void rcv_fixed_body(
    const u8* x, const u8* w_raw, const u32* slots, const u32* positions,
    const float* state, const u8* res, u8* out, float* keep,
    u32 seqs, u32 width, u32 rows, u32 mode, u32 io_flags, u32 post_mode, float post_scale,
    u32 store) {
    constexpr u32 HLEN = 3u * DIL;
    __shared__ RcvHistMeta sm;
    __shared__ int tg_last_sg[8];

    u32 tid = threadIdx.x;
    u32 c0 = (blockIdx.x * blockDim.x + tid) * 4u;
    if (rows == 0u) return;
    bool wb = (io_flags & 1u) != 0u;
    bool xb = (io_flags & 2u) != 0u;
    bool ob = (io_flags & 4u) != 0u;
    bool rb = (io_flags & 8u) != 0u;

    auto step_fn = [](float4 cur, float4 hist[HLEN], const float4 tw[4]) -> float4 {
        float4 sum = rcv_fma4(hist[0], tw[0],
            rcv_fma4(hist[DIL], tw[1], rcv_fma4(hist[2u * DIL], tw[2], rcv_mul4(cur, tw[3]))));
#pragma unroll
        for (u32 k = 0u; k + 1u < HLEN; k++) hist[k] = hist[k + 1u];
        hist[HLEN - 1u] = cur;
        return sum;
    };

    auto fill_hist = [&](u32 s, bool include_cur, float4 hist[HLEN]) {
        u32 skip = include_cur ? 0u : 1u;
        u32 have = sm.have_hist;
        u32 need = HLEN - have;
        u64 sbase = u64(s) * u64(HLEN) * u64(width) + u64(c0);
#pragma unroll
        for (u32 k = 0u; k < HLEN; k++) {
            if (k < need) {
                hist[k] = (sm.hit_zero != 0u)
                    ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                    : *reinterpret_cast<const float4*>(state + sbase + u64(k + have) * u64(width));
            } else {
                u32 idx = HLEN - 1u - k;
                u32 rr = sm.rec_r[skip + idx];
                hist[k] = rcv_load4(x, u64(rr) * u64(width) + u64(c0), xb);
            }
        }
    };

    if (mode == 2u) {
        u32 s = blockIdx.y;
        if (s >= seqs) return;
        bool active = (c0 < width);
        u32 lane = tid & 31u;
        float4 tw[4];
        float4 bias4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        u64 sbase = u64(s) * u64(HLEN) * u64(width) + u64(c0);
        float4 hist[HLEN];
        bool loaded = false;
        u32 prev = 0xFFFFFFFFu;
        float4 last4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 b = 0u; b < rows; b += 32u) {
            u32 mask = u32(__ballot((b + lane < rows) && (slots[b + lane] == s)));
            while (mask != 0u) {
                u32 r = b + u32(__ffs(mask) - 1);
                mask &= mask - 1u;
                u32 pos = positions[r];
                if (!loaded) {
                    loaded = true;
                    if (active) {
                        rcv_load_taps_const<4u>(w_raw, c0, wb, tw);
                        bias4 = rcv_load_bias4(res, c0, post_mode);
                        if (pos == 0u) {
#pragma unroll
                            for (u32 k = 0u; k < HLEN; k++) hist[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        } else {
#pragma unroll
                            for (u32 k = 0u; k < HLEN; k++) {
                                hist[k] = *reinterpret_cast<const float4*>(state + sbase + u64(k) * u64(width));
                            }
                        }
                    }
                } else if (pos == 0u && prev != 0u && active) {
#pragma unroll
                    for (u32 k = 0u; k < HLEN; k++) hist[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (active) {
                    u64 at = u64(r) * u64(width) + u64(c0);
                    float4 cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (pos != prev) {
                        cur = rcv_load4(x, at, xb);
                        last4 = step_fn(cur, hist, tw);
                    } else if (post_mode == 1u || post_mode == 2u) {
                        cur = rcv_load4(x, at, xb);
                    }
                    rcv_store4(out, at, rcv_post(last4, cur, res, at, post_mode, post_scale, bias4, rb), ob);
                }
                prev = pos;
            }
        }
        if (loaded && store != 0u && active) {
            rcv_store_keep<HLEN>(keep, s, width, c0, hist);
        }
        return;
    }

    if (mode == 0u) {
        u32 r0 = blockIdx.y * RCV_BR;
        if (r0 >= rows) return;
        u32 r1 = (rows < r0 + RCV_BR) ? rows : (r0 + RCV_BR);
        bool active = (c0 < width);
        float4 tw[4];
        float4 bias4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            rcv_load_taps_const<4u>(w_raw, c0, wb, tw);
            bias4 = rcv_load_bias4(res, c0, post_mode);
        }
        u32 cur_s = 0xFFFFFFFFu, prev = 0xFFFFFFFFu;
        float4 hist[HLEN];
        float4 last4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 r = r0; r < r1; r++) {
            u32 s = slots[r], pos = positions[r];
            u64 at = u64(r) * u64(width) + u64(c0);
            if (s != cur_s) {
                if (store != 0u && cur_s != 0xFFFFFFFFu &&
                    !rcv_slot_after(slots, r + 1u, rows, cur_s, tg_last_sg)) {
                    if (active) rcv_store_keep<HLEN>(keep, cur_s, width, c0, hist);
                }
                rcv_scan_hist_lds(slots, positions, s, r, HLEN, false, sm);
                if (active) {
                    fill_hist(s, false, hist);
                    float4 eff_cur = rcv_load4(x, u64(sm.eff_r) * u64(width) + u64(c0), xb);
                    last4 = step_fn(eff_cur, hist, tw);
                    float4 cur = (sm.eff_r == r || post_mode == 0u || post_mode >= 3u)
                        ? eff_cur : rcv_load4(x, at, xb);
                    rcv_store4(out, at, rcv_post(last4, cur, res, at, post_mode, post_scale, bias4, rb), ob);
                }
                prev = pos;
                cur_s = s;
                if (r + 1u < r1) prim::block_sync();
            } else {
                if (active) {
                    if (pos == 0u && prev != 0u) {
#pragma unroll
                        for (u32 k = 0u; k < HLEN; k++) hist[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    float4 cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (pos != prev) {
                        cur = rcv_load4(x, at, xb);
                        last4 = step_fn(cur, hist, tw);
                    } else if (post_mode == 1u || post_mode == 2u) {
                        cur = rcv_load4(x, at, xb);
                    }
                    rcv_store4(out, at, rcv_post(last4, cur, res, at, post_mode, post_scale, bias4, rb), ob);
                }
                prev = pos;
            }
        }
        if (store != 0u && cur_s != 0xFFFFFFFFu &&
            !rcv_slot_after(slots, r1, rows, cur_s, tg_last_sg)) {
            if (active) rcv_store_keep<HLEN>(keep, cur_s, width, c0, hist);
        }
        return;
    }

    // Mode 1 commits each slot's final kept history.
    u32 s = blockIdx.y;
    if (s >= seqs) return;
    int my_last = -1;
    for (int r = static_cast<int>(rows) - 1 - static_cast<int>(tid); r >= 0; r -= static_cast<int>(blockDim.x)) {
        if (slots[r] == s) { my_last = r; break; }
    }
    int sg_last = prim::wave_max_i32(my_last);
    u32 n_sg = blockDim.x >> 5u;
    if ((tid & 31u) == 0u) tg_last_sg[tid >> 5u] = sg_last;
    prim::block_sync();
    int r_last = -1;
    for (u32 i = 0u; i < n_sg; i++) r_last = (tg_last_sg[i] > r_last) ? tg_last_sg[i] : r_last;
    if (r_last < 0) return;

    rcv_scan_hist_lds(slots, positions, s, static_cast<u32>(r_last), HLEN, true, sm);
    if (c0 >= width) return;
    float4 hist[HLEN];
    fill_hist(s, true, hist);
    rcv_store_keep<HLEN>(keep, s, width, c0, hist);
}

}  // namespace

// Entries fix taps and dilation, so skip those arguments.
#define RCV_ENTRY(NAME, DIL)                                                           \
    extern "C" __global__ __launch_bounds__(RCV_THREADS) void NAME(                    \
        const u8* x, const u8* w_raw, const u32* slots, const u32* positions,          \
        const float* state, const u8* res, u8* out, float* keep, u32 seqs, u32 width,  \
        u32, u32, u32 rows, u32 mode, u32 io_flags, u32 post_mode, float post_scale,   \
        u32 store) {                                                                   \
        rcv_fixed_body<DIL>(x, w_raw, slots, positions, state, res, out, keep, seqs,   \
                            width, rows, mode, io_flags, post_mode, post_scale, store); \
    }

RCV_ENTRY(rocm_conv_t4_d1, 1u)
RCV_ENTRY(rocm_conv_t4_d3, 3u)
#undef RCV_ENTRY

#endif  // defined(TESSERA_HIP)
