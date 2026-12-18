// RDNA 3/3.5 HIP causal conv1d kernels with fused epilogues.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 RCV_BR = 16u;
constexpr u32 RCV_MAX_H = 16u;
constexpr u32 RCV_THREADS = 256u;

TESSERA_FN float4 rcv_bf16x4(uint2 u) {
    return make_float4(
        __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xffff0000u));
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

TESSERA_FN float4 rcv_load_bias4(const float* res, u32 c0, u32 post_mode) {
    if (post_mode == 4u) return *reinterpret_cast<const float4*>(res + c0);
    if (post_mode == 5u) {
        return rcv_bf16x4(*reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(res) + c0));
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float4 rcv_post(float4 last4, float4 cur, const float* res, u64 at,
                           u32 post_mode, float post_scale, float4 bias4) {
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
        val = rcv_add4(val, *reinterpret_cast<const float4*>(res + at));
    }
    return val;
}

template <u32 TAPS>
TESSERA_FN void rcv_load_taps_const(const u8* w_raw, u32 c0, u32 w_bf16, float4 tw[TAPS]) {
    if constexpr (TAPS == 4u) {
        float4 r0, r1, r2, r3;
        if (w_bf16 != 0u) {
            const uint2* wb = reinterpret_cast<const uint2*>(w_raw);
            r0 = rcv_bf16x4(wb[c0]);
            r1 = rcv_bf16x4(wb[c0 + 1u]);
            r2 = rcv_bf16x4(wb[c0 + 2u]);
            r3 = rcv_bf16x4(wb[c0 + 3u]);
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
    const float* x, const u8* w_raw, const u32* slots, const u32* positions,
    const float* state, const float* res, float* out, float* keep,
    u32 seqs, u32 width, u32 rows, u32 mode, u32 w_bf16, u32 post_mode, float post_scale,
    u32 store) {
    constexpr u32 HLEN = 3u * DIL;
    __shared__ RcvHistMeta sm;
    __shared__ int tg_last_sg[8];

    u32 tid = threadIdx.x;
    u32 c0 = (blockIdx.x * blockDim.x + tid) * 4u;
    if (rows == 0u) return;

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
                hist[k] = *reinterpret_cast<const float4*>(x + u64(rr) * u64(width) + u64(c0));
            }
        }
    };

    if (mode == 2u) {
        u32 s = blockIdx.y;
        if (s >= seqs || c0 >= width) return;
        bool any = false;
        for (u32 r = 0u; r < rows; r++) {
            if (slots[r] == s) { any = true; break; }
        }
        if (!any) return;
        float4 tw[4];
        rcv_load_taps_const<4u>(w_raw, c0, w_bf16, tw);
        float4 bias4 = rcv_load_bias4(res, c0, post_mode);
        u64 sbase = u64(s) * u64(HLEN) * u64(width) + u64(c0);
        float4 hist[HLEN];
        bool loaded = false;
        u32 prev = 0xFFFFFFFFu;
        float4 last4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 r = 0u; r < rows; r++) {
            if (slots[r] != s) continue;
            u32 pos = positions[r];
            if (!loaded) {
                loaded = true;
                if (pos == 0u) {
#pragma unroll
                    for (u32 k = 0u; k < HLEN; k++) hist[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
#pragma unroll
                    for (u32 k = 0u; k < HLEN; k++) {
                        hist[k] = *reinterpret_cast<const float4*>(state + sbase + u64(k) * u64(width));
                    }
                }
            } else if (pos == 0u && prev != 0u) {
#pragma unroll
                for (u32 k = 0u; k < HLEN; k++) hist[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            u64 at = u64(r) * u64(width) + u64(c0);
            float4 cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pos != prev) {
                cur = *reinterpret_cast<const float4*>(x + at);
                last4 = step_fn(cur, hist, tw);
                prev = pos;
            } else if (post_mode == 1u || post_mode == 2u) {
                cur = *reinterpret_cast<const float4*>(x + at);
            }
            *reinterpret_cast<float4*>(out + at) =
                rcv_post(last4, cur, res, at, post_mode, post_scale, bias4);
        }
        if (loaded && store) {
#pragma unroll
            for (u32 k = 0u; k < HLEN; k++) {
                *reinterpret_cast<float4*>(keep + sbase + u64(k) * u64(width)) = hist[k];
            }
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
            rcv_load_taps_const<4u>(w_raw, c0, w_bf16, tw);
            bias4 = rcv_load_bias4(res, c0, post_mode);
        }
        u32 cur_s = 0xFFFFFFFFu, prev = 0xFFFFFFFFu;
        float4 hist[HLEN];
        float4 last4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 r = r0; r < r1; r++) {
            u32 s = slots[r], pos = positions[r];
            u64 at = u64(r) * u64(width) + u64(c0);
            if (s != cur_s) {
                rcv_scan_hist_lds(slots, positions, s, r, HLEN, false, sm);
                if (active) {
                    fill_hist(s, false, hist);
                    float4 eff_cur = *reinterpret_cast<const float4*>(x + u64(sm.eff_r) * u64(width) + u64(c0));
                    last4 = step_fn(eff_cur, hist, tw);
                    float4 cur = (sm.eff_r == r || post_mode == 0u || post_mode >= 3u)
                        ? eff_cur : *reinterpret_cast<const float4*>(x + at);
                    *reinterpret_cast<float4*>(out + at) =
                        rcv_post(last4, cur, res, at, post_mode, post_scale, bias4);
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
                        cur = *reinterpret_cast<const float4*>(x + at);
                        last4 = step_fn(cur, hist, tw);
                    } else if (post_mode == 1u || post_mode == 2u) {
                        cur = *reinterpret_cast<const float4*>(x + at);
                    }
                    *reinterpret_cast<float4*>(out + at) =
                        rcv_post(last4, cur, res, at, post_mode, post_scale, bias4);
                }
                prev = pos;
            }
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
    u64 sbase = u64(s) * u64(HLEN) * u64(width) + u64(c0);
#pragma unroll
    for (u32 k = 0u; k < HLEN; k++) {
        *reinterpret_cast<float4*>(keep + sbase + u64(k) * u64(width)) = hist[k];
    }
}

}  // namespace

// Entries fix taps and dilation, so skip those arguments.
#define RCV_ENTRY(NAME, DIL)                                                          \
    extern "C" __global__ __launch_bounds__(RCV_THREADS) void NAME(                   \
        const float* x, const u8* w_raw, const u32* slots, const u32* positions,      \
        const float* state, const float* res, float* out, float* keep, u32 seqs,      \
        u32 width, u32, u32, u32 rows, u32 mode, u32 w_bf16, u32 post_mode,           \
        float post_scale, u32 store) {                                                \
        rcv_fixed_body<DIL>(x, w_raw, slots, positions, state, res, out, keep, seqs,  \
                            width, rows, mode, w_bf16, post_mode, post_scale, store); \
    }

RCV_ENTRY(rocm_conv_t4_d1, 1u)
RCV_ENTRY(rocm_conv_t4_d3, 3u)
#undef RCV_ENTRY

#endif  // defined(TESSERA_HIP)
