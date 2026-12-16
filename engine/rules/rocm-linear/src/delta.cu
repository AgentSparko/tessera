// RDNA 3/3.5 HIP Gated DeltaNet ragged recurrence kernels.

#include <tessera/1/core>
#include "delta_wy.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 RDL_THREADS = 128u;
constexpr u32 RDL_NG_THREADS = 256u;
constexpr u32 RDL_CHUNK = 8u;
constexpr u32 RDL_DEC_MAX = 16u;

TESSERA_FN u32 rdl_warp_min(u32 v) {
    return prim::wave_min_u32(v);
}

TESSERA_FN float rdl_group_sum1(float x) {
    x += prim::wave_xor_f32(x, 4u);
    x += prim::wave_xor_f32(x, 8u);
    x += prim::wave_xor_f32(x, 16u);
    return x;
}

// N value columns of one key row as one vector.
template <u32 N>
struct alignas(4 * N) RdlVec {
    float v[N];
};

template <u32 N>
TESSERA_FN RdlVec<N> rdl_group_sum(RdlVec<N> a) {
#pragma unroll
    for (u32 n = 0u; n < N; n++) a.v[n] = rdl_group_sum1(a.v[n]);
    return a;
}

// One row: decay, write the value, answer the query.
template <u32 I_PER, u32 N>
TESSERA_FN RdlVec<N> rdl_step(
    RdlVec<N> S[I_PER], const float* k_row, const float* q_row,
    RdlVec<N> v_in, float fade, float beta, float scale) {
    RdlVec<N> p0 = {}, p1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        u32 b = g * 4u;
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            S[b].v[n] *= fade;
            S[b + 1u].v[n] *= fade;
            S[b + 2u].v[n] *= fade;
            S[b + 3u].v[n] *= fade;
            p0.v[n] = fmaf(S[b].v[n], k4.x, fmaf(S[b + 1u].v[n], k4.y, p0.v[n]));
            p1.v[n] = fmaf(S[b + 2u].v[n], k4.z, fmaf(S[b + 3u].v[n], k4.w, p1.v[n]));
        }
    }
    RdlVec<N> chg;
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = p0.v[n] + p1.v[n];
    chg = rdl_group_sum(chg);
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (v_in.v[n] - chg.v[n]) * beta;
    RdlVec<N> r0 = {}, r1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        float4 q4 = *reinterpret_cast<const float4*>(q_row + g * 4u);
        u32 b = g * 4u;
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            S[b].v[n] = fmaf(k4.x, chg.v[n], S[b].v[n]);
            S[b + 1u].v[n] = fmaf(k4.y, chg.v[n], S[b + 1u].v[n]);
            S[b + 2u].v[n] = fmaf(k4.z, chg.v[n], S[b + 2u].v[n]);
            S[b + 3u].v[n] = fmaf(k4.w, chg.v[n], S[b + 3u].v[n]);
            r0.v[n] = fmaf(S[b].v[n], q4.x, fmaf(S[b + 1u].v[n], q4.y, r0.v[n]));
            r1.v[n] = fmaf(S[b + 2u].v[n], q4.z, fmaf(S[b + 3u].v[n], q4.w, r1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) r0.v[n] += r1.v[n];
    r0 = rdl_group_sum(r0);
#pragma unroll
    for (u32 n = 0u; n < N; n++) r0.v[n] *= scale;
    return r0;
}

template <u32 DK>
struct RdlSmem {
    u32 first_sg[4];
    u32 r[RDL_CHUNK];
    u32 pos[RDL_CHUNK];
    float fade[RDL_CHUNK];
    float rate[RDL_CHUNK];
    float k[RDL_CHUNK][DK];
    float q[RDL_CHUNK][DK];
    u32 cnt;
    u32 next;
};

template <u32 DK>
TESSERA_FN void rdl_chunk_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PER = DK / 8u;
    constexpr u32 DK4 = DK / 4u;
    alignas(16) __shared__ RdlSmem<DK> sm;

    u32 j_tiles = (width + 31u) >> 5u;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 my_first = rows;
    for (u32 r = tid; r < rows; r += RDL_THREADS) {
        if (slots[r] == s) { my_first = r; break; }
    }
    u32 sg_first = rdl_warp_min(my_first);
    if (lane == 0u) sm.first_sg[sg] = sg_first;
    prim::block_sync();
    u32 f01 = (sm.first_sg[0] < sm.first_sg[1]) ? sm.first_sg[0] : sm.first_sg[1];
    u32 f23 = (sm.first_sg[2] < sm.first_sg[3]) ? sm.first_sg[2] : sm.first_sg[3];
    u32 cursor = (f01 < f23) ? f01 : f23;
    if (cursor >= rows) return;

    u32 kh = h / (heads / kv_heads);
    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * I_PER;
    u32 j_col = j_tile * 32u + sg * 8u + j_sub * 2u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * u64(DK) * u64(width);

    using V2 = RdlVec<2>;
    V2 S[I_PER];
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    V2 last2 = {};

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < RDL_CHUNK) {
                if (slots[r] == s) {
                    sm.r[cnt] = r;
                    sm.pos[cnt] = positions[r];
                    cnt++;
                }
                r++;
            }
            sm.cnt = cnt;
            sm.next = r;
        }
        prim::block_sync();

        u32 cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        if (tid < cnt) {
            u64 rh = u64(sm.r[tid]) * u64(heads) + u64(h);
            sm.fade[tid] = expf(decay[rh]);
            sm.rate[tid] = rate[rh];
        }
        if (lane < DK4) {
            for (u32 c = sg; c < cnt; c += 4u) {
                u64 kq_off = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(lane * 4u);
                *reinterpret_cast<float4*>(&sm.k[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(k + kq_off);
                *reinterpret_cast<float4*>(&sm.q[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(q + kq_off);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active_j) {
                if (sm.pos[0] == 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = V2{};
                } else {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) {
                        S[u] = *reinterpret_cast<const V2*>(
                            state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
                    }
                }
            }
        }
        prim::block_sync();

        if (active_j) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 r = sm.r[c], pos = sm.pos[c];
                if ((c > 0u || prev != 0xFFFFFFFFu) && pos == 0u && prev != 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = V2{};
                }
                u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
                if (pos == prev) {
                    if (i_part == 0u) *reinterpret_cast<V2*>(out + vo) = last2;
                } else {
                    V2 v2 = *reinterpret_cast<const V2*>(v + vo);
                    last2 = rdl_step<I_PER, 2u>(
                        S, &sm.k[c][i_base], &sm.q[c][i_base], v2, sm.fade[c], sm.rate[c], scale);
                    prev = pos;
                    if (i_part == 0u) *reinterpret_cast<V2*>(out + vo) = last2;
                }
            }
        }
        if (cursor < rows) prim::block_sync();
    }

    if (store && loaded && active_j) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            *reinterpret_cast<V2*>(
                keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
        }
    }
}

}  // namespace

#ifdef ROCM_DELTA_WAVES
#define RDL_BOUNDS_MIN(MINW) \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#define RDL_BOUNDS \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#define RDL_NG_BOUNDS \
    __launch_bounds__(RDL_NG_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#else
#define RDL_BOUNDS_MIN(MINW) \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#define RDL_BOUNDS __launch_bounds__(RDL_THREADS)
#define RDL_NG_BOUNDS __launch_bounds__(RDL_NG_THREADS)
#endif

TESSERA_FN float rdl_scalar(const void* p, u32 idx, bool bf16) {
    if (bf16) return __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float rdl_dot4_bf16(u32 lo_pair, u32 hi_pair, float h0, float h1, float h2, float cur) {
    float t0 = __uint_as_float(lo_pair << 16u), t1 = __uint_as_float(lo_pair & 0xffff0000u);
    float t2 = __uint_as_float(hi_pair << 16u), t3 = __uint_as_float(hi_pair & 0xffff0000u);
    return fmaf(cur, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
}

// Single-row 4-tap causal conv + SiLU + optional 128-wide RMS into LDS.
TESSERA_FN void rdl_conv4_head(
    const float* x, const u8* w, float* st, float* sm_dst,
    u32 s, u32 ch0, u32 width, u32 pos, bool w_bf16, bool do_rms, float eps, float scale, u32 lane) {
    u32 c = ch0 + (lane << 2u);
    u64 base = u64(s) * 3ull * u64(width) + u64(c);
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 cur = *reinterpret_cast<const float4*>(x + c);
    float4 h0 = z4, h1 = z4, h2 = z4;
    if (pos != 0u) {
        h0 = *reinterpret_cast<const float4*>(st + base);
        h1 = *reinterpret_cast<const float4*>(st + base + u64(width));
        h2 = *reinterpret_cast<const float4*>(st + base + 2ull * u64(width));
    }
    float4 sum;
    if (w_bf16) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + (u64(c) << 3u));
        uint4 q0 = wp[0], q1 = wp[1];
        sum = make_float4(
            rdl_dot4_bf16(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x),
            rdl_dot4_bf16(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y),
            rdl_dot4_bf16(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z),
            rdl_dot4_bf16(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w));
    } else {
        const float4* wp = reinterpret_cast<const float4*>(w) + c;
        float4 t = wp[0];
        sum.x = fmaf(cur.x, t.w, fmaf(h2.x, t.z, fmaf(h1.x, t.y, h0.x * t.x)));
        t = wp[1];
        sum.y = fmaf(cur.y, t.w, fmaf(h2.y, t.z, fmaf(h1.y, t.y, h0.y * t.x)));
        t = wp[2];
        sum.z = fmaf(cur.z, t.w, fmaf(h2.z, t.z, fmaf(h1.z, t.y, h0.z * t.x)));
        t = wp[3];
        sum.w = fmaf(cur.w, t.w, fmaf(h2.w, t.z, fmaf(h1.w, t.y, h0.w * t.x)));
    }
    *reinterpret_cast<float4*>(st + base) = h1;
    *reinterpret_cast<float4*>(st + base + u64(width)) = h2;
    *reinterpret_cast<float4*>(st + base + 2ull * u64(width)) = cur;
    float4 y = make_float4(
        sum.x / (1.0f + expf(-sum.x)), sum.y / (1.0f + expf(-sum.y)),
        sum.z / (1.0f + expf(-sum.z)), sum.w / (1.0f + expf(-sum.w)));
    if (do_rms) {
        float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
        for (u32 off = 16u; off > 0u; off >>= 1u) ss += prim::wave_xor_f32(ss, off);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        y = make_float4(
            __fmul_rn(__fmul_rn(y.x, inv), scale), __fmul_rn(__fmul_rn(y.y, inv), scale),
            __fmul_rn(__fmul_rn(y.z, inv), scale), __fmul_rn(__fmul_rn(y.w, inv), scale));
    }
    *reinterpret_cast<float4*>(sm_dst + (lane << 2u)) = y;
}

// Coalesced float4 decode body for 128-wide keys with optional norm+gate.
template <bool FUSE_NG>
TESSERA_FN void rdl_dec128_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, float eps,
    float decay_scale, u32 ng_flags) {
    constexpr u32 NW = FUSE_NG ? 8u : 4u;
    __shared__ u32 sm_r[RDL_DEC_MAX];
    __shared__ u32 sm_pos[RDL_DEC_MAX];
    __shared__ float sm_fade[RDL_DEC_MAX];
    __shared__ float sm_rate[RDL_DEC_MAX];
    alignas(16) __shared__ float sm_k[RDL_DEC_MAX][128];
    alignas(16) __shared__ float sm_q[RDL_DEC_MAX][128];
    alignas(16) __shared__ float sm_out[FUSE_NG ? RDL_DEC_MAX : 1u][128];
    __shared__ float sm_ss[FUSE_NG ? (RDL_DEC_MAX * 8u) : 1u];
    __shared__ u32 sm_cnt;

    u32 j_tiles = FUSE_NG ? 1u : ((width + 63u) >> 6u);
    u32 j_tile = FUSE_NG ? 0u : (blockIdx.x % j_tiles);
    u32 sh = FUSE_NG ? blockIdx.x : (blockIdx.x / j_tiles);
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        u32 cnt = 0u;
        for (u32 r = 0u; r < rows && cnt < RDL_DEC_MAX; r++) {
            if (slots[r] == s) {
                sm_r[cnt] = r;
                sm_pos[cnt] = positions[r];
                cnt++;
            }
        }
        sm_cnt = cnt;
    }
    prim::block_sync();
    u32 cnt = sm_cnt;
    if (cnt == 0u) return;

    u32 kh = h / (heads / kv_heads);
    if (tid < cnt) {
        u64 rh = u64(sm_r[tid]) * u64(heads) + u64(h);
        if constexpr (FUSE_NG) {
            if ((ng_flags & 4u) != 0u) {
                float av = decay[rh] + rdl_scalar(dt_bias, h, (ng_flags & 8u) != 0u);
                float sp = (av > 20.0f) ? av : log1pf(expf(av));
                float al = rdl_scalar(a_log, h, (ng_flags & 16u) != 0u);
                sm_fade[tid] = expf(decay_scale * expf(al) * sp);
                sm_rate[tid] = 1.0f / (1.0f + expf(-rate[rh]));
            } else {
                sm_fade[tid] = expf(decay[rh]);
                sm_rate[tid] = rate[rh];
            }
        } else {
            sm_fade[tid] = expf(decay[rh]);
            sm_rate[tid] = rate[rh];
        }
    }
    for (u32 c = sg; c < cnt; c += NW) {
        u64 kq_off = u64(sm_r[c] * kv_heads + kh) * 128ull + u64(lane * 4u);
        *reinterpret_cast<float4*>(&sm_k[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(k + kq_off);
        *reinterpret_cast<float4*>(&sm_q[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(q + kq_off);
    }

    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * 16u;
    u32 j_col = j_tile * 64u + sg * 16u + j_sub * 4u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * 128ull * u64(width);

    using V4 = RdlVec<4>;
    V4 S[16];
    if (active_j) {
        if (sm_pos[0] == 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = V4{};
        } else {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) {
                S[u] = *reinterpret_cast<const V4*>(
                    state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
            }
        }
    }
    prim::block_sync();

    if (!active_j) return;

    u32 prev = 0xFFFFFFFFu;
    V4 last4 = {};
    for (u32 c = 0u; c < cnt; c++) {
        u32 r = sm_r[c], pos = sm_pos[c];
        if (c > 0u && pos == 0u && prev != 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = V4{};
        }
        u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
        if (pos != prev) {
            V4 v4 = *reinterpret_cast<const V4*>(v + vo);
            last4 = rdl_step<16u, 4u>(
                S, &sm_k[c][i_base], &sm_q[c][i_base], v4, sm_fade[c], sm_rate[c], scale);
            prev = pos;
        }
        if constexpr (FUSE_NG) {
            if (i_part == 0u) {
                *reinterpret_cast<V4*>(&sm_out[c][j_col]) = last4;
                float ss = last4.v[0] * last4.v[0] + last4.v[1] * last4.v[1] +
                           last4.v[2] * last4.v[2] + last4.v[3] * last4.v[3];
                ss += prim::wave_xor_f32(ss, 1u);
                ss += prim::wave_xor_f32(ss, 2u);
                if (lane == 0u) sm_ss[c * 8u + sg] = ss;
            }
        } else {
            if (i_part == 0u) *reinterpret_cast<V4*>(out + vo) = last4;
        }
    }
    if (store) {
#pragma unroll
        for (u32 u = 0u; u < 16u; u++) {
            *reinterpret_cast<V4*>(
                keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
        }
    }
    if constexpr (FUSE_NG) {
        prim::block_sync();
        if (i_part < cnt) {
            bool silu = (ng_flags & 1u) != 0u;
            bool w_bf16 = (ng_flags & 2u) != 0u;
            float4 w4;
            if (w_bf16) {
                uint2 wb = *reinterpret_cast<const uint2*>(static_cast<const u16*>(w_norm) + j_col);
                w4 = make_float4(__uint_as_float(wb.x << 16u), __uint_as_float(wb.x & 0xFFFF0000u),
                                 __uint_as_float(wb.y << 16u),
                                 __uint_as_float(wb.y & 0xFFFF0000u));
            } else {
                w4 = *reinterpret_cast<const float4*>(static_cast<const float*>(w_norm) + j_col);
            }
            for (u32 c = i_part; c < cnt; c += 8u) {
                u32 sb = c * 8u;
                float tot = (sm_ss[sb + 0u] + sm_ss[sb + 1u]) + (sm_ss[sb + 2u] + sm_ss[sb + 3u]) +
                            (sm_ss[sb + 4u] + sm_ss[sb + 5u]) + (sm_ss[sb + 6u] + sm_ss[sb + 7u]);
                float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
                u64 vo = u64(sm_r[c] * heads + h) * u64(width) + u64(j_col);
                V4 l4 = *reinterpret_cast<const V4*>(&sm_out[c][j_col]);
                float4 z4 = *reinterpret_cast<const float4*>(z_gate + vo);
                auto gate = [&](float zv) {
                    float sgv = 1.0f / (1.0f + expf(-zv));
                    return silu ? (zv * sgv) : sgv;
                };
                V4 o4;
                o4.v[0] = l4.v[0] * inv * w4.x * gate(z4.x);
                o4.v[1] = l4.v[1] * inv * w4.y * gate(z4.y);
                o4.v[2] = l4.v[2] * inv * w4.z * gate(z4.z);
                o4.v[3] = l4.v[3] * inv * w4.w * gate(z4.w);
                *reinterpret_cast<V4*>(out + vo) = o4;
            }
        }
    }
}

// Coalesced float4 decode kernel for 128-wide keys (rows <= 16).
extern "C" __global__ RDL_BOUNDS_MIN(2) void rocm_delta_dec_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_dec128_body<false>(
        q, k, v, decay, rate, slots, positions, state, nullptr, nullptr, nullptr, nullptr, out,
        keep, scale, seqs, heads, kv_heads, width, rows, store, 0.0f, 0.0f, 0u);
}

// Fused 128-wide decode delta recurrence with RMSNorm and gate.
extern "C" __global__ RDL_NG_BOUNDS void rocm_delta_ng128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, float eps,
    float decay_scale, u32 ng_flags) {
    rdl_dec128_body<true>(
        q, k, v, decay, rate, slots, positions, state, w_norm, z_gate, dt_bias, a_log, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, eps, decay_scale, ng_flags);
}

// Fused decode causal conv + 128-wide delta recurrence + RMSNorm + gate.
extern "C" __global__ RDL_NG_BOUNDS void rocm_delta_conv128(
    const float* q_raw, const float* k_raw, const float* v_raw,
    const float* decay, const float* rate, const u32* slots, const u32* positions,
    const void* w_norm, const float* z_gate, const void* dt_bias, const void* a_log,
    const u8* wq, const u8* wk, const u8* wv,
    float* q_st, float* k_st, float* v_st, float* state, float* out,
    float scale, float eps, float decay_scale,
    float q_eps, float q_scale, float k_eps, float k_scale,
    u32 seqs, u32 heads, u32 kv_heads, u32 rows, u32 ng_flags) {
    constexpr u32 V_WARPS = (RDL_NG_THREADS >> 5u) - 2u;
    alignas(16) __shared__ float sm_q[128];
    alignas(16) __shared__ float sm_k[128];
    alignas(16) __shared__ float sm_v[V_WARPS][128];
    __shared__ float sm_ss[8];
    __shared__ u32 sm_r[RDL_DEC_MAX];
    __shared__ u32 sm_pos[RDL_DEC_MAX];
    __shared__ u32 sm_cnt;

    u32 sk = blockIdx.x;
    u32 s = sk / kv_heads;
    u32 kh = sk % kv_heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        u32 cnt = 0u;
        for (u32 r = 0u; r < rows && cnt < RDL_DEC_MAX; r++) {
            if (slots[r] == s) {
                sm_r[cnt] = r;
                sm_pos[cnt] = positions[r];
                cnt++;
            }
        }
        sm_cnt = cnt;
    }
    prim::block_sync();
    u32 cnt = sm_cnt;
    if (cnt == 0u) return;

    u32 gqa = heads / kv_heads;
    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * 16u;
    u32 j_col = sg * 16u + j_sub * 4u;
    bool silu = (ng_flags & 1u) != 0u;
    bool w_bf16 = (ng_flags & 2u) != 0u;
    bool conv_bf16 = (ng_flags & 32u) != 0u;

    float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i_part == 0u) {
        if (w_bf16) {
            uint2 wb = *reinterpret_cast<const uint2*>(static_cast<const u16*>(w_norm) + j_col);
            w4 = make_float4(__uint_as_float(wb.x << 16u), __uint_as_float(wb.x & 0xFFFF0000u),
                             __uint_as_float(wb.y << 16u), __uint_as_float(wb.y & 0xFFFF0000u));
        } else {
            w4 = *reinterpret_cast<const float4*>(static_cast<const float*>(w_norm) + j_col);
        }
    }

    using V4 = RdlVec<4>;
    u32 prev = 0xFFFFFFFFu;
    for (u32 c = 0u; c < cnt; c++) {
        u32 r = sm_r[c], pos = sm_pos[c];
        bool dup = (c > 0u && pos == prev);
        if (!dup) {
            if (sg < 2u + gqa) {
                const float* cx = (sg == 0u) ? q_raw : ((sg == 1u) ? k_raw : v_raw);
                const u8* cw = (sg == 0u) ? wq : ((sg == 1u) ? wk : wv);
                float* cst = (sg == 0u) ? q_st : ((sg == 1u) ? k_st : v_st);
                float* cdst = (sg == 0u) ? sm_q : ((sg == 1u) ? sm_k : sm_v[sg - 2u]);
                u32 cch = (sg < 2u) ? (kh * 128u) : ((kh * gqa + (sg - 2u)) * 128u);
                u32 cw_tot = (sg < 2u) ? (kv_heads * 128u) : (heads * 128u);
                float ceps = (sg == 0u) ? q_eps : k_eps;
                float csc = (sg == 0u) ? q_scale : k_scale;
                rdl_conv4_head(cx + u64(r) * u64(cw_tot), cw, cst, cdst, s, cch, cw_tot, pos,
                               conv_bf16, sg < 2u, ceps, csc, lane);
            }
            prim::block_sync();
            prev = pos;
        }
        for (u32 g = 0u; g < gqa; g++) {
            u32 h = kh * gqa + g;
            V4 last4 = {};
            if (!dup) {
                u64 rh = u64(r) * u64(heads) + u64(h);
                float fade, beta;
                if ((ng_flags & 4u) != 0u) {
                    float av = decay[rh] + rdl_scalar(dt_bias, h, (ng_flags & 8u) != 0u);
                    float sp = (av > 20.0f) ? av : log1pf(expf(av));
                    float al = rdl_scalar(a_log, h, (ng_flags & 16u) != 0u);
                    fade = expf(decay_scale * expf(al) * sp);
                    beta = 1.0f / (1.0f + expf(-rate[rh]));
                } else {
                    fade = expf(decay[rh]);
                    beta = rate[rh];
                }
                u64 state_base = u64(s * heads + h) * 128ull * 128ull;
                V4 S[16];
                if (pos == 0u) {
#pragma unroll
                    for (u32 u = 0u; u < 16u; u++) S[u] = V4{};
                } else {
#pragma unroll
                    for (u32 u = 0u; u < 16u; u++) {
                        S[u] = *reinterpret_cast<const V4*>(
                            state + state_base + u64(i_base + u) * 128ull + u64(j_col));
                    }
                }
                V4 v4 = *reinterpret_cast<const V4*>(&sm_v[g][j_col]);
                last4 = rdl_step<16u, 4u>(S, &sm_k[i_base], &sm_q[i_base], v4, fade, beta, scale);
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) {
                    *reinterpret_cast<V4*>(
                        state + state_base + u64(i_base + u) * 128ull + u64(j_col)) = S[u];
                }
                if (cnt > 1u && i_part == 0u) {
                    *reinterpret_cast<V4*>(&sm_v[g][j_col]) = last4;
                }
            } else if (i_part == 0u) {
                last4 = *reinterpret_cast<const V4*>(&sm_v[g][j_col]);
            }
            if (i_part == 0u) {
                float ss = last4.v[0] * last4.v[0] + last4.v[1] * last4.v[1] +
                           last4.v[2] * last4.v[2] + last4.v[3] * last4.v[3];
                ss += prim::wave_xor_f32(ss, 1u);
                ss += prim::wave_xor_f32(ss, 2u);
                if (lane == 0u) sm_ss[sg] = ss;
            }
            prim::block_sync();
            if (i_part == 0u) {
                float tot = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]) +
                            (sm_ss[4] + sm_ss[5]) + (sm_ss[6] + sm_ss[7]);
                float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
                u64 vo = u64(r * heads + h) * 128ull + u64(j_col);
                float4 z4 = *reinterpret_cast<const float4*>(z_gate + vo);
                auto gate = [&](float zv) {
                    float sgv = 1.0f / (1.0f + expf(-zv));
                    return silu ? (zv * sgv) : sgv;
                };
                V4 o4;
                o4.v[0] = last4.v[0] * inv * w4.x * gate(z4.x);
                o4.v[1] = last4.v[1] * inv * w4.y * gate(z4.y);
                o4.v[2] = last4.v[2] * inv * w4.z * gate(z4.z);
                o4.v[3] = last4.v[3] * inv * w4.w * gate(z4.w);
                *reinterpret_cast<V4*>(out + vo) = o4;
            }
            if (g + 1u < gqa || c + 1u < cnt) prim::block_sync();
        }
    }
}

extern "C" __global__ RDL_BOUNDS_MIN(3) void rocm_delta_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_chunk_body<128u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store);
}

extern "C" __global__ RDL_BOUNDS void rocm_delta_64(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_chunk_body<64u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store);
}

#endif  // defined(TESSERA_HIP)
