// Single-CTA vectorized fused RMSNorm and residual gate for CUDA decode.

#include <tessera/1/core>
#include "resid_gate_common.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef RGN_SMALL_THREADS
#define RGN_SMALL_THREADS 1024
#endif
#ifndef RGN_SMALL_MIN_BLOCKS
#define RGN_SMALL_MIN_BLOCKS 1
#endif
#if !defined(RGN_WIDE_T2)
#define RGN_WIDE_T2 1
#endif
#if !defined(RGN_WIDE_IO)
#define RGN_WIDE_IO 2u
#endif
#if !defined(RGN_WIDE_MODE)
#define RGN_WIDE_MODE 1u
#endif

static_assert(RGN_SMALL_THREADS == 1024, "rgn_block_sum assumes 32 warps (1024 threads)");

namespace {

constexpr u32 RGN_SMALL_STRIDE = RGN_SMALL_THREADS << 3u;

TESSERA_FN float rgn_block_sum(float sq, float sm_red[2][32], u32 warp, u32 lane, u32& slot) {
    sq = rgn_warp_sum(sq);
    if (lane == 0u) sm_red[slot][warp] = sq;
    prim::block_sync();
    float tot = rgn_warp_sum(sm_red[slot][lane]);
    slot ^= 1u;
    return tot;
}

TESSERA_FN float4 rgn_add4(float4 x, float4 y) {
    return make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}

template <u32 IO_MODE>
TESSERA_FN void rgn_inner_step(
    const u8* b, const u8* w_inner, u64 row_base, u32 col, u32 flags, float inv_inner,
    bool inner_w, float4& v0, float4& v1) {
    float4 wi0 = make_float4(1.f, 1.f, 1.f, 1.f), wi1 = wi0;
    if (inner_w) rgn_ldg8_wt<IO_MODE>(w_inner, u64(col), flags, B_WI, wi0, wi1);
    float4 b0, b1;
    rgn_ld8_act<IO_MODE>(b, row_base + u64(col), flags, B_B, b0, b1);
    v0 = rgn_add4(b0, rgn_scale4(v0, inv_inner, inner_w, wi0));
    v1 = rgn_add4(b1, rgn_scale4(v1, inv_inner, inner_w, wi1));
}

template <u32 IO_MODE>
TESSERA_FN float rgn_blend_step(
    const u8* a, const u8* resid, const u8* w_post, const u8* gate, u8* out, u8* out_x,
    u64 row_base, u32 col, u32 flags, float inv_post, bool has_post, bool post_w, bool has_next,
    bool save_x, float4& v0, float4& v1) {
    u64 off = row_base + u64(col);
    float4 br0, br1;
    if (has_post) {
        float4 wp0 = make_float4(1.f, 1.f, 1.f, 1.f), wp1 = wp0;
        if (post_w) rgn_ldg8_wt<IO_MODE>(w_post, u64(col), flags, B_WP, wp0, wp1);
        br0 = rgn_scale4(v0, inv_post, post_w, wp0);
        br1 = rgn_scale4(v1, inv_post, post_w, wp1);
    } else {
        rgn_ld8_act<IO_MODE>(a, off, flags, B_A, br0, br1);
    }
    float4 r0, r1, g0, g1;
    rgn_ld8_act<IO_MODE>(resid, off, flags, B_R, r0, r1);
    rgn_ldg8_wt<IO_MODE>(gate, u64(col), flags, B_G, g0, g1);
    float4 x0 = rgn_blend4(br0, r0, g0), x1 = rgn_blend4(br1, r1, g1);
    if (!has_next) {
        rgn_st8_act<IO_MODE>(out, off, x0, x1, flags, B_OUT);
        return 0.0f;
    }
    if (save_x) rgn_st8_act<IO_MODE>(out_x, off, x0, x1, flags, B_OUTX);
    v0 = x0;
    v1 = x1;
    return rgn_sq4(x0) + rgn_sq4(x1);
}

// Register-cached path for TRIPS=1 (width <= 8192) or TRIPS=2 (<= 16384).
template <u32 IO_MODE, u32 MODE, u32 TRIPS>
TESSERA_FN void rgn_cached_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x,
    u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);
    u32 cols[TRIPS];
    bool act[TRIPS];
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        cols[t] = (tid + t * RGN_SMALL_THREADS) << 3u;
        act[t] = cols[t] < width;
    }

    const bool has_inner = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & F_HAS_INNER) != 0u);
    const bool inner_w   = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & F_INNER_W) != 0u);
    const bool has_add   = (MODE == 1u || MODE == 3u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & F_HAS_ADD) != 0u);
    const bool has_post  = (MODE != 0u) ? true : ((flags & F_HAS_POST) != 0u);
    const bool post_w    = (MODE != 0u) ? true : ((flags & F_POST_W) != 0u);
    const bool has_next  = (MODE != 0u) ? true : ((flags & F_HAS_NEXT) != 0u);
    const bool next_w    = (MODE != 0u) ? true : ((flags & F_NEXT_W) != 0u);
    const bool save_x    = (MODE == 1u || MODE == 2u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & F_SAVE_X) != 0u);

    __shared__ float sm_red[2][32];
    u32 slot = 0u;
    float4 v0[TRIPS], v1[TRIPS];

    if (has_inner) {
        float sq0 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            if (act[t]) {
                rgn_ld8_act<IO_MODE>(a, row_base + u64(cols[t]), flags, B_A, v0[t], v1[t]);
                sq0 += rgn_sq4(v0[t]) + rgn_sq4(v1[t]);
            }
        }
        float inv_inner = rsqrtf(rgn_block_sum(sq0, sm_red, warp, lane, slot) * inv_w + eps_inner);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            if (act[t]) rgn_inner_step<IO_MODE>(b, w_inner, row_base, cols[t], flags, inv_inner, inner_w, v0[t], v1[t]);
        }
    } else if (has_post) {
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            if (act[t]) {
                u64 off = row_base + u64(cols[t]);
                rgn_ld8_act<IO_MODE>(a, off, flags, B_A, v0[t], v1[t]);
                if (has_add) {
                    float4 b0, b1;
                    rgn_ld8_act<IO_MODE>(b, off, flags, B_B, b0, b1);
                    v0[t] = rgn_add4(v0[t], b0);
                    v1[t] = rgn_add4(v1[t], b1);
                }
            }
        }
    }

    float inv_post = 0.0f;
    if (has_post) {
        float sq1 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            if (act[t]) sq1 += rgn_sq4(v0[t]) + rgn_sq4(v1[t]);
        }
        inv_post = rsqrtf(rgn_block_sum(sq1, sm_red, warp, lane, slot) * inv_w + eps_post);
    }

    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        if (act[t]) {
            sq2 += rgn_blend_step<IO_MODE>(
                a, resid, w_post, gate, out, out_x, row_base, cols[t], flags, inv_post, has_post,
                post_w, has_next, save_x, v0[t], v1[t]);
        }
    }

    if (has_next) {
        float inv_next = rsqrtf(rgn_block_sum(sq2, sm_red, warp, lane, slot) * inv_w + eps_next);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            if (act[t]) {
                float4 wn0 = make_float4(1.f, 1.f, 1.f, 1.f), wn1 = wn0;
                if (next_w) rgn_ldg8_wt<IO_MODE>(w_next, u64(cols[t]), flags, B_WN, wn0, wn1);
                rgn_st8_act<IO_MODE>(
                    out, row_base + u64(cols[t]), rgn_scale4(v0[t], inv_next, next_w, wn0),
                    rgn_scale4(v1[t], inv_next, next_w, wn1), flags, B_OUT);
            }
        }
    }
}

// Streaming single-CTA path for width > 8192 without inter-CTA synchronization.
template <bool MIX>
TESSERA_FN void rgn_wide_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x,
    u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {
#if RGN_WIDE_T2
    rgn_cached_run<MIX ? RGN_WIDE_IO : 0u, RGN_WIDE_MODE, 2u>(
        a, b, resid, w_inner, w_post, gate, w_next, out, out_x, rows, width, flags, eps_inner,
        eps_post, eps_next);
    return;
#else
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);

    const bool has_inner = (flags & F_HAS_INNER) != 0u;
    const bool inner_w   = (flags & F_INNER_W) != 0u;
    const bool has_add   = (flags & F_HAS_ADD) != 0u;
    const bool has_post  = (flags & F_HAS_POST) != 0u;
    const bool post_w    = (flags & F_POST_W) != 0u;
    const bool has_next  = (flags & F_HAS_NEXT) != 0u;
    const bool next_w    = (flags & F_NEXT_W) != 0u;
    const bool save_x    = (flags & F_SAVE_X) != 0u;

    __shared__ float sm_red[2][32];
    u32 slot = 0u;

    float inv_inner = 0.0f;
    if (has_inner) {
        float sq0 = 0.0f;
        for (u32 col = tid << 3u; col < width; col += RGN_SMALL_STRIDE) {
            float4 a0, a1;
            rgn_ld8<MIX>(a, row_base + u64(col), (flags & B_A) != 0u, a0, a1);
            sq0 += rgn_sq4(a0) + rgn_sq4(a1);
        }
        float tot0 = rgn_block_sum(sq0, sm_red, warp, lane, slot);
        inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
    }

    float inv_post = 0.0f;
    if (has_post) {
        float sq1 = 0.0f;
        for (u32 col = tid << 3u; col < width; col += RGN_SMALL_STRIDE) {
            u64 off = row_base + u64(col);
            float4 v0, v1;
            rgn_ld8<MIX>(a, off, (flags & B_A) != 0u, v0, v1);
            if (has_inner) {
                float4 wi0 = make_float4(1.f, 1.f, 1.f, 1.f);
                float4 wi1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (inner_w) rgn_ldg8<MIX>(w_inner, u64(col), (flags & B_WI) != 0u, wi0, wi1);
                v0 = rgn_scale4(v0, inv_inner, inner_w, wi0);
                v1 = rgn_scale4(v1, inv_inner, inner_w, wi1);
            }
            if (has_add) {
                float4 b0, b1;
                rgn_ld8<MIX>(b, off, (flags & B_B) != 0u, b0, b1);
                v0 = make_float4(v0.x + b0.x, v0.y + b0.y, v0.z + b0.z, v0.w + b0.w);
                v1 = make_float4(v1.x + b1.x, v1.y + b1.y, v1.z + b1.z, v1.w + b1.w);
            }
            sq1 += rgn_sq4(v0) + rgn_sq4(v1);
        }
        float tot1 = rgn_block_sum(sq1, sm_red, warp, lane, slot);
        inv_post = rsqrtf(tot1 * inv_w + eps_post);
    }

    auto compute_x = [&](u32 col, float4& x0, float4& x1) {
        u64 off = row_base + u64(col);
        float4 br0, br1;
        rgn_ld8<MIX>(a, off, (flags & B_A) != 0u, br0, br1);
        if (has_inner) {
            float4 wi0 = make_float4(1.f, 1.f, 1.f, 1.f);
            float4 wi1 = make_float4(1.f, 1.f, 1.f, 1.f);
            if (inner_w) rgn_ldg8<MIX>(w_inner, u64(col), (flags & B_WI) != 0u, wi0, wi1);
            br0 = rgn_scale4(br0, inv_inner, inner_w, wi0);
            br1 = rgn_scale4(br1, inv_inner, inner_w, wi1);
        }
        if (has_add) {
            float4 b0, b1;
            rgn_ld8<MIX>(b, off, (flags & B_B) != 0u, b0, b1);
            br0 = make_float4(br0.x + b0.x, br0.y + b0.y, br0.z + b0.z, br0.w + b0.w);
            br1 = make_float4(br1.x + b1.x, br1.y + b1.y, br1.z + b1.z, br1.w + b1.w);
        }
        if (has_post) {
            float4 wp0 = make_float4(1.f, 1.f, 1.f, 1.f);
            float4 wp1 = make_float4(1.f, 1.f, 1.f, 1.f);
            if (post_w) rgn_ldg8<MIX>(w_post, u64(col), (flags & B_WP) != 0u, wp0, wp1);
            br0 = rgn_scale4(br0, inv_post, post_w, wp0);
            br1 = rgn_scale4(br1, inv_post, post_w, wp1);
        }
        float4 r0, r1, g0, g1;
        rgn_ld8<MIX>(resid, off, (flags & B_R) != 0u, r0, r1);
        rgn_ldg8<MIX>(gate, u64(col), (flags & B_G) != 0u, g0, g1);
        x0 = rgn_blend4(br0, r0, g0);
        x1 = rgn_blend4(br1, r1, g1);
    };

    float sq2 = 0.0f;
    for (u32 col = tid << 3u; col < width; col += RGN_SMALL_STRIDE) {
        u64 off = row_base + u64(col);
        float4 x0, x1;
        compute_x(col, x0, x1);
        if (has_next) {
            if (save_x) rgn_st8<MIX>(out_x, off, x0, x1, (flags & B_OUTX) != 0u);
            sq2 += rgn_sq4(x0) + rgn_sq4(x1);
        } else {
            rgn_st8<MIX>(out, off, x0, x1, (flags & B_OUT) != 0u);
        }
    }

    if (has_next) {
        float tot2 = rgn_block_sum(sq2, sm_red, warp, lane, slot);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
        for (u32 col = tid << 3u; col < width; col += RGN_SMALL_STRIDE) {
            u64 off = row_base + u64(col);
            float4 x0, x1;
            compute_x(col, x0, x1);
            float4 wn0 = make_float4(1.f, 1.f, 1.f, 1.f);
            float4 wn1 = make_float4(1.f, 1.f, 1.f, 1.f);
            if (next_w) rgn_ldg8<MIX>(w_next, u64(col), (flags & B_WN) != 0u, wn0, wn1);
            float4 h0 = rgn_scale4(x0, inv_next, next_w, wn0);
            float4 h1 = rgn_scale4(x1, inv_next, next_w, wn1);
            rgn_st8<MIX>(out, off, h0, h1, (flags & B_OUT) != 0u);
        }
    }
#endif
}

}  // namespace

#define RGN_T1_DEF(NAME, IO_MODE, MODE)                                                           \
    extern "C" __global__ __launch_bounds__(RGN_SMALL_THREADS, RGN_SMALL_MIN_BLOCKS) void NAME(   \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,           \
        const u8* gate, const u8* w_next, u8* out, u8* out_x,                                     \
        u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {        \
        TESSERA_PDL();                                                                            \
        rgn_cached_run<IO_MODE, MODE, 1u>(a, b, resid, w_inner, w_post, gate, w_next, out, out_x, \
                                          rows, width, flags, eps_inner, eps_post, eps_next);     \
    }

#define RGN_WIDE_DEF(NAME, MIX)                                                                   \
    extern "C" __global__ __launch_bounds__(RGN_SMALL_THREADS, RGN_SMALL_MIN_BLOCKS) void NAME(   \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,           \
        const u8* gate, const u8* w_next, u8* out, u8* out_x,                                     \
        u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {        \
        TESSERA_PDL();                                                                            \
        rgn_wide_run<MIX>(a, b, resid, w_inner, w_post, gate, w_next, out, out_x,                 \
                          rows, width, flags, eps_inner, eps_post, eps_next);                     \
    }

// Specialized BF16-activations + F32-weights decode fast paths (width <= 8192).
RGN_T1_DEF(cuda_rgn_small_t1_moe_bf16,     1u, 1u)
RGN_T1_DEF(cuda_rgn_small_t1_post_bf16,    1u, 2u)
RGN_T1_DEF(cuda_rgn_small_t1_moe_ns_bf16,  1u, 3u)
RGN_T1_DEF(cuda_rgn_small_t1_post_ns_bf16, 1u, 4u)
RGN_T1_DEF(cuda_rgn_small_t1_add_bf16,     1u, 5u)

// Specialized all-F32 decode fast paths (width <= 8192).
RGN_T1_DEF(cuda_rgn_small_t1_moe_f32,      0u, 1u)
RGN_T1_DEF(cuda_rgn_small_t1_post_f32,     0u, 2u)

// Generic decode paths for width <= 8192.
RGN_T1_DEF(cuda_rgn_small_t1_gen_f32,      0u, 0u)
RGN_T1_DEF(cuda_rgn_small_t1_gen_mix,      2u, 0u)

// Streaming paths for width > 8192 (no inter-CTA barrier).
RGN_WIDE_DEF(cuda_rgn_small_wide_f32,      false)
RGN_WIDE_DEF(cuda_rgn_small_wide_mix,      true)

#endif
