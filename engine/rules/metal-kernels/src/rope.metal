// tessera:safe_math
// Single-launch in-place and fused norm RoPE on Metal.

#include <metal_stdlib>
using namespace metal;

static inline float rp_bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

static inline ushort rp_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    uint bias = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + bias) >> 16u);
}

static inline float rp_load1(const device uchar* p, uint fmt, ulong idx) {
    if (fmt == 0u) {
        return reinterpret_cast<const device float*>(p)[idx];
    }
    if (fmt == 1u) {
        return rp_bf16_to_f32(reinterpret_cast<const device ushort*>(p)[idx]);
    }
    return float(reinterpret_cast<const device half*>(p)[idx]);
}

static inline void rp_store1(device uchar* p, uint fmt, ulong idx, float v) {
    if (fmt == 0u) {
        reinterpret_cast<device float*>(p)[idx] = v;
    } else if (fmt == 1u) {
        reinterpret_cast<device ushort*>(p)[idx] = rp_f32_to_bf16(v);
    } else {
        reinterpret_cast<device half*>(p)[idx] = half(v);
    }
}

template <uint FMT>
static inline float4 rp_load4_t(const device uchar* p, ulong idx) {
    if constexpr (FMT == 0u) {
        return float4(*reinterpret_cast<const device packed_float4*>(
            reinterpret_cast<const device float*>(p) + idx));
    } else if constexpr (FMT == 1u) {
        ushort4 q = ushort4(*reinterpret_cast<const device packed_ushort4*>(
            reinterpret_cast<const device ushort*>(p) + idx));
        return float4(
            rp_bf16_to_f32(q.x),
            rp_bf16_to_f32(q.y),
            rp_bf16_to_f32(q.z),
            rp_bf16_to_f32(q.w));
    } else {
        half4 h = half4(*reinterpret_cast<const device packed_half4*>(
            reinterpret_cast<const device half*>(p) + idx));
        return float4(h);
    }
}

template <uint FMT>
static inline void rp_store4_t(device uchar* p, ulong idx, float4 v) {
    if constexpr (FMT == 0u) {
        *reinterpret_cast<device packed_float4*>(
            reinterpret_cast<device float*>(p) + idx) = packed_float4(v);
    } else if constexpr (FMT == 1u) {
        ushort4 q = ushort4(
            rp_f32_to_bf16(v.x),
            rp_f32_to_bf16(v.y),
            rp_f32_to_bf16(v.z),
            rp_f32_to_bf16(v.w));
        *reinterpret_cast<device packed_ushort4*>(
            reinterpret_cast<device ushort*>(p) + idx) = packed_ushort4(q);
    } else {
        *reinterpret_cast<device packed_half4*>(
            reinterpret_cast<device half*>(p) + idx) = packed_half4(half4(v));
    }
}

static inline float4 rp_load4(const device uchar* p, uint fmt, ulong idx) {
    if (fmt == 0u) {
        return rp_load4_t<0u>(p, idx);
    }
    if (fmt == 1u) {
        return rp_load4_t<1u>(p, idx);
    }
    return rp_load4_t<2u>(p, idx);
}

// Cody-Waite phase mod 2pi for positions under 2^24.
static inline float rp_phase(uint pos, float turn) {
    float pf = float(pos);
    float ph = as_type<float>(as_type<uint>(pf) & 0xfffff000u);
    float pl = pf - ph;
    float th = as_type<float>(as_type<uint>(turn) & 0xfffff000u);
    float tl = turn - th;
    float p_hi = pf * turn;
    float p_lo = (((ph * th - p_hi) + ph * tl) + pl * th) + pl * tl;
    float k = float(uint(p_hi * 0.15915494f + 0.5f));
    float kh = as_type<float>(as_type<uint>(k) & 0xfffff000u);
    float kl = k - kh;
    float r = (p_hi - kh * 6.283203125f) - kl * 6.283203125f + p_lo;
    return (r + kh * 1.7814338e-5f) + kl * 1.7814338e-5f + k * 3.4822065e-9f;
}

static inline void rp_cs(
    uint pos,
    uint pair,
    uint width,
    uint turned,
    float theta,
    thread float& c,
    thread float& sn) {
    if (pair < turned) {
        float turn = 1.0f / precise::pow(theta, float(2u * pair) / float(width));
        float angle = rp_phase(pos, turn);
        sn = precise::sincos(angle, c);
    } else {
        c = 1.0f;
        sn = 0.0f;
    }
}

template <uint FMT, bool ADJACENT>
static inline void rp_rotate_pair(
    device uchar* x,
    ulong base,
    uint pair,
    uint pairs,
    float c,
    float sn) {
    if constexpr (FMT == 0u) {
        device float* xf = reinterpret_cast<device float*>(x) + base;
        if constexpr (ADJACENT) {
            uint a = 2u * pair;
            float2 v = float2(*reinterpret_cast<device packed_float2*>(xf + a));
            float2 o = float2(v.x * c - v.y * sn, v.x * sn + v.y * c);
            *reinterpret_cast<device packed_float2*>(xf + a) = packed_float2(o);
        } else {
            float x0 = xf[pair];
            float x1 = xf[pairs + pair];
            xf[pair] = x0 * c - x1 * sn;
            xf[pairs + pair] = x0 * sn + x1 * c;
        }
    } else if constexpr (FMT == 1u) {
        device ushort* xu = reinterpret_cast<device ushort*>(x) + base;
        uint a = ADJACENT ? (2u * pair) : pair;
        uint b = ADJACENT ? (a + 1u) : (pairs + pair);
        float x0 = rp_bf16_to_f32(xu[a]);
        float x1 = rp_bf16_to_f32(xu[b]);
        xu[a] = rp_f32_to_bf16(x0 * c - x1 * sn);
        xu[b] = rp_f32_to_bf16(x0 * sn + x1 * c);
    } else {
        device half* xh = reinterpret_cast<device half*>(x) + base;
        uint a = ADJACENT ? (2u * pair) : pair;
        uint b = ADJACENT ? (a + 1u) : (pairs + pair);
        float x0 = float(xh[a]);
        float x1 = float(xh[b]);
        xh[a] = half(x0 * c - x1 * sn);
        xh[b] = half(x0 * sn + x1 * c);
    }
}

template <uint FMT, bool ADJACENT>
static inline void rope_body(
    device uchar* x,
    const device uint* pos_buf,
    uint positions,
    uint heads,
    uint width,
    uint turned,
    uint heads_per_tg,
    float theta,
    uint2 tgid,
    uint tid) {
    uint p = tgid.y;
    if (p >= positions || turned == 0u) {
        return;
    }
    uint h0 = tgid.x * heads_per_tg;
    if (h0 >= heads) {
        return;
    }
    uint h_end = min(h0 + heads_per_tg, heads);
    uint pairs = width >> 1u;
    uint pos = pos_buf[p];

    if (turned <= ROPE_GROUP) {
        uint shift = max(5u, 32u - clz(turned - 1u));
        uint span = 1u << shift;
        uint pair = tid & (span - 1u);
        if (pair >= turned) {
            return;
        }
        uint h_off = tid >> shift;
        uint h_step = ROPE_GROUP >> shift;
        float turn = 1.0f / precise::pow(theta, float(2u * pair) / float(width));
        float angle = rp_phase(pos, turn);
        float c = 0.0f;
        float sn = precise::sincos(angle, c);
        ulong base = ulong(p * heads + h0 + h_off) * ulong(width);
        ulong h_stride = ulong(h_step) * ulong(width);
        for (uint h = h0 + h_off; h < h_end; h += h_step) {
            rp_rotate_pair<FMT, ADJACENT>(x, base, pair, pairs, c, sn);
            base += h_stride;
        }
        return;
    }

    uint nh = h_end - h0;
    uint total = nh * turned;
    for (uint idx = tid; idx < total; idx += ROPE_GROUP) {
        uint lh = idx / turned;
        uint pair = idx - lh * turned;
        float turn = 1.0f / precise::pow(theta, float(2u * pair) / float(width));
        float angle = rp_phase(pos, turn);
        float c = 0.0f;
        float sn = precise::sincos(angle, c);
        ulong base = ulong(p * heads + h0 + lh) * ulong(width);
        rp_rotate_pair<FMT, ADJACENT>(x, base, pair, pairs, c, sn);
    }
}

struct NormCtx {
    uint p;
    uint heads;
    uint h0;
    uint h_end;
    uint width;
    uint turned;
    uint x_fmt;
    uint w_fmt;
    uint out_fmt;
    bool weighted;
    float eps;
    uint pos;
    float theta;
    uint warp;
    uint nwarps;
    uint lane;
};

static inline void rp_fill_tg(
    thread const NormCtx& ctx,
    uint pairs,
    threadgroup float* tg_c,
    threadgroup float* tg_s) {
    uint tid = ctx.warp * 32u + ctx.lane;
    uint stride = ctx.nwarps * 32u;
    for (uint pair = tid; pair < pairs; pair += stride) {
        float c, sn;
        rp_cs(ctx.pos, pair, ctx.width, ctx.turned, ctx.theta, c, sn);
        tg_c[pair] = c;
        tg_s[pair] = sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint FMT>
static inline void norm_rope_half128(
    const device uchar* x,
    const device uchar* w,
    device uchar* out,
    thread const NormCtx& ctx,
    threadgroup float* tg_c,
    threadgroup float* tg_s) {
    uint col = ctx.lane * 4u;
    float4 g = ctx.weighted ? rp_load4(w, ctx.w_fmt, col) : float4(1.0f);
    uint p4 = (ctx.lane & 15u) * 4u;
    float4 cv;
    float4 sv;
    if (ctx.nwarps > 1u) {
        rp_fill_tg(ctx, 64u, tg_c, tg_s);
        cv = float4(tg_c[p4], tg_c[p4 + 1u], tg_c[p4 + 2u], tg_c[p4 + 3u]);
        sv = float4(tg_s[p4], tg_s[p4 + 1u], tg_s[p4 + 2u], tg_s[p4 + 3u]);
    } else {
        uint off = (ctx.lane < 16u) ? 0u : 2u;
        float ca, sa, cb, sb;
        rp_cs(ctx.pos, p4 + off, ctx.width, ctx.turned, ctx.theta, ca, sa);
        rp_cs(ctx.pos, p4 + off + 1u, ctx.width, ctx.turned, ctx.theta, cb, sb);
        float oca = simd_shuffle_xor(ca, ushort(16u));
        float osa = simd_shuffle_xor(sa, ushort(16u));
        float ocb = simd_shuffle_xor(cb, ushort(16u));
        float osb = simd_shuffle_xor(sb, ushort(16u));
        cv = (ctx.lane < 16u) ? float4(ca, cb, oca, ocb) : float4(oca, ocb, ca, cb);
        sv = (ctx.lane < 16u) ? float4(sa, sb, osa, osb) : float4(osa, osb, sa, sb);
    }
    float4 ssv = ((ctx.lane < 16u) ? -1.0f : 1.0f) * sv;

    ulong base = ulong(ctx.p * ctx.heads + ctx.h0 + ctx.warp) * 128ul;
    ulong h_stride = ulong(ctx.nwarps) * 128ul;
    for (uint h = ctx.h0 + ctx.warp; h < ctx.h_end; h += ctx.nwarps) {
        float4 v = rp_load4_t<FMT>(x, base + col);
        float acc = simd_sum(dot(v, v));
        float inv = rsqrt(acc * (1.0f / 128.0f) + ctx.eps);
        float4 y = (v * inv) * g;
        float4 pr = float4(
            simd_shuffle_xor(y.x, ushort(16u)),
            simd_shuffle_xor(y.y, ushort(16u)),
            simd_shuffle_xor(y.z, ushort(16u)),
            simd_shuffle_xor(y.w, ushort(16u)));
        rp_store4_t<FMT>(out, base + col, fma(pr, ssv, y * cv));
        base += h_stride;
    }
}

template <uint FMT, uint CHUNKS>
static inline void norm_rope_half_wide(
    const device uchar* x,
    const device uchar* w,
    device uchar* out,
    thread const NormCtx& ctx,
    threadgroup float* tg_c,
    threadgroup float* tg_s) {
    constexpr uint PAIRS = CHUNKS * 128u;
    constexpr uint WIDTH = CHUNKS * 256u;
    float4 g0[CHUNKS], g1[CHUNKS], cv[CHUNKS], sv[CHUNKS];
    bool rot[CHUNKS];
    if (ctx.nwarps > 1u) {
        rp_fill_tg(ctx, PAIRS, tg_c, tg_s);
    }
    #pragma unroll
    for (uint ch = 0u; ch < CHUNKS; ++ch) {
        uint col0 = ch * 128u + ctx.lane * 4u;
        uint col1 = PAIRS + col0;
        g0[ch] = ctx.weighted ? rp_load4(w, ctx.w_fmt, col0) : float4(1.0f);
        g1[ch] = ctx.weighted ? rp_load4(w, ctx.w_fmt, col1) : float4(1.0f);
        rot[ch] = col0 < ctx.turned;
        cv[ch] = float4(1.0f);
        sv[ch] = float4(0.0f);
        if (rot[ch]) {
            if (ctx.nwarps > 1u) {
                cv[ch] = float4(tg_c[col0], tg_c[col0 + 1u], tg_c[col0 + 2u], tg_c[col0 + 3u]);
                sv[ch] = float4(tg_s[col0], tg_s[col0 + 1u], tg_s[col0 + 2u], tg_s[col0 + 3u]);
            } else {
                float c0, s0, c1, s1, c2, s2, c3, s3;
                rp_cs(ctx.pos, col0 + 0u, ctx.width, ctx.turned, ctx.theta, c0, s0);
                rp_cs(ctx.pos, col0 + 1u, ctx.width, ctx.turned, ctx.theta, c1, s1);
                rp_cs(ctx.pos, col0 + 2u, ctx.width, ctx.turned, ctx.theta, c2, s2);
                rp_cs(ctx.pos, col0 + 3u, ctx.width, ctx.turned, ctx.theta, c3, s3);
                cv[ch] = float4(c0, c1, c2, c3);
                sv[ch] = float4(s0, s1, s2, s3);
            }
        }
    }

    ulong base = ulong(ctx.p * ctx.heads + ctx.h0 + ctx.warp) * ulong(WIDTH);
    ulong h_stride = ulong(ctx.nwarps) * ulong(WIDTH);
    for (uint h = ctx.h0 + ctx.warp; h < ctx.h_end; h += ctx.nwarps) {
        float4 v0[CHUNKS], v1[CHUNKS];
        float sum = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            uint col0 = ch * 128u + ctx.lane * 4u;
            v0[ch] = rp_load4_t<FMT>(x, base + col0);
            v1[ch] = rp_load4_t<FMT>(x, base + PAIRS + col0);
            sum += dot(v0[ch], v0[ch]) + dot(v1[ch], v1[ch]);
        }
        float inv = rsqrt(simd_sum(sum) * (1.0f / float(WIDTH)) + ctx.eps);
        #pragma unroll
        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            uint col0 = ch * 128u + ctx.lane * 4u;
            float4 y0 = (v0[ch] * inv) * g0[ch];
            float4 y1 = (v1[ch] * inv) * g1[ch];
            float4 o0 = rot[ch] ? (y0 * cv[ch] - y1 * sv[ch]) : y0;
            float4 o1 = rot[ch] ? (y0 * sv[ch] + y1 * cv[ch]) : y1;
            rp_store4_t<FMT>(out, base + col0, o0);
            rp_store4_t<FMT>(out, base + PAIRS + col0, o1);
        }
        base += h_stride;
    }
}

template <bool ADJACENT>
static inline void norm_rope_general(
    const device uchar* x,
    const device uchar* w,
    device uchar* out,
    thread const NormCtx& ctx) {
    uint pairs = ctx.width >> 1u;
    uint trips = (pairs + 31u) >> 5u;
    ulong base = ulong(ctx.p * ctx.heads + ctx.h0 + ctx.warp) * ulong(ctx.width);
    ulong h_stride = ulong(ctx.nwarps) * ulong(ctx.width);

    if (trips <= 8u) {
        float g0[8], g1[8], cv[8], sv[8];
        for (uint t = 0u; t < trips; ++t) {
            uint pair = ctx.lane + t * 32u;
            if (pair < pairs) {
                uint a = ADJACENT ? (2u * pair) : pair;
                uint b = ADJACENT ? (a + 1u) : (pairs + pair);
                g0[t] = ctx.weighted ? rp_load1(w, ctx.w_fmt, a) : 1.0f;
                g1[t] = ctx.weighted ? rp_load1(w, ctx.w_fmt, b) : 1.0f;
                rp_cs(ctx.pos, pair, ctx.width, ctx.turned, ctx.theta, cv[t], sv[t]);
            }
        }
        for (uint h = ctx.h0 + ctx.warp; h < ctx.h_end; h += ctx.nwarps) {
            float vx0[8], vx1[8];
            float acc = 0.0f;
            for (uint t = 0u; t < trips; ++t) {
                uint pair = ctx.lane + t * 32u;
                if (pair < pairs) {
                    uint a = ADJACENT ? (2u * pair) : pair;
                    uint b = ADJACENT ? (a + 1u) : (pairs + pair);
                    float x0 = rp_load1(x, ctx.x_fmt, base + a);
                    float x1 = rp_load1(x, ctx.x_fmt, base + b);
                    vx0[t] = x0;
                    vx1[t] = x1;
                    acc += x0 * x0 + x1 * x1;
                }
            }
            float inv = rsqrt(simd_sum(acc) / float(ctx.width) + ctx.eps);
            for (uint t = 0u; t < trips; ++t) {
                uint pair = ctx.lane + t * 32u;
                if (pair < pairs) {
                    uint a = ADJACENT ? (2u * pair) : pair;
                    uint b = ADJACENT ? (a + 1u) : (pairs + pair);
                    float y0 = (vx0[t] * inv) * g0[t];
                    float y1 = (vx1[t] * inv) * g1[t];
                    rp_store1(out, ctx.out_fmt, base + a, y0 * cv[t] - y1 * sv[t]);
                    rp_store1(out, ctx.out_fmt, base + b, y0 * sv[t] + y1 * cv[t]);
                }
            }
            base += h_stride;
        }
        return;
    }

    for (uint h = ctx.h0 + ctx.warp; h < ctx.h_end; h += ctx.nwarps) {
        float acc = 0.0f;
        for (uint pair = ctx.lane; pair < pairs; pair += 32u) {
            uint a = ADJACENT ? (2u * pair) : pair;
            uint b = ADJACENT ? (a + 1u) : (pairs + pair);
            float x0 = rp_load1(x, ctx.x_fmt, base + a);
            float x1 = rp_load1(x, ctx.x_fmt, base + b);
            acc += x0 * x0 + x1 * x1;
        }
        float inv = rsqrt(simd_sum(acc) / float(ctx.width) + ctx.eps);
        for (uint pair = ctx.lane; pair < pairs; pair += 32u) {
            uint a = ADJACENT ? (2u * pair) : pair;
            uint b = ADJACENT ? (a + 1u) : (pairs + pair);
            float y0 = rp_load1(x, ctx.x_fmt, base + a) * inv;
            float y1 = rp_load1(x, ctx.x_fmt, base + b) * inv;
            if (ctx.weighted) {
                y0 *= rp_load1(w, ctx.w_fmt, a);
                y1 *= rp_load1(w, ctx.w_fmt, b);
            }
            float c, sn;
            rp_cs(ctx.pos, pair, ctx.width, ctx.turned, ctx.theta, c, sn);
            rp_store1(out, ctx.out_fmt, base + a, y0 * c - y1 * sn);
            rp_store1(out, ctx.out_fmt, base + b, y0 * sn + y1 * c);
        }
        base += h_stride;
    }
}

#define DEFINE_ROPE_MTL(NAME, FMT, ADJ)                                              \
    kernel void NAME(                                                                \
        device uchar* x [[buffer(0)]], const device uint* pos [[buffer(1)]],         \
        constant uint& positions [[buffer(2)]], constant uint& heads [[buffer(3)]],  \
        constant uint& width [[buffer(4)]], constant uint& turned [[buffer(5)]],     \
        constant uint& heads_per_tg [[buffer(6)]], constant float& theta [[buffer(7)]], \
        uint2 tgid [[threadgroup_position_in_grid]],                                 \
        uint tid [[thread_index_in_threadgroup]]) {                                  \
        rope_body<FMT, ADJ>(                                                         \
            x, pos, positions, heads, width, turned, heads_per_tg, theta, tgid, tid); \
    }

#define DEFINE_NORM_ROPE_KERNEL(NAME, ...)                                           \
    kernel void NAME(                                                                \
        const device uchar* x [[buffer(0)]], const device uint* pos [[buffer(1)]],   \
        const device uchar* w [[buffer(2)]], device uchar* out [[buffer(3)]],        \
        constant uint& positions [[buffer(4)]], constant uint& heads [[buffer(5)]],  \
        constant uint& width [[buffer(6)]], constant uint& turned [[buffer(7)]],     \
        constant uint& heads_per_tg [[buffer(8)]], constant uint& flags [[buffer(9)]], \
        constant float& eps [[buffer(10)]], constant float& theta [[buffer(11)]],    \
        uint2 tgid [[threadgroup_position_in_grid]],                                 \
        uint warp [[simdgroup_index_in_threadgroup]],                                \
        uint nwarps [[simdgroups_per_threadgroup]],                                  \
        uint lane [[thread_index_in_simdgroup]]) {                                   \
        uint p = tgid.y;                                                             \
        uint h0 = tgid.x * heads_per_tg;                                             \
        if (p >= positions || h0 >= heads) {                                         \
            return;                                                                  \
        }                                                                            \
        NormCtx ctx = {                                                              \
            p, heads, h0, min(h0 + heads_per_tg, heads), width, turned,              \
            flags & 3u, (flags >> 2u) & 3u, (flags >> 4u) & 3u,                      \
            ((flags >> 6u) & 1u) != 0u, eps, pos[p], theta, warp, nwarps, lane          \
        };                                                                           \
        __VA_ARGS__                                                                  \
    }

#define DEFINE_NORM_ROPE_H128(NAME, FMT)                                             \
    DEFINE_NORM_ROPE_KERNEL(NAME,                                                    \
        threadgroup float tg_c[64];                                                  \
        threadgroup float tg_s[64];                                                  \
        norm_rope_half128<FMT>(x, w, out, ctx, tg_c, tg_s);)

#define DEFINE_NORM_ROPE_WIDE(NAME, FMT, CHUNKS)                                     \
    DEFINE_NORM_ROPE_KERNEL(NAME,                                                    \
        threadgroup float tg_c[(CHUNKS) * 128u];                                     \
        threadgroup float tg_s[(CHUNKS) * 128u];                                     \
        norm_rope_half_wide<FMT, CHUNKS>(x, w, out, ctx, tg_c, tg_s);)

#define DEFINE_NORM_ROPE_GEN(NAME, ADJ)                                              \
    DEFINE_NORM_ROPE_KERNEL(NAME, norm_rope_general<ADJ>(x, w, out, ctx);)

DEFINE_ROPE_MTL(rope_mtl_f32_half, 0u, false)
DEFINE_ROPE_MTL(rope_mtl_f32_adj, 0u, true)
DEFINE_ROPE_MTL(rope_mtl_bf16_half, 1u, false)
DEFINE_ROPE_MTL(rope_mtl_bf16_adj, 1u, true)
DEFINE_ROPE_MTL(rope_mtl_f16_half, 2u, false)
DEFINE_ROPE_MTL(rope_mtl_f16_adj, 2u, true)

DEFINE_NORM_ROPE_H128(norm_rope_mtl_h128_f32, 0u)
DEFINE_NORM_ROPE_H128(norm_rope_mtl_h128_bf16, 1u)
DEFINE_NORM_ROPE_H128(norm_rope_mtl_h128_f16, 2u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h256_f32, 0u, 1u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h256_bf16, 1u, 1u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h256_f16, 2u, 1u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h512_f32, 0u, 2u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h512_bf16, 1u, 2u)
DEFINE_NORM_ROPE_WIDE(norm_rope_mtl_h512_f16, 2u, 2u)
DEFINE_NORM_ROPE_GEN(norm_rope_mtl_gen_half, false)
DEFINE_NORM_ROPE_GEN(norm_rope_mtl_gen_adj, true)
