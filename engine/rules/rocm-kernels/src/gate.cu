// Wave32 HIP fused dual-RMS concat, cross-pass gate, and post-norm kernels.

#include "peaks.cuh"

#ifdef NP_MODE

#if defined(NP_WAVES) && NP_WAVES > 0
#define NP_BOUNDS __launch_bounds__(NP_WARPS * 32u) __attribute__((amdgpu_waves_per_eu(NP_WAVES, 16)))
#else
#define NP_BOUNDS __launch_bounds__(NP_WARPS * 32u)
#endif

namespace {

TESSERA_FN void np_unpack8(uint4 v, float dst[8]) {
    dst[0] = prim::from_bf16(u16(v.x));
    dst[1] = prim::from_bf16(u16(v.x >> 16u));
    dst[2] = prim::from_bf16(u16(v.y));
    dst[3] = prim::from_bf16(u16(v.y >> 16u));
    dst[4] = prim::from_bf16(u16(v.z));
    dst[5] = prim::from_bf16(u16(v.z >> 16u));
    dst[6] = prim::from_bf16(u16(v.w));
    dst[7] = prim::from_bf16(u16(v.w >> 16u));
}

TESSERA_FN uint4 np_pack8(const float v[8]) {
    return make_uint4(
        prim::to_bf16x2(v[0], v[1]),
        prim::to_bf16x2(v[2], v[3]),
        prim::to_bf16x2(v[4], v[5]),
        prim::to_bf16x2(v[6], v[7]));
}

template <u32 MODE>
TESSERA_FN uint4 np_finish8(const float xv[8], uint4 w_raw, uint4 r_raw, float inv, float scv) {
    float wv[8], rv[8], ov[8];
    np_unpack8(w_raw, wv);
    if constexpr (MODE >= 2u) np_unpack8(r_raw, rv);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        float v = xv[i] * inv * wv[i];
        if constexpr (MODE >= 2u) v += rv[i];
        if constexpr (MODE == 3u) v *= scv;
        ov[i] = v;
    }
    return np_pack8(ov);
}

template <u32 MODE>
TESSERA_FN float np_load_sq8(uint4 v, float pre_scale, float (&xv)[8]) {
    np_unpack8(v, xv);
    float acc = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        if constexpr (MODE == 1u) xv[i] *= pre_scale;
        acc = fmaf(xv[i], xv[i], acc);
    }
    return acc;
}

template <u32 MODE>
TESSERA_FN void np_emit8(const float (&xv)[8], const uint4* wp, const uint4* rp, uint4* yp,
                         u32 idx, float inv, float scv) {
    uint4 rr = (MODE >= 2u) ? rp[idx] : make_uint4(0u, 0u, 0u, 0u);
    yp[idx] = np_finish8<MODE>(xv, wp[idx], rr, inv, scv);
}

template <bool BF>
TESSERA_FN float4 np_load4(const u8* p, u64 idx4) {
    if constexpr (BF) {
        uint2 v = reinterpret_cast<const uint2*>(p)[idx4];
        return make_float4(
            prim::from_bf16(u16(v.x)),
            prim::from_bf16(u16(v.x >> 16u)),
            prim::from_bf16(u16(v.y)),
            prim::from_bf16(u16(v.y >> 16u)));
    }
    return reinterpret_cast<const float4*>(p)[idx4];
}

template <bool BF>
TESSERA_FN void np_store4(u8* p, u64 idx4, float4 v) {
    if constexpr (BF) {
        reinterpret_cast<uint2*>(p)[idx4] = make_uint2(
            prim::to_bf16x2(v.x, v.y),
            prim::to_bf16x2(v.z, v.w));
    } else {
        reinterpret_cast<float4*>(p)[idx4] = v;
    }
}

template <u32 MODE, bool X_BF>
TESSERA_FN float np_load_sq4(const u8* x, u64 idx4, float pre_scale, float4& xv) {
    float4 v = np_load4<X_BF>(x, idx4);
    if constexpr (MODE == 1u) {
        v.x *= pre_scale;
        v.y *= pre_scale;
        v.z *= pre_scale;
        v.w *= pre_scale;
    }
    xv = v;
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

template <u32 MODE, bool W_BF, bool R_BF, bool Y_BF>
TESSERA_FN void np_emit4(float4 xv, const u8* w, const u8* res, u8* y,
                         u64 row4, u32 idx, float inv, float scv) {
    float4 wv = np_load4<W_BF>(w, idx);
    float4 ov = make_float4(
        xv.x * inv * wv.x,
        xv.y * inv * wv.y,
        xv.z * inv * wv.z,
        xv.w * inv * wv.w);
    if constexpr (MODE >= 2u) {
        float4 rv = np_load4<R_BF>(res, row4 + idx);
        ov.x += rv.x;
        ov.y += rv.y;
        ov.z += rv.z;
        ov.w += rv.w;
    }
    if constexpr (MODE == 3u) {
        ov.x *= scv;
        ov.y *= scv;
        ov.z *= scv;
        ov.w *= scv;
    }
    np_store4<Y_BF>(y, row4 + idx, ov);
}

}  // namespace

// Wave32 fused pre-scale/RMSNorm/residual-add/scalar-mul kernel.
extern "C" __global__ NP_BOUNDS void rocm_norm_post_k(
    const u8* x, const u8* w, const u8* res, const u8* sc, u8* y,
    u32 rows, u32 width, float eps, float pre_scale) {
    u32 row = blockIdx.x * NP_WARPS + (threadIdx.x >> 5u);
    if (row >= rows) return;
    u32 lane = threadIdx.x & 31u;
    constexpr bool X_BF = NP_X_BF16 != 0;
    constexpr bool W_BF = NP_W_BF16 != 0;
    constexpr bool R_BF = NP_R_BF16 != 0;
    constexpr bool S_BF = NP_S_BF16 != 0;
    constexpr bool Y_BF = NP_Y_BF16 != 0;
    constexpr bool ALL_BF = X_BF && W_BF && Y_BF && (NP_MODE == 1 || R_BF);

    if constexpr (ALL_BF) {
        if ((width & 7u) == 0u) {
            u32 nv = width >> 3u;
            const uint4* xp = reinterpret_cast<const uint4*>(x) + u64(row) * nv;
            const uint4* wp = reinterpret_cast<const uint4*>(w);
            const uint4* rp = reinterpret_cast<const uint4*>(res) + u64(row) * nv;
            uint4* yp = reinterpret_cast<uint4*>(y) + u64(row) * nv;
            float scv = (NP_MODE == 3) ? rocm_load1<S_BF>(sc, 0u) : 1.0f;
            if (width <= 1024u) {
                float xv[4][8];
                float ss = 0.0f;
#pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 idx = k * 32u + lane;
                    if (idx < nv) ss += np_load_sq8<NP_MODE>(xp[idx], pre_scale, xv[k]);
                }
                float inv = rsqrtf(prim::wave_sum_f32(ss) / float(width) + eps);
#pragma unroll
                for (u32 k = 0u; k < 4u; k++) {
                    u32 idx = k * 32u + lane;
                    if (idx < nv) np_emit8<NP_MODE>(xv[k], wp, rp, yp, idx, inv, scv);
                }
                return;
            }
            float ss = 0.0f;
            for (u32 idx = lane; idx < nv; idx += 32u) {
                float xv[8];
                ss += np_load_sq8<NP_MODE>(xp[idx], pre_scale, xv);
            }
            float inv = rsqrtf(prim::wave_sum_f32(ss) / float(width) + eps);
            for (u32 idx = lane; idx < nv; idx += 32u) {
                float xv[8];
                (void)np_load_sq8<NP_MODE>(xp[idx], pre_scale, xv);
                np_emit8<NP_MODE>(xv, wp, rp, yp, idx, inv, scv);
            }
            return;
        }
    }

    u64 ptr_or = reinterpret_cast<u64>(x) | reinterpret_cast<u64>(w) | reinterpret_cast<u64>(y);
    if constexpr (NP_MODE >= 2) ptr_or |= reinterpret_cast<u64>(res);
    if ((width & 3u) == 0u && (ptr_or & 15u) == 0u) {
        u32 nv = width >> 2u;
        u64 row4 = u64(row) * nv;
        float scv = (NP_MODE == 3) ? rocm_load1<S_BF>(sc, 0u) : 1.0f;
        if (width <= 1024u) {
            float4 xv[8];
            float ss = 0.0f;
#pragma unroll
            for (u32 k = 0u; k < 8u; k++) {
                u32 idx = k * 32u + lane;
                if (idx < nv) ss += np_load_sq4<NP_MODE, X_BF>(x, row4 + idx, pre_scale, xv[k]);
            }
            float inv = rsqrtf(prim::wave_sum_f32(ss) / float(width) + eps);
#pragma unroll
            for (u32 k = 0u; k < 8u; k++) {
                u32 idx = k * 32u + lane;
                if (idx < nv) np_emit4<NP_MODE, W_BF, R_BF, Y_BF>(xv[k], w, res, y, row4, idx, inv, scv);
            }
            return;
        }
        float ss = 0.0f;
        for (u32 idx = lane; idx < nv; idx += 32u) {
            float4 xv;
            ss += np_load_sq4<NP_MODE, X_BF>(x, row4 + idx, pre_scale, xv);
        }
        float inv = rsqrtf(prim::wave_sum_f32(ss) / float(width) + eps);
        for (u32 idx = lane; idx < nv; idx += 32u) {
            float4 xv;
            (void)np_load_sq4<NP_MODE, X_BF>(x, row4 + idx, pre_scale, xv);
            np_emit4<NP_MODE, W_BF, R_BF, Y_BF>(xv, w, res, y, row4, idx, inv, scv);
        }
        return;
    }

    u64 base = u64(row) * width;
    float ss = 0.0f;
    for (u32 i = lane; i < width; i += 32u) {
        float v = rocm_load1<X_BF>(x, base + i);
        if constexpr (NP_MODE == 1) v *= pre_scale;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(prim::wave_sum_f32(ss) / float(width) + eps);
    float scv = (NP_MODE == 3) ? rocm_load1<S_BF>(sc, 0u) : 1.0f;
    for (u32 i = lane; i < width; i += 32u) {
        float v = rocm_load1<X_BF>(x, base + i);
        if constexpr (NP_MODE == 1) v *= pre_scale;
        v = v * inv * rocm_load1<W_BF>(w, i);
        if constexpr (NP_MODE >= 2) v += rocm_load1<R_BF>(res, base + i);
        if constexpr (NP_MODE == 3) v *= scv;
        rocm_store1<Y_BF>(y, base + i, v);
    }
}

#else

// The rule defines GATE_WARPS and GATE_VEC_REG.

namespace {

constexpr u32 GATE_THREADS = GATE_WARPS * 32u;
constexpr u32 GATE_MAX_REG = GATE_VEC_REG * 4u;

TESSERA_FN float gate_sum_block(float* sm, float val) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    val = prim::wave_sum_f32(val);
    if (lane == 0u) {
        sm[warp] = val;
    }
    prim::block_sync();
    if (warp == 0u) {
        float wv = (lane < GATE_WARPS) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            if (u32(mask) < GATE_WARPS) {
                wv += prim::wave_xor_f32(wv, static_cast<u32>(mask));
            }
        }
        if (lane == 0u) {
            sm[0] = wv;
        }
    }
    prim::block_sync();
    return sm[0];
}

TESSERA_FN float gate_weight_at(const u8* w, u32 idx, u32 w_bf16) {
    if (w_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(w)[idx]);
    }
    return reinterpret_cast<const float*>(w)[idx];
}

TESSERA_FN float gate_eval(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    u64 h_base,
    u64 m_base,
    u64 row_base,
    u32 idx,
    float scale_a,
    u32 mode) {
    float hv = h[h_base + idx];
    if (mode == 0u) {
        return hv + scale_a * a[row_base + idx] + b[row_base + idx];
    }
    float mv = a[m_base + idx];
    float fv = fg[row_base + idx];
    float gv = mg[row_base + idx];
    if (mode == 2u) {
        fv = tanhf(fv);
        gv = tanhf(gv);
    }
    return hv + scale_a * (hv * fv) + mv * gv;
}

TESSERA_FN float4 gate_weight4(const u8* w, u32 idx4, u32 w_bf16) {
    if (w_bf16 != 0u) {
        uint2 p = reinterpret_cast<const uint2*>(w)[idx4];
        return make_float4(
            prim::from_bf16(u16(p.x)),
            prim::from_bf16(u16(p.x >> 16u)),
            prim::from_bf16(u16(p.y)),
            prim::from_bf16(u16(p.y >> 16u)));
    }
    return reinterpret_cast<const float4*>(w)[idx4];
}

TESSERA_FN float4 gate_eval4(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    u64 h_base,
    u64 m_base,
    u64 row_base,
    u32 idx4,
    float scale_a,
    u32 mode) {
    float4 hv = reinterpret_cast<const float4*>(h + h_base)[idx4];
    if (mode == 0u) {
        float4 av = reinterpret_cast<const float4*>(a + row_base)[idx4];
        float4 bv = reinterpret_cast<const float4*>(b + row_base)[idx4];
        return make_float4(
            hv.x + scale_a * av.x + bv.x,
            hv.y + scale_a * av.y + bv.y,
            hv.z + scale_a * av.z + bv.z,
            hv.w + scale_a * av.w + bv.w);
    }
    float4 mv = reinterpret_cast<const float4*>(a + m_base)[idx4];
    float4 fv = reinterpret_cast<const float4*>(fg + row_base)[idx4];
    float4 gv = reinterpret_cast<const float4*>(mg + row_base)[idx4];
    if (mode == 2u) {
        fv = make_float4(tanhf(fv.x), tanhf(fv.y), tanhf(fv.z), tanhf(fv.w));
        gv = make_float4(tanhf(gv.x), tanhf(gv.y), tanhf(gv.z), tanhf(gv.w));
    }
    return make_float4(
        hv.x + scale_a * (hv.x * fv.x) + mv.x * gv.x,
        hv.y + scale_a * (hv.y * fv.y) + mv.y * gv.y,
        hv.z + scale_a * (hv.z * fv.z) + mv.z * gv.z,
        hv.w + scale_a * (hv.w * fv.w) + mv.w * gv.w);
}

}  // namespace

// Fuses rms(a) and rms(b) directly into concatenated output rows.
extern "C" __global__ __launch_bounds__(GATE_WARPS * 32u) void rocm_rms_concat_k(
    const float* a,
    const float* b,
    float* out,
    float eps_a,
    float eps_b,
    u32 rows,
    u32 w_a,
    u32 w_b,
    u32 stride_a,
    u32 off_a,
    u32 stride_b,
    u32 off_b) {
    u32 row = blockIdx.x >> 1u;
    u32 side = blockIdx.x & 1u;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    const float* src = (side == 0u) ? a : b;
    u32 w = (side == 0u) ? w_a : w_b;
    float eps = (side == 0u) ? eps_a : eps_b;
    u64 src_base = (side == 0u)
        ? (u64(row) * stride_a + off_a)
        : (u64(row) * stride_b + off_b);
    u64 out_base = u64(row) * (w_a + w_b) + ((side == 0u) ? 0u : w_a);

    float sum = 0.0f;
    bool vec4 = ((w | u32(src_base) | u32(out_base)) & 3u) == 0u;
    if (vec4 && w <= GATE_THREADS * GATE_MAX_REG) {
        u32 w4 = w >> 2u;
        const float4* src4 = reinterpret_cast<const float4*>(src + src_base);
        float4* out4 = reinterpret_cast<float4*>(out + out_base);
        float4 reg[GATE_VEC_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            float4 v = (idx4 < w4) ? src4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[j] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            if (idx4 < w4) {
                float4 v = reg[j];
                out4[idx4] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else if (w <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < w) ? src[src_base + idx] : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < w) {
                out[out_base + idx] = reg[j] * inv;
            }
        }
    } else {
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            float v = src[src_base + idx];
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            out[out_base + idx] = src[src_base + idx] * inv;
        }
    }
}

// Fuses cross-pass gate blend and trailing weighted RMS norm.
extern "C" __global__ __launch_bounds__(GATE_WARPS * 32u) void rocm_gate_norm_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    const u8* norm_w,
    float* out,
    float scale_a,
    float eps,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode,
    u32 w_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;

    float sum = 0.0f;
    bool vec4 = ((width | u32(row_base) | u32(h_base) | u32(m_base)) & 3u) == 0u;
    if (vec4 && width <= GATE_THREADS * GATE_MAX_REG) {
        u32 w4 = width >> 2u;
        float4* out4 = reinterpret_cast<float4*>(out + row_base);
        float4 reg[GATE_VEC_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            float4 v = (idx4 < w4)
                ? gate_eval4(h, a, b, fg, mg, h_base, m_base, row_base, idx4, scale_a, mode)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[j] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            if (idx4 < w4) {
                float4 v = reg[j];
                float4 wv = gate_weight4(norm_w, idx4, w_bf16);
                out4[idx4] = make_float4(
                    v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            }
        }
    } else if (width <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < width)
                ? gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode)
                : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < width) {
                out[row_base + idx] = reg[j] * inv * gate_weight_at(norm_w, idx, w_bf16);
            }
        }
    } else {
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            out[row_base + idx] = v * inv * gate_weight_at(norm_w, idx, w_bf16);
        }
    }
}

// Fuses standalone cross-pass gate blend without trailing RMS norm.
extern "C" __global__ __launch_bounds__(GATE_WARPS * 32u) void rocm_gate_blend_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    float* out,
    float scale_a,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode) {
    u64 gid = u64(blockIdx.x) * GATE_THREADS + threadIdx.x;
    u64 total = u64(rows) * width;
    if (gid >= total) return;

    u32 row = u32(gid / width);
    u32 idx = u32(gid % width);
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;
    out[gid] = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
}
#endif
