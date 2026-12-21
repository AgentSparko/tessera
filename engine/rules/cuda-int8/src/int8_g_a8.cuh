// W8A8 int8 Tensor-Core prep and MMA helpers for cuda_int8_g.

#ifndef TESSERA_INT8_G_A8_CUH
#define TESSERA_INT8_G_A8_CUH

#if defined(TESSERA_CUDA)

#ifndef I8G_G
#define I8G_G 64u
#endif
#ifndef I8G_TAIL
#define I8G_TAIL 0
#endif
#ifndef I8G_A8_PREP_THREADS
#define I8G_A8_PREP_THREADS 256u
#endif
#ifndef I8G_A8_PREP_BLK
#define I8G_A8_PREP_BLK 4u
#endif

namespace {

TESSERA_FN float i8g_a8_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN u32 i8g_a8_pack4(float a, float b, float c, float d, float inv) {
    u32 q0 = __float_as_uint(fmaf(a, inv, 12582912.0f));
    u32 q1 = __float_as_uint(fmaf(b, inv, 12582912.0f));
    u32 q2 = __float_as_uint(fmaf(c, inv, 12582912.0f));
    u32 q3 = __float_as_uint(fmaf(d, inv, 12582912.0f));
    u32 lo = __byte_perm(q0, q1, 0x0040u);
    u32 hi = __byte_perm(q2, q3, 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

TESSERA_FN float i8g_a8_max4(float a, float4 v) {
    return fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
}

TESSERA_FN float i8g_a8_load1(const mma::x_t* p) {
#if defined(X_BF16)
    return __uint_as_float(u32(*reinterpret_cast<const u16*>(p)) << 16u);
#else
    return __ldg(p);
#endif
}

TESSERA_FN float i8g_a8_max_bf8(float a, uint4 h) {
    u32 ws[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        a = fmaxf(a, fmaxf(fabsf(__uint_as_float(ws[j] << 16u)),
                           fabsf(__uint_as_float(ws[j] & 0xFFFF0000u))));
    }
    return a;
}

TESSERA_FN uint4 i8g_a8_pack_bf16(uint4 h0, uint4 h1, float inv) {
    return make_uint4(
        i8g_a8_pack4(__uint_as_float(h0.x << 16u), __uint_as_float(h0.x & 0xFFFF0000u),
                     __uint_as_float(h0.y << 16u), __uint_as_float(h0.y & 0xFFFF0000u), inv),
        i8g_a8_pack4(__uint_as_float(h0.z << 16u), __uint_as_float(h0.z & 0xFFFF0000u),
                     __uint_as_float(h0.w << 16u), __uint_as_float(h0.w & 0xFFFF0000u), inv),
        i8g_a8_pack4(__uint_as_float(h1.x << 16u), __uint_as_float(h1.x & 0xFFFF0000u),
                     __uint_as_float(h1.y << 16u), __uint_as_float(h1.y & 0xFFFF0000u), inv),
        i8g_a8_pack4(__uint_as_float(h1.z << 16u), __uint_as_float(h1.z & 0xFFFF0000u),
                     __uint_as_float(h1.w << 16u), __uint_as_float(h1.w & 0xFFFF0000u), inv));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(I8G_A8) && I8G_A8 != 0

constexpr u32 A8_BLK = I8G_G + 2u;
constexpr u32 A8_CB = 128u + 256u / I8G_G;

TESSERA_FN float i8g_a8_scale(const u8* p) {
    return mma::f16_to_f32(*reinterpret_cast<const u16*>(p));
}

TESSERA_FN void i8g_mma_s8_k32(int (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN u32 i8g_ld_s8x4(const u8* p) {
    u32 lo = *reinterpret_cast<const u16*>(p);
    u32 hi = *reinterpret_cast<const u16*>(p + 2u);
    return lo | (hi << 16u);
}

TESSERA_FN void i8g_a8_accum(float (&acc)[4], const int (&id)[4], float w_lo, float w_hi) {
    acc[0] = fmaf(float(id[0]), w_lo, acc[0]);
    acc[1] = fmaf(float(id[1]), w_lo, acc[1]);
    acc[2] = fmaf(float(id[2]), w_hi, acc[2]);
    acc[3] = fmaf(float(id[3]), w_hi, acc[3]);
}

// Prefetches pre-quantized int8 x slice (128 K) via L1-cached __ldg.
TESSERA_FN void i8g_a8_fetch_x(uint4 (&xr)[4], const u8* xq, u32 r0, u32 m, u32 k_pad, u32 at,
                               u32 tid) {
    u32 r = tid >> 1u;
    const uint4* p =
        reinterpret_cast<const uint4*>(xq + u64(r0 + r) * k_pad + at + ((tid & 1u) ? 64u : 0u));
    bool ok = r0 + r < m;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        xr[i] = ok ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Stores prefetched int8 x slice into swizzled SMEM.
TESSERA_FN void i8g_a8_store_x(u32 (*sx)[32u], const uint4 (&xr)[4], u32 tid) {
    u32 r = tid >> 1u;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 chunk = ((tid & 1u) ? 4u : 0u) + i;
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = xr[i];
    }
}

// Loads pre-quantized int8 x rows into swizzled SMEM.
template <u32 MT, u32 THREADS>
TESSERA_FN void i8g_a8_load_xs(u32 (*sx)[32u], const u8* xq, u32 r0, u32 m, u32 k_pad, u32 at,
                               u32 tid) {
    for (u32 i = tid; i < MT * 8u; i += THREADS) {
        u32 r = i >> 3u, chunk = i & 7u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + r < m) {
            v = __ldg(reinterpret_cast<const uint4*>(xq + u64(r0 + r) * k_pad + at + (chunk << 4u)));
        }
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = v;
    }
}

template <u32 S>
TESSERA_FN void i8g_a8_ld_w(const u8* lo, const u8* hi, u32 sb, u32 t, u32 (&a)[S][4]) {
#pragma unroll
    for (u32 s = 0u; s < S; s++) {
        u32 b0 = sb + 2u + (s << 5u) + (t << 2u), b1 = b0 + 16u;
        a[s][0] = i8g_ld_s8x4(lo + b0); a[s][1] = i8g_ld_s8x4(hi + b0);
        a[s][2] = i8g_ld_s8x4(lo + b1); a[s][3] = i8g_ld_s8x4(hi + b1);
    }
}

template <u32 S>
TESSERA_FN void i8g_a8_ld_x(const u32 (*sx)[32u], u32 mr, u32 kk0, u32 lb_half, u32 (&f)[S][4]) {
#pragma unroll
    for (u32 s = 0u; s < S; s++) {
        lu_ldm4(f[s], &sx[mr][((((kk0 + s) << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
    }
}

// Tall-M W8A8 stage: 32 outputs x 64 rows, 128 K.
template <u32 SW_S>
TESSERA_FN void i8g_a8_stage_mm(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[32u],
                                const u32 (&sh)[2][2], u32 n_base, u32 m_base, u32 lane,
                                float (&acc)[2][8][4]) {
    constexpr u32 S = I8G_G / 32u, NG = 4u / S;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo[2];
    const u8* hi[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 sh0 = (!I8G_TAIL && A8_CB % 8u == 0u) ? 0u : sh[ni][0];
        u32 sh1 = (!I8G_TAIL && A8_CB % 8u == 0u) ? 0u : sh[ni][1];
        lo[ni] = sw[n_base + (ni << 4u) + g] + sw_off + sh0;
        hi[ni] = sw[n_base + (ni << 4u) + g + 8u] + sw_off + sh1;
    }
#pragma unroll
    for (u32 grp = 0u; grp < NG; grp++) {
        u32 sb = grp * A8_BLK, kk0 = grp * S;
        float w_lo[2], w_hi[2];
        u32 a[2][S][4];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            w_lo[ni] = i8g_a8_scale(lo[ni] + sb);
            w_hi[ni] = i8g_a8_scale(hi[ni] + sb);
            i8g_a8_ld_w<S>(lo[ni], hi[ni], sb, t, a[ni]);
        }
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 f[S][4];
            i8g_a8_ld_x<S>(sx, m_base + (h << 4u) + lb_row, kk0, lb_half, f);
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                int id0[4] = {0, 0, 0, 0}, id1[4] = {0, 0, 0, 0};
#pragma unroll
                for (u32 s = 0u; s < S; s++) {
                    u32 fb0[2] = {f[s][0], f[s][1]}, fb1[2] = {f[s][2], f[s][3]};
                    i8g_mma_s8_k32(id0, a[ni][s], fb0);
                    i8g_mma_s8_k32(id1, a[ni][s], fb1);
                }
                i8g_a8_accum(acc[ni][h * 2u], id0, w_lo[ni], w_hi[ni]);
                i8g_a8_accum(acc[ni][h * 2u + 1u], id1, w_lo[ni], w_hi[ni]);
            }
        }
    }
}

// Small-M W8A8 stage: 16 outputs x (MI*8) rows, zero spill.
template <u32 K0, u32 NK, u32 MI, u32 SW_S>
TESSERA_FN void i8g_a8_stage_s(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[32u],
                               const u32 (&sh)[2], u32 n_base, u32 m_base, u32 lane,
                               float (&acc)[MI][4]) {
    constexpr u32 S = I8G_G / 32u, NG = NK / S;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    const u8* lo = sw[n_base + g] + sw_off + ((!I8G_TAIL && A8_CB % 8u == 0u) ? 0u : sh[0]);
    const u8* hi = sw[n_base + g + 8u] + sw_off + ((!I8G_TAIL && A8_CB % 8u == 0u) ? 0u : sh[1]);
#pragma unroll 1
    for (u32 gl = 0u; gl < NG; gl++) {
        u32 grp = (K0 / S) + gl, kk0 = K0 + gl * S, sb = grp * A8_BLK;
        float w_lo = i8g_a8_scale(lo + sb), w_hi = i8g_a8_scale(hi + sb);
        u32 a[S][4];
        i8g_a8_ld_w<S>(lo, hi, sb, t, a);
#if I8G_G == 64u
#pragma unroll
#else
#pragma unroll 1
#endif
        for (u32 h = 0u; h < MI / 2u; h++) {
            u32 f[S][4];
            i8g_a8_ld_x<S>(sx, m_base + (h << 4u) + lb_row, kk0, lb_half, f);
            int id[4] = {0, 0, 0, 0};
#pragma unroll
            for (u32 s = 0u; s < S; s++) {
                u32 fb0[2] = {f[s][0], f[s][1]};
                i8g_mma_s8_k32(id, a[s], fb0);
            }
            i8g_a8_accum(acc[h * 2u], id, w_lo, w_hi);
            id[0] = id[1] = id[2] = id[3] = 0;
#pragma unroll
            for (u32 s = 0u; s < S; s++) {
                u32 fb1[2] = {f[s][2], f[s][3]};
                i8g_mma_s8_k32(id, a[s], fb1);
            }
            i8g_a8_accum(acc[h * 2u + 1u], id, w_lo, w_hi);
        }
        if constexpr ((MI & 1u) != 0u) {
            u32 mr = m_base + ((MI - 1u) << 3u) + (lane & 7u);
            int id[4] = {0, 0, 0, 0};
#pragma unroll
            for (u32 s = 0u; s < S; s++) {
                u32 f2[2];
                mma::ldmatrix_x2(f2, &sx[mr][((((kk0 + s) << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
                i8g_mma_s8_k32(id, a[s], f2);
            }
            i8g_a8_accum(acc[MI - 1u], id, w_lo, w_hi);
        }
    }
}

#endif

}  // namespace

// Quantizes activation rows to int8 with per-row f32 scales.
extern "C" __global__ __launch_bounds__(I8G_A8_PREP_THREADS, I8G_A8_PREP_BLK) void tessera_i8g_a8_prep(
    const mma::x_t* x, u32* out, u32 m, u32 k) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= m) return;
    u32 k_pad = (k + 127u) & ~127u;
    const mma::x_t* xr = x + u64(row) * k;
    u8* dst = reinterpret_cast<u8*>(out) + u64(row) * k_pad;
    float* xs = reinterpret_cast<float*>(out + ((u64(m) * k_pad) >> 2u));
    __shared__ float sm[8];
    auto finish_max = [&](float amax) -> float {
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((tid & 31u) == 0u) sm[tid >> 5u] = amax;
        prim::block_sync();
        if (tid < 32u) {
            float v = (tid < 8u) ? sm[tid] : 0.0f;
#pragma unroll
            for (u32 off = 4u; off > 0u; off >>= 1u) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
            if (tid == 0u) { sm[0] = v; xs[row] = v * (1.0f / 127.0f); }
        }
        prim::block_sync();
        float rm = sm[0];
        return (rm > 0.0f) ? (127.0f * i8g_a8_rcp(rm)) : 0.0f;
    };
#if defined(X_BF16)
    // Single-pass register-buffered BF16 path up to 8192 columns.
    if (k <= 8192u && (k & 15u) == 0u) {
        uint4 b0[2], b1[2];
        float amax = 0.0f;
        u32 col0 = tid * 16u, col1 = col0 + 4096u;
        if (col0 < k) {
            b0[0] = __ldg(reinterpret_cast<const uint4*>(xr + col0));
            b1[0] = __ldg(reinterpret_cast<const uint4*>(xr + col0 + 8u));
            amax = i8g_a8_max_bf8(i8g_a8_max_bf8(amax, b0[0]), b1[0]);
        }
        if (col1 < k) {
            b0[1] = __ldg(reinterpret_cast<const uint4*>(xr + col1));
            b1[1] = __ldg(reinterpret_cast<const uint4*>(xr + col1 + 8u));
            amax = i8g_a8_max_bf8(i8g_a8_max_bf8(amax, b0[1]), b1[1]);
        }
        float inv = finish_max(amax);
        if (col0 < k_pad) {
            *reinterpret_cast<uint4*>(dst + col0) =
                (col0 < k) ? i8g_a8_pack_bf16(b0[0], b1[0], inv) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (col1 < k_pad) {
            *reinterpret_cast<uint4*>(dst + col1) =
                (col1 < k) ? i8g_a8_pack_bf16(b0[1], b1[1], inv) : make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
#endif
    float amax = 0.0f;
#if defined(X_BF16)
    u32 k8 = k & ~7u;
    for (u32 col = tid * 8u; col < k8; col += 256u * 8u) {
        amax = i8g_a8_max_bf8(amax, __ldg(reinterpret_cast<const uint4*>(xr + col)));
    }
    for (u32 col = k8 + tid; col < k; col += 256u) amax = fmaxf(amax, fabsf(i8g_a8_load1(xr + col)));
#else
    u32 k4 = k & ~3u;
    for (u32 col = tid * 4u; col < k4; col += 256u * 4u) amax = i8g_a8_max4(amax, mma::load_x4(xr + col));
    for (u32 col = k4 + tid; col < k; col += 256u) amax = fmaxf(amax, fabsf(i8g_a8_load1(xr + col)));
#endif
    float inv = finish_max(amax);
    for (u32 col = tid * 16u; col < k_pad; col += 256u * 16u) {
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (col + 16u <= k) {
#if defined(X_BF16)
            uint4 h0 = __ldg(reinterpret_cast<const uint4*>(xr + col));
            uint4 h1 = __ldg(reinterpret_cast<const uint4*>(xr + col + 8u));
            q = i8g_a8_pack_bf16(h0, h1, inv);
#else
            float4 a = mma::load_x4(xr + col), b = mma::load_x4(xr + col + 4u);
            float4 c = mma::load_x4(xr + col + 8u), d = mma::load_x4(xr + col + 12u);
            q = make_uint4(i8g_a8_pack4(a.x, a.y, a.z, a.w, inv),
                           i8g_a8_pack4(b.x, b.y, b.z, b.w, inv),
                           i8g_a8_pack4(c.x, c.y, c.z, c.w, inv),
                           i8g_a8_pack4(d.x, d.y, d.z, d.w, inv));
#endif
        } else if (col < k) {
            auto ld = [&](u32 off) -> float { return (col + off < k) ? i8g_a8_load1(xr + col + off) : 0.0f; };
            q = make_uint4(i8g_a8_pack4(ld(0u), ld(1u), ld(2u), ld(3u), inv),
                           i8g_a8_pack4(ld(4u), ld(5u), ld(6u), ld(7u), inv),
                           i8g_a8_pack4(ld(8u), ld(9u), ld(10u), ld(11u), inv),
                           i8g_a8_pack4(ld(12u), ld(13u), ld(14u), ld(15u), inv));
        }
        *reinterpret_cast<uint4*>(dst + col) = q;
    }
}

#endif
#endif  // TESSERA_INT8_G_A8_CUH
