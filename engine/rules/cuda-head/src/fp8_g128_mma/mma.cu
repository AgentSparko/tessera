// Warp-cooperative FP16 MMA kernels for `fp8_g128` (`m >= 5`).
#include <tessera/1/core>
#include <tessera/1/mma>
#ifndef FG128_MMA_THREADS
#define FG128_MMA_THREADS 256u
#endif
#ifndef FG128_MMA8_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FG128_MMA8_BLK 1u
#else
#define FG128_MMA8_BLK 2u
#endif
#endif
#ifndef FG128_MMA16_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FG128_MMA16_BLK 1u
#else
#define FG128_MMA16_BLK 2u
#endif
#endif
#ifndef FG128_MMA32_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FG128_MMA32_BLK 1u
#else
#define FG128_MMA32_BLK 2u
#endif
#endif
using namespace tessera;

namespace {

TESSERA_FN float4 load_x4(const u8* x, u64 idx, u32 flags) {
    if ((flags & 1u) == 0u) return *reinterpret_cast<const float4*>(x + idx * 4u);
    uint2 r = *reinterpret_cast<const uint2*>(x + idx * 2u);
    return make_float4(prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                       prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
}

TESSERA_FN void store_y(u8* y, u64 idx, float val, u32 flags) {
    if ((flags & 2u) != 0u) *reinterpret_cast<u16*>(y + idx * 2u) = prim::to_bf16(val);
    else *reinterpret_cast<float*>(y + idx * 4u) = val;
}

TESSERA_FN u64 evict_pol() {
    u64 pol = 0ull;
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN u64 normal_pol() {
    u64 pol = 0ull;
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN uint4 ld_w4(const u8* p, bool aln, u64 pol) {
    if (!aln) {
        const u32* q = reinterpret_cast<const u32*>(p);
        return make_uint4(q[0], q[1], q[2], q[3]);
    }
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#elif defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)pol;
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

TESSERA_FN void store_b(u32* tab, u32 row, u32 lane, const float v[4]) {
    u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
    u32* p = tab + ks * 64u + ((row * 4u + cl) * 2u + reg);
    p[0] = mma::f32x2_to_f16x2(v[0], v[1]);
    p[2] = mma::f32x2_to_f16x2(v[2], v[3]);
}

TESSERA_FN void fetch_tile8(const u8* w, u32 n0, u32 lim, u32 ng, u32 g0, bool full, u32 warp,
                            u32 lane, bool aln, u64 pol, uint4 r4[4], uint4& t4) {
    u32 r0 = warp * 2u, r1 = r0 + 1u;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if (r0 < lim) {
        const u8* p0 = w + (u64(n0 + r0) * ng + g0) * 132u;
        r4[0] = ld_w4(p0 + u64(lane) * 16u, aln, pol);
        r4[1] = full ? ld_w4(p0 + 512u + u64(lane) * 16u, aln, pol) : z;
    } else {
        r4[0] = z; r4[1] = z;
    }
    if (r1 < lim) {
        const u8* p1 = w + (u64(n0 + r1) * ng + g0) * 132u;
        r4[2] = ld_w4(p1 + u64(lane) * 16u, aln, pol);
        r4[3] = full ? ld_w4(p1 + 512u + u64(lane) * 16u, aln, pol) : z;
    } else {
        r4[2] = z; r4[3] = z;
    }
    if (full) {
        if (lane < 4u) {
            u32 r = r0 + (lane >> 1u);
            u32 off = 1024u + (lane & 1u) * 16u;
            t4 = (r < lim) ? ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + off, aln, pol) : z;
        }
    } else if (lane < 2u) {
        u32 r = r0 + lane;
        t4 = (r < lim) ? ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + 512u, aln, pol) : z;
    }
}

TESSERA_FN void store_tile8(const uint4 r4[4], uint4 t4, bool full, u32 warp, u32 lane,
                            u32 wsm[16][264]) {
    u32 r0 = warp * 2u, r1 = r0 + 1u;
    reinterpret_cast<uint4*>(wsm[r0])[lane] = r4[0];
    reinterpret_cast<uint4*>(wsm[r1])[lane] = r4[2];
    if (full) {
        reinterpret_cast<uint4*>(wsm[r0])[32u + lane] = r4[1];
        reinterpret_cast<uint4*>(wsm[r1])[32u + lane] = r4[3];
        if (lane < 4u) reinterpret_cast<uint4*>(wsm[r0 + (lane >> 1u)])[64u + (lane & 1u)] = t4;
    } else if (lane < 2u) {
        reinterpret_cast<uint4*>(wsm[r0 + lane])[32u] = t4;
    }
}

TESSERA_FN float scale_x4(float4 xv, float v[4]) {
    v[0] = xv.x; v[1] = xv.y; v[2] = xv.z; v[3] = xv.w;
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (amax <= 32768.0f) return 1.0f;
    float inv = 32768.0f / amax;
    v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;
    return amax * (1.0f / 32768.0f);
}

TESSERA_FN void stage_x_to_regs(const u8* x, u32 r_start, u32 m, u32 k, u32 g, u32 flags, u32 lane,
                                u32 xsm[512u], float sx_sm[8u], u32 fb[8][2], float& sx0,
                                float& sx1) {
    u32 lim = (m > r_start) ? min(8u, m - r_start) : 0u;
    u32 r = 0u;
    for (; r + 1u < lim; r += 2u) {
        float4 x0 = load_x4(x, u64(r_start + r) * k + u64(g) * 128u + u64(lane) * 4u, flags);
        float4 x1 = load_x4(x, u64(r_start + r + 1u) * k + u64(g) * 128u + u64(lane) * 4u, flags);
        float v0[4], v1[4];
        float s0 = scale_x4(x0, v0);
        float s1 = scale_x4(x1, v1);
        store_b(xsm, r, lane, v0);
        store_b(xsm, r + 1u, lane, v1);
        if (lane == 0u) { sx_sm[r] = s0; sx_sm[r + 1u] = s1; }
    }
    if (r < lim) {
        float4 xv = load_x4(x, u64(r_start + r) * k + u64(g) * 128u + u64(lane) * 4u, flags);
        float v[4];
        float s = scale_x4(xv, v);
        store_b(xsm, r, lane, v);
        if (lane == 0u) sx_sm[r] = s;
    }
    __syncwarp();
    bool ok = (lane >> 2u) < lim;
    const u32* xb = xsm + (lane << 1u);
#pragma unroll
    for (u32 k16 = 0u; k16 < 8u; k16++) {
        uint2 b2 = ok ? *reinterpret_cast<const uint2*>(xb + k16 * 64u) : make_uint2(0u, 0u);
        fb[k16][0] = b2.x;
        fb[k16][1] = b2.y;
    }
    u32 r0 = (lane & 3u) * 2u;
    sx0 = (r0 < lim) ? sx_sm[r0] : 0.0f;
    sx1 = (r0 + 1u < lim) ? sx_sm[r0 + 1u] : 0.0f;
}

template <u32 MT>
TESSERA_FN void mma_tile8(const u32 wsm[16][264], const u32 fb[MT][8][2], const float sx0[MT],
                          const float sx1[MT], u32 warp, u32 lane, float acc[MT][4]) {
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    float gacc[MT][4] = {};
    u32 sh = (tid4 & 1u) << 4u, sub = tid4 >> 1u, base = warp * 33u;
    float sc0 = __uint_as_float(wsm[gid][base]);
    float sc8 = __uint_as_float(wsm[gid + 8u][base]);
#pragma unroll
    for (u32 k16 = 0u; k16 < 8u; k16++) {
        u32 o = base + 1u + k16 * 4u + sub;
        u32 fa[4] = {
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o + 2u] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o + 2u] >> sh)),
        };
#pragma unroll
        for (u32 ti = 0u; ti < MT; ti++) {
            u32 b[2] = {fb[ti][k16][0], fb[ti][k16][1]};
            mma::mma_m16n8k16(gacc[ti], fa, b);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < MT; ti++) {
        acc[ti][0] = fmaf(sc0 * sx0[ti], gacc[ti][0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0 * sx1[ti], gacc[ti][1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8 * sx0[ti], gacc[ti][2], acc[ti][2]);
        acc[ti][3] = fmaf(sc8 * sx1[ti], gacc[ti][3], acc[ti][3]);
    }
}

template <u32 MT>
TESSERA_FN void fp8_mma_run(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    alignas(16) __shared__ union {
        u32 w[2u][16u][264u];
        float red[8u][8u][16u];
    } sm;

    u32 ng = k >> 7u, n0 = blockIdx.x * 16u;
    if (n0 >= n) return;
    u32 lim = min(16u, n - n0);
    bool aln = (reinterpret_cast<u64>(w) & 15ull) == 0ull;
    u64 pol = evict_pol();
    float acc[MT][4] = {};
    uint4 r4[4], t4 = make_uint4(0u, 0u, 0u, 0u);
    fetch_tile8(w, n0, lim, ng, 0u, ng >= 8u, warp, lane, aln, pol, r4, t4);

    u32 buf = 0u;
    for (u32 g0 = 0u; g0 < ng; g0 += 8u) {
        bool full = (g0 + 8u <= ng);
        bool active = full || (warp < 4u);
        u32* xsm = &sm.w[buf][warp * 2u][0u];
        float* sxsm = reinterpret_cast<float*>(xsm + 512u);
        u32 fb[MT][8][2];
        float sx0[MT], sx1[MT];
        if (active) {
#pragma unroll
            for (u32 ti = 0u; ti < MT; ti++) {
                if (ti > 0u) __syncwarp();
                stage_x_to_regs(x, ti * 8u, m, k, g0 + warp, flags, lane, xsm, sxsm, fb[ti], sx0[ti], sx1[ti]);
            }
        }
        __syncwarp();
        store_tile8(r4, t4, full, warp, lane, sm.w[buf]);
        prim::block_sync();
        if (g0 + 8u < ng) {
            fetch_tile8(w, n0, lim, ng, g0 + 8u, g0 + 16u <= ng, warp, lane, aln, pol, r4, t4);
        }
        if (active) mma_tile8<MT>(sm.w[buf], fb, sx0, sx1, warp, lane, acc);
        buf ^= 1u;
    }

#pragma unroll
    for (u32 ti = 0u; ti < MT; ti++) {
        u32 r_base = ti * 8u;
        u32 mr = (m > r_base) ? min(8u, m - r_base) : 0u;
        prim::block_sync();
        u32 r0 = tid4 * 2u;
        sm.red[warp][r0][gid] = acc[ti][0];
        sm.red[warp][r0 + 1u][gid] = acc[ti][1];
        sm.red[warp][r0][gid + 8u] = acc[ti][2];
        sm.red[warp][r0 + 1u][gid + 8u] = acc[ti][3];
        prim::block_sync();
        if (tid < mr * 16u) {
            u32 r = tid >> 4u, c = tid & 15u;
            if (c < lim) {
                float v = (sm.red[0][r][c] + sm.red[1][r][c]) + (sm.red[2][r][c] + sm.red[3][r][c])
                        + (sm.red[4][r][c] + sm.red[5][r][c]) + (sm.red[6][r][c] + sm.red[7][r][c]);
                store_y(y, u64(r_base + r) * n + n0 + c, v, flags);
            }
        }
    }
}


TESSERA_FN void fetch_tile64(const u8* w, u32 n0, u32 n, u32 ng, u32 g0, u32 warp, u32 lane,
                             bool aln, u64 pol, uint4 r4[8], uint4& t4) {
    u32 lim = (n > n0) ? min(64u, n - n0) : 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 8u; dr++) {
        u32 r = warp * 8u + dr;
        if (r < lim) {
            r4[dr] = ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + u64(lane) * 16u, aln, pol);
        } else {
            r4[dr] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (lane < 8u) {
        u32 r = warp * 8u + lane;
        if (r < lim) t4 = ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + 512u, aln, pol);
        else t4 = make_uint4(0u, 0u, 0u, 0u);
    }
}

TESSERA_FN void store_tile64(const uint4 r4[8], uint4 t4, u32 warp, u32 lane, u32 wsm[64][132]) {
#pragma unroll
    for (u32 dr = 0u; dr < 8u; dr++) reinterpret_cast<uint4*>(wsm[warp * 8u + dr])[lane] = r4[dr];
    if (lane < 8u) reinterpret_cast<uint4*>(wsm[warp * 8u + lane])[32u] = t4;
}

TESSERA_FN void stage_x_row(const u8* x, u32 r, u32 m, u32 k, u32 g, u32 flags, u32 lane,
                            u32* xsm, float* sx_sm) {
    if (r >= m) return;
    float4 xv = load_x4(x, u64(r) * k + u64(g) * 128u + u64(lane) * 4u, flags);
    float v[4];
    float sc = scale_x4(xv, v);
    store_b(xsm + (r >> 3u) * 512u, r & 7u, lane, v);
    if (lane == 0u) sx_sm[r] = sc;
}

template <u32 MT>
TESSERA_FN void mma_tile_wide(const u32 wsm[16][132], const u32* xsm, const float* sx, u32 sub,
                              u32 lane, u32 m, float acc[MT][4]) {
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    float gacc[MT][4] = {};
    u32 sh = (tid4 & 1u) << 4u, s2 = tid4 >> 1u, base = sub * 33u;
    float sc0 = __uint_as_float(wsm[gid][base]);
    float sc8 = __uint_as_float(wsm[gid + 8u][base]);
#pragma unroll
    for (u32 k16 = 0u; k16 < 8u; k16++) {
        u32 o = base + 1u + k16 * 4u + s2;
        u32 fa[4] = {
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o + 2u] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o + 2u] >> sh)),
        };
#pragma unroll
        for (u32 ti = 0u; ti < MT; ti++) {
            u32 row_b = ti * 8u + (lane >> 2u);
            uint2 b2 = (row_b < m)
                           ? *reinterpret_cast<const uint2*>(xsm + ti * 512u + k16 * 64u
                                                             + (lane << 1u))
                           : make_uint2(0u, 0u);
            u32 b[2] = {b2.x, b2.y};
            mma::mma_m16n8k16(gacc[ti], fa, b);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < MT; ti++) {
        u32 r0 = ti * 8u + tid4 * 2u;
        float sx0 = (r0 < m) ? sx[r0] : 0.0f;
        float sx1 = (r0 + 1u < m) ? sx[r0 + 1u] : 0.0f;
        acc[ti][0] = fmaf(sc0 * sx0, gacc[ti][0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0 * sx1, gacc[ti][1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8 * sx0, gacc[ti][2], acc[ti][2]);
        acc[ti][3] = fmaf(sc8 * sx1, gacc[ti][3], acc[ti][3]);
    }
}

template <u32 MT>
TESSERA_FN void store_acc_out(const float acc[MT][4], float out[][16u], u32 gid, u32 tid4) {
#pragma unroll
    for (u32 ti = 0u; ti < MT; ti++) {
        u32 r0 = ti * 8u + tid4 * 2u;
        out[r0][gid] = acc[ti][0];
        out[r0 + 1u][gid] = acc[ti][1];
        out[r0][gid + 8u] = acc[ti][2];
        out[r0 + 1u][gid + 8u] = acc[ti][3];
    }
}

template <u32 N_GRPS, u32 X_LEN, u32 SX_LEN>
TESSERA_FN void stage_x_batch(const u8* x, u32 m, u32 k, u32 g_base, u32 g_stride, u32 flags,
                              u32 warp, u32 lane, u32 xsm[N_GRPS][X_LEN],
                              float sx_sm[N_GRPS][SX_LEN]) {
    for (u32 idx = warp; idx < N_GRPS * m; idx += 8u) {
        u32 grp = idx & (N_GRPS - 1u);
        u32 r = idx / N_GRPS;
        stage_x_row(x, r, m, k, g_base + grp * g_stride, flags, lane, xsm[grp], sx_sm[grp]);
    }
}

// 8-warp 64-col (4N x 2K) register-prefetched kernel for M <= 16.
template <u32 MT>
TESSERA_FN void fp8_mma_wide16(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    constexpr u32 X_GRPS = (MT == 1u) ? 4u : 2u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp & 3u, wk = warp >> 2u;
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    alignas(16) __shared__ union {
        struct {
            u32 w[64u][132u];
            u32 x[X_GRPS][MT * 512u];
            float sx[X_GRPS][MT * 8u];
        } k;
        float out[2u][4u][MT * 8u][16u];
    } sm;

    u32 nbase = blockIdx.x * 64u;
    if (nbase >= n) return;
    u32 ng = k >> 7u;
    bool aln = (reinterpret_cast<u64>(w) & 15ull) == 0ull;
    u64 pol = evict_pol();

    float acc[MT][4u] = {};
    uint4 r4[8u], t4 = make_uint4(0u, 0u, 0u, 0u);
    fetch_tile64(w, nbase, n, ng, 0u, warp, lane, aln, pol, r4, t4);

    for (u32 g0 = 0u; g0 < ng; g0 += 4u) {
        store_tile64(r4, t4, warp, lane, sm.k.w);
        if constexpr (MT == 1u) {
            stage_x_batch<4u, 512u, 8u>(x, m, k, g0, 1u, flags, warp, lane, sm.k.x, sm.k.sx);
            prim::block_sync();
            if (g0 + 4u < ng) fetch_tile64(w, nbase, n, ng, g0 + 4u, warp, lane, aln, pol, r4, t4);
            u32 s0 = wk * 2u;
            mma_tile_wide<1u>(sm.k.w + wn * 16u, sm.k.x[s0], sm.k.sx[s0], s0, lane, m, acc);
            mma_tile_wide<1u>(sm.k.w + wn * 16u, sm.k.x[s0 + 1u], sm.k.sx[s0 + 1u], s0 + 1u, lane,
                              m, acc);
        } else {
            stage_x_batch<2u, 1024u, 16u>(x, m, k, g0, 2u, flags, warp, lane, sm.k.x, sm.k.sx);
            prim::block_sync();
            if (g0 + 4u < ng) fetch_tile64(w, nbase, n, ng, g0 + 4u, warp, lane, aln, pol, r4, t4);
            mma_tile_wide<2u>(sm.k.w + wn * 16u, sm.k.x[wk], sm.k.sx[wk], wk * 2u, lane, m, acc);
            prim::block_sync();
            stage_x_batch<2u, 1024u, 16u>(x, m, k, g0 + 1u, 2u, flags, warp, lane, sm.k.x, sm.k.sx);
            prim::block_sync();
            mma_tile_wide<2u>(sm.k.w + wn * 16u, sm.k.x[wk], sm.k.sx[wk], wk * 2u + 1u, lane, m,
                              acc);
        }
        if (g0 + 4u < ng) prim::block_sync();
    }

    prim::block_sync();
    u32 n0 = nbase + wn * 16u;
    if (n0 < n) store_acc_out<MT>(acc, sm.out[wk][wn], gid, tid4);
    prim::block_sync();
    if (n0 >= n) return;
    u32 n_lim = min(16u, n - n0);
    for (u32 idx = wk * 32u + lane; idx < m * 16u; idx += 64u) {
        u32 r = idx >> 4u, c = idx & 15u;
        if (c < n_lim) {
            float v = sm.out[0u][wn][r][c] + sm.out[1u][wn][r][c];
            store_y(y, u64(r) * n + n0 + c, v, flags);
        }
    }
}

// 8-warp 64x32 register-prefetched kernel with N-major L2 reuse.
TESSERA_FN void fp8_mma_wide32(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wn = warp & 3u, wm = warp >> 2u;
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    alignas(16) __shared__ union {
        struct {
            u32 w[64u][132u];
            u32 x[4u * 512u];
            float sx[32u];
        } k;
        float out[8u][16u][16u];
    } sm;

    u32 m_tiles = (m + 31u) >> 5u;
    u32 mbase = (blockIdx.x % m_tiles) * 32u;
    u32 nbase = (blockIdx.x / m_tiles) * 64u;
    if (mbase >= m || nbase >= n) return;
    u32 mloc = min(32u, m - mbase);
    u32 ng = k >> 7u;
    u32 x_elem = ((flags & 1u) != 0u) ? 2u : 4u;
    u32 y_elem = ((flags & 2u) != 0u) ? 2u : 4u;
    const u8* xb = x + u64(mbase) * k * x_elem;
    u8* yb = y + u64(mbase) * n * y_elem;
    bool aln = (reinterpret_cast<u64>(w) & 15ull) == 0ull;
    u64 pol = (m_tiles > 1u) ? normal_pol() : evict_pol();

    float acc[2u][4u] = {};
    uint4 r4[8u], t4 = make_uint4(0u, 0u, 0u, 0u);
    fetch_tile64(w, nbase, n, ng, 0u, warp, lane, aln, pol, r4, t4);

    u32 m_off = wm * 16u;
    u32 m_lim = (mloc > m_off) ? min(16u, mloc - m_off) : 0u;
    const u32* xwarp = sm.k.x + wm * 1024u;
    const float* sxwarp = sm.k.sx + m_off;

    for (u32 g0 = 0u; g0 < ng; g0 += 4u) {
        store_tile64(r4, t4, warp, lane, sm.k.w);
        for (u32 r = warp; r < 32u; r += 8u) {
            stage_x_row(xb, r, mloc, k, g0, flags, lane, sm.k.x, sm.k.sx);
        }
        prim::block_sync();
        if (g0 + 4u < ng) {
            fetch_tile64(w, nbase, n, ng, g0 + 4u, warp, lane, aln, pol, r4, t4);
        }
#pragma unroll
        for (u32 sub = 0u; sub < 4u; sub++) {
            if (sub > 0u) {
                prim::block_sync();
                for (u32 r = warp; r < 32u; r += 8u) {
                    stage_x_row(xb, r, mloc, k, g0 + sub, flags, lane, sm.k.x, sm.k.sx);
                }
                prim::block_sync();
            }
            if (m_lim > 0u) {
                mma_tile_wide<2u>(sm.k.w + wn * 16u, xwarp, sxwarp, sub, lane, m_lim, acc);
            }
        }
        if (g0 + 4u < ng) prim::block_sync();
    }

    prim::block_sync();
    u32 n0 = nbase + wn * 16u;
    if (n0 >= n || m_lim == 0u) return;
    u32 n_lim = min(16u, n - n0);
    store_acc_out<2u>(acc, sm.out[warp], gid, tid4);
    __syncwarp();
    for (u32 idx = lane; idx < m_lim * 16u; idx += 32u) {
        u32 r = idx >> 4u, c = idx & 15u;
        if (c < n_lim) store_y(yb, u64(m_off + r) * n + n0 + c, sm.out[warp][r][c], flags);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA8_BLK) void tessera_fp8_g128_mma8(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_run<1u>(x, w, y, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA16_BLK) void tessera_fp8_g128_mma16(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_run<2u>(x, w, y, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA32_BLK) void tessera_fp8_g128_wide8(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_wide16<1u>(x, w, y, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA32_BLK) void tessera_fp8_g128_wide16(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_wide16<2u>(x, w, y, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA32_BLK) void tessera_fp8_g128_mma32(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_wide32(x, w, y, m, n, k, flags);
}
