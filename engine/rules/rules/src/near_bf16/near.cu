// Pipelined 128x128 and 64x64 BF16/F16 Tensor-Core near convolutions.
#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)
using namespace tessera;

#if defined(X_BF16) || defined(X_F16)
#define NEAR_X_HALF 1
#endif

union alignas(16) near_smem {
    struct { u32 sw[3][128][16]; u32 sx[3][128][16]; } k;
    float out[64][132];
};

union alignas(16) near64_smem {
    struct { u32 sw[2][64][16]; u32 sx[2][64][16]; } k;
    float out[64][68];
};

#ifndef MM_NEAR_STORE_CS
#define MM_NEAR_STORE_CS 1
#endif
#define MM_NEAR_THREADS 256
#ifndef MM_NEAR_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define MM_NEAR_BLK 1
#else
#define MM_NEAR_BLK 2
#endif
#endif
#ifndef MM_NEAR_SWIZZLE
#define MM_NEAR_SWIZZLE 8u
#endif

static __device__ __forceinline__ uint4 near_w_u4(uint4 v) {
#if defined(W_F16) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    return v;
#else
    return make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y),
                      mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}

static __device__ __forceinline__ void near_cp16_w(void* dst, const void* src, bool ok, u64 wp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    matmul::cp16_evict(dst, src, ok, wp);
#else
    (void)wp;
    *reinterpret_cast<uint4*>(dst) = ok ? near_w_u4(matmul::ld_nc4(src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

#if defined(NEAR_X_HALF)
static __device__ __forceinline__ void near_cp16_x(void* dst, const void* src, bool ok) {
#if defined(X_F16)
    matmul::cp16(dst, src, ok);
#else
    matmul::cp16_bf16(dst, src, ok);
#endif
}
#endif

static __device__ __forceinline__ uint4 near_pack_h8(const u16 h[8]) {
    uint4 v = make_uint4(
        u32(h[0]) | (u32(h[1]) << 16u), u32(h[2]) | (u32(h[3]) << 16u),
        u32(h[4]) | (u32(h[5]) << 16u), u32(h[6]) | (u32(h[7]) << 16u));
    return near_w_u4(v);
}

// 3-stage pipelined half Tensor-Core near conv, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_NEAR_THREADS, MM_NEAR_BLK) void tessera_mm_bf128x128_near(
    const mma::x_t* x, const u16* w, const u32* ids,
#if defined(HAS_PRE)
    const mma::x_t* pre,
#endif
    const mma::o_t* other, const u8* bias_p, mma::y_t* out, u32 m, u32 n, u32 k, u32 pixels,
    u32 in_pixels, u32 cin, u32 taps,
#if defined(HAS_PRE)
    u32 pre_pixels,
#endif
    u32 mode) {
    __shared__ near_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by, u32(MM_NEAR_SWIZZLE));
    u32 n0 = bx << 7u, r0 = by << 7u, m_base = wm << 5u, n_base = (warp & 1u) << 6u;
    u32 steps = (k + 31u) >> 5u, c_steps = cin >> 5u, tr = tid >> 2u, tc = tid & 3u, tsw = matmul::swiz<16u>(tr, tc);
    u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
    u32 row0 = r0 + tr, row1 = r0 + tr + 64u, p0 = row0 % pixels, p1 = row1 % pixels;
    u32 batch0 = row0 / pixels, batch1 = row1 / pixels;
#if defined(HAS_PRE)
    u32 body = in_pixels - pre_pixels, b0 = batch0 * body, b1 = batch1 * body;
#else
    u32 b0 = batch0 * in_pixels, b1 = batch1 * in_pixels;
#endif
    u32 id0_off = p0 * taps, id1_off = p1 * taps;
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u);
    auto x_ptr = [&](u32 batch, u32 bb, u32 id, u32 coff) -> const mma::x_t* {
#if defined(HAS_PRE)
        return (id < pre_pixels) ? (pre + u64(batch * pre_pixels + id) * cin + coff)
                                 : (x + u64(bb + (id - pre_pixels)) * cin + coff);
#else
        (void)batch; return x + u64(bb + id) * cin + coff;
#endif
    };
    float acc[4][4][4] = {};
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u; bool kok = off + (tc << 3u) < k;
        const u16* wpi = wp0 + off;
        u64 wp = matmul::evict_pol();
        near_cp16_w(&sm.k.sw[st][tr][tsw], wpi, (okm & 1u) && kok, wp);
        near_cp16_w(&sm.k.sw[st][tr + 64u][tsw], wpi + (u64(k) << 6u), (okm & 2u) && kok, wp);
#if defined(NEAR_X_HALF)
        u32 tap = si / c_steps, coff = ((si - tap * c_steps) << 5u) + (tc << 3u);
        u32 id0 = (okm & 4u) ? ids[id0_off + tap] : in_pixels, id1 = (okm & 8u) ? ids[id1_off + tap] : in_pixels;
        near_cp16_x(&sm.k.sx[st][tr][tsw], (id0 < in_pixels) ? x_ptr(batch0, b0, id0, coff) : x, id0 < in_pixels);
        near_cp16_x(&sm.k.sx[st][tr + 64u][tsw], (id1 < in_pixels) ? x_ptr(batch1, b1, id1, coff) : x, id1 < in_pixels);
#endif
        matmul::cp_commit();
    };
#if !defined(NEAR_X_HALF)
    auto ld8 = [&](u32 batch, u32 bb, u32 id, u32 coff, float4& a, float4& c) {
        if (id < in_pixels) { const float* p = x_ptr(batch, bb, id, coff); a = *reinterpret_cast<const float4*>(p); c = *reinterpret_cast<const float4*>(p + 4u); }
    };
    auto st_sx = [&](u32 st, float4 a0, float4 c0, float4 a1, float4 c1) {
        *reinterpret_cast<uint4*>(&sm.k.sx[st][tr][tsw]) = matmul::pk8_f32(a0, c0);
        *reinterpret_cast<uint4*>(&sm.k.sx[st][tr + 64u][tsw]) = matmul::pk8_f32(a1, c1);
    };
#endif
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p < steps) {
            issue(p, p);
#if !defined(NEAR_X_HALF)
            u32 tap = p / c_steps, coff = ((p - tap * c_steps) << 5u) + (tc << 3u);
            u32 id0 = (okm & 4u) ? ids[id0_off + tap] : in_pixels, id1 = (okm & 8u) ? ids[id1_off + tap] : in_pixels;
            float4 a0 = make_float4(0, 0, 0, 0), c0 = a0, a1 = a0, c1 = a0;
            ld8(batch0, b0, id0, coff, a0, c0); ld8(batch1, b1, id1, coff, a1, c1);
            st_sx(p, a0, c0, a1, c1);
#endif
        } else { matmul::cp_commit(); }
    }
    auto step_s = [&](u32 st, u32 ns, u32 s) {
        u32 nxt = s + 2u; bool hn = nxt < steps;
        matmul::cp_wait1(); prim::block_sync();
        if (hn) issue(ns, nxt); else matmul::cp_commit();
#if !defined(NEAR_X_HALF)
        float4 a0 = make_float4(0, 0, 0, 0), c0 = a0, a1 = a0, c1 = a0;
        if (hn) {
            u32 tap = nxt / c_steps, coff = ((nxt - tap * c_steps) << 5u) + (tc << 3u);
            u32 id0 = (okm & 4u) ? ids[id0_off + tap] : in_pixels, id1 = (okm & 8u) ? ids[id1_off + tap] : in_pixels;
            ld8(batch0, b0, id0, coff, a0, c0); ld8(batch1, b1, id1, coff, a1, c1);
        }
        matmul::mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
        if (hn) st_sx(ns, a0, c0, a1, c1);
#else
        matmul::mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
    };
    u32 s = 0u;
#pragma unroll 1
    for (; s + 2u < steps; s += 3u) { step_s(0u, 2u, s); step_s(1u, 0u, s + 1u); step_s(2u, 1u, s + 2u); }
    if (s < steps) { step_s(0u, 2u, s); s++; }
    if (s < steps) step_s(1u, 0u, s);
    matmul::cp_wait0();
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if ((wm >> 1u) == pass) matmul::stage_out<4u, 132u>(sm.out, acc, (wm & 1u) << 5u, n_base, lane);
        prim::block_sync();
        matmul::drain_out<5u, 132u, false, MM_NEAR_STORE_CS != 0>(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, 0u, tid);
    }
}

// 2-stage 64x64 Tensor-Core near conv for arbitrary cin.
extern "C" __global__ __launch_bounds__(MM_NEAR_THREADS, MM_NEAR_BLK) void tessera_mm_near_64x64(
    const mma::x_t* x, const u16* w, const u32* ids,
#if defined(HAS_PRE)
    const mma::x_t* pre,
#endif
    const mma::o_t* other, const u8* bias_p, mma::y_t* out, u32 m, u32 n, u32 k, u32 pixels,
    u32 in_pixels, u32 cin, u32 taps,
#if defined(HAS_PRE)
    u32 pre_pixels,
#endif
    u32 mode) {
    __shared__ near64_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 nb = (n + 63u) >> 6u, mb = (m + 63u) >> 6u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by, u32(MM_NEAR_SWIZZLE));
    u32 n0 = bx << 6u, r0 = by << 6u;
    u32 m_base = (warp >> 2u) << 5u, n_base = (warp & 3u) << 4u;
    u32 steps = (k + 31u) >> 5u, tr = tid >> 2u, tc = tid & 3u, tsw = matmul::swiz<16u>(tr, tc);
    bool ok_n = n0 + tr < n, ok_m = r0 + tr < m;
    u32 row = r0 + tr, p = row % pixels, batch = row / pixels;
#if defined(HAS_PRE)
    u32 body = in_pixels - pre_pixels, bb = batch * body;
#else
    u32 bb = batch * in_pixels;
#endif
    u32 id_off = p * taps;
    auto x_ptr = [&](u32 id, u32 coff) -> const mma::x_t* {
#if defined(HAS_PRE)
        return (id < pre_pixels) ? (pre + u64(batch * pre_pixels + id) * cin + coff)
                                 : (x + u64(bb + (id - pre_pixels)) * cin + coff);
#else
        return x + u64(bb + id) * cin + coff;
#endif
    };
    float acc[1][4][4] = {};
#if defined(K_UNALIGNED)
    bool cin8 = (cin & 7u) == 0u;
    bool cin3 = (cin == 3u && k < 16384u);
    bool k8 = (k & 7u) == 0u;
    for (u32 s = 0u; s < steps; s++) {
        u32 kk0 = (s << 5u) + (tc << 3u);
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (ok_n && kk0 < k) {
            const u16* wp = w + u64(n0 + tr) * k + kk0;
            if (k8) {
                wv = near_w_u4(matmul::ld_nc4(wp));
            } else {
                u16 h[8] = {};
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) h[j] = (kk0 + j < k) ? wp[j] : 0u;
                wv = near_pack_h8(h);
            }
        }
        *reinterpret_cast<uint4*>(&sm.k.sw[0][tr][tsw]) = wv;

        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (ok_m && kk0 < k) {
            if (cin8) {
                u32 tap = kk0 / cin, coff = kk0 - tap * cin;
                u32 id = ids[id_off + tap];
                if (id < in_pixels) {
                    const mma::x_t* xp = x_ptr(id, coff);
#if defined(NEAR_X_HALF)
                    uint4 raw = *reinterpret_cast<const uint4*>(xp);
                    xv = near_w_u4(raw);
#else
                    float4 a = *reinterpret_cast<const float4*>(xp);
                    float4 c = *reinterpret_cast<const float4*>(xp + 4u);
                    xv = matmul::pk8_f32(a, c);
#endif
                }
            } else {
#if defined(NEAR_X_HALF)
                u16 h[8] = {};
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    u32 kk = kk0 + j;
                    if (kk < k) {
                        u32 tap = cin3 ? ((kk * 0x5556u) >> 16u) : (kk / cin);
                        u32 c = kk - tap * cin;
                        u32 id = ids[id_off + tap];
                        if (id < in_pixels) h[j] = *x_ptr(id, c);
                    }
                }
                xv = near_pack_h8(h);
#else
                float f[8] = {};
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    u32 kk = kk0 + j;
                    if (kk < k) {
                        u32 tap = cin3 ? ((kk * 0x5556u) >> 16u) : (kk / cin);
                        u32 c = kk - tap * cin;
                        u32 id = ids[id_off + tap];
                        if (id < in_pixels) f[j] = *x_ptr(id, c);
                    }
                }
                xv = matmul::pk8_f32(make_float4(f[0], f[1], f[2], f[3]),
                                     make_float4(f[4], f[5], f[6], f[7]));
#endif
            }
        }
        *reinterpret_cast<uint4*>(&sm.k.sx[0][tr][tsw]) = xv;
        prim::block_sync();
        matmul::mma_stage<2u, 1u, 16u>(sm.k.sx[0], sm.k.sw[0], m_base, n_base, lane, acc);
        if (s + 1u < steps) prim::block_sync();
    }
#else
    u32 c_steps = cin >> 5u;
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u);
    u64 wp = matmul::evict_pol();
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u; bool kok = off + (tc << 3u) < k;
        near_cp16_w(&sm.k.sw[st][tr][tsw], wp0 + off, ok_n && kok, wp);
#if defined(NEAR_X_HALF)
        u32 tap = si / c_steps, coff = ((si - tap * c_steps) << 5u) + (tc << 3u);
        u32 id = ok_m ? ids[id_off + tap] : in_pixels;
        near_cp16_x(&sm.k.sx[st][tr][tsw], (id < in_pixels) ? x_ptr(id, coff) : x, id < in_pixels);
#endif
        matmul::cp_commit();
    };
#if !defined(NEAR_X_HALF)
    auto ld_x = [&](u32 si, float4& a, float4& c) {
        u32 tap = si / c_steps, coff = ((si - tap * c_steps) << 5u) + (tc << 3u);
        u32 id = ok_m ? ids[id_off + tap] : in_pixels;
        if (id < in_pixels) {
            const float* xp = x_ptr(id, coff);
            a = *reinterpret_cast<const float4*>(xp);
            c = *reinterpret_cast<const float4*>(xp + 4u);
        }
    };
#endif
    if (steps > 0u) {
        issue(0u, 0u);
#if !defined(NEAR_X_HALF)
        float4 a = make_float4(0, 0, 0, 0), c = a;
        ld_x(0u, a, c);
        *reinterpret_cast<uint4*>(&sm.k.sx[0][tr][tsw]) = matmul::pk8_f32(a, c);
#endif
    }
    for (u32 s = 0u; s < steps; s++) {
        u32 st = s & 1u, ns = st ^ 1u; bool hn = s + 1u < steps;
        if (hn) { issue(ns, s + 1u); matmul::cp_wait1(); } else { matmul::cp_wait0(); }
        prim::block_sync();
#if !defined(NEAR_X_HALF)
        float4 a = make_float4(0, 0, 0, 0), c = a;
        if (hn) ld_x(s + 1u, a, c);
        matmul::mma_stage<2u, 1u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
        if (hn) {
            *reinterpret_cast<uint4*>(&sm.k.sx[ns][tr][tsw]) = matmul::pk8_f32(a, c);
            prim::block_sync();
        }
#else
        matmul::mma_stage<2u, 1u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
        if (hn) prim::block_sync();
#endif
    }
#endif
    prim::block_sync();
    matmul::stage_out<1u, 68u>(sm.out, acc, m_base, n_base, lane);
    prim::block_sync();
    matmul::drain_out<4u, 68u, false, MM_NEAR_STORE_CS != 0>(sm.out, other, bias_p, out, r0, n0, m, n, mode, 0u, tid);
}
#endif
