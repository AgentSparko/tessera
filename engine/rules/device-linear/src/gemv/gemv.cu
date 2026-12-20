#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"
#ifndef TM_WARPS
#define TM_WARPS 8
#endif
#ifndef GEMV_BF16_WARPS
#define GEMV_BF16_WARPS TM_WARPS
#endif
#ifndef GEMV_MXFP8_WARPS
#define GEMV_MXFP8_WARPS TM_WARPS
#endif
#ifndef GEMV_INT4_WARPS
#define GEMV_INT4_WARPS TM_WARPS
#endif
#ifndef GEMV_F32_WARPS
#define GEMV_F32_WARPS TM_WARPS
#endif
#ifndef GEMV_MXFP8_PREFETCH
#define GEMV_MXFP8_PREFETCH 1
#endif
#ifndef GEMV_MXFP8_LOAD
#define GEMV_MXFP8_LOAD 0
#endif
#ifndef GEMV_MXFP8_UNROLL
#define GEMV_MXFP8_UNROLL 4
#endif
#ifndef GEMV_BF16_BLK
#define GEMV_BF16_BLK 2
#endif
#ifndef GEMV_MXFP8_BLK
#define GEMV_MXFP8_BLK 2
#endif
#ifndef GEMV_INT4_BLK
#define GEMV_INT4_BLK 2
#endif
#ifndef GEMV_I4_FORM
#define GEMV_I4_FORM 0
#endif
#ifndef GEMV_F32_BLK
#define GEMV_F32_BLK 2
#endif
#ifndef GEMV_EARLY
#define GEMV_EARLY 0
#endif
#if defined(TESSERA_CUDA)
static __device__ __forceinline__ uint4 fg_mxfp8_ld4(const void* p, u64 pol) {
#if GEMV_MXFP8_LOAD == 1
    (void)pol;
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#elif GEMV_MXFP8_LOAD == 2
    return matmul::ld_evict4(p, pol);
#else
    (void)pol;
    return matmul::ld_nc4(p);
#endif
}
static __device__ __forceinline__ uint2 fg_mxfp8_ld2(const void* p) {
#if GEMV_MXFP8_LOAD == 1
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return matmul::ld_nc2(p);
#endif
}

template <u32 BLK_THREADS>
static __device__ __forceinline__ void fg_stage_chunk(u32* x_h, const mma::x_t* x,
                                                      u32 base, u32 threads = 256u) {
    for (u32 t = threadIdx.x; t < threads; t += BLK_THREADS)
        *reinterpret_cast<float4*>(x_h + (t << 2)) = mma::load_x4(x + base + (t << 2));
    if constexpr (BLK_THREADS > 32u) prim::block_sync();
    else __syncwarp();
}
#if GEMV_BF16_EVICT
#define fg_bf16_ld4(p) matmul::ld_evict4(p, fg_evict_pol())
#else
#define fg_bf16_ld4(p) matmul::ld_nc4(p)
#endif
static __device__ __forceinline__ float fg_dot8_step(float acc, const mma::x_t* x, const u16* wr, u32 i) {
    uint4 h = fg_bf16_ld4(wr + i);
    return fg_dot4_bf16(fg_dot4_bf16(acc, h.x, h.y, mma::load_x4(x + i)), h.z, h.w, mma::load_x4(x + i + 4u));
}
static __device__ __forceinline__ float fg_dot8_bf16(const mma::x_t* x, const u16* wr, u32 k, u32 lane) {
    float acc = 0.0f;
    u32 full = k & ~255u;
    for (u32 i = lane << 3; i < full; i += 256u) acc = fg_dot8_step(acc, x, wr, i);
    if ((k & 128u) != 0u) {
        u32 i = full + (lane << 2);
        uint2 h = matmul::ld_nc2(wr + i);
        acc = fg_dot4_bf16(acc, h.x, h.y, mma::load_x4(x + i));
    }
    return matmul::warp_sum(acc);
}

// Streaming 8-BF16 decode GEMV, one warp per output row.
extern "C" __global__ __launch_bounds__(GEMV_BF16_WARPS * 32, GEMV_BF16_BLK) void tessera_gemv_bf16(
    const mma::x_t* x, const u16* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    TESSERA_PDL(); u32 row = blockIdx.x * GEMV_BF16_WARPS + (threadIdx.x >> 5);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    float s = fg_dot8_bf16(x, w + u64(row) * k, k, lane);
    if (lane == 0u) mma::store_y(out, row, dl_gemv_act(s, mode, a, b, other, row));
}

// Streaming 4-F32 narrow decode GEMV, one block per output row.
extern "C" __global__ __launch_bounds__(GEMV_F32_WARPS * 32, GEMV_F32_BLK) void tessera_gemv_f32_narrow(
    const mma::x_t* x, const float* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    TESSERA_PDL(); __shared__ float part[GEMV_F32_WARPS];
#ifdef RMS_EPS_BITS
    __shared__ float part_ss[GEMV_F32_WARPS];
#endif
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    const float* wr = w + u64(row) * k;
    float acc = 0.0f;
#ifdef RMS_EPS_BITS
    float ss = 0.0f;
#endif
    for (u32 i = tid << 2; i < k; i += (GEMV_F32_WARPS << 7)) {
        uint4 wv = matmul::ld_nc4(wr + i);
        float4 xv = mma::load_x4(x + i);
#ifdef RMS_EPS_BITS
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
#endif
        acc = fmaf(__uint_as_float(wv.x), xv.x,
                   fmaf(__uint_as_float(wv.y), xv.y,
                        fmaf(__uint_as_float(wv.z), xv.z,
                             fmaf(__uint_as_float(wv.w), xv.w, acc))));
    }
    float ws = matmul::warp_sum(acc);
    if ((tid & 31u) == 0u) part[tid >> 5] = ws;
#ifdef RMS_EPS_BITS
    float wss = matmul::warp_sum(ss);
    if ((tid & 31u) == 0u) part_ss[tid >> 5] = wss;
#endif
    prim::block_sync();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < GEMV_F32_WARPS; wi++) s += part[wi];
#ifdef RMS_EPS_BITS
        float ss_sum = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < GEMV_F32_WARPS; wi++) ss_sum += part_ss[wi];
        float eps = __uint_as_float(u32(RMS_EPS_BITS));
        s *= rsqrtf(ss_sum / float(k) + eps);
#endif
        mma::store_y(out, row, dl_gemv_act(s, mode, a, b, other, row));
    }
}

// Streaming 8-BF16 narrow decode GEMV, one block per output row.
extern "C" __global__ __launch_bounds__(GEMV_BF16_WARPS * 32, GEMV_BF16_BLK) void tessera_gemv_bf16_narrow(
    const mma::x_t* x, const u16* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    TESSERA_PDL(); __shared__ float part[GEMV_BF16_WARPS];
#ifdef RMS_EPS_BITS
    __shared__ float part_ss[GEMV_BF16_WARPS];
#endif
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    const u16* wr = w + u64(row) * k;
    float acc = 0.0f;
#ifdef RMS_EPS_BITS
    float ss = 0.0f;
    for (u32 i = tid << 3; i < k; i += (GEMV_BF16_WARPS << 8)) {
        uint4 h = fg_bf16_ld4(wr + i);
        float4 x0 = mma::load_x4(x + i), x1 = mma::load_x4(x + i + 4u);
        ss = fg_ss4(fg_ss4(ss, x0), x1);
        acc = fg_dot4_bf16(fg_dot4_bf16(acc, h.x, h.y, x0), h.z, h.w, x1);
    }
#else
    for (u32 i = tid << 3; i < k; i += (GEMV_BF16_WARPS << 8)) acc = fg_dot8_step(acc, x, wr, i);
#endif
    float ws = matmul::warp_sum(acc);
    if ((tid & 31u) == 0u) part[tid >> 5] = ws;
#ifdef RMS_EPS_BITS
    float wss = matmul::warp_sum(ss);
    if ((tid & 31u) == 0u) part_ss[tid >> 5] = wss;
#endif
    prim::block_sync();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < GEMV_BF16_WARPS; wi++) s += part[wi];
#ifdef RMS_EPS_BITS
        float ss_sum = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < GEMV_BF16_WARPS; wi++) ss_sum += part_ss[wi];
        s *= rsqrtf(ss_sum / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
#endif
        mma::store_y(out, row, dl_gemv_act(s, mode, a, b, other, row));
    }
}
// E8M0 scale byte `eb` as a float.
static __device__ __forceinline__ float fg_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23)));
}

// Four codes `qw` under scale `sc`, against `xv`.
static __device__ __forceinline__ float fg_mxfp8_dot4(float acc, float sc, u32 qw, float4 xv) {
    u32 h0 = mma::w8x2_to_f16x2(static_cast<u16>(qw));
    u32 h1 = mma::w8x2_to_f16x2(static_cast<u16>(qw >> 16));
    float d = fmaf(mma::f16_to_f32(h0 & 0xFFFFu), xv.x,
                   fmaf(mma::f16_to_f32(h0 >> 16), xv.y,
                        fmaf(mma::f16_to_f32(h1 & 0xFFFFu), xv.z,
                             mma::f16_to_f32(h1 >> 16) * xv.w)));
    return fmaf(sc, d, acc);
}

static __device__ __forceinline__ float fg_mxfp8_dot(float acc, const u32* sm_u32, const u8* sm_u8,
                                                     float4 xv, u32 step, u32 lane) {
    u32 b_off = ((step << 2) + (lane >> 3)) * 33u;
    float sc = fg_e8m0(sm_u8[b_off]);
    u32 qw = matmul::unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2));
    return fg_mxfp8_dot4(acc, sc, qw, xv);
}

template <u32 STEPS, u32 UNROLL = STEPS>
static __device__ __forceinline__ float fg_mxfp8_accum(float acc, const u32* sm_u32, const u8* sm_u8,
                                                       const u32* x_h, u32 lane) {
    const float* x_f = reinterpret_cast<const float*>(x_h);
#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        float4 xv = *reinterpret_cast<const float4*>(x_f + (step << 7) + (lane << 2));
        acc = fg_mxfp8_dot(acc, sm_u32, sm_u8, xv, step, lane);
    }
    return acc;
}
static __device__ __forceinline__ float fg_int4_dot4(float acc, u32 q, float sc, float4 xv) {
    float w0 = float(int(q & 0xFu) - 8) * sc, w1 = float(int((q >> 4) & 0xFu) - 8) * sc;
    float w2 = float(int((q >> 8) & 0xFu) - 8) * sc, w3 = float(int((q >> 12) & 0xFu) - 8) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}
static __device__ __forceinline__ float fg_i4_dot_row(float acc, const u8* bp, u32 sub, float4 xv) {
#if GEMV_I4_FORM == 0
    return fg_int4_dot4(acc, *reinterpret_cast<const u16*>(bp + 2u + (sub << 1)), mma::f16_to_f32(*reinterpret_cast<const u16*>(bp)), xv);
#elif GEMV_I4_FORM == 1 || GEMV_I4_FORM == 2
    u32 hi = sub >> 2u, sh = hi << 2u, qo = (sub & 3u) << 2u;
    float sc = rocmfpx_ue4m3(bp[16u + (GEMV_I4_FORM == 1 ? hi : 0u)]);
    return fmaf(sc, fmaf(float(rocmfp4_code_i(bp[qo] >> sh)), xv.x, fmaf(float(rocmfp4_code_i(bp[qo + 1u] >> sh)), xv.y, fmaf(float(rocmfp4_code_i(bp[qo + 2u] >> sh)), xv.z, float(rocmfp4_code_i(bp[qo + 3u] >> sh)) * xv.w))), acc);
#else
    u32 b = bp[sub];
    return fmaf(rocmfpx_ue4m3(bp[8u + (sub >> 2u)]), fmaf(float(rocmfp2_code_i(b)), xv.x, fmaf(float(rocmfp2_code_i(b >> 2u)), xv.y, fmaf(float(rocmfp2_code_i(b >> 4u)), xv.z, float(rocmfp2_code_i(b >> 6u)) * xv.w))), acc);
#endif
}

template <u32 STEPS>
static __device__ __forceinline__ void fg_int4_accum(float& acc0, float& acc1, const u8* sm_u8,
                                                     const u32* x_h, u32 lane) {
    constexpr u32 BLK_B = (GEMV_I4_FORM == 3) ? 10u : ((GEMV_I4_FORM == 2) ? 17u : 18u), ROW_B = BLK_B * 32u;
    const float* x_f = reinterpret_cast<const float*>(x_h);
    u32 sub = lane & 7u;
#pragma unroll
    for (u32 step = 0u; step < STEPS; step++) {
        float4 xv = *reinterpret_cast<const float4*>(x_f + (step << 7) + (lane << 2));
        u32 b0 = ((step << 2) + (lane >> 3)) * BLK_B;
        acc0 = fg_i4_dot_row(acc0, sm_u8 + b0, sub, xv);
        acc1 = fg_i4_dot_row(acc1, sm_u8 + ROW_B + b0, sub, xv);
    }
}

// Streaming chunk-tiled MXFP8 or 2-row INT4/ROCmFPX decode GEMV.
template <bool INT4, u32 BLK_WARPS>
__device__ __forceinline__ void fg_gemv_blk(const mma::x_t* x, const u8* w,
                                            const float* other, mma::y_t* out, u32 n, u32 k,
                                            u32 mode, float a, float b) {
    constexpr u32 BLK_THREADS = BLK_WARPS * 32u;
    constexpr u32 I4_BLK_B = (GEMV_I4_FORM == 3) ? 10u : ((GEMV_I4_FORM == 2) ? 17u : 18u);
    constexpr u32 I4_CH_B = I4_BLK_B * 32u, I4_ROW_U32 = I4_CH_B >> 2u, I4_MAIN = (GEMV_I4_FORM == 3) ? 20u : 32u;
#if GEMV_I4_FORM != 3
    constexpr u32 I4_TAIL = (GEMV_I4_FORM == 2) ? 2u : 4u;
#endif
    constexpr bool USE_PREFETCH = INT4 || (GEMV_MXFP8_PREFETCH != 0);
    __shared__ __align__(16) u32 x_h[1024];
    __shared__ __align__(16) u32 sm_buf[BLK_WARPS][INT4 ? 296 : 268];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, chunks = k >> 10;
    u32 row0 = (blockIdx.x * BLK_WARPS + warp) << (INT4 ? 1u : 0u);
    bool live = INT4 ? (row0 + 1u < n) : (row0 < n);
    u64 row_bytes = u64(k >> 5) * (INT4 ? u64(I4_BLK_B) : 33ull), row_off = u64(row0) * row_bytes;
    u32 rem = static_cast<u32>(row_off & 15ull);
    bool align16 = rem == 0u;
    const u8 *w0 = w + row_off, *w0_a = align16 ? w0 : (w0 - rem), *w1 = w0 + row_bytes;
    u32 *sm_u32 = sm_buf[warp], *sm_m_u32 = (!INT4 && !align16) ? (sm_u32 + (rem >> 2)) : sm_u32;
    u8 *sm_u8 = reinterpret_cast<u8*>(sm_u32), *sm_m_u8 = reinterpret_cast<u8*>(sm_m_u32);
    u32 tail_lanes = align16 ? 2u : 3u;
    u64 pol = (!INT4 && GEMV_MXFP8_LOAD == 2) ? fg_evict_pol() : 0ull;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint4 cur0, cur1, cur2;
    auto prefetch = [&](u32 ch) {
        if constexpr (!INT4) {
            const u8* p = w0_a + u64(ch) * 1056ull;
            cur0 = fg_mxfp8_ld4(p + (lane << 4), pol); cur1 = fg_mxfp8_ld4(p + 512u + (lane << 4), pol);
            if (lane < tail_lanes) cur2 = fg_mxfp8_ld4(p + 1024u + (lane << 4), pol);
        } else {
            u64 off = u64(ch) * u64(I4_CH_B);
            if (lane < I4_MAIN) { cur0 = matmul::ld_nc4(w0 + off + (lane << 4)); cur1 = matmul::ld_nc4(w1 + off + (lane << 4)); }
#if GEMV_I4_FORM != 3
            if (lane < I4_TAIL) cur2 = matmul::ld_nc4(w0 + off + 512u + (lane << 4));
            else if (lane < 2u * I4_TAIL) cur2 = matmul::ld_nc4(w1 + off + 512u + ((lane - I4_TAIL) << 4));
#endif
        }
    };
    // Constant weights may load before the wait.
    if (USE_PREFETCH && GEMV_EARLY && live && chunks > 0u) prefetch(0u);
    TESSERA_PDL();
    if (USE_PREFETCH && !GEMV_EARLY && live && chunks > 0u) prefetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        fg_stage_chunk<BLK_THREADS>(x_h, x, ch << 10);
        if (live) {
            if constexpr (!INT4) {
                if constexpr (USE_PREFETCH) {
                    *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
                    *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
                    if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2)) = cur2;
                } else {
                    const u8* p = w0_a + u64(ch) * 1056ull;
                    *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = fg_mxfp8_ld4(p + (lane << 4), pol);
                    *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = fg_mxfp8_ld4(p + 512u + (lane << 4), pol);
                    if (lane < tail_lanes) {
                        *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2)) = fg_mxfp8_ld4(p + 1024u + (lane << 4), pol);
                    }
                }
            } else {
                if (lane < I4_MAIN) {
                    *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
                    *reinterpret_cast<uint4*>(sm_u32 + I4_ROW_U32 + (lane << 2)) = cur1;
                }
#if GEMV_I4_FORM != 3
                if (lane < I4_TAIL) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur2;
                else if (lane < 2u * I4_TAIL) *reinterpret_cast<uint4*>(sm_u32 + I4_ROW_U32 + 128u + ((lane - I4_TAIL) << 2)) = cur2;
#endif
            }
            __syncwarp();
            if constexpr (USE_PREFETCH) { if (ch + 1u < chunks) prefetch(ch + 1u); }
            if constexpr (!INT4) acc0 = fg_mxfp8_accum<8u, GEMV_MXFP8_UNROLL>(acc0, sm_m_u32, sm_m_u8, x_h, lane);
            else fg_int4_accum<8u>(acc0, acc1, sm_u8, x_h, lane);
        }
        if constexpr (BLK_THREADS > 32u) prim::block_sync();
    }
    if constexpr (!INT4) {
        if ((k & 512u) != 0u) {
            fg_stage_chunk<BLK_THREADS>(x_h, x, chunks << 10, 128u);
            if (live) {
                const u8* p = w0_a + u64(chunks) * 1056ull;
                *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = fg_mxfp8_ld4(p + (lane << 4), pol);
                if (lane < (align16 ? 1u : 2u)) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = fg_mxfp8_ld4(p + 512u + (lane << 4), pol);
                __syncwarp();
                acc0 = fg_mxfp8_accum<4u>(acc0, sm_m_u32, sm_m_u8, x_h, lane);
            }
            if ((k & 384u) != 0u && BLK_THREADS > 32u) prim::block_sync();
        }
        if ((k & 256u) != 0u) {
            fg_stage_chunk<BLK_THREADS>(x_h, x, (chunks << 10) + (k & 512u), 64u);
            if (live) {
                const u8* p = w0_a + u64(chunks) * 1056ull + ((k & 512u) ? 528ull : 0ull);
                if (align16) {
                    if (lane < 16u) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = fg_mxfp8_ld4(p + (lane << 4), pol);
                    if (lane == 0u) *reinterpret_cast<uint2*>(sm_u32 + 64u) = fg_mxfp8_ld2(p + 256u);
                } else {
                    u32 n_v4 = (rem + 279u) >> 4;
                    if (lane < n_v4) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = fg_mxfp8_ld4(p + (lane << 4), pol);
                }
                __syncwarp();
                acc0 = fg_mxfp8_accum<2u>(acc0, sm_m_u32, sm_m_u8, x_h, lane);
            }
            if ((k & 128u) != 0u && BLK_THREADS > 32u) prim::block_sync();
        }
        if ((k & 128u) != 0u) {
            fg_stage_chunk<BLK_THREADS>(x_h, x, (chunks << 10) + (k & 768u), 32u);
            if (live) {
                const u32* p32 = reinterpret_cast<const u32*>(
                    w0 + u64(chunks) * 1056ull + ((k & 512u) ? 528ull : 0ull) + ((k & 256u) ? 264ull : 0ull));
                sm_u32[lane] = __ldg(p32 + lane);
                if (lane == 0u) sm_u32[32u] = __ldg(p32 + 32u);
                __syncwarp();
                acc0 = fg_mxfp8_accum<1u>(acc0, sm_u32, sm_u8, x_h, lane);
            }
        }
    } else {
        constexpr u32 V4_512 = (GEMV_I4_FORM == 3) ? 10u : 16u, V4_256 = (GEMV_I4_FORM == 3) ? 5u : 9u, T_512 = (GEMV_I4_FORM == 2) ? 1u : 2u;
        if ((k & 512u) != 0u) {
            fg_stage_chunk<BLK_THREADS>(x_h, x, chunks << 10, 128u);
            if (live) {
                u64 off = u64(chunks) * u64(I4_CH_B);
                if (lane < V4_512) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = matmul::ld_nc4(w0 + off + (lane << 4));
                else if (lane >= 16u && lane < 16u + V4_512) *reinterpret_cast<uint4*>(sm_u32 + I4_ROW_U32 + ((lane - 16u) << 2)) = matmul::ld_nc4(w1 + off + ((lane - 16u) << 4));
                if constexpr (GEMV_I4_FORM != 3) {
                    if (lane < T_512) *reinterpret_cast<uint4*>(sm_u32 + 64u + (lane << 2)) = matmul::ld_nc4(w0 + off + 256u + (lane << 4));
                    else if (lane < 2u * T_512) *reinterpret_cast<uint4*>(sm_u32 + I4_ROW_U32 + 64u + ((lane - T_512) << 2)) = matmul::ld_nc4(w1 + off + 256u + ((lane - T_512) << 4));
                }
                __syncwarp();
                fg_int4_accum<4u>(acc0, acc1, sm_u8, x_h, lane);
            }
            if ((k & 256u) != 0u && BLK_THREADS > 32u) prim::block_sync();
        }
        if ((k & 256u) != 0u) {
            fg_stage_chunk<BLK_THREADS>(x_h, x, (chunks << 10) + (k & 512u), 64u);
            if (live) {
                u64 off = u64(chunks) * u64(I4_CH_B) + ((k & 512u) ? u64(I4_CH_B >> 1u) : 0ull);
                if (lane < V4_256) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = matmul::ld_nc4(w0 + off + (lane << 4));
                else if (lane >= 16u && lane < 16u + V4_256) *reinterpret_cast<uint4*>(sm_u32 + I4_ROW_U32 + ((lane - 16u) << 2)) = matmul::ld_nc4(w1 + off + ((lane - 16u) << 4));
                __syncwarp();
                fg_int4_accum<2u>(acc0, acc1, sm_u8, x_h, lane);
            }
        }
    }
    if (live) {
        float s0 = matmul::warp_sum(acc0), s1 = INT4 ? matmul::warp_sum(acc1) : 0.0f;
        if (lane == 0u) {
            mma::store_y(out, row0, dl_gemv_act(s0, mode, a, b, other, row0));
            if constexpr (INT4) mma::store_y(out, row0 + 1u, dl_gemv_act(s1, mode, a, b, other, row0 + 1u));
        }
    }
}
#if defined(GEMV_PLANAR)
static __device__ __forceinline__ u32 fg_mxfp8p_ld1(const void* p, u64 pol) {
    u32 v;
#if GEMV_MXFP8_LOAD == 1
    (void)pol;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#elif GEMV_MXFP8_LOAD == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
#else
    (void)pol;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}
static __device__ __forceinline__ float4 fg_planar_x4(const mma::x_t* x, u64 col) {
#if defined(X_BF16)
    uint2 h = __ldg(reinterpret_cast<const uint2*>(x + col));
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
#else
    return __ldg(reinterpret_cast<const float4*>(x + col));
#endif
}
// Pre-scale four planar codes before FMA.
static __device__ __forceinline__ float fg_mxfp8p_dot4(float acc, float sc, u32 qw, float4 xv) {
    u32 h0 = mma::w8x2_to_f16x2(static_cast<u16>(qw));
    u32 h1 = mma::w8x2_to_f16x2(static_cast<u16>(qw >> 16));
    float w0 = mma::f16_to_f32(h0 & 0xFFFFu) * sc;
    float w1 = mma::f16_to_f32(h0 >> 16) * sc;
    float w2 = mma::f16_to_f32(h1 & 0xFFFFu) * sc;
    float w3 = mma::f16_to_f32(h1 >> 16) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}
// 16 elements/lane under one shared scale, direct L1 activation loads.
static __device__ __forceinline__ float fg_mxfp8p_accum16(float acc, float sc, uint4 q,
                                                          const mma::x_t* x, u64 col) {
#if defined(X_BF16)
    uint4 h0 = __ldg(reinterpret_cast<const uint4*>(x + col));
    uint4 h1 = __ldg(reinterpret_cast<const uint4*>(x + col + 8u));
    float4 xv[4] = {
        make_float4(__uint_as_float(h0.x << 16u), __uint_as_float(h0.x & 0xFFFF0000u),
                    __uint_as_float(h0.y << 16u), __uint_as_float(h0.y & 0xFFFF0000u)),
        make_float4(__uint_as_float(h0.z << 16u), __uint_as_float(h0.z & 0xFFFF0000u),
                    __uint_as_float(h0.w << 16u), __uint_as_float(h0.w & 0xFFFF0000u)),
        make_float4(__uint_as_float(h1.x << 16u), __uint_as_float(h1.x & 0xFFFF0000u),
                    __uint_as_float(h1.y << 16u), __uint_as_float(h1.y & 0xFFFF0000u)),
        make_float4(__uint_as_float(h1.z << 16u), __uint_as_float(h1.z & 0xFFFF0000u),
                    __uint_as_float(h1.w << 16u), __uint_as_float(h1.w & 0xFFFF0000u)),
    };
#else
    float4 xv[4] = {
        __ldg(reinterpret_cast<const float4*>(x + col)),
        __ldg(reinterpret_cast<const float4*>(x + col + 4u)),
        __ldg(reinterpret_cast<const float4*>(x + col + 8u)),
        __ldg(reinterpret_cast<const float4*>(x + col + 12u)),
    };
#endif
    u32 qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll GEMV_MXFP8_UNROLL
    for (u32 i = 0u; i < 4u; i++) acc = fg_mxfp8p_dot4(acc, sc, qw[i], xv[i]);
    return acc;
}

// MXFP8P rows: codes, then scales after every code.
template <u32 BLK_WARPS>
__device__ __forceinline__ void fg_gemv_planar(const mma::x_t* x, const u8* w,
                                               const float* other, mma::y_t* out, u32 n, u32 k,
                                               u32 mode, float a, float b) {
    constexpr bool USE_PREFETCH = (GEMV_MXFP8_PREFETCH != 0);
    u64 row64 = u64(blockIdx.x) * u64(BLK_WARPS) + u64(threadIdx.x >> 5);
    bool live = row64 < u64(n);
    u32 lane = threadIdx.x & 31u, row = live ? u32(row64) : 0u;
    u32 chunks = k >> 9;
    const u8* cp4 = w + 128u + u64(row) * u64(k) + u64(lane << 4);
    const u8* scales_base =
        w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w)) + u64(row) * u64(k >> 5);
    const u8* sp4 = scales_base + u64(lane >> 1);
    u64 pol = (GEMV_MXFP8_LOAD == 2) ? fg_evict_pol() : 0ull;
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
    u32 e0 = 0u;
    auto load = [&](u32 ch) {
        q0 = fg_mxfp8_ld4(cp4 + (u64(ch) << 9), pol);
        e0 = __ldg(sp4 + (u64(ch) << 4));
    };
    float acc = 0.0f;
    if (USE_PREFETCH && GEMV_EARLY && live && chunks > 0u) load(0u);
    TESSERA_PDL();
    if (USE_PREFETCH && !GEMV_EARLY && live && chunks > 0u) load(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        if (live) {
            uint4 cq = q0;
            u32 ce = e0;
            if constexpr (USE_PREFETCH) {
                if (ch + 1u < chunks) load(ch + 1u);
            } else {
                load(ch);
                cq = q0;
                ce = e0;
            }
            u64 col = (u64(ch) << 9) + u64(lane << 4);
            acc = fg_mxfp8p_accum16(acc, fg_e8m0(ce), cq, x, col);
        }
    }
    if ((k & 511u) != 0u && live) {
        u32 steps = (k & 511u) >> 7;
        u64 base = u64(chunks) << 9;
        const u8* cp = w + 128u + u64(row) * u64(k) + base + u64(lane << 2);
        const u8* sp = scales_base + (u64(chunks) << 4) + u64(lane >> 3);
        for (u32 s = 0u; s < steps; s++) {
            u32 qw = fg_mxfp8p_ld1(cp + (s << 7), pol);
            u32 eb = __ldg(sp + (s << 2));
            float4 xv = fg_planar_x4(x, base + (s << 7) + (lane << 2));
            acc = fg_mxfp8p_dot4(acc, fg_e8m0(eb), qw, xv);
        }
    }
    if (live) {
        float s0 = matmul::warp_sum(acc);
        if (lane == 0u) mma::store_y(out, row, dl_gemv_act(s0, mode, a, b, other, row));
    }
}
#endif

#define GEMV_CAT2(a, b) a##b
#define GEMV_CAT(a, b) GEMV_CAT2(a, b)
#if defined(X_BF16) && defined(Y_BF16)
#define GEMV_IO_TAG _bf16_bf16
#elif defined(X_BF16)
#define GEMV_IO_TAG _bf16_f32
#elif defined(Y_BF16)
#define GEMV_IO_TAG _f32_bf16
#else
#define GEMV_IO_TAG _f32_f32
#endif
#if defined(GEMV_PLANAR)
#define GEMV_MXFP8_BASE tessera_gemv_mxfp8p
#define GEMV_MXFP8_WBASE tessera_gemv_mxfp8p_w
#else
#define GEMV_MXFP8_BASE tessera_gemv_mxfp8
#define GEMV_MXFP8_WBASE tessera_gemv_mxfp8_w
#endif
#if GEMV_MXFP8_WARPS == 8
#define GEMV_MXFP8_ENTRY GEMV_MXFP8_BASE
#else
#define GEMV_MXFP8_ENTRY GEMV_CAT(GEMV_CAT(GEMV_MXFP8_WBASE, GEMV_MXFP8_WARPS), GEMV_IO_TAG)
#endif
#if defined(GEMV_INT4_K256)
#define GEMV_INT4_ENTRY GEMV_CAT(GEMV_CAT(tessera_gemv_int4_k256_w, GEMV_INT4_WARPS), GEMV_IO_TAG)
#elif GEMV_INT4_WARPS == 8
#define GEMV_INT4_ENTRY tessera_gemv_int4
#else
#define GEMV_INT4_ENTRY GEMV_CAT(GEMV_CAT(tessera_gemv_int4_w, GEMV_INT4_WARPS), GEMV_IO_TAG)
#endif

extern "C" __global__ __launch_bounds__(GEMV_MXFP8_WARPS * 32, GEMV_MXFP8_BLK) void GEMV_MXFP8_ENTRY(
    const mma::x_t* x, const u8* w, const float* other, mma::y_t* out, u32 n, u32 k, u32 mode, float a, float b) {
#if defined(GEMV_PLANAR)
    fg_gemv_planar<GEMV_MXFP8_WARPS>(x, w, other, out, n, k, mode, a, b);
#else
    fg_gemv_blk<false, GEMV_MXFP8_WARPS>(x, w, other, out, n, k, mode, a, b);
#endif
}
extern "C" __global__ __launch_bounds__(GEMV_INT4_WARPS * 32, GEMV_INT4_BLK) void GEMV_INT4_ENTRY(
    const mma::x_t* x, const u8* w, const float* other, mma::y_t* out, u32 n, u32 k, u32 mode, float a, float b) {
    fg_gemv_blk<true, GEMV_INT4_WARPS>(x, w, other, out, n, k, mode, a, b);
}
#endif
