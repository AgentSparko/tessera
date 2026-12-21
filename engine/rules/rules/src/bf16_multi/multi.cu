// Multi-output CUDA/HIP BF16 decode GEMV sharing one activation row.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

using namespace tessera;

#ifndef BM_WARPS
#define BM_WARPS 8
#endif
#ifndef BM_NARROW_WARPS
#define BM_NARROW_WARPS 4
#endif
#ifndef BM_BLK
#define BM_BLK 2
#endif
#ifndef BM_ROWS
#define BM_ROWS 1u
#endif
#ifndef BM_UNROLL2
#define BM_UNROLL2 0
#endif
#ifndef BM_NARROW_COLS
#define BM_NARROW_COLS 1
#endif
#if defined(TESSERA_HIP) && defined(BM_WAVES)
#define BM_BOUNDS(TH) __launch_bounds__((TH)) __attribute__((amdgpu_waves_per_eu(BM_WAVES, 16)))
#elif defined(TESSERA_HIP)
#define BM_BOUNDS(TH) __launch_bounds__((TH))
#else
#define BM_BOUNDS(TH) __launch_bounds__((TH), BM_BLK)
#endif

constexpr u32 BM_NARROW_STEP = BM_NARROW_WARPS << 8u;
constexpr u32 BM_COOP_THREADS = 256u;

namespace {

TESSERA_FN uint4 bm_ld_nc4(const void* p) {
#if defined(TESSERA_CUDA)
    u32 d[4];
    mma::ld_nc_v4(reinterpret_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

TESSERA_FN float bm_warp_sum(float v) {
#if defined(TESSERA_CUDA)
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    return v + __shfl_down_sync(0xffffffffu, v, 1);
#else
    return prim::wave_sum_f32(v);
#endif
}

TESSERA_FN float bm_dot4(float acc, u32 h0, u32 h1, float4 xv) {
    return fmaf(__uint_as_float(h0 << 16u), xv.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), xv.y,
                     fmaf(__uint_as_float(h1 << 16u), xv.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), xv.w, acc))));
}

template <bool X_BF16>
TESSERA_FN float4 bm_load_x4(const void* xp, u64 off) {
    if constexpr (X_BF16) {
#if defined(TESSERA_CUDA)
        uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(xp) + off));
#else
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(xp) + off);
#endif
        return make_float4(
            __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    } else {
#if defined(TESSERA_CUDA)
        return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(xp) + off));
#else
        return *reinterpret_cast<const float4*>(static_cast<const float*>(xp) + off);
#endif
    }
}

template <bool X_BF16>
TESSERA_FN float bm_dot8_step(float acc, const void* xp, const u16* wr, u32 i) {
    uint4 h = bm_ld_nc4(wr + i);
    acc = bm_dot4(acc, h.x, h.y, bm_load_x4<X_BF16>(xp, i));
    return bm_dot4(acc, h.z, h.w, bm_load_x4<X_BF16>(xp, i + 4u));
}

template <bool X_BF16>
TESSERA_FN float bm_dot8_pair(float acc, const void* xp, const u16* wr, u32 i0, u32 i1) {
    uint4 h0 = bm_ld_nc4(wr + i0);
    uint4 h1 = bm_ld_nc4(wr + i1);
    acc = bm_dot4(acc, h0.x, h0.y, bm_load_x4<X_BF16>(xp, i0));
    acc = bm_dot4(acc, h0.z, h0.w, bm_load_x4<X_BF16>(xp, i0 + 4u));
    acc = bm_dot4(acc, h1.x, h1.y, bm_load_x4<X_BF16>(xp, i1));
    return bm_dot4(acc, h1.z, h1.w, bm_load_x4<X_BF16>(xp, i1 + 4u));
}

TESSERA_FN float bm_act(float s, u32 mode, float a, float b) {
    u32 op = mode & 3u;
    if (op == 0u) return s;
    if ((mode & 4u) != 0u) s = prim::round_bf16(s);
    float x = s * a;
    if ((mode & 8u) != 0u) x = prim::round_bf16(x);
    if (op == 1u) return x / (1.0f + expf(-x));
    if (op == 2u) {
        if ((mode & 16u) != 0u) return b * prim::round_bf16(1.0f / (1.0f + expf(-x)));
        return b / (1.0f + expf(-x));
    }
    return s;
}

TESSERA_FN void bm_store(void* yp, u64 idx, float v, bool y_bf16) {
    if (y_bf16) {
#if defined(TESSERA_CUDA)
        static_cast<u16*>(yp)[idx] = mma::f32_to_bf16(v);
#else
        static_cast<u16*>(yp)[idx] = prim::to_bf16(v);
#endif
    } else {
        static_cast<float*>(yp)[idx] = v;
    }
}

struct BmSlot {
    const u16* w;
    void* y;
    u32 local;
    u32 n;
    u32 mode;
    float a;
    float b;
    bool y_bf16;
};

template <bool X_BF16>
TESSERA_FN void bm_accum_rows(float (&acc)[BM_ROWS], const void* xp, uint4 h, u32 i, u32 k) {
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        u64 xoff = u64(r) * u64(k) + i;
        acc[r] = bm_dot4(acc[r], h.x, h.y, bm_load_x4<X_BF16>(xp, xoff));
        acc[r] = bm_dot4(acc[r], h.z, h.w, bm_load_x4<X_BF16>(xp, xoff + 4u));
    }
}

template <bool X_BF16>
TESSERA_FN void bm_run_wide(const void* xp, BmSlot s, u32 k) {
    u32 lane = threadIdx.x & 31u;
    const u16* wr = s.w + u64(s.local) * u64(k);
    if constexpr (BM_ROWS == 1u) {
        float acc = 0.0f;
        u32 i = lane << 3u;
        for (; i + 256u < k; i += 512u) {
            acc = bm_dot8_pair<X_BF16>(acc, xp, wr, i, i + 256u);
        }
        if (i < k) {
            acc = bm_dot8_step<X_BF16>(acc, xp, wr, i);
        }
        float v = bm_warp_sum(acc);
        if (lane == 0u) {
            bm_store(s.y, s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
        }
    } else {
        float acc[BM_ROWS];
#pragma unroll
        for (u32 r = 0u; r < BM_ROWS; r++) acc[r] = 0.0f;
        u32 i = lane << 3u;
#if BM_UNROLL2
        for (; i + 256u < k; i += 512u) {
            uint4 h0 = bm_ld_nc4(wr + i);
            uint4 h1 = bm_ld_nc4(wr + i + 256u);
            bm_accum_rows<X_BF16>(acc, xp, h0, i, k);
            bm_accum_rows<X_BF16>(acc, xp, h1, i + 256u, k);
        }
#endif
        for (; i < k; i += 256u) {
            bm_accum_rows<X_BF16>(acc, xp, bm_ld_nc4(wr + i), i, k);
        }
#pragma unroll
        for (u32 r = 0u; r < BM_ROWS; r++) {
            float v = bm_warp_sum(acc[r]);
            if (lane == 0u) {
                bm_store(s.y, u64(r) * u64(s.n) + s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
            }
        }
    }
}

TESSERA_FN void bm_stage_warps(float* part, u32 warp, u32 lane, const float (&acc)[BM_ROWS]) {
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        float ws = bm_warp_sum(acc[r]);
        if (lane == 0u) part[warp * BM_ROWS + r] = ws;
    }
}

TESSERA_FN void bm_reduce_store(const float* part, u32 r, BmSlot s) {
    float v = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < BM_NARROW_WARPS; wi++) v += part[wi * BM_ROWS + r];
    bm_store(s.y, u64(r) * u64(s.n) + s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
}

template <bool X_BF16>
TESSERA_FN void bm_run_narrow(const void* xp, BmSlot s, u32 k) {
    __shared__ float part[BM_NARROW_WARPS * BM_ROWS];
    u32 tid = threadIdx.x;
    const u16* wr = s.w + u64(s.local) * u64(k);
    if constexpr (BM_ROWS == 1u) {
        float s0 = 0.0f, s1 = 0.0f;
        u32 i = tid << 3u;
        for (; i + BM_NARROW_STEP < k; i += BM_NARROW_STEP << 1u) {
            uint4 h0 = bm_ld_nc4(wr + i);
            uint4 h1 = bm_ld_nc4(wr + i + BM_NARROW_STEP);
            s0 = bm_dot4(s0, h0.x, h0.y, bm_load_x4<X_BF16>(xp, i));
            s0 = bm_dot4(s0, h0.z, h0.w, bm_load_x4<X_BF16>(xp, i + 4u));
            s1 = bm_dot4(s1, h1.x, h1.y, bm_load_x4<X_BF16>(xp, i + BM_NARROW_STEP));
            s1 = bm_dot4(s1, h1.z, h1.w, bm_load_x4<X_BF16>(xp, i + BM_NARROW_STEP + 4u));
        }
        if (i < k) {
            s0 = bm_dot8_step<X_BF16>(s0, xp, wr, i);
        }
        float ws = bm_warp_sum(s0 + s1);
        if ((tid & 31u) == 0u) part[tid >> 5u] = ws;
        prim::block_sync();
        if (tid == 0u) {
            float v = 0.0f;
#pragma unroll
            for (u32 wi = 0u; wi < BM_NARROW_WARPS; wi++) v += part[wi];
            bm_store(s.y, s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
        }
    } else {
        float acc[BM_ROWS];
#pragma unroll
        for (u32 r = 0u; r < BM_ROWS; r++) acc[r] = 0.0f;
        u32 i = tid << 3u;
#if BM_UNROLL2
        for (; i + BM_NARROW_STEP < k; i += BM_NARROW_STEP << 1u) {
            uint4 h0 = bm_ld_nc4(wr + i);
            uint4 h1 = bm_ld_nc4(wr + i + BM_NARROW_STEP);
            bm_accum_rows<X_BF16>(acc, xp, h0, i, k);
            bm_accum_rows<X_BF16>(acc, xp, h1, i + BM_NARROW_STEP, k);
        }
#endif
        for (; i < k; i += BM_NARROW_STEP) {
            bm_accum_rows<X_BF16>(acc, xp, bm_ld_nc4(wr + i), i, k);
        }
        bm_stage_warps(part, tid >> 5u, tid & 31u, acc);
        prim::block_sync();
        if (tid < BM_ROWS) bm_reduce_store(part, tid, s);
    }
}

#if BM_NARROW_COLS == 2
template <bool X_BF16>
TESSERA_FN void bm_run_narrow2(const void* xp, BmSlot s0, BmSlot s1, bool has1, u32 k) {
    __shared__ float part[2u * BM_NARROW_WARPS * BM_ROWS];
    u32 tid = threadIdx.x;
    const u16* wr0 = s0.w + u64(s0.local) * u64(k);
    const u16* wr1 = has1 ? (s1.w + u64(s1.local) * u64(k)) : wr0;
    float acc0[BM_ROWS], acc1[BM_ROWS];
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }
    for (u32 i = tid << 3u; i < k; i += BM_NARROW_STEP) {
        uint4 h0 = bm_ld_nc4(wr0 + i);
        uint4 h1 = has1 ? bm_ld_nc4(wr1 + i) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (u32 r = 0u; r < BM_ROWS; r++) {
            u64 xoff = u64(r) * u64(k) + i;
            float4 x0 = bm_load_x4<X_BF16>(xp, xoff);
            float4 x1 = bm_load_x4<X_BF16>(xp, xoff + 4u);
            acc0[r] = bm_dot4(acc0[r], h0.x, h0.y, x0);
            acc0[r] = bm_dot4(acc0[r], h0.z, h0.w, x1);
            acc1[r] = bm_dot4(acc1[r], h1.x, h1.y, x0);
            acc1[r] = bm_dot4(acc1[r], h1.z, h1.w, x1);
        }
    }
    u32 warp = tid >> 5u, lane = tid & 31u;
    float* part1 = part + BM_NARROW_WARPS * BM_ROWS;
    bm_stage_warps(part, warp, lane, acc0);
    if (has1) bm_stage_warps(part1, warp, lane, acc1);
    prim::block_sync();
    if (tid < BM_ROWS) bm_reduce_store(part, tid, s0);
    else if (has1 && tid < 2u * BM_ROWS) bm_reduce_store(part1, tid - BM_ROWS, s1);
}
#endif

#define BM_SLOTS_PARMS                                                                             \
    const u16* w0, const u16* w1, const u16* w2, const u16* w3, const u16* w4, const u16* w5,     \
        void* y0, void* y1, void* y2, void* y3, void* y4, void* y5, u32 n0, u32 n1, u32 n2,       \
        u32 n3, u32 n4, u32 n5, u32 k, u32 m0, float a0, float b0, u32 m1, float a1, float b1,    \
        u32 m2, float a2, float b2, u32 m3, float a3, float b3, u32 m4, float a4, float b4,       \
        u32 m5, float a5, float b5, u32 y_mask

#define BM_SLOTS_ARGS                                                                              \
    w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5, n0, n1, n2, n3, n4, n5, k, m0, a0, b0, m1,    \
        a1, b1, m2, a2, b2, m3, a3, b3, m4, a4, b4, m5, a5, b5, y_mask

TESSERA_FN bool bm_pick_slot(u32 row, BmSlot& s, BM_SLOTS_PARMS) {
    (void)k;
    if (row < n0) {
        s = {w0, y0, row, n0, m0, a0, b0, (y_mask & 1u) != 0u};
    } else if ((row -= n0) < n1) {
        s = {w1, y1, row, n1, m1, a1, b1, (y_mask & 2u) != 0u};
    } else if ((row -= n1) < n2) {
        s = {w2, y2, row, n2, m2, a2, b2, (y_mask & 4u) != 0u};
    } else if ((row -= n2) < n3) {
        s = {w3, y3, row, n3, m3, a3, b3, (y_mask & 8u) != 0u};
    } else if ((row -= n3) < n4) {
        s = {w4, y4, row, n4, m4, a4, b4, (y_mask & 16u) != 0u};
    } else if ((row -= n4) < n5) {
        s = {w5, y5, row, n5, m5, a5, b5, (y_mask & 32u) != 0u};
    } else {
        return false;
    }
    return true;
}

template <bool NARROW, bool X_BF16>
TESSERA_FN void bm_dispatch(const void* xp, BM_SLOTS_PARMS) {
#if BM_NARROW_COLS == 2
    if constexpr (NARROW) {
        u32 row0 = blockIdx.x * 2u;
        BmSlot s0, s1;
        if (!bm_pick_slot(row0, s0, BM_SLOTS_ARGS)) return;
        bool has1 = bm_pick_slot(row0 + 1u, s1, BM_SLOTS_ARGS);
        bm_run_narrow2<X_BF16>(xp, s0, s1, has1, k);
        return;
    }
#endif
    u32 row = NARROW ? blockIdx.x : (blockIdx.x * BM_WARPS + (threadIdx.x >> 5u));
    BmSlot s;
    if (!bm_pick_slot(row, s, BM_SLOTS_ARGS)) return;
    if constexpr (NARROW) {
        bm_run_narrow<X_BF16>(xp, s, k);
    } else {
        bm_run_wide<X_BF16>(xp, s, k);
    }
}

template <bool X_BF16>
TESSERA_FN void bm_swiglu_accum(
    float (&ag)[BM_ROWS], float (&au)[BM_ROWS], const void* xp, uint4 hg, uint4 hu, u32 i, u32 k) {
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        u64 xoff = u64(r) * u64(k) + i;
        float4 x0 = bm_load_x4<X_BF16>(xp, xoff);
        float4 x1 = bm_load_x4<X_BF16>(xp, xoff + 4u);
        ag[r] = bm_dot4(ag[r], hg.x, hg.y, x0);
        ag[r] = bm_dot4(ag[r], hg.z, hg.w, x1);
        au[r] = bm_dot4(au[r], hu.x, hu.y, x0);
        au[r] = bm_dot4(au[r], hu.z, hu.w, x1);
    }
}

TESSERA_FN float bm_swiglu_eval(float g, float u, u32 flags) {
    if ((flags & 2u) != 0u) g = prim::round_bf16(g);
    if ((flags & 4u) != 0u) u = prim::round_bf16(u);
    float s = g / (1.0f + expf(-g));
    if ((flags & 8u) != 0u) s = prim::round_bf16(s);
    return s * u;
}

template <bool X_BF16>
TESSERA_FN void bm_swiglu_run(const void* xp, const u16* wg, const u16* wu, void* y, u32 n, u32 k,
                              u32 y_bf16) {
    u32 row = blockIdx.x * BM_WARPS + (threadIdx.x >> 5u);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    const u16* wrg = wg + u64(row) * u64(k);
    const u16* wru = wu + u64(row) * u64(k);
    float ag[BM_ROWS];
    float au[BM_ROWS];
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    for (u32 i = lane << 3u; i < k; i += 256u) {
        bm_swiglu_accum<X_BF16>(ag, au, xp, bm_ld_nc4(wrg + i), bm_ld_nc4(wru + i), i, k);
    }
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        float g = bm_warp_sum(ag[r]);
        float u = bm_warp_sum(au[r]);
        if (lane == 0u) {
            bm_store(y, u64(r) * u64(n) + row, bm_swiglu_eval(g, u, y_bf16), (y_bf16 & 1u) != 0u);
        }
    }
}

template <bool X_BF16>
TESSERA_FN void bm_swiglu_narrow(
    const void* xp, const u16* wg, const u16* wu, void* y, u32 n, u32 k, u32 y_bf16) {
    __shared__ float pg[BM_NARROW_WARPS * BM_ROWS];
    __shared__ float pu[BM_NARROW_WARPS * BM_ROWS];
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    const u16* wrg = wg + u64(row) * u64(k);
    const u16* wru = wu + u64(row) * u64(k);
    float ag[BM_ROWS];
    float au[BM_ROWS];
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    for (u32 i = tid << 3u; i < k; i += BM_NARROW_STEP) {
        bm_swiglu_accum<X_BF16>(ag, au, xp, bm_ld_nc4(wrg + i), bm_ld_nc4(wru + i), i, k);
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) {
        float gs = bm_warp_sum(ag[r]);
        float us = bm_warp_sum(au[r]);
        if (lane == 0u) {
            pg[warp * BM_ROWS + r] = gs;
            pu[warp * BM_ROWS + r] = us;
        }
    }
    prim::block_sync();
    if (tid < BM_ROWS) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < BM_NARROW_WARPS; wi++) {
            g += pg[wi * BM_ROWS + tid];
            u += pu[wi * BM_ROWS + tid];
        }
        bm_store(y, u64(tid) * u64(n) + row, bm_swiglu_eval(g, u, y_bf16), (y_bf16 & 1u) != 0u);
    }
}

#if defined(TESSERA_HIP)
template <bool X_BF16>
TESSERA_FN void bm_run_coop(const void* xp, BM_SLOTS_PARMS) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = warp >> 2u, w_in = warp & 3u;
    u32 total = n0 + n1 + n2 + n3 + n4 + n5;
    __shared__ float sm[2][4];
    for (u32 base = blockIdx.x * 2u; base < total; base += gridDim.x * 2u) {
        BmSlot s;
        bool ok = bm_pick_slot(base + g, s, BM_SLOTS_ARGS);
        if (ok) {
            const u16* wr = s.w + u64(s.local) * u64(k);
            float s0 = 0.0f, s1 = 0.0f;
            u32 kk = (w_in * 32u + lane) << 3u;
            for (; kk + 1024u < k; kk += 2048u) {
                uint4 h0 = bm_ld_nc4(wr + kk);
                uint4 h1 = bm_ld_nc4(wr + kk + 1024u);
                s0 = bm_dot4(s0, h0.x, h0.y, bm_load_x4<X_BF16>(xp, kk));
                s0 = bm_dot4(s0, h0.z, h0.w, bm_load_x4<X_BF16>(xp, kk + 4u));
                s1 = bm_dot4(s1, h1.x, h1.y, bm_load_x4<X_BF16>(xp, kk + 1024u));
                s1 = bm_dot4(s1, h1.z, h1.w, bm_load_x4<X_BF16>(xp, kk + 1028u));
            }
            if (kk < k) {
                s0 = bm_dot8_step<X_BF16>(s0, xp, wr, kk);
            }
            float v = bm_warp_sum(s0 + s1);
            if (lane == 0u) sm[g][w_in] = v;
        }
        prim::block_sync();
        if (ok && w_in == 0u && lane == 0u) {
            float tot = sm[g][0] + sm[g][1] + sm[g][2] + sm[g][3];
            bm_store(s.y, s.local, bm_act(tot, s.mode, s.a, s.b), s.y_bf16);
        }
        if (base + gridDim.x * 2u < total) prim::block_sync();
    }
}

template <bool X_BF16>
TESSERA_FN void bm_swiglu_coop(
    const void* xp, const u16* wg, const u16* wu, void* y, u32 n, u32 k, u32 y_bf16) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = warp >> 2u, w_in = warp & 3u;
    __shared__ float smg[2][4];
    __shared__ float smu[2][4];
    for (u32 base = blockIdx.x * 2u; base < n; base += gridDim.x * 2u) {
        u32 row = base + g;
        if (row < n) {
            const u16* wrg = wg + u64(row) * u64(k);
            const u16* wru = wu + u64(row) * u64(k);
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            u32 kk = (w_in * 32u + lane) << 3u;
            for (; kk + 1024u < k; kk += 2048u) {
                uint4 hg0 = bm_ld_nc4(wrg + kk);
                uint4 hu0 = bm_ld_nc4(wru + kk);
                uint4 hg1 = bm_ld_nc4(wrg + kk + 1024u);
                uint4 hu1 = bm_ld_nc4(wru + kk + 1024u);
                float4 x0 = bm_load_x4<X_BF16>(xp, kk);
                float4 x1 = bm_load_x4<X_BF16>(xp, kk + 4u);
                float4 x2 = bm_load_x4<X_BF16>(xp, kk + 1024u);
                float4 x3 = bm_load_x4<X_BF16>(xp, kk + 1028u);
                ag0 = bm_dot4(ag0, hg0.x, hg0.y, x0);
                ag0 = bm_dot4(ag0, hg0.z, hg0.w, x1);
                au0 = bm_dot4(au0, hu0.x, hu0.y, x0);
                au0 = bm_dot4(au0, hu0.z, hu0.w, x1);
                ag1 = bm_dot4(ag1, hg1.x, hg1.y, x2);
                ag1 = bm_dot4(ag1, hg1.z, hg1.w, x3);
                au1 = bm_dot4(au1, hu1.x, hu1.y, x2);
                au1 = bm_dot4(au1, hu1.z, hu1.w, x3);
            }
            if (kk < k) {
                uint4 hg = bm_ld_nc4(wrg + kk);
                uint4 hu = bm_ld_nc4(wru + kk);
                float4 x0 = bm_load_x4<X_BF16>(xp, kk);
                float4 x1 = bm_load_x4<X_BF16>(xp, kk + 4u);
                ag0 = bm_dot4(ag0, hg.x, hg.y, x0);
                ag0 = bm_dot4(ag0, hg.z, hg.w, x1);
                au0 = bm_dot4(au0, hu.x, hu.y, x0);
                au0 = bm_dot4(au0, hu.z, hu.w, x1);
            }
            float ag = bm_warp_sum(ag0 + ag1);
            float au = bm_warp_sum(au0 + au1);
            if (lane == 0u) {
                smg[g][w_in] = ag;
                smu[g][w_in] = au;
            }
        }
        prim::block_sync();
        if (row < n && w_in == 0u && lane == 0u) {
            float vg = smg[g][0] + smg[g][1] + smg[g][2] + smg[g][3];
            float vu = smu[g][0] + smu[g][1] + smu[g][2] + smu[g][3];
            bm_store(y, row, bm_swiglu_eval(vg, vu, y_bf16), (y_bf16 & 1u) != 0u);
        }
        if (base + gridDim.x * 2u < n) prim::block_sync();
    }
}
template <bool X_BF16>
TESSERA_FN void bm_run_narrow_sk(
    const void* xp, BM_SLOTS_PARMS, float* scratch, u32* cnt, u32 ks) {
    u32 col = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    BmSlot s;
    if (!bm_pick_slot(col, s, BM_SLOTS_ARGS)) return;
    __shared__ float part[BM_NARROW_WARPS * BM_ROWS];
    __shared__ u32 done;
    const u16* wr = s.w + u64(s.local) * u64(k);
    u64 units = u64(k >> 3u);
    u32 k0 = u32((u64(sp) * units) / ks) << 3u;
    u32 k1 = u32((u64(sp + 1u) * units) / ks) << 3u;
    float acc[BM_ROWS];
#pragma unroll
    for (u32 r = 0u; r < BM_ROWS; r++) acc[r] = 0.0f;
    for (u32 i = k0 + (tid << 3u); i < k1; i += BM_NARROW_STEP) {
        bm_accum_rows<X_BF16>(acc, xp, bm_ld_nc4(wr + i), i, k);
    }
    bm_stage_warps(part, tid >> 5u, tid & 31u, acc);
    prim::block_sync();
    if (tid < BM_ROWS) {
        float v = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < BM_NARROW_WARPS; wi++) v += part[wi * BM_ROWS + tid];
        scratch[(u64(col) * ks + sp) * BM_ROWS + tid] = v;
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    prim::block_sync();
    if (tid == 0u) {
        u32 last = (prim::fetch_add_gpu(cnt + col, 1u) + 1u == ks) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + col, 0u);
        done = last;
    }
    prim::block_sync();
    if (done == 0u) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid < BM_ROWS) {
        float tot = 0.0f;
        for (u32 si = 0u; si < ks; si++) tot += scratch[(u64(col) * ks + si) * BM_ROWS + tid];
        bm_store(s.y, u64(tid) * u64(s.n) + s.local, bm_act(tot, s.mode, s.a, s.b), s.y_bf16);
    }
}
#endif

}  // namespace

extern "C" __global__ BM_BOUNDS(BM_WARPS * 32) void bm_swiglu_f32_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_run<false>(xp, wg, wu, y, n, k, y_bf16);
}

extern "C" __global__ BM_BOUNDS(BM_WARPS * 32) void bm_swiglu_bf16_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_run<true>(xp, wg, wu, y, n, k, y_bf16);
}

extern "C" __global__ BM_BOUNDS(BM_NARROW_WARPS * 32) void bm_swiglu_narrow_f32_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_narrow<false>(xp, wg, wu, y, n, k, y_bf16);
}

extern "C" __global__ BM_BOUNDS(BM_NARROW_WARPS * 32) void bm_swiglu_narrow_bf16_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_narrow<true>(xp, wg, wu, y, n, k, y_bf16);
}

#define BM_ENTRY(NAME, NARROW, XB, TH)                                                             \
    extern "C" __global__ BM_BOUNDS(TH) void NAME(const void* __restrict__ xp, BM_SLOTS_PARMS) {  \
        bm_dispatch<NARROW, XB>(xp, BM_SLOTS_ARGS);                                                \
    }

BM_ENTRY(bm_wide_f32_v2, false, false, BM_WARPS * 32)
BM_ENTRY(bm_wide_bf16_v2, false, true, BM_WARPS * 32)
BM_ENTRY(bm_narrow_f32_v2, true, false, BM_NARROW_WARPS * 32)
BM_ENTRY(bm_narrow_bf16_v2, true, true, BM_NARROW_WARPS * 32)

#if defined(TESSERA_HIP)
#define BM_COOP_ENTRY(NAME, XB)                                                                    \
    extern "C" __global__ BM_BOUNDS(BM_COOP_THREADS) void NAME(                                    \
        const void* __restrict__ xp, BM_SLOTS_PARMS) {                                             \
        bm_run_coop<XB>(xp, BM_SLOTS_ARGS);                                                        \
    }

BM_COOP_ENTRY(bm_coop_f32_v2, false)
BM_COOP_ENTRY(bm_coop_bf16_v2, true)

extern "C" __global__ BM_BOUNDS(BM_COOP_THREADS) void bm_swiglu_c_f32_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_coop<false>(xp, wg, wu, y, n, k, y_bf16);
}

extern "C" __global__ BM_BOUNDS(BM_COOP_THREADS) void bm_swiglu_c_bf16_v2(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 n, u32 k, u32 y_bf16) {
    bm_swiglu_coop<true>(xp, wg, wu, y, n, k, y_bf16);
}
#define BM_NARROW_SK_ENTRY(NAME, XB)                                                               \
    extern "C" __global__ BM_BOUNDS(BM_NARROW_WARPS * 32) void NAME(                               \
        const void* __restrict__ xp, BM_SLOTS_PARMS, float* __restrict__ scratch,                  \
        u32* __restrict__ cnt, u32 ks) {                                                           \
        bm_run_narrow_sk<XB>(xp, BM_SLOTS_ARGS, scratch, cnt, ks);                                 \
    }

BM_NARROW_SK_ENTRY(bm_narrow_sk_f32_v2, false)
BM_NARROW_SK_ENTRY(bm_narrow_sk_bf16_v2, true)
#undef BM_NARROW_SK_ENTRY
#undef BM_COOP_ENTRY
#endif

#undef BM_SLOTS_ARGS
#undef BM_SLOTS_PARMS
#undef BM_ENTRY
#undef BM_BOUNDS

#endif  // defined(TESSERA_CUDA) || defined(TESSERA_HIP)
