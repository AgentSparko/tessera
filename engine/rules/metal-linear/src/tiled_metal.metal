#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint TL_BK = 32u;
constant uint TL_STRIDE = 40u;
constant uint TL_BK64 = 64u;
constant uint TL_STRIDE64 = 72u;
constant uint TL_BAND = 8u;

static inline float tl_tanh(float v) {
    return tanh(clamp(v, -10.0f, 10.0f));
}

static inline float4 tl_tanh4(float4 v) {
    return tanh(clamp(v, float4(-10.0f), float4(10.0f)));
}

// Band-swizzled tile origin so groups share a weight block.
static inline uint2 tl_tile_origin(uint group, uint m, uint n, uint bm, uint bn) {
    uint tiles_m = (m + bm - 1u) / bm;
    uint band = (n >= 2u * m) ? tiles_m : min(TL_BAND, tiles_m);
    uint per_band = band * ((n + bn - 1u) / bn);
    uint first = (group / per_band) * band;
    uint height = min(band, tiles_m - first);
    uint row0 = (first + (group % per_band) % height) * bm;
    uint col0 = ((group % per_band) / height) * bn;
    return uint2(row0, col0);
}

// Stages one full BMx32 F32 activation tile as BF16.
template <uint BM>
static inline void tl_stage_a_full(
    threadgroup bfloat a_s[BM][TL_STRIDE],
    device const float *x,
    uint row0,
    uint k0,
    uint k,
    uint tid) {
    uint ar0 = tid >> 3u;
    uint ac0 = (tid & 7u) << 2u;
    device const float *xp0 = x + ulong(row0 + ar0) * k + ac0 + k0;
    device const float *xp1 = x + ulong(row0 + ar0 + 16u) * k + ac0 + k0;
    *(threadgroup bfloat4 *)(&a_s[ar0][ac0]) = bfloat4(*(device const float4 *)xp0);
    *(threadgroup bfloat4 *)(&a_s[ar0 + 16u][ac0]) = bfloat4(*(device const float4 *)xp1);
    if constexpr (BM == 64u) {
        device const float *xp2 = x + ulong(row0 + ar0 + 32u) * k + ac0 + k0;
        device const float *xp3 = x + ulong(row0 + ar0 + 48u) * k + ac0 + k0;
        *(threadgroup bfloat4 *)(&a_s[ar0 + 32u][ac0]) = bfloat4(*(device const float4 *)xp2);
        *(threadgroup bfloat4 *)(&a_s[ar0 + 48u][ac0]) = bfloat4(*(device const float4 *)xp3);
    }
}

// Stages one BMx32 F32 activation tile with bounds checks.
template <uint BM>
static inline void tl_stage_a_edge(
    threadgroup bfloat a_s[BM][TL_STRIDE],
    device const float *x,
    uint row0,
    uint k0,
    uint m,
    uint k,
    uint tid) {
    for (uint i = tid; i < BM * (TL_BK / 4u); i += 128u) {
        uint r = i >> 3u;
        uint c = (i & 7u) << 2u;
        bfloat4 a = bfloat4(0.0bf);
        if (k0 + c < k && row0 + r < m) {
            a = bfloat4(*(device const float4 *)(x + ulong(row0 + r) * k + k0 + c));
        }
        *(threadgroup bfloat4 *)(&a_s[r][c]) = a;
    }
}

// Stages one full BNx32 BF16 weight tile.
template <uint BN>
static inline void tl_stage_b_full(
    threadgroup bfloat b_s[BN][TL_STRIDE],
    device const bfloat *w,
    uint col0,
    uint k0,
    uint k,
    uint tid) {
    uint br0 = tid >> 2u;
    uint bc0 = (tid & 3u) << 3u;
    device const bfloat *wp0 = w + ulong(col0 + br0) * k + bc0 + k0;
    *(threadgroup ulong2 *)(&b_s[br0][bc0]) = *(device const ulong2 *)wp0;
    if constexpr (BN == 64u) {
        device const bfloat *wp1 = w + ulong(col0 + br0 + 32u) * k + bc0 + k0;
        *(threadgroup ulong2 *)(&b_s[br0 + 32u][bc0]) = *(device const ulong2 *)wp1;
    }
}

// Stages one BNx32 BF16 weight tile with bounds checks.
template <uint BN>
static inline void tl_stage_b_edge(
    threadgroup bfloat b_s[BN][TL_STRIDE],
    device const bfloat *w,
    uint col0,
    uint k0,
    uint n,
    uint k,
    uint tid) {
    for (uint i = tid; i < BN * (TL_BK / 8u); i += 128u) {
        uint r = i >> 2u;
        uint c = (i & 3u) << 3u;
        ulong2 b = ulong2(0ul);
        if (k0 + c < k && col0 + r < n) {
            b = *(device const ulong2 *)(w + ulong(col0 + r) * k + k0 + c);
        }
        *(threadgroup ulong2 *)(&b_s[r][c]) = b;
    }
}

struct TlFrame {
    uint simd;
    uint lane;
    uint row0;
    uint col0;
    uint wm0;
    uint wn0;
    bool full;
};

// Computes tile origin, simdgroup offsets, and full-tile flag.
static inline TlFrame tl_frame(uint group, uint tid, uint m, uint n, uint k, uint bm, uint bn) {
    uint simd = tid >> 5u;
    uint2 origin = tl_tile_origin(group, m, n, bm, bn);
    return {
        simd,
        tid & 31u,
        origin.x,
        origin.y,
        (simd >> 1u) * (bm >> 1u),
        (simd & 1u) * (bn >> 1u),
        (origin.x + bm <= m) && (origin.y + bn <= n) && ((k & 31u) == 0u),
    };
}

// Zero-initializes a simdgroup accumulator tile array.
template <uint WM_TILES, uint WN_TILES>
static inline void tl_zero_acc(thread simdgroup_float8x8 (&acc)[WM_TILES][WN_TILES]) {
    #pragma unroll
    for (uint i = 0u; i < WM_TILES; i++) {
        #pragma unroll
        for (uint j = 0u; j < WN_TILES; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
}

// Accumulates one BK=32 tile multiply into `acc`.
template <uint WM_TILES, uint WN_TILES, uint BM, uint BN>
static inline void tl_mma_kblock(
    threadgroup bfloat a_s[BM][TL_STRIDE],
    threadgroup bfloat b_s[BN][TL_STRIDE],
    uint wm0,
    uint wn0,
    thread simdgroup_float8x8 (&acc)[WM_TILES][WN_TILES]) {
    #pragma unroll
    for (uint k8 = 0u; k8 < TL_BK; k8 += 8u) {
        simdgroup_bfloat8x8 ta[WM_TILES], tb[WN_TILES];
        #pragma unroll
        for (uint i = 0u; i < WM_TILES; i++) {
            simdgroup_load(ta[i], &a_s[wm0 + i * 8u][k8], TL_STRIDE);
        }
        #pragma unroll
        for (uint j = 0u; j < WN_TILES; j++) {
            simdgroup_load(tb[j], &b_s[wn0 + j * 8u][k8], TL_STRIDE, ulong2(0ul), true);
        }
        #pragma unroll
        for (uint i = 0u; i < WM_TILES; i++) {
            #pragma unroll
            for (uint j = 0u; j < WN_TILES; j++) {
                simdgroup_multiply_accumulate(acc[i][j], ta[i], tb[j], acc[i][j]);
            }
        }
    }
}

// Stages one BK=32 tile pair and accumulates into `acc`.
template <uint WM_TILES, uint WN_TILES, uint BM, uint BN>
static inline void tl_step_kblock(
    threadgroup bfloat a_s[BM][TL_STRIDE],
    threadgroup bfloat b_s[BN][TL_STRIDE],
    device const float *xs,
    device const bfloat *w,
    TlFrame f,
    uint m,
    uint n,
    uint ks,
    uint k,
    uint ko,
    uint k0,
    uint tid,
    thread simdgroup_float8x8 (&acc)[WM_TILES][WN_TILES]) {
    if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (f.full) {
        tl_stage_a_full<BM>(a_s, xs, f.row0, ko, ks, tid);
        tl_stage_b_full<BN>(b_s, w, f.col0, k0, k, tid);
    } else {
        tl_stage_a_edge<BM>(a_s, xs, f.row0, ko, m, ks, tid);
        tl_stage_b_edge<BN>(b_s, w, f.col0, k0, n, k, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tl_mma_kblock<WM_TILES, WN_TILES, BM, BN>(a_s, b_s, f.wm0, f.wn0, acc);
}

// Stores tile accumulators with optional fused post-op.
template <uint BM, uint BN>
static inline void tl_epilogue(
    thread simdgroup_float8x8 (&acc)[BM / 16u][BN / 16u],
    threadgroup bfloat b_s[BN][TL_STRIDE],
    device const float *other,
    device float *out,
    TlFrame f,
    uint m,
    uint n,
    uint post,
    float s0,
    float s1) {
    constexpr uint WM_TILES = BM / 16u;
    constexpr uint WN_TILES = BN / 16u;
    constexpr uint SG_N = WN_TILES * 8u;
    constexpr uint SC_ELEMS = 8u * SG_N;
    if (post == 0u && f.row0 + BM <= m && f.col0 + BN <= n) {
        #pragma unroll
        for (uint i = 0u; i < WM_TILES; i++) {
            uint r0 = f.row0 + f.wm0 + i * 8u;
            #pragma unroll
            for (uint j = 0u; j < WN_TILES; j++) {
                simdgroup_store(
                    acc[i][j],
                    out + ulong(r0) * n + f.col0 + f.wn0 + j * 8u,
                    ulong(n));
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = (threadgroup float *)&b_s[0][0] + f.simd * SC_ELEMS;
    if (f.row0 + BM <= m && f.col0 + BN <= n && (n & 3u) == 0u) {
        constexpr uint ROW_STEP = (BN == 64u) ? 4u : 8u;
        uint lr = (BN == 64u) ? (f.lane >> 3u) : (f.lane >> 2u);
        uint lc = (BN == 64u) ? ((f.lane & 7u) << 2u) : ((f.lane & 3u) << 2u);
        uint c = f.col0 + f.wn0 + lc;
        for (uint i = 0u; i < WM_TILES; i++) {
            #pragma unroll
            for (uint j = 0u; j < WN_TILES; j++) {
                simdgroup_store(acc[i][j], sc + j * 8u, ulong(SG_N));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint r0 = f.row0 + f.wm0 + i * 8u;
            #pragma unroll
            for (uint rr = 0u; rr < 8u; rr += ROW_STEP) {
                ulong off = ulong(r0 + rr + lr) * n + c;
                float4 v = *(threadgroup const float4 *)(sc + (rr + lr) * SG_N + lc);
                float4 o = float4(0.0f);
                if (ml_has_other(post)) o = *(device const float4 *)(other + off);
                *(device float4 *)(out + off) = ml_post(v, post, s0, s1, o);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    for (uint i = 0u; i < WM_TILES; i++) {
        uint r0 = f.row0 + f.wm0 + i * 8u;
        if (r0 >= m) continue;
        #pragma unroll
        for (uint j = 0u; j < WN_TILES; j++) {
            simdgroup_store(acc[i][j], sc + j * 8u, ulong(SG_N));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = f.lane; e < SC_ELEMS; e += 32u) {
            uint r = r0 + (e / SG_N);
            uint c = f.col0 + f.wn0 + (e % SG_N);
            if (r < m && c < n) {
                ulong off = ulong(r) * n + c;
                float v = sc[e];
                float o = ml_has_other(post) ? other[off] : 0.0f;
                out[off] = ml_post(v, post, s0, s1, o);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Matrix-unit bf16 matmul with optional fused post-op.
template <uint BM, uint BN>
static inline void tiled_metal_body(
    device const float *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint post,
    float s0,
    float s1,
    uint group,
    uint tid,
    threadgroup bfloat a_s[BM][TL_STRIDE],
    threadgroup bfloat b_s[BN][TL_STRIDE]) {
    constexpr uint WM_TILES = BM / 16u;
    constexpr uint WN_TILES = BN / 16u;
    TlFrame f = tl_frame(group, tid, m, n, k, BM, BN);

    simdgroup_float8x8 acc[WM_TILES][WN_TILES];
    tl_zero_acc<WM_TILES, WN_TILES>(acc);

    for (uint k0 = 0u; k0 < k; k0 += TL_BK) {
        tl_step_kblock<WM_TILES, WN_TILES, BM, BN>(
            a_s, b_s, x, w, f, m, n, k, k, k0, k0, tid, acc);
    }

    tl_epilogue<BM, BN>(acc, b_s, other, out, f, m, n, post, s0, s1);
}

#define TL_ARGS                                                                              \
    device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],               \
    device const float *other [[buffer(2)]], device float *out [[buffer(3)]],                \
    constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                          \
    constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                       \
    constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],                      \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define TILED_METAL(NAME, BM, BN)                                                            \
    kernel void NAME(TL_ARGS) {                                                              \
        alignas(16) threadgroup bfloat a_s[BM][TL_STRIDE];                                   \
        alignas(16) threadgroup bfloat b_s[BN][TL_STRIDE];                                   \
        tiled_metal_body<BM, BN>(                                                            \
            x, w, other, out, m, n, k, post, s0, s1, tg.x, tid, a_s, b_s);                   \
    }

TILED_METAL(tiled_metal_bf16, 32u, 64u)
TILED_METAL(tiled_metal_bf16_32x32, 32u, 32u)
TILED_METAL(tiled_metal_bf16_64x32, 64u, 32u)
TILED_METAL(tiled_metal_bf16_64x64, 64u, 64u)

// Small-M bf16 matmul (8x64x64) with optional fused post-op.
static inline void tiled_metal_8x64_body(
    device const float *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint post,
    float s0,
    float s1,
    uint group,
    uint tid,
    threadgroup bfloat a_s[8u][TL_STRIDE64],
    threadgroup bfloat b_s[64u][TL_STRIDE64]) {
    uint2 origin = tl_tile_origin(group, m, n, 8u, 64u);
    uint row0 = origin.x;
    uint col0 = origin.y;
    if (row0 >= m || col0 >= n) return;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint wn0 = sg * 16u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint ar = tid >> 4u;
    uint ac = (tid & 15u) << 2u;
    uint br = tid >> 3u;
    uint bc = (tid & 7u) << 3u;
    bool full_k = (k & 63u) == 0u;
    bool full_a = (row0 + 8u <= m) && full_k;
    bool full_b = (col0 + 64u <= n) && full_k;

    for (uint k0 = 0u; k0 < k; k0 += TL_BK64) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full_a) {
            *(threadgroup bfloat4 *)(&a_s[ar][ac]) =
                bfloat4(*(device const float4 *)(x + ulong(row0 + ar) * k + k0 + ac));
        } else {
            bfloat4 a = bfloat4(0.0bf);
            if (row0 + ar < m && k0 + ac < k) {
                a = bfloat4(*(device const float4 *)(x + ulong(row0 + ar) * k + k0 + ac));
            }
            *(threadgroup bfloat4 *)(&a_s[ar][ac]) = a;
        }
        if (full_b) {
            #pragma unroll
            for (uint s = 0u; s < 64u; s += 16u) {
                *(threadgroup ulong2 *)(&b_s[br + s][bc]) =
                    *(device const ulong2 *)(w + ulong(col0 + br + s) * k + k0 + bc);
            }
        } else {
            #pragma unroll
            for (uint s = 0u; s < 64u; s += 16u) {
                ulong2 b = ulong2(0ul);
                if (col0 + br + s < n && k0 + bc < k) {
                    b = *(device const ulong2 *)(w + ulong(col0 + br + s) * k + k0 + bc);
                }
                *(threadgroup ulong2 *)(&b_s[br + s][bc]) = b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < TL_BK64; k8 += 8u) {
            simdgroup_bfloat8x8 ta, tb0, tb1;
            simdgroup_load(ta, &a_s[0][k8], TL_STRIDE64);
            simdgroup_load(tb0, &b_s[wn0][k8], TL_STRIDE64, ulong2(0ul), true);
            simdgroup_load(tb1, &b_s[wn0 + 8u][k8], TL_STRIDE64, ulong2(0ul), true);
            simdgroup_multiply_accumulate(acc0, ta, tb0, acc0);
            simdgroup_multiply_accumulate(acc1, ta, tb1, acc1);
        }
    }

    if (post == 0u && row0 + 8u <= m && col0 + 64u <= n) {
        simdgroup_store(acc0, out + ulong(row0) * n + col0 + wn0, ulong(n));
        simdgroup_store(acc1, out + ulong(row0) * n + col0 + wn0 + 8u, ulong(n));
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = (threadgroup float *)&b_s[0][0] + sg * 128u;
    simdgroup_store(acc0, sc, 16ul);
    simdgroup_store(acc1, sc + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (col0 + 64u <= n && (n & 3u) == 0u) {
        uint lr = lane >> 2u;
        if (row0 + lr < m) {
            uint lc = (lane & 3u) << 2u;
            ulong off = ulong(row0 + lr) * n + col0 + wn0 + lc;
            float4 v = *(threadgroup const float4 *)(sc + lr * 16u + lc);
            float4 o = float4(0.0f);
            if (ml_has_other(post)) o = *(device const float4 *)(other + off);
            *(device float4 *)(out + off) = ml_post(v, post, s0, s1, o);
        }
        return;
    }
    for (uint e = lane; e < 128u; e += 32u) {
        uint r = row0 + (e >> 4u);
        uint c = col0 + wn0 + (e & 15u);
        if (r < m && c < n) {
            ulong off = ulong(r) * n + c;
            float v = sc[e];
            float o = ml_has_other(post) ? other[off] : 0.0f;
            out[off] = ml_post(v, post, s0, s1, o);
        }
    }
}

kernel void tiled_bf16_8x64(TL_ARGS) {
    alignas(16) threadgroup bfloat a_s[8u][TL_STRIDE64];
    alignas(16) threadgroup bfloat b_s[64u][TL_STRIDE64];
    tiled_metal_8x64_body(x, w, other, out, m, n, k, post, s0, s1, tg.x, tid, a_s, b_s);
}

// Fused K-concat matmul for aligned split `ka`.
template <uint BM>
static inline void tiled_metal_cat_body(
    device const float *xa,
    device const float *xb,
    device const bfloat *w,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint ka,
    uint post,
    uint group,
    uint tid,
    threadgroup bfloat a_s[BM][TL_STRIDE],
    threadgroup bfloat b_s[64u][TL_STRIDE]) {
    constexpr uint BN = 64u;
    constexpr uint WM_TILES = BM / 16u;
    uint kb = k - ka;
    TlFrame f = tl_frame(group, tid, m, n, k, BM, BN);

    simdgroup_float8x8 acc[WM_TILES][4];
    tl_zero_acc<WM_TILES, 4u>(acc);

    for (uint k0 = 0u; k0 < k; k0 += TL_BK) {
        bool left = k0 < ka;
        device const float *xs = left ? xa : xb;
        uint ks = left ? ka : kb;
        uint ko = left ? k0 : (k0 - ka);
        tl_step_kblock<WM_TILES, 4u, BM, BN>(
            a_s, b_s, xs, w, f, m, n, ks, k, ko, k0, tid, acc);
    }

    tl_epilogue<BM, BN>(acc, b_s, nullptr, out, f, m, n, post, 1.0f, 1.0f);
}

#define TILED_METAL_CAT(NAME, BM)                                                                \
    kernel void NAME(                                                                            \
        device const float *xa [[buffer(0)]], device const float *xb [[buffer(1)]],              \
        device const bfloat *w [[buffer(2)]], device float *out [[buffer(3)]],                   \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                          \
        constant uint &k [[buffer(6)]], constant uint &ka [[buffer(7)]],                         \
        constant uint &post [[buffer(8)]],                                                       \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
        alignas(16) threadgroup bfloat a_s[BM][TL_STRIDE];                                       \
        alignas(16) threadgroup bfloat b_s[64u][TL_STRIDE];                                      \
        tiled_metal_cat_body<BM>(xa, xb, w, out, m, n, k, ka, post, tg.x, tid, a_s, b_s);        \
    }

TILED_METAL_CAT(tiled_metal_cat_32x64, 32u)
TILED_METAL_CAT(tiled_metal_cat_64x64, 64u)

// Updates overflow-safe running max and scaled sum of squares.
static inline void tl_rms_step(float4 v, thread float &mx, thread float &sq) {
    float vm = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    if (vm > mx) {
        float r = mx / vm;
        sq *= r * r;
        mx = vm;
    }
    if (mx > 0.0f) {
        float4 u = v * (1.0f / mx);
        sq += dot(u, u);
    }
}

// Finalizes overflow-safe inverse RMS from scaled sum of squares.
static inline float tl_rms_inv(float rmx, float rsq, uint ks, float eps) {
    return (rmx > 1.0f)
        ? (rsqrt(rsq / float(ks) + (eps / rmx) / rmx) / rmx)
        : rsqrt((rsq / float(ks)) * (rmx * rmx) + eps);
}

// Computes row inverse RMS across 8 lanes per row.
static inline void tl_cat_rms_inv(
    device const float *xs,
    uint row0,
    uint m,
    uint ks,
    uint x_off,
    uint x_stride,
    float eps,
    uint tid,
    threadgroup float *inv_out) {
    uint ar0 = tid >> 3u;
    uint ac0 = (tid & 7u) << 2u;
    float mx0 = 0.0f, sq0 = 0.0f;
    float mx1 = 0.0f, sq1 = 0.0f;
    bool ok0 = row0 + ar0 < m;
    bool ok1 = row0 + ar0 + 16u < m;
    for (uint ko = 0u; ko < ks; ko += TL_BK) {
        if (ko + ac0 >= ks) continue;
        if (ok0) {
            float4 v = *(device const float4 *)(xs + ulong(row0 + ar0) * x_stride + x_off + ko + ac0);
            tl_rms_step(v, mx0, sq0);
        }
        if (ok1) {
            float4 v = *(device const float4 *)(xs + ulong(row0 + ar0 + 16u) * x_stride + x_off + ko + ac0);
            tl_rms_step(v, mx1, sq1);
        }
    }
    float rmx0 = mx0, rmx1 = mx1;
    #pragma unroll
    for (ushort d = 4u; d > 0u; d >>= 1u) {
        rmx0 = max(rmx0, simd_shuffle_xor(rmx0, d));
        rmx1 = max(rmx1, simd_shuffle_xor(rmx1, d));
    }
    float sc0 = (rmx0 > 0.0f) ? (mx0 / rmx0) : 0.0f;
    float sc1 = (rmx1 > 0.0f) ? (mx1 / rmx1) : 0.0f;
    float rsq0 = sq0 * (sc0 * sc0);
    float rsq1 = sq1 * (sc1 * sc1);
    #pragma unroll
    for (ushort d = 4u; d > 0u; d >>= 1u) {
        rsq0 += simd_shuffle_xor(rsq0, d);
        rsq1 += simd_shuffle_xor(rsq1, d);
    }
    if ((tid & 7u) == 0u) {
        inv_out[ar0] = tl_rms_inv(rmx0, rsq0, ks, eps);
        inv_out[ar0 + 16u] = tl_rms_inv(rmx1, rsq1, ks, eps);
    }
}

// Normalizes one RMS-normed half before staging into bf16 MMA.
static inline void tl_cat_rms_half(
    device const float *xs,
    device const bfloat *w,
    TlFrame f,
    uint m,
    uint n,
    uint k,
    uint k_base,
    uint ks,
    uint x_off,
    uint x_stride,
    uint tid,
    bool need_first_barrier,
    threadgroup const float *inv_rms,
    threadgroup bfloat a_s[32u][TL_STRIDE],
    threadgroup bfloat b_s[64u][TL_STRIDE],
    thread simdgroup_float8x8 (&acc)[2][4]) {
    uint ar0 = tid >> 3u;
    uint ac0 = (tid & 7u) << 2u;
    float s0 = inv_rms[ar0];
    float s1 = inv_rms[ar0 + 16u];
    if (f.full) {
        device const float *xp0 = xs + ulong(f.row0 + ar0) * x_stride + x_off + ac0;
        device const float *xp1 = xs + ulong(f.row0 + ar0 + 16u) * x_stride + x_off + ac0;
        for (uint ko = 0u; ko < ks; ko += TL_BK) {
            if (need_first_barrier || ko > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k0 = k_base + ko;
            *(threadgroup bfloat4 *)(&a_s[ar0][ac0]) = bfloat4(*(device const float4 *)(xp0 + ko) * s0);
            *(threadgroup bfloat4 *)(&a_s[ar0 + 16u][ac0]) = bfloat4(*(device const float4 *)(xp1 + ko) * s1);
            tl_stage_b_full<64u>(b_s, w, f.col0, k0, k, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tl_mma_kblock<2u, 4u, 32u, 64u>(a_s, b_s, f.wm0, f.wn0, acc);
        }
    } else {
        for (uint ko = 0u; ko < ks; ko += TL_BK) {
            if (need_first_barrier || ko > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k0 = k_base + ko;
            bfloat4 a0 = bfloat4(0.0bf);
            bfloat4 a1 = bfloat4(0.0bf);
            if (ko + ac0 < ks && f.row0 + ar0 < m) {
                a0 = bfloat4(*(device const float4 *)(xs + ulong(f.row0 + ar0) * x_stride + x_off + ko + ac0) * s0);
            }
            if (ko + ac0 < ks && f.row0 + ar0 + 16u < m) {
                a1 = bfloat4(*(device const float4 *)(xs + ulong(f.row0 + ar0 + 16u) * x_stride + x_off + ko + ac0) * s1);
            }
            *(threadgroup bfloat4 *)(&a_s[ar0][ac0]) = a0;
            *(threadgroup bfloat4 *)(&a_s[ar0 + 16u][ac0]) = a1;
            tl_stage_b_edge<64u>(b_s, w, f.col0, k0, n, k, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tl_mma_kblock<2u, 4u, 32u, 64u>(a_s, b_s, f.wm0, f.wn0, acc);
        }
    }
}

// Fused K-concat RMS-norm matmul, normalizing before dot.
kernel void tiled_metal_cat_rms(
    device const float *xa [[buffer(0)]],
    device const float *xb [[buffer(1)]],
    device const bfloat *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &m [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    constant uint &k [[buffer(6)]],
    constant uint &ka [[buffer(7)]],
    constant uint &post [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    constant uint &a_off [[buffer(10)]],
    constant uint &a_stride [[buffer(11)]],
    constant uint &b_off [[buffer(12)]],
    constant uint &b_stride [[buffer(13)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    alignas(16) threadgroup bfloat a_s[BM][TL_STRIDE];
    alignas(16) threadgroup bfloat b_s[BN][TL_STRIDE];
    threadgroup float inv_rms[64u];
    uint kb = k - ka;
    TlFrame f = tl_frame(tg.x, tid, m, n, k, BM, BN);

    tl_cat_rms_inv(xa, f.row0, m, ka, a_off, a_stride, eps, tid, &inv_rms[0]);
    tl_cat_rms_inv(xb, f.row0, m, kb, b_off, b_stride, eps, tid, &inv_rms[32u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][4];
    tl_zero_acc<2u, 4u>(acc);

    tl_cat_rms_half(xa, w, f, m, n, k, 0u, ka, a_off, a_stride, tid, false, &inv_rms[0], a_s, b_s, acc);
    tl_cat_rms_half(xb, w, f, m, n, k, ka, kb, b_off, b_stride, tid, true, &inv_rms[32u], a_s, b_s, acc);
    tl_epilogue<BM, BN>(acc, b_s, nullptr, out, f, m, n, post, 1.0f, 1.0f);
}

// Fused dual-projection residual gate with strided `h` and `msg`.
kernel void tiled_metal_gate2_32x64(
    device const float *x [[buffer(0)]],
    device const bfloat *wf [[buffer(1)]],
    device const bfloat *wg [[buffer(2)]],
    device const float *h [[buffer(3)]],
    device const float *msg [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint &m [[buffer(6)]],
    constant uint &n [[buffer(7)]],
    constant uint &k [[buffer(8)]],
    constant uint &h_off [[buffer(9)]],
    constant uint &h_stride [[buffer(10)]],
    constant uint &m_off [[buffer(11)]],
    constant uint &m_stride [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    alignas(16) threadgroup bfloat a_s[BM][TL_STRIDE];
    alignas(16) threadgroup bfloat bf_s[BN][TL_STRIDE];
    alignas(16) threadgroup bfloat bg_s[BN][TL_STRIDE];
    TlFrame f = tl_frame(tg.x, tid, m, n, k, BM, BN);

    simdgroup_float8x8 acc_f[2][4];
    simdgroup_float8x8 acc_g[2][4];
    tl_zero_acc<2u, 4u>(acc_f);
    tl_zero_acc<2u, 4u>(acc_g);

    for (uint k0 = 0u; k0 < k; k0 += TL_BK) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (f.full) {
            tl_stage_a_full<BM>(a_s, x, f.row0, k0, k, tid);
            tl_stage_b_full<BN>(bf_s, wf, f.col0, k0, k, tid);
            tl_stage_b_full<BN>(bg_s, wg, f.col0, k0, k, tid);
        } else {
            tl_stage_a_edge<BM>(a_s, x, f.row0, k0, m, k, tid);
            tl_stage_b_edge<BN>(bf_s, wf, f.col0, k0, n, k, tid);
            tl_stage_b_edge<BN>(bg_s, wg, f.col0, k0, n, k, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tl_mma_kblock<2u, 4u, BM, BN>(a_s, bf_s, f.wm0, f.wn0, acc_f);
        tl_mma_kblock<2u, 4u, BM, BN>(a_s, bg_s, f.wm0, f.wn0, acc_g);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc_f = (threadgroup float *)&bf_s[0][0] + f.simd * 256u;
    threadgroup float *sc_g = (threadgroup float *)&bg_s[0][0] + f.simd * 256u;
    bool aligned4 = ((n | h_off | h_stride | m_off | m_stride) & 3u) == 0u;
    if (f.row0 + BM <= m && f.col0 + BN <= n && aligned4) {
        uint lr = f.lane >> 3u;
        uint lc = (f.lane & 7u) << 2u;
        uint c = f.col0 + f.wn0 + lc;
        for (uint i = 0u; i < 2u; i++) {
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                simdgroup_store(acc_f[i][j], sc_f + j * 8u, 32ul);
                simdgroup_store(acc_g[i][j], sc_g + j * 8u, 32ul);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint r0 = f.row0 + f.wm0 + i * 8u;
            for (uint rr = 0u; rr < 8u; rr += 4u) {
                uint rr_row = r0 + rr + lr;
                ulong off = ulong(rr_row) * n + c;
                ulong h_idx = ulong(rr_row) * h_stride + h_off + c;
                ulong m_idx = ulong(rr_row) * m_stride + m_off + c;
                float4 vf = tl_tanh4(*(threadgroup const float4 *)(sc_f + (rr + lr) * 32u + lc));
                float4 vg = tl_tanh4(*(threadgroup const float4 *)(sc_g + (rr + lr) * 32u + lc));
                float4 vh = *(device const float4 *)(h + h_idx);
                float4 vm = *(device const float4 *)(msg + m_idx);
                *(device float4 *)(out + off) = (vh - vh * vf) + vm * vg;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    for (uint i = 0u; i < 2u; i++) {
        uint r0 = f.row0 + f.wm0 + i * 8u;
        if (r0 >= m) continue;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_store(acc_f[i][j], sc_f + j * 8u, 32ul);
            simdgroup_store(acc_g[i][j], sc_g + j * 8u, 32ul);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = f.lane; e < 256u; e += 32u) {
            uint r = r0 + (e >> 5u);
            uint c = f.col0 + f.wn0 + (e & 31u);
            if (r < m && c < n) {
                ulong off = ulong(r) * n + c;
                float vf = tl_tanh(sc_f[e]);
                float vg = tl_tanh(sc_g[e]);
                float vh = h[ulong(r) * h_stride + h_off + c];
                float vm = msg[ulong(r) * m_stride + m_off + c];
                out[off] = (vh - vh * vf) + vm * vg;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Tall-skinny matmul for small N: four rows per batch.
template <typename W, uint N>
static inline void thin_metal_body(
    device const float *x,
    device const W *w,
    device float *out,
    threadgroup float *partial,
    uint m,
    uint k,
    uint rows_per_sg,
    uint group,
    uint tid) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    if (rows_per_sg == 0u) {
        if (group >= m) return;
        device const float *xr = x + ulong(group) * k;
        float acc[N];
        #pragma unroll
        for (uint j = 0u; j < N; j++) acc[j] = 0.0f;
        for (uint i = tid * 4u; i < k; i += 512u) {
            float4 xv = *(device const float4 *)(xr + i);
            #pragma unroll
            for (uint j = 0u; j < N; j++) {
                acc[j] += dot(xv, float4(*(device const vec<W, 4> *)(w + ulong(j) * k + i)));
            }
        }
        #pragma unroll
        for (uint j = 0u; j < N; j++) {
            float s = simd_sum(acc[j]);
            if (lane == 0u) partial[simd * N + j] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < N) {
            out[ulong(group) * N + tid] =
                partial[tid] + partial[N + tid] + partial[2u * N + tid] + partial[3u * N + tid];
        }
        return;
    }
    if constexpr (sizeof(W) == 4u && N > 4u) return;
    uint base_row = (group * 4u + simd) * rows_per_sg;
    for (uint off = 0u; off < rows_per_sg; off += 4u) {
        uint row0 = base_row + off;
        if (row0 >= m) return;
        uint nr = min(4u, m - row0);
        device const float *xr[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            xr[r] = x + ulong(row0 + ((r < nr) ? r : 0u)) * k;
        }
        float acc[4][N];
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            #pragma unroll
            for (uint j = 0u; j < N; j++) acc[r][j] = 0.0f;
        }
        for (uint i = lane * 4u; i < k; i += 128u) {
            float4 xv[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; r++) xv[r] = *(device const float4 *)(xr[r] + i);
            #pragma unroll
            for (uint j = 0u; j < N; j++) {
                float4 wv = float4(*(device const vec<W, 4> *)(w + ulong(j) * k + i));
                #pragma unroll
                for (uint r = 0u; r < 4u; r++) acc[r][j] += dot(xv[r], wv);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            #pragma unroll
            for (uint j = 0u; j < N; j++) acc[r][j] = simd_sum(acc[r][j]);
        }
        if (lane == 0u) {
            device float *o = out + ulong(row0) * N;
            #pragma unroll
            for (uint r = 0u; r < 4u; r++) {
                if (r < nr) {
                    #pragma unroll
                    for (uint j = 0u; j < N; j++) o[r * N + j] = acc[r][j];
                }
            }
        }
    }
}

#define THIN_METAL_KERNEL(NAME, WTYPE, N)                                                    \
    kernel void NAME(                                                                        \
        device const float *x [[buffer(0)]],                                                 \
        device const WTYPE *w [[buffer(1)]],                                                 \
        device float *out [[buffer(2)]],                                                     \
        constant uint &m [[buffer(3)]],                                                      \
        constant uint &k [[buffer(4)]],                                                      \
        constant uint &rows_per_sg [[buffer(5)]],                                            \
        uint3 tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]) {                                          \
        threadgroup float partial[4 * N];                                                    \
        thin_metal_body<WTYPE, N>(x, w, out, partial, m, k, rows_per_sg, tg.x, tid);         \
    }

THIN_METAL_KERNEL(thin_metal_f32_n1, float, 1u)
THIN_METAL_KERNEL(thin_metal_f32_n2, float, 2u)
THIN_METAL_KERNEL(thin_metal_f32_n3, float, 3u)
THIN_METAL_KERNEL(thin_metal_f32_n4, float, 4u)
THIN_METAL_KERNEL(thin_metal_f32_n5, float, 5u)
THIN_METAL_KERNEL(thin_metal_f32_n6, float, 6u)
THIN_METAL_KERNEL(thin_metal_f32_n7, float, 7u)
THIN_METAL_KERNEL(thin_metal_f32_n8, float, 8u)
THIN_METAL_KERNEL(thin_metal_bf16_n1, bfloat, 1u)
THIN_METAL_KERNEL(thin_metal_bf16_n2, bfloat, 2u)
THIN_METAL_KERNEL(thin_metal_bf16_n3, bfloat, 3u)
THIN_METAL_KERNEL(thin_metal_bf16_n4, bfloat, 4u)
THIN_METAL_KERNEL(thin_metal_bf16_n5, bfloat, 5u)
THIN_METAL_KERNEL(thin_metal_bf16_n6, bfloat, 6u)
THIN_METAL_KERNEL(thin_metal_bf16_n7, bfloat, 7u)
THIN_METAL_KERNEL(thin_metal_bf16_n8, bfloat, 8u)
