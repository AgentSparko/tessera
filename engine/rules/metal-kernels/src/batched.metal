#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// Accumulates 128 floats across NC columns and MT rows.
template <uint MT, uint NC>
static inline void bm_step(
    device const float *x,
    thread device const float *const (&wptrs)[NC],
    thread const ulong (&xrow)[MT],
    uint off,
    thread float (&acc)[NC][MT]) {
    if constexpr (MT <= 4u) {
        float4 xv[MT];
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            xv[r] = *(device const float4 *)(x + xrow[r] + ulong(off));
        }
        #pragma unroll
        for (uint c = 0u; c < NC; c++) {
            float4 wv = *(device const float4 *)(wptrs[c] + ulong(off));
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                acc[c][r] += dot(xv[r], wv);
            }
        }
    } else {
        float4 wv[NC];
        #pragma unroll
        for (uint c = 0u; c < NC; c++) {
            wv[c] = *(device const float4 *)(wptrs[c] + ulong(off));
        }
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            float4 xv = *(device const float4 *)(x + xrow[r] + ulong(off));
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                acc[c][r] += dot(xv, wv[c]);
            }
        }
    }
}

// Coalesced batched decode over NC columns and MT rows.
template <uint MT, uint NC>
static inline void bm_dec_body(
    device const float *x,
    device const float *w,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint x_div,
    uint batches,
    uint2 tg,
    uint tid) {
    uint rtiles = (m + MT - 1u) / MT;
    uint b = tg.y / rtiles;
    uint ty = tg.y - b * rtiles;
    if (b >= batches) return;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = (tg.x * BM_WARPS + sg) * NC;
    uint r0 = ty * MT;
    if (col0 >= n || r0 >= m) return;

    device const float *wbase = w + ulong(b) * ulong(n) * ulong(k);
    device const float *wptrs[NC];
    wptrs[0] = wbase + ulong(col0) * ulong(k);
    #pragma unroll
    for (uint c = 1u; c < NC; c++) {
        wptrs[c] = (col0 + c < n) ? (wptrs[0] + ulong(c) * ulong(k)) : wptrs[0];
    }

    ulong xrow[MT];
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        uint row = b * m + min(r0 + r, m - 1u);
        xrow[r] = ulong(row / x_div) * ulong(k);
    }

    float acc[NC][MT];
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            acc[c][r] = 0.0f;
        }
    }

    uint off = lane * 4u;
    for (; off + BM_STEP * 3u < k; off += BM_STEP * 4u) {
        bm_step<MT, NC>(x, wptrs, xrow, off, acc);
        bm_step<MT, NC>(x, wptrs, xrow, off + BM_STEP, acc);
        bm_step<MT, NC>(x, wptrs, xrow, off + BM_STEP * 2u, acc);
        bm_step<MT, NC>(x, wptrs, xrow, off + BM_STEP * 3u, acc);
    }
    for (; off < k; off += BM_STEP) {
        bm_step<MT, NC>(x, wptrs, xrow, off, acc);
    }

    device float *obase = out + ulong(b) * ulong(m) * ulong(n);
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            float sum = simd_sum(acc[c][r]);
            if (lane == 0u && col0 + c < n && r0 + r < m) {
                obase[ulong(r0 + r) * ulong(n) + ulong(col0 + c)] = sum;
            }
        }
    }
}

#define BM_DEC_ENTRY(NAME, MT, NC)                                        \
    kernel void NAME(                                                     \
        device const float *x [[buffer(0)]],                              \
        device const float *w [[buffer(1)]],                              \
        device float *out [[buffer(2)]],                                  \
        constant uint &m [[buffer(3)]],                                   \
        constant uint &n [[buffer(4)]],                                   \
        constant uint &k [[buffer(5)]],                                   \
        constant uint &x_div [[buffer(6)]],                               \
        constant uint &batches [[buffer(7)]],                             \
        uint2 tg [[threadgroup_position_in_grid]],                        \
        uint tid [[thread_index_in_threadgroup]]) {                       \
        bm_dec_body<MT, NC>(x, w, out, m, n, k, x_div, batches, tg, tid); \
    }

BM_DEC_ENTRY(bm_dec_m1, 1u, BM_COLS)
BM_DEC_ENTRY(bm_dec_m2, 2u, BM_COLS_MID)
BM_DEC_ENTRY(bm_dec_m3, 3u, BM_COLS_MID)
BM_DEC_ENTRY(bm_dec_m4, 4u, BM_COLS_MID)
BM_DEC_ENTRY(bm_dec_m5, 5u, BM_COLS)
BM_DEC_ENTRY(bm_dec_m6, 6u, BM_COLS)
BM_DEC_ENTRY(bm_dec_m7, 7u, BM_COLS)
BM_DEC_ENTRY(bm_dec_m8, 8u, BM_COLS)

static inline float4 bm_load4(device const float *p, uint k) {
    return ((k & 3u) == 0u) ? *(device const float4 *)p : float4(*(device const packed_float4 *)p);
}

static inline half4 bm_load4(device const half *p, uint) {
    return half4(*(device const packed_half4 *)p);
}

static inline bool bm_try_direct(
    thread const simdgroup_float8x8 (&acc)[2][2],
    device float *obase,
    uint r0,
    uint c0,
    uint m,
    uint n,
    uint sr,
    uint sc) {
    if (r0 + BM_TILE > m || c0 + BM_TILE > n) return false;
    simdgroup_store(acc[0][0], obase + ulong(r0 + sr) * ulong(n) + ulong(c0 + sc), n);
    simdgroup_store(acc[0][1], obase + ulong(r0 + sr) * ulong(n) + ulong(c0 + sc + 8u), n);
    simdgroup_store(acc[1][0], obase + ulong(r0 + sr + 8u) * ulong(n) + ulong(c0 + sc), n);
    simdgroup_store(acc[1][1], obase + ulong(r0 + sr + 8u) * ulong(n) + ulong(c0 + sc + 8u), n);
    return true;
}

static inline bool bm_try_direct(
    thread const simdgroup_float8x8 (&)[2][2],
    device half *,
    uint,
    uint,
    uint,
    uint,
    uint,
    uint) {
    return false;
}

static inline void bm_write_elem(device float *p, float v) { *p = v; }
static inline void bm_write_elem(device half *p, float v) { *p = half(clamp(v, -65504.0f, 65504.0f)); }

// Batched 32x32 simdgroup tiled matmul for f32 and f16.
template <typename T>
static inline void bm_mma_body(
    device const T *x,
    device const T *w,
    device T *out,
    uint m,
    uint n,
    uint k,
    uint x_div,
    uint batches,
    uint2 tg,
    uint tid,
    threadgroup T (&as)[BM_TILE][BM_AS],
    threadgroup T (&bs)[BM_TK][BM_BS],
    threadgroup float (&cs)[BM_TILE][BM_TILE]) {
    uint rtiles = (m + BM_TILE - 1u) / BM_TILE;
    uint b = tg.y / rtiles;
    uint ty = tg.y - b * rtiles;
    if (b >= batches) return;
    uint r0 = ty * BM_TILE;
    uint c0 = tg.x * BM_TILE;
    if (r0 >= m || c0 >= n) return;

    uint sg = tid >> 5u;
    uint sr = (sg >> 1u) * 16u;
    uint sc = (sg & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 2u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const T *wbase = w + ulong(b) * ulong(n) * ulong(k);
    uint ar = tid >> 2u;
    uint ac = (tid & 3u) * 4u;
    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 4u;

    for (uint k0 = 0u; k0 < k; k0 += BM_TK) {
        // Loads A tile from x.
        if (r0 + ar < m) {
            uint row = b * m + r0 + ar;
            device const T *xr = x + ulong(row / x_div) * ulong(k) + ulong(k0 + ac);
            if (k0 + ac + 4u <= k) {
                auto v = bm_load4(xr, k);
                as[ar][ac] = v.x;
                as[ar][ac + 1u] = v.y;
                as[ar][ac + 2u] = v.z;
                as[ar][ac + 3u] = v.w;
            } else {
                for (uint t = 0u; t < 4u; t++) {
                    as[ar][ac + t] = (k0 + ac + t < k) ? xr[t] : T(0);
                }
            }
        } else {
            as[ar][ac] = T(0);
            as[ar][ac + 1u] = T(0);
            as[ar][ac + 2u] = T(0);
            as[ar][ac + 3u] = T(0);
        }

        // Loads transposed B tile from w.
        if (c0 + br < n) {
            device const T *wr = wbase + ulong(c0 + br) * ulong(k) + ulong(k0 + bc);
            if (k0 + bc + 4u <= k) {
                auto v = bm_load4(wr, k);
                bs[bc][br] = v.x;
                bs[bc + 1u][br] = v.y;
                bs[bc + 2u][br] = v.z;
                bs[bc + 3u][br] = v.w;
            } else {
                for (uint t = 0u; t < 4u; t++) {
                    bs[bc + t][br] = (k0 + bc + t < k) ? wr[t] : T(0);
                }
            }
        } else {
            bs[bc][br] = T(0);
            bs[bc + 1u][br] = T(0);
            bs[bc + 2u][br] = T(0);
            bs[bc + 3u][br] = T(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BM_TK; kk += 8u) {
            simdgroup_matrix<T, 8, 8> ta0, ta1, tb0, tb1;
            simdgroup_load(ta0, &as[sr][kk], BM_AS);
            simdgroup_load(ta1, &as[sr + 8u][kk], BM_AS);
            simdgroup_load(tb0, &bs[kk][sc], BM_BS);
            simdgroup_load(tb1, &bs[kk][sc + 8u], BM_BS);
            simdgroup_multiply_accumulate(acc[0][0], ta0, tb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ta0, tb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ta1, tb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ta1, tb1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device T *obase = out + ulong(b) * ulong(m) * ulong(n);
    if (bm_try_direct(acc, obase, r0, c0, m, n, sr, sc)) return;
    simdgroup_store(acc[0][0], &cs[sr][sc], BM_TILE);
    simdgroup_store(acc[0][1], &cs[sr][sc + 8u], BM_TILE);
    simdgroup_store(acc[1][0], &cs[sr + 8u][sc], BM_TILE);
    simdgroup_store(acc[1][1], &cs[sr + 8u][sc + 8u], BM_TILE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BM_TILE * BM_TILE; i += BM_THREADS) {
        uint r = i / BM_TILE;
        uint c = i % BM_TILE;
        if (r0 + r < m && c0 + c < n) {
            bm_write_elem(&obase[ulong(r0 + r) * ulong(n) + ulong(c0 + c)], cs[r][c]);
        }
    }
}

#define BM_MMA_ENTRY(NAME, T) \
kernel void NAME( \
    device const T *x [[buffer(0)]], \
    device const T *w [[buffer(1)]], \
    device T *out [[buffer(2)]], \
    constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], \
    constant uint &k [[buffer(5)]], \
    constant uint &x_div [[buffer(6)]], \
    constant uint &batches [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup T as[BM_TILE][BM_AS]; \
    threadgroup T bs[BM_TK][BM_BS]; \
    threadgroup float cs[BM_TILE][BM_TILE]; \
    bm_mma_body<T>(x, w, out, m, n, k, x_div, batches, tg, tid, as, bs, cs); \
}

BM_MMA_ENTRY(bm_mma_f32, float)
BM_MMA_ENTRY(bm_mma_f16, half)
