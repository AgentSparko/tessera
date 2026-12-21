// Exact BF16 head argmax, screened by an INT4_G32 copy.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DH_THREADS = DH_WARPS * 32u;
constexpr u32 DH_FIN_THREADS = DH_FIN_WARPS * 32u;
// Rows share one `u32` candidate mask.
constexpr u32 DH_MASK = 32u;
// The records' head: the count, then the largest BF16 magnitude.
constexpr u32 DH_HEAD = 16u;
constexpr float DH_MIN_SCALE = 1.0f / 4194304.0f;

TESSERA_FN float dh_neg_inf() { return __uint_as_float(0xff800000u); }

TESSERA_FN float dh_warp_sum(float v) {
    for (u32 d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// NaN and -inf never win, as in the plain argmax.
TESSERA_FN void dh_better(float v, u32 i, float& bv, u32& bi) {
    if (v > dh_neg_inf() && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

// Monotone post-matmul scaling and clamped softcap, matching `map.rs`.
TESSERA_FN float dh_post(float v, float s0, float s1, u32 use_tanh, float s2) {
    if (s0 != 1.0f) v *= s0;
    if (s1 != 1.0f) v *= s1;
    if (use_tanh != 0u) v = tanhf(fminf(fmaxf(v, -8.0f), 8.0f));
    if (s2 != 1.0f) v *= s2;
    return v;
}

// Folds (value, index) pairs across the warp, then the block.
template <u32 WARPS>
TESSERA_FN void dh_block_best(float& bv, u32& bi, float* sv, u32* si) {
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, d);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, d);
        dh_better(ov, oi, bv, bi);
    }
    u32 warp = threadIdx.x >> 5u;
    if ((threadIdx.x & 31u) == 0u) sv[warp] = bv, si[warp] = bi;
    prim::block_sync();
    for (u32 j = 0u; j < WARPS; j++) dh_better(sv[j], si[j], bv, bi);
}

// Eight inputs from element `at`.
TESSERA_FN void dh_x8(const u8* x, u32 x_bf16, u64 at, float (&v)[8]) {
    if (x_bf16 != 0u) {
        uint4 q = __ldg(reinterpret_cast<const uint4*>(x + at * 2u));
        u32 w[4] = {q.x, q.y, q.z, q.w};
        for (u32 j = 0u; j < 4u; j++) {
            v[2u * j] = __uint_as_float(w[j] << 16u);
            v[2u * j + 1u] = __uint_as_float(w[j] & 0xffff0000u);
        }
    } else {
        float4 a = __ldg(reinterpret_cast<const float4*>(x + at * 4u));
        float4 b = __ldg(reinterpret_cast<const float4*>(x + at * 4u + 16u));
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
        v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
}

// Row `i`'s dots, summed in fast_gemv's order.
template <u32 ROWS>
TESSERA_FN void dh_exact(
    const u16* w, const u8* x, u32 x_bf16, u32 rows, u32 rmask, u32 k, u32 i,
    float (&acc)[ROWS]) {
    const u16* wr = w + u64(i) * k;
#pragma unroll
    for (u32 r = 0u; r < ROWS; r++) acc[r] = 0.0f;
    for (u32 c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
        uint4 q[DH_UNROLL];
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) {
            if (c0 + c * 256u < k) q[c] = __ldg(reinterpret_cast<const uint4*>(wr + c0 + c * 256u));
        }
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) {
            u32 e = c0 + c * 256u;
            if (e >= k) break;
            u32 ws[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
            float wv[8];
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 h = ws[j >> 1u];
                wv[j] = __uint_as_float(j & 1u ? h & 0xffff0000u : h << 16u);
            }
#pragma unroll
            for (u32 r = 0u; r < ROWS; r++) {
                if constexpr (ROWS > 1u) {
                    if (r >= rows) break;
                    if (((rmask >> r) & 1u) == 0u) continue;
                }
                float xv[8];
                dh_x8(x, x_bf16, u64(r) * k + e, xv);
                // The decode GEMV's order: each four elements last to first.
#pragma unroll
                for (u32 q4 = 0u; q4 < 8u; q4 += 4u) {
#pragma unroll
                    for (u32 j = q4 + 3u; j + 1u > q4; j--) {
                        acc[r] = fmaf(wv[j], xv[j], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {
        if (ROWS == 1u || (r < rows && ((rmask >> r) & 1u) != 0u)) acc[r] = dh_warp_sum(acc[r]);
    }
}

TESSERA_FN float dh_exact_one(const u16* w, const u8* x, u32 x_bf16, u32 k, u32 i) {
    float acc[1];
    dh_exact<1u>(w, x, x_bf16, 1u, 1u, k, i, acc);
    return acc[0];
}

// Merges rank floors for row `r`, falling back on non-finite.
TESSERA_FN float dh_row_floor(const u32* floors, u32 r, u32 floor_ranks) {
    u64 base = u64(r) * floor_ranks;
    float f = __uint_as_float(floors[base]);
    bool ok = isfinite(f);
    for (u32 rk = 1u; rk < floor_ranks; rk++) {
        float fk = __uint_as_float(floors[base + rk]);
        if (!isfinite(fk)) {
            ok = false;
        } else if (ok) {
            f = fmaxf(f, fk);
        }
    }
    return ok ? f : dh_neg_inf();
}

}  // namespace

// INT4 logits and bounds, plus best-INT4 pairs if `pairs`.
template <bool SPLIT_AB>
TESSERA_FN void dh_screen_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    extern __shared__ float xn[];
    __shared__ float floors[DH_MASK * DH_WARPS];
    __shared__ u32 floor_at[DH_MASK * DH_WARPS];
    __shared__ float l1[DH_MASK];
    u32 groups = k >> 5u;
    if (threadIdx.x < DH_MASK) l1[threadIdx.x] = 0.0f;
    prim::block_sync();
    // INT4 logits alone certify nothing: no norms, no floors.
    bool cert = step > 0.0f;
    for (u32 t = threadIdx.x; cert && t < rows * groups; t += DH_THREADS) {
        // Scaled by the largest input so squares stay in range.
        float xv[8], m = 0.0f, ss = 0.0f, a1 = 0.0f;
        for (u32 h = 0u; h < 8u; h++) {
            dh_x8(x, x_bf16, u64(t) * 32u + (h & 3u) * 8u, xv);
            for (u32 j = 0u; j < 8u; j++) {
                float y = h < 4u ? 0.0f : xv[j] / m;
                m = h < 4u ? fmaxf(m, fabsf(xv[j])) : m, ss = fmaf(y, y, ss);
                a1 += h < 4u ? fabsf(xv[j]) : 0.0f;
            }
        }
        // A norm near the subnormal range certifies nothing.
        bool tiny = m < 0x1p-100f;
        xn[t] = m > 0.0f ? (tiny ? -dh_neg_inf() : m * sqrtf(ss) * 1.0001f) : 0.0f;
        atomicAdd(l1 + t / groups, a1);
    }
    for (u32 t = threadIdx.x; t < DH_MASK * DH_WARPS; t += DH_THREADS) floors[t] = dh_neg_inf(), floor_at[t] = n;
    prim::block_sync();
    // Per 256 elements: 128 code bytes, 8 scales, 8 errors.
    const u8* recs = w + DH_HEAD;
    // Exact dots may overflow past this envelope: rescore every row.
    float wmax = reinterpret_cast<const float*>(w)[2];
    u32 chunks = k >> 8u;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    // Each warp takes DH_VROWS weight rows over one input load.
    for (u32 i0 = blockIdx.x * u32(DH_TILE) + warp * DH_VROWS; i0 < last; i0 += DH_WARPS * DH_VROWS) {
        for (u32 r0 = 0u; r0 < rows; r0 += DH_ROWS) {
            float acc[DH_VROWS][DH_ROWS] = {}, bnd[DH_VROWS][DH_ROWS] = {};
            for (u32 c0 = lane * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
                u32 word[DH_VROWS][DH_UNROLL], half[DH_VROWS][DH_UNROLL], err[DH_VROWS][DH_UNROLL];
#pragma unroll
                for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                    for (u32 c = 0u; c < DH_UNROLL; c++) {
                        u32 ch = (c0 >> 8u) + c;
                        if (ch >= chunks) break;
                        const u8* rec = recs + (u64(min(i0 + v, last - 1u)) * chunks + ch) * 152u;
                        word[v][c] = __ldg(reinterpret_cast<const u32*>(rec + lane * 4u));
                        half[v][c] = __ldg(reinterpret_cast<const u16*>(rec + 128u) + (lane >> 2u));
                        err[v][c] = (lane & 3u) == 0u ? __ldg(rec + 144u + (lane >> 2u)) : 0u;
                    }
                }
#pragma unroll
                for (u32 c = 0u; c < DH_UNROLL; c++) {
                    u32 e = c0 + c * 256u;
                    if (e >= k) break;
#pragma unroll
                    for (u32 r = 0u; r < DH_ROWS; r++) {
                        if (r0 + r >= rows) break;
                        float xv[8];
                        dh_x8(x, x_bf16, u64(r0 + r) * k + e, xv);
                        bool own = cert && (lane & 3u) == 0u;
                        float norm = own ? xn[(r0 + r) * groups + (e >> 5u)] : 0.0f;
#pragma unroll
                        for (u32 v = 0u; v < DH_VROWS; v++) {
                            float s = mma::f16_to_f32(half[v][c]), d = 0.0f;
                            float unit = fmaxf(fabsf(s), DH_MIN_SCALE) * fmaf(float(err[v][c]), step, slack);
#pragma unroll
                            for (u32 j = 0u; j < 8u; j++) {
                                d = fmaf(float(int((word[v][c] >> (4u * j)) & 15u) - 8), xv[j], d);
                            }
                            acc[v][r] = fmaf(s, d, acc[v][r]);
                            bnd[v][r] = fmaf(unit, norm, bnd[v][r]);
                        }
                    }
                }
            }
#pragma unroll
            for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                for (u32 r = 0u; r < DH_ROWS; r++) {
                    if (r0 + r >= rows || i0 + v >= last) break;
                    // The absolute term covers subnormal rounding in both dots.
                    float b = dh_warp_sum(bnd[v][r]) + (cert ? ldexpf(k, -140) : 0.0f);
                    float a = dh_warp_sum(acc[v][r]);
                    if (lane != 0u) continue;
                    bool wide = cert && !(l1[r0 + r] * wmax * 1.01f <= 0x1p126f);
                    u64 idx = u64(r0 + r) * n + i0 + v;
                    if (SPLIT_AB) {
                        u64 a_off = u64(rows) * k;
                        out[a_off + idx] = __float_as_uint(a);
                        out[a_off + u64(rows) * n + idx] = __float_as_uint(wide ? -dh_neg_inf() : b);
                    } else {
                        float hi = a + b;
                        bool bad_hi = wide || (cert && !isfinite(hi));
                        float u = dh_post(hi, s0, s1, use_tanh, s2);
                        if (cert && use_tanh != 0u) u += fmaf(fabsf(u), 1e-6f, 0x1p-126f);
                        out[idx] = __float_as_uint(bad_hi ? -dh_neg_inf() : u);
                    }
                    u32 at = warp * DH_MASK + r0 + r;
                    if (pairs != 0u) {
                        float fv = (SPLIT_AB || cert) ? a : dh_post(a, s0, s1, use_tanh, s2);
                        dh_better(fv, i0 + v, floors[at], floor_at[at]);
                    }
                }
            }
        }
    }
    prim::block_sync();
    if (threadIdx.x < rows && pairs != 0u) {
        float f = dh_neg_inf();
        u32 fi = n;
        for (u32 j = threadIdx.x; j < DH_WARPS * DH_MASK; j += DH_MASK) dh_better(floors[j], floor_at[j], f, fi);
        u64 base = SPLIT_AB ? (u64(rows) * k + u64(2u) * rows * n) : u64(rows) * n;
        u64 at = base + (u64(threadIdx.x) * gridDim.x + blockIdx.x) * 2u;
        out[at] = __float_as_uint(f);
        out[at + 1u] = fi;
    }
    if (SPLIT_AB && blockIdx.x == 0u) {
        for (u32 r = 0u; r < rows; r++) {
            for (u32 j = threadIdx.x * 8u; j < k; j += DH_THREADS * 8u) {
                float xv[8];
                dh_x8(x, x_bf16, u64(r) * k + j, xv);
#pragma unroll
                for (u32 c = 0u; c < 8u; c++) {
                    out[u64(r) * k + j + c] = __float_as_uint(xv[c]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(DH_THREADS) void dh_screen(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    dh_screen_body<false>(x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);
}

// Split INT4 logits and error bounds, keeping BF16 rows bound.
extern "C" __global__ __launch_bounds__(DH_THREADS) void dh_screen_ab(
    const u8* x, const u8* w, const u16* /*bf16*/, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16,
    float step, float slack, u32 pairs) {
    dh_screen_body<true>(x, w, out, rows, n, k, x_bf16, step, slack, pairs, 1.0f, 1.0f, 0u, 1.0f);
}

// Rescore: exact BF16 logits of candidates, best pair per tile.
extern "C" __global__ __launch_bounds__(DH_THREADS) void dh_rescore(
    const u8* x, const u16* w, const u32* screen, const u32* floors, u32* pairs, u32 rows, u32 n,
    u32 k, u32 x_bf16, float s0, float s1, u32 use_tanh, float s2, u32 floor_ranks) {
    __shared__ float sv[DH_MASK * DH_WARPS];
    __shared__ u32 si[DH_MASK * DH_WARPS];
    __shared__ float row_f[DH_MASK];
    if (threadIdx.x < rows) row_f[threadIdx.x] = dh_row_floor(floors, threadIdx.x, floor_ranks);
    prim::block_sync();
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    float* bv = sv + warp * DH_MASK;
    u32* bi = si + warp * DH_MASK;
    bv[lane] = dh_neg_inf(), bi[lane] = n;
    __syncwarp();
    u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
    for (u32 g = blockIdx.x * u32(DH_TILE) + warp * 32u; g < last; g += DH_WARPS * 32u) {
        u32 want = 0u;
        for (u32 r = 0u; r < rows; r++) {
            // A non-finite bound or floor certifies nothing: rescore.
            float u = g + lane < last ? __uint_as_float(screen[u64(r) * n + g + lane]) : 0.0f;
            float f = row_f[r];
            want |= u32(g + lane < last && (!(u < f) || !isfinite(u) || !isfinite(f))) << r;
        }
        for (u32 any = __ballot_sync(0xffffffffu, want != 0u); any != 0u; any &= any - 1u) {
            u32 j = __ffs(any) - 1u;
            u32 rmask = __shfl_sync(0xffffffffu, want, j);
            for (u32 r0 = 0u; r0 < rows; r0 += DH_ROWS) {
                u32 sub = (rmask >> r0) & (DH_ROWS >= 32u ? ~0u : (1u << DH_ROWS) - 1u);
                if (sub == 0u) continue;
                float acc[DH_ROWS];
                dh_exact(w, x + r0 * xr, x_bf16, min(rows - r0, u32(DH_ROWS)), sub, k, g + j, acc);
                for (u32 r = 0u; r < DH_ROWS && r0 + r < rows && lane == 0u; r++) {
                    if ((sub >> r) & 1u) {
                        dh_better(dh_post(acc[r], s0, s1, use_tanh, s2), g + j, bv[r0 + r], bi[r0 + r]);
                    }
                }
            }
        }
    }
    prim::block_sync();
    if (threadIdx.x < rows) {
        float v = dh_neg_inf();
        u32 b = n;
        for (u32 j = threadIdx.x; j < DH_WARPS * DH_MASK; j += DH_MASK) dh_better(sv[j], si[j], v, b);
        u64 at = (u64(threadIdx.x) * gridDim.x + blockIdx.x) * 2u;
        pairs[at] = __float_as_uint(v);
        pairs[at + 1u] = b;
    }
}

// Seed: exact BF16 floor from the best INT4 row.
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_seed(
    const u8* x, const u16* w, const u32* pairs, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16,
    u32 tiles, u32 skip, float s0, float s1, u32 use_tanh, float s2) {
    __shared__ float sv[DH_FIN_WARPS];
    __shared__ u32 si[DH_FIN_WARPS];
    u32 r = blockIdx.x;
    float bv = dh_neg_inf();
    u32 bi = n;
    const u32* p = pairs + skip + u64(r) * tiles * 2u;
    for (u32 t = threadIdx.x; t < tiles; t += DH_FIN_THREADS) {
        dh_better(__uint_as_float(p[2u * t]), p[2u * t + 1u], bv, bi);
    }
    dh_block_best<DH_FIN_WARPS>(bv, bi, sv, si);
    float floor = dh_neg_inf();
    if (bi < n && (threadIdx.x >> 5u) == 0u) {
        u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
        floor = dh_post(dh_exact_one(w, x + u64(r) * xr, x_bf16, k, bi), s0, s1, use_tanh, s2);
    }
    if (threadIdx.x == 0u) out[r] = __float_as_uint(floor);
}

// Fold: row best as value, global id, or pair.
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_fold(
    const u32* pairs, u32* out, u32 rows, u32 n, u32 tiles, u32 skip, u32 values, u32 first,
    u32 whole) {
    __shared__ float sv[DH_FIN_WARPS];
    __shared__ u32 si[DH_FIN_WARPS];
    u32 r = blockIdx.x;
    float bv = dh_neg_inf();
    u32 bi = n;
    const u32* p = pairs + skip + u64(r) * tiles * 2u;
    for (u32 t = threadIdx.x; t < tiles; t += DH_FIN_THREADS) {
        dh_better(__uint_as_float(p[2u * t]), p[2u * t + 1u], bv, bi);
    }
    dh_block_best<DH_FIN_WARPS>(bv, bi, sv, si);
    if (threadIdx.x == 0u) {
        u32 id = bi < n ? first + bi : whole;
        if (values == 2u) {
            out[2u * r] = __float_as_uint(bv);
            out[2u * r + 1u] = id;
        } else {
            out[r] = values != 0u ? __float_as_uint(bv) : id;
        }
    }
}

#endif
