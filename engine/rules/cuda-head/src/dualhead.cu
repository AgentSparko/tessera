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
#define DH_MMA_BLK(W) ((DH_THREADS * (W) <= 1024u) ? (W) : ((1024u / DH_THREADS) > 0u ? (1024u / DH_THREADS) : 1u))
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

// Rounds a non-negative float strictly up to BF16 (NaN/Inf -> +Inf).
TESSERA_FN u16 dh_bf16_ceil(float v) {
    u32 b = __float_as_uint(v);
    if ((b & 0x7fffffffu) == 0u) return 0u;
    if ((b & 0x7f800000u) == 0x7f800000u) return 0x7f80u;
    u32 hi = (b + 0xffffu) >> 16u;
    return u16(hi > 0x7f80u ? 0x7f80u : hi);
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

TESSERA_FN float dh_bf16_load(u16 h) { return __uint_as_float(u32(h) << 16u); }

// Computes per-group input norms and initializes tile floors.
template <u32 MAX_R>
TESSERA_FN void dh_screen_norms(
    const u8* x, u32 x_bf16, u32 rows, u32 n, u32 groups, bool cert, u16* xn, float* l1,
    float* floors, u32* floor_at) {
    for (u32 t = threadIdx.x; t < MAX_R; t += DH_THREADS) l1[t] = 0.0f;
    prim::block_sync();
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
        float nv = m > 0.0f ? (tiny ? -dh_neg_inf() : m * sqrtf(ss) * 1.0001f) : 0.0f;
        xn[t] = dh_bf16_ceil(nv);
        atomicAdd(l1 + t / groups, a1);
    }
    for (u32 t = threadIdx.x; t < MAX_R * DH_WARPS; t += DH_THREADS) {
        floors[t] = dh_neg_inf(), floor_at[t] = n;
    }
    prim::block_sync();
}

// Writes one screened output element and updates a floor.
template <bool SPLIT_AB>
TESSERA_FN void dh_emit_screen(
    u32* out, u32 rows, u32 n, u32 k, u32 r, u32 vi, float a, float b, bool cert, bool wide,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2, float& bv, u32& bi) {
    u64 idx = u64(r) * n + vi;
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
    if (pairs != 0u) {
        float fv = (SPLIT_AB || cert) ? a : dh_post(a, s0, s1, use_tanh, s2);
        dh_better(fv, vi, bv, bi);
    }
}

// Reduces block floors and copies inputs for split screens.
template <bool SPLIT_AB, u32 MAX_R>
TESSERA_FN void dh_screen_finish(
    const u8* x, u32 x_bf16, u32* out, u32 rows, u32 n, u32 k, u32 pairs, const float* floors,
    const u32* floor_at) {
    prim::block_sync();
    for (u32 r = threadIdx.x; r < rows && pairs != 0u; r += DH_THREADS) {
        float f = dh_neg_inf();
        u32 fi = n;
        for (u32 j = r; j < DH_WARPS * MAX_R; j += MAX_R) {
            dh_better(floors[j], floor_at[j], f, fi);
        }
        u64 base = SPLIT_AB ? (u64(rows) * k + u64(2u) * rows * n) : u64(rows) * n;
        u64 at = base + (u64(r) * gridDim.x + blockIdx.x) * 2u;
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

// Unpacks two biased int4 nibbles to packed bf16x2.
TESSERA_FN u32 dh_nib_bf16(u32 byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p = ((byte & 0x0Fu) | ((byte & 0xF0u) << 12u)) | 0x43004300u;
    u32 out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(p), "r"(0x43084308u));
    return out;
#else
    u32 lo = __float_as_uint(float(int(byte & 0x0Fu) - 8)) >> 16u;
    u32 hi = __float_as_uint(float(int((byte >> 4u) & 0x0Fu) - 8)) & 0xFFFF0000u;
    return lo | hi;
#endif
}

TESSERA_FN u64 dh_evict_pol() {
    u64 pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN u32 dh_ld_u32(const u8* p, u64 pol) {
    u32 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    v = __ldg(reinterpret_cast<const u32*>(p));
#endif
    return v;
}

}  // namespace

// INT4 logits and bounds, plus best-INT4 pairs if `pairs`.
template <bool SPLIT_AB>
TESSERA_FN void dh_screen_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    extern __shared__ u16 xn[];
    __shared__ float floors[DH_MASK * DH_WARPS];
    __shared__ u32 floor_at[DH_MASK * DH_WARPS];
    __shared__ float l1[DH_MASK];
    u32 groups = k >> 5u;
    // INT4 logits alone certify nothing: no norms, no floors.
    bool cert = step > 0.0f;
    dh_screen_norms<DH_MASK>(x, x_bf16, rows, n, groups, cert, xn, l1, floors, floor_at);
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
                        float norm = own ? dh_bf16_load(xn[(r0 + r) * groups + (e >> 5u)]) : 0.0f;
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
                    u32 at = warp * DH_MASK + r0 + r;
                    dh_emit_screen<SPLIT_AB>(
                        out, rows, n, k, r0 + r, i0 + v, a, b, cert, wide, pairs, s0, s1, use_tanh,
                        s2, floors[at], floor_at[at]);
                }
            }
        }
    }
    dh_screen_finish<SPLIT_AB, DH_MASK>(
        x, x_bf16, out, rows, n, k, pairs, floors, floor_at);
}

// Tensor-core m16n8k16 BF16 INT4 screen with coalesced warp-SMEM weight staging.
template <bool SPLIT_AB, u32 MR>
TESSERA_FN void dh_mma_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && DH_WARPS <= 16
    constexpr u32 MAX_R = MR * 16u;
    extern __shared__ u16 xn[];
    __shared__ float floors[MAX_R * DH_WARPS];
    __shared__ u32 floor_at[MAX_R * DH_WARPS];
    __shared__ float l1[MAX_R];
    // Staged per-warp chunk: 8 rows, padded against bank conflicts.
    __shared__ u32 ws_code[DH_WARPS][8][33];
    __shared__ u32 ws_meta[DH_WARPS][8][7];
    u32 groups = k >> 5u;
    bool cert = step > 0.0f;
    dh_screen_norms<MAX_R>(x, x_bf16, rows, n, groups, cert, xn, l1, floors, floor_at);
    const u8* recs = w + DH_HEAD;
    float wmax = reinterpret_cast<const float*>(w)[2];
    u32 chunks = k >> 8u, k2 = k >> 1u;
    const u32* x2 = reinterpret_cast<const u32*>(x);
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 g = lane >> 2u, t4 = lane & 3u, sh = t4 * 8u;
    u32 mr = lane >> 3u, mo = lane & 7u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    u64 pol = dh_evict_pol();
    u32 (*wc)[33] = ws_code[warp];
    u32 (*wm)[7] = ws_meta[warp];
    for (u32 i0 = blockIdx.x * u32(DH_TILE) + warp * 8u; i0 < last; i0 += DH_WARPS * 8u) {
        float acc[MR][4] = {}, bnd[MR][4] = {};
        for (u32 ch = 0u; ch < chunks; ch++) {
#pragma unroll
            for (u32 vr = 0u; vr < 8u; vr++) {
                const u8* rv = recs + (u64(min(i0 + vr, last - 1u)) * chunks + ch) * 152u;
                wc[vr][lane] = dh_ld_u32(rv + lane * 4u, pol);
            }
            if (mo < 6u) {
                const u8* rv0 = recs + (u64(min(i0 + mr, last - 1u)) * chunks + ch) * 152u;
                const u8* rv1 = recs + (u64(min(i0 + mr + 4u, last - 1u)) * chunks + ch) * 152u;
                wm[mr][mo] = dh_ld_u32(rv0 + 128u + mo * 4u, pol);
                wm[mr + 4u][mo] = dh_ld_u32(rv1 + 128u + mo * 4u, pol);
            }
            __syncwarp();
            for (u32 sg = 0u; sg < 8u; sg++) {
                u32 w0 = wc[g][sg * 4u + 0u];
                u32 w1 = wc[g][sg * 4u + 1u];
                u32 w2 = wc[g][sg * 4u + 2u];
                u32 w3 = wc[g][sg * 4u + 3u];
                u32 blo[2] = {dh_nib_bf16((w0 >> sh) & 0xFFu), dh_nib_bf16((w1 >> sh) & 0xFFu)};
                u32 bhi[2] = {dh_nib_bf16((w2 >> sh) & 0xFFu), dh_nib_bf16((w3 >> sh) & 0xFFu)};
                u32 sw0 = wm[t4 * 2u][sg >> 1u];
                u32 sw1 = wm[t4 * 2u + 1u][sg >> 1u];
                u32 s_sh = (sg & 1u) * 16u;
                float sc0 = mma::f16_to_f32((sw0 >> s_sh) & 0xFFFFu);
                float sc1 = mma::f16_to_f32((sw1 >> s_sh) & 0xFFFFu);
                float u0 = 0.0f, u1 = 0.0f;
                if (cert) {
                    u32 ew0 = wm[t4 * 2u][4u + (sg >> 2u)];
                    u32 ew1 = wm[t4 * 2u + 1u][4u + (sg >> 2u)];
                    u32 e_sh = (sg & 3u) * 8u;
                    u0 = fmaxf(fabsf(sc0), DH_MIN_SCALE) *
                         fmaf(float((ew0 >> e_sh) & 0xFFu), step, slack);
                    u1 = fmaxf(fabsf(sc1), DH_MIN_SCALE) *
                         fmaf(float((ew1 >> e_sh) & 0xFFu), step, slack);
                }
                u32 gabs = ch * 8u + sg;
                u32 kk = gabs * 16u;
#pragma unroll
                for (u32 m = 0u; m < MR; m++) {
                    u32 ra = m * 16u + g, rb = ra + 8u;
                    bool oa = ra < rows, ob = rb < rows;
                    const u32* pa = x2 + u64(ra) * k2 + kk + t4;
                    const u32* pb = x2 + u64(rb) * k2 + kk + t4;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        u32 alo[4] = {
                            oa ? __ldg(pa) : 0u,
                            ob ? __ldg(pb) : 0u,
                            oa ? __ldg(pa + 4u) : 0u,
                            ob ? __ldg(pb + 4u) : 0u,
                        };
                        mma::mma_bf16_m16n8k16(d, alo, blo);
                    }
                    {
                        u32 ahi[4] = {
                            oa ? __ldg(pa + 8u) : 0u,
                            ob ? __ldg(pb + 8u) : 0u,
                            oa ? __ldg(pa + 12u) : 0u,
                            ob ? __ldg(pb + 12u) : 0u,
                        };
                        mma::mma_bf16_m16n8k16(d, ahi, bhi);
                    }
                    acc[m][0] = fmaf(sc0, d[0], acc[m][0]);
                    acc[m][1] = fmaf(sc1, d[1], acc[m][1]);
                    acc[m][2] = fmaf(sc0, d[2], acc[m][2]);
                    acc[m][3] = fmaf(sc1, d[3], acc[m][3]);
                    if (cert) {
                        float n0 = oa ? dh_bf16_load(xn[ra * groups + gabs]) : 0.0f;
                        float n1 = ob ? dh_bf16_load(xn[rb * groups + gabs]) : 0.0f;
                        bnd[m][0] = fmaf(u0, n0, bnd[m][0]);
                        bnd[m][1] = fmaf(u1, n0, bnd[m][1]);
                        bnd[m][2] = fmaf(u0, n1, bnd[m][2]);
                        bnd[m][3] = fmaf(u1, n1, bnd[m][3]);
                    }
                }
            }
            __syncwarp();
        }
        float sub_term = cert ? ldexpf(k, -140) : 0.0f;
#pragma unroll
        for (u32 m = 0u; m < MR; m++) {
#pragma unroll
            for (u32 h = 0u; h < 2u; h++) {
                u32 r = m * 16u + g + h * 8u;
                float fv = dh_neg_inf();
                u32 fi = n;
                if (r < rows) {
                    bool wide = cert && !(l1[r] * wmax * 1.01f <= 0x1p126f);
#pragma unroll
                    for (u32 c = 0u; c < 2u; c++) {
                        u32 vi = i0 + t4 * 2u + c;
                        if (vi >= last) continue;
                        dh_emit_screen<SPLIT_AB>(
                            out, rows, n, k, r, vi, acc[m][h * 2u + c],
                            bnd[m][h * 2u + c] + sub_term, cert, wide, pairs, s0, s1, use_tanh, s2,
                            fv, fi);
                    }
                }
                if (pairs != 0u) {
                    for (u32 d = 2u; d > 0u; d >>= 1u) {
                        float ov = __shfl_xor_sync(0xffffffffu, fv, d);
                        u32 oi = __shfl_xor_sync(0xffffffffu, fi, d);
                        dh_better(ov, oi, fv, fi);
                    }
                    if (t4 == 0u && r < rows) {
                        dh_better(fv, fi, floors[warp * MAX_R + r], floor_at[warp * MAX_R + r]);
                    }
                }
            }
        }
    }
    dh_screen_finish<SPLIT_AB, MAX_R>(x, x_bf16, out, rows, n, k, pairs, floors, floor_at);
#else
    dh_screen_body<SPLIT_AB>(x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);
#endif
}

// Defines paired plain and split-bound screen entry points.
#define DH_SCREEN_PAIR(NAME, AB_NAME, BODY, ...)                                                   \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void NAME(                                \
        const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step,        \
        float slack, u32 pairs, float s0, float s1, u32 use_tanh, float s2) {                      \
        BODY(false, x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);      \
    }                                                                                              \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void AB_NAME(                             \
        const u8* x, const u8* w, const u16* /*bf16*/, u32* out, u32 rows, u32 n, u32 k,           \
        u32 x_bf16, float step, float slack, u32 pairs) {                                          \
        BODY(true, x, w, out, rows, n, k, x_bf16, step, slack, pairs, 1.0f, 1.0f, 0u, 1.0f);       \
    }

#define DH_CALL_SCALAR(S, ...) dh_screen_body<S>(__VA_ARGS__)
#define DH_CALL_MMA1(S, ...) dh_mma_body<S, 1u>(__VA_ARGS__)
#define DH_CALL_MMA2(S, ...) dh_mma_body<S, 2u>(__VA_ARGS__)

DH_SCREEN_PAIR(dh_screen, dh_screen_ab, DH_CALL_SCALAR, DH_THREADS)
DH_SCREEN_PAIR(dh_screen_mma, dh_screen_ab_mma, DH_CALL_MMA1, DH_THREADS, DH_MMA_BLK(4))
DH_SCREEN_PAIR(dh_screen_mma2, dh_screen_ab_mma2, DH_CALL_MMA2, DH_THREADS, DH_MMA_BLK(3))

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
    for (u32 r = lane; r < DH_MASK; r += 32u) bv[r] = dh_neg_inf(), bi[r] = n;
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
    for (u32 r = threadIdx.x; r < rows; r += DH_THREADS) {
        float v = dh_neg_inf();
        u32 b = n;
        for (u32 j = r; j < DH_WARPS * DH_MASK; j += DH_MASK) dh_better(sv[j], si[j], v, b);
        u64 at = (u64(r) * gridDim.x + blockIdx.x) * 2u;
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
