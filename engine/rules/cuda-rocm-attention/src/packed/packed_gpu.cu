// Packed varlen FlashAttention-2 kernels for CUDA and ROCm.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "rocm_flash.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

constexpr float FA2_NEG_INF = -1e30f;
constexpr float FA2_MASK_CUT = -1e20f;
constexpr float FA2_LOG2E = 1.4426950408889634f;

TESSERA_FN float fmax_fast(float a, float b) {
#if defined(TESSERA_CUDA)
    return fmaxf(a, b);
#else
    return a > b ? a : b;
#endif
}
TESSERA_FN u32 umin_u32(u32 a, u32 b) { return a < b ? a : b; }
TESSERA_FN u32 umax_u32(u32 a, u32 b) { return a > b ? a : b; }

#ifdef FA2_X_BF16
using Fa2In = u16;
#else
using Fa2In = float;
#endif
#ifdef FA2_Y_BF16
using Fa2Out = u16;
#else
using Fa2Out = float;
#endif

#if defined(TESSERA_CUDA)

TESSERA_FN float exp2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
TESSERA_FN u32 shfl_xor_u32(u32 v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }

TESSERA_FN u32 pack_mma_x2(float lo, float hi) {
#ifdef FA2_X_BF16
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}

TESSERA_FN u32 load_q_mma(const Fa2In* p, float sc) {
#ifdef FA2_X_BF16
    u32 h = *reinterpret_cast<const u32*>(p);
    float lo = __uint_as_float(h << 16u) * sc;
    float hi = __uint_as_float(h & 0xffff0000u) * sc;
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    float2 v = *reinterpret_cast<const float2*>(p);
    return prim::to_fp16x2(v.x * sc, v.y * sc);
#endif
}

TESSERA_FN void store_o_pair(Fa2Out* p, float a, float b) {
#ifdef FA2_Y_BF16
    *reinterpret_cast<u32*>(p) = mma::f32x2_to_bf16x2(a, b);
#else
    *reinterpret_cast<float2*>(p) = make_float2(a, b);
#endif
}

TESSERA_FN void mma_packed(float d[4], const u32 a[4], const u32 b[2]) {
#ifdef FA2_X_BF16
    mma::mma_staged_m16n8k16(d, a, b);
#else
    mma::mma_m16n8k16(d, a, b);
#endif
}

TESSERA_FN void fa2_cp_async16(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst) =
        bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

TESSERA_FN void fa2_cp_commit() {
#if defined(FA2_X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

TESSERA_FN void fa2_cp_wait0() {
#if defined(FA2_X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <u32 HPAD>
TESSERA_FN u32 fa2_swiz(u32 row, u32 col) {
    return ((HPAD & (HPAD - 1u)) == 0u && HPAD >= 64u) ? (col ^ ((row & 7u) << 3u))
                                                        : (col ^ (((row >> 2u) & 1u) << 3u));
}

#else

using v8f = flash_f32x8;
using f16_frag = flash_frag;

TESSERA_FN u32 shfl_xor_u32(u32 v, int mask) { return prim::wave_xor_u32(v, static_cast<u32>(mask)); }

#ifdef FA2_X_BF16
using Fa2Vec = uint4;
constexpr bool FA2_BF16_X = true;
#else
using Fa2Vec = float4;
constexpr bool FA2_BF16_X = false;
#endif

TESSERA_FN u32 bf16x2_to_f16x2(u32 b) {
    return flash_pack_f16(__uint_as_float(b << 16u), __uint_as_float(b & 0xffff0000u));
}

// Loads one WMMA f16 fragment from two 8-element LDS slices.
TESSERA_FN f16_frag rocm_lds_frag(const _Float16* p0, const _Float16* p1, u32 lane) {
#if defined(__GFX12__)
    return __builtin_bit_cast(
        f16_frag, *reinterpret_cast<const flash_u32x4*>((lane < 16u) ? p0 : p1));
#else
    (void)lane;
    flash_u32x4 lo = *reinterpret_cast<const flash_u32x4*>(p0),
                hi = *reinterpret_cast<const flash_u32x4*>(p1);
    return __builtin_bit_cast(
        f16_frag, flash_u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
#endif
}

template <u32 HPAD, u32 BK>
struct rocm_kv_buf {
    _Float16 s_k[BK][HPAD + 8u];
    _Float16 s_vt[HPAD][BK];
};

template <u32 HPAD, u32 WARPS, u32 BK, bool DBUF>
struct rocm_smem {
    union {
        rocm_kv_buf<HPAD, BK> kv[DBUF ? 2u : 1u];
        struct {
            u32 s_from[WARPS * 16u], s_to[WARPS * 16u], s_wmin[WARPS], s_wmax[WARPS];
        } bnd;
    };
};

#endif

struct TileRange {
    u32 kv_start;
    u32 kv_end;
    u32 w_min_from;
    u32 w_max_from;
    u32 w_min_to;
    u32 w_max_to;
};

// Loads per-row bounds and computes warp and block KV spans.
template <u32 WARPS, u32 QPW>
TESSERA_FN void load_bounds(const u32* bounds, u32 seq_len, u32 s_from[WARPS * QPW * 16u],
                            u32 s_to[WARPS * QPW * 16u], u32 s_wmin[WARPS], u32 s_wmax[WARPS],
                            u32 q0, u32 m, u32 causal, u32 tid, u32 warp, u32 lane,
                            TileRange tr[QPW], u32& kv_start, u32& kv_end) {
    constexpr u32 BQ = WARPS * QPW * 16u;
    constexpr u32 NT = WARPS * 32u;
    for (u32 i = tid; i < BQ; i += NT) {
        u32 r = q0 + i;
        u32 f = 0u;
        u32 t = 0u;
        if (r < m) {
            u32 end;
            if (seq_len != 0u) {
                u32 s = r / seq_len;
                f = s * seq_len;
                end = f + seq_len;
            } else {
                f = bounds[u64(r) * 2u];
                end = bounds[u64(r) * 2u + 1u];
            }
            t = (causal != 0u && r + 1u < end) ? (r + 1u) : end;
            if (t > m) t = m;
            if (f > t) f = t;
        }
        s_from[i] = f;
        s_to[i] = t;
    }
    prim::block_sync();

    u32 w_lo = m;
    u32 w_hi = 0u;
#pragma unroll
    for (u32 qw = 0u; qw < QPW; qw++) {
        u32 qi = (warp * QPW + qw) * 16u + (lane & 15u);
        u32 rf = s_from[qi];
        u32 rt = s_to[qi];
        bool has = rf < rt;
        bool in_m = (q0 + qi) < m;
        u32 mn_f = has ? rf : m;
        u32 mx_t = has ? rt : 0u;
        u32 mx_f = in_m ? rf : 0u;
        u32 mn_t = in_m ? rt : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mn_f = umin_u32(mn_f, shfl_xor_u32(mn_f, off));
            mx_t = umax_u32(mx_t, shfl_xor_u32(mx_t, off));
            mx_f = umax_u32(mx_f, shfl_xor_u32(mx_f, off));
            mn_t = umin_u32(mn_t, shfl_xor_u32(mn_t, off));
        }
        tr[qw] = TileRange{0u, 0u, mn_f, mx_f, mn_t, mx_t};
        w_lo = umin_u32(w_lo, mn_f);
        w_hi = umax_u32(w_hi, mx_t);
    }

    if (lane == 0u) {
        s_wmin[warp] = w_lo;
        s_wmax[warp] = w_hi;
    }
    prim::block_sync();

    kv_start = s_wmin[0];
    kv_end = s_wmax[0];
#pragma unroll
    for (u32 w = 1u; w < WARPS; w++) {
        kv_start = umin_u32(kv_start, s_wmin[w]);
        kv_end = umax_u32(kv_end, s_wmax[w]);
    }
}

struct Fa2Tile {
    u32 hq, q0, hkv;
    float sc_l2;
    u32 kv_start, kv_end;
};

template <u32 BQ>
TESSERA_FN Fa2Tile fa2_tile_info(u32 m, u32 heads, u32 kv_heads, float scale, u32 causal) {
    u32 num_qt = (m + BQ - 1u) / BQ;
    u32 hq = blockIdx.x;
    u32 q_raw = blockIdx.y;
    if (causal == 0u && heads == kv_heads) {
        u32 lin = blockIdx.y * heads + blockIdx.x;
        hq = lin / num_qt;
        q_raw = lin - hq * num_qt;
    }
    u32 q_tile = (causal != 0u) ? (num_qt - 1u - q_raw) : q_raw;
    return Fa2Tile{hq, q_tile * BQ, hq / (heads / kv_heads), scale * FA2_LOG2E};
}

// Picks the block tile and loads its bounds.
template <u32 WARPS, u32 QPW>
TESSERA_FN Fa2Tile fa2_start(const u32* bounds, u32 seq_len, u32 s_from[WARPS * QPW * 16u],
                             u32 s_to[WARPS * QPW * 16u], u32 s_wmin[WARPS], u32 s_wmax[WARPS],
                             u32 m, u32 heads, u32 kv_heads, float scale, u32 causal, u32 tid,
                             u32 warp, u32 lane, TileRange tr[QPW]) {
    Fa2Tile tile = fa2_tile_info<WARPS * QPW * 16u>(m, heads, kv_heads, scale, causal);
    load_bounds<WARPS, QPW>(bounds, seq_len, s_from, s_to, s_wmin, s_wmax, tile.q0, m, causal, tid,
                            warp, lane, tr, tile.kv_start, tile.kv_end);
    return tile;
}

#if defined(TESSERA_CUDA)

template <u32 HPAD, u32 NT>
TESSERA_FN void fa2_stage_tile(u16 (&dst)[64][HPAD], const Fa2In* src, u32 k0, u32 kv_end,
                               u32 kv_stride, u32 kv_off, u32 hkv, u32 hd, u32 tid) {
    constexpr u32 CHUNKS = HPAD / 8u, TOTAL = 64u * CHUNKS, ITERS = (TOTAL + NT - 1u) / NT;
    u32 kt = umin_u32(64u, kv_end - k0);
    const Fa2In* base = src + u64(kv_off) + u64(hkv) * hd;
#pragma unroll
    for (u32 it = 0u; it < ITERS; it++) {
        u32 idx = tid + it * NT;
        if (idx < TOTAL) {
            u32 kr = idx / CHUNKS, kc = (idx - kr * CHUNKS) * 8u, sc = fa2_swiz<HPAD>(kr, kc);
#ifdef FA2_X_BF16
            u32 bytes = (kr < kt && kc < hd) ? 16u : 0u;
            fa2_cp_async16(&dst[kr][sc], bytes ? (base + u64(k0 + kr) * kv_stride + kc) : src, bytes);
#else
            if (kr < kt && kc < hd) {
                const float* p = base + u64(k0 + kr) * kv_stride + kc;
                float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
                *reinterpret_cast<uint4*>(&dst[kr][sc]) = make_uint4(
                    pack_mma_x2(v0.x, v0.y), pack_mma_x2(v0.z, v0.w),
                    pack_mma_x2(v1.x, v1.y), pack_mma_x2(v1.z, v1.w));
            } else {
                *reinterpret_cast<uint4*>(&dst[kr][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
#endif
        }
    }
}

template <u32 HPAD, u32 NT>
TESSERA_FN void fa2_stage_kv(u16 (&dk)[64][HPAD], u16 (&dv)[64][HPAD], const Fa2In* k, const Fa2In* v,
                             u32 k0, u32 kv_end, u32 k_stride, u32 k_off, u32 v_stride, u32 v_off,
                             u32 hkv, u32 hd, u32 tid) {
#ifdef FA2_X_BF16
    constexpr u32 CHUNKS = HPAD / 8u, TOTAL = 64u * CHUNKS, ITERS = (TOTAL + NT - 1u) / NT;
    u32 kt = umin_u32(64u, kv_end - k0);
    const u16* kb = k + u64(k_off) + u64(hkv) * hd + u64(k0) * k_stride;
    const u16* vb = v + u64(v_off) + u64(hkv) * hd + u64(k0) * v_stride;
    bool full = (kt == 64u && hd == HPAD && k_stride == v_stride);
#pragma unroll
    for (u32 it = 0u; it < ITERS; it++) {
        u32 idx = tid + it * NT;
        if (idx < TOTAL) {
            u32 kr = idx / CHUNKS, kc = (idx - kr * CHUNKS) * 8u, sc = fa2_swiz<HPAD>(kr, kc);
            if (full) {
                u64 off = u64(kr) * k_stride + kc;
                fa2_cp_async16(&dk[kr][sc], kb + off, 16u);
                fa2_cp_async16(&dv[kr][sc], vb + off, 16u);
            } else {
                u32 bytes = (kr < kt && kc < hd) ? 16u : 0u;
                fa2_cp_async16(&dk[kr][sc], bytes ? (kb + u64(kr) * k_stride + kc) : k, bytes);
                fa2_cp_async16(&dv[kr][sc], bytes ? (vb + u64(kr) * v_stride + kc) : v, bytes);
            }
        }
    }
#else
    (void)dk; (void)dv; (void)k; (void)v; (void)k0; (void)kv_end; (void)k_stride; (void)k_off; (void)v_stride; (void)v_off; (void)hkv; (void)hd; (void)tid;
#endif
}

template <u32 HPAD, u32 WARPS>
TESSERA_FN void fa2_cuda_run(const Fa2In* q, const Fa2In* k, const Fa2In* v, const u32* bounds,
                             u32 seq_len, Fa2Out* o, float scale, u32 m, u32 heads, u32 kv_heads,
                             u32 hd, u32 causal, u32 q_stride, u32 q_off, u32 k_stride, u32 k_off,
                             u32 v_stride, u32 v_off) {
    constexpr u32 BQ = WARPS * 16u, NT = WARPS * 32u, KS = HPAD / 16u, DT = HPAD / 8u;
#ifdef FA2_X_BF16
    constexpr bool DBUF = (HPAD <= 80u);
#else
    constexpr bool DBUF = false;
#endif
    __shared__ __align__(16) u16 s_k[DBUF ? 2u : 1u][64][HPAD], s_v[DBUF ? 2u : 1u][64][HPAD];
    __shared__ u32 s_from[BQ], s_to[BQ], s_wmin[WARPS], s_wmax[WARPS], s_wtr[WARPS][4], s_meta[4];

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    TileRange tr[1];
    Fa2Tile tile = fa2_start<WARPS, 1u>(bounds, seq_len, s_from, s_to, s_wmin, s_wmax, m, heads,
                                        kv_heads, scale, causal, tid, warp, lane, tr);
    if (lane == 0u) {
        s_wtr[warp][0] = tr[0].w_min_from; s_wtr[warp][1] = tr[0].w_max_from;
        s_wtr[warp][2] = tr[0].w_min_to;   s_wtr[warp][3] = tr[0].w_max_to;
    }
    if (tid == 0u) {
        s_meta[0] = tile.hq; s_meta[1] = tile.q0; s_meta[2] = tile.hkv; s_meta[3] = tile.kv_end;
    }
    u32 kv_start = tile.kv_start, kv_end = tile.kv_end;
    prim::block_sync();

    u32 q_frag[KS][4];
    {
        u32 r = lane >> 2u, c = (lane & 3u) << 1u;
        u32 q_row0 = tile.q0 + warp * 16u + r, q_row1 = q_row0 + 8u;
        const Fa2In* qp0 = (q_row0 < m) ? (q + u64(q_row0) * q_stride + q_off + u64(tile.hq) * hd) : nullptr;
        const Fa2In* qp1 = (q_row1 < m) ? (q + u64(q_row1) * q_stride + q_off + u64(tile.hq) * hd) : nullptr;
#pragma unroll
        for (u32 ks = 0u; ks < KS; ks++) {
            u32 col0 = ks * 16u + c, col1 = col0 + 8u;
            q_frag[ks][0] = (qp0 != nullptr && col0 < hd) ? load_q_mma(qp0 + col0, tile.sc_l2) : 0u;
            q_frag[ks][1] = (qp1 != nullptr && col0 < hd) ? load_q_mma(qp1 + col0, tile.sc_l2) : 0u;
            q_frag[ks][2] = (qp0 != nullptr && col1 < hd) ? load_q_mma(qp0 + col1, tile.sc_l2) : 0u;
            q_frag[ks][3] = (qp1 != nullptr && col1 < hd) ? load_q_mma(qp1 + col1, tile.sc_l2) : 0u;
        }
    }

    float o_acc[DT][4] = {};
    float m_max0 = FA2_NEG_INF, m_max1 = FA2_NEG_INF, l_sum0 = 0.0f, l_sum1 = 0.0f;
    if (kv_start < kv_end) {
        if constexpr (DBUF) {
            fa2_stage_kv<HPAD, NT>(s_k[0], s_v[0], k, v, kv_start, kv_end, k_stride, k_off,
                                   v_stride, v_off, s_meta[2], hd, tid);
        } else {
            fa2_stage_tile<HPAD, NT>(s_k[0], k, kv_start, kv_end, k_stride, k_off, s_meta[2], hd, tid);
        }
        fa2_cp_commit();
    }

    u32 buf = 0u;
    for (u32 k0 = kv_start; k0 < kv_end; k0 += 64u) {
        u32 next_k0 = k0 + 64u, hkv = s_meta[2], bi = DBUF ? buf : 0u;
        fa2_cp_wait0();
        prim::block_sync();
        if constexpr (DBUF) {
            if (next_k0 < kv_end) {
                fa2_stage_kv<HPAD, NT>(s_k[buf ^ 1u], s_v[buf ^ 1u], k, v, next_k0, kv_end,
                                       k_stride, k_off, v_stride, v_off, hkv, hd, tid);
                fa2_cp_commit();
            }
        } else {
            fa2_stage_tile<HPAD, NT>(s_v[0], v, k0, kv_end, v_stride, v_off, hkv, hd, tid);
            fa2_cp_commit();
        }

        u32 w_min_f = s_wtr[warp][0], w_max_t = s_wtr[warp][3];
        bool warp_on = (w_min_f < w_max_t) && (next_k0 > w_min_f) && (k0 < w_max_t);
        float sc[8][4] = {};
        if (warp_on) {
            u32 krow_l = (lane & 7u) + ((lane >> 4u) << 3u), kcol_off = ((lane >> 3u) & 1u) << 3u;
            if constexpr (DBUF) {
                u32 b0[4], b1[4];
                mma::ldmatrix_x4(b0, &s_k[bi][krow_l][fa2_swiz<HPAD>(krow_l, kcol_off)]);
#pragma unroll
                for (u32 ks = 0u; ks < KS; ks++) {
#pragma unroll
                    for (u32 np = 0u; np < 4u; np++) {
                        u32 step = ks * 4u + np;
                        if (step + 1u < KS * 4u) {
                            u32 krn = ((np == 3u) ? 0u : (np + 1u)) * 16u + krow_l;
                            u32 kcn = ((np == 3u) ? (ks + 1u) : ks) * 16u + kcol_off;
                            mma::ldmatrix_x4((step & 1u) ? b0 : b1, &s_k[bi][krn][fa2_swiz<HPAD>(krn, kcn)]);
                        }
                        u32* bc = (step & 1u) ? b1 : b0;
                        mma_packed(sc[np * 2u], q_frag[ks], bc);
                        mma_packed(sc[np * 2u + 1u], q_frag[ks], bc + 2);
                    }
                }
            } else {
#pragma unroll
                for (u32 ks = 0u; ks < KS; ks++) {
                    u32 kcol = ks * 16u + kcol_off;
#pragma unroll
                    for (u32 np = 0u; np < 4u; np++) {
                        u32 kr = np * 16u + krow_l, b[4];
                        mma::ldmatrix_x4(b, &s_k[0][kr][fa2_swiz<HPAD>(kr, kcol)]);
                        mma_packed(sc[np * 2u], q_frag[ks], b);
                        mma_packed(sc[np * 2u + 1u], q_frag[ks], b + 2);
                    }
                }
            }
        }
        if constexpr (!DBUF) {
            fa2_cp_wait0();
            prim::block_sync();
            if (next_k0 < kv_end) {
                fa2_stage_tile<HPAD, NT>(s_k[0], k, next_k0, kv_end, k_stride, k_off, hkv, hd, tid);
                fa2_cp_commit();
            }
        }
        if (warp_on) {
            bool all_in = (k0 >= s_wtr[warp][1]) && (next_k0 <= s_wtr[warp][2]);
            float rmax0 = FA2_NEG_INF, rmax1 = FA2_NEG_INF;
            if (all_in) {
#pragma unroll
                for (u32 nt = 0u; nt < 8u; nt++) {
                    rmax0 = fmax_fast(rmax0, fmax_fast(sc[nt][0], sc[nt][1]));
                    rmax1 = fmax_fast(rmax1, fmax_fast(sc[nt][2], sc[nt][3]));
                }
            } else {
                u32 row_base = warp * 16u + (lane >> 2u), c = (lane & 3u) << 1u;
                u32 wf0 = s_from[row_base], wt0 = s_to[row_base], wf1 = s_from[row_base + 8u], wt1 = s_to[row_base + 8u];
#pragma unroll
                for (u32 nt = 0u; nt < 8u; nt++) {
                    u32 kp0 = k0 + nt * 8u + c, kp1 = kp0 + 1u;
                    if (kp0 < wf0 || kp0 >= wt0) sc[nt][0] = FA2_NEG_INF;
                    if (kp1 < wf0 || kp1 >= wt0) sc[nt][1] = FA2_NEG_INF;
                    if (kp0 < wf1 || kp0 >= wt1) sc[nt][2] = FA2_NEG_INF;
                    if (kp1 < wf1 || kp1 >= wt1) sc[nt][3] = FA2_NEG_INF;
                    rmax0 = fmax_fast(rmax0, fmax_fast(sc[nt][0], sc[nt][1]));
                    rmax1 = fmax_fast(rmax1, fmax_fast(sc[nt][2], sc[nt][3]));
                }
            }
            rmax0 = fmax_fast(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1)); rmax0 = fmax_fast(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmax_fast(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1)); rmax1 = fmax_fast(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            float m_new0 = fmax_fast(m_max0, rmax0), m_new1 = fmax_fast(m_max1, rmax1);
            if (__any_sync(0xffffffffu, m_new0 > m_max0)) {
                float a0 = (m_max0 > FA2_MASK_CUT) ? exp2_fast(m_max0 - m_new0) : 0.0f;
#pragma unroll
                for (u32 dt = 0u; dt < DT; dt++) { o_acc[dt][0] *= a0; o_acc[dt][1] *= a0; }
                l_sum0 *= a0;
            }
            if (__any_sync(0xffffffffu, m_new1 > m_max1)) {
                float a1 = (m_max1 > FA2_MASK_CUT) ? exp2_fast(m_max1 - m_new1) : 0.0f;
#pragma unroll
                for (u32 dt = 0u; dt < DT; dt++) { o_acc[dt][2] *= a1; o_acc[dt][3] *= a1; }
                l_sum1 *= a1;
            }
            float mm0 = (m_new0 > FA2_MASK_CUT) ? m_new0 : 1e30f, mm1 = (m_new1 > FA2_MASK_CUT) ? m_new1 : 1e30f;
            float rsum0 = 0.0f, rsum1 = 0.0f;
            u32 vrow_off = lane & 15u, vcol_off = (lane >> 4u) << 3u;
#pragma unroll
            for (u32 ks = 0u; ks < 4u; ks++) {
                u32 pf[4], n0 = ks * 2u, n1 = n0 + 1u;
                float p00 = exp2_fast(sc[n0][0] - mm0), p01 = exp2_fast(sc[n0][1] - mm0);
                float p02 = exp2_fast(sc[n0][2] - mm1), p03 = exp2_fast(sc[n0][3] - mm1);
                float p10 = exp2_fast(sc[n1][0] - mm0), p11 = exp2_fast(sc[n1][1] - mm0);
                float p12 = exp2_fast(sc[n1][2] - mm1), p13 = exp2_fast(sc[n1][3] - mm1);
                rsum0 += (p00 + p01) + (p10 + p11); rsum1 += (p02 + p03) + (p12 + p13);
                pf[0] = pack_mma_x2(p00, p01); pf[1] = pack_mma_x2(p02, p03);
                pf[2] = pack_mma_x2(p10, p11); pf[3] = pack_mma_x2(p12, p13);
                u32 vr = ks * 16u + vrow_off;
#pragma unroll
                for (u32 dp = 0u; dp < DT / 2u; dp++) {
                    u32 b[4];
                    mma::ldmatrix_x4_trans(b, &s_v[bi][vr][fa2_swiz<HPAD>(vr, dp * 16u + vcol_off)]);
                    mma_packed(o_acc[dp * 2u], pf, b); mma_packed(o_acc[dp * 2u + 1u], pf, b + 2);
                }
            }
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1); rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1); rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            l_sum0 += rsum0; l_sum1 += rsum1; m_max0 = m_new0; m_max1 = m_new1;
        }
        if constexpr (DBUF) buf ^= 1u;
    }

    u32 r = lane >> 2u, c = (lane & 3u) << 1u;
    u32 q_row0 = s_meta[1] + warp * 16u + r, q_row1 = q_row0 + 8u, hq = s_meta[0];
    float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f, inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    Fa2Out* op0 = (q_row0 < m) ? (o + (u64(q_row0) * heads + hq) * hd) : nullptr;
    Fa2Out* op1 = (q_row1 < m) ? (o + (u64(q_row1) * heads + hq) * hd) : nullptr;
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
        u32 dc = dt * 8u + c;
        if (dc < hd) {
            if (op0 != nullptr) store_o_pair(op0 + dc, o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
            if (op1 != nullptr) store_o_pair(op1 + dc, o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
        }
    }
}

#else

// Prefetches one K and V tile into registers.
template <u32 HPAD, u32 WARPS, u32 BK, u32 LP>
TESSERA_FN void rocm_fetch_kv(const Fa2In* k, const Fa2In* v, u32 k0, u32 kv_end, u32 k_stride,
                              u32 k_off, u32 v_stride, u32 v_off, u32 hkv, u32 hd, u32 tid,
                              Fa2Vec rk[LP], Fa2Vec rv[LP]) {
    constexpr u32 NT = WARPS * 32u, VEC_SHIFT = FA2_BF16_X ? 3u : 2u;
    constexpr u32 VECS = HPAD >> VEC_SHIFT, TOT = BK * VECS;
    u32 kt = (k0 < kv_end) ? umin_u32(BK, kv_end - k0) : 0u;
    const Fa2In* kb = k + u64(k_off) + u64(hkv) * hd;
    const Fa2In* vb = v + u64(v_off) + u64(hkv) * hd;
#pragma unroll
    for (u32 p = 0u; p < LP; p++) {
        u32 idx = tid + p * NT;
        if (idx < TOT) {
            u32 kr = idx / VECS;
            u32 kc = (idx - kr * VECS) << VEC_SHIFT;
            if (kr < kt && kc < hd) {
                rk[p] = *reinterpret_cast<const Fa2Vec*>(kb + u64(k0 + kr) * k_stride + kc);
                rv[p] = *reinterpret_cast<const Fa2Vec*>(vb + u64(k0 + kr) * v_stride + kc);
            } else {
                rk[p] = Fa2Vec{};
                rv[p] = Fa2Vec{};
            }
        }
    }
}

// Writes one padded K and swizzled V^T tile to LDS.
template <u32 HPAD, u32 WARPS, u32 BK, u32 LP>
TESSERA_FN void rocm_store_kv(rocm_kv_buf<HPAD, BK>& dst, u32 tid, const Fa2Vec rk[LP],
                              const Fa2Vec rv[LP]) {
    constexpr u32 NT = WARPS * 32u, VEC_SHIFT = FA2_BF16_X ? 3u : 2u;
    constexpr u32 VECS = HPAD >> VEC_SHIFT, TOT = BK * VECS;
#pragma unroll
    for (u32 p = 0u; p < LP; p++) {
        u32 idx = tid + p * NT;
        if (idx < TOT) {
            u32 kr = idx / VECS;
            u32 kc = (idx - kr * VECS) << VEC_SHIFT;
#ifdef FA2_X_BF16
            *reinterpret_cast<uint4*>(&dst.s_k[kr][kc]) = make_uint4(
                bf16x2_to_f16x2(rk[p].x), bf16x2_to_f16x2(rk[p].y), bf16x2_to_f16x2(rk[p].z),
                bf16x2_to_f16x2(rk[p].w));
            flash_store_vt(dst.s_vt, kr, kc, bf16x2_to_f16x2(rv[p].x), bf16x2_to_f16x2(rv[p].y));
            flash_store_vt(dst.s_vt, kr, kc + 4u, bf16x2_to_f16x2(rv[p].z),
                           bf16x2_to_f16x2(rv[p].w));
#else
            *reinterpret_cast<uint2*>(&dst.s_k[kr][kc]) =
                make_uint2(flash_pack_f16(rk[p].x, rk[p].y), flash_pack_f16(rk[p].z, rk[p].w));
            flash_store_vt(dst.s_vt, kr, kc, flash_pack_f16(rv[p].x, rv[p].y),
                           flash_pack_f16(rv[p].z, rv[p].w));
#endif
        }
    }
}

template <u32 HPAD, u32 BK>
TESSERA_FN f16_frag rocm_load_kf(const rocm_kv_buf<HPAD, BK>& src, u32 nt, u32 ks, u32 lane) {
    u32 r = nt * 16u + (lane & 15u);
    return rocm_lds_frag(&src.s_k[r][ks * 16u], &src.s_k[r][ks * 16u + 8u], lane);
}

template <u32 HPAD, u32 BK>
TESSERA_FN f16_frag rocm_load_vf(const rocm_kv_buf<HPAD, BK>& src, u32 dt_idx, u32 nt_idx,
                                 u32 lane) {
    u32 d0 = lane & 15u;
    u32 sw = flash_swiz<BK>(d0) ^ ((BK == 64u) ? ((dt_idx & 1u) << 5u) : 0u);
    const _Float16* b0 = &src.s_vt[d0][(nt_idx * 16u) ^ sw];
    const _Float16* b1 = &src.s_vt[d0][(nt_idx * 16u + 8u) ^ sw];
    return rocm_lds_frag(b0 + dt_idx * (16u * BK), b1 + dt_idx * (16u * BK), lane);
}

template <u32 HPAD, u32 BK>
struct Fa2Soft {
    static constexpr float FLOOR = FA2_NEG_INF, CUT = FA2_MASK_CUT;
    static constexpr bool V_PREFETCH = true;
    static TESSERA_FN float max2(float a, float b) { return flash_max2(a, b); }
    static TESSERA_FN float alpha(float m_max, float m_safe) { return flash_exp2(m_max - m_safe); }
    static TESSERA_FN float prob(float s, float m_safe) { return flash_exp2(s - m_safe); }
    static TESSERA_FN float lsum(float l, float alpha, float rsum) { return l * alpha + rsum; }
    static TESSERA_FN f16_frag load_v(const rocm_kv_buf<HPAD, BK>& s, u32 dt, u32 nt, u32 lane) {
        return rocm_load_vf<HPAD, BK>(s, dt, nt, lane);
    }
};

template <bool HALF_Q, u32 N>
TESSERA_FN f16_frag rocm_get_qf(const u32 (&q)[N], u32 half) {
#if !defined(__GFX12__)
    if constexpr (HALF_Q) {
        u32 p0 = flash_xor16_u32(q[0]), p1 = flash_xor16_u32(q[1]), p2 = flash_xor16_u32(q[2]),
            p3 = flash_xor16_u32(q[3]);
        bool lo = (half == 0u);
        return __builtin_bit_cast(
            f16_frag, flash_u32x8{lo ? q[0] : p0, lo ? q[1] : p1, lo ? q[2] : p2, lo ? q[3] : p3,
                                  lo ? p0 : q[0], lo ? p1 : q[1], lo ? p2 : q[2], lo ? p3 : q[3]});
    }
#endif
    (void)half;
    return *reinterpret_cast<const f16_frag*>(q);
}

// Runs dual-transpose QK, register-only softmax, and PV WMMA.
template <u32 HPAD, u32 BK, bool HALF_Q, u32 QN>
TESSERA_FN void rocm_tile_step(const u32 q_reg[HPAD / 16u][QN], const rocm_kv_buf<HPAD, BK>& src,
                               v8f o_acc[HPAD / 16u], float& m_max, float& l_sum,
                               const TileRange& tr, u32 k0, u32 my_from, u32 my_to, u32 lane,
                               u32 sel0, u32 sel1) {
    constexpr u32 KS = HPAD / 16u, DT = HPAD / 16u, NT_K = BK / 16u;
    u32 w_min_f = __builtin_amdgcn_readfirstlane(tr.w_min_from);
    u32 w_max_f = __builtin_amdgcn_readfirstlane(tr.w_max_from);
    u32 w_min_t = __builtin_amdgcn_readfirstlane(tr.w_min_to);
    u32 w_max_t = __builtin_amdgcn_readfirstlane(tr.w_max_to);
    if (!(w_min_f < w_max_t && (k0 + BK) > w_min_f && k0 < w_max_t)) return;
    u32 half = lane >> 4u;
    v8f sc[NT_K];
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) sc[nt] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    f16_frag kf0;
    if constexpr (HPAD < 128u) kf0 = rocm_load_kf<HPAD, BK>(src, 0u, 0u, lane);
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        f16_frag qf = rocm_get_qf<HALF_Q>(q_reg[ks], half);
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
            if constexpr (HPAD < 128u) {
                u32 nnt = (nt + 1u == NT_K) ? 0u : (nt + 1u), nks = ks + u32(nt + 1u == NT_K);
                f16_frag kfn;
                if (nks < KS) kfn = rocm_load_kf<HPAD, BK>(src, nnt, nks, lane);
                sc[nt] = prim::mma_f16(sc[nt], kf0, qf);
                kf0 = kfn;
            } else {
                sc[nt] = prim::mma_f16(sc[nt], rocm_load_kf<HPAD, BK>(src, nt, ks, lane), qf);
                asm volatile("" ::: "memory");
            }
        }
    }
    if (__builtin_expect(!(k0 >= w_max_f && k0 + BK <= w_min_t), 0)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++)
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 kp = k0 + nt * 16u + prim::wmma_row(half, e);
                if (kp < my_from || kp >= my_to) sc[nt][e] = FA2_NEG_INF;
            }
    }
    rocm_flash_pv<NT_K, DT, Fa2Soft<HPAD, BK>>(sc, o_acc, m_max, l_sum, sel0, sel1, src, lane);
}

template <u32 HPAD, u32 WARPS, u32 BK, bool DBUF>
TESSERA_FN void fa2_rocm_run(const Fa2In* q, const Fa2In* k, const Fa2In* v, const u32* bounds,
                             u32 seq_len, Fa2Out* o, float scale, u32 m, u32 heads, u32 kv_heads,
                             u32 hd, u32 causal, u32 q_stride, u32 q_off, u32 k_stride, u32 k_off,
                             u32 v_stride, u32 v_off) {
    constexpr u32 NT = WARPS * 32u, KS = HPAD / 16u, DT = HPAD / 16u;
    constexpr u32 VEC_SHIFT = FA2_BF16_X ? 3u : 2u;
    constexpr u32 LP = (BK * (HPAD >> VEC_SHIFT) + NT - 1u) / NT;
    __shared__ alignas(16) rocm_smem<HPAD, WARPS, BK, DBUF> sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, col16 = lane & 15u, half = lane >> 4u;
    TileRange tr[1];
    Fa2Tile tile = fa2_start<WARPS, 1u>(bounds, seq_len, sm.bnd.s_from, sm.bnd.s_to, sm.bnd.s_wmin,
                                        sm.bnd.s_wmax, m, heads, kv_heads, scale, causal, tid, warp,
                                        lane, tr);
    u32 q_local = warp * 16u + col16, my_from = sm.bnd.s_from[q_local], my_to = sm.bnd.s_to[q_local];
    flash_sync();
    constexpr bool HALF_Q = (HPAD >= 128u) && (sizeof(f16_frag) == 32u);
    constexpr u32 Q_VECS = HALF_Q ? 2u : (sizeof(f16_frag) / 8u);
    u32 qa_row = tile.q0 + q_local, koff = HALF_Q ? (half * 8u) : prim::wmma_koff(lane);
    const Fa2In* qp =
        (qa_row < m) ? (q + u64(qa_row) * q_stride + q_off + u64(tile.hq) * hd) : nullptr;
    u32 q_reg[KS][Q_VECS * 2u];
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
#pragma unroll
        for (u32 j = 0u; j < Q_VECS * 2u; j++) q_reg[ks][j] = 0u;
#pragma unroll
        for (u32 i = 0u; i < Q_VECS; i++) {
            u32 col = ks * 16u + koff + i * 4u;
            if (qp != nullptr && col < hd) {
#ifdef FA2_X_BF16
                uint2 r = *reinterpret_cast<const uint2*>(qp + col);
                float4 fv = make_float4(
                    __uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xffff0000u),
                    __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xffff0000u));
#else
                float4 fv = *reinterpret_cast<const float4*>(qp + col);
#endif
                q_reg[ks][i * 2u] = flash_pack_f16(fv.x * tile.sc_l2, fv.y * tile.sc_l2);
                q_reg[ks][i * 2u + 1u] = flash_pack_f16(fv.z * tile.sc_l2, fv.w * tile.sc_l2);
            }
        }
    }
    v8f o_acc[DT];
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    float m_max = FA2_NEG_INF, l_sum = 0.0f;
    if (tile.kv_start < tile.kv_end) {
        u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
        u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;
        Fa2Vec rk[LP], rv[LP];
        rocm_fetch_kv<HPAD, WARPS, BK, LP>(k, v, tile.kv_start, tile.kv_end, k_stride, k_off,
                                           v_stride, v_off, tile.hkv, hd, tid, rk, rv);
        if constexpr (DBUF) {
            rocm_store_kv<HPAD, WARPS, BK, LP>(sm.kv[0], tid, rk, rv);
            flash_sync();
            u32 buf = 0u;
            for (u32 k0 = tile.kv_start; k0 < tile.kv_end; k0 += BK) {
                u32 nk = k0 + BK;
                if (nk < tile.kv_end)
                    rocm_fetch_kv<HPAD, WARPS, BK, LP>(k, v, nk, tile.kv_end, k_stride, k_off,
                                                       v_stride, v_off, tile.hkv, hd, tid, rk, rv);
                rocm_tile_step<HPAD, BK, HALF_Q>(q_reg, sm.kv[buf], o_acc, m_max, l_sum, tr[0], k0,
                                                 my_from, my_to, lane, sel0, sel1);
                if (nk < tile.kv_end) {
                    rocm_store_kv<HPAD, WARPS, BK, LP>(sm.kv[buf ^ 1u], tid, rk, rv);
                    flash_sync();
                    buf ^= 1u;
                }
            }
        } else {
            for (u32 k0 = tile.kv_start; k0 < tile.kv_end; k0 += BK) {
                rocm_store_kv<HPAD, WARPS, BK, LP>(sm.kv[0], tid, rk, rv);
                flash_sync();
                u32 nk = k0 + BK;
                if (nk < tile.kv_end)
                    rocm_fetch_kv<HPAD, WARPS, BK, LP>(k, v, nk, tile.kv_end, k_stride, k_off,
                                                       v_stride, v_off, tile.hkv, hd, tid, rk, rv);
                rocm_tile_step<HPAD, BK, HALF_Q>(q_reg, sm.kv[0], o_acc, m_max, l_sum, tr[0], k0,
                                                 my_from, my_to, lane, sel0, sel1);
                if (nk < tile.kv_end) flash_sync();
            }
        }
    }
    u32 row = tile.q0 + q_local;
    if (row < m) {
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        Fa2Out* op = o + (u64(row) * heads + tile.hq) * hd;
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt++)
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 dc = dt * 16u + prim::wmma_row(half, e);
                if (dc < hd) {
#ifdef FA2_Y_BF16
                    op[dc] = prim::to_bf16(o_acc[dt][e] * inv);
#else
                    op[dc] = o_acc[dt][e] * inv;
#endif
                }
            }
    }
}

#endif

}  // namespace

#if defined(TESSERA_CUDA)
#ifdef FA2_PACKED_MIN_BLOCKS
#define FA2_PACKED_CUDA_MIN_BLOCKS(CW, HPAD) ((CW) == 4u ? (FA2_PACKED_MIN_BLOCKS) : 1)
#else
#define FA2_PACKED_CUDA_MIN_BLOCKS(CW, HPAD) ((CW) == 4u ? 2 : ((HPAD) <= 80u ? 2 : 1))
#endif
#define FA2_ENTRY_BOUNDS(HPAD, CW, RW, RDW) \
    __launch_bounds__(CW * 32, FA2_PACKED_CUDA_MIN_BLOCKS(CW, HPAD))
#define FA2_ENTRY_RUN(HPAD, CW, RW, RBK, RDB) fa2_cuda_run<HPAD, CW>
#else
#ifdef FA2_PACKED_WAVES
#define FA2_ROCM_BOUNDS(RW, DW) \
    __launch_bounds__(RW * 32) __attribute__((amdgpu_waves_per_eu(FA2_PACKED_WAVES, 16)))
#else
#define FA2_ROCM_BOUNDS(RW, DW) \
    __launch_bounds__(RW * 32) __attribute__((amdgpu_waves_per_eu(DW, 16)))
#endif
#define FA2_ENTRY_BOUNDS(HPAD, CW, RW, RDW) FA2_ROCM_BOUNDS(RW, RDW)
#define FA2_ENTRY_RUN(HPAD, CW, RW, RBK, RDB) fa2_rocm_run<HPAD, RW, RBK, RDB>
#endif
#define FA2_PACKED_DEF(NAME, DNAME, HPAD, CW, CQ, RW, RBK, RDB, RDW)                              \
    extern "C" __global__ FA2_ENTRY_BOUNDS(HPAD, CW, RW, RDW) void NAME(                          \
        const Fa2In* q, const Fa2In* k, const Fa2In* v, const u32* bounds, Fa2Out* o,             \
        float scale, u32 m, u32 heads, u32 kv_heads, u32 hd, u32 causal, u32 q_stride, u32 q_off, \
        u32 k_stride, u32 k_off, u32 v_stride, u32 v_off) {                                       \
        FA2_ENTRY_RUN(HPAD, CW, RW, RBK, RDB)(q, k, v, bounds, 0u, o, scale, m, heads, kv_heads,  \
                                              hd, causal, q_stride, q_off, k_stride, k_off,       \
                                              v_stride, v_off);                                   \
    }                                                                                             \
    extern "C" __global__ FA2_ENTRY_BOUNDS(HPAD, CW, RW, RDW) void DNAME(                         \
        const Fa2In* q, const Fa2In* k, const Fa2In* v, Fa2Out* o, float scale, u32 m,            \
        u32 seq_len, u32 heads, u32 kv_heads, u32 hd, u32 causal, u32 q_stride, u32 q_off,        \
        u32 k_stride, u32 k_off, u32 v_stride, u32 v_off) {                                       \
        FA2_ENTRY_RUN(HPAD, CW, RW, RBK, RDB)(q, k, v, nullptr, seq_len, o, scale, m, heads,      \
                                              kv_heads, hd, causal, q_stride, q_off, k_stride,    \
                                              k_off, v_stride, v_off);                            \
    }

FA2_PACKED_DEF(fa2_packed_d16, fa2_dense_d16, 16u, 4u, 1u, 4u, 64u, false, 4)
FA2_PACKED_DEF(fa2_packed_d64, fa2_dense_d64, 64u, 8u, 2u, 16u, 64u, true, 8)
FA2_PACKED_DEF(fa2_packed_d80, fa2_dense_d80, 80u, 8u, 2u, 16u, 32u, true, 8)
FA2_PACKED_DEF(fa2_packed_d128, fa2_dense_d128, 128u, 8u, 1u, 16u, 32u, true, 8)

#undef FA2_PACKED_DEF
#undef FA2_ENTRY_RUN
#undef FA2_ENTRY_BOUNDS
#ifdef FA2_PACKED_CUDA_MIN_BLOCKS
#undef FA2_PACKED_CUDA_MIN_BLOCKS
#endif
#ifdef FA2_ROCM_BOUNDS
#undef FA2_ROCM_BOUNDS
#endif

#endif
