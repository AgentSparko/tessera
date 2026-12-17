// RDNA 3/3.5 HIP picked trellis MoE decode and prefill.

#include "moe.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ROCM_GROUP_BUCKETS = 2048u;

// Applies output WHT128, sv, post-op, and stores or mixes.
template <bool TURNED>
TESSERA_FN void rocm_post_store(float v[4], const float sc[4], const float ex1[4],
                                const float* extra, float* out, u32 n, u32 post, float cap,
                                u32 row, u32 base, const float* mix_w = nullptr, u32 mix_k = 0u) {
    if constexpr (TURNED) {
        trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        if (post == 1u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] *= ex1[i];
        } else if (post == 2u) {
            float ex[4];
            trellis::load4(extra + u64(row) * n + base, ex);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = (v[i] / (1.0f + expf(-v[i]))) * ex[i];
        } else if (post == 3u) {
            float inv = 1.0f / cap;
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = cap * tanhf(v[i] * inv);
        } else if (post == 4u) {
            float ex[4], inv = 1.0f / cap;
            trellis::load4(extra + u64(row) * n + base, ex);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float half = (cap * tanhf(v[i] * inv)) * 0.5f;
                v[i] = (half + half * tanhf(0.5f * v[i])) * ex[i];
            }
        } else if (post == 5u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float r = fmaxf(v[i], 0.0f);
                v[i] = r * r;
            }
        } else if (post == 6u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = fminf(fmaxf(v[i], -cap), cap);
        } else if (post == 7u) {
            float ex[4];
            trellis::load4(extra + u64(row) * n + base, ex);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float g = fminf(v[i], cap);
                v[i] = (g / (1.0f + expf(-g))) * ex[i];
            }
        }
    }
    if (mix_k != 0u) {
        float wt = mix_w[row];
        u32 tok = ((mix_k & (mix_k - 1u)) == 0u) ? (row >> u32(__ffs(mix_k) - 1)) : (row / mix_k);
        float* dst = out + u64(tok) * n + base;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) unsafeAtomicAdd(dst + i, v[i] * wt);
        return;
    }
    *reinterpret_cast<float4*>(out + u64(row) * n + base) = make_float4(v[0], v[1], v[2], v[3]);
}

// Output column, `sv` scales and post-op factors of one lane.
struct rocm_strip {
    u32 base;
    float sc[4];
    float ex1[4];
};

// Loads lane scales for column strip `ob` of expert `e`.
TESSERA_FN rocm_strip rocm_strip_load(const float* sv, const float* extra, u32 n, u32 post, u32 e,
                                      u32 ob, u32 lane) {
    rocm_strip s;
    s.base = (ob << 7u) + (lane << 2u);
    trellis::load4(sv + u64(e) * n + s.base, s.sc);
    if (post == 1u) trellis::load4(extra + s.base, s.ex1);
    return s;
}

// Stores or atomic-adds one staged LDS row to output.
template <bool TURNED>
TESSERA_FN void rocm_strip_put(const rocm_strip& s, const float* staged, const float* extra,
                               float* out, u32 n, u32 post, float cap, u32 row, u32 lane,
                               const float* mix_w = nullptr, u32 mix_k = 0u) {
    float v[4];
    trellis::load4(staged + (lane << 2u), v);
    rocm_post_store<TURNED>(v, s.sc, s.ex1, extra, out, n, post, cap, row, s.base, mix_w, mix_k);
}

// Up to R decode rows on one picked matrix.
template <u32 K2, u32 BOOK, bool TURNED, u32 R, u32 W = 2048u>
TESSERA_FN void rocm_ptr_body(rocm_ptr_smem<R, W>& sm, const u32* row_ids, const float* x,
                              const u8* w, const u8* mat, const float* su, const float* sv,
                              const float* extra, float* out, u32 rows, u32 n, u32 k, u32 repeat,
                              u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks, u32 split) {
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;
    float acc0[R], acc1[R];
    rocm_ptr_acc<K2, BOOK, TURNED, R>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split,
                                      acc0, acc1);
    if (!TURNED || ks > 1u) {
        rocm_ptr_part<R>(out, row_ids, rows, n, ob, split, nr, acc0, acc1);
        return;
    }
    rocm_ptr_stage<R>(sm, nr, acc0, acc1);
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (j < nr) {
        rocm_strip s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
        rocm_strip_put<true>(s, sm.out[j], extra, out, n, post, cap, rocm_ptr_row<R>(row_ids, j), lane);
    }
}

// Zeroes token output when mix_k high bit is set.
TESSERA_FN bool rocm_pf_zero(float* out, u32 rows, u32 n, u32 mix_k) {
    if ((mix_k & 0x80000000u) == 0u) return false;
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 total = (u64(rows / (mix_k & 0x7FFFFFFFu)) * n) >> 2u;
    if (idx < total) reinterpret_cast<float4*>(out)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return true;
}

// Grouped-expert WMMA tile body reading packed subtiles.
template <u32 K2, u32 BOOK, u32 NT, bool TURNED, u32 W = 2048u, bool A8 = false>
TESSERA_FN void rocm_pf_body(rocm_pf_smem<NT, W, A8>& sm, const u32* row_ids, const u16* pre,
                             const u8* w, const u8* mat, const float* sv, const float* extra,
                             float* out, u32 n, u32 k, u32 post, float cap, u32 e, u32 ob, u32 st,
                             u32 total_sub, u32 nr, const float* mix_w = nullptr, u32 mix_k = 0u) {
    constexpr u32 PT = (NT > 1u) ? 2u : 1u, PR = PT * 16u;
    constexpr u32 PASSES = (NT + PT - 1u) / PT;
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    trellis::v8f acc[NT];
    rocm_pf_acc<K2, BOOK, NT, W, A8>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    rocm_strip s{(ob << 7u) + (lane << 2u), {}, {}};
    if constexpr (TURNED) s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
#pragma unroll
    for (u32 q = 0u; q < PASSES; q++) {
        u32 r0 = q * PR;
        if (r0 >= nr) break;
        rocm_pf_stage<NT, W, A8>(sm, acc, q);
        u32 end_r = (nr - r0 < PR) ? (nr - r0) : PR;
        for (u32 r = j; r < end_r; r += 8u) {
            rocm_strip_put<TURNED>(s, sm.out[r], extra, out, n, post, cap, row_ids[r0 + r], lane,
                                   mix_w, mix_k);
        }
    }
}

template <u32 BOOK, bool TURNED, u32 R>
__device__ __attribute__((noinline)) void rocm_ptr_bits(
    rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x, const u8* w, const u8* mat,
    const float* su, const float* sv, const float* extra, float* out, u32 rows, u32 n, u32 k,
    u32 repeat, u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks, u32 split, u32 ek) {
    ROCM_BY_WIDTH(ek, rocm_ptr_body, BOOK, TURNED, sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split)
}

template <u32 BOOK, u32 NT, bool TURNED>
__device__ __attribute__((noinline)) void rocm_pf_bits(
    rocm_pf_smem<NT>& sm, const u32* row_ids, const u16* pre, const u8* w, const u8* mat,
    const float* sv, const float* extra, float* out, u32 n, u32 k, u32 post, float cap, u32 e,
    u32 ob, u32 st, u32 total_sub, u32 nr, u32 ek, const float* mix_w, u32 mix_k) {
    if (ek == 4u) rocm_pf_body<4u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr, mix_w, mix_k);
    else if (ek == 6u) rocm_pf_body<6u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr, mix_w, mix_k);
    else rocm_pf_body<8u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr, mix_w, mix_k);
}

#if !defined(__GFX12__)
// Expands two E4M3 bytes selected by `sel` into exact f16x2.
TESSERA_FN u32 rocm_e4m3x2_f16x2(u32 w, u32 sel) {
    u32 p = __builtin_amdgcn_perm(0u, w, sel);
    u32 h = ((p << 8u) & 0x80008000u) | ((p << 7u) & 0x3FFF3FFFu);
    trellis::f16x2 v = __builtin_bit_cast(trellis::f16x2, h) *
                       (trellis::f16x2){static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
    return __builtin_bit_cast(u32, v);
}

// Unpacks tile-packed E4M3 weights into one WMMA fragment.
TESSERA_FN trellis::wmma_frag rocm_load_e4m3(const u8* wu) {
    uint4 q = *reinterpret_cast<const uint4*>(wu);
    u32 out[8] = {
        rocm_e4m3x2_f16x2(q.x, 0x04010400u), rocm_e4m3x2_f16x2(q.x, 0x04030402u),
        rocm_e4m3x2_f16x2(q.y, 0x04010400u), rocm_e4m3x2_f16x2(q.y, 0x04030402u),
        rocm_e4m3x2_f16x2(q.z, 0x04010400u), rocm_e4m3x2_f16x2(q.z, 0x04030402u),
        rocm_e4m3x2_f16x2(q.w, 0x04010400u), rocm_e4m3x2_f16x2(q.w, 0x04030402u),
    };
    return __builtin_bit_cast(trellis::wmma_frag, out);
}
#endif

struct alignas(16) rocm_dec_smem {
    u32 wtiles[2][2048];
    u16 tile[8][16][8];
};

// Decodes one expert's 128-col trellis strip into tile-packed E4M3.
template <u32 K2, u32 BOOK>
TESSERA_FN void rocm_dec_e4m3_body(rocm_dec_smem& sm, const u8* w, const u8* mat, u8* dst, u32 n,
                                   u32 k, u32 e, u32 ob) {
    constexpr u32 TW = 4u * K2;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, g = lane >> 2u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K2>(w, mat, n, k, ob);
    trellis::word_map wm = rocm_map_k2<K2>(lane);
    u8* dst_base = dst + (u64(e) * (n >> 7u) + ob) * u64(k >> 4u) * 2048u;
    u32 nw[trellis::blk_regs<K2>];
    if (wk.blk_per > 0u) {
        trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store_k2<K2>(nw, tid, sm.wtiles[0]);
        prim::block_sync();
    }
    for (u32 ib = 0u; ib < wk.blk_per; ib++) {
        u32 cur = ib & 1u, nxt = cur ^ 1u;
        if (ib + 1u < wk.blk_per) {
            wk.gb += wk.sG;
            trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw);
        }
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K2 == 8u || lane < TW) ? sm.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            u32 fa[4];
            trellis::decode_word<K2 / 2u, BOOK>(raw, wm, fa);
            sm.tile[j][g][p] = rocm_pack_e4m3x2(fa[0]);
            sm.tile[j][g + 8u][p] = rocm_pack_e4m3x2(fa[1]);
            sm.tile[j][g][p + 4u] = rocm_pack_e4m3x2(fa[2]);
            sm.tile[j][g + 8u][p + 4u] = rocm_pack_e4m3x2(fa[3]);
            asm volatile("" ::: "memory");
            if (lane < 16u) {
                uint4 q = *reinterpret_cast<const uint4*>(sm.tile[j][lane]);
                *reinterpret_cast<uint4*>(dst_base + u64(ib * 8u + u) * 2048u + u64(j) * 256u +
                                          lane * 16u) = q;
            }
        }
        if (ib + 1u < wk.blk_per) {
            trellis::blk_store_k2<K2>(nw, tid, sm.wtiles[nxt]);
            prim::block_sync();
        }
    }
}

struct alignas(16) rocm_pf_e4m3_smem {
    float out[32][128];
};

// Inner K-loop for 2-N-tile E4M3 WMMA prefill.
template <u32 NH, bool FULL>
TESSERA_FN void rocm_e4m3_kloop(const u8* wp, const u16* pre, u32 st_base, u32 ibs, u64 total_sub,
                                u32 my_rem, u32 lane, trellis::v8f (&acc0)[NH], trellis::v8f (&acc1)[NH]) {
#if defined(__GFX12__)
    const u8* pre_p = reinterpret_cast<const u8*>(pre) + u64(st_base) * 4096u;
    u32 x_off = (lane & 15u) * 16u + prim::wmma_koff(lane), sc_off = 2048u + (lane >> 4u) * 32u;
    u64 ib_stride = total_sub * 4096ull;
#else
    const _Float16* pre_p = reinterpret_cast<const _Float16*>(pre) + u64(st_base) * 2048u +
                            (lane & 15u) * 16u + prim::wmma_koff(lane);
    u64 ib_stride = total_sub * 2048ull;
#endif
    for (u32 ib = 0u; ib < ibs; ib++) {
#if defined(__GFX12__)
#pragma unroll
        for (u32 ti = 0u; ti < NH; ti++) {
            if (!FULL && ti >= my_rem) continue;
            const u8* tp = pre_p + u64(ti) * 4096u;
            trellis::v8f tmp0 = {0,0,0,0,0,0,0,0}, tmp1 = {0,0,0,0,0,0,0,0};
#pragma clang loop unroll_count(2)
            for (u32 u = 0u; u < 8u; u++) {
                const u8* wu = wp + u64(u) * 2048u;
                prim::wmma_fp8 xh = *reinterpret_cast<const prim::wmma_fp8*>(tp + u * 256u + x_off);
                tmp0 = prim::mma_fp8(tmp0, xh, *reinterpret_cast<const prim::wmma_fp8*>(wu));
                tmp1 = prim::mma_fp8(tmp1, xh, *reinterpret_cast<const prim::wmma_fp8*>(wu + 256u));
            }
            const float* sp = reinterpret_cast<const float*>(tp + sc_off);
            rocm_scale_acc8(acc0[ti], tmp0, sp); rocm_scale_acc8(acc1[ti], tmp1, sp);
        }
#else
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            const u8* wu = wp + u64(u) * 2048u;
            const _Float16* xp = pre_p + u * 256u;
            trellis::wmma_frag xh[NH];
#pragma unroll
            for (u32 ti = 0u; ti < NH; ti++) {
                if (FULL || ti < my_rem) {
                    xh[ti] = *reinterpret_cast<const trellis::wmma_frag*>(xp + u64(ti) * 2048u);
                }
            }
            trellis::wmma_frag wf0 = rocm_load_e4m3(wu), wf1 = rocm_load_e4m3(wu + 256u);
#pragma unroll
            for (u32 ti = 0u; ti < NH; ti++) {
                if (FULL || ti < my_rem) {
                    acc0[ti] = trellis::wmma_f16(acc0[ti], xh[ti], wf0);
                    acc1[ti] = trellis::wmma_f16(acc1[ti], xh[ti], wf1);
                }
            }
        }
#endif
        wp += 8u * 2048u;
        pre_p += ib_stride;
    }
}

// Grouped prefill WMMA body over tile-packed E4M3 weights.
template <u32 NT>
TESSERA_FN void rocm_pf_e4m3_body(rocm_pf_e4m3_smem& sm, const u32* row_ids, const u16* pre,
                                  const u8* w_e4m3, const float* sv, const float* extra, float* out,
                                  u32 n, u32 k, u32 post, float cap, u32 e, u32 ob, u32 st,
                                  u32 total_sub, u32 nr, const float* mix_w, u32 mix_k) {
    constexpr u32 NH = NT / 2u;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, ibs = k >> 7u;
    u32 wn = j & 3u, wm = j >> 2u, rem_t = (nr + 15u) >> 4u, my_base = wm * NH;
    u64 w_off = ((u64(e) * (n >> 7u) + ob) * (k >> 4u)) * 2048u + (lane & 15u) * 16u + prim::wmma_koff(lane);
    trellis::v8f acc0[NH], acc1[NH];
#pragma unroll
    for (u32 ti = 0u; ti < NH; ti++) { acc0[ti] = (trellis::v8f){0,0,0,0,0,0,0,0}; acc1[ti] = acc0[ti]; }
    if (my_base < rem_t) {
        u32 my_rem = rem_t - my_base;
        const u8* wp = w_e4m3 + w_off + u64(wn * 2u) * 256u;
        if (my_rem >= NH) rocm_e4m3_kloop<NH, true>(wp, pre, st + my_base, ibs, total_sub, my_rem, lane, acc0, acc1);
        else rocm_e4m3_kloop<NH, false>(wp, pre, st + my_base, ibs, total_sub, my_rem, lane, acc0, acc1);
    }
    rocm_strip s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
#pragma unroll
    for (u32 q = 0u; q < NH; q++) {
        u32 r0 = q * 16u;
        if (r0 >= nr) break;
        prim::block_sync();
        if (my_base + q < rem_t) {
            const trellis::v8f a0 = acc0[q], a1 = acc1[q];
#pragma unroll
            for (u32 el = 0u; el < 8u; el++) {
                u32 sr = wm * 16u + prim::wmma_row(lane >> 4u, el), sc0 = wn * 32u + (lane & 15u);
                sm.out[sr][sc0] = a0[el]; sm.out[sr][sc0 + 16u] = a1[el];
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 r = j; r < 32u; r += 8u) {
            u32 rt = (r < 16u) ? (r0 + r) : ((NH + q) * 16u + (r - 16u));
            if (rt < nr) rocm_strip_put<true>(s, sm.out[r], extra, out, n, post, cap, row_ids[rt], lane, mix_w, mix_k);
        }
    }
}

}  // namespace

#define ROCM_DISPATCH_BOOK(CALL, BOOK_VAR, TURNED_VAR)                     \
    if (BOOK_VAR == trellis::BOOK_PMCGX) {                                 \
        if (TURNED_VAR) CALL(trellis::BOOK_PMCGX, true, post);             \
        else CALL(trellis::BOOK_PMCGX, false, 0u);                         \
    } else if (BOOK_VAR == trellis::BOOK_PMUL1X_F16) {                     \
        if (TURNED_VAR) CALL(trellis::BOOK_PMUL1X_F16, true, post);        \
        else CALL(trellis::BOOK_PMUL1X_F16, false, 0u);                    \
    } else if (BOOK_VAR == trellis::BOOK_PMUL1X) {                         \
        if (TURNED_VAR) CALL(trellis::BOOK_PMUL1X, true, post);            \
        else CALL(trellis::BOOK_PMUL1X, false, 0u);                        \
    } else if (BOOK_VAR == trellis::BOOK_MUL1) {                           \
        if (TURNED_VAR) CALL(trellis::BOOK_MUL1, true, post);              \
        else CALL(trellis::BOOK_MUL1, false, 0u);                          \
    } else if (TURNED_VAR) {                                               \
        CALL(trellis::BOOK_MCG, true, post);                               \
    } else {                                                               \
        CALL(trellis::BOOK_MCG, false, 0u);                                \
    }

#define ROCM_MOE_THREADS 256
#define ROCM_MOE_RED_THREADS 32
#ifdef ROCM_MOE_WAVES
#define ROCM_MOE_BOUNDS \
    __launch_bounds__(ROCM_MOE_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_MOE_WAVES, 16)))
#else
#define ROCM_MOE_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)
#endif
#ifdef ROCM_MOE_PREP_WAVES
#define ROCM_MOE_PREP_BOUNDS                                                                 \
    __launch_bounds__(ROCM_MOE_THREADS)                                                      \
        __attribute__((amdgpu_waves_per_eu(ROCM_MOE_PREP_WAVES, 16)))
#else
#define ROCM_MOE_PREP_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)
#endif
#ifdef ROCM_MOE_RED_WAVES
#define ROCM_MOE_RED_BOUNDS                                                                  \
    __launch_bounds__(ROCM_MOE_RED_THREADS)                                                  \
        __attribute__((amdgpu_waves_per_eu(ROCM_MOE_RED_WAVES, 16)))
#else
#define ROCM_MOE_RED_BOUNDS __launch_bounds__(ROCM_MOE_RED_THREADS)
#endif
#define ROCM_MOE_AUX_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)

#define ROCM_DEC_DEF(NAME, R, BOOK, W)                                                         \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const float* x, const u8* w, const u32* ids, const float* su, const float* sv,         \
        const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,         \
        u32 first, u32 bits, u32, u32, u32 post, float cap, u32 ks) {                          \
        __shared__ rocm_ptr_smem<R, W> sm; __shared__ u32 row_ids[R];                          \
        u32 ob, split, r, e, ek, nr = 1u, st; const u8* mat;                                   \
        if constexpr (R == 1u) {                                                               \
            if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return; \
        } else {                                                                               \
            if (!rocm_pf_start<R>(w, ids, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return; \
        }                                                                                      \
        const u32* rids = (R == 1u) ? nullptr : row_ids;                                       \
        if constexpr (W == 2304u) rocm_ptr_body<9u, BOOK, true>(sm, rids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split); \
        else { ROCM_BY_WIDTH(ek, rocm_ptr_body, BOOK, true, sm, rids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split) } \
    }
ROCM_DEC_DEF(rocm_pick_pmcgx_t, 1u, trellis::BOOK_PMCGX, 2048u)
ROCM_DEC_DEF(rocm_pick_mul1_t, 1u, trellis::BOOK_MUL1, 2048u)
ROCM_DEC_DEF(rocm_pick_p16_t, 1u, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_DEC_DEF(rocm_pick_p16k9_t, 1u, trellis::BOOK_PMUL1X_F16, 2304u)
ROCM_DEC_DEF(rocm_pick_grp_pmcgxt, 8u, trellis::BOOK_PMCGX, 2048u)
ROCM_DEC_DEF(rocm_pick_grp_mul1t, 8u, trellis::BOOK_MUL1, 2048u)
ROCM_DEC_DEF(rocm_pick_grp_p16t, 8u, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_DEC_DEF(rocm_pick_grp_p16k9, 8u, trellis::BOOK_PMUL1X_F16, 2304u)
#undef ROCM_DEC_DEF

// Computes one shared-expert BF16 slice into the shared partial slot.
TESSERA_FN void rocm_mix_shared_strip(
    float* x_lds, const float* x_sh, const u16* w_sh, const float* gate_raw, float* dst, u32 n,
    u32 k_sh, u32 ob, u32 tok, u32 s, u32 sh_splits, u32 gate_mode) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    const float* xs = x_sh + u64(tok) * k_sh;
    const float* xp = xs;
    if (k_sh <= 2048u) {
        for (u32 idx = tid; idx < k_sh; idx += 256u) x_lds[idx] = xs[idx];
        prim::lds_barrier();
        xp = x_lds;
    }
    float gv = 1.0f;
    if (gate_mode == 1u) gv = gate_raw[tok];
    else if (gate_mode == 2u) gv = 1.0f / (1.0f + expf(-gate_raw[tok]));
    u32 per = (128u + sh_splits - 1u) / sh_splits;
    u32 c0 = s * per;
    u32 c1 = (c0 + per < 128u) ? (c0 + per) : 128u;
    for (u32 off = c0 + j; off < c1; off += 8u) {
        u32 col = (ob << 7u) + off;
        const u16* wr = w_sh + u64(col) * k_sh;
        float acc = 0.0f;
        if ((k_sh & 7u) == 0u) {
            for (u32 kk = lane << 3u; kk < k_sh; kk += 256u) {
                uint4 wv = *reinterpret_cast<const uint4*>(wr + kk);
                float4 x0 = *reinterpret_cast<const float4*>(xp + kk);
                float4 x1 = *reinterpret_cast<const float4*>(xp + kk + 4u);
                acc = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16u), x0.x, acc);
                acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, acc);
                acc = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16u), x0.z, acc);
                acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, acc);
                acc = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16u), x1.x, acc);
                acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, acc);
                acc = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16u), x1.z, acc);
                acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, acc);
            }
        } else {
            for (u32 kk = lane; kk < k_sh; kk += 32u) {
                acc = fmaf(__uint_as_float(u32(wr[kk]) << 16u), xp[kk], acc);
            }
        }
        acc += __shfl_xor(acc, 16, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        if (lane == 0u) dst[col] = acc * gv;
    }
}

// Fused rotated decode, optional shared expert, and Mix via barrier.
template <u32 BOOK, bool SHARED>
TESSERA_FN void rocm_pick_mix_body(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* mix_w, const float* extra, const float* x_sh, const u16* w_sh,
    const float* gate_raw, float* out, float* part, u32* cnt, u32 rows, u32 n, u32 k, u32 count,
    u32 repeat, u32 first, u32 bits, u32 k_top, u32 post, u32 k_sh, u32 sh_splits, u32 gate_mode) {
    __shared__ rocm_ptr_smem<1u> sm;
    u32 ob = blockIdx.x, gy = blockIdx.y;
    u32 stride_y = SHARED ? (k_top + sh_splits) : k_top;
    u32 toks = rows / k_top;
    if (ob >= (n >> 7u) || gy >= toks * stride_y) return;
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 base = (ob << 7u) + (lane << 2u);
    u32 tok = gy / stride_y, slot = gy - tok * stride_y;
    u32 part_slots = SHARED ? (k_top + 1u) : k_top;
    if constexpr (SHARED) {
        if (slot >= k_top) {
            float* dst = part + u64(tok * part_slots + k_top) * n;
            rocm_mix_shared_strip(reinterpret_cast<float*>(&sm), x_sh, w_sh, gate_raw, dst, n,
                                  k_sh, ob, tok, slot - k_top, sh_splits, gate_mode);
        }
    }
    if (!SHARED || slot < k_top) {
        u32 r = tok * k_top + slot;
        u32 raw = ids[r];
        float* pdst = part + u64(tok * part_slots + slot) * n + base;
        if (raw < first || raw - first >= count) {
            if (j == 0u) *reinterpret_cast<float4*>(pdst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            u32 e = raw - first, ek;
            if (bits != 0u && threadIdx.x == 0u && ob == 0u) trellis::note_hit(w, e);
            const u8* mat = rocm_picked_mat(w, n, k, bits, e, ek);
            float acc0[1], acc1[1];
            ROCM_BY_WIDTH(ek, rocm_ptr_acc, BOOK, true, sm, nullptr, x, w, mat, su + u64(e) * k, n,
                          k, repeat, ob, 1u, 1u, 0u, acc0, acc1)
            rocm_ptr_stage<1u>(sm, 1u, acc0, acc1);
            if (j == 0u) {
                float v[4], sc[4];
                trellis::load4(sm.out[0] + (lane << 2u), v);
                trellis::load4(sv + u64(e) * n + base, sc);
                trellis::wht128(v, trellis::INV_SQRT128);
                float wt = mix_w[r];
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[i] = v[i] * sc[i] * wt;
                *reinterpret_cast<float4*>(pdst) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    prim::block_sync();
    if (threadIdx.x == 0u) {
        u32 cidx = tok * (n >> 7u) + ob;
        u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == stride_y) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
        sm.out[0][0] = last ? 1.0f : 0.0f;
    }
    prim::block_sync();
    if (sm.out[0][0] == 0.0f) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (j == 0u) {
        u32 p0 = tok * part_slots;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 i = 0u; i < k_top; i++) {
            float p[4];
            trellis::load4(part + u64(p0 + i) * n + base, p);
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) sum[c] += p[c];
        }
        if (post == 1u) {
            float ex1[4];
            trellis::load4(extra + base, ex1);
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) sum[c] *= ex1[c];
        }
        if constexpr (SHARED) {
            float sh[4];
            trellis::load4(part + u64(p0 + k_top) * n + base, sh);
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) sum[c] += sh[c];
        }
        *reinterpret_cast<float4*>(out + u64(tok) * n + base) =
            make_float4(sum[0], sum[1], sum[2], sum[3]);
    }
}

#define ROCM_MIX_DEF(NAME, BOOK)                                                               \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const float* x, const u8* w, const u32* ids, const float* su, const float* sv,         \
        const float* mix_w, const float* extra, float* out, float* part, u32* cnt, u32 rows,   \
        u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 k_top, u32 post) {       \
        rocm_pick_mix_body<BOOK, false>(x, w, ids, su, sv, mix_w, extra, nullptr, nullptr,     \
            nullptr, out, part, cnt, rows, n, k, count, repeat, first, bits, k_top, post,      \
            0u, 0u, 0u);                                                                       \
    }
#define ROCM_MIX_SH_DEF(NAME, BOOK)                                                            \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const float* x, const u8* w, const u32* ids, const float* su, const float* sv,         \
        const float* mix_w, const float* extra, const float* x_sh, const u16* w_sh,            \
        const float* gate_raw, float* out, float* part, u32* cnt, u32 rows, u32 n, u32 k,      \
        u32 count, u32 repeat, u32 first, u32 bits, u32 k_top, u32 post, u32 k_sh,             \
        u32 sh_splits, u32 gate_mode) {                                                        \
        rocm_pick_mix_body<BOOK, true>(x, w, ids, su, sv, mix_w, extra, x_sh, w_sh, gate_raw,  \
            out, part, cnt, rows, n, k, count, repeat, first, bits, k_top, post, k_sh,         \
            sh_splits, gate_mode);                                                             \
    }
ROCM_MIX_DEF(rocm_pick_mix_pmcgxt, trellis::BOOK_PMCGX)
ROCM_MIX_DEF(rocm_pick_mix_mul1t, trellis::BOOK_MUL1)
ROCM_MIX_DEF(rocm_pick_mix_p16t, trellis::BOOK_PMUL1X_F16)
ROCM_MIX_SH_DEF(rocm_mix_sh_pmcgxt, trellis::BOOK_PMCGX)
ROCM_MIX_SH_DEF(rocm_mix_sh_mul1t, trellis::BOOK_MUL1)
ROCM_MIX_SH_DEF(rocm_mix_sh_p16t, trellis::BOOK_PMUL1X_F16)
#undef ROCM_MIX_DEF
#undef ROCM_MIX_SH_DEF

// Generic picked trellis experts for any width, book, rotation.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_gen(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<1u> sm;
    u32 ob, split, r, e, ek; const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return;
#define CALL_PTR(B, T, P) rocm_ptr_bits<B, T>(sm, nullptr, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, 1u, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_PTR, book, turned != 0u)
#undef CALL_PTR
}


// Generic grouped decode sharing weights across up to eight rows.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_grp_gen(
    const float* x, const u8* w, const u32* meta, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<8u> sm; __shared__ u32 row_ids[8];
    u32 ob, split, e, ek, nr, st; const u8* mat;
    if (!rocm_pf_start<8u>(w, meta, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return;
#define CALL_GRP(B, T, P) rocm_ptr_bits<B, T>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, nr, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_GRP, book, turned != 0u)
#undef CALL_GRP
}

// Reduces split-K picked partials and applies rotated epilogue.
extern "C" __global__ ROCM_MOE_RED_BOUNDS void rocm_pick_reduce(
    const float* part, const u32* ids, const float* sv, const float* extra, float* out, u32 rows,
    u32 n, u32 count, u32 first, u32 ks, u32 turned, u32 post, float cap) {
    u32 ob = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 base = (ob << 7u) + (lane << 2u), raw = ids[r];
    u64 off = u64(r) * n + base;
    if (raw < first || raw - first >= count) {
        *reinterpret_cast<float4*>(out + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u64 stride = u64(rows) * n;
    for (u32 s = 0u; s < ks; s++) {
        float p[4];
        trellis::load4(part + u64(s) * stride + off, p);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] += p[i];
    }
    if (turned != 0u) {
        float sc[4], ex1[4];
        trellis::load4(sv + u64(raw - first) * n + base, sc);
        if (post == 1u) trellis::load4(extra + base, ex1);
        rocm_post_store<true>(v, sc, ex1, extra, out, n, post, cap, r, base);
    } else {
        *reinterpret_cast<float4*>(out + off) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Groups routed rows by expert into work tiles.
extern "C" __global__ ROCM_MOE_AUX_BOUNDS void rocm_pick_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 tg_counts[ROCM_GROUP_BUCKETS], tg_cursor[ROCM_GROUP_BUCKETS], wsum[3][8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, buckets = count + 1u;
    for (u32 e = tid; e < buckets; e += 256u) tg_counts[e] = 0u;
    prim::lds_barrier();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r], b = (raw >= first && raw - first < count) ? (raw - first) : count;
        __hip_atomic_fetch_add(&tg_counts[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    prim::lds_barrier();
    u32* tiles = meta + 2u;
    u32* order = tiles + 4u * rocm_max_tiles(rows, count, bm);
    auto wscan = [&](u32 v) {
#pragma unroll
        for (u32 d = 1u; d < 32u; d <<= 1u) { u32 p = __shfl_up(v, d); if (lane >= d) v += p; }
        return v;
    };
    auto emit = [&](u32 b, u32 oc, u32 ot, u32 st, u32 c, bool adv) -> u32 {
        tg_cursor[b] = oc;
        u32 k = 0u;
        for (u32 off = 0u; off < c; off += bm, k++) {
            u32 nr = (c - off < bm) ? (c - off) : bm;
            tiles[4u * (ot + k)] = b; tiles[4u * (ot + k) + 1u] = oc + off;
            tiles[4u * (ot + k) + 2u] = nr; tiles[4u * (ot + k) + 3u] = st;
            if (adv) st += (nr + 15u) >> 4u;
        }
        return ot + k;
    };
    u32 tot[3] = {0u, 0u, 0u}, sub_full = (bm + 15u) >> 4u;
    for (u32 base = 0u; base < count; base += 256u) {
        u32 b = base + tid, c = (b < count) ? tg_counts[b] : 0u;
        u32 t = c ? (c + bm - 1u) / bm : 0u;
        u32 v[3] = {c, t, c ? ((t - 1u) * sub_full + ((c - (t - 1u) * bm + 15u) >> 4u)) : 0u}, iv[3];
#pragma unroll
        for (u32 i = 0u; i < 3u; i++) { iv[i] = wscan(v[i]); if (lane == 31u) wsum[i][warp] = iv[i]; }
        prim::lds_barrier();
        if (warp == 0u) {
#pragma unroll
            for (u32 i = 0u; i < 3u; i++) { u32 w = wscan(lane < 8u ? wsum[i][lane] : 0u); if (lane < 8u) wsum[i][lane] = w; }
        }
        prim::lds_barrier();
        u32 o[3];
#pragma unroll
        for (u32 i = 0u; i < 3u; i++) { o[i] = tot[i] + (iv[i] - v[i]) + (warp ? wsum[i][warp - 1u] : 0u); tot[i] += wsum[i][7]; }
        if (b < count) emit(b, o[0], o[1], o[2], c, true);
        if (base + 256u < count) prim::lds_barrier();
    }
    if (tid == 0u) { meta[0] = emit(count, tot[0], tot[1], tot[2], tg_counts[count], false); meta[1] = tot[2]; }
    prim::lds_barrier();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r], b = (raw >= first && raw - first < count) ? (raw - first) : count;
        order[__hip_atomic_fetch_add(&tg_cursor[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)] = r;
    }
}

#if defined(__GFX12__)
struct rocm_prep_smem {
    alignas(16) u8 fp8[8][16][16];
    float sc[16];
};
#else
union rocm_prep_smem {
    alignas(16) _Float16 f16[8][16][16];
    struct {
        alignas(16) u8 i8[8][16][16];
        float sc[16];
    } a8;
};
#endif

// Rotates one 16-row subtile into packed WMMA layout.
template <bool A8 = false>
TESSERA_FN void rocm_prep_emit(
    rocm_prep_smem& sm, const float x0[4], const float x1[4], const float su_v[4], u16* out,
    u32 ib, u32 total_sub, u32 st, u32 ti, u32 r0, u32 nr, u32 turned, u32 tid, u32 j, u32 lane) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    u32 u = lane >> 2u, kk = (lane & 3u) << 2u;
#pragma unroll
    for (u32 pass = 0u; pass < 2u; pass++) {
        u32 r = j + (pass << 3u);
        float v[4];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = (pass == 0u) ? x0[i] : x1[i];
        if (r0 + r < nr && turned != 0u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] *= su_v[i];
            trellis::wht128(v, trellis::INV_SQRT128);
        }
#if defined(__GFX12__)
        float amax = prim::wave_max_f32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        float inv = (amax > 1e-35f) ? (448.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        if (lane == 0u) sm.sc[r] = amax * (1.0f / 448.0f);
        *reinterpret_cast<u32*>(&sm.fp8[u][r ^ u][kk]) = prim::to_e4m3x4(make_float4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv));
#else
        if constexpr (A8) {
            float amax = prim::wave_max_f32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            float inv = (amax > 1e-35f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
            if (lane == 0u) sm.a8.sc[(r & 1u) * 8u + (r >> 1u)] = amax * ((4.0f * trellis::MUL1_SCALE) / 127.0f);
            *reinterpret_cast<u32*>(&sm.a8.i8[u][r ^ u][kk]) = rocm_pack_i8x4(v, inv);
        } else {
            *reinterpret_cast<f16x4*>(&sm.f16[u][r ^ u][kk]) = (f16x4){static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]), static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
        }
#endif
    }
    prim::lds_barrier();
#if defined(__GFX12__)
    u8* dst_b = reinterpret_cast<u8*>(out + (u64(ib) * total_sub + st + ti) * 2048u);
    if (tid < 128u) { u32 su_i = tid >> 4u, sr = tid & 15u; reinterpret_cast<uint4*>(dst_b)[tid] = *reinterpret_cast<const uint4*>(&sm.fp8[su_i][sr ^ su_i][0]); }
    else if (tid < 144u) reinterpret_cast<float*>(dst_b + 2048u)[tid - 128u] = sm.sc[tid - 128u];
#else
    if constexpr (A8) {
        u8* dst_b = reinterpret_cast<u8*>(out) + (u64(ib) * total_sub + st + ti) * 2112u;
        if (tid < 128u) { u32 su_i = tid >> 4u, sr = tid & 15u; reinterpret_cast<uint4*>(dst_b)[tid] = *reinterpret_cast<const uint4*>(&sm.a8.i8[su_i][sr ^ su_i][0]); }
        else if (tid < 144u) reinterpret_cast<float*>(dst_b + 2048u)[tid - 128u] = sm.a8.sc[tid - 128u];
    } else {
        u32 su_i = tid >> 5u, rem = tid & 31u, sr = rem >> 1u, half = (rem & 1u) << 3u;
        uint4* dst = reinterpret_cast<uint4*>(out + (u64(ib) * total_sub + st + ti) * 2048u);
        dst[tid] = *reinterpret_cast<const uint4*>(&sm.f16[su_i][sr ^ su_i][half]);
    }
#endif
}

template <bool PAIR, bool A8 = false>
TESSERA_FN void rocm_prep_run(
    const float* x, const u32* meta, const float* su0, const float* su1, u16* out, u32 rows, u32 k,
    u32 count, u32 repeat, u32 bm, u32 turned, u32 pre_sub) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, ib = blockIdx.x, t = blockIdx.y;
    if (ib >= (k >> 7u) || t >= meta[0]) return;
    u32 total_sub = meta[1], e = meta[2u + 4u * t];
    if (e == count) return;
    u32 start = meta[3u + 4u * t], nr = meta[4u + 4u * t], st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * rocm_max_tiles(rows, count, bm);
    u32 k_off = (ib << 7u) + (lane << 2u), rem_t = (nr + 15u) >> 4u;
    bool pow2_rep = (repeat & (repeat - 1u)) == 0u;
    u32 rep_shift = pow2_rep ? u32(__ffs(repeat) - 1) : 0u;
    float sg[4], su[4];
    if (turned != 0u) trellis::load4(su0 + u64(e) * k + k_off, sg);
    if constexpr (PAIR) trellis::load4(su1 + u64(e) * k + k_off, su);
    __shared__ rocm_prep_smem sm;
    u16* out1 = PAIR
        ? (A8 ? reinterpret_cast<u16*>(reinterpret_cast<u8*>(out) + u64(pre_sub) * u64(k >> 7u) * 2112ull)
              : (out + u64(pre_sub) * u64(k) * 16ull))
        : out;
    for (u32 ti = 0u; ti < rem_t; ti++) {
        u32 r0 = ti << 4u;
        float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r0 + j < nr) {
            u32 oid0 = order[start + r0 + j];
            u32 row0 = pow2_rep ? (oid0 >> rep_shift) : (oid0 / repeat);
            trellis::load4(x + u64(row0) * k + k_off, v0);
        }
        if (r0 + j + 8u < nr) {
            u32 oid1 = order[start + r0 + j + 8u];
            u32 row1 = pow2_rep ? (oid1 >> rep_shift) : (oid1 / repeat);
            trellis::load4(x + u64(row1) * k + k_off, v1);
        }
        rocm_prep_emit<A8>(sm, v0, v1, sg, out, ib, total_sub, st, ti, r0, nr, turned, tid, j, lane);
        if constexpr (PAIR) {
            prim::lds_barrier();
            rocm_prep_emit<A8>(sm, v0, v1, su, out1, ib, total_sub, st, ti, r0, nr, 1u, tid, j, lane);
        }
        if (ti + 1u < rem_t) prim::lds_barrier();
    }
}

#define ROCM_PREP_DEF(NAME, A8)                                                                \
    extern "C" __global__ ROCM_MOE_PREP_BOUNDS void NAME(                                      \
        const float* x, const u32* meta, const float* su, u16* out, u32 rows, u32 k,           \
        u32 count, u32 repeat, u32 bm, u32 turned) {                                           \
        rocm_prep_run<false, A8>(x, meta, su, su, out, rows, k, count, repeat, bm, turned, 0u);\
    }
#define ROCM_PREP_PAIR_DEF(NAME, A8)                                                           \
    extern "C" __global__ ROCM_MOE_PREP_BOUNDS void NAME(                                      \
        const float* x, const u32* meta, const float* sug, const float* suu, u16* out,         \
        u32 rows, u32 k, u32 count, u32 repeat, u32 bm, u32 pre_sub) {                         \
        rocm_prep_run<true, A8>(x, meta, sug, suu, out, rows, k, count, repeat, bm, 1u, pre_sub);\
    }
ROCM_PREP_DEF(rocm_pick_prep, false)
ROCM_PREP_DEF(rocm_pick_prep_a8, true)
ROCM_PREP_PAIR_DEF(rocm_pick_prep_pair, false)
ROCM_PREP_PAIR_DEF(rocm_pick_prep_pair_a8, true)
#undef ROCM_PREP_DEF
#undef ROCM_PREP_PAIR_DEF

#define ROCM_PF_BOOK_DEF(NAME, NT, BOOK, W, A8)                                                \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w, const u32* meta, const float* sv, const float* extra,     \
        float* out, u32 rows, u32 n, u32 k, u32 count, u32 bits, u32, u32, u32 post,           \
        float cap, const float* mix_w, u32 mix_k) {                                            \
        if (rocm_pf_zero(out, rows, n, mix_k)) return;                                         \
        __shared__ rocm_pf_smem<NT, W, A8> sm; __shared__ u32 row_ids[16u * NT];               \
        u32 ob, split, e, ek, nr, st; const u8* mat;                                           \
        if (!rocm_pf_start<16u * NT>(w, meta, out, rows, n, k, count, bits, mix_k ? 0u : 1u, row_ids, ob, split, e, ek, nr, st, mat)) return; \
        u32 tsub = meta[1];                                                                    \
        if constexpr (W == 2304u) rocm_pf_body<9u, BOOK, NT, true, W, A8>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr, mix_w, mix_k); \
        else if (ek == 4u) rocm_pf_body<4u, BOOK, NT, true, W, A8>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr, mix_w, mix_k); \
        else if (ek == 6u) rocm_pf_body<6u, BOOK, NT, true, W, A8>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr, mix_w, mix_k); \
        else rocm_pf_body<8u, BOOK, NT, true, W, A8>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr, mix_w, mix_k); \
    }

#define ROCM_PF_GEN_DEF(NAME, NT)                                                              \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w, const u32* meta, const float* sv, const float* extra,     \
        float* out, u32 rows, u32 n, u32 k, u32 count, u32 bits, u32 book, u32 turned,         \
        u32 post, float cap, const float* mix_w, u32 mix_k) {                                  \
        if (rocm_pf_zero(out, rows, n, mix_k)) return;                                         \
        __shared__ rocm_pf_smem<NT> sm; __shared__ u32 row_ids[16u * NT];                      \
        u32 ob, split, e, ek, nr, st; const u8* mat;                                           \
        if (!rocm_pf_start<16u * NT>(w, meta, out, rows, n, k, count, bits, mix_k ? 0u : 1u, row_ids, ob, split, e, ek, nr, st, mat)) return; \
        u32 tsub = meta[1];                                                                    \
        ROCM_DISPATCH_BOOK(CALL_PF_##NT, book, turned != 0u)                                   \
    }

#define CALL_PF_1u(B, T, P) rocm_pf_bits<B, 1u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek, mix_w, mix_k)
#define CALL_PF_2u(B, T, P) rocm_pf_bits<B, 2u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek, mix_w, mix_k)
#define CALL_PF_4u(B, T, P) rocm_pf_bits<B, 4u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek, mix_w, mix_k)
#define CALL_PF_8u(B, T, P) rocm_pf_bits<B, 8u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek, mix_w, mix_k)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_pmcgx, 1u, trellis::BOOK_PMCGX, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_pmcgx, 2u, trellis::BOOK_PMCGX, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_pmcgx, 4u, trellis::BOOK_PMCGX, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_pmcgx, 8u, trellis::BOOK_PMCGX, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_mul1, 1u, trellis::BOOK_MUL1, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_mul1, 2u, trellis::BOOK_MUL1, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_mul1, 4u, trellis::BOOK_MUL1, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_mul1, 8u, trellis::BOOK_MUL1, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_p16, 1u, trellis::BOOK_PMUL1X_F16, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_p16, 2u, trellis::BOOK_PMUL1X_F16, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_p16, 4u, trellis::BOOK_PMUL1X_F16, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_p16, 8u, trellis::BOOK_PMUL1X_F16, 2048u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_p16k9, 1u, trellis::BOOK_PMUL1X_F16, 2304u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_p16k9, 2u, trellis::BOOK_PMUL1X_F16, 2304u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_p16k9, 4u, trellis::BOOK_PMUL1X_F16, 2304u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_p16k9, 8u, trellis::BOOK_PMUL1X_F16, 2304u, false)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_p16_a8, 1u, trellis::BOOK_PMUL1X_F16, 2048u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_p16_a8, 2u, trellis::BOOK_PMUL1X_F16, 2048u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_p16_a8, 4u, trellis::BOOK_PMUL1X_F16, 2048u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_p16_a8, 8u, trellis::BOOK_PMUL1X_F16, 2048u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf16_p16k9_a8, 1u, trellis::BOOK_PMUL1X_F16, 2304u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf32_p16k9_a8, 2u, trellis::BOOK_PMUL1X_F16, 2304u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf64_p16k9_a8, 4u, trellis::BOOK_PMUL1X_F16, 2304u, true)
ROCM_PF_BOOK_DEF(rocm_pick_pf128_p16k9_a8, 8u, trellis::BOOK_PMUL1X_F16, 2304u, true)
ROCM_PF_GEN_DEF(rocm_pick_pf16_gen, 1u)
ROCM_PF_GEN_DEF(rocm_pick_pf32_gen, 2u)
ROCM_PF_GEN_DEF(rocm_pick_pf64_gen, 4u)
ROCM_PF_GEN_DEF(rocm_pick_pf128_gen, 8u)
// Decodes trellis experts into tile-packed E4M3 weights.
template <u32 BOOK>
TESSERA_FN void rocm_dec_e4m3_run(const u8* w, u8* dst, u32 n, u32 k, u32 count, u32 bits) {
    __shared__ rocm_dec_smem sm;
    u32 ob = blockIdx.x, e = blockIdx.y;
    if (ob >= (n >> 7u) || e >= count) return;
    u32 ek;
    const u8* mat = rocm_picked_mat(w, n, k, bits, e, ek);
    if (ek == 4u) rocm_dec_e4m3_body<4u, BOOK>(sm, w, mat, dst, n, k, e, ob);
    else if (ek == 6u) rocm_dec_e4m3_body<6u, BOOK>(sm, w, mat, dst, n, k, e, ob);
    else rocm_dec_e4m3_body<8u, BOOK>(sm, w, mat, dst, n, k, e, ob);
}
extern "C" __global__ ROCM_MOE_AUX_BOUNDS void rocm_decode_e4m3(
    const u8* w, u8* dst, u32 n, u32 k, u32 count, u32 bits) {
    rocm_dec_e4m3_run<trellis::BOOK_PMCGX>(w, dst, n, k, count, bits);
}
extern "C" __global__ ROCM_MOE_AUX_BOUNDS void rocm_decode_e4m3_mul1(
    const u8* w, u8* dst, u32 n, u32 k, u32 count, u32 bits) {
    rocm_dec_e4m3_run<trellis::BOOK_MUL1>(w, dst, n, k, count, bits);
}

#define ROCM_PF_E4M3_DEF(NAME, NT)                                                             \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w_e4m3, const u32* meta, const float* sv, const float* extra,\
        float* out, u32 rows, u32 n, u32 k, u32 count, u32, u32, u32, u32 post, float cap,     \
        const float* mix_w, u32 mix_k) {                                                       \
        if (rocm_pf_zero(out, rows, n, mix_k)) return;                                         \
        __shared__ rocm_pf_e4m3_smem sm; __shared__ u32 row_ids[16u * NT];                     \
        u32 ob, split, e, nr, st;                                                              \
        if (!rocm_pf_tile_init<16u * NT>(meta, out, rows, n, count, mix_k ? 0u : 1u, row_ids, ob, split, e, nr, st)) return; \
        if constexpr (NT == 8u) {                                                              \
            if (nr <= 64u) {                                                                   \
                rocm_pf_e4m3_body<4u>(sm, row_ids, pre, w_e4m3, sv, extra, out, n, k, post, cap, e, ob, st, meta[1], nr, mix_w, mix_k); \
                return;                                                                        \
            }                                                                                  \
        }                                                                                      \
        rocm_pf_e4m3_body<NT>(sm, row_ids, pre, w_e4m3, sv, extra, out, n, k, post, cap, e, ob, st, meta[1], nr, mix_w, mix_k); \
    }

ROCM_PF_E4M3_DEF(rocm_pick_pf64_e4m3, 4u)
ROCM_PF_E4M3_DEF(rocm_pick_pf128_e4m3, 8u)
#undef ROCM_PF_E4M3_DEF
#undef CALL_PF_1u
#undef CALL_PF_2u
#undef CALL_PF_4u
#undef CALL_PF_8u
#undef ROCM_PF_BOOK_DEF
#undef ROCM_PF_K9_DEF
#undef ROCM_PF_GEN_DEF
#undef ROCM_DISPATCH_BOOK
#undef ROCM_BY_WIDTH
#undef ROCM_MOE_BOUNDS
#undef ROCM_MOE_PREP_BOUNDS
#undef ROCM_MOE_RED_BOUNDS
#undef ROCM_MOE_AUX_BOUNDS
#undef ROCM_MOE_THREADS
#undef ROCM_MOE_RED_THREADS

#endif
