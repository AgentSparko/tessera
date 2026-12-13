#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/trellis>
#include <tessera/1/matmul>
using namespace tessera;
#if defined(TRELLIS_K6)
#define ptr_k2_gen ptr_k6_gen
#define ptr_pf1_k2_gen ptr_pf1_k6_gen
#define ptr_pf2_k2_gen ptr_pf2_k6_gen
#define ptr_pf4_k2_gen ptr_pf4_k6_gen
#elif defined(TRELLIS_K5)
#define ptr_k2_gen ptr_k5_gen
#define ptr_pf1_k2_gen ptr_pf1_k5_gen
#define ptr_pf2_k2_gen ptr_pf2_k5_gen
#define ptr_pf4_k2_gen ptr_pf4_k5_gen
#elif defined(TRELLIS_K4P5)
#define dtr_k2_gen1 dtr_k4p5_gen1
#define dtr_k2_gen2 dtr_k4p5_gen2
#define dtr_k2_gen4 dtr_k4p5_gen4
#define ptr_k2_gen ptr_k4p5_gen
#define ptr_pf1_k2_gen ptr_pf1_k4p5_gen
#define ptr_pf2_k2_gen ptr_pf2_k4p5_gen
#define ptr_pf4_k2_gen ptr_pf4_k4p5_gen
#endif
constexpr u32 DTR_THREADS = 256u;
constexpr u32 PTR_RED_THREADS = 32u;
#ifndef DTR_EPI
#define DTR_EPI 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define DTR_T1_DEF 2
#else
#define DTR_T1_DEF 4
#endif
#ifndef DTR_T1_BLK
#define DTR_T1_BLK DTR_T1_DEF
#endif
#ifndef DTR_T2_BLK
#if defined(MMA_ONLY_M1F) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_T2_BLK 4
#else
#define DTR_T2_BLK 2
#endif
#endif
#ifndef DTR_T4_BLK
#define DTR_T4_BLK 2
#endif
#ifndef DTR_GEN_BLK
#define DTR_GEN_BLK 2
#endif
#ifndef DTR_RED_BLK
#define DTR_RED_BLK 4
#endif
// Names a pmul1x hand entry from `MMA_ONLY_K`.
#define MMA_CAT3(a, b, c) a##b##c
#define MMA_NAME3(a, b, c) MMA_CAT3(a, b, c)
#if defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 6
#if MMA_ONLY_K2 == 3
#define MMA_Q7X_TAG k0p75
#elif MMA_ONLY_K2 == 4
#define MMA_Q7X_TAG k1
#else
#define MMA_Q7X_TAG k1p25
#endif
#endif
#ifndef PTR_CHUNK
#define PTR_CHUNK 4u
#endif
#ifndef PTR_K3_MIN_BLOCKS
#define PTR_K3_MIN_BLOCKS DTR_T1_DEF
#endif
#ifndef PTR_GEN_MIN_BLOCKS
#define PTR_GEN_MIN_BLOCKS 2
#endif
#ifndef PTR_EVICT
#define PTR_EVICT 1
#endif
#ifndef PTR_RED_MIN_BLOCKS
#define PTR_RED_MIN_BLOCKS 8
#endif
#if defined(TESSERA_CUDA)
#if defined(PTR_ONLY_REDUCE)
// Sums picked split-K partials in order and applies picked epilogue.
extern "C" __global__ __launch_bounds__(PTR_RED_THREADS, PTR_RED_MIN_BLOCKS) void ptr_split_reduce(
    const float* part, const u32* ids, const float* sv, const trellis::o_t* extra,
    trellis::y_t* out, u32 rows, u32 n, u32 count, u32 first, u32 ks, u32 turned, u32 post,
    float cap) {
    u32 ob = blockIdx.x, r = blockIdx.y, nblk = n >> 7u;
    if (ob >= nblk || r >= rows) return;
    u32 lane = threadIdx.x, base = (ob << 7u) + (lane << 2u), raw = ids[r];
    if (raw < first || raw - first >= count) {
        trellis::store_y4(out + u64(r) * n + base, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    const float* pb = part + (u64(r) * nblk + ob) * ks * 128u + (lane << 2u);
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 p = 0u; p < ks; p++) {
        float4 w = trellis::ld_cg_f4(pb + u64(p) * 128u);
        v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
    }
    if (turned != 0u) {
        trellis::picked_post(v, sv, n, raw - first, r, base, post, cap,
                             [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
    }
    trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
}
#else

// Rotates one 128-vector and stores a B fragment.
template <bool TURNED>
static __device__ __forceinline__ void stage_row(const trellis::x_t* xp, const float (&sc)[4], u32* tab,
                                                 u32 row, u32 lane) {
    float v[4];
    trellis::load_x4(xp, v);
    if constexpr (TURNED) {
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    trellis::store_bfrag(tab, row, lane, v);
}

using dtr_smem = trellis::stage_smem<float[32][128], trellis::runtime_words>;
using dtr_wide_smem = trellis::stage_smem<float[32][128], 3072u>;
using ptr_smem = trellis::stage_smem<float[128], trellis::runtime_words>;
template <typename Out, u32 W>
union alignas(16) stage_db_smem { struct { u32 btab[2048]; u32 wtiles[2][W]; } k; Out out; };
template <typename S> struct is_db_smem { static constexpr bool value = false; };
template <typename Out, u32 W> struct is_db_smem<stage_db_smem<Out, W>> { static constexpr bool value = true; };
#if defined(MMA_K2_BOOK) && defined(MMA_K2_BITS) && defined(MMA_K2_TURNED) && defined(MMA_K2_SPLIT) \
    && (MMA_K2_BITS >= 3 && MMA_K2_BITS <= 8)
#define MMA_K2_SPEC 1
using dtr_db1_smem = stage_db_smem<float[8][128], 256u * MMA_K2_BITS>;
using dtr_db2_smem = stage_db_smem<float[16][128], 256u * MMA_K2_BITS>;
#else
#define MMA_K2_SPEC 0
#endif

#ifndef PTR_ONLY_SPLIT

static __device__ __forceinline__ float4 dtr_apply_epi4(
    const trellis::o_t* other, const u8* bias_p, u32 r, u32 n, u32 base, u32 mode, float4 val) {
#if DTR_EPI != 0
    constexpr u32 eb = u32(DTR_EPI);
    u32 em = eb | (mode & 0xFFFFFFF0u);
    float v[4] = {val.x, val.y, val.z, val.w};
    float bias[4] = {};
    if constexpr (eb == EPI_BIAS || eb == EPI_GELU_TANH || eb == EPI_GELU || eb == EPI_BIAS_SILU) {
        trellis::load_o4(other + base, bias);
    } else if constexpr (eb == EPI_BIAS_ADD) {
        matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
    }
    matmul::apply_epi4(other, u64(r) * n + base, bias, v, em);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    (void)other; (void)bias_p; (void)r; (void)n; (void)base; (void)mode;
    return val;
#endif
}

static __device__ __forceinline__ void dtr_reduce_rows(
    const float* part, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 ob, u32 r0, u32 nr, u32 m, u32 n,
    u32 ks, bool turned, u32 mode, u32 j, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned) trellis::load4(svh + base, sc);
    u64 ob_base = u64(ob) * ks * m * 128u + (lane << 2u);
    u64 p_stride = u64(m) * 128u;
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pb = part + ob_base + u64(r) * 128u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 p = 0u; p < ks; p++) {
            float4 w = trellis::ld_cg_f4(pb + u64(p) * p_stride);
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        if (turned) {
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        }
        float4 y = dtr_apply_epi4(other, bias_p, r, n, base, mode, make_float4(v[0], v[1], v[2], v[3]));
        trellis::store_y4(out + u64(r) * n + base, y);
    }
}

template <bool TURNED>
static __device__ __forceinline__ void dtr_finish_split(
    const float* part, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32* cnt, u32& is_last,
    u32 ob, u32 nblk, u32 r0, u32 nr, u32 m, u32 n, u32 ks, u32 mode, u32 tid, u32 j, u32 lane) {
    prim::block_sync();
    u32 cidx = blockIdx.y * nblk + ob;
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    dtr_reduce_rows(part, svh, other, bias_p, out, ob, r0, nr, m, n, ks, TURNED, mode, j, lane);
}

template <u32 K2, u32 BOOK, u32 NT, bool TURNED, typename RowOf, typename S>
static __device__ __forceinline__ void mma_tile(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, u32 ib0, u32 blk_per,
    u32 ob, u32 n, u32 k, u32 nr, RowOf row_of, S& sm, float acc[NT][4]) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>, CHUNK = 4u / NT;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u) : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    const u8* gb = mat + local * TB; bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    trellis::Sm70Acc acc_q[NT]; trellis::sm70_zero<NT>(acc_q); auto& dst_acc = acc_q;
#else
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    auto& dst_acc = acc;
#endif
    if constexpr (K2 == 8u && !is_db_smem<S>::value && BOOK != trellis::BOOK_PMUL1X_F16 && BOOK != trellis::BOOK_Q7X) {
        if (blk_per == 1u) {
            trellis::blk_direct_k4<BOOK, NT>(gb, j, lane, wm, sm.k.btab, [&]() {
                if (j < nr) {
                    u32 col = (ib0 << 7u) + (lane << 2u);
                    float sc[4];
                    if constexpr (TURNED) trellis::load4(su + col, sc);
                    for (u32 r = j; r < nr; r += 8u)
                        stage_row<TURNED>(x + u64(row_of(r)) * k + col, sc, sm.k.btab + (r >> 3u) * 512u, r & 7u, lane);
                }
            }, dst_acc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            trellis::sm70_flush<NT>(acc_q, acc, lane);
#endif
            trellis::scale_acc<BOOK, NT>(acc);
            return;
        }
    }
    u32 nw[trellis::blk_regs_b<K2, BOOK>]; trellis::blk_load_b<K2, BOOK, true>(gb, tid, aligned, nw);
    u32 buf = 0u;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
        if (b < nb && r_base < nr) {
            u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(su + col, sc);
            u32 r = r_base;
            if constexpr (NT == 2u && BOOK == trellis::BOOK_MUL1_F16) {
                for (; r + wpb < nr; r += 2u * wpb) {
                    float v0[4], v1[4]; u32 r2 = r + wpb;
                    trellis::load_x4(x + u64(row_of(r)) * k + col, v0);
                    trellis::load_x4(x + u64(row_of(r2)) * k + col, v1);
                    if constexpr (TURNED) {
                        for (u32 i = 0u; i < 4u; i++) { v0[i] *= sc[i]; v1[i] *= sc[i]; }
                        trellis::wht128(v0, trellis::INV_SQRT128); trellis::wht128(v1, trellis::INV_SQRT128);
                    }
                    trellis::store_bfrag(sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane, v0);
                    trellis::store_bfrag(sm.k.btab + ((r2 >> 3u) * nb + b) * 512u, r2 & 7u, lane, v1);
                }
            }
            for (; r < nr; r += wpb)
                stage_row<TURNED>(x + u64(row_of(r)) * k + col, sc, sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
        }
        if constexpr (is_db_smem<S>::value) {
            trellis::blk_stream_db_b<K2, BOOK, NT, trellis::blk_words_b<K2, BOOK>, true>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles, buf, sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
        } else {
            (void)buf; trellis::blk_stream_b<K2, BOOK, NT, true>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    trellis::sm70_flush<NT>(acc_q, acc, lane);
#endif
    trellis::scale_acc<BOOK, NT>(acc);
}

template <u32 NT>
static __device__ __forceinline__ void stage_acc(
    const float acc[NT][4], u32 nr, u32 col, u32 c, float (*out)[128]) {
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 lr = (ti << 3u) + (c << 1u);
        if (lr < nr) { out[lr][col] = acc[ti][0]; out[lr][col + 8u] = acc[ti][2]; }
        if (lr + 1u < nr) { out[lr + 1u][col] = acc[ti][1]; out[lr + 1u][col + 8u] = acc[ti][3]; }
    }
    prim::block_sync();
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED, bool SPLIT, typename S>
static __device__ __forceinline__ void dtr_body(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, const trellis::o_t* other, const u8* bias_p,
                                                u32 mode, u32 m, u32 n, u32 k, u32 ks,
                                                S& sm, u32& is_last) {
    u32 nblk = n >> 7u, ob = blockIdx.x % nblk, p = blockIdx.x / nblk, r0 = blockIdx.y * (8u * NT);
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per, ek;
    const u8* mat = trellis::expert_mat_b(w, n, k, K, BOOK, 0u, ek);
    float acc[NT][4];
    mma_tile<K, BOOK, NT, TURNED>(x, w, mat, suh, ib0, blk_per, ob, n, k, nr,
                                  [&](u32 r) { return r0 + r; }, sm, acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob) * ks + p) * m * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 r = r0 + (ti << 3u) + (c << 1u);
            if (r < m) { pp[u64(r) * 128u + col] = acc[ti][0]; pp[u64(r) * 128u + col + 8u] = acc[ti][2]; }
            if (r + 1u < m) { pp[u64(r + 1u) * 128u + col] = acc[ti][1]; pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3]; }
        }
        dtr_finish_split<TURNED>(part, svh, other, bias_p, out, cnt, is_last, ob, nblk, r0, nr, m, n, ks, mode, tid, j, lane);
    } else if constexpr (!TURNED && (DTR_EPI == 0)) {
        trellis::store_tile<NT>(out, r0, m, n, ob << 7u, col, c << 1u, acc);
    } else {
        stage_acc<NT>(acc, nr, col, c, sm.out);
        u32 base = (ob << 7u) + (lane << 2u);
        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if constexpr (TURNED) trellis::load4(svh + base, sc);
        for (u32 r = j; r < nr; r += 8u) {
            float v[4]; trellis::load4(&sm.out[r][lane << 2u], v);
            if constexpr (TURNED) { trellis::wht128(v, trellis::INV_SQRT128); for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i]; }
            float4 y = dtr_apply_epi4(other, bias_p, r0 + r, n, base, mode, make_float4(v[0], v[1], v[2], v[3]));
            trellis::store_y4(out + u64(r0 + r) * n + base, y);
        }
    }
}

template <u32 NT>
struct dtr_run {
    template <u32 K, u32 BOOK>
    struct at {
        template <typename S>
        static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, const trellis::o_t* other, const u8* bias_p,
                                                u32 mode, u32 m, u32 n, u32 k, u32 ks, u32 turned,
                                                S& sm, u32& is_last) {
            if (ks > 1u) {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, true>(x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, sm, is_last);
                else dtr_body<K, BOOK, NT, false, true>(x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, sm, is_last);
            } else {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, false>(x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, 1u, sm, is_last);
                else dtr_body<K, BOOK, NT, false, false>(x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, 1u, sm, is_last);
            }
        }
    };
};

#define DTR_DEF(NAME, K, BOOK, NT, TURNED, SPLIT, MIN_BLK)                                    \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, MIN_BLK) void NAME(                  \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt, const trellis::o_t* other, const u8* bias_p, u32 mode) {       \
        (void)bits; (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 is_last; \
        dtr_body<K, BOOK, NT, TURNED, SPLIT>(x, w, suh, svh, out, part, cnt, other, bias_p,   \
                                             mode, m, n, k, ks, sm, is_last);                 \
    }

#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 1
#define DTR_K4_PAIR(N, B, NT, BLK) DTR_DEF(N##s, 8u, B, NT, true, true, BLK) DTR_DEF(N, 8u, B, NT, true, false, BLK)
#if defined(MMA_ONLY_M1F)
#if defined(MMA_M1F_TURNED) && defined(MMA_M1F_SPLIT)
#define DTR_M1F_RUN(NT) dtr_body<MMA_ONLY_M1F, trellis::BOOK_MUL1_F16, NT, MMA_M1F_TURNED != 0, MMA_M1F_SPLIT != 0>( \
    x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, sm, is_last)
#else
#define DTR_M1F_RUN(NT) dtr_run<NT>::at<MMA_ONLY_M1F, trellis::BOOK_MUL1_F16>::run( \
    x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, turned, sm, is_last)
#endif
#define DTR_M1F_DEF(NAME, NT, MIN_BLK)                                                        \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, MIN_BLK) void NAME(                  \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 k2, u32 book, u32 turned,         \
        float* part, u32* cnt, const trellis::o_t* other, const u8* bias_p, u32 mode) {       \
        (void)k2; (void)book; (void)turned; __shared__ dtr_wide_smem sm; __shared__ u32 is_last; \
        DTR_M1F_RUN(NT);                                                                      \
    }

// mul1-f16 at half-bit width `MMA_ONLY_M1F`, 8 to 32 rows.
DTR_M1F_DEF(dtr_m1f1, 1u, DTR_T1_BLK)
DTR_M1F_DEF(dtr_m1f2, 2u, DTR_T2_BLK)
DTR_M1F_DEF(dtr_m1f4, 4u, DTR_T4_BLK)
#elif defined(MMA_ONLY_Q7X)
using dtr_q1_smem = stage_db_smem<float[8][128], 128u * MMA_ONLY_Q7X>; using dtr_q2_smem = stage_db_smem<float[16][128], 128u * MMA_ONLY_Q7X>;
#define DTR_Q7X_DEF(NAME, NT, BLK, SM) extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void NAME( \
    const trellis::x_t* x, const u8* w, const float* suh, const float* svh, trellis::y_t* out, u32 m, u32 n, \
    u32 k, u32 ks, u32 k4, u32 book, u32 turned, float* part, u32* cnt, const trellis::o_t* other, const u8* bias_p, u32 mode) { \
    (void)k4; (void)book; (void)turned; __shared__ SM sm; __shared__ u32 is_last; \
    dtr_body<MMA_ONLY_Q7X, trellis::BOOK_Q7X, NT, MMA_Q7X_TURNED != 0, MMA_Q7X_SPLIT != 0>(x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, sm, is_last); }
DTR_Q7X_DEF(dtr_q7x_1, 1u, DTR_T1_BLK, dtr_q1_smem) DTR_Q7X_DEF(dtr_q7x_2, 2u, DTR_T2_BLK, dtr_q2_smem) DTR_Q7X_DEF(dtr_q7x_4, 4u, DTR_T4_BLK, dtr_smem)
#elif defined(MMA_ONLY_DTR_PMCGX)
DTR_K4_PAIR(dtr_k4_pmcgx_t1, trellis::BOOK_PMCGX, 1u, DTR_T1_BLK)
DTR_K4_PAIR(dtr_k4_pmcgx_t2, trellis::BOOK_PMCGX, 2u, DTR_T2_BLK)
DTR_K4_PAIR(dtr_k4_pmcgx_t4, trellis::BOOK_PMCGX, 4u, DTR_T4_BLK)
#elif defined(MMA_ONLY_DTR_PMUL1X)
DTR_K4_PAIR(dtr_k4_pmul1x_t1, trellis::BOOK_PMUL1X, 1u, DTR_T1_BLK)
DTR_K4_PAIR(dtr_k4_pmul1x_t2, trellis::BOOK_PMUL1X, 2u, DTR_T2_BLK)
DTR_K4_PAIR(dtr_k4_pmul1x_t4, trellis::BOOK_PMUL1X, 4u, DTR_T4_BLK)
#elif !defined(MMA_ONLY_K2_GEN)
DTR_K4_PAIR(dtr_k4_t1, trellis::BOOK_MCG, 1u, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1s, 8u, trellis::BOOK_MCG, 1u, false, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1, 8u, trellis::BOOK_MCG, 1u, false, false, DTR_T1_BLK)
DTR_K4_PAIR(dtr_k4_t2, trellis::BOOK_MCG, 2u, DTR_T2_BLK)
DTR_K4_PAIR(dtr_k4_t4, trellis::BOOK_MCG, 4u, DTR_T4_BLK)
DTR_K4_PAIR(dtr_k4_mul1_t1, trellis::BOOK_MUL1, 1u, DTR_T1_BLK)
DTR_K4_PAIR(dtr_k4_mul1_t2, trellis::BOOK_MUL1, 2u, DTR_T2_BLK)
DTR_K4_PAIR(dtr_k4_mul1_t4, trellis::BOOK_MUL1, 4u, DTR_T4_BLK)
#if !defined(MMA_ONLY_DTR_K4)

#define DTR_GEN_DEF(NAME, NT)                                                                 \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_GEN_BLK) void NAME(              \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt, const trellis::o_t* other, const u8* bias_p, u32 mode) {       \
        __shared__ dtr_smem sm; __shared__ u32 is_last;                                       \
        trellis::by_book<dtr_run<NT>::at>(2u * bits, book, x, w, suh, svh, out, part, cnt,    \
                                          other, bias_p, mode, m, n, k, ks, turned, sm,       \
                                          is_last);                                           \
    }

// Generic dense trellis matmul, 8, 16 or 32 rows.
DTR_GEN_DEF(dtr_gen1, 1u)
DTR_GEN_DEF(dtr_gen2, 2u)
DTR_GEN_DEF(dtr_gen4, 4u)
#endif
#else
#if MMA_K2_SPEC
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && MMA_K2_SPLIT != 0
#define DTR_K2_BLK(NT, BLK) (((MMA_K2_BITS == 4 || (NT) == 4u) && (BLK) > 3) ? 3 : (BLK))
#else
#define DTR_K2_BLK(NT, BLK) (BLK)
#endif
#define DTR_K2_SM(SM) SM
#define DTR_K2_RUN(NT) dtr_body<MMA_K2_BITS, MMA_K2_BOOK, NT, MMA_K2_TURNED != 0, MMA_K2_SPLIT != 0>( \
    x, w, suh, svh, out, part, cnt, other, bias_p, mode, m, n, k, ks, sm, is_last)
#else
#define DTR_K2_BLK(NT, BLK) DTR_GEN_BLK
#define DTR_K2_SM(SM) dtr_smem
#define DTR_K2_RUN(NT) trellis::by_book<dtr_run<NT>::at, true, false>(k2, book, x, w, suh, svh, \
    out, part, cnt, other, bias_p, mode, m, n, k, ks, turned, sm, is_last)
#endif
#define DTR_K2_DEF(NAME, NT, BLK, SM)                                                         \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_K2_BLK(NT, BLK)) void NAME(      \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 k2, u32 book, u32 turned,         \
        float* part, u32* cnt, const trellis::o_t* other, const u8* bias_p, u32 mode) {       \
        (void)k2; (void)book; (void)turned; __shared__ DTR_K2_SM(SM) sm;                      \
        __shared__ u32 is_last; DTR_K2_RUN(NT);                                               \
    }
DTR_K2_DEF(dtr_k2_gen1, 1u, DTR_T1_BLK, dtr_db1_smem)
DTR_K2_DEF(dtr_k2_gen2, 2u, DTR_T2_BLK, dtr_db2_smem)
DTR_K2_DEF(dtr_k2_gen4, 4u, DTR_T4_BLK, dtr_smem)
#endif
#endif

// Resolves expert matrix and zeros off-rank output rows.
static __device__ __forceinline__ bool ptr_start(
    const u8* w, const u32* ids, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,
    u32 first, u32 bits, u32 book, u32& ob, u32& r, u32& raw, u32& ek, const u8*& mat) {
    ob = blockIdx.x; r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    u32 tid = threadIdx.x; raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (tid < 128u) trellis::store_y(out, u64(r) * n + (ob << 7u) + tid, 0.0f);
        return false;
    }
    u32 e = raw - first;
    if (bits != 0u && tid == 0u && ob == 0u) trellis::note_hit(w, e);
    mat = trellis::expert_mat_b(w, n, k, bits, book, e, ek); raw = e;
    return true;
}

#endif // !PTR_ONLY_SPLIT
template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_accum(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, u32 n, u32 k, u32 repeat,
    u32 raw, u32 ob, u32 r, u32 ib0, u32 ib1, ptr_smem& sm, float acc[1][4]) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>, CHUNK = PTR_CHUNK; constexpr bool EVICT = PTR_EVICT != 0;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = mat + local * TB + u64(ib0) * sG; bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u32 nw[trellis::blk_regs_b<K2, BOOK>]; trellis::blk_load_b<K2, BOOK, EVICT>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    trellis::Sm70Acc acc_q[1]; trellis::sm70_zero<1u>(acc_q); auto& dst_acc = acc_q;
#else
    acc[0][0] = 0.0f; acc[0][1] = 0.0f; acc[0][2] = 0.0f; acc[0][3] = 0.0f; auto& dst_acc = acc;
#endif
    const trellis::x_t* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(raw) * k) : nullptr;
    for (u32 c0 = ib0; c0 < ib1; c0 += CHUNK) {
        u32 nb = min(CHUNK, ib1 - c0);
        if (c0 > ib0) prim::block_sync();
        if (j < nb) {
            u32 col = ((c0 + j) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            stage_row<TURNED>(xr + col, sc, sm.k.btab + j * 512u, 0u, lane);
        }
        trellis::blk_stream_b<K2, BOOK, 1u, EVICT>(
            gb, sG, c0, nb, ib1, tid, j, aligned, wm, nw, sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    trellis::sm70_flush<1u>(acc_q, acc, lane);
#endif
    trellis::scale_acc<BOOK, 1u>(acc);
}

template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 r, ptr_smem& sm) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    float acc[1][4];
    ptr_accum<K2, BOOK, TURNED>(x, w, mat, su, n, k, repeat, raw, ob, r, 0u, k >> 7u, sm, acc);
    trellis::picked_epilogue<TURNED>(sm.out, acc[0][0], acc[0][2], sv, n, post, cap, raw, ob, r, j, lane,
        [&](u64 off, float ex[4]) { trellis::load_o4(extra + off, ex); },
        [&](u64 at, float val) { trellis::store_y(out, at, val); },
        [&](u64 at, float4 val) { trellis::store_y4(out + at, val); });
}

#ifdef PTR_ONLY_SPLIT

static __device__ __forceinline__ bool ptr_split_start(
    const u8* w, const u32* ids, u32 rows, u32 n, u32 k, u32 count, u32 first, u32 bits, u32 book, u32 ks,
    u32& ob, u32& p, u32& r, u32& raw, u32& ek, const u8*& mat) {
    u32 bx = blockIdx.x; ob = bx / ks; p = bx - ob * ks; r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    raw = ids[r];
    if (raw < first || raw - first >= count) return false;
    u32 e = raw - first;
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && p == 0u) trellis::note_hit(w, e);
    mat = trellis::expert_mat_b(w, n, k, bits, book, e, ek); raw = e;
    return true;
}

template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_split_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n, u32 k,
    u32 repeat, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
    u32 blk_per = k >> 7u, ib0 = (p * blk_per) / ks, ib1 = ((p + 1u) * blk_per) / ks;
    if (ib0 >= ib1) return;
    float acc[1][4];
    ptr_accum<K2, BOOK, TURNED>(x, w, mat, su, n, k, repeat, raw, ob, r, ib0, ib1, sm, acc);
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    prim::block_sync();
    if (c == 0u) { sm.out[col] = acc[0][0]; sm.out[col + 8u] = acc[0][2]; }
    prim::block_sync();
    if (j == 0u) {
        float* dst = part + ((u64(r) * (n >> 7u) + ob) * ks + p) * 128u + (lane << 2u);
        *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(sm.out + (lane << 2u));
    }
}

template <u32 K2, u32 BOOK>
struct ptr_split_run {
    static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n, u32 k, u32 repeat, u32 turned, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
        if (turned != 0u) ptr_split_body<K2, BOOK, true>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
        else ptr_split_body<K2, BOOK, false>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    }
};
template <u32 K2>
static __device__ __noinline__ void ptr_pmcgx_split_call(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n, u32 k, u32 repeat, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
    ptr_split_body<K2, trellis::BOOK_PMCGX, true>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
}
#define PTR_SK_K3_BLK (PTR_K3_MIN_BLOCKS > 4 ? 4 : PTR_K3_MIN_BLOCKS)
#define PTR_SK_GEN_BLK (PTR_GEN_MIN_BLOCKS > 4 ? 4 : PTR_GEN_MIN_BLOCKS)
#define PTR_BOOK_SK_DEF(NAME, K2, BOOK)                                                           \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_SK_K3_BLK) void NAME(                \
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part,         \
        u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, \
        u32 ks) {                                                                                 \
        (void)bits; (void)book; (void)turned; __shared__ ptr_smem sm;                             \
        u32 ob, p, r, raw, ek; const u8* mat;                                                     \
        if (!ptr_split_start(w, ids, rows, n, k, count, first, K2, BOOK, ks, ob, p, r, raw, ek, mat)) \
            return;                                                                               \
        ptr_split_body<K2, BOOK, true>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm); \
    }

#if defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 4
PTR_BOOK_SK_DEF(MMA_NAME3(ptr_k, MMA_ONLY_K, _pmul1x_sk), MMA_ONLY_K2, trellis::BOOK_PMUL1X)
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 0
PTR_BOOK_SK_DEF(MMA_NAME3(ptr_k, MMA_ONLY_K, _mcg_sk), MMA_ONLY_K2, trellis::BOOK_MCG)
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 6
PTR_BOOK_SK_DEF(MMA_NAME3(ptr_, MMA_Q7X_TAG, _q7x_sk), MMA_ONLY_K2, trellis::BOOK_Q7X)
#else
PTR_BOOK_SK_DEF(ptr_k3_pmcgx_sk_t, 6u, trellis::BOOK_PMCGX)
PTR_BOOK_SK_DEF(ptr_k4_pmcgx_sk_t, 8u, trellis::BOOK_PMCGX)
PTR_BOOK_SK_DEF(ptr_k2_mul1_sk, 4u, trellis::BOOK_MUL1)
PTR_BOOK_SK_DEF(ptr_k3_mul1_sk, 6u, trellis::BOOK_MUL1)
PTR_BOOK_SK_DEF(ptr_k4_mul1_sk, 8u, trellis::BOOK_MUL1)
#undef PTR_BOOK_SK_DEF

extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_SK_K3_BLK) void ptr_pmcgx_sk_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part, u32 rows,
    u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 ks) {
    (void)book; (void)turned; __shared__ ptr_smem sm; u32 ob, p, r, raw, ek; const u8* mat;
    if (!ptr_split_start(w, ids, rows, n, k, count, first, 2u * bits, trellis::BOOK_PMCGX, ks, ob, p, r, raw, ek, mat))
        return;
    if (ek == 4u) ptr_pmcgx_split_call<4u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    else if (ek == 6u) ptr_pmcgx_split_call<6u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    else ptr_pmcgx_split_call<8u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
}

extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_SK_GEN_BLK) void ptr_gen_sk(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part, u32 rows,
    u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 ks) {
    __shared__ ptr_smem sm; u32 ob, p, r, raw, ek; const u8* mat;
    if (!ptr_split_start(w, ids, rows, n, k, count, first, book == trellis::BOOK_Q7X ? bits : 2u * bits, book, ks, ob, p, r, raw, ek, mat))
        return;
    if (book == trellis::BOOK_Q7X) trellis::by_q7x<ptr_split_run>(ek, x, w, mat, su, part, n, k, repeat, turned, ks, raw, ob, p, r, sm);
    else trellis::by_book<ptr_split_run>(ek, book, x, w, mat, su, part, n, k, repeat, turned, ks, raw, ob, p, r, sm);
}
#endif

#else // !PTR_ONLY_SPLIT

template <u32 K, u32 BOOK>
struct ptr_run {
    static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv, const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 turned, u32 post, float cap, u32 raw, u32 ob, u32 r, ptr_smem& sm) {
        if (turned != 0u) ptr_body<K, BOOK, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
        else ptr_body<K, BOOK, false>(x, w, mat, su, sv, extra, out, n, k, repeat, 0u, 0.0f, raw, ob, r, sm);
    }
};
template <u32 K>
static __device__ __noinline__ void ptr_pmcgx_call(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv, const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap, u32 raw, u32 ob, u32 r, ptr_smem& sm) {
    ptr_body<K, trellis::BOOK_PMCGX, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
}
#define PTR_BOOK_DEF(NAME, K, BOOK)                                                              \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_K3_MIN_BLOCKS) void NAME(           \
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,    \
        const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,         \
        u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {            \
        (void)bits; (void)book; (void)turned; __shared__ ptr_smem sm;                            \
        u32 ob, r, raw, ek; const u8* mat;                                                       \
        if (!ptr_start(w, ids, out, rows, n, k, count, first, K, BOOK, ob, r, raw, ek, mat)) return; \
        ptr_body<K, BOOK, true>(x, w, mat, su, sv, extra, out, n, k, repeat,                     \
                                post, cap, raw, ob, r, sm);                                      \
    }
#define PTR_PMCGX_DEF(NAME, K) PTR_BOOK_DEF(NAME, K, trellis::BOOK_PMCGX)

#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 2
#if defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 4
PTR_BOOK_DEF(MMA_NAME3(ptr_k, MMA_ONLY_K, _pmul1x_t), MMA_ONLY_K2, trellis::BOOK_PMUL1X)
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 0
PTR_BOOK_DEF(MMA_NAME3(ptr_k, MMA_ONLY_K, _mcg_t), MMA_ONLY_K2, trellis::BOOK_MCG)
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 6
PTR_BOOK_DEF(MMA_NAME3(ptr_, MMA_Q7X_TAG, _q7x_t), MMA_ONLY_K2, trellis::BOOK_Q7X)
#elif !defined(MMA_ONLY_K2_GEN)
// Specialized rotated picked expert matmuls.
PTR_PMCGX_DEF(ptr_k3_pmcgx_t, 6u)
PTR_PMCGX_DEF(ptr_k4_pmcgx_t, 8u)
PTR_BOOK_DEF(ptr_k2_mul1_t, 4u, trellis::BOOK_MUL1)
PTR_BOOK_DEF(ptr_k3_mul1_t, 6u, trellis::BOOK_MUL1)
PTR_BOOK_DEF(ptr_k4_mul1_t, 8u, trellis::BOOK_MUL1)
#undef PTR_PMCGX_DEF
#undef PTR_BOOK_DEF

// Rotated PMCGX picked expert matmul for mixed or legacy widths.
extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_K3_MIN_BLOCKS) void ptr_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {
    (void)book; (void)turned; __shared__ ptr_smem sm; u32 ob, r, raw, ek; const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, 2u * bits, trellis::BOOK_PMCGX, ob, r, raw, ek, mat)) return;
    if (ek == 4u) ptr_pmcgx_call<4u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    else if (ek == 6u) ptr_pmcgx_call<6u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    else ptr_pmcgx_call<8u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
}

// Generic picked trellis expert matmul (uniform or mixed, MCG/MUL1/PMCGX).
extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_GEN_MIN_BLOCKS) void ptr_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {
    __shared__ ptr_smem sm; u32 ob, r, raw, ek; const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, book == trellis::BOOK_Q7X ? bits : 2u * bits, book, ob, r, raw, ek, mat)) return;
    if (book == trellis::BOOK_Q7X) trellis::by_q7x<ptr_run>(ek, x, w, mat, su, sv, extra, out, n, k, repeat, turned, post, cap, raw, ob, r, sm);
    else trellis::by_book<ptr_run>(ek, book, x, w, mat, su, sv, extra, out, n, k, repeat, turned, post, cap, raw, ob, r, sm);
}
#else
extern "C" __global__ __launch_bounds__(DTR_THREADS, PTR_GEN_MIN_BLOCKS) void ptr_k2_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 k2, u32 book, u32 turned, u32 post, float cap) {
    __shared__ ptr_smem sm; u32 ob, r, raw, ek; const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, k2, book, ob, r, raw, ek, mat)) return;
    trellis::by_book<ptr_run, true, false>(ek, book, x, w, mat, su, sv, extra, out, n, k, repeat, turned,
                                 post, cap, raw, ob, r, sm);
}
#endif
#endif

// Bucket of routed id `raw`. Off-rank ids share `count`.
static __device__ __forceinline__ u32 ptr_bucket(u32 raw, u32 count, u32 first) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

// Places rows `lo..hi` in order within buckets, from `base`.
static __device__ __forceinline__ void ptr_place(
    const u32* ids, u32* order, u32* base, u32 lo, u32 hi, u32 count, u32 first, u32 lane) {
    constexpr u32 BATCH = 8u;
    for (u32 w0 = lo; w0 < hi; w0 += 32u * BATCH) {
        u32 raw[BATCH];
#pragma unroll
        for (u32 i = 0u; i < BATCH; i++) {
            u32 r = w0 + i * 32u + lane;
            raw[i] = (r < hi) ? ids[r] : 0u;
        }
#pragma unroll
        for (u32 i = 0u; i < BATCH; i++) {
            u32 r = w0 + i * 32u + lane;
            u32 b = (r < hi) ? ptr_bucket(raw[i], count, first) : 0xFFFFFFFFu;
            u32 peers = __match_any_sync(0xFFFFFFFFu, b);
            u32 below = __popc(peers & ((1u << lane) - 1u));
            u32 at = (r < hi) ? base[b] : 0u;
            __syncwarp();
            if (r < hi) {
                order[at + below] = r;
                if (below == 0u) base[b] = at + __popc(peers);
            }
            __syncwarp();
        }
    }
}

// Groups routed row indices by expert into fixed-size tiles.
#ifdef PTR_GROUP_BLK
#define PTR_GROUP_BOUNDS __launch_bounds__(DTR_THREADS, PTR_GROUP_BLK)
#else
#define PTR_GROUP_BOUNDS __launch_bounds__(DTR_THREADS)
#endif
extern "C" __global__ PTR_GROUP_BOUNDS void ptr_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 sh[2048];
    __shared__ u32 runs_sh[8u * 1024u];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u, max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += 256u) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        atomicAdd(counts + ptr_bucket(raw, count, first), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += 256u) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 nt_b = (c > 0u) ? ((c + bm - 1u) / bm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 pc = __shfl_up_sync(0xFFFFFFFFu, c_sc, off);
            u32 pt = __shfl_up_sync(0xFFFFFFFFu, t_sc, off);
            if (lane >= off) { c_sc += pc; t_sc += pt; }
        }
        if (lane == 31u) { wc_tot[warp] = c_sc; wt_tot[warp] = t_sc; }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u;
            u32 vt = (lane < 8u) ? wt_tot[lane] : 0u;
#pragma unroll
            for (u32 off = 1u; off < 8u; off <<= 1u) {
                u32 pc = __shfl_up_sync(0xFFFFFFFFu, vc, off);
                u32 pt = __shfl_up_sync(0xFFFFFFFFu, vt, off);
                if (lane >= off) { vc += pc; vt += pt; }
            }
            if (lane < 8u) { wc_tot[lane] = vc; wt_tot[lane] = vt; }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * bm;
                u32 t_idx = t_pre + i;
                tiles[3u * t_idx] = b;
                tiles[3u * t_idx + 1u] = c_pre + off;
                tiles[3u * t_idx + 2u] = min(bm, c - off);
            }
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + 256u < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    // Warps place runs of rows, so bucket rows keep order.
    if (buckets > 1024u || rows <= 64u) {
        if (warp == 0u) ptr_place(ids, order, cursor, 0u, rows, count, first, lane);
        return;
    }
    u32 span = (rows + 7u) >> 3u, lo = min(rows, warp * span), hi = min(rows, lo + span);
    u32* run = runs_sh + warp * buckets;
    for (u32 b = lane; b < buckets; b += 32u) run[b] = 0u;
    __syncwarp();
    for (u32 r = lo + lane; r < hi; r += 32u) atomicAdd(run + ptr_bucket(ids[r], count, first), 1u);
    prim::block_sync();
    for (u32 b = tid; b < buckets; b += 256u) {
        u32 at = cursor[b];
        for (u32 w = 0u; w < 8u; w++) {
            u32 c = runs_sh[w * buckets + b];
            runs_sh[w * buckets + b] = at;
            at += c;
        }
    }
    prim::block_sync();
    ptr_place(ids, order, run, lo, hi, count, first, lane);
}

template <u32 NT>
static __device__ __forceinline__ bool ptr_pf_start(
    const u8* w, const u32* meta, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 first,
    u32 bits, u32 book, u32& ob, u32& raw, u32& nr, u32& ek, const u8*& mat, u32 sm_rids[32]) {
    ob = blockIdx.x;
    u32 t = blockIdx.y, tid = threadIdx.x;
    if (ob >= (n >> 7u) || t >= meta[0]) return false;
    const u32* tiles = meta + 1u;
    const u32* order = tiles + 3u * min(rows, (rows / (8u * NT)) + count + 1u);
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u];
    nr = tiles[3u * t + 2u];
    if (tid < nr) sm_rids[tid] = order[off + tid];
    prim::block_sync();
    if (b >= count) {
        for (u32 r = tid >> 7u; r < nr; r += 2u) {
            trellis::store_y(out, u64(sm_rids[r]) * n + (ob << 7u) + (tid & 127u), 0.0f);
        }
        return false;
    }
    (void)first; raw = b;
    if (bits != 0u && tid == 0u && ob == 0u && (t == 0u || tiles[3u * (t - 1u)] != b)) {
        trellis::note_hit(w, b);
    }
    mat = trellis::expert_mat_b(w, n, k, bits, book, b, ek);
    return true;
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED, typename S = dtr_smem>
static __device__ __forceinline__ void ptr_pf_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 nr, S& sm, u32 sm_rids[32]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    float acc[NT][4];
    mma_tile<K, BOOK, NT, TURNED>(x, w, mat, TURNED ? (su + u64(raw) * k) : nullptr, 0u, k >> 7u,
                                  ob, n, k, nr, [&](u32 r) { return sm_rids[r] / repeat; }, sm,
                                  acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (!TURNED) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 lr = (ti << 3u) + (c << 1u);
            if (lr < nr) {
                u64 at = u64(sm_rids[lr]) * n + (ob << 7u) + col;
                trellis::store_y(out, at, acc[ti][0]); trellis::store_y(out, at + 8u, acc[ti][2]);
            }
            if (lr + 1u < nr) {
                u64 at = u64(sm_rids[lr + 1u]) * n + (ob << 7u) + col;
                trellis::store_y(out, at, acc[ti][1]); trellis::store_y(out, at + 8u, acc[ti][3]);
            }
        }
    } else {
        stage_acc<NT>(acc, nr, col, c, sm.out);
        u32 base = (ob << 7u) + (lane << 2u);
        for (u32 r = j; r < nr; r += 8u) {
            u32 row_id = sm_rids[r];
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            trellis::picked_post(v, sv, n, raw, row_id, base, post, cap,
                                 [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
            trellis::store_y4(out + u64(row_id) * n + base, make_float4(v[0], v[1], v[2], v[3]));
        }
    }
}

template <u32 NT, u32 K>
struct ptr_pf_pmcgx_run {
    static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv, const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap, u32 raw, u32 ob, u32 nr, dtr_smem& sm, u32 sm_rids[32]) {
        ptr_pf_body<K, trellis::BOOK_PMCGX, NT, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, sm_rids);
    }
};
template <u32 NT>
struct ptr_pf_run {
    template <u32 K, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv, const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 turned, u32 post, float cap, u32 raw, u32 ob, u32 nr, dtr_smem& sm, u32 sm_rids[32]) {
            if (turned != 0u) ptr_pf_body<K, BOOK, NT, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, sm_rids);
            else ptr_pf_body<K, BOOK, NT, false>(x, w, mat, su, sv, extra, out, n, k, repeat, 0u, 0.0f, raw, ob, nr, sm, sm_rids);
        }
    };
};
#define PTR_PF_ARGS                                                                           \
    const trellis::x_t* x, const u8* w, const u32* meta, const float* su, const float* sv,    \
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,          \
    u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap
#define PTR_PF_BOOK(NAME, K, BOOK, NT, BLK)                                                   \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void NAME(PTR_PF_ARGS) {        \
        (void)bits; (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 r[32];   \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, K, BOOK, ob, raw, nr,   \
                              ek, mat, r)) return;                                            \
        ptr_pf_body<K, BOOK, NT, true>(x, w, mat, su, sv, extra, out, n, k,                   \
                                       repeat, post, cap, raw, ob, nr, sm, r);                \
    }
#define PTR_PF_FAST(NAME, K, NT, BLK) PTR_PF_BOOK(NAME, K, trellis::BOOK_PMCGX, NT, BLK)
template <u32 NT>
static __device__ void ptr_pf_pmcgx_go(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 nr, u32 ek, dtr_smem& sm, u32* r) {
    if (ek == 4u) ptr_pf_pmcgx_run<NT, 4u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
    else if (ek == 6u) ptr_pf_pmcgx_run<NT, 6u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
    else ptr_pf_pmcgx_run<NT, 8u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
}

#define PTR_PF_PMCGX(NAME, NT, BLK)                                                           \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void NAME(PTR_PF_ARGS) {        \
        (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 r[32];               \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, 2u * bits,              \
                              trellis::BOOK_PMCGX, ob, raw, nr, ek, mat, r)) return;          \
        ptr_pf_pmcgx_go<NT>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob,  \
                            nr, ek, sm, r);                                                   \
    }
#define PTR_PF_GEN(NAME, NT)                                                                  \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_GEN_BLK) void NAME(PTR_PF_ARGS) {\
        __shared__ dtr_smem sm; __shared__ u32 r[32]; u32 ob, raw, nr, ek; const u8* mat;     \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first,                         \
                              book == trellis::BOOK_Q7X ? bits : 2u * bits, book, ob, raw,    \
                              nr, ek, mat, r)) return;                                        \
        if (book == trellis::BOOK_Q7X) trellis::by_q7x<ptr_pf_run<NT>::at>(ek, x, w, mat, su, \
            sv, extra, out, n, k, repeat, turned, post, cap, raw, ob, nr, sm, r);             \
        else trellis::by_book<ptr_pf_run<NT>::at>(ek, book, x, w, mat, su, sv, extra, out, n, \
            k, repeat, turned, post, cap, raw, ob, nr, sm, r);                                \
    }
#if MMA_K2_SPEC
#define PTR_PF_K2_GEN(NAME, NT, BLK, SM)                                                      \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, BLK) void NAME(PTR_PF_ARGS) {        \
        (void)bits; (void)book; (void)turned; __shared__ SM sm; __shared__ u32 r[32];         \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, MMA_K2_BITS,            \
                              MMA_K2_BOOK, ob, raw, nr, ek, mat, r)) return;                  \
        ptr_pf_body<MMA_K2_BITS, MMA_K2_BOOK, NT, MMA_K2_TURNED != 0>(                        \
            x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);      \
    }
#else
#define PTR_PF_K2_GEN(NAME, NT, BLK, SM)                                                      \
    extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_GEN_BLK) void NAME(PTR_PF_ARGS) {\
        __shared__ dtr_smem sm; __shared__ u32 r[32]; u32 ob, raw, nr, ek; const u8* mat;     \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, bits, book, ob, raw,    \
                              nr, ek, mat, r)) return;                                        \
        trellis::by_book<ptr_pf_run<NT>::at, true, false>(ek, book, x, w, mat, su, sv, extra, \
            out, n, k, repeat, turned, post, cap, raw, ob, nr, sm, r);                        \
    }
#endif
#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 3
#if defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 4
PTR_PF_BOOK(MMA_NAME3(ptr_pf, MMA_ONLY_NT, MMA_NAME3(_k, MMA_ONLY_K, _pmul1x)), MMA_ONLY_K2, trellis::BOOK_PMUL1X, MMA_ONLY_NT, MMA_NAME3(DTR_T, MMA_ONLY_NT, _BLK))
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 0
PTR_PF_BOOK(MMA_NAME3(ptr_pf, MMA_ONLY_NT, MMA_NAME3(_k, MMA_ONLY_K, _mcg)), MMA_ONLY_K2, trellis::BOOK_MCG, MMA_ONLY_NT, MMA_NAME3(DTR_T, MMA_ONLY_NT, _BLK))
#elif defined(MMA_ONLY_BOOK) && MMA_ONLY_BOOK == 6
PTR_PF_BOOK(MMA_NAME3(ptr_pf, MMA_ONLY_NT, MMA_NAME3(_, MMA_Q7X_TAG, _q7x)), MMA_ONLY_K2, trellis::BOOK_Q7X, MMA_ONLY_NT, MMA_NAME3(DTR_T, MMA_ONLY_NT, _BLK))
#elif !defined(MMA_ONLY_K2_GEN)
#define PTR_PF_BOOK3(K, K2, BOOK) PTR_PF_BOOK(ptr_pf1_k##K##_mul1, K2, BOOK, 1u, DTR_T1_BLK) PTR_PF_BOOK(ptr_pf2_k##K##_mul1, K2, BOOK, 2u, DTR_T2_BLK) PTR_PF_BOOK(ptr_pf4_k##K##_mul1, K2, BOOK, 4u, DTR_T4_BLK)
PTR_PF_FAST(ptr_pf1_t, 6u, 1u, DTR_T1_BLK) PTR_PF_FAST(ptr_pf2_t, 6u, 2u, DTR_T2_BLK) PTR_PF_FAST(ptr_pf4_t, 6u, 4u, DTR_T4_BLK)
PTR_PF_FAST(ptr_pf1_k4_t, 8u, 1u, DTR_T1_BLK) PTR_PF_FAST(ptr_pf2_k4_t, 8u, 2u, DTR_T2_BLK) PTR_PF_FAST(ptr_pf4_k4_t, 8u, 4u, DTR_T4_BLK)
PTR_PF_BOOK3(2, 4u, trellis::BOOK_MUL1) PTR_PF_BOOK3(3, 6u, trellis::BOOK_MUL1) PTR_PF_BOOK3(4, 8u, trellis::BOOK_MUL1)
#undef PTR_PF_BOOK3
PTR_PF_PMCGX(ptr_pf1_pmcgx_t, 1u, DTR_T1_BLK) PTR_PF_PMCGX(ptr_pf2_pmcgx_t, 2u, DTR_T2_BLK) PTR_PF_PMCGX(ptr_pf4_pmcgx_t, 4u, DTR_T4_BLK)
PTR_PF_GEN(ptr_pf1_gen, 1u) PTR_PF_GEN(ptr_pf2_gen, 2u) PTR_PF_GEN(ptr_pf4_gen, 4u)
#else
PTR_PF_K2_GEN(ptr_pf1_k2_gen, 1u, DTR_T1_BLK, dtr_db1_smem)
PTR_PF_K2_GEN(ptr_pf2_k2_gen, 2u, DTR_T2_BLK, dtr_db2_smem)
PTR_PF_K2_GEN(ptr_pf4_k2_gen, 4u, DTR_T4_BLK, dtr_smem)
#endif
#endif
#endif // !PTR_ONLY_SPLIT
#endif // !PTR_ONLY_REDUCE
#endif
