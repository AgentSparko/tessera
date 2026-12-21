// Fused multi-output and SwiGLU rotated CUDA trellis decode kernels.
#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TM_THREADS = 256u;

#ifndef TM_K2
#define TM_K2 8u
#endif
#ifndef TM_BOOK
#define TM_BOOK 0u
#endif
#ifndef TM_NT
#define TM_NT 1u
#endif
#ifndef TM_SPLIT
#define TM_SPLIT 0
#endif
#ifndef TM_DIRECT
#define TM_DIRECT 0
#endif
#ifndef TM_SWIGLU
#define TM_SWIGLU 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define TM_BLK_DEF 2
#elif TM_NT > 1
#define TM_BLK_DEF 2
#else
#define TM_BLK_DEF 4
#endif
#ifndef TM_MIN_BLK
#define TM_MIN_BLK TM_BLK_DEF
#endif
#ifndef TM_EVICT
#define TM_EVICT 1
#endif
#ifndef TM_DB
#define TM_DB 0
#endif
#ifndef TM_CHUNK
#define TM_CHUNK ((TM_NT >= 4u) ? 1u : (4u / TM_NT))
#endif
#ifndef TM_DUAL_STAGE
#define TM_DUAL_STAGE 0
#endif

namespace {

#if TM_DIRECT && TM_K2 == 8u
union alignas(16) tm_smem {
    struct { u32 btab[2048]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#else
constexpr u32 TM_BTAB = ((TM_NT * TM_CHUNK) > 4u) ? (TM_NT * TM_CHUNK * 512u) : 2048u;
#if TM_DB
union alignas(16) tm_smem {
    struct { u32 btab[TM_BTAB]; u32 wtiles[2][256u * TM_K2]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#else
union alignas(16) tm_smem {
    struct { u32 btab[TM_BTAB]; u32 wtiles[256u * TM_K2]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#endif
#endif

#if TM_SWIGLU && !TM_SPLIT && TM_DIRECT && TM_K2 == 8u
static __device__ __forceinline__ u64 tm_evict_pol() {
    u64 pol = 0ull;
#if TM_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

static __device__ __forceinline__ u32 tm_ld_k4(const u8* p, u64 pol) {
#if TM_EVICT
    return trellis::ld_k4_evict(p, pol);
#else
    (void)pol;
    return trellis::ld_nc_u32(p);
#endif
}
#endif

template <u32 K2>
static __device__ __forceinline__ const u8* tm_block_ptr(
    const u8* w, u32 ob, u32 ib0, u32 n, u32 k, u64& sG) {
    constexpr u32 TB = 16u * K2;
    u32 ek;
    const u8* mat = trellis::expert_mat(w, n, k, K2, 0u, ek);
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u)
                        : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    sG = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    return mat + local * u64(TB);
}

template <u32 NT>
static __device__ __forceinline__ void tm_stage_acc(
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

template <u32 NT>
static __device__ __forceinline__ void tm_store_part(
    const float acc[NT][4], float* pp, u32 r0, u32 m, u32 col, u32 c) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 r = r0 + (ti << 3u) + (c << 1u);
        if (r < m) { pp[u64(r) * 128u + col] = acc[ti][0]; pp[u64(r) * 128u + col + 8u] = acc[ti][2]; }
        if (r + 1u < m) { pp[u64(r + 1u) * 128u + col] = acc[ti][1]; pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3]; }
    }
}

static __device__ __forceinline__ bool tm_split_arrive(
    u32* cnt, u32 cidx, u32 ks, u32 tid, u32& is_last) {
    prim::block_sync();
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    return is_last != 0u;
}

static __device__ __forceinline__ void tm_stage_chunk(
    const trellis::x_t* x, const float* su, u32 ib0, u32 c0, u32 nb,
    u32 k, u32 r0, u32 nr, u32 j, u32 lane, u32* btab) {
    u32 wpb = 8u / nb, b = j / wpb, rb = j - b * wpb;
    if (b >= nb || rb >= nr) return;
    u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
    float sc[4];
    trellis::load4(su + col, sc);
    u32 r = rb;
#if TM_DUAL_STAGE
    for (; r + wpb < nr; r += 2u * wpb) {
        float v0[4], v1[4];
        u32 r2 = r + wpb;
        trellis::load_x4(x + u64(r0 + r) * k + col, v0);
        trellis::load_x4(x + u64(r0 + r2) * k + col, v1);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v0[i] *= sc[i];
            v1[i] *= sc[i];
        }
        trellis::wht128(v0, trellis::INV_SQRT128);
        trellis::wht128(v1, trellis::INV_SQRT128);
        trellis::store_bfrag(btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane, v0);
        trellis::store_bfrag(btab + ((r2 >> 3u) * nb + b) * 512u, r2 & 7u, lane, v1);
    }
#endif
    for (; r < nr; r += wpb) {
        trellis::stage_row<true>(x + u64(r0 + r) * k + col, sc,
                                 btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
    }
}

template <u32 K2, u32 BOOK, u32 NT>
static __device__ __forceinline__ void tm_mma_tile(
    const trellis::x_t* x, const u8* w, const float* su, u32 ib0, u32 blk_per,
    u32 ob, u32 n, u32 k, u32 r0, u32 nr, tm_smem& sm, float acc[NT][4]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u64 sG;
    const u8* gb = tm_block_ptr<K2>(w, ob, ib0, n, k, sG);
    trellis::word_map wm = trellis::book_map<K2, BOOK>(lane);
    trellis::with_acc<BOOK, NT>(acc, lane, [&](trellis::AccTile* dst_acc) {
#if TM_DIRECT && TM_K2 == 8u
        (void)blk_per;
        constexpr bool EV = (TM_EVICT != 0) || (TM_SWIGLU != 0 && TM_SPLIT == 0);
        trellis::blk_direct_k4<BOOK, NT, EV>(gb, j, lane, wm, sm.k.btab, [&]() {
            trellis::stage_direct<true>(x, su, ib0, k, nr, j, lane,
                                        [&](u32 r) { return r0 + r; }, sm.k.btab);
        }, dst_acc);
#else
        constexpr u32 CHUNK = TM_CHUNK;
        constexpr bool EVICT = TM_EVICT != 0;
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
        u32 nw[trellis::blk_regs<K2>];
        trellis::blk_load_k2<K2, EVICT>(gb, tid, aligned, nw);
#if TM_DB
        u32 buf = 0u;
#endif
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0);
            if (c0 > 0u) prim::block_sync();
            tm_stage_chunk(x, su, ib0, c0, nb, k, r0, nr, j, lane, sm.k.btab);
#if TM_DB
            trellis::blk_stream_db_k2<K2, BOOK, NT, 256u * K2, EVICT>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles, buf,
                sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
#else
            trellis::blk_stream_k2<K2, BOOK, NT, EVICT>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles,
                sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
#endif
        }
#endif
    });
}

#if TM_SWIGLU && !TM_SPLIT && TM_DIRECT && TM_K2 == 8u
template <u32 BOOK, u32 NT>
static __device__ __forceinline__ void tm_direct_swiglu(
    const trellis::x_t* x, const u8* wg_w, const float* sug, const u8* wu_w, const float* suu,
    u32 ib0, u32 ob, u32 n, u32 k, u32 r0, u32 nr, tm_smem& sm, float ag[NT][4], float au[NT][4]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u64 sg_s, su_s;
    const u8* pg = tm_block_ptr<8u>(wg_w, ob, ib0, n, k, sg_s) + (j << 7u) + (lane << 2u);
    const u8* pu = tm_block_ptr<8u>(wu_w, ob, ib0, n, k, su_s) + (j << 7u) + (lane << 2u);
    trellis::word_map wm = trellis::book_map<8u, BOOK>(lane);
    u64 pol = tm_evict_pol();
    u32 rg[4], ru[4];
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) rg[u] = tm_ld_k4(pg + (u << 10u), pol);
    auto row_of = [&](u32 r) { return r0 + r; };
    trellis::stage_direct<true>(x, sug, ib0, k, nr, j, lane, row_of, sm.k.btab);
    prim::block_sync();
    const u32* xb = sm.k.btab + (lane << 1u);
    auto run_k4 = [&](u32 raw[4], const u8* pw, u32* nxt, const u8* pn, trellis::AccTile* dst) {
TESSERA_SM70_U1
        for (u32 u = 0u; u < 8u; u++) {
            u32 wv = raw[u & 3u], fa[4];
            if (u < 4u) raw[u] = tm_ld_k4(pw + ((u + 4u) << 10u), pol);
            else if (nxt != nullptr) nxt[u - 4u] = tm_ld_k4(pn + ((u - 4u) << 10u), pol);
            trellis::decode_word<4u, BOOK>(wv, wm, fa);
            trellis::btab_mma<NT>(fa, xb, u, lane, dst);
        }
    };
    trellis::with_acc<BOOK, NT>(ag, lane, [&](trellis::AccTile* dg) { run_k4(rg, pg, ru, pu, dg); });
    if (sug != suu) {
        prim::block_sync();
        trellis::stage_direct<true>(x, suu, ib0, k, nr, j, lane, row_of, sm.k.btab);
        prim::block_sync();
    }
    trellis::with_acc<BOOK, NT>(au, lane, [&](trellis::AccTile* du) { run_k4(ru, pu, nullptr, nullptr, du); });
}
#endif

#if TM_SPLIT
template <u32 PAIRS>
static __device__ __forceinline__ bool tm_split_step(
    const trellis::x_t* x, const u8* w, const float* su, u32 ib0, u32 blk_per,
    u32 ob_loc, u32 n_loc, u32 k, u32 r0, u32 nr, u32 m, u32 ob, u32 p, u32 pair,
    u32 tot, u32 ks, u32 tid, u32 col, u32 c, float* part, u32* cnt, tm_smem& sm) {
    float acc[TM_NT][4];
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, sm, acc);
    u64 ps = u64(m) * 128u;
    tm_store_part<TM_NT>(acc, part + ((u64(ob) * ks + p) * PAIRS + pair) * ps, r0, m, col, c);
    return tm_split_arrive(cnt, blockIdx.y * tot + ob, PAIRS * ks, tid, sm.is_last);
}

static __device__ __forceinline__ void tm_sum_wht(
    const float* pb, u32 ks, u64 step, const float sc[4], float v[4]) {
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    for (u32 sp = 0u; sp < ks; sp++) {
        float4 pw = trellis::ld_cg_f4(pb + u64(sp) * step);
        v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w;
    }
    trellis::wht128(v, trellis::INV_SQRT128);
    for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
}
#endif

}  // namespace

#if !TM_SWIGLU
// Multi-output rotated trellis decode matmul.
extern "C" __global__ __launch_bounds__(TM_THREADS, TM_MIN_BLK) void tm_multi(
    const trellis::x_t* x,
    const u8* w0, const float* su0, const float* sv0, trellis::y_t* y0, u32 n0,
    const u8* w1, const float* su1, const float* sv1, trellis::y_t* y1, u32 n1,
    const u8* w2, const float* su2, const float* sv2, trellis::y_t* y2, u32 n2,
    const u8* w3, const float* su3, const float* sv3, trellis::y_t* y3, u32 n3,
    float* part, u32* cnt, u32 m, u32 k, u32 ks) {
    TESSERA_PDL();
    __shared__ tm_smem sm;
    u32 b0 = n0 >> 7u, b1 = n1 >> 7u, b2 = n2 >> 7u, tot = b0 + b1 + b2 + (n3 >> 7u);
    u32 ob = blockIdx.x % tot, p = blockIdx.x / tot, r0 = blockIdx.y * (8u * TM_NT);
    if (ob >= tot || p >= ks || r0 >= m) return;
    const u8* w; const float* su; const float* sv; trellis::y_t* out; u32 ob_loc, n_loc;
    if (ob < b0) { w = w0; su = su0; sv = sv0; out = y0; ob_loc = ob; n_loc = n0; }
    else if (ob < b0 + b1) { w = w1; su = su1; sv = sv1; out = y1; ob_loc = ob - b0; n_loc = n1; }
    else if (ob < b0 + b1 + b2) { w = w2; su = su2; sv = sv2; out = y2; ob_loc = ob - b0 - b1; n_loc = n2; }
    else { w = w3; su = su3; sv = sv3; out = y3; ob_loc = ob - b0 - b1 - b2; n_loc = n3; }
    u32 nr = min(8u * TM_NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u, base = (ob_loc << 7u) + (lane << 2u);
#if TM_SPLIT
    if (!tm_split_step<1u>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, m,
                           ob, p, 0u, tot, ks, tid, col, c, part, cnt, sm)) return;
    float sc[4]; trellis::load4(sv + base, sc);
    u64 ps = u64(m) * 128u, ob_base = u64(ob) * ks * ps + (lane << 2u);
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        float v[4];
        tm_sum_wht(part + ob_base + u64(r) * 128u, ks, ps, sc, v);
        trellis::store_y4(out + u64(r) * n_loc + base, make_float4(v[0], v[1], v[2], v[3]));
    }
#else
    float acc[TM_NT][4];
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, sm, acc);
    (void)part; (void)cnt;
    tm_stage_acc<TM_NT>(acc, nr, col, c, sm.out);
    float sc[4]; trellis::load4(sv + base, sc);
    for (u32 dr = j; dr < nr; dr += 8u) {
        float v[4]; trellis::load4(&sm.out[dr][lane << 2u], v);
        trellis::wht128(v, trellis::INV_SQRT128);
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        trellis::store_y4(out + u64(r0 + dr) * n_loc + base, make_float4(v[0], v[1], v[2], v[3]));
    }
#endif
}
#else
// Fused SwiGLU rotated trellis decode matmul.
extern "C" __global__ __launch_bounds__(TM_THREADS, TM_MIN_BLK) void tm_swiglu(
    const trellis::x_t* x,
    const u8* wg, const float* sug, const float* svg,
    const u8* wu, const float* suu, const float* svu,
    trellis::y_t* out, float* part, u32* cnt, u32 m, u32 n, u32 k, u32 ks) {
    TESSERA_PDL();
    __shared__ tm_smem sm;
    u32 nblk = n >> 7u, r0 = blockIdx.y * (8u * TM_NT);
#if TM_SPLIT
    u32 pair = blockIdx.x & 1u, idx = blockIdx.x >> 1u, ob = idx % nblk, p = idx / nblk;
#else
    u32 ob = blockIdx.x % nblk, p = blockIdx.x / nblk;
#endif
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * TM_NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u, base = (ob << 7u) + (lane << 2u);
#if TM_SPLIT
    if (!tm_split_step<2u>(x, pair ? wu : wg, pair ? suu : sug, ib0, blk_per, ob, n, k, r0, nr, m,
                           ob, p, pair, nblk, ks, tid, col, c, part, cnt, sm)) return;
    float sg[4], su[4]; trellis::load4(svg + base, sg); trellis::load4(svu + base, su);
    u64 ps = u64(m) * 128u, ob_base = u64(ob) * ks * ps * 2u + (lane << 2u);
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pbg = part + ob_base + u64(r) * 128u;
        float vg[4], vu[4];
        tm_sum_wht(pbg, ks, ps * 2u, sg, vg);
        tm_sum_wht(pbg + ps, ks, ps * 2u, su, vu);
        for (u32 i = 0u; i < 4u; i++) vu[i] *= vg[i] / (1.0f + expf(-vg[i]));
        trellis::store_y4(out + u64(r) * n + base, make_float4(vu[0], vu[1], vu[2], vu[3]));
    }
#else
    float ag[TM_NT][4], au[TM_NT][4];
#if TM_DIRECT && TM_K2 == 8u
    (void)blk_per;
    tm_direct_swiglu<TM_BOOK, TM_NT>(x, wg, sug, wu, suu, ib0, ob, n, k, r0, nr, sm, ag, au);
#else
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, wg, sug, ib0, blk_per, ob, n, k, r0, nr, sm, ag);
    prim::block_sync();
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, wu, suu, ib0, blk_per, ob, n, k, r0, nr, sm, au);
#endif
    (void)part; (void)cnt;
    float sg[4], su[4]; trellis::load4(svg + base, sg); trellis::load4(svu + base, su);
    tm_stage_acc<TM_NT>(ag, nr, col, c, sm.out);
    float vg[TM_NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < TM_NT; ti++) {
        u32 dr = (ti << 3u) + j;
        if (dr < nr) {
            trellis::load4(&sm.out[dr][lane << 2u], vg[ti]);
            trellis::wht128(vg[ti], trellis::INV_SQRT128);
            for (u32 i = 0u; i < 4u; i++) vg[ti][i] *= sg[i];
        }
    }
    tm_stage_acc<TM_NT>(au, nr, col, c, sm.out);
#pragma unroll
    for (u32 ti = 0u; ti < TM_NT; ti++) {
        u32 dr = (ti << 3u) + j;
        if (dr < nr) {
            float vu[4]; trellis::load4(&sm.out[dr][lane << 2u], vu);
            trellis::wht128(vu, trellis::INV_SQRT128);
            for (u32 i = 0u; i < 4u; i++) {
                float g = vg[ti][i];
                vu[i] = (g / (1.0f + expf(-g))) * (vu[i] * su[i]);
            }
            trellis::store_y4(out + u64(r0 + dr) * n + base, make_float4(vu[0], vu[1], vu[2], vu[3]));
        }
    }
#endif
}
#endif

#endif  // defined(TESSERA_CUDA)
