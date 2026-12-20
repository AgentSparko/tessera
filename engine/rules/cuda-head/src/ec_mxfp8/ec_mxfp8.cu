// Warp-parallel entropy-coded MXFP8 decode kernels (canonical Huffman LUT).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#ifndef EC_EVICT
#define EC_EVICT 1
#endif
#ifndef EC_M1_BLK
#define EC_M1_BLK 6
#endif
#ifndef EC_MN_BLK
#define EC_MN_BLK 4
#endif
#ifndef EC_M8_BLK
#define EC_M8_BLK 3
#endif
#ifndef EC_UNP_BLK
#define EC_UNP_BLK 4
#endif
#ifndef EC_TC_BLK
#define EC_TC_BLK 2
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
constexpr u32 EC_WARPS = 4u;
constexpr u32 EC_THREADS = EC_WARPS * 32u;
constexpr u32 EC_TC_WARPS = 8u;
constexpr u32 EC_TC_THREADS = EC_TC_WARPS * 32u;
constexpr u32 EC_TC_W_STR = 12u;
constexpr u32 EC_HEAD = 320u;
constexpr u32 EC_FIXED_CH = 272u;
constexpr u32 EC_RAW_MARK = 0xFFu;

TESSERA_FN float ec_e8m0(u32 eb) {
    u32 bits = (eb == 0u) ? 0x00400000u : ((eb == 0xFFu) ? 0x7FC00000u : (eb << 23u));
    return __uint_as_float(bits);
}
TESSERA_FN float ec_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
TESSERA_FN u64 ec_evict_pol() {
#if EC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 ec_ld4(const void* p, u64 pol) {
#if EC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#endif
}
TESSERA_FN float ec_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row, u32 n) {
#if defined(EC_PLAIN)
    (void)mode; (void)other; (void)r; (void)row; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(EC_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(row))
                              : (epi::per_col(c) ? mma::load_o(other, u64(row)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}
TESSERA_FN u32 ec_pack2(u32 n2, u32 e0, u32 e1) {
    return ((n2 & 0x07u) | ((n2 & 0x08u) << 4u) | (e0 << 3u)) |
           (((n2 & 0x70u) << 4u) | ((n2 & 0x80u) << 8u) | (e1 << 11u));
}
TESSERA_FN u32 ec_dec1(const u8* sm_lut, u64& bb, u32& nb) {
    u32 ent = u32(sm_lut[bb & 0xFFu]);
    u32 len = ent & 0xFu;
    bb >>= len;
    nb -= len;
    return ent >> 4u;
}
template <u32 M, bool TILED>
TESSERA_FN void ec_fma4(
    float acc[M], float2 w0, float2 w1, const mma::x_t* __restrict__ x,
    u32 r0, u32 active_m, u64 col, u32 k) {
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        if constexpr (TILED) {
            if (r >= active_m) continue;
        }
        float4 xv = mma::load_x4(x + u64(r0 + r) * u64(k) + col);
        acc[r] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, acc[r]))));
    }
}

struct EcTileState {
    bool is_raw;
    u32 max_widx;
    u32 widx;
    u32 nb;
    u64 bb;
};

struct EcRow {
    const u32* tile_offs;
    const u8* exp_buf;
    const u8* f_row;
    u32* sm_f;
    u8* my_exp;
    u32 chunks, tile_ch, n_tiles;
};

// Copies the decode LUT to shared memory.
TESSERA_FN void ec_lut_load(const u8* w, u8* sm_lut, u32 tid) {
    if (tid < 64u) {
        reinterpret_cast<u32*>(sm_lut)[tid] = reinterpret_cast<const u32*>(w + 64u)[tid];
    }
    prim::block_sync();
}

// Reads the weight header and this warp's slices.
TESSERA_FN EcRow ec_row_at(const u8* w, u8* dyn_smem, u32 k, u32 row, u32 warp, u32 exp_stride) {
    u32 tile_k = *reinterpret_cast<const u32*>(w + 12u);
    u64 fixed_off = *reinterpret_cast<const u64*>(w + 16u);
    u64 exp_off = *reinterpret_cast<const u64*>(w + 24u);
    EcRow r;
    r.tile_offs = reinterpret_cast<const u32*>(w + EC_HEAD);
    r.exp_buf = w + exp_off;
    r.chunks = k >> 9u;
    r.tile_ch = tile_k >> 9u;
    r.n_tiles = (r.chunks + r.tile_ch - 1u) / r.tile_ch;
    r.f_row = w + fixed_off + u64(row) * (u64(r.chunks) * u64(EC_FIXED_CH));
    r.sm_f = reinterpret_cast<u32*>(dyn_smem + 256u) + warp * (EC_FIXED_CH >> 2u);
    r.my_exp = dyn_smem + 256u + EC_WARPS * EC_FIXED_CH + warp * exp_stride;
    return r;
}

TESSERA_FN uint4 ec_fix_ld(const EcRow& r, u32 ch, u32 lane, u64 pol) {
    return ec_ld4(r.f_row + u64(ch) * u64(EC_FIXED_CH) + (lane << 4u), pol);
}

// Stages chunk `ch` fixed data, then prefetches the next chunk.
TESSERA_FN void ec_fix_stage(const EcRow& r, uint4& fcur, u32 ch, bool more, u32 lane, u64 pol) {
    if (lane < 17u) *reinterpret_cast<uint4*>(r.sm_f + (lane << 2u)) = fcur;
    __syncwarp();
    if (more && lane < 17u) fcur = ec_fix_ld(r, ch + 1u, lane, pol);
}

TESSERA_FN EcTileState ec_load_tile(
    const u8* exp_buf, const u32* tile_offs, u32 tidx, u32 lane,
    u32 exp_stride, u8* my_exp, u64 pol) {
    u64 e_start = u64(tile_offs[tidx]) << 4u;
    u64 e_end = u64(tile_offs[tidx + 1u]) << 4u;
    u32 e_bytes = u32(e_end - e_start);
    const u8* e_src = exp_buf + e_start;
    for (u32 off = lane << 4u; off < e_bytes; off += 512u) {
        *reinterpret_cast<uint4*>(my_exp + off) = ec_ld4(e_src + off, pol);
    }
    if (lane == 0u) *reinterpret_cast<uint4*>(my_exp + e_bytes) = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    EcTileState st{};
    st.is_raw = (my_exp[0] == EC_RAW_MARK);
    st.max_widx = (exp_stride >> 2u) - 1u;
    const u32* sm_exp_u32 = reinterpret_cast<const u32*>(my_exp);
    if (!st.is_raw) {
        u32 my_len = u32(my_exp[lane]);
        u32 my_off = my_len;
#pragma unroll
        for (u32 d = 1u; d < 32u; d <<= 1u) {
            u32 v = __shfl_up_sync(0xFFFFFFFFu, my_off, d);
            if (lane >= d) my_off += v;
        }
        my_off = 32u + (my_off - my_len);
        st.widx = my_off >> 2u;
        u32 init_sh = (my_off & 3u) << 3u;
        u32 w0 = sm_exp_u32[min(st.widx, st.max_widx)];
        u32 w1 = sm_exp_u32[min(st.widx + 1u, st.max_widx)];
        st.bb = (u64(w0) | (u64(w1) << 32u)) >> init_sh;
        st.nb = 64u - init_sh;
        st.widx += 2u;
    }
    return st;
}

TESSERA_FN void ec_dec8(
    const u8* sm_lut, const u32* sm_exp_u32, EcTileState& st,
    u32 lc, u32 step, u32 lane, u32 e[8]) {
    if (st.is_raw) {
        u32 ew = sm_exp_u32[8u + (lc * 2u + step) * 32u + lane];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) e[i] = (ew >> (i * 4u)) & 0xFu;
    } else {
        if (st.nb <= 32u) { st.bb |= u64(sm_exp_u32[min(st.widx++, st.max_widx)]) << st.nb; st.nb += 32u; }
        e[0] = ec_dec1(sm_lut, st.bb, st.nb); e[1] = ec_dec1(sm_lut, st.bb, st.nb);
        e[2] = ec_dec1(sm_lut, st.bb, st.nb); e[3] = ec_dec1(sm_lut, st.bb, st.nb);
        if (st.nb <= 32u) { st.bb |= u64(sm_exp_u32[min(st.widx++, st.max_widx)]) << st.nb; st.nb += 32u; }
        e[4] = ec_dec1(sm_lut, st.bb, st.nb); e[5] = ec_dec1(sm_lut, st.bb, st.nb);
        e[6] = ec_dec1(sm_lut, st.bb, st.nb); e[7] = ec_dec1(sm_lut, st.bb, st.nb);
    }
}

template <u32 M, bool TILED>
TESSERA_FN void ec_run(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other,
    mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) {
    extern __shared__ __align__(16) u8 dyn_smem[];
    u8* sm_lut = dyn_smem;
    u32 tid = threadIdx.x;
    ec_lut_load(w, sm_lut, tid);

    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x * EC_WARPS + warp;
    u32 r0 = TILED ? (blockIdx.y * M) : 0u;
    if (row >= n || (TILED && r0 >= m)) return;
    u32 active_m = TILED ? min(M, m - r0) : M;

    EcRow rw = ec_row_at(w, dyn_smem, k, row, warp, exp_stride);
    u64 pol = ec_evict_pol();
    const u8* sm_f8 = reinterpret_cast<const u8*>(rw.sm_f);
    const u32* sm_exp_u32 = reinterpret_cast<const u32*>(rw.my_exp);

    float acc[M];
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;

    for (u32 ti = 0u; ti < rw.n_tiles; ti++) {
        u32 ch0 = ti * rw.tile_ch;
        u32 ch_cnt = min(rw.tile_ch, rw.chunks - ch0);
        uint4 fcur;
        if (lane < 17u) fcur = ec_fix_ld(rw, ch0, lane, pol);
        EcTileState st = ec_load_tile(
            rw.exp_buf, rw.tile_offs, row * rw.n_tiles + ti, lane, exp_stride, rw.my_exp, pol);

        for (u32 lc = 0u; lc < ch_cnt; lc++) {
            u32 ch = ch0 + lc;
            ec_fix_stage(rw, fcur, ch, lc + 1u < ch_cnt, lane, pol);
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                float sc = ec_e8m0(sm_f8[step * 8u + (lane >> 2u)]);
                u32 nibs = rw.sm_f[4u + step * 32u + lane];
                u64 col = (u64(ch) << 9u) + (u64(step) << 8u) + u64(lane << 3u);
                u32 e[8];
                ec_dec8(sm_lut, sm_exp_u32, st, lc, step, lane, e);
                float2 wa0 = mma::e4m3x2_to_f32x2(ec_pack2(nibs, e[0], e[1]));
                float2 wa1 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 8u, e[2], e[3]));
                wa0.x *= sc; wa0.y *= sc; wa1.x *= sc; wa1.y *= sc;
                ec_fma4<M, TILED>(acc, wa0, wa1, x, r0, active_m, col, k);

                float2 wb0 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 16u, e[4], e[5]));
                float2 wb1 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 24u, e[6], e[7]));
                wb0.x *= sc; wb0.y *= sc; wb1.x *= sc; wb1.y *= sc;
                ec_fma4<M, TILED>(acc, wb0, wb1, x, r0, active_m, col + 4u, k);
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        if constexpr (TILED) {
            if (r >= active_m) continue;
        }
        float s = ec_warp_sum(acc[r]);
        if (lane == 0u) {
            u32 rr = r0 + r;
            mma::store_y(out, u64(rr) * u64(n) + u64(row), ec_epi(s, mode, other, rr, row, n));
        }
    }
}

TESSERA_FN void ec_unpack_run(
    const u8* __restrict__ w, u8* __restrict__ dst, u32 n, u32 k, u32 exp_stride) {
    extern __shared__ __align__(16) u8 dyn_smem[];
    u8* sm_lut = dyn_smem;
    u8* sm_out_all = dyn_smem + 256u + EC_WARPS * EC_FIXED_CH + EC_WARPS * exp_stride;
    u32 tid = threadIdx.x;
    ec_lut_load(w, sm_lut, tid);

    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x * EC_WARPS + warp;
    if (row >= n) return;

    EcRow rw = ec_row_at(w, dyn_smem, k, row, warp, exp_stride);
    u64 pol = ec_evict_pol();
    u64 row_bytes = u64(rw.chunks) * 528ull;
    const u8* sm_f8 = reinterpret_cast<const u8*>(rw.sm_f);
    const u32* sm_exp_u32 = reinterpret_cast<const u32*>(rw.my_exp);
    u8* sm_out = sm_out_all + warp * 528u;

    for (u32 ti = 0u; ti < rw.n_tiles; ti++) {
        u32 ch0 = ti * rw.tile_ch;
        u32 ch_cnt = min(rw.tile_ch, rw.chunks - ch0);
        uint4 fcur;
        if (lane < 17u) fcur = ec_fix_ld(rw, ch0, lane, pol);
        EcTileState st = ec_load_tile(
            rw.exp_buf, rw.tile_offs, row * rw.n_tiles + ti, lane, exp_stride, rw.my_exp, pol);

        for (u32 lc = 0u; lc < ch_cnt; lc++) {
            u32 ch = ch0 + lc;
            ec_fix_stage(rw, fcur, ch, lc + 1u < ch_cnt, lane, pol);
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 nibs = rw.sm_f[4u + step * 32u + lane];
                u32 e[8];
                ec_dec8(sm_lut, sm_exp_u32, st, lc, step, lane, e);
                u32 p0 = ec_pack2(nibs, e[0], e[1]) | (ec_pack2(nibs >> 8u, e[2], e[3]) << 16u);
                u32 p1 = ec_pack2(nibs >> 16u, e[4], e[5]) | (ec_pack2(nibs >> 24u, e[6], e[7]) << 16u);
                u32 blk = step * 8u + (lane >> 2u);
                u32 off = blk * 33u + 1u + ((lane & 3u) << 3u);
                sm_out[off + 0u] = u8(p0); sm_out[off + 1u] = u8(p0 >> 8u);
                sm_out[off + 2u] = u8(p0 >> 16u); sm_out[off + 3u] = u8(p0 >> 24u);
                sm_out[off + 4u] = u8(p1); sm_out[off + 5u] = u8(p1 >> 8u);
                sm_out[off + 6u] = u8(p1 >> 16u); sm_out[off + 7u] = u8(p1 >> 24u);
                if ((lane & 3u) == 0u) sm_out[blk * 33u] = sm_f8[blk];
            }
            __syncwarp();
            uint4* dst4 = reinterpret_cast<uint4*>(dst + u64(row) * row_bytes + u64(ch) * 528ull);
            const uint4* src4 = reinterpret_cast<const uint4*>(sm_out);
            dst4[lane] = src4[lane];
            if (lane == 0u) dst4[32u] = src4[32u];
            __syncwarp();
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ void ec_tc_load_ab(
    const u32* sm_w, const u8* sm_ws, const u32* xq, u32 bk, u32 blk, u32 g, u32 t, u32 tr0,
    u32 tr1, u32 m, u32 k4, u32 fa[4], u32 fb[2], u32& sb) {
    const u32* wb = sm_w + ((bk << 3u) + g) * EC_TC_W_STR;
    fb[0] = wb[t];
    fb[1] = wb[t + 4u];
    sb = u32(sm_ws[(bk << 3u) + g]);
    if (tr0 < m) {
        u64 q0 = u64(tr0) * u64(k4) + u64((blk << 3u) + t);
        fa[0] = __ldg(xq + q0);
        fa[2] = __ldg(xq + q0 + 4u);
    } else {
        fa[0] = 0u;
        fa[2] = 0u;
    }
    if (tr1 < m) {
        u64 q1 = u64(tr1) * u64(k4) + u64((blk << 3u) + t);
        fa[1] = __ldg(xq + q1);
        fa[3] = __ldg(xq + q1 + 4u);
    } else {
        fa[1] = 0u;
        fa[3] = 0u;
    }
}

template <u32 WM, u32 WK>
TESSERA_FN void ec_tc_run(
    const u32* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other,
    mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) {
    extern __shared__ __align__(16) u8 dyn_smem[];
    u8* sm_lut = dyn_smem;
    u32 tid = threadIdx.x;
    ec_lut_load(w, sm_lut, tid);

    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 n0 = blockIdx.x << 3u;
    constexpr u32 BM_CTA = WM * 16u;
    u32 r0 = blockIdx.y * BM_CTA;
    if (n0 >= n || r0 >= m) return;

    u32 w_row = n0 + warp;
    bool w_ok = (w_row < n);

    u32 tile_k = *reinterpret_cast<const u32*>(w + 12u);
    u64 fixed_off = *reinterpret_cast<const u64*>(w + 16u);
    u64 exp_off = *reinterpret_cast<const u64*>(w + 24u);
    EcRow rw;
    rw.tile_offs = reinterpret_cast<const u32*>(w + EC_HEAD);
    rw.exp_buf = w + exp_off;
    rw.chunks = k >> 9u;
    rw.tile_ch = tile_k >> 9u;
    rw.n_tiles = (rw.chunks + rw.tile_ch - 1u) / rw.tile_ch;
    rw.f_row = w + fixed_off + u64(w_ok ? w_row : 0u) * (u64(rw.chunks) * u64(EC_FIXED_CH));
    rw.sm_f = reinterpret_cast<u32*>(dyn_smem + 256u) + warp * (EC_FIXED_CH >> 2u);
    rw.my_exp = dyn_smem + 256u + EC_TC_WARPS * EC_FIXED_CH + warp * exp_stride;
    u32* sm_w = reinterpret_cast<u32*>(
        dyn_smem + 256u + EC_TC_WARPS * EC_FIXED_CH + EC_TC_WARPS * exp_stride);
    u8* sm_ws = reinterpret_cast<u8*>(sm_w + 8u * 8u * EC_TC_W_STR);

    u64 pol = ec_evict_pol();
    const u8* sm_f8 = reinterpret_cast<const u8*>(rw.sm_f);
    const u32* sm_exp_u32 = reinterpret_cast<const u32*>(rw.my_exp);
    const u32* xq = xpre;
    const u8* xs = reinterpret_cast<const u8*>(xpre) + u64(m) * u64(k);
    const u32* xs_u32 = reinterpret_cast<const u32*>(xs);
    u32 k4 = k >> 2u, k32 = k >> 5u, k128 = k >> 7u;

    u32 wm = warp / WK, wk = warp - wm * WK;
    constexpr u32 BK_W = 8u / WK;
    u32 bk_beg = wk * BK_W;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 tr0 = r0 + wm * 16u + g;
    u32 tr1 = tr0 + 8u;
    u32 sr_q = (t & 1u) ? tr1 : tr0;

    for (u32 ti = 0u; ti < rw.n_tiles; ti++) {
        u32 ch0 = ti * rw.tile_ch;
        u32 ch_cnt = min(rw.tile_ch, rw.chunks - ch0);
        uint4 fcur = make_uint4(0u, 0u, 0u, 0u);
        EcTileState st{};
        if (w_ok) {
            if (lane < 17u) fcur = ec_fix_ld(rw, ch0, lane, pol);
            st = ec_load_tile(
                rw.exp_buf, rw.tile_offs, w_row * rw.n_tiles + ti, lane, exp_stride, rw.my_exp, pol);
        }
        for (u32 lc = 0u; lc < ch_cnt; lc++) {
            u32 ch = ch0 + lc;
            if (w_ok) ec_fix_stage(rw, fcur, ch, lc + 1u < ch_cnt, lane, pol);
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bk_w = lane >> 2u, q_w = lane & 3u;
                u32* dst_w = sm_w + ((bk_w << 3u) + warp) * EC_TC_W_STR + (q_w << 1u);
                if (w_ok) {
                    u32 nibs = rw.sm_f[4u + step * 32u + lane];
                    u32 e[8];
                    ec_dec8(sm_lut, sm_exp_u32, st, lc, step, lane, e);
                    u32 p0 = ec_pack2(nibs, e[0], e[1]) | (ec_pack2(nibs >> 8u, e[2], e[3]) << 16u);
                    u32 p1 = ec_pack2(nibs >> 16u, e[4], e[5]) | (ec_pack2(nibs >> 24u, e[6], e[7]) << 16u);
                    *reinterpret_cast<uint2*>(dst_w) = make_uint2(p0, p1);
                    if (q_w == 0u) sm_ws[(bk_w << 3u) + warp] = sm_f8[step * 8u + bk_w];
                } else {
                    *reinterpret_cast<uint2*>(dst_w) = make_uint2(0u, 0u);
                    if (q_w == 0u) sm_ws[(bk_w << 3u) + warp] = 0x7Fu;
                }
                prim::block_sync();

                u32 blk_step = (ch << 4u) + (step << 3u);
                if constexpr (BK_W >= 4u) {
#pragma unroll
                    for (u32 sg = 0u; sg < (BK_W >> 2u); sg++) {
                        u32 blk4 = (blk_step + bk_beg + (sg << 2u)) >> 2u;
                        u32 sa4 = (sr_q < m) ? __ldg(xs_u32 + u64(sr_q) * u64(k128) + u64(blk4))
                                             : 0x7F7F7F7Fu;
#pragma unroll
                        for (u32 sb_i = 0u; sb_i < 4u; sb_i++) {
                            u32 bk = bk_beg + (sg << 2u) + sb_i;
                            u32 fa[4], fb[2], sb;
                            ec_tc_load_ab(sm_w, sm_ws, xq, bk, blk_step + bk, g, t, tr0, tr1, m, k4,
                                          fa, fb, sb);
                            mma::mma_mx8(acc, fa, fb, sa4, sb, u16(sb_i));
                        }
                    }
                } else {
#pragma unroll
                    for (u32 b = 0u; b < BK_W; b++) {
                        u32 bk = bk_beg + b;
                        u32 blk = blk_step + bk;
                        u32 fa[4], fb[2], sb;
                        ec_tc_load_ab(sm_w, sm_ws, xq, bk, blk, g, t, tr0, tr1, m, k4, fa, fb, sb);
                        u32 sa = (sr_q < m) ? u32(__ldg(xs + u64(sr_q) * u64(k32) + u64(blk))) : 0x7Fu;
                        mma::mma_mx8(acc, fa, fb, sa, sb);
                    }
                }
                prim::block_sync();
            }
        }
    }

    if constexpr (WK == 1u) {
        u32 c0 = n0 + (t << 1u), c1 = c0 + 1u;
        if (tr0 < m) {
            if (c0 < n) mma::store_y(out, u64(tr0) * u64(n) + u64(c0), ec_epi(acc[0], mode, other, tr0, c0, n));
            if (c1 < n) mma::store_y(out, u64(tr0) * u64(n) + u64(c1), ec_epi(acc[1], mode, other, tr0, c1, n));
        }
        if (tr1 < m) {
            if (c0 < n) mma::store_y(out, u64(tr1) * u64(n) + u64(c0), ec_epi(acc[2], mode, other, tr1, c0, n));
            if (c1 < n) mma::store_y(out, u64(tr1) * u64(n) + u64(c1), ec_epi(acc[3], mode, other, tr1, c1, n));
        }
    } else {
        float* sm_red = reinterpret_cast<float*>(dyn_smem);
        u32 base = (wm * WK + wk) * 128u;
        u32 c0 = t << 1u;
        sm_red[base + (g << 3u) + c0] = acc[0];
        sm_red[base + (g << 3u) + c0 + 1u] = acc[1];
        sm_red[base + ((g + 8u) << 3u) + c0] = acc[2];
        sm_red[base + ((g + 8u) << 3u) + c0 + 1u] = acc[3];
        prim::block_sync();
        for (u32 idx = tid; idx < WM * 128u; idx += EC_TC_THREADS) {
            u32 my_wm = idx >> 7u, rem = idx & 127u;
            u32 r_in = rem >> 3u, c_in = rem & 7u;
            u32 tr = r0 + (my_wm << 4u) + r_in, col = n0 + c_in;
            if (tr < m && col < n) {
                float sum = 0.0f;
#pragma unroll
                for (u32 k_i = 0u; k_i < WK; k_i++) {
                    sum += sm_red[((my_wm * WK + k_i) << 7u) + rem];
                }
                mma::store_y(out, u64(tr) * u64(n) + u64(col), ec_epi(sum, mode, other, tr, col, n));
            }
        }
    }
}
#endif
}  // namespace

#define EC_DEF(NAME, M, TILED, BLK) \
    extern "C" __global__ __launch_bounds__(EC_THREADS, BLK) void NAME( \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w, \
        const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, \
        u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) { \
        ec_run<M, TILED>(x, w, other, out, m, n, k, mode, exp_stride); \
    }

EC_DEF(cuda_ec_mxfp8_m1, 1u, false, EC_M1_BLK)
EC_DEF(cuda_ec_mxfp8_m2, 2u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_m3, 3u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_m4, 4u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_m5, 5u, false, EC_M8_BLK)
EC_DEF(cuda_ec_mxfp8_m6, 6u, false, EC_M8_BLK)
EC_DEF(cuda_ec_mxfp8_m8, 8u, true, EC_M8_BLK)
EC_DEF(cuda_ec_mxfp8_mt, 4u, true, EC_MN_BLK)

extern "C" __global__ __launch_bounds__(EC_THREADS, EC_UNP_BLK) void cuda_ec_mxfp8_unpack(
    const u8* __restrict__ w, u8* __restrict__ dst, u32 n, u32 k, u32 exp_stride) {
    ec_unpack_run(w, dst, n, k, exp_stride);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define EC_TC_BODY(WM, WK) ec_tc_run<WM, WK>(xpre, w, other, out, m, n, k, mode, exp_stride)
#else
#define EC_TC_BODY(WM, WK) \
    ((void)xpre, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)exp_stride)
#endif

#define EC_TC_DEF(NAME, WM, WK) \
    extern "C" __global__ __launch_bounds__(EC_TC_THREADS, EC_TC_BLK) void NAME( \
        const u32* __restrict__ xpre, const u8* __restrict__ w, \
        const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, \
        u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) { \
        EC_TC_BODY(WM, WK); \
    }

EC_TC_DEF(cuda_ec_mxfp8_tc16, 1u, 8u)
EC_TC_DEF(cuda_ec_mxfp8_tc32, 2u, 4u)
EC_TC_DEF(cuda_ec_mxfp8_tc64, 4u, 2u)
EC_TC_DEF(cuda_ec_mxfp8_tc128, 8u, 1u)
#endif
