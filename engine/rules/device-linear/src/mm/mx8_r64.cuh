#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_MX8 1
#define MX8_BODY(call, unused) call
#else
#define DTR_MX8 0
#define MX8_BODY(call, unused) unused
#endif

#define MM_MX8_THREADS 256
#ifndef MM_PREP_BLK
#define MM_PREP_BLK 4
#endif
#ifndef MM_MX8_BLK
#define MM_MX8_BLK 1
#endif
#ifndef MM_MX8_SK_BLK
#define MM_MX8_SK_BLK 1
#endif
#ifndef MM_MX8_R64_BLK
#define MM_MX8_R64_BLK 1
#endif
#ifndef MM_NORM_BLK
#define MM_NORM_BLK 2
#endif
#ifndef MM_MX8_EVICT
#define MM_MX8_EVICT 1
#endif
#ifndef MM_MX8_R64_SMEM_EPI
#define MM_MX8_R64_SMEM_EPI 0
#endif
#ifndef MM_MX8_R64_S512_ODD
#define MM_MX8_R64_S512_ODD 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mx8_ldm4(u32 (&r)[4], const void* smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
#endif

#if DTR_MX8
static __device__ __forceinline__ void mx8_cp4(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<u32*>(smem) = 0u;
}
static __device__ __forceinline__ void mx8_cp16(void* smem, const void* gmem, const void* base, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem)), sz = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(pred ? gmem : base), "r"(sz));
}

#if !defined(MM_MX8_PLANAR)
template <u32 SH>
static __device__ __forceinline__ void mx8_load_fa(
    const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
#endif

template <u16 BB, u16 BA = 0u>
static __device__ __forceinline__ void mx8_mma_bb(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u, ba = BA, bb = BB;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(ba), "h"(z), "r"(sb), "h"(bb), "h"(z));
}

struct alignas(16) mx8_r64_k128_smem {
    u32 sw128[2][64][36];
    u32 sx[2][64][32];
    u32 sxs[2][64];
};
struct alignas(16) mx8_r64_s512_smem {
    u32 sw[64][132];
    u32 sx[2][64][32];
    u32 sxs[2][64];
};

static __device__ __forceinline__ void mx8_r64_load_sx_nc(
    u32 (*sx_buf)[32], u32* sxs_buf, const u8* xq, const u8* xs, u32 m, u32 k, u32 nblk,
    u32 r0, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    u32 k_off = st << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 mr = wr_row + dr;
        matmul::cp16(&sx_buf[mr][(wr_col ^ (mr & 7u)) << 2u],
                     xq + u64(r0 + mr) * k + k_off + (wr_col << 4u), r0 + mr < m);
    }
    if (tid < 64u) mx8_cp4(&sxs_buf[tid], xs + u64(r0 + tid) * nblk + (st << 2u), r0 + tid < m);
}

static __device__ __forceinline__ void mx8_r64_load_sx(
    u32 (*sx_buf)[32], u32* sxs_buf, const u8* xq, const u8* xs, u32 m, u32 k, u32 nblk,
    u32 r0, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    mx8_r64_load_sx_nc(sx_buf, sxs_buf, xq, xs, m, k, nblk, r0, st, tid, wr_row, wr_col);
    matmul::cp_commit();
}

template <u32 BLK>
static __device__ __forceinline__ void mx8_r64_blk(
    const u32* sw0, const u32* sw1, const u32 (*sx)[32], const u32 sxs_v[4],
    u32 base_w, u32 s_off, u32 m_base, u32 t, u32 lane, u32 lb_row, u32 lb_half, float acc[4][4]) {
    u32 a[4], fb[4][2];
#if defined(MM_MX8_PLANAR)
    u32 sa = u32(reinterpret_cast<const u8*>((lane & 1u) ? sw1 : sw0)[s_off + BLK]);
    u32 wp = base_w + (BLK << 3u) + t;
    a[0] = sw0[wp]; a[1] = sw1[wp]; a[2] = sw0[wp + 4u]; a[3] = sw1[wp + 4u];
#else
    (void)s_off;
    constexpr u32 OFF_B = BLK * 33u;
    constexpr u32 SH = ((OFF_B + 1u) & 3u) << 3u;
    constexpr u32 W_OFF = (OFF_B + 1u) >> 2u;
    u32 b_off = (base_w << 2u) + OFF_B;
    u32 sa = u32(reinterpret_cast<const u8*>((lane & 1u) ? sw1 : sw0)[b_off]);
    mx8_load_fa<SH>(sw0, sw1, base_w + W_OFF, t, a);
#endif
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 mr = m_base + (q << 4u) + lb_row, tmp[4];
        mx8_ldm4(tmp, &sx[mr][(((BLK << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
        fb[q << 1u][0] = tmp[0]; fb[q << 1u][1] = tmp[1];
        fb[(q << 1u) + 1u][0] = tmp[2]; fb[(q << 1u) + 1u][1] = tmp[3];
    }
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) mx8_mma_bb<BLK>(acc[ti], a, fb[ti], sa, sxs_v[ti]);
}

static __device__ __forceinline__ void mx8_r64_step(
    const u32* sw0, const u32* sw1, const u32 (*sx_buf)[32], const u32* sxs_buf, u32 base_w,
    u32 s_off, u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
    u32 sxs_v[4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) sxs_v[ti] = sxs_buf[m_base + (ti << 3u) + g];
    mx8_r64_blk<0u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<1u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<2u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
    mx8_r64_blk<3u>(sw0, sw1, sx_buf, sxs_v, base_w, s_off, m_base, t, lane, lb_row, lb_half, acc);
}

#if defined(MM_MX8_PLANAR)
static __device__ __forceinline__ void mx8_r64_load_swp(
    u32 (*sw_buf)[36], const u8* wc, const u8* ws, u32 n, u32 n0, u32 k, u32 nblk, u32 st,
    u32 tid, u32 wr_row, u32 wr_col) {
    u64 coff = (u64(st) << 7u) + (wr_col << 4u);
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = wr_row + dr;
        bool ok = n0 + nr < n;
        matmul::cp16(&sw_buf[nr][wr_col << 2u], ok ? (wc + u64(n0 + nr) * k + coff) : wc, ok);
    }
    if (tid < 64u) mx8_cp4(&sw_buf[tid][32u], ws + u64(n0 + tid) * nblk + (u64(st) << 2u), n0 + tid < n);
    matmul::cp_commit();
}

template <bool EVICT, bool K512>
static __device__ __forceinline__ void mx8_r64_load_s512p(
    const u8* wc, const u8* ws, u32 n0, u32 n, u32 k, u32 nblk, u32 ch, bool half, u32 tid,
    u32 warp, u32 lane, u64 pol, uint4 (&cur)[8], uint4& tail) {
    u64 coff = (u64(ch) << 8u) + (u64(lane) << 4u);
    bool col_ok = K512 || !half || (lane < 16u);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 nr = warp + (i << 3u);
        const u8* p = wc + u64(n0 + nr) * k + coff;
        cur[i] = (col_ok && n0 + nr < n) ? (EVICT ? matmul::ld_evict4(p, pol) : matmul::ld_nc4(p)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64u && n0 + tid < n) {
        const u8* tp = ws + u64(n0 + tid) * nblk + (u64(ch) << 3u);
        if constexpr (K512) tail = EVICT ? matmul::ld_evict4(tp, pol) : matmul::ld_nc4(tp);
        else {
            uint2 lo = matmul::ld_nc2(tp), hi = half ? make_uint2(0u, 0u) : matmul::ld_nc2(tp + 8u);
            tail = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else tail = make_uint4(0u, 0u, 0u, 0u);
}
#endif

static __device__ __forceinline__ void mx8_r64_load_stage(
    mx8_r64_k128_smem& sm, u32 dst, const u8* xq, const u8* xs, const u8* w, u32 m, u32 n, u32 k,
    u32 nblk, u32 r0, u32 n0, u32 row_bytes, u64 w_total, u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    mx8_r64_load_sx_nc(sm.sx[dst], sm.sxs[dst], xq, xs, m, k, nblk, r0, st, tid, wr_row, wr_col);
#if defined(MM_MX8_PLANAR)
    (void)row_bytes; (void)w_total;
    mx8_r64_load_swp(sm.sw128[dst], w + 128u, fg_mxfp8p_scales(w), n, n0, k, nblk, st, tid, wr_row, wr_col);
#else
    u64 st_off = u64(st) * 132ull;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = wr_row + dr;
        u64 aligned = (u64(n0 + nr) * row_bytes + st_off) & ~15ull;
        mx8_cp16(&sm.sw128[dst][nr][wr_col << 2u], w + aligned + (wr_col << 4u), w, n0 + nr < n);
    }
    if (tid < 64u) {
        bool ok = n0 + tid < n;
        u64 aligned = (u64(n0 + tid) * row_bytes + st_off) & ~15ull;
        if (ok && aligned + 144ull > w_total) matmul::cp8(&sm.sw128[dst][tid][32u], w + aligned + 128u, true);
        else mx8_cp16(&sm.sw128[dst][tid][32u], w + aligned + 128u, w, ok);
    }
    matmul::cp_commit();
#endif
}

static __device__ __forceinline__ void mx8_r64_sub(
    const u32* sw0, const u32* sw1, const u32 (*sx)[32], const u32* sxs, u32 sub,
    u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
#if defined(MM_MX8_PLANAR)
    mx8_r64_step(sw0, sw1, sx, sxs, sub << 5u, 512u + (sub << 2u), m_base, g, t, lane, lb_row, lb_half, acc);
#else
    mx8_r64_step(sw0, sw1, sx, sxs, sub * 33u, 0u, m_base, g, t, lane, lb_row, lb_half, acc);
#endif
}

static __device__ __forceinline__ uint2 mx8_ld_evict2(const u8* p, u64 pol) {
    u32 a, b;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(a), "=r"(b) : "l"(p), "l"(pol));
    return make_uint2(a, b);
}

template <bool EVICT, bool ODD_AL>
static __device__ __forceinline__ void mx8_r64_load_rows(
    const u8* w, u32 n0, u32 n, u64 row_bytes, u64 off, bool half, u32 warp, u32 lane, u64 pol,
    uint4 (&cur)[8]) {
    auto ld2 = [&](const u8* p) -> uint2 { return EVICT ? mx8_ld_evict2(p, pol) : matmul::ld_nc2(p); };
    u64 l16 = u64(lane) << 4u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 nr = warp + (i << 3u);
        const u8* p = w + u64(n0 + nr) * row_bytes + off + l16;
        if (n0 + nr < n && (!half || lane < 16u)) {
            if constexpr (ODD_AL) {
                uint2 a = ld2(p), b = ld2(p + 8u);
                cur[i] = make_uint4(a.x, a.y, b.x, b.y);
            } else cur[i] = EVICT ? matmul::ld_evict4(p, pol) : matmul::ld_nc4(p);
        } else if (n0 + nr < n && half && lane == 16u) {
            uint2 lo = ld2(p);
            cur[i] = make_uint4(lo.x, lo.y, 0u, 0u);
        } else cur[i] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool EVICT, bool FULL>
static __device__ __forceinline__ void mx8_r64_load_s512_np(
    const u8* w, u32 n0, u32 n, u64 row_bytes, u64 off, bool half, u32 tid, u32 warp, u32 lane,
    u64 pol, uint4 (&cur)[8], uint4& tail) {
    if constexpr (FULL) {
        (void)half;
        fg_mx64_load_s512<EVICT>(w, n0, n, row_bytes, off, tid, warp, lane, pol, cur, tail);
    } else {
        bool odd_al = ((u64(n0 + warp) * row_bytes + off) & 15ull) != 0ull;
        if (!odd_al) mx8_r64_load_rows<EVICT, false>(w, n0, n, row_bytes, off, half, warp, lane, pol, cur);
        else mx8_r64_load_rows<EVICT, true>(w, n0, n, row_bytes, off, half, warp, lane, pol, cur);
        if (!half && tid < 64u && n0 + tid < n) {
            u64 toff = u64(n0 + tid) * row_bytes + off + 512ull;
            if ((toff & 15ull) == 0ull) tail = EVICT ? matmul::ld_evict4(w + toff, pol) : matmul::ld_nc4(w + toff);
            else {
                uint2 a = EVICT ? mx8_ld_evict2(w + toff, pol) : matmul::ld_nc2(w + toff);
                uint2 b = EVICT ? mx8_ld_evict2(w + toff + 8u, pol) : matmul::ld_nc2(w + toff + 8u);
                tail = make_uint4(a.x, a.y, b.x, b.y);
            }
        } else tail = make_uint4(0u, 0u, 0u, 0u);
    }
}

static __device__ __forceinline__ void mx8_r64_k128(
    mx8_r64_k128_smem& sm, const u8* xq, const u8* xs, const u8* w, u32 m, u32 n, u32 k, u32 nblk,
    u32 r0, u32 n0, u32 row_bytes, u32 ch0, u32 ch1, u32 tid, u32 wr_row, u32 wr_col, u32 n_base,
    u32 m_base, u32 g, u32 t, u32 lane, u32 lb_row, u32 lb_half, float (&acc)[4][4]) {
    u32 st0 = ch0 << 1u, st1 = ch1 << 1u;
    u64 w_total = u64(n) * row_bytes;
    u32 odd_g = ((k >> 8u) & 1u) & (g & 1u);
    mx8_r64_load_stage(sm, 0u, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, w_total, st0, tid, wr_row, wr_col);
    for (u32 s = st0; s < st1; s++) {
        u32 buf = (s - st0) & 1u;
        bool more = s + 1u < st1;
        if (more) {
            mx8_r64_load_stage(sm, buf ^ 1u, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, w_total, s + 1u, tid, wr_row, wr_col);
            matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if (r0 + m_base < m) {
            const u32 *b0 = sm.sw128[buf][n_base + g], *b1 = sm.sw128[buf][n_base + g + 8u];
#if defined(MM_MX8_PLANAR)
            (void)odd_g;
            u32 bw = 0u, so = 128u;
#else
            u32 bw = (s & 3u) ^ (odd_g << 1u), so = 0u;
#endif
            mx8_r64_step(b0, b1, sm.sx[buf], sm.sxs[buf], bw, so, m_base, g, t, lane, lb_row, lb_half, acc);
        }
        if (more) prim::block_sync();
    }
}

template <bool SPLIT>
static __device__ __forceinline__ void mx8_r64_store_smem(
    float (*out_sm)[68], const float acc[4][4], const mma::o_t* other, mma::y_t* out,
    u32 m, u32 n, u32 n0, u32 r0, u32 n_base, u32 m_base, u32 g, u32 t, u32 tid, u32 p, u32 mode) {
    prim::block_sync();
    u32 lc0 = n_base + g, lc1 = lc0 + 8u;
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) {
        u32 lr = m_base + (ti << 3u) + (t << 1u);
        out_sm[lr][lc0] = acc[ti][0]; out_sm[lr][lc1] = acc[ti][2];
        out_sm[lr + 1u][lc0] = acc[ti][1]; out_sm[lr + 1u][lc1] = acc[ti][3];
    }
    prim::block_sync();
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 16u) {
        u32 row = r0 + sr + dr;
        if (row < m && col < n) {
            float4 v = *reinterpret_cast<const float4*>(&out_sm[sr + dr][sc4]);
            u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
            if (vec4 && col + 3u < n) {
                if (!SPLIT && mode != 0u) {
                    v.x = matmul::epilogue(v.x, other, off, col, mode);
                    v.y = matmul::epilogue(v.y, other, off + 1u, col + 1u, mode);
                    v.z = matmul::epilogue(v.z, other, off + 2u, col + 2u, mode);
                    v.w = matmul::epilogue(v.w, other, off + 3u, col + 3u, mode);
                }
                mma::store_y4(out + off, v);
            } else {
                float vals[4] = {v.x, v.y, v.z, v.w};
                for (u32 j = 0u; j < 4u && col + j < n; j++)
                    mma::store_y(out, off + j, SPLIT ? vals[j] : matmul::epilogue(vals[j], other, off + j, col + j, mode));
            }
        }
    }
}

template <bool SPLIT, bool FUSED, bool K512>
static __device__ __forceinline__ void mx8_r64_s512(
    const float* xpre, const u8* w, const mma::o_t* other, mma::y_t* out, float* part, u32* cnt,
    u32 m, u32 n, u32 k, u32 mode, u32 ks, u32 bx = blockIdx.x) {
    extern __shared__ u8 raw_smem[];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, wn = warp & 3u, nb = (n + 63u) >> 6u, r0 = blockIdx.y << 6u;
    fg_mx_tile tl = fg_mx_tile_init<6u, SPLIT>(bx, nb, k, ks);
    u32 ob = tl.ob, p = tl.p, n0 = tl.n0, ch0 = tl.ch0, ch1 = tl.ch1, nblk = k >> 5u;
    u64 row_bytes = tl.row_bytes;
    const u8 *xq = reinterpret_cast<const u8*>(xpre), *xs = xq + u64(m) * k;
    u32 n_base = wn << 4u, m_base = wm << 5u, wr_row = tid >> 3u, wr_col = tid & 7u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    float acc[4][4] = {};
#if defined(MM_MX8_PLANAR)
    constexpr bool USE_K128 = !K512 && SPLIT;
#else
    constexpr bool USE_K128 = !K512 && (MM_MX8_R64_S512_ODD == 0);
#endif
    if constexpr (USE_K128) {
        mx8_r64_k128_smem& sm = *reinterpret_cast<mx8_r64_k128_smem*>(raw_smem);
        mx8_r64_k128(sm, xq, xs, w, m, n, k, nblk, r0, n0, row_bytes, ch0, ch1, tid, wr_row, wr_col, n_base, m_base, g, t, lane, lb_row, lb_half, acc);
    } else {
        mx8_r64_s512_smem& sm = *reinterpret_cast<mx8_r64_s512_smem*>(raw_smem);
        u64 pol = (MM_MX8_EVICT != 0) ? fg_evict_pol() : 0ull;
        uint4 cur[8], tail;
#if defined(MM_MX8_PLANAR)
        (void)row_bytes;
        const u8 *wc = w + 128u, *ws = fg_mxfp8p_scales(w);
        mx8_r64_load_s512p<(MM_MX8_EVICT != 0), K512>(wc, ws, n0, n, k, nblk, ch0, !K512 && (ch0 + 1u == ch1), tid, warp, lane, pol, cur, tail);
#else
        u64 off = u64(ch0) * 264ull;
        mx8_r64_load_s512_np<(MM_MX8_EVICT != 0), K512>(w, n0, n, row_bytes, off, !K512 && (ch0 + 1u == ch1), tid, warp, lane, pol, cur, tail);
#endif
        const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
            bool half = !K512 && (ch + 1u == ch1);
            if (ch > ch0) prim::block_sync();
            fg_mx64_store_s512(sm.sw, tid, warp, lane, cur, tail);
            mx8_r64_load_sx(sm.sx[0], sm.sxs[0], xq, xs, m, k, nblk, r0, ch << 1u, tid, wr_row, wr_col);
            mx8_r64_load_sx(sm.sx[1], sm.sxs[1], xq, xs, m, k, nblk, r0, (ch << 1u) + 1u, tid, wr_row, wr_col);
            matmul::cp_wait1();
            prim::block_sync();
            if (ch + 2u < ch1) {
#if defined(MM_MX8_PLANAR)
                mx8_r64_load_s512p<(MM_MX8_EVICT != 0), K512>(wc, ws, n0, n, k, nblk, ch + 2u, !K512 && (ch + 3u == ch1), tid, warp, lane, pol, cur, tail);
#else
                mx8_r64_load_s512_np<(MM_MX8_EVICT != 0), K512>(w, n0, n, row_bytes, off += 528ull, !K512 && (ch + 3u == ch1), tid, warp, lane, pol, cur, tail);
#endif
            }
            u32 base_st = ch << 1u;
            if (r0 + m_base < m)
                mx8_r64_sub(sw0, sw1, sm.sx[0], sm.sxs[0], 0u, m_base, g, t, lane, lb_row, lb_half, acc);
            if (half) {
                matmul::cp_wait0(); prim::block_sync();
                if (r0 + m_base < m)
                    mx8_r64_sub(sw0, sw1, sm.sx[1], sm.sxs[1], 1u, m_base, g, t, lane, lb_row, lb_half, acc);
                break;
            }
#pragma unroll
            for (u32 sub = 1u; sub < 4u; sub++) {
                u32 xb = sub & 1u;
                if (sub < 3u) {
                    prim::block_sync();
                    mx8_r64_load_sx(sm.sx[xb ^ 1u], sm.sxs[xb ^ 1u], xq, xs, m, k, nblk, r0, base_st + sub + 1u, tid, wr_row, wr_col);
                    matmul::cp_wait1();
                } else matmul::cp_wait0();
                prim::block_sync();
                if (r0 + m_base < m)
                    mx8_r64_sub(sw0, sw1, sm.sx[xb], sm.sxs[xb], sub, m_base, g, t, lane, lb_row, lb_half, acc);
            }
        }
    }
    if constexpr (!FUSED && (MM_MX8_R64_SMEM_EPI != 0)) {
        (void)part; (void)cnt; (void)ob; (void)nb; (void)ks;
        mx8_r64_store_smem<SPLIT>(reinterpret_cast<float (*)[68]>(raw_smem), acc, other, out, m, n,
                                  n0, r0, n_base, m_base, g, t, tid, p, mode);
    } else {
        u32& is_last = *reinterpret_cast<u32*>(raw_smem);
        fg_r64_store<SPLIT, FUSED>(acc, other, out, part, cnt, m, n, n0, r0, n_base, m_base, g, t, ob, nb, p, ks, mode, is_last);
    }
}

template <bool SPLIT, bool K512>
static __device__ __forceinline__ void mx8_r64_multi_run(
    const float* xpre, fg_mx_pick pk, float* part, u32* cnt, u32 m, u32 k, u32 ks) {
    float* p_ptr = SPLIT ? (part + u64(pk.ob_base) * ks * (u64(m) << 6u)) : nullptr;
    u32* c_ptr = SPLIT ? (cnt + pk.ob_base) : nullptr;
    u32 bx_l = SPLIT ? (pk.p * (pk.n >> 6u) + pk.ob_l) : pk.ob_l;
    mx8_r64_s512<SPLIT, SPLIT, K512>(xpre, pk.w, nullptr, pk.y, p_ptr, c_ptr, m, pk.n, k, 0u, ks,
                                     bx_l);
}
#endif
#endif
