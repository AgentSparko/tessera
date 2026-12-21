// CUDA stacked MXFP8 matmul with Blackwell native Tensor-Core path.
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include <tessera/1/core>
#include "stacked_mx8_tc16.cuh"
#include "stacked_mx8_tc128.cuh"

#if defined(TESSERA_CUDA)

#ifndef DS41_SMX8_BLK
#define DS41_SMX8_BLK 4
#endif
#ifndef DS41_SMX8_TC_BLK
#define DS41_SMX8_TC_BLK 4
#endif
#ifndef DS41_SMX8_TC32_BLK
#define DS41_SMX8_TC32_BLK 4
#endif

static __device__ __forceinline__ float smx8_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
}

static __device__ __forceinline__ uint2 smx8_ld_cs2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

static __device__ __forceinline__ uint4 smx8_ld_cs4_safe(const u8* p, u64 off, u64 end) {
    if (off + 16ull <= end) return smx8_ld_cs4(p + off);
    u32 nb = (off < end) ? static_cast<u32>(end - off) : 0u;
    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
#pragma unroll 1
    for (u32 b = 0u; b < nb; b++) {
        u32 s = u32(__ldg(p + off + u64(b))) << ((b & 3u) << 3u), wi = b >> 2u;
        if (wi == 0u) v0 |= s;
        else if (wi == 1u) v1 |= s;
        else if (wi == 2u) v2 |= s;
        else v3 |= s;
    }
    return make_uint4(v0, v1, v2, v3);
}

static __device__ __forceinline__ void smx8_ld8(const u8* p, u32& w0, u32& w1) {
    if ((reinterpret_cast<u64>(p) & 1ull) == 0ull) {
        u32 h0 = __ldg(reinterpret_cast<const u16*>(p));
        u32 h1 = __ldg(reinterpret_cast<const u16*>(p + 2u));
        u32 h2 = __ldg(reinterpret_cast<const u16*>(p + 4u));
        u32 h3 = __ldg(reinterpret_cast<const u16*>(p + 6u));
        w0 = h0 | (h1 << 16u); w1 = h2 | (h3 << 16u);
    } else {
        u32 b0 = __ldg(p), h1 = __ldg(reinterpret_cast<const u16*>(p + 1u));
        u32 h2 = __ldg(reinterpret_cast<const u16*>(p + 3u));
        u32 h3 = __ldg(reinterpret_cast<const u16*>(p + 5u)), b7 = __ldg(p + 7u);
        w0 = b0 | (h1 << 8u) | ((h2 & 0xFFu) << 24u);
        w1 = (h2 >> 8u) | (h3 << 8u) | (b7 << 24u);
    }
}

static __device__ __forceinline__ float smx8_dot8(u32 w0, u32 w1, float4 x0, float4 x1) {
    float2 a0 = mma::e4m3x2_to_f32x2(w0), a1 = mma::e4m3x2_to_f32x2(w0 >> 16u);
    float2 a2 = mma::e4m3x2_to_f32x2(w1), a3 = mma::e4m3x2_to_f32x2(w1 >> 16u);
    float d = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, a1.y * x0.w)));
    return fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, d))));
}

template <u32 M_TILE>
static __device__ __forceinline__ void smx8_lanes_run(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 len, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
#if !defined(DS41_SMX8_PLANAR)
    __shared__ alignas(16) u32 sm_u32[DS41_SMX8_WARPS][136];
#endif
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 idx = blockIdx.x * DS41_SMX8_WARPS + warp;
    if (idx >= len) return;
    u32 batch = idx / n, col = idx - batch * n, r0 = blockIdx.y * M_TILE;
    u32 nr = min(rows - r0, M_TILE);
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[M_TILE] = {};
#if defined(DS41_SMX8_PLANAR)
    u64 row_idx = u64(batch) * block + first + col;
    const u8* cp = w + 128ull + row_idx * col_step;
    const u8* sp = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w))
        + row_idx * (col_step >> 5u);
    u32 chunks = k >> 8u, blk = lane >> 2u;
    bool full = (nr == M_TILE);
    uint2 p0 = make_uint2(0u, 0u);
    u32 e0 = 0u;
    auto fetch256 = [&](u32 ch, uint2& qv, u32& ev) {
        qv = smx8_ld_cs2(cp + (u64(ch) << 8u) + (u64(lane) << 3u));
        ev = __ldg(sp + (u64(ch) << 3u) + blk);
    };
    if (DS41_SMX8_EARLY && chunks > 0u) fetch256(0u, p0, e0);
    TESSERA_PDL();
    if (!DS41_SMX8_EARLY && chunks > 0u) fetch256(0u, p0, e0);
    for (u32 ch = 0u; ch < chunks; ch++) {
        uint2 qc = p0;
        u32 ec = e0;
        if (ch + 1u < chunks) fetch256(ch + 1u, p0, e0);
        float sc = smx8_e8m0(ec);
        u32 base = (ch << 8u) + (lane << 3u);
#pragma unroll
        for (u32 r = 0u; r < M_TILE; r++) {
            if (full || r < nr) {
                const mma::x_t* xp = xb + u64(r) * x_rs + base;
                acc[r] = fmaf(sc, smx8_dot8(qc.x, qc.y, mma::load_x4(xp), mma::load_x4(xp + 4u)),
                              acc[r]);
            }
        }
    }
#else
    const u8* wr = w + u64(batch) * block + first + u64(col) * col_step;
    if ((k & 511u) == 0u) {
        u32* buf32 = sm_u32[warp];
        u8* buf8 = reinterpret_cast<u8*>(buf32);
        u32 chunks = k >> 9u, blk = lane >> 2u, q = lane & 3u;
        u32 rem = static_cast<u32>(reinterpret_cast<u64>(wr) & 15ull);
        u32 tail_lanes = (rem == 0u) ? 1u : 2u;
        const u8* wa = wr - rem;
        u64 w_end = u64(rem) + u64(k >> 5u) * 33ull;
        bool full = (nr == M_TILE);
        auto fetch512 = [&](u32 ch, uint4& d0, uint4& d1) {
            u64 base_o = u64(ch) * 528ull;
            d0 = smx8_ld_cs4(wa + base_o + (u64(lane) << 4u));
            if (lane < tail_lanes) d1 = smx8_ld_cs4_safe(wa, base_o + 512ull + (u64(lane) << 4u), w_end);
        };
        uint4 p0, p1;
        if (DS41_SMX8_EARLY && chunks > 0u) fetch512(0u, p0, p1);
        TESSERA_PDL();
        if (!DS41_SMX8_EARLY && chunks > 0u) fetch512(0u, p0, p1);
        for (u32 ch = 0u; ch < chunks; ch++) {
            reinterpret_cast<uint4*>(buf32)[lane] = p0;
            if (lane < tail_lanes) reinterpret_cast<uint4*>(buf32)[32u + lane] = p1;
            __syncwarp();
            if (ch + 1u < chunks) fetch512(ch + 1u, p0, p1);
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bo = rem + step * 264u + blk * 33u;
                float sc = smx8_e8m0(buf8[bo]);
                u32 qo = bo + 1u + (q << 3u), wi = qo >> 2u, sh = (qo & 3u) << 3u;
                u32 v0 = buf32[wi], v1 = buf32[wi + 1u], v2 = sh ? buf32[wi + 2u] : 0u;
                u32 w0 = sh ? __funnelshift_r(v0, v1, sh) : v0;
                u32 w1 = sh ? __funnelshift_r(v1, v2, sh) : v1;
                u32 base = (ch << 9u) + (step << 8u) + (blk << 5u) + (q << 3u);
#pragma unroll
                for (u32 r = 0u; r < M_TILE; r++) {
                    if (full || r < nr) {
                        const mma::x_t* xp = xb + u64(r) * x_rs + base;
                        acc[r] = fmaf(sc, smx8_dot8(w0, w1, mma::load_x4(xp), mma::load_x4(xp + 4u)),
                                      acc[r]);
                    }
                }
            }
            __syncwarp();
        }
    } else if ((k & 255u) == 0u) {
        u32* buf32 = sm_u32[warp];
        u8* buf8 = reinterpret_cast<u8*>(buf32);
        u32 chunks = k >> 8u, blk = lane >> 2u, q = lane & 3u;
        bool full = (nr == M_TILE);
        auto fetch_ch = [&](u32 ch, u32& rem_o, u32& n_ch_o) -> uint4 {
            const u8* bp = wr + u64(ch) * 264ull;
            rem_o = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
            u32 tot = rem_o + 264u;
            n_ch_o = (tot + 15u) >> 4u;
            if (lane >= n_ch_o) return make_uint4(0u, 0u, 0u, 0u);
            const u8* src = (bp - rem_o) + (u64(lane) << 4u);
            if (ch + 1u == chunks && lane + 1u == n_ch_o) {
                u32 nb = tot - (lane << 4u), v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
#pragma unroll 1
                for (u32 b = 0u; b < nb; b++) {
                    u32 s = u32(__ldg(src + b)) << ((b & 3u) << 3u), wi = b >> 2u;
                    if (wi == 0u) v0 |= s;
                    else if (wi == 1u) v1 |= s;
                    else if (wi == 2u) v2 |= s;
                    else v3 |= s;
                }
                return make_uint4(v0, v1, v2, v3);
            }
            return smx8_ld_v4(src);
        };
        u32 rem = 0u, n_ch = 0u, nrem = 0u, nn_ch = 0u;
        uint4 pf = make_uint4(0u, 0u, 0u, 0u);
        if (DS41_SMX8_EARLY && chunks > 0u) pf = fetch_ch(0u, rem, n_ch);
        TESSERA_PDL();
        if (!DS41_SMX8_EARLY && chunks > 0u) pf = fetch_ch(0u, rem, n_ch);
        for (u32 ch = 0u; ch < chunks; ch++) {
            if (lane < n_ch) reinterpret_cast<uint4*>(buf32)[lane] = pf;
            __syncwarp();
            if (ch + 1u < chunks) pf = fetch_ch(ch + 1u, nrem, nn_ch);
            u32 bo = rem + blk * 33u;
            float sc = smx8_e8m0(buf8[bo]);
            u32 qo = bo + 1u + (q << 3u), wi = qo >> 2u, sh = (qo & 3u) << 3u;
            u32 v0 = buf32[wi], v1 = buf32[wi + 1u], v2 = sh ? buf32[wi + 2u] : 0u;
            u32 w0 = sh ? __funnelshift_r(v0, v1, sh) : v0;
            u32 w1 = sh ? __funnelshift_r(v1, v2, sh) : v1;
            u32 base = (ch << 8u) + (blk << 5u) + (q << 3u);
#pragma unroll
            for (u32 r = 0u; r < M_TILE; r++) {
                if (full || r < nr) {
                    const mma::x_t* xp = xb + u64(r) * x_rs + base;
                    acc[r] = fmaf(sc, smx8_dot8(w0, w1, mma::load_x4(xp), mma::load_x4(xp + 4u)),
                                  acc[r]);
                }
            }
            rem = nrem;
            n_ch = nn_ch;
            __syncwarp();
        }
    } else {
        TESSERA_PDL();
        for (u32 i = lane << 3u; i < k; i += 256u) {
            u32 g = i >> 5u, off = i & 31u;
            const u8* blk = wr + u64(g) * 33ull;
            float sc = smx8_e8m0(__ldg(blk));
            u32 w0, w1;
            smx8_ld8(blk + 1u + off, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < M_TILE; r++) {
                if (r >= nr) break;
                const mma::x_t* xp = xb + u64(r) * x_rs + i;
                acc[r] = fmaf(sc, smx8_dot8(w0, w1, mma::load_x4(xp), mma::load_x4(xp + 4u)),
                              acc[r]);
            }
        }
    }
#endif
#pragma unroll
    for (u32 r = 0u; r < M_TILE; r++) {
        if (r >= nr) break;
        float s = matmul::warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(batch) * o_bs + u64(r0 + r) * o_rs + col, s);
    }
}

#define DS41_SMX8_DEF(NAME, MT)                                                                    \
    extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_BLK) void NAME(           \
        const mma::x_t* x, const u8* w, mma::y_t* out, u32 len, u32 rows, u32 n, u32 k, u32 block, \
        u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {                         \
        smx8_lanes_run<MT>(x, w, out, len, rows, n, k, block, first, col_step, x_bs, x_rs, o_bs,   \
                           o_rs);                                                                  \
    }

DS41_SMX8_DEF(DS41_SMX8_NAME(r1), 1u)
DS41_SMX8_DEF(DS41_SMX8_NAME(r2), 2u)
DS41_SMX8_DEF(DS41_SMX8_NAME(r4), 4u)
DS41_SMX8_DEF(DS41_SMX8_NAME(r8), 8u)
#undef DS41_SMX8_DEF

#if defined(DS41_SMX8_X_MX8) && defined(DS41_SMX8_PREP)
#define DS41_SMX8_TC128_ENTRY DS41_SMX8_NAME(tc128_xmx8_prep)
#elif defined(DS41_SMX8_X_MX8)
#define DS41_SMX8_TC128_ENTRY DS41_SMX8_NAME(tc128_xmx8)
#elif defined(DS41_SMX8_PREP)
#define DS41_SMX8_TC128_ENTRY DS41_SMX8_NAME(tc128_prep)
#else
#define DS41_SMX8_TC128_ENTRY DS41_SMX8_NAME(tc128)
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static __device__ __forceinline__ void smx8_quant16(
    const mma::x_t* xp, bool ok, uint4& q, u32& sc) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        v0 = mma::load_x4(xp); v1 = mma::load_x4(xp + 4u);
        v2 = mma::load_x4(xp + 8u); v3 = mma::load_x4(xp + 12u);
    }
    u32 uam = max(max(smx8_f4_umax(v0), smx8_f4_umax(v1)),
                  max(smx8_f4_umax(v2), smx8_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    sc = 127u;
    q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv),
                       smx8_f4_e4m3(v2, inv), smx8_f4_e4m3(v3, inv));
    }
}

static __device__ __forceinline__ void smx8_quant_x(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 kb, u32 nb, u32 a_q[64][16], u32 a_s[64]) {
    u32 tid = threadIdx.x, r = tid >> 2u, bk = (tid >> 1u) & 1u, sub = tid & 1u;
    bool ok = (r0 + r < rows) && (bk < nb);
    const mma::x_t* xp = xb + u64(r0 + r) * x_rs + ((kb + bk) << 5u) + (sub << 4u);
    uint4 q;
    u32 sc;
    smx8_quant16(xp, ok, q, sc);
    *reinterpret_cast<uint4*>(&a_q[r][smx8_swiz16(r, (bk << 1u) | sub)]) = q;
    u32 sc_hi = __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
    if ((tid & 3u) == 0u) a_s[r] = (sc & 0xFFu) | ((sc_hi & 0xFFu) << 8u);
}
template <u32 W_ROWS, u32 W_COLS>
static __device__ __forceinline__ void smx8_cp_w(
    const u8* w0, u32 wr, u32 c, u64 step, u64 bo, u32 slab_bytes, bool last_slab,
    u32 (&dst)[W_ROWS][W_COLS]) {
    const u8* bp = w0 + u64(wr) * step + bo;
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    u32 tot = rem + slab_bytes, n_ch = (tot + 15u) >> 4u;
    if (c < n_ch) {
        const u8* src = (bp - rem) + (c << 4u);
        u32* d = &dst[wr][c << 2u];
        if (last_slab && c + 1u == n_ch) {
            u32 nb = tot - (c << 4u);
            u8* db = reinterpret_cast<u8*>(d);
            for (u32 i = 0u; i < nb; i++) db[i] = __ldg(src + i);
        } else {
            matmul::cp16(d, src, true);
        }
    }
}

static __device__ __forceinline__ void smx8_quant_x32(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 kb, u32 a_q[32][32], u32 a_s[32]) {
    u32 tid = threadIdx.x, r16 = tid >> 3u, bk = (tid >> 1u) & 3u, sub = tid & 1u;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 r = r16 + (p << 4u);
        bool ok = (r0 + r) < rows;
        const mma::x_t* xp = xb + u64(r0 + r) * x_rs + ((kb + bk) << 5u) + (sub << 4u);
        uint4 q;
        u32 sc;
        smx8_quant16(xp, ok, q, sc);
        *reinterpret_cast<uint4*>(&a_q[r][(((bk << 1u) | sub) ^ (r & 7u)) << 2u]) = q;
        u32 s1 = __shfl_xor_sync(0xFFFFFFFFu, sc, 2u);
        u32 pair = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u);
        u32 hi = __shfl_xor_sync(0xFFFFFFFFu, pair, 4u);
        if ((tid & 7u) == 0u) a_s[r] = pair | (hi << 16u);
    }
}


static __device__ __forceinline__ void smx8_mma_w(
    float acc[4], const u32 a_frag[4], const u32* rw, u32 sa,
    u32 w_rem, u32 wr, u32 step_rem, u32 kt_slab, u32 sb, u32 t) {
    u32 bo = ((w_rem + wr * step_rem + kt_slab) & 15u) + sb * 33u;
    u32 sb_w = u32(reinterpret_cast<const u8*>(rw)[bo]);
    u32 qo = bo + 1u, w0 = (qo >> 2u) + t, sh = (qo & 3u) << 3u;
    u32 b[2];
    b[0] = sh ? __funnelshift_r(rw[w0], rw[w0 + 1u], sh) : rw[w0];
    b[1] = sh ? __funnelshift_r(rw[w0 + 4u], rw[w0 + 5u], sh) : rw[w0 + 4u];
    mma::mma_mx8(acc, a_frag, b, sa, sb_w);
}

template <u32 NI, u32 STRIDE>
static __device__ __forceinline__ void smx8_dump_acc(
    float (*dst)[STRIDE], const float acc[NI][4], u32 lr, u32 col0, u32 t) {
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 lc = col0 + (ni << 3u) + (t << 1u);
        *reinterpret_cast<float2*>(&dst[lr][lc]) = make_float2(acc[ni][0], acc[ni][1]);
        *reinterpret_cast<float2*>(&dst[lr + 8u][lc]) = make_float2(acc[ni][2], acc[ni][3]);
    }
}

static __device__ __forceinline__ void smx8_store_row4(
    mma::y_t* d, float4 v, u32 o_rs, u32 o_bs) {
    if (((o_rs | o_bs) & 3u) == 0u) mma::store_y4(d, v);
    else {
        mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
        mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
    }
}

struct Smx8TcCtx {
    const mma::x_t* xb;
    const u8* wb;
#if defined(DS41_SMX8_PLANAR)
    const u8* wsb;
#endif
    mma::y_t* ob;
    u32 tid, warp, lane, g, t, a_ld_r, half_c, sa_off;
    u32 wr0, c0, wr1, c1, w_rem, step_rem, k_blks;
};

template <u32 W_COLS, u32 THREADS>
static __device__ __forceinline__ Smx8TcCtx smx8_tc_ctx(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batch, u32 n0, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 o_bs) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 wr0 = tid / W_COLS, c0 = tid - wr0 * W_COLS;
    u32 i1 = tid + THREADS, wr1 = i1 / W_COLS, c1 = i1 - wr1 * W_COLS;
#if defined(DS41_SMX8_PLANAR)
    u64 row0 = u64(batch) * block + first + n0;
    const u8* wb = w + 128ull + row0 * step;
    const u8* wsb = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w))
        + row0 * (step >> 5u);
    return {
        x + u64(batch) * x_bs, wb, wsb, out + u64(batch) * o_bs,
        tid, warp, lane, g, t, lane & 15u, lane >> 4u, g + ((t & 1u) << 3u),
        wr0, c0, wr1, c1, 0u, 0u, k >> 5u,
    };
#else
    const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
    return {
        x + u64(batch) * x_bs, wb, out + u64(batch) * o_bs,
        tid, warp, lane, g, t, lane & 15u, lane >> 4u, g + ((t & 1u) << 3u),
        wr0, c0, wr1, c1,
        static_cast<u32>(reinterpret_cast<u64>(wb) & 15ull), step & 15u, k >> 5u,
    };
#endif
}

template <u32 K_STEP, u32 W_ROWS, u32 W_COLS, typename QuantXFn, typename MmaFn>
static __device__ __forceinline__ void smx8_tc_loop(
    const Smx8TcCtx& c, u32 step, u32 (&w_raw)[2][W_ROWS][W_COLS],
#if defined(DS41_SMX8_PLANAR)
    u32 (&w_s)[2][W_ROWS],
#endif
    QuantXFn&& quant_x, MmaFn&& run_mma) {
    auto load_w = [&](u32 kb, u32 st) {
#if defined(DS41_SMX8_PLANAR)
        if constexpr (K_STEP == 2u) {
            u32 wr = c.tid >> 2u, wc = c.tid & 3u;
            matmul::cp16(&w_raw[st][wr][smx8_swiz16(wr, wc)],
                         c.wb + u64(wr) * step + (u64(kb) << 5u) + (u64(wc) << 4u), true);
            if (c.tid < W_ROWS) {
                w_s[st][c.tid] = u32(__ldg(reinterpret_cast<const u16*>(
                    c.wsb + u64(c.tid) * (step >> 5u) + kb)));
            }
        } else {
            u32 wr = c.tid >> 3u, wc = c.tid & 7u;
            matmul::cp16(&w_raw[st][wr][(wc ^ (wr & 7u)) << 2u],
                         c.wb + u64(wr) * step + (u64(kb) << 5u) + (u64(wc) << 4u), true);
            if (c.tid < W_ROWS) {
                w_s[st][c.tid] = __ldg(reinterpret_cast<const u32*>(
                    c.wsb + u64(c.tid) * (step >> 5u) + kb));
            }
        }
        matmul::cp_commit();
#else
        u32 rem_b = c.k_blks - kb;
        u32 sb_b = (K_STEP == 4u) ? 132u : (min(K_STEP, rem_b) * 33u);
        bool last = rem_b <= K_STEP;
        u64 bo = u64(kb) * 33ull;
        smx8_cp_w(c.wb, c.wr0, c.c0, step, bo, sb_b, last, w_raw[st]);
        if (c.wr1 < W_ROWS) smx8_cp_w(c.wb, c.wr1, c.c1, step, bo, sb_b, last, w_raw[st]);
        matmul::cp_commit();
#endif
    };
    u32 stage = 0u;
    load_w(0u, 0u);
    quant_x(0u, 0u);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 kb = 0u; kb < c.k_blks; kb += K_STEP) {
        u32 next = stage ^ 1u;
        bool has_next = (kb + K_STEP) < c.k_blks;
        if (has_next) load_w(kb + K_STEP, next);
        run_mma(stage, kb);
        if (has_next) {
            quant_x(kb + K_STEP, next);
            matmul::cp_wait0();
            prim::block_sync();
        }
        stage = next;
    }
    prim::block_sync();
}

#define DS41_SMX8_TC_PARAMS                                                                        \
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k,            \
        u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs
#define DS41_SMX8_TC_ARGS                                                                          \
    x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs, o_bs, o_rs

template <bool TC64>
static __device__ __forceinline__ void smx8_tc_tile(DS41_SMX8_TC_PARAMS) {
    (void)n;
    constexpr u32 M_ROWS = TC64 ? 64u : 32u, A_COLS = TC64 ? 16u : 32u;
    constexpr u32 W_ROWS = TC64 ? 64u : 16u;
#if defined(DS41_SMX8_PLANAR)
    constexpr u32 W_COLS = TC64 ? 16u : 32u;
#else
    constexpr u32 W_COLS = TC64 ? 24u : 44u;
#endif
    constexpr u32 K_STEP = TC64 ? 2u : 4u, NI = TC64 ? 4u : 2u;
    union alignas(16) sm_t {
        struct {
            u32 a_q[2][M_ROWS][A_COLS];
            u32 w_raw[2][W_ROWS][W_COLS];
            u32 a_s[2][M_ROWS];
#if defined(DS41_SMX8_PLANAR)
            u32 w_s[2][W_ROWS];
#endif
        } k;
        float ep[TC64 ? 1u : 2u][32][TC64 ? 68u : 16u];
    };
    __shared__ sm_t sm;
    u32 rtiles = (rows + M_ROWS - 1u) >> (TC64 ? 6u : 5u);
    u32 batch, r0, n0;
    if constexpr (TC64) {
        bool row_outer = (x_rs > x_bs || o_rs > o_bs)
            && u64(rows) * x_rs * sizeof(mma::x_t) >= (12ull << 20u);
        batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
        r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 6u;
        n0 = blockIdx.x << 6u;
    } else {
        batch = blockIdx.y / rtiles;
        if (batch >= batches) return;
        r0 = (blockIdx.y % rtiles) << 5u;
        n0 = blockIdx.x << 4u;
    }
    Smx8TcCtx c = smx8_tc_ctx<TC64 ? 6u : 10u, TC64 ? 256u : 128u>(
        x, w, out, batch, n0, k, block, first, step, x_bs, o_bs);
    u32 wm = TC64 ? (c.warp >> 1u) : (c.warp & 1u);
    u32 w_other = TC64 ? (c.warp & 1u) : (c.warp >> 1u);
    float acc[NI][4] = {};
    smx8_tc_loop<K_STEP>(
        c, step, sm.k.w_raw,
#if defined(DS41_SMX8_PLANAR)
        sm.k.w_s,
#endif
        [&](u32 kb, u32 st) {
            if constexpr (TC64) {
                smx8_quant_x(c.xb, r0, rows, x_rs, kb, min(2u, c.k_blks - kb),
                             sm.k.a_q[st], sm.k.a_s[st]);
            } else {
                smx8_quant_x32(c.xb, r0, rows, x_rs, kb, sm.k.a_q[st], sm.k.a_s[st]);
            }
        },
        [&](u32 st, u32 kb) {
            u32 nb = TC64 ? min(2u, c.k_blks - kb) : 2u, kt_slab = kb & 15u;
            u32 m_base = wm << 4u, r_ld = m_base + c.a_ld_r;
#pragma unroll
            for (u32 sbi = 0u; sbi < 2u; sbi++) {
                if constexpr (TC64) { if (sbi >= nb) break; }
                u32 sb = TC64 ? sbi : ((w_other << 1u) + sbi), a_frag[4];
                u32 a_col = TC64 ? smx8_swiz16(r_ld, (sb << 1u) | c.half_c)
                                 : ((((sb << 1u) | c.half_c) ^ (r_ld & 7u)) << 2u);
                mma::ldmatrix_x4(a_frag, &sm.k.a_q[st][r_ld][a_col]);
                u32 sp = sm.k.a_s[st][m_base + c.sa_off];
                u32 sa = TC64 ? ((sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu))
                              : ((sp >> (sb << 3u)) & 0xFFu);
#pragma unroll
                for (u32 ni = 0u; ni < NI; ni++) {
#if defined(DS41_SMX8_PLANAR)
                    (void)kt_slab;
                    u32 wr_base = (TC64 ? (w_other << 5u) : 0u) + (ni << 3u);
                    u32 wr_ld = wr_base + (c.lane & 7u), b_half = (c.lane >> 3u) & 1u;
                    u32 b_col = TC64 ? smx8_swiz16(wr_ld, (sb << 1u) | b_half)
                                     : ((((sb << 1u) | b_half) ^ (wr_ld & 7u)) << 2u);
                    u32 b[2];
                    mma::ldmatrix_x2(b, &sm.k.w_raw[st][wr_ld][b_col]);
                    u32 sb_w = (sm.k.w_s[st][wr_base + c.g] >> (sb << 3u)) & 0xFFu;
                    mma::mma_mx8(acc[ni], a_frag, b, sa, sb_w);
#else
                    u32 wr = (TC64 ? (w_other << 5u) : 0u) + (ni << 3u) + c.g;
                    smx8_mma_w(acc[ni], a_frag, sm.k.w_raw[st][wr], sa,
                               c.w_rem, wr, c.step_rem, kt_slab, sb, c.t);
#endif
                }
            }
        });
    if constexpr (TC64) {
        u32 sr = c.tid >> 4u, sc4 = (c.tid & 15u) << 2u;
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            if ((wm >> 1u) == half) {
                smx8_dump_acc<4u, 68u>(sm.ep[0], acc, ((wm & 1u) << 4u) + c.g, w_other << 5u, c.t);
            }
            prim::block_sync();
#pragma unroll
            for (u32 dr = 0u; dr < 32u; dr += 16u) {
                u32 r = r0 + (half << 5u) + sr + dr;
                if (r >= rows) continue;
                float4 v = *reinterpret_cast<const float4*>(&sm.ep[0][sr + dr][sc4]);
                smx8_store_row4(c.ob + u64(r) * o_rs + n0 + sc4, v, o_rs, o_bs);
            }
            if (half == 0u) prim::block_sync();
        }
    } else {
        smx8_dump_acc<2u, 16u>(sm.ep[w_other], acc, (wm << 4u) + c.g, 0u, c.t);
        prim::block_sync();
        u32 sr = c.tid >> 2u, sc4 = (c.tid & 3u) << 2u;
        if (r0 + sr < rows) {
            float4 va = *reinterpret_cast<const float4*>(&sm.ep[0][sr][sc4]);
            float4 vb = *reinterpret_cast<const float4*>(&sm.ep[1][sr][sc4]);
            float4 v = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            smx8_store_row4(c.ob + u64(r0 + sr) * o_rs + n0 + sc4, v, o_rs, o_bs);
        }
    }
}

// High-CTA 32x16x128 Blackwell MXFP8 kernel for small-batch decode.
extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, DS41_SMX8_TC32_BLK) void DS41_SMX8_NAME(tc32)(
    DS41_SMX8_TC_PARAMS) {
    TESSERA_PDL();
    smx8_tc_tile<false>(DS41_SMX8_TC_ARGS);
}

extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_TC_BLK) void DS41_SMX8_NAME(tc64)(
    DS41_SMX8_TC_PARAMS) {
    TESSERA_PDL();
    smx8_tc_tile<true>(DS41_SMX8_TC_ARGS);
}

extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_TC128_BLK) void DS41_SMX8_TC128_ENTRY(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    TESSERA_PDL();
    union alignas(16) sm_mx128_t {
#if defined(DS41_SMX8_PLANAR)
        struct { u32 sx[2][128][16]; u32 sw[2][128][16]; u32 sxs[2][128]; u32 sws[2][512]; } k;
#else
        struct { u32 sx[2][128][16]; u32 sw[2][128][20]; u32 sxs[2][128]; } k;
#endif
        struct { float out[64][132]; alignas(16) u32 xs[64]; } ep;
    };
    __shared__ sm_mx128_t sm;
    __shared__ Smx128Epi epi;
    u32 tid = threadIdx.x;
    if (tid == 0u) {
        u32 rtiles = (rows + 127u) >> 7u;
#if defined(DS41_SMX8_X_MX8)
        u64 x_eb = 1ull;
#else
        u64 x_eb = sizeof(mma::x_t);
#endif
        bool row_outer = (x_rs > x_bs || o_rs > o_bs)
            && u64(rows) * x_rs * x_eb >= (12ull << 20u)
            && u64(batches) * n * step <= (12ull << 20u);
        u32 batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
        u32 r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 7u;
        u32 n0 = blockIdx.x << 7u;
#if defined(DS41_SMX8_X_MX8)
        u32 epi_xrs = x_rs + (x_rs >> 5u);
        const u8* x_u8 = reinterpret_cast<const u8*>(x);
        const mma::x_t* xb = reinterpret_cast<const mma::x_t*>(
            x_u8 + u64(r0) * epi_xrs + u64(batch) * x_bs);
        const u8* xsb = x_u8 + u64(r0) * epi_xrs + u64(x_rs) + u64(batch) * (x_bs >> 5u);
#else
        const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
        u32 epi_xrs = x_rs;
#endif
#if defined(DS41_SMX8_PREP)
        mma::y_t* dst = out;
        u32 epi_bs = batch * (n >> 7u) + blockIdx.x;
#else
        mma::y_t* dst = out + u64(batch) * o_bs;
        u32 epi_bs = o_bs;
#endif
#if defined(DS41_SMX8_PLANAR)
        u64 row0 = u64(batch) * block + first + n0;
        const u8* wb = w + 128ull + row0 * step;
        const u8* wsb = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w))
            + row0 * (step >> 5u);
#if defined(DS41_SMX8_X_MX8)
        epi = {xb, xsb, wb, wsb, dst, rows, n0, r0, k >> 6u, 0u, step, epi_xrs, o_rs, epi_bs};
#else
        epi = {xb, wb, wsb, dst, rows, n0, r0, k >> 6u, 0u, step, epi_xrs, o_rs, epi_bs};
#endif
#else
        const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
        u32 w_rem = static_cast<u32>(reinterpret_cast<u64>(wb) & 15ull);
#if defined(DS41_SMX8_X_MX8)
        epi = {xb, xsb, wb, dst, rows, n0, r0, k >> 6u, w_rem, step, epi_xrs, o_rs, epi_bs};
#else
        epi = {xb, wb, dst, rows, n0, r0, k >> 6u, w_rem, step, epi_xrs, o_rs, epi_bs};
#endif
#endif
    }
    prim::block_sync();
    const volatile Smx128Epi* ep = &epi;
    float acc[2][8][4] = {};
#if defined(DS41_SMX8_PLANAR) && defined(DS41_SMX8_X_MX8)
    const u8* xb_u8 = reinterpret_cast<const u8*>(ep->xb);
    smx8_cp_x128<true>(sm.k.sx[0], sm.k.sxs[0], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, 0u);
    smx8_cp_w128p<true>(sm.k.sw[0], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, 0u);
    smx8_cp_x128<false>(sm.k.sx[1], sm.k.sxs[0], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, 1u);
    smx8_cp_w128p<false>(sm.k.sw[1], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, 1u);
    matmul::cp_wait1(); prim::block_sync();
#pragma unroll 1
    for (u32 s = 0u; s < ep->s_end; s += 2u) {
        u32 pair = s >> 1u, sxb = pair & 1u;
        const u32* sws_p = smx8_sws_at(sm.k.sws, pair, ep->step);
        const u32* sxs_p = sm.k.sxs[sxb];
        bool has_nxt = (s + 2u) < ep->s_end;
        smx8_run_k32p<0u, 0u, 0u>(sm.k.sw[0], sm.k.sx[0], sxs_p, sws_p, acc);
        smx8_run_k32p<2u, 1u, 1u>(sm.k.sw[0], sm.k.sx[0], sxs_p, sws_p, acc);
        matmul::cp_wait0(); prim::block_sync();
        if (has_nxt) {
            smx8_cp_x128<true>(sm.k.sx[0], sm.k.sxs[sxb ^ 1u], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, s + 2u);
            smx8_cp_w128p<true>(sm.k.sw[0], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, s + 2u);
            smx8_run_k32p<0u, 2u, 2u>(sm.k.sw[1], sm.k.sx[1], sxs_p, sws_p, acc);
            smx8_run_k32p<2u, 3u, 3u>(sm.k.sw[1], sm.k.sx[1], sxs_p, sws_p, acc);
            matmul::cp_wait0(); prim::block_sync();
            smx8_cp_x128<false>(sm.k.sx[1], sm.k.sxs[sxb ^ 1u], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, s + 3u);
            smx8_cp_w128p<false>(sm.k.sw[1], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, s + 3u);
        } else {
            smx8_run_k32p<0u, 2u, 2u>(sm.k.sw[1], sm.k.sx[1], sxs_p, sws_p, acc);
            smx8_run_k32p<2u, 3u, 3u>(sm.k.sw[1], sm.k.sx[1], sxs_p, sws_p, acc);
        }
    }
#elif defined(DS41_SMX8_PLANAR)
    smx8_cp_w128p<true>(sm.k.sw[0], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, 0u);
    smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, 0u);
    smx8_cp_w128p<false>(sm.k.sw[1], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, 1u);
    matmul::cp_wait1(); prim::block_sync();
#pragma unroll 1
    for (u32 s = 0u; s < ep->s_end; s += 2u) {
        const u32* sws_p = smx8_sws_at(sm.k.sws, s >> 1u, ep->step);
        bool has_nxt = (s + 2u) < ep->s_end;
#if defined(X_BF16)
        Smx8XHalf xh = smx8_ld_x128_half<0u>(ep->xb, ep->r0, ep->rows, ep->x_rs, s + 1u);
        smx8_run_k32p<0u, 0u, 0u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], sws_p, acc);
        smx8_st_x128_half<0u>(sm.k.sx[1], sm.k.sxs[1], xh);
        xh = smx8_ld_x128_half<1u>(ep->xb, ep->r0, ep->rows, ep->x_rs, s + 1u);
        smx8_run_k32p<2u, 1u, 1u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], sws_p, acc);
        smx8_st_x128_half<1u>(sm.k.sx[1], sm.k.sxs[1], xh);
#else
        smx8_quant_x128(sm.k.sx[1], sm.k.sxs[1], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 1u);
        smx8_run_k32p<0u, 0u, 0u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], sws_p, acc);
        smx8_run_k32p<2u, 1u, 1u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], sws_p, acc);
#endif
        matmul::cp_wait0(); prim::block_sync();
        if (has_nxt) {
            smx8_cp_w128p<true>(sm.k.sw[0], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, s + 2u);
#if defined(X_BF16)
            xh = smx8_ld_x128_half<0u>(ep->xb, ep->r0, ep->rows, ep->x_rs, s + 2u);
            smx8_run_k32p<0u, 2u, 0u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
            smx8_st_x128_half<0u>(sm.k.sx[0], sm.k.sxs[0], xh);
            xh = smx8_ld_x128_half<1u>(ep->xb, ep->r0, ep->rows, ep->x_rs, s + 2u);
            smx8_run_k32p<2u, 3u, 1u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
            smx8_st_x128_half<1u>(sm.k.sx[0], sm.k.sxs[0], xh);
#else
            smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 2u);
            smx8_run_k32p<0u, 2u, 0u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
            smx8_run_k32p<2u, 3u, 1u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
#endif
            matmul::cp_wait0(); prim::block_sync();
            smx8_cp_w128p<false>(sm.k.sw[1], sm.k.sws, ep->wb, ep->wsb, ep->step, tid, s + 3u);
        } else {
            smx8_run_k32p<0u, 2u, 0u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
            smx8_run_k32p<2u, 3u, 1u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], sws_p, acc);
        }
    }
#else
    u32 wrc = smx8_pack_wrc128(tid);
#if defined(DS41_SMX8_X_MX8)
    const u8* xb_u8 = reinterpret_cast<const u8*>(ep->xb);
    smx8_cp_x128<true>(sm.k.sx[0], sm.k.sxs[0], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, 0u);
    smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, wrc, 0u);
    smx8_cp_x128<false>(sm.k.sx[1], sm.k.sxs[0], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, 1u);
    smx8_cp_w128<false>(sm.k.sw[1], ep->wb, ep->step, tid, wrc, 1u);
#else
    smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, wrc, 0u);
    smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, 0u);
    smx8_cp_w128<false>(sm.k.sw[1], ep->wb, ep->step, tid, wrc, 1u);
#endif
    matmul::cp_wait1(); prim::block_sync();
#pragma unroll 1
    for (u32 s = 0u; s < ep->s_end; s += 2u) {
#if defined(DS41_SMX8_X_MX8)
        u32 sxb = (s >> 1u) & 1u;
        const u32 *sxs0 = sm.k.sxs[sxb], *sxs1 = sxs0;
        constexpr u16 BB1 = 2u;
#else
        const u32 *sxs0 = sm.k.sxs[0], *sxs1 = sm.k.sxs[1];
        constexpr u16 BB1 = 0u;
        smx8_quant_x128(sm.k.sx[1], sm.k.sxs[1], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 1u);
#endif
        smx8_mma_k64<0u, 0u>(sm.k.sw[0], sm.k.sx[0], sxs0, s, ep->w_rem, ep->step, acc);
        matmul::cp_wait0(); prim::block_sync();
        bool has_nxt = (s + 2u) < ep->s_end;
        if (has_nxt) {
#if defined(DS41_SMX8_X_MX8)
            smx8_cp_x128<true>(sm.k.sx[0], sm.k.sxs[sxb ^ 1u], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, s + 2u);
            smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, wrc, s + 2u);
#else
            smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, wrc, s + 2u);
            smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 2u);
#endif
        }
        smx8_mma_k64<1u, BB1>(sm.k.sw[1], sm.k.sx[1], sxs1, s + 1u, ep->w_rem, ep->step, acc);
        if (has_nxt) {
            matmul::cp_wait0(); prim::block_sync();
#if defined(DS41_SMX8_X_MX8)
            smx8_cp_x128<false>(sm.k.sx[1], sm.k.sxs[sxb ^ 1u], xb_u8, ep->xsb, ep->x_rs, ep->r0, ep->rows, tid, s + 3u);
#endif
            if (s + 4u == ep->s_end) smx8_cp_w128<true>(sm.k.sw[1], ep->wb, ep->step, tid, wrc, s + 3u);
            else smx8_cp_w128<false>(sm.k.sw[1], ep->wb, ep->step, tid, wrc, s + 3u);
        }
    }
#endif
    mma::y_t* ob = ep->ob;
    u32 erows = ep->rows, er0 = ep->r0, eors = ep->o_rs, eobs = ep->o_bs;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, n_base = (warp & 3u) << 5u;
#if !defined(DS41_SMX8_PREP)
    u32 en0 = ep->n0, sr = warp, sc4 = lane << 2u;
    bool aligned4 = (((eors | eobs) & 3u) == 0u);
#endif
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if (wm == pass) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = n_base + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < 8u; mi++) {
                    u32 lr = (mi << 3u) + (t << 1u);
                    sm.ep.out[lr][c0] = acc[ni][mi][0];
                    sm.ep.out[lr][c1] = acc[ni][mi][2];
                    sm.ep.out[lr + 1u][c0] = acc[ni][mi][1];
                    sm.ep.out[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
#if defined(DS41_SMX8_PREP)
        u32 by = er0 >> 7u, ek_out = eors, epair = eobs, sub8 = tid & 7u;
        u32 ns = ek_out >> 6u, s = (epair << 1u) | (sub8 >> 2u), c16 = sub8 & 3u;
        u32* dst_tile = reinterpret_cast<u32*>(ob) + (u64(by) * ns + s) * 2048ull;
#pragma unroll 1
        for (u32 dr = 0u; dr < 64u; dr += 32u) {
            u32 lr = (tid >> 3u) + dr, r_in_128 = (pass << 6u) + lr;
            bool ok = (er0 + r_in_128) < erows;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
            if (ok) {
                const float* sp = &sm.ep.out[lr][sub8 << 4u];
                v0 = *reinterpret_cast<const float4*>(sp);
                v1 = *reinterpret_cast<const float4*>(sp + 4u);
                v2 = *reinterpret_cast<const float4*>(sp + 8u);
                v3 = *reinterpret_cast<const float4*>(sp + 12u);
            }
            u32 uam = max(max(smx8_f4_umax(v0), smx8_f4_umax(v1)),
                          max(smx8_f4_umax(v2), smx8_f4_umax(v3)));
            uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
            u32 e = 127u;
            uint4 q = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                float inv = 1.0f;
                e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
                q = make_uint4(smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv),
                               smx8_f4_e4m3(v2, inv), smx8_f4_e4m3(v3, inv));
            }
            *reinterpret_cast<uint4*>(
                &dst_tile[(r_in_128 << 4u) + smx8_swiz16(r_in_128, c16)]) = q;
            u32 sc4 = mma::pack_sc4<2u>(e);
            if (sub8 == 0u) sm.ep.xs[lr] = sc4;
        }
        prim::block_sync();
        if (tid < 16u) {
            u32* xs_t = reinterpret_cast<u32*>(
                reinterpret_cast<u8*>(ob) + u64((erows + 127u) & ~127u) * u64(ek_out));
            *reinterpret_cast<uint4*>(
                xs_t + (u64(by) * (ek_out >> 7u) + epair) * 128ull
                + (pass << 6u) + (tid << 2u)) = *reinterpret_cast<const uint4*>(&sm.ep.xs[tid << 2u]);
        }
#else
#pragma unroll 1
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 row = er0 + (pass << 6u) + sr + dr;
            if (row >= erows) continue;
            float4 v = *reinterpret_cast<const float4*>(&sm.ep.out[sr + dr][sc4]);
            mma::y_t* d = ob + u64(row) * eors + en0 + sc4;
            if (aligned4) smx8_st_cs4(d, v);
            else {
                mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
                mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
            }
        }
#endif
    }
}
#else
extern "C" __global__ void DS41_SMX8_NAME(tc8)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void DS41_SMX8_NAME(tc16)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void DS41_SMX8_NAME(sk8)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
    u32, float*, u32*) {}
extern "C" __global__ void DS41_SMX8_NAME(sk16)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
    u32, float*, u32*) {}
extern "C" __global__ void DS41_SMX8_NAME(tc32)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void DS41_SMX8_NAME(tc64)(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void DS41_SMX8_TC128_ENTRY(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
#endif

#endif
