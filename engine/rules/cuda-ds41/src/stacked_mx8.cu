// CUDA stacked MXFP8 matmul with Blackwell native Tensor-Core path.
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

constexpr u32 DS41_SMX8_WARPS = 8u;
constexpr u32 DS41_SMX8_THREADS = 256u;
#ifndef DS41_SMX8_BLK
#define DS41_SMX8_BLK 4
#endif
#ifndef DS41_SMX8_TC_BLK
#define DS41_SMX8_TC_BLK 4
#endif

static __device__ __forceinline__ float smx8_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
}

static __device__ __forceinline__ uint4 smx8_ld_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d[4];
    mma::ld_nc_v4<true>(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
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
    __shared__ alignas(16) u32 sm_u32[DS41_SMX8_WARPS][72];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 idx = blockIdx.x * DS41_SMX8_WARPS + warp;
    if (idx >= len) return;
    u32 batch = idx / n, col = idx - batch * n, r0 = blockIdx.y * M_TILE;
    u32 nr = min(rows - r0, M_TILE);
    const u8* wr = w + u64(batch) * block + first + u64(col) * col_step;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[M_TILE] = {};
    if ((k & 255u) == 0u) {
        u32* buf32 = sm_u32[warp];
        u8* buf8 = reinterpret_cast<u8*>(buf32);
        u32 chunks = k >> 8u, blk = lane >> 2u, q = lane & 3u;
        bool full = (nr == M_TILE);
        for (u32 ch = 0u; ch < chunks; ch++) {
            const u8* bp = wr + u64(ch) * 264ull;
            u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
            u32 tot = rem + 264u, n_ch = (tot + 15u) >> 4u;
            __syncwarp();
            if (lane < n_ch) {
                const u8* src = (bp - rem) + (u64(lane) << 4u);
                if (ch + 1u == chunks && lane + 1u == n_ch) {
                    u32 nb = tot - (lane << 4u);
                    u8* d = buf8 + (lane << 4u);
                    for (u32 b = 0u; b < nb; b++) d[b] = __ldg(src + b);
                } else {
                    reinterpret_cast<uint4*>(buf32)[lane] = smx8_ld_v4(src);
                }
            }
            __syncwarp();
            u32 bo = rem + blk * 33u;
            float sc = smx8_e8m0(buf8[bo]);
            u32 qo = bo + 1u + (q << 3u), wi = qo >> 2u, sh = (qo & 3u) << 3u;
            u32 w0 = sh ? __funnelshift_r(buf32[wi], buf32[wi + 1u], sh) : buf32[wi];
            u32 w1 = sh ? __funnelshift_r(buf32[wi + 1u], buf32[wi + 2u], sh) : buf32[wi + 1u];
            u32 base = (ch << 8u) + (blk << 5u) + (q << 3u);
#pragma unroll
            for (u32 r = 0u; r < M_TILE; r++) {
                if (full || r < nr) {
                    const mma::x_t* xp = xb + u64(r) * x_rs + base;
                    acc[r] = fmaf(sc, smx8_dot8(w0, w1, mma::load_x4(xp), mma::load_x4(xp + 4u)),
                                  acc[r]);
                }
            }
        }
    } else {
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

DS41_SMX8_DEF(ds41_stacked_mx8_r1, 1u)
DS41_SMX8_DEF(ds41_stacked_mx8_r2, 2u)
DS41_SMX8_DEF(ds41_stacked_mx8_r4, 4u)
DS41_SMX8_DEF(ds41_stacked_mx8_r8, 8u)
#undef DS41_SMX8_DEF

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static __device__ __forceinline__ u32 smx8_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}
static __device__ __forceinline__ u32 smx8_f4_e4m3(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(v.x * inv, v.y * inv))
        | (u32(mma::f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}
static __device__ __forceinline__ u32 smx8_f4_umax(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}
static __device__ __forceinline__ void smx8_quant_x(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 kb, u32 nb, u32 a_q[64][16], u32 a_s[64]) {
    u32 tid = threadIdx.x, r = tid >> 2u, bk = (tid >> 1u) & 1u, sub = tid & 1u;
    bool ok = (r0 + r < rows) && (bk < nb);
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        const mma::x_t* xp = xb + u64(r0 + r) * x_rs + ((kb + bk) << 5u) + (sub << 4u);
        v0 = mma::load_x4(xp); v1 = mma::load_x4(xp + 4u);
        v2 = mma::load_x4(xp + 8u); v3 = mma::load_x4(xp + 12u);
    }
    u32 uam = max(max(smx8_f4_umax(v0), smx8_f4_umax(v1)),
                  max(smx8_f4_umax(v2), smx8_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1));
    u32 sc = 127u;
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv),
                       smx8_f4_e4m3(v2, inv), smx8_f4_e4m3(v3, inv));
    }
    *reinterpret_cast<uint4*>(&a_q[r][smx8_swiz16(r, (bk << 1u) | sub)]) = q;
    u32 sc_hi = __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
    if ((tid & 3u) == 0u) a_s[r] = (sc & 0xFFu) | ((sc_hi & 0xFFu) << 8u);
}
static __device__ __forceinline__ void smx8_cp_w(
    const u8* w0, u32 wr, u32 c, u64 step, u64 bo, u32 slab_bytes, bool last_slab,
    u32 dst[64][24]) {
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

extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_TC_BLK) void ds41_stacked_mx8_tc64(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    union alignas(16) sm_mx_t {
        struct { u32 a_q[2][64][16]; u32 w_raw[2][64][24]; u32 a_s[2][64]; } k;
        float out[32][68];
    };
    __shared__ sm_mx_t sm;
    u32 tile = blockIdx.x, rtiles = (rows + 63u) >> 6u, tid = threadIdx.x, warp = tid >> 5u;
    bool row_outer = (x_rs > x_bs || o_rs > o_bs) && u64(rows) * x_rs * sizeof(mma::x_t) >= (12ull << 20u);
    u32 batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
    u32 r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 6u, n0 = tile << 6u;
    u32 lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u;
    u32 a_ld_r = lane & 15u, half_c = lane >> 4u, sa_off = g + ((t & 1u) << 3u);
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
    mma::y_t* ob = out + u64(batch) * o_bs;
    u32 wr0 = tid / 6u, c0 = tid - wr0 * 6u;
    u32 i1 = tid + 256u, wr1 = i1 / 6u, c1 = i1 - wr1 * 6u;
    u32 w_rem = static_cast<u32>(reinterpret_cast<u64>(wb) & 15ull), step_rem = step & 15u;
    u32 k_blks = k >> 5u, stage = 0u;
    auto load_w = [&](u32 kb, u32 dst[64][24]) {
        u32 rem_b = k_blks - kb, sb_b = min(2u, rem_b) * 33u;
        bool last = rem_b <= 2u;
        u64 bo = u64(kb) * 33ull;
        smx8_cp_w(wb, wr0, c0, step, bo, sb_b, last, dst);
        if (wr1 < 64u) smx8_cp_w(wb, wr1, c1, step, bo, sb_b, last, dst);
        matmul::cp_commit();
    };
    float acc[4][4] = {};
    load_w(0u, sm.k.w_raw[0]);
    smx8_quant_x(xb, r0, rows, x_rs, 0u, min(2u, k_blks), sm.k.a_q[0], sm.k.a_s[0]);
    matmul::cp_wait0(); prim::block_sync();
    for (u32 kb = 0u; kb < k_blks; kb += 2u) {
        u32 next = stage ^ 1u, nb = min(2u, k_blks - kb);
        bool has_next = (kb + 2u < k_blks);
        if (has_next) load_w(kb + 2u, sm.k.w_raw[next]);
        u32 kt_slab = kb & 15u;
#pragma unroll
        for (u32 sb = 0u; sb < 2u; sb++) {
            if (sb >= nb) break;
            u32 m_base = wm << 4u, r_ld = m_base + a_ld_r, a_frag[4];
            mma::ldmatrix_x4(a_frag, &sm.k.a_q[stage][r_ld][smx8_swiz16(r_ld, (sb << 1u) | half_c)]);
            u32 sp = sm.k.a_s[stage][m_base + sa_off];
            u32 sa = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 wr = (wn << 5u) + (ni << 3u) + g;
                u32 rem_w = (w_rem + wr * step_rem + kt_slab) & 15u;
                u32 bo = rem_w + sb * 33u;
                u32 sb_w = u32(reinterpret_cast<const u8*>(sm.k.w_raw[stage][wr])[bo]);
                u32 qo = bo + 1u, w0 = (qo >> 2u) + t, sh = (qo & 3u) << 3u;
                u32 b[2];
                b[0] = sh ? __funnelshift_r(sm.k.w_raw[stage][wr][w0], sm.k.w_raw[stage][wr][w0 + 1u], sh)
                          : sm.k.w_raw[stage][wr][w0];
                b[1] = sh ? __funnelshift_r(sm.k.w_raw[stage][wr][w0 + 4u], sm.k.w_raw[stage][wr][w0 + 5u], sh)
                          : sm.k.w_raw[stage][wr][w0 + 4u];
                mma::mma_mx8(acc[ni], a_frag, b, sa, sb_w);
            }
        }
        if (has_next) {
            smx8_quant_x(xb, r0, rows, x_rs, kb + 2u, min(2u, k_blks - (kb + 2u)),
                         sm.k.a_q[next], sm.k.a_s[next]);
            matmul::cp_wait0(); prim::block_sync();
        }
        stage = next;
    }
    prim::block_sync();
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u;
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        if ((wm >> 1u) == half) {
            u32 lr = ((wm & 1u) << 4u) + g;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 lc = (wn << 5u) + (ni << 3u) + (t << 1u);
                *reinterpret_cast<float2*>(&sm.out[lr][lc]) = make_float2(acc[ni][0], acc[ni][1]);
                *reinterpret_cast<float2*>(&sm.out[lr + 8u][lc]) = make_float2(acc[ni][2], acc[ni][3]);
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 dr = 0u; dr < 32u; dr += 16u) {
            u32 r = r0 + (half << 5u) + sr + dr;
            if (r >= rows) continue;
            float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
            mma::y_t* d = ob + u64(r) * o_rs + n0 + sc4;
            if (((o_rs | o_bs) & 3u) == 0u) mma::store_y4(d, v);
            else {
                mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
                mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
            }
        }
        if (half == 0u) prim::block_sync();
    }
}
#else
extern "C" __global__ void ds41_stacked_mx8_tc64(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
#endif

#endif
