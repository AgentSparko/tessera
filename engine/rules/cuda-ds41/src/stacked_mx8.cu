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
#ifndef DS41_SMX8_TC16_BLK
#define DS41_SMX8_TC16_BLK 4
#endif
#ifndef DS41_SMX8_TC32_BLK
#define DS41_SMX8_TC32_BLK 4
#endif
#ifndef DS41_SMX8_TC128_BLK
#define DS41_SMX8_TC128_BLK 2
#endif
constexpr u32 DS41_SMX8_TC32_THREADS = 128u;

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

static __device__ __forceinline__ uint4 smx8_ld_cs4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d0, d1, d2, d3;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "l"(p));
    return make_uint4(d0, d1, d2, d3);
#else
    return smx8_ld_v4(p);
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
    __shared__ alignas(16) u32 sm_u32[DS41_SMX8_WARPS][136];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 idx = blockIdx.x * DS41_SMX8_WARPS + warp;
    if (idx >= len) return;
    u32 batch = idx / n, col = idx - batch * n, r0 = blockIdx.y * M_TILE;
    u32 nr = min(rows - r0, M_TILE);
    const u8* wr = w + u64(batch) * block + first + u64(col) * col_step;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[M_TILE] = {};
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
        fetch512(0u, p0, p1);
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
        uint4 pf = fetch_ch(0u, rem, n_ch);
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

static __device__ __forceinline__ void smx8_quant_x32(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 kb, u32 a_q[32][32], u32 a_s[32]) {
    u32 tid = threadIdx.x, r16 = tid >> 3u, bk = (tid >> 1u) & 3u, sub = tid & 1u;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 r = r16 + (p << 4u);
        bool ok = (r0 + r) < rows;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
        if (ok) {
            const mma::x_t* xp = xb + u64(r0 + r) * x_rs + ((kb + bk) << 5u) + (sub << 4u);
            v0 = mma::load_x4(xp); v1 = mma::load_x4(xp + 4u);
            v2 = mma::load_x4(xp + 8u); v3 = mma::load_x4(xp + 12u);
        }
        u32 uam = max(max(smx8_f4_umax(v0), smx8_f4_umax(v1)),
                      max(smx8_f4_umax(v2), smx8_f4_umax(v3)));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 sc = 127u;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            float inv = 1.0f;
            sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q = make_uint4(smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv),
                           smx8_f4_e4m3(v2, inv), smx8_f4_e4m3(v3, inv));
        }
        *reinterpret_cast<uint4*>(&a_q[r][(((bk << 1u) | sub) ^ (r & 7u)) << 2u]) = q;
        u32 s1 = __shfl_xor_sync(0xFFFFFFFFu, sc, 2u);
        u32 pair = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u);
        u32 hi = __shfl_xor_sync(0xFFFFFFFFu, pair, 4u);
        if ((tid & 7u) == 0u) a_s[r] = pair | (hi << 16u);
    }
}
static __device__ __forceinline__ void smx8_cp_w32_one(
    const u8* w0, u32 wr, u32 c, u64 step, u64 bo, bool last_slab, u32 dst[16][44]) {
    const u8* bp = w0 + u64(wr) * step + bo;
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    u32 tot = rem + 132u, n_ch = (tot + 15u) >> 4u;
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

static __device__ __forceinline__ u64 smx8_ev_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ uint4 smx8_ld_ev4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
template <u32 SH>
static __device__ __forceinline__ void smx8_fa512(const u32* sw0, const u32* sw1, u32 w0, u32 (&fa)[4]) {
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
template <u32 NT, u32 BLK>
static __device__ __forceinline__ void smx8_tc16_blk(
    const u32* sw0, const u32* sw1, u32 warp, const mma::x_t* const x_row[NT], u32 rows,
    u32 ch_blk, u32 g, u32 t, float acc[NT][4]) {
    constexpr u32 OFF = BLK * 33u, SH = ((OFF + 1u) & 3u) << 3u, W_ADD = (OFF + 1u) >> 2u;
    u32 bo = warp * 132u + OFF, fa[4];
    u32 sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
    smx8_fa512<SH>(sw0, sw1, warp * 33u + W_ADD + t, fa);
    u32 k_blk = (ch_blk + (warp << 2u) + BLK) << 5u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
        if (mr < rows) {
            const mma::x_t* xp = x_row[ti] + k_blk;
            v0 = mma::load_x4(xp);
            v1 = mma::load_x4(xp + 16u);
        }
        u32 uam = max(smx8_f4_umax(v0), smx8_f4_umax(v1));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        float inv = 1.0f;
        u32 sb = (uam == 0u) ? 127u : ((uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv));
        u32 fb[2] = {smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv)};
        mma::mma_mx8(acc[ti], fa, fb, sa, sb);
    }
}
template <u32 NT>
static __device__ __forceinline__ void smx8_tc16_run(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    (void)n;
    constexpr u32 M_PAD = NT * 8u;
    union alignas(16) sm_t {
        u32 sw[2][16][140];
        float red[4][M_PAD][17];
    };
    __shared__ sm_t sm;
    u32 batch = blockIdx.y;
    if (batch >= batches) return;
    u32 n0 = blockIdx.x << 4u, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, r_base = warp << 2u;
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
    mma::y_t* ob = out + u64(batch) * o_bs;
    const mma::x_t* x_row[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) x_row[ti] = xb + u64((ti << 3u) + g) * x_rs + u64(t << 2u);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    u64 pol = smx8_ev_pol(), l16 = u64(lane) << 4u;
    u32 nchunks = k >> 9u;
    uint4 cur[5];
    const u8* w_base = wb + u64(r_base) * step;
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) cur[r] = smx8_ld_ev4(w_base + u64(r) * step + l16, pol);
    if (lane < 4u) cur[4] = smx8_ld_ev4(w_base + u64(lane) * step + 512ull, pol);
#pragma unroll 1
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 buf = ch & 1u;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][128u]) = cur[4];
        prim::block_sync();
        const u32 *sw0 = sm.sw[buf][g], *sw1 = sm.sw[buf][g + 8u];
        u32 ch_blk = ch << 4u;
        bool has_n = (ch + 1u < nchunks);
        const u8* wn = w_base + u64(ch + 1u) * 528ull;
        if (has_n) cur[0] = smx8_ld_ev4(wn + l16, pol);
        smx8_tc16_blk<NT, 0u>(sw0, sw1, warp, x_row, rows, ch_blk, g, t, acc);
        if (has_n) cur[1] = smx8_ld_ev4(wn + step + l16, pol);
        smx8_tc16_blk<NT, 1u>(sw0, sw1, warp, x_row, rows, ch_blk, g, t, acc);
        if (has_n) cur[2] = smx8_ld_ev4(wn + 2ull * step + l16, pol);
        smx8_tc16_blk<NT, 2u>(sw0, sw1, warp, x_row, rows, ch_blk, g, t, acc);
        if (has_n) {
            cur[3] = smx8_ld_ev4(wn + 3ull * step + l16, pol);
            if (lane < 4u) cur[4] = smx8_ld_ev4(wn + u64(lane) * step + 512ull, pol);
        }
        smx8_tc16_blk<NT, 3u>(sw0, sw1, warp, x_row, rows, ch_blk, g, t, acc);
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = tid & 15u, tr0 = tid >> 4u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = tr0 + (ti << 3u);
        if (tr < rows) {
            float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
            mma::store_y(ob, u64(tr) * o_rs + n0 + col, v);
        }
    }
}
extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, DS41_SMX8_TC16_BLK) void ds41_stacked_mx8_tc8(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    smx8_tc16_run<1u>(x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs, o_bs, o_rs);
}
extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, DS41_SMX8_TC16_BLK) void ds41_stacked_mx8_tc16(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    smx8_tc16_run<2u>(x, w, out, batches, rows, n, k, block, first, step, x_bs, x_rs, o_bs, o_rs);
}

// High-CTA 32x16x128 Blackwell MXFP8 kernel for small-batch decode.
extern "C" __global__ __launch_bounds__(DS41_SMX8_TC32_THREADS, DS41_SMX8_TC32_BLK) void ds41_stacked_mx8_tc32(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    (void)n;
    union alignas(16) sm_mx32_t {
        struct { u32 a_q[2][32][32]; u32 w_raw[2][16][44]; u32 a_s[2][32]; } k;
        float red[2][32][16];
    };
    __shared__ sm_mx32_t sm;
    u32 rtiles = (rows + 31u) >> 5u, batch = blockIdx.y / rtiles;
    if (batch >= batches) return;
    u32 r0 = (blockIdx.y % rtiles) << 5u, n0 = blockIdx.x << 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wm = warp & 1u, wk = warp >> 1u;
    u32 a_ld_r = lane & 15u, half_c = lane >> 4u, sa_off = g + ((t & 1u) << 3u);
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
    mma::y_t* ob = out + u64(batch) * o_bs;
    u32 wr0 = tid / 10u, c0 = tid - wr0 * 10u;
    u32 i1 = tid + 128u, wr1 = i1 / 10u, c1 = i1 - wr1 * 10u;
    u32 w_rem = static_cast<u32>(reinterpret_cast<u64>(wb) & 15ull), step_rem = step & 15u;
    u32 k_blks = k >> 5u, stage = 0u;
    auto load_w = [&](u32 kb, u32 dst[16][44]) {
        bool last = (kb + 4u) >= k_blks;
        u64 bo = u64(kb) * 33ull;
        smx8_cp_w32_one(wb, wr0, c0, step, bo, last, dst);
        if (tid < 32u) smx8_cp_w32_one(wb, wr1, c1, step, bo, last, dst);
        matmul::cp_commit();
    };
    float acc[2][4] = {};
    load_w(0u, sm.k.w_raw[0]);
    smx8_quant_x32(xb, r0, rows, x_rs, 0u, sm.k.a_q[0], sm.k.a_s[0]);
    matmul::cp_wait0(); prim::block_sync();
    for (u32 kb = 0u; kb < k_blks; kb += 4u) {
        u32 next = stage ^ 1u;
        bool has_next = (kb + 4u) < k_blks;
        if (has_next) load_w(kb + 4u, sm.k.w_raw[next]);
        u32 kt_slab = kb & 15u, sb_base = wk << 1u, m_base = wm << 4u, r_ld = m_base + a_ld_r;
#pragma unroll
        for (u32 sbi = 0u; sbi < 2u; sbi++) {
            u32 sb = sb_base + sbi, a_frag[4];
            mma::ldmatrix_x4(
                a_frag, &sm.k.a_q[stage][r_ld][(((sb << 1u) | half_c) ^ (r_ld & 7u)) << 2u]);
            u32 sa = (sm.k.a_s[stage][m_base + sa_off] >> (sb << 3u)) & 0xFFu;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 wr = (ni << 3u) + g, rem_w = (w_rem + wr * step_rem + kt_slab) & 15u;
                u32 bo = rem_w + sb * 33u;
                const u32* rw = sm.k.w_raw[stage][wr];
                u32 sb_w = u32(reinterpret_cast<const u8*>(rw)[bo]);
                u32 qo = bo + 1u, w0 = (qo >> 2u) + t, sh = (qo & 3u) << 3u;
                u32 b[2];
                b[0] = sh ? __funnelshift_r(rw[w0], rw[w0 + 1u], sh) : rw[w0];
                b[1] = sh ? __funnelshift_r(rw[w0 + 4u], rw[w0 + 5u], sh) : rw[w0 + 4u];
                mma::mma_mx8(acc[ni], a_frag, b, sa, sb_w);
            }
        }
        if (has_next) {
            smx8_quant_x32(xb, r0, rows, x_rs, kb + 4u, sm.k.a_q[next], sm.k.a_s[next]);
            matmul::cp_wait0(); prim::block_sync();
        }
        stage = next;
    }
    prim::block_sync();
    u32 lr = (wm << 4u) + g;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 lc = (ni << 3u) + (t << 1u);
        *reinterpret_cast<float2*>(&sm.red[wk][lr][lc]) = make_float2(acc[ni][0], acc[ni][1]);
        *reinterpret_cast<float2*>(&sm.red[wk][lr + 8u][lc]) = make_float2(acc[ni][2], acc[ni][3]);
    }
    prim::block_sync();
    u32 sr = tid >> 2u, sc4 = (tid & 3u) << 2u;
    if (r0 + sr < rows) {
        float4 va = *reinterpret_cast<const float4*>(&sm.red[0][sr][sc4]);
        float4 vb = *reinterpret_cast<const float4*>(&sm.red[1][sr][sc4]);
        float4 v = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        mma::y_t* d = ob + u64(r0 + sr) * o_rs + n0 + sc4;
        if (((o_rs | o_bs) & 3u) == 0u) mma::store_y4(d, v);
        else {
            mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
            mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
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

// Swapped A=W, B=X 128x128x64 Blackwell MXFP8 Tensor-Core kernel.
template <u16 BB>
static __device__ __forceinline__ void smx8_mma_mx8(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u, bb = BB;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bb), "h"(z));
}
static __device__ __forceinline__ u32 smx8_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
static __device__ __forceinline__ u32 smx8_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv,
                            __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv,
                            __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}
static __device__ __forceinline__ void smx8_st_cs4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi));
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}
static __device__ __forceinline__ void smx8_cvt_bf16(uint4 h0, uint4 h1, bool ok, uint4& q, u32& e) {
    u32 m0 = smx8_bmax_nan(smx8_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                           smx8_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = smx8_bmax_nan(smx8_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                           smx8_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = smx8_bmax_nan(m0, m1), uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(smx8_bf4_e4m3(h0.x, h0.y, inv), smx8_bf4_e4m3(h0.z, h0.w, inv),
                       smx8_bf4_e4m3(h1.x, h1.y, inv), smx8_bf4_e4m3(h1.z, h1.w, inv));
    }
}
static __device__ __forceinline__ void smx8_quant_x128(
    u32 (*sx_st)[16], u32* sxs_st, const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 s) {
    u32 tid = threadIdx.x, r_base = tid >> 2u, sub4 = tid & 3u;
    const mma::x_t* p0 = xb + u64(r_base) * x_rs + (u64(s) << 6u) + (sub4 << 4u);
    auto st = [&](u32 rl, uint4 q, u32 e) {
        *reinterpret_cast<uint4*>(&sx_st[rl][smx8_swiz16(rl, sub4)]) = q;
        u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        if (sub4 == 0u) sxs_st[rl] = (e & 0xFFu) | ((e_hi & 0xFFu) << 8u);
    };
#if defined(X_BF16)
#pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
        bool ok = (r0 + r_base + (p << 6u)) < rows;
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = h0, q;
        if (ok) {
            const u16* bp = reinterpret_cast<const u16*>(p0 + (p ? (u64(x_rs) << 6u) : 0ull));
            h0 = *reinterpret_cast<const uint4*>(bp);
            h1 = *reinterpret_cast<const uint4*>(bp + 8u);
        }
        u32 e;
        smx8_cvt_bf16(h0, h1, ok, q, e);
        st(r_base + (p << 6u), q, e);
    }
#else
#pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
        bool ok = (r0 + r_base + (p << 6u)) < rows;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
        if (ok) {
            const float* fp = reinterpret_cast<const float*>(p0 + (p ? (u64(x_rs) << 6u) : 0ull));
            v0 = *reinterpret_cast<const float4*>(fp);
            v1 = *reinterpret_cast<const float4*>(fp + 4u);
            v2 = *reinterpret_cast<const float4*>(fp + 8u);
            v3 = *reinterpret_cast<const float4*>(fp + 12u);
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
        st(r_base + (p << 6u), q, e);
    }
#endif
}
template <bool LAST>
static __device__ __forceinline__ void smx8_cp_w128_one(
    u32 (*sw_st)[20], const u8* wb, u32 step, u32 wr, u32 wc, u64 s_off) {
    const u8* bp = wb + u64(wr) * step + s_off;
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    const u8* src = (bp - rem) + (wc << 4u);
    u32* dst = &sw_st[wr][wc << 2u];
    if constexpr (LAST) {
        if (wc == 4u && rem < 14u) {
            u32 nb = rem + 2u;
            u8* db = reinterpret_cast<u8*>(dst);
            for (u32 i = 0u; i < nb; i++) db[i] = __ldg(src + i);
            return;
        }
    }
    matmul::cp16(dst, src, true);
}
template <bool LAST>
static __device__ __forceinline__ void smx8_cp_w128(
    u32 (*sw_st)[20], const u8* wb, u32 step, u32 tid, u32 s) {
    u64 s_off = u64(s) * 66ull;
    u32 wr0 = tid / 5u, wc0 = tid - wr0 * 5u;
    smx8_cp_w128_one<LAST>(sw_st, wb, step, wr0, wc0, s_off);
    u32 i1 = tid + 256u, wr1 = i1 / 5u, wc1 = i1 - wr1 * 5u;
    smx8_cp_w128_one<LAST>(sw_st, wb, step, wr1, wc1, s_off);
    if (tid < 128u) {
        u32 i2 = tid + 512u, wr2 = i2 / 5u, wc2 = i2 - wr2 * 5u;
        smx8_cp_w128_one<LAST>(sw_st, wb, step, wr2, wc2, s_off);
    }
    matmul::cp_commit();
}
template <u32 SH>
static __device__ __forceinline__ void smx8_load_fa(
    const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0];
        fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
template <u32 SH, u32 C_BASE, u16 BB>
static __device__ __forceinline__ void smx8_run_k32(
    const u32 (*sw_st)[20], const u32 (*sx_st)[16], const u32* sxs_st,
    u32 w_base, u32 bo, u32 n_base, u32 m_base, u32 g, u32 t, u32 lb_row, u32 lb_half,
    float acc[2][8][4]) {
    u32 fa[2][4], sa[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 nr0 = n_base + (ni << 4u) + g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa[ni] = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
        smx8_load_fa<SH>(sw0, sw1, w_base, t, fa[ni]);
    }
    u32 sx_base = static_cast<u32>(
        __cvta_generic_to_shared(&sx_st[m_base + lb_row][smx8_swiz16(lb_row, C_BASE | lb_half)]));
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        if (q == 2u) asm volatile("" ::: "memory");
        u32 addr = sx_base + (q << 10u);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fb[0]), "=r"(fb[1]), "=r"(fb[2]), "=r"(fb[3])
                     : "r"(addr));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs_st[m_base + (q << 4u) + g];
        u32 sb1 = sxs_st[m_base + (q << 4u) + 8u + g];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            smx8_mma_mx8<BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            smx8_mma_mx8<BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
        }
    }
}
template <u32 PAR>
static __device__ __forceinline__ void smx8_mma_k64(
    const u32 (*sw_st)[20], const u32 (*sx_st)[16], const u32* sxs_st,
    u32 s, u32 w_rem, u32 step, float acc[2][8][4]) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 m_base = (warp >> 2u) << 6u, n_base = (warp & 3u) << 5u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 odd_g = (w_rem + ((g & 1u) ? (step & 15u) : 0u)) & 15u;
    u32 rem = (((s & 7u) << 1u) + odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u;
    constexpr u32 SH1 = (PAR == 0u) ? 16u : 0u;
    constexpr u32 W1_ADD = (PAR == 0u) ? 8u : 9u;
    smx8_run_k32<SH0, 0u, 0u>(sw_st, sx_st, sxs_st, w0, rem, n_base, m_base, g, t, lb_row, lb_half, acc);
    smx8_run_k32<SH1, 2u, 1u>(sw_st, sx_st, sxs_st, w0 + W1_ADD, rem + 33u, n_base, m_base, g, t, lb_row, lb_half, acc);
}
struct Smx128Epi {
    const mma::x_t* xb;
    const u8* wb;
    mma::y_t* ob;
    u32 rows, n0, r0, s_end, w_rem, step, x_rs, o_rs, o_bs;
};

extern "C" __global__ __launch_bounds__(DS41_SMX8_THREADS, DS41_SMX8_TC128_BLK) void ds41_stacked_mx8_tc128(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    (void)n;
    union alignas(16) sm_mx128_t {
        struct { u32 sx[2][128][16]; u32 sw[2][128][20]; u32 sxs[2][128]; } k;
        float out[64][132];
    };
    __shared__ sm_mx128_t sm;
    __shared__ Smx128Epi epi;
    u32 tid = threadIdx.x;
    if (tid == 0u) {
        u32 rtiles = (rows + 127u) >> 7u;
        bool row_outer = (x_rs > x_bs || o_rs > o_bs)
            && u64(rows) * x_rs * sizeof(mma::x_t) >= (12ull << 20u);
        u32 batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
        u32 r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 7u;
        u32 n0 = blockIdx.x << 7u;
        const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
        const u8* wb = w + u64(batch) * block + first + u64(n0) * step;
        u32 w_rem = static_cast<u32>(reinterpret_cast<u64>(wb) & 15ull);
        epi = {xb, wb, out + u64(batch) * o_bs, rows, n0, r0, k >> 6u, w_rem, step, x_rs, o_rs, o_bs};
    }
    prim::block_sync();
    const volatile Smx128Epi* ep = &epi;
    float acc[2][8][4] = {};
    smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, 0u);
    smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, 0u);
    smx8_cp_w128<false>(sm.k.sw[1], ep->wb, ep->step, tid, 1u);
    matmul::cp_wait1(); prim::block_sync();
#pragma unroll 1
    for (u32 s = 0u; s < ep->s_end; s += 2u) {
        smx8_quant_x128(sm.k.sx[1], sm.k.sxs[1], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 1u);
        smx8_mma_k64<0u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], s, ep->w_rem, ep->step, acc);
        matmul::cp_wait0(); prim::block_sync();
        bool has_nxt = (s + 2u) < ep->s_end;
        if (has_nxt) {
            smx8_cp_w128<false>(sm.k.sw[0], ep->wb, ep->step, tid, s + 2u);
            smx8_quant_x128(sm.k.sx[0], sm.k.sxs[0], ep->xb, ep->r0, ep->rows, ep->x_rs, s + 2u);
        }
        smx8_mma_k64<1u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], s + 1u, ep->w_rem, ep->step, acc);
        if (has_nxt) {
            matmul::cp_wait0(); prim::block_sync();
            if (s + 4u == ep->s_end) smx8_cp_w128<true>(sm.k.sw[1], ep->wb, ep->step, tid, s + 3u);
            else smx8_cp_w128<false>(sm.k.sw[1], ep->wb, ep->step, tid, s + 3u);
        }
    }
    mma::y_t* ob = ep->ob;
    u32 erows = ep->rows, en0 = ep->n0, er0 = ep->r0, eors = ep->o_rs, eobs = ep->o_bs;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, n_base = (warp & 3u) << 5u;
    u32 sr = warp, sc4 = lane << 2u;
    bool aligned4 = (((eors | eobs) & 3u) == 0u);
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
                    sm.out[lr][c0] = acc[ni][mi][0];
                    sm.out[lr][c1] = acc[ni][mi][2];
                    sm.out[lr + 1u][c0] = acc[ni][mi][1];
                    sm.out[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 row = er0 + (pass << 6u) + sr + dr;
            if (row >= erows) continue;
            float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
            mma::y_t* d = ob + u64(row) * eors + en0 + sc4;
            if (aligned4) smx8_st_cs4(d, v);
            else {
                mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
                mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
            }
        }
    }
}
#else
extern "C" __global__ void ds41_stacked_mx8_tc8(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void ds41_stacked_mx8_tc16(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void ds41_stacked_mx8_tc32(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void ds41_stacked_mx8_tc64(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
extern "C" __global__ void ds41_stacked_mx8_tc128(
    const mma::x_t*, const u8*, mma::y_t*, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
#endif

#endif
