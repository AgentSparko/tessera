// Blackwell MXFP4 grouped MoE Tensor-Core GEMM with clamped SwiGLU.
#include <tessera/1/matmul>
#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef DS41_MX4_MIN_BLOCKS
#define DS41_MX4_MIN_BLOCKS 2
#endif
#ifndef DS41_MX4_GM
#define DS41_MX4_GM 8u
#endif
constexpr u32 DS41_MX4_THREADS = 256u;
constexpr u32 DS41_MX4_MAX_EXP = 1024u;
constexpr u32 DS41_MX4_TILE = 128u;
constexpr u32 DS41_MX4_SLAB = 2u;
constexpr u32 DS41_MX4_BLK_B = 17u;
constexpr u32 DS41_MX4_ROW_U32 = 16u;

static __device__ __forceinline__ float mx4_silu(float v) {
    return v / (1.0f + expf(-v));
}

// Pass 1: per-block expert histogram without global atomics.
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, 2) void ds41_mx4_sort_hist(
    const u32* ids, u32* block_hist, u32 total_picks, u32 experts, u32 first, u32 num_blocks) {
    __shared__ u32 sm[DS41_MX4_MAX_EXP];
    u32 tid = threadIdx.x;
    for (u32 e = tid; e < experts; e += blockDim.x) sm[e] = 0u;
    prim::block_sync();
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 lo = static_cast<u32>((u64(total_picks) * b) / num_blocks);
    u32 hi = static_cast<u32>((u64(total_picks) * (b + 1u)) / num_blocks);
    for (u32 i = lo + tid; i < hi; i += blockDim.x) {
        u32 raw = ids[i];
        if (raw >= first) {
            u32 e = raw - first;
            if (e < experts) atomicAdd(&sm[e], 1u);
        }
    }
    prim::block_sync();
    u32* dst = block_hist + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) dst[e] = sm[e];
}

// Pass 2: prefix sums and M-tile schedule.
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, 1) void ds41_mx4_sort_prefix(
    const u32* block_hist, u32* block_off, u32* offsets, u32* tile_meta, u32 experts,
    u32 num_blocks, u32 tile_m) {
    __shared__ u32 ec[DS41_MX4_MAX_EXP];
    u32 tid = threadIdx.x;
    for (u32 e = tid; e < experts; e += blockDim.x) {
        u32 sum = 0u;
        for (u32 b = 0u; b < num_blocks; b++) {
            u64 at = u64(b) * experts + e;
            block_off[at] = sum;
            sum += block_hist[at];
        }
        ec[e] = sum;
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 cur = 0u, tiles = 0u;
        for (u32 e = 0u; e < experts; e++) {
            offsets[e] = cur;
            u32 n = ec[e];
            cur += n;
            if (n > 0u) {
                for (u32 m0 = 0u; m0 < n; m0 += tile_m) {
                    tile_meta[1u + 2u * tiles] = e;
                    tile_meta[2u + 2u * tiles] = m0;
                    tiles++;
                }
            }
        }
        offsets[experts] = cur;
        tile_meta[0] = tiles;
    }
}

// Pass 3: stable per-block scatter into pick permutation.
extern "C" __global__ __launch_bounds__(32, 4) void ds41_mx4_sort_scatter(
    const u32* ids, const u32* block_off, const u32* offsets, u32* perm, u32 total_picks,
    u32 experts, u32 first, u32 num_blocks) {
    __shared__ u32 cur[DS41_MX4_MAX_EXP];
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 tid = threadIdx.x;
    const u32* bo = block_off + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) cur[e] = offsets[e] + bo[e];
    prim::block_sync();
    if (tid == 0u) {
        u32 lo = static_cast<u32>((u64(total_picks) * b) / num_blocks);
        u32 hi = static_cast<u32>((u64(total_picks) * (b + 1u)) / num_blocks);
        for (u32 i = lo; i < hi; i++) {
            u32 raw = ids[i];
            if (raw >= first) {
                u32 e = raw - first;
                if (e < experts) perm[cur[e]++] = i;
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 BM>
struct alignas(16) mx4_smem {
    union {
        struct {
            u32 a_q[2][BM][16];
            u32 w_raw[2][DS41_MX4_TILE][DS41_MX4_ROW_U32];
        };
        float ep[32][136];
    };
    u32 a_s[2][BM];
    u32 rows[BM];
};

static __device__ __forceinline__ u32 mx4_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

static __device__ __forceinline__ u32 mx4_pack4(float4 v, float inv) {
    u32 lo = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u32 hi = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return lo | (hi << 16u);
}

static __device__ __forceinline__ float4 mx4_ld_f4(const void* x_ptr, u64 off, bool x_f32) {
    if (x_f32) return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(x_ptr) + off));
    uint2 h = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(x_ptr) + off));
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
}

template <bool X_F32>
static __device__ __forceinline__ u32 mx4_quant16(const void* x_ptr, u64 off, bool ok, uint4& q) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        v0 = mx4_ld_f4(x_ptr, off, X_F32);
        v1 = mx4_ld_f4(x_ptr, off + 4ull, X_F32);
        v2 = mx4_ld_f4(x_ptr, off + 8ull, X_F32);
        v3 = mx4_ld_f4(x_ptr, off + 12ull, X_F32);
    }
    auto u4 = [](float4 a) {
        u32 x = max(__float_as_uint(a.x) & 0x7FFFFFFFu, __float_as_uint(a.y) & 0x7FFFFFFFu);
        u32 y = max(__float_as_uint(a.z) & 0x7FFFFFFFu, __float_as_uint(a.w) & 0x7FFFFFFFu);
        return max(x, y);
    };
    u32 uam = max(max(u4(v0), u4(v1)), max(u4(v2), u4(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1));
    if (!ok) { q = make_uint4(0u, 0u, 0u, 0u); return 127u; }
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    q = make_uint4(mx4_pack4(v0, inv), mx4_pack4(v1, inv), mx4_pack4(v2, inv), mx4_pack4(v3, inv));
    return sc;
}

template <bool X_F32>
static __device__ __forceinline__ void mx4_quant_body(
    const void* x_ptr, u32* out, u32 x_rows, u32 k) {
    u32 k_blks = k >> 5u;
    u64 blk2 = u64(blockIdx.x) * DS41_MX4_THREADS + threadIdx.x;
    u64 blk = blk2 >> 1u;
    u32 sub = static_cast<u32>(blk2 & 1ull);
    bool ok = blk < u64(x_rows) * u64(k_blks);
    u64 off = (blk << 5u) + (u64(sub) << 4u);
    uint4 q;
    u32 sc = mx4_quant16<X_F32>(x_ptr, off, ok, q);
    if (!ok) return;
    u8* dst = reinterpret_cast<u8*>(out);
    *reinterpret_cast<uint4*>(dst + off) = q;
    if (sub == 0u) dst[u64(x_rows) * u64(k) + blk] = static_cast<u8>(sc);
}

template <u32 BM>
static __device__ __forceinline__ void mx4_load_x_q(
    const u8* x_q, const u8* x_s, const u32 src_rows[BM], u32 kb, u32 nb, u32 k, u32 k_blks,
    u32 a_q[BM][16], u32 a_s[BM]) {
    u32 tid = threadIdx.x;
    if constexpr (BM == 64u) {
        u32 r = tid >> 2u, c16 = tid & 3u, sr = src_rows[r];
        bool ok = (sr != 0xFFFFFFFFu) && (c16 < (nb << 1u));
        const u8* src = ok ? (x_q + u64(sr) * k + u64((kb << 5u) + (c16 << 4u))) : x_q;
        matmul::cp16(&a_q[r][mx4_swiz16(r, c16)], src, ok);
        if (c16 == 0u) {
            u32 s0 = (sr != 0xFFFFFFFFu) ? u32(__ldg(x_s + u64(sr) * k_blks + kb)) : 127u;
            u32 s1 = (sr != 0xFFFFFFFFu && nb > 1u)
                         ? u32(__ldg(x_s + u64(sr) * k_blks + kb + 1u))
                         : 127u;
            a_s[r] = s0 | (s1 << 8u);
        }
    } else {
        u32 r = tid >> 1u, sub = tid & 1u, sr = src_rows[r];
        bool r_ok = (sr != 0xFFFFFFFFu);
        const u8* base = r_ok ? (x_q + u64(sr) * k + u64(kb << 5u)) : x_q;
        matmul::cp16(&a_q[r][mx4_swiz16(r, sub)], base + (sub << 4u), r_ok);
        matmul::cp16(&a_q[r][mx4_swiz16(r, 2u | sub)], base + 32u + (sub << 4u), r_ok && (nb > 1u));
        if (sub == 0u) {
            u32 s0 = r_ok ? u32(__ldg(x_s + u64(sr) * k_blks + kb)) : 127u;
            u32 s1 = (r_ok && nb > 1u) ? u32(__ldg(x_s + u64(sr) * k_blks + kb + 1u)) : 127u;
            a_s[r] = s0 | (s1 << 8u);
        }
    }
}

static __device__ __forceinline__ void mx4_cp_chunk(
    const u8* w0, const u8* w1, u64 rb, bool fused, u32 wr, u32 c, u64 bo, u32 slab_bytes,
    bool last_slab, u32 dst[DS41_MX4_TILE][DS41_MX4_ROW_U32]) {
    const u8* bp = ((fused && wr >= 64u) ? (w1 + u64(wr - 64u) * rb) : (w0 + u64(wr) * rb)) + bo;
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

template <u32 MI, bool FUSED, u32 BM>
static __device__ __forceinline__ void mx4_tc_k64(
    const u32 a_q[BM][16], const u32 a_s[BM],
    const u32 w_raw[DS41_MX4_TILE][DS41_MX4_ROW_U32],
    u32 nb, u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane,
    bool mi1_active, float acc[MI][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 a_frag[MI][4], sa[MI], sb_off = sb * DS41_MX4_BLK_B;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) {
            u32 m_base = (wm * MI + mi) << 4u, r0 = m_base + a_ld_r;
            mma::ldmatrix_x4(a_frag[mi], &a_q[r0][mx4_swiz16(r0, (sb << 1u) | half_c)]);
            u32 sp = a_s[m_base + sa_off];
            sa[mi] = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
        }
#pragma unroll
        for (u32 ni = 0u; ni < 8u; ni++) {
            u32 c0 = FUSED ? (((ni >> 2u) << 6u) + (wn << 5u) + ((ni & 3u) << 3u)) : ((wn << 6u) + (ni << 3u));
            u32 wr = c0 + g, hi_w = (FUSED && wr >= 64u) ? 1u : 0u;
            u32 rem_w = (((hi_w ? (rem_pack >> 8u) : rem_pack) & 15u)
                         + (wr - (hi_w << 6u)) * (rem_pack >> 16u) + kt_slab) & 15u;
            u32 bo = rem_w + sb_off;
            u32 sb_w = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh) : w_raw[wr][w0 + 2u];
            u32 b[2] = {mma::e2m1x4_b8(r0), mma::e2m1x4_b8(r1)};
#pragma unroll
            for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) {
                mma::mma_mx8_mx4(acc[mi][ni], a_frag[mi], b, sa[mi], sb_w);
            }
        }
    }
}

template <bool OUT_F32>
static __device__ __forceinline__ void mx4_store2(void* out_ptr, u64 off, float v0, float v1) {
    if constexpr (OUT_F32) *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + off) = make_float2(v0, v1);
    else *reinterpret_cast<u32*>(static_cast<u16*>(out_ptr) + off) = mma::f32x2_to_bf16x2(v0, v1);
}

static __device__ __forceinline__ float mx4_ld_g(const void* gates, u32 idx, u32 g_bf16) {
    if (g_bf16 != 0u) return __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + idx)) << 16u);
    return __ldg(static_cast<const float*>(gates) + idx);
}

template <bool OUT_F32, bool FUSED, u32 BM, bool DMIX = false>
static __device__ __forceinline__ void mx4_grouped_body(
    const u8* x_q, const u8* x_s, const u8* w0, const u8* w1, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off, u32 repeat,
    float swiglu_lim, mx4_smem<BM>& sm, const void* gates = nullptr, u32 g_bf16 = 0u,
    u32 top_k = 1u) {
    if (repeat == 0u) {
        u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
        u64 total_v4 = (u64(k) * n) >> (OUT_F32 ? 2u : 3u);
        if (idx < total_v4) reinterpret_cast<uint4*>(out_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    constexpr u32 MI = BM >> 6;
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 n_tile, m_tile;
    if constexpr (DMIX) {
        u32 gn = (total_m <= 512u) ? 8u : (OUT_F32 ? 2u : 4u);
        u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
        u32 gn_size = min(n_tiles - ng * gn, gn);
        m_tile = rem / gn_size;
        n_tile = ng * gn + (rem - m_tile * gn_size);
    } else {
        u32 gm = DS41_MX4_GM;
        u32 mg = linear / (gm * n_tiles), rem = linear - mg * (gm * n_tiles);
        u32 gm_size = min(total_m - mg * gm, gm);
        n_tile = rem / gm_size;
        m_tile = mg * gm + (rem - n_tile * gm_size);
    }
    u32 e = tile_meta[1u + 2u * m_tile], m0 = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start;
    u32 n0 = FUSED ? (n_tile << 6) : (n_tile << 7);
    bool has_hi = FUSED || (n0 + 64u < n);
    u64 rb = u64(k >> 5) * u64(DS41_MX4_BLK_B), w_shift = (u64(e) * stride + w_off + n0) * rb;
    const u8* wb0 = w0 + w_shift;
    const u8* wb1 = FUSED ? (w1 + w_shift) : nullptr;
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    if (threadIdx.x < BM) {
        u32 t = m0 + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) { u32 p = perm[start + t]; r = shift < 32u ? (p >> shift) : (p / repeat); }
        sm.rows[threadIdx.x] = r;
    }
    prim::block_sync();
    float acc[MI][8][4] = {};
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, wm = warp >> 1, wn = warp & 1u;
    u32 warp_m0 = m0 + ((wm * MI) << 4);
    bool warp_active = warp_m0 < n_tok && (has_hi || wn == 0u);
    bool mi1_active = (MI == 2u) && ((warp_m0 + 16u) < n_tok);
    u32 wr0 = threadIdx.x >> 2u, c0 = threadIdx.x & 3u;
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | ((FUSED ? static_cast<u32>(reinterpret_cast<u64>(wb1) & 15ull) : 0u) << 8)
        | (static_cast<u32>(rb & 15ull) << 16);
    u32 k_blks = k >> 5, stage = 0u;
    auto load_slab = [&](u32 kb, u32 st) {
        u32 rem_b = k_blks - kb, nb = min(DS41_MX4_SLAB, rem_b), sb_b = nb * DS41_MX4_BLK_B;
        bool last = rem_b <= DS41_MX4_SLAB;
        u64 bo = u64(kb) * u64(DS41_MX4_BLK_B);
        mx4_cp_chunk(wb0, wb1, rb, FUSED, wr0, c0, bo, sb_b, last, sm.w_raw[st]);
        if (has_hi) mx4_cp_chunk(wb0, wb1, rb, FUSED, wr0 + 64u, c0, bo, sb_b, last, sm.w_raw[st]);
        mx4_load_x_q<BM>(x_q, x_s, sm.rows, kb, nb, k, k_blks, sm.a_q[st], sm.a_s[st]);
        matmul::cp_commit();
    };
    load_slab(0u, 0u);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 kb = 0u; kb < k_blks; kb += DS41_MX4_SLAB) {
        u32 next = stage ^ 1u, nb = min(DS41_MX4_SLAB, k_blks - kb);
        bool has_next = (kb + DS41_MX4_SLAB < k_blks);
        if (has_next) load_slab(kb + DS41_MX4_SLAB, next);
        if (warp_active) {
            mx4_tc_k64<MI, FUSED, BM>(
                sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage],
                nb, kb & 15u, rem_pack, wm, wn, lane, mi1_active, acc);
        }
        if (has_next) {
            matmul::cp_wait0();
            prim::block_sync();
        }
        stage = next;
    }
    u32 g = lane >> 2, t4 = lane & 3u;
    if constexpr (DMIX) {
        prim::block_sync();
#pragma unroll 1
        for (u32 mi = 0u; mi < MI; mi++) {
#pragma unroll 1
            for (u32 half = 0u; half < 2u; half++) {
                u32 wm_lo = half * 2u;
                if (warp_active && (wm == wm_lo || wm == wm_lo + 1u)) {
                    u32 lr0 = ((wm - wm_lo) << 4u) + g, lr1 = lr0 + 8u;
                    u32 t_r0 = m0 + ((wm * MI + mi) << 4u) + g, t_r1 = t_r0 + 8u;
                    bool ok0 = t_r0 < n_tok, ok1 = t_r1 < n_tok;
                    float g0 = ok0 ? mx4_ld_g(gates, perm[start + t_r0], g_bf16) : 0.0f;
                    float g1 = ok1 ? mx4_ld_g(gates, perm[start + t_r1], g_bf16) : 0.0f;
#pragma unroll
                    for (u32 ni = 0u; ni < 8u; ni++) {
                        u32 c = (wn << 6u) + (ni << 3u) + (t4 << 1u);
                        if (ok0) {
                            *reinterpret_cast<float2*>(&sm.ep[lr0][c]) =
                                make_float2(acc[mi][ni][0] * g0, acc[mi][ni][1] * g0);
                        }
                        if (ok1) {
                            *reinterpret_cast<float2*>(&sm.ep[lr1][c]) =
                                make_float2(acc[mi][ni][2] * g1, acc[mi][ni][3] * g1);
                        }
                    }
                }
                prim::block_sync();
#pragma unroll
                for (u32 rr = warp; rr < 32u; rr += 8u) {
                    u32 t_r = m0 + (((wm_lo + (rr >> 4u)) * MI + mi) << 4u) + (rr & 15u);
                    if (t_r < n_tok) {
                        u32 row = perm[start + t_r] / top_k;
                        u64 rbase = u64(row) * u64(n) + u64(n0);
                        if constexpr (OUT_F32) {
#pragma unroll
                            for (u32 j = 0u; j < 4u; j++) {
                                u32 col = (j << 5u) + lane;
                                if (n0 + col < n) {
                                    float* p = static_cast<float*>(out_ptr) + rbase + col;
                                    asm volatile("red.global.add.f32 [%0], %1;"
                                                 :: "l"(p), "f"(sm.ep[rr][col]) : "memory");
                                }
                            }
                        } else {
                            u32 c0 = lane << 1u;
                            if (n0 + c0 < n) {
                                float2 v = *reinterpret_cast<const float2*>(&sm.ep[rr][c0]);
                                u32 pk = mma::f32x2_to_bf16x2(v.x, v.y);
                                u16* p = static_cast<u16*>(out_ptr) + rbase + c0;
                                asm volatile("red.global.add.noftz.bf16x2 [%0], %1;"
                                             :: "l"(p), "r"(pk) : "memory");
                            }
                            u32 c1 = 64u + (lane << 1u);
                            if (has_hi && n0 + c1 < n) {
                                float2 v = *reinterpret_cast<const float2*>(&sm.ep[rr][c1]);
                                u32 pk = mma::f32x2_to_bf16x2(v.x, v.y);
                                u16* p = static_cast<u16*>(out_ptr) + rbase + c1;
                                asm volatile("red.global.add.noftz.bf16x2 [%0], %1;"
                                             :: "l"(p), "r"(pk) : "memory");
                            }
                        }
                    }
                }
                prim::block_sync();
            }
        }
        return;
    }
    if (!warp_active) return;
    auto emit_pair = [&](u32 pick, u32 col, float a0, float a1, float b0, float b1) {
        if constexpr (FUSED) {
            if (swiglu_lim > 0.0f) {
                a0 = fminf(a0, swiglu_lim); a1 = fminf(a1, swiglu_lim);
                b0 = fmaxf(fminf(b0, swiglu_lim), -swiglu_lim);
                b1 = fmaxf(fminf(b1, swiglu_lim), -swiglu_lim);
            }
            mx4_store2<OUT_F32>(out_ptr, u64(pick) * n + col, mx4_silu(a0) * b0, mx4_silu(a1) * b1);
        } else {
            mx4_store2<OUT_F32>(out_ptr, u64(pick) * n + col, a0, a1);
        }
    };
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        u32 t_r0 = m0 + ((wm * MI + mi) << 4) + g, t_r1 = t_r0 + 8u;
        bool ok0 = t_r0 < n_tok, ok1 = t_r1 < n_tok;
        u32 pick0 = ok0 ? perm[start + t_r0] : 0u, pick1 = ok1 ? perm[start + t_r1] : 0u;
        constexpr u32 N_OUT = FUSED ? 4u : 8u;
#pragma unroll
        for (u32 ni = 0u; ni < N_OUT; ni++) {
            u32 col = n0 + (wn << (FUSED ? 5u : 6u)) + (ni << 3) + (t4 << 1);
            u32 ui = FUSED ? (ni + 4u) : ni;
            if (ok0) emit_pair(pick0, col, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ui][0], acc[mi][ui][1]);
            if (ok1) emit_pair(pick1, col, acc[mi][ni][2], acc[mi][ni][3], acc[mi][ui][2], acc[mi][ui][3]);
        }
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, 4) void ds41_mx4_quant_bf16(
    const void* x, u32* out, u32 x_rows, u32 k) {
    mx4_quant_body<false>(x, out, x_rows, k);
}
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, 4) void ds41_mx4_quant_f32(
    const void* x, u32* out, u32 x_rows, u32 k) {
    mx4_quant_body<true>(x, out, x_rows, k);
}
#define DS41_MX4_GEMM_DEF(NAME, OF, BM)                                                            \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* w, const u32* o, const u32* p, const u32* tm,        \
        void* out, u32 n, u32 k, u32 s, u32 wo, u32 r) {                                           \
        __shared__ mx4_smem<BM> sm;                                                                \
        mx4_grouped_body<OF, false, BM>(xq, xs, w, nullptr, o, p, tm, out, n, k, s, wo, r, 0.0f,   \
                                        sm);                                                       \
    }
#define DS41_MX4_GU_DEF(NAME, OF, BM)                                                              \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* wg, const u8* wu, const u32* o, const u32* p,        \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 r, float lim) {                         \
        __shared__ mx4_smem<BM> sm;                                                                \
        mx4_grouped_body<OF, true, BM>(xq, xs, wg, wu, o, p, tm, out, n, k, s, 0u, r, lim, sm);    \
    }
#define DS41_MX4_DMIX_DEF(NAME, OF, BM)                                                            \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* w, const void* gates, const u32* o, const u32* p,    \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 wo, u32 r, u32 gb, u32 tk) {            \
        __shared__ mx4_smem<BM> sm;                                                                \
        mx4_grouped_body<OF, false, BM, true>(xq, xs, w, nullptr, o, p, tm, out, n, k, s, wo, r,   \
                                              0.0f, sm, gates, gb, tk);                            \
    }
#else
extern "C" __global__ void ds41_mx4_quant_bf16(const void*, u32*, u32, u32) {}
extern "C" __global__ void ds41_mx4_quant_f32(const void*, u32*, u32, u32) {}
#define DS41_MX4_GEMM_DEF(NAME, OF, BM)                                                            \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const u32*, const u32*,       \
                                    const u32*, void*, u32, u32, u32, u32, u32) {}
#define DS41_MX4_GU_DEF(NAME, OF, BM)                                                              \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const u8*, const u32*,        \
                                    const u32*, const u32*, void*, u32, u32, u32, u32, float) {}
#define DS41_MX4_DMIX_DEF(NAME, OF, BM)                                                            \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const void*, const u32*,      \
                                    const u32*, const u32*, void*, u32, u32, u32, u32, u32, u32,   \
                                    u32) {}
#endif

DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bf16, false, DS41_MX4_TILE)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_f32, true, DS41_MX4_TILE)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bm64_bf16, false, 64u)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bm64_f32, true, 64u)
DS41_MX4_GU_DEF(ds41_mx4_gu_bf16, false, DS41_MX4_TILE)
DS41_MX4_GU_DEF(ds41_mx4_gu_f32, true, DS41_MX4_TILE)
DS41_MX4_GU_DEF(ds41_mx4_gu_bm64_bf16, false, 64u)
DS41_MX4_GU_DEF(ds41_mx4_gu_bm64_f32, true, 64u)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bf16, false, DS41_MX4_TILE)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_f32, true, DS41_MX4_TILE)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bm64_bf16, false, 64u)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bm64_f32, true, 64u)

#endif
