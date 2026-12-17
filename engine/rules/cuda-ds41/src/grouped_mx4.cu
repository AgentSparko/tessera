// Blackwell MXFP4 grouped MoE Tensor-Core GEMM with clamped SwiGLU.
#include <tessera/1/matmul>
#include <tessera/1/core>
#include "grouped_mx4_res.cuh"

#if defined(TESSERA_CUDA)

constexpr u32 DS41_MX4_HIST_BLK = 2u;
constexpr u32 DS41_MX4_PREFIX_BLK = 1u;
constexpr u32 DS41_MX4_SCAT_THREADS = 32u;
constexpr u32 DS41_MX4_SCAT_BLK = 4u;
constexpr u32 DS41_MX4_QUANT_BLK = 4u;
constexpr u32 DS41_MX4_MAX_EXP = 1024u;
constexpr u32 DS41_MX4_TILE = 128u;
constexpr u32 DS41_MX4_ROW_U32 = 20u;
constexpr u32 DS41_MX4_BN256 = 256u;
constexpr u32 DS41_MX4_ROW_U32_256 = 16u;
#ifndef DS41_MX4_DMIX_EVICT
#define DS41_MX4_DMIX_EVICT 0u
#endif

// Pass 1: per-block expert histogram without global atomics.
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_HIST_BLK) void ds41_mx4_sort_hist(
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
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_PREFIX_BLK) void ds41_mx4_sort_prefix(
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
extern "C" __global__ __launch_bounds__(DS41_MX4_SCAT_THREADS, DS41_MX4_SCAT_BLK) void ds41_mx4_sort_scatter(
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
    Mx4Epi epi;
};

struct alignas(16) mx4_smem_256 {
    union {
        struct {
            u32 a_q[2][64][16];
            u32 w_raw[2][DS41_MX4_BN256][DS41_MX4_ROW_U32_256];
        };
        float ep[32][264];
    };
    u32 a_s[2][64];
    u32 rows[64];
    Mx4Epi epi;
};

static __device__ __forceinline__ void mx4_red_bf16_8(u16* p, const float* src) {
    float4 v0 = *reinterpret_cast<const float4*>(src), v1 = *reinterpret_cast<const float4*>(src + 4u);
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};" :: "l"(p),
                 "r"(mma::f32x2_to_bf16x2(v0.x, v0.y)), "r"(mma::f32x2_to_bf16x2(v0.z, v0.w)),
                 "r"(mma::f32x2_to_bf16x2(v1.x, v1.y)), "r"(mma::f32x2_to_bf16x2(v1.z, v1.w)) : "memory");
}

template <bool OUT_F32, u32 BN, u32 MI, u32 PITCH>
static __device__ __forceinline__ void mx4_dmix_red(
    const float (&ep)[32][PITCH], void* e_out, const u32* e_perm, u32 e_start, u32 e_ntok,
    u32 e_m0, u32 e_n0, u32 e_n, u32 e_topk, u32 e_warp, u32 e_lane, u32 mi) {
    bool v4_ok = !OUT_F32 && (e_n & 7u) == 0u && e_n0 + BN <= e_n && (reinterpret_cast<u64>(e_out) & 15ull) == 0ull;
    if constexpr (!OUT_F32 && BN == 128u) {
        if (v4_ok) {
            u32 half = e_lane >> 4u, c8 = (e_lane & 15u) << 3u;
#pragma unroll
            for (u32 r0 = e_warp << 1u; r0 < 32u; r0 += 16u) {
                u32 rr = r0 + half, t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
                if (t_r < e_ntok) {
                    u64 rb = u64(e_perm[e_start + t_r] / e_topk) * e_n + e_n0 + c8;
                    mx4_red_bf16_8(static_cast<u16*>(e_out) + rb, &ep[rr][c8]);
                }
            }
            return;
        }
    }
#pragma unroll
    for (u32 rr = e_warp; rr < 32u; rr += 8u) {
        u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
        if (t_r >= e_ntok) continue;
        u64 rb = u64(e_perm[e_start + t_r] / e_topk) * u64(e_n) + u64(e_n0);
        if constexpr (OUT_F32) {
#pragma unroll
            for (u32 h = 0u; h < (BN >> 7u); h++) {
                u32 c4 = (h << 7u) + (e_lane << 2u);
                if (e_n0 + c4 < e_n) {
                    float4 v = *reinterpret_cast<const float4*>(&ep[rr][c4]);
                    asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                                 :: "l"(static_cast<float*>(e_out) + rb + c4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                }
            }
        } else if (v4_ok) {
            u32 c8 = e_lane << 3u;
            mx4_red_bf16_8(static_cast<u16*>(e_out) + rb + c8, &ep[rr][c8]);
        } else {
#pragma unroll
            for (u32 h = 0u; h < (BN >> 6u); h++) {
                u32 c2 = (h << 6u) + (e_lane << 1u);
                if (e_n0 + c2 < e_n) {
                    float2 v = *reinterpret_cast<const float2*>(&ep[rr][c2]);
                    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;"
                                 :: "l"(static_cast<u16*>(e_out) + rb + c2), "r"(mma::f32x2_to_bf16x2(v.x, v.y)) : "memory");
                }
            }
        }
    }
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
    u32 uam = max(max(mx4_u4(v0), mx4_u4(v1)), max(mx4_u4(v2), mx4_u4(v3)));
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

static __device__ __forceinline__ u64 mx4_evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint4 mx4_ld_evict4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

template <u32 BM>
static __device__ __forceinline__ void mx4_load_x_q(
    const u8* x_q, const u32 src_rows[BM], u32 kb, u32 nb, u32 k, u32 a_q[BM][16]) {
    u32 tid = threadIdx.x;
    if constexpr (BM == 64u) {
        u32 r = tid >> 2u, c16 = tid & 3u, sr = src_rows[r];
        bool ok = (sr != 0xFFFFFFFFu) && (c16 < (nb << 1u));
        const u8* src = ok ? (x_q + u64(sr) * k + u64((kb << 5u) + (c16 << 4u))) : x_q;
        matmul::cp16(&a_q[r][mx4_swiz16(r, c16)], src, ok);
    } else {
        u32 r = tid >> 1u, sub = tid & 1u, sr = src_rows[r];
        bool r_ok = (sr != 0xFFFFFFFFu);
        const u8* base = r_ok ? (x_q + u64(sr) * k + u64(kb << 5u)) : x_q;
        matmul::cp16(&a_q[r][mx4_swiz16(r, sub)], base + (sub << 4u), r_ok);
        matmul::cp16(&a_q[r][mx4_swiz16(r, 2u | sub)], base + 32u + (sub << 4u), r_ok && (nb > 1u));
    }
}

template <u32 BM>
static __device__ __forceinline__ void mx4_ev_x_ld(
    const u8* x_q, const u32 src_rows[BM], u32 kb, u32 nb, u32 k, u64 pol, uint4& x0, uint4& x1) {
    u32 tid = threadIdx.x;
    if constexpr (BM == 64u) {
        u32 r = tid >> 2u, c16 = tid & 3u, sr = src_rows[r];
        bool ok = (sr != 0xFFFFFFFFu) && (c16 < (nb << 1u));
        x0 = ok ? mx4_ld_evict4(x_q + u64(sr) * k + u64((kb << 5u) + (c16 << 4u)), pol)
                : make_uint4(0u, 0u, 0u, 0u);
    } else {
        u32 r = tid >> 1u, sub = tid & 1u, sr = src_rows[r];
        bool r_ok = (sr != 0xFFFFFFFFu);
        const u8* base = r_ok ? (x_q + u64(sr) * k + u64(kb << 5u)) : x_q;
        x0 = r_ok ? mx4_ld_evict4(base + (sub << 4u), pol) : make_uint4(0u, 0u, 0u, 0u);
        x1 = (r_ok && nb > 1u) ? mx4_ld_evict4(base + 32u + (sub << 4u), pol) : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 BM>
static __device__ __forceinline__ void mx4_ev_x_st(u32 a_q[BM][16], uint4 x0, uint4 x1) {
    u32 tid = threadIdx.x;
    if constexpr (BM == 64u) {
        u32 r = tid >> 2u, c16 = tid & 3u;
        *reinterpret_cast<uint4*>(&a_q[r][mx4_swiz16(r, c16)]) = x0;
    } else {
        u32 r = tid >> 1u, sub = tid & 1u;
        *reinterpret_cast<uint4*>(&a_q[r][mx4_swiz16(r, sub)]) = x0;
        *reinterpret_cast<uint4*>(&a_q[r][mx4_swiz16(r, 2u | sub)]) = x1;
    }
}

static __device__ __forceinline__ bool mx4_ev_w_ld(
    const u8* bp, u32 c, u32 slab_bytes, bool last_slab, u64 pol, uint4& v) {
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    u32 tot = rem + slab_bytes, n_ch = (tot + 15u) >> 4u;
    if (c >= n_ch) return false;
    const u8* src = (bp - rem) + (c << 4u);
    if (last_slab && c + 1u == n_ch) {
        u32 nb = tot - (c << 4u), v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
#pragma unroll 1
        for (u32 i = 0u; i < nb; i++) {
            u32 s = u32(__ldg(src + i)) << ((i & 3u) << 3u), wi = i >> 2u;
            if (wi == 0u) v0 |= s;
            else if (wi == 1u) v1 |= s;
            else if (wi == 2u) v2 |= s;
            else v3 |= s;
        }
        v = make_uint4(v0, v1, v2, v3);
    } else {
        v = mx4_ld_evict4(src, pol);
    }
    return true;
}

static __device__ __forceinline__ void mx4_tc_k64_256(
    const u32 a_q[64][16], const u32 a_s[64],
    const u32 w_raw[DS41_MX4_BN256][DS41_MX4_ROW_U32_256],
    u32 nb, u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane,
    u32 m_mask, float acc[2][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 sb_off = sb * DS41_MX4_BLK_B;
        u32 a_frag[2][4], sa[2];
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 m_base = ((wm << 1u) + mi) << 4u, r0 = m_base + a_ld_r;
                mma::ldmatrix_x4(a_frag[mi], &a_q[r0][mx4_swiz16(r0, (sb << 1u) | half_c)]);
                u32 sp = a_s[m_base + sa_off];
                sa[mi] = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
            }
        }
#pragma unroll
        for (u32 ni = 0u; ni < 8u; ni++) {
            u32 wr = (wn << 6u) + (ni << 3u) + g;
            u32 rem_w = ((rem_pack & 15u) + wr * (rem_pack >> 16u) + kt_slab) & 15u;
            u32 bo = rem_w + sb_off;
            u32 sb_w = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh)
                        : w_raw[wr][w0 + 2u];
            u32 b_w[2] = {mma::e2m1x4_b8(r0), mma::e2m1x4_b8(r1)};
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                if ((m_mask >> mi) & 1u) {
                    mma::mma_mx8_mx4(acc[mi][ni], a_frag[mi], b_w, sa[mi], sb_w);
                }
            }
        }
    }
}
template <u32 MI, bool FUSED, u32 BM>
static __device__ __forceinline__ void mx4_tc_k64(
    const u32 a_q[BM][16], const u32 a_s[BM],
    const u32 w_raw[DS41_MX4_TILE][DS41_MX4_ROW_U32],
    u32 nb, u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane,
    u32 m_mask, float acc[MI][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 sb_off = sb * DS41_MX4_BLK_B;
        u32 b_w[4][2], sb_w[4];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 c0 = FUSED ? (((ni >> 1u) << 6u) + (wn << 4u) + ((ni & 1u) << 3u))
                           : ((wn << 5u) + (ni << 3u));
            u32 wr = c0 + g, hi_w = (FUSED && wr >= 64u) ? 1u : 0u;
            u32 rem_w = (((hi_w ? (rem_pack >> 8u) : rem_pack) & 15u)
                         + (wr - (hi_w << 6u)) * (rem_pack >> 16u) + kt_slab) & 15u;
            u32 bo = rem_w + sb_off;
            sb_w[ni] = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh) : w_raw[wr][w0 + 2u];
            b_w[ni][0] = mma::e2m1x4_b8(r0);
            b_w[ni][1] = mma::e2m1x4_b8(r1);
        }
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) if ((m_mask >> mi) & 1u) {
            u32 m_base = (wm * MI + mi) << 4u, r0 = m_base + a_ld_r;
            u32 a_frag[4];
            mma::ldmatrix_x4(a_frag, &a_q[r0][mx4_swiz16(r0, (sb << 1u) | half_c)]);
            u32 sp = a_s[m_base + sa_off];
            u32 sa = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                mma::mma_mx8_mx4(acc[mi][ni], a_frag, b_w[ni], sa, sb_w[ni]);
            }
        }
    }
}

template <bool OUT_F32>
static __device__ __forceinline__ void mx4_store2(void* out_ptr, u64 off, float v0, float v1) {
    if constexpr (OUT_F32) *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + off) = make_float2(v0, v1);
    else *reinterpret_cast<u32*>(static_cast<u16*>(out_ptr) + off) = mma::f32x2_to_bf16x2(v0, v1);
}

template <bool OUT_F32, bool FUSED, u32 BM, bool DMIX = false, bool GU_Q = false, bool SORTED_X = false>
static __device__ __forceinline__ void mx4_grouped_body(
    const u8* x_q, const u8* x_s, const u8* w0, const u8* w1, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off, u32 repeat,
    float swiglu_lim, mx4_smem<BM>& sm, const void* gates = nullptr, u32 g_bf16 = 0u,
    u32 top_k = 1u, void* out_s_ptr = nullptr, const void* bias = nullptr, u32 bias_mode = 0u) {
    if (repeat == 0u) {
        mx4_init_out<OUT_F32>(out_ptr, bias, bias_mode, k, n);
        return;
    }
    constexpr u32 MI = BM >> 5;
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 n_tile, m_tile;
    if constexpr (DMIX) {
        u32 gn = (DS41_MX4_DMIX_GN > 0u)
            ? u32(DS41_MX4_DMIX_GN)
            : ((total_m <= 512u) ? (OUT_F32 ? 2u : 4u) : (OUT_F32 ? 1u : 2u));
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
    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, out_s_ptr, gates, perm, start, n_tok, m0, n0, n, top_k, g_bf16,
                  swiglu_lim};
    }
    if (threadIdx.x < BM) {
        u32 t = m0 + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            if constexpr (SORTED_X) {
                r = start + t;
            } else {
                u32 p = perm[start + t];
                r = shift < 32u ? (p >> shift) : (p / repeat);
            }
        }
        sm.rows[threadIdx.x] = r;
    }
    prim::block_sync();
    float acc[MI][4][4] = {};
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, wm = warp >> 2, wn = warp & 3u;
    u32 warp_m0 = m0 + ((wm * MI) << 4);
    u32 m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (warp_m0 + (mi << 4u) < n_tok) m_mask |= (1u << mi);
    }
    bool warp_active = (m_mask != 0u) && (has_hi || wn < 2u);
    u32 wr0 = threadIdx.x >> 2u, c0 = threadIdx.x & 3u;
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | ((FUSED ? static_cast<u32>(reinterpret_cast<u64>(wb1) & 15ull) : 0u) << 8)
        | (static_cast<u32>(rb & 15ull) << 16);
    constexpr bool EV_X = DMIX && (DS41_MX4_DMIX_EVICT >= 1u);
    constexpr bool EV_W = DMIX && (DS41_MX4_DMIX_EVICT >= 2u);
    u64 ev_pol = (EV_X || EV_W) ? mx4_evict_pol() : 0ull;
    u32 k_blks = k >> 5, stage = 0u;
    uint4 rx0, rx1, rw0, rw1;
    bool fw0 = false, fw1 = false;
    auto load_slab = [&](u32 kb, u32 st) -> u32 {
        u32 rem_b = k_blks - kb, nb = min(DS41_MX4_SLAB, rem_b), sb_b = nb * DS41_MX4_BLK_B;
        bool last = rem_b <= DS41_MX4_SLAB;
        u64 bo = u64(kb) * u64(DS41_MX4_BLK_B);
        if constexpr (EV_W) {
            fw0 = mx4_ev_w_ld(wb0 + u64(wr0) * rb + bo, c0, sb_b, last, ev_pol, rw0);
            fw1 = has_hi && mx4_ev_w_ld(wb0 + u64(wr0 + 64u) * rb + bo, c0, sb_b, last, ev_pol, rw1);
        } else {
            mx4_cp_row(wb0 + u64(wr0) * rb + bo, c0, sb_b, last, sm.w_raw[st][wr0]);
            if (has_hi) {
                const u8* bp1 = (FUSED ? (wb1 + u64(wr0) * rb) : (wb0 + u64(wr0 + 64u) * rb)) + bo;
                mx4_cp_row(bp1, c0, sb_b, last, sm.w_raw[st][wr0 + 64u]);
            }
        }
        if constexpr (EV_X) mx4_ev_x_ld<BM>(x_q, sm.rows, kb, nb, k, ev_pol, rx0, rx1);
        else mx4_load_x_q<BM>(x_q, sm.rows, kb, nb, k, sm.a_q[st]);
        if constexpr (!EV_X || !EV_W) matmul::cp_commit();
        return mx4_fetch_x_s<BM>(x_s, sm.rows, kb, nb, k_blks);
    };
    auto commit_slab = [&](u32 st, u32 sx) {
        if constexpr (EV_W) {
            if (fw0) *reinterpret_cast<uint4*>(&sm.w_raw[st][wr0][c0 << 2u]) = rw0;
            if (fw1) *reinterpret_cast<uint4*>(&sm.w_raw[st][wr0 + 64u][c0 << 2u]) = rw1;
        }
        if constexpr (EV_X) mx4_ev_x_st<BM>(sm.a_q[st], rx0, rx1);
        if (threadIdx.x < BM) sm.a_s[st][threadIdx.x] = sx;
        if constexpr (!EV_X || !EV_W) matmul::cp_wait0();
        prim::block_sync();
    };
    u32 sx0 = load_slab(0u, 0u);
    commit_slab(0u, sx0);
    for (u32 kb = 0u; kb < k_blks; kb += DS41_MX4_SLAB) {
        u32 next = stage ^ 1u, nb = min(DS41_MX4_SLAB, k_blks - kb);
        bool has_next = (kb + DS41_MX4_SLAB < k_blks);
        u32 sx_next = has_next ? load_slab(kb + DS41_MX4_SLAB, next) : 0u;
        if (warp_active) {
            mx4_tc_k64<MI, FUSED, BM>(
                sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage],
                nb, kb & 15u, rem_pack, wm, wn, lane, m_mask, acc);
        }
        if (has_next) commit_slab(next, sx_next);
        stage = next;
    }
    const volatile Mx4Epi* ep = &sm.epi;
    void* e_out = ep->out_ptr;
    void* e_out_s = ep->out_s_ptr;
    const void* e_gates = ep->gates;
    const u32* e_perm = ep->perm;
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    u32 e_topk = ep->top_k, e_gbf16 = ep->g_bf16;
    float e_lim = ep->swiglu_lim;
    u32 e_tid = threadIdx.x, e_warp = e_tid >> 5u, e_lane = e_tid & 31u;
    u32 e_wm = e_warp >> 2u, e_wn = e_warp & 3u, g = e_lane >> 2u, t4 = e_lane & 3u;
    if constexpr (DMIX) {
        prim::block_sync();
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if (warp_active && ((m_mask >> mi) & 1u)) {
                u32 lr0 = (e_wm << 4u) + g, lr1 = lr0 + 8u;
                u32 t_r0 = e_m0 + ((e_wm * MI + mi) << 4u) + g, t_r1 = t_r0 + 8u;
                bool ok0 = t_r0 < e_ntok, ok1 = t_r1 < e_ntok;
                float g0 = ok0 ? mx4_ld_g(e_gates, e_perm[e_start + t_r0], e_gbf16) : 0.0f;
                float g1 = ok1 ? mx4_ld_g(e_gates, e_perm[e_start + t_r1], e_gbf16) : 0.0f;
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    u32 c = (e_wn << 5u) + (ni << 3u) + (t4 << 1u);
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
            mx4_dmix_red<OUT_F32, 128u, MI>(sm.ep, e_out, e_perm, e_start, e_ntok, e_m0, e_n0,
                                            e_n, e_topk, e_warp, e_lane, mi);
            prim::block_sync();
        }
        return;
    }
    if constexpr (GU_Q) {
        prim::block_sync();
        u8* oq = static_cast<u8*>(e_out);
        u8* os = static_cast<u8*>(e_out_s);
        u32 n_blks = e_n >> 5u;
        u32 rr = e_tid >> 3u, blk = (e_tid >> 2u) & 1u, sub4 = e_tid & 3u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if (warp_active && ((m_mask >> mi) & 1u)) {
                u32 lr0 = (e_wm << 4u) + g, lr1 = lr0 + 8u;
                u32 t_r0 = e_m0 + ((e_wm * MI + mi) << 4u) + g, t_r1 = t_r0 + 8u;
                bool ok0 = t_r0 < e_ntok, ok1 = t_r1 < e_ntok;
                auto act = [&](float a, float b) -> float {
                    if (e_lim > 0.0f) {
                        a = fminf(a, e_lim);
                        b = fmaxf(fminf(b, e_lim), -e_lim);
                    }
                    return mx4_silu(a) * b;
                };
#pragma unroll
                for (u32 ni = 0u; ni < 2u; ni++) {
                    u32 c = (e_wn << 4u) + (ni << 3u) + (t4 << 1u);
                    if (ok0) {
                        *reinterpret_cast<float2*>(&sm.ep[lr0][c]) = make_float2(
                            act(acc[mi][ni][0], acc[mi][ni + 2u][0]),
                            act(acc[mi][ni][1], acc[mi][ni + 2u][1]));
                    }
                    if (ok1) {
                        *reinterpret_cast<float2*>(&sm.ep[lr1][c]) = make_float2(
                            act(acc[mi][ni][2], acc[mi][ni + 2u][2]),
                            act(acc[mi][ni][3], acc[mi][ni + 2u][3]));
                    }
                }
            }
            prim::block_sync();
            u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
            bool ok = t_r < e_ntok;
            u32 col0 = (blk << 5u) + (sub4 << 3u);
            float4 v0 = ok ? *reinterpret_cast<const float4*>(&sm.ep[rr][col0])
                           : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = ok ? *reinterpret_cast<const float4*>(&sm.ep[rr][col0 + 4u])
                           : make_float4(0.f, 0.f, 0.f, 0.f);
            u32 uam = max(mx4_u4(v0), mx4_u4(v1));
            uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
            uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
            if (ok) {
                float inv = 1.0f;
                u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
                u64 s_row = u64(e_start + t_r);
                *reinterpret_cast<uint2*>(oq + s_row * u64(e_n) + u64(e_n0 + col0)) =
                    make_uint2(mx4_pack4(v0, inv), mx4_pack4(v1, inv));
                if (sub4 == 0u) os[s_row * u64(n_blks) + u64((e_n0 >> 5u) + blk)] = static_cast<u8>(sc);
            }
            prim::block_sync();
        }
        return;
    }
    if (!warp_active) return;
    auto emit_pair = [&](u32 pick, u32 col, float a0, float a1, float b0, float b1) {
        if constexpr (FUSED) {
            if (e_lim > 0.0f) {
                a0 = fminf(a0, e_lim); a1 = fminf(a1, e_lim);
                b0 = fmaxf(fminf(b0, e_lim), -e_lim);
                b1 = fmaxf(fminf(b1, e_lim), -e_lim);
            }
            mx4_store2<OUT_F32>(e_out, u64(pick) * e_n + col, mx4_silu(a0) * b0, mx4_silu(a1) * b1);
        } else {
            mx4_store2<OUT_F32>(e_out, u64(pick) * e_n + col, a0, a1);
        }
    };
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        u32 t_r0 = e_m0 + ((e_wm * MI + mi) << 4) + g, t_r1 = t_r0 + 8u;
        bool ok0 = t_r0 < e_ntok, ok1 = t_r1 < e_ntok;
        u32 pick0 = ok0 ? e_perm[e_start + t_r0] : 0u, pick1 = ok1 ? e_perm[e_start + t_r1] : 0u;
        constexpr u32 N_OUT = FUSED ? 2u : 4u;
#pragma unroll
        for (u32 ni = 0u; ni < N_OUT; ni++) {
            u32 col = e_n0 + (e_wn << (FUSED ? 4u : 5u)) + (ni << 3) + (t4 << 1);
            u32 ui = FUSED ? (ni + 2u) : ni;
            if (ok0) emit_pair(pick0, col, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ui][0], acc[mi][ui][1]);
            if (ok1) emit_pair(pick1, col, acc[mi][ni][2], acc[mi][ni][3], acc[mi][ui][2], acc[mi][ui][3]);
        }
    }
}

template <bool OUT_F32, bool SORTED_X, u32 TILE_M>
static __device__ __forceinline__ void mx4_dmix_bn256_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off,
    u32 repeat, u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode, mx4_smem_256& sm) {
    if (repeat == 0u) {
        mx4_init_out<OUT_F32>(out_ptr, bias, bias_mode, k, n);
        return;
    }
    constexpr u32 M_SPLIT = TILE_M >> 6u;
    u32 total_m = tile_meta[0] * M_SPLIT;
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN)
                                     : ((total_m <= 512u) ? (OUT_F32 ? 1u : 2u) : 1u);
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_tiles - ng * gn, gn);
    u32 m_idx = rem / gn_size;
    u32 n_tile = ng * gn + (rem - m_idx * gn_size);
    u32 raw_m = (M_SPLIT == 2u) ? (m_idx >> 1u) : m_idx;
    u32 sub_m = (M_SPLIT == 2u) ? ((m_idx & 1u) << 6u) : 0u;
    u32 e = tile_meta[1u + 2u * raw_m];
    u32 m0 = tile_meta[2u + 2u * raw_m] + sub_m;
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start;
    if (m0 >= n_tok) return;
    u32 n0 = n_tile << 8u, rb = (k >> 5u) * DS41_MX4_BLK_B;
    const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * u64(rb);
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, nullptr, gates, perm, start, n_tok, m0, n0, n, top_k, g_bf16, 0.0f};
    }
    if (threadIdx.x < 64u) {
        u32 t = m0 + threadIdx.x, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            if constexpr (SORTED_X) {
                r = start + t;
            } else {
                u32 p = perm[start + t];
                r = shift < 32u ? (p >> shift) : (p / repeat);
            }
        }
        sm.rows[threadIdx.x] = r;
    }
    prim::block_sync();
    float acc[2][8][4] = {};
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, wm = warp >> 2u, wn = warp & 3u;
    u32 warp_m0 = m0 + (wm << 5u), m_mask = 0u;
    if (warp_m0 < n_tok) m_mask |= 1u;
    if (warp_m0 + 16u < n_tok) m_mask |= 2u;
    u32 rem_pack = (static_cast<u32>(reinterpret_cast<u64>(wb0)) & 15u) | ((rb & 15u) << 16u);
    constexpr bool EV_X = (DS41_MX4_DMIX_EVICT >= 1u);
    constexpr bool EV_W = (DS41_MX4_DMIX_EVICT >= 2u);
    u64 ev_pol = (EV_X || EV_W) ? mx4_evict_pol() : 0ull;
    u32 k_blks = k >> 5u, stage = 0u;
    uint4 rx0, rx1, rw[4];
    bool fw[4] = {};
    auto load_slab = [&](u32 kb, u32 st) {
        u32 rem_b = k_blks - kb, nb = min(DS41_MX4_SLAB, rem_b), sb_b = nb * DS41_MX4_BLK_B;
        u32 wr0 = threadIdx.x >> 2u, c0 = threadIdx.x & 3u, bo = kb * DS41_MX4_BLK_B;
        bool last = rem_b <= DS41_MX4_SLAB;
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 wr = wr0 + (h << 6u);
            if constexpr (EV_W) fw[h] = mx4_ev_w_ld(wb0 + u64(wr * rb + bo), c0, sb_b, last, ev_pol, rw[h]);
            else mx4_cp_row(wb0 + u64(wr * rb + bo), c0, sb_b, last, sm.w_raw[st][wr]);
        }
        if constexpr (EV_X) mx4_ev_x_ld<64u>(x_q, sm.rows, kb, nb, k, ev_pol, rx0, rx1);
        else mx4_load_x_q<64u>(x_q, sm.rows, kb, nb, k, sm.a_q[st]);
        if constexpr (!EV_X || !EV_W) matmul::cp_commit();
        u32 sx = mx4_fetch_x_s<64u>(x_s, sm.rows, kb, nb, k_blks);
        if (threadIdx.x < 64u) sm.a_s[st][threadIdx.x] = sx;
    };
    auto commit_slab = [&](u32 st) {
        if constexpr (EV_W) {
            u32 wr0 = threadIdx.x >> 2u, c0 = threadIdx.x & 3u;
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                if (fw[h]) *reinterpret_cast<uint4*>(&sm.w_raw[st][wr0 + (h << 6u)][c0 << 2u]) = rw[h];
            }
        }
        if constexpr (EV_X) mx4_ev_x_st<64u>(sm.a_q[st], rx0, rx1);
        if constexpr (!EV_X || !EV_W) matmul::cp_wait0();
        prim::block_sync();
    };
    load_slab(0u, 0u);
    commit_slab(0u);
    for (u32 kb = 0u; kb < k_blks; kb += DS41_MX4_SLAB) {
        u32 nb = min(DS41_MX4_SLAB, k_blks - kb);
        bool has_next = (kb + DS41_MX4_SLAB < k_blks);
        if (has_next) load_slab(kb + DS41_MX4_SLAB, stage ^ 1u);
        if (m_mask != 0u) {
            mx4_tc_k64_256(sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage], nb, kb & 15u, rem_pack,
                           wm, wn, lane, m_mask, acc);
        }
        if (has_next) commit_slab(stage ^ 1u);
        stage ^= 1u;
    }
    const volatile Mx4Epi* ep = &sm.epi;
    void* e_out = ep->out_ptr;
    const void* e_gates = ep->gates;
    const u32* e_perm = ep->perm;
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    u32 e_topk = ep->top_k, e_gbf16 = ep->g_bf16;
    u32 e_tid = threadIdx.x, e_warp = e_tid >> 5u, e_lane = e_tid & 31u;
    u32 e_wm = e_warp >> 2u, e_wn = e_warp & 3u, g = e_lane >> 2u, t4 = e_lane & 3u;
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (e_wm << 4u) + g, lr1 = lr0 + 8u;
            u32 t_r0 = e_m0 + (((e_wm << 1u) + mi) << 4u) + g, t_r1 = t_r0 + 8u;
            bool ok0 = t_r0 < e_ntok, ok1 = t_r1 < e_ntok;
            float g0 = ok0 ? mx4_ld_g(e_gates, e_perm[e_start + t_r0], e_gbf16) : 0.0f;
            float g1 = ok1 ? mx4_ld_g(e_gates, e_perm[e_start + t_r1], e_gbf16) : 0.0f;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ni++) {
                u32 c = (e_wn << 6u) + (ni << 3u) + (t4 << 1u);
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
        mx4_dmix_red<OUT_F32, 256u, 2u>(sm.ep, e_out, e_perm, e_start, e_ntok, e_m0, e_n0,
                                        e_n, e_topk, e_warp, e_lane, mi);
        prim::block_sync();
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_QUANT_BLK) void ds41_mx4_quant_bf16(
    const void* x, u32* out, u32 x_rows, u32 k) {
    mx4_quant_body<false>(x, out, x_rows, k);
}
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_QUANT_BLK) void ds41_mx4_quant_f32(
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
#define DS41_MX4_GUQ_DEF(NAME, BM)                                                                 \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* wg, const u8* wu, const u32* o, const u32* p,        \
        const u32* tm, void* out, void* out_s, u32 n, u32 k, u32 s, u32 r, float lim) {            \
        __shared__ mx4_smem<BM> sm;                                                                \
        mx4_grouped_body<false, true, BM, false, true>(xq, xs, wg, wu, o, p, tm, out, n, k, s, 0u, \
                                                       r, lim, sm, nullptr, 0u, 1u, out_s);        \
    }
#define DS41_MX4_DMIX_DEF(NAME, OF, BM, SQ)                                                        \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* w, const void* gates, const u32* o, const u32* p,    \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 wo, u32 r, u32 gb, u32 tk,              \
        const void* bias, u32 bmode) {                                                             \
        __shared__ mx4_smem<BM> sm;                                                                \
        mx4_grouped_body<OF, false, BM, true, false, SQ>(                                          \
            xq, xs, w, nullptr, o, p, tm, out, n, k, s, wo, r, 0.0f, sm, gates, gb, tk, nullptr,   \
            bias, bmode);                                                                          \
    }
#define DS41_MX4_DM256_DEF(NAME, OF, TM, SQ)                                                       \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* w, const void* gates, const u32* o, const u32* p,    \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 wo, u32 r, u32 gb, u32 tk,              \
        const void* bias, u32 bmode) {                                                             \
        __shared__ mx4_smem_256 sm;                                                                \
        mx4_dmix_bn256_body<OF, SQ, TM>(xq, xs, w, gates, o, p, tm, out, n, k, s, wo, r, gb, tk,   \
                                        bias, bmode, sm);                                          \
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
#define DS41_MX4_GUQ_DEF(NAME, BM)                                                                 \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const u8*, const u32*,        \
                                    const u32*, const u32*, void*, void*, u32, u32, u32, u32,      \
                                    float) {}
#define DS41_MX4_DMIX_DEF(NAME, OF, BM, SQ)                                                        \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const void*, const u32*,      \
                                    const u32*, const u32*, void*, u32, u32, u32, u32, u32, u32,   \
                                    u32, const void*, u32) {}
#define DS41_MX4_DM256_DEF(NAME, OF, TM, SQ)                                                       \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const void*, const u32*,      \
                                    const u32*, const u32*, void*, u32, u32, u32, u32, u32, u32,   \
                                    u32, const void*, u32) {}
#endif

DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bf16, false, DS41_MX4_TILE)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_f32, true, DS41_MX4_TILE)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bm64_bf16, false, 64u)
DS41_MX4_GEMM_DEF(ds41_mx4_gemm_bm64_f32, true, 64u)
DS41_MX4_GU_DEF(ds41_mx4_gu_bf16, false, DS41_MX4_TILE)
DS41_MX4_GU_DEF(ds41_mx4_gu_f32, true, DS41_MX4_TILE)
DS41_MX4_GU_DEF(ds41_mx4_gu_bm64_bf16, false, 64u)
DS41_MX4_GU_DEF(ds41_mx4_gu_bm64_f32, true, 64u)
DS41_MX4_GUQ_DEF(ds41_mx4_gu_q, DS41_MX4_TILE)
DS41_MX4_GUQ_DEF(ds41_mx4_gu_q_bm64, 64u)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bf16, false, DS41_MX4_TILE, false)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_f32, true, DS41_MX4_TILE, false)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bm64_bf16, false, 64u, false)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_bm64_f32, true, 64u, false)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_sq_bf16, false, DS41_MX4_TILE, true)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_sq_f32, true, DS41_MX4_TILE, true)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_sq_bm64_bf16, false, 64u, true)
DS41_MX4_DMIX_DEF(ds41_mx4_dmix_sq_bm64_f32, true, 64u, true)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_bf16, false, DS41_MX4_TILE, false)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_f32, true, DS41_MX4_TILE, false)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_m64_bf16, false, 64u, false)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_m64_f32, true, 64u, false)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_sq_bf16, false, DS41_MX4_TILE, true)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_sq_f32, true, DS41_MX4_TILE, true)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_sqm64_bf16, false, 64u, true)
DS41_MX4_DM256_DEF(ds41_mx4_dm256_sqm64_f32, true, 64u, true)

#endif
