// Shared helpers, resident-weight down_proj, and BM=256 gate+up+SwiGLU MXFP4 kernels.
#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef DS41_MX4_MIN_BLOCKS
#define DS41_MX4_MIN_BLOCKS 2
#endif
#ifndef DS41_MX4_GM
#define DS41_MX4_GM 8u
#endif
constexpr u32 DS41_MX4_THREADS = 256u;
constexpr u32 DS41_MX4_SLAB = 2u;
constexpr u32 DS41_MX4_BLK_B = 17u;
#ifndef DS41_MX4_DMIX_GN
#define DS41_MX4_DMIX_GN 0u
#endif
constexpr u32 DS41_MX4_THREADS_96 = 384u;
constexpr u32 DS41_MX4_MIN_BLK_96 = 1u;
#ifndef DS41_MX4_TILED_X
#define DS41_MX4_TILED_X 0u
#endif
#ifndef DS41_MX4_FLAT_ROW
#define DS41_MX4_FLAT_ROW 0u
#endif

static __device__ __forceinline__ float mx4_silu(float v) {
    return v / (1.0f + expf(-v));
}

static __device__ __forceinline__ float mx4_swiglu(float a, float b, float lim) {
    if (lim > 0.0f) {
        a = fminf(a, lim);
        b = fmaxf(fminf(b, lim), -lim);
    }
    return mx4_silu(a) * b;
}

// Computes inclusive-exclusive pick span `[lo, hi)` for block `b`.
static __device__ __forceinline__ void mx4_pick_span(
    u32 total_picks, u32 b, u32 num_blocks, u32& lo, u32& hi) {
    lo = static_cast<u32>((u64(total_picks) * b) / num_blocks);
    hi = static_cast<u32>((u64(total_picks) * (b + 1u)) / num_blocks);
}

// Maps global expert ID into local `[0, experts)`.
static __device__ __forceinline__ bool mx4_local_expert(
    u32 raw, u32 first, u32 experts, u32& local) {
    if (raw < first) return false;
    local = raw - first;
    return local < experts;
}

// Per-block expert histogram body.
static __device__ __forceinline__ void mx4_sort_hist_body(
    u32* sm, const u32* ids, u32* block_hist, u32 total_picks, u32 experts, u32 first,
    u32 num_blocks) {
    u32 tid = threadIdx.x;
    for (u32 e = tid; e < experts; e += blockDim.x) sm[e] = 0u;
    prim::block_sync();
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 lo = 0u, hi = 0u;
    mx4_pick_span(total_picks, b, num_blocks, lo, hi);
    for (u32 i = lo + tid; i < hi; i += blockDim.x) {
        u32 e = 0u;
        if (mx4_local_expert(ids[i], first, experts, e)) atomicAdd(&sm[e], 1u);
    }
    prim::block_sync();
    u32* dst = block_hist + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) dst[e] = sm[e];
}

// Stable per-block scatter body.
static __device__ __forceinline__ void mx4_sort_scatter_body(
    u32* cur, const u32* ids, const u32* block_off, const u32* offsets, u32* perm,
    u32 total_picks, u32 experts, u32 first, u32 num_blocks) {
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 tid = threadIdx.x;
    const u32* bo = block_off + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) cur[e] = offsets[e] + bo[e];
    prim::block_sync();
    if (tid != 0u) return;
    u32 lo = 0u, hi = 0u;
    mx4_pick_span(total_picks, b, num_blocks, lo, hi);
    for (u32 i = lo; i < hi; i++) {
        u32 e = 0u;
        if (mx4_local_expert(ids[i], first, experts, e)) perm[cur[e]++] = i;
    }
}

// Prefix-scans per-block histograms into `block_off` and `ec`.
static __device__ __forceinline__ void mx4_scan_expert_blocks(
    const u32* block_hist, u32* block_off, u32* ec, u32 experts, u32 num_blocks) {
    for (u32 e = threadIdx.x; e < experts; e += blockDim.x) {
        u32 total = 0u;
        for (u32 b = 0u; b < num_blocks; b++) {
            u64 at = u64(b) * experts + e;
            block_off[at] = total;
            total += block_hist[at];
        }
        ec[e] = total;
    }
}

// Emits expert prefix offsets and M-tile schedule into `tile_meta`.
static __device__ __forceinline__ void mx4_schedule_tiles(
    const u32* ec, u32* offsets, u32* tile_meta, u32 experts, u32 tile_m) {
    u32 cur = 0u, tiles = 0u;
    for (u32 e = 0u; e < experts; e++) {
        offsets[e] = cur;
        u32 n = ec[e];
        cur += n;
        for (u32 m0 = 0u; m0 < n; m0 += tile_m) {
            tile_meta[1u + 2u * tiles] = e;
            tile_meta[2u + 2u * tiles] = m0;
            tiles++;
        }
    }
    offsets[experts] = cur;
    tile_meta[0] = tiles;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct Mx4Epi {
    void* out_ptr;
    void* out_s_ptr;
    const void* gates;
    const u32* perm;
    u32 start, n_tok, m0, n0, n, top_k, g_bf16;
    float swiglu_lim;
};

static __device__ __forceinline__ u32 mx4_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

static __device__ __forceinline__ u32 mx4_pack4(float4 v, float inv) {
    u32 lo = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u32 hi = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return lo | (hi << 16u);
}

static __device__ __forceinline__ u32 mx4_u4(float4 a) {
    u32 x = max(__float_as_uint(a.x) & 0x7FFFFFFFu, __float_as_uint(a.y) & 0x7FFFFFFFu);
    u32 y = max(__float_as_uint(a.z) & 0x7FFFFFFFu, __float_as_uint(a.w) & 0x7FFFFFFFu);
    return max(x, y);
}

static __device__ __forceinline__ u64 mx4_xq_stride(u32 k) { return DS41_MX4_FLAT_ROW ? (u64(k) + u64(k >> 5u)) : u64(k); }
static __device__ __forceinline__ u64 mx4_xs_stride(u32 k_blks) { return DS41_MX4_FLAT_ROW ? (u64(k_blks) * 33ull) : u64(k_blks); }
static __device__ __forceinline__ const u8* mx4_x_q_ptr(const u8* x_q, u32 sr, u32 kb, u32 c16, u32 k) {
#if DS41_MX4_TILED_X != 0u
    u32 by = sr >> 7u, ri = sr & 127u, ns = k >> 6u, s = (kb >> 1u) + (c16 >> 2u);
    const u32* tile = reinterpret_cast<const u32*>(x_q) + (u64(by) * ns + s) * 2048ull;
    return reinterpret_cast<const u8*>(&tile[(ri << 4u) + mx4_swiz16(ri, c16 & 3u)]);
#else
    return x_q + u64(sr) * mx4_xq_stride(k) + u64((kb << 5u) + (c16 << 4u));
#endif
}

template <u32 BM>
static __device__ __forceinline__ u32 mx4_fetch_x_s(const u8* x_s, const u32 src_rows[BM], u32 kb, u32 nb, u32 k_blks) {
    u32 r = threadIdx.x;
    if (r >= BM) return 0u;
    u32 sr = src_rows[r];
    if (sr == 0xFFFFFFFFu) return 127u | (127u << 8u);
#if DS41_MX4_TILED_X != 0u
    (void)nb;
    u32 by = sr >> 7u, ri = sr & 127u, pair = kb >> 2u, np = k_blks >> 2u;
    u32 sc4 = __ldg(reinterpret_cast<const u32*>(x_s) + (u64(by) * np + pair) * 128ull + ri);
    return ((kb & 2u) != 0u) ? (sc4 >> 16u) : (sc4 & 0xFFFFu);
#else
    u64 off = u64(sr) * mx4_xs_stride(k_blks) + u64(kb);
    if (nb > 1u && ((k_blks & 1u) == 0u) && ((reinterpret_cast<u64>(x_s) & 1ull) == 0ull))
        return u32(__ldg(reinterpret_cast<const u16*>(x_s + off)));
    u32 s0 = u32(__ldg(x_s + off));
    u32 s1 = (nb > 1u) ? u32(__ldg(x_s + off + 1ull)) : 127u;
    return s0 | (s1 << 8u);
#endif
}

static __device__ __forceinline__ void mx4_cp_row(
    const u8* bp, u32 c, u32 slab_bytes, bool last_slab, u32* dst_row) {
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    u32 tot = rem + slab_bytes, n_ch = (tot + 15u) >> 4u;
    if (c >= n_ch) return;
    const u8* src = (bp - rem) + (c << 4u);
    u32* d = &dst_row[c << 2u];
    if (last_slab && c + 1u == n_ch) {
        u32 nb = tot - (c << 4u);
        u8* db = reinterpret_cast<u8*>(d);
        for (u32 i = 0u; i < nb; i++) db[i] = __ldg(src + i);
    } else {
        matmul::cp16(d, src, true);
    }
}

static __device__ __forceinline__ float mx4_ld_g(const void* gates, u32 idx, u32 g_bf16) {
    if (g_bf16 != 0u) return __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + idx)) << 16u);
    return __ldg(static_cast<const float*>(gates) + idx);
}

template <bool OUT_F32>
static __device__ __forceinline__ void mx4_init_out(
    void* out_ptr, const void* bias, u32 bias_mode, u32 rows, u32 n) {
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total_v4 = (u64(rows) * n) >> (OUT_F32 ? 2u : 3u);
    if (idx >= total_v4) return;
    if (bias_mode == 0u) {
        reinterpret_cast<uint4*>(out_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
    } else if constexpr (OUT_F32) {
        if (bias_mode == 1u) {
            reinterpret_cast<uint4*>(out_ptr)[idx] =
                __ldg(reinterpret_cast<const uint4*>(bias) + idx);
        } else {
            uint2 h = __ldg(reinterpret_cast<const uint2*>(bias) + idx);
            reinterpret_cast<float4*>(out_ptr)[idx] = make_float4(
                __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
        }
    } else if (bias_mode == 2u) {
        reinterpret_cast<uint4*>(out_ptr)[idx] = __ldg(reinterpret_cast<const uint4*>(bias) + idx);
    } else {
        const float4* bp = reinterpret_cast<const float4*>(bias) + (idx << 1u);
        float4 a = __ldg(bp), b = __ldg(bp + 1ull);
        reinterpret_cast<uint4*>(out_ptr)[idx] = make_uint4(
            mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
            mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
    }
}

constexpr u32 DS41_MX4_RES_W_U32 = 9800u;

struct alignas(16) mx4_smem_res {
    u32 w_raw[DS41_MX4_RES_W_U32];
    union {
        struct {
            u32 a_q[2][32][16];
            u32 a_s[2][32];
        };
        u16 ep_bf16[32][128];
        float ep_f32[16][128];
    };
    u32 rows[32];
};

struct alignas(16) mx4_smem_gu256 {
    union {
        struct {
            u32 a_q[2][256][16];
            u32 w_raw[2][64][20];
        };
        float ep[64][36];
    };
    u32 a_s[2][256];
    u32 rows[256];
    Mx4Epi epi;
};

static __device__ __forceinline__ void mx4_load_x_q32(
    const u8* x_q, const u32 src_rows[32], u32 kb, u32 nb, u32 k, u32 a_q[32][16]) {
    u32 tid = threadIdx.x;
    if (tid >= 128u) return;
    u32 r = tid >> 2u, c16 = tid & 3u, sr = src_rows[r];
    bool ok = (sr != 0xFFFFFFFFu) && (c16 < (nb << 1u));
    const u8* src = ok ? mx4_x_q_ptr(x_q, sr, kb, c16, k) : x_q;
    matmul::cp16(&a_q[r][mx4_swiz16(r, c16)], src, ok);
}

static __device__ __forceinline__ void mx4_load_x_q256(
    const u8* x_q, const u32 src_rows[256], u32 kb, u32 nb, u32 k, u32 a_q[256][16]) {
    u32 r = threadIdx.x, sr = src_rows[r];
    bool r_ok = (sr != 0xFFFFFFFFu);
    matmul::cp16(&a_q[r][mx4_swiz16(r, 0u)], r_ok ? mx4_x_q_ptr(x_q, sr, kb, 0u, k) : x_q, r_ok);
    matmul::cp16(&a_q[r][mx4_swiz16(r, 1u)], r_ok ? mx4_x_q_ptr(x_q, sr, kb, 1u, k) : x_q, r_ok);
    matmul::cp16(&a_q[r][mx4_swiz16(r, 2u)], (r_ok && nb > 1u) ? mx4_x_q_ptr(x_q, sr, kb, 2u, k) : x_q, r_ok && (nb > 1u));
    matmul::cp16(&a_q[r][mx4_swiz16(r, 3u)], (r_ok && nb > 1u) ? mx4_x_q_ptr(x_q, sr, kb, 3u, k) : x_q, r_ok && (nb > 1u));
}

static __device__ __forceinline__ void mx4_tc_k64_res(
    const u32 a_q[32][16], const u32 a_s[32], const u32* w_raw, u32 rem0, u32 rb,
    u32 kb, u32 nb, u32 wm, u32 wn, u32 lane, float acc[4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 m_base = wm << 4u, r0 = m_base + a_ld_r;
    u32 sa_off = m_base + g + ((t & 1u) << 3u);
    const u8* w8 = reinterpret_cast<const u8*>(w_raw);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 a_frag[4];
        mma::ldmatrix_x4(a_frag, &a_q[r0][mx4_swiz16(r0, (sb << 1u) | half_c)]);
        u32 sp = a_s[sa_off];
        u32 sa = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
        u32 k_off = (kb + sb) * DS41_MX4_BLK_B;
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 wr = (wn << 5u) + (ni << 3u) + g;
            u32 bo = rem0 + wr * rb + k_off;
            u32 sb_w = u32(w8[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 v0 = sh ? __funnelshift_r(w_raw[w0], w_raw[w0 + 1u], sh) : w_raw[w0];
            u32 v1 = sh ? __funnelshift_r(w_raw[w0 + 2u], w_raw[w0 + 3u], sh) : w_raw[w0 + 2u];
            u32 b_w[2] = {mma::e2m1x4_b8(v0), mma::e2m1x4_b8(v1)};
            mma::mma_mx8_mx4(acc[ni], a_frag, b_w, sa, sb_w);
        }
    }
}

template <u32 BN, u32 MI, bool CACHED = false, u32 PITCH = 0>
static __device__ __forceinline__ void mx4_red_ep_bf16(
    const u16 (&ep)[32][PITCH], u16* out_ptr, const u32* perm, const u32* ep_tok, u32 start,
    u32 n_tok, u32 m0, u32 n0, u32 n, u32 top_k, u32 warp, u32 lane, u32 mi, bool v4_ok) {
    auto l_idx = [&](u32 rr) { return (MI == 1u) ? rr : ((((rr >> 4u) * MI + mi) << 4u) + (rr & 15u)); };
    auto tok_of = [&](u32 l) { if constexpr (CACHED) return ep_tok[l]; else return perm[start + m0 + l] / top_k; };
    if (v4_ok) {
        u32 half = (BN == 128u) ? (lane >> 4u) : 0u, c8 = ((BN == 128u) ? (lane & 15u) : lane) << 3u;
#pragma unroll
        for (u32 r0 = (BN == 128u) ? (warp << 1u) : warp; r0 < 32u; r0 += 16u) {
            u32 rr = r0 + half, l = l_idx(rr);
            if (m0 + l >= n_tok) continue;
            u64 rbo = u64(tok_of(l)) * u64(n) + u64(n0) + c8;
            uint4 pk = *reinterpret_cast<const uint4*>(&ep[rr][c8]);
            asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};" :: "l"(out_ptr + rbo), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w) : "memory");
        }
    } else {
        for (u32 rr = warp; rr < 32u; rr += (BN == 128u) ? 8u : 16u) {
            u32 l = l_idx(rr);
            if (m0 + l >= n_tok) continue;
            u64 rbo = u64(tok_of(l)) * u64(n) + u64(n0);
            for (u32 h = 0u; h < (BN >> 6u); h++) {
                u32 c2 = (h << 6u) + (lane << 1u), pk = *reinterpret_cast<const u32*>(&ep[rr][c2]);
                asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(out_ptr + rbo + c2), "r"(pk) : "memory");
            }
        }
    }
}

template <bool OUT_F32, bool SORTED_X>
static __device__ __forceinline__ void mx4_dm_res_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off, u32 repeat,
    u32 g_bf16, u32 top_k, const void* bias, u32 bias_mode, mx4_smem_res& sm) {
    if (repeat == 0u) {
        mx4_init_out<OUT_F32>(out_ptr, bias, bias_mode, k, n);
        return;
    }
    u32 n_tiles = gridDim.x, count = gridDim.y;
    u32 linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 gn = (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN) : (OUT_F32 ? 1u : 2u);
    u32 ng = linear / (gn * count), rem = linear - ng * (gn * count);
    u32 gn_size = min(n_tiles - ng * gn, gn);
    u32 e = rem / gn_size, n_tile = ng * gn + (rem - e * gn_size);
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start;
    if (n_tok == 0u) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u, g = lane >> 2u, t4 = lane & 3u;
    u32 n0 = n_tile << 7u, k_blks = k >> 5u, rb = k_blks * DS41_MX4_BLK_B;
    const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * u64(rb);
    u32 rem0 = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull);
    u32 tot_b = rem0 + 128u * rb, n_v4 = (tot_b + 15u) >> 4u;
    const u8* base_a = wb0 - rem0;
    for (u32 i = tid; i + 1u < n_v4; i += DS41_MX4_THREADS) {
        matmul::cp16(&sm.w_raw[i << 2u], base_a + (u64(i) << 4u), true);
    }
    matmul::cp_commit();
    if (tid == 0u) {
        u32 last = n_v4 - 1u, nb = tot_b - (last << 4u);
        u8* dst = reinterpret_cast<u8*>(&sm.w_raw[last << 2u]);
        for (u32 j = 0u; j < nb; j++) dst[j] = __ldg(base_a + (u64(last) << 4u) + j);
    }
    matmul::cp_wait0();
    prim::block_sync();

    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u)
        ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    bool v4_ok = !OUT_F32 && (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
    for (u32 m0 = 0u; m0 < n_tok; m0 += 32u) {
        if (tid < 32u) {
            u32 t = m0 + tid, r = 0xFFFFFFFFu;
            if (t < n_tok) {
                if constexpr (SORTED_X) {
                    r = start + t;
                } else {
                    u32 p = perm[start + t];
                    r = (shift < 32u) ? (p >> shift) : (p / repeat);
                }
            }
            sm.rows[tid] = r;
        }
        prim::block_sync();
        bool m_act = (m0 + (wm << 4u)) < n_tok;
        float acc[4][4] = {};
        auto load_a = [&](u32 kb, u32 st) {
            u32 nb = min(DS41_MX4_SLAB, k_blks - kb);
            mx4_load_x_q32(x_q, sm.rows, kb, nb, k, sm.a_q[st]);
            matmul::cp_commit();
            u32 sx = mx4_fetch_x_s<32u>(x_s, sm.rows, kb, nb, k_blks);
            if (tid < 32u) sm.a_s[st][tid] = sx;
        };
        load_a(0u, 0u);
        matmul::cp_wait0();
        prim::block_sync();
        u32 stage = 0u;
        for (u32 kb = 0u; kb < k_blks; kb += DS41_MX4_SLAB) {
            u32 nb = min(DS41_MX4_SLAB, k_blks - kb);
            bool has_next = (kb + DS41_MX4_SLAB < k_blks);
            if (has_next) load_a(kb + DS41_MX4_SLAB, stage ^ 1u);
            if (m_act) {
                mx4_tc_k64_res(sm.a_q[stage], sm.a_s[stage], sm.w_raw, rem0, rb, kb, nb, wm, wn,
                               lane, acc);
            }
            if (has_next) {
                matmul::cp_wait0();
                prim::block_sync();
                stage ^= 1u;
            }
        }
        prim::block_sync();
        u32 t_r0 = m0 + (wm << 4u) + g, t_r1 = t_r0 + 8u;
        bool ok0 = m_act && (t_r0 < n_tok), ok1 = m_act && (t_r1 < n_tok);
        float g0 = ok0 ? mx4_ld_g(gates, perm[start + t_r0], g_bf16) : 0.0f;
        float g1 = ok1 ? mx4_ld_g(gates, perm[start + t_r1], g_bf16) : 0.0f;
        if constexpr (!OUT_F32) {
            u32 lr0 = (wm << 4u) + g, lr1 = lr0 + 8u;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                if (ok0) *reinterpret_cast<u32*>(&sm.ep_bf16[lr0][c]) = mma::f32x2_to_bf16x2(acc[ni][0] * g0, acc[ni][1] * g0);
                if (ok1) *reinterpret_cast<u32*>(&sm.ep_bf16[lr1][c]) = mma::f32x2_to_bf16x2(acc[ni][2] * g1, acc[ni][3] * g1);
            }
            prim::block_sync();
            mx4_red_ep_bf16<128u, 1u>(sm.ep_bf16, static_cast<u16*>(out_ptr), perm, nullptr, start, n_tok,
                                      m0, n0, n, top_k, warp, lane, 0u, v4_ok);
            prim::block_sync();
        } else {
#pragma unroll
            for (u32 hw = 0u; hw < 2u; hw++) {
                if (wm == hw && m_act) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                        if (ok0) {
                            *reinterpret_cast<float2*>(&sm.ep_f32[g][c]) =
                                make_float2(acc[ni][0] * g0, acc[ni][1] * g0);
                        }
                        if (ok1) {
                            *reinterpret_cast<float2*>(&sm.ep_f32[g + 8u][c]) =
                                make_float2(acc[ni][2] * g1, acc[ni][3] * g1);
                        }
                    }
                }
                prim::block_sync();
                for (u32 rr = warp; rr < 16u; rr += 8u) {
                    u32 t_r = m0 + (hw << 4u) + rr;
                    if (t_r >= n_tok) continue;
                    u64 rb_o = u64(perm[start + t_r] / top_k) * n + n0 + (lane << 2u);
                    float4 v = *reinterpret_cast<const float4*>(&sm.ep_f32[rr][lane << 2u]);
                    asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                                 :: "l"(static_cast<float*>(out_ptr) + rb_o),
                                 "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                }
                prim::block_sync();
            }
        }
    }
}

static __device__ __forceinline__ void mx4_tc_k64_gu256(
    const u32 a_q[256][16], const u32 a_s[256], const u32 w_raw[64][20],
    u32 nb, u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane,
    u32 m_mask, float acc[4][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 sb_off = sb * DS41_MX4_BLK_B;
        u32 b_w[4][2], sb_w[4];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 hi_w = ni >> 1u;
            u32 r_in = (wn << 4u) + ((ni & 1u) << 3u) + g;
            u32 wr = (hi_w << 5u) + r_in;
            u32 rem_w = (((hi_w ? (rem_pack >> 8u) : rem_pack) & 15u)
                         + r_in * (rem_pack >> 16u) + kt_slab) & 15u;
            u32 bo = rem_w + sb_off;
            sb_w[ni] = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh) : w_raw[wr][w0 + 2u];
            b_w[ni][0] = mma::e2m1x4_b8(r0);
            b_w[ni][1] = mma::e2m1x4_b8(r1);
        }
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) if ((m_mask >> mi) & 1u) {
            u32 m_base = (wm * 4u + mi) << 4u, r0 = m_base + a_ld_r;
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

struct Mx4GuTile {
    const u8* wb0;
    const u8* wb1;
    u64 rb;
    u32 e, n0, m0, n_tok, rem_pack;
};

// Swizzles CTA tile, sets epilogue state, maps rows.
template <u32 BM, u32 BN>
static __device__ __forceinline__ bool mx4_gu_q_setup(
    const u8* wg, const u8* wu, const u32* offsets, const u32* perm, const u32* tile_meta,
    void* out_ptr, void* out_s_ptr, u32 n, u32 k, u32 stride, u32 repeat, float swiglu_lim,
    u32 rows[BM], Mx4Epi& epi, Mx4GuTile& out) {
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return false;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x, gm = DS41_MX4_GM;
    u32 mg = linear / (gm * n_tiles), rem = linear - mg * (gm * n_tiles);
    u32 gm_size = min(total_m - mg * gm, gm);
    u32 n_tile = rem / gm_size, m_tile = mg * gm + (rem - n_tile * gm_size);
    u32 e = tile_meta[1u + 2u * m_tile], m0 = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start, n0 = n_tile * BN;
    u64 rb = u64(k >> 5u) * u64(DS41_MX4_BLK_B), w_shift = (u64(e) * stride + n0) * rb;
    const u8 *wb0 = wg + w_shift, *wb1 = wu + w_shift;
    u32 tid = threadIdx.x;
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u)
        ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    if (tid == 0u) {
        epi = {out_ptr, out_s_ptr, nullptr, perm, start, n_tok, m0, n0, n, 1u, 0u, swiglu_lim};
    }
    if (tid < BM) {
        u32 t_r = m0 + tid, sr = 0xFFFFFFFFu;
        if (t_r < n_tok) {
            u32 p = perm[start + t_r];
            sr = (shift < 32u) ? (p >> shift) : (p / repeat);
        }
        rows[tid] = sr;
    }
    prim::block_sync();
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | (static_cast<u32>(reinterpret_cast<u64>(wb1) & 15ull) << 8u)
        | (static_cast<u32>(rb & 15ull) << 16u);
    out = {wb0, wb1, rb, e, n0, m0, n_tok, rem_pack};
    return true;
}

// Applies SwiGLU and quantizes gate+up outputs to MXFP8.
template <u32 EP_R, u32 EP_C, u32 N_BLKS, bool EVICT_FIRST = false>
static __device__ __forceinline__ void mx4_gu_q_epilogue(
    float (&ep_sm)[EP_R][EP_C], const float acc[4][4][4], const volatile Mx4Epi* ep, u32 m_mask) {
    static_assert(N_BLKS == 1u || N_BLKS == 3u, "gu epilogue n_blks");
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (N_BLKS == 1u) ? (warp >> 1u) : ((warp >= 6u) ? 1u : 0u);
    u32 wn = (N_BLKS == 1u) ? (warp & 1u) : (warp - wm * 6u);
    u32 g = lane >> 2u, t4 = lane & 3u, n_blks = e_n >> 5u;
    u32 rr = (N_BLKS == 1u) ? (tid >> 2u) : (tid / 12u);
    u32 blk = (N_BLKS == 1u) ? 0u : ((tid - rr * 12u) >> 2u);
    u32 sub4 = tid & 3u;
    u64 ef = 0ull;
    if constexpr (EVICT_FIRST) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef));
    }
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm << 4u) + g, lr1 = lr0 + 8u;
            u32 t_r0 = e_m0 + ((wm * 4u + mi) << 4u) + g, t_r1 = t_r0 + 8u;
            bool ok0 = t_r0 < e_ntok, ok1 = t_r1 < e_ntok;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c = (wn << 4u) + (ni << 3u) + (t4 << 1u);
                if (ok0) {
                    *reinterpret_cast<float2*>(&ep_sm[lr0][c]) = make_float2(
                        mx4_swiglu(acc[mi][ni][0], acc[mi][ni + 2u][0], e_lim),
                        mx4_swiglu(acc[mi][ni][1], acc[mi][ni + 2u][1], e_lim));
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(&ep_sm[lr1][c]) = make_float2(
                        mx4_swiglu(acc[mi][ni][2], acc[mi][ni + 2u][2], e_lim),
                        mx4_swiglu(acc[mi][ni][3], acc[mi][ni + 2u][3], e_lim));
                }
            }
        }
        prim::block_sync();
        u32 t_r = e_m0 + (((rr >> 4u) * 4u + mi) << 4u) + (rr & 15u);
        u32 col0 = (blk << 5u) + (sub4 << 3u);
        bool ok = t_r < e_ntok;
        float4 v0 = ok ? *reinterpret_cast<const float4*>(&ep_sm[rr][col0])
                       : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = ok ? *reinterpret_cast<const float4*>(&ep_sm[rr][col0 + 4u])
                       : make_float4(0.f, 0.f, 0.f, 0.f);
        u32 uam = max(mx4_u4(v0), mx4_u4(v1));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        if (ok) {
            float inv = 1.0f;
            u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            u64 s_row = u64(e_start + t_r);
            uint2 pk = make_uint2(mx4_pack4(v0, inv), mx4_pack4(v1, inv));
            u8* dst = oq + s_row * u64(e_n) + u64(e_n0 + col0);
            if constexpr (EVICT_FIRST) {
                asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                             :: "l"(dst), "r"(pk.x), "r"(pk.y), "l"(ef) : "memory");
            } else {
                *reinterpret_cast<uint2*>(dst) = pk;
            }
            if (sub4 == 0u) os[s_row * u64(n_blks) + u64((e_n0 >> 5u) + blk)] = static_cast<u8>(sc);
        }
        prim::block_sync();
    }
}

// Runs shared setup, warp mask, K-loop, and epilogue.
template <u32 BM, u32 BN, u32 EP_R, u32 EP_C, u32 N_BLKS, bool EVICT_FIRST = false, typename Smem,
          typename BodyFn>
static __device__ __forceinline__ void mx4_gu_q_exec(
    const u8* wg, const u8* wu, const u32* offsets, const u32* perm, const u32* tile_meta,
    void* out_ptr, void* out_s_ptr, u32 n, u32 k, u32 stride, u32 repeat, float swiglu_lim,
    Smem& sm, BodyFn&& run_k) {
    Mx4GuTile tile;
    if (!mx4_gu_q_setup<BM, BN>(wg, wu, offsets, perm, tile_meta, out_ptr, out_s_ptr, n, k,
                                stride, repeat, swiglu_lim, sm.rows, sm.epi, tile)) {
        return;
    }
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (N_BLKS == 1u) ? (warp >> 1u) : ((warp >= 6u) ? 1u : 0u);
    u32 wn = (N_BLKS == 1u) ? (warp & 1u) : (warp - wm * 6u);
    u32 warp_m0 = tile.m0 + (wm << 6u), m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        if (warp_m0 + (mi << 4u) < tile.n_tok) m_mask |= (1u << mi);
    }
    float acc[4][4][4] = {};
    run_k(tile, tid, wm, wn, lane, m_mask, acc);
    mx4_gu_q_epilogue<EP_R, EP_C, N_BLKS, EVICT_FIRST>(sm.ep, acc, &sm.epi, m_mask);
}

static __device__ __forceinline__ void mx4_gu_q_bm256_k(
    const u8* x_q, const u8* x_s, u32 k, const Mx4GuTile& tile, u32 tid, u32 wm, u32 wn, u32 lane,
    u32 m_mask, mx4_smem_gu256& sm, float acc[4][4][4]) {
    u32 wr = tid >> 2u, c0 = tid & 3u, k_blks = k >> 5u, stage = 0u;
    auto load_slab = [&](u32 kb, u32 st) -> u32 {
        u32 rem_b = k_blks - kb, nb = min(DS41_MX4_SLAB, rem_b), sb_b = nb * DS41_MX4_BLK_B;
        bool last = rem_b <= DS41_MX4_SLAB;
        u64 bo = u64(kb) * u64(DS41_MX4_BLK_B);
        const u8* bp =
            (wr < 32u ? (tile.wb0 + u64(wr) * tile.rb) : (tile.wb1 + u64(wr - 32u) * tile.rb)) + bo;
        mx4_cp_row(bp, c0, sb_b, last, sm.w_raw[st][wr]);
        mx4_load_x_q256(x_q, sm.rows, kb, nb, k, sm.a_q[st]);
        matmul::cp_commit();
        return mx4_fetch_x_s<256u>(x_s, sm.rows, kb, nb, k_blks);
    };
    u32 sx0 = load_slab(0u, 0u);
    sm.a_s[0][tid] = sx0;
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 kb = 0u; kb < k_blks; kb += DS41_MX4_SLAB) {
        u32 next = stage ^ 1u, nb = min(DS41_MX4_SLAB, k_blks - kb);
        bool has_next = (kb + DS41_MX4_SLAB < k_blks);
        u32 sx_next = has_next ? load_slab(kb + DS41_MX4_SLAB, next) : 0u;
        if (m_mask != 0u) {
            mx4_tc_k64_gu256(sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage], nb, kb & 15u,
                             tile.rem_pack, wm, wn, lane, m_mask, acc);
        }
        if (has_next) {
            sm.a_s[next][tid] = sx_next;
            matmul::cp_wait0();
            prim::block_sync();
        }
        stage = next;
    }
}

struct alignas(16) mx4_smem_gu96 {
    union {
        struct {
            u32 a_q[2][2][128][16];
            u32 w_raw[2][192][28];
        };
        float ep[32][100];
    };
    u32 a_s[2][128];
    u32 rows[128];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_gu96) <= 77568u, "gu96 smem");

static __device__ __forceinline__ void mx4_tc_k128_bn96(
    const u32 a_q[2][128][16], const u32 a_s[128], const u32 w_raw[192][28],
    u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane, u32 m_mask, float acc[4][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
    u32 sa[4];
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
        u32 m_base = ((wm << 2u) + mi) << 4u;
        sa[mi] = ((m_mask >> mi) & 1u) ? a_s[m_base + sa_off] : 0x7F7F7F7Fu;
    }
    u32 rem_w[4], wr_i[4];
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 hi_w = ni >> 1u, r_in = (wn << 4u) + ((ni & 1u) << 3u) + g;
        wr_i[ni] = hi_w * 96u + r_in;
        rem_w[ni] = (((hi_w ? (rem_pack >> 8u) : rem_pack) & 15u)
                     + r_in * (rem_pack >> 16u) + kt_slab) & 15u;
    }
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh = sb >> 1u, c_base = (sb & 1u) << 1u, sb_off = sb * DS41_MX4_BLK_B;
        u32 a_frag[4][4];
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 r0 = (((wm << 2u) + mi) << 4u) + a_ld_r;
                mma::ldmatrix_x4(a_frag[mi], &a_q[kh][r0][mx4_swiz16(r0, c_base | half_c)]);
            }
        }
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 wr = wr_i[ni], bo = rem_w[ni] + sb_off;
            u32 sb_w = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
            u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh) : w_raw[wr][w0 + 2u];
            u32 b_w[2] = {mma::e2m1x4_b8(r0), mma::e2m1x4_b8(r1)};
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                if ((m_mask >> mi) & 1u) {
                    mma::mma_mx8_mx4(acc[mi][ni], a_frag[mi], b_w, sa[mi], sb_w, u16(sb));
                }
            }
        }
    }
}

static __device__ __forceinline__ void mx4_gu_q_bn96_k(
    const u8* x_q, const u8* x_s, u32 k, const Mx4GuTile& tile, u32 tid, u32 wm, u32 wn, u32 lane,
    u32 m_mask, mx4_smem_gu96& sm, float acc[4][4][4]) {
    u32 wr = tid >> 1u, c_in = tid & 1u, k_blks = k >> 5u;
    const u8* wrow =
        (wr < 96u) ? (tile.wb0 + u64(wr) * tile.rb) : (tile.wb1 + u64(wr - 96u) * tile.rb);
    auto load_slab = [&](u32 kb, u32 st) -> u32 {
        bool last = (kb + 4u >= k_blks);
        const u8* bp = wrow + u64(kb) * u64(DS41_MX4_BLK_B);
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            mx4_cp_row(bp, c_in + (j << 1u), 68u, last, sm.w_raw[st][wr]);
        }
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            u32 i = tid + j * DS41_MX4_THREADS_96;
            if (i < 1024u) {
                u32 r = i >> 3u, c16 = i & 7u, sr = sm.rows[r];
                bool ok = (sr != 0xFFFFFFFFu);
                const u8* src = ok ? mx4_x_q_ptr(x_q, sr, kb, c16, k) : x_q;
                matmul::cp16(&sm.a_q[st][c16 >> 2u][r][mx4_swiz16(r, c16 & 3u)], src, ok);
            }
        }
        matmul::cp_commit();
        if (tid >= 128u) return 0u;
        u32 sr = sm.rows[tid];
        if (sr == 0xFFFFFFFFu) return 0x7F7F7F7Fu;
#if DS41_MX4_TILED_X != 0u
        return __ldg(reinterpret_cast<const u32*>(x_s)
                     + (u64(sr >> 7u) * u64(k_blks >> 2u) + u64(kb >> 2u)) * 128ull
                     + u64(sr & 127u));
#else
        return __ldg(reinterpret_cast<const u32*>(x_s + u64(sr) * mx4_xs_stride(k_blks) + u64(kb)));
#endif
    };
    auto commit_slab = [&](u32 st, u32 sx) {
        if (tid < 128u) sm.a_s[st][tid] = sx;
        matmul::cp_wait0();
        prim::block_sync();
    };
    u32 stage = 0u, sx = load_slab(0u, 0u);
    commit_slab(0u, sx);
    for (u32 kb = 0u; kb < k_blks; kb += 4u) {
        u32 next = stage ^ 1u;
        bool has_next = (kb + 4u < k_blks);
        u32 sx_next = has_next ? load_slab(kb + 4u, next) : 0u;
        if (m_mask != 0u) {
            mx4_tc_k128_bn96(sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage], kb & 15u,
                             tile.rem_pack, wm, wn, lane, m_mask, acc);
        }
        if (has_next) commit_slab(next, sx_next);
        stage = next;
    }
}

struct alignas(16) mx4_smem_gu96_s3 {
    union {
        struct { u32 a_q[3][2][128][16]; u32 w_raw[3][192][20]; };
        float ep[32][100];
    };
    u32 a_s[3][128], rows[128];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_gu96_s3) <= 97536u, "gu96_s3 smem");

// 16B-aligned K%512==0 MMA core for 3-stage guq_bn96.
static __device__ __forceinline__ void mx4_tc_k128_bn96_s3(
    const u32 a_q[2][128][16], const u32 a_s[128], const u32 w_raw[192][20],
    u32 w_base, u32 wm, u32 wn, u32 lane, u32 m_mask, float acc[4][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), sa[4];
    const u32* wp[4];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        sa[i] = ((m_mask >> i) & 1u) ? a_s[(((wm << 2u) + i) << 4u) + sa_off] : 0x7F7F7F7Fu;
        wp[i] = &w_raw[(i >> 1u) * 96u + (wn << 4u) + ((i & 1u) << 3u) + g][w_base];
    }
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh = sb >> 1u, c_base = (sb & 1u) << 1u, sb_off = sb * DS41_MX4_BLK_B, b_w[4][2], sb_w[4];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            const u8* bp = reinterpret_cast<const u8*>(wp[ni]) + sb_off;
            sb_w[ni] = u32(bp[0]);
            u32 r0, r1, p0 = sb_off + 1u + (t << 1u), w0 = p0 >> 2u;
            if ((sb & 1u) != 0u) {
                r0 = u32(*reinterpret_cast<const u16*>(bp + 1u + (t << 1u)));
                r1 = u32(*reinterpret_cast<const u16*>(bp + 9u + (t << 1u)));
            } else if ((p0 & 3u) == 3u) {
                r0 = __funnelshift_r(wp[ni][w0], wp[ni][w0 + 1u], 24u);
                r1 = __funnelshift_r(wp[ni][w0 + 2u], wp[ni][w0 + 3u], 24u);
            } else {
                r0 = wp[ni][w0] >> 8u;
                r1 = wp[ni][w0 + 2u] >> 8u;
            }
            b_w[ni][0] = mma::e2m1x4_b8(r0);
            b_w[ni][1] = mma::e2m1x4_b8(r1);
        }
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) if ((m_mask >> mi) & 1u) {
            u32 r0 = (((wm << 2u) + mi) << 4u) + a_ld_r, a_frag[4];
            mma::ldmatrix_x4(a_frag, &a_q[kh][r0][mx4_swiz16(r0, c_base | half_c)]);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++)
                mma::mma_mx8_mx4(acc[mi][ni], a_frag, b_w[ni], sa[mi], sb_w[ni], u16(sb));
        }
    }
}

// 3-stage cp.async K-loop for aligned K%512==0 guq_bn96.
template <typename IssueFn, typename CompFn>
static __device__ __forceinline__ void mx4_s3_loop(u32 k_steps, IssueFn&& issue, CompFn&& comp) {
    issue(0u, 0u);
    if (k_steps > 1u) issue(1u, 1u);
    u32 ks = 0u;
#pragma unroll 1
    for (; ks + 3u <= k_steps; ks += 3u) {
        matmul::cp_wait1(); prim::block_sync(); if (ks + 2u < k_steps) issue(2u, ks + 2u); comp(0u, ks);
        matmul::cp_wait1(); prim::block_sync(); if (ks + 3u < k_steps) issue(0u, ks + 3u); comp(1u, ks + 1u);
        if (ks + 3u < k_steps) matmul::cp_wait1(); else matmul::cp_wait0();
        prim::block_sync(); if (ks + 4u < k_steps) issue(1u, ks + 4u); comp(2u, ks + 2u);
    }
    for (u32 cur = 0u, iss = 2u; ks < k_steps; ks++) {
        if (ks + 1u < k_steps) matmul::cp_wait1(); else matmul::cp_wait0();
        prim::block_sync();
        if (ks + 2u < k_steps) { issue(iss, ks + 2u); iss = (iss == 2u) ? 0u : (iss + 1u); }
        comp(cur, ks); cur = (cur == 2u) ? 0u : (cur + 1u);
    }
}

static __device__ __forceinline__ void mx4_gu_q_bn96_s3_k(
    const u8* x_q, const u8* x_s, u32 k, const Mx4GuTile& tile, u32 tid, u32 wm, u32 wn, u32 lane,
    u32 m_mask, mx4_smem_gu96_s3& sm, float acc[4][4][4]) {
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u, w_dst[3] = {}, a_kh[3] = {}, a_r[3] = {}, a_sw[3] = {};
    const u8 *w_ptr[3] = {}, *a_ptr[3] = {};
#pragma unroll
    for (u32 j = 0u; j < 3u; j++) {
        u32 u = tid + j * DS41_MX4_THREADS_96;
        if (u < 960u) {
            u32 wr = u / 5u, c = u - wr * 5u;
            w_ptr[j] = ((wr < 96u) ? (tile.wb0 + u64(wr) * tile.rb)
                                   : (tile.wb1 + u64(wr - 96u) * tile.rb)) + (c << 4u);
            w_dst[j] = wr * 20u + (c << 2u);
        }
        if (u < 1024u) {
            u32 r = u >> 3u, c16 = u & 7u, sr = sm.rows[r];
            a_kh[j] = c16 >> 2u; a_r[j] = r; a_sw[j] = mx4_swiz16(r, c16 & 3u);
            if (sr != 0xFFFFFFFFu) a_ptr[j] = mx4_x_q_ptr(x_q, sr, 0u, c16, k);
            else for (u32 s = 0u; s < 3u; s++)
                *reinterpret_cast<uint4*>(&sm.a_q[s][a_kh[j]][r][a_sw[j]]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const u8* xs_ptr = (tid < 128u && sm.rows[tid] != 0xFFFFFFFFu)
#if DS41_MX4_TILED_X != 0u
        ? (x_s + (u64(sm.rows[tid] >> 7u) * u64(k_blks >> 2u) * 128ull + u64(sm.rows[tid] & 127u)) * 4ull)
#else
        ? (x_s + u64(sm.rows[tid]) * mx4_xs_stride(k_blks))
#endif
        : nullptr;
    if (tid < 128u && !xs_ptr) for (u32 s = 0u; s < 3u; s++) sm.a_s[s][tid] = 0x7F7F7F7Fu;
#if DS41_MX4_TILED_X == 0u
    bool xs_al16 = (reinterpret_cast<u64>(x_s) & 15ull) == 0ull;
    uint4 xs_buf = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
#endif
    auto issue = [&](u32 st, u32 ks) {
        u32 w_off = (ks * 68u) & ~15u, *wd = &sm.w_raw[st][0][0];
        u32 a_off = (DS41_MX4_TILED_X != 0u) ? (ks << 14u) : (ks << 7u);
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            if (w_ptr[j]) matmul::cp16(wd + w_dst[j], w_ptr[j] + w_off, true);
            if (a_ptr[j]) matmul::cp16(&sm.a_q[st][a_kh[j]][a_r[j]][a_sw[j]], a_ptr[j] + a_off, true);
        }
        matmul::cp_commit();
        if (xs_ptr) {
#if DS41_MX4_TILED_X != 0u
            sm.a_s[st][tid] = __ldg(reinterpret_cast<const u32*>(xs_ptr + (u64(ks) << 9u)));
#else
            u32 sub = ks & 3u;
            if (xs_al16 && sub == 0u) xs_buf = __ldg(reinterpret_cast<const uint4*>(xs_ptr + (ks << 2u)));
            sm.a_s[st][tid] = xs_al16
                ? ((sub == 0u) ? xs_buf.x : ((sub == 1u) ? xs_buf.y : ((sub == 2u) ? xs_buf.z : xs_buf.w)))
                : __ldg(reinterpret_cast<const u32*>(xs_ptr + (ks << 2u)));
#endif
        }
    };
    auto comp = [&](u32 st, u32 ks) {
        if (m_mask != 0u) mx4_tc_k128_bn96_s3(sm.a_q[st], sm.a_s[st], sm.w_raw[st], ks & 3u, wm, wn, lane, m_mask, acc);
    };
    mx4_s3_loop(k_steps, issue, comp);
}

#define DS41_MX4_GUQ_DEF(NAME, THR, MBLK, BM, BN, ER, EC, NB, SMEM_DECL, KFN)                      \
    extern "C" __global__ __launch_bounds__(THR, MBLK) void NAME(                                  \
        const u8* xq, const u8* xs, const u8* wg, const u8* wu, const u32* o, const u32* p,        \
        const u32* tm, void* out, void* out_s, u32 n, u32 k, u32 s, u32 r, float lim) {            \
        SMEM_DECL;                                                                                 \
        mx4_gu_q_exec<BM, BN, ER, EC, NB>(                                                         \
            wg, wu, o, p, tm, out, out_s, n, k, s, r, lim, sm,                                     \
            [&](const Mx4GuTile& tile, u32 tid, u32 wm, u32 wn, u32 lane, u32 m_mask,              \
                float acc[4][4][4]) {                                                              \
                KFN(xq, xs, k, tile, tid, wm, wn, lane, m_mask, sm, acc);                          \
            });                                                                                    \
    }

#define DS41_MX4_DMRES_DEF(NAME, OF, SQ)                                                           \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS) void NAME(      \
        const u8* xq, const u8* xs, const u8* w, const void* gates, const u32* o, const u32* p,    \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 wo, u32 r, u32 gb, u32 tk,              \
        const void* bias, u32 bmode) {                                                             \
        (void)tm;                                                                                  \
        __shared__ mx4_smem_res sm;                                                                \
        mx4_dm_res_body<OF, SQ>(xq, xs, w, gates, o, p, out, n, k, s, wo, r, gb, tk, bias, bmode,  \
                                sm);                                                               \
    }

DS41_MX4_GUQ_DEF(ds41_mx4_guq_bm256, DS41_MX4_THREADS, DS41_MX4_MIN_BLOCKS, 256u, 32u, 64u, 36u,
                 1u, __shared__ mx4_smem_gu256 sm, mx4_gu_q_bm256_k)
DS41_MX4_GUQ_DEF(ds41_mx4_guq_bn96, DS41_MX4_THREADS_96, DS41_MX4_MIN_BLK_96, 128u, 96u, 32u, 100u,
                 3u,
                 extern __shared__ uint4 raw_smem[];
                 auto& sm = *reinterpret_cast<mx4_smem_gu96*>(raw_smem),
                 mx4_gu_q_bn96_k)
DS41_MX4_GUQ_DEF(ds41_mx4_guq_bn96s3, DS41_MX4_THREADS_96, DS41_MX4_MIN_BLK_96, 128u, 96u, 32u,
                 100u, 3u,
                 extern __shared__ uint4 raw_smem[];
                 auto& sm = *reinterpret_cast<mx4_smem_gu96_s3*>(raw_smem),
                 mx4_gu_q_bn96_s3_k)
#else
#define DS41_MX4_DMRES_DEF(NAME, OF, SQ)                                                           \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const void*, const u32*,      \
                                    const u32*, const u32*, void*, u32, u32, u32, u32, u32, u32,   \
                                    u32, const void*, u32) {}
extern "C" __global__ void ds41_mx4_guq_bm256(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, void*, void*,
    u32, u32, u32, u32, float) {}
extern "C" __global__ void ds41_mx4_guq_bn96(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, void*, void*,
    u32, u32, u32, u32, float) {}
extern "C" __global__ void ds41_mx4_guq_bn96s3(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, void*, void*,
    u32, u32, u32, u32, float) {}
#endif

DS41_MX4_DMRES_DEF(ds41_mx4_dmres_bf16, false, false)
DS41_MX4_DMRES_DEF(ds41_mx4_dmres_f32, true, false)
DS41_MX4_DMRES_DEF(ds41_mx4_dmres_sq_bf16, false, true)
DS41_MX4_DMRES_DEF(ds41_mx4_dmres_sq_f32, true, true)

#endif

