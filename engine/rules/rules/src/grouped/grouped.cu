#include <tessera/1/core>
#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef PBF16_THREADS
#define PBF16_THREADS 256
#endif
#ifndef PBF16_SCATTER_THREADS
#define PBF16_SCATTER_THREADS 32
#endif
#ifndef PBF16_MIN_BLOCKS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define PBF16_MIN_BLOCKS 1
#else
#define PBF16_MIN_BLOCKS 2
#endif
#endif
#ifndef PBF16_HIST_MIN_BLOCKS
#define PBF16_HIST_MIN_BLOCKS 2
#endif
#ifndef PBF16_PREFIX_MIN_BLOCKS
#define PBF16_PREFIX_MIN_BLOCKS 1
#endif
#ifndef PBF16_SCATTER_MIN_BLOCKS
#define PBF16_SCATTER_MIN_BLOCKS 4
#endif
#ifndef CALIB_SYRK_MIN_BLOCKS
#define CALIB_SYRK_MIN_BLOCKS 2
#endif
#ifndef PBF16_GM
#define PBF16_GM 8u
#endif
constexpr u32 CALIB_MAX_EXPERTS = 1024u;
constexpr u32 CALIB_TILE = 128u;
constexpr u32 CALIB_BK = 32u;
constexpr u32 CALIB_SYRK_STRIDE = CALIB_TILE + 8u;

static __device__ __forceinline__ u32 calib_pack2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}

static __device__ __forceinline__ float calib_silu(float v) {
    return v / (1.0f + expf(-v));
}

static __device__ __forceinline__ void calib_mma(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

static __device__ __forceinline__ void calib_decode_triu_raw(u32 tidx, u32 blocks, u32& br, u32& bc) {
    u64 b2 = 2ull * blocks + 1ull, disc = b2 * b2 - 8ull * tidx;
    u64 root = static_cast<u64>(sqrt(static_cast<double>(disc)));
    while ((root + 1ull) * (root + 1ull) <= disc) root++;
    while (root * root > disc) root--;
    br = static_cast<u32>((b2 - root) >> 1);
    u64 start = (static_cast<u64>(br) * (2ull * blocks + 1ull - br)) >> 1;
    while (start > tidx) { br--; start = (static_cast<u64>(br) * (2ull * blocks + 1ull - br)) >> 1; }
    bc = br + static_cast<u32>(tidx - start);
}

static __device__ __forceinline__ u32 calib_decode_triu(u32 tidx, u32 blocks, u32& br, u32& bc) {
    if ((blocks & 7u) == 0u) {
        u32 g_cnt = blocks >> 3, rem = tidx, sr = 0u;
        while (sr + 1u < g_cnt) {
            u32 row_tiles = 36u + 64u * (g_cnt - 1u - sr);
            if (rem < row_tiles) break;
            rem -= row_tiles; sr++;
        }
        if (rem < 36u) {
            u32 lr, lc; calib_decode_triu_raw(rem, 8u, lr, lc);
            br = (sr << 3) + lr; bc = (sr << 3) + lc;
        } else {
            rem -= 36u; u32 sc = sr + 1u + (rem >> 6), loc = rem & 63u;
            br = (sr << 3) + (loc >> 3); bc = (sc << 3) + (loc & 7u);
        }
        return static_cast<u32>((u64(br) * (2ull * blocks + 1ull - br)) >> 1) + (bc - br);
    }
    calib_decode_triu_raw(tidx, blocks, br, bc);
    return tidx;
}

// Pass 1: per-block expert histogram with no global atomics.
extern "C" __global__ __launch_bounds__(PBF16_THREADS, PBF16_HIST_MIN_BLOCKS) void calib_sort_hist(
    const u32* ids, u32* block_hist, u32 total_picks, u32 experts, u32 first, u32 num_blocks) {
    __shared__ u32 sm[CALIB_MAX_EXPERTS];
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

// Pass 2: deterministic prefix sums, counts, and M-tile table.
extern "C" __global__ __launch_bounds__(PBF16_THREADS, PBF16_PREFIX_MIN_BLOCKS) void calib_sort_prefix(
    const u32* block_hist, u32* block_off, u32* offsets, long long* total_counts, u32* tile_meta,
    u32 experts, u32 num_blocks, u32 tile_m) {
    __shared__ u32 ec[CALIB_MAX_EXPERTS];
    u32 tid = threadIdx.x;
    for (u32 e = tid; e < experts; e += blockDim.x) {
        u32 sum = 0u;
        for (u32 b = 0u; b < num_blocks; b++) {
            u64 at = u64(b) * experts + e;
            block_off[at] = sum;
            sum += block_hist[at];
        }
        ec[e] = sum;
        if (total_counts != nullptr) total_counts[e] += static_cast<long long>(sum);
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 cur = 0u;
        u32 tiles = 0u;
        for (u32 e = 0u; e < experts; e++) {
            offsets[e] = cur;
            u32 n = ec[e];
            cur += n;
            if (tile_meta != nullptr && n > 0u && tile_m > 0u) {
                for (u32 m0 = 0u; m0 < n; m0 += tile_m) {
                    tile_meta[1u + 2u * tiles] = e;
                    tile_meta[2u + 2u * tiles] = m0;
                    tiles++;
                }
            }
        }
        offsets[experts] = cur;
        if (tile_meta != nullptr) tile_meta[0] = tiles;
    }
}

// Pass 3: stable per-block scatter into sorted pick permutation.
extern "C" __global__ __launch_bounds__(PBF16_SCATTER_THREADS, PBF16_SCATTER_MIN_BLOCKS) void calib_sort_scatter(
    const u32* ids, const u32* block_off, const u32* offsets, u32* perm, u32 total_picks,
    u32 experts, u32 first, u32 num_blocks) {
    __shared__ u32 cur[CALIB_MAX_EXPERTS];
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

static __device__ __forceinline__ uint4 calib_bf16_u4_to_tile(uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return v;
#else
    return make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}
static __device__ __forceinline__ void calib_cp_raw16_partial(void* dst, const void* src, u32 n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(src), "r"(n) : "memory");
#else
    u8* d = static_cast<u8*>(dst); const u8* s = static_cast<const u8*>(src);
    for (u32 i = 0u; i < 16u; i++) d[i] = i < n ? s[i] : 0u;
#endif
}

struct alignas(16) syrk_smem {
    u16 a[2][CALIB_BK][CALIB_SYRK_STRIDE];
    u16 b[2][CALIB_BK][CALIB_SYRK_STRIDE];
    u32 rows[2][CALIB_BK];
};

static __device__ __forceinline__ void syrk_fill_rows(
    const u32* perm, u32 start, u32 n_tok, u32 t0, u32 repeat, u32 shift, u32 dst_rows[CALIB_BK]) {
    u32 tid = threadIdx.x;
    if (tid < CALIB_BK) {
        u32 t = t0 + tid, r = 0xFFFFFFFFu;
        if (t < n_tok) {
            if (perm == nullptr) r = t;
            else { u32 p = perm[start + t]; r = shift < 32u ? (p >> shift) : (p / repeat); }
        }
        dst_rows[tid] = r;
    }
}

template <bool X_F32, bool ASYNC = true>
static __device__ __forceinline__ void calib_load8_bf16(
    const void* x_ptr, u32 row, u32 stride, u32 col_off, u16* dp) {
    if (row != 0xFFFFFFFFu) {
        u64 off = u64(row) * stride + col_off;
        if constexpr (X_F32) {
            const float* fp = static_cast<const float*>(x_ptr) + off;
            float4 f0 = *reinterpret_cast<const float4*>(fp), f1 = *reinterpret_cast<const float4*>(fp + 4u);
            *reinterpret_cast<uint4*>(dp) = make_uint4(
                calib_pack2(f0.x, f0.y), calib_pack2(f0.z, f0.w),
                calib_pack2(f1.x, f1.y), calib_pack2(f1.z, f1.w));
        } else if constexpr (ASYNC) {
            matmul::cp16_bf16(dp, static_cast<const u16*>(x_ptr) + off, true);
        } else {
            *reinterpret_cast<uint4*>(dp) =
                calib_bf16_u4_to_tile(*reinterpret_cast<const uint4*>(static_cast<const u16*>(x_ptr) + off));
        }
    } else {
        *reinterpret_cast<uint4*>(dp) = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool X_F32>
static __device__ __forceinline__ void syrk_load_panel(
    const void* x_ptr, const u32 src_rows[CALIB_BK], u32 col0, u32 dim,
    u16 dst[CALIB_BK][CALIB_SYRK_STRIDE]) {
    u32 tid = threadIdx.x;
    u32 row_sub = tid >> 4;
    u32 col_u4 = (tid & 15u) << 3;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 lt = row_sub + (p << 4);
        calib_load8_bf16<X_F32>(x_ptr, src_rows[lt], dim, col0 + col_u4, &dst[lt][col_u4]);
    }
}

template <bool X_F32>
static __device__ __forceinline__ void syrk_body(
    const void* x_ptr, const u32* perm, const u32* offsets, float* acc_buf, u32 total_rows, u32 dim,
    u32 repeat, u32 full_out, syrk_smem& sm) {
    u32 blocks = dim >> 7;
    u32 total_tiles = (blocks * (blocks + 1u)) >> 1;
    u32 tidx = blockIdx.x;
    u32 e = blockIdx.y;
    if (tidx >= total_tiles) return;
    u32 start = offsets != nullptr ? offsets[e] : 0u;
    u32 n_tok = offsets != nullptr ? (offsets[e + 1u] - start) : total_rows;
    if (n_tok == 0u) return;
    u32 br, bc;
    u32 canon_tidx = calib_decode_triu(tidx, blocks, br, bc);
    u32 row0 = br << 7;
    u32 col0 = bc << 7;
    bool diag = (br == bc);
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u) ? static_cast<u32>(__ffs(repeat) - 1)
                                                                : 32u;

    float acc[2][8][4] = {};

    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    u32 wm = warp >> 1, wn = warp & 1u, g = lane >> 2, t4 = lane & 3u;
    u32 a_ld_r = ((lane >> 4) << 3) + (lane & 7u), a_ld_c = ((lane >> 3) & 1u) << 3;
    u32 b_ld_r = lane & 15u, b_ld_c = (lane >> 4) << 3;

    u32 stage = 0u;
    syrk_fill_rows(perm, start, n_tok, 0u, repeat, shift, sm.rows[0]);
    prim::block_sync();
    syrk_load_panel<X_F32>(x_ptr, sm.rows[0], row0, dim, sm.a[0]);
    if (!diag) syrk_load_panel<X_F32>(x_ptr, sm.rows[0], col0, dim, sm.b[0]);
    if constexpr (!X_F32) matmul::cp_commit();
    if (CALIB_BK < n_tok) syrk_fill_rows(perm, start, n_tok, CALIB_BK, repeat, shift, sm.rows[1]);
    if constexpr (!X_F32) matmul::cp_wait0();
    prim::block_sync();

    for (u32 t0 = 0u; t0 < n_tok; t0 += CALIB_BK) {
        u32 next_stage = stage ^ 1u;
        bool has_next = (t0 + CALIB_BK < n_tok);
        if (has_next) {
            syrk_load_panel<X_F32>(x_ptr, sm.rows[next_stage], row0, dim, sm.a[next_stage]);
            if (!diag) syrk_load_panel<X_F32>(x_ptr, sm.rows[next_stage], col0, dim, sm.b[next_stage]);
            if constexpr (!X_F32) matmul::cp_commit();
        }
        const u16 (*sa)[CALIB_SYRK_STRIDE] = sm.a[stage];
        const u16 (*sb)[CALIB_SYRK_STRIDE] = diag ? sm.a[stage] : sm.b[stage];
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 kb = ks << 4, a_frag[2][4];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                mma::ldmatrix_x4_trans(a_frag[mi], &sa[kb + a_ld_r][(wm << 5) + (mi << 4) + a_ld_c]);
            }
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ni += 2u) {
                u32 bf[4];
                mma::ldmatrix_x4_trans(bf, &sb[kb + b_ld_r][(wn << 6) + (ni << 3) + b_ld_c]);
                u32 b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
                calib_mma(acc[0][ni], a_frag[0], b0);
                calib_mma(acc[1][ni], a_frag[1], b0);
                calib_mma(acc[0][ni + 1u], a_frag[0], b1);
                calib_mma(acc[1][ni + 1u], a_frag[1], b1);
            }
        }
        if (t0 + 2u * CALIB_BK < n_tok) {
            syrk_fill_rows(perm, start, n_tok, t0 + 2u * CALIB_BK, repeat, shift, sm.rows[stage]);
        }
        if (has_next) {
            if constexpr (!X_F32) matmul::cp_wait0();
            prim::block_sync();
        }
        stage = next_stage;
    }

    if (full_out == 0u) {
        float* tile_dst = acc_buf + (u64(e) * total_tiles + canon_tidx) * (CALIB_TILE * CALIB_TILE);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 r = (wm << 5) + (mi << 4) + g;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ni++) {
                u32 c = (wn << 6) + (ni << 3) + (t4 << 1);
                float2* p0 = reinterpret_cast<float2*>(tile_dst + u64(r) * CALIB_TILE + c);
                float2* p1 = reinterpret_cast<float2*>(tile_dst + u64(r + 8u) * CALIB_TILE + c);
                float2 d0 = *p0, d1 = *p1;
                d0.x += acc[mi][ni][0]; d0.y += acc[mi][ni][1];
                d1.x += acc[mi][ni][2]; d1.y += acc[mi][ni][3];
                *p0 = d0; *p1 = d1;
            }
        }
    } else {
        float* mat = acc_buf + u64(e) * dim * dim;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 gr0 = row0 + (wm << 5) + (mi << 4) + g, gr1 = gr0 + 8u;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ni++) {
                u32 gc0 = col0 + (wn << 6) + (ni << 3) + (t4 << 1), gc1 = gc0 + 1u;
                mat[u64(gr0) * dim + gc0] += acc[mi][ni][0]; mat[u64(gr0) * dim + gc1] += acc[mi][ni][1];
                mat[u64(gr1) * dim + gc0] += acc[mi][ni][2]; mat[u64(gr1) * dim + gc1] += acc[mi][ni][3];
                if (!diag) {
                    mat[u64(gc0) * dim + gr0] += acc[mi][ni][0]; mat[u64(gc1) * dim + gr0] += acc[mi][ni][1];
                    mat[u64(gc0) * dim + gr1] += acc[mi][ni][2]; mat[u64(gc1) * dim + gr1] += acc[mi][ni][3];
                }
            }
        }
    }
}

// Grouped upper-triangle SYRK over BF16 inputs.
extern "C" __global__ __launch_bounds__(PBF16_THREADS, CALIB_SYRK_MIN_BLOCKS) void calib_syrk_bf16(
    const u16* x, const u32* perm, const u32* offsets, float* acc_buf, u32 total_rows, u32 dim,
    u32 repeat, u32 full_out) {
    __shared__ syrk_smem sm;
    syrk_body<false>(x, perm, offsets, acc_buf, total_rows, dim, repeat, full_out, sm);
}

// Grouped upper-triangle SYRK over F32 inputs rounded to BF16.
extern "C" __global__ __launch_bounds__(PBF16_THREADS, CALIB_SYRK_MIN_BLOCKS) void calib_syrk_f32(
    const float* x, const u32* perm, const u32* offsets, float* acc_buf, u32 total_rows, u32 dim,
    u32 repeat, u32 full_out) {
    __shared__ syrk_smem sm;
    syrk_body<true>(x, perm, offsets, acc_buf, total_rows, dim, repeat, full_out, sm);
}

constexpr u32 CALIB_GEMM_STRIDE = CALIB_BK + 8u;
#if defined(PBF16_W_MXFP8) && defined(PBF16_MX8_TC) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PBF16_USE_MX8_TC 1
constexpr u32 PBF16_MX8_TC_SLAB = 2u, PBF16_MX8_TC_ROW_U32 = 24u;
#else
#define PBF16_USE_MX8_TC 0
#if defined(PBF16_W_MXFP8)
constexpr u32 PBF16_MX8_SLAB_BLKS = 8u, PBF16_MX8_ROW_U32 = 72u;
#endif
#endif

template <u32 BM>
struct alignas(16) gemm_smem {
#if PBF16_USE_MX8_TC
    u32 a_q[2][BM][16];
    u32 w_raw[2][CALIB_TILE][PBF16_MX8_TC_ROW_U32];
    u32 a_s[2][BM];
#elif defined(PBF16_W_MXFP8)
    u16 a[BM][CALIB_BK];
    u32 w_raw[CALIB_TILE][PBF16_MX8_ROW_U32];
#else
    u16 a[2][BM][CALIB_GEMM_STRIDE];
    u16 b[2][CALIB_TILE][CALIB_GEMM_STRIDE];
#endif
    u32 rows[BM];
};

#if !PBF16_USE_MX8_TC
template <bool X_F32, u32 BM>
static __device__ __forceinline__ void pbf16_load_x(
    const void* x_ptr, const u32 src_rows[BM], u32 k0, u32 k,
#if defined(PBF16_W_MXFP8)
    u16 dst[BM][CALIB_BK]
#else
    u16 dst[BM][CALIB_GEMM_STRIDE]
#endif
) {
    u32 r_base = threadIdx.x >> 2, c_raw = threadIdx.x & 3u, k_sub = c_raw << 3;
#pragma unroll
    for (u32 p = 0u; p < (BM >> 6); p++) {
        u32 lr = r_base + (p << 6);
#if defined(PBF16_W_MXFP8)
        calib_load8_bf16<X_F32, false>(x_ptr, src_rows[lr], k, k0 + k_sub, &dst[lr][(c_raw ^ ((lr >> 1) & 3u)) << 3]);
#else
        calib_load8_bf16<X_F32, true>(x_ptr, src_rows[lr], k, k0 + k_sub, &dst[lr][k_sub]);
#endif
    }
}
#endif
#if PBF16_USE_MX8_TC
static __device__ __forceinline__ u32 pbf16_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}
static __device__ __forceinline__ u32 pbf16_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
static __device__ __forceinline__ u32 pbf16_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv, __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv, __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}
static __device__ __forceinline__ u32 pbf16_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}
static __device__ __forceinline__ u32 pbf16_f4_umax(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}
template <bool X_F32>
static __device__ __forceinline__ u32 pbf16_quant16(const void* x_ptr, u64 off, bool ok, uint4& q) {
    if constexpr (X_F32) {
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
        if (ok) {
            const float* fp = static_cast<const float*>(x_ptr) + off;
            v0 = __ldg(reinterpret_cast<const float4*>(fp));
            v1 = __ldg(reinterpret_cast<const float4*>(fp + 4u));
            v2 = __ldg(reinterpret_cast<const float4*>(fp + 8u));
            v3 = __ldg(reinterpret_cast<const float4*>(fp + 12u));
        }
        u32 uam = max(max(pbf16_f4_umax(v0), pbf16_f4_umax(v1)), max(pbf16_f4_umax(v2), pbf16_f4_umax(v3)));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1));
        if (!ok) { q = make_uint4(0u, 0u, 0u, 0u); return 127u; }
        float inv = 1.0f;
        u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(pbf16_f4_e4m3(v0, inv), pbf16_f4_e4m3(v1, inv),
                       pbf16_f4_e4m3(v2, inv), pbf16_f4_e4m3(v3, inv));
        return sc;
    } else {
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = h0;
        if (ok) {
            const u16* bp = static_cast<const u16*>(x_ptr) + off;
            h0 = __ldg(reinterpret_cast<const uint4*>(bp));
            h1 = __ldg(reinterpret_cast<const uint4*>(bp + 8u));
        }
        u32 m0 = pbf16_bmax_nan(pbf16_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                                pbf16_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
        u32 m1 = pbf16_bmax_nan(pbf16_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                                pbf16_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
        u32 m2 = pbf16_bmax_nan(m0, m1);
        u32 uam = max(m2 & 0xFFFFu, m2 >> 16u);
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1));
        if (!ok) { q = make_uint4(0u, 0u, 0u, 0u); return 127u; }
        float inv = 1.0f;
        u32 sc = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(pbf16_bf4_e4m3(h0.x, h0.y, inv), pbf16_bf4_e4m3(h0.z, h0.w, inv),
                       pbf16_bf4_e4m3(h1.x, h1.y, inv), pbf16_bf4_e4m3(h1.z, h1.w, inv));
        return sc;
    }
}
// Quantize 64-K tile of gathered activations to MXFP8.
template <bool X_F32, u32 BM>
static __device__ __forceinline__ void pbf16_quant_x(
    const void* x_ptr, const u32 src_rows[BM], u32 kb, u32 nb, u32 k,
    u32 a_q[BM][16], u32 a_s[BM]) {
    u32 tid = threadIdx.x;
    if constexpr (BM == 64u) {
        u32 r = tid >> 2u, bk = (tid >> 1u) & 1u, sub = tid & 1u, sr = src_rows[r];
        bool ok = (sr != 0xFFFFFFFFu) && (bk < nb);
        u64 off = ok ? (u64(sr) * k + u64(((kb + bk) << 5u) + (sub << 4u))) : 0ull;
        uint4 q;
        u32 sc = pbf16_quant16<X_F32>(x_ptr, off, ok, q);
        *reinterpret_cast<uint4*>(&a_q[r][pbf16_swiz16(r, (bk << 1u) | sub)]) = q;
        u32 sc_hi = __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
        if ((tid & 3u) == 0u) a_s[r] = (sc & 0xFFu) | ((sc_hi & 0xFFu) << 8u);
    } else {
        u32 r = tid >> 1u, sub = tid & 1u, sr = src_rows[r];
        bool r_ok = (sr != 0xFFFFFFFFu);
        u64 row_off = r_ok ? (u64(sr) * k + u64((kb << 5u) + (sub << 4u))) : 0ull;
        uint4 q0, q1;
        u32 sc0 = pbf16_quant16<X_F32>(x_ptr, row_off, r_ok, q0);
        *reinterpret_cast<uint4*>(&a_q[r][pbf16_swiz16(r, sub)]) = q0;
        u32 sc1 = pbf16_quant16<X_F32>(x_ptr, row_off + 32ull, r_ok && (nb > 1u), q1);
        *reinterpret_cast<uint4*>(&a_q[r][pbf16_swiz16(r, 2u | sub)]) = q1;
        if (sub == 0u) a_s[r] = (sc0 & 0xFFu) | ((sc1 & 0xFFu) << 8u);
    }
}
template <u32 MI, bool FUSED, u32 BM>
static __device__ __forceinline__ void pbf16_mx8_tc_k64(
    const u32 a_q[BM][16], const u32 a_s[BM],
    const u32 w_raw[CALIB_TILE][PBF16_MX8_TC_ROW_U32],
    u32 nb, u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane,
    bool mi1_active, float acc[MI][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 sb = 0u; sb < 2u; sb++) {
        if (sb >= nb) break;
        u32 a_frag[MI][4], sa[MI], sb_off = sb * 33u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) {
            u32 m_base = (wm * MI + mi) << 4u, r0 = m_base + a_ld_r;
            mma::ldmatrix_x4(a_frag[mi], &a_q[r0][pbf16_swiz16(r0, (sb << 1u) | half_c)]);
            u32 sp = a_s[m_base + sa_off];
            sa[mi] = (sb == 0u) ? (sp & 0xFFu) : ((sp >> 8u) & 0xFFu);
        }
#pragma unroll
        for (u32 ni = 0u; ni < 8u; ni++) {
            u32 c0 = FUSED ? (((ni >> 2u) << 6u) + (wn << 5u) + ((ni & 3u) << 3u)) : ((wn << 6u) + (ni << 3u));
            u32 wr = c0 + g, hi_w = (FUSED && wr >= 64u) ? 1u : 0u;
            u32 rem_w = (((hi_w ? (rem_pack >> 8u) : rem_pack) & 15u) + (wr - (hi_w << 6u)) * (rem_pack >> 16u) + kt_slab) & 15u;
            u32 bo = rem_w + sb_off;
            u32 sb_w = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
            u32 qo = bo + 1u, w0 = (qo >> 2u) + t, sh = (qo & 3u) << 3u;
            u32 b[2];
            b[0] = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
            b[1] = sh ? __funnelshift_r(w_raw[wr][w0 + 4u], w_raw[wr][w0 + 5u], sh) : w_raw[wr][w0 + 4u];
#pragma unroll
            for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) {
                mma::mma_mx8(acc[mi][ni], a_frag[mi], b, sa[mi], sb_w);
            }
        }
    }
}
#elif defined(PBF16_W_MXFP8)
static __device__ __forceinline__ float pbf16_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
}
static __device__ __forceinline__ u32 pbf16_mx8_pair(u32 q, float sc) {
    float2 v = mma::e4m3x2_to_f32x2(q);
    return calib_pack2(v.x * sc, v.y * sc);
}
// Dequantizes one MXFP8 block into two k16 MMA fragments.
static __device__ __forceinline__ void pbf16_mx8_b_frag_k32(
    const u32* sm_row, u32 rem, u32 t4_off, u32 b0[2], u32 b1[2]) {
    float sc = pbf16_e8m0((sm_row[rem >> 2] >> ((rem & 3u) << 3)) & 0xFFu);
    u32 qo = rem + 1u + t4_off, wi = qo >> 2, sh = (qo & 3u) << 3;
    auto pair = [&](u32 o) {
        u32 w = sm_row[wi + o];
        return pbf16_mx8_pair(sh == 24u ? __funnelshift_r(w, sm_row[wi + o + 1u], 24u) : (w >> sh), sc);
    };
    b0[0] = pair(0u); b0[1] = pair(2u); b1[0] = pair(4u); b1[1] = pair(6u);
}
#endif
#if defined(PBF16_W_MXFP8)
constexpr u32 PBF16_MX8_W_SLAB = PBF16_USE_MX8_TC ? 2u : 8u;
constexpr u32 PBF16_MX8_W_U32 = PBF16_USE_MX8_TC ? 24u : 72u;
// Coalesced async MXFP8 weight slab loader.
struct pbf16_w_loader {
    const u8 *w0, *w1;
    u64 rb;
#if PBF16_USE_MX8_TC
    u32 wrc;
#endif
    bool fused, has_hi;
    __device__ __forceinline__ void init(const u8* a, const u8* b, u64 s, bool f, bool h) {
        w0 = a; w1 = b; rb = s; fused = f; has_hi = h;
#if PBF16_USE_MX8_TC
        u32 i0 = threadIdx.x, wr0 = i0 / 6u, c0 = i0 - wr0 * 6u;
        u32 i1 = i0 + 256u, wr1 = i1 / 6u, c1 = i1 - wr1 * 6u;
        u32 i2 = i0 + 512u, wr2 = i2 / 6u, c2 = i2 - wr2 * 6u;
        wrc = wr0 | (c0 << 7u) | (wr1 << 10u) | (c1 << 17u) | (wr2 << 20u) | (c2 << 27u);
#endif
    }
    __device__ __forceinline__ void cp_chunk(
        u32 wr, u32 c, u64 bo, u32 slab_bytes, bool last_slab,
        u32 dst[CALIB_TILE][PBF16_MX8_W_U32]) const {
        const u8* bp = ((fused && wr >= 64u) ? (w1 + u64(wr - 64u) * rb) : (w0 + u64(wr) * rb)) + bo;
        u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
        u32 tot = rem + slab_bytes, n_ch = (tot + 15u) >> 4u;
        if (c < n_ch) {
            const u8* src = (bp - rem) + (c << 4u);
            if (last_slab && c + 1u == n_ch) calib_cp_raw16_partial(&dst[wr][c << 2u], src, tot - (c << 4u));
            else matmul::cp16(&dst[wr][c << 2u], src, true);
        }
    }
    __device__ __forceinline__ void load(u32 kb, u32 k_blks, u32 dst[CALIB_TILE][PBF16_MX8_W_U32]) const {
        u32 rem_blks = k_blks - kb, slab_bytes = min(PBF16_MX8_W_SLAB, rem_blks) * 33u;
        bool last_slab = rem_blks <= PBF16_MX8_W_SLAB;
        u64 bo = u64(kb) * 33ull;
#if PBF16_USE_MX8_TC
        cp_chunk(wrc & 127u, (wrc >> 7u) & 7u, bo, slab_bytes, last_slab, dst);
        u32 wr1 = (wrc >> 10u) & 127u;
        if (has_hi || wr1 < 64u) cp_chunk(wr1, (wrc >> 17u) & 7u, bo, slab_bytes, last_slab, dst);
        if (has_hi) cp_chunk((wrc >> 20u) & 127u, (wrc >> 27u) & 7u, bo, slab_bytes, last_slab, dst);
#else
        u32 w_id = threadIdx.x >> 5, c = threadIdx.x & 31u, np = has_hi ? 16u : 8u;
#pragma unroll 1
        for (u32 p = 0u; p < np; p++) cp_chunk((p << 3) + w_id, c, bo, slab_bytes, last_slab, dst);
#endif
    }
};
#else
static __device__ __forceinline__ void pbf16_load_w(
    const u16* w0, const u16* w1, u32 k0, u32 k, bool fused, bool has_hi,
    u16 dst[CALIB_TILE][CALIB_GEMM_STRIDE]) {
    u32 r_base = threadIdx.x >> 2, k_sub = (threadIdx.x & 3u) << 3;
    matmul::cp16_bf16(&dst[r_base][k_sub], w0 + u64(r_base) * k + k0 + k_sub, true);
    if (has_hi) {
        const u16* p1 = fused ? (w1 + u64(r_base) * k) : (w0 + u64(r_base + 64u) * k);
        matmul::cp16_bf16(&dst[r_base + 64u][k_sub], p1 + k0 + k_sub, true);
    }
}
#endif
template <bool OUT_F32>
static __device__ __forceinline__ void pbf16_store2(void* out_ptr, u64 off, float v0, float v1) {
    if constexpr (OUT_F32) *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + off) = make_float2(v0, v1);
    else *reinterpret_cast<u32*>(static_cast<u16*>(out_ptr) + off) = mma::f32x2_to_bf16x2(v0, v1);
}
template <bool X_F32, bool OUT_F32, bool FUSED, u32 BM>
static __device__ __forceinline__ void pbf16_grouped_body(
    const void* x_ptr, const u16* w0, const u16* w1, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride, u32 w_off, u32 repeat,
    gemm_smem<BM>& sm) {
    if (repeat == 0u) {
        u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x, total_v4 = (u64(k) * n) >> (OUT_F32 ? 2u : 3u);
        if (idx < total_v4) reinterpret_cast<uint4*>(out_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    constexpr u32 MI = BM >> 6;
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x, gm = PBF16_GM;
    u32 mg = linear / (gm * n_tiles), rem = linear - mg * (gm * n_tiles);
    u32 gm_size = min(total_m - mg * gm, gm);
    u32 n_tile = rem / gm_size, m_tile = mg * gm + (rem - n_tile * gm_size);
    u32 e = tile_meta[1u + 2u * m_tile], m0 = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start, n0 = FUSED ? (n_tile << 6) : (n_tile << 7);
    bool has_hi = FUSED || (n0 + 64u < n);
#if defined(PBF16_W_MXFP8)
    u64 rb_mx = u64(k >> 5) * 33ull, w_shift = (u64(e) * stride + w_off + n0) * rb_mx;
    const u8* wb0 = reinterpret_cast<const u8*>(w0) + w_shift;
    const u8* wb1 = FUSED ? (reinterpret_cast<const u8*>(w1) + w_shift) : nullptr;
#else
    u64 w_shift = (u64(e) * stride + w_off + n0) * k;
    const u16* wb0 = w0 + w_shift, *wb1 = FUSED ? (w1 + w_shift) : nullptr;
#endif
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
#if PBF16_USE_MX8_TC
    bool mi1_active = (MI == 2u) && ((warp_m0 + 16u) < n_tok);
    pbf16_w_loader wld;
    wld.init(wb0, wb1, rb_mx, FUSED, has_hi);
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | ((FUSED ? static_cast<u32>(reinterpret_cast<u64>(wb1) & 15ull) : 0u) << 8)
        | (static_cast<u32>(rb_mx & 15ull) << 16);
    u32 k_blks = k >> 5, stage = 0u;
    wld.load(0u, k_blks, sm.w_raw[0]);
    matmul::cp_commit();
    pbf16_quant_x<X_F32, BM>(x_ptr, sm.rows, 0u, min(PBF16_MX8_TC_SLAB, k_blks), k, sm.a_q[0], sm.a_s[0]);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 kb = 0u; kb < k_blks; kb += PBF16_MX8_TC_SLAB) {
        u32 next = stage ^ 1u, nb = min(PBF16_MX8_TC_SLAB, k_blks - kb);
        bool has_next = (kb + PBF16_MX8_TC_SLAB < k_blks);
        if (has_next) {
            wld.load(kb + PBF16_MX8_TC_SLAB, k_blks, sm.w_raw[next]);
            matmul::cp_commit();
        }
        if (warp_active) {
            pbf16_mx8_tc_k64<MI, FUSED, BM>(
                sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage],
                nb, kb & 15u, rem_pack, wm, wn, lane, mi1_active, acc);
        }
        if (has_next) {
            u32 nxt_kb = kb + PBF16_MX8_TC_SLAB;
            pbf16_quant_x<X_F32, BM>(
                x_ptr, sm.rows, nxt_kb, min(PBF16_MX8_TC_SLAB, k_blks - nxt_kb), k, sm.a_q[next], sm.a_s[next]);
            matmul::cp_wait0();
            prim::block_sync();
        }
        stage = next;
    }
#elif defined(PBF16_W_MXFP8)
    u32 a_ld_r = lane & 15u;
    bool mi1_active = (MI == 2u) && ((warp_m0 + 16u) < n_tok);
    pbf16_w_loader wld;
    wld.init(wb0, wb1, rb_mx, FUSED, has_hi);
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | ((FUSED ? static_cast<u32>(reinterpret_cast<u64>(wb1) & 15ull) : 0u) << 8)
        | (static_cast<u32>(rb_mx & 15ull) << 16), half_c = lane >> 4;
    u32 k_blks = k >> 5;
    for (u32 kb = 0u; kb < k_blks; kb += PBF16_MX8_SLAB_BLKS) {
        if (kb > 0u) prim::block_sync();
        wld.load(kb, k_blks, sm.w_raw); matmul::cp_commit();
        pbf16_load_x<X_F32, BM>(x_ptr, sm.rows, kb << 5, k, sm.a);
        matmul::cp_wait0(); prim::block_sync();
        u32 n_blk = min(PBF16_MX8_SLAB_BLKS, k_blks - kb), kt_slab = kb & 15u;
        for (u32 sb = 0u; sb < n_blk; sb++) {
            if (sb > 0u) { prim::block_sync(); pbf16_load_x<X_F32, BM>(x_ptr, sm.rows, (kb + sb) << 5, k, sm.a); prim::block_sync(); }
            if (warp_active) {
                u32 t4_off = (lane & 3u) << 1, a0[MI][4], a1[MI][4], sb_off = sb * 33u;
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) {
                    u32 r0 = ((wm * MI + mi) << 4) + a_ld_r, sw = (r0 >> 1) & 3u;
                    mma::ldmatrix_x4(a0[mi], &sm.a[r0][(half_c ^ sw) << 3]);
                    mma::ldmatrix_x4(a1[mi], &sm.a[r0][((2u | half_c) ^ sw) << 3]);
                }
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ni++) {
                    u32 c0 = FUSED ? (((ni >> 2) << 6) + (wn << 5) + ((ni & 3u) << 3)) : ((wn << 6) + (ni << 3));
                    u32 wr = c0 + (lane >> 2), hi_w = (FUSED && wr >= 64u) ? 1u : 0u, b0[2], b1[2];
                    u32 rem_w = (((hi_w ? (rem_pack >> 8) : rem_pack) & 15u) + (wr - (hi_w << 6)) * (rem_pack >> 16) + kt_slab) & 15u;
                    pbf16_mx8_b_frag_k32(sm.w_raw[wr], rem_w + sb_off, t4_off, b0, b1);
#pragma unroll
                    for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) { calib_mma(acc[mi][ni], a0[mi], b0); calib_mma(acc[mi][ni], a1[mi], b1); }
                }
            }
        }
    }
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    mma::Sm70Acc acc_q[MI == 1u ? 8u : 1u];
    if constexpr (MI == 1u) mma::sm70_zero<8u>(acc_q);
#endif
    u32 stage = 0u;
    pbf16_load_x<X_F32, BM>(x_ptr, sm.rows, 0u, k, sm.a[0]);
    pbf16_load_w(wb0, wb1, 0u, k, FUSED, has_hi, sm.b[0]);
    matmul::cp_commit(); matmul::cp_wait0(); prim::block_sync();
    for (u32 k0 = 0u; k0 < k; k0 += CALIB_BK) {
        u32 next_stage = stage ^ 1u;
        bool has_next = (k0 + CALIB_BK < k);
        if (has_next) { pbf16_load_x<X_F32, BM>(x_ptr, sm.rows, k0 + CALIB_BK, k, sm.a[next_stage]); pbf16_load_w(wb0, wb1, k0 + CALIB_BK, k, FUSED, has_hi, sm.b[next_stage]); matmul::cp_commit(); }
        if (warp_active) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            mma::sm70_u16_mma<MI, FUSED, CALIB_GEMM_STRIDE>(sm.a[stage], sm.b[stage], wm, wn, lane, acc_q, acc);
#else
            u32 a_ld_r = lane & 15u, a_ld_c = (lane >> 4) << 3;
            u32 b_ld_r = ((lane >> 4) << 3) + (lane & 7u), b_ld_c = ((lane >> 3) & 1u) << 3;
            bool mi1_active = (MI == 2u) && ((warp_m0 + 16u) < n_tok);
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 kb = ks << 4, a_frag[MI][4];
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active)
                    mma::ldmatrix_x4(a_frag[mi], &sm.a[stage][((wm * MI + mi) << 4) + a_ld_r][kb + a_ld_c]);
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ni += 2u) {
                    u32 c0 = FUSED ? (((ni >> 2) << 6) + (wn << 5) + ((ni & 3u) << 3)) : ((wn << 6) + (ni << 3)), bf[4];
                    mma::ldmatrix_x4(bf, &sm.b[stage][c0 + b_ld_r][kb + b_ld_c]);
                    u32 b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
#pragma unroll
                    for (u32 mi = 0u; mi < MI; mi++) if (mi == 0u || mi1_active) { calib_mma(acc[mi][ni], a_frag[mi], b0); calib_mma(acc[mi][ni + 1u], a_frag[mi], b1); }
                }
            }
#endif
        }
        if (has_next) { matmul::cp_wait0(); prim::block_sync(); }
        stage = next_stage;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if (warp_active) { if constexpr (MI == 1u) mma::sm70_flush<8u>(acc_q, acc[0], lane); }
#endif
#endif
    if (!warp_active) return;
    u32 g = lane >> 2, t4 = lane & 3u;
    auto emit_pair = [&](u32 pick, u32 col, float a0, float a1, float b0, float b1) {
        if constexpr (FUSED) pbf16_store2<OUT_F32>(out_ptr, u64(pick) * n + col, calib_silu(a0) * b0, calib_silu(a1) * b1);
        else pbf16_store2<OUT_F32>(out_ptr, u64(pick) * n + col, a0, a1);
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
#define PBF16_GEMM_DEF(NAME, XF, OF, BM)                                                           \
    extern "C" __global__ __launch_bounds__(PBF16_THREADS, PBF16_MIN_BLOCKS) void NAME(            \
        const void* x, const u16* w, const u32* o, const u32* p, const u32* tm, void* out, u32 n,  \
        u32 k, u32 s, u32 wo, u32 r) {                                                             \
        __shared__ gemm_smem<BM> sm;                                                               \
        pbf16_grouped_body<XF, OF, false, BM>(x, w, nullptr, o, p, tm, out, n, k, s, wo, r, sm);   \
    }
#define PBF16_GU_DEF(NAME, XF, OF, BM)                                                             \
    extern "C" __global__ __launch_bounds__(PBF16_THREADS, PBF16_MIN_BLOCKS) void NAME(            \
        const void* x, const u16* wg, const u16* wu, const u32* o, const u32* p, const u32* tm,    \
        void* out, u32 n, u32 k, u32 s, u32 r) {                                                   \
        __shared__ gemm_smem<BM> sm;                                                               \
        pbf16_grouped_body<XF, OF, true, BM>(x, wg, wu, o, p, tm, out, n, k, s, 0u, r, sm);        \
    }
PBF16_GEMM_DEF(pbf16_gemm_bf16_bf16, false, false, CALIB_TILE)
PBF16_GEMM_DEF(pbf16_gemm_bf16_f32, false, true, CALIB_TILE)
PBF16_GEMM_DEF(pbf16_gemm_f32_bf16, true, false, CALIB_TILE)
PBF16_GEMM_DEF(pbf16_gemm_f32_f32, true, true, CALIB_TILE)
PBF16_GEMM_DEF(pbf16_gemm_bm64_bf16_bf16, false, false, 64u)
PBF16_GEMM_DEF(pbf16_gemm_bm64_bf16_f32, false, true, 64u)
PBF16_GEMM_DEF(pbf16_gemm_bm64_f32_bf16, true, false, 64u)
PBF16_GEMM_DEF(pbf16_gemm_bm64_f32_f32, true, true, 64u)
PBF16_GU_DEF(pbf16_gu_bf16_bf16, false, false, CALIB_TILE)
PBF16_GU_DEF(pbf16_gu_bf16_f32, false, true, CALIB_TILE)
PBF16_GU_DEF(pbf16_gu_f32_bf16, true, false, CALIB_TILE)
PBF16_GU_DEF(pbf16_gu_f32_f32, true, true, CALIB_TILE)
PBF16_GU_DEF(pbf16_gu_bm64_bf16_bf16, false, false, 64u)
PBF16_GU_DEF(pbf16_gu_bm64_bf16_f32, false, true, 64u)
PBF16_GU_DEF(pbf16_gu_bm64_f32_bf16, true, false, 64u)
PBF16_GU_DEF(pbf16_gu_bm64_f32_f32, true, true, 64u)
#endif
