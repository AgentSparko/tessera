// Native ROCm wave32 WMMA Lightning Indexer kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#if defined(TESSERA_HIP) && (defined(__GFX11__) || defined(__GFX12__))
using namespace tessera;
#define IDX_THREADS 128u
#if defined(ROCM_IDX_WAVES)
#define ROCM_IDX_BOUNDS __launch_bounds__(IDX_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_IDX_WAVES, 16)))
#else
#define ROCM_IDX_BOUNDS __launch_bounds__(IDX_THREADS)
#endif
#if defined(ROCM_IDX_QT_WAVES)
#define ROCM_IDX_QT_BOUNDS __launch_bounds__(IDX_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_IDX_QT_WAVES, 16)))
#else
#define ROCM_IDX_QT_BOUNDS __launch_bounds__(IDX_THREADS)
#endif
namespace {
constexpr u32 IDX_SMALL_U16 = 11008u, IDX_WIDE_U16 = 32256u, IDX_QT_BK = 32u, IDX_QT_STRIDE = 136u;
TESSERA_FN float idx_neg_inf() { return __uint_as_float(0xFF800000u); }
TESSERA_FN float idx_xor16(float x) { u32 b = __float_as_uint(x); return __uint_as_float(__builtin_amdgcn_permlanex16(b, b, 0x76543210u, 0xfedcba98u, false, false)); }
TESSERA_FN u32 idx_e4m3_bf16(float lo, float hi) { return (__float_as_uint(lo) >> 16u) | (__float_as_uint(hi) & 0xFFFF0000u); }
TESSERA_FN u64 idx_kv_row(const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh) {
    if (sh == 0u) return u64(slot) * ctx + pos;
    if (sh == 32u) return u64(slot) * ctx + (pos % ctx);
    return (u64(pt[u64(slot) * ctx + (pos >> sh)] & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}
TESSERA_FN uint2 idx_load4_x(const mma::x_t* p) {
#if defined(X_BF16)
    return *reinterpret_cast<const uint2*>(p);
#else
    float4 v = *reinterpret_cast<const float4*>(p);
    return make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
#endif
}
template <u32 KV_FMT> TESSERA_FN uint4 idx_load8_k(const void* kp, u64 off) {
    if constexpr (KV_FMT == 0u) {
        uint2 r = *reinterpret_cast<const uint2*>(static_cast<const u8*>(kp) + off);
        float4 a = prim::from_e4m3x4(r.x), b = prim::from_e4m3x4(r.y);
        return make_uint4(idx_e4m3_bf16(a.x, a.y), idx_e4m3_bf16(a.z, a.w), idx_e4m3_bf16(b.x, b.y), idx_e4m3_bf16(b.z, b.w));
    } else if constexpr (KV_FMT == 1u) {
        return *reinterpret_cast<const uint4*>(static_cast<const u16*>(kp) + off);
    } else {
        const float* fp = static_cast<const float*>(kp) + off;
        return prim::pack_bf16x8(*reinterpret_cast<const float4*>(fp), *reinterpret_cast<const float4*>(fp + 4u));
    }
}
TESSERA_FN void idx_fill_neg(mma::y_t* out, u64 out_off, u64 j_begin, u64 j_end, u32 lane, u32 step) {
    float neg = idx_neg_inf();
    u64 j = j_begin;
    if (((out_off + j) & 3ull) == 0ull) {
        u64 j4_end = j_begin + ((j_end - j_begin) & ~3ull);
        float4 nv = make_float4(neg, neg, neg, neg);
        for (u64 p = j_begin + (u64(lane) << 2u); p < j4_end; p += u64(step) << 2u) mma::store_y4(out + out_off + p, nv);
        j = j4_end;
    }
    for (u64 p = j + lane; p < j_end; p += step) mma::store_y(out, out_off + p, neg);
}
template <u32 KV_FMT> TESSERA_FN void idx_load_keys(const void* kp, u16* sk, u32 slot, u32 ctx, u32 dim, u32 stride, u64 j0, u64 lim, u32 nkeys, const u32* pt, u32 sh, u32 tid, u32 nth) {
    u32 v8 = dim >> 3u, tot = nkeys * v8;
    for (u32 idx = tid; idx < tot; idx += nth) {
        u32 kr = idx / v8, c = idx % v8;
        u64 j = j0 + kr;
        *reinterpret_cast<uint4*>(sk + kr * stride + (c << 3u)) =
            (j < lim) ? idx_load8_k<KV_FMT>(kp, idx_kv_row(pt, slot, u32(j), ctx, sh) * dim + (u64(c) << 3u)) : make_uint4(0u, 0u, 0u, 0u);
    }
}
TESSERA_FN prim::wmma_f32 idx_wmma_dot(const u16* sq_row, const u16* sk_row, u32 dim, u32 koff) {
    prim::wmma_f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (u32 d0 = 0u; d0 < dim; d0 += 16u)
        acc = prim::mma_bf16(acc, *reinterpret_cast<const prim::wmma_bf16*>(sq_row + d0 + koff), *reinterpret_cast<const prim::wmma_bf16*>(sk_row + d0 + koff));
    return acc;
}
TESSERA_FN float idx_relu_sum(prim::wmma_f32 acc, const float* w, u32 half, float s) {
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) s = fmaf(fmaxf(acc[e], 0.0f), w[prim::wmma_row(half, e)], s);
    return s;
}
template <u32 BUF_U16> struct alignas(16) idx_row_smem { u16 buf[BUF_U16]; float w[128]; };
struct alignas(16) idx_qt_hdr { u64 j_begin, j_end; u32 max_to, n_groups, nr, grp_slot[16], grp_mask[16], grp_lim[16], row_to[16]; };
template <u32 Q_ROWS> struct alignas(16) idx_qt_smem { u16 q[Q_ROWS][IDX_QT_STRIDE], k[IDX_QT_BK][IDX_QT_STRIDE]; float w[Q_ROWS]; idx_qt_hdr h; };
template <u32 KV_FMT, u32 BUF_U16> TESSERA_FN void idx_row_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out,
    u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift, idx_row_smem<BUF_U16>& sm) {
    u32 row = blockIdx.y;
    u64 j_begin = u64(blockIdx.x) * tile_keys, j_end = min(j_begin + tile_keys, u64(out_keys));
    if (row >= rows || j_begin >= j_end) return;
    u32 tid = threadIdx.x, slot = slots[row];
    u64 to = (masked == 1u && positions[row] < live_keys) ? (u64(positions[row]) + 1ull) : u64(live_keys);
    u64 out_off = u64(row) * out_keys;
    float neg = idx_neg_inf();
    if (j_begin >= to) { idx_fill_neg(out, out_off, j_begin, j_end, tid, IDX_THREADS); return; }
    u32 h_pad = (heads < 16u) ? 16u : heads, stride = dim + 8u, q4_h = dim >> 2u;
    if (tid < h_pad) sm.w[tid] = (tid < heads) ? mma::load_o(weights, u64(row) * heads + tid) : 0.0f;
    u16 *sq = sm.buf, *sk_base = sm.buf + h_pad * stride;
    const mma::x_t* q_base = q + u64(row) * heads * dim;
    for (u32 idx = tid; idx < h_pad * q4_h; idx += IDX_THREADS) {
        u32 h = idx / q4_h, d = (idx % q4_h) << 2u;
        *reinterpret_cast<uint2*>(sq + h * stride + d) = (h < heads) ? idx_load4_x(q_base + u64(h) * dim + d) : make_uint2(0u, 0u);
    }
    prim::lds_barrier();
    u32 warp = tid >> 5u, lane = tid & 31u, col16 = lane & 15u, half = lane >> 4u, koff = prim::wmma_koff(lane);
    u16* sk = sk_base + warp * 16u * stride;
    for (u64 j0 = j_begin + (u64(warp) << 4u); j0 < j_end; j0 += 64ull) {
        if (j0 >= to) { if (lane < 16u && j0 + lane < j_end) mma::store_y(out, out_off + j0 + lane, neg); continue; }
        idx_load_keys<KV_FMT>(k_ptr, sk, slot, context, dim, stride, j0, to, 16u, page_table, page_shift, lane, 32u);
        prim::lds_wait();
        float score = 0.0f;
        for (u32 h0 = 0u; h0 < heads; h0 += 16u)
            score = idx_relu_sum(idx_wmma_dot(sq + (h0 + col16) * stride, sk + col16 * stride, dim, koff), sm.w + h0, half, score);
        score += idx_xor16(score);
        if (half == 0u && j0 + col16 < j_end) mma::store_y(out, out_off + j0 + col16, (j0 + col16 < to) ? score : neg);
    }
}
template <u32 BQ> TESSERA_FN bool idx_qt_init(idx_qt_hdr& h, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 masked, u32 tile_keys, u32 tid) {
    u64 r0 = u64(blockIdx.y) * BQ, j_begin = u64(blockIdx.x) * tile_keys, j_end = min(j_begin + tile_keys, u64(out_keys));
    if (r0 >= rows || j_begin >= j_end) return false;
    u32 nr = u32(min(u64(rows) - r0, u64(BQ)));
    if (tid == 0u) {
        u32 max_to = 0u, ng = 0u;
        for (u32 i = 0u; i < nr; i++) {
            u32 r = u32(r0) + i, s = slots[r], to = (masked == 1u && positions[r] < live_keys) ? (positions[r] + 1u) : live_keys, g = 0u;
            h.row_to[i] = to;
            if (to > max_to) max_to = to;
            for (; g < ng && h.grp_slot[g] != s; g++) {}
            if (g == ng) { h.grp_slot[ng] = s; h.grp_mask[ng] = 1u << i; h.grp_lim[ng++] = to; }
            else { h.grp_mask[g] |= 1u << i; if (to > h.grp_lim[g]) h.grp_lim[g] = to; }
        }
        h.max_to = max_to; h.n_groups = ng; h.j_begin = j_begin; h.j_end = j_end; h.nr = nr;
    }
    prim::lds_barrier();
    if (h.j_begin >= u64(h.max_to)) { for (u32 i = 0u; i < nr; i++) idx_fill_neg(out, (r0 + i) * out_keys, h.j_begin, h.j_end, tid, IDX_THREADS); return false; }
    return true;
}
template <u32 HEADS, u32 R_PER_WARP> TESSERA_FN void idx_qt_emit_small(prim::wmma_f32 acc, const float* w_base, const u32* row_to, mma::y_t* out, u32 out_keys, u32 r0, u32 ri0, u32 warp_mask, u64 jk, u64 j_end, u32 half) {
    float neg = idx_neg_inf();
#if defined(__GFX12__)
    constexpr u32 R_HALF = R_PER_WARP / 2u;
#pragma unroll
    for (u32 sr = 0u; sr < R_HALF; sr++) {
        u32 lr = half * R_HALF + sr;
        float s = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < HEADS; i++) s = fmaf(fmaxf(acc[sr * HEADS + i], 0.0f), w_base[prim::wmma_row(half, sr * HEADS + i)], s);
        if (((warp_mask >> lr) & 1u) && jk < j_end) mma::store_y(out, u64(r0 + ri0 + lr) * out_keys + jk, (jk < u64(row_to[ri0 + lr])) ? s : neg);
    }
#else
    constexpr u32 E_R = HEADS / 2u;
#pragma unroll
    for (u32 lr = 0u; lr < R_PER_WARP; lr++) {
        float s = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < E_R; i++) s = fmaf(fmaxf(acc[lr * E_R + i], 0.0f), w_base[prim::wmma_row(half, lr * E_R + i)], s);
        s += idx_xor16(s);
        if (half == 0u && ((warp_mask >> lr) & 1u) && jk < j_end) mma::store_y(out, u64(r0 + ri0 + lr) * out_keys + jk, (jk < u64(row_to[ri0 + lr])) ? s : neg);
    }
#endif
}
template <u32 KV_FMT, u32 HEADS> TESSERA_FN void idx_qt_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out,
    u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift, idx_qt_smem<(HEADS > 16u ? 4u * HEADS : 64u)>& sm) {
    constexpr u32 R_PER_WARP = (HEADS < 16u) ? (16u / HEADS) : 1u, BQ = 4u * R_PER_WARP, H_CHUNKS = (HEADS > 16u) ? (HEADS / 16u) : 1u, Q_ROWS = BQ * HEADS;
    u32 tid = threadIdx.x;
    if (!idx_qt_init<BQ>(sm.h, slots, positions, out, rows, out_keys, live_keys, masked, tile_keys, tid)) return;
    u32 r0 = blockIdx.y * BQ, nr = sm.h.nr, live_q = nr * HEADS;
    if (tid < Q_ROWS) sm.w[tid] = (tid / HEADS < nr) ? mma::load_o(weights, u64(r0 + tid / HEADS) * HEADS + (tid % HEADS)) : 0.0f;
    const mma::x_t* q_base = q + u64(r0) * HEADS * 128ull;
    for (u32 idx = tid; idx < Q_ROWS * 32u; idx += IDX_THREADS) {
        u32 qr = idx >> 5u, d = (idx & 31u) << 2u;
        *reinterpret_cast<uint2*>(&sm.q[qr][d]) = (qr < live_q) ? idx_load4_x(q_base + u64(qr) * 128ull + d) : make_uint2(0u, 0u);
    }
    prim::lds_barrier();
    u32 warp = tid >> 5u, lane = tid & 31u, col16 = lane & 15u, half = lane >> 4u, koff = prim::wmma_koff(lane), ri0 = warp * R_PER_WARP, w_base = warp * (16u * H_CHUNKS), rmask_all = (1u << R_PER_WARP) - 1u;
    float neg = idx_neg_inf();
    for (u32 pass = 0u; pass < sm.h.n_groups; pass++) {
        u32 cur_slot = sm.h.grp_slot[pass], warp_mask = (sm.h.grp_mask[pass] >> ri0) & rmask_all;
        u64 lim = sm.h.grp_lim[pass], j_end = sm.h.j_end, j_lim = min(lim, j_end), j0 = sm.h.j_begin;
        for (; j0 < j_lim; j0 += IDX_QT_BK) {
            idx_load_keys<KV_FMT>(k_ptr, &sm.k[0][0], cur_slot, context, 128u, IDX_QT_STRIDE, j0, lim, IDX_QT_BK, page_table, page_shift, tid, IDX_THREADS);
            prim::lds_barrier();
            if (warp_mask != 0u) {
                if constexpr (HEADS < 16u) {
                    idx_qt_emit_small<HEADS, R_PER_WARP>(idx_wmma_dot(&sm.q[w_base + col16][0], &sm.k[col16][0], 128u, koff), sm.w + w_base, sm.h.row_to, out, out_keys, r0, ri0, warp_mask, j0 + col16, j_end, half);
                    idx_qt_emit_small<HEADS, R_PER_WARP>(idx_wmma_dot(&sm.q[w_base + col16][0], &sm.k[16u + col16][0], 128u, koff), sm.w + w_base, sm.h.row_to, out, out_keys, r0, ri0, warp_mask, j0 + 16ull + col16, j_end, half);
                } else {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (u32 hc = 0u; hc < H_CHUNKS; hc++) {
                        u32 hb = w_base + hc * 16u;
                        s0 = idx_relu_sum(idx_wmma_dot(&sm.q[hb + col16][0], &sm.k[col16][0], 128u, koff), sm.w + hb, half, s0);
                        s1 = idx_relu_sum(idx_wmma_dot(&sm.q[hb + col16][0], &sm.k[16u + col16][0], 128u, koff), sm.w + hb, half, s1);
                    }
                    s0 += idx_xor16(s0); s1 += idx_xor16(s1);
                    if (half == 0u) {
                        u64 rto = sm.h.row_to[ri0], jk0 = j0 + col16, jk1 = jk0 + 16ull, ro = u64(r0 + ri0) * out_keys;
                        if (jk0 < j_end) mma::store_y(out, ro + jk0, (jk0 < rto) ? s0 : neg);
                        if (jk1 < j_end) mma::store_y(out, ro + jk1, (jk1 < rto) ? s1 : neg);
                    }
                }
            }
            if (j0 + IDX_QT_BK < j_lim) prim::lds_barrier();
        }
        if (warp_mask != 0u && j0 < j_end) for (u32 lr = 0u; lr < R_PER_WARP; lr++) if ((warp_mask >> lr) & 1u) idx_fill_neg(out, u64(r0 + ri0 + lr) * out_keys, j0, j_end, lane, 32u);
        if (pass + 1u < sm.h.n_groups) prim::lds_barrier();
    }
}
}  // namespace
#define ROCM_IDX_PARAMS const mma::x_t *q, const void *k, const mma::o_t *weights, const u32 *slots, const u32 *positions, mma::y_t *out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32 *page_table, u32 page_shift
#define ROCM_IDX_ROW_DEF(NAME, FMT, BUF_U16) extern "C" __global__ ROCM_IDX_BOUNDS void NAME(ROCM_IDX_PARAMS) { __shared__ idx_row_smem<BUF_U16> sm; idx_row_body<FMT, BUF_U16>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, heads, dim, masked, tile_keys, page_table, page_shift, sm); }
#define ROCM_IDX_QT_DEF(NAME, FMT, HEADS) extern "C" __global__ ROCM_IDX_QT_BOUNDS void NAME(ROCM_IDX_PARAMS) { (void)heads; (void)dim; __shared__ idx_qt_smem<(HEADS > 16u ? 4u * HEADS : 64u)> sm; idx_qt_body<FMT, HEADS>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, masked, tile_keys, page_table, page_shift, sm); }
#define ROCM_IDX_FMT_SUITE(TAG, FMT) \
    ROCM_IDX_ROW_DEF(rocm_idx_row_##TAG, FMT, IDX_SMALL_U16) ROCM_IDX_ROW_DEF(rocm_idx_wide_##TAG, FMT, IDX_WIDE_U16) \
    ROCM_IDX_QT_DEF(rocm_idx_qt4_##TAG, FMT, 4u) ROCM_IDX_QT_DEF(rocm_idx_qt8_##TAG, FMT, 8u) \
    ROCM_IDX_QT_DEF(rocm_idx_qt16_##TAG, FMT, 16u) ROCM_IDX_QT_DEF(rocm_idx_qt32_##TAG, FMT, 32u)
ROCM_IDX_FMT_SUITE(fp8, 0u)
ROCM_IDX_FMT_SUITE(bf16, 1u)
ROCM_IDX_FMT_SUITE(f32, 2u)
#endif
