// Lossless reverse-order streaming MXFP8 Lightning Indexer + Top-K kernel.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef IDXTK_MIN_BLOCKS
#define IDXTK_MIN_BLOCKS 2
#endif

static __device__ __forceinline__ u32 idxtk_float_key(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7fffffffu;
    bool valid = (mag <= 0x7f800000u) && (b != 0xff800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ u64 idxtk_pack(u32 ord, u32 idx) {
    return (u64(ord) << 32u) | u64(~idx);
}

// Bitonic sort 256 u64 keys in shared memory descending.
static __device__ __forceinline__ void idxtk_sort256_smem(u64* stg, u32 lane) {
    for (u32 span = 2u; span <= 256u; span <<= 1u) {
        for (u32 stride = span >> 1u; stride > 0u; stride >>= 1u) {
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
                u32 p = (q << 5u) + lane;
                u32 lo = ((p & ~(stride - 1u)) << 1u) | (p & (stride - 1u));
                u32 hi = lo | stride;
                bool desc = (lo & span) == 0u;
                u64 a = stg[lo], b = stg[hi];
                if (desc ? (a < b) : (a > b)) { stg[lo] = b; stg[hi] = a; }
            }
            __syncwarp();
        }
    }
}

// Warp-parallel merge of sorted top-k and staged survivors.
static __device__ __forceinline__ void idxtk_flush_stage(
    u64* stg, u32& stg_cnt, u64* scratch, u32 row, u32& cur_buf, u32& filled, u64& thresh,
    u32 k, u32 lane) {
    if (stg_cnt == 0u) return;
    for (u32 i = stg_cnt + lane; i < 256u; i += 32u) stg[i] = 0ull;
    __syncwarp();
    idxtk_sort256_smem(stg, lane);

    u64* buf0 = scratch + u64(row) * (2ull * u64(k));
    u32 na = filled, nb = stg_cnt;
    u32 nt = min(na + nb, k);
    u64* dst = cur_buf ? buf0 : (buf0 + k);
    if (na == 0u) {
        for (u32 i = lane; i < nt; i += 32u) dst[i] = stg[i];
    } else {
        const u64* src = cur_buf ? (buf0 + k) : buf0;
        u32 d0 = (nt * lane) >> 5u;
        u32 d1 = (nt * (lane + 1u)) >> 5u;
        u32 lo = (d0 > na) ? (d0 - na) : 0u;
        u32 hi = min(d0, nb);
        while (lo < hi) {
            u32 mid = (lo + hi) >> 1u;
            u32 a_idx = d0 - mid;
            if (stg[mid] > src[a_idx - 1u]) lo = mid + 1u;
            else hi = mid;
        }
        u32 ib = lo, ia = d0 - ib;
        u64 va = (ia < na) ? src[ia] : 0ull;
        u64 vb = (ib < nb) ? stg[ib] : 0ull;
        for (u32 p = d0; p < d1; p++) {
            if (va >= vb) {
                dst[p] = va;
                ia++;
                va = (ia < na) ? src[ia] : 0ull;
            } else {
                dst[p] = vb;
                ib++;
                vb = (ib < nb) ? stg[ib] : 0ull;
            }
        }
    }
    __syncwarp();
    cur_buf ^= 1u;
    filled = nt;
    stg_cnt = 0u;
    thresh = (filled == k) ? dst[k - 1u] : 0ull;
}

static __device__ __forceinline__ void idxtk_push32(
    float acc[8], u32 j0, u32 my_to, u32 lane,
    u64* stg, u32& stg_cnt, u64* scratch, u32 row, u32& cur_buf, u32& filled, u64& thresh, u32 k) {
    u32 g = lane >> 2u, t = lane & 3u;
    bool hi1 = (g & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (g & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
    q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);

    u64 pk0 = 0ull, pk1 = 0ull;
    bool take0 = false, take1 = false;
    if (g < 4u) {
        u32 c = ((g & 1u) << 1u) | (g >> 1u);
        u32 k0 = j0 + (c << 3u) + (t << 1u);
        if (k0 < my_to) {
            u32 ord0 = idxtk_float_key(q0);
            if (ord0 != 0u) {
                pk0 = idxtk_pack(ord0, k0);
                take0 = (pk0 > thresh);
            }
        }
        if (k0 + 1u < my_to) {
            u32 ord1 = idxtk_float_key(q1);
            if (ord1 != 0u) {
                pk1 = idxtk_pack(ord1, k0 + 1u);
                take1 = (pk1 > thresh);
            }
        }
    }
    u32 m0 = __ballot_sync(0xFFFFFFFFu, take0);
    u32 m1 = __ballot_sync(0xFFFFFFFFu, take1);
    u32 n0 = __popc(m0), n1 = __popc(m1);
    if ((n0 | n1) == 0u) return;
    u32 lm = (1u << lane) - 1u;
    if (take0) stg[stg_cnt + __popc(m0 & lm)] = pk0;
    if (take1) stg[stg_cnt + n0 + __popc(m1 & lm)] = pk1;
    stg_cnt += n0 + n1;
    if (stg_cnt >= 224u) {
        idxtk_flush_stage(stg, stg_cnt, scratch, row, cur_buf, filled, thresh, k, lane);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct alignas(16) idx_topk_smem {
    u8 k[3][64][128];
    u64 stage[8][256];
    u32 grp_slot[8], grp_mask[8], grp_lim[8];
    u32 max_to, n_groups;
};

static __device__ __forceinline__ void idxtk_stage64(
    const u8* kp, u8 dst[64][128], u32 slot, u32 ctx, u32 j0, u32 lim,
    const u32* pt, u32 sh, u32 tid) {
    u32 kr0 = tid >> 3u, c = tid & 7u;
    bool one_page = ((j0 & 63u) == 0u) && sh >= 6u && sh < 32u;
    u32 page0 = (one_page && j0 < lim) ? (__ldg(pt + u64(slot) * ctx + (j0 >> sh)) & 0x3FFFFFFFu) : 0u;
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 kr = kr0 + (q << 5u), j = j0 + kr, bytes = (j < lim) ? 16u : 0u;
        u64 row_idx = 0ull;
        if (j < lim) {
            row_idx = one_page ? ((u64(page0) << sh) | u64(j & ((1u << sh) - 1u)))
                               : kv_row_at(pt, slot, j, ctx, sh);
        }
        const u8* src = (j < lim) ? (kp + row_idx * 128ull + (u64(c) << 4u)) : kp;
        attn_cp_async16(&dst[kr][(c ^ (kr & 7u)) << 4u], src, bytes);
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void idxtk_score32_mx8(
    const u8 tile[32][128], const u32 qa[2][4][4], const u32 q_sa[2], const float w_reg[2][2],
    u32 lane, float acc[8]) {
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), krow1 = 16u + krow0;
    u32 l_ch = (lane >> 3u) & 1u, l_row7 = lane & 7u;
    u32 kb[4];
    attn_ldm_x4(kb, &tile[krow0][(l_ch ^ l_row7) << 4u]);
    idx_mx8_half16<true>(tile, qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, kb, acc + 0u);
    idx_mx8_half16<false>(tile, qa, q_sa, w_reg, krow1, 0u, l_ch, l_row7, kb, acc + 4u);
}

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    u32 r0 = blockIdx.x << 3u;
    if (r0 >= rows) return;
    __shared__ idx_topk_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 row = r0 + warp;
    u32 nr = min(rows - r0, 8u);
    u32 lim_all = min(out_keys, live_keys);

    if (tid == 0u) {
        u32 max_to = 0u, ng = 0u;
        for (u32 i = 0u; i < nr; i++) {
            u32 r = r0 + i, s = slots[r];
            u32 to = (positions[r] < lim_all) ? (positions[r] + 1u) : lim_all;
            if (to > max_to) max_to = to;
            u32 gi = 0u;
            for (; gi < ng; gi++) {
                if (sm.grp_slot[gi] == s) break;
            }
            if (gi == ng) {
                sm.grp_slot[ng] = s;
                sm.grp_mask[ng] = 1u << i;
                sm.grp_lim[ng] = to;
                ng++;
            } else {
                sm.grp_mask[gi] |= 1u << i;
                if (to > sm.grp_lim[gi]) sm.grp_lim[gi] = to;
            }
        }
        sm.max_to = max_to;
        sm.n_groups = ng;
    }
    prim::block_sync();

    u32 my_to = (row < rows) ? ((positions[row] < lim_all) ? (positions[row] + 1u) : lim_all) : 0u;
    u32 qa[2][4][4], q_sa[2];
    float w_reg[2][2];
    if (row < rows && my_to > 0u) {
        const mma::o_t* wb = weights + u64(row) * 32ull;
        const mma::x_t* qb = q + u64(row) * 4096ull;
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 h0 = hi * 16u, sa_pack = 0u;
            w_reg[hi][0] = mma::load_o(wb, h0 + g);
            w_reg[hi][1] = mma::load_o(wb, h0 + g + 8u);
            const mma::x_t* q0 = qb + u64(h0 + g) * 128ull;
            const mma::x_t* q8 = qb + u64(h0 + g + 8u) * 128ull;
#pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 k0 = (ds << 5u) + (t << 2u);
                float inv0, inv1;
                float4 a0 = mma::load_x4(q0 + k0);
                float4 b0 = mma::load_x4(q0 + k0 + 16u);
                float4 a1 = mma::load_x4(q8 + k0);
                float4 b1 = mma::load_x4(q8 + k0 + 16u);
                u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
                sa_pack |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (ds << 3u);
                qa[hi][ds][0] = mla_pack4_fp8(a0, inv0); qa[hi][ds][1] = mla_pack4_fp8(a1, inv1);
                qa[hi][ds][2] = mla_pack4_fp8(b0, inv0); qa[hi][ds][3] = mla_pack4_fp8(b1, inv1);
            }
            q_sa[hi] = sa_pack;
        }
    }

    u32 cur_buf = 0u, filled = 0u, stg_cnt = 0u;
    u64 thresh = 0ull;

    u32 passes = sm.n_groups;
    for (u32 pass = 0u; pass < passes; pass++) {
        u32 cur_slot = sm.grp_slot[pass];
        bool active = ((sm.grp_mask[pass] >> warp) & 1u) != 0u;
        u32 lim = sm.grp_lim[pass];
        u32 n_chunks = (lim + 63u) >> 6u;
        if (n_chunks > 0u) {
            u32 c0 = n_chunks - 1u;
            idxtk_stage64(k_ptr, sm.k[0], cur_slot, context, c0 << 6u, lim, page_table, page_shift, tid);
            if (n_chunks > 1u) {
                idxtk_stage64(k_ptr, sm.k[1], cur_slot, context, (c0 - 1u) << 6u, lim, page_table, page_shift, tid);
            }
            u32 st = 0u;
            for (u32 step = 0u; step < n_chunks; step++) {
                u32 ci = c0 - step;
                u32 j0 = ci << 6u;
                if (step + 1u < n_chunks) attn_cp_wait1();
                else attn_cp_wait0();
                prim::block_sync();
                if (step + 2u < n_chunks) {
                    u32 wr = (st == 0u) ? 2u : (st - 1u);
                    idxtk_stage64(k_ptr, sm.k[wr], cur_slot, context, (ci - 2u) << 6u, lim, page_table, page_shift, tid);
                }
                if (active) {
                    for (int half = 1; half >= 0; half--) {
                        u32 hj = j0 + (u32(half) << 5u);
                        if (hj < my_to) {
                            float acc[8];
                            idxtk_score32_mx8(
                                sm.k[st] + (u32(half) << 5u), qa, q_sa, w_reg, lane, acc);
                            idxtk_push32(
                                acc, hj, my_to, lane, sm.stage[warp], stg_cnt, scratch, row, cur_buf, filled, thresh, k);
                        }
                    }
                }
                st = (st == 2u) ? 0u : (st + 1u);
            }
        }
        if (pass + 1u < passes) prim::block_sync();
    }

    if (row < rows) {
        if (stg_cnt > 0u) {
            idxtk_flush_stage(sm.stage[warp], stg_cnt, scratch, row, cur_buf, filled, thresh, k, lane);
        }
        u64* buf0 = scratch + u64(row) * (2ull * u64(k));
        const u64* top = cur_buf ? (buf0 + k) : buf0;
        u32* out_row = out + u64(row) * k;
        for (u32 i = lane; i < k; i += 32u) {
            out_row[i] = (i < filled) ? (~u32(top[i])) : whole;
        }
    }
}

#else

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    (void)q; (void)k_ptr; (void)weights; (void)slots; (void)positions; (void)out; (void)scratch;
    (void)rows; (void)out_keys; (void)live_keys; (void)context; (void)k; (void)whole;
    (void)page_table; (void)page_shift;
}

#endif

#endif
