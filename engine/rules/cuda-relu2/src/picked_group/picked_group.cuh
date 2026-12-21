// Single-block expert grouper for the picked matmul kernels.

#include <tessera/1/core>

#ifndef TESSERA_PICKED_GROUP_CUH
#define TESSERA_PICKED_GROUP_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

#define PICKED_GROUP_WARPS 8u
#define PICKED_GROUP_THREADS (PICKED_GROUP_WARPS * 32u)
#define PICKED_GROUP_SH_WORDS 2048u
#ifndef PICKED_GROUP_MIN_BLOCKS
#define PICKED_GROUP_MIN_BLOCKS 2
#endif

namespace {

// Bucket `count` holds rows outside `[first, first + count)`.
TESSERA_FN u32 picked_group_bucket(u32 raw, u32 first, u32 count) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

template <u32 W>
TESSERA_FN void picked_group_scan2(u32& a, u32& b, u32 lane) {
#pragma unroll
    for (u32 off = 1u; off < W; off <<= 1u) {
        u32 pa = __shfl_up_sync(0xFFFFFFFFu, a, off);
        u32 pb = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) {
            a += pa;
            b += pb;
        }
    }
}

// Writes tile count, tiles and row order to `meta`.
TESSERA_FN void picked_group_run(u32* sh, u32* wc_tot, u32* wt_tot, const u32* __restrict__ ids,
                                 u32* __restrict__ meta, u32 rows, u32 count, u32 first, u32 bm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    bool fits = buckets <= PICKED_GROUP_SH_WORDS / 2u;
    u32* counts = fits ? sh : (order + rows);
    u32* cursor = fits ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += PICKED_GROUP_THREADS) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PICKED_GROUP_THREADS) {
        atomicAdd(counts + picked_group_bucket(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += PICKED_GROUP_THREADS) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt_b = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
        picked_group_scan2<32u>(c_sc, t_sc, lane);
        if (lane == 31u) {
            wc_tot[warp] = c_sc;
            wt_tot[warp] = t_sc;
        }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < PICKED_GROUP_WARPS) ? wc_tot[lane] : 0u;
            u32 vt = (lane < PICKED_GROUP_WARPS) ? wt_tot[lane] : 0u;
            picked_group_scan2<PICKED_GROUP_WARPS>(vc, vt, lane);
            if (lane < PICKED_GROUP_WARPS) {
                wc_tot[lane] = vc;
                wt_tot[lane] = vt;
            }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * tbm;
                u32* dst = tiles + 3u * (t_pre + i);
                dst[0] = b;
                dst[1] = c_pre + off;
                dst[2] = min(tbm, c - off);
            }
        }
        c_carry += wc_tot[PICKED_GROUP_WARPS - 1u];
        t_carry += wt_tot[PICKED_GROUP_WARPS - 1u];
        if (base + PICKED_GROUP_THREADS < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += PICKED_GROUP_THREADS) {
        order[atomicAdd(cursor + picked_group_bucket(ids[r], first, count), 1u)] = r;
    }
}

}  // namespace

#endif  // TESSERA_CUDA
#endif  // TESSERA_PICKED_GROUP_CUH
