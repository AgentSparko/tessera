// Metal snapshot KV compaction for accepted tree paths.

#include <metal_stdlib>
using namespace metal;

constant uint MTC_MAX_ROWS = 64u;
constant uint MTC_TILE = 64u;
constant uint MTC_THREADS = 128u;
constant uint MTC_WARPS = 4u;

static inline ulong mtc_kept_row(
    device const uint *pt, uint slot, uint pos, uint ctx, uint sh) {
    if (sh == 0u) return ulong(slot) * ulong(ctx) + ulong(pos);
    if (sh == 32u) return ulong(slot) * ulong(ctx) + ulong(pos % ctx);
    uint pg = pt[ulong(slot) * ulong(ctx) + ulong(pos >> sh)];
    return (ulong(pg & 0x3FFFFFFFu) << sh) | ulong(pos & ((1u << sh) - 1u));
}

static inline void mtc_copy_chunk(
    device uchar *dst, device const uchar *src, uint col0, uint row_bytes, uint lane) {
    bool fast16 = ((row_bytes & 15u) == 0u);
    if (fast16) {
        uint col = col0 + (lane << 4u);
        if (col < row_bytes) {
            *(device uint4 *)(dst + col) = *(device const uint4 *)(src + col);
        }
    } else {
        for (uint off = lane; off < 512u; off += 32u) {
            uint col = col0 + off;
            if (col < row_bytes) dst[col] = src[col];
        }
    }
}

// Single-launch in-place compaction for rows <= 64.
kernel void mt_kv_compact(
    device const uint *slots [[buffer(0)]],
    device const uint *src_pos [[buffer(1)]],
    device const uint *dst_pos [[buffer(2)]],
    device uchar *kept [[buffer(3)]],
    device uint *out_dst [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &context [[buffer(6)]],
    constant uint &row_bytes [[buffer(7)]],
    device const uint *page_table [[buffer(8)]],
    constant uint &page_shift [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (tg.x == 0u) {
        for (uint r = tid; r < rows; r += MTC_THREADS) out_dst[r] = dst_pos[r];
    }
    if (rows == 0u || rows > MTC_MAX_ROWS) return;

    alignas(16) threadgroup uchar s_buf[MTC_MAX_ROWS][MTC_TILE];
    threadgroup ulong s_src[MTC_MAX_ROWS];
    threadgroup ulong s_dst[MTC_MAX_ROWS];
    threadgroup uchar s_live[MTC_MAX_ROWS];

    for (uint r = tid; r < rows; r += MTC_THREADS) {
        uint sl = slots[r];
        if (sl == 0xFFFFFFFFu) {
            s_live[r] = 0u;
            s_src[r] = 0ul;
            s_dst[r] = 0ul;
        } else {
            s_live[r] = 1u;
            s_src[r] = mtc_kept_row(page_table, sl, src_pos[r], context, page_shift) * ulong(row_bytes);
            s_dst[r] = mtc_kept_row(page_table, sl, dst_pos[r], context, page_shift) * ulong(row_bytes);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = tg.x * MTC_TILE;
    bool fast16 = ((row_bytes & 15u) == 0u);
    if (fast16) {
        uint c16 = tid & 3u;
        uint r_lane = tid >> 2u;
        uint col = col0 + (c16 << 4u);
        if (col < row_bytes) {
            for (uint r = r_lane; r < rows; r += 32u) {
                if (s_live[r] != 0u) {
                    *(threadgroup uint4 *)(&s_buf[r][c16 << 4u]) =
                        *(device const uint4 *)(kept + s_src[r] + ulong(col));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < row_bytes) {
            for (uint r = r_lane; r < rows; r += 32u) {
                if (s_live[r] != 0u) {
                    *(device uint4 *)(kept + s_dst[r] + ulong(col)) =
                        *(threadgroup const uint4 *)(&s_buf[r][c16 << 4u]);
                }
            }
        }
        return;
    }

    for (uint r = 0u; r < rows; r++) {
        if (s_live[r] == 0u) continue;
        ulong sb = s_src[r];
        for (uint c = tid; c < MTC_TILE; c += MTC_THREADS) {
            if (col0 + c < row_bytes) s_buf[r][c] = kept[sb + ulong(col0 + c)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < rows; r++) {
        if (s_live[r] == 0u) continue;
        ulong db = s_dst[r];
        for (uint c = tid; c < MTC_TILE; c += MTC_THREADS) {
            if (col0 + c < row_bytes) kept[db + ulong(col0 + c)] = s_buf[r][c];
        }
    }
}

#define MTC_META_ARGS(B0, B1, B2, B3, B4)                                                 \
    constant uint &rows [[buffer(B0)]],                                                   \
    constant uint &context [[buffer(B1)]],                                                \
    constant uint &row_bytes [[buffer(B2)]],                                              \
    device const uint *page_table [[buffer(B3)]],                                         \
    constant uint &page_shift [[buffer(B4)]],                                             \
    uint3 tg [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]]

template <bool WRITE>
static inline void mtc_stage_body(
    device const uint *slots, device const uint *pos, device uchar *kept,
    device uchar *scratch, device uint *out_dst, uint rows, uint context,
    uint row_bytes, device const uint *page_table, uint page_shift, uint3 tg, uint tid) {
    uint r = tg.y * MTC_WARPS + (tid >> 5u);
    uint lane = tid & 31u;
    if (r >= rows) return;
    if constexpr (WRITE) {
        if (tg.x == 0u && lane == 0u) out_dst[r] = pos[r];
    }
    uint sl = slots[r];
    if (sl == 0xFFFFFFFFu) return;
    ulong krow = mtc_kept_row(page_table, sl, pos[r], context, page_shift);
    device uchar *kptr = kept + krow * ulong(row_bytes);
    device uchar *sptr = scratch + ulong(r) * ulong(row_bytes);
    if constexpr (WRITE) {
        mtc_copy_chunk(kptr, sptr, tg.x * 512u, row_bytes, lane);
    } else {
        mtc_copy_chunk(sptr, kptr, tg.x * 512u, row_bytes, lane);
    }
}

// Stage 1 read to scratch for rows > 64.
kernel void mt_kv_compact_read(
    device const uint *slots [[buffer(0)]],
    device const uint *src_pos [[buffer(1)]],
    device uchar *kept [[buffer(2)]],
    device uchar *scratch [[buffer(3)]],
    MTC_META_ARGS(4, 5, 6, 7, 8)) {
    mtc_stage_body<false>(
        slots, src_pos, kept, scratch, nullptr, rows, context, row_bytes, page_table,
        page_shift, tg, tid);
}

// Stage 2 write from scratch for rows > 64.
kernel void mt_kv_compact_write(
    device const uint *slots [[buffer(0)]],
    device const uint *dst_pos [[buffer(1)]],
    device uchar *scratch [[buffer(2)]],
    device uchar *kept [[buffer(3)]],
    device uint *out_dst [[buffer(4)]],
    MTC_META_ARGS(5, 6, 7, 8, 9)) {
    mtc_stage_body<true>(
        slots, dst_pos, kept, scratch, out_dst, rows, context, row_bytes, page_table,
        page_shift, tg, tid);
}
