// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

// Expert buckets that fit in threadgroup memory.
constant uint TM_GROUP_BUCKETS = 1025u;

// Groups routed rows by expert into fixed-size work tiles.
template <typename C, uint FLAGS>
static inline void tm_pick_group_run(
    device const uint *ids, device uint *meta, C counts, C cursor,
    uint rows, uint count, uint first, uint bm, uint tid,
    threadgroup uint *sg_c, threadgroup uint *sg_t) {
    constexpr mem_flags F = mem_flags(FLAGS);
    uint buckets = count + 1u;
    for (uint e = tid; e < buckets; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    uint simd = tid >> 5u, lane = tid & 31u, carry_c = 0u, carry_t = 0u;
    for (uint base = 0u; base < buckets; base += 256u) {
        uint b = base + tid;
        uint c = (b < buckets) ? atomic_load_explicit(&counts[b], memory_order_relaxed) : 0u;
        uint tc = (c + bm - 1u) / bm;
        uint ce = simd_prefix_exclusive_sum(c), te = simd_prefix_exclusive_sum(tc);
        if (lane == 31u) { sg_c[simd] = ce + c; sg_t[simd] = te + tc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            uint vc = (lane < 8u) ? sg_c[lane] : 0u, vt = (lane < 8u) ? sg_t[lane] : 0u;
            uint pc = simd_prefix_exclusive_sum(vc), pt = simd_prefix_exclusive_sum(vt);
            if (lane < 8u) { sg_c[lane] = pc; sg_t[lane] = pt; }
            if (lane == 7u) { sg_c[8] = pc + vc; sg_t[8] = pt + vt; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b < buckets) {
            uint cur = carry_c + sg_c[simd] + ce, t0 = carry_t + sg_t[simd] + te;
            atomic_store_explicit(&cursor[b], cur, memory_order_relaxed);
            for (uint off = 0u; off < c; off += bm) {
                tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
                tiles[3u * t0 + 2u] = min(bm, c - off); t0++;
            }
        }
        carry_c += sg_c[8]; carry_t += sg_t[8];
        threadgroup_barrier(F);
    }
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
}

// Counts use threadgroup memory if they fit, else `meta`.
kernel void tm_pick_group(
    device const uint *ids [[buffer(0)]], device uint *meta [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &count [[buffer(3)]],
    constant uint &first [[buffer(4)]], constant uint &bm [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_counts[TM_GROUP_BUCKETS];
    threadgroup atomic_uint tg_cursor[TM_GROUP_BUCKETS];
    threadgroup uint sg_c[9], sg_t[9];
    uint buckets = count + 1u;
    if (buckets <= TM_GROUP_BUCKETS) {
        constexpr uint F = uint(mem_flags::mem_threadgroup);
        tm_pick_group_run<threadgroup atomic_uint *, F>(
            ids, meta, tg_counts, tg_cursor, rows, count, first, bm, tid, sg_c, sg_t);
        return;
    }
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device atomic_uint *counts = (device atomic_uint *)(meta + 1u + 3u * max_tiles + rows);
    constexpr uint F = uint(mem_flags::mem_threadgroup) | uint(mem_flags::mem_device);
    tm_pick_group_run<device atomic_uint *, F>(
        ids, meta, counts, counts + buckets, rows, count, first, bm, tid, sg_c, sg_t);
}
