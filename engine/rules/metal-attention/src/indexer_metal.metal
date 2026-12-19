constant uint IDX_WARPS = 4u;
constant uint IDX_THREADS = 128u;
constant uint IDX_MAX_TILE = 256u;

static inline float idx_load1_plain(device const uchar *base, ulong elem_off, uint fmt) {
    if (fmt == KV_F32) {
        return *(device const float *)(base + (elem_off << 2u));
    }
    if (fmt == KV_BF16) {
        ushort raw = *(device const ushort *)(base + (elem_off << 1u));
        return as_type<float>(uint(raw) << 16u);
    }
    return float(*(device const half *)(base + (elem_off << 1u)));
}

struct IdxWindow {
    uint slot;
    uint from;
    uint to;
};

struct IdxParams {
    device const uchar *q_buf;
    device const uchar *k_buf;
    device const uchar *w_buf;
    device const uint *slots;
    device const uint *positions;
    device const uint *page_table;
    device uchar *out_buf;
    uint rows;
    uint out_keys;
    uint live_keys;
    uint heads;
    uint dim;
    uint tile_keys;
    uint kept_param;
    uint page_shift;
    uint page_mask;
    uint queries;
    uint past;
    uint back;
    uint ahead;
    uint kept_mode;
    uint ragged;
    uint masked;
    uint q_fmt;
    uint w_fmt;
    uint out_fmt;
};

static inline IdxWindow idx_row_window(uint row, thread const IdxParams &p) {
    IdxWindow w = {0u, 0u, p.out_keys};
    if (p.ragged == 1u) {
        w.slot = p.slots[row];
        w.to = p.live_keys;
        if (p.masked == 1u) {
            uint pos = p.positions[row];
            if (pos < w.to) w.to = pos + 1u;
        }
    } else {
        w.slot = row / p.queries;
        if (p.masked == 1u) {
            uint pos = p.past + (row % p.queries);
            if (pos > p.back) w.from = pos - p.back;
            if (p.out_keys > pos && p.out_keys - pos - 1u > p.ahead) w.to = pos + p.ahead + 1u;
        }
    }
    return w;
}

static inline void idx_tree_meta(
    device const uint *meta,
    uint row,
    uint live_keys,
    thread uint &base,
    thread ulong &mask,
    thread uint &to) {
    ulong off = ulong(row) * 3ull;
    base = meta[off];
    ulong lo = ulong(meta[off + 1ull]);
    ulong hi = ulong(meta[off + 2ull]);
    mask = lo | (hi << 32u);
    if (mask == 0ull) {
        to = min(base, live_keys);
    } else {
        uint hi_bit = 64u - uint(clz(mask));
        to = (base <= 0xFFFFFFFFu - hi_bit && base + hi_bit < live_keys)
            ? (base + hi_bit)
            : live_keys;
    }
}

static inline bool idx_tree_vis(uint j, uint base, ulong mask, uint to) {
    if (j >= to) return false;
    if (j < base) return true;
    uint off = j - base;
    return (off < 64u) && (((mask >> off) & 1ull) != 0ull);
}

template <uint K_FMT, uint BK, uint STRIDE, typename T, typename T4, bool TREE = false>
static inline void idx_load_k_tile(
    thread const IdxParams &p,
    uint slot,
    uint j0,
    uint from,
    uint to,
    uint j_lim,
    uint start_idx,
    uint step_idx,
    threadgroup T *dst,
    uint base = 0u,
    ulong mask = 0ull) {
    uint q4_dim = p.dim >> 2u;
    uint tot_k = BK * q4_dim;
    for (uint idx = start_idx; idx < tot_k; idx += step_idx) {
        uint kr = idx / q4_dim;
        uint q4 = idx - kr * q4_dim;
        uint j = j0 + kr;
        T4 kv = T4(0);
        bool vis = TREE ? (j < j_lim && idx_tree_vis(j, base, mask, to))
                        : (j >= from && j < to && j < j_lim);
        if (vis) {
            uint krow = (p.ragged == 1u)
                ? kv_kept_row(slot, j, p.kept_mode, p.kept_param, p.page_shift, p.page_mask, p.page_table)
                : (slot * p.out_keys + j);
            ulong koff = ulong(krow) * p.dim + ulong(q4) * 4ull;
            if constexpr (sizeof(T) == 2u) {
                kv = kv_load4_h4<K_FMT>(p.k_buf, koff);
            } else {
                kv = kv_load4_f32<K_FMT>(p.k_buf, koff);
            }
        }
        *(threadgroup T4 *)(dst + kr * STRIDE + q4 * 4u) = kv;
    }
}

template <uint HQ, uint BK, uint STRIDE, typename T>
struct IdxSmem {
    T q_s[HQ * STRIDE];
    T k_s[IDX_WARPS * BK * STRIDE];
    float w_s[HQ];
    float acc_s[IDX_MAX_TILE];
};

// Simdgroup-matrix Lightning Indexer scoring kernel.
template <uint K_FMT, uint HQ, uint BK, uint STRIDE, typename T, typename T4, typename Mat8, bool TREE = false>
static inline void idx_mma_body(
    thread const IdxParams &p,
    uint3 tg,
    uint tid,
    threadgroup IdxSmem<HQ, BK, STRIDE, T> &sm) {
    uint row = tg.y;
    uint j_begin = tg.x * p.tile_keys;
    uint j_end = min(j_begin + p.tile_keys, p.out_keys);
    if (row >= p.rows || j_begin >= j_end) return;

    uint slot = 0u, from = 0u, to = 0u, base = 0u;
    ulong mask = 0ull;
    if constexpr (TREE) {
        idx_tree_meta(p.positions, row, p.live_keys, base, mask, to);
        slot = (to > 0u) ? p.slots[row] : 0u;
    } else {
        IdxWindow win = idx_row_window(row, p);
        slot = win.slot;
        from = win.from;
        to = win.to;
    }

    ulong out_row = ulong(row) * p.out_keys;
    if (j_begin >= to || j_end <= from) {
        for (uint j = j_begin + tid; j < j_end; j += IDX_THREADS) {
            kv_store1(p.out_buf, out_row + j, -INFINITY, p.out_fmt);
        }
        return;
    }

    bool multi = (p.heads > HQ);
    if (multi) {
        uint span = j_end - j_begin;
        for (uint idx = tid; idx < span; idx += IDX_THREADS) {
            sm.acc_s[idx] = 0.0f;
        }
    }

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint q4_dim = p.dim >> 2u;
    threadgroup T *k_mine = sm.k_s + simd * (BK * STRIDE);

    for (uint hc = 0u; hc < p.heads; hc += HQ) {
        uint nh = min(HQ, p.heads - hc);
        uint nh_pad = (nh + 7u) & ~7u;
        if (tid < nh) {
            sm.w_s[tid] = idx_load1_plain(p.w_buf, ulong(row) * p.heads + hc + tid, p.w_fmt);
        } else if (tid < HQ) {
            sm.w_s[tid] = 0.0f;
        }
        uint tot_q = nh_pad * q4_dim;
        for (uint idx = tid; idx < tot_q; idx += IDX_THREADS) {
            uint h = idx / q4_dim;
            uint q4 = idx - h * q4_dim;
            T4 qv = T4(0);
            if (h < nh) {
                ulong qoff = (ulong(row) * p.heads + hc + h) * p.dim + ulong(q4) * 4ull;
                qv = T4(kv_load4_plain(p.q_buf, qoff, p.q_fmt));
            }
            *(threadgroup T4 *)(sm.q_s + h * STRIDE + q4 * 4u) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j0 = j_begin + simd * BK; j0 < j_end; j0 += IDX_WARPS * BK) {
            if (j0 >= to || j0 + BK <= from) {
                if (!multi && lane < BK && j0 + lane < j_end) {
                    kv_store1(p.out_buf, out_row + j0 + lane, -INFINITY, p.out_fmt);
                }
                continue;
            }
            idx_load_k_tile<K_FMT, BK, STRIDE, T, T4, TREE>(
                p, slot, j0, from, to, j_end, lane, 32u, k_mine, base, mask);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            for (uint h0 = 0u; h0 < nh_pad; h0 += 8u) {
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint d = 0u; d < p.dim; d += 8u) {
                    Mat8 qa, kb0;
                    simdgroup_load(qa, sm.q_s + h0 * STRIDE + d, STRIDE);
                    simdgroup_load(kb0, k_mine + d, STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qa, kb0, s0);
                    if constexpr (BK == 16u) {
                        Mat8 kb1;
                        simdgroup_load(kb1, k_mine + 8u * STRIDE + d, STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s1, qa, kb1, s1);
                    }
                }
                uint h = h0 + tile_row;
                if (h < nh) {
                    float wh = sm.w_s[h];
                    acc0 += max(s0.thread_elements()[0], 0.0f) * wh;
                    acc1 += max(s0.thread_elements()[1], 0.0f) * wh;
                    if constexpr (BK == 16u) {
                        acc2 += max(s1.thread_elements()[0], 0.0f) * wh;
                        acc3 += max(s1.thread_elements()[1], 0.0f) * wh;
                    }
                }
            }

            // Sum across the 8 tile_row lanes sharing each tile_col.
            acc0 += simd_shuffle_xor(acc0, 2u);
            acc0 += simd_shuffle_xor(acc0, 4u);
            acc0 += simd_shuffle_xor(acc0, 16u);
            acc1 += simd_shuffle_xor(acc1, 2u);
            acc1 += simd_shuffle_xor(acc1, 4u);
            acc1 += simd_shuffle_xor(acc1, 16u);
            if constexpr (BK == 16u) {
                acc2 += simd_shuffle_xor(acc2, 2u);
                acc2 += simd_shuffle_xor(acc2, 4u);
                acc2 += simd_shuffle_xor(acc2, 16u);
                acc3 += simd_shuffle_xor(acc3, 2u);
                acc3 += simd_shuffle_xor(acc3, 4u);
                acc3 += simd_shuffle_xor(acc3, 16u);
            }

            if (tile_row == 0u) {
                uint k0 = j0 + tile_col;
                uint k1 = k0 + 1u;
                if (multi) {
                    if (k0 < j_end) sm.acc_s[k0 - j_begin] += acc0;
                    if (k1 < j_end) sm.acc_s[k1 - j_begin] += acc1;
                    if constexpr (BK == 16u) {
                        uint k2 = j0 + 8u + tile_col;
                        uint k3 = k2 + 1u;
                        if (k2 < j_end) sm.acc_s[k2 - j_begin] += acc2;
                        if (k3 < j_end) sm.acc_s[k3 - j_begin] += acc3;
                    }
                } else {
                    if (k0 < j_end) {
                        bool vis = TREE ? idx_tree_vis(k0, base, mask, to) : (k0 >= from && k0 < to);
                        kv_store1(p.out_buf, out_row + k0, vis ? acc0 : -INFINITY, p.out_fmt);
                    }
                    if (k1 < j_end) {
                        bool vis = TREE ? idx_tree_vis(k1, base, mask, to) : (k1 >= from && k1 < to);
                        kv_store1(p.out_buf, out_row + k1, vis ? acc1 : -INFINITY, p.out_fmt);
                    }
                    if constexpr (BK == 16u) {
                        uint k2 = j0 + 8u + tile_col;
                        uint k3 = k2 + 1u;
                        if (k2 < j_end) {
                            bool vis = TREE ? idx_tree_vis(k2, base, mask, to) : (k2 >= from && k2 < to);
                            kv_store1(p.out_buf, out_row + k2, vis ? acc2 : -INFINITY, p.out_fmt);
                        }
                        if (k3 < j_end) {
                            bool vis = TREE ? idx_tree_vis(k3, base, mask, to) : (k3 >= from && k3 < to);
                            kv_store1(p.out_buf, out_row + k3, vis ? acc3 : -INFINITY, p.out_fmt);
                        }
                    }
                }
            }
        }
        if (multi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (multi) {
        uint span = j_end - j_begin;
        for (uint idx = tid; idx < span; idx += IDX_THREADS) {
            uint j = j_begin + idx;
            bool vis = TREE ? idx_tree_vis(j, base, mask, to) : (j >= from && j < to);
            kv_store1(p.out_buf, out_row + j, vis ? sm.acc_s[idx] : -INFINITY, p.out_fmt);
        }
    }
}

#define IDX_ARGS                                                                             \
    device const uchar *q_buf [[buffer(0)]],                                                 \
    device const uchar *k_buf [[buffer(1)]],                                                 \
    device const uchar *w_buf [[buffer(2)]],                                                 \
    device const uint *slots [[buffer(3)]],                                                  \
    device const uint *positions [[buffer(4)]],                                              \
    device const uint *page_table [[buffer(5)]],                                             \
    device uchar *out_buf [[buffer(6)]],                                                     \
    constant uint &rows [[buffer(7)]],                                                       \
    constant uint &out_keys [[buffer(8)]],                                                   \
    constant uint &live_keys [[buffer(9)]],                                                  \
    constant uint &heads [[buffer(10)]],                                                     \
    constant uint &dim [[buffer(11)]],                                                       \
    constant uint &tile_keys [[buffer(12)]],                                                 \
    constant uint &kept_param [[buffer(13)]],                                                \
    constant uint &page_shift [[buffer(14)]],                                                \
    constant uint &page_mask [[buffer(15)]],                                                 \
    constant uint &queries [[buffer(16)]],                                                   \
    constant uint &past [[buffer(17)]],                                                      \
    constant uint &back [[buffer(18)]],                                                      \
    constant uint &ahead [[buffer(19)]],                                                     \
    constant uint &flags [[buffer(20)]],                                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define IDX_ENTRY(NAME, SMEM, BODY, FMT, P0, BK, STRIDE, T, T4, MAT, TREE)                   \
    kernel void NAME(IDX_ARGS) {                                                             \
        threadgroup SMEM<P0, BK, STRIDE, T> sm;                                              \
        IdxParams p = {                                                                      \
            q_buf, k_buf, w_buf, slots, positions, page_table, out_buf, rows, out_keys,      \
            live_keys, heads, dim, tile_keys, kept_param, page_shift, page_mask, queries,    \
            past, back, ahead, flags & 3u, (flags >> 2u) & 1u, (flags >> 3u) & 1u,           \
            (flags >> 4u) & 3u, (flags >> 6u) & 3u, (flags >> 8u) & 3u,                      \
        };                                                                                   \
        BODY<FMT, P0, BK, STRIDE, T, T4, MAT, TREE>(p, tg, tid, sm);                         \
    }

IDX_ENTRY(idx_128_f32, IdxSmem, idx_mma_body, KV_F32, 16u, 8u, 136u, float, float4, simdgroup_float8x8, false)
IDX_ENTRY(idx_128_bf16, IdxSmem, idx_mma_body, KV_BF16, 32u, 16u, 136u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_128_f16, IdxSmem, idx_mma_body, KV_F16, 32u, 16u, 136u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_128_fp8, IdxSmem, idx_mma_body, KV_FP8, 32u, 16u, 136u, half, half4, simdgroup_half8x8, false)

IDX_ENTRY(idx_256_f32, IdxSmem, idx_mma_body, KV_F32, 8u, 8u, 264u, float, float4, simdgroup_float8x8, false)
IDX_ENTRY(idx_256_bf16, IdxSmem, idx_mma_body, KV_BF16, 16u, 8u, 264u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_256_f16, IdxSmem, idx_mma_body, KV_F16, 16u, 8u, 264u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_256_fp8, IdxSmem, idx_mma_body, KV_FP8, 16u, 8u, 264u, half, half4, simdgroup_half8x8, false)

IDX_ENTRY(tidx_128_f32, IdxSmem, idx_mma_body, KV_F32, 16u, 8u, 136u, float, float4, simdgroup_float8x8, true)
IDX_ENTRY(tidx_128_bf16, IdxSmem, idx_mma_body, KV_BF16, 32u, 16u, 136u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_128_f16, IdxSmem, idx_mma_body, KV_F16, 32u, 16u, 136u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_128_fp8, IdxSmem, idx_mma_body, KV_FP8, 32u, 16u, 136u, half, half4, simdgroup_half8x8, true)

IDX_ENTRY(tidx_256_bf16, IdxSmem, idx_mma_body, KV_BF16, 16u, 8u, 264u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_256_f16, IdxSmem, idx_mma_body, KV_F16, 16u, 8u, 264u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_256_fp8, IdxSmem, idx_mma_body, KV_FP8, 16u, 8u, 264u, half, half4, simdgroup_half8x8, true)

constant uint IDX_QT_MAX_Q = 16u;

struct IdxQtHdr {
    uint n_groups;
    uint min_from;
    uint max_to;
    uint empty_mask;
    uint q_from[IDX_QT_MAX_Q];
    uint q_to[IDX_QT_MAX_Q];
    uint q_base[IDX_QT_MAX_Q];
    uint q_mlo[IDX_QT_MAX_Q];
    uint q_mhi[IDX_QT_MAX_Q];
    uint grp_slot[IDX_QT_MAX_Q];
    uint grp_mask[IDX_QT_MAX_Q];
    uint grp_from[IDX_QT_MAX_Q];
    uint grp_to[IDX_QT_MAX_Q];
};

template <uint Q_TILES, uint BK, uint STRIDE, typename T>
struct IdxQtSmem {
    T q_s[IDX_WARPS * Q_TILES * 8u * STRIDE];
    T k_s[BK * STRIDE];
    float w_s[IDX_WARPS * Q_TILES * 8u];
    IdxQtHdr h;
};

template <bool TREE = false>
static inline void idx_qt_finish_tile(
    simdgroup_float8x8 s0,
    simdgroup_float8x8 s1,
    float wh,
    uint heads,
    bool pack2,
    uint qi_base,
    uint g_mask,
    threadgroup const IdxQtHdr &hdr,
    uint r0,
    uint out_keys,
    uint jk,
    uint j_lim,
    uint tile_row,
    uint tile_col,
    uint out_fmt,
    device uchar *out_buf) {
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    uint h = pack2 ? (tile_row & 3u) : tile_row;
    if (h < heads) {
        a0 = max(s0.thread_elements()[0], 0.0f) * wh;
        a1 = max(s0.thread_elements()[1], 0.0f) * wh;
        a2 = max(s1.thread_elements()[0], 0.0f) * wh;
        a3 = max(s1.thread_elements()[1], 0.0f) * wh;
    }
    a0 += simd_shuffle_xor(a0, 2u);
    a0 += simd_shuffle_xor(a0, 4u);
    a1 += simd_shuffle_xor(a1, 2u);
    a1 += simd_shuffle_xor(a1, 4u);
    a2 += simd_shuffle_xor(a2, 2u);
    a2 += simd_shuffle_xor(a2, 4u);
    a3 += simd_shuffle_xor(a3, 2u);
    a3 += simd_shuffle_xor(a3, 4u);
    if (!pack2) {
        a0 += simd_shuffle_xor(a0, 16u);
        a1 += simd_shuffle_xor(a1, 16u);
        a2 += simd_shuffle_xor(a2, 16u);
        a3 += simd_shuffle_xor(a3, 16u);
    }
    bool writer = pack2 ? ((tile_row & 3u) == 0u) : (tile_row == 0u);
    if (!writer) return;
    uint qi = qi_base + (pack2 ? (tile_row >> 2u) : 0u);
    if (((g_mask >> qi) & 1u) == 0u) return;
    uint from = hdr.q_from[qi];
    uint to = hdr.q_to[qi];
    uint base = TREE ? hdr.q_base[qi] : 0u;
    ulong mask = TREE ? (ulong(hdr.q_mlo[qi]) | (ulong(hdr.q_mhi[qi]) << 32u)) : 0ull;
    ulong out_row = ulong(r0 + qi) * out_keys;
    uint k0 = jk + tile_col;
    uint k1 = k0 + 1u;
    uint k2 = k0 + 8u;
    uint k3 = k2 + 1u;
    if (k0 < j_lim) {
        bool vis = TREE ? idx_tree_vis(k0, base, mask, to) : (k0 >= from && k0 < to);
        kv_store1(out_buf, out_row + k0, vis ? a0 : -INFINITY, out_fmt);
    }
    if (k1 < j_lim) {
        bool vis = TREE ? idx_tree_vis(k1, base, mask, to) : (k1 >= from && k1 < to);
        kv_store1(out_buf, out_row + k1, vis ? a1 : -INFINITY, out_fmt);
    }
    if (k2 < j_lim) {
        bool vis = TREE ? idx_tree_vis(k2, base, mask, to) : (k2 >= from && k2 < to);
        kv_store1(out_buf, out_row + k2, vis ? a2 : -INFINITY, out_fmt);
    }
    if (k3 < j_lim) {
        bool vis = TREE ? idx_tree_vis(k3, base, mask, to) : (k3 >= from && k3 < to);
        kv_store1(out_buf, out_row + k3, vis ? a3 : -INFINITY, out_fmt);
    }
}

// Query-tiled Metal MMA indexer sharing K tiles across rows.
template <uint K_FMT, uint Q_TILES, uint BK, uint STRIDE, typename T, typename T4, typename Mat8, bool TREE = false>
static inline void idx_qt_mma_body(
    thread const IdxParams &p,
    uint3 tg,
    uint tid,
    threadgroup IdxQtSmem<Q_TILES, BK, STRIDE, T> &sm) {
    constexpr uint Q_ROWS = IDX_WARPS * Q_TILES * 8u;
    bool pack2 = (p.heads <= 4u);
    uint h_stride = pack2 ? 4u : 8u;
    uint bq = Q_ROWS / h_stride;
    uint r0 = tg.y * bq;
    uint j_begin = tg.x * p.tile_keys;
    uint j_end = min(j_begin + p.tile_keys, p.out_keys);
    if (r0 >= p.rows || j_begin >= j_end) return;
    uint nr = min(bq, p.rows - r0);

    if (tid == 0u) {
        uint min_from = p.out_keys;
        uint max_to = 0u;
        uint ng = 0u;
        uint empty_mask = 0u;
        for (uint i = 0u; i < nr; i++) {
            uint slot = 0u, from = 0u, to = 0u;
            if constexpr (TREE) {
                uint base = 0u;
                ulong mask = 0ull;
                idx_tree_meta(p.positions, r0 + i, p.live_keys, base, mask, to);
                sm.h.q_base[i] = base;
                sm.h.q_mlo[i] = uint(mask);
                sm.h.q_mhi[i] = uint(mask >> 32u);
                sm.h.q_from[i] = 0u;
                sm.h.q_to[i] = to;
                if (to == 0u) {
                    empty_mask |= (1u << i);
                    continue;
                }
                slot = p.slots[r0 + i];
                from = 0u;
            } else {
                IdxWindow win = idx_row_window(r0 + i, p);
                slot = win.slot;
                from = win.from;
                to = win.to;
                sm.h.q_from[i] = from;
                sm.h.q_to[i] = to;
            }
            if (from < min_from) min_from = from;
            if (to > max_to) max_to = to;
            uint g = 0u;
            for (; g < ng; g++) {
                if (sm.h.grp_slot[g] == slot) break;
            }
            if (g == ng) {
                sm.h.grp_slot[ng] = slot;
                sm.h.grp_mask[ng] = 1u << i;
                sm.h.grp_from[ng] = from;
                sm.h.grp_to[ng] = to;
                ng++;
            } else {
                sm.h.grp_mask[g] |= 1u << i;
                if (from < sm.h.grp_from[g]) sm.h.grp_from[g] = from;
                if (to > sm.h.grp_to[g]) sm.h.grp_to[g] = to;
            }
        }
        sm.h.n_groups = ng;
        sm.h.min_from = min_from;
        sm.h.max_to = max_to;
        sm.h.empty_mask = empty_mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (j_begin >= sm.h.max_to || j_end <= sm.h.min_from) {
        uint span = j_end - j_begin;
        uint tot = nr * span;
        for (uint idx = tid; idx < tot; idx += IDX_THREADS) {
            uint qi = idx / span;
            uint j = j_begin + (idx - qi * span);
            kv_store1(p.out_buf, ulong(r0 + qi) * p.out_keys + j, -INFINITY, p.out_fmt);
        }
        return;
    }

    if constexpr (TREE) {
        uint em = sm.h.empty_mask;
        if (em != 0u) {
            uint span = j_end - j_begin;
            for (uint qi = 0u; qi < nr; qi++) {
                if (((em >> qi) & 1u) != 0u) {
                    ulong out_row = ulong(r0 + qi) * p.out_keys;
                    for (uint idx = tid; idx < span; idx += IDX_THREADS) {
                        kv_store1(p.out_buf, out_row + j_begin + idx, -INFINITY, p.out_fmt);
                    }
                }
            }
        }
    }

    if (tid < Q_ROWS) {
        uint qi = tid / h_stride;
        uint hi = tid - qi * h_stride;
        sm.w_s[tid] = (qi < nr && hi < p.heads)
            ? idx_load1_plain(p.w_buf, ulong(r0 + qi) * p.heads + hi, p.w_fmt)
            : 0.0f;
    }
    uint q4_dim = p.dim >> 2u;
    uint tot_q = Q_ROWS * q4_dim;
    for (uint idx = tid; idx < tot_q; idx += IDX_THREADS) {
        uint qr = idx / q4_dim;
        uint q4 = idx - qr * q4_dim;
        uint qi = qr / h_stride;
        uint hi = qr - qi * h_stride;
        T4 qv = T4(0);
        if (qi < nr && hi < p.heads) {
            ulong qoff = (ulong(r0 + qi) * p.heads + hi) * p.dim + ulong(q4) * 4ull;
            qv = T4(kv_load4_plain(p.q_buf, qoff, p.q_fmt));
        }
        *(threadgroup T4 *)(sm.q_s + qr * STRIDE + q4 * 4u) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    uint q_per_warp = bq >> 2u;
    uint warp_q0 = simd * q_per_warp;
    uint warp_mask = ((1u << q_per_warp) - 1u) << warp_q0;

    for (uint pass = 0u; pass < sm.h.n_groups; pass++) {
        uint cur_slot = sm.h.grp_slot[pass];
        uint g_mask = sm.h.grp_mask[pass];
        uint g_from = sm.h.grp_from[pass];
        uint g_to = sm.h.grp_to[pass];
        bool warp_active = (g_mask & warp_mask) != 0u;

        for (uint j0 = j_begin; j0 < j_end; j0 += BK) {
            uint j_lim = min(j0 + BK, j_end);
            if (j0 >= g_to || j_lim <= g_from) {
                if (warp_active) {
                    uint span = j_lim - j0;
                    for (uint q = 0u; q < q_per_warp; q++) {
                        uint qi = warp_q0 + q;
                        if (((g_mask >> qi) & 1u) != 0u && lane < span) {
                            kv_store1(
                                p.out_buf,
                                ulong(r0 + qi) * p.out_keys + j0 + lane,
                                -INFINITY,
                                p.out_fmt);
                        }
                    }
                }
                continue;
            }

            idx_load_k_tile<K_FMT, BK, STRIDE, T, T4>(
                p, cur_slot, j0, g_from, g_to, j_lim, tid, IDX_THREADS, sm.k_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_active) {
                uint q_base0 = simd * (Q_TILES * 8u);
                for (uint k_off = 0u; k_off < BK; k_off += 16u) {
                    uint jk = j0 + k_off;
                    if (jk >= j_lim) break;
                    simdgroup_float8x8 s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 s01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 s10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 s11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint d = 0u; d < p.dim; d += 8u) {
                        Mat8 kb0, kb1, qa0;
                        simdgroup_load(kb0, sm.k_s + k_off * STRIDE + d, STRIDE, ulong2(0, 0), true);
                        simdgroup_load(kb1, sm.k_s + (k_off + 8u) * STRIDE + d, STRIDE, ulong2(0, 0), true);
                        simdgroup_load(qa0, sm.q_s + q_base0 * STRIDE + d, STRIDE);
                        simdgroup_multiply_accumulate(s00, qa0, kb0, s00);
                        simdgroup_multiply_accumulate(s01, qa0, kb1, s01);
                        if constexpr (Q_TILES == 2u) {
                            Mat8 qa1;
                            simdgroup_load(qa1, sm.q_s + (q_base0 + 8u) * STRIDE + d, STRIDE);
                            simdgroup_multiply_accumulate(s10, qa1, kb0, s10);
                            simdgroup_multiply_accumulate(s11, qa1, kb1, s11);
                        }
                    }
                    idx_qt_finish_tile<TREE>(
                        s00, s01, sm.w_s[q_base0 + tile_row], p.heads, pack2,
                        q_base0 / h_stride, g_mask, sm.h,
                        r0, p.out_keys, jk, j_lim, tile_row, tile_col, p.out_fmt, p.out_buf);
                    if constexpr (Q_TILES == 2u) {
                        idx_qt_finish_tile<TREE>(
                            s10, s11, sm.w_s[q_base0 + 8u + tile_row], p.heads, pack2,
                            (q_base0 + 8u) / h_stride, g_mask, sm.h,
                            r0, p.out_keys, jk, j_lim, tile_row, tile_col, p.out_fmt, p.out_buf);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

IDX_ENTRY(idx_qt_128_f32, IdxQtSmem, idx_qt_mma_body, KV_F32, 1u, 16u, 136u, float, float4, simdgroup_float8x8, false)
IDX_ENTRY(idx_qt_128_bf16, IdxQtSmem, idx_qt_mma_body, KV_BF16, 2u, 32u, 136u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_qt_128_f16, IdxQtSmem, idx_qt_mma_body, KV_F16, 2u, 32u, 136u, half, half4, simdgroup_half8x8, false)
IDX_ENTRY(idx_qt_128_fp8, IdxQtSmem, idx_qt_mma_body, KV_FP8, 2u, 32u, 136u, half, half4, simdgroup_half8x8, false)

IDX_ENTRY(tidx_qt_128_f32, IdxQtSmem, idx_qt_mma_body, KV_F32, 1u, 16u, 136u, float, float4, simdgroup_float8x8, true)
IDX_ENTRY(tidx_qt_128_bf16, IdxQtSmem, idx_qt_mma_body, KV_BF16, 2u, 32u, 136u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_qt_128_f16, IdxQtSmem, idx_qt_mma_body, KV_F16, 2u, 32u, 136u, half, half4, simdgroup_half8x8, true)
IDX_ENTRY(tidx_qt_128_fp8, IdxQtSmem, idx_qt_mma_body, KV_FP8, 2u, 32u, 136u, half, half4, simdgroup_half8x8, true)
