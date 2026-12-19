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

static inline IdxWindow idx_row_window(
    uint row,
    uint ragged,
    uint masked,
    uint out_keys,
    uint live_keys,
    uint queries,
    uint past,
    uint back,
    uint ahead,
    device const uint *slots,
    device const uint *positions) {
    IdxWindow w = {0u, 0u, out_keys};
    if (ragged == 1u) {
        w.slot = slots[row];
        w.to = live_keys;
        if (masked == 1u) {
            uint pos = positions[row];
            if (pos < w.to) w.to = pos + 1u;
        }
    } else {
        w.slot = row / queries;
        if (masked == 1u) {
            uint pos = past + (row % queries);
            if (pos > back) w.from = pos - back;
            if (out_keys > pos && out_keys - pos - 1u > ahead) w.to = pos + ahead + 1u;
        }
    }
    return w;
}

template <uint HQ, uint BK, uint STRIDE, typename T>
struct IdxSmem {
    T q_s[HQ * STRIDE];
    T k_s[IDX_WARPS * BK * STRIDE];
    float w_s[HQ];
    float acc_s[IDX_MAX_TILE];
};

// Simdgroup-matrix Lightning Indexer scoring kernel.
template <uint K_FMT, uint HQ, uint BK, uint STRIDE, typename T, typename T4, typename Mat8>
static inline void idx_mma_body(
    device const uchar *q_buf,
    device const uchar *k_buf,
    device const uchar *w_buf,
    device const uint *slots,
    device const uint *positions,
    device const uint *page_table,
    device uchar *out_buf,
    uint rows,
    uint out_keys,
    uint live_keys,
    uint heads,
    uint dim,
    uint tile_keys,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    uint queries,
    uint past,
    uint back,
    uint ahead,
    uint flags,
    uint3 tg,
    uint tid,
    threadgroup IdxSmem<HQ, BK, STRIDE, T> &sm) {
    uint kept_mode = flags & 3u;
    uint ragged = (flags >> 2u) & 1u;
    uint masked = (flags >> 3u) & 1u;
    uint q_fmt = (flags >> 4u) & 3u;
    uint w_fmt = (flags >> 6u) & 3u;
    uint out_fmt = (flags >> 8u) & 3u;

    uint row = tg.y;
    uint j_begin = tg.x * tile_keys;
    uint j_end = min(j_begin + tile_keys, out_keys);
    if (row >= rows || j_begin >= j_end) return;

    IdxWindow win = idx_row_window(
        row, ragged, masked, out_keys, live_keys, queries, past, back, ahead, slots, positions);
    uint slot = win.slot;
    uint from = win.from;
    uint to = win.to;

    ulong out_row = ulong(row) * out_keys;
    if (j_begin >= to || j_end <= from) {
        for (uint j = j_begin + tid; j < j_end; j += IDX_THREADS) {
            kv_store1(out_buf, out_row + j, -INFINITY, out_fmt);
        }
        return;
    }

    bool multi = (heads > HQ);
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
    uint q4_dim = dim >> 2u;
    threadgroup T *k_mine = sm.k_s + simd * (BK * STRIDE);

    for (uint hc = 0u; hc < heads; hc += HQ) {
        uint nh = min(HQ, heads - hc);
        uint nh_pad = (nh + 7u) & ~7u;
        if (tid < nh) {
            sm.w_s[tid] = idx_load1_plain(w_buf, ulong(row) * heads + hc + tid, w_fmt);
        } else if (tid < HQ) {
            sm.w_s[tid] = 0.0f;
        }
        uint tot_q = nh_pad * q4_dim;
        for (uint idx = tid; idx < tot_q; idx += IDX_THREADS) {
            uint h = idx / q4_dim;
            uint q4 = idx - h * q4_dim;
            T4 qv = T4(0);
            if (h < nh) {
                ulong qoff = (ulong(row) * heads + hc + h) * dim + ulong(q4) * 4ull;
                qv = T4(kv_load4_plain(q_buf, qoff, q_fmt));
            }
            *(threadgroup T4 *)(sm.q_s + h * STRIDE + q4 * 4u) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j0 = j_begin + simd * BK; j0 < j_end; j0 += IDX_WARPS * BK) {
            if (j0 >= to || j0 + BK <= from) {
                if (!multi && lane < BK && j0 + lane < j_end) {
                    kv_store1(out_buf, out_row + j0 + lane, -INFINITY, out_fmt);
                }
                continue;
            }
            uint tot_k = BK * q4_dim;
            for (uint idx = lane; idx < tot_k; idx += 32u) {
                uint kr = idx / q4_dim;
                uint q4 = idx - kr * q4_dim;
                uint j = j0 + kr;
                T4 kv = T4(0);
                if (j >= from && j < to && j < j_end) {
                    uint krow = (ragged == 1u)
                        ? kv_kept_row(slot, j, kept_mode, kept_param, page_shift, page_mask, page_table)
                        : (slot * out_keys + j);
                    ulong koff = ulong(krow) * dim + ulong(q4) * 4ull;
                    if constexpr (sizeof(T) == 2u) {
                        kv = kv_load4_h4<K_FMT>(k_buf, koff);
                    } else {
                        kv = kv_load4_f32<K_FMT>(k_buf, koff);
                    }
                }
                *(threadgroup T4 *)(k_mine + kr * STRIDE + q4 * 4u) = kv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            for (uint h0 = 0u; h0 < nh_pad; h0 += 8u) {
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint d = 0u; d < dim; d += 8u) {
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
                        float v = (k0 >= from && k0 < to) ? acc0 : -INFINITY;
                        kv_store1(out_buf, out_row + k0, v, out_fmt);
                    }
                    if (k1 < j_end) {
                        float v = (k1 >= from && k1 < to) ? acc1 : -INFINITY;
                        kv_store1(out_buf, out_row + k1, v, out_fmt);
                    }
                    if constexpr (BK == 16u) {
                        uint k2 = j0 + 8u + tile_col;
                        uint k3 = k2 + 1u;
                        if (k2 < j_end) {
                            float v = (k2 >= from && k2 < to) ? acc2 : -INFINITY;
                            kv_store1(out_buf, out_row + k2, v, out_fmt);
                        }
                        if (k3 < j_end) {
                            float v = (k3 >= from && k3 < to) ? acc3 : -INFINITY;
                            kv_store1(out_buf, out_row + k3, v, out_fmt);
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
            float v = (j >= from && j < to) ? sm.acc_s[idx] : -INFINITY;
            kv_store1(out_buf, out_row + j, v, out_fmt);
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

#define IDX_ENTRY(NAME, SMEM, BODY, FMT, P0, BK, STRIDE, T, T4, MAT)                         \
    kernel void NAME(IDX_ARGS) {                                                             \
        threadgroup SMEM<P0, BK, STRIDE, T> sm;                                              \
        BODY<FMT, P0, BK, STRIDE, T, T4, MAT>(                                               \
            q_buf, k_buf, w_buf, slots, positions, page_table, out_buf, rows, out_keys,      \
            live_keys, heads, dim, tile_keys, kept_param, page_shift, page_mask, queries,    \
            past, back, ahead, flags, tg, tid, sm);                                          \
    }

IDX_ENTRY(idx_128_f32, IdxSmem, idx_mma_body, KV_F32, 16u, 8u, 136u, float, float4, simdgroup_float8x8)
IDX_ENTRY(idx_128_bf16, IdxSmem, idx_mma_body, KV_BF16, 32u, 16u, 136u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_128_f16, IdxSmem, idx_mma_body, KV_F16, 32u, 16u, 136u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_128_fp8, IdxSmem, idx_mma_body, KV_FP8, 32u, 16u, 136u, half, half4, simdgroup_half8x8)

IDX_ENTRY(idx_256_f32, IdxSmem, idx_mma_body, KV_F32, 8u, 8u, 264u, float, float4, simdgroup_float8x8)
IDX_ENTRY(idx_256_bf16, IdxSmem, idx_mma_body, KV_BF16, 16u, 8u, 264u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_256_f16, IdxSmem, idx_mma_body, KV_F16, 16u, 8u, 264u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_256_fp8, IdxSmem, idx_mma_body, KV_FP8, 16u, 8u, 264u, half, half4, simdgroup_half8x8)

constant uint IDX_QT_MAX_Q = 16u;

struct IdxQtHdr {
    uint n_groups;
    uint min_from;
    uint max_to;
    uint q_from[IDX_QT_MAX_Q];
    uint q_to[IDX_QT_MAX_Q];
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

static inline void idx_qt_finish_tile(
    simdgroup_float8x8 s0,
    simdgroup_float8x8 s1,
    float wh,
    uint heads,
    bool pack2,
    uint qi_base,
    uint g_mask,
    threadgroup const uint *q_from,
    threadgroup const uint *q_to,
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
    uint from = q_from[qi];
    uint to = q_to[qi];
    ulong out_row = ulong(r0 + qi) * out_keys;
    uint k0 = jk + tile_col;
    uint k1 = k0 + 1u;
    uint k2 = k0 + 8u;
    uint k3 = k2 + 1u;
    if (k0 < j_lim) {
        kv_store1(out_buf, out_row + k0, (k0 >= from && k0 < to) ? a0 : -INFINITY, out_fmt);
    }
    if (k1 < j_lim) {
        kv_store1(out_buf, out_row + k1, (k1 >= from && k1 < to) ? a1 : -INFINITY, out_fmt);
    }
    if (k2 < j_lim) {
        kv_store1(out_buf, out_row + k2, (k2 >= from && k2 < to) ? a2 : -INFINITY, out_fmt);
    }
    if (k3 < j_lim) {
        kv_store1(out_buf, out_row + k3, (k3 >= from && k3 < to) ? a3 : -INFINITY, out_fmt);
    }
}

// Query-tiled Metal MMA indexer sharing K tiles across rows.
template <uint K_FMT, uint Q_TILES, uint BK, uint STRIDE, typename T, typename T4, typename Mat8>
static inline void idx_qt_mma_body(
    device const uchar *q_buf,
    device const uchar *k_buf,
    device const uchar *w_buf,
    device const uint *slots,
    device const uint *positions,
    device const uint *page_table,
    device uchar *out_buf,
    uint rows,
    uint out_keys,
    uint live_keys,
    uint heads,
    uint dim,
    uint tile_keys,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    uint queries,
    uint past,
    uint back,
    uint ahead,
    uint flags,
    uint3 tg,
    uint tid,
    threadgroup IdxQtSmem<Q_TILES, BK, STRIDE, T> &sm) {
    constexpr uint Q_ROWS = IDX_WARPS * Q_TILES * 8u;
    uint kept_mode = flags & 3u;
    uint ragged = (flags >> 2u) & 1u;
    uint masked = (flags >> 3u) & 1u;
    uint q_fmt = (flags >> 4u) & 3u;
    uint w_fmt = (flags >> 6u) & 3u;
    uint out_fmt = (flags >> 8u) & 3u;

    bool pack2 = (heads <= 4u);
    uint h_stride = pack2 ? 4u : 8u;
    uint bq = Q_ROWS / h_stride;
    uint r0 = tg.y * bq;
    uint j_begin = tg.x * tile_keys;
    uint j_end = min(j_begin + tile_keys, out_keys);
    if (r0 >= rows || j_begin >= j_end) return;
    uint nr = min(bq, rows - r0);

    if (tid == 0u) {
        uint min_from = out_keys;
        uint max_to = 0u;
        uint ng = 0u;
        for (uint i = 0u; i < nr; i++) {
            IdxWindow win = idx_row_window(
                r0 + i, ragged, masked, out_keys, live_keys, queries, past, back, ahead, slots,
                positions);
            uint slot = win.slot;
            uint from = win.from;
            uint to = win.to;
            sm.h.q_from[i] = from;
            sm.h.q_to[i] = to;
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
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (j_begin >= sm.h.max_to || j_end <= sm.h.min_from) {
        uint span = j_end - j_begin;
        uint tot = nr * span;
        for (uint idx = tid; idx < tot; idx += IDX_THREADS) {
            uint qi = idx / span;
            uint j = j_begin + (idx - qi * span);
            kv_store1(out_buf, ulong(r0 + qi) * out_keys + j, -INFINITY, out_fmt);
        }
        return;
    }

    if (tid < Q_ROWS) {
        uint qi = tid / h_stride;
        uint hi = tid - qi * h_stride;
        sm.w_s[tid] = (qi < nr && hi < heads)
            ? idx_load1_plain(w_buf, ulong(r0 + qi) * heads + hi, w_fmt)
            : 0.0f;
    }
    uint q4_dim = dim >> 2u;
    uint tot_q = Q_ROWS * q4_dim;
    for (uint idx = tid; idx < tot_q; idx += IDX_THREADS) {
        uint qr = idx / q4_dim;
        uint q4 = idx - qr * q4_dim;
        uint qi = qr / h_stride;
        uint hi = qr - qi * h_stride;
        T4 qv = T4(0);
        if (qi < nr && hi < heads) {
            ulong qoff = (ulong(r0 + qi) * heads + hi) * dim + ulong(q4) * 4ull;
            qv = T4(kv_load4_plain(q_buf, qoff, q_fmt));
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
                                out_buf,
                                ulong(r0 + qi) * out_keys + j0 + lane,
                                -INFINITY,
                                out_fmt);
                        }
                    }
                }
                continue;
            }

            uint tot_k = BK * q4_dim;
            for (uint idx = tid; idx < tot_k; idx += IDX_THREADS) {
                uint kr = idx / q4_dim;
                uint q4 = idx - kr * q4_dim;
                uint j = j0 + kr;
                T4 kv = T4(0);
                if (j >= g_from && j < g_to && j < j_lim) {
                    uint krow = (ragged == 1u)
                        ? kv_kept_row(cur_slot, j, kept_mode, kept_param, page_shift, page_mask, page_table)
                        : (cur_slot * out_keys + j);
                    ulong koff = ulong(krow) * dim + ulong(q4) * 4ull;
                    if constexpr (sizeof(T) == 2u) {
                        kv = kv_load4_h4<K_FMT>(k_buf, koff);
                    } else {
                        kv = kv_load4_f32<K_FMT>(k_buf, koff);
                    }
                }
                *(threadgroup T4 *)(sm.k_s + kr * STRIDE + q4 * 4u) = kv;
            }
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
                    for (uint d = 0u; d < dim; d += 8u) {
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
                    idx_qt_finish_tile(
                        s00, s01, sm.w_s[q_base0 + tile_row], heads, pack2,
                        q_base0 / h_stride, g_mask, sm.h.q_from, sm.h.q_to,
                        r0, out_keys, jk, j_lim, tile_row, tile_col, out_fmt, out_buf);
                    if constexpr (Q_TILES == 2u) {
                        idx_qt_finish_tile(
                            s10, s11, sm.w_s[q_base0 + 8u + tile_row], heads, pack2,
                            (q_base0 + 8u) / h_stride, g_mask, sm.h.q_from, sm.h.q_to,
                            r0, out_keys, jk, j_lim, tile_row, tile_col, out_fmt, out_buf);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

IDX_ENTRY(idx_qt_128_f32, IdxQtSmem, idx_qt_mma_body, KV_F32, 1u, 16u, 136u, float, float4, simdgroup_float8x8)
IDX_ENTRY(idx_qt_128_bf16, IdxQtSmem, idx_qt_mma_body, KV_BF16, 2u, 32u, 136u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_qt_128_f16, IdxQtSmem, idx_qt_mma_body, KV_F16, 2u, 32u, 136u, half, half4, simdgroup_half8x8)
IDX_ENTRY(idx_qt_128_fp8, IdxQtSmem, idx_qt_mma_body, KV_FP8, 2u, 32u, 136u, half, half4, simdgroup_half8x8)
