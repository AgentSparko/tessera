// Accumulates a tile into `acc` via 8x8 MMA.
template <uint K2, uint BOOK, uint TM, bool INDEXED, typename E, uint XS_S, uint WS_S>
static inline void tm_pf_accum(
    device const float *x, device const float *su, TmWalk walk, TmWordMap wm,
    uint k, uint r0, uint nr, uint repeat, bool turned, uint simd, uint lane, uint wr0,
    threadgroup E *wown, threadgroup E xs[TM * 8u][XS_S], threadgroup const uint *row_ids,
    thread simdgroup_float8x8 acc[TM][2]) {
    constexpr uint tw = 4u * K2;
    uint wr1 = wr0 + WS_S, wr8 = wr0 + 8u * WS_S, wr9 = wr8 + WS_S;

    tm_zero_acc<TM>(acc);

    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        tm_pf_stage<TM, INDEXED, E, XS_S>(
            x, su, k, b, r0, nr, repeat, turned, simd, 8u, lane, xs, row_ids);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint *tiles = (device const uint *)gb;
        uint raw = (K2 <= 8u && (K2 == 8u || lane < tw)) ? tiles[simd * tw + lane] : 0u;
        for (uint u = 0u; u < 8u; u++) {
            half4 wa, wb;
            if constexpr (K2 > 8u) {
                device const uint *tp = tiles + (u * 8u + simd) * tw;
                tm_decode_words<K2, BOOK>(
                    tp[wm.i0], tp[wm.i1], wm.sh, 32u - wm.sh, 26u - wm.sh, wa, wb, nullptr, tp[wm.i2]);
            } else {
                uint next = (u + 1u < 8u && (K2 == 8u || lane < tw))
                                ? tiles[((u + 1u) * 8u + simd) * tw + lane] : 0u;
                tm_decode_tile<K2, BOOK>(raw, wm, wa, wb);
                raw = next;
            }
            wown[wr0] = E(wa.x); wown[wr1] = E(wa.y); wown[wr8] = E(wa.z); wown[wr9] = E(wa.w);
            wown[wr0 + 8u] = E(wb.x); wown[wr1 + 8u] = E(wb.y);
            wown[wr8 + 8u] = E(wb.z); wown[wr9 + 8u] = E(wb.w);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
                simdgroup_matrix<E, 8, 8> tb0, tb1;
                simdgroup_load(tb0, wown + k8 * WS_S, WS_S);
                simdgroup_load(tb1, wown + k8 * WS_S + 8u, WS_S);
                for (uint tm = 0u; tm < TM; tm++) {
                    simdgroup_matrix<E, 8, 8> ta;
                    simdgroup_load(ta, &xs[tm * 8u][u * 16u + k8], XS_S);
                    simdgroup_multiply_accumulate(acc[tm][0], ta, tb0, acc[tm][0]);
                    simdgroup_multiply_accumulate(acc[tm][1], ta, tb1, acc[tm][1]);
                }
            }
        }
        gb += walk.stride;
    }
}

// Accumulates contiguous or indexed rows via 8x8 MMA.
template <uint K, uint BOOK, uint TM, bool INDEXED>
static inline void tm_pf_tile(
    device const float *x, device const float *su, TmWalk walk, TmWordMap wm,
    uint k, uint r0, uint nr, uint repeat, bool turned, uint simd, uint lane, uint wr0,
    threadgroup float *wown, threadgroup float xs[TM * 8u][TM_XS_STRIDE],
    threadgroup const uint *row_ids) {
    simdgroup_float8x8 acc[TM][2];
    tm_pf_accum<K, BOOK, TM, INDEXED, float, TM_XS_STRIDE, TM_WS_STRIDE>(
        x, su, walk, wm, k, r0, nr, repeat, turned, simd, lane, wr0, wown, xs, row_ids, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tm = 0u; tm < TM; tm++) {
        simdgroup_store(acc[tm][0], &xs[tm * 8u][simd * 16u], TM_XS_STRIDE);
        simdgroup_store(acc[tm][1], &xs[tm * 8u][simd * 16u + 8u], TM_XS_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Picked matrix slice for output `ob` and split `p`.
template <uint K2>
static inline TmWalk tm_picked_walk_sk(
    device const uchar *w, device const uchar *mat, uint n, uint k, uint ks, uint ob, uint p) {
    uint total = k >> 7u;
    uint base_b = total / ks;
    uint rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first = p * base_b + min(p, rem_b);
    uint side = *(device const uint *)(w + 8u);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    ulong local = input_side ? (ulong(first) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(first) * 64u);
    ulong stride = (input_side ? ulong(n >> 1u) : 64ull) * ulong(16u * K2);
    return {blocks, first, stride, mat + local * (16u * K2)};
}

// Weight blocks of one picked matrix for output `ob`.
template <uint K2>
static inline TmWalk tm_picked_walk(
    device const uchar *w, device const uchar *mat, uint n, uint k, uint ob) {
    return tm_picked_walk_sk<K2>(w, mat, n, k, 1u, ob, 0u);
}

// Matrix `e` of a set, and its half-bit width `ek`.
static inline device const uchar *tm_picked_mat(
    device const uchar *w, uint n, uint k, uint bits, uint e, thread uint &ek) {
    if (bits == 0u) {
        device const uchar *meta = w + TM_MIX_TABLE + ulong(e) * TM_MIX_ROW;
        ek = *(device const uint *)(meta + 8u) << 1u;
        return w + *(device const ulong *)meta;
    }
    ek = bits;
    uint side = *(device const uint *)(w + 8u);
    if (side & TM_PAGED) return w + *(device const ulong *)(w + TM_TABLE + ulong(e) * 8u);
    return w + TM_HEAD + ulong(e) * ulong(k >> 4u) * ulong(n >> 4u) * ulong(16u * bits);
}

// Applies optional scale, SiLU gate or ReLU^2 post-op.
static inline float4 tm_pick_post(
    float4 y, uint post, device const float *extra, uint base, ulong off) {
    if (post == 1u) return y * *(device const float4 *)(extra + base);
    if (post == 2u) return (y / (1.0f + exp(-y))) * *(device const float4 *)(extra + off);
    if (post == 5u) {
        y = max(y, float4(0.0f));
        return y * y;
    }
    return y;
}

// Clamped tanh avoiding overflow in fast-math exp on Metal.
static inline float4 tm_tanh4(float4 v) {
    return tanh(clamp(v, float4(-10.0f), float4(10.0f)));
}

// Applies full picked post-op set including softcap and clamp variants.
static inline float4 tm_pick_post_cap(
    float4 y, uint post, float cap, device const float *extra, uint base, ulong off) {
    if (post == 3u) return cap * tm_tanh4(y * (1.0f / cap));
    if (post == 4u) {
        float4 h = (cap * tm_tanh4(y * (1.0f / cap))) * 0.5f;
        return (h + h * tm_tanh4(y * 0.5f)) * *(device const float4 *)(extra + off);
    }
    if (post == 6u) return clamp(y, float4(-cap), float4(cap));
    if (post == 7u) {
        float4 g = min(y, float4(cap));
        return (g / (1.0f + exp(-g))) * *(device const float4 *)(extra + off);
    }
    return tm_pick_post(y, post, extra, base, off);
}

// One output row and block on its picked matrix.
template <uint K, uint BOOK, bool TURNED>
static inline void tm_picked_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint repeat, uint post, uint e, uint ob, uint r, uint tid,
    threadgroup half xs[4][128], threadgroup const ushort *lut = nullptr) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    device const float *xr = x + ulong(r / repeat) * k;
    float acc0 = 0.0f, acc1 = 0.0f;
    tm_dec1_run<K, BOOK>(xr, su + ulong(e) * k, TURNED, walk, wm, simd, lane, xs, acc0, acc1, lut);
    acc0 += simd_shuffle_xor(acc0, ushort(1u)); acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u)); acc1 += simd_shuffle_xor(acc1, ushort(2u));
    acc0 *= tm_book_scale<BOOK>(); acc1 *= tm_book_scale<BOOK>();
    uint lcol = (simd << 4u) + cc;
    if constexpr (!TURNED) {
        if (rr == 0u) {
            device float *row = out + ulong(r) * n + (ob << 7u);
            row[lcol] = acc0; row[lcol + 8u] = acc1;
        }
    } else {
        threadgroup float *os = (threadgroup float *)&xs[0][0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rr == 0u) { os[lcol] = acc0; os[lcol + 8u] = acc1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            uint base = (ob << 7u) + (lane << 2u);
            float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
            float4 y = tm_turn_out(tm_get4(os + (lane << 2u)), sc, lane);
            *(device float4 *)(out + ulong(r) * n + base) = tm_pick_post(y, post, extra, base, ulong(r) * n + base);
        }
    }
}

#define TM_PICKED_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device const float *su [[buffer(3)]], \
    device const float *sv [[buffer(4)]], device const float *extra [[buffer(5)]], \
    device float *out [[buffer(6)]], constant uint &rows [[buffer(7)]], \
    constant uint &n [[buffer(8)]], constant uint &k [[buffer(9)]], \
    constant uint &count [[buffer(10)]], constant uint &repeat [[buffer(11)]], \
    constant uint &first [[buffer(12)]], constant uint &bits [[buffer(13)]], \
    constant uint &book [[buffer(14)]], constant uint &turned [[buffer(15)]], \
    constant uint &post [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define TM_PICKED_PF_ARGS \
    TM_PICKED_ARGS, constant float &cap [[buffer(17)]]

// Finds the group's matrix. Rows off this rank store zeros.
#define TM_PICKED_START \
    threadgroup union { half xs[4][128]; float os[128]; } smem; \
    uint ob = tg.x, r = tg.y; \
    if (ob >= (n >> 7u) || r >= rows) return; \
    uint raw_id = ids[r]; \
    if (raw_id < first || raw_id - first >= count) { \
        if (tid < 128u) out[ulong(r) * n + (ob << 7u) + tid] = 0.0f; \
        return; \
    } \
    uint e = raw_id - first, ek; \
    device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek);

#define TM_PICKED_CALL(K2, BOOK, TURNED, POST, LUT) \
    tm_picked_body<K2, BOOK, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, r, tid, smem.xs, LUT)
#define TM_PICKED_K(BOOK, TURNED, POST, LUT) TM_DISPATCH_K2(BOOK, ek, TM_PICKED_CALL, TURNED, POST, LUT)

#define TM_PICKED_BOOK(BOOK, _u) \
    if (turned) { TM_PICKED_K(BOOK, true, post, nullptr) } else { TM_PICKED_K(BOOK, false, 0u, nullptr) }

#define TM_PICKMIX_KERNEL(NAME, BOOK) \
    kernel void NAME(TM_PICKED_ARGS) { \
        (void)book; (void)turned; \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u]; \
        TM_PICKED_START \
        if constexpr (tm_uses_lut(BOOK)) tm_load_mul1_lut(mul1_lut, tid); \
        TM_PICKED_K(BOOK, true, post, tm_uses_lut(BOOK) ? mul1_lut : nullptr) \
    }

// Rotated experts, each at its own width.
TM_PICKMIX_KERNEL(tm_pickmix_mcg_t, TM_BOOK_MCG)
TM_PICKMIX_KERNEL(tm_pickmix_mul1_t, TM_BOOK_MUL1)
TM_PICKMIX_KERNEL(tm_pickmix_pmcgx_t, TM_BOOK_PMCGX)
TM_PICKMIX_KERNEL(tm_pickmix_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICKMIX_KERNEL(tm_pickmix_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

// Split-K partial product for one rotated picked matrix slice.
template <uint K, uint BOOK>
static inline void tm_picked_sk_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device float *partial,
    uint rows, uint n, uint k, uint repeat, uint ks, uint e, uint ob, uint p, uint r, uint tid,
    threadgroup half xs[4][128], threadgroup const ushort *lut = nullptr) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk_sk<K>(w, mat, n, k, ks, ob, p);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    ulong k_off = ulong(walk.first) << 7u;
    device const float *xr = x + ulong(r / repeat) * k + k_off;
    float acc0 = 0.0f, acc1 = 0.0f;
    tm_dec1_run<K, BOOK>(xr, su + ulong(e) * k + k_off, true, walk, wm, simd, lane, xs, acc0, acc1, lut);
    acc0 += simd_shuffle_xor(acc0, ushort(1u)); acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u)); acc1 += simd_shuffle_xor(acc1, ushort(2u));
    acc0 *= tm_book_scale<BOOK>(); acc1 *= tm_book_scale<BOOK>();
    if (rr == 0u) {
        uint lcol = (simd << 4u) + cc;
        device float *dst = partial + (ulong(p) * rows + r) * n + (ob << 7u);
        dst[lcol] = acc0; dst[lcol + 8u] = acc1;
    }
}

#define TM_PICK_SK_CALL(K2, BOOK, LUT) \
    tm_picked_sk_body<K2, BOOK>(x, w, mat, su, partial, rows, n, k, repeat, ks, e, ob, p, r, tid, xs, LUT)

#define TM_PICK_SK_KERNEL(NAME, BOOK) \
    kernel void NAME( \
        device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
        device const uint *ids [[buffer(2)]], device const float *su [[buffer(3)]], \
        device float *partial [[buffer(4)]], constant uint &rows [[buffer(5)]], \
        constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]], \
        constant uint &count [[buffer(8)]], constant uint &repeat [[buffer(9)]], \
        constant uint &first [[buffer(10)]], constant uint &bits [[buffer(11)]], \
        constant uint &ks [[buffer(12)]], uint3 tg [[threadgroup_position_in_grid]], \
        uint tid [[thread_index_in_threadgroup]]) { \
        threadgroup half xs[4][128]; \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u]; \
        uint ob = tg.x / ks, p = tg.x % ks, r = tg.y; \
        if (ob >= (n >> 7u) || r >= rows) return; \
        uint raw_id = ids[r]; \
        if (raw_id < first || raw_id - first >= count) return; \
        if constexpr (tm_uses_lut(BOOK)) tm_load_mul1_lut(mul1_lut, tid); \
        uint e = raw_id - first, ek; \
        device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek); \
        TM_DISPATCH_K2(BOOK, ek, TM_PICK_SK_CALL, tm_uses_lut(BOOK) ? mul1_lut : nullptr) \
    }

TM_PICK_SK_KERNEL(tm_pick_sk_mcg_t, TM_BOOK_MCG)
TM_PICK_SK_KERNEL(tm_pick_sk_mul1_t, TM_BOOK_MUL1)
TM_PICK_SK_KERNEL(tm_pick_sk_pmcgx_t, TM_BOOK_PMCGX)
TM_PICK_SK_KERNEL(tm_pick_sk_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICK_SK_KERNEL(tm_pick_sk_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

// Split-K reduction, Hadamard rotation and post-op for picked experts.
kernel void tm_pick_reduce(
    device const float *partial [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *sv [[buffer(2)]], device const float *extra [[buffer(3)]],
    device float *out [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &n [[buffer(6)]], constant uint &count [[buffer(7)]],
    constant uint &first [[buffer(8)]], constant uint &ks [[buffer(9)]],
    constant uint &post [[buffer(10)]], constant float &cap [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint ob = tg.x, r = tg.y;
    if (ob >= (n >> 7u) || r >= rows) return;
    uint base = (ob << 7u) + (lane << 2u), raw_id = ids[r];
    if (raw_id < first || raw_id - first >= count) {
        *(device float4 *)(out + ulong(r) * n + base) = float4(0.0f);
        return;
    }
    uint e = raw_id - first;
    float4 sum = float4(0.0f);
    ulong stride = ulong(rows) * n, off = ulong(r) * n + base;
    for (uint p = 0u; p < ks; p++) sum += *(device const float4 *)(partial + ulong(p) * stride + off);
    float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
    *(device float4 *)(out + off) =
        tm_pick_post_cap(tm_turn_out(sum, sc, lane), post, cap, extra, base, off);
}

// Picked experts of any width, book and rotation.
kernel void tm_picked_gen(TM_PICKED_ARGS) {
    TM_PICKED_START
    TM_BOOK_SWITCH(TM_PICKED_BOOK, 0)
}

// Groups routed rows by expert into fixed-size work tiles.
kernel void tm_pick_group(
    device const uint *ids [[buffer(0)]], device uint *meta [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &count [[buffer(3)]],
    constant uint &first [[buffer(4)]], constant uint &bm [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_counts[TM_MAX_GROUP_EXPERTS + 1u];
    threadgroup atomic_uint tg_cursor[TM_MAX_GROUP_EXPERTS + 1u];
    uint buckets = count + 1u;
    for (uint e = tid; e < buckets; e += 256u) {
        atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&tg_counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    threadgroup uint sg_c[9], sg_t[9];
    uint simd = tid >> 5u, lane = tid & 31u, carry_c = 0u, carry_t = 0u;
    for (uint base = 0u; base < buckets; base += 256u) {
        uint b = base + tid;
        uint c = (b < buckets) ? atomic_load_explicit(&tg_counts[b], memory_order_relaxed) : 0u;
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
            atomic_store_explicit(&tg_cursor[b], cur, memory_order_relaxed);
            for (uint off = 0u; off < c; off += bm) {
                tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
                tiles[3u * t0 + 2u] = min(bm, c - off); t0++;
            }
        }
        carry_c += sg_c[8]; carry_t += sg_t[8];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&tg_cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
}

constant uint TM_PF_WST_STRIDE = 20u;
constant uint TM_PF_XS_STRIDE = 136u;

// Rotates each tile's rows once into half, zeros past `nr`.
kernel void tm_pick_turn_x(
    device const float *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *su [[buffer(2)]], device half *xh [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &count [[buffer(6)]], constant uint &repeat [[buffer(7)]],
    constant uint &bm [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint blk = tg.x, t = tg.y;
    if (t >= ids[0] || blk >= (k >> 7u)) return;
    uint b = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    if (b == count) return;
    uint max_tiles = min(rows, rows / bm + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    uint simd = tid >> 5u, lane = tid & 31u;
    uint col = (blk << 7u) + (lane << 2u);
    float4 sc = *(device const float4 *)(su + ulong(b) * k + col);
    for (uint r = simd; r < bm; r += 8u) {
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = order[start + r] / repeat;
            v = tm_turn_in(*(device const float4 *)(x + ulong(xr) * k + col), sc, lane);
        }
        *(device half4 *)(xh + (ulong(t) * bm + r) * k + col) = half4(v);
    }
}

// Hoisted rotated picked tile with 256-thread half MMA.
template <uint K2, uint BOOK, uint TM, uint MAX_TM>
static inline void tm_pickmix_pf_body(
    device const half *xh, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint e, uint ob,
    uint nr, uint t, uint tid,
    threadgroup half xs[MAX_TM * 8u][TM_PF_XS_STRIDE],
    threadgroup half ws[8][16 * TM_PF_WST_STRIDE],
    threadgroup const uint *row_ids,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint bm = MAX_TM * 8u, tw = 4u * K2;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K2>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint i0 = wm.i0, i1 = wm.i1, i2 = wm.i2;
    simdgroup_float8x8 acc[TM][2];
    tm_zero_acc<TM>(acc);
    uint wt0 = cc * TM_PF_WST_STRIDE + (rr << 1u);
    uint wt1 = (cc + 8u) * TM_PF_WST_STRIDE + (rr << 1u);
    threadgroup half *wown = ws[simd];
    device const uchar *gb = walk.at;
    device const half *xt = xh + ulong(t) * bm * k;
    for (uint b = 0u; b < walk.blocks; b++) {
        if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = (b << 7u) + (lane << 2u);
        for (uint r = simd; r < TM * 8u; r += 8u) {
            *(threadgroup half4 *)(&xs[r][lane << 2u]) =
                (r < nr) ? *(device const half4 *)(xt + ulong(r) * k + col) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uint *tiles = (device const uint *)gb;
        for (uint u = 0u; u < 8u; u++) {
            uint at = (u * 8u + simd) * tw;
            half4 wa, wb;
            if constexpr (K2 == 8u) {
                tm_decode_tile<8u, BOOK>(tiles[at + lane], wm, wa, wb, lut);
            } else {
                uint w2 = (K2 > 8u) ? tiles[at + i2] : 0u;
                tm_decode_words<K2, BOOK>(tiles[at + i0], tiles[at + i1], sh, rsh, rsh3, wa, wb, lut, w2);
            }
            tm_pf_mma_step<TM, TM_PF_WST_STRIDE, TM_PF_XS_STRIDE>(
                wown, wt0, wt1, wa, wb, &xs[0][0], u, acc);
        }
        gb += walk.stride;
    }
    threadgroup float *os = (threadgroup float *)&xs[0][0];
    uint base = (ob << 7u) + (lane << 2u);
    float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
    for (uint tm = 0u; tm < TM; tm++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc[tm][0], os + simd * 16u, 128u);
        simdgroup_store(acc[tm][1], os + simd * 16u + 8u, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = tm * 8u + simd;
        if (r < nr) {
            uint rr_idx = row_ids[r];
            ulong off = ulong(rr_idx) * n + base;
            float4 y = tm_get4(os + simd * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
            *(device float4 *)(out + off) =
                tm_pick_post_cap(tm_turn_out(y, sc, lane), post, cap, extra, base, off);
        }
    }
}

// One general work tile using 8x8 f32 MMA.
template <uint K, uint BOOK, uint TM, bool TURNED>
static inline void tm_pick_pf_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv,
    device const float *extra, device float *out,
    uint n, uint k, uint repeat, uint post, float cap, uint e, uint ob,
    uint nr, uint tid,
    threadgroup float xs[TM * 8u][TM_XS_STRIDE],
    threadgroup float ws[8][16 * TM_WS_STRIDE],
    threadgroup const uint *row_ids) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    threadgroup float *wown = ws[simd];
    uint wr0 = (rr << 1u) * TM_WS_STRIDE + cc;
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = TURNED ? *(device const float4 *)(sv + ulong(e) * n + base) : float4(1.0f);

    tm_pf_tile<K, BOOK, TM, true>(
        x, su + ulong(e) * k, walk, wm, k, 0u, nr, repeat, TURNED, simd, lane, wr0, wown, xs, row_ids);
    for (uint r = simd; r < nr; r += 8u) {
        uint rr_idx = row_ids[r];
        ulong off = ulong(rr_idx) * n + base;
        float4 y = tm_get4(&xs[r][lane << 2u]) * tm_book_scale<BOOK>();
        if constexpr (TURNED) {
            y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
        }
        *(device float4 *)(out + off) = y;
    }
}

// Loads one tile from `ids` and zeros off-rank rows.
#define TM_PICK_TILE_START_EX(BM_ROWS, SWAP)                                                 \
    threadgroup uint row_ids[BM_ROWS];                                                       \
    uint t = (SWAP) ? tg.x : tg.y;                                                           \
    uint ob = (SWAP) ? tg.y : tg.x;                                                          \
    uint total = ids[0];                                                                     \
    if (ob >= (n >> 7u) || t >= total) return;                                               \
    uint bm = BM_ROWS;                                                                       \
    uint b = ids[1u + 3u * t];                                                               \
    uint start = ids[1u + 3u * t + 1u];                                                      \
    uint nr = ids[1u + 3u * t + 2u];                                                         \
    uint max_tiles = min(rows, (rows / bm) + count + 1u);                                    \
    device const uint *order = ids + 1u + 3u * max_tiles;                                    \
    if (b == count) {                                                                        \
        for (uint i = 0u; i < nr; i++) {                                                     \
            uint r = order[start + i];                                                       \
            if (tid < 128u) out[ulong(r) * n + (ob << 7u) + tid] = 0.0f;                     \
        }                                                                                    \
        return;                                                                              \
    }                                                                                        \
    if (tid < nr) row_ids[tid] = order[start + tid];                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    uint e = b;                                                                              \
    uint ek;                                                                                 \
    device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek);                           \
    (void)first;

#define TM_PICK_TILE_START(BM_ROWS) TM_PICK_TILE_START_EX(BM_ROWS, false)

// Grouped multi-row decode with multi-block parallel input staging.
template <uint K2, uint BOOK, uint M, uint KB, bool TURNED>
static inline void tm_pick_grp_body(
    device const float *x,
    device const uchar *w,
    device const uchar *mat,
    device const float *su,
    device const float *sv,
    device const float *extra,
    device float *out,
    uint n,
    uint k,
    uint repeat,
    uint post,
    uint e,
    uint ob,
    uint nr,
    uint tid,
    threadgroup half xs[8][128],
    threadgroup const uint *row_ids,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint tw = 4u * K2;
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint cc = lane >> 2u;
    uint rr = lane & 3u;
    uint put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    TmWalk walk = tm_picked_walk<K2>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    device const float *sue = su + ulong(e) * k;
    uint s_kb = simd / M;
    uint s_r = simd - s_kb * M;
    bool s_ok = (s_kb < KB) && (s_r < nr);
    uint my_xr = s_ok ? (row_ids[s_r] / repeat) : 0u;

    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    device const uchar *gb = walk.at;
    for (uint c0 = 0u; c0 < walk.blocks; c0 += KB) {
        uint nb = min(KB, walk.blocks - c0);
        if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_kb < nb) {
            half4 hv = half4(0.0h);
            if (s_r < nr) {
                uint col = ((c0 + s_kb) << 7u) + (lane << 2u);
                float4 v = *(device const float4 *)(x + ulong(my_xr) * k + col);
                if constexpr (TURNED) v = tm_turn_in(v, *(device const float4 *)(sue + col), lane);
                hv = half4(v);
            }
            tm_put_swiz(&xs[simd][put], hv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < nb; b++) {
            uint base_row = b * M;
            half2 h0[M], h1[M];
            #pragma unroll
            for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
            device const uint *tiles = (device const uint *)gb;
            constexpr uint U = (M == 1u && K2 <= 8u) ? 8u : 4u;
            for (uint u0 = 0u; u0 < 8u; u0 += U) {
                uint ra[U], rb[U], rc[U];
                #pragma unroll
                for (uint j = 0u; j < U; j++) {
                    tm_fetch_tile<K2>(tiles, ((u0 + j) * 8u + simd) * tw, lane, wm, ra[j], rb[j], rc[j]);
                }
                #pragma unroll
                for (uint j = 0u; j < U; j++) {
                    half4 wa, wb;
                    tm_decode_fetched<K2, BOOK>(ra[j], rb[j], rc[j], wm, sh, rsh, rsh3, wa, wb, lut);
                    uint xb = (u0 + j) * 16u + (rr << 2u);
                    #pragma unroll
                    for (uint r = 0u; r < M; r++) {
                        half4 xv = *(threadgroup const half4 *)(&xs[base_row + r][xb]);
                        h0[r] = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0[r]));
                        h1[r] = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1[r]));
                    }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                acc0[r] += float(h0[r].x) + float(h0[r].y);
                acc1[r] += float(h1[r].x) + float(h1[r].y);
            }
            gb += walk.stride;
        }
    }

    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u)); acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u)); acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= tm_book_scale<BOOK>(); acc1[r] *= tm_book_scale<BOOK>();
    }
    uint lcol = (simd << 4u) + cc;
    if constexpr (!TURNED) {
        if (rr == 0u) {
            uint ob0 = ob << 7u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) if (r < nr) {
                device float *row = out + ulong(row_ids[r]) * n + ob0;
                row[lcol] = acc0[r]; row[lcol + 8u] = acc1[r];
            }
        }
    } else {
        threadgroup float *os = (threadgroup float *)&xs[0][0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rr == 0u) {
            #pragma unroll
            for (uint r = 0u; r < M; r++) if (r < nr) {
                os[r * 128u + lcol] = acc0[r]; os[r * 128u + lcol + 8u] = acc1[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd < nr) {
            uint base = (ob << 7u) + (lane << 2u);
            float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
            ulong off = ulong(row_ids[simd]) * n + base;
            float4 y = tm_turn_out(tm_get4(os + simd * 128u + (lane << 2u)), sc, lane);
            *(device float4 *)(out + off) = tm_pick_post(y, post, extra, base, off);
        }
    }
}

#define TM_PICK_GRP_CALL(K2, BOOK, M, KB, TURNED, POST, LUT) \
    tm_pick_grp_body<K2, BOOK, M, KB, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, smem.xs, row_ids, LUT)
#define TM_PICK_GRP_K(BOOK, M, KB, TURNED, POST, LUT) TM_DISPATCH_K2(BOOK, ek, TM_PICK_GRP_CALL, M, KB, TURNED, POST, LUT)

#define TM_PICK_GRP_BOOK(BOOK, M, KB) \
    if (turned) { TM_PICK_GRP_K(BOOK, M, KB, true, post, nullptr) } else { TM_PICK_GRP_K(BOOK, M, KB, false, 0u, nullptr) }

#define TM_PICK_GRP_GEN_M(M, KB) TM_BOOK_SWITCH(TM_PICK_GRP_BOOK, M, KB)

#define TM_PICK_GRP_PAIR_KERNEL(NAME, BOOK) \
    kernel void NAME(TM_PICKED_ARGS) { \
        (void)book; (void)turned; \
        threadgroup union { half xs[8][128]; float os[4][128]; } smem; \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u]; \
        TM_PICK_TILE_START_EX(4u, true) \
        if constexpr (tm_uses_lut(BOOK)) tm_load_mul1_lut(mul1_lut, tid); \
        threadgroup const ushort *lut_p = tm_uses_lut(BOOK) ? mul1_lut : nullptr; \
        if (nr == 1u) { TM_PICK_GRP_K(BOOK, 1u, 8u, true, post, lut_p) } \
        else if (nr == 2u) { TM_PICK_GRP_K(BOOK, 2u, 4u, true, post, lut_p) } \
        else if (nr == 3u) { TM_PICK_GRP_K(BOOK, 3u, 2u, true, post, lut_p) } \
        else { TM_PICK_GRP_K(BOOK, 4u, 2u, true, post, lut_p) } \
    }

// Grouped decode for rotated mixed-width experts.
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_mcg_t, TM_BOOK_MCG)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_mul1_t, TM_BOOK_MUL1)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmcgx_t, TM_BOOK_PMCGX)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

// Grouped decode for any width, book and rotation.
kernel void tm_pickgrp_gen(TM_PICKED_ARGS) {
    threadgroup union { half xs[8][128]; float os[4][128]; } smem;
    TM_PICK_TILE_START_EX(4u, true)
    if (nr == 1u) { TM_PICK_GRP_GEN_M(1u, 8u) }
    else if (nr == 2u) { TM_PICK_GRP_GEN_M(2u, 4u) }
    else { TM_PICK_GRP_GEN_M(4u, 2u) }
}

#define TM_PICK_PF_CALL(K2, BOOK, TM, TURNED, POST) \
    tm_pick_pf_body<K2, BOOK, TM, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, cap, e, ob, nr, tid, xs, ws, row_ids)
#define TM_PICK_PF_K(BOOK, TM, TURNED, POST) TM_DISPATCH_K2(BOOK, ek, TM_PICK_PF_CALL, TM, TURNED, POST)

#define TM_PICK_PF_BOOK(BOOK, TM) \
    if (turned) { TM_PICK_PF_K(BOOK, TM, true, post) } else { TM_PICK_PF_K(BOOK, TM, false, 0u) }

#define TM_PICKMIX_PF_CALL(K2, BOOK, TM, MAX_TM, LUT) \
    tm_pickmix_pf_body<K2, BOOK, TM, MAX_TM>(xh, w, mat, sv, extra, out, n, k, post, cap, e, ob, nr, t, tid, xs, ws, row_ids, LUT)
#define TM_PICKMIX_PF_DISPATCH(BOOK, TM, MAX_TM, LUT) TM_DISPATCH_K2(BOOK, ek, TM_PICKMIX_PF_CALL, TM, MAX_TM, LUT)

#define TM_PICKMIX_PF_KERNEL(NAME, BOOK, MAX_TM) \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) { \
        (void)x; (void)su; (void)repeat; (void)book; (void)turned; \
        threadgroup half xs[MAX_TM * 8u][TM_PF_XS_STRIDE]; \
        threadgroup half ws[8][16 * TM_PF_WST_STRIDE]; \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u]; \
        TM_PICK_TILE_START_EX(MAX_TM * 8u, (MAX_TM > 4u)) \
        if constexpr (tm_uses_lut(BOOK)) tm_load_mul1_lut(mul1_lut, tid); \
        threadgroup const ushort *lut_p = tm_uses_lut(BOOK) ? mul1_lut : nullptr; \
        if constexpr (MAX_TM == 8u) { \
            if (nr > 48u) { TM_PICKMIX_PF_DISPATCH(BOOK, 8u, 8u, lut_p) } \
            else if (nr > 32u) { TM_PICKMIX_PF_DISPATCH(BOOK, 6u, 8u, lut_p) } \
            else if (nr > 16u) { TM_PICKMIX_PF_DISPATCH(BOOK, 4u, 8u, lut_p) } \
            else { TM_PICKMIX_PF_DISPATCH(BOOK, 2u, 8u, lut_p) } \
        } else if constexpr (MAX_TM == 4u) { \
            if (nr > 24u) { TM_PICKMIX_PF_DISPATCH(BOOK, 4u, 4u, lut_p) } \
            else if (nr > 16u) { TM_PICKMIX_PF_DISPATCH(BOOK, 3u, 4u, lut_p) } \
            else if (nr > 8u) { TM_PICKMIX_PF_DISPATCH(BOOK, 2u, 4u, lut_p) } \
            else { TM_PICKMIX_PF_DISPATCH(BOOK, 1u, 4u, lut_p) } \
        } else { \
            if (nr > 8u) { TM_PICKMIX_PF_DISPATCH(BOOK, 2u, 2u, lut_p) } \
            else { TM_PICKMIX_PF_DISPATCH(BOOK, 1u, 2u, lut_p) } \
        } \
    }

#define TM_PICKMIX_PF_BOOK(PFX, BOOK) \
    TM_PICKMIX_PF_KERNEL(tm_pickmix_pf16_##PFX##_t, BOOK, 2u) \
    TM_PICKMIX_PF_KERNEL(tm_pickmix_pf32_##PFX##_t, BOOK, 4u) \
    TM_PICKMIX_PF_KERNEL(tm_pickmix_pf64_##PFX##_t, BOOK, 8u)

#define TM_PICK_PF_GEN_KERNEL(NAME, TM) \
    kernel void NAME(TM_PICKED_PF_ARGS) { \
        threadgroup float xs[TM * 8u][TM_XS_STRIDE]; \
        threadgroup float ws[8][16 * TM_WS_STRIDE]; \
        TM_PICK_TILE_START(TM * 8u) \
        TM_BOOK_SWITCH(TM_PICK_PF_BOOK, TM) \
    }

TM_PICKMIX_PF_BOOK(mcg, TM_BOOK_MCG)
TM_PICKMIX_PF_BOOK(mul1, TM_BOOK_MUL1)
TM_PICKMIX_PF_BOOK(pmcgx, TM_BOOK_PMCGX)
TM_PICKMIX_PF_BOOK(pmul1x, TM_BOOK_PMUL1X)
TM_PICKMIX_PF_BOOK(pmul1xf16, TM_BOOK_PMUL1X_F16)
TM_PICK_PF_GEN_KERNEL(tm_pick_pf16_gen, 2u)
TM_PICK_PF_GEN_KERNEL(tm_pick_pf32_gen, 4u)

// Fused GeGLU-tanh and half4 input transform for prefill.
kernel void tm_turn_in_geglu(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device const float *suh [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &flags [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (flags & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    ulong off = ulong(row) * k + col;
    float4 gv = tm_load_x4(gate, off, (flags & 4u) != 0u);
    float4 uv = tm_load_x4(up, off, (flags & 8u) != 0u);
    float4 xv = tm_epi_act4(gv, 4u) * uv;
    if (flags & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[off >> 2u] = half4(xv);
}

// Sums split-K partials in order and applies output rotation.
kernel void tm_reduce(
    device const float *part [[buffer(0)]], device const float *svh [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &n [[buffer(4)]], constant uint &ks [[buffer(5)]],
    constant uint &turned [[buffer(6)]], device const float *bias [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nwarps [[simdgroups_per_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (n >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 1u) != 0u, scale_out = (turned & 2u) != 0u;
    bool y_bf16 = (turned & 32u) != 0u, bias_bf16 = (turned & 64u) != 0u;
    uint epi = (turned >> 2u) & 7u, rpt = (turned >> 8u) ? (turned >> 8u) : 64u;
    float4 sc = scale_out ? *(device const float4 *)(svh + base) : float4(1.0f);
    float4 b4 = (epi & 1u) ? tm_load_x4(bias, base, bias_bf16) : float4(0.0f);
    uint r0 = tg.y * rpt, r1 = min(m, r0 + rpt);
    for (uint r = r0 + simd; r < r1; r += nwarps) {
        device const float *pb = part + ulong(ob) * ks * m * 128u + ulong(r) * 128u + (lane << 2u);
        float4 sum = float4(0.0f);
        for (uint p = 0u; p < ks; p++) sum += *(device const float4 *)(pb + ulong(p) * m * 128u);
        if (turn_out) sum = tm_turn_out(sum, sc, lane);
        tm_store_y4(out, ulong(r) * n + base, tm_epi_act4(sum + b4, epi), y_bf16);
    }
}

#define TM_CALL_DM(K2, BOOK, M) \
    tm_decM_swiz_body<K2, BOOK, M>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, os)
#define TM_DISPATCH_K_DM(BOOK, M) TM_DISPATCH_K2(BOOK, bits, TM_CALL_DM, M)
#define TM_GEN_DM(M) \
    kernel void tm_gen_any_d##M(TM_ARGS) { \
        (void)m; (void)suh; threadgroup float os[(M##u) < 4u ? (M##u) : 4u][128]; \
        TM_BOOK_SWITCH(TM_DISPATCH_K_DM, M##u) \
    }
TM_GEN_DM(1) TM_GEN_DM(2) TM_GEN_DM(3) TM_GEN_DM(4)
TM_GEN_DM(5) TM_GEN_DM(6) TM_GEN_DM(7) TM_GEN_DM(8)

#define TM_CALL_PF(K2, BOOK, TM, HI) \
    tm_pf_dense_body<K2, BOOK, TM, HI, xs_s>(x, w, suh, svh, bias, out, m, n, k, ks, turned, tg.x, tg.y, tid, xs, ws)
#define TM_DISPATCH_PF(BOOK, TM, HI) TM_DISPATCH_K2(BOOK, bits, TM_CALL_PF, TM, HI)
#define TM_GEN_PF(NAME, TM, HI) \
    kernel void NAME(TM_ARGS) { \
        TM_PF_SH(TM, HI) TM_BOOK_SWITCH(TM_DISPATCH_PF, TM, HI) \
    }
TM_GEN_PF(tm_gen_any_pf16, 2u, false) TM_GEN_PF(tm_gen_any_pf32, 4u, true) TM_GEN_PF(tm_gen_any_pf64, 8u, true)

#define TM_M1F_DM(M) \
    kernel void tm_m1f_any_d##M(TM_ARGS) { \
        (void)m; (void)suh; (void)book; threadgroup float os[(M##u) < 4u ? (M##u) : 4u][128]; \
        TM_DISPATCH_K_DM(TM_BOOK_MUL1_F16, M##u) \
    }
TM_M1F_DM(1) TM_M1F_DM(2) TM_M1F_DM(3) TM_M1F_DM(4)
TM_M1F_DM(5) TM_M1F_DM(6) TM_M1F_DM(7) TM_M1F_DM(8)

#define TM_M1F_PF(NAME, TM, HI) \
    kernel void NAME(TM_ARGS) { \
        (void)book; TM_PF_SH(TM, HI) TM_DISPATCH_PF(TM_BOOK_MUL1_F16, TM, HI) \
    }
TM_M1F_PF(tm_m1f_any_pf16, 2u, false) TM_M1F_PF(tm_m1f_any_pf32, 4u, true) TM_M1F_PF(tm_m1f_any_pf64, 8u, true)
