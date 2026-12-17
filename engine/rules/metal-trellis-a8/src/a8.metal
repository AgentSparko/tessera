// Int8 activation prefill for rotated pmul1x-f16 on tensor ops.

using TmA8Dev = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using TmA8Group = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;

// Dequant factor of one weight code: `4 * MUL1_SCALE`.
constant float TM_A8_STEP = 0.027069091796875f;
// Block mode uses 32 rows to halve accumulator registers.
constant constexpr uint TM_A8_BLK_ROWS = 32u;

// One rotated block of row `row`, zero past `m`.
static inline float4 tm_a8_rot(
    device const float *x, device const float *suh, uint row, uint m, uint k, uint b, uint lane) {
    uint col = (b << 7u) + (lane << 2u);
    if (row >= m) return float4(0.0f);
    return tm_turn_in(*(device const float4 *)(x + ulong(row) * k + col),
                      *(device const float4 *)(suh + col), lane);
}

static inline float tm_a8_amax(float4 v) {
    return simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
}

static inline void tm_a8_store(
    device int8_t *out, uint row, uint k, uint b, uint lane, float4 v, float inv) {
    *(device char4 *)(out + ulong(row) * k + (b << 7u) + (lane << 2u)) =
        char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

static inline float tm_a8_row_max(
    float amax, uint simd, uint lane, uint base, uint wpr, threadgroup float *part) {
    if (lane == 0u) part[simd] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    for (uint s = 0u; s < wpr; s++) m = max(m, part[base + s]);
    return m;
}

#define TM_A8_PREP_ARGS \
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]], \
    device int8_t *out [[buffer(2)]], constant uint &m [[buffer(3)]], \
    constant uint &k [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

// Block-scale A8 prep: one warp per `(row, block)`.
kernel void tm_a8_prep_blk(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, kb = k >> 7u;
    uint rows = (m + TM_TX_ROWS - 1u) / TM_TX_ROWS * TM_TX_ROWS;
    uint row = tg.y * 8u + simd, b = tg.x;
    if (row >= rows || b >= kb) return;
    float4 v = tm_a8_rot(x, suh, row, m, k, b, lane);
    float a = tm_a8_amax(v);
    float inv = a > 0.0f ? precise::divide(127.0f, a) : 0.0f;
    tm_a8_store(out, row, k, b, lane, v, inv);
    if (lane == 0u) {
        ((device float *)(out + ulong(rows) * k))[row * kb + b] = precise::divide(a, 127.0f);
    }
}

// Single-pass token-scale A8 prep for `k <= 1024`.
kernel void tm_a8_prep_tok8(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, kb = k >> 7u;
    uint rows = (m + TM_TX_ROWS - 1u) / TM_TX_ROWS * TM_TX_ROWS;
    uint sh = (kb <= 1u) ? 0u : ((kb <= 2u) ? 1u : ((kb <= 4u) ? 2u : 3u));
    uint wpr = 1u << sh, lrow = simd >> sh, lsimd = simd & (wpr - 1u);
    uint row = tg.y * (8u >> sh) + lrow;
    if (row >= rows) return;
    float4 v0 = (lsimd < kb) ? tm_a8_rot(x, suh, row, m, k, lsimd, lane) : float4(0.0f);
    float amax = tm_a8_amax(v0);
    threadgroup float part[8];
    if (wpr > 1u) amax = tm_a8_row_max(amax, simd, lane, lrow << sh, wpr, part);
    float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    if (lsimd < kb) tm_a8_store(out, row, k, lsimd, lane, v0, inv);
    if (lane == 0u && lsimd == 0u) {
        ((device float *)(out + ulong(rows) * k))[row] = precise::divide(amax, 127.0f);
    }
}

// Token-scale A8 prep for `k > 1024`.
kernel void tm_a8_prep(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y, kb = k >> 7u;
    uint rows = (m + TM_TX_ROWS - 1u) / TM_TX_ROWS * TM_TX_ROWS;
    device float *sc = (device float *)(out + ulong(rows) * k);
    threadgroup float part[8];
    if (kb <= 16u) {
        float4 v0 = tm_a8_rot(x, suh, row, m, k, simd, lane);
        float4 v1 = (simd + 8u < kb) ? tm_a8_rot(x, suh, row, m, k, simd + 8u, lane) : float4(0.0f);
        float amax = tm_a8_row_max(max(tm_a8_amax(v0), tm_a8_amax(v1)), simd, lane, 0u, 8u, part);
        float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        tm_a8_store(out, row, k, simd, lane, v0, inv);
        if (simd + 8u < kb) tm_a8_store(out, row, k, simd + 8u, lane, v1, inv);
        if (lane == 0u && simd == 0u) sc[row] = precise::divide(amax, 127.0f);
        return;
    }
    float amax = 0.0f;
    for (uint b = simd; b < kb; b += 8u) {
        amax = max(amax, tm_a8_amax(tm_a8_rot(x, suh, row, m, k, b, lane)));
    }
    amax = tm_a8_row_max(amax, simd, lane, 0u, 8u, part);
    float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    for (uint b = simd; b < kb; b += 8u) {
        tm_a8_store(out, row, k, b, lane, tm_a8_rot(x, suh, row, m, k, b, lane), inv);
    }
    if (lane == 0u && simd == 0u) sc[row] = precise::divide(amax, 127.0f);
}

// Block sums: float bits kept in an int32 tensor.
template <typename A>
struct TmA8Bits {
    thread A *acc;
    float operator[](uint16_t i) thread { return as_type<float>((*acc)[i]); }
};

// Row sums times each row's staged scale.
template <typename A>
struct TmA8Rows {
    thread A *acc;
    threadgroup const float *rs;
    float operator[](uint16_t i) thread {
        return float((*acc)[i]) * rs[uint(acc->get_multidimensional_index(i)[1])];
    }
};

// The block sums tensor, in block mode only.
template <bool BLOCKED, typename Op>
static inline auto tm_a8_sums(thread Op &op) {
    if constexpr (BLOCKED) {
        return op.template get_destination_cooperative_tensor<TmA8Dev, TmA8Group, int>();
    } else {
        return 0;
    }
}

// Int8 rows by int8 codes, scaled per row or block.
template <uint K2, bool BLOCKED, uint BM>
static inline void tm_a8_body(
    device const int8_t *xq, TmWalk walk, device const float *sv, device float *out, uint m,
    uint n, uint k, uint turned, uint ob, uint r0, uint tid,
    threadgroup int8_t (*ws)[128u * TM_TX_WS], threadgroup float *os,
    threadgroup float (*rs)[BM]) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u, kb = k >> 7u;
    device const float *xs =
        (device const float *)(xq + ulong((m + TM_TX_ROWS - 1u) / TM_TX_ROWS * TM_TX_ROWS) * k);
    TmWordMap wm = tm_word_map<K2, TM_BOOK_PMUL1X_I8>(lane);
    uint wrt0 = (simd * 16u + cc) * TM_TX_WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    constexpr auto desc = matmul2d_descriptor(
        BM, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        BM, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    matmul2d<desc_mul, execution_simdgroups<8>> op0;
    auto acc = op.template get_destination_cooperative_tensor<TmA8Dev, TmA8Group, int>();
    auto sum = tm_a8_sums<BLOCKED>(op);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if constexpr (BLOCKED) {
            sum[i] = 0;
        } else {
            acc[i] = 0;
        }
    }
    device const uchar *gb = walk.at;
    uint step = 0u;
    for (uint b = 0u; b < walk.blocks; b++) {
        if (BLOCKED && tid < BM) rs[b & 1u][tid] = xs[(r0 + tid) * kb + b];
        #pragma unroll
        for (uint c = 0u; c < 128u / TM_TX_KC; c++, step++) {
            // Two tiles, so one barrier per chunk suffices.
            threadgroup int8_t *buf = ws[step & 1u];
            tm_tx_decode<K2, TM_BOOK_PMUL1X_I8, int8_t>(
                (device const uint *)gb, c, simd, lane, buf, wrt0, wm, sh, 32u - sh, 26u - sh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmA8Group tb(buf, dextents<int32_t, 2>(TM_TX_KC, 128),
                         array<int32_t, 2>({1, int(TM_TX_WS)}));
            TmA8Dev ta((device int8_t *)(xq + ulong(r0) * k + (b << 7u) + c * TM_TX_KC),
                       dextents<int32_t, 2>(TM_TX_KC, BM), array<int32_t, 2>({1, int(k)}));
            if (BLOCKED && c == 0u) {
                op0.run(ta, tb, acc);
            } else {
                op.run(ta, tb, acc);
            }
        }
        if constexpr (BLOCKED) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                float s = rs[b & 1u][uint(acc.get_multidimensional_index(i)[1])];
                sum[i] = as_type<int>(fma(float(acc[i]), s, as_type<float>(sum[i])));
            }
        }
        gb += walk.stride;
    }
    uint nr = min(BM, m - r0);
    if constexpr (BLOCKED) {
        TmA8Bits<decltype(sum)> vals{&sum};
        tm_tx_store<false>(acc, vals, TM_A8_STEP, sv, nullptr, out, n, 0u, 0.0f, turned, ob, r0,
            nr, tid, os, nullptr);
    } else {
        // The store's first barrier publishes the staged scales.
        if (tid < BM) rs[0][tid] = xs[r0 + tid];
        TmA8Rows<decltype(acc)> vals{&acc, rs[0]};
        tm_tx_store<false>(acc, vals, TM_A8_STEP, sv, nullptr, out, n, 0u, 0.0f, turned, ob, r0,
            nr, tid, os, nullptr);
    }
}

#define TM_A8_CALL(K2, BOOK, BLOCKED)                                                            \
    tm_a8_body<K2, BLOCKED, (BLOCKED) ? TM_A8_BLK_ROWS : TM_TX_ROWS>(                            \
        (device const int8_t *)x, tm_walk<K2>(w, n, k, 1u, ob, 0u), svh,                         \
        out, m, n, k, turned, ob, r0, tid, scratch.ws, scratch.os, rs)

#define TM_A8_KERNEL(NAME, BLOCKED)                                                              \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)ks; (void)book; (void)bias;                                             \
        constexpr uint BM = (BLOCKED) ? TM_A8_BLK_ROWS : TM_TX_ROWS;                             \
        uint ob = tg.x, r0 = tg.y * BM;                                                          \
        if (ob >= (n >> 7u) || r0 >= m) return;                                                  \
        threadgroup union {                                                                      \
            int8_t ws[2][128u * TM_TX_WS];                                                       \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        threadgroup float rs[(BLOCKED) ? 2u : 1u][BM];                                           \
        TM_DISPATCH_K2(TM_BOOK_PMUL1X_I8, bits, TM_A8_CALL, BLOCKED)                             \
    }

TM_A8_KERNEL(tm_densetx_a8_tok, false)
TM_A8_KERNEL(tm_densetx_a8_blk, true)
