// tessera:metal4
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Tensor-op picked trellis prefill: 64 rows, 128 outputs.
constant constexpr uint TM_TX_ROWS = 64u;
constant constexpr uint TM_TX_KC = 64u;
constant constexpr uint TM_TX_WS = TM_TX_KC + 8u;
constant constexpr uint TM_TX_OUT_ROWS = 16u;

using TmTxDev = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TmTxGroup = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

// Stores two decoded quads into stride-72 scratch.
static inline void tm_tx_put(threadgroup half *d, half4 wa, half4 wb) {
    *(threadgroup half2 *)(d) = wa.xy;
    *(threadgroup half2 *)(d + 8u) = wa.zw;
    *(threadgroup half2 *)(d + 8u * TM_TX_WS) = wb.xy;
    *(threadgroup half2 *)(d + 8u * TM_TX_WS + 8u) = wb.zw;
}

// Decodes one chunk of 16 columns into shared weights.
template <uint K2, uint BOOK>
static inline void tm_tx_decode(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup half *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3) {
    constexpr uint tw = 4u * K2;
    constexpr uint steps = TM_TX_KC / 16u;
    uint ra[steps], rb[steps], rc[steps];
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        uint at = ((c * steps + s) * 8u + cg) * tw;
        tm_fetch_tile<K2>(tiles, at, lane, wm, ra[s], rb[s], rc[s]);
    }
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        half4 wa, wb;
        tm_decode_fetched<K2, BOOK>(ra[s], rb[s], rc[s], wm, sh, rsh, rsh3, wa, wb);
        tm_tx_put(ws + s * 16u + wrt0, wa, wb);
    }
}

// Eight groups decode 16 columns each, then one matmul2d.
template <uint K2, uint BOOK, bool PICKED>
static inline void tm_tx_body(
    device const half *xt, TmWalk walk, device const float *sv, device const float *extra,
    device float *out, uint n, uint k, uint post, uint turned, uint ob, uint r0, uint nr,
    uint tid, threadgroup half *ws, threadgroup float *os, threadgroup const uint *row_ids) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + cc) * TM_TX_WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;

    constexpr auto desc = matmul2d_descriptor(
        TM_TX_ROWS, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<TmTxDev, TmTxGroup, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    TmTxGroup tb(ws, dextents<int32_t, 2>(TM_TX_KC, 128), array<int32_t, 2>({1, int(TM_TX_WS)}));
    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        for (uint c = 0u; c < 128u / TM_TX_KC; c++) {
            tm_tx_decode<K2, BOOK>(
                (device const uint *)gb, c, simd, lane, ws, wrt0, wm, sh, rsh, rsh3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmTxDev ta((device half *)(xt + (b << 7u) + c * TM_TX_KC),
                       dextents<int32_t, 2>(TM_TX_KC, TM_TX_ROWS), array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }

    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = PICKED || ((turned & 2u) != 0u);
    float4 sv_sc =
        (PICKED || ((turned & 4u) != 0u)) ? *(device const float4 *)(sv + base) : float4(1.0f);
    for (uint r_off = 0u; r_off < nr; r_off += TM_TX_OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                if (row >= r_off && row < r_off + TM_TX_OUT_ROWS) {
                    os[(row - r_off) * 128u + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(TM_TX_OUT_ROWS, nr - r_off);
        for (uint r = simd; r < r_end; r += 8u) {
            uint rr_idx = PICKED ? row_ids[r_off + r] : (r0 + r_off + r);
            ulong off = ulong(rr_idx) * n + base;
            float4 y = tm_get4(os + r * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
            if (turn_out) y = tm_turn_out(y, sv_sc, lane);
            if constexpr (PICKED) y = tm_pick_post(y, post, extra, base, off);
            *(device float4 *)(out + off) = y;
        }
    }
}

#define TM_PICKTX_CALL(K2, BOOK, _u)                                                             \
    tm_tx_body<K2, BOOK, true>(                                                                  \
        xh + ulong(t) * TM_TX_ROWS * k, tm_picked_walk<K2>(w, mat, n, k, ob),                    \
        sv + ulong(e) * n, extra, out, n, k, post, 0u, ob, 0u, nr, tid,                          \
        scratch.ws, scratch.os, row_ids)

#define TM_PICKTX_KERNEL(NAME, BOOK)                                                             \
    kernel void NAME(TM_PICKED_ARGS, device const half *xh [[buffer(17)]]) {                     \
        (void)x; (void)su; (void)repeat; (void)book; (void)turned;                               \
        threadgroup union {                                                                      \
            half ws[128u * TM_TX_WS];                                                            \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        TM_PICK_TILE_START(TM_TX_ROWS)                                                           \
        TM_DISPATCH_K2(BOOK, ek, TM_PICKTX_CALL, 0)                                              \
    }

TM_PICKTX_KERNEL(tm_picktx_mcg_t, TM_BOOK_MCG)
TM_PICKTX_KERNEL(tm_picktx_mul1_t, TM_BOOK_MUL1)
TM_PICKTX_KERNEL(tm_picktx_pmcgx_t, TM_BOOK_PMCGX)
TM_PICKTX_KERNEL(tm_picktx_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICKTX_KERNEL(tm_picktx_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

#define TM_DENSETX_CALL(K2, BOOK, _u)                                                            \
    tm_tx_body<K2, BOOK, false>(                                                                 \
        (device const half *)x + ulong(r0) * k, tm_walk<K2>(w, n, k, 1u, ob, 0u), svh, nullptr,  \
        out, n, k, 0u, turned, ob, r0, min(TM_TX_ROWS, m - r0), tid,                             \
        scratch.ws, scratch.os, nullptr)

#define TM_DENSETX_KERNEL(NAME, BOOK)                                                            \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)ks; (void)book; (void)bias;                                             \
        uint ob = tg.x, r0 = tg.y * TM_TX_ROWS;                                                  \
        if (ob >= (n >> 7u) || r0 >= m) return;                                                  \
        threadgroup union {                                                                      \
            half ws[128u * TM_TX_WS];                                                            \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        TM_DISPATCH_K2(BOOK, bits, TM_DENSETX_CALL, 0)                                           \
    }

TM_DENSETX_KERNEL(tm_densetx_mcg, TM_BOOK_MCG)
TM_DENSETX_KERNEL(tm_densetx_mul1, TM_BOOK_MUL1)
TM_DENSETX_KERNEL(tm_densetx_pmcgx, TM_BOOK_PMCGX)
TM_DENSETX_KERNEL(tm_densetx_pmul1x, TM_BOOK_PMUL1X)
TM_DENSETX_KERNEL(tm_densetx_pmul1xf16, TM_BOOK_PMUL1X_F16)
TM_DENSETX_KERNEL(tm_densetx_mul1f16, TM_BOOK_MUL1_F16)
