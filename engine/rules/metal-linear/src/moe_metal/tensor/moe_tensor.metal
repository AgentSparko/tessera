// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint PM_TX_BK = 64u;
constant constexpr uint PM_TX_STRIDE = 72u;
constant constexpr uint PM_MX4_BK = 32u;
constant constexpr uint PM_MX4_STRIDE = 40u;

using PmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using PmGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

// Zeroes one out-of-range expert tile in `out`.
template <uint BN, uint NSG>
static inline void pm_tx_zero_oob(
    device float *out, threadgroup const uint *row_ids,
    uint nr, uint n, uint col0, uint rem_n, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint c = (BN == 64u) ? ((lane & 15u) << 2u) : (lane << 2u);
    uint r_start = (BN == 64u) ? (simd * 2u + (lane >> 4u)) : simd;
    uint r_step = (BN == 64u) ? (NSG * 2u) : NSG;
    for (uint r = r_start; r < nr; r += r_step) {
        uint rr = row_ids[r];
        if (c + 4u <= rem_n) *(device float4 *)(out + ulong(rr) * n + col0 + c) = float4(0.0f);
        else for (uint j = 0u; j < 4u && c + j < rem_n; j++) out[ulong(rr) * n + col0 + c + j] = 0.0f;
    }
}

// Scatters cooperative accumulator through `os`, applying optional post-op.
template <uint BN, uint NSG, uint OUT_ROWS, typename A>
static inline void pm_tx_store(
    thread A &acc, threadgroup float *os, threadgroup const uint *row_ids,
    device float *out, uint nr, uint n, uint col0, uint rem_n,
    uint post, float cap, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u;
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                if (row >= r_off && row < r_off + OUT_ROWS) {
                    os[(row - r_off) * BN + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(OUT_ROWS, nr - r_off);
        uint c = (BN == 64u) ? ((lane & 15u) << 2u) : (lane << 2u);
        uint r_start = (BN == 64u) ? (simd * 2u + (lane >> 4u)) : simd;
        uint r_step = (BN == 64u) ? (NSG * 2u) : NSG;
        for (uint r = r_start; r < r_end; r += r_step) {
            uint rr = row_ids[r_off + r];
            ulong dst = ulong(rr) * n + col0 + c;
            if (c + 4u <= rem_n) {
                float4 v = *(threadgroup float4 *)(os + r * BN + c);
                if (post != 0u) {
                    v = float4(
                        mx4_post(v.x, post, cap), mx4_post(v.y, post, cap),
                        mx4_post(v.z, post, cap), mx4_post(v.w, post, cap));
                }
                *(device float4 *)(out + dst) = v;
            } else {
                for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                    out[dst + j] = mx4_post(os[r * BN + c + j], post, cap);
                }
            }
        }
    }
}

// Gathers routed F32 activation rows as BF16 into SMEM.
template <uint BM, uint BK, uint STRIDE, uint NTH, bool K_ALIGNED>
static inline void pm_tx_stage_a(
    threadgroup bfloat *a_s, device const float *x, threadgroup const uint *row_ids,
    uint nr, uint k0, uint k, uint repeat, uint tid) {
    constexpr uint TH_PER_ROW = BK >> 2u;
    constexpr uint RSTEP = NTH / TH_PER_ROW;
    uint r0 = tid / TH_PER_ROW;
    uint c0 = (tid & (TH_PER_ROW - 1u)) << 2u;
    uint cc = k0 + c0;
    bool full_k = K_ALIGNED || (cc + 4u <= k);
    #pragma unroll
    for (uint r = r0; r < BM; r += RSTEP) {
        bfloat4 v = bfloat4(0.0bf);
        if (r < nr) {
            device const float *xp = x + ulong(row_ids[r] / repeat) * k + cc;
            if (full_k) {
                v = bfloat4(*(device const float4 *)xp);
            } else if (cc < k) {
                v.x = bfloat(xp[0]);
                if (cc + 1u < k) v.y = bfloat(xp[1]);
                if (cc + 2u < k) v.z = bfloat(xp[2]);
                if (cc + 3u < k) v.w = bfloat(xp[3]);
            }
        }
        *(threadgroup bfloat4 *)(a_s + r * STRIDE + c0) = v;
    }
}

// Grouped Metal 4 matmul2d prefill for BF16 or MXFP4 experts.
template <bool MX4, uint BM, uint BN, uint NSG>
static inline void pm_tx_body(
    device const float *x, device const uchar *w, device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint stride, uint offset, uint repeat,
    uint post, float cap, uint2 tg, uint tid,
    threadgroup bfloat *a_s, threadgroup bfloat *b_s, threadgroup float *os, threadgroup uint *row_ids) {
    constexpr uint BK = MX4 ? PM_MX4_BK : PM_TX_BK;
    constexpr uint STRIDE = MX4 ? PM_MX4_STRIDE : PM_TX_STRIDE;
    constexpr uint NTH = NSG * 32u, OUT_ROWS = (BM < 16u) ? BM : 16u;

    uint ob = tg.x, t = tg.y;
    if (t >= ids[0]) return;
    uint e = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    uint max_tiles = min(rows, rows / BM + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    if (tid < nr) row_ids[tid] = order[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = ob * BN;
    if (col0 >= n) return;
    uint rem_n = min(BN, n - col0);
    if (e == count) {
        pm_tx_zero_oob<BN, NSG>(out, row_ids, nr, n, col0, rem_n, tid);
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    PmGrpB ta(a_s, dextents<int32_t, 2>(BK, int(BM)), array<int32_t, 2>({1, int(STRIDE)}));
    ulong base_row = ulong(e) * stride + offset + col0;

    if constexpr (MX4) {
        auto acc = op.template get_destination_cooperative_tensor<PmGrpB, PmGrpB, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        PmGrpB tb(b_s, dextents<int32_t, 2>(BK, int(BN)), array<int32_t, 2>({1, int(STRIDE)}));
        uint sub = tid & 3u, r0 = tid >> 2u, nblk = k >> 5u;
        ulong row_bytes = ulong(nblk) * 17ull;
        for (uint blk = 0u; blk < nblk; blk++) {
            pm_tx_stage_a<BM, BK, STRIDE, NTH, true>(a_s, x, row_ids, nr, blk << 5u, k, repeat, tid);
            #pragma unroll
            for (uint r = r0; r < BN; r += NTH >> 2u) {
                bfloat4 v0 = bfloat4(0.0bf), v1 = bfloat4(0.0bf);
                if (r < rem_n) {
                    float sc;
                    float4 w0, w1;
                    mx4_decode8<float4>(w + (base_row + r) * row_bytes + ulong(blk) * 17ull, sub, sc, w0, w1);
                    v0 = bfloat4(w0 * sc);
                    v1 = bfloat4(w1 * sc);
                }
                *(threadgroup bfloat4 *)(b_s + r * STRIDE + sub * 8u) = v0;
                *(threadgroup bfloat4 *)(b_s + r * STRIDE + sub * 8u + 4u) = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        pm_tx_store<BN, NSG, OUT_ROWS>(acc, os, row_ids, out, nr, n, col0, rem_n, post, cap, tid);
    } else {
        auto acc = op.template get_destination_cooperative_tensor<PmGrpB, PmDevB, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        device const bfloat *wb = (device const bfloat *)w;
        for (uint k0 = 0u; k0 < k; k0 += BK) {
            pm_tx_stage_a<BM, BK, STRIDE, NTH, false>(a_s, x, row_ids, nr, k0, k, repeat, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint rem_k = min(BK, k - k0);
            PmDevB tb((device bfloat *)(wb + base_row * k + k0), dextents<int32_t, 2>(int(rem_k), int(rem_n)), array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        pm_tx_store<BN, NSG, OUT_ROWS>(acc, os, row_ids, out, nr, n, col0, rem_n, post, cap, tid);
    }
}

#define PM_TX_ARGS(WT) \
    device const float *x [[buffer(0)]], device const WT *w [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]], \
    constant uint &rows [[buffer(4)]], constant uint &n [[buffer(5)]], \
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]], \
    constant uint &stride [[buffer(8)]], constant uint &offset [[buffer(9)]], \
    constant uint &repeat [[buffer(10)]], constant uint &first [[buffer(11)]], \
    constant uint &post [[buffer(12)]], constant float &cap [[buffer(13)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_BF16_TX(NAME, BM) \
kernel void NAME(PM_TX_ARGS(bfloat)) { \
    (void)first; \
    threadgroup union { bfloat a_s[BM * PM_TX_STRIDE]; float os[((BM < 16u) ? BM : 16u) * 128u]; } sm; \
    threadgroup uint row_ids[BM]; \
    pm_tx_body<false, BM, 128u, 4u>(x, (device const uchar *)w, ids, out, rows, n, k, count, stride, offset, repeat, post, cap, tg, tid, sm.a_s, nullptr, sm.os, row_ids); \
}

#define PM_MX4_TX(NAME, BM, BN, NSG) \
kernel void NAME(PM_TX_ARGS(uchar)) { \
    (void)first; \
    threadgroup union { \
        struct { bfloat a[BM * PM_MX4_STRIDE]; bfloat b[BN * PM_MX4_STRIDE]; } ab; \
        float os[((BM < 16u) ? BM : 16u) * BN]; \
    } sm; \
    threadgroup uint row_ids[BM]; \
    pm_tx_body<true, BM, BN, NSG>(x, w, ids, out, rows, n, k, count, stride, offset, repeat, post, cap, tg, tid, sm.ab.a, sm.ab.b, sm.os, row_ids); \
}

PM_BF16_TX(pm_bf16_tx, 64u)
PM_MX4_TX(pm_mxfp4_tx8, 8u, 64u, 4u)
PM_MX4_TX(pm_mxfp4_tx16, 16u, 64u, 4u)
PM_MX4_TX(pm_mxfp4_tx32, 32u, 64u, 4u)
PM_MX4_TX(pm_mxfp4_tx64, 64u, 128u, 8u)
