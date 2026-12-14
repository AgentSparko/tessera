#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef FLASH512_MIN_BLOCKS
#define FLASH512_MIN_BLOCKS 1
#endif

namespace {

constexpr u32 FM512_D = 512u;
constexpr u32 FM512_DW = 128u;
constexpr u32 FM512_DT = 16u;
constexpr u32 FM512_KS = 8u;
constexpr u32 FM512_BQ = 32u;
constexpr u32 FM512_BK = 16u;
constexpr u32 FM512_NT = 2u;
constexpr u32 FM512_THREADS = 256u;
constexpr float FM512_LOG2E = 1.4426950408889634f;

struct Fm512Smem {
    alignas(16) u16 s_k[FM512_BK][FM512_D];
    alignas(16) u16 s_v[FM512_BK][FM512_D];
    float sc[2][4][FM512_NT][4][32];
};

static __device__ __forceinline__ u32 fm512_swz(u32 r, u32 c) {
    return (r << 10u) + ((c ^ (r & 7u)) << 4u);
}

static __device__ __forceinline__ bool fm512_ninf(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

static __device__ __forceinline__ void fm512_stage(
    u32 tile, const u16* base, u64 stride, u32 key0, u32 keys, u32 tid) {
    u32 c = tid & 63u, r0 = tid >> 6u;
#pragma unroll
    for (u32 st = 0u; st < 4u; st++) {
        u32 r = r0 + (st << 2u);
        bool live = (key0 + r) < keys;
        const u16* src = base + u64(live ? (key0 + r) : 0u) * stride + (c << 3u);
        u32 dst = tile + fm512_swz(r, c);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(src), "r"(live ? 16u : 0u) : "memory");
    }
}

}  // namespace

// Split-D tensor-core whole-sequence attention for D=512, 32 queries per block.
extern "C" __global__ __launch_bounds__(FM512_THREADS, FLASH512_MIN_BLOCKS) void
tessera_flash_mma512(
    const u16* q, const u16* k, const u16* v, mma::y_t* out, float scale, u32 queries, u32 keys,
    u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead) {
    extern __shared__ __align__(16) unsigned char fm512_raw[];
    auto& sm = *reinterpret_cast<Fm512Smem*>(fm512_raw);

    const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const u32 rg = warp >> 2u, dw = warp & 3u, g = lane >> 2u, t = lane & 3u;
    const u32 head = blockIdx.y % heads, seq = blockIdx.y / heads;
    const u32 kvh = head / (heads / kv_heads);
    const u32 q0 = blockIdx.x * FM512_BQ;
    const u64 q_stride = u64(heads) * FM512_D, kv_stride = u64(kv_heads) * FM512_D;
    const u16* qh = q + u64(seq) * queries * q_stride + u64(head) * FM512_D + u64(dw) * FM512_DW;
    const u16* kh = k + u64(seq) * keys * kv_stride + u64(kvh) * FM512_D;
    const u16* vh = v + u64(seq) * keys * kv_stride + u64(kvh) * FM512_D;

    auto lo_of = [&](u32 row) -> u32 { u32 p = past + row; return p > back ? p - back : 0u; };
    auto hi_of = [&](u32 row) -> u32 {
        u32 p = past + row;
        return (keys - 1u - min(p, keys - 1u) > ahead) ? (p + ahead + 1u) : keys;
    };
    const u32 last_row = min(q0 + FM512_BQ, queries) - 1u;
    const u32 cta_lo = lo_of(q0), cta_hi = hi_of(last_row);
    const u32 solid_lo = lo_of(last_row), solid_hi = hi_of(q0);
    const u32 kb_lo = cta_lo >> 4u, kb_hi = (min(cta_hi, keys) + FM512_BK - 1u) >> 4u;
    if (kb_hi <= kb_lo) {
        for (u32 i = tid; i < min(FM512_BQ, queries - q0) * (FM512_D >> 2u); i += FM512_THREADS) {
            u32 row = i / (FM512_D >> 2u), c4 = (i % (FM512_D >> 2u)) << 2u;
            mma::store_y4(
                out + (u64(seq) * queries + q0 + row) * q_stride + u64(head) * FM512_D + c4,
                make_float4(0.f, 0.f, 0.f, 0.f));
        }
        return;
    }

    const u32 r0 = q0 + (rg << 4u) + g, r1 = r0 + 8u;
    u32 qa[FM512_KS][4];
#pragma unroll
    for (u32 ks = 0u; ks < FM512_KS; ks++) {
        u32 c = (ks << 4u) + (t << 1u);
        qa[ks][0] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c) : 0u;
        qa[ks][1] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c) : 0u;
        qa[ks][2] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c + 8u) : 0u;
        qa[ks][3] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c + 8u) : 0u;
    }
    const u32 from0 = lo_of(min(r0, queries - 1u)), to0 = r0 < queries ? hi_of(r0) : 0u;
    const u32 from1 = lo_of(min(r1, queries - 1u)), to1 = r1 < queries ? hi_of(r1) : 0u;

    float o[FM512_DT][4];
#pragma unroll
    for (u32 i = 0u; i < FM512_DT; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = attn_neg_inf(), m1 = attn_neg_inf(), l0 = 0.f, l1 = 0.f;
    const float sl = scale * FM512_LOG2E;

    const u32 ktile = u32(__cvta_generic_to_shared(sm.s_k));
    const u32 vtile = u32(__cvta_generic_to_shared(sm.s_v));
    fm512_stage(ktile, kh, kv_stride, kb_lo << 4u, keys, tid);
    attn_cp_commit();
    attn_cp_wait0();
    __syncthreads();

    for (u32 kb = kb_lo; kb < kb_hi; kb++) {
        const u32 key0 = kb << 4u;
        fm512_stage(vtile, vh, kv_stride, key0, keys, tid);
        attn_cp_commit();

        float s[FM512_NT][4];
#pragma unroll
        for (u32 nt = 0u; nt < FM512_NT; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (u32 ks = 0u; ks < FM512_KS; ks++) {
            u32 b[4];
            u32 kr = (lane & 7u) + ((lane >> 4u) << 3u);
            u32 ch = (dw << 4u) + (ks << 1u) + ((lane >> 3u) & 1u);
            attn_ldm_x4_s(b, ktile + fm512_swz(kr, ch));
            mma::mma_bf16_m16n8k16(s[0], qa[ks], b);
            mma::mma_bf16_m16n8k16(s[1], qa[ks], b + 2u);
        }
#pragma unroll
        for (u32 nt = 0u; nt < FM512_NT; nt++) {
#pragma unroll
            for (u32 e = 0u; e < 4u; e++) sm.sc[rg][dw][nt][e][lane] = s[nt][e];
        }
        asm volatile("bar.sync %0, 128;" :: "r"(rg + 1u) : "memory");
        bool masked = (key0 < solid_lo) || (key0 + FM512_BK > solid_hi);
#pragma unroll
        for (u32 nt = 0u; nt < FM512_NT; nt++) {
#pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                float sv = (sm.sc[rg][0][nt][e][lane] + sm.sc[rg][1][nt][e][lane] +
                            sm.sc[rg][2][nt][e][lane] + sm.sc[rg][3][nt][e][lane]) * sl;
                if (masked) {
                    u32 j = key0 + (nt << 3u) + (t << 1u) + (e & 1u);
                    bool ok = (e < 2u) ? (j >= from0 && j < to0) : (j >= from1 && j < to1);
                    if (!ok) sv = attn_neg_inf();
                }
                s[nt][e] = sv;
            }
        }

        float mx0 = attn_neg_inf(), mx1 = attn_neg_inf();
#pragma unroll
        for (u32 nt = 0u; nt < FM512_NT; nt++) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float u0 = fm512_ninf(n0) ? 0.f : n0, u1 = fm512_ninf(n1) ? 0.f : n1;
        const float a0 = fm512_ninf(m0) ? 0.f : attn_exp2(m0 - u0);
        const float a1 = fm512_ninf(m1) ? 0.f : attn_exp2(m1 - u1);
        m0 = n0;
        m1 = n1;
        l0 *= a0;
        l1 *= a1;
        if (__any_sync(0xFFFFFFFFu, a0 != 1.0f)) {
#pragma unroll
            for (u32 i = 0u; i < FM512_DT; i++) {
                o[i][0] *= a0;
                o[i][1] *= a0;
            }
        }
        if (__any_sync(0xFFFFFFFFu, a1 != 1.0f)) {
#pragma unroll
            for (u32 i = 0u; i < FM512_DT; i++) {
                o[i][2] *= a1;
                o[i][3] *= a1;
            }
        }
        u32 pa[4];
#pragma unroll
        for (u32 nt = 0u; nt < FM512_NT; nt++) {
            float p0 = fm512_ninf(s[nt][0]) ? 0.f : attn_exp2(s[nt][0] - u0);
            float p1 = fm512_ninf(s[nt][1]) ? 0.f : attn_exp2(s[nt][1] - u0);
            float p2 = fm512_ninf(s[nt][2]) ? 0.f : attn_exp2(s[nt][2] - u1);
            float p3 = fm512_ninf(s[nt][3]) ? 0.f : attn_exp2(s[nt][3] - u1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            pa[nt * 2u] = prim::to_bf16x2(p0, p1);
            pa[nt * 2u + 1u] = prim::to_bf16x2(p2, p3);
        }

        attn_cp_wait0();
        __syncthreads();
        const bool has_next = (kb + 1u) < kb_hi;
        if (has_next) {
            fm512_stage(ktile, kh, kv_stride, (kb + 1u) << 4u, keys, tid);
            attn_cp_commit();
        }

        const u32 mi = lane >> 3u;
        const u32 vr = ((mi & 1u) << 3u) + (lane & 7u);
#pragma unroll
        for (u32 dp = 0u; dp < FM512_DT / 2u; dp++) {
            u32 vb[4];
            u32 ch = (dw << 4u) + (dp << 1u) + (mi >> 1u);
            attn_ldm_x4_ts(vb, vtile + fm512_swz(vr, ch));
            mma::mma_bf16_m16n8k16(o[dp * 2u], pa, vb);
            mma::mma_bf16_m16n8k16(o[dp * 2u + 1u], pa, vb + 2u);
        }

        if (has_next) {
            attn_cp_wait0();
            __syncthreads();
        }
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    mma::y_t* oh = out + u64(seq) * queries * q_stride + u64(head) * FM512_D + u64(dw) * FM512_DW;
#pragma unroll
    for (u32 i = 0u; i < FM512_DT; i++) {
        u32 c = (i << 3u) + (t << 1u);
        if (r0 < queries) mma::store_y2(oh + u64(r0) * q_stride + c, o[i][0] * i0, o[i][1] * i0);
        if (r1 < queries) mma::store_y2(oh + u64(r1) * q_stride + c, o[i][2] * i1, o[i][3] * i1);
    }
}

#endif
