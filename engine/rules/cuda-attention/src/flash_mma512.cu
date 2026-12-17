#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#if !defined(FM_D)
#define FM_D 512
#define FM_WARPS 8
#define FM_BK 16
#endif
#ifndef FM_NOSPLIT
#define FM_NOSPLIT 0
#endif
#ifndef FM_SHARED_KV
#define FM_SHARED_KV 0
#endif
#ifndef FM_LISTED
#define FM_LISTED 0
#endif
#ifndef FLASH512_MIN_BLOCKS
#define FLASH512_MIN_BLOCKS 1
#endif

namespace {

constexpr u32 FM_DW = FM_NOSPLIT ? FM_D : 128u;
constexpr u32 FM_SPLIT_D = FM_D / FM_DW;
constexpr u32 FM_RG = FM_WARPS / FM_SPLIT_D;
constexpr u32 FM_DT = FM_DW / 8u;
constexpr u32 FM_KS = FM_DW / 16u;
constexpr u32 FM_BQ = FM_RG * 16u;
constexpr u32 FM_NT = FM_BK / 8u;
constexpr u32 FM_THREADS = FM_WARPS * 32u;
constexpr u32 FM_CHUNKS = FM_D / 8u;
constexpr u32 FM_ROW_BYTES = FM_D * 2u;
constexpr float FM_LOG2E = 1.4426950408889634f;

#if FM_NOSPLIT && FM_SHARED_KV
struct FmSmem {
    alignas(16) u16 s_q[FM_BQ][FM_D];
    alignas(16) u16 s_k[FM_BK][FM_D];
};
#elif FM_NOSPLIT
struct FmSmem {
    alignas(16) u16 s_q[FM_BQ][FM_D];
    alignas(16) u16 s_k[FM_BK][FM_D];
    alignas(16) u16 s_v[FM_BK][FM_D];
};
#else
struct FmSmem {
    alignas(16) u16 s_k[FM_BK][FM_D];
    alignas(16) u16 s_v[FM_BK][FM_D];
    alignas(16) float4 sc[FM_RG][FM_SPLIT_D][FM_NT][32];
};
#endif

static __device__ __forceinline__ u32 fm_swz(u32 r, u32 c) {
    return r * FM_ROW_BYTES + ((c ^ (r & 7u)) << 4u);
}

static __device__ __forceinline__ bool fm_ninf(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

template <u32 NROWS>
static __device__ __forceinline__ void fm_stage(
    u32 tile, const u16* base, u64 stride, u32 row0, u32 limit, u32 tid) {
    constexpr u32 RSTEP = FM_THREADS / FM_CHUNKS;
    u32 c = tid & (FM_CHUNKS - 1u), r0 = tid / FM_CHUNKS;
#pragma unroll
    for (u32 st = 0u; st < NROWS / RSTEP; st++) {
        u32 r = r0 + st * RSTEP;
        bool live = (row0 + r) < limit;
        const u16* src = base + u64(live ? (row0 + r) : 0u) * stride + (c << 3u);
        u32 dst = tile + fm_swz(r, c);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(src), "r"(live ? 16u : 0u) : "memory");
    }
}

}  // namespace

#if FM_D == 256
#define FM_ENTRY tessera_flash_mma256
#else
#define FM_ENTRY tessera_flash_mma512
#endif

// Split-D tensor-core whole-sequence attention for D=256 or D=512.
extern "C" __global__ __launch_bounds__(FM_THREADS, FLASH512_MIN_BLOCKS) void
FM_ENTRY(
    const u16* q, const u16* k, const u16* v, mma::y_t* out, float scale, u32 queries, u32 keys,
    u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead
#if FM_LISTED
    , const u32* lists, u32 picks
#endif
) {
    extern __shared__ __align__(16) unsigned char fm_raw[];
    auto& sm = *reinterpret_cast<FmSmem*>(fm_raw);

    const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const u32 rg = warp / FM_SPLIT_D, dw = warp % FM_SPLIT_D, g = lane >> 2u, t = lane & 3u;
    const u32 head = blockIdx.y % heads, seq = blockIdx.y / heads;
    const u32 kvh = head / (heads / kv_heads);
    const u32 q0 = blockIdx.x * FM_BQ;
    const u32 q_stride = heads * FM_D, kv_stride = kv_heads * FM_D;
    const u16* qh = q + u64(seq) * queries * q_stride + u64(head) * FM_D + u64(dw) * FM_DW;
    const u16* kh = k + u64(seq) * keys * kv_stride + u64(kvh) * FM_D;
    const u16* vh = v + u64(seq) * keys * kv_stride + u64(kvh) * FM_D;
    auto zero_out = [&]() {
        for (u32 i = tid; i < min(FM_BQ, queries - q0) * (FM_D >> 2u); i += FM_THREADS) {
            u32 row = i / (FM_D >> 2u), c4 = (i % (FM_D >> 2u)) << 2u;
            mma::store_y4(
                out + (u64(seq) * queries + q0 + row) * q_stride + u64(head) * FM_D + c4,
                make_float4(0.f, 0.f, 0.f, 0.f));
        }
    };
#if FM_LISTED
    u32 own = 0u;
    if (!attn_listed_prefix(
            reinterpret_cast<u32*>(fm_raw), lists, seq, queries, keys, picks, q0, FM_BQ, tid,
            FM_THREADS, own)) {
        attn_listed_slow<FM_D, FM_BQ, FM_WARPS>(
            q, k, v, out, lists, scale, queries, keys, past, heads, kv_heads, back, ahead, picks,
            seq, head, kvh, q0, tid);
        return;
    }
    if (own == 0u) {
        zero_out();
        return;
    }
    keys = own;
#endif

    auto lo_of = [&](u32 row) -> u32 { u32 p = past + row; return p > back ? p - back : 0u; };
    auto hi_of = [&](u32 row) -> u32 {
        u32 p = past + row;
        return (keys - 1u - min(p, keys - 1u) > ahead) ? (p + ahead + 1u) : keys;
    };
    const u32 last_row = min(q0 + FM_BQ, queries) - 1u;
    const u32 cta_lo = lo_of(q0), cta_hi = hi_of(last_row);
    const u32 solid_lo = lo_of(last_row), solid_hi = hi_of(q0);
    const u32 kb_lo = cta_lo / FM_BK, kb_hi = (min(cta_hi, keys) + FM_BK - 1u) / FM_BK;
    if (kb_hi <= kb_lo) {
        zero_out();
        return;
    }

    const u32 r0 = q0 + (rg << 4u) + g, r1 = r0 + 8u;
    const u32 from0 = lo_of(min(r0, queries - 1u)), to0 = r0 < queries ? hi_of(r0) : 0u;
    const u32 from1 = lo_of(min(r1, queries - 1u)), to1 = r1 < queries ? hi_of(r1) : 0u;

    float o[FM_DT][4];
#pragma unroll
    for (u32 i = 0u; i < FM_DT; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = attn_neg_inf(), m1 = attn_neg_inf(), l0 = 0.f, l1 = 0.f;
    const float sl = scale * FM_LOG2E;

    const u32 ktile = u32(__cvta_generic_to_shared(sm.s_k));
#if FM_NOSPLIT
    const u32 qtile = u32(__cvta_generic_to_shared(sm.s_q));
#if FM_SHARED_KV
    const u32 vtile = ktile;
#else
    const u32 vtile = u32(__cvta_generic_to_shared(sm.s_v));
#endif
    fm_stage<FM_BQ>(qtile, qh, q_stride, q0, queries, tid);
    fm_stage<FM_BK>(ktile, kh, kv_stride, kb_lo * FM_BK, keys, tid);
    attn_cp_commit();
    attn_cp_wait0();
    __syncthreads();
    const u32 qr_ldm = (rg << 4u) + (lane & 15u), qc_bit = lane >> 4u;
#else
    u32 qa[FM_KS][4];
#pragma unroll
    for (u32 ks = 0u; ks < FM_KS; ks++) {
        u32 c = (ks << 4u) + (t << 1u);
        qa[ks][0] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c) : 0u;
        qa[ks][1] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c) : 0u;
        qa[ks][2] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c + 8u) : 0u;
        qa[ks][3] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c + 8u) : 0u;
    }
    const u32 vtile = u32(__cvta_generic_to_shared(sm.s_v));
    fm_stage<FM_BK>(ktile, kh, kv_stride, kb_lo * FM_BK, keys, tid);
    attn_cp_commit();
    attn_cp_wait0();
    __syncthreads();
#endif

    for (u32 kb = kb_lo; kb < kb_hi; kb++) {
        const u32 key0 = kb * FM_BK;
#if !FM_SHARED_KV
        fm_stage<FM_BK>(vtile, vh, kv_stride, key0, keys, tid);
        attn_cp_commit();
#endif

        float s[FM_NT][4];
#pragma unroll
        for (u32 nt = 0u; nt < FM_NT; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (u32 ks = 0u; ks < FM_KS; ks++) {
#if FM_NOSPLIT
            u32 qf[4];
            attn_ldm_x4_s(qf, qtile + fm_swz(qr_ldm, (ks << 1u) + qc_bit));
#endif
#pragma unroll
            for (u32 np = 0u; np < FM_NT / 2u; np++) {
                u32 b[4];
                u32 kr = (np << 4u) + (lane & 7u) + ((lane >> 4u) << 3u);
                u32 ch = (dw << 4u) + (ks << 1u) + ((lane >> 3u) & 1u);
                attn_ldm_x4_s(b, ktile + fm_swz(kr, ch));
#if FM_NOSPLIT
                mma::mma_bf16_m16n8k16(s[np * 2u], qf, b);
                mma::mma_bf16_m16n8k16(s[np * 2u + 1u], qf, b + 2u);
#else
                mma::mma_bf16_m16n8k16(s[np * 2u], qa[ks], b);
                mma::mma_bf16_m16n8k16(s[np * 2u + 1u], qa[ks], b + 2u);
#endif
            }
        }
#if FM_SHARED_KV
        __syncthreads();
        fm_stage<FM_BK>(vtile, vh, kv_stride, key0, keys, tid);
        attn_cp_commit();
#endif
#if !FM_NOSPLIT
#pragma unroll
        for (u32 nt = 0u; nt < FM_NT; nt++) {
            sm.sc[rg][dw][nt][lane] = make_float4(s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
        }
        asm volatile("bar.sync %0, %1;" :: "r"(rg + 1u), "r"(FM_SPLIT_D * 32u) : "memory");
#endif
        bool masked = (key0 < solid_lo) || (key0 + FM_BK > solid_hi);
#pragma unroll
        for (u32 nt = 0u; nt < FM_NT; nt++) {
#if !FM_NOSPLIT
            if constexpr (FM_SPLIT_D == 2u) {
                float4 o4 = sm.sc[rg][dw ^ 1u][nt][lane];
                s[nt][0] += o4.x;
                s[nt][1] += o4.y;
                s[nt][2] += o4.z;
                s[nt][3] += o4.w;
            } else {
                float4 a = sm.sc[rg][0][nt][lane], b = sm.sc[rg][1][nt][lane];
                float4 c = sm.sc[rg][2][nt][lane], d = sm.sc[rg][3][nt][lane];
                s[nt][0] = a.x + b.x + c.x + d.x;
                s[nt][1] = a.y + b.y + c.y + d.y;
                s[nt][2] = a.z + b.z + c.z + d.z;
                s[nt][3] = a.w + b.w + c.w + d.w;
            }
#endif
#pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                float sv = s[nt][e] * sl;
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
        for (u32 nt = 0u; nt < FM_NT; nt++) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float u0 = fm_ninf(n0) ? 0.f : n0, u1 = fm_ninf(n1) ? 0.f : n1;
        const float a0 = fm_ninf(m0) ? 0.f : attn_exp2(m0 - u0);
        const float a1 = fm_ninf(m1) ? 0.f : attn_exp2(m1 - u1);
        m0 = n0;
        m1 = n1;
        l0 *= a0;
        l1 *= a1;
        if (__any_sync(0xFFFFFFFFu, a0 != 1.0f)) {
#pragma unroll
            for (u32 i = 0u; i < FM_DT; i++) {
                o[i][0] *= a0;
                o[i][1] *= a0;
            }
        }
        if (__any_sync(0xFFFFFFFFu, a1 != 1.0f)) {
#pragma unroll
            for (u32 i = 0u; i < FM_DT; i++) {
                o[i][2] *= a1;
                o[i][3] *= a1;
            }
        }
        u32 pa[FM_BK / 16u][4];
#pragma unroll
        for (u32 nt = 0u; nt < FM_NT; nt++) {
            float p0 = fm_ninf(s[nt][0]) ? 0.f : attn_exp2(s[nt][0] - u0);
            float p1 = fm_ninf(s[nt][1]) ? 0.f : attn_exp2(s[nt][1] - u0);
            float p2 = fm_ninf(s[nt][2]) ? 0.f : attn_exp2(s[nt][2] - u1);
            float p3 = fm_ninf(s[nt][3]) ? 0.f : attn_exp2(s[nt][3] - u1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            pa[nt >> 1u][(nt & 1u) * 2u] = prim::to_bf16x2(p0, p1);
            pa[nt >> 1u][(nt & 1u) * 2u + 1u] = prim::to_bf16x2(p2, p3);
        }

        attn_cp_wait0();
        __syncthreads();
        const bool has_next = (kb + 1u) < kb_hi;
#if !FM_SHARED_KV
        if (has_next) {
            fm_stage<FM_BK>(ktile, kh, kv_stride, (kb + 1u) * FM_BK, keys, tid);
            attn_cp_commit();
        }
#endif

        attn_flash_pv<FM_BK, FM_DT>(o, pa, vtile, dw << 4u, lane, fm_swz);

        if (has_next) {
#if FM_SHARED_KV
            __syncthreads();
            fm_stage<FM_BK>(ktile, kh, kv_stride, (kb + 1u) * FM_BK, keys, tid);
            attn_cp_commit();
#endif
            attn_cp_wait0();
            __syncthreads();
        }
    }

    mma::y_t* oh = out + u64(seq) * queries * q_stride + u64(head) * FM_D + u64(dw) * FM_DW;
    attn_flash_store<FM_DT>(oh, o, l0, l1, r0, r1, queries, q_stride, t);
}

#endif
