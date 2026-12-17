#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef FLASH_D
#define FLASH_D 128
#endif
#ifndef FLASH_WARPS
#define FLASH_WARPS 8
#endif
#ifndef FLASH_BK
#define FLASH_BK 64
#endif
#ifndef FLASH_MIN_BLOCKS
#define FLASH_MIN_BLOCKS 1
#endif
#ifndef FLASH_LISTED
#define FLASH_LISTED 0
#endif

#define FLASH_THREADS (FLASH_WARPS * 32)
#define FLASH_BQ (FLASH_WARPS * 16)
#define FLASH_ROW_BYTES (FLASH_D * 2)
#define FLASH_CHUNKS (FLASH_D / 8)
#define FLASH_TILE_BYTES (FLASH_BK * FLASH_ROW_BYTES)
#define FLASH_NT (FLASH_BK / 8)
#define FLASH_DT (FLASH_D / 8)
#define FLASH_KS (FLASH_D / 16)

// Byte offset of 16-byte chunk `c` of row `r`, bank-swizzled.
static __device__ __forceinline__ u32 flash_at(u32 r, u32 c) {
    return r * FLASH_ROW_BYTES + ((c ^ (r & 7u)) << 4u);
}

// Stages BK rows of one head into a swizzled tile.
static __device__ __forceinline__ void flash_stage(
    u32 tile, const u16* base, u64 stride, u32 key0, u32 keys, u32 tid) {
    // Tail rows read zero. Needs sm_80 for cp.async.
#pragma unroll
    for (u32 i = 0u; i < FLASH_BK * FLASH_CHUNKS / FLASH_THREADS; i++) {
        u32 idx = tid + i * FLASH_THREADS;
        u32 r = idx / FLASH_CHUNKS, c = idx % FLASH_CHUNKS;
        bool live = key0 + r < keys;
        const u16* src = base + u64(live ? key0 + r : 0u) * stride + (c << 3u);
        u32 dst = tile + flash_at(r, c);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(src), "r"(live ? 16u : 0u) : "memory");
    }
}

static __device__ __forceinline__ u32 flash_pack(float lo, float hi) { return prim::to_bf16x2(lo, hi); }

// Whole-sequence attention on tensor cores, BQ queries per block.
extern "C" __global__ __launch_bounds__(FLASH_THREADS, FLASH_MIN_BLOCKS) void tessera_flash_mma(
    const u16* q, const u16* k, const u16* v, mma::y_t* out, float scale, u32 queries, u32 keys,
    u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead
#if FLASH_LISTED
    , const u32* lists, u32 picks
#endif
) {
    extern __shared__ __align__(16) unsigned char flash_smem[];
    const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, g = lane >> 2u, t = lane & 3u;
    const u32 head = blockIdx.y % heads, seq = blockIdx.y / heads;
    const u32 kvh = head / (heads / kv_heads);
    const u32 q0 = blockIdx.x * FLASH_BQ;
    const u64 q_stride = u64(heads) * FLASH_D, kv_stride = u64(kv_heads) * FLASH_D;
    const u16* qh = q + u64(seq) * queries * q_stride + u64(head) * FLASH_D;
    const u16* kh = k + u64(seq) * keys * kv_stride + u64(kvh) * FLASH_D;
    const u16* vh = v + u64(seq) * keys * kv_stride + u64(kvh) * FLASH_D;
    const u32 smem = u32(__cvta_generic_to_shared(flash_smem));
#if FLASH_LISTED
    u32 own = 0u;
    if (!attn_listed_prefix(
            reinterpret_cast<u32*>(flash_smem), lists, seq, queries, keys, picks, q0, FLASH_BQ,
            tid, FLASH_THREADS, own)) {
        attn_listed_slow<FLASH_D, FLASH_BQ, FLASH_WARPS>(
            q, k, v, out, lists, scale, queries, keys, past, heads, kv_heads, back, ahead, picks,
            seq, head, kvh, q0, tid);
        return;
    }
    if (own == 0u) {
        for (u32 i = tid; i < min(FLASH_BQ, queries - q0) * (FLASH_D >> 2u); i += FLASH_THREADS) {
            u32 row = i / (FLASH_D >> 2u), c4 = (i % (FLASH_D >> 2u)) << 2u;
            mma::store_y4(
                out + (u64(seq) * queries + q0 + row) * q_stride + u64(head) * FLASH_D + c4,
                make_float4(0.f, 0.f, 0.f, 0.f));
        }
        return;
    }
    keys = own;
#endif

    // Keys each query sees: [from, to). Both grow with rows.
    auto lo_of = [&](u32 row) -> u32 { u32 p = past + row; return p > back ? p - back : 0u; };
    auto hi_of = [&](u32 row) -> u32 {
        u32 p = past + row;
        return (keys - 1u - min(p, keys - 1u) > ahead) ? p + ahead + 1u : keys;
    };
    const u32 last_row = min(q0 + FLASH_BQ, queries) - 1u;
    const u32 cta_lo = lo_of(q0), cta_hi = hi_of(last_row);
    const u32 solid_lo = lo_of(last_row), solid_hi = hi_of(q0);
    const u32 kb_lo = cta_lo / FLASH_BK, kb_hi = (min(cta_hi, keys) + FLASH_BK - 1u) / FLASH_BK;
    if (kb_hi <= kb_lo) {
        // No visible key: zero rows.
        for (u32 r = tid; r < min(FLASH_BQ, queries - q0) * (FLASH_D / 4u); r += FLASH_THREADS) {
            u32 row = r / (FLASH_D / 4u), c4 = (r % (FLASH_D / 4u)) << 2u;
            mma::store_y4(out + (u64(seq) * queries + q0 + row) * q_stride + u64(head) * FLASH_D + c4,
                          make_float4(0.f, 0.f, 0.f, 0.f));
        }
        return;
    }

    // Queries stay in registers as A fragments.
    const u32 r0 = q0 + warp * 16u + g, r1 = r0 + 8u;
    u32 qa[FLASH_KS][4];
#pragma unroll
    for (u32 ks = 0u; ks < FLASH_KS; ks++) {
        u32 c = ks * 16u + (t << 1u);
        qa[ks][0] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c) : 0u;
        qa[ks][1] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c) : 0u;
        qa[ks][2] = r0 < queries ? *reinterpret_cast<const u32*>(qh + u64(r0) * q_stride + c + 8u) : 0u;
        qa[ks][3] = r1 < queries ? *reinterpret_cast<const u32*>(qh + u64(r1) * q_stride + c + 8u) : 0u;
    }
    const u32 from0 = lo_of(min(r0, queries - 1u)), to0 = r0 < queries ? hi_of(r0) : 0u;
    const u32 from1 = lo_of(min(r1, queries - 1u)), to1 = r1 < queries ? hi_of(r1) : 0u;

    float o[FLASH_DT][4];
#pragma unroll
    for (u32 i = 0u; i < FLASH_DT; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = attn_neg_inf(), m1 = attn_neg_inf(), l0 = 0.f, l1 = 0.f;
    const float sl = scale * 1.4426950408889634f;

    flash_stage(smem, kh, kv_stride, kb_lo * FLASH_BK, keys, tid);
    flash_stage(smem + FLASH_TILE_BYTES, vh, kv_stride, kb_lo * FLASH_BK, keys, tid);
    attn_cp_commit();

    for (u32 kb = kb_lo; kb < kb_hi; kb++) {
        const u32 buf = ((kb - kb_lo) & 1u) * 2u * FLASH_TILE_BYTES;
        attn_cp_wait0();
        __syncthreads();
        if (kb + 1u < kb_hi) {
            const u32 nb = (((kb + 1u - kb_lo) & 1u) * 2u) * FLASH_TILE_BYTES;
            flash_stage(smem + nb, kh, kv_stride, (kb + 1u) * FLASH_BK, keys, tid);
            flash_stage(smem + nb + FLASH_TILE_BYTES, vh, kv_stride, (kb + 1u) * FLASH_BK, keys, tid);
            attn_cp_commit();
        }
        const u32 ktile = smem + buf, vtile = ktile + FLASH_TILE_BYTES;
        const u32 key0 = kb * FLASH_BK;

        float s[FLASH_NT][4];
#pragma unroll
        for (u32 i = 0u; i < FLASH_NT; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (u32 ks = 0u; ks < FLASH_KS; ks++) {
#pragma unroll
            for (u32 np = 0u; np < FLASH_NT / 2u; np++) {
                u32 b[4];
                u32 row = np * 16u + (lane & 7u) + ((lane >> 4u) << 3u);
                u32 chunk = ks * 2u + ((lane >> 3u) & 1u);
                attn_ldm_x4_s(b, ktile + flash_at(row, chunk));
                mma::mma_bf16_m16n8k16(s[np * 2u], qa[ks], b);
                mma::mma_bf16_m16n8k16(s[np * 2u + 1u], qa[ks], b + 2);
            }
        }

        // Keys outside the window or past the end score -inf.
        if (key0 < solid_lo || key0 + FLASH_BK > solid_hi) {
#pragma unroll
            for (u32 nt = 0u; nt < FLASH_NT; nt++) {
#pragma unroll
                for (u32 e = 0u; e < 4u; e++) {
                    u32 j = key0 + nt * 8u + (t << 1u) + (e & 1u);
                    bool ok = (e < 2u) ? (j >= from0 && j < to0) : (j >= from1 && j < to1);
                    if (!ok) s[nt][e] = attn_neg_inf();
                }
            }
        }

        float mx0 = attn_neg_inf(), mx1 = attn_neg_inf();
#pragma unroll
        for (u32 nt = 0u; nt < FLASH_NT; nt++) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float n0 = fmaxf(m0, mx0 * sl), n1 = fmaxf(m1, mx1 * sl);
        // A fully masked row keeps -inf, so shift by zero.
        const float u0 = n0 == attn_neg_inf() ? 0.f : n0, u1 = n1 == attn_neg_inf() ? 0.f : n1;
        const float a0 = attn_exp2(m0 - u0), a1 = attn_exp2(m1 - u1);
        m0 = n0;
        m1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (u32 i = 0u; i < FLASH_DT; i++) {
            o[i][0] *= a0;
            o[i][1] *= a0;
            o[i][2] *= a1;
            o[i][3] *= a1;
        }
        u32 pa[FLASH_BK / 16u][4];
#pragma unroll
        for (u32 nt = 0u; nt < FLASH_NT; nt++) {
            float p0 = attn_exp2(fmaf(s[nt][0], sl, -u0)), p1 = attn_exp2(fmaf(s[nt][1], sl, -u0));
            float p2 = attn_exp2(fmaf(s[nt][2], sl, -u1)), p3 = attn_exp2(fmaf(s[nt][3], sl, -u1));
            l0 += p0 + p1;
            l1 += p2 + p3;
            pa[nt >> 1u][(nt & 1u) * 2u] = flash_pack(p0, p1);
            pa[nt >> 1u][(nt & 1u) * 2u + 1u] = flash_pack(p2, p3);
        }

        attn_flash_pv<FLASH_BK, FLASH_DT>(o, pa, vtile, 0u, lane, flash_at);
    }

    mma::y_t* oh = out + u64(seq) * queries * q_stride + u64(head) * FLASH_D;
    attn_flash_store<FLASH_DT>(oh, o, l0, l1, r0, r1, queries, q_stride, t);
}

#endif
