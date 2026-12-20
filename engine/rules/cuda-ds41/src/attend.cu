// CUDA Blackwell DualAttend kernels (split-K K==V decode + M=16 Tensor-Core prefill/verify).
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "attend_mx8.cuh"
#include "attend_mx8_64.cuh"

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float da_wsum(float v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Decodes 4 packed bytes (8 E2M1 nibbles) scaled by `sc`.
TESSERA_FN void da_decode8_nvfp4(u32 q, float sc, float dst[8]) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    u32 sh = u32(mma::f32_to_f16(sc));
    sh |= sh << 16u;
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(sh));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(sh));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h2) : "r"(sh));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h3) : "r"(sh));
    dst[0] = mma::f16_to_f32(h0 & 0xFFFFu); dst[1] = mma::f16_to_f32(h0 >> 16u);
    dst[2] = mma::f16_to_f32(h1 & 0xFFFFu); dst[3] = mma::f16_to_f32(h1 >> 16u);
    dst[4] = mma::f16_to_f32(h2 & 0xFFFFu); dst[5] = mma::f16_to_f32(h2 >> 16u);
    dst[6] = mma::f16_to_f32(h3 & 0xFFFFu); dst[7] = mma::f16_to_f32(h3 >> 16u);
#else
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 b = (q >> (i << 3u)) & 0xFFu;
        dst[2u * i] = prim::from_e2m1(b & 0xFu) * sc;
        dst[2u * i + 1u] = prim::from_e2m1(b >> 4u) * sc;
    }
#endif
}

// Decodes 4 packed NVFP4 bytes into 8 packed BF16 values.
TESSERA_FN uint4 da_decode8_nvfp4_bf16(u32 q, u32 sh16, float sc) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    (void)sc;
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(sh16));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(sh16));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h2) : "r"(sh16));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h3) : "r"(sh16));
    return make_uint4(
        mma::f32x2_to_bf16x2(mma::f16_to_f32(h0 & 0xFFFFu), mma::f16_to_f32(h0 >> 16u)),
        mma::f32x2_to_bf16x2(mma::f16_to_f32(h1 & 0xFFFFu), mma::f16_to_f32(h1 >> 16u)),
        mma::f32x2_to_bf16x2(mma::f16_to_f32(h2 & 0xFFFFu), mma::f16_to_f32(h2 >> 16u)),
        mma::f32x2_to_bf16x2(mma::f16_to_f32(h3 & 0xFFFFu), mma::f16_to_f32(h3 >> 16u)));
#else
    (void)sh16;
    float v[8];
    da_decode8_nvfp4(q, sc, v);
    return make_uint4(prim::to_bf16x2(v[0], v[1]), prim::to_bf16x2(v[2], v[3]),
                      prim::to_bf16x2(v[4], v[5]), prim::to_bf16x2(v[6], v[7]));
#endif
}

// Loads 8 floats from f32/bf16/fp8/nvfp4_g16 at 8-aligned offset.
TESSERA_FN void da_ld8(const u8* buf, u64 off, u32 fmt, float dst[8]) {
    if (fmt == 0u) {
        const float* p = reinterpret_cast<const float*>(buf + (off << 2u));
        float4 a = *reinterpret_cast<const float4*>(p);
        float4 b = *reinterpret_cast<const float4*>(p + 4u);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else if (fmt == 1u) {
        u32 raw[4];
        mma::ld_nc_v4(buf + (off << 1u), raw);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            dst[2u * i] = __uint_as_float(raw[i] << 16u);
            dst[2u * i + 1u] = __uint_as_float(raw[i] & 0xffff0000u);
        }
    } else if (fmt == 2u) {
        uint2 raw = *reinterpret_cast<const uint2*>(buf + off);
        float2 a0 = mma::e4m3x2_to_f32x2(raw.x), a1 = mma::e4m3x2_to_f32x2(raw.x >> 16u);
        float2 b0 = mma::e4m3x2_to_f32x2(raw.y), b1 = mma::e4m3x2_to_f32x2(raw.y >> 16u);
        dst[0] = a0.x; dst[1] = a0.y; dst[2] = a1.x; dst[3] = a1.y;
        dst[4] = b0.x; dst[5] = b0.y; dst[6] = b1.x; dst[7] = b1.y;
    } else {
        const u8* p = buf + (off >> 4u) * 9ull;
        float sc = mma::e4m3_to_f32(p[0]);
        u32 bo = 1u + (static_cast<u32>(off & 15u) >> 1u);
        u32 q = u32(p[bo]) | (u32(p[bo + 1u]) << 8u) | (u32(p[bo + 2u]) << 16u) | (u32(p[bo + 3u]) << 24u);
        da_decode8_nvfp4(q, sc, dst);
    }
}

TESSERA_FN uint4 da_ld8_bf16(const u8* buf, u64 off, u32 fmt) {
    if (fmt == 1u) return *reinterpret_cast<const uint4*>(buf + (off << 1u));
    float v[8];
    da_ld8(buf, off, fmt, v);
    return make_uint4(prim::to_bf16x2(v[0], v[1]), prim::to_bf16x2(v[2], v[3]),
                      prim::to_bf16x2(v[4], v[5]), prim::to_bf16x2(v[6], v[7]));
}

TESSERA_FN void da_step_online(float sc, float& m, float& l, float& corr, float& wt) {
    bool drop = da_ninf(sc);
    bool seen = da_live(l);
    float next = seen ? fmaxf(m, sc) : sc;
    corr = seen ? da_exp2(m - next) : 0.0f;
    wt = drop ? 0.0f : da_exp2(sc - next);
    m = next;
    l = fmaf(l, corr, wt);
}

struct DaDecSmem {
    union alignas(16) {
        float q[8][8][64];
        float o[4][DA_D];
    };
    float dot[4][2][2][8];
    float m[4], l[4];
};

TESSERA_FN void da_stage_q_group(
    const DaArgs& a, u32 row, u32 h0, u32 hn, u32 warp, u32 lane, float qs,
    float q_sm[8][8][64]) {
    if (warp < hn) {
        u64 qb = (u64(row) * a.heads + u64(h0 + warp)) * u64(DA_D);
#pragma unroll
        for (u32 hh = 0u; hh < 2u; hh++) {
            float tmp[8];
            da_ld8(static_cast<const u8*>(a.q), qb + u64(hh * 256u + lane * 8u), a.q_fmt, tmp);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) q_sm[warp][i][(hh << 5u) | lane] = tmp[i] * qs;
        }
    }
    __syncthreads();
}

TESSERA_FN void da_reset_group(float (&acc)[8][8], float (&m_g)[8], float (&l_g)[8]) {
#pragma unroll
    for (u32 g = 0u; g < 8u; g++) {
        m_g[g] = attn_neg_inf();
        l_g[g] = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) acc[g][i] = 0.0f;
    }
}

struct DaRowSpan {
    u32 s, p, lo, n_swa, klen, ks, ke;
    bool valid_row;
};

TESSERA_FN DaRowSpan da_row_span(const DaArgs& a, u32 row, u32 sp) {
    DaRowSpan r{};
    r.s = (a.ragged != 0u) ? a.slots[row] : (row / a.live_ctx);
    r.p = (a.ragged != 0u) ? a.positions[row] : (row % a.live_ctx);
    r.valid_row = (a.ragged == 0u) || (r.s < a.seqs && r.p < a.live_ctx);
    r.lo = (r.valid_row && r.p + 1u > a.window) ? (r.p + 1u - a.window) : 0u;
    r.n_swa = r.valid_row ? (r.p + 1u - r.lo) : 0u;
    r.klen = r.valid_row ? ((r.p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (r.klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, r.klen) : a.topk);
    u32 total_k = r.valid_row ? (r.n_swa + eff_topk) : 0u;
    da_span(total_k, a.splits, sp, r.ks, r.ke);
    return r;
}

TESSERA_FN void da_zero_heads(const DaArgs& a, u32 row, u32 h0, u32 h_cnt, u32 sp, u32 tid) {
    for (u32 h = 0u; h < h_cnt; h++) {
        u64 list = u64(row) * a.heads + u64(h0 + h);
        if (a.splits == 1u) {
            for (u32 d = tid; d < DA_D; d += DA_THREADS) da_st_f(a.out, list * DA_D + d, 0.0f, a.out_fmt);
        } else {
            u64 pb = (list * a.splits + sp) * u64(DA_STRIDE);
            if (tid == 0u) {
                da_st_f(a.out, pb + DA_D, attn_neg_inf(), 0u);
                da_st_f(a.out, pb + DA_D + 1u, 0.0f, 0u);
            }
            for (u32 d = tid; d < DA_D; d += DA_THREADS) da_st_f(a.out, pb + d, 0.0f, 0u);
        }
    }
}

// Split-K single-load decode kernel for D==512.
TESSERA_FN void da_dec512(const DaArgs& a) {
    __shared__ DaDecSmem sm;
    u32 sp = blockIdx.x % a.splits;
    u32 row = blockIdx.x / a.splits;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    if (row >= limit) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 pair = warp >> 1u, half = warp & 1u;
    DaRowSpan rs = da_row_span(a, row, sp);
    if (!rs.valid_row || rs.ks >= rs.ke) {
        da_zero_heads(a, row, 0u, a.heads, sp, tid);
        return;
    }
    u32 s = rs.s, lo = rs.lo, n_swa = rs.n_swa, klen = rs.klen, ks = rs.ks, ke = rs.ke;

    u64 id_base = u64(row) * u64(a.id_stride);
    float qs = a.scale * DA_LOG2E;
    u32 qcol = (half << 5u) | lane;

    for (u32 h0 = 0u; h0 < a.heads; h0 += 8u) {
        u32 hn = min(a.heads - h0, 8u);
        da_stage_q_group(a, row, h0, hn, warp, lane, qs, sm.q);
        float acc[8][8], m_g[8], l_g[8];
        da_reset_group(acc, m_g, l_g);
        u32 iter = 0u;
        for (u32 idx = ks + pair; idx < ke; idx += 4u, iter++) {
            const u8* kptr = nullptr;
            u64 kbase = 0ull;
            u32 kfmt = 0u;
            bool ok = da_resolve_key(a, s, lo, n_swa, klen, id_base, idx, kptr, kbase, kfmt);
            if (!ok) continue;
            float kv[8];
            da_ld8(kptr, kbase + u64(half) * 256ull + u64(lane) * 8ull, kfmt, kv);
            float dot[8];
#pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                dot[g] = 0.0f;
                if (g < hn) {
#pragma unroll
                    for (u32 i = 0u; i < 8u; i++) dot[g] = fmaf(sm.q[g][i][qcol], kv[i], dot[g]);
                }
            }
            u32 buf = iter & 1u;
#pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                if (g < hn) {
                    float wv = da_wsum(dot[g]);
                    if (lane == 0u) sm.dot[pair][buf][half][g] = wv;
                }
            }
            asm volatile("bar.sync %0, 64;" :: "r"(pair + 1u) : "memory");
#pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                if (g < hn) {
                    float sc = sm.dot[pair][buf][0][g] + sm.dot[pair][buf][1][g];
                    float corr = 1.0f, wt = 0.0f;
                    da_step_online(sc, m_g[g], l_g[g], corr, wt);
#pragma unroll
                    for (u32 i = 0u; i < 8u; i++) acc[g][i] = fmaf(kv[i], wt, acc[g][i] * corr);
                }
            }
        }
        __syncthreads();

        for (u32 g = 0u; g < hn; g++) {
            if (lane == 0u && half == 0u) {
                sm.m[pair] = m_g[g];
                sm.l[pair] = l_g[g];
            }
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) sm.o[pair][half * 256u + lane * 8u + i] = acc[g][i];
            __syncthreads();
            u32 qh = h0 + g;
            u64 list = u64(row) * a.heads + qh;
            float sk2 = attn_neg_inf();
            bool has_sk = (a.splits == 1u);
            if (has_sk) sk2 = a.sinks[qh] * DA_LOG2E;
            float best = attn_neg_inf();
            bool any = false;
#pragma unroll
            for (u32 w = 0u; w < 4u; w++) {
                if (da_live(sm.l[w])) { best = any ? fmaxf(best, sm.m[w]) : sm.m[w]; any = true; }
            }
            if (has_sk) best = any ? fmaxf(best, sk2) : sk2;
            float sc_w[4], denom = has_sk ? da_exp2(sk2 - best) : 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 4u; w++) {
                sc_w[w] = da_live(sm.l[w]) ? da_exp2(sm.m[w] - best) : 0.0f;
                denom = fmaf(sm.l[w], sc_w[w], denom);
            }
            float inv = (any && da_live(denom)) ? (1.0f / denom) : 0.0f;
            u64 pb = (list * a.splits + sp) * u64(DA_STRIDE);
            if (a.splits > 1u && tid == 0u) {
                da_st_f(a.out, pb + DA_D, any ? best : attn_neg_inf(), 0u);
                da_st_f(a.out, pb + DA_D + 1u, denom, 0u);
            }
            for (u32 d = tid; d < DA_D; d += DA_THREADS) {
                float val = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 4u; w++) val = fmaf(sm.o[w][d], sc_w[w], val);
                if (a.splits == 1u) da_st_f(a.out, list * DA_D + d, val * inv, a.out_fmt);
                else da_st_f(a.out, pb + d, val, 0u);
            }
            __syncthreads();
        }
    }
}

struct alignas(16) DaTcSmem {
    u16 kv[DA_BK][DA_D + 8u];
    union alignas(16) {
        u32 raw[DA_BK][72u];
        float sc[8u][16u][16u];
    };
    u16 p[16u][16u];
    const u8* kptr[DA_BK];
    u64 kbase[DA_BK];
    float m[16u], l[16u], corr[16u];
    u8 kfmt[DA_BK];
    u8 valid[DA_BK];
};

// Tensor-Core 16-head kernel for D==512 (8 warps x 64 dims).
TESSERA_FN void da_tc512(const DaArgs& a) {
    __shared__ DaTcSmem sm;
    u32 hg_count = a.heads >> 4u;
    u32 sp = blockIdx.x % a.splits;
    u32 rh = blockIdx.x / a.splits;
    u32 hg = rh % hg_count;
    u32 row = rh / hg_count;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    if (row >= limit) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 h0 = hg << 4u;
    DaRowSpan rs = da_row_span(a, row, sp);
    if (!rs.valid_row || rs.ks >= rs.ke) {
        da_zero_heads(a, row, h0, 16u, sp, tid);
        return;
    }
    u32 s = rs.s, lo = rs.lo, n_swa = rs.n_swa, klen = rs.klen, ks = rs.ks, ke = rs.ke;

    if (tid < 16u) {
        sm.m[tid] = (a.splits == 1u) ? (a.sinks[h0 + tid] * DA_LOG2E) : attn_neg_inf();
        sm.l[tid] = (a.splits == 1u) ? 1.0f : 0.0f;
    }

    // Load Q[16, 64] for this warp into registers.
    u32 d_base = warp * 64u;
    u32 rg = lane >> 2u, t = lane & 3u, col = t << 1u;
    u32 qr[4][4];
    u64 qb = u64(row) * a.heads * u64(DA_D);
    u64 qr0 = qb + u64(h0 + rg) * u64(DA_D) + d_base;
    u64 qr8 = qb + u64(h0 + rg + 8u) * u64(DA_D) + d_base;
#pragma unroll
    for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
        u32 k0 = ks_i * 16u + col;
        u32 k8 = k0 + 8u;
        auto ld2 = [&](u64 off) -> u32 {
            if (a.q_fmt == 1u) return *reinterpret_cast<const u32*>(static_cast<const u16*>(a.q) + off);
            float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(a.q) + off);
            return attn_pack2<true>(v.x, v.y);
        };
        qr[ks_i][0] = ld2(qr0 + k0);
        qr[ks_i][1] = ld2(qr8 + k0);
        qr[ks_i][2] = ld2(qr0 + k8);
        qr[ks_i][3] = ld2(qr8 + k8);
    }

    float acc[8][4];
#pragma unroll
    for (u32 n = 0u; n < 8u; n++) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) acc[n][i] = 0.0f;
    }

    u64 id_base = u64(row) * u64(a.id_stride);
    float qs = a.scale * DA_LOG2E;
    u32 krow = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kcol = ((lane >> 3u) & 1u) * 8u;

    for (u32 k0 = ks; k0 < ke; k0 += DA_BK) {
        u32 kt = min(ke - k0, DA_BK);
        u32 any_v = 0u;
        if (tid < DA_BK) {
            const u8* kp = nullptr;
            u64 kb = 0ull;
            u32 kf = 0u;
            bool ok = (tid < kt) && da_resolve_key(a, s, lo, n_swa, klen, id_base, k0 + tid, kp, kb, kf);
            sm.kptr[tid] = kp;
            sm.kbase[tid] = kb;
            sm.kfmt[tid] = u8(kf);
            sm.valid[tid] = ok ? 1u : 0u;
            any_v = ok ? 1u : 0u;
        }
        if (__syncthreads_or(any_v) == 0) continue;

        // Warp-coalesced 16B load and decode into shared BF16 KV.
#pragma unroll
        for (u32 rep = 0u; rep < 2u; rep++) {
            u32 r = (warp << 1u) + rep;
            if (sm.valid[r] == 0u) {
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                continue;
            }
            const u8* kp = sm.kptr[r];
            u64 kb = sm.kbase[r];
            u32 kf = u32(sm.kfmt[r]);
            if (kf == 4u) {
                const u8* rp = kp + (kb >> 4u) * 9ull;
                if ((reinterpret_cast<u64>(rp) & 15ull) == 0ull) {
                    if (lane < 18u) {
                        uint4 v = __ldg(reinterpret_cast<const uint4*>(rp) + lane);
                        *reinterpret_cast<uint4*>(&sm.raw[r][lane * 4u]) = v;
                    }
                    __syncwarp();
                    u32 bo = lane * 9u;
                    const u8* sb = reinterpret_cast<const u8*>(sm.raw[r]);
                    float sc_f = mma::e4m3_to_f32(sb[bo]);
                    u32 sh16 = u32(mma::f32_to_f16(sc_f));
                    sh16 |= sh16 << 16u;
                    u32 b1 = bo + 1u, w0 = b1 >> 2u, sh = (b1 & 3u) << 3u;
                    u32 v0 = sm.raw[r][w0], v1 = sm.raw[r][w0 + 1u];
                    u32 v2 = sh ? sm.raw[r][w0 + 2u] : 0u;
                    u32 q0 = sh ? __funnelshift_r(v0, v1, sh) : v0;
                    u32 q1 = sh ? __funnelshift_r(v1, v2, sh) : v1;
                    *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u]) = da_decode8_nvfp4_bf16(q0, sh16, sc_f);
                    *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u + 8u]) = da_decode8_nvfp4_bf16(q1, sh16, sc_f);
                } else {
                    *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u]) = da_ld8_bf16(kp, kb + u64(lane) * 16ull, kf);
                    *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u + 8u]) = da_ld8_bf16(kp, kb + u64(lane) * 16ull + 8ull, kf);
                }
            } else if (kf == 1u) {
                const u16* p16 = reinterpret_cast<const u16*>(kp) + kb + u64(lane) * 16ull;
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u]) = __ldg(reinterpret_cast<const uint4*>(p16));
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u + 8u]) = __ldg(reinterpret_cast<const uint4*>(p16 + 8u));
            } else {
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u]) = da_ld8_bf16(kp, kb + u64(lane) * 16ull, kf);
                *reinterpret_cast<uint4*>(&sm.kv[r][lane * 16u + 8u]) = da_ld8_bf16(kp, kb + u64(lane) * 16ull + 8ull, kf);
            }
        }
        __syncthreads();

        // Q_w[16, 64] @ KV_w[16, 64]^T -> S_w[16, 16].
        float s0[4] = {}, s1[4] = {};
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
            u32 b[4];
            u32 dc = d_base + ks_i * 16u + kcol;
            attn_ldm_x4(b, &sm.kv[krow][dc]);
            attn_mma<true>(s0, qr[ks_i], b);
            attn_mma<true>(s1, qr[ks_i], b + 2u);
        }
        sm.sc[warp][rg][col] = s0[0]; sm.sc[warp][rg][col + 1u] = s0[1];
        sm.sc[warp][rg + 8u][col] = s0[2]; sm.sc[warp][rg + 8u][col + 1u] = s0[3];
        sm.sc[warp][rg][8u + col] = s1[0]; sm.sc[warp][rg][8u + col + 1u] = s1[1];
        sm.sc[warp][rg + 8u][8u + col] = s1[2]; sm.sc[warp][rg + 8u][8u + col + 1u] = s1[3];
        __syncthreads();

        // Reduce warps across D and update online softmax.
        u32 hh = tid >> 4u;
        u32 kk = tid & 15u;
        float logit = attn_neg_inf();
        if (sm.valid[kk] != 0u) {
            float sum = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; w++) sum += sm.sc[w][hh][kk];
            logit = sum * qs;
        }
        // Warp-half (16-lane) max over kk = 0..15.
        float rmax = logit;
#pragma unroll
        for (u32 o = 8u; o > 0u; o >>= 1u) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
        float old_m = sm.m[hh];
        float old_l = sm.l[hh];
        bool has_tile = !da_ninf(rmax);
        float new_m = has_tile ? (da_live(old_l) ? fmaxf(old_m, rmax) : rmax) : old_m;
        float corr = (has_tile && da_live(old_l)) ? da_exp2(old_m - new_m) : 1.0f;
        float pr = (has_tile && !da_ninf(logit)) ? da_exp2(logit - new_m) : 0.0f;
        float psum = pr;
#pragma unroll
        for (u32 o = 8u; o > 0u; o >>= 1u) psum += __shfl_xor_sync(0xffffffffu, psum, o);
        if (kk == 0u) {
            sm.m[hh] = new_m;
            sm.l[hh] = has_tile ? fmaf(old_l, corr, psum) : old_l;
            sm.corr[hh] = corr;
        }
        sm.p[hh][kk] = prim::to_bf16(pr);
        __syncthreads();

        // Rescale O and run P @ KV via m16n8k16 MMAs.
        float sc0 = sm.corr[rg], sc8 = sm.corr[rg + 8u];
#pragma unroll
        for (u32 n = 0u; n < 8u; n++) {
            acc[n][0] *= sc0; acc[n][1] *= sc0;
            acc[n][2] *= sc8; acc[n][3] *= sc8;
        }
        u32 pa[4] = {
            *reinterpret_cast<const u32*>(&sm.p[rg][col]),
            *reinterpret_cast<const u32*>(&sm.p[rg + 8u][col]),
            *reinterpret_cast<const u32*>(&sm.p[rg][col + 8u]),
            *reinterpret_cast<const u32*>(&sm.p[rg + 8u][col + 8u]),
        };
        u32 mi = lane >> 3u;
        u32 vr = (mi & 1u) * 8u + (lane & 7u);
        u32 vc = (mi >> 1u) * 8u;
#pragma unroll
        for (u32 dp = 0u; dp < 4u; dp++) {
            u32 vb[4];
            attn_ldm_x4_t(vb, &sm.kv[vr][d_base + dp * 16u + vc]);
            attn_mma<true>(acc[dp * 2u], pa, vb);
            attn_mma<true>(acc[dp * 2u + 1u], pa, vb + 2u);
        }
    }

    // Store O[16, 64] per warp.
    float inv0 = (a.splits == 1u && da_live(sm.l[rg])) ? (1.0f / sm.l[rg]) : 1.0f;
    float inv8 = (a.splits == 1u && da_live(sm.l[rg + 8u])) ? (1.0f / sm.l[rg + 8u]) : 1.0f;
    if (a.splits > 1u && warp == 0u && lane < 16u) {
        u64 list = u64(row) * a.heads + u64(h0 + lane);
        u64 pb = (list * a.splits + sp) * u64(DA_STRIDE);
        da_st_f(a.out, pb + DA_D, sm.m[lane], 0u);
        da_st_f(a.out, pb + DA_D + 1u, sm.l[lane], 0u);
    }
    u64 l0 = u64(row) * a.heads + u64(h0 + rg);
    u64 l8 = u64(row) * a.heads + u64(h0 + rg + 8u);
    u64 ob0 = (a.splits == 1u) ? (l0 * DA_D) : ((l0 * a.splits + sp) * DA_STRIDE);
    u64 ob8 = (a.splits == 1u) ? (l8 * DA_D) : ((l8 * a.splits + sp) * DA_STRIDE);
    u32 ofmt = (a.splits == 1u) ? a.out_fmt : 0u;
#pragma unroll
    for (u32 n = 0u; n < 8u; n++) {
        u32 d = d_base + n * 8u + col;
        da_st2(a.out, ob0 + d, acc[n][0] * inv0, acc[n][1] * inv0, ofmt);
        da_st2(a.out, ob8 + d, acc[n][2] * inv8, acc[n][3] * inv8, ofmt);
    }
}

// General fallback for arbitrary dim <= 512 (e.g. small test graphs).
TESSERA_FN void da_gen(const DaArgs& a) {
    u32 g = blockIdx.x;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    u32 row = g / a.heads;
    u32 qh = g % a.heads;
    if (row >= limit) return;
    u32 tid = threadIdx.x;
    u32 d0 = tid, d1 = tid + DA_THREADS;
    bool d0_ok = d0 < a.dim, d1_ok = d1 < a.dim;
    u32 s = (a.ragged != 0u) ? a.slots[row] : (row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[row] : (row % a.live_ctx);
    u64 q_off = (u64(row) * a.heads + qh) * u64(a.dim);
    if (a.ragged != 0u && (s >= a.seqs || p >= a.live_ctx)) {
        if (d0_ok) da_st_f(a.out, q_off + d0, 0.0f, a.out_fmt);
        if (d1_ok) da_st_f(a.out, q_off + d1, 0.0f, a.out_fmt);
        return;
    }
    float q0 = d0_ok ? da_ld_f(a.q, q_off + d0, a.q_fmt) : 0.0f;
    float q1 = d1_ok ? da_ld_f(a.q, q_off + d1, a.q_fmt) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    float m = a.sinks[qh], l = 1.0f;
    __shared__ float red[8];
    u32 lo = (p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    u32 n_swa = p + 1u - lo;
    u32 klen = (p + 1u) / a.ratio;
    u64 id_base = u64(row) * u64(a.id_stride);
    auto ld_one = [&](const u8* buf, u64 o, u32 fmt) -> float {
        if (fmt == 4u) {
            const u8* pb = buf + (o >> 4u) * 9ull;
            u32 sub = u32(o & 15u);
            u32 b = pb[1u + (sub >> 1u)];
            return prim::from_e2m1(((sub & 1u) != 0u) ? (b >> 4u) : (b & 0xfu)) * mma::e4m3_to_f32(pb[0]);
        }
        return da_ld_f(buf, o, fmt);
    };
    for (u32 idx = 0u; idx < n_swa + a.topk; idx++) {
        const u8* kptr = nullptr;
        u64 kbase = 0ull;
        u32 kfmt = 0u;
        if (!da_resolve_key(a, s, lo, n_swa, klen, id_base, idx, kptr, kbase, kfmt)) continue;
        float kv0 = d0_ok ? ld_one(kptr, kbase + d0, kfmt) : 0.0f;
        float kv1 = d1_ok ? ld_one(kptr, kbase + d1, kfmt) : 0.0f;
        float v = da_wsum(q0 * kv0 + q1 * kv1);
        if ((tid & 31u) == 0u) red[tid >> 5u] = v;
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) dot += red[w];
        dot *= a.scale;
        float mn = fmaxf(m, dot);
        float corr = expf(m - mn);
        float pr = expf(dot - mn);
        m = mn;
        l = l * corr + pr;
        acc0 = acc0 * corr + pr * kv0;
        acc1 = acc1 * corr + pr * kv1;
        __syncthreads();
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0_ok) da_st_f(a.out, q_off + d0, acc0 * inv, a.out_fmt);
    if (d1_ok) da_st_f(a.out, q_off + d1, acc1 * inv, a.out_fmt);
}

}  // namespace

#define DA_ENTRY(NAME, CALL, MIN_BLK)                                                              \
    extern "C" __global__ __launch_bounds__(DA_THREADS, MIN_BLK) void NAME(                        \
        const void* q, const u8* swa, const u8* comp, const u32* ids, const float* sinks,          \
        const u32* slots, const u32* positions, void* out, const u32* swa_pt, const u32* comp_pt,  \
        float scale, u32 seqs, u32 rows, u32 live_ctx, u32 heads, u32 splits,                      \
        u32 window, u32 ratio, u32 id_stride, u32 topk, u32 dim, u32 cd,                           \
        u32 swa_mode, u32 swa_stride, u32 swa_pshift, u32 comp_ctx, u32 comp_pshift, u32 ragged,   \
        u32 packed_ids, u32 q_fmt, u32 swa_fmt, u32 comp_fmt, u32 out_fmt) {                       \
        DaArgs a{q, swa, comp, ids, slots, positions, swa_pt, comp_pt, sinks, out, scale,          \
                 seqs, rows, live_ctx, heads, splits, window, ratio, id_stride, topk, dim, cd,     \
                 swa_mode, swa_stride, swa_pshift, comp_ctx, comp_pshift, ragged, packed_ids,      \
                 q_fmt, swa_fmt, comp_fmt, out_fmt};                                               \
        CALL(a);                                                                                   \
    }

#define DA_ENTRY_64(NAME, CALL, SM_T, NTH, MIN_BLK)                                                \
    extern "C" __global__ __launch_bounds__(NTH, MIN_BLK) void NAME(                               \
        const void* q, const u8* swa, const u8* comp, const u32* ids, const float* sinks,          \
        const u32* slots, const u32* positions, void* out, const u32* swa_pt, const u32* comp_pt,  \
        float scale, u32 seqs, u32 rows, u32 live_ctx, u32 heads, u32 splits,                      \
        u32 window, u32 ratio, u32 id_stride, u32 topk, u32 dim, u32 cd,                           \
        u32 swa_mode, u32 swa_stride, u32 swa_pshift, u32 comp_ctx, u32 comp_pshift, u32 ragged,   \
        u32 packed_ids, u32 q_fmt, u32 swa_fmt, u32 comp_fmt, u32 out_fmt,                         \
        const void* rope_cos, const void* rope_sin, u32 rope_flags, u32 rope_cos_off) {            \
        extern __shared__ uint4 raw_smem[];                                                        \
        DaArgs a{q, swa, comp, ids, slots, positions, swa_pt, comp_pt, sinks, out, scale,          \
                 seqs, rows, live_ctx, heads, splits, window, ratio, id_stride, topk, dim, cd,     \
                 swa_mode, swa_stride, swa_pshift, comp_ctx, comp_pshift, ragged, packed_ids,      \
                 q_fmt, swa_fmt, comp_fmt, out_fmt};                                               \
        DaRopeArgs rp{rope_cos, rope_sin, rope_flags, rope_cos_off};                               \
        CALL(a, rp, *reinterpret_cast<SM_T*>(raw_smem));                                           \
    }

DA_ENTRY(tessera_ds41_da_dec512, da_dec512, 1)
DA_ENTRY(tessera_ds41_da_tc512, da_tc512, 2)
DA_ENTRY(tessera_ds41_da_mx8n, da_tc512_mx8<4u>, 2)
DA_ENTRY(tessera_ds41_da_mx8f, da_tc512_mx8<2u>, 2)
DA_ENTRY_64(tessera_ds41_da_mx8n64, da_tc512_mx8_64<false>, DaMx8Smem64, DA64_THREADS, DA64_MIN_BLOCKS)
DA_ENTRY_64(tessera_ds41_da_mx8n64_mx8, da_tc512_mx8_64<true>, DaMx8Smem64, DA64_THREADS, DA64_MIN_BLOCKS)
DA_ENTRY_64(tessera_ds41_da_mx8n64_w16, da_tc512_mx8_64_w16<false>, DaMx8Smem64W16, DA64_W16_THREADS, DA64_MIN_BLOCKS)
DA_ENTRY_64(tessera_ds41_da_mx8n64_w16_mx8, da_tc512_mx8_64_w16<true>, DaMx8Smem64W16, DA64_W16_THREADS, DA64_MIN_BLOCKS)
DA_ENTRY(tessera_ds41_da_gen, da_gen, 1)

constexpr u32 DA_MERGE_THREADS = 128u;
constexpr u32 DA_MERGE_MAX_SP = 64u;

extern "C" __global__ __launch_bounds__(DA_MERGE_THREADS) void tessera_ds41_da_merge(
    const float* __restrict__ partials, const float* __restrict__ sinks, void* __restrict__ out,
    u32 lists, u32 heads, u32 splits, u32 out_fmt) {
    u32 list = blockIdx.x;
    if (list >= lists) return;
    u32 tid = threadIdx.x;
    __shared__ float s_w[DA_MERGE_MAX_SP], s_inv, s_best;
    const float* base = partials + u64(list) * u64(splits) * u64(DA_STRIDE);
    if (tid < 32u) {
        float sk2 = (tid == 0u) ? (sinks[list % heads] * DA_LOG2E) : attn_neg_inf();
        float best = sk2;
        float2 ml0 = (tid < splits)
            ? __ldg(reinterpret_cast<const float2*>(base + u64(tid) * DA_STRIDE + DA_D))
            : make_float2(attn_neg_inf(), 0.0f);
        if (da_live(ml0.y)) best = fmaxf(best, ml0.x);
        u32 s1 = tid + 32u;
        float2 ml1 = (s1 < splits)
            ? __ldg(reinterpret_cast<const float2*>(base + u64(s1) * DA_STRIDE + DA_D))
            : make_float2(attn_neg_inf(), 0.0f);
        if (da_live(ml1.y)) best = fmaxf(best, ml1.x);
        for (u32 s = tid + DA_MERGE_MAX_SP; s < splits; s += 32u) {
            float2 ml = __ldg(reinterpret_cast<const float2*>(base + u64(s) * DA_STRIDE + DA_D));
            if (da_live(ml.y)) best = fmaxf(best, ml.x);
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
        float denom = (tid == 0u) ? da_exp2(sk2 - best) : 0.0f;
        if (tid < splits) {
            float w0 = da_live(ml0.y) ? da_exp2(ml0.x - best) : 0.0f;
            s_w[tid] = w0;
            if (da_live(ml0.y)) denom = fmaf(ml0.y, w0, denom);
        }
        if (s1 < splits) {
            float w1 = da_live(ml1.y) ? da_exp2(ml1.x - best) : 0.0f;
            s_w[s1] = w1;
            if (da_live(ml1.y)) denom = fmaf(ml1.y, w1, denom);
        }
        for (u32 s = tid + DA_MERGE_MAX_SP; s < splits; s += 32u) {
            float2 ml = __ldg(reinterpret_cast<const float2*>(base + u64(s) * DA_STRIDE + DA_D));
            if (da_live(ml.y)) denom = fmaf(ml.y, da_exp2(ml.x - best), denom);
        }
        denom = da_wsum(denom);
        if (tid == 0u) {
            s_best = best;
            s_inv = da_live(denom) ? (1.0f / denom) : 0.0f;
        }
    }
    prim::block_sync();
    float inv = s_inv;
    u32 d4 = tid << 2u;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u32 cached = min(splits, DA_MERGE_MAX_SP);
    const float* p_col = base + d4;
    for (u32 s = 0u; s < cached; s++, p_col += DA_STRIDE) {
        float w = s_w[s];
        if (w > 0.0f) attn_fma4(sum, p_col, w);
    }
    if (splits > DA_MERGE_MAX_SP) {
        float best = s_best;
        for (u32 s = DA_MERGE_MAX_SP; s < splits; s++, p_col += DA_STRIDE) {
            float2 ml = __ldg(reinterpret_cast<const float2*>(base + u64(s) * DA_STRIDE + DA_D));
            if (da_live(ml.y)) attn_fma4(sum, p_col, da_exp2(ml.x - best));
        }
    }
    da_st4(out, u64(list) * DA_D + d4,
           make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv), out_fmt);
}

#endif
