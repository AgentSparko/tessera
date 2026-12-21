// Fused MXFP8 HyperConn up-mix and K%32 linear CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#include "mxfp8_k32_tc.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mk_ld_e(const u8* p, u64 idx, bool bf16) {
    return bf16 ? __uint_as_float(u32(__ldg(reinterpret_cast<const u16*>(p) + idx)) << 16u)
                : __ldg(reinterpret_cast<const float*>(p) + idx);
}
TESSERA_FN float2 mk_ld_e2(const u8* p, u64 idx, bool bf16) {
    if (!bf16) return __ldg(reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p) + idx));
    u32 h = __ldg(reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx));
    return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xFFFF0000u));
}
TESSERA_FN void mk_st_e(u8* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}
TESSERA_FN void mk_st_e2(u8* p, u64 idx, float v0, float v1, bool bf16) {
    if (bf16) *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(v0, v1);
    else *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + idx) = make_float2(v0, v1);
}

TESSERA_FN uint2 mk_ld_sm2(const u32* s, u32 w, u32 sh) {
    if (sh == 0u) return make_uint2(s[w], s[w + 1u]);
    u32 a = s[w], b = s[w + 1u], c = s[w + 2u];
    return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
}
TESSERA_FN float2 mk_scale2(float2 v, float sc) { return make_float2(v.x * sc, v.y * sc); }
TESSERA_FN float mk_dot4(float a, float2 w0, float2 w1, float4 x) {
    return fmaf(w0.x, x.x, fmaf(w0.y, x.y, fmaf(w1.x, x.z, fmaf(w1.y, x.w, a))));
}
TESSERA_FN float mk_dot8(float a, uint2 qw, float sc, float4 xa, float4 xb) {
    a = mk_dot4(a, mk_scale2(mma::w8x2_to_f32x2(qw.x), sc),
                mk_scale2(mma::w8x2_to_f32x2(qw.x >> 16u), sc), xa);
    return mk_dot4(a, mk_scale2(mma::w8x2_to_f32x2(qw.y), sc),
                   mk_scale2(mma::w8x2_to_f32x2(qw.y >> 16u), sc), xb);
}
TESSERA_FN float4 mk_ld_x4_bf16(const u16* __restrict__ p) {
    uint2 h = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
}
TESSERA_FN void mk_ld_x8_bf16(const u16* __restrict__ p, float4& a, float4& b) {
    uint4 h = __ldg(reinterpret_cast<const uint4*>(p));
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
}
TESSERA_FN float mk_mix_val(float dot, float hv, u32 flags) {
    if ((flags & MK_R_MM) != 0u) dot = mk_r_bf16(dot);
    float sig = 1.0f / (1.0f + expf(-dot));
    if ((flags & MK_R_SIG) != 0u) sig = mk_r_bf16(sig);
    float prod = sig * hv;
    return ((flags & MK_R_MUL) != 0u) ? mk_r_bf16(prod) : prod;
}
template <u32 RM, bool UNR>
TESSERA_FN void mk_accum_one(float acc[RM], const u32* sm_u32, const u8* sm_u8,
                             const u8* __restrict__ x_base, bool x_bf16, u32 b_off, u32 w_idx,
                             u32 sh, u32 col, u32 k, u32 active_m) {
    float sc = lu_e8m0(sm_u8[b_off]);
    uint2 qw = mk_ld_sm2(sm_u32, w_idx, sh);
    constexpr u32 R_UNR = (UNR && RM <= 4u) ? RM : 1u;
    auto ld4 = [&](u32 r, u32 d) {
        u64 off = u64((RM == 1u) ? 0u : min(r, active_m - 1u)) * u64(k) + u64(col + d);
        return x_bf16 ? mk_ld_x4_bf16(reinterpret_cast<const u16*>(x_base) + off)
                      : *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_base) + off);
    };
    float2 wa0 = mk_scale2(mma::w8x2_to_f32x2(qw.x), sc);
    float2 wa1 = mk_scale2(mma::w8x2_to_f32x2(qw.x >> 16u), sc);
#pragma unroll R_UNR
    for (u32 r = 0u; r < RM; r++) acc[r] = mk_dot4(acc[r], wa0, wa1, ld4(r, 0u));
    float2 wb0 = mk_scale2(mma::w8x2_to_f32x2(qw.y), sc);
    float2 wb1 = mk_scale2(mma::w8x2_to_f32x2(qw.y >> 16u), sc);
#pragma unroll R_UNR
    for (u32 r = 0u; r < RM; r++) acc[r] = mk_dot4(acc[r], wb0, wb1, ld4(r, 4u));
}

template <bool PREFETCH, u32 RM>
TESSERA_FN void mk_stream_row(float acc[RM], u32* sm_u32, const u8* __restrict__ x_base,
                              const u8* __restrict__ w_a, bool x_bf16, u32 phase, u64 w_rem,
                              u32 nblk, u32 k, u32 active_m, u32 lane, u64 pol, bool early) {
    u32 tail_lanes = (phase == 0u) ? 1u : 2u, chunks = nblk >> 4u, tail_blk = nblk & 15u;
    u32 b_off0 = phase + (lane >> 2u) * 33u;
    u32 q_off0 = b_off0 + 1u + ((lane & 3u) << 3u), w0_idx = q_off0 >> 2u, sh = (q_off0 & 3u) << 3u;
    const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
    uint4 cur0, cur1;
    auto ld_full = [&](u32 ch, uint4& d0, uint4& d1) {
        u64 p = u64(ch) * 528ull;
        d0 = mk_ld_stream4(w_a + p + u64(lane << 4u), pol);
        if (lane < tail_lanes) d1 = mk_ld_evict4_safe(w_a, p + 512ull + u64(lane << 4u), w_rem, pol);
    };
    auto ld_tail = [&](uint4& d0) {
        if (lane < ((phase + tail_blk * 33u + 15u) >> 4u))
            d0 = mk_ld_evict4_safe(w_a, u64(chunks) * 528ull + u64(lane << 4u), w_rem, pol);
    };
    if constexpr (PREFETCH) {
        if (!early) TESSERA_PDL();
        if (chunks > 0u) ld_full(0u, cur0, cur1);
        else if (tail_blk > 0u) ld_tail(cur0);
        if (early) TESSERA_PDL();
    } else {
        (void)early;
    }
    for (u32 ch = 0u; ch < chunks; ch++) {
        if constexpr (PREFETCH) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = cur0;
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = cur1;
        } else {
            u64 p = u64(ch) * 528ull;
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = mk_ld_stream4(w_a + p + u64(lane << 4u), pol);
            if (lane < tail_lanes)
                *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) =
                    mk_ld_evict4_safe(w_a, p + 512ull + u64(lane << 4u), w_rem, pol);
        }
        __syncwarp();
        if constexpr (PREFETCH) {
            if (ch + 1u < chunks) ld_full(ch + 1u, cur0, cur1);
            else if (tail_blk > 0u) ld_tail(cur0);
        }
        u32 col_base = (ch << 9u) + (lane << 3u);
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++)
            mk_accum_one<RM, PREFETCH>(acc, sm_u32, sm_u8, x_base, x_bf16, b_off0 + step * 264u,
                                       w0_idx + step * 66u, sh, col_base + (step << 8u), k, active_m);
        __syncwarp();
    }
    if (tail_blk > 0u) {
        if (lane < ((phase + tail_blk * 33u + 15u) >> 4u))
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) =
                PREFETCH ? cur0 : mk_ld_evict4_safe(w_a, u64(chunks) * 528ull + u64(lane << 4u), w_rem, pol);
        __syncwarp();
        u32 col_base = (chunks << 9u) + (lane << 3u);
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) {
            if ((step * 8u + (lane >> 2u)) < tail_blk)
                mk_accum_one<RM, PREFETCH>(acc, sm_u32, sm_u8, x_base, x_bf16, b_off0 + step * 264u,
                                           w0_idx + step * 66u, sh, col_base + (step << 8u), k, active_m);
        }
        __syncwarp();
    }
}
// Warp-streaming GEMV with coalesced 128-bit smem staging.
template <bool HC_MIX, u32 RM>
TESSERA_FN void mk_stream(const u8* __restrict__ x, const u8* __restrict__ w,
                          const u8* __restrict__ hn, u8* __restrict__ out, u32 m, u32 out_cols,
                          u32 k, u32 hc, u32 flags) {
    constexpr bool M1_PAIR = (!HC_MIX && RM == 1u);
    constexpr u32 SM_W = M1_PAIR ? 304u : 136u;
    __shared__ __align__(16) u32 sm_buf[MK_STR_WARPS][SM_W];
    u32 warp = threadIdx.x >> 5u, m0 = blockIdx.y * RM;
    u32 col = (blockIdx.x * MK_STR_WARPS + warp) << (M1_PAIR ? 1u : 0u);
    if (col >= out_cols || m0 >= m) return;
    u32 lane = threadIdx.x & 31u, nblk = k >> 5u, streams = HC_MIX ? hc : 1u, total_w_rows = streams * out_cols;
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(total_w_rows) * row_bytes, pol = lu_evict_pol();
    bool x_bf16 = (flags & MK_X_BF16) != 0u, y_bf16 = (flags & MK_Y_BF16) != 0u;
    const u8* x_base = x + u64(m0) * u64(k) * (x_bf16 ? 2ull : 4ull);
    u32* sm_u32 = sm_buf[warp];
    auto ld_x8 = [&](u32 c, float4& a, float4& b) {
        if (x_bf16) mk_ld_x8_bf16(reinterpret_cast<const u16*>(x_base) + c, a, b);
        else { const float* xf = reinterpret_cast<const float*>(x_base) + c; a = *reinterpret_cast<const float4*>(xf); b = *reinterpret_cast<const float4*>(xf + 4u); }
    };
    if constexpr (M1_PAIR) {
        bool has_r1 = (col + 1u < out_cols);
        if (nblk <= 18u && has_r1) {
            u64 row_off = u64(col) * row_bytes, w0_a = row_off & ~15ull, w_rem = w_total - w0_a;
            u32 phase = u32(row_off & 15ull), rb32 = u32(row_bytes), nvecs = (phase + (rb32 << 1u) + 15u) >> 4u;
            const u8* wa = w + w0_a;
            bool safe = (row_off + (row_bytes << 1u) + 16ull <= w_total);
            auto ld_v = [&](u32 vi) {
                u64 off = u64(vi) << 4u;
                return safe ? mk_ld_stream4(wa + off, pol) : mk_ld_evict4_safe(wa, off, w_rem, pol);
            };
            if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
            uint4 v0 = (lane < nvecs) ? ld_v(lane) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = (lane + 32u < nvecs) ? ld_v(lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v2 = (lane + 64u < nvecs) ? ld_v(lane + 64u) : make_uint4(0u, 0u, 0u, 0u);
            if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
            if (lane < nvecs) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = v0;
            if (lane + 32u < nvecs) *reinterpret_cast<uint4*>(sm_u32 + ((lane + 32u) << 2u)) = v1;
            if (lane + 64u < nvecs) *reinterpret_cast<uint4*>(sm_u32 + ((lane + 64u) << 2u)) = v2;
            __syncwarp();
            const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
            float acc0 = 0.0f, acc1 = 0.0f;
            u32 lb = lane >> 2u, sub_q = 1u + ((lane & 3u) << 3u);
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nblk) {
                    float4 xa, xb;
                    ld_x8((step << 8u) + (lane << 3u), xa, xb);
                    u32 b0 = phase + bi * 33u, q0 = b0 + sub_q, b1 = b0 + rb32, q1 = b1 + sub_q;
                    acc0 = mk_dot8(acc0, mk_ld_sm2(sm_u32, q0 >> 2u, (q0 & 3u) << 3u), lu_e8m0(sm_u8[b0]), xa, xb);
                    acc1 = mk_dot8(acc1, mk_ld_sm2(sm_u32, q1 >> 2u, (q1 & 3u) << 3u), lu_e8m0(sm_u8[b1]), xa, xb);
                }
            }
            if (nblk > 16u && lane < 16u) {
                u32 is_r1 = lane >> 3u, bi = 16u + ((lane & 7u) >> 2u);
                if (bi < nblk) {
                    u32 bo = phase + bi * 33u + (is_r1 ? rb32 : 0u), qo = bo + 1u + ((lane & 3u) << 3u);
                    float4 xa, xb;
                    ld_x8((bi << 5u) + ((lane & 3u) << 3u), xa, xb);
                    float d = mk_dot8(0.0f, mk_ld_sm2(sm_u32, qo >> 2u, (qo & 3u) << 3u), lu_e8m0(sm_u8[bo]), xa, xb);
                    if (is_r1) acc1 += d; else acc0 += d;
                }
            }
            acc0 = lu_warp_sum(acc0); acc1 = lu_warp_sum(acc1);
            if (lane == 0u) mk_st_e2(out, u64(m0) * u64(out_cols) + u64(col), acc0, acc1, y_bf16);
            return;
        }
        bool early = (flags & MK_EARLY) != 0u;
        for (u32 c = 0u; c < (has_r1 ? 2u : 1u); c++) {
            u32 rc = col + c;
            u64 row_off = u64(rc) * row_bytes, w0_a = row_off & ~15ull, w_rem = w_total - w0_a;
            float acc[1] = {0.0f};
            mk_stream_row<true, 1u>(acc, sm_u32, x_base, w + w0_a, x_bf16, u32(row_off & 15ull), w_rem, nblk, k, 1u, lane, pol, early);
            float v = lu_warp_sum(acc[0]);
            if (lane == 0u) mk_st_e(out, u64(m0) * u64(out_cols) + u64(rc), v, y_bf16);
        }
        return;
    }
    u32 active_m = (RM == 1u) ? 1u : min(RM, m - m0);
    bool hn_bf16 = (flags & MK_HN_BF16) != 0u, reg_x = (HC_MIX && RM == 1u) && (nblk <= 16u);
    float4 rx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), rx1 = rx0, rx2 = rx0, rx3 = rx0;
    if constexpr (HC_MIX && RM <= 4u) {
        if (nblk <= 8u && streams <= 4u) {
            uint4 wv[4]; u32 ph[4];
            if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) if (s < streams) {
                u64 ro = u64(s * out_cols + col) * row_bytes, wa = ro & ~15ull;
                ph[s] = u32(ro & 15ull);
                if (lane < ((ph[s] + u32(row_bytes) + 15u) >> 4u)) wv[s] = mk_ld_evict4_safe(w + wa, u64(lane << 4u), w_total - wa, pol);
            }
            if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
            u32 blk0 = lane >> 2u;
            if constexpr (RM == 1u) { if (blk0 < nblk) ld_x8(lane << 3u, rx0, rx1); }
            u32 hr = (RM == 1u) ? 0u : (lane >> 2u), hs = (RM == 1u) ? lane : (lane & 3u);
            float hvl = (hr < active_m && hs < streams) ? mk_ld_e(hn, u64(m0 + hr) * u64(total_w_rows) + u64(hs * out_cols + col), hn_bf16) : 0.0f;
            float sum[RM];
#pragma unroll
            for (u32 r = 0u; r < RM; r++) sum[r] = 0.0f;
            const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                float hv_r[RM];
#pragma unroll
                for (u32 r = 0u; r < RM; r++)
                    hv_r[r] = __shfl_sync(0xFFFFFFFFu, hvl, (RM == 1u) ? s : ((r << 2u) | s));
                if (s < streams) {
                    u32 phase = ph[s], b_off0 = phase + blk0 * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3u);
                    if (lane < ((phase + u32(row_bytes) + 15u) >> 4u)) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = wv[s];
                    __syncwarp();
                    float acc[RM];
                    if constexpr (RM == 1u) {
                        acc[0] = (blk0 < nblk) ? mk_dot8(0.0f, mk_ld_sm2(sm_u32, q_off0 >> 2u, (q_off0 & 3u) << 3u), lu_e8m0(sm_u8[b_off0]), rx0, rx1) : 0.0f;
                    } else if (blk0 < nblk) {
                        float sc = lu_e8m0(sm_u8[b_off0]);
                        uint2 qw = mk_ld_sm2(sm_u32, q_off0 >> 2u, (q_off0 & 3u) << 3u);
                        float2 wa0 = mk_scale2(mma::w8x2_to_f32x2(qw.x), sc);
                        float2 wa1 = mk_scale2(mma::w8x2_to_f32x2(qw.x >> 16u), sc);
                        float2 wb0 = mk_scale2(mma::w8x2_to_f32x2(qw.y), sc);
                        float2 wb1 = mk_scale2(mma::w8x2_to_f32x2(qw.y >> 16u), sc);
#pragma unroll
                        for (u32 r = 0u; r < RM; r++) {
                            float4 xa, xb;
                            u64 off = u64(min(r, active_m - 1u)) * u64(k) + u64(lane << 3u);
                            if (x_bf16) mk_ld_x8_bf16(reinterpret_cast<const u16*>(x_base) + off, xa, xb);
                            else { const float* xf = reinterpret_cast<const float*>(x_base) + off; xa = *reinterpret_cast<const float4*>(xf); xb = *reinterpret_cast<const float4*>(xf + 4u); }
                            acc[r] = mk_dot4(mk_dot4(0.0f, wa0, wa1, xa), wb0, wb1, xb);
                        }
                    } else {
#pragma unroll
                        for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;
                    }
                    if (s + 1u < streams) __syncwarp();
#pragma unroll
                    for (u32 r = 0u; r < RM; r++) if (r < active_m) {
                        acc[r] = lu_warp_sum(acc[r]);
                        if (lane == 0u) sum[r] += mk_mix_val(acc[r], hv_r[r], flags);
                    }
                }
            }
            if (lane == 0u) {
                float inv_hc = 1.0f / float(streams);
#pragma unroll
                for (u32 r = 0u; r < RM; r++) if (r < active_m)
                    mk_st_e(out, u64(m0 + r) * u64(out_cols) + u64(col), sum[r] * inv_hc, y_bf16);
            }
            return;
        }
    }
    constexpr bool DO_PREFETCH = (RM <= 4u) && !HC_MIX;
    if constexpr (!DO_PREFETCH) TESSERA_PDL();
    if constexpr (HC_MIX && RM == 1u) {
        if (reg_x) {
            u32 blk0 = lane >> 2u; if (blk0 < nblk) ld_x8(lane << 3u, rx0, rx1);
            if (nblk > 8u && (8u + blk0) < nblk) ld_x8(256u + (lane << 3u), rx2, rx3);
        }
    }
    float sum[RM];
    if constexpr (HC_MIX) { for (u32 r = 0u; r < RM; r++) sum[r] = 0.0f; }
    for (u32 s = 0u; s < streams; s++) {
        u32 w_row = s * out_cols + col;
        u64 row_off = u64(w_row) * row_bytes, w0_a_off = row_off & ~15ull, w_rem = w_total - w0_a_off;
        u32 phase = u32(row_off & 15ull); const u8* w_a = w + w0_a_off;
        float acc[RM]; for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;
        if (HC_MIX && RM == 1u && reg_x) {
            u32 nvecs = (phase + u32(row_bytes) + 15u) >> 4u;
            if (lane < nvecs) *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = mk_ld_evict4_safe(w_a, u64(lane << 4u), w_rem, pol);
            if (nvecs > 32u && lane < (nvecs - 32u)) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = mk_ld_evict4_safe(w_a, 512ull + u64(lane << 4u), w_rem, pol);
            __syncwarp();
            const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
            u32 blk0 = lane >> 2u, b_off0 = phase + blk0 * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3u), w0_idx = q_off0 >> 2u, sh = (q_off0 & 3u) << 3u;
            if (blk0 < nblk) acc[0] = mk_dot8(acc[0], mk_ld_sm2(sm_u32, w0_idx, sh), lu_e8m0(sm_u8[b_off0]), rx0, rx1);
            if (nblk > 8u && (8u + blk0) < nblk) acc[0] = mk_dot8(acc[0], mk_ld_sm2(sm_u32, w0_idx + 66u, sh), lu_e8m0(sm_u8[b_off0 + 264u]), rx2, rx3);
            __syncwarp();
        } else mk_stream_row<DO_PREFETCH, RM>(acc, sm_u32, x_base, w_a, x_bf16, phase, w_rem, nblk, k, active_m, lane, pol, (flags & MK_EARLY) != 0u);
#pragma unroll
        for (u32 r = 0u; r < RM; r++) if (r < active_m) acc[r] = lu_warp_sum(acc[r]);
        if (lane == 0u) for (u32 r = 0u; r < RM; r++) if (r < active_m) {
            if constexpr (HC_MIX) sum[r] += mk_mix_val(acc[r], mk_ld_e(hn, u64(m0 + r) * u64(total_w_rows) + u64(w_row), hn_bf16), flags);
            else mk_st_e(out, u64(m0 + r) * u64(out_cols) + u64(col), acc[r], y_bf16);
        }
    }
    if constexpr (HC_MIX) if (lane == 0u) {
        float inv_hc = 1.0f / float(streams);
        for (u32 r = 0u; r < RM; r++) if (r < active_m) mk_st_e(out, u64(m0 + r) * u64(out_cols) + u64(col), sum[r] * inv_hc, y_bf16);
    }
}

// Coalesced 4-row-per-warp GEMV for short K <= 512 (nblk <= 16).
template <u32 RM>
TESSERA_FN void mk_mm_short(const u8* __restrict__ x, const u8* __restrict__ w, u8* __restrict__ out, u32 m, u32 out_cols, u32 k, u32 flags) {
    constexpr u32 WARPS = 2u; __shared__ __align__(16) u32 sm_buf[WARPS][540];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, col0 = (blockIdx.x * WARPS + warp) * 4u, m0 = blockIdx.y * RM;
    if (col0 >= out_cols || m0 >= m) return;
    u32 nblk = k >> 5u, row_bytes = nblk * 33u; u64 base_off = u64(col0) * u64(row_bytes), w_a_off = base_off & ~15ull;
    u32 phase0 = u32(base_off & 15ull), nvecs = (phase0 + row_bytes * 4u + 15u) >> 4u;
    u64 w_rem = u64(out_cols) * u64(row_bytes) - w_a_off, pol = lu_evict_pol();
    u32* sm_u32 = sm_buf[warp]; const u8* w_a = w + w_a_off;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
#pragma unroll 1
    for (u32 v = lane; v < nvecs; v += 32u) *reinterpret_cast<uint4*>(sm_u32 + (v << 2u)) = mk_ld_evict4_safe(w_a, u64(v << 4u), w_rem, pol);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
    __syncwarp();
    bool x_bf16 = (flags & MK_X_BF16) != 0u, y_bf16 = (flags & MK_Y_BF16) != 0u;
    u32 sub_row = lane >> 3u, sub_lane = lane & 7u, row_base = phase0 + sub_row * row_bytes, active_m = (RM == 1u) ? 1u : min(RM, m - m0);
    const u8 *sm_u8 = reinterpret_cast<const u8*>(sm_u32), *x_base = x + u64(m0) * u64(k) * (x_bf16 ? 2ull : 4ull);
    float acc[RM];
#pragma unroll
    for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;
    u32 n_sub = nblk << 2u;
#pragma unroll 1
    for (u32 cid = sub_lane; cid < n_sub; cid += 8u) {
        u32 blk = cid >> 2u, q_sub = cid & 3u, b_off = row_base + blk * 33u, q_off = b_off + 1u + (q_sub << 3u), col_k = cid << 3u;
        float sc = lu_e8m0(sm_u8[b_off]); uint2 qw = mk_ld_sm2(sm_u32, q_off >> 2u, (q_off & 3u) << 3u);
        auto accum4 = [&](u32 q16, u32 d) {
            float2 w0 = mk_scale2(mma::w8x2_to_f32x2(q16), sc), w1 = mk_scale2(mma::w8x2_to_f32x2(q16 >> 16u), sc);
#pragma unroll
            for (u32 r = 0u; r < RM; r++) {
                u64 off = u64((RM == 1u) ? 0u : min(r, active_m - 1u)) * u64(k) + u64(col_k + d);
                if (x_bf16) {
                    uint2 h = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(x_base) + off));
                    acc[r] = fmaf(w0.x, __uint_as_float(h.x << 16u), fmaf(w0.y, __uint_as_float(h.x & 0xFFFF0000u),
                             fmaf(w1.x, __uint_as_float(h.y << 16u), fmaf(w1.y, __uint_as_float(h.y & 0xFFFF0000u), acc[r]))));
                } else acc[r] = mk_dot4(acc[r], w0, w1, *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_base) + off));
            }
        };
        accum4(qw.x, 0u); accum4(qw.y, 4u);
    }
#pragma unroll
    for (u32 r = 0u; r < RM; r++) if (r < active_m) {
        float v = acc[r]; v += __shfl_xor_sync(0xFFFFFFFFu, v, 4u); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2u); v += __shfl_xor_sync(0xFFFFFFFFu, v, 1u);
        if (sub_lane == 0u) mk_st_e(out, u64(m0 + r) * u64(out_cols) + u64(col0 + sub_row), v, y_bf16);
    }
}

template <u32 BN, u32 SW_W, u32 THREADS, u32 MAX_NB>
TESSERA_FN void mk_stage_w(u32 (&sw)[BN][SW_W], u8 (&w_ph)[BN], const u8* w, u32 w_row0,
                           u32 row_limit, u64 row_bytes, u64 w_total, u32 b0, u32 nb, u32 tid) {
    constexpr u32 MAX_VECS = (MAX_NB * 33u + 30u) >> 4u;
    constexpr u32 V_TOT = BN * MAX_VECS;
    u32 active_vecs = (nb * 33u + 30u) >> 4u;
    u64 b_off = u64(b0) * 33ull;
    for (u32 idx = tid; idx < V_TOT; idx += THREADS) {
        u32 r = idx / MAX_VECS;
        u32 c = idx - r * MAX_VECS;
        if (c >= active_vecs) continue;
        u32 gr = w_row0 + r;
        bool ok = gr < row_limit;
        u64 base = u64(gr) * row_bytes + b_off;
        u64 aligned = base & ~15ull;
        u64 p = aligned + (u64(c) << 4u);
        if (ok && p + 16ull <= w_total) {
            matmul::cp16(&sw[r][c << 2u], w + p, true);
        } else if (ok && p < w_total) {
            u8* dst = reinterpret_cast<u8*>(&sw[r][c << 2u]);
            u32 rem = u32(w_total - p);
#pragma unroll
            for (u32 j = 0u; j < 16u; j++) dst[j] = (j < rem) ? w[p + j] : 0u;
        } else {
            *reinterpret_cast<uint4*>(&sw[r][c << 2u]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < BN) {
        u32 gr = w_row0 + tid;
        u64 base = u64(gr) * row_bytes + b_off;
        w_ph[tid] = (gr < row_limit) ? u8(base & 15u) : 0u;
    }
    matmul::cp_commit();
}

#if MK_BLACKWELL

template <u32 BM, u32 BN, u32 SX_W, u32 SXS_W>
struct alignas(16) MkMx8Smem {
    u32 sx[BM][SX_W];
    u8 sxs[BM][SXS_W];
    u32 sw[2][BN][44];
    u8 w_ph[2][BN];
};

template <u32 BM, u32 BN, u32 SX_W, u32 SXS_W, u32 SW_W, u32 MAX_BK, u32 WM, u32 WN>
TESSERA_FN void mk_mma_mx8(
    const u32 (&sx)[BM][SX_W],
    const u8 (&sxs)[BM][SXS_W],
    const u32 (&sw)[BN][SW_W],
    const u8 (&w_ph)[BN],
    u32 x_b0,
    u32 nb,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    float (&acc)[WM][WN][4]) {
#pragma unroll
    for (u32 bk = 0u; bk < MAX_BK; bk++) {
        if (bk >= nb) break;
        u32 xk = (x_b0 + bk) << 3u;
        u32 a[WM][4];
        u32 sa[WM];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm0 = m_base + (mi << 4u) + g;
            u32 rm1 = rm0 + 8u;
            a[mi][0] = sx[rm0][xk + t];
            a[mi][1] = sx[rm1][xk + t];
            a[mi][2] = sx[rm0][xk + t + 4u];
            a[mi][3] = sx[rm1][xk + t + 4u];
            sa[mi] = u32(sxs[(t & 1u) ? rm1 : rm0][x_b0 + bk]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 rn = n_base + (ni << 3u) + g;
            u32 byte_off = u32(w_ph[rn]) + bk * 33u;
            u32 sb = u32(reinterpret_cast<const u8*>(sw[rn])[byte_off]);
            u32 q_off = byte_off + 1u;
            u32 w0 = (q_off >> 2u) + t;
            u32 sh = (q_off & 3u) << 3u;
            u32 b[2];
            b[0] = __funnelshift_r(sw[rn][w0], sw[rn][w0 + 1u], sh);
            b[1] = __funnelshift_r(sw[rn][w0 + 4u], sw[rn][w0 + 5u], sh);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                mma::mma_mx8(acc[mi][ni], a[mi], b, sa[mi], sb);
            }
        }
    }
}

#else

template <u32 BM, u32 BN>
struct alignas(16) MkF16Smem {
    u32 sx[BM][36];
    float sxs[BM][2];
    u32 sw[2][BN][28];
    u8 w_ph[2][BN];
};

template <u32 BM, u32 BN, u32 WM, u32 WN>
TESSERA_FN void mk_mma_f16(
    const u32 (&sx)[BM][36],
    const float (&sxs)[BM][2],
    const u32 (&sw)[BN][28],
    const u8 (&w_ph)[BN],
    u32 nb,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    float (&acc)[WM][WN][4]) {
    for (u32 bk = 0u; bk < nb; bk++) {
        u32 xk = bk << 4u;
        u32 a0[WM][4];
        u32 a1[WM][4];
        float sa0[WM];
        float sa1[WM];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm0 = m_base + (mi << 4u) + g;
            u32 rm1 = rm0 + 8u;
            a0[mi][0] = sx[rm0][xk + t];
            a0[mi][1] = sx[rm1][xk + t];
            a0[mi][2] = sx[rm0][xk + t + 4u];
            a0[mi][3] = sx[rm1][xk + t + 4u];
            a1[mi][0] = sx[rm0][xk + 8u + t];
            a1[mi][1] = sx[rm1][xk + 8u + t];
            a1[mi][2] = sx[rm0][xk + 12u + t];
            a1[mi][3] = sx[rm1][xk + 12u + t];
            sa0[mi] = sxs[rm0][bk];
            sa1[mi] = sxs[rm1][bk];
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 rn = n_base + (ni << 3u) + g;
            const u8* swb = reinterpret_cast<const u8*>(sw[rn]);
            u32 qb = u32(w_ph[rn]) + bk * 33u + 1u + (t << 1u);
            u32 b0[2] = {
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb)),
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 8u)),
            };
            u32 b1[2] = {
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 16u)),
                mma::w8x2_to_f16x2(mk_smem_u16(swb, qb + 24u)),
            };
            u32 rn0 = n_base + (ni << 3u) + (t << 1u);
            u32 rn1 = rn0 + 1u;
            float sb0 = lu_e8m0(reinterpret_cast<const u8*>(sw[rn0])[u32(w_ph[rn0]) + bk * 33u]);
            float sb1 = lu_e8m0(reinterpret_cast<const u8*>(sw[rn1])[u32(w_ph[rn1]) + bk * 33u]);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma::mma_m16n8k16(p, a0[mi], b0);
                mma::mma_m16n8k16(p, a1[mi], b1);
                acc[mi][ni][0] += (p[0] * sa0[mi]) * sb0;
                acc[mi][ni][1] += (p[1] * sa0[mi]) * sb1;
                acc[mi][ni][2] += (p[2] * sa1[mi]) * sb0;
                acc[mi][ni][3] += (p[3] * sa1[mi]) * sb1;
            }
        }
    }
}

#endif

template <u32 WM, u32 WN>
TESSERA_FN void mk_tc_mix(float (&mix)[WM][WN][4], const float (&acc)[WM][WN][4], const u8* hn,
                          u32 m, u32 out_cols, u32 total_w_rows, u32 r0, u32 n0, u32 s_off,
                          u32 m_base, u32 n_base, u32 g, u32 t, u32 flags) {
    bool hn_bf16 = (flags & MK_HN_BF16) != 0u;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row0 = r0 + m_base + (mi << 4u) + g;
        u32 row1 = row0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lcol = n0 + n_base + (ni << 3u) + (t << 1u);
            if (lcol + 1u < out_cols) {
                u32 col = s_off + lcol;
                if (row0 < m) {
                    float2 h = mk_ld_e2(hn, u64(row0) * u64(total_w_rows) + u64(col), hn_bf16);
                    mix[mi][ni][0] += mk_mix_val(acc[mi][ni][0], h.x, flags);
                    mix[mi][ni][1] += mk_mix_val(acc[mi][ni][1], h.y, flags);
                }
                if (row1 < m) {
                    float2 h = mk_ld_e2(hn, u64(row1) * u64(total_w_rows) + u64(col), hn_bf16);
                    mix[mi][ni][2] += mk_mix_val(acc[mi][ni][2], h.x, flags);
                    mix[mi][ni][3] += mk_mix_val(acc[mi][ni][3], h.y, flags);
                }
            }
        }
    }
}

template <u32 WM, u32 WN>
TESSERA_FN void mk_tc_store(const float (&vals)[WM][WN][4], u8* out, u32 m, u32 out_cols, u32 r0,
                            u32 n0, u32 m_base, u32 n_base, u32 g, u32 t, float scale,
                            bool y_bf16) {
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row0 = r0 + m_base + (mi << 4u) + g;
        u32 row1 = row0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = n0 + n_base + (ni << 3u) + (t << 1u);
            if (col + 1u < out_cols) {
                if (row0 < m) {
                    mk_st_e2(out, u64(row0) * u64(out_cols) + u64(col),
                             vals[mi][ni][0] * scale, vals[mi][ni][1] * scale, y_bf16);
                }
                if (row1 < m) {
                    mk_st_e2(out, u64(row1) * u64(out_cols) + u64(col),
                             vals[mi][ni][2] * scale, vals[mi][ni][3] * scale, y_bf16);
                }
            }
        }
    }
}

template <bool HC_MIX, u32 BM, u32 BN, u32 WM, u32 WN, u32 WN_WARPS, u32 THREADS, bool CACHE_X>
TESSERA_FN void mk_tc(const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ hn,
                      u8* __restrict__ out, u32 m, u32 out_cols, u32 k, u32 hc, u32 flags) {
    u32 nb_tiles = (out_cols + BN - 1u) / BN;
    u32 mb_tiles = (m + BM - 1u) / BM;
    u32 bx;
    u32 by;
    matmul::swizzle(nb_tiles, mb_tiles, blockIdx.x, blockIdx.y, bx, by);
    u32 n0 = bx * BN;
    u32 r0 = by * BM;
    if (n0 >= out_cols || r0 >= m) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 m_base = (warp / WN_WARPS) * (WM * 16u);
    u32 n_base = (warp % WN_WARPS) * (WN * 8u);

    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 streams = HC_MIX ? hc : 1u;
    u32 total_w_rows = streams * out_cols;
    u64 w_total = u64(total_w_rows) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u;
    bool y_bf16 = (flags & MK_Y_BF16) != 0u;

    float mix[WM][WN][4];
    if constexpr (HC_MIX) {
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++)
                mix[mi][ni][0] = mix[mi][ni][1] = mix[mi][ni][2] = mix[mi][ni][3] = 0.0f;
    }

#if MK_BLACKWELL
    constexpr u32 CH_SH = 2u;
    constexpr u32 CH_NB = 4u;
    constexpr u32 SW_W = 44u;
    constexpr u32 SX_W = CACHE_X ? 84u : 36u;
    constexpr u32 SXS_W = CACHE_X ? 12u : 4u;
    __shared__ MkMx8Smem<BM, BN, SX_W, SXS_W> sm;
#else
    constexpr u32 CH_SH = 1u;
    constexpr u32 CH_NB = 2u;
    constexpr u32 SW_W = 28u;
    __shared__ MkF16Smem<BM, BN> sm;
#endif

    u32 nchunks = (nblk + CH_NB - 1u) >> CH_SH;
    u32 st = 0u;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
    mk_stage_w<BN, SW_W, THREADS, CH_NB>(sm.sw[0], sm.w_ph[0], w, n0, out_cols, row_bytes, w_total,
                                         0u, min(CH_NB, nblk), tid);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
#if MK_BLACKWELL
    bool cached_x = CACHE_X && (nblk <= 10u);
    if (cached_x) {
        mk_quant_tile<BM, SX_W, SXS_W, THREADS>(sm.sx, sm.sxs, x, m, r0, k, 0u, 0u, nblk, x_bf16,
                                                tid);
    }
#endif

    for (u32 s = 0u; s < streams; s++) {
        float acc[WM][WN][4];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        for (u32 ch = 0u; ch < nchunks; ch++) {
            u32 b0 = ch << CH_SH;
            u32 nb = min(CH_NB, nblk - b0);
            bool has_next = (ch + 1u < nchunks) || (s + 1u < streams);
            if (has_next) {
                u32 ns = (ch + 1u < nchunks) ? s : (s + 1u);
                u32 nch = (ch + 1u < nchunks) ? (ch + 1u) : 0u;
                u32 nb0 = nch << CH_SH;
                mk_stage_w<BN, SW_W, THREADS, CH_NB>(sm.sw[st ^ 1u], sm.w_ph[st ^ 1u], w,
                                                     ns * out_cols + n0, (ns + 1u) * out_cols,
                                                     row_bytes, w_total, nb0,
                                                     min(CH_NB, nblk - nb0), tid);
            }
#if MK_BLACKWELL
            if (!cached_x) {
                mk_quant_tile<BM, SX_W, SXS_W, THREADS>(sm.sx, sm.sxs, x, m, r0, k, b0, 0u, nb,
                                                        x_bf16, tid);
            }
#else
            mk_quant_tile<BM, 36u, 2u, THREADS>(sm.sx, sm.sxs, x, m, r0, k, b0, 0u, nb, x_bf16,
                                                tid);
#endif
            if (has_next) matmul::cp_wait1();
            else matmul::cp_wait0();
            prim::block_sync();
#if MK_BLACKWELL
            mk_mma_mx8<BM, BN, SX_W, SXS_W, SW_W, CH_NB, WM, WN>(sm.sx, sm.sxs, sm.sw[st],
                                                                 sm.w_ph[st], cached_x ? b0 : 0u,
                                                                 nb, m_base, n_base, g, t, acc);
#else
            mk_mma_f16<BM, BN, WM, WN>(sm.sx, sm.sxs, sm.sw[st], sm.w_ph[st], nb, m_base, n_base,
                                       g, t, acc);
#endif
            st ^= 1u;
            if (has_next) prim::block_sync();
        }
        if constexpr (HC_MIX) {
            mk_tc_mix<WM, WN>(mix, acc, hn, m, out_cols, total_w_rows, r0, n0, s * out_cols,
                              m_base, n_base, g, t, flags);
        } else {
            mk_tc_store<WM, WN>(acc, out, m, out_cols, r0, n0, m_base, n_base, g, t, 1.0f, y_bf16);
        }
    }

    if constexpr (HC_MIX) {
        mk_tc_store<WM, WN>(mix, out, m, out_cols, r0, n0, m_base, n_base, g, t,
                            1.0f / float(streams), y_bf16);
    }
}


#if MK_BLACKWELL

template <u32 BM>
union alignas(16) MkN16Smem {
    struct {
        u32 sx[BM][64];
        u32 sxs[BM][2];
        u32 sw[4][8][76];
        u8 w_ph[4][8];
    } k;
    float out[BM][68];
};

template <u32 BM>
TESSERA_FN void mk_quant_k256(u32 (&sx)[BM][64], u32 (&sxs)[BM][2], const u8* x, u32 m, u32 r0,
                              u32 k, u32 b0, u32 nb, bool x_bf16, u32 tid) {
    u32 r_base = tid >> 4u, bk = (tid >> 1u) & 7u, sub = tid & 1u;
    bool k_ok = bk < nb;
    u32 col = ((b0 + bk) << 5u) + (sub << 4u);
#pragma unroll
    for (u32 it = 0u; it < (BM >> 3u); it++) {
        u32 r = (it << 3u) + r_base;
        bool ok = (r0 + r < m) && k_ok;
        u64 off = u64(r0 + r) * u64(k) + u64(col);
        uint4 q;
        u32 sc;
        if (x_bf16) {
            uint4 h0, h1;
            mk_ld_bf16_16(x, off, ok, h0, h1);
            sc = mk_pack_bf16_16(h0, h1, ok, q);
        } else {
            sc = mk_quant_f32_16(x, off, ok, q);
        }
        *reinterpret_cast<uint4*>(&sx[r][(((bk << 1u) | sub) ^ (r & 7u)) << 2u]) = q;
        u32 s1 = __shfl_xor_sync(0xffffffffu, sc, 2);
        u32 pair = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u);
        u32 pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
        if ((tid & 7u) == 0u) sxs[r][bk >> 2u] = pair | (pair_hi << 16u);
    }
}

TESSERA_FN void mk_ld_w8_k256(const u8* w, u32 row0, u32 n0_half, u32 out_cols, u64 row_bytes,
                              u64 w_total, u32 b0, u32 nb, u32 lane, u64 pol, uint4 (&buf)[5],
                              u8& ph_out) {
    u32 bytes = nb * 33u, rg = lane >> 4u, c = lane & 15u;
    u64 b_off = u64(b0) * 33ull;
    auto ld_one = [&](u32 r, u32 ci) -> uint4 {
        u32 gc = n0_half + r;
        if (gc >= out_cols) return make_uint4(0u, 0u, 0u, 0u);
        u64 base = u64(row0 + gc) * row_bytes + b_off;
        u32 ph = u32(base & 15ull);
        if (ci >= ((ph + bytes + 15u) >> 4u)) return make_uint4(0u, 0u, 0u, 0u);
        return mk_ld_evict4_safe(w, (base & ~15ull) + (u64(ci) << 4u), w_total, pol);
    };
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) buf[p] = ld_one((p << 1u) | rg, c);
    if (lane < 16u) buf[4] = ld_one(lane >> 1u, 16u + (lane & 1u));
    if (lane < 8u) {
        u32 gc = n0_half + lane;
        ph_out = (gc < out_cols) ? u8((u64(row0 + gc) * row_bytes + b_off) & 15ull) : 0u;
    }
}

TESSERA_FN void mk_st_w8_k256(u32 (&sw)[8][76], u8 (&w_ph)[8], const uint4 (&buf)[5], u8 ph_val,
                              u32 lane) {
    u32 rg = lane >> 4u, c = lane & 15u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) *reinterpret_cast<uint4*>(&sw[(p << 1u) | rg][c << 2u]) = buf[p];
    if (lane < 16u) *reinterpret_cast<uint4*>(&sw[lane >> 1u][(16u + (lane & 1u)) << 2u]) = buf[4];
    if (lane < 8u) w_ph[lane] = ph_val;
}

template <u32 BM, u32 WM, u32 NI>
TESSERA_FN void mk_mma_mx8_k256_half(const u32 (&sx)[BM][64], const u32 (&sxs)[BM][2],
                                     const u32 (&sw)[8][76], const u8 (&w_ph)[8], u32 nb, u32 lane,
                                     float (&acc)[WM][2][4]) {
    u32 g = lane >> 2u, t = lane & 3u, la_row = lane & 15u, la_half = lane >> 4u;
    u32 ph = u32(w_ph[g]), sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 bk = 0u; bk < 8u; bk++) {
        if (bk >= nb) break;
        u32 bo = ph + bk * 33u, sb = u32(reinterpret_cast<const u8*>(sw[g])[bo]);
        u32 q = bo + 1u, w = (q >> 2u) + t, sh = (q & 3u) << 3u;
        u32 b[2] = {
            sh ? __funnelshift_r(sw[g][w], sw[g][w + 1u], sh) : sw[g][w],
            sh ? __funnelshift_r(sw[g][w + 4u], sw[g][w + 5u], sh) : sw[g][w + 4u],
        };
        u32 a_buf[2][4], k_col = (bk << 1u) | la_half;
        lu_ldm4(a_buf[0], &sx[la_row][(k_col ^ (la_row & 7u)) << 2u]);
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            if (mi + 1u < WM) {
                u32 mr_n = ((mi + 1u) << 4u) + la_row;
                lu_ldm4(a_buf[(mi + 1u) & 1u], &sx[mr_n][(k_col ^ (mr_n & 7u)) << 2u]);
            }
            u32 sp = sxs[(mi << 4u) + sa_off][bk >> 2u];
            mma::mma_mx8(acc[mi][NI], a_buf[mi & 1u], b, (sp >> ((bk & 3u) << 3u)) & 0xFFu, sb);
        }
    }
}

#else

TESSERA_FN void mk_stage_fast_n16(u32 (&sw)[64][24], u8 (&w_ph)[64], const u8* w, u32 n0,
                                  u32 out_cols, u64 row_bytes, u64 w_total, u32 b0, u32 nb,
                                  u32 tid) {
    u32 bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull;
    auto load_vec = [&](u32 r, u32 c) {
        u32 gc = n0 + (r & 15u), gr = (r >> 4u) * out_cols + gc;
        mk_cp_w_vec(sw[r], w_ph[r], w, gr, gc < out_cols, row_bytes, b_off, w_total, bytes, c);
    };
    u32 r2 = tid >> 1u, c2 = tid & 1u;
    load_vec(r2, c2);
    if (nb == 2u || c2 == 0u) load_vec(r2, c2 + 2u);
    if (nb == 2u) load_vec(r2, c2 + 4u);
    matmul::cp_commit();
}

#endif

// 4-warp narrow-N (16-col) HyperConn-4 Tensor-Core tile for M <= 64.
template <u32 BM>
TESSERA_FN void mk_tc_fast_n16(const u8* __restrict__ x, const u8* __restrict__ w,
                               const u8* __restrict__ hn, u8* __restrict__ out, u32 m,
                               u32 out_cols, u32 k, u32 flags) {
    constexpr u32 WM = BM >> 4u;
    u32 n0, r0;
    if (!mk_tile_at<BM, 16u>(m, out_cols, n0, r0)) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 n_base = warp << 4u, nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(4u * out_cols) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u, hn_bf16 = (flags & MK_HN_BF16) != 0u,
         y_bf16 = (flags & MK_Y_BF16) != 0u;
    float acc[WM][2][4];
    mk_acc_zero<WM>(acc);

#if MK_BLACKWELL
    __shared__ MkN16Smem<BM> sm;
    u32 nchunks = (nblk + 7u) >> 3u, row0 = warp * out_cols;
    u64 pol = lu_evict_pol();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 3u, nb = min(8u, nblk - b0);
        uint4 cur[5], nxt[5];
        u8 cur_ph = 0u, nxt_ph = 0u;
        if (ch == 0u && (flags & MK_EARLY) == 0u) TESSERA_PDL();
        mk_ld_w8_k256(w, row0, n0, out_cols, row_bytes, w_total, b0, nb, lane, pol, cur, cur_ph);
        if (ch == 0u && (flags & MK_EARLY) != 0u) TESSERA_PDL();
        mk_quant_k256<BM>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, nb, x_bf16, tid);
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], cur, cur_ph, lane);
        prim::block_sync();
        mk_ld_w8_k256(w, row0, n0 + 8u, out_cols, row_bytes, w_total, b0, nb, lane, pol, nxt,
                      nxt_ph);
        mk_mma_mx8_k256_half<BM, WM, 0u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        __syncwarp();
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], nxt, nxt_ph, lane);
        __syncwarp();
        mk_mma_mx8_k256_half<BM, WM, 1u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        if (ch + 1u < nchunks) prim::block_sync();
    }
#else
    __shared__ MkFastSmem<BM, 64u, 24u, BM> sm;
    u32 nchunks = (nblk + 1u) >> 1u, st = 0u;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
    mk_stage_fast_n16(sm.k.sw[0], sm.k.w_ph[0], w, n0, out_cols, row_bytes, w_total, 0u,
                      min(2u, nblk), tid);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 1u, nb = min(2u, nblk - b0);
        bool has_next = (ch + 1u) < nchunks;
        if (has_next) {
            mk_stage_fast_n16(sm.k.sw[st ^ 1u], sm.k.w_ph[st ^ 1u], w, n0, out_cols, row_bytes,
                              w_total, b0 + 2u, min(2u, nblk - (b0 + 2u)), tid);
        }
        mk_quant_tile<BM, 34u, 2u, 128u>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, 0u, nb, x_bf16, tid);
        if (has_next) matmul::cp_wait1();
        else matmul::cp_wait0();
        prim::block_sync();
        mk_mma_f16_fast<BM, WM, 64u, 24u>(sm.k.sx, sm.k.sxs, sm.k.sw[st], sm.k.w_ph[st], nb,
                                          n_base, g, t, acc);
        st ^= 1u;
        if (has_next) prim::block_sync();
    }
#endif

    prim::block_sync();
    mk_scatter_acc<WM, WM>(sm.out, acc, 0u, n_base, g, t);
    prim::block_sync();

    if constexpr (BM == 64u) {
        u32 sr = tid >> 1u, sc = (tid & 1u) << 3u;
        mk_hc4_reduce8<4u>(sm.out, sr, sc, r0 + sr, n0 + sc,
                           m, out_cols, hn, hn_bf16, flags, out, y_bf16);
    } else {
        u32 sr = tid >> 2u, sc = (tid & 3u) << 2u, col = n0 + sc, row = r0 + sr;
        if (sr < BM && row < m && col < out_cols) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u64 hn_row = u64(row) * 4ull * u64(out_cols) + u64(col);
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                float4 lg = *reinterpret_cast<const float4*>(&sm.out[sr][(h << 4u) + sc]);
                float4 hv = mk_ld_cs4(hn, hn_row + u64(h) * u64(out_cols), hn_bf16);
                mk_hc4_add4(s0, lg, hv, flags);
            }
            mk_st_cs4(out, u64(row) * u64(out_cols) + u64(col), y_bf16, mk_scale4(s0, 0.25f));
        }
    }
}

}  // namespace

#define MK_STR_PAIR(TAG, BM, HC_MINB, MM_MINB)                                                    \
    extern "C" __global__ __launch_bounds__(MK_STR_THREADS, HC_MINB) void mk_hc_##TAG(            \
        const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { \
        mk_stream<true, BM>(x, w, hn, out, m, h, k, hc, flags);                                   \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(MK_STR_THREADS, MM_MINB) void mk_mm_##TAG(            \
        const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {                      \
        mk_stream<false, BM>(x, w, nullptr, out, m, n, k, 1u, flags);                             \
    }

MK_STR_PAIR(m1, 1u, MK_STR_MIN, MK_STR_MIN)
MK_STR_PAIR(m4, 4u, MK_M4_MIN, MK_MM_M4_MIN)
MK_STR_PAIR(m8, 8u, MK_M8_MIN, MK_M8_MIN)
#undef MK_STR_PAIR

#define MK_SHORT_THREADS 64
#define MK_SHORT_MIN ((MK_STR_MIN) * 2 > 16 ? 16 : (MK_STR_MIN) * 2)
extern "C" __global__ __launch_bounds__(MK_SHORT_THREADS, MK_SHORT_MIN) void mk_mm_s1(const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) { mk_mm_short<1u>(x, w, out, m, n, k, flags); }
extern "C" __global__ __launch_bounds__(MK_SHORT_THREADS, MK_SHORT_MIN) void mk_mm_s4(const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) { mk_mm_short<4u>(x, w, out, m, n, k, flags); }
extern "C" __global__ __launch_bounds__(MK_M16_THREADS, MK_M16_MIN) void mk_hc_m16(const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { mk_tc<true, 16u, 16u, 1u, 1u, 2u, MK_M16_THREADS, true>(x, w, hn, out, m, h, k, hc, flags); }
extern "C" __global__ __launch_bounds__(MK_M16_THREADS, MK_M16_MIN) void mk_mm_m16(const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) { mk_tc<false, 16u, 16u, 1u, 1u, 2u, MK_M16_THREADS, false>(x, w, nullptr, out, m, n, k, 1u, flags); }
extern "C" __global__ __launch_bounds__(MK_TC_THREADS, MK_TC_MIN) void mk_hc_tc(const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { mk_tc<true, 64u, 64u, 2u, 4u, 2u, MK_TC_THREADS, true>(x, w, hn, out, m, h, k, hc, flags); }
#define MK_HC4_N16(NAME, BM, BLK) extern "C" __global__ __launch_bounds__(MK_TC_THREADS, BLK) void NAME(const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { (void)hc; mk_tc_fast_n16<BM>(x, w, hn, out, m, h, k, flags); }
MK_HC4_N16(mk_hc4_m16_tc, 16u, MK_N16_M16_BLK)
MK_HC4_N16(mk_hc4_m32_tc, 32u, MK_N16_M32_BLK)
MK_HC4_N16(mk_hc4_m64_tc, 64u, MK_N16_M64_BLK)
#undef MK_HC4_N16

#define MK_HC4_FAST(NAME, BM, A16, BLK)                                                            \
    extern "C" __global__ __launch_bounds__(MK_MM_THREADS, BLK) void NAME(                         \
        const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { \
        (void)hc;                                                                                  \
        mk_tc_fast<true, BM, A16>(x, w, hn, out, m, h, k, flags);                                  \
    }
#define MK_MM_FAST(NAME, BM, BLK)                                                                  \
    extern "C" __global__ __launch_bounds__(MK_MM_THREADS, BLK) void NAME(                         \
        const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {                       \
        mk_tc_fast<false, BM>(x, w, nullptr, out, m, n, k, flags);                                 \
    }

MK_HC4_FAST(mk_hc4_tc, 64u, false, MK_TC_MIN)
MK_HC4_FAST(mk_hc4_bf16_tc, 32u, true, MK_TC_MIN)
MK_HC4_FAST(mk_hc4_128_tc, 128u, false, MK_128_MIN)
MK_MM_FAST(mk_mm_tc, 64u, MK_TC_MIN)
MK_MM_FAST(mk_mm128_tc, 128u, MK_128_MIN)
#undef MK_HC4_FAST
#undef MK_MM_FAST

#endif
