// Blackwell 128x128x64 MXFP8 Tensor-Core helpers for stacked matmul.

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u16 BA, u16 BB>
static __device__ __forceinline__ void smx8_mma_mx8(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u, ba = BA, bb = BB;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(ba), "h"(z), "r"(sb), "h"(bb), "h"(z));
}
static __device__ __forceinline__ u32 smx8_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
static __device__ __forceinline__ u32 smx8_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv,
                            __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv,
                            __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}
static __device__ __forceinline__ void smx8_st_cs4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi));
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}
static __device__ __forceinline__ void smx8_cvt_bf16(uint4 h0, uint4 h1, bool ok, uint4& q, u32& e) {
    u32 m0 = smx8_bmax_nan(smx8_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                           smx8_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = smx8_bmax_nan(smx8_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                           smx8_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = smx8_bmax_nan(m0, m1), uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(smx8_bf4_e4m3(h0.x, h0.y, inv), smx8_bf4_e4m3(h0.z, h0.w, inv),
                       smx8_bf4_e4m3(h1.x, h1.y, inv), smx8_bf4_e4m3(h1.z, h1.w, inv));
    }
}
static __device__ __forceinline__ void smx8_quant_x128(
    u32 (*sx_st)[16], u32* sxs_st, const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 s) {
    u32 tid = threadIdx.x, r_base = tid >> 2u, sub4 = tid & 3u;
    const mma::x_t* p0 = xb + u64(r_base) * x_rs + (u64(s) << 6u) + (sub4 << 4u);
    auto st = [&](u32 rl, uint4 q, u32 e) {
        *reinterpret_cast<uint4*>(&sx_st[rl][smx8_swiz16(rl, sub4)]) = q;
        u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        if (sub4 == 0u) sxs_st[rl] = (e & 0xFFu) | ((e_hi & 0xFFu) << 8u);
    };
#if defined(X_BF16)
    bool ok0 = (r0 + r_base) < rows, ok1 = (r0 + r_base + 64u) < rows;
    bool evict_x = (blockIdx.x + 1u) == gridDim.x;
    uint4 h00 = make_uint4(0u, 0u, 0u, 0u), h01 = h00, h10 = h00, h11 = h00, q;
    if (ok0) {
        const u16* bp0 = reinterpret_cast<const u16*>(p0);
        h00 = evict_x ? smx8_ld_cs4(bp0) : *reinterpret_cast<const uint4*>(bp0);
        h01 = evict_x ? smx8_ld_cs4(bp0 + 8u) : *reinterpret_cast<const uint4*>(bp0 + 8u);
    }
    if (ok1) {
        const u16* bp1 = reinterpret_cast<const u16*>(p0 + (u64(x_rs) << 6u));
        h10 = evict_x ? smx8_ld_cs4(bp1) : *reinterpret_cast<const uint4*>(bp1);
        h11 = evict_x ? smx8_ld_cs4(bp1 + 8u) : *reinterpret_cast<const uint4*>(bp1 + 8u);
    }
    u32 e;
    smx8_cvt_bf16(h00, h01, ok0, q, e);
    st(r_base, q, e);
    smx8_cvt_bf16(h10, h11, ok1, q, e);
    st(r_base + 64u, q, e);
#else
#pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
        bool ok = (r0 + r_base + (p << 6u)) < rows;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
        if (ok) {
            const float* fp = reinterpret_cast<const float*>(p0 + (p ? (u64(x_rs) << 6u) : 0ull));
            v0 = *reinterpret_cast<const float4*>(fp);
            v1 = *reinterpret_cast<const float4*>(fp + 4u);
            v2 = *reinterpret_cast<const float4*>(fp + 8u);
            v3 = *reinterpret_cast<const float4*>(fp + 12u);
        }
        u32 uam = max(max(smx8_f4_umax(v0), smx8_f4_umax(v1)),
                      max(smx8_f4_umax(v2), smx8_f4_umax(v3)));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 e = 127u;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            float inv = 1.0f;
            e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q = make_uint4(smx8_f4_e4m3(v0, inv), smx8_f4_e4m3(v1, inv),
                           smx8_f4_e4m3(v2, inv), smx8_f4_e4m3(v3, inv));
        }
        st(r_base + (p << 6u), q, e);
    }
#endif
}
#if defined(DS41_SMX8_X_MX8)
template <bool LOAD_SXS>
static __device__ __forceinline__ void smx8_cp_x128(
    u32 (*sx_st)[16], u32* sxs_st, const u8* xb, const u8* xsb, u32 x_row_b,
    u32 r0, u32 rows, u32 tid, u32 s) {
    u32 rl = tid >> 2u, sub4 = tid & 3u, sw = smx8_swiz16(rl, sub4);
    u64 col = (u64(s) << 6u) + (u64(sub4) << 4u);
    bool ok0 = (r0 + rl) < rows, ok1 = (r0 + rl + 64u) < rows;
    u32 a0 = static_cast<u32>(__cvta_generic_to_shared(&sx_st[rl][sw]));
    u32 a1 = static_cast<u32>(__cvta_generic_to_shared(&sx_st[rl + 64u][sw]));
    const u8* p0 = ok0 ? (xb + u64(rl) * x_row_b + col) : xb;
    const u8* p1 = ok1 ? (xb + u64(rl + 64u) * x_row_b + col) : xb;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a0), "l"(p0), "r"(ok0 ? 16u : 0u));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a1), "l"(p1), "r"(ok1 ? 16u : 0u));
    if constexpr (LOAD_SXS) {
        if (tid < 128u) {
            bool oks = (r0 + tid) < rows;
            u32 as = static_cast<u32>(__cvta_generic_to_shared(&sxs_st[tid]));
            const u8* ps = oks ? (xsb + u64(tid) * x_row_b + (u64(s) << 1u)) : xsb;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                         :: "r"(as), "l"(ps), "r"(oks ? 4u : 0u));
        }
    }
}
#endif
#if defined(DS41_SMX8_PLANAR)
struct Smx8XHalf { uint4 h0, h1; bool ok; };
template <u32 HALF>
static __device__ __forceinline__ Smx8XHalf smx8_ld_x128_half(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 s) {
    u32 tid = threadIdx.x, rl = (tid >> 2u) + (HALF << 6u), sub4 = tid & 3u;
    bool ok = (r0 + rl) < rows;
    Smx8XHalf r = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), ok};
#if defined(X_BF16)
    if (ok) {
        bool ev = (blockIdx.x + 1u) == gridDim.x;
        const u16* bp = reinterpret_cast<const u16*>(
            xb + u64(rl) * x_rs + (u64(s) << 6u) + (sub4 << 4u));
        r.h0 = ev ? smx8_ld_cs4(bp) : *reinterpret_cast<const uint4*>(bp);
        r.h1 = ev ? smx8_ld_cs4(bp + 8u) : *reinterpret_cast<const uint4*>(bp + 8u);
    }
#else
    (void)xb; (void)x_rs; (void)s;
#endif
    return r;
}
template <u32 HALF>
static __device__ __forceinline__ void smx8_st_x128_half(
    u32 (*sx_st)[16], u32* sxs_st, const Smx8XHalf& xh) {
    u32 tid = threadIdx.x, rl = (tid >> 2u) + (HALF << 6u), sub4 = tid & 3u;
    uint4 q;
    u32 e;
    smx8_cvt_bf16(xh.h0, xh.h1, xh.ok, q, e);
    *reinterpret_cast<uint4*>(&sx_st[rl][smx8_swiz16(rl, sub4)]) = q;
    u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
    if (sub4 == 0u) sxs_st[rl] = (e & 0xFFu) | ((e_hi & 0xFFu) << 8u);
}
static __device__ __forceinline__ const u32* smx8_sws_at(const u32 (*sws)[512], u32 pair, u32 step) {
    bool k512 = (step & 511u) == 0u;
    return &sws[(pair >> (k512 ? 2u : 1u)) & 1u][pair & (k512 ? 3u : 1u)];
}
template <bool LOAD_SWS>
static __device__ __forceinline__ void smx8_cp_w128p(
    u32 (*sw_st)[16], u32 (*sws_st)[512], const u8* wb, const u8* wsb, u32 step, u32 tid, u32 s) {
    u32 wr = tid >> 2u, wc = tid & 3u, sw = smx8_swiz16(wr, wc);
    u64 col = (u64(s) << 6u) + (u64(wc) << 4u);
    const u8* p0 = wb + u64(wr) * step + col;
    u32 a0 = static_cast<u32>(__cvta_generic_to_shared(&sw_st[wr][sw]));
    u32 a1 = static_cast<u32>(__cvta_generic_to_shared(&sw_st[wr + 64u][sw]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a0), "l"(p0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a1), "l"(p0 + (u64(step) << 6u)));
    if constexpr (LOAD_SWS) {
        u32 pair = s >> 1u;
        bool k512 = (step & 511u) == 0u;
        u32 gm = k512 ? 3u : 1u;
        if ((pair & gm) == 0u && tid < 128u) {
            u32 sb = (pair >> (k512 ? 2u : 1u)) & 1u;
            const u8* wp = wsb + u64(tid) * u64(step >> 5u) + (u64(pair) << 2u);
            if (k512) {
                u32 da = static_cast<u32>(__cvta_generic_to_shared(&sws_st[sb][tid << 2u]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(wp));
            } else {
                matmul::cp8(&sws_st[sb][tid << 2u], wp, true);
            }
        }
    }
    matmul::cp_commit();
}
template <u32 C_BASE, u16 BA, u16 BB>
static __device__ __forceinline__ void smx8_run_k32p(
    const u32 (*sw_st)[16], const u32 (*sx_st)[16], const u32* sxs_st, const u32* sws_st,
    float acc[2][8][4]) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 m_base = (warp >> 2u) << 6u, n_base = (warp & 3u) << 5u;
    u32 la_row = lane & 15u, la_half = (lane >> 4u) & 1u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 sw_base = static_cast<u32>(
        __cvta_generic_to_shared(&sw_st[n_base + la_row][smx8_swiz16(la_row, C_BASE | la_half)]));
    u32 sa_r0 = n_base + g + ((t & 1u) << 3u);
    u32 fa[2][4], sa[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 addr = sw_base + (ni << 10u);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ni][0]), "=r"(fa[ni][1]), "=r"(fa[ni][2]), "=r"(fa[ni][3])
                     : "r"(addr));
        sa[ni] = sws_st[(sa_r0 + (ni << 4u)) << 2u];
    }
    u32 sx_base = static_cast<u32>(
        __cvta_generic_to_shared(&sx_st[m_base + lb_row][smx8_swiz16(lb_row, C_BASE | lb_half)]));
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        if (q == 2u) asm volatile("" ::: "memory");
        u32 addr = sx_base + (q << 10u);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fb[0]), "=r"(fb[1]), "=r"(fb[2]), "=r"(fb[3])
                     : "r"(addr));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs_st[m_base + (q << 4u) + g];
        u32 sb1 = sxs_st[m_base + (q << 4u) + 8u + g];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            smx8_mma_mx8<BA, BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            smx8_mma_mx8<BA, BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
        }
    }
}
#else
template <bool LAST>
static __device__ __forceinline__ void smx8_cp_w128_one(
    u32 (*sw_st)[20], const u8* wb, u32 step, u32 wr, u32 wc, u64 s_off) {
    const u8* bp = wb + u64(wr) * step + s_off;
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    const u8* src = (bp - rem) + (wc << 4u);
    u32* dst = &sw_st[wr][wc << 2u];
    if constexpr (LAST) {
        if (wc == 4u && rem < 14u) {
            u32 nb = rem + 2u;
            u8* db = reinterpret_cast<u8*>(dst);
            for (u32 i = 0u; i < nb; i++) db[i] = __ldg(src + i);
            return;
        }
    }
    matmul::cp16(dst, src, true);
}
static __device__ __forceinline__ u32 smx8_pack_wrc128(u32 tid) {
    u32 wr0 = tid / 5u, wc0 = tid - wr0 * 5u;
    u32 i1 = tid + 256u, wr1 = i1 / 5u, wc1 = i1 - wr1 * 5u;
    u32 i2 = tid + 512u;
    u32 wr2 = (tid < 128u) ? (i2 / 5u) : 0u;
    u32 wc2 = (tid < 128u) ? (i2 - wr2 * 5u) : 0u;
    return wr0 | (wc0 << 7u) | (wr1 << 10u) | (wc1 << 17u) | (wr2 << 20u) | (wc2 << 27u);
}
template <bool LAST>
static __device__ __forceinline__ void smx8_cp_w128(
    u32 (*sw_st)[20], const u8* wb, u32 step, u32 tid, u32 wrc, u32 s) {
    u64 s_off = u64(s) * 66ull;
    smx8_cp_w128_one<LAST>(sw_st, wb, step, wrc & 127u, (wrc >> 7u) & 7u, s_off);
    smx8_cp_w128_one<LAST>(sw_st, wb, step, (wrc >> 10u) & 127u, (wrc >> 17u) & 7u, s_off);
    if (tid < 128u) {
        smx8_cp_w128_one<LAST>(sw_st, wb, step, (wrc >> 20u) & 127u, (wrc >> 27u) & 7u, s_off);
    }
    matmul::cp_commit();
}
template <u32 SH>
static __device__ __forceinline__ void smx8_load_fa(
    const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0];
        fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
template <u32 SH, u32 C_BASE, u16 BB>
static __device__ __forceinline__ void smx8_run_k32(
    const u32 (*sw_st)[20], const u32 (*sx_st)[16], const u32* sxs_st,
    u32 w_base, u32 bo, u32 n_base, u32 m_base, u32 g, u32 t, u32 lb_row, u32 lb_half,
    float acc[2][8][4]) {
    u32 fa[2][4], sa[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 nr0 = n_base + (ni << 4u) + g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa[ni] = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
        smx8_load_fa<SH>(sw0, sw1, w_base, t, fa[ni]);
    }
    u32 sx_base = static_cast<u32>(
        __cvta_generic_to_shared(&sx_st[m_base + lb_row][smx8_swiz16(lb_row, C_BASE | lb_half)]));
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        if (q == 2u) asm volatile("" ::: "memory");
        u32 addr = sx_base + (q << 10u);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fb[0]), "=r"(fb[1]), "=r"(fb[2]), "=r"(fb[3])
                     : "r"(addr));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs_st[m_base + (q << 4u) + g];
        u32 sb1 = sxs_st[m_base + (q << 4u) + 8u + g];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            smx8_mma_mx8<0u, BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            smx8_mma_mx8<0u, BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
        }
    }
}
template <u32 PAR, u16 BB0 = 0u>
static __device__ __forceinline__ void smx8_mma_k64(
    const u32 (*sw_st)[20], const u32 (*sx_st)[16], const u32* sxs_st,
    u32 s, u32 w_rem, u32 step, float acc[2][8][4]) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 m_base = (warp >> 2u) << 6u, n_base = (warp & 3u) << 5u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 odd_g = (w_rem + ((g & 1u) ? (step & 15u) : 0u)) & 15u;
    u32 rem = (((s & 7u) << 1u) + odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u;
    constexpr u32 SH1 = (PAR == 0u) ? 16u : 0u;
    constexpr u32 W1_ADD = (PAR == 0u) ? 8u : 9u;
    smx8_run_k32<SH0, 0u, BB0>(sw_st, sx_st, sxs_st, w0, rem, n_base, m_base, g, t, lb_row, lb_half, acc);
    smx8_run_k32<SH1, 2u, BB0 + 1u>(sw_st, sx_st, sxs_st, w0 + W1_ADD, rem + 33u, n_base, m_base, g, t, lb_row, lb_half, acc);
}
#endif
struct Smx128Epi {
    const mma::x_t* xb;
#if defined(DS41_SMX8_X_MX8)
    const u8* xsb;
#endif
    const u8* wb;
#if defined(DS41_SMX8_PLANAR)
    const u8* wsb;
#endif
    mma::y_t* ob;
    u32 rows, n0, r0, s_end, w_rem, step, x_rs, o_rs, o_bs;
};

#endif
