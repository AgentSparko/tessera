#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "prefill_util.cuh"
#if defined(TESSERA_CUDA)
using namespace tessera;
#define CMX_PREP_THREADS 256
#ifndef CMX_PREP_MIN_BLK
#define CMX_PREP_MIN_BLK 4
#endif
#define CMX_256_THREADS 512
#define CMX_256_MIN_BLK 1
#define CMX_128_THREADS 256
#ifndef CMX_128_MIN_BLK
#define CMX_128_MIN_BLK 2
#endif
#ifndef CMX_EVICT
#define CMX_EVICT 1
#endif
#ifndef CMX_K32
#define CMX_K32 0
#endif
#ifndef CMX_K64
#define CMX_K64 0
#endif
#ifndef CMX_FLAT_ROW
#define CMX_FLAT_ROW 0
#endif
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define CMX_BLACKWELL 1
#else
#define CMX_BLACKWELL 0
#endif
#if CMX_BLACKWELL
#if CMX_K32 && !CMX_K64
constexpr u32 CMX_SW_W = 28u;
#elif defined(CMX_PLANAR)
constexpr u32 CMX_SW_W = 16u;
#else
constexpr u32 CMX_SW_W = 20u;
#endif
TESSERA_FN u32 cmx_kp(u32 k) { return CMX_K32 ? ((k + 127u) & ~127u) : k; }
TESSERA_FN u32 cmx_smem(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
TESSERA_FN void cmx_mbar_init(u64* bar, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(n)); }
TESSERA_FN void cmx_fence_tma_init() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
TESSERA_FN void cmx_mbar_expect_tx(u64* bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(bytes)); }
TESSERA_FN void cmx_mbar_wait(u64* bar, u32 phase) { asm volatile("{.reg .pred p; CMX_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CMX_W;}\n" :: "r"(cmx_smem(bar)), "r"(phase)); }
TESSERA_FN void cmx_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(cmx_smem(smem)), "l"(gmem), "r"(bytes), "r"(cmx_smem(bar))); }
#if CMX_K32
template <u32 SH>
TESSERA_FN void cmx_load_fa(const u32* sw0, const u32* sw1, u32 w0, u32 w1, u32 sh, u32 t, u32 (&fa)[4]) {
    auto half = [&](const u32* sw, u32 w, u32& out0, u32& out2) {
        u32 v0 = sw[w], v4 = sw[w + 4u];
        u32 v1 = __shfl_down_sync(0xFFFFFFFFu, v0, 1u), v5 = __shfl_down_sync(0xFFFFFFFFu, v4, 1u);
        u32 v4_0 = __shfl_up_sync(0xFFFFFFFFu, v4, 3u);
        if (t == 3u) { v1 = v4_0; v5 = (sh != 0u) ? sw[w + 5u] : 0u; }
        out0 = __funnelshift_r(v0, v1, sh); out2 = __funnelshift_r(v4, v5, sh);
    };
    half(sw0, w0, fa[0], fa[2]); half(sw1, w1, fa[1], fa[3]);
}
#else
template <u32 SH>
TESSERA_FN void cmx_load_fa(const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
#endif
struct CmxIdx { u32 tid, wm, g, t, n_base, m_base, odd_g, lb_row, lb_half; };
template <bool N16>
TESSERA_FN CmxIdx cmx_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = N16 ? (warp >> 3u) : (warp >> 2u), wn = N16 ? (warp & 7u) : (warp & 3u);
    return {tid, wm, g, t, N16 ? (wn << 4u) : (wn << 5u), N16 ? (wm << 7u) : (wm << 6u),
            (((k >> 8u) & 1u) & (g & 1u)) << 3u, ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u};
}
TESSERA_FN void cmx_cp16_full(void* smem, const void* gmem) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(cmx_smem(smem)), "l"(gmem)); }
TESSERA_FN void cmx_ldm4_off(u32 (&r)[4], u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
#if defined(CMX_PLANAR)
template <u16 BA, u16 BB>
TESSERA_FN void cmx_mma_mx8_ba(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 ba = BA, bb = BB, z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3"
        ".f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(ba), "h"(z), "r"(sb), "h"(bb), "h"(z));
}
#endif
template <u32 NI, u32 QN, u32 SH, u32 C_BASE, u16 BB, u32 SXS_STRIDE = 1u, u16 BA = BB>
TESSERA_FN void cmx_run_k32(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs,
#if defined(CMX_PLANAR)
                            const u32* sws,
#endif
                            u32 w0, u32 b0,
#if CMX_K32
                            u32 w1, u32 b1, u32 sh,
#endif
                            const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
    u32 fa[NI][4], sa[NI];
#if defined(CMX_PLANAR)
    (void)w0; (void)b0;
    u32 la_row = idx.tid & 15u, la_half = (idx.tid >> 4u) & 1u;
    u32 sw_base = cmx_smem(&sw_st[idx.n_base + la_row][lu_swiz16(la_row, C_BASE | la_half)]);
    u32 sa_r0 = idx.n_base + idx.g + ((idx.t & 1u) << 3u);
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        cmx_ldm4_off(fa[ni], sw_base + (ni << 10u));
        sa[ni] = sws[(sa_r0 + (ni << 4u)) << 2u];
    }
#else
#if CMX_K32
    u32 bo = (idx.t & 1u) ? b1 : b0;
#else
    u32 bo = b0;
#endif
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 nr0 = idx.n_base + (ni << 4u) + idx.g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa[ni] = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[bo]);
#if CMX_K32
        cmx_load_fa<0u>(sw0, sw1, w0, w1, sh, idx.t, fa[ni]);
#else
        cmx_load_fa<SH>(sw0, sw1, w0, idx.t, fa[ni]);
#endif
    }
#endif
    u32 sx_base = cmx_smem(&sx_st[idx.m_base + idx.lb_row][lu_swiz16(idx.lb_row, C_BASE | idx.lb_half)]), fb[4];
#pragma unroll
    for (u32 q = 0u; q < QN; q++) {
        cmx_ldm4_off(fb, sx_base + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs[(idx.m_base + (q << 4u) + idx.g) * SXS_STRIDE];
        u32 sb1 = sxs[(idx.m_base + (q << 4u) + 8u + idx.g) * SXS_STRIDE];
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
#if defined(CMX_PLANAR)
            cmx_mma_mx8_ba<BA, BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            cmx_mma_mx8_ba<BA, BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
#else
            prefill_mma_mx8<BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            prefill_mma_mx8<BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
#endif
        }
    }
}
template <u32 NI, u32 QN, u32 PAR, u16 BB0, u16 BB1, u32 SXS_STRIDE = 1u, u16 BA0 = BB0, u16 BA1 = BB1>
TESSERA_FN void cmx_compute_k64(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs,
#if defined(CMX_PLANAR)
                                const u32* sws,
#endif
                                u32 s, u32 nblk, const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
#if CMX_K32
    u32 rem0 = (idx.g * nblk + (s << 1u)) & 15u, rem1 = CMX_K64 ? rem0 : ((rem0 + ((nblk & 1u) << 3u)) & 15u);
    u32 q0 = rem0 + 1u, q1 = rem1 + 1u;
    cmx_run_k32<NI, QN, 0u, 0u, BB0, SXS_STRIDE>(sw_st, sx_st, sxs, (q0 >> 2u) + idx.t, rem0, (q1 >> 2u) + idx.t, rem1, (q0 & 3u) << 3u, idx, acc);
    if (CMX_K64 || ((s << 1u) + 1u) < nblk) {
        u32 p0 = rem0 + 34u, p1 = rem1 + 34u;
        cmx_run_k32<NI, QN, 0u, 2u, BB1, SXS_STRIDE>(sw_st, sx_st, sxs, (p0 >> 2u) + idx.t, rem0 + 33u, (p1 >> 2u) + idx.t, rem1 + 33u, (p0 & 3u) << 3u, idx, acc);
    }
#elif defined(CMX_PLANAR)
    (void)s; (void)nblk;
    cmx_run_k32<NI, QN, 0u, 0u, BB0, SXS_STRIDE, BA0>(sw_st, sx_st, sxs, sws, 0u, 0u, idx, acc);
    cmx_run_k32<NI, QN, 0u, 2u, BB1, SXS_STRIDE, BA1>(sw_st, sx_st, sxs, sws, 0u, 0u, idx, acc);
#else
    (void)nblk;
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u, SH1 = (PAR == 0u) ? 16u : 0u, W1_ADD = (PAR == 0u) ? 8u : 9u;
    cmx_run_k32<NI, QN, SH0, 0u, BB0, SXS_STRIDE>(sw_st, sx_st, sxs, w0, rem, idx, acc);
    cmx_run_k32<NI, QN, SH1, 2u, BB1, SXS_STRIDE>(sw_st, sx_st, sxs, w0 + W1_ADD, rem + 33u, idx, acc);
#endif
}
struct CmxSrc {
    const u8* __restrict__ xq;
    const u8* __restrict__ w;
#if defined(CMX_PLANAR)
    const u8* __restrict__ w_sc;
#endif
    u32 m, n, k, r0, n0, row_bytes;
};
TESSERA_FN CmxSrc cmx_make_src(const float* __restrict__ xpre, const u8* __restrict__ w, u32 m, u32 n, u32 k, u32 r0, u32 n0) {
#if defined(CMX_PLANAR)
    const u8* w_sc = w ? (w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w))) : nullptr;
    return {reinterpret_cast<const u8*>(xpre), w, w_sc, m, n, k, r0, n0, (k >> 5u) * 33u};
#else
    return {reinterpret_cast<const u8*>(xpre), w, m, n, k, r0, n0, (k >> 5u) * 33u};
#endif
}
TESSERA_FN const u32* cmx_sc4_at(const u32 (*sc)[512], u32 pair, u32 k) {
    bool k512 = (k & 511u) == 0u;
    return &sc[(pair >> (k512 ? 2u : 1u)) & 1u][pair & (k512 ? 3u : 1u)];
}
// Packed 5-chunk/row weight copy geometry for 128-row W tiles.
struct CmxWCopy { u32 wrc, okm; };
#if !CMX_K32 || CMX_K64
template <u32 THREADS, bool FULL>
TESSERA_FN CmxWCopy cmx_make_wcopy(const CmxSrc& src, u32 tid) {
#if defined(CMX_PLANAR)
    (void)src; (void)tid;
    return {0u, 0u};
#else
    u32 wr0 = tid / 5u, wc0 = tid - wr0 * 5u, i1 = tid + THREADS, wr1 = i1 / 5u, wc1 = i1 - wr1 * 5u;
    u32 i2 = tid + 512u, wr2 = (THREADS == 256u) ? (i2 / 5u) : 0u, wc2 = (THREADS == 256u) ? (i2 - wr2 * 5u) : 0u;
    u32 wrc = wr0 | (wc0 << 7u) | (wr1 << 10u) | (wc1 << 17u) | (wr2 << 20u) | (wc2 << 27u);
    u32 okm = FULL ? 0x7u : (u32(src.n0 + wr0 < src.n) | (u32(src.n0 + wr1 < src.n) << 1u) | (u32(src.n0 + wr2 < src.n) << 2u));
    return {wrc, okm};
#endif
}
#endif
#if !defined(CMX_PLANAR)
template <bool FULL>
TESSERA_FN void cmx_cp_w1(u32 (*sw_st)[CMX_SW_W], const CmxSrc& src, u32 wr, u32 wc, u64 s_off, bool ok) {
    u32 row = (FULL || ok) ? (src.n0 + wr) : 0u;
    u64 a = (u64(row) * src.row_bytes + s_off) & ~15ull;
    if constexpr (FULL) cmx_cp16_full(&sw_st[wr][wc << 2u], src.w + a + (wc << 4u));
    else matmul::cp16(&sw_st[wr][wc << 2u], src.w + a + (wc << 4u), ok);
}
#endif
template <u32 THREADS, bool FULL, bool LOAD_SWS = false>
TESSERA_FN void cmx_copy_w(u32 (*sw_st)[CMX_SW_W],
#if defined(CMX_PLANAR)
                           u32 (*sws_st)[512],
#endif
                           const CmxSrc& src, const CmxWCopy& cp, u32 tid, u32 s
#if defined(CMX_PLANAR)
                           , u32 pair0 = 0u
#endif
) {
#if defined(CMX_PLANAR)
    (void)cp;
    u32 wr = tid >> 2u, wc = tid & 3u, sw = lu_swiz16(wr, wc);
    u64 s_col = (u64(s) << 6u) + (u64(wc) << 4u);
    auto cp_row = [&](u32 r_off) {
        bool ok = FULL || (src.n0 + r_off < src.n);
        u64 row = u64(ok ? (src.n0 + r_off) : 0u);
        const u8* p = src.w + 128ull + row * u64(src.k) + s_col;
        if constexpr (FULL) cmx_cp16_full(&sw_st[r_off][sw], p);
        else matmul::cp16(&sw_st[r_off][sw], p, ok);
    };
    cp_row(wr);
    if constexpr (THREADS == 256u) cp_row(wr + 64u);
    if constexpr (LOAD_SWS) {
        u32 pair = s >> 1u;
        bool k512 = (src.k & 511u) == 0u;
        u32 gm = k512 ? 3u : 1u;
        if (((pair & gm) == 0u || pair == pair0) && tid < 128u) {
            u32 sb = (pair >> (k512 ? 2u : 1u)) & 1u, row = src.n0 + tid;
            bool ok = FULL || (row < src.n);
            const u8* wp = src.w_sc + u64(ok ? row : 0u) * u64(src.k >> 5u) + (u64(pair & ~gm) << 2u);
            if (k512) {
                if constexpr (FULL) cmx_cp16_full(&sws_st[sb][tid << 2u], wp);
                else matmul::cp16(&sws_st[sb][tid << 2u], wp, ok);
            } else {
                matmul::cp8(&sws_st[sb][tid << 2u], wp, ok);
            }
        }
    }
    matmul::cp_commit();
#elif CMX_K32 && !CMX_K64
    u64 s_off = u64(s) * 66ull;
    (void)cp;
    u32 nblk = src.k >> 5u, wr = tid >> 2u, wc = tid & 3u;
    bool tail32 = ((s << 1u) + 1u) == nblk;
    if (!tail32 || wc < 3u) {
        cmx_cp_w1<FULL>(sw_st, src, wr, wc, s_off, FULL || (src.n0 + wr < src.n));
        if constexpr (THREADS == 256u) cmx_cp_w1<FULL>(sw_st, src, wr + 64u, wc, s_off, FULL || (src.n0 + wr + 64u < src.n));
    } else {
        *reinterpret_cast<uint4*>(&sw_st[wr][12]) = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (THREADS == 256u) *reinterpret_cast<uint4*>(&sw_st[wr + 64u][12]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (!tail32 && (THREADS == 256u || tid < 256u)) {
        u32 wr2 = tid >> 1u, wc2 = 4u + (tid & 1u);
        if ((wc2 == 4u) || (((wr2 * nblk + (s << 1u)) & 15u) == 15u)) cmx_cp_w1<FULL>(sw_st, src, wr2, wc2, s_off, FULL || (src.n0 + wr2 < src.n));
        else *reinterpret_cast<uint4*>(&sw_st[wr2][20]) = make_uint4(0u, 0u, 0u, 0u);
    }
    matmul::cp_commit();
#else
    u64 s_off = u64(s) * 66ull;
    cmx_cp_w1<FULL>(sw_st, src, cp.wrc & 127u, (cp.wrc >> 7u) & 7u, s_off, (cp.okm & 1u) != 0u);
    if constexpr (THREADS == 256u) {
        cmx_cp_w1<FULL>(sw_st, src, (cp.wrc >> 10u) & 127u, (cp.wrc >> 17u) & 7u, s_off, (cp.okm & 2u) != 0u);
        if (tid < 128u) cmx_cp_w1<FULL>(sw_st, src, (cp.wrc >> 20u) & 127u, (cp.wrc >> 27u) & 7u, s_off, (cp.okm & 4u) != 0u);
    } else if (tid < 128u) {
        cmx_cp_w1<FULL>(sw_st, src, (cp.wrc >> 10u) & 127u, (cp.wrc >> 17u) & 7u, s_off, (cp.okm & 2u) != 0u);
    }
    matmul::cp_commit();
#endif
}
// Shared tile storage and 1D TMA stage issuer.
template <u32 STAGES, u32 BM, u32 SXS_W = 1u>
union alignas(16) CmxSmem {
    struct {
        u32 sx[STAGES][BM][16];
        u32 sw[STAGES][128][CMX_SW_W];
        u32 sxs[2][BM * SXS_W];
#if defined(CMX_PLANAR)
        u32 sws[2][512];
#endif
        u64 bar[STAGES];
    } k;
    float out[BM >> 1u][132];
};
template <u32 BM, u32 THREADS, bool LOAD_SXS, bool FULL>
TESSERA_FN void cmx_issue(u32 (*sx_st)[16], u32 (*sw_st)[CMX_SW_W], u32* sxs_dst,
#if defined(CMX_PLANAR)
                          u32 (*sws_st)[512],
#endif
                          u64* bar, const CmxSrc& src, const CmxWCopy& cp, u32 tid, u32 by0, u32 s
#if defined(CMX_PLANAR)
                          , u32 pair0 = 0u
#endif
) {
    if (tid == 0u) {
        u32 k0 = src.k;
        if constexpr (BM == 256u) asm volatile("" : "+r"(k0));
        u32 kp = cmx_kp(k0), ns = kp >> 6u;
        bool has_hi = (BM == 256u) && ((src.r0 + 128u) < src.m);
        cmx_mbar_expect_tx(bar, (has_hi ? 16384u : 8192u) + (LOAD_SXS ? (has_hi ? 1024u : 512u) : 0u));
        cmx_tma_1d(&sx_st[0][0], src.xq + (u64(by0) * ns + s) * 8192ull, 8192u, bar);
        if constexpr (BM == 256u) { if (has_hi) cmx_tma_1d(&sx_st[128][0], src.xq + (u64(by0 + 1u) * ns + s) * 8192ull, 8192u, bar); }
        if constexpr (LOAD_SXS) {
            u32 np = kp >> 7u, pair = s >> 1u;
            const u32* xs = reinterpret_cast<const u32*>(src.xq + u64((src.m + 127u) & ~127u) * kp);
            cmx_tma_1d(sxs_dst, xs + (u64(by0) * np + pair) * 128ull, 512u, bar);
            if constexpr (BM == 256u) { if (has_hi) cmx_tma_1d(sxs_dst + 128u, xs + (u64(by0 + 1u) * np + pair) * 128ull, 512u, bar); }
        }
    }
#if defined(CMX_PLANAR)
    cmx_copy_w<THREADS, FULL, LOAD_SXS>(sw_st, sws_st, src, cp, tid, s, pair0);
#else
    cmx_copy_w<THREADS, FULL>(sw_st, src, cp, tid, s);
#endif
}
#if defined(CMX_PLANAR)
#define CMX_SWS_ARG(p) p,
#define CMX_PAIR0_ARG(p) , p
#else
#define CMX_SWS_ARG(p)
#define CMX_PAIR0_ARG(p)
#endif
template <u32 PAR, u16 BB0, u16 BB1, bool FULL>
TESSERA_FN void cmx_256_step(CmxSmem<3u, 256u>& sm, const CmxSrc& src, const CmxIdx& idx, const CmxWCopy& cp, u32 s, u32 pbuf, u32 active_s, bool has_nxt, u32& st, u32& ns, u32& ph_mask, float acc[1][16][4]) {
#if CMX_K32
    if (s + 1u < active_s) matmul::cp_wait1(); else matmul::cp_wait0();
    cmx_mbar_wait(&sm.k.bar[st], (ph_mask >> st) & 1u); ph_mask ^= (1u << st);
    prim::block_sync();
    if (s + 2u < active_s) cmx_issue<256u, 512u, PAR == 0u, FULL>(sm.k.sx[ns], sm.k.sw[ns], (PAR == 0u) ? sm.k.sxs[pbuf ^ 1u] : sm.k.sxs[0], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[ns], src, cp, idx.tid, src.r0 >> 7u, s + 2u);
    (void)has_nxt;
#else
    (void)active_s;
    matmul::cp_wait1();
    cmx_mbar_wait(&sm.k.bar[st], (ph_mask >> st) & 1u); ph_mask ^= (1u << st);
    prim::block_sync();
    if (has_nxt) cmx_issue<256u, 512u, PAR == 0u, FULL>(sm.k.sx[ns], sm.k.sw[ns], (PAR == 0u) ? sm.k.sxs[pbuf ^ 1u] : sm.k.sxs[0], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[ns], src, cp, idx.tid, src.r0 >> 7u, s + 2u);
    else matmul::cp_commit();
#endif
    cmx_compute_k64<1u, 8u, PAR, BB0, BB1>(sm.k.sw[st], sm.k.sx[st], sm.k.sxs[pbuf], CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, s >> 1u, src.k)) s, src.k >> 5u, idx, acc);
    st = (st == 2u) ? 0u : (st + 1u); ns = (ns == 2u) ? 0u : (ns + 1u);
}
template <bool FULL>
TESSERA_FN void cmx_256_loop(CmxSmem<3u, 256u>& sm, const CmxSrc& src, const CmxIdx& idx, u32 pairs, float acc[1][16][4]) {
#if CMX_K32
    CmxWCopy cp = {0u, 0u};
    u32 active_s = ((src.k >> 5u) + 1u) >> 1u;
#else
    CmxWCopy cp = cmx_make_wcopy<512u, FULL>(src, idx.tid);
    u32 active_s = pairs << 1u;
#endif
    if (idx.tid == 0u) { cmx_mbar_init(&sm.k.bar[0], 1u); cmx_mbar_init(&sm.k.bar[1], 1u); cmx_mbar_init(&sm.k.bar[2], 1u); cmx_fence_tma_init(); }
    if (src.r0 + 128u >= src.m) {
        for (u32 st = 0u; st < 3u; st++)
            for (u32 i = idx.tid; i < 2048u; i += 512u) sm.k.sx[st][128u + (i >> 4u)][i & 15u] = 0u;
        if (idx.tid < 128u) { sm.k.sxs[0][128u + idx.tid] = 0x7F7F7F7Fu; sm.k.sxs[1][128u + idx.tid] = 0x7F7F7F7Fu; }
    }
    prim::block_sync();
    cmx_issue<256u, 512u, true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[0], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[0], src, cp, idx.tid, src.r0 >> 7u, 0u);
    if (!CMX_K32 || active_s > 1u) cmx_issue<256u, 512u, false, FULL>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs[0], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[1], src, cp, idx.tid, src.r0 >> 7u, 1u);
    u32 st = 0u, ns = 2u, ph_mask = 0u;
#pragma unroll 1
    for (u32 pair = 0u; pair < pairs; pair++) {
        u32 s0 = pair << 1u;
        bool has_nxt = (pair + 1u) < pairs;
        cmx_256_step<0u, 0u, 1u, FULL>(sm, src, idx, cp, s0, pair & 1u, active_s, has_nxt, st, ns, ph_mask, acc);
        if (CMX_K32 && s0 + 1u >= active_s) break;
        cmx_256_step<1u, 2u, 3u, FULL>(sm, src, idx, cp, s0 + 1u, pair & 1u, active_s, has_nxt, st, ns, ph_mask, acc);
    }
    matmul::cp_wait0();
}
template <bool EPI>
TESSERA_FN void cmx_256_run(const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) {
    extern __shared__ uint4 raw_smem[];
    CmxSmem<3u, 256u>& sm = *reinterpret_cast<CmxSmem<3u, 256u>*>(raw_smem);
    u32 nb = (n + 127u) >> 7u, mb = (m + 255u) >> 8u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);
    CmxIdx idx = cmx_make_idx<true>(k);
    CmxSrc src = cmx_make_src(xpre, w, m, n, k, by << 8u, bx << 7u);
    float acc[1][16][4] = {};
    cmx_256_loop<false>(sm, src, idx, cmx_kp(k) >> 7u, acc);
    u32 bxe = blockIdx.x, bye = blockIdx.y, bx2, by2;
    asm volatile("" : "+r"(bxe), "+r"(bye));
    matmul::swizzle((n + 127u) >> 7u, (m + 255u) >> 8u, bxe, bye, bx2, by2);
    prefill_store_2pass<1u, 16u, 132u, 128u, 16u, EPI ? 2u : 0u, false>(sm.out, acc, other, bias_p, out, m, n, by2 << 8u, bx2 << 7u, 0u, idx.wm << 1u, idx.n_base, idx.g, idx.t, idx.tid >> 5u, (idx.tid & 31u) << 2u, mode);
}
// 128x128x64 2-stage occ=2 MXFP8 prefill with 1D TMA.
template <bool FULL>
TESSERA_FN void cmx_128_loop(CmxSmem<2u, 128u>& sm, const CmxSrc& src, const CmxIdx& idx, u32 pair0, u32 pair1, float acc[2][8][4]) {
    u32 nblk = src.k >> 5u;
#if CMX_K32 && !CMX_K64
    CmxWCopy cp = {0u, 0u};
    u32 s_end = min(pair1 << 1u, (nblk + 1u) >> 1u);
#elif CMX_K64
    CmxWCopy cp = cmx_make_wcopy<256u, FULL>(src, idx.tid);
    u32 s_end = min(pair1 << 1u, nblk >> 1u);
#else
    CmxWCopy cp = cmx_make_wcopy<256u, FULL>(src, idx.tid);
#endif
    if (idx.tid == 0u) { cmx_mbar_init(&sm.k.bar[0], 1u); cmx_mbar_init(&sm.k.bar[1], 1u); cmx_fence_tma_init(); }
    prim::block_sync();
    if (pair0 < pair1) cmx_issue<128u, 256u, true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[pair0 & 1u], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[0], src, cp, idx.tid, src.r0 >> 7u, pair0 << 1u CMX_PAIR0_ARG(pair0));
#pragma unroll 1
    for (u32 pair = pair0; pair < pair1; pair++) {
        u32 s0 = pair << 1u, pbuf = pair & 1u, ph = (pair - pair0) & 1u;
        bool has_nxt = (pair + 1u) < pair1;
#if CMX_K32
        bool has_s1 = (s0 + 1u) < s_end;
        if (has_s1) { cmx_issue<128u, 256u, false, FULL>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs[pbuf], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[1], src, cp, idx.tid, src.r0 >> 7u, s0 + 1u CMX_PAIR0_ARG(pair0)); matmul::cp_wait1(); }
        else matmul::cp_wait0();
#else
        cmx_issue<128u, 256u, false, FULL>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs[pbuf], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[1], src, cp, idx.tid, src.r0 >> 7u, s0 + 1u CMX_PAIR0_ARG(pair0));
        matmul::cp_wait1();
#endif
        cmx_mbar_wait(&sm.k.bar[0], ph); prim::block_sync();
        cmx_compute_k64<2u, 4u, 0u, 0u, 1u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[pbuf], CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, src.k)) s0, nblk, idx, acc);
#if CMX_K32
        if (!has_s1) break;
#endif
        prim::block_sync();
        if (has_nxt) { cmx_issue<128u, 256u, true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[pbuf ^ 1u], CMX_SWS_ARG(sm.k.sws) &sm.k.bar[0], src, cp, idx.tid, src.r0 >> 7u, s0 + 2u CMX_PAIR0_ARG(pair0)); matmul::cp_wait1(); }
        else matmul::cp_wait0();
        cmx_mbar_wait(&sm.k.bar[1], ph); prim::block_sync();
        cmx_compute_k64<2u, 4u, 1u, 2u, 3u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[pbuf], CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, src.k)) s0 + 1u, nblk, idx, acc);
        if (has_nxt) prim::block_sync();
    }
}
template <bool X_EVICT>
TESSERA_FN void cmx_ld_bf16(const u16* p, bool ok, uint4& h0, uint4& h1) {
    h0 = make_uint4(0u, 0u, 0u, 0u); h1 = h0;
    if (ok) {
        if constexpr (X_EVICT) {
            h0 = __ldcs(reinterpret_cast<const uint4*>(p)); h1 = __ldcs(reinterpret_cast<const uint4*>(p + 8u));
        } else {
            h0 = *reinterpret_cast<const uint4*>(p); h1 = *reinterpret_cast<const uint4*>(p + 8u);
        }
    }
}
TESSERA_FN void cmx_cvt_bf16(uint4 h0, uint4 h1, bool ok, uint4& q, u32& e) {
    u32 m0 = lu_bmax_nan(lu_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu), lu_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = lu_bmax_nan(lu_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu), lu_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = lu_bmax_nan(m0, m1), uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(lu_bf4_e4m3(h0.x, h0.y, inv), lu_bf4_e4m3(h0.z, h0.w, inv), lu_bf4_e4m3(h1.x, h1.y, inv), lu_bf4_e4m3(h1.z, h1.w, inv));
    }
}
template <bool X_EVICT>
TESSERA_FN void cmx_q_f32(const float* fp, bool ok, uint4& q, u32& e) {
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        if constexpr (X_EVICT) {
            v0 = __ldcs(reinterpret_cast<const float4*>(fp)); v1 = __ldcs(reinterpret_cast<const float4*>(fp + 4u));
            v2 = __ldcs(reinterpret_cast<const float4*>(fp + 8u)); v3 = __ldcs(reinterpret_cast<const float4*>(fp + 12u));
        } else {
            v0 = *reinterpret_cast<const float4*>(fp); v1 = *reinterpret_cast<const float4*>(fp + 4u);
            v2 = *reinterpret_cast<const float4*>(fp + 8u); v3 = *reinterpret_cast<const float4*>(fp + 12u);
        }
    }
    u32 uam = max(max(lu_f4_umax(v0), lu_f4_umax(v1)), max(lu_f4_umax(v2), lu_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(lu_f4_e4m3(v0, inv), lu_f4_e4m3(v1, inv), lu_f4_e4m3(v2, inv), lu_f4_e4m3(v3, inv));
    }
}
struct CmxEpi {
    const void* xp;
    const u8* w;
#if defined(CMX_PLANAR)
    const u8* w_sc;
#endif
    mma::y_t* out;
    const mma::o_t* other;
    const u8* bias_p;
    u32 m, n, k, r0, n0, p, mode, s_end, pair0;
};
TESSERA_FN CmxSrc cmx_epi_src(const volatile CmxEpi* ep, bool with_x = false) {
#if defined(CMX_PLANAR)
    return {with_x ? reinterpret_cast<const u8*>(ep->xp) : nullptr, ep->w, ep->w_sc,
            with_x ? ep->m : 0u, ep->n, ep->k, with_x ? ep->r0 : 0u, ep->n0, (ep->k >> 5u) * 33u};
#else
    return {with_x ? reinterpret_cast<const u8*>(ep->xp) : nullptr, ep->w,
            with_x ? ep->m : 0u, ep->n, ep->k, with_x ? ep->r0 : 0u, ep->n0, (ep->k >> 5u) * 33u};
#endif
}
template <bool X_EVICT>
TESSERA_FN void cmx_quant_x(u32 (*sx_st)[16], u32* sxs_st, const volatile CmxEpi* ep, u32 s) {
    u32 tid = threadIdx.x, r_base = tid >> 2u, sub4 = tid & 3u, col = (s << 6u) + (sub4 << 4u);
    u32 m = ep->m, k = ep->k, r0 = ep->r0;
    const void* x = ep->xp;
    auto st = [&](u32 rl, uint4 q, u32 e) {
        *reinterpret_cast<uint4*>(&sx_st[rl][lu_swiz16(rl, sub4)]) = q;
        u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        if (sub4 == 0u) sxs_st[rl] = (e & 0xFFu) | ((e_hi & 0xFFu) << 8u);
    };
#if defined(X_BF16)
    bool ok0 = (r0 + r_base < m), ok1 = (r0 + r_base + 64u < m);
    uint4 h00, h01, h10, h11, q; u32 e;
    const u16* p0 = reinterpret_cast<const u16*>(x) + u64(r0 + r_base) * u64(k) + u64(col);
    cmx_ld_bf16<X_EVICT>(p0, ok0, h00, h01);
    cmx_ld_bf16<X_EVICT>(p0 + (u64(k) << 6u), ok1, h10, h11);
    cmx_cvt_bf16(h00, h01, ok0, q, e); st(r_base, q, e);
    cmx_cvt_bf16(h10, h11, ok1, q, e); st(r_base + 64u, q, e);
#else
#pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
        u32 rl = r_base + (p << 6u), row = r0 + rl, e;
        uint4 q;
        cmx_q_f32<X_EVICT>(reinterpret_cast<const float*>(x) + u64(row) * u64(k) + u64(col), row < m, q, e);
        st(rl, q, e);
    }
#endif
}
template <bool FULL, bool X_EVICT>
TESSERA_FN void cmx_128_inline_loop(CmxSmem<2u, 128u>& sm, const volatile CmxEpi* ep, u32 s0_init, float acc[2][8][4]) {
#if !CMX_K32
    CmxWCopy cp = cmx_make_wcopy<256u, FULL>(cmx_epi_src(ep), threadIdx.x);
    u32 pair0 = ep->pair0;
    if (s0_init < ep->s_end) {
        cmx_copy_w<256u, FULL, true>(sm.k.sw[0], CMX_SWS_ARG(sm.k.sws) cmx_epi_src(ep), cp, threadIdx.x, s0_init CMX_PAIR0_ARG(pair0));
        cmx_quant_x<X_EVICT>(sm.k.sx[0], sm.k.sxs[0], ep, s0_init);
        cmx_copy_w<256u, FULL, false>(sm.k.sw[1], CMX_SWS_ARG(sm.k.sws) cmx_epi_src(ep), cp, threadIdx.x, s0_init + 1u CMX_PAIR0_ARG(pair0));
        matmul::cp_wait1(); prim::block_sync();
    }
#pragma unroll 1
    for (u32 s = s0_init; s < ep->s_end; s += 2u) {
        u32 ek = ep->k, pair = s >> 1u;
        cmx_quant_x<X_EVICT>(sm.k.sx[1], sm.k.sxs[1], ep, s + 1u);
        cmx_compute_k64<2u, 4u, 0u, 0u, 1u, 1u, 0u, 1u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[0], CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, ek)) s, 0u, cmx_make_idx<false>(ek), acc);
        matmul::cp_wait0(); prim::block_sync();
        bool has_nxt = (s + 2u) < ep->s_end;
        if (has_nxt) {
            cmx_copy_w<256u, FULL, true>(sm.k.sw[0], CMX_SWS_ARG(sm.k.sws) cmx_epi_src(ep), cp, threadIdx.x, s + 2u CMX_PAIR0_ARG(pair0));
            cmx_quant_x<X_EVICT>(sm.k.sx[0], sm.k.sxs[0], ep, s + 2u);
        }
        cmx_compute_k64<2u, 4u, 1u, 0u, 1u, 1u, 2u, 3u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[1], CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, ek)) s + 1u, 0u, cmx_make_idx<false>(ek), acc);
        if (has_nxt) {
            matmul::cp_wait0(); prim::block_sync();
            cmx_copy_w<256u, FULL, false>(sm.k.sw[1], CMX_SWS_ARG(sm.k.sws) cmx_epi_src(ep), cp, threadIdx.x, s + 3u CMX_PAIR0_ARG(pair0));
        }
    }
#else
    (void)sm; (void)ep; (void)s0_init; (void)acc;
#endif
}
#if !CMX_K32
template <bool LOAD_SXS, bool FULL_N, bool FULL_M>
TESSERA_FN void cmx_issue_flat(
    u32 (*sx_st)[16], u32 (*sw_st)[CMX_SW_W], u32 (*sxs_st)[512],
#if defined(CMX_PLANAR)
    u32 (*sws_st)[512],
#endif
    const volatile CmxEpi* ep, const CmxWCopy& cp, u32 s) {
    u32 tid = threadIdx.x;
    {
        u32 m = ep->m, k = ep->k, r0 = ep->r0;
        const u8* xq = static_cast<const u8*>(ep->xp);
        u64 rb = CMX_FLAT_ROW ? (u64(k) + u64(k >> 5u)) : u64(k);
        u32 rl = tid >> 2u, c16 = tid & 3u, col = (s << 6u) + (c16 << 4u);
        u32 sw = lu_swiz16(rl, c16), row0 = r0 + rl, row1 = row0 + 64u;
        if constexpr (FULL_M) {
            cmx_cp16_full(&sx_st[rl][sw], xq + u64(row0) * rb + col);
            cmx_cp16_full(&sx_st[rl + 64u][sw], xq + u64(row1) * rb + col);
        } else {
            bool ok0 = row0 < m, ok1 = row1 < m;
            matmul::cp16(&sx_st[rl][sw], ok0 ? (xq + u64(row0) * rb + col) : xq, ok0);
            matmul::cp16(&sx_st[rl + 64u][sw], ok1 ? (xq + u64(row1) * rb + col) : xq, ok1);
        }
        if constexpr (LOAD_SXS) {
            bool k512 = (k & 511u) == 0u;
            u32 pair = s >> 1u, gm = k512 ? 3u : 1u;
            if ((pair & gm) == 0u && tid < 128u) {
                u32 sb = (pair >> (k512 ? 2u : 1u)) & 1u, row = r0 + tid;
                const u32* xs = CMX_FLAT_ROW
                    ? reinterpret_cast<const u32*>(xq + u64(k))
                    : reinterpret_cast<const u32*>(xq + u64(m) * k);
                const u32* xp = CMX_FLAT_ROW
                    ? (reinterpret_cast<const u32*>(xq + u64(row) * rb + u64(k)) + pair)
                    : (xs + u64(row) * (k >> 7u) + pair);
                if (k512) {
                    if constexpr (FULL_M) cmx_cp16_full(&sxs_st[sb][tid << 2u], xp);
                    else matmul::cp16(&sxs_st[sb][tid << 2u], (row < m) ? xp : xs, row < m);
                } else {
                    bool ok = FULL_M || (row < m);
                    matmul::cp8(&sxs_st[sb][tid << 2u], ok ? xp : xs, ok);
                }
            }
        }
    }
    CmxSrc src = cmx_epi_src(ep);
#if defined(CMX_PLANAR)
    cmx_copy_w<256u, FULL_N, LOAD_SXS>(sw_st, sws_st, src, cp, tid, s, ep->pair0);
#else
    cmx_copy_w<256u, FULL_N>(sw_st, src, cp, tid, s);
#endif
}
#endif
// 128x128x64 flat cp.async loop with batched async scale loads.
template <bool FULL_N, bool FULL_M>
TESSERA_FN void cmx_128_flat_loop(
    CmxSmem<2u, 128u, 4u>& sm, const volatile CmxEpi* ep, float acc[2][8][4]) {
#if !CMX_K32
    CmxWCopy cp = cmx_make_wcopy<256u, FULL_N>(cmx_epi_src(ep), threadIdx.x);
    u32 pair0 = ep->pair0, pair1 = ep->s_end >> 1u;
    if (pair0 < pair1)
        cmx_issue_flat<true, FULL_N, FULL_M>(
            sm.k.sx[0], sm.k.sw[0], sm.k.sxs, CMX_SWS_ARG(sm.k.sws) ep, cp, pair0 << 1u);
#pragma unroll 1
    for (u32 pair = pair0; pair < pair1; pair++) {
        cmx_issue_flat<false, FULL_N, FULL_M>(
            sm.k.sx[1], sm.k.sw[1], sm.k.sxs, CMX_SWS_ARG(sm.k.sws) ep, cp, (pair << 1u) + 1u);
        matmul::cp_wait1(); prim::block_sync();
        u32 ek0 = ep->k;
        cmx_compute_k64<2u, 4u, 0u, 0u, 1u, 4u>(
            sm.k.sw[0], sm.k.sx[0], cmx_sc4_at(sm.k.sxs, pair, ek0), CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, ek0)) pair << 1u, 0u,
            cmx_make_idx<false>(ek0), acc);
        prim::block_sync();
        if ((pair + 1u) < pair1) {
            cmx_issue_flat<true, FULL_N, FULL_M>(
                sm.k.sx[0], sm.k.sw[0], sm.k.sxs, CMX_SWS_ARG(sm.k.sws) ep, cp, (pair << 1u) + 2u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
        u32 ek1 = ep->k;
        cmx_compute_k64<2u, 4u, 1u, 2u, 3u, 4u>(
            sm.k.sw[1], sm.k.sx[1], cmx_sc4_at(sm.k.sxs, pair, ek1), CMX_SWS_ARG(cmx_sc4_at(sm.k.sws, pair, ek1)) (pair << 1u) + 1u, 0u,
            cmx_make_idx<false>(ek1), acc);
        if ((pair + 1u) < pair1) prim::block_sync();
    }
#else
    (void)sm; (void)ep; (void)acc;
#endif
}
template <bool EPI, bool SPLIT, u32 SXS_W = 1u>
TESSERA_FN void cmx_128_epilogue(CmxSmem<2u, 128u, SXS_W>& sm, const volatile CmxEpi* ep, float acc[2][8][4]) {
    mma::y_t* eo = ep->out; const mma::o_t* eot = ep->other; const u8* eb = ep->bias_p;
    u32 em = ep->m, en = ep->n, er0 = ep->r0, en0 = ep->n0, epp = ep->p, emode = ep->mode;
    u32 et = threadIdx.x, ew = et >> 5u, el = et & 31u;
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, EPI ? 2u : 0u, SPLIT>(sm.out, acc, eot, eb, eo, em, en, er0, en0, epp, (ew >> 2u) << 1u, (ew & 3u) << 5u, el >> 2u, el & 3u, ew, el << 2u, emode);
}
template <bool EPI, bool SPLIT, bool INLINE = false, bool X_EVICT = true>
TESSERA_FN void cmx_128_tile(CmxSmem<2u, 128u>& sm, const void* __restrict__ xp, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 by, u32 bx, u32 p, u32 ks) {
    __shared__ CmxEpi epi;
    u32 n0 = bx << 7u, r0 = by << 7u, pairs = cmx_kp(k) >> 7u;
    u32 pair0 = SPLIT ? ((p * pairs) / ks) : 0u, pair1 = SPLIT ? (((p + 1u) * pairs) / ks) : pairs;
    if (threadIdx.x == 0u) {
#if defined(CMX_PLANAR)
        const u8* w_sc = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w));
        epi = {xp, w, w_sc, out, other, bias_p, m, n, k, r0, n0, p, mode, pair1 << 1u, pair0};
#else
        epi = {xp, w, out, other, bias_p, m, n, k, r0, n0, p, mode, pair1 << 1u, pair0};
#endif
    }
    if constexpr (INLINE) prim::block_sync();
    float acc[2][8][4] = {};
    const volatile CmxEpi* ep = &epi;
    if constexpr (INLINE) {
        if (n0 + 128u <= n) cmx_128_inline_loop<true, X_EVICT>(sm, ep, pair0 << 1u, acc);
        else cmx_128_inline_loop<false, X_EVICT>(sm, ep, pair0 << 1u, acc);
    } else {
        CmxSrc src = cmx_make_src(static_cast<const float*>(xp), w, m, n, k, r0, n0);
        CmxIdx idx = cmx_make_idx<false>(k);
        if (n0 + 128u <= n) cmx_128_loop<true>(sm, src, idx, pair0, pair1, acc);
        else cmx_128_loop<false>(sm, src, idx, pair0, pair1, acc);
    }
    cmx_128_epilogue<EPI, SPLIT>(sm, ep, acc);
}
template <bool EPI, bool SPLIT, bool INLINE = false, bool X_EVICT = true>
TESSERA_FN void cmx_128_run(const void* __restrict__ xp, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ CmxSmem<2u, 128u> sm;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u, ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob >= nb || p >= ks || blockIdx.y >= mb) return;
    u32 bx = ob, by = blockIdx.y;
    matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    cmx_128_tile<EPI, SPLIT, INLINE, X_EVICT>(sm, xp, w, other, bias_p, out, m, n, k, mode, by, bx, p, ks);
}
template <u32 COUNT, bool SPLIT, bool FLAT = false>
TESSERA_FN void cmx_128_multi_run(const float* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks) {
    __shared__ CmxSmem<2u, 128u, FLAT ? 4u : 1u> sm;
    __shared__ CmxEpi epi;
    if (threadIdx.x == 0u) {
        u32 nb0 = (n0 + 127u) >> 7u, nb1 = (n1 + 127u) >> 7u, nb2 = (COUNT == 3u) ? ((n2 + 127u) >> 7u) : 0u;
        u32 nb = nb0 + nb1 + nb2, mb = (m + 127u) >> 7u, ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
        if (ob >= nb || p >= ks || blockIdx.y >= mb) {
            epi.n = 0u;
        } else {
            u32 bx = ob, by = blockIdx.y;
            if (nb > 16u) matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
            const u8* w;
            mma::y_t* out;
            u32 n, lbx;
            if (bx < nb0) {
                w = w0; out = y0; n = n0; lbx = bx;
            } else if (COUNT == 2u || bx < nb0 + nb1) {
                w = w1; out = SPLIT ? (y0 + u64(ks) * m * n0) : y1; n = n1; lbx = bx - nb0;
            } else {
                w = w2; out = SPLIT ? (y0 + u64(ks) * m * (u64(n0) + n1)) : y2; n = n2; lbx = bx - nb0 - nb1;
            }
            u32 pairs = cmx_kp(k) >> 7u;
            u32 pair0 = SPLIT ? ((p * pairs) / ks) : 0u, pair1 = SPLIT ? (((p + 1u) * pairs) / ks) : pairs;
#if defined(CMX_PLANAR)
            const u8* w_sc = w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w));
            epi = {xpre, w, w_sc, out, nullptr, nullptr, m, n, k, by << 7u, lbx << 7u, p, 0u, pair1 << 1u, pair0};
#else
            epi = {xpre, w, out, nullptr, nullptr, m, n, k, by << 7u, lbx << 7u, p, 0u, pair1 << 1u, pair0};
#endif
        }
    }
    prim::block_sync();
    const volatile CmxEpi* ep = &epi;
    if (ep->n == 0u) return;
    float acc[2][8][4] = {};
    if constexpr (FLAT) {
        if (ep->n0 + 128u <= ep->n && ep->r0 + 128u <= ep->m) {
            cmx_128_flat_loop<true, true>(sm, ep, acc);
        } else {
            cmx_128_flat_loop<false, false>(sm, ep, acc);
        }
    } else {
        u32 ek = ep->k, en = ep->n, en0 = ep->n0;
        CmxSrc src = cmx_epi_src(ep, true);
        CmxIdx idx = cmx_make_idx<false>(ek);
        if (en0 + 128u <= en) cmx_128_loop<true>(sm, src, idx, ep->pair0, ep->s_end >> 1u, acc);
        else cmx_128_loop<false>(sm, src, idx, ep->pair0, ep->s_end >> 1u, acc);
    }
    cmx_128_epilogue<false, SPLIT, FLAT ? 4u : 1u>(sm, ep, acc);
}
template <u32 COUNT>
TESSERA_FN void cmx_multi_reduce_run(const float* __restrict__ part, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 ks) {
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u32 tot_n = n0 + n1 + (COUNT == 3u ? n2 : 0u), n4 = tot_n >> 2u;
    if (idx >= u64(m) * n4) return;
    u32 row = u32(idx / n4), col = u32(idx - u64(row) * n4) << 2u;
    const float* base;
    mma::y_t* dst;
    u32 n, lcol;
    if (col < n0) {
        base = part; dst = y0; n = n0; lcol = col;
    } else if (COUNT == 2u || col < n0 + n1) {
        base = part + u64(ks) * m * n0; dst = y1; n = n1; lcol = col - n0;
    } else {
        base = part + u64(ks) * m * (u64(n0) + n1); dst = y2; n = n2; lcol = col - n0 - n1;
    }
    u64 off = u64(row) * n + lcol, mn = u64(m) * n;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 p = 0u; p < ks; p++) {
        float4 s = __ldcs(reinterpret_cast<const float4*>(base + u64(p) * mn + off));
        acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
    }
    prefill_st_cs4(dst + off, acc);
}
template <bool ROW_INT>
TESSERA_FN void cmx_flat_prep_run(const mma::x_t* __restrict__ x, u32* __restrict__ out, u32 m, u32 k) {
    u32 pair = blockIdx.x, tid = threadIdx.x;
    u32 row = (blockIdx.y << 5u) | (tid >> 3u), sub8 = tid & 7u, e = 127u;
    u32 col = (pair << 7u) + (sub8 << 4u);
    bool ok = (row < m);
    u64 idx = u64(row) * u64(k) + u64(col);
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
#if defined(X_BF16)
    uint4 h0, h1;
    cmx_ld_bf16<CMX_EVICT != 0>(reinterpret_cast<const u16*>(x) + idx, ok, h0, h1);
    cmx_cvt_bf16(h0, h1, ok, q, e);
#else
    cmx_q_f32<CMX_EVICT != 0>(reinterpret_cast<const float*>(x) + idx, ok, q, e);
#endif
    u32 sc4 = mma::pack_sc4<2u>(e);
    if (!ok) return;
    u8* dst = reinterpret_cast<u8*>(out);
    if constexpr (ROW_INT) {
        u8* row_p = dst + u64(row) * (u64(k) + u64(k >> 5u));
        *reinterpret_cast<uint4*>(row_p + u64(col)) = q;
        if (sub8 == 0u) reinterpret_cast<u32*>(row_p + u64(k))[pair] = sc4;
    } else {
        *reinterpret_cast<uint4*>(dst + idx) = q;
        if (sub8 == 0u) reinterpret_cast<u32*>(dst + u64(m) * u64(k))[u64(row) * (k >> 7u) + pair] = sc4;
    }
}
TESSERA_FN float cmx_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) { g = fminf(g, lim); u = fmaxf(fminf(u, lim), -lim); }
    return (g / (1.0f + expf(-g))) * u;
}
TESSERA_FN float4 cmx_swiglu_b4(u32 g0, u32 g1, u32 u0, u32 u1, float lim) {
    auto uf = [](u32 w, bool hi) { return __uint_as_float(hi ? (w & 0xFFFF0000u) : ((w & 0xFFFFu) << 16u)); };
    return make_float4(cmx_swiglu(uf(g0, false), uf(u0, false), lim), cmx_swiglu(uf(g0, true), uf(u0, true), lim), cmx_swiglu(uf(g1, false), uf(u1, false), lim), cmx_swiglu(uf(g1, true), uf(u1, true), lim));
}
TESSERA_FN void cmx_q_vecs(float4 v0, float4 v1, float4 v2, float4 v3, bool ok, uint4& q, u32& e) {
    u32 uam = max(max(lu_f4_umax(v0), lu_f4_umax(v1)), max(lu_f4_umax(v2), lu_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (!ok) return;
    float inv = 1.0f;
    e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    q = make_uint4(lu_f4_e4m3(v0, inv), lu_f4_e4m3(v1, inv), lu_f4_e4m3(v2, inv), lu_f4_e4m3(v3, inv));
}
TESSERA_FN void cmx_prep_st(u32* sm_xs, float* __restrict__ out, u32 m, u32 k, u32 pair, u32 by, u32 r32, u32 tid, uint4 q, u32 e) {
    u32 row_in_32 = tid >> 3u, sub8 = tid & 7u, r_in_128 = r32 | row_in_32;
    u32 kp = cmx_kp(k), s = (pair << 1u) | (sub8 >> 2u), c16 = sub8 & 3u, ns = kp >> 6u;
    u32* dst_tile = reinterpret_cast<u32*>(out) + (u64(by) * ns + s) * 2048ull;
    *reinterpret_cast<uint4*>(&dst_tile[(r_in_128 << 4u) + lu_swiz16(r_in_128, c16)]) = q;
    u32 sc4 = mma::pack_sc4<2u>(e);
    if (sub8 == 0u) sm_xs[row_in_32] = sc4;
    prim::block_sync();
    if (tid < 8u) {
        u32* xs_t = reinterpret_cast<u32*>(reinterpret_cast<u8*>(out) + u64(((m + 127u) >> 7u) << 7u) * u64(kp));
        *reinterpret_cast<uint4*>(xs_t + (u64(by) * (kp >> 7u) + pair) * 128ull + r32 + (tid << 2u)) = *reinterpret_cast<const uint4*>(&sm_xs[tid << 2u]);
    }
}
template <bool SWIGLU>
TESSERA_FN void cmx_prep_run(
    const mma::x_t* __restrict__ gate, const mma::x_t* __restrict__ up,
    float* __restrict__ out, u32 m, u32 k, float lim) {
    alignas(16) __shared__ u32 sm_xs[32];
    u32 pair = blockIdx.x, by = blockIdx.y >> 2u, r32 = (blockIdx.y & 3u) << 5u, tid = threadIdx.x;
    u32 row = (by << 7u) | r32 | (tid >> 3u), col = (pair << 7u) + ((tid & 7u) << 4u), e = 127u;
    bool ok = (row < m) && (!CMX_K32 || col < k);
    u64 idx = u64(row) * u64(k) + u64(col);
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!SWIGLU) {
        (void)up; (void)lim;
#if defined(X_BF16)
        uint4 h0, h1;
        cmx_ld_bf16<CMX_EVICT != 0>(reinterpret_cast<const u16*>(gate) + idx, ok, h0, h1);
        cmx_cvt_bf16(h0, h1, ok, q, e);
#else
        cmx_q_f32<CMX_EVICT != 0>(reinterpret_cast<const float*>(gate) + idx, ok, q, e);
#endif
    } else {
        float4 v[4] = {};
#if defined(X_BF16)
        uint4 g0, g1, u0, u1;
        cmx_ld_bf16<CMX_EVICT != 0>(reinterpret_cast<const u16*>(gate) + idx, ok, g0, g1);
        cmx_ld_bf16<CMX_EVICT != 0>(reinterpret_cast<const u16*>(up) + idx, ok, u0, u1);
        if (ok) {
            v[0] = cmx_swiglu_b4(g0.x, g0.y, u0.x, u0.y, lim); v[1] = cmx_swiglu_b4(g0.z, g0.w, u0.z, u0.w, lim);
            v[2] = cmx_swiglu_b4(g1.x, g1.y, u1.x, u1.y, lim); v[3] = cmx_swiglu_b4(g1.z, g1.w, u1.z, u1.w, lim);
        }
#else
        if (ok) {
            const float *gp = reinterpret_cast<const float*>(gate) + idx, *up_p = reinterpret_cast<const float*>(up) + idx;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                float4 ga = (CMX_EVICT != 0) ? __ldcs(reinterpret_cast<const float4*>(gp + (j << 2u))) : *reinterpret_cast<const float4*>(gp + (j << 2u));
                float4 ua = (CMX_EVICT != 0) ? __ldcs(reinterpret_cast<const float4*>(up_p + (j << 2u))) : *reinterpret_cast<const float4*>(up_p + (j << 2u));
                v[j] = make_float4(cmx_swiglu(ga.x, ua.x, lim), cmx_swiglu(ga.y, ua.y, lim), cmx_swiglu(ga.z, ua.z, lim), cmx_swiglu(ga.w, ua.w, lim));
            }
        }
#endif
        cmx_q_vecs(v[0], v[1], v[2], v[3], ok, q, e);
    }
    cmx_prep_st(sm_xs, out, m, k, pair, by, r32, tid, q, e);
}
#endif  // CMX_BLACKWELL
}  // namespace
#if CMX_BLACKWELL
#define CMX_BODY(LIVE, STUB) LIVE
#else
#define CMX_BODY(LIVE, STUB) STUB
#endif
#define CMX_CAT2(a, b) a##b
#define CMX_CAT(a, b) CMX_CAT2(a, b)
#if defined(CMX_PLANAR)
#define CMX_NAME(s) CMX_CAT(cuda_mxfp8p_, s)
#else
#define CMX_NAME(s) CMX_CAT(cuda_mxfp8_, s)
#endif
#define CMX_ENTRY(TH, MB, NAME, PARAMS, LIVE, STUB) \
    extern "C" __global__ __launch_bounds__(TH, MB) void NAME PARAMS { CMX_BODY(LIVE, STUB); }
CMX_ENTRY(CMX_PREP_THREADS, CMX_PREP_MIN_BLK, cuda_mxfp8_flat_prep, (const mma::x_t* __restrict__ x, u32* __restrict__ out, u32 m, u32 k), (cmx_flat_prep_run<false>(x, out, m, k)), ((void)x, (void)out, (void)m, (void)k))
CMX_ENTRY(CMX_PREP_THREADS, CMX_PREP_MIN_BLK, cuda_mxfp8_flat_row_prep, (const mma::x_t* __restrict__ x, u32* __restrict__ out, u32 m, u32 k), (cmx_flat_prep_run<true>(x, out, m, k)), ((void)x, (void)out, (void)m, (void)k))
CMX_ENTRY(CMX_PREP_THREADS, CMX_PREP_MIN_BLK, cuda_mxfp8_prep, (const mma::x_t* __restrict__ x, float* __restrict__ out, u32 m, u32 k), (cmx_prep_run<false>(x, nullptr, out, m, k, 0.0f)), ((void)x, (void)out, (void)m, (void)k))
CMX_ENTRY(CMX_PREP_THREADS, CMX_PREP_MIN_BLK, cuda_mxfp8_swiglu_prep, (const mma::x_t* __restrict__ gate, const mma::x_t* __restrict__ up, float* __restrict__ out, u32 m, u32 k, float lim), (cmx_prep_run<true>(gate, up, out, m, k, lim)), ((void)gate, (void)up, (void)out, (void)m, (void)k, (void)lim))
CMX_ENTRY(CMX_256_THREADS, CMX_256_MIN_BLK, CMX_NAME(256x128_plain), (const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k), (cmx_256_run<false>(xpre, w, nullptr, nullptr, out, m, n, k, 0u)), ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k))
CMX_ENTRY(CMX_256_THREADS, CMX_256_MIN_BLK, CMX_NAME(256x128_epi), (const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode), (cmx_256_run<true>(xpre, w, other, bias_p, out, m, n, k, mode)), ((void)xpre, (void)w, (void)other, (void)bias_p, (void)out, (void)m, (void)n, (void)k, (void)mode))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_plain), (const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k), (cmx_128_run<false, false>(xpre, w, nullptr, nullptr, out, m, n, k, 0u, 1u)), ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_epi), (const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode), (cmx_128_run<true, false>(xpre, w, other, bias_p, out, m, n, k, mode, 1u)), ((void)xpre, (void)w, (void)other, (void)bias_p, (void)out, (void)m, (void)n, (void)k, (void)mode))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_sk), (const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 ks), (cmx_128_run<false, true>(xpre, w, nullptr, nullptr, out, m, n, k, 0u, ks)), ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k, (void)ks))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_in_plain), (const mma::x_t* __restrict__ x, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k), (cmx_128_run<false, false, true, CMX_EVICT != 0>(x, w, nullptr, nullptr, out, m, n, k, 0u, 1u)), ((void)x, (void)w, (void)out, (void)m, (void)n, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_in_epi), (const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode), (cmx_128_run<true, false, true, CMX_EVICT != 0>(x, w, other, bias_p, out, m, n, k, mode, 1u)), ((void)x, (void)w, (void)other, (void)bias_p, (void)out, (void)m, (void)n, (void)k, (void)mode))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_in_sk), (const mma::x_t* __restrict__ x, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 ks), (cmx_128_run<false, true, true, CMX_EVICT != 0>(x, w, nullptr, nullptr, out, m, n, k, 0u, ks)), ((void)x, (void)w, (void)out, (void)m, (void)n, (void)k, (void)ks))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m2), (const float* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, u32 m, u32 n0, u32 n1, u32 k), (cmx_128_multi_run<2u, false>(xpre, w0, w1, nullptr, y0, y1, nullptr, m, n0, n1, 0u, k, 1u)), ((void)xpre, (void)w0, (void)w1, (void)y0, (void)y1, (void)m, (void)n0, (void)n1, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m3), (const float* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k), (cmx_128_multi_run<3u, false>(xpre, w0, w1, w2, y0, y1, y2, m, n0, n1, n2, k, 1u)), ((void)xpre, (void)w0, (void)w1, (void)w2, (void)y0, (void)y1, (void)y2, (void)m, (void)n0, (void)n1, (void)n2, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m2_flat), (const u32* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, u32 m, u32 n0, u32 n1, u32 k), (cmx_128_multi_run<2u, false, true>(reinterpret_cast<const float*>(xpre), w0, w1, nullptr, y0, y1, nullptr, m, n0, n1, 0u, k, 1u)), ((void)xpre, (void)w0, (void)w1, (void)y0, (void)y1, (void)m, (void)n0, (void)n1, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m3_flat), (const u32* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k), (cmx_128_multi_run<3u, false, true>(reinterpret_cast<const float*>(xpre), w0, w1, w2, y0, y1, y2, m, n0, n1, n2, k, 1u)), ((void)xpre, (void)w0, (void)w1, (void)w2, (void)y0, (void)y1, (void)y2, (void)m, (void)n0, (void)n1, (void)n2, (void)k))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m2_sk), (const float* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, mma::y_t* __restrict__ part, u32 m, u32 n0, u32 n1, u32 k, u32 ks), (cmx_128_multi_run<2u, true>(xpre, w0, w1, nullptr, part, nullptr, nullptr, m, n0, n1, 0u, k, ks)), ((void)xpre, (void)w0, (void)w1, (void)part, (void)m, (void)n0, (void)n1, (void)k, (void)ks))
CMX_ENTRY(CMX_128_THREADS, CMX_128_MIN_BLK, CMX_NAME(128_m3_sk), (const float* __restrict__ xpre, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, mma::y_t* __restrict__ part, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks), (cmx_128_multi_run<3u, true>(xpre, w0, w1, w2, part, nullptr, nullptr, m, n0, n1, n2, k, ks)), ((void)xpre, (void)w0, (void)w1, (void)w2, (void)part, (void)m, (void)n0, (void)n1, (void)n2, (void)k, (void)ks))
#ifndef CMX_RED_THREADS
#define CMX_RED_THREADS 256
#endif
#ifndef CMX_RED_MIN_BLK
#define CMX_RED_MIN_BLK 4
#endif
CMX_ENTRY(CMX_RED_THREADS, CMX_RED_MIN_BLK, cuda_mxfp8_multi_reduce_m2, (const float* __restrict__ part, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, u32 m, u32 n0, u32 n1, u32 ks), (cmx_multi_reduce_run<2u>(part, y0, y1, nullptr, m, n0, n1, 0u, ks)), ((void)part, (void)y0, (void)y1, (void)m, (void)n0, (void)n1, (void)ks))
CMX_ENTRY(CMX_RED_THREADS, CMX_RED_MIN_BLK, cuda_mxfp8_multi_reduce_m3, (const float* __restrict__ part, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 ks), (cmx_multi_reduce_run<3u>(part, y0, y1, y2, m, n0, n1, n2, ks)), ((void)part, (void)y0, (void)y1, (void)y2, (void)m, (void)n0, (void)n1, (void)n2, (void)ks))
#undef CMX_NAME
#undef CMX_CAT
#undef CMX_CAT2
#undef CMX_ENTRY
#undef CMX_BODY
#endif  // TESSERA_CUDA
