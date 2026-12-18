// Blackwell 64-head/CTA MXFP8 DualAttend kernel for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA64_THREADS = 512u;
constexpr u32 DA64_SMEM_B = 71u * 1024u;
#ifndef DA64_MIN_BLOCKS
#define DA64_MIN_BLOCKS 1
#endif

struct alignas(16) DaMx8Smem64 {
    u8 nope[1u][32u][DA_D];
    u32 raw[2u][32u][76u];
    alignas(16) float red[4u][4u][16u][32u];
    u16 p8[4u][16u][16u];
    u32 p_sc[4u][16u];
    alignas(4) u8 kv_sc[16u];
    float m[64u], l[64u], corr[64u];
    u8 valid_b[2u][32u];
};
static_assert(sizeof(DaMx8Smem64) <= DA64_SMEM_B, "da64 smem");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct DaMx8Qk64 {
    static TESSERA_FN void run(
        DaMx8Smem64& sm, u32, u32 warp, u32 lane, u32 hg, u32 wl, u32 g, u32 t,
        const u32 qa[4][4], u32 q_sa, u32 krow0, u32 kcol, u32 mask, float scale2) {
        float sc[4][4] = {};
#pragma unroll
        for (u32 st = 0u; st < 4u; st++) {
            u32 kk = (wl * 4u + st) << 5u, sb = u32(sm.kv_sc[wl * 4u + st]);
            u32 kw[4];
            attn_ldm_x4(kw, mla_nope_at(sm, 0u, krow0, kk + kcol));
            u32 b0[2] = {kw[0], kw[1]}, b1[2] = {kw[2], kw[3]};
            mma::mma_mx8(sc[0], qa[st], b0, q_sa, sb, u16(st));
            mma::mma_mx8(sc[1], qa[st], b1, q_sa, sb, u16(st));
            attn_ldm_x4(kw, mla_nope_at(sm, 0u, krow0 + 16u, kk + kcol));
            u32 b2[2] = {kw[0], kw[1]}, b3[2] = {kw[2], kw[3]};
            mma::mma_mx8(sc[2], qa[st], b2, q_sa, sb, u16(st));
            mma::mma_mx8(sc[3], qa[st], b3, q_sa, sb, u16(st));
        }
        u32 rsw = mla_red_swz(g);
#pragma unroll
        for (u32 ki = 0u; ki < 4u; ki++) {
            u32 rc = ((ki << 3u) + (t << 1u)) ^ rsw;
            *reinterpret_cast<float2*>(&sm.red[hg][wl][g][rc]) = make_float2(sc[ki][0], sc[ki][1]);
            *reinterpret_cast<float2*>(&sm.red[hg][wl][g + 8u][rc]) =
                make_float2(sc[ki][2], sc[ki][3]);
        }
        prim::block_sync();

        u32 shg = warp >> 3u, slw = warp & 7u;
        mla_mx8_softmax(sm, shg, shg << 4u, slw, lane, mask, scale2);
        mla_mx8_softmax(sm, shg + 2u, (shg + 2u) << 4u, slw, lane, mask, scale2);
        prim::block_sync();
    }
};

TESSERA_FN void da_tc512_mx8_64(const DaArgs& a, DaMx8Smem64& sm) {
    da_mx8_run<4u, 64u, DA64_THREADS, DaMx8Qk64>(a, sm);
}

#else

TESSERA_FN void da_tc512_mx8_64(const DaArgs&, DaMx8Smem64&) {}

#endif

}  // namespace

#endif
