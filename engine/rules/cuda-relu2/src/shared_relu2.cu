#include <tessera/1/core>
#include <tessera/1/trellis>
#include <tessera/1/matmul>
using namespace tessera;
#if defined(TESSERA_CUDA)
#define DTR_MX8 TESSERA_TRELLIS_NATIVE_MX8
#if DTR_MX8
constexpr u32 DTR_TILE = trellis::MX8_TILE, DTR_STRIDE = 8u * DTR_TILE;
#endif
#ifndef SR2_THREADS
#define SR2_THREADS 256
#endif
#ifndef SR2_EVICT
#define SR2_EVICT 1
#endif
#ifndef SR2_BOOK
#define SR2_BOOK trellis::BOOK_MUL1
#endif
#ifndef SR2_DEC_T1_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#define SR2_DEC_T1_BLK 4
#else
#define SR2_DEC_T1_BLK 5
#endif
#endif
#ifndef SR2_DEC_DN_T1_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SR2_DEC_DN_T1_BLK 6
#else
#define SR2_DEC_DN_T1_BLK SR2_DEC_T1_BLK
#endif
#endif
#ifndef SR2_DEC_T2_BLK
#define SR2_DEC_T2_BLK 2
#endif
#ifndef SR2_DEC_T4_BLK
#define SR2_DEC_T4_BLK 2
#endif
#ifndef SR2_PRE_T4_BLK
#define SR2_PRE_T4_BLK 3
#endif
#ifndef SR2_PRE_T8_BLK
#define SR2_PRE_T8_BLK 3
#endif
#ifndef SR2_PRE_T12_BLK
#define SR2_PRE_T12_BLK 2
#endif
#ifndef SR2_PRE_T16_BLK
#define SR2_PRE_T16_BLK 2
#endif
static __device__ __forceinline__ const u8* sr2_mat(const u8* w) { return (trellis::word(w, 8u) & trellis::PAGED) ? (w + *reinterpret_cast<const u64*>(w + trellis::TABLE)) : (w + trellis::HEAD); }
static __device__ __forceinline__ void sr2_relu2_4(float v[4]) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float x = v[i];
#if defined(SR2_RELU_BF16) && SR2_RELU_BF16
        x = prim::round_bf16(x);
#endif
#if defined(SR2_CLAMP_BITS)
        x = prim::softcap_bits(x, u32(SR2_CLAMP_BITS));
#endif
        float r = fmaxf(x, 0.0f), sq = r * r;
#if defined(SR2_SQ_BF16) && SR2_SQ_BF16
        sq = prim::round_bf16(sq);
#endif
        v[i] = sq;
    }
}
// Decode kernels (M < prefill_min_rows).
#if !defined(SR2_ONLY_KIND) || SR2_ONLY_KIND == 1
union alignas(16) sr2_dec_dn_t1_smem { struct { u32 btab[2048]; } k; float out[8][128]; };
union alignas(16) sr2_dec_big_smem { struct { u32 wtiles[2048]; u32 btab[2048]; u8 bsh[32]; } k; float out[32][128]; };
template <u32 NT, bool PREROT> struct sr2_dec_smem_t { using type = sr2_dec_big_smem; };
template <> struct sr2_dec_smem_t<1u, true> { using type = sr2_dec_dn_t1_smem; };
template <u32 NT, bool PREROT> using sr2_dec_smem = typename sr2_dec_smem_t<NT, PREROT>::type;
// Bidirectional power-of-2 warp scale avoiding FP16 overflow/underflow.
static __device__ __forceinline__ u8 sr2_f16_shift(float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    u32 e = (__float_as_uint(amax) >> 23u) & 0xFFu; if (amax == 0.0f || e >= 255u || (e >= 121u && e <= 141u)) return 127u;
    u32 s_exp = (e < 1u) ? 1u : ((e > 253u) ? 253u : e); float inv = __uint_as_float((254u - s_exp) << 23u);
    v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv; return u8(s_exp);
}
static __device__ __forceinline__ u64 sr2_dec_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
#if SR2_EVICT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#else
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
#else
    return 0ull;
#endif
}
static __device__ __forceinline__ u32 sr2_dec_ld_evict(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
#if SR2_EVICT
    asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(out) : "l"(p), "l"(pol));
#else
    asm("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(out) : "l"(p), "l"(pol));
#endif
    return out;
#else
    (void)pol; return trellis::ld_nc_u32(p);
#endif
}
static __device__ __forceinline__ void sr2_dec_decode_k4_mul1(u32 raw, u32 prev_lane, u32 fa[4]) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, prev_lane), hi = trellis::shf_l(raw, a, 20u);
    fa[1] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 12u) & 0xFFFFu, trellis::prmt(raw, 0u, 0x4421u));
    fa[3] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 4u) & 0xFFFFu, raw & 0xFFFFu);
    fa[0] = trellis::decode_pair<trellis::BOOK_MUL1>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
    fa[2] = trellis::decode_pair<trellis::BOOK_MUL1>(trellis::prmt(hi, 0u, 0x4421u), raw >> 16u);
}
static __device__ __forceinline__ u8 sr2_stage_turned(const trellis::x_t* xp, const float (&sc)[4], u32* tab, u32 row, u32 lane) { float v[4]; trellis::load_x4(xp, v); v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3]; trellis::wht128(v, trellis::INV_SQRT128); u8 sh = sr2_f16_shift(v); trellis::store_bfrag(tab, row, lane, v); return sh; }
static __device__ __forceinline__ void sr2_stage_prerot(const u32* xp, u32* tab, u32 row, u32 lane) { uint2 h = *reinterpret_cast<const uint2*>(xp); u32 ks = lane >> 2u, q = lane & 3u; u32* p = tab + ((ks * 32u + row * 4u + ((q & 1u) << 1u)) * 2u + (q >> 1u)); p[0] = h.x; p[2] = h.y; }
static __device__ __forceinline__ void sr2_dec_dn_t1_kblk(const u8* wg, bool has_nxt, const u32* xb, u32 prev_lane, u64 pol, u32 raw[8], float dst[4]) {
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) { u32 fa[4]; sr2_dec_decode_k4_mul1(raw[u], prev_lane, fa); if (has_nxt) raw[u] = sr2_dec_ld_evict(wg + u * 1024u, pol); uint2 b2 = *reinterpret_cast<const uint2*>(xb + u * 64u); u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(dst, fa, fb); }
}
static __device__ __forceinline__ void sr2_blk_mma_1(const u32* wtiles, const u32* xb, u32 j, u32 lane, const trellis::word_map& wm, float dst[4]) {
#pragma unroll 1
    for (u32 u = 0u; u < 8u; u++) { u32 raw = wtiles[(u * 8u + j) * 32u + lane], fa[4]; trellis::decode_word<4u, trellis::BOOK_MUL1>(raw, wm, fa); uint2 b2 = *reinterpret_cast<const uint2*>(xb + u * 64u); u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(dst, fa, fb); }
}
template <u32 NT, bool PREROT>
static __device__ __forceinline__ void sr2_dec_mma(const void* x_raw, const u8* w, const float* suh, u32 ib0, u32 blk_per, u32 ob, u32 m, u32 n, u32 k, u32 r0, u32 nr, sr2_dec_smem<NT, PREROT>& sm, float acc[NT][4]) {
    constexpr u32 K2 = 8u, TB = 16u * K2, CHUNK = 4u / NT; u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, ibs = k >> 7u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if (blk_per == 0u) return;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u) : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    if constexpr (PREROT && NT == 1u) {
        const u32* xu = reinterpret_cast<const u32*>(x_raw); const float* sc_in = reinterpret_cast<const float*>(xu + u64(m) * (k >> 1u));
        const u8* wg = sr2_mat(w) + local * TB + (j << 7u) + (lane << 2u); u32 prev_lane = (lane - 1u) & 31u, lr = (lane & 3u) << 1u; u64 pol = sr2_dec_evict_pol(); u32 raw[8];
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) raw[u] = sr2_dec_ld_evict(wg + u * 1024u, pol);
        for (u32 c0 = 0u; c0 < blk_per; c0 += 4u) {
            u32 nb = min(4u, blk_per - c0); if (c0 > 0u) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
            if (b < nb && r_base < nr) { u32 col2 = ((ib0 + c0 + b) << 6u) + (lane << 1u); for (u32 r = r_base; r < nr; r += wpb) sr2_stage_prerot(xu + u64(r0 + r) * (k >> 1u) + col2, sm.k.btab + b * 512u, r & 7u, lane); }
            prim::block_sync(); const u32* xb = sm.k.btab + (lane << 1u);
            for (u32 g = 0u; g < nb; g++) {
                bool has_nxt = (c0 + g + 1u) < blk_per; if (has_nxt) wg += sG;
                u32 ib = ib0 + c0 + g; float s0 = (lr < nr) ? sc_in[u64(r0 + lr) * ibs + ib] : 1.0f, s1 = (lr + 1u < nr) ? sc_in[u64(r0 + lr + 1u) * ibs + ib] : 1.0f;
                if (__all_sync(0xFFFFFFFFu, s0 == 1.0f && s1 == 1.0f)) sr2_dec_dn_t1_kblk(wg, has_nxt, xb, prev_lane, pol, raw, acc[0]);
                else { float blk[4] = {}; sr2_dec_dn_t1_kblk(wg, has_nxt, xb, prev_lane, pol, raw, blk); acc[0][0] += blk[0] * s0; acc[0][2] += blk[2] * s0; acc[0][1] += blk[1] * s1; acc[0][3] += blk[3] * s1; }
                xb += 512u;
            }
        }
    } else {
        const u8* gb = sr2_mat(w) + local * TB; bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
        u32 nw[8]; trellis::blk_load_k2<K2, SR2_EVICT != 0>(gb, tid, aligned, nw); trellis::word_map wm = trellis::map_word<4u>(lane);
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0); if (c0 > 0u) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
            if (b < nb && r_base < nr) { u32 ib = ib0 + c0 + b;
                if constexpr (PREROT) {
                    const u32* xu = reinterpret_cast<const u32*>(x_raw); const float* sc_in = reinterpret_cast<const float*>(xu + u64(m) * (k >> 1u)); u32 col2 = (ib << 6u) + (lane << 1u);
                    for (u32 r = r_base; r < nr; r += wpb) { sr2_stage_prerot(xu + u64(r0 + r) * (k >> 1u) + col2, sm.k.btab + ((NT == 1u ? 0u : (r >> 3u) * nb) + b) * 512u, r & 7u, lane); if (lane == 0u) sm.k.bsh[b * 8u * NT + r] = u8((__float_as_uint(sc_in[u64(r0 + r) * ibs + ib]) >> 23u) & 0xFFu); }
                } else {
                    const trellis::x_t* xi = reinterpret_cast<const trellis::x_t*>(x_raw); u32 col = (ib << 7u) + (lane << 2u); float sc[4]; trellis::load4(suh + col, sc);
                    for (u32 r = r_base; r < nr; r += wpb) { u8 sh = sr2_stage_turned(xi + u64(r0 + r) * k + col, sc, sm.k.btab + ((NT == 1u ? 0u : (r >> 3u) * nb) + b) * 512u, r & 7u, lane); if (lane == 0u) sm.k.bsh[b * 8u * NT + r] = sh; }
                }
            }
            const u32* xb = sm.k.btab + (lane << 1u);
            for (u32 g = 0u; g < nb; g++) {
                if (g > 0u) prim::block_sync();
                trellis::blk_store<4u>(nw, tid, sm.k.wtiles); prim::block_sync();
                if (c0 + g + 1u < blk_per) { gb += sG; trellis::blk_load<4u, SR2_EVICT != 0>(gb, tid, aligned, nw); }
                u8 sh_l = (lane < nr) ? sm.k.bsh[g * 8u * NT + lane] : 127u;
                if (!__any_sync(0xFFFFFFFFu, sh_l != 127u)) trellis::blk_mma<4u, trellis::BOOK_MUL1, NT>(sm.k.wtiles, xb, nb * 512u, j, lane, wm, acc);
                else {
                    u32 c = lane & 3u;
#pragma unroll
                    for (u32 ti = 0u; ti < NT; ti++) { float blk[4] = {}; sr2_blk_mma_1(sm.k.wtiles, xb + ti * nb * 512u, j, lane, wm, blk); u32 lr = (ti << 3u) + (c << 1u); float s0 = (lr < nr) ? __uint_as_float(u32(sm.k.bsh[g * 8u * NT + lr]) << 23u) : 1.0f, s1 = (lr + 1u < nr) ? __uint_as_float(u32(sm.k.bsh[g * 8u * NT + lr + 1u]) << 23u) : 1.0f; acc[ti][0] += blk[0] * s0; acc[ti][2] += blk[2] * s0; acc[ti][1] += blk[1] * s1; acc[ti][3] += blk[3] * s1; }
                }
                xb += 512u;
            }
        }
    }
}
template <bool RELU2, bool ROT_OUT>
static __device__ __forceinline__ void sr2_dec_emit(float v[4], const float* svh, const float* suh_dn, trellis::y_t* out, u32 r, u32 ob, u32 m, u32 n, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u); trellis::wht128(v, trellis::INV_SQRT128);
    { float sv[4]; trellis::load4(svh + base, sv); v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3]; }
    if constexpr (RELU2) sr2_relu2_4(v);
    if constexpr (ROT_OUT) {
        { float su_dn[4]; trellis::load4(suh_dn + base, su_dn); v[0] *= su_dn[0]; v[1] *= su_dn[1]; v[2] *= su_dn[2]; v[3] *= su_dn[3]; }
        trellis::wht128(v, trellis::INV_SQRT128); u8 sh = sr2_f16_shift(v); u32* out_u = reinterpret_cast<u32*>(out);
        *reinterpret_cast<uint2*>(out_u + u64(r) * (n >> 1u) + (ob << 6u) + (lane << 1u)) = make_uint2(trellis::f32x2_to_f16x2(v[0], v[1]), trellis::f32x2_to_f16x2(v[2], v[3]));
        if (lane == 0u) reinterpret_cast<float*>(out_u + u64(m) * (n >> 1u))[u64(r) * (n >> 7u) + ob] = __uint_as_float(u32(sh) << 23u);
    } else trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
}
template <u32 NT, bool PREROT, bool SPLIT, bool RELU2, bool ROT_OUT>
static __device__ __forceinline__ void sr2_dec_body(const void* x, const u8* w, const float* suh, const float* svh, const float* suh_dn, trellis::y_t* out, float* part, u32* cnt, u32 m, u32 n, u32 k, u32 ks, sr2_dec_smem<NT, PREROT>& sm) {
    u32 nblk = n >> 7u, ob = blockIdx.x % nblk, p = blockIdx.x / nblk, r0 = blockIdx.y * (8u * NT); if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, ibs = k >> 7u, ib0 = (ibs * p) / ks, blk_per = (ibs * (p + 1u)) / ks - ib0;
    float acc[NT][4]; sr2_dec_mma<NT, PREROT>(x, w, suh, ib0, blk_per, ob, m, n, k, r0, nr, sm, acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u; prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) { u32 lr = (ti << 3u) + (c << 1u); if (lr < nr) { sm.out[lr][col] = acc[ti][0]; sm.out[lr][col + 8u] = acc[ti][2]; } if (lr + 1u < nr) { sm.out[lr + 1u][col] = acc[ti][1]; sm.out[lr + 1u][col + 8u] = acc[ti][3]; } }
    prim::block_sync();
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob) * ks + p) * m * 128u;
        if constexpr (NT == 1u) { if (j < nr) { float v[4]; trellis::load4(&sm.out[j][lane << 2u], v); *reinterpret_cast<float4*>(pp + u64(r0 + j) * 128u + (lane << 2u)) = make_float4(v[0], v[1], v[2], v[3]); } }
        else { for (u32 dr = j; dr < nr; dr += 8u) { float v[4]; trellis::load4(&sm.out[dr][lane << 2u], v); *reinterpret_cast<float4*>(pp + u64(r0 + dr) * 128u + (lane << 2u)) = make_float4(v[0], v[1], v[2], v[3]); } }
        prim::block_sync(); u32 cidx = blockIdx.y * nblk + ob;
        if (tid == 0u) { u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == ks) ? 1u : 0u; if (last) prim::store_relaxed_gpu(cnt + cidx, 0u); sm.k.btab[0] = last; }
        prim::block_sync(); if (!sm.k.btab[0]) return;
        u64 ob_base = u64(ob) * ks * m * 128u + (lane << 2u), p_stride = u64(m) * 128u;
        if constexpr (NT == 1u) { if (j < nr) { u32 r = r0 + j; const float* pb = part + ob_base + u64(r) * 128u; float v[4] = {}; for (u32 sp = 0u; sp < ks; sp++) { float4 pw = trellis::ld_cg_f4(pb + u64(sp) * p_stride); v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w; } sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r, ob, m, n, lane); } }
        else { for (u32 dr = j; dr < nr; dr += 8u) { u32 r = r0 + dr; const float* pb = part + ob_base + u64(r) * 128u; float v[4] = {}; for (u32 sp = 0u; sp < ks; sp++) { float4 pw = trellis::ld_cg_f4(pb + u64(sp) * p_stride); v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w; } sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r, ob, m, n, lane); } }
    } else if constexpr (NT == 1u) { if (j < nr) { float v[4]; trellis::load4(&sm.out[j][lane << 2u], v); sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r0 + j, ob, m, n, lane); } }
    else { for (u32 r = j; r < nr; r += 8u) { float v[4]; trellis::load4(&sm.out[r][lane << 2u], v); sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r0 + r, ob, m, n, lane); } }
}
#define SR2_DEC_DEF(NAME, NT, PREROT, SPLIT, RELU2, ROT_OUT, MIN_BLK) extern "C" __global__ __launch_bounds__(SR2_THREADS, MIN_BLK) void NAME(const void* x, const u8* w, const float* suh, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, float* part, u32* cnt) { __shared__ sr2_dec_smem<NT, PREROT> sm; sr2_dec_body<NT, PREROT, SPLIT, RELU2, ROT_OUT>(x, w, suh, svh, suh_dn, out, part, cnt, m, n, k, ks, sm); }
#define SR2_DEC_PAIR(BASE, NT, PREROT, RELU2, ROT_OUT, BLK) SR2_DEC_DEF(BASE, NT, PREROT, false, RELU2, ROT_OUT, BLK) SR2_DEC_DEF(BASE##s, NT, PREROT, true, RELU2, ROT_OUT, BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t1, 1u, false, true, true, SR2_DEC_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t2, 2u, false, true, true, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t4, 4u, false, true, true, SR2_DEC_T4_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t1, 1u, false, true, false, SR2_DEC_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t2, 2u, false, true, false, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t4, 4u, false, true, false, SR2_DEC_T4_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t1, 1u, true, false, false, SR2_DEC_DN_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t2, 2u, true, false, false, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t4, 4u, true, false, false, SR2_DEC_T4_BLK)
#undef SR2_DEC_PAIR
#undef SR2_DEC_DEF
#endif

// Prefill kernels (M >= prefill_min_rows, Blackwell sm_120+ MXFP8).
#if DTR_MX8 && (!defined(SR2_ONLY_KIND) || SR2_ONLY_KIND == 2)
static __device__ __forceinline__ void sr2_store_bfrag_mx8(u32* tile, u32 row, u32 lane, bool ok, const float v[4]) {
    float p[4] = {ok ? v[0] : 0.0f, ok ? v[1] : 0.0f, ok ? v[2] : 0.0f, ok ? v[3] : 0.0f};
    float amax = fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3]))), inv;
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    u32 sb = trellis::mx_scale(amax, inv); u16 q0 = trellis::f2_e4m3x2(p[0] * inv, p[1] * inv), q1 = trellis::f2_e4m3x2(p[2] * inv, p[3] * inv);
    u32 q01 = u32(q0) | (u32(q1) << 16u), peer = __shfl_xor_sync(0xFFFFFFFFu, q01, 2u, 8), ks32 = lane >> 3u, sub = lane & 7u;
    if (((sub >> 1u) & 1u) == 0u) { u32 base = (ks32 * 32u + row * 4u + ((sub & 1u) << 1u)) * 2u + (sub >> 2u); tile[base] = u32(q0) | ((peer & 0xFFFFu) << 16u); tile[base + 2u] = u32(q1) | (peer & 0xFFFF0000u); }
    if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = u8(sb);
}
static __device__ __forceinline__ void sr2_store_y4_cs(float* p, float4 v) { asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
static __device__ __forceinline__ void sr2_store_y4_cs(u16* p, float4 v) { u32 lo = trellis::f32x2_to_bf16x2(v.x, v.y), hi = trellis::f32x2_to_bf16x2(v.z, v.w); asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi) : "memory"); }
template <u32 ES, bool ROT_OUT> struct sr2_epi_smem { float out[ES * 8u][132]; u32 rot[ES * DTR_TILE]; };
template <u32 ES> struct sr2_epi_smem<ES, false> { float out[ES * 8u][132]; };
template <u32 NT, bool ROT_OUT> union alignas(16) sr2_pre_smem { static constexpr u32 ES = (NT == 16u) ? 8u : 4u; struct { u32 btab[2][NT * DTR_TILE]; } k; sr2_epi_smem<ES, ROT_OUT> e; };
static __device__ __forceinline__ u32 sr2_ld_nc_u32(const u8* p) { u32 out; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(p)); return out; }
static __device__ __forceinline__ void sr2_cp16_zfill(void* smem, const void* gmem, bool pred) { u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem)), sz = pred ? 16u : 0u; asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem), "r"(sz)); }
static __device__ __forceinline__ u32 sr2_h2x2_e4m3x4(u32 h0, u32 h1) { u32 r; asm("{.reg .b16 q0, q1; cvt.rn.satfinite.e4m3x2.f16x2 q0, %1; cvt.rn.satfinite.e4m3x2.f16x2 q1, %2; mov.b32 %0, {q0, q1};}" : "=r"(r) : "r"(h0), "r"(h1)); return r; }
static __device__ __forceinline__ void sr2_decode_k4_mul1_e4m3(u32 raw, u32 prev_lane, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, prev_lane), hi = trellis::shf_l(raw, a, 20u);
    if constexpr (SR2_BOOK == trellis::BOOK_PMUL1X_F16) {
        r_lo = sr2_h2x2_e4m3x4(trellis::decode_state_e4m3_h2<trellis::BOOK_PMUL1X_F16>(hi >> 12u), trellis::decode_state_e4m3_h2<trellis::BOOK_PMUL1X_F16>((hi >> 4u) & 0xFFFFFu));
        r_hi = sr2_h2x2_e4m3x4(trellis::decode_state_e4m3_h2<trellis::BOOK_PMUL1X_F16>((raw >> 8u) & 0xFFFFFu), trellis::decode_state_e4m3_h2<trellis::BOOK_PMUL1X_F16>(raw & 0xFFFFFu));
        return;
    }
    r_hi = sr2_h2x2_e4m3x4(trellis::decode_pair_f16x2<trellis::BOOK_MUL1>((raw >> 12u) & 0xFFFFu, trellis::prmt(raw, 0u, 0x4421u)), trellis::decode_pair_f16x2<trellis::BOOK_MUL1>((raw >> 4u) & 0xFFFFu, raw & 0xFFFFu));
    r_lo = sr2_h2x2_e4m3x4(trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(hi >> 16u, (hi >> 12u) & 0xFFFFu), trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(trellis::prmt(hi, 0u, 0x4421u), raw >> 16u));
}
template <u32 NT> static __device__ __forceinline__ void sr2_blk_mma_mx8(const u8*& wg, u64 sG, bool has_nxt, const u32* btab, u32 lane, u32 prev_lane, u32& raw0, u32& raw1, float acc[NT][4]) {
    constexpr u32 NQ = NT >> 2u, SA = (SR2_BOOK == trellis::BOOK_PMUL1X_F16) ? 128u : 127u; u32 sb4[NQ]; trellis::load_sb4_mx8<NT>(btab, lane, sb4);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4]; sr2_decode_k4_mul1_e4m3(raw0, prev_lane, fa[0], fa[1]); sr2_decode_k4_mul1_e4m3(raw1, prev_lane, fa[2], fa[3]);
        if (p < 3u) { raw0 = sr2_ld_nc_u32(wg + (p + 1u) * 2048u); raw1 = sr2_ld_nc_u32(wg + (p + 1u) * 2048u + 1024u); }
        else if (has_nxt) { wg += sG; raw0 = sr2_ld_nc_u32(wg); raw1 = sr2_ld_nc_u32(wg + 1024u); }
#pragma unroll
        for (u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) { u32 ti = (q << 2u) + t_i; const u32* tile = btab + ti * trellis::MX8_TILE; uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u)); u32 fb[2] = {b2.x, b2.y}; trellis::mma_mx8_bt(acc[ti], fa, fb, SA, sb4[q], u16(p), u16(t_i)); }
        }
    }
}
template <u32 NT> static __device__ __forceinline__ void sr2_load_x_sub(u32* dst, const u32* src, u32 n_v4, u32 tid) {
    constexpr u32 SUB_V4 = (NT < 8u ? NT : 8u) * (DTR_TILE >> 2u), ITERS = (SUB_V4 + 255u) / 256u;
#pragma unroll
    for (u32 k = 0u; k < ITERS; k++) { u32 i = k * 256u + tid; if (i < SUB_V4) sr2_cp16_zfill(dst + (i << 2u), src + (i << 2u), i < n_v4); }
}
static __device__ __forceinline__ void sr2_load_x_span(u32* dst, const u32* src, u32 n_v4, u32 tiles, u32 tid) {
    constexpr u32 MAX_V4 = 8u * (DTR_TILE >> 2u), ITERS = (MAX_V4 + 255u) / 256u;
    u32 total = tiles * (DTR_TILE >> 2u);
#pragma unroll
    for (u32 k = 0u; k < ITERS; k++) { u32 i = k * 256u + tid; if (i < total) sr2_cp16_zfill(dst + (i << 2u), src + (i << 2u), i < n_v4); }
}
template <u32 NT> static __device__ __forceinline__ void sr2_load_x_ptr(u32* dst, const u32* x0, const u32* x1, u32 nv0, u32 nv1, u32 c0_tiles, u32 tid) {
    if constexpr (NT == 12u) {
        sr2_load_x_span(dst, x0, nv0, c0_tiles, tid);
        sr2_load_x_span(dst + c0_tiles * DTR_TILE, x1, nv1, NT - c0_tiles, tid);
    } else {
        sr2_load_x_sub<NT>(dst, x0, nv0, tid);
        if constexpr (NT == 16u) sr2_load_x_sub<NT>(dst + DTR_STRIDE, x1, nv1, tid);
        (void)x1; (void)nv1; (void)c0_tiles;
    }
}
template <u32 NT, bool SPLIT, bool RELU2, bool ROT_OUT> static __device__ __forceinline__ void sr2_pre_body(const float* xpre_f, const u8* w, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, float* part, u32* cnt, sr2_pre_smem<NT, ROT_OUT>& sm) {
    constexpr u32 TB = 128u, E_STEP = sr2_pre_smem<NT, ROT_OUT>::ES;
    u32 blk_total = k >> 7u, nblk = n >> 7u, mb = (m + 8u * NT - 1u) / (8u * NT), ob, rblk, ib0 = 0u, blk_per = blk_total;
    if constexpr (SPLIT) { ob = blockIdx.x % nblk; u32 p = blockIdx.x / nblk; rblk = blockIdx.y; if (ob >= nblk || p >= ks || rblk >= mb) return; ib0 = (blk_total * p) / ks; blk_per = (blk_total * (p + 1u)) / ks - ib0; }
    else { if (blockIdx.x >= nblk || blockIdx.y >= mb) return; matmul::swizzle(nblk, mb, blockIdx.x, blockIdx.y, ob, rblk, (nblk > 16u) ? 8u : 16u); }
    u32 r0 = rblk * (8u * NT); if (r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), active_ti = (nr + 7u) >> 3u, tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, prev_lane = (lane - 1u) & 31u;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f); bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* wg = trellis::tile_ptr_k2<8u>(w, k, n, 0u, 0u, ob, input_side) + (SPLIT ? u64(ib0) * sG : 0ull) + (j << 7u) + (lane << 2u);
    const u32* x0;
    const u32* x1;
    u32 nv0, nv1, c0_tiles = 0u;
    if constexpr (NT == 12u) {
        u32 ti0 = rblk * 12u, rt0 = ti0 >> 3u, sub0 = ti0 & 7u;
        c0_tiles = 8u - sub0;
        u32 a0 = min(active_ti, c0_tiles), a1 = active_ti - a0;
        u64 c_off = SPLIT ? u64(ib0) * DTR_STRIDE : 0ull;
        x0 = xpre + u64(rt0) * blk_total * DTR_STRIDE + c_off + sub0 * DTR_TILE;
        x1 = (a1 > 0u) ? (xpre + u64(rt0 + 1u) * blk_total * DTR_STRIDE + c_off) : x0;
        nv0 = a0 * (DTR_TILE >> 2u);
        nv1 = a1 * (DTR_TILE >> 2u);
    } else {
        x0 = ((NT < 8u) ? (xpre + u64(r0 >> 6u) * blk_total * DTR_STRIDE + ((r0 >> 3u) & 7u) * DTR_TILE) : (xpre + u64(rblk * (NT / 8u)) * blk_total * DTR_STRIDE)) + (SPLIT ? u64(ib0) * DTR_STRIDE : 0ull);
        x1 = (NT == 16u && active_ti > 8u) ? (x0 + u64(blk_total) * DTR_STRIDE) : x0;
        nv0 = ((NT == 16u && active_ti > 8u) ? 8u : active_ti) * (DTR_TILE >> 2u);
        nv1 = (NT == 16u && active_ti > 8u) ? ((active_ti - 8u) * (DTR_TILE >> 2u)) : 0u;
    }
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if (blk_per > 0u) {
        sr2_load_x_ptr<NT>(sm.k.btab[0], x0, x1, nv0, nv1, c0_tiles, tid); matmul::cp_commit();
        u32 raw0 = sr2_ld_nc_u32(wg), raw1 = sr2_ld_nc_u32(wg + 1024u);
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 bst = c0 & 1u; bool has_nxt = (c0 + 1u < blk_per);
            matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) { x0 += DTR_STRIDE; if constexpr (NT == 16u || NT == 12u) x1 += DTR_STRIDE; sr2_load_x_ptr<NT>(sm.k.btab[bst ^ 1u], x0, x1, nv0, nv1, c0_tiles, tid); matmul::cp_commit(); }
            sr2_blk_mma_mx8<NT>(wg, sG, has_nxt, sm.k.btab[bst], lane, prev_lane, raw0, raw1, acc);
        }
        trellis::scale_acc<SR2_BOOK, NT>(acc);
    }
    u32 bx_e = blockIdx.x, by_e = blockIdx.y; asm volatile("" : "+r"(bx_e), "+r"(by_e));
    u32 nblk_e = n >> 7u, mb_e = (m + 8u * NT - 1u) / (8u * NT), ob_e, rblk_e, p_e = 0u;
    if constexpr (SPLIT) { ob_e = bx_e % nblk_e; p_e = bx_e / nblk_e; rblk_e = by_e; } else matmul::swizzle(nblk_e, mb_e, bx_e, by_e, ob_e, rblk_e, (nblk_e > 16u) ? 8u : 16u);
    u32 r0_e = rblk_e * (8u * NT), nr_e = min(8u * NT, m - r0_e), active_ti_e = (nr_e + 7u) >> 3u, col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u, base = (ob_e << 7u) + (lane << 2u);
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob_e) * ks + p_e) * m * 128u;
#pragma unroll
        for (u32 h = 0u; h < NT; h += E_STEP) {
            if (h >= active_ti_e) break;
            prim::block_sync();
#pragma unroll
            for (u32 ti = 0u; ti < E_STEP; ti++) { u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc; if (r < nr_e) { sm.e.out[lr][col] = acc[h + ti][0]; sm.e.out[lr][col + 8u] = acc[h + ti][2]; } if (r + 1u < nr_e) { sm.e.out[lr + 1u][col] = acc[h + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[h + ti][3]; } }
            prim::block_sync(); u32 n_ti = min(E_STEP, active_ti_e - h);
            for (u32 ti = 0u; ti < n_ti; ti++) { u32 r = ((h + ti) << 3u) + j; if (r < nr_e) { float v[4]; trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v); *reinterpret_cast<float4*>(pp + u64(r0_e + r) * 128u + (lane << 2u)) = make_float4(v[0], v[1], v[2], v[3]); } }
        }
        prim::block_sync(); u32 cidx = rblk_e * nblk_e + ob_e;
        if (tid == 0u) { u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == ks) ? 1u : 0u; if (last) prim::store_relaxed_gpu(cnt + cidx, 0u); reinterpret_cast<u32*>(&sm.e.out[0][0])[0] = last; }
        prim::block_sync(); if (!reinterpret_cast<u32*>(&sm.e.out[0][0])[0]) return;
    }
    u64 ob_base = SPLIT ? (u64(ob_e) * ks * m * 128u + (lane << 2u)) : 0ull, p_stride = u64(m) * 128u;
    float sv[4], su_dn[4]; trellis::load4(svh + base, sv); if constexpr (ROT_OUT) trellis::load4(suh_dn + base, su_dn);
#pragma unroll
    for (u32 h = 0u; h < NT; h += E_STEP) {
        if (h >= active_ti_e) break;
        if constexpr (!SPLIT) { prim::block_sync();
#pragma unroll
            for (u32 ti = 0u; ti < E_STEP; ti++) { u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc; if (r < nr_e) { sm.e.out[lr][col] = acc[h + ti][0]; sm.e.out[lr][col + 8u] = acc[h + ti][2]; } if (r + 1u < nr_e) { sm.e.out[lr + 1u][col] = acc[h + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[h + ti][3]; } }
            prim::block_sync(); } else if (h > 0u) prim::block_sync();
        u32 n_ti = min(E_STEP, active_ti_e - h);
#pragma unroll 1
        for (u32 ti = 0u; ti < n_ti; ti++) {
            u32 r = ((h + ti) << 3u) + j; float v[4] = {};
            if (r < nr_e) {
                if constexpr (SPLIT) { const float* pb = part + ob_base + u64(r0_e + r) * 128u; for (u32 sp = 0u; sp < ks; sp++) { float4 pw = trellis::ld_cg_f4(pb + u64(sp) * p_stride); v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w; } } else trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v);
                trellis::wht128(v, trellis::INV_SQRT128); v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3];
                if constexpr (RELU2) sr2_relu2_4(v);
                if constexpr (ROT_OUT) { v[0] *= su_dn[0]; v[1] *= su_dn[1]; v[2] *= su_dn[2]; v[3] *= su_dn[3]; trellis::wht128(v, trellis::INV_SQRT128); } else sr2_store_y4_cs(out + u64(r0_e + r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
            }
            if constexpr (ROT_OUT) sr2_store_bfrag_mx8(sm.e.rot + ti * DTR_TILE, j, lane, r < nr_e, v);
        }
        if constexpr (ROT_OUT) { prim::block_sync(); u32 ti_abs = (r0_e >> 3u) + h, rt = ti_abs >> 3u, sub_ti = ti_abs & 7u, n_v4 = n_ti * (DTR_TILE >> 2u); uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + (u64(rt) * nblk_e + ob_e) * DTR_STRIDE + sub_ti * DTR_TILE); const uint4* src = reinterpret_cast<const uint4*>(sm.e.rot); for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i]; }
    }
}
#define SR2_PRE_DEF(NAME, NT, RELU2, ROT_OUT, MIN_BLK) extern "C" __global__ __launch_bounds__(SR2_THREADS, MIN_BLK) void NAME(const float* xpre, const u8* w, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k) { __shared__ sr2_pre_smem<NT, ROT_OUT> sm; sr2_pre_body<NT, false, RELU2, ROT_OUT>(xpre, w, svh, suh_dn, out, m, n, k, 1u, nullptr, nullptr, sm); }
#define SR2_PRE_SK_DEF(NAME, NT, RELU2, ROT_OUT, MIN_BLK) extern "C" __global__ __launch_bounds__(SR2_THREADS, MIN_BLK) void NAME(const float* xpre, const u8* w, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, float* part, u32* cnt) { __shared__ sr2_pre_smem<NT, ROT_OUT> sm; sr2_pre_body<NT, true, RELU2, ROT_OUT>(xpre, w, svh, suh_dn, out, m, n, k, ks, part, cnt, sm); }
#define SR2_PRE_SET(BASE, NT, BLK) SR2_PRE_DEF(BASE, NT, false, false, BLK) SR2_PRE_DEF(BASE##r, NT, true, true, BLK) SR2_PRE_DEF(BASE##u, NT, true, false, BLK) SR2_PRE_SK_DEF(BASE##s, NT, false, false, BLK) SR2_PRE_SK_DEF(BASE##rs, NT, true, true, BLK) SR2_PRE_SK_DEF(BASE##us, NT, true, false, BLK)
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 4
SR2_PRE_SET(dtr_sr2_pre_mul1_t4, 4u, SR2_PRE_T4_BLK)
#endif
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 8
SR2_PRE_SET(dtr_sr2_pre_mul1_t8, 8u, SR2_PRE_T8_BLK)
#endif
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 12
SR2_PRE_SET(dtr_sr2_pre_mul1_t12, 12u, SR2_PRE_T12_BLK)
#endif
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 16
SR2_PRE_SET(dtr_sr2_pre_mul1_t16, 16u, SR2_PRE_T16_BLK)
#endif
#undef SR2_PRE_SET
#undef SR2_PRE_SK_DEF
#undef SR2_PRE_DEF
#endif
#endif
