#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ u16 fg_u16_odd(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2u, out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"((byte_off & 3u) << 3u));
    return static_cast<u16>(out);
}
static __device__ __forceinline__ u16 fg_u16_s(const u32* s, u32 byte_off) {
    return (byte_off & 1u) ? fg_u16_odd(s, byte_off) : *reinterpret_cast<const u16*>(reinterpret_cast<const u8*>(s) + byte_off);
}
#if defined(W_I8) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FG_W8_PRESCALE 1
#define FG_E4M3_SPLIT 0
static __device__ __forceinline__ u32 fg_w8_scaled(u16 q, u32 eb) {
#if __CUDA_ARCH__ >= 900
    if (eb <= 246u) {
        u32 e7 = (eb + 7u) << 7u, eh = e7 | (e7 << 16u), p, out;
        asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(p) : "r"(u32(q)));
        u32 h = (p & 0x007F007Fu) | eh, b = (p & 0x00800080u) + (eh | 0x80008000u);
        asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(b));
        return out;
    }
    float sc = __uint_as_float(eb == 0xFFu ? 0x7FC00000u : (eb << 23u));
#else
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7FC00000u : (eb << 23u)));
#endif
    return mma::f32x2_to_bf16x2(float(static_cast<signed char>(q & 0xFFu)) * sc, float(static_cast<signed char>(q >> 8u)) * sc);
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FG_W8_PRESCALE 0
#define FG_E4M3_SPLIT 1
// Split E8M0 into normal-BF16 pre-scale and post-scale.
static __device__ __forceinline__ void fg_e4m3_split(u32 e, float& pre, float& post) {
    if (e == 0xFFu) { pre = __uint_as_float(0x7FC00000u); post = 1.0f; }
    else if (e < 10u) { pre = __uint_as_float((e + 64u) << 23u); post = 5.421010862427522e-20f; }
    else if (e > 246u) { pre = __uint_as_float((e - 16u) << 23u); post = 65536.0f; }
    else { pre = __uint_as_float(e << 23u); post = 1.0f; }
}
static __device__ __forceinline__ u32 fg_e4m3_scaled(u16 q, float pre) {
    u32 h = mma::w8x2_to_f16x2(q);
    return mma::f32x2_to_bf16x2(mma::f16_to_f32(h & 0xFFFFu) * pre, mma::f16_to_f32(h >> 16u) * pre);
}
#else
#define FG_W8_PRESCALE 0
#define FG_E4M3_SPLIT 0
static __device__ __forceinline__ u32 fg_w8_unscaled(u16 q) { return mma::w8x2_to_f16x2(q); }
#endif
static __device__ __forceinline__ bool dl_fin(float v) { return (__float_as_uint(v) & 0x7F800000u) != 0x7F800000u; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ float dl_ovf_ps(u32 e, float sc) {
#if FG_W8_PRESCALE
    return (e >= 64u && e < 255u) ? 65536.0f : sc;
#else
    return (e >= 64u && e <= 246u) ? 65536.0f : sc;
#endif
}
static __device__ __forceinline__ void fg_mx_a4(const u32* sw0, const u32* sw1, u32 q, u32 e0, u32 e1, float pre0, float pre1, bool scd, u32 a[4]) {
    u16 q0 = fg_u16_s(sw0, q), q1 = fg_u16_s(sw1, q), q2 = fg_u16_s(sw0, q + 8u), q3 = fg_u16_s(sw1, q + 8u);
#if FG_W8_PRESCALE
    (void)pre0; (void)pre1;
    u32 x0 = (scd && e0 >= 64u && e0 < 255u) ? (e0 - 16u) : e0, x1 = (scd && e1 >= 64u && e1 < 255u) ? (e1 - 16u) : e1;
    a[0] = fg_w8_scaled(q0, x0); a[1] = fg_w8_scaled(q1, x1); a[2] = fg_w8_scaled(q2, x0); a[3] = fg_w8_scaled(q3, x1);
#else
    float p0 = (scd && e0 >= 64u && e0 <= 246u) ? __uint_as_float((e0 - 16u) << 23u) : pre0, p1 = (scd && e1 >= 64u && e1 <= 246u) ? __uint_as_float((e1 - 16u) << 23u) : pre1;
    a[0] = fg_e4m3_scaled(q0, p0); a[1] = fg_e4m3_scaled(q1, p1); a[2] = fg_e4m3_scaled(q2, p0); a[3] = fg_e4m3_scaled(q3, p1);
#endif
}
static __device__ __forceinline__ bool dl_ovf_s1(float a, float s, float& t) {
    if (s == 1.0f) { t = a; return true; }
    u32 su = __float_as_uint(s), au = __float_as_uint(a) & 0x7FFFFFFFu;
    bool ok = su >= 0x00800000u && su < 0x7F800000u && (su < 0x3F800000u ? au < su + 0x40000000u : (au == 0u || (au >= su - 0x3F000000u && au < 0x7F800000u)));
    if (!ok) { t = 0.0f; return false; }
    t = su == 0x7F000000u ? (a * 0.5f) * 0x1p-126f : a * __uint_as_float(0x7F000000u - su); return true;
}
static __device__ __forceinline__ u32 dl_ovf_init(float t4[4], const float a4[4], float s0, float s1) {
    return u32(dl_ovf_s1(a4[0], s0, t4[0])) | (u32(dl_ovf_s1(a4[1], s0, t4[1])) << 1u) | (u32(dl_ovf_s1(a4[2], s1, t4[2])) << 2u) | (u32(dl_ovf_s1(a4[3], s1, t4[3])) << 3u);
}
template <bool CHK = true> static __device__ __forceinline__ u32 dl_ovf_fold(float acc4[4], const float t4[4], float s0, float s1, u32 sd) {
    float v0 = (sd & 1u) ? (s0 == 1.0f ? t4[0] : t4[0] * s0) : fmaf(s0, t4[0], acc4[0]), v1 = (sd & 2u) ? (s0 == 1.0f ? t4[1] : t4[1] * s0) : fmaf(s0, t4[1], acc4[1]);
    float v2 = (sd & 4u) ? (s1 == 1.0f ? t4[2] : t4[2] * s1) : fmaf(s1, t4[2], acc4[2]), v3 = (sd & 8u) ? (s1 == 1.0f ? t4[3] : t4[3] * s1) : fmaf(s1, t4[3], acc4[3]);
    if constexpr (!CHK) { acc4[0] = v0; acc4[1] = v1; acc4[2] = v2; acc4[3] = v3; return 0u; }
    bool b0 = dl_fin(acc4[0]) && !dl_fin(v0), b1 = dl_fin(acc4[1]) && !dl_fin(v1), b2 = dl_fin(acc4[2]) && !dl_fin(v2), b3 = dl_fin(acc4[3]) && !dl_fin(v3);
    if (!b0) acc4[0] = v0; if (!b1) acc4[1] = v1; if (!b2) acc4[2] = v2; if (!b3) acc4[3] = v3;
    return u32(b0) | (u32(b1) << 1u) | (u32(b2) << 2u) | (u32(b3) << 3u);
}
static __device__ __forceinline__ void dl_ovf_fix(float acc4[4], const float t4[4], u32 m4, float s0, float s1) {
    if (m4 & 1u) acc4[0] = fmaf(s0, t4[0], acc4[0]); if (m4 & 2u) acc4[1] = fmaf(s0, t4[1], acc4[1]);
    if (m4 & 4u) acc4[2] = fmaf(s1, t4[2], acc4[2]); if (m4 & 8u) acc4[3] = fmaf(s1, t4[3], acc4[3]);
}
#endif
static __device__ __forceinline__ void dl_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) { mma::mma_staged_m16n8k16(d, a, b); }
static __device__ __forceinline__ uint4 dl_bf16_u4(uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return v;
#else
    return make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Exact 3-BF16 downward split for all 24 F32 mantissa bits.
static __device__ __forceinline__ void dl_hilo3_1(float v, u16& h, u16& m, u16& l) {
    u32 u = __float_as_uint(v), au = u & 0x7FFFFFFFu;
    if (au >= 0x7F800000u) { h = (au > 0x7F800000u) ? u16(0x7FC0u) : u16(u >> 16u); m = l = 0u; return; }
    u32 hb = u & 0xFFFF0000u; h = u16(hb >> 16u);
    float r1 = __fsub_rn(v, __uint_as_float(hb));
    u32 mb = __float_as_uint(r1) & 0xFFFF0000u; m = u16(mb >> 16u);
    l = u16(__float_as_uint(__fsub_rn(r1, __uint_as_float(mb))) >> 16u);
}
static __device__ __forceinline__ void dl_hilo3(float2 v, u32& hi, u32& mi, u32& lo) {
    u16 h0, m0, l0, h1, m1, l1; dl_hilo3_1(v.x, h0, m0, l0); dl_hilo3_1(v.y, h1, m1, l1);
    hi = u32(h0) | (u32(h1) << 16u); mi = u32(m0) | (u32(m1) << 16u); lo = u32(l0) | (u32(l1) << 16u);
}
// Scale tiny F32 (< 2^-102) by 2^64, FTZ-safe.
static __device__ __forceinline__ float dl_tiny_up(float v) {
    u32 u = __float_as_uint(v), au = u & 0x7FFFFFFFu;
    if (au == 0u || au >= 0x0C800000u) return 0.0f;
    if (au < 0x00800000u) return __uint_as_float((u & 0x80000000u) | __float_as_uint(float(au) * __uint_as_float(0x15000000u)));
    return __uint_as_float(u + (64u << 23u));
}
static __device__ __forceinline__ void dl_hilo3_norm(float2 v, u32& hi, u32& mi, u32& lo, bool& tiny) {
    u32 ax = __float_as_uint(v.x) & 0x7FFFFFFFu, ay = __float_as_uint(v.y) & 0x7FFFFFFFu;
    bool tx = ax != 0u && ax < 0x0C800000u, ty = ay != 0u && ay < 0x0C800000u;
    if (tx || ty) tiny = true;
    dl_hilo3(make_float2(tx ? 0.0f : v.x, ty ? 0.0f : v.y), hi, mi, lo);
}
static __device__ __forceinline__ void dl_hilo3_tiny(float2 v, u32& hi, u32& mi, u32& lo) { dl_hilo3(make_float2(dl_tiny_up(v.x), dl_tiny_up(v.y)), hi, mi, lo); }
#endif
static __device__ __forceinline__ void dl_hilo2(float2 v, u32& hi, u32& lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((__float_as_uint(v.x) & 0x7FFFFFFFu) < 0x7F7F8000u && (__float_as_uint(v.y) & 0x7FFFFFFFu) < 0x7F7F8000u) {
        hi = mma::f32x2_to_bf16x2(v.x, v.y);
        lo = mma::f32x2_to_bf16x2(__fsub_rn(v.x, __uint_as_float(hi << 16u)), __fsub_rn(v.y, __uint_as_float(hi & 0xFFFF0000u)));
        return;
    }
    u32 mi; dl_hilo3(v, hi, mi, lo); lo = mi;
#else
    hi = prim::to_fp16x2(v.x, v.y); lo = prim::to_fp16x2(v.x - mma::f16_to_f32(hi & 0xFFFFu), v.y - mma::f16_to_f32(hi >> 16u));
#endif
}
#if defined(X_BF16) || defined(X_F16)
static __device__ __forceinline__ void dl_stage_bf16_x4(const u16* xp, bool ok, u32* dst_h) {
    uint2 v = ok ? *reinterpret_cast<const uint2*>(xp) : make_uint2(0u, 0u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(X_F16)
    if (ok) v = make_uint2(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y));
#endif
    *reinterpret_cast<uint2*>(dst_h) = v;
}
#else
static __device__ __forceinline__ void dl_stage_bf16_x4(const float* xp, bool ok, u32* dst_h, u32* dst_l) {
    uint2 hi = make_uint2(0u, 0u), lo = make_uint2(0u, 0u);
    if (ok) { float4 xv = *reinterpret_cast<const float4*>(xp); dl_hilo2(make_float2(xv.x, xv.y), hi.x, lo.x); dl_hilo2(make_float2(xv.z, xv.w), hi.y, lo.y); }
    *reinterpret_cast<uint2*>(dst_h) = hi; *reinterpret_cast<uint2*>(dst_l) = lo;
}
#endif

static __device__ __forceinline__ float fg_dot4_bf16(float acc, u32 h0, u32 h1, float4 xv) {
    return fmaf(__uint_as_float(h0 << 16), xv.x, fmaf(__uint_as_float(h0 & 0xFFFF0000u), xv.y, fmaf(__uint_as_float(h1 << 16), xv.z, fmaf(__uint_as_float(h1 & 0xFFFF0000u), xv.w, acc))));
}
static __device__ __forceinline__ float fg_ss4(float ss, float4 xv) { return fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss)))); }
static __device__ __forceinline__ u64 fg_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
#else
    return 0ull;
#endif
}
static __device__ __forceinline__ void fg_hilo_pair(const mma::x_t* p, u32& hi, u32& lo) {
    float2 v = mma::load_x2(p); hi = mma::f32x2_to_f16x2(v.x, v.y);
    lo = mma::f32x2_to_f16x2(v.x - mma::f16_to_f32(hi & 0xFFFFu), v.y - mma::f16_to_f32(hi >> 16u));
}

template <u32 NT>
static __device__ __forceinline__ void fg_f16_dual_mma_step(
    const mma::x_t* x, const u32 a[4], u32 m, u32 k, u32 r0, u32 k_col, u32 g,
    float tmp[NT][4]) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3u) + g, bh[2] = {0u, 0u}, bl[2] = {0u, 0u};
        if (tok < m) {
            const mma::x_t* xp = x + u64(tok) * k + k_col;
            fg_hilo_pair(xp, bh[0], bl[0]);
            fg_hilo_pair(xp + 8u, bh[1], bl[1]);
        }
        mma::mma_m16n8k16(tmp[ti], a, bh);
        mma::mma_m16n8k16(tmp[ti], a, bl);
    }
}

template <u32 NT>
static __device__ __forceinline__ void fg_scale_acc(
    float acc[NT][4], const float tmp[NT][4], float sc0, float sc1) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = fmaf(sc0, tmp[ti][0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0, tmp[ti][1], acc[ti][1]);
        acc[ti][2] = fmaf(sc1, tmp[ti][2], acc[ti][2]);
        acc[ti][3] = fmaf(sc1, tmp[ti][3], acc[ti][3]);
    }
}

static __device__ __forceinline__ float2 fg_epilogue2(float v0, float v1, const mma::o_t* other,
                                                      u64 off, u32 col, u32 mode) {
    if (mode == EPI_NONE) return make_float2(v0, v1);
    float2 o = make_float2(0.0f, 0.0f);
    if (epi::per_out(mode) || epi::per_col(mode)) {
        o = mma::load_o2(other + (epi::per_col(mode) ? u64(col) : off));
    }
    return make_float2(epi::apply(v0, mode, o.x), epi::apply(v1, mode, o.y));
}

template <u32 KS>
struct alignas(16) fg_bf16_smem {
    u32 sxh[KS][16][36];
#if !defined(X_BF16) && !defined(X_F16)
    u32 sxl[KS][16][36];
#endif
    union {
        u32 sw[4][8][36];
        float4 red[2][32];
    } u;
};

template <u32 KS, bool SPLIT>
static __device__ __forceinline__ void fg_bf16_mm(const mma::x_t* x, const u16* w,
                                                  const mma::o_t* other, mma::y_t* out,
                                                  u32 m, u32 n, u32 k, u32 w_stride, u32 x_rs,
                                                  u32 o_rs, u32 r0, u32 mode, u32 ks,
                                                  fg_bf16_smem<KS>& sm) {
    constexpr u32 NTILES = 4u / KS;
    constexpr u32 BN = 8u * NTILES;
    constexpr u32 BK = 64u * KS;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 wt = warp % NTILES, kp = warp / NTILES, nb = n / BN;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob * BN + (wt << 3), chunks = k / BK, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 k_begin = SPLIT ? (p * ch_per * BK) : 0u, k_end = SPLIT ? (k_begin + ch_per * BK) : k;
    const u16* wr = w + u64(n0 + g) * w_stride + (kp << 6);
    u32 xr = threadIdx.x >> 4, xc = (threadIdx.x & 15u) << 2, xw = (threadIdx.x & 15u) << 1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    u32 qr = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    mma::Sm70Acc acc_q;
    acc_q.zero();
#endif
    uint4 cur0 = matmul::ld_nc4(wr + k_begin + (t << 3));
    uint4 cur1 = matmul::ld_nc4(wr + k_begin + 32u + (t << 3));
    for (u32 k0 = k_begin; k0 < k_end; k0 += BK) {
#pragma unroll
        for (u32 s = 0u; s < KS; s++) {
#pragma unroll
            for (u32 dr = 0u; dr < 16u; dr += 8u) {
                u32 r = xr + dr;
                const mma::x_t* xp = x + u64(r0 + r) * x_rs + k0 + (s << 6) + xc;
#if defined(X_BF16) || defined(X_F16)
                dl_stage_bf16_x4(xp, r0 + r < m, &sm.sxh[s][r][xw]);
#else
                dl_stage_bf16_x4(xp, r0 + r < m, &sm.sxh[s][r][xw], &sm.sxl[s][r][xw]);
#endif
            }
        }
        *reinterpret_cast<uint4*>(&sm.u.sw[warp][g][t << 2]) = dl_bf16_u4(cur0);
        *reinterpret_cast<uint4*>(&sm.u.sw[warp][g][16u + (t << 2)]) = dl_bf16_u4(cur1);
        prim::block_sync();
        if (k0 + BK < k_end) {
            cur0 = matmul::ld_nc4(wr + k0 + BK + (t << 3));
            cur1 = matmul::ld_nc4(wr + k0 + BK + 32u + (t << 3));
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
            u32 off = (ks_i << 3) + (qp << 1);
            uint2 vh0 = *reinterpret_cast<const uint2*>(&sm.sxh[kp][qr][off]);
            uint2 vh1 = *reinterpret_cast<const uint2*>(&sm.sxh[kp][qr + 8u][off]);
            uint2 vb = *reinterpret_cast<const uint2*>(&sm.u.sw[warp][qr][off]);
            u32 qah[4] = {vh0.x, vh0.y, vh1.x, vh1.y}, qb[2] = {vb.x, vb.y};
            acc_q.mma_qp(qah, qb);
#if !defined(X_BF16) && !defined(X_F16)
            uint2 vl0 = *reinterpret_cast<const uint2*>(&sm.sxl[kp][qr][off]);
            uint2 vl1 = *reinterpret_cast<const uint2*>(&sm.sxl[kp][qr + 8u][off]);
            u32 qal[4] = {vl0.x, vl0.y, vl1.x, vl1.y};
            acc_q.mma_qp(qal, qb);
#endif
        }
#else
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
            u32 off = (ks_i << 3) + t;
            u32 ah[4] = {sm.sxh[kp][g][off], sm.sxh[kp][g + 8u][off], sm.sxh[kp][g][off + 4u],
                         sm.sxh[kp][g + 8u][off + 4u]};
            u32 b[2] = {sm.u.sw[warp][g][off], sm.u.sw[warp][g][off + 4u]};
            matmul::mma_bf16(acc, ah, b);
#if !defined(X_BF16) && !defined(X_F16)
            u32 al[4] = {sm.sxl[kp][g][off], sm.sxl[kp][g + 8u][off], sm.sxl[kp][g][off + 4u],
                         sm.sxl[kp][g + 8u][off + 4u]};
            matmul::mma_bf16(acc, al, b);
#endif
        }
#endif
        prim::block_sync();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    acc_q.flush_store(acc, lane);
#endif
    if constexpr (KS == 2u) {
        if (kp == 1u) sm.u.red[wt][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        prim::block_sync();
        if (kp != 0u) return;
        float4 pr = sm.u.red[wt][lane];
        acc[0] += pr.x; acc[1] += pr.y; acc[2] += pr.z; acc[3] += pr.w;
    }
    u32 col = n0 + (t << 1);
    if constexpr (SPLIT) {
        if (r0 + g < m) mma::store_y2(out + (u64(p) * m + r0 + g) * n + col, acc[0], acc[1]);
        if (r0 + g + 8u < m) mma::store_y2(out + (u64(p) * m + r0 + g + 8u) * n + col, acc[2], acc[3]);
    } else {
        if (r0 + g < m) {
            u64 off = u64(r0 + g) * o_rs + col;
            float2 v = fg_epilogue2(acc[0], acc[1], other, off, col, mode);
            mma::store_y2(out + off, v.x, v.y);
        }
        if (r0 + g + 8u < m) {
            u64 off = u64(r0 + g + 8u) * o_rs + col;
            float2 v = fg_epilogue2(acc[2], acc[3], other, off, col, mode);
            mma::store_y2(out + off, v.x, v.y);
        }
    }
}

union alignas(16) fg_bf16_coal_smem {
    u32 sw[16][132];
    float red[4][16][17];
};

static __device__ __forceinline__ void fg_bf16_load_row(
    const mma::x_t* xp, u32& ah0, u32& ah2, u32& al0, u32& al2) {
#if defined(X_BF16) || defined(X_F16)
    ah0 = *reinterpret_cast<const u32*>(xp); ah2 = *reinterpret_cast<const u32*>(xp + 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(X_F16)
    ah0 = mma::bf16x2_to_f16x2(ah0); ah2 = mma::bf16x2_to_f16x2(ah2);
#endif
    (void)al0; (void)al2;
#else
    dl_hilo2(mma::load_x2(xp), ah0, al0); dl_hilo2(mma::load_x2(xp + 8u), ah2, al2);
#endif
}
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void fg_mx_load3_norm(const mma::x_t* xp, u32 h[2], u32 m[2], u32 l[2], bool& tiny) { dl_hilo3_norm(mma::load_x2(xp), h[0], m[0], l[0], tiny); dl_hilo3_norm(mma::load_x2(xp + 8u), h[1], m[1], l[1], tiny); }
static __device__ __forceinline__ void fg_mx_load3_tiny(const mma::x_t* xp, u32 h[2], u32 m[2], u32 l[2]) { dl_hilo3_tiny(mma::load_x2(xp), h[0], m[0], l[0]); dl_hilo3_tiny(mma::load_x2(xp + 8u), h[1], m[1], l[1]); }
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
static __device__ __forceinline__ void fg_bf16_load_row_qp(
    const mma::x_t* xp, u32& ah0, u32& ah1, u32& al0, u32& al1) {
#if defined(X_BF16) || defined(X_F16)
    ah0 = *reinterpret_cast<const u32*>(xp);
    ah1 = *reinterpret_cast<const u32*>(xp + 2u);
#if !defined(X_F16)
    ah0 = mma::bf16x2_to_f16x2(ah0);
    ah1 = mma::bf16x2_to_f16x2(ah1);
#endif
    (void)al0;
    (void)al1;
#else
    dl_hilo2(mma::load_x2(xp), ah0, al0);
    dl_hilo2(mma::load_x2(xp + 2u), ah1, al1);
#endif
}
#endif

template <bool SPLIT>
static __device__ __forceinline__ void fg_bf16_coal16(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 w_stride, u32 x_rs, u32 o_rs, u32 r0, u32 mode, u32 ks,
    fg_bf16_coal_smem& sm) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 nb = (n + 15u) >> 4;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 4, chunks = k >> 8, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 k_begin = SPLIT ? (p * ch_per * 256u) : 0u, k_end = k_begin + ch_per * 256u;
    u32 r_base = warp << 2, w_off = warp << 5;
    const u16* wr = w + u64(n0 + r_base) * w_stride + (lane << 3);
    bool v0 = n0 + r_base < n, v1 = n0 + r_base + 1u < n;
    bool v2 = n0 + r_base + 2u < n, v3 = n0 + r_base + 3u < n;
    u64 pol = fg_evict_pol();
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    u32 qr = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    mma::Sm70Acc acc0_q, acc1_q;
    acc0_q.zero();
    acc1_q.zero();
#endif
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur0 = v0 ? matmul::ld_evict4(wr + k_begin, pol) : z4;
    uint4 cur1 = v1 ? matmul::ld_evict4(wr + w_stride + k_begin, pol) : z4;
    uint4 cur2 = v2 ? matmul::ld_evict4(wr + 2ull * w_stride + k_begin, pol) : z4;
    uint4 cur3 = v3 ? matmul::ld_evict4(wr + 3ull * w_stride + k_begin, pol) : z4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    u32 row0 = r0 + qr, row1 = r0 + qr + 8u;
#else
    u32 row0 = r0 + g, row1 = r0 + g + 8u;
#endif
    for (u32 k0 = k_begin; k0 < k_end; k0 += 256u) {
        if (k0 > k_begin) prim::block_sync();
        *reinterpret_cast<uint4*>(&sm.sw[r_base][lane << 2]) = dl_bf16_u4(cur0);
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 1u][lane << 2]) = dl_bf16_u4(cur1);
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 2u][lane << 2]) = dl_bf16_u4(cur2);
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 3u][lane << 2]) = dl_bf16_u4(cur3);
        prim::block_sync();
        if (k0 + 256u < k_end) {
            const u16* wn = wr + k0 + 256u;
            cur0 = v0 ? matmul::ld_evict4(wn, pol) : z4;
            cur1 = v1 ? matmul::ld_evict4(wn + w_stride, pol) : z4;
            cur2 = v2 ? matmul::ld_evict4(wn + 2ull * w_stride, pol) : z4;
            cur3 = v3 ? matmul::ld_evict4(wn + 3ull * w_stride, pol) : z4;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#pragma unroll
        for (u32 ki = 0u; ki < 4u; ki++) {
            u32 off = (ki << 3) + (qp << 1), k_col = k0 + (warp << 6) + (ki << 4) + (qp << 2);
            u32 qah[4] = {0u, 0u, 0u, 0u}, qal[4] = {0u, 0u, 0u, 0u};
            if (row0 < m) fg_bf16_load_row_qp(x + u64(row0) * x_rs + k_col, qah[0], qah[1], qal[0], qal[1]);
            if (row1 < m) fg_bf16_load_row_qp(x + u64(row1) * x_rs + k_col, qah[2], qah[3], qal[2], qal[3]);
            uint2 vb0 = *reinterpret_cast<const uint2*>(&sm.sw[qr][w_off + off]);
            uint2 vb1 = *reinterpret_cast<const uint2*>(&sm.sw[qr + 8u][w_off + off]);
            u32 qb0[2] = {vb0.x, vb0.y}, qb1[2] = {vb1.x, vb1.y};
            acc0_q.mma_qp(qah, qb0);
            acc1_q.mma_qp(qah, qb1);
#if !defined(X_BF16) && !defined(X_F16)
            acc0_q.mma_qp(qal, qb0);
            acc1_q.mma_qp(qal, qb1);
#endif
        }
#else
#pragma unroll
        for (u32 ki = 0u; ki < 4u; ki++) {
            u32 off = (ki << 3) + t, k_col = k0 + (warp << 6) + (ki << 4) + (t << 1);
            u32 ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
            if (row0 < m) fg_bf16_load_row(x + u64(row0) * x_rs + k_col, ah[0], ah[2], al[0], al[2]);
            if (row1 < m) fg_bf16_load_row(x + u64(row1) * x_rs + k_col, ah[1], ah[3], al[1], al[3]);
            u32 b0[2] = {sm.sw[g][w_off + off], sm.sw[g][w_off + off + 4u]};
            u32 b1[2] = {sm.sw[g + 8u][w_off + off], sm.sw[g + 8u][w_off + off + 4u]};
            matmul::mma_bf16(acc0, ah, b0);
            matmul::mma_bf16(acc1, ah, b1);
#if !defined(X_BF16) && !defined(X_F16)
            matmul::mma_bf16(acc0, al, b0);
            matmul::mma_bf16(acc1, al, b1);
#endif
        }
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    acc0_q.flush_store(acc0, lane);
    acc1_q.flush_store(acc1, lane);
#endif
    prim::block_sync();
    u32 c0 = t << 1;
    sm.red[warp][g][c0] = acc0[0]; sm.red[warp][g][c0 + 1u] = acc0[1];
    sm.red[warp][g][c0 + 8u] = acc1[0]; sm.red[warp][g][c0 + 9u] = acc1[1];
    if (r0 + 8u < m) {
        sm.red[warp][g + 8u][c0] = acc0[2]; sm.red[warp][g + 8u][c0 + 1u] = acc0[3];
        sm.red[warp][g + 8u][c0 + 8u] = acc1[2]; sm.red[warp][g + 8u][c0 + 9u] = acc1[3];
    }
    prim::block_sync();
    u32 col = threadIdx.x & 15u, tr0 = threadIdx.x >> 4;
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 tr = tr0 + (hi << 3);
        if (r0 + tr < m && n0 + col < n) {
            float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
            u64 off = u64(SPLIT ? (p * m + r0 + tr) : (r0 + tr)) * (SPLIT ? n : o_rs) + n0 + col;
            mma::store_y(out, off, SPLIT ? v : matmul::epilogue(v, other, off, n0 + col, mode));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void fg_mx64_cp16_ca(void* dst, const void* src, bool ok) {
    u32 a = static_cast<u32>(__cvta_generic_to_shared(dst)), bytes = ok ? 16u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
}

static __device__ __forceinline__ const u8* fg_mxfp8p_scales(const u8* w) {
    return w + 128u + __ldg(reinterpret_cast<const unsigned long long*>(w));
}

static __device__ __forceinline__ void fg_mx64_load_sw256(
    u32 (*sw_buf)[68], const u8* w, u32 n, u32 n0, u64 row_bytes, u32 ch, u32 tid) {
    u32 wr_row = tid >> 4u, wr_col = tid & 15u;
#if defined(MM_MX_PLANAR)
    // MXFP8P: `row_bytes` is k. Codes, then a scale chunk.
    const u8* sp = fg_mxfp8p_scales(w) + ((u64(ch) << 3u) & ~15ull);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 nr = wr_row + (i << 4u);
        bool ok = n0 + nr < n;
        const u8* p = w + 128u + u64(n0 + nr) * row_bytes + (u64(ch) << 8u) + (u64(wr_col) << 4u);
        fg_mx64_cp16_ca(&sw_buf[nr][wr_col << 2u], ok ? p : w, ok);
    }
    if (tid < 64u) {
        bool ok = n0 + tid < n;
        fg_mx64_cp16_ca(&sw_buf[tid][64u], ok ? (sp + u64(n0 + tid) * (row_bytes >> 5u)) : w, ok);
    }
#else
    u64 w_total = u64(n) * row_bytes, ch_off = u64(ch) * 264ull;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 nr = wr_row + (i << 4u); bool ok = n0 + nr < n;
        u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
        fg_mx64_cp16_ca(&sw_buf[nr][wr_col << 2u], ok ? (w + aligned + (u64(wr_col) << 4u)) : w, ok);
    }
    if (tid < 64u) {
        bool ok = n0 + tid < n; u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
        if (ok && aligned + 272ull > w_total) matmul::cp8(&sw_buf[tid][64u], w + aligned + 256u, true);
        else fg_mx64_cp16_ca(&sw_buf[tid][64u], ok ? (w + aligned + 256u) : w, ok);
    }
#endif
    matmul::cp_commit();
}
#endif

#if defined(TESSERA_MX_NATIVE)
union alignas(16) fg_mx64_smem {
    struct { u32 sw[2][64][36], sx[64][36], sxs[64]; } s128;
    struct { u32 sw[64][140], sx[64][36], sxs[64]; } s512;
};
struct alignas(16) fg_mx64_dbuf_smem { u32 sw[2][64][68], sx[2][64][36], sxs[2][64]; };

static __device__ __forceinline__ void fg_mx64_load_sw(
    u32 (*sw_buf)[36], const u8* w, u32 n, u32 n0, u64 row_bytes, u64 w_total,
    u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    u64 st_off = u64(st) * 132ull;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = wr_row + dr; u64 aligned = (u64(n0 + nr) * row_bytes + st_off) & ~15ull;
        matmul::cp16(&sw_buf[nr][wr_col << 2u], w + aligned + (wr_col << 4u), n0 + nr < n);
    }
    if (tid < 64u) {
        bool ok = n0 + tid < n; u64 aligned = (u64(n0 + tid) * row_bytes + st_off) & ~15ull;
        if (ok && aligned + 144ull > w_total) matmul::cp8(&sw_buf[tid][32u], w + aligned + 128u, true);
        else matmul::cp16(&sw_buf[tid][32u], w + aligned + 128u, ok);
    }
    matmul::cp_commit();
}

template <bool BRANCHLESS = false>
static __device__ __forceinline__ void fg_mx64_quant_x(
    u32 (*sx)[36], u32* sxs, const mma::x_t* x, u32 m, u32 k, u32 r0, u32 k_st, u32 tid) {
    u32 xr = tid >> 5u, qb = (tid >> 3u) & 3u, sub = tid & 7u;
    u32 xcol = (qb << 3u) + sub, k_col = k_st + (xcol << 2u);
    auto quant_vec = [&](u32 r, float4 v) {
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4u));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
        float inv;
        u32 e = mma::mx_scale(amax, inv);
        u16 p0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
        u16 p1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
        sx[r][xcol] = u32(p0) | (u32(p1) << 16u);
        if (sub == 0u) reinterpret_cast<u8*>(&sxs[r])[qb] = u8(e);
    };
    auto quant_half = [&](u32 base_dr) {
#pragma unroll
        for (u32 dr = 0u; dr < 32u; dr += 8u) {
            u32 r = base_dr + dr + xr;
            if constexpr (BRANCHLESS) {
                float4 v = (r0 + r < m) ? mma::load_x4(x + u64(r0 + r) * k + k_col)
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
                quant_vec(r, v);
            } else if (r0 + r < m) {
                quant_vec(r, mma::load_x4(x + u64(r0 + r) * k + k_col));
            } else {
                sx[r][xcol] = 0u;
                if (sub == 0u) reinterpret_cast<u8*>(&sxs[r])[qb] = 0u;
            }
        }
    };
    quant_half(0u);
    if (r0 + 32u < m) quant_half(32u);
}

static __device__ __forceinline__ void fg_mx64_quant_dbuf(
    u32 (*sx)[36], u32* sxs, const mma::x_t* x, u32 m, u32 k, u32 r0, u32 k_st, u32 tid) {
    fg_mx64_quant_x<true>(sx, sxs, x, m, k, r0, k_st, tid);
}
#else
struct alignas(16) fg_mx64_smem {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(X_BF16)
    u32 sw[2][64][68];
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sw[64][68];
#else
    u32 sw[64][72];
#endif
    u32 sxh[64][36];
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sxm[64][36];
#endif
#if !defined(X_BF16)
    u32 sxl[64][36];
#endif
};
#endif

template <u32 SH, u32 TH, bool HAS_BIAS>
static __device__ __forceinline__ void fg_splitk_reduce_tile(
    const float* part, u32* cnt, const mma::o_t* other, mma::y_t* out, u64 ob_base, u32 ob, u32 nb,
    u32 ks, u32 m, u32 n, u32 n0, u32 r0, u32 max_r, u32 mode, u32& is_last) {
    prim::block_sync();
    u32 cidx = blockIdx.y * nb + ob;
    if (threadIdx.x == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    u32 rows_t = (r0 < m) ? min(m - r0, max_r) : 0u;
    u64 p_stride = u64(m) << SH;
    constexpr u32 MASK = (1u << SH) - 1u;
    for (u32 idx = threadIdx.x; idx < (rows_t << SH); idx += TH) {
        u32 lr = idx >> SH, lc = idx & MASK;
        if (n0 + lc < n) {
            float v = 0.0f;
            const float* pb = part + ob_base + (u64(r0 + lr) << SH) + lc;
            for (u32 sp = 0u; sp < ks; sp++) v += __ldcg(pb + u64(sp) * p_stride);
            u64 off = u64(r0 + lr) * n + n0 + lc;
            mma::store_y(out, off, matmul::epilogue<HAS_BIAS>(v, other, off, n0 + lc, mode));
        }
    }
}

struct fg_mx_tile {
    u32 ob, p, n0, ch0, ch1;
    u64 row_bytes;
    bool k512;
};

template <u32 SH, bool SPLIT>
static __device__ __forceinline__ fg_mx_tile fg_mx_tile_init(u32 bx, u32 nb, u32 k, u32 ks) {
    u32 ob = SPLIT ? (bx % nb) : bx, p = SPLIT ? (bx / nb) : 0u;
    u32 chunks = k >> 8, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u;
    return {ob, p, ob << SH, ch0, ch0 + ch_per, u64(k >> 5) * 33ull,
            (k & 511u) == 0u && (ch_per & 1u) == 0u && (ch0 & 1u) == 0u};
}

template <bool SPLIT, bool FUSED>
static __device__ __forceinline__ void fg_r64_store(
    const float acc[4][4], const mma::o_t* other, mma::y_t* out, float* part, u32* cnt,
    u32 m, u32 n, u32 n0, u32 r0, u32 n_base, u32 m_base, u32 g, u32 t, u32 ob, u32 nb, u32 p,
    u32 ks, u32 mode, u32& is_last) {
    u32 col0 = n0 + n_base + g, col1 = col0 + 8u;
    if constexpr (SPLIT && FUSED) {
        u64 ob_base = u64(ob) * ks * (u64(m) << 6);
        u32 lc0 = n_base + g, lc1 = lc0 + 8u;
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 row0 = r0 + m_base + (ti << 3) + (t << 1);
            if (row0 < m) {
                u64 po0 = ob_base + (u64(p) * m + row0) * 64ull;
                if (col0 < n) part[po0 + lc0] = acc[ti][0];
                if (col1 < n) part[po0 + lc1] = acc[ti][2];
            }
            if (row0 + 1u < m) {
                u64 po1 = ob_base + (u64(p) * m + row0 + 1u) * 64ull;
                if (col0 < n) part[po1 + lc0] = acc[ti][1];
                if (col1 < n) part[po1 + lc1] = acc[ti][3];
            }
        }
        fg_splitk_reduce_tile<6u, 256u, true>(part, cnt, other, out, ob_base, ob, nb, ks, m, n, n0,
                                              r0, 64u, mode, is_last);
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 row0 = r0 + m_base + (ti << 3) + (t << 1);
            if (row0 < m) {
                u64 off0 = u64(SPLIT ? (p * m + row0) : row0) * n;
                if (col0 < n) mma::store_y(out, off0 + col0, SPLIT ? acc[ti][0] : matmul::epilogue(acc[ti][0], other, off0 + col0, col0, mode));
                if (col1 < n) mma::store_y(out, off0 + col1, SPLIT ? acc[ti][2] : matmul::epilogue(acc[ti][2], other, off0 + col1, col1, mode));
            }
            if (row0 + 1u < m) {
                u64 off1 = u64(SPLIT ? (p * m + row0 + 1u) : (row0 + 1u)) * n;
                if (col0 < n) mma::store_y(out, off1 + col0, SPLIT ? acc[ti][1] : matmul::epilogue(acc[ti][1], other, off1 + col0, col0, mode));
                if (col1 < n) mma::store_y(out, off1 + col1, SPLIT ? acc[ti][3] : matmul::epilogue(acc[ti][3], other, off1 + col1, col1, mode));
            }
        }
    }
}

struct fg_mx_pick { const u8* w; mma::y_t* y; u32 n, ob_base, p, ob_l; };

template <u32 SH, bool SPLIT>
static __device__ __forceinline__ fg_mx_pick fg_mx_pick_m2(const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1, u32 n0, u32 n1) {
    u32 nb0 = n0 >> SH, tot = nb0 + (n1 >> SH), p = SPLIT ? (blockIdx.x / tot) : 0u, bx = SPLIT ? (blockIdx.x % tot) : blockIdx.x;
    bool s1 = bx >= nb0; u32 ob_base = s1 ? nb0 : 0u;
    return {s1 ? w1 : w0, s1 ? y1 : y0, s1 ? n1 : n0, ob_base, p, bx - ob_base};
}

template <u32 SH, bool SPLIT>
static __device__ __forceinline__ fg_mx_pick fg_mx_pick_m3(const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1, mma::y_t* y2, u32 n0, u32 n1, u32 n2) {
    u32 nb0 = n0 >> SH, nb01 = nb0 + (n1 >> SH), tot = nb01 + (n2 >> SH), p = SPLIT ? (blockIdx.x / tot) : 0u, bx = SPLIT ? (blockIdx.x % tot) : blockIdx.x;
    u32 ob_base = (bx < nb0) ? 0u : (bx < nb01 ? nb0 : nb01);
    return {(bx < nb0) ? w0 : (bx < nb01 ? w1 : w2), (bx < nb0) ? y0 : (bx < nb01 ? y1 : y2), (bx < nb0) ? n0 : (bx < nb01 ? n1 : n2), ob_base, p, bx - ob_base};
}

template <bool EVICT>
static __device__ __forceinline__ void fg_mx64_load_s512(const u8* w, u32 n0, u32 n, u64 row_bytes, u64 off, u32 tid, u32 warp, u32 lane, u64 pol, uint4 (&cur)[8], uint4& tail) {
    u64 l16 = u64(lane) << 4u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 nr = warp + (i << 3u); const u8* p = w + u64(n0 + nr) * row_bytes + off + l16;
        cur[i] = (n0 + nr < n) ? (EVICT ? matmul::ld_evict4(p, pol) : matmul::ld_nc4(p)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64u && n0 + tid < n) {
        const u8* tp = w + u64(n0 + tid) * row_bytes + off + 512ull;
        tail = EVICT ? matmul::ld_evict4(tp, pol) : matmul::ld_nc4(tp);
    } else tail = make_uint4(0u, 0u, 0u, 0u);
}

template <u32 SW>
static __device__ __forceinline__ void fg_mx64_store_s512(u32 sw[64][SW], u32 tid, u32 warp, u32 lane, const uint4 (&cur)[8], uint4 tail) {
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) *reinterpret_cast<uint4*>(&sw[warp + (i << 3u)][lane << 2u]) = cur[i];
    if (tid < 64u) *reinterpret_cast<uint4*>(&sw[tid][128u]) = tail;
}

template <u32 NT>
static __device__ __forceinline__ void fg_mx_mma_blk(
    const u32* sw0, const u32* sw1, u32 b_off, u32 c_off, const mma::x_t* x, u32 m, u32 k, u32 r0,
    u32 k_col, u32 g, u32 t, u32 lane, float acc[NT][4]) {
    const u8* sb0 = reinterpret_cast<const u8*>(sw0);
    const u8* sb1 = reinterpret_cast<const u8*>(sw1);
#if defined(TESSERA_MX_NATIVE) && !defined(MM_MX_W8A16)
    u32 e0 = sb0[b_off], e1 = sb1[b_off];
    u32 sa = (lane & 1u) ? e1 : e0;
    u32 q_off = c_off + (t << 2);
    u32 a[4] = {matmul::unaligned_u32(sw0, q_off), matmul::unaligned_u32(sw1, q_off),
                matmul::unaligned_u32(sw0, q_off + 16u), matmul::unaligned_u32(sw1, q_off + 16u)};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3) + g;
        float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f}, amax;
#if defined(X_BF16)
        uint2 h0 = {0u, 0u}, h1 = {0u, 0u};
        if (tok < m) {
            const uint2* xp = reinterpret_cast<const uint2*>(x + u64(tok) * k + k_col);
            h0 = xp[0]; h1 = xp[4];
        }
        u32 mx0, mx1, mx;
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx0) : "r"(h0.x & 0x7FFF7FFFu), "r"(h0.y & 0x7FFF7FFFu));
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx1) : "r"(h1.x & 0x7FFF7FFFu), "r"(h1.y & 0x7FFF7FFFu));
        asm("max.bf16x2 %0, %1, %2;" : "=r"(mx) : "r"(mx0), "r"(mx1));
        amax = fmaxf(__uint_as_float(mx << 16u), __uint_as_float(mx & 0xFFFF0000u));
        v0[0] = __uint_as_float(h0.x << 16u); v0[1] = __uint_as_float(h0.x & 0xFFFF0000u);
        v0[2] = __uint_as_float(h0.y << 16u); v0[3] = __uint_as_float(h0.y & 0xFFFF0000u);
        v1[0] = __uint_as_float(h1.x << 16u); v1[1] = __uint_as_float(h1.x & 0xFFFF0000u);
        v1[2] = __uint_as_float(h1.y << 16u); v1[3] = __uint_as_float(h1.y & 0xFFFF0000u);
#else
        if (tok < m) {
            const mma::x_t* xp = x + u64(tok) * k + k_col;
            mma::load_x4(xp, v0); mma::load_x4(xp + 16u, v1);
        }
        amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3]))),
            fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
#endif
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u, 4));
        float inv; u32 sb = mma::mx_scale(amax, inv);
        u32 b[2] = {u32(mma::f2_e4m3x2(v0[0] * inv, v0[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v0[2] * inv, v0[3] * inv)) << 16u),
                    u32(mma::f2_e4m3x2(v1[0] * inv, v1[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v1[2] * inv, v1[3] * inv)) << 16u)};
        mma::mma_mx8(acc[ti], a, b, sa, sb);
    }
#else
    (void)lane;
    u32 e0 = sb0[b_off], e1 = sb1[b_off], k_base = k_col - (t << 2) + (t << 1), q0 = c_off + (t << 1), q1 = q0 + 16u;
#if FG_W8_PRESCALE
    constexpr float pre0 = 0.0f, pre1 = 0.0f, sc0 = 1.0f, sc1 = 1.0f;
#elif FG_E4M3_SPLIT
    float pre0, sc0, pre1, sc1; fg_e4m3_split(e0, pre0, sc0); fg_e4m3_split(e1, pre1, sc1);
#else
    float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 == 0xFFu ? 0x7FC00000u : (e0 << 23)));
    float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 == 0xFFu ? 0x7FC00000u : (e1 << 23)));
    u32 a0[4] = {fg_w8_unscaled(fg_u16_s(sw0, q0)), fg_w8_unscaled(fg_u16_s(sw1, q0)), fg_w8_unscaled(fg_u16_s(sw0, q0 + 8u)), fg_w8_unscaled(fg_u16_s(sw1, q0 + 8u))};
    u32 a1[4] = {fg_w8_unscaled(fg_u16_s(sw0, q1)), fg_w8_unscaled(fg_u16_s(sw1, q1)), fg_w8_unscaled(fg_u16_s(sw0, q1 + 8u)), fg_w8_unscaled(fg_u16_s(sw1, q1 + 8u))};
#endif
#if !defined(X_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a0[4], a1[4];
    if constexpr (NT > 1u) { fg_mx_a4(sw0, sw1, q0, e0, e1, pre0, pre1, false, a0); fg_mx_a4(sw0, sw1, q1, e0, e1, pre0, pre1, false, a1); }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3u) + g; bool tiny = false;
        auto mma3_k = [&](float dst[4], const u32 w[4], u32 ko, bool is_tiny) {
            u32 h[2] = {0u, 0u}, md[2] = {0u, 0u}, l[2] = {0u, 0u};
            if (tok < m) { const mma::x_t* xp = x + u64(tok) * k + k_base + ko; if (is_tiny) fg_mx_load3_tiny(xp, h, md, l); else fg_mx_load3_norm(xp, h, md, l, tiny); }
            dl_mma_bf16(dst, w, h); dl_mma_bf16(dst, w, md); dl_mma_bf16(dst, w, l);
        };
        auto blk_k = [&](float dst[4], bool scd, bool is_tiny) {
#pragma unroll 1
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 as[4]; fg_mx_a4(sw0, sw1, q0 + (ks << 4u), e0, e1, pre0, pre1, scd, as);
                mma3_k(dst, as, ks << 4u, is_tiny);
            }
        };
        float tmp[4]; u32 sd = dl_ovf_init(tmp, acc[ti], sc0, sc1);
        if constexpr (NT > 1u) { mma3_k(tmp, a0, 0u, false); mma3_k(tmp, a1, 16u, false); } else blk_k(tmp, false, false);
        u32 ov = dl_ovf_fold(acc[ti], tmp, sc0, sc1, sd);
        if (__any_sync(0xFFFFFFFFu, ov != 0u)) {
            tmp[0] = tmp[1] = tmp[2] = tmp[3] = 0.0f; blk_k(tmp, true, false);
            dl_ovf_fix(acc[ti], tmp, ov, dl_ovf_ps(e0, sc0), dl_ovf_ps(e1, sc1));
        }
        if (__any_sync(0xFFFFFFFFu, tiny)) {
            float s0 = sc0 * 5.421010862427522e-20f, s1 = sc1 * 5.421010862427522e-20f;
            u32 sdt = dl_ovf_init(tmp, acc[ti], s0, s1); blk_k(tmp, false, true);
            dl_ovf_fold<false>(acc[ti], tmp, s0, s1, sdt);
        }
    }
#else
#if FG_W8_PRESCALE || FG_E4M3_SPLIT
    u32 a0[4], a1[4]; fg_mx_a4(sw0, sw1, q0, e0, e1, pre0, pre1, false, a0); fg_mx_a4(sw0, sw1, q1, e0, e1, pre0, pre1, false, a1);
#endif
    u32 bh0_0[2] = {0u, 0u}, bh1_0[2] = {0u, 0u}, bl0_0[2] = {0u, 0u}, bl1_0[2] = {0u, 0u};
    // Avoid hoisted x registers so r32 has zero spills.
    if constexpr (NT < 4u) {
        if (r0 + g < m) {
            const mma::x_t* xp = x + u64(r0 + g) * k + k_base;
            fg_bf16_load_row(xp, bh0_0[0], bh0_0[1], bl0_0[0], bl0_0[1]);
            fg_bf16_load_row(xp + 16u, bh1_0[0], bh1_0[1], bl1_0[0], bl1_0[1]);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3u) + g, bh0[2] = {0u, 0u}, bh1[2] = {0u, 0u}, bl0[2] = {0u, 0u}, bl1[2] = {0u, 0u};
        if (NT < 4u && ti == 0u) {
            bh0[0] = bh0_0[0]; bh0[1] = bh0_0[1]; bh1[0] = bh1_0[0]; bh1[1] = bh1_0[1];
            bl0[0] = bl0_0[0]; bl0[1] = bl0_0[1]; bl1[0] = bl1_0[0]; bl1[1] = bl1_0[1];
        } else if (tok < m) {
            const mma::x_t* xp = x + u64(tok) * k + k_base;
            fg_bf16_load_row(xp, bh0[0], bh0[1], bl0[0], bl0[1]);
            fg_bf16_load_row(xp + 16u, bh1[0], bh1[1], bl1[0], bl1[1]);
        }
#if FG_W8_PRESCALE || FG_E4M3_SPLIT
        float tmp[4]; u32 sd = dl_ovf_init(tmp, acc[ti], sc0, sc1);
        dl_mma_bf16(tmp, a0, bh0); dl_mma_bf16(tmp, a1, bh1);
        u32 ov = dl_ovf_fold(acc[ti], tmp, sc0, sc1, sd);
        if (__any_sync(0xFFFFFFFFu, ov != 0u)) {
            tmp[0] = tmp[1] = tmp[2] = tmp[3] = 0.0f;
#pragma unroll 1
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 as[4]; fg_mx_a4(sw0, sw1, q0 + (ks << 4u), e0, e1, pre0, pre1, true, as);
                dl_mma_bf16(tmp, as, ks ? bh1 : bh0);
            }
            dl_ovf_fix(acc[ti], tmp, ov, dl_ovf_ps(e0, sc0), dl_ovf_ps(e1, sc1));
        }
#else
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        dl_mma_bf16(tmp, a0, bh0); dl_mma_bf16(tmp, a1, bh1);
#if !defined(X_BF16)
        dl_mma_bf16(tmp, a0, bl0); dl_mma_bf16(tmp, a1, bl1);
#endif
        acc[ti][0] = fmaf(sc0, tmp[0], acc[ti][0]); acc[ti][1] = fmaf(sc0, tmp[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc1, tmp[2], acc[ti][2]); acc[ti][3] = fmaf(sc1, tmp[3], acc[ti][3]);
#endif
    }
#endif
#endif
}

#endif

#if defined(TESSERA_HIP)

// Wave32 sum and BF16 dot helpers for HIP GEMV.
TESSERA_FN float wave_sum(float v) { return prim::wave_sum_f32(v); }

TESSERA_FN void unpack8_bf16(uint4 wv, float (&w)[8]) {
    w[0] = __uint_as_float(wv.x << 16u); w[1] = __uint_as_float(wv.x & 0xFFFF0000u);
    w[2] = __uint_as_float(wv.y << 16u); w[3] = __uint_as_float(wv.y & 0xFFFF0000u);
    w[4] = __uint_as_float(wv.z << 16u); w[5] = __uint_as_float(wv.z & 0xFFFF0000u);
    w[6] = __uint_as_float(wv.w << 16u); w[7] = __uint_as_float(wv.w & 0xFFFF0000u);
}

// Block element of nibble `n`. Q4_0 puts high nibbles last.
template <bool Q4_0>
TESSERA_FN constexpr u32 int4_elem(u32 n) { return Q4_0 ? ((n >> 1u) | ((n & 1u) << 4u)) : n; }

// Signed value of nibble `t` in `w`.
TESSERA_FN int int4_nib(u32 w, u32 t) { return int((w >> (4u * t)) & 15u) - 8; }

TESSERA_FN float fma8(float s, const float (&w)[8], float4 x0, float4 x1) {
    s = fmaf(w[0], x0.x, fmaf(w[1], x0.y, fmaf(w[2], x0.z, fmaf(w[3], x0.w, s))));
    return fmaf(w[4], x1.x, fmaf(w[5], x1.y, fmaf(w[6], x1.z, fmaf(w[7], x1.w, s))));
}

#endif
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

// ROCmFPX unsigned finite E4M3 scale and code decoders.
TESSERA_FN float rocmfpx_ue4m3(u32 e) {
    if (e > 0x7Eu) return 0.0f;
    u32 exp = e >> 3u, man = e & 7u;
    return exp == 0u ? float(man) * 0.0009765625f : __uint_as_float(((exp + 119u) << 23u) | (man << 20u));
}
TESSERA_FN int rocmfp4_code_i(u32 c) { u32 m = c & 7u; int v = int(m > 4u ? (m * 2u - 4u) : m); return (c & 8u) ? -v : v; }
TESSERA_FN int rocmfp2_code_i(u32 c) { u32 q = c & 3u; return (int(q & 2u) - 1) * (((q ^ (q >> 1u)) & 1u) ? 1 : 4); }

// Scalar activation or gated multiply epilogue for GEMV.
TESSERA_FN float dl_gemv_act(float v, u32 mode, float a, float b, const float* other, u32 row) {
    if (mode == 1u) return epi::silu(a * v);
    if (mode == 2u) return b / (1.0f + expf(-(a * v)));
    if (mode == 3u) return tanhf(a * v);
    if (mode == 4u) return (1.0f / (1.0f + expf(-v))) * other[row];
    if (mode == 5u) return tanhf(v) * other[row];
    if (mode == 6u) return epi::silu(v) * other[row];
    return v;
}

#endif
