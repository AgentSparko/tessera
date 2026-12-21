// Async copy, bias, epilogue and swizzle helpers for matmul tiles.

#ifndef TESSERA_CAP_MATMUL
#error "import <tessera/1/matmul>"
#endif

#ifndef TESSERA_MATMUL_H
#define TESSERA_MATMUL_H

namespace tessera {
namespace matmul {

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN void cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
// CUDA 13 ptxas miscompiles L2::cache_hint LDGSTS on sm_90+.
#if __CUDA_ARCH__ < 900
TESSERA_FN u64 evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64 pol) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(gmem), "l"(pol));
    } else {
        *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
    }
}
#else
TESSERA_FN u64 evict_pol() { return 0ull; }
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64) { cp16(smem, gmem, pred); }
#endif
TESSERA_FN void cp8(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint2*>(smem) = make_uint2(0u, 0u);
}
TESSERA_FN void cp16_bf16(void* smem, const void* gmem, bool pred) { cp16(smem, gmem, pred); }
TESSERA_FN void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <u32 N> TESSERA_FN void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
TESSERA_FN void cp_wait1() { cp_wait<1u>(); }
TESSERA_FN void cp_wait0() { cp_wait<0u>(); }
#else
TESSERA_FN u64 evict_pol() { return 0ull; }
TESSERA_FN void cp16(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
}
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64) { cp16(smem, gmem, pred); }
TESSERA_FN void cp8(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint2*>(smem) = pred ? *reinterpret_cast<const uint2*>(gmem) : make_uint2(0u, 0u);
}
TESSERA_FN void cp16_bf16(void* smem, const void* gmem, bool pred) {
    uint4 v = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(smem) = make_uint4(
        mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y),
        mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
}
TESSERA_FN void cp_commit() {}
template <u32 N> TESSERA_FN void cp_wait() {}
TESSERA_FN void cp_wait1() {}
TESSERA_FN void cp_wait0() {}
#endif

TESSERA_FN float load_b1(const u8* p, u32 col, bool bf16) {
    return bf16 ? __uint_as_float(u32(reinterpret_cast<const u16*>(p)[col]) << 16u)
                : reinterpret_cast<const float*>(p)[col];
}
TESSERA_FN void load_b4(const u8* p, u32 col, bool bf16, float b[4]) {
    if (bf16) {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + col);
        b[0] = __uint_as_float(w.x << 16u); b[1] = __uint_as_float(w.x & 0xFFFF0000u);
        b[2] = __uint_as_float(w.y << 16u); b[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        mma::load4(reinterpret_cast<const float*>(p) + col, b);
    }
}

// Without `ALL_CODES`, `mode` is plain and skips GELU and bias-add.
template <bool ALL_CODES = true>
TESSERA_FN float epilogue(float v, const mma::o_t* other, u64 off,
                                                    u32 col, u32 mode, const u8* bias_p = nullptr) {
    u32 code = ALL_CODES ? epi::code(mode) : mode;
    if (!ALL_CODES && ((code >= EPI_GELU_TANH && code <= EPI_BIAS_ADD) || code == EPI_BIAS_SILU)) {
        return v;
    }
    if (code == EPI_BIAS_ADD) {
        float b1 = load_b1(bias_p, col, epi::bias_bf16(mode));
        v = epi::col_scale(mode) ? (v * b1) : (v + b1);
    }
    float o = 0.0f;
    if (epi::per_out(code)) o = mma::load_o(other, off);
    else if (epi::per_col(code)) o = mma::load_o(other, col);
    return epi::apply(v, code, o);
}

// Bias and residual add before `v` for EPI_BIAS_ADD.
TESSERA_FN void apply_epi4(const mma::o_t* other, u64 off,
                                                     const float b[4], float v[4], u32 mode) {
    u32 code = epi::code(mode);
    float o[4] = {b[0], b[1], b[2], b[3]};
    if (epi::per_out(code)) {
        mma::load_o4(other + off, o);
        if (code == EPI_BIAS_ADD) {
            if (epi::col_scale(mode)) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[i] *= b[i];
            } else {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) o[i] = b[i] + o[i];
            }
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = epi::apply(v[i], code, o[i]);
}

// A raw MXINT8 stage row: five aligned 8-byte words.
constexpr u32 MX8_ROW_W = 10u;

// Eight int8 codes under E8M0 `eb` as MMA halves.
TESSERA_FN uint4 mx8_bf16x8(u32 eb, u32 lo, u32 hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23u));
    float4 a = prim::from_i8x4(lo), b = prim::from_i8x4(hi);
    return make_uint4(prim::to_fp16x2(a.x * sc, a.y * sc), prim::to_fp16x2(a.z * sc, a.w * sc),
                      prim::to_fp16x2(b.x * sc, b.y * sc), prim::to_fp16x2(b.z * sc, b.w * sc));
#else
    if (eb > 231u) {
        float sc = __uint_as_float(eb << 23u);
        float4 a = prim::from_i8x4(lo), b = prim::from_i8x4(hi);
        return make_uint4(mma::f32x2_to_bf16x2(a.x * sc, a.y * sc), mma::f32x2_to_bf16x2(a.z * sc, a.w * sc),
                          mma::f32x2_to_bf16x2(b.x * sc, b.y * sc), mma::f32x2_to_bf16x2(b.z * sc, b.w * sc));
    }
    // Under 2^(23+e) a byte counts units of 2^e.
    u32 mg = (eb + 23u) << 23u;
    float bias = __uint_as_float(mg | 0x80u);
    lo ^= 0x80808080u; hi ^= 0x80808080u;
    auto pair = [&](u32 v, u32 s0, u32 s1) {
        float f0 = __uint_as_float(__byte_perm(v, mg, s0)) - bias;
        float f1 = __uint_as_float(__byte_perm(v, mg, s1)) - bias;
        // Exact values: the high halves are the BF16 bits.
        return __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
    };
    return make_uint4(pair(lo, 0x7650u, 0x7651u), pair(lo, 0x7652u, 0x7653u),
                      pair(hi, 0x7650u, 0x7651u), pair(hi, 0x7652u, 0x7653u));
#endif
}

// Copies step `si` of `ROWS` 8-byte aligned rows into `raw`.
template <u32 ROWS, u32 THREADS>
TESSERA_FN void mx8_stage(u32 (*raw)[MX8_ROW_W], const u8* w, u32 row0, u32 n, u64 row_bytes,
                          u32 si, u32 steps, u32 tid) {
    u32 off = si & 7u;
    for (u32 i = tid; i < ROWS * 5u; i += THREADS) {
        u32 r = i / 5u, c = i - r * 5u;
        bool ok = row0 + r < n;
        const u8* src = w + u64(row0 + r) * row_bytes + u64(si) * 33ull - off + (c << 3u);
        if (c == 4u && ok && row0 + r + 1u == n && si + 1u == steps && off < 7u) {
            // The matrix's last block: read only its own bytes.
            u8* d = reinterpret_cast<u8*>(&raw[r][8u]);
            for (u32 b = 0u; b < 8u; b++) d[b] = b <= off ? src[b] : u8(0u);
        } else {
            cp8(&raw[r][c << 1u], ok ? src : w, ok);
        }
    }
}

// Widens half `half` of `raw_row` into BF16 row `r`.
TESSERA_FN void mx8_widen(const u32* raw_row, u32* sw_row, u32 r, u32 si, u32 half) {
    u32 at = si & 7u, o = at + 1u + (half << 4u), sh = (o & 3u) << 3u, wi = o >> 2u;
    u32 e = (raw_row[at >> 2u] >> ((at & 3u) << 3u)) & 0xFFu;
    u32 v0 = raw_row[wi], v1 = raw_row[wi + 1u], v2 = raw_row[wi + 2u], v3 = raw_row[wi + 3u];
    u32 v4 = sh != 0u ? raw_row[wi + 4u] : 0u;
    uint4 a = mx8_bf16x8(e, __funnelshift_r(v0, v1, sh), __funnelshift_r(v1, v2, sh));
    uint4 b = mx8_bf16x8(e, __funnelshift_r(v2, v3, sh), __funnelshift_r(v3, v4, sh));
    u32 sw = (r >> 1u) & 3u;
    *reinterpret_cast<uint4*>(&sw_row[((half << 1u) ^ sw) << 2u]) = a;
    *reinterpret_cast<uint4*>(&sw_row[(((half << 1u) | 1u) ^ sw) << 2u]) = b;
}

TESSERA_FN void swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx,
                                                  u32& by, u32 sw = 8u) {
    u32 lin = by_in * nb + ob_in, grp_sz = sw * mb;
    u32 gid = lin / grp_sz, rem = lin - gid * grp_sz;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
}

TESSERA_FN float warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

TESSERA_FN uint4 ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

TESSERA_FN uint2 ld_nc2(const void* p) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

TESSERA_FN uint4 ld_evict4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_nc4(p);
#endif
}

TESSERA_FN u32 unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2;
    u32 sh = (byte_off & 3u) << 3;
    if (sh == 0u) return s[w];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}

// MXFP8 `m16n8k32` A fragment, shifted `SH` bits.
template <u32 SH> TESSERA_FN void mx8_load_fa(const u32* sw0, const u32* sw1, u32 w0, u32 (&fa)[4]) {
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}

template <u32 KS> TESSERA_FN u32 swiz(u32 r, u32 c) {
    return (c ^ (KS == 32u ? (r & 7u) : ((r >> 1u) & 3u))) << 2u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Stores row values at `col` as the MXFP8 prep would.
TESSERA_FN void mx8_store8(void* xq, u32 m, u32 k, u32 row, u32 col, bool live, float4 a, float4 b) {
    u32 e, r = row & 127u;
    uint2 q = mma::mx8_quant8(a, b, e);
    u32 sc = mma::pack_sc4<4u>(e);
    if (!live) return;
    u32* tile = static_cast<u32*>(xq) + (u64(row >> 7u) * (k >> 6u) + (col >> 6u)) * 2048ull;
    *reinterpret_cast<uint2*>(tile + (r << 4u) + swiz<16u>(r, (col >> 4u) & 3u) + ((col >> 2u) & 2u)) = q;
    u32* xs = reinterpret_cast<u32*>(static_cast<u8*>(xq) + (u64((m + 127u) >> 7u) << 7u) * k);
    if ((col & 127u) == 0u) xs[(u64(row >> 7u) * (k >> 7u) + (col >> 7u)) * 128ull + r] = sc;
}
#endif

TESSERA_FN void mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

TESSERA_FN void mma_half(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(W_F16)
    mma::mma_m16n8k16(d, a, b);
#else
    mma::mma_staged_m16n8k16(d, a, b);
#endif
}

TESSERA_FN uint4 pk8_f32(float4 a, float4 b) {
#if defined(W_F16)
    return make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                      mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return make_uint4(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
                      mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
#else
    return make_uint4(prim::to_fp16x2(a.x, a.y), prim::to_fp16x2(a.z, a.w),
                      prim::to_fp16x2(b.x, b.y), prim::to_fp16x2(b.z, b.w));
#endif
}

template <u32 KS_N, u32 NI, u32 KS, typename Acc>
TESSERA_FN void mma_stage(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, Acc& acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    mma::sm70_swiz_mma<KS_N, NI, KS>(sx, sw, mb, nb, lane, acc);
#else
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 k = 0u; k < KS_N; k++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = mb + (q << 4u) + lbr, t[4];
            mma::ldmatrix_x4(t, &sx[br][swiz<KS>(br, (k << 1u) | lbh)]);
            b[q << 1u][0] = t[0]; b[q << 1u][1] = t[1]; b[(q << 1u) + 1u][0] = t[2]; b[(q << 1u) + 1u][1] = t[3];
        }
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 ar = nb + (ni << 4u) + lar, a[4];
            mma::ldmatrix_x4(a, &sw[ar][swiz<KS>(ar, (k << 1u) | lah)]);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) mma_half(acc[ni][mi], a, b[mi]);
        }
    }
#endif
}

template <u32 NI, u32 OS>
TESSERA_FN void stage_out(
    float (&sm)[64][OS], const float acc[NI][4][4], u32 ro, u32 nb, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            sm[r][c0] = acc[ni][mi][0]; sm[r][c1] = acc[ni][mi][2];
            sm[r + 1u][c0] = acc[ni][mi][1]; sm[r + 1u][c1] = acc[ni][mi][3];
        }
    }
}

template <u32 SH, u32 OS, bool SPLIT, bool STORE_CS = true>
TESSERA_FN void drain_out(
    const float (&sm)[64][OS], const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 br, u32 n0, u32 m, u32 n, u32 mode, u32 p, u32 tid) {
    u32 sr = tid >> SH, sc4 = (tid & ((1u << SH) - 1u)) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += (256u >> SH)) {
        u32 row = br + sr + dr;
        if (row >= m || col >= n) continue;
        float4 v = *reinterpret_cast<const float4*>(&sm[sr + dr][sc4]);
        float vals[4] = {v.x, v.y, v.z, v.w};
        u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
        if (vec4 && col + 3u < n) {
#if defined(MM_ROW_SCALE_ADD)
            if (!SPLIT) {
                float s = load_b1(bias_p, row, epi::bias_bf16(mode)), o[4];
                mma::load_o4(other + off, o);
                for (u32 j = 0u; j < 4u; j++) vals[j] = vals[j] * s + o[j];
            }
#else
            if (!SPLIT && mode != 0u) {
                u32 code = epi::code(mode); float b[4] = {0, 0, 0, 0};
                if (code == EPI_BIAS_ADD) load_b4(bias_p, col, epi::bias_bf16(mode), b);
                else if (epi::per_col(code)) mma::load_o4(other + col, b);
                apply_epi4(other, off, b, vals, mode);
            }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (STORE_CS) {
#if defined(Y_BF16)
                u32 lo = mma::f32x2_to_bf16x2(vals[0], vals[1]), hi = mma::f32x2_to_bf16x2(vals[2], vals[3]);
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(out + off), "r"(lo), "r"(hi));
#elif defined(Y_F16)
                u32 lo = mma::f32x2_to_f16x2(vals[0], vals[1]), hi = mma::f32x2_to_f16x2(vals[2], vals[3]);
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(out + off), "r"(lo), "r"(hi));
#else
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + off), "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]));
#endif
            } else {
                mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
            }
#else
            mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
#endif
        } else {
#if defined(MM_ROW_SCALE_ADD)
            float s = SPLIT ? 1.0f : load_b1(bias_p, row, epi::bias_bf16(mode));
            for (u32 j = 0u; j < 4u; j++) if (col + j < n) mma::store_y(out, off + j, SPLIT ? vals[j] : (vals[j] * s + mma::load_o(other, off + j)));
#else
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) if (col + j < n)
                mma::store_y(out, off + j, SPLIT ? vals[j] : epilogue(vals[j], other, off + j, col + j, mode, bias_p));
#endif
        }
    }
}

// MXINT8 tile stages: raw blocks, then `x`, per `BM` rows.
template <u32 BM>
union alignas(16) mx8_smem {
    struct { u32 raw[BM == 64u ? 4u : 3u][128][MX8_ROW_W]; u32 sw[128][16]; u32 sx[BM == 64u ? 4u : 3u][BM][16]; } k;
    float out[64][132];
};

// MXINT8 weights widened to BF16 tiles: `BM`x128, 32-wide steps.
template <u32 BM, bool SPLIT>
TESSERA_FN void mx8_tile(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, mx8_smem<BM>& sm) {
    constexpr u32 S = BM == 64u ? 4u : 3u, MH = BM >> 6u, MSH = BM == 64u ? 6u : 7u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, nb = (n + 127u) >> 7u, mb = (m + BM - 1u) >> MSH;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob >= nb || p >= ks || blockIdx.y >= mb) return;
    u32 bx = ob, by = blockIdx.y; if constexpr (!SPLIT) swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << 7u, r0 = by << MSH, n_base = (warp & 3u) << 5u, m_base = (warp >> 2u) * (BM >> 1u);
    u32 steps = (k + 31u) >> 5u, sp = SPLIT ? ((steps + ks - 1u) / ks) : steps;
    u32 s0 = SPLIT ? (p * sp) : 0u, s1 = SPLIT ? min(steps, s0 + sp) : steps;
    u64 row_bytes = u64(k >> 5u) * 33ull;
    u32 tr = tid >> 2u, tc = tid & 3u, tsw = swiz<16u>(tr, tc);
    float acc[MH][2][4][4] = {};
    auto issue = [&](u32 st, u32 si) {
        mx8_stage<128u, 256u>(sm.k.raw[st], w, n0, n, row_bytes, si, steps, tid);
#if defined(X_BF16) || defined(X_F16)
        for (u32 h = 0u; h < MH; h++) {
            u32 r = tr + (h << 6u);
#if defined(X_F16)
            cp16(&sm.k.sx[st][r][tsw], x + u64(r0 + r) * k + (si << 5u) + (tc << 3u), r0 + r < m);
#else
            cp16_bf16(&sm.k.sx[st][r][tsw], x + u64(r0 + r) * k + (si << 5u) + (tc << 3u), r0 + r < m);
#endif
        }
#endif
        cp_commit();
    };
#if !defined(X_BF16) && !defined(X_F16)
    float4 xv[MH][2];
    auto x_load = [&](u32 si) {
        for (u32 h = 0u; h < MH; h++) {
            u32 r = tr + (h << 6u);
            xv[h][0] = xv[h][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r0 + r < m && si < s1) {
                const float* xp = x + u64(r0 + r) * k + (si << 5u) + (tc << 3u);
                xv[h][0] = *reinterpret_cast<const float4*>(xp);
                xv[h][1] = *reinterpret_cast<const float4*>(xp + 4u);
            }
        }
    };
    auto x_store = [&](u32 st) {
        for (u32 h = 0u; h < MH; h++) {
            *reinterpret_cast<uint4*>(&sm.k.sx[st][tr + (h << 6u)][tsw]) = pk8_f32(xv[h][0], xv[h][1]);
        }
    };
#endif
    // Each thread widens half of row `cr`.
    u32 cr = tid >> 1u, ch = tid & 1u;
#pragma unroll
    for (u32 pr = 0u; pr + 1u < S; pr++) {
        if (s0 + pr < s1) {
            issue(pr, s0 + pr);
#if !defined(X_BF16) && !defined(X_F16)
            x_load(s0 + pr); x_store(pr);
#endif
        } else {
            cp_commit();
        }
    }
    u32 st = 0u, ns = S - 1u;
#pragma unroll 1
    for (u32 s = s0; s < s1; s++) {
        u32 nxt = s + S - 1u;
        bool hn = nxt < s1;
        cp_wait<S - 2u>();
        prim::block_sync();
        mx8_widen(sm.k.raw[st][cr], sm.k.sw[cr], cr, s, ch);
        prim::block_sync();
        if (hn) issue(ns, nxt); else cp_commit();
#if !defined(X_BF16) && !defined(X_F16)
        x_load(nxt);
#endif
#pragma unroll
        for (u32 h = 0u; h < MH; h++)
            mma_stage<2u, 2u, 16u>(sm.k.sx[st], sm.k.sw, m_base + (h << 5u), n_base, lane, acc[h]);
#if !defined(X_BF16) && !defined(X_F16)
        if (hn) x_store(ns);
#endif
        st = (st + 1u == S) ? 0u : (st + 1u); ns = (ns + 1u == S) ? 0u : (ns + 1u);
    }
    cp_wait0();
    // 64 output rows per pass through `out`.
#pragma unroll 1
    for (u32 pass = 0u; pass < MH; pass++) {
        prim::block_sync();
        if ((m_base >> 6u) == pass)
            for (u32 h = 0u; h < MH; h++) stage_out<2u, 132u>(sm.out, acc[h], (m_base & 63u) + (h << 5u), n_base, lane);
        prim::block_sync();
        drain_out<5u, 132u, SPLIT>(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, p, tid);
    }
}

#endif

}  // namespace matmul
}  // namespace tessera

#endif  // TESSERA_MATMUL_H
