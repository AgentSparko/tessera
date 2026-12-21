// Shared INT4 MXFP8 and WHT helpers for MLA.
#ifndef TESSERA_MLA_I4_CUH
#define TESSERA_MLA_I4_CUH

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_fp8(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, uint4 p[3]) {
    if (j != 0xFFFFFFFFu) {
        bool is_host = false;
        const u8* r = kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, u64(K_DIM), is_host);
        p[0] = *reinterpret_cast<const uint4*>(r + u64(l16) * 16ull);
        p[1] = *reinterpret_cast<const uint4*>(r + u64(l16 + 16u) * 16ull);
        if constexpr (K_DIM > 512u) if (l16 < 4u) p[2] = *reinterpret_cast<const uint4*>(r + u64(l16 + 32u) * 16ull);
    } else {
        p[0] = p[1] = p[2] = make_uint4(0u, 0u, 0u, 0u);
    }
}

struct mla_i4_pref {
    uint4 p0, p1;
    u16 scale;
};

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_i4_row(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, mla_i4_pref& s) {
    if (j != 0xFFFFFFFFu) {
        constexpr u64 ROW_BYTES = (K_DIM == 512u) ? 288ull : 416ull;
        bool is_host = false;
        const u8* r = kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, ROW_BYTES, is_host);
        s.p0 = __ldg(reinterpret_cast<const uint4*>(r + u64(l16) * 16ull));
        s.scale = __ldg(reinterpret_cast<const u16*>(r + 256ull + u64(l16) * 2ull));
        if constexpr (K_DIM > 512u) if (l16 < 8u) s.p1 = __ldg(reinterpret_cast<const uint4*>(r + 288ull + u64(l16) * 16ull));
    } else {
        s.p0 = s.p1 = make_uint4(0u, 0u, 0u, 0u);
        s.scale = 0u;
    }
}

struct mla_pref_state {
    uint4 p[3];
    u16 scale;
};

template <u32 KV_FMT, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_row(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, mla_pref_state& s) {
    if constexpr (KV_FMT == 0u) {
        mla_prefetch_fp8<K_DIM>(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, l16, s.p);
    } else {
        mla_i4_pref pf;
        mla_prefetch_i4_row<K_DIM>(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, l16, pf);
        s.p[0] = pf.p0; s.p[1] = pf.p1; s.scale = pf.scale;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ u16 h2_e4m3x2(u32 h2) {
    u16 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; mov.b16 %0, t;}" : "=h"(r) : "r"(h2));
    return r;
}

static __device__ __forceinline__ u32 unpack_i4_mx8(u32 w, u32 sc2, u32& hi_out) {
    u32 lo = w & 0x0F0F0F0Fu, hi = (w >> 4u) & 0x0F0F0F0Fu;
    u32 h01 = mla_prmt(lo, hi, 0xC480u) | 0x64006400u;
    u32 h23 = mla_prmt(lo, hi, 0xD591u) | 0x64006400u;
    u32 h45 = mla_prmt(lo, hi, 0xE6A2u) | 0x64006400u;
    u32 h67 = mla_prmt(lo, hi, 0xF7B3u) | 0x64006400u;
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h01) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h23) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h45) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h67) : "r"(0x64086408u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h01) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h23) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h45) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h67) : "r"(sc2));
    hi_out = u32(h2_e4m3x2(h45)) | (u32(h2_e4m3x2(h67)) << 16u);
    return u32(h2_e4m3x2(h01)) | (u32(h2_e4m3x2(h23)) << 16u);
}

static __device__ __forceinline__ void stage_rope_mx8(
    uint4 p1, u32 r, u32 l16, u8 (*rope_dst)[64], u8 (*rope_sc)[2]) {
    if (l16 < 8u) {
        float4 a = make_float4(__uint_as_float((p1.x & 0xFFFFu) << 16u), __uint_as_float(p1.x & 0xFFFF0000u),
                               __uint_as_float((p1.y & 0xFFFFu) << 16u), __uint_as_float(p1.y & 0xFFFF0000u));
        float4 b = make_float4(__uint_as_float((p1.z & 0xFFFFu) << 16u), __uint_as_float(p1.z & 0xFFFF0000u),
                               __uint_as_float((p1.w & 0xFFFFu) << 16u), __uint_as_float(p1.w & 0xFFFF0000u));
        float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0x00FF00FFu, mx, 1u, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0x00FF00FFu, mx, 2u, 4));
        float inv;
        u32 sc = mma::mx_scale(mx, inv);
        *reinterpret_cast<uint2*>(&rope_dst[r][l16 << 3u]) = make_uint2(mla_pack4_fp8(a, inv), mla_pack4_fp8(b, inv));
        if ((l16 & 3u) == 0u) rope_sc[r][l16 >> 2u] = u8(sc);
    }
}

static __device__ __forceinline__ float mla_i4_tile_scale(
    u32* nope_max, u8* nope_sc, u32 r16, u32 l16, u32 lane, u32 amax16) {
    amax16 = max(amax16, __shfl_xor_sync(0xFFFFFFFFu, amax16, 16u));
    if (lane < 16u) atomicMax(&nope_max[l16], amax16);
    prim::block_sync();
    float inv;
    u32 sc = mma::mx_scale(8.0f * attn_f16_to_f32(u16(nope_max[l16])), inv);
    if (r16 == 0u) nope_sc[l16] = u8(sc);
    return inv;
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_i4_unpack_vals(
    u8 (*nope_dst)[512], u8 (*rope_dst)[64], u8 (*rope_sc)[2], u32 r, u32 l16,
    uint4 p0, uint4 p1, u16 scale, float inv) {
    float sc = attn_f16_to_f32(scale) * inv;
    u32 sc2 = mma::f32x2_to_f16x2(sc, sc), ch0 = l16 << 1u, hi0, hi1;
    u32 lo0 = unpack_i4_mx8(p0.x, sc2, hi0), lo1 = unpack_i4_mx8(p0.y, sc2, hi1);
    *reinterpret_cast<uint4*>(&nope_dst[r][(ch0 ^ (r & 7u)) << 4u]) = make_uint4(lo0, hi0, lo1, hi1);
    lo0 = unpack_i4_mx8(p0.z, sc2, hi0); lo1 = unpack_i4_mx8(p0.w, sc2, hi1);
    *reinterpret_cast<uint4*>(&nope_dst[r][((ch0 | 1u) ^ (r & 7u)) << 4u]) = make_uint4(lo0, hi0, lo1, hi1);
    if constexpr (K_DIM > 512u) stage_rope_mx8(p1, r, l16, rope_dst, rope_sc);
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_i4_unpack_row(
    u8 (*nope_dst)[512], u8 (*rope_dst)[64], u8 (*rope_sc)[2], u32 r, u32 l16,
    const mla_pref_state& pf, float inv) {
    mla_i4_unpack_vals<K_DIM>(nope_dst, rope_dst, rope_sc, r, l16, pf.p[0], pf.p[1], pf.scale, inv);
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_mx8_load_q_rot(
    const mla_args& a, u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 lane, u32 (*qt)[4], u32* q_sc_t) {
    bool ok0 = h0 + g < a.heads, ok8 = h0 + g + 8u < a.heads;
    u64 n_off = u64(row) * a.q_nope_rs + u64(h0 + g) * a.q_nope_hs;
    u64 r_off = u64(row) * a.q_rope_rs + u64(h0 + g) * a.q_rope_hs + a.q_rope_off;
    const mma::x_t *q0 = ok0 ? (a.q + n_off) : nullptr, *q8 = ok8 ? (a.q + n_off + u64(8u) * a.q_nope_hs) : nullptr;
    const mma::x_t *qr0 = ok0 ? (a.q_rope + r_off) : nullptr, *qr8 = ok8 ? (a.q_rope + r_off + u64(8u) * a.q_rope_hs) : nullptr;
    auto pack_mx = [&](u32 s, float4 a0, float4 b0, u32 c0, u32 c1, bool pick) {
        float inv; u32 sc = mla_max4_scale(a0, b0, inv);
        if (pick) q_sc_t[s] = sc;
        qt[s][c0] = mla_pack4_fp8(a0, inv); qt[s][c1] = mla_pack4_fp8(b0, inv);
    };
    auto load_mx = [&](bool ok, const mma::x_t* qp, u32 c0, u32 c1, bool pick) {
        float v[8][4]; mma::wht_q4_load(ok, qp, wl, t, v);
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            pack_mx(s, make_float4(v[s * 2u][0], v[s * 2u][1], v[s * 2u][2], v[s * 2u][3]),
                    make_float4(v[s * 2u + 1u][0], v[s * 2u + 1u][1], v[s * 2u + 1u][2], v[s * 2u + 1u][3]), c0, c1, pick);
        }
    };
    load_mx(ok0, q0, 0u, 2u, (lane & 1u) == 0u); load_mx(ok8, q8, 1u, 3u, (lane & 1u) != 0u);
    if constexpr (K_DIM > 512u) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f), a0 = z, b0 = z, a1 = z, b1 = z; u32 off = wl * 32u + (t << 2);
        if (wl < 2u && ok0) { a0 = mma::load_x4(qr0 + off); b0 = mma::load_x4(qr0 + off + 16u); }
        if (wl < 2u && ok8) { a1 = mma::load_x4(qr8 + off); b1 = mma::load_x4(qr8 + off + 16u); }
        pack_mx(4u, a0, b0, 0u, 2u, (lane & 1u) == 0u); pack_mx(4u, a1, b1, 1u, 3u, (lane & 1u) != 0u);
    }
}

static __device__ __forceinline__ void mla64_mx8_wht_store_o(
    const mla_args& a, const float o[16][4], float* scratch, const float* l_ptr,
    u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 tid) {
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 head = g + (hi << 3u);
        if (h0 + head >= a.heads) continue;
        float sc = (l_ptr[head] > 0.0f) ? (1.0f / l_ptr[head]) : 0.0f;
        float v[4][4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 n0 = k << 1u;
            v[k][0] = o[n0][hi * 2u]; v[k][1] = o[n0 + 1u][hi * 2u];
            v[k][2] = o[n0][hi * 2u + 1u]; v[k][3] = o[n0 + 1u][hi * 2u + 1u];
        }
        mma::wht64_o4(v, t, sc);
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            scratch[(k * 4u + 0u) * 512u + tid] = v[k][0]; scratch[(k * 4u + 1u) * 512u + tid] = v[k][1];
            scratch[(k * 4u + 2u) * 512u + tid] = v[k][2]; scratch[(k * 4u + 3u) * 512u + tid] = v[k][3];
            u32 n1 = 8u + (k << 1u);
            v[k][0] = o[n1][hi * 2u]; v[k][1] = o[n1 + 1u][hi * 2u];
            v[k][2] = o[n1][hi * 2u + 1u]; v[k][3] = o[n1 + 1u][hi * 2u + 1u];
        }
        mma::wht64_o4(v, t, sc);
        mma::y_t* pg = a.part + u64(row * a.heads + h0 + head) * 512ull;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 off = (wl << 7u) + (k << 4u) + (t << 2u);
            float l0 = scratch[(k * 4u + 0u) * 512u + tid], l1 = scratch[(k * 4u + 1u) * 512u + tid];
            float l2 = scratch[(k * 4u + 2u) * 512u + tid], l3 = scratch[(k * 4u + 3u) * 512u + tid];
            mma::store_y4(pg + off, make_float4(l0 + v[k][0], l1 + v[k][1], l2 + v[k][2], l3 + v[k][3]));
            mma::store_y4(pg + off + 64u, make_float4(l0 - v[k][0], l1 - v[k][1], l2 - v[k][2], l3 - v[k][3]));
        }
    }
}
#endif

#endif
