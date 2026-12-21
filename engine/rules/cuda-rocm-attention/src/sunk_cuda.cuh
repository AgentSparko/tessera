// Shared helpers for CUDA BF16 and FP8 ragged prefill.
#include <tessera/1/core>
#include <tessera/1/mma>
using namespace tessera;
#if defined(TESSERA_CUDA)
namespace {
constexpr u32 CS_WARPS = 4u, CS_BQ = CS_WARPS * 16u, CS_THREADS = CS_WARPS * 32u;
#ifdef CS_NO_REL
constexpr bool CS_HAS_REL = false;
#else
constexpr bool CS_HAS_REL = true;
#endif
template <u32 D, bool USE_FP8>
constexpr u32 CS_BK_V = (D >= 256u) ? (USE_FP8 ? 64u : 16u) : 64u;
constexpr u32 CS_RD = 16u, CS_NONE = 0xffffffffu;
constexpr float CS_FLOOR = -1e30f, CS_CUT = -1e20f, CS_LOG2E = 1.4426950408889634f;
// Native QMMA FP8 exists on sm_89 and sm_120+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
constexpr bool CS_HAVE_FP8 = true;
#ifndef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 3
#endif
#else
constexpr bool CS_HAVE_FP8 = false;
#ifndef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 2
#elif CS_FP8_MIN_BLOCKS > 2
#undef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 2
#endif
#endif
#ifndef CS_MIN_BLOCKS
#define CS_MIN_BLOCKS 2
#endif
// D=256 native FP8 matches sm_120+ mxfp8_tile.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
constexpr bool CS_HAVE_FP8_256 = true;
#else
constexpr bool CS_HAVE_FP8_256 = false;
#endif
template <bool FP8> struct CsKvElem { using type = u16; };
template <> struct CsKvElem<true> { using type = u8; };
TESSERA_FN float cs_exp2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
TESSERA_FN u32 cs_pack_bf16(float lo, float hi) { return mma::f32x2_to_bf16x2(lo, hi); }
TESSERA_FN u32 cs_pack_mma(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}
TESSERA_FN float2 cs_load_q2(const float* p) { return *reinterpret_cast<const float2*>(p); }
TESSERA_FN float2 cs_load_q2(const u16* p) { u32 h = *reinterpret_cast<const u32*>(p); return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xffff0000u)); }
TESSERA_FN float4 cs_load_q4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN float4 cs_load_q4(const u16* p) { uint2 h = *reinterpret_cast<const uint2*>(p); return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xffff0000u), __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xffff0000u)); }
TESSERA_FN void cs_store_out2(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
TESSERA_FN void cs_store_out2(u16* p, float a, float b) { *reinterpret_cast<u32*>(p) = cs_pack_bf16(a, b); }
TESSERA_FN void cs_store_out4(float* p, float a, float b, float c, float d) { *reinterpret_cast<float4*>(p) = make_float4(a, b, c, d); }
TESSERA_FN void cs_store_out4(u16* p, float a, float b, float c, float d) { *reinterpret_cast<uint2*>(p) = make_uint2(cs_pack_bf16(a, b), cs_pack_bf16(c, d)); }
TESSERA_FN u32 cs_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
    u16 out; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi)); return out;
#else
    (void)lo; (void)hi; return 0u;
#endif
}
TESSERA_FN u32 cs_pack_e4m3x4(float a, float b, float c, float d) { return cs_e4m3x2(a, b) | (cs_e4m3x2(c, d) << 16u); }
TESSERA_FN void cs_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) { mma::mma_staged_m16n8k16(d, a, b); }
TESSERA_FN void cs_mma_fp8(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}
TESSERA_FN void cs_ldm_x4(u32 d[4], const void* s) { mma::ldmatrix_x4(d, s); }
TESSERA_FN void cs_ldm_x4_t(u32 d[4], const void* s) { mma::ldmatrix_x4_trans(d, s); }
TESSERA_FN void cs_cp_async(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
#else
    uint4 v = bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst) = make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}
TESSERA_FN void cs_cp_async16(void* dst, const void* src) { cs_cp_async(dst, src, 16u); }
TESSERA_FN void cs_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
TESSERA_FN void cs_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
TESSERA_FN u32 cs_swiz(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }
template <u32 D> TESSERA_FN u32 cs_swiz8(u32 row, u32 col) { return col ^ ((row & ((D >> 4u) - 1u)) << 4u); }
TESSERA_FN float cs_row_max4(float v) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2)); }
TESSERA_FN float cs_row_sum4(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
TESSERA_FN u64 cs_kept_row(u32 slot, u32 pos, u32 mode, u32 param, u32 pshift, u32 pmask, const u32* table, bool& is_host) {
    is_host = false;
    if (mode == 0u) return u64(slot) * param + pos;
    if (mode == 1u) return u64(slot) * param + (pos % param);
    u32 e = table[u64(slot) * param + (pos >> pshift)]; is_host = (e >> 30u) != 0u;
    return (u64(e & 0x3fffffffu) << pshift) | u64(pos & pmask);
}
TESSERA_FN bool cs_fast_row0(u32 slot, u32 k0, u32 bk, u32 ring_k0, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, const u32* page_table, u64& r0_out) {
    if (kept_mode == 0u) { r0_out = u64(slot) * kept_param + k0; return true; }
    if (kept_mode == 1u && kept_param >= bk && ring_k0 + bk <= kept_param) { r0_out = u64(slot) * kept_param + ring_k0; return true; }
    if (kept_mode == 2u && ((k0 & page_mask) + bk <= page_mask + 1u)) {
        u32 e = page_table[u64(slot) * kept_param + (k0 >> page_shift)];
        if ((e >> 30u) != 0u) return false;
        r0_out = (u64(e & 0x3fffffffu) << page_shift) | u64(k0 & page_mask); return true;
    }
    return false;
}
template <u32 KV_FMT> TESSERA_FN uint4 cs_load8_bf16(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 1u) {
        uint4 v = *reinterpret_cast<const uint4*>(buf + (off << 1u));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return v;
#else
        return make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
    }
    if constexpr (KV_FMT == 2u) {
        uint2 raw = *reinterpret_cast<const uint2*>(buf + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float4 lo = prim::from_e4m3x4(raw.x), hi = prim::from_e4m3x4(raw.y);
        return make_uint4(cs_pack_mma(lo.x, lo.y), cs_pack_mma(lo.z, lo.w), cs_pack_mma(hi.x, hi.y), cs_pack_mma(hi.z, hi.w));
#else
        return make_uint4(mma::e4m3x2_to_f16x2(u16(raw.x)), mma::e4m3x2_to_f16x2(u16(raw.x >> 16u)), mma::e4m3x2_to_f16x2(u16(raw.y)), mma::e4m3x2_to_f16x2(u16(raw.y >> 16u)));
#endif
    }
    if constexpr (KV_FMT == 4u) {
        float4 lo = prim::load_nvfp4x4(buf, off), hi = prim::load_nvfp4x4(buf, off + 4ull);
        return make_uint4(cs_pack_mma(lo.x, lo.y), cs_pack_mma(lo.z, lo.w), cs_pack_mma(hi.x, hi.y), cs_pack_mma(hi.z, hi.w));
    }
    const float* fp = reinterpret_cast<const float*>(buf + (off << 2u));
    float4 v0 = *reinterpret_cast<const float4*>(fp), v1 = *reinterpret_cast<const float4*>(fp + 4u);
    return make_uint4(cs_pack_mma(v0.x, v0.y), cs_pack_mma(v0.z, v0.w), cs_pack_mma(v1.x, v1.y), cs_pack_mma(v1.z, v1.w));
}
// Scalar relative-bias dot product for non-contiguous query positions.
TESSERA_FN float cs_rel_dot(const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * CS_RD; float sum = 0.0f;
#pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
        float4 qa = *reinterpret_cast<const float4*>(rel_a + q_off + i * 4u), kb;
        if (rel_mode == 1u) {
            uint2 w = *reinterpret_cast<const uint2*>(rel_b + ((k_off + i * 4u) << 1u));
            kb = make_float4(__uint_as_float(w.x << 16u), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16u), __uint_as_float(w.y & 0xffff0000u));
        } else { kb = *reinterpret_cast<const float4*>(rel_b + ((k_off + i * 4u) << 2u)); }
        sum = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sum))));
    }
    return sum * CS_LOG2E;
}
TESSERA_FN float cs_slot_bias(const float* slot_bias, u32 bias_stride, u32 slot, u32 kp, u32 kv_heads, u32 hkv) {
    return __ldg(slot_bias + ((u64(slot) * u64(bias_stride) + u64(kp)) * u64(kv_heads) + u64(hkv))) * CS_LOG2E;
}
TESSERA_FN float cs_sink_inv(float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 hq, u64 list) {
    if (l_sum <= 0.0f) return 0.0f;
    float inv = 1.0f / l_sum;
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(hq) : list];
        if (__float_as_uint(sk) != 0xff800000u) {
            float sk2 = sk * CS_LOG2E, m_all = fmaxf(m_max, sk2), sc_o = cs_exp2(m_max - m_all);
            float denom = fmaf(l_sum, sc_o, cs_exp2(sk2 - m_all));
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}
}  // namespace
#endif
