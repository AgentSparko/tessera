// Primitives for CUDA (sm_70 on) and HIP. Not on Metal.

#ifndef TESSERA_BACKEND_H
#define TESSERA_BACKEND_H

namespace tessera {
namespace prim {

#if defined(TESSERA_CUDA)

TESSERA_FN u64 load_acquire_sys(const u64* p) {
    u64 v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

TESSERA_FN void store_release_sys(u64* p, u64 v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

TESSERA_FN void store_relaxed_sys(u64* p, u64 v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

TESSERA_FN u64 load_acquire_gpu64(const u64* p) {
    u64 v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

TESSERA_FN void store_release_gpu64(u64* p, u64 v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

TESSERA_FN u32 load_acquire_gpu(const u32* p) {
    u32 v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

TESSERA_FN void store_relaxed_gpu(u32* p, u32 v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

TESSERA_FN u32 fetch_add_gpu(u32* p, u32 v) {
    u32 old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

// Loads past every cache: data another agent wrote.
TESSERA_FN float load_fresh(const float* p) {
    return __ldcv(p);
}

TESSERA_FN u16 load_fresh(const u16* p) {
    return __ldcv(p);
}

TESSERA_FN u32 load_fresh(const u32* p) {
    return __ldcv(p);
}

TESSERA_FN float4 load_fresh4(const float* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

TESSERA_FN uint2 load_fresh4(const u16* p) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

TESSERA_FN uint4 load_fresh8(const u16* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

TESSERA_FN void pause() {
    __nanosleep(32);
}

// Nanoseconds on a clock all SMs share.
TESSERA_FN u64 clock_ticks() {
    u64 v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

#elif defined(TESSERA_HIP)

#define TESSERA_LOAD(name, type, order, scope)                               \
    TESSERA_FN type name(const type* p) {                                    \
        return __hip_atomic_load(p, __ATOMIC_##order, __HIP_MEMORY_SCOPE_##scope); \
    }

#define TESSERA_STORE(name, type, order, scope)                                \
    TESSERA_FN void name(type* p, type v) {                                    \
        __hip_atomic_store(p, v, __ATOMIC_##order, __HIP_MEMORY_SCOPE_##scope); \
    }

TESSERA_LOAD(load_acquire_sys, u64, ACQUIRE, SYSTEM)
TESSERA_STORE(store_release_sys, u64, RELEASE, SYSTEM)
TESSERA_STORE(store_relaxed_sys, u64, RELAXED, SYSTEM)
TESSERA_LOAD(load_acquire_gpu64, u64, ACQUIRE, AGENT)
TESSERA_STORE(store_release_gpu64, u64, RELEASE, AGENT)
TESSERA_LOAD(load_acquire_gpu, u32, ACQUIRE, AGENT)
TESSERA_STORE(store_relaxed_gpu, u32, RELAXED, AGENT)
TESSERA_LOAD(load_fresh, u32, RELAXED, SYSTEM)
TESSERA_LOAD(load_fresh, u16, RELAXED, SYSTEM)

TESSERA_FN u32 fetch_add_gpu(u32* p, u32 v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

TESSERA_FN float load_fresh(const float* p) {
    return __uint_as_float(load_fresh(reinterpret_cast<const u32*>(p)));
}

TESSERA_FN float4 load_fresh4(const float* p) {
    return make_float4(load_fresh(p), load_fresh(p + 1), load_fresh(p + 2), load_fresh(p + 3));
}

TESSERA_FN uint2 load_fresh4(const u16* p) {
    u32 lo = u32(load_fresh(p)) | (u32(load_fresh(p + 1)) << 16);
    u32 hi = u32(load_fresh(p + 2)) | (u32(load_fresh(p + 3)) << 16);
    return make_uint2(lo, hi);
}

TESSERA_FN uint4 load_fresh8(const u16* p) {
    uint2 a = load_fresh4(p), b = load_fresh4(p + 4);
    return make_uint4(a.x, a.y, b.x, b.y);
}

// Sleeps the whole wave. Use it in leader spins only.
TESSERA_FN void pause() {
    __builtin_amdgcn_s_sleep(1);
}

TESSERA_FN void lds_wait() {
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

TESSERA_FN void lds_barrier() {
#if defined(__GFX12__)
    __syncthreads();
#else
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
#endif
}

typedef float wmma_f32 __attribute__((ext_vector_type(8)));
typedef int wmma_i32 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef _Float16 wmma_f16 __attribute__((ext_vector_type(8)));
typedef short wmma_bf16 __attribute__((ext_vector_type(8)));
typedef int wmma_fp8 __attribute__((ext_vector_type(2)));
typedef int wmma_i8 __attribute__((ext_vector_type(2)));
TESSERA_FN u32 wmma_row(u32 half, u32 e) { return half * 8u + e; }
TESSERA_FN u32 wmma_koff(u32 lane) { return (lane >> 4u) << 3u; }
TESSERA_FN wmma_f32 mma_f16(wmma_f32 acc, wmma_f16 a, wmma_f16 b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
}
TESSERA_FN wmma_f32 mma_bf16(wmma_f32 acc, wmma_bf16 a, wmma_bf16 b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
}
TESSERA_FN wmma_f32 mma_fp8(wmma_f32 acc, wmma_fp8 a, wmma_fp8 b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
}
TESSERA_FN wmma_i32 mma_iu8(wmma_i32 acc, wmma_i8 a, wmma_i8 b) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
}
#else
typedef _Float16 wmma_f16 __attribute__((ext_vector_type(16)));
typedef short wmma_bf16 __attribute__((ext_vector_type(16)));
typedef int wmma_i8 __attribute__((ext_vector_type(4)));
TESSERA_FN u32 wmma_row(u32 half, u32 e) { return 2u * e + half; }
TESSERA_FN u32 wmma_koff(u32) { return 0u; }
#if defined(__GFX11__)
TESSERA_FN wmma_f32 mma_f16(wmma_f32 acc, wmma_f16 a, wmma_f16 b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}
TESSERA_FN wmma_f32 mma_bf16(wmma_f32 acc, wmma_bf16 a, wmma_bf16 b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
}
TESSERA_FN wmma_i32 mma_iu8(wmma_i32 acc, wmma_i8 a, wmma_i8 b) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc, false);
}
#else
TESSERA_FN wmma_i32 mma_iu8(wmma_i32 acc, wmma_i8, wmma_i8) { return acc; }
#endif
#endif

#if defined(__GFX11__) || defined(__GFX12__)
template <bool F16> struct wmma_half { using type = wmma_bf16; };
template <> struct wmma_half<true> { using type = wmma_f16; };

// Loads one 16-bit WMMA fragment from a swizzled LDS row.
template <typename V, typename E>
TESSERA_FN V wmma_frag_ld(const E* row_p, u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(V, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(V, v);
#endif
}

// One K=16 half-precision WMMA step over the warp tiles.
template <u32 WM, u32 WN, bool F16, u32 BK>
TESSERA_FN void wmma_kstep(const short (*s_x)[BK], const short (*s_w)[BK], u32 wm_id, u32 wn_id,
                           u32 lane, u32 sw, u32 kk, wmma_f32 (&acc)[WM][WN]) {
    using frag_t = typename wmma_half<F16>::type;
    u32 lane16 = lane & 15u;
    frag_t wf[WN];
#pragma unroll
    for (u32 ni = 0u; ni < WN; ni++) {
        u32 lc = (wn_id * WN + ni) * 16u + lane16;
        wf[ni] = wmma_frag_ld<frag_t>(s_w[lc], sw, kk, lane);
    }
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 lr = (wm_id * WM + mi) * 16u + lane16;
        frag_t xh = wmma_frag_ld<frag_t>(s_x[lr], sw, kk, lane);
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            if constexpr (F16) acc[mi][ni] = mma_f16(acc[mi][ni], xh, wf[ni]);
            else acc[mi][ni] = mma_bf16(acc[mi][ni], xh, wf[ni]);
        }
    }
}
#endif

// Wall clock ticks, at hipDeviceAttributeWallClockRate kHz.
TESSERA_FN u64 clock_ticks() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return static_cast<u64>(__builtin_amdgcn_s_sendmsg_rtnl(0x83));
#else
    return static_cast<u64>(__builtin_amdgcn_s_memrealtime());
#endif
}

#endif

TESSERA_FN u32 cas(u32* p, u32 want, u32 put) {
#if defined(TESSERA_HIP)
    __hip_atomic_compare_exchange_strong(p, &want, put, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT);
    return want;
#else
    return atomicCAS(p, want, put);
#endif
}

TESSERA_FN void fence_sys() {
#if defined(TESSERA_HIP)
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
    __threadfence_system();
#endif
}

// Flag-gated wait and move clock accumulators for collectives.
struct Timing {
    u64 enabled;
    u64 waited;
    u64 moved;
    u64 t0;
    u64 t1;
};

TESSERA_FN void timing_begin(Timing* t) {
    if (t != nullptr && t->enabled != 0ull) {
        t->t0 = clock_ticks();
        t->t1 = 0ull;
    }
}

TESSERA_FN void timing_mark(Timing* t) {
    if (t != nullptr && t->enabled != 0ull && t->t1 == 0ull) {
        t->t1 = clock_ticks();
    }
}

TESSERA_FN void timing_end(Timing* t) {
    if (t != nullptr && t->enabled != 0ull) {
        u64 t0 = t->t0;
        if (t0 != 0ull) {
            u64 t2 = clock_ticks();
            u64 mid = t->t1 != 0ull ? t->t1 : t0;
            t->waited += mid - t0;
            t->moved += t2 - mid;
            t->t0 = 0ull;
        }
    }
}

TESSERA_FN float from_bits(u32 bits) {
    return __uint_as_float(bits);
}

// Packs `lo` then `hi` as BF16, ties to even.
TESSERA_FN u32 to_bf16x2(float lo, float hi) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
#else
    u32 out = 0;
    float v[2] = {lo, hi};
    for (u32 k = 0; k < 2; k++) {
        u32 b = __float_as_uint(v[k]);
        u32 h = (b & 0x7fffffffu) > 0x7f800000u ? (b >> 16) | 0x0040u
                                                 : (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
        out |= (h & 0xffffu) << (16 * k);
    }
    return out;
#endif
}

TESSERA_FN u16 to_bf16(float x) {
    return static_cast<u16>(to_bf16x2(x, 0.0f));
}

// Widens one BF16 value to FP32.
TESSERA_FN float from_bf16(u16 h) {
    return from_bits(u32(h) << 16);
}

// `x` rounded to BF16 and back.
TESSERA_FN float round_bf16(float x) {
    return from_bf16(to_bf16(x));
}

TESSERA_FN uint4 pack_bf16x8(float4 a, float4 b) {
    return make_uint4(to_bf16x2(a.x, a.y), to_bf16x2(a.z, a.w), to_bf16x2(b.x, b.y), to_bf16x2(b.z, b.w));
}

TESSERA_FN void unpack_bf16x8(uint4 pk, float4& a, float4& b) {
    a = make_float4(from_bits(pk.x << 16), from_bits(pk.x & 0xFFFF0000u),
                    from_bits(pk.y << 16), from_bits(pk.y & 0xFFFF0000u));
    b = make_float4(from_bits(pk.z << 16), from_bits(pk.z & 0xFFFF0000u),
                    from_bits(pk.w << 16), from_bits(pk.w & 0xFFFF0000u));
}

// `x` within the finite FP16 range. NaN stays NaN.
TESSERA_FN float clamp_fp16(float x) {
    return x > 65504.0f ? 65504.0f : (x < -65504.0f ? -65504.0f : x);
}

// Packs `lo` then `hi` as FP16, clamped to finite range.
TESSERA_FN u32 to_fp16x2(float lo, float hi) {
    lo = clamp_fp16(lo);
    hi = clamp_fp16(hi);
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
#elif defined(TESSERA_CUDA)
    u16 h0, h1;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h0) : "f"(lo));
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h1) : "f"(hi));
    return u32(h0) | (u32(h1) << 16u);
#elif defined(TESSERA_HIP)
    union {
        _Float16 h[2];
        u32 u;
    } p = {{static_cast<_Float16>(lo), static_cast<_Float16>(hi)}};
    return p.u;
#else
    u32 out = 0;
    float v[2] = {lo, hi};
    for (u32 k = 0; k < 2; k++) {
        u32 b = __float_as_uint(v[k]);
        u32 sign = (b >> 16) & 0x8000u;
        int exp = int((b >> 23) & 0xFFu) - 112;
        u32 mant = b & 0x7FFFFFu;
        u32 h;
        if (exp > 30) {
            // After the clamp, only NaN is this large.
            h = sign | 0x7E00u;
        } else if (exp <= 0) {
            if (exp < -10) {
                h = sign;
            } else {
                mant |= 0x800000u;
                u32 sh = u32(14 - exp);
                u32 rnd = (1u << (sh - 1u)) - 1u + ((mant >> sh) & 1u);
                h = sign | ((mant + rnd) >> sh);
            }
        } else {
            u32 rnd = 0xFFFu + ((mant >> 13) & 1u);
            mant += rnd;
            if (mant & 0x800000u) {
                mant = 0u;
                exp += 1;
            }
            h = sign | (u32(exp) << 10) | (mant >> 13);
        }
        out |= (h & 0xFFFFu) << (16 * k);
    }
    return out;
#endif
}

TESSERA_FN u16 to_fp16(float x) {
    return static_cast<u16>(to_fp16x2(x, 0.0f));
}

// Widens one FP16 value to FP32.
TESSERA_FN float from_fp16(u16 h) {
#if defined(TESSERA_CUDA)
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#elif defined(TESSERA_HIP)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    u32 sign = u32(h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return from_bits(sign);
        float f = float(mant) * from_bits(0x33800000u);
        return sign ? -f : f;
    }
    if (exp == 31u) return from_bits(sign | 0x7F800000u | (mant << 13));
    return from_bits(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// `x` rounded to FP16 and back.
TESSERA_FN float round_fp16(float x) {
    return from_fp16(to_fp16(x));
}

// Packs one float as OCP E4M3, saturating at 448.
TESSERA_FN u8 to_e4m3(float x) {
    u32 bits = __float_as_uint(x);
    u32 sign = (bits >> 24) & 0x80u;
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<u8>(sign | 0x7Fu);
    if (mag >= 0x43E00000u) return static_cast<u8>(sign | 0x7Eu);
    if (mag < 0x3C800000u) {
        float s = (from_bits(mag) * 512.0f + 8388608.0f) - 8388608.0f;
        return static_cast<u8>(sign | static_cast<u32>(s));
    }
    u32 nudge = 0x7FFFFu + ((mag >> 20) & 1u);
    u32 r = (mag + nudge) & ~0xFFFFFu;
    if (r >= 0x43E00000u) return static_cast<u8>(sign | 0x7Eu);
    return static_cast<u8>(sign | (((r >> 23) - 120u) << 3) | ((r >> 20) & 7u));
}

// Widens one OCP E4M3 byte to FP32.
TESSERA_FN float from_e4m3(u8 b) {
#if defined(TESSERA_HIP) && !defined(__GFX12__)
    u32 u = static_cast<u32>(b);
    u32 h = ((u << 8u) & 0x8000u) | ((u << 7u) & 0x3FFFu);
    u32 nan = ((h & 0x3FFFu) + 0x0080u) & 0x4000u;
    h |= nan | (nan >> 1u);
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<u16>(h)) *
                              static_cast<_Float16>(256.0f));
#else
    u32 sign = u32(b & 0x80u) << 24;
    u32 exp = (b >> 3) & 0xFu;
    u32 man = b & 7u;
    if (exp == 0u) {
        if (man == 0u) return from_bits(sign);
        float f = float(man) * (1.0f / 512.0f);
        return sign ? -f : f;
    }
    if (exp == 15u && man == 7u) return from_bits(sign | 0x7FC00000u);
    return from_bits(sign | ((exp + 120u) << 23) | (man << 20));
#endif
}

TESSERA_FN float clamp_e4m3(float x) {
    return x > 448.0f ? 448.0f : (x < -448.0f ? -448.0f : x);
}

// Packs two floats into two OCP E4M3 bytes.
TESSERA_FN u16 to_e4m3x2(float lo, float hi) {
#if defined(TESSERA_HIP) && defined(__GFX12__)
    return static_cast<u16>(
        __builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3(lo), clamp_e4m3(hi), 0u, false));
#else
    return u16(to_e4m3(lo)) | (u16(to_e4m3(hi)) << 8);
#endif
}

// Packs four floats into four OCP E4M3 bytes.
TESSERA_FN u32 to_e4m3x4(float4 v) {
#if defined(TESSERA_HIP) && defined(__GFX12__)
    u32 out = __builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3(v.x), clamp_e4m3(v.y), 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(clamp_e4m3(v.z), clamp_e4m3(v.w), out, true);
#elif defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u16 lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
    return u32(lo) | (u32(hi) << 16);
#else
    return u32(to_e4m3(v.x)) | (u32(to_e4m3(v.y)) << 8) | (u32(to_e4m3(v.z)) << 16) |
           (u32(to_e4m3(v.w)) << 24);
#endif
}

// Widens four OCP E4M3 bytes into four floats.
TESSERA_FN float4 from_e4m3x4(u32 p) {
#if defined(TESSERA_HIP) && defined(__GFX12__)
    typedef float v2f __attribute__((ext_vector_type(2)));
    v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(p, false);
    v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(p, true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#elif defined(TESSERA_HIP)
    typedef _Float16 v2h __attribute__((ext_vector_type(2)));
    auto unpack2 = [](u32 w, u32 sel) {
        u32 u = __builtin_amdgcn_perm(0u, w, sel);
        u32 h = ((u << 8u) & 0x80008000u) | ((u << 7u) & 0x3FFF3FFFu);
        u32 nan = ((h & 0x3FFF3FFFu) + 0x00800080u) & 0x40004000u;
        h |= nan | (nan >> 1u);
        return __builtin_bit_cast(v2h, h) *
               (v2h){static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
    };
    v2h lo = unpack2(p, 0x04010400u);
    v2h hi = unpack2(p, 0x04030402u);
    return make_float4(static_cast<float>(lo[0]), static_cast<float>(lo[1]),
                       static_cast<float>(hi[0]), static_cast<float>(hi[1]));
#elif defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<u16>(p)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<u16>(p >> 16)));
    return make_float4(from_fp16(static_cast<u16>(h0)), from_fp16(static_cast<u16>(h0 >> 16)),
                       from_fp16(static_cast<u16>(h1)), from_fp16(static_cast<u16>(h1 >> 16)));
#else
    return make_float4(from_e4m3(static_cast<u8>(p)), from_e4m3(static_cast<u8>(p >> 8)),
                       from_e4m3(static_cast<u8>(p >> 16)), from_e4m3(static_cast<u8>(p >> 24)));
#endif
}

// Widens one 4-bit OCP E2M1 nibble to FP32.
TESSERA_FN float from_e2m1(u32 nib) {
    u32 sign = (nib & 0x8u) << 28u;
    u32 mag = nib & 0x7u;
    u32 body = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : ((mag + 252u) << 22u));
    return from_bits(sign | body);
}

// Decodes four elements from a headless group-16 NVFP4 buffer.
TESSERA_FN float4 load_nvfp4x4(const u8* buf, u64 off) {
    const u8* p = buf + (off >> 4u) * 9ull;
    float sc = from_e4m3(p[0]);
    u32 bo = 1u + (static_cast<u32>(off & 15u) >> 1u);
    u32 b0 = p[bo];
    u32 b1 = p[bo + 1u];
    return make_float4(
        from_e2m1(b0 & 0xFu) * sc, from_e2m1(b0 >> 4u) * sc,
        from_e2m1(b1 & 0xFu) * sc, from_e2m1(b1 >> 4u) * sc);
}

// Widens four signed bytes into four floats.
TESSERA_FN float4 from_i8x4(u32 p) {
    // Each byte, sign bit flipped, joins the mantissa of 2^23.
    u32 v = p ^ 0x80808080u;
    const float bias = 8388736.0f;
    return make_float4(from_bits(0x4B000000u | (v & 0xFFu)) - bias,
                       from_bits(0x4B000000u | ((v >> 8) & 0xFFu)) - bias,
                       from_bits(0x4B000000u | ((v >> 16) & 0xFFu)) - bias,
                       from_bits(0x4B000000u | (v >> 24)) - bias);
}

// Widens four weight codes: E4M3, or signed bytes under `W_I8`.
TESSERA_FN float4 from_w8x4(u32 p) {
#if defined(W_I8)
    return from_i8x4(p);
#else
    return from_e4m3x4(p);
#endif
}

struct Fp8Blk {
    uint4 q;
    u16 s;
};

TESSERA_FN float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

TESSERA_FN float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

TESSERA_FN float max4_abs(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// Rounds `amax / 448` up to normal BF16 without clipping.
TESSERA_FN u16 scale_bf16(float amax) {
    if (amax == 0.0f) return 0u;
    if (!(amax > 0.0f)) return 0x3F80u;
    u32 bits = __float_as_uint(amax / 448.0f);
    if (bits >= 0x7F7F0000u) return 0x7F7Fu;
    u32 up = (bits + 0xFFFFu) >> 16;
    return static_cast<u16>(up < 0x0080u ? 0x0080u : up);
}

// Packs sixteen floats as OCP E4M3 with one BF16 scale.
TESSERA_FN Fp8Blk pack_fp8_blk(float4 v0, float4 v1, float4 v2, float4 v3) {
    float amax = fmaxf(fmaxf(max4_abs(v0), max4_abs(v1)), fmaxf(max4_abs(v2), max4_abs(v3)));
    u16 s = scale_bf16(amax);
    float inv = (s == 0u) ? 0.0f : (1.0f / from_bf16(s));
    uint4 q = make_uint4(to_e4m3x4(scale4(v0, inv)), to_e4m3x4(scale4(v1, inv)),
                         to_e4m3x4(scale4(v2, inv)), to_e4m3x4(scale4(v3, inv)));
    return {q, s};
}

// Unpacks sixteen OCP E4M3 values scaled by one BF16 scale.
TESSERA_FN void unpack_fp8_blk(Fp8Blk blk, float4& v0, float4& v1, float4& v2, float4& v3) {
    float s = from_bf16(blk.s);
    v0 = scale4(from_e4m3x4(blk.q.x), s);
    v1 = scale4(from_e4m3x4(blk.q.y), s);
    v2 = scale4(from_e4m3x4(blk.q.z), s);
    v3 = scale4(from_e4m3x4(blk.q.w), s);
}

TESSERA_FN void block_sync() {
    __syncthreads();
}

#if defined(TESSERA_HIP)
TESSERA_FN u32 wave_xor_u32(u32 v, u32 mask) {
#if defined(__GFX12__)
    int x = static_cast<int>(v);
    if (mask == 1u) return static_cast<u32>(__builtin_amdgcn_mov_dpp(x, 0xb1, 0xf, 0xf, true));
    if (mask == 2u) return static_cast<u32>(__builtin_amdgcn_mov_dpp(x, 0x4e, 0xf, 0xf, true));
    if (mask == 4u) {
        return static_cast<u32>(
            __builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xba98fedcu, false, false));
    }
    if (mask == 8u) {
        return static_cast<u32>(
            __builtin_amdgcn_permlane16(x, x, 0xfedcba98u, 0x76543210u, false, false));
    }
    if (mask == 16u) {
        return static_cast<u32>(
            __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    }
#endif
    return __shfl_xor(v, static_cast<int>(mask));
}

TESSERA_FN float wave_xor_f32(float v, u32 mask) {
    return __builtin_bit_cast(float, wave_xor_u32(__builtin_bit_cast(u32, v), mask));
}

TESSERA_FN u32 pack_f16x2_rtz(float a, float b) {
#if defined(__GFX12__)
    float ca = __builtin_amdgcn_fmed3f(a, -65504.0f, 65504.0f);
    float cb = __builtin_amdgcn_fmed3f(b, -65504.0f, 65504.0f);
#else
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
#endif
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(ca, cb));
}

// Packs two floats as BF16, rounding to nearest even.
TESSERA_FN u32 pack_bf16x2_rne(float a, float b) {
    u32 ba = __float_as_uint(a), bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

// Clamps to the finite FP16 range, then converts.
TESSERA_FN _Float16 to_f16_clamped(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

TESSERA_FN u32 pack_f16x2_clamped(float a, float b) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(u32, f16x2{to_f16_clamped(a), to_f16_clamped(b)});
}

template <bool F16>
TESSERA_FN u32 pack_half2(float a, float b) {
    return F16 ? pack_f16x2_clamped(a, b) : pack_bf16x2_rne(a, b);
}

// Format 0 is F32, 1 is BF16, 2 is F16.
TESSERA_FN float load_fmt(const u8* p, u64 idx, u32 fmt) {
    if (fmt == 0u) return reinterpret_cast<const float*>(p)[idx];
    if (fmt == 1u) return from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return static_cast<float>(__builtin_bit_cast(_Float16, reinterpret_cast<const u16*>(p)[idx]));
}

TESSERA_FN void store_fmt(u8* p, u64 idx, float v, u32 fmt) {
    if (fmt == 0u) reinterpret_cast<float*>(p)[idx] = v;
    else if (fmt == 1u) reinterpret_cast<u16*>(p)[idx] = to_bf16(v);
    else reinterpret_cast<u16*>(p)[idx] = __builtin_bit_cast(u16, to_f16_clamped(v));
}

#if defined(__GFX12__)
#define TESSERA_DPP_REDUCE(V, STEP)                                                                \
    STEP(V, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, V), 0xb1, 0xf, 0xf, true));           \
    STEP(V, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, V), 0x4e, 0xf, 0xf, true));           \
    STEP(V, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, V), 0x141, 0xf, 0xf, true));          \
    STEP(V, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, V), 0x140, 0xf, 0xf, true));          \
    STEP(V, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, V), __builtin_bit_cast(int, V),   \
                                         0u, 0u, false, false))
#endif

TESSERA_FN float wave_sum_f32(float v) {
#if defined(__GFX12__)
#define TESSERA_SUM_STEP(A, B) A += __builtin_bit_cast(float, B)
    TESSERA_DPP_REDUCE(v, TESSERA_SUM_STEP);
#undef TESSERA_SUM_STEP
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
#endif
}

TESSERA_FN u32 wave_min_u32(u32 v) {
#if defined(__GFX12__)
#define TESSERA_MIN_STEP(A, B)                                                                     \
    do {                                                                                           \
        u32 o = static_cast<u32>(B);                                                               \
        A = (o < A) ? o : A;                                                                       \
    } while (0)
    TESSERA_DPP_REDUCE(v, TESSERA_MIN_STEP);
#undef TESSERA_MIN_STEP
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 o = __shfl_xor(v, off);
        v = (o < v) ? o : v;
    }
    return v;
#endif
}

TESSERA_FN int wave_max_i32(int v) {
#if defined(__GFX12__)
#define TESSERA_MAX_STEP(A, B)                                                                     \
    do {                                                                                           \
        int o = (B);                                                                               \
        A = (o > A) ? o : A;                                                                       \
    } while (0)
    TESSERA_DPP_REDUCE(v, TESSERA_MAX_STEP);
#undef TESSERA_MAX_STEP
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_xor(v, off);
        v = (o > v) ? o : v;
    }
    return v;
#endif
}

TESSERA_FN float wave_max_f32(float v) {
#if defined(__GFX12__)
#define TESSERA_FMAX_STEP(A, B) A = fmaxf(A, __builtin_bit_cast(float, B))
    TESSERA_DPP_REDUCE(v, TESSERA_FMAX_STEP);
#undef TESSERA_FMAX_STEP
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    return v;
#endif
}

#if defined(__GFX12__)
#undef TESSERA_DPP_REDUCE
#endif
#endif

TESSERA_FN bool leader_thread() {
    return (threadIdx.x | threadIdx.y | threadIdx.z) == 0;
}

TESSERA_FN bool leader_block() {
    return (blockIdx.x | blockIdx.y | blockIdx.z) == 0;
}

TESSERA_FN bool leader() {
    return leader_thread() && leader_block();
}

TESSERA_FN u32 blocks() {
#if defined(TESSERA_HIP)
    const u16* wg = reinterpret_cast<const u16*>(__builtin_amdgcn_dispatch_ptr());
    const u32* gd = reinterpret_cast<const u32*>(wg);
    return (gd[3] / wg[2]) * (gd[4] / wg[3]) * (gd[5] / wg[4]);
#else
    return gridDim.x * gridDim.y * gridDim.z;
#endif
}

TESSERA_FN float fast_sigmoid(float v) {
#if defined(TESSERA_CUDA) && (!defined(TESSERA_FAST_EPI) || TESSERA_FAST_EPI)
    return __frcp_rn(1.0f + __expf(-v));
#else
    return 1.0f / (1.0f + expf(-v));
#endif
}

TESSERA_FN float fast_tanh(float x) {
#if defined(TESSERA_CUDA) && (!defined(TESSERA_FAST_EPI) || TESSERA_FAST_EPI) &&                   \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

TESSERA_FN float softcap_bits(float v, u32 bits, bool scale_bf16 = false, bool tanh_bf16 = false) {
#if defined(TESSERA_CUDA)
    float cap = __uint_as_float(bits);
#else
    union {
        u32 u;
        float f;
    } c = {bits};
    float cap = c.f;
#endif
    v *= (1.0f / cap);
    if (scale_bf16) v = round_bf16(v);
    v = fast_tanh(v);
    if (tanh_bf16) v = round_bf16(v);
    return cap * v;
}

template <bool IO_BF16>
TESSERA_FN float4 load_io4(const void* p, u64 off) {
    if constexpr (!IO_BF16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    }
    uint2 r = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
    return make_float4(from_bits(r.x << 16u), from_bits(r.x & 0xFFFF0000u),
                       from_bits(r.y << 16u), from_bits(r.y & 0xFFFF0000u));
}

template <bool IO_BF16>
TESSERA_FN void store_io4(void* p, u64 off, float4 v) {
    if constexpr (!IO_BF16) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + off) = v;
        return;
    }
    *reinterpret_cast<uint2*>(static_cast<u16*>(p) + off) =
        make_uint2(to_bf16x2(v.x, v.y), to_bf16x2(v.z, v.w));
}

TESSERA_FN float dot4_bf16_u2(u32 lo, u32 hi, float h0, float h1, float h2, float cur) {
    float t0 = from_bits(lo << 16u), t1 = from_bits(lo & 0xFFFF0000u);
    float t2 = from_bits(hi << 16u), t3 = from_bits(hi & 0xFFFF0000u);
    return fmaf(cur, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
}

}  // namespace prim
}  // namespace tessera

#endif  // TESSERA_BACKEND_H
