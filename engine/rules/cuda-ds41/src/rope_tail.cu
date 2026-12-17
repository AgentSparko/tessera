// CUDA fused partial-RoPE tail kernels for DeepSeek-V4.1.
#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DS_ROPE_THREADS = 256u;

TESSERA_FN float dsr_ld_f(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void dsr_ld2(const void* p, u64 off, u32 bf16, float& e, float& o) {
    if (bf16 != 0u) {
        u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + off);
        e = __uint_as_float(raw << 16u);
        o = __uint_as_float(raw & 0xffff0000u);
    } else {
        float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + off);
        e = v.x;
        o = v.y;
    }
}

TESSERA_FN void dsr_st2(void* p, u64 off, u32 bf16, float e, float o) {
    if (bf16 != 0u) {
        *reinterpret_cast<u32*>(static_cast<u16*>(p) + off) = prim::to_bf16x2(e, o);
    } else {
        *reinterpret_cast<float2*>(static_cast<float*>(p) + off) = make_float2(e, o);
    }
}

}  // namespace

// Rotates trailing pairs of `[rows, heads, dim]` in place.
extern "C" __global__ __launch_bounds__(DS_ROPE_THREADS) void tessera_ds41_rope_tail_inplace(
    void* x, const void* cos_buf, const void* sin_buf,
    u32 rows, u32 heads, u32 nope, u32 half, u32 cos_off, float sign,
    u32 x_bf16, u32 c_bf16, u32 s_bf16) {
    u64 gid = u64(blockIdx.x) * u64(DS_ROPE_THREADS) + u64(threadIdx.x);
    u64 total = u64(rows) * u64(heads) * u64(half);
    if (gid >= total) return;
    u32 p = u32(gid % u64(half));
    u64 rh = gid / u64(half);
    u32 r = u32(rh / u64(heads));
    u32 dim = nope + (half << 1u);
    u64 off = rh * u64(dim) + u64(nope) + u64(p << 1u);
    float e, o;
    dsr_ld2(x, off, x_bf16, e, o);
    u64 cs_off = u64(cos_off + r) * u64(half) + u64(p);
    float c = dsr_ld_f(cos_buf, cs_off, c_bf16);
    float s = dsr_ld_f(sin_buf, cs_off, s_bf16);
    float re = fmaf(sign * s, o, e * c);
    float ro = fmaf(-sign * s, e, o * c);
    dsr_st2(x, off, x_bf16, re, ro);
}

// Copies leading `nope` and rotates trailing pairs into `out`.
extern "C" __global__ __launch_bounds__(DS_ROPE_THREADS) void tessera_ds41_rope_tail_copy(
    const void* x, const void* cos_buf, const void* sin_buf, void* out,
    u32 rows, u32 heads, u32 nope, u32 half, u32 cos_off, float sign,
    u32 x_bf16, u32 c_bf16, u32 s_bf16, u32 out_bf16) {
    u32 nope_half = nope >> 1u;
    u32 dim_half = nope_half + half;
    u64 gid = u64(blockIdx.x) * u64(DS_ROPE_THREADS) + u64(threadIdx.x);
    u64 total = u64(rows) * u64(heads) * u64(dim_half);
    if (gid >= total) return;
    u32 p_all = u32(gid % u64(dim_half));
    u64 rh = gid / u64(dim_half);
    u64 off = rh * u64(dim_half << 1u) + u64(p_all << 1u);
    if (p_all < nope_half) {
        if (x_bf16 == out_bf16) {
            if (x_bf16 != 0u) {
                *reinterpret_cast<u32*>(static_cast<u16*>(out) + off) =
                    *reinterpret_cast<const u32*>(static_cast<const u16*>(x) + off);
            } else {
                *reinterpret_cast<float2*>(static_cast<float*>(out) + off) =
                    *reinterpret_cast<const float2*>(static_cast<const float*>(x) + off);
            }
        } else {
            float e, o;
            dsr_ld2(x, off, x_bf16, e, o);
            dsr_st2(out, off, out_bf16, e, o);
        }
        return;
    }
    u32 p = p_all - nope_half;
    u32 r = u32(rh / u64(heads));
    float e, o;
    dsr_ld2(x, off, x_bf16, e, o);
    u64 cs_off = u64(cos_off + r) * u64(half) + u64(p);
    float c = dsr_ld_f(cos_buf, cs_off, c_bf16);
    float s = dsr_ld_f(sin_buf, cs_off, s_bf16);
    float re = fmaf(sign * s, o, e * c);
    float ro = fmaf(-sign * s, e, o * c);
    dsr_st2(out, off, out_bf16, re, ro);
}

#endif
