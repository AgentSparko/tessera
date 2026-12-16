#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

enum KvFmt : uint {
    KV_F32 = 0u,
    KV_BF16 = 1u,
    KV_F16 = 2u,
    KV_FP8 = 3u,
    KV_INT4 = 4u,
    KV_NVFP4 = 5u,
};

constant float KV_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline uint kv_kept_row(
    uint slot,
    uint pos,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table) {
    if (kept_mode == 0u) {
        return slot * kept_param + pos;
    }
    if (kept_mode == 2u) {
        return slot * kept_param + (pos % kept_param);
    }
    uint pg = page_table[slot * kept_param + (pos >> page_shift)];
    return (pg << page_shift) | (pos & page_mask);
}

// Packed uint2 E4M3 to half4 decode.
static inline half4 kv_fp8_h4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

// E4M3 to float4 preserving NaN.
static inline float4 kv_fp8_f4(uchar4 raw) {
    bool4 is_nan = (raw & uchar4(0x7Fu)) == uchar4(0x7Fu);
    return select(float4(kv_fp8_h4(raw)), float4(NAN), is_nan);
}

// Decodes one element from headless group-16 NVFP4.
static inline float kv_nvfp4_scalar(device const uchar *base, ulong elem_off) {
    device const uchar *p = base + (elem_off >> 4ul) * 9ul;
    float sc = kv_fp8_f4(uchar4(p[0], 0u, 0u, 0u)).x;
    uint j = uint(elem_off & 15ul);
    uint b = p[1u + (j >> 1u)];
    uint nib = ((j & 1u) != 0u) ? (b >> 4u) : (b & 0xFu);
    return KV_E2M1_LUT[nib] * sc;
}

// Decodes four elements from headless group-16 NVFP4.
static inline float4 kv_nvfp4_f4(device const uchar *base, ulong elem_off) {
    device const uchar *p = base + (elem_off >> 4ul) * 9ul;
    float sc = kv_fp8_f4(uchar4(p[0], 0u, 0u, 0u)).x;
    uint bo = 1u + (uint(elem_off & 15ul) >> 1u);
    uint b0 = p[bo];
    uint b1 = p[bo + 1u];
    return float4(
        KV_E2M1_LUT[b0 & 0xFu],
        KV_E2M1_LUT[b0 >> 4u],
        KV_E2M1_LUT[b1 & 0xFu],
        KV_E2M1_LUT[b1 >> 4u]) * sc;
}

// Loads 8 kv elements into packed bf16 ulong2.
template <bool CHECK_V>
static inline ulong2 kv_load8_bf16(
    device const void *src,
    ulong off,
    uint kv_fmt,
    thread bool &odd) {
    if (kv_fmt == 3u) {
        device const uchar *base = (device const uchar *)src;
        float4 f0 = kv_nvfp4_f4(base, off);
        float4 f1 = kv_nvfp4_f4(base, off + 4ul);
        if constexpr (CHECK_V) {
            device const uchar *p = base + (off >> 4ul) * 9ul;
            odd = odd || ((p[0] & 0x7Fu) == 0x7Fu);
            f0 *= 0.25f;
            f1 *= 0.25f;
        }
        return ulong2(as_type<ulong>(bfloat4(f0)), as_type<ulong>(bfloat4(f1)));
    }
    if (kv_fmt == 2u) {
        device const uchar *p = (device const uchar *)src + off;
        uchar4 r0 = *(device const uchar4 *)p;
        uchar4 r1 = *(device const uchar4 *)(p + 4u);
        float4 f0 = kv_fp8_f4(r0);
        float4 f1 = kv_fp8_f4(r1);
        if constexpr (CHECK_V) {
            odd = odd
                || any((r0 & uchar4(0x7Fu)) == uchar4(0x7Fu))
                || any((r1 & uchar4(0x7Fu)) == uchar4(0x7Fu));
            f0 *= 0.25f;
            f1 *= 0.25f;
        }
        return ulong2(as_type<ulong>(bfloat4(f0)), as_type<ulong>(bfloat4(f1)));
    }
    ulong2 out8 = *(device const ulong2 *)((device const bfloat *)src + off);
    if constexpr (CHECK_V) {
        ushort4 u0 = as_type<ushort4>(out8.x);
        ushort4 u1 = as_type<ushort4>(out8.y);
        odd = odd
            || any((u0 & ushort4(0x7F80u)) == ushort4(0x7F80u))
            || any((u1 & ushort4(0x7F80u)) == ushort4(0x7F80u));
        bfloat4 b0 = bfloat4(float4(as_type<bfloat4>(out8.x)) * 0.25f);
        bfloat4 b1 = bfloat4(float4(as_type<bfloat4>(out8.y)) * 0.25f);
        out8 = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    }
    return out8;
}

template <uint FMT>
static inline float4 kv_load4_f32(device const uchar *base, ulong elem_off) {
    if constexpr (FMT == KV_F32) {
        return *(device const float4 *)(base + (elem_off << 2u));
    } else if constexpr (FMT == KV_BF16) {
        ushort4 raw = *(device const ushort4 *)(base + (elem_off << 1u));
        return as_type<float4>(uint4(raw) << 16u);
    } else if constexpr (FMT == KV_F16) {
        return float4(*(device const half4 *)(base + (elem_off << 1u)));
    } else {
        return float4(kv_fp8_h4(*(device const uchar4 *)(base + elem_off)));
    }
}

template <uint FMT>
static inline half4 kv_load4_h4(device const uchar *base, ulong elem_off) {
    if constexpr (FMT == KV_F32) {
        return half4(*(device const float4 *)(base + (elem_off << 2u)));
    } else if constexpr (FMT == KV_BF16) {
        ushort4 raw = *(device const ushort4 *)(base + (elem_off << 1u));
        return half4(as_type<float4>(uint4(raw) << 16u));
    } else if constexpr (FMT == KV_F16) {
        return *(device const half4 *)(base + (elem_off << 1u));
    } else {
        return kv_fp8_h4(*(device const uchar4 *)(base + elem_off));
    }
}

static inline float4 kv_load4_plain(device const uchar *base, ulong elem_off, uint fmt) {
    if (fmt == KV_F32) {
        return *(device const float4 *)(base + (elem_off << 2u));
    }
    if (fmt == KV_BF16) {
        ushort4 raw = *(device const ushort4 *)(base + (elem_off << 1u));
        return as_type<float4>(uint4(raw) << 16u);
    }
    return float4(*(device const half4 *)(base + (elem_off << 1u)));
}

static inline ushort kv_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    uint rnd = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + rnd) >> 16u);
}

static inline void kv_store1(device uchar *base, ulong elem_off, float val, uint out_fmt) {
    if (out_fmt == KV_F32) {
        *(device float *)(base + (elem_off << 2u)) = val;
    } else if (out_fmt == KV_BF16) {
        *(device ushort *)(base + (elem_off << 1u)) = kv_f32_to_bf16(val);
    } else {
        *(device half *)(base + (elem_off << 1u)) = half(val);
    }
}
