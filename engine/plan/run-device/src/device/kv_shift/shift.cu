// On-device KV row shift and delta-RoPE for bounded compaction.
__device__ __forceinline__ float kv_load(const unsigned char* r, unsigned int i, unsigned int dt) {
    if (dt == 0u) return reinterpret_cast<const float*>(r)[i];
    if (dt == 1u) return __builtin_bit_cast(float, static_cast<unsigned int>(reinterpret_cast<const unsigned short*>(r)[i]) << 16u);
    if (dt == 2u) { unsigned int b = reinterpret_cast<const unsigned short*>(r)[i], m = b & 0x7fffu; return __builtin_bit_cast(float, ((b & 0x8000u) << 16u) | (m << 13u) | ((m >= 0x7c00u) ? 0x7f800000u : 0u)) * __builtin_bit_cast(float, 0x77800000u); }
    unsigned int b = r[i], s = (b & 0x80u) << 24u, m = b & 0x7fu, e = (m >> 3u) & 0xfu, f = m & 7u;
    return (m == 0x7fu) ? __builtin_bit_cast(float, s | 0x7fc00000u) : ((e == 0u) ? (((s != 0u) ? -1.0f : 1.0f) * (static_cast<float>(f) * (1.0f / 512.0f))) : __builtin_bit_cast(float, s | ((e + 120u) << 23u) | (f << 20u)));
}
__device__ __forceinline__ unsigned int kv_narrow(float x, unsigned int sh, unsigned int mask, unsigned int off, unsigned int top, unsigned int over, unsigned int nan, unsigned int min_n, float steps) {
    unsigned int bits = __builtin_bit_cast(unsigned int, x), mag = bits & 0x7fffffffu, r = (mag + (mask >> 1u) + ((mag >> sh) & 1u)) & ~mask, sub = __builtin_bit_cast(unsigned int, __builtin_bit_cast(float, mag) * steps + 8388608.0f) - 0x4b000000u;
    return (mag > 0x7f800000u) ? nan : ((mag < min_n) ? sub : ((r > top) ? over : ((r >> sh) - off)));
}
__device__ __forceinline__ void kv_store(unsigned char* r, unsigned int i, unsigned int dt, float x) {
    if (dt == 0u) { reinterpret_cast<float*>(r)[i] = x; return; }
    unsigned int bits = __builtin_bit_cast(unsigned int, x), s = bits >> 31u;
    if (dt == 1u) { unsigned int rnd = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u, nan = ((bits >> 16u) & 0x8000u) | 0x7fc0u; reinterpret_cast<unsigned short*>(r)[i] = static_cast<unsigned short>(((bits & 0x7fffffffu) > 0x7f800000u) ? nan : rnd); }
    else if (dt == 2u) { reinterpret_cast<unsigned short*>(r)[i] = static_cast<unsigned short>((s << 15u) | kv_narrow(x, 13u, 0x1fffu, 112u << 10u, 0x477fe000u, 0x7c00u, 0x7e00u, 0x38800000u, 16777216.0f)); }
    else { r[i] = static_cast<unsigned char>((s << 7u) | kv_narrow(x, 20u, 0xfffffu, 120u << 3u, 0x43e00000u, 0x7eu, 0x7fu, 0x3c800000u, 512.0f)); }
}
__device__ __forceinline__ void kv_copy(const unsigned char* s, unsigned char* d, size_t n) {
    if ((n & 3u) == 0u) { for (unsigned int i = threadIdx.x, w = static_cast<unsigned int>(n >> 2u); i < w; i += blockDim.x) reinterpret_cast<unsigned int*>(d)[i] = reinterpret_cast<const unsigned int*>(s)[i]; }
    else { for (size_t i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i]; }
}
extern "C" __global__ void kv_shift_gather(const unsigned char* __restrict__ base, unsigned char* __restrict__ sc, const unsigned int* __restrict__ sr, const float* __restrict__ sincos, unsigned int w, unsigned int dt, unsigned int hd, unsigned int ro, unsigned int rw, unsigned int rt, unsigned int adj) {
    size_t r = blockIdx.x, rb = static_cast<size_t>(w) * static_cast<size_t>((dt == 0u) ? 4u : ((dt == 3u) ? 1u : 2u));
    const unsigned char* src = base + static_cast<size_t>(sr[r]) * rb; unsigned char* dst = sc + r * rb;
    if (rw == 0u || rt == 0u) { kv_copy(src, dst, rb); return; }
    for (unsigned int idx = threadIdx.x, half = rw >> 1u; idx < w; idx += blockDim.x) {
        unsigned int head = idx / hd, d = idx - head * hd, hb = head * hd, j = 0u, p = 0u, ib = 0u, hit = 0u;
        if (adj == 0u) { if (d >= ro && d < ro + rt) { j = d - ro; p = d + half; hit = 1u; } else if (d >= ro + half && d < ro + half + rt) { j = d - ro - half; p = d - half; ib = 1u; hit = 1u; } }
        else if (d >= ro && d < ro + 2u * rt) { unsigned int rel = d - ro; j = rel >> 1u; ib = rel & 1u; p = ib ? (d - 1u) : (d + 1u); hit = 1u; }
        if (hit) { float s = sincos[2u * j], c = sincos[2u * j + 1u], xa = kv_load(src, hb + (ib ? p : d), dt), xb = kv_load(src, hb + (ib ? d : p), dt); kv_store(dst, idx, dt, ib ? (xa * s + xb * c) : (xa * c - xb * s)); }
        else if (dt == 0u) { reinterpret_cast<unsigned int*>(dst)[idx] = reinterpret_cast<const unsigned int*>(src)[idx]; } else if (dt == 3u) { dst[idx] = src[idx]; } else { reinterpret_cast<unsigned short*>(dst)[idx] = reinterpret_cast<const unsigned short*>(src)[idx]; }
    }
}
extern "C" __global__ void kv_shift_scatter(const unsigned char* __restrict__ sc, unsigned char* __restrict__ base, const unsigned int* __restrict__ dr, unsigned int rb) { kv_copy(sc + static_cast<size_t>(blockIdx.x) * rb, base + static_cast<size_t>(dr[blockIdx.x]) * rb, rb); }
