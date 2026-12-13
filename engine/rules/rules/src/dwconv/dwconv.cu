// Coalesced CUDA and ROCm depthwise 2D convolution.
#include <tessera/1/core>
#include <tessera/1/epilogue>
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
using namespace tessera;

static __device__ __forceinline__ float dw_load(const u8* p, u64 idx, u32 fmt) {
    if (fmt == 0u) return reinterpret_cast<const float*>(p)[idx];
    if (fmt == 1u) return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return prim::from_fp16(reinterpret_cast<const u16*>(p)[idx]);
}

static __device__ __forceinline__ void dw_store(u8* p, u64 idx, float v, u32 fmt) {
    if (fmt == 0u) reinterpret_cast<float*>(p)[idx] = v;
    else if (fmt == 1u) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<u16*>(p)[idx] = prim::to_fp16(v);
}

#define DW_THREADS 256u

// One thread per (batch, pixel, channel) output element.
extern "C" __global__ __launch_bounds__(DW_THREADS) void tessera_dwconv(
    const u8* __restrict__ x, const u32* __restrict__ ids, const u8* __restrict__ w,
    const u8* __restrict__ bias, const u8* __restrict__ resid, u8* __restrict__ out, u32 total,
    u32 pixels, u32 in_pixels, u32 channels, u32 taps, u32 flags) {
    u32 idx = blockIdx.x * DW_THREADS + threadIdx.x;
    if (idx >= total) return;
    u32 c = idx % channels;
    u32 row = idx / channels;
    u32 p = row % pixels;
    u64 batch_base = u64(row / pixels) * u64(in_pixels) * u64(channels) + u64(c);
    u64 id_base = u64(p) * u64(taps);
    u32 x_fmt = flags & 3u;
    u32 w_fmt = (flags >> 2u) & 3u;
    u32 b_fmt = (flags >> 4u) & 3u;
    u32 y_fmt = (flags >> 6u) & 3u;
    float sum = 0.0f;
    if (taps == 9u) {
#pragma unroll
        for (u32 t = 0u; t < 9u; t++) {
            u32 id = ids[id_base + t];
            if (id < in_pixels) {
                float xv = dw_load(x, batch_base + u64(id) * u64(channels), x_fmt);
                float wv = dw_load(w, u64(t) * u64(channels) + u64(c), w_fmt);
                sum = fmaf(xv, wv, sum);
            }
        }
    } else {
        for (u32 t = 0u; t < taps; t++) {
            u32 id = ids[id_base + t];
            if (id < in_pixels) {
                float xv = dw_load(x, batch_base + u64(id) * u64(channels), x_fmt);
                float wv = dw_load(w, u64(t) * u64(channels) + u64(c), w_fmt);
                sum = fmaf(xv, wv, sum);
            }
        }
    }
    if ((flags & 256u) != 0u) sum += dw_load(bias, u64(c), b_fmt);
    if ((flags & 512u) != 0u) sum = epi::silu(sum);
    if ((flags & 1024u) != 0u) sum += dw_load(resid, u64(idx), (flags >> 11u) & 3u);
    dw_store(out, u64(idx), sum, y_fmt);
}
#endif
