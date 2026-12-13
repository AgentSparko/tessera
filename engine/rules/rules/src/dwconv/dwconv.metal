// Coalesced Metal depthwise convolution over gathered neighbours.

#include <metal_stdlib>
using namespace metal;

static inline float dw_load(device const uchar* base, ulong idx, uint fmt) {
    if (fmt == 0u) return reinterpret_cast<device const float*>(base)[idx];
    if (fmt == 1u) return as_type<float>(uint(reinterpret_cast<device const ushort*>(base)[idx]) << 16u);
    return float(reinterpret_cast<device const half*>(base)[idx]);
}

static inline void dw_store(device uchar* base, ulong idx, float val, uint fmt) {
    if (fmt == 0u) {
        reinterpret_cast<device float*>(base)[idx] = val;
    } else if (fmt == 1u) {
        uint bits = as_type<uint>(val);
        uint rounded = bits + 0x7FFFu + ((bits >> 16u) & 1u);
        ushort bf = ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            ? ushort((bits >> 16u) | 0x0040u)
            : ushort(rounded >> 16u);
        reinterpret_cast<device ushort*>(base)[idx] = bf;
    } else {
        reinterpret_cast<device half*>(base)[idx] = half(val);
    }
}

kernel void dwconv_metal(
    device const uchar* x [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const uchar* resid [[buffer(4)]],
    device uchar* out [[buffer(5)]],
    constant uint& total [[buffer(6)]],
    constant uint& pixels [[buffer(7)]],
    constant uint& in_pixels [[buffer(8)]],
    constant uint& channels [[buffer(9)]],
    constant uint& taps [[buffer(10)]],
    constant uint& flags [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint c = gid % channels;
    uint row = gid / channels;
    uint p = row % pixels;
    ulong batch_base = ulong(row / pixels) * ulong(in_pixels) * ulong(channels) + ulong(c);
    ulong id_base = ulong(p) * ulong(taps);
    uint x_fmt = flags & 3u;
    uint w_fmt = (flags >> 2u) & 3u;
    uint b_fmt = (flags >> 4u) & 3u;
    uint y_fmt = (flags >> 6u) & 3u;
    float sum = 0.0f;
    if (taps == 9u) {
        #pragma unroll
        for (uint t = 0u; t < 9u; ++t) {
            uint id = ids[id_base + ulong(t)];
            if (id < in_pixels) {
                float xv = dw_load(x, batch_base + ulong(id) * ulong(channels), x_fmt);
                float wv = dw_load(w, ulong(t) * ulong(channels) + ulong(c), w_fmt);
                sum = fma(xv, wv, sum);
            }
        }
    } else {
        for (uint t = 0u; t < taps; ++t) {
            uint id = ids[id_base + ulong(t)];
            if (id < in_pixels) {
                float xv = dw_load(x, batch_base + ulong(id) * ulong(channels), x_fmt);
                float wv = dw_load(w, ulong(t) * ulong(channels) + ulong(c), w_fmt);
                sum = fma(xv, wv, sum);
            }
        }
    }
    if ((flags & 256u) != 0u) sum += dw_load(bias, ulong(c), b_fmt);
    if ((flags & 512u) != 0u) sum = sum / (1.0f + exp(clamp(-sum, -80.0f, 80.0f)));
    if ((flags & 1024u) != 0u) sum += dw_load(resid, ulong(gid), (flags >> 11u) & 3u);
    dw_store(out, ulong(gid), sum, y_fmt);
}
