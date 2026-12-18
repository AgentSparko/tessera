// Shared FITQ 1.0 CUDA decode, Hadamard, and prep helpers.
using namespace tessera;
using uint8_t = u8;
using uint16_t = u16;
using uint32_t = u32;
using uint64_t = u64;
using int8_t = signed char;
using int32_t = int;

#define FITQ_FLAG_X_BF16 (1u << 0)
#define FITQ_FLAG_Y_BF16 (1u << 1)

TESSERA_FN float fitq_load_x(const void* x, u32 idx, u32 x_bf16) {
    if (x_bf16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(x)[idx]);
    }
    return reinterpret_cast<const float*>(x)[idx];
}

TESSERA_FN void fitq_store_y(void* y, u32 idx, float v, u32 y_bf16) {
    if (y_bf16) {
        reinterpret_cast<u16*>(y)[idx] = prim::to_bf16(v);
    } else {
        reinterpret_cast<float*>(y)[idx] = v;
    }
}

TESSERA_FN float fitq_f16(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

TESSERA_FN int32_t fitq_dp4a_su(u32 a_s8, u32 b_u8, int32_t c) {
    int32_t d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_s8), "r"(b_u8), "r"(c));
    return d;
}

__device__ __forceinline__ float fitq_sign(const uint32_t* bits, uint32_t i) {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint32_t fitq_tile_words(uint32_t code_id) {
    switch (code_id) {
        case 0: return 16u;
        case 1: return 20u;
        case 2: return 24u;
        case 3: return 28u;
        case 4: return 32u;
        case 5: return 40u;
        case 6: return 48u;
        default: return 64u;
    }
}

__device__ __forceinline__ int32_t fitq_centre256(uint32_t code_id) {
    switch (code_id) {
        case 0:
        case 1:
        case 2: return 32347;
        case 3: return 5376;
        case 4: return 7296;
        case 5: return 29312;
        case 6: return 28800;
        default: return 32768;
    }
}

__device__ __forceinline__ uint32_t fitq_stream_bytes(uint32_t code_id, uint32_t n, uint32_t k) {
    if (code_id == 7u) return n * k;
    return (n >> 4) * (k >> 4) * fitq_tile_words(code_id) * 4u;
}

// Circular L-bit window for 256-value tiles.
__device__ __forceinline__ uint32_t fitq_win(
    const uint32_t* w,
    uint32_t b_bits,
    uint32_t end_bit,
    uint32_t l_bits
) {
    uint32_t nw = b_bits >> 5;
    uint32_t start = (end_bit + b_bits - l_bits);
    if (start >= b_bits) start -= b_bits;
    uint32_t wi = start >> 5;
    uint32_t sh = start & 31u;
    uint32_t hi = w[wi];
    uint32_t w32 = hi;
    if (sh != 0u) {
        uint32_t wn = (wi + 1u == nw) ? 0u : (wi + 1u);
        w32 = (hi << sh) | (w[wn] >> (32u - sh));
    }
    return (l_bits == 24u) ? (w32 >> 8) : w32;
}

__device__ __forceinline__ uint32_t fitq_syav(uint32_t x, uint32_t phase) {
    uint32_t k = (phase == 0u) ? 0x229C08B7u
               : (phase == 1u) ? 0x1721C301u
               : (phase == 2u) ? 0x1CBE79B1u
                               : 0xEF93FDEDu;
    uint32_t r1 = x * k;
    return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ uint32_t fitq_k0(uint32_t phase) {
    return (phase == 0u) ? 0xA4B0A0D3u
         : (phase == 1u) ? 0x56A38BFBu
         : (phase == 2u) ? 0x67BC822Du
                         : 0xED744423u;
}

__device__ __forceinline__ uint32_t fitq_k1(uint32_t phase) {
    return (phase == 0u) ? 0xCA260199u
         : (phase == 1u) ? 0xE0A3BAE7u
         : (phase == 2u) ? 0x30541CA5u
                         : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t fitq_fine(const uint32_t* wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 2u) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        uint32_t g = t >> 3;
        uint32_t s = t & 7u;
        if (s == 0u) return wf[3u * g] & 0x07070707u;
        if (s == 1u) return (wf[3u * g] >> 3) & 0x07070707u;
        if (s == 2u) return wf[3u * g + 1u] & 0x07070707u;
        if (s == 3u) return (wf[3u * g + 1u] >> 3) & 0x07070707u;
        if (s == 4u) return wf[3u * g + 2u] & 0x07070707u;
        if (s == 5u) return (wf[3u * g + 2u] >> 3) & 0x07070707u;
        if (s == 6u) {
            return ((wf[3u * g] >> 6) & 0x03030303u)
                 | ((wf[3u * g + 1u] >> 4) & 0x04040404u);
        }
        return ((wf[3u * g + 1u] >> 7) & 0x01010101u)
             | ((wf[3u * g + 2u] >> 5) & 0x06060606u);
    }
    uint32_t u = wf[t >> 1];
    return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

// Decodes 4 packed uint8 weights at tile step `t`.
__device__ __forceinline__ uint32_t fitq_decode_step(
    uint32_t code_id,
    const uint32_t* tile,
    uint32_t t
) {
    uint32_t phase = t & 3u;
    if (code_id <= 2u) {
        uint32_t ks = 8u + 2u * code_id;
        uint32_t b_bits = 64u * ks;
        uint32_t x = fitq_win(tile, b_bits, (t + 1u) * ks, 32u);
        return fitq_syav(x, phase);
    }
    if (code_id == 3u) {
        uint32_t x = fitq_win(tile, 384u, (t + 1u) * 6u, 24u);
        uint32_t a = x * fitq_k0(phase);
        uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        uint32_t fv = fitq_fine(tile + 12, t, 2u);
        return cv + 4u * fv;
    }
    uint32_t x = fitq_win(tile, 512u, (t + 1u) * 8u, 32u);
    uint32_t a = x * fitq_k0(phase);
    uint32_t b = x * fitq_k1(phase);
    uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    if (code_id == 4u) {
        return cv + 4u * fitq_fine(tile + 16, t, 2u);
    }
    if (code_id == 5u) {
        return 4u * cv + 7u * fitq_fine(tile + 16, t, 3u);
    }
    return 4u * cv + 3u * fitq_fine(tile + 16, t, 4u);
}

// In-place scaled Walsh-Hadamard transform on `smem[0..n]`.
__device__ __forceinline__ void fitq_hadamard(float* smem, uint32_t n, uint32_t tid, uint32_t nt) {
    if (n <= 1u) return;
    __syncthreads();
    for (uint32_t h = 1u; h < n; h <<= 1) {
        uint32_t pairs = n >> 1;
        for (uint32_t p = tid; p < pairs; p += nt) {
            uint32_t blk = p / h;
            uint32_t off = p - blk * h;
            uint32_t i0 = blk * (h << 1) + off;
            uint32_t i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)n);
    for (uint32_t i = tid; i < n; i += nt) {
        smem[i] *= inv;
    }
    __syncthreads();
}

__device__ __forceinline__ float fitq_block_max(float v, float* red, uint32_t tid, uint32_t nt) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    float out = 0.0f;
    uint32_t nw = nt >> 5;
    if (warp == 0u) {
        out = (lane < nw) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            out = fmaxf(out, __shfl_xor_sync(0xFFFFFFFFu, out, off));
        }
        if (lane == 0u) red[0] = out;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ int32_t fitq_block_sum(int32_t v, float* red, uint32_t tid, uint32_t nt) {
    int32_t* ired = reinterpret_cast<int32_t*>(red);
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    if (lane == 0u) ired[warp] = v;
    __syncthreads();
    int32_t out = 0;
    uint32_t nw = nt >> 5;
    if (warp == 0u) {
        out = (lane < nw) ? ired[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            out += __shfl_xor_sync(0xFFFFFFFFu, out, off);
        }
        if (lane == 0u) ired[0] = out;
    }
    __syncthreads();
    return ired[0];
}

TESSERA_FN void fitq_load_had_block(
    const void* x_row,
    uint32_t x_bf16,
    uint32_t base,
    uint32_t rot_in,
    const uint32_t* sign_in,
    float* smem,
    uint32_t tid,
    uint32_t nt
) {
    for (uint32_t i = tid; i < rot_in; i += nt) {
        float v = fitq_load_x(x_row, base + i, x_bf16);
        if (rot_in > 1u) v *= fitq_sign(sign_in, base + i);
        smem[i] = v;
    }
    fitq_hadamard(smem, rot_in, tid, nt);
}

TESSERA_FN int32_t fitq_quant_block(
    const float* smem,
    uint32_t len,
    float scale,
    int8_t* a_out,
    uint32_t tid,
    uint32_t nt
) {
    int32_t local_sum = 0;
    for (uint32_t i = tid; i < len; i += nt) {
        int32_t q = (int32_t)rintf(smem[i] * scale);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        a_out[i] = (int8_t)q;
        local_sum += q;
    }
    return local_sum;
}

// Rotates one X row and quantizes to int8.
__device__ __forceinline__ void fitq_prep_row(
    const void* x,
    uint32_t x_row_idx,
    uint32_t x_bf16,
    uint32_t k,
    uint32_t rot_in,
    const uint32_t* sign_in,
    uint8_t* prep,
    uint32_t total_rows,
    uint32_t dst_row,
    float* smem,
    uint32_t tid,
    uint32_t nt
) {
    const uint8_t* x_row = reinterpret_cast<const uint8_t*>(x)
        + (uint64_t)x_row_idx * (uint64_t)k * (x_bf16 ? 2u : 4u);
    uint64_t meta_off = ((uint64_t)total_rows * (uint64_t)k + 15ull) & ~15ull;
    int8_t* a_out = reinterpret_cast<int8_t*>(prep + (uint64_t)dst_row * (uint64_t)k);
    float* amax_out = reinterpret_cast<float*>(prep + meta_off + (uint64_t)dst_row * 8ull);
    int32_t* suma_out = reinterpret_cast<int32_t*>(prep + meta_off + (uint64_t)dst_row * 8ull + 4ull);

    float* red = smem + rot_in;
    float local_max = 0.0f;
    if (rot_in == k) {
        fitq_load_had_block(x_row, x_bf16, 0u, rot_in, sign_in, smem, tid, nt);
        for (uint32_t i = tid; i < k; i += nt) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        float amax = fmaxf(fitq_block_max(local_max, red, tid, nt), 1e-8f);
        int32_t local_sum = fitq_quant_block(smem, k, 127.0f / amax, a_out, tid, nt);
        int32_t sum_a = fitq_block_sum(local_sum, red, tid, nt);
        if (tid == 0u) {
            *amax_out = amax;
            *suma_out = sum_a;
        }
        return;
    }

    for (uint32_t base = 0u; base < k; base += rot_in) {
        fitq_load_had_block(x_row, x_bf16, base, rot_in, sign_in, smem, tid, nt);
        for (uint32_t i = tid; i < rot_in; i += nt) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        __syncthreads();
    }
    float amax = fmaxf(fitq_block_max(local_max, red, tid, nt), 1e-8f);
    float scale = 127.0f / amax;
    int32_t local_sum = 0;
    for (uint32_t base = 0u; base < k; base += rot_in) {
        fitq_load_had_block(x_row, x_bf16, base, rot_in, sign_in, smem, tid, nt);
        local_sum += fitq_quant_block(smem, rot_in, scale, a_out + base, tid, nt);
        __syncthreads();
    }
    int32_t sum_a = fitq_block_sum(local_sum, red, tid, nt);
    if (tid == 0u) {
        *amax_out = amax;
        *suma_out = sum_a;
    }
}

TESSERA_FN float fitq_epilogue(
    int32_t acc,
    int32_t suma,
    float amax,
    uint32_t code_id,
    int32_t c256,
    float unit,
    float sr
) {
    if (code_id == 7u) {
        return ((float)acc - 128.0f * (float)suma) * (amax / 127.0f) * sr;
    }
    return (256.0f * (float)acc - (float)c256 * (float)suma)
        * (amax / 127.0f) * unit * sr * (1.0f / 256.0f);
}
