// Shared FITQ 1.0 CUDA decode, Hadamard, and GEMM helpers.
using namespace tessera;
using uint8_t = u8;
using uint16_t = u16;
using uint32_t = u32;
using uint64_t = u64;
using int8_t = signed char;
using int32_t = int;

#define FITQ_FLAG_X_BF16 (1u << 0)
#define FITQ_FLAG_Y_BF16 (1u << 1)
#ifndef FITQ_GEMM_THREADS
#define FITQ_GEMM_THREADS 256
#endif
#ifndef FITQ_MIN_BLOCKS
#define FITQ_MIN_BLOCKS 4
#endif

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

// In-place Walsh-Hadamard transform on `smem[0..n]`, returning max abs.
template <bool SCALE = true>
__device__ __forceinline__ float fitq_hadamard(float* smem, uint32_t n, uint32_t tid, uint32_t nt) {
    if (n <= 1u) return (tid == 0u) ? fabsf(smem[0]) : 0.0f;
    __syncthreads();
    uint32_t s_start = 0u;
    float lmax = 0.0f;
    if (n >= 32u) {
        uint32_t warp = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t nw = nt >> 5;
        bool last_here = (n == 32u) && !SCALE;
        for (uint32_t c = warp << 5; c < n; c += nw << 5) {
            float v = smem[c + lane];
            #pragma unroll
            for (uint32_t h = 1u; h < 32u; h <<= 1) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                v = (lane & h) ? (peer - v) : (v + peer);
            }
            smem[c + lane] = v;
            if (last_here) lmax = fmaxf(lmax, fabsf(v));
        }
        __syncthreads();
        s_start = 5u;
    }
    uint32_t pairs = n >> 1;
    uint32_t s = s_start;
    for (; (1u << (s + 1u)) < n; s += 2u) {
        uint32_t h = 1u << s;
        uint32_t mask = h - 1u;
        uint32_t quads = n >> 2;
        bool is_last = ((1u << (s + 2u)) >= n) && !SCALE;
        for (uint32_t q = tid; q < quads; q += nt) {
            uint32_t blk = q >> s;
            uint32_t off = q & mask;
            uint32_t i0 = (blk << (s + 2u)) | off;
            float x0 = smem[i0];
            float x1 = smem[i0 + h];
            float x2 = smem[i0 + (h << 1)];
            float x3 = smem[i0 + h + (h << 1)];
            float a0 = x0 + x1;
            float a1 = x0 - x1;
            float a2 = x2 + x3;
            float a3 = x2 - x3;
            float y0 = a0 + a2;
            float y1 = a1 + a3;
            float y2 = a0 - a2;
            float y3 = a1 - a3;
            smem[i0] = y0;
            smem[i0 + h] = y1;
            smem[i0 + (h << 1)] = y2;
            smem[i0 + h + (h << 1)] = y3;
            if (is_last) {
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
            }
        }
        __syncthreads();
    }
    if ((1u << s) < n) {
        uint32_t h = 1u << s;
        uint32_t mask = h - 1u;
        for (uint32_t p = tid; p < pairs; p += nt) {
            uint32_t blk = p >> s;
            uint32_t off = p & mask;
            uint32_t i0 = (blk << (s + 1u)) | off;
            uint32_t i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            float y0 = a + b;
            float y1 = a - b;
            smem[i0] = y0;
            smem[i1] = y1;
            if (!SCALE) lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        __syncthreads();
    }
    if (SCALE) {
        float inv = rsqrtf((float)n);
        for (uint32_t i = tid; i < n; i += nt) {
            float v = smem[i] * inv;
            smem[i] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        __syncthreads();
    }
    return lmax;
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

TESSERA_FN float fitq_load_had_block(
    const void* x_row,
    uint32_t x_bf16,
    uint32_t base,
    uint32_t rot_in,
    const uint32_t* sign_in,
    float* smem,
    uint32_t tid,
    uint32_t nt
) {
    if (x_bf16 && (rot_in >= 4u)) {
        const uint2* x4 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const u16*>(x_row) + base
        );
        uint32_t n4 = rot_in >> 2;
        for (uint32_t j = tid; j < n4; j += nt) {
            uint2 pack = __ldg(x4 + j);
            uint32_t i = j << 2;
            float v0 = prim::from_bf16((u16)(pack.x & 0xFFFFu));
            float v1 = prim::from_bf16((u16)(pack.x >> 16));
            float v2 = prim::from_bf16((u16)(pack.y & 0xFFFFu));
            float v3 = prim::from_bf16((u16)(pack.y >> 16));
            if (rot_in > 1u) {
                uint32_t sw = __ldg(sign_in + ((base + i) >> 5)) >> ((base + i) & 31u);
                if (sw & 1u) v0 = -v0;
                if (sw & 2u) v1 = -v1;
                if (sw & 4u) v2 = -v2;
                if (sw & 8u) v3 = -v3;
            }
            reinterpret_cast<float4*>(smem)[j] = make_float4(v0, v1, v2, v3);
        }
    } else {
        for (uint32_t i = tid; i < rot_in; i += nt) {
            float v = fitq_load_x(x_row, base + i, x_bf16);
            if (rot_in > 1u) v *= fitq_sign(sign_in, base + i);
            smem[i] = v;
        }
    }
    return fitq_hadamard<false>(smem, rot_in, tid, nt);
}

TESSERA_FN int32_t fitq_clamp127(float v) {
    int32_t q = __float2int_rn(v);
    return (q < -127) ? -127 : ((q > 127) ? 127 : q);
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
    uint32_t len4 = len >> 2;
    uint32_t* out4 = reinterpret_cast<uint32_t*>(a_out);
    for (uint32_t j = tid; j < len4; j += nt) {
        float4 fv = reinterpret_cast<const float4*>(smem)[j];
        int32_t q0 = fitq_clamp127(fv.x * scale);
        int32_t q1 = fitq_clamp127(fv.y * scale);
        int32_t q2 = fitq_clamp127(fv.z * scale);
        int32_t q3 = fitq_clamp127(fv.w * scale);
        out4[j] = ((uint32_t)(uint8_t)(int8_t)q0)
                | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
        local_sum += q0 + q1 + q2 + q3;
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
    float inv = (rot_in > 1u) ? rsqrtf((float)rot_in) : 1.0f;
    float local_max = 0.0f;
    if (rot_in == k) {
        local_max = fitq_load_had_block(x_row, x_bf16, 0u, rot_in, sign_in, smem, tid, nt);
        float raw_amax = fitq_block_max(local_max, red, tid, nt);
        float amax = fmaxf(raw_amax * inv, 1e-8f);
        int32_t local_sum = fitq_quant_block(smem, k, (127.0f * inv) / amax, a_out, tid, nt);
        int32_t sum_a = fitq_block_sum(local_sum, red, tid, nt);
        if (tid == 0u) {
            *amax_out = amax;
            *suma_out = sum_a;
        }
        return;
    }

    for (uint32_t base = 0u; base < k; base += rot_in) {
        local_max = fmaxf(
            local_max,
            fitq_load_had_block(x_row, x_bf16, base, rot_in, sign_in, smem, tid, nt)
        );
    }
    float raw_amax = fitq_block_max(local_max, red, tid, nt);
    float amax = fmaxf(raw_amax * inv, 1e-8f);
    float scale = (127.0f * inv) / amax;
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

// Vectorized uint4 plain8 GEMM block (256 threads = 8 warps).
template <int BM, bool SPLIT = false>
__device__ __forceinline__ void fitq_plain8_block(
    const uint8_t* streams,
    const uint16_t* s_row,
    const uint8_t* prep,
    uint64_t meta_off,
    void* y,
    float* y_smem,
    int32_t* part_out,
    uint32_t kt_start,
    uint32_t kt_end,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t n,
    uint32_t k,
    uint32_t out_base,
    uint32_t ob,
    uint32_t rot_out,
    uint32_t y_bf16
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t j_start = SPLIT ? kt_start : 0u;
    uint32_t j_end = SPLIT ? kt_end : (k >> 4);
    const uint8_t* a_base = prep + (uint64_t)m_base * (uint64_t)k;
    const uint8_t* meta_base = prep + meta_off + (uint64_t)m_base * 8ull;
    if (BM == 1 && ob >= 32u) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a_base);
        float amax0 = SPLIT ? 0.0f : *reinterpret_cast<const float*>(meta_base);
        int32_t suma0 = SPLIT ? 0 : *reinterpret_cast<const int32_t*>(meta_base + 4ull);
        uint64_t row_u4 = (uint64_t)(k >> 4);
        for (uint32_t lr0 = warp; lr0 < ob; lr0 += 32u) {
            uint32_t r0 = out_base + lr0;
            const uint4* w0 = reinterpret_cast<const uint4*>(streams + (uint64_t)r0 * (uint64_t)k);
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (uint32_t j = j_start + lane; j < j_end; j += 32u) {
                uint4 av = __ldg(a4 + j);
                const uint4* wp = w0 + j;
                uint4 wv = __ldg(wp);
                a0 = fitq_dp4a_su(av.x, wv.x, a0);
                a0 = fitq_dp4a_su(av.y, wv.y, a0);
                a0 = fitq_dp4a_su(av.z, wv.z, a0);
                a0 = fitq_dp4a_su(av.w, wv.w, a0);
                wp += 8ull * row_u4;
                wv = __ldg(wp);
                a1 = fitq_dp4a_su(av.x, wv.x, a1);
                a1 = fitq_dp4a_su(av.y, wv.y, a1);
                a1 = fitq_dp4a_su(av.z, wv.z, a1);
                a1 = fitq_dp4a_su(av.w, wv.w, a1);
                wp += 8ull * row_u4;
                wv = __ldg(wp);
                a2 = fitq_dp4a_su(av.x, wv.x, a2);
                a2 = fitq_dp4a_su(av.y, wv.y, a2);
                a2 = fitq_dp4a_su(av.z, wv.z, a2);
                a2 = fitq_dp4a_su(av.w, wv.w, a2);
                wp += 8ull * row_u4;
                wv = __ldg(wp);
                a3 = fitq_dp4a_su(av.x, wv.x, a3);
                a3 = fitq_dp4a_su(av.y, wv.y, a3);
                a3 = fitq_dp4a_su(av.z, wv.z, a3);
                a3 = fitq_dp4a_su(av.w, wv.w, a3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane == 0u) {
                if (SPLIT) {
                    part_out[r0] = a0;
                    part_out[r0 + 8u] = a1;
                    part_out[r0 + 16u] = a2;
                    part_out[r0 + 24u] = a3;
                } else {
                    float y0 = trellis::fitq::epilogue(a0, suma0, amax0, 7u, 32768, 1.0f, fitq_f16(s_row[r0]));
                    float y1 = trellis::fitq::epilogue(a1, suma0, amax0, 7u, 32768, 1.0f, fitq_f16(s_row[r0 + 8u]));
                    float y2 = trellis::fitq::epilogue(a2, suma0, amax0, 7u, 32768, 1.0f, fitq_f16(s_row[r0 + 16u]));
                    float y3 = trellis::fitq::epilogue(a3, suma0, amax0, 7u, 32768, 1.0f, fitq_f16(s_row[r0 + 24u]));
                    if (rot_out > 1u) {
                        y_smem[lr0] = y0;
                        y_smem[lr0 + 8u] = y1;
                        y_smem[lr0 + 16u] = y2;
                        y_smem[lr0 + 24u] = y3;
                    } else {
                        fitq_store_y(y, m_base * n + r0, y0, y_bf16);
                        fitq_store_y(y, m_base * n + r0 + 8u, y1, y_bf16);
                        fitq_store_y(y, m_base * n + r0 + 16u, y2, y_bf16);
                        fitq_store_y(y, m_base * n + r0 + 24u, y3, y_bf16);
                    }
                }
            }
        }
        return;
    }
    for (uint32_t lr0 = warp; lr0 < ob; lr0 += 16u) {
        uint32_t r0 = out_base + lr0;
        uint32_t r1 = r0 + 8u;
        const uint4* w0 = reinterpret_cast<const uint4*>(streams + (uint64_t)r0 * (uint64_t)k);
        const uint4* w1 = reinterpret_cast<const uint4*>(streams + (uint64_t)r1 * (uint64_t)k);
        int32_t acc0[BM];
        int32_t acc1[BM];
        #pragma unroll
        for (int b = 0; b < BM; b++) {
            acc0[b] = 0;
            acc1[b] = 0;
        }
        for (uint32_t j = j_start + lane; j < j_end; j += 32u) {
            uint4 wv0 = __ldg(w0 + j);
            uint4 wv1 = __ldg(w1 + j);
            #pragma unroll
            for (int b = 0; b < BM; b++) {
                uint32_t bb = ((uint32_t)b < m_cnt) ? (uint32_t)b : (m_cnt - 1u);
                const uint4* a4 = reinterpret_cast<const uint4*>(a_base + (uint64_t)bb * (uint64_t)k);
                uint4 av = __ldg(a4 + j);
                acc0[b] = fitq_dp4a_su(av.x, wv0.x, acc0[b]);
                acc0[b] = fitq_dp4a_su(av.y, wv0.y, acc0[b]);
                acc0[b] = fitq_dp4a_su(av.z, wv0.z, acc0[b]);
                acc0[b] = fitq_dp4a_su(av.w, wv0.w, acc0[b]);
                acc1[b] = fitq_dp4a_su(av.x, wv1.x, acc1[b]);
                acc1[b] = fitq_dp4a_su(av.y, wv1.y, acc1[b]);
                acc1[b] = fitq_dp4a_su(av.z, wv1.z, acc1[b]);
                acc1[b] = fitq_dp4a_su(av.w, wv1.w, acc1[b]);
            }
        }
        float sr0 = SPLIT ? 0.0f : fitq_f16(s_row[r0]);
        float sr1 = SPLIT ? 0.0f : fitq_f16(s_row[r1]);
        #pragma unroll
        for (int b = 0; b < BM; b++) {
            int32_t v0 = acc0[b];
            int32_t v1 = acc1[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0u) {
                if (SPLIT) {
                    part_out[r0] = v0;
                    part_out[r1] = v1;
                } else if ((uint32_t)b < m_cnt) {
                    float am = *reinterpret_cast<const float*>(meta_base + (uint64_t)b * 8ull);
                    int32_t sa = *reinterpret_cast<const int32_t*>(meta_base + (uint64_t)b * 8ull + 4ull);
                    float y0 = trellis::fitq::epilogue(v0, sa, am, 7u, 32768, 1.0f, sr0);
                    float y1 = trellis::fitq::epilogue(v1, sa, am, 7u, 32768, 1.0f, sr1);
                    if (rot_out > 1u) {
                        y_smem[b * ob + lr0] = y0;
                        y_smem[b * ob + lr0 + 8u] = y1;
                    } else {
                        fitq_store_y(y, (m_base + (uint32_t)b) * n + r0, y0, y_bf16);
                        fitq_store_y(y, (m_base + (uint32_t)b) * n + r1, y1, y_bf16);
                    }
                }
            }
        }
    }
}

// 8-way K-parallel packed FITQ block on 8 warps.
template <int CODE, int BM, bool SPLIT = false>
__device__ __forceinline__ void fitq_packed_block(
    const uint8_t* streams,
    const uint16_t* s_row,
    const uint8_t* prep,
    uint64_t meta_off,
    float unit,
    void* y,
    float* y_smem,
    int32_t k_red[2][8][16],
    int32_t* part_out,
    uint32_t kt_start,
    uint32_t kt_end,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t n,
    uint32_t k,
    uint32_t out_base,
    uint32_t ob,
    uint32_t rot_out,
    uint32_t y_bf16
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r_lo = lane >> 2;
    uint32_t r_hi = r_lo + 8u;
    uint32_t lane4 = lane & 3u;
    uint32_t kt = k >> 4;
    uint32_t tj_s = SPLIT ? kt_start : 0u;
    uint32_t tj_e = SPLIT ? kt_end : kt;
    constexpr uint32_t TW = (CODE == 0) ? 16u
                          : (CODE == 1) ? 20u
                          : (CODE == 2) ? 24u
                          : (CODE == 3) ? 28u
                          : (CODE == 4) ? 32u
                          : (CODE == 5) ? 40u
                                        : 48u;
    constexpr int32_t C256 = (CODE <= 2) ? 32347
                           : (CODE == 3) ? 5376
                           : (CODE == 4) ? 7296
                           : (CODE == 5) ? 29312
                                         : 28800;
    trellis::fitq::step st_lo = trellis::fitq::make_step<CODE>((r_lo << 2) | lane4);
    const uint32_t* sbase = reinterpret_cast<const uint32_t*>(streams);
    const uint8_t* a_base = prep + (uint64_t)m_base * (uint64_t)k;
    const uint8_t* meta_base = prep + meta_off + (uint64_t)m_base * 8ull;

    uint32_t buf = 0u;
    if (BM == 1 && ob >= 32u) {
        const uint32_t* a0_ptr = reinterpret_cast<const uint32_t*>(a_base);
        float amax0 = SPLIT ? 0.0f : *reinterpret_cast<const float*>(meta_base);
        int32_t suma0 = SPLIT ? 0 : *reinterpret_cast<const int32_t*>(meta_base + 4ull);
        uint64_t tile_stride = (uint64_t)kt * (uint64_t)TW;
        for (uint32_t lr0 = 0u; lr0 < ob; lr0 += 32u) {
            uint32_t ti = (out_base + lr0) >> 4;
            const uint32_t* row0 = sbase + (uint64_t)ti * tile_stride;
            const uint32_t* row1 = row0 + tile_stride;
            int32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;

            for (uint32_t tj = tj_s + warp; tj < tj_e; tj += 8u) {
                uint32_t av = __ldg(a0_ptr + ((tj << 2) | lane4));
                const uint32_t* t0 = row0 + (uint64_t)tj * (uint64_t)TW;
                a0_lo = fitq_dp4a_su(av, trellis::fitq::decode_step<CODE>(t0, st_lo), a0_lo);
                a0_hi = fitq_dp4a_su(av, trellis::fitq::decode_step<CODE, true>(t0, st_lo), a0_hi);
                const uint32_t* t1 = row1 + (uint64_t)tj * (uint64_t)TW;
                a1_lo = fitq_dp4a_su(av, trellis::fitq::decode_step<CODE>(t1, st_lo), a1_lo);
                a1_hi = fitq_dp4a_su(av, trellis::fitq::decode_step<CODE, true>(t1, st_lo), a1_hi);
            }

            a0_lo += __shfl_xor_sync(0xFFFFFFFFu, a0_lo, 1);
            a0_lo += __shfl_xor_sync(0xFFFFFFFFu, a0_lo, 2);
            a0_hi += __shfl_xor_sync(0xFFFFFFFFu, a0_hi, 1);
            a0_hi += __shfl_xor_sync(0xFFFFFFFFu, a0_hi, 2);
            a1_lo += __shfl_xor_sync(0xFFFFFFFFu, a1_lo, 1);
            a1_lo += __shfl_xor_sync(0xFFFFFFFFu, a1_lo, 2);
            a1_hi += __shfl_xor_sync(0xFFFFFFFFu, a1_hi, 1);
            a1_hi += __shfl_xor_sync(0xFFFFFFFFu, a1_hi, 2);
            if (lane4 == 0u) {
                k_red[0][warp][r_lo] = a0_lo;
                k_red[0][warp][r_hi] = a0_hi;
                k_red[1][warp][r_lo] = a1_lo;
                k_red[1][warp][r_hi] = a1_hi;
            }
            __syncthreads();
            if (tid < 32u) {
                uint32_t which = tid >> 4;
                uint32_t tr = tid & 15u;
                int32_t sum = k_red[which][0][tr] + k_red[which][1][tr]
                            + k_red[which][2][tr] + k_red[which][3][tr]
                            + k_red[which][4][tr] + k_red[which][5][tr]
                            + k_red[which][6][tr] + k_red[which][7][tr];
                uint32_t r = out_base + lr0 + tid;
                if (SPLIT) {
                    part_out[r] = sum;
                } else {
                    float sr = fitq_f16(s_row[r]);
                    float y_tilde = trellis::fitq::epilogue(sum, suma0, amax0, CODE, C256, unit, sr);
                    if (rot_out > 1u) {
                        y_smem[lr0 + tid] = y_tilde;
                    } else {
                        fitq_store_y(y, m_base * n + r, y_tilde, y_bf16);
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    for (uint32_t lr0 = 0u; lr0 < ob; lr0 += 16u) {
        uint32_t ti = (out_base + lr0) >> 4;
        const uint32_t* tile_row = sbase + (uint64_t)ti * (uint64_t)kt * (uint64_t)TW;
        int32_t acc_lo[BM];
        int32_t acc_hi[BM];
        #pragma unroll
        for (int b = 0; b < BM; b++) {
            acc_lo[b] = 0;
            acc_hi[b] = 0;
        }

        for (uint32_t tj = tj_s + warp; tj < tj_e; tj += 8u) {
            const uint32_t* tptr = tile_row + (uint64_t)tj * (uint64_t)TW;
            uint32_t q_lo = trellis::fitq::decode_step<CODE>(tptr, st_lo);
            uint32_t q_hi = trellis::fitq::decode_step<CODE, true>(tptr, st_lo);
            uint32_t col4 = (tj << 2) | lane4;
            #pragma unroll
            for (int b = 0; b < BM; b++) {
                uint32_t bb = ((uint32_t)b < m_cnt) ? (uint32_t)b : (m_cnt - 1u);
                const uint32_t* ap = reinterpret_cast<const uint32_t*>(a_base + (uint64_t)bb * (uint64_t)k);
                uint32_t av = __ldg(ap + col4);
                acc_lo[b] = fitq_dp4a_su(av, q_lo, acc_lo[b]);
                acc_hi[b] = fitq_dp4a_su(av, q_hi, acc_hi[b]);
            }
        }

        #pragma unroll
        for (int b = 0; b < BM; b++) {
            int32_t v_lo = acc_lo[b];
            int32_t v_hi = acc_hi[b];
            v_lo += __shfl_xor_sync(0xFFFFFFFFu, v_lo, 1);
            v_lo += __shfl_xor_sync(0xFFFFFFFFu, v_lo, 2);
            v_hi += __shfl_xor_sync(0xFFFFFFFFu, v_hi, 1);
            v_hi += __shfl_xor_sync(0xFFFFFFFFu, v_hi, 2);
            if (lane4 == 0u) {
                k_red[buf][warp][r_lo] = v_lo;
                k_red[buf][warp][r_hi] = v_hi;
            }
            __syncthreads();
            if (tid < 16u) {
                int32_t sum = k_red[buf][0][tid] + k_red[buf][1][tid]
                            + k_red[buf][2][tid] + k_red[buf][3][tid]
                            + k_red[buf][4][tid] + k_red[buf][5][tid]
                            + k_red[buf][6][tid] + k_red[buf][7][tid];
                uint32_t r = out_base + lr0 + tid;
                if (SPLIT) {
                    part_out[r] = sum;
                } else if ((uint32_t)b < m_cnt) {
                    float am = *reinterpret_cast<const float*>(meta_base + (uint64_t)b * 8ull);
                    int32_t sa = *reinterpret_cast<const int32_t*>(meta_base + (uint64_t)b * 8ull + 4ull);
                    float sr = fitq_f16(s_row[r]);
                    float y_tilde = trellis::fitq::epilogue(sum, sa, am, CODE, C256, unit, sr);
                    if (rot_out > 1u) {
                        y_smem[b * ob + lr0 + tid] = y_tilde;
                    } else {
                        fitq_store_y(y, (m_base + (uint32_t)b) * n + r, y_tilde, y_bf16);
                    }
                }
            }
            buf ^= 1u;
        }
    }
}

// Output Hadamard rotation and sign flip for `m_cnt` rows.
__device__ __forceinline__ void fitq_rot_out_store(
    float* y_smem,
    const uint32_t* out_signs,
    void* y,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t n,
    uint32_t out_base,
    uint32_t ob,
    uint32_t rot_out,
    uint32_t y_bf16,
    const uint32_t* slot_list = nullptr
) {
    uint32_t tid = threadIdx.x;
    __syncthreads();
    for (uint32_t b = 0u; b < m_cnt; b++) {
        float* row_s = y_smem + b * ob;
        for (uint32_t sub = 0u; sub < ob; sub += rot_out) {
            fitq_hadamard(row_s + sub, rot_out, tid, blockDim.x);
        }
        if (tid < ob) {
            uint32_t r = out_base + tid;
            float val = row_s[tid] * fitq_sign(out_signs, r);
            uint32_t dst_row = slot_list ? slot_list[m_base + b] : (m_base + b);
            fitq_store_y(y, dst_row * n + r, val, y_bf16);
        }
        __syncthreads();
    }
}

template <u32 NT>
union alignas(16) FitqMmaSmem {
    u32 b[2][NT][2][32];
    float y[8 * 128];
};

// Tensor-Core m16n8k32 u8*s8 prefill block for 128 rows.
template <int CODE, u32 NT, bool IS_MOE = false>
__device__ __forceinline__ void fitq_mma_block(
    const uint8_t* w,
    const uint8_t* prep,
    void* y,
    FitqMmaSmem<NT>& smem,
    uint32_t m,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t n,
    uint32_t k,
    uint32_t out_base,
    uint32_t y_bf16,
    uint32_t expert = 0u,
    const uint32_t* slots = nullptr
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t r_lo = lane >> 2u;
    uint32_t lane4 = lane & 3u;
    uint32_t warp_r = warp << 4u;

    int d[NT][4];
    #pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        d[ti][0] = 0;
        d[ti][1] = 0;
        d[ti][2] = 0;
        d[ti][3] = 0;
    }

    uint32_t b_tok = (warp << 3u) + r_lo;
    uint32_t b_idx = (b_tok < m_cnt) ? b_tok : (m_cnt - 1u);
    uint32_t b_row = IS_MOE ? slots[b_idx] : (m_base + b_idx);
    const uint32_t* a_row = reinterpret_cast<const uint32_t*>(prep + (uint64_t)b_row * (uint64_t)k);

    if (warp < NT) {
        smem.b[0][warp][0][lane] = __ldg(a_row + lane4);
        smem.b[0][warp][1][lane] = __ldg(a_row + 4u + lane4);
    }
    __syncthreads();

    constexpr uint32_t TW = (CODE == 0) ? 16u
                          : (CODE == 1) ? 20u
                          : (CODE == 2) ? 24u
                          : (CODE == 3) ? 28u
                          : (CODE == 4) ? 32u
                          : (CODE == 5) ? 40u
                                        : 48u;
    constexpr int C256 = (CODE <= 2) ? 32347
                       : (CODE == 3) ? 5376
                       : (CODE == 4) ? 7296
                       : (CODE == 5) ? 29312
                       : (CODE == 6) ? 28800
                                     : 32768;
    trellis::fitq::step st_lo = {};
    if constexpr (CODE < 7) {
        st_lo = trellis::fitq::make_step<CODE>((r_lo << 2u) | lane4);
    }
    const uint8_t* streams = IS_MOE
        ? (w + *reinterpret_cast<const uint64_t*>(w + 32u + (uint64_t)expert * 16ull))
        : (w + 32u);
    uint32_t kt = k >> 4u;
    const uint32_t* tile_row = reinterpret_cast<const uint32_t*>(streams)
        + (uint64_t)((out_base + warp_r) >> 4u) * (uint64_t)kt * (uint64_t)TW;

    uint32_t buf = 0u;
    uint32_t k32_n = k >> 5u;
    for (uint32_t k32 = 0u; k32 < k32_n; k32++) {
        uint32_t next_buf = buf ^ 1u;
        if (k32 + 1u < k32_n && warp < NT) {
            const uint32_t* ap = a_row + ((k32 + 1u) << 3u);
            smem.b[next_buf][warp][0][lane] = __ldg(ap + lane4);
            smem.b[next_buf][warp][1][lane] = __ldg(ap + 4u + lane4);
        }

        u32 a[4];
        if constexpr (CODE == 7) {
            uint32_t r_lo_g = out_base + warp_r + r_lo;
            const uint32_t* w_lo = reinterpret_cast<const uint32_t*>(
                streams + (uint64_t)r_lo_g * (uint64_t)k
            ) + (k32 << 3u);
            const uint32_t* w_hi = reinterpret_cast<const uint32_t*>(
                streams + (uint64_t)(r_lo_g + 8u) * (uint64_t)k
            ) + (k32 << 3u);
            a[0] = __ldg(w_lo + lane4);
            a[1] = __ldg(w_hi + lane4);
            a[2] = __ldg(w_lo + 4u + lane4);
            a[3] = __ldg(w_hi + 4u + lane4);
        } else {
            const uint32_t* t0 = tile_row + (uint64_t)(k32 << 1u) * (uint64_t)TW;
            const uint32_t* t1 = t0 + TW;
            a[0] = trellis::fitq::decode_step<CODE>(t0, st_lo);
            a[1] = trellis::fitq::decode_step<CODE, true>(t0, st_lo);
            a[2] = trellis::fitq::decode_step<CODE>(t1, st_lo);
            a[3] = trellis::fitq::decode_step<CODE, true>(t1, st_lo);
        }

        #pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 bv = make_uint2(smem.b[buf][ti][0][lane], smem.b[buf][ti][1][lane]);
            trellis::mma_i8_m16n8k32<true>(d[ti], a, bv);
        }
        __syncthreads();
        buf = next_buf;
    }

    uint32_t r_hi = r_lo + 8u;
    uint32_t r_lo_g = out_base + warp_r + r_lo;
    uint32_t r_hi_g = out_base + warp_r + r_hi;
    uint64_t meta_off = ((uint64_t)m * (uint64_t)k + 15ull) & ~15ull;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w);
    uint32_t rot_in = IS_MOE ? hdr[3] : hdr[2];
    uint32_t rot_out = IS_MOE ? hdr[4] : hdr[3];
    float unit = IS_MOE
        ? __uint_as_float(*reinterpret_cast<const uint32_t*>(w + 32u + (uint64_t)expert * 16ull + 12u))
        : __uint_as_float(hdr[4]);
    uint32_t stream_len = trellis::fitq::stream_bytes(CODE, n, k);
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5u) * 4u) : 0u;
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(
        streams + stream_len + n * 2u + sin_len
    );

    float sr_lo = fitq_f16(s_row[r_lo_g]);
    float sr_hi = fitq_f16(s_row[r_hi_g]);
    const uint8_t* meta_base = prep + meta_off;
    uint32_t c0 = lane4 << 1u;
    uint32_t c1 = c0 + 1u;

    #pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        uint32_t t_base = ti << 3u;
        if (t_base >= m_cnt) break;
        uint32_t t_cnt = m_cnt - t_base;
        if (t_cnt > 8u) t_cnt = 8u;

        uint32_t m0_l = t_base + c0;
        uint32_t m1_l = t_base + c1;
        uint32_t m0_row = (m0_l < m_cnt) ? (IS_MOE ? slots[m0_l] : (m_base + m0_l)) : 0u;
        uint32_t m1_row = (m1_l < m_cnt) ? (IS_MOE ? slots[m1_l] : (m_base + m1_l)) : 0u;
        float y_lo0 = 0.0f, y_hi0 = 0.0f, y_lo1 = 0.0f, y_hi1 = 0.0f;
        if (m0_l < m_cnt) {
            float am0 = *reinterpret_cast<const float*>(meta_base + (uint64_t)m0_row * 8ull);
            int sa0 = *reinterpret_cast<const int*>(meta_base + (uint64_t)m0_row * 8ull + 4ull);
            y_lo0 = trellis::fitq::epilogue(d[ti][0], sa0, am0, CODE, C256, unit, sr_lo);
            y_hi0 = trellis::fitq::epilogue(d[ti][2], sa0, am0, CODE, C256, unit, sr_hi);
        }
        if (m1_l < m_cnt) {
            float am1 = *reinterpret_cast<const float*>(meta_base + (uint64_t)m1_row * 8ull);
            int sa1 = *reinterpret_cast<const int*>(meta_base + (uint64_t)m1_row * 8ull + 4ull);
            y_lo1 = trellis::fitq::epilogue(d[ti][1], sa1, am1, CODE, C256, unit, sr_lo);
            y_hi1 = trellis::fitq::epilogue(d[ti][3], sa1, am1, CODE, C256, unit, sr_hi);
        }
        if (rot_out > 1u) {
            if (c0 < t_cnt) {
                smem.y[c0 * 128u + warp_r + r_lo] = y_lo0;
                smem.y[c0 * 128u + warp_r + r_hi] = y_hi0;
            }
            if (c1 < t_cnt) {
                smem.y[c1 * 128u + warp_r + r_lo] = y_lo1;
                smem.y[c1 * 128u + warp_r + r_hi] = y_hi1;
            }
            fitq_rot_out_store(
                smem.y,
                out_signs,
                y,
                IS_MOE ? t_base : (m_base + t_base),
                t_cnt,
                n,
                out_base,
                128u,
                rot_out,
                y_bf16,
                IS_MOE ? slots : nullptr
            );
        } else {
            if (m0_l < m_cnt) {
                fitq_store_y(y, m0_row * n + r_lo_g, y_lo0, y_bf16);
                fitq_store_y(y, m0_row * n + r_hi_g, y_hi0, y_bf16);
            }
            if (m1_l < m_cnt) {
                fitq_store_y(y, m1_row * n + r_lo_g, y_lo1, y_bf16);
                fitq_store_y(y, m1_row * n + r_hi_g, y_hi1, y_bf16);
            }
        }
    }
}
