// Shared FITQ 1.0 CUDA decode, Hadamard, and GEMM helpers.
using namespace tessera;
#if defined(TESSERA_CUDA)
using uint8_t = u8;
using uint16_t = u16;
using uint32_t = u32;
using uint64_t = u64;
using int8_t = signed char;
using int32_t = int;
#endif

#define FITQ_FLAG_X_BF16 (1u << 0)
#define FITQ_FLAG_Y_BF16 (1u << 1)
#ifndef FITQ_GEMM_THREADS
#define FITQ_GEMM_THREADS 256
#endif
#ifndef FITQ_MIN_BLOCKS
#define FITQ_MIN_BLOCKS 4
#endif

TESSERA_FN float fitq_load_x(const void* x, u32 idx, u32 x_bf16) {
    return trellis::load_x(x, idx, x_bf16);
}

TESSERA_FN void fitq_store_y(void* y, u32 idx, float v, u32 y_bf16) {
    trellis::store_y(y, idx, v, y_bf16);
}

TESSERA_FN float fitq_f16(u16 h) {
    return mma::f16_to_f32(u32(h));
}

template <typename T>
TESSERA_FN T fitq_ldg(const T* p) {
    return trellis::ldg(p);
}

template <typename T>
TESSERA_FN T fitq_shfl_xor(T v, int off) {
    return trellis::shfl_xor(v, off);
}

TESSERA_FN int32_t fitq_dp4a_su(u32 a_s8, u32 b_u8, int32_t c) {
    return trellis::dp4a<true>(a_s8, b_u8, c);
}

TESSERA_FN float fitq_sign(const uint32_t* bits, uint32_t i) {
    return trellis::sign_bit(bits, i);
}

template <bool SCALE = true>
TESSERA_FN float fitq_hadamard(float* smem, uint32_t n, uint32_t tid, uint32_t nt) {
    return trellis::block_hadamard<SCALE>(smem, n, tid, nt);
}

TESSERA_FN float fitq_block_max(float v, float* red, uint32_t tid, uint32_t nt) {
    return trellis::block_max(v, red, tid, nt);
}

TESSERA_FN int32_t fitq_block_sum(int32_t v, float* red, uint32_t tid, uint32_t nt) {
    return trellis::block_sum(v, red, tid, nt);
}

// Rotates one X row and quantizes to int8.
TESSERA_FN void fitq_prep_row(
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
    trellis::prep_i8_row(
        x, x_row_idx, x_bf16, k, rot_in, sign_in, prep, total_rows, dst_row, smem, tid, nt
    );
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
                uint4 av = fitq_ldg(a4 + j);
                const uint4* wp = w0 + j;
                uint4 wv = fitq_ldg(wp);
                a0 = fitq_dp4a_su(av.x, wv.x, a0);
                a0 = fitq_dp4a_su(av.y, wv.y, a0);
                a0 = fitq_dp4a_su(av.z, wv.z, a0);
                a0 = fitq_dp4a_su(av.w, wv.w, a0);
                wp += 8ull * row_u4;
                wv = fitq_ldg(wp);
                a1 = fitq_dp4a_su(av.x, wv.x, a1);
                a1 = fitq_dp4a_su(av.y, wv.y, a1);
                a1 = fitq_dp4a_su(av.z, wv.z, a1);
                a1 = fitq_dp4a_su(av.w, wv.w, a1);
                wp += 8ull * row_u4;
                wv = fitq_ldg(wp);
                a2 = fitq_dp4a_su(av.x, wv.x, a2);
                a2 = fitq_dp4a_su(av.y, wv.y, a2);
                a2 = fitq_dp4a_su(av.z, wv.z, a2);
                a2 = fitq_dp4a_su(av.w, wv.w, a2);
                wp += 8ull * row_u4;
                wv = fitq_ldg(wp);
                a3 = fitq_dp4a_su(av.x, wv.x, a3);
                a3 = fitq_dp4a_su(av.y, wv.y, a3);
                a3 = fitq_dp4a_su(av.z, wv.z, a3);
                a3 = fitq_dp4a_su(av.w, wv.w, a3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += fitq_shfl_xor(a0, off);
                a1 += fitq_shfl_xor(a1, off);
                a2 += fitq_shfl_xor(a2, off);
                a3 += fitq_shfl_xor(a3, off);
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
            uint4 wv0 = fitq_ldg(w0 + j);
            uint4 wv1 = fitq_ldg(w1 + j);
            #pragma unroll
            for (int b = 0; b < BM; b++) {
                uint32_t bb = ((uint32_t)b < m_cnt) ? (uint32_t)b : (m_cnt - 1u);
                const uint4* a4 = reinterpret_cast<const uint4*>(a_base + (uint64_t)bb * (uint64_t)k);
                uint4 av = fitq_ldg(a4 + j);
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
                v0 += fitq_shfl_xor(v0, off);
                v1 += fitq_shfl_xor(v1, off);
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

// 8-way K-parallel packed block for a `Book` policy.
template <typename Book, int BM, bool SPLIT = false>
TESSERA_FN void fitq_packed_block(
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
    trellis::packed_i8_block<Book, BM, SPLIT>(
        streams, s_row, prep, meta_off, unit, y, y_smem, k_red, part_out,
        kt_start, kt_end, m_base, m_cnt, n, k, out_base, ob, rot_out, y_bf16
    );
}

// Output Hadamard rotation and sign flip for `m_cnt` rows.
TESSERA_FN void fitq_rot_out_store(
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
    trellis::rot_out_store(
        y_smem, out_signs, y, m_base, m_cnt, n, out_base, ob, rot_out, y_bf16, slot_list
    );
}

TESSERA_FN void fitq_weight_ptrs(
    const uint8_t* streams,
    uint32_t code_id,
    uint32_t n,
    uint32_t k,
    uint32_t rot_in,
    const uint16_t*& s_row,
    const uint32_t*& out_signs
) {
    uint32_t stream_len = trellis::fitq::stream_bytes(code_id, n, k);
    s_row = reinterpret_cast<const uint16_t*>(streams + stream_len);
    uint32_t sin_len = (rot_in > 1u) ? (((k + 31u) >> 5u) * 4u) : 0u;
    out_signs = reinterpret_cast<const uint32_t*>(streams + stream_len + n * 2u + sin_len);
}

// Reduces `splits` partial int32 sums for one output tile.
__device__ __forceinline__ void fitq_reduce_block(
    const uint8_t* prep,
    const uint8_t* streams,
    const int32_t* part_slot,
    void* y,
    float* y_smem,
    uint32_t rows,
    uint32_t slot,
    uint32_t code_id,
    float unit,
    uint32_t rot_in,
    uint32_t rot_out,
    uint32_t n,
    uint32_t k,
    uint32_t out_base,
    uint32_t ob,
    uint32_t splits,
    uint32_t y_bf16
) {
    uint32_t tid = threadIdx.x;
    const uint16_t* s_row;
    const uint32_t* out_signs;
    fitq_weight_ptrs(streams, code_id, n, k, rot_in, s_row, out_signs);

    uint64_t meta_off = ((uint64_t)rows * (uint64_t)k + 15ull) & ~15ull;
    float amax = *reinterpret_cast<const float*>(prep + meta_off + (uint64_t)slot * 8ull);
    int32_t suma = *reinterpret_cast<const int32_t*>(prep + meta_off + (uint64_t)slot * 8ull + 4ull);
    int32_t c256 = trellis::fitq::centre256(code_id);

    if (tid < ob) {
        uint32_t r = out_base + tid;
        int32_t sum = 0;
        for (uint32_t sp = 0u; sp < splits; sp++) {
            sum += part_slot[(uint64_t)sp * (uint64_t)n + r];
        }
        float y_tilde = trellis::fitq::epilogue(sum, suma, amax, code_id, c256, unit, fitq_f16(s_row[r]));
        if (rot_out > 1u) {
            y_smem[tid] = y_tilde;
        } else {
            fitq_store_y(y, slot * n + r, y_tilde, y_bf16);
        }
    }

    if (rot_out > 1u) {
        fitq_rot_out_store(y_smem, out_signs, y, slot, 1u, n, out_base, ob, rot_out, y_bf16);
    }
}
