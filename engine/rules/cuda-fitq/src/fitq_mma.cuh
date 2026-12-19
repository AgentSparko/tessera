// Shared FITQ 1.0 Tensor-Core m16n8k32 MMA block.
#if defined(TESSERA_CUDA)

// Tensor-Core m16n8k32 block for 128 rows using `Book`.
template <typename Book, u32 NT, bool IS_MOE = false>
__device__ __forceinline__ void fitq_mma_block(
    const uint8_t* w,
    const uint8_t* prep,
    void* y,
    trellis::MmaI8Smem<NT>& smem,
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

    uint32_t b_tok = (warp << 3u) + r_lo;
    uint32_t b_idx = (b_tok < m_cnt) ? b_tok : (m_cnt - 1u);
    uint32_t b_row = IS_MOE ? slots[b_idx] : (m_base + b_idx);
    const uint32_t* a_row = reinterpret_cast<const uint32_t*>(prep + (uint64_t)b_row * (uint64_t)k);
    const uint8_t* streams = IS_MOE
        ? (w + *reinterpret_cast<const uint64_t*>(w + 32u + (uint64_t)expert * 16ull))
        : (w + 32u);

    int d[NT][4];
    trellis::mma_i8_k_loop<Book, NT>(streams, a_row, smem, d, out_base, k, warp, lane);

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
    uint32_t stream_len = Book::stream_len(n, k);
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
            y_lo0 = Book::epilogue(d[ti][0], sa0, am0, unit, sr_lo);
            y_hi0 = Book::epilogue(d[ti][2], sa0, am0, unit, sr_hi);
        }
        if (m1_l < m_cnt) {
            float am1 = *reinterpret_cast<const float*>(meta_base + (uint64_t)m1_row * 8ull);
            int sa1 = *reinterpret_cast<const int*>(meta_base + (uint64_t)m1_row * 8ull + 4ull);
            y_lo1 = Book::epilogue(d[ti][1], sa1, am1, unit, sr_lo);
            y_hi1 = Book::epilogue(d[ti][3], sa1, am1, unit, sr_hi);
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
#endif
