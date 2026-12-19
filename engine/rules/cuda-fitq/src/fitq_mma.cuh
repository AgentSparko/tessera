// Shared FITQ 1.0 Tensor-Core m16n8k32 u8*s8 MMA block.
#if defined(TESSERA_CUDA)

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
        bool has_next = (k32 + 1u < k32_n) && (warp < NT);
        u32 nb0 = 0u, nb1 = 0u;
        if (has_next) {
            const uint32_t* ap = a_row + ((k32 + 1u) << 3u);
            nb0 = __ldg(ap + lane4);
            nb1 = __ldg(ap + 4u + lane4);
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
        if (has_next) {
            smem.b[next_buf][warp][0][lane] = nb0;
            smem.b[next_buf][warp][1][lane] = nb1;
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
#endif
