// Tiled 3x3 convolution over gathered neighbours.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <tessera/1/e4m3>

using namespace metal;

static inline float nb_load_f32(device const uchar* base, ulong idx, uint fmt) {
    if (fmt == 0u) {
        return reinterpret_cast<device const float*>(base)[idx];
    }
    if (fmt == 1u) {
        ushort bits = reinterpret_cast<device const ushort*>(base)[idx];
        return as_type<float>(uint(bits) << 16);
    }
    if (fmt == 2u) {
        return float(reinterpret_cast<device const half*>(base)[idx]);
    }
    return FP8_LUT[base[idx]];
}

static inline void nb_store_f32(device uchar* base, ulong idx, float val, uint fmt) {
    if (fmt == 0u) {
        reinterpret_cast<device float*>(base)[idx] = val;
    } else if (fmt == 1u) {
        uint bits = as_type<uint>(val);
        uint lsb = (bits >> 16) & 1u;
        uint rounded = bits + 0x7FFFu + lsb;
        ushort bf = ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            ? ushort((bits >> 16) | 0x0040u)
            : ushort(rounded >> 16);
        reinterpret_cast<device ushort*>(base)[idx] = bf;
    } else {
        reinterpret_cast<device half*>(base)[idx] = half(val);
    }
}

static inline float4 nb_load4_f32(device const uchar* base, ulong idx, uint fmt) {
    if (fmt == 0u) {
        return *reinterpret_cast<device const packed_float4*>(base + idx * 4ul);
    }
    if (fmt == 1u) {
        ushort4 u = *reinterpret_cast<device const packed_ushort4*>(base + idx * 2ul);
        return float4(
            as_type<float>(uint(u.x) << 16),
            as_type<float>(uint(u.y) << 16),
            as_type<float>(uint(u.z) << 16),
            as_type<float>(uint(u.w) << 16)
        );
    }
    if (fmt == 2u) {
        return float4(*reinterpret_cast<device const packed_half4*>(base + idx * 2ul));
    }
    uchar4 b = *reinterpret_cast<device const packed_uchar4*>(base + idx);
    return float4(FP8_LUT[b.x], FP8_LUT[b.y], FP8_LUT[b.z], FP8_LUT[b.w]);
}

static inline void nb_mma_step(
    threadgroup float (&As)[NB_TILE][NB_PITCH],
    threadgroup float (&Bs)[NB_TILE][NB_PITCH],
    thread simdgroup_float8x8& c00,
    thread simdgroup_float8x8& c01,
    thread simdgroup_float8x8& c10,
    thread simdgroup_float8x8& c11,
    uint sg_r,
    uint sg_c
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < NB_TILE; kk += 8u) {
        simdgroup_float8x8 ma0, ma1, mb0, mb1;
        simdgroup_load(ma0, &As[sg_r][kk], NB_PITCH);
        simdgroup_load(ma1, &As[sg_r + 8u][kk], NB_PITCH);
        simdgroup_load(mb0, &Bs[sg_c][kk], NB_PITCH, 0ul, true);
        simdgroup_load(mb1, &Bs[sg_c + 8u][kk], NB_PITCH, 0ul, true);
        simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
        simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
        simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
        simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void nb_epilogue(
    threadgroup float (&As)[NB_TILE][NB_PITCH],
    simdgroup_float8x8 c00,
    simdgroup_float8x8 c01,
    simdgroup_float8x8 c10,
    simdgroup_float8x8 c11,
    device uchar* out,
    uint tid,
    uint sg_r,
    uint sg_c,
    uint row0,
    uint col0,
    uint total_rows,
    uint cout,
    uint o_fmt
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c00, &As[sg_r][sg_c], NB_PITCH);
    simdgroup_store(c01, &As[sg_r][sg_c + 8u], NB_PITCH);
    simdgroup_store(c10, &As[sg_r + 8u][sg_c], NB_PITCH);
    simdgroup_store(c11, &As[sg_r + 8u][sg_c + 8u], NB_PITCH);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r_base = tid >> 2;
    uint c_base = (tid & 3u) * 8u;
    uint row = row0 + r_base;
    if (row < total_rows) {
        ulong row_off = ulong(row) * ulong(cout);
        for (uint j = 0u; j < 8u; ++j) {
            uint co = col0 + c_base + j;
            if (co < cout) {
                nb_store_f32(out, row_off + ulong(co), As[r_base][c_base + j], o_fmt);
            }
        }
    }
}

template<bool ALIGNED>
static inline void nb_mma_run(
    threadgroup float (&As)[NB_TILE][NB_PITCH],
    threadgroup float (&Bs)[NB_TILE][NB_PITCH],
    device const uchar* x,
    device const uint* ids,
    device const uchar* w,
    device uchar* out,
    uint total_rows,
    uint pixels,
    uint cin,
    uint cout,
    uint flags,
    uint2 tgid,
    uint tid,
    uint sg_id
) {
    uint x_fmt = flags & 3u;
    uint w_fmt = (flags >> 2) & 3u;
    uint o_fmt = (flags >> 4) & 3u;

    uint col0 = tgid.x * NB_TILE;
    uint row0 = tgid.y * NB_TILE;
    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 16u;
    uint k_total = NB_TAPS * cin;

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

    uint ld_row = tid >> 3;
    uint ld_k = (tid & 7u) << 2;
    uint row_a0 = row0 + ld_row;
    uint row_a1 = row0 + ld_row + 16u;
    uint p0 = (row_a0 < total_rows) ? (row_a0 % pixels) : 0u;
    uint p1 = (row_a1 < total_rows) ? (row_a1 % pixels) : 0u;
    ulong first0 = ulong(row_a0 - p0) * ulong(cin);
    ulong first1 = ulong(row_a1 - p1) * ulong(cin);
    uint co0 = col0 + ld_row;
    uint co1 = col0 + ld_row + 16u;
    ulong w_row0 = ulong(co0) * ulong(k_total);
    ulong w_row1 = ulong(co1) * ulong(k_total);

    if (ALIGNED) {
        for (uint t = 0u; t < NB_TAPS; ++t) {
            uint id0 = (row_a0 < total_rows) ? ids[ulong(p0) * ulong(NB_TAPS) + ulong(t)] : pixels;
            uint id1 = (row_a1 < total_rows) ? ids[ulong(p1) * ulong(NB_TAPS) + ulong(t)] : pixels;
            ulong tap_off = ulong(t) * ulong(cin);
            for (uint c0 = 0u; c0 < cin; c0 += NB_TILE) {
                ulong c_idx = ulong(c0 + ld_k);
                float4 va0 = (id0 < pixels)
                    ? nb_load4_f32(x, first0 + ulong(id0) * ulong(cin) + c_idx, x_fmt)
                    : float4(0.0f);
                float4 va1 = (id1 < pixels)
                    ? nb_load4_f32(x, first1 + ulong(id1) * ulong(cin) + c_idx, x_fmt)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(&As[ld_row][ld_k]) = va0;
                *reinterpret_cast<threadgroup float4*>(&As[ld_row + 16u][ld_k]) = va1;

                float4 vb0 = (co0 < cout)
                    ? nb_load4_f32(w, w_row0 + tap_off + c_idx, w_fmt)
                    : float4(0.0f);
                float4 vb1 = (co1 < cout)
                    ? nb_load4_f32(w, w_row1 + tap_off + c_idx, w_fmt)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(&Bs[ld_row][ld_k]) = vb0;
                *reinterpret_cast<threadgroup float4*>(&Bs[ld_row + 16u][ld_k]) = vb1;

                nb_mma_step(As, Bs, c00, c01, c10, c11, sg_r, sg_c);
            }
        }
    } else {
        for (uint k0 = 0u; k0 < k_total; k0 += NB_TILE) {
            for (uint j = 0u; j < 4u; ++j) {
                uint k = k0 + ld_k + j;
                float va0 = 0.0f;
                float va1 = 0.0f;
                float vb0 = 0.0f;
                float vb1 = 0.0f;
                if (k < k_total) {
                    uint t = k / cin;
                    uint c = k - t * cin;
                    if (row_a0 < total_rows) {
                        uint id0 = ids[ulong(p0) * ulong(NB_TAPS) + ulong(t)];
                        if (id0 < pixels) {
                            va0 = nb_load_f32(x, first0 + ulong(id0) * ulong(cin) + ulong(c), x_fmt);
                        }
                    }
                    if (row_a1 < total_rows) {
                        uint id1 = ids[ulong(p1) * ulong(NB_TAPS) + ulong(t)];
                        if (id1 < pixels) {
                            va1 = nb_load_f32(x, first1 + ulong(id1) * ulong(cin) + ulong(c), x_fmt);
                        }
                    }
                    if (co0 < cout) {
                        vb0 = nb_load_f32(w, w_row0 + ulong(k), w_fmt);
                    }
                    if (co1 < cout) {
                        vb1 = nb_load_f32(w, w_row1 + ulong(k), w_fmt);
                    }
                }
                As[ld_row][ld_k + j] = va0;
                As[ld_row + 16u][ld_k + j] = va1;
                Bs[ld_row][ld_k + j] = vb0;
                Bs[ld_row + 16u][ld_k + j] = vb1;
            }
            nb_mma_step(As, Bs, c00, c01, c10, c11, sg_r, sg_c);
        }
    }

    nb_epilogue(As, c00, c01, c10, c11, out, tid, sg_r, sg_c, row0, col0, total_rows, cout, o_fmt);
}

/// Aligned 3x3 MMA convolution for `cin % 32 == 0`.
kernel void nb_mma_aligned(
    device const uchar* x [[buffer(0)]], device const uint* ids [[buffer(1)]],
    device const uchar* w [[buffer(2)]], device uchar* out [[buffer(3)]],
    constant uint& total_rows [[buffer(4)]], constant uint& pixels [[buffer(5)]],
    constant uint& cin [[buffer(6)]], constant uint& cout [[buffer(7)]],
    constant uint& flags [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[NB_TILE][NB_PITCH];
    threadgroup float Bs[NB_TILE][NB_PITCH];
    nb_mma_run<true>(As, Bs, x, ids, w, out, total_rows, pixels, cin, cout, flags, tgid, tid, sg_id);
}

/// General implicit-GEMM 3x3 convolution for arbitrary `cin`.
kernel void nb_mma_general(
    device const uchar* x [[buffer(0)]], device const uint* ids [[buffer(1)]],
    device const uchar* w [[buffer(2)]], device uchar* out [[buffer(3)]],
    constant uint& total_rows [[buffer(4)]], constant uint& pixels [[buffer(5)]],
    constant uint& cin [[buffer(6)]], constant uint& cout [[buffer(7)]],
    constant uint& flags [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[NB_TILE][NB_PITCH];
    threadgroup float Bs[NB_TILE][NB_PITCH];
    nb_mma_run<false>(As, Bs, x, ids, w, out, total_rows, pixels, cin, cout, flags, tgid, tid, sg_id);
}

// Arbitrary-tap implicit-GEMM near convolution with prefix-concat and fused epilogue.
constant uint NEAR_BK = 32u;
constant uint NEAR_STRIDE = 36u;
constant uint NEAR_ROW_STEP = 16u;

enum NearWKind : uint {
    NEAR_W_F16 = 0u,
    NEAR_W_F32 = 1u,
    NEAR_W_BF16 = 2u,
};

static inline float near_silu(float v) {
    return v / (1.0f + exp(clamp(-v, -80.0f, 80.0f)));
}

static inline float4 near_load_x4(device const uchar* base, ulong idx, uint x_fmt) {
    return nb_load4_f32(base, idx, x_fmt);
}

static inline half4 near_load_xh4(device const uchar* base, ulong idx, uint x_fmt) {
    if (x_fmt == 2u) {
        return half4(*reinterpret_cast<device const packed_half4*>(base + idx * 2ul));
    }
    return half4(nb_load4_f32(base, idx, x_fmt));
}

template <uint BM, uint BN, uint TM, uint TN, uint THREADS>
static inline void near_epilogue(
    device uchar* out,
    device const uchar* other,
    device const uchar* bias2,
    uint m,
    uint n,
    uint row0,
    uint col0,
    uint wm,
    uint wn,
    uint lid,
    uint mode,
    thread simdgroup_float8x8 (&acc)[TM][TN],
    threadgroup float* scratch
) {
    uint epi_bits = mode & 15u;
    uint y_fmt = (mode >> 8u) & 3u;
    if (epi_bits == 0u && y_fmt == 0u && row0 + BM <= m && col0 + BN <= n) {
        device float* out_f = reinterpret_cast<device float*>(out);
        #pragma unroll
        for (uint i = 0u; i < TM; ++i)
            #pragma unroll
            for (uint j = 0u; j < TN; ++j)
                simdgroup_store(
                    acc[i][j],
                    out_f + ulong(row0 + wm + i * 8u) * ulong(n) + ulong(col0 + wn + j * 8u),
                    n
                );
        return;
    }

    constexpr uint E_STRIDE = BN + 4u;
    constexpr uint C_STEPS = BN / 32u;
    constexpr uint R_STEP = THREADS / 32u;

    #pragma unroll
    for (uint i = 0u; i < TM; ++i)
        #pragma unroll
        for (uint j = 0u; j < TN; ++j)
            simdgroup_store(
                acc[i][j],
                scratch + (wm + i * 8u) * E_STRIDE + (wn + j * 8u),
                E_STRIDE
            );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = lid >> 5u;
    uint ec = lid & 31u;
    bool has_bias = (mode & 1u) != 0u;
    bool has_add = (mode & 2u) != 0u;
    bool has_silu = (mode & 4u) != 0u;
    bool add_after = (mode & 8u) != 0u;
    uint b_fmt = (mode >> 4u) & 3u;
    uint add_fmt = (mode >> 10u) & 3u;
    device const uchar* bp = has_add ? bias2 : other;

    float bv[C_STEPS];
    if (has_bias) {
        #pragma unroll
        for (uint cs = 0u; cs < C_STEPS; ++cs) {
            uint gc = col0 + cs * 32u + ec;
            bv[cs] = (gc < n) ? nb_load_f32(bp, ulong(gc), b_fmt) : 0.0f;
        }
    }

    #pragma unroll
    for (uint r = er; r < BM; r += R_STEP) {
        uint gr = row0 + r;
        if (gr >= m) break;
        ulong r_off = ulong(gr) * ulong(n);
        #pragma unroll
        for (uint cs = 0u; cs < C_STEPS; ++cs) {
            uint c_loc = cs * 32u + ec;
            uint gc = col0 + c_loc;
            if (gc < n) {
                float v = scratch[r * E_STRIDE + c_loc];
                if (has_bias) v += bv[cs];
                if (has_add && !add_after) v += nb_load_f32(other, r_off + ulong(gc), add_fmt);
                if (has_silu) v = near_silu(v);
                if (has_add && add_after) v += nb_load_f32(other, r_off + ulong(gc), add_fmt);
                nb_store_f32(out, r_off + ulong(gc), v, y_fmt);
            }
        }
    }
}

static inline uint2 near_tile_rc(uint tg, uint m, uint n, uint bm, uint bn, uint wbits) {
    uint tiles_m = (m + bm - 1u) / bm;
    uint tiles_n = (n + bn - 1u) / bn;
    uint band = (n * wbits >= 32u * m) ? tiles_m : min(8u, tiles_m);
    uint per_band = band * tiles_n;
    uint first = (tg / per_band) * band;
    uint height = min(band, tiles_m - first);
    return uint2(
        (first + (tg % per_band) % height) * bm,
        ((tg % per_band) / height) * bn
    );
}

template <uint WKIND, uint TM, uint TN, typename S, typename M>
static inline void near_mma_slice(
    threadgroup S* a_s,
    threadgroup S* b_s,
    uint wm,
    uint wn,
    thread simdgroup_float8x8 (&acc)[TM][TN]
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < NEAR_BK; kk += 8u) {
        if constexpr (TM >= TN) {
            M tb[TN];
            #pragma unroll
            for (uint j = 0u; j < TN; ++j)
                simdgroup_load(
                    tb[j], b_s + (wn + j * 8u) * NEAR_STRIDE + kk, NEAR_STRIDE, ulong2(0, 0), true
                );
            #pragma unroll
            for (uint i = 0u; i < TM; ++i) {
                M ta;
                simdgroup_load(ta, a_s + (wm + i * 8u) * NEAR_STRIDE + kk, NEAR_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < TN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ta, tb[j], acc[i][j]);
            }
        } else {
            M ta[TM];
            #pragma unroll
            for (uint i = 0u; i < TM; ++i)
                simdgroup_load(ta[i], a_s + (wm + i * 8u) * NEAR_STRIDE + kk, NEAR_STRIDE);
            #pragma unroll
            for (uint j = 0u; j < TN; ++j) {
                M tb;
                simdgroup_load(
                    tb, b_s + (wn + j * 8u) * NEAR_STRIDE + kk, NEAR_STRIDE, ulong2(0, 0), true
                );
                #pragma unroll
                for (uint i = 0u; i < TM; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], ta[i], tb, acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Implicit-GEMM near convolution for F16, F32, BF16 weights.
template <uint WKIND, uint BM, uint BN, uint THREADS, typename S, typename M>
static inline void near_body(
    device const uchar* x,
    device const uchar* w_raw,
    device const uint* ids,
    device const uchar* pre,
    device const uchar* other,
    device const uchar* bias2,
    device uchar* out,
    uint m,
    uint n,
    uint k,
    uint pixels,
    uint in_pixels,
    uint cin,
    uint taps,
    uint pre_pixels,
    uint mode,
    uint splits,
    uint2 tgid,
    uint lid,
    threadgroup S* a_s,
    threadgroup S* b_s,
    threadgroup float* epi_scratch
) {
    constexpr uint ROW_STEP = THREADS / 8u;
    constexpr uint SG_M = (THREADS == 256u) ? 4u : 2u;
    constexpr uint TM = (BM / SG_M) / 8u;
    constexpr uint TN = (BN / 2u) / 8u;
    constexpr uint A_ITERS = BM / ROW_STEP;
    constexpr uint B_ITERS = BN / ROW_STEP;
    constexpr uint WBITS = (WKIND == NEAR_W_F32) ? 32u : 16u;
    constexpr uint WFMT = (WKIND == NEAR_W_F16) ? 2u : ((WKIND == NEAR_W_F32) ? 0u : 1u);

    uint2 rc = near_tile_rc(tgid.x, m, n, BM, BN, WBITS);
    uint row0 = rc.x, col0 = rc.y;
    if (row0 >= m || col0 >= n) return;
    uint sid = tgid.y;
    if (sid >= splits) return;

    uint simd = lid >> 5u;
    uint wm = (simd >> 1u) * (TM * 8u);
    uint wn = (simd & 1u) * (TN * 8u);
    uint x_fmt = (mode >> 6u) & 3u;

    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint i = 0u; i < TM; ++i)
        #pragma unroll
        for (uint j = 0u; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r0 = lid >> 3u, c = (lid & 7u) << 2u;
    uint body_pixels = in_pixels - pre_pixels;
    uint total_steps = (k + NEAR_BK - 1u) / NEAR_BK;
    uint step_chunk = (total_steps + splits - 1u) / splits;
    uint s_start = sid * step_chunk;
    uint s_end = min(total_steps, s_start + step_chunk);

    if (cin == 3u && taps == 9u && pre_pixels == 0u && splits == 1u) {
        uint tap_id = lid & 7u;
        #pragma unroll
        for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint rl = r0 + ai * ROW_STEP;
            uint row = row0 + rl;
            uint dst_row = rl * NEAR_STRIDE;
            uint b = row / pixels, px = row - b * pixels;
            uint id = (row < m) ? ids[ulong(px) * 9ul + ulong(tap_id)] : in_pixels;
            if (id < in_pixels) {
                ulong x_idx = ulong(b * in_pixels + id) * 3ul;
                a_s[dst_row + tap_id * 3u] = S(nb_load_f32(x, x_idx, x_fmt));
                a_s[dst_row + tap_id * 3u + 1u] = S(nb_load_f32(x, x_idx + 1ul, x_fmt));
                a_s[dst_row + tap_id * 3u + 2u] = S(nb_load_f32(x, x_idx + 2ul, x_fmt));
            } else {
                a_s[dst_row + tap_id * 3u] = S(0.0f);
                a_s[dst_row + tap_id * 3u + 1u] = S(0.0f);
                a_s[dst_row + tap_id * 3u + 2u] = S(0.0f);
            }
            if (tap_id == 0u) {
                uint id8 = (row < m) ? ids[ulong(px) * 9ul + 8ul] : in_pixels;
                if (id8 < in_pixels) {
                    ulong x_idx = ulong(b * in_pixels + id8) * 3ul;
                    a_s[dst_row + 24u] = S(nb_load_f32(x, x_idx, x_fmt));
                    a_s[dst_row + 25u] = S(nb_load_f32(x, x_idx + 1ul, x_fmt));
                    a_s[dst_row + 26u] = S(nb_load_f32(x, x_idx + 2ul, x_fmt));
                } else {
                    a_s[dst_row + 24u] = S(0.0f);
                    a_s[dst_row + 25u] = S(0.0f);
                    a_s[dst_row + 26u] = S(0.0f);
                }
                #pragma unroll
                for (uint z = 27u; z < 32u; ++z) a_s[dst_row + z] = S(0.0f);
            }
        }
        #pragma unroll
        for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint rl = r0 + bi * ROW_STEP;
            uint dst = rl * NEAR_STRIDE + c;
            uint gc = col0 + rl;
            if (gc < n && c < 24u) {
                ulong w_base = ulong(gc) * 27ul + ulong(c);
                if constexpr (WKIND == NEAR_W_F16) {
                    *reinterpret_cast<threadgroup half4*>(b_s + dst) =
                        half4(*reinterpret_cast<device const packed_half4*>(w_raw + w_base * 2ul));
                } else {
                    *reinterpret_cast<threadgroup float4*>(b_s + dst) = nb_load4_f32(w_raw, w_base, WFMT);
                }
            } else if (gc < n && c == 24u) {
                ulong w_base = ulong(gc) * 27ul + 24ul;
                b_s[dst] = S(nb_load_f32(w_raw, w_base, WFMT));
                b_s[dst + 1u] = S(nb_load_f32(w_raw, w_base + 1ul, WFMT));
                b_s[dst + 2u] = S(nb_load_f32(w_raw, w_base + 2ul, WFMT));
                b_s[dst + 3u] = S(0.0f);
            } else {
                if constexpr (WKIND == NEAR_W_F16) {
                    *reinterpret_cast<threadgroup half4*>(b_s + dst) = half4(0.0h);
                } else {
                    *reinterpret_cast<threadgroup float4*>(b_s + dst) = float4(0.0f);
                }
            }
        }
        near_mma_slice<WKIND, TM, TN, S, M>(a_s, b_s, wm, wn, acc);
    } else if ((cin & 31u) == 0u) {
        uint c_steps = cin >> 5u;
        if (s_start < s_end) {
            uint tap_start = s_start / c_steps;
            uint tap_end = (s_end - 1u) / c_steps;
            for (uint tap = tap_start; tap <= tap_end; ++tap) {
                device const uchar* x_base[A_ITERS];
                ulong x_off[A_ITERS];
                #pragma unroll
                for (uint ai = 0u; ai < A_ITERS; ++ai) {
                    uint row = row0 + r0 + ai * ROW_STEP;
                    uint b = row / pixels, px = row - b * pixels;
                    uint id = (row < m) ? ids[ulong(px) * ulong(taps) + ulong(tap)] : in_pixels;
                    if (id < in_pixels) {
                        if (id < pre_pixels) {
                            x_base[ai] = pre;
                            x_off[ai] = ulong(b * pre_pixels + id) * ulong(cin) + ulong(c);
                        } else {
                            x_base[ai] = x;
                            x_off[ai] = ulong(b * body_pixels + (id - pre_pixels)) * ulong(cin) + ulong(c);
                        }
                    } else {
                        x_base[ai] = nullptr;
                        x_off[ai] = 0ul;
                    }
                }
                ulong t_off = ulong(tap) * ulong(cin) + ulong(c);
                uint cs0 = (tap == tap_start) ? (s_start - tap * c_steps) : 0u;
                uint cs1 = (tap == tap_end) ? (s_end - tap * c_steps) : c_steps;

                for (uint cs = cs0; cs < cs1; ++cs) {
                    uint c0 = cs << 5u;
                    #pragma unroll
                    for (uint ai = 0u; ai < A_ITERS; ++ai) {
                        uint dst = (r0 + ai * ROW_STEP) * NEAR_STRIDE + c;
                        if constexpr (WKIND == NEAR_W_F16) {
                            half4 v = (x_base[ai] != nullptr)
                                ? near_load_xh4(x_base[ai], x_off[ai] + ulong(c0), x_fmt)
                                : half4(0.0h);
                            *reinterpret_cast<threadgroup half4*>(a_s + dst) = v;
                        } else {
                            float4 v = (x_base[ai] != nullptr)
                                ? near_load_x4(x_base[ai], x_off[ai] + ulong(c0), x_fmt)
                                : float4(0.0f);
                            *reinterpret_cast<threadgroup float4*>(a_s + dst) = v;
                        }
                    }
                    #pragma unroll
                    for (uint bi = 0u; bi < B_ITERS; ++bi) {
                        uint dst = (r0 + bi * ROW_STEP) * NEAR_STRIDE + c;
                        uint gc = col0 + r0 + bi * ROW_STEP;
                        if constexpr (WKIND == NEAR_W_F16) {
                            half4 v = (gc < n)
                                ? half4(*reinterpret_cast<device const packed_half4*>(
                                    w_raw + (ulong(gc) * ulong(k) + t_off + ulong(c0)) * 2ul
                                  ))
                                : half4(0.0h);
                            *reinterpret_cast<threadgroup half4*>(b_s + dst) = v;
                        } else {
                            float4 v = (gc < n)
                                ? nb_load4_f32(w_raw, ulong(gc) * ulong(k) + t_off + ulong(c0), WFMT)
                                : float4(0.0f);
                            *reinterpret_cast<threadgroup float4*>(b_s + dst) = v;
                        }
                    }
                    near_mma_slice<WKIND, TM, TN, S, M>(a_s, b_s, wm, wn, acc);
                }
            }
        }
    } else {
        bool cin4 = (cin & 3u) == 0u;
        bool k4 = (k & 3u) == 0u;
        uint k_end = min(k, s_end * NEAR_BK);
        for (uint k0 = s_start * NEAR_BK; k0 < k_end; k0 += NEAR_BK) {
            uint kk0 = k0 + c;
            #pragma unroll
            for (uint ai = 0u; ai < A_ITERS; ++ai) {
                uint dst = (r0 + ai * ROW_STEP) * NEAR_STRIDE + c;
                uint row = row0 + r0 + ai * ROW_STEP;
                if (row < m && kk0 < k) {
                    uint b = row / pixels, px = row - b * pixels;
                    if (cin4) {
                        uint tap = kk0 / cin, coff = kk0 - tap * cin;
                        uint id = ids[ulong(px) * ulong(taps) + ulong(tap)];
                        if (id < in_pixels) {
                            device const uchar* base = (id < pre_pixels) ? pre : x;
                            ulong idx = (id < pre_pixels)
                                ? (ulong(b * pre_pixels + id) * ulong(cin) + ulong(coff))
                                : (ulong(b * body_pixels + (id - pre_pixels)) * ulong(cin) + ulong(coff));
                            if constexpr (WKIND == NEAR_W_F16) {
                                *reinterpret_cast<threadgroup half4*>(a_s + dst) = near_load_xh4(base, idx, x_fmt);
                            } else {
                                *reinterpret_cast<threadgroup float4*>(a_s + dst) = near_load_x4(base, idx, x_fmt);
                            }
                        } else {
                            if constexpr (WKIND == NEAR_W_F16) {
                                *reinterpret_cast<threadgroup half4*>(a_s + dst) = half4(0.0h);
                            } else {
                                *reinterpret_cast<threadgroup float4*>(a_s + dst) = float4(0.0f);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            uint kk = kk0 + j;
                            float val = 0.0f;
                            if (kk < k) {
                                uint tap = kk / cin, ch = kk - tap * cin;
                                uint id = ids[ulong(px) * ulong(taps) + ulong(tap)];
                                if (id < in_pixels) {
                                    device const uchar* base = (id < pre_pixels) ? pre : x;
                                    ulong idx = (id < pre_pixels)
                                        ? (ulong(b * pre_pixels + id) * ulong(cin) + ulong(ch))
                                        : (ulong(b * body_pixels + (id - pre_pixels)) * ulong(cin) + ulong(ch));
                                    val = nb_load_f32(base, idx, x_fmt);
                                }
                            }
                            a_s[dst + j] = S(val);
                        }
                    }
                } else {
                    if constexpr (WKIND == NEAR_W_F16) {
                        *reinterpret_cast<threadgroup half4*>(a_s + dst) = half4(0.0h);
                    } else {
                        *reinterpret_cast<threadgroup float4*>(a_s + dst) = float4(0.0f);
                    }
                }
            }
            #pragma unroll
            for (uint bi = 0u; bi < B_ITERS; ++bi) {
                uint dst = (r0 + bi * ROW_STEP) * NEAR_STRIDE + c;
                uint gc = col0 + r0 + bi * ROW_STEP;
                if (gc < n && kk0 < k) {
                    ulong w_base = ulong(gc) * ulong(k) + ulong(kk0);
                    if (k4) {
                        if constexpr (WKIND == NEAR_W_F16) {
                            *reinterpret_cast<threadgroup half4*>(b_s + dst) =
                                half4(*reinterpret_cast<device const packed_half4*>(w_raw + w_base * 2ul));
                        } else {
                            *reinterpret_cast<threadgroup float4*>(b_s + dst) = nb_load4_f32(w_raw, w_base, WFMT);
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            float val = (kk0 + j < k) ? nb_load_f32(w_raw, w_base + ulong(j), WFMT) : 0.0f;
                            b_s[dst + j] = S(val);
                        }
                    }
                } else {
                    if constexpr (WKIND == NEAR_W_F16) {
                        *reinterpret_cast<threadgroup half4*>(b_s + dst) = half4(0.0h);
                    } else {
                        *reinterpret_cast<threadgroup float4*>(b_s + dst) = float4(0.0f);
                    }
                }
            }
            near_mma_slice<WKIND, TM, TN, S, M>(a_s, b_s, wm, wn, acc);
        }
    }

    device uchar* out_p = (splits > 1u) ? (out + ulong(sid) * ulong(m) * ulong(n) * 4ul) : out;
    uint epi_mode = (splits > 1u) ? 0u : mode;
    near_epilogue<BM, BN, TM, TN, THREADS>(
        out_p, other, bias2, m, n, row0, col0, wm, wn, lid, epi_mode, acc, epi_scratch
    );
}

#define NEAR_ARGS \
    device const uchar* x [[buffer(0)]], \
    device const uchar* w [[buffer(1)]], \
    device const uint* ids [[buffer(2)]], \
    device const uchar* pre [[buffer(3)]], \
    device const uchar* other [[buffer(4)]], \
    device const uchar* bias2 [[buffer(5)]], \
    device uchar* out [[buffer(6)]], \
    constant uint& m [[buffer(7)]], \
    constant uint& n [[buffer(8)]], \
    constant uint& k [[buffer(9)]], \
    constant uint& pixels [[buffer(10)]], \
    constant uint& in_pixels [[buffer(11)]], \
    constant uint& cin [[buffer(12)]], \
    constant uint& taps [[buffer(13)]], \
    constant uint& pre_pixels [[buffer(14)]], \
    constant uint& mode [[buffer(15)]], \
    constant uint& splits [[buffer(16)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint lid [[thread_index_in_threadgroup]]

#define NEAR_F16_KERNEL(NAME, BM, BN, THREADS) \
kernel void NAME(NEAR_ARGS) { \
    threadgroup float scratch[BM * (BN + 4u)]; \
    threadgroup half* a_s = reinterpret_cast<threadgroup half*>(scratch); \
    near_body<NEAR_W_F16, BM, BN, THREADS, half, simdgroup_half8x8>( \
        x, w, ids, pre, other, bias2, out, \
        m, n, k, pixels, in_pixels, cin, taps, pre_pixels, mode, splits, tgid, lid, \
        a_s, a_s + BM * NEAR_STRIDE, scratch \
    ); \
}

#define NEAR_F32_KERNEL(NAME, WKIND, BM, BN) \
kernel void NAME(NEAR_ARGS) { \
    threadgroup float a_s[BM * NEAR_STRIDE]; \
    threadgroup float b_s[BN * NEAR_STRIDE]; \
    near_body<WKIND, BM, BN, 128u, float, simdgroup_float8x8>( \
        x, w, ids, pre, other, bias2, out, \
        m, n, k, pixels, in_pixels, cin, taps, pre_pixels, mode, splits, tgid, lid, \
        a_s, b_s, a_s \
    ); \
}

NEAR_F16_KERNEL(near32x32_f16, 32u, 32u, 128u)
NEAR_F16_KERNEL(near64x32_f16, 64u, 32u, 128u)
NEAR_F16_KERNEL(near32x64_f16, 32u, 64u, 128u)
NEAR_F16_KERNEL(near64x64_f16, 64u, 64u, 256u)

NEAR_F32_KERNEL(near32x32_f32, NEAR_W_F32, 32u, 32u)
NEAR_F32_KERNEL(near64x32_f32, NEAR_W_F32, 64u, 32u)
NEAR_F32_KERNEL(near32x32_bf16, NEAR_W_BF16, 32u, 32u)
NEAR_F32_KERNEL(near64x32_bf16, NEAR_W_BF16, 64u, 32u)

kernel void near_reduce_epi(
    device const float* partial [[buffer(0)]],
    device const uchar* other [[buffer(1)]],
    device const uchar* bias2 [[buffer(2)]],
    device uchar* out [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& splits [[buffer(6)]],
    constant uint& mode [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= total) return;
    bool has_bias = (mode & 1u) != 0u;
    bool has_add = (mode & 2u) != 0u;
    bool has_silu = (mode & 4u) != 0u;
    bool add_after = (mode & 8u) != 0u;
    uint b_fmt = (mode >> 4u) & 3u;
    uint y_fmt = (mode >> 8u) & 3u;
    uint add_fmt = (mode >> 10u) & 3u;
    device const uchar* bp = has_add ? bias2 : other;
    if (base + 4u <= total && (total & 3u) == 0u) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < splits; ++s) {
            acc += *reinterpret_cast<device const float4*>(partial + ulong(s) * ulong(total) + ulong(base));
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint idx = base + j;
            float v = acc[j];
            if (has_bias) v += nb_load_f32(bp, ulong(idx % n), b_fmt);
            if (has_add && !add_after) v += nb_load_f32(other, ulong(idx), add_fmt);
            if (has_silu) v = near_silu(v);
            if (has_add && add_after) v += nb_load_f32(other, ulong(idx), add_fmt);
            nb_store_f32(out, ulong(idx), v, y_fmt);
        }
        return;
    }
    for (uint j = 0u; j < 4u && base + j < total; ++j) {
        uint idx = base + j;
        float v = 0.0f;
        for (uint s = 0u; s < splits; ++s) {
            v += partial[ulong(s) * ulong(total) + ulong(idx)];
        }
        if (has_bias) v += nb_load_f32(bp, ulong(idx % n), b_fmt);
        if (has_add && !add_after) v += nb_load_f32(other, ulong(idx), add_fmt);
        if (has_silu) v = near_silu(v);
        if (has_add && add_after) v += nb_load_f32(other, ulong(idx), add_fmt);
        nb_store_f32(out, ulong(idx), v, y_fmt);
    }
}
