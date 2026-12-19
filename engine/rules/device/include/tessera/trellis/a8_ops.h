// Portable CUDA/ROCm int8 dot, MMA, and warp-register Hadamard primitives.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_A8_OPS_H
#define TESSERA_TRELLIS_A8_OPS_H

namespace tessera {
namespace trellis {

template <typename T>
TESSERA_FN T ldg(const T* p) {
#if defined(TESSERA_CUDA)
    return __ldg(p);
#else
    return *p;
#endif
}

template <typename T>
TESSERA_FN T shfl_xor(T v, int off) {
#if defined(TESSERA_CUDA)
    return __shfl_xor_sync(0xFFFFFFFFu, v, off);
#else
    return __shfl_xor(v, off, 32);
#endif
}

TESSERA_FN int f2i(float v) {
#if defined(TESSERA_CUDA)
    return __float2int_rn(v);
#else
    return static_cast<int>(rintf(v));
#endif
}

TESSERA_FN int clamp127(float v) {
    int q = f2i(v);
    return (q < -127) ? -127 : ((q > 127) ? 127 : q);
}

TESSERA_FN int pack_i8x4(float v0, float v1, float v2, float v3, float scale, u32& out) {
    int q0 = clamp127(v0 * scale);
    int q1 = clamp127(v1 * scale);
    int q2 = clamp127(v2 * scale);
    int q3 = clamp127(v3 * scale);
    out = (static_cast<u32>(q0) & 0xFFu)
        | ((static_cast<u32>(q1) & 0xFFu) << 8u)
        | ((static_cast<u32>(q2) & 0xFFu) << 16u)
        | ((static_cast<u32>(q3) & 0xFFu) << 24u);
    return q0 + q1 + q2 + q3;
}

// Four-lane int8 dot product: s8*u8 or s8*s8 into s32.
template <bool UNSIGNED_B = true>
TESSERA_FN int dp4a(u32 a_s8, u32 b, int c) {
#if defined(TESSERA_CUDA)
    int d;
    if constexpr (UNSIGNED_B) {
        asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_s8), "r"(b), "r"(c));
    } else {
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_s8), "r"(b), "r"(c));
    }
    return d;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) \
    || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    if constexpr (UNSIGNED_B) {
        return __builtin_amdgcn_sudot4(
            true, static_cast<int>(a_s8), false, static_cast<int>(b), c, false
        );
    } else {
        return __builtin_amdgcn_sdot4(static_cast<int>(a_s8), static_cast<int>(b), c, false);
    }
#else
    int d = c;
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        int sa = static_cast<int>(static_cast<signed char>((a_s8 >> (i * 8u)) & 0xFFu));
        int sb = UNSIGNED_B
            ? static_cast<int>((b >> (i * 8u)) & 0xFFu)
            : static_cast<int>(static_cast<signed char>((b >> (i * 8u)) & 0xFFu));
        d += sa * sb;
    }
    return d;
#endif
}

#if defined(TESSERA_CUDA)
// Int8 m16n8k32 MMA on sm_80+: u8*s8 or s8*s8 to s32.
template <bool UNSIGNED_A = false>
TESSERA_FN void mma_i8_m16n8k32(int d[4], const u32 a[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (UNSIGNED_A) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    }
#else
    (void)d; (void)a; (void)b;
#endif
}

template <u32 NT>
union alignas(16) MmaI8Smem {
    u32 b[2][NT][2][32];
    float y[8 * 128];
};

// Software-pipelined int8 m16n8k32 MMA K-loop for any `Book` policy.
template <typename Book, u32 NT>
TESSERA_FN void mma_i8_k_loop(
    const u8* streams,
    const u32* a_row,
    MmaI8Smem<NT>& smem,
    int d[NT][4],
    u32 out_base,
    u32 k,
    u32 warp,
    u32 lane
) {
    u32 r_lo = lane >> 2u;
    u32 lane4 = lane & 3u;
    u32 warp_r = warp << 4u;

    #pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        d[ti][0] = 0;
        d[ti][1] = 0;
        d[ti][2] = 0;
        d[ti][3] = 0;
    }

    if (warp < NT) {
        smem.b[0][warp][0][lane] = ldg(a_row + lane4);
        smem.b[0][warp][1][lane] = ldg(a_row + 4u + lane4);
    }
    __syncthreads();

    typename Book::state_t st = Book::make_state(r_lo, lane4);
    u32 kt = k >> 4u;
    const u32* tile_row = reinterpret_cast<const u32*>(streams)
        + static_cast<u64>((out_base + warp_r) >> 4u) * static_cast<u64>(kt)
        * static_cast<u64>(Book::TILE_WORDS);

    u32 buf = 0u;
    u32 k32_n = k >> 5u;
    for (u32 k32 = 0u; k32 < k32_n; k32++) {
        u32 next_buf = buf ^ 1u;
        bool has_next = (k32 + 1u < k32_n) && (warp < NT);
        u32 nb0 = 0u;
        u32 nb1 = 0u;
        if (has_next) {
            const u32* ap = a_row + ((k32 + 1u) << 3u);
            nb0 = ldg(ap + lane4);
            nb1 = ldg(ap + 4u + lane4);
        }

        u32 a[4];
        if constexpr (Book::DIRECT_BYTES) {
            u32 r_lo_g = out_base + warp_r + r_lo;
            const u32* w_lo = reinterpret_cast<const u32*>(
                streams + static_cast<u64>(r_lo_g) * static_cast<u64>(k)
            ) + (k32 << 3u);
            const u32* w_hi = reinterpret_cast<const u32*>(
                streams + static_cast<u64>(r_lo_g + 8u) * static_cast<u64>(k)
            ) + (k32 << 3u);
            a[0] = ldg(w_lo + lane4);
            a[1] = ldg(w_hi + lane4);
            a[2] = ldg(w_lo + 4u + lane4);
            a[3] = ldg(w_hi + 4u + lane4);
        } else {
            const u32* t0 = tile_row
                + static_cast<u64>(k32 << 1u) * static_cast<u64>(Book::TILE_WORDS);
            const u32* t1 = t0 + Book::TILE_WORDS;
            a[0] = Book::decode_lo(t0, st);
            a[1] = Book::decode_hi(t0, st);
            a[2] = Book::decode_lo(t1, st);
            a[3] = Book::decode_hi(t1, st);
        }

        #pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 bv = make_uint2(smem.b[buf][ti][0][lane], smem.b[buf][ti][1][lane]);
            mma_i8_m16n8k32<Book::UNSIGNED_W>(d[ti], a, bv);
        }
        if (has_next) {
            smem.b[next_buf][warp][0][lane] = nb0;
            smem.b[next_buf][warp][1][lane] = nb1;
        }
        __syncthreads();
        buf = next_buf;
    }
}
#endif

// Warp-register Walsh-Hadamard on 4 consecutive floats for `rot <= 128`.
TESSERA_FN void warp_had4(float& v0, float& v1, float& v2, float& v3, u32 rot, u32 lane) {
    if (rot >= 2u) {
        float a0 = v0 + v1;
        float a1 = v0 - v1;
        float a2 = v2 + v3;
        float a3 = v2 - v3;
        if (rot >= 4u) {
            v0 = a0 + a2;
            v1 = a1 + a3;
            v2 = a0 - a2;
            v3 = a1 - a3;
        } else {
            v0 = a0;
            v1 = a1;
            v2 = a2;
            v3 = a3;
        }
    }
    if (rot >= 8u) {
        #pragma unroll
        for (u32 h = 1u; h < 32u; h <<= 1u) {
            if ((h << 2u) < rot) {
                float p0 = shfl_xor(v0, static_cast<int>(h));
                float p1 = shfl_xor(v1, static_cast<int>(h));
                float p2 = shfl_xor(v2, static_cast<int>(h));
                float p3 = shfl_xor(v3, static_cast<int>(h));
                bool hi = (lane & h) != 0u;
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
                v2 = hi ? (p2 - v2) : (v2 + p2);
                v3 = hi ? (p3 - v3) : (v3 + p3);
            }
        }
    }
}

TESSERA_FN float load_x(const void* x, u32 idx, u32 x_bf16) {
    if (x_bf16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(x)[idx]);
    }
    return reinterpret_cast<const float*>(x)[idx];
}

TESSERA_FN void store_y(void* y, u32 idx, float v, u32 y_bf16) {
    if (y_bf16) {
        reinterpret_cast<u16*>(y)[idx] = prim::to_bf16(v);
    } else {
        reinterpret_cast<float*>(y)[idx] = v;
    }
}

TESSERA_FN float sign_bit(const u32* bits, u32 i) {
    return ((bits[i >> 5u] >> (i & 31u)) & 1u) ? -1.0f : 1.0f;
}

TESSERA_FN float block_max(float v, float* red, u32 tid, u32 nt) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, shfl_xor(v, off));
    }
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    u32 nw = nt >> 5u;
    if (warp == 0u) {
        float out = (lane < nw) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            out = fmaxf(out, shfl_xor(out, off));
        }
        if (lane == 0u) red[0] = out;
    }
    __syncthreads();
    return red[0];
}

TESSERA_FN int block_sum(int v, float* red, u32 tid, u32 nt) {
    int* ired = reinterpret_cast<int*>(red);
    for (int off = 16; off > 0; off >>= 1) {
        v += shfl_xor(v, off);
    }
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;
    if (lane == 0u) ired[warp] = v;
    __syncthreads();
    u32 nw = nt >> 5u;
    if (warp == 0u) {
        int out = (lane < nw) ? ired[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            out += shfl_xor(out, off);
        }
        if (lane == 0u) ired[0] = out;
    }
    __syncthreads();
    return ired[0];
}

// In-place Walsh-Hadamard transform on `smem[0..n]`, returning max abs.
template <bool SCALE = true>
TESSERA_FN float block_hadamard(float* smem, u32 n, u32 tid, u32 nt) {
    if (n <= 1u) return (tid == 0u) ? fabsf(smem[0]) : 0.0f;
    __syncthreads();
    u32 s_start = 0u;
    float lmax = 0.0f;
    if (n >= 32u) {
        u32 warp = tid >> 5u;
        u32 lane = tid & 31u;
        u32 nw = nt >> 5u;
        bool last_here = (n == 32u) && !SCALE;
        for (u32 c = warp << 5u; c < n; c += nw << 5u) {
            float v = smem[c + lane];
            #pragma unroll
            for (u32 h = 1u; h < 32u; h <<= 1u) {
                float peer = shfl_xor(v, static_cast<int>(h));
                v = (lane & h) ? (peer - v) : (v + peer);
            }
            smem[c + lane] = v;
            if (last_here) lmax = fmaxf(lmax, fabsf(v));
        }
        __syncthreads();
        s_start = 5u;
    }
    u32 pairs = n >> 1u;
    u32 s = s_start;
    for (; (1u << (s + 1u)) < n; s += 2u) {
        u32 h = 1u << s;
        u32 mask = h - 1u;
        u32 quads = n >> 2u;
        bool is_last = ((1u << (s + 2u)) >= n) && !SCALE;
        for (u32 q = tid; q < quads; q += nt) {
            u32 blk = q >> s;
            u32 off = q & mask;
            u32 i0 = (blk << (s + 2u)) | off;
            float x0 = smem[i0];
            float x1 = smem[i0 + h];
            float x2 = smem[i0 + (h << 1u)];
            float x3 = smem[i0 + h + (h << 1u)];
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
            smem[i0 + (h << 1u)] = y2;
            smem[i0 + h + (h << 1u)] = y3;
            if (is_last) {
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
            }
        }
        __syncthreads();
    }
    if ((1u << s) < n) {
        u32 h = 1u << s;
        u32 mask = h - 1u;
        for (u32 p = tid; p < pairs; p += nt) {
            u32 blk = p >> s;
            u32 off = p & mask;
            u32 i0 = (blk << (s + 1u)) | off;
            u32 i1 = i0 + h;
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
        float inv = rsqrtf(static_cast<float>(n));
        for (u32 i = tid; i < n; i += nt) {
            float v = smem[i] * inv;
            smem[i] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        __syncthreads();
    }
    return lmax;
}

// Output Hadamard rotation and sign flip for `m_cnt` rows.
TESSERA_FN void rot_out_store(
    float* y_smem,
    const u32* out_signs,
    void* y,
    u32 m_base,
    u32 m_cnt,
    u32 n,
    u32 out_base,
    u32 ob,
    u32 rot_out,
    u32 y_bf16,
    const u32* slot_list = nullptr
) {
    u32 tid = threadIdx.x;
    __syncthreads();
    if (ob == 128u && rot_out <= 128u) {
        u32 warp = tid >> 5u;
        u32 lane = tid & 31u;
        u32 nw = blockDim.x >> 5u;
        float inv = rsqrtf(static_cast<float>(rot_out));
        u32 r0 = out_base + (lane << 2u);
        u32 sw = ldg(out_signs + (r0 >> 5u)) >> (r0 & 31u);
        float s0 = (sw & 1u) ? -inv : inv;
        float s1 = (sw & 2u) ? -inv : inv;
        float s2 = (sw & 4u) ? -inv : inv;
        float s3 = (sw & 8u) ? -inv : inv;
        for (u32 b = warp; b < m_cnt; b += nw) {
            float4 fv = reinterpret_cast<const float4*>(y_smem + b * 128u)[lane];
            float v0 = fv.x;
            float v1 = fv.y;
            float v2 = fv.z;
            float v3 = fv.w;
            warp_had4(v0, v1, v2, v3, rot_out, lane);
            u32 dst_row = slot_list ? slot_list[m_base + b] : (m_base + b);
            u32 base = dst_row * n + r0;
            float o0 = v0 * s0;
            float o1 = v1 * s1;
            float o2 = v2 * s2;
            float o3 = v3 * s3;
            if (y_bf16) {
                u32 p0 = u32(prim::to_bf16(o0)) | (u32(prim::to_bf16(o1)) << 16u);
                u32 p1 = u32(prim::to_bf16(o2)) | (u32(prim::to_bf16(o3)) << 16u);
                *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(y) + base) = make_uint2(p0, p1);
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(y) + base) =
                    make_float4(o0, o1, o2, o3);
            }
        }
        __syncthreads();
        return;
    }
    for (u32 b = 0u; b < m_cnt; b++) {
        float* row_s = y_smem + b * ob;
        for (u32 sub = 0u; sub < ob; sub += rot_out) {
            block_hadamard(row_s + sub, rot_out, tid, blockDim.x);
        }
        if (tid < ob) {
            u32 r = out_base + tid;
            float val = row_s[tid] * sign_bit(out_signs, r);
            u32 dst_row = slot_list ? slot_list[m_base + b] : (m_base + b);
            store_y(y, dst_row * n + r, val, y_bf16);
        }
        __syncthreads();
    }
}

// 8-way K-parallel packed block for a `Book` policy.
template <typename Book, int BM, bool SPLIT = false>
TESSERA_FN void packed_i8_block(
    const u8* streams,
    const u16* s_row,
    const u8* prep,
    u64 meta_off,
    float unit,
    void* y,
    float* y_smem,
    int k_red[2][8][16],
    int* part_out,
    u32 kt_start,
    u32 kt_end,
    u32 m_base,
    u32 m_cnt,
    u32 n,
    u32 k,
    u32 out_base,
    u32 ob,
    u32 rot_out,
    u32 y_bf16
) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r_lo = lane >> 2u;
    u32 r_hi = r_lo + 8u;
    u32 lane4 = lane & 3u;
    u32 kt = k >> 4u;
    u32 tj_s = SPLIT ? kt_start : 0u;
    u32 tj_e = SPLIT ? kt_end : kt;
    constexpr u32 TW = Book::TILE_WORDS;
    typename Book::state_t st_lo = Book::make_state(r_lo, lane4);
    const u32* sbase = reinterpret_cast<const u32*>(streams);
    const u8* a_base = prep + static_cast<u64>(m_base) * static_cast<u64>(k);
    const u8* meta_base = prep + meta_off + static_cast<u64>(m_base) * 8ull;

    u32 buf = 0u;
    if (BM == 1 && ob >= 32u) {
        const u32* a0_ptr = reinterpret_cast<const u32*>(a_base);
        float amax0 = SPLIT ? 0.0f : *reinterpret_cast<const float*>(meta_base);
        int suma0 = SPLIT ? 0 : *reinterpret_cast<const int*>(meta_base + 4ull);
        u64 tile_stride = static_cast<u64>(kt) * static_cast<u64>(TW);
        for (u32 lr0 = 0u; lr0 < ob; lr0 += 32u) {
            u32 ti = (out_base + lr0) >> 4u;
            const u32* row0 = sbase + static_cast<u64>(ti) * tile_stride;
            const u32* row1 = row0 + tile_stride;
            int a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;

            for (u32 tj = tj_s + warp; tj < tj_e; tj += 8u) {
                u32 av = ldg(a0_ptr + ((tj << 2u) | lane4));
                const u32* t0 = row0 + static_cast<u64>(tj) * static_cast<u64>(TW);
                a0_lo = dp4a<Book::UNSIGNED_W>(av, Book::decode_lo(t0, st_lo), a0_lo);
                a0_hi = dp4a<Book::UNSIGNED_W>(av, Book::decode_hi(t0, st_lo), a0_hi);
                const u32* t1 = row1 + static_cast<u64>(tj) * static_cast<u64>(TW);
                a1_lo = dp4a<Book::UNSIGNED_W>(av, Book::decode_lo(t1, st_lo), a1_lo);
                a1_hi = dp4a<Book::UNSIGNED_W>(av, Book::decode_hi(t1, st_lo), a1_hi);
            }

            a0_lo += shfl_xor(a0_lo, 1);
            a0_lo += shfl_xor(a0_lo, 2);
            a0_hi += shfl_xor(a0_hi, 1);
            a0_hi += shfl_xor(a0_hi, 2);
            a1_lo += shfl_xor(a1_lo, 1);
            a1_lo += shfl_xor(a1_lo, 2);
            a1_hi += shfl_xor(a1_hi, 1);
            a1_hi += shfl_xor(a1_hi, 2);
            if (lane4 == 0u) {
                k_red[0][warp][r_lo] = a0_lo;
                k_red[0][warp][r_hi] = a0_hi;
                k_red[1][warp][r_lo] = a1_lo;
                k_red[1][warp][r_hi] = a1_hi;
            }
            __syncthreads();
            if (tid < 32u) {
                u32 which = tid >> 4u;
                u32 tr = tid & 15u;
                int sum = k_red[which][0][tr] + k_red[which][1][tr]
                        + k_red[which][2][tr] + k_red[which][3][tr]
                        + k_red[which][4][tr] + k_red[which][5][tr]
                        + k_red[which][6][tr] + k_red[which][7][tr];
                u32 r = out_base + lr0 + tid;
                if (SPLIT) {
                    part_out[r] = sum;
                } else {
                    float sr = mma::f16_to_f32(u32(s_row[r]));
                    float y_tilde = Book::epilogue(sum, suma0, amax0, unit, sr);
                    if (rot_out > 1u) {
                        y_smem[lr0 + tid] = y_tilde;
                    } else {
                        store_y(y, m_base * n + r, y_tilde, y_bf16);
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    for (u32 lr0 = 0u; lr0 < ob; lr0 += 16u) {
        u32 ti = (out_base + lr0) >> 4u;
        const u32* tile_row = sbase + static_cast<u64>(ti) * static_cast<u64>(kt) * static_cast<u64>(TW);
        int acc_lo[BM];
        int acc_hi[BM];
        #pragma unroll
        for (int b = 0; b < BM; b++) {
            acc_lo[b] = 0;
            acc_hi[b] = 0;
        }

        for (u32 tj = tj_s + warp; tj < tj_e; tj += 8u) {
            const u32* tptr = tile_row + static_cast<u64>(tj) * static_cast<u64>(TW);
            u32 q_lo = Book::decode_lo(tptr, st_lo);
            u32 q_hi = Book::decode_hi(tptr, st_lo);
            u32 col4 = (tj << 2u) | lane4;
            #pragma unroll
            for (int b = 0; b < BM; b++) {
                u32 bb = (static_cast<u32>(b) < m_cnt) ? static_cast<u32>(b) : (m_cnt - 1u);
                const u32* ap = reinterpret_cast<const u32*>(a_base + static_cast<u64>(bb) * static_cast<u64>(k));
                u32 av = ldg(ap + col4);
                acc_lo[b] = dp4a<Book::UNSIGNED_W>(av, q_lo, acc_lo[b]);
                acc_hi[b] = dp4a<Book::UNSIGNED_W>(av, q_hi, acc_hi[b]);
            }
        }

        #pragma unroll
        for (int b = 0; b < BM; b++) {
            int v_lo = acc_lo[b];
            int v_hi = acc_hi[b];
            v_lo += shfl_xor(v_lo, 1);
            v_lo += shfl_xor(v_lo, 2);
            v_hi += shfl_xor(v_hi, 1);
            v_hi += shfl_xor(v_hi, 2);
            if (lane4 == 0u) {
                k_red[buf][warp][r_lo] = v_lo;
                k_red[buf][warp][r_hi] = v_hi;
            }
            __syncthreads();
            if (tid < 16u) {
                int sum = k_red[buf][0][tid] + k_red[buf][1][tid]
                        + k_red[buf][2][tid] + k_red[buf][3][tid]
                        + k_red[buf][4][tid] + k_red[buf][5][tid]
                        + k_red[buf][6][tid] + k_red[buf][7][tid];
                u32 r = out_base + lr0 + tid;
                if (SPLIT) {
                    part_out[r] = sum;
                } else if (static_cast<u32>(b) < m_cnt) {
                    float am = *reinterpret_cast<const float*>(meta_base + static_cast<u64>(b) * 8ull);
                    int sa = *reinterpret_cast<const int*>(meta_base + static_cast<u64>(b) * 8ull + 4ull);
                    float sr = mma::f16_to_f32(u32(s_row[r]));
                    float y_tilde = Book::epilogue(sum, sa, am, unit, sr);
                    if (rot_out > 1u) {
                        y_smem[b * ob + lr0 + tid] = y_tilde;
                    } else {
                        store_y(y, (m_base + static_cast<u32>(b)) * n + r, y_tilde, y_bf16);
                    }
                }
            }
            buf ^= 1u;
        }
    }
}

// Rotates one X row with Hadamard and quantizes to int8.
TESSERA_FN float load_had_block(
    const void* x_row,
    u32 x_bf16,
    u32 base,
    u32 rot_in,
    const u32* sign_in,
    float* smem,
    u32 tid,
    u32 nt
) {
    if (x_bf16 && (rot_in >= 4u)) {
        const uint2* x4 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const u16*>(x_row) + base
        );
        u32 n4 = rot_in >> 2u;
        for (u32 j = tid; j < n4; j += nt) {
            uint2 pack = ldg(x4 + j);
            u32 i = j << 2u;
            float v0 = prim::from_bf16(static_cast<u16>(pack.x & 0xFFFFu));
            float v1 = prim::from_bf16(static_cast<u16>(pack.x >> 16u));
            float v2 = prim::from_bf16(static_cast<u16>(pack.y & 0xFFFFu));
            float v3 = prim::from_bf16(static_cast<u16>(pack.y >> 16u));
            if (rot_in > 1u) {
                u32 sw = ldg(sign_in + ((base + i) >> 5u)) >> ((base + i) & 31u);
                if (sw & 1u) v0 = -v0;
                if (sw & 2u) v1 = -v1;
                if (sw & 4u) v2 = -v2;
                if (sw & 8u) v3 = -v3;
            }
            reinterpret_cast<float4*>(smem)[j] = make_float4(v0, v1, v2, v3);
        }
    } else {
        for (u32 i = tid; i < rot_in; i += nt) {
            float v = load_x(x_row, base + i, x_bf16);
            if (rot_in > 1u) v *= sign_bit(sign_in, base + i);
            smem[i] = v;
        }
    }
    return block_hadamard<false>(smem, rot_in, tid, nt);
}

TESSERA_FN int quant_i8_block(
    const float* smem,
    u32 len,
    float scale,
    signed char* a_out,
    u32 tid,
    u32 nt
) {
    int local_sum = 0;
    u32 len4 = len >> 2u;
    u32* out4 = reinterpret_cast<u32*>(a_out);
    for (u32 j = tid; j < len4; j += nt) {
        float4 fv = reinterpret_cast<const float4*>(smem)[j];
        u32 packed;
        local_sum += pack_i8x4(fv.x, fv.y, fv.z, fv.w, scale, packed);
        out4[j] = packed;
    }
    return local_sum;
}

TESSERA_FN void load_x4_signed(
    const u8* x_row,
    u32 x_bf16,
    u32 rot_in,
    const u32* sign_in,
    u32 j,
    float& v0,
    float& v1,
    float& v2,
    float& v3
) {
    u32 idx = j << 2u;
    if (x_bf16) {
        uint2 pack = ldg(reinterpret_cast<const uint2*>(x_row) + j);
        v0 = prim::from_bf16(static_cast<u16>(pack.x & 0xFFFFu));
        v1 = prim::from_bf16(static_cast<u16>(pack.x >> 16u));
        v2 = prim::from_bf16(static_cast<u16>(pack.y & 0xFFFFu));
        v3 = prim::from_bf16(static_cast<u16>(pack.y >> 16u));
    } else {
        float4 fv = ldg(reinterpret_cast<const float4*>(x_row) + j);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
    if (rot_in > 1u) {
        u32 sw = ldg(sign_in + (idx >> 5u)) >> (idx & 31u);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;
    }
}

// Rotates one activation row and quantizes to signed int8.
TESSERA_FN void prep_i8_row(
    const void* x,
    u32 x_row_idx,
    u32 x_bf16,
    u32 k,
    u32 rot_in,
    const u32* sign_in,
    u8* prep,
    u32 total_rows,
    u32 dst_row,
    float* smem,
    u32 tid,
    u32 nt
) {
    const u8* x_row = reinterpret_cast<const u8*>(x)
        + static_cast<u64>(x_row_idx) * static_cast<u64>(k) * (x_bf16 ? 2u : 4u);
    u64 meta_off = (static_cast<u64>(total_rows) * static_cast<u64>(k) + 15ull) & ~15ull;
    signed char* a_out = reinterpret_cast<signed char*>(prep + static_cast<u64>(dst_row) * static_cast<u64>(k));
    float* amax_out = reinterpret_cast<float*>(prep + meta_off + static_cast<u64>(dst_row) * 8ull);
    int* suma_out = reinterpret_cast<int*>(prep + meta_off + static_cast<u64>(dst_row) * 8ull + 4ull);

    float inv = (rot_in > 1u) ? rsqrtf(static_cast<float>(rot_in)) : 1.0f;
    float* red = smem + rot_in;
    float amax = 1e-8f;
    int local_sum = 0;

    if (rot_in <= 128u && (k <= (nt << 2u) || k <= 8192u)) {
        u32 k4 = k >> 2u;
        u32 lane = tid & 31u;
        float local_max = 0.0f;
        if (k4 <= nt) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (tid < k4) load_x4_signed(x_row, x_bf16, rot_in, sign_in, tid, v0, v1, v2, v3);
            warp_had4(v0, v1, v2, v3, rot_in, lane);
            if (tid < k4) {
                local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            }
            red = smem;
            amax = fmaxf(block_max(local_max, red, tid, nt) * inv, 1e-8f);
            if (tid < k4) {
                u32 packed;
                local_sum = pack_i8x4(v0, v1, v2, v3, (127.0f * inv) / amax, packed);
                reinterpret_cast<u32*>(a_out)[tid] = packed;
            }
        } else {
            for (u32 j = tid; j < k4; j += nt) {
                float v0, v1, v2, v3;
                load_x4_signed(x_row, x_bf16, rot_in, sign_in, j, v0, v1, v2, v3);
                warp_had4(v0, v1, v2, v3, rot_in, lane);
                reinterpret_cast<float4*>(smem)[j] = make_float4(v0, v1, v2, v3);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
            red = smem + k;
            amax = fmaxf(block_max(local_max, red, tid, nt) * inv, 1e-8f);
            local_sum = quant_i8_block(smem, k, (127.0f * inv) / amax, a_out, tid, nt);
        }
    } else if (rot_in == k) {
        float local_max = load_had_block(x_row, x_bf16, 0u, rot_in, sign_in, smem, tid, nt);
        amax = fmaxf(block_max(local_max, red, tid, nt) * inv, 1e-8f);
        local_sum = quant_i8_block(smem, k, (127.0f * inv) / amax, a_out, tid, nt);
    } else {
        float local_max = 0.0f;
        for (u32 base = 0u; base < k; base += rot_in) {
            local_max = fmaxf(
                local_max,
                load_had_block(x_row, x_bf16, base, rot_in, sign_in, smem, tid, nt)
            );
        }
        amax = fmaxf(block_max(local_max, red, tid, nt) * inv, 1e-8f);
        float scale = (127.0f * inv) / amax;
        for (u32 base = 0u; base < k; base += rot_in) {
            load_had_block(x_row, x_bf16, base, rot_in, sign_in, smem, tid, nt);
            local_sum += quant_i8_block(smem, rot_in, scale, a_out + base, tid, nt);
            __syncthreads();
        }
    }

    int sum_a = block_sum(local_sum, red, tid, nt);
    if (tid == 0u) {
        *amax_out = amax;
        *suma_out = sum_a;
    }
}

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_A8_OPS_H
