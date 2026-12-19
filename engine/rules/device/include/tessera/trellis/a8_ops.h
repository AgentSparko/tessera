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

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_A8_OPS_H
