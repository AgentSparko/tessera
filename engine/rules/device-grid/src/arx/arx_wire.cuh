// Wire pack, unpack, reduction, and row-norm helpers for arx kernels.

namespace arx {

using namespace tessera;

constexpr u64 SLOT_BYTES = 16ull << 20;
constexpr u32 MAX_RANKS = 8;
constexpr u64 FP8_CHUNK_BYTES = 1152ull;
constexpr u64 FP8_SCALE_OFF = 1024ull;

#if defined(TESSERA_CUDA)
TESSERA_FN uint4 load_cv4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
TESSERA_FN float rcp_f32(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#else
TESSERA_FN uint4 load_cv4(const void* p) {
    const u16* q = reinterpret_cast<const u16*>(p);
    uint2 a = prim::load_fresh4(q);
    uint2 b = prim::load_fresh4(q + 4);
    return make_uint4(a.x, a.y, b.x, b.y);
}
TESSERA_FN float rcp_f32(float x) { return 1.0f / x; }
#endif

TESSERA_FN u64 recv_off(u64 par, u32 src, u32 nr) {
    return (par * nr + src) * SLOT_BYTES;
}

TESSERA_FN void load_f32x16(const float* src, u64 blk, bool aligned, float4& v0, float4& v1,
                            float4& v2, float4& v3) {
    if (aligned) {
        const float4* p = reinterpret_cast<const float4*>(src) + (blk << 2);
        v0 = p[0];
        v1 = p[1];
        v2 = p[2];
        v3 = p[3];
    } else {
        const float* p = src + (blk << 4);
        v0 = make_float4(p[0], p[1], p[2], p[3]);
        v1 = make_float4(p[4], p[5], p[6], p[7]);
        v2 = make_float4(p[8], p[9], p[10], p[11]);
        v3 = make_float4(p[12], p[13], p[14], p[15]);
    }
}

TESSERA_FN void store_f32x16(float* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                             float4 v3) {
    if (aligned) {
        float4* p = reinterpret_cast<float4*>(dst) + (blk << 2);
        p[0] = v0;
        p[1] = v1;
        p[2] = v2;
        p[3] = v3;
    } else {
        float* p = dst + (blk << 4);
        p[0] = v0.x; p[1] = v0.y; p[2] = v0.z; p[3] = v0.w;
        p[4] = v1.x; p[5] = v1.y; p[6] = v1.z; p[7] = v1.w;
        p[8] = v2.x; p[9] = v2.y; p[10] = v2.z; p[11] = v2.w;
        p[12] = v3.x; p[13] = v3.y; p[14] = v3.z; p[15] = v3.w;
    }
}

TESSERA_FN void load_bf16x16(const u16* src, u64 blk, bool aligned, float4& v0, float4& v1,
                             float4& v2, float4& v3) {
    if (aligned) {
        const uint4* p = reinterpret_cast<const uint4*>(src) + (blk << 1);
        unpack_bf16x8(p[0], v0, v1);
        unpack_bf16x8(p[1], v2, v3);
    } else {
        const u16* p = src + (blk << 4);
        v0 = make_float4(prim::from_bf16(p[0]), prim::from_bf16(p[1]), prim::from_bf16(p[2]),
                         prim::from_bf16(p[3]));
        v1 = make_float4(prim::from_bf16(p[4]), prim::from_bf16(p[5]), prim::from_bf16(p[6]),
                         prim::from_bf16(p[7]));
        v2 = make_float4(prim::from_bf16(p[8]), prim::from_bf16(p[9]), prim::from_bf16(p[10]),
                         prim::from_bf16(p[11]));
        v3 = make_float4(prim::from_bf16(p[12]), prim::from_bf16(p[13]), prim::from_bf16(p[14]),
                         prim::from_bf16(p[15]));
    }
}

TESSERA_FN void store_bf16x16(u16* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                              float4 v3) {
    if (aligned) {
        uint4* p = reinterpret_cast<uint4*>(dst) + (blk << 1);
        p[0] = pack_bf16x8(v0, v1);
        p[1] = pack_bf16x8(v2, v3);
    } else {
        u16* p = dst + (blk << 4);
        p[0] = prim::to_bf16(v0.x); p[1] = prim::to_bf16(v0.y);
        p[2] = prim::to_bf16(v0.z); p[3] = prim::to_bf16(v0.w);
        p[4] = prim::to_bf16(v1.x); p[5] = prim::to_bf16(v1.y);
        p[6] = prim::to_bf16(v1.z); p[7] = prim::to_bf16(v1.w);
        p[8] = prim::to_bf16(v2.x); p[9] = prim::to_bf16(v2.y);
        p[10] = prim::to_bf16(v2.z); p[11] = prim::to_bf16(v2.w);
        p[12] = prim::to_bf16(v3.x); p[13] = prim::to_bf16(v3.y);
        p[14] = prim::to_bf16(v3.z); p[15] = prim::to_bf16(v3.w);
    }
}

TESSERA_FN float4 unpack_bf16x4(uint2 pk) {
    return make_float4(prim::from_bits(pk.x << 16), prim::from_bits(pk.x & 0xFFFF0000u),
                       prim::from_bits(pk.y << 16), prim::from_bits(pk.y & 0xFFFF0000u));
}

TESSERA_FN uint2 pack_bf16x4(float4 v) {
    return make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}

TESSERA_FN prim::Fp8Blk pack_fp8_16(float4 v0, float4 v1, float4 v2, float4 v3) {
    float amax = fmaxf(fmaxf(prim::max4_abs(v0), prim::max4_abs(v1)),
                       fmaxf(prim::max4_abs(v2), prim::max4_abs(v3)));
    u16 s = 0u;
    if (amax != 0.0f) {
        if (!(amax > 0.0f)) {
            s = 0x3F80u;
        } else {
            // 0x3B124925 is ceil_f32(1/448) so multiplication never clips.
            u32 bits = __float_as_uint(amax * __uint_as_float(0x3B124925u));
            if (bits >= 0x7F7F0000u) {
                s = 0x7F7Fu;
            } else {
                u32 up = (bits + 0xFFFFu) >> 16;
                s = static_cast<u16>(up < 0x0080u ? 0x0080u : up);
            }
        }
    }
    float inv = (s == 0u) ? 0.0f : rcp_f32(prim::from_bf16(s));
    uint4 q = make_uint4(prim::to_e4m3x4(prim::scale4(v0, inv)),
                         prim::to_e4m3x4(prim::scale4(v1, inv)),
                         prim::to_e4m3x4(prim::scale4(v2, inv)),
                         prim::to_e4m3x4(prim::scale4(v3, inv)));
    return {q, s};
}

// Writes one 16-float FP8 block to a wire chunk.
TESSERA_FN void store_fp8_blk(u8* base, u32 blk_idx, prim::Fp8Blk blk) {
    u8* p = base + u64(blk_idx >> 6) * FP8_CHUNK_BYTES;
    u32 b = blk_idx & 63u;
    reinterpret_cast<uint4*>(p)[b] = blk.q;
    reinterpret_cast<u16*>(p + FP8_SCALE_OFF)[b] = blk.s;
}

// Reads one 16-float FP8 block from a wire chunk.
TESSERA_FN prim::Fp8Blk load_fp8_blk(const u8* base, u32 blk_idx, bool is_me) {
    const u8* p = base + u64(blk_idx >> 6) * FP8_CHUNK_BYTES;
    u32 b = blk_idx & 63u;
    uint4 q = is_me ? reinterpret_cast<const uint4*>(p)[b] : load_cv4(p + u64(b) * 16ull);
    const u16* sp = reinterpret_cast<const u16*>(p + FP8_SCALE_OFF) + b;
    u16 s = is_me ? *sp : prim::load_fresh(sp);
    return {q, s};
}

// Sums one 16-float FP8 block across ranks in 4-rank batches.
template <bool DIRECT = false, bool LOCAL_BF16 = false>
TESSERA_FN void sum_fp8_blk(const u8* mine, const u8* recv, u64 par, u32 blk_idx, u32 me, u32 nr,
                            float4& a0, float4& a1, float4& a2, float4& a3,
                            const void* own = nullptr) {
    if constexpr (DIRECT) {
        if constexpr (LOCAL_BF16) {
            const uint4* sp = reinterpret_cast<const uint4*>(own) + (u64(blk_idx) << 1);
            unpack_bf16x8(sp[0], a0, a1);
            unpack_bf16x8(sp[1], a2, a3);
        } else {
            const float4* sp = reinterpret_cast<const float4*>(own) + (u64(blk_idx) << 2);
            a0 = sp[0];
            a1 = sp[1];
            a2 = sp[2];
            a3 = sp[3];
        }
    } else {
        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (u32 r0 = 0u; r0 < nr; r0 += 4u) {
        prim::Fp8Blk blk[4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr && (!DIRECT || r != me)) {
                const u8* p = (!DIRECT && r == me) ? mine : recv + recv_off(par, r, nr);
                blk[k] = load_fp8_blk(p, blk_idx, !DIRECT && r == me);
            }
        }
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr && (!DIRECT || r != me)) {
                float4 v0, v1, v2, v3;
                prim::unpack_fp8_blk(blk[k], v0, v1, v2, v3);
                a0 = prim::add4(a0, v0);
                a1 = prim::add4(a1, v1);
                a2 = prim::add4(a2, v2);
                a3 = prim::add4(a3, v3);
            }
        }
    }
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN u64 stage_in(const typename Local<LOCAL_BF16>::type* src, u8* dst, u32 n) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    bool aligned = (reinterpret_cast<u64>(src) & 15ull) == 0ull;
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 n_blks = n_chunks << 6;
        for (u32 i = tid; i < n_blks; i += stride) {
            float4 v0, v1, v2, v3;
            load_local16<LOCAL_BF16>(src, i, aligned, v0, v1, v2, v3);
            store_fp8_blk(dst, i, pack_fp8_16(v0, v1, v2, v3));
        }
        u32 base = n_chunks << 10;
        float* tail = reinterpret_cast<float*>(dst + u64(n_chunks) * FP8_CHUNK_BYTES);
        for (u32 i = tid; i < n - base; i += stride) {
            if constexpr (LOCAL_BF16) {
                tail[i] = prim::from_bf16(src[base + i]);
            } else {
                tail[i] = src[base + i];
            }
        }
        return u64(n_chunks) * FP8_CHUNK_BYTES + u64(n - base) * 4ull;
    } else if constexpr (W == Wire::Bf16) {
        u16* out = reinterpret_cast<u16*>(dst);
        u32 v8 = aligned ? (n >> 3) : 0u;
        for (u32 i = tid; i < v8; i += stride) {
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint4*>(out)[i] = reinterpret_cast<const uint4*>(src)[i];
            } else {
                float4 a = reinterpret_cast<const float4*>(src)[i * 2];
                float4 b = reinterpret_cast<const float4*>(src)[i * 2 + 1];
                reinterpret_cast<uint4*>(out)[i] = pack_bf16x8(a, b);
            }
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            if constexpr (LOCAL_BF16) {
                out[i] = src[i];
            } else {
                out[i] = prim::to_bf16(src[i]);
            }
        }
        return u64(n) * 2ull;
    } else {
        float* out = reinterpret_cast<float*>(dst);
        if constexpr (LOCAL_BF16) {
            u32 v8 = aligned ? (n >> 3) : 0u;
            for (u32 i = tid; i < v8; i += stride) {
                float4 a, b;
                unpack_bf16x8(reinterpret_cast<const uint4*>(src)[i], a, b);
                reinterpret_cast<float4*>(out)[i * 2] = a;
                reinterpret_cast<float4*>(out)[i * 2 + 1] = b;
            }
            for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
                out[i] = prim::from_bf16(src[i]);
            }
        } else {
            u32 v4 = aligned ? (n >> 2) : 0u;
            for (u32 i = tid; i < v4; i += stride) {
                reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(src)[i];
            }
            for (u32 i = (v4 << 2) + tid; i < n; i += stride) {
                out[i] = src[i];
            }
        }
        return u64(n) * 4ull;
    }
}

TESSERA_FN void add_bf16x8(float acc[8], uint4 pk) {
    u32 w[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
        acc[k * 2] += prim::from_bits(w[k] << 16);
        acc[k * 2 + 1] += prim::from_bits(w[k] & 0xFFFF0000u);
    }
}

template <bool DIRECT = false, bool LOCAL_BF16 = false>
TESSERA_FN void sum_bf16x8(const u8* mine, const u8* recv, u64 par, u32 idx, u32 me, u32 nr,
                           float acc[8], const void* own = nullptr) {
    if constexpr (DIRECT) {
        float4 a, b;
        if constexpr (LOCAL_BF16) {
            unpack_bf16x8(reinterpret_cast<const uint4*>(own)[idx], a, b);
        } else {
            const float4* sp = reinterpret_cast<const float4*>(own);
            a = sp[u64(idx) * 2ull];
            b = sp[u64(idx) * 2ull + 1ull];
        }
        acc[0] = a.x;
        acc[1] = a.y;
        acc[2] = a.z;
        acc[3] = a.w;
        acc[4] = b.x;
        acc[5] = b.y;
        acc[6] = b.z;
        acc[7] = b.w;
    } else {
#pragma unroll
        for (int k = 0; k < 8; k++) acc[k] = 0.0f;
    }
    for (u32 r0 = 0u; r0 < nr; r0 += 4u) {
        uint4 v[4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr && (!DIRECT || r != me)) {
                bool is_me = !DIRECT && r == me;
                const u8* p = is_me ? mine : recv + recv_off(par, r, nr);
                v[k] = is_me ? reinterpret_cast<const uint4*>(p)[idx]
                             : load_cv4(p + u64(idx) * 16ull);
            }
        }
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr && (!DIRECT || r != me)) add_bf16x8(acc, v[k]);
        }
    }
}

template <bool DIRECT = false, bool LOCAL_BF16 = false>
TESSERA_FN float4 sum_f32x4(const u8* mine, const u8* recv, u64 par, u32 idx, u32 me, u32 nr,
                            const void* own = nullptr) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 r0 = 0u; r0 < nr; r0 += 4u) {
        float4 v[4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr) {
                if constexpr (DIRECT) {
                    if (r == me) {
                        if constexpr (LOCAL_BF16) {
                            v[k] = unpack_bf16x4(reinterpret_cast<const uint2*>(own)[idx]);
                        } else {
                            v[k] = reinterpret_cast<const float4*>(own)[idx];
                        }
                        continue;
                    }
                }
                bool is_me = !DIRECT && r == me;
                const float* p = reinterpret_cast<const float*>(
                    is_me ? mine : recv + recv_off(par, r, nr));
                v[k] = is_me ? reinterpret_cast<const float4*>(p)[idx]
                             : prim::load_fresh4(p + u64(idx) * 4ull);
            }
        }
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 r = r0 + k;
            if (r < nr) acc = prim::add4(acc, v[k]);
        }
    }
    return acc;
}

template <bool LOCAL_BF16>
TESSERA_FN void store_local1(typename Local<LOCAL_BF16>::type* out, u32 idx, float v) {
    if constexpr (LOCAL_BF16) {
        out[idx] = prim::to_bf16(v);
    } else {
        out[idx] = v;
    }
}

template <Wire W, bool LOCAL_BF16>
TESSERA_FN void reduce_tail(const u8* mine, const u8* recv, u64 par,
                            typename Local<LOCAL_BF16>::type* out, u32 start, u32 n, u32 me,
                            u32 nr) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 i = start + tid; i < n; i += stride) {
        float acc = 0.0f;
        for (u32 r = 0u; r < nr; r++) {
            const u8* rp = r == me ? mine : recv + recv_off(par, r, nr);
            if constexpr (W == Wire::Bf16) {
                const u16* p = reinterpret_cast<const u16*>(rp);
                u16 h = r == me ? p[i] : prim::load_fresh(p + i);
                acc += prim::from_bits(u32(h) << 16);
            } else {
                const float* p = reinterpret_cast<const float*>(rp);
                acc += r == me ? p[i] : prim::load_fresh(p + i);
            }
        }
        store_local1<LOCAL_BF16>(out, i, acc);
    }
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void reduce_range(const u8* mine, const u8* recv, u64 par,
                             typename Local<LOCAL_BF16>::type* out, u32 n, u32 me, u32 nr,
                             const typename Local<LOCAL_BF16>::type* own = nullptr) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    bool aligned = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    u64 n_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    u64 out_a = reinterpret_cast<u64>(out), own_a = reinterpret_cast<u64>(own);
    bool direct_own = own != nullptr && (own_a & 15ull) == 0ull &&
                      (out_a == own_a || ranges_disjoint(out_a, n_bytes, own_a, n_bytes));
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 n_blks = n_chunks << 6;
        for (u32 i = tid; i < n_blks; i += stride) {
            float4 a0, a1, a2, a3;
            sum_fp8_blk(mine, recv, par, i, me, nr, a0, a1, a2, a3);
            store_local16<LOCAL_BF16>(out, i, aligned, a0, a1, a2, a3);
        }
        u32 base = n_chunks << 10;
        u64 tail_off = u64(n_chunks) * FP8_CHUNK_BYTES;
        for (u32 i = tid; i < n - base; i += stride) {
            float acc = 0.0f;
            for (u32 r = 0; r < nr; r++) {
                const float* p = reinterpret_cast<const float*>(
                    (r == me ? mine : recv + recv_off(par, r, nr)) + tail_off);
                acc += r == me ? p[i] : prim::load_fresh(p + i);
            }
            store_local1<LOCAL_BF16>(out, base + i, acc);
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = aligned ? (n >> 3) : 0u;
        const u8* self_p =
            (LOCAL_BF16 && direct_own) ? reinterpret_cast<const u8*>(own) : mine;
        for (u32 i = tid; i < v8; i += stride) {
            float acc[8];
            sum_bf16x8(self_p, recv, par, i, me, nr, acc);
            float4 lo4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
            float4 hi4 = make_float4(acc[4], acc[5], acc[6], acc[7]);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint4*>(out)[i] = pack_bf16x8(lo4, hi4);
            } else {
                reinterpret_cast<float4*>(out)[i * 2] = lo4;
                reinterpret_cast<float4*>(out)[i * 2 + 1] = hi4;
            }
        }
        reduce_tail<W, LOCAL_BF16>(mine, recv, par, out, v8 << 3, n, me, nr);
    } else {
        u32 v4 = aligned ? (n >> 2) : 0u;
        const u8* self_p =
            (!LOCAL_BF16 && direct_own) ? reinterpret_cast<const u8*>(own) : mine;
        for (u32 i = tid; i < v4; i += stride) {
            float4 acc = sum_f32x4(self_p, recv, par, i, me, nr);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint2*>(out)[i] = pack_bf16x4(acc);
            } else {
                reinterpret_cast<float4*>(out)[i] = acc;
            }
        }
        reduce_tail<W, LOCAL_BF16>(mine, recv, par, out, v4 << 2, n, me, nr);
    }
}

// Sums one aligned 16-float group across ranks.
template <Wire W>
TESSERA_FN void sum_16(const u8* mine, const u8* recv, u64 par, u32 g_elem, u32 n, u32 me, u32 nr,
                       float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 fp8_base = n_chunks << 10;
        if (g_elem < fp8_base) {
            sum_fp8_blk(mine, recv, par, g_elem >> 4, me, nr, v0, v1, v2, v3);
        } else {
            u64 tail_off = u64(n_chunks) * FP8_CHUNK_BYTES + u64(g_elem - fp8_base) * 4ull;
            v0 = v1 = v2 = v3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (u32 r = 0u; r < nr; r++) {
                const float* p = reinterpret_cast<const float*>(
                    (r == me ? mine : recv + recv_off(par, r, nr)) + tail_off);
                float4 a0 = r == me ? reinterpret_cast<const float4*>(p)[0] : prim::load_fresh4(p);
                float4 a1 =
                    r == me ? reinterpret_cast<const float4*>(p)[1] : prim::load_fresh4(p + 4);
                float4 a2 =
                    r == me ? reinterpret_cast<const float4*>(p)[2] : prim::load_fresh4(p + 8);
                float4 a3 =
                    r == me ? reinterpret_cast<const float4*>(p)[3] : prim::load_fresh4(p + 12);
                v0 = prim::add4(v0, a0);
                v1 = prim::add4(v1, a1);
                v2 = prim::add4(v2, a2);
                v3 = prim::add4(v3, a3);
            }
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 idx = g_elem >> 3;
        float a[8], b[8];
#pragma unroll
        for (int k = 0; k < 8; k++) a[k] = b[k] = 0.0f;
        for (u32 r = 0u; r < nr; r++) {
            const u8* p = r == me ? mine : recv + recv_off(par, r, nr);
            uint4 pk0 = r == me ? reinterpret_cast<const uint4*>(p)[idx]
                                : load_cv4(p + u64(idx) * 16ull);
            uint4 pk1 = r == me ? reinterpret_cast<const uint4*>(p)[idx + 1u]
                                : load_cv4(p + u64(idx + 1u) * 16ull);
            add_bf16x8(a, pk0);
            add_bf16x8(b, pk1);
        }
        v0 = make_float4(a[0], a[1], a[2], a[3]);
        v1 = make_float4(a[4], a[5], a[6], a[7]);
        v2 = make_float4(b[0], b[1], b[2], b[3]);
        v3 = make_float4(b[4], b[5], b[6], b[7]);
    } else {
        u32 idx = g_elem >> 2;
        v0 = v1 = v2 = v3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 r = 0u; r < nr; r++) {
            const float* p = reinterpret_cast<const float*>(
                r == me ? mine : recv + recv_off(par, r, nr)) + u64(idx) * 4ull;
            float4 a0 = r == me ? reinterpret_cast<const float4*>(p)[0] : prim::load_fresh4(p);
            float4 a1 = r == me ? reinterpret_cast<const float4*>(p)[1] : prim::load_fresh4(p + 4);
            float4 a2 = r == me ? reinterpret_cast<const float4*>(p)[2] : prim::load_fresh4(p + 8);
            float4 a3 = r == me ? reinterpret_cast<const float4*>(p)[3] : prim::load_fresh4(p + 12);
            v0 = prim::add4(v0, a0);
            v1 = prim::add4(v1, a1);
            v2 = prim::add4(v2, a2);
            v3 = prim::add4(v3, a3);
        }
    }
}

TESSERA_FN float4 load_w4(const u8* weight, u32 col, bool w_bf16, bool aligned) {
    if (w_bf16) {
        const u16* wp = reinterpret_cast<const u16*>(weight) + col;
        if ((reinterpret_cast<u64>(wp) & 7ull) == 0ull) {
            uint2 pk = *reinterpret_cast<const uint2*>(wp);
            return make_float4(prim::from_bits(pk.x << 16), prim::from_bits(pk.x & 0xFFFF0000u),
                               prim::from_bits(pk.y << 16), prim::from_bits(pk.y & 0xFFFF0000u));
        }
        return make_float4(prim::from_bf16(wp[0]), prim::from_bf16(wp[1]), prim::from_bf16(wp[2]),
                           prim::from_bf16(wp[3]));
    }
    const float* fp = reinterpret_cast<const float*>(weight) + col;
    if (aligned) return *reinterpret_cast<const float4*>(fp);
    return make_float4(fp[0], fp[1], fp[2], fp[3]);
}

TESSERA_FN float dot4_sq(float4 v) {
    return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
}

TESSERA_FN float4 norm4(float4 s, float4 w, float inv, bool plus_one) {
    float rx = s.x * inv, ry = s.y * inv, rz = s.z * inv, rv = s.w * inv;
    return make_float4(fmaf(rx, w.x, plus_one ? rx : -0.0f),
                       fmaf(ry, w.y, plus_one ? ry : -0.0f),
                       fmaf(rz, w.z, plus_one ? rz : -0.0f),
                       fmaf(rv, w.w, plus_one ? rv : -0.0f));
}

// Unpacks 16 elements from one gathered rank buffer.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void unpack_wire_16(const u8* rp, u32 s_elem, bool is_me, bool ar_bf16, float4& v0,
                               float4& v1, float4& v2, float4& v3) {
    if constexpr (W == Wire::Fp8) {
        prim::unpack_fp8_blk(load_fp8_blk(rp, s_elem >> 4, is_me), v0, v1, v2, v3);
    } else if constexpr (W == Wire::Bf16) {
        u32 idx = s_elem >> 3;
        uint4 pk0 = is_me ? reinterpret_cast<const uint4*>(rp)[idx] : load_cv4(rp + u64(idx) * 16ull);
        uint4 pk1 = is_me ? reinterpret_cast<const uint4*>(rp)[idx + 1u]
                          : load_cv4(rp + u64(idx + 1u) * 16ull);
        unpack_bf16x8(pk0, v0, v1);
        unpack_bf16x8(pk1, v2, v3);
    } else {
        const float* p = reinterpret_cast<const float*>(rp) + s_elem;
        v0 = is_me ? reinterpret_cast<const float4*>(p)[0] : prim::load_fresh4(p);
        v1 = is_me ? reinterpret_cast<const float4*>(p)[1] : prim::load_fresh4(p + 4);
        v2 = is_me ? reinterpret_cast<const float4*>(p)[2] : prim::load_fresh4(p + 8);
        v3 = is_me ? reinterpret_cast<const float4*>(p)[3] : prim::load_fresh4(p + 12);
    }
    if constexpr (W != Wire::Bf16) {
        if (LOCAL_BF16 || ar_bf16) {
            unpack_bf16x8(pack_bf16x8(v0, v1), v0, v1);
            unpack_bf16x8(pack_bf16x8(v2, v3), v2, v3);
        }
    }
}

// Reduces 16 floats across ranks and adds the residual slice.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void add_resid_16(const u8* mine, const u8* recv, u64 par, const u8* resid, bool r_bf16,
                             bool r_al, bool ar_bf16, u32 row_base, u32 col, u32 n, u32 me, u32 nr,
                             float4 s[4]) {
    float4 a0, a1, a2, a3;
    sum_16<W>(mine, recv, par, row_base + col, n, me, nr, a0, a1, a2, a3);
    if (LOCAL_BF16 || ar_bf16) {
        unpack_bf16x8(pack_bf16x8(a0, a1), a0, a1);
        unpack_bf16x8(pack_bf16x8(a2, a3), a2, a3);
    }
    if (resid != nullptr) {
        float4 r0, r1, r2, r3;
        load_any16(resid, col >> 4, r_bf16, r_al, r0, r1, r2, r3);
        s[0] = prim::add4(a0, r0);
        s[1] = prim::add4(a1, r1);
        s[2] = prim::add4(a2, r2);
        s[3] = prim::add4(a3, r3);
    } else {
        s[0] = a0;
        s[1] = a1;
        s[2] = a2;
        s[3] = a3;
    }
}

// Norms 16 floats with `weight` and writes to `out`.
TESSERA_FN void write_norm_16(const float4 s[4], const u8* weight, bool w_bf16, bool w_al,
                              float inv, bool plus_one, u8* out, bool o_bf16, bool o_al,
                              u32 col) {
    float4 o0 = norm4(s[0], load_w4(weight, col, w_bf16, w_al), inv, plus_one);
    float4 o1 = norm4(s[1], load_w4(weight, col + 4u, w_bf16, w_al), inv, plus_one);
    float4 o2 = norm4(s[2], load_w4(weight, col + 8u, w_bf16, w_al), inv, plus_one);
    float4 o3 = norm4(s[3], load_w4(weight, col + 12u, w_bf16, w_al), inv, plus_one);
    store_any16(out, col >> 4, o_bf16, o_al, o0, o1, o2, o3);
}

// Block sum over 256 threads in fixed warp order.
TESSERA_FN float block_sum_f32(float v, float* red) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#else
    for (u32 off = warpSize / 2; off > 0u; off >>= 1) v += __shfl_xor(v, off);
    u32 lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
#endif
    if (lane == 0u) red[warp] = v;
    prim::block_sync();
    float sum = 0.0f;
    for (u32 w = 0u; w < nw; w++) sum += red[w];
    prim::block_sync();
    return sum;
}


// Packs one slice piece into the wire send buffer.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void pack_slice_piece(const typename Local<LOCAL_BF16>::type* src_r, u8* send_r,
                                 u64 lo, u64 hi, u64 p_lo, u64 p_hi, u32 tid, u32 stride,
                                 bool al = true) {
    if constexpr (W == Wire::Fp8) {
        u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
        for (u32 j = b_lo + tid; j < b_hi; j += stride) {
            float4 v0, v1, v2, v3;
            load_local16<LOCAL_BF16>(src_r, j, al, v0, v1, v2, v3);
            store_fp8_blk(send_r, j, pack_fp8_16(v0, v1, v2, v3));
        }
    } else {
        u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
        if constexpr (W == Wire::Bf16) {
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (LOCAL_BF16) {
                    if (al) {
                        *reinterpret_cast<uint4*>(send_r + u64(j) * 16ull) =
                            reinterpret_cast<const uint4*>(src_r)[j];
                    } else {
                        u16* d = reinterpret_cast<u16*>(send_r) + u64(j) * 8ull;
                        const u16* s = src_r + u64(j) * 8ull;
                        for (int k = 0; k < 8; k++) d[k] = s[k];
                    }
                } else {
                    const float* s = src_r + u64(j) * 8ull;
                    float4 a = al ? reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull]
                                  : make_float4(s[0], s[1], s[2], s[3]);
                    float4 b = al ? reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull + 1ull]
                                  : make_float4(s[4], s[5], s[6], s[7]);
                    *reinterpret_cast<uint4*>(send_r + u64(j) * 16ull) = pack_bf16x8(a, b);
                }
            }
        } else {
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (LOCAL_BF16) {
                    const u16* s = src_r + u64(j) * 4ull;
                    float4 v = al ? unpack_bf16x4(reinterpret_cast<const uint2*>(src_r)[j])
                                  : make_float4(prim::from_bf16(s[0]), prim::from_bf16(s[1]),
                                                prim::from_bf16(s[2]), prim::from_bf16(s[3]));
                    *reinterpret_cast<float4*>(send_r + u64(j) * 16ull) = v;
                } else {
                    const float* s = src_r + u64(j) * 4ull;
                    float4 v = al ? reinterpret_cast<const float4*>(src_r)[j]
                                  : make_float4(s[0], s[1], s[2], s[3]);
                    *reinterpret_cast<float4*>(send_r + u64(j) * 16ull) = v;
                }
            }
        }
    }
}

// Reduces cross slice with hop-1 input into send_cross.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void reduce_pack_pair(const typename Local<LOCAL_BF16>::type* src_cross,
                                 const u8* recv_me, u8* send_cross, u64 lo, u64 hi, u64 p_lo,
                                 u64 p_hi, u32 tid, u32 stride, bool al = true) {
    if constexpr (W == Wire::Fp8) {
        u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
        for (u32 j = b_lo + tid; j < b_hi; j += stride) {
            float4 a0, a1, a2, a3, v0, v1, v2, v3;
            load_local16<LOCAL_BF16>(src_cross, j, al, a0, a1, a2, a3);
            prim::unpack_fp8_blk(load_fp8_blk(recv_me, j, false), v0, v1, v2, v3);
            store_fp8_blk(send_cross, j,
                          pack_fp8_16(prim::add4(a0, v0), prim::add4(a1, v1), prim::add4(a2, v2),
                                      prim::add4(a3, v3)));
        }
    } else {
        u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
        if constexpr (W == Wire::Bf16) {
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                float4 a, b;
                if constexpr (LOCAL_BF16) {
                    if (al) {
                        unpack_bf16x8(reinterpret_cast<const uint4*>(src_cross)[j], a, b);
                    } else {
                        const u16* s = src_cross + u64(j) * 8ull;
                        a = make_float4(prim::from_bf16(s[0]), prim::from_bf16(s[1]),
                                        prim::from_bf16(s[2]), prim::from_bf16(s[3]));
                        b = make_float4(prim::from_bf16(s[4]), prim::from_bf16(s[5]),
                                        prim::from_bf16(s[6]), prim::from_bf16(s[7]));
                    }
                } else {
                    const float* s = src_cross + u64(j) * 8ull;
                    a = al ? reinterpret_cast<const float4*>(src_cross)[u64(j) * 2ull]
                           : make_float4(s[0], s[1], s[2], s[3]);
                    b = al ? reinterpret_cast<const float4*>(src_cross)[u64(j) * 2ull + 1ull]
                           : make_float4(s[4], s[5], s[6], s[7]);
                }
                float acc[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                add_bf16x8(acc, load_cv4(recv_me + u64(j) * 16ull));
                *reinterpret_cast<uint4*>(send_cross + u64(j) * 16ull) = pack_bf16x8(
                    make_float4(acc[0], acc[1], acc[2], acc[3]),
                    make_float4(acc[4], acc[5], acc[6], acc[7]));
            }
        } else {
            const float* rp = reinterpret_cast<const float*>(recv_me);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                float4 a;
                if constexpr (LOCAL_BF16) {
                    const u16* s = src_cross + u64(j) * 4ull;
                    a = al ? unpack_bf16x4(reinterpret_cast<const uint2*>(src_cross)[j])
                           : make_float4(prim::from_bf16(s[0]), prim::from_bf16(s[1]),
                                         prim::from_bf16(s[2]), prim::from_bf16(s[3]));
                } else {
                    const float* s = src_cross + u64(j) * 4ull;
                    a = al ? reinterpret_cast<const float4*>(src_cross)[j]
                           : make_float4(s[0], s[1], s[2], s[3]);
                }
                float4 v = prim::load_fresh4(rp + u64(j) * 4ull);
                *reinterpret_cast<float4*>(send_cross + u64(j) * 16ull) = prim::add4(a, v);
            }
        }
    }
}

// Writes one reduced BF16x8 vector to gather or local output.
template <bool GATHER, bool LOCAL_BF16>
TESSERA_FN void store_scatter_bf16(u8* send1, typename Local<LOCAL_BF16>::type* dst, u32 j,
                                   float4 lo4, float4 hi4) {
    if constexpr (GATHER) {
        *reinterpret_cast<uint4*>(send1 + u64(j) * 16ull) = pack_bf16x8(lo4, hi4);
    } else if constexpr (LOCAL_BF16) {
        reinterpret_cast<uint4*>(dst)[j] = pack_bf16x8(lo4, hi4);
    } else {
        reinterpret_cast<float4*>(dst)[u64(j) * 2ull] = lo4;
        reinterpret_cast<float4*>(dst)[u64(j) * 2ull + 1ull] = hi4;
    }
}

// Writes one reduced F32x4 vector to gather or local output.
template <bool GATHER, bool LOCAL_BF16>
TESSERA_FN void store_scatter_f32(u8* send1, typename Local<LOCAL_BF16>::type* dst, u32 j,
                                  float4 acc) {
    if constexpr (GATHER) {
        *reinterpret_cast<float4*>(send1 + u64(j) * 16ull) = acc;
    } else if constexpr (LOCAL_BF16) {
        reinterpret_cast<uint2*>(dst)[j] = pack_bf16x4(acc);
    } else {
        reinterpret_cast<float4*>(dst)[j] = acc;
    }
}

// Reduces own, pair, and cross slices to output.
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN void reduce_ring3_store(const u8* own_rs,
                                   const typename Local<LOCAL_BF16>::type* own_ptr,
                                   const u8* recv_pair, const u8* recv_cross, u8* send1,
                                   typename Local<LOCAL_BF16>::type* dst, u64 lo, u64 hi, u64 p_lo,
                                   u64 p_hi, u32 tid, u32 stride, bool direct_self) {
    if constexpr (W == Wire::Fp8) {
        u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
        for (u32 j = b_lo + tid; j < b_hi; j += stride) {
            float4 a0, a1, a2, a3, v0, v1, v2, v3;
            if (direct_self) {
                load_local16<LOCAL_BF16>(own_ptr, j, true, a0, a1, a2, a3);
            } else {
                prim::unpack_fp8_blk(load_fp8_blk(own_rs, j, true), a0, a1, a2, a3);
            }
            prim::Fp8Blk bp = load_fp8_blk(recv_pair, j, false);
            prim::Fp8Blk bc = load_fp8_blk(recv_cross, j, false);
            prim::unpack_fp8_blk(bp, v0, v1, v2, v3);
            a0 = prim::add4(a0, v0); a1 = prim::add4(a1, v1);
            a2 = prim::add4(a2, v2); a3 = prim::add4(a3, v3);
            prim::unpack_fp8_blk(bc, v0, v1, v2, v3);
            a0 = prim::add4(a0, v0); a1 = prim::add4(a1, v1);
            a2 = prim::add4(a2, v2); a3 = prim::add4(a3, v3);
            if constexpr (GATHER) {
                store_fp8_blk(send1, j, pack_fp8_16(a0, a1, a2, a3));
            } else {
                store_local16<LOCAL_BF16>(dst, j, true, a0, a1, a2, a3);
            }
        }
    } else {
        u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
        for (u32 j = v_lo + tid; j < v_hi; j += stride) {
            if constexpr (W == Wire::Bf16) {
                float4 a, b;
                if (!direct_self) {
                    unpack_bf16x8(reinterpret_cast<const uint4*>(own_rs)[j], a, b);
                } else if constexpr (LOCAL_BF16) {
                    unpack_bf16x8(reinterpret_cast<const uint4*>(own_ptr)[j], a, b);
                } else {
                    const float4* sp = reinterpret_cast<const float4*>(own_ptr);
                    a = sp[u64(j) * 2ull];
                    b = sp[u64(j) * 2ull + 1ull];
                }
                float acc[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                add_bf16x8(acc, load_cv4(recv_pair + u64(j) * 16ull));
                add_bf16x8(acc, load_cv4(recv_cross + u64(j) * 16ull));
                store_scatter_bf16<GATHER, LOCAL_BF16>(
                    send1, dst, j, make_float4(acc[0], acc[1], acc[2], acc[3]),
                    make_float4(acc[4], acc[5], acc[6], acc[7]));
            } else {
                float4 acc;
                if (!direct_self) {
                    acc = reinterpret_cast<const float4*>(own_rs)[j];
                } else if constexpr (LOCAL_BF16) {
                    acc = unpack_bf16x4(reinterpret_cast<const uint2*>(own_ptr)[j]);
                } else {
                    acc = reinterpret_cast<const float4*>(own_ptr)[j];
                }
                const float* rp = reinterpret_cast<const float*>(recv_pair) + u64(j) * 4ull;
                const float* rc = reinterpret_cast<const float*>(recv_cross) + u64(j) * 4ull;
                acc = prim::add4(prim::add4(acc, prim::load_fresh4(rp)), prim::load_fresh4(rc));
                store_scatter_f32<GATHER, LOCAL_BF16>(send1, dst, j, acc);
            }
        }
    }
}


// Unpacks one rank's wire buffer into a contiguous destination.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void unpack_one_rank(const u8* rp, typename Local<LOCAL_BF16>::type* dst_r, u32 n,
                                bool is_me, bool aligned) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if constexpr (W == Wire::Fp8) {
        const float* tail = reinterpret_cast<const float*>(rp + u64(n >> 10) * FP8_CHUNK_BYTES);
        unpack_fp8_rank<LOCAL_BF16>(
            dst_r, n, aligned, tid, stride, [&](u32 j) { return load_fp8_blk(rp, j, is_me); },
            [&](u32, u32 i) -> typename Local<LOCAL_BF16>::type {
                float v = is_me ? tail[i] : prim::load_fresh(tail + i);
                if constexpr (LOCAL_BF16) {
                    return prim::to_bf16(v);
                } else {
                    return v;
                }
            });
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = aligned ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            uint4 pk = is_me ? reinterpret_cast<const uint4*>(rp)[j]
                             : load_cv4(rp + u64(j) * 16ull);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint4*>(dst_r)[j] = pk;
            } else {
                float4 a, b;
                unpack_bf16x8(pk, a, b);
                reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
                reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
            }
        }
        const u16* hp = reinterpret_cast<const u16*>(rp);
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            u16 h = is_me ? hp[i] : prim::load_fresh(hp + i);
            if constexpr (LOCAL_BF16) {
                dst_r[i] = h;
            } else {
                dst_r[i] = prim::from_bits(u32(h) << 16);
            }
        }
    } else {
        const float* sp = reinterpret_cast<const float*>(rp);
        u32 v4 = aligned ? (n >> 2) : 0u;
        for (u32 j = tid; j < v4; j += stride) {
            float4 v = is_me ? reinterpret_cast<const float4*>(sp)[j]
                             : prim::load_fresh4(sp + u64(j) * 4ull);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint2*>(dst_r)[j] = pack_bf16x4(v);
            } else {
                reinterpret_cast<float4*>(dst_r)[j] = v;
            }
        }
        for (u32 i = (v4 << 2) + tid; i < n; i += stride) {
            float v = is_me ? sp[i] : prim::load_fresh(sp + i);
            if constexpr (LOCAL_BF16) {
                dst_r[i] = prim::to_bf16(v);
            } else {
                dst_r[i] = v;
            }
        }
    }
}


constexpr u32 PIECES = 16;

TESSERA_FN void piece_bounds(u64 slice, u32 p, u64& lo, u64& hi) {
    u64 step = ((slice / PIECES) + 15ull) & ~15ull;
    lo = min(slice, step * u64(p));
    hi = p == PIECES - 1u ? slice : min(slice, step * u64(p + 1u));
}

TESSERA_FN void piece_bounds_fp8(u64 slice_pkts, u32 p, u64& p_lo, u64& p_hi) {
    u64 step = (slice_pkts + u64(PIECES) - 1ull) / u64(PIECES);
    p_lo = min(slice_pkts, step * u64(p));
    p_hi = p == PIECES - 1u ? slice_pkts : min(slice_pkts, step * u64(p + 1u));
}

template <Wire W>
TESSERA_FN void piece_span(u64 slice, u64 slice_chunks, u32 p, bool single_piece, u64& lo, u64& hi,
                           u64& p_lo, u64& p_hi) {
    if constexpr (W == Wire::Fp8) {
        p_lo = 0ull;
        p_hi = slice_chunks;
        if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
        lo = p_lo * FP8_CHUNK_BYTES;
        hi = p_hi * FP8_CHUNK_BYTES;
    } else {
        p_lo = 0ull;
        p_hi = 0ull;
        lo = 0ull;
        hi = slice;
        if (!single_piece) piece_bounds(slice, p, lo, hi);
    }
}

// Unpacks this rank's staged wire slice into dst_me.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void unpack_self_pieces(const u8* send, typename Local<LOCAL_BF16>::type* dst_me,
                                   u64 slice, u64 slice_chunks, bool single_piece, bool dst_al) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        if constexpr (W == Wire::Fp8) {
            u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 v0, v1, v2, v3;
                prim::unpack_fp8_blk(load_fp8_blk(send, j, true), v0, v1, v2, v3);
                store_local16<LOCAL_BF16>(dst_me, j, dst_al, v0, v1, v2, v3);
            }
        } else {
            u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    store_bf16_vec<LOCAL_BF16>(dst_me, j, reinterpret_cast<const uint4*>(send)[j],
                                               dst_al);
                } else {
                    store_f32_vec<LOCAL_BF16>(dst_me, j, reinterpret_cast<const float4*>(send)[j],
                                              dst_al);
                }
            }
        }
    }
}

}  // namespace arx
