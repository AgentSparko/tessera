// Fused ROCm HyperConn up-mix kernels for Q8_0 weights.

#if defined(TESSERA_HIP)

#ifndef HCM_THREADS
#define HCM_THREADS 256
#endif
#ifndef HCM_NT_HN
#define HCM_NT_HN 1
#endif
#ifndef HCM_FAST_SIG
#define HCM_FAST_SIG 1
#endif

using namespace tessera;

namespace {

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));

TESSERA_FN float q8_sig(float x) {
    if constexpr (HCM_FAST_SIG != 0) {
        float e;
        asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(-x * 1.4426950408889634f));
        return 1.0f / (1.0f + e);
    } else { return 1.0f / (1.0f + expf(-x)); }
}

template <typename T>
TESSERA_FN T q8_ld_hn1(const T* p) {
    if constexpr (HCM_NT_HN != 0) return __builtin_nontemporal_load(p);
    else return *p;
}

TESSERA_FN u32 q8_pack2(float a, float b) {
    float ca = __builtin_amdgcn_fmed3f(a, -65504.0f, 65504.0f);
    float cb = __builtin_amdgcn_fmed3f(b, -65504.0f, 65504.0f);
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(ca, cb));
}

TESSERA_FN _Float16 q8_f16_safe(float v) {
    return static_cast<_Float16>(__builtin_amdgcn_fmed3f(v, -65504.0f, 65504.0f));
}

TESSERA_FN float q8_f16_f32(u16 bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

TESSERA_FN void q8_store1(void* dst, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(dst)[idx] = prim::to_bf16(v);
    else reinterpret_cast<float*>(dst)[idx] = v;
}

TESSERA_FN void q8_mix_row(
    const void* hn_p, void* out_p, u32 row, u32 col, u32 hidden,
    float a0, float a1, float a2, float a3, bool hn_bf16, bool out_bf16) {
    u64 hb = u64(row) * 4ull * u64(hidden) + u64(col);
    float hv0, hv1, hv2, hv3;
    if (hn_bf16) {
        const u16* hp = static_cast<const u16*>(hn_p) + hb;
        hv0 = prim::from_bf16(q8_ld_hn1(hp));
        hv1 = prim::from_bf16(q8_ld_hn1(hp + hidden));
        hv2 = prim::from_bf16(q8_ld_hn1(hp + u64(hidden) * 2ull));
        hv3 = prim::from_bf16(q8_ld_hn1(hp + u64(hidden) * 3ull));
    } else {
        const float* hp = static_cast<const float*>(hn_p) + hb;
        hv0 = q8_ld_hn1(hp);
        hv1 = q8_ld_hn1(hp + hidden);
        hv2 = q8_ld_hn1(hp + u64(hidden) * 2ull);
        hv3 = q8_ld_hn1(hp + u64(hidden) * 3ull);
    }
    float sum = fmaf(hv3, q8_sig(a3),
                fmaf(hv2, q8_sig(a2),
                fmaf(hv1, q8_sig(a1), hv0 * q8_sig(a0))));
    q8_store1(out_p, u64(row) * u64(hidden) + u64(col), sum * 0.25f, out_bf16);
}

TESSERA_FN uint2 q8_unpack4_f16(u32 w4, _Float16 sc) {
    f16x2 vsc = {sc, sc};
    f16x2 vbias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    u32 u = w4 ^ 0x80808080u;
    u32 lo = __builtin_amdgcn_perm(0x00640064u, u, 0x04010400u);
    u32 hi = __builtin_amdgcn_perm(0x00640064u, u, 0x04030402u);
    return make_uint2(
        __builtin_bit_cast(u32, (__builtin_bit_cast(f16x2, lo) + vbias) * vsc),
        __builtin_bit_cast(u32, (__builtin_bit_cast(f16x2, hi) + vbias) * vsc));
}

TESSERA_FN void q8_unpack_blk_f16(u16 rw_sc, uint4 rw0, uint4 rw1, _Float16* row_dst, u32 k0, u32 rsw) {
    _Float16 hsc = __builtin_bit_cast(_Float16, rw_sc);
    u32 ws[8] = {rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w};
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        uint2 u0 = q8_unpack4_f16(ws[q * 2u], hsc);
        uint2 u1 = q8_unpack4_f16(ws[q * 2u + 1u], hsc);
        *reinterpret_cast<uint4*>(&row_dst[(k0 + q * 8u) ^ rsw]) = make_uint4(u0.x, u0.y, u1.x, u1.y);
    }
}

TESSERA_FN float4 q8_unpack4_f32(u32 w4) {
    return make_float4(float(static_cast<signed char>(w4)),
                       float(static_cast<signed char>(w4 >> 8u)),
                       float(static_cast<signed char>(w4 >> 16u)),
                       float(static_cast<signed char>(w4 >> 24u)));
}

TESSERA_FN prim::wmma_f16 q8_f16_frag(const _Float16 row_p[64], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(prim::wmma_f16, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(prim::wmma_f16, v);
#endif
}

TESSERA_FN uint4 q8_bf16_to_f16x8(uint4 u) {
    f16x2 a = {q8_f16_safe(prim::from_bf16(u16(u.x))),
               q8_f16_safe(prim::from_bf16(u16(u.x >> 16u)))};
    f16x2 b = {q8_f16_safe(prim::from_bf16(u16(u.y))),
               q8_f16_safe(prim::from_bf16(u16(u.y >> 16u)))};
    f16x2 c = {q8_f16_safe(prim::from_bf16(u16(u.z))),
               q8_f16_safe(prim::from_bf16(u16(u.z >> 16u)))};
    f16x2 d = {q8_f16_safe(prim::from_bf16(u16(u.w))),
               q8_f16_safe(prim::from_bf16(u16(u.w >> 16u)))};
    return make_uint4(__builtin_bit_cast(u32, a), __builtin_bit_cast(u32, b),
                      __builtin_bit_cast(u32, c), __builtin_bit_cast(u32, d));
}

template <bool DOWN_BF16>
TESSERA_FN float4 q8_load_x4(const void* down_p, u64 off) {
    if constexpr (DOWN_BF16) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(down_p) + off);
        return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                           prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(down_p) + off);
}

template <bool DOWN_BF16, u32 BM, u32 THREADS>
TESSERA_FN void q8_fetch_x(
    const void* down_p, u32 r0, u32 m, u32 k, u32 kb, u32 tid, bool full_m, float4 (&rx)[4],
    uint4 (&rxb)[2]) {
    if constexpr (DOWN_BF16) {
        constexpr u32 STEP = THREADS / 8u;
        u32 tr = tid >> 3u, tc = (tid & 7u) << 3u;
        const u16* xb = static_cast<const u16*>(down_p);
#pragma unroll
        for (u32 s = 0u; s < BM / STEP; s++) {
            u32 row = r0 + s * STEP + tr;
            rxb[s] = ((full_m || row < m) && kb + tc < k)
                         ? *reinterpret_cast<const uint4*>(xb + u64(row) * k + kb + tc)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        constexpr u32 STEP = THREADS / 16u;
        u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;
        const float* xp = static_cast<const float*>(down_p);
#pragma unroll
        for (u32 s = 0u; s < BM / STEP; s++) {
            u32 row = r0 + s * STEP + tr;
            rx[s] = ((full_m || row < m) && kb + tc < k)
                        ? *reinterpret_cast<const float4*>(xp + u64(row) * k + kb + tc)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <bool DOWN_BF16, u32 BM, u32 THREADS>
TESSERA_FN void q8_store_x(
    const float4 (&rx)[4], const uint4 (&rxb)[2], _Float16 s_x[BM][64], u32 tid) {
    if constexpr (DOWN_BF16) {
        constexpr u32 STEP = THREADS / 8u;
        u32 tr = tid >> 3u, tc = (tid & 7u) << 3u;
#pragma unroll
        for (u32 s = 0u; s < BM / STEP; s++) {
            u32 rl = s * STEP + tr;
            *reinterpret_cast<uint4*>(&s_x[rl][tc ^ ((rl & 7u) << 3u)]) = q8_bf16_to_f16x8(rxb[s]);
        }
    } else {
        constexpr u32 STEP = THREADS / 16u;
        u32 tr = tid >> 4u, tc = (tid & 15u) << 2u;
#pragma unroll
        for (u32 s = 0u; s < BM / STEP; s++) {
            u32 rl = s * STEP + tr;
            *reinterpret_cast<uint2*>(&s_x[rl][tc ^ ((rl & 7u) << 3u)]) =
                make_uint2(q8_pack2(rx[s].x, rx[s].y), q8_pack2(rx[s].z, rx[s].w));
        }
    }
}

template <bool DOWN_BF16>
TESSERA_FN void rocm_up_mix_q8_pf(
    const void* __restrict__ down_p, const u8* __restrict__ w_up, const void* __restrict__ hn_p,
    void* __restrict__ out_p, u32 m, u32 hidden, u32 k, bool hn_bf16, bool out_bf16) {
    static_assert(HCM_THREADS == 256, "rocm_up_mix_q8_pf assumes 256 threads");
    alignas(16) __shared__ _Float16 s_x[64][64];
    alignas(16) __shared__ _Float16 s_w[128][64];

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm_id = warp >> 1u, wn_id = warp & 1u, lane16 = lane & 15u, half_r = lane >> 4u;
    u32 c0 = blockIdx.x << 5u, r0 = blockIdx.y << 6u, ng = k >> 5u;
    if (r0 >= m) return;

    u32 q4 = tid & 3u, cl0 = tid >> 2u, hh0 = cl0 >> 4u, col_in = cl0 & 15u;
    u32 lsw = (lane16 & 7u) << 3u, xr = wm_id * 16u + lane16, w_base = (wn_id << 6u) | lane16;
    bool full_m = (r0 + 64u <= m);
    bool aligned_pair = ((ng & 1u) == 0u) && ((reinterpret_cast<u64>(w_up) & 3ull) == 0ull);

    prim::wmma_f32 acc[4] = {};
    float4 rx[4];
    uint4 rxb[2], rw[2];
    u32 rtail[2] = {0u, 0u};

    auto fetch_x = [&](u32 kb) {
        q8_fetch_x<DOWN_BF16, 64u, 256u>(down_p, r0, m, k, kb, tid, full_m, rx, rxb);
    };

    auto store_tiles = [&]() {
        q8_store_x<DOWN_BF16, 64u, 256u>(rx, rxb, s_x, tid);
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            uint4 v = rw[s];
            u32 nxt = __shfl_down(v.x, 1, 32);
            u32 sc_raw = (q4 == 0u) ? (v.x & 0xFFFFu) : ((q4 == 2u) ? (v.x >> 16u) : 0u);
            u32 sc_b = __shfl(sc_raw, static_cast<int>(lane & ~1u), 32);
            _Float16 hsc = __builtin_bit_cast(_Float16, static_cast<u16>(sc_b));
            u32 w0, w1, w2, w3;
            if (q4 < 2u) {
                w0 = __builtin_amdgcn_alignbyte(v.y, v.x, 2u);
                w1 = __builtin_amdgcn_alignbyte(v.z, v.y, 2u);
                w2 = __builtin_amdgcn_alignbyte(v.w, v.z, 2u);
                w3 = __builtin_amdgcn_alignbyte(nxt, v.w, 2u);
            } else {
                w0 = v.y;
                w1 = v.z;
                w2 = v.w;
                w3 = (q4 == 3u) ? rtail[s] : nxt;
            }
            u32 cl = (s << 6u) | cl0, rsw = (cl & 7u) << 3u;
            uint2 u0 = q8_unpack4_f16(w0, hsc), u1 = q8_unpack4_f16(w1, hsc);
            *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u) ^ rsw]) =
                make_uint4(u0.x, u0.y, u1.x, u1.y);
            uint2 u2 = q8_unpack4_f16(w2, hsc), u3 = q8_unpack4_f16(w3, hsc);
            *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u + 8u) ^ rsw]) =
                make_uint4(u2.x, u2.y, u3.x, u3.y);
        }
    };

    auto wmma_step = [&]() {
#pragma clang loop unroll(disable)
        for (u32 kk = 0u; kk < 64u; kk += 16u) {
            prim::wmma_f16 xh = q8_f16_frag(s_x[xr], lsw, kk, lane);
#pragma unroll
            for (u32 hh = 0u; hh < 4u; hh++) {
                prim::wmma_f16 wh = q8_f16_frag(s_w[w_base | (hh << 4u)], lsw, kk, lane);
                acc[hh] = prim::mma_f16(acc[hh], xh, wh);
            }
        }
    };

    if (aligned_pair) {
        auto fetch_fast = [&](u32 gb) {
            fetch_x(gb << 5u);
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                u64 wr = u64(hh0) * hidden + u64(c0 + (s << 4u) + col_in);
                const u32* wp = reinterpret_cast<const u32*>(w_up + (wr * ng + gb) * 34u);
                rw[s] = *reinterpret_cast<const uint4*>(wp + q4 * 4u);
                rtail[s] = (q4 == 3u) ? wp[16] : 0u;
            }
        };
        if (ng > 0u) fetch_fast(0u);
        for (u32 gb = 0u; gb < ng; gb += 2u) {
            store_tiles();
            prim::lds_barrier();
            bool has_nxt = gb + 2u < ng;
            if (has_nxt) fetch_fast(gb + 2u);
            wmma_step();
            if (has_nxt) prim::lds_barrier();
        }
    } else {
        for (u32 gb = 0u; gb < ng; gb += 2u) {
            fetch_x(gb << 5u);
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                u64 wr = u64(hh0) * hidden + u64(c0 + (s << 4u) + col_in);
                const u8* bp = w_up + (wr * ng + gb) * 34u;
                rw[s] = make_uint4(0u, 0u, 0u, 0u);
                rtail[s] = 0u;
                if (gb + 2u <= ng) {
                    __builtin_memcpy(&rw[s], bp + q4 * 16u, 16u);
                    if (q4 == 3u) __builtin_memcpy(&rtail[s], bp + 64u, 4u);
                } else if (q4 < 2u) {
                    __builtin_memcpy(&rw[s], bp + q4 * 16u, 16u);
                } else if (q4 == 2u) {
                    u16 t2;
                    __builtin_memcpy(&t2, bp + 32u, 2u);
                    rw[s] = make_uint4(u32(t2), 0u, 0u, 0u);
                }
            }
            store_tiles();
            prim::lds_barrier();
            wmma_step();
            if (gb + 2u < ng) prim::lds_barrier();
        }
    }

    u32 col = c0 + (wn_id << 4u) + lane16;
    u32 rm = r0 + (wm_id << 4u);
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        u32 row = rm + prim::wmma_row(half_r, e);
        if (full_m || row < m) {
            q8_mix_row(
                hn_p, out_p, row, col, hidden, acc[0][e], acc[1][e], acc[2][e], acc[3][e],
                hn_bf16, out_bf16);
        }
    }
}

template <bool DOWN_BF16, u32 MR, bool USE_CACHE>
TESSERA_FN void q8_dec_dot(
    const u32* dst, u32 s, const void* down_p, const float4 (&xv0)[8], u32 m, u32 k, u32 gb,
    float (&acc)[MR]) {
    asm volatile("" ::: "memory");
    u32 byte0 = s * 34u, d0 = byte0 >> 2u;
    float sc = q8_f16_f32(static_cast<u16>(dst[d0] >> ((byte0 & 3u) << 3u)));
    u32 byte1 = byte0 + 2u, b0 = byte1 >> 2u, drem = byte1 & 3u;
    u32 cur = dst[b0];
    float part[MR];
#pragma unroll
    for (u32 r = 0u; r < MR; r++) part[r] = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        u32 nxt = dst[b0 + q + 1u];
        u32 w4 = __builtin_amdgcn_alignbyte(nxt, cur, drem);
        cur = nxt;
        float4 wv = q8_unpack4_f32(w4);
        u32 kk = ((gb + s) << 5u) + (q << 2u);
#pragma unroll
        for (u32 r = 0u; r < MR; r++) {
            if (MR <= 2u || r < m) {
                float4 xv = USE_CACHE ? xv0[q] : q8_load_x4<DOWN_BF16>(down_p, u64(r) * k + kk);
                part[r] = fmaf(wv.x, xv.x,
                               fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, part[r]))));
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < MR; r++) {
        if (MR <= 2u || r < m) acc[r] = fmaf(sc, part[r], acc[r]);
    }
}

template <u32 MR>
TESSERA_FN void q8_dec_emit(
    const float (&acc)[MR], const void* hn_p, void* out_p, u32 m, u32 hidden, u32 col, u32 lane,
    u32 h, u32 s, bool hn_bf16, bool out_bf16) {
#pragma unroll
    for (u32 r = 0u; r < MR; r++) {
        if (MR <= 2u || r < m) {
            float v = acc[r];
            v += __shfl_down(v, 4);
            v += __shfl_down(v, 2);
            v += __shfl_down(v, 1);
            float g = 0.0f;
            if (s == 0u) {
                u64 hi = (u64(r) * 4ull + h) * hidden + col;
                float hv = hn_bf16 ? prim::from_bf16(static_cast<const u16*>(hn_p)[hi])
                                   : static_cast<const float*>(hn_p)[hi];
                g = hv * q8_sig(v);
            }
            g += __shfl_down(g, 16);
            g += __shfl_down(g, 8);
            if (lane == 0u) q8_store1(out_p, u64(r) * hidden + col, g * 0.25f, out_bf16);
        }
    }
}

template <bool DOWN_BF16, u32 MR, u32 RN>
TESSERA_FN void rocm_up_mix_q8_dec(
    const void* __restrict__ down_p, const u8* __restrict__ w_up, const void* __restrict__ hn_p,
    void* __restrict__ out_p, u32 m, u32 hidden, u32 k, bool hn_bf16, bool out_bf16) {
    alignas(16) __shared__ u32 sb[2][4][72];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 h = lane >> 3u, s = lane & 7u, base = (blockIdx.x * 2u + warp) * RN;
    u32 ng = k >> 5u;
    bool aligned_row = ((ng & 1u) == 0u) && ((reinterpret_cast<u64>(w_up) & 3ull) == 0ull);
    u32* dst = sb[warp][h];
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    float4 xv0[8];

    auto load_w8 = [&](const u8* wp, uint4& w0, uint4& w1, uint4& w2) {
        if (aligned_row) {
            w0 = *reinterpret_cast<const uint4*>(wp + s * 16u);
            w1 = *reinterpret_cast<const uint4*>(wp + (s + 8u) * 16u);
            w2 = (s == 0u) ? *reinterpret_cast<const uint4*>(wp + 256u) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            __builtin_memcpy(&w0, wp + s * 16u, 16u);
            __builtin_memcpy(&w1, wp + (s + 8u) * 16u, 16u);
            w2 = make_uint4(0u, 0u, 0u, 0u);
            if (s == 0u) __builtin_memcpy(&w2, wp + 256u, 16u);
        }
    };

    if (k == 256u) {
        if constexpr (MR == 1u) {
#pragma unroll
            for (u32 q = 0u; q < 8u; q++) xv0[q] = q8_load_x4<DOWN_BF16>(down_p, (s << 5u) + (q << 2u));
        }
        const u8* wbase = w_up + (u64(h) * hidden + base) * 272u;
        uint4 w0, w1, w2;
        load_w8(wbase, w0, w1, w2);
#pragma unroll
        for (u32 off = 0u; off < RN; off++) {
            dst4[s] = w0;
            dst4[s + 8u] = w1;
            if (s == 0u) dst4[16u] = w2;
            if (off + 1u < RN) load_w8(wbase + u64(off + 1u) * 272u, w0, w1, w2);
            float acc[MR];
#pragma unroll
            for (u32 r = 0u; r < MR; r++) acc[r] = 0.0f;
            q8_dec_dot<DOWN_BF16, MR, MR == 1u>(dst, s, down_p, xv0, m, 256u, 0u, acc);
            q8_dec_emit<MR>(acc, hn_p, out_p, m, hidden, base + off, lane, h, s, hn_bf16, out_bf16);
        }
        return;
    }

    for (u32 off = 0u; off < RN; off++) {
        u32 col = base + off;
        const u8* wr = w_up + (u64(h) * hidden + col) * ng * 34u;
        float acc[MR];
#pragma unroll
        for (u32 r = 0u; r < MR; r++) acc[r] = 0.0f;
        u32 gb = 0u;
        for (; gb + 8u <= ng; gb += 8u) {
            uint4 w0, w1, w2;
            load_w8(wr + u64(gb) * 34u, w0, w1, w2);
            dst4[s] = w0;
            dst4[s + 8u] = w1;
            if (s == 0u) dst4[16u] = w2;
            q8_dec_dot<DOWN_BF16, MR, false>(dst, s, down_p, xv0, m, k, gb, acc);
        }
        if (gb + s < ng) {
            const u8* bp = wr + u64(gb + s) * 34u;
            u16 sb16;
            __builtin_memcpy(&sb16, bp, 2u);
            float sc = q8_f16_f32(sb16);
            float part[MR];
#pragma unroll
            for (u32 r = 0u; r < MR; r++) part[r] = 0.0f;
#pragma unroll
            for (u32 q = 0u; q < 8u; q++) {
                u32 w4;
                __builtin_memcpy(&w4, bp + 2u + q * 4u, 4u);
                float4 wv = q8_unpack4_f32(w4);
                u32 kk = ((gb + s) << 5u) + (q << 2u);
#pragma unroll
                for (u32 r = 0u; r < MR; r++) {
                    if (MR <= 2u || r < m) {
                        float4 xv = q8_load_x4<DOWN_BF16>(down_p, u64(r) * k + kk);
                        part[r] = fmaf(wv.x, xv.x,
                                       fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, part[r]))));
                    }
                }
            }
#pragma unroll
            for (u32 r = 0u; r < MR; r++) {
                if (MR <= 2u || r < m) acc[r] = fmaf(sc, part[r], acc[r]);
            }
        }
        q8_dec_emit<MR>(acc, hn_p, out_p, m, hidden, col, lane, h, s, hn_bf16, out_bf16);
    }
}

template <bool DOWN_BF16>
TESSERA_FN void rocm_up_mix_q8_r16x16(
    const void* __restrict__ down_p, const u8* __restrict__ w_up, const void* __restrict__ hn_p,
    void* __restrict__ out_p, u32 m, u32 hidden, u32 k, bool hn_bf16, bool out_bf16) {
    alignas(16) __shared__ _Float16 s_x[16][64];
    alignas(16) __shared__ _Float16 s_w[64][64];

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 lane16 = lane & 15u, half_r = lane >> 4u, lsw = (lane16 & 7u) << 3u;
    u32 c0 = blockIdx.x << 4u, r0 = blockIdx.y << 4u, ng = k >> 5u;
    if (r0 >= m) return;

    u32 cl = tid >> 1u, part = tid & 1u, k0 = part << 5u, rsw = (cl & 7u) << 3u;
    u32 col_in = cl & 15u, hh_lo = cl >> 4u;
    bool full_m = (r0 + 16u <= m);

    prim::wmma_f32 acc[2] = {};
    float4 rx[4];
    uint4 rxb[2], rw0[2], rw1[2];
    u16 rw_sc[2] = {0u, 0u};

    auto fetch = [&](u32 gb) {
        q8_fetch_x<DOWN_BF16, 16u, 64u>(down_p, r0, m, k, gb << 5u, tid, full_m, rx, rxb);
        u32 g = gb + part;
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            if (g < ng) {
                u64 wr = u64((s << 1u) | hh_lo) * hidden + u64(c0 + col_in);
                const u8* bp = w_up + (wr * ng + g) * 34u;
                __builtin_memcpy(&rw_sc[s], bp, 2u);
                __builtin_memcpy(&rw0[s], bp + 2u, 16u);
                __builtin_memcpy(&rw1[s], bp + 18u, 16u);
            } else {
                rw_sc[s] = 0u;
                rw0[s] = rw1[s] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store = [&]() {
        q8_store_x<DOWN_BF16, 16u, 64u>(rx, rxb, s_x, tid);
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            q8_unpack_blk_f16(rw_sc[s], rw0[s], rw1[s], s_w[(s << 5u) | cl], k0, rsw);
        }
    };

    if (ng > 0u) {
        fetch(0u);
        store();
        prim::lds_barrier();
        for (u32 gb = 0u; gb < ng; gb += 2u) {
            bool has_nxt = gb + 2u < ng;
            if (has_nxt) fetch(gb + 2u);
#pragma clang loop unroll(disable)
            for (u32 kk = 0u; kk < 64u; kk += 16u) {
                prim::wmma_f16 xh = q8_f16_frag(s_x[lane16], lsw, kk, lane);
                prim::wmma_f16 w0 = q8_f16_frag(s_w[(warp << 5u) | lane16], lsw, kk, lane);
                acc[0] = prim::mma_f16(acc[0], xh, w0);
                prim::wmma_f16 w1 = q8_f16_frag(s_w[(warp << 5u) | 16u | lane16], lsw, kk, lane);
                acc[1] = prim::mma_f16(acc[1], xh, w1);
            }
            if (has_nxt) {
                prim::lds_barrier();
                store();
                prim::lds_barrier();
            }
        }
    }

    prim::lds_barrier();
    float* s_ep = reinterpret_cast<float*>(&s_w[0][0]);
    u32 col = c0 + lane16;
    auto load_hn = [&](u64 hi) {
        return hn_bf16 ? prim::from_bf16(static_cast<const u16*>(hn_p)[hi])
                       : static_cast<const float*>(hn_p)[hi];
    };
    if (warp == 1u) {
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 rl = prim::wmma_row(half_r, e), row = r0 + rl;
            if (full_m || row < m) {
                u64 hb = u64(row) * 4ull * hidden + col;
                float p = fmaf(load_hn(hb + 2ull * hidden), q8_sig(acc[0][e]),
                               load_hn(hb + 3ull * hidden) * q8_sig(acc[1][e]));
                s_ep[rl * 16u + lane16] = p;
            }
        }
    }
    prim::lds_barrier();
    if (warp == 0u) {
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 rl = prim::wmma_row(half_r, e), row = r0 + rl;
            if (full_m || row < m) {
                u64 hb = u64(row) * 4ull * hidden + col;
                float p = fmaf(load_hn(hb), q8_sig(acc[0][e]),
                               fmaf(load_hn(hb + hidden), q8_sig(acc[1][e]),
                                    s_ep[rl * 16u + lane16]));
                q8_store1(out_p, u64(row) * hidden + col, p * 0.25f, out_bf16);
            }
        }
    }
}

}  // namespace

#define HC_Q8_DEC_THREADS 64
#if defined(HCM_DEC_WAVES)
#define HC_Q8_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(HCM_DEC_WAVES, 16)))
#else
#define HC_Q8_BOUNDS(NT) __launch_bounds__(NT)
#endif
#if defined(HCM_PF_WAVES)
#define HC_Q8_PF_BOUNDS __launch_bounds__(HCM_THREADS) __attribute__((amdgpu_waves_per_eu(HCM_PF_WAVES, 16)))
#else
#define HC_Q8_PF_BOUNDS HC_Q8_BOUNDS(HCM_THREADS)
#endif

#define HC_Q8_PF_DEF(NAME, DB)                                                                    \
    extern "C" __global__ HC_Q8_PF_BOUNDS void NAME(                                              \
        const void* __restrict__ down_p, const u8* __restrict__ w_up,                             \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        rocm_up_mix_q8_pf<DB>(                                                                    \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);     \
    }

#define HC_Q8_R16_DEF(NAME, DB)                                                                   \
    extern "C" __global__ HC_Q8_BOUNDS(HC_Q8_DEC_THREADS) void NAME(                              \
        const void* __restrict__ down_p, const u8* __restrict__ w_up,                             \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        rocm_up_mix_q8_r16x16<DB>(                                                                \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);     \
    }

#define HC_Q8_DEC_DEF(NAME, DB, MR, RN)                                                           \
    extern "C" __global__ HC_Q8_BOUNDS(HC_Q8_DEC_THREADS) void NAME(                              \
        const void* __restrict__ down_p, const u8* __restrict__ w_up,                             \
        const void* __restrict__ hn_p, void* __restrict__ out_p, u32 m, u32 hidden, u32 k,        \
        u32 flags) {                                                                              \
        rocm_up_mix_q8_dec<DB, MR, RN>(                                                           \
            down_p, w_up, hn_p, out_p, m, hidden, k, (flags & 2u) != 0u, (flags & 4u) != 0u);     \
    }

HC_Q8_PF_DEF(rocm_hc_up_mix_q8_f32, false)
HC_Q8_PF_DEF(rocm_hc_up_mix_q8_bf16, true)
HC_Q8_R16_DEF(rocm_hc_up_mix_q8_r16x16_f32, false)
HC_Q8_R16_DEF(rocm_hc_up_mix_q8_r16x16_bf16, true)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_f32_m1, false, 1u, 4u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_f32_m2, false, 2u, 1u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_f32_m4, false, 4u, 1u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_f32_m8, false, 8u, 1u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_bf16_m1, true, 1u, 4u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_bf16_m2, true, 2u, 1u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_bf16_m4, true, 4u, 1u)
HC_Q8_DEC_DEF(rocm_hc_up_mix_q8_dec_bf16_m8, true, 8u, 1u)

#undef HC_Q8_DEC_THREADS
#undef HC_Q8_BOUNDS
#undef HC_Q8_PF_BOUNDS
#undef HC_Q8_PF_DEF
#undef HC_Q8_R16_DEF
#undef HC_Q8_DEC_DEF

#endif  // defined(TESSERA_HIP)
