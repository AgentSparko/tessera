// Coalesced CUDA Gated DeltaNet decode kernels.

#include <tessera/1/core>

using namespace tessera;

#ifndef DDEC_THREADS
#define DDEC_THREADS 64
#endif
#ifndef DDEC_GROUPS
#define DDEC_GROUPS 8
#endif
#ifndef DDEC_V4_WARPS
#define DDEC_V4_WARPS 8
#endif
#ifndef DDEC_V4_THREADS
#define DDEC_V4_THREADS (DDEC_V4_WARPS * 32)
#endif
#ifndef DDEC_V4_GROUPS
#define DDEC_V4_GROUPS 3
#endif
#ifndef DDEC_FAST_EXP
#define DDEC_FAST_EXP 0
#endif
#ifndef DDEC_EVICT
#define DDEC_EVICT 0
#endif
#ifndef DDEC_ALL_BF16
#define DDEC_ALL_BF16 0
#endif
#ifndef DDEC_LDS4
#define DDEC_LDS4 0
#endif

#if defined(TESSERA_CUDA)

static_assert(DDEC_THREADS == 64 && DDEC_V4_THREADS == DDEC_V4_WARPS * 32 &&
                  (DDEC_V4_WARPS == 2 || DDEC_V4_WARPS == 4 || DDEC_V4_WARPS == 8),
              "DDEC thread count");

namespace {

TESSERA_FN float ddec_exp(float x) {
#if DDEC_FAST_EXP
    return __expf(x);
#else
    return expf(x);
#endif
}

TESSERA_FN float4 ddec_ld_st4(const float* p, u64 pol) {
#if DDEC_EVICT == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32 a, b, c, d;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p), "l"(pol));
    return make_float4(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
#elif DDEC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a, b, c, d;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p), "l"(pol));
    return make_float4(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
#else
    (void)pol;
    return *reinterpret_cast<const float4*>(p);
#endif
}

TESSERA_FN void ddec_st_st4(float* p, float4 v, u64 pol) {
#if DDEC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = __float_as_uint(v.x), b = __float_as_uint(v.y), c = __float_as_uint(v.z), d = __float_as_uint(v.w);
    asm("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d), "l"(pol));
#else
    (void)pol;
    *reinterpret_cast<float4*>(p) = v;
#endif
}

TESSERA_FN float ddec_from_bf16(u16 b) { return __uint_as_float(u32(b) << 16u); }

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
TESSERA_FN u16 ddec_to_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    return u16((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
#endif

TESSERA_FN u32 ddec_pack_bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return u32(ddec_to_bf16(a)) | (u32(ddec_to_bf16(b)) << 16u);
#endif
}

TESSERA_FN float ddec_ld1(const float* p, u64 idx, bool bf16) {
    return bf16 ? ddec_from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}

TESSERA_FN float2 ddec_ld2(const float* p, u64 idx, bool bf16) {
    if (!bf16) return *reinterpret_cast<const float2*>(p + idx);
    u32 raw = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx);
    return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
}

TESSERA_FN void ddec_st2(float* p, u64 idx, float2 v, bool bf16) {
    if (!bf16) *reinterpret_cast<float2*>(p + idx) = v;
    else *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = ddec_pack_bf16(v.x, v.y);
}

TESSERA_FN float ddec_wred(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

template <bool WIDE> struct DdecVec;

template <> struct DdecVec<false> {
    using T = float2;
    static constexpr u32 WARPS = 2u, I_PER = 16u, TILE_SH = 4u, ELEM_SH = 1u;
    static TESSERA_FN T zero() { return make_float2(0.0f, 0.0f); }
    static TESSERA_FN T ld_io(const float* p, u64 i, bool bf) { return ddec_ld2(p, i, bf); }
    static TESSERA_FN void st_io(float* p, u64 i, T v, bool bf) { ddec_st2(p, i, v, bf); }
    static TESSERA_FN T ld_st(const float* p, u64) { return *reinterpret_cast<const float2*>(p); }
    static TESSERA_FN void st_st(float* p, T v, u64) { *reinterpret_cast<float2*>(p) = v; }
    static TESSERA_FN void scale_only(T& s, float f) { s.x *= f; s.y *= f; }
    static TESSERA_FN void acc_only(const T& s, float k, T& a) {
        a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y);
    }
    static TESSERA_FN void scale_acc(T& s, float f, float k, T& a) {
        s.x *= f; s.y *= f; a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y);
    }
    static TESSERA_FN void upd_acc(T& s, float k, float q, T c, T& o) {
        s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y);
        o.x = fmaf(s.x, q, o.x); o.y = fmaf(s.y, q, o.y);
    }
    static TESSERA_FN void upd_only(T& s, float k, T c) {
        s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y);
    }
    static TESSERA_FN T sub_sc(T v, T a, float b) {
        return make_float2((v.x - a.x) * b, (v.y - a.y) * b);
    }
    static TESSERA_FN void wred(T& v) { v.x = ddec_wred(v.x); v.y = ddec_wred(v.y); }
    static TESSERA_FN T sum_w(const T r[WARPS][8], u32 j) {
        return make_float2(r[0][j].x + r[1][j].x, r[0][j].y + r[1][j].y);
    }
};

template <> struct DdecVec<true> {
    using T = float4;
    static constexpr u32 WARPS = DDEC_V4_WARPS, I_PER = 32u / DDEC_V4_WARPS, TILE_SH = 5u, ELEM_SH = 2u;
    static TESSERA_FN T zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static TESSERA_FN T ld_io(const float* p, u64 i, bool bf) {
        if (!bf) return *reinterpret_cast<const float4*>(p + i);
        uint2 r = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + i);
        return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                           __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
    }
    static TESSERA_FN void st_io(float* p, u64 i, T v, bool bf) {
        if (!bf) *reinterpret_cast<float4*>(p + i) = v;
        else *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + i) =
            make_uint2(ddec_pack_bf16(v.x, v.y), ddec_pack_bf16(v.z, v.w));
    }
    static TESSERA_FN T ld_st(const float* p, u64 pol) { return ddec_ld_st4(p, pol); }
    static TESSERA_FN void st_st(float* p, T v, u64 pol) { ddec_st_st4(p, v, pol); }
    static TESSERA_FN void scale_only(T& s, float f) {
        s.x *= f; s.y *= f; s.z *= f; s.w *= f;
    }
    static TESSERA_FN void acc_only(const T& s, float k, T& a) {
        a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y);
        a.z = fmaf(s.z, k, a.z); a.w = fmaf(s.w, k, a.w);
    }
    static TESSERA_FN void scale_acc(T& s, float f, float k, T& a) {
        s.x *= f; s.y *= f; s.z *= f; s.w *= f;
        a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y);
        a.z = fmaf(s.z, k, a.z); a.w = fmaf(s.w, k, a.w);
    }
    static TESSERA_FN void upd_acc(T& s, float k, float q, T c, T& o) {
        s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y);
        s.z = fmaf(k, c.z, s.z); s.w = fmaf(k, c.w, s.w);
        o.x = fmaf(s.x, q, o.x); o.y = fmaf(s.y, q, o.y);
        o.z = fmaf(s.z, q, o.z); o.w = fmaf(s.w, q, o.w);
    }
    static TESSERA_FN void upd_only(T& s, float k, T c) {
        s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y);
        s.z = fmaf(k, c.z, s.z); s.w = fmaf(k, c.w, s.w);
    }
    static TESSERA_FN T sub_sc(T v, T a, float b) {
        return make_float4((v.x - a.x) * b, (v.y - a.y) * b, (v.z - a.z) * b, (v.w - a.w) * b);
    }
    static TESSERA_FN void wred(T& v) {
        v.x = ddec_wred(v.x); v.y = ddec_wred(v.y); v.z = ddec_wred(v.z); v.w = ddec_wred(v.w);
    }
    static TESSERA_FN T sum_w(const T r[WARPS][8], u32 j) {
        T s = zero();
#pragma unroll
        for (u32 g = 0u; g < WARPS; g++) {
            T t = r[g][j]; s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
        }
        return s;
    }
};

// Warp-level unique slot compaction for active rows <= 32.
TESSERA_FN bool ddec_find_slot(
    const u32* slots, const u32* positions, u32 rows, u32 seqs, u32 slot_rank,
    u32 lane, u32& out_slot, u32& out_row_mask, u32& out_pos_lane) {
    u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
    out_pos_lane = (lane < rows) ? positions[lane] : 0u;
    u32 same = __match_any_sync(0xFFFFFFFFu, sl);
    bool is_first = (lane < rows) && (sl < seqs) && (u32(__ffs(same) - 1) == lane);
    u32 uniq_mask = __ballot_sync(0xFFFFFFFFu, is_first);
    if (slot_rank >= u32(__popc(uniq_mask))) return false;
    u32 m = uniq_mask;
    for (u32 k = 0u; k < slot_rank; k++) m &= (m - 1u);
    u32 first_lane = u32(__ffs(m) - 1);
    out_slot = __shfl_sync(0xFFFFFFFFu, sl, first_lane);
    out_row_mask = __shfl_sync(0xFFFFFFFFu, same, first_lane);
    return true;
}

// Finds one unique valid slot for rows > 32.
TESSERA_FN bool ddec_slot_wide(
    const u32* slots, u32 rows, u32 seqs, u32 slot_rank, u32 lane, u32& out_slot) {
    if (seqs <= rows) {
        if (slot_rank >= seqs) return false;
        out_slot = slot_rank;
        return true;
    }
    u32 seen = 0u;
    for (u32 base = 0u; base < rows; base += 32u) {
        u32 r = base + lane;
        u32 sl = (r < rows) ? slots[r] : 0xFFFFFFFFu;
        bool dup = (sl >= seqs);
        for (u32 p = 0u; p < base; p += 32u) {
            u32 psl = slots[p + lane];
            for (u32 k = 0u; k < 32u; k++) {
                if (__shfl_sync(0xFFFFFFFFu, psl, k) == sl) dup = true;
            }
        }
        u32 same = __match_any_sync(0xFFFFFFFFu, sl);
        bool is_first = !dup && (u32(__ffs(same) - 1) == lane);
        u32 um = __ballot_sync(0xFFFFFFFFu, is_first);
        u32 cnt = u32(__popc(um));
        if (slot_rank < seen + cnt) {
            u32 m = um;
            for (u32 k = 0u; k < slot_rank - seen; k++) m &= (m - 1u);
            out_slot = __shfl_sync(0xFFFFFFFFu, sl, u32(__ffs(m) - 1));
            return true;
        }
        seen += cnt;
    }
    return false;
}

template <bool WIDE, bool COMMIT = false, bool VEC_DECAY = false> struct alignas(16) DdecSmem {
    using V = DdecVec<WIDE>;
    typename V::T red_a[V::WARPS][8], red_o[V::WARPS][8];
    float k[128], q[128], g[128];
};
template <bool WIDE> struct alignas(16) DdecSmem<WIDE, false, false> {
    using V = DdecVec<WIDE>;
    typename V::T red_a[V::WARPS][8], red_o[V::WARPS][8];
    float k[128], q[128];
};
template <bool WIDE> struct alignas(16) DdecSmem<WIDE, true, false> {
    typename DdecVec<WIDE>::T red_a[DdecVec<WIDE>::WARPS][8];
    float k[128];
};
template <bool WIDE> struct alignas(16) DdecSmem<WIDE, true, true> {
    typename DdecVec<WIDE>::T red_a[DdecVec<WIDE>::WARPS][8];
    float k[128], g[128];
};
static_assert(sizeof(DdecSmem<false>) == 1280u &&
                  sizeof(DdecSmem<true>) == 1024u + 256u * DDEC_V4_WARPS &&
                  sizeof(DdecSmem<false, true>) == 640u &&
                  sizeof(DdecSmem<true, true>) == 512u + 128u * DDEC_V4_WARPS &&
                  sizeof(DdecSmem<false, false, true>) == 1792u &&
                  sizeof(DdecSmem<true, false, true>) == 1536u + 256u * DDEC_V4_WARPS &&
                  sizeof(DdecSmem<false, true, true>) == 1152u &&
                  sizeof(DdecSmem<true, true, true>) == 1024u + 128u * DDEC_V4_WARPS,
              "DdecSmem");

template <bool HAS_BF16>
TESSERA_FN bool ddec_bf(u32 store_flags, u32 bit) {
#if DDEC_ALL_BF16
    (void)store_flags; (void)bit;
    return HAS_BF16;
#else
    return HAS_BF16 && ((store_flags & (1u << bit)) != 0u);
#endif
}

template <bool WIDE, bool HAS_BF16, bool COMMIT = false, bool VEC_DECAY = false>
TESSERA_FN void ddec_run(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    TESSERA_PDL();
    using V = DdecVec<WIDE>;
    using T = typename V::T;
    constexpr u32 DK = 128u, I_PER = V::I_PER;
    if (rows == 0u) return;

    u32 j_tiles = width >> V::TILE_SH;
    if (j_tiles == 0u) return;
    u32 tmp = blockIdx.x, j_tile = tmp % j_tiles;
    tmp /= j_tiles;
    u32 h = tmp % heads, slot_rank = tmp / heads;
    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 s = 0u, m = 0u, pos_lane = 0u, base = 0u;
    if (rows <= 32u) {
        if (!ddec_find_slot(slots, positions, rows, seqs, slot_rank, lane, s, m, pos_lane))
            return;
    } else {
        if (!ddec_slot_wide(slots, rows, seqs, slot_rank, lane, s))
            return;
        for (; base < rows; base += 32u) {
            u32 r_lane = base + lane;
            m = __ballot_sync(0xFFFFFFFFu, r_lane < rows && slots[r_lane] == s);
            if (m != 0u) {
                pos_lane = (r_lane < rows) ? positions[r_lane] : 0u;
                break;
            }
        }
        if (m == 0u) return;
    }

    __shared__ DdecSmem<WIDE, COMMIT, VEC_DECAY> sm;
    if constexpr (COMMIT) { (void)q; (void)out; (void)scale; }

    u32 j_sub = lane & 7u, i_sub = lane >> 3u, i_part = (sg << 2u) | i_sub;
    u32 i_base = i_part * I_PER, j_col = (j_tile << V::TILE_SH) + (j_sub << V::ELEM_SH);
    u32 kh = h / (heads / kv_heads);

    u32 pos0 = __shfl_sync(0xFFFFFFFFu, pos_lane, u32(__ffs(m) - 1));
    u64 pol = 0ull;
#if DDEC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    T st[I_PER];
    if (pos0 == 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = V::zero();
    } else {
        u64 sh = u64(s) * u64(heads) + u64(h);
        u64 tile_off = (sh * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = V::ld_st(state + tile_off + u64(u) * width, pol);
    }

    bool seen = false;
    u32 prev = 0u;
    for (;;) {
        while (m != 0u) {
            u32 off_r = u32(__ffs(m) - 1);
            m &= (m - 1u);
            u32 r = base + off_r;
            u32 pos = __shfl_sync(0xFFFFFFFFu, pos_lane, off_r);
            if (seen && pos == 0u && prev != 0u) {
#pragma unroll
                for (u32 u = 0u; u < I_PER; u++) st[u] = V::zero();
            }
            if (!seen || pos != prev) {
                if constexpr (COMMIT) if (seen) __syncthreads();
                u64 qk_row = (u64(r) * u64(kv_heads) + u64(kh)) * u64(DK);
                u64 idx = u64(r) * u64(heads) + u64(h);
                if constexpr (V::WARPS == 8u) {
                    if (tid < DK) {
                        sm.k[tid] = ddec_ld1(k, qk_row + u64(tid), ddec_bf<HAS_BF16>(store_flags, 9u));
                        if constexpr (VEC_DECAY)
                            sm.g[tid] = ddec_exp(ddec_ld1(decay, idx * u64(DK) + u64(tid), ddec_bf<HAS_BF16>(store_flags, 11u)));
                    } else if constexpr (!COMMIT) {
                        sm.q[tid - DK] =
                            ddec_ld1(q, qk_row + u64(tid - DK), ddec_bf<HAS_BF16>(store_flags, 8u)) * scale;
                    }
                } else if constexpr (V::WARPS == 4u) {
                    sm.k[tid] = ddec_ld1(k, qk_row + u64(tid), ddec_bf<HAS_BF16>(store_flags, 9u));
                    if constexpr (!COMMIT)
                        sm.q[tid] = ddec_ld1(q, qk_row + u64(tid), ddec_bf<HAS_BF16>(store_flags, 8u)) * scale;
                    if constexpr (VEC_DECAY)
                        sm.g[tid] = ddec_exp(ddec_ld1(decay, idx * u64(DK) + u64(tid), ddec_bf<HAS_BF16>(store_flags, 11u)));
                } else {
                    u64 qk_base = qk_row + u64(tid << 1u);
                    *reinterpret_cast<float2*>(&sm.k[tid << 1u]) =
                        ddec_ld2(k, qk_base, ddec_bf<HAS_BF16>(store_flags, 9u));
                    if constexpr (!COMMIT) {
                        float2 q2 = ddec_ld2(q, qk_base, ddec_bf<HAS_BF16>(store_flags, 8u));
                        *reinterpret_cast<float2*>(&sm.q[tid << 1u]) = make_float2(q2.x * scale, q2.y * scale);
                    }
                    if constexpr (VEC_DECAY) {
                        float2 d2 = ddec_ld2(decay, idx * u64(DK) + u64(tid << 1u), ddec_bf<HAS_BF16>(store_flags, 11u));
                        *reinterpret_cast<float2*>(&sm.g[tid << 1u]) = make_float2(ddec_exp(d2.x), ddec_exp(d2.y));
                    }
                }
                __syncthreads();
                float fade = 0.0f;
                if constexpr (!VEC_DECAY) fade = ddec_exp(ddec_ld1(decay, idx, ddec_bf<HAS_BF16>(store_flags, 11u)));
                float beta = ddec_ld1(rate, idx, ddec_bf<HAS_BF16>(store_flags, 12u));
                T acc = V::zero();
#if DDEC_LDS4
#pragma unroll
                for (u32 u = 0u; u < I_PER; u += 4u) {
                    float4 kv = *reinterpret_cast<const float4*>(&sm.k[i_base + u]);
                    float4 gv = make_float4(fade, fade, fade, fade);
                    if constexpr (VEC_DECAY) gv = *reinterpret_cast<const float4*>(&sm.g[i_base + u]);
                    V::scale_only(st[u], gv.x);
                    V::scale_only(st[u + 1u], gv.y);
                    V::scale_only(st[u + 2u], gv.z);
                    V::scale_only(st[u + 3u], gv.w);
                    V::acc_only(st[u], kv.x, acc);
                    V::acc_only(st[u + 1u], kv.y, acc);
                    V::acc_only(st[u + 2u], kv.z, acc);
                    V::acc_only(st[u + 3u], kv.w, acc);
                }
#else
#pragma unroll
                for (u32 u = 0u; u < I_PER; u++) {
                    float g_u = fade;
                    if constexpr (VEC_DECAY) g_u = sm.g[i_base + u];
                    V::scale_acc(st[u], g_u, sm.k[i_base + u], acc);
                }
#endif
                V::wred(acc);
                if (i_sub == 0u) sm.red_a[sg][j_sub] = acc;
                __syncthreads();
                u64 vo = idx * u64(width) + u64(j_col);
                T c = V::sub_sc(V::ld_io(v, vo, ddec_bf<HAS_BF16>(store_flags, 10u)), V::sum_w(sm.red_a, j_sub), beta);
                // Reload sm.k after barrier to free registers.
                u32 ib2 = i_base;
                asm("" : "+r"(ib2));
                if constexpr (COMMIT) {
#if DDEC_LDS4
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u += 4u) {
                        float4 kv = *reinterpret_cast<const float4*>(&sm.k[ib2 + u]);
                        V::upd_only(st[u], kv.x, c);
                        V::upd_only(st[u + 1u], kv.y, c);
                        V::upd_only(st[u + 2u], kv.z, c);
                        V::upd_only(st[u + 3u], kv.w, c);
                    }
#else
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) V::upd_only(st[u], sm.k[ib2 + u], c);
#endif
                } else {
                    T o = V::zero();
#if DDEC_LDS4
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u += 4u) {
                        float4 kv = *reinterpret_cast<const float4*>(&sm.k[ib2 + u]);
                        float4 qv = *reinterpret_cast<const float4*>(&sm.q[i_base + u]);
                        V::upd_only(st[u], kv.x, c);
                        V::upd_only(st[u + 1u], kv.y, c);
                        V::upd_only(st[u + 2u], kv.z, c);
                        V::upd_only(st[u + 3u], kv.w, c);
                        V::acc_only(st[u], qv.x, o);
                        V::acc_only(st[u + 1u], qv.y, o);
                        V::acc_only(st[u + 2u], qv.z, o);
                        V::acc_only(st[u + 3u], qv.w, o);
                    }
#else
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) V::upd_acc(st[u], sm.k[ib2 + u], sm.q[i_base + u], c, o);
#endif
                    V::wred(o);
                    if (i_sub == 0u) sm.red_o[sg][j_sub] = o;
                    __syncthreads();
                }
                prev = pos; seen = true;
            }
            if constexpr (!COMMIT) {
                if (i_part == 0u) {
                    u64 vo = (u64(r) * u64(heads) + u64(h)) * u64(width) + u64(j_col);
                    V::st_io(out, vo, V::sum_w(sm.red_o, j_sub), ddec_bf<HAS_BF16>(store_flags, 13u));
                }
            }
        }
        base += 32u;
        if (base >= rows) break;
        u32 r_lane = base + lane;
        m = __ballot_sync(0xFFFFFFFFu, r_lane < rows && slots[r_lane] == s);
        if (m != 0u) pos_lane = (r_lane < rows) ? positions[r_lane] : 0u;
    }

    if (COMMIT || (store_flags & 1u) != 0u) {
        u64 sh = u64(s) * u64(heads) + u64(h);
        u64 tile_off = (sh * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) V::st_st(keep + tile_off + u64(u) * width, st[u], pol);
    }
}

}  // namespace

#define DDEC_ENTRY(NAME, THREADS, GROUPS, WIDE, HAS_BF16, COMMIT, VD)                           \
extern "C" __global__ __launch_bounds__(THREADS, GROUPS) void NAME(                             \
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,      \
    const float* __restrict__ decay, const float* __restrict__ rate,                            \
    const u32* __restrict__ slots, const u32* __restrict__ positions,                           \
    const float* state, float* __restrict__ out, float* keep,                                   \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {     \
    ddec_run<WIDE, HAS_BF16, COMMIT, VD>(                                                       \
        q, k, v, decay, rate, slots, positions, state, out, keep,                               \
        scale, seqs, heads, kv_heads, width, rows, store_flags);                                \
}

#define DDEC_PAIR(B, T, G, W, C, VD) \
    DDEC_ENTRY(B, T, G, W, false, C, VD) DDEC_ENTRY(B##_bf16, T, G, W, true, C, VD)
DDEC_PAIR(cuda_delta_dec128_fast, DDEC_THREADS, DDEC_GROUPS, false, false, false)
DDEC_PAIR(cuda_delta_dec128_v4, DDEC_V4_THREADS, DDEC_V4_GROUPS, true, false, false)
DDEC_PAIR(cuda_delta_dec128_fast_commit, DDEC_THREADS, DDEC_GROUPS, false, true, false)
DDEC_PAIR(cuda_delta_dec128_v4_commit, DDEC_V4_THREADS, DDEC_V4_GROUPS, true, true, false)
DDEC_PAIR(cuda_delta_dec128_fast_vd, DDEC_THREADS, DDEC_GROUPS, false, false, true)
DDEC_PAIR(cuda_delta_dec128_v4_vd, DDEC_V4_THREADS, DDEC_V4_GROUPS, true, false, true)
DDEC_PAIR(cuda_delta_dec128_fast_vd_commit, DDEC_THREADS, DDEC_GROUPS, false, true, true)
DDEC_PAIR(cuda_delta_dec128_v4_vd_commit, DDEC_V4_THREADS, DDEC_V4_GROUPS, true, true, true)

#endif  // defined(TESSERA_CUDA)
