// Native CUDA Gated DeltaNet and Mamba-2 SSM kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN u32 cdl_warp_min(u32 v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
template <u32 J_WARP = 4u>
TESSERA_FN float cdl_sum(float x) {
    if constexpr (J_WARP <= 2u) x += __shfl_xor_sync(0xFFFFFFFFu, x, 2);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4); x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
template <u32 N> struct alignas(4 * N) CdlVec { float v[N]; };
template <u32 DK, u32 CHUNK> struct alignas(16) CdlSmem {
    u32 first_sg[4], r[CHUNK], pos[CHUNK];
    float fade[CHUNK], rate[CHUNK], k[CHUNK][DK], q[CHUNK][DK];
    u32 cnt, next;
};
static_assert(sizeof(CdlSmem<128u, 16u>) == 16672u, "dec128 smem");
static_assert(sizeof(CdlSmem<128u, 8u>) == 8352u, "chunk128 smem");
static_assert(sizeof(CdlSmem<64u, 8u>) == 4256u, "chunk64 smem");

TESSERA_FN float cdl_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}
TESSERA_FN float4 cdl_ld4(const float* p, u64 off, bool bf) {
    if (!bf) return *reinterpret_cast<const float4*>(p + off);
    uint2 r = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
}
template <u32 N>
TESSERA_FN CdlVec<N> cdl_ldv(const float* p, u64 off, bool bf) {
    if constexpr (N == 1u) {
        CdlVec<1u> out;
        out.v[0] = cdl_ld1(p, off, bf);
        return out;
    } else {
        if (!bf) return *reinterpret_cast<const CdlVec<N>*>(p + off);
        CdlVec<N> out;
        if constexpr (N == 4u) {
            float4 f = cdl_ld4(p, off, true);
            out.v[0] = f.x; out.v[1] = f.y; out.v[2] = f.z; out.v[3] = f.w;
        } else {
            u32 r = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + off);
            out.v[0] = __uint_as_float(r << 16u); out.v[1] = __uint_as_float(r & 0xFFFF0000u);
        }
        return out;
    }
}
template <u32 N>
TESSERA_FN void cdl_stv(float* p, u64 off, CdlVec<N> val, bool bf) {
    if constexpr (N == 1u) {
        if (!bf) p[off] = val.v[0];
        else reinterpret_cast<u16*>(p)[off] = prim::to_bf16(val.v[0]);
        return;
    } else {
        if (!bf) { *reinterpret_cast<CdlVec<N>*>(p + off) = val; return; }
        if constexpr (N == 4u) {
            *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off) =
                make_uint2(prim::to_bf16x2(val.v[0], val.v[1]), prim::to_bf16x2(val.v[2], val.v[3]));
        } else {
            *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + off) =
                prim::to_bf16x2(val.v[0], val.v[1]);
        }
    }
}

// One F32 delta or SSM step over I_PER rows.
template <u32 I_PER, u32 N, bool ERASE, bool HAS_BF16 = false, u32 J_WARP = 4u>
TESSERA_FN CdlVec<N> cdl_step(
    CdlVec<N> st[I_PER], const float* kr, const float* qr, u64 kq_off,
    bool bf_k, bool bf_q, CdlVec<N> vin, float fade, float beta, float scale) {
    if constexpr (I_PER == 8u && N == 1u && ERASE && !HAS_BF16) {
        (void)bf_k; (void)bf_q;
        float4 k0 = cdl_ld4(kr, kq_off, false), k1 = cdl_ld4(kr, kq_off + 4u, false);
#pragma unroll
        for (u32 g = 0u; g < 8u; g++) st[g].v[0] *= fade;
        float a0 = fmaf(st[0].v[0], k0.x, fmaf(st[1].v[0], k0.y,
                       fmaf(st[4].v[0], k1.x, st[5].v[0] * k1.y)));
        float a1 = fmaf(st[2].v[0], k0.z, fmaf(st[3].v[0], k0.w,
                       fmaf(st[6].v[0], k1.z, st[7].v[0] * k1.w)));
        float chg = (vin.v[0] - cdl_sum<J_WARP>(a0 + a1)) * beta;
        float4 q0 = cdl_ld4(qr, kq_off, false), q1 = cdl_ld4(qr, kq_off + 4u, false);
        st[0].v[0] = fmaf(k0.x, chg, st[0].v[0]); st[1].v[0] = fmaf(k0.y, chg, st[1].v[0]);
        st[2].v[0] = fmaf(k0.z, chg, st[2].v[0]); st[3].v[0] = fmaf(k0.w, chg, st[3].v[0]);
        st[4].v[0] = fmaf(k1.x, chg, st[4].v[0]); st[5].v[0] = fmaf(k1.y, chg, st[5].v[0]);
        st[6].v[0] = fmaf(k1.z, chg, st[6].v[0]); st[7].v[0] = fmaf(k1.w, chg, st[7].v[0]);
        float o0 = fmaf(st[0].v[0], q0.x, fmaf(st[1].v[0], q0.y,
                       fmaf(st[4].v[0], q1.x, st[5].v[0] * q1.y)));
        float o1 = fmaf(st[2].v[0], q0.z, fmaf(st[3].v[0], q0.w,
                       fmaf(st[6].v[0], q1.z, st[7].v[0] * q1.w)));
        CdlVec<1u> out;
        out.v[0] = cdl_sum<J_WARP>(o0 + o1) * scale;
        return out;
    } else {
        CdlVec<N> chg;
        if constexpr (ERASE) {
            CdlVec<N> a0 = {}, a1 = {};
#pragma unroll
            for (u32 g = 0u; g < I_PER; g += 4u) {
                float4 k4 = cdl_ld4(kr, kq_off + g, HAS_BF16 && bf_k);
#pragma unroll
                for (u32 n = 0u; n < N; n++) {
                    st[g].v[n] *= fade; st[g + 1u].v[n] *= fade;
                    st[g + 2u].v[n] *= fade; st[g + 3u].v[n] *= fade;
                    a0.v[n] = fmaf(st[g].v[n], k4.x, fmaf(st[g + 1u].v[n], k4.y, a0.v[n]));
                    a1.v[n] = fmaf(st[g + 2u].v[n], k4.z, fmaf(st[g + 3u].v[n], k4.w, a1.v[n]));
                }
            }
#pragma unroll
            for (u32 n = 0u; n < N; n++) chg.v[n] = (vin.v[n] - cdl_sum<J_WARP>(a0.v[n] + a1.v[n])) * beta;
        } else {
#pragma unroll
            for (u32 n = 0u; n < N; n++) chg.v[n] = vin.v[n] * beta;
        }
        CdlVec<N> o0 = {}, o1 = {};
#pragma unroll
        for (u32 g = 0u; g < I_PER; g += 4u) {
            float4 k4 = cdl_ld4(kr, kq_off + g, HAS_BF16 && bf_k);
            float4 q4 = cdl_ld4(qr, kq_off + g, HAS_BF16 && bf_q);
#pragma unroll
            for (u32 n = 0u; n < N; n++) {
                st[g].v[n] = fmaf(k4.x, chg.v[n], ERASE ? st[g].v[n] : st[g].v[n] * fade);
                st[g + 1u].v[n] = fmaf(k4.y, chg.v[n], ERASE ? st[g + 1u].v[n] : st[g + 1u].v[n] * fade);
                st[g + 2u].v[n] = fmaf(k4.z, chg.v[n], ERASE ? st[g + 2u].v[n] : st[g + 2u].v[n] * fade);
                st[g + 3u].v[n] = fmaf(k4.w, chg.v[n], ERASE ? st[g + 3u].v[n] : st[g + 3u].v[n] * fade);
                o0.v[n] = fmaf(st[g].v[n], q4.x, fmaf(st[g + 1u].v[n], q4.y, o0.v[n]));
                o1.v[n] = fmaf(st[g + 2u].v[n], q4.z, fmaf(st[g + 3u].v[n], q4.w, o1.v[n]));
            }
        }
#pragma unroll
        for (u32 n = 0u; n < N; n++)
            o0.v[n] = ERASE ? cdl_sum<J_WARP>(o0.v[n] + o1.v[n]) * scale : cdl_sum<J_WARP>(o0.v[n] + o1.v[n]);
        return o0;
    }
}

template <u32 I_PER, typename V> TESSERA_FN void cdl_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}
template <u32 I_PER, typename V> TESSERA_FN void cdl_load(V st[I_PER], const float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(width));
}
template <u32 I_PER, typename V> TESSERA_FN void cdl_store(const V st[I_PER], float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) *reinterpret_cast<V*>(base + u64(u) * u64(width)) = st[u];
}

// Loads chunk decay, rate, key, and query vectors into shared.
template <u32 DK, u32 CHUNK, bool HAS_BF16 = false>
TESSERA_FN void cdl_stage(
    CdlSmem<DK, CHUNK>& sm, const float* q, const float* k, const float* decay, const float* rate,
    u32 cnt, u32 heads, u32 kv_heads, u32 h, u32 kh, u32 tid, u32 io) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    if (tid < cnt) {
        u64 idx = u64(sm.r[tid]) * u64(heads) + u64(h);
        sm.fade[tid] = expf(cdl_ld1(decay, idx, HAS_BF16 && ((io & 8u) != 0u)));
        sm.rate[tid] = cdl_ld1(rate, idx, HAS_BF16 && ((io & 16u) != 0u));
    }
    constexpr u32 DK4 = DK / 4u;
    if (lane < DK4) {
        u32 col = lane << 2u;
        bool bf_k = HAS_BF16 && ((io & 2u) != 0u), bf_q = HAS_BF16 && ((io & 1u) != 0u);
        for (u32 c = warp; c < cnt; c += 4u) {
            u64 base = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(col);
            *reinterpret_cast<float4*>(&sm.k[c][col]) = cdl_ld4(k, base, bf_k);
            *reinterpret_cast<float4*>(&sm.q[c][col]) = cdl_ld4(q, base, bf_q);
        }
    }
}

// Unified F32/BF16 coalesced decode and multi-chunk recurrence body.
template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS, bool ONE, bool ERASE, bool HAS_BF16 = false, u32 J_WARP = 4u>
TESSERA_FN void cdl_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PARTS = 32u / J_WARP, I_PER = DK / I_PARTS, TILE_W = VEC * J_WARP * 4u;
    u32 commit = store & 1u, io = HAS_BF16 ? (store >> 1u) : 0u;
    bool bf_v = HAS_BF16 && ((io & 4u) != 0u), bf_o = HAS_BF16 && ((io & 32u) != 0u);
    __shared__ CdlSmem<DK, CHUNK> sm;

    u32 j_tiles = (width + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles, sh = blockIdx.x / j_tiles;
    u32 s = sh / heads, h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u, cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        u32 hit = rows;
        for (u32 r = tid; r < rows; r += CDL_THREADS) { if (slots[r] == s) { hit = r; break; } }
        u32 wmin = cdl_warp_min(hit);
        if (lane == 0u) sm.first_sg[sg] = wmin;
        __syncthreads();
        cursor = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
        if (cursor >= rows) return;
    }

    u32 kh = h / (heads / kv_heads), j_sub = lane & (J_WARP - 1u), i_part = lane / J_WARP;
    u32 i_base = i_part * I_PER, j_col = j_tile * TILE_W + sg * (VEC * J_WARP) + j_sub * VEC;
    bool active = (j_col < width);
    u64 tile_off = (u64(sh) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);

    using V = CdlVec<VEC>;
    V st[I_PER], last = {};
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    if constexpr (ONE) {
        if (slots[0] != s || !active) return;
        if (positions[0] == 0u) cdl_zero<I_PER>(st);
        else cdl_load<I_PER>(st, state + tile_off, width);
        u64 vo = u64(h) * u64(width) + u64(j_col), kq = u64(kh) * u64(DK) + u64(i_base);
        V vin = cdl_ldv<VEC>(v, vo, bf_v);
        float fade = expf(cdl_ld1(decay, u64(h), HAS_BF16 && ((io & 8u) != 0u)));
        float beta = cdl_ld1(rate, u64(h), HAS_BF16 && ((io & 16u) != 0u));
        last = cdl_step<I_PER, VEC, ERASE, HAS_BF16, J_WARP>(
            st, k, q, kq, (io & 2u) != 0u, (io & 1u) != 0u, vin, fade, beta, scale);
        if (i_part == 0u) cdl_stv<VEC>(out, vo, last, bf_o);
        if (commit) cdl_store<I_PER>(st, keep + tile_off, width);
        return;
    }

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < CHUNK) {
                if (slots[r] == s) { sm.r[cnt] = r; sm.pos[cnt] = positions[r]; cnt++; }
                r++;
            }
            sm.cnt = cnt; sm.next = SINGLE_PASS ? rows : r;
        }
        __syncthreads();
        u32 cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        cdl_stage<DK, CHUNK, HAS_BF16>(sm, q, k, decay, rate, cnt, heads, kv_heads, h, kh, tid, io);
        if (!loaded) {
            loaded = true;
            if (active) {
                if (sm.pos[0] == 0u) cdl_zero<I_PER>(st);
                else cdl_load<I_PER>(st, state + tile_off, width);
            }
        }
        __syncthreads();

        if (active) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 pos = sm.pos[c];
                if (pos == 0u && prev != 0xFFFFFFFFu && prev != 0u) cdl_zero<I_PER>(st);
                u64 vo = u64(sm.r[c] * heads + h) * u64(width) + u64(j_col);
                if (pos != prev) {
                    V vin = cdl_ldv<VEC>(v, vo, bf_v);
                    last = cdl_step<I_PER, VEC, ERASE, false, J_WARP>(
                        st, &sm.k[c][i_base], &sm.q[c][i_base], 0ull, false, false,
                        vin, sm.fade[c], sm.rate[c], scale);
                    prev = pos;
                }
                if (i_part == 0u) cdl_stv<VEC>(out, vo, last, bf_o);
            }
        }
        if constexpr (!SINGLE_PASS) { if (cursor < rows) __syncthreads(); }
    }
    if (commit && loaded && active) cdl_store<I_PER>(st, keep + tile_off, width);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 dwy_pack_bf16(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
TESSERA_FN void dwy_ldm4_addr(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TESSERA_FN u32 dwy_smem_addr(const void* ptr) { return static_cast<u32>(__cvta_generic_to_shared(ptr)); }
TESSERA_FN void dwy_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
TESSERA_FN u32 dwy_swiz_u32(u32 row, u32 col) { return (((col >> 2u) ^ (row & 7u)) << 2u) | (col & 3u); }
TESSERA_FN u32 dwy_swiz_c8(u32 row, u32 c8) { return (c8 ^ (row & 7u)) << 2u; }

template <u32 A_STRIDE, u32 B_STRIDE, u32 K_STEPS>
TESSERA_FN void dwy_gemm_16x32(float acc[4][4], u32 am, u32 bm, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u, ar = mb + (lane & 15u), lah = lane >> 4u;
    u32 br0 = nb + (((lane >> 4u) << 3u) | (lane & 7u)), br1 = br0 + 16u, lbh = (lane >> 3u) & 1u;
    u32 am_r = am + ((ar * A_STRIDE) << 2u);
    u32 bm_r0 = bm + ((br0 * B_STRIDE) << 2u), bm_r1 = bm + ((br1 * B_STRIDE) << 2u);
#pragma unroll 1
    for (u32 ks = 0u; ks < K_STEPS; ks++) {
        u32 a[4], b[4];
        dwy_ldm4_addr(a, am_r + (dwy_swiz_c8(ar, (ks << 1u) | lah) << 2u));
        dwy_ldm4_addr(b, bm_r0 + (dwy_swiz_c8(br0, (ks << 1u) | lbh) << 2u));
        u32 bp0[2] = {b[0], b[1]}, bp1[2] = {b[2], b[3]};
        dwy_mma(acc[0], a, bp0); dwy_mma(acc[1], a, bp1);
        dwy_ldm4_addr(b, bm_r1 + (dwy_swiz_c8(br1, (ks << 1u) | lbh) << 2u));
        u32 bp2[2] = {b[0], b[1]}, bp3[2] = {b[2], b[3]};
        dwy_mma(acc[2], a, bp2); dwy_mma(acc[3], a, bp3);
    }
}

template <u32 A_STRIDE, u32 B_STRIDE, u32 K_STEPS>
TESSERA_FN void dwy_gemm_16x16(float acc[2][4], u32 am, u32 bm, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u, ar = mb + (lane & 15u), lah = lane >> 4u;
    u32 br0 = nb + (((lane >> 4u) << 3u) | (lane & 7u)), lbh = (lane >> 3u) & 1u;
    u32 am_r = am + ((ar * A_STRIDE) << 2u), bm_r0 = bm + ((br0 * B_STRIDE) << 2u);
#pragma unroll 1
    for (u32 ks = 0u; ks < K_STEPS; ks++) {
        u32 a[4], b[4];
        dwy_ldm4_addr(a, am_r + (dwy_swiz_c8(ar, (ks << 1u) | lah) << 2u));
        dwy_ldm4_addr(b, bm_r0 + (dwy_swiz_c8(br0, (ks << 1u) | lbh) << 2u));
        u32 bp0[2] = {b[0], b[1]}, bp1[2] = {b[2], b[3]};
        dwy_mma(acc[0], a, bp0); dwy_mma(acc[1], a, bp1);
    }
}

TESSERA_FN void dwy_zero_acc(float acc[4][4]) {
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
}

TESSERA_FN void dwy_scale_acc(float acc[4][4], float s0, float s1) {
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        acc[ni][0] *= s0; acc[ni][1] *= s0; acc[ni][2] *= s1; acc[ni][3] *= s1;
    }
}

TESSERA_FN u32 dwy_pack_lo(float a, float b) {
    u32 hi = dwy_pack_bf16(a, b);
    return dwy_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u)));
}

template <bool LO>
TESSERA_FN void dwy_store_s0(
    u32* dst, float s_reg[2][4][4], u32 wm, u32 wn, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d_base = (wm << 5u) + (mi << 4u);
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            float v0 = s_reg[mi][ni][0], v1 = s_reg[mi][ni][1];
            float v2 = s_reg[mi][ni][2], v3 = s_reg[mi][ni][3];
            float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4), p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 4), p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
            if ((g & 1u) == 0u) {
                u32 cu0 = (d_base + g) >> 1u, cu1 = cu0 + 4u;
                u32 r0 = (wn << 5u) + (ni << 3u) + (t << 1u), r1 = r0 + 1u;
                dst[r0 * 64u + dwy_swiz_u32(r0, cu0)] = LO ? dwy_pack_lo(v0, p0) : dwy_pack_bf16(v0, p0);
                dst[r1 * 64u + dwy_swiz_u32(r1, cu0)] = LO ? dwy_pack_lo(v1, p1) : dwy_pack_bf16(v1, p1);
                dst[r0 * 64u + dwy_swiz_u32(r0, cu1)] = LO ? dwy_pack_lo(v2, p2) : dwy_pack_bf16(v2, p2);
                dst[r1 * 64u + dwy_swiz_u32(r1, cu1)] = LO ? dwy_pack_lo(v3, p3) : dwy_pack_bf16(v3, p3);
            }
        }
    }
}

TESSERA_FN void dwy_st_trans_hilo(
    u32* dst_hi, u32* dst_lo, u32 stride, u32 rbase, u32 cbase, u32 g,
    float v0, float v1, float v2, float v3) {
    float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4), p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
    float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 4), p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
    if ((g & 1u) == 0u) {
        u32 cu0 = (cbase + g) >> 1u, cu1 = cu0 + 4u, r0 = rbase, r1 = rbase + 1u;
        u32 i00 = r0 * stride + dwy_swiz_u32(r0, cu0), i10 = r1 * stride + dwy_swiz_u32(r1, cu0);
        u32 i01 = r0 * stride + dwy_swiz_u32(r0, cu1), i11 = r1 * stride + dwy_swiz_u32(r1, cu1);
        dst_hi[i00] = dwy_pack_bf16(v0, p0); dst_lo[i00] = dwy_pack_lo(v0, p0);
        dst_hi[i10] = dwy_pack_bf16(v1, p1); dst_lo[i10] = dwy_pack_lo(v1, p1);
        dst_hi[i01] = dwy_pack_bf16(v2, p2); dst_lo[i01] = dwy_pack_lo(v2, p2);
        dst_hi[i11] = dwy_pack_bf16(v3, p3); dst_lo[i11] = dwy_pack_lo(v3, p3);
    }
}

TESSERA_FN void dwy_pack_k_hilo(
    const u32 (*buf_k)[64], const float* sc, u32 (*hi)[32], u32 (*lo)[32], u32 tid) {
#pragma unroll 1
    for (u32 it = 0u; it < 4u; it++) {
        u32 lin = tid + (it << 9u), dp = lin >> 5u, rp = lin & 31u;
        u32 rA = rp << 1u, rB = rA + 1u, d0 = dp << 1u;
        u32 pkA = buf_k[rA][dwy_swiz_u32(rA, dp)], pkB = buf_k[rB][dwy_swiz_u32(rB, dp)];
        float sA = sc[rA], sB = sc[rB];
        float a0 = prim::from_bf16(u16(pkA)) * sA, b0 = prim::from_bf16(u16(pkB)) * sB;
        float a1 = prim::from_bf16(u16(pkA >> 16u)) * sA, b1 = prim::from_bf16(u16(pkB >> 16u)) * sB;
        u32 sw0 = dwy_swiz_u32(d0, rp), sw1 = dwy_swiz_u32(d0 + 1u, rp);
        hi[d0][sw0] = dwy_pack_bf16(a0, b0);
        lo[d0][sw0] = dwy_pack_lo(a0, b0);
        hi[d0 + 1u][sw1] = dwy_pack_bf16(a1, b1);
        lo[d0 + 1u][sw1] = dwy_pack_lo(a1, b1);
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Dynamic shared layout for 64-row chunkwise WY prefill.
struct alignas(16) DwySmem {
    u32 row_idx[64], meta[8];
    float g[64], beta[64], exp_g[64], exp_last[64];
    u32 buf_k[64][64];
    union { float f[64][65]; u32 m64x128[64][64]; struct { float pred[4][128], out[4][128]; } seq; } buf_w;
    union { u32 m64x64_2[2][64][32]; float tmp32[32][33], tmp16[2][16][17]; u32 m128x64[128][32]; struct { float q[128], k[128], v[128]; } seq; } buf_u;
    union { u32 m128x64_2[2][128][32], m64x64_2[2][64][32], m128x128[128][64]; } buf_s;
    union { u32 m128x64[128][32], m64x128[64][64]; } buf_u_lo;
};
static_assert(sizeof(DwySmem) == 99872u, "DwySmem size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Exact F32 sequential fallback when WY inversion is unstable.
TESSERA_FN void dwy_seq_chunk(
    DwySmem& sm, float s_reg[2][4][4], const float* q, const float* k, const float* v,
    const float* decay, const float* rate, float* out, float scale,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base,
    u32 cnt, u32 tid, u32 wm, u32 wn, u32 g, u32 t) {
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 row = sm.row_idx[step];
        u64 rh = u64(row) * heads + h;
        float fade = expf(decay[rh]);
        float b_val = rate[rh];
        if (tid < 128u) {
            u64 kq = (u64(row) * kv_heads + kh) * 128ull + tid;
            sm.buf_u.seq.q[tid] = q[kq];
            sm.buf_u.seq.k[tid] = k[kq];
            sm.buf_u.seq.v[tid] = v[(u64(row) * heads + h) * width + v_base + tid];
        }
        __syncthreads();
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 vl = (wn << 5u) + (ni << 3u) + (t << 1u);
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (wm << 5u) + (mi << 4u) + g;
                float k0 = sm.buf_u.seq.k[d0], k1 = sm.buf_u.seq.k[d0 + 8u];
                s_reg[mi][ni][0] *= fade; s_reg[mi][ni][1] *= fade;
                s_reg[mi][ni][2] *= fade; s_reg[mi][ni][3] *= fade;
                p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0));
                p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
            }
            p0 = cdl_sum(p0); p1 = cdl_sum(p1);
            if (g == 0u) { sm.buf_w.seq.pred[wm][vl] = p0; sm.buf_w.seq.pred[wm][vl + 1u] = p1; }
        }
        __syncthreads();
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 vl = (wn << 5u) + (ni << 3u) + (t << 1u);
            float pr0 = sm.buf_w.seq.pred[0][vl] + sm.buf_w.seq.pred[1][vl]
                      + sm.buf_w.seq.pred[2][vl] + sm.buf_w.seq.pred[3][vl];
            float pr1 = sm.buf_w.seq.pred[0][vl + 1u] + sm.buf_w.seq.pred[1][vl + 1u]
                      + sm.buf_w.seq.pred[2][vl + 1u] + sm.buf_w.seq.pred[3][vl + 1u];
            float d0v = b_val * (sm.buf_u.seq.v[vl] - pr0);
            float d1v = b_val * (sm.buf_u.seq.v[vl + 1u] - pr1);
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (wm << 5u) + (mi << 4u) + g;
                float k0 = sm.buf_u.seq.k[d0], k1 = sm.buf_u.seq.k[d0 + 8u];
                float q0 = sm.buf_u.seq.q[d0], q1 = sm.buf_u.seq.q[d0 + 8u];
                s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]);
                s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
                s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]);
                s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
                o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0));
                o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1));
            }
            o0 = cdl_sum(o0); o1 = cdl_sum(o1);
            if (g == 0u) { sm.buf_w.seq.out[wm][vl] = o0; sm.buf_w.seq.out[wm][vl + 1u] = o1; }
        }
        __syncthreads();
        if (tid < 128u) {
            float ov = sm.buf_w.seq.out[0][tid] + sm.buf_w.seq.out[1][tid]
                     + sm.buf_w.seq.out[2][tid] + sm.buf_w.seq.out[3][tid];
            out[(u64(row) * heads + h) * width + v_base + tid] = ov * scale;
        }
        __syncthreads();
    }
}
#endif

}  // namespace

#define CDL_PARAMS                                                                              \
    const float* q, const float* k, const float* v, const float* decay, const float* rate,      \
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,        \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store

#define CDL_ENTRY_JW(NAME, MG, DK, CH, VL, DEC, ONE, ER, BF, JW)                                \
extern "C" __global__ __launch_bounds__(CDL_THREADS, MG) void NAME(CDL_PARAMS) {                \
    TESSERA_PDL(); cdl_run<DK, CH, VL, DEC, ONE, ER, BF, JW>(                                   \
        q, k, v, decay, rate, slots, positions, state, out, keep,                               \
        scale, seqs, heads, kv_heads, width, rows, store);                                      \
}
#define CDL_ENTRY(NAME, MG, DK, CH, VL, DEC, ONE, ER, BF)                                       \
    CDL_ENTRY_JW(NAME, MG, DK, CH, VL, DEC, ONE, ER, BF, 4u)

CDL_ENTRY(cuda_delta_one128, CDL_DEC_GROUPS, 128u, 16u, 4u, true, true, true, false)
CDL_ENTRY(cuda_delta_dec128, CDL_DEC_GROUPS, 128u, 16u, 4u, true, false, true, false)
CDL_ENTRY(cuda_delta_wide128, CDL_DEC_GROUPS, 128u, 16u, 4u, false, false, true, false)
CDL_ENTRY(cuda_delta_128, CDL_C128_GROUPS, 128u, 8u, 2u, false, false, true, false)
CDL_ENTRY_JW(cuda_delta_128_n8, CDL_C128_GROUPS, 128u, 8u, 1u, false, false, true, false, 2u)
CDL_ENTRY(cuda_delta_64, CDL_C64_GROUPS, 64u, 8u, 2u, false, false, true, false)
CDL_ENTRY(cuda_ssm_one128, CDL_DEC_GROUPS, 128u, 16u, 4u, true, true, false, false)
CDL_ENTRY(cuda_ssm_dec128, CDL_DEC_GROUPS, 128u, 16u, 4u, true, false, false, false)
CDL_ENTRY(cuda_ssm_128, CDL_C128_GROUPS, 128u, 8u, 2u, false, false, false, false)
CDL_ENTRY(cuda_ssm_64, CDL_C64_GROUPS, 64u, 8u, 2u, false, false, false, false)
CDL_ENTRY(cuda_ssm_one128_bf16, CDL_DEC_GROUPS, 128u, 16u, 4u, true, true, false, true)
CDL_ENTRY(cuda_ssm_dec128_bf16, CDL_DEC_GROUPS, 128u, 16u, 4u, true, false, false, true)
CDL_ENTRY(cuda_ssm_128_bf16, CDL_C128_GROUPS, 128u, 8u, 2u, false, false, false, true)
CDL_ENTRY(cuda_ssm_64_bf16, CDL_C64_GROUPS, 64u, 8u, 2u, false, false, false, true)

// Chunkwise WY BF16 tensor-core prefill with F32 state.
extern "C" __global__ __launch_bounds__(DWY_THREADS, DWY_GROUPS) void cuda_delta_wy128(
    CDL_PARAMS) { TESSERA_PDL();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 s, h, v_base;
    {
        u32 v_tiles = width >> 7u;
        u32 sh = blockIdx.x / v_tiles;
        s = sh / heads;
        h = sh % heads;
        v_base = (blockIdx.x % v_tiles) << 7u;
    }
    if (s >= seqs || rows == 0u) return;

    u32 kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x;
    {
        bool hit = false;
        for (u32 r = tid; r < rows; r += DWY_THREADS) {
            if (slots[r] == s) {
                hit = true;
                break;
            }
        }
        if (__syncthreads_or(hit ? 1 : 0) == 0) return;
    }

    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, wn = warp & 3u;

    extern __shared__ char sm_raw[];
    DwySmem& sm = *reinterpret_cast<DwySmem*>(sm_raw);
    if (tid == 0u) {
        sm.meta[4] = 0u; sm.meta[5] = 0xFFFFFFFFu; sm.meta[6] = 0xFFFFFFFFu; sm.meta[7] = 0u;
    }
    __syncthreads();

    float s_reg[2][4][4] = {{{0}}};

    while (sm.meta[7] < rows) {
        u32 cursor = sm.meta[7], cnt = 0u, action = 0u;
        bool fast_ok = false;
        if (cursor + 64u <= rows) {
            bool ok = true;
            if (tid < 64u) {
                u32 idx = cursor + tid, sl = slots[idx], po = positions[idx];
                u32 pprev = (tid == 0u) ? sm.meta[5] : positions[idx - 1u];
                ok = (sl == s) && (po != pprev) && !(po == 0u && (sm.meta[4] != 0u || tid > 0u));
            }
            fast_ok = (__syncthreads_and(ok ? 1 : 0) != 0);
        }
        if (fast_ok) {
            if (tid < 64u) sm.row_idx[tid] = cursor + tid;
            cnt = 64u;
            if (sm.meta[4] == 0u) action = (positions[cursor] == 0u) ? 2u : 1u;
            __syncthreads();
            if (tid == 0u) { sm.meta[4] = 1u; sm.meta[5] = positions[cursor + 63u]; sm.meta[6] = cursor + 63u; sm.meta[7] = cursor + 64u; }
        } else {
            if (tid == 0u) {
                u32 c = 0u, cur = cursor, act = 0u, l_loaded = sm.meta[4], l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
                while (cur < rows && c < 64u) {
                    if (slots[cur] != s) { cur++; continue; }
                    u32 pos = positions[cur];
                    if (l_loaded == 0u) { l_loaded = 1u; act = (pos == 0u) ? 2u : 1u; }
                    else if (pos == 0u && l_prev != 0u) { if (c > 0u) break; act = 2u; }
                    if (pos == l_prev) { if (c > 0u) break; l_dup = cur; cur++; break; }
                    sm.row_idx[c++] = cur; l_prev = pos; cur++;
                }
                sm.meta[0] = c; sm.meta[1] = cur; sm.meta[2] = act; sm.meta[3] = l_dup;
            }
            __syncthreads();
            cnt = sm.meta[0]; action = sm.meta[2]; u32 dup_r = sm.meta[3];
            if (dup_r != 0xFFFFFFFFu) {
                if (tid < 128u) {
                    u64 dst = (u64(dup_r) * heads + h) * width + v_base + tid; u32 pr = sm.meta[6];
                    out[dst] = (pr != 0xFFFFFFFFu) ? out[(u64(pr) * heads + h) * width + v_base + tid] : 0.0f;
                }
                __syncthreads(); if (tid == 0u) sm.meta[7] = sm.meta[1]; __syncthreads(); continue;
            }
            if (cnt == 0u) break;
            if (tid == 0u) { u32 pr = sm.row_idx[cnt - 1u]; sm.meta[4] = 1u; sm.meta[5] = positions[pr]; sm.meta[6] = pr; sm.meta[7] = sm.meta[1]; }
        }

        if (action == 2u) {
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) dwy_zero_acc(s_reg[mi]);
        } else if (action == 1u) {
            u64 state_base = u64(s * heads + h) * 128ull * u64(width) + u64(v_base);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (wm << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    u32 vl = (wn << 5u) + (ni << 3u) + (t << 1u);
                    float2 f0 = *reinterpret_cast<const float2*>(state + state_base + u64(d0) * width + vl);
                    float2 f1 = *reinterpret_cast<const float2*>(state + state_base + u64(d1) * width + vl);
                    s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y;
                    s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y;
                }
            }
        }
        __syncthreads();

        // Prefix scan log-decay and pack K into BF16.
        bool bad = false;
        if (tid < 64u) {
            u64 rh = (tid < cnt) ? (u64(sm.row_idx[tid]) * heads + h) : 0ull;
            float raw_g = (tid < cnt) ? decay[rh] : 0.0f;
            if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
            float vv = (tid < cnt) ? fmaxf(fminf(raw_g, 0.0f), -88.0f) : 0.0f;
            float bv = (tid < cnt) ? rate[rh] : 0.0f;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) { float up = __shfl_up_sync(0xFFFFFFFFu, vv, off); if (lane >= off) vv += up; }
            sm.g[tid] = vv; sm.beta[tid] = bv;
        }
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 9u), r = lin >> 5u, c4 = lin & 31u;
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < cnt) {
                f4 = *reinterpret_cast<const float4*>(k + (u64(sm.row_idx[r]) * kv_heads + kh) * 128ull + (c4 << 2u));
                if (!(fabsf(f4.x) <= 64.0f && fabsf(f4.y) <= 64.0f && fabsf(f4.z) <= 64.0f && fabsf(f4.w) <= 64.0f)) bad = true;
            }
            u32 sw = dwy_swiz_u32(r, c4 << 1u);
            sm.buf_k[r][sw] = dwy_pack_bf16(f4.x, f4.y); sm.buf_k[r][sw + 1u] = dwy_pack_bf16(f4.z, f4.w);
        }
        __syncthreads();
        if (tid < 64u && tid >= 32u) sm.g[tid] += sm.g[31];
        __syncthreads();
        if (tid < 64u) {
            float gv = sm.g[tid], eg = __expf(gv), el = __expf(sm.g[63] - gv);
            sm.exp_g[tid] = eg; sm.exp_last[tid] = el;
            if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f && fabsf(sm.beta[tid]) <= 16.0f)) bad = true;
        }
        __syncthreads();

        // Build strictly lower-triangular M = beta * exp(dg) * K K^T.
        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u;
        {
            float kk[2][4] = {{0}};
            dwy_gemm_16x16<64u, 64u, 8u>(
                kk, dwy_smem_addr(&sm.buf_k[0][0]), dwy_smem_addr(&sm.buf_k[0][0]),
                wm << 4u, wn << 4u);
            float gr0 = sm.g[r0], gr1 = sm.g[r1], br0 = sm.beta[r0], br1 = sm.beta[r1];
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
                if (r0 < cnt) {
                    if (c0 == r0 && !(br0 * kk[ni][0] >= -1.0f && br0 * kk[ni][0] <= 2.0f)) bad = true;
                    if (c1 == r0 && !(br0 * kk[ni][1] >= -1.0f && br0 * kk[ni][1] <= 2.0f)) bad = true;
                }
                if (r1 < cnt) {
                    if (c0 == r1 && !(br1 * kk[ni][2] >= -1.0f && br1 * kk[ni][2] <= 2.0f)) bad = true;
                    if (c1 == r1 && !(br1 * kk[ni][3] >= -1.0f && br1 * kk[ni][3] <= 2.0f)) bad = true;
                }
                sm.buf_w.f[r0][c0] = (c0 < r0) ? (br0 * __expf(gr0 - sm.g[c0]) * kk[ni][0]) : 0.0f;
                sm.buf_w.f[r0][c1] = (c1 < r0) ? (br0 * __expf(gr0 - sm.g[c1]) * kk[ni][1]) : 0.0f;
                sm.buf_w.f[r1][c0] = (c0 < r1) ? (br1 * __expf(gr1 - sm.g[c0]) * kk[ni][2]) : 0.0f;
                sm.buf_w.f[r1][c1] = (c1 < r1) ? (br1 * __expf(gr1 - sm.g[c1]) * kk[ni][3]) : 0.0f;
            }
        }
        __syncthreads();

        // Invert 64x64 unit lower-triangular system in F32.
        if (warp < 4u && lane < 16u) {
            u32 o = warp << 4u;
            sm.buf_w.f[o + lane][o + lane] = 1.0f; __syncwarp(0xFFFFu);
#pragma unroll 1
            for (u32 row = 1u; row < 16u; row++) {
                float val = 0.0f;
                if (lane < row) {
                    float sum = sm.buf_w.f[o + row][o + lane];
#pragma unroll 1
                    for (u32 kk = lane + 1u; kk < row; kk++) sum = fmaf(sm.buf_w.f[o + row][o + kk], sm.buf_w.f[o + kk][o + lane], sum);
                    val = -sum;
                }
                __syncwarp(0xFFFFu);
                if (lane < row) sm.buf_w.f[o + row][o + lane] = val;
                __syncwarp(0xFFFFu);
            }
        }
        __syncthreads();
        {
            u32 p = tid >> 8u, loc = tid & 255u, rb = (p == 0u) ? 16u : 48u, cb = (p == 0u) ? 0u : 32u;
            u32 lr = loc >> 4u, lc = loc & 15u;
            float z = 0.0f, tv = 0.0f;
#pragma unroll 1
            for (u32 kk = 0u; kk <= lr; kk++) z = fmaf(sm.buf_w.f[rb + lr][rb + kk], sm.buf_w.f[rb + kk][cb + lc], z);
            sm.buf_u.tmp16[p][lr][lc] = -z; __syncthreads();
#pragma unroll 1
            for (u32 kk = lc; kk < 16u; kk++) tv = fmaf(sm.buf_u.tmp16[p][lr][kk], sm.buf_w.f[cb + kk][cb + lc], tv);
            sm.buf_w.f[rb + lr][cb + lc] = tv;
        }
        __syncthreads();
        {
            u32 lr = tid >> 4u, lc0 = (tid & 15u) << 1u, lc = tid & 31u, lr0 = (tid >> 5u) << 1u;
            float z0 = 0.0f, z1 = 0.0f, t0 = 0.0f, t1 = 0.0f;
#pragma unroll 1
            for (u32 kk = 0u; kk <= lr; kk++) {
                float a = sm.buf_w.f[32u + lr][32u + kk];
                z0 = fmaf(a, sm.buf_w.f[32u + kk][lc0], z0); z1 = fmaf(a, sm.buf_w.f[32u + kk][lc0 + 1u], z1);
            }
            sm.buf_u.tmp32[lr][lc0] = -z0; sm.buf_u.tmp32[lr][lc0 + 1u] = -z1; __syncthreads();
#pragma unroll 1
            for (u32 kk = lc; kk < 32u; kk++) {
                float b = sm.buf_w.f[kk][lc];
                t0 = fmaf(sm.buf_u.tmp32[lr0][kk], b, t0); t1 = fmaf(sm.buf_u.tmp32[lr0 + 1u][kk], b, t1);
            }
            sm.buf_w.f[32u + lr0][lc] = t0; sm.buf_w.f[32u + lr0 + 1u][lc] = t1;
        }
        __syncthreads();

        // Pack T_beta (hi+lo) and transposed scaled K (hi+lo).
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 9u), r = lin >> 5u, cu = lin & 31u, c = cu << 1u;
            float t0 = sm.buf_w.f[r][c], t1 = sm.buf_w.f[r][c + 1u], tb0 = t0 * sm.beta[c], tb1 = t1 * sm.beta[c + 1u];
            if (!(fabsf(t0) <= 16.0f && fabsf(t1) <= 16.0f && fabsf(tb0) <= 16.0f && fabsf(tb1) <= 16.0f)) bad = true;
            u32 sw = dwy_swiz_u32(r, cu);
            sm.buf_u.m64x64_2[0][r][sw] = dwy_pack_bf16(tb0, tb1); sm.buf_u.m64x64_2[1][r][sw] = dwy_pack_lo(tb0, tb1);
        }
        dwy_pack_k_hilo(sm.buf_k, sm.exp_g, sm.buf_s.m128x64_2[0], sm.buf_s.m128x64_2[1], tid);
        if (__syncthreads_or(bad ? 1 : 0) != 0) {
            dwy_seq_chunk(sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width, h, kh, v_base, cnt, tid, wm, wn, g, t);
            continue;
        }

        // Compute W = (T_beta_hi + T_beta_lo) @ ((exp(g)*K)_hi + (exp(g)*K)_lo), stored hi+lo.
        float acc[4][4];
        dwy_zero_acc(acc);
        u32 a_tb0 = dwy_smem_addr(&sm.buf_u.m64x64_2[0][0][0]);
        u32 a_tb1 = dwy_smem_addr(&sm.buf_u.m64x64_2[1][0][0]);
        u32 a_s0 = dwy_smem_addr(&sm.buf_s.m128x64_2[0][0][0]);
        u32 a_s1 = dwy_smem_addr(&sm.buf_s.m128x64_2[1][0][0]);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb0, a_s0, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb1, a_s0, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb0, a_s1, wm << 4u, wn << 5u);
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 cu = ((wn << 5u) + (ni << 3u) + (t << 1u)) >> 1u;
            u32 sw0 = dwy_swiz_u32(r0, cu), sw1 = dwy_swiz_u32(r1, cu);
            sm.buf_w.m64x128[r0][sw0] = dwy_pack_bf16(acc[ni][0], acc[ni][1]);
            sm.buf_u_lo.m64x128[r0][sw0] = dwy_pack_lo(acc[ni][0], acc[ni][1]);
            sm.buf_w.m64x128[r1][sw1] = dwy_pack_bf16(acc[ni][2], acc[ni][3]);
            sm.buf_u_lo.m64x128[r1][sw1] = dwy_pack_lo(acc[ni][2], acc[ni][3]);
        }
        __syncthreads();

        // Load V transposed (hi+lo) and compute U = T_beta @ V.
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 9u), rp = lin >> 6u, dp = lin & 63u;
            u32 rA = rp << 1u, rB = rA + 1u, d0 = dp << 1u;
            float2 vA = (rA < cnt)
                ? reinterpret_cast<const float2*>(v + (u64(sm.row_idx[rA]) * heads + h) * width + v_base)[dp]
                : make_float2(0.0f, 0.0f);
            float2 vB = (rB < cnt)
                ? reinterpret_cast<const float2*>(v + (u64(sm.row_idx[rB]) * heads + h) * width + v_base)[dp]
                : make_float2(0.0f, 0.0f);
            u32 sw0 = dwy_swiz_u32(d0, rp), sw1 = dwy_swiz_u32(d0 + 1u, rp);
            sm.buf_s.m128x64_2[0][d0][sw0] = dwy_pack_bf16(vA.x, vB.x);
            sm.buf_s.m128x64_2[1][d0][sw0] = dwy_pack_lo(vA.x, vB.x);
            sm.buf_s.m128x64_2[0][d0 + 1u][sw1] = dwy_pack_bf16(vA.y, vB.y);
            sm.buf_s.m128x64_2[1][d0 + 1u][sw1] = dwy_pack_lo(vA.y, vB.y);
        }
        __syncthreads();

        dwy_zero_acc(acc);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb0, a_s0, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb1, a_s0, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_tb0, a_s1, wm << 4u, wn << 5u);
        __syncthreads();

        // Form U_new = U - (W_hi + W_lo) @ (S0_hi + S0_lo).
        dwy_scale_acc(acc, -1.0f, -1.0f);
        dwy_store_s0<true>(&sm.buf_s.m128x128[0][0], s_reg, wm, wn, g, t);
        __syncthreads();
        u32 a_w0 = dwy_smem_addr(&sm.buf_w.m64x128[0][0]);
        u32 a_w1 = dwy_smem_addr(&sm.buf_u_lo.m64x128[0][0]);
        u32 a_sfull = dwy_smem_addr(&sm.buf_s.m128x128[0][0]);
        dwy_gemm_16x32<64u, 64u, 8u>(acc, a_w0, a_sfull, wm << 4u, wn << 5u);
        __syncthreads();
        dwy_store_s0<false>(&sm.buf_s.m128x128[0][0], s_reg, wm, wn, g, t);
        __syncthreads();
        dwy_gemm_16x32<64u, 64u, 8u>(acc, a_w0, a_sfull, wm << 4u, wn << 5u);
        dwy_gemm_16x32<64u, 64u, 8u>(acc, a_w1, a_sfull, wm << 4u, wn << 5u);
        __syncthreads();
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 c0 = (wn << 5u) + (ni << 3u) + (t << 1u);
            dwy_st_trans_hilo(&sm.buf_u.m128x64[0][0], &sm.buf_u_lo.m128x64[0][0], 32u, c0, wm << 4u, g,
                              -acc[ni][0], -acc[ni][1], -acc[ni][2], -acc[ni][3]);
        }
        __syncthreads();

        // Load Q and compute inter-chunk output term.
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 9u), r = lin >> 5u, c4 = lin & 31u;
            float4 f4 = (r < cnt) ? *reinterpret_cast<const float4*>(q + (u64(sm.row_idx[r]) * kv_heads + kh) * 128ull + (c4 << 2u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u32 sw = dwy_swiz_u32(r, c4 << 1u);
            sm.buf_w.m64x128[r][sw] = dwy_pack_bf16(f4.x, f4.y); sm.buf_w.m64x128[r][sw + 1u] = dwy_pack_bf16(f4.z, f4.w);
        }
        __syncthreads();
        dwy_zero_acc(acc);
        dwy_gemm_16x32<64u, 64u, 8u>(acc, a_w0, a_sfull, wm << 4u, wn << 5u); __syncthreads();
        dwy_store_s0<true>(&sm.buf_s.m128x128[0][0], s_reg, wm, wn, g, t); __syncthreads();
        dwy_gemm_16x32<64u, 64u, 8u>(acc, a_w0, a_sfull, wm << 4u, wn << 5u);
        dwy_scale_acc(acc, sm.exp_g[r0], sm.exp_g[r1]); __syncthreads();

        // Add intra-chunk causal attention (hi+lo) and write F32 outputs.
        {
            float qk[2][4] = {{0}};
            dwy_gemm_16x16<64u, 64u, 8u>(qk, a_w0, dwy_smem_addr(&sm.buf_k[0][0]), wm << 4u, wn << 4u);
            float gr0 = sm.g[r0], gr1 = sm.g[r1];
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u, cu = c0 >> 1u;
                float a00 = (c0 <= r0) ? (__expf(gr0 - sm.g[c0]) * qk[ni][0]) : 0.0f, a01 = (c1 <= r0) ? (__expf(gr0 - sm.g[c1]) * qk[ni][1]) : 0.0f;
                float a10 = (c0 <= r1) ? (__expf(gr1 - sm.g[c0]) * qk[ni][2]) : 0.0f, a11 = (c1 <= r1) ? (__expf(gr1 - sm.g[c1]) * qk[ni][3]) : 0.0f;
                u32 sw0 = dwy_swiz_u32(r0, cu), sw1 = dwy_swiz_u32(r1, cu);
                sm.buf_s.m64x64_2[0][r0][sw0] = dwy_pack_bf16(a00, a01); sm.buf_s.m64x64_2[1][r0][sw0] = dwy_pack_lo(a00, a01);
                sm.buf_s.m64x64_2[0][r1][sw1] = dwy_pack_bf16(a10, a11); sm.buf_s.m64x64_2[1][r1][sw1] = dwy_pack_lo(a10, a11);
            }
        }
        __syncthreads();
        u32 a_u0 = dwy_smem_addr(&sm.buf_u.m128x64[0][0]), a_u1 = dwy_smem_addr(&sm.buf_u_lo.m128x64[0][0]);
        u32 a_c0 = dwy_smem_addr(&sm.buf_s.m64x64_2[0][0][0]), a_c1 = dwy_smem_addr(&sm.buf_s.m64x64_2[1][0][0]);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_c0, a_u0, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_c0, a_u1, wm << 4u, wn << 5u);
        dwy_gemm_16x32<32u, 32u, 4u>(acc, a_c1, a_u0, wm << 4u, wn << 5u);
        u32 out_rows[2] = {r0, r1};
#pragma unroll
        for (u32 ri = 0u; ri < 2u; ri++) if (out_rows[ri] < cnt) {
            u64 off = (u64(sm.row_idx[out_rows[ri]]) * heads + h) * width + v_base;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 c0 = (wn << 5u) + (ni << 3u) + (t << 1u);
                *reinterpret_cast<float2*>(out + off + c0) = make_float2(acc[ni][ri << 1u] * scale, acc[ni][(ri << 1u) + 1u] * scale);
            }
        }
        __syncthreads();

        // Decay and update recurrent state in F32 registers.
        float decay_last = sm.exp_g[63];
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) dwy_scale_acc(s_reg[mi], decay_last, decay_last);
        dwy_pack_k_hilo(sm.buf_k, sm.exp_last, sm.buf_s.m128x64_2[0], sm.buf_s.m128x64_2[1], tid);
        __syncthreads();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 mr = (wm << 5u) + (mi << 4u);
            dwy_gemm_16x32<32u, 32u, 4u>(s_reg[mi], a_s0, a_u0, mr, wn << 5u);
            dwy_gemm_16x32<32u, 32u, 4u>(s_reg[mi], a_s0, a_u1, mr, wn << 5u);
            dwy_gemm_16x32<32u, 32u, 4u>(s_reg[mi], a_s1, a_u0, mr, wn << 5u);
        }
        __syncthreads();
    }

    if (store && sm.meta[4] != 0u) {
        u64 state_base = u64(s * heads + h) * 128ull * u64(width) + u64(v_base);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (wm << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 vl = (wn << 5u) + (ni << 3u) + (t << 1u);
                *reinterpret_cast<float2*>(keep + state_base + u64(d0) * width + vl) = make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]);
                *reinterpret_cast<float2*>(keep + state_base + u64(d1) * width + vl) = make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)decay; (void)rate; (void)slots; (void)positions; (void)state; (void)out; (void)keep;
    (void)scale; (void)seqs; (void)heads; (void)kv_heads; (void)width; (void)rows; (void)store;
#endif
}

#endif  // defined(TESSERA_CUDA)
