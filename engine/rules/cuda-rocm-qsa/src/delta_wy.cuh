// RDNA 3/3.5/4 FP16 WMMA chunkwise WY prefill for Gated DeltaNet.

using namespace tessera;

#if defined(TESSERA_HIP)

TESSERA_FN float rdl_scalar(const void* p, u32 idx, bool bf16) {
    if (bf16) return __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    return static_cast<const float*>(p)[idx];
}

namespace {

constexpr u32 RWY_THREADS = 256u;
constexpr u32 RWY_MIN_GROUPS = 1u;

template <bool FUSE_NG>
struct RwyNgTail {};

template <>
struct RwyNgTail<true> {
    float last_norm[128];
};

// Shared layout for 32-row VN-col FP16 WMMA WY prefill.
template <u32 VN, bool FUSE_NG = false>
struct alignas(16) RwySmem : RwyNgTail<FUSE_NG> {
    u32 row_idx[32];
    u32 meta[8];
    u32 wg_flag[8];
    float g[32];
    float beta[32];
    float exp_g[32];
    float exp_last[32];
    _Float16 buf_k[32][128];
    _Float16 buf_q[32][128];
    _Float16 buf_c[32][32];
    union {
        struct {
            union {
                _Float16 w[32][128];
                struct {
                    float f[32][33];
                    float tmp16[16][17];
                } inv;
            } lo;
            union {
                struct {
                    _Float16 tb[32][32];
                    union {
                        _Float16 vt[VN][32];
                        _Float16 ks[128][32];
                    } rhs;
                } tw;
                _Float16 s0[VN][128];
            } aux;
        } b;
        struct {
            _Float16 u[VN][32];
            _Float16 ks[128][32];
            float ss[32][4];
        } cd;
        struct {
            float q[128];
            float k[128];
            float v[VN];
            float pred[2][VN];
            float out[2][VN];
            float ss[4];
        } seq;
    } main;
};

static_assert(sizeof(RwySmem<128u, false>) == 60096u, "RwySmem<128> size");
static_assert(sizeof(RwySmem<64u, false>) == 43712u, "RwySmem<64> size");
static_assert(sizeof(RwySmem<128u, true>) == 60608u, "RwySmem<128, ng> size");

#if defined(__GFX11__) || defined(__GFX12__)

using rwy_f32 = prim::wmma_f32;
using rwy_f16 = prim::wmma_f16;

TESSERA_FN float rwy_gate(float z, bool silu) {
    float s = 1.0f / (1.0f + expf(-z));
    return silu ? (z * s) : s;
}

TESSERA_FN void rwy_ab_load(
    const float* decay, const float* rate, const void* dt_bias, const void* a_log,
    u64 rh, u32 h, float decay_scale, u32 ng_flags, float& raw_g, float& bv) {
    if ((ng_flags & 4u) != 0u) {
        float av = decay[rh] + rdl_scalar(dt_bias, h, (ng_flags & 8u) != 0u);
        float sp = (av > 20.0f) ? av : log1pf(expf(av));
        float al = rdl_scalar(a_log, h, (ng_flags & 16u) != 0u);
        raw_g = decay_scale * expf(al) * sp;
        bv = rwy_gate(rate[rh], false);
    } else {
        raw_g = decay[rh];
        bv = rate[rh];
    }
}

TESSERA_FN u32 rwy_pin(u32 v) {
    asm volatile("" : "+v"(v));
    return v;
}

TESSERA_FN u32 rwy_pk(float a, float b) {
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(a, b));
}

template <u32 K>
TESSERA_FN u32 rwy_swiz(u32 r) {
    if constexpr (K >= 64u) return (r & 7u) << 3u;
    else return ((r >> 1u) & 3u) << 3u;
}

template <u32 K>
TESSERA_FN rwy_f16 rwy_ld_frag(const _Float16 row_p[K], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(rwy_f16, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(rwy_f16, v);
#endif
}

template <u32 MA, u32 KA, u32 NB, u32 KB, u32 K_LEN>
TESSERA_FN void rwy_gemm_16x16(
    rwy_f32& acc, const _Float16 a[MA][KA], const _Float16 b[NB][KB],
    u32 m0, u32 n0, u32 lane) {
    u32 l16 = lane & 15u;
    u32 ar = m0 + l16, br = n0 + l16;
    u32 swa = rwy_swiz<KA>(ar), swb = rwy_swiz<KB>(br);
    if constexpr (K_LEN == 32u) {
        rwy_f16 af0 = rwy_ld_frag<KA>(a[ar], swa, 0u, lane);
        rwy_f16 bf0 = rwy_ld_frag<KB>(b[br], swb, 0u, lane);
        rwy_f16 af1 = rwy_ld_frag<KA>(a[ar], swa, 16u, lane);
        rwy_f16 bf1 = rwy_ld_frag<KB>(b[br], swb, 16u, lane);
        acc = prim::mma_f16(acc, af0, bf0);
        acc = prim::mma_f16(acc, af1, bf1);
    } else {
#pragma nounroll
        for (u32 kk = 0u; kk < K_LEN; kk += 16u) {
            rwy_f16 af = rwy_ld_frag<KA>(a[ar], swa, kk, lane);
            rwy_f16 bf = rwy_ld_frag<KB>(b[br], swb, kk, lane);
            acc = prim::mma_f16(acc, af, bf);
        }
    }
}

template <u32 NT, u32 MA, u32 KA, u32 NB, u32 KB, u32 K_LEN>
TESSERA_FN void rwy_gemm_16xN(
    rwy_f32 acc[NT], const _Float16 a[MA][KA], const _Float16 b[NB][KB],
    u32 m0, u32 n0, u32 lane) {
    if constexpr (NT == 1u) {
        rwy_gemm_16x16<MA, KA, NB, KB, K_LEN>(acc[0], a, b, m0, n0, lane);
        return;
    }
    u32 l16 = lane & 15u;
    u32 ar = m0 + l16, br0 = n0 + l16, br1 = br0 + 16u;
    u32 swa = rwy_swiz<KA>(ar), swb0 = rwy_swiz<KB>(br0), swb1 = rwy_swiz<KB>(br1);
    if constexpr (K_LEN == 32u) {
        rwy_f16 af0 = rwy_ld_frag<KA>(a[ar], swa, 0u, lane);
        rwy_f16 bf00 = rwy_ld_frag<KB>(b[br0], swb0, 0u, lane);
        rwy_f16 bf01 = rwy_ld_frag<KB>(b[br1], swb1, 0u, lane);
        rwy_f16 af1 = rwy_ld_frag<KA>(a[ar], swa, 16u, lane);
        rwy_f16 bf10 = rwy_ld_frag<KB>(b[br0], swb0, 16u, lane);
        rwy_f16 bf11 = rwy_ld_frag<KB>(b[br1], swb1, 16u, lane);
        acc[0] = prim::mma_f16(acc[0], af0, bf00);
        acc[1] = prim::mma_f16(acc[1], af0, bf01);
        acc[0] = prim::mma_f16(acc[0], af1, bf10);
        acc[1] = prim::mma_f16(acc[1], af1, bf11);
    } else {
#pragma nounroll
        for (u32 kk = 0u; kk < K_LEN; kk += 16u) {
            rwy_f16 af = rwy_ld_frag<KA>(a[ar], swa, kk, lane);
            rwy_f16 bf0 = rwy_ld_frag<KB>(b[br0], swb0, kk, lane);
            rwy_f16 bf1 = rwy_ld_frag<KB>(b[br1], swb1, kk, lane);
            acc[0] = prim::mma_f16(acc[0], af, bf0);
            acc[1] = prim::mma_f16(acc[1], af, bf1);
        }
    }
}

// Fuses W @ S0 and Q @ S0 with one S0 load.
template <u32 NT, u32 MA, u32 KA, u32 NB, u32 KB, u32 K_LEN>
TESSERA_FN void rwy_gemm_dual_16xN(
    rwy_f32 acc1[NT], rwy_f32 acc2[NT],
    const _Float16 a1[MA][KA], const _Float16 a2[MA][KA], const _Float16 b[NB][KB],
    u32 m0, u32 n0, u32 lane) {
    u32 l16 = lane & 15u;
    u32 ar = m0 + l16, swa = rwy_swiz<KA>(ar);
    u32 br[NT], swb[NT];
#pragma unroll
    for (u32 t = 0u; t < NT; t++) {
        br[t] = n0 + t * 16u + l16;
        swb[t] = rwy_swiz<KB>(br[t]);
    }
#pragma nounroll
    for (u32 kk = 0u; kk < K_LEN; kk += 16u) {
        rwy_f16 af1 = rwy_ld_frag<KA>(a1[ar], swa, kk, lane);
        rwy_f16 af2 = rwy_ld_frag<KA>(a2[ar], swa, kk, lane);
#pragma unroll
        for (u32 t = 0u; t < NT; t++) {
            rwy_f16 bf = rwy_ld_frag<KB>(b[br[t]], swb[t], kk, lane);
            acc1[t] = prim::mma_f16(acc1[t], af1, bf);
            acc2[t] = prim::mma_f16(acc2[t], af2, bf);
        }
    }
}

TESSERA_FN bool rwy_block_or(bool v, u32 warp, u32 lane, u32 wg[8]) {
    u32 x = v ? 1u : 0u;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) x |= prim::wave_xor_u32(x, off);
    if (lane == 0u) wg[warp] = x;
    prim::lds_barrier();
    u32 m = (wg[0] | wg[1] | wg[2] | wg[3]) | (wg[4] | wg[5] | wg[6] | wg[7]);
    return m != 0u;
}

template <u32 M, u32 N>
TESSERA_FN void rwy_st_row(
    _Float16 dst[M][N], rwy_f32 acc, u32 m0, u32 n0, u32 lane) {
    u32 half = lane >> 4u, l16 = lane & 15u;
    bool even = (l16 & 1u) == 0u;
    u32 col = n0 + l16;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        float v0 = acc[e];
        float v1 = prim::wave_xor_f32(v0, 1u);
        if (even) {
            u32 r = m0 + prim::wmma_row(half, e);
            *reinterpret_cast<u32*>(&dst[r][col ^ rwy_swiz<N>(r)]) = rwy_pk(v0, v1);
        }
    }
}

template <u32 N, u32 M>
TESSERA_FN void rwy_st_col(
    _Float16 dst[N][M], rwy_f32 acc, u32 n0, u32 lane, u32 dst_c0) {
    u32 half = lane >> 4u, dr = n0 + (lane & 15u);
    u32 sw = rwy_swiz<M>(dr);
#if defined(__GFX12__)
#pragma unroll
    for (u32 e = 0u; e < 8u; e += 2u) {
        u32 dc = dst_c0 + half * 8u + e;
        *reinterpret_cast<u32*>(&dst[dr][dc ^ sw]) = rwy_pk(acc[e], acc[e + 1u]);
    }
#else
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        float v0 = acc[e];
        float v1 = prim::wave_xor_f32(v0, 16u);
        if (half == 0u) {
            u32 dc = dst_c0 + (e << 1u);
            *reinterpret_cast<u32*>(&dst[dr][dc ^ sw]) = rwy_pk(v0, v1);
        }
    }
#endif
}

TESSERA_FN void rwy_pack_k_scaled(
    const _Float16 buf_k[32][128], const float sc[32], _Float16 dst[128][32], u32 tid) {
#pragma unroll 1
    for (u32 it = 0u; it < 4u; it++) {
        u32 lin = tid + (it << 8u), dp = lin >> 4u, rp = lin & 15u;
        u32 rA = rp << 1u, rB = rA + 1u, d0 = dp << 1u;
        u32 pkA = *reinterpret_cast<const u32*>(&buf_k[rA][d0 ^ rwy_swiz<128u>(rA)]);
        u32 pkB = *reinterpret_cast<const u32*>(&buf_k[rB][d0 ^ rwy_swiz<128u>(rB)]);
        float sA = sc[rA], sB = sc[rB];
        float a0 = prim::from_fp16(u16(pkA)) * sA;
        float b0 = prim::from_fp16(u16(pkB)) * sB;
        float a1 = prim::from_fp16(u16(pkA >> 16u)) * sA;
        float b1 = prim::from_fp16(u16(pkB >> 16u)) * sB;
        *reinterpret_cast<u32*>(&dst[d0][rA ^ rwy_swiz<32u>(d0)]) = rwy_pk(a0, b0);
        *reinterpret_cast<u32*>(&dst[d0 + 1u][rA ^ rwy_swiz<32u>(d0 + 1u)]) = rwy_pk(a1, b1);
    }
}

// Exact F32 fallback when WY inversion is unstable.
template <u32 VN, bool FUSE_NG>
TESSERA_FN void rwy_seq_chunk(
    RwySmem<VN, FUSE_NG>& sm, rwy_f32 s_reg[4][VN / 64u], const float* q, const float* k,
    const float* v, const float* decay, const float* rate, const void* w_norm, const float* z_gate,
    const void* dt_bias, const void* a_log, float* out, float scale, float eps, float decay_scale,
    u32 ng_flags, u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base, u32 cnt, u32 tid,
    u32 wm, u32 wn, u32 half, u32 l16) {
    constexpr u32 NT = VN / 64u;
    constexpr u32 W_SHIFT = (VN == 128u) ? 5u : 4u;
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 row = sm.row_idx[step];
        u64 rh = u64(row) * heads + h;
        float raw_g, b_val;
        if constexpr (FUSE_NG) {
            rwy_ab_load(decay, rate, dt_bias, a_log, rh, h, decay_scale, ng_flags, raw_g, b_val);
        } else {
            raw_g = decay[rh];
            b_val = rate[rh];
        }
        float fade = expf(raw_g);
        if (tid < 128u) {
            u64 kq = (u64(row) * kv_heads + kh) * 128ull + tid;
            sm.main.seq.q[tid] = q[kq];
            sm.main.seq.k[tid] = k[kq];
        }
        if (tid < VN) {
            sm.main.seq.v[tid] = v[(u64(row) * heads + h) * width + v_base + tid];
        }
        prim::lds_barrier();

#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = (wn << W_SHIFT) + (ni << 4u) + l16;
            float p = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                u32 d_base = (wm << 6u) + (mi << 4u);
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 d = d_base + prim::wmma_row(half, e);
                    s_reg[mi][ni][e] *= fade;
                    p = fmaf(s_reg[mi][ni][e], sm.main.seq.k[d], p);
                }
            }
            p += prim::wave_xor_f32(p, 16u);
            if (half == 0u) sm.main.seq.pred[wm][vl] = p;
        }
        prim::lds_barrier();

#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = (wn << W_SHIFT) + (ni << 4u) + l16;
            float pr = sm.main.seq.pred[0][vl] + sm.main.seq.pred[1][vl];
            float dv = b_val * (sm.main.seq.v[vl] - pr);
            float o = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                u32 d_base = (wm << 6u) + (mi << 4u);
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 d = d_base + prim::wmma_row(half, e);
                    s_reg[mi][ni][e] = fmaf(sm.main.seq.k[d], dv, s_reg[mi][ni][e]);
                    o = fmaf(s_reg[mi][ni][e], sm.main.seq.q[d], o);
                }
            }
            o += prim::wave_xor_f32(o, 16u);
            if (half == 0u) sm.main.seq.out[wm][vl] = o;
        }
        prim::lds_barrier();

        if constexpr (FUSE_NG) {
            if (tid < 128u) {
                float ov = (sm.main.seq.out[0][tid] + sm.main.seq.out[1][tid]) * scale;
                float ss = ov * ov;
                ss += prim::wave_xor_f32(ss, 1u);
                ss += prim::wave_xor_f32(ss, 2u);
                ss += prim::wave_xor_f32(ss, 4u);
                ss += prim::wave_xor_f32(ss, 8u);
                ss += prim::wave_xor_f32(ss, 16u);
                if ((tid & 31u) == 0u) sm.main.seq.ss[tid >> 5u] = ss;
            }
            prim::lds_barrier();
            if (tid < 128u) {
                float ov = (sm.main.seq.out[0][tid] + sm.main.seq.out[1][tid]) * scale;
                float tot = (sm.main.seq.ss[0] + sm.main.seq.ss[1]) +
                            (sm.main.seq.ss[2] + sm.main.seq.ss[3]);
                float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
                float nv = ov * inv * rdl_scalar(w_norm, tid, (ng_flags & 2u) != 0u);
                if (step + 1u == cnt) sm.last_norm[tid] = nv;
                u64 off = (u64(row) * heads + h) * 128ull + tid;
                out[off] = nv * rwy_gate(z_gate[off], (ng_flags & 1u) != 0u);
            }
        } else if (tid < VN) {
            float ov = sm.main.seq.out[0][tid] + sm.main.seq.out[1][tid];
            out[(u64(row) * heads + h) * width + v_base + tid] = ov * scale;
        }
        prim::lds_barrier();
    }
}

template <u32 HALF, bool BLOCK_SYNC>
TESSERA_FN void rwy_inv_step(
    float (&inv)[32][33], float (&tmp)[16][17], u32 b, u32 tr, u32 lr, u32 lc, bool active) {
    if (active) {
        float z = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            z = fmaf(inv[b + HALF + lr][b + HALF + kk], inv[b + HALF + kk][b + lc], z);
        }
        tmp[tr][lc] = -z;
    }
    if constexpr (BLOCK_SYNC) prim::lds_barrier();
    else prim::lds_wait();
    if (active) {
        float t = 0.0f;
        for (u32 kk = lc; kk < HALF; kk++) {
            t = fmaf(tmp[tr][kk], inv[b + kk][b + lc], t);
        }
        inv[b + HALF + lr][b + lc] = t;
    }
}

#endif  // defined(__GFX11__) || defined(__GFX12__)

// Chunkwise 32-row FP16 WMMA WY prefill with VN-col tile.
template <u32 VN, bool FUSE_NG>
TESSERA_FN void rocm_delta_wy_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, float eps, float decay_scale, u32 ng_flags, u32 seqs, u32 heads, u32 kv_heads,
    u32 width, u32 rows, u32 store) {
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr u32 NT = VN / 64u;
    constexpr u32 V_SHIFT = (VN == 128u) ? 7u : 6u;
    constexpr u32 W_SHIFT = (VN == 128u) ? 5u : 4u;

    u32 v_tiles = width >> V_SHIFT;
    u32 sh = blockIdx.x / v_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    u32 v_base = (blockIdx.x % v_tiles) << V_SHIFT;
    if (s >= seqs || rows == 0u) return;

    u32 kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;

    alignas(16) __shared__ RwySmem<VN, FUSE_NG> sm;
    bool hit = false;
    for (u32 r = tid; r < rows; r += RWY_THREADS) {
        if (slots[r] == s) { hit = true; break; }
    }
    if (!rwy_block_or(hit, warp, lane, sm.wg_flag)) return;

    if (tid == 0u) {
        sm.meta[4] = 0u;
        sm.meta[5] = 0xFFFFFFFFu;
        sm.meta[6] = 0xFFFFFFFFu;
        sm.meta[7] = 0u;
    }
    prim::lds_barrier();

    rwy_f32 s_reg[4][NT];
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            s_reg[mi][ni] = (rwy_f32){0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    while (sm.meta[7] < rows) {
        u32 cursor = sm.meta[7], cnt = 0u, action = 0u;
        bool fast_ok = false;
        if (cursor + 32u <= rows) {
            if (warp == 0u) {
                u32 idx = cursor + lane, sl = slots[idx], po = positions[idx];
                u32 prev_po = __shfl_up(po, 1);
                u32 pprev = (lane == 0u) ? sm.meta[5] : prev_po;
                u32 p31 = __shfl(po, 31);
                bool ok = (sl == s) && (po != pprev) && !(po == 0u && (sm.meta[4] != 0u || lane > 0u));
                u32 all_ok = (u32(__ballot(ok)) == 0xFFFFFFFFu) ? 1u : 0u;
                if (all_ok) sm.row_idx[lane] = idx;
                if (lane == 0u) {
                    sm.wg_flag[0] = all_ok;
                    if (all_ok) {
                        sm.meta[2] = (sm.meta[4] == 0u) ? ((po == 0u) ? 2u : 1u) : 0u;
                        sm.meta[4] = 1u;
                        sm.meta[5] = p31;
                        sm.meta[6] = cursor + 31u;
                        sm.meta[7] = cursor + 32u;
                    }
                }
            }
            prim::lds_barrier();
            fast_ok = (sm.wg_flag[0] != 0u);
        }
        if (fast_ok) {
            cnt = 32u;
            action = sm.meta[2];
        } else {
            if (tid == 0u) {
                u32 c = 0u, cur = cursor, act = 0u, l_loaded = sm.meta[4];
                u32 l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
                while (cur < rows && c < 32u) {
                    if (slots[cur] != s) { cur++; continue; }
                    u32 pos = positions[cur];
                    if (l_loaded == 0u) {
                        l_loaded = 1u;
                        act = (pos == 0u) ? 2u : 1u;
                    } else if (pos == 0u && l_prev != 0u) {
                        if (c > 0u) break;
                        act = 2u;
                    }
                    if (pos == l_prev) {
                        if (c > 0u) break;
                        l_dup = cur;
                        cur++;
                        break;
                    }
                    sm.row_idx[c++] = cur;
                    l_prev = pos;
                    cur++;
                }
                sm.meta[0] = c;
                sm.meta[1] = cur;
                sm.meta[2] = act;
                sm.meta[3] = l_dup;
            }
            prim::lds_barrier();
            cnt = sm.meta[0];
            action = sm.meta[2];
            u32 dup_r = sm.meta[3];
            if (dup_r != 0xFFFFFFFFu) {
                if (tid < VN) {
                    u64 dst = (u64(dup_r) * heads + h) * width + v_base + tid;
                    u32 pr = sm.meta[6];
                    if constexpr (FUSE_NG) {
                        out[dst] = (pr != 0xFFFFFFFFu)
                            ? (sm.last_norm[tid] * rwy_gate(z_gate[dst], (ng_flags & 1u) != 0u))
                            : 0.0f;
                    } else {
                        out[dst] = (pr != 0xFFFFFFFFu)
                            ? out[(u64(pr) * heads + h) * width + v_base + tid]
                            : 0.0f;
                    }
                }
                prim::lds_barrier();
                if (tid == 0u) sm.meta[7] = sm.meta[1];
                prim::lds_barrier();
                continue;
            }
            if (cnt == 0u) break;
            if (tid == 0u) {
                u32 pr = sm.row_idx[cnt - 1u];
                sm.meta[4] = 1u;
                sm.meta[5] = positions[pr];
                sm.meta[6] = pr;
                sm.meta[7] = sm.meta[1];
            }
            prim::lds_barrier();
        }

        if (action == 2u) {
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
#pragma unroll
                for (u32 ni = 0u; ni < NT; ni++) {
                    s_reg[mi][ni] = (rwy_f32){0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        } else if (action == 1u) {
            u32 stid = rwy_pin(tid);
            u32 sw = stid >> 5u, sl = stid & 31u, shf = sl >> 4u, sl16 = sl & 15u;
            u32 swm = sw >> 2u, swn = sw & 3u;
            u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base) + u64((swn << W_SHIFT) + sl16);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                u32 d_base = (swm << 6u) + (mi << 4u);
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u64 ro = sb + u64(d_base + prim::wmma_row(shf, e)) * u64(width);
#pragma unroll
                    for (u32 ni = 0u; ni < NT; ni++) {
                        s_reg[mi][ni][e] = state[ro + (ni << 4u)];
                    }
                }
            }
        }

        // Load K, Q, V^T, decay, and rate overlapped.
        u32 ptid = rwy_pin(tid);
        u32 pwarp = ptid >> 5u, plane = ptid & 31u, phalf = plane >> 4u, pl16 = plane & 15u;
        u32 pwm = pwarp >> 2u, pwn = pwarp & 3u;
        bool bad = false;
        if (pwarp == 0u) {
            u64 rh = (plane < cnt) ? (u64(sm.row_idx[plane]) * heads + h) : 0ull;
            float raw_g = 0.0f, bv = 0.0f;
            if (plane < cnt) {
                if constexpr (FUSE_NG) {
                    rwy_ab_load(
                        decay, rate, dt_bias, a_log, rh, h, decay_scale, ng_flags, raw_g, bv);
                } else {
                    raw_g = decay[rh];
                    bv = rate[rh];
                }
            }
            if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
            float gv = (plane < cnt) ? fmaxf(fminf(raw_g, 0.0f), -88.0f) : 0.0f;
            float vv = gv;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                int src = (plane >= off) ? int(plane - off) : int(plane);
                float up = __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, vv)));
                if (plane >= off) vv += up;
            }
            sm.g[plane] = vv;
            sm.beta[plane] = bv;
            float glast = __builtin_bit_cast(
                float, __builtin_amdgcn_ds_bpermute(31 << 2, __builtin_bit_cast(int, vv)));
            float eg = expf(vv), el = expf(glast - vv);
            sm.exp_g[plane] = eg;
            sm.exp_last[plane] = el;
            if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f && fabsf(bv) <= 16.0f)) bad = true;
        }
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = ptid + (it << 8u), r = lin >> 5u, c4 = lin & 31u;
            float4 fk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 fq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < cnt) {
                u64 off = (u64(sm.row_idx[r]) * kv_heads + kh) * 128ull + (c4 << 2u);
                fk = *reinterpret_cast<const float4*>(k + off);
                fq = *reinterpret_cast<const float4*>(q + off);
                if (!(fabsf(fk.x) <= 64.0f && fabsf(fk.y) <= 64.0f &&
                      fabsf(fk.z) <= 64.0f && fabsf(fk.w) <= 64.0f &&
                      fabsf(fq.x) <= 64.0f && fabsf(fq.y) <= 64.0f &&
                      fabsf(fq.z) <= 64.0f && fabsf(fq.w) <= 64.0f)) {
                    bad = true;
                }
            }
            u32 col = (c4 << 2u) ^ rwy_swiz<128u>(r);
            *reinterpret_cast<uint2*>(&sm.buf_k[r][col]) =
                make_uint2(rwy_pk(fk.x, fk.y), rwy_pk(fk.z, fk.w));
            *reinterpret_cast<uint2*>(&sm.buf_q[r][col]) =
                make_uint2(rwy_pk(fq.x, fq.y), rwy_pk(fq.z, fq.w));
        }
        constexpr u32 V_ITS = VN / 64u;
        constexpr u32 VC_SHIFT = (VN == 128u) ? 5u : 4u;
        constexpr u32 VC_MASK = (1u << VC_SHIFT) - 1u;
#pragma unroll 1
        for (u32 it = 0u; it < V_ITS; it++) {
            u32 lin = ptid + (it << 8u), rp = lin >> VC_SHIFT, c4 = lin & VC_MASK;
            u32 rA = rp << 1u, rB = rA + 1u, d0 = c4 << 2u;
            float4 vA = (rA < cnt)
                ? *reinterpret_cast<const float4*>(
                      v + (u64(sm.row_idx[rA]) * heads + h) * width + v_base + d0)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vB = (rB < cnt)
                ? *reinterpret_cast<const float4*>(
                      v + (u64(sm.row_idx[rB]) * heads + h) * width + v_base + d0)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!(fabsf(vA.x) <= 256.0f && fabsf(vA.y) <= 256.0f &&
                  fabsf(vA.z) <= 256.0f && fabsf(vA.w) <= 256.0f &&
                  fabsf(vB.x) <= 256.0f && fabsf(vB.y) <= 256.0f &&
                  fabsf(vB.z) <= 256.0f && fabsf(vB.w) <= 256.0f)) {
                bad = true;
            }
            *reinterpret_cast<u32*>(&sm.main.b.aux.tw.rhs.vt[d0][rA ^ rwy_swiz<32u>(d0)]) =
                rwy_pk(vA.x, vB.x);
            *reinterpret_cast<u32*>(
                &sm.main.b.aux.tw.rhs.vt[d0 + 1u][rA ^ rwy_swiz<32u>(d0 + 1u)]) =
                rwy_pk(vA.y, vB.y);
            *reinterpret_cast<u32*>(
                &sm.main.b.aux.tw.rhs.vt[d0 + 2u][rA ^ rwy_swiz<32u>(d0 + 2u)]) =
                rwy_pk(vA.z, vB.z);
            *reinterpret_cast<u32*>(
                &sm.main.b.aux.tw.rhs.vt[d0 + 3u][rA ^ rwy_swiz<32u>(d0 + 3u)]) =
                rwy_pk(vA.w, vB.w);
        }
        prim::lds_barrier();

        // Warps 0..3 build M, warps 4..7 build C.
        {
            u32 km = (pwarp & 3u) >> 1u, kn = pwarp & 1u;
            rwy_f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            if (pwarp < 4u) {
                rwy_gemm_16x16<32u, 128u, 32u, 128u, 128u>(
                    acc, sm.buf_k, sm.buf_k, km << 4u, kn << 4u, plane);
                u32 col = (kn << 4u) + pl16;
                float gc = sm.g[col];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = (km << 4u) + prim::wmma_row(phalf, e);
                    float br = sm.beta[row];
                    if (row < cnt && col == row && !(br * acc[e] >= -1.0f && br * acc[e] <= 2.0f)) {
                        bad = true;
                    }
                    sm.main.b.lo.inv.f[row][col] =
                        (col < row) ? (br * expf(sm.g[row] - gc) * acc[e])
                                    : ((col == row) ? 1.0f : 0.0f);
                }
            } else {
                rwy_gemm_16x16<32u, 128u, 32u, 128u, 128u>(
                    acc, sm.buf_q, sm.buf_k, km << 4u, kn << 4u, plane);
                u32 col = (kn << 4u) + pl16;
                float gc = sm.g[col];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 row = (km << 4u) + prim::wmma_row(phalf, e);
                    acc[e] = (col <= row) ? (expf(sm.g[row] - gc) * acc[e]) : 0.0f;
                }
                rwy_st_row<32u, 32u>(sm.buf_c, acc, km << 4u, kn << 4u, plane);
            }
        }
        prim::lds_barrier();

        // Hierarchical 32x32 unit lower-triangular inversion in F32.
        if (pwarp < 4u) {
            u32 b = pwarp << 3u;
            if (plane < 4u) {
                u32 b2 = b + (plane << 1u);
                sm.main.b.lo.inv.f[b2 + 1u][b2] = -sm.main.b.lo.inv.f[b2 + 1u][b2];
            }
            prim::lds_wait();
            rwy_inv_step<2u, false>(
                sm.main.b.lo.inv.f, sm.main.b.lo.inv.tmp16,
                b + ((plane >> 2u) << 2u), pwarp * 4u + (plane >> 1u),
                (plane >> 1u) & 1u, plane & 1u, plane < 8u);
            prim::lds_wait();
            rwy_inv_step<4u, false>(
                sm.main.b.lo.inv.f, sm.main.b.lo.inv.tmp16,
                b, pwarp * 4u + (plane >> 2u), plane >> 2u, plane & 3u, plane < 16u);
        }
        prim::lds_barrier();
        {
            u32 bi = ptid >> 6u;
            rwy_inv_step<8u, true>(
                sm.main.b.lo.inv.f, sm.main.b.lo.inv.tmp16,
                bi << 4u, bi * 8u + ((ptid >> 3u) & 7u), (ptid >> 3u) & 7u, ptid & 7u, ptid < 128u);
        }
        prim::lds_barrier();
        rwy_inv_step<16u, true>(
            sm.main.b.lo.inv.f, sm.main.b.lo.inv.tmp16,
            0u, ptid >> 4u, ptid >> 4u, ptid & 15u, true);
        prim::lds_barrier();

        // Pack T_beta directly into b.aux.tw.tb and check stability.
#pragma unroll
        for (u32 it = 0u; it < 2u; it++) {
            u32 lin = ptid + (it << 8u), r = lin >> 4u, c = (lin & 15u) << 1u;
            float t0 = sm.main.b.lo.inv.f[r][c], t1 = sm.main.b.lo.inv.f[r][c + 1u];
            float tb0 = t0 * sm.beta[c], tb1 = t1 * sm.beta[c + 1u];
            if (!(fabsf(t0) <= 16.0f && fabsf(t1) <= 16.0f &&
                  fabsf(tb0) <= 16.0f && fabsf(tb1) <= 16.0f)) {
                bad = true;
            }
            *reinterpret_cast<u32*>(&sm.main.b.aux.tw.tb[r][c ^ rwy_swiz<32u>(r)]) =
                rwy_pk(tb0, tb1);
        }
        if (rwy_block_or(bad, pwarp, plane, sm.wg_flag)) {
            u32 ftid = rwy_pin(tid);
            u32 fw = ftid >> 5u, fl = ftid & 31u;
            rwy_seq_chunk<VN, FUSE_NG>(
                sm, s_reg, q, k, v, decay, rate, w_norm, z_gate, dt_bias, a_log, out, scale, eps,
                decay_scale, ng_flags, heads, kv_heads, width, h, kh, v_base, cnt, ftid, fw >> 2u,
                fw & 3u, fl >> 4u, fl & 15u);
            continue;
        }

        // Compute U = T_beta @ V and W = T_beta @ (exp_g * K).
        rwy_f32 u_acc[NT];
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) u_acc[ni] = (rwy_f32){0, 0, 0, 0, 0, 0, 0, 0};
        rwy_gemm_16xN<NT, 32u, 32u, VN, 32u, 32u>(
            u_acc, sm.main.b.aux.tw.tb, sm.main.b.aux.tw.rhs.vt, pwm << 4u, pwn << W_SHIFT, plane);
        prim::lds_barrier();

        rwy_pack_k_scaled(sm.buf_k, sm.exp_g, sm.main.b.aux.tw.rhs.ks, ptid);
        prim::lds_barrier();
        {
            rwy_f32 wt[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
            rwy_gemm_16xN<2u, 32u, 32u, 128u, 32u, 32u>(
                wt, sm.main.b.aux.tw.tb, sm.main.b.aux.tw.rhs.ks, pwm << 4u, pwn << 5u, plane);
            rwy_st_row<32u, 128u>(sm.main.b.lo.w, wt[0], pwm << 4u, pwn << 5u, plane);
            rwy_st_row<32u, 128u>(sm.main.b.lo.w, wt[1], pwm << 4u, (pwn << 5u) + 16u, plane);
        }
        prim::lds_barrier();

        // Store S0 once and fuse W@S0 and Q@S0.
        ptid = rwy_pin(tid);
        pwarp = ptid >> 5u; plane = ptid & 31u; phalf = plane >> 4u; pl16 = plane & 15u;
        pwm = pwarp >> 2u; pwn = pwarp & 3u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 dc = (pwm << 6u) + (mi << 4u);
#pragma unroll
            for (u32 ni = 0u; ni < NT; ni++) {
                rwy_st_col<VN, 128u>(
                    sm.main.b.aux.s0, s_reg[mi][ni], (pwn << W_SHIFT) + (ni << 4u), plane, dc);
            }
        }
        prim::lds_barrier();
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) u_acc[ni][e] = -u_acc[ni][e];
        }
        rwy_f32 o_acc[NT];
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) o_acc[ni] = (rwy_f32){0, 0, 0, 0, 0, 0, 0, 0};
        rwy_gemm_dual_16xN<NT, 32u, 128u, VN, 128u, 128u>(
            u_acc, o_acc, sm.main.b.lo.w, sm.buf_q, sm.main.b.aux.s0, pwm << 4u, pwn << W_SHIFT,
            plane);
        prim::lds_barrier();
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            float eg = sm.exp_g[(pwm << 4u) + prim::wmma_row(phalf, e)];
#pragma unroll
            for (u32 ni = 0u; ni < NT; ni++) {
                u_acc[ni][e] = -u_acc[ni][e];
                o_acc[ni][e] *= eg;
            }
        }

        // Store U_new^T and pack (exp_last * K)^T in parallel.
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            rwy_st_col<VN, 32u>(
                sm.main.cd.u, u_acc[ni], (pwn << W_SHIFT) + (ni << 4u), plane, pwm << 4u);
        }
        rwy_pack_k_scaled(sm.buf_k, sm.exp_last, sm.main.cd.ks, ptid);
        prim::lds_barrier();

        // Add intra-chunk output C @ U_new, write out, and update S.
        rwy_gemm_16xN<NT, 32u, 32u, VN, 32u, 32u>(
            o_acc, sm.buf_c, sm.main.cd.u, pwm << 4u, pwn << W_SHIFT, plane);
        u32 o_col = v_base + (pwn << W_SHIFT) + pl16;
        if constexpr (FUSE_NG) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 r = (pwm << 4u) + prim::wmma_row(phalf, e);
                float v0 = o_acc[0][e] * scale, v1 = o_acc[1][e] * scale;
                o_acc[0][e] = v0;
                o_acc[1][e] = v1;
                float ss = fmaf(v0, v0, v1 * v1);
                ss += prim::wave_xor_f32(ss, 1u);
                ss += prim::wave_xor_f32(ss, 2u);
                ss += prim::wave_xor_f32(ss, 4u);
                ss += prim::wave_xor_f32(ss, 8u);
                if (pl16 == 0u) sm.main.cd.ss[r][pwn] = ss;
            }
            prim::lds_barrier();
            bool silu = (ng_flags & 1u) != 0u, w_bf16 = (ng_flags & 2u) != 0u;
            float w0 = rdl_scalar(w_norm, o_col, w_bf16);
            float w1 = rdl_scalar(w_norm, o_col + 16u, w_bf16);
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 r = (pwm << 4u) + prim::wmma_row(phalf, e);
                if (r < cnt) {
                    float tot = (sm.main.cd.ss[r][0] + sm.main.cd.ss[r][1]) +
                                (sm.main.cd.ss[r][2] + sm.main.cd.ss[r][3]);
                    float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
                    float n0 = o_acc[0][e] * inv * w0, n1 = o_acc[1][e] * inv * w1;
                    if (r + 1u == cnt) {
                        sm.last_norm[o_col] = n0;
                        sm.last_norm[o_col + 16u] = n1;
                    }
                    u64 off = (u64(sm.row_idx[r]) * heads + h) * 128ull + o_col;
                    out[off] = n0 * rwy_gate(z_gate[off], silu);
                    out[off + 16u] = n1 * rwy_gate(z_gate[off + 16u], silu);
                }
            }
        } else {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 r = (pwm << 4u) + prim::wmma_row(phalf, e);
                if (r < cnt) {
                    u64 off = (u64(sm.row_idx[r]) * heads + h) * width + o_col;
#pragma unroll
                    for (u32 ni = 0u; ni < NT; ni++) {
                        out[off + (ni << 4u)] = o_acc[ni][e] * scale;
                    }
                }
            }
        }
        float decay_last = sm.exp_g[31];
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < NT; ni++) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) s_reg[mi][ni][e] *= decay_last;
            }
            u32 mr = (pwm << 6u) + (mi << 4u);
            rwy_gemm_16xN<NT, 128u, 32u, VN, 32u, 32u>(
                s_reg[mi], sm.main.cd.ks, sm.main.cd.u, mr, pwn << W_SHIFT, plane);
        }
        prim::lds_barrier();
    }

    if (store && sm.meta[4] != 0u) {
        u32 ktid = rwy_pin(tid);
        u32 kw = ktid >> 5u, kl = ktid & 31u, khf = kl >> 4u, kl16 = kl & 15u;
        u32 kwm = kw >> 2u, kwn = kw & 3u;
        u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base) + u64((kwn << W_SHIFT) + kl16);
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 d_base = (kwm << 6u) + (mi << 4u);
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u64 ro = sb + u64(d_base + prim::wmma_row(khf, e)) * u64(width);
#pragma unroll
                for (u32 ni = 0u; ni < NT; ni++) {
                    keep[ro + (ni << 4u)] = s_reg[mi][ni][e];
                }
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)decay; (void)rate;
    (void)slots; (void)positions; (void)state; (void)w_norm; (void)z_gate;
    (void)dt_bias; (void)a_log; (void)out; (void)keep;
    (void)scale; (void)eps; (void)decay_scale; (void)ng_flags;
    (void)seqs; (void)heads; (void)kv_heads; (void)width; (void)rows; (void)store;
#endif
}

}  // namespace

#define RWY_PLAIN_ENTRY(NAME, VN)                                                                  \
    extern "C" __global__ __launch_bounds__(RWY_THREADS, RWY_MIN_GROUPS) void NAME(                \
        const float* q, const float* k, const float* v, const float* decay, const float* rate,     \
        const u32* slots, const u32* positions, const float* state, float* out, float* keep,       \
        float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {          \
        rocm_delta_wy_body<VN, false>(                                                             \
            q, k, v, decay, rate, slots, positions, state, nullptr, nullptr, nullptr, nullptr,     \
            out, keep, scale, 0.0f, 0.0f, 0u, seqs, heads, kv_heads, width, rows, store);          \
    }

// Chunkwise 32-row FP16 WMMA WY prefill entries.
RWY_PLAIN_ENTRY(rocm_delta_wy128, 128u)
RWY_PLAIN_ENTRY(rocm_delta_wy64, 64u)
#undef RWY_PLAIN_ENTRY

// Chunkwise 32-row FP16 WMMA WY prefill with fused norm+gate+ab.
extern "C" __global__ __launch_bounds__(RWY_THREADS, RWY_MIN_GROUPS) void rocm_delta_wyng128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, float eps,
    float decay_scale, u32 ng_flags) {
    rocm_delta_wy_body<128u, true>(
        q, k, v, decay, rate, slots, positions, state, w_norm, z_gate, dt_bias, a_log, out, keep,
        scale, eps, decay_scale, ng_flags, seqs, heads, kv_heads, width, rows, store);
}

#endif  // defined(TESSERA_HIP)
