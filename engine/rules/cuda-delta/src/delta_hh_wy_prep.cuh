// Shared helpers, scan, and prep for Householder WY prefill.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr u32 CDH_WY_THREADS = 256u;
#if !defined(CDH_WY_GROUPS)
#define CDH_WY_GROUPS 2
#endif
#if !defined(CDH_WY_SCAN_GROUPS)
#define CDH_WY_SCAN_GROUPS 1
#endif

namespace {

constexpr u32 HH_DK = 128u;
constexpr u32 HH_CHUNK = 64u;
constexpr u32 HH_MAX_TOKS_CAP = 24u;
constexpr u32 HH_STRIDE_K = 64u;
constexpr u32 HH_STRIDE_U64 = 32u;
constexpr float HH_LIMIT = 0x1p11f;

struct alignas(16) SlimChunkDesc64 {
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 cnt;
    u32 action;
    u32 dup_r;
    u32 next_cid;
};
static_assert(sizeof(SlimChunkDesc64) == 112u, "SlimChunkDesc64 size");

struct alignas(16) SlimChunkPrep64 {
    float4 t_frag[20][32];
    float4 cq0_frag[8][32];
    float2 cq1_frag[8][32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 bad;
    u32 pad[3];
};
static_assert(sizeof(SlimChunkPrep64) == 16912u, "SlimChunkPrep64 size");

template <u32 VTILE>
struct SeqSmem64T {
    float q[HH_DK];
    float k[HH_DK];
    float v[VTILE];
    float pred[8][VTILE];
    float out[8][VTILE];
};

struct alignas(16) PrepSmem64 {
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 tok_step[HH_CHUNK];
    double g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 buf_k[HH_CHUNK][HH_STRIDE_K];
    u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
    float L_mat[HH_CHUNK][HH_CHUNK];
};
static_assert(sizeof(PrepSmem64) == 40032u, "PrepSmem64 size");

TESSERA_FN u32 hh_descs_off(u32 seqs) {
    return 4u + ((seqs + 3u) & ~3u);
}

TESSERA_FN const u32* hh_scan_heads(const u32* scan_buf) {
    return scan_buf + 4u;
}

TESSERA_FN const SlimChunkDesc64* hh_scan_descs(const u32* scan_buf, u32 seqs) {
    return reinterpret_cast<const SlimChunkDesc64*>(scan_buf + hh_descs_off(seqs));
}

TESSERA_FN float hh_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}

TESSERA_FN float2 hh_ld2(const float* p, u64 idx, bool bf) {
    if (!bf) {
        if (((reinterpret_cast<u64>(p) + (idx << 2u)) & 7ull) == 0ull)
            return *reinterpret_cast<const float2*>(p + idx);
        return make_float2(p[idx], p[idx + 1ull]);
    }
    const u16* h = reinterpret_cast<const u16*>(p) + idx;
    if ((reinterpret_cast<u64>(h) & 3ull) == 0ull) {
        u32 bits = *reinterpret_cast<const u32*>(h);
        return make_float2(__uint_as_float(bits << 16u), __uint_as_float(bits & 0xFFFF0000u));
    }
    return make_float2(prim::from_bf16(h[0]), prim::from_bf16(h[1]));
}

TESSERA_FN void hh_st1(float* p, u64 idx, float v, bool bf) {
    if (bf) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else p[idx] = v;
}

TESSERA_FN void hh_st2(float* p, u64 idx, float v0, float v1, bool bf) {
    if (bf) {
        u16* h = reinterpret_cast<u16*>(p) + idx;
        if ((reinterpret_cast<u64>(h) & 3ull) == 0ull) {
            *reinterpret_cast<u32*>(h) = prim::to_bf16x2(v0, v1);
            return;
        }
    } else {
        float* fp = p + idx;
        if ((reinterpret_cast<u64>(fp) & 7ull) == 0ull) {
            *reinterpret_cast<float2*>(fp) = make_float2(v0, v1);
            return;
        }
    }
    hh_st1(p, idx, v0, bf);
    hh_st1(p, idx + 1ull, v1, bf);
}

TESSERA_FN void hh_copy_row(float* out, u64 dst, u64 src, bool has_src, bool bf) {
    if (bf) {
        u16* hp = reinterpret_cast<u16*>(out);
        hp[dst] = has_src ? hp[src] : u16(0u);
    } else {
        out[dst] = has_src ? out[src] : 0.0f;
    }
}

TESSERA_FN void hh_divmod_small(u32 x, u32 d, u32& q, u32& r) {
    u32 qq = __float2uint_rz(float(x) * __frcp_rn(float(d)));
    if (qq * d > x) qq--;
    else if ((qq + 1u) * d <= x) qq++;
    q = qq;
    r = x - qq * d;
}

TESSERA_FN u32 hh_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 hh_sw32u(u32 r, u32 ap) { return ap ^ ((r & 7u) << 2u); }
TESSERA_FN u32 hh_sw64_f(u32 r, u32 c) { return c ^ r; }

TESSERA_FN u32 hh_pack_bf16(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

TESSERA_FN void hh_pack_hilo3(float a, float b, u32& hi, u32& lo, u32& rem) {
    hi = hh_pack_bf16(a, b);
    float ra = a - prim::from_bf16(u16(hi));
    float rb = b - prim::from_bf16(u16(hi >> 16u));
    lo = hh_pack_bf16(ra, rb);
    rem = hh_pack_bf16(
        ra - prim::from_bf16(u16(lo)),
        rb - prim::from_bf16(u16(lo >> 16u)));
}

TESSERA_FN bool hh_bf16x2_bad(u32 w, u32 lim) {
    return ((w & 0x7FFFu) > lim) || (((w >> 16u) & 0x7FFFu) > lim);
}

TESSERA_FN bool hh_rhs_bad(float proj, float bv, float rhs, u32& proj_exp, u32 slot) {
    float ap = fabsf(proj), ar = fabsf(rhs);
    if (!(ar <= HH_LIMIT && ap <= HH_LIMIT)) return true;
    float ab = fabsf(bv);
    if (bv != 0.0f && (rhs == proj || ap >= 0x1p22f * ab || ab < 0x1p-116f)) return true;
    if (ar > 0.0f && ar < 0x1p-116f) return true;
    float am = (ap > ar) ? ap : ar;
    if (am > 0.0f) {
        u32 ep = (__float_as_uint(am) >> 23u) & 0xFFu;
        proj_exp |= ep << (slot << 3u);
    }
    return false;
}

TESSERA_FN bool hh_u_bad(u32 proj_exp, u32 slot, float u_val, float peak, float bv) {
    float au = fabsf(u_val);
    if (!(peak <= HH_LIMIT && au <= HH_LIMIT)) return true;
    float ab = fabsf(bv);
    if (ab == 0.0f) return false;
    u32 ep = (proj_exp >> (slot << 3u)) & 0xFFu;
    if (peak > 0.0f) {
        u32 ek = (__float_as_uint(peak) >> 23u) & 0xFFu;
        if (ek > ep) ep = ek;
    }
    u32 eu = (au > 0.0f) ? ((__float_as_uint(au) >> 23u) & 0xFFu) : 0u;
    u32 eb = (__float_as_uint(ab) >> 23u) & 0xFFu;
    return ep >= eb + 14u && ep >= eu + 14u;
}

TESSERA_FN bool hh_o_bad(float o_val, float peak) {
    return !(peak <= HH_LIMIT && fabsf(o_val) <= HH_LIMIT);
}

TESSERA_FN u32 hh_smem_addr(const void* ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}

TESSERA_FN void hh_cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
    if (pred) {
        u32 dst = hh_smem_addr(smem_dst);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst), "l"(gmem_src) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

TESSERA_FN void hh_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
TESSERA_FN void hh_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

TESSERA_FN void hh_ldm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TESSERA_FN void hh_ldm4_trans(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TESSERA_FN void hh_ldm2(u32 (&r)[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

TESSERA_FN void hh_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN u32 hh_to_tf32(float x) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

TESSERA_FN void hh_mma_tf32(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN float hh_reduce_g(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

template <u32 NT>
TESSERA_FN void hh_zero_s(float s_reg[NT][4]) {
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++)
        s_reg[ni][0] = s_reg[ni][1] = s_reg[ni][2] = s_reg[ni][3] = 0.0f;
}

template <u32 NT>
TESSERA_FN void hh_scale_s(float s_reg[NT][4], float factor) {
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        s_reg[ni][0] *= factor; s_reg[ni][1] *= factor;
        s_reg[ni][2] *= factor; s_reg[ni][3] *= factor;
    }
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_load_s(
    float s_reg[NT][4], const float* state, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    bool aligned_f2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(state) & 7ull) == 0ull);
    u32 d0 = (warp << 4u) + g, d1 = d0 + 8u;
    u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        if (aligned_f2 && v_base + vl + 1u < width) {
            float2 f0 = __ldcs(reinterpret_cast<const float2*>(state + r0 + vl));
            float2 f1 = __ldcs(reinterpret_cast<const float2*>(state + r1 + vl));
            s_reg[ni][0] = f0.x; s_reg[ni][1] = f0.y;
            s_reg[ni][2] = f1.x; s_reg[ni][3] = f1.y;
        } else {
            s_reg[ni][0] = (v_base + vl < width) ? __ldcs(state + r0 + vl) : 0.0f;
            s_reg[ni][1] = (v_base + vl + 1u < width) ? __ldcs(state + r0 + vl + 1u) : 0.0f;
            s_reg[ni][2] = (v_base + vl < width) ? __ldcs(state + r1 + vl) : 0.0f;
            s_reg[ni][3] = (v_base + vl + 1u < width) ? __ldcs(state + r1 + vl + 1u) : 0.0f;
        }
    }
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_store_s(
    const float s_reg[NT][4], float* keep, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    bool aligned_f2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(keep) & 7ull) == 0ull);
    u32 d0 = (warp << 4u) + g, d1 = d0 + 8u;
    u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        if (aligned_f2 && v_base + vl + 1u < width) {
            __stcs(reinterpret_cast<float2*>(keep + r0 + vl),
                   make_float2(s_reg[ni][0], s_reg[ni][1]));
            __stcs(reinterpret_cast<float2*>(keep + r1 + vl),
                   make_float2(s_reg[ni][2], s_reg[ni][3]));
        } else {
            if (v_base + vl < width) __stcs(keep + r0 + vl, s_reg[ni][0]);
            if (v_base + vl + 1u < width) __stcs(keep + r0 + vl + 1u, s_reg[ni][1]);
            if (v_base + vl < width) __stcs(keep + r1 + vl, s_reg[ni][2]);
            if (v_base + vl + 1u < width) __stcs(keep + r1 + vl + 1u, s_reg[ni][3]);
        }
    }
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_seq_token(
    SeqSmem64T<VTILE>& seq, float s_reg[NT][4],
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    float* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 hh,
    u32 h, u32 kh, u32 v_base, u32 row, u32 io, u32 tid, u32 warp, u32 g, u32 t) {
    u64 rh = u64(row) * u64(heads) + u64(h);
    if (hh > 0u) {
        hh_scale_s<NT>(s_reg, expf(hh_ld1(decay, rh, (io & 8u) != 0u)));
    }
    if (tid < HH_DK) {
        seq.q[tid] = hh_ld1(q, (u64(row) * u64(kv_heads) + u64(kh)) * u64(HH_DK) + u64(tid), (io & 1u) != 0u);
    }
    u32 d0 = (warp << 4u) + g, d1 = d0 + 8u;
#pragma unroll 1
    for (u32 step = 0u; step < hh; step++) {
        if (tid < HH_DK) {
            u64 k_off = ((u64(row) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(step)) * u64(HH_DK) + u64(tid);
            seq.k[tid] = hh_ld1(k, k_off, (io & 2u) != 0u);
        }
        if (tid < VTILE) {
            seq.v[tid] = (v_base + tid < width)
                ? hh_ld1(v, (rh * u64(hh) + u64(step)) * u64(width) + u64(v_base + tid), (io & 4u) != 0u)
                : 0.0f;
        }
        float bv = hh_ld1(rate, rh * u64(hh) + u64(step), (io & 16u) != 0u);
        __syncthreads();
        float k0 = seq.k[d0], k1 = seq.k[d1];
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            float p0 = hh_reduce_g(fmaf(s_reg[ni][0], k0, s_reg[ni][2] * k1));
            float p1 = hh_reduce_g(fmaf(s_reg[ni][1], k0, s_reg[ni][3] * k1));
            if (g == 0u) { seq.pred[warp][vl] = p0; seq.pred[warp][vl + 1u] = p1; }
        }
        __syncthreads();
        bool last_step = (step + 1u == hh);
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            float pr0 = 0.0f, pr1 = 0.0f;
#pragma unroll 1
            for (u32 w = 0u; w < 8u; w++) {
                pr0 += seq.pred[w][vl];
                pr1 += seq.pred[w][vl + 1u];
            }
            float d0v = bv * (seq.v[vl] - pr0);
            float d1v = bv * (seq.v[vl + 1u] - pr1);
            s_reg[ni][0] = fmaf(k0, d0v, s_reg[ni][0]);
            s_reg[ni][1] = fmaf(k0, d1v, s_reg[ni][1]);
            s_reg[ni][2] = fmaf(k1, d0v, s_reg[ni][2]);
            s_reg[ni][3] = fmaf(k1, d1v, s_reg[ni][3]);
            if (last_step) {
                float q0 = seq.q[d0], q1 = seq.q[d1];
                float o0 = hh_reduce_g(fmaf(s_reg[ni][0], q0, s_reg[ni][2] * q1));
                float o1 = hh_reduce_g(fmaf(s_reg[ni][1], q0, s_reg[ni][3] * q1));
                if (g == 0u) { seq.out[warp][vl] = o0; seq.out[warp][vl + 1u] = o1; }
            }
        }
        __syncthreads();
        if (last_step && tid < VTILE && v_base + tid < width) {
            float ov = 0.0f;
#pragma unroll 1
            for (u32 w = 0u; w < 8u; w++) ov += seq.out[w][tid];
            hh_st1(out, rh * u64(width) + u64(v_base + tid), ov * scale, (io & 32u) != 0u);
        }
        __syncthreads();
    }
}

TESSERA_FN bool prep_scan_decay_rate(
    PrepSmem64& sm, const float* decay, const float* rate, u32 heads, u32 h,
    u32 cnt, u32 hh, u32 L, bool bf_d, bool bf_b, u32 warp, u32 lane) {
    bool bad = false;
    if (warp == 0u) {
        float gv = 0.0f;
        if (lane < cnt) {
            u64 rh = u64(sm.row_idx[lane]) * u64(heads) + u64(h);
            float raw_g = hh_ld1(decay, rh, bf_d);
            if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
            gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
        }
        double sc = double(gv);
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            double up = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            if (lane >= off) sc += up;
        }
        double g_last = __shfl_sync(0xFFFFFFFFu, sc, cnt - 1u);
        double gt = (lane < cnt) ? sc : 0.0;
        float eg = (lane < cnt) ? __expf(float(gt)) : 0.0f;
        float el = (lane < cnt) ? __expf(float(g_last - gt)) : 0.0f;
        sm.g_tok[lane] = gt;
        sm.exp_g[lane] = eg;
        sm.exp_last[lane] = el;
        if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f)) bad = true;
    }
    if (warp < 2u) {
        u32 u = (warp << 5u) + lane;
        float bv = 0.0f;
        if (u < L) {
            u32 ts = sm.tok_step[u], tk = ts >> 8u, m = ts & 255u;
            u64 b_idx = (u64(sm.row_idx[tk]) * u64(heads) + u64(h)) * u64(hh) + u64(m);
            bv = hh_ld1(rate, b_idx, bf_b);
            if (!(fabsf(bv) <= 16.0f)) bad = true;
        }
        sm.beta[u] = bv;
    }
    return bad;
}

TESSERA_FN void prep_issue_qk_async(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const u32 (&tok_step)[HH_CHUNK],
    const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool k_u4, bool q_u4, u32 tid) {
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    if (k_u4) {
        const uint4* kp4 = reinterpret_cast<const uint4*>(k);
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 u = u0 + (it << 4u);
            if (u < L) {
                u32 ts = tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 idx4 = ((u64(row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 16ull + u64(c4);
                hh_cp_async_16(&buf_k[u][sw], kp4 + idx4, true);
            } else {
                hh_cp_async_16(&buf_k[u][sw], nullptr, false);
            }
        }
    }
    if (q_u4) {
        const uint4* qp4 = reinterpret_cast<const uint4*>(q);
        if (u0 < cnt) {
            u64 idx4 = (u64(row_idx[u0]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_q[u0][sw], qp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_q[u0][sw], nullptr, false);
        }
        if (u0 < 8u) {
            u32 r = u0 + 16u;
            if (r < cnt) {
                u64 idx4 = (u64(row_idx[r]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                hh_cp_async_16(&buf_q[r][sw], qp4 + idx4, true);
            } else {
                hh_cp_async_16(&buf_q[r][sw], nullptr, false);
            }
        }
    }
    if (k_u4 || q_u4) hh_cp_async_commit();
}

TESSERA_FN bool prep_finish_qk_bufs(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K], u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const u32 (&tok_step)[HH_CHUNK],
    const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool bf_q, bool bf_k, bool k_u4, bool q_u4, u32 tid) {
    bool bad = false;
    constexpr u32 KLIM = 0x4280u;
    if (!k_u4) {
#pragma unroll 1
        for (u32 it = 0u; it < 16u; it++) {
            u32 lin = tid + (it << 8u), u = lin >> 6u, cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f);
            if (u < L) {
                u32 ts = tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 off = ((u64(row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 128ull + u64(cu << 1u);
                kv = hh_ld2(k, off, bf_k);
                if (!(fabsf(kv.x) <= 64.0f && fabsf(kv.y) <= 64.0f)) bad = true;
            }
            buf_k[u][hh_sw64(u, cu)] = hh_pack_bf16(kv.x, kv.y);
        }
    }
    if (!q_u4) {
#pragma unroll 1
        for (u32 it = 0u; it < 6u; it++) {
            u32 lin = tid + (it << 8u), r = lin >> 6u, cu = lin & 63u;
            float2 qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 off = (u64(row_idx[r]) * u64(kv_heads) + u64(kh)) * 128ull + u64(cu << 1u);
                qv = hh_ld2(q, off, bf_q);
                bad |= !(fabsf(qv.x) <= 64.0f && fabsf(qv.y) <= 64.0f);
            }
            buf_q[r][hh_sw64(r, cu)] = hh_pack_bf16(qv.x, qv.y);
        }
    }
    if (k_u4 || q_u4) {
        hh_cp_async_wait<0>();
        u32 u0 = tid >> 4u, c4 = tid & 15u;
        u32 sw = (c4 ^ (u0 & 7u)) << 2u;
        if (k_u4) {
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 u = u0 + (it << 4u);
                if (u < L) {
                    uint4 kv = *reinterpret_cast<const uint4*>(&buf_k[u][sw]);
                    if (hh_bf16x2_bad(kv.x, KLIM) || hh_bf16x2_bad(kv.y, KLIM) ||
                        hh_bf16x2_bad(kv.z, KLIM) || hh_bf16x2_bad(kv.w, KLIM)) bad = true;
                }
            }
        }
        if (q_u4) {
            if (u0 < cnt) {
                uint4 qv = *reinterpret_cast<const uint4*>(&buf_q[u0][sw]);
                bad |= hh_bf16x2_bad(qv.x, KLIM) || hh_bf16x2_bad(qv.y, KLIM) ||
                       hh_bf16x2_bad(qv.z, KLIM) || hh_bf16x2_bad(qv.w, KLIM);
            }
            if (u0 < 8u && (u0 + 16u) < cnt) {
                uint4 qv = *reinterpret_cast<const uint4*>(&buf_q[u0 + 16u][sw]);
                bad |= hh_bf16x2_bad(qv.x, KLIM) || hh_bf16x2_bad(qv.y, KLIM) ||
                       hh_bf16x2_bad(qv.z, KLIM) || hh_bf16x2_bad(qv.w, KLIM);
            }
        }
    }
    return bad;
}

template <bool DUAL, bool CLAMP_Q = false>
TESSERA_FN void hh_gemm_ab_k128(
    float c0[2][4], float c1[2][4], u32 a0, u32 a1, u32 b_base, u32 mb0, u32 mb1, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar0 = CLAMP_Q ? ((mb0 == 16u) ? (16u + (lane & 7u)) : (lane & 15u)) : (mb0 + (lane & 15u));
    u32 ar1 = mb1 + (lane & 15u);
    u32 br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 r0 = a0 + (ar0 << 8u), r1 = a1 + (ar1 << 8u), rb = b_base + (br << 8u);
    u32 a_sw = lane & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 2
    for (u32 step = 0u; step < 8u; step++) {
        u32 ka[4], kb[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(kb, rb + b_off);
        hh_ldm4(ka, r0 + a_off);
        hh_mma(c0[0], ka, kb);
        hh_mma(c0[1], ka, kb + 2u);
        if constexpr (DUAL) {
            u32 qa[4];
            hh_ldm4(qa, r1 + a_off);
            hh_mma(c1[0], qa, kb);
            hh_mma(c1[1], qa, kb + 2u);
        }
    }
}

template <u32 B, u32 V>
TESSERA_FN void hh_invert_merge(float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid) {
    constexpr u32 TP = B * 8u;
    u32 p = tid / TP, loc = tid % TP;
    u32 cb = p * (B * 2u), rb = cb + B;
    if (rb < cnt) {
        u32 lr = loc >> 3u, lc0 = (loc & 7u) * V;
        float z[V];
#pragma unroll
        for (u32 j = 0u; j < V; j++) z[j] = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            float a = L[rb + lr][hh_sw64_f(rb + lr, rb + kk)];
            u32 rkk = rb + kk;
#pragma unroll
            for (u32 j = 0u; j < V; j++) {
                z[j] = fmaf(a, L[rkk][hh_sw64_f(rkk, cb + lc0 + j)], z[j]);
            }
        }
#pragma unroll
        for (u32 j = 0u; j < V; j++) {
            L[cb + lr][hh_sw64_f(cb + lr, rb + lc0 + j)] = -z[j];
        }
    }
    __syncthreads();
    if (rb < cnt) {
        u32 lc = loc & (B - 1u), lr0 = (loc / B) * V;
        float tv[V];
#pragma unroll
        for (u32 j = 0u; j < V; j++) tv[j] = 0.0f;
        for (u32 kk = lc; kk < B; kk++) {
            float b = L[cb + kk][hh_sw64_f(cb + kk, cb + lc)];
#pragma unroll
            for (u32 j = 0u; j < V; j++) {
                tv[j] = fmaf(L[cb + lr0 + j][hh_sw64_f(cb + lr0 + j, rb + kk)], b, tv[j]);
            }
        }
#pragma unroll
        for (u32 j = 0u; j < V; j++) {
            L[rb + lr0 + j][hh_sw64_f(rb + lr0 + j, cb + lc)] = tv[j];
        }
    }
    __syncthreads();
}

TESSERA_FN void hh_invert_64x64(
    float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    const u32 base = warp * 8u;
    if (base < cnt && lane < 8u) {
        const u32 col = base + lane;
#pragma unroll 1
        for (u32 row = base; row < base + 8u; ++row) {
            float a = L[row][hh_sw64_f(row, col)];
            float sum = a;
            for (u32 k = base + 1u; k < row; ++k) {
                float coef = __shfl_sync(0xffu, a, k - base);
                if (k > col) sum = fmaf(coef, L[k][hh_sw64_f(k, col)], sum);
            }
            if (col <= row) L[row][hh_sw64_f(row, col)] = (col == row) ? 1.0f : -sum;
            __syncwarp(0xffu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return;
    hh_invert_merge<8u, 1u>(L, cnt, tid);
    if (cnt <= 16u) return;
    hh_invert_merge<16u, 2u>(L, cnt, tid);
    if (cnt <= 32u) return;
    hh_invert_merge<32u, 4u>(L, cnt, tid);
}

TESSERA_FN void prep_write_l_block(
    PrepSmem64& sm, u32 mb, u32 nb, u32 L, u32 g, u32 t,
    const float kk[2][4], bool& bad) {
    u32 r0 = mb + g, r1 = r0 + 8u;
    double gr0 = sm.g_tok[sm.tok_step[r0] >> 8u], gr1 = sm.g_tok[sm.tok_step[r1] >> 8u];
    float br0 = sm.beta[r0], br1 = sm.beta[r1];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        double gc0 = sm.g_tok[sm.tok_step[c0] >> 8u];
        double gc1 = sm.g_tok[sm.tok_step[c1] >> 8u];
        float k00 = kk[ni][0], k01 = kk[ni][1], k10 = kk[ni][2], k11 = kk[ni][3];
        if (r0 < L && ((c0 == r0 && !(br0 * k00 >= -1.0f && br0 * k00 <= 2.5f)) ||
                       (c1 == r0 && !(br0 * k01 >= -1.0f && br0 * k01 <= 2.5f)))) bad = true;
        if (r1 < L && ((c0 == r1 && !(br1 * k10 >= -1.0f && br1 * k10 <= 2.5f)) ||
                       (c1 == r1 && !(br1 * k11 >= -1.0f && br1 * k11 <= 2.5f)))) bad = true;
        float l00 = (r0 < L && c0 < r0) ? (br0 * __expf(float(gr0 - gc0)) * k00) : 0.0f;
        float l01 = (r0 < L && c1 < r0) ? (br0 * __expf(float(gr0 - gc1)) * k01) : 0.0f;
        float l10 = (r1 < L && c0 < r1) ? (br1 * __expf(float(gr1 - gc0)) * k10) : 0.0f;
        float l11 = (r1 < L && c1 < r1) ? (br1 * __expf(float(gr1 - gc1)) * k11) : 0.0f;
        if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f && fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f))
            bad = true;
        sm.L_mat[r0][hh_sw64_f(r0, c0)] = l00;
        sm.L_mat[r0][hh_sw64_f(r0, c1)] = l01;
        sm.L_mat[r1][hh_sw64_f(r1, c0)] = l10;
        sm.L_mat[r1][hh_sw64_f(r1, c1)] = l11;
    }
}

TESSERA_FN void prep_write_cq(
    const PrepSmem64& sm, float4 (&cq0)[8][32], float2 (&cq1)[8][32],
    u32 qm, u32 nb, u32 cnt, u32 L, u32 lane, u32 g, u32 t,
    const float qk[2][4], bool& bad) {
    u32 r0 = qm + g, r1 = r0 + 8u;
    double gr0 = sm.g_tok[r0], gr1 = sm.g_tok[r1];
    u32 grp = lane & ~3u;
    u32 s0 = grp + (t >> 1u), s1 = s0 + 2u;
    bool odd = (t & 1u) != 0u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 tc0 = sm.tok_step[c0] >> 8u, tc1 = sm.tok_step[c1] >> 8u;
        double gc0 = sm.g_tok[tc0], gc1 = sm.g_tok[tc1];
        float p00 = (r0 < cnt && c0 < L && tc0 <= r0) ? (__expf(float(gr0 - gc0)) * qk[ni][0]) : 0.0f;
        float p01 = (r0 < cnt && c1 < L && tc1 <= r0) ? (__expf(float(gr0 - gc1)) * qk[ni][1]) : 0.0f;
        float p10 = (r1 < cnt && c0 < L && tc0 <= r1) ? (__expf(float(gr1 - gc0)) * qk[ni][2]) : 0.0f;
        float p11 = (r1 < cnt && c1 < L && tc1 <= r1) ? (__expf(float(gr1 - gc1)) * qk[ni][3]) : 0.0f;
        if (!(fabsf(p00) <= 16.0f && fabsf(p01) <= 16.0f &&
              fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) {
            bad = true;
        }
        float a0e = __shfl_sync(0xFFFFFFFFu, p00, s0), a0o = __shfl_sync(0xFFFFFFFFu, p01, s0);
        float a2e = __shfl_sync(0xFFFFFFFFu, p00, s1), a2o = __shfl_sync(0xFFFFFFFFu, p01, s1);
        float qa0 = odd ? a0o : a0e;
        float qa2 = odd ? a2o : a2e;
        u32 step = (nb >> 3u) + ni;
        if (qm == 0u) {
            float a1e = __shfl_sync(0xFFFFFFFFu, p10, s0), a1o = __shfl_sync(0xFFFFFFFFu, p11, s0);
            float a3e = __shfl_sync(0xFFFFFFFFu, p10, s1), a3o = __shfl_sync(0xFFFFFFFFu, p11, s1);
            float qa1 = odd ? a1o : a1e;
            float qa3 = odd ? a3o : a3e;
            cq0[step][lane] = make_float4(qa0, qa1, qa2, qa3);
        } else {
            cq1[step][lane] = make_float2(qa0, qa2);
        }
    }
}

}  // namespace

// Single-CTA chunk scan emitting descriptors and overflow flag.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_SCAN_GROUPS) void cuda_delta_hh_wy_scan(
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    u32* __restrict__ scan_buf,
    u32 seqs, u32 rows, u32 max_toks, u32 max_chunks) {
    TESSERA_PDL();
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;

    __shared__ u32 sm_total;
    __shared__ u32 sm_overflow;
    __shared__ u32 sm_rows[8][HH_MAX_TOKS_CAP];
    if (tid == 0u) {
        sm_total = 0u;
        sm_overflow = 0u;
    }
    __syncthreads();

    u32* seq_head = scan_buf + 4u;
    SlimChunkDesc64* descs = reinterpret_cast<SlimChunkDesc64*>(scan_buf + hh_descs_off(seqs));

    for (u32 seq = warp; seq < seqs; seq += 8u) {
        bool hit = false;
        for (u32 r = lane; r < rows; r += 32u) {
            if (slots[r] == seq) { hit = true; break; }
        }
        if (__any_sync(0xFFFFFFFFu, hit ? 1 : 0) == 0) {
            if (lane == 0u) seq_head[seq] = 0xFFFFFFFFu;
            continue;
        }

        u32 loaded = 0u, prev_pos = 0xFFFFFFFFu, cursor = 0u;
        u32 first_cid = 0xFFFFFFFFu, tail_cid = 0xFFFFFFFFu;

        while (cursor < rows) {
            u32 cnt = 0u, next_cur = rows, action = 0u, dup_r = 0xFFFFFFFFu, new_prev = prev_pos;
            bool fast = false;
            if (max_toks <= rows - cursor) {
                u32 sl = (lane < max_toks) ? slots[cursor + lane] : seq;
                u32 po = (lane < max_toks) ? positions[cursor + lane] : 0u;
                u32 prev_po = __shfl_up_sync(0xFFFFFFFFu, po, 1);
                bool ok = (lane >= max_toks) ||
                    ((sl == seq) &&
                     (lane == 0u ? (loaded == 0u || (po != 0u && po != prev_pos))
                                 : (po != 0u && po != prev_po)));
                if (__all_sync(0xFFFFFFFFu, ok ? 1 : 0)) {
                    u32 po0 = __shfl_sync(0xFFFFFFFFu, po, 0);
                    u32 po_last = __shfl_sync(0xFFFFFFFFu, po, max_toks - 1u);
                    if (lane < max_toks) sm_rows[warp][lane] = cursor + lane;
                    cnt = max_toks;
                    next_cur = cursor + max_toks;
                    action = (loaded == 0u) ? ((po0 == 0u) ? 2u : 1u) : 0u;
                    dup_r = 0xFFFFFFFFu;
                    new_prev = po_last;
                    fast = true;
                }
            }
            if (!fast) {
                if (lane == 0u) {
                    u32 c = 0u, cur = cursor, act = 0u, ld = loaded, pv = prev_pos, dr = 0xFFFFFFFFu;
                    while (cur < rows && c < max_toks) {
                        if (slots[cur] != seq) { cur++; continue; }
                        u32 po = positions[cur];
                        if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
                        else if (po == pv) { if (c > 0u) break; dr = cur; cur++; break; }
                        else if (po == 0u) { if (c > 0u) break; act = 2u; }
                        sm_rows[warp][c++] = cur++;
                        pv = po;
                    }
                    cnt = c; next_cur = cur; action = act; dup_r = dr; new_prev = pv;
                }
                cnt = __shfl_sync(0xFFFFFFFFu, cnt, 0);
                next_cur = __shfl_sync(0xFFFFFFFFu, next_cur, 0);
                action = __shfl_sync(0xFFFFFFFFu, action, 0);
                dup_r = __shfl_sync(0xFFFFFFFFu, dup_r, 0);
                new_prev = __shfl_sync(0xFFFFFFFFu, new_prev, 0);
            }
            __syncwarp();

            if (dup_r == 0xFFFFFFFFu && cnt == 0u) break;

            u32 cid = 0xFFFFFFFFu;
            if (lane == 0u) {
                cid = atomicAdd(&sm_total, 1u);
                if (cid < max_chunks) {
                    if (first_cid == 0xFFFFFFFFu) {
                        first_cid = cid;
                        seq_head[seq] = cid;
                    } else {
                        descs[tail_cid].next_cid = cid;
                    }
                    tail_cid = cid;
                    descs[cid].cnt = cnt;
                    descs[cid].action = action;
                    descs[cid].dup_r = dup_r;
                    descs[cid].next_cid = 0xFFFFFFFFu;
                } else {
                    atomicExch(&sm_overflow, 1u);
                }
            }
            cid = __shfl_sync(0xFFFFFFFFu, cid, 0);
            if (cid >= max_chunks) break;
            if (lane < cnt) descs[cid].row_idx[lane] = sm_rows[warp][lane];
            __syncwarp();

            cursor = next_cur;
            if (dup_r == 0xFFFFFFFFu) {
                loaded = 1u;
                prev_pos = new_prev;
            }
        }
        if (lane == 0u && first_cid == 0xFFFFFFFFu) {
            seq_head[seq] = 0xFFFFFFFFu;
        }
    }

    __syncthreads();
    if (tid == 0u) {
        u32 ov = sm_overflow;
        scan_buf[0] = ov ? 0u : sm_total;
        scan_buf[1] = ov;
        scan_buf[2] = 0u;
        scan_buf[3] = 0u;
    }
}

// Parallel chunk prep emitting FP32 T and C_q tables.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_prep(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ scan_buf,
    SlimChunkPrep64* __restrict__ preps,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 store) {
    TESSERA_PDL();
    u32 cid = blockIdx.x;
    u32 head = blockIdx.y;
    if (cid >= scan_buf[0] || head >= heads) return;

    const SlimChunkDesc64* descs = hh_scan_descs(scan_buf, seqs);
    const SlimChunkDesc64& desc = descs[cid];
    u32 cnt = desc.cnt;
    if (desc.dup_r != 0xFFFFFFFFu || cnt <= 1u) return;

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    bool bf_q = (io & 1u) != 0u, bf_k = (io & 2u) != 0u;
    bool bf_d = (io & 8u) != 0u, bf_b = (io & 16u) != 0u;
    bool k_u4 = bf_k && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_u4 = bf_q && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    u32 kh, gqa_grp, tmp;
    hh_divmod_small(heads, kv_heads, gqa_grp, tmp);
    hh_divmod_small(head, gqa_grp, kh, tmp);
    u32 L = cnt * hh;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;

    __shared__ PrepSmem64 sm;
    if (tid < HH_CHUNK) {
        u32 tk, m;
        hh_divmod_small(tid, hh, tk, m);
        if (tk >= HH_MAX_TOKS_CAP) tk = HH_MAX_TOKS_CAP - 1u;
        sm.tok_step[tid] = (tk << 8u) | m;
    }
    if (tid < cnt) sm.row_idx[tid] = desc.row_idx[tid];
    __syncthreads();

    SlimChunkPrep64& prep = preps[u64(cid) * u64(heads) + u64(head)];
    prep_issue_qk_async(sm.buf_k, sm.buf_q, sm.row_idx, sm.tok_step, q, k, kv_heads, kh, cnt, hh, L, k_u4, q_u4, tid);
    bool bad = prep_scan_decay_rate(sm, decay, rate, heads, head, cnt, hh, L, bf_d, bf_b, warp, lane);
    bad |= prep_finish_qk_bufs(sm.buf_k, sm.buf_q, sm.row_idx, sm.tok_step, q, k, kv_heads, kh, cnt, hh, L, bf_q, bf_k, k_u4, q_u4, tid);
    bad |= !(fabsf(scale) <= 64.0f);
    if (__syncthreads_or(bad ? 1 : 0) != 0) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }

    u32 a_k = hh_smem_addr(&sm.buf_k[0][0]);
    u32 a_q = hh_smem_addr(&sm.buf_q[0][0]);

    {
        u32 qm = (warp >> 2u) << 4u;
        u32 nb = (warp & 3u) << 4u;
        if (qm < cnt && nb < L && nb < (qm + 16u) * hh) {
            float qk[2][4] = {{0.0f}}, dummy[2][4];
            hh_gemm_ab_k128<false, true>(qk, dummy, a_q, 0u, a_k, qm, 0u, nb);
            prep_write_cq(sm, prep.cq0_frag, prep.cq1_frag, qm, nb, cnt, L, lane, g, t, qk, bad);
        }
    }

    if (warp == 2u || warp == 3u) {
        u32 mb0 = (warp == 3u) ? 0u : 32u;
        u32 mb1 = mb0 + 16u;
        float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
        hh_gemm_ab_k128<true, false>(c0, c1, a_k, a_k, a_k, mb0, mb1, 0u);
        prep_write_l_block(sm, mb0, 0u, L, g, t, c0, bad);
        prep_write_l_block(sm, mb1, 0u, L, g, t, c1, bad);
    } else {
        u32 mb = 0u, nb = 0u;
        switch (warp) {
            case 0u: mb = 16u; nb = 16u; break;
            case 1u: mb = 32u; nb = 16u; break;
            case 4u: mb = 48u; nb = 16u; break;
            case 5u: mb = 32u; nb = 32u; break;
            case 6u: mb = 48u; nb = 32u; break;
            default: mb = 48u; nb = 48u; break;
        }
        float c0[2][4] = {{0.0f}}, dummy[2][4];
        hh_gemm_ab_k128<false, false>(c0, dummy, a_k, 0u, a_k, mb, 0u, nb);
        prep_write_l_block(sm, mb, nb, L, g, t, c0, bad);
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }

    hh_invert_64x64(sm.L_mat, L, tid, warp, lane);

#pragma unroll 1
    for (u32 tile = warp; tile < 20u; tile += 8u) {
        u32 wm = (tile < 2u) ? 0u : ((tile < 6u) ? 1u : ((tile < 12u) ? 2u : 3u));
        u32 step = tile - wm * (wm + 1u);
        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u;
        u32 c_lo = (step << 3u) + t, c_hi = c_lo + 4u;
        float v0 = (r0 < L && c_lo <= r0) ? sm.L_mat[r0][hh_sw64_f(r0, c_lo)] : 0.0f;
        float v1 = (r1 < L && c_lo <= r1) ? sm.L_mat[r1][hh_sw64_f(r1, c_lo)] : 0.0f;
        float v2 = (r0 < L && c_hi <= r0) ? sm.L_mat[r0][hh_sw64_f(r0, c_hi)] : 0.0f;
        float v3 = (r1 < L && c_hi <= r1) ? sm.L_mat[r1][hh_sw64_f(r1, c_hi)] : 0.0f;
        if (!(fabsf(v0) <= 16.0f && fabsf(v1) <= 16.0f &&
              fabsf(v2) <= 16.0f && fabsf(v3) <= 16.0f)) {
            bad = true;
        }
        prep.t_frag[tile][lane] = make_float4(v0, v1, v2, v3);
    }

    if (tid < 32u) {
        prep.exp_g[tid] = sm.exp_g[tid];
        prep.exp_last[tid] = sm.exp_last[tid];
    }
    if (tid < HH_CHUNK) prep.beta[tid] = sm.beta[tid];
    int any_bad = __syncthreads_or(bad ? 1 : 0);
    if (tid == 0u) prep.bad = any_bad ? 1u : 0u;
}

#endif
