// Chunkwise WY prefill for multi-Householder GDP.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr u32 CDH_THREADS = 128;
#if !defined(CDH_WY_GROUPS)
#define CDH_WY_GROUPS 4
#endif

namespace {

constexpr u32 HH_DK = 128u;
constexpr u32 HH_VTILE = 32u;
constexpr u32 HH_NT = 4u;
constexpr u32 HH_CHUNK = 32u;
constexpr u32 HH_STRIDE_K = 64u;
constexpr u32 HH_STRIDE_U = 16u;
// Bound RHS so 32-term solves stay below 2^74.
constexpr float HH_LIMIT = 0x1p64f;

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

TESSERA_FN u32 hh_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 hh_sw16(u32 r, u32 cu) { return cu ^ (((r >> 1u) & 3u) << 2u); }
TESSERA_FN u32 hh_sw32(u32 r, u32 c) { return c ^ r; }

struct alignas(16) HhWySmem {
    u32 row_idx[16];
    u32 meta[8];
    float g_tok[16];
    float exp_g[16];
    float exp_last[16];
    float beta[32];
    u32 tok_step[32];  // (tok << 8) | m
    u32 pad_hdr[8];
    u32 cq_bf[16][HH_STRIDE_U];
    float pq_sm[16][HH_VTILE];
    u32 u_hilo[2][HH_VTILE][HH_STRIDE_U];
    u32 buf_k[HH_CHUNK][HH_STRIDE_K];
    union {
        struct {
            u32 buf_q[16][HH_STRIDE_K];
            float L_mat[HH_CHUNK][HH_CHUNK];
            u32 buf_s[2][16][HH_STRIDE_K];
        } p13;
        struct {
            float rhs[HH_CHUNK][HH_VTILE];
            float L_mat[HH_CHUNK][HH_CHUNK];
            u32 l_hi[HH_CHUNK][HH_STRIDE_U];
            u32 l_lo[HH_CHUNK][HH_STRIDE_U];
            u32 rhs_hilo[2][16][HH_STRIDE_U];
        } p45;
        struct {
            u32 kdec_hi[HH_DK][HH_STRIDE_U];
            u32 kdec_lo[HH_DK][HH_STRIDE_U];
        } p67;
        struct {
            float q[HH_DK], k[HH_DK], v[HH_VTILE], pred[4][HH_VTILE], out[4][HH_VTILE];
        } seq;
    } w;
};
static_assert(sizeof(HhWySmem) == 32320u, "HhWySmem size");

TESSERA_FN float hh_reduce_g(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

TESSERA_FN void hh_zero_s(float s_reg[2][HH_NT][4]) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++)
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++)
            s_reg[mi][ni][0] = s_reg[mi][ni][1] = s_reg[mi][ni][2] = s_reg[mi][ni][3] = 0.0f;
}

TESSERA_FN void hh_scale_s(float s_reg[2][HH_NT][4], float factor) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++)
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++) {
            s_reg[mi][ni][0] *= factor; s_reg[mi][ni][1] *= factor;
            s_reg[mi][ni][2] *= factor; s_reg[mi][ni][3] *= factor;
        }
}

TESSERA_FN void hh_load_s(
    float s_reg[2][HH_NT][4], const float* state, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    bool aligned_f2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(state) & 7ull) == 0ull);
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
        u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (aligned_f2 && v_base + vl + 1u < width) {
                float2 f0 = __ldcs(reinterpret_cast<const float2*>(state + r0 + vl));
                float2 f1 = __ldcs(reinterpret_cast<const float2*>(state + r1 + vl));
                s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y;
                s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y;
            } else {
                s_reg[mi][ni][0] = (v_base + vl < width) ? __ldcs(state + r0 + vl) : 0.0f;
                s_reg[mi][ni][1] = (v_base + vl + 1u < width) ? __ldcs(state + r0 + vl + 1u) : 0.0f;
                s_reg[mi][ni][2] = (v_base + vl < width) ? __ldcs(state + r1 + vl) : 0.0f;
                s_reg[mi][ni][3] = (v_base + vl + 1u < width) ? __ldcs(state + r1 + vl + 1u) : 0.0f;
            }
        }
    }
}

TESSERA_FN void hh_store_s(
    const float s_reg[2][HH_NT][4], float* keep, u64 state_base, u32 width, u32 v_base,
    u32 warp, u32 g, u32 t) {
    bool aligned_f2 = ((width & 1u) == 0u) && ((reinterpret_cast<u64>(keep) & 7ull) == 0ull);
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
        u64 r0 = state_base + u64(d0) * u64(width), r1 = state_base + u64(d1) * u64(width);
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (aligned_f2 && v_base + vl + 1u < width) {
                __stcs(reinterpret_cast<float2*>(keep + r0 + vl),
                       make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]));
                __stcs(reinterpret_cast<float2*>(keep + r1 + vl),
                       make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]));
            } else {
                if (v_base + vl < width) __stcs(keep + r0 + vl, s_reg[mi][ni][0]);
                if (v_base + vl + 1u < width) __stcs(keep + r0 + vl + 1u, s_reg[mi][ni][1]);
                if (v_base + vl < width) __stcs(keep + r1 + vl, s_reg[mi][ni][2]);
                if (v_base + vl + 1u < width) __stcs(keep + r1 + vl + 1u, s_reg[mi][ni][3]);
            }
        }
    }
}

// Sequential F32 recurrence for single tokens and unstable chunks.
TESSERA_FN void hh_seq_token(
    HhWySmem& sm, float s_reg[2][HH_NT][4],
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    float* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 hh,
    u32 h, u32 kh, u32 v_base, u32 row, u32 io, u32 tid, u32 warp, u32 g, u32 t) {
    bool bf_q = (io & 1u) != 0u, bf_k = (io & 2u) != 0u, bf_v = (io & 4u) != 0u;
    bool bf_d = (io & 8u) != 0u, bf_b = (io & 16u) != 0u, bf_o = (io & 32u) != 0u;
    u64 rh = u64(row) * u64(heads) + u64(h);
    u64 k_base = (u64(row) * kv_heads + kh) * u64(hh);
    u64 h_base = rh * u64(hh);
    float fade = expf(hh_ld1(decay, rh, bf_d));
    sm.w.seq.q[tid] = hh_ld1(q, (u64(row) * kv_heads + kh) * u64(HH_DK) + u64(tid), bf_q);
    for (u32 step = 0u; step < hh; step++) {
        sm.w.seq.k[tid] = hh_ld1(k, (k_base + u64(step)) * u64(HH_DK) + u64(tid), bf_k);
        if (tid < HH_VTILE) {
            sm.w.seq.v[tid] = (v_base + tid < width)
                ? hh_ld1(v, (h_base + u64(step)) * u64(width) + u64(v_base + tid), bf_v)
                : 0.0f;
        }
        float bv = hh_ld1(rate, h_base + u64(step), bf_b);
        __syncthreads();
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (warp << 5u) + (mi << 4u) + g;
                float k0 = sm.w.seq.k[d0], k1 = sm.w.seq.k[d0 + 8u];
                if (step == 0u) {
                    s_reg[mi][ni][0] *= fade; s_reg[mi][ni][1] *= fade;
                    s_reg[mi][ni][2] *= fade; s_reg[mi][ni][3] *= fade;
                }
                p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0));
                p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
            }
            p0 = hh_reduce_g(p0); p1 = hh_reduce_g(p1);
            if (g == 0u) { sm.w.seq.pred[warp][vl] = p0; sm.w.seq.pred[warp][vl + 1u] = p1; }
        }
        __syncthreads();
        bool last_step = (step + 1u == hh);
#pragma unroll
        for (u32 ni = 0u; ni < HH_NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            float pr0 = sm.w.seq.pred[0][vl] + sm.w.seq.pred[1][vl]
                      + sm.w.seq.pred[2][vl] + sm.w.seq.pred[3][vl];
            float pr1 = sm.w.seq.pred[0][vl + 1u] + sm.w.seq.pred[1][vl + 1u]
                      + sm.w.seq.pred[2][vl + 1u] + sm.w.seq.pred[3][vl + 1u];
            float d0v = bv * (sm.w.seq.v[vl] - pr0);
            float d1v = bv * (sm.w.seq.v[vl + 1u] - pr1);
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (warp << 5u) + (mi << 4u) + g;
                float k0 = sm.w.seq.k[d0], k1 = sm.w.seq.k[d0 + 8u];
                s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]);
                s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
                s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]);
                s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
                if (last_step) {
                    float q0 = sm.w.seq.q[d0], q1 = sm.w.seq.q[d0 + 8u];
                    o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0));
                    o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1));
                }
            }
            if (last_step) {
                o0 = hh_reduce_g(o0); o1 = hh_reduce_g(o1);
                if (g == 0u) { sm.w.seq.out[warp][vl] = o0; sm.w.seq.out[warp][vl + 1u] = o1; }
            }
        }
        __syncthreads();
        if (last_step && tid < HH_VTILE && v_base + tid < width) {
            float ov = sm.w.seq.out[0][tid] + sm.w.seq.out[1][tid]
                     + sm.w.seq.out[2][tid] + sm.w.seq.out[3][tid];
            hh_st1(out, rh * u64(width) + u64(v_base + tid), ov * scale, bf_o);
        }
        __syncthreads();
    }
}


TESSERA_FN u32 hh_pack_bf16(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

TESSERA_FN void hh_pack_hilo(float a, float b, u32& hi, u32& lo) {
    hi = hh_pack_bf16(a, b);
    lo = hh_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u)));
}

TESSERA_FN bool hh_bf16x2_bad(u32 w, u32 lim) {
    return ((w & 0x7FFFu) > lim) || (((w >> 16u) & 0x7FFFu) > lim);
}

TESSERA_FN u32 hh_smem_addr(const void* ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}

TESSERA_FN void hh_ldm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

TESSERA_FN void hh_scan_chunk(
    const u32* slots, const u32* positions, u32 rows, u32 seq, u32 max_toks,
    HhWySmem& sm, u32 cursor, u32 loaded, u32 prev_pos, u32 warp, u32 lane) {
    if (warp == 0u) {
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
                if (lane < max_toks) sm.row_idx[lane] = cursor + lane;
                if (lane == max_toks - 1u) sm.meta[4] = po;
                if (lane == 0u) {
                    sm.meta[0] = max_toks;
                    sm.meta[1] = cursor + max_toks;
                    sm.meta[2] = (loaded == 0u) ? ((po == 0u) ? 2u : 1u) : 0u;
                    sm.meta[3] = 0xFFFFFFFFu;
                }
                fast = true;
            }
        }
        if (!fast && lane == 0u) {
            u32 c = 0u, cur = cursor, act = 0u, ld = loaded, pv = prev_pos, dup_r = 0xFFFFFFFFu;
            while (cur < rows && c < max_toks) {
                if (slots[cur] != seq) { cur++; continue; }
                u32 po = positions[cur];
                if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
                else if (po == pv) { if (c > 0u) break; dup_r = cur; cur++; break; }
                else if (po == 0u) { if (c > 0u) break; act = 2u; }
                sm.row_idx[c++] = cur++;
                pv = po;
            }
            sm.meta[0] = c; sm.meta[1] = cur; sm.meta[2] = act;
            sm.meta[3] = dup_r; sm.meta[4] = pv;
        }
    }
    __syncthreads();
}

TESSERA_FN bool hh_scan_decay_rate(
    HhWySmem& sm, const float* decay, const float* rate, u32 heads, u32 h,
    u32 cnt, u32 hh, u32 L, bool bf_d, bool bf_b, u32 lane) {
    bool bad = false;
    float gv = 0.0f;
    if (lane < cnt) {
        u64 rh = u64(sm.row_idx[lane]) * u64(heads) + u64(h);
        float raw_g = hh_ld1(decay, rh, bf_d);
        if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
        gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
    }
    float sc = gv;
#pragma unroll
    for (u32 off = 1u; off < 16u; off <<= 1u) {
        float up = __shfl_up_sync(0xFFFFFFFFu, sc, off);
        if (lane >= off && lane < 16u) sc += up;
    }
    float g_last = __shfl_sync(0xFFFFFFFFu, sc, cnt - 1u);
    if (lane < 16u) {
        float gt = (lane < cnt) ? sc : 0.0f;
        float eg = (lane < cnt) ? __expf(gt) : 0.0f;
        float el = (lane < cnt) ? __expf(g_last - gt) : 0.0f;
        sm.g_tok[lane] = gt;
        sm.exp_g[lane] = eg;
        sm.exp_last[lane] = el;
        if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f)) bad = true;
    }
    float bv = 0.0f;
    if (lane < L) {
        u32 ts = sm.tok_step[lane], tk = ts >> 8u, m = ts & 255u;
        u64 b_idx = (u64(sm.row_idx[tk]) * u64(heads) + u64(h)) * u64(hh) + u64(m);
        bv = hh_ld1(rate, b_idx, bf_b);
        if (!(fabsf(bv) <= 16.0f)) bad = true;
    }
    sm.beta[lane] = bv;
    return bad;
}

TESSERA_FN bool hh_load_qk(
    HhWySmem& sm, const float* q, const float* k, u32 kv_heads, u32 kh,
    u32 cnt, u32 hh, u32 L, bool bf_q, bool bf_k, u32 tid) {
    bool bad = false;
    constexpr u32 KLIM = 0x4280u;  // 64.0f in BF16
    bool k_u4 = bf_k && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_u4 = bf_q && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);
    if (k_u4) {
        const uint4* kp4 = reinterpret_cast<const uint4*>(k);
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 7u), u = lin >> 4u, c4 = lin & 15u;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (u < L) {
                u32 ts = sm.tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 idx4 = ((u64(sm.row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 16ull + u64(c4);
                kv = __ldg(kp4 + idx4);
                if (hh_bf16x2_bad(kv.x, KLIM) || hh_bf16x2_bad(kv.y, KLIM) ||
                    hh_bf16x2_bad(kv.z, KLIM) || hh_bf16x2_bad(kv.w, KLIM)) bad = true;
            }
            u32 sw = (c4 ^ (u & 7u)) << 2u;
            *reinterpret_cast<uint4*>(&sm.buf_k[u][sw]) = kv;
        }
    } else {
#pragma unroll 1
        for (u32 it = 0u; it < 16u; it++) {
            u32 lin = tid + (it << 7u), u = lin >> 6u, cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f);
            if (u < L) {
                u32 ts = sm.tok_step[u], tk = ts >> 8u, m = ts & 255u;
                u64 off = ((u64(sm.row_idx[tk]) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 128ull + u64(cu << 1u);
                kv = hh_ld2(k, off, bf_k);
                if (!(fabsf(kv.x) <= 64.0f && fabsf(kv.y) <= 64.0f)) bad = true;
            }
            sm.buf_k[u][hh_sw64(u, cu)] = hh_pack_bf16(kv.x, kv.y);
        }
    }
    if (q_u4) {
        const uint4* qp4 = reinterpret_cast<const uint4*>(q);
#pragma unroll 1
        for (u32 it = 0u; it < 2u; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 4u, c4 = lin & 15u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt) {
                u64 idx4 = (u64(sm.row_idx[r]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                qv = __ldg(qp4 + idx4);
                bad |= hh_bf16x2_bad(qv.x, KLIM) || hh_bf16x2_bad(qv.y, KLIM) ||
                       hh_bf16x2_bad(qv.z, KLIM) || hh_bf16x2_bad(qv.w, KLIM);
            }
            u32 sw = (c4 ^ (r & 7u)) << 2u;
            *reinterpret_cast<uint4*>(&sm.w.p13.buf_q[r][sw]) = qv;
        }
    } else {
#pragma unroll 1
        for (u32 it = 0u; it < 8u; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 6u, cu = lin & 63u;
            float2 qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 off = (u64(sm.row_idx[r]) * u64(kv_heads) + u64(kh)) * 128ull + u64(cu << 1u);
                qv = hh_ld2(q, off, bf_q);
                bad |= !(fabsf(qv.x) <= 64.0f && fabsf(qv.y) <= 64.0f);
            }
            sm.w.p13.buf_q[r][hh_sw64(r, cu)] = hh_pack_bf16(qv.x, qv.y);
        }
    }
    return bad;
}

TESSERA_FN void hh_pack_s0_hilo(
    u32 dst[2][16][HH_STRIDE_K], const float s_reg[2][HH_NT][4], u32 n_off,
    u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++)
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                u32 col0 = (ni << 3u) + (t << 1u), col1 = col0 + 1u;
                u32 base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
                float a = s_reg[mi][n_off + ni][half << 1u];
                float b = s_reg[mi][n_off + ni][(half << 1u) + 1u];
                float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                float pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
                if ((g & 1u) == 0u) {
                    u32 cu = base_cu + (half << 2u), hi0, lo0, hi1, lo1;
                    u32 sw0 = hh_sw64(col0, cu), sw1 = hh_sw64(col1, cu);
                    hh_pack_hilo(a, pa, hi0, lo0);
                    hh_pack_hilo(b, pb, hi1, lo1);
                    dst[0][col0][sw0] = hi0; dst[1][col0][sw0] = lo0;
                    dst[0][col1][sw1] = hi1; dst[1][col1][sw1] = lo1;
                }
            }
}

template <bool DUAL>
TESSERA_FN void hh_gemm_ab_k128(
    float c0[2][4], float c1[2][4], u32 a0, u32 a1, u32 b_base, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar = mb + (lane & 15u), br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 r0 = a0 + (ar << 8u), r1 = a1 + (ar << 8u), rb = b_base + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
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

template <bool DO_Q>
TESSERA_FN void hh_gemm_kq_s_k128(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s0, u32 a_s1, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar = mb + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u);
    u32 bs0_row = a_s0 + (br << 8u), bs1_row = a_s1 + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 2
    for (u32 step = 0u; step < 8u; step++) {
        u32 b0[2], b1[2], ka[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm2(b0, bs0_row + b_off);
        hh_ldm2(b1, bs1_row + b_off);
        hh_ldm4(ka, ak_row + a_off);
        hh_mma(pk, ka, b0);
        hh_mma(pk, ka, b1);
        if constexpr (DO_Q) {
            u32 qa[4];
            hh_ldm4(qa, aq_row + a_off);
            hh_mma(pq, qa, b0);
            hh_mma(pq, qa, b1);
        }
    }
}

template <bool HILO_A>
TESSERA_FN void hh_gemm_32_tc(
    float acc[4], u32 a0, u32 a1, u32 b0, u32 b1, u32 wm, u32 wn, u32 lane, u32 k_steps) {
    u32 ar = (wm << 4u) + (lane & 15u), br = (wn << 3u) + (lane & 7u);
    u32 a_sw = (ar >> 1u) & 3u, b_sw = (br >> 1u) & 3u;
    u32 ac = lane >> 4u, bc = (lane >> 3u) & 1u;
    u32 ra0 = a0 + (ar << 6u), ra1 = a1 + (ar << 6u);
    u32 rb0 = b0 + (br << 6u), rb1 = b1 + (br << 6u);
#pragma unroll 1
    for (u32 st = 0u; st < k_steps; st++) {
        u32 a_off = (((st << 1u) | ac) ^ a_sw) << 4u;
        u32 b_off = (((st << 1u) | bc) ^ b_sw) << 4u;
        u32 fa0[4], fb0[2], fb1[2];
        hh_ldm4(fa0, ra0 + a_off);
        hh_ldm2(fb0, rb0 + b_off);
        hh_ldm2(fb1, rb1 + b_off);
        hh_mma(acc, fa0, fb0);
        hh_mma(acc, fa0, fb1);
        if constexpr (HILO_A) {
            u32 fa1[4];
            hh_ldm4(fa1, ra1 + a_off);
            hh_mma(acc, fa1, fb0);
        }
    }
}

TESSERA_FN void hh_gemm_state_upd(
    float s_reg[2][HH_NT][4], u32 a_kd0, u32 a_kd1, u32 a_u0, u32 a_u1, u32 warp, u32 k_steps) {
    u32 lane = threadIdx.x & 31u;
    u32 br = ((lane >> 4u) << 3u) | (lane & 7u), b_sw = (br >> 1u) & 3u;
    u32 a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    u32 ar0 = (warp << 5u) + (lane & 15u), a_sw = (ar0 >> 1u) & 3u;
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
#pragma unroll
        for (u32 vh = 0u; vh < 2u; vh++) {
            u32 row_b = (vh << 4u) + br, ni = vh << 1u;
            u32 u0[4], u1[4];
            hh_ldm4(u0, a_u0 + (row_b << 6u) + b_off);
            hh_ldm4(u1, a_u1 + (row_b << 6u) + b_off);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 ar = ar0 + (mi << 4u), r_off = ar << 6u;
                u32 kd[4];
                hh_ldm4(kd, a_kd0 + r_off + a_off);
                hh_mma(s_reg[mi][ni], kd, u0);
                hh_mma(s_reg[mi][ni + 1u], kd, u0 + 2u);
                hh_mma(s_reg[mi][ni], kd, u1);
                hh_mma(s_reg[mi][ni + 1u], kd, u1 + 2u);
                hh_ldm4(kd, a_kd1 + r_off + a_off);
                hh_mma(s_reg[mi][ni], kd, u0);
                hh_mma(s_reg[mi][ni + 1u], kd, u0 + 2u);
            }
        }
    }
}

TESSERA_FN void hh_invert_32x32(
    float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    // Broadcast each coefficient before overwriting its row.
    const u32 base = warp * 8u;
    if (base < cnt && lane < 8u) {
        const u32 col = base + lane;
#pragma unroll 1
        for (u32 row = base; row < base + 8u; ++row) {
            float a = L[row][hh_sw32(row, col)];
            float sum = a;
            for (u32 k = base + 1u; k < row; ++k) {
                float coef = __shfl_sync(0xffu, a, k - base);
                if (k > col) sum = fmaf(coef, L[k][hh_sw32(k, col)], sum);
            }
            if (col <= row) L[row][hh_sw32(row, col)] = col == row ? 1.0f : -sum;
            __syncwarp(0xffu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return;
    {
        u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u;
        u32 rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
        if (p == 0u || cnt > 16u) {
            float z = 0.0f;
            for (u32 kk = 0u; kk <= lr; kk++)
                z = fmaf(L[rb + lr][hh_sw32(rb + lr, rb + kk)], L[rb + kk][hh_sw32(rb + kk, cb + lc)], z);
            L[cb + lr][hh_sw32(cb + lr, rb + lc)] = -z;
        }
        __syncthreads();
        if (p == 0u || cnt > 16u) {
            float tv = 0.0f;
            for (u32 kk = lc; kk < 8u; kk++)
                tv = fmaf(L[cb + lr][hh_sw32(cb + lr, rb + kk)], L[cb + kk][hh_sw32(cb + kk, cb + lc)], tv);
            L[rb + lr][hh_sw32(rb + lr, cb + lc)] = tv;
        }
    }
    __syncthreads();
    if (cnt <= 16u) return;
    {
        u32 lr = tid >> 3u, lc0 = (tid & 7u) << 1u;
        float z0 = 0.0f, z1 = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            float a = L[16u + lr][hh_sw32(16u + lr, 16u + kk)];
            z0 = fmaf(a, L[16u + kk][hh_sw32(16u + kk, lc0)], z0);
            z1 = fmaf(a, L[16u + kk][hh_sw32(16u + kk, lc0 + 1u)], z1);
        }
        L[lr][hh_sw32(lr, 16u + lc0)] = -z0;
        L[lr][hh_sw32(lr, 16u + lc0 + 1u)] = -z1;
        __syncthreads();
        u32 lc = tid & 15u, lr0 = (tid >> 4u) << 1u;
        float t0 = 0.0f, t1 = 0.0f;
        for (u32 kk = lc; kk < 16u; kk++) {
            float b = L[kk][hh_sw32(kk, lc)];
            t0 = fmaf(L[lr0][hh_sw32(lr0, 16u + kk)], b, t0);
            t1 = fmaf(L[lr0 + 1u][hh_sw32(lr0 + 1u, 16u + kk)], b, t1);
        }
        L[16u + lr0][hh_sw32(16u + lr0, lc)] = t0;
        L[16u + lr0 + 1u][hh_sw32(16u + lr0 + 1u, lc)] = t1;
    }
    __syncthreads();
}

TESSERA_FN void hh_write_l_pair(
    HhWySmem& sm, u32 r0, u32 r1, u32 c0, u32 c1, u32 L,
    float gr0, float gr1, float br0, float br1,
    float k00, float k01, float k10, float k11, bool& bad) {
    float gc0 = sm.g_tok[sm.tok_step[c0] >> 8u];
    float gc1 = sm.g_tok[sm.tok_step[c1] >> 8u];
    if (r0 < L && ((c0 == r0 && !(br0 * k00 >= -1.0f && br0 * k00 <= 2.5f)) ||
                   (c1 == r0 && !(br0 * k01 >= -1.0f && br0 * k01 <= 2.5f)))) bad = true;
    if (r1 < L && ((c0 == r1 && !(br1 * k10 >= -1.0f && br1 * k10 <= 2.5f)) ||
                   (c1 == r1 && !(br1 * k11 >= -1.0f && br1 * k11 <= 2.5f)))) bad = true;
    float l00 = (r0 < L && c0 < r0) ? (br0 * __expf(gr0 - gc0) * k00) : 0.0f;
    float l01 = (r0 < L && c1 < r0) ? (br0 * __expf(gr0 - gc1) * k01) : 0.0f;
    float l10 = (r1 < L && c0 < r1) ? (br1 * __expf(gr1 - gc0) * k10) : 0.0f;
    float l11 = (r1 < L && c1 < r1) ? (br1 * __expf(gr1 - gc1) * k11) : 0.0f;
    if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f && fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f))
        bad = true;
    sm.w.p13.L_mat[r0][hh_sw32(r0, c0)] = l00;
    sm.w.p13.L_mat[r0][hh_sw32(r0, c1)] = l01;
    sm.w.p13.L_mat[r1][hh_sw32(r1, c0)] = l10;
    sm.w.p13.L_mat[r1][hh_sw32(r1, c1)] = l11;
}

TESSERA_FN void hh_write_cq_pair(
    HhWySmem& sm, u32 r0, u32 r1, u32 c0, u32 c1, u32 cnt, u32 L,
    float gr0, float gr1, float q00, float q01, float q10, float q11) {
    u32 tc0 = sm.tok_step[c0] >> 8u, tc1 = sm.tok_step[c1] >> 8u;
    float gc0 = sm.g_tok[tc0], gc1 = sm.g_tok[tc1];
    float p00 = (r0 < cnt && c0 < L && tc0 <= r0) ? (__expf(gr0 - gc0) * q00) : 0.0f;
    float p01 = (r0 < cnt && c1 < L && tc1 <= r0) ? (__expf(gr0 - gc1) * q01) : 0.0f;
    float p10 = (r1 < cnt && c0 < L && tc0 <= r1) ? (__expf(gr1 - gc0) * q10) : 0.0f;
    float p11 = (r1 < cnt && c1 < L && tc1 <= r1) ? (__expf(gr1 - gc1) * q11) : 0.0f;
    u32 ap = c0 >> 1u;
    sm.cq_bf[r0][hh_sw16(r0, ap)] = hh_pack_bf16(p00, p01);
    sm.cq_bf[r1][hh_sw16(r1, ap)] = hh_pack_bf16(p10, p11);
}


}  // namespace

extern "C" __global__ __launch_bounds__(CDH_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    TESSERA_PDL();
    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    u32 col_tiles = u32((u64(width) + HH_VTILE - 1u) / HH_VTILE);
    u32 col_tile = blockIdx.x % col_tiles, pair = blockIdx.x / col_tiles;
    u32 seq = pair / heads, head = pair % heads, v_base = col_tile * HH_VTILE;
    if (seq >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x;
    {
        bool hit = false;
        for (u64 r = tid; r < rows; r += CDH_THREADS) {
            if (slots[r] == seq) { hit = true; break; }
        }
        if (__syncthreads_or(hit ? 1 : 0) == 0) return;
    }

    __shared__ HhWySmem sm;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 1u, wn = warp & 1u;
    u32 kh = head / (heads / kv_heads);
    u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base);
    bool bf_q = ((io & 1u) != 0u), bf_k = ((io & 2u) != 0u);
    bool bf_v = ((io & 4u) != 0u), bf_d = ((io & 8u) != 0u);
    bool bf_b = ((io & 16u) != 0u), bf_o = ((io & 32u) != 0u);

    u32 max_toks = HH_CHUNK / hh;
    if (tid < HH_CHUNK) {
        u32 tk = tid / hh;
        u32 m = tid % hh;
        sm.tok_step[tid] = (tk << 8u) | m;
    }
    __syncthreads();

    float s_reg[2][HH_NT][4];
    hh_zero_s(s_reg);
    u32 loaded = 0u, prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu, cursor = 0u;

    while (cursor < rows) {
        hh_scan_chunk(slots, positions, rows, seq, max_toks, sm, cursor, loaded, prev_pos, warp, lane);
        u32 cnt = sm.meta[0], next_cur = sm.meta[1], action = sm.meta[2];
        u32 dup_r = sm.meta[3], new_prev = sm.meta[4];
        if (dup_r != 0xFFFFFFFFu) {
            if (tid < HH_VTILE && v_base + tid < width) {
                u64 dst_o = (u64(dup_r) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid);
                u64 src_o = (prev_row != 0xFFFFFFFFu)
                    ? ((u64(prev_row) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid))
                    : 0ull;
                hh_copy_row(out, dst_o, src_o, prev_row != 0xFFFFFFFFu, bf_o);
            }
            __syncthreads();
            cursor = next_cur;
            continue;
        }
        if (cnt == 0u) break;
        loaded = 1u; prev_pos = new_prev; prev_row = sm.row_idx[cnt - 1u]; cursor = next_cur;
        if (action == 2u) hh_zero_s(s_reg);
        else if (action == 1u) hh_load_s(s_reg, state, state_base, width, v_base, warp, g, t);
        __syncthreads();

        u32 L = cnt * hh;
        bool use_seq = cnt <= 1u;
        bool bad = false;
        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u;
        u32 a_k = hh_smem_addr(&sm.buf_k[0][0]);
        u32 a_q = hh_smem_addr(&sm.w.p13.buf_q[0][0]);

        if (!use_seq) {
            bad = (warp == 0u) && hh_scan_decay_rate(sm, decay, rate, heads, head, cnt, hh, L, bf_d, bf_b, lane);
            bad |= hh_load_qk(sm, q, k, kv_heads, kh, cnt, hh, L, bf_q, bf_k, tid);
            bad |= !(fabsf(scale) <= 64.0f);
#pragma unroll
            for (u32 i = 0; i < 2u * HH_NT * 4u; ++i)
                bad |= !(fabsf(s_reg[i / (4u * HH_NT)][(i >> 2u) % HH_NT][i & 3u]) <= HH_LIMIT);
            hh_pack_s0_hilo(sm.w.p13.buf_s, s_reg, 0u, warp, g, t);
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            // Form the triangular and causal products.
            if (wm == 0u && wn == 0u) {
                float kk[2][4] = {{0.0f}}, qk[2][4] = {{0.0f}};
                hh_gemm_ab_k128<true>(kk, qk, a_k, a_q, a_k, 0u, 0u);
                float gr0_k = sm.g_tok[sm.tok_step[r0] >> 8u], gr1_k = sm.g_tok[sm.tok_step[r1] >> 8u];
                float br0 = sm.beta[r0], br1 = sm.beta[r1];
                float gr0_q = sm.g_tok[r0], gr1_q = sm.g_tok[r1];
#pragma unroll
                for (u32 ni = 0u; ni < 2u; ni++) {
                    u32 c0 = (ni << 3u) + (t << 1u), c1 = c0 + 1u;
                    hh_write_l_pair(sm, r0, r1, c0, c1, L, gr0_k, gr1_k, br0, br1,
                                    kk[ni][0], kk[ni][1], kk[ni][2], kk[ni][3], bad);
                    hh_write_cq_pair(sm, r0, r1, c0, c1, cnt, L, gr0_q, gr1_q,
                                     qk[ni][0], qk[ni][1], qk[ni][2], qk[ni][3]);
                }
            } else if (wm == 0u && wn == 1u) {
                float qk[2][4] = {{0.0f}}, dummy[2][4];
                hh_gemm_ab_k128<false>(qk, dummy, a_q, 0u, a_k, 0u, 16u);
                float gr0_q = sm.g_tok[r0], gr1_q = sm.g_tok[r1];
#pragma unroll
                for (u32 ni = 0u; ni < 2u; ni++) {
                    u32 c0 = 16u + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
                    hh_write_cq_pair(sm, r0, r1, c0, c1, cnt, L, gr0_q, gr1_q,
                                     qk[ni][0], qk[ni][1], qk[ni][2], qk[ni][3]);
                }
            } else {
                float kk[2][4] = {{0.0f}}, dummy[2][4];
                hh_gemm_ab_k128<false>(kk, dummy, a_k, 0u, a_k, 16u, wn << 4u);
                float gr0_k = sm.g_tok[sm.tok_step[r0] >> 8u], gr1_k = sm.g_tok[sm.tok_step[r1] >> 8u];
                float br0 = sm.beta[r0], br1 = sm.beta[r1];
#pragma unroll
                for (u32 ni = 0u; ni < 2u; ni++) {
                    u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
                    hh_write_l_pair(sm, r0, r1, c0, c1, L, gr0_k, gr1_k, br0, br1,
                                    kk[ni][0], kk[ni][1], kk[ni][2], kk[ni][3], bad);
                }
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            // Project the initial state onto keys and queries.
            u32 a_s0 = hh_smem_addr(&sm.w.p13.buf_s[0][0][0]);
            u32 a_s1 = hh_smem_addr(&sm.w.p13.buf_s[1][0][0]);
            float pk[2][4] = {{0.0f}};
            {
                float pq[4] = {0.0f};
                if (wm == 0u) hh_gemm_kq_s_k128<true>(pk[0], pq, a_k, a_q, a_s0, a_s1, 0u, wn << 3u);
                else hh_gemm_kq_s_k128<false>(pk[0], pq, a_k, 0u, a_s0, a_s1, 16u, wn << 3u);
                if (wm == 0u) {
                    float e0 = sm.exp_g[r0], e1 = sm.exp_g[r1];
                    u32 vc = (wn << 3u) + (t << 1u);
                    sm.pq_sm[r0][vc] = e0 * pq[0]; sm.pq_sm[r0][vc + 1u] = e0 * pq[1];
                    sm.pq_sm[r1][vc] = e1 * pq[2]; sm.pq_sm[r1][vc + 1u] = e1 * pq[3];
                }
            }
            __syncthreads();
            hh_pack_s0_hilo(sm.w.p13.buf_s, s_reg, 2u, warp, g, t);
            __syncthreads();
            {
                float pq[4] = {0.0f};
                if (wm == 0u) hh_gemm_kq_s_k128<true>(pk[1], pq, a_k, a_q, a_s0, a_s1, 0u, wn << 3u);
                else hh_gemm_kq_s_k128<false>(pk[1], pq, a_k, 0u, a_s0, a_s1, 16u, wn << 3u);
                if (wm == 0u) {
                    float e0 = sm.exp_g[r0], e1 = sm.exp_g[r1];
                    u32 vc = 16u + (wn << 3u) + (t << 1u);
                    sm.pq_sm[r0][vc] = e0 * pq[0]; sm.pq_sm[r0][vc + 1u] = e0 * pq[1];
                    sm.pq_sm[r1][vc] = e1 * pq[2]; sm.pq_sm[r1][vc + 1u] = e1 * pq[3];
                }
            }
            __syncthreads();

            {
                u32 ts0 = sm.tok_step[r0], tk0 = ts0 >> 8u, m0 = ts0 & 255u;
                u32 ts1 = sm.tok_step[r1], tk1 = ts1 >> 8u, m1 = ts1 & 255u;
                float br0 = sm.beta[r0], eg0 = sm.exp_g[tk0];
                float br1 = sm.beta[r1], eg1 = sm.exp_g[tk1];
                u64 v_row0 = (r0 < L) ? (((u64(sm.row_idx[tk0]) * u64(heads) + u64(head)) * u64(hh) + u64(m0)) * u64(width)) : 0ull;
                u64 v_row1 = (r1 < L) ? (((u64(sm.row_idx[tk1]) * u64(heads) + u64(head)) * u64(hh) + u64(m1)) * u64(width)) : 0ull;
#pragma unroll
                for (u32 vh = 0u; vh < 2u; vh++) {
                    u32 vc = (vh << 4u) + (wn << 3u) + (t << 1u);
                    if (r0 < L && v_base + vc + 1u < width) {
                        float2 vv = hh_ld2(v, v_row0 + u64(v_base + vc), bf_v);
                        sm.w.p45.rhs[r0][vc] = br0 * (vv.x - eg0 * pk[vh][0]);
                        sm.w.p45.rhs[r0][vc + 1u] = br0 * (vv.y - eg0 * pk[vh][1]);
                    } else {
                        sm.w.p45.rhs[r0][vc] = (r0 < L && v_base + vc < width)
                            ? br0 * (hh_ld1(v, v_row0 + u64(v_base + vc), bf_v) - eg0 * pk[vh][0]) : 0.0f;
                        sm.w.p45.rhs[r0][vc + 1u] = 0.0f;
                    }
                    if (r1 < L && v_base + vc + 1u < width) {
                        float2 vv = hh_ld2(v, v_row1 + u64(v_base + vc), bf_v);
                        sm.w.p45.rhs[r1][vc] = br1 * (vv.x - eg1 * pk[vh][2]);
                        sm.w.p45.rhs[r1][vc + 1u] = br1 * (vv.y - eg1 * pk[vh][3]);
                    } else {
                        sm.w.p45.rhs[r1][vc] = (r1 < L && v_base + vc < width)
                            ? br1 * (hh_ld1(v, v_row1 + u64(v_base + vc), bf_v) - eg1 * pk[vh][2]) : 0.0f;
                        sm.w.p45.rhs[r1][vc + 1u] = 0.0f;
                    }
                }
            }
            __syncthreads();
            hh_invert_32x32(sm.w.p45.L_mat, L, tid, warp, lane);
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 lin = tid + (it << 7u), r = lin >> 4u, ap = lin & 15u;
                u32 a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = hh_sw16(r, ap);
                float l0 = (r < L && a0 <= r) ? sm.w.p45.L_mat[r][hh_sw32(r, a0)] : 0.0f;
                float l1 = (r < L && a1 <= r) ? sm.w.p45.L_mat[r][hh_sw32(r, a1)] : 0.0f;
                if (!(fabsf(l0) <= 16.0f && fabsf(l1) <= 16.0f)) bad = true;
                bad |= !(fabsf(sm.w.p45.rhs[r][a0]) <= HH_LIMIT && fabsf(sm.w.p45.rhs[r][a1]) <= HH_LIMIT);
                hh_pack_hilo(l0, l1, hi, lo);
                sm.w.p45.l_hi[r][sw] = hi;
                sm.w.p45.l_lo[r][sw] = lo;
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (use_seq) {
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token(sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                             width, hh, head, kh, v_base, sm.row_idx[step], io, tid, warp, g, t);
            }
            continue;
        }
        u32 ks_l = (L <= 16u) ? 1u : 2u;
        u32 a_l0 = hh_smem_addr(&sm.w.p45.l_hi[0][0]);
        u32 a_l1 = hh_smem_addr(&sm.w.p45.l_lo[0][0]);
        u32 a_r0 = hh_smem_addr(&sm.w.p45.rhs_hilo[0][0][0]);
        u32 a_r1 = hh_smem_addr(&sm.w.p45.rhs_hilo[1][0][0]);
#pragma unroll 1
        for (u32 vh = 0u; vh < 2u; vh++) {
            u32 v_sub = vh << 4u;
#pragma unroll 1
            for (u32 it = 0u; it < 2u; it++) {
                u32 lin = tid + (it << 7u), j = lin >> 4u, ap = lin & 15u;
                u32 a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = hh_sw16(j, ap);
                float v0 = (a0 < L) ? sm.w.p45.rhs[a0][v_sub + j] : 0.0f;
                float v1 = (a1 < L) ? sm.w.p45.rhs[a1][v_sub + j] : 0.0f;
                hh_pack_hilo(v0, v1, hi, lo);
                sm.w.p45.rhs_hilo[0][j][sw] = hi;
                sm.w.p45.rhs_hilo[1][j][sw] = lo;
            }
            __syncthreads();
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (wm == 0u || L > 16u) {
                hh_gemm_32_tc<true>(u_acc, a_l0, a_l1, a_r0, a_r1, wm, wn, lane,
                                    (wm == 0u) ? 1u : ks_l);
            }
            float v0 = (r0 < L) ? u_acc[0] : 0.0f, v1 = (r0 < L) ? u_acc[1] : 0.0f;
            float v2 = (r1 < L) ? u_acc[2] : 0.0f, v3 = (r1 < L) ? u_acc[3] : 0.0f;
            float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
            float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
            float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
            if ((g & 1u) == 0u) {
                u32 cu0 = ((wm << 4u) + g) >> 1u, cu1 = cu0 + 4u;
                u32 c0 = v_sub + (wn << 3u) + (t << 1u), c1 = c0 + 1u;
                u32 hi, lo;
                u32 sw00 = hh_sw16(c0, cu0), sw10 = hh_sw16(c1, cu0);
                u32 sw01 = hh_sw16(c0, cu1), sw11 = hh_sw16(c1, cu1);
                hh_pack_hilo(v0, p0, hi, lo); sm.u_hilo[0][c0][sw00] = hi; sm.u_hilo[1][c0][sw00] = lo;
                hh_pack_hilo(v1, p1, hi, lo); sm.u_hilo[0][c1][sw10] = hi; sm.u_hilo[1][c1][sw10] = lo;
                hh_pack_hilo(v2, p2, hi, lo); sm.u_hilo[0][c0][sw01] = hi; sm.u_hilo[1][c0][sw01] = lo;
                hh_pack_hilo(v3, p3, hi, lo); sm.u_hilo[0][c1][sw11] = hi; sm.u_hilo[1][c1][sw11] = lo;
            }
            __syncthreads();
        }
        u32 a_cq = hh_smem_addr(&sm.cq_bf[0][0]);
        u32 a_u0 = hh_smem_addr(&sm.u_hilo[0][0][0]);
        u32 a_u1 = hh_smem_addr(&sm.u_hilo[1][0][0]);
        {
            u32 vc = (warp << 3u) + (t << 1u);
            float oa[4] = {
                sm.pq_sm[g][vc], sm.pq_sm[g][vc + 1u],
                sm.pq_sm[g + 8u][vc], sm.pq_sm[g + 8u][vc + 1u]
            };
            hh_gemm_32_tc<false>(oa, a_cq, 0u, a_u0, a_u1, 0u, warp, lane, ks_l);
            if (g < cnt && v_base + vc < width) {
                u64 o_off = (u64(sm.row_idx[g]) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc);
                hh_st2(out, o_off, oa[0] * scale, oa[1] * scale, bf_o);
            }
            if (g + 8u < cnt && v_base + vc < width) {
                u64 o_off = (u64(sm.row_idx[g + 8u]) * u64(heads) + u64(head)) * u64(width) + u64(v_base + vc);
                hh_st2(out, o_off, oa[2] * scale, oa[3] * scale, bf_o);
            }
        }

#pragma unroll 1
        for (u32 it = 0u; it < 8u; it++) {
            u32 lin = tid + (it << 7u), dp = lin >> 4u, tp = lin & 15u;
            u32 d0 = dp << 1u, u0 = tp << 1u, u1 = u0 + 1u;
            u32 pk0 = (u0 < L) ? sm.buf_k[u0][hh_sw64(u0, dp)] : 0u;
            u32 pk1 = (u1 < L) ? sm.buf_k[u1][hh_sw64(u1, dp)] : 0u;
            float s0 = (u0 < L) ? sm.exp_last[sm.tok_step[u0] >> 8u] : 0.0f;
            float s1 = (u1 < L) ? sm.exp_last[sm.tok_step[u1] >> 8u] : 0.0f;
            float a0 = prim::from_bf16(u16(pk0)) * s0, b0 = prim::from_bf16(u16(pk1)) * s1;
            float a1 = prim::from_bf16(u16(pk0 >> 16u)) * s0, b1 = prim::from_bf16(u16(pk1 >> 16u)) * s1;
            u32 hi0, lo0, hi1, lo1;
            u32 sw0 = hh_sw16(d0, tp), sw1 = hh_sw16(d0 + 1u, tp);
            hh_pack_hilo(a0, b0, hi0, lo0);
            hh_pack_hilo(a1, b1, hi1, lo1);
            sm.w.p67.kdec_hi[d0][sw0] = hi0; sm.w.p67.kdec_lo[d0][sw0] = lo0;
            sm.w.p67.kdec_hi[d0 + 1u][sw1] = hi1; sm.w.p67.kdec_lo[d0 + 1u][sw1] = lo1;
        }
        __syncthreads();
        hh_scale_s(s_reg, sm.exp_g[cnt - 1u]);
        u32 a_kd0 = hh_smem_addr(&sm.w.p67.kdec_hi[0][0]);
        u32 a_kd1 = hh_smem_addr(&sm.w.p67.kdec_lo[0][0]);
        hh_gemm_state_upd(s_reg, a_kd0, a_kd1, a_u0, a_u1, warp, ks_l);
        __syncthreads();
    }

    if (loaded) hh_store_s(s_reg, keep, state_base, width, v_base, warp, g, t);
}
#endif
