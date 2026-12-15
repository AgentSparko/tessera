// Single-pass causal-WY lazy KDA commit and peek kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef LKDA_THREADS
#define LKDA_THREADS 128u
#endif
#ifndef LKDA_MIN_BLOCKS
#define LKDA_MIN_BLOCKS 2u
#endif

namespace {

constexpr u32 LKDA_DK = 128u;
constexpr u32 LKDA_VTILE = 16u;
constexpr u32 LKDA_MAX_M = 32u;
constexpr u32 LKDA_NONE = 255u;
constexpr u32 LKDA_SCRATCH = LKDA_DK * LKDA_VTILE;
static_assert(LKDA_SCRATCH == 2u * LKDA_MAX_M * LKDA_MAX_M, "scratch size");

struct alignas(16) LkdaSmem {
    float c_cum[LKDA_MAX_M][LKDA_DK];
    float k_buf[LKDA_MAX_M][LKDA_DK];
    float c_sol[LKDA_MAX_M][LKDA_VTILE];
    float h_q[LKDA_MAX_M][LKDA_VTILE];
    float scratch[LKDA_SCRATCH];
    float red_k[8][LKDA_VTILE];
    float red_q[8][LKDA_VTILE];
    float tmp_q[LKDA_DK];
    float beta[LKDA_MAX_M];
    u32 anc_mask[LKDA_MAX_M];
    u8 eff_par[LKDA_MAX_M];
    u8 zero_rt[LKDA_MAX_M];
    u8 dup_src[LKDA_MAX_M];
    u8 eff_acc[LKDA_MAX_M];
    u32 active;
    u32 k_eff;
    u32 has_rst;
    u32 bad_acc;
};
static_assert(sizeof(LkdaSmem) <= 49152u, "LkdaSmem exceeds 48 KB");

TESSERA_FN float lkda_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }

TESSERA_FN u16 lkda_f2bf16(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

template <bool HAS_BF16>
TESSERA_FN float lkda_ld(const void* p, u64 idx, bool bf16) {
    if constexpr (HAS_BF16) {
        if (bf16) return lkda_bf162f(static_cast<const u16*>(p)[idx]);
    }
    return static_cast<const float*>(p)[idx];
}

template <bool HAS_BF16>
TESSERA_FN void lkda_st(void* p, u64 idx, float v, bool bf16) {
    if constexpr (HAS_BF16) {
        if (bf16) {
            static_cast<u16*>(p)[idx] = lkda_f2bf16(v);
            return;
        }
    }
    static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float lkda_ld_state(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    float v;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
    return v;
#else
    return *p;
#endif
}

TESSERA_FN bool lkda_op_ok(float x) {
    return x == 0.0f || (fabsf(x) >= 1e-18f && fabsf(x) <= 1e12f);
}

TESSERA_FN bool lkda_can(float v, float l1) {
    return !isfinite(v) || !isfinite(l1) || (l1 > 0.0f && fabsf(v) < 1e-2f * l1);
}

TESSERA_FN bool lkda_nz_ok(float p, float a, float b) {
    return a == 0.0f || b == 0.0f || fabsf(p) >= 1e-30f;
}

TESSERA_FN float& lkda_mat_l(LkdaSmem& sm, u32 r, u32 j) {
    return sm.scratch[r * LKDA_MAX_M + j];
}

TESSERA_FN float& lkda_mat_a(LkdaSmem& sm, u32 r, u32 j) {
    return sm.scratch[LKDA_MAX_M * LKDA_MAX_M + r * LKDA_MAX_M + j];
}

TESSERA_FN float& lkda_slow_s(LkdaSmem& sm, u32 d, u32 j) {
    return sm.scratch[d * LKDA_VTILE + j];
}

TESSERA_FN float lkda_sum8(const float (&red)[8][LKDA_VTILE], u32 j) {
    float acc = 0.0f;
#pragma unroll
    for (u32 p = 0u; p < 8u; p++) acc += red[p][j];
    return acc;
}

template <bool HAS_BF16, bool FLUSH_ONLY>
TESSERA_FN void lkda_run(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const u32* parents,
    const float* prev_c, const float* prev_k, const float* prev_d,
    const u32* prev_slots, const u32* prev_pos, const u32* prev_parents, const u32* prev_acc_idx,
    u32 prev_rows, u32 k_acc,
    const float* state, void* out, float* keep,
    float* next_c, float* next_k, float* next_d,
    float scale, u32 seqs, u32 rows_peek, u32 heads, u32 kv_heads, u32 width, u32 io_flags) {
    if (blockDim.x != LKDA_THREADS || blockDim.y != 1u || blockDim.z != 1u) return;
    if (seqs == 0u || heads == 0u || kv_heads == 0u || (heads % kv_heads) != 0u || width == 0u) {
        return;
    }
    if (k_acc > LKDA_MAX_M) return;
    u32 lim = FLUSH_ONLY ? 0u : rows_peek;
    if (lim > LKDA_MAX_M) return;
    if (k_acc == 0u && lim == 0u) return;
    if (state == nullptr) return;
    if (k_acc > 0u &&
        (prev_rows == 0u || prev_rows > LKDA_MAX_M || prev_c == nullptr || prev_k == nullptr ||
         prev_d == nullptr || prev_slots == nullptr || prev_pos == nullptr ||
         prev_parents == nullptr || prev_acc_idx == nullptr)) {
        return;
    }
    if (lim > 0u &&
        (q == nullptr || k == nullptr || v == nullptr || decay == nullptr || rate == nullptr ||
         slots == nullptr || positions == nullptr || parents == nullptr || out == nullptr)) {
        return;
    }

    u32 v_tiles = (width - 1u) / LKDA_VTILE + 1u;
    u32 v_tile = blockIdx.x % v_tiles;
    u32 sh = blockIdx.x / v_tiles;
    if (u64(sh) >= u64(seqs) * u64(heads)) return;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u64 v_base = u64(v_tile) * u64(LKDA_VTILE);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 k_part = tid >> 4u, j_sub = tid & 15u;
    u64 j_col = v_base + u64(j_sub);
    bool col_ok = j_col < u64(width);

    const bool bf_q = HAS_BF16 && ((io_flags & (1u << 0u)) != 0u);
    const bool bf_k = HAS_BF16 && ((io_flags & (1u << 1u)) != 0u);
    const bool bf_v = HAS_BF16 && ((io_flags & (1u << 2u)) != 0u);
    const bool bf_d = HAS_BF16 && ((io_flags & (1u << 3u)) != 0u);
    const bool bf_r = HAS_BF16 && ((io_flags & (1u << 4u)) != 0u);
    const bool bf_o = HAS_BF16 && ((io_flags & (1u << 5u)) != 0u);

    __shared__ LkdaSmem sm;

    // Validate rooted per-slot accepts, duplicate before reset.
    if (tid == 0u) {
        u32 k_eff = 0u, has_rst = 0u, last_p = 0xFFFFFFFFu, last_idx = 0xFFFFFFFFu, bad_acc = 0u;
        bool seen = false;
        for (u32 i = 0u; i < k_acc; i++) {
            u32 idx = prev_acc_idx[i];
            if (idx >= prev_rows || prev_slots[idx] >= seqs) {
                bad_acc = 1u;
                break;
            }
            if (prev_slots[idx] != s) continue;
            u32 par = prev_parents[idx];
            if (!seen) {
                if (par != 0xFFFFFFFFu) {
                    bad_acc = 1u;
                    break;
                }
            } else if (par != last_idx || par >= idx) {
                bad_acc = 1u;
                break;
            }
            u32 po = prev_pos[idx];
            last_idx = idx;
            if (seen && po == last_p) continue;
            if (po == 0u) {
                k_eff = 0u;
                has_rst = 1u;
            }
            sm.eff_acc[k_eff++] = u8(idx);
            last_p = po;
            seen = true;
        }
        sm.k_eff = k_eff;
        sm.has_rst = has_rst;
        sm.bad_acc = bad_acc;
    }
    __syncthreads();
    if (sm.bad_acc != 0u) return;
    u32 k_eff = sm.k_eff, has_rst = sm.has_rst;

    // Single read of recurrent state S_old with L2 retention.
    u64 st_base = u64(sh) * u64(LKDA_DK) * u64(width) + j_col;
    float s_reg[16];
    if (has_rst != 0u || !col_ok) {
#pragma unroll
        for (u32 u = 0u; u < 16u; u++) s_reg[u] = 0.0f;
    } else {
#pragma unroll
        for (u32 u = 0u; u < 16u; u++) {
            u32 d = (k_part << 4u) + u;
            s_reg[u] = lkda_ld_state(state + st_base + u64(d) * u64(width));
        }
    }

    // Apply step N-1 accepted rank-k update directly in registers.
    if (k_eff > 0u) {
        for (u32 a = 0u; a < k_eff; a++) {
            u32 idx = u32(sm.eff_acc[a]);
            u64 d_off = (u64(idx) * u64(heads) + u64(h)) * u64(LKDA_DK) + u64(tid);
            u64 k_off = (u64(idx) * u64(kv_heads) + u64(kh)) * u64(LKDA_DK) + u64(tid);
            sm.c_cum[0][tid] = expf(prev_d[d_off]);
            sm.tmp_q[tid] = prev_k[k_off];
            if (tid < LKDA_VTILE) {
                u64 vc = v_base + u64(tid);
                u64 c_off = (u64(idx) * u64(heads) + u64(h)) * u64(width) + vc;
                sm.red_k[0][tid] = (vc < u64(width)) ? prev_c[c_off] : 0.0f;
            }
            __syncthreads();
            if (col_ok) {
                float cv = sm.red_k[0][j_sub];
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) {
                    u32 d = (k_part << 4u) + u;
                    s_reg[u] = fmaf(sm.tmp_q[d], cv, s_reg[u] * sm.c_cum[0][d]);
                }
            }
            __syncthreads();
        }
        // Single write of committed state S_new to global memory.
        if (col_ok && keep != nullptr) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) {
                u32 d = (k_part << 4u) + u;
                keep[st_base + u64(d) * u64(width)] = s_reg[u];
            }
        }
    }

    if constexpr (FLUSH_ONLY) return;
    if (lim == 0u) return;

    // Build step N tree ancestor masks and reset/duplicate metadata.
    if (tid == 0u) {
        u32 active = 0u;
        for (u32 r = 0u; r < lim; r++) {
            sm.anc_mask[r] = 0u;
            sm.eff_par[r] = u8(LKDA_NONE);
            sm.zero_rt[r] = 0u;
            sm.dup_src[r] = u8(LKDA_NONE);
            if (slots[r] != s) continue;
            u32 p = parents[r];
            if (p == 0xFFFFFFFFu || (p < r && ((active >> p) & 1u) != 0u)) {
                active |= (1u << r);
                u32 po = positions[r];
                if (p < r && po == positions[p]) {
                    u32 can = (sm.dup_src[p] != LKDA_NONE) ? u32(sm.dup_src[p]) : p;
                    sm.dup_src[r] = u8(can);
                } else {
                    u32 ep = LKDA_NONE;
                    if (po != 0u && p < r) {
                        ep = (sm.dup_src[p] != LKDA_NONE) ? u32(sm.dup_src[p]) : p;
                    }
                    sm.eff_par[r] = u8(ep);
                    if (po == 0u) {
                        sm.zero_rt[r] = 1u;
                        sm.anc_mask[r] = 1u << r;
                    } else if (ep == LKDA_NONE) {
                        sm.zero_rt[r] = 0u;
                        sm.anc_mask[r] = 1u << r;
                    } else {
                        sm.zero_rt[r] = sm.zero_rt[ep];
                        sm.anc_mask[r] = sm.anc_mask[ep] | (1u << r);
                    }
                }
            }
        }
        sm.active = active;
    }
    __syncthreads();
    u32 active = sm.active;

    // Save (k, d) and pick fast or serial decay.
    bool bad_d = false, has_k = false, has_q = false;
    float min_cum = 0.0f, min_k = 1.0f, min_q = 1.0f, max_q = 0.0f, min_b = 1.0f;
    for (u32 r = 0u; r < lim; r++) {
        if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
        u64 qk_row = (u64(r) * u64(kv_heads) + u64(kh)) * u64(LKDA_DK);
        u64 d_row = (u64(r) * u64(heads) + u64(h)) * u64(LKDA_DK);
        float kd = lkda_ld<HAS_BF16>(k, qk_row + u64(tid), bf_k);
        float qd = lkda_ld<HAS_BF16>(q, qk_row + u64(tid), bf_q);
        float dd = lkda_ld<HAS_BF16>(decay, d_row + u64(tid), bf_d);
        u32 ep = u32(sm.eff_par[r]);
        float cum = (ep == LKDA_NONE) ? dd : (sm.c_cum[ep][tid] + dd);
        if (!(dd >= -80.0f && dd <= 0.0f && cum >= -80.0f && cum <= 0.0f)) bad_d = true;
        if (!(fabsf(kd) <= 64.0f) || !isfinite(qd)) bad_d = true;
        if (kd != 0.0f) { has_k = true; min_k = fminf(min_k, fabsf(kd)); }
        if (qd != 0.0f) { has_q = true; min_q = fminf(min_q, fabsf(qd)); }
        max_q = fmaxf(max_q, fabsf(qd));
        min_cum = fminf(min_cum, cum);
        sm.c_cum[r][tid] = cum;
        sm.k_buf[r][tid] = kd;
        if (v_tile == 0u) {
            if (next_d != nullptr) next_d[d_row + u64(tid)] = dd;
            if (next_k != nullptr && (h % (heads / kv_heads) == 0u)) {
                next_k[qk_row + u64(tid)] = kd;
            }
        }
        float k2 = kd * kd;
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, int(off));
        }
        if (lane == 0u) sm.red_k[warp][0] = k2;
        __syncthreads();
        if (tid == 0u) {
            float bv = lkda_ld<HAS_BF16>(rate, u64(r) * u64(heads) + u64(h), bf_r);
            float kn2 = (sm.red_k[0][0] + sm.red_k[1][0]) + (sm.red_k[2][0] + sm.red_k[3][0]);
            sm.beta[r] = bv;
            if (!(bv >= 0.0f && bv <= 16.0f && bv * kn2 <= 1.5f)) bad_d = true;
            if (bv > 0.0f) min_b = fminf(min_b, bv);
        }
        if (k_part == 0u && col_ok) {
            u64 vo = (u64(r) * u64(heads) + u64(h)) * u64(width) + j_col;
            if (!lkda_op_ok(lkda_ld<HAS_BF16>(v, vo, bf_v))) bad_d = true;
        }
        __syncthreads();
    }
    if (tid == 0u) sm.red_k[0][0] = min_b;
    if ((scale != 0.0f && !(fabsf(scale) >= 1e-18f && fabsf(scale) <= 64.0f)) || !(max_q <= 64.0f)) {
        bad_d = true;
    }
    if (col_ok) {
#pragma unroll
        for (u32 u = 0u; u < 16u; u++) {
            if (!lkda_op_ok(s_reg[u])) bad_d = true;
        }
    }
    __syncthreads();
    if (has_k) {
        float emin = __expf(min_cum), mb = sm.red_k[0][0];
        if (!(min_k * emin >= 1e-30f && mb * (min_k * (min_k * emin)) >= 1e-30f)) bad_d = true;
        if (has_q && !(min_q * (min_k * emin) >= 1e-30f)) bad_d = true;
    }
    bool slow_d = (__syncthreads_or(bad_d ? 1 : 0) != 0);
    if (!slow_d) {
        // Fast log-domain WY path with cancellation guard.
        bool cancel = false;
        for (u32 r = 0u; r < lim; r++) {
            if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
            u64 qk_row = (u64(r) * u64(kv_heads) + u64(kh)) * u64(LKDA_DK);
            sm.tmp_q[tid] = lkda_ld<HAS_BF16>(q, qk_row + u64(tid), bf_q);
            __syncthreads();

            float hk_a = 0.0f, hq_a = 0.0f;
            if (sm.zero_rt[r] == 0u && col_ok) {
                float hk = 0.0f, hq = 0.0f;
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) {
                    u32 d = (k_part << 4u) + u;
                    float sv = s_reg[u], esv = __expf(sm.c_cum[r][d]) * sv;
                    float kd = sm.k_buf[r][d], qd = sm.tmp_q[d];
                    float tk = kd * esv, tq = qd * esv;
                    if (!lkda_nz_ok(esv, sv, 1.0f) || !lkda_nz_ok(tk, kd, esv) ||
                        !lkda_nz_ok(tq, qd, esv)) {
                        cancel = true;
                    }
                    hk += tk;
                    hq += tq;
                    hk_a += fabsf(tk);
                    hq_a += fabsf(tq);
                }
                sm.red_k[k_part][j_sub] = hk;
                sm.red_q[k_part][j_sub] = hq;
            } else {
                sm.red_k[k_part][j_sub] = 0.0f;
                sm.red_q[k_part][j_sub] = 0.0f;
            }
            __syncthreads();
            float sh_k = 0.0f, sh_q = 0.0f, vv = 0.0f;
            if (k_part == 0u) {
                sh_k = lkda_sum8(sm.red_k, j_sub);
                sh_q = lkda_sum8(sm.red_q, j_sub);
                u64 vo = (u64(r) * u64(heads) + u64(h)) * u64(width) + j_col;
                vv = col_ok ? lkda_ld<HAS_BF16>(v, vo, bf_v) : 0.0f;
                float d_vh = vv - sh_k, rhs = sm.beta[r] * d_vh;
                if (col_ok && !lkda_nz_ok(rhs, sm.beta[r], d_vh)) cancel = true;
                sm.c_sol[r][j_sub] = rhs;
                sm.h_q[r][j_sub] = sh_q;
            }
            __syncthreads();
            sm.red_k[k_part][j_sub] = hk_a;
            sm.red_q[k_part][j_sub] = hq_a;
            __syncthreads();
            if (k_part == 0u && col_ok) {
                float sa_k = lkda_sum8(sm.red_k, j_sub), sa_q = lkda_sum8(sm.red_q, j_sub);
                if (lkda_can(vv - sh_k, fabsf(vv) + sa_k) || lkda_can(sh_q, sa_q)) cancel = true;
            }
            __syncthreads();

            u32 amask = sm.anc_mask[r];
            float cr_d = sm.c_cum[r][tid], kr_d = sm.k_buf[r][tid], qr_d = sm.tmp_q[tid];
            while (amask != 0u) {
                u32 j = u32(__ffs(int(amask)) - 1);
                amask &= (amask - 1u);
                float w = __expf(cr_d - sm.c_cum[j][tid]) * sm.k_buf[j][tid];
                float sk = (j < r) ? (kr_d * w) : 0.0f, sq = qr_d * w;
                float ska = fabsf(sk), sqa = fabsf(sq);
#pragma unroll
                for (u32 off = 16u; off > 0u; off >>= 1u) {
                    sk += __shfl_xor_sync(0xFFFFFFFFu, sk, int(off));
                    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, int(off));
                    ska += __shfl_xor_sync(0xFFFFFFFFu, ska, int(off));
                    sqa += __shfl_xor_sync(0xFFFFFFFFu, sqa, int(off));
                }
                if (lane == 0u) {
                    sm.red_k[warp][0] = sk;
                    sm.red_q[warp][0] = sq;
                    sm.red_k[warp][1] = ska;
                    sm.red_q[warp][1] = sqa;
                }
                __syncthreads();
                if (tid == 0u) {
                    float tk =
                        (sm.red_k[0][0] + sm.red_k[1][0]) + (sm.red_k[2][0] + sm.red_k[3][0]);
                    float tq =
                        (sm.red_q[0][0] + sm.red_q[1][0]) + (sm.red_q[2][0] + sm.red_q[3][0]);
                    float tka =
                        (sm.red_k[0][1] + sm.red_k[1][1]) + (sm.red_k[2][1] + sm.red_k[3][1]);
                    float tqa =
                        (sm.red_q[0][1] + sm.red_q[1][1]) + (sm.red_q[2][1] + sm.red_q[3][1]);
                    lkda_mat_l(sm, r, j) = (j < r) ? (sm.beta[r] * tk) : 0.0f;
                    lkda_mat_a(sm, r, j) = tq;
                    if ((j < r && lkda_can(tk, tka)) || lkda_can(tq, tqa)) {
                        cancel = true;
                    }
                }
                __syncthreads();
            }
        }

        // Solve (I + L) C = rhs and check cancellation.
        if (k_part == 0u && col_ok) {
            for (u32 r = 0u; r < lim; r++) {
                if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
                float val = sm.c_sol[r][j_sub], l1 = fabsf(val);
                u32 smask = sm.anc_mask[r] & ~(1u << r);
                while (smask != 0u) {
                    u32 j = u32(__ffs(int(smask)) - 1);
                    smask &= (smask - 1u);
                    float lj = lkda_mat_l(sm, r, j), cj = sm.c_sol[j][j_sub], t = lj * cj;
                    if (!lkda_nz_ok(t, lj, cj)) cancel = true;
                    val -= t;
                    l1 += fabsf(t);
                }
                if (!lkda_op_ok(val) || lkda_can(val, l1)) cancel = true;
                sm.c_sol[r][j_sub] = val;
            }
        }
        __syncthreads();
        if (col_ok) {
            for (u32 r = k_part; r < lim; r += 8u) {
                if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
                float acc = sm.h_q[r][j_sub], l1 = fabsf(acc);
                u32 amask = sm.anc_mask[r];
                while (amask != 0u) {
                    u32 j = u32(__ffs(int(amask)) - 1);
                    amask &= (amask - 1u);
                    float aj = lkda_mat_a(sm, r, j), cj = sm.c_sol[j][j_sub], t = aj * cj;
                    if (!lkda_nz_ok(t, aj, cj)) cancel = true;
                    acc += t;
                    l1 += fabsf(t);
                }
                double sc_mag = fabs(double(acc) * double(scale));
                if (lkda_can(acc, l1) || sc_mag > 1.7014117331926443e38 ||
                    (acc != 0.0f && scale != 0.0f && !(sc_mag >= 1e-30))) {
                    cancel = true;
                }
                sm.h_q[r][j_sub] = acc;
            }
        }
        if (__syncthreads_or(cancel ? 1 : 0) != 0) {
            slow_d = true;
        } else if (k_part == 0u && col_ok && next_c != nullptr) {
            for (u32 r = 0u; r < lim; r++) {
                if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
                u64 c_off = (u64(r) * u64(heads) + u64(h)) * u64(width) + j_col;
                next_c[c_off] = sm.c_sol[r][j_sub];
            }
        }
    }
    if (slow_d) {
        for (u32 r = 0u; r < lim; r++) {
            if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
            u64 d_row = (u64(r) * u64(heads) + u64(h)) * u64(LKDA_DK);
            sm.c_cum[r][tid] = expf(lkda_ld<HAS_BF16>(decay, d_row + u64(tid), bf_d));
        }
        __syncthreads();
        // Sequential tree fallback matches serial commit step-by-step.
        for (u32 r = 0u; r < lim; r++) {
            if (((active >> r) & 1u) == 0u || sm.dup_src[r] != LKDA_NONE) continue;
            u64 qk_row = (u64(r) * u64(kv_heads) + u64(kh)) * u64(LKDA_DK);
            sm.tmp_q[tid] = lkda_ld<HAS_BF16>(q, qk_row + u64(tid), bf_q);
            __syncthreads();

            float cur_s[16];
            if (sm.zero_rt[r] != 0u || !col_ok) {
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) cur_s[u] = 0.0f;
            } else {
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) cur_s[u] = s_reg[u];
            }
            if (col_ok) {
                u32 am = sm.anc_mask[r] & ~(1u << r);
                while (am != 0u) {
                    u32 a = u32(__ffs(int(am)) - 1);
                    am &= (am - 1u);
                    float ca = sm.c_sol[a][j_sub];
#pragma unroll
                    for (u32 u = 0u; u < 16u; u++) {
                        u32 d = (k_part << 4u) + u;
                        cur_s[u] = fmaf(sm.k_buf[a][d], ca, cur_s[u] * sm.c_cum[a][d]);
                    }
                }
#pragma unroll
                for (u32 u = 0u; u < 16u; u++) {
                    u32 d = (k_part << 4u) + u;
                    lkda_slow_s(sm, d, j_sub) = cur_s[u] * sm.c_cum[r][d];
                }
            }
            __syncthreads();
            if (k_part == 0u && col_ok) {
                float sh_k = 0.0f;
                for (u32 d = 0u; d < LKDA_DK; d++) {
                    sh_k = fmaf(sm.k_buf[r][d], lkda_slow_s(sm, d, j_sub), sh_k);
                }
                u64 vo = (u64(r) * u64(heads) + u64(h)) * u64(width) + j_col;
                float vv = lkda_ld<HAS_BF16>(v, vo, bf_v);
                float cv = sm.beta[r] * (vv - sh_k);
                sm.c_sol[r][j_sub] = cv;
                if (next_c != nullptr) next_c[vo] = cv;
                float sh_q = 0.0f;
                for (u32 d = 0u; d < LKDA_DK; d++) {
                    float sv = fmaf(sm.k_buf[r][d], cv, lkda_slow_s(sm, d, j_sub));
                    sh_q = fmaf(sm.tmp_q[d], sv, sh_q);
                }
                sm.h_q[r][j_sub] = sh_q;
            }
            __syncthreads();
        }
    }

    // Emit outputs O in parallel.
    if (col_ok) {
        for (u32 r = k_part; r < lim; r += 8u) {
            u64 o_off = (u64(r) * u64(heads) + u64(h)) * u64(width) + j_col;
            u32 r_slot = slots[r];
            if (r_slot != s) {
                if (s == 0u && r_slot >= seqs) lkda_st<HAS_BF16>(out, o_off, 0.0f, bf_o);
                continue;
            }
            if (((active >> r) & 1u) == 0u) {
                lkda_st<HAS_BF16>(out, o_off, 0.0f, bf_o);
                continue;
            }
            u32 src = (sm.dup_src[r] != LKDA_NONE) ? u32(sm.dup_src[r]) : r;
            lkda_st<HAS_BF16>(out, o_off, sm.h_q[src][j_sub] * scale, bf_o);
        }
    }
}

}  // namespace

#define LKDA_ENTRY(NAME, HAS_BF16, FLUSH_ONLY)                                                   \
extern "C" __global__ __launch_bounds__(LKDA_THREADS, LKDA_MIN_BLOCKS) void NAME(                \
    const void* q, const void* k, const void* v, const void* decay, const void* rate,            \
    const u32* slots, const u32* positions, const u32* parents,                                  \
    const float* prev_c, const float* prev_k, const float* prev_d,                               \
    const u32* prev_slots, const u32* prev_pos, const u32* prev_parents,                         \
    const u32* prev_acc_idx, u32 prev_rows, u32 k_acc,                                           \
    const float* state, void* out, float* keep,                                                  \
    float* next_c, float* next_k, float* next_d,                                                 \
    float scale, u32 seqs, u32 rows_peek, u32 heads, u32 kv_heads, u32 width, u32 io_flags) {    \
    lkda_run<HAS_BF16, FLUSH_ONLY>(                                                              \
        q, k, v, decay, rate, slots, positions, parents,                                         \
        prev_c, prev_k, prev_d, prev_slots, prev_pos, prev_parents, prev_acc_idx, prev_rows,     \
        k_acc, state, out, keep, next_c, next_k, next_d,                                         \
        scale, seqs, rows_peek, heads, kv_heads, width, io_flags);                               \
}

LKDA_ENTRY(cuda_kda_lazy_wy_128_vd, false, false)
LKDA_ENTRY(cuda_kda_lazy_wy_128_vd_bf16, true, false)
LKDA_ENTRY(cuda_kda_lazy_wy_128_vd_flush, false, true)

#undef LKDA_ENTRY

#endif
