// Native CUDA multi-Householder Gated DeltaProduct kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if !defined(CDH_THREADS)
#define CDH_THREADS 128
#define CDH_DEC_GROUPS 3
#define CDH_C128_GROUPS 3
#define CDH_C64_GROUPS 6
#endif

namespace {

TESSERA_FN u32 cdh_warp_min(u32 v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
TESSERA_FN float cdh_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
template <u32 N> struct alignas(4 * N) CdhVec {
    float v[N];
    TESSERA_FN static CdhVec load(const float* src, u64 at, bool bf) {
        if (!bf) return *reinterpret_cast<const CdhVec*>(src + at);
        CdhVec res;
        const u16* h = reinterpret_cast<const u16*>(src) + at;
#pragma unroll
        for (u32 i = 0u; i < N; i += 2u) {
            u32 pair = *reinterpret_cast<const u32*>(h + i);
            res.v[i] = __uint_as_float(pair << 16u);
            res.v[i + 1u] = __uint_as_float(pair & 0xFFFF0000u);
        }
        return res;
    }
    TESSERA_FN void store(float* dst, u64 at, bool bf) const {
        if (!bf) { *reinterpret_cast<CdhVec*>(dst + at) = *this; return; }
        u16* h = reinterpret_cast<u16*>(dst) + at;
#pragma unroll
        for (u32 i = 0u; i < N; i += 2u) {
            *reinterpret_cast<u32*>(h + i) = prim::to_bf16x2(v[i], v[i + 1u]);
        }
    }
};
template <u32 CHUNK> struct alignas(16) CdhSmem {
    u32 first_sg[4], r[CHUNK], pos[CHUNK];
    float fade[CHUNK];
    u32 cnt, next;
};

TESSERA_FN float cdh_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_load(V st[I_PER], const float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(width));
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_store(const V st[I_PER], float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) *reinterpret_cast<V*>(base + u64(u) * u64(width)) = st[u];
}

// One Householder delta step over I_PER rows.
template <u32 I_PER, u32 N, bool HAS_BF16>
TESSERA_FN CdhVec<N> cdh_step(
    CdhVec<N> st[I_PER], const float* kr, const float* qr, u64 k_off, u64 q_off,
    bool bf_k, bool bf_q, CdhVec<N> vin, float fade, float beta, float scale,
    bool apply_fade, bool read_q) {
    CdhVec<N> a0 = {}, a1 = {}, chg, o0 = {}, o1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        CdhVec<4u> k4 = CdhVec<4u>::load(kr, k_off + g, HAS_BF16 && bf_k);
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            float kv = k4.v[j];
#pragma unroll
            for (u32 n = 0u; n < N; n++) {
                float cur = apply_fade ? (st[g + j].v[n] * fade) : st[g + j].v[n];
                st[g + j].v[n] = cur;
                if (j < 2u) a0.v[n] = fmaf(cur, kv, a0.v[n]);
                else a1.v[n] = fmaf(cur, kv, a1.v[n]);
            }
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (vin.v[n] - cdh_sum(a0.v[n] + a1.v[n])) * beta;
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        CdhVec<4u> k4 = CdhVec<4u>::load(kr, k_off + g, HAS_BF16 && bf_k);
        CdhVec<4u> q4 = read_q ? CdhVec<4u>::load(qr, q_off + g, HAS_BF16 && bf_q) : CdhVec<4u>{};
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            float kv = k4.v[j], qv = q4.v[j];
#pragma unroll
            for (u32 n = 0u; n < N; n++) {
                float nxt = fmaf(kv, chg.v[n], st[g + j].v[n]);
                st[g + j].v[n] = nxt;
                if (read_q) {
                    if (j < 2u) o0.v[n] = fmaf(nxt, qv, o0.v[n]);
                    else o1.v[n] = fmaf(nxt, qv, o1.v[n]);
                }
            }
        }
    }
    if (read_q) {
#pragma unroll
        for (u32 n = 0u; n < N; n++) o0.v[n] = cdh_sum(o0.v[n] + o1.v[n]) * scale;
    }
    return o0;
}

template <u32 CHUNK>
TESSERA_FN u32 cdh_first_row(
    CdhSmem<CHUNK>& sm, const u32* slots, u32 seq, u32 rows, u32 tid) {
    u32 hit = rows;
    for (u32 idx = tid; idx < rows; idx += CDH_THREADS) {
        if (slots[idx] == seq) { hit = idx; break; }
    }
    u32 best = cdh_warp_min(hit);
    if ((tid & 31u) == 0u) sm.first_sg[tid >> 5u] = best;
    __syncthreads();
    return min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
}

template <u32 CHUNK, bool SINGLE_PASS, bool HAS_BF16>
TESSERA_FN u32 cdh_collect(
    CdhSmem<CHUNK>& sm, const u32* slots, const u32* positions, const float* decay,
    u32 seq, u32 head, u32 heads, u32 rows, u32& cursor, u32 tid, bool bf_dec) {
    if (tid == 0u) {
        u32 n = 0u, idx = cursor;
        while (idx < rows && n < CHUNK) {
            if (slots[idx] == seq) { sm.r[n] = idx; sm.pos[n] = positions[idx]; n++; }
            idx++;
        }
        sm.cnt = n;
        sm.next = SINGLE_PASS ? rows : idx;
    }
    __syncthreads();
    u32 n = sm.cnt;
    cursor = sm.next;
    if (n > 0u && tid < n) {
        u64 g_off = u64(sm.r[tid]) * u64(heads) + u64(head);
        sm.fade[tid] = expf(cdh_ld1(decay, g_off, HAS_BF16 && bf_dec));
    }
    return n;
}

template <u32 DK, u32 VEC, bool HAS_BF16>
TESSERA_FN CdhVec<VEC> cdh_token_hh(
    CdhVec<VEC> st[DK / 8u], const float* q, const float* k, const float* v, const float* rate,
    u64 k_base, u64 q_off, u64 h_base, u32 width, u32 i_base, u32 j_col, u32 hh,
    float fade, float scale, u32 io) {
    constexpr u32 I_PER = DK / 8u;
    bool bf_q = (io & 1u) != 0u, bf_k = (io & 2u) != 0u;
    bool bf_v = HAS_BF16 && ((io & 4u) != 0u), bf_b = HAS_BF16 && ((io & 16u) != 0u);
    CdhVec<VEC> out = {};
    for (u32 step = 0u; step < hh; step++) {
        u64 k_off = (k_base + u64(step)) * u64(DK) + u64(i_base);
        CdhVec<VEC> vin = CdhVec<VEC>::load(v, (h_base + u64(step)) * u64(width) + u64(j_col), bf_v);
        float beta = cdh_ld1(rate, h_base + u64(step), bf_b);
        out = cdh_step<I_PER, VEC, HAS_BF16>(
            st, k, q, k_off, q_off, bf_k, bf_q, vin, fade, beta, scale,
            step == 0u, step + 1u == hh);
    }
    return out;
}

// Register-resident multi-Householder delta recurrence body.
template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS, bool ONE, bool HAS_BF16>
TESSERA_FN void cdh_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PER = DK / 8u, TILE_W = VEC * 16u;
    u32 commit = store & 1u, io = HAS_BF16 ? ((store >> 1u) & 63u) : 0u, hh = store >> 8u;
    bool bf_dec = (io & 8u) != 0u, bf_out = HAS_BF16 && ((io & 32u) != 0u);
    __shared__ CdhSmem<CHUNK> sm;
    u32 col_tiles = (width + TILE_W - 1u) / TILE_W;
    u32 col_tile = blockIdx.x % col_tiles, pair = blockIdx.x / col_tiles;
    u32 seq = pair / heads, head = pair % heads;
    if (seq >= seqs || rows == 0u) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        cursor = cdh_first_row(sm, slots, seq, rows, tid);
        if (cursor >= rows) return;
    }
    u32 kv_head = head / (heads / kv_heads);
    u32 i_slice = lane >> 2u, i_base = i_slice * I_PER;
    u32 j_col = col_tile * TILE_W + warp * (VEC * 4u) + (lane & 3u) * VEC;
    bool in_bounds = j_col < width;
    u64 st_off = (u64(pair) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
    CdhVec<VEC> st[I_PER], last = {};
    if constexpr (ONE) {
        if (slots[0] != seq || !in_bounds) return;
        if (positions[0] == 0u) cdh_zero<I_PER>(st);
        else cdh_load<I_PER>(st, state + st_off, width);
        float fade = expf(cdh_ld1(decay, u64(head), HAS_BF16 && bf_dec));
        u64 q_off = u64(kv_head) * u64(DK) + u64(i_base);
        last = cdh_token_hh<DK, VEC, HAS_BF16>(
            st, q, k, v, rate, u64(kv_head) * u64(hh), q_off, u64(head) * u64(hh),
            width, i_base, j_col, hh, fade, scale, io);
        if (i_slice == 0u) last.store(out, u64(head) * u64(width) + u64(j_col), bf_out);
        if (commit) cdh_store<I_PER>(st, keep + st_off, width);
        return;
    } else {
        bool ready = false;
        u32 prev_pos = 0xFFFFFFFFu;
        while (cursor < rows) {
            u32 n = cdh_collect<CHUNK, SINGLE_PASS, HAS_BF16>(
                sm, slots, positions, decay, seq, head, heads, rows, cursor, tid, bf_dec);
            if (n == 0u) break;
            if (!ready) {
                ready = true;
                if (in_bounds) {
                    if (sm.pos[0] == 0u) cdh_zero<I_PER>(st);
                    else cdh_load<I_PER>(st, state + st_off, width);
                }
            }
            __syncthreads();
            if (in_bounds) {
                for (u32 c = 0u; c < n; c++) {
                    u32 pos = sm.pos[c], row = sm.r[c];
                    if (pos == 0u && prev_pos != 0xFFFFFFFFu && prev_pos != 0u) cdh_zero<I_PER>(st);
                    if (pos != prev_pos) {
                        u64 q_off = u64(row * kv_heads + kv_head) * u64(DK) + u64(i_base);
                        u64 k_base = u64(row * kv_heads + kv_head) * u64(hh);
                        u64 h_base = u64(row * heads + head) * u64(hh);
                        last = cdh_token_hh<DK, VEC, HAS_BF16>(
                            st, q, k, v, rate, k_base, q_off, h_base,
                            width, i_base, j_col, hh, sm.fade[c], scale, io);
                        prev_pos = pos;
                    }
                    if (i_slice == 0u) {
                        u64 o_off = u64(row * heads + head) * u64(width) + u64(j_col);
                        last.store(out, o_off, bf_out);
                    }
                }
            }
            if constexpr (!SINGLE_PASS) { if (cursor < rows) __syncthreads(); }
        }
        if (commit && ready && in_bounds) cdh_store<I_PER>(st, keep + st_off, width);
    }
}

}  // namespace

#define CDH_KERNEL(SYM, MG, DK, CH, VL, DEC, ONE, BF)                                             \
    extern "C" __global__ __launch_bounds__(CDH_THREADS, MG) void SYM(                            \
        const float* q, const float* k, const float* v, const float* g, const float* b,           \
        const u32* sl, const u32* pos, const float* st, float* y, float* keep,                    \
        float sc, u32 nseq, u32 nh, u32 nkv, u32 dv, u32 nr, u32 flags) {                         \
        TESSERA_PDL();                                                                            \
        cdh_run<DK, CH, VL, DEC, ONE, BF>(q, k, v, g, b, sl, pos, st, y, keep, sc, nseq, nh, nkv, \
                                          dv, nr, flags);                                         \
    }

#define CDH_PAIR(BASE, MG, DK, CH, VL, DEC, ONE)                                                  \
    CDH_KERNEL(BASE, MG, DK, CH, VL, DEC, ONE, false)                                             \
    CDH_KERNEL(BASE##_bf16, MG, DK, CH, VL, DEC, ONE, true)

CDH_PAIR(cuda_delta_hh_one128, CDH_DEC_GROUPS, 128u, 16u, 4u, true, true)
CDH_PAIR(cuda_delta_hh_dec128, CDH_DEC_GROUPS, 128u, 16u, 4u, true, false)
CDH_PAIR(cuda_delta_hh_wide128, CDH_DEC_GROUPS, 128u, 16u, 4u, false, false)
CDH_PAIR(cuda_delta_hh_128, CDH_C128_GROUPS, 128u, 8u, 2u, false, false)
CDH_PAIR(cuda_delta_hh_64, CDH_C64_GROUPS, 64u, 8u, 2u, false, false)

#endif  // defined(TESSERA_CUDA)
