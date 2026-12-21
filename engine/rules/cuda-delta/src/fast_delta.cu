// Zero-spill BF16/F32 CUDA vector-decay gated delta kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "fast_delta_prep.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 FAST_DELTA_WY_THREADS = 128u;
#if !defined(FAST_DELTA_WY_BLK)
#define FAST_DELTA_WY_BLK 3
#endif
#if !defined(FAST_DELTA_REC_BLK)
#define FAST_DELTA_REC_BLK FAST_DELTA_WY_BLK
#endif
#if !defined(FAST_DELTA_REC_V)
#define FAST_DELTA_REC_V 32
#endif
constexpr u32 REC_V = u32(FAST_DELTA_REC_V), REC_NC = REC_V / 8u, REC_RED_ROWS = 32u;
#if !defined(FAST_DELTA_DEC_WARPS)
#define FAST_DELTA_DEC_WARPS 2
#endif
#if !defined(FAST_DELTA_DEC_VEC)
#define FAST_DELTA_DEC_VEC 1
#endif
#if !defined(FAST_DELTA_DEC_BLK)
#if FAST_DELTA_DEC_VEC == 1 && FAST_DELTA_DEC_WARPS == 2
#define FAST_DELTA_DEC_BLK 6
#else
#define FAST_DELTA_DEC_BLK (8 / FAST_DELTA_DEC_WARPS)
#endif
#endif
constexpr u32 FAST_DELTA_DEC_THREADS = u32(FAST_DELTA_DEC_WARPS) * 32u;

namespace {

// Scratch words per (chunk, head) for B=32, K=128, V=128.
constexpr u64 CHUNK_WORDS = 8836ull, OFF_W = 0ull, OFF_QG = 2048ull, OFF_KUPD = 4096ull;
constexpr u64 OFF_U = 6144ull, OFF_P = 8192ull, OFF_GLAST = 8704ull, OFF_META = 8832ull;

TESSERA_FN bool delta_aligned(const void* p, u64 mask) { return (reinterpret_cast<u64>(p) & mask) == 0ull; }
TESSERA_FN u16 delta_f2bf16(float v) { return mma::f32_to_bf16(v); }
TESSERA_FN float delta_load_f(const void* p, u64 idx, u32 is_bf16) {
    return is_bf16 ? delta_bf162f(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx];
}
TESSERA_FN void delta_store_f(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16) static_cast<u16*>(p)[idx] = delta_f2bf16(v); else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN float2 delta_load_f2(const void* p, u64 idx, u32 is_bf16) {
    if (!is_bf16) return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + idx);
    u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + idx);
    return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
}
TESSERA_FN void delta_store_f2(void* p, u64 idx, float a, float b, u32 is_bf16) {
    if (!is_bf16) { *reinterpret_cast<float2*>(static_cast<float*>(p) + idx) = make_float2(a, b); return; }
    *reinterpret_cast<u32*>(static_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(a, b);
}
TESSERA_FN void delta_stcs_f2(void* p, u64 idx, float a, float b, u32 is_bf16) {
    if (!is_bf16) { __stcs(reinterpret_cast<float2*>(static_cast<float*>(p) + idx), make_float2(a, b)); return; }
    __stcs(reinterpret_cast<u32*>(static_cast<u16*>(p) + idx), mma::f32x2_to_bf16x2(a, b));
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
TESSERA_FN u32 delta_movm_t(u32 x) {
    u32 y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN float2 delta_ld_state_f2(const float* p) { u64 pol; float2 o; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); asm volatile("ld.global.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;" : "=f"(o.x), "=f"(o.y) : "l"(p), "l"(pol) : "memory"); return o; }
TESSERA_FN float delta_ld_state_f(const float* p) { u64 pol; float o; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(o) : "l"(p), "l"(pol) : "memory"); return o; }
#else
TESSERA_FN float2 delta_ld_state_f2(const float* p) { return *reinterpret_cast<const float2*>(p); }
TESSERA_FN float delta_ld_state_f(const float* p) { return *p; }
#endif
#if defined(FAST_DELTA_REC_STATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN float2 delta_ld_rec_f2(const float* p) { return __ldcs(reinterpret_cast<const float2*>(p)); }
TESSERA_FN float delta_ld_rec_f(const float* p) { return __ldcs(p); }
#else
TESSERA_FN float2 delta_ld_rec_f2(const float* p) { return delta_ld_state_f2(p); }
TESSERA_FN float delta_ld_rec_f(const float* p) { return delta_ld_state_f(p); }
#endif
TESSERA_FN float delta_sum4(float v, u32 lane0) { return (__shfl_sync(0xFFFFFFFFu, v, lane0) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 8u)) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 16u) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 24u); }
template <u32 VEC> TESSERA_FN void delta_zero_col(float col[32][VEC]) {
#pragma unroll
    for (u32 i = 0u; i < 32u; i++) for (u32 c = 0u; c < VEC; c++) col[i][c] = 0.0f;
}
TESSERA_FN void delta_load_buf_sw(const float* src, u16 s_buf[32][128], u32 tid) {
    const uint4* in = reinterpret_cast<const uint4*>(src); uint4* out = reinterpret_cast<uint4*>(s_buf);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 q = tid + i * 128u;
        out[q] = __ldg(in + q);
    }
}
TESSERA_FN void delta_load_kt_sw(const float* src, u16 s_buf[32][128], u32 tid) {
    delta_load_buf_sw(src, s_buf, tid);
}
TESSERA_FN void delta_warp_red(float d0, float d1, float s_red[4][REC_RED_ROWS][REC_V], u32 warp, u32 rg, u32 vc) { for (u32 off = 4u; off < 32u; off <<= 1u) { d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off); d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off); } if (rg == 0u) { s_red[warp][0][vc] += d0; s_red[warp][0][vc + 1u] += d1; } }
TESSERA_FN void delta_emit_row(
    void* out, float s_last_out[REC_V], u32 r0, u32 t, u32 c_len, u32 heads, u32 h, u32 width,
    u32 v_off, u32 lv, float a0, float a1, float scale, u32 o_bf16, bool o_f2) {
    if (t >= c_len) return;
    u64 ob = (u64(r0 + t) * u64(heads) + h) * u64(width);
    float y0 = a0 * scale, y1 = a1 * scale;
    if (o_f2 && v_off + lv + 1u < width) delta_stcs_f2(out, ob + v_off + lv, y0, y1, o_bf16);
    else { if (v_off + lv < width) delta_store_f(out, ob + v_off + lv, y0, o_bf16); if (v_off + lv + 1u < width) delta_store_f(out, ob + v_off + lv + 1u, y1, o_bf16); }
    if (t + 1u == c_len) { s_last_out[lv] = y0; s_last_out[lv + 1u] = y1; }
}
TESSERA_FN void delta_init_sreg(
    float s_reg[2][REC_NC][4], u32& loaded, u32 pos, u32 prev, const float* state,
    u64 state_base, u32 k_base, u32 rg, u32 v_off, u32 col, u32 key_width, u32 width) {
    bool zero = (loaded == 0u) ? (pos == 0u) : (pos == 0u && prev != 0u);
    bool load = (loaded == 0u) && (pos != 0u);
    loaded = 1u;
    if (zero) {
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) for (u32 nc = 0u; nc < REC_NC; nc++) s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
        return;
    }
    if (!load) return;
    bool st_f2 = ((width & 1u) == 0u) && delta_aligned(state, 7ull);
    #pragma unroll
    for (u32 mr = 0u; mr < 2u; mr++) {
        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
        u64 r0 = state_base + u64(kr0) * u64(width), r8 = state_base + u64(kr8) * u64(width);
        #pragma unroll
        for (u32 nc = 0u; nc < REC_NC; nc++) {
            u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
            if (st_f2 && vc1 < width) {
                float2 f0 = (kr0 < key_width) ? delta_ld_rec_f2(state + r0 + vc0) : make_float2(0.0f, 0.0f);
                float2 f8 = (kr8 < key_width) ? delta_ld_rec_f2(state + r8 + vc0) : make_float2(0.0f, 0.0f);
                s_reg[mr][nc][0] = f0.x; s_reg[mr][nc][1] = f0.y; s_reg[mr][nc][2] = f8.x; s_reg[mr][nc][3] = f8.y;
            } else {
                s_reg[mr][nc][0] = (kr0 < key_width && vc0 < width) ? delta_ld_rec_f(state + r0 + vc0) : 0.0f; s_reg[mr][nc][1] = (kr0 < key_width && vc1 < width) ? delta_ld_rec_f(state + r0 + vc1) : 0.0f;
                s_reg[mr][nc][2] = (kr8 < key_width && vc0 < width) ? delta_ld_rec_f(state + r8 + vc0) : 0.0f; s_reg[mr][nc][3] = (kr8 < key_width && vc1 < width) ? delta_ld_rec_f(state + r8 + vc1) : 0.0f;
            }
        }
    }
}
template <u32 VEC, bool FULL_K, bool COMMIT = false>
TESSERA_FN void delta_row_step(
    float col[32][VEC], const float* sg, const float* sk, const float* sq,
    const float v_val[VEC], float rate_val, float scale, u32 k_len, u32 v_sub, float last_out[VEC]) {
    float seen_q[VEC], delta[VEC], out_q[VEC];
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) { seen_q[c] = 0.0f; if constexpr (!COMMIT) out_q[c] = 0.0f; }
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
        float gv = sg[i], kv = sk[i];
        #pragma unroll
        for (u32 c = 0u; c < VEC; c++) {
            float cv = col[i][c] * gv; col[i][c] = cv; seen_q[c] = fmaf(cv, kv, seen_q[c]);
        }
    }
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) delta[c] = (v_val[c] - delta_sum4(seen_q[c], v_sub)) * rate_val;
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
        float kv = sk[i], qv = COMMIT ? 0.0f : sq[i];
        #pragma unroll
        for (u32 c = 0u; c < VEC; c++) {
            float cv = fmaf(kv, delta[c], col[i][c]); col[i][c] = cv;
            if constexpr (!COMMIT) out_q[c] = fmaf(cv, qv, out_q[c]);
        }
    }
    if constexpr (!COMMIT) for (u32 c = 0u; c < VEC; c++) last_out[c] = delta_sum4(out_q[c], v_sub) * scale;
}
TESSERA_FN void delta_unpack_u4(uint4 v, float out[8]) {
    u32 w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        out[2u * i] = __uint_as_float(w[i] << 16u);
        out[2u * i + 1u] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}
TESSERA_FN void delta_inv_t(const float s_A[31][32], float s_T[32][32], u32 tid, u32 warp, u32 lane, u32 c_len) {
    u32 base = warp * 8u;
    if (lane < 8u) {
        float tr[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            float v = (lane == i) ? 1.0f : 0.0f;
            if (lane < i) {
                #pragma unroll
                for (u32 m = 0u; m < i; m++) if (m >= lane) v = fmaf(-s_A[base + i - 1u][base + m], tr[m], v);
            }
            tr[i] = v;
            s_T[base + i][base + lane] = (base + i < c_len) ? v : 0.0f;
        }
    }
    prim::block_sync();
    u32 pair = tid >> 6u, r8 = (tid >> 3u) & 7u, c8 = tid & 7u, rb = pair * 16u + 8u, cb = pair * 16u;
    float x = 0.0f;
    #pragma unroll
    for (u32 m = c8; m < 8u; m++) x = fmaf(-s_A[rb + r8 - 1u][cb + m], s_T[cb + m][cb + c8], x);
    s_T[rb + r8][cb + c8] = x;
    prim::block_sync();
    float y = 0.0f;
    #pragma unroll
    for (u32 m = 0u; m <= r8; m++) y = fmaf(s_T[rb + r8][rb + m], s_T[rb + m][cb + c8], y);
    prim::block_sync();
    s_T[rb + r8][cb + c8] = (rb + r8 < c_len) ? y : 0.0f;
    prim::block_sync();
    u32 r16 = tid >> 4u, c16 = tid & 15u;
    float x0 = 0.0f, x1 = 0.0f;
    #pragma unroll
    for (u32 m = c16; m < 16u; m++) {
        float tm = s_T[m][c16];
        x0 = fmaf(-s_A[15u + r16][m], tm, x0);
        x1 = fmaf(-s_A[23u + r16][m], tm, x1);
    }
    s_T[16u + r16][c16] = x0; s_T[24u + r16][c16] = x1;
    prim::block_sync();
    float y0 = 0.0f, y1 = 0.0f;
    for (u32 m = 0u; m <= r16; m++) y0 = fmaf(s_T[16u + r16][16u + m], s_T[16u + m][c16], y0);
    for (u32 m = 0u; m <= r16 + 8u; m++) y1 = fmaf(s_T[24u + r16][16u + m], s_T[16u + m][c16], y1);
    prim::block_sync();
    s_T[16u + r16][c16] = (16u + r16 < c_len) ? y0 : 0.0f;
    s_T[24u + r16][c16] = (24u + r16 < c_len) ? y1 : 0.0f;
    prim::block_sync();
}
TESSERA_FN u32 delta_red_sw(u32 row, u32 col) { return col ^ ((REC_V == 32u ? (row & 3u) : ((row >> 1u) & 1u)) << 3u) ^ ((row >> 2u) & 1u); }
TESSERA_FN void delta_tile_half(
    const u16 s_buf[32][128], const u32 sb[2][REC_NC][2], float s_red[4][32][REC_V],
    u32 warp, u32 rg, u32 col, u32 k_base, u32 t_base) {
    float acc[REC_NC][4] = {};
    #pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 k0 = k_base + ks * 16u + col, k8 = k0 + 8u, t0 = t_base + rg, t1 = t0 + 8u;
        u32 a[4] = {
            delta_u32(&s_buf[t0][delta_sw_k(t0, k0)]), delta_u32(&s_buf[t1][delta_sw_k(t1, k0)]),
            delta_u32(&s_buf[t0][delta_sw_k(t0, k8)]), delta_u32(&s_buf[t1][delta_sw_k(t1, k8)])
        };
        #pragma unroll
        for (u32 nc = 0u; nc < REC_NC; nc++) delta_mma_bf16(acc[nc], a, sb[ks][nc]);
    }
    #pragma unroll
    for (u32 nc = 0u; nc < REC_NC; nc++) {
        u32 r0 = t_base + rg, sw0 = delta_red_sw(r0, nc * 8u + col), sw1 = sw0 ^ 1u;
        s_red[warp][r0][sw0] = acc[nc][0]; s_red[warp][r0][sw1] = acc[nc][1];
        s_red[warp][r0 + 8u][sw0] = acc[nc][2]; s_red[warp][r0 + 8u][sw1] = acc[nc][3];
    }
}
}  // namespace
#define DELTA_COMMON_IO \
    const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions
#define DELTA_ROWS_SIG \
    DELTA_COMMON_IO, const float* state, void* out, float* keep, float scale, \
    u32 seqs, u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width, u32 decay_stride, u32 decay_step, u32 bf16_mask
#define DELTA_ROWS_ARGS q, k, v, decay, rate, slots, positions, state, out, keep, scale, \
    seqs, rows, heads, kv_heads, key_width, width, decay_stride, decay_step, bf16_mask
template <bool COMMIT, u32 NBUF>
static __device__ __forceinline__ void fast_delta_rows_impl(
    DELTA_ROWS_SIG, float (*s_q)[4][33], float (*s_k)[4][33], float (*s_g)[4][33]) {
    TESSERA_PDL();
    constexpr u32 WARPS = u32(FAST_DELTA_DEC_WARPS), VEC = u32(FAST_DELTA_DEC_VEC), THREADS = WARPS * 32u;
    u32 sh = blockIdx.x;
    if (sh >= seqs * heads) return;
    u32 v_cols = (width + gridDim.y - 1u) / gridDim.y, v_begin = blockIdx.y * v_cols;
    if (v_begin >= width) return;
    u32 v_end = (v_begin + v_cols < width) ? (v_begin + v_cols) : width;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, kh_q = lane >> 3u, v_sub = lane & 7u;
    u32 j0 = v_begin + warp * (8u * VEC) + v_sub * VEC;
    u32 k_q_w = (key_width + 3u) >> 2u, k_off = kh_q * k_q_w;
    u32 k_end = (k_off + k_q_w < key_width) ? (k_off + k_q_w) : key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u, o_bf16 = (bf16_mask >> 5u) & 1u;
    float col[32][VEC], last_out[VEC];
    if constexpr (!COMMIT) for (u32 c = 0u; c < VEC; c++) last_out[c] = 0.0f;
    u64 base = u64(sh) * u64(key_width) * u64(width) + u64(j0);
    bool f2_ok = (VEC == 2u) && (j0 + VEC <= v_end) && ((width & 1u) == 0u) && ((j0 & 1u) == 0u);
    bool st_f2 = f2_ok && delta_aligned(state, 7ull), kp_f2 = f2_ok && delta_aligned(keep, 7ull);
    bool v_f2 = f2_ok && delta_aligned(v, v_bf16 ? 3ull : 7ull), o_f2 = !COMMIT && f2_ok && delta_aligned(out, o_bf16 ? 3ull : 7ull);
    bool qkd_f2 = (key_width == 128u) && (THREADS == 64u) && (decay_step == 1u) && ((decay_stride & 1u) == 0u) &&
        (COMMIT || delta_aligned(q, q_bf16 ? 3ull : 7ull)) && delta_aligned(k, k_bf16 ? 3ull : 7ull) && delta_aligned(decay, d_bf16 ? 3ull : 7ull);
    u32 loaded = 0u, prev = 0u, buf = 0u;
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        u32 pos = positions[r];
        bool first = (loaded == 0u);
        if (first) {
            loaded = 1u;
            if (pos == 0u) delta_zero_col<VEC>(col);
            else if (st_f2) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    float2 f2 = (i < k_len) ? delta_ld_state_f2(state + base + u64(k_off + i) * u64(width)) : make_float2(0.0f, 0.0f);
                    col[i][0] = f2.x; col[i][VEC - 1u] = f2.y;
                }
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) for (u32 c = 0u; c < VEC; c++)
                    col[i][c] = (i < k_len && (j0 + c) < v_end) ? delta_ld_state_f(state + base + u64(k_off + i) * u64(width) + c) : 0.0f;
            }
        } else if (pos == 0u && prev != 0u) delta_zero_col<VEC>(col);
        u64 row_h = u64(r) * u64(heads) + h, o_base = row_h * u64(width);
        if (first || pos != prev) {
            u64 qk_base = (u64(r) * u64(kv_heads) + kh) * u64(key_width), d_base = row_h * u64(decay_stride);
            if (qkd_f2) {
                u32 i0 = tid << 1u, qq = i0 >> 5u, qi = i0 & 31u;
                if constexpr (!COMMIT) { float2 q2 = delta_load_f2(q, qk_base + i0, q_bf16); s_q[buf][qq][qi] = q2.x; s_q[buf][qq][qi + 1u] = q2.y; }
                float2 k2 = delta_load_f2(k, qk_base + i0, k_bf16), d2 = delta_load_f2(decay, d_base + i0, d_bf16);
                s_k[buf][qq][qi] = k2.x; s_k[buf][qq][qi + 1u] = k2.y;
                s_g[buf][qq][qi] = __expf(d2.x); s_g[buf][qq][qi + 1u] = __expf(d2.y);
            } else {
                #pragma unroll
                for (u32 idx = tid; idx < 128u; idx += THREADS) if (idx < key_width) {
                    u32 qq = (k_q_w == 32u) ? (idx >> 5u) : (idx / k_q_w), qi = (k_q_w == 32u) ? (idx & 31u) : (idx - qq * k_q_w);
                    if constexpr (!COMMIT) s_q[buf][qq][qi] = delta_load_f(q, qk_base + idx, q_bf16);
                    s_k[buf][qq][qi] = delta_load_f(k, qk_base + idx, k_bf16);
                    s_g[buf][qq][qi] = __expf(delta_load_f(decay, d_base + u64(idx * decay_step), d_bf16));
                }
            }
            float rate_val = delta_load_f(rate, row_h, r_bf16), v_val[VEC];
            if (v_f2) { float2 vf = delta_load_f2(v, o_base + j0, v_bf16); v_val[0] = vf.x; v_val[VEC - 1u] = vf.y; }
            else for (u32 c = 0u; c < VEC; c++) v_val[c] = ((j0 + c) < v_end) ? delta_load_f(v, o_base + j0 + c, v_bf16) : 0.0f;
            if (WARPS > 1u) prim::block_sync(); else __syncwarp();
            const float* sq_ptr = COMMIT ? nullptr : s_q[buf][kh_q];
            if (key_width == 128u) delta_row_step<VEC, true, COMMIT>(col, s_g[buf][kh_q], s_k[buf][kh_q], sq_ptr, v_val, rate_val, scale, k_len, v_sub, last_out);
            else delta_row_step<VEC, false, COMMIT>(col, s_g[buf][kh_q], s_k[buf][kh_q], sq_ptr, v_val, rate_val, scale, k_len, v_sub, last_out);
            prev = pos;
            if (WARPS > 1u) buf ^= 1u; else __syncwarp();
        }
        if constexpr (!COMMIT) if (kh_q == 0u) {
            if (o_f2) delta_store_f2(out, o_base + j0, last_out[0], last_out[VEC - 1u], o_bf16);
            else for (u32 c = 0u; c < VEC; c++) if ((j0 + c) < v_end) delta_store_f(out, o_base + j0 + c, last_out[c], o_bf16);
        }
    }
    if (loaded != 0u && (COMMIT || ((bf16_mask >> 6u) & 1u) != 0u)) {
        if (kp_f2) {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len)
                __stcs(reinterpret_cast<float2*>(keep + base + u64(k_off + i) * u64(width)), make_float2(col[i][0], col[i][VEC - 1u]));
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len) for (u32 c = 0u; c < VEC; c++)
                if ((j0 + c) < v_end) __stcs(keep + base + u64(k_off + i) * u64(width) + c, col[i][c]);
        }
    }
}
extern "C" __global__ __launch_bounds__(FAST_DELTA_DEC_THREADS, FAST_DELTA_DEC_BLK) void tessera_fast_delta_rows(DELTA_ROWS_SIG) {
    constexpr u32 NBUF = (u32(FAST_DELTA_DEC_WARPS) > 1u) ? 2u : 1u;
    // Padded quarter buffers avoid shared-memory bank conflicts.
    __shared__ float s_q[NBUF][4][33], s_k[NBUF][4][33], s_g[NBUF][4][33];
    fast_delta_rows_impl<false, NBUF>(DELTA_ROWS_ARGS, s_q, s_k, s_g);
}
extern "C" __global__ __launch_bounds__(FAST_DELTA_DEC_THREADS, FAST_DELTA_DEC_BLK) void tessera_fast_delta_commit(DELTA_ROWS_SIG) {
    constexpr u32 NBUF = (u32(FAST_DELTA_DEC_WARPS) > 1u) ? 2u : 1u;
    // Commit skips Q loads and output stores.
    __shared__ float s_k[NBUF][4][33], s_g[NBUF][4][33];
    fast_delta_rows_impl<true, NBUF>(DELTA_ROWS_ARGS, nullptr, s_k, s_g);
}

// Pass 1: Parallel chunk prep (grid = n_chunks x.
extern "C" __global__ __launch_bounds__(FAST_DELTA_WY_THREADS, FAST_DELTA_WY_BLK) void tessera_fast_delta_prep(
    DELTA_COMMON_IO, float* scratch,
    u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 bf16_mask) {
    TESSERA_PDL();
    u32 c = blockIdx.x, h = blockIdx.y, r0 = c * 32u;
    if (r0 >= rows || h >= heads) return;
    u32 c_len = (rows - r0 < 32u) ? (rows - r0) : 32u;
    u32 kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u;
    float* dst = scratch + u64(c * heads + h) * CHUNK_WORDS;
    u32* dst_meta = reinterpret_cast<u32*>(dst + OFF_META);
    // 32 KiB static shared memory fits 3 CTAs/SM.
    __shared__ alignas(16) union { u16 k[32][128]; u16 kupd[128][32]; } s_ku;
    __shared__ alignas(16) union {
        float g[32][128];
        struct { u16 q[32][128]; float cs[32]; float eg[32]; float exp_cs[32]; } sc;
        struct { u16 qp[32][128]; u16 kp[32][128]; } kda;
        u16 gt[128][32];
    } s_gu;
    __shared__ alignas(16) union { u32 ok; float a[31][32]; u16 t16[32][32]; } s_Au;
    __shared__ alignas(16) float s_rate[32];
    __shared__ alignas(16) union { u32 ok; float wp[8][128]; u16 p[32][32]; float t[32][32]; } s_matT;
    // Check contiguity across all rows in this chunk.
    u64 pol = delta_pol_evict();
    if (warp == 0u) {
        u32 sl = (lane < c_len) ? __ldg(slots + r0 + lane) : 0u;
        u32 pr = (lane < c_len) ? __ldg(positions + r0 + lane) : 0u;
        u32 s0 = __shfl_sync(0xFFFFFFFFu, sl, 0);
        u32 p0 = __shfl_sync(0xFFFFFFFFu, pr, 0);
        u32 prev_p = __shfl_up_sync(0xFFFFFFFFu, pr, 1);
        bool good = (lane == 0u) || (lane >= c_len) || (sl == s0 && pr != 0u && pr != prev_p);
        u32 ok = __all_sync(0xFFFFFFFFu, good) ? 1u : 0u;
        if (lane == 0u) {
            s_Au.ok = ok;
            dst_meta[0] = s0; dst_meta[1] = p0; dst_meta[2] = c_len; dst_meta[3] = ok;
        }
    }
    prim::block_sync();
    if (s_Au.ok == 0u) return;
    u16 *dst_W = reinterpret_cast<u16*>(dst + OFF_W), *dst_QG = reinterpret_cast<u16*>(dst + OFF_QG);
    u16 *dst_U = reinterpret_cast<u16*>(dst + OFF_U);
    if (tid < 32u) s_rate[tid] = (tid < c_len) ? delta_load_f(rate, u64((r0 + tid) * heads + h), r_bf16) : 0.0f;
    // 1. Load K, eg = exp(decay), stream Q_g and g_last.
    bool sc_tc = (key_width == 128u) && (decay_step == 0u);
    bool vec1 = (key_width == 128u) && (q_bf16 != 0u) && (k_bf16 != 0u) && (d_bf16 != 0u) &&
        (decay_step == 1u) && ((decay_stride & 7u) == 0u) &&
        delta_aligned(q, 15ull) && delta_aligned(k, 15ull) && delta_aligned(decay, 15ull);
    bool kda_tc = false;
    float my_exp_half = 1.0f;
    if (sc_tc) {
        if (warp == 0u) {
            float dv = (lane < c_len) ? fmaxf(delta_load_f(decay, u64((r0 + lane) * heads + h) * u64(decay_stride), d_bf16), -1000.0f) : 0.0f;
            s_gu.sc.eg[lane] = (lane < c_len) ? __expf(dv) : 1.0f;
            float ps = dv;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                float up = __shfl_up_sync(0xFFFFFFFFu, ps, off);
                if (lane >= off) ps += up;
            }
            s_gu.sc.cs[lane] = ps;
            s_gu.sc.exp_cs[lane] = __expf(ps);
        }
        prim::block_sync();
        if ((q_bf16 != 0u) && (k_bf16 != 0u) && delta_aligned(q, 15ull) && delta_aligned(k, 15ull)) {
            u32 hw = tid >> 4u, t_base = hw << 2u, c8 = (tid & 15u) << 3u;
            #pragma unroll
            for (u32 dt = 0u; dt < 4u; dt++) {
                u32 t = t_base + dt, sw = delta_sw_k(t, c8);
                uint4* qg_dst = reinterpret_cast<uint4*>(dst_QG + t * 128u + sw);
                if (t < c_len) {
                    u64 qk_base = u64((r0 + t) * kv_heads + kh) * 128ull + c8;
                    uint4 qr = delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(q) + qk_base), pol);
                    uint4 kr = delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(k) + qk_base), pol);
                    *reinterpret_cast<uint4*>(&s_gu.sc.q[t][sw]) = qr;
                    *reinterpret_cast<uint4*>(&s_ku.k[t][sw]) = kr;
                    float pt = s_gu.sc.exp_cs[t], qf[8];
                    delta_unpack8(qr, qf);
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; e++) qf[e] *= pt;
                    *qg_dst = delta_pack8(qf);
                } else {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_gu.sc.q[t][sw]) = z;
                    *reinterpret_cast<uint4*>(&s_ku.k[t][sw]) = z;
                    *qg_dst = z;
                }
            }
            if (hw == 7u) {
                float pl = s_gu.sc.exp_cs[31];
                *reinterpret_cast<float4*>(dst + OFF_GLAST + c8) = make_float4(pl, pl, pl, pl);
                *reinterpret_cast<float4*>(dst + OFF_GLAST + c8 + 4u) = make_float4(pl, pl, pl, pl);
            }
        } else {
            for (u32 t = 0u; t < 32u; t++) {
                u32 sw = delta_sw_k(t, tid);
                if (t < c_len) {
                    u64 qk_base = u64((r0 + t) * kv_heads + kh) * 128ull + tid;
                    u16 q16 = q_bf16 ? __ldg(static_cast<const u16*>(q) + qk_base)
                                     : delta_f2bf16(__ldg(static_cast<const float*>(q) + qk_base));
                    u16 k16 = k_bf16 ? __ldg(static_cast<const u16*>(k) + qk_base)
                                     : delta_f2bf16(__ldg(static_cast<const float*>(k) + qk_base));
                    s_gu.sc.q[t][sw] = q16; s_ku.k[t][sw] = k16;
                    dst_QG[t * 128u + sw] = delta_f2mma(delta_bf162f(q16) * s_gu.sc.exp_cs[t]);
                } else { s_gu.sc.q[t][sw] = 0u; s_ku.k[t][sw] = 0u; dst_QG[t * 128u + sw] = 0u; }
            }
            (dst + OFF_GLAST)[tid] = s_gu.sc.exp_cs[31];
        }
    } else if (vec1) {
        u32 hw = tid >> 4u, hl = tid & 15u, t_base = hw << 2u, c8 = hl << 3u;
        uint4 d_raw[4];
        float lsum[8] = {0.0f};
        bool bad = false;
        #pragma unroll
        for (u32 dt = 0u; dt < 4u; dt++) {
            u32 t = t_base + dt;
            if (t < c_len) {
                u64 d_base = u64((r0 + t) * heads + h) * u64(decay_stride) + c8;
                d_raw[dt] = delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(decay) + d_base), pol);
                float df[8];
                delta_unpack8(d_raw[dt], df);
                #pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    if (!(df[e] <= 0.0f)) bad = true;
                    lsum[e] += df[e];
                }
            } else {
                d_raw[dt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        *reinterpret_cast<float4*>(&s_matT.wp[hw][c8]) = make_float4(lsum[0], lsum[1], lsum[2], lsum[3]);
        *reinterpret_cast<float4*>(&s_matT.wp[hw][c8 + 4u]) = make_float4(lsum[4], lsum[5], lsum[6], lsum[7]);
        prim::block_sync();
        float lp[8] = {0.0f}, tot[8] = {0.0f};
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            float4 wp0 = *reinterpret_cast<const float4*>(&s_matT.wp[w][c8]);
            float4 wp1 = *reinterpret_cast<const float4*>(&s_matT.wp[w][c8 + 4u]);
            tot[0] += wp0.x; tot[1] += wp0.y; tot[2] += wp0.z; tot[3] += wp0.w;
            tot[4] += wp1.x; tot[5] += wp1.y; tot[6] += wp1.z; tot[7] += wp1.w;
            if (w < hw) {
                lp[0] += wp0.x; lp[1] += wp0.y; lp[2] += wp0.z; lp[3] += wp0.w;
                lp[4] += wp1.x; lp[5] += wp1.y; lp[6] += wp1.z; lp[7] += wp1.w;
            }
        }
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) if (!(tot[e] >= KDA_EXP_MIN)) bad = true;
        if (bad) s_Au.ok = 0u;
        float tsum = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++) tsum += s_matT.wp[w][tid];
        my_exp_half = __expf(0.5f * tsum);
        prim::block_sync();
        kda_tc = (s_Au.ok != 0u);
        if (kda_tc) {
            delta_kda_stage(
                q, k, d_raw, lp, tot, s_gu.kda.qp, s_gu.kda.kp, s_ku.k,
                dst_QG, dst + OFF_GLAST, r0, c_len, kv_heads, kh, hw, hl, pol);
        } else {
            float p8[8];
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) p8[e] = __expf(lp[e]);
            #pragma unroll
            for (u32 dt = 0u; dt < 4u; dt++) {
                u32 t = t_base + dt;
                uint4* qg_dst = reinterpret_cast<uint4*>(dst_QG + t * 128u + delta_sw_k(t, c8));
                if (t < c_len) {
                    u64 qk_base = u64((r0 + t) * kv_heads + kh) * 128ull + c8;
                    float df[8], qf[8], g[8], qgo[8];
                    delta_unpack8(d_raw[dt], df);
                    delta_unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(q) + qk_base)), qf);
                    *reinterpret_cast<uint4*>(&s_ku.k[t][c8]) =
                        __ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(k) + qk_base));
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; e++) {
                        g[e] = __expf(df[e]);
                        p8[e] *= g[e];
                        qgo[e] = qf[e] * p8[e];
                    }
                    *reinterpret_cast<float4*>(&s_gu.g[t][c8]) = make_float4(g[0], g[1], g[2], g[3]);
                    *reinterpret_cast<float4*>(&s_gu.g[t][c8 + 4u]) = make_float4(g[4], g[5], g[6], g[7]);
                    *qg_dst = delta_pack8(qgo);
                } else {
                    *reinterpret_cast<uint4*>(&s_ku.k[t][c8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<float4*>(&s_gu.g[t][c8]) = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                    *reinterpret_cast<float4*>(&s_gu.g[t][c8 + 4u]) = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                    *qg_dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (hw == 7u) {
                *reinterpret_cast<float4*>(dst + OFF_GLAST + c8) = make_float4(p8[0], p8[1], p8[2], p8[3]);
                *reinterpret_cast<float4*>(dst + OFF_GLAST + c8 + 4u) = make_float4(p8[4], p8[5], p8[6], p8[7]);
            }
        }
    } else {
        float pre = 1.0f;
        for (u32 t = 0u; t < 32u; t++) {
            u32 sw = delta_sw_k(t, tid);
            if (t < c_len && tid < key_width) {
                u32 r = r0 + t, row_h = r * heads + h;
                u64 qk_base = u64(r * kv_heads + kh) * u64(key_width), d_base = u64(row_h) * u64(decay_stride);
                u16 q16 = q_bf16 ? __ldg(static_cast<const u16*>(q) + qk_base + tid)
                                 : delta_f2bf16(__ldg(static_cast<const float*>(q) + qk_base + tid));
                s_ku.k[t][tid] = k_bf16 ? __ldg(static_cast<const u16*>(k) + qk_base + tid)
                                        : delta_f2bf16(__ldg(static_cast<const float*>(k) + qk_base + tid));
                float gt = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
                s_gu.g[t][tid] = gt;
                pre *= gt;
                dst_QG[t * 128u + sw] = delta_f2mma(delta_bf162f(q16) * pre);
            } else { s_ku.k[t][tid] = 0u; s_gu.g[t][tid] = 1.0f; dst_QG[t * 128u + sw] = 0u; }
        }
        (dst + OFF_GLAST)[tid] = pre;
    }
    prim::block_sync();
    // 2. Lower P and strict lower A.
    if (sc_tc) {
        delta_prep_tc_pa<false>(s_gu.sc.q, s_ku.k, s_ku.k, s_gu.sc.cs, s_rate, s_matT.p, s_Au.a, warp, lane, c_len);
    } else if (kda_tc) {
        delta_prep_tc_pa<true>(s_gu.kda.qp, s_gu.kda.kp, s_ku.k, nullptr, s_rate, s_matT.p, s_Au.a, warp, lane, c_len);
    } else {
    u32 hw = tid >> 4u, hl = tid & 15u, d0 = hl << 3u;
    u32 hmask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    bool q_vec = (q_bf16 != 0u) && (key_width == 128u) && delta_aligned(q, 15ull);
    for (u32 p_idx = 0u; p_idx < 4u; p_idx++) {
        u32 i = (p_idx == 0u) ? hw : (p_idx == 1u) ? (31u - hw) : (p_idx == 2u) ? (8u + hw) : (23u - hw);
        if (i < c_len) {
            float bi = s_rate[i], qi[8], ki[8], dec[8];
            u64 qb = u64((r0 + i) * kv_heads + kh) * u64(key_width);
            if (q_vec) {
                delta_unpack_u4(__ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(q) + qb + d0)), qi);
            } else {
                #pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 d = d0 + e;
                    u16 q16 = (d < key_width)
                        ? (q_bf16 ? __ldg(static_cast<const u16*>(q) + qb + d)
                                  : delta_f2bf16(__ldg(static_cast<const float*>(q) + qb + d)))
                        : u16(0u);
                    qi[e] = delta_bf162f(q16);
                }
            }
            delta_unpack_u4(*reinterpret_cast<const uint4*>(&s_ku.k[i][d0]), ki);
            float dp0 = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) dp0 = fmaf(qi[e], ki[e], dp0);
            #pragma unroll
            for (u32 off = 8u; off > 0u; off >>= 1u) dp0 += __shfl_xor_sync(hmask, dp0, off);
            if (hl == 0u) { s_matT.p[i][i] = delta_f2mma(dp0); if (i > 0u) s_Au.a[i - 1u][i] = 0.0f; }
            if (i > 0u) {
                float4 gi0 = *reinterpret_cast<const float4*>(&s_gu.g[i][d0]);
                float4 gi1 = *reinterpret_cast<const float4*>(&s_gu.g[i][d0 + 4u]);
                dec[0] = gi0.x; dec[1] = gi0.y; dec[2] = gi0.z; dec[3] = gi0.w;
                dec[4] = gi1.x; dec[5] = gi1.y; dec[6] = gi1.z; dec[7] = gi1.w;
                for (int jj = int(i) - 1; jj >= 0; jj--) {
                    u32 ju = u32(jj);
                    float kj[8], dp = 0.0f, da = 0.0f;
                    delta_unpack_u4(*reinterpret_cast<const uint4*>(&s_ku.k[ju][d0]), kj);
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; e++) {
                        float ev = dec[e] * kj[e];
                        dp = fmaf(qi[e], ev, dp); da = fmaf(ki[e], ev, da);
                    }
                    #pragma unroll
                    for (u32 off = 8u; off > 0u; off >>= 1u) {
                        dp += __shfl_xor_sync(hmask, dp, off); da += __shfl_xor_sync(hmask, da, off);
                    }
                    if (hl == 0u) { s_matT.p[i][ju] = delta_f2mma(dp); s_Au.a[i - 1u][ju] = bi * da; }
                    if (jj > 0) {
                        float4 g0 = *reinterpret_cast<const float4*>(&s_gu.g[ju][d0]);
                        float4 g1 = *reinterpret_cast<const float4*>(&s_gu.g[ju][d0 + 4u]);
                        dec[0] *= g0.x; dec[1] *= g0.y; dec[2] *= g0.z; dec[3] *= g0.w;
                        dec[4] *= g1.x; dec[5] *= g1.y; dec[6] *= g1.z; dec[7] *= g1.w;
                    }
                }
            }
            if (hl > i) { s_matT.p[i][hl] = 0u; if (i > 0u) s_Au.a[i - 1u][hl] = 0.0f; }
            if (hl + 16u > i) { s_matT.p[i][hl + 16u] = 0u; if (i > 0u) s_Au.a[i - 1u][hl + 16u] = 0.0f; }
        } else {
            s_matT.p[i][hl] = 0u; s_matT.p[i][hl + 16u] = 0u;
            if (i > 0u) { s_Au.a[i - 1u][hl] = 0.0f; s_Au.a[i - 1u][hl + 16u] = 0.0f; }
        }
    }
    }
    prim::block_sync();
    {
        u32 pr = tid >> 2u, pc8 = tid & 3u;
        reinterpret_cast<uint4*>(dst + OFF_P)[(pr << 2u) | (pc8 ^ ((pr >> 1u) & 3u))] =
            *reinterpret_cast<const uint4*>(&s_matT.p[pr][pc8 << 3u]);
    }
    prim::block_sync();
    // 3. Parallel 4-warp FP32 block inversion T = (I + A)^-1.
    delta_inv_t(s_Au.a, s_matT.t, tid, warp, lane, c_len);
    // 4. Transposed K_upd and K_beta_g.
    if (decay_step == 0u) {
        if (tid < 32u) s_Au.a[0][tid] = sc_tc ? s_gu.sc.eg[tid] : s_gu.g[tid][0];
        prim::block_sync();
    }
    u32 kupd_p[16], kbg_p[16], p_off = (tid >> 3u) & 3u;
    if (kda_tc) {
        delta_pack_kupd_kbg_kda(s_ku.k, s_gu.kda.kp, s_rate, my_exp_half, tid, c_len, p_off, kupd_p, kbg_p);
    } else {
        delta_pack_kupd_kbg_gen(
            s_ku.k, s_gu.g, s_Au.a[0], s_rate, sc_tc, decay_step, key_width, tid, c_len, kupd_p, kbg_p);
    }
    prim::block_sync();
    u32* s_kupd32 = reinterpret_cast<u32*>(s_ku.kupd[tid]);
    u32* s_gt32 = reinterpret_cast<u32*>(s_gu.gt[tid]);
    u32 rot = kda_tc ? p_off : 0u;
    u32 sw_gt = ((tid >> 1u) & 3u) << 2u;
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        u32 p = (i + rot) & 15u;
        s_kupd32[p ^ sw_gt] = kupd_p[i];
        s_gt32[p ^ sw_gt] = kbg_p[i];
    }
    #pragma unroll
    for (u32 i = tid; i < 512u; i += 128u) {
        u32 tr = i >> 4u, tc = (i & 15u) << 1u;
        float f0 = (tr < c_len && tc <= tr) ? s_matT.t[tr][tc] : 0.0f;
        float f1 = (tr < c_len && tc + 1u <= tr) ? s_matT.t[tr][tc + 1u] : 0.0f;
        *reinterpret_cast<u32*>(&s_Au.t16[tr][delta_sw32(tr, tc)]) = delta_pack_bf16(f0, f1);
    }
    prim::block_sync();
    uint4* kd = reinterpret_cast<uint4*>(dst + OFF_KUPD);
    const uint4* ks_in = reinterpret_cast<const uint4*>(s_ku.kupd);
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 idx = tid + i * 128u;
        kd[idx] = ks_in[idx];
    }
    bool v_fast = (v_bf16 != 0u) && (width == 128u) && delta_aligned(v, 15ull);
    uint4 v_raw[4];
    if (v_fast) {
        u32 t_base = (tid >> 4u) << 2u, c8 = (tid & 15u) << 3u;
        #pragma unroll
        for (u32 dt = 0u; dt < 4u; dt++) {
            u32 t = t_base + dt;
            u64 v_off = u64((r0 + t) * heads + h) * 128ull + c8;
            v_raw[dt] = (t < c_len)
                ? delta_ld_stream4(reinterpret_cast<const uint4*>(static_cast<const u16*>(v) + v_off), pol)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    prim::block_sync();
    // 5. BF16 Tensor-Core W = T @ K_beta_g -> dst_W[32][128].
    delta_tri_tc<true>(s_Au.t16, s_gu.gt, s_ku.k, dst_W, c_len, key_width, tid, warp, lane);
    prim::block_sync();
    // 6. Coalesced V load, transpose, and TC U = T @ V_beta.
    if (v_fast) {
        u32 t_base = (tid >> 4u) << 2u, c8 = (tid & 15u) << 3u;
        #pragma unroll
        for (u32 dt = 0u; dt < 4u; dt++) {
            u32 t = t_base + dt;
            *reinterpret_cast<uint4*>(&s_ku.k[t][delta_sw_k(t, c8)]) = v_raw[dt];
        }
    } else {
        for (u32 t = 0u; t < 32u; t++) {
            u64 v_off = u64((r0 + t) * heads + h) * u64(width) + tid;
            s_ku.k[t][delta_sw_k(t, tid)] = (t < c_len && tid < width)
                ? delta_f2mma(delta_load_f(v, v_off, v_bf16))
                : u16(0u);
        }
    }
    prim::block_sync();
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        u32 p = (i + p_off) & 15u, t0 = p * 2u, t1 = t0 + 1u;
        float f0 = (t0 < c_len && tid < width)
            ? (delta_mma2f(s_ku.k[t0][delta_sw_k(t0, tid)]) * s_rate[t0]) : 0.0f;
        float f1 = (t1 < c_len && tid < width)
            ? (delta_mma2f(s_ku.k[t1][delta_sw_k(t1, tid)]) * s_rate[t1]) : 0.0f;
        s_gt32[p ^ sw_gt] = delta_pack_bf16(f0, f1);
    }
    prim::block_sync();
    delta_tri_tc<false>(s_Au.t16, s_gu.gt, s_ku.k, dst_U, c_len, width, tid, warp, lane);
}

// Pass 2: 4-way V-split Blackwell Tensor-Core inter-chunk state recurrence.
extern "C" __global__ __launch_bounds__(FAST_DELTA_WY_THREADS, FAST_DELTA_REC_BLK) void tessera_fast_delta_rec(
    DELTA_COMMON_IO, const float* state, const float* scratch, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 bf16_mask) {
    TESSERA_PDL();
    u32 v_tile = blockIdx.x, sh = blockIdx.y, v_off = v_tile * REC_V;
    if (sh >= seqs * heads || v_off >= width) return;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, rg = lane >> 2u, col = (lane & 3u) << 1u, k_base = warp * 32u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u, o_bf16 = (bf16_mask >> 5u) & 1u;
    bool o_f2 = ((width & 1u) == 0u) && delta_aligned(out, o_bf16 ? 3ull : 7ull);
    // 29,312 B static shared memory fits 3 CTAs/SM.
    __shared__ alignas(16) union { u16 buf[32][128]; struct { float q[128], k[128], g[128], v[REC_V]; } seq; } s_u;
    __shared__ alignas(16) struct { struct { u16 p[32][32]; float g_last[128]; } post; } s_m;
    __shared__ u16 s_ut_t[REC_V][32];
    __shared__ float s_red[4][32][REC_V], s_last_out[REC_V];
    float s_reg[2][REC_NC][4];
    u64 state_base = u64(sh) * u64(key_width) * u64(width);
    u32 loaded = 0u, prev = 0u, n_chunks = (rows + 31u) >> 5u;
    for (u32 c = 0u; c < n_chunks; c++) {
        u32 r0 = c * 32u, c_len = (rows - r0 < 32u) ? (rows - r0) : 32u;
        const float* src = scratch + u64(c * heads + h) * CHUNK_WORDS;
        const u32* meta = reinterpret_cast<const u32*>(src + OFF_META);
        u32 c_slot = meta[0], c_pos0 = meta[1], c_ok = (meta[3] == 1u) ? 1u : 0u;
        if (c_ok != 0u && c_slot != s) continue;

        if (c_ok == 0u || (loaded != 0u && c_pos0 == prev)) {
            // Ragged / mixed-slot / mid-chunk-reset exact sequential fallback for.
            for (u32 t = 0u; t < c_len; t++) {
                u32 r = r0 + t;
                if (slots[r] != s) continue;
                u32 pos = positions[r];
                bool first = (loaded == 0u);
                delta_init_sreg(s_reg, loaded, pos, prev, state, state_base, k_base, rg, v_off, col, key_width, width);
                u64 row_h = u64(r) * u64(heads) + h, o_base = row_h * u64(width);
                if (first || pos != prev) {
                    u64 qk_base = (u64(r) * u64(kv_heads) + kh) * u64(key_width), d_base = row_h * u64(decay_stride);
                    if (tid < key_width) {
                        s_u.seq.q[tid] = delta_load_f(q, qk_base + tid, q_bf16); s_u.seq.k[tid] = delta_load_f(k, qk_base + tid, k_bf16);
                        s_u.seq.g[tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
                    }
                    if (tid < REC_V) s_u.seq.v[tid] = (v_off + tid < width) ? delta_load_f(v, o_base + v_off + tid, v_bf16) : 0.0f;
                    float r_val = delta_load_f(rate, row_h, r_bf16);
                    prim::block_sync();
                    if (lane < REC_V) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float g0 = (kr0 < key_width) ? s_u.seq.g[kr0] : 0.0f, g8 = (kr8 < key_width) ? s_u.seq.g[kr8] : 0.0f;
                        float k0 = (kr0 < key_width) ? s_u.seq.k[kr0] : 0.0f, k8 = (kr8 < key_width) ? s_u.seq.k[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < REC_NC; nc++) {
                            s_reg[mr][nc][0] *= g0; s_reg[mr][nc][1] *= g0; s_reg[mr][nc][2] *= g8; s_reg[mr][nc][3] *= g8;
                            delta_warp_red(s_reg[mr][nc][0] * k0 + s_reg[mr][nc][2] * k8, s_reg[mr][nc][1] * k0 + s_reg[mr][nc][3] * k8, s_red, warp, rg, nc * 8u + col);
                        }
                    }
                    prim::block_sync();
                    if (tid < REC_V) s_u.seq.v[tid] = (s_u.seq.v[tid] - (s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid])) * r_val;
                    prim::block_sync();
                    if (lane < REC_V) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float k0 = (kr0 < key_width) ? s_u.seq.k[kr0] : 0.0f, k8 = (kr8 < key_width) ? s_u.seq.k[kr8] : 0.0f;
                        float q0 = (kr0 < key_width) ? s_u.seq.q[kr0] : 0.0f, q8 = (kr8 < key_width) ? s_u.seq.q[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < REC_NC; nc++) {
                            float dv0 = s_u.seq.v[nc * 8u + col], dv1 = s_u.seq.v[nc * 8u + col + 1u];
                            s_reg[mr][nc][0] = fmaf(k0, dv0, s_reg[mr][nc][0]); s_reg[mr][nc][1] = fmaf(k0, dv1, s_reg[mr][nc][1]);
                            s_reg[mr][nc][2] = fmaf(k8, dv0, s_reg[mr][nc][2]); s_reg[mr][nc][3] = fmaf(k8, dv1, s_reg[mr][nc][3]);
                            delta_warp_red(s_reg[mr][nc][0] * q0 + s_reg[mr][nc][2] * q8, s_reg[mr][nc][1] * q0 + s_reg[mr][nc][3] * q8, s_red, warp, rg, nc * 8u + col);
                        }
                    }
                    prim::block_sync();
                    if (tid < REC_V) s_last_out[tid] = (s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid]) * scale;
                    prev = pos; prim::block_sync();
                }
                if (tid < REC_V && (v_off + tid) < width) delta_store_f(out, o_base + v_off + tid, s_last_out[tid], o_bf16);
            }
            continue;
        }
        delta_init_sreg(s_reg, loaded, c_pos0, prev, state, state_base, k_base, rg, v_off, col, key_width, width);
        delta_load_buf_sw(src + OFF_W, s_u.buf, tid);
        reinterpret_cast<uint4*>(s_m.post.p)[tid] = __ldg(reinterpret_cast<const uint4*>(src + OFF_P) + tid);
        s_m.post.g_last[tid] = __ldg(src + OFF_GLAST + tid);
        u32 sb[2][REC_NC][2];
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            #pragma unroll
            for (u32 nc = 0u; nc < REC_NC; nc++) {
                sb[mr][nc][0] = delta_movm_t(delta_pack_bf16(s_reg[mr][nc][0], s_reg[mr][nc][1]));
                sb[mr][nc][1] = delta_movm_t(delta_pack_bf16(s_reg[mr][nc][2], s_reg[mr][nc][3]));
            }
        }
        prim::block_sync();
        delta_tile_half(s_u.buf, sb, s_red, warp, rg, col, k_base, 0u);
        delta_tile_half(s_u.buf, sb, s_red, warp, rg, col, k_base, 16u);
        prim::block_sync();
        delta_load_buf_sw(src + OFF_QG, s_u.buf, tid);
        {
            constexpr u32 VSH = (REC_V == 32u) ? 4u : 3u, TOT = 16u * REC_V;
            const u32* u32_in = reinterpret_cast<const u32*>(src + OFF_U) + ((v_off >> 5u) << 9u);
            u32 sub_u = (v_off & 31u) >> 1u;
            #pragma unroll
            for (u32 i = tid; i < TOT; i += 128u) {
                u32 tr = i >> VSH, vc0 = (i & ((1u << VSH) - 1u)) << 1u;
                u32 sw0 = delta_red_sw(tr, vc0), sw1 = sw0 ^ 1u;
                float val0 = s_red[0][tr][sw0] + s_red[1][tr][sw0] + s_red[2][tr][sw0] + s_red[3][tr][sw0];
                float val1 = s_red[0][tr][sw1] + s_red[1][tr][sw1] + s_red[2][tr][sw1] + s_red[3][tr][sw1];
                u32 u_idx = (REC_V == 32u) ? i : ((tr << 4u) | (sub_u + (vc0 >> 1u)));
#if defined(FAST_DELTA_U_STREAM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                u32 raw = __ldcs(u32_in + u_idx);
#else
                u32 raw = __ldg(u32_in + u_idx);
#endif
                float uv0 = __uint_as_float(raw << 16u), uv1 = __uint_as_float(raw & 0xFFFF0000u);
                s_ut_t[vc0][delta_sw32(vc0, tr)] = (tr < c_len) ? delta_f2mma(uv0 - val0) : u16(0u);
                s_ut_t[vc0 + 1u][delta_sw32(vc0 + 1u, tr)] = (tr < c_len) ? delta_f2mma(uv1 - val1) : u16(0u);
            }
        }
        prim::block_sync();
        delta_tile_half(s_u.buf, sb, s_red, warp, rg, col, k_base, 0u);
        delta_tile_half(s_u.buf, sb, s_red, warp, rg, col, k_base, 16u);
        prim::block_sync();
        delta_load_kt_sw(src + OFF_KUPD, s_u.buf, tid);
        {
            constexpr u32 VSH = (REC_V == 32u) ? 5u : 4u, TOT = 32u * REC_V;
            #pragma unroll
            for (u32 i = tid; i < TOT; i += 128u) {
                u32 tr = i >> VSH, vc = i & (REC_V - 1u), sw = delta_red_sw(tr, vc);
                s_red[0][tr][sw] = s_red[0][tr][sw] + s_red[1][tr][sw] + s_red[2][tr][sw] + s_red[3][tr][sw];
            }
        }
        prim::block_sync();
        constexpr u32 C2_NC = REC_NC / 2u;
        u32 t_half = warp >> 1u, t_off = t_half * 16u, v_half = (warp & 1u) * (REC_V / 2u);
        float oa[C2_NC][4];
        #pragma unroll
        for (u32 nc = 0u; nc < C2_NC; nc++) {
            u32 vc0 = v_half + nc * 8u + col, r0 = t_off + rg, r1 = r0 + 8u;
            u32 sq0 = delta_red_sw(r0, vc0), sq1 = delta_red_sw(r1, vc0);
            oa[nc][0] = s_red[0][r0][sq0]; oa[nc][1] = s_red[0][r0][sq0 ^ 1u];
            oa[nc][2] = s_red[0][r1][sq1]; oa[nc][3] = s_red[0][r1][sq1 ^ 1u];
        }
        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) if (ks <= t_half) {
            u32 m0 = ks * 16u + col, m8 = m0 + 8u, t0 = t_off + rg, t1 = t0 + 8u;
            u32 a[4] = {
                delta_u32(&s_m.post.p[t0][delta_sw32(t0, m0)]), delta_u32(&s_m.post.p[t1][delta_sw32(t1, m0)]),
                delta_u32(&s_m.post.p[t0][delta_sw32(t0, m8)]), delta_u32(&s_m.post.p[t1][delta_sw32(t1, m8)])
            };
            #pragma unroll
            for (u32 nc = 0u; nc < C2_NC; nc++) {
                u32 vr = v_half + nc * 8u + rg;
                u32 b[2] = {
                    delta_u32(&s_ut_t[vr][delta_sw32(vr, m0)]),
                    delta_u32(&s_ut_t[vr][delta_sw32(vr, m8)])
                };
                delta_mma_bf16(oa[nc], a, b);
            }
        }
        #pragma unroll
        for (u32 nc = 0u; nc < C2_NC; nc++) {
            u32 lv = v_half + nc * 8u + col, t0 = t_off + rg;
            delta_emit_row(out, s_last_out, r0, t0, c_len, heads, h, width, v_off, lv, oa[nc][0], oa[nc][1], scale, o_bf16, o_f2);
            delta_emit_row(out, s_last_out, r0, t0 + 8u, c_len, heads, h, width, v_off, lv, oa[nc][2], oa[nc][3], scale, o_bf16, o_f2);
        }
        const u16 (*s_kt)[32] = reinterpret_cast<const u16 (*)[32]>(s_u.buf);
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 km = k_base + mr * 16u;
            float g0 = s_m.post.g_last[km + rg], g8 = s_m.post.g_last[km + rg + 8u];
            #pragma unroll
            for (u32 nc = 0u; nc < REC_NC; nc++) {
                s_reg[mr][nc][0] *= g0; s_reg[mr][nc][1] *= g0; s_reg[mr][nc][2] *= g8; s_reg[mr][nc][3] *= g8;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 t0 = ks * 16u + col, t8 = t0 + 8u, k0 = km + rg, k1 = k0 + 8u;
                u32 a[4] = {
                    delta_u32(&s_kt[k0][delta_sw32(k0, t0)]), delta_u32(&s_kt[k1][delta_sw32(k1, t0)]),
                    delta_u32(&s_kt[k0][delta_sw32(k0, t8)]), delta_u32(&s_kt[k1][delta_sw32(k1, t8)])
                };
                #pragma unroll
                for (u32 nc = 0u; nc < REC_NC; nc++) {
                    u32 vr = nc * 8u + rg;
                    u32 b[2] = {
                        delta_u32(&s_ut_t[vr][delta_sw32(vr, t0)]),
                        delta_u32(&s_ut_t[vr][delta_sw32(vr, t8)])
                    };
                    delta_mma_bf16(s_reg[mr][nc], a, b);
                }
            }
        }
        prev = positions[r0 + c_len - 1u]; prim::block_sync();
    }
    if (loaded == 0u) return;
    bool kp_f2 = ((width & 1u) == 0u) && delta_aligned(keep, 7ull);
    #pragma unroll
    for (u32 mr = 0u; mr < 2u; mr++) {
        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
        u64 r0 = state_base + u64(kr0) * u64(width), r8 = state_base + u64(kr8) * u64(width);
        #pragma unroll
        for (u32 nc = 0u; nc < REC_NC; nc++) {
            u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
            if (kp_f2 && vc1 < width) {
                if (kr0 < key_width) __stcs(reinterpret_cast<float2*>(keep + r0 + vc0), make_float2(s_reg[mr][nc][0], s_reg[mr][nc][1]));
                if (kr8 < key_width) __stcs(reinterpret_cast<float2*>(keep + r8 + vc0), make_float2(s_reg[mr][nc][2], s_reg[mr][nc][3]));
            } else {
                if (kr0 < key_width && vc0 < width) keep[r0 + vc0] = s_reg[mr][nc][0]; if (kr0 < key_width && vc1 < width) keep[r0 + vc1] = s_reg[mr][nc][1];
                if (kr8 < key_width && vc0 < width) keep[r8 + vc0] = s_reg[mr][nc][2]; if (kr8 < key_width && vc1 < width) keep[r8 + vc1] = s_reg[mr][nc][3];
            }
        }
    }
}

#endif
