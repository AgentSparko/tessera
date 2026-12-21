#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef GQA256_MIN_BLOCKS
#define GQA256_MIN_BLOCKS 2
#endif
#ifndef GQA256_NVFP4_MIN_BLOCKS
#if defined(__CUDA_ARCH__)
#define GQA256_NVFP4_MIN_BLOCKS (__CUDA_ARCH__ < 750 ? 2 : 3)
#else
#define GQA256_NVFP4_MIN_BLOCKS 3
#endif
#endif
#ifndef GQA256_REDUCE_MIN_BLOCKS
#define GQA256_REDUCE_MIN_BLOCKS 4
#endif
#ifdef Y_BF16
#define GQA256_RED_NAME bf16_tessera_gqa256_reduce
#else
#define GQA256_RED_NAME tessera_gqa256_reduce
#endif
constexpr u32 GQA256_THREADS = 256u;
constexpr u32 GQA256_REDUCE_THREADS = 128u;
#if defined(X_BF16) && defined(Y_BF16)
#define GQA256_ATTN_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define GQA256_ATTN_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define GQA256_ATTN_NAME(BASE) bf16y_##BASE
#else
#define GQA256_ATTN_NAME(BASE) BASE
#endif

struct alignas(16) gqa256_smem {
    u16 k[16][264];
    u16 v[16][264];
    float red[4][16][16];
    u32 p16[16][8];
    float m[16], l[16], corr[16];
    u32 valid_mask;
};

static __device__ __forceinline__ u32 gqa256_pick(
    const u32* ids, u32 row, u32 picks, u32 from, u32 to, u32 p, u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    u32 c = ids[u64(row) * picks + p];
    return (c >= from && c < to) ? c : 0xFFFFFFFFu;
}

static __device__ __forceinline__ float gqa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ u32 gqa_pack_p(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return attn_pack2<true>(lo * 32768.0f, hi * 32768.0f);
#else
    return attn_pack2<true>(lo, hi);
#endif
}

static __device__ __forceinline__ void gqa_unscale_acc(float acc[4][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        acc[nt][0] *= (1.0f / 32768.0f); acc[nt][1] *= (1.0f / 32768.0f);
        acc[nt][2] *= (1.0f / 32768.0f); acc[nt][3] *= (1.0f / 32768.0f);
    }
#else
    (void)acc;
#endif
}

#if defined(GQA256_FP8_MMA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define GQA_HAVE_FP8_MMA 1
#else
#define GQA_HAVE_FP8_MMA 0
#endif
#ifndef GQA256_FP8_MIN_BLOCKS
#if defined(__CUDA_ARCH__)
#if GQA_HAVE_FP8_MMA
#define GQA256_FP8_MIN_BLOCKS (__CUDA_ARCH__ < 750 ? 2 : (__CUDA_ARCH__ < 1000 ? 3 : 4))
#else
#define GQA256_FP8_MIN_BLOCKS (__CUDA_ARCH__ < 750 ? 2 : 3)
#endif
#else
#define GQA256_FP8_MIN_BLOCKS (GQA_HAVE_FP8_MMA ? 4 : 3)
#endif
#endif

static __device__ __forceinline__ u16 gqa_e4m3x2(float lo, float hi) {
#if GQA_HAVE_FP8_MMA
    u16 out; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi)); return out;
#else
    (void)lo; (void)hi; return 0u;
#endif
}
static __device__ __forceinline__ u32 gqa_pack_e4m3x4(float4 v, float inv) {
    return u32(gqa_e4m3x2(v.x * inv, v.y * inv)) | (u32(gqa_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}
static __device__ __forceinline__ void gqa_mma_fp8(float d[4], const u32 a[4], const u32 b[2]) {
#if GQA_HAVE_FP8_MMA
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}
static __device__ __forceinline__ float4 gqa_load_q4_f32(const mma::x_t* p) {
#if defined(X_BF16)
    uint2 h = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}
static __device__ __forceinline__ float gqa_max4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }

static __device__ __forceinline__ float gqa_fmax(float a, float b) {
    return (a >= b || isnan(a)) ? a : b;
}

static __device__ __forceinline__ void gqa_fp8_pv_half(
    float acc_e[4], float acc_o[4], const u32 p16[16][16], u32 g, u32 t, const u32 r[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    (void)g; (void)t;
    u32 lane = threadIdx.x & 31u, qr = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    u32 qa[2][4];
#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        u32 po = (k << 3u) + (qp << 1u);
        qa[k][0] = p16[qr][po]; qa[k][1] = p16[qr][po + 1u];
        qa[k][2] = p16[qr + 8u][po]; qa[k][3] = p16[qr + 8u][po + 1u];
    }
    mma::Sm70Acc acc_q;
    acc_q.zero();
#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        u32 xe = __byte_perm(r[k << 1u], r[(k << 1u) | 1u], 0x6420u);
        u32 be[2] = {attn_e4m3_f16x2(u16(xe)), attn_e4m3_f16x2(u16(xe >> 16u))}, qbe[2];
        mma::sm70_prep_b(be, qbe, lane);
        acc_q.mma_qp(qa[k], qbe);
    }
    acc_q.flush_add(acc_e, lane);
    acc_q.zero();
#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        u32 xo = __byte_perm(r[k << 1u], r[(k << 1u) | 1u], 0x7531u);
        u32 bo[2] = {attn_e4m3_f16x2(u16(xo)), attn_e4m3_f16x2(u16(xo >> 16u))}, qbo[2];
        mma::sm70_prep_b(bo, qbo, lane);
        acc_q.mma_qp(qa[k], qbo);
    }
    acc_q.flush_add(acc_o, lane);
#else
#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        u32 po = k << 3u;
        u32 ap[4] = {p16[g][po + t], p16[g + 8u][po + t], p16[g][po + t + 4u], p16[g + 8u][po + t + 4u]};
        u32 xe = __byte_perm(r[k << 1u], r[(k << 1u) | 1u], 0x6420u);
        u32 be[2] = {attn_e4m3_f16x2(u16(xe)), attn_e4m3_f16x2(u16(xe >> 16u))};
        attn_mma<false>(acc_e, ap, be);
        u32 xo = __byte_perm(r[k << 1u], r[(k << 1u) | 1u], 0x7531u);
        u32 bo[2] = {attn_e4m3_f16x2(u16(xo)), attn_e4m3_f16x2(u16(xo >> 16u))};
        attn_mma<false>(acc_o, ap, bo);
    }
#endif
}

static __device__ __forceinline__ u32 gqa_e2m1x2_f16x2(u32 byte) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1000)
    u32 h2;
    asm("{.reg .b8 x; cvt.u8.u16 x, %1; cvt.rn.f16x2.e2m1x2 %0, x;}"
        : "=r"(h2) : "h"(static_cast<u16>(byte & 0xFFu)));
    return h2;
#else
    constexpr u64 LUT = 0x464442403E3C3800ull;
    u32 m0 = byte & 7u, m1 = (byte >> 4u) & 7u;
    u32 h0 = ((byte & 0x8u) << 12u) | (u32((LUT >> (m0 << 3u)) & 0xFFull) << 8u);
    u32 h1 = ((byte & 0x80u) << 8u) | (u32((LUT >> (m1 << 3u)) & 0xFFull) << 8u);
    return h0 | (h1 << 16u);
#endif
}

static __device__ __forceinline__ u32 gqa_e4m3_dup(u32 sc_byte) {
    u16 pair = static_cast<u16>((sc_byte & 0xFFu) | ((sc_byte & 0xFFu) << 8u));
    return attn_e4m3_f16x2(pair);
}

static __device__ __forceinline__ u32 gqa_nvfp4_f16x2(u32 byte, u32 sc_f16x2) {
    u32 h2 = gqa_e2m1x2_f16x2(byte);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h2) : "r"(h2), "r"(sc_f16x2));
    return h2;
}

static __device__ __forceinline__ void gqa_nvfp4_grp(
    const u8 row[144], u32 grp, u32& sc_f16x2, u32& q0, u32& q1) {
    u32 off = grp * 9u, wi = off >> 2u, sh = (off & 3u) << 3u;
    const u32* w = reinterpret_cast<const u32*>(row);
    u32 w0 = w[wi], w1 = w[wi + 1u], w2 = w[wi + 2u];
    u32 lo = __funnelshift_r(w0, w1, sh);
    u32 mid = __funnelshift_r(w1, w2, sh);
    sc_f16x2 = gqa_e4m3_dup(lo & 0xFFu);
    q0 = __funnelshift_r(lo, mid, 8u);
    q1 = __funnelshift_r(mid, w2 >> sh, 8u);
}

static __device__ __forceinline__ uint4 gqa_nvfp4_unpack8_f16(u32 q, u32 sc_f16x2) {
    return make_uint4(
        gqa_nvfp4_f16x2(q & 0xFFu, sc_f16x2), gqa_nvfp4_f16x2((q >> 8u) & 0xFFu, sc_f16x2),
        gqa_nvfp4_f16x2((q >> 16u) & 0xFFu, sc_f16x2), gqa_nvfp4_f16x2(q >> 24u, sc_f16x2));
}

struct alignas(16) gqa256_fp8_smem {
    union { u8 v_u8[32][256]; float s[16][4][32]; } sv;
    u8 k_u8[32][256];
#if defined(GQA256_FP8_MMA)
    u16 p8[16][16];
#else
    u32 p16[16][16];
#endif
    float q_scale[16][4];
    u64 row_off[8][32];
    float m[16], l[16], corr[16];
    u32 vmask[8], host_mask[8];
    u32 row, h0, nh, slot, kv_head, from, to, p_begin, p_end, total_tiles;
};

struct alignas(16) gqa256_nvfp4_smem {
    union { u16 v_f16[32][256]; float s[16][4][32]; } sv;
    u8 k_u8[32][144], v_u8[32][144];
    u32 p16[16][16];
    float q_scale[16][4];
    u64 row_off[8][32];
    float m[16], l[16], corr[16];
    u32 vmask[8], host_mask[8];
    u32 row, h0, nh, slot, kv_head, from, to, p_begin, p_end, total_tiles;
};

#if defined(GQA256_FP8_MMA)
static_assert(sizeof(gqa256_fp8_smem) <= 19504u, "gqa256_fp8_smem exceeds GQA256_FP8_MMA_SMEM");
#else
static_assert(sizeof(gqa256_fp8_smem) <= 20016u, "gqa256_fp8_smem exceeds GQA256_FP8_SMEM");
#endif
static_assert(sizeof(gqa256_nvfp4_smem) <= 29232u, "gqa256_nvfp4_smem exceeds GQA256_NVFP4_SMEM");

static __device__ __forceinline__ void gqa_nvfp4_cp(
    const u8* dev, const u8* host, const u64 row_off[32], u32 vmask, u32 hmask, u32 tk, u32 l16, u8 dst[32][144]) {
    if (l16 < 9u) {
        u32 c_off = l16 << 4u;
        if (__builtin_expect(hmask == 0u && vmask == 0xFFFFFFFFu, 1)) {
            attn_cp_async16(&dst[tk][c_off], dev + row_off[tk] + c_off, 16u);
            attn_cp_async16(&dst[tk + 16u][c_off], dev + row_off[tk + 16u] + c_off, 16u);
        } else {
#pragma unroll
            for (u32 it = 0u; it < 2u; it++) {
                u32 rr = tk + (it << 4u);
                if (((vmask >> rr) & 1u) == 0u) attn_cp_async16(&dst[rr][c_off], dev, 0u);
                else if (((hmask >> rr) & 1u) != 0u) *reinterpret_cast<uint4*>(&dst[rr][c_off]) = *reinterpret_cast<const uint4*>(host + row_off[rr] + c_off);
                else attn_cp_async16(&dst[rr][c_off], dev + row_off[rr] + c_off, 16u);
            }
        }
    }
    attn_cp_commit();
}
static __device__ __forceinline__ void gqa_fp8_cp_k(
    const u8* dev, const u8* host, const u64 row_off[32], u32 vmask, u32 hmask, u32 tk, u32 l16, u8 k_u8[32][256]) {
    u32 c_off = l16 << 4u, sw_k = (l16 ^ (tk & 7u)) << 4u;
    if (__builtin_expect(hmask == 0u && vmask == 0xFFFFFFFFu, 1)) {
        attn_cp_async16(&k_u8[tk][sw_k], dev + row_off[tk] + c_off, 16u);
        attn_cp_async16(&k_u8[tk + 16u][sw_k], dev + row_off[tk + 16u] + c_off, 16u);
        attn_cp_commit(); return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u);
        if (((vmask >> rr) & 1u) == 0u) attn_cp_async16(&k_u8[rr][sw_k], dev, 0u);
        else if (((hmask >> rr) & 1u) != 0u) *reinterpret_cast<uint4*>(&k_u8[rr][sw_k]) = *reinterpret_cast<const uint4*>(host + row_off[rr] + c_off);
        else attn_cp_async16(&k_u8[rr][sw_k], dev + row_off[rr] + c_off, 16u);
    }
    attn_cp_commit();
}
static __device__ __forceinline__ void gqa_fp8_load_u4(
    const u8* dev, const u8* host, const u64 row_off[32], u32 vmask, u32 hmask, u32 tk, u32 l16, uint4 out[2]) {
    u64 c_off = u64(l16) << 4u;
    if (__builtin_expect(hmask == 0u && vmask == 0xFFFFFFFFu, 1)) {
        out[0] = __ldg(reinterpret_cast<const uint4*>(dev + row_off[tk] + c_off));
        out[1] = __ldg(reinterpret_cast<const uint4*>(dev + row_off[tk + 16u] + c_off));
        return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u);
        if (((vmask >> rr) & 1u) != 0u) {
            bool is_host = ((hmask >> rr) & 1u) != 0u;
            const u8* p = (is_host ? host : dev) + row_off[rr] + c_off;
            out[it] = is_host ? *reinterpret_cast<const uint4*>(p) : __ldg(reinterpret_cast<const uint4*>(p));
        } else out[it] = make_uint4(0u, 0u, 0u, 0u);
    }
}
template <u64 ROW_BYTES, typename Smem>
static __device__ __forceinline__ void gqa_fp8_resolve_half4(
    const u32* ids, const u32* pt, u32 picks, u32 kv_heads, u32 ctx, u32 sh,
    u32 tile_base, u32 warp, u32 lane, u32 dst_half, Smem& sm) {
    if (warp >= 4u) return;
    u32 p_end = sm.p_end, p = sm.p_begin + ((tile_base + warp) << 5u) + lane;
    u32 c = (p < p_end) ? __ldg(ids + u64(sm.row) * picks + p) : 0xFFFFFFFFu;
    bool ok = (p < p_end) && (c >= sm.from) && (c < sm.to), ih = false;
    u32 vm = __ballot_sync(0xFFFFFFFFu, ok);
    u64 off = ok ? ((kv_row_tier(pt, sm.slot, c, ctx, sh, ih) * kv_heads + sm.kv_head) * ROW_BYTES) : 0ull;
    u32 hm = __ballot_sync(0xFFFFFFFFu, ih), s = dst_half + warp;
    sm.row_off[s][lane] = off;
    if (lane == 0u) { sm.vmask[s] = vm; sm.host_mask[s] = hm; }
}

template <bool FULL, bool FP8_MMA, typename Smem>
static __device__ __forceinline__ void gqa_fp8_softmax_row(
    float sum0, float sum1, u32 vmask, u32 tk, u32 l16, Smem& sm) {
    float x0 = sum0, x1 = sum1;
    bool ok0 = true, ok1 = true;
    if constexpr (!FULL) {
        u32 k2 = l16 << 1u;
        ok0 = ((vmask >> k2) & 1u) != 0u;
        ok1 = ((vmask >> (k2 + 1u)) & 1u) != 0u;
        float neg_inf = attn_neg_inf();
        if (!ok0) x0 = neg_inf;
        if (!ok1) x1 = neg_inf;
    }
    float tmax = gqa_fmax(x0, x1);
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o1));
    float om = sm.m[tk], nm = gqa_fmax(om, tmax), nm_e = nm - (FP8_MMA ? 8.0f : 14.0f);
    float p0 = (FULL || ok0) ? gqa_exp2(x0 - nm_e) : 0.0f, p1 = (FULL || ok1) ? gqa_exp2(x1 - nm_e) : 0.0f;
#if defined(GQA256_FP8_MMA)
    if constexpr (FP8_MMA) sm.p8[tk][l16] = gqa_e4m3x2(p0, p1);
    else sm.p16[tk][l16] = attn_pack2<false>(p0, p1);
#else
    sm.p16[tk][l16] = attn_pack2<false>(p0, p1);
#endif
    float ps = (p0 + p1) * (FP8_MMA ? (1.0f / 256.0f) : (1.0f / 16384.0f));
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, o1);
    if (l16 == 0u) { float ol = sm.l[tk], alpha = (ol != 0.0f) ? gqa_exp2(om - nm) : 0.0f; sm.m[tk] = nm; sm.l[tk] = ol * alpha + ps; sm.corr[tk] = alpha; }
}

template <bool NVFP4, typename Smem>
static __device__ __forceinline__ void gqa256_fp8_body(
    const mma::x_t* q, const u8* k_ptr, const u8* v_ptr, const u32* ids,
    const u32* slots, const u32* positions, const float* sinks, mma::y_t* part,
    float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads,
    u32 picks, u32 ragged, u32 before, u32 after, u32 splits, const u32* page_table,
    u32 page_shift, u32 has_sinks, const u8* k_host, const u8* v_host,
    Smem& sm) {
    constexpr u64 ROW_BYTES = NVFP4 ? 144ull : 256ull;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    float sc_h = scale * LOG2E;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    u32 gqa = heads / kv_heads, per_kv = (gqa + 15u) >> 4u, kg_groups = kv_heads * per_kv;
    u32 split = blockIdx.x, rb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rb >= rows || split >= splits) return;
    u32 row = (rows - 1u) - rb;
    u32 kv_head = kg / per_kv, h_sub = (kg % per_kv) << 4u, h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 16u) ? (gqa - h_sub) : 16u;
    u32 slot = (ragged != 0u) ? slots[row] : (row / queries);
    u32 past = (keys > queries) ? (keys - queries) : 0u;
    u32 pos = (ragged != 0u) ? positions[row] : (past + (row % queries));
    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
    u32 per = ((((picks + 31u) >> 5u) + splits - 1u) / splits) << 5u;
    u32 p_begin = split * per, p_end = p_begin + per;
    if (p_begin > picks) p_begin = picks;
    if (p_end > picks) p_end = picks;
    u32 total_tiles = (p_end > p_begin) ? ((p_end - p_begin + 31u) >> 5u) : 0u;
    if (tid == 0u) {
        sm.row = row; sm.h0 = h0; sm.nh = nh; sm.slot = slot; sm.kv_head = kv_head;
        sm.from = from; sm.to = to; sm.p_begin = p_begin; sm.p_end = p_end; sm.total_tiles = total_tiles;
    }
    if (tid < 16u) {
        float neg_inf = attn_neg_inf();
        float mi = neg_inf, li = 0.0f;
        if (tid < nh && has_sinks != 0u && split == 0u) {
            float sv = sinks[h0 + tid];
            if (sv > neg_inf || isnan(sv)) { mi = sv * LOG2E; li = 1.0f; }
        }
        sm.m[tid] = mi; sm.l[tid] = li; sm.corr[tid] = 0.0f;
    }

    if (warp < total_tiles) {
        u32 p = p_begin + (warp << 5u) + lane;
        u32 c = (p < p_end) ? __ldg(ids + u64(row) * picks + p) : 0xFFFFFFFFu;
        bool ok = (p < p_end) && (c >= from) && (c < to), ih = false;
        u32 vm = __ballot_sync(0xFFFFFFFFu, ok);
        u64 off = ok ? ((kv_row_tier(page_table, slot, c, context, page_shift, ih) * kv_heads + kv_head) * ROW_BYTES) : 0ull;
        u32 hm = __ballot_sync(0xFFFFFFFFu, ih);
        sm.row_off[warp][lane] = off;
        if (lane == 0u) { sm.vmask[warp] = vm; sm.host_mask[warp] = hm; }
    } else if (lane == 0u) { sm.vmask[warp] = 0u; sm.host_mask[warp] = 0u; }

    // Load Q (FP8 or per-slice scaled FP16).
    constexpr bool USE_FP8_MMA = !NVFP4 && (GQA_HAVE_FP8_MMA != 0);
    bool v0 = g < nh, v1 = (g + 8u) < nh;
    u32 qf[4][4];
    u32 q_col = (wl << 6u) + (USE_FP8_MMA ? (t << 2u) : (t << 4u));
    const mma::x_t* qp0 = v0 ? (q + u64(row * heads + h0 + g) * 256ull + q_col) : nullptr;
    const mma::x_t* qp1 = v1 ? (q + u64(row * heads + h0 + g + 8u) * 256ull + q_col) : nullptr;
    float4 f0[4], f1[4];
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 dc = USE_FP8_MMA ? (i << 4u) : (i << 2u);
        f0[i] = v0 ? gqa_load_q4_f32(qp0 + dc) : make_float4(0.f, 0.f, 0.f, 0.f);
        f1[i] = v1 ? gqa_load_q4_f32(qp1 + dc) : make_float4(0.f, 0.f, 0.f, 0.f);
        am0 = fmaxf(am0, gqa_max4(f0[i])); am1 = fmaxf(am1, gqa_max4(f1[i]));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1u));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2u));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1u));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2u));
#if defined(GQA256_FP8_MMA)
    if constexpr (USE_FP8_MMA) {
        float iq0 = (am0 > 0.0f) ? (448.0f / am0) : 0.0f, iq1 = (am1 > 0.0f) ? (448.0f / am1) : 0.0f;
        if (wg == 0u && t == 0u) {
            sm.q_scale[g][wl] = ((am0 > 0.0f) ? (am0 * (1.0f / 448.0f)) : 1.0f) * sc_h;
            sm.q_scale[g + 8u][wl] = ((am1 > 0.0f) ? (am1 * (1.0f / 448.0f)) : 1.0f) * sc_h;
        }
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            qf[ks][0] = gqa_pack_e4m3x4(f0[ks << 1u], iq0); qf[ks][1] = gqa_pack_e4m3x4(f1[ks << 1u], iq1);
            qf[ks][2] = gqa_pack_e4m3x4(f0[(ks << 1u) + 1u], iq0); qf[ks][3] = gqa_pack_e4m3x4(f1[(ks << 1u) + 1u], iq1);
        }
    } else
#endif
    {
        bool ok0 = (am0 > 1e-30f) && isfinite(am0), ok1 = (am1 > 1e-30f) && isfinite(am1);
        float iq0 = ok0 ? (256.0f / am0) : 1.0f, iq1 = ok1 ? (256.0f / am1) : 1.0f;
        if (wg == 0u && t == 0u) {
            sm.q_scale[g][wl] = (ok0 ? (am0 * (1.0f / 256.0f)) : 1.0f) * sc_h;
            sm.q_scale[g + 8u][wl] = (ok1 ? (am1 * (1.0f / 256.0f)) : 1.0f) * sc_h;
        }
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            qf[ks][0] = attn_pack2<false>(f0[ks].x * iq0, f0[ks].y * iq0);
            qf[ks][1] = attn_pack2<false>(f1[ks].x * iq1, f1[ks].y * iq1);
            qf[ks][2] = attn_pack2<false>(f0[ks].z * iq0, f0[ks].w * iq0);
            qf[ks][3] = attn_pack2<false>(f1[ks].z * iq1, f1[ks].w * iq1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            if constexpr (!NVFP4) {
                u32 qa[4];
                mma::sm70_prep_a(qf[ks], qa, lane);
                qf[ks][0] = qa[0]; qf[ks][1] = qa[1]; qf[ks][2] = qa[2]; qf[ks][3] = qa[3];
            }
#endif
        }
    }
    prim::block_sync();

    u32 t_cur = 0u, resolved_end = (sm.total_tiles < 8u) ? sm.total_tiles : 8u;
    while (t_cur < sm.total_tiles) {
        if (t_cur >= resolved_end) {
            prim::block_sync();
            u32 ds = (t_cur + warp) & 7u;
            if (t_cur + warp < sm.total_tiles) {
                u32 p_end_l = sm.p_end, p = sm.p_begin + ((t_cur + warp) << 5u) + lane;
                u32 c = (p < p_end_l) ? __ldg(ids + u64(sm.row) * picks + p) : 0xFFFFFFFFu;
                bool ok = (p < p_end_l) && (c >= sm.from) && (c < sm.to), ih = false;
                u32 vm = __ballot_sync(0xFFFFFFFFu, ok);
                u64 off = ok ? ((kv_row_tier(page_table, sm.slot, c, context, page_shift, ih) * kv_heads + sm.kv_head) * ROW_BYTES) : 0ull;
                u32 hm = __ballot_sync(0xFFFFFFFFu, ih);
                sm.row_off[ds][lane] = off;
                if (lane == 0u) { sm.vmask[ds] = vm; sm.host_mask[ds] = hm; }
            } else if (lane == 0u) { sm.vmask[ds] = 0u; sm.host_mask[ds] = 0u; }
            resolved_end = t_cur + 8u;
            prim::block_sync();
        }
        if (sm.vmask[t_cur & 7u] != 0u) break;
        t_cur++;
    }
    if (t_cur >= sm.total_tiles) {
        attn_store_empty<256u, 260u, 256u>(part, sinks, has_sinks, sm.row, heads, sm.h0, sm.nh, split, splits, tid);
        return;
    }

    float acc[4][4] = {};
    u32 tk = tid >> 4u, l16 = tid & 15u;
    u32 vmask = sm.vmask[t_cur & 7u];
    uint4 vr[2];
    {
        u32 slot_cur = t_cur & 7u, hmask = sm.host_mask[slot_cur];
        if constexpr (NVFP4) {
            gqa_nvfp4_cp(k_ptr, k_host, sm.row_off[slot_cur], vmask, hmask, tk, l16, sm.k_u8);
            gqa_nvfp4_cp(v_ptr, v_host, sm.row_off[slot_cur], vmask, hmask, tk, l16, sm.v_u8);
            attn_cp_wait1();
        } else {
            gqa_fp8_cp_k(k_ptr, k_host, sm.row_off[slot_cur], vmask, hmask, tk, l16, sm.k_u8);
            gqa_fp8_load_u4(v_ptr, v_host, sm.row_off[slot_cur], vmask, hmask, tk, l16, vr);
            attn_cp_wait0();
        }
    }
    prim::block_sync();

    while (true) {
        // Stage 1: QK MMA and background offset resolve.
        u32 s_xor_w = (g & 3u) << 2u;
        if constexpr (NVFP4) {
            u32 k_r0 = (wg << 4u) + g, k_grp = (wl << 2u) + t;
            float s0[2][4] = {};
            u32 ksc0, k0q0, k0q1, ksc1, k1q0, k1q1;
            gqa_nvfp4_grp(sm.k_u8[k_r0], k_grp, ksc0, k0q0, k0q1);
            gqa_nvfp4_grp(sm.k_u8[k_r0 + 8u], k_grp, ksc1, k1q0, k1q1);
            u32 k0b[4] = {k0q0 & 0xFFFFu, k0q0 >> 16u, k0q1 & 0xFFFFu, k0q1 >> 16u};
            u32 k1b[4] = {k1q0 & 0xFFFFu, k1q0 >> 16u, k1q1 & 0xFFFFu, k1q1 >> 16u};
            u32 nb0[2] = {
                gqa_nvfp4_f16x2(k0b[0] & 0xFFu, ksc0), gqa_nvfp4_f16x2(k0b[0] >> 8u, ksc0)
            };
            u32 nb1[2] = {
                gqa_nvfp4_f16x2(k1b[0] & 0xFFu, ksc1), gqa_nvfp4_f16x2(k1b[0] >> 8u, ksc1)
            };
#pragma unroll
            for (u32 ks = 0u; ks < 4u; ks++) {
                u32 c0[2] = {nb0[0], nb0[1]}, c1[2] = {nb1[0], nb1[1]};
                if (ks + 1u < 4u) {
                    nb0[0] = gqa_nvfp4_f16x2(k0b[ks + 1u] & 0xFFu, ksc0);
                    nb0[1] = gqa_nvfp4_f16x2(k0b[ks + 1u] >> 8u, ksc0);
                }
                attn_mma<false>(s0[0], qf[ks], c0);
                if (ks + 1u < 4u) {
                    nb1[0] = gqa_nvfp4_f16x2(k1b[ks + 1u] & 0xFFu, ksc1);
                    nb1[1] = gqa_nvfp4_f16x2(k1b[ks + 1u] >> 8u, ksc1);
                }
                attn_mma<false>(s0[1], qf[ks], c1);
            }
#pragma unroll
            for (u32 kt = 0u; kt < 2u; kt++) {
                u32 sc2 = ((wg << 3u) + (kt << 2u) + t) ^ s_xor_w;
                *reinterpret_cast<float2*>(&sm.sv.s[g][wl][sc2 << 1u]) = make_float2(s0[kt][0], s0[kt][1]);
                *reinterpret_cast<float2*>(&sm.sv.s[g + 8u][wl][sc2 << 1u]) = make_float2(s0[kt][2], s0[kt][3]);
            }
        } else if constexpr (USE_FP8_MMA) {
            float s0[2][4] = {};
            u32 kr = (wg << 4u) + ((lane >> 4u) << 3u) + (lane & 7u), ksw = kr & 7u, kbit = (lane >> 3u) & 1u;
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 col16 = (wl << 2u) + (ks << 1u) + kbit, kb[4];
                attn_ldm_x4(kb, &sm.k_u8[kr][(col16 ^ ksw) << 4u]);
                gqa_mma_fp8(s0[0], qf[ks], kb); gqa_mma_fp8(s0[1], qf[ks], kb + 2u);
            }
#pragma unroll
            for (u32 kt = 0u; kt < 2u; kt++) {
                u32 sc2 = ((wg << 3u) + (kt << 2u) + t) ^ s_xor_w;
                *reinterpret_cast<float2*>(&sm.sv.s[g][wl][sc2 << 1u]) = make_float2(s0[kt][0], s0[kt][1]);
                *reinterpret_cast<float2*>(&sm.sv.s[g + 8u][wl][sc2 << 1u]) = make_float2(s0[kt][2], s0[kt][3]);
            }
        } else {
            u32 k_r0 = (wg << 4u) + g, k_sw = (((wl << 2u) + t) ^ (k_r0 & 7u)) << 4u;
#pragma unroll
            for (u32 kt = 0u; kt < 2u; kt++) {
                float s[4] = {};
                uint4 kv = *reinterpret_cast<const uint4*>(&sm.k_u8[k_r0 + (kt << 3u)][k_sw]);
                u32 kw[4] = {kv.x, kv.y, kv.z, kv.w};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
                mma::Sm70Acc sq;
                sq.zero();
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ks++) {
                    u32 c[2] = {attn_e4m3_f16x2(u16(kw[ks])), attn_e4m3_f16x2(u16(kw[ks] >> 16u))}, qb[2];
                    mma::sm70_prep_b(c, qb, lane);
                    sq.mma_qp(qf[ks], qb);
                }
                sq.flush_store(s, lane);
#else
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ks++) {
                    u32 c[2] = {attn_e4m3_f16x2(u16(kw[ks])), attn_e4m3_f16x2(u16(kw[ks] >> 16u))};
                    attn_mma<false>(s, qf[ks], c);
                }
#endif
                u32 sc2 = ((wg << 3u) + (kt << 2u) + t) ^ s_xor_w;
                *reinterpret_cast<float2*>(&sm.sv.s[g][wl][sc2 << 1u]) = make_float2(s[0], s[1]);
                *reinterpret_cast<float2*>(&sm.sv.s[g + 8u][wl][sc2 << 1u]) = make_float2(s[2], s[3]);
            }
        }
        if (t_cur + 4u >= resolved_end && resolved_end < sm.total_tiles) {
            u32 dst_half = resolved_end & 7u;
            gqa_fp8_resolve_half4<ROW_BYTES>(
                ids, page_table, picks, kv_heads, context, page_shift,
                resolved_end, warp, lane, dst_half, sm);
            resolved_end += 4u;
        }
        if constexpr (NVFP4) attn_cp_wait0();
        prim::block_sync();

        u32 t_nxt = t_cur + 1u;
        if (__builtin_expect(t_nxt < sm.total_tiles && sm.vmask[t_nxt & 7u] == 0u, 0)) {
            while (t_nxt < sm.total_tiles) {
                if (t_nxt >= resolved_end) {
                    prim::block_sync();
                    u32 dst_half = resolved_end & 7u;
                    gqa_fp8_resolve_half4<ROW_BYTES>(
                        ids, page_table, picks, kv_heads, context, page_shift,
                        resolved_end, warp, lane, dst_half, sm);
                    resolved_end += 4u;
                    prim::block_sync();
                }
                if (sm.vmask[t_nxt & 7u] != 0u) break;
                t_nxt++;
            }
        }

        // Stage 2: cp.async K[nxt], softmax, and unpack V[cur].
        if (t_nxt < sm.total_tiles) {
            u32 sn = t_nxt & 7u;
            if constexpr (NVFP4) gqa_nvfp4_cp(k_ptr, k_host, sm.row_off[sn], sm.vmask[sn], sm.host_mask[sn], tk, l16, sm.k_u8);
            else gqa_fp8_cp_k(k_ptr, k_host, sm.row_off[sn], sm.vmask[sn], sm.host_mask[sn], tk, l16, sm.k_u8);
        }
        u32 s_rd2 = (l16 ^ ((tk & 3u) << 2u)) << 1u;
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            float2 sv = *reinterpret_cast<const float2*>(&sm.sv.s[tk][w][s_rd2]);
            float qs = sm.q_scale[tk][w];
            sum0 = fmaf(sv.x, qs, sum0); sum1 = fmaf(sv.y, qs, sum1);
        }
        if (__builtin_expect(vmask == 0xFFFFFFFFu, 1)) gqa_fp8_softmax_row<true, USE_FP8_MMA>(sum0, sum1, vmask, tk, l16, sm);
        else gqa_fp8_softmax_row<false, USE_FP8_MMA>(sum0, sum1, vmask, tk, l16, sm);
        __syncwarp();
        asm volatile("" ::: "memory");
        if constexpr (NVFP4) {
            u32 sw_v0 = ((l16 << 1u) ^ (tk & 7u)) << 3u;
            u32 vsc0, v0q0, v0q1, vsc1, v1q0, v1q1;
            gqa_nvfp4_grp(sm.v_u8[tk], l16, vsc0, v0q0, v0q1);
            *reinterpret_cast<uint4*>(&sm.sv.v_f16[tk][sw_v0]) = gqa_nvfp4_unpack8_f16(v0q0, vsc0);
            *reinterpret_cast<uint4*>(&sm.sv.v_f16[tk][sw_v0 ^ 8u]) = gqa_nvfp4_unpack8_f16(v0q1, vsc0);
            gqa_nvfp4_grp(sm.v_u8[tk + 16u], l16, vsc1, v1q0, v1q1);
            *reinterpret_cast<uint4*>(&sm.sv.v_f16[tk + 16u][sw_v0]) = gqa_nvfp4_unpack8_f16(v1q0, vsc1);
            *reinterpret_cast<uint4*>(&sm.sv.v_f16[tk + 16u][sw_v0 ^ 8u]) = gqa_nvfp4_unpack8_f16(v1q1, vsc1);
        } else {
            u32 sw_v8 = (l16 ^ tk) << 4u;
            *reinterpret_cast<uint4*>(&sm.sv.v_u8[tk << 1u][sw_v8]) = vr[0];
            *reinterpret_cast<uint4*>(&sm.sv.v_u8[(tk << 1u) | 1u][sw_v8]) = vr[1];
        }
        prim::block_sync();

        // Stage 3: prefetch V[nxt] and PV MMA (FP8 or FP16->FP32).
        if (t_nxt < sm.total_tiles) {
            u32 sn = t_nxt & 7u;
            if constexpr (NVFP4) gqa_nvfp4_cp(v_ptr, v_host, sm.row_off[sn], sm.vmask[sn], sm.host_mask[sn], tk, l16, sm.v_u8);
            else gqa_fp8_load_u4(v_ptr, v_host, sm.row_off[sn], sm.vmask[sn], sm.host_mask[sn], tk, l16, vr);
        }
        mla_rescale<4u>(acc, sm.corr, g);
#if defined(GQA256_FP8_MMA)
        if constexpr (USE_FP8_MMA) {
            u32 ap[4] = {
                u32(sm.p8[g][t]) | (u32(sm.p8[g][4u + t]) << 16u),
                u32(sm.p8[g + 8u][t]) | (u32(sm.p8[g + 8u][4u + t]) << 16u),
                u32(sm.p8[g][8u + t]) | (u32(sm.p8[g][12u + t]) << 16u),
                u32(sm.p8[g + 8u][8u + t]) | (u32(sm.p8[g + 8u][12u + t]) << 16u),
            };
            u32 r0[4], r1[4], l15 = lane & 15u, vr_row = (l15 << 1u) | (lane >> 4u);
            attn_ldm_x4_t(r0, &sm.sv.v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
            attn_ldm_x4_t(r1, &sm.sv.v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
            u32 b0[2] = {__byte_perm(r0[0], r0[1], 0x6420u), __byte_perm(r0[2], r0[3], 0x6420u)};
            u32 b1[2] = {__byte_perm(r0[0], r0[1], 0x7531u), __byte_perm(r0[2], r0[3], 0x7531u)};
            u32 b2[2] = {__byte_perm(r1[0], r1[1], 0x6420u), __byte_perm(r1[2], r1[3], 0x6420u)};
            u32 b3[2] = {__byte_perm(r1[0], r1[1], 0x7531u), __byte_perm(r1[2], r1[3], 0x7531u)};
            gqa_mma_fp8(acc[0], ap, b0); gqa_mma_fp8(acc[1], ap, b1);
            gqa_mma_fp8(acc[2], ap, b2); gqa_mma_fp8(acc[3], ap, b3);
        } else
#endif
        if constexpr (!NVFP4) {
            u32 r[4], l15 = lane & 15u, vr_row = (l15 << 1u) | (lane >> 4u);
            attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
            gqa_fp8_pv_half(acc[0], acc[1], sm.p16, g, t, r);
            attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
            gqa_fp8_pv_half(acc[2], acc[3], sm.p16, g, t, r);
        } else {
            u32 vr_sub = lane & 15u, v_sw0 = (((warp << 2u) + (lane >> 4u)) ^ (vr_sub & 7u)) << 3u;
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 po = ks << 3u;
                u32 ap[4] = {
                    sm.p16[g][po + t], sm.p16[g + 8u][po + t],
                    sm.p16[g][po + t + 4u], sm.p16[g + 8u][po + t + 4u]
                };
                u32 vr_i = (ks << 4u) + vr_sub, bv0[4], bv2[4];
                attn_ldm_x4_t(bv0, &sm.sv.v_f16[vr_i][v_sw0]);
                attn_ldm_x4_t(bv2, &sm.sv.v_f16[vr_i][v_sw0 ^ 16u]);
                u32 b0[2] = {bv0[0], bv0[1]}, b1[2] = {bv0[2], bv0[3]}, b2[2] = {bv2[0], bv2[1]}, b3[2] = {bv2[2], bv2[3]};
                attn_mma<false>(acc[0], ap, b0); attn_mma<false>(acc[1], ap, b1);
                attn_mma<false>(acc[2], ap, b2); attn_mma<false>(acc[3], ap, b3);
            }
        }
        if (t_nxt >= sm.total_tiles) break;
        if constexpr (NVFP4) attn_cp_wait1();
        else attn_cp_wait0();
        prim::block_sync();
        t_cur = t_nxt; vmask = sm.vmask[t_cur & 7u];
    }
    u32 nh_out = sm.nh;
    if (splits > 1u && tid < nh_out) sm.m[tid] *= LN2;
    if constexpr (!NVFP4) {
        constexpr float P_INV = USE_FP8_MMA ? (1.0f / 256.0f) : (1.0f / 16384.0f);
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 gh = g + (h << 3u);
            if (gh >= nh_out) continue;
            float sc = ((splits == 1u) ? ((sm.l[gh] > 0.0f) ? (1.0f / sm.l[gh]) : 0.0f) : 1.0f) * P_INV;
            mma::y_t* pg = part + ((splits == 1u) ? u64(sm.row * heads + sm.h0 + gh) * 256ull
                                                  : (u64(sm.row * heads + sm.h0 + gh) * splits + split) * 260ull);
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 d = (warp << 5u) + (p << 4u) + (t << 2u);
                mma::store_y2(pg + d, acc[p << 1u][h << 1u] * sc, acc[(p << 1u) + 1u][h << 1u] * sc);
                mma::store_y2(pg + d + 2u, acc[p << 1u][(h << 1u) + 1u] * sc, acc[(p << 1u) + 1u][(h << 1u) + 1u] * sc);
            }
        }
        if (splits > 1u && tid < nh_out) {
            u64 ob = (u64(sm.row * heads + sm.h0 + tid) * splits + split) * 260ull;
            mma::store_y(part, ob + 256u, sm.m[tid]); mma::store_y(part, ob + 257u, sm.l[tid]);
        }
    } else {
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
            acc[nt][0] *= (1.0f / 16384.0f); acc[nt][1] *= (1.0f / 16384.0f);
            acc[nt][2] *= (1.0f / 16384.0f); acc[nt][3] *= (1.0f / 16384.0f);
        }
        attn_store_partials<4u, 256u, 260u>(
            part, acc, sm.m, sm.l, sm.row, heads, sm.h0, nh_out, split, splits, warp << 5u, g, t, tid);
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa256_stage(
    const void* dev, const void* host, const u32* pt, u32 slot, u32 kv_head, u32 kv_heads,
    u32 j, u32 ctx, u32 sh, u32 l16, u16* dst) {
    bool is_host = false;
    u64 row_idx = (j != 0xFFFFFFFFu) ? (kv_row_tier(pt, slot, j, ctx, sh, is_host) * kv_heads + kv_head) : 0ull;
    const void* base = is_host ? host : dev;
    if constexpr (KV_FMT == 1u) {
        const u16* rp = static_cast<const u16*>(base) + row_idx * 256ull;
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 step = 0u; step < 2u; step++) {
            u32 q8 = l16 + step * 16u;
            if (is_host) *reinterpret_cast<uint4*>(dst + q8 * 8u) = *reinterpret_cast<const uint4*>(rp + u64(q8) * 8ull);
            else attn_cp_async16(dst + q8 * 8u, rp + u64(q8) * 8ull, bytes);
        }
    } else {
        const float* rp = (j != 0xFFFFFFFFu) ? (static_cast<const float*>(base) + row_idx * 256ull) : nullptr;
        u32* d32 = reinterpret_cast<u32*>(dst);
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) {
            u32 q4 = l16 + step * 16u;
            uint2 o2 = make_uint2(0u, 0u);
            if (rp != nullptr) { float4 r = *reinterpret_cast<const float4*>(rp + u64(q4) * 4ull); o2 = make_uint2(attn_pack2<true>(r.x, r.y), attn_pack2<true>(r.z, r.w)); }
            *reinterpret_cast<uint2*>(d32 + q4 * 2u) = o2;
        }
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa256_attend_body(
    const mma::x_t* q, const void* k_ptr, const void* v_ptr, const u32* ids,
    const u32* slots, const u32* positions, const float* sinks, mma::y_t* part,
    float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads,
    u32 picks, u32 ragged, u32 before, u32 after, u32 splits, const u32* page_table,
    u32 page_shift, u32 has_sinks, const void* k_host, const void* v_host,
    gqa256_smem& sm) {
    constexpr bool USE_BF16 = true;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    u32 gqa = heads / kv_heads, per_kv = (gqa + 15u) >> 4u, kg_groups = kv_heads * per_kv;
    u32 split = blockIdx.x, rb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rb >= rows || split >= splits) return;
    u32 row = (rows - 1u) - rb;
    u32 kv_head = kg / per_kv, h_sub = (kg % per_kv) << 4u, h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 16u) ? (gqa - h_sub) : 16u;
    u32 slot = (ragged != 0u) ? slots[row] : (row / queries);
    u32 past = (keys > queries) ? (keys - queries) : 0u;
    u32 pos = (ragged != 0u) ? positions[row] : (past + (row % queries));
    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
    if (tid < 16u) {
        if (tid < nh) attn_init_head_state(sm.m[tid], sm.l[tid], sinks, has_sinks, split, h0 + tid);
        else { sm.m[tid] = attn_neg_inf(); sm.l[tid] = 0.0f; }
        sm.corr[tid] = 0.0f;
    }
    u32 per = ((((picks + 15u) >> 4u) + splits - 1u) / splits) << 4u;
    u32 p_begin = split * per, p_end = p_begin + per;
    if (p_begin > picks) p_begin = picks;
    if (p_end > picks) p_end = picks;
    u32 p_cur = p_begin, vmask = 0u;
    while (p_cur < p_end) {
        prim::block_sync();
        if (tid < 32u) {
            bool ok = (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_cur + tid, p_end) != 0xFFFFFFFFu);
            u32 mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (tid == 0u) sm.valid_mask = mask;
        }
        prim::block_sync();
        vmask = sm.valid_mask;
        if (vmask != 0u) break;
        p_cur += 16u;
    }
    if (p_cur >= p_end) {
        attn_store_empty<256u, 260u, 256u>(part, sinks, has_sinks, row, heads, h0, nh, split, splits, tid);
        return;
    }
    u32 q_reg[4][4];
    const mma::x_t* q0 = (g < nh) ? (q + u64(row * heads + h0 + g) * 256ull) : nullptr;
    const mma::x_t* q8 = (g + 8u < nh) ? (q + u64(row * heads + h0 + g + 8u) * 256ull) : nullptr;
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        u32 k0 = (wl * 4u + s) * 16u + (t << 1u);
        q_reg[s][0] = (q0 != nullptr) ? attn_load_pack2<USE_BF16>(q0 + k0) : 0u;
        q_reg[s][1] = (q8 != nullptr) ? attn_load_pack2<USE_BF16>(q8 + k0) : 0u;
        q_reg[s][2] = (q0 != nullptr) ? attn_load_pack2<USE_BF16>(q0 + k0 + 8u) : 0u;
        q_reg[s][3] = (q8 != nullptr) ? attn_load_pack2<USE_BF16>(q8 + k0 + 8u) : 0u;
    }
    float o[4][4];
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = warp << 5u;
    u32 krow = wg * 8u + (lane & 7u), kcol = ((lane >> 3u) & 1u) * 8u, cb = wg * 8u;
    u32 vrow = lane & 15u, vcol = (lane >> 4u) << 3u;
    u32 h = tid >> 4u, c = tid & 15u;
    u32 j_cur = gqa256_pick(ids, row, picks, from, to, p_cur + tk, p_end);
    if constexpr (KV_FMT == 1u) {
        gqa256_stage<1u>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]);
        attn_cp_commit();
    }
    while (p_cur < p_end) {
        if constexpr (KV_FMT == 1u) {
            gqa256_stage<1u>(v_ptr, v_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.v[tk]);
            attn_cp_commit();
            attn_cp_wait1();
        } else {
            gqa256_stage<KV_FMT>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]);
            gqa256_stage<KV_FMT>(v_ptr, v_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.v[tk]);
        }
        prim::block_sync();
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            u32 b0[2];
            attn_ldm_x2(b0, &sm.k[krow][(wl * 4u + s) * 16u + kcol]);
            attn_mma<USE_BF16>(s0, q_reg[s], b0);
        }
        *reinterpret_cast<float2*>(&sm.red[wl][g][cb + t * 2u]) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&sm.red[wl][g + 8u][cb + t * 2u]) = make_float2(s0[2], s0[3]);
        prim::block_sync();
        bool ok = ((vmask >> c) & 1u) != 0u;
        float sc = ok ? (sm.red[0][h][c] + sm.red[1][h][c] + sm.red[2][h][c] + sm.red[3][h][c]) * scale : attn_neg_inf();
        float tmax = sc;
#pragma unroll
        for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o1));
        float om = sm.m[h], ol = sm.l[h], nm = (om > tmax) ? om : tmax;
        float cv = (ol > 0.0f) ? __expf(om - nm) : 0.0f, pv = ok ? __expf(sc - nm) : 0.0f;
        float pvn = __shfl_xor_sync(0xFFFFFFFFu, pv, 1u);
        if ((c & 1u) == 0u) sm.p16[h][c >> 1u] = gqa_pack_p(pv, pvn);
        float ps = pv;
#pragma unroll
        for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, o1);
        if (c == 0u) { sm.m[h] = nm; sm.l[h] = ol * cv + ps; sm.corr[h] = cv; }
        u32 p_next = p_cur + 16u;
        if (p_next < p_end && tid < 32u) {
            u32 nmask = __ballot_sync(0xFFFFFFFFu, (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_next + tid, p_end) != 0xFFFFFFFFu));
            if (tid == 0u) sm.valid_mask = nmask;
        }
        if constexpr (KV_FMT == 1u) attn_cp_wait0();
        prim::block_sync();
        u32 next_mask = (p_next < p_end) ? sm.valid_mask : 0u;
        while (p_next < p_end && next_mask == 0u) {
            p_next += 16u;
            if (p_next >= p_end) break;
            prim::block_sync();
            if (tid < 32u) {
                u32 nmask = __ballot_sync(0xFFFFFFFFu, (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_next + tid, p_end) != 0xFFFFFFFFu));
                if (tid == 0u) sm.valid_mask = nmask;
            }
            prim::block_sync();
            next_mask = sm.valid_mask;
        }
        if (p_next < p_end) {
            j_cur = gqa256_pick(ids, row, picks, from, to, p_next + tk, p_end);
            if constexpr (KV_FMT == 1u) { gqa256_stage<1u>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]); attn_cp_commit(); }
        }
        mla_rescale<4u>(o, sm.corr, g);
        u32 ap[4] = {sm.p16[g][t], sm.p16[g + 8u][t], sm.p16[g][t + 4u], sm.p16[g + 8u][t + 4u]};
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt += 2u) {
            u32 bv[4]; attn_ldm_x4_t(bv, &sm.v[vrow][d_base + nt * 8u + vcol]);
            u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
            attn_mma<USE_BF16>(o[nt], ap, b0); attn_mma<USE_BF16>(o[nt + 1u], ap, b1);
        }
        if (p_next < p_end) prim::block_sync();
        p_cur = p_next;
        vmask = next_mask;
    }
    gqa_unscale_acc(o);
    attn_store_partials<4u, 256u, 260u>(
        part, o, sm.m, sm.l, row, heads, h0, nh, split, splits, d_base, g, t, tid);
}

#define GQA256_DEF(NAME, T, FMT) \
    extern "C" __global__ __launch_bounds__(GQA256_THREADS, GQA256_MIN_BLOCKS) void GQA256_ATTN_NAME(NAME)( \
        const mma::x_t* q, const T* k, const T* v, const u32* ids, const u32* slots, \
        const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, \
        u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 picks, u32 ragged, \
        u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, \
        u32 has_sinks, const T* k_host, const T* v_host) { \
        __shared__ gqa256_smem sm; \
        gqa256_attend_body<FMT>( \
            q, k, v, ids, slots, positions, sinks, part, scale, rows, queries, keys, context, \
            heads, kv_heads, picks, ragged, before, after, splits, page_table, page_shift, \
            has_sinks, k_host, v_host, sm); \
    }

#define GQA256_QDEF(NAME, SMEM, NVFP4, MINB) \
    extern "C" __global__ __launch_bounds__(GQA256_THREADS, MINB) void \
    GQA256_ATTN_NAME(NAME)( \
        const mma::x_t* q, const u8* k, const u8* v, const u32* ids, const u32* slots, \
        const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, \
        u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 picks, u32 ragged, \
        u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, \
        u32 has_sinks, const u8* k_host, const u8* v_host) { \
        __shared__ SMEM sm; \
        gqa256_fp8_body<NVFP4>( \
            q, k, v, ids, slots, positions, sinks, part, scale, rows, queries, keys, context, \
            heads, kv_heads, picks, ragged, before, after, splits, page_table, page_shift, \
            has_sinks, k_host, v_host, sm); \
    }

GQA256_QDEF(tessera_gqa256_attend_fp8, gqa256_fp8_smem, false, GQA256_FP8_MIN_BLOCKS)
GQA256_QDEF(tessera_gqa256_attend_nvfp4, gqa256_nvfp4_smem, true, GQA256_NVFP4_MIN_BLOCKS)
GQA256_DEF(tessera_gqa256_attend_bf16, u16, 1u)
GQA256_DEF(tessera_gqa256_attend_f32, float, 2u)

// Warp-level reduction of split-K GQA-256 partials.
extern "C" __global__ __launch_bounds__(GQA256_REDUCE_THREADS, GQA256_REDUCE_MIN_BLOCKS) void GQA256_RED_NAME(
    const float* part, mma::y_t* out, u32 lists, u32 splits) {
    u32 list = blockIdx.x * 4u + (threadIdx.x >> 5u), lane = threadIdx.x & 31u;
    if (list >= lists) return;
    const float* base = part + u64(list) * splits * 260ull;
    float my_m = (lane < splits) ? base[u64(lane) * 260ull + 256ull] : attn_neg_inf();
    float my_l = (lane < splits) ? base[u64(lane) * 260ull + 257ull] : 0.0f;
    float best = (my_l > 0.0f) ? my_m : attn_neg_inf();
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
    float my_w = (lane < splits && my_l > 0.0f) ? __expf(my_m - best) : 0.0f;
    float denom = my_l * my_w;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    u32 d0 = lane << 2u, d1 = d0 + 128u;
    for (u32 s = 0u; s < splits; s++) {
        float w = __shfl_sync(0xFFFFFFFFu, my_w, s);
        if (w > 0.0f) {
            const float* ps = base + u64(s) * 260ull;
            attn_fma4(s0, ps + d0, w);
            attn_fma4(s1, ps + d1, w);
        }
    }
    mma::y_t* dst = out + u64(list) * 256ull;
    mma::store_y4(dst + d0, make_float4(s0.x * inv, s0.y * inv, s0.z * inv, s0.w * inv));
    mma::store_y4(dst + d1, make_float4(s1.x * inv, s1.y * inv, s1.z * inv, s1.w * inv));
}

#endif
