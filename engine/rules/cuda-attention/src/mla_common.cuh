#if defined(TESSERA_CUDA)

#define MLA_THREADS 256
#define MLA32_THREADS 512
#ifndef MLA32_MIN_BLOCKS
#define MLA32_MIN_BLOCKS 1
#endif
#define GQA_THREADS 128
#define IDX_THREADS 128
#define IDX_QT_THREADS 256
#define IDX_D128_MIN_BLOCKS 4

using namespace tessera;

static __device__ __forceinline__ float attn_neg_inf() { return __int_as_float(0xff800000u); }
static __device__ __forceinline__ float attn_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
static __device__ __forceinline__ u32 attn_e4m3_f16x2(u16 q) { return mma::e4m3x2_to_f16x2(q); }
static __device__ __forceinline__ u32 mla_red_swz(u32 h) { return ((h & 1u) << 4u) | ((h & 2u) << 2u); }
static __device__ __forceinline__ void attn_fma4(float4& s, const float* p, float w) {
    float4 v = *reinterpret_cast<const float4*>(p);
    s.x = fmaf(v.x, w, s.x); s.y = fmaf(v.y, w, s.y); s.z = fmaf(v.z, w, s.z); s.w = fmaf(v.w, w, s.w);
}
static __device__ __forceinline__ uint4 attn_unpack_fp8_pair(u32 a, u32 b) {
    return make_uint4(attn_e4m3_f16x2(u16(a)), attn_e4m3_f16x2(u16(a >> 16)),
                      attn_e4m3_f16x2(u16(b)), attn_e4m3_f16x2(u16(b >> 16)));
}
static __device__ __forceinline__ void attn_unpack_fp8_swz(uint4 r, u32* row32, u32 q8_even, u32 r7) {
    *reinterpret_cast<uint4*>(row32 + ((q8_even ^ r7) << 2u)) = attn_unpack_fp8_pair(r.x, r.y);
    *reinterpret_cast<uint4*>(row32 + (((q8_even + 1u) ^ r7) << 2u)) = attn_unpack_fp8_pair(r.z, r.w);
}
static __device__ __forceinline__ void attn_unpack_fp8(uint4 r, u32* d) {
    *reinterpret_cast<uint4*>(d) = attn_unpack_fp8_pair(r.x, r.y);
    *reinterpret_cast<uint4*>(d + 4u) = attn_unpack_fp8_pair(r.z, r.w);
}
template <bool BF16> static __device__ __forceinline__ u32 attn_pack2(float lo, float hi) {
    if constexpr (BF16) return prim::to_bf16x2(lo, hi);
    return mma::f32x2_to_f16x2(lo, hi);
}
static __device__ __forceinline__ u32 attn_prmt(u32 a, u32 b, u32 sel) {
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}
static __device__ __forceinline__ float attn_f16_to_f32(u16 h) {
    float r;
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(r) : "h"(h));
    return r;
}
static __device__ __forceinline__ void attn_unpack_int4_word(u32 w, float sc, u32* d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 lo = w & 0x0F0F0F0Fu, hi = (w >> 4u) & 0x0F0F0F0Fu;
    u32 b01 = attn_prmt(lo, hi, 0xC480u) | 0x43004300u;
    u32 b23 = attn_prmt(lo, hi, 0xD591u) | 0x43004300u;
    u32 b45 = attn_prmt(lo, hi, 0xE6A2u) | 0x43004300u;
    u32 b67 = attn_prmt(lo, hi, 0xF7B3u) | 0x43004300u;
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(b01) : "r"(0x43084308u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(b23) : "r"(0x43084308u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(b45) : "r"(0x43084308u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(b67) : "r"(0x43084308u));
    float x0 = __uint_as_float(b01 << 16u) * sc, x1 = __uint_as_float(b01 & 0xFFFF0000u) * sc;
    float x2 = __uint_as_float(b23 << 16u) * sc, x3 = __uint_as_float(b23 & 0xFFFF0000u) * sc;
    float x4 = __uint_as_float(b45 << 16u) * sc, x5 = __uint_as_float(b45 & 0xFFFF0000u) * sc;
    float x6 = __uint_as_float(b67 << 16u) * sc, x7 = __uint_as_float(b67 & 0xFFFF0000u) * sc;
#else
    float x0 = float(int(w & 0xFu) - 8) * sc, x1 = float(int((w >> 4u) & 0xFu) - 8) * sc;
    float x2 = float(int((w >> 8u) & 0xFu) - 8) * sc, x3 = float(int((w >> 12u) & 0xFu) - 8) * sc;
    float x4 = float(int((w >> 16u) & 0xFu) - 8) * sc, x5 = float(int((w >> 20u) & 0xFu) - 8) * sc;
    float x6 = float(int((w >> 24u) & 0xFu) - 8) * sc, x7 = float(int((w >> 28u) & 0xFu) - 8) * sc;
#endif
    *reinterpret_cast<uint4*>(d) = make_uint4(attn_pack2<true>(x0, x1), attn_pack2<true>(x2, x3),
                                              attn_pack2<true>(x4, x5), attn_pack2<true>(x6, x7));
}
template <bool BF16> static __device__ __forceinline__ u32 attn_load_pack2(const mma::x_t* p) {
#if defined(X_BF16)
    if constexpr (BF16) return *reinterpret_cast<const u32*>(p);
#endif
    float2 a = mma::load_x2(p);
    return attn_pack2<BF16>(a.x, a.y);
}
static __device__ __forceinline__ uint2 attn_load_pack4_bf16(const mma::x_t* p) {
#if defined(X_BF16)
    return *reinterpret_cast<const uint2*>(p);
#else
    float4 v = *reinterpret_cast<const float4*>(p);
    return make_uint2(attn_pack2<true>(v.x, v.y), attn_pack2<true>(v.z, v.w));
#endif
}
template <bool BF16> static __device__ __forceinline__ void attn_mma(float d[4], const u32 a[4], const u32 b[2]) {
    if constexpr (BF16) { mma::mma_bf16_m16n8k16(d, a, b); } else { mma::mma_m16n8k16(d, a, b); }
}

template <u32 NT, u32 WIDTH, u32 STRIDE>
static __device__ __forceinline__ void attn_store_partials(
    mma::y_t* part, const float o[NT][4], const float m[16], const float l[16], u32 row,
    u32 heads, u32 h0, u32 nh, u32 split, u32 splits, u32 d_base, u32 g, u32 t, u32 tid) {
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 gh = g + (h << 3u);
        if (gh >= nh) continue;
        float sc = (splits == 1u) ? ((l[gh] > 0.0f) ? (1.0f / l[gh]) : 0.0f) : 1.0f;
        mma::y_t* pg = part + ((splits == 1u) ? u64(row * heads + h0 + gh) * WIDTH
                                                  : (u64(row * heads + h0 + gh) * splits + split) * STRIDE);
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++)
            mma::store_y2(pg + d_base + nt * 8u + (t << 1), o[nt][h * 2u] * sc, o[nt][h * 2u + 1u] * sc);
    }
    if (splits > 1u && tid < nh) {
        u64 ob = (u64(row * heads + h0 + tid) * splits + split) * STRIDE;
        mma::store_y(part, ob + WIDTH, m[tid]);
        mma::store_y(part, ob + WIDTH + 1u, l[tid]);
    }
}

static __device__ __forceinline__ void attn_init_head_state(
    float& m, float& l, const float* sinks, u32 has_sinks, u32 split, u32 h) {
    if (has_sinks != 0u && split == 0u) { float sv = sinks[h]; m = sv; l = (sv > attn_neg_inf()) ? 1.0f : 0.0f; }
    else { m = attn_neg_inf(); l = 0.0f; }
}

template <u32 WIDTH, u32 STRIDE, u32 NTH>
static __device__ __forceinline__ void attn_store_empty(
    mma::y_t* part, const float* sinks, u32 has_sinks, u32 row, u32 heads, u32 h0, u32 nh,
    u32 split, u32 splits, u32 tid) {
    if (splits == 1u) {
        mma::y_t* base = part + u64(row * heads + h0) * WIDTH;
        for (u32 q = tid; q < nh * (WIDTH >> 2); q += NTH)
            mma::store_y4(base + (q << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
        return;
    }
    if (tid < nh) {
        u64 ob = (u64(row * heads + h0 + tid) * splits + split) * STRIDE;
        float m, l;
        attn_init_head_state(m, l, sinks, has_sinks, split, h0 + tid);
        mma::store_y(part, ob + WIDTH, m);
        mma::store_y(part, ob + WIDTH + 1u, l);
    }
    // With a sink, the reduce reads the split 0 vector.
    if (has_sinks != 0u && split == 0u) {
        for (u32 q = tid; q < nh * (WIDTH >> 2); q += NTH) {
            u64 ob = u64(row * heads + h0 + q / (WIDTH >> 2)) * splits * STRIDE;
            mma::store_y4(part + ob + ((q % (WIDTH >> 2)) << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
static __device__ __forceinline__ void attn_ldm_x2_s(u32 d[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
static __device__ __forceinline__ void attn_ldm_x2_ts(u32 d[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
template <u32 OFF = 0u>
static __device__ __forceinline__ void attn_ldm_x4_s(u32 d[4], u32 addr) {
    if constexpr (OFF == 0u) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
    } else if constexpr (OFF == 128u) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+128];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+256];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
    }
}
static __device__ __forceinline__ void attn_ldm_x4_ts(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
#else
static __device__ __forceinline__ void attn_ldm_x2_s(u32 d[2], u32 addr) { mma::ldmatrix_sw<2u, false>(d, addr); }
static __device__ __forceinline__ void attn_ldm_x2_ts(u32 d[2], u32 addr) { mma::ldmatrix_sw<2u, true>(d, addr); }
template <u32 OFF = 0u>
static __device__ __forceinline__ void attn_ldm_x4_s(u32 d[4], u32 addr) { mma::ldmatrix_sw<4u, false>(d, addr + OFF); }
static __device__ __forceinline__ void attn_ldm_x4_ts(u32 d[4], u32 addr) { mma::ldmatrix_sw<4u, true>(d, addr); }
#endif
static __device__ __forceinline__ void attn_ldm_x2(u32 d[2], const void* s) { mma::ldmatrix_x2(d, s); }
static __device__ __forceinline__ void attn_ldm_x4(u32 d[4], const void* s) { mma::ldmatrix_x4(d, s); }
static __device__ __forceinline__ void attn_ldm_x2_t(u32 d[2], const void* s) { mma::ldmatrix_x2_trans(d, s); }
static __device__ __forceinline__ void attn_ldm_x4_t(u32 d[4], const void* s) { mma::ldmatrix_x4_trans(d, s); }
static __device__ __forceinline__ void attn_cp_async16(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
#if defined(ATTN_CP_CA) && ATTN_CP_CA != 0
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
#endif
#else
    *reinterpret_cast<uint4*>(dst) = (bytes != 0u) ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
static __device__ __forceinline__ void attn_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void attn_cp_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void attn_cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ u32 mla_pick_id(
    const u32* ids, const u32* stage_ids, u32 row, u32 picks, u32 fl,
    u32 from, u32 to, u32 p, u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    if (stage_ids != nullptr) return stage_ids[u64(row) * picks + p];
    u32 c = (fl == 1u) ? ids[u64(row) * picks + p] : p;
    return (c >= from && c < to) ? c : 0xFFFFFFFFu;
}

static __device__ __forceinline__ u64 kv_row_at(const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh) {
    if (sh == 0u) return u64(slot) * ctx + pos;
    if (sh == 32u) return u64(slot) * ctx + (pos % ctx);
    return (u64(pt[u64(slot) * ctx + (pos >> sh)] & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

static __device__ __forceinline__ u64 kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u || sh == 32u) { is_host = false; return kv_row_at(pt, slot, pos, ctx, sh); }
    u32 e = pt[u64(slot) * ctx + (pos >> sh)];
    is_host = (e >> 30) != 0u;
    return (u64(e & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}
static __device__ __forceinline__ const u8* kv_row_ptr(
    const void* dev, const void* host, const void* stage_kv, const u32* pt, u32 slot, u32 pos,
    u32 ctx, u32 sh, u64 row_bytes, bool& is_host) {
    if (stage_kv != nullptr && (pos & 0x80000000u) != 0u) {
        is_host = false;
        return static_cast<const u8*>(stage_kv) + u64(pos & 0x7FFFFFFFu) * row_bytes;
    }
    u64 row = kv_row_tier(pt, slot, pos, ctx, sh, is_host);
    return static_cast<const u8*>(is_host ? host : dev) + row * row_bytes;
}

struct mla_args {
    const mma::x_t* q;
    const void* kv;
    const void* kv_host;
    const u32* ids;
    const u32* slots;
    const u32* positions;
    const float* sinks;
    mma::y_t* part;
    float scale;
    u32 rows, keys, context, heads, picks, from_list, before, after, splits;
    const u32* page_table;
    u32 page_shift, has_sinks;
    const u32* stage;
    u32 stage_ids_off, stage_kv_off;
    const mma::x_t* q_rope;
    u32 q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off;
};

struct mla_stage {
    const u32* ids;
    const void* kv;
};

static __device__ __forceinline__ mla_stage mla_stage_for(const mla_args& a) {
    if (a.stage_kv_off != 0u && a.kv_host != nullptr && a.page_shift > 0u && a.page_shift < 31u &&
        a.stage[0] != 0u) {
        return {a.stage + a.stage_ids_off, static_cast<const void*>(a.stage + a.stage_kv_off)};
    }
    return {nullptr, nullptr};
}

template <u32 STEP, u32 K_DIM = 576u, bool SWZ = false>
static __device__ __forceinline__ void mla_stage_bf16(
    const u16* kv, const u16* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j,
    u32 ctx, u32 sh, u32 lane, u16* dst, u32 r7 = 0u) {
    constexpr u32 Q8 = K_DIM >> 3u;
    bool is_host = false;
    const u16* row_p = (j != 0xFFFFFFFFu)
        ? reinterpret_cast<const u16*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, u64(K_DIM) * 2ull, is_host))
        : kv;
    if (is_host) {
#pragma unroll 1
        for (u32 q8 = lane; q8 < Q8; q8 += STEP) {
            u32 col = SWZ ? ((q8 ^ r7) << 3u) : (q8 << 3u);
            *reinterpret_cast<uint4*>(dst + col) = *reinterpret_cast<const uint4*>(row_p + u64(q8) * 8ull);
        }
    } else {
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 q8 = lane; q8 < Q8; q8 += STEP) {
            u32 col = SWZ ? ((q8 ^ r7) << 3u) : (q8 << 3u);
            attn_cp_async16(dst + col, row_p + u64(q8) * 8ull, bytes);
        }
    }
}

struct mla_window {
    u32 row, h0, slot, from, to, p_begin, p_end;
};

template <u32 TILE_SHIFT, u32 HEAD_SHIFT, typename SM>
static __device__ __forceinline__ mla_window mla_window_for(const mla_args& a, SM& sm) {
    constexpr u32 MASK = (1u << TILE_SHIFT) - 1u;
    constexpr u32 NH = 1u << HEAD_SHIFT;
    u32 tid = threadIdx.x, split = blockIdx.x, hgroups = (a.heads + NH - 1u) >> HEAD_SHIFT;
    u32 row = a.rows - 1u - blockIdx.y / hgroups;
    u32 h0 = (blockIdx.y % hgroups) << HEAD_SHIFT, slot = a.slots[row], pos = a.positions[row];
    u32 nh = (h0 + NH <= a.heads) ? NH : (a.heads - h0);
    u32 from = (pos > a.before) ? (pos - a.before) : 0u;
    u32 to = (pos + a.after < a.keys) ? (pos + a.after + 1u) : a.keys;
    u32 start = (a.from_list == 0u) ? from : 0u;
    if (tid == 0u) {
        u32 stop = (a.from_list == 0u && to < a.picks) ? to : a.picks;
        if (a.from_list == 1u && a.picks > 0u && a.ids[u64(row) * a.picks + a.picks - 1u] >= a.keys) {
            u32 lo = 0u, hi = a.picks;
            for (u32 s = 0u; s < 16u; s++) {
                u32 mid = (lo + hi) >> 1u;
                if (mid < hi) { if (a.ids[u64(row) * a.picks + mid] < a.keys) lo = mid + 1u; else hi = mid; }
            }
            stop = lo;
        }
        sm.stop = stop;
    }
    if (tid < nh) {
        attn_init_head_state(sm.m[tid], sm.l[tid], a.sinks, a.has_sinks, split, h0 + tid);
    } else if (tid < NH) {
        sm.m[tid] = attn_neg_inf();
        sm.l[tid] = 0.0f;
    }
    prim::block_sync();
    u32 stop = sm.stop, total_p = (stop > start) ? (stop - start) : 0u;
    u32 per = ((((total_p + MASK) >> TILE_SHIFT) + a.splits - 1u) / a.splits) << TILE_SHIFT;
    u32 p_begin = start + split * per, p_end = p_begin + per;
    if (p_begin > stop) p_begin = stop;
    if (p_end > stop) p_end = stop;
    return {row, h0, slot, from, to, p_begin, p_end};
}

static __device__ __forceinline__ u32 mla_tile_id(
    u32 from_list, const u32* tile_ids, u32 idx, u32 p, u32 p_end) {
    return (from_list != 0u) ? tile_ids[idx] : ((p < p_end) ? p : 0xFFFFFFFFu);
}

static __device__ __forceinline__ void mla_load_ids(
    const u32* ids, const u32* stage_ids, u32 row, u32 picks, u32 from, u32 to,
    u32 p0, u32 p_end, u32 tid, u32* tile_ids, u32* out_mask) {
    if (tid < 32u) {
        u32 p = p0 + tid, c = 0xFFFFFFFFu;
        if (p < p_end) {
            if (stage_ids != nullptr) {
                c = __ldg(stage_ids + u64(row) * picks + p);
            } else {
                u32 v = __ldg(ids + u64(row) * picks + p);
                if (v >= from && v < to) c = v;
            }
        }
        tile_ids[tid] = c;
        u32 m = __ballot_sync(0xFFFFFFFFu, c != 0xFFFFFFFFu);
        if (tid == 0u) *out_mask = m;
    }
}

static __device__ __forceinline__ void mla_set_mask(
    const u32* ids, const u32* stage_ids, u32 row, u32 picks, u32 fl, u32 from, u32 to, u32 p0,
    u32 p_end, u32 tid, u32* out_mask) {
    if (tid < 32u) {
        bool ok = mla_pick_id(ids, stage_ids, row, picks, fl, from, to, p0 + tid, p_end) != 0xFFFFFFFFu;
        u32 m = __ballot_sync(0xFFFFFFFFu, ok);
        if (tid == 0u) *out_mask = m;
    }
}

template <bool USE_BF16, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_load_q(
    const mla_args& a, u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 q_reg[K_DIM >> 6u][4]) {
    constexpr u32 K_STEPS = K_DIM >> 6u;
    bool ok0 = h0 + g < a.heads, ok8 = h0 + g + 8u < a.heads;
    u64 n_off = u64(row) * a.q_nope_rs + u64(h0 + g) * a.q_nope_hs;
    const mma::x_t* q0 = ok0 ? (a.q + n_off) : nullptr;
    const mma::x_t* q8 = ok8 ? (a.q + n_off + u64(8u) * a.q_nope_hs) : nullptr;
    u64 r_off = u64(row) * a.q_rope_rs + u64(h0 + g) * a.q_rope_hs + a.q_rope_off;
    const mma::x_t* qr0 = ok0 ? (a.q_rope + r_off) : nullptr;
    const mma::x_t* qr8 = ok8 ? (a.q_rope + r_off + u64(8u) * a.q_rope_hs) : nullptr;
#if defined(MLA_ROT_Q)
    auto load_rot = [&](bool ok, const mma::x_t* qp, u32 c0, u32 c1) {
        float v[16][2]; mma::wht_q2_load(ok, qp, wl, t, v);
#pragma unroll
        for (u32 s = 0u; s < 8u; s++) {
            q_reg[s][c0] = ok ? attn_pack2<USE_BF16>(v[s * 2u][0], v[s * 2u][1]) : 0u;
            q_reg[s][c1] = ok ? attn_pack2<USE_BF16>(v[s * 2u + 1u][0], v[s * 2u + 1u][1]) : 0u;
        }
    };
    load_rot(ok0, q0, 0u, 2u); load_rot(ok8, q8, 1u, 3u);
    if constexpr (K_DIM > 512u) {
        u32 roff = wl * 16u + (t << 1);
        q_reg[8][0] = ok0 ? attn_load_pack2<USE_BF16>(qr0 + roff) : 0u;
        q_reg[8][1] = ok8 ? attn_load_pack2<USE_BF16>(qr8 + roff) : 0u;
        q_reg[8][2] = ok0 ? attn_load_pack2<USE_BF16>(qr0 + roff + 8u) : 0u;
        q_reg[8][3] = ok8 ? attn_load_pack2<USE_BF16>(qr8 + roff + 8u) : 0u;
    }
#else
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u32 step = wl * K_STEPS + s;
        bool rope = (K_DIM > 512u) && (step >= 32u);
        u32 off = rope ? ((step - 32u) * 16u + (t << 1)) : (step * 16u + (t << 1));
        const mma::x_t* p0 = ok0 ? ((rope ? qr0 : q0) + off) : nullptr;
        const mma::x_t* p8 = ok8 ? ((rope ? qr8 : q8) + off) : nullptr;
        q_reg[s][0] = ok0 ? attn_load_pack2<USE_BF16>(p0) : 0u;
        q_reg[s][1] = ok8 ? attn_load_pack2<USE_BF16>(p8) : 0u;
        q_reg[s][2] = ok0 ? attn_load_pack2<USE_BF16>(p0 + 8u) : 0u;
        q_reg[s][3] = ok8 ? attn_load_pack2<USE_BF16>(p8 + 8u) : 0u;
    }
#endif
}

template <u32 NT>
static __device__ __forceinline__ void mla_rescale(float o[NT][4], const float* corr, u32 g) {
    float c0 = corr[g], c1 = corr[g + 8u];
    if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
    }
}

template <bool USE_BF16, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_qk_half_swz(
    const u16 (*kv)[576], const u32 q_reg[K_DIM >> 6u][4], u32 krow, u32 kcol8, u32 wl, float s0[4]) {
    constexpr u32 K_STEPS = K_DIM >> 6u;
#if defined(MLA_ROT_Q)
    u32 q0 = wl * 16u + kcol8;
#else
    u32 q0 = wl * (K_STEPS * 2u) + kcol8;
#endif
    u32 base = u32(__cvta_generic_to_shared(&kv[krow][0])), r7 = krow & 7u;
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) {
        u32 addr = base + (((q0 + (k << 1u)) ^ r7) << 4u), b0[2], b1[2];
        attn_ldm_x2_s(b0, addr); attn_mma<USE_BF16>(s0, q_reg[k], b0);
        attn_ldm_x2_s(b1, addr + 128u); attn_mma<USE_BF16>(s0, q_reg[k + 4u], b1);
        if constexpr (K_STEPS > 8u) {
            if (k == 0u) {
                u32 b2[2];
#if defined(MLA_ROT_Q)
                attn_ldm_x2_s(b2, base + (((64u + (wl << 1u) + kcol8) ^ r7) << 4u));
#else
                attn_ldm_x2_s(b2, addr + 256u);
#endif
                attn_mma<USE_BF16>(s0, q_reg[8], b2);
            }
        }
    }
}

template <bool USE_BF16, u32 NT, u32 KV_STRIDE = 584u, u32 P_STRIDE = 20u, bool SWZ = false, u32 KV_OFF = 0xFFFFFFFFu>
static __device__ __forceinline__ void mla_pv_half(
    const u16 (*kv)[KV_STRIDE], const u32 (*p16)[P_STRIDE], u32 p_off, u32 d_base, u32 vrow, u32 vcol,
    u32 g, u32 t, float o[NT][4]) {
    u32 ap[4] = {p16[g][p_off + t], p16[g + 8u][p_off + t],
                 p16[g][p_off + t + 4u], p16[g + 8u][p_off + t + 4u]};
    u32 d8 = d_base >> 3u, r7 = vrow & 7u, d8_lo = d8 & 7u;
    u32 base = SWZ ? u32(__cvta_generic_to_shared(&kv[vrow][(d8 & ~7u) << 3u])) : 0u;
    (void)KV_OFF;
#pragma unroll
    for (u32 nt = 0u; nt < (NT & ~1u); nt += 2u) {
        u32 bv[4];
        if constexpr (SWZ) attn_ldm_x4_ts(bv, base + (((d8_lo + nt + vcol) ^ r7) << 4u));
        else attn_ldm_x4_t(bv, &kv[vrow][d_base + nt * 8u + vcol]);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        attn_mma<USE_BF16>(o[nt], ap, b0);
        attn_mma<USE_BF16>(o[nt + 1u], ap, b1);
    }
    if constexpr ((NT & 1u) != 0u) {
        u32 b8[2];
        if constexpr (SWZ) attn_ldm_x2_ts(b8, base + (((d8_lo + (NT - 1u)) ^ r7) << 4u));
        else attn_ldm_x2_t(b8, &kv[vrow][d_base + (NT - 1u) * 8u]);
        attn_mma<USE_BF16>(o[NT - 1u], ap, b8);
    }
}

template <u32 HEAD_SHIFT, u32 NTH, u32 OUT_W, bool USE_BF16, u32 NT, u32 K_DIM = 576u, typename SM>
static __device__ __forceinline__ bool mla_attend_init(
    const mla_args& a, SM& sm, u32 h_off, u32 wl, u32 g, u32 t,
    u32 q_reg[K_DIM >> 6u][4], float o[NT][4], mla_window& win) {
    constexpr u32 NH = 1u << HEAD_SHIFT;
    constexpr u32 OUT_STRIDE = OUT_W + 4u;
    u32 split = blockIdx.x, hgroups = (a.heads + NH - 1u) >> HEAD_SHIFT;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return false;
    win = mla_window_for<5u, HEAD_SHIFT>(a, sm);
    if (win.p_begin >= win.p_end) {
        u32 nh = (win.h0 + NH <= a.heads) ? NH : (a.heads - win.h0);
        attn_store_empty<OUT_W, OUT_STRIDE, NTH>(
            a.part, a.sinks, a.has_sinks, win.row, a.heads, win.h0, nh, split, a.splits, threadIdx.x);
        return false;
    }
    mla_load_q<USE_BF16, K_DIM>(a, win.row, win.h0 + h_off, wl, g, t, q_reg);
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    return true;
}

static __device__ __forceinline__ void mla_store_red(
    float red[4][16][32], u32 wl, u32 g, u32 rc0, u32 rc1, const float s0[4],
    const float s1[4], bool do_hi) {
    *reinterpret_cast<float2*>(&red[wl][g][rc0]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[wl][g + 8u][rc0]) = make_float2(s0[2], s0[3]);
    if (do_hi) {
        *reinterpret_cast<float2*>(&red[wl][g][rc1]) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(&red[wl][g + 8u][rc1]) = make_float2(s1[2], s1[3]);
    }
}

template <bool USE_BF16>
static __device__ __forceinline__ void mla_softmax_step(
    const float red[4][16][32], u32 p16[16][20], float* sm_m, float* sm_l, float* sm_corr,
    u32 h, u32 c, u32 sc0, u32 sc1, bool ok0, bool ok1, float scale2) {
    float v0 = ok0 ? (red[0][h][sc0] + red[1][h][sc0] + red[2][h][sc0] + red[3][h][sc0]) * scale2 : attn_neg_inf();
    float v1 = ok1 ? (red[0][h][sc1] + red[1][h][sc1] + red[2][h][sc1] + red[3][h][sc1]) * scale2 : attn_neg_inf();
    float tmax = fmaxf(v0, v1);
    for (u32 m = 1u; m < 16u; m <<= 1u) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, m));
    float om = sm_m[h], ol = sm_l[h], nm = (om > tmax) ? om : tmax;
    float cv = (ol > 0.0f) ? ((nm > om) ? attn_exp2(om - nm) : 1.0f) : 0.0f;
    float pv0 = ok0 ? attn_exp2(v0 - nm) : 0.0f, pv1 = ok1 ? attn_exp2(v1 - nm) : 0.0f;
    float pv0n = __shfl_xor_sync(0xFFFFFFFFu, pv0, 1u), pv1n = __shfl_xor_sync(0xFFFFFFFFu, pv1, 1u);
    if ((c & 1u) == 0u) {
        p16[h][c >> 1u] = attn_pack2<USE_BF16>(pv0, pv0n);
        p16[h][8u + (c >> 1u)] = attn_pack2<USE_BF16>(pv1, pv1n);
    }
    float ps = pv0 + pv1;
    for (u32 m = 1u; m < 16u; m <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, m);
    if (c == 0u) { sm_m[h] = nm; sm_l[h] = ol * cv + ps; sm_corr[h] = cv; }
}

static __device__ __forceinline__ void idx_relu_accum(float acc[2], const float s[4], float w0, float w1) {
    acc[0] += fmaxf(s[0], 0.f) * w0 + fmaxf(s[2], 0.f) * w1;
    acc[1] += fmaxf(s[1], 0.f) * w0 + fmaxf(s[3], 0.f) * w1;
}

#define MLA_EXTRA_PARAMS \
    , const mma::x_t* q_rope, u32 q_nope_rs, u32 q_nope_hs, u32 q_rope_rs, u32 q_rope_hs, \
    u32 q_rope_off

#define MLA_PARAMS(T) \
    const mma::x_t* q, const T* kv, const u32* ids, const u32* slots, const u32* positions, \
    const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys, u32 context, u32 heads, \
    u32 picks, u32 from_list, u32 before, u32 after, u32 splits, const u32* page_table, \
    u32 page_shift, u32 has_sinks, const T* kv_host, const u32* stage, u32 stage_ids_off, \
    u32 stage_kv_off MLA_EXTRA_PARAMS

#define MLA_PACK_ARGS \
    mla_args{q, kv, kv_host, ids, slots, positions, sinks, part, scale, rows, keys, context, \
             heads, picks, from_list, before, after, splits, page_table, page_shift, has_sinks, \
             stage, stage_ids_off, stage_kv_off, q_rope, q_nope_rs, q_nope_hs, q_rope_rs, \
             q_rope_hs, q_rope_off}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ u32 mla_pack4_fp8(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(v.x * inv, v.y * inv)) | (u32(mma::f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}
static __device__ __forceinline__ u32 mla_max4_scale(float4 a, float4 b, float& inv) {
    float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1u, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u, 4));
    return mma::mx_scale(mx, inv) * 0x01010101u;
}
static __device__ __forceinline__ u32 mla_prmt(u32 a, u32 b, u32 sel) {
    u32 out; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel)); return out;
}
template <typename SM>
static __device__ __forceinline__ const u8* mla_nope_at(const SM& sm, u32 b, u32 r, u32 col) {
    return &sm.nope[b][r][(((col >> 4u) ^ (r & 7u)) << 4u) + (col & 15u)];
}
// Resolves BT * 32 FP8 KV row pointers across warps.
template <u32 K_DIM, u32 BT = 1u>
static __device__ __forceinline__ void mla_load_fp8_ptrs(
    const mla_args& a, const mla_stage& st, u32 row, u32 slot, u32 from, u32 to,
    u32 p0, u32 p_end, u32 tid, u64* row_ptrs, u32* out_masks) {
    if (tid < BT * 32u) {
        u32 p = p0 + tid, c = 0xFFFFFFFFu;
        if (p < p_end) {
            if (a.from_list == 0u) c = p;
            else if (st.ids != nullptr) c = __ldg(st.ids + u64(row) * a.picks + p);
            else {
                u32 v = __ldg(a.ids + u64(row) * a.picks + p);
                if (v >= from && v < to) c = v;
            }
        }
        bool valid = c != 0xFFFFFFFFu, is_host = false;
        const u8* ptr = valid
            ? kv_row_ptr(a.kv, a.kv_host, st.kv, a.page_table, slot, c, a.context, a.page_shift, u64(K_DIM), is_host)
            : static_cast<const u8*>(a.kv);
        row_ptrs[tid] = reinterpret_cast<u64>(ptr) | (valid ? u64(is_host) : 2ull);
        u32 m = __ballot_sync(0xFFFFFFFFu, valid);
        if ((tid & 31u) == 0u) out_masks[tid >> 5u] = m;
    }
}
// Stages 32 FP8 RoPE rows from pre-resolved pointers.
template <bool DEV_ONLY = false, typename SM>
static __device__ __forceinline__ void mla_stage_fp8_rope(SM& sm, u32 b, u32 ptr_off, u32 r, u32 lane_s) {
    if (lane_s < 4u) {
        u64 raw = sm.row_ptrs[ptr_off + r];
        const u8* src = reinterpret_cast<const u8*>(raw & ~3ull) + 512u + (lane_s << 4u);
        u8* dst = &sm.rope[b][r][lane_s << 4u];
        if (!DEV_ONLY && (raw & 1ull) != 0ull) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        else attn_cp_async16(dst, src, ((raw & 2ull) == 0ull) ? 16u : 0u);
    }
    attn_cp_commit();
}
// Stages 32 FP8 NoPE and optional RoPE rows.
template <bool DEV_ONLY = false, bool WITH_ROPE = false, typename SM>
static __device__ __forceinline__ void mla_stage_fp8_nope(SM& sm, u32 b, u32 ptr_off, u32 r, u32 lane_s) {
    u64 raw = sm.row_ptrs[ptr_off + r];
    const u8* src = reinterpret_cast<const u8*>(raw & ~3ull);
    if (!DEV_ONLY && (raw & 1ull) != 0ull) {
        if constexpr (WITH_ROPE) if (lane_s < 4u)
            *reinterpret_cast<uint4*>(&sm.rope[b][r][lane_s << 4u]) =
                *reinterpret_cast<const uint4*>(src + 512u + (lane_s << 4u));
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 ch = lane_s + (i << 3u);
            *reinterpret_cast<uint4*>(&sm.nope[b][r][(ch ^ (r & 7u)) << 4u]) =
                *reinterpret_cast<const uint4*>(src + (ch << 4u));
        }
    } else {
        u32 bytes = ((raw & 2ull) == 0ull) ? 16u : 0u;
        if constexpr (WITH_ROPE) if (lane_s < 4u)
            attn_cp_async16(&sm.rope[b][r][lane_s << 4u], src + 512u + (lane_s << 4u), bytes);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 ch = lane_s + (i << 3u);
            attn_cp_async16(&sm.nope[b][r][(ch ^ (r & 7u)) << 4u], src + (ch << 4u), bytes);
        }
    }
    attn_cp_commit();
}
// Online base-2 softmax and E4M3 quantization for one tile.
template <typename SM>
static __device__ __forceinline__ void mla_mx8_softmax(
    SM& sm, u32 hg, u32 h_off, u32 lwarp, u32 lane, u32 mask, float scale2) {
    u32 h = (lwarp << 1u) | (lane >> 4u), seg = lane & 15u, c = seg << 1u, sc = c ^ mla_red_swz(h);
    float2 r0 = *reinterpret_cast<const float2*>(&sm.red[hg][0][h][sc]);
    float2 r1 = *reinterpret_cast<const float2*>(&sm.red[hg][1][h][sc]);
    float2 r2 = *reinterpret_cast<const float2*>(&sm.red[hg][2][h][sc]);
    float2 r3 = *reinterpret_cast<const float2*>(&sm.red[hg][3][h][sc]);
    float x0, x1;
    if (mask == 0xFFFFFFFFu) {
        x0 = (r0.x + r1.x + r2.x + r3.x) * scale2; x1 = (r0.y + r1.y + r2.y + r3.y) * scale2;
    } else {
        x0 = ((mask >> c) & 1u) ? (r0.x + r1.x + r2.x + r3.x) * scale2 : attn_neg_inf();
        x1 = ((mask >> (c + 1u)) & 1u) ? (r0.y + r1.y + r2.y + r3.y) * scale2 : attn_neg_inf();
    }
    float mx = fmaxf(x0, x1);
#pragma unroll
    for (u32 off = 8u; off > 0u; off >>= 1u) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off, 16));
    float old_m = sm.m[h_off + h], old_l = sm.l[h_off + h], nm = fmaxf(old_m, mx);
    float corr = (old_l > 0.0f) ? ((nm > old_m) ? attn_exp2(old_m - nm) : 1.0f) : 0.0f;
    float p0v, p1v;
    if (mask == 0xFFFFFFFFu) {
        p0v = attn_exp2(x0 - nm); p1v = attn_exp2(x1 - nm);
    } else {
        p0v = ((mask >> c) & 1u) ? attn_exp2(x0 - nm) : 0.0f;
        p1v = ((mask >> (c + 1u)) & 1u) ? attn_exp2(x1 - nm) : 0.0f;
    }
    float psum = p0v + p1v;
#pragma unroll
    for (u32 off = 8u; off > 0u; off >>= 1u) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off, 16);
    float pmax = (mx >= nm) ? 1.0f : attn_exp2(mx - nm), pinv;
    u32 pscale = mma::mx_scale(pmax, pinv);
    sm.p8[hg][h][((seg & 3u) << 1u) | ((seg >> 2u) & 1u) | ((seg >> 3u) << 3u)] =
        mma::f2_e4m3x2(p0v * pinv, p1v * pinv);
    if (seg == 0u) {
        sm.m[h_off + h] = nm; sm.l[h_off + h] = old_l * corr + psum;
        sm.corr[h_off + h] = corr; sm.p_sc[hg][h] = pscale;
    }
}
template <u32 K_DIM, bool SPLIT_WL>
static __device__ __forceinline__ void mla_mx8_load_q(
    const mla_args& a, u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 lane, u32 (*qa)[4], u32* q_sa) {
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    bool ok0 = h0 + g < a.heads, ok8 = h0 + g + 8u < a.heads;
    u64 n_off = u64(row) * a.q_nope_rs + u64(h0 + g) * a.q_nope_hs;
    u64 r_off = u64(row) * a.q_rope_rs + u64(h0 + g) * a.q_rope_hs + a.q_rope_off;
    const mma::x_t *q0 = ok0 ? (a.q + n_off) : nullptr, *q8 = ok8 ? (a.q + n_off + u64(8u) * a.q_nope_hs) : nullptr;
    const mma::x_t *qr0 = ok0 ? (a.q_rope + r_off) : nullptr, *qr8 = ok8 ? (a.q_rope + r_off + u64(8u) * a.q_rope_hs) : nullptr;
#pragma unroll
    for (u32 s = 0u; s < Q_STEPS; s++) {
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), b0 = a0, a1 = a0, b1 = a0;
        if constexpr (SPLIT_WL) {
            if (s < 4u) {
                u32 off = ((wl * 4u + s) << 5u) + (t << 2u);
                if (ok0) { a0 = mma::load_x4(q0 + off); b0 = mma::load_x4(q0 + off + 16u); }
                if (ok8) { a1 = mma::load_x4(q8 + off); b1 = mma::load_x4(q8 + off + 16u); }
            } else if constexpr (K_DIM > 512u) if (wl < 2u) {
                u32 off = (wl << 5u) + (t << 2u);
                if (ok0) { a0 = mma::load_x4(qr0 + off); b0 = mma::load_x4(qr0 + off + 16u); }
                if (ok8) { a1 = mma::load_x4(qr8 + off); b1 = mma::load_x4(qr8 + off + 16u); }
            }
        } else {
            u32 step = wl * Q_STEPS + s, k0 = step * 32u + (t << 2u);
            if (k0 < K_DIM) {
                bool rope = (K_DIM > 512u) && (step >= 16u);
                u32 off = rope ? (k0 - 512u) : k0;
                if (ok0) { const mma::x_t* p0 = (rope ? qr0 : q0) + off; a0 = mma::load_x4(p0); b0 = mma::load_x4(p0 + 16u); }
                if (ok8) { const mma::x_t* p8 = (rope ? qr8 : q8) + off; a1 = mma::load_x4(p8); b1 = mma::load_x4(p8 + 16u); }
            }
        }
        float inv0, inv1; u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
        q_sa[s] = (lane & 1u) ? sc1 : sc0;
        qa[s][0] = mla_pack4_fp8(a0, inv0); qa[s][1] = mla_pack4_fp8(a1, inv1);
        qa[s][2] = mla_pack4_fp8(b0, inv0); qa[s][3] = mla_pack4_fp8(b1, inv1);
    }
}
template <u32 NT>
static __device__ __forceinline__ void mla_mx8_store_o(
    const mla_args& a, const float o[NT][4], const float* l_ptr, const float* m_ptr,
    u32 row, u32 h0, u32 split, u32 d_base, u32 g, u32 t, u32 tid_hg, u32 nh_lim) {
    static_assert((NT & 1u) == 0u, "mla_mx8_store_o requires even NT");
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 head = g + (hi << 3u);
        if (h0 + head >= a.heads) continue;
        float inv = a.splits == 1u && l_ptr[head] > 0.0f ? 1.0f / l_ptr[head] : 1.0f;
        u64 base = a.splits == 1u ? u64(row * a.heads + h0 + head) * 512ull
                                  : (u64(row * a.heads + h0 + head) * a.splits + split) * 516ull;
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt += 2u) {
            u32 col = d_base + nt * 8u + (t << 2u);
            mma::store_y4(a.part + base + col, make_float4(
                o[nt][hi * 2u] * inv, o[nt + 1u][hi * 2u] * inv,
                o[nt][hi * 2u + 1u] * inv, o[nt + 1u][hi * 2u + 1u] * inv));
        }
    }
    if (a.splits > 1u && tid_hg < nh_lim && h0 + tid_hg < a.heads) {
        u64 base = (u64(row * a.heads + h0 + tid_hg) * a.splits + split) * 516ull;
        mma::store_y2(a.part + base + 512u, m_ptr[tid_hg], l_ptr[tid_hg]);
    }
}
template <bool PRELOAD_NEXT = false>
static __device__ __forceinline__ void idx_mx8_half16(
    const u8 tile[32][128], const u32 qa[2][4][4], const u32 q_sa[2], const float w_reg[2][2],
    u32 krow, u32 next_krow, u32 l_ch, u32 l_row7, u32 kb[4], float acc[4]) {
    float s0[2][4] = {}, s1[2][4] = {};
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 sa0 = q_sa[0] >> (ds << 3u), sa1 = q_sa[1] >> (ds << 3u);
        mma::mma_mx8(s0[0], qa[0][ds], kb, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[0], qa[1][ds], kb, sa1, 0x7F7F7F7Fu);
        mma::mma_mx8(s0[1], qa[0][ds], kb + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[1], qa[1][ds], kb + 2u, sa1, 0x7F7F7F7Fu);
        if (ds < 3u) {
            attn_ldm_x4(kb, &tile[krow][((((ds + 1u) << 1u) | l_ch) ^ l_row7) << 4u]);
        } else if constexpr (PRELOAD_NEXT) {
            attn_ldm_x4(kb, &tile[next_krow][(l_ch ^ l_row7) << 4u]);
        }
    }
    float w00 = w_reg[0][0], w01 = w_reg[0][1], w10 = w_reg[1][0], w11 = w_reg[1][1];
    acc[0] = fmaxf(s0[0][0], 0.f) * w00 + fmaxf(s0[0][2], 0.f) * w01;
    acc[1] = fmaxf(s0[0][1], 0.f) * w00 + fmaxf(s0[0][3], 0.f) * w01;
    idx_relu_accum(acc + 0u, s1[0], w10, w11);
    acc[2] = fmaxf(s0[1][0], 0.f) * w00 + fmaxf(s0[1][2], 0.f) * w01;
    acc[3] = fmaxf(s0[1][1], 0.f) * w00 + fmaxf(s0[1][3], 0.f) * w01;
    idx_relu_accum(acc + 2u, s1[1], w10, w11);
}
#endif

template <u32 BK, u32 DT, typename Swz>
static __device__ __forceinline__ void attn_flash_pv(
    float o[DT][4], const u32 pa[BK / 16u][4], u32 vtile, u32 ch_base, u32 lane, Swz swz) {
    const u32 mi = lane >> 3u;
#pragma unroll
    for (u32 kk = 0u; kk < BK / 16u; kk++) {
        const u32 vr = (kk << 4u) + ((mi & 1u) << 3u) + (lane & 7u);
#pragma unroll
        for (u32 dp = 0u; dp < DT / 2u; dp++) {
            u32 vb[4];
            u32 ch = ch_base + (dp << 1u) + (mi >> 1u);
            attn_ldm_x4_ts(vb, vtile + swz(vr, ch));
            mma::mma_bf16_m16n8k16(o[dp * 2u], pa[kk], vb);
            mma::mma_bf16_m16n8k16(o[dp * 2u + 1u], pa[kk], vb + 2u);
        }
    }
}

template <u32 DT>
static __device__ __forceinline__ void attn_flash_store(
    mma::y_t* oh, const float o[DT][4], float l0, float l1, u32 r0, u32 r1, u32 queries,
    u64 q_stride, u32 t) {
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    mma::y_t* oh0 = oh + u64(r0) * q_stride + (t << 1u);
    mma::y_t* oh1 = oh + u64(r1) * q_stride + (t << 1u);
#pragma unroll
    for (u32 i = 0u; i < DT; i++) {
        u32 c = i << 3u;
        if (r0 < queries) mma::store_y2(oh0 + c, o[i][0] * i0, o[i][1] * i0);
        if (r1 < queries) mma::store_y2(oh1 + c, o[i][2] * i1, o[i][3] * i1);
    }
}

// Detects uniform prefix [0..own) across block query rows.
static __device__ __forceinline__ bool attn_listed_prefix(
    u32* scratch, const u32* lists, u32 seq, u32 queries, u32 keys, u32 picks, u32 q0, u32 bq,
    u32 tid, u32 threads, u32& out_own) {
    if (tid == 0u) {
        scratch[0] = min(picks, keys);
        scratch[1] = 1u;
    }
    __syncthreads();
    const u64 base = (u64(seq) * queries + q0) * picks;
    const u32* row0 = lists + base;
    for (u32 j = tid; j < picks; j += threads) {
        if (row0[j] >= keys) atomicMin(&scratch[0], j);
    }
    __syncthreads();
    const u32 own = scratch[0];
    const u32 live_q = min(bq, queries - q0);
    const u32 warp = tid >> 5u, lane = tid & 31u, warps = threads >> 5u;
    u32 bad = 0u;
    for (u32 r = warp; r < live_q; r += warps) {
        const u32* row = lists + base + u64(r) * picks;
        for (u32 j = lane; j < picks; j += 32u) {
            u32 val = row[j];
            bool match = (j < own) ? (val == j) : (val >= keys);
            if (!match) bad = 1u;
        }
    }
    if (__any_sync(0xFFFFFFFFu, bad) && lane == 0u) scratch[1] = 0u;
    __syncthreads();
    bool ok = scratch[1] != 0u;
    __syncthreads();
    out_own = own;
    return ok;
}

// Exact online-softmax fallback for arbitrary non-prefix listed key indices.
template <u32 D, u32 BQ, u32 WARPS>
static __device__ __noinline__ void attn_listed_slow(
    const u16* q, const u16* k, const u16* v, mma::y_t* out, const u32* lists, float scale,
    u32 queries, u32 keys, u32 past, u32 heads, u32 kv_heads, u32 back, u32 ahead, u32 picks,
    u32 seq, u32 head, u32 kvh, u32 q0, u32 tid) {
    constexpr u32 PER = D / 32u;
    const u32 warp = tid >> 5u, lane = tid & 31u, live_q = min(BQ, queries - q0);
    const u64 q_stride = u64(heads) * D, kv_stride = u64(kv_heads) * D;
    const u16* qh = q + u64(seq) * queries * q_stride + u64(head) * D;
    const u16* kh = k + u64(seq) * keys * kv_stride + u64(kvh) * D;
    const u16* vh = v + u64(seq) * keys * kv_stride + u64(kvh) * D;
    mma::y_t* oh = out + u64(seq) * queries * q_stride + u64(head) * D;
    const float sl = scale * 1.4426950408889634f;
    for (u32 r = warp; r < live_q; r += WARPS) {
        u32 row = q0 + r, p = past + row;
        u32 w_lo = p > back ? p - back : 0u;
        u32 w_hi = (keys == 0u) ? 0u : ((keys - 1u - min(p, keys - 1u) > ahead) ? (p + ahead + 1u) : keys);
        float qv[PER], ov[PER];
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            qv[i] = prim::from_bf16(qh[u64(row) * q_stride + lane + i * 32u]) * sl;
            ov[i] = 0.f;
        }
        const u32* r_ids = lists + (u64(seq) * queries + row) * picks;
        float mc = attn_neg_inf(), lc = 0.f;
        for (u32 pi = 0u; pi < picks; pi++) {
            u32 j = r_ids[pi];
            if (j < w_lo || j >= w_hi) continue;
            float dot = 0.f;
#pragma unroll
            for (u32 i = 0u; i < PER; i++) {
                dot = fmaf(qv[i], prim::from_bf16(kh[u64(j) * kv_stride + lane + i * 32u]), dot);
            }
#pragma unroll
            for (u32 o = 16u; o > 0u; o >>= 1u) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
            float mn = fmaxf(mc, dot);
            float a = (mc == attn_neg_inf()) ? 0.f : attn_exp2(mc - mn);
            float w = attn_exp2(dot - mn);
            lc = lc * a + w;
            mc = mn;
#pragma unroll
            for (u32 i = 0u; i < PER; i++) {
                ov[i] = fmaf(w, prim::from_bf16(vh[u64(j) * kv_stride + lane + i * 32u]), ov[i] * a);
            }
        }
        float inv = lc > 0.f ? 1.f / lc : 0.f;
#pragma unroll
        for (u32 i = 0u; i < PER; i++) {
            mma::store_y(oh, u64(row) * q_stride + lane + i * 32u, ov[i] * inv);
        }
    }
}

struct mla_lane_coords { u32 krow, kcol8, vrow, vcol8, cb; };

static __device__ __forceinline__ mla_lane_coords mla_coords(u32 wg, u32 lane) {
    return {wg * 8u + (lane & 7u), (lane >> 3u) & 1u, lane & 15u, lane >> 4u, wg * 8u};
}

static __device__ __forceinline__ void mla_sync_ids(
    const mla_args& a, const mla_stage& st, const mla_window& win, u32 p0, u32 tid,
    u32* tile_ids, u32* valid_mask) {
    if (a.from_list != 0u) {
        mla_load_ids(a.ids, st.ids, win.row, a.picks, win.from, win.to, p0, win.p_end, tid, tile_ids, valid_mask);
        prim::block_sync();
    }
}

static __device__ __forceinline__ u32 mla_tile_vmask(u32 from_list, u32 valid_mask, u32 p0, u32 p_end) {
    return (from_list != 0u) ? valid_mask
        : ((p0 + 32u <= p_end) ? 0xFFFFFFFFu : ((1u << (p_end - p0)) - 1u));
}

static __device__ __forceinline__ float mla_prep_loop(
    const mla_args& a, const mla_stage& st, const mla_window& win,
    u32 split, u32 tid, u32 nh, float* m, u32* tile_ids, u32* valid_mask) {
    constexpr float LOG2E = 1.4426950408889634074f;
    if (a.has_sinks != 0u && split == 0u && tid < nh && m[tid] > attn_neg_inf()) m[tid] *= LOG2E;
    mla_sync_ids(a, st, win, win.p_begin, tid, tile_ids, valid_mask);
    return a.scale * LOG2E;
}

static __device__ __forceinline__ void mla_finalize_m(const mla_args& a, u32 tid, u32 nh, float* m) {
    constexpr float LN2 = 0.69314718055994530942f;
    if (a.splits > 1u && tid < nh && m[tid] > attn_neg_inf()) m[tid] *= LN2;
    if (a.splits > 1u) prim::block_sync();
}

#endif
