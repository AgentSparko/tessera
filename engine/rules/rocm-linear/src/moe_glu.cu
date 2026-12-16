// RDNA 3/3.5 HIP fused picked trellis gate, up and SwiGLU.

#include "moe.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Gate output WHT128, `sv`, then SiLU or softcapped SiLU.
TESSERA_FN void rocm_glu_gate(float v[4], const float sv[4], u32 gpost, float gcap) {
    trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float g = v[i] * sv[i];
        if (gpost == 4u) {
            float half = (gcap * tanhf(g * (1.0f / gcap))) * 0.5f;
            v[i] = half + half * tanhf(0.5f * g);
        } else if (gpost == 7u) {
            float c = fminf(g, gcap);
            v[i] = c / (1.0f + expf(-c));
        } else {
            v[i] = g / (1.0f + expf(-g));
        }
    }
}

// Up output WHT128, `sv`, softcap, times gate, then store.
TESSERA_FN void rocm_glu_put(float vu[4], const float vg[4], const float sv[4], u32 upost,
                             float ucap, float* out, u32 n, u32 row, u32 base) {
    trellis::wht128(vu, trellis::INV_SQRT128);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float u = vu[i] * sv[i];
        float c = (upost == 3u) ? ucap * tanhf(u * (1.0f / ucap))
                                : ((upost == 6u) ? fminf(fmaxf(u, -ucap), ucap) : u);
        vu[i] = vg[i] * c;
    }
    *reinterpret_cast<float4*>(out + u64(row) * n + base) = make_float4(vu[0], vu[1], vu[2], vu[3]);
}

// Staged row epilogue: keep the gate, or store the product.
TESSERA_FN void rocm_glu_row(const float* staged, const float* sv_e, float vg[4], u32 pass,
                             u32 gpost, float gcap, u32 upost, float ucap, float* out, u32 n,
                             u32 row, u32 base) {
    float v[4], sv[4];
    trellis::load4(staged + ((threadIdx.x & 31u) << 2u), v);
    trellis::load4(sv_e + base, sv);
    if (pass == 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) vg[i] = v[i];
        rocm_glu_gate(vg, sv, gpost, gcap);
    } else {
        rocm_glu_put(v, vg, sv, upost, ucap, out, n, row, base);
    }
}

// Operands of one expert matrix.
struct rocm_glu_side {
    const u8* w;
    const u8* mat;
    const float* su;
    const float* sv;
    u32 ek;
};

// Gate and up operands of one expert.
struct rocm_glu_pair {
    rocm_glu_side gate, up;

    // Picks a side without a dynamic array index.
    TESSERA_FN const rocm_glu_side& at(u32 pass) const { return pass == 0u ? gate : up; }
};

// Resolves the up matrix of local expert `e`.
TESSERA_FN void rocm_glu_up(rocm_glu_pair& g, const u8* wu, const float* suu, const float* svu,
                            u32 n, u32 k, u32 bits, u32 e, u32 ob, u32 split) {
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && split == 0u) trellis::note_hit(wu, e);
    g.up.w = wu;
    g.up.mat = rocm_picked_mat(wu, n, k, bits, e, g.up.ek);
    g.up.su = suu;
    g.up.sv = svu;
}

template <u32 R, u32 BOOK, u32 W = 2048u>
TESSERA_FN void rocm_glu_acc(
    rocm_ptr_smem<R, W>& sm, const u32* row_ids, const float* x, const float* signs, const u8* w,
    const u8* mat, const float* sur, u32 n, u32 k, u32 repeat, u32 ob, u32 nr, u32 ks, u32 split,
    u32 ek, float (&acc0)[R], float (&acc1)[R]) {
    if constexpr (W == 2304u) {
        rocm_ptr_acc<9u, BOOK, true>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1, signs);
    } else {
        ROCM_BY_WIDTH(ek, rocm_ptr_acc, BOOK, true, sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1, signs)
    }
}

// Sums split-K gate and up partials with SwiGLU.
TESSERA_FN void rocm_glu_reduce_strip(const float* part, const float* svg, const float* svu,
                                      float* out, u32 rows, u32 n, u32 r, u32 e, u32 ob, u32 ks,
                                      u32 gpost, float gcap, u32 upost, float ucap, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    u64 off = u64(r) * n + base, stride = u64(rows) * n;
    float vg[4] = {}, vu[4] = {};
    for (u32 s = 0u; s < ks; s++) {
        float pg[4], pu[4];
        trellis::load4(part + u64(s) * stride + off, pg);
        trellis::load4(part + u64(ks + s) * stride + off, pu);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            vg[i] += pg[i];
            vu[i] += pu[i];
        }
    }
    float sg[4], su[4];
    trellis::load4(svg + u64(e) * n + base, sg);
    trellis::load4(svu + u64(e) * n + base, su);
    rocm_glu_gate(vg, sg, gpost, gcap);
    rocm_glu_put(vu, vg, su, upost, ucap, out, n, r, base);
}

// Up to R decode rows with optional fused split-K.
template <u32 R, u32 BOOK, u32 W = 2048u>
TESSERA_FN void rocm_glu_dec(rocm_ptr_smem<R, W>& sm, const u32* row_ids, const float* x,
                             const float* signs, const rocm_glu_pair& g, float* out,
                             float* part_buf, u32* cnt, u32 rows, u32 n, u32 k, u32 repeat,
                             u32 gpost, float gcap, u32 upost, float ucap, u32 e, u32 ob, u32 nr,
                             u32 ks, u32 split) {
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u, base = (ob << 7u) + (lane << 2u);
    float vg[4];
    float* p_dst = (R == 1u && cnt != nullptr) ? part_buf : out;
#pragma unroll
    for (u32 pass = 0u; pass < 2u; pass++) {
        const rocm_glu_side& side = g.at(pass);
        float acc0[R], acc1[R];
        rocm_glu_acc<R, BOOK>(sm, row_ids, x, signs, side.w, side.mat, side.su + u64(e) * k, n, k,
                              repeat, ob, nr, ks, split, side.ek, acc0, acc1);
        if (ks > 1u) {
            float* part = p_dst + u64(pass) * ks * rows * n;
            rocm_ptr_part<R>(part, row_ids, rows, n, ob, split, nr, acc0, acc1);
        } else {
            rocm_ptr_stage<R>(sm, nr, acc0, acc1);
            if (j < nr) {
                rocm_glu_row(sm.out[j], side.sv + u64(e) * n, vg, pass, gpost, gcap, upost, ucap,
                             out, n, rocm_ptr_row<R>(row_ids, j), base);
            }
        }
        if (pass == 0u) prim::lds_barrier();
    }
    if constexpr (R == 1u) {
        if (ks > 1u && cnt != nullptr) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            prim::block_sync();
            u32 r = blockIdx.y;
            if (threadIdx.x == 0u) {
                u32 cidx = r * (n >> 7u) + ob;
                u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == ks) ? 1u : 0u;
                if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
                sm.out[0][0] = last ? 1.0f : 0.0f;
            }
            prim::block_sync();
            if (sm.out[0][0] == 0.0f) return;
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (j == 0u) {
                rocm_glu_reduce_strip(part_buf, g.gate.sv, g.up.sv, out, rows, n, r, e, ob, ks,
                                      gpost, gcap, upost, ucap, lane);
            }
        }
    }
}

template <u32 NT, u32 BOOK, u32 W = 2048u>
TESSERA_FN void rocm_glu_pf_acc(
    rocm_pf_smem<NT, W>& sm, const u16* pre, const u8* w, const u8* mat, u32 n, u32 k, u32 ob,
    u32 st, u32 total_sub, u32 nr, u32 ek, trellis::v8f (&acc)[NT]) {
    if constexpr (W == 2304u) {
        rocm_pf_acc<9u, BOOK, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    } else if (ek == 4u) {
        rocm_pf_acc<4u, BOOK, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    } else if (ek == 6u) {
        rocm_pf_acc<6u, BOOK, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    } else {
        rocm_pf_acc<8u, BOOK, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    }
}

// Grouped WMMA prefill: gate pass, then up pass.
template <u32 NT, u32 BOOK, u32 W = 2048u>
TESSERA_FN void rocm_glu_pf(const u16* pre_g, const u16* pre_u, const u8* wg, const u8* wu,
                            const u32* meta, const float* svg, const float* svu, float* out,
                            u32 rows, u32 n, u32 k, u32 count, u32 gbits, u32 ubits, u32 gpost,
                            float gcap, u32 upost, float ucap) {
    constexpr u32 RP = 2u * NT;
    __shared__ rocm_pf_smem<NT, W> sm;
    __shared__ u32 row_ids[16u * NT];
    rocm_glu_pair g;
    u32 ob, split, e, nr, st;
    if (!rocm_pf_start<16u * NT>(wg, meta, out, rows, n, k, count, gbits, 1u, row_ids, ob, split, e,
                                 g.gate.ek, nr, st, g.gate.mat)) {
        return;
    }
    g.gate.w = wg;
    g.gate.sv = svg;
    rocm_glu_up(g, wu, nullptr, svu, n, k, ubits, e, ob, split);
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u, base = (ob << 7u) + (lane << 2u);
    float vg[RP][4];
#pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; pass++) {
        const rocm_glu_side& side = g.at(pass);
        trellis::v8f acc[NT];
        rocm_glu_pf_acc<NT, BOOK>(sm, pass == 0u ? pre_g : pre_u, side.w, side.mat, n, k, ob, st,
                                  meta[1], nr, side.ek, acc);
        rocm_pf_stage<NT>(sm, acc, 0u);
#pragma unroll
        for (u32 ri = 0u; ri < RP; ri++) {
            u32 r = ri * 8u + j;
            if (r < nr) {
                rocm_glu_row(sm.out[r], side.sv + u64(e) * n, vg[ri], pass, gpost, gcap, upost,
                             ucap, out, n, row_ids[r], base);
            }
        }
        prim::lds_barrier();
    }
}

}  // namespace

#define ROCM_GLU_THREADS 256
#define ROCM_GLU_RED_THREADS 32
#ifdef ROCM_GLU_WAVES
#define ROCM_GLU_BOUNDS \
    __launch_bounds__(ROCM_GLU_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_GLU_WAVES, 16)))
#else
#define ROCM_GLU_BOUNDS __launch_bounds__(ROCM_GLU_THREADS)
#endif
#ifdef ROCM_GLU_RED_WAVES
#define ROCM_GLU_RED_BOUNDS                                                                  \
    __launch_bounds__(ROCM_GLU_RED_THREADS)                                                  \
        __attribute__((amdgpu_waves_per_eu(ROCM_GLU_RED_WAVES, 16)))
#else
#define ROCM_GLU_RED_BOUNDS __launch_bounds__(ROCM_GLU_RED_THREADS)
#endif

#define ROCM_GLU_DEC_DEF(NAME, BOOK, W)                                                         \
    extern "C" __global__ ROCM_GLU_BOUNDS void NAME(                                            \
        const float* x, const u8* wg, const u8* wu, const u32* ids, const float* sug,           \
        const float* svg, const float* suu, const float* svu, float* out, u32 rows, u32 n,      \
        u32 k, u32 count, u32 repeat, u32 first, u32 gbits, u32 ubits, u32 gpost, float gcap,   \
        u32 upost, float ucap, u32 ks, float* part, u32* cnt, const float* signs,               \
        u32 has_signs) {                                                                        \
        __shared__ rocm_ptr_smem<1u, W> sm;                                                     \
        rocm_glu_pair g;                                                                        \
        u32 ob, split, r, e;                                                                    \
        if (!rocm_pick_start(wg, ids, out, rows, n, k, count, first, gbits, ks, ob, split, r,   \
                             e, g.gate.ek, g.gate.mat)) {                                       \
            if (ks > 1u && ob < (n >> 7u) && r < rows && split == 0u && threadIdx.x < 128u) {   \
                out[u64(r) * n + (ob << 7u) + threadIdx.x] = 0.0f;                              \
            }                                                                                   \
            return;                                                                             \
        }                                                                                       \
        g.gate.w = wg;                                                                          \
        g.gate.su = sug;                                                                        \
        g.gate.sv = svg;                                                                        \
        rocm_glu_up(g, wu, suu, svu, n, k, ubits, e, ob, split);                                \
        rocm_glu_dec<1u, BOOK>(sm, nullptr, x, has_signs ? signs : nullptr, g, out, part, cnt,  \
                               rows, n, k, repeat, gpost, gcap, upost, ucap, e, ob, 1u, ks,     \
                               split);                                                          \
    }

#define ROCM_GLU_GRP_DEF(NAME, BOOK, W)                                                         \
    extern "C" __global__ ROCM_GLU_BOUNDS void NAME(                                            \
        const float* x, const u8* wg, const u8* wu, const u32* meta, const float* sug,          \
        const float* svg, const float* suu, const float* svu, float* out, u32 rows, u32 n,      \
        u32 k, u32 count, u32 repeat, u32, u32 gbits, u32 ubits, u32 gpost, float gcap,         \
        u32 upost, float ucap, u32 ks, const float* signs, u32 has_signs) {                     \
        __shared__ rocm_ptr_smem<8u, W> sm;                                                     \
        __shared__ u32 row_ids[8];                                                              \
        rocm_glu_pair g;                                                                        \
        u32 ob, split, e, nr, st;                                                               \
        if (!rocm_pf_start<8u>(wg, meta, out, rows, n, k, count, gbits, ks, row_ids, ob, split, \
                               e, g.gate.ek, nr, st, g.gate.mat)) {                             \
            return;                                                                             \
        }                                                                                       \
        g.gate.w = wg;                                                                          \
        g.gate.su = sug;                                                                        \
        g.gate.sv = svg;                                                                        \
        rocm_glu_up(g, wu, suu, svu, n, k, ubits, e, ob, split);                                \
        rocm_glu_dec<8u, BOOK>(sm, row_ids, x, has_signs ? signs : nullptr, g, out, nullptr,    \
                               nullptr, rows, n, k, repeat, gpost, gcap, upost, ucap, e, ob,    \
                               nr, ks, split);                                                  \
    }

ROCM_GLU_DEC_DEF(rocm_pick_glu_pmcgxt, trellis::BOOK_PMCGX, 2048u)
ROCM_GLU_DEC_DEF(rocm_pick_glu_mul1t, trellis::BOOK_MUL1, 2048u)
ROCM_GLU_DEC_DEF(rocm_pick_glu_p16t, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_GLU_DEC_DEF(rocm_pick_glu_p16k9, trellis::BOOK_PMUL1X_F16, 2304u)
ROCM_GLU_GRP_DEF(rocm_pick_glu_grpt, trellis::BOOK_PMCGX, 2048u)
ROCM_GLU_GRP_DEF(rocm_pick_glu_grpm1, trellis::BOOK_MUL1, 2048u)
ROCM_GLU_GRP_DEF(rocm_pick_glu_grpp16, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_GLU_GRP_DEF(rocm_pick_glu_gk9, trellis::BOOK_PMUL1X_F16, 2304u)
#undef ROCM_GLU_DEC_DEF
#undef ROCM_GLU_GRP_DEF

// Sums split-K gate and up partials and applies SwiGLU.
extern "C" __global__ ROCM_GLU_RED_BOUNDS void rocm_pick_glu_reduce(
    const float* part, const u32* ids, const float* svg, const float* svu, float* out, u32 rows,
    u32 n, u32 count, u32 first, u32 ks, u32 gpost, float gcap, u32 upost, float ucap) {
    u32 ob = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 raw = ids[r];
    if (raw < first || raw - first >= count) {
        *reinterpret_cast<float4*>(out + u64(r) * n + (ob << 7u) + (lane << 2u)) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    rocm_glu_reduce_strip(part, svg, svu, out, rows, n, r, raw - first, ob, ks, gpost, gcap, upost,
                          ucap, lane);
}

#define ROCM_GLU_PF_DEF(NAME, NT, BOOK, W)                                                     \
    extern "C" __global__ ROCM_GLU_BOUNDS void NAME(                                           \
        const u16* pre_g, const u16* pre_u, const u8* wg, const u8* wu, const u32* meta,       \
        const float* svg, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count,     \
        u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap) {                  \
        rocm_glu_pf<NT, BOOK, W>(pre_g, pre_u, wg, wu, meta, svg, svu, out, rows, n, k, count, \
                                 gbits, ubits, gpost, gcap, upost, ucap);                      \
    }

ROCM_GLU_PF_DEF(rocm_pick_glu_pf16_pmcgx, 1u, trellis::BOOK_PMCGX, 2048u)
ROCM_GLU_PF_DEF(rocm_pick_glu_pf32_pmcgx, 2u, trellis::BOOK_PMCGX, 2048u)
ROCM_GLU_PF_DEF(rocm_glu_pf16_mul1, 1u, trellis::BOOK_MUL1, 2048u)
ROCM_GLU_PF_DEF(rocm_glu_pf32_mul1, 2u, trellis::BOOK_MUL1, 2048u)
ROCM_GLU_PF_DEF(rocm_glu_pf16_p16, 1u, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_GLU_PF_DEF(rocm_glu_pf32_p16, 2u, trellis::BOOK_PMUL1X_F16, 2048u)
ROCM_GLU_PF_DEF(rocm_glu_pf16_p16k9, 1u, trellis::BOOK_PMUL1X_F16, 2304u)
ROCM_GLU_PF_DEF(rocm_glu_pf32_p16k9, 2u, trellis::BOOK_PMUL1X_F16, 2304u)
#undef ROCM_GLU_PF_DEF
#undef ROCM_GLU_BOUNDS
#undef ROCM_GLU_RED_BOUNDS
#undef ROCM_GLU_THREADS
#undef ROCM_GLU_RED_THREADS

#endif
