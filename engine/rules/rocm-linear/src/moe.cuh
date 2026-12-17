// Shared RDNA 3/3.5 picked trellis decode and prefill helpers.

#include <tessera/1/core>
#include <tessera/1/trellis>
#include "dot.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Decode LDS: ping-pong weights and inputs, or output rows.
template <u32 R, u32 W = 2048u>
union alignas(16) rocm_ptr_smem {
    struct {
        u32 wtiles[2][W];
        _Float16 xs[2][R][128];
    } k;
    float out[R][128];
};

// Tight upper bound on grouped work tiles.
TESSERA_FN u32 rocm_max_tiles(u32 rows, u32 count, u32 bm) {
    u32 cap = (rows / bm) + count + 1u;
    return (rows < cap) ? rows : cap;
}

// Grouped prefill LDS: ping-pong weights, scratch, or output block.
template <u32 NT, u32 W = 2048u, bool A8 = false>
union alignas(16) rocm_pf_smem {
    struct {
        u32 wtiles[A8 ? 1u : 2u][W];
        u32 w_lds[8][A8 ? 512u : 128u];
    } k;
    float out[(NT > 1u ? 32u : 16u)][128];
};

struct rocm_walk {
    const u8* gb;
    u64 sG;
    u32 blk_per;
    bool aligned;
};

template <u32 K2>
TESSERA_FN rocm_walk rocm_walk_init(const u8* w, const u8* mat, u32 n, u32 k, u32 ob) {
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    const u8* gb = mat + local * (16u * K2);
    u64 sG = (in_side ? u64(n >> 1u) : 64ull) * u64(16u * K2);
    return {gb, sG, k >> 7u, (reinterpret_cast<u64>(gb) & 15ull) == 0ull};
}

// Matrix `e` base pointer and half-bit width.
TESSERA_FN const u8* rocm_picked_mat(const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek2) {
    if (k2 == 0u) {
        const u8* meta = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek2 = 2u * (*reinterpret_cast<const u32*>(meta + 8u));
        return w + *reinterpret_cast<const u64*>(meta);
    }
    ek2 = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

// Word map for half-bit width `K2`.
template <u32 K2>
TESSERA_FN trellis::word_map rocm_map_k2(u32 lane) {
    if constexpr (K2 % 2u == 0u) return trellis::map_word<K2 / 2u>(lane);
    else return trellis::map_word_pair<K2>(lane);
}

// Rotates four input lanes if turned and stages f16.
template <bool TURNED>
TESSERA_FN void rocm_stage_x(float v[4], const float sc[4], const float sg[4], bool has_sg,
                             _Float16* dst) {
    if (has_sg) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    if constexpr (TURNED) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    dst[0] = static_cast<_Float16>(v[0]);
    dst[1] = static_cast<_Float16>(v[1]);
    dst[4] = static_cast<_Float16>(v[2]);
    dst[5] = static_cast<_Float16>(v[3]);
}

// Decodes one K-block for the first `NR` of `R` rows.
template <u32 K2, u32 BOOK, u32 R, u32 NR>
TESSERA_FN void rocm_ptr_u_loop(const u32* wtile, const _Float16 (&xs)[R][128],
                                const trellis::word_map& wm, u32 j, u32 lane, u32 p, u32 nr,
                                float (&acc0)[R], float (&acc1)[R]) {
    constexpr u32 TW = 4u * K2;
#pragma clang loop unroll(disable)
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        const u32* tw = &wtile[(u * 8u + j) * TW];
        if constexpr (K2 % 2u != 0u) {
            trellis::decode_tile_k2<K2, BOOK>(tw, wm, fa);
        } else {
#if defined(__GFX12__)
            trellis::decode_words<K2 / 2u, BOOK>(tw[wm.i0], tw[wm.i1], wm, fa);
#else
            u32 raw = (K2 == 8u || lane < TW) ? tw[lane] : 0u;
            trellis::decode_word<K2 / 2u, BOOK>(raw, wm, fa);
#endif
        }
        u32 xoff = u * 16u + (p << 2u);
#pragma unroll
        for (u32 ri = 0u; ri < NR; ri++) {
            if (NR == 1u || ri < nr) {
                const auto* xp = reinterpret_cast<const trellis::f16x2*>(&xs[ri][xoff]);
                dot_frag_f16(fa, xp, acc0[ri], acc1[ri]);
            }
        }
    }
}

// Row of decode slot `i`: block row or grouped row.
template <u32 R>
TESSERA_FN u32 rocm_ptr_row(const u32* row_ids, u32 i) {
    return (R == 1u) ? u32(blockIdx.y) : row_ids[i];
}

// Sums up to R decode rows over K split `split`.
template <u32 K2, u32 BOOK, bool TURNED, u32 R, u32 W = 2048u>
TESSERA_FN void rocm_ptr_acc(rocm_ptr_smem<R, W>& sm, const u32* row_ids, const float* x,
                             const u8* w, const u8* mat, const float* sur, u32 n, u32 k,
                             u32 repeat, u32 ob, u32 nr, u32 ks, u32 split, float (&acc0)[R],
                             float (&acc1)[R], const float* signs = nullptr) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K2>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = rocm_map_k2<K2>(lane);
    const float* xr = (j < nr) ? (x + u64(rocm_ptr_row<R>(row_ids, j) / repeat) * k) : nullptr;
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    bool has_sg = (signs != nullptr);
    u32 nw[trellis::blk_regs<K2>];
    float xv[4], sc[4], sg[4];
    if (b0 < b1) {
        trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
        if (j < nr) {
            u32 col = (b0 << 7u) + (lane << 2u);
            trellis::load4(xr + col, xv);
            if (has_sg) trellis::load4(signs + col, sg);
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            rocm_stage_x<TURNED>(xv, sc, sg, has_sg, &sm.k.xs[0][j][put]);
        }
        prim::lds_barrier();
    }
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        acc0[ri] = 0.0f;
        acc1[ri] = 0.0f;
    }
    for (u32 ib = b0; ib < b1; ib++) {
        u32 cur = (ib - b0) & 1u, nxt = cur ^ 1u;
        if (ib + 1u < b1) {
            wk.gb += wk.sG;
            trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw);
            if (j < nr) {
                u32 col = ((ib + 1u) << 7u) + (lane << 2u);
                trellis::load4(xr + col, xv);
                if (has_sg) trellis::load4(signs + col, sg);
                if constexpr (TURNED) trellis::load4(sur + col, sc);
            }
        }
        const u32* wt = sm.k.wtiles[cur];
        if constexpr (R == 1u) {
            rocm_ptr_u_loop<K2, BOOK, R, 1u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
        } else {
            if (nr == 1u) {
                rocm_ptr_u_loop<K2, BOOK, R, 1u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
            } else if (nr <= R / 2u) {
                rocm_ptr_u_loop<K2, BOOK, R, R / 2u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0,
                                                     acc1);
            } else {
                rocm_ptr_u_loop<K2, BOOK, R, R>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
            }
        }
        if (ib + 1u < b1) {
            trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[nxt]);
            if (j < nr) rocm_stage_x<TURNED>(xv, sc, sg, has_sg, &sm.k.xs[nxt][j][put]);
            prim::lds_barrier();
        }
    }
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        if (ri < nr) {
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 1u);
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 2u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 1u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 2u);
            if constexpr (trellis::book_scale<BOOK>() != 1.0f) {
                constexpr float bs = trellis::book_scale<BOOK>();
                acc0[ri] *= bs;
                acc1[ri] *= bs;
            }
        }
    }
}

// Writes split `split` partial sums of up to R rows.
template <u32 R>
TESSERA_FN void rocm_ptr_part(float* out, const u32* row_ids, u32 rows, u32 n, u32 ob, u32 split,
                              u32 nr, const float (&acc0)[R], const float (&acc1)[R]) {
    u32 lane = threadIdx.x & 31u, lcol = ((threadIdx.x >> 5u) << 4u) + (lane >> 2u);
    if ((lane & 3u) != 0u) return;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        if (ri < nr) {
            float* dst = out + (u64(split) * rows + rocm_ptr_row<R>(row_ids, ri)) * n + (ob << 7u);
            dst[lcol] = acc0[ri];
            dst[lcol + 8u] = acc1[ri];
        }
    }
}

// Stages the sums of up to R rows in `sm.out`.
template <u32 R, u32 W = 2048u>
TESSERA_FN void rocm_ptr_stage(rocm_ptr_smem<R, W>& sm, u32 nr, const float (&acc0)[R],
                               const float (&acc1)[R]) {
    u32 lane = threadIdx.x & 31u, lcol = ((threadIdx.x >> 5u) << 4u) + (lane >> 2u);
    prim::lds_barrier();
    if ((lane & 3u) == 0u) {
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            if (ri < nr) {
                sm.out[ri][lcol] = acc0[ri];
                sm.out[ri][lcol + 8u] = acc1[ri];
            }
        }
    }
    prim::lds_barrier();
}

#if !defined(__GFX12__)
// Loads one XOR-swizzled 16x16 f16 WMMA fragment from LDS.
TESSERA_FN trellis::wmma_frag rocm_load_swizzled(const u32* base, u32 r, u32 rsw) {
    uint4 lo = *reinterpret_cast<const uint4*>(base + r * 8u + rsw);
    uint4 hi = *reinterpret_cast<const uint4*>(base + r * 8u + (rsw ^ 4u));
    u32 out[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(trellis::wmma_frag, out);
}

// Encodes one E4M3-rounded f16 bit pattern to an E4M3 byte.
TESSERA_FN u32 rocm_f16_to_e4m3(u32 h) {
    u32 s = (h >> 8u) & 0x80u, mag = h & 0x7FFFu;
    if (__builtin_expect(mag >= 0x2400u, 1)) return s | (((mag >> 7u) - 0x40u) & 0x7Fu);
    float f = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<u16>(mag)));
    return s | (static_cast<u32>(f * 512.0f + 0.5f) & 7u);
}
#endif

// Packs two E4M3-rounded f16 values into two E4M3 bytes.
template <u32 BOOK = trellis::BOOK_PMCGX>
TESSERA_FN u16 rocm_pack_e4m3x2(u32 h2) {
#if defined(__GFX12__)
    constexpr float bs = trellis::book_scale<BOOK>();
    return prim::to_e4m3x2(prim::from_fp16(static_cast<u16>(h2)) * bs,
                           prim::from_fp16(static_cast<u16>(h2 >> 16u)) * bs);
#else
    return static_cast<u16>(rocm_f16_to_e4m3(h2 & 0xFFFFu) | (rocm_f16_to_e4m3(h2 >> 16u) << 8u));
#endif
}

#if defined(__GFX12__)
// Packs two codebook f16 values to E4M3x2 without clamp.
template <u32 BOOK = trellis::BOOK_PMCGX>
TESSERA_FN u16 rocm_pack_e4m3x2_fast(u32 h2) {
    constexpr float bs = trellis::book_scale<BOOK>();
    return static_cast<u16>(__builtin_amdgcn_cvt_pk_fp8_f32(
        prim::from_fp16(static_cast<u16>(h2)) * bs,
        prim::from_fp16(static_cast<u16>(h2 >> 16u)) * bs, 0u, false));
}

// Stores decoded 16x16 E4M3 tile into XOR-swizzled LDS slot.
template <u32 BOOK>
TESSERA_FN void rocm_store_fp8_frag(const u32 fa[4], u32 lane, u32* w_lds) {
    u32 g = lane >> 2u, p = lane & 3u;
    u16* w16 = reinterpret_cast<u16*>(w_lds);
    w16[g * 8u + p] = rocm_pack_e4m3x2_fast<BOOK>(fa[0]);
    w16[(g + 8u) * 8u + p + 4u] = rocm_pack_e4m3x2_fast<BOOK>(fa[1]);
    w16[g * 8u + p + 4u] = rocm_pack_e4m3x2_fast<BOOK>(fa[2]);
    w16[(g + 8u) * 8u + p] = rocm_pack_e4m3x2_fast<BOOK>(fa[3]);
}

// Decodes 16x16 E4M3 tile into XOR-swizzled LDS slot.
template <u32 K2, u32 BOOK>
TESSERA_FN void rocm_decode_wmma_fp8_store(u32 a, u32 b, const trellis::word_map& wm, u32 lane,
                                           u32* w_lds) {
    u32 fa[4];
    trellis::decode_words<K2 / 2u, BOOK, false>(a, b, wm, fa);
    rocm_store_fp8_frag<BOOK>(fa, lane, w_lds);
}

TESSERA_FN prim::wmma_fp8 rocm_decode_wmma_fp8_load(u32 lane, const u32* w_lds) {
    u32 r = lane & 15u;
    u32 off = r * 16u + (prim::wmma_koff(lane) ^ ((r >> 3u) << 3u));
    return *reinterpret_cast<const prim::wmma_fp8*>(reinterpret_cast<const u8*>(w_lds) + off);
}
#else
// Decodes one 16x16 tile into an RDNA WMMA fragment.
template <u32 K2, u32 BOOK>
TESSERA_FN trellis::wmma_frag rocm_decode_wmma(const u32* tw, const trellis::word_map& wm, u32 lane,
                                               u32* w_lds) {
    u32 fa[4], g = lane >> 2u, p = lane & 3u, sw = g & 4u, r = lane & 15u;
    if constexpr (K2 % 2u != 0u) {
        trellis::decode_tile_k2<K2, BOOK>(tw, wm, fa);
    } else {
        constexpr u32 TW = 4u * K2;
        u32 raw = (K2 == 8u || lane < TW) ? tw[lane] : 0u;
        trellis::decode_word<K2 / 2u, BOOK>(raw, wm, fa);
    }
    w_lds[g * 8u + (p ^ sw)] = fa[0]; w_lds[(g + 8u) * 8u + (p ^ sw)] = fa[1];
    w_lds[g * 8u + ((p + 4u) ^ sw)] = fa[2]; w_lds[(g + 8u) * 8u + ((p + 4u) ^ sw)] = fa[3];
    asm volatile("" ::: "memory");
    return rocm_load_swizzled(w_lds, r, r & 4u);
}

// Quantizes four floats into four signed int8 bytes.
TESSERA_FN u32 rocm_pack_i8x4(const float v[4], float inv) {
    auto qi = [&](float x) -> u32 {
        return static_cast<u32>(__float2int_rn(fminf(fmaxf(x * inv, -127.0f), 127.0f)));
    };
    u32 lo = __builtin_amdgcn_perm(qi(v[1]), qi(v[0]), 0x00000400u);
    u32 hi = __builtin_amdgcn_perm(qi(v[3]), qi(v[2]), 0x00000400u);
    return __builtin_amdgcn_perm(hi, lo, 0x05040100u);
}

// Decodes one pmul1x-f16 state to two signed int8 weights.
TESSERA_FN u16 rocm_pmul1x_i8x2(u32 w) {
    u32 x1 = trellis::mul_u24_const<trellis::PMUL1X_1>(w);
    u32 x2 = trellis::mul_u24_const<trellis::PMUL1X_2>(w);
    int q0 = static_cast<int>(
        __builtin_amdgcn_sad_u8(__builtin_amdgcn_perm(x2, x1, 0x07060100u), 0u, 0xFFFFFE03u));
    int q1 = static_cast<int>(
        __builtin_amdgcn_sad_u8(__builtin_amdgcn_perm(x2, x1, 0x05040302u), 0u, 0xFFFFFE03u));
    q0 = (q0 - (q0 >> 31)) >> 2;
    q1 = (q1 - (q1 >> 31)) >> 2;
    return static_cast<u16>(__builtin_amdgcn_perm(static_cast<u32>(q1), static_cast<u32>(q0), 0x00000400u));
}

// Decodes one pmul1x-f16 tile into LDS as signed int8.
template <u32 K2>
TESSERA_FN void rocm_decode_wmma_i8_store(const u32* tw, const trellis::word_map& wm, u32 i2,
                                          u32 lane, u32* w_lds) {
    u32 a = tw[wm.i0], b = tw[wm.i1], e0, e1, e2, e3;
    if constexpr (K2 == 8u) {
        e0 = __builtin_amdgcn_alignbit(a, b, 24u) & 0xFFFFFu;
        e1 = __builtin_amdgcn_alignbit(a, b, 16u) & 0xFFFFFu;
        e2 = __builtin_amdgcn_ubfe(b, 8u, 20u);
        e3 = b & 0xFFFFFu;
    } else {
        u32 c = (K2 == 9u) ? tw[i2] : 0u;
        u32 hi = trellis::shf_l(b, a, wm.sh);
        u32 lo = (K2 == 9u) ? trellis::shf_l(c, b, wm.sh) : (b << wm.sh);
        e0 = trellis::word_at<12u>(hi, lo, 0u);
        e1 = trellis::word_at<12u>(hi, lo, K2);
        e2 = trellis::word_at<12u>(hi, lo, 2u * K2);
        e3 = trellis::word_at<12u>(hi, lo, 3u * K2);
    }
    u32 g = lane >> 2u, p = lane & 3u;
    u16* w16 = reinterpret_cast<u16*>(w_lds);
    w16[g * 8u + p] = rocm_pmul1x_i8x2(e0);
    w16[g * 8u + p + 4u] = rocm_pmul1x_i8x2(e1);
    w16[(g + 8u) * 8u + p] = rocm_pmul1x_i8x2(e2);
    w16[(g + 8u) * 8u + p + 4u] = rocm_pmul1x_i8x2(e3);
}
#endif

// Scales one accumulator tile into `acc`.
template <typename V>
TESSERA_FN void rocm_scale_acc8_vals(trellis::v8f& acc, V tmp, float4 s0, float4 s1) {
    acc[0] = fmaf(static_cast<float>(tmp[0]), s0.x, acc[0]);
    acc[1] = fmaf(static_cast<float>(tmp[1]), s0.y, acc[1]);
    acc[2] = fmaf(static_cast<float>(tmp[2]), s0.z, acc[2]);
    acc[3] = fmaf(static_cast<float>(tmp[3]), s0.w, acc[3]);
    acc[4] = fmaf(static_cast<float>(tmp[4]), s1.x, acc[4]);
    acc[5] = fmaf(static_cast<float>(tmp[5]), s1.y, acc[5]);
    acc[6] = fmaf(static_cast<float>(tmp[6]), s1.z, acc[6]);
    acc[7] = fmaf(static_cast<float>(tmp[7]), s1.w, acc[7]);
}

#if defined(__GFX12__)
TESSERA_FN void rocm_scale_acc8(trellis::v8f& acc, trellis::v8f tmp, const float* sp) {
    rocm_scale_acc8_vals(acc, tmp, *reinterpret_cast<const float4*>(sp),
                         *reinterpret_cast<const float4*>(sp + 4u));
}
#endif

#if defined(__GFX12__)
// Accumulates 8-bit WMMA tiles over subtiles and rescales.
template <u32 NT, u64 SUB_BYTES, typename Frag, typename Acc, typename Mma>
TESSERA_FN void rocm_pf_tiles8(const u8* pre_p, const Frag (&wf)[8], bool full_m, u32 rem_t,
                               u32 x_off, u32 sc_off, trellis::v8f (&acc)[NT], Mma mma) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if (!full_m && ti >= rem_t) continue;
        const u8* tp = pre_p + u64(ti) * SUB_BYTES;
        const float* sp = reinterpret_cast<const float*>(tp + sc_off);
        float4 s0 = *reinterpret_cast<const float4*>(sp);
        float4 s1 = *reinterpret_cast<const float4*>(sp + 4u);
        Acc tmp = {0, 0, 0, 0, 0, 0, 0, 0};
        Frag xa = *reinterpret_cast<const Frag*>(tp + x_off);
        Frag xb = *reinterpret_cast<const Frag*>(tp + 256u + x_off);
        tmp = mma(tmp, xa, wf[0]);
        xa = *reinterpret_cast<const Frag*>(tp + 512u + x_off);
        tmp = mma(tmp, xb, wf[1]);
        xb = *reinterpret_cast<const Frag*>(tp + 768u + x_off);
        tmp = mma(tmp, xa, wf[2]);
        xa = *reinterpret_cast<const Frag*>(tp + 1024u + x_off);
        tmp = mma(tmp, xb, wf[3]);
        xb = *reinterpret_cast<const Frag*>(tp + 1280u + x_off);
        tmp = mma(tmp, xa, wf[4]);
        xa = *reinterpret_cast<const Frag*>(tp + 1536u + x_off);
        tmp = mma(tmp, xb, wf[5]);
        xb = *reinterpret_cast<const Frag*>(tp + 1792u + x_off);
        tmp = mma(tmp, xa, wf[6]);
        tmp = mma(tmp, xb, wf[7]);
        rocm_scale_acc8_vals(acc[ti], tmp, s0, s1);
    }
}
#endif

#if defined(__GFX11__)
// Accumulates paired int8 WMMA subtiles from LDS weights.
template <u32 NT, u64 SUB_BYTES>
TESSERA_FN void rocm_pf_tiles8_i8(const u8* pre_b, const u32* w_buf, bool full_m, u32 rem_t,
                                  u32 x_off, u32 sc_off, trellis::v8f (&acc)[NT]) {
    const u8* wb = reinterpret_cast<const u8*>(w_buf) + x_off;
    constexpr u32 STEP = (NT > 1u) ? 2u : 1u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti += STEP) {
        if (!full_m && ti >= rem_t) continue;
        bool has1 = (STEP == 2u) && (full_m || (ti + 1u < rem_t));
        const u8* tp0 = pre_b + u64(ti) * SUB_BYTES;
        const u8* tp1 = has1 ? (tp0 + SUB_BYTES) : tp0;
        const u8* xp0 = tp0 + x_off;
        const u8* xp1 = tp1 + x_off;
        prim::wmma_i32 tmp0 = {0, 0, 0, 0, 0, 0, 0, 0};
        prim::wmma_i32 tmp1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma clang loop unroll_count(2)
        for (u32 u = 0u; u < 8u; u++) {
            prim::wmma_i8 w = *reinterpret_cast<const prim::wmma_i8*>(wb + u * 256u);
            prim::wmma_i8 x0 = *reinterpret_cast<const prim::wmma_i8*>(xp0 + u * 256u);
            if constexpr (STEP == 2u) {
                prim::wmma_i8 x1 = *reinterpret_cast<const prim::wmma_i8*>(xp1 + u * 256u);
                tmp0 = prim::mma_iu8(tmp0, x0, w);
                tmp1 = prim::mma_iu8(tmp1, x1, w);
            } else {
                tmp0 = prim::mma_iu8(tmp0, x0, w);
            }
        }
        const float* sp0 = reinterpret_cast<const float*>(tp0 + sc_off);
        rocm_scale_acc8_vals(acc[ti], tmp0, *reinterpret_cast<const float4*>(sp0),
                             *reinterpret_cast<const float4*>(sp0 + 4u));
        if constexpr (STEP == 2u) {
            if (has1) {
                const float* sp1 = reinterpret_cast<const float*>(tp1 + sc_off);
                rocm_scale_acc8_vals(acc[ti + 1u], tmp1, *reinterpret_cast<const float4*>(sp1),
                                     *reinterpret_cast<const float4*>(sp1 + 4u));
            }
        } else {
            (void)has1; (void)tp1; (void)xp1; (void)tmp1;
        }
    }
}
#endif

// Sums grouped-expert WMMA tiles over packed subtiles.
template <u32 K2, u32 BOOK, u32 NT, u32 W = 2048u, bool A8 = false>
TESSERA_FN void rocm_pf_acc(rocm_pf_smem<NT, W, A8>& sm, const u16* pre, const u8* w, const u8* mat,
                            u32 n, u32 k, u32 ob, u32 st, u32 total_sub, u32 nr,
                            trellis::v8f (&acc)[NT]) {
    constexpr u32 TW = 4u * K2, PRE_T = (NT > 4u) ? 4u : NT;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, rem_t = (nr + 15u) >> 4u;
    bool full_m = rem_t >= NT;
    rocm_walk wk = rocm_walk_init<K2>(w, mat, n, k, ob);
    u32 nw[trellis::blk_regs<K2>], *w_buf = sm.k.w_lds[j];
    if (wk.blk_per > 0u) {
        trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
        prim::lds_barrier();
    }
    trellis::word_map wm = A8 ? trellis::map_word_pair<K2>(lane) : rocm_map_k2<K2>(lane);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti] = (trellis::v8f){0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
    constexpr u64 SUB_ELEMS = 4096u;
    const u8* pre_p = reinterpret_cast<const u8*>(pre) + u64(st) * SUB_ELEMS;
    u32 x_off = (lane & 15u) * 16u + prim::wmma_koff(lane), sc_off = 2048u + (lane >> 4u) * 32u;
#else
    constexpr u64 SUB_ELEMS = A8 ? 2112u : 2048u;
    const u8* pre_b = reinterpret_cast<const u8*>(pre) + u64(st) * SUB_ELEMS;
    const _Float16* pre_p = reinterpret_cast<const _Float16*>(pre) + u64(st) * SUB_ELEMS + (lane & 15u) * 16u + prim::wmma_koff(lane);
    u32 x_off = (lane & 15u) * 16u, sc_off = 2048u + (lane >> 4u) * 32u;
#endif
    u64 ib_stride = u64(total_sub) * SUB_ELEMS;
    for (u32 ib = 0u; ib < wk.blk_per; ib++) {
        u32 cur = A8 ? 0u : (ib & 1u);
        if (ib + 1u < wk.blk_per) { wk.gb += wk.sG; trellis::blk_load_k2<K2>(wk.gb, tid, wk.aligned, nw); }
#if defined(__GFX12__)
        prim::wmma_fp8 wf[8];
#pragma unroll
        for (u32 u = 0u; u < 8u; u += 2u) {
            const u32* tw0 = &sm.k.wtiles[cur][(u * 8u + j) * TW];
            const u32* tw1 = &sm.k.wtiles[cur][((u + 1u) * 8u + j) * TW];
            if constexpr (K2 % 2u != 0u) {
                u32 fa0[4], fa1[4];
                trellis::decode_tile_k2<K2, BOOK>(tw0, wm, fa0);
                trellis::decode_tile_k2<K2, BOOK>(tw1, wm, fa1);
                rocm_store_fp8_frag<BOOK>(fa0, lane, w_buf);
                rocm_store_fp8_frag<BOOK>(fa1, lane, w_buf + 64u);
            } else {
                rocm_decode_wmma_fp8_store<K2, BOOK>(tw0[wm.i0], tw0[wm.i1], wm, lane, w_buf);
                rocm_decode_wmma_fp8_store<K2, BOOK>(tw1[wm.i0], tw1[wm.i1], wm, lane, w_buf + 64u);
            }
            asm volatile("" ::: "memory");
            wf[u] = rocm_decode_wmma_fp8_load(lane, w_buf);
            wf[u + 1u] = rocm_decode_wmma_fp8_load(lane, w_buf + 64u);
        }
        rocm_pf_tiles8<NT, SUB_ELEMS, prim::wmma_fp8, trellis::v8f>(
            pre_p, wf, full_m, rem_t, x_off, sc_off, acc,
            [](trellis::v8f a, prim::wmma_fp8 x, prim::wmma_fp8 b) { return prim::mma_fp8(a, x, b); });
        pre_p += ib_stride;
#else
        if constexpr (A8) {
#if defined(__GFX11__)
            u32 i2 = (wm.i1 + 1u < TW) ? (wm.i1 + 1u) : 0u;
#pragma unroll
            for (u32 u = 0u; u < 8u; u++) {
                rocm_decode_wmma_i8_store<K2>(&sm.k.wtiles[0][(u * 8u + j) * TW], wm, i2, lane,
                                              w_buf + u * 64u);
            }
            asm volatile("" ::: "memory");
            rocm_pf_tiles8_i8<NT, SUB_ELEMS>(pre_b, w_buf, full_m, rem_t, x_off, sc_off, acc);
            pre_b += ib_stride;
#endif
        } else {
            using pf_frag = trellis::wmma_frag;
#pragma clang loop unroll(disable)
            for (u32 u = 0u; u < 8u; u++) {
                const _Float16* xp = pre_p + u * 256u;
                pf_frag xh[PRE_T], nxh[PRE_T];
#pragma unroll
                for (u32 s = 0u; s < PRE_T; s++) {
                    if (full_m || s < rem_t) xh[s] = *reinterpret_cast<const pf_frag*>(xp + u64(s) * SUB_ELEMS);
                }
                const u32* tw = &sm.k.wtiles[cur][(u * 8u + j) * TW];
                pf_frag wf = rocm_decode_wmma<K2, BOOK>(tw, wm, lane, w_buf);
                constexpr u32 NG = (NT + PRE_T - 1u) / PRE_T;
#pragma unroll
                for (u32 h = 0u; h < NG; h++) {
                    if constexpr (NG > 1u) {
                        if (h + 1u < NG) {
#pragma unroll
                            for (u32 s = 0u; s < PRE_T; s++) {
                                u32 ti = (h + 1u) * PRE_T + s;
                                if (full_m || ti < rem_t) {
                                    nxh[s] = *reinterpret_cast<const pf_frag*>(xp + u64(ti) * SUB_ELEMS);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (u32 s = 0u; s < PRE_T; s++) {
                        u32 ti = h * PRE_T + s;
                        if (full_m || ti < rem_t) acc[ti] = trellis::wmma_f16(acc[ti], xh[s], wf);
                        if constexpr (NG > 1u) {
                            if (h + 1u < NG) xh[s] = nxh[s];
                        }
                    }
                }
            }
            pre_p += ib_stride;
        }
#endif
        if (ib + 1u < wk.blk_per) {
            if constexpr (A8) prim::lds_barrier();
            trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[A8 ? 0u : (cur ^ 1u)]);
            prim::lds_barrier();
        }
    }
#if !defined(__GFX12__)
    if constexpr (!A8 && trellis::book_scale<BOOK>() != 1.0f) {
        constexpr float bs = trellis::book_scale<BOOK>();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) acc[ti] *= bs;
    }
#endif
}

// Stages the WMMA tiles of output pass `q` in `sm.out`.
template <u32 NT, u32 W = 2048u, bool A8 = false>
TESSERA_FN void rocm_pf_stage(rocm_pf_smem<NT, W, A8>& sm, const trellis::v8f (&acc)[NT], u32 q) {
    constexpr u32 PT = (NT > 1u) ? 2u : 1u;
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    prim::lds_barrier();
#pragma unroll
    for (u32 ti = 0u; ti < PT; ti++) {
        const trellis::v8f a = acc[q * PT + ti];
#pragma unroll
        for (u32 el = 0u; el < 8u; el++) {
            sm.out[ti * 16u + prim::wmma_row(lane >> 4u, el)][j * 16u + (lane & 15u)] = a[el];
        }
    }
    prim::lds_barrier();
}

// Calls FN for whole-bit trellis half-width EK.
#define ROCM_BY_WIDTH(EK, FN, BOOK, TURNED, ...)            \
    if (EK == 4u) FN<4u, BOOK, TURNED>(__VA_ARGS__);        \
    else if (EK == 6u) FN<6u, BOOK, TURNED>(__VA_ARGS__);   \
    else FN<8u, BOOK, TURNED>(__VA_ARGS__);

// Resolves expert matrix and zeros off-rank output rows.
TESSERA_FN bool rocm_pick_start(const u8* w, const u32* ids, float* out, u32 rows, u32 n, u32 k,
                                u32 count, u32 first, u32 bits, u32 ks, u32& ob, u32& split, u32& r,
                                u32& e, u32& ek, const u8*& mat) {
    u32 bx = blockIdx.x;
    ob = (ks > 1u) ? (bx / ks) : bx;
    split = (ks > 1u) ? (bx - ob * ks) : 0u;
    r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    u32 tid = threadIdx.x, raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (ks == 1u && tid < 128u) out[u64(r) * n + (ob << 7u) + tid] = 0.0f;
        return false;
    }
    e = raw - first;
    if (bits != 0u && tid == 0u && ob == 0u && split == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    return true;
}

// Loads grouped work tile header and zeros off-rank rows.
template <u32 BM>
TESSERA_FN bool rocm_pf_tile_init(const u32* meta, float* out, u32 rows, u32 n, u32 count, u32 ks,
                                  u32* row_ids, u32& ob, u32& split, u32& e, u32& nr, u32& st) {
    u32 bx = blockIdx.x;
    ob = (ks > 1u) ? (bx / ks) : bx;
    split = (ks > 1u) ? (bx - ob * ks) : 0u;
    u32 t = blockIdx.y;
    if (ob >= (n >> 7u) || t >= meta[0]) return false;
    u32 tid = threadIdx.x, b = meta[2u + 4u * t], start = meta[3u + 4u * t];
    nr = meta[4u + 4u * t];
    st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * rocm_max_tiles(rows, count, BM);
    if (b == count) {
        if (ks == 1u) {
            for (u32 i = 0u; i < nr; i++) {
                if (tid < 128u) out[u64(order[start + i]) * n + (ob << 7u) + tid] = 0.0f;
            }
        }
        return false;
    }
    if (tid < nr) row_ids[tid] = order[start + tid];
    prim::lds_barrier();
    e = b;
    return true;
}

// Loads one grouped work tile and resolves its trellis matrix.
template <u32 BM>
TESSERA_FN bool rocm_pf_start(const u8* w, const u32* meta, float* out, u32 rows, u32 n, u32 k,
                              u32 count, u32 bits, u32 ks, u32* row_ids, u32& ob, u32& split,
                              u32& e, u32& ek, u32& nr, u32& st, const u8*& mat) {
    if (!rocm_pf_tile_init<BM>(meta, out, rows, n, count, ks, row_ids, ob, split, e, nr, st)) {
        return false;
    }
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && split == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    return true;
}

}  // namespace

#endif
