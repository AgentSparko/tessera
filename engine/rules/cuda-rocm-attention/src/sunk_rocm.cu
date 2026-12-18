// RDNA 3/3.5/4 WMMA ragged prefill attention with sinks and bias.

#include <tessera/1/core>
#include "rocm_flash.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

using f32x8 = flash_f32x8;
using wmma_frag = flash_frag;
using u32x8 = flash_u32x8;

template <u32 D, u32 BK>
struct SunkRelStage {
    union {
        _Float16 s_k[BK][D];
        float rb[SUNK_WARPS][16u][16u + BK];
    } lo;
    _Float16 kr[SUNK_BQ + BK][FLASH_RD];
};

struct SunkNoRel {};

template <bool HAS_REL, u32 D, u32 BK>
struct SunkRelPick {
    using type = SunkRelStage<D, BK>;
};

template <u32 D, u32 BK>
struct SunkRelPick<false, D, BK> {
    using type = SunkNoRel;
};

template <u32 D>
constexpr u32 sunk_bk() {
#if defined(ROCM_SUNK_BK_256)
    return (D >= 256u) ? u32(ROCM_SUNK_BK_256) : 32u;
#else
    return flash_bk<D>();
#endif
}

// Swizzled Q stays in LDS, K and V separate.
template <u32 D, bool HAS_REL>
struct SunkSmem {
    static constexpr u32 BK = sunk_bk<D>();
    _Float16 s_q[SUNK_BQ][D];
    union {
        struct {
            _Float16 s_k[BK][D];
            _Float16 s_vt[D][BK];
        } kv;
        typename SunkRelPick<HAS_REL, D, BK>::type rel;
        struct {
            u32 slot_s[SUNK_BQ];
            u32 pos_s[SUNK_BQ];
            u32 from_s[SUNK_BQ];
            u32 to_s[SUNK_BQ];
        } meta;
    } stage;
};

// Stages K, V^T, or both into swizzled LDS tiles.
template <u32 D, u32 BK, u32 KV_FMT, bool DO_K, bool DO_V>
TESSERA_FN void sunk_stage(
    _Float16 (&s_k)[BK][D], _Float16 (&s_vt)[D][BK], const u8* k_buf, const u8* v_buf,
    const u8* k_host, const u8* v_host, const FlashKept& kept, u32 slot, u32 hkv, u32 kv_heads,
    u32 k0, u32 kv_end, u32 tid) {
    u32 kt = (k0 < kv_end) ? ((kv_end - k0 < BK) ? (kv_end - k0) : BK) : 0u;
    if constexpr (D == 256u && (KV_FMT == 0u || KV_FMT == 1u || KV_FMT == 2u)) {
        // Four warps stage four D=256 rows per step.
        u32 stid = tid;
        asm volatile("" : "+v"(stid));
        u32 warp = stid >> 5u;
        u32 lane = stid & 31u;
        u32 kc = lane << 3u;
#if defined(__GFX12__)
        #pragma unroll 2
#else
        #pragma nounroll
#endif
        for (u32 r0 = 0u; r0 < BK; r0 += 4u) {
            u32 kr = r0 + warp;
            uint4 kp = make_uint4(0u, 0u, 0u, 0u);
            uint4 vp = make_uint4(0u, 0u, 0u, 0u);
            if (kr < kt) {
                bool is_host = false;
                u64 off = (kept.row(slot, k0 + kr, is_host) * kv_heads + hkv) * 256ull + kc;
                if constexpr (DO_K) kp = flash_load8_f16<KV_FMT>(is_host ? k_host : k_buf, off);
                if constexpr (DO_V) vp = flash_load8_f16<KV_FMT>(is_host ? v_host : v_buf, off);
            }
            if constexpr (DO_K) {
                *reinterpret_cast<uint4*>(&s_k[kr][sunk_swiz_d<D>(kr, kc)]) = kp;
            }
            if constexpr (DO_V) {
                flash_store_vt<D, BK>(s_vt, kr, kc, vp.x, vp.y);
                flash_store_vt<D, BK>(s_vt, kr, kc + 4u, vp.z, vp.w);
            }
        }
        return;
    }
#if defined(__GFX12__)
    if constexpr (D == 256u && KV_FMT == 3u) {
        u32 stid = tid;
        asm volatile("" : "+v"(stid));
        u32 r_lane = stid >> 3u;
        u32 blk = stid & 7u;
        u32 kc0 = blk << 5u;
        #pragma nounroll
        for (u32 r0 = 0u; r0 < BK; r0 += 16u) {
            u32 kr = r0 + r_lane;
            bool live = kr < kt;
            bool is_host = false;
            u64 bidx = live ? ((u64(kept.row(slot, k0 + kr, is_host)) * kv_heads + hkv) * 8ull + blk) : 0ull;
            if constexpr (DO_K) {
                float sc = 0.0f;
                u32 nibs[4] = {};
                if (live) flash_load_int4_blk(is_host ? k_host : k_buf, bidx, sc, nibs);
                #pragma nounroll
                for (u32 q = 0u; q < 4u; q++) {
                    u32 c0 = kc0 + (q << 3u);
                    uint2 p0 = live ? flash_unpack4_int4_f16(u16(nibs[q]), sc) : make_uint2(0u, 0u);
                    uint2 p1 = live ? flash_unpack4_int4_f16(u16(nibs[q] >> 16u), sc) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, c0)]) = p0;
                    *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, c0 + 4u)]) = p1;
                }
            }
            if constexpr (DO_V) {
                float sc = 0.0f;
                u32 nibs[4] = {};
                if (live) flash_load_int4_blk(is_host ? v_host : v_buf, bidx, sc, nibs);
                #pragma nounroll
                for (u32 q = 0u; q < 4u; q++) {
                    u32 c0 = kc0 + (q << 3u);
                    uint2 p0 = live ? flash_unpack4_int4_f16(u16(nibs[q]), sc) : make_uint2(0u, 0u);
                    uint2 p1 = live ? flash_unpack4_int4_f16(u16(nibs[q] >> 16u), sc) : make_uint2(0u, 0u);
                    flash_store_vt<D, BK>(s_vt, kr, c0, p0.x, p0.y);
                    flash_store_vt<D, BK>(s_vt, kr, c0 + 4u, p1.x, p1.y);
                }
            }
        }
        return;
    }
#endif
    u32 stid = tid;
    asm volatile("" : "+v"(stid));
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    #pragma nounroll
    for (u32 idx = stid; idx < TOT; idx += SUNK_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        uint2 kp = make_uint2(0u, 0u);
        uint2 vp = make_uint2(0u, 0u);
        if (kr < kt) {
            bool is_host = false;
            u64 off = (kept.row(slot, k0 + kr, is_host) * kv_heads + hkv) * u64(D) + kc;
            if constexpr (DO_K) kp = flash_load4_f16<KV_FMT>(is_host ? k_host : k_buf, off);
            if constexpr (DO_V) vp = flash_load4_f16<KV_FMT>(is_host ? v_host : v_buf, off);
        }
        if constexpr (DO_K) {
            *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, kc)]) = kp;
        }
        if constexpr (DO_V) {
            flash_store_vt<D, BK>(s_vt, kr, kc, vp.x, vp.y);
        }
    }
}

// Stages Toeplitz rel_proj rows into LDS.
template <u32 BK>
TESSERA_FN void sunk_stage_kr(
    _Float16 (&kr)[SUNK_BQ + BK][FLASH_RD],
    const u8* rel_b,
    bool use_toep,
    int d_base,
    u32 rel_win,
    u32 rel_mode,
    u32 tid) {
    if (!use_toep || tid >= (SUNK_BQ + BK)) return;
    int dist = d_base + int(tid);
    u32x8 bits = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (dist >= 0 && dist < int(rel_win)) {
        u64 base = u64(dist) * FLASH_RD;
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float4 rv = (rel_mode == 1u)
                ? flash_load4<1u>(rel_b, base + i * 4u)
                : flash_load4<0u>(rel_b, base + i * 4u);
            bits[i * 2u] = flash_pack_f16(rv.x, rv.y);
            bits[i * 2u + 1u] = flash_pack_f16(rv.z, rv.w);
        }
    }
    *reinterpret_cast<u32x8*>(&kr[tid][0]) = bits;
}

// Applies Toeplitz relative bias and masks scores in place.
template <u32 BK, u32 NT_K, u32 RT>
TESSERA_FN void sunk_toep_bias(
    const _Float16 (&kr)[SUNK_BQ + BK][FLASH_RD],
    float (&rb)[16u][16u + BK],
    f32x8 sc[NT_K],
    const float* rel_a,
    const FlashRow& row,
    u32 my_row,
    u32 rows,
    u32 k0,
    bool all_in,
    u32 rel_win,
    u32 warp,
    u32 lane) {
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 koff = prim::wmma_koff(lane);
    constexpr u32 R_VECS = sizeof(wmma_frag) / 8u;
    u32 rw[R_VECS * 2u] = {};
    if (my_row < rows) {
        const float* rp = rel_a + row.list * FLASH_RD + koff;
        #pragma nounroll
        for (u32 i = 0u; i < R_VECS; i++) {
            float4 rv = *reinterpret_cast<const float4*>(rp + i * 4u);
            rw[i * 2u] = flash_pack_f16(rv.x * FLASH_LOG2E, rv.y * FLASH_LOG2E);
            rw[i * 2u + 1u] = flash_pack_f16(rv.z * FLASH_LOG2E, rv.w * FLASH_LOG2E);
        }
    }
    wmma_frag r_frag = __builtin_bit_cast(wmma_frag, rw);
    #pragma nounroll
    for (u32 rt = 0u; rt < RT; rt++) {
        wmma_frag kr_f =
            *reinterpret_cast<const wmma_frag*>(&kr[warp * 16u + rt * 16u + col16][koff]);
        f32x8 rb_one = prim::mma_f16((f32x8){0, 0, 0, 0, 0, 0, 0, 0}, kr_f, r_frag);
        #pragma nounroll
        for (u32 e = 0u; e < 8u; e++) {
            rb[col16][rt * 16u + prim::wmma_row(half, e)] = rb_one[e];
        }
    }
    flash_lds_wait();
    u32 h_row = prim::wmma_row(half, 0u);
    u32 rb_off = (BK - 1u) + col16 - h_row;
    asm volatile("" : "+v"(rb_off));
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        #pragma nounroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 e_off = nt * 16u + prim::wmma_row(0u, e);
            u32 kp = k0 + e_off + h_row;
            bool seen = row.active && (all_in || (kp >= row.from && kp < row.to));
            if (!seen) {
                sc[nt][e] = FLASH_FLOOR;
            } else if (kp <= row.pos && (row.pos - kp) < rel_win) {
                sc[nt][e] += rb[col16][rb_off - e_off];
            }
        }
    }
}

template <u32 D, u32 KV_FMT, bool HAS_REL>
TESSERA_FN void sunk_rocm_body(
    const float* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions,
    const float* sinks, const float* rel_a, const u8* rel_b, const u32* page_table, float* out,
    const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode, u32 kept_mode, u32 kept_param,
    u32 page_shift, u32 page_mask, const float* slot_bias, u32 bias_stride) {
    constexpr u32 DT = D / 16u;
    constexpr u32 BK = SunkSmem<D, HAS_REL>::BK;
    constexpr u32 NT_K = BK / 16u;
    constexpr u32 RT = (16u + BK) / 16u;

    alignas(16) __shared__ SunkSmem<D, HAS_REL> sm;
    FlashKept kept{kept_mode, kept_param, page_shift, page_mask, page_table};

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;

    // Group GQA sibling heads, longest-window blocks first.
    u32 n_qblk = (rows + SUNK_BQ - 1u) / SUNK_BQ;
    if (n_qblk == 0u) return;
    u32 gqa = heads / kv_heads;
    u32 hkv = blockIdx.x / (n_qblk * gqa);
    if (hkv >= kv_heads) return;
    u32 rem = blockIdx.x % (n_qblk * gqa);
    u32 q_blk = (n_qblk - 1u) - (rem / gqa);
    u32 hq = hkv * gqa + (rem % gqa);
    u32 q0 = q_blk * SUNK_BQ;
    u32 live_q = (q0 < rows) ? ((rows - q0 < SUNK_BQ) ? (rows - q0) : SUNK_BQ) : 0u;
    if (live_q == 0u) return;

    if (tid < SUNK_BQ) {
        sm.stage.meta.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : SUNK_NONE;
    }

    sunk_stage_q<D, SUNK_BQ>(
        sm.s_q, q, (u64(q0) * heads + hq) * u64(D), u64(heads) * u64(D), live_q,
        scale * FLASH_LOG2E, tid);
    flash_sync();

    u32 slot0 = sm.stage.meta.slot_s[0];
    bool same_slot = true;
    for (u32 j = 1u; j < live_q; j++) {
        if (sm.stage.meta.slot_s[j] != slot0) same_slot = false;
    }
    u32 max_passes = same_slot ? 1u : live_q;

    u32 q_local = warp * 16u + col16;
    u32 my_row = q0 + q_local;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;
    bool meta_dirty = false;

    for (u32 pass = 0u; pass < max_passes; pass++) {
        if (meta_dirty) {
            if (tid < SUNK_BQ) {
                sm.stage.meta.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : SUNK_NONE;
            }
            flash_sync();
            meta_dirty = false;
        }
        u32 slot = sm.stage.meta.slot_s[pass];
        if (slot != SUNK_NONE) {
            for (u32 j = 0u; j < pass; j++) {
                if (sm.stage.meta.slot_s[j] == slot) slot = SUNK_NONE;
            }
        }
        if (slot == SUNK_NONE) continue;

        if (tid < SUNK_BQ) {
            bool mine = (tid < live_q) && (sm.stage.meta.slot_s[tid] == slot);
            u32 p = mine ? positions[q0 + tid] : 0u;
            u32 rf = (p > before) ? (p - before) : 0u;
            u32 rt = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
            sm.stage.meta.pos_s[tid] = p;
            sm.stage.meta.from_s[tid] = mine ? rf : 0u;
            sm.stage.meta.to_s[tid] = mine ? rt : 0u;
        }
        flash_sync();

        u32 my_from = sm.stage.meta.from_s[q_local];
        u32 my_to = sm.stage.meta.to_s[q_local];
        u32 my_pos = sm.stage.meta.pos_s[q_local];
        bool my_active = (my_row < rows) && (sm.stage.meta.slot_s[q_local] == slot);
        FlashRow row{u64(my_row) * heads + hq, my_from, my_to, my_pos, my_active};

        // Compute warp and block KV spans plus Toeplitz contiguity.
        u32 kv_start = keys;
        u32 kv_end = 0u;
        int block_p0 = 0;
        bool have_p = false;
        bool contig = HAS_REL && (rel_mode > 0u) && (rel_win > 0u);
        #pragma nounroll
        for (u32 r = 0u; r < SUNK_BQ; r++) {
            u32 rf = sm.stage.meta.from_s[r];
            u32 rt = sm.stage.meta.to_s[r];
            if (rt > rf) {
                if (rf < kv_start) kv_start = rf;
                if (rt > kv_end) kv_end = rt;
                if constexpr (HAS_REL) {
                    int p0 = int(sm.stage.meta.pos_s[r]) - int(r);
                    if (!have_p) {
                        block_p0 = p0;
                        have_p = true;
                    } else if (p0 != block_p0) {
                        contig = false;
                    }
                }
            }
        }
        u32 w_lo = keys;
        u32 w_hi = 0u;
        u32 w_max_f = 0u;
        u32 w_min_t = 0xffffffffu;
        #pragma nounroll
        for (u32 r = 0u; r < 16u; r++) {
            u32 idx = warp * 16u + r;
            u32 rf = sm.stage.meta.from_s[idx];
            u32 rt = sm.stage.meta.to_s[idx];
            if (rt > rf) {
                if (rf < w_lo) w_lo = rf;
                if (rt > w_hi) w_hi = rt;
            }
            if (idx < live_q) {
                if (rf > w_max_f) w_max_f = rf;
                if (rt < w_min_t) w_min_t = rt;
            }
        }
        // Release stage.meta before K-loop writes stage.kv.
        flash_sync();
        meta_dirty = true;

        f32x8 o_acc[DT];
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        float m_max = FLASH_FLOOR;
        float l_sum = 0.0f;

        for (u32 k0 = kv_start; k0 < kv_end; k0 += BK) {
            int d_base = HAS_REL ? (block_p0 - int(k0 + BK - 1u)) : 0;
            bool use_toep = HAS_REL && contig && (d_base + int(SUNK_BQ + BK) > 0) &&
                            (d_base < int(rel_win));
            bool block_rel = HAS_REL && (rel_win > 0u) && (!contig || d_base < int(rel_win));
            bool warp_on = (w_lo < w_hi) && (k0 + BK > w_lo) && (k0 < w_hi);

            if constexpr (!HAS_REL) {
                sunk_stage<D, BK, KV_FMT, true, true>(
                    sm.stage.kv.s_k, sm.stage.kv.s_vt, k_buf, v_buf, k_host, v_host, kept, slot,
                    hkv, kv_heads, k0, kv_end, tid);
                flash_sync();
                if (warp_on) {
                    f32x8 sc[NT_K];
                    sunk_qk<D, NT_K, SUNK_BQ, BK>(sm.s_q, sm.stage.kv.s_k, q_local, lane, true, sc);
                    flash_add_slot_bias<NT_K>(sc, slot_bias, bias_stride, slot, hkv, kv_heads, k0, kv_end, half);
                    bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                    if (!all_in || !my_active) flash_mask<NT_K>(sc, row, k0, kv_end, half);
                    rocm_flash_pv<NT_K, DT, FlashSoft>(
                        sc, o_acc, m_max, l_sum, sel0, sel1, sm.stage.kv.s_vt, lane);
                }
            } else {
                if (!use_toep && !block_rel) {
                    sunk_stage<D, BK, KV_FMT, true, true>(
                        sm.stage.kv.s_k, sm.stage.kv.s_vt, k_buf, v_buf, k_host, v_host, kept, slot,
                        hkv, kv_heads, k0, kv_end, tid);
                    flash_sync();
                } else {
                    sunk_stage<D, BK, KV_FMT, true, false>(
                        sm.stage.rel.lo.s_k, sm.stage.kv.s_vt, k_buf, v_buf, k_host, v_host, kept,
                        slot, hkv, kv_heads, k0, kv_end, tid);
                    sunk_stage_kr<BK>(
                        sm.stage.rel.kr, rel_b, use_toep, d_base, rel_win, rel_mode, tid);
                    flash_sync();
                }
                f32x8 sc[NT_K];
                sunk_qk<D, NT_K, SUNK_BQ, BK>(sm.s_q, sm.stage.kv.s_k, q_local, lane, warp_on, sc);
                if (warp_on) flash_add_slot_bias<NT_K>(sc, slot_bias, bias_stride, slot, hkv, kv_heads, k0, kv_end, half);
                if (use_toep || block_rel) {
                    flash_sync();
                    if (warp_on) {
                        bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                        if (use_toep) {
                            sunk_toep_bias<BK, NT_K, RT>(
                                sm.stage.rel.kr, sm.stage.rel.lo.rb[warp], sc, rel_a, row, my_row,
                                rows, k0, all_in, rel_win, warp, lane);
                        } else {
                            flash_rel_bias<NT_K, 16u + BK>(
                                sm.stage.rel.lo.rb[warp], sc, rel_a, rel_b, row, k0, kv_end, all_in,
                                rel_win, rel_mode, col16, half);
                        }
                    }
                    flash_sync();
                    sunk_stage<D, BK, KV_FMT, false, true>(
                        sm.stage.kv.s_k, sm.stage.kv.s_vt, k_buf, v_buf, k_host, v_host, kept, slot,
                        hkv, kv_heads, k0, kv_end, tid);
                    flash_sync();
                } else if (warp_on) {
                    bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                    if (!all_in || !my_active) flash_mask<NT_K>(sc, row, k0, kv_end, half);
                }
                if (warp_on) {
                    rocm_flash_pv<NT_K, DT, FlashSoft>(
                        sc, o_acc, m_max, l_sum, sel0, sel1, sm.stage.kv.s_vt, lane);
                }
            }
            if (k0 + BK < kv_end) flash_sync();
        }

        if (my_active) {
            float inv = flash_sink_inv(sinks, row.list, hq, sink_mode, m_max, l_sum);
            flash_write<DT>(out + row.list * u64(D), o_acc, inv, half);
        }
        if (pass + 1u < max_passes) flash_sync();
    }
}

}  // namespace

#ifdef ROCM_SUNK_WAVES
#define ROCM_SUNK_BOUNDS(MIN_W) \
    __launch_bounds__(SUNK_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_SUNK_WAVES, 16)))
#else
#define ROCM_SUNK_BOUNDS(MIN_W) __launch_bounds__(SUNK_THREADS, MIN_W)
#endif

#define ROCM_SUNK_ENTRY(NAME, DIM, FMT, REL, MIN_BLK)                                         \
extern "C" __global__ ROCM_SUNK_BOUNDS(MIN_BLK) void NAME(                                    \
    const float* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions, \
    const float* sinks, const float* rel_a, const u8* rel_b, const u32* page_table,           \
    float* out, const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys,          \
    u32 heads, u32 kv_heads, u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode, \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,                             \
    const float* slot_bias, u32 bias_stride) {                                                \
    sunk_rocm_body<DIM, FMT, REL>(                                                            \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out, k_host,      \
        v_host, scale, rows, keys, heads, kv_heads, before, after, sink_mode, rel_win,        \
        rel_mode, kept_mode, kept_param, page_shift, page_mask, slot_bias, bias_stride);      \
}

#define ROCM_SUNK_DIM(DIM, SFX, REL, MB)                                                      \
ROCM_SUNK_ENTRY(rocm_flash_sunk_v2_##DIM##_f32##SFX, DIM##u, 0u, REL, MB)                     \
ROCM_SUNK_ENTRY(rocm_flash_sunk_v2_##DIM##_bf16##SFX, DIM##u, 1u, REL, MB)                    \
ROCM_SUNK_ENTRY(rocm_flash_sunk_v2_##DIM##_fp8##SFX, DIM##u, 2u, REL, MB)                     \
ROCM_SUNK_ENTRY(rocm_flash_sunk_v2_##DIM##_int4##SFX, DIM##u, 3u, REL, MB)                    \
ROCM_SUNK_ENTRY(rocm_flash_sunk_v2_##DIM##_nvfp4##SFX, DIM##u, 4u, REL, MB)

ROCM_SUNK_DIM(64, , false, 2) ROCM_SUNK_DIM(128, , false, 2) ROCM_SUNK_DIM(256, , false, 1)
ROCM_SUNK_DIM(64, _rel, true, 2) ROCM_SUNK_DIM(128, _rel, true, 2) ROCM_SUNK_DIM(256, _rel, true, 1)

#endif  // defined(TESSERA_HIP)
