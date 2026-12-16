// RDNA 3/3.5/4 wave32 listed GQA and grouped QSA prefill attention.

#include <tessera/1/core>
#include "rocm_flash.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

using f32x8 = flash_f32x8;
using wmma_frag = flash_frag;

constexpr u32 LISTED_BK = 64u;
constexpr u32 GRP_WIN = 4096u;
constexpr u32 GRP_BK = 16u;
constexpr u64 LISTED_NONE = ~0ull;

// Finds first index >= keys in a sorted-tail id list.
TESSERA_FN u32 listed_stop(const u32* row_ids, u32 picks, u32 keys) {
    if (picks == 0u || row_ids[picks - 1u] < keys) return picks;
    u32 lo = 0u;
    u32 hi = picks;
    while (lo < hi) {
        u32 mid = lo + ((hi - lo) >> 1u);
        if (row_ids[mid] < keys) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

template <u32 D>
struct ListedSmem {
    static constexpr u32 DC = (D >= 256u) ? 64u : D;
    static constexpr u32 O_DIM = (D >= 256u) ? 32u : 16u;
    _Float16 s_q[16u][D];
    union {
        union {
            _Float16 k[16u][DC];
            _Float16 vt[DC][16u];
        } kv[SUNK_WARPS];
        float o_merge[SUNK_WARPS][16u][O_DIM];
    } stage;
    u64 s_rows[SUNK_WARPS][16u];
    u8 s_host[SUNK_WARPS][16u];
    float s_m[SUNK_WARPS][16u];
    float s_l[SUNK_WARPS][16u];
};

struct ListedArgs {
    const float* q;
    const u8* k_buf;
    const u8* v_buf;
    const u32* slots;
    const u32* positions;
    const float* sinks;
    const u32* ids;
    float* out;
    const u8* k_host;
    const u8* v_host;
    FlashKept kept;
    float scale;
    u32 rows, keys, heads, kv_heads, before, after, sink_mode, picks;
};

// Stages one warp's 16 KV rows across DC columns.
template <u32 D, u32 DC, u32 KV_FMT, bool IS_V>
TESSERA_FN void listed_stage(
    _Float16 (&s_k)[16u][DC],
    _Float16 (&s_vt)[DC][16u],
    const u64 (&w_rows)[16u],
    const u8 (&w_host)[16u],
    const u8* buf,
    const u8* host_buf,
    u32 hkv,
    u32 kv_heads,
    u32 dc_off,
    u32 lane) {
    u32 ll = lane;
    asm volatile("" : "+v"(ll));
    constexpr u32 VECS = DC / 4u;
    constexpr u32 TOT = 16u * VECS;
    #pragma nounroll
    for (u32 idx = ll; idx < TOT; idx += 32u) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        u64 row_id = w_rows[kr];
        uint2 p = make_uint2(0u, 0u);
        if (row_id != LISTED_NONE) {
            u64 off = (row_id * kv_heads + hkv) * u64(D) + dc_off + kc;
            p = flash_load4_f16<KV_FMT>((w_host[kr] != 0u) ? host_buf : buf, off);
        }
        if constexpr (IS_V) {
            flash_store_vt<DC, 16u>(s_vt, kr, kc, p.x, p.y);
        } else {
            *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<DC>(kr, kc)]) = p;
        }
    }
}

// Sparse listed GQA WMMA attention with barrier-free warp loops.
template <u32 D, u32 KV_FMT>
TESSERA_FN void listed_body(const ListedArgs& a) {
    constexpr u32 DT = D / 16u;
    constexpr u32 DC = ListedSmem<D>::DC;
    constexpr u32 N_DC = D / DC;
    constexpr u32 DC_DT = DC / 16u;
    constexpr u32 O_DIM = ListedSmem<D>::O_DIM;
    constexpr u32 O_DT = O_DIM / 16u;

    alignas(16) __shared__ ListedSmem<D> sm;

    u32 gqa = a.heads / a.kv_heads;
    u32 h_blks = (gqa + 15u) / 16u;
    u32 rh = a.rows * h_blks;
    if (rh == 0u) return;
    u32 hkv = blockIdx.x / rh;
    if (hkv >= a.kv_heads) return;
    u32 rem = blockIdx.x % rh;
    u32 row = rem / h_blks;
    u32 h0 = (rem % h_blks) * 16u;
    u32 nh = (gqa - h0 < 16u) ? (gqa - h0) : 16u;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;

    u32 slot = a.slots[row];
    u32 pos = a.positions[row];
    u32 from = (pos > a.before) ? (pos - a.before) : 0u;
    u32 to = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
    const u32* row_ids = a.ids + u64(row) * a.picks;
    u32 stop = listed_stop(row_ids, a.picks, a.keys);

    sunk_stage_q<D, 16u>(
        sm.s_q, a.q, (u64(row) * a.heads + hkv * gqa + h0) * u64(D), u64(D), nh,
        a.scale * FLASH_LOG2E, tid);
    flash_sync();

    f32x8 o_acc[DT];
    #pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    float m_max = FLASH_FLOOR;
    float l_sum = 0.0f;

    for (u32 p0 = warp * 16u; p0 < stop; p0 += LISTED_BK) {
        if (lane < 16u) {
            u32 p = p0 + lane;
            u32 c = (p < stop) ? row_ids[p] : SUNK_NONE;
            bool ok = (c >= from) && (c < to);
            bool is_host = false;
            sm.s_rows[warp][lane] = ok ? a.kept.row(slot, c, is_host) : LISTED_NONE;
            sm.s_host[warp][lane] = u8(is_host);
        }
        flash_lds_wait();

        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        #pragma nounroll
        for (u32 dc = 0u; dc < D; dc += DC) {
            listed_stage<D, DC, KV_FMT, false>(
                sm.stage.kv[warp].k, sm.stage.kv[warp].vt, sm.s_rows[warp], sm.s_host[warp],
                a.k_buf, a.k_host, hkv, a.kv_heads, dc, lane);
            flash_lds_wait();
            #pragma nounroll
            for (u32 ks = 0u; ks < DC_DT; ks++) {
                wmma_frag qf = sunk_frag<16u, D>(sm.s_q, col16, (dc >> 4u) + ks, lane);
                wmma_frag kf = sunk_frag<16u, DC>(sm.stage.kv[warp].k, col16, ks, lane);
                sc = prim::mma_f16(sc, kf, qf);
            }
        }
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 kr = prim::wmma_row(half, e);
            if (col16 >= nh || sm.s_rows[warp][kr] == LISTED_NONE) sc[e] = FLASH_FLOOR;
        }

        float a0 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        float a1 = fmaxf(fmaxf(sc[4], sc[5]), fmaxf(sc[6], sc[7]));
        float rm = fmaxf(a0, a1);
        rm = fmaxf(rm, prim::wave_xor_f32(rm, 16u));
        float m_new = fmaxf(m_max, rm);
        float m_safe = (m_new > FLASH_CUT) ? m_new : 0.0f;
        float alpha = (m_max > FLASH_CUT) ? flash_exp2(m_max - m_safe) : 0.0f;
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
        }
        float rsum = 0.0f;
        wmma_frag pf = flash_prob_frag<FlashSoft>(sc, m_safe, sel0, sel1, rsum);
        rsum += prim::wave_xor_f32(rsum, 16u);
        l_sum = fmaf(l_sum, alpha, rsum);
        m_max = m_new;

        #pragma unroll
        for (u32 c = 0u; c < N_DC; c++) {
            listed_stage<D, DC, KV_FMT, true>(
                sm.stage.kv[warp].k, sm.stage.kv[warp].vt, sm.s_rows[warp], sm.s_host[warp],
                a.v_buf, a.v_host, hkv, a.kv_heads, c * DC, lane);
            flash_lds_wait();
            asm volatile("" ::: "memory");
            #pragma unroll
            for (u32 j = 0u; j < DC_DT; j++) {
                wmma_frag vf = flash_vf<DC, 16u>(sm.stage.kv[warp].vt, j, 0u, lane);
                o_acc[c * DC_DT + j] = prim::mma_f16(o_acc[c * DC_DT + j], vf, pf);
                asm volatile("" ::: "memory");
            }
        }
    }

    if (half == 0u) {
        sm.s_m[warp][col16] = (l_sum > 0.0f) ? m_max : FLASH_FLOOR;
        sm.s_l[warp][col16] = l_sum;
    }
    flash_sync();

    float m_all = fmaxf(fmaxf(sm.s_m[0][col16], sm.s_m[1][col16]),
                        fmaxf(sm.s_m[2][col16], sm.s_m[3][col16]));
    float m_safe = (m_all > FLASH_CUT) ? m_all : 0.0f;
    float l_all = 0.0f;
    float my_w = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < SUNK_WARPS; w++) {
        float ws = (sm.s_l[w][col16] > 0.0f && m_all > FLASH_CUT)
            ? flash_exp2(sm.s_m[w][col16] - m_safe)
            : 0.0f;
        l_all = fmaf(sm.s_l[w][col16], ws, l_all);
        if (w == warp) my_w = ws;
    }
    u32 hq = hkv * gqa + h0 + col16;
    u64 list = u64(row) * a.heads + hq;
    float inv = (col16 < nh) ? flash_sink_inv(a.sinks, list, hq, a.sink_mode, m_all, l_all) : 0.0f;
    float scale_w = my_w * inv;

    for (u32 dt0 = 0u; dt0 < DT; dt0 += O_DT) {
        #pragma unroll
        for (u32 j = 0u; j < O_DT; j++) {
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                sm.stage.o_merge[warp][col16][j * 16u + prim::wmma_row(half, e)] =
                    o_acc[dt0 + j][e] * scale_w;
            }
        }
        flash_sync();
        for (u32 idx = tid; idx < nh * O_DIM; idx += SUNK_THREADS) {
            u32 hh = idx / O_DIM;
            u32 dd = idx % O_DIM;
            float sum = (sm.stage.o_merge[0][hh][dd] + sm.stage.o_merge[1][hh][dd]) +
                        (sm.stage.o_merge[2][hh][dd] + sm.stage.o_merge[3][hh][dd]);
            u64 o_list = u64(row) * a.heads + u64(hkv * gqa + h0 + hh);
            a.out[o_list * u64(D) + dt0 * 16u + dd] = sum;
        }
        if (dt0 + O_DT < DT) flash_sync();
    }
}

template <u32 D>
struct ListedGrpSmem {
    _Float16 s_q[SUNK_BQ][D];
    _Float16 s_k[GRP_BK][D];
    _Float16 s_vt[D][GRP_BK];
    u32 mask_u32[GRP_WIN / 2u];
    u64 act_row[144u];
    u16 act_mask[144u];
    u8 act_host[144u];
    u32 slot_s[16u];
    u32 from_s[16u];
    u32 to_s[16u];
    u32 stop_s[16u];
    u32 scan[SUNK_WARPS];
};

#if defined(__GFX12__)
// Unpacks one preloaded int4_g32 K+V block into s_k/s_vt.
template <u32 D>
TESSERA_FN void listed_grp_unpack_int4(
    _Float16 (&s_k)[GRP_BK][D],
    _Float16 (&s_vt)[D][GRP_BK],
    u32 kr,
    u32 kc0,
    bool live,
    float sc_k,
    const u32 nk[4],
    float sc_v,
    const u32 nv[4]) {
    #pragma nounroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 c0 = kc0 + (q << 3u);
        uint2 kp0 = live ? flash_unpack4_int4_f16(u16(nk[q]), sc_k) : make_uint2(0u, 0u);
        uint2 kp1 = live ? flash_unpack4_int4_f16(u16(nk[q] >> 16u), sc_k) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, c0)]) = kp0;
        *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, c0 + 4u)]) = kp1;
        uint2 vp0 = live ? flash_unpack4_int4_f16(u16(nv[q]), sc_v) : make_uint2(0u, 0u);
        uint2 vp1 = live ? flash_unpack4_int4_f16(u16(nv[q] >> 16u), sc_v) : make_uint2(0u, 0u);
        flash_store_vt<D, GRP_BK>(s_vt, kr, c0, vp0.x, vp0.y);
        flash_store_vt<D, GRP_BK>(s_vt, kr, c0 + 4u, vp1.x, vp1.y);
    }
}
#endif

// Stages gathered K and V^T rows for one 16-key tile.
template <u32 D, u32 KV_FMT>
TESSERA_FN void listed_grp_stage(
    _Float16 (&s_k)[GRP_BK][D],
    _Float16 (&s_vt)[D][GRP_BK],
    const u64* act_rows,
    const u8* act_host,
    u32 n_tile,
    const u8* k_buf,
    const u8* v_buf,
    const u8* k_host,
    const u8* v_host,
    u32 hkv,
    u32 kv_heads,
    u32 tid) {
    u32 stid = tid;
    asm volatile("" : "+v"(stid));
#if defined(__GFX12__)
    if constexpr (D == 256u && KV_FMT == 3u && GRP_BK == 16u) {
        u32 kr = stid >> 3u;
        u32 blk = stid & 7u;
        u32 kc0 = blk << 5u;
        bool live = kr < n_tile;
        float sc_k = 0.0f, sc_v = 0.0f;
        u32 nk[4] = {}, nv[4] = {};
        if (live) {
            u64 bidx = (u64(act_rows[kr]) * kv_heads + hkv) * 8ull + blk;
            flash_load_int4_blk(k_buf, bidx, sc_k, nk);
            flash_load_int4_blk(v_buf, bidx, sc_v, nv);
        }
        listed_grp_unpack_int4<D>(s_k, s_vt, kr, kc0, live, sc_k, nk, sc_v, nv);
        return;
    }
#endif
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = GRP_BK * VECS;
    #pragma nounroll
    for (u32 idx = stid; idx < TOT; idx += SUNK_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        uint2 kp = make_uint2(0u, 0u);
        uint2 vp = make_uint2(0u, 0u);
        if (kr < n_tile) {
            bool is_host = act_host[kr] != 0u;
            u64 off = (act_rows[kr] * kv_heads + hkv) * u64(D) + kc;
            kp = flash_load4_f16<KV_FMT>(is_host ? k_host : k_buf, off);
            vp = flash_load4_f16<KV_FMT>(is_host ? v_host : v_buf, off);
        }
        *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, kc)]) = kp;
        flash_store_vt<D, GRP_BK>(s_vt, kr, kc, vp.x, vp.y);
    }
}

// Runs one 16-key tile across all active warps.
template <u32 D, u32 DT, bool CHECK_N>
TESSERA_FN void listed_grp_compute_tile(
    ListedGrpSmem<D>& sm,
    f32x8 (&o_acc)[DT],
    float& m_max,
    float& l_sum,
    u32 t0,
    u32 n_tile,
    u32 my_q,
    u32 my_bit,
    bool my_active,
    u32 warp_bits,
    u32 lane,
    u32 half,
    u32 sel0,
    u32 sel1) {
    u32 any_mask = 0u;
    #pragma unroll
    for (u32 i = 0u; i < GRP_BK; i++) {
        if (!CHECK_N || i < n_tile) any_mask |= u32(sm.act_mask[t0 + i]);
    }
    if ((any_mask & warp_bits) != 0u) {
        f32x8 sc[1];
        sunk_qk<D, 1u, SUNK_BQ, GRP_BK>(sm.s_q, sm.s_k, my_q, lane, true, sc);
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 kr = prim::wmma_row(half, e);
            if (!my_active || (CHECK_N && kr >= n_tile)
                || ((u32(sm.act_mask[t0 + kr]) & my_bit) == 0u)) {
                sc[0][e] = FLASH_FLOOR;
            }
        }
        rocm_flash_pv<1u, DT, FlashSoft>(sc, o_acc, m_max, l_sum, sel0, sel1, sm.s_vt, lane);
    }
    flash_sync();
}

template <u32 D, u32 KV_FMT, u32 DT>
TESSERA_FN void listed_grp_tile(
    ListedGrpSmem<D>& sm,
    const ListedArgs& a,
    f32x8 (&o_acc)[DT],
    float& m_max,
    float& l_sum,
    u32 t0,
    u32 n_tile,
    u32 hkv,
    u32 my_q,
    u32 my_bit,
    bool my_active,
    u32 warp_bits,
    u32 lane,
    u32 half,
    u32 sel0,
    u32 sel1,
    u32 tid) {
    listed_grp_stage<D, KV_FMT>(
        sm.s_k, sm.s_vt, sm.act_row + t0, sm.act_host + t0, n_tile,
        a.k_buf, a.v_buf, a.k_host, a.v_host, hkv, a.kv_heads, tid);
    flash_sync();

    listed_grp_compute_tile<D, DT, true>(sm, o_acc, m_max, l_sum, t0, n_tile, my_q, my_bit, my_active, warp_bits, lane, half, sel0, sel1);
}

// Grouped-row QSA listed attention sharing KV across 64 queries.
template <u32 D, u32 KV_FMT>
TESSERA_FN void listed_grp_body(const ListedArgs& a) {
    constexpr u32 DT = D / 16u;
    alignas(16) __shared__ ListedGrpSmem<D> sm;

    u32 gqa = a.heads / a.kv_heads;
    u32 rpw = 16u / gqa;
    u32 b_row = SUNK_WARPS * rpw;
    u32 n_rblk = (a.rows + b_row - 1u) / b_row;
    if (n_rblk == 0u) return;
    u32 hkv = blockIdx.x / n_rblk;
    if (hkv >= a.kv_heads) return;
    u32 r_blk = blockIdx.x % n_rblk;
    u32 row0 = r_blk * b_row;
    u32 live_r = (row0 < a.rows) ? ((a.rows - row0 < b_row) ? (a.rows - row0) : b_row) : 0u;
    if (live_r == 0u) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;

    // Stage 64 query vectors across b_row rows and gqa heads.
    {
        constexpr u32 Q_VECS = D / 4u;
        constexpr u32 Q_TOT = SUNK_BQ * Q_VECS;
        float sc_l2 = a.scale * FLASH_LOG2E;
        #pragma nounroll
        for (u32 idx = tid; idx < Q_TOT; idx += SUNK_THREADS) {
            u32 qi = idx / Q_VECS;
            u32 qc = (idx % Q_VECS) * 4u;
            u32 lr = qi / gqa;
            u32 lh = qi % gqa;
            u32 q01 = 0u;
            u32 q23 = 0u;
            if (lr < live_r) {
                u64 off = (u64(row0 + lr) * a.heads + u64(hkv * gqa + lh)) * u64(D) + qc;
                float4 fv = *reinterpret_cast<const float4*>(a.q + off);
                q01 = flash_pack_f16(fv.x * sc_l2, fv.y * sc_l2);
                q23 = flash_pack_f16(fv.z * sc_l2, fv.w * sc_l2);
            }
            *reinterpret_cast<uint2*>(&sm.s_q[qi][sunk_swiz_d<D>(qi, qc)]) = make_uint2(q01, q23);
        }
    }

    if (tid < b_row) {
        if (tid < live_r) {
            sm.slot_s[tid] = a.slots[row0 + tid];
            u32 pos = a.positions[row0 + tid];
            sm.from_s[tid] = (pos > a.before) ? (pos - a.before) : 0u;
            sm.to_s[tid] = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
            sm.stop_s[tid] = listed_stop(a.ids + u64(row0 + tid) * a.picks, a.picks, a.keys);
        } else {
            sm.slot_s[tid] = SUNK_NONE;
            sm.from_s[tid] = 0u;
            sm.to_s[tid] = 0u;
            sm.stop_s[tid] = 0u;
        }
    }
    flash_sync();

    bool same_slot = true;
    for (u32 j = 1u; j < live_r; j++) {
        if (sm.slot_s[j] != sm.slot_s[0]) same_slot = false;
    }
    u32 max_passes = same_slot ? 1u : live_r;
    u32 my_q = warp * 16u + col16;
    u32 my_lr = my_q / gqa;
    u32 my_lh = my_q % gqa;
    u32 my_bit = 1u << my_lr;

    for (u32 pass = 0u; pass < max_passes; pass++) {
        u32 slot = sm.slot_s[pass];
        if (slot != SUNK_NONE) {
            for (u32 j = 0u; j < pass; j++) {
                if (sm.slot_s[j] == slot) slot = SUNK_NONE;
            }
        }
        if (slot == SUNK_NONE) continue;

        u32 slot_mask = 0u;
        u32 k_lo = a.keys;
        u32 k_hi = 0u;
        for (u32 lr = 0u; lr < live_r; lr++) {
            if (sm.slot_s[lr] == slot) {
                slot_mask |= (1u << lr);
                if (sm.from_s[lr] < k_lo) k_lo = sm.from_s[lr];
                if (sm.to_s[lr] > k_hi) k_hi = sm.to_s[lr];
            }
        }
        u32 warp_bits = 0u;
        for (u32 j = 0u; j < rpw; j++) {
            u32 lr = warp * rpw + j;
            if (lr < live_r && sm.slot_s[lr] == slot) warp_bits |= (1u << lr);
        }
        bool my_active = (my_lr < live_r) && (sm.slot_s[my_lr] == slot);

        f32x8 o_acc[DT];
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        float m_max = FLASH_FLOOR;
        float l_sum = 0.0f;

        for (u32 w0 = k_lo; w0 < k_hi; w0 += GRP_WIN) {
            u32 w_end = (w0 + GRP_WIN < k_hi) ? (w0 + GRP_WIN) : k_hi;
            u32 w_len = w_end - w0;
            u32 w_words = (w_len + 1u) >> 1u;
            for (u32 i = tid; i < w_words; i += SUNK_THREADS) sm.mask_u32[i] = 0u;
            flash_sync();

            for (u32 lr = 0u; lr < live_r; lr++) {
                if ((slot_mask & (1u << lr)) == 0u) continue;
                u32 lo = (sm.from_s[lr] > w0) ? sm.from_s[lr] : w0;
                u32 hi = (sm.to_s[lr] < w_end) ? sm.to_s[lr] : w_end;
                if (lo >= hi) continue;
                const u32* rids = a.ids + u64(row0 + lr) * a.picks;
                u32 stop = sm.stop_s[lr];
                u32 bit_lo = 1u << lr;
                #pragma nounroll
                for (u32 p = tid; p < stop; p += SUNK_THREADS) {
                    u32 c = rids[p];
                    if (c >= lo && c < hi) {
                        u32 off = c - w0;
                        atomicOr(&sm.mask_u32[off >> 1u], bit_lo << ((off & 1u) << 4u));
                    }
                }
            }
            flash_sync();

            u32 buf_cnt = 0u;
            for (u32 k_off = 0u; k_off < w_len; k_off += SUNK_THREADS) {
                u32 k = k_off + tid;
                u32 m = (k < w_len) ? ((sm.mask_u32[k >> 1u] >> ((k & 1u) << 4u)) & 0xffffu) : 0u;
                bool hit = (m != 0u);
                u32 bm = static_cast<u32>(__ballot(hit));
                u32 l_off = __popc(bm & ((1u << lane) - 1u));
                if (lane == 0u) sm.scan[warp] = __popc(bm);
                flash_sync();

                u32 w_base = 0u;
                u32 added = 0u;
                #pragma unroll
                for (u32 w = 0u; w < SUNK_WARPS; w++) {
                    if (w < warp) w_base += sm.scan[w];
                    added += sm.scan[w];
                }
                if (hit) {
                    u32 dst = buf_cnt + w_base + l_off;
                    bool is_host = false;
                    sm.act_row[dst] = a.kept.row(slot, w0 + k, is_host);
                    sm.act_host[dst] = u8(is_host);
                    sm.act_mask[dst] = static_cast<u16>(m);
                }
                buf_cnt += added;
                flash_sync();

                u32 t0 = 0u;
#if defined(__GFX12__)
                if constexpr (D == 256u && KV_FMT == 3u && GRP_BK == 16u) {
                    if (buf_cnt >= GRP_BK) {
                        u32 stid = tid;
                        asm volatile("" : "+v"(stid));
                        u32 kr = stid >> 3u;
                        u32 blk = stid & 7u;
                        u32 kc0 = blk << 5u;
                        listed_grp_stage<D, KV_FMT>(
                            sm.s_k, sm.s_vt, sm.act_row, GRP_BK, a.k_buf, a.v_buf, hkv,
                            a.kv_heads, tid);
                        flash_sync();
                        for (; t0 + GRP_BK <= buf_cnt; t0 += GRP_BK) {
                            bool has_next = (t0 + 2u * GRP_BK <= buf_cnt);
                            float sc_k_n = 0.0f, sc_v_n = 0.0f;
                            u32 nk_n[4] = {}, nv_n[4] = {};
                            if (has_next) {
                                u64 bidx =
                                    (u64(sm.act_row[t0 + GRP_BK + kr]) * a.kv_heads + hkv) * 8ull +
                                    blk;
                                flash_load_int4_blk(a.k_buf, bidx, sc_k_n, nk_n);
                                flash_load_int4_blk(a.v_buf, bidx, sc_v_n, nv_n);
                            }
                            listed_grp_compute_tile<D, DT, false>(sm, o_acc, m_max, l_sum, t0, GRP_BK, my_q, my_bit, my_active, warp_bits, lane, half, sel0, sel1);
                            if (has_next) {
                                listed_grp_unpack_int4<D>(
                                    sm.s_k, sm.s_vt, kr, kc0, true, sc_k_n, nk_n, sc_v_n, nv_n);
                                flash_sync();
                            }
                        }
                    }
                } else
#endif
                {
                    for (; t0 + GRP_BK <= buf_cnt; t0 += GRP_BK) {
                        listed_grp_tile<D, KV_FMT, DT>(
                            sm, a, o_acc, m_max, l_sum, t0, GRP_BK, hkv, my_q, my_bit, my_active,
                            warp_bits, lane, half, sel0, sel1, tid);
                    }
                }
                u32 rem = buf_cnt - t0;
                if (t0 > 0u && rem > 0u) {
                    if (tid < rem) {
                        sm.act_row[tid] = sm.act_row[t0 + tid];
                        sm.act_host[tid] = sm.act_host[t0 + tid];
                        sm.act_mask[tid] = sm.act_mask[t0 + tid];
                    }
                    flash_sync();
                }
                buf_cnt = rem;
            }
            if (buf_cnt > 0u) {
                listed_grp_tile<D, KV_FMT, DT>(
                    sm, a, o_acc, m_max, l_sum, 0u, buf_cnt, hkv, my_q, my_bit, my_active,
                    warp_bits, lane, half, sel0, sel1, tid);
            }
        }

        if (my_active) {
            u32 hq = hkv * gqa + my_lh;
            u64 list = u64(row0 + my_lr) * a.heads + hq;
            float inv = flash_sink_inv(a.sinks, list, hq, a.sink_mode, m_max, l_sum);
            flash_write<DT>(a.out + list * u64(D), o_acc, inv, half);
        }
        if (pass + 1u < max_passes) flash_sync();
    }
}

}  // namespace

#define ROCM_LISTED_THREADS 128
#ifdef ROCM_LISTED_WAVES
#define ROCM_LISTED_BOUNDS(MIN_BLK) \
    __launch_bounds__(ROCM_LISTED_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_LISTED_WAVES, 16)))
#else
#define ROCM_LISTED_BOUNDS(MIN_BLK) __launch_bounds__(ROCM_LISTED_THREADS, MIN_BLK)
#endif

#define ROCM_LISTED_ENTRY(NAME, DIM, FMT, MIN_BLK, BODY)                                      \
extern "C" __global__ ROCM_LISTED_BOUNDS(MIN_BLK) void NAME(                                  \
    const float* q, const u8* k_buf, const u8* v_buf,                                         \
    const u32* slots, const u32* positions, const float* sinks,                               \
    const u32* ids, const u8* unused_b, const u32* page_table, float* out,                    \
    const u8* k_host, const u8* v_host,                                                       \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,                                 \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                          \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, u32 picks) {                \
    (void)unused_b;                                                                           \
    (void)rel_win;                                                                            \
    (void)rel_mode;                                                                           \
    ListedArgs a{                                                                             \
        q, k_buf, v_buf, slots, positions, sinks, ids, out, k_host, v_host,                   \
        FlashKept{kept_mode, kept_param, page_shift, page_mask, page_table},                  \
        scale, rows, keys, heads, kv_heads, before, after, sink_mode, picks,                  \
    };                                                                                        \
    BODY<DIM, FMT>(a);                                                                        \
}

ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_64_f32, 64u, 0u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_64_bf16, 64u, 1u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_64_fp8, 64u, 2u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_64_int4, 64u, 3u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_64_nvfp4, 64u, 4u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_128_f32, 128u, 0u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_128_bf16, 128u, 1u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_128_fp8, 128u, 2u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_128_int4, 128u, 3u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_128_nvfp4, 128u, 4u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_256_f32, 256u, 0u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_256_bf16, 256u, 1u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_256_fp8, 256u, 2u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_256_int4, 256u, 3u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_gqa_v2_256_nvfp4, 256u, 4u, 2, listed_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_64_f32, 64u, 0u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_64_bf16, 64u, 1u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_64_fp8, 64u, 2u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_64_int4, 64u, 3u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_64_nvfp4, 64u, 4u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_128_f32, 128u, 0u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_128_bf16, 128u, 1u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_128_fp8, 128u, 2u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_128_int4, 128u, 3u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_128_nvfp4, 128u, 4u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_256_f32, 256u, 0u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_256_bf16, 256u, 1u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_256_fp8, 256u, 2u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_256_int4, 256u, 3u, 1, listed_grp_body)
ROCM_LISTED_ENTRY(rocm_listed_grp_v2_256_nvfp4, 256u, 4u, 1, listed_grp_body)

#endif  // defined(TESSERA_HIP)
