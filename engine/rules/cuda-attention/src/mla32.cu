// 512-thread 32-head single-KV-load lossless INT4 MLA (< 48 KiB static SMEM).
struct alignas(16) mla32_smem {
    u16 kv[2][16][576];
    float red[4][16][32];
    u32 p16[2][16][20];
    float m[32], l[32], corr[32];
    u32 tile_ids[32];
    u32 stop, valid_mask;
};

static __device__ __forceinline__ void mla_attend_32_int4_body(const mla_args& a, mla32_smem& sm) {
    constexpr u32 NT = 8u, OUT_W = 512u, OUT_STRIDE = 516u, K_DIM = 576u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 3u, lwarp = warp & 7u, wg = lwarp >> 2u, wl = lwarp & 3u, split = blockIdx.x;
    u32 q_reg[K_DIM >> 6u][4];
    float o[NT][4];
    mla_window win;
    if (!mla_attend_init<5u, MLA32_THREADS, OUT_W, true, NT, K_DIM>(
            a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    mla_stage st = mla_stage_for(a);
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = lwarp * (NT * 8u);
    mla_lane_coords lc = mla_coords(wg, lane);
    u32 h = (tid & 255u) >> 4u, c = tid & 15u;
    float scale2 = mla_prep_loop(a, st, win, split, tid, 32u, sm.m, sm.tile_ids, &sm.valid_mask);
    mla_pref_state pref;
    mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, win.p_begin, pref);
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
        bool has_next = (p0 + 32u < win.p_end);
        u32 vmask = mla_tile_vmask(a.from_list, sm.valid_mask, p0, win.p_end);
        bool do_lo = (vmask & 0xFFFFu) != 0u, do_hi = (vmask >> 16u) != 0u;
        mla_unpack_row<3u, K_DIM>(pref, l16, tk & 15u, reinterpret_cast<u32*>(sm.kv[tk >> 4u][tk & 15u]));
        prim::block_sync();
        if (vmask == 0u) {
            if (has_next) {
                mla_sync_ids(a, st, win, p0 + 32u, tid, sm.tile_ids, &sm.valid_mask);
                mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
            }
            continue;
        }
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
        if (do_lo) mla_qk_half_swz<true, K_DIM>(sm.kv[0], q_reg, lc.krow, lc.kcol8, wl, s0);
        if (do_hi) mla_qk_half_swz<true, K_DIM>(sm.kv[1], q_reg, lc.krow, lc.kcol8, wl, s1);
        if (has_next && a.from_list != 0u)
            mla_load_ids(a.ids, st.ids, win.row, a.picks, win.from, win.to, p0 + 32u, win.p_end, tid, sm.tile_ids, &sm.valid_mask);
        u32 rsw_g = mla_red_swz(g), rc0 = (lc.cb + t * 2u) ^ rsw_g, rc1 = (16u + lc.cb + t * 2u) ^ rsw_g;
        u32 rsw_h = mla_red_swz(h), sc0 = c ^ rsw_h, sc1 = (c + 16u) ^ rsw_h;
        bool ok0 = ((vmask >> c) & 1u) != 0u, ok1 = ((vmask >> (c + 16u)) & 1u) != 0u;
#pragma unroll
        for (u32 gp = 0u; gp < 2u; gp++) {
            if (hg == gp) mla_store_red(sm.red, wl, g, rc0, rc1, s0, s1, do_hi);
            prim::block_sync();
            if (gp == 0u && has_next)
                mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
            if (hg == gp) {
                u32 h_off = gp << 4u;
                mla_softmax_step<true>(
                    sm.red, sm.p16[gp], sm.m + h_off, sm.l + h_off, sm.corr + h_off,
                    h, c, sc0, sc1, ok0, ok1, scale2);
            }
            prim::block_sync();
        }
        mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
        if (do_lo) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[0], sm.p16[hg], 0u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (do_hi) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[1], sm.p16[hg], 8u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (has_next) prim::block_sync();
    }
    mla_finalize_m(a, tid, 32u, sm.m);
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) {
        float* s_out = reinterpret_cast<float*>(sm.kv);
#pragma unroll
        for (u32 gp = 0u; gp < 2u; gp++) {
            prim::block_sync();
            u32 ph0 = win.h0 + (gp << 4u);
            u32 pnh = (ph0 < a.heads) ? min(16u, a.heads - ph0) : 0u;
            if (pnh == 0u) continue;
            if (hg == gp) {
                const float* l_gp = sm.l + (gp << 4u);
#pragma unroll
                for (u32 hi = 0u; hi < 2u; hi++) {
                    u32 gh = g + (hi << 3u);
                    float sc = (gh < pnh && l_gp[gh] > 0.0f) ? (1.0f / l_gp[gh]) : 0.0f;
                    float v[8][2];
#pragma unroll
                    for (u32 nt = 0u; nt < 8u; nt++) { v[nt][0] = o[nt][hi * 2u]; v[nt][1] = o[nt][hi * 2u + 1u]; }
                    mma::wht64_o2(v, t, sc);
                    if (gh < pnh) {
                        float* dst = s_out + gh * 512u + d_base;
#pragma unroll
                        for (u32 nt = 0u; nt < 8u; nt++)
                            *reinterpret_cast<float2*>(dst + nt * 8u + (t << 1)) = make_float2(v[nt][0], v[nt][1]);
                    }
                }
            }
            prim::block_sync();
            mma::wht128_emit(s_out, a.part, win.row, a.heads, ph0, pnh, tid, MLA32_THREADS);
        }
        return;
    }
#endif
    u32 h_base = win.h0 + (hg << 4u);
    u32 nh = (h_base < a.heads) ? min(16u, a.heads - h_base) : 0u;
    if (nh > 0u) {
        attn_store_partials<NT, OUT_W, OUT_STRIDE>(
            a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), win.row, a.heads, h_base, nh,
            split, a.splits, d_base, g, t, tid & 255u);
    }
}

extern "C" __global__ __launch_bounds__(MLA32_THREADS, MLA32_MIN_BLOCKS) void tessera_mla_attend_32_512_int4(
    MLA_PARAMS(u8)) {
    __shared__ mla32_smem sm;
    mla_attend_32_int4_body(MLA_PACK_ARGS, sm);
}
