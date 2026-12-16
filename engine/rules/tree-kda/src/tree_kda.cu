// Zero-spill COW shared-memory CUDA tree-topology KDA/GDN kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TKDA_MAX_NODES = 64u;
constexpr u32 TKDA_NONE = 255u;

#ifndef TKDA_V_TILE
#define TKDA_V_TILE 8u
#endif
#ifndef TKDA_MAX_SLOTS
#define TKDA_MAX_SLOTS 5u
#endif
#ifndef TKDA_MIN_BLOCKS
#define TKDA_MIN_BLOCKS 4u
#endif

constexpr u32 TKDA_THREADS = 4u * TKDA_V_TILE;

namespace {

struct alignas(16) TkdaSmem {
    float cow[TKDA_MAX_SLOTS][32][TKDA_THREADS];
    float q[4][32];
    float k[4][32];
    float g[4][32];
    float red0[4][TKDA_V_TILE];
    float red1[4][TKDA_V_TILE];
    u64 active;
    u32 n_anc;
    u8 save_sl[TKDA_MAX_NODES];
    u8 load_mode[TKDA_MAX_NODES];
    u8 load_sl[TKDA_MAX_NODES];
    u8 recon_stop[TKDA_MAX_NODES];
    u8 anc[TKDA_MAX_NODES];
    u8 rem[TKDA_MAX_NODES];
    u8 slot[TKDA_MAX_NODES];
};

TESSERA_FN float tkda_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }

TESSERA_FN u16 tkda_f2bf16(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

TESSERA_FN float tkda_ld(const void* p, u64 idx, u32 bf16) {
    return bf16 ? tkda_bf162f(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx];
}

TESSERA_FN void tkda_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = tkda_f2bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

template <bool ONLY_Q0 = false>
TESSERA_FN float tkda_sum4(float v, u32 kh_q, u32 v_sub, float red[4][TKDA_V_TILE]) {
    if constexpr (TKDA_V_TILE == 8u) {
        (void)kh_q;
        (void)red;
        return (__shfl_sync(0xFFFFFFFFu, v, v_sub) + __shfl_sync(0xFFFFFFFFu, v, v_sub + 8u)) +
            __shfl_sync(0xFFFFFFFFu, v, v_sub + 16u) + __shfl_sync(0xFFFFFFFFu, v, v_sub + 24u);
    } else {
        red[kh_q][v_sub] = v;
        prim::block_sync();
        if constexpr (ONLY_Q0) {
            return (kh_q == 0u)
                ? ((red[0][v_sub] + red[1][v_sub]) + (red[2][v_sub] + red[3][v_sub]))
                : 0.0f;
        } else {
            return (red[0][v_sub] + red[1][v_sub]) + (red[2][v_sub] + red[3][v_sub]);
        }
    }
}

TESSERA_FN void tkda_zero(float col[32]) {
#pragma unroll
    for (u32 i = 0u; i < 32u; i++) col[i] = 0.0f;
}

template <bool FULL_K>
TESSERA_FN float tkda_exact_dot(
    const float col[32], const float* vec, u32 k_len, u32 kh_q, u32 v_sub,
    float red[4][TKDA_V_TILE]) {
    if constexpr (TKDA_V_TILE == 8u) {
        (void)red;
        float acc = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
#pragma unroll
                for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
                    acc = __fadd_rn(acc, __fmul_rn(col[i], vec[i]));
                }
            }
            acc = __shfl_sync(0xFFFFFFFFu, acc, q * 8u + v_sub);
        }
        return acc;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
                acc = (q == 0u) ? 0.0f : red[q - 1u][v_sub];
#pragma unroll
                for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
                    acc = __fadd_rn(acc, __fmul_rn(col[i], vec[i]));
                }
                red[q][v_sub] = acc;
            }
            prim::block_sync();
        }
        return red[3][v_sub];
    }
}

template <bool FULL_K, bool FAST>
TESSERA_FN float tkda_step(
    float col[32], const float* sg, const float* sk, const float* sq,
    float v_val, float rate_val, u32 k_len, u32 kh_q, u32 v_sub, TkdaSmem& sm) {
    if constexpr (FAST) {
        float seen = 0.0f, out_q = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            float cv = col[i] * sg[i];
            col[i] = cv;
            seen = fmaf(cv, sk[i], seen);
        }
        float delta = (v_val - tkda_sum4(seen, kh_q, v_sub, sm.red0)) * rate_val;
#pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            float cv = fmaf(sk[i], delta, col[i]);
            col[i] = cv;
            out_q = fmaf(cv, sq[i], out_q);
        }
        return tkda_sum4<true>(out_q, kh_q, v_sub, sm.red1);
    } else {
#pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            col[i] = __fmul_rn(col[i], sg[i]);
        }
        float acc = tkda_exact_dot<FULL_K>(col, sk, k_len, kh_q, v_sub, sm.red0);
        float delta = __fmul_rn(__fsub_rn(v_val, acc), rate_val);
#pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            col[i] = __fadd_rn(col[i], __fmul_rn(sk[i], delta));
        }
        return tkda_exact_dot<FULL_K>(col, sq, k_len, kh_q, v_sub, sm.red1);
    }
}

TESSERA_FN float tkda_run(
    float col[32], const float* sg, const float* sk, const float* sq,
    float v_val, float rate_val, u32 key_width, u32 k_len, u32 kh_q, u32 v_sub, u32 fast,
    TkdaSmem& sm) {
    if (key_width == 128u) {
        return fast ? tkda_step<true, true>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub, sm)
                    : tkda_step<true, false>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub, sm);
    }
    return fast ? tkda_step<false, true>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub, sm)
                : tkda_step<false, false>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub, sm);
}

}  // namespace

extern "C" __global__ __launch_bounds__(TKDA_THREADS, TKDA_MIN_BLOCKS) void tessera_tree_kda_rows(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const u32* parents,
    const float* state, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 max_rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 store_flags) {
    u32 sh = blockIdx.x;
    if (u64(sh) >= u64(seqs) * u64(heads)) return;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x;
    u32 kh_q = tid / TKDA_V_TILE;
    u32 v_sub = tid - kh_q * TKDA_V_TILE;
    u32 k_q_w = (key_width + 3u) >> 2u, k_off = kh_q * k_q_w;
    u32 k_end = (k_off + k_q_w < key_width) ? (k_off + k_q_w) : key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;
    u32 store = store_flags & 1u, fast_math = (store_flags >> 1u) & 1u, mask = store_flags >> 8u;
    u32 q_bf = (mask >> 0u) & 1u, k_bf = (mask >> 1u) & 1u, v_bf = (mask >> 2u) & 1u;
    u32 d_bf = (mask >> 3u) & 1u, r_bf = (mask >> 4u) & 1u, o_bf = (mask >> 5u) & 1u;
    u32 lim = (rows < max_rows) ? rows : max_rows;
    if (lim > TKDA_MAX_NODES) lim = TKDA_MAX_NODES;

    extern __shared__ u8 raw_smem[];
    TkdaSmem& sm = *reinterpret_cast<TkdaSmem*>(raw_smem);

    for (u32 i = tid; i < TKDA_MAX_NODES; i += TKDA_THREADS) {
        sm.rem[i] = 0u;
        sm.slot[i] = TKDA_NONE;
    }
    prim::block_sync();
    if (tid == 0u) {
        u64 active = 0ull;
        for (u32 r = 0u; r < lim; r++) {
            if (slots[r] != s) continue;
            u32 p = parents[r];
            if (p == 0xFFFFFFFFu) {
                active |= (1ull << r);
            } else if (p < r && ((active >> p) & 1ull) != 0ull) {
                active |= (1ull << r);
                sm.rem[p]++;
            }
        }
        sm.active = active;
        u32 free_mask = (1u << TKDA_MAX_SLOTS) - 1u, prev_node = 0xFFFFFFFFu;
        auto alloc_slot = [&](u32 node) -> u32 {
            if (free_mask == 0u) return TKDA_NONE;
            u32 sl = u32(__ffs(int(free_mask)) - 1);
            free_mask &= ~(1u << sl);
            sm.slot[node] = u8(sl);
            return sl;
        };
        for (u32 r = 0u; r < lim; r++) {
            if (((active >> r) & 1ull) == 0ull) continue;
            u32 p = parents[r], save_sl = TKDA_NONE, load_mode = 0u, load_sl = TKDA_NONE;
            u32 stop = TKDA_NONE;
            if (p >= r) {
                if (prev_node != 0xFFFFFFFFu && sm.rem[prev_node] > 0u &&
                    sm.slot[prev_node] == TKDA_NONE) {
                    save_sl = alloc_slot(prev_node);
                }
                load_mode = (positions[r] == 0u) ? 1u : 2u;
            } else if (p == prev_node) {
                if (sm.rem[p] > 1u && sm.slot[p] == TKDA_NONE) save_sl = alloc_slot(p);
                sm.rem[p]--;
                load_mode = 0u;
            } else {
                if (prev_node != 0xFFFFFFFFu && sm.rem[prev_node] > 0u &&
                    sm.slot[prev_node] == TKDA_NONE) {
                    save_sl = alloc_slot(prev_node);
                }
                load_sl = u32(sm.slot[p]);
                sm.rem[p]--;
                if (load_sl < TKDA_MAX_SLOTS) {
                    load_mode = 3u;
                    if (sm.rem[p] == 0u) {
                        free_mask |= (1u << load_sl);
                        sm.slot[p] = TKDA_NONE;
                    }
                } else {
                    load_mode = 4u;
                    u32 cur = p;
                    while (cur < lim) {
                        u32 cs = u32(sm.slot[cur]);
                        if (cs < TKDA_MAX_SLOTS) {
                            load_sl = cs;
                            stop = cur;
                            break;
                        }
                        u32 gp = parents[cur];
                        if (gp < cur) {
                            cur = gp;
                        } else {
                            load_sl = (positions[cur] == 0u) ? 254u : 255u;
                            stop = TKDA_NONE;
                            break;
                        }
                    }
                }
            }
            sm.save_sl[r] = u8(save_sl);
            sm.load_mode[r] = u8(load_mode);
            sm.load_sl[r] = u8(load_sl);
            sm.recon_stop[r] = u8(stop);
            prev_node = r;
        }
    }
    prim::block_sync();
    u64 active = sm.active;

    for (u64 v_begin = u64(blockIdx.y) * u64(TKDA_V_TILE); v_begin < u64(width);
         v_begin += u64(gridDim.y) * u64(TKDA_V_TILE)) {
        u64 v_end = (v_begin + u64(TKDA_V_TILE) < u64(width)) ? (v_begin + u64(TKDA_V_TILE))
                                                              : u64(width);
        u64 j0 = v_begin + u64(v_sub);
        float col[32];
        tkda_zero(col);
        u64 base = u64(sh) * u64(key_width) * u64(width) + j0;
        u32 loaded = 0u;

        auto load_row_smem = [&](u32 row_idx, float& v_out, float& rate_out) {
            u64 row_h = u64(row_idx) * u64(heads) + h, o_base = row_h * u64(width);
            u64 qk_base = (u64(row_idx) * u64(kv_heads) + kh) * u64(key_width);
            u64 d_base = row_h * u64(decay_stride);
#pragma unroll
            for (u32 i = v_sub; i < 32u; i += TKDA_V_TILE) if (i < k_len) {
                u32 idx = k_off + i;
                float q_val = tkda_ld(q, qk_base + idx, q_bf);
                sm.q[kh_q][i] = fast_math ? (q_val * scale) : __fmul_rn(q_val, scale);
                sm.k[kh_q][i] = tkda_ld(k, qk_base + idx, k_bf);
                float d_val = tkda_ld(decay, d_base + u64(idx) * u64(decay_step), d_bf);
                sm.g[kh_q][i] = fast_math ? __expf(d_val) : expf(d_val);
            }
            rate_out = tkda_ld(rate, row_h, r_bf);
            v_out = (j0 < v_end) ? tkda_ld(v, o_base + j0, v_bf) : 0.0f;
        };

        for (u32 r = 0u; r < lim; r++) {
            u32 r_slot = slots[r];
            if (r_slot != s) {
                if (s == 0u && r_slot >= seqs && kh_q == 0u && j0 < v_end) {
                    tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, 0.0f, o_bf);
                }
                continue;
            }
            if (((active >> r) & 1ull) == 0ull) {
                if (kh_q == 0u && j0 < v_end) {
                    tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, 0.0f, o_bf);
                }
                continue;
            }

            u32 save_sl = u32(sm.save_sl[r]), load_mode = u32(sm.load_mode[r]);
            u32 load_sl = u32(sm.load_sl[r]);
            loaded = 1u;
            float v_val = 0.0f, rate_val = 0.0f;
            if (load_mode != 4u) {
                load_row_smem(r, v_val, rate_val);
                if (save_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) sm.cow[save_sl][i][tid] = col[i];
                }
                if (load_mode == 1u) {
                    tkda_zero(col);
                } else if (load_mode == 2u) {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) {
                        col[i] = (i < k_len && j0 < v_end)
                            ? __ldcs(state + base + u64(k_off + i) * u64(width))
                            : 0.0f;
                    }
                } else if (load_mode == 3u && load_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) col[i] = sm.cow[load_sl][i][tid];
                }
                prim::block_sync();
            } else {
                if (tid == 0u) {
                    u32 n_anc = 0u, cur = parents[r], stop = u32(sm.recon_stop[r]);
                    while (cur != stop && cur < r && n_anc < TKDA_MAX_NODES) {
                        sm.anc[n_anc++] = u8(cur);
                        cur = parents[cur];
                    }
                    sm.n_anc = n_anc;
                }
                if (save_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) sm.cow[save_sl][i][tid] = col[i];
                }
                if (load_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) col[i] = sm.cow[load_sl][i][tid];
                } else if (load_sl == 254u) {
                    tkda_zero(col);
                } else {
#pragma unroll
                    for (u32 i = 0u; i < 32u; i++) {
                        col[i] = (i < k_len && j0 < v_end)
                            ? __ldcs(state + base + u64(k_off + i) * u64(width))
                            : 0.0f;
                    }
                }
                prim::block_sync();
                for (u32 step = sm.n_anc; step > 0u; step--) {
                    float av, arate;
                    load_row_smem(u32(sm.anc[step - 1u]), av, arate);
                    prim::block_sync();
                    tkda_run(col, sm.g[kh_q], sm.k[kh_q], sm.q[kh_q], av, arate, key_width, k_len,
                             kh_q, v_sub, fast_math, sm);
                    if constexpr (TKDA_V_TILE == 8u) prim::block_sync();
                }
                load_row_smem(r, v_val, rate_val);
                prim::block_sync();
            }

            float out_v = tkda_run(col, sm.g[kh_q], sm.k[kh_q], sm.q[kh_q], v_val, rate_val,
                                   key_width, k_len, kh_q, v_sub, fast_math, sm);
            if (kh_q == 0u && j0 < v_end) {
                tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, out_v, o_bf);
            }
            if constexpr (TKDA_V_TILE == 8u) prim::block_sync();
        }

        if (store != 0u && loaded != 0u) {
#pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len && j0 < v_end) {
                __stcs(keep + base + u64(k_off + i) * u64(width), col[i]);
            }
        }
        prim::block_sync();
    }
}

#endif
