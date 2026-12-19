constant uint TDH_MAX_NODES = 64u;
constant uint TDH_COW_SLOTS = 5u;
constant uint TDH_NONE = 255u;

#define TDH_KERNEL_ARGS                                                             \
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],       \
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],   \
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]], \
    device const uint *positions [[buffer(6)]],                                     \
    device const uint *parents [[buffer(7)]],                                       \
    device const float *state [[buffer(8)]], device uchar *out [[buffer(9)]],       \
    device float *keep [[buffer(10)]], constant float &scale [[buffer(11)]],        \
    constant uint &seqs [[buffer(12)]], constant uint &rows [[buffer(13)]],         \
    constant uint &max_rows [[buffer(14)]], constant uint &heads [[buffer(15)]],    \
    constant uint &kv_heads [[buffer(16)]], constant uint &key_width [[buffer(17)]],\
    constant uint &width [[buffer(18)]], constant uint &hh [[buffer(19)]],          \
    constant uint &flags [[buffer(20)]]

template <uint SGS>
struct TdhSmem {
    float4 cow[TDH_COW_SLOTS][SGS][32];
    ulong active;
    ulong zero_mask;
    uint n_anc;
    uchar save_sl[TDH_MAX_NODES];
    uchar load_mode[TDH_MAX_NODES];
    uchar load_sl[TDH_MAX_NODES];
    uchar recon_stop[TDH_MAX_NODES];
    uchar anc[TDH_MAX_NODES];
    uchar rem[TDH_MAX_NODES];
    uchar slot[TDH_MAX_NODES];
};

static inline float4 tdh_load4(device const uchar *p, ulong base, uint i_base, uint key_w, uint bf) {
    if (i_base + 4u <= key_w) {
        return slot_load4(p, base + ulong(i_base), bf);
    }
    if (i_base >= key_w) {
        return float4(0.0f);
    }
    float4 out = float4(0.0f);
    if (i_base + 0u < key_w) out.x = slot_load1(p, base + ulong(i_base + 0u), bf);
    if (i_base + 1u < key_w) out.y = slot_load1(p, base + ulong(i_base + 1u), bf);
    if (i_base + 2u < key_w) out.z = slot_load1(p, base + ulong(i_base + 2u), bf);
    if (i_base + 3u < key_w) out.w = slot_load1(p, base + ulong(i_base + 3u), bf);
    return out;
}

static inline float4 tdh_load_st(
    device const float *state, ulong st_base, uint i_base, uint key_w, uint width, uint j_col) {
    if (i_base >= key_w) return float4(0.0f);
    float4 s = float4(0.0f);
    if (i_base + 0u < key_w) s.x = state[st_base + ulong(i_base + 0u) * ulong(width) + ulong(j_col)];
    if (i_base + 1u < key_w) s.y = state[st_base + ulong(i_base + 1u) * ulong(width) + ulong(j_col)];
    if (i_base + 2u < key_w) s.z = state[st_base + ulong(i_base + 2u) * ulong(width) + ulong(j_col)];
    if (i_base + 3u < key_w) s.w = state[st_base + ulong(i_base + 3u) * ulong(width) + ulong(j_col)];
    return s;
}

static inline void tdh_store_st(
    device float *keep, ulong st_base, uint i_base, uint key_w, uint width, uint j_col, float4 s) {
    if (i_base >= key_w) return;
    if (i_base + 0u < key_w) keep[st_base + ulong(i_base + 0u) * ulong(width) + ulong(j_col)] = s.x;
    if (i_base + 1u < key_w) keep[st_base + ulong(i_base + 1u) * ulong(width) + ulong(j_col)] = s.y;
    if (i_base + 2u < key_w) keep[st_base + ulong(i_base + 2u) * ulong(width) + ulong(j_col)] = s.z;
    if (i_base + 3u < key_w) keep[st_base + ulong(i_base + 3u) * ulong(width) + ulong(j_col)] = s.w;
}

static inline float tdh_dot(float4 a, float4 b, uint key_w) {
    if (key_w >= 64u) {
        float p = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
        return simd_sum(p);
    }
    float acc = 0.0f;
    uint nl = (key_w + 3u) >> 2u;
    for (ushort l = 0u; l < ushort(nl); l++) {
        float4 al = simd_broadcast(a, l);
        float4 bl = simd_broadcast(b, l);
        uint base = uint(l) * 4u;
        if (base + 0u < key_w) acc = fma(al.x, bl.x, acc);
        if (base + 1u < key_w) acc = fma(al.y, bl.y, acc);
        if (base + 2u < key_w) acc = fma(al.z, bl.z, acc);
        if (base + 3u < key_w) acc = fma(al.w, bl.w, acc);
    }
    return acc;
}

static inline void tdh_hh_update(thread float4 &s, float4 k4, float v_in, float beta, uint key_w) {
    float chg = (v_in - tdh_dot(s, k4, key_w)) * beta;
    s = fma(k4, float4(chg), s);
}

static inline void tdh_step_hh(
    thread float4 &s,
    device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate,
    uint r, uint heads, uint kv_heads, uint h, uint kh,
    uint key_w, uint width, uint hh, uint i_base, uint j_col,
    uint vec_decay, uint io) {
    uint kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u;
    ulong row_h = ulong(r) * ulong(heads) + ulong(h);
    if (vec_decay != 0u) {
        float4 d4 = tdh_load4(decay, row_h * ulong(key_w), i_base, key_w, db);
        s *= exp(d4);
    } else {
        float fade = exp(slot_load1(decay, row_h, db));
        s *= fade;
    }
    ulong k_base = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(hh);
    ulong h_base = row_h * ulong(hh);
    if (hh == 3u) {
        float4 k0 = tdh_load4(k, (k_base + 0ull) * ulong(key_w), i_base, key_w, kb);
        float4 k1 = tdh_load4(k, (k_base + 1ull) * ulong(key_w), i_base, key_w, kb);
        float4 k2 = tdh_load4(k, (k_base + 2ull) * ulong(key_w), i_base, key_w, kb);
        float v0 = slot_load1(v, (h_base + 0ull) * ulong(width) + ulong(j_col), vb);
        float v1 = slot_load1(v, (h_base + 1ull) * ulong(width) + ulong(j_col), vb);
        float v2 = slot_load1(v, (h_base + 2ull) * ulong(width) + ulong(j_col), vb);
        float b0 = slot_load1(rate, h_base + 0ull, bb);
        float b1 = slot_load1(rate, h_base + 1ull, bb);
        float b2 = slot_load1(rate, h_base + 2ull, bb);
        tdh_hh_update(s, k0, v0, b0, key_w);
        tdh_hh_update(s, k1, v1, b1, key_w);
        tdh_hh_update(s, k2, v2, b2, key_w);
    } else {
        for (uint m = 0u; m < hh; m++) {
            float4 km = tdh_load4(k, (k_base + ulong(m)) * ulong(key_w), i_base, key_w, kb);
            float vm = slot_load1(v, (h_base + ulong(m)) * ulong(width) + ulong(j_col), vb);
            float bm = slot_load1(rate, h_base + ulong(m), bb);
            tdh_hh_update(s, km, vm, bm, key_w);
        }
    }
}

template <uint SGS>
static inline void tdh_plan_cow(
    device const uint *slots, device const uint *positions, device const uint *parents,
    uint s, uint seqs, uint lim, threadgroup TdhSmem<SGS> &sm) {
    ulong active = 0ull;
    ulong zero_mask = 0ull;
    for (uint r = 0u; r < lim; r++) {
        sm.rem[r] = 0u;
        sm.slot[r] = TDH_NONE;
        uint rs = slots[r];
        if (rs != s) {
            if (s == 0u && rs >= seqs) zero_mask |= (1ull << r);
            continue;
        }
        uint p = parents[r];
        if (p == 0xFFFFFFFFu) {
            active |= (1ull << r);
        } else if (p < r && ((active >> p) & 1ull) != 0ull) {
            active |= (1ull << r);
            sm.rem[p]++;
        } else {
            zero_mask |= (1ull << r);
        }
    }
    sm.active = active;
    sm.zero_mask = zero_mask;
    if (active == 0ull) return;

    uint free_mask = (1u << TDH_COW_SLOTS) - 1u;
    uint prev_node = 0xFFFFFFFFu;
    for (uint r = 0u; r < lim; r++) {
        if (((active >> r) & 1ull) == 0ull) continue;
        uint p = parents[r];
        uint save_sl = TDH_NONE;
        uint load_mode = 0u;
        uint load_sl = TDH_NONE;
        uint stop = TDH_NONE;
        if (p >= r) {
            if (prev_node != 0xFFFFFFFFu && sm.rem[prev_node] > 0u && sm.slot[prev_node] == TDH_NONE) {
                if (free_mask != 0u) {
                    save_sl = ctz(free_mask);
                    free_mask &= ~(1u << save_sl);
                    sm.slot[prev_node] = uchar(save_sl);
                }
            }
            load_mode = (positions[r] == 0u) ? 1u : 2u;
        } else if (p == prev_node) {
            if (sm.rem[p] > 1u && sm.slot[p] == TDH_NONE && free_mask != 0u) {
                save_sl = ctz(free_mask);
                free_mask &= ~(1u << save_sl);
                sm.slot[p] = uchar(save_sl);
            }
            sm.rem[p]--;
            load_mode = 0u;
        } else {
            if (prev_node != 0xFFFFFFFFu && sm.rem[prev_node] > 0u && sm.slot[prev_node] == TDH_NONE) {
                if (free_mask != 0u) {
                    save_sl = ctz(free_mask);
                    free_mask &= ~(1u << save_sl);
                    sm.slot[prev_node] = uchar(save_sl);
                }
            }
            load_sl = uint(sm.slot[p]);
            sm.rem[p]--;
            if (load_sl < TDH_COW_SLOTS) {
                load_mode = 3u;
                if (sm.rem[p] == 0u) {
                    free_mask |= (1u << load_sl);
                    sm.slot[p] = TDH_NONE;
                }
            } else {
                load_mode = 4u;
                uint cur = p;
                while (cur < lim) {
                    uint cs = uint(sm.slot[cur]);
                    if (cs < TDH_COW_SLOTS) {
                        load_sl = cs;
                        stop = cur;
                        break;
                    }
                    uint gp = parents[cur];
                    if (gp < cur) {
                        cur = gp;
                    } else {
                        load_sl = (positions[cur] == 0u) ? 254u : 255u;
                        stop = TDH_NONE;
                        break;
                    }
                }
            }
        }
        sm.save_sl[r] = uchar(save_sl);
        sm.load_mode[r] = uchar(load_mode);
        sm.load_sl[r] = uchar(load_sl);
        sm.recon_stop[r] = uchar(stop);
        prev_node = r;
    }
}

template <uint SGS>
static inline void tdh_tree_body(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate,
    device const uint *slots, device const uint *positions, device const uint *parents,
    device const float *state, device uchar *out, device float *keep,
    float scale, uint seqs, uint rows, uint max_rows, uint heads, uint kv_heads,
    uint key_width, uint width, uint hh, uint flags,
    uint2 tg, uint tid, threadgroup TdhSmem<SGS> &sm) {
    uint sh = tg.x;
    if (sh >= seqs * heads) return;
    uint lim = min(min(rows, max_rows), TDH_MAX_NODES);
    if (lim == 0u) return;

    uint s = sh / heads;
    uint h = sh % heads;
    uint kh = h / (heads / kv_heads);
    uint store = flags & 1u;
    uint skip_out = (flags >> 1u) & 1u;
    uint vec_decay = (flags >> 2u) & 1u;
    uint io = (flags >> 8u) & 63u;
    uint qb = io & 1u, ob = (io >> 5u) & 1u;

    if (tid == 0u) {
        tdh_plan_cow(slots, positions, parents, s, seqs, lim, sm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint j_col = tg.y * SGS + sg;
    bool active_j = (j_col < width);
    uint i_base = lane * 4u;

    ulong zm = sm.zero_mask;
    if (zm != 0ull && skip_out == 0u && active_j && lane == 0u) {
        while (zm != 0ull) {
            uint zr = uint(ctz(zm));
            zm &= zm - 1ull;
            slot_store1(out, (ulong(zr) * ulong(heads) + ulong(h)) * ulong(width) + ulong(j_col), 0.0f, ob);
        }
    }

    ulong active = sm.active;
    if (active == 0ull) return;

    ulong st_base = ulong(sh) * ulong(key_width) * ulong(width);
    float4 S = float4(0.0f);

    for (uint r = 0u; r < lim; r++) {
        if (((active >> r) & 1ull) == 0ull) continue;
        uint save_sl = uint(sm.save_sl[r]);
        uint load_mode = uint(sm.load_mode[r]);
        uint load_sl = uint(sm.load_sl[r]);

        if (active_j && save_sl < TDH_COW_SLOTS) {
            sm.cow[save_sl][sg][lane] = S;
        }
        if (load_mode == 1u) {
            S = float4(0.0f);
        } else if (load_mode == 2u) {
            if (active_j) S = tdh_load_st(state, st_base, i_base, key_width, width, j_col);
        } else if (load_mode == 3u) {
            if (active_j) S = sm.cow[load_sl][sg][lane];
        } else if (load_mode == 4u) {
            if (tid == 0u) {
                uint n_anc = 0u;
                uint cur = parents[r];
                uint stop = uint(sm.recon_stop[r]);
                while (cur != stop && cur < r && n_anc < TDH_MAX_NODES) {
                    sm.anc[n_anc++] = uchar(cur);
                    cur = parents[cur];
                }
                sm.n_anc = n_anc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_j) {
                if (load_sl < TDH_COW_SLOTS) {
                    S = sm.cow[load_sl][sg][lane];
                } else if (load_sl == 254u) {
                    S = float4(0.0f);
                } else {
                    S = tdh_load_st(state, st_base, i_base, key_width, width, j_col);
                }
                uint n_anc = sm.n_anc;
                for (uint st = n_anc; st > 0u; st--) {
                    uint ar = uint(sm.anc[st - 1u]);
                    tdh_step_hh(
                        S, k, v, decay, rate, ar, heads, kv_heads, h, kh,
                        key_width, width, hh, i_base, j_col, vec_decay, io);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_j) {
            tdh_step_hh(
                S, k, v, decay, rate, r, heads, kv_heads, h, kh,
                key_width, width, hh, i_base, j_col, vec_decay, io);
            if (skip_out == 0u) {
                ulong q_base = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(key_width);
                float4 q4 = tdh_load4(q, q_base, i_base, key_width, qb);
                float y = tdh_dot(S, q4, key_width) * scale;
                if (lane == 0u) {
                    slot_store1(
                        out, (ulong(r) * ulong(heads) + ulong(h)) * ulong(width) + ulong(j_col),
                        y, ob);
                }
            }
        }
    }

    if (store != 0u && active_j) {
        tdh_store_st(keep, st_base, i_base, key_width, width, j_col, S);
    }
}

#define TDH_ENTRY(NAME, SGS)                                                         \
kernel void NAME(                                                                    \
    TDH_KERNEL_ARGS,                                                                 \
    uint2 tg [[threadgroup_position_in_grid]],                                       \
    uint tid [[thread_index_in_threadgroup]]) {                                      \
    threadgroup TdhSmem<SGS> sm;                                                     \
    tdh_tree_body<SGS>(                                                              \
        q, k, v, decay, rate, slots, positions, parents, state, out, keep,           \
        scale, seqs, rows, max_rows, heads, kv_heads, key_width, width, hh, flags,   \
        tg, tid, sm);                                                                \
}

TDH_ENTRY(tdh_tree_sg4, 4u)
TDH_ENTRY(tdh_tree_sg8, 8u)
