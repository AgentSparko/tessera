#include <metal_stdlib>

using namespace metal;

static inline uint slot_first_row(
    device const uint *slots,
    uint s,
    uint rows,
    uint tid,
    uint threads,
    uint sg,
    uint lane,
    uint sgs,
    threadgroup uint *first_sg) {
    uint my_first = rows;
    for (uint r = tid; r < rows; r += threads) {
        if (slots[r] == s) {
            my_first = r;
            break;
        }
    }
    uint sg_first = simd_min(my_first);
    if (lane == 0u) first_sg[sg] = sg_first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cursor = rows;
    for (uint i = 0u; i < sgs; i++) cursor = min(cursor, first_sg[i]);
    return cursor;
}

static inline uint slot_collect_chunk(
    device const uint *slots,
    device const uint *positions,
    uint s,
    uint start,
    uint rows,
    uint limit,
    threadgroup uint *r_out,
    threadgroup uint *pos_out,
    threadgroup uint &next_out) {
    uint cnt = 0u;
    uint r = start;
    while (r < rows && cnt < limit) {
        if (slots[r] == s) {
            r_out[cnt] = r;
            pos_out[cnt] = positions[r];
            cnt++;
        }
        r++;
    }
    next_out = r;
    return cnt;
}

static inline uint slot_next_chunk(
    device const uint *slots,
    device const uint *positions,
    uint s,
    thread uint &cursor,
    uint rows,
    uint limit,
    uint tid,
    threadgroup uint *r_out,
    threadgroup uint *pos_out,
    threadgroup uint &cnt_out,
    threadgroup uint &next_out) {
    if (tid == 0u) {
        cnt_out = slot_collect_chunk(slots, positions, s, cursor, rows, limit, r_out, pos_out, next_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cursor = next_out;
    return cnt_out;
}

template <uint I_PER, typename V>
static inline void slot_load_state(
    device const float *state,
    ulong base,
    uint i_base,
    uint width,
    uint j_col,
    bool zero_init,
    thread V S[I_PER]) {
    if (zero_init) {
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) S[u] = V(0.0f);
    } else {
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            S[u] = *(device const V *)(state + base + ulong(i_base + u) * ulong(width) + ulong(j_col));
        }
    }
}

template <uint I_PER, typename V>
static inline void slot_store_state(
    device float *keep,
    ulong base,
    uint i_base,
    uint width,
    uint j_col,
    const thread V S[I_PER]) {
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) {
        *(device V *)(keep + base + ulong(i_base + u) * ulong(width) + ulong(j_col)) = S[u];
    }
}

struct SlotTile {
    uint s, h, kh, sg, lane, i_part, i_base, j_col, cursor;
    bool active_j;
    ulong state_base;
};

static inline bool slot_begin_tile(
    device const uint *slots, uint seqs, uint heads, uint kv_heads, uint width, uint rows,
    uint dk, uint i_per, uint i_shift, uint v_stride, uint v_tile_w,
    uint tg_x, uint tid, uint threads, threadgroup uint *first_sg, thread SlotTile &t) {
    uint j_tiles = (width + v_tile_w - 1u) / v_tile_w;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    t.s = sh / heads;
    t.h = sh % heads;
    if (t.s >= seqs || rows == 0u) return false;
    t.sg = tid >> 5u;
    t.lane = tid & 31u;
    t.cursor = slot_first_row(slots, t.s, rows, tid, threads, t.sg, t.lane, threads >> 5u, first_sg);
    if (t.cursor >= rows) return false;
    t.kh = t.h / (heads / kv_heads);
    t.i_part = t.lane >> i_shift;
    t.i_base = t.i_part * i_per;
    uint j_base = j_tile * v_tile_w + t.sg * 8u;
    t.j_col = j_base + (t.lane & ((1u << i_shift) - 1u)) * v_stride;
    t.active_j = ((i_shift == 2u) ? j_base : t.j_col) < width;
    t.state_base = ulong(sh) * ulong(dk) * ulong(width);
    return true;
}

#define SLOT_SCAN_LOOP(VEC, I_PER, CHUNK, TILE, STAGE_CALL, STEP_EXPR, STORE_OUT)                  \
    do {                                                                                           \
        VEC S[I_PER];                                                                              \
        VEC last_v = VEC(0.0f);                                                                    \
        bool loaded = false;                                                                       \
        uint prev = 0xFFFFFFFFu;                                                                   \
        while ((TILE).cursor < rows) {                                                             \
            uint cnt = slot_next_chunk(                                                            \
                slots, positions, (TILE).s, (TILE).cursor, rows, CHUNK, tid,                       \
                sm.r, sm.pos, sm.cnt, sm.next);                                                    \
            if (cnt == 0u) break;                                                                  \
            STAGE_CALL;                                                                            \
            if (!loaded) {                                                                         \
                loaded = true;                                                                     \
                if ((TILE).active_j) {                                                             \
                    slot_load_state<I_PER>(                                                        \
                        state, (TILE).state_base, (TILE).i_base, width, (TILE).j_col,              \
                        sm.pos[0] == 0u, S);                                                       \
                }                                                                                  \
            }                                                                                      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
            if ((TILE).active_j) {                                                                 \
                for (uint c = 0u; c < cnt; c++) {                                                  \
                    uint r = sm.r[c], pos = sm.pos[c];                                             \
                    if ((c > 0u || prev != 0xFFFFFFFFu) && pos == 0u && prev != 0u) {              \
                        slot_load_state<I_PER>(                                                    \
                            state, (TILE).state_base, (TILE).i_base, width, (TILE).j_col, true, S);\
                    }                                                                              \
                    ulong vo = ulong(r * heads + (TILE).h) * ulong(width) + ulong((TILE).j_col);   \
                    if (pos != prev) {                                                             \
                        last_v = (STEP_EXPR);                                                      \
                        prev = pos;                                                                \
                    }                                                                              \
                    if ((TILE).i_part == 0u) { STORE_OUT; }                                        \
                }                                                                                  \
            }                                                                                      \
            if ((TILE).cursor < rows) threadgroup_barrier(mem_flags::mem_threadgroup);             \
        }                                                                                          \
        if (write_keep && loaded && (TILE).active_j) {                                             \
            slot_store_state<I_PER>(                                                               \
                keep, (TILE).state_base, (TILE).i_base, width, (TILE).j_col, S);                   \
        }                                                                                          \
    } while (false)
