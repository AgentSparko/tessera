// Native Metal Mamba-2 selective state-space decode and scan kernels.

#include <metal_stdlib>

using namespace metal;

constant uint MSM_CHUNK = 8u;

template <uint J_LANES, typename V>
static inline V msm_part_sum(V x) {
    if constexpr (J_LANES <= 4u) x += simd_shuffle_xor(x, ushort(4u));
    if constexpr (J_LANES <= 8u) x += simd_shuffle_xor(x, ushort(8u));
    if constexpr (J_LANES <= 16u) x += simd_shuffle_xor(x, ushort(16u));
    return x;
}

template <uint DK, uint CHUNK>
struct alignas(16) MsmSmem {
    float b[CHUNK][DK];
    float c[CHUNK][DK];
    float fade[CHUNK];
    float step_dt[CHUNK];
    uint r[CHUNK];
    uint pos[CHUNK];
    uint first_sg[4];
    uint cnt;
    uint next;
    uint pad[2];
};

static_assert(sizeof(MsmSmem<128u, 8u>) == 8352u, "msm128 tg bytes");
static_assert(sizeof(MsmSmem<64u, 8u>) == 4256u, "msm64 tg bytes");

template <uint I_PER, typename V>
static inline void msm_zero_state(thread V st[I_PER]) {
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) st[u] = V(0.0f);
}

template <uint I_PER, typename V>
static inline void msm_load_state(
    thread V st[I_PER], device const float *base, uint head_dim) {
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) {
        st[u] = *(device const V *)(base + ulong(u) * ulong(head_dim));
    }
}

template <uint I_PER, typename V>
static inline void msm_store_state(
    const thread V st[I_PER], device float *base, uint head_dim) {
    #pragma unroll
    for (uint u = 0u; u < I_PER; u++) {
        *(device V *)(base + ulong(u) * ulong(head_dim)) = st[u];
    }
}

template <uint I_PER, typename V>
static inline V msm_step(
    thread V st[I_PER],
    threadgroup const float *br,
    threadgroup const float *cr,
    V xin,
    float fade,
    float step_dt) {
    V dx = xin * step_dt;
    V o0 = V(0.0f);
    V o1 = V(0.0f);
    #pragma unroll
    for (uint g = 0u; g < I_PER; g += 4u) {
        float4 bv = *(threadgroup const float4 *)(br + g);
        float4 cv = *(threadgroup const float4 *)(cr + g);
        st[g] = fma(V(bv.x), dx, st[g] * fade);
        st[g + 1u] = fma(V(bv.y), dx, st[g + 1u] * fade);
        st[g + 2u] = fma(V(bv.z), dx, st[g + 2u] * fade);
        st[g + 3u] = fma(V(bv.w), dx, st[g + 3u] * fade);
        o0 = fma(st[g], V(cv.x), fma(st[g + 1u], V(cv.y), o0));
        o1 = fma(st[g + 2u], V(cv.z), fma(st[g + 3u], V(cv.w), o1));
    }
    return msm_part_sum<4u>(o0 + o1);
}

#define MSM_PARAMS                                                          \
    device const float *x [[buffer(0)]],                                    \
    device const float *b [[buffer(1)]],                                    \
    device const float *c [[buffer(2)]],                                    \
    device const float *decay [[buffer(3)]],                                \
    device const float *dt [[buffer(4)]],                                   \
    device const uint *slots [[buffer(5)]],                                 \
    device const uint *positions [[buffer(6)]],                             \
    device const float *state [[buffer(7)]],                                \
    device float *out [[buffer(8)]],                                        \
    device float *keep [[buffer(9)]],                                       \
    constant uint &seqs [[buffer(10)]],                                     \
    constant uint &heads [[buffer(11)]],                                    \
    constant uint &groups [[buffer(12)]],                                   \
    constant uint &head_dim [[buffer(13)]],                                 \
    constant uint &rows [[buffer(14)]],                                     \
    constant uint &write_keep [[buffer(15)]],                               \
    uint tg_x [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]]

// Streaming single-row SSM decode with zero threadgroup memory.
#define MSM_ONE_KERNEL(NAME, ONE_SHIFT)                                     \
    kernel void NAME(MSM_PARAMS) {                                          \
        if (rows == 0u) return;                                             \
        constexpr uint I_PARTS = 1u << (ONE_SHIFT);                         \
        constexpr uint J_LANES = 32u / I_PARTS;                             \
        constexpr uint TILE_W = J_LANES * 4u;                               \
        constexpr uint I_PER = 128u / I_PARTS;                              \
        uint j_tiles = (head_dim + TILE_W - 1u) / TILE_W;                   \
        uint j_tile = tg_x % j_tiles;                                       \
        uint h = tg_x / j_tiles;                                            \
        uint s = slots[0];                                                  \
        if (h >= heads || s >= seqs) return;                                \
        uint lane = tid & 31u;                                              \
        uint j_sub = lane & (J_LANES - 1u);                                 \
        uint i_part = lane / J_LANES;                                       \
        uint i_base = i_part * I_PER;                                       \
        uint j_col = j_tile * TILE_W + j_sub * 4u;                          \
        bool active = (j_col < head_dim);                                   \
        uint grp = h / (heads / groups);                                    \
        ulong vo = ulong(h) * ulong(head_dim) + ulong(j_col);               \
        ulong bc_off = ulong(grp) * 128ull + ulong(i_base);                 \
        ulong st_off = (ulong(s * heads + h) * 128ull + ulong(i_base)) *    \
            ulong(head_dim) + ulong(j_col);                                 \
        ulong stride = ulong(head_dim);                                     \
        float fade = exp(decay[h]);                                         \
        float step_dt = dt[h];                                              \
        float4 dx = active ? (*(device const float4 *)(x + vo) * step_dt)   \
                           : float4(0.0f);                                  \
        bool fresh = (positions[0] == 0u);                                  \
        float4 o0 = float4(0.0f);                                           \
        float4 o1 = float4(0.0f);                                           \
        if (active) {                                                       \
            for (uint g = 0u; g < I_PER; g += 4u) {                         \
                float4 bv = *(device const float4 *)(b + bc_off + g);       \
                float4 cv = *(device const float4 *)(c + bc_off + g);       \
                device const float *sp = state + st_off + ulong(g) * stride; \
                float4 s0 = fresh ? float4(0.0f) : *(device const float4 *)(sp); \
                float4 s1 = fresh ? float4(0.0f) : *(device const float4 *)(sp + stride); \
                float4 s2 = fresh ? float4(0.0f) : *(device const float4 *)(sp + 2ull * stride); \
                float4 s3 = fresh ? float4(0.0f) : *(device const float4 *)(sp + 3ull * stride); \
                s0 = fma(float4(bv.x), dx, s0 * fade);                      \
                s1 = fma(float4(bv.y), dx, s1 * fade);                      \
                s2 = fma(float4(bv.z), dx, s2 * fade);                      \
                s3 = fma(float4(bv.w), dx, s3 * fade);                      \
                o0 = fma(s0, float4(cv.x), fma(s1, float4(cv.y), o0));      \
                o1 = fma(s2, float4(cv.z), fma(s3, float4(cv.w), o1));      \
                if (write_keep != 0u) {                                     \
                    device float *kp = keep + st_off + ulong(g) * stride;   \
                    *(device float4 *)(kp) = s0;                            \
                    *(device float4 *)(kp + stride) = s1;                   \
                    *(device float4 *)(kp + 2ull * stride) = s2;            \
                    *(device float4 *)(kp + 3ull * stride) = s3;            \
                }                                                           \
            }                                                               \
        }                                                                   \
        float4 y = msm_part_sum<J_LANES>(o0 + o1);                          \
        if (active && i_part == 0u) *(device float4 *)(out + vo) = y;       \
    }

template <uint DK, uint VEC, typename V>
static inline void msm_scan_body(
    device const float *x,
    device const float *b,
    device const float *c,
    device const float *decay,
    device const float *dt,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device float *out,
    device float *keep,
    uint seqs,
    uint heads,
    uint groups,
    uint head_dim,
    uint rows,
    uint write_keep,
    uint tg_x,
    uint tid,
    threadgroup MsmSmem<DK, MSM_CHUNK> &sm) {
    if (rows == 0u) return;
    constexpr uint I_PER = DK / 8u;
    constexpr uint TILE_W = VEC * 16u;
    constexpr uint DK4 = DK / 4u;

    uint j_tiles = (head_dim + TILE_W - 1u) / TILE_W;
    uint j_tile = tg_x % j_tiles;
    uint sh = tg_x / j_tiles;
    uint s = sh / heads;
    uint h = sh % heads;
    if (s >= seqs) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hit = rows;
    for (uint r = tid; r < rows; r += MSM_SCAN_THREADS) {
        if (slots[r] == s) {
            hit = r;
            break;
        }
    }
    uint sg_min = simd_min(hit);
    if (lane == 0u) sm.first_sg[sg] = sg_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cursor = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
    if (cursor >= rows) return;

    uint grp = h / (heads / groups);
    uint j_sub = lane & 3u;
    uint i_part = lane >> 2u;
    uint i_base = i_part * I_PER;
    uint j_base = j_tile * TILE_W + sg * (VEC * 4u);
    uint j_col = j_base + j_sub * VEC;
    bool active = (j_base < head_dim);
    ulong st_off = (ulong(sh) * ulong(DK) + ulong(i_base)) * ulong(head_dim) + ulong(j_col);

    V st[I_PER];
    bool loaded = false;
    uint prev = 0xFFFFFFFFu;
    V last = V(0.0f);

    while (cursor < rows) {
        if (tid == 0u) {
            uint cnt = 0u;
            uint r = cursor;
            while (r < rows && cnt < MSM_CHUNK) {
                if (slots[r] == s) {
                    sm.r[cnt] = r;
                    sm.pos[cnt] = positions[r];
                    cnt++;
                }
                r++;
            }
            sm.cnt = cnt;
            sm.next = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        if (tid < cnt) {
            ulong rh = ulong(sm.r[tid]) * ulong(heads) + ulong(h);
            sm.fade[tid] = exp(decay[rh]);
            sm.step_dt[tid] = dt[rh];
        }
        if (lane < DK4) {
            uint col = lane << 2u;
            for (uint k = sg; k < cnt; k += 4u) {
                ulong bc_off = ulong(sm.r[k] * groups + grp) * ulong(DK) + ulong(col);
                *(threadgroup float4 *)(&sm.b[k][col]) = *(device const float4 *)(b + bc_off);
                *(threadgroup float4 *)(&sm.c[k][col]) = *(device const float4 *)(c + bc_off);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active) {
                if (sm.pos[0] == 0u) msm_zero_state<I_PER>(st);
                else msm_load_state<I_PER>(st, state + st_off, head_dim);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0u; k < cnt; k++) {
                uint pos = sm.pos[k];
                if (pos == 0u && prev != 0xFFFFFFFFu && prev != 0u) msm_zero_state<I_PER>(st);
                ulong vo = ulong(sm.r[k] * heads + h) * ulong(head_dim) + ulong(j_col);
                if (pos != prev) {
                    V xin = *(device const V *)(x + vo);
                    last = msm_step<I_PER>(
                        st, &sm.b[k][i_base], &sm.c[k][i_base], xin, sm.fade[k], sm.step_dt[k]);
                    prev = pos;
                }
                if (i_part == 0u) *(device V *)(out + vo) = last;
            }
        }
        if (cursor < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_keep != 0u && loaded && active) msm_store_state<I_PER>(st, keep + st_off, head_dim);
}

#define MSM_SCAN_KERNEL(NAME, DK, VEC, VTYPE)                               \
    kernel void NAME(MSM_PARAMS) {                                          \
        threadgroup MsmSmem<DK, MSM_CHUNK> sm;                              \
        msm_scan_body<DK, VEC, VTYPE>(                                      \
            x, b, c, decay, dt, slots, positions, state, out, keep,         \
            seqs, heads, groups, head_dim, rows, write_keep, tg_x, tid, sm); \
    }

MSM_ONE_KERNEL(msm_one128_s1, 1u)
MSM_ONE_KERNEL(msm_one128_s2, 2u)
MSM_ONE_KERNEL(msm_one128_s3, 3u)
MSM_SCAN_KERNEL(msm_dec128, 128u, 4u, float4)
MSM_SCAN_KERNEL(msm_scan128, 128u, 2u, float2)
MSM_SCAN_KERNEL(msm_scan64, 64u, 2u, float2)
