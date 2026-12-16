// Zero-spill CUDA tree-topology depthwise causal convolution kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TCONV_THREADS = 128u;
constexpr u32 TCONV_MIN_BLOCKS = 4u;
constexpr u32 TCONV_MAX_NODES = 64u;
constexpr u32 TCONV_MAX_HIST = 8u;

namespace {

TESSERA_FN float tc_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }

TESSERA_FN u16 tc_f2bf16(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

TESSERA_FN float tc_ld(const void* p, u64 idx, u32 bf16) {
    return bf16 ? tc_bf162f(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx];
}

TESSERA_FN void tc_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = tc_f2bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

}  // namespace

extern "C" __global__ __launch_bounds__(TCONV_THREADS, TCONV_MIN_BLOCKS) void tessera_tree_conv_rows(
    const void* x, const void* w, const u32* slots, const u32* positions, const u32* parents,
    const float* state, void* out, float* keep,
    u32 seqs, u32 rows, u32 max_rows, u32 width, u32 taps, u32 store_flags) {
    u32 tid = threadIdx.x;
    u32 c = blockIdx.x * TCONV_THREADS + tid;
    if (c >= width) return;
    u32 hist = taps - 1u;
    if (hist == 0u || hist > TCONV_MAX_HIST) return;
    u32 lim = (rows < max_rows) ? rows : max_rows;
    if (lim > TCONV_MAX_NODES) lim = TCONV_MAX_NODES;
    u32 store = store_flags & 1u, fast_math = (store_flags >> 1u) & 1u, mask = store_flags >> 8u;
    u32 x_bf = (mask >> 0u) & 1u, w_bf = (mask >> 1u) & 1u, o_bf = (mask >> 2u) & 1u;
    u64 w_base = u64(c) * u64(taps);

    // Bank-conflict-free shared staging prevents state aliasing and spills.
    __shared__ float s_hist[TCONV_MAX_HIST][TCONV_THREADS];

    for (u64 s64 = u64(blockIdx.y); s64 < u64(seqs); s64 += u64(gridDim.y)) {
        u32 s = u32(s64);
        u64 st_base = s64 * u64(hist) * u64(width) + u64(c);
        u64 active = 0ull;
        for (u32 r = 0u; r < lim; r++) {
            if (slots[r] != s) continue;
            u32 p = parents[r];
            if (p == 0xFFFFFFFFu || (p < r && ((active >> p) & 1ull) != 0ull)) {
                active |= (1ull << r);
            }
        }
        u32 last_r = 0xFFFFFFFFu;
        for (u32 r = 0u; r < lim; r++) {
            u32 r_slot = slots[r];
            if (r_slot != s) {
                if (s == 0u && r_slot >= seqs) {
                    tc_st(out, u64(r) * u64(width) + u64(c), 0.0f, o_bf);
                }
                continue;
            }
            if (((active >> r) & 1ull) == 0ull) {
                tc_st(out, u64(r) * u64(width) + u64(c), 0.0f, o_bf);
                continue;
            }
            u32 cur = r, in_tree = 1u, root_pos = 0u, live_off = 0u;
            for (u32 lag = 1u; lag <= hist; lag++) {
                float v = 0.0f;
                if (in_tree != 0u) {
                    u32 p = parents[cur];
                    if (p < cur) {
                        cur = p;
                        v = tc_ld(x, u64(cur) * u64(width) + u64(c), x_bf);
                    } else {
                        in_tree = 0u;
                        root_pos = positions[cur];
                    }
                }
                if (in_tree == 0u) {
                    live_off++;
                    if (root_pos != 0u) {
                        v = state[st_base + u64(hist - live_off) * u64(width)];
                    }
                }
                s_hist[hist - lag][tid] = v;
            }
            float sum = tc_ld(x, u64(r) * u64(width) + u64(c), x_bf) *
                tc_ld(w, w_base + hist, w_bf);
            for (u32 j = 0u; j < hist; j++) {
                float wj = tc_ld(w, w_base + j, w_bf);
                sum = fast_math ? fmaf(s_hist[j][tid], wj, sum)
                                : __fadd_rn(sum, __fmul_rn(s_hist[j][tid], wj));
            }
            tc_st(out, u64(r) * u64(width) + u64(c), sum, o_bf);
            last_r = r;
        }

        if (store != 0u && last_r != 0xFFFFFFFFu) {
            s_hist[hist - 1u][tid] = tc_ld(x, u64(last_r) * u64(width) + u64(c), x_bf);
            u32 cur = last_r, in_tree = 1u, root_pos = 0u, live_off = 0u;
            for (u32 lag = 1u; lag < hist; lag++) {
                float v = 0.0f;
                if (in_tree != 0u) {
                    u32 p = parents[cur];
                    if (p < cur) {
                        cur = p;
                        v = tc_ld(x, u64(cur) * u64(width) + u64(c), x_bf);
                    } else {
                        in_tree = 0u;
                        root_pos = positions[cur];
                    }
                }
                if (in_tree == 0u) {
                    live_off++;
                    if (root_pos != 0u) {
                        v = state[st_base + u64(hist - live_off) * u64(width)];
                    }
                }
                s_hist[hist - 1u - lag][tid] = v;
            }
            for (u32 k = 0u; k < hist; k++) {
                keep[st_base + u64(k) * u64(width)] = s_hist[k][tid];
            }
        }
    }
}

#endif
