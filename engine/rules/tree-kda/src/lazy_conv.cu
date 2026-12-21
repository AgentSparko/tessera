// Single-pass lazy conv commit and peek CUDA kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef LCONV_THREADS
#define LCONV_THREADS 32u
#endif
#ifndef LCONV_MIN_BLOCKS
#define LCONV_MIN_BLOCKS 8u
#endif

namespace {

constexpr u32 LCONV_MAX_M = 32u;

TESSERA_FN float4 lc_zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN float4 lc_ld_f4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void lc_st_f4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

TESSERA_FN float lc_bf16_low(u32 bits) { return prim::from_bf16(static_cast<u16>(bits)); }
TESSERA_FN float lc_bf16_high(u32 bits) { return prim::from_bf16(static_cast<u16>(bits >> 16u)); }

template <bool IO_BF16>
TESSERA_FN float4 lc_ld_io4(const void* p, u64 off) {
    if constexpr (!IO_BF16) return lc_ld_f4(static_cast<const float*>(p) + off);
    const uint2* src = reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
    uint2 raw = src[0];
    return make_float4(lc_bf16_low(raw.x), lc_bf16_high(raw.x),
                       lc_bf16_low(raw.y), lc_bf16_high(raw.y));
}

template <bool IO_BF16>
TESSERA_FN void lc_st_io4(void* p, u64 off, float4 v) {
    if constexpr (!IO_BF16) {
        lc_st_f4(static_cast<float*>(p) + off, v);
    } else {
        uint2* dst = reinterpret_cast<uint2*>(static_cast<u16*>(p) + off);
        dst[0] = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    }
}

TESSERA_FN float lc_dot4_bf16(u32 lo_p, u32 hi_p, float h0, float h1, float h2, float cur) {
    float t0 = __uint_as_float(lo_p << 16u), t1 = __uint_as_float(lo_p & 0xffff0000u);
    float t2 = __uint_as_float(hi_p << 16u), t3 = __uint_as_float(hi_p & 0xffff0000u);
    return fmaf(cur, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
}

template <bool W_BF16>
struct LcTap4;

TESSERA_FN float lc_dot4_f32(float4 t, float h0, float h1, float h2, float cur) {
    return fmaf(cur, t.w, fmaf(h2, t.z, fmaf(h1, t.y, h0 * t.x)));
}

template <>
struct LcTap4<true> {
    uint4 q[2];
    TESSERA_FN void load(const u8* w, u64 c) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + (c << 3u));
        q[0] = wp[0];
        q[1] = wp[1];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        float4 out;
        out.x = lc_dot4_bf16(q[0].x, q[0].y, h0.x, h1.x, h2.x, cur.x);
        out.y = lc_dot4_bf16(q[0].z, q[0].w, h0.y, h1.y, h2.y, cur.y);
        out.z = lc_dot4_bf16(q[1].x, q[1].y, h0.z, h1.z, h2.z, cur.z);
        out.w = lc_dot4_bf16(q[1].z, q[1].w, h0.w, h1.w, h2.w, cur.w);
        return out;
    }
};

template <>
struct LcTap4<false> {
    float4 t[4];
    TESSERA_FN void load(const u8* w, u64 c) {
        const float4* wp = reinterpret_cast<const float4*>(w) + c;
        t[0] = wp[0];
        t[1] = wp[1];
        t[2] = wp[2];
        t[3] = wp[3];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        return make_float4(
            lc_dot4_f32(t[0], h0.x, h1.x, h2.x, cur.x),
            lc_dot4_f32(t[1], h0.y, h1.y, h2.y, cur.y),
            lc_dot4_f32(t[2], h0.z, h1.z, h2.z, cur.z),
            lc_dot4_f32(t[3], h0.w, h1.w, h2.w, cur.w));
    }
};

TESSERA_FN float lc_silu(float v) { return v / (1.0f + expf(-v)); }

template <bool POST_RMS>
TESSERA_FN float4 lc_post(float4 s, float eps, float scale, u32 rms_dim) {
    float4 y = make_float4(lc_silu(s.x), lc_silu(s.y), lc_silu(s.z), lc_silu(s.w));
    if constexpr (!POST_RMS) return y;
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    for (u32 off = rms_dim >> 3u; off > 0u; off >>= 1u) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, int(off));
    }
    float inv = rsqrtf(ss / float(rms_dim) + eps);
    return make_float4(
        __fmul_rn(__fmul_rn(y.x, inv), scale), __fmul_rn(__fmul_rn(y.y, inv), scale),
        __fmul_rn(__fmul_rn(y.z, inv), scale), __fmul_rn(__fmul_rn(y.w, inv), scale));
}

template <bool W_BF16, bool POST_RMS, bool IO_BF16, bool FLUSH_ONLY>
TESSERA_FN void lconv_run(
    const void* x, const u8* w, const u32* slots, const u32* positions, const u32* parents,
    const void* prev_x, const u32* prev_slots, const u32* prev_pos, const u32* prev_parents,
    const u32* prev_acc_idx, u32 prev_rows, u32 k_acc,
    const float* state, void* out, float* keep,
    float eps, float scale, u32 rows_peek, u32 seqs, u32 width, u32 rms_dim) {
    if (blockDim.x != LCONV_THREADS || blockDim.y != 1u || blockDim.z != 1u) return;
    if (seqs == 0u || width == 0u || (width & 3u) != 0u) return;
    if constexpr (POST_RMS) {
        if (rms_dim < 4u || rms_dim > 128u || (rms_dim & (rms_dim - 1u)) != 0u ||
            (width % rms_dim) != 0u) {
            return;
        }
    }
    if (k_acc > LCONV_MAX_M) return;
    u32 lim = FLUSH_ONLY ? 0u : rows_peek;
    if (lim > LCONV_MAX_M) return;
    if (k_acc == 0u && lim == 0u) return;
    u64 io_align = IO_BF16 ? 7ull : 15ull;
    if (state == nullptr || (reinterpret_cast<u64>(state) & 15ull) != 0ull) return;
    if (keep != nullptr && (reinterpret_cast<u64>(keep) & 15ull) != 0ull) return;
    u32 s = blockIdx.y;
    if (s >= seqs) return;
    if (k_acc > 0u) {
        if (prev_rows == 0u || prev_rows > LCONV_MAX_M || prev_x == nullptr ||
            prev_slots == nullptr || prev_pos == nullptr || prev_parents == nullptr ||
            prev_acc_idx == nullptr || (reinterpret_cast<u64>(prev_x) & io_align) != 0ull) {
            return;
        }
        bool seen = false;
        u32 last_idx = 0xFFFFFFFFu;
        for (u32 i = 0u; i < k_acc; i++) {
            u32 idx = prev_acc_idx[i];
            if (idx >= prev_rows || prev_slots[idx] >= seqs) return;
            if (prev_slots[idx] != s) continue;
            u32 par = prev_parents[idx];
            if (!seen) {
                if (par != 0xFFFFFFFFu) return;
            } else if (par != last_idx || par >= idx) {
                return;
            }
            last_idx = idx;
            seen = true;
        }
    }
    if (lim > 0u) {
        if (x == nullptr || w == nullptr || slots == nullptr || positions == nullptr ||
            out == nullptr || (reinterpret_cast<u64>(x) & io_align) != 0ull ||
            (reinterpret_cast<u64>(out) & io_align) != 0ull ||
            (reinterpret_cast<u64>(w) & 15ull) != 0ull) {
            return;
        }
    }

    u64 c = (u64(blockIdx.x) * u64(LCONV_THREADS) + u64(threadIdx.x)) << 2ull;
    bool on = c < u64(width);

    u64 st_base = u64(s) * 3ull * u64(width) + c;
    float4 h0 = lc_zero4(), h1 = lc_zero4(), h2 = lc_zero4();
    if (on) {
        h0 = lc_ld_f4(state + st_base);
        h1 = lc_ld_f4(state + st_base + u64(width));
        h2 = lc_ld_f4(state + st_base + 2ull * u64(width));
    }

    // Apply rooted per-slot accepts, duplicate before reset.
    if (k_acc > 0u) {
        u32 last_p = 0xFFFFFFFFu;
        bool committed = false;
        for (u32 i = 0u; i < k_acc; i++) {
            u32 idx = prev_acc_idx[i];
            if (prev_slots[idx] != s) continue;
            u32 po = prev_pos[idx];
            if (committed && po == last_p) continue;
            if (po == 0u) h0 = h1 = h2 = lc_zero4();
            float4 cur = on ? lc_ld_io4<IO_BF16>(prev_x, u64(idx) * u64(width) + c) : lc_zero4();
            h0 = h1;
            h1 = h2;
            h2 = cur;
            last_p = po;
            committed = true;
        }
        if (committed && on && keep != nullptr) {
            lc_st_f4(keep + st_base, h0);
            lc_st_f4(keep + st_base + u64(width), h1);
            lc_st_f4(keep + st_base + 2ull * u64(width), h2);
        }
    }

    if constexpr (FLUSH_ONLY) return;
    if (lim == 0u) return;

    // Build active bitmask for step N tree or linear peek.
    u32 active = 0u;
    for (u32 r = 0u; r < lim; r++) {
        if (slots[r] != s) continue;
        u32 p = (parents != nullptr) ? parents[r] : (r > 0u ? r - 1u : 0xFFFFFFFFu);
        if (p == 0xFFFFFFFFu || (p < r && ((active >> p) & 1u) != 0u)) active |= (1u << r);
    }

    LcTap4<W_BF16> taps4;
    if (on) taps4.load(w, c);

    // Evaluate step N conv+SiLU+RMS directly from committed registers.
    for (u32 r = 0u; r < lim; r++) {
        u32 r_slot = slots[r];
        if (r_slot != s) {
            if (s == 0u && r_slot >= seqs && on) {
                lc_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, lc_zero4());
            }
            continue;
        }
        if (((active >> r) & 1u) == 0u) {
            if (on) lc_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, lc_zero4());
            continue;
        }
        // Collapse duplicate position onto its canonical ancestor.
        u32 cur = r;
        while (true) {
            u32 p = (parents != nullptr) ? parents[cur] : (cur > 0u ? cur - 1u : 0xFFFFFFFFu);
            if (p < cur && positions[cur] == positions[p]) cur = p;
            else break;
        }
        float4 cur_x = on ? lc_ld_io4<IO_BF16>(x, u64(cur) * u64(width) + c) : lc_zero4();
        float4 lag[3] = {lc_zero4(), lc_zero4(), lc_zero4()};
        u32 walk = cur, in_tree = 1u, root_pos = positions[cur], live_off = 0u;
        if (root_pos == 0u) in_tree = 0u;
        for (u32 k = 0u; k < 3u; k++) {
            float4 v = lc_zero4();
            if (in_tree != 0u) {
                u32 p = (parents != nullptr) ? parents[walk] : (walk > 0u ? walk - 1u : 0xFFFFFFFFu);
                if (p < walk) {
                    walk = p;
                    while (true) {
                        u32 gp = (parents != nullptr) ? parents[walk]
                                                      : (walk > 0u ? walk - 1u : 0xFFFFFFFFu);
                        if (gp < walk && positions[walk] == positions[gp]) walk = gp;
                        else break;
                    }
                    if (on) v = lc_ld_io4<IO_BF16>(x, u64(walk) * u64(width) + c);
                    if (positions[walk] == 0u) {
                        in_tree = 0u;
                        root_pos = 0u;
                    }
                } else {
                    in_tree = 0u;
                    root_pos = positions[walk];
                }
            }
            if (in_tree == 0u && root_pos != 0u) {
                if (live_off == 0u) v = h2;
                else if (live_off == 1u) v = h1;
                else if (live_off == 2u) v = h0;
                live_off++;
            }
            lag[2u - k] = v;
        }
        float4 sum = on ? taps4.sum(lag[0], lag[1], lag[2], cur_x) : lc_zero4();
        float4 y = lc_post<POST_RMS>(sum, eps, scale, rms_dim);
        if (on) lc_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, y);
    }
}

}  // namespace

#define LCONV_ENTRY(NAME, W_BF16, POST_RMS, IO_BF16, FLUSH_ONLY)                                 \
extern "C" __global__ __launch_bounds__(LCONV_THREADS, LCONV_MIN_BLOCKS) void NAME(              \
    const void* x, const u8* w, const u32* slots, const u32* positions, const u32* parents,      \
    const void* prev_x, const u32* prev_slots, const u32* prev_pos, const u32* prev_parents,     \
    const u32* prev_acc_idx, u32 prev_rows, u32 k_acc,                                           \
    const float* state, void* out, float* keep,                                                  \
    float eps, float scale, u32 rows_peek, u32 seqs, u32 width, u32 rms_dim) {                   \
    lconv_run<W_BF16, POST_RMS, IO_BF16, FLUSH_ONLY>(                                            \
        x, w, slots, positions, parents, prev_x, prev_slots, prev_pos, prev_parents,             \
        prev_acc_idx, prev_rows, k_acc, state, out, keep, eps, scale, rows_peek, seqs, width,    \
        rms_dim);                                                                                \
}

LCONV_ENTRY(cuda_conv_lazy_128, false, false, false, false)
LCONV_ENTRY(cuda_conv_lazy_128_bf16, true, false, true, false)
LCONV_ENTRY(cuda_conv_lazy_128_rms, false, true, false, false)
LCONV_ENTRY(cuda_conv_lazy_128_rms_bf16, true, true, true, false)
LCONV_ENTRY(cuda_conv_lazy_128_flush, false, false, false, true)
LCONV_ENTRY(cuda_conv_lazy_128_flush_bf16, false, false, true, true)

#undef LCONV_ENTRY

#endif
