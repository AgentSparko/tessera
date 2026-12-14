// CUDA kernels for DeepSeek-V4.1 Op::PoolKv and Op::CacheComp.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "../mla_common.cuh"

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DS_POOL_THREADS = 128u;

TESSERA_FN float ds_ld_f(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    if (fmt == 2u) {
        return mma::e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void ds_st_f(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) {
        static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else if (fmt == 2u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        u16 q;
        asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %1; mov.b16 %0, t;}" : "=h"(q) : "f"(v));
        static_cast<u8*>(p)[idx] = u8(q & 0xFFu);
#else
        static_cast<u8*>(p)[idx] = prim::to_e4m3(v);
#endif
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN u8 ds_e2m1(float v) {
    float a = fabsf(v);
    u32 m = u32(a > 0.25f) + u32(a >= 0.75f) + u32(a > 1.25f) + u32(a >= 1.75f)
          + u32(a > 2.5f) + u32(a >= 3.5f) + u32(a > 5.0f);
    return u8(m | ((v < 0.0f && m != 0u) ? 8u : 0u));
}

TESSERA_FN u8 ds_to_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u16 q;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %1; mov.b16 %0, t;}" : "=h"(q) : "f"(v));
    return u8(q & 0xFFu);
#else
    return prim::to_e4m3(v);
#endif
}

TESSERA_FN float ds_block_sum128(float v, float s_sum[4], u32 tid) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31u) == 0u) s_sum[tid >> 5u] = v;
    prim::block_sync();
    return s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
}

TESSERA_FN int ds_find_partner(
    const u32* slots, const u32* positions, u32 s, u32 r, u32 base_p, u32 want) {
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] != s) continue;
        u32 pj = positions[j];
        if (pj == want) return j;
        if (pj < base_p) break;
    }
    return -1;
}

}  // namespace

// Modes: 0 serial, 1 parallel, 2 commit, 3 forward.
extern "C" __global__ __launch_bounds__(DS_POOL_THREADS) void tessera_ds41_pool_kv(
    const void* kv, const void* gate, const void* norm,
    const u32* slots, const u32* positions,
    const float* state_in, float* state_out, void* out,
    u32 mode, u32 seqs, u32 rows, u32 ratio, u32 dim, float eps,
    u32 val_fmt, u32 norm_fmt, u32 out_fmt) {
    u32 tid = threadIdx.x;
    __shared__ float s_sum[4];
    u64 st_elems = u64(2u * ratio) * u64(dim);

    if (mode == 3u) {
        u32 g = blockIdx.x;
        if (g >= seqs * rows) return;
        u32 s = g / rows, p = g % rows;
        u64 ob = u64(g) * u64(dim);
        if ((p + 1u) % ratio != 0u) {
            for (u32 d = tid; d < dim; d += DS_POOL_THREADS) ds_st_f(out, ob + d, 0.0f, out_fmt);
            return;
        }
        u64 p0 = (u64(s) * u64(rows) + u64(p + 1u - ratio)) * u64(dim);
        float lsq = 0.0f;
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float mg = attn_neg_inf(), sw = 0.0f, acc = 0.0f;
            for (u32 k = 0u; k < ratio; k++) {
                float gv = ds_ld_f(gate, p0 + u64(k) * dim + d, val_fmt);
                float kv_v = ds_ld_f(kv, p0 + u64(k) * dim + d, val_fmt);
                float mn = fmaxf(mg, gv);
                float corr = (mg == attn_neg_inf()) ? 0.0f : expf(mg - mn);
                float e = expf(gv - mn);
                sw = sw * corr + e;
                acc = acc * corr + e * kv_v;
                mg = mn;
            }
            float pooled = acc / sw;
            ds_st_f(out, ob + d, pooled, out_fmt);
            lsq += pooled * pooled;
        }
        float inv = rsqrtf(ds_block_sum128(lsq, s_sum, tid) / float(dim) + eps);
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float v = ds_ld_f(out, ob + d, out_fmt) * inv * ds_ld_f(norm, d, norm_fmt);
            ds_st_f(out, ob + d, v, out_fmt);
        }
        return;
    }

    if (mode == 1u) {
        u32 r = blockIdx.x;
        if (r >= rows) return;
        u32 s = slots[r], p = positions[r];
        u64 ob = u64(r) * u64(dim);
        if (s >= seqs || (p + 1u) % ratio != 0u) {
            for (u32 d = tid; d < dim; d += DS_POOL_THREADS) ds_st_f(out, ob + d, 0.0f, out_fmt);
            return;
        }
        u32 base_p = p + 1u - ratio;
        bool contig = (r + 1u >= ratio) && (slots[r + 1u - ratio] == s)
                    && (positions[r + 1u - ratio] == base_p);
        __shared__ int s_idx[8];
        if (!contig && tid < ratio && tid < 8u) {
            s_idx[tid] = (tid + 1u == ratio) ? int(r)
                       : ds_find_partner(slots, positions, s, r, base_p, base_p + tid);
        }
        if (!contig) prim::block_sync();
        u64 sb = u64(s) * st_elems;
        float lsq = 0.0f;
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float mg = attn_neg_inf(), sw = 0.0f, acc = 0.0f;
            for (u32 k = 0u; k < ratio; k++) {
                float kv_v, gv;
                int rk = contig ? int(r + 1u - ratio + k)
                       : (k < 8u ? s_idx[k] : ds_find_partner(slots, positions, s, r, base_p, base_p + k));
                if (rk >= 0) {
                    u64 so = u64(rk) * u64(dim) + d;
                    kv_v = ds_ld_f(kv, so, val_fmt);
                    gv = ds_ld_f(gate, so, val_fmt);
                } else {
                    kv_v = state_in[sb + u64(k) * dim + d];
                    gv = state_in[sb + u64(ratio + k) * dim + d];
                }
                float mn = fmaxf(mg, gv);
                float corr = (mg == attn_neg_inf()) ? 0.0f : expf(mg - mn);
                float e = expf(gv - mn);
                sw = sw * corr + e;
                acc = acc * corr + e * kv_v;
                mg = mn;
            }
            float pooled = acc / sw;
            ds_st_f(out, ob + d, pooled, out_fmt);
            lsq += pooled * pooled;
        }
        float inv = rsqrtf(ds_block_sum128(lsq, s_sum, tid) / float(dim) + eps);
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float v = ds_ld_f(out, ob + d, out_fmt) * inv * ds_ld_f(norm, d, norm_fmt);
            ds_st_f(out, ob + d, v, out_fmt);
        }
        return;
    }

    u32 s = blockIdx.x;
    if (s >= seqs) return;
    u64 sb = u64(s) * st_elems;
    if (state_out != state_in) {
        for (u64 i = tid; i < st_elems; i += DS_POOL_THREADS) state_out[sb + i] = state_in[sb + i];
        prim::block_sync();
    }
    if (mode == 2u) {
        u64 seen = 0ull;
        u32 left = ratio;
        for (int r = int(rows) - 1; r >= 0 && left > 0u; r--) {
            if (slots[r] != s) continue;
            u32 sub = positions[r] % ratio;
            u64 bit = 1ull << (sub & 63u);
            if (sub < 64u && (seen & bit) != 0ull) continue;
            if (sub < 64u) seen |= bit;
            left--;
            u64 kdst = sb + u64(sub) * dim;
            u64 gdst = sb + u64(ratio + sub) * dim;
            u64 src = u64(r) * dim;
            for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
                state_out[kdst + d] = ds_ld_f(kv, src + d, val_fmt);
                state_out[gdst + d] = ds_ld_f(gate, src + d, val_fmt);
            }
        }
        return;
    }

    // mode 0: decode/serial update + pool.
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        u32 p = positions[r];
        u32 sub = p % ratio;
        u64 kdst = sb + u64(sub) * dim;
        u64 gdst = sb + u64(ratio + sub) * dim;
        u64 src = u64(r) * dim;
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            state_out[kdst + d] = ds_ld_f(kv, src + d, val_fmt);
            state_out[gdst + d] = ds_ld_f(gate, src + d, val_fmt);
        }
        prim::block_sync();
        if ((p + 1u) % ratio != 0u) {
            for (u32 d = tid; d < dim; d += DS_POOL_THREADS) ds_st_f(out, src + d, 0.0f, out_fmt);
            continue;
        }
        float lsq = 0.0f;
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float mg = attn_neg_inf(), sw = 0.0f, acc = 0.0f;
            for (u32 k = 0u; k < ratio; k++) {
                float kv_v = state_out[sb + u64(k) * dim + d];
                float gv = state_out[sb + u64(ratio + k) * dim + d];
                float mn = fmaxf(mg, gv);
                float corr = (mg == attn_neg_inf()) ? 0.0f : expf(mg - mn);
                float e = expf(gv - mn);
                sw = sw * corr + e;
                acc = acc * corr + e * kv_v;
                mg = mn;
            }
            float pooled = acc / sw;
            ds_st_f(out, src + d, pooled, out_fmt);
            lsq += pooled * pooled;
        }
        float inv = rsqrtf(ds_block_sum128(lsq, s_sum, tid) / float(dim) + eps);
        for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
            float v = ds_ld_f(out, src + d, out_fmt) * inv * ds_ld_f(norm, d, norm_fmt);
            ds_st_f(out, src + d, v, out_fmt);
        }
        prim::block_sync();
    }
}

// Conditional scatter of compressed rows into paged kept cache.
extern "C" __global__ __launch_bounds__(DS_POOL_THREADS) void tessera_ds41_cache_comp(
    const void* src, const u32* slots, const u32* positions, void* cache, float* token,
    const u32* page_table, u32 seqs, u32 rows, u32 live_ctx, u32 ctx_param, u32 page_shift,
    u32 ratio, u32 dim, u32 src_fmt, u32 kept_fmt) {
    u32 r = blockIdx.x, tid = threadIdx.x;
    if (r == 0u && tid == 0u) token[0] = 0.0f;
    if (r >= rows) return;
    u32 s = slots[r], p = positions[r];
    if (s >= seqs || p >= live_ctx || (p + 1u) % ratio != 0u) return;
    if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == p) return;
    u32 base_p = p + 1u - ratio;
    u64 kr = kv_row_at(page_table, s, base_p, ctx_param, page_shift);
    u64 src_off = u64(r) * u64(dim);
    u32 d_sub = dim / ratio;
    if (kept_fmt == 4u) {
        u32 groups = dim >> 4u;
        u64 dst_bytes = kr * u64(d_sub >> 4u) * 9ull;
        u8* dst = static_cast<u8*>(cache) + dst_bytes;
        for (u32 g = tid; g < groups; g += DS_POOL_THREADS) {
            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (u32 j = 0u; j < 16u; j++) {
                float v = ds_ld_f(src, src_off + u64(g << 4u) + j, src_fmt);
                vals[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            u8 sb = ds_to_e4m3(amax * 0.1666666716337204f);
            float sc = mma::e4m3_to_f32(sb);
            float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            u8* out_g = dst + u64(g) * 9ull;
            out_g[0] = sb;
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u8 q0 = ds_e2m1(vals[j * 2u] * inv);
                u8 q1 = ds_e2m1(vals[j * 2u + 1u] * inv);
                out_g[1u + j] = u8((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
            }
        }
        return;
    }
    u64 dst_off = kr * u64(d_sub);
    for (u32 d = tid; d < dim; d += DS_POOL_THREADS) {
        ds_st_f(cache, dst_off + d, ds_ld_f(src, src_off + d, src_fmt), kept_fmt);
    }
}

#endif
