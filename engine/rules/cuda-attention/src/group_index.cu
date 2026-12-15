#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ float gi_load_f(const void* p, u64 idx, u32 fmt) {
    if (fmt == 2u) {
        return mma::e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    }
    if (fmt == 1u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ float4 gi_load_f4(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
        return make_float4(
            __int_as_float(u.x << 16u), __int_as_float(u.x & 0xFFFF0000u),
            __int_as_float(u.y << 16u), __int_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
}

static __device__ __forceinline__ u32 gi_load_bf16x2(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        return *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + idx);
    }
    float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + idx);
    return attn_pack2<true>(v.x, v.y);
}

static __device__ __forceinline__ u32 gi_e4m3x2_bf16x2(u16 q) {
    u32 h = attn_e4m3_f16x2(q);
    return attn_pack2<true>(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
}

static __device__ __forceinline__ void gi_store_f(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 2u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        u16 q;
        asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %1; mov.b16 %0, t;}" : "=h"(q) : "f"(v));
        static_cast<u8*>(p)[idx] = u8(q & 0xFFu);
#else
        static_cast<u8*>(p)[idx] = prim::to_e4m3(v);
#endif
    } else if (fmt == 1u) {
        static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

static __device__ __forceinline__ u32 gi_f32_order(float v) {
    u32 b = __float_as_uint(isnan(v) ? attn_neg_inf() : v);
    u32 mask = ((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

static __device__ __forceinline__ int gi_find_row(
    const u32* slots, const u32* positions, u32 s, u32 r, u32 base_p, u32 k, const int* s_row_idx) {
    if (k < 16u) return s_row_idx[k];
    u32 want = base_p + k;
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] != s) continue;
        u32 pj = positions[j];
        if (pj == want) return j;
        if (pj < base_p) break;
    }
    return -1;
}

static __device__ __forceinline__ void gi_norm_rope_group(
    float* s_pool, float* s_sum, void* grp, u64 dst, const void* kn,
    u32 tid, u32 dim, u32 start, u32 rope, u32 base_p, u32 kn_bf16, u32 g_bf16,
    float eps, float theta, float local_sq) {
    float inv = 1.0f;
    bool do_norm = (eps >= 0.0f);
    if (do_norm) {
        for (u32 o = 16u; o > 0u; o >>= 1u) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, o);
        if ((tid & 31u) == 0u) s_sum[tid >> 5u] = local_sq;
        prim::block_sync();
        inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(dim) + eps);
    }
    for (u32 d = tid; d < start; d += 128u) {
        float base_v = (dim <= 128u) ? s_pool[d] : gi_load_f(grp, dst + d, g_bf16);
        float out_v = do_norm ? (base_v * inv * gi_load_f(kn, d, kn_bf16)) : base_v;
        if (do_norm || dim <= 128u) gi_store_f(grp, dst + d, out_v, g_bf16);
    }
    float gpos = float(base_p);
    u32 pairs = rope >> 1u;
    for (u32 pr = tid; pr < pairs; pr += 128u) {
        u32 i0 = start + (pr << 1u);
        u32 i1 = i0 + 1u;
        float b0 = (dim <= 128u) ? s_pool[i0] : gi_load_f(grp, dst + i0, g_bf16);
        float b1 = (dim <= 128u) ? s_pool[i1] : gi_load_f(grp, dst + i1, g_bf16);
        float x0 = do_norm ? (b0 * inv * gi_load_f(kn, i0, kn_bf16)) : b0;
        float x1 = do_norm ? (b1 * inv * gi_load_f(kn, i1, kn_bf16)) : b1;
        float ang = gpos * powf(theta, -float(pr << 1u) / float(rope));
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        gi_store_f(grp, dst + i0, x0 * cs - x1 * sn, g_bf16);
        gi_store_f(grp, dst + i1, x1 * cs + x0 * sn, g_bf16);
    }
}

static __device__ __forceinline__ void gi_pool_write_group(
    const void* kv, const void* kg, const void* ape, const void* kn,
    const float* raw_src, void* grp, u64 dst, u64 raw_slot,
    const u32* slots, const u32* positions, u32 s, u32 r, u32 g,
    u32 ratio, u32 dim, u32 rope, u32 kv_bf16, u32 kg_bf16, u32 ape_bf16,
    u32 kn_bf16, u32 g_bf16, float eps, float theta, bool contig,
    float* s_sum, float* s_pool, const int* s_row_idx) {
    u32 tid = threadIdx.x;
    u32 start = dim - rope;
    u32 base_p = g * ratio;
    float local_sq = 0.0f;
    for (u32 d = tid; d < dim; d += 128u) {
        float mg = attn_neg_inf();
        for (u32 k = 0u; k < ratio; k++) {
            float kg_v;
            if (contig) {
                u32 rk = r - (ratio - 1u - k);
                kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
            } else if (k + 1u == ratio) {
                kg_v = gi_load_f(kg, u64(r) * dim + d, kg_bf16);
            } else {
                int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                kg_v = (rk >= 0) ? gi_load_f(kg, u64(rk) * dim + d, kg_bf16)
                                 : raw_src[raw_slot + u64(k) * 2ull * dim + dim + d];
            }
            float v = kg_v + gi_load_f(ape, u64(k) * dim + d, ape_bf16);
            if (v > mg) mg = v;
        }
        float sum_e = 0.0f, acc = 0.0f;
        for (u32 k = 0u; k < ratio; k++) {
            float kv_v, kg_v;
            if (contig) {
                u32 rk = r - (ratio - 1u - k);
                kv_v = gi_load_f(kv, u64(rk) * dim + d, kv_bf16);
                kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
            } else if (k + 1u == ratio) {
                kv_v = gi_load_f(kv, u64(r) * dim + d, kv_bf16);
                kg_v = gi_load_f(kg, u64(r) * dim + d, kg_bf16);
            } else {
                int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                if (rk >= 0) {
                    kv_v = gi_load_f(kv, u64(rk) * dim + d, kv_bf16);
                    kg_v = gi_load_f(kg, u64(rk) * dim + d, kg_bf16);
                } else {
                    u64 kb = raw_slot + u64(k) * 2ull * dim;
                    kv_v = raw_src[kb + d];
                    kg_v = raw_src[kb + dim + d];
                }
            }
            float e = __expf(kg_v + gi_load_f(ape, u64(k) * dim + d, ape_bf16) - mg);
            sum_e += e;
            acc += e * kv_v;
        }
        float pooled = acc / sum_e;
        if (dim <= 128u) s_pool[d] = pooled;
        else gi_store_f(grp, dst + d, pooled, g_bf16);
        local_sq += pooled * pooled;
    }
    gi_norm_rope_group(s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, base_p, kn_bf16, g_bf16, eps, theta, local_sq);
}

#define GI_POOL_THREADS 128
#ifdef GI_POOL_MIN_BLOCKS
#define GI_POOL_BOUNDS __launch_bounds__(GI_POOL_THREADS, GI_POOL_MIN_BLOCKS)
#else
#define GI_POOL_BOUNDS __launch_bounds__(GI_POOL_THREADS)
#endif

extern "C" __global__ GI_POOL_BOUNDS void tessera_group_pool(
    const void* kv, const void* kg, const void* ape, const void* kn,
    const u32* slots, const u32* positions, const float* raw_in, float* raw_out, void* grp,
    const u32* page_table, u32 mode, u32 seqs, u32 rows, u32 max_groups,
    u32 ratio, u32 dim, u32 rope, u32 ctx_param, u32 page_shift,
    u32 kv_bf16, u32 kg_bf16, u32 ape_bf16, u32 kn_bf16, u32 g_bf16,
    float eps, float theta) {
    u32 tid = threadIdx.x;
    u32 row_w = dim / ratio;
    u64 raw_elems = u64(ratio) * 2ull * u64(dim);

    if (mode == 1u) {
        u32 r = blockIdx.x;
        if (r >= rows) return;
        u32 p = positions[r];
        if ((p % ratio) + 1u != ratio) return;
        u32 g = p / ratio;
        if (g >= max_groups) return;
        u32 s = slots[r];
        if (s >= seqs) return;
        // Only the last of repeated rows writes.
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == p) return;
        __shared__ float s_sum[4];
        __shared__ float s_pool[128];
        __shared__ int s_row_idx[16];
        __shared__ u32 s_contig;
        if (tid == 0u) {
            u32 ok = (r + 1u >= ratio) ? 1u : 0u;
            if (ok != 0u) {
                for (u32 d = 1u; d < ratio; d++) {
                    if (slots[r - d] != s || positions[r - d] + d != p) {
                        ok = 0u;
                        break;
                    }
                }
            }
            s_contig = ok;
            if (ok == 0u) {
                u32 lim = (ratio - 1u < 16u) ? (ratio - 1u) : 16u;
                for (u32 k = 0u; k < lim; k++) s_row_idx[k] = -1;
                u32 found = 0u;
                u32 base_p = g * ratio;
                for (int j = int(r) - 1; j >= 0 && found < lim; j--) {
                    if (slots[j] != s) continue;
                    u32 pj = positions[j];
                    if (pj < base_p) break;
                    if (pj < p) {
                        u32 k = pj - base_p;
                        if (k < lim && s_row_idx[k] < 0) {
                            s_row_idx[k] = j;
                            found++;
                        }
                    }
                }
            }
        }
        prim::block_sync();
        u64 dst = kv_row_at(page_table, s, g * ratio, ctx_param, page_shift) * u64(row_w);
        gi_pool_write_group(
            kv, kg, ape, kn, raw_in, grp, dst, u64(s) * raw_elems,
            slots, positions, s, r, g, ratio, dim, rope,
            kv_bf16, kg_bf16, ape_bf16, kn_bf16, g_bf16, eps, theta,
            s_contig != 0u, s_sum, s_pool, s_row_idx);
        return;
    }

    if (mode == 2u) {
        u32 s = blockIdx.x;
        if (s >= seqs) return;
        u64 raw_slot = u64(s) * raw_elems;
        if (raw_out != raw_in) {
            for (u64 i = tid; i < raw_elems; i += 128u) {
                raw_out[raw_slot + i] = raw_in[raw_slot + i];
            }
            prim::block_sync();
        }
        if (ratio <= 64u) {
            u64 seen = 0ull;
            u32 left = ratio;
            for (int r = int(rows) - 1; r >= 0 && left > 0u; r--) {
                if (slots[r] != s) continue;
                if (u32(r) + 1u < rows && slots[r + 1] == s && positions[r + 1] == positions[r]) continue;
                u32 sub = positions[r] % ratio;
                u64 bit = 1ull << sub;
                if ((seen & bit) != 0ull) continue;
                seen |= bit;
                left--;
                u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
                u64 src = u64(r) * u64(dim);
                for (u32 d = tid; d < dim; d += 128u) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
                }
            }
        } else {
            for (u32 r = 0u; r < rows; r++) {
                if (slots[r] != s) continue;
                if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
                u32 sub = positions[r] % ratio;
                u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
                u64 src = u64(r) * u64(dim);
                for (u32 d = tid; d < dim; d += 128u) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
                }
            }
        }
        return;
    }

    u32 s = blockIdx.x;
    if (s >= seqs) return;
    u64 raw_slot = u64(s) * raw_elems;
    if (raw_out != raw_in) {
        for (u64 i = tid; i < raw_elems; i += 128u) {
            raw_out[raw_slot + i] = raw_in[raw_slot + i];
        }
        prim::block_sync();
    }
    u32 start = dim - rope;
    __shared__ float s_sum[4];
    __shared__ float s_pool[128];
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
        u32 p = positions[r];
        u32 sub = p % ratio;
        u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
        u64 src = u64(r) * u64(dim);
        for (u32 d = tid; d < dim; d += 128u) {
            raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
            raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
        }
        prim::block_sync();
        u32 g = p / ratio;
        if (sub + 1u == ratio && g < max_groups) {
            u64 dst = kv_row_at(page_table, s, g * ratio, ctx_param, page_shift) * u64(row_w);
            float local_sq = 0.0f;
            for (u32 d = tid; d < dim; d += 128u) {
                float mg = attn_neg_inf();
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float v = raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16);
                    if (v > mg) mg = v;
                }
                float sum_e = 0.0f, acc = 0.0f;
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float e = __expf(raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16) - mg);
                    sum_e += e;
                    acc += e * raw_out[kb + d];
                }
                float pooled = acc / sum_e;
                if (dim <= 128u) s_pool[d] = pooled;
                else gi_store_f(grp, dst + d, pooled, g_bf16);
                local_sq += pooled * pooled;
            }
            gi_norm_rope_group(s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, g * ratio, kn_bf16, g_bf16, eps, theta, local_sq);
            prim::block_sync();
        }
    }
}

struct alignas(16) gi_qt_smem {
    u16 k[2][32][136];
    u32 my_comp[8], max_comp, same_slot, r0, nr, j_begin, j_end, cur_slot, lim, j_lim;
};

struct alignas(16) gi_qt_mx8_smem {
    u8 k[2][32][128];
    u32 my_comp[8], max_comp, same_slot, r0, nr, j_begin, j_end, cur_slot, lim, j_lim;
};

template <typename SM>
static __device__ __forceinline__ bool gi_qt_init(
    SM& sm, const u32* slots, const u32* positions, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 group_topk, u32 tile_groups, u32 tid, u32& r0) {
    r0 = blockIdx.y << 3u;
    u32 j_begin = blockIdx.x * tile_groups;
    u32 j_end = min(j_begin + tile_groups, max_groups);
    if (r0 >= nm || j_begin >= j_end) return false;
    u32 nr = min(nm - r0, 8u);
    if (tid < 8u) {
        u32 ok = tid < nr;
        u32 m = m0 + r0 + tid;
        u32 cg = ok ? min(positions[m] / ratio, max_groups) : 0u;
        u32 comp = (cg >= group_topk) ? cg : 0u;
        sm.my_comp[tid] = comp;
        u32 same = ok ? (slots[m] == slots[m0 + r0] ? 1u : 0u) : 1u;
        for (u32 o = 1u; o < 8u; o <<= 1u) {
            comp = max(comp, __shfl_xor_sync(0xFFu, comp, o));
            same &= __shfl_xor_sync(0xFFu, same, o);
        }
        if (tid == 0u) {
            sm.max_comp = comp;
            sm.same_slot = same;
            sm.r0 = r0;
            sm.nr = nr;
            sm.j_begin = j_begin;
            sm.j_end = j_end;
        }
    }
    prim::block_sync();
    return sm.max_comp >= group_topk && sm.j_begin < sm.max_comp;
}

template <typename SM>
static __device__ __forceinline__ void gi_qt_pass_begin(
    SM& sm, const u32* slots, u32 m0, u32 pass, u32 tid) {
    if (tid == 0u) {
        sm.cur_slot = slots[m0 + sm.r0 + pass];
        sm.lim = sm.same_slot ? sm.max_comp : sm.my_comp[pass];
        sm.j_lim = min(sm.lim, sm.j_end);
    }
    prim::block_sync();
}

template <typename SM>
static __device__ __forceinline__ bool gi_qt_active(
    const SM& sm, u32 warp, u32 pass, u32 my_comp, u32 group_topk, u32 j0) {
    return sm.same_slot ? (my_comp >= group_topk && j0 < my_comp)
                        : (warp == pass && my_comp >= group_topk && j0 < my_comp);
}

static __device__ __forceinline__ void gi_qt_load_k_fp8(
    const void* grp, u8 dst[32][128], u32 slot, u32 ratio, u32 ctx_param, u32 page_shift,
    const u32* page_table, u32 j0, u32 lim, u32 tid) {
    u32 kr = tid >> 3u;
    u32 c = tid & 7u;
    u32 g = j0 + kr;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (g < lim) {
        u64 off = kv_row_at(page_table, slot, g * ratio, ctx_param, page_shift) * (128ull / u64(ratio));
        val = __ldg(reinterpret_cast<const uint4*>(static_cast<const u8*>(grp) + off + u64(c) * 16ull));
    }
    *reinterpret_cast<uint4*>(&dst[kr][(c ^ (kr & 7u)) << 4u]) = val;
}

static __device__ __forceinline__ void gi_qt_load_k(
    const void* grp, u16 dst[32][136], u32 slot, u32 ratio, u32 ctx_param, u32 page_shift,
    const u32* page_table, u32 j0, u32 lim, u32 tid, u32 g_fmt) {
    u32 kr = tid >> 3u;
    u32 c = tid & 7u;
    u32 g = j0 + kr;
    u32* d = reinterpret_cast<u32*>(dst[kr]) + c * 8u;
    if (g >= lim) {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    u64 off = kv_row_at(page_table, slot, g * ratio, ctx_param, page_shift) * (128ull / u64(ratio));
    if (g_fmt == 2u) {
        const u8* p = static_cast<const u8*>(grp) + off + u64(c) * 16ull;
        uint4 r = *reinterpret_cast<const uint4*>(p);
        *reinterpret_cast<uint4*>(d) = make_uint4(
            gi_e4m3x2_bf16x2(u16(r.x)), gi_e4m3x2_bf16x2(u16(r.x >> 16u)),
            gi_e4m3x2_bf16x2(u16(r.y)), gi_e4m3x2_bf16x2(u16(r.y >> 16u)));
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(
            gi_e4m3x2_bf16x2(u16(r.z)), gi_e4m3x2_bf16x2(u16(r.z >> 16u)),
            gi_e4m3x2_bf16x2(u16(r.w)), gi_e4m3x2_bf16x2(u16(r.w >> 16u)));
    } else if (g_fmt == 1u) {
        const u16* p = static_cast<const u16*>(grp) + off + u64(c) * 16ull;
        *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(p);
        *reinterpret_cast<uint4*>(d + 4u) = *reinterpret_cast<const uint4*>(p + 8u);
    } else {
        const float* p = static_cast<const float*>(grp) + off + u64(c) * 16ull;
        float4 v0 = *reinterpret_cast<const float4*>(p);
        float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
        float4 v2 = *reinterpret_cast<const float4*>(p + 8u);
        float4 v3 = *reinterpret_cast<const float4*>(p + 12u);
        *reinterpret_cast<uint4*>(d) = make_uint4(
            attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
            attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(
            attn_pack2<true>(v2.x, v2.y), attn_pack2<true>(v2.z, v2.w),
            attn_pack2<true>(v3.x, v3.y), attn_pack2<true>(v3.z, v3.w));
    }
}

static __device__ __forceinline__ void gi_relu_pair(
    float out[2], const float s[4], float w0, float w8) {
    out[0] = fmaxf(s[0], 0.0f) * w0 + fmaxf(s[2], 0.0f) * w8;
    out[1] = fmaxf(s[1], 0.0f) * w0 + fmaxf(s[3], 0.0f) * w8;
}

static __device__ __forceinline__ void gi_qt_reduce_store(
    const float acc[8], float* scores, u64 out_off, u32 j0, u32 j_end, u32 my_comp, u32 rg, u32 t) {
    bool hi1 = (rg & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (rg & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
    q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);
    if (rg >= 4u) return;
    u32 c = ((rg & 1u) << 1u) | (rg >> 1u);
    u32 k0 = j0 + (c << 3u) + (t << 1u);
    u32 lim = (my_comp < j_end) ? my_comp : j_end;
    if (k0 + 1u < lim && ((out_off + k0) & 1ull) == 0ull) {
        *reinterpret_cast<float2*>(scores + out_off + k0) = make_float2(q0, q1);
    } else {
        if (k0 < lim) scores[out_off + k0] = q0;
        if (k0 + 1u < lim) scores[out_off + k0 + 1u] = q1;
    }
}

static __device__ __forceinline__ void gi_score_tc_body(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 heads, u32 group_topk, u32 tile_groups, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16, u32 g_bf16) {
    __shared__ gi_qt_smem sm;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r0 = 0u;
    if (!gi_qt_init(sm, slots, positions, m0, nm, max_groups, ratio, group_topk, tile_groups, tid, r0))
        return;
    u32 lm = r0 + warp;

    u32 rg = lane >> 2u;
    u32 t = lane & 3u;
    u32 col = t << 1u;
    u32 qr[8][4];
    float w0 = 0.0f, w8 = 0.0f;
    u32 my_comp = (warp < sm.nr) ? sm.my_comp[warp] : 0u;
    if (my_comp >= group_topk && sm.j_begin < my_comp) {
        u32 m = m0 + lm;
        u64 qbase = u64(m) * u64(heads) * 128ull;
        u64 qr0 = qbase + u64(rg) * 128ull;
        u64 qr8 = qbase + u64(rg + 8u) * 128ull;
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
            u32 k0 = ks * 16u + col;
            u32 k8 = k0 + 8u;
            qr[ks][0] = gi_load_bf16x2(q, qr0 + k0, q_bf16);
            qr[ks][1] = gi_load_bf16x2(q, qr8 + k0, q_bf16);
            qr[ks][2] = gi_load_bf16x2(q, qr0 + k8, q_bf16);
            qr[ks][3] = gi_load_bf16x2(q, qr8 + k8, q_bf16);
        }
        w0 = gi_load_f(hw, u64(m) * u64(heads) + rg, hw_bf16);
        w8 = gi_load_f(hw, u64(m) * u64(heads) + rg + 8u, hw_bf16);
    }

    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kcol = ((lane >> 3u) & 1u) * 8u;
    u32 passes = sm.same_slot ? 1u : sm.nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        gi_qt_pass_begin(sm, slots, m0, pass, tid);
        u32 st = 0u;
        u32 j0 = sm.j_begin;
        if (j0 < sm.j_lim) {
            gi_qt_load_k(grp, sm.k[0], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0, sm.lim, tid, g_bf16);
        }
        prim::block_sync();
        for (; j0 < sm.j_lim; j0 += 32u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 32u < sm.j_lim);
            if (has_next) {
                gi_qt_load_k(grp, sm.k[nst], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0 + 32u, sm.lim, tid, g_bf16);
            }
            if (gi_qt_active(sm, warp, pass, my_comp, group_topk, j0)) {
                float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
#pragma unroll
                for (u32 ks = 0u; ks < 8u; ks++) {
                    u32 b[4];
                    attn_ldm_x4(b, &sm.k[st][krow0][ks * 16u + kcol]);
                    attn_mma<true>(s0, qr[ks], b);
                    attn_mma<true>(s1, qr[ks], b + 2u);
                    attn_ldm_x4(b, &sm.k[st][krow0 + 16u][ks * 16u + kcol]);
                    attn_mma<true>(s2, qr[ks], b);
                    attn_mma<true>(s3, qr[ks], b + 2u);
                }
                float acc[8];
                gi_relu_pair(acc + 0u, s0, w0, w8);
                gi_relu_pair(acc + 2u, s1, w0, w8);
                gi_relu_pair(acc + 4u, s2, w0, w8);
                gi_relu_pair(acc + 6u, s3, w0, w8);
                if (heads > 16u) {
                    u32 m = m0 + lm;
                    for (u32 h0 = 16u; h0 < heads; h0 += 16u) {
                        u64 qb = u64(m) * u64(heads) * 128ull + u64(h0) * 128ull;
                        u64 hr0 = qb + u64(rg) * 128ull;
                        u64 hr8 = qb + u64(rg + 8u) * 128ull;
                        float t0[4] = {}, t1[4] = {}, t2[4] = {}, t3[4] = {};
#pragma unroll
                        for (u32 ks = 0u; ks < 8u; ks++) {
                            u32 k0 = ks * 16u + col;
                            u32 k8 = k0 + 8u;
                            u32 qh[4];
                            qh[0] = gi_load_bf16x2(q, hr0 + k0, q_bf16);
                            qh[1] = gi_load_bf16x2(q, hr8 + k0, q_bf16);
                            qh[2] = gi_load_bf16x2(q, hr0 + k8, q_bf16);
                            qh[3] = gi_load_bf16x2(q, hr8 + k8, q_bf16);
                            u32 b[4];
                            attn_ldm_x4(b, &sm.k[st][krow0][ks * 16u + kcol]);
                            attn_mma<true>(t0, qh, b);
                            attn_mma<true>(t1, qh, b + 2u);
                            attn_ldm_x4(b, &sm.k[st][krow0 + 16u][ks * 16u + kcol]);
                            attn_mma<true>(t2, qh, b);
                            attn_mma<true>(t3, qh, b + 2u);
                        }
                        float hw0 = gi_load_f(hw, u64(m) * u64(heads) + h0 + rg, hw_bf16);
                        float hw8 = gi_load_f(hw, u64(m) * u64(heads) + h0 + rg + 8u, hw_bf16);
                        float part[8];
                        gi_relu_pair(part + 0u, t0, hw0, hw8);
                        gi_relu_pair(part + 2u, t1, hw0, hw8);
                        gi_relu_pair(part + 4u, t2, hw0, hw8);
                        gi_relu_pair(part + 6u, t3, hw0, hw8);
#pragma unroll
                        for (u32 u = 0u; u < 8u; u++) acc[u] += part[u];
                    }
                }
                gi_qt_reduce_store(acc, scores, u64(lm) * u64(max_groups), j0, sm.j_end, my_comp, rg, t);
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
        if (pass + 1u < passes) prim::block_sync();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ void gi_load_q_mx8(
    const void* q, const void* hw, u32 m, u32 heads, u32 h0, u32 rg, u32 t, u32 lane,
    u32 q_bf16, u32 hw_bf16, u32 qr[4][4], u32 qsc[4], float& w0, float& w8) {
    u64 qb = u64(m) * u64(heads) * 128ull + u64(h0) * 128ull;
    u64 qr0 = qb + u64(rg) * 128ull;
    u64 qr8 = qb + u64(rg + 8u) * 128ull;
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 k0 = (ds << 5u) + (t << 2u);
        float4 a0 = gi_load_f4(q, qr0 + k0, q_bf16);
        float4 b0 = gi_load_f4(q, qr0 + k0 + 16u, q_bf16);
        float4 a1 = gi_load_f4(q, qr8 + k0, q_bf16);
        float4 b1 = gi_load_f4(q, qr8 + k0 + 16u, q_bf16);
        float inv0, inv1;
        u32 sc0 = mla_max4_scale(a0, b0, inv0);
        u32 sc1 = mla_max4_scale(a1, b1, inv1);
        qsc[ds] = (lane & 1u) ? sc1 : sc0;
        qr[ds][0] = mla_pack4_fp8(a0, inv0);
        qr[ds][1] = mla_pack4_fp8(a1, inv1);
        qr[ds][2] = mla_pack4_fp8(b0, inv0);
        qr[ds][3] = mla_pack4_fp8(b1, inv1);
    }
    w0 = gi_load_f(hw, u64(m) * u64(heads) + h0 + rg, hw_bf16);
    w8 = gi_load_f(hw, u64(m) * u64(heads) + h0 + rg + 8u, hw_bf16);
}

static __device__ __forceinline__ void gi_mma_mx8_16h(
    const u8 k_smem[32][128], const u32 qr[4][4], const u32 qsc[4], float w0, float w8,
    u32 krow0, u32 k_ch_bit, u32 l_row7, float acc[8], bool first) {
    float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
        u32 kb[4];
        attn_ldm_x4(kb, &k_smem[krow0][k_sw]);
        mma::mma_mx8(s0, qr[ds], kb, qsc[ds], 0x7F7F7F7Fu);
        mma::mma_mx8(s1, qr[ds], kb + 2u, qsc[ds], 0x7F7F7F7Fu);
        attn_ldm_x4(kb, &k_smem[krow0 + 16u][k_sw]);
        mma::mma_mx8(s2, qr[ds], kb, qsc[ds], 0x7F7F7F7Fu);
        mma::mma_mx8(s3, qr[ds], kb + 2u, qsc[ds], 0x7F7F7F7Fu);
    }
    float part[8];
    gi_relu_pair(part + 0u, s0, w0, w8);
    gi_relu_pair(part + 2u, s1, w0, w8);
    gi_relu_pair(part + 4u, s2, w0, w8);
    gi_relu_pair(part + 6u, s3, w0, w8);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) acc[u] = first ? part[u] : (acc[u] + part[u]);
}

static __device__ __forceinline__ void gi_score_mx8_body(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 heads, u32 group_topk, u32 tile_groups, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16) {
    __shared__ gi_qt_mx8_smem sm;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r0 = 0u;
    if (!gi_qt_init(sm, slots, positions, m0, nm, max_groups, ratio, group_topk, tile_groups, tid, r0))
        return;
    u32 lm = r0 + warp;
    u32 rg = lane >> 2u;
    u32 t = lane & 3u;
    u32 qr[2][4][4];
    u32 qsc[2][4];
    float w0[2] = {}, w8[2] = {};
    u32 my_comp = (warp < sm.nr) ? sm.my_comp[warp] : 0u;
    if (my_comp >= group_topk && sm.j_begin < my_comp) {
        u32 m = m0 + lm;
        gi_load_q_mx8(q, hw, m, heads, 0u, rg, t, lane, q_bf16, hw_bf16, qr[0], qsc[0], w0[0], w8[0]);
        if (heads >= 32u) {
            gi_load_q_mx8(q, hw, m, heads, 16u, rg, t, lane, q_bf16, hw_bf16, qr[1], qsc[1], w0[1], w8[1]);
        }
    }
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch_bit = (lane >> 3u) & 1u;
    u32 l_row7 = lane & 7u;
    u32 passes = sm.same_slot ? 1u : sm.nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        gi_qt_pass_begin(sm, slots, m0, pass, tid);
        u32 st = 0u;
        u32 j0 = sm.j_begin;
        if (j0 < sm.j_lim) {
            gi_qt_load_k_fp8(grp, sm.k[0], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0, sm.lim, tid);
        }
        prim::block_sync();
        for (; j0 < sm.j_lim; j0 += 32u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 32u < sm.j_lim);
            if (has_next) {
                gi_qt_load_k_fp8(grp, sm.k[nst], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0 + 32u, sm.lim, tid);
            }
            if (gi_qt_active(sm, warp, pass, my_comp, group_topk, j0)) {
                float acc[8];
                gi_mma_mx8_16h(sm.k[st], qr[0], qsc[0], w0[0], w8[0], krow0, k_ch_bit, l_row7, acc, true);
                if (heads >= 32u) {
                    gi_mma_mx8_16h(sm.k[st], qr[1], qsc[1], w0[1], w8[1], krow0, k_ch_bit, l_row7, acc, false);
                }
                if (heads > 32u) {
                    u32 m = m0 + lm;
                    for (u32 h0 = 32u; h0 < heads; h0 += 16u) {
                        u32 qh[4][4], hsc[4];
                        float hw0, hw8;
                        gi_load_q_mx8(q, hw, m, heads, h0, rg, t, lane, q_bf16, hw_bf16, qh, hsc, hw0, hw8);
                        gi_mma_mx8_16h(sm.k[st], qh, hsc, hw0, hw8, krow0, k_ch_bit, l_row7, acc, false);
                    }
                }
                gi_qt_reduce_store(acc, scores, u64(lm) * u64(max_groups), j0, sm.j_end, my_comp, rg, t);
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
        if (pass + 1u < passes) prim::block_sync();
    }
}
#endif

static __device__ __forceinline__ void gi_score_gen_body(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 heads, u32 dim, u32 group_topk, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16, u32 g_bf16) {
    u32 lm = blockIdx.y;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    if (complete < group_topk) return;
    u32 g = blockIdx.x * 128u + threadIdx.x;
    if (g >= complete) return;
    u32 slot = slots[m];
    u32 row_w = dim / ratio;
    u64 goff = kv_row_at(page_table, slot, g * ratio, ctx_param, page_shift) * u64(row_w);
    u64 qbase = u64(m) * u64(heads) * u64(dim);
    u64 hwbase = u64(m) * u64(heads);
    float total = 0.0f;
    for (u32 h = 0u; h < heads; h++) {
        u64 qh = qbase + u64(h) * u64(dim);
        float dot = 0.0f;
        for (u32 d = 0u; d < dim; d++) {
            dot += gi_load_f(q, qh + d, q_bf16) * gi_load_f(grp, goff + d, g_bf16);
        }
        if (dot > 0.0f) total += gi_load_f(hw, hwbase + h, hw_bf16) * dot;
    }
    scores[u64(lm) * max_groups + g] = total;
}

static __device__ __forceinline__ void gi_topk_body(
    const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 max_groups, u32 ratio, u32 group_topk, u32 cand_topk) {
    u32 lm = blockIdx.x;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    u32* dst = out + u64(m) * u64(cand_topk);
    for (u32 i = tid; i < cand_topk; i += 256u) dst[i] = 0xFFFFFFFFu;
    prim::block_sync();
    if (complete < group_topk) {
        u32 total_g = complete + 1u;
        for (u32 i = tid; i < total_g; i += 256u) {
            u32 g = (i < complete) ? i : cur_g;
            u32 base = i * ratio;
            for (u32 sub = 0u; sub < ratio; sub++) {
                if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
            }
        }
        return;
    }
    u32 take = (group_topk > 1u) ? (group_topk - 1u) : 0u;
    const float* sc = scores + u64(lm) * u64(max_groups);
    __shared__ u32 hist[256];
    __shared__ u32 s_prefix;
    __shared__ u32 s_rem;
    __shared__ u32 s_scan[8];
    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = take;
    }
    prim::block_sync();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    for (u32 pass = 0u; pass < 4u; pass++) {
        u32 shift = 24u - pass * 8u;
        u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        hist[tid] = 0u;
        prim::block_sync();
        u32 pref = s_prefix;
        for (u32 g0 = 0u; g0 < complete; g0 += 256u) {
            u32 g = g0 + tid;
            bool ok = false;
            u32 bkt = 0u;
            if (g < complete) {
                u32 k = gi_f32_order(sc[g]);
                if ((k & mask) == pref) {
                    ok = true;
                    bkt = (k >> shift) & 0xFFu;
                }
            }
            u32 active = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok) {
                u32 eq = __match_any_sync(active, bkt);
                if (lane == (__ffs(eq) - 1u)) {
                    atomicAdd(&hist[bkt], __popc(eq));
                }
            }
        }
        prim::block_sync();
        u32 c = hist[255u - tid];
        u32 wsum = c;
#pragma unroll
        for (u32 o = 1u; o < 32u; o <<= 1u) {
            u32 v = __shfl_up_sync(0xFFFFFFFFu, wsum, o);
            if (lane >= o) wsum += v;
        }
        if (lane == 31u) s_scan[warp] = wsum;
        prim::block_sync();
        u32 wb = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) wb += s_scan[w];
        }
        u32 incl = wb + wsum;
        u32 excl = incl - c;
        u32 rem = s_rem;
        if (rem == 0u ? (tid == 0u) : (excl < rem && rem <= incl)) {
            s_prefix = pref | ((255u - tid) << shift);
            s_rem = (rem == 0u) ? 0u : (rem - excl);
        }
        prim::block_sync();
    }
    u32 thr = s_prefix;
    u32 cnt = 0u;
    for (int pass = 0; pass < 2 && cnt < take; pass++) {
        for (u32 g0 = 0u; g0 < complete && cnt < take; g0 += 256u) {
            u32 g = g0 + tid;
            u32 ord = (g < complete) ? gi_f32_order(sc[g]) : 0u;
            u32 hit = (g < complete && (pass == 0 ? ord > thr : ord == thr)) ? 1u : 0u;
            u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
            u32 w_off = __popc(bmask & ((1u << lane) - 1u));
            if (lane == 31u) s_scan[warp] = __popc(bmask);
            prim::block_sync();
            u32 w_base = 0u;
            for (u32 w = 0u; w < warp; w++) w_base += s_scan[w];
            u32 tile_tot = 0u;
            for (u32 w = 0u; w < 8u; w++) tile_tot += s_scan[w];
            if (hit != 0u) {
                u32 slot_i = cnt + w_base + w_off;
                if (slot_i < take) {
                    u32 base = slot_i * ratio;
                    for (u32 sub = 0u; sub < ratio; sub++) {
                        if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
                    }
                }
            }
            cnt += tile_tot;
            prim::block_sync();
        }
    }
    if (tid == 0u) {
        u32 base = (cnt < take ? cnt : take) * ratio;
        for (u32 sub = 0u; sub < ratio; sub++) {
            if (base + sub < cand_topk) dst[base + sub] = cur_g * ratio + sub;
        }
    }
}

#define GI_BATCH_THREADS 256
#ifdef GI_BATCH_MIN_BLOCKS
#define GI_BATCH_BOUNDS __launch_bounds__(GI_BATCH_THREADS, GI_BATCH_MIN_BLOCKS)
#else
#define GI_BATCH_BOUNDS __launch_bounds__(GI_BATCH_THREADS)
#endif
#define GI_BATCH_ENTRY(NAME, SCORE_BODY)                                                           \
    extern "C" __global__ GI_BATCH_BOUNDS void NAME(                                               \
        const void* q, const void* hw, const void* grp, const u32* slots, const u32* positions,    \
        float* scores, u32* out, const u32* page_table, u32 mode, u32 m0, u32 nm, u32 max_groups,  \
        u32 ratio, u32 heads, u32 dim, u32 group_topk, u32 cand_topk, u32 tile_groups,             \
        u32 ctx_param, u32 page_shift, u32 q_bf16, u32 hw_bf16, u32 g_bf16) {                      \
        if (mode == 0u) {                                                                          \
            SCORE_BODY;                                                                            \
        } else if (mode == 1u) {                                                                   \
            gi_score_gen_body(q, hw, grp, slots, positions, scores, page_table, m0, nm,            \
                              max_groups, ratio, heads, dim, group_topk, ctx_param, page_shift,    \
                              q_bf16, hw_bf16, g_bf16);                                            \
        } else {                                                                                   \
            gi_topk_body(scores, positions, out, m0, nm, max_groups, ratio, group_topk,            \
                         cand_topk);                                                               \
        }                                                                                          \
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define GI_MX8_SCORE_CALL                                                                          \
    gi_score_mx8_body(q, hw, grp, slots, positions, scores, page_table, m0, nm, max_groups, ratio, \
                      heads, group_topk, tile_groups, ctx_param, page_shift, q_bf16, hw_bf16)
#else
#define GI_MX8_SCORE_CALL                                                                          \
    gi_score_tc_body(q, hw, grp, slots, positions, scores, page_table, m0, nm, max_groups, ratio,  \
                     heads, group_topk, tile_groups, ctx_param, page_shift, q_bf16, hw_bf16,       \
                     g_bf16)
#endif

GI_BATCH_ENTRY(
    tessera_group_batch,
    gi_score_tc_body(q, hw, grp, slots, positions, scores, page_table, m0, nm, max_groups, ratio,
                     heads, group_topk, tile_groups, ctx_param, page_shift, q_bf16, hw_bf16,
                     g_bf16))
GI_BATCH_ENTRY(tessera_group_batch_mx8, GI_MX8_SCORE_CALL)

#endif
