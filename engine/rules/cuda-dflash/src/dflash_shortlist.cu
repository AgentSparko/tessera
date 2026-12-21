// Fused CUDA DSpark Top-K shortlist Markov kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DS_THREADS
#define DS_THREADS 512u
#endif
#ifndef DS_WALK_THREADS
#define DS_WALK_THREADS DS_THREADS
#endif
#ifndef DS_BRANCH_THREADS
#define DS_BRANCH_THREADS DS_THREADS
#endif

#define DS_WARPS (DS_THREADS >> 5u)
#define DS_WALK_WARPS (DS_WALK_THREADS >> 5u)
#define DS_BRANCH_WARPS (DS_BRANCH_THREADS >> 5u)
#define DS_SMEM_RANK 1024u
#define DS_NEG_INF (__uint_as_float(0xff800000u))

#ifndef DS_GUMBEL_K
#define DS_GUMBEL_K 0u
#endif

#ifndef DS_WALK_BLK
#define DS_WALK_BLK 1u
#endif
#define DS_WALK_BOUNDS __launch_bounds__(DS_WALK_THREADS, DS_WALK_BLK)

#ifdef DS_CONF_BLK
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS, DS_CONF_BLK)
#else
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS)
#endif

#ifndef DS_BRANCH_BLK
#define DS_BRANCH_BLK (DS_BRANCH_THREADS > 512u ? 1u : 2u)
#endif
#define DS_BRANCH_BOUNDS __launch_bounds__(DS_BRANCH_THREADS, DS_BRANCH_BLK)

namespace {

TESSERA_FN float ds_ld1(const void* p, u64 o, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[o]);
    }
    return static_cast<const float*>(p)[o];
}

TESSERA_FN void ds_st1(void* p, u64 o, float v, bool bf16) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[o] = v;
    }
}

TESSERA_FN float ds_round(float x, bool bf16) {
    return bf16 ? prim::round_bf16(x) : x;
}

TESSERA_FN float ds_warp_sum0(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float ds_dot_bf16x8(uint4 r, float4 x0, float4 x1, float acc) {
    acc = fmaf(prim::from_bf16(u16(r.x)), x0.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.x >> 16u)), x0.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.y)), x0.z, acc);
    acc = fmaf(prim::from_bf16(u16(r.y >> 16u)), x0.w, acc);
    acc = fmaf(prim::from_bf16(u16(r.z)), x1.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.z >> 16u)), x1.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.w)), x1.z, acc);
    return fmaf(prim::from_bf16(u16(r.w >> 16u)), x1.w, acc);
}

TESSERA_FN float ds_dot_bf16_pair(uint4 a, uint4 b, float acc) {
    acc = fmaf(prim::from_bf16(u16(a.x)), prim::from_bf16(u16(b.x)), acc);
    acc = fmaf(prim::from_bf16(u16(a.x >> 16u)), prim::from_bf16(u16(b.x >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.y)), prim::from_bf16(u16(b.y)), acc);
    acc = fmaf(prim::from_bf16(u16(a.y >> 16u)), prim::from_bf16(u16(b.y >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.z)), prim::from_bf16(u16(b.z)), acc);
    acc = fmaf(prim::from_bf16(u16(a.z >> 16u)), prim::from_bf16(u16(b.z >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.w)), prim::from_bf16(u16(b.w)), acc);
    return fmaf(prim::from_bf16(u16(a.w >> 16u)), prim::from_bf16(u16(b.w >> 16u)), acc);
}

TESSERA_FN float ds_dot_f32x4(float4 r, float4 x, float acc) {
    acc = fmaf(r.x, x.x, acc);
    acc = fmaf(r.y, x.y, acc);
    acc = fmaf(r.z, x.z, acc);
    return fmaf(r.w, x.w, acc);
}

TESSERA_FN void ds_load_smem_x(
    float* smem_x,
    const void* w1,
    u64 w1_base,
    u32 rank,
    u32 tid,
    u32 n_threads,
    u32 flags,
    bool valid_tok) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    if (w1_bf16 && (rank & 7u) == 0u) {
        const u16* wp = static_cast<const u16*>(w1) + w1_base;
        for (u32 c = tid * 8u; c < rank; c += n_threads * 8u) {
            if (valid_tok) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(wp + c));
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(
                    prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                    prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(
                    prim::from_bf16(u16(r.z)), prim::from_bf16(u16(r.z >> 16u)),
                    prim::from_bf16(u16(r.w)), prim::from_bf16(u16(r.w >> 16u)));
            } else {
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        for (u32 c = tid; c < rank; c += n_threads) {
            smem_x[c] = valid_tok ? ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
        }
    }
}

TESSERA_FN float ds_dot_row(
    const float* smem_x,
    const void* w1,
    u64 w1_base,
    const void* w2,
    u64 w2_base,
    u32 rank,
    u32 lane,
    u32 flags,
    bool use_smem) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool w2_bf16 = (flags & 2u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    const bool w2_r = (flags & 64u) != 0u;
    float acc = 0.0f;
    if (use_smem) {
        if (w2_bf16 && (rank & 7u) == 0u) {
            const u16* w = static_cast<const u16*>(w2) + w2_base;
            for (u32 c = lane * 8u; c < rank; c += 256u) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(w + c));
                const float4 x0 = *reinterpret_cast<const float4*>(smem_x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(smem_x + c + 4u);
                acc = ds_dot_bf16x8(r, x0, x1, acc);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            const float* w = static_cast<const float*>(w2) + w2_base;
            for (u32 c = lane * 4u; c < rank; c += 128u) {
                const float4 r = __ldg(reinterpret_cast<const float4*>(w + c));
                const float4 x = *reinterpret_cast<const float4*>(smem_x + c);
                acc = ds_dot_f32x4(r, x, acc);
            }
        } else {
            for (u32 c = lane; c < rank; c += 32u) {
                acc = fmaf(ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r), smem_x[c], acc);
            }
        }
    } else {
        for (u32 c = lane; c < rank; c += 32u) {
            const float xv = ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r);
            const float wv = ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r);
            acc = fmaf(wv, xv, acc);
        }
    }
    return ds_warp_sum0(acc);
}

TESSERA_FN float ds_post(float base, float dot, u32 flags, float mult, float cap) {
    const bool dot_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    float v = base + ds_round(dot, dot_bf16);
    if (mult != 1.0f) {
        v *= mult;
    }
#ifndef DS_FAST_MATH
#define DS_FAST_MATH 1
#endif
    if (cap > 0.0f) {
        const float scaled = fminf(fmaxf(v * (1.0f / cap), -8.0f), 8.0f);
        float t;
#if DS_FAST_MATH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(scaled));
#else
        t = tanhf(scaled);
#endif
        v = t * cap;
    }
    return ds_round(v, out_bf16);
}

TESSERA_FN void ds_better(float& bv, u32& bi, float v, u32 i) {
    if (v > DS_NEG_INF && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

#if DS_GUMBEL_K > 0u
TESSERA_FN float ds_s_mul(float a, float b) { return __fmul_rn(a, b); }
TESSERA_FN float ds_s_add(float a, float b) { return __fadd_rn(a, b); }
TESSERA_FN float ds_s_sub(float a, float b) { return __fsub_rn(a, b); }
TESSERA_FN float ds_s_div(float a, float b) { return __fdiv_rn(a, b); }

TESSERA_FN float ds_s_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = ds_s_sub(max_val, ds_s_mul(20.0f, temp));
    if (min_p_ln > DS_NEG_INF) {
        floor_v = fmaxf(floor_v, ds_s_add(max_val, ds_s_mul(temp, min_p_ln)));
    }
    return floor_v;
}

TESSERA_FN float ds_s_exp(float x) {
    x = fmaxf(x, -87.0f);
    const float n = floorf(ds_s_add(ds_s_mul(x, 1.442695f), 0.5f));
    const float r = ds_s_sub(ds_s_sub(x, ds_s_mul(n, 0.6933594f)), ds_s_mul(n, -2.1219444e-4f));
    float y = 1.9875691e-4f;
    y = ds_s_add(ds_s_mul(y, r), 1.3981999e-3f);
    y = ds_s_add(ds_s_mul(y, r), 8.333452e-3f);
    y = ds_s_add(ds_s_mul(y, r), 4.1665796e-2f);
    y = ds_s_add(ds_s_mul(y, r), 0.16666666f);
    y = ds_s_add(ds_s_mul(y, r), 0.5f);
    y = ds_s_add(ds_s_add(ds_s_mul(y, ds_s_mul(r, r)), r), 1.0f);
    const u32 two_n = u32(int(n) + 127) << 23u;
    return ds_s_mul(y, __uint_as_float(two_n));
}

TESSERA_FN float ds_s_weight(float v, float max_val, float temp) {
    if (v == max_val) {
        return 1.0f;
    }
    return ds_s_exp(ds_s_div(ds_s_sub(v, max_val), temp));
}

TESSERA_FN float ds_fixed_scale(u32 width) {
    const u32 w = width > 0u ? width : 1u;
    const u32 bits = 32u - u32(__clz(int(w)));
    return __uint_as_float((127u + (63u - bits)) << 23u);
}

TESSERA_FN u64 ds_s_fix(float w, float scale) {
    return u64(w * scale);
}

TESSERA_FN u32 ds_s_key(float v) {
    const u32 u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

TESSERA_FN bool ds_s_before(float va, u32 ia, float vb, u32 ib) {
    const u32 ka = ds_s_key(va);
    const u32 kb = ds_s_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

TESSERA_FN double ds_philox_gumbel(u32 seed_lo, u32 seed_hi, u64 pos, u32 id) {
    u32 c0 = id;
    u32 c1 = u32(pos);
    u32 c2 = u32(pos >> 32u);
    u32 c3 = 0u;
    u32 k0 = seed_lo;
    u32 k1 = seed_hi;
#pragma unroll 1
    for (int r = 0; r < 10; ++r) {
        const u32 p0_lo = 0xD2511F53u * c0;
        const u32 p0_hi = __umulhi(0xD2511F53u, c0);
        const u32 p1_lo = 0xCD9E8D57u * c2;
        const u32 p1_hi = __umulhi(0xCD9E8D57u, c2);
        c0 = p1_hi ^ c1 ^ k0;
        c1 = p1_lo;
        c2 = p0_hi ^ c3 ^ k1;
        c3 = p0_lo;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const u64 bits = ((u64(c0) << 20u) ^ u64(c1 >> 12u)) & ((1ull << 52u) - 1ull);
    const double u = (double(bits) + 0.5) * (1.0 / double(1ull << 52u));
    return -log(-log(u));
}

TESSERA_FN void ds_gumbel_better(double& bg, u32& bi, bool& bf, double g, u32 i) {
    if (!bf || g > bg || (g == bg && i < bi)) {
        bg = g;
        bi = i;
        bf = true;
    }
}

TESSERA_FN u32 ds_gumbel_pick(
    float* smem_g_val,
    u32* smem_g_id,
    float* smem_x,
    float* smem_v,
    u32* smem_i,
    const float* src_scores,
    const u32* row_cands,
    u32 k,
    u32 vocab,
    u32 tid,
    u32 warp,
    u32 lane,
    u32 seed_lo,
    u32 seed_hi,
    u64 pos_step,
    float temp,
    u32 top_k,
    float top_p,
    float min_p_ln) {
    // 1. Find finite max score and argmax fallback.
    float lmax = DS_NEG_INF;
    u32 larg = 0xffffffffu;
    for (u32 j = tid; j < k; j += DS_WALK_THREADS) {
        const u32 cid = row_cands[j];
        const float v = (cid < vocab) ? src_scores[j] : DS_NEG_INF;
        if (isfinite(v) && (v > lmax || (v == lmax && cid < larg))) {
            lmax = v;
            larg = cid;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, lmax, off);
        const u32 oi = __shfl_down_sync(0xffffffffu, larg, off);
        if (oi != 0xffffffffu && (ov > lmax || (ov == lmax && oi < larg))) {
            lmax = ov;
            larg = oi;
        }
    }
    if (lane == 0u) {
        smem_v[warp] = lmax;
        smem_i[warp] = larg;
    }
    __syncthreads();
    if (warp == 0u) {
        float bv = (lane < DS_WALK_WARPS) ? smem_v[lane] : DS_NEG_INF;
        u32 bi = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0xffffffffu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const u32 oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi != 0xffffffffu && (ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            smem_v[0] = bv;
            smem_i[0] = bi;
        }
    }
    __syncthreads();
    const float max_v = smem_v[0];
    const u32 fallback_id = smem_i[0];
    __syncthreads();
    if (!isfinite(max_v) || fallback_id == 0xffffffffu) {
        return (k > 0u) ? row_cands[0] : 0u;
    }

    // 2. Floor filter and populate shared candidate arrays.
    const float floor_v = ds_s_floor(max_v, temp, min_p_ln);
    u32 local_kept = 0u;
    for (u32 idx = tid; idx < DS_GUMBEL_K; idx += DS_WALK_THREADS) {
        float v = DS_NEG_INF;
        u32 cid = 0xffffffffu;
        if (idx < k) {
            const u32 raw_id = row_cands[idx];
            const float raw_v = src_scores[idx];
            if (raw_id < vocab && isfinite(raw_v) && raw_v >= floor_v) {
                v = raw_v;
                cid = raw_id;
                local_kept += 1u;
            }
        }
        smem_g_val[idx] = v;
        smem_g_id[idx] = cid;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_kept += __shfl_down_sync(0xffffffffu, local_kept, off);
    }
    if (lane == 0u) {
        smem_i[warp] = local_kept;
    }
    __syncthreads();
    if (warp == 0u) {
        u32 sum = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0u;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0u) {
            smem_i[0] = sum;
        }
    }
    __syncthreads();
    const u32 kept = smem_i[0];
    __syncthreads();
    if (kept <= 1u) {
        return fallback_id;
    }

    // 3. Optional bitonic sort + top_k / top_p truncation.
    const bool need_topk = (top_k > 0u) && (kept > top_k);
    const bool need_topp = (top_p < 1.0f);
    u32 lim = kept;
    u32 n_scan = k;
    if (need_topk || need_topp) {
        for (u32 size = 2u; size <= DS_GUMBEL_K; size <<= 1u) {
            for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (u32 i = tid; i < DS_GUMBEL_K; i += DS_WALK_THREADS) {
                    const u32 ixj = i ^ stride;
                    if (ixj > i) {
                        const float va = smem_g_val[i];
                        const u32 ia = smem_g_id[i];
                        const float vb = smem_g_val[ixj];
                        const u32 ib = smem_g_id[ixj];
                        const bool asc_dir = (i & size) == 0u;
                        const bool before = ds_s_before(va, ia, vb, ib);
                        if (asc_dir ? !before : before) {
                            smem_g_val[i] = vb;
                            smem_g_id[i] = ib;
                            smem_g_val[ixj] = va;
                            smem_g_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (need_topk) {
            lim = top_k;
        }
        if (need_topp && lim > 1u) {
            const float scale0 = ds_fixed_scale(kept);
            u64* smem_q = reinterpret_cast<u64*>(smem_x);
            for (u32 i = tid; i < lim; i += DS_WALK_THREADS) {
                smem_q[i] = ds_s_fix(ds_s_weight(smem_g_val[i], max_v, temp), scale0);
            }
            __syncthreads();
            if (tid == 0u) {
                u64 total = 0ull;
                for (u32 i = 0u; i < lim; ++i) {
                    total += smem_q[i];
                }
                const double need_d = ceil(double(top_p) * double(total));
                const u64 limit = (need_d > 0.0) ? u64(need_d) : 0ull;
                u64 acc = 0ull;
                u32 keep = lim;
                for (u32 i = 0u; i < lim; ++i) {
                    acc += smem_q[i];
                    if (acc >= limit) {
                        keep = i + 1u;
                        break;
                    }
                }
                smem_i[0] = (keep > 0u) ? keep : 1u;
            }
            __syncthreads();
            lim = smem_i[0];
            __syncthreads();
        }
        n_scan = lim;
    }

    // 4. Exact Philox4x32 Gumbel-Max over the `lim` kept candidates.
    const float scale = ds_fixed_scale(lim);
    double best_g = -1e308;
    u32 best_cid = fallback_id;
    bool found = false;
    for (u32 i = tid; i < n_scan; i += DS_WALK_THREADS) {
        const u32 cid = smem_g_id[i];
        if (cid == 0xffffffffu) {
            continue;
        }
        const u64 q = ds_s_fix(ds_s_weight(smem_g_val[i], max_v, temp), scale);
        if (q == 0ull) {
            continue;
        }
        const double g = log(double(q)) + ds_philox_gumbel(seed_lo, seed_hi, pos_step, cid);
        ds_gumbel_better(best_g, best_cid, found, g, cid);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double og = __shfl_down_sync(0xffffffffu, best_g, off);
        const u32 oi = __shfl_down_sync(0xffffffffu, best_cid, off);
        const u32 of = __shfl_down_sync(0xffffffffu, u32(found), off);
        if (of != 0u) {
            ds_gumbel_better(best_g, best_cid, found, og, oi);
        }
    }
    double* smem_gv = reinterpret_cast<double*>(smem_x);
    u32* smem_gf = reinterpret_cast<u32*>(smem_gv + DS_WALK_WARPS);
    if (lane == 0u) {
        smem_gv[warp] = best_g;
        smem_i[warp] = best_cid;
        smem_gf[warp] = u32(found);
    }
    __syncthreads();
    if (warp == 0u) {
        double bg = (lane < DS_WALK_WARPS) ? smem_gv[lane] : -1e308;
        u32 bi = (lane < DS_WALK_WARPS) ? smem_i[lane] : fallback_id;
        bool bf = (lane < DS_WALK_WARPS) ? (smem_gf[lane] != 0u) : false;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double og = __shfl_down_sync(0xffffffffu, bg, off);
            const u32 oi = __shfl_down_sync(0xffffffffu, bi, off);
            const u32 of = __shfl_down_sync(0xffffffffu, u32(bf), off);
            if (of != 0u) {
                ds_gumbel_better(bg, bi, bf, og, oi);
            }
        }
        if (lane == 0u) {
            smem_i[0] = bf ? bi : fallback_id;
        }
    }
    __syncthreads();
    const u32 picked = smem_i[0];
    __syncthreads();
    return picked;
}
#endif

} // namespace

// Top-K shortlist Markov walk with fused w2 and Gumbel-Max.
extern "C" __global__ DS_WALK_BOUNDS void cuda_dspark_shortlist_walk(
    const u32* __restrict__ block_tokens,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    const u32* __restrict__ cands,
    const u32* __restrict__ gumbel_params,
    u32* __restrict__ out_ids,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 p = blockIdx.x;
    if (p >= picks) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const bool use_smem = rank <= DS_SMEM_RANK;
    const bool check_pad = (flags & 256u) != 0u;
    const bool fused_w2 = (flags & 512u) != 0u;

    __shared__ alignas(16) float smem_x[DS_SMEM_RANK];
    __shared__ float smem_v[DS_WALK_WARPS];
    __shared__ u32 smem_i[DS_WALK_WARPS];
    __shared__ u32 smem_prev;
#if DS_GUMBEL_K > 0u
    __shared__ float smem_g_val[DS_GUMBEL_K];
    __shared__ u32 smem_g_id[DS_GUMBEL_K];
    const u32* gp = gumbel_params + u64(p) * 8u;
    const u32 g_seed_lo = gp[0];
    const u32 g_seed_hi = gp[1];
    const u64 g_pos0 = u64(gp[2]) | (u64(gp[3]) << 32u);
    const float g_temp = __uint_as_float(gp[4]);
    const u32 g_top_k = gp[5];
    const float g_top_p = __uint_as_float(gp[6]);
    const float g_min_p_ln = __uint_as_float(gp[7]);
    const bool do_gumbel = ((flags & 1024u) != 0u) && isfinite(g_temp) && (g_temp > 0.0f);
#else
    (void)gumbel_params;
    const bool do_gumbel = false;
#endif
    const float mult = __uint_as_float(mult_bits);
    const float cap = __uint_as_float(cap_bits);

    for (u32 s = 0u; s < steps; ++s) {
        if (tid == 0u) {
            smem_prev = (s == 0u) ? block_tokens[u64(p) * block_size] : smem_prev;
        }
        __syncthreads();
        const u32 prev_tok = smem_prev;
        const bool valid_tok = prev_tok < vocab;
        const u64 w1_base = valid_tok ? u64(prev_tok) * rank : 0ull;
        if (use_smem) {
            ds_load_smem_x(smem_x, w1, w1_base, rank, tid, DS_WALK_THREADS, flags, valid_tok);
        }
        __syncthreads();

        float best_v = DS_NEG_INF;
        u32 best_j = 0xffffffffu;
        const u64 row_base = (u64(p) * steps + s) * k;
        for (u32 j = warp; j < k; j += DS_WALK_WARPS) {
            const u32 cid = cands[row_base + j];
            if (check_pad && cid >= vocab) {
#if DS_GUMBEL_K > 0u
                if (do_gumbel && lane == 0u) {
                    smem_g_val[j] = DS_NEG_INF;
                }
#endif
                continue;
            }
            const u64 w2_base = fused_w2
                ? (u64(cid < vocab ? cid : 0u) * rank)
                : ((row_base + j) * rank);
            const float dot = (valid_tok && (!fused_w2 || cid < vocab))
                ? ds_dot_row(
                    smem_x, w1, w1_base, w2_sub, w2_base, rank, lane, flags, use_smem)
                : 0.0f;
            if (lane == 0u) {
                const float b = ds_round(
                    ds_ld1(base_vals, row_base + j, (flags & 4u) != 0u),
                    (flags & 128u) != 0u);
                const float v = ds_post(b, dot, flags, mult, cap);
#if DS_GUMBEL_K > 0u
                if (do_gumbel) {
                    smem_g_val[j] = v;
                } else
#endif
                {
                    ds_better(best_v, best_j, v, j);
                }
            }
        }

        if (!do_gumbel) {
            if (lane == 0u) {
                smem_v[warp] = best_v;
                smem_i[warp] = best_j;
            }
            __syncthreads();
            if (warp == 0u) {
                float bv = (lane < DS_WALK_WARPS) ? smem_v[lane] : DS_NEG_INF;
                u32 bj = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0xffffffffu;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const u32 oj = __shfl_down_sync(0xffffffffu, bj, off);
                    if (oj != 0xffffffffu) {
                        ds_better(bv, bj, ov, oj);
                    }
                }
                if (lane == 0u) {
                    const u32 picked = (bj < k) ? cands[row_base + bj] : 0u;
                    out_ids[u64(p) * steps + s] = picked;
                    smem_prev = picked;
                }
            }
        }
#if DS_GUMBEL_K > 0u
        else {
            __syncthreads();
            const u32 picked = ds_gumbel_pick(
                smem_g_val, smem_g_id, smem_x, smem_v, smem_i,
                smem_g_val, cands + row_base, k, vocab, tid, warp, lane,
                g_seed_lo, g_seed_hi, g_pos0 + u64(s),
                g_temp, g_top_k, g_top_p, g_min_p_ln);
            if (tid == 0u) {
                out_ids[u64(p) * steps + s] = picked;
                smem_prev = picked;
            }
        }
#endif
        __syncthreads();
    }
}

// Fused confidence head reading `w1` from anchor and `ids`.
extern "C" __global__ DS_CONF_BOUNDS void cuda_dspark_shortlist_conf(
    const void* __restrict__ draft,
    const void* __restrict__ proj,
    const void* __restrict__ bias,
    const void* __restrict__ w1,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ ids,
    void* __restrict__ out,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 vocab,
    u32 flags) {
    const u32 row = blockIdx.x;
    const u32 total = picks * steps;
    if (row >= total) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const u32 p = row / steps;
    const u32 s = row % steps;
    const bool draft_bf16 = (flags & 1u) != 0u;
    const bool w1_bf16 = (flags & 2u) != 0u;
    const bool proj_bf16 = (flags & 4u) != 0u;
    const bool bias_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool dot_bf16 = (flags & 32u) != 0u;
    const bool add_bf16 = (flags & 64u) != 0u;
    const bool feat_bf16 = (flags & 128u) != 0u;

    const u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : ids[u64(p) * steps + (s - 1u)];
    const bool valid_tok = prev_tok < vocab;
    const u64 d_off = u64(row) * hidden;
    const u64 w_off = valid_tok ? u64(prev_tok) * rank : 0ull;

    float acc = 0.0f;
    if (draft_bf16 && proj_bf16 && (hidden & 7u) == 0u) {
        const u16* dp = static_cast<const u16*>(draft) + d_off;
        const u16* pp = static_cast<const u16*>(proj);
        for (u32 c = tid * 8u; c < hidden; c += DS_THREADS * 8u) {
            const uint4 dv = __ldg(reinterpret_cast<const uint4*>(dp + c));
            const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pp + c));
            acc = ds_dot_bf16_pair(dv, pv, acc);
        }
    } else {
        for (u32 c = tid; c < hidden; c += DS_THREADS) {
            const float dv = ds_round(ds_ld1(draft, d_off + c, draft_bf16), feat_bf16);
            acc = fmaf(dv, ds_ld1(proj, c, proj_bf16), acc);
        }
    }
    if (valid_tok) {
        if (w1_bf16 && proj_bf16 && (hidden & 7u) == 0u && (rank & 7u) == 0u) {
            const u16* wp = static_cast<const u16*>(w1) + w_off;
            const u16* pp = static_cast<const u16*>(proj) + hidden;
            for (u32 c = tid * 8u; c < rank; c += DS_THREADS * 8u) {
                const uint4 ev = __ldg(reinterpret_cast<const uint4*>(wp + c));
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pp + c));
                acc = ds_dot_bf16_pair(ev, pv, acc);
            }
        } else {
            for (u32 c = tid; c < rank; c += DS_THREADS) {
                const float ev = ds_round(ds_ld1(w1, w_off + c, w1_bf16), feat_bf16);
                acc = fmaf(ev, ds_ld1(proj, u64(hidden) + u64(c), proj_bf16), acc);
            }
        }
    }

    __shared__ float smem_s[DS_WARPS];
    const float wsum = ds_warp_sum0(acc);
    if (lane == 0u) {
        smem_s[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 w = 0u; w < DS_WARPS; ++w) {
            sum += smem_s[w];
        }
        const float dot = ds_round(sum, dot_bf16);
        const float z = ds_round(dot + ds_ld1(bias, 0u, bias_bf16), add_bf16);
#if DS_FAST_MATH
        const float sig = __frcp_rn(1.0f + __expf(-z));
#else
        const float sig = 1.0f / (1.0f + expf(-z));
#endif
        ds_st1(out, row, sig, out_bf16);
    }
}

// Parent-conditioned Markov branch scores on the Top-K shortlist.
extern "C" __global__ DS_BRANCH_BOUNDS void cuda_dspark_branch_score(
    const u32* __restrict__ parents,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    void* __restrict__ out_scores,
    u32 branches,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 base_stride,
    u32 w2_stride,
    u32 k_tile,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 b = blockIdx.x;
    if (b >= branches) {
        return;
    }
    const u32 j_begin = (k_tile > 0u) ? (blockIdx.y * k_tile) : 0u;
    if (j_begin >= k) {
        return;
    }
    const u32 j_end = (k_tile > 0u && j_begin + k_tile < k) ? (j_begin + k_tile) : k;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const bool use_smem = rank <= DS_SMEM_RANK;

    __shared__ alignas(16) float smem_x[DS_SMEM_RANK];
    const u32 tok = parents[b];
    const bool valid_tok = tok < vocab;
    if (use_smem) {
        const u64 w1_base = valid_tok ? u64(tok) * rank : 0ull;
        ds_load_smem_x(smem_x, w1, w1_base, rank, tid, DS_BRANCH_THREADS, flags, valid_tok);
    }
    __syncthreads();

    const float mult = __uint_as_float(mult_bits);
    const float cap = __uint_as_float(cap_bits);
    for (u32 j = j_begin + warp; j < j_end; j += DS_BRANCH_WARPS) {
        const float dot = valid_tok
            ? ds_dot_row(
                smem_x, w1, u64(tok) * rank, w2_sub, u64(b) * w2_stride + u64(j) * rank, rank,
                lane, flags, use_smem)
            : 0.0f;
        if (lane == 0u) {
            const float bv = ds_round(
                ds_ld1(base_vals, u64(b) * base_stride + j, (flags & 4u) != 0u),
                (flags & 128u) != 0u);
            ds_st1(
                out_scores, u64(b) * k + j, ds_post(bv, dot, flags, mult, cap),
                (flags & 16u) != 0u);
        }
    }
}

#endif
