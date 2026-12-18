// Vectorized on-GPU top-k/top-p/min-p/temperature sampler for F32 logits.

#define SAMPLE_THREADS 256u
#define SAMPLE_WARPS 8u
#define SAMPLE_EXACT 256u
#define SAMPLE_BINS 256u

struct SampleParam {
    float temp;
    float top_p;
    // The host's `min_p.ln()`, or minus infinity without min_p.
    float min_p_ln;
    float unit;
    unsigned int top_k;
};

// One row's pick, its kept total and the draft's weight.
struct SampleOut {
    unsigned long long total;
    unsigned long long held;
    unsigned int id;
    unsigned int pad;
};

// A verify row: settings, logits row and the draft.
struct VerifyParam {
    SampleParam p;
    unsigned int draft;
    unsigned int row;
};

// A single candidate: all the weight, `total`, on `id`.
__device__ __forceinline__ void sample_one(
    SampleOut* res, unsigned int id, unsigned int draft, unsigned long long total) {
    res->total = total;
    res->held = (id == draft) ? total : 0ull;
    res->id = id;
}

__device__ __forceinline__ float sample_neg_inf() {
    return __builtin_bit_cast(float, 0xff800000u);
}

__device__ __forceinline__ void sample_max_upd(
    float v, unsigned int i, float& best, unsigned int& arg) {
    bool better = isfinite(v) && ((v > best) || (v == best && i < arg));
    if (better) {
        best = v;
        arg = i;
    }
}

// Reads `v` from lane `lane + off`, else keeps it.
__device__ __forceinline__ int sample_down(int v, unsigned int lane, unsigned int off) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    unsigned int src = (lane + off < 32u) ? lane + off : lane;
    return __builtin_amdgcn_ds_bpermute(int(src << 2u), v);
#else
    (void)lane;
    return __shfl_down_sync(0xffffffffu, v, off);
#endif
}

__device__ __forceinline__ void sample_wave_max(float& v, unsigned int& i, unsigned int lim) {
    unsigned int lane = threadIdx.x & 31u;
    for (unsigned int off = lim; off > 0u; off >>= 1u) {
        float ov = __builtin_bit_cast(float, sample_down(__builtin_bit_cast(int, v), lane, off));
        unsigned int oi = static_cast<unsigned int>(sample_down(int(i), lane, off));
        sample_max_upd(ov, oi, v, i);
    }
}

__device__ __forceinline__ void sample_block_max(
    float& v, unsigned int& i, unsigned int tid, unsigned int width,
    float* sm_v, unsigned int* sm_i) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    sample_wave_max(v, i, 16u);
    if (lane == 0u) {
        sm_v[warp] = v;
        sm_i[warp] = i;
    }
    __syncthreads();
    if (warp == 0u) {
        v = (lane < SAMPLE_WARPS) ? sm_v[lane] : sample_neg_inf();
        i = (lane < SAMPLE_WARPS) ? sm_i[lane] : width;
        sample_wave_max(v, i, 4u);
    }
}

// Scalar and 4-wide logit loaders for F32 and BF16 rows.
__device__ __forceinline__ float sample_load1(const float* p, unsigned int i) { return p[i]; }
__device__ __forceinline__ float sample_load1(const unsigned short* p, unsigned int i) {
    return __builtin_bit_cast(float, static_cast<unsigned int>(p[i]) << 16u);
}

__device__ __forceinline__ float4 sample_load4(const float* aligned, unsigned int v) {
    return reinterpret_cast<const float4*>(aligned)[v];
}
__device__ __forceinline__ float4 sample_load4(const unsigned short* aligned, unsigned int v) {
    uint2 d = reinterpret_cast<const uint2*>(aligned)[v];
    return make_float4(
        __builtin_bit_cast(float, d.x << 16u),
        __builtin_bit_cast(float, d.x & 0xffff0000u),
        __builtin_bit_cast(float, d.y << 16u),
        __builtin_bit_cast(float, d.y & 0xffff0000u));
}

// Logits before the first 4-element vector boundary of the row.
template <class T>
__device__ __forceinline__ unsigned int sample_lead(const T* row_ptr, unsigned int vocab) {
    unsigned int mask = static_cast<unsigned int>(4u * sizeof(T) - 1u);
    unsigned int rem = static_cast<unsigned int>(
        (reinterpret_cast<unsigned long long>(row_ptr) & mask) / sizeof(T));
    unsigned int lead = (rem == 0u) ? 0u : (4u - rem);
    return (lead > vocab) ? vocab : lead;
}

// Calls `f(v, i)` on every logit via vector loads.
template <class T, class F>
__device__ __forceinline__ void sample_each(
    const T* row_ptr, unsigned int vocab, unsigned int tid, F f) {
    unsigned int lead = sample_lead(row_ptr, vocab);
    if (tid < lead) f(sample_load1(row_ptr, tid), tid);
    unsigned int count = (vocab - lead) >> 2u;
    const T* aligned = row_ptr + lead;
#pragma unroll 4
    for (unsigned int v = tid; v < count; v += SAMPLE_THREADS) {
        float4 d = sample_load4(aligned, v);
        unsigned int base = lead + (v << 2u);
        f(d.x, base);
        f(d.y, base + 1u);
        f(d.z, base + 2u);
        f(d.w, base + 3u);
    }
    unsigned int tail = lead + (count << 2u);
    if (tid < vocab - tail) f(sample_load1(row_ptr, tail + tid), tail + tid);
}

// Calls `f` over this thread's ids in order, until true.
template <class T, class F>
__device__ __forceinline__ void sample_chunk(
    const T* row_ptr, unsigned int vocab, unsigned int tid, F f) {
    unsigned int lead = sample_lead(row_ptr, vocab);
    unsigned int count = (vocab - lead) >> 2u;
    if (tid == 0u) {
        for (unsigned int i = 0u; i < lead; ++i) {
            if (f(sample_load1(row_ptr, i), i)) return;
        }
    }
    unsigned int per = (count + SAMPLE_THREADS - 1u) / SAMPLE_THREADS;
    unsigned int v0 = tid * per;
    unsigned int v1 = (v0 + per < count) ? v0 + per : count;
    const T* aligned = row_ptr + lead;
    for (unsigned int v = v0; v < v1; ++v) {
        float4 d = sample_load4(aligned, v);
        unsigned int base = lead + (v << 2u);
        if (f(d.x, base) || f(d.y, base + 1u) || f(d.z, base + 2u) || f(d.w, base + 3u)) return;
    }
    if (tid == SAMPLE_THREADS - 1u) {
        for (unsigned int i = lead + (count << 2u); i < vocab; ++i) {
            if (f(sample_load1(row_ptr, i), i)) return;
        }
    }
}

// Unfused F32 steps: each product and sum rounds alone.
__device__ __forceinline__ float sample_mul(float a, float b) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#pragma clang fp contract(off)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

__device__ __forceinline__ float sample_add(float a, float b) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

__device__ __forceinline__ float sample_sub(float a, float b) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#pragma clang fp contract(off)
    return a - b;
#else
    return __fsub_rn(a, b);
#endif
}

// Rounded division, as on host.
__device__ __forceinline__ float sample_div(float a, float b) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return a / b;
#else
    return __fdiv_rn(a, b);
#endif
}

// The host's floor, with its `min_p` logarithm.
__device__ __forceinline__ float sample_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = sample_sub(max_val, sample_mul(20.0f, temp));
    if (min_p_ln > sample_neg_inf()) {
        floor_v = fmaxf(floor_v, sample_add(max_val, sample_mul(temp, min_p_ln)));
    }
    return floor_v;
}

// The host's `exp_f32`: Cephes `expf` in the same unfused steps.
__device__ __forceinline__ float sample_exp(float x) {
    x = fmaxf(x, -87.0f);
    float n = floorf(sample_add(sample_mul(x, 1.442695f), 0.5f));
    float r = sample_sub(sample_sub(x, sample_mul(n, 0.6933594f)), sample_mul(n, -2.1219444e-4f));
    float y = 1.9875691e-4f;
    y = sample_add(sample_mul(y, r), 1.3981999e-3f);
    y = sample_add(sample_mul(y, r), 8.333452e-3f);
    y = sample_add(sample_mul(y, r), 4.1665796e-2f);
    y = sample_add(sample_mul(y, r), 0.16666666f);
    y = sample_add(sample_mul(y, r), 0.5f);
    y = sample_add(sample_add(sample_mul(y, sample_mul(r, r)), r), 1.0f);
    unsigned int two_n = static_cast<unsigned int>(static_cast<int>(n) + 127) << 23u;
    return sample_mul(y, __builtin_bit_cast(float, two_n));
}

// A candidate's weight, as the host's `weight`.
__device__ __forceinline__ float sample_weight(float v, float max_val, float temp) {
    if (v == max_val) return 1.0f;
    return sample_exp(sample_div(sample_sub(v, max_val), temp));
}

// The host's draw target: `unit` of the total, rounded down.
__device__ __forceinline__ unsigned long long sample_goal(float unit, unsigned long long total) {
    double goal = floor(static_cast<double>(unit) * static_cast<double>(total));
    unsigned long long g = static_cast<unsigned long long>(goal);
    return (g < total || total == 0ull) ? g : total - 1ull;
}

// The host's top-p need: `share` of the total, rounded up.
__device__ __forceinline__ unsigned long long sample_need(float share, unsigned long long total) {
    double need = ceil(static_cast<double>(share) * static_cast<double>(total));
    return (need > 0.0) ? static_cast<unsigned long long>(need) : 0ull;
}

// Order-preserving unsigned key of a float.
__device__ __forceinline__ unsigned int sample_key(float v) {
    unsigned int u = __builtin_bit_cast(unsigned int, v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The float whose key is `k`.
__device__ __forceinline__ float sample_unkey(unsigned int k) {
    unsigned int u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __builtin_bit_cast(float, u);
}

// Descending key, then ascending id, as the host's `total_cmp`.
__device__ __forceinline__ bool sample_before(
    float va, unsigned int ia, float vb, unsigned int ib) {
    unsigned int ka = sample_key(va);
    unsigned int kb = sample_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

// Bitonic sort of the first `width` pairs.
__device__ __forceinline__ void sample_sort_256(
    float* sm_val, unsigned int* sm_id, unsigned int tid, bool by_id, unsigned int width) {
    for (unsigned int k = 2u; k <= width; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            unsigned int ixj = tid ^ j;
            if (ixj > tid && tid < width) {
                float va = sm_val[tid];
                unsigned int ia = sm_id[tid];
                float vb = sm_val[ixj];
                unsigned int ib = sm_id[ixj];
                bool desc = (tid & k) == 0u;
                bool before = by_id ? ia < ib : sample_before(va, ia, vb, ib);
                bool swap = desc ? !before : before;
                if (swap) {
                    sm_val[tid] = vb;
                    sm_id[tid] = ib;
                    sm_val[ixj] = va;
                    sm_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Weight in fixed point: integer sums ignore thread order.
__device__ __forceinline__ unsigned long long sample_fix(float w, float scale) {
    return static_cast<unsigned long long>(w * scale);
}

// Radix select over candidate keys, by count or by weight.
struct SampleSel {
    unsigned int key;
    unsigned int above;
    unsigned int at;
    unsigned int need;
    unsigned long long above_w;
    unsigned long long need_w;
    float share;
    float scale;
};

// Adds one bin's held count and weight to the histogram.
__device__ __forceinline__ void sample_flush(
    unsigned int bin, unsigned int c, unsigned long long w, bool by_weight,
    unsigned int* hcnt, unsigned long long* hw) {
    if (c == 0u) return;
    atomicAdd(&hcnt[bin], c);
    if (by_weight) atomicAdd(&hw[bin], w);
}

// Radix passes: members above `lo`, plus `lo_n` ties at `lo`.
template <class Ptr>
__device__ void sample_select(
    Ptr row_ptr, unsigned int vocab, unsigned int tid, float floor_v,
    float max_val, float temp, bool by_weight, unsigned int lo, unsigned int lo_n,
    unsigned int* hcnt, unsigned long long* hw, SampleSel* s) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned int mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        unsigned int prefix = s->key & mask;
        hcnt[tid] = 0u;
        hw[tid] = 0ull;
        __syncthreads();
        // Three bins held in registers spare the shared atomics.
        unsigned int b0 = 0u, b1 = 0u, b2 = 0u;
        unsigned int c0 = 0u, c1 = 0u, c2 = 0u;
        unsigned long long w0 = 0ull, w1 = 0ull, w2 = 0ull;
        sample_each(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (!isfinite(v) || v < floor_v) return;
            unsigned int key = sample_key(v);
            if (key <= lo || (key & mask) != prefix) return;
            unsigned int bin = (key >> shift) & 255u;
            unsigned long long w = by_weight ? sample_fix(sample_weight(v, max_val, temp), s->scale) : 0ull;
            if (c0 > 0u && b0 == bin) {
                ++c0;
                w0 += w;
            } else if (c1 > 0u && b1 == bin) {
                ++c1;
                w1 += w;
            } else if (c2 > 0u && b2 == bin) {
                ++c2;
                w2 += w;
            } else {
                sample_flush(b2, c2, w2, by_weight, hcnt, hw);
                b2 = b1;
                c2 = c1;
                w2 = w1;
                b1 = b0;
                c1 = c0;
                w1 = w0;
                b0 = bin;
                c0 = 1u;
                w0 = w;
            }
        });
        sample_flush(b0, c0, w0, by_weight, hcnt, hw);
        sample_flush(b1, c1, w1, by_weight, hcnt, hw);
        sample_flush(b2, c2, w2, by_weight, hcnt, hw);
        __syncthreads();
        if (tid == 0u) {
            if (lo_n > 0u && (lo & mask) == prefix) {
                unsigned int bin = (lo >> shift) & 255u;
                hcnt[bin] += lo_n;
                hw[bin] += lo_n * sample_fix(sample_weight(sample_unkey(lo), max_val, temp), s->scale);
            }
            // The first pass sees the whole set.
            if (shift == 24 && by_weight) {
                unsigned long long total = 0ull;
                for (unsigned int b = 0u; b < SAMPLE_BINS; ++b) total += hw[b];
                s->need_w = sample_need(s->share, total);
            }
            unsigned int acc = s->above;
            unsigned long long acc_w = s->above_w;
            unsigned int pick = SAMPLE_BINS;
            for (int b = SAMPLE_BINS - 1; b >= 0; --b) {
                if (hcnt[b] == 0u) continue;
                bool reach = by_weight ? (acc_w + hw[b] >= s->need_w) : (acc + hcnt[b] >= s->need);
                if (reach) {
                    pick = static_cast<unsigned int>(b);
                    break;
                }
                acc += hcnt[b];
                acc_w += hw[b];
            }
            if (pick < SAMPLE_BINS) {
                s->key = prefix | (pick << shift);
                s->above = acc;
                s->above_w = acc_w;
                s->at = hcnt[pick];
            }
        }
        __syncthreads();
    }
}

// Whether `v` stays: above `t`, or within `allow` ties.
__device__ __forceinline__ bool sample_kept(
    float v, float floor_v, unsigned int t, unsigned int allow, unsigned int& seen) {
    if (!isfinite(v) || v < floor_v) return false;
    unsigned int key = sample_key(v);
    if (key != t) return key > t;
    return seen++ < allow;
}

// Draws one row. Without a draft, `draft` is all ones.
template <class Ptr>
__device__ void sample_core(
    Ptr __restrict__ row_ptr, SampleParam p, unsigned int vocab, unsigned int draft,
    SampleOut* res) {
    unsigned int tid = threadIdx.x;

    __shared__ float sm_val[SAMPLE_EXACT];
    __shared__ unsigned int sm_id[SAMPLE_EXACT];
    __shared__ unsigned int sm_hcnt[SAMPLE_BINS];
    __shared__ unsigned long long sm_hq[SAMPLE_BINS];
    __shared__ float sm_red_v[SAMPLE_WARPS];
    __shared__ unsigned int sm_red_i[SAMPLE_WARPS];
    __shared__ float sm_max;
    __shared__ unsigned int sm_arg;
    __shared__ unsigned int sm_cnt;
    __shared__ unsigned int sm_pos;
    __shared__ SampleSel sm_sel;
    __shared__ unsigned int sm_win;
    __shared__ unsigned long long sm_rem;
    __shared__ unsigned long long sm_held;
    __shared__ unsigned int sm_owner;
    __shared__ unsigned int sm_excl;

    float best = sample_neg_inf();
    unsigned int arg = vocab;
    sample_each(row_ptr, vocab, tid, [&](float v, unsigned int i) { sample_max_upd(v, i, best, arg); });
    sample_block_max(best, arg, tid, vocab, sm_red_v, sm_red_i);
    if (tid == 0u) {
        sm_max = best;
        sm_arg = (arg < vocab) ? arg : 0u;
        sm_cnt = 0u;
        sm_pos = 0u;
        sm_held = 0ull;
        sm_owner = SAMPLE_THREADS;
    }
    __syncthreads();

    float max_val = sm_max;
    unsigned int argmax_id = sm_arg;
    if (p.temp <= 0.0f || !isfinite(p.temp) || !isfinite(max_val)) {
        if (tid == 0u) sample_one(res, argmax_id, draft, 1ull);
        return;
    }

    float temp = p.temp;
    // Scale so `vocab` weights of one fit in 63 bits.
    int bits = 0;
    while (bits < 32 && (vocab >> bits) != 0u) ++bits;
    float scale = ldexpf(1.0f, 63 - bits);
    float floor_v = sample_floor(max_val, temp, p.min_p_ln);

    // Large path: radix cut at key `t`, keeping `m` ties.
    unsigned int t = 0u;
    unsigned int m = 0xffffffffu;
    unsigned int ties = 0u;
    // Without top_k or top_p, every candidate stays.
    if (p.top_k > 0u || p.top_p < 1.0f) {
        unsigned int mine = 0u;
        sample_each(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (isfinite(v) && v >= floor_v) ++mine;
        });
        atomicAdd(&sm_cnt, mine);
        __syncthreads();

        unsigned int n = sm_cnt;
        if (n <= 1u) {
            // No candidate: the host's argmax, weighing one.
            unsigned long long one = (n == 0u) ? 1ull : sample_fix(1.0f, scale);
            if (tid == 0u) sample_one(res, argmax_id, draft, one);
            return;
        }

        // A top_k at or past the count cuts nothing.
        bool cuts = (p.top_k > 0u && n > p.top_k) || p.top_p < 1.0f;
        unsigned int kept = n;
        bool small = cuts && n <= SAMPLE_EXACT;
        if (cuts && !small && p.top_k > 0u && n > p.top_k) {
            if (tid == 0u) sm_sel = SampleSel{0u, 0u, 0u, p.top_k, 0ull, 0ull, 0.0f, scale};
            __syncthreads();
            sample_select(row_ptr, vocab, tid, floor_v, max_val, temp, false, 0u, 0u,
                          sm_hcnt, sm_hq, &sm_sel);
            t = sm_sel.key;
            m = p.top_k - sm_sel.above;
            ties = sm_sel.at;
            kept = p.top_k;
            // A small top_k set joins the exact path.
            small = p.top_k - m + ties <= SAMPLE_EXACT;
        }

        // Exact path: gather, sort and cut like the host.
        if (small) {
            unsigned int lo = t;
            sample_each(row_ptr, vocab, tid, [&](float v, unsigned int i) {
                if (isfinite(v) && v >= floor_v && sample_key(v) >= lo) {
                    unsigned int pos = atomicAdd(&sm_pos, 1u);
                    sm_val[pos] = v;
                    sm_id[pos] = i;
                }
            });
            __syncthreads();
            unsigned int g = sm_pos;
            if (tid >= g) {
                sm_val[tid] = sample_neg_inf();
                sm_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            // Padding sorts last, so the width covers `g` alone.
            unsigned int width = 2u;
            while (width < g) width <<= 1u;
            sample_sort_256(sm_val, sm_id, tid, false, width);
            unsigned int keep = g;
            if (p.top_k > 0u && p.top_k < keep) keep = p.top_k;
            float own = sm_val[tid];
            bool by_p = p.top_p < 1.0f && keep > 1u;
            if (by_p) {
                sm_hq[tid] = (tid < keep) ? sample_fix(sample_weight(own, max_val, temp), scale) : 0ull;
            }
            __syncthreads();
            if (tid == 0u) {
                if (by_p) {
                    unsigned long long total = 0ull;
                    for (unsigned int i = 0u; i < keep; ++i) total += sm_hq[i];
                    unsigned long long need = sample_need(p.top_p, total);
                    unsigned long long acc = 0ull;
                    for (unsigned int i = 0u; i < keep; ++i) {
                        acc += sm_hq[i];
                        if (acc >= need) {
                            keep = i + 1u;
                            break;
                        }
                    }
                }
                sm_cnt = keep;
            }
            __syncthreads();
            keep = sm_cnt;
            if (keep == 1u) {
                if (tid == 0u) sample_one(res, sm_id[0], draft, sample_fix(1.0f, scale));
                return;
            }
            // The draw walks the kept ids upward, as on host.
            if (tid >= keep) sm_id[tid] = 0xFFFFFFFFu;
            __syncthreads();
            width = 2u;
            while (width < keep) width <<= 1u;
            sample_sort_256(sm_val, sm_id, tid, true, width);
            own = sm_val[tid];
            sm_hq[tid] = (tid < keep) ? sample_fix(sample_weight(own, max_val, temp), scale) : 0ull;
            __syncthreads();
            if (tid == 0u) {
                unsigned long long total = 0ull;
                unsigned long long held = 0ull;
                for (unsigned int i = 0u; i < keep; ++i) {
                    total += sm_hq[i];
                    if (sm_id[i] == draft) held = sm_hq[i];
                }
                // The redraw leaves the draft out, unless it holds all.
                bool cut = held > 0ull && total > held;
                unsigned long long goal = sample_goal(p.unit, cut ? total - held : total);
                unsigned long long acc = 0ull;
                unsigned int pick = argmax_id;
                for (unsigned int i = 0u; i < keep; ++i) {
                    if (cut && sm_id[i] == draft) continue;
                    acc += sm_hq[i];
                    if (goal < acc) {
                        pick = sm_id[i];
                        break;
                    }
                }
                res->total = total;
                res->held = held;
                res->id = pick;
            }
            return;
        }

        if (cuts && p.top_p < 1.0f && kept > 1u) {
            unsigned int lo_n = (t == 0u) ? 0u : m;
            __syncthreads();
            if (tid == 0u) sm_sel = SampleSel{0u, 0u, 0u, 0u, 0ull, 0ull, p.top_p, scale};
            __syncthreads();
            sample_select(row_ptr, vocab, tid, floor_v, max_val, temp, true, t, lo_n,
                          sm_hcnt, sm_hq, &sm_sel);
            unsigned long long w = sample_fix(sample_weight(sample_unkey(sm_sel.key), max_val, temp), scale);
            unsigned long long gap = (sm_sel.need_w > sm_sel.above_w) ? sm_sel.need_w - sm_sel.above_w : 0ull;
            unsigned long long q = (w > 0ull) ? (gap + w - 1ull) / w : gap;
            unsigned int at = sm_sel.at;
            unsigned int mp = (q >= at) ? at : static_cast<unsigned int>(q > 0ull ? q : 1ull);
            if (sm_sel.key != t || t == 0u) ties = at;
            t = sm_sel.key;
            m = mp;
        }
    }

    // Ties at `t` stay in id order, as on host.
    unsigned int allow = 0xffffffffu;
    if (m < ties) {
        unsigned int here = 0u;
        sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (isfinite(v) && v >= floor_v && sample_key(v) == t) ++here;
            return false;
        });
        sm_hcnt[tid] = here;
        __syncthreads();
        if (tid == 0u) {
            unsigned int before = 0u;
            for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) {
                unsigned int c = sm_hcnt[k];
                unsigned int left = (m > before) ? m - before : 0u;
                sm_hcnt[k] = (left < c) ? left : c;
                before += c;
            }
        }
        __syncthreads();
        allow = sm_hcnt[tid];
    }

    unsigned long long mine_q = 0ull;
    unsigned int seen = 0u;
    sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int i) {
        if (sample_kept(v, floor_v, t, allow, seen)) {
            unsigned long long q = sample_fix(sample_weight(v, max_val, temp), scale);
            mine_q += q;
            if (i == draft) {
                sm_held = q;
                sm_owner = tid;
            }
        }
        return false;
    });
    sm_hq[tid] = mine_q;
    __syncthreads();

    // Integer sums: the host's total and target, in any order.
    if (tid == 0u) {
        unsigned long long total = 0ull;
        for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) total += sm_hq[k];
        unsigned long long held = sm_held;
        // The redraw leaves the draft out, unless it holds all.
        bool cut = held > 0ull && total > held;
        unsigned long long goal = sample_goal(p.unit, cut ? total - held : total);
        unsigned long long acc = 0ull;
        unsigned int win = SAMPLE_THREADS;
        for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) {
            unsigned long long q = sm_hq[k] - ((cut && k == sm_owner) ? held : 0ull);
            if (goal < acc + q) {
                win = k;
                sm_rem = goal - acc;
                break;
            }
            acc += q;
        }
        sm_win = win;
        sm_excl = cut ? draft : 0xffffffffu;
        res->total = total;
        res->held = held;
        if (win == SAMPLE_THREADS) res->id = argmax_id;
        // Kept weights are at least one: zero means none kept.
        if (total == 0ull) sample_one(res, argmax_id, draft, 1ull);
    }
    __syncthreads();

    if (tid == sm_win) {
        unsigned long long acc = 0ull;
        unsigned long long rem = sm_rem;
        unsigned int excl = sm_excl;
        unsigned int pick = argmax_id;
        seen = 0u;
        sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int i) {
            if (!sample_kept(v, floor_v, t, allow, seen) || i == excl) return false;
            acc += sample_fix(sample_weight(v, max_val, temp), scale);
            if (rem >= acc) return false;
            pick = i;
            return true;
        });
        res->id = pick;
    }
}

#define SAMPLE_ENTRIES(SUFFIX, T)                                                              \
    extern "C" __global__ void sample_##SUFFIX(                                                \
        const T* __restrict__ logits, const SampleParam* __restrict__ params,                  \
        unsigned int* __restrict__ out, unsigned int vocab) {                                  \
        __shared__ SampleOut res;                                                              \
        unsigned int row = blockIdx.x;                                                         \
        sample_core(logits + static_cast<unsigned long long>(row) * vocab, params[row], vocab, \
                    0xffffffffu, &res);                                                        \
        __syncthreads();                                                                       \
        if (threadIdx.x == 0u) out[row] = res.id;                                              \
    }                                                                                          \
    extern "C" __global__ void verify_##SUFFIX(                                                \
        const T* __restrict__ logits, const VerifyParam* __restrict__ params,                  \
        SampleOut* __restrict__ out, unsigned int vocab) {                                     \
        __shared__ SampleOut res;                                                              \
        VerifyParam v = params[blockIdx.x];                                                    \
        sample_core(logits + static_cast<unsigned long long>(v.row) * vocab, v.p, vocab,       \
                    v.draft, &res);                                                            \
        __syncthreads();                                                                       \
        if (threadIdx.x == 0u) out[blockIdx.x] = res;                                          \
    }

SAMPLE_ENTRIES(f32, float)
SAMPLE_ENTRIES(bf16, unsigned short)
