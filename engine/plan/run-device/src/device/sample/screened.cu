// Certified exact screened sampling and verify over split INT4 bounds.

#define SCR_THREADS 256u
#define SCR_WARPS 8u
#define SCR_EXACT 256u
#define SCR_BINS 256u
#define SCR_TILE 256u
#define SCR_ROWS 4u
#define SCR_UNROLL 2u
#define SCR_MASK 32u
#define SCR_CAP 65536u
#define SCR_TOPK_MAX 64u

#define SCR_MODE_GREEDY 0u
#define SCR_MODE_SPARSE 1u
#define SCR_MODE_FULL 2u

struct ScrParam {
    float temp;
    float top_p;
    float min_p_ln;
    float unit;
    unsigned int top_k;
    unsigned int draft;
    unsigned int row;
    unsigned int pad;
};

struct ScrOut {
    unsigned long long total;
    unsigned long long held;
    unsigned int id;
    unsigned int pad;
};

__device__ __forceinline__ float scr_neg_inf() {
    return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float scr_warp_sum(float v) {
    for (unsigned int d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// Finite-only best pair, matching sample_f32 and verify_f32.
__device__ __forceinline__ void scr_max_upd(
    float v, unsigned int i, float& best, unsigned int& arg) {
    if (isfinite(v) && (v > best || (v == best && i < arg))) {
        best = v;
        arg = i;
    }
}

__device__ __forceinline__ void scr_block_max(
    float& v, unsigned int& i, float* sv, unsigned int* si) {
    for (unsigned int d = 16u; d > 0u; d >>= 1u) {
        float ov = __shfl_xor_sync(0xffffffffu, v, d);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, i, d);
        scr_max_upd(ov, oi, v, i);
    }
    unsigned int warp = threadIdx.x >> 5u;
    if ((threadIdx.x & 31u) == 0u) sv[warp] = v, si[warp] = i;
    __syncthreads();
    for (unsigned int j = 0u; j < SCR_WARPS; ++j) scr_max_upd(sv[j], si[j], v, i);
}

// Eight F32 inputs copied into the live screened output.
__device__ __forceinline__ void scr_x8(const float* x, unsigned long long at, float (&v)[8]) {
    float4 a = __ldg(reinterpret_cast<const float4*>(x + at));
    float4 b = __ldg(reinterpret_cast<const float4*>(x + at + 4ull));
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// Single row exact BF16 dot in fast_gemv order.
__device__ float scr_exact_one(
    const unsigned short* w, const float* x, unsigned int k, unsigned int i) {
    const unsigned short* wr = w + static_cast<unsigned long long>(i) * k;
    float acc = 0.0f;
    for (unsigned int c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 256u * SCR_UNROLL) {
        uint4 q[SCR_UNROLL];
#pragma unroll
        for (unsigned int c = 0u; c < SCR_UNROLL; ++c) {
            if (c0 + c * 256u < k) {
                q[c] = __ldg(reinterpret_cast<const uint4*>(wr + c0 + c * 256u));
            }
        }
#pragma unroll
        for (unsigned int c = 0u; c < SCR_UNROLL; ++c) {
            unsigned int e = c0 + c * 256u;
            if (e >= k) break;
            unsigned int ws[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
            float xv[8];
            scr_x8(x, e, xv);
#pragma unroll
            for (unsigned int q4 = 0u; q4 < 8u; q4 += 4u) {
#pragma unroll
                for (unsigned int j = q4 + 3u; j + 1u > q4; --j) {
                    unsigned int h = ws[j >> 1u];
                    float wv = __uint_as_float(j & 1u ? h & 0xffff0000u : h << 16u);
                    acc = fmaf(wv, xv[j], acc);
                }
            }
        }
    }
    return scr_warp_sum(acc);
}

// Multi-row exact BF16 dots in fast_gemv order.
__device__ void scr_exact_group(
    const unsigned short* w, const float* x, const unsigned int* rmap, unsigned int count,
    unsigned int k, unsigned int i, float (&acc)[SCR_ROWS]) {
    const unsigned short* wr = w + static_cast<unsigned long long>(i) * k;
#pragma unroll
    for (unsigned int r = 0u; r < SCR_ROWS; ++r) acc[r] = 0.0f;
    for (unsigned int c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 256u * SCR_UNROLL) {
        uint4 q[SCR_UNROLL];
#pragma unroll
        for (unsigned int c = 0u; c < SCR_UNROLL; ++c) {
            if (c0 + c * 256u < k) {
                q[c] = __ldg(reinterpret_cast<const uint4*>(wr + c0 + c * 256u));
            }
        }
#pragma unroll
        for (unsigned int c = 0u; c < SCR_UNROLL; ++c) {
            unsigned int e = c0 + c * 256u;
            if (e >= k) break;
            unsigned int ws[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
#pragma unroll
            for (unsigned int r = 0u; r < SCR_ROWS; ++r) {
                if (r >= count) break;
                float xv[8];
                scr_x8(x, static_cast<unsigned long long>(rmap[r]) * k + e, xv);
#pragma unroll
                for (unsigned int q4 = 0u; q4 < 8u; q4 += 4u) {
#pragma unroll
                    for (unsigned int j = q4 + 3u; j + 1u > q4; --j) {
                        unsigned int h = ws[j >> 1u];
                        float wv = __uint_as_float(j & 1u ? h & 0xffff0000u : h << 16u);
                        acc[r] = fmaf(wv, xv[j], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned int r = 0u; r < SCR_ROWS; ++r) acc[r] = scr_warp_sum(acc[r]);
}

// Host-matching unfused F32 arithmetic helpers.
__device__ __forceinline__ float scr_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float scr_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float scr_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float scr_div(float a, float b) { return __fdiv_rn(a, b); }

__device__ __forceinline__ float scr_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = scr_sub(max_val, scr_mul(20.0f, temp));
    if (min_p_ln > scr_neg_inf()) {
        floor_v = fmaxf(floor_v, scr_add(max_val, scr_mul(temp, min_p_ln)));
    }
    return floor_v;
}

__device__ __forceinline__ float scr_exp(float x) {
    x = fmaxf(x, -87.0f);
    float n = floorf(scr_add(scr_mul(x, 1.442695f), 0.5f));
    float r = scr_sub(scr_sub(x, scr_mul(n, 0.6933594f)), scr_mul(n, -2.1219444e-4f));
    float y = 1.9875691e-4f;
    y = scr_add(scr_mul(y, r), 1.3981999e-3f);
    y = scr_add(scr_mul(y, r), 8.333452e-3f);
    y = scr_add(scr_mul(y, r), 4.1665796e-2f);
    y = scr_add(scr_mul(y, r), 1.6666666e-1f);
    y = scr_add(scr_mul(y, r), 5.0e-1f);
    y = scr_add(scr_add(scr_mul(y, scr_mul(r, r)), r), 1.0f);
    return ldexpf(y, static_cast<int>(n));
}

__device__ __forceinline__ float scr_weight(float v, float max_val, float temp) {
    return scr_exp(scr_div(scr_sub(v, max_val), temp));
}

__device__ __forceinline__ unsigned long long scr_fix(float w, float scale) {
    return static_cast<unsigned long long>(scr_mul(w, scale));
}

__device__ __forceinline__ unsigned long long scr_goal(float unit, unsigned long long total) {
    unsigned long long goal =
        static_cast<unsigned long long>(static_cast<double>(unit) * static_cast<double>(total));
    return (goal < total) ? goal : (total - 1ull);
}

__device__ __forceinline__ unsigned long long scr_need(float top_p, unsigned long long total) {
    return static_cast<unsigned long long>(
        ceil(static_cast<double>(top_p) * static_cast<double>(total)));
}

__device__ __forceinline__ unsigned int scr_key(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool scr_before(float a, unsigned int ia, float b, unsigned int ib) {
    if (a != b) return a > b;
    unsigned int sa = __float_as_uint(a) >> 31u;
    unsigned int sb = __float_as_uint(b) >> 31u;
    if (sa != sb) return sa < sb;
    return ia < ib;
}

__device__ __forceinline__ void scr_sort_256(
    float* vals, unsigned int* ids, unsigned int tid, bool by_id, unsigned int width) {
    for (unsigned int k = 2u; k <= width; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            unsigned int peer = tid ^ j;
            if (peer > tid && peer < width) {
                bool asc = (tid & k) == 0u;
                bool before = by_id ? (ids[tid] < ids[peer])
                                    : scr_before(vals[tid], ids[tid], vals[peer], ids[peer]);
                if (before != asc) {
                    float tv = vals[tid];
                    vals[tid] = vals[peer];
                    vals[peer] = tv;
                    unsigned int ti = ids[tid];
                    ids[tid] = ids[peer];
                    ids[peer] = ti;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void scr_one(
    ScrOut* out, unsigned int id, unsigned int draft, unsigned long long total) {
    out->total = total;
    out->held = (id == draft) ? total : 0ull;
    out->id = id;
    out->pad = 0u;
}

__device__ __forceinline__ void scr_zero(ScrOut* out) {
    out->total = 0ull;
    out->held = 0ull;
    out->id = 0u;
    out->pad = 0u;
}

// Radix select for k-th largest finite value >= floor_v.
__device__ void scr_radix_topk(
    const float* vals, unsigned int len, float floor_v, unsigned int top_k, unsigned int tid,
    unsigned int* hcnt, unsigned int& out_tk, unsigned int& out_above, unsigned int& out_at) {
    unsigned int prefix = 0u;
    unsigned int need = top_k;
    unsigned int above = 0u;
    unsigned int at = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        unsigned int mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hcnt[tid] = 0u;
        __syncthreads();
        for (unsigned int i = tid; i < len; i += SCR_THREADS) {
            float v = vals[i];
            if (!isfinite(v) || v < floor_v) continue;
            unsigned int key = scr_key(v);
            if ((key & mask) != prefix) continue;
            atomicAdd(&hcnt[(key >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned int seen = 0u;
            unsigned int picked = 0u;
            for (int b = 255; b >= 0; --b) {
                unsigned int c = hcnt[b];
                if (seen + c >= need) {
                    picked = static_cast<unsigned int>(b);
                    at = c;
                    break;
                }
                seen += c;
            }
            hcnt[0] = picked;
            hcnt[1] = seen;
            hcnt[2] = at;
        }
        __syncthreads();
        unsigned int picked = hcnt[0];
        unsigned int seen = hcnt[1];
        at = hcnt[2];
        above += seen;
        need -= seen;
        prefix |= picked << shift;
        __syncthreads();
    }
    out_tk = prefix;
    out_above = above;
    out_at = at;
}

// Evaluates exact BF16 dot at best approximate pair.
__device__ bool scr_seed_best(
    const unsigned short* w, const float* xrow, const unsigned int* pairs, unsigned int tiles,
    unsigned int vocab, unsigned int k, float* sm_rv, unsigned int* sm_ri, float& out_z) {
    float bv = scr_neg_inf();
    unsigned int bi = vocab;
    for (unsigned int t = threadIdx.x; t < tiles; t += SCR_THREADS) {
        scr_max_upd(__uint_as_float(pairs[2u * t]), pairs[2u * t + 1u], bv, bi);
    }
    scr_block_max(bv, bi, sm_rv, sm_ri);
    out_z = scr_neg_inf();
    if (bi < vocab && (threadIdx.x >> 5u) == 0u) {
        out_z = scr_exact_one(w, xrow, k, bi);
    }
    return bi < vocab && isfinite(out_z);
}

// Stage 1: choose per-row mode and exact BF16 seed threshold.
extern "C" __global__ __launch_bounds__(SCR_THREADS) void screen_seed(
    const unsigned short* w, const float* ab, const ScrParam* params, unsigned int* modes,
    float* thresh, unsigned int* counts, unsigned int* overflow, unsigned int plan_rows,
    unsigned int vocab, unsigned int k, unsigned int tiles) {
    __shared__ float sm_rv[SCR_WARPS];
    __shared__ unsigned int sm_ri[SCR_WARPS];
    __shared__ unsigned int sm_hcnt[SCR_BINS];
    __shared__ unsigned int sm_ids[SCR_TOPK_MAX];
    __shared__ float sm_z[SCR_TOPK_MAX];
    __shared__ unsigned int sm_pos;
    __shared__ unsigned int sm_tie_used;
    __shared__ unsigned int sm_tie_need;

    unsigned int req = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    ScrParam p = params[req];
    unsigned int r = p.row;
    unsigned long long a_off = static_cast<unsigned long long>(plan_rows) * k;
    unsigned long long pairs_off = a_off + 2ull * static_cast<unsigned long long>(plan_rows) * vocab;
    const float* xrow = ab + static_cast<unsigned long long>(r) * k;
    const float* arow = ab + a_off + static_cast<unsigned long long>(r) * vocab;
    const unsigned int* pairs = reinterpret_cast<const unsigned int*>(ab + pairs_off)
                                + static_cast<unsigned long long>(r) * tiles * 2ull;

    if (tid == 0u) counts[req] = 0u;

    // Greedy row: exact seed from best INT4 row.
    if (p.temp <= 0.0f || !isfinite(p.temp)) {
        float z;
        bool ok = scr_seed_best(w, xrow, pairs, tiles, vocab, k, sm_rv, sm_ri, z);
        if (tid == 0u) {
            modes[req] = ok ? SCR_MODE_GREEDY : SCR_MODE_FULL;
            thresh[req] = z;
            overflow[req] = ok ? 0u : 1u;
        }
        return;
    }

    // Out-of-range or NaN min_p falls back to exact verify.
    if (p.min_p_ln > 0.0f || isnan(p.min_p_ln)) {
        if (tid == 0u) {
            modes[req] = SCR_MODE_FULL;
            thresh[req] = scr_neg_inf();
            overflow[req] = 1u;
        }
        return;
    }

    // Pure top_k <= 64 without min_p: seed from top-K INT4 rows.
    if (!(p.min_p_ln > scr_neg_inf()) && p.top_k >= 1u && p.top_k <= SCR_TOPK_MAX
        && p.top_k <= vocab) {
        unsigned int tk = 0u, above = 0u, at = 0u;
        scr_radix_topk(arow, vocab, scr_neg_inf(), p.top_k, tid, sm_hcnt, tk, above, at);
        if (tid == 0u) {
            sm_pos = 0u;
            sm_tie_used = 0u;
            sm_tie_need = (p.top_k > above) ? (p.top_k - above) : 0u;
        }
        __syncthreads();
        if (at > 0u) {
            for (unsigned int i = tid; i < vocab; i += SCR_THREADS) {
                float av = arow[i];
                if (!isfinite(av)) continue;
                unsigned int key = scr_key(av);
                if (key > tk) {
                    unsigned int pos = atomicAdd(&sm_pos, 1u);
                    if (pos < p.top_k) sm_ids[pos] = i;
                } else if (key == tk) {
                    if (atomicAdd(&sm_tie_used, 1u) < sm_tie_need) {
                        unsigned int pos = atomicAdd(&sm_pos, 1u);
                        if (pos < p.top_k) sm_ids[pos] = i;
                    }
                }
            }
        }
        __syncthreads();
        unsigned int got = sm_pos < p.top_k ? sm_pos : p.top_k;
        for (unsigned int j = warp; j < got; j += SCR_WARPS) {
            float zv = scr_exact_one(w, xrow, k, sm_ids[j]);
            if (lane == 0u) sm_z[j] = zv;
        }
        __syncthreads();
        if (tid == 0u) {
            bool ok = (got == p.top_k);
            float zmin = __uint_as_float(0x7f800000u);
            float zmax = scr_neg_inf();
            for (unsigned int j = 0u; j < got; ++j) {
                float zv = sm_z[j];
                if (!isfinite(zv)) ok = false;
                if (zv < zmin) zmin = zv;
                if (zv > zmax) zmax = zv;
            }
            float thr = fmaxf(zmin, scr_floor(zmax, p.temp, p.min_p_ln));
            ok = ok && isfinite(thr);
            modes[req] = ok ? SCR_MODE_SPARSE : SCR_MODE_FULL;
            thresh[req] = thr;
            overflow[req] = ok ? 0u : 1u;
        }
        return;
    }

    // All other T > 0 rows use exact scr_floor(z_seed, temp, min_p_ln).
    float z;
    bool ok = scr_seed_best(w, xrow, pairs, tiles, vocab, k, sm_rv, sm_ri, z);
    if (tid == 0u) {
        float thr = scr_floor(z, p.temp, p.min_p_ln);
        ok = ok && isfinite(thr);
        modes[req] = ok ? SCR_MODE_SPARSE : SCR_MODE_FULL;
        thresh[req] = thr;
        overflow[req] = ok ? 0u : 1u;
    }
}

// Stage 2: exact BF16 rescore of surviving rows across tiles.
extern "C" __global__ __launch_bounds__(SCR_THREADS, 2) void screen_rescore(
    const unsigned short* w, const float* ab, const ScrParam* params, const unsigned int* modes,
    const float* thresh, unsigned int* counts, unsigned int* overflow, unsigned int* cand_id,
    float* cand_val, unsigned int* tile_pairs, unsigned int n_req, unsigned int plan_rows,
    unsigned int vocab, unsigned int k) {
    __shared__ float sv[SCR_MASK * SCR_WARPS];
    __shared__ unsigned int si[SCR_MASK * SCR_WARPS];
    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int last = min((blockIdx.x + 1u) * SCR_TILE, vocab);
    float* bv = sv + warp * SCR_MASK;
    unsigned int* bi = si + warp * SCR_MASK;
    bv[lane] = scr_neg_inf();
    bi[lane] = vocab;
    __syncwarp();

    unsigned long long a_off = static_cast<unsigned long long>(plan_rows) * k;
    const float* a_base = ab + a_off;
    const float* b_base = a_base + static_cast<unsigned long long>(plan_rows) * vocab;
    for (unsigned int g = blockIdx.x * SCR_TILE + warp * 32u; g < last; g += SCR_WARPS * 32u) {
        unsigned int id = g + lane;
        unsigned int want = 0u;
        for (unsigned int q = 0u; q < n_req; ++q) {
            unsigned int m = modes[q];
            if (m == SCR_MODE_FULL
                || (m == SCR_MODE_SPARSE && atomicAdd(&overflow[q], 0u) != 0u)) {
                continue;
            }
            if (id >= last) continue;
            unsigned int r = params[q].row;
            unsigned long long idx = static_cast<unsigned long long>(r) * vocab + id;
            float u = a_base[idx] + b_base[idx];
            float f = thresh[q];
            bool need = !(u < f) || !isfinite(u) || !isfinite(f);
            want |= static_cast<unsigned int>(need) << q;
        }
        for (unsigned int any = __ballot_sync(0xffffffffu, want != 0u); any != 0u; any &= any - 1u) {
            unsigned int j = __ffs(any) - 1u;
            unsigned int qmask = __shfl_sync(0xffffffffu, want, j);
            unsigned int vid = g + j;
            unsigned int rem = qmask;
            while (rem != 0u) {
                unsigned int qids[SCR_ROWS];
                unsigned int rmap[SCR_ROWS];
                unsigned int cnt = 0u;
                while (rem != 0u && cnt < SCR_ROWS) {
                    unsigned int q = __ffs(rem) - 1u;
                    rem &= rem - 1u;
                    qids[cnt] = q;
                    rmap[cnt] = params[q].row;
                    ++cnt;
                }
                float acc[SCR_ROWS];
                scr_exact_group(w, ab, rmap, cnt, k, vid, acc);
                if (lane == 0u) {
                    for (unsigned int c = 0u; c < cnt; ++c) {
                        unsigned int q = qids[c];
                        unsigned int m = modes[q];
                        if (m == SCR_MODE_GREEDY) {
                            scr_max_upd(acc[c], vid, bv[q], bi[q]);
                        } else if (m == SCR_MODE_SPARSE) {
                            unsigned int cap = vocab < SCR_CAP ? vocab : SCR_CAP;
                            unsigned int pos = atomicAdd(&counts[q], 1u);
                            if (pos < cap) {
                                unsigned long long out_at =
                                    static_cast<unsigned long long>(q) * cap + pos;
                                cand_id[out_at] = vid;
                                cand_val[out_at] = acc[c];
                            } else {
                                atomicExch(&overflow[q], 1u);
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < n_req) {
        unsigned int q = threadIdx.x;
        float v = scr_neg_inf();
        unsigned int b = vocab;
        for (unsigned int j = q; j < SCR_WARPS * SCR_MASK; j += SCR_MASK) {
            scr_max_upd(sv[j], si[j], v, b);
        }
        unsigned long long at =
            (static_cast<unsigned long long>(q) * gridDim.x + blockIdx.x) * 2ull;
        tile_pairs[at] = __float_as_uint(v);
        tile_pairs[at + 1ull] = b;
    }
}

// Exact ascending-id radix draw over unsorted survivors <= SCR_CAP.
__device__ __forceinline__ void scr_radix_draw(
    const unsigned int* ids, const float* vals, unsigned int len, float floor_v, float max_val,
    float scale, const ScrParam& p, unsigned int argmax_id, unsigned int tid,
    unsigned long long* hq, ScrOut* out) {
    __shared__ unsigned long long sm_total;
    __shared__ unsigned long long sm_held;
    unsigned long long my_total = 0ull, my_held = 0ull;
    for (unsigned int i = tid; i < len; i += SCR_THREADS) {
        float v = vals[i];
        if (!isfinite(v) || v < floor_v) continue;
        unsigned long long w = scr_fix(scr_weight(v, max_val, p.temp), scale);
        my_total += w;
        if (ids[i] == p.draft) my_held += w;
    }
    hq[tid] = my_total;
    __syncthreads();
    if (tid == 0u) {
        unsigned long long t = 0ull;
        for (unsigned int i = 0u; i < SCR_THREADS; ++i) t += hq[i];
        out->total = t;
        sm_total = t;
    }
    __syncthreads();
    hq[tid] = my_held;
    __syncthreads();
    if (tid == 0u) {
        unsigned long long h = 0ull;
        for (unsigned int i = 0u; i < SCR_THREADS; ++i) h += hq[i];
        out->held = h;
        sm_held = h;
    }
    __syncthreads();
    unsigned long long total = sm_total;
    unsigned long long held = sm_held;
    bool cut = held > 0ull && total > held;
    unsigned long long rem_goal = scr_goal(p.unit, cut ? total - held : total);
    unsigned int prefix = 0u;
    bool ok = true;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        unsigned int mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hq[tid] = 0ull;
        __syncthreads();
        for (unsigned int i = tid; i < len; i += SCR_THREADS) {
            float v = vals[i];
            unsigned int id = ids[i];
            if (!isfinite(v) || v < floor_v || (cut && id == p.draft)) continue;
            if ((id & mask) != prefix) continue;
            unsigned long long w = scr_fix(scr_weight(v, max_val, p.temp), scale);
            atomicAdd(&hq[(id >> shift) & 0xffu], w);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned long long acc = 0ull;
            unsigned int picked = 0u;
            unsigned int found = 0u;
            for (unsigned int b = 0u; b < SCR_BINS; ++b) {
                unsigned long long c = hq[b];
                if (rem_goal < acc + c) {
                    picked = b;
                    rem_goal -= acc;
                    found = 1u;
                    break;
                }
                acc += c;
            }
            hq[0] = picked;
            hq[1] = rem_goal;
            hq[2] = found;
        }
        __syncthreads();
        if (hq[2] == 0ull) {
            ok = false;
            break;
        }
        prefix |= static_cast<unsigned int>(hq[0]) << shift;
        rem_goal = hq[1];
        __syncthreads();
    }
    if (tid == 0u) {
        out->id = ok ? prefix : argmax_id;
        out->pad = 0u;
    }
}

// Stage 3: exact finish per row over compacted survivors.
extern "C" __global__ __launch_bounds__(SCR_THREADS, 2) void screen_finish(
    const ScrParam* params, const unsigned int* modes, const unsigned int* counts,
    unsigned int* overflow, const unsigned int* cand_id, const float* cand_val,
    const unsigned int* tile_pairs, ScrOut* out, unsigned int vocab, unsigned int tiles) {
    __shared__ float sm_val[SCR_EXACT];
    __shared__ unsigned int sm_id[SCR_EXACT];
    __shared__ unsigned int sm_hcnt[SCR_BINS];
    __shared__ unsigned long long sm_hq[SCR_BINS];
    __shared__ float sm_rv[SCR_WARPS];
    __shared__ unsigned int sm_ri[SCR_WARPS];
    __shared__ unsigned int sm_cnt;
    __shared__ unsigned int sm_pos;
    __shared__ float sm_max;
    __shared__ unsigned int sm_arg;

    unsigned int q = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (overflow[q] != 0u) {
        if (tid == 0u) scr_zero(&out[q]);
        return;
    }
    ScrParam p = params[q];
    unsigned int m = modes[q];

    if (m == SCR_MODE_GREEDY) {
        float bv = scr_neg_inf();
        unsigned int bi = vocab;
        const unsigned int* tp = tile_pairs + static_cast<unsigned long long>(q) * tiles * 2ull;
        for (unsigned int t = tid; t < tiles; t += SCR_THREADS) {
            scr_max_upd(__uint_as_float(tp[2u * t]), tp[2u * t + 1u], bv, bi);
        }
        scr_block_max(bv, bi, sm_rv, sm_ri);
        if (tid == 0u) scr_one(&out[q], bi < vocab ? bi : 0u, p.draft, 1ull);
        return;
    }

    unsigned int cap = vocab < SCR_CAP ? vocab : SCR_CAP;
    unsigned int len = counts[q];
    const unsigned int* ids = cand_id + static_cast<unsigned long long>(q) * cap;
    const float* vals = cand_val + static_cast<unsigned long long>(q) * cap;
    float best = scr_neg_inf();
    unsigned int arg = vocab;
    for (unsigned int i = tid; i < len; i += SCR_THREADS) scr_max_upd(vals[i], ids[i], best, arg);
    scr_block_max(best, arg, sm_rv, sm_ri);
    if (tid == 0u) {
        sm_max = best;
        sm_arg = arg < vocab ? arg : 0u;
        sm_cnt = 0u;
        sm_pos = 0u;
    }
    __syncthreads();

    float max_val = sm_max;
    unsigned int argmax_id = sm_arg;
    if (!isfinite(max_val)) {
        if (tid == 0u) {
            overflow[q] = 1u;
            scr_zero(&out[q]);
        }
        return;
    }
    int bits = 0;
    while (bits < 32 && (vocab >> bits) != 0u) ++bits;
    float scale = ldexpf(1.0f, 63 - bits);
    float floor_v = scr_floor(max_val, p.temp, p.min_p_ln);

    unsigned int mine = 0u;
    for (unsigned int i = tid; i < len; i += SCR_THREADS) {
        if (isfinite(vals[i]) && vals[i] >= floor_v) ++mine;
    }
    atomicAdd(&sm_cnt, mine);
    __syncthreads();
    unsigned int n = sm_cnt;
    if (n == 0u) {
        if (tid == 0u) {
            overflow[q] = 1u;
            scr_zero(&out[q]);
        }
        return;
    }
    if (n == 1u) {
        if (tid == 0u) scr_one(&out[q], argmax_id, p.draft, scr_fix(1.0f, scale));
        return;
    }

    unsigned int lo = 0u;
    if (n > SCR_EXACT) {
        if (p.top_k == 0u && p.top_p >= 1.0f) {
            scr_radix_draw(
                ids, vals, len, floor_v, max_val, scale, p, argmax_id, tid, sm_hq, &out[q]);
            return;
        }
        if (p.top_k == 0u || p.top_k > SCR_EXACT) {
            if (tid == 0u) {
                overflow[q] = 1u;
                scr_zero(&out[q]);
            }
            return;
        }
        unsigned int tk = 0u, above = 0u, at = 0u;
        scr_radix_topk(vals, len, floor_v, p.top_k, tid, sm_hcnt, tk, above, at);
        if (above + at > SCR_EXACT) {
            if (tid == 0u) {
                overflow[q] = 1u;
                scr_zero(&out[q]);
            }
            return;
        }
        lo = tk;
    }

    for (unsigned int i = tid; i < len; i += SCR_THREADS) {
        float v = vals[i];
        if (isfinite(v) && v >= floor_v && scr_key(v) >= lo) {
            unsigned int pos = atomicAdd(&sm_pos, 1u);
            sm_val[pos] = v;
            sm_id[pos] = ids[i];
        }
    }
    __syncthreads();
    unsigned int g = sm_pos;
    if (tid >= g) {
        sm_val[tid] = scr_neg_inf();
        sm_id[tid] = 0xffffffffu;
    }
    __syncthreads();
    unsigned int width = 2u;
    while (width < g) width <<= 1u;
    scr_sort_256(sm_val, sm_id, tid, false, width);

    unsigned int keep = g;
    if (p.top_k > 0u && p.top_k < keep) keep = p.top_k;
    bool by_p = p.top_p < 1.0f && keep > 1u;
    if (by_p) {
        sm_hq[tid] = (tid < keep) ? scr_fix(scr_weight(sm_val[tid], max_val, p.temp), scale) : 0ull;
    }
    __syncthreads();
    if (tid == 0u) {
        if (by_p) {
            unsigned long long total = 0ull;
            for (unsigned int i = 0u; i < keep; ++i) total += sm_hq[i];
            unsigned long long need = scr_need(p.top_p, total);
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
        if (tid == 0u) scr_one(&out[q], sm_id[0], p.draft, scr_fix(1.0f, scale));
        return;
    }
    if (tid >= keep) sm_id[tid] = 0xffffffffu;
    __syncthreads();
    width = 2u;
    while (width < keep) width <<= 1u;
    scr_sort_256(sm_val, sm_id, tid, true, width);
    sm_hq[tid] = (tid < keep) ? scr_fix(scr_weight(sm_val[tid], max_val, p.temp), scale) : 0ull;
    __syncthreads();
    if (tid == 0u) {
        unsigned long long total = 0ull, held = 0ull;
        for (unsigned int i = 0u; i < keep; ++i) {
            total += sm_hq[i];
            if (sm_id[i] == p.draft) held = sm_hq[i];
        }
        bool cut = held > 0ull && total > held;
        unsigned long long goal = scr_goal(p.unit, cut ? total - held : total);
        unsigned long long acc = 0ull;
        unsigned int pick = argmax_id;
        for (unsigned int i = 0u; i < keep; ++i) {
            if (cut && sm_id[i] == p.draft) continue;
            acc += sm_hq[i];
            if (goal < acc) {
                pick = sm_id[i];
                break;
            }
        }
        out[q].total = total;
        out[q].held = held;
        out[q].id = pick;
        out[q].pad = 0u;
    }
}

// Fallback: exact BF16 row logits for one overflowed row.
extern "C" __global__ __launch_bounds__(SCR_THREADS) void screen_fallback_row(
    const unsigned short* w, const float* ab, float* logits_out, unsigned int row,
    unsigned int vocab, unsigned int k) {
    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int vid = blockIdx.x * SCR_WARPS + warp;
    if (vid >= vocab) return;
    const float* xrow = ab + static_cast<unsigned long long>(row) * k;
    float z = scr_exact_one(w, xrow, k, vid);
    if (lane == 0u) logits_out[vid] = z;
}
