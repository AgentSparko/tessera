// Split-width CUDA and ROCm radix top-k for wide rows.
#include <tessera/1/core>

using namespace tessera;

// The rule defines each TOPK_ name this text reads.
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
#ifndef TOPK_BF16
#define TOPK_BF16 0
#endif
#if defined(TESSERA_CUDA)
#define TOPK_BOUNDS(NT, MG) __launch_bounds__(NT, MG)
#define TOPK_SYM(N) TOPK_CUDA_SYM(N)
#elif defined(ROCM_TOPK_WAVES) && ROCM_TOPK_WAVES > 0
#define TOPK_BOUNDS(NT, MG) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_TOPK_WAVES, 16)))
#define TOPK_SYM(N) rocm_topk_##N
#else
#define TOPK_BOUNDS(NT, MG) __launch_bounds__(NT)
#define TOPK_SYM(N) rocm_topk_##N
#endif
#if TOPK_BF16
#define TOPK_CUDA_SYM(N) tessera_topk_bf16_##N
using TopkIn = u16;
#else
#define TOPK_CUDA_SYM(N) tessera_topk_##N
using TopkIn = float;
#endif
constexpr u32 TOPK_WARPS = TOPK_THREADS / 32u, TOPK_HDR = 4u + 2u * TOPK_MAX_SPLITS, TOPK_ROW_EQ_MAX = TOPK_ROW_BUF / 2u;
#if defined(TESSERA_CUDA)
template <typename T> static __device__ __forceinline__ T topk_ldg(const T* p) { return __ldg(p); }
static __device__ __forceinline__ u32 topk_shfl_xor(u32 v, u32 m) { return __shfl_xor_sync(0xffffffffu, v, m); }
static __device__ __forceinline__ u64 topk_shfl_xor64(u64 v, u32 m) { return __shfl_xor_sync(0xffffffffu, v, m); }
static __device__ __forceinline__ u32 topk_shfl_down(u32 v, u32 m) { return __shfl_down_sync(0xffffffffu, v, m); }
static __device__ __forceinline__ u32 topk_shfl_up(u32 v, u32 m) { return __shfl_up_sync(0xffffffffu, v, m); }
static __device__ __forceinline__ u32 topk_shfl(u32 v, u32 l) { return __shfl_sync(0xffffffffu, v, l); }
static __device__ __forceinline__ u32 topk_ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
static __device__ __forceinline__ bool topk_any(bool p) { return __any_sync(0xffffffffu, p); }
static __device__ __forceinline__ u32 topk_clz(u32 v) { return __clz(v); }
static __device__ __forceinline__ u32 topk_add_smem(u32* p, u32 v) { return atomicAdd(p, v); }
static __device__ __forceinline__ bool topk_block_or(u32 p, u32, u32*) { return __syncthreads_or(p) != 0; }
#else
template <typename T> static __device__ __forceinline__ T topk_ldg(const T* p) { return *p; }
static __device__ __forceinline__ u32 topk_shfl_xor(u32 v, u32 m) { return prim::wave_xor_u32(v, m); }
static __device__ __forceinline__ u64 topk_shfl_xor64(u64 v, u32 m) { return u64(prim::wave_xor_u32(u32(v), m)) | (u64(prim::wave_xor_u32(u32(v >> 32u), m)) << 32u); }
static __device__ __forceinline__ u32 topk_shfl(u32 v, u32 l) { return __builtin_bit_cast(u32, __builtin_amdgcn_ds_bpermute(static_cast<int>(l << 2u), __builtin_bit_cast(int, v))); }
static __device__ __forceinline__ u32 topk_shfl_down(u32 v, u32 m) { u32 l = __builtin_amdgcn_mbcnt_lo(~0u, 0u); return topk_shfl(v, (l + m < 32u) ? (l + m) : l); }
static __device__ __forceinline__ u32 topk_shfl_up(u32 v, u32 m) { u32 l = __builtin_amdgcn_mbcnt_lo(~0u, 0u); return topk_shfl(v, (l >= m) ? (l - m) : l); }
static __device__ __forceinline__ u32 topk_ballot(bool p) { return static_cast<u32>(__builtin_amdgcn_ballot_w32(p)); }
static __device__ __forceinline__ bool topk_any(bool p) { return __builtin_amdgcn_ballot_w32(p) != 0u; }
static __device__ __forceinline__ u32 topk_clz(u32 v) { return static_cast<u32>(__builtin_clz(v)); }
static __device__ __forceinline__ u32 topk_add_smem(u32* p, u32 v) { return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
static __device__ __forceinline__ bool topk_block_or(u32 p, u32 tid, u32* flag) {
    if (tid == 0u) *flag = 0u;
    prim::block_sync();
    bool w = topk_any(p != 0u);
    if ((tid & 31u) == 0u && w) topk_add_smem(flag, 1u);
    prim::block_sync();
    bool r = (*flag != 0u);
    prim::block_sync();
    return r;
}
#endif
static __device__ __forceinline__ bool topk_aligned(const TopkIn* xr) { return (reinterpret_cast<u64>(xr) & (TOPK_BF16 ? 7ull : 15ull)) == 0ull; }
#if TOPK_BF16
static __device__ __forceinline__ float topk_rd1(const TopkIn* xr, u32 i) { return __uint_as_float(u32(topk_ldg(xr + i)) << 16u); }
static __device__ __forceinline__ float4 topk_rd4(const TopkIn* xr, u32 q) {
    uint2 v = topk_ldg(reinterpret_cast<const uint2*>(xr) + q);
    return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xffff0000u));
}
#else
static __device__ __forceinline__ float topk_rd1(const TopkIn* xr, u32 i) { return topk_ldg(xr + i); }
static __device__ __forceinline__ float4 topk_rd4(const TopkIn* xr, u32 q) { return topk_ldg(reinterpret_cast<const float4*>(xr) + q); }
#endif

static __device__ __forceinline__ u32 topk_float_key(float v) {
    u32 b = __float_as_uint(v), mag = b & 0x7fffffffu;
    bool valid = (mag <= 0x7f800000u) && (b != 0xff800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}
static __device__ __forceinline__ void topk_split_bounds(u32 width, u32 splits, u32 s, u32& lo, u32& hi) {
    u32 per = (((width + splits - 1u) / splits) + 3u) & ~3u;
    lo = (s * per < width) ? (s * per) : width; hi = (lo + per < width) ? (lo + per) : width;
}
static __device__ __forceinline__ u32 topk_cand_stride(u32 k) { return TOPK_HDR + 2u * k + 2u * TOPK_CAND_CAP; }
static __device__ __forceinline__ void topk_hist_bin(u32* sm_hist, u32 d, u32& run_b, u32& run_c) {
    if (d == run_b) { run_c += 1u; return; }
    if (run_c > 0u) topk_add_smem(sm_hist + run_b, run_c);
    run_b = d; run_c = 1u;
}
template <u32 SHIFT>
static __device__ __forceinline__ void topk_hist_emit4(u32* sm_hist, float4 v, u32& run_b, u32& run_c) {
    u32 ks[4] = {topk_float_key(v.x), topk_float_key(v.y), topk_float_key(v.z), topk_float_key(v.w)};
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) if (ks[j] != 0u) topk_hist_bin(sm_hist, ks[j] >> SHIFT, run_b, run_c);
}

template <u32 SHIFT = 21u, u32 BINS = TOPK_BINS, u32 TH = TOPK_THREADS>
static __device__ __forceinline__ void topk_hist_span(
    const TopkIn* xr, u32 lo, u32 hi, u32* sm_hist, u32 tid) {
    if (lo >= hi) return;
    u32 run_b = BINS, run_c = 0u;
    if (topk_aligned(xr)) {
        u32 lo4 = lo >> 2u, hi4 = hi >> 2u, q = lo4 + tid;
        for (; q + TH < hi4; q += TH * 2u) {
            topk_hist_emit4<SHIFT>(sm_hist, topk_rd4(xr, q), run_b, run_c);
            topk_hist_emit4<SHIFT>(sm_hist, topk_rd4(xr, q + TH), run_b, run_c);
        }
        if (q < hi4) topk_hist_emit4<SHIFT>(sm_hist, topk_rd4(xr, q), run_b, run_c);
        u32 tail = hi4 << 2u;
        if (tail + tid < hi) {
            u32 k = topk_float_key(topk_rd1(xr, tail + tid));
            if (k != 0u) topk_hist_bin(sm_hist, k >> SHIFT, run_b, run_c);
        }
    } else {
        for (u32 i = lo + tid; i < hi; i += TH) {
            u32 k = topk_float_key(topk_rd1(xr, i));
            if (k != 0u) topk_hist_bin(sm_hist, k >> SHIFT, run_b, run_c);
        }
    }
    if (run_c > 0u) topk_add_smem(sm_hist + run_b, run_c);
}

static __device__ __forceinline__ void topk_masked_key(
    u32* sm_hist, u32 key, u32 pfx, u32 msk, u32 shift, u32 bmask,
    u32& run_b, u32& run_c, u32& bmin, u32& bmax) {
    if (key != 0u && (key & msk) == pfx) {
        if (key < bmin) bmin = key;
        if (key > bmax) bmax = key;
        topk_hist_bin(sm_hist, (key >> shift) & bmask, run_b, run_c);
    }
}

template <u32 TH = TOPK_THREADS>
static __device__ __forceinline__ void topk_hist_masked(
    const TopkIn* xr, u32 width, bool aligned, u32* sm_hist, u32 pfx, u32 msk,
    u32 shift, u32 bmask, u32 tid, u32& bmin, u32& bmax) {
    u32 run_b = TOPK_BINS, run_c = 0u;
    if (aligned) {
        u32 w4 = width >> 2u;
        for (u32 q = tid; q < w4; q += TH) {
            float4 v = topk_rd4(xr, q);
            float vs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (u32 j = 0u; j < 4u; j++)
                topk_masked_key(sm_hist, topk_float_key(vs[j]), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
        }
        u32 tail = w4 << 2u;
        if (tail + tid < width)
            topk_masked_key(sm_hist, topk_float_key(topk_rd1(xr, tail + tid)), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
    } else {
        for (u32 i = tid; i < width; i += TH)
            topk_masked_key(sm_hist, topk_float_key(topk_rd1(xr, i)), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
    }
    if (run_c > 0u) topk_add_smem(sm_hist + run_b, run_c);
}

static __device__ __forceinline__ void topk_load_tile4(
    const TopkIn* xr, u32 t_base, u32 hi, bool aligned, u32 keys[4]) {
    if (aligned && t_base + 4u <= hi) {
        float4 v = topk_rd4(xr, t_base >> 2u);
        keys[0] = topk_float_key(v.x); keys[1] = topk_float_key(v.y);
        keys[2] = topk_float_key(v.z); keys[3] = topk_float_key(v.w);
    } else {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++)
            keys[j] = (t_base + j < hi) ? topk_float_key(topk_rd1(xr, t_base + j)) : 0u;
    }
}

template <u32 WARPS = TOPK_WARPS>
static __device__ __forceinline__ void topk_minmax_block(
    u32 wmin, u32 wmax, u32 tid, u32 w_min[WARPS], u32 w_max[WARPS], u32& g_min, u32& g_max) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        u32 omin = topk_shfl_xor(wmin, off), omax = topk_shfl_xor(wmax, off);
        if (omin < wmin) wmin = omin;
        if (omax > wmax) wmax = omax;
    }
    if ((tid & 31u) == 0u) { w_min[tid >> 5u] = wmin; w_max[tid >> 5u] = wmax; }
    prim::block_sync();
    if (tid == 0u) {
        u32 bmin = 0xffffffffu, bmax = 0u;
#pragma unroll
        for (u32 w = 0u; w < WARPS; w++) {
            if (w_min[w] < bmin) bmin = w_min[w];
            if (w_max[w] > bmax) bmax = w_max[w];
        }
        g_min = bmin; g_max = bmax;
    }
}

// Sums `v` over each lane group into `w_sum`.
static __device__ __forceinline__ void topk_group_sums(u32 v, u32* w_sum, u32 tid) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += topk_shfl_xor(v, off);
    if ((tid & 31u) == 0u) w_sum[tid >> 5u] = v;
    prim::block_sync();
}

// The sum of each lane group's sum.
template <u32 WARPS = TOPK_WARPS>
static __device__ __forceinline__ u32 topk_block_sum(const u32* w_sum) {
    u32 sum = 0u;
#pragma unroll
    for (u32 w = 0u; w < WARPS; w++) sum += w_sum[w];
    return sum;
}

template <u32 WARPS = TOPK_WARPS>
struct TopkFindSmem {
    u32 w_sum[WARPS];
    u32 win_w, need_w, above_w, win_t, need_t, above_t;
};

template <u32 WARPS = TOPK_WARPS>
static __device__ __forceinline__ bool topk_hist_find(
    const u32* hist, u32 per_t, TopkFindSmem<WARPS>& fs, u32 tid, u32 need_in,
    u32& out_fin, u32& out_b, u32& out_c, u32& out_need, u32& out_above) {
    u32 base = tid * per_t, sum = 0u;
    const uint4* h4 = reinterpret_cast<const uint4*>(hist + base);
    if ((per_t & 3u) == 0u) {
        for (u32 j = 0u; j < (per_t >> 2u); j++) { uint4 v = h4[j]; sum += v.x + v.y + v.z + v.w; }
    } else {
        for (u32 j = 0u; j < per_t; j++) sum += hist[base + j];
    }
    topk_group_sums(sum, fs.w_sum, tid);
    if (tid == 0u) {
        u32 fin = topk_block_sum<WARPS>(fs.w_sum);
        fs.win_w = WARPS; fs.need_w = fin;
        if (fin >= need_in && need_in > 0u) {
            u32 need = need_in, above = 0u, win_w = 0u;
            for (u32 rev = 0u; rev < WARPS; rev++) {
                u32 w = WARPS - 1u - rev, c = fs.w_sum[w];
                if (need > c) { need -= c; above += c; } else { win_w = w; break; }
            }
            fs.win_w = win_w; fs.need_w = need; fs.above_w = above;
        }
    }
    prim::block_sync();
    u32 win_w = fs.win_w;
    if (win_w >= WARPS) { if (tid == 0u) out_fin = fs.need_w; return false; }
    if ((tid >> 5u) == win_w) {
        u32 lane = tid & 31u, rev_s = sum;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 n = topk_shfl_down(rev_s, off);
            if (lane + off < 32u) rev_s += n;
        }
        u32 need_w = fs.need_w;
        u32 win_lane = 31u - topk_clz(topk_ballot(rev_s >= need_w));
        if (lane == win_lane) {
            u32 ab = rev_s - sum;
            fs.win_t = (win_w << 5u) + win_lane; fs.need_t = need_w - ab; fs.above_t = fs.above_w + ab;
        }
    }
    prim::block_sync();
    if (tid != 0u) return false;
    out_fin = topk_block_sum<WARPS>(fs.w_sum);
    u32 need = fs.need_t, above = fs.above_t, b_base = fs.win_t * per_t;
    for (u32 rev = 0u; rev < per_t; rev++) {
        u32 b = b_base + (per_t - 1u) - rev, c = hist[b];
        if (need > c) { need -= c; above += c; }
        else { out_b = b; out_c = c; out_need = need; out_above = above; return true; }
    }
    return false;
}

// Warp-level exclusive prefix sum for packed 16-bit counters.
template <u32 WARPS = TOPK_WARPS>
static __device__ __forceinline__ u32 topk_block_scan_packed(u32 val, u32 tid, u32 sm_w[WARPS], u32& total) {
    u32 lane = tid & 31u, warp = tid >> 5u, x = val;
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 n = topk_shfl_up(x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31u) sm_w[warp] = x;
    prim::block_sync();
    u32 w_pre = 0u, tot = 0u;
#pragma unroll
    for (u32 w = 0u; w < WARPS; w++) {
        u32 wt = sm_w[w];
        if (w < warp) w_pre += wt;
        tot += wt;
    }
    total = tot;
    return w_pre + (x - val);
}

// Stage 1: per-split 11-bit top histogram via vectorized loads.
extern "C" __global__ TOPK_BOUNDS(TOPK_THREADS, TOPK_HIST_GROUPS) void TOPK_SYM(hist)(
    const TopkIn* x, u32* hist_out, u32 rows, u32 width, u32 splits, u32 live_width) {
    TESSERA_PDL(); u32 s = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (row >= rows || s >= splits) return;
    __shared__ u32 sm_hist[TOPK_BINS];
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) sm_hist[j * TOPK_THREADS + tid] = 0u;
    prim::block_sync();
    u32 scan_w = min(live_width, width);
    u32 lo, hi;
    topk_split_bounds(scan_w, splits, s, lo, hi);
    topk_hist_span(x + u64(row) * width, lo, hi, sm_hist, tid);
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(hist_out + (u64(row) * splits + s) * TOPK_BINS);
    const uint4* src = reinterpret_cast<const uint4*>(sm_hist);
    dst[tid] = src[tid]; dst[tid + TOPK_THREADS] = src[tid + TOPK_THREADS];
}

struct TopkFilterSmem {
    u32 t_tot[TOPK_THREADS], w_tot[TOPK_WARPS], w_scan[TOPK_WARPS];
    u32 finite, win_t, need_at_t, b0, total_b0, my_b0_off, gt_count, my_gt_off, any_flag;
};

// Stage 2: reduce histograms and filter candidates per split.
extern "C" __global__ TOPK_BOUNDS(TOPK_THREADS, TOPK_FILTER_GROUPS) void TOPK_SYM(filter)(
    const TopkIn* x, const u32* hist_in, u32* cand_out, u32 rows, u32 width, u32 k, u32 splits, u32 live_width) {
    TESSERA_PDL(); u32 s = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (row >= rows || s >= splits) return;
    __shared__ TopkFilterSmem sm;
    u32 b_base = tid << 3u, tot[8] = {}, pre[8] = {};
    const u32* hrow = hist_in + u64(row) * splits * TOPK_BINS + b_base;
    for (u32 sp = 0u; sp < splits; sp++) {
        const uint4* hp = reinterpret_cast<const uint4*>(hrow + u64(sp) * TOPK_BINS);
        uint4 v0 = topk_ldg(hp), v1 = topk_ldg(hp + 1u);
        u32 c[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) { tot[j] += c[j]; if (sp < s) pre[j] += c[j]; }
    }
    u32 sum8 = tot[0] + tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6] + tot[7];
    sm.t_tot[tid] = sum8;
    topk_group_sums(sum8, sm.w_tot, tid);

    if (tid == 0u) {
        u32 fin = topk_block_sum(sm.w_tot);
        sm.finite = fin;
        if (fin <= k) {
            sm.win_t = TOPK_THREADS; sm.b0 = sm.total_b0 = sm.my_b0_off = 0u; sm.gt_count = fin;
        } else {
            u32 need = k, win_w = 0u;
            for (u32 rev = 0u; rev < TOPK_WARPS; rev++) {
                u32 w = TOPK_WARPS - 1u - rev, c = sm.w_tot[w];
                if (need > c) need -= c; else { win_w = w; break; }
            }
            u32 wt = win_w << 5u, win_t = wt;
            for (u32 rev = 0u; rev < 32u; rev++) {
                u32 t = wt + 31u - rev, c = sm.t_tot[t];
                if (need > c) need -= c; else { win_t = t; break; }
            }
            sm.win_t = win_t; sm.need_at_t = need;
        }
    }
    prim::block_sync();

    if (tid == sm.win_t) {
        u32 need = sm.need_at_t;
        for (u32 rev = 0u; rev < 8u; rev++) {
            u32 j = 7u - rev, c = tot[j];
            if (need > c) need -= c;
            else { sm.b0 = b_base + j; sm.total_b0 = c; sm.my_b0_off = pre[j]; sm.gt_count = k - need; break; }
        }
    }
    prim::block_sync();

    u32 finite = sm.finite, b0 = sm.b0, total_b0 = sm.total_b0, gt_count = sm.gt_count;
    bool take_all = (finite <= k);
    bool keep_eq = !take_all && (total_b0 <= TOPK_CAND_CAP);
    u32 my_gt_part = 0u;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        if (take_all || (b_base + j) > b0) my_gt_part += pre[j];
    }
    topk_group_sums(my_gt_part, sm.w_scan, tid);
    if (tid == 0u) sm.my_gt_off = topk_block_sum(sm.w_scan);
    prim::block_sync();

    u32 stride = topk_cand_stride(k);
    u32* crow = cand_out + u64(row) * stride;
    if (s == 0u && tid == 0u) { crow[0] = gt_count; crow[1] = b0; crow[2] = total_b0; crow[3] = finite; }
    u32* gt_idx = crow + TOPK_HDR;
    u32* gt_key = gt_idx + k;
    u32* eq_idx = gt_key + k;
    u32* eq_key = eq_idx + TOPK_CAND_CAP;

    u32 scan_w = min(live_width, width);
    u32 lo, hi;
    topk_split_bounds(scan_w, splits, s, lo, hi);
    const TopkIn* xr = x + u64(row) * width;
    bool aligned = topk_aligned(xr);
    u32 run_gt = sm.my_gt_off, run_eq = sm.my_b0_off;
    u32 my_b0_min = 0xffffffffu, my_b0_max = 0u;
    constexpr u32 TILE = TOPK_THREADS * 4u;
    for (u32 base = lo; base < hi; base += TILE) {
        u32 t_base = base + (tid << 2u);
        u32 keys[4];
        topk_load_tile4(xr, t_base, hi, aligned, keys);
        bool save_eq = keep_eq || (run_eq < k);
        u32 c_gt = 0u, c_eq = 0u;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            if (take_all || (key >> 21u) > b0) c_gt += 1u;
            else if ((key >> 21u) == b0) {
                if (key < my_b0_min) my_b0_min = key;
                if (key > my_b0_max) my_b0_max = key;
                if (save_eq) c_eq += 1u;
            }
        }
        if (!topk_block_or(c_gt | c_eq, tid, &sm.any_flag)) continue;
        u32 tile_tot = 0u;
        u32 pre_p = topk_block_scan_packed(c_gt | (c_eq << 16u), tid, sm.w_scan, tile_tot);
        u32 pos_gt = run_gt + (pre_p & 0xffffu);
        u32 pos_eq = run_eq + (pre_p >> 16u);
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            u32 idx = t_base + j;
            if (take_all || (key >> 21u) > b0) {
                if (pos_gt < k) { gt_idx[pos_gt] = idx; gt_key[pos_gt] = key; }
                pos_gt += 1u;
            } else if (save_eq && (key >> 21u) == b0) {
                if (pos_eq < TOPK_CAND_CAP) { eq_idx[pos_eq] = idx; eq_key[pos_eq] = key; }
                pos_eq += 1u;
            }
        }
        run_gt += tile_tot & 0xffffu;
        run_eq += tile_tot >> 16u;
        prim::block_sync();
    }

    u32 bmin = 0xffffffffu, bmax = 0u;
    topk_minmax_block(my_b0_min, my_b0_max, tid, sm.w_tot, sm.w_scan, bmin, bmax);
    if (tid == 0u) {
        crow[4u + 2u * s] = bmin;
        crow[5u + 2u * s] = bmax;
    }
}

struct TopkFinishSmem {
    u64 pool_kv[TOPK_MAX_K];
    u32 hist[TOPK_BINS];
    TopkFindSmem<TOPK_WARPS> find;
    u32 prefix, mask, need, strict_min, thresh, need_eq, done, any_flag;
};

static __device__ __forceinline__ u64 topk_pack(u32 key, u32 idx) { return (u64(key) << 32u) | u64(~idx); }
static __device__ __forceinline__ void topk_cswap64(u64& a, u64& b, bool desc) {
    u64 lo = (a < b) ? a : b, hi = (a < b) ? b : a;
    a = desc ? hi : lo; b = desc ? lo : hi;
}
static __device__ __forceinline__ void topk_merge8(u64 v[8], bool desc) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) topk_cswap64(v[i], v[i + 4u], desc);
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) { topk_cswap64(v[i], v[i + 2u], desc); topk_cswap64(v[i + 4u], v[i + 6u], desc); }
#pragma unroll
    for (u32 i = 0u; i < 8u; i += 2u) topk_cswap64(v[i], v[i + 1u], desc);
}
static __device__ __forceinline__ void topk_sort8(u64 v[8], bool desc) {
    topk_cswap64(v[0], v[1], true); topk_cswap64(v[2], v[3], false);
    topk_cswap64(v[4], v[5], true); topk_cswap64(v[6], v[7], false);
    topk_cswap64(v[0], v[2], true); topk_cswap64(v[1], v[3], true);
    topk_cswap64(v[0], v[1], true); topk_cswap64(v[2], v[3], true);
    topk_cswap64(v[4], v[6], false); topk_cswap64(v[5], v[7], false);
    topk_cswap64(v[4], v[5], false); topk_cswap64(v[6], v[7], false);
    topk_merge8(v, desc);
}

template <u32 MAX_ST>
static __device__ __forceinline__ void topk_warp_merge64(u64& v, u32 lane, bool dir) {
#pragma unroll
    for (u32 st = MAX_ST; st > 0u; st >>= 1u) {
        u64 o = topk_shfl_xor64(v, st);
        bool want_hi = dir ^ ((lane & st) != 0u);
        v = want_hi ? ((o > v) ? o : v) : ((o < v) ? o : v);
    }
}

template <u32 MAX_ST>
static __device__ __forceinline__ void topk_merge256_local(u64 v[8], u32 lane, bool desc) {
#pragma unroll
    for (u32 st = MAX_ST; st > 0u; st >>= 1u) {
        bool want_hi = desc ^ ((lane & st) != 0u);
#pragma unroll
        for (u32 q = 0u; q < 8u; q++) {
            u64 o = topk_shfl_xor64(v[q], st);
            v[q] = want_hi ? ((o > v[q]) ? o : v[q]) : ((o < v[q]) ? o : v[q]);
        }
    }
    topk_merge8(v, desc);
}

static __device__ __forceinline__ void topk_hist_reduce(TopkFinishSmem& sm, u32 tid, u32 shift, u32 bmask) {
    u32 fin = 0u, b = 0u, c = 0u, rem = 0u, above = 0u;
    if (topk_hist_find(sm.hist, 8u, sm.find, tid, sm.need, fin, b, c, rem, above)) {
        sm.prefix |= (b << shift);
        sm.mask |= (bmask << shift);
        sm.need = rem;
        if (c == rem) {
            sm.strict_min = (sm.prefix > 0u) ? sm.prefix : 1u;
            sm.need_eq = 0u;
            sm.done = 1u;
        }
    }
    prim::block_sync();
}

static __device__ __forceinline__ void topk_st_cs4(u32* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

static __device__ __forceinline__ void topk_store_256(
    u64* pool_kv, u32* out_row, u32 base, u32 lane, u32 limit, u32 first, bool aln_out,
    const u64 v[8], bool final_pass) {
    if (final_pass) {
        u32 p0 = base + lane * 8u;
        if (p0 >= limit) return;
        if (aln_out && p0 + 8u <= limit) {
            topk_st_cs4(out_row + p0, make_uint4(first + (~u32(v[0])), first + (~u32(v[1])), first + (~u32(v[2])), first + (~u32(v[3]))));
            topk_st_cs4(out_row + p0 + 4u, make_uint4(first + (~u32(v[4])), first + (~u32(v[5])), first + (~u32(v[6])), first + (~u32(v[7]))));
        } else {
#pragma unroll
            for (u32 q = 0u; q < 8u; q++) if (p0 + q < limit) out_row[p0 + q] = first + (~u32(v[q]));
        }
    } else {
#pragma unroll
        for (u32 q = 0u; q < 8u; q++) pool_kv[base + q * 32u + lane] = v[q];
    }
}

template <u32 TH = TOPK_THREADS>
static __device__ __forceinline__ void topk_bitonic_sort(
    u64* pool_kv, u32 count, u32 width, u32 tid, u32* out_row, u32 limit, u32 first) {
    if (count == 0u) return;
    if (count == 1u) { if (tid == 0u && limit > 0u) out_row[0] = first + (~u32(pool_kv[0])); return; }
    bool aln_out = (reinterpret_cast<u64>(out_row) & 15ull) == 0ull;
    constexpr u32 WARPS = TH / 32u;
    u32 cap = 32u;
    while (cap < count) cap <<= 1u;
    u64 pad = topk_pack(0u, width);
    for (u32 p = count + tid; p < cap; p += TH) pool_kv[p] = pad;
    prim::block_sync();

    u32 lane = tid & 31u, warp = tid >> 5u;
    if (cap >= 256u) {
        constexpr u32 wstep = WARPS * 256u;
        constexpr bool fuse256 =
            ((wstep & (wstep - 1u)) == 0u) && (TOPK_MAX_K <= wstep) && (TOPK_ROW_EQ_MAX <= wstep);
        for (u32 base = warp * 256u; base < cap; base += wstep) {
            u64 v[8];
#pragma unroll
            for (u32 q = 0u; q < 8u; q++) v[q] = pool_kv[base + q * 32u + lane];
            topk_sort8(v, (lane & 1u) == 0u);
            topk_merge256_local<1u>(v, lane, (lane & 2u) == 0u);
            topk_merge256_local<2u>(v, lane, (lane & 4u) == 0u);
            topk_merge256_local<4u>(v, lane, (lane & 8u) == 0u);
            topk_merge256_local<8u>(v, lane, (lane & 16u) == 0u);
            topk_merge256_local<16u>(v, lane, (base & 256u) == 0u);
            topk_store_256(pool_kv, out_row, base, lane, limit, first, aln_out, v, cap == 256u);
        }
        if (cap == 256u) return;
        prim::block_sync();
        u32 pairs = cap >> 1u;
        constexpr u32 min_stride = fuse256 ? 512u : 256u;
        for (u32 size = 512u; size <= cap; size <<= 1u) {
            for (u32 stride = size >> 1u; stride >= min_stride; stride >>= 1u) {
                u32 mask = stride - 1u;
                for (u32 pair = tid; pair < pairs; pair += TH) {
                    u32 p = ((pair & ~mask) << 1u) | (pair & mask), q = p + stride;
                    u64 vp = pool_kv[p], vq = pool_kv[q];
                    bool desc = (p & size) == 0u;
                    u64 lo = (vp < vq) ? vp : vq, hi = (vp < vq) ? vq : vp;
                    pool_kv[p] = desc ? hi : lo;
                    pool_kv[q] = desc ? lo : hi;
                }
                prim::block_sync();
            }
            if constexpr (fuse256) {
                u32 base = warp * 256u;
                u64 v[8];
                if (base < cap) {
                    u32 partner = (warp ^ 1u) * 256u;
                    bool desc = (base & size) == 0u, want_hi = desc ^ ((warp & 1u) != 0u);
#pragma unroll
                    for (u32 q = 0u; q < 8u; q++) {
                        u32 off = q * 32u + lane;
                        u64 a = pool_kv[base + off], b = pool_kv[partner + off];
                        v[q] = want_hi ? ((b > a) ? b : a) : ((b < a) ? b : a);
                    }
                    topk_merge256_local<16u>(v, lane, desc);
                }
                if (size == cap) {
                    if (base < cap) topk_store_256(pool_kv, out_row, base, lane, limit, first, aln_out, v, true);
                } else {
                    prim::block_sync();
                    if (base < cap) topk_store_256(pool_kv, out_row, base, lane, limit, first, aln_out, v, false);
                    prim::block_sync();
                }
            } else {
                for (u32 base = warp * 256u; base < cap; base += wstep) {
                    u64 v[8];
#pragma unroll
                    for (u32 q = 0u; q < 8u; q++) v[q] = pool_kv[base + q * 32u + lane];
                    topk_merge256_local<16u>(v, lane, (base & size) == 0u);
                    topk_store_256(pool_kv, out_row, base, lane, limit, first, aln_out, v, size == cap);
                }
                if (size != cap) prim::block_sync();
            }
        }
        return;
    }

    if (cap == 128u) {
        if (warp == 0u) {
            u64 v[4];
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) v[q] = pool_kv[q * 32u + lane];
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
                topk_warp_merge64<1u>(v[q], lane, (lane & 2u) == 0u); topk_warp_merge64<2u>(v[q], lane, (lane & 4u) == 0u);
                topk_warp_merge64<4u>(v[q], lane, (lane & 8u) == 0u); topk_warp_merge64<8u>(v[q], lane, (lane & 16u) == 0u);
                topk_warp_merge64<16u>(v[q], lane, (q & 1u) == 0u);
            }
            topk_cswap64(v[0], v[1], true); topk_cswap64(v[2], v[3], false);
            topk_warp_merge64<16u>(v[0], lane, true); topk_warp_merge64<16u>(v[1], lane, true);
            topk_warp_merge64<16u>(v[2], lane, false); topk_warp_merge64<16u>(v[3], lane, false);
            topk_cswap64(v[0], v[2], true); topk_cswap64(v[1], v[3], true);
            topk_cswap64(v[0], v[1], true); topk_cswap64(v[2], v[3], true);
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) { topk_warp_merge64<16u>(v[q], lane, true); pool_kv[q * 32u + lane] = v[q]; }
        }
        prim::block_sync();
        for (u32 p = tid; p < limit; p += TH) out_row[p] = first + (~u32(pool_kv[p]));
        return;
    }
    for (u32 base = (tid & ~31u); base < cap; base += TH) {
        u32 p = base + lane; u64 v = pool_kv[p];
        topk_warp_merge64<1u>(v, lane, (p & 2u) == 0u); topk_warp_merge64<2u>(v, lane, (p & 4u) == 0u);
        topk_warp_merge64<4u>(v, lane, (p & 8u) == 0u); topk_warp_merge64<8u>(v, lane, (p & 16u) == 0u);
        topk_warp_merge64<16u>(v, lane, (p & 32u) == 0u);
        pool_kv[p] = v;
    }
    prim::block_sync();
    if (cap == 64u) {
        if (tid < 32u) { u64 vp = pool_kv[tid], vq = pool_kv[tid + 32u]; topk_cswap64(vp, vq, true); pool_kv[tid] = vp; pool_kv[tid + 32u] = vq; }
        prim::block_sync();
        if (tid < 64u) { u64 v = pool_kv[tid]; topk_warp_merge64<16u>(v, lane, true); pool_kv[tid] = v; }
        prim::block_sync();
    }
    for (u32 p = tid; p < limit; p += TH) out_row[p] = first + (~u32(pool_kv[p]));
}

// Keeps `key` when digit `b0` holds it.
#define TOPK_TAKE(J, IDX)                                                                         \
    if (key != 0u && (key >> 21u) == b0) {                                                        \
        keys[J] = key;                                                                            \
        idxs[J] = IDX;                                                                            \
    }

// Block-scanned ordered gather for a 4-wide tile.
template <u32 WARPS = TOPK_WARPS>
static __device__ __forceinline__ void topk_emit_ordered4(
    const u32 keys[4], const u32 idxs[4], u32 tid, u32 smin, u32 th, u32 k, u32 eq_base, u32 need_eq,
    u32 first, u32* w_sum, u32* any_flag, u64* pool_kv, u32* out_row, u32& run_gt, u32& run_eq) {
    u32 c_gt = 0u, c_eq = 0u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 key = keys[j];
        if (key == 0u) continue;
        if (key >= smin) c_gt += 1u;
        else if (need_eq > 0u && key == th) c_eq += 1u;
    }
    if (!topk_block_or(c_gt | c_eq, tid, any_flag)) return;
    u32 tile_tot = 0u;
    u32 pre_p = topk_block_scan_packed<WARPS>(c_gt | (c_eq << 16u), tid, w_sum, tile_tot);
    u32 pos_gt = run_gt + (pre_p & 0xffffu), pos_eq = run_eq + (pre_p >> 16u);
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 key = keys[j];
        if (key == 0u) continue;
        if (key >= smin) {
            if (pos_gt < k) pool_kv[pos_gt] = topk_pack(key, idxs[j]);
            pos_gt += 1u;
        } else if (need_eq > 0u && key == th) {
            if (pos_eq < need_eq) out_row[eq_base + pos_eq] = first + idxs[j];
            pos_eq += 1u;
        }
    }
    run_gt += tile_tot & 0xffffu;
    run_eq += tile_tot >> 16u;
    prim::block_sync();
}

// Stage 3: select tie-bucket winners and bitonic-sort top k.
extern "C" __global__ TOPK_BOUNDS(TOPK_THREADS, TOPK_FINISH_GROUPS) void TOPK_SYM(finish)(
    const TopkIn* x, const u32* cand_in, u32* out, u32 rows, u32 width, u32 k, u32 splits, u32 first, u32 whole, u32 live_width) {
    TESSERA_PDL(); u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    u32 scan_w = min(live_width, width);
    __shared__ TopkFinishSmem sm;

    const u32* crow = cand_in + u64(row) * topk_cand_stride(k);
    u32 gt_count = crow[0], b0 = crow[1], total_b0 = crow[2], finite = crow[3];
    const u32* gt_idx = crow + TOPK_HDR;
    const u32* gt_key = gt_idx + k;
    const u32* eq_idx = gt_key + k;
    const u32* eq_key = eq_idx + TOPK_CAND_CAP;
    u32* out_row = out + u64(row) * k;

    for (u32 p = tid; p < gt_count; p += TOPK_THREADS) {
        sm.pool_kv[p] = topk_pack(gt_key[p], gt_idx[p]);
    }
    prim::block_sync();

    u32 above = gt_count, need_eq = 0u;
    if (finite > k) {
        u32 want = k - gt_count;
        u32 g_min = 0xffffffffu, g_max = 0u;
        for (u32 sp = 0u; sp < splits; sp++) {
            u32 smin = crow[4u + 2u * sp];
            u32 smax = crow[5u + 2u * sp];
            if (smin < g_min) g_min = smin;
            if (smax > g_max) g_max = smax;
        }
        bool all_b0_tied = (g_min == g_max) && (g_min != 0xffffffffu);
        if (total_b0 <= want && total_b0 <= TOPK_CAND_CAP) {
            for (u32 p = tid; p < total_b0; p += TOPK_THREADS) {
                sm.pool_kv[gt_count + p] = topk_pack(eq_key[p], eq_idx[p]);
            }
            above = gt_count + total_b0;
            prim::block_sync();
        } else if (all_b0_tied) {
            for (u32 p = tid; p < want; p += TOPK_THREADS) {
                out_row[gt_count + p] = first + eq_idx[p];
            }
            need_eq = want;
        } else {
            bool from_cand = (total_b0 <= TOPK_CAND_CAP);
            const TopkIn* xr = x + u64(row) * width;
            bool aligned = topk_aligned(xr);
            if (tid == 0u) {
                sm.prefix = b0 << 21u; sm.mask = 0xffe00000u; sm.need = want;
                sm.strict_min = 1u; sm.thresh = sm.need_eq = sm.done = 0u;
            }
            prim::block_sync();
            for (u32 pass = 0u; pass < 2u; pass++) {
                if (sm.done) break;
                u32 shift = (pass == 0u) ? 10u : 0u;
                u32 bmask = (pass == 0u) ? 2047u : 1023u;
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) sm.hist[j * TOPK_THREADS + tid] = 0u;
                prim::block_sync();
                u32 pfx = sm.prefix, msk = sm.mask;
                if (from_cand) {
                    for (u32 i = tid; i < total_b0; i += TOPK_THREADS) {
                        u32 key = eq_key[i];
                        if ((key & msk) == pfx) topk_add_smem(sm.hist + ((key >> shift) & bmask), 1u);
                    }
                } else {
                    u32 dmin = 0xffffffffu, dmax = 0u;
                    topk_hist_masked(xr, scan_w, aligned, sm.hist, pfx, msk, shift, bmask, tid, dmin, dmax);
                }
                prim::block_sync();
                topk_hist_reduce(sm, tid, shift, bmask);
            }
            if (tid == 0u && !sm.done) {
                sm.strict_min = sm.prefix + 1u;
                sm.thresh = sm.prefix;
                sm.need_eq = sm.need;
            }
            prim::block_sync();
            u32 smin = sm.strict_min, th = sm.thresh;
            need_eq = sm.need_eq;
            u32 eq_base = k - need_eq;
            u32 run_gt = gt_count, run_eq = 0u;
            u32 span = from_cand ? total_b0 : scan_w;
            constexpr u32 TILE = TOPK_THREADS * 4u;
            for (u32 base = 0u; base < span; base += TILE) {
                if (run_gt >= eq_base && run_eq >= need_eq) break;
                u32 t_base = base + (tid << 2u);
                u32 keys[4] = {0u, 0u, 0u, 0u};
                u32 idxs[4] = {0u, 0u, 0u, 0u};
                if (!from_cand) {
                    u32 ks[4];
                    topk_load_tile4(xr, t_base, span, aligned, ks);
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        u32 key = ks[j];
                        TOPK_TAKE(j, t_base + j)
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        u32 p = t_base + j;
                        if (p < span) {
                            u32 key = eq_key[p];
                            TOPK_TAKE(j, eq_idx[p])
                        }
                    }
                }
                topk_emit_ordered4(keys, idxs, tid, smin, th, k, eq_base, need_eq, first, sm.find.w_sum,
                                   &sm.any_flag, sm.pool_kv, out_row, run_gt, run_eq);
            }
            above = run_gt;
        }
    }

    topk_bitonic_sort(sm.pool_kv, above, width, tid, out_row, above, first);
    if (need_eq == 0u) {
        for (u32 p = above + tid; p < k; p += TOPK_THREADS) out_row[p] = whole;
    }
}

#undef TOPK_TAKE

template <u32 WARPS = TOPK_WARPS>
struct TopkRowSmem {
    union {
        u64 kv[TOPK_ROW_BUF];
        u32 hist[TOPK_BINS];
        u32 hist0[4096u];
    };
    TopkFindSmem<WARPS> find;
    u32 w_aux[WARPS];
    u32 prefix, mask, need, gt_count, eq_shift, eq_count, strict_min, thresh, need_eq, mode, run_packed, any_flag;
};

static __device__ __forceinline__ u32 topk_warp_alloc_packed(u32 my_packed, u32 lane, u32* counter) {
    u32 x = my_packed;
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 n = topk_shfl_up(x, off);
        if (lane >= off) x += n;
    }
    u32 tot = topk_shfl(x, 31u), base = 0u;
    if (tot > 0u && lane == 0u) base = topk_add_smem(counter, tot);
    return topk_shfl(base, 0u) + (x - my_packed);
}

static __device__ __forceinline__ u32 topk_count4(
    const u32 keys[4], u32 mode, u32 eq_shift, u32 pfx_hi, u32 smin) {
    u32 cg = 0u, ce = 0u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 key = keys[j];
        if (key == 0u) continue;
        if (mode == 3u) { u32 kh = key >> eq_shift; cg += u32(kh > pfx_hi); ce += u32(kh == pfx_hi); }
        else { cg += u32(key >= smin); }
    }
    return cg | (ce << 16u);
}

static __device__ __forceinline__ u32 topk_emit4(
    const u32 keys[4], u32 t_base, u32 mode, u32 eq_shift, u32 pfx_hi, u32 smin,
    u32 k, u32 eq_count, u32 eq_off, u64* kv, u32 pre) {
    u32 pos_gt = pre & 0xffffu, pos_eq = pre >> 16u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 key = keys[j];
        if (key == 0u) continue;
        if (mode == 3u) {
            u32 kh = key >> eq_shift;
            if (kh > pfx_hi) { if (pos_gt < k) kv[pos_gt] = topk_pack(key, t_base + j); pos_gt += 1u; }
            else if (kh == pfx_hi) { if (pos_eq < eq_count) kv[eq_off + pos_eq] = topk_pack(key, t_base + j); pos_eq += 1u; }
        } else if (key >= smin) { if (pos_gt < k) kv[pos_gt] = topk_pack(key, t_base + j); pos_gt += 1u; }
    }
    return pos_gt | (pos_eq << 16u);
}

// Single-launch 1-CTA-per-row vectorized radix top-k without global scratch.
template <u32 TH>
static __device__ __forceinline__ void topk_row_body(
    const TopkIn* x, u32* out, u32 rows, u32 width, u32 k, u32 first, u32 whole, u32 live_width) {
    TESSERA_PDL(); u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    u32 scan_w = min(live_width, width);
    constexpr u32 WARPS = TH / 32u;
    __shared__ TopkRowSmem<WARPS> sm;
    const TopkIn* xr = x + u64(row) * width;
    bool aligned = topk_aligned(xr);
    u32* out_row = out + u64(row) * k;

    if (tid == 0u) {
        sm.prefix = sm.mask = sm.gt_count = sm.eq_shift = sm.eq_count = sm.thresh = sm.need_eq = sm.mode = sm.run_packed = 0u;
        sm.need = k; sm.strict_min = 1u;
    }
    prim::block_sync();

    for (u32 pass = 0u; pass < 3u; pass++) {
        if (sm.mode != 0u) break;
        u32 shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
        u32 bmask = (pass == 0u) ? 4095u : 1023u;
        u32 per_t = (pass == 0u) ? (4096u / TH) : (1024u / TH);
        uint4* h4 = reinterpret_cast<uint4*>(sm.hist0);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        u32 nq = (pass == 0u) ? 1024u : 256u;
        for (u32 j = tid; j < nq; j += TH) h4[j] = z;
        prim::block_sync();

        u32 g_min = 0xffffffffu, g_max = 0u;
        if (pass == 0u) {
            topk_hist_span<20u, 4096u, TH>(xr, 0u, scan_w, sm.hist0, tid);
            prim::block_sync();
        } else {
            u32 bmin = 0xffffffffu, bmax = 0u;
            topk_hist_masked<TH>(xr, scan_w, aligned, sm.hist0, sm.prefix, sm.mask, shift, bmask, tid, bmin, bmax);
            prim::block_sync();
            if (pass == 1u) { topk_minmax_block<WARPS>(bmin, bmax, tid, sm.find.w_sum, sm.w_aux, g_min, g_max); prim::block_sync(); }
        }

        u32 fin = 0u, b = 0u, cnt = 0u, rem = 0u, above = 0u;
        bool found = topk_hist_find<WARPS>(sm.hist0, per_t, sm.find, tid, sm.need, fin, b, cnt, rem, above);
        if (tid == 0u) {
            if (pass == 0u && fin <= k) { sm.mode = 1u; sm.gt_count = fin; sm.strict_min = 1u; sm.need_eq = 0u; }
            else if (found) {
                sm.prefix |= (b << shift); sm.mask |= (bmask << shift); sm.gt_count += above; sm.need = rem;
                if (cnt == rem) { sm.mode = 2u; sm.strict_min = (sm.prefix > 0u) ? sm.prefix : 1u; sm.need_eq = 0u; }
                else if (pass == 2u) { sm.mode = 4u; sm.strict_min = sm.prefix + 1u; sm.thresh = sm.prefix; sm.need_eq = rem; }
                else if (pass == 1u && g_min == g_max && g_min != 0xffffffffu) {
                    sm.mode = 4u; sm.strict_min = g_min + 1u; sm.thresh = g_min; sm.need_eq = rem;
                } else {
                    u32 gt_cap = 0u;
                    if (sm.gt_count > 0u) { gt_cap = 32u; while (gt_cap < sm.gt_count) gt_cap <<= 1u; }
                    if (cnt <= TOPK_ROW_EQ_MAX && gt_cap + cnt <= TOPK_ROW_BUF) {
                        sm.mode = 3u; sm.eq_shift = shift; sm.eq_count = cnt;
                    }
                }
            }
        }
        prim::block_sync();
    }

    u32 mode = sm.mode, smin = sm.strict_min, th = sm.thresh, need_eq = sm.need_eq;
    u32 eq_shift = sm.eq_shift, eq_count = sm.eq_count, pfx_hi = sm.prefix >> eq_shift;
    u32 eq_off = TOPK_ROW_BUF - eq_count, eq_base = k - need_eq, above = 0u;
    constexpr u32 TILE = TH * 4u;

    if (mode != 4u) {
        u32 lane = tid & 31u;
        for (u32 base = 0u; base < scan_w; base += TILE * 2u) {
            u32 t0 = base + (tid << 2u), t1 = t0 + TILE;
            u32 keys0[4], keys1[4] = {0u, 0u, 0u, 0u};
            topk_load_tile4(xr, t0, scan_w, aligned, keys0);
            if (t1 < scan_w) topk_load_tile4(xr, t1, scan_w, aligned, keys1);
            u32 packed = topk_count4(keys0, mode, eq_shift, pfx_hi, smin)
                       + topk_count4(keys1, mode, eq_shift, pfx_hi, smin);
            if (!topk_any(packed != 0u)) continue;
            u32 pre = topk_warp_alloc_packed(packed, lane, &sm.run_packed);
            pre = topk_emit4(keys0, t0, mode, eq_shift, pfx_hi, smin, k, eq_count, eq_off, sm.kv, pre);
            topk_emit4(keys1, t1, mode, eq_shift, pfx_hi, smin, k, eq_count, eq_off, sm.kv, pre);
        }
        prim::block_sync();
        above = sm.run_packed & 0xffffu;
    } else {
        u32 run_gt = 0u, run_eq = 0u;
        for (u32 base = 0u; base < scan_w; base += TILE) {
            if (run_gt >= eq_base && run_eq >= need_eq) break;
            u32 t_base = base + (tid << 2u), keys[4];
            topk_load_tile4(xr, t_base, scan_w, aligned, keys);
            u32 idxs[4] = {t_base, t_base + 1u, t_base + 2u, t_base + 3u};
            topk_emit_ordered4<WARPS>(keys, idxs, tid, smin, th, k, eq_base, need_eq, first, sm.find.w_sum,
                                      &sm.any_flag, sm.kv, out_row, run_gt, run_eq);
        }
        above = run_gt;
    }

    if (above > 0u) {
        topk_bitonic_sort<TH>(sm.kv, above, width, tid, out_row, above, first);
        if (mode == 3u) prim::block_sync();
    }
    if (mode == 3u) {
        for (u32 p = tid; p < eq_count; p += TH) sm.kv[p] = sm.kv[eq_off + p];
        prim::block_sync();
        topk_bitonic_sort<TH>(sm.kv, eq_count, width, tid, out_row + above, k - above, first);
    } else if (mode == 1u) {
        for (u32 p = above + tid; p < k; p += TH) out_row[p] = whole;
    }
}

#define TOPK_ROW_ENTRY(NAME, TH, MG)                                                             \
    extern "C" __global__ TOPK_BOUNDS(TH, MG) void TOPK_SYM(NAME)(                               \
        const TopkIn* x, u32* out, u32 rows, u32 width, u32 k, u32 first, u32 whole, u32 live_width) {{ \
        topk_row_body<TH>(x, out, rows, width, k, first, whole, live_width);                     \
    }}
TOPK_ROW_ENTRY(row, TOPK_THREADS, TOPK_ROW_GROUPS)
TOPK_ROW_ENTRY(row_wide, TOPK_WIDE_THREADS, TOPK_WIDE_GROUPS)
TOPK_ROW_ENTRY(row_full, TOPK_FULL_THREADS, TOPK_FULL_GROUPS)
#undef TOPK_ROW_ENTRY
#undef TOPK_BOUNDS
#undef TOPK_CUDA_SYM
#undef TOPK_SYM
#endif
