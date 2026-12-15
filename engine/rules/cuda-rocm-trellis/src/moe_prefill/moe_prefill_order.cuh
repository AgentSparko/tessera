#pragma once
#if defined(TESSERA_CUDA)
using namespace tessera;
#ifndef PF_BM
#define PF_BM 64u
#endif
#ifndef PF_DOWN_SWIZZLE
#define PF_DOWN_SWIZZLE 0u
#endif
#ifndef PF_THREADS
#define PF_THREADS 256u
#endif
namespace { constexpr u32 PF_WARPS = PF_THREADS >> 5u, PF_ORDER = 1u << 6u, PF_OUT_BF16 = 1u << 7u, PF_FCAST = 1u << 8u, PF_F16_PICK = 1u << 9u, PF_BF16_DIRECT = 1u << 10u, PF_ZERO_PHASE = 1u << 24u; }
struct pf_order { float* pick; u32* done; u32 rows, k_top; };

static __device__ __forceinline__ bool pf_down_zero(float* out, u32 rows, u32 k_top, u32 n, u32 flags) {
    if ((flags & PF_ZERO_PHASE) == 0u) return false;
    u64 elems = u64(rows / k_top) * n;
    u64 idx = u64(blockIdx.x) * u64(PF_THREADS) + threadIdx.x;
    u64 n_v4 = ((flags & PF_BF16_DIRECT) != 0u) ? (elems >> 3u) : (elems >> 2u);
    if (idx < n_v4) trellis::store_cs_v4(reinterpret_cast<uint4*>(out) + idx, make_uint4(0u, 0u, 0u, 0u));
    return true;
}
static __device__ __forceinline__ bool pf_order_tile(u32 across, u32 num_t, u32 flags, u32& bx, u32& t) {
    if ((flags & PF_ORDER) != 0u) {
        if (num_t == 0u) return false;
        u32 lin = blockIdx.y * gridDim.x + blockIdx.x;
        bx = lin / num_t; t = lin % num_t; return bx < across;
    }
    if (blockIdx.x >= across || blockIdx.y >= num_t) return false;
    if constexpr (PF_DOWN_SWIZZLE > 0u) {
        matmul::swizzle(across, num_t, blockIdx.x, blockIdx.y, bx, t, PF_DOWN_SWIZZLE);
    } else {
        bx = blockIdx.x; t = blockIdx.y;
    }
    return true;
}
static __device__ __forceinline__ void pf_order_st(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    *reinterpret_cast<float4*>(dst) = v;
#endif
}
// Counts tile routes per token and sums completed tokens.
static __device__ __forceinline__ void pf_order_finish(
    const pf_order& o, u32 ob, const u32* rids, u32 nr, float* out, u32 n, bool out_bf16) {
    __shared__ u32 toks[PF_BM], ntok;
    u32 tid = threadIdx.x, tokens = o.rows / o.k_top;
    if (tid == 0u) ntok = 0u;
    __threadfence(); prim::block_sync();
    if (tid < nr) {
        u32 m = rids[tid] / o.k_top;
        if (atomicAdd(o.done + u64(ob) * tokens + m, 1u) == o.k_top - 1u) {
            __threadfence(); toks[atomicAdd(&ntok, 1u)] = m;
        }
    }
    prim::block_sync();
    u32 done = ntok, j = tid >> 5u, lane = tid & 31u, c = lane << 2u;
    if (done == 0u) return;
    const float* base = o.pick + u64(ob) * o.rows * 128u;
    for (u32 i = j; i < done; i += PF_WARPS) {
        u32 m = toks[i]; float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (u32 s = 0u; s < o.k_top; s++) {
            float4 v = __ldcg(reinterpret_cast<const float4*>(base + u64(m * o.k_top + s) * 128u + c));
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        if (out_bf16) {
            u16* dst = reinterpret_cast<u16*>(out) + u64(m) * n + (ob << 7u) + c;
            u32 p0 = prim::to_bf16x2(acc.x, acc.y), p1 = prim::to_bf16x2(acc.z, acc.w);
            if (u64(tokens) * n >= (8ull << 20u)) asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(p0), "r"(p1) : "memory");
            else *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
        } else *reinterpret_cast<float4*>(out + u64(m) * n + (ob << 7u) + c) = acc;
        __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if ((lane & 7u) == 0u)
            for (u32 s = 0u; s < o.k_top; s++)
                asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + u64(m * o.k_top + s) * 128u + c) : "memory");
#endif
        if (lane == 0u) o.done[u64(ob) * tokens + m] = 0u;
    }
}
static __device__ __forceinline__ u32 pf_ld_acq(const u32* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
#else
    return atomicAdd(const_cast<u32*>(p), 0u);
#endif
}
static __device__ __forceinline__ u32 pf_add_acq_rel(u32* p, u32 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(p), "r"(v) : "memory");
    return prev;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}
// First CTA per output block zeroes its L2 scratch slice.
static __device__ __forceinline__ void pf_cast_init(const pf_order& o, u32 ob, u32 n, bool f16_pick, bool& mine) {
    u32* flag = o.done + (n >> 7u) + ob;
    if (threadIdx.x == 0u) mine = (pf_ld_acq(flag) != 2u) && (atomicCAS(flag, 0u, 1u) == 0u);
    prim::block_sync();
    if (!mine) return;
    u32 tokens = o.rows / o.k_top, n_v4 = tokens * (f16_pick ? 16u : 32u);
    float* base = f16_pick
        ? reinterpret_cast<float*>(reinterpret_cast<u16*>(o.pick) + u64(ob) * tokens * 128u)
        : (o.pick + u64(ob) * tokens * 128u);
    for (u32 i = threadIdx.x; i < n_v4; i += PF_THREADS)
        pf_order_st(base + (i << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
    __threadfence();
    prim::block_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (threadIdx.x == 0u) asm volatile("st.release.gpu.global.u32 [%0], 2;" :: "l"(flag) : "memory");
#else
    if (threadIdx.x == 0u) atomicExch(flag, 2u);
#endif
}
static __device__ __forceinline__ void pf_cast_wait(const pf_order& o, u32 ob, u32 n) {
    const u32* flag = o.done + (n >> 7u) + ob;
    if (threadIdx.x == 0u) {
        while (pf_ld_acq(flag) != 2u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(64u);
#endif
        }
    }
    prim::block_sync();
}
static __device__ __forceinline__ void pf_cast_empty(float* out, u32 n, u32 rows, u32 k_top, bool dual, bool out_bf16) {
    u32 n_ob = n >> 7u, across = dual ? ((n_ob + 1u) >> 1u) : n_ob;
    if (blockIdx.y != 0u || blockIdx.x >= across) return;
    u32 ob0 = dual ? (blockIdx.x << 1u) : blockIdx.x, lim = min(n_ob, ob0 + (dual ? 2u : 1u));
    u32 tokens = rows / k_top, j = threadIdx.x >> 5u, c = (threadIdx.x & 31u) << 2u;
    for (u32 ob = ob0; ob < lim; ob++)
        for (u32 m = j; m < tokens; m += PF_WARPS) {
            if (out_bf16) *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(out) + u64(m) * n + (ob << 7u) + c) = make_uint2(0u, 0u);
            else *reinterpret_cast<float4*>(out + u64(m) * n + (ob << 7u) + c) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
}
// Flushes finished f32 or f16 scratch slice and discards L2.
static __device__ __forceinline__ void pf_cast_finish(
    const pf_order& o, u32 ob, u32 num_t, float* out, u32 n, bool out_bf16, bool f16_pick, bool& last) {
    u32 tid = threadIdx.x;
    __threadfence();
    prim::block_sync();
    if (tid == 0u) last = (pf_add_acq_rel(o.done + ob, 1u) == num_t - 1u);
    prim::block_sync();
    if (!last) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.gpu;" ::: "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
    u32 tokens = o.rows / o.k_top, j = tid >> 5u, lane = tid & 31u, c = lane << 2u;
    if (f16_pick) {
        const u16* base = reinterpret_cast<const u16*>(o.pick) + u64(ob) * tokens * 128u;
        for (u32 m = j; m < tokens; m += PF_WARPS) {
            uint2 h = __ldcg(reinterpret_cast<const uint2*>(base + u64(m) * 128u + c));
            float4 v = make_float4(
                prim::from_fp16(u16(h.x)), prim::from_fp16(u16(h.x >> 16u)),
                prim::from_fp16(u16(h.y)), prim::from_fp16(u16(h.y >> 16u)));
            if (out_bf16) {
                u16* dst = reinterpret_cast<u16*>(out) + u64(m) * n + (ob << 7u) + c;
                u32 p0 = prim::to_bf16x2(v.x, v.y), p1 = prim::to_bf16x2(v.z, v.w);
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(p0), "r"(p1) : "memory");
            } else {
                float* dst = out + u64(m) * n + (ob << 7u) + c;
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
            }
            __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if ((lane & 15u) == 0u)
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(base + u64(m) * 128u + c) : "memory");
#endif
        }
    } else {
        const float* base = o.pick + u64(ob) * tokens * 128u;
        for (u32 m = j; m < tokens; m += PF_WARPS) {
            float4 v = __ldcg(reinterpret_cast<const float4*>(base + u64(m) * 128u + c));
            if (out_bf16) {
                u16* dst = reinterpret_cast<u16*>(out) + u64(m) * n + (ob << 7u) + c;
                u32 p0 = prim::to_bf16x2(v.x, v.y), p1 = prim::to_bf16x2(v.z, v.w);
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(p0), "r"(p1) : "memory");
            } else {
                float* dst = out + u64(m) * n + (ob << 7u) + c;
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
            }
            __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if ((lane & 7u) == 0u)
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(base + u64(m) * 128u + c) : "memory");
#endif
        }
    }
    prim::block_sync();
    if (tid == 0u) { o.done[ob] = 0u; o.done[(n >> 7u) + ob] = 0u; }
}
// Writes zeros for off-rank routes so tokens still complete.
static __device__ __forceinline__ void pf_order_off(
    const pf_order& o, const u32* rids, u32 nr, u32 ob0, bool has1, float* out, u32 n, bool out_bf16) {
    __shared__ u32 rids_sh[PF_BM];
    if (threadIdx.x < nr) rids_sh[threadIdx.x] = rids[threadIdx.x];
    for (u32 ob = ob0; ob < ob0 + (has1 ? 2u : 1u); ob++) {
        prim::block_sync();
        float* base = o.pick + u64(ob) * o.rows * 128u;
        for (u32 i = threadIdx.x; i < nr * 32u; i += PF_THREADS)
            pf_order_st(base + u64(rids_sh[i >> 5u]) * 128u + ((i & 31u) << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
        pf_order_finish(o, ob, rids_sh, nr, out, n, out_bf16);
    }
}
#endif
