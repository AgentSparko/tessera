// Fused multi-stream wide-residual CUDA and ROCm kernels.

#include <tessera/1/core>
#include <tessera/1/whole>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if !defined(WR_THREADS)
#define WR_THREADS 256u
#endif

#if !defined(WR_CACHE_SLOTS)
#define WR_CACHE_SLOTS 3u
#endif

constexpr u32 WR_MAX_STREAMS = 8u;

namespace {

TESSERA_FN float wr_scalar(const void* p, u32 idx, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[idx])
                : static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 wr_unpack_bf16x4(uint2 v) {
    return make_float4(
        __uint_as_float(v.x << 16u),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16u),
        __uint_as_float(v.y & 0xFFFF0000u)
    );
}

TESSERA_FN float4 wr_load4(const void* p, u64 off, bool bf16) {
    if (!bf16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    }
    return wr_unpack_bf16x4(*reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off));
}

TESSERA_FN void wr_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + off) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + off) = v;
    }
}

TESSERA_FN float wr_sig(float z) {
    return 1.0f / (1.0f + __expf(-z));
}

TESSERA_FN float4 wr_fma4(float4 a, float s, float4 b) {
    return make_float4(
        fmaf(a.x, s, b.x),
        fmaf(a.y, s, b.y),
        fmaf(a.z, s, b.z),
        fmaf(a.w, s, b.w)
    );
}

TESSERA_FN float wr_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN void wr_load_read_smem(
    const void* logit, u32 n, bool bf16, float* sm_rw
) {
    if (threadIdx.x < n) {
        sm_rw[threadIdx.x] = wr_sig(wr_scalar(logit, threadIdx.x, bf16));
    }
}

TESSERA_FN void wr_load_write_smem(
    const void* w_logit, const void* r_logit, u32 n, float w_scale, float max_forget,
    bool wb, bool rb, float* sm_ww, float* sm_ret
) {
    if (threadIdx.x < n) {
        u32 s = threadIdx.x;
        sm_ww[s] = w_scale * wr_sig(wr_scalar(w_logit, s, wb));
        sm_ret[s] = 1.0f - max_forget * wr_sig(-wr_scalar(r_logit, s, rb));
    }
}

TESSERA_FN float4 wr_mix_streams(
    const void* streams, u64 row_s, u64 off, u64 dim, u32 s_cnt, bool sb, const float* rw
) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 s = 0u; s < s_cnt; s++) {
        float4 v = wr_load4(streams, row_s + u64(s) * dim + off, sb);
        acc = wr_fma4(v, rw[s], acc);
    }
    return acc;
}

TESSERA_FN float4 wr_step_write(
    const void* streams, const void* upd, void* streams_out,
    u64 row_s, u64 row_u, u64 off, u64 dim, u32 s_cnt,
    bool sb, bool ub, bool sob, bool emit_out,
    const float* ww, const float* ret, const float* rw
) {
    float4 u = wr_load4(upd, row_u + off, ub);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u64 so = row_s + off;
    for (u32 s = 0u; s < s_cnt; s++, so += dim) {
        float4 st = wr_load4(streams, so, sb);
        float ws = ww[s];
        float rs = ret[s];
        float4 ns = make_float4(
            fmaf(st.x, rs, u.x * ws),
            fmaf(st.y, rs, u.y * ws),
            fmaf(st.z, rs, u.z * ws),
            fmaf(st.w, rs, u.w * ws)
        );
        if (emit_out) {
            if (sob) {
                uint2 pk = make_uint2(prim::to_bf16x2(ns.x, ns.y), prim::to_bf16x2(ns.z, ns.w));
                *reinterpret_cast<uint2*>(static_cast<u16*>(streams_out) + so) = pk;
                ns = wr_unpack_bf16x4(pk);
            } else {
                *reinterpret_cast<float4*>(static_cast<float*>(streams_out) + so) = ns;
            }
        }
        if (rw != nullptr) {
            acc = wr_fma4(ns, rw[s], acc);
        }
    }
    return acc;
}

TESSERA_FN void wr_store_norm4(
    void* out, const void* gain, u64 row_o, u64 off, float4 v, float inv, bool gb, bool ob
) {
    float4 g = wr_load4(gain, off, gb);
    float4 y = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
    wr_store4(out, row_o + off, y, ob);
}

TESSERA_FN void wr_sm_put(float* sm_c, u32 k, u32 tid, float4 v) {
    u32 base = k * (4u * WR_THREADS) + tid;
    sm_c[base] = v.x;
    sm_c[base + WR_THREADS] = v.y;
    sm_c[base + 2u * WR_THREADS] = v.z;
    sm_c[base + 3u * WR_THREADS] = v.w;
}

TESSERA_FN float4 wr_sm_get(const float* sm_c, u32 k, u32 tid) {
    u32 base = k * (4u * WR_THREADS) + tid;
    return make_float4(
        sm_c[base],
        sm_c[base + WR_THREADS],
        sm_c[base + 2u * WR_THREADS],
        sm_c[base + 3u * WR_THREADS]
    );
}

template <bool UseSmem>
struct WrSlotCache {
    float4 slot[WR_CACHE_SLOTS];
    TESSERA_FN WrSlotCache(float*, u32) {}
    TESSERA_FN void put(u32 k, float4 v) { slot[k] = v; }
    TESSERA_FN float4 get(u32 k) const { return slot[k]; }
};

template <>
struct WrSlotCache<true> {
    float* sm_c;
    u32 tid;
    TESSERA_FN WrSlotCache(float* s, u32 t) : sm_c(s), tid(t) {}
    TESSERA_FN void put(u32 k, float4 v) { wr_sm_put(sm_c, k, tid, v); }
    TESSERA_FN float4 get(u32 k) const { return wr_sm_get(sm_c, k, tid); }
};

template <bool Unroll, typename Fn>
TESSERA_FN void wr_for_slots(Fn&& fn) {
    if constexpr (Unroll) {
#pragma unroll
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    } else {
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    }
}

template <bool HasWrite>
TESSERA_FN void wr_norm_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out, void* streams_out,
    float* sm_c, u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    bool sb = (mask & 1u) != 0u;
    bool ub = HasWrite && ((mask >> 1u) & 1u) != 0u;
    bool sob = HasWrite && ((mask >> 7u) & 1u) != 0u;
    bool emit = HasWrite && (emit_out != 0u);

    __shared__ float rw[WR_MAX_STREAMS];
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    wr_load_read_smem(read_logit, s_cnt, ((mask >> (HasWrite ? 4u : 1u)) & 1u) != 0u, rw);
    if constexpr (HasWrite) {
        wr_load_write_smem(
            w_logit, r_logit, s_cnt, w_scale, max_forget,
            ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
        );
    }
    prim::block_sync();

    u32 d4 = dim >> 2u;
    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    __shared__ float sm[WR_THREADS / 32u];
    float ss = 0.0f;
    auto eval_vec = [&](u64 off, bool do_emit) -> float4 {
        if constexpr (HasWrite) {
            return wr_step_write(streams, upd, streams_out, row_s, row_u, off, u64(dim),
                                 s_cnt, sb, ub, sob, do_emit, ww, ret, rw);
        }
        return wr_mix_streams(streams, row_s, off, u64(dim), s_cnt, sb, rw);
    };

    if (d4 <= WR_THREADS * WR_CACHE_SLOTS) {
        WrSlotCache<HasWrite> cache(sm_c, tid);
        wr_for_slots<!HasWrite>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d4) {
                float4 v = eval_vec(u64(j) << 2u, emit);
                cache.put(k, v);
                ss += wr_sq4(v);
            }
        });
        float inv = rsqrtf(block_sum(ss, sm) / float(dim) + eps);
        bool gb = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
        bool ob = ((mask >> (HasWrite ? 6u : 3u)) & 1u) != 0u;
        wr_for_slots<!HasWrite>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d4) {
                wr_store_norm4(out, gain, row_u, u64(j) << 2u, cache.get(k), inv, gb, ob);
            }
        });
        return;
    }

    for (u32 j = tid; j < d4; j += WR_THREADS) {
        ss += wr_sq4(eval_vec(u64(j) << 2u, emit));
    }
    float inv = rsqrtf(block_sum(ss, sm) / float(dim) + eps);
    bool gb = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
    bool ob = ((mask >> (HasWrite ? 6u : 3u)) & 1u) != 0u;
    for (u32 j = tid; j < d4; j += WR_THREADS) {
        u64 off = u64(j) << 2u;
        float4 v = (HasWrite && emit)
            ? wr_mix_streams(streams_out, row_s, off, u64(dim), s_cnt, sob, rw)
            : eval_vec(off, false);
        wr_store_norm4(out, gain, row_u, off, v, inv, gb, ob);
    }
}

TESSERA_FN void wr_read_body(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d4 = dim >> 2u;
    if (row >= rows) return;
    __shared__ float rw[WR_MAX_STREAMS];
    wr_load_read_smem(read_logit, s_cnt, ((mask >> 1u) & 1u) != 0u, rw);
    prim::block_sync();
    if (j >= d4) return;
    u64 row_u = u64(row) * u64(dim);
    u64 off = u64(j) << 2u;
    float4 v = wr_mix_streams(streams, row_u * u64(s_cnt), off, u64(dim), s_cnt, (mask & 1u) != 0u, rw);
    wr_store4(out, row_u + off, v, ((mask >> 2u) & 1u) != 0u);
}

TESSERA_FN void wr_write_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d4 = dim >> 2u;
    if (row >= rows) return;
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    wr_load_write_smem(
        w_logit, r_logit, s_cnt, w_scale, max_forget,
        ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
    );
    prim::block_sync();
    if (j >= d4) return;
    u64 row_u = u64(row) * u64(dim);
    u64 off = u64(j) << 2u;
    (void)wr_step_write(
        streams, upd, out, row_u * u64(s_cnt), row_u, off, u64(dim), s_cnt,
        (mask & 1u) != 0u, ((mask >> 1u) & 1u) != 0u, ((mask >> 4u) & 1u) != 0u,
        true, ww, ret, nullptr
    );
}

}  // namespace

#if defined(TESSERA_CUDA)
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#define WR_ENTER() TESSERA_PDL()
#define WR_READ_SYM tessera_wide_read
#define WR_READ_NORM_SYM tessera_wide_read_norm
#define WR_WRITE_SYM tessera_wide_write
#define WR_WR_NORM_SYM tessera_wide_write_read_norm
#elif defined(TESSERA_HIP)
#if defined(ROCM_WR_WAVES)
#define WR_BOUNDS __launch_bounds__(WR_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_WR_WAVES, 16)))
#else
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#endif
#define WR_ENTER() ((void)0)
#define WR_READ_SYM rocm_wide_read
#define WR_READ_NORM_SYM rocm_wide_read_norm
#define WR_WRITE_SYM rocm_wide_write
#define WR_WR_NORM_SYM rocm_wide_wr_norm
#endif

// Weighted sum across wide-residual streams.
extern "C" __global__ WR_BOUNDS void WR_READ_SYM(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    WR_ENTER();
    wr_read_body(streams, read_logit, out, rows, s_cnt, dim, mask);
}

// Fused wide-residual stream read and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_READ_NORM_SYM(
    const void* streams, const void* read_logit, const void* gain, void* out,
    u32 rows, u32 s_cnt, u32 dim, float eps, u32 mask
) {
    WR_ENTER();
    wr_norm_body<false>(
        streams, nullptr, nullptr, nullptr, read_logit, gain, out, nullptr, nullptr,
        rows, s_cnt, dim, 0.0f, 0.0f, eps, 0u, mask
    );
}

// Gated wide-residual stream retention and update write.
extern "C" __global__ WR_BOUNDS void WR_WRITE_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    WR_ENTER();
    wr_write_body(streams, upd, w_logit, r_logit, out, rows, s_cnt, dim, w_scale, max_forget, mask);
}

// Fused wide-residual write, next-sublayer read, and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_WR_NORM_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out_norm, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    WR_ENTER();
    __shared__ float sm_c[WR_CACHE_SLOTS * 4u * WR_THREADS];
    wr_norm_body<true>(
        streams, upd, w_logit, r_logit, read_logit, gain, out_norm, streams_out, sm_c,
        rows, s_cnt, dim, w_scale, max_forget, eps, emit_out, mask
    );
}

#endif
