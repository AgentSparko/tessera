// RDNA 3/3.5/4 wave-cooperative picked MXFP4 decode kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#if defined(TESSERA_HIP)
using namespace tessera;
#ifdef ROCM_MX4_WAVES
#define MX4_BOUNDS(NT) __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MX4_WAVES, 16)))
#else
#define MX4_BOUNDS(NT) __launch_bounds__(NT)
#endif
namespace {
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
TESSERA_FN uint4 mx4_ld16(const u8* __restrict__ p) {
#if defined(MX4_NT) && MX4_NT
    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
TESSERA_FN uint4 mx4_ld_safe(const u8* __restrict__ w, u64 off, u64 w_total) {
    if (off + 16ull <= w_total) return mx4_ld16(w + off);
    u32 v[4] = {0u, 0u, 0u, 0u}, rem = (off < w_total) ? static_cast<u32>(w_total - off) : 0u;
    for (u32 j = 0u; j < rem; j++) v[j >> 2u] |= u32(w[off + u64(j)]) << ((j & 3u) << 3u);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
TESSERA_FN f16x2 mx4_nib2(u32 v) {
    u32 h = ((v & 0x00080008u) << 12u) | ((v & 0x00070007u) << 9u);
    constexpr f16x2 s14 = {static_cast<_Float16>(16384.0f), static_cast<_Float16>(16384.0f)};
    return __builtin_bit_cast(f16x2, h) * s14;
}
TESSERA_FN float mx4_dot8(u32 q, float sc, float4 xa, float4 xb, float acc) {
    f16x2 h04 = mx4_nib2(q), h15 = mx4_nib2(q >> 4u), h26 = mx4_nib2(q >> 8u), h37 = mx4_nib2(q >> 12u);
    float p0 = fmaf(float(h04[0]) * sc, xa.x, (float(h15[0]) * sc) * xa.y);
    float p1 = fmaf(float(h26[0]) * sc, xa.z, (float(h37[0]) * sc) * xa.w);
    float p2 = fmaf(float(h04[1]) * sc, xb.x, (float(h15[1]) * sc) * xb.y);
    float p3 = fmaf(float(h26[1]) * sc, xb.z, (float(h37[1]) * sc) * xb.w);
    return acc + ((p0 + p1) + (p2 + p3));
}
TESSERA_FN float mx4_step8(const u32* sm, u32 b_off, u32 sub_off, float4 xa, float4 xb, float acc) {
    float sc = __uint_as_float(((sm[b_off >> 2u] >> ((b_off & 3u) << 3u)) & 0xFFu) << 23u);
    u32 q_off = b_off + sub_off, wi = q_off >> 2u, sh = q_off & 3u;
    u32 q = (sh == 0u) ? sm[wi] : __builtin_amdgcn_alignbyte(sm[wi + 1u], sm[wi], sh);
    return mx4_dot8(q, sc, xa, xb, acc);
}
TESSERA_FN u32 mx4_pf_full(const u8* __restrict__ w, u64 off, u64 w_total, u32 lane, uint4& lo, uint4& hi) {
#if defined(MX4_K512)
    (void)w_total;
    lo = mx4_ld16(w + off + (u64(lane) << 4u));
    if (lane < 2u) hi = mx4_ld16(w + off + 512ull + (u64(lane) << 4u));
    return 0u;
#else
    u32 rem = static_cast<u32>(off & 15ull), tail = (rem == 0u) ? 2u : 3u;
    u64 base = off - u64(rem);
    lo = mx4_ld16(w + base + (u64(lane) << 4u));
    if (lane < tail) hi = mx4_ld_safe(w, base + 512ull + (u64(lane) << 4u), w_total);
    return rem;
#endif
}
TESSERA_FN u32 mx4_pf_tail(const u8* __restrict__ w, u64 off, u32 n_bytes, u64 w_total, u32 lane,
                           uint4& lo, uint4& hi, u32& n_vec) {
    u32 rem = static_cast<u32>(off & 15ull);
    u64 base = off - u64(rem);
    n_vec = (rem + n_bytes + 15u) >> 4u;
    bool fast = base + (u64(n_vec) << 4u) <= w_total;
    if (lane < n_vec) { u64 a = base + (u64(lane) << 4u); lo = fast ? mx4_ld16(w + a) : mx4_ld_safe(w, a, w_total); }
#if !defined(MX4_SMALL_TAIL)
    if (n_vec > 32u && lane < n_vec - 32u) {
        u64 a = base + (u64(32u + lane) << 4u);
        hi = fast ? mx4_ld16(w + a) : mx4_ld_safe(w, a, w_total);
    }
#else
    (void)hi;
#endif
    return rem;
}
TESSERA_FN float mx4_finish(float s) {
#if defined(MX4_RELU2)
#if defined(MID_BF16)
    s = prim::round_bf16(s);
#endif
#if defined(MX4_CLAMP_BITS)
    s = prim::softcap_bits(s, u32(MX4_CLAMP_BITS));
#endif
    float r = fmaxf(s, 0.0f);
    return r * r;
#else
    return s;
#endif
}
template <u32 RN, u32 STRIDE_CH>
TESSERA_FN void mx4_accum(float acc[RN], u32* sm, const mma::x_t* __restrict__ xp, const u8* __restrict__ w,
                          u64 w_row0, u32 cnt, u64 row_bytes, u64 w_total, u32 k, u32 start_ch, u32 lane,
                          bool do_tail) {
#pragma unroll
    for (u32 r = 0u; r < RN; r++) acc[r] = 0.0f;
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u), chunks = k >> 10u;
#if !defined(MX4_NO_MAIN)
    if (start_ch < chunks) {
        uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
        u32 cur_al = mx4_pf_full(w, w_row0 * row_bytes + u64(start_ch) * 544ull, w_total, lane, lo, hi);
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE_CH) {
            u64 k_base = (u64(ch) << 10u) + u64(lane << 3u);
            for (u32 r = 0u; r < cnt; r++) {
                *reinterpret_cast<uint4*>(sm + (lane << 2u)) = lo;
#if defined(MX4_K512)
                if (lane < 2u) *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) = hi;
#else
                if (lane < ((cur_al == 0u) ? 2u : 3u)) *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) = hi;
#endif
                u32 al = cur_al;
                asm volatile("" ::: "memory");
                if (r + 1u < cnt) cur_al = mx4_pf_full(w, (w_row0 + u64(r + 1u)) * row_bytes + u64(ch) * 544ull, w_total, lane, lo, hi);
                else if (ch + STRIDE_CH < chunks) cur_al = mx4_pf_full(w, w_row0 * row_bytes + u64(ch + STRIDE_CH) * 544ull, w_total, lane, lo, hi);
                float sum = acc[r];
#pragma unroll 1
                for (u32 step = 0u; step < 4u; step++) {
                    const mma::x_t* p = xp + k_base + u64(step << 8u);
                    sum = mx4_step8(sm, al + (step * 8u + lb) * 17u, sub_off, mma::load_x4(p), mma::load_x4(p + 4u), sum);
                }
                acc[r] = sum;
                asm volatile("" ::: "memory");
            }
        }
    }
#else
    (void)start_ch;
#endif
#if !defined(MX4_K1024)
    u32 rem_blks = (k & 1023u) >> 5u;
    if (do_tail && rem_blks > 0u) {
        u32 n_bytes = rem_blks * 17u, n_vec = 0u;
        u64 tail_ch = u64(chunks) * 544ull, base_k = u64(chunks) << 10u;
        uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
        u32 cur_al = mx4_pf_tail(w, w_row0 * row_bytes + tail_ch, n_bytes, w_total, lane, lo, hi, n_vec);
        for (u32 r = 0u; r < cnt; r++) {
            if (lane < n_vec) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = lo;
#if !defined(MX4_SMALL_TAIL)
            if (n_vec > 32u && lane < n_vec - 32u) *reinterpret_cast<uint4*>(sm + ((32u + lane) << 2u)) = hi;
#endif
            u32 al = cur_al;
            asm volatile("" ::: "memory");
            if (r + 1u < cnt) cur_al = mx4_pf_tail(w, (w_row0 + u64(r + 1u)) * row_bytes + tail_ch, n_bytes, w_total, lane, lo, hi, n_vec);
            float sum = acc[r];
            for (u32 blk0 = 0u; blk0 < rem_blks; blk0 += 8u) {
#if !defined(MX4_K256)
                if (blk0 + lb < rem_blks)
#endif
                {
                    const mma::x_t* p = xp + base_k + (u64(blk0) << 5u) + u64(lane << 3u);
                    sum = mx4_step8(sm, al + (blk0 + lb) * 17u, sub_off, mma::load_x4(p), mma::load_x4(p + 4u), sum);
                }
            }
            acc[r] = sum;
            asm volatile("" ::: "memory");
        }
    }
#else
    (void)do_tail;
#endif
}
template <u32 RN, bool MIX>
TESSERA_FN void mx4_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ ids,
                        const mma::o_t* __restrict__ mix_w, mma::y_t* __restrict__ out, float* __restrict__ part,
                        u32* __restrict__ cnt_buf, u32 n, u32 k, u32 count, u32 stride, u32 offset,
                        u32 repeat, u32 first, u32 k_top) {
#if !defined(MX4_REG_STEPS)
    alignas(16) __shared__ u32 sm[2][140];
#endif
    __shared__ u32 is_last;
    constexpr u32 WG_COLS = 2u * RN;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 wg_col0 = blockIdx.x * WG_COLS, col0 = wg_col0 + warp * RN, row = blockIdx.y;
    if (col0 < n) {
        u32 cnt = (n - col0 > RN) ? RN : (n - col0), raw = ids[row];
        u64 base_out = u64(row) * u64(n) + u64(col0);
        if (raw < first || (raw - first) >= count) {
            if (lane == 0u) for (u32 r = 0u; r < cnt; r++) {
                if constexpr (MIX) part[base_out + u64(r)] = 0.0f;
                else mma::store_y(out, base_out + u64(r), 0.0f);
            }
        } else {
            u64 row_bytes = u64(k >> 5u) * 17ull;
            u64 w_row0 = u64(raw - first) * u64(stride) + u64(offset) + u64(col0);
            const mma::x_t* xp = x + u64(row / repeat) * u64(k);
            float acc[RN] = {};
#if defined(MX4_REG_STEPS)
            // Four lanes share each 17-byte block.
            u32 sub_off = 1u + ((lane & 3u) << 2u);
#pragma unroll MX4_REG_STEPS
            for (u32 i = 0u; i < MX4_REG_GROUPS; i++) {
                const mma::x_t* p = xp + u64(i) * 256ull + u64(lane * 8u);
                float4 xa = mma::load_x4(p), xb = mma::load_x4(p + 4u);
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    const u8* b = w + (w_row0 + u64(r)) * row_bytes + u64(i) * 136ull + u64(lane >> 2u) * 17ull;
                    u32 q;
                    __builtin_memcpy(&q, b + sub_off, 4u);
                    acc[r] = mx4_dot8(q, __uint_as_float(u32(*b) << 23u), xa, xb, acc[r]);
                }
            }
#else
            u64 w_total = u64(count) * u64(stride) * row_bytes;
            mx4_accum<RN, 1u>(acc, sm[warp], xp, w, w_row0, cnt, row_bytes, w_total, k, 0u, lane, true);
#endif
            float wt = MIX ? mma::load_o(mix_w, u64(row)) : 1.0f;
#pragma unroll
            for (u32 r = 0u; r < RN; r++) if (r < cnt) {
                float v = prim::wave_sum_f32(acc[r]);
                if (lane == 0u) {
                    if constexpr (MIX) {
#if defined(MID_BF16)
                        v = prim::round_bf16(v);
#endif
                        part[base_out + u64(r)] = v * wt;
                    } else { mma::store_y(out, base_out + u64(r), mx4_finish(v)); }
                }
            }
        }
    }
    if constexpr (!MIX) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    prim::block_sync();
    u32 tok = row / k_top;
    if (threadIdx.x == 0u) {
        u64 across = (u64(n) + u64(WG_COLS - 1u)) / u64(WG_COLS);
        u64 cidx = u64(tok) * across + u64(blockIdx.x);
        is_last = (prim::fetch_add_gpu(cnt_buf + cidx, 1u) + 1u == k_top) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt_buf + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    u32 wg_cnt = (n - wg_col0 > WG_COLS) ? WG_COLS : (n - wg_col0);
    if (threadIdx.x < wg_cnt) {
        u32 c = wg_col0 + threadIdx.x;
        float sum = 0.0f;
        u64 base = u64(tok * k_top) * u64(n) + u64(c);
        for (u32 s = 0u; s < k_top; s++) sum += part[base + u64(s) * u64(n)];
        mma::store_y(out, u64(tok) * u64(n) + u64(c), sum);
    }
}
}  // namespace
#define MX4_DIR_DEF(NAME, RN) extern "C" __global__ MX4_BOUNDS(64) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) { mx4_run<RN, false>(x, w, ids, nullptr, out, nullptr, nullptr, n, k, count, stride, offset, repeat, first, 0u); }
#define MX4_MIX_DEF(NAME, RN) extern "C" __global__ MX4_BOUNDS(64) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ ids, const mma::o_t* __restrict__ mix_w, mma::y_t* __restrict__ out, float* __restrict__ part, u32* __restrict__ cnt_buf, u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first, u32 k_top) { mx4_run<RN, true>(x, w, ids, mix_w, out, part, cnt_buf, n, k, count, stride, offset, repeat, first, k_top); }
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 1
MX4_DIR_DEF(rocm_mx4_r1, 1u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 2
MX4_DIR_DEF(rocm_mx4_r2, 2u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 3
MX4_DIR_DEF(rocm_mx4_r4, 4u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 4
extern "C" __global__ MX4_BOUNDS(128) void rocm_mx4_nar4(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    alignas(16) __shared__ u32 sm[4][140];
    __shared__ float sm_red[4];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, col = blockIdx.x, row = blockIdx.y;
    if (col >= n) return;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) { if (threadIdx.x == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f); return; }
    u64 row_bytes = u64(k >> 5u) * 17ull, w_total = u64(count) * u64(stride) * row_bytes;
    u64 w_row0 = u64(raw - first) * u64(stride) + u64(offset) + u64(col);
    float acc[1];
    mx4_accum<1u, 4u>(acc, sm[warp], x + u64(row / repeat) * u64(k), w, w_row0, 1u, row_bytes, w_total, k, warp, lane, warp == 0u);
    float v = prim::wave_sum_f32(acc[0]);
    if (lane == 0u) sm_red[warp] = v;
    prim::block_sync();
    if (threadIdx.x == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), mx4_finish((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])));
}
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 5
MX4_MIX_DEF(rocm_mx4_mix_r1, 1u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 6
MX4_MIX_DEF(rocm_mx4_mix_r2, 2u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 7
MX4_MIX_DEF(rocm_mx4_mix_r4, 4u)
#endif
#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 8
namespace {
TESSERA_FN uint4 mx4_deq8_bf16(u32 q, float sc) {
    f16x2 h04 = mx4_nib2(q), h15 = mx4_nib2(q >> 4u), h26 = mx4_nib2(q >> 8u), h37 = mx4_nib2(q >> 12u);
    return make_uint4(prim::to_bf16x2(float(h04[0]) * sc, float(h15[0]) * sc),
                      prim::to_bf16x2(float(h26[0]) * sc, float(h37[0]) * sc),
                      prim::to_bf16x2(float(h04[1]) * sc, float(h15[1]) * sc),
                      prim::to_bf16x2(float(h26[1]) * sc, float(h37[1]) * sc));
}
TESSERA_FN void mx4_pf_fetch(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                             const u32 s_xrows[16], u32 nr, u32 n, u32 k, u32 c0, u64 w_row0,
                             u64 row_bytes, u32 g, u32 tid, float4& xv, u8& eb, u64& q01) {
    u32 xr = tid >> 3u, xc = (tid & 7u) << 2u;
    xv = (xr < nr) ? mma::load_x4(x + u64(s_xrows[xr]) * u64(k) + u64(g << 5u) + u64(xc))
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u32 cl = tid >> 1u, half = tid & 1u;
    if (c0 + cl < n) {
        u64 bo = (w_row0 + u64(cl)) * row_bytes + u64(g) * 17ull;
        eb = w[bo];
        __builtin_memcpy(&q01, w + bo + 1ull + u64(half) * 8ull, 8u);
    } else {
        eb = 0u;
        q01 = 0ull;
    }
}
TESSERA_FN void mx4_pf_stage(short s_x[16][32], short s_w[64][32], u32 tid, float4 xv, u8 eb, u64 q01) {
    u32 xr = tid >> 3u, xc = (tid & 7u) << 2u;
    *reinterpret_cast<uint2*>(&s_x[xr][xc ^ ((xr & 3u) << 3u)]) =
        make_uint2(prim::to_bf16x2(xv.x, xv.y), prim::to_bf16x2(xv.z, xv.w));
    u32 cl = tid >> 1u, half = tid & 1u, sw = (cl & 3u) << 3u, k0 = half << 4u;
    float sc = __uint_as_float(u32(eb) << 23u);
    *reinterpret_cast<uint4*>(&s_w[cl][k0 ^ sw]) = mx4_deq8_bf16(u32(q01), sc);
    *reinterpret_cast<uint4*>(&s_w[cl][(k0 + 8u) ^ sw]) = mx4_deq8_bf16(u32(q01 >> 32u), sc);
}
}  // namespace
extern "C" __global__ MX4_BOUNDS(128) void rocm_mx4_pf(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ meta,
    mma::y_t* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat,
    u32 max_tiles) {
    alignas(16) __shared__ short s_x[2][16][32];
    alignas(16) __shared__ short s_w[2][64][32];
    __shared__ u32 s_rows[16], s_xrows[16];
    u32 tile = blockIdx.y;
    if (tile >= meta[0]) return;
    const u32* tiles = meta + 2u;
    const u32* order = tiles + 4u * max_tiles;
    u32 e = tiles[4u * tile], off = tiles[4u * tile + 1u], nr = tiles[4u * tile + 2u];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, c0 = blockIdx.x << 6u;
    if (tid < nr) {
        u32 r = order[off + tid];
        s_rows[tid] = r;
        s_xrows[tid] = (repeat == 1u) ? r : (r / repeat);
    }
    prim::lds_barrier();
    if (e >= count) {
        for (u32 idx = tid; idx < nr * 64u; idx += 128u) {
            u32 r = idx >> 6u, cl = idx & 63u;
            if (c0 + cl < n) mma::store_y(out, u64(s_rows[r]) * u64(n) + u64(c0 + cl), 0.0f);
        }
        return;
    }
    u64 row_bytes = u64(k >> 5u) * 17ull;
    u64 w_row0 = u64(e) * u64(stride) + u64(offset) + u64(c0);
    u32 chunks = k >> 5u, sw = (lane & 3u) << 3u;
    prim::wmma_f32 acc[1][1] = {{{0, 0, 0, 0, 0, 0, 0, 0}}};
    float4 xv;
    u8 eb;
    u64 q01;
    mx4_pf_fetch(x, w, s_xrows, nr, n, k, c0, w_row0, row_bytes, 0u, tid, xv, eb, q01);
    mx4_pf_stage(s_x[0], s_w[0], tid, xv, eb, q01);
    prim::lds_barrier();
    for (u32 g = 0u; g < chunks; g++) {
        u32 cur = g & 1u, nxt = cur ^ 1u;
        if (g + 1u < chunks) {
            mx4_pf_fetch(x, w, s_xrows, nr, n, k, c0, w_row0, row_bytes, g + 1u, tid, xv, eb, q01);
        }
#if defined(__GFX11__) || defined(__GFX12__)
        prim::wmma_kstep<1u, 1u, false>(s_x[cur], s_w[cur], 0u, warp, lane, sw, 0u, acc);
        prim::wmma_kstep<1u, 1u, false>(s_x[cur], s_w[cur], 0u, warp, lane, sw, 16u, acc);
#endif
        if (g + 1u < chunks) {
            mx4_pf_stage(s_x[nxt], s_w[nxt], tid, xv, eb, q01);
            prim::lds_barrier();
        }
    }
    u32 col = c0 + warp * 16u + (lane & 15u);
    if (col < n) {
        u32 half_r = lane >> 4u;
#pragma unroll
        for (u32 el = 0u; el < 8u; el++) {
            u32 r = prim::wmma_row(half_r, el);
            if (r < nr) mma::store_y(out, u64(s_rows[r]) * u64(n) + u64(col), mx4_finish(acc[0][0][el]));
        }
    }
}
#endif
#undef MX4_MIX_DEF
#undef MX4_DIR_DEF
#endif
