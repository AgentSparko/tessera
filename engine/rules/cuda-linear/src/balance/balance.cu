// CUDA 1D chain balancer for overlapping EP windows.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 BAL_DENOM = (BAL_RANKS > 1u) ? (BAL_RANKS - 1u) : 1u;
constexpr u32 BAL_WORDS = (BAL_EXPERTS + 31u) >> 5u;
constexpr u32 BAL_WARPS = BAL_THREADS >> 5u;

TESSERA_FN u32 bal_warp_sum(u32 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
#endif
}

TESSERA_FN u32 bal_warp_scan(u32 v, u32 lane) {
#pragma unroll
    for (u32 d = 1u; d < 32u; d <<= 1u) { u32 o = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += o; }
    return v;
}

TESSERA_FN u32 bal_range_mask(u32 base, u32 lo, u32 hi) {
    if (hi <= lo || hi <= base || lo >= base + 32u) return 0u;
    u32 a = (lo > base) ? (lo - base) : 0u, b = (hi < base + 32u) ? (hi - base) : 32u, w = b - a;
    return ((w == 32u) ? 0xffffffffu : ((1u << w) - 1u)) << a;
}

TESSERA_FN u32 bal_first_q(u32 word, u32 q, u32 lane) {
    u32 c = __popc(word), incl = bal_warp_scan(c, lane), excl = incl - c;
    if (incl <= q) return word;
    if (excl >= q) return 0u;
    u32 pos = __fns(word, 0u, q - excl);
    return word & ((pos == 31u) ? 0xffffffffu : ((1u << (pos + 1u)) - 1u));
}

TESSERA_FN u64 bal_mul_axis(u64 acc, u32 rx) {
    if (rx == 0u) return 0ull;
    u64 r64 = u64(rx);
    return (acc <= 0xffffffffull / r64) ? (acc * r64) : 0xffffffffull;
}

TESSERA_FN u32 bal_total(u64 rows64, u32 k_width, u32 out_cap) {
    if (k_width == 0u) return 0u;
    u64 kw = u64(k_width);
    return (rows64 <= u64(out_cap) / kw) ? u32(rows64 * kw) : out_cap;
}

TESSERA_FN u32 bal_solve_cap(const u32* fixed, const u32* ov, u32 lo, u32 hi) {
    while (lo < hi) {
        u32 mid = lo + ((hi - lo) >> 1u);
        u32 carry = 0u;
        bool ok = true;
#pragma unroll
        for (u32 r = 0u; r < BAL_RANKS; r++) {
            u32 base = fixed[r] + carry;
            if (base > mid) {
                ok = false;
                break;
            }
            if (r + 1u < BAL_RANKS) {
                u32 room = mid - base;
                u32 o = ov[r];
                u32 take = (o < room) ? o : room;
                carry = o - take;
            }
        }
        if (ok) hi = mid;
        else lo = mid + 1u;
    }
    return lo;
}

TESSERA_FN u32 bal_warp_keep(u32 my_word, u32 count, u32 rank, u32 lane) {
    u32 span = BAL_EXPERTS - count;
    u32 base = lane << 5u;
    u32 fixed[BAL_RANKS];
    u32 ov[BAL_RANKS];
    u32 lo = 0u, hi = 0u;
#pragma unroll
    for (u32 r = 0u; r < BAL_RANKS; r++) {
        u32 f_lo = (r == 0u) ? 0u : ((r - 1u) * span / BAL_DENOM + count);
        u32 f_hi = (r + 1u == BAL_RANKS) ? BAL_EXPERTS : ((r + 1u) * span / BAL_DENOM);
        u32 fsum = bal_warp_sum(__popc(my_word & bal_range_mask(base, f_lo, f_hi)));
        fixed[r] = fsum;
        if (fsum > lo) lo = fsum;
        hi += fsum;
        if (r + 1u < BAL_RANKS) {
            u32 o_lo = (r + 1u) * span / BAL_DENOM;
            u32 o_hi = r * span / BAL_DENOM + count;
            u32 osum = bal_warp_sum(__popc(my_word & bal_range_mask(base, o_lo, o_hi)));
            ov[r] = osum;
            hi += osum;
        }
    }
    u32 cap = bal_solve_cap(fixed, ov, lo, hi);
    u32 q_left = 0u, q_right = 0u;
    u32 carry = 0u;
#pragma unroll
    for (u32 r = 0u; r < BAL_DENOM; r++) {
        u32 b = fixed[r] + carry;
        u32 room = (cap > b) ? (cap - b) : 0u;
        u32 o = ov[r];
        u32 take = (o < room) ? o : room;
        if (rank > 0u && r == rank - 1u) q_left = take;
        if (r == rank) q_right = take;
        carry = o - take;
    }
    u32 win_lo = (rank == 0u) ? 0u : (rank * span / BAL_DENOM);
    u32 win_hi = (rank == BAL_DENOM) ? BAL_EXPERTS : (rank * span / BAL_DENOM + count);
    u32 keep_word = my_word;
    if (rank > 0u) {
        u32 o_lo = rank * span / BAL_DENOM, o_hi = (rank - 1u) * span / BAL_DENOM + count;
        u32 om = bal_range_mask(base, o_lo, o_hi), ov_w = keep_word & om;
        keep_word = (keep_word & ~om) | (ov_w ^ bal_first_q(ov_w, q_left, lane));
    }
    if (rank < BAL_DENOM) {
        u32 o_lo = (rank + 1u) * span / BAL_DENOM, o_hi = rank * span / BAL_DENOM + count;
        u32 om = bal_range_mask(base, o_lo, o_hi), ov_w = keep_word & om;
        keep_word = (keep_word & ~om) | bal_first_q(ov_w, q_right, lane);
    }
    return keep_word & bal_range_mask(base, win_lo, win_hi);
}

TESSERA_FN void bal_scan_overlap(u32* weight, u32 o_lo, u32 o_hi, u32 q, bool keep_taken) {
    u32 used = 0u;
    for (u32 e = o_lo; e < o_hi; e++) {
        u32 w = weight[e];
        u32 kept = 0u;
        if (w > 0u) {
            if (used + (w >> 1u) < q) {
                used += w;
                if (keep_taken) kept = 1u;
            } else if (!keep_taken) {
                kept = 1u;
            }
        }
        weight[e] = kept;
    }
}

TESSERA_FN bool bal_aligned16(const void* p) {
    return (reinterpret_cast<u64>(p) & 15ull) == 0ull;
}

}  // namespace

#define BAL_AXIS_PARMS u32 rx0, u32 rx1, u32 rx2, u32 rx3

TESSERA_FN u64 bal_rows(u32 rows_fixed, BAL_AXIS_PARMS) {
    u64 r = u64(rows_fixed);
#if BAL_AXES >= 1
    r = bal_mul_axis(r, rx0);
#endif
#if BAL_AXES >= 2
    r = bal_mul_axis(r, rx1);
#endif
#if BAL_AXES >= 3
    r = bal_mul_axis(r, rx2);
#endif
#if BAL_AXES >= 4
    r = bal_mul_axis(r, rx3);
#endif
    (void)rx0; (void)rx1; (void)rx2; (void)rx3;
    return r;
}

TESSERA_FN void bal_mark4(u32* bits, uint4 v) {
    if (v.x < BAL_EXPERTS) atomicOr(&bits[v.x >> 5u], 1u << (v.x & 31u));
    if (v.y < BAL_EXPERTS) atomicOr(&bits[v.y >> 5u], 1u << (v.y & 31u));
    if (v.z < BAL_EXPERTS) atomicOr(&bits[v.z >> 5u], 1u << (v.z & 31u));
    if (v.w < BAL_EXPERTS) atomicOr(&bits[v.w >> 5u], 1u << (v.w & 31u));
}

template <bool SINGLE_WARP>
TESSERA_FN void bal_run_bits(
    const u32* __restrict__ ids, u32* __restrict__ out, u32 total, u32 out_cap, u32 count,
    u32 rank) {
    constexpr u32 TH = SINGLE_WARP ? 32u : BAL_THREADS;
    u32 tid = threadIdx.x;
    __shared__ u32 bits[32];
    if (tid < BAL_WORDS) bits[tid] = 0u;
    if constexpr (SINGLE_WARP) __syncwarp();
    else prim::block_sync();

    bool al16 = bal_aligned16(ids) && bal_aligned16(out);
    bool vec_one = (total <= (TH << 2u)) && ((total & 3u) == 0u) && al16;
    u32 n4 = al16 ? (total >> 2u) : 0u;
    uint4 v0 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    if (vec_one) {
        if (tid < n4) {
            v0 = reinterpret_cast<const uint4*>(ids)[tid];
            bal_mark4(bits, v0);
        }
    } else if constexpr (SINGLE_WARP) {
        for (u32 i = tid; i < total; i += 32u) {
            u32 e = ids[i];
            if (e < BAL_EXPERTS) atomicOr(&bits[e >> 5u], 1u << (e & 31u));
        }
    } else {
        for (u32 i = tid; i < n4; i += TH) bal_mark4(bits, reinterpret_cast<const uint4*>(ids)[i]);
        for (u32 i = (n4 << 2u) + tid; i < total; i += TH) {
            u32 e = ids[i];
            if (e < BAL_EXPERTS) atomicOr(&bits[e >> 5u], 1u << (e & 31u));
        }
    }
    if constexpr (SINGLE_WARP) __syncwarp();
    else prim::block_sync();

    u32 keep_word = 0u;
    if constexpr (SINGLE_WARP) {
        u32 my_word = (tid < BAL_WORDS) ? bits[tid] : 0u;
        keep_word = bal_warp_keep(my_word, count, rank, tid);
    } else {
        if (tid < 32u) {
            u32 my_word = (tid < BAL_WORDS) ? bits[tid] : 0u;
            u32 kw = bal_warp_keep(my_word, count, rank, tid);
            if (tid < BAL_WORDS) bits[tid] = kw;
        }
        prim::block_sync();
    }

    auto filt = [&](u32 e) -> u32 {
        if constexpr (SINGLE_WARP) {
            u32 kw = __shfl_sync(0xffffffffu, keep_word, (e < BAL_EXPERTS) ? (e >> 5u) : 0u);
            return (e < BAL_EXPERTS && ((kw >> (e & 31u)) & 1u)) ? e : 0xffffffffu;
        } else {
            return (e < BAL_EXPERTS && ((bits[e >> 5u] >> (e & 31u)) & 1u)) ? e : 0xffffffffu;
        }
    };
    if (vec_one) {
        uint4 o0 = make_uint4(filt(v0.x), filt(v0.y), filt(v0.z), filt(v0.w));
        if (tid < n4) reinterpret_cast<uint4*>(out)[tid] = o0;
    } else if constexpr (SINGLE_WARP) {
        u32 n_vec = (total + 31u) & ~31u;
        for (u32 bi = 0u; bi < n_vec; bi += 32u) {
            u32 i = bi + tid;
            u32 o = filt((i < total) ? ids[i] : 0xffffffffu);
            if (i < total) out[i] = o;
        }
    } else {
        for (u32 i = tid; i < n4; i += TH) {
            uint4 v = reinterpret_cast<const uint4*>(ids)[i];
            reinterpret_cast<uint4*>(out)[i] =
                make_uint4(filt(v.x), filt(v.y), filt(v.z), filt(v.w));
        }
        for (u32 i = (n4 << 2u) + tid; i < total; i += TH) out[i] = filt(ids[i]);
    }
    for (u32 i = total + tid; i < out_cap; i += TH) out[i] = 0xffffffffu;
}

#define BAL_BITS_ENTRY(NAME, SINGLE_WARP, TH)                                                      \
    extern "C" __global__ __launch_bounds__(TH) void NAME(                                         \
        const u32* __restrict__ ids, u32* __restrict__ out, u32 rows_fixed, u32 k_width,           \
        u32 out_cap, u32 decode_rows, u32 count, u32 rank, BAL_AXIS_PARMS) {                       \
        (void)decode_rows;                                                                         \
        u64 rows64 = bal_rows(rows_fixed, rx0, rx1, rx2, rx3);                                     \
        bal_run_bits<SINGLE_WARP>(ids, out, bal_total(rows64, k_width, out_cap), out_cap, count,   \
                                  rank);                                                           \
    }

// 1-warp and multi-warp bitset balancers for experts <= 1024.
BAL_BITS_ENTRY(cuda_balance_warp, true, 32)
BAL_BITS_ENTRY(cuda_balance_bits, false, BAL_THREADS)
#undef BAL_BITS_ENTRY

// Multi-warp histogram balancer for prefill or > 1024 experts.
extern "C" __global__ __launch_bounds__(BAL_THREADS) void cuda_balance_hist(
    const u32* __restrict__ ids, u32* __restrict__ out, u32 rows_fixed, u32 k_width, u32 out_cap,
    u32 decode_rows, u32 count, u32 rank, BAL_AXIS_PARMS) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u64 rows64 = bal_rows(rows_fixed, rx0, rx1, rx2, rx3);
    u32 total = bal_total(rows64, k_width, out_cap);
    bool clamp = rows64 <= u64(decode_rows);

    __shared__ u32 weight[BAL_EXPERTS];
    __shared__ u32 fixed[BAL_RANKS];
    __shared__ u32 ov[BAL_RANKS];
    __shared__ u32 quota[BAL_RANKS];

    for (u32 e = tid; e < BAL_EXPERTS; e += BAL_THREADS) weight[e] = 0u;
    prim::block_sync();

    u32 n4 = (bal_aligned16(ids) && bal_aligned16(out)) ? (total >> 2u) : 0u;
    for (u32 i = tid; i < n4; i += BAL_THREADS) {
        uint4 v = reinterpret_cast<const uint4*>(ids)[i];
        if (v.x < BAL_EXPERTS) atomicAdd(&weight[v.x], 1u);
        if (v.y < BAL_EXPERTS) atomicAdd(&weight[v.y], 1u);
        if (v.z < BAL_EXPERTS) atomicAdd(&weight[v.z], 1u);
        if (v.w < BAL_EXPERTS) atomicAdd(&weight[v.w], 1u);
    }
    for (u32 i = (n4 << 2u) + tid; i < total; i += BAL_THREADS) {
        u32 e = ids[i];
        if (e < BAL_EXPERTS) atomicAdd(&weight[e], 1u);
    }
    prim::block_sync();

    if (clamp) {
        for (u32 e = tid; e < BAL_EXPERTS; e += BAL_THREADS) {
            if (weight[e] > 1u) weight[e] = 1u;
        }
        prim::block_sync();
    }

    u32 span = BAL_EXPERTS - count;
    constexpr u32 BAL_SEGS = 2u * BAL_RANKS - 1u;
    for (u32 seg = warp; seg < BAL_SEGS; seg += BAL_WARPS) {
        bool is_f = (seg < BAL_RANKS);
        u32 r = is_f ? seg : (seg - BAL_RANKS);
        u32 lo = is_f ? ((r == 0u) ? 0u : ((r - 1u) * span / BAL_DENOM + count))
                      : ((r + 1u) * span / BAL_DENOM);
        u32 hi = is_f ? ((r + 1u == BAL_RANKS) ? BAL_EXPERTS : ((r + 1u) * span / BAL_DENOM))
                      : (r * span / BAL_DENOM + count);
        u32 s = 0u;
        for (u32 e = lo + lane; e < hi; e += 32u) s += weight[e];
        s = bal_warp_sum(s);
        if (lane == 0u) {
            if (is_f) fixed[r] = s;
            else ov[r] = s;
        }
    }
    prim::block_sync();

    if (tid == 0u) {
        u32 f_reg[BAL_RANKS], o_reg[BAL_RANKS];
        u32 lo = 0u, hi = 0u;
#pragma unroll
        for (u32 r = 0u; r < BAL_RANKS; r++) {
            f_reg[r] = fixed[r];
            if (f_reg[r] > lo) lo = f_reg[r];
            hi += f_reg[r];
            if (r + 1u < BAL_RANKS) {
                o_reg[r] = ov[r];
                hi += o_reg[r];
            }
        }
        u32 cap = bal_solve_cap(f_reg, o_reg, lo, hi);
        u32 carry = 0u;
#pragma unroll
        for (u32 r = 0u; r < BAL_DENOM; r++) {
            u32 b = f_reg[r] + carry;
            u32 room = (cap > b) ? (cap - b) : 0u;
            u32 o = o_reg[r];
            u32 take = (o < room) ? o : room;
            quota[r] = take;
            carry = o - take;
        }
    }
    prim::block_sync();

    u32 o_lo_l = (rank > 0u) ? (rank * span / BAL_DENOM) : 0u;
    u32 o_hi_l = (rank > 0u) ? ((rank - 1u) * span / BAL_DENOM + count) : 0u;
    u32 o_lo_r = (rank < BAL_DENOM) ? ((rank + 1u) * span / BAL_DENOM) : BAL_EXPERTS;
    u32 o_hi_r = (rank < BAL_DENOM) ? (rank * span / BAL_DENOM + count) : BAL_EXPERTS;
    bool par_ov = (BAL_THREADS >= 64u) && (rank > 0u) && (rank < BAL_DENOM) && (o_hi_l <= o_lo_r);
    if (par_ov) {
        if (tid == 0u) bal_scan_overlap(weight, o_lo_l, o_hi_l, quota[rank - 1u], false);
        else if (tid == 32u) bal_scan_overlap(weight, o_lo_r, o_hi_r, quota[rank], true);
    } else if (tid == 0u) {
        if (rank > 0u) bal_scan_overlap(weight, o_lo_l, o_hi_l, quota[rank - 1u], false);
        if (rank < BAL_DENOM) bal_scan_overlap(weight, o_lo_r, o_hi_r, quota[rank], true);
    }
    prim::block_sync();

    u32 win_lo = (rank == 0u) ? 0u : (rank * span / BAL_DENOM);
    u32 win_hi = (rank == BAL_DENOM) ? BAL_EXPERTS : (rank * span / BAL_DENOM + count);
    auto keep = [&](u32 e) -> u32 {
        return (e >= win_lo && e < win_hi && weight[e] != 0u) ? e : 0xffffffffu;
    };
    for (u32 i = tid; i < n4; i += BAL_THREADS) {
        uint4 v = reinterpret_cast<const uint4*>(ids)[i];
        reinterpret_cast<uint4*>(out)[i] = make_uint4(keep(v.x), keep(v.y), keep(v.z), keep(v.w));
    }
    for (u32 i = (n4 << 2u) + tid; i < total; i += BAL_THREADS) out[i] = keep(ids[i]);
    for (u32 i = total + tid; i < out_cap; i += BAL_THREADS) out[i] = 0xffffffffu;
}

#undef BAL_AXIS_PARMS

#endif  // defined(TESSERA_CUDA)
