#include <tessera/1/all_gather>
#include <tessera/1/all_reduce>
#include <tessera/1/grid>

using namespace tessera;

// The 64-bit address in values `i` and `i + 1`.
template <typename T>
__device__ T* address(const table* t, u32 i) {
    return reinterpret_cast<T*>(u64(value(t, i)) | u64(value(t, i + 1)) << 32);
}

// One sum or gather the hand kernel passes.
struct job {
    u64 from;
    u64 to;
    u64 seq;
    u64 done;
    u32 n;
    // Nonzero: record wait and move ticks below.
    u32 timed;
    // Nonzero: gather `rows` rows into `total` floats.
    u32 rows;
    u32 total;
    // Nonzero: parts cross as F32, else as BF16.
    u32 wide;
    // Atomic count of CTAs that reached an exit path.
    u32 exited;
    u64 waited;
    u64 moved;
    // Constant 1 initialized on host for async main-stream completion fences.
    u64 fence_one;
};

// Copies `len` floats into the send buffer.
__device__ bool stage_send(const float* src, float* dst, u32 len, u32 first, u32 stride) {
    u64 align = reinterpret_cast<u64>(src) | reinterpret_cast<u64>(dst);
    bool vec4 = (len & 3u) == 0u && (align & 15ull) == 0ull;
    if (vec4) {
        for (u32 i = first << 2; i < len; i += stride << 2) {
            *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
        }
        return ((blockIdx.x * blockDim.x) << 2) < len;
    }
    for (u32 i = first; i < len; i += stride) dst[i] = src[i];
    return (blockIdx.x * blockDim.x) < len;
}

// Packs `len` floats as BF16 into the send buffer.
__device__ bool stage_bf16(const float* src, u16* dst, u32 len, u32 first, u32 stride) {
    u64 sa = reinterpret_cast<u64>(src), da = reinterpret_cast<u64>(dst);
    if ((len & 7u) == 0u && ((sa | da) & 15ull) == 0ull) {
        for (u32 i = first << 3; i < len; i += stride << 3) {
            float4 a = *reinterpret_cast<const float4*>(src + i), b = *reinterpret_cast<const float4*>(src + i + 4);
            *reinterpret_cast<uint4*>(dst + i) = make_uint4(
                prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        }
        return ((blockIdx.x * blockDim.x) << 3) < len;
    }
    if ((len & 3u) == 0u && (sa & 15ull) == 0ull && (da & 7ull) == 0ull) {
        for (u32 i = first << 2; i < len; i += stride << 2) {
            float4 v = *reinterpret_cast<const float4*>(src + i);
            *reinterpret_cast<uint2*>(dst + i) = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        }
        return ((blockIdx.x * blockDim.x) << 2) < len;
    }
    for (u32 i = first; i < len; i += stride) dst[i] = prim::to_bf16(src[i]);
    return (blockIdx.x * blockDim.x) < len;
}

struct sum_round { ticket r; u32 done, len, shift; bool reads; };

// Stages and triggers one sum round.
template <bool BF16>
__device__ bool issue_sum(session& s, const float* from, const float* to, u32 done, u32 len,
                          u32 first, u32 stride, sum_round& o) {
    o.done = done; o.len = len;
    o.r = prepare(s, BF16 ? 0 : 2);
    void* part = BF16 ? static_cast<void*>(send_buffer<u16>(o.r)) : static_cast<void*>(send_buffer<float>(o.r));
    if (part == nullptr) return false;
    bool active = BF16 ? stage_bf16(from + u64(done), static_cast<u16*>(part), len, first, stride)
                       : stage_send(from + u64(done), static_cast<float*>(part), len, first, stride);
    u64 ta = reinterpret_cast<u64>(to + u64(done)) & 15ull, pa = reinterpret_cast<u64>(part);
    o.shift = (BF16 && (len & 7u) == 0u && ta == 0ull && (pa & 15ull) == 0ull) ? 3u
            : ((len & 3u) == 0u && ta == 0ull && (pa & (BF16 ? 7ull : 15ull)) == 0ull) ? 2u : 0u;
    o.reads = ((blockIdx.x * blockDim.x) << o.shift) < len;
    return trigger(o.r, len, active);
}

// Lane 0 sums BF16 parts, lane 2 F32 parts.
template <bool BF16>
__device__ bool run_sum(session& s, const float* from, float* to, u32 n, u32 room, u32 first,
                        u32 stride, u64* met) {
    if (n == 0u) return true;
    u32 sum_room = BF16 ? room << 1 : room;
    sum_round cur, nxt;
    if (!issue_sum<BF16>(s, from, to, 0u, min(sum_room, n), first, stride, cur)) return false;
    for (;;) {
        u32 rem = n - cur.done;
        bool has_next = rem > cur.len;
        if (has_next) {
            u32 nd = cur.done + cur.len;
            if (!issue_sum<BF16>(s, from, to, nd, min(sum_room, n - nd), first, stride, nxt)) {
                return false;
            }
        }
        if (!wait(cur.r, cur.reads)) return false;
        if (cur.done == 0u && met != nullptr && prim::leader()) *met = prim::clock_ticks();
        if (cur.reads) {
            parts got = received(cur.r);
            float* dst = to + u64(cur.done);
            if (cur.shift == 3u) {
                for (u32 i = first << 3; i < cur.len; i += stride << 3) {
                    float4 lo, hi; got.sum8_bf16(i, lo, hi);
                    *reinterpret_cast<float4*>(dst + i) = lo;
                    *reinterpret_cast<float4*>(dst + i + 4) = hi;
                }
            } else if (cur.shift == 2u) {
                for (u32 i = first << 2; i < cur.len; i += stride << 2) *reinterpret_cast<float4*>(dst + i) = got.sum4(i);
            } else {
                for (u32 i = first; i < cur.len; i += stride) dst[i] = got.sum(i);
            }
        }
        if (!has_next) break;
        cur = nxt;
    }
    return true;
}

__device__ bool run_gather(const table* t, session& s, const float* from, float* to, u32 n,
                           u32 rows, u32 total, u32 room, u32 first, u32 stride, u64* met) {
    if (rows == 0u || n == 0u || total == 0u || n > total || (n % rows) != 0u ||
        (total % rows) != 0u) {
        if (prim::leader()) fail(t, BAD_INPUT);
        return false;
    }
    u32 cols = total / rows;
    u32 local_w = n / rows;
    if (cols > room) {
        if (prim::leader()) fail(t, BAD_INPUT);
        return false;
    }
    u32 step_rows = max(1u, room / cols);
    for (u32 r0 = 0;;) {
        u32 rem = rows - r0;
        u32 r_cnt = min(step_rows, rem);
        u32 len = r_cnt * local_w;
        ticket r = prepare(s, 1);
        float* part = send_buffer<float>(r);
        if (part == nullptr) return false;
        bool active = stage_send(from + u64(r0) * local_w, part, len, first, stride);
        if (!trigger(r, len, active)) return false;
        if (!wait(r, true)) return false;
        if (r0 == 0u && met != nullptr && prim::leader()) *met = prim::clock_ticks();
        parts got = received(r);
        u32 width_sum = 0u;
        for (u32 k = 0; k < got.count; k++) {
            if ((got.size[k] % r_cnt) != 0u) {
                if (prim::leader()) fail(t, PROTOCOL);
                return false;
            }
            u32 rk_w = got.size[k] / r_cnt;
            if (rk_w > cols - width_sum) {
                if (prim::leader()) fail(t, PROTOCOL);
                return false;
            }
            width_sum += rk_w;
        }
        if (width_sum != cols) {
            if (prim::leader()) fail(t, PROTOCOL);
            return false;
        }
        u32 off = 0;
        for (u32 k = 0; k < got.count; k++) {
            u32 rk_w = got.size[k] / r_cnt;
            const float* src = static_cast<const float*>(got.part[k]);
            u64 out_base = reinterpret_cast<u64>(to + u64(r0) * cols + off);
            bool vec4 = (rk_w & 3u) == 0u && (cols & 3u) == 0u && (out_base & 15ull) == 0ull
                        && (reinterpret_cast<u64>(src) & 15ull) == 0ull;
            if (vec4) {
                u32 q_w = rk_w >> 2;
                u32 q_tot = r_cnt * q_w;
                for (u32 q = first; q < q_tot; q += stride) {
                    u32 row = q / q_w, c4 = (q % q_w) << 2;
                    *reinterpret_cast<float4*>(to + (u64(r0) + u64(row)) * cols + off + c4) =
                        prim::load_fresh4(src + u64(row) * rk_w + c4);
                }
            } else {
                u32 e_tot = r_cnt * rk_w;
                for (u32 e = first; e < e_tot; e += stride) {
                    u32 row = e / rk_w, c = e % rk_w;
                    to[(u64(r0) + u64(row)) * cols + off + c] = prim::load_fresh(src + e);
                }
            }
            off += rk_w;
        }
        if (rem <= r_cnt) break;
        r0 += r_cnt;
    }
    return true;
}

#ifndef SUM_THREADS
#define SUM_THREADS 512
#endif
#ifdef SUM_MIN_BLOCKS
#define SUM_BOUNDS __launch_bounds__(SUM_THREADS, SUM_MIN_BLOCKS)
#else
#define SUM_BOUNDS __launch_bounds__(SUM_THREADS)
#endif

__device__ void mark_grid_done(job* j, u64* ctl, u64 gen) {
    prim::block_sync();
    if (prim::leader_thread()) {
        __threadfence();
        u32 blocks = prim::blocks();
        u32 expected = u32(gen) * blocks;
        if (blocks == 1u ||
            (j != nullptr && prim::fetch_add_gpu(&j->exited, 1u) + 1u == expected)) {
            if (ctl != nullptr) prim::store_release_sys(ctl + 2, gen);
        }
    }
}

// Values: room, job, host ctl, generation. Zero floats stop.
extern "C" __global__ SUM_BOUNDS void tessera_sums(const table* t) {
    job* j = address<job>(t, 1);
    u64* ctl = address<u64>(t, 3);
    u64 gen = u64(value(t, 5)) | u64(value(t, 6)) << 32;
    if (!check(t)) {
        mark_grid_done(j, ctl, gen);
        return;
    }
    u32 room = value(t, 0);
    u32 first = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = blockDim.x * prim::blocks();
    __shared__ job now;
    __shared__ int live;
    __shared__ u64 seen;
    session s = begin(t);
    u64 seq = prim::load_acquire_gpu64(&j->done) + 1;
    for (;; seq++) {
        if (prim::leader_thread()) {
            live = 1;
            for (u32 spin = 1; prim::load_acquire_gpu64(&j->seq) < seq; spin++) {
                if (failed(t, spin)) break;
                if ((spin & 63) == 0 && ctl != nullptr &&
                    prim::load_acquire_sys(ctl + 1) != 0) {
                    live = 0;
                    break;
                }
                prim::pause();
            }
            seen = prim::clock_ticks();
            if (live != 0) live = status_ok(t) ? 1 : 0;
            now.from = j->from;
            now.to = j->to;
            now.n = j->n;
            now.timed = prim::load_fresh(&j->timed);
            now.rows = j->rows;
            now.total = j->total;
            now.wide = j->wide;
        }
        prim::block_sync();
        if (live == 0) {
            mark_grid_done(j, ctl, gen);
            return;
        }
        if (now.n == 0) {
            if (!grid_sync(t)) {
                mark_grid_done(j, ctl, gen);
                return;
            }
            if (prim::leader()) prim::store_release_gpu64(&j->done, seq);
            break;
        }
        u64 met = 0ull;
        u64* met_p = now.timed != 0 ? &met : nullptr;
        const float* from = reinterpret_cast<const float*>(now.from);
        float* to = reinterpret_cast<float*>(now.to);
        bool ok = now.rows > 0
                      ? run_gather(t, s, from, to, now.n, now.rows, now.total, room, first, stride,
                                   met_p)
                  : now.wide != 0
                      ? run_sum<false>(s, from, to, now.n, room, first, stride, met_p)
                      : run_sum<true>(s, from, to, now.n, room, first, stride, met_p);
        if (!ok) {
            mark_grid_done(j, ctl, gen);
            return;
        }
        u64 summed = prim::clock_ticks();
        __threadfence();
        if (!grid_sync(t)) {
            mark_grid_done(j, ctl, gen);
            return;
        }
        if (prim::leader()) {
            if (now.timed != 0) {
                u64 mid = met != 0ull ? met : seen;
                j->waited += mid - seen;
                j->moved += summed - mid;
            }
            prim::store_release_gpu64(&j->done, seq);
        }
    }
    end(s);
    mark_grid_done(j, ctl, gen);
}

// Move overlapping source before chunked writes.
extern "C" __global__ SUM_BOUNDS void tessera_sums_move_fwd(u64 src_p, u64 dst_p, u64 bytes) {
    TESSERA_PDL();
    constexpr u64 TILE = 8192ull;
    __shared__ u8 tile[TILE];
    const u8* src = reinterpret_cast<const u8*>(src_p);
    u8* dst = reinterpret_cast<u8*>(dst_p);
    for (u64 end = bytes; end > 0ull;) {
        u64 w = end < TILE ? end : TILE;
        u64 lo = end - w;
        for (u64 i = threadIdx.x; i < w; i += blockDim.x) tile[i] = src[lo + i];
        prim::block_sync();
        for (u64 i = threadIdx.x; i < w; i += blockDim.x) dst[lo + i] = tile[i];
        prim::block_sync();
        end = lo;
    }
}

// Main stream: serializes by ack_val, submits job, waits.
extern "C" __global__ void tessera_hand(const table* t, job* j, u64 from, u64 to, u32 n,
                                        u32 rows, u32 total, u32 wide, u64 timeout, u64* ack,
                                        u64 ack_val) {
    if (ack != nullptr && prim::load_acquire_sys(ack + 1) != 0) {
        return;
    }
    u64 deadline = prim::clock_ticks() + timeout;
    u64 want_prev = ack_val > 0 ? ack_val - 1 : 0;
    for (u32 spin = 1; prim::load_acquire_gpu64(&j->done) < want_prev; spin++) {
        if (failed(t, spin)) {
            u64* page = get<u64>(t, t->doorbell);
            u32 code = *static_cast<volatile u32*>(&get<fault>(t, t->status)->code);
            if (page != nullptr && code != OK) {
                prim::store_release_sys(page + DOORBELL_FAULT / 8, u64(code));
            }
            return;
        }
        if ((spin & 63) == 0 && ack != nullptr && prim::load_acquire_sys(ack + 1) != 0) {
            return;
        }
        if ((spin & 1023) == 0 && prim::clock_ticks() > deadline) {
            fail(t, TIMEOUT);
            return;
        }
        prim::pause();
    }
    if (ack != nullptr && prim::load_acquire_sys(ack + 1) != 0) {
        return;
    }
    if (!status_ok(t)) {
        return;
    }
    j->from = from;
    j->to = to;
    j->n = n;
    j->rows = rows;
    j->total = total;
    j->wide = wide;
    __threadfence();
    prim::store_release_gpu64(&j->seq, ack_val);
    for (u32 spin = 1; prim::load_acquire_gpu64(&j->done) < ack_val; spin++) {
        if (failed(t, spin)) {
            u64* page = get<u64>(t, t->doorbell);
            u32 code = *static_cast<volatile u32*>(&get<fault>(t, t->status)->code);
            if (page != nullptr && code != OK) {
                prim::store_release_sys(page + DOORBELL_FAULT / 8, u64(code));
            }
            return;
        }
        if ((spin & 63) == 0 && ack != nullptr && prim::load_acquire_sys(ack + 1) != 0) {
            fail(t, TIMEOUT);
            return;
        }
        if ((spin & 1023) == 0 && prim::clock_ticks() > deadline) {
            fail(t, TIMEOUT);
            return;
        }
        prim::pause();
    }
    if (n == 0u && ack != nullptr) prim::store_release_sys(ack, ack_val);
}
