// Core sync/publish helpers and split-phase async ARX device bodies.

namespace arx {

using namespace tessera;

TESSERA_FN prim::Timing* timing_of(u64* state) {
    return reinterpret_cast<prim::Timing*>(state + ST_TIMING);
}

TESSERA_FN bool check_abort(ctl* c, u64 deadline, u32 spin) {
    if ((spin & 1023u) != 0u) return false;
    if (prim::load_acquire_sys(&c->err) != 0ull) {
        prim::store_release_sys(&c->gpu_err, 1ull);
        return true;
    }
    if (prim::load_acquire_sys(&c->gpu_err) != 0ull) return true;
    if (deadline != 0ull && prim::clock_ticks() > deadline) {
        prim::store_release_sys(&c->gpu_err, 2ull);
        return true;
    }
    return false;
}

TESSERA_FN bool poll_wait(ctl* c, const u64* flag, const u8* recv, u64 par, u64 tail_off, u64 want,
                          u32 me, u32 nr, u32 lanes, bool single_lane, u64 deadline,
                          u32 peer_mask = 0u, u64 direct_prev = 0ull) {
    if (single_lane) {
        u32 peer = threadIdx.x;
        if (peer >= nr || peer == me) return true;
        const u64* tail = reinterpret_cast<const u64*>(recv + recv_off(par, peer, nr) + tail_off);
        for (u32 spin = 1; prim::load_acquire_sys(tail) != (want ^ TAIL_TAG); spin++) {
            if (check_abort(c, deadline, spin)) return false;
            if (spin >= 4096u) prim::pause();
        }
        return true;
    }
    u32 idx = threadIdx.x;
    if (direct_prev != 0ull && idx == nr * lanes) {
        for (u32 spin = 1; prim::load_acquire_sys(&c->direct_ack) < direct_prev; spin++) {
            if (check_abort(c, deadline, spin)) return false;
            if (spin >= 4096u) prim::pause();
        }
        return true;
    }
    if (idx >= nr * lanes) return true;
    u32 peer = idx / lanes;
    bool ok = (peer_mask == 0u) ? (peer != me) : (((peer_mask >> peer) & 1u) != 0u);
    if (!ok) return true;
    for (u32 spin = 1; prim::load_acquire_sys(flag + idx) < want; spin++) {
        if (check_abort(c, deadline, spin)) return false;
        if (spin >= 4096u) prim::pause();
    }
    return true;
}

// Block 0 polls flags or tails, then releases peers.
TESSERA_FN bool wait_flags(ctl* c, const u64* flag, u64* state, u64 want, u32 me, u32 nr,
                           u32 lanes, u64 timeout, bool single_lane = false,
                           const u8* recv = nullptr, u64 par = 0ull, u64 tail_off = 0ull,
                           u32 peer_mask = 0u, u64 direct_prev = 0ull) {
    __shared__ int bad;
    if (prim::leader_thread()) bad = 0;
    prim::block_sync();
    u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
    if (prim::blocks() == 1u) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline,
                       peer_mask, direct_prev))
            atomicExch(&bad, 1);
        prim::block_sync();
        if (prim::leader_thread()) prim::timing_mark(timing_of(state));
        return bad == 0;
    }
    if (prim::leader_block()) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline,
                       peer_mask, direct_prev))
            atomicExch(&bad, 1);
        if (prim::leader_thread()) {
            for (u32 spin = 1; prim::load_acquire_gpu64(state + ST_PUB) < want; spin++) {
                if (check_abort(c, deadline, spin)) { atomicExch(&bad, 1); break; }
                if (spin >= 4096u) prim::pause();
            }
        }
        prim::block_sync();
        if (prim::leader_thread()) {
            prim::timing_mark(timing_of(state));
            prim::store_release_gpu64(state + ST_GO, bad != 0 ? (want | FAULT_BIT) : want);
        }
        return bad == 0;
    }
    if (prim::leader_thread()) {
        for (u32 spin = 1;; spin++) {
            u64 g = prim::load_acquire_gpu64(state + ST_GO);
            if ((g & ~FAULT_BIT) >= want) { if ((g & FAULT_BIT) != 0ull) bad = 1; break; }
            if (check_abort(c, deadline, spin)) { bad = 1; break; }
            if (spin >= 4096u) prim::pause();
        }
    }
    prim::block_sync();
    return bad == 0;
}

TESSERA_FN void publish_work(ctl* c, u64* state, u64 op, u64 seq, u32 p, u64 slice, u64 lo,
                             u64 hi, bool pub_single = false) {
    auto idx = atomicAdd(reinterpret_cast<unsigned long long*>(state + ST_WORK), 1ull);
    work& w = c->ring[idx % RING_CAP];
    w.op = op; w.seq = seq; w.piece = p; w.slice = slice; w.lo = lo; w.hi = hi;
    prim::store_release_sys(&w.tag, u64(idx) + 1ull);
    if (prim::blocks() > 1u || pub_single) {
        prim::store_release_gpu64(state + ST_PUB, flag_of(seq, p));
    }
}

TESSERA_FN void publish_piece(ctl* c, u32* blocks, u64* state, u32 slot, u64 op, u64 seq, u32 p,
                              u64 slice, u64 lo, u64 hi, bool finish_send = false) {
    prim::block_sync();
    if (!prim::leader_thread()) return;
    prim::fence_sys();
    if (prim::blocks() == 1u || prim::fetch_add_gpu(blocks + slot, 1u) == prim::blocks() - 1u) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + slot, 0u);
        publish_work(c, state, op, seq, p, slice, lo, hi, finish_send);
        if (finish_send) {
            prim::timing_end(timing_of(state));
            TESSERA_PDL_GO();
        }
    }
}

TESSERA_FN void finish_seq(u32* blocks, u64* state, u64 seq) {
    prim::block_sync();
    if (prim::leader_thread() && (prim::blocks() == 1u ||
        prim::fetch_add_gpu(blocks + BLK_DONE, 1u) == prim::blocks() - 1u)) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + BLK_DONE, 0u);
        prim::timing_end(timing_of(state));
        state[ST_SEQ] = seq;
        TESSERA_PDL_GO();
    }
}

TESSERA_FN void wait_direct_ack(ctl* c, u64 prev) {
    for (u32 spin = 1; prim::load_acquire_sys(&c->direct_ack) < prev &&
                       prim::load_acquire_sys(&c->quiesced) == 0ull; spin++) {
        if (spin >= 4096u) prim::pause();
    }
}

// Waits on one-shot flags and faults direct sends.
template <bool CAN_DIRECT>
TESSERA_FN bool wait_one_flags(ctl* c, u64 flag_p, u64* state, u64 seq, u32 me, u32 nr,
                               u32 lanes_arg, u64 timeout, bool single, u64 recv_p, u64 par,
                               u64 bytes, bool direct, u64 prev_direct, u64 ack_seq) {
    bool ok = wait_flags(c, reinterpret_cast<const u64*>(flag_p), state,
                         flag_of(seq, PIECES - 1u), me, nr, lanes_arg & 0xFFFFu, timeout, single,
                         reinterpret_cast<const u8*>(recv_p), par, (bytes + 7ull) & ~7ull, 0u,
                         prev_direct);
    if constexpr (CAN_DIRECT) {
        if (!ok && direct && prim::leader()) {
            state[ST_FAULT] = 1ull;
            if (ack_seq != 0ull) wait_direct_ack(c, ack_seq);
        }
    }
    return ok;
}

template <Wire W, bool LOCAL_BF16>
TESSERA_FN bool stage_publish_one(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u32 n, u32 me, u32 nr, u32 lanes_arg,
                                  u64 timeout, u64& seq, u64& par, u8*& mine) {
    using Elem = typename Local<LOCAL_BF16>::type;
    constexpr bool CAN_DIRECT = (LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32);
    if (prim::leader()) prim::timing_begin(timing_of(state));
    seq = state[ST_SEQ] + 1ull; par = seq & 1ull;
    u64 lbytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool single = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool direct = CAN_DIRECT && !single && is_direct_send<W, LOCAL_BF16>(send_p, from_p, lbytes);
    mine = direct ? reinterpret_cast<u8*>(from_p)
                  : (reinterpret_cast<u8*>(send_p) + par * SEND_BYTES);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = direct ? lbytes
                       : stage_in<W, LOCAL_BF16>(reinterpret_cast<const Elem*>(from_p), mine, n);
    u64 op = direct ? MODE_DIRECT_FULL : (single ? MODE_FULL_SINGLE : MODE_FULL);
    u64 want_ack = 0ull, prev_direct = 0ull;
    __shared__ u64 sm_prev;
    if constexpr (CAN_DIRECT) {
        if (direct) {
            if (prim::leader()) {
                u64 prev = state[ST_DIRECT_SEQ];
                sm_prev = prev;
                if (state[ST_FAULT] == 0ull) {
                    state[ST_DIRECT_SEQ] = seq;
                    want_ack = seq;
                    prim::fence_sys();
                    publish_work(c, state, op, seq, PIECES - 1u, from_p - send_p, 0ull, bytes);
                } else if (prev != 0ull) {
                    wait_direct_ack(c, prev);
                }
            }
            if (prim::leader_block()) {
                prim::block_sync();
                prev_direct = sm_prev;
            }
        } else {
            publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
        }
    } else {
        publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    }
    return wait_one_flags<CAN_DIRECT>(c, flag_p, state, seq, me, nr, lanes_arg, timeout, single,
                                      recv_p, par, bytes, direct, prev_direct,
                                      want_ack != 0ull ? want_ack : prev_direct);
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u64 seq, par; u8* mine;
    if (!stage_publish_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, n,
                                          me, nr, lanes_arg, timeout, seq, par, mine))
        return;
    reduce_range<W, LOCAL_BF16>(mine, reinterpret_cast<const u8*>(recv_p), par,
                                reinterpret_cast<Elem*>(to_p), n, me, nr,
                                reinterpret_cast<const Elem*>(from_p));
    finish_seq(blocks, state, seq);
}

// Stages scatter pieces to send0 and publishes RS work.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_scatter(ctl* c, u32* blocks, u64* state, u8* send0,
                              const typename Local<LOCAL_BF16>::type* src, u64 seq0, u64 slice,
                              u64 slice_chunks, u32 part_stride, u32 me, u32 nr, bool single_piece,
                              bool skip_me = false, bool src_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        for (u32 r = 0u; r < nr; r++) {
            if (skip_me && r == me) continue;
            pack_slice_piece<W, LOCAL_BF16>(src + u64(r) * part_stride, send0 + u64(r) * slice, lo,
                                            hi, p_lo, p_hi, tid, stride, src_al);
        }
        publish_piece(c, blocks, state, p, MODE_SCATTER_PIECE, seq0, p, slice, lo, hi);
    }
}

// Unpacks arrived gather slices and records completion.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void finish_gather(ctl* c, const u64* flag, u64* state, u32* blocks, const u8* send,
                              const u8* recv, typename Local<LOCAL_BF16>::type* dst, u64 seq,
                              u64 par, u64 slice, u64 slice_chunks, u32 part_stride, u32 me, u32 nr,
                              u32 lanes, u64 timeout, bool skip_me = false,
                              bool single_piece = false, bool dst_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
            u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                    float4 v0, v1, v2, v3;
                    prim::unpack_fp8_blk(load_fp8_blk(rp, j, is_me), v0, v1, v2, v3);
                    store_local16<LOCAL_BF16>(dst_r, j, dst_al, v0, v1, v2, v3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
            u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                if constexpr (W == Wire::Bf16) {
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        uint4 pk = is_me ? reinterpret_cast<const uint4*>(rp)[j]
                                         : load_cv4(rp + u64(j) * 16ull);
                        store_bf16_vec<LOCAL_BF16>(dst_r, j, pk, dst_al);
                    }
                } else {
                    const float* fp = reinterpret_cast<const float*>(rp);
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        float4 v = is_me ? reinterpret_cast<const float4*>(fp)[j]
                                         : prim::load_fresh4(fp + u64(j) * 4ull);
                        store_f32_vec<LOCAL_BF16>(dst_r, j, v, dst_al);
                    }
                }
            }
        }
    }
    finish_seq(blocks, state, seq);
}

// Waits on staged scatter pieces and publishes gather.
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_reduce_body(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                                    u8* send1, const u8* recv,
                                    const typename Local<LOCAL_BF16>::type* src,
                                    typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                                    u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes,
                                    u64 timeout, bool direct_self) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 par0 = seq0 & 1ull;
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    const u8* own_rs = send0 + u64(me) * slice;
    const void* own_ptr = src + u64(me) * part_stride;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo = 0ull, hi = 0ull;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 a0, a1, a2, a3;
                if (direct_self) {
                    sum_fp8_blk<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3,
                                                  own_ptr);
                } else {
                    sum_fp8_blk<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3);
                }
                if constexpr (GATHER) {
                    store_fp8_blk(send1, j, pack_fp8_16(a0, a1, a2, a3));
                } else {
                    store_local16<LOCAL_BF16>(dst, j, true, a0, a1, a2, a3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    float acc[8];
                    if (direct_self) {
                        sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc, own_ptr);
                    } else {
                        sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc);
                    }
                    float4 lo4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
                    float4 hi4 = make_float4(acc[4], acc[5], acc[6], acc[7]);
                    store_scatter_bf16<GATHER, LOCAL_BF16>(send1, dst, j, lo4, hi4);
                } else {
                    float4 acc =
                        direct_self
                            ? sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, own_ptr)
                            : sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr);
                    store_scatter_f32<GATHER, LOCAL_BF16>(send1, dst, j, acc);
                }
            }
        }
        if constexpr (GATHER) {
            publish_piece(c, blocks, state, PIECES + p, MODE_GATHER_PIECE, seq1, p, slice, lo, hi);
        }
    }
    return true;
}

// Executes one pipelined scatter-reduce round.
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                              u8* send1, const u8* recv,
                              const typename Local<LOCAL_BF16>::type* src,
                              typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                              u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes, u64 timeout,
                              bool direct_self, bool src_al = true) {
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    stage_scatter<W, LOCAL_BF16>(c, blocks, state, send0, src, seq0, slice, slice_chunks,
                                 part_stride, me, nr, single_piece, direct_self, src_al);
    return scatter_reduce_body<W, GATHER, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv,
                                                      src, dst, seq0, seq1, part_stride, chunk, me,
                                                      nr, lanes, timeout, direct_self);
}

// Waits until every block has published the last gather piece.
TESSERA_FN bool wait_all_published(ctl* c, u64* state, u64 seq1, u64 timeout) {
    __shared__ int bad;
    if (prim::leader_thread()) {
        bad = 0;
        u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
        u64 done_pub = flag_of(seq1, PIECES - 1u);
        for (u32 sp = 1u; prim::load_acquire_gpu64(state + ST_PUB) < done_pub; sp++) {
            if (check_abort(c, deadline, sp)) { bad = 1; break; }
            if (sp >= 4096u) prim::pause();
        }
    }
    prim::block_sync();
    return bad == 0;
}

// Finishes the gather stage of two-shot all-reduce after scatter-reduce.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void two_finish_gather(ctl* c, const u64* flag, u64* state, u32* blocks, const u8* send1,
                                  const u8* recv, typename Local<LOCAL_BF16>::type* dst, u64 seq1,
                                  u64 par1, u64 slice, u64 slice_chunks, u32 chunk, u32 me, u32 nr,
                                  u32 lanes, u64 timeout, bool single_piece, bool safe_dst,
                                  bool dst_al) {
    if (!safe_dst && prim::blocks() > 1u && !wait_all_published(c, state, seq1, timeout)) return;
    unpack_self_pieces<W, LOCAL_BF16>(send1, dst + u64(me) * chunk, slice, slice_chunks,
                                      single_piece, dst_al);
    finish_gather<W, LOCAL_BF16>(c, flag, state, blocks, send1, recv, dst, seq1, par1, slice,
                                 slice_chunks, chunk, me, nr, lanes, timeout, true, single_piece,
                                 dst_al);
}


// Fused reduction, optional residual add, and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void reduce_add_norm_rows(const u8* mine, u64 recv_p, u64 par, u64 resid_p,
                                     u64 weight_p, u64 out_p, u64 save_p, u32 rows, u32 width,
                                     u32 eps_bits, u32 norm_flags, u32 me, u32 nr) {
    u32 n = rows * width;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u8* weight = reinterpret_cast<const u8*>(weight_p);
    bool w_bf16 = (norm_flags & NORM_W_BF16) != 0u;
    bool mixed = (norm_flags & NORM_MIXED) != 0u;
    bool r_bf16 = mixed ? ((norm_flags & NORM_RESID_BF16) != 0u) : LOCAL_BF16;
    bool o_bf16 = mixed ? ((norm_flags & NORM_OUT_BF16) != 0u) : LOCAL_BF16;
    bool s_bf16 = mixed ? ((norm_flags & NORM_SAVE_BF16) != 0u) : LOCAL_BF16;
    bool ar_bf16 = LOCAL_BF16 || (norm_flags & NORM_AR_BF16) != 0u;
    bool plus_one = (norm_flags & NORM_PLUS_ONE) != 0u;
    u64 r_eb = r_bf16 ? 2ull : 4ull;
    u64 o_eb = o_bf16 ? 2ull : 4ull;
    u64 s_eb = s_bf16 ? 2ull : 4ull;
    constexpr u32 STEP = 256u * 16u;
    if (weight_p == 0ull) {
        for (u32 row = blockIdx.x; row < rows; row += gridDim.x) {
            const u8* resid = resid_p != 0ull
                                  ? reinterpret_cast<const u8*>(resid_p) + u64(row) * width * r_eb
                                  : nullptr;
            u8* out = reinterpret_cast<u8*>(out_p) + u64(row) * width * o_eb;
            bool r_al = resid != nullptr && (reinterpret_cast<u64>(resid) & 15ull) == 0ull;
            bool o_al = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
            u32 row_base = row * width;
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_bf16, r_al, ar_bf16,
                                            row_base, col, n, me, nr, s);
                store_any16(out, col >> 4, o_bf16, o_al, s[0], s[1], s[2], s[3]);
            }
        }
        return;
    }
    bool w_al = (reinterpret_cast<u64>(weight) & 15ull) == 0ull;
    float eps = prim::from_bits(eps_bits);
    __shared__ float sm_red[8];
    for (u32 row = blockIdx.x; row < rows; row += gridDim.x) {
        const u8* resid = resid_p != 0ull
                              ? reinterpret_cast<const u8*>(resid_p) + u64(row) * width * r_eb
                              : nullptr;
        u8* out = reinterpret_cast<u8*>(out_p) + u64(row) * width * o_eb;
        u8* save = save_p != 0ull ? reinterpret_cast<u8*>(save_p) + u64(row) * width * s_eb
                                  : nullptr;
        bool r_al = resid != nullptr && (reinterpret_cast<u64>(resid) & 15ull) == 0ull;
        bool o_al = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
        bool s_al = save != nullptr && (reinterpret_cast<u64>(save) & 15ull) == 0ull;
        float sq = 0.0f;
        u32 row_base = row * width;
        if (width <= 2u * STEP) {
            float4 cache[2][4];
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_bf16, r_al, ar_bf16,
                                                row_base, col, n, me, nr, cache[iter]);
                    if (save != nullptr) {
                        store_any16(save, col >> 4, s_bf16, s_al, cache[iter][0], cache[iter][1],
                                    cache[iter][2], cache[iter][3]);
                    }
                    sq += dot4_sq(cache[iter][0]) + dot4_sq(cache[iter][1]) +
                          dot4_sq(cache[iter][2]) + dot4_sq(cache[iter][3]);
                }
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    write_norm_16(cache[iter], weight, w_bf16, w_al, inv, plus_one, out, o_bf16,
                                  o_al, col);
                }
            }
        } else {
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_bf16, r_al, ar_bf16, row_base,
                                            col, n, me, nr, s);
                if (save != nullptr)
                    store_any16(save, col >> 4, s_bf16, s_al, s[0], s[1], s[2], s[3]);
                sq += dot4_sq(s[0]) + dot4_sq(s[1]) + dot4_sq(s[2]) + dot4_sq(s[3]);
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                if (!s_bf16 && save != nullptr) {
                    load_any16(save, col >> 4, false, s_al, s[0], s[1], s[2], s[3]);
                } else {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_bf16, r_al, ar_bf16,
                                                row_base, col, n, me, nr, s);
                }
                write_norm_16(s, weight, w_bf16, w_al, inv, plus_one, out, o_bf16, o_al, col);
            }
        }
    }
}

// Residual add, optional save, and RMS norm over cached registers.
template <typename Load16>
TESSERA_FN void norm_row_cached(Load16&& load16, u64 resid_p, const u8* weight, u64 out_p,
                                u64 save_p, u32 row, u32 width, float eps, bool plus_one,
                                bool w_bf16, bool w_al, bool r_bf16, bool o_bf16, bool s_bf16,
                                float* sm_red) {
    u64 r_eb = r_bf16 ? 2ull : 4ull;
    u64 o_eb = o_bf16 ? 2ull : 4ull;
    u64 s_eb = s_bf16 ? 2ull : 4ull;
    const u8* resid = resid_p != 0ull
                          ? reinterpret_cast<const u8*>(resid_p) + u64(row) * width * r_eb
                          : nullptr;
    u8* out = reinterpret_cast<u8*>(out_p) + u64(row) * width * o_eb;
    u8* save = save_p != 0ull ? reinterpret_cast<u8*>(save_p) + u64(row) * width * s_eb : nullptr;
    bool r_al = resid != nullptr && (reinterpret_cast<u64>(resid) & 15ull) == 0ull;
    bool o_al = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    bool s_al = save != nullptr && (reinterpret_cast<u64>(save) & 15ull) == 0ull;
    float sq = 0.0f;
    float4 cache[2][4];
#pragma unroll
    for (u32 iter = 0u; iter < 2u; iter++) {
        u32 col = (iter * 256u + threadIdx.x) << 4;
        if (col < width) {
            float4 a0, a1, a2, a3;
            load16(col, a0, a1, a2, a3);
            if (resid != nullptr) {
                float4 r0, r1, r2, r3;
                load_any16(resid, col >> 4, r_bf16, r_al, r0, r1, r2, r3);
                a0 = prim::add4(a0, r0);
                a1 = prim::add4(a1, r1);
                a2 = prim::add4(a2, r2);
                a3 = prim::add4(a3, r3);
            }
            if (weight == nullptr) {
                store_any16(out, col >> 4, o_bf16, o_al, a0, a1, a2, a3);
                continue;
            }
            cache[iter][0] = a0;
            cache[iter][1] = a1;
            cache[iter][2] = a2;
            cache[iter][3] = a3;
            if (save != nullptr) {
                store_any16(save, col >> 4, s_bf16, s_al, a0, a1, a2, a3);
            }
            sq += dot4_sq(a0) + dot4_sq(a1) + dot4_sq(a2) + dot4_sq(a3);
        }
    }
    if (weight == nullptr) return;
    float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
#pragma unroll
    for (u32 iter = 0u; iter < 2u; iter++) {
        u32 col = (iter * 256u + threadIdx.x) << 4;
        if (col < width) {
            write_norm_16(cache[iter], weight, w_bf16, w_al, inv, plus_one, out, o_bf16, o_al,
                          col);
        }
    }
}

// Residual add, optional save, and RMS norm per gathered row.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void norm_row_two(const u8* rp, bool is_me, bool ar_bf16, u64 resid_p,
                             const u8* weight, u64 out_p, u64 save_p, u32 row, u32 lr, u32 width,
                             float eps, bool plus_one, bool w_bf16, bool w_al, bool r_bf16,
                             bool o_bf16, bool s_bf16, float* sm_red) {
    u32 s_row = lr * width;
    auto load = [&](u32 col, float4& a0, float4& a1, float4& a2, float4& a3) {
        unpack_wire_16<W, LOCAL_BF16>(rp, s_row + col, is_me, ar_bf16, a0, a1, a2, a3);
    };
    norm_row_cached(load, resid_p, weight, out_p, save_p, row, width, eps, plus_one, w_bf16,
                    w_al, r_bf16, o_bf16, s_bf16, sm_red);
}

// Sums 16 reduce-scatter elements across ranks with optional BF16 rounding.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_sum_16(const u8* own_rs, const typename Local<LOCAL_BF16>::type* own_ptr,
                          const u8* recv, u64 par, u32 elem, u32 me, u32 nr, bool direct_self,
                          bool ar_bf16, float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (W == Wire::Fp8) {
        u32 blk = elem >> 4;
        if (direct_self) {
            sum_fp8_blk<true, LOCAL_BF16>(own_rs, recv, par, blk, me, nr, v0, v1, v2, v3, own_ptr);
        } else {
            sum_fp8_blk<false, LOCAL_BF16>(own_rs, recv, par, blk, me, nr, v0, v1, v2, v3);
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 idx = elem >> 3;
        float a[8], b[8];
        if (direct_self) {
            sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par, idx, me, nr, a, own_ptr);
            sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par, idx + 1u, me, nr, b, own_ptr);
        } else {
            sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par, idx, me, nr, a);
            sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par, idx + 1u, me, nr, b);
        }
        v0 = make_float4(a[0], a[1], a[2], a[3]);
        v1 = make_float4(a[4], a[5], a[6], a[7]);
        v2 = make_float4(b[0], b[1], b[2], b[3]);
        v3 = make_float4(b[4], b[5], b[6], b[7]);
    } else {
        u32 idx = elem >> 2;
        if (direct_self) {
            v0 = sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par, idx, me, nr, own_ptr);
            v1 = sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par, idx + 1u, me, nr, own_ptr);
            v2 = sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par, idx + 2u, me, nr, own_ptr);
            v3 = sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par, idx + 3u, me, nr, own_ptr);
        } else {
            v0 = sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par, idx, me, nr);
            v1 = sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par, idx + 1u, me, nr);
            v2 = sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par, idx + 2u, me, nr);
            v3 = sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par, idx + 3u, me, nr);
        }
    }
    if (LOCAL_BF16 || ar_bf16) {
        unpack_bf16x8(pack_bf16x8(v0, v1), v0, v1);
        unpack_bf16x8(pack_bf16x8(v2, v3), v2, v3);
    }
}

// Pipelined reduce-scatter fused with residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_add_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                 u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                 u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 norm_flags,
                                 u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u32 len = rows * width;
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    const u8* weight = reinterpret_cast<const u8*>(weight_p);
    bool w_bf16 = (norm_flags & NORM_W_BF16) != 0u;
    bool mixed = (norm_flags & NORM_MIXED) != 0u;
    bool r_bf16 = mixed ? ((norm_flags & NORM_RESID_BF16) != 0u) : LOCAL_BF16;
    bool o_bf16 = mixed ? ((norm_flags & NORM_OUT_BF16) != 0u) : LOCAL_BF16;
    bool s_bf16 = mixed ? ((norm_flags & NORM_SAVE_BF16) != 0u) : LOCAL_BF16;
    bool ar_bf16 = LOCAL_BF16 || (norm_flags & NORM_AR_BF16) != 0u;
    bool plus_one = (norm_flags & NORM_PLUS_ONE) != 0u;
    bool w_al = (reinterpret_cast<u64>(weight) & 15ull) == 0ull;
    float eps = prim::from_bits(eps_bits);
    u64 slice_chunks = u64(len >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(len) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    u64 len_bytes = u64(len) * Local<LOCAL_BF16>::BYTES;
    u64 total_bytes = u64(nr) * len_bytes;
    u64 own_p = from_p + u64(me) * len_bytes;
    u64 out_bytes = u64(len) * (o_bf16 ? 2ull : 4ull);
    u64 save_bytes = save_p != 0ull ? u64(len) * (s_bf16 ? 2ull : 4ull) : 0ull;
    bool direct_self = ranges_disjoint(out_p, out_bytes, own_p, len_bytes) &&
                       (save_p == 0ull || ranges_disjoint(save_p, save_bytes, own_p, len_bytes));
    bool safe_dst = ranges_disjoint(out_p, out_bytes, from_p, total_bytes) &&
                    (save_p == 0ull || ranges_disjoint(save_p, save_bytes, from_p, total_bytes));
    stage_scatter<W, LOCAL_BF16>(c, blocks, state, send0, src, seq, slice, slice_chunks, len, me,
                                 nr, single_piece, direct_self, true);
    if (!single_piece && !safe_dst && prim::blocks() > 1u &&
        !wait_all_published(c, state, seq, timeout))
        return;
    const u8* own_rs = send0 + u64(me) * slice;
    const Elem* own_ptr = src + u64(me) * len;
    u32 n_pieces = single_piece ? 1u : PIECES;
    u32 piece_rows = rows / n_pieces;
    __shared__ float sm_red[8];
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
        for (u32 i = blockIdx.x; i < piece_rows; i += gridDim.x) {
            u32 row = pi * piece_rows + i;
            u32 row_off = row * width;
            auto load = [&](u32 col, float4& a0, float4& a1, float4& a2, float4& a3) {
                rs_sum_16<W, LOCAL_BF16>(own_rs, own_ptr, recv, par, row_off + col, me, nr,
                                         direct_self, ar_bf16, a0, a1, a2, a3);
            };
            norm_row_cached(load, resid_p, weight, out_p, save_p, row, width, eps, plus_one,
                            w_bf16, w_al, r_bf16, o_bf16, s_bf16, sm_red);
        }
    }
    finish_seq(blocks, state, seq);
}

// Finishes two-shot gather with fused residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void finish_gather_add_norm(ctl* c, const u64* flag, u64* state, u32* blocks,
                                       const u8* send1, const u8* recv, u64 resid_p, u64 weight_p,
                                       u64 out_p, u64 save_p, u64 seq1, u64 par1, u32 chunk_rows,
                                       u32 width, u32 eps_bits, u32 norm_flags, u32 me, u32 nr,
                                       u32 lanes, u64 timeout, bool single_piece) {
    const u8* weight = reinterpret_cast<const u8*>(weight_p);
    bool w_bf16 = (norm_flags & NORM_W_BF16) != 0u;
    bool mixed = (norm_flags & NORM_MIXED) != 0u;
    bool r_bf16 = mixed ? ((norm_flags & NORM_RESID_BF16) != 0u) : LOCAL_BF16;
    bool o_bf16 = mixed ? ((norm_flags & NORM_OUT_BF16) != 0u) : LOCAL_BF16;
    bool s_bf16 = mixed ? ((norm_flags & NORM_SAVE_BF16) != 0u) : LOCAL_BF16;
    bool ar_bf16 = LOCAL_BF16 || (norm_flags & NORM_AR_BF16) != 0u;
    bool plus_one = (norm_flags & NORM_PLUS_ONE) != 0u;
    bool w_al = (reinterpret_cast<u64>(weight) & 15ull) == 0ull;
    float eps = prim::from_bits(eps_bits);
    u32 n_pieces = single_piece ? 1u : PIECES;
    u32 piece_rows = chunk_rows / n_pieces;
    bool overlap_me = gridDim.x > 1u && nr > 1u;
    u32 post_ranks = overlap_me ? (nr - 1u) : nr;
    u32 post_rows = post_ranks * piece_rows;
    u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
    __shared__ float sm_red[8];
    __shared__ int pub_bad;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        if (overlap_me && !prim::leader_block()) {
            if (prim::leader_thread()) {
                pub_bad = 0;
                u64 want = flag_of(seq1, p);
                for (u32 sp = 1u; prim::load_acquire_gpu64(state + ST_PUB) < want; sp++) {
                    if (check_abort(c, deadline, sp)) { pub_bad = 1; break; }
                    if (sp >= 4096u) prim::pause();
                }
            }
            prim::block_sync();
            if (pub_bad != 0) return;
            for (u32 i = blockIdx.x - 1u; i < piece_rows; i += gridDim.x - 1u) {
                u32 lr = pi * piece_rows + i;
                norm_row_two<W, LOCAL_BF16>(send1, true, ar_bf16, resid_p, weight, out_p, save_p,
                                            me * chunk_rows + lr, lr, width, eps, plus_one,
                                            w_bf16, w_al, r_bf16, o_bf16, s_bf16, sm_red);
            }
        }
        if (!wait_flags(c, flag, state, flag_of(seq1, p), me, nr, lanes, timeout)) return;
        for (u32 idx = blockIdx.x; idx < post_rows; idx += gridDim.x) {
            u32 rr = idx / piece_rows;
            u32 r = (overlap_me && rr >= me) ? (rr + 1u) : rr;
            u32 lr = pi * piece_rows + (idx - rr * piece_rows);
            bool is_me = (r == me);
            const u8* rp = is_me ? send1 : recv + recv_off(par1, r, nr);
            norm_row_two<W, LOCAL_BF16>(rp, is_me, ar_bf16, resid_p, weight, out_p, save_p,
                                        r * chunk_rows + lr, lr, width, eps, plus_one, w_bf16,
                                        w_al, r_bf16, o_bf16, s_bf16, sm_red);
        }
    }
    finish_seq(blocks, state, seq1);
}

// One-shot all-reduce fused with residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_add_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                  u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u,
                                  u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    u64 seq, par; u8* mine;
    if (!stage_publish_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p,
                                          rows * width, me, nr, lanes_arg, timeout, seq, par, mine))
        return;
    reduce_add_norm_rows<W, LOCAL_BF16>(mine, recv_p, par, resid_p, weight_p, out_p, save_p, rows,
                                        width, eps_bits, w_bf16_u, me, nr);
    finish_seq(blocks, state, seq);
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_send_body(u64 send_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p, u32 n,
                              u32 lanes_arg) {
    using Elem = typename Local<LOCAL_BF16>::type;
    constexpr bool CAN_DIRECT = (LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32);
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u64 lbytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool single = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool direct = CAN_DIRECT && !single && is_direct_send<W, LOCAL_BF16>(send_p, from_p, lbytes);
    u8* mine = direct ? reinterpret_cast<u8*>(from_p)
                      : (reinterpret_cast<u8*>(send_p) + par * SEND_BYTES);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = direct ? lbytes
                       : stage_in<W, LOCAL_BF16>(reinterpret_cast<const Elem*>(from_p), mine, n);
    u64 op = direct ? MODE_DIRECT_FULL : (single ? MODE_FULL_SINGLE : MODE_FULL);
    if constexpr (CAN_DIRECT) {
        if (direct) {
            if (prim::leader()) {
                u64 prev = state[ST_DIRECT_SEQ];
                state[ST_SPLIT_PREV] = prev;
                if (state[ST_FAULT] == 0ull) {
                    state[ST_DIRECT_SEQ] = seq;
                    state[ST_SPLIT_OK] = 1ull;
                    prim::fence_sys();
                    publish_work(c, state, op, seq, PIECES - 1u, from_p - send_p, 0ull, bytes, true);
                } else {
                    state[ST_SPLIT_OK] = 0ull;
                    if (prev != 0ull) wait_direct_ack(c, prev);
                }
                prim::timing_end(timing_of(state));
                TESSERA_PDL_GO();
            }
            return;
        }
    }
    if (prim::leader()) {
        state[ST_SPLIT_PREV] = 0ull;
        state[ST_SPLIT_OK] = 1ull;
    }
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes, true);
}

template <Wire W, bool LOCAL_BF16>
TESSERA_FN bool wait_published_one(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                   u64 from_p, u32 n, u32 me, u32 nr, u32 lanes_arg, u64 timeout,
                                   u64& seq, u64& par, u8*& mine) {
    constexpr bool CAN_DIRECT = (LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32);
    if (prim::leader()) prim::timing_begin(timing_of(state));
    seq = state[ST_SEQ] + 1ull;
    par = seq & 1ull;
    u64 lbytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool single = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool direct = CAN_DIRECT && !single && is_direct_send<W, LOCAL_BF16>(send_p, from_p, lbytes);
    mine = direct ? reinterpret_cast<u8*>(from_p)
                  : (reinterpret_cast<u8*>(send_p) + par * SEND_BYTES);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = direct ? lbytes : wire_bytes_dev<W>(n);
    u64 prev_direct = 0ull;
    if constexpr (CAN_DIRECT) {
        if (direct) {
            if (state[ST_SPLIT_OK] == 0ull) return false;
            prev_direct = state[ST_SPLIT_PREV];
        }
    }
    return wait_one_flags<CAN_DIRECT>(c, flag_p, state, seq, me, nr, lanes_arg, timeout, single,
                                      recv_p, par, bytes, direct, prev_direct, seq);
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_wait_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                              u32* blocks, u64 from_p, u64 to_p, u32 n, u32 me, u32 nr,
                              u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u64 seq, par; u8* mine;
    if (!wait_published_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, from_p, n, me, nr,
                                           lanes_arg, timeout, seq, par, mine))
        return;
    reduce_range<W, LOCAL_BF16>(mine, reinterpret_cast<const u8*>(recv_p), par,
                                reinterpret_cast<Elem*>(to_p), n, me, nr,
                                reinterpret_cast<const Elem*>(from_p));
    finish_seq(blocks, state, seq);
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_wait_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                   u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                   u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u,
                                   u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    u64 seq, par; u8* mine;
    if (!wait_published_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, from_p,
                                           rows * width, me, nr, lanes_arg, timeout, seq, par,
                                           mine))
        return;
    reduce_add_norm_rows<W, LOCAL_BF16>(mine, recv_p, par, resid_p, weight_p, out_p, save_p, rows,
                                        width, eps_bits, w_bf16_u, me, nr);
    finish_seq(blocks, state, seq);
}

}  // namespace arx

#define ARX_THREADS 256
#ifdef ARX_MIN_BLOCKS
#define ARX_BOUNDS __launch_bounds__(ARX_THREADS, ARX_MIN_BLOCKS)
#else
#define ARX_BOUNDS
#endif

#define ARX_NORM_DEF(NAME, BODY, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p, u64 save_p, \
        u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, \
        state, blocks, from_p, resid_p, weight_p, out_p, save_p, rows, width, eps_bits, w_bf16_u, \
        me, nr, lanes, timeout); }

#define ARX_NORM_SET(PREFIX, BODY) \
    ARX_NORM_DEF(PREFIX##_bf16, BODY, Bf16, false) \
    ARX_NORM_DEF(PREFIX##_f32, BODY, F32, false) \
    ARX_NORM_DEF(PREFIX##_fp8, BODY, Fp8, false) \
    ARX_NORM_DEF(PREFIX##_bf16io_bf16, BODY, Bf16, true) \
    ARX_NORM_DEF(PREFIX##_bf16io_f32, BODY, F32, true) \
    ARX_NORM_DEF(PREFIX##_bf16io_fp8, BODY, Fp8, true)
