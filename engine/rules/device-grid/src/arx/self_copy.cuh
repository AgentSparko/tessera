// Direct local-rank copies overlapped with RDMA wait.

namespace arx {

using namespace tessera;

enum class Wire { F32, Bf16, Fp8 };

template <bool LOCAL_BF16>
struct Local {
    using type = float;
    static constexpr u64 BYTES = 4ull;
};

template <>
struct Local<true> {
    using type = u16;
    static constexpr u64 BYTES = 2ull;
};

constexpr u64 SEND_BYTES = 64ull << 20;
constexpr u64 FAULT_BIT = 1ull << 63;
constexpr u64 ONE_PIECE_SLICE = 256ull << 10;
constexpr u64 FLAG_STRIDE = 32;
constexpr u32 RING_CAP = 64;

constexpr u64 MODE_FULL = 0;
constexpr u64 MODE_GATHER = 2;
constexpr u64 MODE_SCATTER_PIECE = 3;
constexpr u64 MODE_GATHER_PIECE = 4;
constexpr u64 MODE_FULL_SINGLE = 5;
constexpr u64 MODE_RS_RING_HOP1 = 6;
constexpr u64 MODE_RS_RING_HOP2 = 7;
constexpr u64 MODE_DIRECT_FULL = 8;
constexpr u32 LANES_SINGLE_BIT = 1u << 16;
constexpr u32 LANES_RING_BIT = 1u << 17;
constexpr u32 NORM_W_BF16 = 1u << 0;
constexpr u32 NORM_RESID_BF16 = 1u << 1;
constexpr u32 NORM_OUT_BF16 = 1u << 2;
constexpr u32 NORM_SAVE_BF16 = 1u << 3;
constexpr u32 NORM_MIXED = 1u << 4;
constexpr u32 NORM_AR_BF16 = 1u << 5;
constexpr u32 NORM_PLUS_ONE = 1u << 6;
constexpr u64 TAIL_TAG = 0x7FF5D1A900000000ull;

constexpr u64 DIRECT_OFF = 2ull * SEND_BYTES;
constexpr u64 DIRECT_SLOTS = 3ull;
constexpr u64 DIRECT_SLOT_BYTES = 256ull << 10;

// State slots: 0..4=core, 4..9=Timing, 9=direct_seq, 10=fault, 11..13=split.
constexpr u32 ST_SEQ = 0;
constexpr u32 ST_GO = 1;
constexpr u32 ST_PUB = 2;
constexpr u32 ST_WORK = 3;
constexpr u32 ST_TIMING = 4;
constexpr u32 ST_DIRECT_SEQ = 9;
constexpr u32 ST_FAULT = 10;
constexpr u32 ST_SPLIT_PREV = 11;
constexpr u32 ST_SPLIT_OK = 12;

// Block counters: RS stage (0..16), AG publish (16..32), one-shot, finish.
constexpr u32 BLK_ONE = 32;
constexpr u32 BLK_DONE = 33;
constexpr u32 BLK_HOP2 = 34;

struct work {
    u64 op;
    u64 seq;
    u64 piece;
    u64 slice;
    u64 lo;
    u64 hi;
    u64 tag;
};

struct ctl {
    u64 seq;
    u64 bytes[2];
    u64 mode[2];
    u64 stop;
    u64 done;
    u64 err;
    u64 gpu_err;
    u64 direct_ack;
    u64 pad0;
    u64 quiesced;
    u64 pad[4];
    work ring[RING_CAP];
};

TESSERA_FN u64 flag_of(u64 seq, u32 piece) {
    return seq * FLAG_STRIDE + u64(piece) + 1ull;
}

template <Wire W>
TESSERA_FN u64 wire_bytes_dev(u32 n) {
    if constexpr (W == Wire::Fp8) {
        return u64(n >> 10) * 1152ull + u64(n & 1023u) * 4ull;
    } else if constexpr (W == Wire::Bf16) {
        return u64(n) * 2ull;
    } else {
        return u64(n) * 4ull;
    }
}

// True for aligned direct-stage slots matching wire form.
template <Wire W, bool LOCAL_BF16>
TESSERA_FN bool is_direct_send(u64 send_p, u64 from_p, u64 bytes) {
    u64 db = send_p + DIRECT_OFF;
    return ((LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32)) && from_p >= db &&
           from_p < db + DIRECT_SLOTS * DIRECT_SLOT_BYTES &&
           ((from_p - db) & (DIRECT_SLOT_BYTES - 1ull)) == 0ull &&
           bytes <= DIRECT_SLOT_BYTES;
}

// True when two byte ranges have no overlap.
TESSERA_FN bool ranges_disjoint(u64 a, u64 a_len, u64 b, u64 b_len) {
    return (a <= b && a_len <= b - a) || (b <= a && b_len <= a - b);
}

TESSERA_FN uint4 load_cv4(const void* p);
TESSERA_FN u64 recv_off(u64 par, u32 src, u32 nr);
TESSERA_FN void piece_bounds(u64 slice, u32 p, u64& lo, u64& hi);
using prim::pack_bf16x8;
using prim::unpack_bf16x8;
TESSERA_FN uint2 pack_bf16x4(float4 v);
TESSERA_FN void load_f32x16(const float* src, u64 blk, bool aligned, float4& v0, float4& v1,
                            float4& v2, float4& v3);
TESSERA_FN void store_f32x16(float* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                             float4 v3);
TESSERA_FN void load_bf16x16(const u16* src, u64 blk, bool aligned, float4& v0, float4& v1,
                             float4& v2, float4& v3);
TESSERA_FN void store_bf16x16(u16* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                              float4 v3);
TESSERA_FN prim::Fp8Blk pack_fp8_16(float4 v0, float4 v1, float4 v2, float4 v3);

template <bool LOCAL_BF16>
TESSERA_FN void load_local16(const typename Local<LOCAL_BF16>::type* src, u64 blk, bool aligned,
                             float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (LOCAL_BF16) {
        load_bf16x16(src, blk, aligned, v0, v1, v2, v3);
    } else {
        load_f32x16(src, blk, aligned, v0, v1, v2, v3);
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_local16(typename Local<LOCAL_BF16>::type* dst, u64 blk, bool aligned,
                              float4 v0, float4 v1, float4 v2, float4 v3) {
    if constexpr (LOCAL_BF16) {
        store_bf16x16(dst, blk, aligned, v0, v1, v2, v3);
    } else {
        store_f32x16(dst, blk, aligned, v0, v1, v2, v3);
    }
}

TESSERA_FN void load_any16(const u8* src, u64 blk, bool bf16, bool aligned, float4& v0, float4& v1,
                           float4& v2, float4& v3) {
    if (bf16) {
        load_bf16x16(reinterpret_cast<const u16*>(src), blk, aligned, v0, v1, v2, v3);
    } else {
        load_f32x16(reinterpret_cast<const float*>(src), blk, aligned, v0, v1, v2, v3);
    }
}

TESSERA_FN void store_any16(u8* dst, u64 blk, bool bf16, bool aligned, float4 v0, float4 v1,
                            float4 v2, float4 v3) {
    if (bf16) {
        store_bf16x16(reinterpret_cast<u16*>(dst), blk, aligned, v0, v1, v2, v3);
    } else {
        store_f32x16(reinterpret_cast<float*>(dst), blk, aligned, v0, v1, v2, v3);
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_bf16_vec(typename Local<LOCAL_BF16>::type* dst_r, u32 j, uint4 pk, bool al) {
    if constexpr (LOCAL_BF16) {
        if (al) {
            reinterpret_cast<uint4*>(dst_r)[j] = pk;
        } else {
            u32 w[4] = {pk.x, pk.y, pk.z, pk.w};
            u16* d = dst_r + u64(j) * 8ull;
            for (int k = 0; k < 4; k++) { d[k * 2] = u16(w[k]); d[k * 2 + 1] = u16(w[k] >> 16); }
        }
    } else {
        float4 a, b;
        unpack_bf16x8(pk, a, b);
        if (al) {
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
        } else {
            float* d = dst_r + u64(j) * 8ull;
            d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
            d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
        }
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_f32_vec(typename Local<LOCAL_BF16>::type* dst_r, u32 j, float4 v, bool al) {
    if constexpr (LOCAL_BF16) {
        uint2 pk = pack_bf16x4(v);
        if (al) {
            reinterpret_cast<uint2*>(dst_r)[j] = pk;
        } else {
            u16* d = dst_r + u64(j) * 4ull;
            d[0] = u16(pk.x); d[1] = u16(pk.x >> 16); d[2] = u16(pk.y); d[3] = u16(pk.y >> 16);
        }
    } else if (al) {
        reinterpret_cast<float4*>(dst_r)[j] = v;
    } else {
        float* d = dst_r + u64(j) * 4ull;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    }
}

// Unpacks FP8 blocks and tail elements into `dst_r`.
template <bool LOCAL_BF16, typename LoadBlk, typename LoadTail>
TESSERA_FN void unpack_fp8_rank(typename Local<LOCAL_BF16>::type* dst_r, u32 n, bool dst_aligned,
                                u32 tid, u32 stride, LoadBlk load_blk, LoadTail load_tail) {
    u32 n_chunks = n >> 10;
    u32 n_blks = n_chunks << 6;
    for (u32 j = tid; j < n_blks; j += stride) {
        float4 v0, v1, v2, v3;
        prim::unpack_fp8_blk(load_blk(j), v0, v1, v2, v3);
        store_local16<LOCAL_BF16>(dst_r, j, dst_aligned, v0, v1, v2, v3);
    }
    u32 base = n_chunks << 10;
    for (u32 i = tid; i < n - base; i += stride) {
        dst_r[base + i] = load_tail(base, i);
    }
}

// Copies local rank data directly with wire rounding.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_one(const typename Local<LOCAL_BF16>::type* src_r,
                              typename Local<LOCAL_BF16>::type* dst_r, u32 n, bool src_aligned,
                              bool dst_aligned) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if constexpr (W == Wire::Fp8) {
        unpack_fp8_rank<LOCAL_BF16>(
            dst_r, n, dst_aligned, tid, stride,
            [&](u32 j) {
                float4 v0, v1, v2, v3;
                load_local16<LOCAL_BF16>(src_r, j, src_aligned, v0, v1, v2, v3);
                return pack_fp8_16(v0, v1, v2, v3);
            },
            [&](u32 base, u32 i) { return src_r[base + i]; });
    } else if constexpr (LOCAL_BF16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            reinterpret_cast<uint4*>(dst_r)[j] = reinterpret_cast<const uint4*>(src_r)[j];
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            float4 a = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull];
            float4 b = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull + 1ull];
            unpack_bf16x8(pack_bf16x8(a, b), a, b);
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            dst_r[i] = prim::from_bits(u32(prim::to_bf16(src_r[i])) << 16);
        }
    } else {
        u32 v4 = (src_aligned && dst_aligned) ? (n >> 2) : 0u;
        for (u32 j = tid; j < v4; j += stride) {
            reinterpret_cast<float4*>(dst_r)[j] = reinterpret_cast<const float4*>(src_r)[j];
        }
        for (u32 i = (v4 << 2) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    }
}

// Copies local rank columns at `col_off` in row-major `out`.
template <bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_rows_at(const typename Local<LOCAL_BF16>::type* src,
                                  typename Local<LOCAL_BF16>::type* out, u32 rows, u32 width,
                                  u32 col_off, u32 cols) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (width & mask) == 0u && (col_off & mask) == 0u && (cols & mask) == 0u &&
                   (reinterpret_cast<u64>(src) & 15ull) == 0ull &&
                   (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    if (aligned) {
        u32 shift = LOCAL_BF16 ? 3u : 2u;
        u32 wv = width >> shift;
        u32 totv = rows * wv;
        for (u32 q = tid; q < totv; q += stride) {
            u32 row = rows == 1u ? 0u : (q / wv);
            u32 cv = rows == 1u ? q : (q - row * wv);
            u64 s_off = u64(row) * width + (u64(cv) << shift);
            u64 d_off = u64(row) * cols + col_off + (u64(cv) << shift);
            if constexpr (LOCAL_BF16) {
                *reinterpret_cast<uint4*>(out + d_off) =
                    *reinterpret_cast<const uint4*>(src + s_off);
            } else {
                *reinterpret_cast<float4*>(out + d_off) =
                    *reinterpret_cast<const float4*>(src + s_off);
            }
        }
    } else {
        u32 tot = rows * width;
        for (u32 i = tid; i < tot; i += stride) {
            u32 row = rows == 1u ? 0u : (i / width);
            u32 j = rows == 1u ? i : (i - row * width);
            out[u64(row) * cols + col_off + j] = src[i];
        }
    }
}

// Copies local rank columns directly for uniform row-major all-gather.
template <bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_rows(const typename Local<LOCAL_BF16>::type* src,
                               typename Local<LOCAL_BF16>::type* out, u32 rows, u32 width, u32 me,
                               u32 nr) {
    copy_self_rows_at<LOCAL_BF16>(src, out, rows, width, me * width, width * nr);
}

// Stages one 16-byte-bounded byte slice [lo, hi) into `dst`.
template <bool LOCAL_BF16>
TESSERA_FN void stage_piece_bytes(const typename Local<LOCAL_BF16>::type* src, u8* dst, u64 lo,
                                  u64 hi, bool src_aligned) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if (src_aligned) {
        for (u32 q = u32(lo >> 4) + tid, v_hi = u32(hi >> 4); q < v_hi; q += stride) {
            reinterpret_cast<uint4*>(dst)[q] = reinterpret_cast<const uint4*>(src)[q];
        }
    } else {
        constexpr u64 EB = Local<LOCAL_BF16>::BYTES;
        Elem* out = reinterpret_cast<Elem*>(dst);
        for (u32 i = u32(lo / EB) + tid, e_hi = u32(hi / EB); i < e_hi; i += stride) {
            out[i] = src[i];
        }
    }
}

// Unpacks one rank's slice into `out` at `col_off`.
template <bool LOCAL_BF16>
TESSERA_FN void unpack_rank_rows(const u8* rp, typename Local<LOCAL_BF16>::type* out, u32 rows,
                                 u32 width, u32 col_off, u32 cols, bool is_me, bool aligned,
                                 u32 lo, u32 hi) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if (aligned) {
        u32 shift = LOCAL_BF16 ? 3u : 2u;
        u32 wv = width >> shift;
        for (u32 q = lo + tid; q < hi; q += stride) {
            u32 row = rows == 1u ? 0u : (q / wv);
            u32 cv = rows == 1u ? q : (q - row * wv);
            u64 d_off = u64(row) * cols + col_off + (u64(cv) << shift);
            if constexpr (LOCAL_BF16) {
                const u8* sp = rp + u64(q) * 16ull;
                uint4 v = is_me ? *reinterpret_cast<const uint4*>(sp) : load_cv4(sp);
                *reinterpret_cast<uint4*>(out + d_off) = v;
            } else {
                const float* sp = reinterpret_cast<const float*>(rp) + (u64(q) << 2);
                float4 v = is_me ? *reinterpret_cast<const float4*>(sp) : prim::load_fresh4(sp);
                *reinterpret_cast<float4*>(out + d_off) = v;
            }
        }
    } else {
        const Elem* sp = reinterpret_cast<const Elem*>(rp);
        for (u32 i = lo + tid; i < hi; i += stride) {
            u32 row = rows == 1u ? 0u : (i / width);
            u32 j = rows == 1u ? i : (i - row * width);
            out[u64(row) * cols + col_off + j] = is_me ? sp[i] : prim::load_fresh(sp + i);
        }
    }
}

// Unpacks one pipelined piece across all uneven peers.
template <bool LOCAL_BF16>
TESSERA_FN void unpack_uneven_piece(const u8* recv, u64 par, typename Local<LOCAL_BF16>::type* out,
                                    u32 rows, const u32* w, const u32* off, u32 cols, u32 me,
                                    u32 nr, u32 p, bool to_al) {
    constexpr u64 EB = Local<LOCAL_BF16>::BYTES;
    for (u32 src = 0u; src < nr; src++) {
        if (src == me) continue;
        u64 lo, hi;
        piece_bounds(u64(rows) * u64(w[src]) * EB, p, lo, hi);
        u32 r_lo = to_al ? u32(lo >> 4) : u32(lo / EB);
        u32 r_hi = to_al ? u32(hi >> 4) : u32(hi / EB);
        unpack_rank_rows<LOCAL_BF16>(recv + recv_off(par, src, nr), out, rows, w[src], off[src],
                                     cols, false, to_al, r_lo, r_hi);
    }
}

// Unpacks all ranks for one-shot uneven all-gather.
template <bool LOCAL_BF16>
TESSERA_FN void unpack_uneven_all(const u8* mine_b, const u8* recv, u64 par,
                                  typename Local<LOCAL_BF16>::type* out, u32 rows, const u32* w,
                                  const u32* off, u32 cols, u32 me, u32 nr, bool direct_self,
                                  bool to_al) {
    u32 shift = LOCAL_BF16 ? 3u : 2u;
    for (u32 src = 0u; src < nr; src++) {
        if (src == me && direct_self) continue;
        const u8* rp = src == me ? mine_b : recv + recv_off(par, src, nr);
        u32 hi = to_al ? (rows * (w[src] >> shift)) : (rows * w[src]);
        unpack_rank_rows<LOCAL_BF16>(rp, out, rows, w[src], off[src], cols, src == me, to_al, 0u,
                                     hi);
    }
}

}  // namespace arx
