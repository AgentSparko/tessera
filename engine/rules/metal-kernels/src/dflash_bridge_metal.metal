// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MDB_WARPS
#define MDB_WARPS 4u
#endif
#ifndef MDB_RN_WARPS
#define MDB_RN_WARPS 0u
#endif

constant constexpr uint MDB_THREADS = MDB_WARPS * 32u;
#if MDB_RN_WARPS > 0
constant constexpr uint MDB_RN_W = MDB_RN_WARPS;
#else
constant constexpr uint MDB_RN_W = MDB_WARPS;
#endif
constant constexpr uint MDB_RN_THREADS = MDB_RN_W * 32u;

static inline ushort mdb_to_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return ushort((b >> 16u) | 0x0040u);
    uint lsb = (b >> 16u) & 1u;
    return ushort((b + 0x7FFFu + lsb) >> 16u);
}

static inline float mdb_from_bf16(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

static inline float mdb_round_bf16(float v) {
    return mdb_from_bf16(mdb_to_bf16(v));
}

static inline float mdb_maybe_bf16(float x, bool round) {
    return round ? mdb_round_bf16(x) : x;
}

static inline float4 mdb_round4(float4 v, bool round) {
    if (!round) return v;
    return float4(
        mdb_round_bf16(v.x), mdb_round_bf16(v.y),
        mdb_round_bf16(v.z), mdb_round_bf16(v.w));
}

static inline float mdb_ld1(device const uchar *p, ulong o, bool bf16) {
    return bf16 ? mdb_from_bf16(((device const ushort *)p)[o])
                : ((device const float *)p)[o];
}

static inline void mdb_st1(device uchar *p, ulong o, bool bf16, float v) {
    if (bf16) {
        ((device ushort *)p)[o] = mdb_to_bf16(v);
    } else {
        ((device float *)p)[o] = v;
    }
}

static inline float4 mdb_ld4(device const uchar *p, ulong o, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)p + o);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)p + o);
}

static inline void mdb_st4(device uchar *p, ulong o, bool bf16, float4 v) {
    if (bf16) {
        ushort4 u = ushort4(
            mdb_to_bf16(v.x), mdb_to_bf16(v.y),
            mdb_to_bf16(v.z), mdb_to_bf16(v.w));
        *(device ushort4 *)((device ushort *)p + o) = u;
        return;
    }
    *(device float4 *)((device float *)p + o) = v;
}

template <uint WARPS>
static inline float mdb_group_sum(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_sum(v);
    if constexpr (WARPS == 1u) {
        return v;
    }
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tot);
}

static inline float mdb_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float4 mdb_mul_add(float4 rv, float4 dv, float s, bool mul_bf16, bool add_bf16) {
    float x0 = mdb_maybe_bf16(rv.x + mdb_maybe_bf16(s * dv.x, mul_bf16), add_bf16);
    float x1 = mdb_maybe_bf16(rv.y + mdb_maybe_bf16(s * dv.y, mul_bf16), add_bf16);
    float x2 = mdb_maybe_bf16(rv.z + mdb_maybe_bf16(s * dv.z, mul_bf16), add_bf16);
    float x3 = mdb_maybe_bf16(rv.w + mdb_maybe_bf16(s * dv.w, mul_bf16), add_bf16);
    return float4(x0, x1, x2, x3);
}

static inline float mdb_gate_lane(
    float q, float s, float b, bool a1_bf16, bool a2_bf16, bool sig_bf16) {
    float a1 = mdb_maybe_bf16(q + s, a1_bf16);
    float a2 = mdb_maybe_bf16(a1 + b, a2_bf16);
    return mdb_maybe_bf16(mdb_sigmoid(a2), sig_bf16);
}

static inline float4 mdb_e4m3_4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return float4(select(norm, sub, abs(norm) < half4(0.015625h)));
}

static inline float mdb_dot4_nib(float acc, ushort packed, float sc, float4 xv) {
    float w0 = float(int(packed & 0xFu) - 8);
    float w1 = float(int((packed >> 4u) & 0xFu) - 8);
    float w2 = float(int((packed >> 8u) & 0xFu) - 8);
    float w3 = float(int((packed >> 12u) & 0xFu) - 8);
    float d = fma(w0, xv.x, fma(w1, xv.y, fma(w2, xv.z, w3 * xv.w)));
    return fma(d, sc, acc);
}

static inline void mdb_gate_apply(
    device const uchar *q, device const uchar *s, device const uchar *bias,
    device const uchar *v, device uchar *out,
    uint picks, uint block, uint k_cand, uint rank, uint flags, bool refine,
    uint tg, uint tid) {
    uint n = block - 1u;
    uint r4 = rank >> 2u;
    uint gid = tg * MDB_THREADS + tid;
    uint total = refine ? (picks * n * k_cand * r4) : (picks * n * r4);
    if (gid >= total) return;
    uint row = gid / r4;
    uint c = (gid % r4) << 2u;
    uint pn_idx = refine ? (row / k_cand) : row;
    uint base_row = (pn_idx / n) * block + (pn_idx % n);
    ulong q_off = ulong(base_row + 1u) * ulong(rank) + c;
    ulong sv_off = ulong(refine ? row : base_row) * ulong(rank) + c;
    ulong out_off = ulong(row) * ulong(rank) + c;
    float4 qv = mdb_ld4(q, q_off, (flags & 1u) != 0u);
    float4 sv = mdb_ld4(s, sv_off, (flags & 2u) != 0u);
    float4 bv = mdb_ld4(bias, ulong(c), (flags & 4u) != 0u);
    float4 vv = mdb_ld4(v, sv_off, (flags & 8u) != 0u);
    bool a1 = (flags & 32u) != 0u;
    bool a2 = (flags & 64u) != 0u;
    bool sg = (flags & 128u) != 0u;
    mdb_st4(
        out, out_off, (flags & 16u) != 0u,
        float4(
            mdb_gate_lane(qv.x, sv.x, bv.x, a1, a2, sg) * vv.x,
            mdb_gate_lane(qv.y, sv.y, bv.y, a1, a2, sg) * vv.y,
            mdb_gate_lane(qv.z, sv.z, bv.z, a1, a2, sg) * vv.z,
            mdb_gate_lane(qv.w, sv.w, bv.w, a1, a2, sg) * vv.w));
}

kernel void mdb_codes(
    device const uchar *proj_in [[buffer(0)]],
    device const uchar *codebook [[buffer(1)]],
    device const uint *block_tokens [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &picks [[buffer(4)]],
    constant uint &block [[buffer(5)]],
    constant uint &width [[buffer(6)]],
    constant uint &vocab [[buffer(7)]],
    constant uint &first [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &flags [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint row = tg;
    if (row >= picks * block) return;
    uint t = row % block;
    bool proj_bf16 = (flags & 1u) != 0u;
    bool cb_bf16 = (flags & 2u) != 0u;
    bool out_bf16 = (flags & 4u) != 0u;
    ulong row_off = ulong(row) * ulong(width);

    if (t == 0u) {
        uint id = block_tokens[row];
        bool ok = (id >= first) && ((id - first) < vocab);
        ulong cb_off = ok ? ulong(id - first) * ulong(width) : 0ul;
        for (uint c = tid * 4u; c < width; c += MDB_THREADS * 4u) {
            float4 v = ok ? (mdb_ld4(codebook, cb_off + c, cb_bf16) * scale) : float4(0.0f);
            mdb_st4(out, row_off + c, out_bf16, v);
        }
        return;
    }

    threadgroup float ws[MDB_WARPS];
    float sq = 0.0f;
    for (uint c = tid * 4u; c < width; c += MDB_THREADS * 4u) {
        float4 v = mdb_ld4(proj_in, row_off + c, proj_bf16);
        sq += dot(v, v);
    }
    float tot = mdb_group_sum<MDB_WARPS>(sq, ws, tid >> 5u, tid & 31u);
    float inv = rsqrt(tot / float(width) + eps);
    for (uint c = tid * 4u; c < width; c += MDB_THREADS * 4u) {
        float4 v = mdb_ld4(proj_in, row_off + c, proj_bf16);
        mdb_st4(out, row_off + c, out_bf16, v * inv);
    }
}

kernel void mdb_rms(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    constant uint &flags [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint row = tg;
    if (row >= rows) return;
    bool a_bf16 = (flags & 1u) != 0u;
    bool b_bf16 = (flags & 2u) != 0u;
    bool out_bf16 = (flags & 4u) != 0u;
    bool mid_bf16 = (flags & 8u) != 0u;
    ulong row_off = ulong(row) * ulong(width);

    threadgroup float ws[MDB_WARPS];
    float sum = 0.0f;
    for (uint c = tid * 4u; c < width; c += MDB_THREADS * 4u) {
        float4 av = mdb_ld4(a, row_off + c, a_bf16);
        float4 bv = mdb_ld4(b, row_off + c, b_bf16);
        sum += mdb_maybe_bf16(av.x * bv.x, mid_bf16);
        sum += mdb_maybe_bf16(av.y * bv.y, mid_bf16);
        sum += mdb_maybe_bf16(av.z * bv.z, mid_bf16);
        sum += mdb_maybe_bf16(av.w * bv.w, mid_bf16);
    }
    float tot = mdb_group_sum<MDB_WARPS>(sum, ws, tid >> 5u, tid & 31u);
    if (tid == 0u) {
        mdb_st1(out, ulong(row), out_bf16, tot / float(width));
    }
}

kernel void mdb_gate(
    device const uchar *q [[buffer(0)]],
    device const uchar *s [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device const uchar *v [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &picks [[buffer(5)]],
    constant uint &block [[buffer(6)]],
    constant uint &rank [[buffer(7)]],
    constant uint &flags [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    mdb_gate_apply(q, s, bias, v, out, picks, block, 1u, rank, flags, false, tg, tid);
}

kernel void mdb_rgate(
    device const uchar *q [[buffer(0)]],
    device const uchar *s [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device const uchar *v [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &picks [[buffer(5)]],
    constant uint &block [[buffer(6)]],
    constant uint &k_cand [[buffer(7)]],
    constant uint &rank [[buffer(8)]],
    constant uint &flags [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    mdb_gate_apply(q, s, bias, v, out, picks, block, k_cand, rank, flags, true, tg, tid);
}

kernel void mdb_out(
    device const uchar *raw [[buffer(0)]],
    device const uchar *rms [[buffer(1)]],
    device const uchar *delta [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &picks [[buffer(4)]],
    constant uint &block [[buffer(5)]],
    constant uint &hidden [[buffer(6)]],
    constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint h4 = hidden >> 2u;
    uint gid = tg * MDB_THREADS + tid;
    if (gid >= picks * block * h4) return;
    uint c4 = gid % h4;
    uint row = gid / h4;
    uint t = row % block;
    uint p = row / block;
    uint c = c4 << 2u;
    ulong raw_off = ulong(row) * ulong(hidden) + c;
    float4 rv = mdb_ld4(raw, raw_off, (flags & 1u) != 0u);
    bool out_bf16 = (flags & 8u) != 0u;
    if (t == 0u) {
        mdb_st4(out, raw_off, out_bf16, rv);
        return;
    }
    uint d_row = p * (block - 1u) + (t - 1u);
    ulong d_off = ulong(d_row) * ulong(hidden) + c;
    float s = mdb_ld1(rms, ulong(row), (flags & 2u) != 0u);
    float4 dv = mdb_ld4(delta, d_off, (flags & 4u) != 0u);
    bool mul_bf16 = (flags & 16u) != 0u;
    mdb_st4(out, raw_off, out_bf16, mdb_mul_add(rv, dv, s, mul_bf16, false));
}

kernel void mdb_gpred(
    device const uchar *codebook [[buffer(0)]],
    device const uint *block_tokens [[buffer(1)]],
    device const uint *cands_flat [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &picks [[buffer(4)]],
    constant uint &block [[buffer(5)]],
    constant uint &k_cand [[buffer(6)]],
    constant uint &width [[buffer(7)]],
    constant uint &vocab [[buffer(8)]],
    constant uint &first [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &flags [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint n = block - 1u;
    uint w4 = width >> 2u;
    uint gid = tg * MDB_THREADS + tid;
    if (gid >= picks * n * k_cand * w4) return;
    uint c4 = gid % w4;
    uint row = gid / w4;
    uint j = row % k_cand;
    uint pn_idx = row / k_cand;
    uint s = pn_idx % n;
    uint p = pn_idx / n;
    uint c = c4 << 2u;
    uint id = (s == 0u) ? block_tokens[p * block]
                        : cands_flat[(p * n + (s - 1u)) * k_cand + j];
    float4 v = float4(0.0f);
    if (id >= first && (id - first) < vocab) {
        ulong cb_off = ulong(id - first) * ulong(width) + c;
        v = mdb_ld4(codebook, cb_off, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u) v *= scale;
    }
    mdb_st4(out, ulong(row) * ulong(width) + c, (flags & 2u) != 0u, v);
}

kernel void mdb_rnorm(
    device const uchar *raw [[buffer(0)]],
    device const uchar *rms [[buffer(1)]],
    device const uchar *delta [[buffer(2)]],
    device const uchar *norm_w [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &picks [[buffer(5)]],
    constant uint &block [[buffer(6)]],
    constant uint &k_cand [[buffer(7)]],
    constant uint &hidden [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    constant uint &flags [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint n = block - 1u;
    uint row = tg;
    if (row >= picks * n * k_cand) return;
    uint pn_idx = row / k_cand;
    uint t = pn_idx % n;
    uint p = pn_idx / n;
    uint raw_row = p * block + t + 1u;

    bool raw_bf16 = (flags & 1u) != 0u;
    bool rms_bf16 = (flags & 2u) != 0u;
    bool delta_bf16 = (flags & 4u) != 0u;
    bool w_bf16 = (flags & 8u) != 0u;
    bool out_bf16 = (flags & 16u) != 0u;
    bool mul_bf16 = (flags & 32u) != 0u;
    bool add_bf16 = (flags & 64u) != 0u;
    bool raw_sl_bf16 = (flags & 128u) != 0u;

    float s = mdb_ld1(rms, ulong(raw_row), rms_bf16);
    ulong raw_base = ulong(raw_row) * ulong(hidden);
    ulong row_base = ulong(row) * ulong(hidden);

    threadgroup float ws[MDB_RN_W];
    float sq = 0.0f;
    for (uint c = tid * 4u; c < hidden; c += MDB_RN_THREADS * 4u) {
        float4 rv = mdb_round4(mdb_ld4(raw, raw_base + c, raw_bf16), raw_sl_bf16);
        float4 dv = mdb_ld4(delta, row_base + c, delta_bf16);
        float4 xv = mdb_mul_add(rv, dv, s, mul_bf16, add_bf16);
        sq += dot(xv, xv);
    }
    float tot = mdb_group_sum<MDB_RN_W>(sq, ws, tid >> 5u, tid & 31u);
    float inv = rsqrt(tot / float(hidden) + eps);
    for (uint c = tid * 4u; c < hidden; c += MDB_RN_THREADS * 4u) {
        float4 rv = mdb_round4(mdb_ld4(raw, raw_base + c, raw_bf16), raw_sl_bf16);
        float4 dv = mdb_ld4(delta, row_base + c, delta_bf16);
        float4 xv = mdb_mul_add(rv, dv, s, mul_bf16, add_bf16);
        float4 wv = mdb_ld4(norm_w, ulong(c), w_bf16);
        mdb_st4(out, row_base + c, out_bf16, xv * (inv * wv));
    }
}

kernel void mdb_dot(
    device const uchar *x [[buffer(0)]],
    device const uchar *w [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant uint &batches [[buffer(3)]],
    constant uint &m [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    constant uint &k [[buffer(6)]],
    constant uint &x_div [[buffer(7)]],
    constant uint &flags [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint out_idx = tg * MDB_WARPS + sg;
    if (out_idx >= batches * m * n) return;
    uint mn = m * n;
    uint b = out_idx / mn;
    uint rem = out_idx - b * mn;
    uint mi = rem / n;
    uint ni = rem - mi * n;
    uint x_row = (b * m + mi) / x_div;
    uint w_row = b * n + ni;

    bool x_bf16 = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;
    bool out_bf16 = (flags & 4u) != 0u;
    ulong x_base = ulong(x_row) * ulong(k);
    ulong w_base = ulong(w_row) * ulong(k);

    float acc = 0.0f;
    for (uint c = lane * 4u; c < k; c += 128u) {
        float4 xv = mdb_ld4(x, x_base + c, x_bf16);
        float4 wv = mdb_ld4(w, w_base + c, w_bf16);
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) mdb_st1(out, ulong(out_idx), out_bf16, acc);
}

kernel void mdb_gdot(
    device const uchar *x [[buffer(0)]],
    device const uchar *table [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &batches [[buffer(4)]],
    constant uint &m [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &k [[buffer(7)]],
    constant uint &x_div [[buffer(8)]],
    constant uint &vocab [[buffer(9)]],
    constant uint &first [[buffer(10)]],
    constant uint &flags [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint out_idx = tg * MDB_WARPS + sg;
    if (out_idx >= batches * m * n) return;
    uint mn = m * n;
    uint b = out_idx / mn;
    uint rem = out_idx - b * mn;
    uint mi = rem / n;
    uint ni = rem - mi * n;
    uint id = ids[b * n + ni];
    bool out_bf16 = (flags & 4u) != 0u;
    if (id < first || (id - first) >= vocab) {
        if (lane == 0u) mdb_st1(out, ulong(out_idx), out_bf16, 0.0f);
        return;
    }
    uint x_row = (b * m + mi) / x_div;
    uint w_row = id - first;
    bool x_bf16 = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;
    bool w_int4 = (flags & 8u) != 0u;
    bool w_fp8 = (flags & 16u) != 0u;
    ulong x_base = ulong(x_row) * ulong(k);

    float acc = 0.0f;
    if (w_int4) {
        ulong row_bytes = ulong(k >> 5u) * 18ul;
        device const uchar *w_ptr = table + ulong(w_row) * row_bytes;
        uint nib_off = 2u + ((lane & 7u) << 1u);
        for (uint c = lane * 4u; c < k; c += 128u) {
            float4 xv = mdb_ld4(x, x_base + c, x_bf16);
            device const uchar *gp = w_ptr + ulong(c >> 5u) * 18ul;
            float sc = float(*(device const half *)gp);
            ushort pk = *(device const ushort *)(gp + nib_off);
            acc = mdb_dot4_nib(acc, pk, sc, xv);
        }
    } else if (w_fp8) {
        ulong row_bytes = ulong(k >> 7u) * 132ul;
        device const uchar *w_ptr = table + ulong(w_row) * row_bytes;
        uint fp8_off = 4u + (lane << 2u);
        for (uint c = lane * 4u; c < k; c += 128u) {
            float4 xv = mdb_ld4(x, x_base + c, x_bf16);
            device const uchar *gp = w_ptr + ulong(c >> 7u) * 132ul;
            float sc = *(device const float *)gp;
            uchar4 raw = uchar4(*(device const packed_uchar4 *)(gp + fp8_off));
            float4 wv = mdb_e4m3_4(raw);
            acc = fma(dot(xv, wv), sc, acc);
        }
    } else {
        ulong w_base = ulong(w_row) * ulong(k);
        for (uint c = lane * 4u; c < k; c += 128u) {
            float4 xv = mdb_ld4(x, x_base + c, x_bf16);
            float4 wv = mdb_ld4(table, w_base + c, w_bf16);
            acc += dot(xv, wv);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) mdb_st1(out, ulong(out_idx), out_bf16, acc);
}
