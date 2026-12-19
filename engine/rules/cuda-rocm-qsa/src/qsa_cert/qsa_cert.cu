// Exact Cauchy-Schwarz QSA block certificate kernels.
#include <tessera/1/core>
#if defined(TESSERA_CUDA)
#define CERT_THREADS 256
#define CERT_SCREEN_BLOCKS 2
using namespace tessera;
namespace {
    constexpr u32 CERT_SKIP = 0xFFFFFFFFu, CERT_MAX_TOPK = 512u, CERT_MAX_FINAL = 4096u;
    struct QsaCertBlock {
        u32 lo4[16];
        u16 hi2[16];
        u32 meta;
    };
    struct CertRowState {
        u32 hist[4096];
        u32 shat_prefix;
        u32 rem_eq;
        u32 eq_taken;
        u32 seed_cnt;
        u32 min_key;
        u32 min_id;
        u32 final_cnt;
        u32 overflow;
        u32 seed_keys[CERT_MAX_TOPK];
        u32 seed_ids[CERT_MAX_TOPK];
        u32 final_keys[CERT_MAX_FINAL];
        u32 final_ids[CERT_MAX_FINAL];
    };
    struct alignas(16) CertScanSmem {
        float q[4][128];
        u16 kb[64][128];
        u32 qbuf[512], qcnt;
    };
    struct alignas(16) CertPickSmem {
        u32 keys[CERT_MAX_FINAL];
        u32 ids[CERT_MAX_FINAL];
        u32 hist[256];
        u32 scan[8];
        u32 pref;
        u32 rem;
    };
    union alignas(16) CertResolveSmem {
        CertScanSmem sc;
        CertPickSmem pk;
        u32 red[16];
    };
    static_assert(sizeof(QsaCertBlock) == 100u && sizeof(CertRowState) == 53280u && sizeof(CertResolveSmem) == 33840u, "sizes");

    TESSERA_FN float cert_bf16_f32(u16 h) {
        return __int_as_float(u32(h) << 16u);
    }

    TESSERA_FN float cert_load_q(const void* p, u64 i, u32 b) {
        return b ? cert_bf16_f32(static_cast<const u16*>(p)[i]) : static_cast<const float*>(p)[i];
    }

    TESSERA_FN u16 cert_f16_rn(float v) {
        u16 h;
        asm("{.reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t;}" : "=h"(h) : "f"(v));
        return h;
    }

    TESSERA_FN u16 cert_f16_rp(float v) {
        if (v <= 0.0f) {
            return 0u;
        }
        if (!isfinite(v)) {
            return 0x7C00u;
        }
        u16 h;
        asm("{.reg .b16 t; cvt.rp.f16.f32 t, %1; mov.b16 %0, t;}" : "=h"(h) : "f"(v));
        return h;
    }

    TESSERA_FN float cert_f16_f32(u16 h) {
        float f;
        asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(f) : "h"(h));
        return f;
    }

    TESSERA_FN u32 cert_f32_ord(float v) {
        u32 b = __float_as_uint(v), m = b & 0x7FFFFFFFu;
        return ((m <= 0x7F800000u) && (b != 0xFF800000u)) ? ((m == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u))) : 0u;
    }

    TESSERA_FN bool cert_better(u32 k0, u32 i0, u32 k1, u32 i1) {
        return (k0 > k1) || ((k0 == k1) && (i0 < i1));
    }

    TESSERA_FN u64 cert_row_tier(const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& ih) {
        if (sh == 0u || sh == 32u) {
            ih = false;
            return u64(slot) * ctx + (sh ? (pos % ctx) : pos);
        }
        u32 e = pt[u64(slot) * ctx + (pos >> sh)];
        ih = (e >> 30) != 0u;
        return (u64(e & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
    }

    TESSERA_FN void cert_wht128(float v[4]) {
        float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
        v[0] = t0 + t2;
        v[2] = t0 - t2;
        v[1] = t1 + t3;
        v[3] = t1 - t3;
        u32 lane = threadIdx.x & 31u;
#pragma unroll
        for (u32 xm = 1u; xm <= 16u; xm <<= 1u) {
            bool hi = (lane & xm) != 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], xm);
                v[i] = hi ? (o - v[i]) : (v[i] + o);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= 0.08838834764831845f;
        }
    }

    TESSERA_FN void cert_bitonic_sort(u32* ks, u32* is, u32 cnt, u32 min_n, u32 tid) {
        u32 sort_n = 32u, need = max(cnt, min_n), warp = tid >> 5u, lane = tid & 31u;
        while (sort_n < need) sort_n <<= 1u;
        for (u32 i = cnt + tid; i < sort_n; i += 256u) {
            ks[i] = 0u;
            is[i] = CERT_SKIP;
        }
        prim::block_sync();
        for (u32 k = 2u; k <= sort_n; k <<= 1u) {
            for (u32 j = k >> 1u; j >= 32u; j >>= 1u) {
                for (u32 i = tid; i < sort_n; i += 256u) {
                    u32 ixj = i ^ j;
                    if (ixj > i && (((i & k) == 0u) ? !cert_better(ks[i], is[i], ks[ixj], is[ixj]) : cert_better(ks[i], is[i], ks[ixj], is[ixj]))) {
                        u32 tk = ks[i];
                        ks[i] = ks[ixj];
                        ks[ixj] = tk;
                        u32 ti = is[i];
                        is[i] = is[ixj];
                        is[ixj] = ti;
                    }
                }
                prim::block_sync();
            }
            for (u32 base = warp << 5u; base < sort_n; base += 256u) {
                u32 idx = base + lane, ck = ks[idx], ci = is[idx];
                for (u32 j = (k < 32u) ? (k >> 1u) : 16u; j > 0u; j >>= 1u) {
                    u32 pk = __shfl_xor_sync(0xFFFFFFFFu, ck, j), pi = __shfl_xor_sync(0xFFFFFFFFu, ci, j);
                    bool b = cert_better(ck, ci, pk, pi);
                    if ((((idx & k) == 0u) == ((lane & j) == 0u)) ? !b : b) {
                        ck = pk;
                        ci = pi;
                    }
                }
                ks[idx] = ck;
                is[idx] = ci;
            }
            prim::block_sync();
        }
    }

    TESSERA_FN u32 cert_ovf_gather(
        const float* sc,
        u32 cp,
        u32 thr,
        u32 lim,
        u32 cnt,
        int mode,
        u32 tid,
        u32 warp,
        u32 lane,
        CertPickSmem& pk
    ) {
        for (u32 g0 = 0u; g0 < cp && (mode == 0 || cnt < lim); g0 += 256u) {
            u32 g = g0 + tid, k = (g < cp) ? cert_f32_ord(sc[g]) : 0u, hit = (g < cp) && ((mode == 0) ? (k > thr) : (mode == 1) ? (k != 0u && k == thr) : (k == 0u));
            u32 bm = __ballot_sync(0xFFFFFFFFu, hit != 0u);
            if (__syncthreads_or(bm != 0u) == 0) {
                continue;
            }
            u32 w_off = __popc(bm & ((1u << lane) - 1u)), wb = 0u, tot = 0u;
            if (lane == 31u) {
                pk.scan[warp] = __popc(bm);
            }
            prim::block_sync();
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                if (w < warp) {
                    wb += pk.scan[w];
                }
                tot += pk.scan[w];
            }
            if (hit != 0u) {
                u32 d = cnt + wb + w_off;
                if (d < lim) {
                    pk.keys[d] = (mode == 2) ? 0u : k;
                    pk.ids[d] = g;
                }
            }
            cnt += tot;
            prim::block_sync();
        }
        return cnt;
    }

    TESSERA_FN void cert_ovf_pick(
        const float* sc,
        u32 cp,
        u32 topk,
        u32 tid,
        u32 warp,
        u32 lane,
        CertPickSmem& pk
    ) {
        if (tid == 0u) {
            pk.pref = 0u;
            pk.rem = topk;
        }
        prim::block_sync();
        for (int pass = 0; pass < 4; ++pass) {
            u32 shift = u32(24 - pass * 8), pmask = (pass == 0) ? 0u : ~((1u << (shift + 8u)) - 1u);
            pk.hist[tid] = 0u;
            prim::block_sync();
            u32 pref = pk.pref, rem = pk.rem;
            for (u32 g = tid; g < cp; g += 256u) {
                u32 k = cert_f32_ord(sc[g]);
                if (k != 0u && (k & pmask) == pref) {
                    atomicAdd(&pk.hist[(k >> shift) & 0xFFu], 1u);
                }
            }
            prim::block_sync();
            u32 c = pk.hist[tid], ws = c, above = 0u;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                u32 up = __shfl_down_sync(0xFFFFFFFFu, ws, off);
                if (lane + off < 32u) {
                    ws += up;
                }
            }
            if (lane == 0u) {
                pk.scan[warp] = ws;
            }
            prim::block_sync();
#pragma unroll
            for (u32 w = 7u; w > warp; --w) {
                above += pk.scan[w];
            }
            u32 hi = above + ws, lo = hi - c;
            if (tid == 0u && hi < rem) {
                pk.pref = 0u;
                pk.rem = 0u;
            }
            if (rem > 0u && lo < rem && rem <= hi) {
                pk.pref = pref | (tid << shift);
                pk.rem = rem - lo;
            }
            prim::block_sync();
            if (pk.rem == 0u) {
                break;
            }
        }
        u32 thr = pk.pref, cnt = cert_ovf_gather(sc, cp, thr, topk, 0u, 0, tid, warp, lane, pk);
        if (cnt < topk && thr != 0u) {
            cnt = cert_ovf_gather(sc, cp, thr, topk, cnt, 1, tid, warp, lane, pk);
        }
        if (cnt < topk) {
            cnt = cert_ovf_gather(sc, cp, 0u, topk, cnt, 2, tid, warp, lane, pk);
        }
        cert_bitonic_sort(pk.keys, pk.ids, min(cnt, topk), topk, tid);
    }

    TESSERA_FN void cert_flush_queue(CertScanSmem& sc, CertRowState& st, float* my_shat, const void* bk_ptr, const void* bk_host,
    const u32* pt, u32 sl, u32 ctx, u32 sh, u32 topk, u32 min_k, u32 min_i, bool verify, u32 tid) {
        u32 cnt = min(sc.qcnt, 512u), grp = tid >> 4u, l16 = tid & 15u, bi = tid >> 2u, h = tid & 3u, base_l = tid & 28u;
        if (cnt == 0u) {
            return;
        }
        for (u32 off = 0u; off < cnt; off += 64u) {
            u32 nb = min(64u, cnt - off);
            for (u32 qi = grp; qi < nb; qi += 16u) {
                bool ih = false;
                u64 r0 = cert_row_tier(pt, sl, sc.qbuf[off + qi] << 2u, ctx, sh, ih);
                *reinterpret_cast<uint4*>(sc.kb[qi] + (l16 << 3u)) = *reinterpret_cast<const uint4*>(static_cast<const u16*>(ih ? bk_host : bk_ptr) + r0 * 32ull + (l16 << 3u));
            }
            prim::block_sync();
            float acc = 0.0f;
            if (bi < nb) {
                const float* qh = sc.q[h];
                const u16* kb = sc.kb[bi];
#pragma unroll 4
                for (u32 d = 0u; d < 128u; ++d) {
                    acc = fmaf(qh[d], cert_bf16_f32(kb[d]), acc);
                }
            }
            float a0 = __shfl_sync(0xFFFFFFFFu, acc, base_l), a1 = __shfl_sync(0xFFFFFFFFu, acc, base_l + 1u), a2 = __shfl_sync(0xFFFFFFFFu, acc, base_l + 2u), a3 = __shfl_sync(0xFFFFFFFFu, acc, base_l + 3u);
            if (bi < nb && h == 0u) {
                float ex = 0.0f;
                if (a0 > 0.0f) {
                    ex += a0;
                }
                if (a1 > 0.0f) {
                    ex += a1;
                }
                if (a2 > 0.0f) {
                    ex += a2;
                }
                if (a3 > 0.0f) {
                    ex += a3;
                }
                u32 b = sc.qbuf[off + bi], k = cert_f32_ord(ex);
                if (!verify) {
                    u32 d = atomicAdd(&st.seed_cnt, 1u);
                    if (d < topk) {
                        st.seed_keys[d] = k;
                        st.seed_ids[d] = b;
                    }
                }
                else {
                    my_shat[b] = ex;
                    if (cert_better(k, b, min_k, min_i) || (k == min_k && b == min_i)) {
                        u32 d = atomicAdd(&st.final_cnt, 1u);
                        if (d < CERT_MAX_FINAL) {
                            st.final_keys[d] = k;
                            st.final_ids[d] = b;
                        } else atomicOr(&st.overflow, 1u);
                    }
                }
            }
            prim::block_sync();
        }
        if (tid == 0u) {
            sc.qcnt = 0u;
        }
        prim::block_sync();
    }
}
// namespace
// Incremental packer from BF16 block_cache into 100B screen blocks.
extern "C" __global__ __launch_bounds__(CERT_THREADS) void tessera_qsa_cert_pack(const void* bk_ptr, const void* bk_host, void* scr_ptr, void* scr_host,
const u32* slots, const u32* positions, const u32* page_table, void* scratch, u32 seqs, u32 max_blocks, u32 live_rows, u32 ctx_param, u32 page_shift, u32 zero_hist, u32 state_off_u32) {
    u32 g = blockIdx.x, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (g >= live_rows) {
        return;
    }
    if (zero_hist != 0u) {
        auto* st = reinterpret_cast<CertRowState*>(static_cast<u32*>(scratch) + state_off_u32);
#pragma unroll
        for (u32 i = 0u; i < 16u; ++i) {
            st[g].hist[tid + i * 256u] = 0u;
        }
    }
    if (warp != 0u) {
        return;
    }
    u32 pos = positions[g], s = slots[g], b = pos >> 2u;
    if (pos == 0xFFFFFFFFu || s >= seqs || b >= max_blocks) {
        return;
    }
    for (u32 j = g + 1u; j < live_rows; ++j) {
        u32 pj = positions[j];
        if (pj != 0xFFFFFFFFu && slots[j] == s && (pj >> 2u) == b) {
            return;
        }
    }
    bool ih = false;
    u64 r0 = cert_row_tier(page_table, s, b << 2u, ctx_param, page_shift, ih);
    const u16* src = static_cast<const u16*>(ih ? bk_host : bk_ptr) + r0 * 32ull;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = cert_bf16_f32(src[lane * 4u + i]);
    }
    cert_wht128(v);
    float ma = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), ksq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, off));
        ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, off);
    }
    u16 h_sc = cert_f16_rn(ma / 31.0f);
    float sc = cert_f16_f32(h_sc), inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f, rsq = 0.0f;
    u32 u6[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qi = max(-31, min(31, (sc > 0.0f) ? __float2int_rn(v[i] * inv_sc) : 0));
        float r = v[i] - float(qi) * sc;
        rsq = fmaf(r, r, rsq);
        u6[i] = u32(qi + 31);
    }
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        rsq += __shfl_xor_sync(0xFFFFFFFFu, rsq, off);
    }
    u16 h_err = cert_f16_rp(sqrtf(rsq) * 1.00001f + 2e-4f * sqrtf(ksq));
    u32 lo16 = (u6[0] & 0xFu) | ((u6[1] & 0xFu) << 4u) | ((u6[2] & 0xFu) << 8u) | ((u6[3] & 0xFu) << 12u), hi8 = ((u6[0] >> 4u) & 3u) | (((u6[1] >> 4u) & 3u) << 2u) | (((u6[2] >> 4u) & 3u) << 4u) | (((u6[3] >> 4u) & 3u) << 6u);
    u32 plo = __shfl_down_sync(0xFFFFFFFFu, lo16, 1u), phi = __shfl_down_sync(0xFFFFFFFFu, hi8, 1u);
    void* dst_base = ih ? scr_host : scr_ptr;
    if (dst_base == nullptr) {
        return;
    }
    auto* dst = reinterpret_cast<QsaCertBlock*>(static_cast<u8*>(dst_base) + r0 * 25ull);
    if ((lane & 1u) == 0u) {
        dst->lo4[lane >> 1u] = lo16 | (plo << 16u);
        dst->hi2[lane >> 1u] = u16(hi8 | (phi << 8u));
    }
    if (lane == 0u) {
        dst->meta = (!isfinite(ma) || !isfinite(sc) || (ma > 0.0f && sc == 0.0f) || !isfinite(rsq) || !isfinite(ksq)) ? 0x7C000000u : (ma == 0.0f) ? 0x00008000u : (u32(h_sc) | (u32(h_err) << 16u));
    }
}
// Pass 1: register-cached 100B/block screen scan and histogram.
extern "C" __global__ __launch_bounds__(CERT_THREADS, CERT_SCREEN_BLOCKS) void tessera_qsa_cert_screen(const void* q_ptr, const void* scr_ptr, const void* scr_host, const u32* slots,
const u32* positions, const u32* page_table, void* scratch, u32 seqs, u32 max_blocks, u32 stride, u32 live_rows, u32 block_topk, u32 q_bf16, u32 ctx_param, u32 page_shift, u32 state_off_u32) {
    u32 row = blockIdx.y;
    if (row >= live_rows) {
        return;
    }
    u32 sl = slots[row], pos = positions[row], cp = (pos == 0xFFFFFFFFu) ? max_blocks : min((pos + 1u) >> 2u, max_blocks);
    if (sl >= seqs || cp <= block_topk) {
        return;
    }
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_q[4][128], sm_qsum[4], sm_qn[4];
    __shared__ u32 sm_hist[4096];
#pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {
        sm_hist[tid + i * 256u] = 0u;
    }
    if (warp < 4u) {
        u64 q_off = (u64(row) * 4ull + u64(warp)) * 128ull;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = cert_load_q(q_ptr, q_off + lane * 4u + i, q_bf16);
        }
        cert_wht128(v);
        float s = v[0] + v[1] + v[2] + v[3], sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_q[warp][lane * 4u + i] = v[i];
        }
        if (lane == 0u) {
            sm_qsum[warp] = s * 31.0f;
            sm_qn[warp] = sqrtf(sq) * 1.00001f;
        }
    }
    prim::block_sync();
    u32 g = lane & 15u, blk_in_cta = tid >> 4u, d_base = g << 3u;
    float q0[8], q1[8], q2[8], q3[8];
#pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        q0[i] = sm_q[0][d_base + i];
        q1[i] = sm_q[1][d_base + i];
        q2[i] = sm_q[2][d_base + i];
        q3[i] = sm_q[3][d_base + i];
    }
    float *my_shat = static_cast<float*>(scratch) + u64(row) * u64(stride), *my_u = static_cast<float*>(scratch) + u64(state_off_u32 >> 1u) + u64(row) * u64(stride);
    for (u32 b0 = blockIdx.x * 16u; b0 < cp; b0 += gridDim.x * 16u) {
        u32 b = b0 + blk_in_cta, meta = 0u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (b < cp) {
            bool ih = false;
            u64 r0 = cert_row_tier(page_table, sl, b << 2u, ctx_param, page_shift, ih);
            const void* src_base = ih ? scr_host : scr_ptr;
            if (src_base != nullptr) {
                const auto* bp = reinterpret_cast<const QsaCertBlock*>(static_cast<const u8*>(src_base) + r0 * 25ull);
                u32 lo = bp->lo4[g], hi = bp->hi2[g];
                if (g == 0u) {
                    meta = bp->meta;
                }
#pragma unroll
                for (u32 i = 0u; i < 8u; ++i) {
                    float vf = __uint2float_rn(((lo >> (i << 2u)) & 0xFu) | (((hi >> (i << 1u)) & 0x3u) << 4u));
                    a0 = fmaf(q0[i], vf, a0);
                    a1 = fmaf(q1[i], vf, a1);
                    a2 = fmaf(q2[i], vf, a2);
                    a3 = fmaf(q3[i], vf, a3);
                }
            }
        }
#pragma unroll
        for (u32 off = 8u; off > 0u; off >>= 1u) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
            a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
        }
        if (b < cp && g == 0u) {
            u16 h_err = u16(meta >> 16u);
            float sh = 0.0f, u = __int_as_float(0x7F800000u);
            if (meta == 0x00008000u) {
                u = 0.0f;
            }
            else if (meta != 0u && h_err != 0x7C00u) {
                float sc = cert_f16_f32(u16(meta & 0xFFFFu)), err = cert_f16_f32(h_err), d0 = sc * (a0 - sm_qsum[0]), d1 = sc * (a1 - sm_qsum[1]), d2 = sc * (a2 - sm_qsum[2]), d3 = sc * (a3 - sm_qsum[3]);
                sh = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                float u0 = d0 + sm_qn[0] * err + 1e-5f, u1 = d1 + sm_qn[1] * err + 1e-5f, u2 = d2 + sm_qn[2] * err + 1e-5f, u3 = d3 + sm_qn[3] * err + 1e-5f, uu = (fmaxf(u0, 0.0f) + fmaxf(u1, 0.0f) + fmaxf(u2, 0.0f) + fmaxf(u3, 0.0f)) * 1.000001f;
                if (isfinite(u0) && isfinite(u1) && isfinite(u2) && isfinite(u3) && isfinite(uu)) {
                    u = uu;
                }
                else sh = 0.0f;
            }
            my_shat[b] = sh;
            my_u[b] = u;
            u32 ord = cert_f32_ord(sh);
            if (ord != 0u) {
                atomicAdd(&sm_hist[ord >> 20u], 1u);
            }
        }
    }
    prim::block_sync();
    u32* g_hist = reinterpret_cast<CertRowState*>(static_cast<u32*>(scratch) + state_off_u32)[row].hist;
#pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {
        u32 idx = tid + i * 256u, c = sm_hist[idx];
        if (c != 0u) {
            atomicAdd(&g_hist[idx], c);
        }
    }
}
// Passes 2-3: seed cutoff, exact verification, and top-k output.
extern "C" __global__ __launch_bounds__(CERT_THREADS) void tessera_qsa_cert_resolve(const void* q_ptr, const void* bk_ptr, const void* bk_host, const u32* slots, const u32* positions, const u32* page_table, void* scratch, u32* out, u32 mode, u32 seqs, u32 max_blocks, u32 stride, u32 live_rows, u32 picks, u32 block_topk, u32 q_bf16, u32 ctx_param, u32 page_shift, u32 state_off_u32) {
    u32 row = (mode == 1u || mode == 3u) ? blockIdx.y : blockIdx.x, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (row >= live_rows) {
        return;
    }
    u32 sl = slots[row], pos = positions[row], cp = (pos == 0xFFFFFFFFu) ? max_blocks : min((pos + 1u) >> 2u, max_blocks);
    if (sl >= seqs || cp <= block_topk) {
        if (mode == 4u) {
            u32 valid = (sl >= seqs) ? 0u : ((pos == 0xFFFFFFFFu) ? (cp << 2u) : min(pos + 1u, picks)), *o = out + u64(row) * u64(picks);
            for (u32 p = tid; p < picks; p += 256u) {
                o[p] = (p < valid) ? p : CERT_SKIP;
            }
        }
        return;
    }
    __shared__ CertResolveSmem sm;
    CertRowState& st = reinterpret_cast<CertRowState*>(static_cast<u32*>(scratch) + state_off_u32)[row];
    float* my_shat = static_cast<float*>(scratch) + u64(row) * u64(stride);
    if (mode == 0u) {
        u32 sum = 0u, b0 = tid << 4u, above = 0u;
#pragma unroll
        for (u32 i = 0u; i < 16u; ++i) {
            sum += st.hist[b0 + i];
        }
        u32 ws = sum;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 up = __shfl_down_sync(0xFFFFFFFFu, ws, off);
            if (lane + off < 32u) {
                ws += up;
            }
        }
        if (lane == 0u) {
            sm.red[warp] = ws;
        }
        prim::block_sync();
#pragma unroll
        for (u32 w = 7u; w > warp; --w) {
            above += sm.red[w];
        }
        u32 hi = above + ws, lo = hi - sum;
        if (tid == 0u) {
            st.eq_taken = 0u;
            st.seed_cnt = 0u;
            st.final_cnt = 0u;
            st.overflow = 0u;
            st.min_key = 0u;
            st.min_id = 0u;
            if (hi < block_topk) {
                st.shat_prefix = 0u;
                st.rem_eq = block_topk;
            }
        }
        if (lo < block_topk && block_topk <= hi) {
            u32 rem = block_topk - lo;
            for (int sub = 15; sub >= 0; --sub) {
                u32 b = b0 + u32(sub), c = st.hist[b];
                if (rem <= c) {
                    st.shat_prefix = b;
                    st.rem_eq = rem;
                    break;
                }
                rem -= c;
            }
        }
        return;
    }
    if (mode == 2u) {
        u32 n = min(st.seed_cnt, block_topk), bk_k = 0xFFFFFFFFu, bk_i = 0u;
        if (n < block_topk) {
            bk_k = 0u;
            bk_i = 0xFFFFFFFFu;
        } else {
            for (u32 i = tid; i < n; i += 256u) {
                u32 k = st.seed_keys[i], id = st.seed_ids[i];
                if (cert_better(bk_k, bk_i, k, id)) {
                    bk_k = k;
                    bk_i = id;
                }
            }
#pragma unroll
            for (u32 off = 16u; off > 0u; off >>= 1u) {
                u32 ok = __shfl_xor_sync(0xFFFFFFFFu, bk_k, off), oi = __shfl_xor_sync(0xFFFFFFFFu, bk_i, off);
                if (cert_better(bk_k, bk_i, ok, oi)) {
                    bk_k = ok;
                    bk_i = oi;
                }
            }
            if (lane == 0u) {
                sm.red[warp] = bk_k;
                sm.red[8u + warp] = bk_i;
            }
            prim::block_sync();
            if (tid == 0u) for (u32 w = 1u; w < 8u; ++w) if (cert_better(bk_k, bk_i, sm.red[w], sm.red[8u + w])) {
                bk_k = sm.red[w];
                bk_i = sm.red[8u + w];
            }
        }
        if (tid == 0u) {
            st.min_key = bk_k;
            st.min_id = bk_i;
        }
        return;
    }
    if (mode == 1u || mode == 3u) {
        bool verify = (mode == 3u);
        for (u32 i = tid; i < 512u; i += 256u) {
            sm.sc.q[i >> 7u][i & 127u] = cert_load_q(q_ptr, u64(row) * 512ull + i, q_bf16);
        }
        if (tid == 0u) {
            sm.sc.qcnt = 0u;
        }
        prim::block_sync();
        u32 b_thr = st.shat_prefix, rem_eq = st.rem_eq, min_k = st.min_key, min_i = st.min_id, flush_at = verify ? 256u : 64u;
        const float* my_u = static_cast<const float*>(scratch) + u64(state_off_u32 >> 1u) + u64(row) * u64(stride);
        for (u32 base = blockIdx.x * 256u; base < cp; base += gridDim.x * 256u) {
            u32 b = base + tid;
            bool take = false;
            if (b < cp) {
                if (!verify) {
                    u32 bin = cert_f32_ord(my_shat[b]) >> 20u;
                    take = (bin > b_thr) || (bin == b_thr && atomicAdd(&st.eq_taken, 1u) < rem_eq);
                } else {
                    u32 uk = cert_f32_ord(my_u[b]);
                    take = cert_better(uk, b, min_k, min_i) || (uk == min_k && b == min_i);
                }
            }
            if (take) {
                u32 qp = atomicAdd(&sm.sc.qcnt, 1u);
                if (qp < 512u) {
                    sm.sc.qbuf[qp] = b;
                }
            }
            prim::block_sync();
            bool do_flush = (sm.sc.qcnt >= flush_at);
            prim::block_sync();
            if (do_flush) {
                cert_flush_queue(sm.sc, st, my_shat, bk_ptr, bk_host, page_table, sl, ctx_param, page_shift, block_topk, min_k, min_i, verify, tid);
            }
        }
        cert_flush_queue(sm.sc, st, my_shat, bk_ptr, bk_host, page_table, sl, ctx_param, page_shift, block_topk, min_k, min_i, verify, tid);
        return;
    }
    if (st.overflow != 0u) {
        cert_ovf_pick(my_shat, cp, block_topk, tid, warp, lane, sm.pk);
    }
    else {
        u32 n = min(st.final_cnt, CERT_MAX_FINAL);
        for (u32 i = tid; i < n; i += 256u) {
            sm.pk.keys[i] = st.final_keys[i];
            sm.pk.ids[i] = st.final_ids[i];
        }
        prim::block_sync();
        cert_bitonic_sort(sm.pk.keys, sm.pk.ids, n, block_topk, tid);
    }
    u32 rem = (pos == 0xFFFFFFFFu) ? 0u : ((pos + 1u) & 3u), take = block_topk << 2u, rem_start = cp << 2u, *o = out + u64(row) * u64(picks);
    for (u32 p = tid; p < picks; p += 256u) {
        if (p < take) {
            u32 b = sm.pk.ids[p >> 2u];
            o[p] = (b == CERT_SKIP) ? CERT_SKIP : ((b << 2u) + (p & 3u));
        } else o[p] = (p < take + rem) ? (rem_start + (p - take)) : CERT_SKIP;
    }
}
#endif
