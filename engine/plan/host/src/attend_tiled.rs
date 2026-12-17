//! GEMM-tiled FlashAttention kernel for CPU using SIMD matrix panels.

use crate::attend::{Query, Rows, attend_f32};
use crate::exec::ArgVal;
use crate::simd::{Level, WIDE, pack_panel_cols, panel_packed_cols};
use std::cell::RefCell;

const LOG2E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_C2: f32 = 0.5;
const EXP_C3: f32 = 1.0 / 6.0;
const EXP_C4: f32 = 1.0 / 24.0;
const EXP_C5: f32 = 1.0 / 120.0;
const EXP_C6: f32 = 1.0 / 720.0;

/// Fast `exp(x)` for non-positive inputs in `f32`.
#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    let z = x.max(-88.0);
    let n = (z * LOG2E).round();
    let r = (z - n * LN2_HI) - n * LN2_LO;
    let p = ((((EXP_C6 * r + EXP_C5) * r + EXP_C4) * r + EXP_C3) * r + EXP_C2) * r + 1.0;
    let p = p * r + 1.0;
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    p * scale
}

#[cfg(target_arch = "aarch64")]
mod lanes {
    use crate::simd::exp_neon;
    use std::arch::aarch64::*;

    pub(super) const W: usize = 4;

    /// Scales `row` by `scale`, then returns its maximum.
    pub(super) unsafe fn scale_max(row: &mut [f32], scale: f32) -> f32 {
        // SAFETY: aarch64 has NEON and each chunk holds `W` floats.
        unsafe {
            let sv = vdupq_n_f32(scale);
            let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
            for c in row.as_chunks_mut::<W>().0 {
                let v = vmulq_f32(vld1q_f32(c.as_ptr()), sv);
                vst1q_f32(c.as_mut_ptr(), v);
                mv = vmaxq_f32(mv, v);
            }
            vmaxvq_f32(mv)
        }
    }

    /// Replaces `row` by `exp(row - max)`, then returns the sum.
    pub(super) unsafe fn exp_sum(row: &mut [f32], max: f32) -> f32 {
        // SAFETY: aarch64 has NEON and each chunk holds `W` floats.
        unsafe {
            let (top, lo) = (vdupq_n_f32(max), vdupq_n_f32(-88.0));
            let mut sv = vdupq_n_f32(0.0);
            for c in row.as_chunks_mut::<W>().0 {
                let z = vmaxq_f32(vsubq_f32(vld1q_f32(c.as_ptr()), top), lo);
                let e = exp_neon(z);
                vst1q_f32(c.as_mut_ptr(), e);
                sv = vaddq_f32(sv, e);
            }
            vaddvq_f32(sv)
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod lanes {
    use crate::simd::{exp_avx2, exp_avx512};
    use std::arch::x86_64::*;

    pub(super) const W: usize = 8;
    pub(super) const W512: usize = 16;

    /// Scales `row` by `scale`, then returns its maximum.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_max(row: &mut [f32], scale: f32) -> f32 {
        let mut lanes = [f32::NEG_INFINITY; W];
        // SAFETY: AVX2 enabled and each chunk holds `W` floats.
        unsafe {
            let sv = _mm256_set1_ps(scale);
            let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
            for c in row.as_chunks_mut::<W>().0 {
                let v = _mm256_mul_ps(_mm256_loadu_ps(c.as_ptr()), sv);
                _mm256_storeu_ps(c.as_mut_ptr(), v);
                mv = _mm256_max_ps(mv, v);
            }
            _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
        }
        lanes.into_iter().fold(f32::NEG_INFINITY, f32::max)
    }

    /// Replaces `row` by `exp(row - max)`, then returns the sum.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_sum(row: &mut [f32], max: f32) -> f32 {
        let mut lanes = [0.0f32; W];
        // SAFETY: AVX2 enabled and each chunk holds `W` floats.
        unsafe {
            let (top, lo) = (_mm256_set1_ps(max), _mm256_set1_ps(-88.0));
            let mut sv = _mm256_setzero_ps();
            for c in row.as_chunks_mut::<W>().0 {
                let z = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), top), lo);
                let e = exp_avx2(z);
                _mm256_storeu_ps(c.as_mut_ptr(), e);
                sv = _mm256_add_ps(sv, e);
            }
            _mm256_storeu_ps(lanes.as_mut_ptr(), sv);
        }
        lanes.iter().sum()
    }

    /// Scales `row` by `scale` in AVX-512, returning max.
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn scale_max_512(row: &mut [f32], scale: f32) -> f32 {
        // SAFETY: AVX-512F enabled and each chunk holds `W512` floats.
        unsafe {
            let sv = _mm512_set1_ps(scale);
            let (mut m0, mut m1) = (
                _mm512_set1_ps(f32::NEG_INFINITY),
                _mm512_set1_ps(f32::NEG_INFINITY),
            );
            let (pairs, rem) = row.as_chunks_mut::<W512>().0.as_chunks_mut::<2>();
            for [p0, p1] in pairs {
                let v0 = _mm512_mul_ps(_mm512_loadu_ps(p0.as_ptr()), sv);
                let v1 = _mm512_mul_ps(_mm512_loadu_ps(p1.as_ptr()), sv);
                _mm512_storeu_ps(p0.as_mut_ptr(), v0);
                _mm512_storeu_ps(p1.as_mut_ptr(), v1);
                m0 = _mm512_max_ps(m0, v0);
                m1 = _mm512_max_ps(m1, v1);
            }
            for c in rem {
                let v = _mm512_mul_ps(_mm512_loadu_ps(c.as_ptr()), sv);
                _mm512_storeu_ps(c.as_mut_ptr(), v);
                m0 = _mm512_max_ps(m0, v);
            }
            _mm512_reduce_max_ps(_mm512_max_ps(m0, m1))
        }
    }

    /// Replaces `row` by `exp(row - max)` in AVX-512, returning sum.
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn exp_sum_512(row: &mut [f32], max: f32) -> f32 {
        // SAFETY: AVX-512F+FMA enabled and each chunk holds `W512` floats.
        unsafe {
            let (top, lo) = (_mm512_set1_ps(max), _mm512_set1_ps(-88.0));
            let mut sv = _mm512_setzero_ps();
            for c in row.as_chunks_mut::<W512>().0 {
                let z = _mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(c.as_ptr()), top), lo);
                let e = exp_avx512(z);
                _mm512_storeu_ps(c.as_mut_ptr(), e);
                sv = _mm512_add_ps(sv, e);
            }
            _mm512_reduce_add_ps(sv)
        }
    }
}

/// Row floats the vector lanes cover at `level`.
fn lanes_len(level: Level, n: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if level == Level::Avx512 {
        return n - n % lanes::W512;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if level != Level::Base {
        return n - n % lanes::W;
    }
    let _ = (level, n);
    0
}

/// Scales `row` by `scale`, then returns its maximum.
fn scale_max(level: Level, row: &mut [f32], scale: f32) -> f32 {
    let whole = lanes_len(level, row.len());
    let (head, tail) = row.split_at_mut(whole);
    let mut top = f32::NEG_INFINITY;
    #[cfg(target_arch = "x86_64")]
    if whole > 0 {
        // SAFETY: nonzero `lanes_len` implies `level` features.
        top = unsafe {
            if level == Level::Avx512 {
                lanes::scale_max_512(head, scale)
            } else {
                lanes::scale_max(head, scale)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if whole > 0 {
        // SAFETY: nonzero `lanes_len` implies NEON.
        top = unsafe { lanes::scale_max(head, scale) };
    }
    let _ = head;
    for s in tail {
        *s *= scale;
        top = top.max(*s);
    }
    top
}

/// Replaces `row` by `exp(row - max)`, then returns the sum.
fn exp_sum(level: Level, row: &mut [f32], max: f32) -> f32 {
    let whole = lanes_len(level, row.len());
    let (head, tail) = row.split_at_mut(whole);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "x86_64")]
    if whole > 0 {
        // SAFETY: nonzero `lanes_len` implies `level` features.
        sum = unsafe {
            if level == Level::Avx512 {
                lanes::exp_sum_512(head, max)
            } else {
                lanes::exp_sum(head, max)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if whole > 0 {
        // SAFETY: nonzero `lanes_len` implies NEON.
        sum = unsafe { lanes::exp_sum(head, max) };
    }
    let _ = head;
    for s in tail {
        *s = fast_exp_neg(*s - max);
        sum += *s;
    }
    sum
}

/// Launch configuration for a range of Q-tiles in `cpu_attend_tiled`.
#[derive(Clone, Copy, Debug)]
pub struct AttendTiledArgs {
    pub q_skip: usize,
    pub k_skip: usize,
    pub v_skip: usize,
    pub ids_skip: usize,
    pub seqs: usize,
    pub queries: usize,
    pub keys: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub before: usize,
    pub after: usize,
    pub scale: f32,
    pub q_tile: usize,
    pub k_tile: usize,
    pub picks: usize,
    pub t0: usize,
    pub take: usize,
}

#[derive(Default)]
struct TiledScratch {
    k_packed: Vec<f32>,
    v_packed: Vec<f32>,
    k_ready: Vec<bool>,
    v_ready: Vec<bool>,
    scores_sub: Vec<[f32; WIDE]>,
    scores_blk: Vec<f32>,
    out_acc: Vec<[f32; WIDE]>,
    q_fallback: Vec<f32>,
    k_fallback: Vec<f32>,
    v_fallback: Vec<f32>,
    out_row: Vec<f32>,
    q_win: Vec<(usize, usize)>,
    row_max: Vec<f32>,
    row_sum: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<TiledScratch> = RefCell::new(TiledScratch::default());
}

fn view_f32<'a>(buf: &'a [u8], skip: usize, elems: usize, fallback: &'a mut Vec<f32>) -> &'a [f32] {
    let start = skip * 4;
    let bytes = &buf[start..start + elems * 4];
    // SAFETY: f32 has no invalid bit patterns.
    let (hd, body, _) = unsafe { bytes.align_to::<f32>() };
    if hd.is_empty() && body.len() == elems {
        return body;
    }
    fallback.resize(elems, 0.0);
    for (dst, ch) in fallback.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*ch);
    }
    fallback.as_slice()
}

fn matmul_base(x: &[&[f32]], w: &[&[f32]], acc: &mut [[f32; WIDE]], cols: usize) {
    let k = x[0].len();
    for (r, xr) in x.iter().enumerate() {
        for (c, wc) in w.iter().take(cols).enumerate() {
            let mut s = 0.0f32;
            for i in 0..k {
                s = xr[i].mul_add(wc[i], s);
            }
            acc[r][c] += s;
        }
    }
}

fn pv_base(probs: &[&[f32]], v_packed: &[f32], acc: &mut [[f32; WIDE]], d_cols: usize) {
    let k_take = probs[0].len();
    for (r, pr) in probs.iter().enumerate() {
        for (c, &p) in pr.iter().enumerate().take(k_take) {
            if p == 0.0 {
                continue;
            }
            let row = &v_packed[c * WIDE..c * WIDE + d_cols];
            for (o, &vv) in acc[r].iter_mut().zip(row) {
                *o = p.mul_add(vv, *o);
            }
        }
    }
}

fn listed_range(
    ids: &[u8],
    ids_u32: Option<&[u32]>,
    list_at: usize,
    picks: usize,
    from: usize,
    to: usize,
) -> Option<(usize, usize)> {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let mut count = 0usize;
    if let Some(u) = ids_u32 {
        for &raw in &u[list_at..list_at + picks] {
            let j = raw as usize;
            if (from..to).contains(&j) {
                if count == 0 {
                    lo = j;
                    hi = j + 1;
                } else if j == hi {
                    hi += 1;
                } else {
                    return None;
                }
                count += 1;
            }
        }
    } else {
        for i in 0..picks {
            let at = (list_at + i) * 4;
            let j = u32::from_le_bytes([ids[at], ids[at + 1], ids[at + 2], ids[at + 3]]) as usize;
            if (from..to).contains(&j) {
                if count == 0 {
                    lo = j;
                    hi = j + 1;
                } else if j == hi {
                    hi += 1;
                } else {
                    return None;
                }
                count += 1;
            }
        }
    }
    Some(if count == 0 { (0, 0) } else { (lo, hi) })
}

/// # Safety
/// Caller bounds-checks `out_ptr` and assigns disjoint tiles.
pub unsafe fn attend_tiled_raw(
    out_ptr: *mut u8,
    out_bytes: usize,
    q_buf: &[u8],
    k_buf: &[u8],
    v_buf: &[u8],
    ids_buf: &[u8],
    a: &AttendTiledArgs,
) {
    if a.take == 0 || a.seqs == 0 || a.queries == 0 || a.heads == 0 || a.width == 0 {
        return;
    }
    let gqa = a.heads / a.kv_heads;
    let q_per_kv = a.queries * gqa;
    let q_tile = a.q_tile.max(1);
    let k_tile = a.k_tile.max(WIDE).next_multiple_of(WIDE);
    let q_blks = q_per_kv.div_ceil(q_tile);
    let total_tiles = a.seqs * a.kv_heads * q_blks;
    let d_strips = a.width.div_ceil(WIDE);
    let level = Level::best();
    let cache_kv = a.take >= 4 && q_blks > 1 && level != Level::Base;
    let q_elems = a.seqs * a.queries * a.heads * a.width;
    let kv_elems = a.seqs * a.keys * a.kv_heads * a.width;
    assert!(q_elems * 4 <= out_bytes);

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let q_all = view_f32(q_buf, a.q_skip, q_elems, &mut sc.q_fallback);
        let k_all = view_f32(k_buf, a.k_skip, kv_elems, &mut sc.k_fallback);
        let v_all = view_f32(v_buf, a.v_skip, kv_elems, &mut sc.v_fallback);

        let n_kb = a.keys.div_ceil(WIDE);
        if cache_kv {
            sc.k_packed.resize(n_kb * a.width * WIDE, 0.0);
            sc.v_packed.resize(d_strips * a.keys * WIDE, 0.0);
            sc.k_ready.resize(n_kb, false);
            sc.v_ready.resize(n_kb, false);
        } else {
            sc.k_packed.resize(a.width * WIDE, 0.0);
            sc.v_packed.resize(k_tile * WIDE, 0.0);
        }
        sc.out_row.resize(a.width, 0.0);

        let ids_u32 = if a.picks > 0 {
            // SAFETY: u32 has no invalid bit patterns.
            let (hd, body, tl) = unsafe { ids_buf.align_to::<u32>() };
            (hd.is_empty() && tl.is_empty()).then_some(body)
        } else {
            None
        };

        let mut q_stack: [&[f32]; 64] = [&[]; 64];
        let mut q_vec: Vec<&[f32]> = Vec::new();
        let mut cached_sk = usize::MAX;

        let end_tile = (a.t0 + a.take).min(total_tiles);
        for tile in a.t0..end_tile {
            let sk = tile / q_blks;
            let qb = tile % q_blks;
            let seq = sk / a.kv_heads;
            let kh = sk % a.kv_heads;
            let q0 = qb * q_tile;
            let bq = (q_per_kv - q0).min(q_tile);

            if bq > 64 {
                q_vec.clear();
                q_vec.reserve(bq);
            }
            sc.q_win.clear();
            let mut min_from = a.keys;
            let mut max_to = 0usize;
            let mut contiguous = true;
            let mut prev_t = usize::MAX;
            let mut prev_win = (0usize, 0usize);
            for r in 0..bq {
                let qi = q0 + r;
                let t = qi / gqa;
                let h = kh * gqa + (qi % gqa);
                let q_off = ((seq * a.queries + t) * a.heads + h) * a.width;
                let qr = &q_all[q_off..q_off + a.width];
                if bq <= 64 {
                    if let Some(slot) = q_stack.get_mut(r) {
                        *slot = qr;
                    }
                } else {
                    q_vec.push(qr);
                }
                let win = if t == prev_t {
                    prev_win
                } else {
                    let pos = a.keys - a.queries + t;
                    let from = pos.saturating_sub(a.before);
                    let to = (pos + 1 + a.after).min(a.keys);
                    let w = if a.picks == 0 {
                        (from, to)
                    } else {
                        let list_at = a.ids_skip + (seq * a.queries + t) * a.picks;
                        match listed_range(ids_buf, ids_u32, list_at, a.picks, from, to) {
                            Some(w) => w,
                            None => {
                                contiguous = false;
                                break;
                            }
                        }
                    };
                    prev_t = t;
                    prev_win = w;
                    w
                };
                sc.q_win.push(win);
                if win.0 < win.1 {
                    min_from = min_from.min(win.0);
                    max_to = max_to.max(win.1);
                }
            }
            let q_rows: &[&[f32]] = if bq <= 64 { &q_stack[..bq] } else { &q_vec };

            if !contiguous {
                let kv_first = (seq * a.keys * a.kv_heads + kh) * a.width;
                for r in 0..bq {
                    let qi = q0 + r;
                    let t = qi / gqa;
                    let h = kh * gqa + (qi % gqa);
                    let pos = a.keys - a.queries + t;
                    let from = pos.saturating_sub(a.before);
                    let to = (pos + 1 + a.after).min(a.keys);
                    let qo = ((seq * a.queries + t) * a.heads + h) * a.width;
                    // SAFETY: disjoint output row within bounds-checked `out_ptr`.
                    let out_row =
                        unsafe { std::slice::from_raw_parts_mut(out_ptr.add(qo * 4), a.width * 4) };
                    let rows = Rows {
                        out: out_row,
                        q: q_buf,
                        k: k_buf,
                        v: v_buf,
                        ids: ids_buf,
                    };
                    let query = Query {
                        out_at: 0,
                        q_at: a.q_skip + qo,
                        k_at: a.k_skip + kv_first,
                        v_at: a.v_skip + kv_first,
                        stride: a.kv_heads * a.width,
                        from,
                        to,
                        width: a.width,
                        scale: a.scale,
                        list_at: a.ids_skip + (seq * a.queries + t) * a.picks,
                        picks: a.picks,
                    };
                    attend_f32(rows, &query);
                }
                continue;
            }

            sc.out_acc.resize(d_strips * bq, [0.0; WIDE]);
            sc.out_acc.fill([0.0; WIDE]);
            sc.scores_sub.resize(bq, [0.0; WIDE]);
            sc.scores_blk.resize(bq * k_tile, 0.0);
            sc.row_max.clear();
            sc.row_max.resize(bq, f32::NEG_INFINITY);
            sc.row_sum.clear();
            sc.row_sum.resize(bq, 0.0);

            let kv_seq_base = seq * a.keys * a.kv_heads;
            if cache_kv && cached_sk != sk {
                cached_sk = sk;
                sc.k_ready.fill(false);
                sc.v_ready.fill(false);
            }
            let mut k0 = if cache_kv {
                min_from & !(WIDE - 1)
            } else {
                min_from
            };
            while k0 < max_to {
                let k_take = (max_to - k0).min(k_tile);
                let mut sub = 0usize;
                while sub < k_take {
                    let cols = (k_take - sub).min(WIDE);
                    sc.scores_sub.fill([0.0; WIDE]);
                    if cache_kv {
                        let kb = (k0 + sub) / WIDE;
                        let blk = &mut sc.k_packed[kb * a.width * WIDE..(kb + 1) * a.width * WIDE];
                        if !sc.k_ready[kb] {
                            let (c0, bcols) = (kb * WIDE, (a.keys - kb * WIDE).min(WIDE));
                            let k_ptrs: [&[f32]; WIDE] = std::array::from_fn(|c| {
                                let ki = c0 + c.min(bcols - 1);
                                let off = (kv_seq_base + ki * a.kv_heads + kh) * a.width;
                                &k_all[off..off + a.width]
                            });
                            pack_panel_cols(level, &k_ptrs, blk, bcols);
                            sc.k_ready[kb] = true;
                        }
                        panel_packed_cols(level, q_rows, blk, &mut sc.scores_sub, cols);
                    } else {
                        let k_ptrs: [&[f32]; WIDE] = std::array::from_fn(|c| {
                            let ki = k0 + sub + c.min(cols - 1);
                            let off = (kv_seq_base + ki * a.kv_heads + kh) * a.width;
                            &k_all[off..off + a.width]
                        });
                        if level != Level::Base
                            && pack_panel_cols(level, &k_ptrs, &mut sc.k_packed, cols)
                        {
                            panel_packed_cols(
                                level,
                                q_rows,
                                &sc.k_packed,
                                &mut sc.scores_sub,
                                cols,
                            );
                        } else {
                            matmul_base(q_rows, &k_ptrs, &mut sc.scores_sub, cols);
                        }
                    }
                    for r in 0..bq {
                        let dst = &mut sc.scores_blk[r * k_take + sub..r * k_take + sub + cols];
                        dst.copy_from_slice(&sc.scores_sub[r][..cols]);
                    }
                    sub += cols;
                }

                let mut any_valid = false;
                for r in 0..bq {
                    let (from, to) = sc.q_win[r];
                    let v_lo = from.saturating_sub(k0).min(k_take);
                    let v_hi = to.saturating_sub(k0).min(k_take);
                    let row = &mut sc.scores_blk[r * k_take..(r + 1) * k_take];
                    if v_lo >= v_hi {
                        row.fill(0.0);
                        continue;
                    }
                    any_valid = true;
                    let blk_max = scale_max(level, &mut row[v_lo..v_hi], a.scale);
                    let prev_max = sc.row_max[r];
                    let new_max = prev_max.max(blk_max);
                    if sc.row_sum[r] > 0.0 && new_max > prev_max {
                        let alpha = fast_exp_neg(prev_max - new_max);
                        sc.row_sum[r] *= alpha;
                        for ds in 0..d_strips {
                            for v in &mut sc.out_acc[ds * bq + r] {
                                *v *= alpha;
                            }
                        }
                    }
                    row[..v_lo].fill(0.0);
                    let blk_sum = exp_sum(level, &mut row[v_lo..v_hi], new_max);
                    row[v_hi..].fill(0.0);
                    sc.row_max[r] = new_max;
                    sc.row_sum[r] += blk_sum;
                }

                if any_valid {
                    let mut p_stack: [&[f32]; 64] = [&[]; 64];
                    let p_vec: Vec<&[f32]>;
                    let p_rows: &[&[f32]] = if bq <= 64 {
                        for (r, slot) in p_stack.iter_mut().enumerate().take(bq) {
                            *slot = &sc.scores_blk[r * k_take..(r + 1) * k_take];
                        }
                        &p_stack[..bq]
                    } else {
                        p_vec = (0..bq)
                            .map(|r| &sc.scores_blk[r * k_take..(r + 1) * k_take])
                            .collect();
                        &p_vec
                    };
                    if cache_kv {
                        let kb_lo = k0 / WIDE;
                        let kb_hi = (k0 + k_take).div_ceil(WIDE);
                        for kb in kb_lo..kb_hi {
                            if sc.v_ready[kb] {
                                continue;
                            }
                            let c0 = kb * WIDE;
                            let c1 = (c0 + WIDE).min(a.keys);
                            for ds in 0..d_strips {
                                let (d0, d_cols) = (ds * WIDE, (a.width - ds * WIDE).min(WIDE));
                                let strip =
                                    &mut sc.v_packed[ds * a.keys * WIDE..(ds + 1) * a.keys * WIDE];
                                for ki in c0..c1 {
                                    let v_off = (kv_seq_base + ki * a.kv_heads + kh) * a.width + d0;
                                    let dst = &mut strip[ki * WIDE..(ki + 1) * WIDE];
                                    dst[..d_cols].copy_from_slice(&v_all[v_off..v_off + d_cols]);
                                    if d_cols < WIDE {
                                        dst[d_cols..].fill(0.0);
                                    }
                                }
                            }
                            sc.v_ready[kb] = true;
                        }
                        for ds in 0..d_strips {
                            let d_cols = (a.width - ds * WIDE).min(WIDE);
                            let v_lo = (ds * a.keys + k0) * WIDE;
                            let vp = &sc.v_packed[v_lo..v_lo + k_take * WIDE];
                            let acc_strip = &mut sc.out_acc[ds * bq..(ds + 1) * bq];
                            panel_packed_cols(level, p_rows, vp, acc_strip, d_cols);
                        }
                    } else {
                        let vp = &mut sc.v_packed[..k_take * WIDE];
                        for ds in 0..d_strips {
                            let d0 = ds * WIDE;
                            let d_cols = (a.width - d0).min(WIDE);
                            for c in 0..k_take {
                                let ki = k0 + c;
                                let v_off = (kv_seq_base + ki * a.kv_heads + kh) * a.width + d0;
                                let dst = &mut vp[c * WIDE..(c + 1) * WIDE];
                                dst[..d_cols].copy_from_slice(&v_all[v_off..v_off + d_cols]);
                                if d_cols < WIDE {
                                    dst[d_cols..].fill(0.0);
                                }
                            }
                            let acc_strip = &mut sc.out_acc[ds * bq..(ds + 1) * bq];
                            if level == Level::Base
                                || !panel_packed_cols(level, p_rows, vp, acc_strip, d_cols)
                            {
                                pv_base(p_rows, vp, acc_strip, d_cols);
                            }
                        }
                    }
                }
                k0 += k_take;
            }

            for (r, &sum) in sc.row_sum.iter().enumerate().take(bq) {
                let qi = q0 + r;
                let t = qi / gqa;
                let h = kh * gqa + (qi % gqa);
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for ds in 0..d_strips {
                    let d0 = ds * WIDE;
                    let d_cols = (a.width - d0).min(WIDE);
                    let src = &sc.out_acc[ds * bq + r][..d_cols];
                    let dst = &mut sc.out_row[d0..d0 + d_cols];
                    for (o, &s) in dst.iter_mut().zip(src) {
                        *o = s * inv;
                    }
                }
                let out_off = ((seq * a.queries + t) * a.heads + h) * a.width * 4;
                // SAFETY: caller ensures `out_ptr` covers `out_bytes` and rows are disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        sc.out_row.as_ptr().cast::<u8>(),
                        out_ptr.add(out_off),
                        a.width * 4,
                    );
                }
            }
        }
    });
}

fn buf_arg(arg: &ArgVal) -> (usize, usize) {
    match *arg {
        ArgVal::Buf { at, skip, .. } => (at, skip),
        _ => panic!("expected buffer argument"),
    }
}

fn u32_arg(arg: &ArgVal) -> usize {
    match *arg {
        ArgVal::U32(v) => v as usize,
        _ => panic!("expected u32 argument"),
    }
}

/// Lockstep host dispatch for `cpu_attend_tiled`.
pub(crate) fn exec_attend_tiled(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 17);
    let (q_at, q_skip) = buf_arg(&args[0]);
    let (k_at, k_skip) = buf_arg(&args[1]);
    let (v_at, v_skip) = buf_arg(&args[2]);
    let (i_at, ids_skip) = buf_arg(&args[3]);
    let (o_at, o_skip) = buf_arg(&args[4]);
    let scale = match args[5] {
        ArgVal::F32(v) => v,
        _ => panic!("expected f32 scale"),
    };
    let seqs = u32_arg(&args[6]);
    let queries = u32_arg(&args[7]);
    let keys = u32_arg(&args[8]);
    let heads = u32_arg(&args[9]);
    let kv_heads = u32_arg(&args[10]);
    let width = u32_arg(&args[11]);
    let before = u32_arg(&args[12]);
    let after = u32_arg(&args[13]);
    let q_tile = u32_arg(&args[14]).max(1);
    let k_tile = u32_arg(&args[15]).max(WIDE);
    let picks = u32_arg(&args[16]);
    let q_blks = (queries * (heads / kv_heads)).div_ceil(q_tile);
    let total_tiles = seqs * kv_heads * q_blks;
    let (qp, ql) = (buffers[q_at].as_ptr(), buffers[q_at].len());
    let (kp, kl) = (buffers[k_at].as_ptr(), buffers[k_at].len());
    let (vp, vl) = (buffers[v_at].as_ptr(), buffers[v_at].len());
    let (ip, il) = (buffers[i_at].as_ptr(), buffers[i_at].len());
    let out_bytes = seqs * queries * heads * width * 4;
    let o_off = o_skip * 4;
    assert!(o_off + out_bytes <= buffers[o_at].len());
    // SAFETY: input buffers are read-only and output range is bounds-checked.
    unsafe {
        let q_buf = std::slice::from_raw_parts(qp, ql);
        let k_buf = std::slice::from_raw_parts(kp, kl);
        let v_buf = std::slice::from_raw_parts(vp, vl);
        let ids_buf = std::slice::from_raw_parts(ip, il);
        let cfg = AttendTiledArgs {
            q_skip,
            k_skip,
            v_skip,
            ids_skip,
            seqs,
            queries,
            keys,
            heads,
            kv_heads,
            width,
            before,
            after,
            scale,
            q_tile,
            k_tile,
            picks,
            t0: 0,
            take: total_tiles,
        };
        attend_tiled_raw(
            buffers[o_at].as_mut_ptr().add(o_off),
            out_bytes,
            q_buf,
            k_buf,
            v_buf,
            ids_buf,
            &cfg,
        );
    }
}
