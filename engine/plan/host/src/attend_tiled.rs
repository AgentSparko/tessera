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
    scores_sub: Vec<[f32; WIDE]>,
    scores_blk: Vec<f32>,
    out_acc: Vec<[f32; WIDE]>,
    q_fallback: Vec<f32>,
    k_fallback: Vec<f32>,
    v_fallback: Vec<f32>,
    out_row: Vec<f32>,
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
    list_at: usize,
    picks: usize,
    from: usize,
    to: usize,
) -> Option<(usize, usize)> {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let mut count = 0usize;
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
    let k_tile = a.k_tile.max(WIDE);
    let q_blks = q_per_kv.div_ceil(q_tile);
    let total_tiles = a.seqs * a.kv_heads * q_blks;
    let d_strips = a.width.div_ceil(WIDE);
    let level = Level::best();
    let q_elems = a.seqs * a.queries * a.heads * a.width;
    let kv_elems = a.seqs * a.keys * a.kv_heads * a.width;
    assert!(q_elems * 4 <= out_bytes);

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let q_all = view_f32(q_buf, a.q_skip, q_elems, &mut sc.q_fallback);
        let k_all = view_f32(k_buf, a.k_skip, kv_elems, &mut sc.k_fallback);
        let v_all = view_f32(v_buf, a.v_skip, kv_elems, &mut sc.v_fallback);

        sc.k_packed.resize(a.width * WIDE, 0.0);
        sc.v_packed.resize(k_tile * WIDE, 0.0);
        sc.out_row.resize(a.width, 0.0);

        let mut q_rows: Vec<&[f32]> = Vec::with_capacity(q_tile);
        let mut q_win: Vec<(usize, usize)> = Vec::with_capacity(q_tile);
        let mut row_max: Vec<f32> = Vec::with_capacity(q_tile);
        let mut row_sum: Vec<f32> = Vec::with_capacity(q_tile);

        let end_tile = (a.t0 + a.take).min(total_tiles);
        for tile in a.t0..end_tile {
            let sk = tile / q_blks;
            let qb = tile % q_blks;
            let seq = sk / a.kv_heads;
            let kh = sk % a.kv_heads;
            let q0 = qb * q_tile;
            let bq = (q_per_kv - q0).min(q_tile);

            q_rows.clear();
            q_win.clear();
            let mut min_from = a.keys;
            let mut max_to = 0usize;
            let mut contiguous = true;
            for r in 0..bq {
                let qi = q0 + r;
                let t = qi / gqa;
                let h = kh * gqa + (qi % gqa);
                let q_off = ((seq * a.queries + t) * a.heads + h) * a.width;
                q_rows.push(&q_all[q_off..q_off + a.width]);
                let pos = a.keys - a.queries + t;
                let from = pos.saturating_sub(a.before);
                let to = (pos + 1 + a.after).min(a.keys);
                let win = if a.picks == 0 {
                    (from, to)
                } else {
                    let list_at = a.ids_skip + (seq * a.queries + t) * a.picks;
                    match listed_range(ids_buf, list_at, a.picks, from, to) {
                        Some(w) => w,
                        None => {
                            contiguous = false;
                            break;
                        }
                    }
                };
                q_win.push(win);
                if win.0 < win.1 {
                    min_from = min_from.min(win.0);
                    max_to = max_to.max(win.1);
                }
            }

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
            row_max.clear();
            row_max.resize(bq, f32::NEG_INFINITY);
            row_sum.clear();
            row_sum.resize(bq, 0.0);

            let kv_seq_base = seq * a.keys * a.kv_heads;
            let mut k0 = min_from;
            while k0 < max_to {
                let k_take = (max_to - k0).min(k_tile);
                let mut sub = 0usize;
                while sub < k_take {
                    let cols = (k_take - sub).min(WIDE);
                    let k_ptrs: [&[f32]; WIDE] = std::array::from_fn(|c| {
                        let ki = k0 + sub + c.min(cols - 1);
                        let off = (kv_seq_base + ki * a.kv_heads + kh) * a.width;
                        &k_all[off..off + a.width]
                    });
                    sc.scores_sub.fill([0.0; WIDE]);
                    if level != Level::Base
                        && pack_panel_cols(level, &k_ptrs, &mut sc.k_packed, cols)
                    {
                        panel_packed_cols(level, &q_rows, &sc.k_packed, &mut sc.scores_sub, cols);
                    } else {
                        matmul_base(&q_rows, &k_ptrs, &mut sc.scores_sub, cols);
                    }
                    for r in 0..bq {
                        let dst = &mut sc.scores_blk[r * k_take + sub..r * k_take + sub + cols];
                        dst.copy_from_slice(&sc.scores_sub[r][..cols]);
                    }
                    sub += cols;
                }

                let mut any_valid = false;
                for r in 0..bq {
                    let (from, to) = q_win[r];
                    let v_lo = from.saturating_sub(k0).min(k_take);
                    let v_hi = to.saturating_sub(k0).min(k_take);
                    let row = &mut sc.scores_blk[r * k_take..(r + 1) * k_take];
                    if v_lo >= v_hi {
                        row.fill(0.0);
                        continue;
                    }
                    any_valid = true;
                    let mut blk_max = f32::NEG_INFINITY;
                    for s in &mut row[v_lo..v_hi] {
                        *s *= a.scale;
                        if *s > blk_max {
                            blk_max = *s;
                        }
                    }
                    let prev_max = row_max[r];
                    let new_max = prev_max.max(blk_max);
                    if row_sum[r] > 0.0 && new_max > prev_max {
                        let alpha = fast_exp_neg(prev_max - new_max);
                        row_sum[r] *= alpha;
                        for ds in 0..d_strips {
                            for v in &mut sc.out_acc[ds * bq + r] {
                                *v *= alpha;
                            }
                        }
                    }
                    row[..v_lo].fill(0.0);
                    let mut blk_sum = 0.0f32;
                    for s in &mut row[v_lo..v_hi] {
                        let e = fast_exp_neg(*s - new_max);
                        *s = e;
                        blk_sum += e;
                    }
                    row[v_hi..].fill(0.0);
                    row_max[r] = new_max;
                    row_sum[r] += blk_sum;
                }

                if any_valid {
                    let p_rows: Vec<&[f32]> = (0..bq)
                        .map(|r| &sc.scores_blk[r * k_take..(r + 1) * k_take])
                        .collect();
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
                            || !panel_packed_cols(level, &p_rows, vp, acc_strip, d_cols)
                        {
                            pv_base(&p_rows, vp, acc_strip, d_cols);
                        }
                    }
                }
                k0 += k_take;
            }

            for (r, &sum) in row_sum.iter().enumerate().take(bq) {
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
