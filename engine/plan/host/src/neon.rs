//! ARM64 NEON packed panel GEMM microkernel.

use crate::simd::WIDE;
use std::arch::aarch64::*;

/// Rows of `w` as `[depth][WIDE]`, up to `cols` columns.
pub(crate) fn pack_cols(w: &[&[f32]; WIDE], packed: &mut [f32], cols: usize) {
    let len = w[0].len();
    assert!(w.iter().all(|r| r.len() == len) && packed.len() >= len * WIDE);
    let whole = len / 4 * 4;
    let groups = cols.min(WIDE).div_ceil(4);
    for group in 0..groups {
        let rows = &w[group * 4..group * 4 + 4];
        let at = |kk: usize| kk * WIDE + group * 4;
        for kk in (0..whole).step_by(4) {
            // SAFETY: assert covers every row and `packed` index.
            unsafe {
                let r0 = vld1q_f32(rows[0].as_ptr().add(kk));
                let r1 = vld1q_f32(rows[1].as_ptr().add(kk));
                let r2 = vld1q_f32(rows[2].as_ptr().add(kk));
                let r3 = vld1q_f32(rows[3].as_ptr().add(kk));
                let t0 = vtrn1q_f32(r0, r1);
                let t1 = vtrn2q_f32(r0, r1);
                let t2 = vtrn1q_f32(r2, r3);
                let t3 = vtrn2q_f32(r2, r3);
                let c0 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let c1 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                let c2 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let c3 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                vst1q_f32(packed.as_mut_ptr().add(at(kk)), c0);
                vst1q_f32(packed.as_mut_ptr().add(at(kk + 1)), c1);
                vst1q_f32(packed.as_mut_ptr().add(at(kk + 2)), c2);
                vst1q_f32(packed.as_mut_ptr().add(at(kk + 3)), c3);
            }
        }
        for kk in whole..len {
            for (i, row) in rows.iter().enumerate() {
                packed[at(kk) + i] = row[kk];
            }
        }
    }
}

/// Rows of `w` as `[depth][WIDE]`, four at a time.
pub(crate) fn pack(w: &[&[f32]; WIDE], packed: &mut [f32]) {
    pack_cols(w, packed, WIDE);
}

/// Vectors per row in one pass (16 columns).
const V: usize = 4;
const PASS: usize = V * 4;
/// Rows held simultaneously in 24 NEON accumulator registers.
const GROUP: usize = 6;
/// Rows held for narrow 8-column pass (20 registers).
const NARROW_GROUP: usize = 10;

#[inline(always)]
unsafe fn step_lane<const R: usize, const NV: usize, const LANE: i32>(
    p: *const f32,
    xv: &[float32x4_t; R],
    held: &mut [[float32x4_t; NV]; R],
) {
    // SAFETY: caller ensures `p` holds `NV * 4` floats.
    unsafe {
        for v in 0..NV {
            let w = vld1q_f32(p.add(v * 4));
            for (h, &x) in held.iter_mut().zip(xv) {
                let dst = h.as_mut_ptr().add(v);
                *dst = vfmaq_laneq_f32::<LANE>(*dst, w, x);
            }
        }
    }
}

/// `R` rows of `x` times `NV` vectors of packed `w`.
fn rows_v<const R: usize, const NV: usize>(
    x: [&[f32]; R],
    packed: &[f32],
    (col, acc): (usize, &mut [[f32; WIDE]]),
) {
    let k = packed.len() / WIDE;
    // SAFETY: `panel_cols` checks `x`, `packed`, and `acc` lengths.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut held = [[z; NV]; R];
        for (r, h) in held.iter_mut().enumerate() {
            let p = acc[r].as_ptr().add(col);
            for (v, slot) in h.iter_mut().enumerate() {
                *slot = vld1q_f32(p.add(v * 4));
            }
        }
        let whole = k & !3;
        for kk in (0..whole).step_by(4) {
            let xv: [float32x4_t; R] = std::array::from_fn(|r| vld1q_f32(x[r].as_ptr().add(kk)));
            let p = packed.as_ptr().add(kk * WIDE + col);
            step_lane::<R, NV, 0>(p, &xv, &mut held);
            step_lane::<R, NV, 1>(p.add(WIDE), &xv, &mut held);
            step_lane::<R, NV, 2>(p.add(2 * WIDE), &xv, &mut held);
            step_lane::<R, NV, 3>(p.add(3 * WIDE), &xv, &mut held);
        }
        for kk in whole..k {
            let p = packed.as_ptr().add(kk * WIDE + col);
            let wv: [float32x4_t; NV] = std::array::from_fn(|v| vld1q_f32(p.add(v * 4)));
            for (r, h) in held.iter_mut().enumerate() {
                let a = *x[r].get_unchecked(kk);
                for (slot, &w) in h.iter_mut().zip(&wv) {
                    *slot = vfmaq_n_f32(*slot, w, a);
                }
            }
        }
        for (r, h) in held.iter_mut().enumerate() {
            let p = acc[r].as_mut_ptr().add(col);
            for (v, &slot) in h.iter().enumerate() {
                vst1q_f32(p.add(v * 4), slot);
            }
        }
    }
}

/// Every row of `x` times packed `w` for `cols`.
pub(crate) fn panel_cols(x: &[&[f32]], packed: &[f32], acc: &mut [[f32; WIDE]], cols: usize) {
    let k = packed.len() / WIDE;
    let cols = cols.min(WIDE);
    assert!(x.iter().all(|r| r.len() == k), "rows of one length");
    assert_eq!(acc.len(), x.len(), "a sum row per row");
    if cols <= 8 {
        for first in (0..x.len()).step_by(NARROW_GROUP) {
            let row = |r: usize| x[first + r];
            let dst = (0, &mut acc[first..]);
            match (x.len() - first).min(NARROW_GROUP) {
                1 => rows_v::<1, 2>(std::array::from_fn(row), packed, dst),
                2 => rows_v::<2, 2>(std::array::from_fn(row), packed, dst),
                3 => rows_v::<3, 2>(std::array::from_fn(row), packed, dst),
                4 => rows_v::<4, 2>(std::array::from_fn(row), packed, dst),
                5 => rows_v::<5, 2>(std::array::from_fn(row), packed, dst),
                6 => rows_v::<6, 2>(std::array::from_fn(row), packed, dst),
                7 => rows_v::<7, 2>(std::array::from_fn(row), packed, dst),
                8 => rows_v::<8, 2>(std::array::from_fn(row), packed, dst),
                9 => rows_v::<9, 2>(std::array::from_fn(row), packed, dst),
                _ => rows_v::<10, 2>(std::array::from_fn(row), packed, dst),
            }
        }
        return;
    }
    for (col, first) in (0..cols)
        .step_by(PASS)
        .flat_map(|c| (0..x.len()).step_by(GROUP).map(move |f| (c, f)))
    {
        let row = |r: usize| x[first + r];
        let acc = (col, &mut acc[first..]);
        match (x.len() - first).min(GROUP) {
            1 => rows_v::<1, V>(std::array::from_fn(row), packed, acc),
            2 => rows_v::<2, V>(std::array::from_fn(row), packed, acc),
            3 => rows_v::<3, V>(std::array::from_fn(row), packed, acc),
            4 => rows_v::<4, V>(std::array::from_fn(row), packed, acc),
            5 => rows_v::<5, V>(std::array::from_fn(row), packed, acc),
            _ => rows_v::<6, V>(std::array::from_fn(row), packed, acc),
        }
    }
}

/// Every row of `x` times packed `w`, six at once.
pub(crate) fn panel(x: &[&[f32]], packed: &[f32], acc: &mut [[f32; WIDE]]) {
    panel_cols(x, packed, acc, WIDE);
}
