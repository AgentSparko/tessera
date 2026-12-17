//! ARM64 NEON kernels for RMSNorm, add+RMSNorm, and RoPE.

use crate::norm_rope::{
    COS_C1, COS_C2, COS_C3, COS_C4, FRAC_2_PI, PI2_HI, PI2_LO, PI2_MID, SIN_C1, SIN_C2, SIN_C3,
};
use std::arch::aarch64::*;

/// Sum of squares of `x` via NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sum_sq(x: &[f32]) -> f32 {
    let n = x.len();
    let whole16 = n & !15;
    let whole4 = n & !3;
    let xp = x.as_ptr();
    // SAFETY: `x` holds `n` floats and aarch64 supports NEON.
    let mut s = unsafe {
        let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i < whole16 {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            let v2 = vld1q_f32(xp.add(i + 8));
            let v3 = vld1q_f32(xp.add(i + 12));
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
            a2 = vfmaq_f32(a2, v2, v2);
            a3 = vfmaq_f32(a3, v3, v3);
            i += 16;
        }
        while i < whole4 {
            let v = vld1q_f32(xp.add(i));
            a0 = vfmaq_f32(a0, v, v);
            i += 4;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
    };
    for &v in &x[whole4..n] {
        s = v.mul_add(v, s);
    }
    s
}

/// Fused `dst = a + b` plus sum of squares via NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_and_sum_sq(a: &[f32], b: &[f32], dst: &mut [f32]) -> f32 {
    let n = a.len();
    let whole8 = n & !7;
    let whole4 = n & !3;
    let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
    // SAFETY: `a`, `b`, `dst` hold `n` floats.
    let mut s = unsafe {
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i < whole8 {
            let u0 = vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            let u1 = vaddq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            vst1q_f32(dp.add(i), u0);
            vst1q_f32(dp.add(i + 4), u1);
            s0 = vfmaq_f32(s0, u0, u0);
            s1 = vfmaq_f32(s1, u1, u1);
            i += 8;
        }
        if i < whole4 {
            let u0 = vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            vst1q_f32(dp.add(i), u0);
            s0 = vfmaq_f32(s0, u0, u0);
        }
        vaddvq_f32(vaddq_f32(s0, s1))
    };
    for i in whole4..n {
        let u = a[i] + b[i];
        dst[i] = u;
        s = u.mul_add(u, s);
    }
    s
}

crate::norm_rope::impl_scale_row!(
    scale_row,
    "neon",
    4,
    vdupq_n_f32,
    vld1q_f32,
    vst1q_f32,
    vaddq_f32,
    vmulq_f32
);

/// Computes `cos` and `sin` for `pos * inv_freq` via NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn fill_sincos(pos: u32, inv_f32: &[f32], cos: &mut [f32], sin: &mut [f32]) {
    let n = inv_f32.len();
    let whole = n & !3;
    let (fp, cp, sp) = (inv_f32.as_ptr(), cos.as_mut_ptr(), sin.as_mut_ptr());
    // SAFETY: slices hold `n` floats and aarch64 supports NEON.
    unsafe {
        let pv = vdupq_n_f32(pos as f32);
        let k2pi = vdupq_n_f32(FRAC_2_PI);
        let p_hi = vdupq_n_f32(PI2_HI);
        let p_mid = vdupq_n_f32(PI2_MID);
        let p_lo = vdupq_n_f32(PI2_LO);
        let one = vdupq_n_f32(1.0);
        let m1 = vdupq_n_u32(1);
        let m2 = vdupq_n_u32(2);
        let sign_bit = vdupq_n_u32(0x8000_0000);
        let mut i = 0;
        while i < whole {
            let x = vmulq_f32(pv, vld1q_f32(fp.add(i)));
            let q = vrndnq_f32(vmulq_f32(x, k2pi));
            let qi = vreinterpretq_u32_s32(vcvtnq_s32_f32(q));
            let r = vfmsq_f32(vfmsq_f32(vfmsq_f32(x, q, p_hi), q, p_mid), q, p_lo);
            let r2 = vmulq_f32(r, r);
            let spoly = vfmaq_f32(vdupq_n_f32(SIN_C2), r2, vdupq_n_f32(SIN_C3));
            let spoly = vfmaq_f32(vdupq_n_f32(SIN_C1), r2, spoly);
            let sv = vfmaq_f32(r, vmulq_f32(r, r2), spoly);
            let cpoly = vfmaq_f32(vdupq_n_f32(COS_C3), r2, vdupq_n_f32(COS_C4));
            let cpoly = vfmaq_f32(vdupq_n_f32(COS_C2), r2, cpoly);
            let cpoly = vfmaq_f32(vdupq_n_f32(COS_C1), r2, cpoly);
            let cv = vfmaq_f32(one, r2, cpoly);
            let swap = vtstq_u32(qi, m1);
            let s_sel = vbslq_f32(swap, cv, sv);
            let c_sel = vbslq_f32(swap, sv, cv);
            let s_neg = vandq_u32(vtstq_u32(qi, m2), sign_bit);
            let c_neg = vandq_u32(vtstq_u32(vaddq_u32(qi, m1), m2), sign_bit);
            let s_out = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s_sel), s_neg));
            let c_out = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c_sel), c_neg));
            vst1q_f32(cp.add(i), c_out);
            vst1q_f32(sp.add(i), s_out);
            i += 4;
        }
    }
    for i in whole..n {
        let (sn, cs) = (pos as f32 * inv_f32[i]).sin_cos();
        cos[i] = cs;
        sin[i] = sn;
    }
}

/// Rotates one head in place with `Pairs::Halves` via NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rotate_halves(row: &mut [f32], cos: &[f32], sin: &[f32], half: usize) {
    let n = cos.len();
    let whole8 = n & !7;
    let whole4 = n & !3;
    let (op, cp, sp) = (row.as_mut_ptr(), cos.as_ptr(), sin.as_ptr());
    // SAFETY: `row` holds `half + n` floats.
    unsafe {
        let mut i = 0;
        while i < whole8 {
            let x0a = vld1q_f32(op.add(i));
            let x1a = vld1q_f32(op.add(half + i));
            let ca = vld1q_f32(cp.add(i));
            let sa = vld1q_f32(sp.add(i));
            let x0b = vld1q_f32(op.add(i + 4));
            let x1b = vld1q_f32(op.add(half + i + 4));
            let cb = vld1q_f32(cp.add(i + 4));
            let sb = vld1q_f32(sp.add(i + 4));
            vst1q_f32(op.add(i), vfmsq_f32(vmulq_f32(x0a, ca), x1a, sa));
            vst1q_f32(op.add(half + i), vfmaq_f32(vmulq_f32(x0a, sa), x1a, ca));
            vst1q_f32(op.add(i + 4), vfmsq_f32(vmulq_f32(x0b, cb), x1b, sb));
            vst1q_f32(op.add(half + i + 4), vfmaq_f32(vmulq_f32(x0b, sb), x1b, cb));
            i += 8;
        }
        if i < whole4 {
            let x0 = vld1q_f32(op.add(i));
            let x1 = vld1q_f32(op.add(half + i));
            let c = vld1q_f32(cp.add(i));
            let s = vld1q_f32(sp.add(i));
            vst1q_f32(op.add(i), vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(op.add(half + i), vfmaq_f32(vmulq_f32(x0, s), x1, c));
        }
    }
    for i in whole4..n {
        let (x0, x1, c, s) = (row[i], row[half + i], cos[i], sin[i]);
        row[i] = x0 * c - x1 * s;
        row[half + i] = x0 * s + x1 * c;
    }
}

/// Rotates one head in place with `Pairs::Adjacent` via NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rotate_adjacent(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    let n = cos.len();
    let whole = n & !3;
    let (op, cp, sp) = (row.as_mut_ptr(), cos.as_ptr(), sin.as_ptr());
    // SAFETY: `row` holds `2 * n` floats.
    unsafe {
        let mut i = 0;
        while i < whole {
            let pair = vld2q_f32(op.add(i * 2));
            let c = vld1q_f32(cp.add(i));
            let s = vld1q_f32(sp.add(i));
            let y0 = vfmsq_f32(vmulq_f32(pair.0, c), pair.1, s);
            let y1 = vfmaq_f32(vmulq_f32(pair.0, s), pair.1, c);
            vst2q_f32(op.add(i * 2), float32x4x2_t(y0, y1));
            i += 4;
        }
    }
    for i in whole..n {
        let (x0, x1, c, s) = (row[2 * i], row[2 * i + 1], cos[i], sin[i]);
        row[2 * i] = x0 * c - x1 * s;
        row[2 * i + 1] = x0 * s + x1 * c;
    }
}
