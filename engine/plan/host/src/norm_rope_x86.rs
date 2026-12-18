//! x86_64 AVX2 and AVX-512 kernels for RMSNorm, add+RMSNorm, and RoPE.

use crate::attend::hsum256;
use crate::norm_rope::{
    COS_C1, COS_C2, COS_C3, COS_C4, FRAC_2_PI, PI2_HI, PI2_LO, PI2_MID, SIN_C1, SIN_C2, SIN_C3,
};
use std::arch::x86_64::*;
use std::sync::OnceLock;

pub(crate) fn has_avx2() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

pub(crate) fn has_avx512() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| is_x86_feature_detected!("avx512f"))
}

pub(crate) fn has_avx512_rope() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("fma")
    })
}

#[target_feature(enable = "avx512f")]
#[inline]
fn hsum512(v: __m512) -> f32 {
    _mm512_reduce_add_ps(v)
}

macro_rules! impl_sum_sq_x86 {
    ($sum_fn:ident, $add_fn:ident, $feat:literal, $lanes:literal, $zero:ident, $load:ident, $store:ident, $add:ident, $fma:ident, $hsum:ident) => {
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $sum_fn(x: &[f32]) -> f32 {
            let n = x.len();
            let step2 = $lanes * 2;
            let whole2 = n - (n % step2);
            let whole1 = n - (n % $lanes);
            let xp = x.as_ptr();
            // SAFETY: SIMD feature enabled and `x` holds `n` floats.
            let mut s = unsafe {
                let (mut a0, mut a1) = ($zero(), $zero());
                let mut i = 0;
                while i < whole2 {
                    let v0 = $load(xp.add(i));
                    let v1 = $load(xp.add(i + $lanes));
                    a0 = $fma(v0, v0, a0);
                    a1 = $fma(v1, v1, a1);
                    i += step2;
                }
                if i < whole1 {
                    let v0 = $load(xp.add(i));
                    a0 = $fma(v0, v0, a0);
                }
                $hsum($add(a0, a1))
            };
            for &v in &x[whole1..n] {
                s = v.mul_add(v, s);
            }
            s
        }

        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $add_fn(a: &[f32], b: &[f32], dst: &mut [f32]) -> f32 {
            let n = a.len();
            let step2 = $lanes * 2;
            let whole2 = n - (n % step2);
            let whole1 = n - (n % $lanes);
            let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
            // SAFETY: SIMD feature enabled and slices hold `n` floats.
            let mut s = unsafe {
                let (mut s0, mut s1) = ($zero(), $zero());
                let mut i = 0;
                while i < whole2 {
                    let u0 = $add($load(ap.add(i)), $load(bp.add(i)));
                    let u1 = $add($load(ap.add(i + $lanes)), $load(bp.add(i + $lanes)));
                    $store(dp.add(i), u0);
                    $store(dp.add(i + $lanes), u1);
                    s0 = $fma(u0, u0, s0);
                    s1 = $fma(u1, u1, s1);
                    i += step2;
                }
                if i < whole1 {
                    let u0 = $add($load(ap.add(i)), $load(bp.add(i)));
                    $store(dp.add(i), u0);
                    s0 = $fma(u0, u0, s0);
                }
                $hsum($add(s0, s1))
            };
            for i in whole1..n {
                let u = a[i] + b[i];
                dst[i] = u;
                s = u.mul_add(u, s);
            }
            s
        }
    };
}

impl_sum_sq_x86!(
    sum_sq_avx2,
    add_sum_sq_avx2,
    "avx2,fma",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps,
    hsum256
);

impl_sum_sq_x86!(
    sum_sq_avx512,
    add_sum_sq_avx512,
    "avx512f",
    16,
    _mm512_setzero_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_add_ps,
    _mm512_fmadd_ps,
    hsum512
);

crate::norm_rope::impl_scale_row!(
    scale_row_avx2,
    "avx2,fma",
    8,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_mul_ps
);

crate::norm_rope::impl_scale_row!(
    scale_row_avx512,
    "avx512f",
    16,
    _mm512_set1_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_add_ps,
    _mm512_mul_ps
);

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quadrant_avx2(qi: __m256i, sv: __m256, cv: __m256) -> (__m256, __m256) {
    let (m1, m2, z) = (
        _mm256_set1_epi32(1),
        _mm256_set1_epi32(2),
        _mm256_setzero_si256(),
    );
    let sign_bit = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let swap = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(qi, m1), m1));
    let s_sel = _mm256_blendv_ps(sv, cv, swap);
    let c_sel = _mm256_blendv_ps(cv, sv, swap);
    let s_neg = _mm256_and_ps(
        _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_and_si256(qi, m2), z)),
        sign_bit,
    );
    let c_neg = _mm256_and_ps(
        _mm256_castsi256_ps(_mm256_cmpgt_epi32(
            _mm256_and_si256(_mm256_add_epi32(qi, m1), m2),
            z,
        )),
        sign_bit,
    );
    (_mm256_xor_ps(c_sel, c_neg), _mm256_xor_ps(s_sel, s_neg))
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
#[inline]
unsafe fn quadrant_avx512(qi: __m512i, sv: __m512, cv: __m512) -> (__m512, __m512) {
    let (m1, m2, z) = (
        _mm512_set1_epi32(1),
        _mm512_set1_epi32(2),
        _mm512_setzero_si512(),
    );
    let sign_bit = _mm512_set1_epi32(i32::MIN);
    let swap = _mm512_cmpeq_epi32_mask(_mm512_and_si512(qi, m1), m1);
    let s_sel = _mm512_mask_blend_ps(swap, sv, cv);
    let c_sel = _mm512_mask_blend_ps(swap, cv, sv);
    let s_neg = _mm512_cmpgt_epi32_mask(_mm512_and_si512(qi, m2), z);
    let c_neg = _mm512_cmpgt_epi32_mask(_mm512_and_si512(_mm512_add_epi32(qi, m1), m2), z);
    let c_out = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
        _mm512_castps_si512(c_sel),
        c_neg,
        _mm512_castps_si512(c_sel),
        sign_bit,
    ));
    let s_out = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
        _mm512_castps_si512(s_sel),
        s_neg,
        _mm512_castps_si512(s_sel),
        sign_bit,
    ));
    (c_out, s_out)
}

macro_rules! impl_sincos_x86 {
    (
        $name:ident, $feat:literal, $lanes:literal,
        $set1:ident, $load:ident, $store:ident, $mul:ident, $fma:ident, $fnma:ident,
        $round:ident, $cvt:ident, $quad:ident
    ) => {
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $name(pos: u32, inv_f32: &[f32], cos: &mut [f32], sin: &mut [f32]) {
            let n = inv_f32.len();
            let whole = n & !($lanes - 1);
            let (fp, cp, sp) = (inv_f32.as_ptr(), cos.as_mut_ptr(), sin.as_mut_ptr());
            // SAFETY: SIMD feature enabled and slices hold `n` floats.
            unsafe {
                let (pv, k2pi, one) = ($set1(pos as f32), $set1(FRAC_2_PI), $set1(1.0));
                let (p_hi, p_mid, p_lo) = ($set1(PI2_HI), $set1(PI2_MID), $set1(PI2_LO));
                let mut i = 0;
                while i < whole {
                    let x = $mul(pv, $load(fp.add(i)));
                    let q = $round::<0x08>($mul(x, k2pi));
                    let qi = $cvt(q);
                    let r = $fnma(q, p_lo, $fnma(q, p_mid, $fnma(q, p_hi, x)));
                    let r2 = $mul(r, r);
                    let spoly = $fma(r2, $set1(SIN_C3), $set1(SIN_C2));
                    let spoly = $fma(r2, spoly, $set1(SIN_C1));
                    let sv = $fma($mul(r, r2), spoly, r);
                    let cpoly = $fma(r2, $set1(COS_C4), $set1(COS_C3));
                    let cpoly = $fma(r2, cpoly, $set1(COS_C2));
                    let cpoly = $fma(r2, cpoly, $set1(COS_C1));
                    let cv = $fma(r2, cpoly, one);
                    let (c_out, s_out) = $quad(qi, sv, cv);
                    $store(cp.add(i), c_out);
                    $store(sp.add(i), s_out);
                    i += $lanes;
                }
            }
            for i in whole..n {
                let (sn, cs) = (pos as f32 * inv_f32[i]).sin_cos();
                cos[i] = cs;
                sin[i] = sn;
            }
        }
    };
}

impl_sincos_x86!(
    fill_sincos_avx2,
    "avx2,fma",
    8,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_mul_ps,
    _mm256_fmadd_ps,
    _mm256_fnmadd_ps,
    _mm256_round_ps,
    _mm256_cvtps_epi32,
    quadrant_avx2
);

impl_sincos_x86!(
    fill_sincos_avx512,
    "avx512f,avx512dq,fma",
    16,
    _mm512_set1_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_mul_ps,
    _mm512_fmadd_ps,
    _mm512_fnmadd_ps,
    _mm512_roundscale_ps,
    _mm512_cvtps_epi32,
    quadrant_avx512
);

macro_rules! impl_rotate_halves_x86 {
    ($name:ident, $feat:literal, $lanes:literal, $load:ident, $store:ident, $mul:ident, $fma:ident, $fnma:ident) => {
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $name(row: &mut [f32], cos: &[f32], sin: &[f32], half: usize) {
            let n = cos.len();
            let step2 = $lanes * 2;
            let whole2 = n - (n % step2);
            let whole1 = n - (n % $lanes);
            let (op, cp, sp) = (row.as_mut_ptr(), cos.as_ptr(), sin.as_ptr());
            // SAFETY: SIMD feature enabled and `row` holds `half + n` floats.
            unsafe {
                let mut i = 0;
                while i < whole2 {
                    let x0a = $load(op.add(i));
                    let x1a = $load(op.add(half + i));
                    let ca = $load(cp.add(i));
                    let sa = $load(sp.add(i));
                    let x0b = $load(op.add(i + $lanes));
                    let x1b = $load(op.add(half + i + $lanes));
                    let cb = $load(cp.add(i + $lanes));
                    let sb = $load(sp.add(i + $lanes));
                    $store(op.add(i), $fnma(x1a, sa, $mul(x0a, ca)));
                    $store(op.add(half + i), $fma(x1a, ca, $mul(x0a, sa)));
                    $store(op.add(i + $lanes), $fnma(x1b, sb, $mul(x0b, cb)));
                    $store(op.add(half + i + $lanes), $fma(x1b, cb, $mul(x0b, sb)));
                    i += step2;
                }
                if i < whole1 {
                    let x0 = $load(op.add(i));
                    let x1 = $load(op.add(half + i));
                    let c = $load(cp.add(i));
                    let s = $load(sp.add(i));
                    $store(op.add(i), $fnma(x1, s, $mul(x0, c)));
                    $store(op.add(half + i), $fma(x1, c, $mul(x0, s)));
                }
            }
            for i in whole1..n {
                let (x0, x1, c, s) = (row[i], row[half + i], cos[i], sin[i]);
                row[i] = x0 * c - x1 * s;
                row[half + i] = x0 * s + x1 * c;
            }
        }
    };
}

impl_rotate_halves_x86!(
    rotate_halves_avx2,
    "avx2,fma",
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_mul_ps,
    _mm256_fmadd_ps,
    _mm256_fnmadd_ps
);

impl_rotate_halves_x86!(
    rotate_halves_avx512,
    "avx512f,fma",
    16,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_mul_ps,
    _mm512_fmadd_ps,
    _mm512_fnmadd_ps
);
