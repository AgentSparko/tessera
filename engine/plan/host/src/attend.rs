//! One query's softmax attention, in one call from compiled bodies.

use crate::lockstep::{f32_row, st_f32};
use crate::simd::{Level, dot_at, mix_at};
use std::cell::RefCell;

/// Where a query, its keys and its output lie.
pub struct Query {
    pub out_at: usize,
    pub q_at: usize,
    /// Key 0 in `k` and `v`, then `stride` per key.
    pub k_at: usize,
    pub v_at: usize,
    pub stride: usize,
    /// Keys the query may see, `from..to`.
    pub from: usize,
    pub to: usize,
    pub width: usize,
    pub scale: f32,
    /// The key list's start and length. Zero lists none.
    pub list_at: usize,
    pub picks: usize,
}

/// The buffers one query reads and writes, as bytes.
pub struct Rows<'a> {
    pub out: &'a mut [u8],
    pub q: &'a [u8],
    pub k: &'a [u8],
    pub v: &'a [u8],
    pub ids: &'a [u8],
}

/// Reusable per-thread scratch buffers to avoid per-query allocations.
#[derive(Default)]
struct Scratch {
    keys: Vec<usize>,
    scores: Vec<f32>,
    q: Vec<f32>,
    row: Vec<f32>,
    sum: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Cody-Waite and degree-6 minimax constants for `exp(x)`.
const EXP_MIN: f32 = -87.336_54;
const LOG2E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;
const EXP_C2: f32 = 0.5;
const EXP_C3: f32 = 1.666_666_7e-1;
const EXP_C4: f32 = 4.166_666_8e-2;
const EXP_C5: f32 = 8.333_334e-3;
const EXP_C6: f32 = 1.388_888_9e-3;

/// Views `bytes` as `&[f32]` when 4-byte aligned.
#[inline(always)]
fn as_f32_slice(bytes: &[u8]) -> Option<&[f32]> {
    // SAFETY: f32 has no invalid bit patterns.
    let (head, body, tail) = unsafe { bytes.align_to::<f32>() };
    (head.is_empty() && tail.is_empty()).then_some(body)
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::*;
    use std::arch::aarch64::*;

    /// Dot products of `q` against four key rows simultaneously.
    #[inline(always)]
    pub(super) fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
        let n = q.len();
        let (k0, k1, k2, k3) = (&k[0][..n], &k[1][..n], &k[2][..n], &k[3][..n]);
        let whole = n & !7;
        // SAFETY: aarch64 has NEON and all slices have length `n`.
        let mut s = unsafe {
            let (mut a0, mut b0) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut a1, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut a2, mut b2) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut a3, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let qp = q.as_ptr();
            let (p0, p1, p2, p3) = (k0.as_ptr(), k1.as_ptr(), k2.as_ptr(), k3.as_ptr());
            let mut i = 0;
            while i < whole {
                let qa = vld1q_f32(qp.add(i));
                let qb = vld1q_f32(qp.add(i + 4));
                a0 = vfmaq_f32(a0, qa, vld1q_f32(p0.add(i)));
                a1 = vfmaq_f32(a1, qa, vld1q_f32(p1.add(i)));
                a2 = vfmaq_f32(a2, qa, vld1q_f32(p2.add(i)));
                a3 = vfmaq_f32(a3, qa, vld1q_f32(p3.add(i)));
                b0 = vfmaq_f32(b0, qb, vld1q_f32(p0.add(i + 4)));
                b1 = vfmaq_f32(b1, qb, vld1q_f32(p1.add(i + 4)));
                b2 = vfmaq_f32(b2, qb, vld1q_f32(p2.add(i + 4)));
                b3 = vfmaq_f32(b3, qb, vld1q_f32(p3.add(i + 4)));
                i += 8;
            }
            [
                vaddvq_f32(vaddq_f32(a0, b0)),
                vaddvq_f32(vaddq_f32(a1, b1)),
                vaddvq_f32(vaddq_f32(a2, b2)),
                vaddvq_f32(vaddq_f32(a3, b3)),
            ]
        };
        for i in whole..n {
            s[0] = q[i].mul_add(k0[i], s[0]);
            s[1] = q[i].mul_add(k1[i], s[1]);
            s[2] = q[i].mul_add(k2[i], s[2]);
            s[3] = q[i].mul_add(k3[i], s[3]);
        }
        s
    }

    /// Accumulates four weighted value rows into `out`.
    #[inline(always)]
    pub(super) fn accum4(out: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
        let n = out.len();
        let (v0, v1, v2, v3) = (&v[0][..n], &v[1][..n], &v[2][..n], &v[3][..n]);
        let whole = n & !7;
        // SAFETY: aarch64 has NEON and all slices have length `n`.
        unsafe {
            let (s0, s1) = (vdupq_n_f32(p[0]), vdupq_n_f32(p[1]));
            let (s2, s3) = (vdupq_n_f32(p[2]), vdupq_n_f32(p[3]));
            let op = out.as_mut_ptr();
            let (p0, p1, p2, p3) = (v0.as_ptr(), v1.as_ptr(), v2.as_ptr(), v3.as_ptr());
            let mut i = 0;
            while i < whole {
                let mut oa = vld1q_f32(op.add(i));
                let mut ob = vld1q_f32(op.add(i + 4));
                oa = vfmaq_f32(oa, s0, vld1q_f32(p0.add(i)));
                ob = vfmaq_f32(ob, s0, vld1q_f32(p0.add(i + 4)));
                oa = vfmaq_f32(oa, s1, vld1q_f32(p1.add(i)));
                ob = vfmaq_f32(ob, s1, vld1q_f32(p1.add(i + 4)));
                oa = vfmaq_f32(oa, s2, vld1q_f32(p2.add(i)));
                ob = vfmaq_f32(ob, s2, vld1q_f32(p2.add(i + 4)));
                oa = vfmaq_f32(oa, s3, vld1q_f32(p3.add(i)));
                ob = vfmaq_f32(ob, s3, vld1q_f32(p3.add(i + 4)));
                vst1q_f32(op.add(i), oa);
                vst1q_f32(op.add(i + 4), ob);
                i += 8;
            }
        }
        for i in whole..n {
            let ab = v0[i].mul_add(p[0], v1[i] * p[1]);
            let cd = v2[i].mul_add(p[2], v3[i] * p[3]);
            out[i] += ab + cd;
        }
    }

    /// Vectorized NEON `exp(x)` for `x <= 0`.
    #[inline(always)]
    unsafe fn exp_neon(x: float32x4_t) -> float32x4_t {
        // SAFETY: aarch64 always supports NEON.
        unsafe {
            let x = vmaxq_f32(x, vdupq_n_f32(EXP_MIN));
            let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(LOG2E)));
            let r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(LN2_HI)), n, vdupq_n_f32(LN2_LO));
            let p = vfmaq_f32(vdupq_n_f32(EXP_C5), r, vdupq_n_f32(EXP_C6));
            let p = vfmaq_f32(vdupq_n_f32(EXP_C4), r, p);
            let p = vfmaq_f32(vdupq_n_f32(EXP_C3), r, p);
            let p = vfmaq_f32(vdupq_n_f32(EXP_C2), r, p);
            let p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), vmulq_f32(r, r), p);
            let ki = vshlq_n_s32::<23>(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)));
            vmulq_f32(p, vreinterpretq_f32_s32(ki))
        }
    }

    /// NEON in-place softmax over `scores`.
    pub(super) fn normalize_scores(scores: &mut [f32]) {
        let n = scores.len();
        let whole = n & !3;
        let sp = scores.as_mut_ptr();
        // SAFETY: `scores` holds `n` floats and aarch64 supports NEON.
        let top = unsafe {
            let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i < whole {
                mv = vmaxq_f32(mv, vld1q_f32(sp.add(i)));
                i += 4;
            }
            let mut m = vmaxvq_f32(mv);
            for s in &scores[whole..n] {
                m = m.max(*s);
            }
            m
        };
        // SAFETY: `scores` holds `n` floats and aarch64 supports NEON.
        let total = unsafe {
            let tv = vdupq_n_f32(top);
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0;
            while i < whole {
                let e = exp_neon(vsubq_f32(vld1q_f32(sp.add(i)), tv));
                vst1q_f32(sp.add(i), e);
                acc = vaddq_f32(acc, e);
                i += 4;
            }
            let mut sum = vaddvq_f32(acc);
            for s in &mut scores[whole..n] {
                *s = (*s - top).exp();
                sum += *s;
            }
            sum
        };
        let inv = 1.0 / total;
        // SAFETY: `scores` holds `n` floats and aarch64 supports NEON.
        unsafe {
            let iv = vdupq_n_f32(inv);
            let mut i = 0;
            while i < whole {
                vst1q_f32(sp.add(i), vmulq_f32(vld1q_f32(sp.add(i)), iv));
                i += 4;
            }
        }
        for s in &mut scores[whole..n] {
            *s *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use arch::hsum256;

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::*;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum X86Attn {
        Avx512,
        Avx2,
        Base,
    }

    fn level() -> X86Attn {
        static LEVEL: OnceLock<X86Attn> = OnceLock::new();
        *LEVEL.get_or_init(|| {
            if is_x86_feature_detected!("avx512f") {
                X86Attn::Avx512
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                X86Attn::Avx2
            } else {
                X86Attn::Base
            }
        })
    }

    #[inline(always)]
    pub(crate) unsafe fn hsum256(v: __m256) -> f32 {
        // SAFETY: caller enables AVX2.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps::<1>(v);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
        }
    }

    macro_rules! x86_tier {
        ($dot:ident, $acc:ident, $feat:literal, $w:expr, $zero:ident, $set1:ident, $load:ident, $store:ident, $fmadd:ident, $add:ident, $hsum:ident) => {
            #[target_feature(enable = $feat)]
            unsafe fn $dot(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
                let n = q.len();
                let (k0, k1, k2, k3) = (&k[0][..n], &k[1][..n], &k[2][..n], &k[3][..n]);
                let step2 = $w * 2;
                let whole2 = n - (n % step2);
                let whole1 = n - (n % $w);
                // SAFETY: target feature enabled and all slices hold `n`.
                let mut s = unsafe {
                    let z = $zero();
                    let (mut a0, mut b0) = (z, z);
                    let (mut a1, mut b1) = (z, z);
                    let (mut a2, mut b2) = (z, z);
                    let (mut a3, mut b3) = (z, z);
                    let qp = q.as_ptr();
                    let (p0, p1, p2, p3) = (k0.as_ptr(), k1.as_ptr(), k2.as_ptr(), k3.as_ptr());
                    let mut i = 0;
                    while i < whole2 {
                        let qa = $load(qp.add(i));
                        let qb = $load(qp.add(i + $w));
                        a0 = $fmadd(qa, $load(p0.add(i)), a0);
                        a1 = $fmadd(qa, $load(p1.add(i)), a1);
                        a2 = $fmadd(qa, $load(p2.add(i)), a2);
                        a3 = $fmadd(qa, $load(p3.add(i)), a3);
                        b0 = $fmadd(qb, $load(p0.add(i + $w)), b0);
                        b1 = $fmadd(qb, $load(p1.add(i + $w)), b1);
                        b2 = $fmadd(qb, $load(p2.add(i + $w)), b2);
                        b3 = $fmadd(qb, $load(p3.add(i + $w)), b3);
                        i += step2;
                    }
                    if i < whole1 {
                        let qa = $load(qp.add(i));
                        a0 = $fmadd(qa, $load(p0.add(i)), a0);
                        a1 = $fmadd(qa, $load(p1.add(i)), a1);
                        a2 = $fmadd(qa, $load(p2.add(i)), a2);
                        a3 = $fmadd(qa, $load(p3.add(i)), a3);
                    }
                    [
                        $hsum($add(a0, b0)),
                        $hsum($add(a1, b1)),
                        $hsum($add(a2, b2)),
                        $hsum($add(a3, b3)),
                    ]
                };
                for i in whole1..n {
                    s[0] = q[i].mul_add(k0[i], s[0]);
                    s[1] = q[i].mul_add(k1[i], s[1]);
                    s[2] = q[i].mul_add(k2[i], s[2]);
                    s[3] = q[i].mul_add(k3[i], s[3]);
                }
                s
            }

            #[target_feature(enable = $feat)]
            unsafe fn $acc(out: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
                let n = out.len();
                let (v0, v1, v2, v3) = (&v[0][..n], &v[1][..n], &v[2][..n], &v[3][..n]);
                let step2 = $w * 2;
                let whole2 = n - (n % step2);
                let whole1 = n - (n % $w);
                // SAFETY: target feature enabled and all slices hold `n`.
                unsafe {
                    let (s0, s1) = ($set1(p[0]), $set1(p[1]));
                    let (s2, s3) = ($set1(p[2]), $set1(p[3]));
                    let op = out.as_mut_ptr();
                    let (p0, p1, p2, p3) = (v0.as_ptr(), v1.as_ptr(), v2.as_ptr(), v3.as_ptr());
                    let mut i = 0;
                    while i < whole2 {
                        let mut oa = $load(op.add(i));
                        let mut ob = $load(op.add(i + $w));
                        oa = $fmadd(s0, $load(p0.add(i)), oa);
                        ob = $fmadd(s0, $load(p0.add(i + $w)), ob);
                        oa = $fmadd(s1, $load(p1.add(i)), oa);
                        ob = $fmadd(s1, $load(p1.add(i + $w)), ob);
                        oa = $fmadd(s2, $load(p2.add(i)), oa);
                        ob = $fmadd(s2, $load(p2.add(i + $w)), ob);
                        oa = $fmadd(s3, $load(p3.add(i)), oa);
                        ob = $fmadd(s3, $load(p3.add(i + $w)), ob);
                        $store(op.add(i), oa);
                        $store(op.add(i + $w), ob);
                        i += step2;
                    }
                    if i < whole1 {
                        let mut oa = $load(op.add(i));
                        oa = $fmadd(s0, $load(p0.add(i)), oa);
                        oa = $fmadd(s1, $load(p1.add(i)), oa);
                        oa = $fmadd(s2, $load(p2.add(i)), oa);
                        oa = $fmadd(s3, $load(p3.add(i)), oa);
                        $store(op.add(i), oa);
                    }
                }
                for i in whole1..n {
                    let ab = v0[i].mul_add(p[0], v1[i] * p[1]);
                    let cd = v2[i].mul_add(p[2], v3[i] * p[3]);
                    out[i] += ab + cd;
                }
            }
        };
    }

    x86_tier!(
        dot4_avx512,
        accum4_avx512,
        "avx512f",
        16,
        _mm512_setzero_ps,
        _mm512_set1_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_fmadd_ps,
        _mm512_add_ps,
        _mm512_reduce_add_ps
    );
    x86_tier!(
        dot4_avx2,
        accum4_avx2,
        "avx2,fma",
        8,
        _mm256_setzero_ps,
        _mm256_set1_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_fmadd_ps,
        _mm256_add_ps,
        hsum256
    );

    #[inline(always)]
    unsafe fn exp_avx2(x: __m256) -> __m256 {
        // SAFETY: caller enables AVX2+FMA.
        unsafe {
            let x = _mm256_max_ps(x, _mm256_set1_ps(EXP_MIN));
            let n = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, _mm256_set1_ps(LOG2E)));
            let r = _mm256_fnmadd_ps(
                n,
                _mm256_set1_ps(LN2_LO),
                _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), x),
            );
            let p = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C6), _mm256_set1_ps(EXP_C5));
            let p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(EXP_C4));
            let p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(EXP_C3));
            let p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(EXP_C2));
            let p = _mm256_fmadd_ps(
                _mm256_mul_ps(r, r),
                p,
                _mm256_add_ps(r, _mm256_set1_ps(1.0)),
            );
            let ki = _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvtps_epi32(n),
                _mm256_set1_epi32(127),
            ));
            _mm256_mul_ps(p, _mm256_castsi256_ps(ki))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn normalize_avx2(scores: &mut [f32]) {
        let n = scores.len();
        let whole = n & !7;
        let sp = scores.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled and `scores` holds `n` floats.
        let top = unsafe {
            let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i < whole {
                mv = _mm256_max_ps(mv, _mm256_loadu_ps(sp.add(i)));
                i += 8;
            }
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
            let mut m = lanes.into_iter().fold(f32::NEG_INFINITY, f32::max);
            for s in &scores[whole..n] {
                m = m.max(*s);
            }
            m
        };
        // SAFETY: AVX2+FMA enabled and `scores` holds `n` floats.
        let total = unsafe {
            let tv = _mm256_set1_ps(top);
            let mut acc = _mm256_setzero_ps();
            let mut i = 0;
            while i < whole {
                let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), tv));
                _mm256_storeu_ps(sp.add(i), e);
                acc = _mm256_add_ps(acc, e);
                i += 8;
            }
            let mut sum = hsum256(acc);
            for s in &mut scores[whole..n] {
                *s = (*s - top).exp();
                sum += *s;
            }
            sum
        };
        let inv = 1.0 / total;
        // SAFETY: AVX2+FMA enabled and `scores` holds `n` floats.
        unsafe {
            let iv = _mm256_set1_ps(inv);
            let mut i = 0;
            while i < whole {
                _mm256_storeu_ps(sp.add(i), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), iv));
                i += 8;
            }
        }
        for s in &mut scores[whole..n] {
            *s *= inv;
        }
    }

    /// Dot products of `q` against four key rows simultaneously.
    #[inline(always)]
    pub(super) fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
        match level() {
            // SAFETY: AVX-512F detected above.
            X86Attn::Avx512 => unsafe { dot4_avx512(q, k) },
            // SAFETY: AVX2+FMA detected above.
            X86Attn::Avx2 => unsafe { dot4_avx2(q, k) },
            X86Attn::Base => super::dot4_scalar(q, k),
        }
    }

    /// Accumulates four weighted value rows into `out`.
    #[inline(always)]
    pub(super) fn accum4(out: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
        match level() {
            // SAFETY: AVX-512F detected above.
            X86Attn::Avx512 => unsafe { accum4_avx512(out, p, v) },
            // SAFETY: AVX2+FMA detected above.
            X86Attn::Avx2 => unsafe { accum4_avx2(out, p, v) },
            X86Attn::Base => super::accum4_scalar(out, p, v),
        }
    }

    /// Vectorized in-place softmax over `scores`.
    #[inline(always)]
    pub(super) fn normalize_scores(scores: &mut [f32]) {
        match level() {
            // SAFETY: AVX-512F implies AVX2+FMA on x86_64.
            X86Attn::Avx512 | X86Attn::Avx2 => unsafe { normalize_avx2(scores) },
            X86Attn::Base => super::normalize_scalar(scores),
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod arch {
    #[inline(always)]
    pub(super) fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
        super::dot4_scalar(q, k)
    }

    #[inline(always)]
    pub(super) fn accum4(out: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
        super::accum4_scalar(out, p, v);
    }

    #[inline(always)]
    pub(super) fn normalize_scores(scores: &mut [f32]) {
        super::normalize_scalar(scores);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot4_scalar(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    let (k0, k1, k2, k3) = (&k[0][..n], &k[1][..n], &k[2][..n], &k[3][..n]);
    let mut s = [0.0f32; 4];
    for i in 0..n {
        let qv = q[i];
        s[0] = qv.mul_add(k0[i], s[0]);
        s[1] = qv.mul_add(k1[i], s[1]);
        s[2] = qv.mul_add(k2[i], s[2]);
        s[3] = qv.mul_add(k3[i], s[3]);
    }
    s
}

#[cfg(not(target_arch = "aarch64"))]
fn accum4_scalar(out: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
    let n = out.len();
    let (v0, v1, v2, v3) = (&v[0][..n], &v[1][..n], &v[2][..n], &v[3][..n]);
    for i in 0..n {
        let ab = v0[i].mul_add(p[0], v1[i] * p[1]);
        let cd = v2[i].mul_add(p[2], v3[i] * p[3]);
        out[i] += ab + cd;
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn normalize_scalar(scores: &mut [f32]) {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - top).exp();
        total += *s;
    }
    let inv = 1.0 / total;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

/// Fills `keys` with listed ids in `from..to`.
fn fill_listed(ids: &[u8], a: &Query, out: &mut Vec<usize>) {
    out.clear();
    for i in 0..a.picks {
        let at = (a.list_at + i) * 4;
        let j = u32::from_le_bytes([ids[at], ids[at + 1], ids[at + 2], ids[at + 3]]) as usize;
        if (a.from..a.to).contains(&j) {
            out.push(j);
        }
    }
}

/// Fast aligned attention over contiguous `from..to` keys.
fn attend_contiguous(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    a: &Query,
    scores: &mut Vec<f32>,
) {
    let (width, stride, scale) = (a.width, a.stride, a.scale);
    let n = a.to.saturating_sub(a.from);
    out.fill(0.0);
    if n == 0 {
        return;
    }
    scores.clear();
    scores.reserve(n);
    let level = Level::best();
    let mut j = a.from;
    while j + 4 <= a.to {
        let b0 = a.k_at + j * stride;
        let d = arch::dot4(
            q,
            [
                &k[b0..b0 + width],
                &k[b0 + stride..b0 + stride + width],
                &k[b0 + 2 * stride..b0 + 2 * stride + width],
                &k[b0 + 3 * stride..b0 + 3 * stride + width],
            ],
        );
        scores.extend_from_slice(&[d[0] * scale, d[1] * scale, d[2] * scale, d[3] * scale]);
        j += 4;
    }
    while j < a.to {
        let b0 = a.k_at + j * stride;
        scores.push(dot_at(level, q, &k[b0..b0 + width]) * scale);
        j += 1;
    }
    arch::normalize_scores(scores);
    let mut i = 0;
    while i + 4 <= n {
        let b0 = a.v_at + (a.from + i) * stride;
        arch::accum4(
            out,
            [scores[i], scores[i + 1], scores[i + 2], scores[i + 3]],
            [
                &v[b0..b0 + width],
                &v[b0 + stride..b0 + stride + width],
                &v[b0 + 2 * stride..b0 + 2 * stride + width],
                &v[b0 + 3 * stride..b0 + 3 * stride + width],
            ],
        );
        i += 4;
    }
    while i < n {
        let b0 = a.v_at + (a.from + i) * stride;
        mix_at(level, out, &v[b0..b0 + width], 1.0, scores[i]);
        i += 1;
    }
}

/// Fast aligned attention over listed key indices.
fn attend_listed(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    a: &Query,
    keys: &[usize],
    scores: &mut Vec<f32>,
) {
    let (width, stride, scale) = (a.width, a.stride, a.scale);
    out.fill(0.0);
    if keys.is_empty() {
        return;
    }
    scores.clear();
    scores.reserve(keys.len());
    let level = Level::best();
    let (kc, kr) = keys.as_chunks::<4>();
    for &[j0, j1, j2, j3] in kc {
        let d = arch::dot4(
            q,
            [
                &k[a.k_at + j0 * stride..a.k_at + j0 * stride + width],
                &k[a.k_at + j1 * stride..a.k_at + j1 * stride + width],
                &k[a.k_at + j2 * stride..a.k_at + j2 * stride + width],
                &k[a.k_at + j3 * stride..a.k_at + j3 * stride + width],
            ],
        );
        scores.extend_from_slice(&[d[0] * scale, d[1] * scale, d[2] * scale, d[3] * scale]);
    }
    for &j in kr {
        let b0 = a.k_at + j * stride;
        scores.push(dot_at(level, q, &k[b0..b0 + width]) * scale);
    }
    arch::normalize_scores(scores);
    for (i, &[j0, j1, j2, j3]) in kc.iter().enumerate() {
        let s = i * 4;
        arch::accum4(
            out,
            [scores[s], scores[s + 1], scores[s + 2], scores[s + 3]],
            [
                &v[a.v_at + j0 * stride..a.v_at + j0 * stride + width],
                &v[a.v_at + j1 * stride..a.v_at + j1 * stride + width],
                &v[a.v_at + j2 * stride..a.v_at + j2 * stride + width],
                &v[a.v_at + j3 * stride..a.v_at + j3 * stride + width],
            ],
        );
    }
    for (k_off, &j) in kr.iter().enumerate() {
        let b0 = a.v_at + j * stride;
        mix_at(
            level,
            out,
            &v[b0..b0 + width],
            1.0,
            scores[kc.len() * 4 + k_off],
        );
    }
}

/// Runs aligned contiguous or listed attention into `dst`.
#[allow(
    clippy::too_many_arguments,
    reason = "forwards aligned attention buffers"
)]
fn attend_aligned(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dst: &mut [f32],
    ids: &[u8],
    a: &Query,
    keys: &mut Vec<usize>,
    scores: &mut Vec<f32>,
) {
    if a.picks == 0 {
        attend_contiguous(q, k, v, dst, a, scores);
    } else {
        fill_listed(ids, a, keys);
        attend_listed(q, k, v, dst, a, keys, scores);
    }
}

/// Scores, their softmax, then the weighted value rows, into `out`.
pub fn attend_f32(b: Rows, a: &Query) {
    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let Scratch {
            keys,
            scores,
            q: q_buf,
            row,
            sum,
        } = &mut *sc;
        let width = a.width;
        let q = f32_row(b.q, a.q_at, width, q_buf);
        if let (Some(k), Some(v)) = (as_f32_slice(b.k), as_f32_slice(b.v)) {
            let out_bytes = &mut b.out[a.out_at * 4..(a.out_at + width) * 4];
            // SAFETY: f32 has no invalid bit patterns.
            let (head, out_body, _) = unsafe { out_bytes.align_to_mut::<f32>() };
            if head.is_empty() && out_body.len() == width {
                attend_aligned(q, k, v, out_body, b.ids, a, keys, scores);
                return;
            }
            sum.resize(width, 0.0);
            attend_aligned(q, k, v, sum, b.ids, a, keys, scores);
            for (c, x) in sum.iter().enumerate() {
                st_f32(b.out, a.out_at + c, *x);
            }
            return;
        }
        // Unaligned fallback for arbitrary byte slices.
        let level = Level::best();
        keys.clear();
        if a.picks == 0 {
            keys.extend(a.from..a.to);
        } else {
            fill_listed(b.ids, a, keys);
        }
        scores.clear();
        scores.reserve(keys.len());
        for &j in keys.iter() {
            let k = f32_row(b.k, a.k_at + j * a.stride, width, row);
            scores.push(dot_at(level, q, k) * a.scale);
        }
        sum.clear();
        sum.resize(width, 0.0);
        if !scores.is_empty() {
            arch::normalize_scores(scores);
            for (i, (&j, &p)) in keys.iter().zip(scores.iter()).enumerate() {
                let v = f32_row(b.v, a.v_at + j * a.stride, width, row);
                mix_at(level, sum, v, if i == 0 { 0.0 } else { 1.0 }, p);
            }
        }
        for (c, x) in sum.iter().enumerate() {
            st_f32(b.out, a.out_at + c, *x);
        }
    });
}
