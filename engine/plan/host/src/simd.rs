//! Inner loops per instruction set, picked at run time.

use std::sync::OnceLock;

/// The widest instruction set this CPU runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// The target's own baseline.
    Base,
    /// ARM64 NEON with fused multiply-add.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// x86 AVX2 with fused multiply-add.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// x86 AVX-512.
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Level {
    /// Every level this CPU runs, the best last.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn all() -> Vec<Level> {
        let fma = is_x86_feature_detected!("fma");
        let mut out = vec![Level::Base];
        if fma && is_x86_feature_detected!("avx2") {
            out.push(Level::Avx2);
        }
        if fma && is_x86_feature_detected!("avx512f") {
            out.push(Level::Avx512);
        }
        out
    }

    /// Every level this CPU runs: baseline and NEON.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn all() -> Vec<Level> {
        vec![Level::Base, Level::Neon]
    }

    /// Every level this CPU runs: its baseline.
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) fn all() -> Vec<Level> {
        vec![Level::Base]
    }

    /// The best level, found once.
    pub(crate) fn best() -> Level {
        static BEST: OnceLock<Level> = OnceLock::new();
        *BEST.get_or_init(|| *Level::all().last().expect("the baseline"))
    }
}

/// Fused only where the instruction set fuses in one step.
const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

/// `a + x * y` lane by lane.
#[inline(always)]
fn madd<const L: usize, const F: bool>(a: [f32; L], x: [f32; L], y: [f32; L]) -> [f32; L] {
    std::array::from_fn(|l| match F {
        true => x[l].mul_add(y[l], a[l]),
        false => a[l] + x[l] * y[l],
    })
}

/// The sum of `a` times `b`, in `N` running sums.
#[inline(always)]
fn dot_in<const N: usize, const F: bool>(a: &[f32], b: &[f32]) -> f32 {
    let whole = a.len() / N * N;
    let (xs, _) = a[..whole].as_chunks::<N>();
    let (ys, _) = b[..whole].as_chunks::<N>();
    let mut acc = [0.0f32; N];
    for (x, y) in xs.iter().zip(ys) {
        acc = madd::<N, F>(acc, *x, *y);
    }
    let mut sum = acc.iter().sum::<f32>();
    for i in whole..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// `out * keep + p * b`. A zero `keep` drops `out`.
#[inline(always)]
fn mix_in<const F: bool>(out: &mut [f32], b: &[f32], keep: f32, p: f32) {
    if keep == 0.0 {
        out.iter_mut().zip(b).for_each(|(o, x)| *o = p * x);
        return;
    }
    for (o, x) in out.iter_mut().zip(b) {
        *o = match F {
            true => x.mul_add(p, *o * keep),
            false => *o * keep + p * x,
        };
    }
}

/// Rows of `x` by rows of `w`, in `L` lanes.
#[inline(always)]
fn tile_in<const R: usize, const C: usize, const L: usize, const F: bool>(
    x: [&[f32]; R],
    w: [&[f32]; C],
) -> [[f32; C]; R] {
    let len = w[0].len();
    let steps = len / L;
    let xs = x.map(|r| &r[..steps * L].as_chunks::<L>().0[..steps]);
    let ws = w.map(|r| &r[..steps * L].as_chunks::<L>().0[..steps]);
    // Each load feeds `C` or `R` products.
    let mut acc = [[[0.0f32; L]; C]; R];
    for i in 0..steps {
        let wv: [[f32; L]; C] = std::array::from_fn(|c| ws[c][i]);
        for r in 0..R {
            let xv = xs[r][i];
            for c in 0..C {
                acc[r][c] = madd::<L, F>(acc[r][c], xv, wv[c]);
            }
        }
    }
    let mut out = [[0.0f32; C]; R];
    for r in 0..R {
        for c in 0..C {
            out[r][c] = acc[r][c].iter().sum::<f32>();
            for i in steps * L..len {
                out[r][c] += x[r][i] * w[c][i];
            }
        }
    }
    out
}

/// Four columns as two passes of two, for 16 registers.
#[inline(always)]
fn halves<const R: usize, const L: usize, const F: bool>(
    x: [&[f32]; R],
    w: [&[f32]; 4],
) -> [[f32; 4]; R] {
    let a = tile_in::<R, 2, L, F>(x, [w[0], w[1]]);
    let b = tile_in::<R, 2, L, F>(x, [w[2], w[3]]);
    std::array::from_fn(|r| [a[r][0], a[r][1], b[r][0], b[r][1]])
}

/// One x86 vector width's loops, in its own intrinsics.
#[cfg(target_arch = "x86_64")]
macro_rules! level {
    (
        $name:ident, $feature:literal, $vec:ident, $lanes:literal, $group:literal,
        $zero:ident, $load:ident, $fma:ident, $store:ident, $set1:ident
    ) => {
        mod $name {
            use std::arch::x86_64::*;

            const L: usize = $lanes;

            #[target_feature(enable = $feature)]
            unsafe fn sum(v: $vec) -> f32 {
                let mut lanes = [0.0f32; L];
                // SAFETY: `lanes` holds one vector.
                unsafe { $store(lanes.as_mut_ptr(), v) };
                lanes.iter().sum()
            }

            /// Two running vectors, then the tail one at a time.
            #[target_feature(enable = $feature)]
            pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
                let n = a.len().min(b.len());
                let steps = n / (2 * L);
                let (mut s0, mut s1) = ($zero(), $zero());
                for i in 0..steps {
                    let o = i * 2 * L;
                    // SAFETY: `o + 2 L` is at most `n`.
                    unsafe {
                        let (pa, pb) = (a.as_ptr().add(o), b.as_ptr().add(o));
                        s0 = $fma($load(pa), $load(pb), s0);
                        s1 = $fma($load(pa.add(L)), $load(pb.add(L)), s1);
                    }
                }
                // SAFETY: the features are this function's own.
                let mut total = unsafe { sum(s0) + sum(s1) };
                for i in steps * 2 * L..n {
                    total += a[i] * b[i];
                }
                total
            }

            #[target_feature(enable = $feature)]
            pub unsafe fn fma_row(acc: &mut [f32], x: &[f32], w: &[f32]) {
                let n = acc.len().min(x.len()).min(w.len());
                let steps = n / L;
                for i in 0..steps {
                    let o = i * L;
                    // SAFETY: `o + L <= n`.
                    unsafe {
                        let a = $load(acc.as_ptr().add(o));
                        let xv = $load(x.as_ptr().add(o));
                        let wv = $load(w.as_ptr().add(o));
                        $store(acc.as_mut_ptr().add(o), $fma(xv, wv, a));
                    }
                }
                for i in steps * L..n {
                    acc[i] = x[i].mul_add(w[i], acc[i]);
                }
            }

            #[target_feature(enable = $feature)]
            pub unsafe fn mix(out: &mut [f32], b: &[f32], keep: f32, p: f32) {
                super::mix_in::<true>(out, b, keep, p)
            }

            /// Vectors per row in a pass, and their columns.
            const V: usize = 2;
            const PASS: usize = V * L;

            /// Rows of `x` times packed `w` from `col`.
            #[target_feature(enable = $feature)]
            unsafe fn rows<const R: usize>(
                x: [&[f32]; R],
                packed: &[f32],
                (col, acc): (usize, &mut [[f32; super::WIDE]]),
            ) {
                let k = packed.len() / super::WIDE;
                let mut held = [[$zero(); V]; R];
                let mut wv = [$zero(); V];
                // SAFETY: `panel` checks every length used here.
                unsafe {
                    for r in 0..R {
                        for v in 0..V {
                            held[r][v] = $load(acc[r].as_ptr().add(col + v * L));
                        }
                    }
                    for kk in 0..k {
                        let p = packed.as_ptr().add(kk * super::WIDE + col);
                        for v in 0..V {
                            wv[v] = $load(p.add(v * L));
                        }
                        for r in 0..R {
                            let b = $set1(*x[r].get_unchecked(kk));
                            for v in 0..V {
                                held[r][v] = $fma(b, wv[v], held[r][v]);
                            }
                        }
                    }
                    for r in 0..R {
                        for v in 0..V {
                            $store(acc[r].as_mut_ptr().add(col + v * L), held[r][v]);
                        }
                    }
                }
            }

            /// Every row of `x` times packed `w`, up to `cols`.
            #[target_feature(enable = $feature)]
            pub unsafe fn panel_cols(
                x: &[&[f32]],
                packed: &[f32],
                acc: &mut [[f32; super::WIDE]],
                cols: usize,
            ) {
                let k = packed.len() / super::WIDE;
                let cols = cols.min(super::WIDE);
                assert!(x.iter().all(|r| r.len() == k), "rows of one length");
                assert_eq!(acc.len(), x.len(), "a sum row per row");
                for (col, first) in (0..cols)
                    .step_by(PASS)
                    .flat_map(|c| (0..x.len()).step_by($group).map(move |f| (c, f)))
                {
                    let row = |r: usize| x[first + r];
                    let acc = (col, &mut acc[first..]);
                    // SAFETY: the features are this function's own.
                    unsafe {
                        match (x.len() - first).min($group) {
                            1 => rows::<1>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            2 => rows::<2>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            3 => rows::<3>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            4 => rows::<4>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            5 => rows::<5>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            6 => rows::<6>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            7 => rows::<7>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            8 => rows::<8>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            9 => rows::<9>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                            10 => {
                                rows::<10>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1))
                            }
                            11 => {
                                rows::<11>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1))
                            }
                            _ => rows::<12>(std::array::from_fn(row), packed, (acc.0, &mut *acc.1)),
                        }
                    }
                }
            }

            /// Every row of `x` times packed `w`, in groups.
            #[target_feature(enable = $feature)]
            pub unsafe fn panel(x: &[&[f32]], packed: &[f32], acc: &mut [[f32; super::WIDE]]) {
                // SAFETY: the features are this function's own.
                unsafe { panel_cols(x, packed, acc, super::WIDE) }
            }
        }
    };
}

/// All four columns at once, for 32 registers.
#[inline(always)]
fn whole<const R: usize, const L: usize, const F: bool>(
    x: [&[f32]; R],
    w: [&[f32]; 4],
) -> [[f32; 4]; R] {
    tile_in::<R, 4, L, F>(x, w)
}

// AVX2 holds 6 rows of two vectors, AVX-512 holds 12.
#[cfg(target_arch = "x86_64")]
level!(
    avx2,
    "avx2,fma",
    __m256,
    8,
    6,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_fmadd_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps
);
#[cfg(target_arch = "x86_64")]
level!(
    avx512,
    "avx512f,fma",
    __m512,
    16,
    12,
    _mm512_setzero_ps,
    _mm512_loadu_ps,
    _mm512_fmadd_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps
);

/// Four-accumulator NEON FMA dot product for aarch64.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    let (mut s0, mut s1, mut s2, mut s3) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    // SAFETY: `i + 16 <= n` bounds every load.
    unsafe {
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
    }
    let mut sum = vaddvq_f32(s0);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// The sum of `a` times `b` at `level`.
pub(crate) fn dot_at(level: Level, a: &[f32], b: &[f32]) -> f32 {
    match level {
        // SAFETY: `Level::all` found the features.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { avx2::dot(a, b) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { avx512::dot(a, b) },
        // SAFETY: aarch64 always has NEON.
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { dot_neon(a, b) },
        _ => dot_in::<16, FUSED>(a, b),
    }
}

/// `out * keep + p * b` into `out` at `level`.
pub(crate) fn mix_at(level: Level, out: &mut [f32], b: &[f32], keep: f32, p: f32) {
    match level {
        // SAFETY: `Level::all` found the features.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { avx2::mix(out, b, keep, p) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { avx512::mix(out, b, keep, p) },
        _ => mix_in::<FUSED>(out, b, keep, p),
    }
}

/// `acc[i] += x[i] * w[i]` at `level`.
pub(crate) fn fma_row_at(level: Level, acc: &mut [f32], x: &[f32], w: &[f32]) {
    let n = acc.len().min(x.len()).min(w.len());
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon {
        use std::arch::aarch64::*;
        let steps = n / 4;
        // SAFETY: aarch64 has NEON and `o + 4 <= n`.
        unsafe {
            for i in 0..steps {
                let o = i * 4;
                let a = vld1q_f32(acc.as_ptr().add(o));
                let xv = vld1q_f32(x.as_ptr().add(o));
                let wv = vld1q_f32(w.as_ptr().add(o));
                vst1q_f32(acc.as_mut_ptr().add(o), vfmaq_f32(a, xv, wv));
            }
        }
        for i in steps * 4..n {
            acc[i] = x[i].mul_add(w[i], acc[i]);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match level {
        // SAFETY: `Level::all` found the features.
        Level::Avx512 => return unsafe { avx512::fma_row(acc, x, w) },
        Level::Avx2 => return unsafe { avx2::fma_row(acc, x, w) },
        _ => {}
    }
    for i in 0..n {
        acc[i] = x[i].mul_add(w[i], acc[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn exp_neon(
    z: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: aarch64 always has NEON.
    unsafe {
        let k = vrndnq_f32(vmulq_f32(z, vdupq_n_f32(std::f32::consts::LOG2_E)));
        let f = vfmsq_f32(
            vfmsq_f32(z, k, vdupq_n_f32(0.693_145_75)),
            k,
            vdupq_n_f32(1.428_606_8e-6),
        );
        let one = vdupq_n_f32(1.0);
        let mut q = vfmaq_f32(vdupq_n_f32(0.008_333_334), vdupq_n_f32(0.001_388_888_9), f);
        q = vfmaq_f32(vdupq_n_f32(0.041_666_668), q, f);
        q = vfmaq_f32(vdupq_n_f32(0.166_666_67), q, f);
        q = vfmaq_f32(vdupq_n_f32(0.5), q, f);
        q = vfmaq_f32(one, q, f);
        q = vfmaq_f32(one, q, f);
        let exp_i = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)));
        vmulq_f32(q, vreinterpretq_f32_s32(exp_i))
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn silu_neon(out: &mut [f32], sigmoid_only: bool) {
    use std::arch::aarch64::*;
    let steps = out.len() / 4;
    // SAFETY: aarch64 has NEON and `i * 4 + 4 <= out.len()`.
    unsafe {
        let (lo, hi, one) = (vdupq_n_f32(-88.0), vdupq_n_f32(88.0), vdupq_n_f32(1.0));
        for i in 0..steps {
            let p = out.as_mut_ptr().add(i * 4);
            let x = vld1q_f32(p);
            let z = vmaxq_f32(vminq_f32(vnegq_f32(x), hi), lo);
            let denom = vaddq_f32(one, exp_neon(z));
            let res = if sigmoid_only {
                vdivq_f32(one, denom)
            } else {
                vdivq_f32(x, denom)
            };
            vst1q_f32(p, res);
        }
    }
    for v in &mut out[steps * 4..] {
        let e = (-*v).clamp(-88.0, 88.0).exp();
        *v = if sigmoid_only { 1.0 } else { *v } / (1.0 + e);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn exp_avx2(z: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        z,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let f = _mm256_fnmadd_ps(
        k,
        _mm256_set1_ps(1.428_606_8e-6),
        _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_145_75), z),
    );
    let one = _mm256_set1_ps(1.0);
    let mut q = _mm256_fmadd_ps(
        _mm256_set1_ps(0.001_388_888_9),
        f,
        _mm256_set1_ps(0.008_333_334),
    );
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.041_666_668));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.166_666_67));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.5));
    q = _mm256_fmadd_ps(q, f, one);
    q = _mm256_fmadd_ps(q, f, one);
    let exp_i = _mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(k),
        _mm256_set1_epi32(127),
    ));
    _mm256_mul_ps(q, _mm256_castsi256_ps(exp_i))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(crate) fn exp_avx512(z: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let k = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_ps(z, _mm512_set1_ps(std::f32::consts::LOG2_E)),
    );
    let f = _mm512_fnmadd_ps(
        k,
        _mm512_set1_ps(1.428_606_8e-6),
        _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693_145_75), z),
    );
    let one = _mm512_set1_ps(1.0);
    let mut q = _mm512_fmadd_ps(
        _mm512_set1_ps(0.001_388_888_9),
        f,
        _mm512_set1_ps(0.008_333_334),
    );
    q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(0.041_666_668));
    q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(0.166_666_67));
    q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(0.5));
    q = _mm512_fmadd_ps(q, f, one);
    q = _mm512_fmadd_ps(q, f, one);
    let exp_i = _mm512_slli_epi32::<23>(_mm512_add_epi32(
        _mm512_cvtps_epi32(k),
        _mm512_set1_epi32(127),
    ));
    _mm512_mul_ps(q, _mm512_castsi512_ps(exp_i))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_avx2(out: &mut [f32], sigmoid_only: bool) {
    use std::arch::x86_64::*;
    let steps = out.len() / 8;
    // SAFETY: AVX2+FMA enabled and `i * 8 + 8 <= out.len()`.
    unsafe {
        let (lo, hi) = (_mm256_set1_ps(-88.0), _mm256_set1_ps(88.0));
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        for i in 0..steps {
            let p = out.as_mut_ptr().add(i * 8);
            let x = _mm256_loadu_ps(p);
            let z = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(zero, x), hi), lo);
            let denom = _mm256_add_ps(one, exp_avx2(z));
            let res = if sigmoid_only {
                _mm256_div_ps(one, denom)
            } else {
                _mm256_div_ps(x, denom)
            };
            _mm256_storeu_ps(p, res);
        }
    }
    for v in &mut out[steps * 8..] {
        let e = (-*v).clamp(-88.0, 88.0).exp();
        *v = if sigmoid_only { 1.0 } else { *v } / (1.0 + e);
    }
}

/// Vectorized SiLU or Sigmoid in place at `level`.
pub(crate) fn silu_at(level: Level, out: &mut [f32], sigmoid_only: bool) {
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon {
        // SAFETY: aarch64 always has NEON.
        return unsafe { silu_neon(out, sigmoid_only) };
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, Level::Avx2 | Level::Avx512) {
        // SAFETY: `Level::all` found AVX2+FMA.
        return unsafe { silu_avx2(out, sigmoid_only) };
    }
    let _ = level;
    for v in out {
        let e = (-*v).exp();
        *v = if sigmoid_only { 1.0 } else { *v } / (1.0 + e);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn softmax_neon(src: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = src.len();
    let steps = n / 4;
    // SAFETY: aarch64 has NEON and `i * 4 + 4 <= n`.
    unsafe {
        let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
        for i in 0..steps {
            mv = vmaxq_f32(mv, vld1q_f32(src.as_ptr().add(i * 4)));
        }
        let mut top = vmaxvq_f32(mv);
        for &v in &src[steps * 4..] {
            top = top.max(v);
        }
        let (top_v, lo, zero) = (vdupq_n_f32(top), vdupq_n_f32(-87.336_5), vdupq_n_f32(0.0));
        let mut sum_v = zero;
        for i in 0..steps {
            let z = vsubq_f32(vld1q_f32(src.as_ptr().add(i * 4)), top_v);
            let e = vbslq_f32(vcgeq_f32(z, lo), exp_neon(vmaxq_f32(z, lo)), zero);
            vst1q_f32(dst.as_mut_ptr().add(i * 4), e);
            sum_v = vaddq_f32(sum_v, e);
        }
        let mut sum = vaddvq_f32(sum_v);
        for i in steps * 4..n {
            let e = (src[i] - top).exp();
            dst[i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let inv_v = vdupq_n_f32(inv);
        for i in 0..steps {
            let p = dst.as_mut_ptr().add(i * 4);
            vst1q_f32(p, vmulq_f32(vld1q_f32(p), inv_v));
        }
        for v in &mut dst[steps * 4..] {
            *v *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let steps = n / 8;
    // SAFETY: AVX2+FMA enabled and `i * 8 + 8 <= n`.
    unsafe {
        let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
        for i in 0..steps {
            mv = _mm256_max_ps(mv, _mm256_loadu_ps(src.as_ptr().add(i * 8)));
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
        let mut top = lanes.into_iter().fold(f32::NEG_INFINITY, f32::max);
        for &v in &src[steps * 8..] {
            top = top.max(v);
        }
        let (top_v, lo, zero) = (
            _mm256_set1_ps(top),
            _mm256_set1_ps(-87.336_5),
            _mm256_setzero_ps(),
        );
        let mut sum_v = zero;
        for i in 0..steps {
            let z = _mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(i * 8)), top_v);
            let ok = _mm256_cmp_ps::<_CMP_GE_OQ>(z, lo);
            let e = _mm256_and_ps(ok, exp_avx2(_mm256_max_ps(z, lo)));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i * 8), e);
            sum_v = _mm256_add_ps(sum_v, e);
        }
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum_v);
        let mut sum: f32 = lanes.iter().sum();
        for i in steps * 8..n {
            let e = (src[i] - top).exp();
            dst[i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let inv_v = _mm256_set1_ps(inv);
        for i in 0..steps {
            let p = dst.as_mut_ptr().add(i * 8);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), inv_v));
        }
        for v in &mut dst[steps * 8..] {
            *v *= inv;
        }
    }
}

/// Vectorized single-row softmax from `src` into `dst`.
pub(crate) fn softmax_row_at(level: Level, src: &[f32], dst: &mut [f32]) {
    if src.is_empty() {
        return;
    }
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon {
        // SAFETY: aarch64 always has NEON.
        return unsafe { softmax_neon(src, dst) };
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, Level::Avx2 | Level::Avx512) {
        // SAFETY: `Level::all` found AVX2+FMA.
        return unsafe { softmax_avx2(src, dst) };
    }
    let _ = level;
    let top = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (&x, d) in src.iter().zip(dst.iter_mut()) {
        let e = (x - top).exp();
        *d = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for d in dst {
        *d *= inv;
    }
}

/// Rows of `x` by four of `w`, into lane 0.
fn quad_base<const R: usize>(x: [&[f32]; R], w: [&[f32]; 4], acc: &mut Lanes) {
    // NEON holds four columns. The x86 baseline holds two.
    let sums = match cfg!(target_arch = "aarch64") {
        true => whole::<R, 4, FUSED>(x, w),
        false => halves::<R, 4, FUSED>(x, w),
    };
    for (r, line) in sums.iter().enumerate() {
        for (c, s) in line.iter().enumerate() {
            acc[r][c][0] += s;
        }
    }
}

/// Rows of `x` by 16 rows of `w`, one span.
pub(crate) fn block_at(x: &[&[f32]], rows: usize, w: &[&[f32]], sums: &mut Block) {
    for first in (0..rows).step_by(4) {
        let row = |r: usize| x[first + r];
        for col in (0..w.len()).step_by(4) {
            let (acc, w) = (
                &mut sums[first / 4][col / 4],
                std::array::from_fn(|c| w[col + c]),
            );
            match rows - first {
                1 => quad_base::<1>(std::array::from_fn(row), w, acc),
                2 => quad_base::<2>(std::array::from_fn(row), w, acc),
                3 => quad_base::<3>(std::array::from_fn(row), w, acc),
                _ => quad_base::<4>(std::array::from_fn(row), w, acc),
            }
        }
    }
}

/// A 4 by 4 block's partial sums, in lanes.
pub(crate) type Lanes = [[[f32; 16]; 4]; 4];

/// A 16 by 16 block's quads.
pub(crate) type Block = [[Lanes; 4]; 4];

/// Each sum of `acc`, its lanes added.
pub(crate) fn reduce(acc: &Lanes) -> [[f32; 4]; 4] {
    acc.map(|line| line.map(|lanes| lanes.iter().sum()))
}

/// Columns in one packed block.
pub(crate) const WIDE: usize = 32;

/// Depth one packed panel holds, so it stays in cache.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PANEL: usize = 128;

/// Rows of `w` as `[depth][WIDE]`, eight at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack(w: &[&[f32]], packed: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = w[0].len();
    assert!(w.len() == WIDE && w.iter().all(|r| r.len() == len) && packed.len() >= len * WIDE);
    let whole = len / 8 * 8;
    for group in 0..WIDE / 8 {
        let rows = &w[group * 8..group * 8 + 8];
        let at = |kk: usize| kk * WIDE + group * 8;
        for kk in (0..whole).step_by(8) {
            // SAFETY: the assert covers every index here.
            unsafe {
                let mut r = [_mm256_setzero_ps(); 8];
                for i in 0..8 {
                    r[i] = _mm256_loadu_ps(rows[i].as_ptr().add(kk));
                }
                // An 8 by 8 transpose: pairs, then quads, then halves.
                let mut t = [_mm256_setzero_ps(); 8];
                for i in (0..8).step_by(2) {
                    t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]);
                    t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
                }
                let mut q = [_mm256_setzero_ps(); 8];
                for i in [0, 4] {
                    q[i] = _mm256_shuffle_ps::<0x44>(t[i], t[i + 2]);
                    q[i + 1] = _mm256_shuffle_ps::<0xEE>(t[i], t[i + 2]);
                    q[i + 2] = _mm256_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
                    q[i + 3] = _mm256_shuffle_ps::<0xEE>(t[i + 1], t[i + 3]);
                }
                for j in 0..4 {
                    let lo = _mm256_permute2f128_ps::<0x20>(q[j], q[j + 4]);
                    let hi = _mm256_permute2f128_ps::<0x31>(q[j], q[j + 4]);
                    _mm256_storeu_ps(packed.as_mut_ptr().add(at(kk + j)), lo);
                    _mm256_storeu_ps(packed.as_mut_ptr().add(at(kk + j + 4)), hi);
                }
            }
        }
        for kk in whole..len {
            for (i, row) in rows.iter().enumerate() {
                packed[at(kk) + i] = row[kk];
            }
        }
    }
}

/// Stack row-slice helper avoiding heap allocations for `<= 64` rows.
#[inline]
fn with_row_slices<'a, F: FnMut(&[&'a [f32]])>(
    x: &[&'a [f32]],
    start: usize,
    end: usize,
    mut f: F,
) {
    if start == 0 && end == x[0].len() {
        f(x);
        return;
    }
    if x.len() <= 64 {
        let mut buf: [&[f32]; 64] = [&[]; 64];
        for (dst, src) in buf.iter_mut().zip(x) {
            *dst = &src[start..end];
        }
        f(&buf[..x.len()]);
    } else {
        let xs: Vec<&[f32]> = x.iter().map(|r| &r[start..end]).collect();
        f(&xs);
    }
}

/// Packs up to `cols` weight rows into `[k][WIDE]` panels.
pub(crate) fn pack_panel_cols(
    level: Level,
    w: &[&[f32]; WIDE],
    packed: &mut [f32],
    cols: usize,
) -> bool {
    let k = w[0].len();
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon {
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let ws: [&[f32]; WIDE] = std::array::from_fn(|i| &w[i][start..end]);
            crate::neon::pack_cols(&ws, &mut packed[start * WIDE..end * WIDE], cols);
        }
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if level != Level::Base {
        let _ = cols;
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let ws: [&[f32]; WIDE] = std::array::from_fn(|i| &w[i][start..end]);
            // SAFETY: `Level::all` found AVX2.
            unsafe { pack(&ws, &mut packed[start * WIDE..end * WIDE]) };
        }
        return true;
    }
    let _ = (level, k, packed, cols);
    false
}

/// Runs pre-packed weight panels against `x` for `cols` outputs.
pub(crate) fn panel_packed_cols(
    level: Level,
    x: &[&[f32]],
    packed: &[f32],
    acc: &mut [[f32; WIDE]],
    cols: usize,
) -> bool {
    let k = packed.len() / WIDE;
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon && !x.is_empty() {
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let p = &packed[start * WIDE..end * WIDE];
            with_row_slices(x, start, end, |xs| {
                crate::neon::panel_cols(xs, p, acc, cols);
            });
        }
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if level != Level::Base && !x.is_empty() {
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let p = &packed[start * WIDE..end * WIDE];
            with_row_slices(x, start, end, |xs| {
                // SAFETY: `Level::all` found the features.
                unsafe {
                    match level {
                        Level::Avx512 => avx512::panel_cols(xs, p, acc, cols),
                        _ => avx2::panel_cols(xs, p, acc, cols),
                    }
                }
            });
        }
        return true;
    }
    let _ = (level, x, k, acc, cols);
    false
}

/// Rows of `x` by those of `w`, if `level` packs.
pub(crate) fn panel_at(level: Level, x: &[&[f32]], w: &[&[f32]], acc: &mut [[f32; WIDE]]) -> bool {
    #[cfg(target_arch = "aarch64")]
    if level == Level::Neon && x.len() >= 5 && w.len() == WIDE {
        let k = w[0].len();
        let mut packed = [0.0f32; PANEL * WIDE];
        let mut xs = Vec::with_capacity(x.len());
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let ws: [&[f32]; WIDE] = std::array::from_fn(|i| &w[i][start..end]);
            xs.clear();
            xs.extend(x.iter().map(|r| &r[start..end]));
            let packed = &mut packed[..(end - start) * WIDE];
            crate::neon::pack(&ws, packed);
            crate::neon::panel(&xs, packed, acc);
        }
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if level != Level::Base {
        let k = w[0].len();
        let mut packed = [0.0f32; PANEL * WIDE];
        for start in (0..k).step_by(PANEL) {
            let end = (start + PANEL).min(k);
            let (ws, xs): (Vec<&[f32]>, Vec<&[f32]>) = (
                w.iter().map(|r| &r[start..end]).collect(),
                x.iter().map(|r| &r[start..end]).collect(),
            );
            let packed = &mut packed[..(end - start) * WIDE];
            // SAFETY: `Level::all` found the features.
            unsafe {
                pack(&ws, packed);
                match level {
                    Level::Avx512 => avx512::panel(&xs, packed, acc),
                    _ => avx2::panel(&xs, packed, acc),
                }
            }
        }
        return true;
    }
    let _ = (level, x, w, acc);
    false
}
