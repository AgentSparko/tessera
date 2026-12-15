//! PRNG, outward IEEE-754 rounding, BF16, FWHT-64, and linear algebra.

use tessera_graph::Bf16;

/// IEEE-754 binary32 unit roundoff `2^-24`.
pub(crate) const U32_UNIT: f64 = 1.0 / ((1u64 << 24) as f64);
/// IEEE-754 binary64 unit roundoff `2^-53`.
pub(crate) const U64_UNIT: f64 = 1.0 / ((1u64 << 53) as f64);
/// Half of smallest positive binary32 subnormal (`2^-150`).
pub(crate) const ETA32_HALF: f64 = f64::from_bits((1023u64 - 150u64) << 52);
/// Upper bound on half of smallest positive F64 subnormal.
pub(crate) const ETA64_UP: f64 = f64::from_bits(1);

/// Deterministic SplitMix64 generator for reproducible randomized verification.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Seeds a deterministic generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Strict open-interval uniform in `(0, 1)` using exact 52-bit midpoints.
    pub fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 12;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
    }

    /// Standard normal variate via Box-Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// Uniform index in `0..bound`.
    pub fn index(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Outward-rounded upper bound on `a + b` in IEEE-754 `f64`.
#[inline]
pub(crate) fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    if s.is_nan() { f64::NAN } else { s.next_up() }
}

/// Outward-rounded lower bound on `a - b` in IEEE-754 `f64`.
#[inline]
pub(crate) fn sub_down(a: f64, b: f64) -> f64 {
    let d = a - b;
    if d.is_nan() { f64::NAN } else { d.next_down() }
}

/// Outward-rounded upper bound on `a * b` for nonnegative `a, b`.
#[inline]
pub(crate) fn mul_up(a: f64, b: f64) -> f64 {
    if (a == 0.0 && b.is_finite()) || (b == 0.0 && a.is_finite()) {
        return 0.0;
    }
    let p = a * b;
    if p.is_nan() { f64::NAN } else { p.next_up() }
}

/// Outward-rounded lower bound on `a * b` for nonnegative `a, b`.
#[inline]
pub(crate) fn mul_down(a: f64, b: f64) -> f64 {
    if (a == 0.0 && b.is_finite()) || (b == 0.0 && a.is_finite()) {
        return 0.0;
    }
    let p = a * b;
    if p.is_nan() {
        f64::NAN
    } else {
        p.next_down().max(0.0)
    }
}

/// Outward upper bound on `a / b`.
#[inline]
pub(crate) fn div_up(a: f64, b: f64) -> f64 {
    if a == 0.0 && b > 0.0 && b.is_finite() {
        return 0.0;
    }
    let q = a / b;
    if q.is_nan() { f64::NAN } else { q.next_up() }
}

/// Outward-rounded upper bound on `sqrt(a)` for `a >= 0`.
#[inline]
pub(crate) fn sqrt_up(a: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    let r = a.sqrt();
    if r.is_nan() { f64::NAN } else { r.next_up() }
}

/// Outward upper bound converting `f64` to `f32`.
#[inline]
pub(crate) fn f64_to_f32_up(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let y = x as f32;
    if f64::from(y) < x { y.next_up() } else { y }
}

/// Higham `gamma_n = n * u / (1 - n * u)` upper bound.
#[inline]
pub(crate) fn gamma_up(n: usize, unit: f64) -> f64 {
    let nu = mul_up(n as f64, unit);
    if nu >= 1.0 {
        f64::INFINITY
    } else {
        div_up(nu, sub_down(1.0, nu))
    }
}

/// Outward L2 norm upper bound for an `f32` slice.
#[inline]
pub(crate) fn l2_norm_up_f32(v: &[f32]) -> f64 {
    let mut ss = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let ax = f64::from(x).abs();
        ss = add_up(ss, mul_up(ax, ax));
    }
    sqrt_up(ss)
}

/// Outward L2 norm upper bound for an `f64` slice.
#[inline]
pub(crate) fn l2_norm_up_f64(v: &[f64]) -> f64 {
    let mut ss = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let ax = x.abs();
        ss = add_up(ss, mul_up(ax, ax));
    }
    sqrt_up(ss)
}

/// Outward sequential F32 dot error bound (Higham Thm 3.1).
#[inline]
pub(crate) fn dot_err_f32_up(len: usize, norm_w_up: f64, norm_x_up: f64) -> f64 {
    if !norm_w_up.is_finite() || !norm_x_up.is_finite() {
        return f64::INFINITY;
    }
    let g_h = gamma_up(len, U32_UNIT);
    let prod = mul_up(norm_w_up, norm_x_up);
    if mul_up(prod, add_up(1.0, g_h)) >= f64::from(f32::MAX) {
        return f64::INFINITY;
    }
    let g_prev = gamma_up(len.saturating_sub(1), U32_UNIT);
    let underflow = mul_up(mul_up(len as f64, ETA32_HALF), add_up(1.0, g_prev));
    add_up(mul_up(g_h, prod), underflow)
}

/// Outward sequential F64 dot error bound.
#[inline]
pub(crate) fn dot_err_f64_up(len: usize, norm_a_up: f64, norm_b_up: f64) -> f64 {
    if !norm_a_up.is_finite() || !norm_b_up.is_finite() {
        return f64::INFINITY;
    }
    let g_h = gamma_up(len, U64_UNIT);
    let prod = mul_up(norm_a_up, norm_b_up);
    let underflow = mul_up(len as f64, ETA64_UP);
    add_up(mul_up(g_h, prod), underflow)
}

/// Rounds `x` to BF16 and widens back to F32.
#[inline]
pub fn bf16_round(x: f32) -> f32 {
    f32::from(Bf16::from(x))
}

/// Sequential BF16-weight dot product in F32.
#[inline]
pub(crate) fn bf16_dot(w: &[Bf16], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = 0.0f32;
    for i in 0..w.len() {
        acc += f32::from(w[i]) * x[i];
    }
    acc
}

/// Sequential F32 dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Exact F64 L2 norm of an F32 slice.
#[inline]
pub fn l2_norm(v: &[f32]) -> f64 {
    let mut ss = 0.0f64;
    for &x in v {
        let d = f64::from(x);
        ss += d * d;
    }
    ss.sqrt()
}

/// In-place orthonormal block-64 Fast Walsh-Hadamard Transform in F64.
pub(crate) fn fwht64_inplace_f64(data: &mut [f64]) {
    assert!(data.len().is_multiple_of(64));
    let scale = 0.125f64;
    for blk in data.as_chunks_mut::<64>().0 {
        let mut stride = 1usize;
        while stride < 64 {
            let step = stride * 2;
            let mut base = 0usize;
            while base < 64 {
                for j in 0..stride {
                    let a = blk[base + j];
                    let b = blk[base + j + stride];
                    blk[base + j] = a + b;
                    blk[base + j + stride] = a - b;
                }
                base += step;
            }
            stride = step;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Orthonormalizes `rows` of length `dim` via modified Gram-Schmidt.
pub(crate) fn gram_schmidt(rows: &mut [Vec<f32>]) {
    for i in 0..rows.len() {
        for _ in 0..2 {
            for j in 0..i {
                let mut proj = 0.0f64;
                for (a, b) in rows[i].iter().zip(&rows[j]) {
                    proj += f64::from(*a) * f64::from(*b);
                }
                for d in 0..rows[i].len() {
                    rows[i][d] = (f64::from(rows[i][d]) - proj * f64::from(rows[j][d])) as f32;
                }
            }
        }
        let norm = l2_norm(&rows[i]);
        assert!(norm > 1e-9, "degenerate basis vector at row {i}");
        let inv = 1.0 / norm;
        for v in &mut rows[i] {
            *v = (f64::from(*v) * inv) as f32;
        }
    }
}

/// Builds a random orthonormal `k x dim` basis.
pub(crate) fn random_basis(rng: &mut Rng, k: usize, dim: usize) -> Vec<Vec<f32>> {
    assert!(k <= dim);
    let mut rows = Vec::with_capacity(k);
    for _ in 0..k {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            v.push(rng.normal());
        }
        rows.push(v);
    }
    gram_schmidt(&mut rows);
    rows
}

/// Computes top-`k` orthonormal PCA directions via subspace iteration.
pub(crate) fn top_pca(
    samples: &[Vec<f32>],
    k: usize,
    iters: usize,
    rng: &mut Rng,
) -> Vec<Vec<f32>> {
    assert!(!samples.is_empty());
    let dim = samples[0].len();
    assert!(k <= dim);
    let mut basis = random_basis(rng, k, dim);
    let mut next = vec![vec![0.0f32; dim]; k];
    for _ in 0..iters {
        for row in &mut next {
            row.fill(0.0);
        }
        for x in samples {
            for r in 0..k {
                let c = dot_f32(&basis[r], x);
                let dst = &mut next[r];
                for d in 0..dim {
                    dst[d] += c * x[d];
                }
            }
        }
        gram_schmidt(&mut next);
        std::mem::swap(&mut basis, &mut next);
    }
    basis
}
