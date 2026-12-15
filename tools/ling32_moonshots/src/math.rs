//! Shared PRNG, BF16 arithmetic, FWHT-64, and linear-algebra utilities.

use tessera_graph::Bf16;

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

    /// Open-interval uniform in `(0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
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

/// Rounds `x` to BF16 and widens back to F32.
#[inline]
pub fn bf16_round(x: f32) -> f32 {
    f32::from(Bf16::from(x))
}

/// Exact BF16-weight dot product in F32.
#[inline]
pub(crate) fn bf16_dot(w: &[Bf16], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = 0.0f32;
    for i in 0..w.len() {
        acc += f32::from(w[i]) * x[i];
    }
    acc
}

/// Exact F32 dot product.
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

/// In-place orthonormal block-64 Fast Walsh-Hadamard Transform.
pub(crate) fn fwht64_inplace(data: &mut [f32]) {
    assert!(data.len().is_multiple_of(64));
    let scale = 1.0f32 / 8.0f32;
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
        for pass in 0..2 {
            let _ = pass;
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
