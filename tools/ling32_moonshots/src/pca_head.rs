//! Orthogonal PCA-256 + 2-bit FWHT Lloyd-Max exact BF16 LM head.

use crate::math::{Rng, bf16_dot, dot_f32, fwht64_inplace, l2_norm, top_pca};
use std::cmp::Ordering;
use tessera_graph::{Bf16, F16};

/// Optimal Gaussian 2-bit Lloyd-Max reconstruction centroids.
pub(crate) const LM2_CENTERS: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];
/// Positive decision boundary between inner and outer 2-bit levels.
pub(crate) const LM2_THRESH: f32 = 0.981_598_8;
/// Error code quantization range per residual group.
const ERR_MAX: u32 = 255;
/// Minimum scale guarding near-zero residual groups.
const MIN_SCALE: f32 = 1.0 / (1u32 << 22) as f32;

/// Exact Ling-3.2-Flash TP=4 LM head byte budget summary.
#[derive(Clone, Copy, Debug)]
pub struct HeadBudget {
    pub vocab_rank: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    pub bf16_bytes: usize,
    pub pca_bytes: usize,
    pub fwht2_bytes: usize,
    pub screen_bytes: usize,
    pub compression: f64,
}

impl HeadBudget {
    /// Computes exact per-rank screen bytes for given dimensions.
    pub fn compute(vocab_rank: usize, hidden: usize, pca_dim: usize, group_size: usize) -> Self {
        let bf16_bytes = vocab_rank * hidden * 2;
        let groups = hidden / group_size;
        // Per row: `pca_dim` INT8 codes (`pca_dim` B).
        let pca_bytes = vocab_rank * pca_dim;
        // Per group: 2-bit codes + F16 scale + u8 err + u8 pad.
        let group_bytes = group_size / 4 + 4;
        let fwht2_bytes = vocab_rank * groups * group_bytes;
        let screen_bytes = pca_bytes + fwht2_bytes;
        let compression = bf16_bytes as f64 / screen_bytes as f64;
        Self {
            vocab_rank,
            hidden,
            pca_dim,
            group_size,
            bf16_bytes,
            pca_bytes,
            fwht2_bytes,
            screen_bytes,
            compression,
        }
    }

    /// Exact Ling-3.2-Flash TP=4 budget (`39296 x 4096`, `k=256`).
    pub fn ling32_tp4() -> Self {
        Self::compute(39_296, 4_096, 256, 256)
    }
}

/// Packed compressed screen record for one vocabulary row.
#[derive(Clone, Debug)]
pub(crate) struct PackedRow {
    /// Symmetric INT8 coordinates along `U_k`.
    pub pca_q: Vec<i8>,
    /// Scale of `pca_q`.
    pub pca_scale: f32,
    /// Upper bound on `||c_i - c_hat_i||_2`.
    pub pca_delta: f32,
    /// Packed 2-bit Lloyd-Max codes for `H(w_perp)` (4 codes per byte).
    pub res_codes: Vec<u8>,
    /// Per-group F16 RMS scales for `H(w_perp)`.
    pub res_scales: Vec<F16>,
    /// Per-group quantized L2 residual error codes (`0..=255`).
    pub res_errs: Vec<u8>,
    /// Exact step converting `res_errs[g]` to L2 norm bound.
    pub err_step: f32,
    /// Exact orthogonality residual norm plus BF16 row norm.
    pub orth_err: f32,
    pub row_norm: f32,
}

/// Screened per-token estimate `(approx, bound)` for one hidden vector.
#[derive(Clone, Debug)]
pub(crate) struct ScreenRow {
    pub approx: Vec<f32>,
    pub bound: Vec<f32>,
}

/// Exact BF16 argmax result with candidate survival telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArgmaxHit {
    pub token: u32,
    pub logit: f32,
    pub rescored: usize,
}

/// Exact BF16 top-k result with candidate survival telemetry.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TopkHit {
    pub items: Vec<(u32, f32)>,
    pub rescored: usize,
}

/// Exact PCA-256 + 2-bit FWHT Lloyd-Max screened LM head.
#[derive(Clone, Debug)]
pub(crate) struct PcaHead {
    pub vocab: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    pub mean_w: Vec<f32>,
    /// Row-major `pca_dim x hidden` orthonormal PCA basis `U_k`.
    pub basis: Vec<Vec<f32>>,
    pub rows: Vec<PackedRow>,
    /// Exact BF16 weights stored row-major (`vocab * hidden`).
    pub bf16_w: Vec<Bf16>,
}

/// Quantizes `v` to 2-bit Lloyd-Max code in `0..4`.
#[inline]
fn quant_lm2(v: f32, scale: f32) -> u8 {
    let z = if scale > 0.0 { v / scale } else { 0.0 };
    if z < -LM2_THRESH {
        0
    } else if z < 0.0 {
        1
    } else if z < LM2_THRESH {
        2
    } else {
        3
    }
}

/// Orders `(id, logit)` by descending logit, then ascending id.
#[inline]
pub(crate) fn cmp_desc(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

impl PcaHead {
    /// Packs BF16 weights with basis `U_k` into a head.
    pub fn pack(
        bf16_w: Vec<Bf16>,
        vocab: usize,
        hidden: usize,
        basis: Vec<Vec<f32>>,
        group_size: usize,
    ) -> Self {
        assert_eq!(bf16_w.len(), vocab * hidden);
        assert!(hidden.is_multiple_of(64));
        assert!(group_size.is_multiple_of(64) && hidden.is_multiple_of(group_size));
        let pca_dim = basis.len();
        for row in &basis {
            assert_eq!(row.len(), hidden);
        }

        // Mean-center across vocab rows in F64.
        let mut mean_f64 = vec![0.0f64; hidden];
        for i in 0..vocab {
            let row = &bf16_w[i * hidden..(i + 1) * hidden];
            for d in 0..hidden {
                mean_f64[d] += f64::from(f32::from(row[d]));
            }
        }
        let inv_v = 1.0 / (vocab as f64);
        let mean_w: Vec<f32> = mean_f64.iter().map(|&v| (v * inv_v) as f32).collect();

        // Conservative error step per unit scale for 2-bit residual group.
        let err_step = ((group_size as f64).sqrt() * 2.5 / f64::from(ERR_MAX)) as f32;
        let groups = hidden / group_size;
        let mut rows = Vec::with_capacity(vocab);

        for i in 0..vocab {
            let w_raw = &bf16_w[i * hidden..(i + 1) * hidden];
            let mut w_centered = vec![0.0f32; hidden];
            let mut w_f64 = vec![0.0f64; hidden];
            let mut row_ss = 0.0f64;
            for d in 0..hidden {
                let raw = f32::from(w_raw[d]);
                row_ss += f64::from(raw) * f64::from(raw);
                let c = f64::from(raw) - f64::from(mean_w[d]);
                w_f64[d] = c;
                w_centered[d] = c as f32;
            }
            let row_norm = row_ss.sqrt() as f32;

            // Project onto `U_k` and quantize `c_i` to symmetric INT8.
            let mut c_exact = vec![0.0f64; pca_dim];
            let mut c_max = 0.0f64;
            for r in 0..pca_dim {
                let mut acc = 0.0f64;
                for d in 0..hidden {
                    acc += f64::from(basis[r][d]) * w_f64[d];
                }
                c_exact[r] = acc;
                c_max = c_max.max(acc.abs());
            }
            let pca_scale = if c_max > 0.0 {
                (c_max / 127.0) as f32
            } else {
                0.0
            };
            let mut pca_q = vec![0i8; pca_dim];
            let mut c_err_ss = 0.0f64;
            for r in 0..pca_dim {
                let q = if pca_scale > 0.0 {
                    (c_exact[r] / f64::from(pca_scale))
                        .round()
                        .clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                pca_q[r] = q;
                let recon = f64::from(pca_scale) * f64::from(q);
                let diff = c_exact[r] - recon;
                c_err_ss += diff * diff;
            }
            let pca_delta = (c_err_ss.sqrt() * 1.000_5) as f32;

            // Orthogonal residual `w_perp = w_centered - U_k^T c_exact`.
            let mut w_perp = vec![0.0f32; hidden];
            let mut recon_check = vec![0.0f64; hidden];
            for r in 0..pca_dim {
                let cr = c_exact[r];
                for d in 0..hidden {
                    recon_check[d] += cr * f64::from(basis[r][d]);
                }
            }
            for d in 0..hidden {
                w_perp[d] = (w_f64[d] - recon_check[d]) as f32;
            }

            // Check exact reconstruction residual for numerical soundness.
            let mut orth_ss = 0.0f64;
            for d in 0..hidden {
                let diff = w_f64[d] - (recon_check[d] + f64::from(w_perp[d]));
                orth_ss += diff * diff;
            }
            // Add tiny basis-leakage bound `||U_k w_perp||_2`.
            let mut leak_ss = 0.0f64;
            for row_b in &basis {
                let mut acc = 0.0f64;
                for (b_val, &w_val) in row_b.iter().zip(&w_perp) {
                    acc += f64::from(*b_val) * f64::from(w_val);
                }
                leak_ss += acc * acc;
            }
            let orth_err = ((orth_ss.sqrt() + leak_ss.sqrt()) * 1.01) as f32;

            // Rotate `w_perp` by orthonormal block-64 FWHT.
            let mut h_rot = w_perp;
            fwht64_inplace(&mut h_rot);

            // Quantize each group with 2-bit Lloyd-Max and certify L2 error.
            let mut res_codes = vec![0u8; hidden / 4];
            let mut res_scales = Vec::with_capacity(groups);
            let mut res_errs = Vec::with_capacity(groups);
            for g in 0..groups {
                let start = g * group_size;
                let slice = &h_rot[start..start + group_size];
                let rms = (l2_norm(slice) / (group_size as f64).sqrt()) as f32;
                let scale_f16 = F16::from(rms);
                let scale = f32::from(scale_f16).abs();
                res_scales.push(scale_f16);

                let mut g_err_ss = 0.0f64;
                for (j, &val) in slice.iter().enumerate() {
                    let code = quant_lm2(val, scale);
                    let idx = start + j;
                    res_codes[idx / 4] |= (code & 3) << (2 * (idx % 4));
                    let recon = f64::from(scale) * f64::from(LM2_CENTERS[code as usize]);
                    let diff = f64::from(val) - recon;
                    g_err_ss += diff * diff;
                }
                let unit = f64::from(scale.max(MIN_SCALE)) * f64::from(err_step);
                let err_norm = g_err_ss.sqrt();
                let code_u = (err_norm / unit).ceil();
                // Clamp upward if extreme outlier exceeds 2.5x RMS.
                let err_byte = if code_u > f64::from(ERR_MAX) {
                    // Rescale group so exact bound always fits `u8`.
                    let need = (err_norm / (f64::from(ERR_MAX) * f64::from(err_step))) as f32;
                    let bumped = F16::from(need * 1.02);
                    let b_scale = f32::from(bumped).abs();
                    res_scales[g] = bumped;
                    for j in 0..group_size {
                        let idx = start + j;
                        res_codes[idx / 4] &= !(3u8 << (2 * (idx % 4)));
                    }
                    let mut b_err_ss = 0.0f64;
                    for (j, &val) in slice.iter().enumerate() {
                        let code = quant_lm2(val, b_scale);
                        let idx = start + j;
                        res_codes[idx / 4] |= (code & 3) << (2 * (idx % 4));
                        let recon = f64::from(b_scale) * f64::from(LM2_CENTERS[code as usize]);
                        let diff = f64::from(val) - recon;
                        b_err_ss += diff * diff;
                    }
                    let b_unit = f64::from(b_scale.max(MIN_SCALE)) * f64::from(err_step);
                    let b_code = (b_err_ss.sqrt() / b_unit).ceil().min(f64::from(ERR_MAX));
                    b_code as u8
                } else {
                    code_u as u8
                };
                res_errs.push(err_byte);
            }

            rows.push(PackedRow {
                pca_q,
                pca_scale,
                pca_delta,
                res_codes,
                res_scales,
                res_errs,
                err_step,
                orth_err,
                row_norm,
            });
        }

        Self {
            vocab,
            hidden,
            pca_dim,
            group_size,
            mean_w,
            basis,
            rows,
            bf16_w,
        }
    }

    /// Exact BF16 dot product for vocabulary row `id`.
    #[inline]
    pub fn exact_logit(&self, id: u32, x: &[f32]) -> f32 {
        let base = (id as usize) * self.hidden;
        bf16_dot(&self.bf16_w[base..base + self.hidden], x)
    }

    /// Brute-force exact BF16 logits across all rows.
    pub fn brute_logits(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.vocab);
        for i in 0..self.vocab {
            out.push(self.exact_logit(i as u32, x));
        }
        out
    }

    /// Brute-force exact BF16 argmax with smallest-ID tie-breaking.
    pub fn brute_argmax(&self, x: &[f32]) -> (u32, f32) {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for i in 0..self.vocab {
            let z = self.exact_logit(i as u32, x);
            if z > best_val || (z == best_val && (i as u32) < best_id) {
                best_val = z;
                best_id = i as u32;
            }
        }
        (best_id, best_val)
    }

    /// Brute-force exact BF16 top-k sorted by descending logit.
    pub fn brute_topk(&self, x: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = (0..self.vocab)
            .map(|i| (i as u32, self.exact_logit(i as u32, x)))
            .collect();
        all.sort_unstable_by(cmp_desc);
        all.truncate(k.min(self.vocab));
        all
    }

    /// Computes certified screen estimates and bounds for input `x`.
    pub fn screen(&self, x: &[f32]) -> ScreenRow {
        assert_eq!(x.len(), self.hidden);
        let mu_x = dot_f32(&self.mean_w, x);
        let x_norm = l2_norm(x);

        // Project `x` onto `U_k` and form orthogonal residual `x_perp`.
        let mut x_par = vec![0.0f32; self.pca_dim];
        for (dst, b) in x_par.iter_mut().zip(&self.basis) {
            *dst = dot_f32(b, x);
        }
        let x_par_norm = l2_norm(&x_par);

        let mut x_perp = x.to_vec();
        for (&c, b) in x_par.iter().zip(&self.basis) {
            for (dst, &bv) in x_perp.iter_mut().zip(b) {
                *dst -= c * bv;
            }
        }
        // Check residual leakage onto `U_k` for strict soundness.
        let mut x_leak_ss = 0.0f64;
        for r in 0..self.pca_dim {
            let v = f64::from(dot_f32(&self.basis[r], &x_perp));
            x_leak_ss += v * v;
        }
        let x_leak = x_leak_ss.sqrt();

        // Orthonormal block-64 FWHT on `x_perp`.
        fwht64_inplace(&mut x_perp);
        let groups = self.hidden / self.group_size;
        let mut g_norms = Vec::with_capacity(groups);
        for g in 0..groups {
            let s = g * self.group_size;
            // Small factor covers F32 norm rounding.
            g_norms.push(l2_norm(&x_perp[s..s + self.group_size]) * 1.000_2);
        }

        // FP32 rounding slack proportional to `sqrt(H) * 2^-23`.
        let fp_coeff = 16.0 * (self.hidden as f64).sqrt() * f64::from(2.0f32.powi(-24));
        let mean_slack = 8.0 * f64::from(mu_x.abs()) * f64::from(2.0f32.powi(-24));

        let mut approx = Vec::with_capacity(self.vocab);
        let mut bound = Vec::with_capacity(self.vocab);

        for row in &self.rows {
            let mut dot_par = 0.0f64;
            for (&q_val, &xp) in row.pca_q.iter().zip(&x_par) {
                dot_par += f64::from(q_val) * f64::from(xp);
            }
            let a_par = dot_par * f64::from(row.pca_scale);

            let mut a_perp = 0.0f64;
            let mut b_perp = 0.0f64;
            for (g, &gn) in g_norms.iter().enumerate() {
                let s = f64::from(f32::from(row.res_scales[g]));
                let start = g * self.group_size;
                let mut g_dot = 0.0f64;
                for j in 0..self.group_size {
                    let idx = start + j;
                    let code = (row.res_codes[idx / 4] >> (2 * (idx % 4))) & 3;
                    g_dot += f64::from(LM2_CENTERS[code as usize]) * f64::from(x_perp[idx]);
                }
                a_perp += s * g_dot;
                let unit = s.abs().max(f64::from(MIN_SCALE)) * f64::from(row.err_step);
                b_perp += unit * f64::from(row.res_errs[g]) * gn;
            }

            let est = f64::from(mu_x) + a_par + a_perp;
            let b_par = f64::from(row.pca_delta) * x_par_norm;
            let b_orth = f64::from(row.orth_err) * x_norm + f64::from(row.row_norm) * x_leak;
            let b_fp = fp_coeff * f64::from(row.row_norm) * x_norm + mean_slack + 1e-6;
            let total_b = (b_par + b_perp + b_orth + b_fp) * 1.000_5;

            approx.push(est as f32);
            bound.push(total_b as f32);
        }

        ScreenRow { approx, bound }
    }

    /// Exact BF16 argmax given a precomputed `ScreenRow`.
    pub fn argmax_from_screen(&self, x: &[f32], sc: &ScreenRow) -> ArgmaxHit {
        let mut seed_id = 0u32;
        let mut seed_est = f32::NEG_INFINITY;
        for i in 0..self.vocab {
            if sc.approx[i] > seed_est {
                seed_est = sc.approx[i];
                seed_id = i as u32;
            }
        }
        let mut best_id = seed_id;
        let mut best_val = self.exact_logit(seed_id, x);
        let mut rescored = 1usize;

        for i in 0..self.vocab {
            if i as u32 == seed_id {
                continue;
            }
            let upper = f64::from(sc.approx[i]) + f64::from(sc.bound[i]);
            if upper >= f64::from(best_val) {
                let z = self.exact_logit(i as u32, x);
                rescored += 1;
                if z > best_val || (z == best_val && (i as u32) < best_id) {
                    best_val = z;
                    best_id = i as u32;
                }
            }
        }

        ArgmaxHit {
            token: best_id,
            logit: best_val,
            rescored,
        }
    }

    /// Exact BF16 top-k given a precomputed `ScreenRow`.
    pub fn topk_from_screen(&self, x: &[f32], sc: &ScreenRow, k: usize) -> TopkHit {
        let k = k.min(self.vocab);
        if k == 0 {
            return TopkHit {
                items: Vec::new(),
                rescored: 0,
            };
        }

        let mut order: Vec<usize> = (0..self.vocab).collect();
        if k < self.vocab {
            order.select_nth_unstable_by(k - 1, |&a, &b| {
                sc.approx[b]
                    .total_cmp(&sc.approx[a])
                    .then_with(|| a.cmp(&b))
            });
            order.truncate(k);
        }

        let mut seen = vec![false; self.vocab];
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k);
        for &idx in &order {
            seen[idx] = true;
            top.push((idx as u32, self.exact_logit(idx as u32, x)));
        }
        top.sort_unstable_by(cmp_desc);
        let mut rescored = k;

        for (i, &was_seen) in seen.iter().enumerate() {
            if was_seen {
                continue;
            }
            let floor = top[k - 1];
            let upper = f64::from(sc.approx[i]) + f64::from(sc.bound[i]);
            if upper >= f64::from(floor.1) {
                let z = self.exact_logit(i as u32, x);
                rescored += 1;
                let cand = (i as u32, z);
                if cmp_desc(&cand, &floor).is_lt() {
                    let pos = top.partition_point(|item| cmp_desc(item, &cand).is_lt());
                    top.insert(pos, cand);
                    top.truncate(k);
                }
            }
        }

        TopkHit {
            items: top,
            rescored,
        }
    }
}

/// Summary metrics from randomized PCA head exactness verification.
#[derive(Clone, Copy, Debug)]
pub struct PcaAudit {
    pub trials: usize,
    pub argmax_mismatches: usize,
    pub topk_mismatches: usize,
    pub mean_argmax_pct: f64,
    pub mean_topk_pct: f64,
    pub max_bound_viol: f64,
}

/// Samples one anisotropic hidden state aligned with `true_u`.
pub(crate) fn sample_aniso(
    rng: &mut Rng,
    true_u: &[Vec<f32>],
    hidden: usize,
    scale: f32,
    offset: f32,
    noise: f32,
) -> Vec<f32> {
    let mut x = vec![0.0f32; hidden];
    for (r, u) in true_u.iter().enumerate() {
        let amp = rng.normal() * (scale / ((r as f32) + offset).sqrt());
        for d in 0..hidden {
            x[d] += amp * u[d];
        }
    }
    for v in &mut x {
        *v += rng.normal() * noise;
    }
    x
}

/// Builds a synthetic anisotropic head and returns `(head, true_u)`.
pub(crate) fn synth_head(
    rng: &mut Rng,
    vocab: usize,
    hidden: usize,
    pca_dim: usize,
    group_size: usize,
    mean_std: f32,
) -> (PcaHead, Vec<Vec<f32>>) {
    let true_u = crate::math::random_basis(rng, pca_dim, hidden);
    let mut calib = Vec::with_capacity(pca_dim * 3);
    for _ in 0..(pca_dim * 3) {
        calib.push(sample_aniso(rng, &true_u, hidden, 3.2, 4.0, 0.08));
    }
    let basis = top_pca(&calib, pca_dim, 6, rng);

    let mut mean_shift = vec![0.0f32; hidden];
    if mean_std > 0.0 {
        for v in &mut mean_shift {
            *v = rng.normal() * mean_std;
        }
    }
    let mut bf16_w = Vec::with_capacity(vocab * hidden);
    for _ in 0..vocab {
        let mut row = sample_aniso(rng, &true_u, hidden, 1.2, 3.0, 0.035);
        for d in 0..hidden {
            row[d] += mean_shift[d];
            bf16_w.push(Bf16::from(row[d]));
        }
    }
    (
        PcaHead::pack(bf16_w, vocab, hidden, basis, group_size),
        true_u,
    )
}

/// Builds a synthetic head and runs `trials` exact checks.
pub fn audit_pca_head(
    seed: u64,
    vocab: usize,
    hidden: usize,
    pca_dim: usize,
    group_size: usize,
    top_k: usize,
    trials: usize,
) -> PcaAudit {
    let mut rng = Rng::new(seed);
    let (head, true_u) = synth_head(&mut rng, vocab, hidden, pca_dim, group_size, 0.15);
    let mut argmax_mismatches = 0usize;
    let mut topk_mismatches = 0usize;
    let mut sum_arg = 0usize;
    let mut sum_topk = 0usize;
    let mut max_bound_viol = 0.0f64;

    for t in 0..trials {
        let x = if t % 20 == 19 {
            let mut ood = vec![0.0f32; hidden];
            for v in &mut ood {
                *v = rng.normal() * 0.5;
            }
            ood
        } else {
            sample_aniso(&mut rng, &true_u, hidden, 3.6, 2.0, 0.04)
        };

        let sc = head.screen(&x);
        if t < 50 {
            let exact = head.brute_logits(&x);
            for (i, &ex) in exact.iter().enumerate() {
                let err = (f64::from(ex) - f64::from(sc.approx[i])).abs();
                let viol = err - f64::from(sc.bound[i]);
                if viol > max_bound_viol {
                    max_bound_viol = viol;
                }
            }
        }

        let got_arg = head.argmax_from_screen(&x, &sc);
        let ref_arg = head.brute_argmax(&x);
        if got_arg.token != ref_arg.0 || got_arg.logit.to_bits() != ref_arg.1.to_bits() {
            argmax_mismatches += 1;
        }
        sum_arg += got_arg.rescored;

        let got_top = head.topk_from_screen(&x, &sc, top_k);
        let ref_top = head.brute_topk(&x, top_k);
        if got_top.items != ref_top {
            topk_mismatches += 1;
        }
        sum_topk += got_top.rescored;
    }

    let denom = (trials * vocab) as f64;
    PcaAudit {
        trials,
        argmax_mismatches,
        topk_mismatches,
        mean_argmax_pct: 100.0 * (sum_arg as f64) / denom,
        mean_topk_pct: 100.0 * (sum_topk as f64) / denom,
        max_bound_viol,
    }
}
