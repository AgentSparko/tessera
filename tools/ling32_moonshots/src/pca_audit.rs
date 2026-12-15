//! Synthetic anisotropic head generator and full-row PCA audit runner.

use crate::math::{Rng, top_pca};
use crate::pca_head::PcaHead;
use tessera_graph::Bf16;

/// Summary metrics from randomized PCA head exactness verification.
#[derive(Clone, Copy, Debug)]
pub struct PcaAudit {
    pub vocab: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    pub trials: usize,
    pub interval_rows_checked: usize,
    pub argmax_mismatches: usize,
    pub topk_mismatches: usize,
    pub mean_argmax_pct: f64,
    pub mean_topk_pct: f64,
    pub max_lower_viol: f64,
    pub max_upper_viol: f64,
    pub nonfinite_oracle_rows: usize,
    pub fail_open_rows: usize,
    pub nonfinite_viol: usize,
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

/// Runs `trials` exact PCA head checks across every row.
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
    let mut max_lower_viol = 0.0f64;
    let mut max_upper_viol = 0.0f64;
    let mut interval_rows_checked = 0usize;
    let mut nonfinite_oracle_rows = 0usize;
    let mut fail_open_rows = 0usize;
    let mut nonfinite_viol = 0usize;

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
        // Check both lower and upper bounds on every row.
        let exact = head.brute_logits(&x);
        for (i, &ex) in exact.iter().enumerate() {
            interval_rows_checked += 1;
            let ex_d = f64::from(ex);
            let lo = sc.lower(i);
            let hi = sc.upper(i);
            if !ex_d.is_finite() {
                nonfinite_oracle_rows += 1;
                if lo.is_finite() || hi.is_finite() {
                    nonfinite_viol += 1;
                }
                continue;
            }
            if !lo.is_finite() || !hi.is_finite() {
                fail_open_rows += 1;
            }
            if lo.is_finite() {
                let lv = lo - ex_d;
                if lv.is_nan() {
                    nonfinite_viol += 1;
                } else if lv > max_lower_viol {
                    max_lower_viol = lv;
                }
            }
            if hi.is_finite() {
                let uv = ex_d - hi;
                if uv.is_nan() {
                    nonfinite_viol += 1;
                } else if uv > max_upper_viol {
                    max_upper_viol = uv;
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
        vocab,
        hidden,
        pca_dim,
        group_size,
        trials,
        interval_rows_checked,
        argmax_mismatches,
        topk_mismatches,
        mean_argmax_pct: 100.0 * (sum_arg as f64) / denom,
        mean_topk_pct: 100.0 * (sum_topk as f64) / denom,
        max_lower_viol,
        max_upper_viol,
        nonfinite_oracle_rows,
        fail_open_rows,
        nonfinite_viol,
    }
}
