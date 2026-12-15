//! Outward-rounded PCA-256 and 2-bit FWHT exact BF16 LM head.

use crate::math::{
    ETA64_UP, U64_UNIT, add_up, bf16_dot, div_up, dot_err_f32_up, dot_err_f64_up,
    fwht64_inplace_f64, gamma_up, l2_norm_up_f32, l2_norm_up_f64, mul_down, mul_up, sqrt_up,
    sub_down,
};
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
/// Per-row CUDA ABI scalar metadata (`5 f32 + 1 u8`).
pub(crate) const ABI_ROW_META_BYTES: usize = 21;
/// Modeled 4B-padded row metadata (`21 B + 3 B pad`).
const PADDED_ROW_META_BYTES: usize = 24;

/// Ling-3.2-Flash TP=4 LM head logical byte accounting (before allocator alignment).
#[derive(Clone, Copy, Debug)]
pub struct HeadBudget {
    pub vocab_rank: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    /// Exact BF16 weight matrix retained for sparse exact rescoring.
    pub bf16_bytes: usize,
    /// Packed INT8 PCA payload (`vocab_rank * pca_dim`).
    pub pca_bytes: usize,
    /// Separate-array CUDA ABI per-row payload (`pca_dim + groups * (G/4 + 3)`).
    pub abi_row_payload_bytes: usize,
    /// Separate-array CUDA ABI total payload (`vocab_rank * abi_row_payload_bytes`).
    pub abi_payload_bytes: usize,
    /// Separate-array CUDA ABI row metadata (`vocab_rank * 21` bytes).
    pub abi_row_meta_bytes: usize,
    /// Modeled 4B-padded per-row stride (`pca_dim + groups * (G/4 + 4)`).
    pub padded_row_stride_bytes: usize,
    /// Modeled 4B-padded total payload (`vocab_rank * padded_row_stride_bytes`).
    pub padded_payload_bytes: usize,
    /// Modeled 4B-padded row metadata (`vocab_rank * 24`).
    pub padded_row_meta_bytes: usize,
    /// Shared FP32 PCA basis `U_k` and mean vector `mean_w`.
    pub shared_basis_bytes: usize,
    /// Separate-array resident screen bytes excluding retained BF16 weights.
    pub abi_screen_resident_bytes: usize,
    /// Separate-array total resident bytes including retained BF16 weights.
    pub abi_total_with_bf16_bytes: usize,
    /// Modeled resident byte ratio (`bf16 / (abi_payload + abi_row_meta)`), unmeasured HBM.
    pub modeled_stream_ratio: f64,
    /// Modeled payload-only ratio (`bf16 / abi_payload`).
    pub modeled_payload_ratio: f64,
}

impl HeadBudget {
    /// Computes logical resident byte accounting before device allocator alignment.
    pub fn compute(vocab_rank: usize, hidden: usize, pca_dim: usize, group_size: usize) -> Self {
        let bf16_bytes = vocab_rank * hidden * 2;
        let groups = hidden / group_size;
        let pca_bytes = vocab_rank * pca_dim;
        // Separate CUDA arrays: 2-bit codes + F16 scale + u8 err.
        let abi_group_bytes = group_size / 4 + 3;
        let abi_row_payload_bytes = pca_dim + groups * abi_group_bytes;
        let abi_payload_bytes = vocab_rank * abi_row_payload_bytes;
        let abi_row_meta_bytes = vocab_rank * ABI_ROW_META_BYTES;

        // Modeled 4B-padded layout adds 1B/group and 3B/row.
        let padded_group_bytes = group_size / 4 + 4;
        let padded_row_stride_bytes = pca_dim + groups * padded_group_bytes;
        let padded_payload_bytes = vocab_rank * padded_row_stride_bytes;
        let padded_row_meta_bytes = vocab_rank * PADDED_ROW_META_BYTES;

        let shared_basis_bytes = (pca_dim * hidden + hidden) * 4;
        let abi_screen_resident_bytes = abi_payload_bytes + abi_row_meta_bytes + shared_basis_bytes;
        let abi_total_with_bf16_bytes = abi_screen_resident_bytes + bf16_bytes;
        let modeled_stream_ratio =
            bf16_bytes as f64 / (abi_payload_bytes + abi_row_meta_bytes) as f64;
        let modeled_payload_ratio = bf16_bytes as f64 / abi_payload_bytes as f64;
        Self {
            vocab_rank,
            hidden,
            pca_dim,
            group_size,
            bf16_bytes,
            pca_bytes,
            abi_row_payload_bytes,
            abi_payload_bytes,
            abi_row_meta_bytes,
            padded_row_stride_bytes,
            padded_payload_bytes,
            padded_row_meta_bytes,
            shared_basis_bytes,
            abi_screen_resident_bytes,
            abi_total_with_bf16_bytes,
            modeled_stream_ratio,
            modeled_payload_ratio,
        }
    }

    /// Ling-3.2-Flash TP=4 budget (`39296 x 4096`, `k=256`, `G=256`).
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
    /// Outward upper bound on `||(c_exact - c_hat) + U_k r_comp||_2`.
    pub pca_delta_up: f64,
    /// Packed 2-bit Lloyd-Max codes for `H(r_comp)` (4 codes per byte).
    pub res_codes: Vec<u8>,
    /// Per-group F16 RMS scales for `H(r_comp)`.
    pub res_scales: Vec<F16>,
    /// Per-group quantized L2 residual error codes (`0..=255`).
    pub res_errs: Vec<u8>,
    /// Exact step converting `res_errs[g]` to L2 norm bound.
    pub err_step: f32,
    /// Outward upper bound on pack remainder rounding `||delta_r||_2`.
    pub dr_norm_up: f64,
    /// Outward upper bound on `||c_exact||_2`.
    pub c_exact_norm_up: f64,
    /// Outward upper bound on `||c_hat||_2`.
    pub c_hat_norm_up: f64,
    /// Outward upper bound on `||r_comp||_2`.
    pub r_norm_up: f64,
    /// Outward upper bound on `||h_hat||_2`.
    pub h_hat_norm_up: f64,
    /// Outward upper bound on `sum_g |res_scales[g]|`.
    pub h_scale_sum_up: f64,
    /// Outward upper bound on exact BF16 row norm `||w_i||_2`.
    pub row_norm_up: f64,
    /// Fail-open flag when F16 scale or error code overflows.
    pub force_rescore: bool,
}

impl PackedRow {
    /// Separate-array CUDA ABI payload bytes for this serialized row.
    pub(crate) fn abi_payload_bytes(&self) -> usize {
        self.pca_q.len() + self.res_codes.len() + self.res_scales.len() * 2 + self.res_errs.len()
    }
}

/// Screened estimates and outward bounds per token.
#[derive(Clone, Debug)]
pub struct ScreenRow {
    pub approx: Vec<f64>,
    pub bound: Vec<f64>,
}

impl ScreenRow {
    /// Outward-rounded upper enclosure `>= exact_logit(i, x)` (or nonfinite to fail open).
    #[inline]
    pub fn upper(&self, i: usize) -> f64 {
        let a = self.approx[i];
        let b = self.bound[i];
        if !a.is_finite() || !b.is_finite() || b < 0.0 {
            f64::INFINITY
        } else {
            add_up(a, b)
        }
    }

    /// Outward-rounded lower enclosure `<= exact_logit(i, x)` (or nonfinite to fail open).
    #[inline]
    pub fn lower(&self, i: usize) -> f64 {
        let a = self.approx[i];
        let b = self.bound[i];
        if !a.is_finite() || !b.is_finite() || b < 0.0 {
            f64::NEG_INFINITY
        } else {
            sub_down(a, b)
        }
    }
}

/// Exact BF16 argmax result with candidate survival telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArgmaxHit {
    pub token: u32,
    pub logit: f32,
    pub rescored: usize,
}

/// Exact BF16 top-k result with candidate survival telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct TopkHit {
    pub items: Vec<(u32, f32)>,
    pub rescored: usize,
}

/// Exact PCA + 2-bit FWHT Lloyd-Max screened LM head.
#[derive(Clone, Debug)]
pub struct PcaHead {
    pub vocab: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    pub mean_w: Vec<f32>,
    pub mean_norm_up: f64,
    /// Row-major `pca_dim x hidden` PCA basis `U_k`.
    pub basis: Vec<Vec<f32>>,
    pub basis_norms_up: Vec<f64>,
    pub(crate) rows: Vec<PackedRow>,
    /// Exact BF16 weights stored row-major (`vocab * hidden`).
    pub bf16_w: Vec<Bf16>,
}

/// Quantizes `v` to 2-bit Lloyd-Max code in `0..4`.
#[inline]
fn quant_lm2(v: f64, scale: f64) -> u8 {
    let z = if scale > 0.0 { v / scale } else { 0.0 };
    let t = f64::from(LM2_THRESH);
    if z < -t {
        0
    } else if z < 0.0 {
        1
    } else if z < t {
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

/// Computes outward upper bound on `||(h_comp - h_hat)_g||_2` and `||h_hat_g||_2`.
fn quantize_group(slice: &[f64], scale: f64, codes_out: &mut [u8], start: usize) -> (f64, f64) {
    for j in 0..slice.len() {
        let idx = start + j;
        codes_out[idx / 4] &= !(3u8 << (2 * (idx % 4)));
    }
    let mut err_ss = 0.0f64;
    let mut hat_ss = 0.0f64;
    for (j, &val) in slice.iter().enumerate() {
        let code = quant_lm2(val, scale);
        let idx = start + j;
        codes_out[idx / 4] |= (code & 3) << (2 * (idx % 4));
        let center = f64::from(LM2_CENTERS[code as usize]);
        let recon = scale * center;
        let recon_err = add_up(
            mul_up(U64_UNIT, mul_up(scale.abs(), center.abs())),
            ETA64_UP,
        );
        let abs_hat = add_up(recon.abs(), recon_err);
        hat_ss = add_up(hat_ss, mul_up(abs_hat, abs_hat));

        let diff = (val - recon).abs();
        let diff_err = add_up(mul_up(U64_UNIT, add_up(val.abs(), recon.abs())), recon_err);
        let diff_up = add_up(diff, diff_err);
        err_ss = add_up(err_ss, mul_up(diff_up, diff_up));
    }
    (sqrt_up(err_ss), sqrt_up(hat_ss))
}

impl PcaHead {
    /// Packs BF16 weights with basis `U_k` into a certified head.
    pub fn pack(
        bf16_w: Vec<Bf16>,
        vocab: usize,
        hidden: usize,
        basis: Vec<Vec<f32>>,
        group_size: usize,
    ) -> Self {
        assert_eq!(bf16_w.len(), vocab * hidden);
        assert!(vocab > 0);
        assert!(hidden.is_multiple_of(64));
        assert!(group_size.is_multiple_of(64) && hidden.is_multiple_of(group_size));
        let pca_dim = basis.len();
        let mut basis_norms_up = Vec::with_capacity(pca_dim);
        for row in &basis {
            assert_eq!(row.len(), hidden);
            basis_norms_up.push(l2_norm_up_f32(row));
        }

        // Mean-center across finite vocab rows in F64.
        let mut mean_f64 = vec![0.0f64; hidden];
        let mut finite_rows = 0usize;
        for i in 0..vocab {
            let row = &bf16_w[i * hidden..(i + 1) * hidden];
            if row.iter().all(|&v| f32::from(v).is_finite()) {
                finite_rows += 1;
                for d in 0..hidden {
                    mean_f64[d] += f64::from(f32::from(row[d]));
                }
            }
        }
        let inv_v = if finite_rows > 0 {
            1.0 / (finite_rows as f64)
        } else {
            0.0
        };
        let mean_w: Vec<f32> = mean_f64
            .iter()
            .map(|&v| {
                let m = (v * inv_v) as f32;
                if m.is_finite() { m } else { 0.0 }
            })
            .collect();
        let mean_norm_up = l2_norm_up_f32(&mean_w);

        let err_step = ((group_size as f64).sqrt() * 2.5 / f64::from(ERR_MAX)) as f32;
        let groups = hidden / group_size;
        let g6_64 = gamma_up(6, U64_UNIT);
        let g_k2_64 = gamma_up(pca_dim + 2, U64_UNIT);
        let fwht_sub_g = mul_up(sqrt_up(group_size as f64), ETA64_UP);
        let mut rows = Vec::with_capacity(vocab);

        for i in 0..vocab {
            let w_raw = &bf16_w[i * hidden..(i + 1) * hidden];
            let mut row_ss = 0.0f64;
            let mut w_f64 = vec![0.0f64; hidden];
            let mut w_centered = vec![0.0f64; hidden];
            let mut row_nonfinite = false;
            for d in 0..hidden {
                let raw = f64::from(f32::from(w_raw[d]));
                if !raw.is_finite() {
                    row_nonfinite = true;
                    break;
                }
                w_f64[d] = raw;
                let a = raw.abs();
                row_ss = add_up(row_ss, mul_up(a, a));
                w_centered[d] = raw - f64::from(mean_w[d]);
            }
            let row_norm_up = if row_nonfinite {
                f64::INFINITY
            } else {
                sqrt_up(row_ss)
            };

            if row_nonfinite || !row_norm_up.is_finite() {
                rows.push(PackedRow {
                    pca_q: vec![0i8; pca_dim],
                    pca_scale: 0.0,
                    pca_delta_up: f64::INFINITY,
                    res_codes: vec![0u8; hidden / 4],
                    res_scales: vec![F16::from(0.0f32); groups],
                    res_errs: vec![255u8; groups],
                    err_step,
                    dr_norm_up: f64::INFINITY,
                    c_exact_norm_up: f64::INFINITY,
                    c_hat_norm_up: f64::INFINITY,
                    r_norm_up: f64::INFINITY,
                    h_hat_norm_up: f64::INFINITY,
                    h_scale_sum_up: f64::INFINITY,
                    row_norm_up: f64::INFINITY,
                    force_rescore: true,
                });
                continue;
            }

            // Project onto `U_k` and quantize `c_exact` to symmetric INT8.
            let mut c_exact = vec![0.0f64; pca_dim];
            let mut c_max = 0.0f64;
            for r in 0..pca_dim {
                let mut acc = 0.0f64;
                for d in 0..hidden {
                    acc += f64::from(basis[r][d]) * w_centered[d];
                }
                c_exact[r] = acc;
                c_max = c_max.max(acc.abs());
            }
            let pca_scale = if c_max > 0.0 && (c_max / 127.0) <= f64::from(f32::MAX) {
                (c_max / 127.0) as f32
            } else {
                0.0
            };
            let mut force_rescore = c_max > 0.0 && (!pca_scale.is_finite() || pca_scale == 0.0);

            let mut pca_q = vec![0i8; pca_dim];
            let mut c_hat = vec![0.0f64; pca_dim];
            for r in 0..pca_dim {
                let q = if pca_scale > 0.0 {
                    (c_exact[r] / f64::from(pca_scale))
                        .round()
                        .clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                pca_q[r] = q;
                c_hat[r] = f64::from(pca_scale) * f64::from(q);
            }
            let c_exact_norm_up = l2_norm_up_f64(&c_exact);
            let c_hat_norm_up = l2_norm_up_f64(&c_hat);

            // Compute `r_comp = fl64(w - mean_w - U_k^T c_exact)` and bound `||delta_r||_2`.
            let mut r_comp = vec![0.0f64; hidden];
            let mut dr_ss = 0.0f64;
            for d in 0..hidden {
                let mut acc = w_f64[d] - f64::from(mean_w[d]);
                let mut abs_sum = add_up(w_f64[d].abs(), f64::from(mean_w[d]).abs());
                for r in 0..pca_dim {
                    let term = c_exact[r] * f64::from(basis[r][d]);
                    acc -= term;
                    abs_sum = add_up(
                        abs_sum,
                        mul_up(c_exact[r].abs(), f64::from(basis[r][d]).abs()),
                    );
                }
                r_comp[d] = acc;
                let dr_d = add_up(
                    mul_up(g_k2_64, abs_sum),
                    mul_up((pca_dim + 2) as f64, ETA64_UP),
                );
                dr_ss = add_up(dr_ss, mul_up(dr_d, dr_d));
            }
            let dr_norm_up = sqrt_up(dr_ss);
            let r_norm_up = l2_norm_up_f64(&r_comp);

            // Outward bound on `||(c_exact - c_hat) + U_k r_comp||_2`.
            let mut delta_ss = 0.0f64;
            for r in 0..pca_dim {
                let mut ur = 0.0f64;
                for d in 0..hidden {
                    ur += f64::from(basis[r][d]) * r_comp[d];
                }
                let err_ur = dot_err_f64_up(hidden, basis_norms_up[r], r_norm_up);
                let d1 = c_exact[r] - c_hat[r];
                let e1 = mul_up(U64_UNIT, add_up(c_exact[r].abs(), c_hat[r].abs()));
                let d2 = d1 + ur;
                let e2 = mul_up(U64_UNIT, add_up(d1.abs(), ur.abs()));
                let tot = add_up(d2.abs(), add_up(err_ur, add_up(e1, e2)));
                delta_ss = add_up(delta_ss, mul_up(tot, tot));
            }
            let pca_delta_up = sqrt_up(delta_ss);

            // Rotate `r_comp` by orthonormal block-64 FWHT in F64.
            let mut h_comp = r_comp.clone();
            fwht64_inplace_f64(&mut h_comp);

            let mut res_codes = vec![0u8; hidden / 4];
            let mut res_scales = Vec::with_capacity(groups);
            let mut res_errs = Vec::with_capacity(groups);
            let mut h_hat_ss = 0.0f64;
            let mut h_scale_sum_up = 0.0f64;

            for g in 0..groups {
                let start = g * group_size;
                let r_slice = &r_comp[start..start + group_size];
                let h_slice = &h_comp[start..start + group_size];
                let r_g_norm_up = l2_norm_up_f64(r_slice);
                // FWHT-64 F64 forward error for group `g`.
                let fwht_err_g = add_up(mul_up(g6_64, r_g_norm_up), fwht_sub_g);

                let rms = l2_norm_up_f64(h_slice) / (group_size as f64).sqrt();
                let mut scale_f16 = F16::from(rms as f32);
                let mut scale = f64::from(f32::from(scale_f16)).abs();

                if !scale.is_finite() {
                    force_rescore = true;
                    res_scales.push(F16::from(0.0f32));
                    res_errs.push(255u8);
                    continue;
                }

                let (mut q_err_up, mut g_hat_up) =
                    quantize_group(h_slice, scale, &mut res_codes, start);
                let mut total_err_up = add_up(q_err_up, fwht_err_g);

                let unit_lo = |sc: f64| -> f64 {
                    mul_down(sc.max(f64::from(MIN_SCALE)), f64::from(err_step))
                };
                let mut u_lo = unit_lo(scale);
                let mut code_opt = find_err_code(total_err_up, u_lo);

                if code_opt.is_none() {
                    // Rescale group upward to fit exact outward bound inside `u8`.
                    let need = div_up(
                        total_err_up,
                        mul_down(f64::from(ERR_MAX), f64::from(err_step)),
                    );
                    let bumped = F16::from((need * 1.05) as f32);
                    let b_scale = f64::from(f32::from(bumped)).abs();
                    if b_scale.is_finite() && b_scale > 0.0 {
                        scale_f16 = bumped;
                        scale = b_scale;
                        let (q2, h2) = quantize_group(h_slice, scale, &mut res_codes, start);
                        q_err_up = q2;
                        g_hat_up = h2;
                        total_err_up = add_up(q_err_up, fwht_err_g);
                        u_lo = unit_lo(scale);
                        code_opt = find_err_code(total_err_up, u_lo);
                    }
                }

                match code_opt {
                    Some(byte) => {
                        res_scales.push(scale_f16);
                        res_errs.push(byte);
                        h_hat_ss = add_up(h_hat_ss, mul_up(g_hat_up, g_hat_up));
                        h_scale_sum_up = add_up(h_scale_sum_up, scale);
                    }
                    None => {
                        force_rescore = true;
                        res_scales.push(F16::from(0.0f32));
                        res_errs.push(255u8);
                    }
                }
            }

            let h_hat_norm_up = sqrt_up(h_hat_ss);
            if !pca_delta_up.is_finite()
                || !dr_norm_up.is_finite()
                || !h_hat_norm_up.is_finite()
                || !r_norm_up.is_finite()
            {
                force_rescore = true;
            }

            rows.push(PackedRow {
                pca_q,
                pca_scale,
                pca_delta_up,
                res_codes,
                res_scales,
                res_errs,
                err_step,
                dr_norm_up,
                c_exact_norm_up,
                c_hat_norm_up,
                r_norm_up,
                h_hat_norm_up,
                h_scale_sum_up,
                row_norm_up,
                force_rescore,
            });
        }

        Self {
            vocab,
            hidden,
            pca_dim,
            group_size,
            mean_w,
            mean_norm_up,
            basis,
            basis_norms_up,
            rows,
            bf16_w,
        }
    }

    /// Separate-array CUDA ABI payload bytes measured on packed row 0.
    pub fn abi_row_payload_bytes(&self) -> usize {
        self.rows[0].abi_payload_bytes()
    }

    /// Exact sequential BF16 dot product for vocabulary row `id`.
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

    /// Brute-force exact BF16 finite-only argmax matching engine `sample::argmax`.
    pub fn brute_argmax(&self, x: &[f32]) -> (u32, f32) {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        let mut found = false;
        for i in 0..self.vocab {
            let z = self.exact_logit(i as u32, x);
            if !z.is_finite() {
                continue;
            }
            if !found || z > best_val || (z == best_val && (i as u32) < best_id) {
                best_val = z;
                best_id = i as u32;
                found = true;
            }
        }
        (best_id, best_val)
    }

    /// Brute-force exact BF16 finite-only top-k sorted by descending logit.
    pub fn brute_topk(&self, x: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = (0..self.vocab)
            .filter_map(|i| {
                let z = self.exact_logit(i as u32, x);
                z.is_finite().then_some((i as u32, z))
            })
            .collect();
        all.sort_unstable_by(cmp_desc);
        all.truncate(k.min(all.len()));
        all
    }

    /// Computes outward-certified screen estimates and bounds for input `x`.
    pub fn screen(&self, x: &[f32]) -> ScreenRow {
        assert_eq!(x.len(), self.hidden);
        if x.iter().any(|v| !v.is_finite()) {
            return ScreenRow {
                approx: vec![0.0; self.vocab],
                bound: vec![f64::INFINITY; self.vocab],
            };
        }

        let x_norm_up = l2_norm_up_f32(x);
        if !x_norm_up.is_finite() {
            return ScreenRow {
                approx: vec![0.0; self.vocab],
                bound: vec![f64::INFINITY; self.vocab],
            };
        }

        // Exact F64 mean inner product `mu_x = fl64(mean_w . x)`.
        let mut mu_x = 0.0f64;
        for (&mw, &xv) in self.mean_w.iter().zip(x) {
            mu_x += f64::from(mw) * f64::from(xv);
        }
        let err_mu_x = dot_err_f64_up(self.hidden, self.mean_norm_up, x_norm_up);

        // Exact F64 projection `x_par` with outward error bound.
        let mut x_par = vec![0.0f64; self.pca_dim];
        let mut dx_par_ss = 0.0f64;
        for ((dst, basis_row), &b_norm) in
            x_par.iter_mut().zip(&self.basis).zip(&self.basis_norms_up)
        {
            let mut acc = 0.0f64;
            for (&bv, &xv) in basis_row.iter().zip(x) {
                acc += f64::from(bv) * f64::from(xv);
            }
            *dst = acc;
            let er = dot_err_f64_up(self.hidden, b_norm, x_norm_up);
            dx_par_ss = add_up(dx_par_ss, mul_up(er, er));
        }
        let x_par_norm_up = l2_norm_up_f64(&x_par);
        let dx_par_norm_up = sqrt_up(dx_par_ss);

        // Exact F64 residual `x_perp` with outward error bound.
        let g_k1_64 = gamma_up(self.pca_dim + 1, U64_UNIT);
        let mut x_perp = vec![0.0f64; self.hidden];
        let mut dx_perp_ss = 0.0f64;
        for (d, (xp_out, &xd)) in x_perp.iter_mut().zip(x).enumerate() {
            let mut acc = f64::from(xd);
            let mut abs_sum = acc.abs();
            for (&xp, basis_row) in x_par.iter().zip(&self.basis) {
                let bv = f64::from(basis_row[d]);
                acc -= xp * bv;
                abs_sum = add_up(abs_sum, mul_up(xp.abs(), bv.abs()));
            }
            *xp_out = acc;
            let ed = add_up(
                mul_up(g_k1_64, abs_sum),
                mul_up((self.pca_dim + 1) as f64, ETA64_UP),
            );
            dx_perp_ss = add_up(dx_perp_ss, mul_up(ed, ed));
        }
        let dx_perp_norm_up = sqrt_up(dx_perp_ss);

        // Block-64 FWHT on `x_perp` with outward group norms.
        let groups = self.hidden / self.group_size;
        let g6_64 = gamma_up(6, U64_UNIT);
        let fwht_sub_g = mul_up(sqrt_up(self.group_size as f64), ETA64_UP);
        let mut x_perp_g_norms = Vec::with_capacity(groups);
        for g in 0..groups {
            let s = g * self.group_size;
            x_perp_g_norms.push(l2_norm_up_f64(&x_perp[s..s + self.group_size]));
        }
        let mut x_rot = x_perp;
        fwht64_inplace_f64(&mut x_rot);

        let mut g_norms_up = Vec::with_capacity(groups);
        let mut dx_rot_ss = 0.0f64;
        let mut x_rot_ss = 0.0f64;
        for (g, &xp_gn) in x_perp_g_norms.iter().enumerate() {
            let s = g * self.group_size;
            let rot_gn = l2_norm_up_f64(&x_rot[s..s + self.group_size]);
            let dx_g = add_up(mul_up(g6_64, xp_gn), fwht_sub_g);
            // `||(H_64 x_perp)_g||_2 <= ||x_rot_g||_2 + ||dx_rot_g||_2`.
            g_norms_up.push(add_up(rot_gn, dx_g));
            dx_rot_ss = add_up(dx_rot_ss, mul_up(dx_g, dx_g));
            x_rot_ss = add_up(x_rot_ss, mul_up(rot_gn, rot_gn));
        }
        let dx_rot_norm_up = sqrt_up(dx_rot_ss);
        let x_rot_norm_up = sqrt_up(x_rot_ss);

        let g_par_eval = gamma_up(self.pca_dim + 1, U64_UNIT);
        let g_perp_eval = gamma_up(self.group_size + groups, U64_UNIT);

        let mut approx = Vec::with_capacity(self.vocab);
        let mut bound = Vec::with_capacity(self.vocab);

        for row in &self.rows {
            if row.force_rescore {
                approx.push(0.0);
                bound.push(f64::INFINITY);
                continue;
            }

            let mut dot_par = 0.0f64;
            for (&q_val, &xp) in row.pca_q.iter().zip(&x_par) {
                dot_par += f64::from(q_val) * xp;
            }
            let a_par = dot_par * f64::from(row.pca_scale);

            let mut a_perp = 0.0f64;
            let mut b_perp = 0.0f64;
            for (g, &gn) in g_norms_up.iter().enumerate() {
                let s = f64::from(f32::from(row.res_scales[g]));
                let start = g * self.group_size;
                let mut g_dot = 0.0f64;
                for j in 0..self.group_size {
                    let idx = start + j;
                    let code = (row.res_codes[idx / 4] >> (2 * (idx % 4))) & 3;
                    g_dot += f64::from(LM2_CENTERS[code as usize]) * x_rot[idx];
                }
                a_perp += s * g_dot;
                let unit_up = mul_up(s.abs().max(f64::from(MIN_SCALE)), f64::from(row.err_step));
                let g_bnd = mul_up(mul_up(unit_up, f64::from(row.res_errs[g])), gn);
                b_perp = add_up(b_perp, g_bnd);
            }

            let s1 = mu_x + a_par;
            let est = s1 + a_perp;

            // Outward F64 evaluation rounding for `est`.
            let err_a_par = add_up(
                mul_up(g_par_eval, mul_up(row.c_hat_norm_up, x_par_norm_up)),
                mul_up(
                    add_up(
                        mul_up(f64::from(row.pca_scale).abs(), self.pca_dim as f64),
                        1.0,
                    ),
                    ETA64_UP,
                ),
            );
            let err_a_perp = add_up(
                mul_up(g_perp_eval, mul_up(row.h_hat_norm_up, x_rot_norm_up)),
                mul_up(
                    add_up(
                        mul_up(row.h_scale_sum_up, self.group_size as f64),
                        groups as f64,
                    ),
                    ETA64_UP,
                ),
            );
            let err_sum = add_up(
                mul_up(U64_UNIT, add_up(mu_x.abs(), a_par.abs())),
                mul_up(U64_UNIT, add_up(s1.abs(), a_perp.abs())),
            );
            let b_eval = add_up(err_mu_x, add_up(err_a_par, add_up(err_a_perp, err_sum)));

            // Exact algebraic error terms + Higham sequential F32 `bf16_dot` bound.
            let b_par = mul_up(row.pca_delta_up, x_par_norm_up);
            let b_pack = mul_up(row.dr_norm_up, x_norm_up);
            let b_x = add_up(
                mul_up(row.c_exact_norm_up, dx_par_norm_up),
                add_up(
                    mul_up(row.r_norm_up, dx_perp_norm_up),
                    mul_up(row.h_hat_norm_up, dx_rot_norm_up),
                ),
            );
            let b_bf16 = dot_err_f32_up(self.hidden, row.row_norm_up, x_norm_up);
            let total_b = add_up(
                add_up(b_par, b_perp),
                add_up(add_up(b_pack, b_x), add_up(b_bf16, b_eval)),
            );

            if !est.is_finite() || !total_b.is_finite() {
                approx.push(0.0);
                bound.push(f64::INFINITY);
            } else {
                approx.push(est);
                bound.push(total_b);
            }
        }

        ScreenRow { approx, bound }
    }

    /// Exact BF16 finite-only argmax given a precomputed `ScreenRow`.
    pub fn argmax_from_screen(&self, x: &[f32], sc: &ScreenRow) -> ArgmaxHit {
        let mut seed_id = 0u32;
        let mut seed_est = f64::NEG_INFINITY;
        let mut has_seed = false;
        for i in 0..self.vocab {
            let a = sc.approx[i];
            if a.is_finite() && (!has_seed || a > seed_est) {
                seed_est = a;
                seed_id = i as u32;
                has_seed = true;
            }
        }

        let seed_z = self.exact_logit(seed_id, x);
        let mut found = seed_z.is_finite();
        let mut best_id = if found { seed_id } else { 0 };
        let mut best_val = if found { seed_z } else { f32::NEG_INFINITY };
        let mut rescored = 1usize;

        for i in 0..self.vocab {
            if i as u32 == seed_id {
                continue;
            }
            let upper = sc.upper(i);
            // Fail open on nonfinite bounds or before first finite row.
            if !found || !upper.is_finite() || upper >= f64::from(best_val) {
                let z = self.exact_logit(i as u32, x);
                rescored += 1;
                if z.is_finite()
                    && (!found || z > best_val || (z == best_val && (i as u32) < best_id))
                {
                    best_val = z;
                    best_id = i as u32;
                    found = true;
                }
            }
        }

        ArgmaxHit {
            token: best_id,
            logit: best_val,
            rescored,
        }
    }

    /// Exact BF16 finite-only top-k given a precomputed `ScreenRow`.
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
                let ka = if sc.approx[a].is_finite() {
                    sc.approx[a]
                } else {
                    f64::NEG_INFINITY
                };
                let kb = if sc.approx[b].is_finite() {
                    sc.approx[b]
                } else {
                    f64::NEG_INFINITY
                };
                kb.total_cmp(&ka).then_with(|| a.cmp(&b))
            });
            order.truncate(k);
        }

        let mut seen = vec![false; self.vocab];
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k);
        for &idx in &order {
            seen[idx] = true;
            let z = self.exact_logit(idx as u32, x);
            if z.is_finite() {
                top.push((idx as u32, z));
            }
        }
        top.sort_unstable_by(cmp_desc);
        let mut rescored = order.len();

        for (i, &was_seen) in seen.iter().enumerate() {
            if was_seen {
                continue;
            }
            let upper = sc.upper(i);
            let need = top.len() < k || !upper.is_finite() || upper >= f64::from(top[k - 1].1);
            if need {
                let z = self.exact_logit(i as u32, x);
                rescored += 1;
                if !z.is_finite() {
                    continue;
                }
                let cand = (i as u32, z);
                if top.len() < k || cmp_desc(&cand, &top[k - 1]).is_lt() {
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

/// Finds smallest `code in 0..=255` with `mul_down(unit_lo, code) >= err_up`.
fn find_err_code(err_up: f64, unit_lo: f64) -> Option<u8> {
    if !err_up.is_finite() || !unit_lo.is_finite() || unit_lo <= 0.0 {
        return None;
    }
    if err_up <= 0.0 {
        return Some(0);
    }
    let raw = div_up(err_up, unit_lo).ceil();
    if !raw.is_finite() || raw > f64::from(ERR_MAX) {
        return None;
    }
    let mut code = raw as u32;
    while code <= ERR_MAX && mul_down(unit_lo, f64::from(code)) < err_up {
        code += 1;
    }
    (code <= ERR_MAX).then_some(code as u8)
}
