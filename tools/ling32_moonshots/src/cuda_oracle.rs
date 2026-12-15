//! Instruction-equivalent CPU oracle and dense ABI packer for CUDA kernels.

use crate::math::{ETA32_HALF, ETA64_UP, U64_UNIT, add_up, f64_to_f32_up};
use crate::pca_head::{LM2_CENTERS, PcaHead};
use std::cmp::Ordering;
use tessera_graph::F16;

const GAMMA_6_F32_UP: f32 = 3.576_281e-7;
const GAMMA_14_F32_UP: f32 = 8.344_658e-7;
const GAMMA_256_F32_UP: f32 = 1.525_903e-5;

/// Dense separate-array device buffers matching `pca256_gumbel_screen_kernel` ABI.
#[derive(Clone, Debug)]
pub struct DeviceHeadBuffers {
    pub vocab_rank: usize,
    pub hidden: usize,
    pub pca_dim: usize,
    pub group_size: usize,
    pub pca_q: Vec<i8>,
    pub pca_scale: Vec<f32>,
    pub pca_delta_up: Vec<f32>,
    pub row_dr_norm_up: Vec<f32>,
    pub row_aux_norm_up: Vec<f32>,
    pub row_norm_up: Vec<f32>,
    pub row_force_rescore: Vec<u8>,
    pub res_codes: Vec<u8>,
    pub res_scales: Vec<F16>,
    pub res_errs: Vec<u8>,
    pub err_step: f32,
}

impl DeviceHeadBuffers {
    /// Serializes `head` into CUDA ABI arrays, rejecting unsupported shapes.
    pub fn from_pca_head(head: &PcaHead) -> Result<Self, String> {
        if head.vocab == 0 || head.rows.len() != head.vocab {
            return Err(format!(
                "invalid vocab {} (rows={})",
                head.vocab,
                head.rows.len()
            ));
        }
        if head.pca_dim != 256 {
            return Err(format!(
                "CUDA ABI requires pca_dim == 256, got {}",
                head.pca_dim
            ));
        }
        if head.group_size != 256 {
            return Err(format!(
                "CUDA ABI requires group_size == 256, got {}",
                head.group_size
            ));
        }
        if head.hidden == 0 || !head.hidden.is_multiple_of(256) {
            return Err(format!(
                "CUDA ABI requires positive hidden multiple of 256, got {}",
                head.hidden
            ));
        }
        let v = head.vocab;
        let groups = head.hidden / 256;
        let res_row_bytes = head.hidden / 4;
        let err_step = head.rows[0].err_step;
        for (i, row) in head.rows.iter().enumerate() {
            if row.pca_q.len() != 256
                || row.res_codes.len() != res_row_bytes
                || row.res_scales.len() != groups
                || row.res_errs.len() != groups
                || row.err_step.to_bits() != err_step.to_bits()
            {
                return Err(format!("row {i} buffer layout mismatches CUDA ABI"));
            }
        }

        let mut pca_q = Vec::with_capacity(v * 256);
        let mut pca_scale = Vec::with_capacity(v);
        let mut pca_delta_up = Vec::with_capacity(v);
        let mut row_dr_norm_up = Vec::with_capacity(v);
        let mut row_aux_norm_up = Vec::with_capacity(v);
        let mut row_norm_up = Vec::with_capacity(v);
        let mut row_force_rescore = Vec::with_capacity(v);
        let mut res_codes = Vec::with_capacity(v * res_row_bytes);
        let mut res_scales = Vec::with_capacity(v * groups);
        let mut res_errs = Vec::with_capacity(v * groups);

        for row in &head.rows {
            pca_q.extend_from_slice(&row.pca_q);
            pca_scale.push(row.pca_scale);
            pca_delta_up.push(f64_to_f32_up(row.pca_delta_up));
            row_dr_norm_up.push(f64_to_f32_up(row.dr_norm_up));
            let aux = add_up(
                row.c_exact_norm_up,
                add_up(row.r_norm_up, row.h_hat_norm_up),
            );
            row_aux_norm_up.push(f64_to_f32_up(aux));
            row_norm_up.push(f64_to_f32_up(row.row_norm_up));
            row_force_rescore.push(u8::from(row.force_rescore));
            res_codes.extend_from_slice(&row.res_codes);
            res_scales.extend_from_slice(&row.res_scales);
            res_errs.extend_from_slice(&row.res_errs);
        }

        Ok(Self {
            vocab_rank: v,
            hidden: head.hidden,
            pca_dim: 256,
            group_size: 256,
            pca_q,
            pca_scale,
            pca_delta_up,
            row_dr_norm_up,
            row_aux_norm_up,
            row_norm_up,
            row_force_rescore,
            res_codes,
            res_scales,
            res_errs,
            err_step,
        })
    }

    /// Actual serialized payload bytes across `pca_q`, `res_codes`, `res_scales`, `res_errs`.
    pub fn payload_bytes(&self) -> usize {
        self.pca_q.len() + self.res_codes.len() + self.res_scales.len() * 2 + self.res_errs.len()
    }

    /// Actual serialized row metadata bytes (`5 f32 + 1 u8`).
    pub fn row_meta_bytes(&self) -> usize {
        (self.pca_scale.len()
            + self.pca_delta_up.len()
            + self.row_dr_norm_up.len()
            + self.row_aux_norm_up.len()
            + self.row_norm_up.len())
            * 4
            + self.row_force_rescore.len()
    }
}

/// Exact trace of instruction-equivalent CUDA screen evaluation for one row.
#[derive(Clone, Debug)]
pub struct CudaEvalTrace {
    pub acc_par: f32,
    pub acc_perp: f32,
    pub abs_par: f32,
    pub abs_perp: f32,
    pub eval_par: f64,
    pub eval_perp: f64,
    pub real_par_dot: f64,
    pub real_perp_dot: f64,
    pub upper_logit: f32,
}

/// Decodes finite nonzero `f64` into `(neg, normalized mantissa, exp)`.
#[inline]
fn decode_f64(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if exp_bits == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp_bits - 1075)
    };
    let lz = m.leading_zeros() - 11;
    m <<= lz;
    e -= lz as i32;
    (neg, m, e)
}

/// Exact upward `f64` sum matching CUDA `__dadd_ru`.
#[inline]
pub fn f64_add_ru(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let (hi, lo) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let s = hi + lo;
    if s == f64::INFINITY {
        return f64::INFINITY;
    }
    if s == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    let err = lo - (s - hi);
    if err > 0.0 { s.next_up() } else { s }
}

/// Exact upward `f64` product matching CUDA `__dmul_ru`.
#[inline]
pub fn f64_mul_ru(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return a * b;
    }
    let p = a * b;
    if p == f64::INFINITY {
        return f64::INFINITY;
    }
    if p == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    let (na, ma, ea) = decode_f64(a);
    let (nb, mb, eb) = decode_f64(b);
    let neg = na ^ nb;
    if p == 0.0 {
        return if neg { -0.0 } else { f64::from_bits(1) };
    }
    let (_, mp, ep) = decode_f64(p);
    let prod_m = u128::from(ma) * u128::from(mb);
    let diff = ep - (ea + eb);
    let cmp = if diff > 75 {
        Ordering::Less
    } else if diff < 0 {
        Ordering::Greater
    } else {
        prod_m.cmp(&(u128::from(mp) << (diff as u32)))
    };
    let round_up = if neg {
        cmp == Ordering::Less
    } else {
        cmp == Ordering::Greater
    };
    if round_up { p.next_up() } else { p }
}

/// Exact upward `f64` to `f32` cast matching `__double2float_ru`.
#[inline]
pub fn f64_f32_ru(x: f64) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x as f32;
    }
    let y = x as f32;
    if y == f32::INFINITY {
        return f32::INFINITY;
    }
    if y == f32::NEG_INFINITY {
        return -f32::MAX;
    }
    if y == 0.0 {
        return if x > 0.0 { f32::from_bits(1) } else { -0.0f32 };
    }
    if f64::from(y) < x { y.next_up() } else { y }
}

/// Exact upward `f32` sum of two exact `f64` terms.
#[inline]
fn pair_f32_ru(p: f64, q: f64) -> f32 {
    let (hi, lo) = if p.abs() >= q.abs() { (p, q) } else { (q, p) };
    let s = hi + lo;
    let err = lo - (s - hi);
    if s == 0.0 {
        return 0.0f32;
    }
    let y = s as f32;
    if y == f32::INFINITY {
        return f32::INFINITY;
    }
    if y == f32::NEG_INFINITY {
        return -f32::MAX;
    }
    if y == 0.0 {
        return if s > 0.0 { f32::from_bits(1) } else { -0.0f32 };
    }
    let yd = f64::from(y);
    if s > yd || (s == yd && err > 0.0) {
        y.next_up()
    } else {
        y
    }
}

/// Exact upward `f32` addition matching CUDA `__fadd_ru`.
#[inline]
pub fn f32_add_ru(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return a + b;
    }
    pair_f32_ru(f64::from(a), f64::from(b))
}

/// Exact upward `f32` multiply matching CUDA `__fmul_ru`.
#[inline]
pub fn f32_mul_ru(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return a * b;
    }
    f64_f32_ru(f64::from(a) * f64::from(b))
}

/// Exact upward `f32` FMA matching CUDA `__fmaf_ru`.
#[inline]
pub fn f32_fma_ru(a: f32, b: f32, c: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return a.mul_add(b, c);
    }
    if a == 0.0 || b == 0.0 {
        return f32_add_ru(a * b, c);
    }
    if c == 0.0 {
        return f32_mul_ru(a, b);
    }
    pair_f32_ru(f64::from(a) * f64::from(b), f64::from(c))
}

/// Exact upward `f32` square root matching CUDA `__fsqrt_ru`.
#[inline]
pub fn f32_sqrt_ru(a: f32) -> f32 {
    if !a.is_finite() || a <= 0.0 {
        return a.sqrt();
    }
    let y = f64::from(a).sqrt() as f32;
    let y2 = f64::from(y) * f64::from(y);
    if y2 < f64::from(a) { y.next_up() } else { y }
}

/// Instruction-equivalent CPU mirror of `fwht64_norm_kernel`.
pub fn cuda_fwht64_norm(x_perp: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hidden = x_perp.len();
    assert!(hidden.is_multiple_of(256));
    let groups = hidden / 256;
    let mut x_rot = vec![0.0f32; hidden];
    let mut g_norms_up = vec![0.0f32; groups];
    let mut g_fwht_err_up = vec![0.0f32; groups];

    for g in 0..groups {
        let mut sm_in = [0.0f32; 4];
        let mut sm_rot = [0.0f32; 4];
        for w in 0..4 {
            let base = g * 256 + w * 64;
            let mut v0 = [0.0f32; 32];
            let mut v1 = [0.0f32; 32];
            let mut in_ss = [0.0f32; 32];
            let mut rot_ss = [0.0f32; 32];

            for lane in 0..32 {
                let a0 = x_perp[base + 2 * lane];
                let a1 = x_perp[base + 2 * lane + 1];
                in_ss[lane] = f32_fma_ru(a0, a0, f32_mul_ru(a1, a1));
                v0[lane] = a0 + a1;
                v1[lane] = a0 - a1;
            }
            for shift in 0..5 {
                let d = 1usize << shift;
                let mut n0 = [0.0f32; 32];
                let mut n1 = [0.0f32; 32];
                for lane in 0..32 {
                    let o0 = v0[lane ^ d];
                    let o1 = v1[lane ^ d];
                    let hi = (lane & d) != 0;
                    n0[lane] = if hi { o0 - v0[lane] } else { v0[lane] + o0 };
                    n1[lane] = if hi { o1 - v1[lane] } else { v1[lane] + o1 };
                }
                v0 = n0;
                v1 = n1;
            }
            for lane in 0..32 {
                v0[lane] *= 0.125f32;
                v1[lane] *= 0.125f32;
                x_rot[base + 2 * lane] = v0[lane];
                x_rot[base + 2 * lane + 1] = v1[lane];
                rot_ss[lane] = f32_fma_ru(v0[lane], v0[lane], f32_mul_ru(v1[lane], v1[lane]));
            }
            for shift in (0..5).rev() {
                let d = 1usize << shift;
                let mut ni = [0.0f32; 32];
                let mut nr = [0.0f32; 32];
                for lane in 0..32 {
                    ni[lane] = f32_add_ru(in_ss[lane], in_ss[lane ^ d]);
                    nr[lane] = f32_add_ru(rot_ss[lane], rot_ss[lane ^ d]);
                }
                in_ss = ni;
                rot_ss = nr;
            }
            sm_in[w] = in_ss[0];
            sm_rot[w] = rot_ss[0];
        }
        let g_in = f32_add_ru(
            f32_add_ru(sm_in[0], sm_in[1]),
            f32_add_ru(sm_in[2], sm_in[3]),
        );
        let g_rot = f32_add_ru(
            f32_add_ru(sm_rot[0], sm_rot[1]),
            f32_add_ru(sm_rot[2], sm_rot[3]),
        );
        let in_norm_up = f32_sqrt_ru(g_in);
        let rot_norm_up = f32_sqrt_ru(g_rot);
        let fwht_err = f32_add_ru(f32_mul_ru(GAMMA_6_F32_UP, in_norm_up), f32::from_bits(8));
        g_norms_up[g] = f32_add_ru(rot_norm_up, fwht_err);
        g_fwht_err_up[g] = fwht_err;
    }

    (x_rot, g_norms_up, g_fwht_err_up)
}

/// Scalar input bundle for `cuda_screen_row`.
#[derive(Clone, Copy, Debug)]
pub struct CudaScreenMeta {
    pub mu_x: f64,
    pub mu_x_err_up: f64,
    pub x_norm_up: f64,
    pub x_par_norm_up: f64,
    pub dx_total_up: f64,
    pub fp_gamma_h_up: f64,
}

/// Instruction-equivalent CPU mirror of `pca256_gumbel_screen_kernel` for one row.
pub fn cuda_screen_row(
    buf: &DeviceHeadBuffers,
    row: usize,
    x_par: &[f32],
    x_rot: &[f32],
    g_norms_up: &[f32],
    meta: CudaScreenMeta,
) -> CudaEvalTrace {
    assert_eq!(buf.group_size, 256);
    assert_eq!(buf.pca_dim, 256);
    assert_eq!(x_par.len(), 256);
    assert!(buf.pca_q.len() >= (row + 1) * 256);
    assert!(buf.hidden > 0 && buf.hidden.is_multiple_of(256));
    assert_eq!(x_rot.len(), buf.hidden);
    let groups = buf.hidden / 256;
    assert_eq!(g_norms_up.len(), groups);
    assert!(buf.res_codes.len() >= (row + 1) * (buf.hidden / 4));
    assert!(buf.res_scales.len() >= (row + 1) * groups);
    assert!(buf.res_errs.len() >= (row + 1) * groups);

    if buf.row_force_rescore[row] != 0 {
        return CudaEvalTrace {
            acc_par: 0.0,
            acc_perp: 0.0,
            abs_par: 0.0,
            abs_perp: 0.0,
            eval_par: f64::INFINITY,
            eval_perp: f64::INFINITY,
            real_par_dot: 0.0,
            real_perp_dot: 0.0,
            upper_logit: f32::INFINITY,
        };
    }

    let mut acc_par_l = [0.0f32; 32];
    let mut abs_par_l = [0.0f32; 32];
    let mut acc_perp_l = [0.0f32; 32];
    let mut abs_perp_l = [0.0f32; 32];
    let mut real_par_dot = 0.0f64;
    let mut real_perp_dot = 0.0f64;

    let ps = f64::from(buf.pca_scale[row]);
    let pq_base = row * 256;
    for lane in 0..32 {
        let mut ap = 0.0f32;
        let mut ab = 0.0f32;
        for k in 0..8 {
            let idx = lane + k * 32;
            let qf = f32::from(buf.pca_q[pq_base + idx]);
            let xv = x_par[idx];
            ap = qf.mul_add(xv, ap);
            ab = f32_fma_ru(qf.abs(), xv.abs(), ab);
            real_par_dot += ps * f64::from(qf) * f64::from(xv);
        }
        acc_par_l[lane] = ap;
        abs_par_l[lane] = ab;
    }

    let rc_base = row * (buf.hidden / 4);
    let rs_base = row * groups;
    let mut bnd_perp = 0.0f64;
    let mut scale_sum_up = 0.0f64;

    for (g, &gn) in g_norms_up.iter().enumerate() {
        let s = f32::from(buf.res_scales[rs_base + g]);
        let as_f = s.abs();
        scale_sum_up = f64_add_ru(scale_sum_up, f64::from(as_f));
        let unit_up = f64_mul_ru(
            f64::from(as_f).max(1.0 / 4_194_304.0),
            f64::from(buf.err_step),
        );
        let g_bnd = f64_mul_ru(
            f64_mul_ru(unit_up, f64::from(buf.res_errs[rs_base + g])),
            f64::from(gn),
        );
        bnd_perp = f64_add_ru(bnd_perp, g_bnd);

        for lane in 0..32 {
            let b_off = rc_base + g * 64 + lane * 2;
            let packed =
                u16::from(buf.res_codes[b_off]) | (u16::from(buf.res_codes[b_off + 1]) << 8);
            let x_off = g * 256 + lane * 8;
            let mut g_dot = 0.0f32;
            let mut g_abs = 0.0f32;
            for j in 0..8 {
                let code = ((packed >> (2 * j)) & 3) as usize;
                let lv = LM2_CENTERS[code];
                let xr = x_rot[x_off + j];
                g_dot = lv.mul_add(xr, g_dot);
                g_abs = f32_fma_ru(lv.abs(), xr.abs(), g_abs);
                real_perp_dot += f64::from(s) * f64::from(lv) * f64::from(xr);
            }
            acc_perp_l[lane] = s.mul_add(g_dot, acc_perp_l[lane]);
            abs_perp_l[lane] = f32_fma_ru(as_f, g_abs, abs_perp_l[lane]);
        }
    }

    // Exact 5-stage butterfly warp reduction matching `__shfl_xor_sync`.
    for shift in (0..5).rev() {
        let d = 1usize << shift;
        let mut nap = [0.0f32; 32];
        let mut npp = [0.0f32; 32];
        let mut nab = [0.0f32; 32];
        let mut npb = [0.0f32; 32];
        for lane in 0..32 {
            nap[lane] = acc_par_l[lane] + acc_par_l[lane ^ d];
            npp[lane] = acc_perp_l[lane] + acc_perp_l[lane ^ d];
            nab[lane] = f32_add_ru(abs_par_l[lane], abs_par_l[lane ^ d]);
            npb[lane] = f32_add_ru(abs_perp_l[lane], abs_perp_l[lane ^ d]);
        }
        acc_par_l = nap;
        acc_perp_l = npp;
        abs_par_l = nab;
        abs_perp_l = npb;
    }

    let acc_par = acc_par_l[0];
    let acc_perp = acc_perp_l[0];
    let abs_par = abs_par_l[0];
    let abs_perp = abs_perp_l[0];

    let a_par = f64::from(acc_par) * ps;
    let a_perp = f64::from(acc_perp);
    let s1 = meta.mu_x + a_par;
    let est = s1 + a_perp;

    let abs_acc_par_ps = f64_mul_ru(f64::from(acc_par).abs(), ps.abs());
    let err_a_par_d = f64_add_ru(f64_mul_ru(U64_UNIT, abs_acc_par_ps), ETA64_UP);
    let err_s1_d = f64_add_ru(
        f64_mul_ru(U64_UNIT, f64_add_ru(meta.mu_x.abs(), a_par.abs())),
        ETA64_UP,
    );
    let err_est_d = f64_add_ru(
        f64_mul_ru(U64_UNIT, f64_add_ru(s1.abs(), a_perp.abs())),
        ETA64_UP,
    );
    let err_d_sum = f64_add_ru(err_a_par_d, f64_add_ru(err_s1_d, err_est_d));

    let eval_par_inner = f64_add_ru(
        f64_mul_ru(f64::from(GAMMA_14_F32_UP), f64::from(abs_par)),
        f64_mul_ru(288.0, ETA32_HALF),
    );
    let eval_par = f64_mul_ru(ps.abs(), eval_par_inner);

    let sub_ops_perp = f64_add_ru(f64_mul_ru(256.0, scale_sum_up), (32 * groups + 31) as f64);
    let sub_perp = f64_mul_ru(
        f64_add_ru(1.0, f64::from(GAMMA_256_F32_UP)),
        f64_mul_ru(sub_ops_perp, ETA32_HALF),
    );
    let eval_perp = f64_add_ru(
        f64_mul_ru(f64::from(GAMMA_256_F32_UP), f64::from(abs_perp)),
        sub_perp,
    );

    let b_par = f64_mul_ru(f64::from(buf.pca_delta_up[row]), meta.x_par_norm_up);
    let wn = f64::from(buf.row_norm_up[row]);
    let prod = f64_mul_ru(wn, meta.x_norm_up);
    let b_bf16 = f64_add_ru(
        f64_mul_ru(meta.fp_gamma_h_up, prod),
        f64_mul_ru(
            f64_add_ru(1.0, meta.fp_gamma_h_up),
            f64_mul_ru(buf.hidden as f64, ETA32_HALF),
        ),
    );
    let b_orth = f64_add_ru(
        f64_mul_ru(f64::from(buf.row_dr_norm_up[row]), meta.x_norm_up),
        f64_mul_ru(f64::from(buf.row_aux_norm_up[row]), meta.dx_total_up),
    );
    let total_b = f64_add_ru(
        f64_add_ru(b_par, bnd_perp),
        f64_add_ru(
            f64_add_ru(b_orth, b_bf16),
            f64_add_ru(
                f64_add_ru(meta.mu_x_err_up, err_d_sum),
                f64_add_ru(eval_par, eval_perp),
            ),
        ),
    );

    let overflow_guard =
        groups > 240 || f64_mul_ru(prod, f64_add_ru(1.0, meta.fp_gamma_h_up)) >= 3.402_823_4e38;
    let upper_z = if overflow_guard || !est.is_finite() || !total_b.is_finite() {
        f64::INFINITY
    } else {
        f64_add_ru(est, total_b)
    };

    CudaEvalTrace {
        acc_par,
        acc_perp,
        abs_par,
        abs_perp,
        eval_par,
        eval_perp,
        real_par_dot,
        real_perp_dot,
        upper_logit: f64_f32_ru(upper_z),
    }
}
