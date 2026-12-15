//! State, matrix, norm, RoPE, and Conv1D helpers for split-trunk flush.

use crate::math::{Rng, dot_f32};
use tessera_models_moe::bailing::{self, Mixing};

pub(crate) const LING_LAYERS: usize = 72;
pub(crate) const LING_SPLIT_LAYER: usize = 48;
pub(crate) const LING_MLA_EVERY: usize = 8;
pub(crate) const LING_CONV_WINDOW: usize = 4;

/// Compact 72-layer KDA and MLA schedule configuration.
#[derive(Clone, Debug)]
pub(crate) struct TrunkConfig {
    pub layers: usize,
    pub split_layer: usize,
    pub mla_every: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub kv_latent: usize,
    pub nope: usize,
    pub rope: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub conv_window: usize,
    pub gate_lower_bound: f32,
    pub eps: f32,
}

impl TrunkConfig {
    /// Compact 72-layer Ling mixer schedule (`63 KDA + 9 MLA`).
    pub(crate) fn ling72_compact() -> Self {
        Self {
            layers: LING_LAYERS,
            split_layer: LING_SPLIT_LAYER,
            mla_every: LING_MLA_EVERY,
            hidden: 16,
            heads: 2,
            head_dim: 8,
            kv_latent: 8,
            nope: 4,
            rope: 4,
            ffn: 16,
            vocab: 32,
            conv_window: LING_CONV_WINDOW,
            gate_lower_bound: -5.0,
            eps: 1e-6,
        }
    }

    /// Mixer kind at layer `l`, matching `bailing::Config::ling32_flash`.
    pub(crate) fn mixer(&self, l: usize) -> Mixing {
        let tail = (self.layers / self.mla_every) * self.mla_every;
        if (l + 1).is_multiple_of(self.mla_every) || l >= tail {
            Mixing::Mla
        } else {
            Mixing::Kda
        }
    }

    /// Verifies exact 72-layer mixer-type schedule parity against `bailing::Config::ling32_flash`.
    pub(crate) fn matches_bailing(&self) -> bool {
        let cfg = bailing::Config::ling32_flash(1, 64);
        if cfg.layers.len() != self.layers {
            return false;
        }
        for l in 0..self.layers {
            if cfg.layers[l] != self.mixer(l) {
                return false;
            }
        }
        true
    }
}

/// Matrix stored row-major `[rows, cols]`.
#[derive(Clone, Debug)]
pub(crate) struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub(crate) fn random(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            data.push(rng.normal() * scale);
        }
        Self { rows, cols, data }
    }

    pub(crate) fn mul_vec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            out.push(dot_f32(row, x));
        }
        out
    }
}

/// Mutable KDA state: conv histories and `[H, D, D]` state.
#[derive(Clone, Debug)]
pub(crate) struct KdaState {
    pub conv: [Vec<Vec<f32>>; 3],
    pub s: Vec<Vec<f32>>,
}

/// Mutable KV cache for one Gated MLA layer.
#[derive(Clone, Debug)]
pub(crate) struct MlaState {
    pub c_kv: Vec<Vec<f32>>,
    pub k_pe: Vec<Vec<f32>>,
}

/// Per-layer recurrent and KV state across all layers.
#[derive(Clone, Debug)]
pub(crate) struct TrunkState {
    pub kda: Vec<Option<KdaState>>,
    pub mla: Vec<Option<MlaState>>,
}

impl TrunkState {
    pub(crate) fn new(cfg: &TrunkConfig) -> Self {
        let qkv_dim = cfg.heads * cfg.head_dim;
        let hist = cfg.conv_window - 1;
        let mut kda = Vec::with_capacity(cfg.layers);
        let mut mla = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            match cfg.mixer(l) {
                Mixing::Kda => {
                    kda.push(Some(KdaState {
                        conv: std::array::from_fn(|_| vec![vec![0.0f32; qkv_dim]; hist]),
                        s: vec![vec![0.0f32; cfg.head_dim * cfg.head_dim]; cfg.heads],
                    }));
                    mla.push(None);
                }
                Mixing::Mla => {
                    kda.push(None);
                    mla.push(Some(MlaState {
                        c_kv: Vec::new(),
                        k_pe: Vec::new(),
                    }));
                }
            }
        }
        Self { kda, mla }
    }

    pub(crate) fn snap_bottom(&self, split: usize) -> Self {
        Self {
            kda: self.kda[..split].to_vec(),
            mla: self.mla[..split].to_vec(),
        }
    }

    pub(crate) fn restore_bottom(&mut self, snap: &Self) {
        let split = snap.kda.len();
        self.kda[..split].clone_from_slice(&snap.kda);
        self.mla[..split].clone_from_slice(&snap.mla);
    }
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(x[i] * inv * gamma[i]);
    }
    out
}

pub(crate) fn apply_rope(v: &[f32], pos: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    let pairs = v.len() / 2;
    for p in 0..pairs {
        let freq = 1.0f32 / (10_000.0f32).powf((2 * p) as f32 / (v.len() as f32));
        let ang = (pos as f32) * freq;
        let (s, c) = ang.sin_cos();
        let x0 = v[2 * p];
        let x1 = v[2 * p + 1];
        out[2 * p] = x0 * c - x1 * s;
        out[2 * p + 1] = x0 * s + x1 * c;
    }
    out
}

pub(crate) fn l2_head_norm(v: &mut [f32], heads: usize, dim: usize, scale: f32) {
    for h in 0..heads {
        let slice = &mut v[h * dim..(h + 1) * dim];
        let mut ss = 0.0f32;
        for &x in slice.iter() {
            ss += x * x;
        }
        let inv = scale / (ss + 1e-6).sqrt();
        for x in slice.iter_mut() {
            *x *= inv;
        }
    }
}

/// Causal depthwise Conv1D step updating `hist`.
pub(crate) fn conv_step(
    raw: &[f32],
    taps: &[f32],
    hist: &mut [Vec<f32>],
    window: usize,
) -> Vec<f32> {
    let dim = raw.len();
    let mut out = vec![0.0f32; dim];
    let past = window - 1;
    for d in 0..dim {
        let mut acc = 0.0f32;
        for t in 0..past {
            acc += hist[t][d] * taps[d * window + t];
        }
        acc += raw[d] * taps[d * window + past];
        out[d] = silu(acc);
    }
    if past > 0 {
        hist.rotate_left(1);
        hist[past - 1].copy_from_slice(raw);
    }
    out
}

/// Read-only batched causal Conv1D pass (does not mutate `hist`).
pub(crate) fn conv_batch_probe(
    raw_rows: &[Vec<f32>],
    taps: &[f32],
    hist: &[Vec<f32>],
    window: usize,
) -> Vec<Vec<f32>> {
    let m = raw_rows.len();
    let dim = raw_rows[0].len();
    let past = window - 1;
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let mut y = vec![0.0f32; dim];
        for d in 0..dim {
            let mut acc = 0.0f32;
            for t in 0..window {
                let back = past - t;
                let sample = if r >= back {
                    raw_rows[r - back][d]
                } else {
                    hist[past - (back - r)][d]
                };
                acc += sample * taps[d * window + t];
            }
            y[d] = silu(acc);
        }
        out.push(y);
    }
    out
}

/// Commits `accept` rows of raw conv inputs into `hist`.
pub(crate) fn conv_commit(
    raw_rows: &[Vec<f32>],
    hist: &mut [Vec<f32>],
    window: usize,
    accept: usize,
) {
    let past = window - 1;
    if accept > 0 && past > 0 {
        let mut combined: Vec<Vec<f32>> = Vec::with_capacity(past + accept);
        combined.extend_from_slice(hist);
        combined.extend_from_slice(&raw_rows[..accept]);
        let start = combined.len() - past;
        for t in 0..past {
            hist[t].copy_from_slice(&combined[start + t]);
        }
    }
}

/// Accumulates max finite difference without swallowing `NaN` or infinities.
#[inline]
pub(crate) fn acc_abs_diff(acc: f32, x: f32, y: f32) -> f32 {
    if !acc.is_finite() || !x.is_finite() || !y.is_finite() {
        return f32::INFINITY;
    }
    let d = (x - y).abs();
    if !d.is_finite() {
        f32::INFINITY
    } else {
        acc.max(d)
    }
}

/// Computes max KDA, conv, and MLA state diffs strictly.
pub(crate) fn diff_states(a: &TrunkState, b: &TrunkState) -> (f32, f32, f32) {
    if a.kda.len() != b.kda.len() || a.mla.len() != b.mla.len() || a.kda.len() != a.mla.len() {
        return (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    }
    let mut max_kda = 0.0f32;
    let mut max_conv = 0.0f32;
    let mut max_mla = 0.0f32;
    for l in 0..a.kda.len() {
        match (&a.kda[l], &b.kda[l]) {
            (Some(ka), Some(kb)) => {
                if ka.s.len() != kb.s.len() {
                    max_kda = f32::INFINITY;
                } else {
                    for h in 0..ka.s.len() {
                        if ka.s[h].len() != kb.s[h].len() {
                            max_kda = f32::INFINITY;
                        } else {
                            for i in 0..ka.s[h].len() {
                                max_kda = acc_abs_diff(max_kda, ka.s[h][i], kb.s[h][i]);
                            }
                        }
                    }
                }
                for c in 0..3 {
                    if ka.conv[c].len() != kb.conv[c].len() {
                        max_conv = f32::INFINITY;
                    } else {
                        for t in 0..ka.conv[c].len() {
                            if ka.conv[c][t].len() != kb.conv[c][t].len() {
                                max_conv = f32::INFINITY;
                            } else {
                                for i in 0..ka.conv[c][t].len() {
                                    max_conv =
                                        acc_abs_diff(max_conv, ka.conv[c][t][i], kb.conv[c][t][i]);
                                }
                            }
                        }
                    }
                }
            }
            (None, None) => {}
            _ => {
                max_kda = f32::INFINITY;
                max_conv = f32::INFINITY;
            }
        }
        match (&a.mla[l], &b.mla[l]) {
            (Some(ma), Some(mb)) => {
                if ma.c_kv.len() != ma.k_pe.len()
                    || mb.c_kv.len() != mb.k_pe.len()
                    || ma.c_kv.len() != mb.c_kv.len()
                {
                    max_mla = f32::INFINITY;
                } else {
                    for t in 0..ma.c_kv.len() {
                        if ma.c_kv[t].len() != mb.c_kv[t].len()
                            || ma.k_pe[t].len() != mb.k_pe[t].len()
                        {
                            max_mla = f32::INFINITY;
                        } else {
                            for i in 0..ma.c_kv[t].len() {
                                max_mla = acc_abs_diff(max_mla, ma.c_kv[t][i], mb.c_kv[t][i]);
                            }
                            for i in 0..ma.k_pe[t].len() {
                                max_mla = acc_abs_diff(max_mla, ma.k_pe[t][i], mb.k_pe[t][i]);
                            }
                        }
                    }
                }
            }
            (None, None) => {}
            _ => {
                max_mla = f32::INFINITY;
            }
        }
    }
    (max_kda, max_conv, max_mla)
}

/// Checks bitwise F32 slice equality using `to_bits`.
#[inline]
pub(crate) fn slice_bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Checks bitwise equality of all F32 buffers in `TrunkState`.
pub(crate) fn states_bit_eq(a: &TrunkState, b: &TrunkState) -> bool {
    if a.kda.len() != b.kda.len() || a.mla.len() != b.mla.len() || a.kda.len() != a.mla.len() {
        return false;
    }
    for l in 0..a.kda.len() {
        match (&a.kda[l], &b.kda[l]) {
            (Some(ka), Some(kb)) => {
                if ka.s.len() != kb.s.len()
                    || !ka.s.iter().zip(&kb.s).all(|(x, y)| slice_bit_eq(x, y))
                {
                    return false;
                }
                for c in 0..3 {
                    if ka.conv[c].len() != kb.conv[c].len()
                        || !ka.conv[c]
                            .iter()
                            .zip(&kb.conv[c])
                            .all(|(x, y)| slice_bit_eq(x, y))
                    {
                        return false;
                    }
                }
            }
            (None, None) => {}
            _ => return false,
        }
        match (&a.mla[l], &b.mla[l]) {
            (Some(ma), Some(mb)) => {
                if ma.c_kv.len() != ma.k_pe.len()
                    || mb.c_kv.len() != mb.k_pe.len()
                    || ma.c_kv.len() != mb.c_kv.len()
                    || !ma
                        .c_kv
                        .iter()
                        .zip(&mb.c_kv)
                        .all(|(x, y)| slice_bit_eq(x, y))
                    || !ma
                        .k_pe
                        .iter()
                        .zip(&mb.k_pe)
                        .all(|(x, y)| slice_bit_eq(x, y))
                {
                    return false;
                }
            }
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

/// Checks `+0.0` vs `-0.0` numeric diff against `to_bits()` equality.
pub(crate) fn check_zero_state() -> (f32, bool) {
    let a = TrunkState {
        kda: vec![None],
        mla: vec![Some(MlaState {
            c_kv: vec![vec![0.0f32]],
            k_pe: vec![vec![0.0f32]],
        })],
    };
    let b = TrunkState {
        kda: vec![None],
        mla: vec![Some(MlaState {
            c_kv: vec![vec![-0.0f32]],
            k_pe: vec![vec![0.0f32]],
        })],
    };
    let (_, _, dm) = diff_states(&a, &b);
    (dm, states_bit_eq(&a, &b))
}
