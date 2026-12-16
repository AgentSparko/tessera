//! Host rotary scaling. Formulas follow HF `modeling_rope_utils.py`.

use serde::Deserialize;
use std::f64::consts::TAU;
use tessera_trace::{DimExpr, DimName, Embed, Model, Pairs, Tensor};

/// Host rotary tables: two when scaled, else none.
pub const ROPE_TABLES: DimName = DimName::named("RopeTables");
/// Rows of a rotary table, one per position.
pub const ROPE_POS: DimName = DimName::named("RopePos");
/// Rotated pairs per head.
pub const ROPE_HALF: DimName = DimName::named("RopeHalf");

/// Table sizes over `rope` channels and `positions` rows.
pub fn table_dims(scaled: bool, rope: u64, positions: u64) -> [(DimName, u64); 3] {
    let count = if scaled { 2 } else { 0 };
    [
        (ROPE_TABLES, count),
        (ROPE_POS, positions),
        (ROPE_HALF, rope / 2),
    ]
}

/// Cos and sin rows at `positions`, when there are `tables`.
pub fn look_up(m: &Model, positions: &Tensor, tables: &[Embed]) -> Option<[Tensor; 2]> {
    match tables {
        [] => None,
        [cos, sin] => Some([cos, sin].map(|t| m.embed(positions, t))),
        _ => panic!("rotary tables come as cos and sin"),
    }
}

/// The keys of a `rope_scaling` (or `rope_parameters`) object.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Params {
    pub rope_type: Option<String>,
    /// Older releases name the kind `type`.
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub rope_theta: Option<f32>,
    pub factor: Option<f64>,
    pub original_max_position_embeddings: Option<u64>,
    pub attention_factor: Option<f64>,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
    pub beta_fast: Option<f64>,
    pub beta_slow: Option<f64>,
    pub truncate: Option<bool>,
    pub low_freq_factor: Option<f64>,
    pub high_freq_factor: Option<f64>,
}

impl Params {
    /// The scaling kind. A missing name is an error.
    pub fn name(&self) -> Result<&str, String> {
        let name = self.rope_type.as_deref().or(self.kind.as_deref());
        name.ok_or_else(|| "rope scaling without rope_type".to_string())
    }

    pub fn factor(&self) -> Result<f64, String> {
        self.factor
            .ok_or_else(|| "rope scaling without factor".to_string())
    }
}

/// The unscaled rotation a scaling kind starts from.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub theta: f64,
    /// Rotated channels: twice the frequency count.
    pub dim: u64,
    /// `max_position_embeddings`, when the config sets it.
    pub max_positions: Option<u64>,
}

impl Base {
    /// `theta ^ (-2i / dim)` per pair `i`, in f32 as HF.
    pub fn inv_freq(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity((self.dim / 2) as usize);
        for i in (0..self.dim).step_by(2) {
            let exp = (i as f32) / (self.dim as f32);
            out.push(1.0 / f64::from((self.theta as f32).powf(exp)));
        }
        out
    }
}

/// Frequencies per pair, and the factor on cos and sin.
#[derive(Clone, Debug, PartialEq)]
pub struct Scaled {
    pub inv_freq: Vec<f64>,
    pub attention: f64,
}

impl Scaled {
    /// `[positions, pairs]` cos and sin tables, times `attention`.
    pub fn tables(&self, positions: u64) -> [Vec<f32>; 2] {
        let n = positions as usize * self.inv_freq.len();
        let (mut cos, mut sin) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for p in 0..positions {
            for &f in &self.inv_freq {
                let (s, c) = (p as f64 * f).sin_cos();
                cos.push((c * self.attention) as f32);
                sin.push((s * self.attention) as f32);
            }
        }
        [cos, sin]
    }
}

/// One scaling kind, keyed by its `rope_type`.
struct Kind {
    name: &'static str,
    scale: fn(&Params, &Base) -> Result<Scaled, String>,
}

const KINDS: [Kind; 4] = [
    Kind {
        name: "default",
        scale: |_, b| Ok(plain(b.inv_freq())),
    },
    Kind {
        name: "linear",
        scale: linear,
    },
    Kind {
        name: "yarn",
        scale: yarn,
    },
    Kind {
        name: "llama3",
        scale: llama3,
    },
];

/// The scaled rotation `p` describes over `base`. Unknown kinds fail.
pub fn scale(p: &Params, base: &Base) -> Result<Scaled, String> {
    let name = p.name()?;
    for kind in &KINDS {
        if kind.name == name {
            return (kind.scale)(p, base).map_err(|e| format!("{name} rope scaling: {e}"));
        }
    }
    let known: Vec<_> = KINDS.iter().map(|k| k.name).collect();
    Err(format!(
        "unsupported rope scaling {name}. Known: {}",
        known.join(", ")
    ))
}

fn plain(inv_freq: Vec<f64>) -> Scaled {
    Scaled {
        inv_freq,
        attention: 1.0,
    }
}

fn linear(p: &Params, b: &Base) -> Result<Scaled, String> {
    let factor = p.factor()?;
    Ok(plain(b.inv_freq().iter().map(|f| f / factor).collect()))
}

/// The pretrained context. HF falls back to `max_position_embeddings`.
fn original(p: &Params, b: &Base) -> Result<f64, String> {
    let original = p.original_max_position_embeddings.or(b.max_positions);
    Ok(original.ok_or("no original_max_position_embeddings")? as f64)
}

/// YaRN's attention factor for `scale` and weight `mscale`.
pub fn yarn_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        return 1.0;
    }
    0.1 * mscale * scale.ln() + 1.0
}

fn yarn(p: &Params, b: &Base) -> Result<Scaled, String> {
    let original = original(p, b)?;
    let factor = match (p.factor, b.max_positions) {
        (Some(f), _) => f,
        (None, Some(max)) => max as f64 / original,
        (None, None) => return Err("no factor".into()),
    };
    let attention = match (p.attention_factor, p.mscale, p.mscale_all_dim) {
        (Some(a), _, _) => a,
        (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => {
            yarn_mscale(factor, m) / yarn_mscale(factor, all)
        }
        _ => yarn_mscale(factor, 1.0),
    };
    // HF treats zero as unset here.
    let beta_fast = p.beta_fast.filter(|&v| v != 0.0).unwrap_or(32.0);
    let beta_slow = p.beta_slow.filter(|&v| v != 0.0).unwrap_or(1.0);
    let dim = b.dim as f64;
    let correction =
        |rotations: f64| dim * (original / (rotations * TAU)).ln() / (2.0 * b.theta.ln());
    let (mut low, mut high) = (correction(beta_fast), correction(beta_slow));
    if p.truncate.unwrap_or(true) {
        (low, high) = (low.floor(), high.ceil());
    }
    let low = low.max(0.0);
    let mut high = high.min(dim - 1.0);
    if low == high {
        high += 0.001;
    }
    let mut inv_freq = b.inv_freq();
    for (i, f) in inv_freq.iter_mut().enumerate() {
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let extrapolated = 1.0 - ramp;
        *f = (*f / factor) * (1.0 - extrapolated) + *f * extrapolated;
    }
    Ok(Scaled {
        inv_freq,
        attention,
    })
}

fn llama3(p: &Params, b: &Base) -> Result<Scaled, String> {
    let factor = p.factor()?;
    let low = p.low_freq_factor.ok_or("no low_freq_factor")?;
    let high = p.high_freq_factor.ok_or("no high_freq_factor")?;
    let original = original(p, b)?;
    let (low_wavelen, high_wavelen) = (original / low, original / high);
    let mut inv_freq = b.inv_freq();
    for f in &mut inv_freq {
        let wavelen = TAU / *f;
        if wavelen > low_wavelen {
            *f /= factor;
        } else if wavelen >= high_wavelen {
            let smooth = (original / wavelen - low) / (high - low);
            *f = (1.0 - smooth) * *f / factor + smooth * *f;
        }
    }
    Ok(plain(inv_freq))
}

/// Turns `x` pairs by `lead ++ [half]` cos and sin rows.
pub fn rope_by_table(
    x: &Tensor,
    [cos, sin]: [&Tensor; 2],
    lead: &[DimExpr],
    (half, pairs): (DimExpr, Pairs),
) -> Tensor {
    let dims = &x.ty().shape.0;
    let mid = &dims[lead.len()..dims.len() - 1];
    let outer: Vec<DimExpr> = dims[..dims.len() - 1].to_vec();
    let two = DimExpr::Const(2);
    let one = DimExpr::Const(1);
    // Pair axis from the end, `x` shape, table row shape.
    let (axis, split, row) = match pairs {
        Pairs::Adjacent => (1, [half.clone(), two], [half.clone(), one]),
        Pairs::Halves => (2, [two, half.clone()], [one, half.clone()]),
    };
    let with = |head: &[DimExpr], tail: [DimExpr; 2]| -> Vec<DimExpr> {
        head.iter().cloned().chain(tail).collect()
    };
    let split = x.reshape(with(&outer, split));
    let at = outer.len() as u32 + 2 - axis;
    let (a, b) = (split.slice(at, 0u64, 1u64), split.slice(at, 1u64, 1u64));
    let spread = |t: &Tensor| {
        let ones = mid.iter().map(|_| DimExpr::Const(1));
        let head: Vec<DimExpr> = lead.iter().cloned().chain(ones).collect();
        let mut t = t.reshape(with(&head, row.clone()));
        for (i, d) in mid.iter().enumerate() {
            t = t.expand(lead.len() as u32 + i as u32, d.clone());
        }
        t
    };
    let (c, s) = (spread(cos), spread(sin));
    let first = a.mul(&c).add(&b.mul(&s).scale(-1.0));
    let second = b.mul(&c).add(&a.mul(&s));
    let joined = first.concat(&second);
    joined.reshape(outer.into_iter().chain([half * 2u64]).collect::<Vec<_>>())
}
