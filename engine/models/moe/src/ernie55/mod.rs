//! ERNIE 5.5 Flash: 4-stream Sinkhorn mHC, HCA/MLA-DSA, Latent MoE.

mod moe;
pub use crate::kimi_k31::Index;
pub use moe::{FfnBlock, Moe, RotatedMoe, Routed};

use tessera_models_core::shared::Indexer;
use tessera_models_core::shared::{HyperWeights, ROPE, Stack, Steps, cat, hc_post, part, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, Graph, Kept, Linear, Mask, Model, Norm,
    Pairs, PathSeg, Role, Size, Tensor, TensorType, Vector, Weights, pick, step_ports, tokens,
};

const HC: DimName = DimName::named("Hc");
const HC_MAP: DimName = DimName::named("HcMap");
const HCA_NOPE: DimName = DimName::named("HcaNope");
const ROPE_POS: DimName = DimName::named("RopePos");
const ROPE_HALF: DimName = DimName::named("RopeHalf");
const Q_LATENT: DimName = DimName::named("QLatent");
const O_GROUPS: DimName = DimName::named("OGroups");
const O_RANK: DimName = DimName::named("ORank");
const O_GROUP_IN: DimName = DimName::named("OGroupIn");
const VHA_RANK: DimName = DimName::named("VhaRank");
const MLA_HEADS: DimName = DimName::named("MlaHeads");
const MLA_Q_LATENT: DimName = DimName::named("MlaQLatent");
const MLA_LATENT: DimName = DimName::named("MlaLatent");
const MLA_NOPE: DimName = DimName::named("MlaNope");
const MLA_V_DIM: DimName = DimName::named("MlaVDim");
const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_NOPE: DimName = DimName::named("IndexNope");
const INDEX_KEEP: DimName = DimName::named("IndexKeep");
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const SHARED_FFN: DimName = DimName::named("SharedFfn");
const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");
const COMP_RATIO: DimName = DimName::named("CompRatio");
const HCA_STATE: DimName = DimName::named("HcaState");

/// Token mixer kind per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    Hca,
    Mla,
}

/// YaRN rotary scaling parameters for HCA layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub original_max_position: u64,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// HCA `heads` and `head_dim`, routed expert `ffn`.
    pub stack: Stack,
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub routed_hidden: u64,
    pub experts: u64,
    pub top_k: u64,
    pub hca_nope: u64,
    pub rope: u64,
    pub q_latent: u64,
    pub o_groups: u64,
    pub o_rank: u64,
    pub vha_rank: u64,
    pub compress_ratio: u64,
    pub sliding_window: u64,
    pub hca_rope_theta: f32,
    pub hca_yarn: Option<Yarn>,
    pub mla_heads: u64,
    pub mla_q_latent: u64,
    pub mla_latent: u64,
    pub mla_nope: u64,
    pub mla_v_dim: u64,
    pub mla_rope_theta: f32,
    pub index: Option<Index>,
    pub hc_mult: u64,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: u64,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub multimax: bool,
    pub layers: Vec<Mixing>,
    pub eps: f32,
}

impl Config {
    /// ERNIE 5.5 Flash at released sizes.
    pub fn ernie55_flash(max_seqs: u64, max_context: u64) -> Self {
        let mut layers = vec![Mixing::Hca; 43];
        for l in (7..43).step_by(7) {
            layers[l] = Mixing::Mla;
        }
        Self {
            stack: Stack::sized([201_216, 4096, 43, 64, 512, 2048], max_seqs, max_context),
            dense_layers: 1,
            dense_ffn: 14_336,
            shared_ffn: 2048,
            routed_hidden: 2048,
            experts: 512,
            top_k: 10,
            hca_nope: 448,
            rope: 64,
            q_latent: 1024,
            o_groups: 8,
            o_rank: 1024,
            vha_rank: 16,
            compress_ratio: 128,
            sliding_window: 128,
            hca_rope_theta: 160_000.0,
            hca_yarn: Some(Yarn {
                factor: 16.0,
                original_max_position: 65_536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
            mla_heads: 64,
            mla_q_latent: 1024,
            mla_latent: 512,
            mla_nope: 192,
            mla_v_dim: 256,
            mla_rope_theta: 8_000_000.0,
            index: Some(Index {
                heads: 64,
                dim: 128,
                keep: 2048,
            }),
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            multimax: true,
            layers,
            eps: 1e-6,
        }
    }

    /// Two-layer test config covering HCA, MLA-DSA, mHC, Latent MoE.
    pub fn ernie55_small() -> Self {
        Self {
            stack: Stack::sized([64, 128, 2, 4, 32, 128], 2, 16),
            dense_layers: 1,
            dense_ffn: 64,
            shared_ffn: 64,
            routed_hidden: 128,
            experts: 8,
            top_k: 2,
            hca_nope: 16,
            rope: 16,
            q_latent: 32,
            o_groups: 2,
            o_rank: 32,
            vha_rank: 4,
            compress_ratio: 4,
            sliding_window: 4,
            mla_heads: 4,
            mla_q_latent: 32,
            mla_latent: 32,
            mla_nope: 16,
            mla_v_dim: 16,
            index: Some(Index {
                heads: 4,
                dim: 32,
                keep: 4,
            }),
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            layers: vec![Mixing::Hca, Mixing::Mla],
            ..Self::ernie55_flash(2, 16)
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let hc_map = 2 * self.hc_mult + self.hc_mult * self.hc_mult;
        let o_group_in = (self.stack.heads / self.o_groups) * self.stack.head_dim;
        let ratio = self.compress_ratio.max(1);
        let hca_state = self.stack.max_context / ratio + 2 * ratio;
        let mut own = vec![
            (HC, self.hc_mult),
            (HC_MAP, hc_map),
            (HCA_NOPE, self.hca_nope),
            (ROPE, self.rope),
            (ROPE_POS, self.stack.max_context),
            (ROPE_HALF, self.rope / 2),
            (Q_LATENT, self.q_latent),
            (O_GROUPS, self.o_groups),
            (O_RANK, self.o_rank),
            (O_GROUP_IN, o_group_in),
            (VHA_RANK, self.vha_rank),
            (COMP_RATIO, ratio),
            (HCA_STATE, hca_state),
            (MLA_HEADS, self.mla_heads),
            (MLA_Q_LATENT, self.mla_q_latent),
            (MLA_LATENT, self.mla_latent),
            (MLA_NOPE, self.mla_nope),
            (MLA_V_DIM, self.mla_v_dim),
            (DENSE_FFN, self.dense_ffn),
            (SHARED_FFN, self.shared_ffn),
            (ROUTED_HIDDEN, self.routed_hidden),
            (Experts, self.experts),
            (TopK, self.top_k),
        ];
        if let Some(ix) = &self.index {
            own.extend([
                (INDEX_HEADS, ix.heads),
                (INDEX_DIM, ix.dim),
                (INDEX_NOPE, ix.dim.saturating_sub(self.rope)),
                (INDEX_KEEP, ix.keep),
            ]);
        }
        self.stack.dims(&own)
    }
}

/// Precomputed `[max_context, rope / 2]` cos/sin tables for HCA RoPE.
pub fn hca_rope_tables(c: &Config) -> [Vec<f32>; 2] {
    let (max_pos, dim) = (c.stack.max_context as usize, c.rope as usize);
    let (half, base) = (dim / 2, c.hca_rope_theta as f64);
    let corr = |r: f64, mp: f64| {
        (dim as f64 * (mp / (r * std::f64::consts::TAU)).ln()) / (2.0 * base.ln())
    };
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| {
            let extrap = base.powf(-((2 * i) as f64) / dim as f64);
            match c.hca_yarn {
                Some(y) if y.factor > 1.0 => {
                    let mp = y.original_max_position as f64;
                    let low = corr(y.beta_fast as f64, mp).floor().max(0.0);
                    let mut high = corr(y.beta_slow as f64, mp).ceil().min((dim - 1) as f64);
                    if (high - low).abs() < f64::EPSILON {
                        high += 0.001;
                    }
                    let m = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    (extrap / y.factor as f64) * (1.0 - m) + extrap * m
                }
                _ => extrap,
            }
        })
        .collect();
    let (mut cos, mut sin) = (
        Vec::with_capacity(max_pos * half),
        Vec::with_capacity(max_pos * half),
    );
    for p in 0..max_pos {
        for &f in &inv_freq {
            let (s, c) = (p as f64 * f).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    [cos, sin]
}

/// Sinkhorn mHC projection and scaling parameters.
#[derive(Weights)]
pub struct Mhc {
    #[shape(HC * Hidden, HC_MAP)]
    pub mapping_proj: Linear,
    #[shape(1)]
    pub alpha_pre: Vector,
    #[shape(1)]
    pub alpha_post: Vector,
    #[shape(1)]
    pub alpha_res: Vector,
    #[shape(HC_MAP)]
    pub bias: Vector,
}

/// Output logit multimax transform parameters.
#[derive(Weights)]
pub struct Multimax {
    #[shape(4)]
    pub ranges: Vector,
    #[shape(4)]
    pub ts: Vector,
}

/// Hierarchical compressed attention with VHA postmix and grouped output.
#[derive(Weights)]
pub struct Hca {
    #[shape(Hidden, HeadDim)]
    pub kv_proj: Linear,
    #[shape(HeadDim)]
    pub kv_norm: Norm,
    #[shape(Heads)]
    pub sinks: Vector,
    #[shape(Hidden, HeadDim)]
    pub comp_kv: Linear,
    #[shape(Hidden, HeadDim)]
    pub comp_gate: Linear,
    #[shape(COMP_RATIO, HeadDim)]
    pub comp_ape: Embed,
    #[shape(HeadDim)]
    pub comp_norm: Vector,
    #[shape(Hidden, Q_LATENT)]
    pub q_down: Linear,
    #[shape(Q_LATENT)]
    pub q_norm: Norm,
    #[shape(Q_LATENT, Heads * HeadDim)]
    pub q_up: Linear,
    #[shape(Q_LATENT, O_GROUPS * O_RANK)]
    pub gate: Linear,
    #[shape(Heads, VHA_RANK)]
    pub vha_u: Linear,
    #[shape(VHA_RANK, Heads)]
    pub vha_v: Linear,
    #[shape(O_GROUP_IN, O_GROUPS * O_RANK)]
    pub o_group: Linear,
    #[shape(O_GROUPS * O_RANK, Hidden)]
    pub o: Linear,
}

/// Gated MLA attention with sinks and VHA postmix.
#[derive(Weights)]
pub struct Mla {
    #[shape(Hidden, MLA_Q_LATENT)]
    pub q_a: Linear,
    #[shape(MLA_Q_LATENT)]
    pub q_norm: Norm,
    #[shape(MLA_Q_LATENT, MLA_HEADS * (MLA_NOPE + ROPE))]
    pub q_b: Linear,
    #[shape(MLA_Q_LATENT, MLA_HEADS * MLA_V_DIM)]
    pub gate: Linear,
    #[shape(Hidden, MLA_LATENT + ROPE)]
    pub kv_a: Linear,
    #[shape(MLA_LATENT)]
    pub kv_norm: Norm,
    #[shape(MLA_LATENT, MLA_HEADS * (MLA_NOPE + MLA_V_DIM))]
    pub kv_b: Linear,
    #[shape(MLA_HEADS)]
    pub sinks: Vector,
    #[shape(MLA_HEADS, VHA_RANK)]
    pub vha_u: Linear,
    #[shape(VHA_RANK, MLA_HEADS)]
    pub vha_v: Linear,
    #[shape(MLA_HEADS * MLA_V_DIM, Hidden)]
    pub o: Linear,
}

/// Layer token mixer.
pub enum Mixer {
    Hca(Box<Hca>),
    Mla(Box<Mla>, Option<Box<Indexer>>),
}

/// One decoder layer's weights.
pub struct Layer<R: Routed> {
    pub mixer: Mixer,
    pub ffn: FfnBlock<R>,
    pub attn_hc: Mhc,
    pub mlp_hc: Mhc,
    pub attn_norm: Norm,
    pub mlp_norm: Norm,
}

impl<R: Routed> Layer<R> {
    fn declare(m: &Model, c: &Config, idx: usize, kind: Mixing) -> Self {
        let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(idx as u32)];
        let mixer = match kind {
            Mixing::Hca => Mixer::Hca(Box::new(part(m, &mut path, "hca", &[]))),
            Mixing::Mla => Mixer::Mla(
                Box::new(part(m, &mut path, "mla", &[])),
                c.index.map(|_| {
                    Box::new(part(
                        m,
                        &mut path,
                        "indexer",
                        &[MLA_Q_LATENT.into(), INDEX_HEADS.into(), INDEX_DIM.into()],
                    ))
                }),
            ),
        };
        let ffn = if (idx as u64) < c.dense_layers {
            let shape = [Hidden.into(), DENSE_FFN.into()];
            FfnBlock::Dense(Box::new(part(m, &mut path, "dense", &shape)))
        } else {
            FfnBlock::Moe(Box::new(part(m, &mut path, "moe", &[])))
        };
        Self {
            mixer,
            ffn,
            attn_hc: part(m, &mut path, "attn_hc", &[]),
            mlp_hc: part(m, &mut path, "mlp_hc", &[]),
            attn_norm: part(m, &mut path, "attn_norm", &[Hidden.into()]),
            mlp_norm: part(m, &mut path, "mlp_norm", &[Hidden.into()]),
        }
    }
}

/// Full ERNIE 5.5 Flash weights.
pub struct Ernie55<R: Routed> {
    pub embed: Embed,
    pub hca_cos: Embed,
    pub hca_sin: Embed,
    pub layers: Vec<Layer<R>>,
    pub(crate) hc_head: HyperWeights,
    pub norm: Norm,
    pub head: Linear,
    pub multimax: Option<Multimax>,
}

impl<R: Routed> Ernie55<R> {
    pub fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let layers = c
            .layers
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, kind)| Layer::declare(m, c, idx, kind))
            .collect();
        let rope_shape = [ROPE_POS.into(), ROPE_HALF.into()];
        Self {
            embed: part(m, &mut root, "embed", &[Vocab.into(), Hidden.into()]),
            hca_cos: part(m, &mut root, "hca_cos", &rope_shape),
            hca_sin: part(m, &mut root, "hca_sin", &rope_shape),
            layers,
            hc_head: part(
                m,
                &mut root,
                "hc_head",
                &[HC * Hidden, HC.into(), 1u64.into()],
            ),
            norm: part(m, &mut root, "norm", &[Hidden.into()]),
            head: part(m, &mut root, "head", &[Hidden.into(), Vocab.into()]),
            multimax: c.multimax.then(|| part(m, &mut root, "multimax", &[])),
        }
    }
}

/// Per-layer kept state for stepping.
enum LayerCache {
    Hca { kv: Kept, comp: Kept },
    Mla { kv: Kept, index: Option<Kept> },
}

fn scale_by_one(x: &Tensor, s: &Vector, shape: Vec<DimExpr>) -> Tensor {
    let mut with_one = shape.clone();
    with_one.push(1u64.into());
    x.reshape(with_one).mul_vector(s).reshape(shape)
}

pub(crate) fn rope_tail_at(
    x: &Tensor,
    ax: u32,
    nope: DimName,
    [cos, sin]: [&Tensor; 2],
    [pre, lead]: [&[DimExpr]; 2],
    inv: bool,
) -> Tensor {
    let last = pre.len() as u32 + 1;
    let pairs = x
        .slice(ax, nope, ROPE)
        .reshape(cat(pre, [ROPE_HALF.into(), 2u64.into()]));
    let (even, odd) = (pairs.slice(last, 0u64, 1u64), pairs.slice(last, 1u64, 1u64));
    let c = cos.reshape(cat(lead, [ROPE_HALF.into(), 1u64.into()]));
    let s = sin.reshape(cat(lead, [ROPE_HALF.into(), 1u64.into()]));
    let sign = if inv { 1.0 } else { -1.0 };
    let re = even.mul(&c).add(&odd.mul(&s).scale(sign));
    let ro = odd.mul(&c).add(&even.mul(&s).scale(-sign));
    x.slice(ax, 0u64, nope)
        .concat(&re.concat(&ro).reshape(cat(pre, [ROPE.into()])))
}

pub(crate) fn group_out_proj(o: &Tensor, w: &Linear, lead: &[DimExpr], step: bool) -> Tensor {
    let n_rows = if step { Rows.into() } else { Seqs * Context };
    let og = o.reshape(vec![n_rows, O_GROUPS.into(), O_GROUP_IN.into()]);
    let wo = w
        .stored()
        .reshape(vec![O_GROUPS.into(), O_RANK.into(), O_GROUP_IN.into()]);
    og.permute(&[1, 0, 2])
        .matmul_rows(&wo)
        .permute(&[1, 0, 2])
        .reshape(cat(lead, [O_GROUPS * O_RANK]))
}

fn rope_tail(x: &Tensor, ax: u32, cs: [&Tensor; 2], shapes: [&[DimExpr]; 2], inv: bool) -> Tensor {
    rope_tail_at(x, ax, HCA_NOPE, cs, shapes, inv)
}

/// Rotates per-head tails with heads leading so tables broadcast.
fn rope_heads(x: &Tensor, cs: [&Tensor; 2], lead: &[DimExpr], inv: bool) -> Tensor {
    let r = lead.len() as u32;
    let to: Vec<u32> = [r].into_iter().chain(0..r).chain([r + 1]).collect();
    let back: Vec<u32> = (1..=r).chain([0, r + 1]).collect();
    let pre: Vec<DimExpr> = [Heads.into()]
        .into_iter()
        .chain(lead.iter().cloned())
        .collect();
    rope_tail(&x.permute(&to), r + 1, cs, [&pre, lead], inv).permute(&back)
}

fn mhc_rms_proj(
    flat: &Tensor,
    proj: &Linear,
    lead: &[DimExpr],
    out_dim: DimName,
    eps: f32,
) -> Tensor {
    let axis = lead.len() as u32;
    let x_unit = flat.rms(1e-24);
    let r = flat
        .mul(&x_unit)
        .mean(axis)
        .reshape(cat(lead, [1u64.into()]));
    let eps_t = r.scale(0.0).shift(eps);
    let fix = r
        .concat(&eps_t)
        .unit_sum()
        .slice(axis, 0u64, 1u64)
        .expand(axis, out_dim);
    x_unit.matmul(proj).mul(&fix)
}

fn sinkhorn_row(x: &Tensor, eps: f32) -> Tensor {
    let last = x.ty().rank() as u32 - 1;
    let pad = x.slice(last, 0u64, 1u64).scale(0.0).shift(eps);
    x.concat(&pad).unit_sum().slice(last, 0u64, HC)
}

fn vha_mix(o: &Tensor, u: &Linear, v: &Linear, lead: &[DimExpr]) -> Tensor {
    let r = lead.len() as u32;
    let swap: Vec<u32> = (0..r).chain([r + 1, r]).collect();
    let delta = o.permute(&swap).matmul(u).matmul(v).permute(&swap);
    o.add(&delta)
}

fn apply_multimax(logits: &Tensor, mm: &Multimax, lead: &[DimExpr]) -> Tensor {
    let last = lead.len() as u32 + 1;
    let l4 = logits
        .reshape(cat(lead, [Vocab.into(), 1u64.into()]))
        .expand(last, 4u64);
    let below = l4.scale(-1.0).add_vector(&mm.ranges).act(Act::Relu);
    let above = l4
        .add_vector(&Vector::of(mm.ranges.stored().scale(-1.0)))
        .act(Act::Relu);
    let (d2, d3) = (below.slice(last, 2u64, 1u64), above.slice(last, 3u64, 1u64));
    let terms = below
        .slice(last, 0u64, 1u64)
        .concat(&above.slice(last, 1u64, 1u64))
        .concat(&d2.mul(&d2))
        .concat(&d3.mul(&d3));
    logits.add(&terms.mul_vector(&mm.ts).mean(last).scale(4.0))
}

tessera_models_core::pass!('a, Config, Vec<LayerCache>);

impl Pass<'_> {
    fn mhc_pre(&self, hc: &Mhc, norm: &Norm, state: &Tensor) -> [Tensor; 3] {
        let c = self.c;
        let lead = self.lead([]);
        let axis = lead.len() as u32;
        let flat = state.reshape(cat(&lead, [HC * Hidden]));
        let mixes = mhc_rms_proj(&flat, &hc.mapping_proj, &lead, HC_MAP, c.eps);
        let hc_n = c.hc_mult;
        let hc_sq = hc_n * hc_n;
        let pre_raw = mixes.slice(axis, 0u64, HC);
        let post_raw = mixes.slice(axis, HC, HC);
        let res_raw = mixes.slice(axis, 2 * hc_n, hc_sq);
        let pre_s = scale_by_one(&pre_raw, &hc.alpha_pre, cat(&lead, [HC.into()]));
        let post_s = scale_by_one(&post_raw, &hc.alpha_post, cat(&lead, [HC.into()]));
        let res_s = scale_by_one(&res_raw, &hc.alpha_res, cat(&lead, [DimExpr::Const(hc_sq)]));
        let biased = pre_s.concat(&post_s).concat(&res_s).add_vector(&hc.bias);
        let pre = biased
            .slice(axis, 0u64, HC)
            .act(Act::Sigmoid)
            .shift(c.hc_eps);
        let post = biased.slice(axis, HC, HC).act(Act::Sigmoid).scale(2.0);
        let mut comb = biased
            .slice(axis, 2 * hc_n, hc_sq)
            .reshape(cat(&lead, [HC.into(), HC.into()]))
            .softmax()
            .shift(c.hc_eps);
        let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
        comb = sinkhorn_row(&comb.permute(&swap), c.hc_eps).permute(&swap);
        for _ in 1..c.hc_sinkhorn_iters {
            comb = sinkhorn_row(&comb, c.hc_eps);
            comb = sinkhorn_row(&comb.permute(&swap), c.hc_eps).permute(&swap);
        }
        let x = state.mix(axis, &pre).rms_norm(norm, c.eps);
        [x, post, comb]
    }

    fn mhc_post(&self, state: &Tensor, y: &Tensor, post: &Tensor, comb: &Tensor) -> Tensor {
        let lead = self.lead([]);
        let axis = lead.len() as u32;
        let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
        hc_post(&comb.matmul_rows(&state.permute(&swap)), y, post, &lead, HC)
    }

    fn mhc_contract(&self, head: &HyperWeights, norm: &Norm, state: &Tensor) -> Tensor {
        let lead = self.lead([]);
        let axis = lead.len() as u32;
        let flat = state.reshape(cat(&lead, [HC * Hidden]));
        let mixes = mhc_rms_proj(&flat, &head.fn_w, &lead, HC, self.c.eps);
        let pre = scale_by_one(&mixes, &head.scale, cat(&lead, [HC.into()]))
            .add_vector(&head.base)
            .act(Act::Sigmoid)
            .shift(self.c.hc_eps);
        state.mix(axis, &pre).rms_norm(norm, self.c.eps)
    }

    fn group_out(&self, o: &Tensor, w: &Linear) -> Tensor {
        group_out_proj(o, w, &self.lead([]), self.step.is_some())
    }

    fn hca(&self, l: usize, w: &Hca, [cos_e, sin_e]: [&Embed; 2], h: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let feat = lead.len() as u32;
        let cos = m.embed(self.positions, cos_e);
        let sin = m.embed(self.positions, sin_e);
        let q_lora = h.matmul(&w.q_down).rms_norm(&w.q_norm, c.eps);
        let gate = q_lora.matmul(&w.gate).act(Act::Sigmoid);
        let q_raw = q_lora
            .matmul(&w.q_up)
            .reshape(cat(&lead, [Heads.into(), HeadDim.into()]))
            .rms(c.eps);
        let q = rope_heads(&q_raw, [&cos, &sin], &lead, false);
        let kv_raw = h.matmul(&w.kv_proj).rms_norm(&w.kv_norm, c.eps);
        let kv = rope_tail(&kv_raw, feat, [&cos, &sin], [&lead, &lead], false)
            .reshape(cat(&lead, [1u64.into(), HeadDim.into()]));
        let (c_kv, c_sc) = (h.matmul(&w.comp_kv), h.matmul(&w.comp_gate));
        let cfg = tessera_trace::Hca {
            ratio: c.compress_ratio as u32,
            window: c.sliding_window as u32,
            rope: c.rope as u32,
            scale: 1.0 / (c.stack.head_dim as f32).sqrt(),
            eps: c.eps,
            state: None,
        };
        let tail = [
            &c_kv,
            &c_sc,
            w.comp_ape.stored(),
            w.comp_norm.stored(),
            cos_e.stored(),
            sin_e.stored(),
            w.sinks.stored(),
        ];
        let out = match &self.step {
            None => m.hca(
                cfg,
                [
                    &q, &kv, tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6],
                ],
            ),
            Some((slots, caches)) => {
                let LayerCache::Hca { kv: kept, comp } = &caches[l] else {
                    panic!("expected HCA cache at layer {l}");
                };
                let by = [*slots, self.positions];
                let k_all = kv.append(kept, by);
                m.hca_rows(
                    cfg,
                    [
                        &q, &k_all, tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6],
                    ],
                    by,
                    comp,
                )
            }
        };
        let mixed = vha_mix(&out, &w.vha_u, &w.vha_v, &lead);
        let o = rope_heads(&mixed, [&cos, &sin], &lead, true);
        self.group_out(&o, &w.o_group).mul(&gate).matmul(&w.o)
    }

    fn pick_keys(&self, l: usize, w: &Indexer, qr: &Tensor, h: &Tensor, k_proj: Tensor) -> Tensor {
        let (c, ix) = (self.c, self.c.index.as_ref().expect("an indexer config"));
        let step = self.step.as_ref().map(|(slots, caches)| {
            let LayerCache::Mla { index, .. } = &caches[l] else {
                panic!("expected MLA cache at layer {l}");
            };
            (*slots, index.as_ref().expect("an index cache"))
        });
        crate::kimi_k31::pick_index_keys(
            w,
            [qr, h, self.positions],
            k_proj,
            &self.lead([]),
            step,
            (
                c.rope,
                ix.dim,
                c.mla_rope_theta,
                Pairs::Halves,
                c.eps,
                INDEX_NOPE,
            ),
        )
    }

    fn mla_prefill(
        &self,
        w: &Mla,
        [q_nope, q_pe, latent, shared]: [&Tensor; 4],
        keys: Option<&Tensor>,
        scale: f32,
    ) -> Tensor {
        let feat = self.lead([]).len() as u32;
        let head_ax = feat + 1;
        let q_all = q_nope.concat(q_pe);
        let per_head = latent
            .matmul(&w.kv_b)
            .reshape(rows([MLA_HEADS.into(), MLA_NOPE + MLA_V_DIM]));
        let sh_exp = shared
            .reshape(rows([1u64.into(), ROPE.into()]))
            .expand(feat, MLA_HEADS);
        let k = per_head.slice(head_ax, 0u64, MLA_NOPE).concat(&sh_exp);
        let v_raw = per_head.slice(head_ax, MLA_NOPE, MLA_V_DIM);
        let pad = (self.c.mla_nope + self.c.rope).saturating_sub(self.c.mla_v_dim);
        let v = if pad > 0 {
            v_raw.concat(&k.slice(head_ax, 0u64, pad).scale(0.0))
        } else {
            v_raw
        };
        let out = self.m.attend_sinks(
            Mask::Causal,
            scale,
            [&q_all, &k, &v],
            keys,
            w.sinks.stored(),
        );
        if pad > 0 {
            out.slice(head_ax, 0u64, MLA_V_DIM)
        } else {
            out
        }
    }

    fn mla_decode(
        &self,
        l: usize,
        w: &Mla,
        [q_nope, q_pe, latent, shared]: [&Tensor; 4],
        keys: Option<&Tensor>,
        scale: f32,
    ) -> Tensor {
        let (slots, caches) = self.step.as_ref().expect("step mode");
        let LayerCache::Mla { kv: kept, .. } = &caches[l] else {
            panic!("expected MLA cache at layer {l}");
        };
        let lead = self.lead([]);
        let by = [*slots, self.positions];
        let kv_row = latent
            .concat(shared)
            .reshape(cat(&lead, [1u64.into(), MLA_LATENT + ROPE]));
        let k_all = kv_row.append(kept, by);
        let kv_b_3d = || {
            w.kv_b.stored().reshape(vec![
                MLA_HEADS.into(),
                MLA_NOPE + MLA_V_DIM,
                MLA_LATENT.into(),
            ])
        };
        let swap = [1, 0, 2];
        let to_lat = kv_b_3d().slice(1, 0u64, MLA_NOPE).permute(&[0, 2, 1]);
        let q_abs = q_nope
            .permute(&swap)
            .matmul_rows(&to_lat)
            .permute(&swap)
            .concat(q_pe);
        let raw = self.m.attend_rows_sinks(
            Mask::Causal,
            scale,
            [&q_abs, &k_all, &k_all],
            by,
            keys,
            w.sinks.stored(),
        );
        let to_val = kv_b_3d().slice(1, MLA_NOPE, MLA_V_DIM);
        raw.slice(2, 0u64, MLA_LATENT)
            .permute(&swap)
            .matmul_rows(&to_val)
            .permute(&swap)
    }

    fn mla(&self, l: usize, w: &Mla, ix: Option<&Indexer>, h: &Tensor) -> Tensor {
        let c = self.c;
        let lead = self.lead([]);
        let feat = lead.len() as u32;
        let head_ax = feat + 1;
        let q_c = h.matmul(&w.q_a).rms_norm(&w.q_norm, c.eps);
        let kv_a = h.matmul(&w.kv_a);
        let keys = ix.map(|ix| {
            let k_proj = h.matmul(&ix.wk);
            self.pick_keys(l, ix, &q_c, h, k_proj)
        });
        let q = q_c
            .matmul(&w.q_b)
            .reshape(cat(&lead, [MLA_HEADS.into(), MLA_NOPE + ROPE]));
        let q_nope = q.slice(head_ax, 0u64, MLA_NOPE);
        let q_pe = q.slice(head_ax, MLA_NOPE, ROPE).rope(
            self.positions,
            c.mla_rope_theta,
            Pairs::Adjacent,
        );
        let latent = kv_a
            .slice(feat, 0u64, MLA_LATENT)
            .rms_norm(&w.kv_norm, c.eps);
        let shared = kv_a.slice(feat, MLA_LATENT, ROPE).rope(
            self.positions,
            c.mla_rope_theta,
            Pairs::Adjacent,
        );
        let scale = 1.0 / ((c.mla_nope + c.rope) as f32).sqrt();
        let parts = [&q_nope, &q_pe, &latent, &shared];
        let out = if self.step.is_some() {
            self.mla_decode(l, w, parts, keys.as_ref(), scale)
        } else {
            self.mla_prefill(w, parts, keys.as_ref(), scale)
        };
        let mixed = vha_mix(&out, &w.vha_u, &w.vha_v, &lead);
        let gate = q_c.matmul(&w.gate).act(Act::Sigmoid);
        mixed
            .reshape(cat(&lead, [MLA_HEADS * MLA_V_DIM]))
            .mul(&gate)
            .matmul(&w.o)
    }

    fn logits<R: Routed>(&self, w: &Ernie55<R>, tokens: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let axis = lead.len() as u32;
        let [logits] = m.composite(Composite::Model, || {
            let emb = m.embed(tokens, &w.embed);
            let mut state = emb
                .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
                .expand(axis, HC);
            for (l, layer) in w.layers.iter().enumerate() {
                let [next] = m.composite(Composite::Layer, || {
                    let [x_attn, post_a, comb_a] =
                        self.mhc_pre(&layer.attn_hc, &layer.attn_norm, &state);
                    let [y_attn] = m.composite(Composite::Attention, || match &layer.mixer {
                        Mixer::Hca(hca) => [self.hca(l, hca, [&w.hca_cos, &w.hca_sin], &x_attn)],
                        Mixer::Mla(attn, indexer) => {
                            [self.mla(l, attn, indexer.as_deref(), &x_attn)]
                        }
                    });
                    let mid = self.mhc_post(&state, &y_attn, &post_a, &comb_a);
                    let [x_ffn, post_f, comb_f] =
                        self.mhc_pre(&layer.mlp_hc, &layer.mlp_norm, &mid);
                    let ffn_kind = match &layer.ffn {
                        FfnBlock::Dense(_) => Composite::Mlp,
                        FfnBlock::Moe(_) => Composite::Moe,
                    };
                    let [y_ffn] = m.composite(ffn_kind, || [layer.ffn.apply(m, c, &x_ffn)]);
                    [self.mhc_post(&mid, &y_ffn, &post_f, &comb_f)]
                });
                state = next;
            }
            let raw = self
                .mhc_contract(&w.hc_head, &w.norm, &state)
                .matmul(&w.head);
            [w.multimax
                .as_ref()
                .map_or(raw.clone(), |mm| apply_multimax(&raw, mm, &lead))]
        });
        logits
    }
}

fn make_caches(m: &Model, c: &Config) -> Vec<LayerCache> {
    let hca_ty = TensorType::new(rows([1u64.into(), HeadDim.into()]), DType::F32);
    let comp_ty = TensorType::new([Seqs, HCA_STATE, HeadDim], DType::F32);
    let mla_ty = TensorType::new(rows([1u64.into(), MLA_LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    c.layers
        .iter()
        .map(|kind| match kind {
            Mixing::Hca => LayerCache::Hca {
                kv: m.kept(hca_ty.clone()),
                comp: m.kept(comp_ty.clone()),
            },
            Mixing::Mla => LayerCache::Mla {
                kv: m.kept(mla_ty.clone()),
                index: c.index.map(|_| m.kept(idx_ty.clone())),
            },
        })
        .collect()
}

/// One step entry: ragged rows in, tokens and logits out.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let weights: Ernie55<R> = Ernie55::declare(&m, c);
    let ([tok, pos, slots], allowed) = step_ports(&m, c.stack.steps == Steps::Masked);
    let logits = Pass {
        m: &m,
        c,
        positions: &pos,
        step: Some((&slots, make_caches(&m, c))),
    }
    .logits(&weights, &tok);
    pick(&m, &logits, allowed.as_ref(), None)
}

/// One forward entry: tokens and positions in, logits out.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let weights: Ernie55<R> = Ernie55::declare(&m, c);
    let [tok, pos] = tokens(&m);
    m.finish([(Role::Logits, &forward(&m, c, &weights, &tok, &pos))])
}

/// Forward pass: tokens and positions `[Seqs, Context]` to logits.
pub fn forward<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Ernie55<R>,
    tok: &Tensor,
    pos: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        positions: pos,
        step: None,
    };
    pass.logits(w, tok)
}

tessera_models_core::traced!(
    "ernie55",
    Config::ernie55_small,
    Config::ernie55_flash,
    [RotatedMoe]
);
