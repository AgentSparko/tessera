//! DeepSeek-V4.1-Flash: shifted mHC, compressed KV, sparse indexer, Engram, MoE.

#[cfg(test)]
mod ds41_test;
pub mod dspark;
mod engram;
mod moe;
pub mod vision;

use crate::ernie55::Yarn;
use engram::DsEngram;
pub use engram::engram_specs;
pub use moe::{Moe, NonBosGuard, RotatedMoe, Routed};

use tessera_models_core::shared::{
    Stack, Steps, cat, hc_post, part, port, push_visual, rows, step_ports_vis,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, DualAttend, Embed, EntryKind, Graph, Kept,
    Linear, Mask, Model, Norm, PathSeg, PoolKv, Port, Role, Size, SparseIndex, Tensor, TensorType,
    Vector, Weights, pick,
};

pub(super) const HC: DimName = DimName::named("Hc");
pub(super) const HC_MAP: DimName = DimName::named("HcMap");
pub(super) const HC_SCALE: DimName = DimName::named("HcScale");
pub(super) const NOPE: DimName = DimName::named("DsNope");
pub(super) const ROPE: DimName = DimName::named("Rope");
pub(super) const ROPE_POS: DimName = DimName::named("RopePos");
pub(super) const ROPE_HALF: DimName = DimName::named("RopeHalf");
pub(super) const Q_LATENT: DimName = DimName::named("QLatent");
pub(super) const O_GROUPS: DimName = DimName::named("OGroups");
pub(super) const O_RANK: DimName = DimName::named("ORank");
pub(super) const O_GROUP_IN: DimName = DimName::named("OGroupIn");
const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_NOPE: DimName = DimName::named("IndexNope");
pub(super) const SHARED_FFN: DimName = DimName::named("SharedFfn");
const ENGRAM_DIM: DimName = DimName::named("EngramDim");
const ENGRAM_LAYERS: DimName = DimName::named("EngramLayers");
const COMP_R2_KV: DimName = DimName::named("CompR2Kv");
const COMP_R2_IDX: DimName = DimName::named("CompR2Idx");
const POOL_R2_ROWS: DimName = DimName::named("PoolR2Rows");

/// Two-level sparse indexer parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexCfg {
    pub heads: u64,
    pub dim: u64,
    pub topk: u64,
    pub candidate_source: Option<usize>,
    pub candidate_topk_blocks: u64,
    pub candidate_block_size: u64,
}

/// Host Engram configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramCfg {
    pub layers: Vec<u64>,
    pub num_embeddings: Vec<u64>,
    pub max_ngram: u64,
    pub vocab_size: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub pad_token: i32,
    pub compressed_vocab: u64,
}

impl EngramCfg {
    /// Flattened width per Engram layer (`(max_ngram - 1) * heads * head_dim`).
    pub fn layer_dim(&self) -> u64 {
        self.max_ngram.saturating_sub(1) * self.heads * self.head_dim
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub shared_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub rope: u64,
    pub q_latent: u64,
    pub o_groups: u64,
    pub o_rank: u64,
    pub sliding_window: u64,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub yarn: Option<Yarn>,
    pub compress_ratios: Vec<u64>,
    pub kv_sources: Vec<usize>,
    pub index_sources: Vec<usize>,
    pub index: IndexCfg,
    pub hc_mult: u64,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: u64,
    pub engram: Option<EngramCfg>,
    pub eps: f32,
    pub multimodal: bool,
    pub non_bos_guard: Option<NonBosGuard>,
}

impl Config {
    /// DeepSeek-V4.1-Flash at released sizes.
    pub fn ds41_flash(max_seqs: u64, max_context: u64) -> Self {
        let mut compress_ratios = Vec::with_capacity(40);
        for l in 0..40 {
            compress_ratios.push(if l < 2 {
                0
            } else if l < 20 {
                2
            } else {
                1
            });
        }
        Self {
            stack: Stack::sized([129_280, 5120, 40, 64, 512, 2304], max_seqs, max_context),
            shared_ffn: 2304,
            experts: 384,
            top_k: 6,
            gate_temp: 1.0,
            norm_topk_prob: true,
            route_scale: 1.5,
            swiglu_limit: 10.0,
            rope: 64,
            q_latent: 1280,
            o_groups: 8,
            o_rank: 1024,
            sliding_window: 128,
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            yarn: Some(Yarn {
                factor: 16.0,
                original_max_position: 65_536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
            compress_ratios,
            kv_sources: vec![2, 8, 14, 20],
            index_sources: vec![2, 8, 14, 20, 24, 28, 32, 36],
            index: IndexCfg {
                heads: 32,
                dim: 128,
                topk: 512,
                candidate_source: Some(20),
                candidate_topk_blocks: 2048,
                candidate_block_size: 8,
            },
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            engram: Some(EngramCfg {
                layers: vec![1, 14],
                num_embeddings: vec![384_006_168, 384_016_682],
                max_ngram: 4,
                vocab_size: 16_000_000,
                heads: 8,
                head_dim: 256,
                pad_token: 2,
                compressed_vocab: 99_092,
            }),
            eps: 1e-20,
            multimodal: false,
            non_bos_guard: None,
        }
    }

    /// Four-layer test config covering SWA, ratio-2, ratio-1, 2-level index, YOCO.
    pub fn ds41_small() -> Self {
        Self {
            stack: Stack::sized([64, 128, 4, 8, 32, 128], 2, 16),
            shared_ffn: 128,
            experts: 8,
            top_k: 2,
            rope: 8,
            q_latent: 16,
            o_groups: 4,
            o_rank: 16,
            sliding_window: 4,
            compress_ratios: vec![0, 2, 1, 1],
            kv_sources: vec![1, 2],
            index_sources: vec![1, 2, 3],
            index: IndexCfg {
                heads: 4,
                dim: 16,
                topk: 8,
                candidate_source: Some(2),
                candidate_topk_blocks: 4,
                candidate_block_size: 2,
            },
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            engram: None,
            ..Self::ds41_flash(2, 16)
        }
    }

    pub fn is_kv_source(&self, l: usize) -> bool {
        self.kv_sources.contains(&l)
    }

    pub fn is_index_source(&self, l: usize) -> bool {
        self.index_sources.contains(&l)
    }

    pub fn engram_slot(&self, l: usize) -> Option<usize> {
        self.engram
            .as_ref()
            .and_then(|e| e.layers.iter().position(|&id| id as usize == l))
    }

    pub fn dims(&self) -> Vec<Dim> {
        let hc_map = (2 + self.hc_mult) * self.hc_mult;
        let o_group_in = (self.stack.heads / self.o_groups) * self.stack.head_dim;
        let nope = self.stack.head_dim.saturating_sub(self.rope);
        let idx_nope = self.index.dim.saturating_sub(self.rope);
        let mut own = vec![
            (HC, self.hc_mult),
            (HC_MAP, hc_map),
            (HC_SCALE, 3),
            (NOPE, nope),
            (ROPE, self.rope),
            (ROPE_POS, self.stack.max_context),
            (ROPE_HALF, self.rope / 2),
            (Q_LATENT, self.q_latent),
            (O_GROUPS, self.o_groups),
            (O_RANK, self.o_rank),
            (O_GROUP_IN, o_group_in),
            (INDEX_HEADS, self.index.heads),
            (INDEX_DIM, self.index.dim),
            (INDEX_NOPE, idx_nope),
            (SHARED_FFN, self.shared_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
            (COMP_R2_KV, self.stack.head_dim / 2),
            (COMP_R2_IDX, self.index.dim / 2),
            (POOL_R2_ROWS, 4),
        ];
        if let Some(e) = &self.engram {
            own.push((ENGRAM_DIM, e.layer_dim()));
            own.push((ENGRAM_LAYERS, e.layers.len() as u64));
        }
        if let Some(gd) = &self.non_bos_guard {
            own.push((DimName::named("Ds41GuardHash"), gd.digest()));
        }
        self.stack.dims(&own)
    }
}

pub(super) fn build_rope(
    max_pos: usize,
    dim: usize,
    base: f32,
    yarn: Option<Yarn>,
    step_ratio: usize,
) -> [Vec<f32>; 2] {
    let half = dim / 2;
    let corr = |r: f32, mp: f32| {
        (dim as f32 * (mp / (r * std::f32::consts::TAU)).ln()) / (2.0 * base.ln())
    };
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let extrap = 1.0f32 / base.powf((2 * i) as f32 / dim as f32);
            match yarn {
                Some(y) if y.factor > 1.0 => {
                    let mp = y.original_max_position as f32;
                    let low = corr(y.beta_fast, mp).floor().max(0.0);
                    let high = corr(y.beta_slow, mp).ceil().min((dim - 1) as f32);
                    let denom = (high - low).max(1e-3);
                    let ramp = ((i as f32 - low) / denom).clamp(0.0, 1.0);
                    let smooth = 1.0 - ramp;
                    (extrap / y.factor) * (1.0 - smooth) + extrap * smooth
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
        let eff = if step_ratio > 1 {
            (p / step_ratio) * step_ratio
        } else {
            p
        };
        for &f in &inv_freq {
            let ang = (eff as f32) * f;
            let (s, c) = (ang as f64).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    [cos, sin]
}

/// Precomputed plain, YaRN, and ratio-2 YaRN RoPE tables.
pub fn rope_tables(c: &Config) -> [[Vec<f32>; 2]; 3] {
    let (mp, rd) = (c.stack.max_context as usize, c.rope as usize);
    let plain = build_rope(mp, rd, c.rope_theta, None, 1);
    let yarn = build_rope(mp, rd, c.compress_rope_theta, c.yarn, 1);
    let yarn_r2 = build_rope(mp, rd, c.compress_rope_theta, c.yarn, 2);
    [plain, yarn, yarn_r2]
}

/// Shifted mHC projection, 3-entry scale, and 24-entry base bias.
#[derive(Weights)]
pub struct ShiftedHc {
    #[shape(HC * Hidden, HC_MAP)]
    pub fn_w: Linear,
    #[shape(HC_SCALE)]
    pub scale: Vector,
    #[shape(HC_MAP)]
    pub base: Vector,
}

/// KV compressor weights owned by `kv_source_layer_ids`.
pub struct Compressor {
    pub wkv: Linear,
    pub wgate: Option<Linear>,
    pub norm: Norm,
}

impl Compressor {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, ratio: u64) -> Self {
        let (hid, hd): (DimExpr, DimExpr) = (Hidden.into(), HeadDim.into());
        Self {
            wkv: part(m, p, "wkv", &[hid.clone(), hd.clone()]),
            wgate: (ratio > 1).then(|| part(m, p, "wgate", &[hid, hd.clone()])),
            norm: part(m, p, "norm", &[hd]),
        }
    }
}

/// Sparse indexer weights owned by `index_source_layer_ids`.
pub struct DsIndexer {
    pub wq_b: Linear,
    pub weights_proj: Linear,
    pub wk: Option<Linear>,
    pub k_norm: Option<Norm>,
}

impl DsIndexer {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, owns_k: bool) -> Self {
        let (id, hd): (DimExpr, DimExpr) = (INDEX_DIM.into(), HeadDim.into());
        Self {
            wq_b: part(m, p, "wq_b", &[Q_LATENT.into(), INDEX_HEADS * INDEX_DIM]),
            weights_proj: part(m, p, "weights_proj", &[Hidden.into(), INDEX_HEADS.into()]),
            wk: owns_k.then(|| part(m, p, "wk", &[hd, id.clone()])),
            k_norm: owns_k.then(|| part(m, p, "k_norm", &[id])),
        }
    }
}

/// DeepSeek-V4.1 attention weights.
pub struct DsAttn {
    pub wq_a: Linear,
    pub q_norm: Norm,
    pub wq_b: Linear,
    pub wkv: Linear,
    pub kv_norm: Norm,
    pub wo_a: Linear,
    pub wo_b: Linear,
    pub attn_sink: Vector,
    pub compressor: Option<Compressor>,
    pub indexer: Option<DsIndexer>,
}

impl DsAttn {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config, l: usize) -> Self {
        let (hid, hd): (DimExpr, DimExpr) = (Hidden.into(), HeadDim.into());
        let is_kv = c.is_kv_source(l);
        let is_idx = c.is_index_source(l);
        let compressor = is_kv.then(|| {
            p.push(PathSeg::Field("compressor".into()));
            let out = Compressor::declare(m, p, c.compress_ratios[l]);
            p.pop();
            out
        });
        let indexer = is_idx.then(|| {
            p.push(PathSeg::Field("indexer".into()));
            let out = DsIndexer::declare(m, p, is_kv);
            p.pop();
            out
        });
        Self {
            wq_a: part(m, p, "wq_a", &[hid.clone(), Q_LATENT.into()]),
            q_norm: part(m, p, "q_norm", &[Q_LATENT.into()]),
            wq_b: part(m, p, "wq_b", &[Q_LATENT.into(), Heads * HeadDim]),
            wkv: part(m, p, "wkv", &[hid.clone(), hd.clone()]),
            kv_norm: part(m, p, "kv_norm", &[hd]),
            wo_a: part(m, p, "wo_a", &[O_GROUP_IN.into(), O_GROUPS * O_RANK]),
            wo_b: part(m, p, "wo_b", &[O_GROUPS * O_RANK, hid]),
            attn_sink: part(m, p, "attn_sink", &[Heads.into()]),
            compressor,
            indexer,
        }
    }
}

/// One DeepSeek-V4.1 transformer layer.
pub struct Layer<R: Routed> {
    pub hc_attn: ShiftedHc,
    pub attn_norm: Norm,
    pub attn: DsAttn,
    pub hc_ffn: ShiftedHc,
    pub ffn_norm: Norm,
    pub ffn: R,
    pub engram: Option<DsEngram>,
}

/// All DeepSeek-V4.1 backbone weights.
struct Ds41<R: Routed> {
    pub embed: Embed,
    pub plain_cos: Embed,
    pub plain_sin: Embed,
    pub yarn_cos: Embed,
    pub yarn_sin: Embed,
    pub yarn_cos_r2: Embed,
    pub yarn_sin_r2: Embed,
    pub layers: Vec<Layer<R>>,
    pub norm: Norm,
    pub head: Linear,
}

impl<R: Routed> Ds41<R> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let mut layers = Vec::with_capacity(c.stack.layers as usize);
        let rs = [ROPE_POS.into(), ROPE_HALF.into()];
        for l in 0..c.stack.layers as usize {
            let mut p = vec![PathSeg::Field("layers".into()), PathSeg::Index(l as u32)];
            p.push(PathSeg::Field("attn".into()));
            let attn = DsAttn::declare(m, &mut p, c, l);
            p.pop();
            let engram = c.engram_slot(l).map(|_| {
                p.push(PathSeg::Field("engram".into()));
                let e = DsEngram::declare(m, &mut p, c);
                p.pop();
                e
            });
            p.push(PathSeg::Field("ffn".into()));
            let ffn = R::declare(m, &mut p, c, l);
            p.pop();
            layers.push(Layer {
                hc_attn: part(m, &mut p, "hc_attn", &[]),
                attn_norm: part(m, &mut p, "attn_norm", &[Hidden.into()]),
                attn,
                hc_ffn: part(m, &mut p, "hc_ffn", &[]),
                ffn_norm: part(m, &mut p, "ffn_norm", &[Hidden.into()]),
                ffn,
                engram,
            });
        }
        Self {
            embed: part(m, &mut root, "embed", &[Vocab.into(), Hidden.into()]),
            plain_cos: part(m, &mut root, "plain_cos", &rs),
            plain_sin: part(m, &mut root, "plain_sin", &rs),
            yarn_cos: part(m, &mut root, "yarn_cos", &rs),
            yarn_sin: part(m, &mut root, "yarn_sin", &rs),
            yarn_cos_r2: part(m, &mut root, "yarn_cos_r2", &rs),
            yarn_sin_r2: part(m, &mut root, "yarn_sin_r2", &rs),
            layers,
            norm: part(m, &mut root, "norm", &[Hidden.into()]),
            head: part(m, &mut root, "head", &[Hidden.into(), Vocab.into()]),
        }
    }
}

struct StepCaches {
    swa: Vec<Kept>,
    pool: Vec<Option<Kept>>,
    comp: Vec<Option<Kept>>,
    idx_k: Vec<Option<Kept>>,
}

struct SharedAttn {
    comp: Option<Tensor>,
    idx_k: Option<Tensor>,
    ids: Option<Tensor>,
    cand: Option<Tensor>,
}

pub(super) fn rope_heads(
    x: &Tensor,
    heads: DimName,
    nope: DimName,
    cs: [&Tensor; 2],
    lead: &[DimExpr],
    inv: bool,
) -> Tensor {
    let r = lead.len() as u32;
    let to: Vec<u32> = [r].into_iter().chain(0..r).chain([r + 1]).collect();
    let back: Vec<u32> = (1..=r).chain([0, r + 1]).collect();
    let pre: Vec<DimExpr> = [heads.into()]
        .into_iter()
        .chain(lead.iter().cloned())
        .collect();
    crate::ernie55::rope_tail_at(&x.permute(&to), r + 1, nope, cs, [&pre, lead], inv).permute(&back)
}

/// Applies partial RoPE across `heads` without permuting axis 0.
fn rope_heads_owned(
    x: &Tensor,
    heads: DimName,
    nope: DimName,
    [cos, sin]: [&Tensor; 2],
    lead: &[DimExpr],
    inv: bool,
) -> Tensor {
    let r = lead.len() as u32;
    let pre: Vec<DimExpr> = lead.iter().cloned().chain([heads.into()]).collect();
    let exp = |t: &Tensor| {
        t.reshape(cat(lead, [1u64.into(), ROPE_HALF.into()]))
            .expand(r, heads)
    };
    let (c, s) = (exp(cos), exp(sin));
    crate::ernie55::rope_tail_at(x, r + 1, nope, [&c, &s], [&pre, &pre], inv)
}

fn sinkhorn_row(x: &Tensor, eps: f32) -> Tensor {
    let last = x.ty().rank() as u32 - 1;
    let pad = x.slice(last, 0u64, 1u64).scale(0.0).shift(eps);
    x.concat(&pad).unit_sum().slice(last, 0u64, HC)
}

fn hc_proj_at(hc: &ShiftedHc, state: &Tensor, lead: &[DimExpr], eps: f32) -> Tensor {
    let flat = state.reshape(cat(lead, [HC * Hidden]));
    let mixes = flat.rms(eps).matmul(&hc.fn_w);
    let sc = hc.scale.stored().scale(1.0);
    let s = |i, n: DimExpr| sc.slice(0, i, 1u64).expand(0, n);
    let s01 = s(0, HC.into()).concat(&s(1, HC.into()));
    mixes.mul(&s01.concat(&s(2, HC * HC))).add_vector(&hc.base)
}

fn hc_split_mixes(biased: &Tensor, lead: &[DimExpr], (m, it): (u64, u64), eps: f32) -> [Tensor; 3] {
    let axis = lead.len() as u32;
    let pre = biased.slice(axis, 0u64, HC).act(Act::Sigmoid).shift(eps);
    let post = biased.slice(axis, HC, HC).act(Act::Sigmoid).scale(2.0);
    let mut comb = biased
        .slice(axis, 2 * m, m * m)
        .reshape(cat(lead, [HC.into(), HC.into()]))
        .softmax()
        .shift(eps);
    // Returns transposed `comb^T` directly for `hc_apply_at` (`comb^T @ state^T`).
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    comb = sinkhorn_row(&comb.permute(&swap), eps);
    for _ in 1..it {
        comb = sinkhorn_row(&comb.permute(&swap), eps);
        comb = sinkhorn_row(&comb.permute(&swap), eps);
    }
    [pre, post, comb]
}

pub(super) fn hc_mixes_at(
    hc: &ShiftedHc,
    state: &Tensor,
    lead: &[DimExpr],
    cfg: (u64, u64),
    (eps, hc_eps): (f32, f32),
) -> [Tensor; 3] {
    hc_split_mixes(&hc_proj_at(hc, state, lead, eps), lead, cfg, hc_eps)
}

pub(super) fn hc_collapse_at(state: &Tensor, pre: Option<&Tensor>, lead: &[DimExpr]) -> Tensor {
    let axis = lead.len() as u32;
    match pre {
        Some(p) => state.mix(axis, p),
        None => state
            .slice(axis, 0u64, 1u64)
            .reshape(cat(lead, [Hidden.into()])),
    }
}

pub(super) fn hc_apply_at(
    state: &Tensor,
    y: &Tensor,
    post: &Tensor,
    comb: &Tensor,
    lead: &[DimExpr],
) -> Tensor {
    let axis = lead.len() as u32;
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    // Combines streams with pre-transposed `comb^T`.
    let mixed = comb.matmul_rows(&state.permute(&swap));
    hc_post(&mixed, y, post, lead, HC)
}

tessera_models_core::pass!('a, Config, StepCaches);

impl Pass<'_> {
    fn hc_step(
        &self,
        hc: &ShiftedHc,
        state: &Tensor,
        pre: Option<&Tensor>,
        norm: &Norm,
    ) -> (Tensor, [Tensor; 3]) {
        let (c, lead) = (self.c, self.lead([]));
        // Emit biased before contract to keep splits after it.
        let biased = hc_proj_at(hc, state, &lead, c.eps);
        let x = self.hc_contract(state, pre, norm);
        let cfg = (c.hc_mult, c.hc_sinkhorn_iters);
        (x, hc_split_mixes(&biased, &lead, cfg, c.hc_eps))
    }

    fn hc_contract(&self, state: &Tensor, pre: Option<&Tensor>, norm: &Norm) -> Tensor {
        hc_collapse_at(state, pre, &self.lead([])).rms_norm(norm, self.c.eps)
    }

    fn hc_apply(&self, state: &Tensor, y: &Tensor, post: &Tensor, comb: &Tensor) -> Tensor {
        hc_apply_at(state, y, post, comb, &self.lead([]))
    }

    fn group_out(&self, o: &Tensor, w: &Linear) -> Tensor {
        crate::ernie55::group_out_proj(o, w, &self.lead([]), self.step.is_some())
    }

    fn attn(
        &self,
        l: usize,
        w: &DsAttn,
        ropes: &[Option<[Tensor; 2]>; 3],
        h: &Tensor,
        shared: &mut SharedAttn,
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let feat = lead.len() as u32;
        let ratio = c.compress_ratios[l];
        let [cos, sin] = ropes[usize::from(ratio > 0)].as_ref().expect("rope table");
        let wq_raw = h.matmul(&w.wq_a);
        let wkv_raw = h.matmul(&w.wkv);
        let qr = wq_raw.rms_norm(&w.q_norm, c.eps);
        let step_ids = self.step.as_ref().map(|(sl, _)| [*sl, self.positions]);
        if ratio > 0 {
            let mut latent_pre = None;
            if let Some(comp) = &w.compressor {
                let raw_kv = h.matmul(&comp.wkv);
                let pre = if ratio > 1 {
                    let raw_gate = h.matmul(comp.wgate.as_ref().expect("ratio>1 gate"));
                    let pcfg = PoolKv {
                        ratio: ratio as u32,
                        eps: c.eps,
                        state: None,
                    };
                    match &self.step {
                        None => m.pool_kv(pcfg, [&raw_kv, &raw_gate, comp.norm.stored()]),
                        Some((slots, caches)) => m.pool_kv_rows(
                            pcfg,
                            [&raw_kv, &raw_gate, comp.norm.stored()],
                            [*slots, self.positions],
                            caches.pool[l].as_ref().expect("pool state"),
                        ),
                    }
                } else {
                    raw_kv.rms_norm(&comp.norm, c.eps)
                };
                let [c_cos, c_sin] = if ratio > 1 {
                    let [cc, cs] = ropes[2].as_ref().expect("r2 rope table");
                    [cc, cs]
                } else {
                    [cos, sin]
                };
                let comp_row = crate::ernie55::rope_tail_at(
                    &pre,
                    feat,
                    NOPE,
                    [c_cos, c_sin],
                    [&lead, &lead],
                    false,
                );
                shared.comp = Some(match &self.step {
                    None => comp_row,
                    Some((slots, caches)) => {
                        let ck = caches.comp[l].as_ref().expect("comp cache");
                        if ratio > 1 {
                            m.cache_comp(ck, ratio as u32, &comp_row, [*slots, self.positions])
                        } else {
                            comp_row.append(ck, [*slots, self.positions])
                        }
                    }
                });
                latent_pre = Some((pre, c_cos, c_sin));
            }
            if let Some(ix) = &w.indexer {
                if let Some((pre, c_cos, c_sin)) = &latent_pre {
                    let k_raw = pre
                        .matmul(ix.wk.as_ref().expect("idx wk"))
                        .rms_norm(ix.k_norm.as_ref().expect("idx k_norm"), c.eps);
                    let k_row = crate::ernie55::rope_tail_at(
                        &k_raw,
                        feat,
                        INDEX_NOPE,
                        [c_cos, c_sin],
                        [&lead, &lead],
                        false,
                    );
                    shared.idx_k = Some(match &self.step {
                        None => k_row,
                        Some((slots, caches)) => {
                            let ik = caches.idx_k[l].as_ref().expect("idx_k cache");
                            if ratio > 1 {
                                m.cache_comp(ik, ratio as u32, &k_row, [*slots, self.positions])
                            } else {
                                k_row.append(ik, [*slots, self.positions])
                            }
                        }
                    });
                }
                let iq_raw = qr
                    .matmul(&ix.wq_b)
                    .reshape(cat(&lead, [INDEX_HEADS.into(), INDEX_DIM.into()]));
                let iq =
                    rope_heads_owned(&iq_raw, INDEX_HEADS, INDEX_NOPE, [cos, sin], &lead, false);
                let w_scale = 1.0 / ((c.index.dim * c.index.heads) as f32).sqrt();
                let iw = h.matmul(&ix.weights_proj).scale(w_scale);
                let is_cand_src = c.index.candidate_source == Some(l);
                let uses_cand = c.index.candidate_source.is_some_and(|src| src < l);
                let scfg = SparseIndex {
                    ratio: ratio as u32,
                    topk: c.index.topk as u32,
                    cand_topk: if is_cand_src {
                        c.index.candidate_topk_blocks as u32
                    } else {
                        0
                    },
                    block_size: if is_cand_src || uses_cand {
                        c.index.candidate_block_size as u32
                    } else {
                        0
                    },
                    cand_off: if uses_cand { c.index.topk as u32 } else { 0 },
                    has_cand: uses_cand,
                    ragged: step_ids.is_some(),
                };
                let idx_k = shared.idx_k.as_ref().expect("shared idx_k");
                let cand_in = uses_cand.then(|| shared.cand.as_ref().expect("shared cand"));
                let raw_ids = m.sparse_index(scfg, [&iq, &iw, idx_k], cand_in, step_ids);
                if is_cand_src {
                    shared.cand = Some(raw_ids.clone());
                }
                shared.ids = Some(if is_cand_src && step_ids.is_some() {
                    raw_ids.slice(lead.len() as u32, 0u64, c.index.topk)
                } else {
                    raw_ids
                });
            }
        }
        let kv_raw = wkv_raw.rms_norm(&w.kv_norm, c.eps);
        let win_kv_row =
            crate::ernie55::rope_tail_at(&kv_raw, feat, NOPE, [cos, sin], [&lead, &lead], false);
        let [y] = m.composite(Composite::Attention, || {
            let q_raw = qr
                .matmul(&w.wq_b)
                .reshape(cat(&lead, [Heads.into(), HeadDim.into()]));
            let q = rope_heads(&q_raw, Heads, NOPE, [cos, sin], &lead, false);
            let win_kv = win_kv_row.reshape(cat(&lead, [1u64.into(), HeadDim.into()]));
            let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
            let swa_all = match &self.step {
                None => win_kv,
                Some((slots, caches)) => win_kv.append(&caches.swa[l], [*slots, self.positions]),
            };
            let out = if ratio == 0 {
                let mask = Mask::Back(c.sliding_window.saturating_sub(1));
                match &self.step {
                    None => m.attend_sinks(
                        mask,
                        scale,
                        [&q, &swa_all, &swa_all],
                        None,
                        w.attn_sink.stored(),
                    ),
                    Some((slots, _)) => m.attend_rows_sinks(
                        mask,
                        scale,
                        [&q, &swa_all, &swa_all],
                        [*slots, self.positions],
                        None,
                        w.attn_sink.stored(),
                    ),
                }
            } else {
                let dcfg = DualAttend {
                    window: c.sliding_window as u32,
                    ratio: ratio as u32,
                    scale,
                    topk: c.index.topk as u32,
                    ragged: step_ids.is_some(),
                };
                let comp_kv = shared.comp.as_ref().expect("shared comp_kv");
                let ids = shared.ids.as_ref().expect("shared topk ids");
                m.dual_attend(
                    dcfg,
                    [&q, &swa_all, comp_kv, ids, w.attn_sink.stored()],
                    step_ids,
                )
            };
            let o = rope_heads(&out, Heads, NOPE, [cos, sin], &lead, true);
            [self.group_out(&o, &w.wo_a).matmul(&w.wo_b)]
        });
        y
    }

    fn run<R: Routed>(
        &self,
        w: &Ds41<R>,
        tokens: &Tensor,
        ple: Option<&Tensor>,
        visual: Option<(&Tensor, &Tensor)>,
        tap_layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let axis = lead.len() as u32;
        let body = || {
            let need_r2 = w
                .layers
                .iter()
                .enumerate()
                .any(|(l, ly)| c.compress_ratios[l] > 1 && ly.attn.compressor.is_some());
            let pair = |on: bool, e: [&Embed; 2]| {
                on.then(|| [m.embed(self.positions, e[0]), m.embed(self.positions, e[1])])
            };
            let ropes = [
                pair(c.compress_ratios.contains(&0), [&w.plain_cos, &w.plain_sin]),
                pair(
                    c.compress_ratios.iter().any(|&r| r > 0),
                    [&w.yarn_cos, &w.yarn_sin],
                ),
                pair(need_r2, [&w.yarn_cos_r2, &w.yarn_sin_r2]),
            ];
            let base_emb = m.embed(tokens, &w.embed);
            let emb = match visual {
                Some((embeds, mask)) => base_emb.mul(&mask.expand(axis, Hidden)).add(embeds),
                None => base_emb,
            };
            let vis_mask = visual.map(|(_, mask)| mask);
            let mut state = emb
                .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
                .expand(axis, HC);
            let mut pre_prev: Option<Tensor> = None;
            let mut shared = SharedAttn {
                comp: None,
                idx_k: None,
                ids: None,
                cand: None,
            };
            let mut tapped = Vec::new();
            for (l, layer) in w.layers.iter().enumerate() {
                if let (Some(slot), Some(eng), Some(ple_t)) = (c.engram_slot(l), &layer.engram, ple)
                {
                    let off = slot as u64 * c.engram.as_ref().expect("engram").layer_dim();
                    let raw = ple_t.slice(axis, off, ENGRAM_DIM);
                    state = eng.apply(c, &state, &raw, &lead, vis_mask);
                }
                if tap_layers.contains(&(l as u64)) {
                    tapped.push(state.mean(axis));
                }
                let (x_attn, [attn_pre, attn_post, attn_comb]) =
                    self.hc_step(&layer.hc_attn, &state, pre_prev.as_ref(), &layer.attn_norm);
                let y_attn = self.attn(l, &layer.attn, &ropes, &x_attn, &mut shared);
                let mid = self.hc_apply(&state, &y_attn, &attn_post, &attn_comb);

                let (x_ffn, [ffn_pre, ffn_post, ffn_comb]) =
                    self.hc_step(&layer.hc_ffn, &mid, Some(&attn_pre), &layer.ffn_norm);
                let [y_ffn] = m.composite(Composite::Moe, || {
                    [layer.ffn.apply(m, c, &x_ffn, vis_mask, Some(tokens))]
                });
                state = self.hc_apply(&mid, &y_ffn, &ffn_post, &ffn_comb);
                pre_prev = Some(ffn_pre);
            }
            let hidden = self.hc_contract(&state, pre_prev.as_ref(), &w.norm);
            let logits = hidden.matmul(&w.head);
            (logits, tapped.into_iter().reduce(|a, b| a.concat(&b)))
        };
        if !tap_layers.is_empty() {
            let [logits, taps] = m.composite(Composite::Model, || {
                let (l, t) = body();
                [l, t.expect("requested taps")]
            });
            (logits, Some(taps))
        } else {
            let [logits] = m.composite(Composite::Model, || [body().0]);
            (logits, None)
        }
    }
}

fn make_caches(m: &Model, c: &Config) -> StepCaches {
    let swa_ty = TensorType::new(rows([1u64.into(), HeadDim.into()]), DType::F32);
    let pool_r2_ty = TensorType::new([Seqs, POOL_R2_ROWS, HeadDim], DType::F32);
    let comp_r2_ty = TensorType::new([Seqs, Context, COMP_R2_KV], DType::F32);
    let comp_r1_ty = TensorType::new([Seqs, Context, HeadDim], DType::F32);
    let idx_r2_ty = TensorType::new([Seqs, Context, COMP_R2_IDX], DType::F32);
    let idx_r1_ty = TensorType::new([Seqs, Context, INDEX_DIM], DType::F32);
    let n = c.stack.layers as usize;
    let mut swa = Vec::with_capacity(n);
    let mut pool = Vec::with_capacity(n);
    let mut comp = Vec::with_capacity(n);
    let mut idx_k = Vec::with_capacity(n);
    for l in 0..n {
        swa.push(m.kept(swa_ty.clone()));
        let r = c.compress_ratios[l];
        let is_kv = c.is_kv_source(l);
        pool.push((is_kv && r > 1).then(|| m.kept(pool_r2_ty.clone())));
        comp.push(is_kv.then(|| {
            m.kept(if r > 1 {
                comp_r2_ty.clone()
            } else {
                comp_r1_ty.clone()
            })
        }));
        idx_k.push(is_kv.then(|| {
            m.kept(if r > 1 {
                idx_r2_ty.clone()
            } else {
                idx_r1_ty.clone()
            })
        }));
    }
    StepCaches {
        swa,
        pool,
        comp,
        idx_k,
    }
}

fn ple_port(c: &Config, lead: &[DimName]) -> Option<Port> {
    c.engram.as_ref().map(|_| {
        let mut s: Vec<DimExpr> = lead.iter().map(|&d| d.into()).collect();
        s.push(ENGRAM_LAYERS * ENGRAM_DIM);
        port(Role::Ple, s, DType::F32)
    })
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Ds41::<R>::declare(&m, c);
    let mut ports = Vec::with_capacity(5);
    ports.push(port(Role::Tokens, [Seqs, Context], DType::U32));
    ports.push(port(Role::Positions, [Seqs, Context], DType::U32));
    ports.extend(ple_port(c, &[Seqs, Context]));
    if c.multimodal {
        push_visual(&mut ports, &rows([]), false);
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let tokens = ins.next().expect("tokens");
    let positions = ins.next().expect("positions");
    let ple = c.engram.as_ref().map(|_| ins.next().expect("ple"));
    let vis = c
        .multimodal
        .then(|| (ins.next().expect("vis"), ins.next().expect("mask")));
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        step: None,
    };
    let vis_ref = vis.as_ref().map(|(e, mk)| (e, mk));
    let (logits, _) = pass.run(&w, &tokens, ple.as_ref(), vis_ref, &[]);
    m.finish([(Role::Logits, &logits)])
}

/// Ragged step graph with SWA and compressed KV caches.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = Ds41::<R>::declare(&m, c);
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple_in, vis_raw, allowed) =
        step_ports_vis(&m, masked, ple_port(c, &[Rows]), c.multimodal, false);
    let visual = vis_raw.as_ref().map(|(_, e, mk)| (e, mk));
    let caches = make_caches(&m, c);
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        step: Some((&slots, caches)),
    };
    let (logits, taps) = pass.run(&w, &tokens, ple_in.as_ref(), visual, &c.stack.taps);
    pick(&m, &logits, allowed.as_ref(), taps.as_ref())
}

tessera_models_core::traced!("ds41", Config::ds41_small, Config::ds41_flash, [Moe]);
