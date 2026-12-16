//! GLM-5.3-Flash: mHC, KDA, NoPE MLA, and clamped-SwiGLU MoE.

use crate::kda;
use crate::mla::MoeOf;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::NormGate;
use tessera_models_core::shared::{
    CalibTaps, CodedExperts, ExpertSet, HyperWeights, NOPE, PlainExperts, Stack, Steps, Swiglu,
    TapSink, cat, declare_parts, hc_post, part, push_visual, rows, step_ports_vis,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::{EPS, HEADS, HIDDEN, LAYERS, TIED, TOP_K, VOCAB};
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, GroupIndex, Kept,
    Linear, Mask, Model, Norm, PathSeg, Port, Role, Taps, Tensor, TensorType, Vector, Weights,
    mask_port, pick,
};

const Q_LATENT: DimName = DimName::named("QLatent");
const LATENT: DimName = DimName::named("Latent");
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const HC: DimName = DimName::named("Hc");
const HC_OUT: DimName = DimName::named("HcOut");
const HC_SCALE: DimName = DimName::named("HcScale");
const KDA_HEADS: DimName = DimName::named("KdaHeads");
const KDA_DIM: DimName = DimName::named("KdaDim");
const KDA_CONV: DimName = DimName::named("KdaConv");
const KDA_HIST: DimName = DimName::named("KdaHist");
const IDX_HEADS: DimName = DimName::named("IdxHeads");
const IDX_DIM: DimName = DimName::named("IdxDim");
const IDX_RATIO: DimName = DimName::named("IdxRatio");
const IDX_RAW_DIM: DimName = DimName::named("IdxRawDim");
const IDX_GRP_DIM: DimName = DimName::named("IdxGrpDim");
const KDA_LAYERS: DimName = DimName::named("KdaLayers");
const DSA_LAYERS: DimName = DimName::named("DsaLayers");
const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
const MOE_LAYERS: DimName = DimName::named("MoeLayers");

const IDX_NORM_EPS: f32 = 1e-6;

/// Compressed group DSA indexer dimensions.
#[derive(Clone, Copy, Debug)]
pub struct GroupIndexerConfig {
    pub heads: u64,
    pub dim: u64,
    pub ratio: u64,
    pub group_topk: u64,
    pub candidate_topk: u64,
}

/// Kimi Delta Attention (KDA) linear-attention dimensions.
#[derive(Clone, Copy, Debug)]
pub struct KdaConfig {
    pub heads: u64,
    pub head_dim: u64,
    pub conv_kernel: u64,
    pub gate_lower_bound: f32,
}

/// Full GLM-5.3-Flash configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    /// `true` for KDA linear attention, `false` for NoPE MLA + DSA.
    pub is_kda: Vec<bool>,
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub q_latent: u64,
    pub latent: u64,
    pub nope: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    pub swiglu_limit: Option<f32>,
    pub hc_mult: u64,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub eps: f32,
    pub kda: KdaConfig,
    pub index: GroupIndexerConfig,
    pub tied: bool,
    pub multimodal: bool,
    pub tree_verify: bool,
}

impl Config {
    /// Parses GLM-5.3-Flash `config.json` (nested `text_config` or flat).
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        let vocab: u64 = k.read(&at, VOCAB);
        let hidden: u64 = k.read(&at, HIDDEN);
        let layers: u64 = k.read(&at, LAYERS);
        let heads: u64 = k.read(&at, HEADS);
        let v_head_dim: u64 = k.read_or(&at, "v_head_dim", 256);
        let moe_ffn: u64 = k.read_or(&at, "moe_intermediate_size", 2048);
        let dense_ffn: u64 = k.read_or(&at, "intermediate_size", 12_288);
        let dense_layers: u64 = k.read_or(&at, "first_k_dense_replace", 3);
        let q_latent: u64 = k.read_or(&at, "q_lora_rank", 1536);
        let latent: u64 = k.read_or(&at, "kv_lora_rank", 512);
        let nope: u64 = k.read_or(&at, "qk_nope_head_dim", 256);
        let experts: u64 = k.read_or(&at, "n_routed_experts", 288);
        let top_k: u64 = k.read_or(&at, TOP_K, 8);
        let route_scale: f32 = k.read_or(&at, "routed_scaling_factor", 2.5);
        let limit: f32 = k.read_or(&at, "swiglu_limit", 10.0);
        let swiglu_limit = (limit > 0.0).then_some(limit);
        let hc_mult: u64 = k.read_or(&at, "hc_mult", 4);
        let hc_sinkhorn_iters: usize = k.read_or(&at, "hc_sinkhorn_iters", 20);
        let hc_eps: f32 = k.read_or(&at, "hc_eps", 1e-6);
        let eps: f32 = k.read_or(&at, EPS, 1e-5);
        let tied: bool = k.read_or(&at, TIED, false);

        let layer_types: Vec<String> = k.read_or(&at, "layer_types", Vec::new());
        let is_kda = if layer_types.len() == layers as usize {
            layer_types
                .iter()
                .map(|t| t == "linear_attention")
                .collect()
        } else {
            (0..layers).map(|l| (l + 1) % 4 != 0).collect()
        };

        let kda_heads: u64 = k.read_or(&at, "linear_attn_config.num_heads", 64);
        let kda_head_dim: u64 = k.read_or(&at, "linear_attn_config.head_dim", 128);
        let kda_conv: u64 = k.read_or(&at, "linear_attn_config.short_conv_kernel_size", 4);
        let kda_lower: f32 = k.read_or(&at, "linear_attn_config.gate_lower_bound", -5.0);

        let idx_heads: u64 = k.read_or(&at, "index_n_heads", 32);
        let idx_dim: u64 = k.read_or(&at, "index_head_dim", 128);
        let idx_ratio: u64 = k.read_or(&at, "index_kpool", 4).max(1);
        let idx_topk: u64 = k.read_or(&at, "index_topk", 2048);
        let always_tail: bool = k.read_or(&at, "index_kpool_always_select_tail", true);
        let base_groups = (idx_topk / idx_ratio).max(1);
        let (group_topk, candidate_topk) = if always_tail {
            // `base_groups` complete pools + current incomplete tail group.
            (base_groups + 1, (base_groups + 1) * idx_ratio)
        } else {
            (base_groups, base_groups * idx_ratio)
        };

        let stack = Stack::sized(
            [vocab, hidden, layers, heads, v_head_dim, moe_ffn],
            max_seqs,
            max_context,
        );
        Self {
            stack,
            is_kda,
            dense_layers,
            dense_ffn,
            q_latent,
            latent,
            nope,
            experts,
            top_k,
            route_scale,
            swiglu_limit,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            eps,
            kda: KdaConfig {
                heads: kda_heads,
                head_dim: kda_head_dim,
                conv_kernel: kda_conv,
                gate_lower_bound: kda_lower,
            },
            index: GroupIndexerConfig {
                heads: idx_heads,
                dim: idx_dim,
                ratio: idx_ratio,
                group_topk,
                candidate_topk,
            },
            tied,
            multimodal: false,
            tree_verify: false,
        }
    }

    /// Released GLM-5.3-Flash configuration.
    pub fn glm53f(max_seqs: u64, max_context: u64) -> Self {
        let is_kda = (0..45u64).map(|l| (l + 1) % 4 != 0).collect();
        Self {
            stack: Stack::sized([154_880, 4096, 45, 64, 256, 2048], max_seqs, max_context),
            is_kda,
            dense_layers: 3,
            dense_ffn: 12_288,
            q_latent: 1536,
            latent: 512,
            nope: 256,
            experts: 288,
            top_k: 8,
            route_scale: 2.5,
            swiglu_limit: Some(10.0),
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            eps: 1e-5,
            kda: KdaConfig {
                heads: 64,
                head_dim: 128,
                conv_kernel: 4,
                gate_lower_bound: -5.0,
            },
            index: GroupIndexerConfig {
                heads: 32,
                dim: 128,
                ratio: 4,
                group_topk: 513,
                candidate_topk: 2052,
            },
            tied: false,
            multimodal: false,
            tree_verify: false,
        }
    }

    /// Minimal two-layer GLM-5.3-Flash configuration for unit tests.
    pub fn glm53f_small() -> Self {
        let mut base = Self::glm53f(2, 16);
        base.stack = Stack::sized([32, 16, 2, 2, 8, 8], 2, 16);
        base.is_kda = vec![true, false];
        base.dense_layers = 1;
        base.dense_ffn = 16;
        base.q_latent = 8;
        base.latent = 8;
        base.nope = 8;
        base.experts = 4;
        base.top_k = 2;
        base.hc_sinkhorn_iters = 4;
        base.kda.heads = 2;
        base.kda.head_dim = 8;
        base.index.heads = 4;
        base.index.dim = 16;
        base.index.group_topk = 2;
        base.index.candidate_topk = 8;
        base
    }

    pub fn kda_count(&self) -> u64 {
        self.is_kda.iter().filter(|&&k| k).count() as u64
    }

    pub fn dsa_count(&self) -> u64 {
        self.is_kda.iter().filter(|&&k| !k).count() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let moe = self.stack.layers.saturating_sub(self.dense_layers);
        let hc_out = self.hc_mult * 2 + self.hc_mult * self.hc_mult;
        let own = vec![
            (Q_LATENT, self.q_latent),
            (LATENT, self.latent),
            (NOPE, self.nope),
            (DENSE_FFN, self.dense_ffn),
            (HC, self.hc_mult),
            (HC_OUT, hc_out),
            (HC_SCALE, 3),
            (KDA_HEADS, self.kda.heads),
            (KDA_DIM, self.kda.head_dim),
            (KDA_CONV, self.kda.conv_kernel),
            (KDA_HIST, self.kda.conv_kernel.saturating_sub(1)),
            (IDX_HEADS, self.index.heads),
            (IDX_DIM, self.index.dim),
            (IDX_RATIO, self.index.ratio),
            (IDX_RAW_DIM, 2 * self.index.dim),
            (IDX_GRP_DIM, self.index.dim / self.index.ratio.max(1)),
            (Experts, self.experts),
            (TopK, self.top_k),
            (KDA_LAYERS, self.kda_count()),
            (DSA_LAYERS, self.dsa_count()),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, moe),
        ];
        self.stack.dims(&own)
    }
}

/// Returns `[collapsed, post, comb_t]` where `comb_t = comb^T` `[.., HC, HC]`.
fn hc_pre(w: &HyperWeights, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> [Tensor; 3] {
    let axis = lead.len() as u32;
    let flat = hyper.reshape(cat(lead, [HC * Hidden]));
    let proj = flat.rms(c.eps).matmul(&w.fn_w);

    let sc = w.scale.stored().scale(1.0);
    let pre_s = sc.slice(0, 0u64, 1u64).expand(0, HC);
    let post_s = sc.slice(0, 1u64, 1u64).expand(0, HC);
    let comb_s = sc.slice(0, 2u64, 1u64).expand(0, HC * HC);
    let scales = pre_s.concat(&post_s).concat(&comb_s);
    let scaled = proj.mul(&scales).add_vector(&w.base);

    let pre = scaled
        .slice(axis, 0u64, HC)
        .act(Act::Sigmoid)
        .shift(c.hc_eps);
    let post = scaled.slice(axis, HC, HC).act(Act::Sigmoid).scale(2.0);
    let mut comb = scaled
        .slice(axis, HC * 2, HC * HC)
        .reshape(cat(lead, [HC.into(), HC.into()]))
        .softmax()
        .shift(c.hc_eps);

    // Transposed Sinkhorn-Knopp iterations (`comb^T @ residual`).
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    comb = comb.permute(&swap).unit_sum();
    for _ in 1..c.hc_sinkhorn_iters {
        comb = comb.permute(&swap).unit_sum().permute(&swap).unit_sum();
    }

    let collapsed = hyper.mix(axis, &pre);
    [collapsed, post, comb]
}

fn hc_apply_post(
    hyper: &Tensor,
    y: &Tensor,
    post: &Tensor,
    comb_t: &Tensor,
    lead: &[DimExpr],
) -> Tensor {
    let axis = lead.len() as u32;
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    let h_t = hyper.permute(&swap);
    let mixed = comb_t.matmul_rows(&h_t);
    hc_post(&mixed, y, post, lead, HC)
}

/// Kimi Delta Attention (KDA) linear attention with vector per-channel decay.
#[derive(Weights)]
struct KdaAttn {
    #[shape(Hidden, KDA_HEADS * KDA_DIM)]
    q_proj: Linear,
    #[shape(Hidden, KDA_HEADS * KDA_DIM)]
    k_proj: Linear,
    #[shape(Hidden, KDA_HEADS * KDA_DIM)]
    v_proj: Linear,
    #[shape(KDA_HEADS * KDA_DIM, KDA_CONV)]
    conv_q: Taps,
    #[shape(KDA_HEADS * KDA_DIM, KDA_CONV)]
    conv_k: Taps,
    #[shape(KDA_HEADS * KDA_DIM, KDA_CONV)]
    conv_v: Taps,
    #[shape(Hidden, KDA_DIM)]
    f_a: Linear,
    #[shape(KDA_DIM, KDA_HEADS * KDA_DIM)]
    f_b: Linear,
    #[shape(KDA_HEADS * KDA_DIM)]
    dt_bias: Vector,
    #[shape(KDA_HEADS)]
    a_log: Vector,
    #[shape(Hidden, KDA_HEADS)]
    b_proj: Linear,
    #[shape(Hidden, KDA_DIM)]
    g_a: Linear,
    #[shape(KDA_DIM, KDA_HEADS * KDA_DIM)]
    g_b: Linear,
    #[shape(KDA_DIM)]
    o_norm: Norm,
    #[shape(KDA_HEADS * KDA_DIM, Hidden)]
    o_proj: Linear,
}

impl KdaAttn {
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        lead: &[DimExpr],
        step: kda::Step,
    ) -> Tensor {
        let pair = [KDA_HEADS.into(), KDA_DIM.into()];
        let heads = (lead, [KDA_HEADS, KDA_DIM]);
        let width = c.kda.head_dim as f32;
        let proj = [&self.q_proj, &self.k_proj, &self.v_proj];
        let taps = [&self.conv_q, &self.conv_k, &self.conv_v];
        let [q, k, v] = kda::qkv(h, proj, taps, heads, width, step);

        let fg = h
            .matmul(&self.f_a)
            .matmul(&self.f_b)
            .add_vector(&self.dt_bias)
            .reshape(cat(lead, pair));
        let a_exp = self
            .a_log
            .stored()
            .act(Act::Exp)
            .reshape(vec![KDA_HEADS.into(), DimExpr::Const(1)])
            .expand(1, KDA_DIM);
        let decay = fg
            .mul(&a_exp)
            .act(Act::Sigmoid)
            .scale(c.kda.gate_lower_bound);
        let rate = h.matmul(&self.b_proj).act(Act::Sigmoid);

        let by = NormGate {
            norm: &self.o_norm,
            eps: c.eps,
            act: Act::Sigmoid,
            gate_first: true,
        };
        let z = h.matmul(&self.g_a).matmul(&self.g_b);
        let gates = [&decay, &rate];
        kda::mix(
            m,
            [&q, &k, &v],
            gates,
            heads,
            (&by, &z),
            &self.o_proj,
            width,
            step,
        )
    }
}

/// NoPE compressed group DSA indexer without post-pool norm.
struct GlmIndexer {
    wq_b: Linear,
    wk: Linear,
    k_norm: Norm,
    k_bias: Vector,
    weights_proj: Linear,
    compress_gate: Linear,
    ape: Tensor,
}

struct IdxStep<'a> {
    slots: &'a Tensor,
    raw: &'a Kept,
    grp: &'a Kept,
    tree: Option<(&'a Tensor, &'a Tensor)>,
}

struct DsaStep<'a> {
    slots: &'a Tensor,
    kv: &'a Kept,
    raw: &'a Kept,
    grp: &'a Kept,
    tree: Option<(&'a Tensor, &'a Tensor, &'a Tensor)>,
}

impl GlmIndexer {
    fn declare(m: &Model, path: &mut Vec<PathSeg>) -> Self {
        let hid: DimExpr = Hidden.into();
        let ql: DimExpr = Q_LATENT.into();
        let d: DimExpr = IDX_DIM.into();
        path.push(PathSeg::Field("ape".into()));
        let ape = m.weight(path, TensorType::new([IDX_RATIO, IDX_DIM], DType::F32));
        path.pop();
        Self {
            wq_b: part(m, path, "wq_b", &[ql, IDX_HEADS * IDX_DIM]),
            wk: part(m, path, "wk", &[hid.clone(), d.clone()]),
            k_norm: part(m, path, "k_norm", std::slice::from_ref(&d)),
            k_bias: part(m, path, "k_bias", std::slice::from_ref(&d)),
            weights_proj: part(m, path, "weights_proj", &[hid.clone(), IDX_HEADS.into()]),
            compress_gate: part(m, path, "compress_gate", &[hid, d]),
            ape,
        }
    }

    fn pick(
        &self,
        m: &Model,
        c: &Config,
        [h, qr, positions]: [&Tensor; 3],
        lead: &[DimExpr],
        step: Option<IdxStep<'_>>,
    ) -> Tensor {
        let ix = c.index;
        let q = qr
            .matmul(&self.wq_b)
            .reshape(cat(lead, [IDX_HEADS.into(), IDX_DIM.into()]));
        let hw_scale = 1.0 / ((ix.heads * ix.dim) as f32).sqrt();
        let hw = h.matmul(&self.weights_proj).scale(hw_scale);
        let kv = h
            .matmul(&self.wk)
            .center()
            .rms_norm(&self.k_norm, IDX_NORM_EPS)
            .add_vector(&self.k_bias);
        let kg = h.matmul(&self.compress_gate);
        let cfg = GroupIndex {
            ratio: ix.ratio as u32,
            rope: 0,
            theta: 1.0,
            // Negative eps disables post-pool RMSNorm (`k_norm` was applied pre-pool).
            eps: -1.0,
            group_topk: ix.group_topk as u32,
            candidate_topk: ix.candidate_topk as u32,
            raw_state: None,
            group_cache: None,
            tree: false,
        };
        let kn = self.k_bias.stored();
        match step {
            Some(IdxStep {
                slots,
                raw,
                grp,
                tree: Some((rope_pos, parents)),
            }) => m.group_index_tree(
                cfg,
                [&q, &hw, &kv, &kg, &self.ape, kn],
                [slots, rope_pos, positions, parents],
                [raw, grp],
            ),
            Some(IdxStep {
                slots,
                raw,
                grp,
                tree: None,
            }) => m.group_index_rows(
                cfg,
                [&q, &hw, &kv, &kg, &self.ape, kn],
                [slots, positions],
                [raw, grp],
            ),
            None => m.group_index(cfg, [&q, &hw, &kv, &kg, &self.ape, kn, positions]),
        }
    }
}

/// NoPE MLA attention block paired with `GlmIndexer`.
struct DsaAttn {
    q_a: Linear,
    q_norm: Norm,
    q_b: Linear,
    kv_a: Linear,
    kv_norm: Norm,
    kv_b: Linear,
    o_proj: Linear,
    indexer: GlmIndexer,
}

impl Weights for DsaAttn {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, _shape: &[DimExpr]) -> Self {
        let hid: DimExpr = Hidden.into();
        let ql: DimExpr = Q_LATENT.into();
        let lat: DimExpr = LATENT.into();
        path.push(PathSeg::Field("indexer".into()));
        let indexer = GlmIndexer::declare(m, path);
        path.pop();
        Self {
            q_a: part(m, path, "q_a", &[hid.clone(), ql.clone()]),
            q_norm: part(m, path, "q_norm", std::slice::from_ref(&ql)),
            q_b: part(m, path, "q_b", &[ql, Heads * NOPE]),
            kv_a: part(m, path, "kv_a", &[hid.clone(), lat.clone()]),
            kv_norm: part(m, path, "kv_norm", std::slice::from_ref(&lat)),
            kv_b: part(m, path, "kv_b", &[lat, Heads * (NOPE + HeadDim)]),
            o_proj: part(m, path, "o_proj", &[Heads * HeadDim, hid]),
            indexer,
        }
    }
}

impl DsaAttn {
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        positions: &Tensor,
        lead: &[DimExpr],
        step: Option<DsaStep<'_>>,
    ) -> Tensor {
        let qr = h.matmul(&self.q_a).rms_norm(&self.q_norm, c.eps);
        let latent = h.matmul(&self.kv_a).rms_norm(&self.kv_norm, c.eps);
        let idx_step = step.as_ref().map(|st| IdxStep {
            slots: st.slots,
            raw: st.raw,
            grp: st.grp,
            tree: st.tree.map(|(rp, _, pa)| (rp, pa)),
        });
        let picked = self.indexer.pick(m, c, [h, &qr, positions], lead, idx_step);
        let q_nope = qr
            .matmul(&self.q_b)
            .reshape(cat(lead, [Heads.into(), NOPE.into()]));
        let scale = 1.0 / (c.nope as f32).sqrt();
        let out = match step {
            None => {
                let per_head = latent
                    .matmul(&self.kv_b)
                    .reshape(cat(lead, [Heads.into(), NOPE + HeadDim]));
                let axis = lead.len() as u32 + 1;
                let k = per_head.slice(axis, 0u64, NOPE);
                let v = per_head.slice(axis, NOPE, HeadDim);
                m.attend(Mask::Causal, scale, [&q_nope, &k, &v], Some(&picked))
            }
            Some(st) => {
                let by = [st.slots, positions];
                let kv_row = latent.reshape(cat(lead, [DimExpr::Const(1), LATENT.into()]));
                let k = kv_row.append(st.kv, by);
                let set = || {
                    self.kv_b
                        .stored()
                        .reshape(vec![Heads.into(), NOPE + HeadDim, LATENT.into()])
                };
                let swap = [1, 0, 2];
                let to_latent = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_lat = q_nope.permute(&swap).matmul_rows(&to_latent).permute(&swap);
                let attn = match st.tree {
                    Some((_, meta, _)) => m.attend_tree_rows(
                        Mask::Causal,
                        scale,
                        [&q_lat, &k, &k],
                        by,
                        [Some(&picked), None],
                        meta,
                    ),
                    None => m.attend_rows(Mask::Causal, scale, [&q_lat, &k, &k], by, Some(&picked)),
                };
                attn.permute(&swap)
                    .matmul_rows(&set().slice(1, NOPE, HeadDim))
                    .permute(&swap)
            }
        };
        out.reshape(cat(lead, [Heads * HeadDim]))
            .matmul(&self.o_proj)
    }
}

/// Clamped SwiGLU: `silu(min(gate, lim)) * clamp(up, -lim, lim)`.
pub(crate) fn clamped_swiglu(gate: Tensor, up: Tensor, limit: Option<f32>) -> Tensor {
    match limit {
        Some(lim) => gate.min(lim).act(Act::Silu).mul(&up.min(lim).max(-lim)),
        None => gate.act(Act::Silu).mul(&up),
    }
}

fn eval_dense_swiglu(s: &Swiglu, h: &Tensor, limit: Option<f32>) -> Tensor {
    clamped_swiglu(h.matmul(&s.gate), h.matmul(&s.up), limit).matmul(&s.down)
}

fn apply_moe<E: ExpertSet>(moe: &MoeOf<E>, m: &Model, c: &Config, h: &Tensor) -> Tensor {
    let scores = h.matmul(&moe.router).act(Act::Sigmoid);
    let ids = scores.add_vector(&moe.router_bias).top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
    let lim = c.swiglu_limit;
    let join = |g: Tensor, u: Tensor| clamped_swiglu(g, u, lim);
    let (routed, _) = moe.experts.apply_with(m, h, [&ids, &gates], &join);
    let shared = eval_dense_swiglu(&moe.shared, h, lim);
    routed.add(&shared)
}

/// Full GLM-5.3-Flash weights.
struct Glm53f<E: ExpertSet> {
    embed: Embed,
    attn_hc: Vec<HyperWeights>,
    ffn_hc: Vec<HyperWeights>,
    attn_norm: Vec<Norm>,
    mlp_norm: Vec<Norm>,
    kda: Vec<KdaAttn>,
    dsa: Vec<DsaAttn>,
    dense: Vec<Swiglu>,
    moe: Vec<MoeOf<E>>,
    norm: Norm,
    head: Option<Linear>,
}

impl<E: ExpertSet> Glm53f<E> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut p = Vec::new();
        let hid: DimExpr = Hidden.into();
        let hc_shape = [HC * Hidden, HC_OUT.into(), HC_SCALE.into()];
        let layers = c.stack.layers as usize;
        let kda_n = c.kda_count() as usize;
        let dsa_n = c.dsa_count() as usize;
        let dense_n = c.dense_layers as usize;
        let moe_n = layers.saturating_sub(dense_n);
        Self {
            embed: part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]),
            attn_hc: declare_parts(m, &mut p, "attn_hc", layers, &hc_shape),
            ffn_hc: declare_parts(m, &mut p, "ffn_hc", layers, &hc_shape),
            attn_norm: declare_parts(m, &mut p, "attn_norm", layers, std::slice::from_ref(&hid)),
            mlp_norm: declare_parts(m, &mut p, "mlp_norm", layers, std::slice::from_ref(&hid)),
            kda: declare_parts(m, &mut p, "kda", kda_n, &[]),
            dsa: declare_parts(m, &mut p, "dsa", dsa_n, &[]),
            dense: declare_parts(
                m,
                &mut p,
                "dense",
                dense_n,
                &[hid.clone(), DENSE_FFN.into()],
            ),
            moe: declare_parts(m, &mut p, "moe", moe_n, &[]),
            norm: part(m, &mut p, "norm", std::slice::from_ref(&hid)),
            head: (!c.tied).then(|| part(m, &mut p, "head", &[hid, Vocab.into()])),
        }
    }
}

struct StepCaches {
    kda_conv: Vec<[Kept; 3]>,
    kda_state: Vec<Kept>,
    dsa_kv: Vec<Kept>,
    idx_raw: Vec<Kept>,
    idx_grp: Vec<Kept>,
}

struct StepState<'a> {
    slots: &'a Tensor,
    taps: &'a [u64],
    tree: Option<(&'a Tensor, &'a Tensor, &'a Tensor)>,
    caches: &'a StepCaches,
}

fn run<E: ExpertSet>(
    m: &Model,
    c: &Config,
    w: &Glm53f<E>,
    ([tokens, positions], visual): ([&Tensor; 2], Option<(&Tensor, &Tensor)>),
    step: Option<&StepState>,
    _calib: &CalibTaps,
) -> (Tensor, Option<Tensor>) {
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => vec![Seqs.into(), Context.into()],
    };
    let hc_axis = lead.len() as u32;
    let body = || {
        let base_emb = m.embed(tokens, &w.embed);
        let emb = match visual {
            Some((embeds, mask)) => base_emb.mul(&mask.expand(hc_axis, Hidden)).add(embeds),
            None => base_emb,
        };
        let mut hyper = emb
            .reshape(cat(&lead, [DimExpr::Const(1), Hidden.into()]))
            .expand(hc_axis, HC);
        let mut sink = TapSink::new(step.map_or(&[][..], |st| st.taps));
        let (mut ki, mut di, mut mi) = (0usize, 0usize, 0usize);
        for l in 0..c.stack.layers as usize {
            let [next] = m.composite(Composite::Layer, || {
                let [a_in, a_post, a_comb] = hc_pre(&w.attn_hc[l], &hyper, &lead, c);
                let a_normed = a_in.rms_norm(&w.attn_norm[l], c.eps);
                let [a_out] = m.composite(Composite::Attention, || {
                    if c.is_kda[l] {
                        let kda_step = step.map(|st| {
                            let conv = [
                                &st.caches.kda_conv[ki][0],
                                &st.caches.kda_conv[ki][1],
                                &st.caches.kda_conv[ki][2],
                            ];
                            let (pos, pa) = match st.tree {
                                Some((rp, _, pa)) => (rp, Some(pa)),
                                None => (positions, None),
                            };
                            (conv, &st.caches.kda_state[ki], [st.slots, pos], pa)
                        });
                        let out = w.kda[ki].apply(m, c, &a_normed, &lead, kda_step);
                        ki += 1;
                        [out]
                    } else {
                        let dsa_step = step.map(|st| DsaStep {
                            slots: st.slots,
                            kv: &st.caches.dsa_kv[di],
                            raw: &st.caches.idx_raw[di],
                            grp: &st.caches.idx_grp[di],
                            tree: st.tree,
                        });
                        let out = w.dsa[di].apply(m, c, &a_normed, positions, &lead, dsa_step);
                        di += 1;
                        [out]
                    }
                });
                let h = hc_apply_post(&hyper, &a_out, &a_post, &a_comb, &lead);
                let [m_in, m_post, m_comb] = hc_pre(&w.ffn_hc[l], &h, &lead, c);
                let m_normed = m_in.rms_norm(&w.mlp_norm[l], c.eps);
                let [m_out] = if (l as u64) < c.dense_layers {
                    m.composite(Composite::Mlp, || {
                        [eval_dense_swiglu(&w.dense[l], &m_normed, c.swiglu_limit)]
                    })
                } else {
                    let moe = &w.moe[mi];
                    mi += 1;
                    m.composite(Composite::Moe, || [apply_moe(moe, m, c, &m_normed)])
                };
                [hc_apply_post(&h, &m_out, &m_post, &m_comb, &lead)]
            });
            hyper = next;
            if step.is_some_and(|st| st.taps.contains(&(l as u64 + 1))) {
                sink.record(l as u64 + 1, &hyper.mean(hc_axis));
            }
        }
        let hidden = hyper.mean(hc_axis).rms_norm(&w.norm, c.eps);
        sink.record(c.stack.layers + 1, &hidden);
        let logits = w
            .head
            .as_ref()
            .map_or_else(|| hidden.unembed(&w.embed), |h| hidden.matmul(h));
        (logits, sink.join())
    };
    wrap_model_composite(m, step.is_some_and(|st| !st.taps.is_empty()), body)
}

fn wrap_model_composite(
    m: &Model,
    taps: bool,
    body: impl FnOnce() -> (Tensor, Option<Tensor>),
) -> (Tensor, Option<Tensor>) {
    if !taps {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        return (logits, None);
    }
    let [logits, collected] = m.composite(Composite::Model, || {
        let (l, t) = body();
        [l, t.expect("requested taps")]
    });
    (logits, Some(collected))
}

fn port(role: Role, shape: impl Into<tessera_trace::Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// Whole-sequence forward graph.
pub fn program<E: ExpertSet>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Glm53f::<E>::declare(&m, c);
    if !c.multimodal {
        let [tokens, positions] = m.entry(
            EntryKind::Forward,
            [
                port(Role::Tokens, [Seqs, Context], DType::U32),
                port(Role::Positions, [Seqs, Context], DType::U32),
            ],
        );
        let (logits, _) = run(
            &m,
            c,
            &w,
            ([&tokens, &positions], None),
            None,
            &CalibTaps::default(),
        );
        return m.finish([(Role::Logits, &logits)]);
    }
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    push_visual(&mut ports, &rows([]), false);
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let (logits, _) = run(
        &m,
        c,
        &w,
        ([&ins[0], &ins[1]], Some((&ins[2], &ins[3]))),
        None,
        &CalibTaps::default(),
    );
    m.finish([(Role::Logits, &logits)])
}

/// Ragged stepping graph with KDA and NoPE MLA caches.
pub fn stepper<E: ExpertSet>(c: &Config) -> Graph {
    let masked = c.stack.steps == Steps::Masked;
    let mut dims = c.dims();
    dims.extend([
        Dim::bounded(Rows, c.stack.max_context),
        Dim::bounded(Picks, c.stack.max_seqs),
    ]);
    let m = Model::new(dims);
    let w = Glm53f::<E>::declare(&m, c);
    let ([tokens, positions, slots], _, vis, allowed) =
        step_ports_vis(&m, masked, None, c.multimodal, false);
    let visual = vis.as_ref().map(|(_, e, mk)| (e, mk));

    let kda_n = c.kda_count() as usize;
    let dsa_n = c.dsa_count() as usize;
    let conv_ty = TensorType::new(
        vec![Seqs.into(), KDA_HIST.into(), KDA_HEADS * KDA_DIM],
        DType::F32,
    );
    let state_ty = TensorType::new([Seqs, KDA_HEADS, KDA_DIM, KDA_DIM], DType::F32);
    let kda_conv = (0..kda_n)
        .map(|_| {
            [
                m.kept(conv_ty.clone()),
                m.kept(conv_ty.clone()),
                m.kept(conv_ty.clone()),
            ]
        })
        .collect();
    let kda_state = (0..kda_n).map(|_| m.kept(state_ty.clone())).collect();

    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT.into()]), DType::F32);
    let raw_ty = TensorType::new([Seqs, IDX_RATIO, IDX_RAW_DIM], DType::F32);
    let grp_ty = TensorType::new([Seqs, Context, IDX_GRP_DIM], DType::F32);
    let dsa_kv = (0..dsa_n).map(|_| m.kept(kv_ty.clone())).collect();
    let idx_raw = (0..dsa_n).map(|_| m.kept(raw_ty.clone())).collect();
    let idx_grp = (0..dsa_n).map(|_| m.kept(grp_ty.clone())).collect();

    let caches = StepCaches {
        kda_conv,
        kda_state,
        dsa_kv,
        idx_raw,
        idx_grp,
    };
    let state = StepState {
        slots: &slots,
        taps: &c.stack.taps,
        tree: None,
        caches: &caches,
    };
    let (logits, taps) = run(
        &m,
        c,
        &w,
        ([&tokens, &positions], visual),
        Some(&state),
        &CalibTaps::default(),
    );
    let g = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if !c.tree_verify {
        return g;
    }
    let mut tports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::RopePositions, [Rows], DType::U32),
        port(Role::TreeMeta, vec![Rows.into(), 3u64.into()], DType::U32),
        port(Role::TreeParents, [Rows], DType::U32),
    ];
    if c.multimodal {
        push_visual(&mut tports, &[Rows.into()], false);
    }
    if masked {
        tports.push(mask_port());
    }
    let mut tins = m.entry_many(EntryKind::Step, &tports).into_iter();
    let mut next = || tins.next().unwrap();
    let [ttok, tkv, tslot, trope, tmeta, tpar] = [next(), next(), next(), next(), next(), next()];
    let tvis_owned = c.multimodal.then(|| (next(), next()));
    let tvis = tvis_owned.as_ref().map(|(e, mk)| (e, mk));
    let tallowed = tins.next();
    let tstate = StepState {
        slots: &tslot,
        taps: &c.stack.taps,
        tree: Some((&trope, &tmeta, &tpar)),
        caches: &caches,
    };
    let (tlogits, ttaps) = run(
        &m,
        c,
        &w,
        ([&ttok, &tkv], tvis),
        Some(&tstate),
        &CalibTaps::default(),
    );
    let _ = pick(&m, &tlogits, tallowed.as_ref(), ttaps.as_ref());
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, [Rows], DType::U32),
            port(Role::CompactSrc, [Rows], DType::U32),
            port(Role::CompactDst, [Rows], DType::U32),
        ],
    );
    let compacts: Vec<Tensor> = caches
        .dsa_kv
        .iter()
        .map(|kv| m.compact_kept(kv, &cs, &csrc, &cdst))
        .collect();
    let outs: Vec<(Role, &Tensor)> = compacts.iter().map(|t| (Role::CompactDst, t)).collect();
    m.finish_many(&outs)
}

pub type Plain = PlainExperts;
pub type Rotated = CodedExperts;

tessera_models_core::traced!(
    "glm53f",
    Config::glm53f_small,
    Config::glm53f,
    [PlainExperts]
);
