//! Ling (`bailing_hybrid`): KDA and gated MLA layers, group-routed MoE.

use crate::glm53f::clamped_swiglu;
use crate::kda;
use crate::mla::{self, Attention, DENSE_FFN, DENSE_LAYERS, MOE_LAYERS, MoeOf};
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    CodedExperts, Dense, ExpertSet, NormGate, PlainExperts, PreRotated, ROTATION, Rotated, Stack,
    Steps, Swiglu, TapSink, cat, part, port, rows,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::{EPS, HEADS, HIDDEN, LAYERS, TOP_K, VOCAB};
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Model,
    Norm, PathSeg, Role, Size, Taps, Tensor, TensorType, Vector, Weights, pick, step_ports_with,
    tokens,
};

const WINDOW: DimName = DimName::named("Window");
const KDA_HIST: DimName = DimName::named("KdaHist");
const KDA_LAYERS: DimName = DimName::named("KdaLayers");
const MLA_LAYERS: DimName = DimName::named("MlaLayers");
const GROUPS: DimName = DimName::named("Groups");
const GROUP_SIZE: DimName = DimName::named("GroupSize");
const KEEP_GROUPS: DimName = DimName::named("KeepGroups");
/// Bottleneck rank for ASVD-factored KDA decay gate (`f_a`, `f_b`).
pub(crate) const KDA_F_RANK: DimName = DimName::named("KdaFRank");
/// Bottleneck rank for ASVD-factored KDA output gate (`g_a`, `g_b`).
pub(crate) const KDA_G_RANK: DimName = DimName::named("KdaGRank");
/// A group scores the sum of its best two experts.
const GROUP_BEST: u64 = 2;
/// Moves a one-ulp gap past the clamp at `-1`.
const STEEP: f32 = 1.267_650_6e30;
/// Pushes experts of dropped groups below every kept score.
const DROP: f32 = 1e30;

/// Token mixer kind per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    Kda,
    Mla,
}

#[derive(Clone)]
pub struct Config {
    /// Sizes the MLA layers and the MoE share.
    pub base: mla::Config,
    pub layers: Vec<Mixing>,
    pub conv_window: u64,
    pub gate_lower_bound: f32,
    pub groups: u64,
    pub keep_groups: u64,
    /// Per layer clamp on routed experts.
    pub limits: Vec<Option<f32>>,
    /// Per layer clamp on the shared expert.
    pub shared_limits: Vec<Option<f32>>,
    /// Optional low-rank `[r_f, r_g]` for KDA `f`, `g`.
    pub kda_gate_ranks: Option<[u64; 2]>,
}

/// MLA each `every`-th layer and on the tail.
pub(crate) fn schedule(layers: u64, every: u64) -> Vec<Mixing> {
    let tail = layers / every * every;
    let mut kinds = Vec::with_capacity(layers as usize);
    for l in 0..layers {
        if (l + 1).is_multiple_of(every) || l >= tail {
            kinds.push(Mixing::Mla);
        } else {
            kinds.push(Mixing::Kda);
        }
    }
    kinds
}

fn limits(raw: &[f32]) -> Vec<Option<f32>> {
    raw.iter().map(|&l| (l > 0.0).then_some(l)).collect()
}

impl Config {
    /// Parses a Ling `config.json`, nested `text_config` or flat.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        for (name, want) in [
            ("score_function", serde_json::json!("sigmoid")),
            ("gated_attention_proj_granularity_type", "head_wise".into()),
            ("no_kda_lora", true.into()),
            ("group_norm_size", 1.into()),
            ("use_mla_nope", false.into()),
            ("moe_router_enable_expert_bias", true.into()),
            ("norm_topk_prob", true.into()),
            ("kda_safe_gate", true.into()),
            ("linear_silu", true.into()),
        ] {
            k.fix(&at, name, want);
        }
        k.fix(&at, "tie_word_embeddings", false.into());
        k.fix(&at, "rope_scaling", serde_json::Value::Null);
        k.fix(&at, "rope_interleave", true.into());
        k.fix(&at, "num_shared_experts", 1.into());
        let layers: u64 = k.read(&at, LAYERS);
        let heads: u64 = k.read(&at, HEADS);
        let head_dim: u64 = k.read(&at, "head_dim");
        let v_head_dim: u64 = k.read(&at, "v_head_dim");
        let ffn: u64 = k.read(&at, "moe_intermediate_size");
        let shared_ffn: u64 = k.read(&at, "moe_shared_expert_intermediate_size");
        if head_dim != v_head_dim {
            k.misfit("head_dim", format!("KDA and MLA share {v_head_dim}"));
        }
        if shared_ffn != ffn {
            k.misfit(
                "moe_shared_expert_intermediate_size",
                format!("must be {ffn}"),
            );
        }
        let sizes = [
            k.read(&at, VOCAB),
            k.read(&at, HIDDEN),
            layers,
            heads,
            v_head_dim,
            ffn,
        ];
        let base = mla::Config {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers: k.read(&at, "first_k_dense_replace"),
            nope: k.read(&at, "qk_nope_head_dim"),
            rope: k.read(&at, "qk_rope_head_dim"),
            rope_theta: k.read(&at, "rope_theta"),
            q_latent: k.read(&at, "q_lora_rank"),
            latent: k.read(&at, "kv_lora_rank"),
            dense_ffn: k.read(&at, "intermediate_size"),
            experts: k.read(&at, "num_experts"),
            top_k: k.read(&at, TOP_K),
            route_scale: k.read(&at, "routed_scaling_factor"),
            index: None,
            eps: k.read(&at, EPS),
            multimodal: false,
            tree_verify: false,
        };
        let every: u64 = k.read(&at, "layer_group_size");
        let kda_gate_ranks: Option<[u64; 2]> = k.read_or(&at, "kda_gate_ranks", None);
        if matches!(kda_gate_ranks, Some([0, _] | [_, 0])) {
            k.misfit("kda_gate_ranks", "ranks must be non-zero");
        }
        let routed: Vec<f32> = k.read(&at, "expert_swiglu_limit_list");
        let shared: Vec<f32> = k.read(&at, "share_expert_swiglu_limit_list");
        for (name, list) in [
            ("expert_swiglu_limit_list", &routed),
            ("share_expert_swiglu_limit_list", &shared),
        ] {
            if list.len() != layers as usize {
                k.misfit(name, format!("needs {layers} entries"));
            }
        }
        Self {
            base,
            layers: schedule(layers, every),
            conv_window: k.read(&at, "short_conv_kernel_size"),
            gate_lower_bound: k.read(&at, "kda_lower_bound"),
            groups: k.read(&at, "n_group"),
            keep_groups: k.read(&at, "topk_group"),
            limits: limits(&routed),
            shared_limits: limits(&shared),
            kda_gate_ranks,
        }
    }

    /// Ling-3.2-Flash at its released sizes.
    pub fn ling32_flash(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [157_184, 4096, 72, 64, 128, 1280];
        let clamp = |l| (l >= 64).then_some(10.0);
        Self {
            base: mla::Config {
                stack: Stack::sized(sizes, max_seqs, max_context),
                dense_layers: 4,
                nope: 128,
                rope: 64,
                rope_theta: 6e6,
                q_latent: 1536,
                latent: 512,
                dense_ffn: 10_240,
                experts: 512,
                top_k: 8,
                route_scale: 2.5,
                index: None,
                eps: 1e-6,
                multimodal: false,
                tree_verify: false,
            },
            layers: schedule(72, 8),
            conv_window: 4,
            gate_lower_bound: -5.0,
            groups: 8,
            keep_groups: 4,
            limits: (0..72).map(clamp).collect(),
            shared_limits: (0..72).map(clamp).collect(),
            kda_gate_ranks: None,
        }
    }

    /// Sets ASVD ranks `[r_f, r_g]` on KDA gates.
    pub fn with_gate_ranks(mut self, r_f: u64, r_g: u64) -> Self {
        assert!(r_f > 0 && r_g > 0, "KDA gate ranks must be non-zero");
        self.kda_gate_ranks = Some([r_f, r_g]);
        self
    }

    /// Four layers: both mixers, dense MLP, plain and clamped MoE.
    pub fn small() -> Self {
        let full = Self::ling32_flash(4, 16);
        Self {
            base: mla::Config {
                // Unequal `head_dim < nope + rope`, as released.
                stack: Stack::sized([64, 128, 4, 2, 16, 128], 4, 16),
                dense_layers: 1,
                nope: 16,
                rope: 8,
                q_latent: 32,
                latent: 32,
                dense_ffn: 64,
                experts: 8,
                top_k: 2,
                ..full.base
            },
            layers: schedule(4, 2),
            groups: 4,
            keep_groups: 2,
            limits: vec![None, None, None, Some(10.0)],
            shared_limits: vec![None, None, Some(10.0), Some(10.0)],
            ..full
        }
    }

    /// Index of layer `l` among the layers of its kind.
    pub fn slot(&self, l: usize) -> usize {
        let kind = self.layers[l];
        self.layers[..l].iter().filter(|&&k| k == kind).count()
    }

    fn count(&self, kind: Mixing) -> u64 {
        self.layers.iter().filter(|&&k| k == kind).count() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let groups = self.groups.max(1);
        let mut own = vec![
            (WINDOW, self.conv_window),
            (KDA_HIST, self.conv_window.saturating_sub(1)),
            (KDA_LAYERS, self.count(Mixing::Kda)),
            (MLA_LAYERS, self.count(Mixing::Mla)),
            (GROUPS, groups),
            (GROUP_SIZE, self.base.experts / groups),
            (KEEP_GROUPS, self.keep_groups),
        ];
        if let Some([r_f, r_g]) = self.kda_gate_ranks {
            own.push((KDA_F_RANK, r_f));
            own.push((KDA_G_RANK, r_g));
        }
        self.base.dims_with(&own)
    }

    /// Checked average bit-rate byte estimate per MTP-2 step.
    pub fn try_dense_bytes(
        &self,
        tp: u64,
        plan: &DenseBitPlan,
    ) -> Result<DenseFootprint, &'static str> {
        let ov = "dense footprint integer overflow";
        if tp == 0 {
            return Err("tp must be >= 1");
        }
        let kda_width = self
            .base
            .stack
            .heads
            .checked_mul(self.base.stack.head_dim)
            .ok_or(ov)?;
        let sharded = [
            kda_width,
            self.base.stack.heads,
            self.base.stack.ffn,
            self.base.dense_ffn,
            self.base.stack.vocab,
            self.base.q_latent,
        ];
        if sharded.iter().any(|&d| !d.is_multiple_of(tp)) {
            return Err("sharded dimension not divisible by tp");
        }
        let bpws = [
            plan.kda_qkv_bpw,
            plan.kda_fg_bpw,
            plan.kda_o_bpw,
            plan.kda_b_bpw,
            plan.mla_qkv_bpw,
            plan.mla_o_bpw,
            plan.dense_mlp_bpw,
            plan.shared_bpw,
            plan.router_bpw,
            plan.head_verify_bpw,
            plan.head_draft_bpw,
            plan.asvd_bpw,
            plan.asvd_res_bpw,
        ];
        if bpws.iter().any(|&v| !v.is_finite() || v < 0.0)
            || matches!(plan.asvd_f_rank, Some(0))
            || matches!(plan.asvd_g_rank, Some(0))
        {
            return Err("invalid bitwidth or zero ASVD rank");
        }
        let (kl, ml, dl) = (
            self.count(Mixing::Kda) as f64,
            self.count(Mixing::Mla) as f64,
            self.base.dense_layers as f64,
        );
        let moel = self
            .base
            .stack
            .layers
            .checked_sub(self.base.dense_layers)
            .ok_or("dense_layers exceeds layers")? as f64;
        let (h, kw, hl) = (
            self.base.stack.hidden,
            kda_width / tp,
            self.base.stack.heads / tp,
        );
        let mul = |a: u64, c: u64| a.checked_mul(c).ok_or(ov);
        let add = |a: u64, c: u64| a.checked_add(c).ok_or(ov);
        let b = |elems: u64, bpw: f64| (elems as f64) * (bpw / 8.0);
        let hw = mul(h, kw)?;
        let gate = |rk: Option<u64>| -> Result<f64, &'static str> {
            Ok(match rk {
                None => b(hw, plan.kda_fg_bpw),
                Some(r) => {
                    let fac = add(mul(h, r)?, mul(r, kw)?)?;
                    b(fac, plan.asvd_bpw)
                        + if plan.asvd_res_bpw > 0.0 {
                            b(hw, plan.asvd_res_bpw)
                        } else {
                            0.0
                        }
                }
            })
        };
        let nr = add(self.base.nope, self.base.rope)?;
        let lr = add(self.base.latent, self.base.rope)?;
        let mla_qkv = add(
            add(
                mul(h, self.base.q_latent / tp)?,
                mul(mul(self.base.q_latent, hl)?, nr)?,
            )?,
            mul(h, lr)?,
        )?;
        let head_elems = mul(self.base.stack.vocab / tp, h)?;
        let (h_hl, d_ffn, s_ffn, r_exp) = (
            mul(h, hl)?,
            mul(h, self.base.dense_ffn / tp)?,
            mul(h, self.base.stack.ffn / tp)?,
            mul(h, self.base.experts)?,
        );
        Ok(DenseFootprint {
            kda_qkv_mb: kl * 3.0 * b(hw, plan.kda_qkv_bpw) / 1e6,
            kda_fg_mb: kl * (gate(plan.asvd_f_rank)? + gate(plan.asvd_g_rank)?) / 1e6,
            kda_o_mb: kl * b(hw, plan.kda_o_bpw) / 1e6,
            kda_b_mb: kl * b(h_hl, plan.kda_b_bpw) / 1e6,
            mla_mb: ml
                * (b(mla_qkv, plan.mla_qkv_bpw) + b(hw, plan.mla_o_bpw) + b(h_hl, plan.kda_b_bpw))
                / 1e6,
            dense_mlp_mb: dl * 3.0 * b(d_ffn, plan.dense_mlp_bpw) / 1e6,
            shared_mb: moel * 3.0 * b(s_ffn, plan.shared_bpw) / 1e6,
            router_mb: moel * b(r_exp, plan.router_bpw) / 1e6,
            head_mb: (b(head_elems, plan.head_verify_bpw)
                + 2.0 * b(head_elems, plan.head_draft_bpw))
                / 1e6,
        })
    }

    /// Average bit-rate byte estimate per MTP-2 step.
    pub fn dense_bytes(&self, tp: u64, plan: &DenseBitPlan) -> DenseFootprint {
        self.try_dense_bytes(tp, plan).expect("valid TP and plan")
    }
}

/// Exact OCP MXINT8 row-wise bytes including partial 32-element blocks.
pub fn mxint8_padded_bytes(rows: u64, cols: u64) -> Result<u64, &'static str> {
    let row = cols
        .checked_add(cols.div_ceil(32))
        .ok_or("MXINT8 byte count overflow")?;
    rows.checked_mul(row).ok_or("MXINT8 byte count overflow")
}

/// Average-bpw policy for dense projections (excludes partial-block padding).
#[derive(Clone, Copy, Debug)]
pub struct DenseBitPlan {
    pub kda_qkv_bpw: f64,
    pub kda_fg_bpw: f64,
    pub kda_o_bpw: f64,
    pub kda_b_bpw: f64,
    pub mla_qkv_bpw: f64,
    pub mla_o_bpw: f64,
    pub dense_mlp_bpw: f64,
    pub shared_bpw: f64,
    pub router_bpw: f64,
    pub head_verify_bpw: f64,
    pub head_draft_bpw: f64,
    pub asvd_f_rank: Option<u64>,
    pub asvd_g_rank: Option<u64>,
    pub asvd_bpw: f64,
    pub asvd_res_bpw: f64,
}

impl DenseBitPlan {
    /// Stock baseline: MXINT8 dense, BF16 router and head.
    pub fn baseline_mxint8() -> Self {
        Self {
            kda_qkv_bpw: 8.25,
            kda_fg_bpw: 8.25,
            kda_o_bpw: 8.25,
            kda_b_bpw: 8.25,
            mla_qkv_bpw: 8.25,
            mla_o_bpw: 8.25,
            dense_mlp_bpw: 8.25,
            shared_bpw: 8.25,
            router_bpw: 16.0,
            head_verify_bpw: 16.0,
            head_draft_bpw: 16.0,
            asvd_f_rank: None,
            asvd_g_rank: None,
            asvd_bpw: 0.0,
            asvd_res_bpw: 0.0,
        }
    }

    /// Mixed-bit Hadamard EXLR8 dense with Q8_0 router and DualHead.
    pub fn exlr8_mixed() -> Self {
        Self {
            kda_qkv_bpw: 3.5,
            kda_fg_bpw: 2.5,
            kda_o_bpw: 4.0,
            mla_qkv_bpw: 3.5,
            mla_o_bpw: 4.0,
            dense_mlp_bpw: 4.0,
            shared_bpw: 3.0,
            router_bpw: 8.5, // Q8_0 = 34 B / 32 elems = 8.5 bpw
            // DualHead INT4 screen plus 5.6% BF16 verify rescore.
            head_verify_bpw: 4.75 + 0.056 * 16.0,
            head_draft_bpw: 4.75,
            ..Self::baseline_mxint8()
        }
    }

    /// Mixed-bit EXLR8 dense stacked with ASVD KDA gates.
    pub fn exlr8_mixed_asvd(r_f: u64, r_g: u64, res_bpw: f64) -> Self {
        Self {
            asvd_f_rank: Some(r_f),
            asvd_g_rank: Some(r_g),
            asvd_bpw: 4.0,
            asvd_res_bpw: res_bpw,
            ..Self::exlr8_mixed()
        }
    }
}

/// Breakdown of per-rank dense + head MB/step for a Ling-3.2 configuration.
#[derive(Clone, Copy, Debug)]
pub struct DenseFootprint {
    pub kda_qkv_mb: f64,
    pub kda_fg_mb: f64,
    pub kda_o_mb: f64,
    pub kda_b_mb: f64,
    pub mla_mb: f64,
    pub dense_mlp_mb: f64,
    pub shared_mb: f64,
    pub router_mb: f64,
    pub head_mb: f64,
}

impl DenseFootprint {
    pub fn total_mb(&self) -> f64 {
        self.kda_qkv_mb
            + self.kda_fg_mb
            + self.kda_o_mb
            + self.kda_b_mb
            + self.mla_mb
            + self.dense_mlp_mb
            + self.shared_mb
            + self.router_mb
            + self.head_mb
    }

    pub fn total_gb(&self) -> f64 {
        self.total_mb() / 1e3
    }

    /// Speed-of-light lower bound (ms/step) on GB10 273 GB/s LPDDR5x.
    pub fn gb10_sol_ms(&self) -> f64 {
        self.total_mb() / 273.0
    }
}

/// Input gauge convention for dense projections (`PreRotated` shares one `hadamard(128)`).
pub trait DenseGauge: Dense {
    const PRE_ROTATED: bool = false;
}

/// Applies `D` to an unrotated activation, inserting `hadamard(ROTATION)` when `D::PRE_ROTATED`.
struct UnrotatedInput<'a, D: DenseGauge>(&'a D);

impl<D: DenseGauge> Weights for UnrotatedInput<'_, D> {
    fn declare(_: &Model, _: &mut Vec<PathSeg>, _: &[DimExpr]) -> Self {
        unreachable!("UnrotatedInput is a borrowing adapter")
    }
}

impl<D: DenseGauge> Dense for UnrotatedInput<'_, D> {
    fn apply(&self, x: &Tensor) -> Tensor {
        if D::PRE_ROTATED {
            self.0.apply(&x.hadamard(ROTATION))
        } else {
            self.0.apply(x)
        }
    }
}

impl DenseGauge for Linear {}
impl DenseGauge for Rotated {}
impl DenseGauge for PreRotated {
    const PRE_ROTATED: bool = true;
}

/// Factored `x -> (x @ a) @ b` gate projection.
pub struct Factored<D: Dense = Linear, const SLOT: u8 = 0> {
    pub a: D,
    pub b: D,
}

/// ASVD-factored KDA decay gate (`f.a`, `f.b`).
pub type FactoredF<D = Linear> = Factored<D, 0>;
/// ASVD-factored KDA output gate (`g.a`, `g.b`).
pub type FactoredG<D = Linear> = Factored<D, 1>;

impl<D: Dense, const SLOT: u8> Weights for Factored<D, SLOT> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let [inp, out] = match shape {
            [inp, out] => [inp.clone(), out.clone()],
            _ => panic!("{path:?}: Factored expects [in, out] shape"),
        };
        let rank: DimExpr = match SLOT {
            0 => KDA_F_RANK.into(),
            1 => KDA_G_RANK.into(),
            _ => panic!("unsupported Factored slot {SLOT}"),
        };
        Self {
            a: part(m, path, "a", &[inp, rank.clone()]),
            b: part(m, path, "b", &[rank, out]),
        }
    }
}

impl<D: DenseGauge, const SLOT: u8> Dense for Factored<D, SLOT> {
    fn apply(&self, x: &Tensor) -> Tensor {
        let low = self.a.apply(x);
        if D::PRE_ROTATED {
            self.b.apply(&low.hadamard(ROTATION))
        } else {
            self.b.apply(&low)
        }
    }
}

impl<D: DenseGauge, const SLOT: u8> DenseGauge for Factored<D, SLOT> {
    const PRE_ROTATED: bool = D::PRE_ROTATED;
}

/// Decay projection supporting fused `KDA_DECAY` and rotated dense.
pub trait KdaDecay: DenseGauge {
    fn eval_decay(
        &self,
        m: &Model,
        h: &Tensor,
        dt_bias: &Vector,
        a_log: &Vector,
        lower: f32,
        heads: [DimName; 2],
    ) -> Tensor;
}

impl KdaDecay for Linear {
    fn eval_decay(
        &self,
        m: &Model,
        h: &Tensor,
        dt_bias: &Vector,
        a_log: &Vector,
        lower: f32,
        heads: [DimName; 2],
    ) -> Tensor {
        let stored = [self.stored(), dt_bias.stored(), a_log.stored()];
        kda::decay(m, h, (self, dt_bias, stored), lower, heads)
    }
}

impl KdaDecay for Factored<Linear, 0> {
    fn eval_decay(
        &self,
        m: &Model,
        h: &Tensor,
        dt_bias: &Vector,
        a_log: &Vector,
        lower: f32,
        heads: [DimName; 2],
    ) -> Tensor {
        let low = h.matmul(&self.a);
        let stored = [self.b.stored(), dt_bias.stored(), a_log.stored()];
        kda::decay(m, &low, (&self.b, dt_bias, stored), lower, heads)
    }
}

macro_rules! impl_logit_decay {
    ($($t:ty),+ $(,)?) => {
        $(
            impl KdaDecay for $t {
                fn eval_decay(
                    &self,
                    _m: &Model,
                    h: &Tensor,
                    dt_bias: &Vector,
                    a_log: &Vector,
                    lower: f32,
                    heads: [DimName; 2],
                ) -> Tensor {
                    kda::decay_from_logits(self.apply(h), dt_bias, a_log, lower, heads)
                }
            }
        )+
    };
}

impl_logit_decay!(Rotated, PreRotated, Factored<Rotated, 0>, Factored<PreRotated, 0>);

/// KDA parameterized over dense `D` and gates `F`, `G`.
#[derive(Weights)]
struct Kda<D: DenseGauge = Linear, F: KdaDecay = D, G: DenseGauge = D> {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Heads * HeadDim)]
    pub q: D,
    #[shape(Hidden, Heads * HeadDim)]
    pub k: D,
    #[shape(Hidden, Heads * HeadDim)]
    pub v: D,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_q: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_k: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_v: Taps,
    #[shape(Hidden, Heads * HeadDim)]
    pub f: F,
    #[shape(Heads * HeadDim)]
    pub dt_bias: Vector,
    #[shape(Heads)]
    pub a_log: Vector,
    #[shape(Hidden, Heads)]
    pub b: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub g: G,
    #[shape(HeadDim)]
    pub o_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: D,
}

/// Full Ling weights over `E`, `D`, `F`, `G`.
#[derive(Weights)]
struct Bailing<E: ExpertSet, D: DenseGauge = Linear, F: KdaDecay = D, G: DenseGauge = D> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(KDA_LAYERS)]
    pub kda: Vec<Kda<D, F, G>>,
    /// The MLA layers, with `norm` as their input norm.
    #[shape(MLA_LAYERS)]
    pub mla: Vec<Attention>,
    /// One sigmoid gate per head, for each MLA layer.
    #[shape(MLA_LAYERS, Hidden, Heads)]
    pub gate: Vec<Linear>,
    #[shape(Layers, Hidden)]
    pub mlp_norm: Vec<Norm>,
    #[shape(DENSE_LAYERS, Hidden, DENSE_FFN)]
    pub dense: Vec<Swiglu<D>>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<MoeOf<E, D>>,
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Vocab)]
    pub head: Linear,
}

pub type Moe = PlainExperts;
pub type RotatedMoe = CodedExperts;

/// vLLM `SwigluStepAndMul`: `min(silu(gate), limit) * clamp(up, -limit, limit)`.
pub(crate) fn clamp_join(gate: Tensor, up: Tensor, limit: f32) -> Tensor {
    gate.act(Act::Silu)
        .min(limit)
        .mul(&up.min(limit).max(-limit))
}

/// Masks all but the best groups. Ties may keep more.
fn group_mask(biased: &Tensor, lead: &[DimExpr]) -> Tensor {
    let axis = lead.len() as u32;
    let grouped = biased.reshape(cat(lead, [GROUPS.into(), GROUP_SIZE.into()]));
    let best = grouped.take(&grouped.top_k(GROUP_BEST));
    let score = best.mean(axis + 1).scale(GROUP_BEST as f32);
    let kept = score.take(&score.top_k(KEEP_GROUPS)).scale(-1.0);
    let floor = kept.take(&kept.top_k(1u64));
    let gap = score.add(&floor.expand(axis, GROUPS));
    let drop = gap.scale(STEEP).max(-1.0).min(0.0).scale(DROP);
    drop.reshape(cat(lead, [GROUPS.into(), 1u64.into()]))
        .expand(axis + 1, GROUP_SIZE)
        .reshape(cat(lead, [Experts.into()]))
}

/// Each row's top experts in its best groups, with weights.
pub fn route(
    c: &Config,
    router: &Linear,
    bias: &Vector,
    h: &Tensor,
    lead: &[DimExpr],
) -> [Tensor; 2] {
    let scores = h.matmul(router).act(Act::Sigmoid);
    let biased = scores.add_vector(bias);
    let biased = if c.keep_groups < c.groups {
        biased.add(&group_mask(&biased, lead))
    } else {
        biased
    };
    let ids = biased.top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(c.base.route_scale);
    [ids, gates]
}

/// A SwiGLU MLP over `D`, clamped when `limit` is set.
fn shared_mlp<D: DenseGauge>(s: &Swiglu<D>, h: &Tensor, limit: Option<f32>) -> Tensor {
    let h_rot = D::PRE_ROTATED.then(|| h.hadamard(ROTATION));
    let h_in = h_rot.as_ref().unwrap_or(h);
    let inner = match limit {
        Some(lim) => clamp_join(s.gate.apply(h_in), s.up.apply(h_in), lim),
        None => s.gate.apply(h_in).act(Act::Silu).mul(&s.up.apply(h_in)),
    };
    if D::PRE_ROTATED {
        s.down.apply(&inner.hadamard(ROTATION))
    } else {
        s.down.apply(&inner)
    }
}

pub(crate) fn apply_moe<E: ExpertSet, D: DenseGauge>(
    w: &MoeOf<E, D>,
    m: &Model,
    c: &Config,
    l: usize,
    h: &Tensor,
    lead: &[DimExpr],
) -> Tensor {
    let picks = route(c, &w.router, &w.router_bias, h, lead);
    let shared = shared_mlp(&w.shared, h, c.shared_limits[l]);
    let [ids, gates] = &picks;
    let routed = match c.limits[l] {
        Some(lim) => {
            // vLLM `_swiglu_limit_torch`: `silu(min(gate, limit)) * clamp(up)`.
            let join = |g, u| clamped_swiglu(g, u, Some(lim));
            w.experts.apply_with(m, h, [ids, gates], &join).0
        }
        None => w.experts.apply(m, h, [ids, gates]),
    };
    routed.add(&shared)
}

/// Per-KDA-layer kept state for stepping.
struct KdaCache {
    conv: [Kept; 3],
    state: Kept,
}

/// State that one pass over the layers shares.
struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    /// When stepping: row slots, and each KDA layer's kept state.
    step: Option<(&'a Tensor, Vec<KdaCache>)>,
}

impl Pass<'_> {
    fn lead(&self) -> Vec<DimExpr> {
        match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        }
    }

    fn kda<D: DenseGauge, F: KdaDecay, G: DenseGauge>(
        &self,
        slot: usize,
        w: &Kda<D, F, G>,
        h: &Tensor,
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let step = self.step.as_ref().map(|(slots, caches)| {
            let at = &caches[slot];
            (at.conv.each_ref(), &at.state, [*slots, self.positions])
        });
        let lead = self.lead();
        let heads = (&lead[..], [Heads, HeadDim]);
        let width = c.base.stack.head_dim as f32;
        let h_rot =
            (D::PRE_ROTATED || F::PRE_ROTATED || G::PRE_ROTATED).then(|| h.hadamard(ROTATION));
        let input_for = |pre: bool| {
            if pre {
                h_rot.as_ref().expect("pre-rotated input")
            } else {
                h
            }
        };
        let taps = [&w.conv_q, &w.conv_k, &w.conv_v];
        let [q, k, v] = kda::qkv(
            input_for(D::PRE_ROTATED),
            [&w.q, &w.k, &w.v],
            taps,
            heads,
            width,
            step,
        );
        let decay =
            w.f.eval_decay(
                m,
                input_for(F::PRE_ROTATED),
                &w.dt_bias,
                &w.a_log,
                c.gate_lower_bound,
                [Heads, HeadDim],
            )
            .reshape(cat(&lead, [Heads.into(), HeadDim.into()]));
        let rate = h.matmul(&w.b).act(Act::Sigmoid);
        let by = NormGate {
            norm: &w.o_norm,
            eps: c.base.eps,
            act: Act::Sigmoid,
            gate_first: true,
        };
        let z = w.g.apply(input_for(G::PRE_ROTATED));
        let gates = [&decay, &rate];
        let o = UnrotatedInput(&w.o);
        kda::mix(m, [&q, &k, &v], gates, heads, (&by, &z), &o, width, step)
    }

    fn layer<E: ExpertSet, D: DenseGauge, F: KdaDecay, G: DenseGauge>(
        &self,
        w: &Bailing<E, D, F, G>,
        l: usize,
        x: &Tensor,
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let (slot, eps) = (c.slot(l), c.base.eps);
        let slots = self.step.as_ref().map(|(s, _)| *s);
        let [attn] = m.composite(Composite::Attention, || match c.layers[l] {
            Mixing::Kda => {
                let at = &w.kda[slot];
                [self.kda(slot, at, &x.rms_norm(&at.norm, eps))]
            }
            Mixing::Mla => {
                let at = (&w.mla[slot], &w.gate[slot]);
                let h = x.rms_norm(&at.0.norm, eps);
                [mla::gated_attention(
                    m,
                    &c.base,
                    at,
                    &h,
                    self.positions,
                    slots,
                )]
            }
        });
        let x = x.add(&attn);
        let h = x.rms_norm(&w.mlp_norm[l], eps);
        let [ffn] = match l.checked_sub(w.dense.len()) {
            None => m.composite(Composite::Mlp, || [shared_mlp(&w.dense[l], &h, None)]),
            Some(i) => {
                let lead = self.lead();
                let body = || [apply_moe(&w.moe[i], m, c, l, &h, &lead)];
                m.composite(Composite::Moe, body)
            }
        };
        x.add(&ffn)
    }

    /// Logits, and joined 1-based layer taps when requested.
    fn logits<E: ExpertSet, D: DenseGauge, F: KdaDecay, G: DenseGauge>(
        &self,
        w: &Bailing<E, D, F, G>,
        tokens: &Tensor,
        taps: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let run = |sink: &mut TapSink| {
            let mut x = m.embed(tokens, &w.embed);
            for l in 0..c.layers.len() {
                let [next] = m.composite(Composite::Layer, || [self.layer(w, l, &x)]);
                x = next;
                sink.record(l as u64 + 1, &x);
            }
            let h = x.rms_norm(&w.norm, c.base.eps);
            sink.record(c.base.stack.layers + 1, &h);
            h.matmul(&w.head)
        };
        if taps.is_empty() {
            let [logits] = m.composite(Composite::Model, || [run(&mut TapSink::new(&[]))]);
            return (logits, None);
        }
        let [logits, tapped] = m.composite(Composite::Model, || {
            let mut sink = TapSink::new(taps);
            let logits = run(&mut sink);
            [logits, sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }
}

/// One forward entry: tokens and positions in, logits out.
pub fn program<E: ExpertSet>(c: &Config) -> Graph {
    program_with::<E, Linear, Linear, Linear>(c)
}

/// Forward entry parameterized over `D`, `F`, and `G`.
pub fn program_with<E: ExpertSet, D: DenseGauge, F: KdaDecay, G: DenseGauge>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Bailing<E, D, F, G> = tessera_trace::declare(&m);
    let [tokens, positions] = tokens(&m);
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        step: None,
    };
    let (logits, _) = pass.logits(&w, &tokens, &[]);
    m.finish([(Role::Logits, &logits)])
}

/// One step entry: ragged rows in, tokens and logits out.
pub fn stepper<E: ExpertSet>(c: &Config) -> Graph {
    stepper_with::<E, Linear, Linear, Linear>(c)
}

/// Step entry parameterized over `D`, `F`, and `G`.
pub fn stepper_with<E: ExpertSet, D: DenseGauge, F: KdaDecay, G: DenseGauge>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.base.stack.max_context),
    });
    let m = Model::new(dims);
    let w: Bailing<E, D, F, G> = tessera_trace::declare(&m);
    let masked = c.base.stack.steps == Steps::Masked;
    let ([tok, pos, slots], _, allowed) = step_ports_with(&m, masked, None);
    let conv_ty = TensorType::new(
        vec![Seqs.into(), KDA_HIST.into(), Heads * HeadDim],
        DType::F32,
    );
    let state_ty = TensorType::new([Seqs, Heads, HeadDim, HeadDim], DType::F32);
    let mut caches = Vec::new();
    for _ in 0..c.count(Mixing::Kda) {
        caches.push(KdaCache {
            conv: std::array::from_fn(|_| m.kept(conv_ty.clone())),
            state: m.kept(state_ty.clone()),
        });
    }
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        step: Some((&slots, caches)),
    };
    let (logits, taps) = pass.logits(&w, &tok, &c.base.stack.taps);
    let g = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if c.base.stack.taps.is_empty() {
        return g;
    }
    // Shared unembed entry for the headless MTP drafter.
    let [h_in] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let head_logits = h_in.matmul(&w.head);
    let head_ids = head_logits.top_k(1u64).reshape([Rows]);
    m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)])
}

tessera_models_core::traced!("bailing", Config::small, Config::ling32_flash, [RotatedMoe]);
