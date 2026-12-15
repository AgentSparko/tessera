//! Nemotron-H: hybrid Mamba-2, NoPE GQA, and ReLU^2 MoE.

#[cfg(test)]
mod nemotron_h_test;

use crate::ergo::{CodedExperts, ErgoExperts, PlainExperts, expert_entries, step_logits};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    Attend, Stack, Steps, TapSink, part, port, sparse_pick, step_ports_vis,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, Graph, Kept, Linear, Mask, Model, Norm,
    PathSeg, Role, Taps, Tensor, TensorType, Vector, Weights, pick, sparse_ports_with, tokens,
};

const SSM_HEADS: DimName = DimName::named("SsmHeads");
const SSM_HEAD_DIM: DimName = DimName::named("SsmHeadDim");
const SSM_GROUPS: DimName = DimName::named("SsmGroups");
const SSM_GROUP_SIZE: DimName = DimName::named("SsmGroupSize");
const SSM_STATE: DimName = DimName::named("SsmState");
const WINDOW: DimName = DimName::named("Window");
const SSM_HIST: DimName = DimName::named("SsmHist");
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const SHARED_FFN: DimName = DimName::named("SharedFfn");

/// Per-layer mixer type in a Nemotron-H stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Mamba,
    Attention,
    Moe,
    Mlp,
}

/// Mamba-2 state-space dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MambaConfig {
    pub heads: u64,
    pub head_dim: u64,
    pub groups: u64,
    pub state_size: u64,
    pub conv_kernel: u64,
}

/// Nemotron-H language model configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Its `ffn` is the routed expert intermediate width.
    pub stack: Stack,
    pub kv_heads: u64,
    pub mamba: MambaConfig,
    pub blocks: Vec<BlockKind>,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    pub norm_topk: bool,
    pub eps: f32,
    pub tied: bool,
    /// Adds `Role::Visual` and `Role::VisualMask` step ports.
    pub multimodal: bool,
}

fn parse_blocks(k: &mut Keys, at: &At) -> Vec<BlockKind> {
    let list: Vec<String> = k.read_or(at, "layers_block_type", Vec::new());
    if !list.is_empty() {
        let mut out = Vec::with_capacity(list.len());
        for item in &list {
            match item.as_str() {
                "linear_attention" | "mamba" => out.push(BlockKind::Mamba),
                "full_attention" | "attention" => out.push(BlockKind::Attention),
                "moe" => out.push(BlockKind::Moe),
                "mlp" => out.push(BlockKind::Mlp),
                other => k.misfit("layers_block_type", format!("unsupported block {other}")),
            }
        }
        return out;
    }
    let pattern: String = k.read_or(at, "hybrid_override_pattern", String::new());
    if pattern.is_empty() {
        k.misfit("layers_block_type", "missing block layout");
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pattern.len());
    for ch in pattern.chars() {
        match ch {
            'M' => out.push(BlockKind::Mamba),
            '*' => out.push(BlockKind::Attention),
            'E' => out.push(BlockKind::Moe),
            '-' => out.push(BlockKind::Mlp),
            other => k.misfit(
                "hybrid_override_pattern",
                format!("unsupported block '{other}'"),
            ),
        }
    }
    out
}

impl Config {
    /// Reads Nemotron-H config from top-level or nested `text_config`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = if k.read_or::<u64>(&At::text(), HIDDEN, 0) > 0 {
            At::text()
        } else {
            At::top()
        };
        k.fix(&at, MODEL_TYPE.name, json!("nemotron_h"));
        k.fix(&at, ATTENTION_BIAS.name, json!(false));
        k.fix(&at, "mlp_bias", json!(false));
        k.fix(&at, "mamba_proj_bias", json!(false));
        k.fix(&at, "use_bias", json!(false));
        k.fix(&at, "use_conv_bias", json!(true));
        k.fix(&at, "mamba_hidden_act", json!("silu"));
        k.fix(&at, "mlp_hidden_act", json!("relu2"));
        k.fix(&at, "moe_latent_size", json!(null));
        k.fix(&at, "n_group", json!(1));
        k.fix(&at, "topk_group", json!(1));

        let vocab: u64 = k.read(&at, VOCAB);
        let hidden: u64 = k.read(&at, HIDDEN);
        let heads: u64 = k.read(&at, HEADS);
        let kv_heads: u64 = k.read(&at, KV_HEADS);
        let head_dim: u64 = k.read_or(&at, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let blocks = parse_blocks(k, &at);
        let layers: u64 = k.read_or(&at, LAYERS, blocks.len() as u64);
        if layers as usize != blocks.len() {
            k.misfit(LAYERS.name, "must match block list length");
        }
        let dense_ffn: u64 = k.read_or(&at, FFN, 0);
        let moe_ffn: u64 = k.read_or(&at, "moe_intermediate_size", dense_ffn);
        let n_shared: u64 = k.read_or(&at, "n_shared_experts", 1);
        let shared_each: u64 = k.read_or(&at, "moe_shared_expert_intermediate_size", 0);
        let fallback_experts: u64 = k.read_or(&at, "num_local_experts", 0);
        let experts: u64 = k.read_or(&at, "n_routed_experts", fallback_experts);
        let top_k: u64 = k.read_or(&at, TOP_K, 0);
        let norm_eps: f32 = k.read_or(&at, "norm_eps", 1e-5);
        let ln_eps: f32 = k.read_or(&at, "layer_norm_epsilon", norm_eps);
        let eps: f32 = k.read_or(&at, EPS, ln_eps);
        let mamba = MambaConfig {
            heads: k.read_or(&at, "mamba_num_heads", 0),
            head_dim: k.read_or(&at, "mamba_head_dim", 0),
            groups: k.read_or(&at, "n_groups", 1),
            state_size: k.read_or(&at, "ssm_state_size", 128),
            conv_kernel: k.read_or(&at, "conv_kernel", 4),
        };
        if blocks.contains(&BlockKind::Mamba)
            && (mamba.heads == 0
                || mamba.head_dim == 0
                || mamba.groups == 0
                || !mamba.heads.is_multiple_of(mamba.groups))
        {
            k.misfit("mamba_num_heads", "invalid Mamba-2 head/group sizes");
        }
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, moe_ffn.max(1)],
                max_seqs,
                max_context,
            ),
            kv_heads,
            mamba,
            blocks,
            dense_ffn,
            shared_ffn: n_shared.saturating_mul(shared_each),
            experts,
            top_k,
            route_scale: k.read_or(&at, "routed_scaling_factor", 1.0),
            norm_topk: k.read_or(&at, "norm_topk_prob", true),
            eps,
            tied: k.read_or(&at, TIED, false),
            multimodal: false,
        }
    }

    /// Released Nemotron-3.5-Transcribe 30B-A4B LLM backbone sizes.
    pub fn nemotron3_5_transcribe(max_seqs: u64, max_context: u64) -> Self {
        const PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
        let blocks = PATTERN
            .chars()
            .map(|ch| match ch {
                'M' => BlockKind::Mamba,
                '*' => BlockKind::Attention,
                'E' => BlockKind::Moe,
                _ => unreachable!(),
            })
            .collect();
        Self {
            stack: Stack::sized([131_072, 2688, 52, 32, 128, 1856], max_seqs, max_context),
            kv_heads: 2,
            mamba: MambaConfig {
                heads: 64,
                head_dim: 64,
                groups: 8,
                state_size: 128,
                conv_kernel: 4,
            },
            blocks,
            dense_ffn: 1856,
            shared_ffn: 3712,
            experts: 128,
            top_k: 6,
            route_scale: 2.5,
            norm_topk: true,
            eps: 1e-5,
            tied: false,
            multimodal: false,
        }
    }

    /// Tiny 4-layer config covering Mamba-2, attention, MoE, and MLP.
    pub fn small() -> Self {
        Self {
            stack: Stack::sized([64, 32, 4, 4, 8, 32], 4, 16),
            kv_heads: 2,
            mamba: MambaConfig {
                heads: 4,
                head_dim: 8,
                groups: 2,
                state_size: 8,
                conv_kernel: 4,
            },
            blocks: vec![
                BlockKind::Mamba,
                BlockKind::Moe,
                BlockKind::Attention,
                BlockKind::Mlp,
            ],
            dense_ffn: 48,
            shared_ffn: 32,
            experts: 4,
            top_k: 2,
            route_scale: 2.5,
            norm_topk: true,
            eps: 1e-5,
            tied: false,
            multimodal: false,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut own = vec![(KvHeads, self.kv_heads)];
        if self.blocks.contains(&BlockKind::Mamba) {
            let m = &self.mamba;
            let group_size = (m.heads / m.groups) * m.head_dim;
            own.extend([
                (SSM_HEADS, m.heads),
                (SSM_HEAD_DIM, m.head_dim),
                (SSM_GROUPS, m.groups),
                (SSM_GROUP_SIZE, group_size),
                (SSM_STATE, m.state_size),
                (WINDOW, m.conv_kernel),
                (SSM_HIST, m.conv_kernel.saturating_sub(1)),
            ]);
        }
        if self.blocks.contains(&BlockKind::Moe) {
            own.extend([(Experts, self.experts), (TopK, self.top_k)]);
            if self.shared_ffn > 0 {
                own.push((SHARED_FFN, self.shared_ffn));
            }
        }
        if self.blocks.contains(&BlockKind::Mlp) {
            own.push((DENSE_FFN, self.dense_ffn));
        }
        self.stack.dims(&own)
    }
}

/// One Mamba-2 mixer with split projections for head-parallel sharding.
#[derive(Weights)]
pub struct Mamba2 {
    #[shape(Hidden, SSM_HEADS * SSM_HEAD_DIM)]
    pub gate: Linear,
    #[shape(Hidden, SSM_HEADS * SSM_HEAD_DIM)]
    pub x: Linear,
    #[shape(Hidden, SSM_GROUPS * SSM_STATE)]
    pub b: Linear,
    #[shape(Hidden, SSM_GROUPS * SSM_STATE)]
    pub c: Linear,
    #[shape(Hidden, SSM_HEADS)]
    pub dt: Linear,
    #[shape(SSM_HEADS * SSM_HEAD_DIM, WINDOW)]
    pub conv_x: Taps,
    #[shape(SSM_HEADS * SSM_HEAD_DIM)]
    pub conv_x_bias: Vector,
    #[shape(SSM_GROUPS * SSM_STATE, WINDOW)]
    pub conv_b: Taps,
    #[shape(SSM_GROUPS * SSM_STATE)]
    pub conv_b_bias: Vector,
    #[shape(SSM_GROUPS * SSM_STATE, WINDOW)]
    pub conv_c: Taps,
    #[shape(SSM_GROUPS * SSM_STATE)]
    pub conv_c_bias: Vector,
    #[shape(SSM_HEADS)]
    pub dt_bias: Vector,
    #[shape(SSM_HEADS)]
    pub a_log: Vector,
    #[shape(SSM_HEADS)]
    pub d: Vector,
    #[shape(SSM_HEADS * SSM_HEAD_DIM)]
    pub norm: Vector,
    #[shape(SSM_HEADS * SSM_HEAD_DIM, Hidden)]
    pub out: Linear,
}

impl Mamba2 {
    fn apply(
        &self,
        m: &Model,
        eps: f32,
        h: &Tensor,
        step: Option<([&Kept; 3], &Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let lead: Vec<DimExpr> = match step {
            Some(_) => vec![Rows.into()],
            None => vec![Seqs.into(), Context.into()],
        };
        let shape = |rest: &[DimExpr]| -> Vec<DimExpr> {
            lead.iter().cloned().chain(rest.iter().cloned()).collect()
        };
        let (gate, x_raw, b_raw, c_raw, dt_raw) = (
            h.matmul(&self.gate),
            h.matmul(&self.x),
            h.matmul(&self.b),
            h.matmul(&self.c),
            h.matmul(&self.dt),
        );
        let filter = |raw: Tensor, taps: &Taps, bias: &Vector, idx: usize, pair: [DimExpr; 2]| {
            let conv = match step {
                Some((conv_st, _, ids)) => raw.conv_rows(taps, 1, conv_st[idx], ids),
                None => raw.conv(taps),
            };
            conv.add_vector(bias).act(Act::Silu).reshape(shape(&pair))
        };
        let x = filter(
            x_raw,
            &self.conv_x,
            &self.conv_x_bias,
            0,
            [SSM_HEADS.into(), SSM_HEAD_DIM.into()],
        );
        let grp = [SSM_GROUPS.into(), SSM_STATE.into()];
        let b = filter(b_raw, &self.conv_b, &self.conv_b_bias, 1, grp.clone());
        let c = filter(c_raw, &self.conv_c, &self.conv_c_bias, 2, grp);
        let dt = dt_raw.add_vector(&self.dt_bias).act(Act::Softplus);
        let decay = dt.mul(&self.a_log.stored().act(Act::Exp)).scale(-1.0);
        let scan = match step {
            Some((_, ssm_st, ids)) => m.ssm_rows(ssm_st, [&x, &b, &c], [&decay, &dt], ids),
            None => m.ssm([&x, &b, &c], [&decay, &dt]),
        };
        let d_exp = self
            .d
            .stored()
            .reshape(vec![SSM_HEADS.into(), 1u64.into()])
            .expand(1, SSM_HEAD_DIM);
        scan.add(&x.mul(&d_exp))
            .reshape(shape(&[SSM_HEADS * SSM_HEAD_DIM]))
            .mul(&gate.act(Act::Silu))
            .reshape(shape(&[SSM_GROUPS.into(), SSM_GROUP_SIZE.into()]))
            .rms(eps)
            .reshape(shape(&[SSM_HEADS * SSM_HEAD_DIM]))
            .mul_vector(&self.norm)
            .matmul(&self.out)
    }
}

/// One NoPE causal grouped-query attention mixer.
#[derive(Weights)]
pub struct Attention {
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub v: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

impl Attention {
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        step: Option<(&Kept, &Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let lead = match step {
            Some(_) => vec![Rows.into()],
            None => vec![Seqs.into(), Context.into()],
        };
        let heads = Attend::new(
            &self.o,
            lead,
            [Heads.into(), KvHeads.into(), HeadDim.into()],
        );
        let [q, k, v] = heads.heads([&self.q, &self.k, &self.v], h, |t, _| t.clone());
        let scale = (c.stack.head_dim as f32).sqrt().recip();
        let out = match step {
            Some((k_kept, v_kept, by)) => {
                let (k, v) = (k.append(k_kept, by), v.append(v_kept, by));
                m.attend_rows(Mask::Causal, scale, [&q, &k, &v], by, None)
            }
            None => m.attend(Mask::Causal, scale, [&q, &k, &v], None),
        };
        heads.merge(out)
    }
}

fn relu2(x: Tensor) -> Tensor {
    let r = x.act(Act::Relu);
    r.mul(&r)
}

fn declare_relu2(m: &Model, path: &mut Vec<PathSeg>, inner: DimName) -> [Linear; 2] {
    [
        part(m, path, "up", &[Hidden.into(), inner.into()]),
        part(m, path, "down", &[inner.into(), Hidden.into()]),
    ]
}

/// Non-gated 2-projection ReLU^2 MoE with optional shared expert.
pub struct MoeOf<E: ErgoExperts> {
    pub gate: (Linear, Vector),
    pub experts: E,
    pub shared: Option<[Linear; 2]>,
}

impl<E: ErgoExperts> MoeOf<E> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, has_shared: bool) -> Self {
        let router = part(m, path, "router", &[Hidden.into(), Experts.into()]);
        let router_bias = part(m, path, "router_bias", &[Experts.into()]);
        let experts = E::declare(m, path, &[]);
        let shared = has_shared.then(|| {
            path.push(PathSeg::Field("shared".into()));
            let pair = declare_relu2(m, path, SHARED_FFN);
            path.pop();
            pair
        });
        Self {
            gate: (router, router_bias),
            experts,
            shared,
        }
    }

    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let scores = h.matmul(&self.gate.0).act(Act::Sigmoid);
        let ids = scores.add_vector(&self.gate.1).top_k(TopK);
        let mut gates = scores.take(&ids);
        if c.norm_topk {
            gates = gates.unit_sum();
        }
        gates = gates.scale(c.route_scale);
        let out = self.experts.apply(m, h, &ids);
        let routed = out.mix(h.ty().rank() as u32 - 1, &gates);
        match &self.shared {
            Some([up, down]) => routed.add(&relu2(h.matmul(up)).matmul(down)),
            None => routed,
        }
    }
}

/// One Nemotron-H layer's mixer.
pub enum Mixer<E: ErgoExperts> {
    Mamba(Box<Mamba2>),
    Attention(Box<Attention>),
    Moe(Box<MoeOf<E>>),
    Mlp([Linear; 2]),
}

/// One Nemotron-H pre-norm residual block.
pub struct Layer<E: ErgoExperts> {
    pub norm: Norm,
    pub mixer: Mixer<E>,
}

/// Nemotron-H body without embeddings or output head.
pub struct Body<E: ErgoExperts> {
    pub layers: Vec<Layer<E>>,
    pub norm: Norm,
}

fn declare_body<E: ErgoExperts>(m: &Model, c: &Config) -> Body<E> {
    let mut layers = Vec::with_capacity(c.blocks.len());
    for (i, kind) in c.blocks.iter().enumerate() {
        let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
        let norm = part(m, &mut path, "norm", &[Hidden.into()]);
        let mixer = match kind {
            BlockKind::Mamba => Mixer::Mamba(Box::new(part(m, &mut path, "mamba", &[]))),
            BlockKind::Attention => Mixer::Attention(Box::new(part(m, &mut path, "attn", &[]))),
            BlockKind::Moe => {
                path.push(PathSeg::Field("moe".into()));
                let moe = MoeOf::declare(m, &mut path, c.shared_ffn > 0);
                path.pop();
                Mixer::Moe(Box::new(moe))
            }
            BlockKind::Mlp => {
                path.push(PathSeg::Field("mlp".into()));
                let mlp = declare_relu2(m, &mut path, DENSE_FFN);
                path.pop();
                Mixer::Mlp(mlp)
            }
        };
        layers.push(Layer { norm, mixer });
    }
    let norm = part(m, &mut Vec::new(), "norm", &[Hidden.into()]);
    Body { layers, norm }
}

fn declare_trunk<E: ErgoExperts>(
    m: &Model,
    c: &Config,
    host_embed: bool,
) -> (Option<Embed>, Body<E>, Option<Embed>) {
    let embed =
        (!host_embed).then(|| part(m, &mut Vec::new(), "embed", &[Vocab.into(), Hidden.into()]));
    let body = declare_body(m, c);
    let head = (!c.tied || host_embed)
        .then(|| part(m, &mut Vec::new(), "head", &[Vocab.into(), Hidden.into()]));
    (embed, body, head)
}

enum LayerCache {
    Mamba { conv: [Kept; 3], state: Kept },
    Attention { k: Kept, v: Kept },
    None,
}

fn alloc_caches(m: &Model, c: &Config) -> Vec<LayerCache> {
    let inner = SSM_HEADS * SSM_HEAD_DIM;
    let bc = SSM_GROUPS * SSM_STATE;
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let mut out = Vec::with_capacity(c.blocks.len());
    for kind in &c.blocks {
        let entry = match kind {
            BlockKind::Mamba => {
                let conv = [inner.clone(), bc.clone(), bc.clone()].map(|w| {
                    m.kept(TensorType::new(
                        vec![Seqs.into(), SSM_HIST.into(), w],
                        DType::F32,
                    ))
                });
                let state = m.kept(TensorType::new(
                    [Seqs, SSM_HEADS, SSM_STATE, SSM_HEAD_DIM],
                    DType::F32,
                ));
                LayerCache::Mamba { conv, state }
            }
            BlockKind::Attention => LayerCache::Attention {
                k: m.kept(kv_ty.clone()),
                v: m.kept(kv_ty.clone()),
            },
            BlockKind::Moe | BlockKind::Mlp => LayerCache::None,
        };
        out.push(entry);
    }
    out
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    head: &'a Embed,
    positions: &'a Tensor,
    ple: Option<&'a Tensor>,
    visual: Option<(&'a Tensor, &'a Tensor)>,
    slots: Option<&'a Tensor>,
}

impl Pass<'_> {
    fn trunk<E: ErgoExperts>(
        &self,
        body: &Body<E>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        kept: Option<&[LayerCache]>,
        mut tap: impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let mut x = self
            .ple
            .cloned()
            .unwrap_or_else(|| m.embed(tokens, embed.expect("embed")));
        if let Some((vis, mask)) = self.visual {
            x = x.mul(&mask.expand(1, Hidden)).add(vis);
        }
        for (i, l) in body.layers.iter().enumerate() {
            let [out] = m.composite(Composite::Layer, || {
                let h = x.rms_norm(&l.norm, c.eps);
                let branch = match (&l.mixer, self.slots, kept.map(|k| &k[i])) {
                    (
                        Mixer::Mamba(mb),
                        Some(sl),
                        Some(LayerCache::Mamba {
                            conv: [cx, cb, cc],
                            state,
                        }),
                    ) => mb.apply(
                        m,
                        c.eps,
                        &h,
                        Some(([cx, cb, cc], state, [sl, self.positions])),
                    ),
                    (Mixer::Mamba(mb), _, _) => mb.apply(m, c.eps, &h, None),
                    (Mixer::Attention(a), Some(sl), Some(LayerCache::Attention { k, v })) => {
                        let [y] = m.composite(Composite::Attention, || {
                            [a.apply(m, c, &h, Some((k, v, [sl, self.positions])))]
                        });
                        y
                    }
                    (Mixer::Attention(a), _, _) => {
                        let [y] = m.composite(Composite::Attention, || [a.apply(m, c, &h, None)]);
                        y
                    }
                    (Mixer::Moe(moe), _, _) => {
                        let [y] = m.composite(Composite::Moe, || [moe.apply(m, c, &h)]);
                        y
                    }
                    (Mixer::Mlp([up, down]), _, _) => {
                        let [y] =
                            m.composite(Composite::Mlp, || [relu2(h.matmul(up)).matmul(down)]);
                        y
                    }
                };
                [x.add(&branch)]
            });
            x = out;
            tap(i as u64 + 1, &x);
        }
        x
    }

    fn logits_taps<E: ErgoExperts>(
        &self,
        body: &Body<E>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        kept: Option<&[LayerCache]>,
        taps: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        if taps.is_empty() {
            let [l] = self.m.composite(Composite::Model, || {
                let h = self.trunk(body, embed, tokens, kept, |_, _| {});
                [h.rms_norm(&body.norm, self.c.eps).unembed(self.head)]
            });
            return (l, None);
        }
        let [l, t] = self.m.composite(Composite::Model, || {
            let mut sink = TapSink::new(taps);
            let h = self.trunk(body, embed, tokens, kept, |at, r| sink.record(at, r));
            let logits = h.rms_norm(&body.norm, self.c.eps).unembed(self.head);
            [logits, sink.join().expect("tap layers")]
        });
        (l, Some(t))
    }
}

fn program_of<E: ErgoExperts>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let (embed, body, head) = declare_trunk::<E>(&m, c, false);
    let [tokens, positions] = tokens(&m);
    let head_ref = head.as_ref().or(embed.as_ref()).expect("head");
    let p = Pass {
        m: &m,
        c,
        head: head_ref,
        positions: &positions,
        ple: None,
        visual: None,
        slots: None,
    };
    let logits = p.logits_taps(&body, embed.as_ref(), &tokens, None, &[]).0;
    m.finish([(Role::Logits, &logits)])
}

fn stepper_of<E: ErgoExperts>(c: &Config, host_embed: bool) -> Graph {
    assert!(!host_embed || !c.tied, "host embed requires untied head");
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let (embed, body, head) = declare_trunk::<E>(&m, c, host_embed);
    let ple_port = || port(Role::Ple, [Rows, Hidden], DType::F32);
    let ([tokens, positions, slots], ple, vis, allowed) = step_ports_vis(
        &m,
        c.stack.steps == Steps::Masked,
        host_embed.then(ple_port),
        c.multimodal,
        false,
    );
    let kept = alloc_caches(&m, c);
    let head_ref = head.as_ref().or(embed.as_ref()).expect("head");
    let mk = |pos, ple, vis, slots| Pass {
        m: &m,
        c,
        head: head_ref,
        positions: pos,
        ple,
        visual: vis,
        slots: Some(slots),
    };
    step_logits!(
        &m,
        c,
        mk[vis.as_ref().map(|(_, e, k)| (e, k))][None],
        (&body, embed.as_ref(), head_ref, &kept),
        [&tokens, &positions, &slots, ple.as_ref(), allowed.as_ref()],
        c.stack.steps == Steps::Plain || c.multimodal,
        host_embed.then(ple_port),
    )
}

expert_entries!();

tessera_models_core::model_preset!(
    "nemotron_h",
    small: || stepper(&Config::small()),
    step: |n| stepper(&Config::nemotron3_5_transcribe(1, n)),
    forward: |n| program(&Config::nemotron3_5_transcribe(1, n)),
);
