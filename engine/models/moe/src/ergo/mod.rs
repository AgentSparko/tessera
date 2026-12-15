//! Amazon Ergo: hybrid sliding-RoPE/global-NoPE GQA, ReLU^2 MoE, residual gates.

#[cfg(test)]
mod ergo_test;

use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    Attend, ROTATION, Stack, Steps, TapSink, cat, sparse_pick, with_head,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, Graph, Kept, Linear, Linears, Mask, Model,
    Norm, Pairs, Port, Role, Tensor, TensorType, Vector, Weights, pick, sparse_ports_with,
    step_ports_with, tokens,
};

const DENSE_FFN: DimName = DimName::named("DenseFfn");
const SHARED_FFN: DimName = DimName::named("SharedFfn");
const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
const MOE_LAYERS: DimName = DimName::named("MoeLayers");

/// Amazon Ergo model configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Its `ffn` is the routed expert intermediate width.
    pub stack: Stack,
    pub kv_heads: u64,
    /// Leading layers using a dense ReLU^2 MLP.
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    /// Keys a sliding layer attends to, itself included.
    pub window: u64,
    /// True for global NoPE layers, false for sliding RoPE.
    pub full_layers: Vec<bool>,
    /// Optional logit scale multiplier on global layers.
    pub global_scale: Option<f32>,
    pub rope_theta: f32,
    pub eps: f32,
    pub tied: bool,
}

fn read_full_layers(k: &mut Keys, layers: u64) -> Vec<bool> {
    let top = At::top();
    let types: Vec<String> = k.read_or(&top, LAYER_TYPES, Vec::new());
    if !types.is_empty() {
        if types.len() != layers as usize {
            k.misfit(LAYER_TYPES.name, "length must match num_hidden_layers");
            return vec![false; layers as usize];
        }
        return types
            .iter()
            .map(|t| match t.as_str() {
                "full_attention" => true,
                "sliding_attention" => false,
                _ => {
                    k.misfit(
                        LAYER_TYPES.name,
                        "expected full_attention or sliding_attention",
                    );
                    false
                }
            })
            .collect();
    }
    let every: u64 = k.read_or(&top, "global_attention_every_n_layers", 4);
    if every == 0 {
        k.misfit("global_attention_every_n_layers", "must be positive");
        return vec![false; layers as usize];
    }
    (0..layers).map(|l| (l + 1).is_multiple_of(every)).collect()
}

fn read_dense_layers(k: &mut Keys, layers: u64) -> u64 {
    let top = At::top();
    let types: Vec<String> = k.read_or(&top, "mlp_layer_types", Vec::new());
    if types.is_empty() {
        let n: u64 = k.read_or(&top, "num_dense_blocks", 1);
        if n > layers {
            k.misfit("num_dense_blocks", "exceeds num_hidden_layers");
        }
        return n.min(layers);
    }
    if types.len() != layers as usize {
        k.misfit("mlp_layer_types", "length must match num_hidden_layers");
        return 0;
    }
    let (mut dense, mut sparse) = (0u64, false);
    for t in &types {
        match t.as_str() {
            "dense" if !sparse => dense += 1,
            "sparse" => sparse = true,
            "dense" => k.misfit("mlp_layer_types", "dense layers must come first"),
            _ => k.misfit("mlp_layer_types", "expected dense or sparse"),
        }
    }
    dense
}

impl Config {
    /// Reads Ergo configuration from Hugging Face `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        k.fix(&top, MODEL_TYPE.name, json!("ergo"));
        k.fix(&top, "moe_routing_method", json!("sigmoid_topk"));
        k.fix(&top, "moe_load_balance_strategy", json!("deepseek"));
        k.fix(&top, "moe_latent_size", json!(0));
        k.fix(&top, "moe_expert_output_rms_norm", json!(true));
        let [vocab, hidden, layers, heads] =
            [VOCAB, HIDDEN, LAYERS, HEADS].map(|key| k.read(&top, key));
        let kv_heads = k.read(&top, KV_HEADS);
        let head_dim = k.read_or(&top, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn: u64 = k.or(&["moe_intermediate_size", "intermediate_size"], 4096);
        let top_k: u64 = k.read_or(&top, TOP_K, 8);
        let window: u64 = k.or(&["local_attention_window", "sliding_window"], 512);
        if window == 0 {
            k.misfit("local_attention_window", "must be positive");
        }
        let rope = top.under(ROPE_PARAMETERS);
        let rope_where = top
            .clone()
            .or(rope.clone())
            .or(rope.under(SLIDING_ATTENTION));
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            kv_heads,
            dense_layers: read_dense_layers(k, layers),
            dense_ffn: k.read_or(&top, "first_dense_intermediate_size", 32_768),
            shared_ffn: k.read_or(&top, "shared_intermediate_size", 8192),
            experts: k.or(&["num_experts", "num_local_experts"], 256),
            top_k,
            route_scale: k.read_or(&top, "moe_routed_scaling_factor", (top_k as f32).sqrt()),
            window: window.max(1),
            full_layers: read_full_layers(k, layers),
            global_scale: k.read_or(&top, "global_attention_scale", None),
            rope_theta: k.read_or(&rope_where, ROPE_THETA, 1_000_000.0),
            eps: k.read_or(&top, EPS, 1e-12),
            tied: k.read_or(&top, TIED, false),
        }
    }

    fn sized(
        s: [u64; 6],
        [ms, mc]: [u64; 2],
        [kv_heads, dense_ffn, shared_ffn, experts, top_k, window]: [u64; 6],
        [rope_theta, eps]: [f32; 2],
    ) -> Self {
        Self {
            stack: Stack::sized(s, ms, mc),
            kv_heads,
            dense_layers: 1,
            dense_ffn,
            shared_ffn,
            experts,
            top_k,
            route_scale: (top_k as f32).sqrt(),
            window,
            full_layers: (0..s[2]).map(|l| (l + 1).is_multiple_of(4)).collect(),
            global_scale: None,
            rope_theta,
            eps,
            tied: false,
        }
    }

    /// Released Amazon Ergo 1.1T (55B active) sizes.
    pub fn ergo(max_seqs: u64, max_context: u64) -> Self {
        Self::sized(
            [262_144, 8192, 64, 64, 128, 4096],
            [max_seqs, max_context],
            [8, 32_768, 8192, 256, 8, 512],
            [1_000_000.0, 1e-12],
        )
    }

    /// Four-layer small config covering sliding, global, dense, and MoE.
    pub fn ergo_small() -> Self {
        Self::sized(
            [64, 64, 4, 4, 16, 64],
            [4, 16],
            [2, 128, 64, 8, 2, 4],
            [1e4, 1e-6],
        )
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.stack.dims(&[
            (KvHeads, self.kv_heads),
            (DENSE_FFN, self.dense_ffn),
            (SHARED_FFN, self.shared_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, self.stack.layers - self.dense_layers),
        ])
    }
}

/// One layer's attention, post-norm, and residual gate weights.
#[derive(Weights)]
pub struct Attention {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
    #[shape(Hidden)]
    pub post_norm: Norm,
    #[shape(Hidden)]
    pub resid: Vector,
}

/// One layer's pre/post FFN norms and residual gate.
#[derive(Weights)]
pub struct FfnNorms {
    #[shape(Hidden)]
    pub pre: Norm,
    #[shape(Hidden)]
    pub post: Norm,
    #[shape(Hidden)]
    pub resid: Vector,
}

/// Non-gated ReLU^2 MLP for leading dense layers.
#[derive(Weights)]
pub struct DenseMlp {
    #[shape(Hidden, DENSE_FFN)]
    pub up: Linear,
    #[shape(DENSE_FFN, Hidden)]
    pub down: Linear,
}

/// Routed 2-projection ReLU^2 expert set.
pub trait ErgoExperts: Weights {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor;
}

/// Unrotated 2-projection Ergo routed experts.
#[derive(Weights)]
pub struct PlainExperts {
    #[shape(Experts, Hidden, Ffn)]
    pub up: Linears,
    #[shape(Experts, Ffn, Hidden)]
    pub down: Linears,
}

impl ErgoExperts for PlainExperts {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor {
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        on(&self.down, &relu2(on(&self.up, h)))
    }
}

/// Coded 2-projection Ergo experts between 128-channel rotations.
#[derive(Weights)]
pub struct CodedExperts {
    #[shape(Hidden)]
    pub signs_in: Vector,
    #[shape(Hidden)]
    pub signs_out: Vector,
    #[shape(Experts, Hidden, Ffn)]
    pub up: Linears,
    #[shape(Experts, Hidden)]
    pub up_su: Embed,
    #[shape(Experts, Ffn)]
    pub up_sv: Embed,
    #[shape(Experts, Ffn, Hidden)]
    pub down: Linears,
    #[shape(Experts, Ffn)]
    pub down_su: Embed,
    #[shape(Experts, Hidden)]
    pub down_sv: Embed,
}

impl ErgoExperts for CodedExperts {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = &h.ty().shape.0[..picks as usize];
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [DimExpr::Const(1), Hidden.into()]))
            .expand(picks, TopK);
        let turn = |x: &Tensor, codes: &Linears, su: &Embed, sv: &Embed| {
            x.mul(&m.embed(ids, su))
                .hadamard(ROTATION)
                .matmul_rows(&m.pick(codes, ids))
                .hadamard(ROTATION)
                .mul(&m.embed(ids, sv))
        };
        let inner = relu2(turn(&slots, &self.up, &self.up_su, &self.up_sv));
        turn(&inner, &self.down, &self.down_su, &self.down_sv).mul_vector(&self.signs_out)
    }
}

/// Non-gated ReLU^2 MoE with per-expert RMSNorm and shared expert.
#[derive(Weights)]
pub struct MoeOf<E: ErgoExperts> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[flatten]
    pub experts: E,
    #[shape(Experts, Hidden)]
    pub expert_norm: Embed,
    #[shape(Hidden, SHARED_FFN)]
    pub shared_up: Linear,
    #[shape(SHARED_FFN, Hidden)]
    pub shared_down: Linear,
    #[shape(Hidden)]
    pub shared_norm: Norm,
}

/// Ergo trunk without `embed`, used when `Role::Ple` supplies token rows.
#[derive(Weights)]
pub struct ErgoBody<E: ErgoExperts> {
    #[shape(Layers)]
    pub attn: Vec<Attention>,
    #[shape(Layers)]
    pub ffn_norm: Vec<FfnNorms>,
    #[shape(DENSE_LAYERS)]
    pub dense: Vec<DenseMlp>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<MoeOf<E>>,
    #[shape(Hidden)]
    pub norm: Norm,
}

/// Ergo trunk weights. Untied output head sits beside them.
#[derive(Weights)]
pub struct ErgoOf<E: ErgoExperts> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[flatten]
    pub body: ErgoBody<E>,
}

type Cache = [Kept; 2];

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    head: &'a Embed,
    positions: &'a Tensor,
    ple: Option<&'a Tensor>,
    slots: Option<&'a Tensor>,
}

/// Learned per-channel residual gate from `ErgoResidualGate`.
fn residual_gate(branch: &Tensor, resid: &Tensor, gate: &Vector) -> Tensor {
    let w = gate.stored();
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

fn relu2(x: Tensor) -> Tensor {
    let r = x.act(Act::Relu);
    r.mul(&r)
}

/// Normed expert rows, scaled by expert, then mixed by gate.
pub const RMS_GATHER_MIX: &str = "rms_gather_mix";

impl<E: ErgoExperts> MoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let scores = h.matmul(&self.router).act(Act::Sigmoid);
        let ids = scores.add_vector(&self.router_bias).top_k(TopK);
        let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
        let picked = self.experts.apply(m, h, &ids);
        let ports = [
            ("x", &picked),
            ("table", self.expert_norm.stored()),
            ("ids", &ids),
            ("gates", &gates),
        ];
        let [routed] = m.named(RMS_GATHER_MIX, &ports, ["mix"], || {
            let normed = picked.rms(c.eps);
            let out = normed.mul(&m.embed(&ids, &self.expert_norm));
            let mixed = out.mix(h.ty().rank() as u32 - 1, &gates);
            ([mixed], vec![("eps", normed)])
        });
        let shared = relu2(h.matmul(&self.shared_up))
            .matmul(&self.shared_down)
            .rms_norm(&self.shared_norm, c.eps);
        routed.add(&shared)
    }
}

impl Pass<'_> {
    fn logits_taps<E: ErgoExperts>(
        &self,
        w: &ErgoBody<E>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        kept: Option<&[Cache]>,
        layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        let logits = |tap: &mut dyn FnMut(u64, &Tensor)| {
            self.trunk(w, embed, tokens, kept, tap)
                .rms_norm(&w.norm, self.c.eps)
                .unembed(self.head)
        };
        if layers.is_empty() {
            let [l] = self
                .m
                .composite(Composite::Model, || [logits(&mut |_, _| {})]);
            return (l, None);
        }
        let [l, t] = self.m.composite(Composite::Model, || {
            let mut sink = TapSink::new(layers);
            let l = logits(&mut |at, r| sink.record(at, r));
            [l, sink.join().expect("tap layers")]
        });
        (l, Some(t))
    }

    fn trunk<E: ErgoExperts>(
        &self,
        w: &ErgoBody<E>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        kept: Option<&[Cache]>,
        mut tap: impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let mut x = self
            .ple
            .cloned()
            .unwrap_or_else(|| m.embed(tokens, embed.expect("embed")));
        for l in 0..w.attn.len() {
            let [out] = m.composite(Composite::Layer, || {
                let (a, f) = (&w.attn[l], &w.ffn_norm[l]);
                let h = x.rms_norm(&a.norm, c.eps);
                let [attn] = m.composite(Composite::Attention, || [self.attend(l, a, &h, kept)]);
                let x = residual_gate(&attn.rms_norm(&a.post_norm, c.eps), &x, &a.resid);
                let h = x.rms_norm(&f.pre, c.eps);
                let [mlp] = match l.checked_sub(w.dense.len()) {
                    None => m.composite(Composite::Mlp, || {
                        [relu2(h.matmul(&w.dense[l].up)).matmul(&w.dense[l].down)]
                    }),
                    Some(i) => m.composite(Composite::Moe, || [w.moe[i].apply(m, c, &h)]),
                };
                [residual_gate(&mlp.rms_norm(&f.post, c.eps), &x, &f.resid)]
            });
            x = out;
            tap(l as u64 + 1, &x);
        }
        x
    }

    fn attend(&self, l: usize, a: &Attention, h: &Tensor, kept: Option<&[Cache]>) -> Tensor {
        let (c, full) = (self.c, self.c.full_layers[l]);
        let lead = if self.slots.is_some() {
            vec![Rows.into()]
        } else {
            vec![Seqs.into(), Context.into()]
        };
        let base = Attend::new(&a.o, lead, [Heads.into(), KvHeads.into(), HeadDim.into()]);
        let heads = if full {
            base
        } else {
            base.rotary(self.positions, c.rope_theta, Pairs::Adjacent)
        };
        let [q, k, v] = heads.heads([&a.q, &a.k, &a.v], h, |t, side| {
            side.of([&a.q_norm, &a.k_norm])
                .map_or(t.clone(), |n| t.rms_norm(n, c.eps))
        });
        let root = (c.stack.head_dim as f32).sqrt().recip();
        let (mask, scale) = if full {
            (Mask::Causal, root * c.global_scale.unwrap_or(1.0))
        } else {
            (Mask::Back(c.window - 1), root)
        };
        let out = match (kept.map(|k| &k[l]), self.slots) {
            (Some([keys, values]), Some(slots)) => {
                let by = [slots, self.positions];
                self.m.attend_rows(
                    mask,
                    scale,
                    [&q, &k.append(keys, by), &v.append(values, by)],
                    by,
                    None,
                )
            }
            _ => self.m.attend(mask, scale, [&q, &k, &v], None),
        };
        heads.merge(out)
    }
}

/// Forward pass: tokens and positions in, logits out.
pub fn forward<E: ErgoExperts>(
    m: &Model,
    c: &Config,
    (w, head): (&ErgoOf<E>, Option<&Embed>),
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let p = Pass {
        m,
        c,
        head: head.unwrap_or(&w.embed),
        positions,
        ple: None,
        slots: None,
    };
    p.logits_taps(&w.body, Some(&w.embed), tokens, None, &[]).0
}

/// Plain and EXLR8 entries over `program_of` and `stepper_of`.
macro_rules! expert_entries {
    () => {
        /// Whole-sequence forward graph with plain BF16 experts.
        pub fn program(c: &Config) -> Graph {
            program_of::<PlainExperts>(c)
        }

        /// Whole-sequence forward graph with EXLR8 Hadamard-rotated experts.
        pub fn program_rotated(c: &Config) -> Graph {
            program_of::<CodedExperts>(c)
        }

        /// Ragged autoregressive step graph with plain BF16 experts.
        pub fn stepper(c: &Config) -> Graph {
            stepper_of::<PlainExperts>(c, false)
        }

        /// Ragged step graph reading token embeddings from host `Role::Ple`.
        pub fn stepper_host_embed(c: &Config) -> Graph {
            stepper_of::<PlainExperts>(c, true)
        }

        /// Ragged autoregressive step graph with EXLR8 Hadamard-rotated experts.
        pub fn stepper_rotated(c: &Config) -> Graph {
            stepper_of::<CodedExperts>(c, false)
        }

        /// EXLR8 rotated step graph reading embeddings from host `Role::Ple`.
        pub fn stepper_rotated_host_embed(c: &Config) -> Graph {
            stepper_of::<CodedExperts>(c, true)
        }
    };
}
pub(crate) use expert_entries;

fn program_of<E: ErgoExperts>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let (w, head) = with_head::<ErgoOf<E>>(&m, c.tied);
    let [tokens, positions] = tokens(&m);
    let logits = forward(&m, c, (&w, head.as_ref()), &tokens, &positions);
    m.finish([(Role::Logits, &logits)])
}

/// Step logits, then the sparse entry unless `$plain`.
macro_rules! step_logits {
    (
        $m:expr, $c:expr, $mk:ident [$($full:expr),*] [$($sparse:expr),*],
        ($body:expr, $embed:expr, $head:expr, $kept:expr),
        [$tokens:expr, $positions:expr, $slots:expr, $ple:expr, $allowed:expr],
        $plain:expr, $sparse_ple:expr $(,)?
    ) => {{
        let (logits, taps) = $mk($positions, $ple, $($full,)* $slots).logits_taps(
            $body,
            $embed,
            $tokens,
            Some($kept),
            &$c.stack.taps,
        );
        let full = pick($m, &logits, $allowed, taps.as_ref());
        if $plain {
            return full;
        }
        let ([tokens, pos, slots, ids], sple) = sparse_ports_with($m, $sparse_ple);
        let h = $mk(&pos, sple.as_ref(), $($sparse,)* &slots)
            .trunk($body, $embed, &tokens, Some($kept), |_, _| {})
            .rms_norm(&$body.norm, $c.eps);
        sparse_pick($m, &h, &ids, $head, 1.0)
    }};
}
pub(crate) use step_logits;

fn stepper_of<E: ErgoExperts>(c: &Config, host_embed: bool) -> Graph {
    assert!(!host_embed || !c.tied, "host embed requires untied head");
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let (embed, body, head) = match host_embed {
        true => {
            let (b, h) = with_head::<ErgoBody<E>>(&m, false);
            (None, b, h)
        }
        false => {
            let (w, h) = with_head::<ErgoOf<E>>(&m, c.tied);
            (Some(w.embed), w.body, h)
        }
    };
    let ple_port = || Port {
        role: Role::Ple,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let ([tokens, positions, slots], ple, allowed) = step_ports_with(
        &m,
        c.stack.steps == Steps::Masked,
        host_embed.then(ple_port),
    );
    let ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<Cache> = (0..c.stack.layers)
        .map(|_| [m.kept(ty.clone()), m.kept(ty.clone())])
        .collect();
    let head_ref = head.as_ref().or(embed.as_ref()).expect("head");
    let mk = |pos, ple, slots| Pass {
        m: &m,
        c,
        head: head_ref,
        positions: pos,
        ple,
        slots: Some(slots),
    };
    step_logits!(
        &m, c, mk[][],
        (&body, embed.as_ref(), head_ref, &kept),
        [&tokens, &positions, &slots, ple.as_ref(), allowed.as_ref()],
        c.stack.steps == Steps::Plain,
        host_embed.then(ple_port),
    )
}

expert_entries!();

tessera_models_core::model_preset!(
    "ergo",
    small: || stepper(&Config::ergo_small()),
    step: |n| stepper(&Config::ergo(1, n)),
    forward: |n| program(&Config::ergo(1, n)),
);
