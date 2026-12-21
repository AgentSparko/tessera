//! Muse Glimmer text decoder. Only sliding layers rotate their heads.

use crate::qwen35::norm;
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{Attend, Side, Stack, Steps, Swiglu, TapSink, port, sizes};
use tessera_trace::DimName::{Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, Embed, Graph, Kept, Linear, Mask, Model, Norm, Pairs,
    Role, Tensor, TensorType, Vector, Weights, declare, pick, step_ports_with, tokens,
};

pub struct Config {
    pub stack: Stack,
    kv_heads: u64,
    window: u64,
    /// None for full attention without positional encoding.
    theta: Vec<Option<f32>>,
    eps: f32,
    post_eps: f32,
    query_scale: f32,
    output_scale: f32,
    cap: f32,
}

impl Config {
    pub fn read(k: &mut Keys, slots: u64, context: u64) -> Self {
        let text = At::text();
        let rope = text.under(ROPE_PARAMETERS);
        k.fix(&text, MODEL_TYPE.name, json!("muse_glimmer_text"));
        k.fix(&text, HIDDEN_ACTIVATION.name, json!("silu"));
        k.fix(&text, ATTENTION_BIAS.name, json!(false));
        k.fix(&text, TIED.name, json!(false));
        k.fix(&rope, ROPE_TYPE.name, json!("default"));
        let stack = Stack::sized(sizes(k, &text), slots, context);
        let kv_heads = k.read(&text, KV_HEADS);
        let window = k.read(&text, SLIDING_WINDOW);
        if kv_heads == 0 || stack.heads == 0 || !stack.heads.is_multiple_of(kv_heads) {
            k.misfit(
                &text.path(KV_HEADS.name),
                "need whole groups of query heads",
            );
        }
        if stack.head_dim == 0 || !stack.head_dim.is_multiple_of(2) {
            k.misfit(&text.path(HEAD_DIM.name), "rotary heads need even width");
        }
        if window == 0 {
            k.misfit(&text.path(SLIDING_WINDOW.name), "need a positive window");
        }
        let base = k.read(&rope, ROPE_THETA);
        let theta = schedule(k, &text, stack.layers, base);
        Self {
            stack,
            kv_heads,
            window,
            theta,
            eps: k.read(&text, EPS),
            post_eps: k.read(&text, "post_norm_eps"),
            query_scale: k.read(&text, "qk_scale_factor"),
            output_scale: k.read(&text, "output_multiplier"),
            cap: k.read(&text, "final_logit_softcapping"),
        }
    }
}

fn schedule(k: &mut Keys, text: &At, layers: u64, base: f32) -> Vec<Option<f32>> {
    let kinds = k.read(text, LAYER_TYPES);
    let values: Vec<f32> = k.read(text, "layer_rope_theta");
    if kinds.len() as u64 != layers || values.len() != kinds.len() {
        k.misfit(
            &text.path(LAYER_TYPES.name),
            "need a type and theta per layer",
        );
    }
    let mut out = Vec::new();
    for (i, (kind, theta)) in kinds.iter().zip(values).enumerate() {
        let full = (i + 1).is_multiple_of(4);
        let want = if full {
            FULL_ATTENTION
        } else {
            SLIDING_ATTENTION
        };
        if kind != want.name {
            k.misfit(
                &text.path(LAYER_TYPES.name),
                format!("layer {i} needs {}", want.name),
            );
        }
        if base <= 0.0 || theta != if full { 0.0 } else { base } {
            k.misfit(
                &text.path("layer_rope_theta"),
                format!("invalid theta at layer {i}"),
            );
        }
        out.push((!full).then_some(theta));
    }
    out
}

#[derive(Weights)]
struct Layer {
    #[shape(Hidden)]
    pre_attn: Vector,
    #[shape(Hidden, Heads * HeadDim)]
    q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    v: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    attn_gate: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    o: Linear,
    #[shape(Hidden)]
    post_attn: Vector,
    #[shape(Hidden)]
    pre_ff: Vector,
    mlp: Swiglu,
    #[shape(Hidden)]
    post_ff: Vector,
}

#[derive(Weights)]
struct Decoder {
    #[shape(Vocab, Hidden)]
    embed: Embed,
    #[shape(Layers)]
    layers: Vec<Layer>,
    #[shape(Hidden)]
    norm: Norm,
    #[shape(Vocab, Hidden)]
    head: Embed,
}

#[derive(Weights)]
struct HostDecoder {
    #[shape(Layers)]
    layers: Vec<Layer>,
    #[shape(Hidden)]
    norm: Norm,
    #[shape(Vocab, Hidden)]
    head: Embed,
}

tessera_models_core::pass!('a, Config, &'a [[Kept; 2]]);

impl Pass<'_> {
    fn attention(&self, i: usize, l: &Layer, h: &Tensor) -> Tensor {
        let c = self.c;
        let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
        let heads = Attend::new(&l.o, self.lead([]), shape);
        let (heads, mask) = match c.theta[i] {
            Some(base) => (
                heads.rotary(self.positions, base, Pairs::Halves),
                Mask::Back(c.window - 1),
            ),
            None => (heads, Mask::Causal),
        };
        let gate = h.matmul(&l.attn_gate);
        let [q, k, v] = heads.heads([&l.q, &l.k, &l.v], h, |x, side| match side {
            Side::Query => x.rms(c.eps).scale(c.query_scale),
            Side::Key => x.rms(c.eps),
            Side::Value => x,
        });
        let scale = (c.stack.head_dim as f32).sqrt().recip();
        let out = match self.step {
            Some((slots, caches)) => {
                let by = [slots, self.positions];
                let [keys, values] = &caches[i];
                let (k, v) = (k.append(keys, by), v.append(values, by));
                self.m.attend_rows(mask, scale, [&q, &k, &v], by, None)
            }
            None => self.m.attend(mask, scale, [&q, &k, &v], None),
        };
        let gate = gate.act(Act::Sigmoid);
        heads.merge_in(out).mul(&gate).matmul(&l.o)
    }

    fn logits_from(
        &self,
        layers: &[Layer],
        norm_w: &Norm,
        head: &Embed,
        embedded: Tensor,
        sink: &mut TapSink,
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let mut x = embedded.rms(c.eps);
        for (i, l) in layers.iter().enumerate() {
            let [next] = m.composite(Composite::Layer, || {
                let h = norm(&x, &l.pre_attn, c.eps);
                let [a] = m.composite(Composite::Attention, || [self.attention(i, l, &h)]);
                let r = x.add(&norm(&a, &l.post_attn, c.post_eps));
                let h = norm(&r, &l.pre_ff, c.eps);
                let [f] = m.composite(Composite::Mlp, || {
                    let gate = h.matmul(&l.mlp.gate);
                    let up = h.matmul(&l.mlp.up);
                    [gate.act(Act::Silu).mul(&up).matmul(&l.mlp.down)]
                });
                [r.add(&norm(&f, &l.post_ff, c.post_eps))]
            });
            x = next;
            sink.record(i as u64 + 1, &x);
        }
        x.rms_norm(norm_w, c.eps)
            .unembed(head)
            .scale(c.output_scale)
            .scale(c.cap.recip())
            .act(Act::Tanh)
            .scale(c.cap)
    }
}

pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.stack.dims(&[(KvHeads, c.kv_heads)]));
    let w: Decoder = declare(&m);
    let [ids, pos] = tokens(&m);
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        step: None,
    };
    let [logits] = m.composite(Composite::Model, || {
        let embedded = m.embed(&ids, &w.embed);
        [pass.logits_from(
            &w.layers,
            &w.norm,
            &w.head,
            embedded,
            &mut TapSink::new(&[]),
        )]
    });
    m.finish([(Role::Logits, &logits)])
}

pub fn stepper(c: &Config) -> Graph {
    stepper_of(c, false)
}

/// Step entry reading token embeddings from host `Role::Ple`.
pub fn stepper_host_embed(c: &Config) -> Graph {
    stepper_of(c, true)
}

fn stepper_of(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.stack.dims(&[(KvHeads, c.kv_heads)]);
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let (embed, layers, norm_w, head) = if host_embed {
        let w: HostDecoder = declare(&m);
        (None, w.layers, w.norm, w.head)
    } else {
        let w: Decoder = declare(&m);
        (Some(w.embed), w.layers, w.norm, w.head)
    };
    let ple = host_embed.then(|| port(Role::Ple, [Rows, Hidden], DType::F32));
    let ([ids, pos, slots], ple_in, allowed) =
        step_ports_with(&m, c.stack.steps == Steps::Masked, ple);
    let ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let caches: Vec<_> = layers
        .iter()
        .map(|_| [m.kept(ty.clone()), m.kept(ty.clone())])
        .collect();
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        step: Some((&slots, &caches)),
    };
    let mut sink = TapSink::new(&c.stack.taps);
    let run = |sink: &mut TapSink| {
        let embedded = ple_in.unwrap_or_else(|| m.embed(&ids, embed.as_ref().expect("embed")));
        pass.logits_from(&layers, &norm_w, &head, embedded, sink)
    };
    if c.stack.taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || [run(&mut sink)]);
        pick(&m, &logits, allowed.as_ref(), None)
    } else {
        let [logits, taps] = m.composite(Composite::Model, || {
            let logits = run(&mut sink);
            [logits, sink.join().expect("requested taps")]
        });
        pick(&m, &logits, allowed.as_ref(), Some(&taps))
    }
}
