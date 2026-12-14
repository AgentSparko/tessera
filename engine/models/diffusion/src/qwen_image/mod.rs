//! Qwen-Image 2.1's flow transformer: one stream, block-causal attention.

pub mod host;
pub mod vae;

use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{join, port, spread};
use tessera_trace::DimName::*;
use tessera_trace::hf::HEADS;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, EntryKind, Graph, Linear, Mask, Model, Norm, Pairs, Role,
    Tensor, Weights,
};

/// Channels per latent token.
pub const LATENT: u64 = 64;
/// Sinusoid channels the host computes from the timestep.
pub const TIME: u64 = 256;
/// RoPE axes: frame, height, width.
pub const AXES: usize = 3;
/// The base of every RoPE axis.
const THETA: f32 = 10_000.0;

pub struct Config {
    pub hidden: u64,
    pub heads: u64,
    pub ffn: u64,
    /// Width of the text encoder's rows.
    pub text_dim: u64,
    /// The most text rows in a launch. Image rows follow.
    pub text: u64,
    pub layers: u64,
    /// Channels each RoPE axis turns, in order.
    pub axes: [u64; AXES],
    pub eps: f32,
    pub max_seqs: u64,
    /// The most image rows in one launch.
    pub max_rows: u64,
}

impl Config {
    /// The transformer `k` describes, with the launch bounds.
    pub fn read(k: &mut Keys, max_seqs: u64, text: u64, max_rows: u64) -> Self {
        k.fixed("in_channels", json!(LATENT));
        k.fixed("out_channels", json!(LATENT));
        k.fixed("patch_size", json!(1));
        k.fixed("causal_condition", json!(true));
        let heads = k.read(&At::top(), HEADS);
        let head_dim: u64 = k.need(&["attention_head_dim"]);
        let hidden = heads * head_dim;
        let ratio: u64 = k.need(&["mlp_ratio"]);
        let axes: Vec<u64> = k.need(&["axes_dims_rope"]);
        let axes = match <[u64; AXES]>::try_from(axes) {
            Ok(a) if a.iter().sum::<u64>() == head_dim => a,
            _ => {
                let why = format!("the graph takes {AXES} axes that fill attention_head_dim");
                k.misfit("axes_dims_rope", why);
                [0; AXES]
            }
        };
        Self {
            hidden,
            heads,
            ffn: hidden * ratio,
            text_dim: k.need(&["context_in_dim"]),
            text,
            layers: k.need(&["num_layers"]),
            axes,
            eps: k.need(&["eps"]),
            max_seqs,
            max_rows,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(Seqs, self.max_seqs),
            Dim::bounded(Rows, self.max_rows),
            Dim::bounded(Context, self.text),
            Dim::fixed(Layers, self.layers),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.hidden / self.heads),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Embedding, self.text_dim),
        ]
    }
}

#[derive(Weights)]
pub struct Block {
    #[shape(Hidden, Hidden)]
    pub q: Linear,
    #[shape(Hidden, Hidden)]
    pub k: Linear,
    #[shape(Hidden, Hidden)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Hidden, Hidden)]
    pub out: Linear,
    /// The MLP's values, which its gate scales.
    #[shape(Hidden, Ffn)]
    pub up: Linear,
    #[shape(Hidden, Ffn)]
    pub gate: Linear,
    #[shape(Ffn, Hidden)]
    pub down: Linear,
}

#[derive(Weights)]
pub struct QwenImage {
    #[shape(TIME, Hidden)]
    pub time_in: Linear,
    #[shape(Hidden, Hidden)]
    pub time_out: Linear,
    /// Scale and gate per sub-layer, shared by every block.
    #[shape(Hidden, Hidden * 4)]
    pub modulation: Linear,
    #[shape(LATENT, Hidden)]
    pub image_in: Linear,
    /// Stored as the gain minus one.
    #[shape(Embedding)]
    pub text_norm: Norm,
    #[shape(Embedding, Hidden)]
    pub text_in: Linear,
    #[shape(Hidden, Hidden)]
    pub text_out: Linear,
    /// The final norm's scale.
    #[shape(Hidden, Hidden)]
    pub out_mod: Linear,
    #[shape(Hidden, LATENT)]
    pub out: Linear,
    #[shape(Layers)]
    pub layers: Vec<Block>,
}

/// The graph's inputs, one row per canvas.
pub struct Inputs {
    /// Noisy latents, `[Seqs, Rows, LATENT]`.
    pub image: Tensor,
    /// Text features, `[Seqs, Context, Embedding]`.
    pub text: Tensor,
    /// Cosines then sines of `1000 * t`, `[Seqs, TIME]`.
    pub time: Tensor,
    /// The sinusoids of zero. Text rows modulate from them.
    pub zero: Tensor,
    /// Positions per axis, text first, so shift negative ones up.
    pub ids: [Tensor; AXES],
}

fn inputs(m: &Model) -> Inputs {
    let joint = || vec![Seqs.into(), Context + Rows];
    let ports = [
        port(
            Role::Tokens,
            vec![Seqs.into(), Rows.into(), LATENT.into()],
            DType::F32,
        ),
        port(
            Role::Keys,
            vec![Seqs.into(), Context.into(), Embedding.into()],
            DType::F32,
        ),
        port(Role::Keys, vec![Seqs.into(), TIME.into()], DType::F32),
        port(Role::Keys, vec![Seqs.into(), TIME.into()], DType::F32),
        port(Role::Positions, joint(), DType::U32),
        port(Role::Positions, joint(), DType::U32),
        port(Role::Positions, joint(), DType::U32),
    ];
    let [image, text, time, zero, f, h, w] = m.entry(EntryKind::Forward, ports);
    Inputs {
        image,
        text,
        time,
        zero,
        ids: [f, h, w],
    }
}

/// Modulation: text rows from zero time, image rows from `t`.
struct Mods {
    text: Tensor,
    image: Tensor,
    hidden: u64,
}

impl Mods {
    /// Part `i` of every row. Gates pass through `tanh`.
    fn part(&self, i: u64, gate: bool) -> Tensor {
        let h = self.hidden;
        let pick = |all: &Tensor| {
            let part = all.slice(1, i * h, h);
            if gate { part.act(Act::Tanh) } else { part }
        };
        join(
            &spread(&pick(&self.text), Context),
            &spread(&pick(&self.image), Rows),
        )
    }

    /// `(1 + scale) * layer_norm(x)`, the scale at part `at`.
    fn apply(&self, x: &Tensor, at: u64, eps: f32) -> Tensor {
        let n = x.center().rms(eps);
        n.mul(&self.part(at, false)).add(&n)
    }
}

/// Rows as heads, each normed, then rows again.
fn normed(x: &Tensor, norm: &Norm, c: &Config) -> Tensor {
    let rows: DimExpr = Context + Rows;
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let flat = vec![Seqs.into(), rows, Hidden.into()];
    x.reshape(heads).rms_norm(norm, c.eps).reshape(flat)
}

/// Text rows read earlier text. Image rows read every row.
fn attend(m: &Model, c: &Config, [q, k, v]: [&Tensor; 3], ids: &[Tensor; AXES]) -> Tensor {
    let rows: DimExpr = Context + Rows;
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let turn = |x: &Tensor| {
        let x = x.reshape(heads.clone());
        let axis = |a: usize| {
            let at: u64 = c.axes[..a].iter().sum();
            x.slice(3, at, c.axes[a])
                .rope(&ids[a], THETA, Pairs::Adjacent)
        };
        (1..AXES).fold(axis(0), |all, a| all.concat(&axis(a)))
    };
    let (q, k, v) = (turn(q), turn(k), v.reshape(heads.clone()));
    let scale = 1.0 / ((c.hidden / c.heads) as f32).sqrt();
    let text = |t: &Tensor| t.slice(1, 0u64, Context);
    let before = m.attend(Mask::Causal, scale, [&text(&q), &text(&k), &text(&v)], None);
    let image = q.slice(1, Context, Rows);
    let after = m.attend(Mask::Bidirectional, scale, [&image, &k, &v], None);
    let flat = |t: Tensor, n: DimExpr| t.reshape(vec![Seqs.into(), n, Hidden.into()]);
    join(&flat(before, Context.into()), &flat(after, Rows.into()))
}

/// One block on the joint rows.
fn block(m: &Model, c: &Config, b: &Block, x: Tensor, mods: &Mods, ids: &[Tensor; AXES]) -> Tensor {
    let h = mods.apply(&x, 0, c.eps);
    let q = normed(&h.matmul(&b.q), &b.q_norm, c);
    let k = normed(&h.matmul(&b.k), &b.k_norm, c);
    let a = attend(m, c, [&q, &k, &h.matmul(&b.v)], ids).matmul(&b.out);
    let x = x.add(&a.mul(&mods.part(1, true)));
    let h = mods.apply(&x, 2, c.eps);
    let ff = h.matmul(&b.gate).act(Act::Silu).mul(&h.matmul(&b.up));
    x.add(&ff.matmul(&b.down).mul(&mods.part(3, true)))
}

/// The predicted velocity for each image row, `[Seqs, Rows, LATENT]`.
pub fn forward(m: &Model, c: &Config, w: &QwenImage, x: &Inputs) -> Tensor {
    let embed = |t: &Tensor| t.matmul(&w.time_in).act(Act::Silu).matmul(&w.time_out);
    let (real, zero) = (embed(&x.time), embed(&x.zero));
    let silu = |t: &Tensor| t.act(Act::Silu);
    let mods = Mods {
        text: silu(&zero).matmul(&w.modulation),
        image: silu(&real).matmul(&w.modulation),
        hidden: c.hidden,
    };
    let gain = Norm::of(w.text_norm.stored().shift(1.0));
    let text = x.text.rms_norm(&gain, c.eps).matmul(&w.text_in);
    let text = text.act(Act::GeluTanh).matmul(&w.text_out);
    let mut xs = join(&text, &x.image.matmul(&w.image_in));
    for b in &w.layers {
        [xs] = m.composite(Composite::Layer, || [block(m, c, b, xs, &mods, &x.ids)]);
    }
    let n = xs.slice(1, Context, Rows).center().rms(c.eps);
    let scale = spread(&silu(&real).matmul(&w.out_mod), Rows);
    n.mul(&scale).add(&n).matmul(&w.out)
}

/// One forward entry: latents, text, time and positions in.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: QwenImage = tessera_trace::declare(&m);
    let x = inputs(&m);
    let velocity = forward(&m, c, &w, &x);
    m.finish([(Role::Logits, &velocity)])
}
