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
    Tensor, Vector, Weights,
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
    parts: [Tensor; 4],
}

impl Mods {
    fn new(text: Tensor, image: Tensor, hidden: u64) -> Self {
        let one = |i: u64, gate: bool| {
            let pick = |all: &Tensor| {
                let part = all.slice(1, i * hidden, hidden);
                if gate { part.act(Act::Tanh) } else { part }
            };
            join(&spread(&pick(&text), Context), &spread(&pick(&image), Rows))
        };
        Self {
            parts: [one(0, false), one(1, true), one(2, false), one(3, true)],
        }
    }

    /// `(1 + scale) * layer_norm(x)`, the scale at part `at`.
    fn apply(&self, x: &Tensor, at: usize, eps: f32) -> Tensor {
        let n = x.center().rms(eps);
        n.mul(&self.parts[at]).add(&n)
    }
}

/// 1D modulation vectors for single-sequence blocks.
struct OneMod {
    scale0: Norm,
    gate0: Vector,
    scale1: Norm,
    gate1: Vector,
}

impl OneMod {
    fn new(all: &Tensor, hidden: u64) -> Self {
        let part = |i: u64| {
            all.slice(1, i * hidden, hidden)
                .reshape(vec![Hidden.into()])
        };
        Self {
            scale0: Norm::of(part(0).shift(1.0)),
            gate0: Vector::of(part(1).act(Act::Tanh)),
            scale1: Norm::of(part(2).shift(1.0)),
            gate1: Vector::of(part(3).act(Act::Tanh)),
        }
    }
}

/// Rows as heads, each normed, then rows again.
fn normed_rows(x: &Tensor, norm: &Norm, c: &Config, rows: DimExpr) -> Tensor {
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let flat = vec![Seqs.into(), rows, Hidden.into()];
    x.reshape(heads).rms_norm(norm, c.eps).reshape(flat)
}

/// Applies three-axis adjacent RoPE, returning `[Seqs, rows, Heads, HeadDim]`.
fn turn_axes(x: &Tensor, c: &Config, ids: &[Tensor; AXES], rows: DimExpr) -> Tensor {
    let heads = vec![Seqs.into(), rows, Heads.into(), HeadDim.into()];
    let x = x.reshape(heads);
    let axis = |a: usize| {
        let at: u64 = c.axes[..a].iter().sum();
        x.slice(3, at, c.axes[a])
            .rope(&ids[a], THETA, Pairs::Adjacent)
    };
    (1..AXES).fold(axis(0), |all, a| all.concat(&axis(a)))
}

/// Per-head RMSNorm followed by three-axis adjacent RoPE.
fn norm_turn(x: &Tensor, norm: &Norm, c: &Config, ids: &[Tensor; AXES], rows: DimExpr) -> Tensor {
    let heads = vec![Seqs.into(), rows, Heads.into(), HeadDim.into()];
    let x = x.reshape(heads).rms_norm(norm, c.eps);
    let axis = |a: usize| {
        let at: u64 = c.axes[..a].iter().sum();
        x.slice(3, at, c.axes[a])
            .rope(&ids[a], THETA, Pairs::Adjacent)
    };
    (1..AXES).fold(axis(0), |all, a| all.concat(&axis(a)))
}

/// Text rows read earlier text. Image rows read every row.
fn attend(m: &Model, c: &Config, [q, k, v]: [&Tensor; 3], ids: &[Tensor; AXES]) -> Tensor {
    let rows: DimExpr = Context + Rows;
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let (q, k, v) = (
        turn_axes(q, c, ids, rows.clone()),
        turn_axes(k, c, ids, rows),
        v.reshape(heads),
    );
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
    let rows: DimExpr = Context + Rows;
    let h = mods.apply(&x, 0, c.eps);
    let q = normed_rows(&h.matmul(&b.q), &b.q_norm, c, rows.clone());
    let k = normed_rows(&h.matmul(&b.k), &b.k_norm, c, rows);
    let a = attend(m, c, [&q, &k, &h.matmul(&b.v)], ids).matmul(&b.out);
    let x = x.add(&a.mul(&mods.parts[1]));
    let h = mods.apply(&x, 2, c.eps);
    let ff = h.matmul(&b.gate).act(Act::Silu).mul(&h.matmul(&b.up));
    x.add(&ff.matmul(&b.down).mul(&mods.parts[3]))
}

/// The predicted velocity for each image row, `[Seqs, Rows, LATENT]`.
pub fn forward(m: &Model, c: &Config, w: &QwenImage, x: &Inputs) -> Tensor {
    let embed = |t: &Tensor| t.matmul(&w.time_in).act(Act::Silu).matmul(&w.time_out);
    let (real, zero) = (embed(&x.time), embed(&x.zero));
    let silu = |t: &Tensor| t.act(Act::Silu);
    let mods = Mods::new(
        silu(&zero).matmul(&w.modulation),
        silu(&real).matmul(&w.modulation),
        c.hidden,
    );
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

/// Entry 1: causal text tower returning per-layer K then V.
fn text_kv(m: &Model, c: &Config, w: &QwenImage) -> Vec<Tensor> {
    let pos = || vec![Seqs.into(), Context.into()];
    let ports = [
        port(
            Role::Keys,
            vec![Seqs.into(), Context.into(), Embedding.into()],
            DType::F32,
        ),
        port(Role::Keys, vec![1u64.into(), TIME.into()], DType::F32),
        port(Role::Positions, pos(), DType::U32),
        port(Role::Positions, pos(), DType::U32),
        port(Role::Positions, pos(), DType::U32),
    ];
    let [text, zero, f, h_id, w_id] = m.entry(EntryKind::Forward, ports);
    let ids = [f, h_id, w_id];
    let embed = zero.matmul(&w.time_in).act(Act::Silu).matmul(&w.time_out);
    let mods = OneMod::new(&embed.act(Act::Silu).matmul(&w.modulation), c.hidden);
    let gain = Norm::of(w.text_norm.stored().shift(1.0));
    let mut xs = text
        .rms_norm(&gain, c.eps)
        .matmul(&w.text_in)
        .act(Act::GeluTanh)
        .matmul(&w.text_out);
    let scale = 1.0 / ((c.hidden / c.heads) as f32).sqrt();
    let heads = vec![Seqs.into(), Context.into(), Heads.into(), HeadDim.into()];
    let flat = vec![Seqs.into(), Context.into(), Hidden.into()];
    let mut ks = Vec::with_capacity(w.layers.len());
    let mut vs = Vec::with_capacity(w.layers.len());
    for (idx, b) in w.layers.iter().enumerate() {
        let last = idx + 1 == w.layers.len();
        if last {
            let [kf, v] = m.composite(Composite::Layer, || {
                let h = xs.center().rms_norm(&mods.scale0, c.eps);
                let kf = norm_turn(&h.matmul(&b.k), &b.k_norm, c, &ids, Context.into())
                    .reshape(flat.clone());
                let v = h.matmul(&b.v);
                [kf, v]
            });
            ks.push(kf);
            vs.push(v);
        } else {
            let [next, kf, v] = m.composite(Composite::Layer, || {
                let h = xs.center().rms_norm(&mods.scale0, c.eps);
                let q = norm_turn(&h.matmul(&b.q), &b.q_norm, c, &ids, Context.into());
                let k = norm_turn(&h.matmul(&b.k), &b.k_norm, c, &ids, Context.into());
                let v = h.matmul(&b.v);
                let kf = k.reshape(flat.clone());
                let a = m
                    .attend(
                        Mask::Causal,
                        scale,
                        [&q, &k, &v.reshape(heads.clone())],
                        None,
                    )
                    .reshape(flat.clone())
                    .matmul(&b.out);
                let x = xs.add(&a.mul_vector(&mods.gate0));
                let h = x.center().rms_norm(&mods.scale1, c.eps);
                let ff = h.matmul(&b.gate).act(Act::Silu).mul(&h.matmul(&b.up));
                let next = x.add(&ff.matmul(&b.down).mul_vector(&mods.gate1));
                [next, kf, v]
            });
            xs = next;
            ks.push(kf);
            vs.push(v);
        }
    }
    ks.extend(vs);
    ks
}

/// Entry 2: image-only denoise step reading cached text KV.
fn image_step(m: &Model, c: &Config, w: &QwenImage) -> Tensor {
    let pos = || vec![Seqs.into(), Rows.into()];
    let kv_ty = || vec![Layers.into(), Seqs.into(), Context.into(), Hidden.into()];
    let ports = [
        port(Role::Positions, pos(), DType::U32),
        port(Role::Positions, pos(), DType::U32),
        port(Role::Positions, pos(), DType::U32),
        port(Role::Keys, kv_ty(), DType::F32),
        port(Role::Keys, kv_ty(), DType::F32),
        port(
            Role::Tokens,
            vec![Seqs.into(), Rows.into(), LATENT.into()],
            DType::F32,
        ),
        port(Role::Keys, vec![1u64.into(), TIME.into()], DType::F32),
    ];
    let [f, h_id, w_id, k_text, v_text, image, time] = m.entry(EntryKind::Forward, ports);
    let ids = [f, h_id, w_id];
    let real = time.matmul(&w.time_in).act(Act::Silu).matmul(&w.time_out);
    let silu_real = real.act(Act::Silu);
    let mods = OneMod::new(&silu_real.matmul(&w.modulation), c.hidden);
    let mut xs = image.matmul(&w.image_in);
    let scale = 1.0 / ((c.hidden / c.heads) as f32).sqrt();
    let txt_flat = vec![Seqs.into(), Context.into(), Hidden.into()];
    let img_flat = vec![Seqs.into(), Rows.into(), Hidden.into()];
    let kv_heads = vec![Seqs.into(), Context + Rows, Heads.into(), HeadDim.into()];
    for (idx, b) in w.layers.iter().enumerate() {
        [xs] = m.composite(Composite::Layer, || {
            let h = xs.center().rms_norm(&mods.scale0, c.eps);
            let q = norm_turn(&h.matmul(&b.q), &b.q_norm, c, &ids, Rows.into());
            let k_img = norm_turn(&h.matmul(&b.k), &b.k_norm, c, &ids, Rows.into())
                .reshape(img_flat.clone());
            let v_img = h.matmul(&b.v);
            let kt = k_text.slice(0, idx as u64, 1u64).reshape(txt_flat.clone());
            let vt = v_text.slice(0, idx as u64, 1u64).reshape(txt_flat.clone());
            let k_all = join(&kt, &k_img).reshape(kv_heads.clone());
            let v_all = join(&vt, &v_img).reshape(kv_heads.clone());
            let a = m
                .attend(Mask::Bidirectional, scale, [&q, &k_all, &v_all], None)
                .reshape(img_flat.clone())
                .matmul(&b.out);
            let x = xs.add(&a.mul_vector(&mods.gate0));
            let h = x.center().rms_norm(&mods.scale1, c.eps);
            let ff = h.matmul(&b.gate).act(Act::Silu).mul(&h.matmul(&b.up));
            [x.add(&ff.matmul(&b.down).mul_vector(&mods.gate1))]
        });
    }
    let out_mod = silu_real
        .matmul(&w.out_mod)
        .reshape(vec![Hidden.into()])
        .shift(1.0);
    xs.center()
        .rms_norm(&Norm::of(out_mod), c.eps)
        .matmul(&w.out)
}

/// Joint forward entry, plus batch-1 cached text-KV and image-step entries.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: QwenImage = tessera_trace::declare(&m);
    let x = inputs(&m);
    let velocity = forward(&m, c, &w, &x);
    let g0 = m.finish([(Role::Logits, &velocity)]);
    if c.max_seqs != 1 {
        return g0;
    }
    let kv = text_kv(&m, c, &w);
    let kv_outs: Vec<(Role, &Tensor)> = kv.iter().map(|t| (Role::Keys, t)).collect();
    let _ = m.finish_many(&kv_outs);
    let step = image_step(&m, c, &w);
    m.finish([(Role::Logits, &step)])
}
