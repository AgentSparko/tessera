//! MiniMax-H3's joint video and audio transformer over one packed sequence.

pub mod audio;
pub mod decode;
pub mod plan;
pub mod vae;

use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{declare_parts, join, part, port};
use tessera_trace::DimName::*;
use tessera_trace::hf::{HEADS, ROPE_THETA};
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Mask, Model, Norm,
    PathSeg, Role, Tensor, Vector, Weights,
};

/// Audio latent rows in the packed sequence.
pub const AUDIO: DimName = DimName::named("Audio");
/// Channels of one video latent patch.
const PATCH: DimName = DimName::named("Patch");
/// Channels of one audio latent row.
const AUDIO_IN: DimName = DimName::named("AudioIn");
/// Width of the timestep embedding every modulation reads.
const TEMB: DimName = DimName::named("Temb");
/// Inner width of the timestep embedder.
const TIME_HIDDEN: DimName = DimName::named("TimeHidden");
/// Sinusoid channels the host computes from the timestep.
pub const TIME: u64 = 256;
/// Channels at the start of each head the RoPE turns.
const TURNED: DimName = DimName::named("Turned");
/// Segments of the packed sequence: text, video, audio.
const SEGMENTS: usize = 3;
/// RoPE axes: time, height, width.
pub const AXES: usize = 3;
/// Modulation parameters per modality and block.
const PARAMS: u64 = 6;
/// Each segment's modality tag in the modulation table.
const TAGS: [u64; SEGMENTS] = [1, 0, 2];

pub struct Config {
    pub hidden: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    /// Width of the text encoder's rows.
    pub text_dim: u64,
    pub layers: u64,
    pub refiner: u64,
    /// Channels of one video latent patch.
    pub patch: u64,
    /// Channels of one audio latent row.
    pub audio_in: u64,
    pub time_hidden: u64,
    pub time_out: u64,
    /// Frequencies one axis turns.
    pub rope_freqs: u64,
    pub theta: f32,
    pub eps: f32,
    pub qk_eps: f32,
    pub out_eps: f32,
    /// The most text rows in one launch.
    pub text: u64,
    pub max_seqs: u64,
    /// The most video rows in one launch.
    pub max_rows: u64,
    /// The most audio rows in one launch.
    pub max_audio: u64,
}

impl Config {
    /// The transformer `k` describes, `text` rows and `[video, audio]` bounds.
    pub fn read(k: &mut Keys, max_seqs: u64, text: u64, [max_rows, max_audio]: [u64; 2]) -> Self {
        k.fixed("freq_dim", json!(TIME));
        let heads = k.read(&At::top(), HEADS);
        let head_dim: u64 = k.need(&["attention_head_dim"]);
        let rope_freqs: u64 = k.need(&["rope_freq_dim"]);
        if rope_freqs * 2 * AXES as u64 > head_dim {
            k.misfit(
                "rope_freq_dim",
                "the axes turn more channels than a head has",
            );
        }
        let patch: Vec<u64> = k.need(&["patch_size"]);
        let channels: u64 = k.need(&["in_channels"]);
        Self {
            hidden: k.need(&["hidden_size"]),
            heads,
            head_dim,
            ffn: k.need(&["ffn_dim"]),
            text_dim: k.need(&["text_dim"]),
            layers: k.need(&["num_layers"]),
            refiner: k.need(&["num_refiner_layers"]),
            patch: channels * patch.iter().product::<u64>(),
            audio_in: k.need(&["audio_in_channels"]),
            time_hidden: k.need(&["time_embed_hidden_dim"]),
            time_out: k.need(&["time_embed_dim"]),
            rope_freqs,
            theta: k.read(&At::top(), ROPE_THETA),
            eps: k.need(&["norm_eps"]),
            qk_eps: k.need(&["qk_norm_eps"]),
            out_eps: k.need(&["final_norm_eps"]),
            text,
            max_seqs,
            max_rows,
            max_audio,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(Seqs, self.max_seqs),
            Dim::bounded(Rows, self.max_rows),
            Dim::bounded(AUDIO, self.max_audio),
            Dim::bounded(Context, self.text),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Embedding, self.text_dim),
            Dim::fixed(PATCH, self.patch),
            Dim::fixed(AUDIO_IN, self.audio_in),
            Dim::fixed(TEMB, self.time_out),
            Dim::fixed(TIME_HIDDEN, self.time_hidden),
            Dim::fixed(TURNED, self.turned()),
        ]
    }

    /// Leading channels of each head the RoPE axes turn.
    pub fn turned(&self) -> u64 {
        self.rope_freqs * 2 * AXES as u64
    }
}

/// A matrix and its bias.
pub struct Affine {
    pub lin: Linear,
    pub bias: Vector,
}

impl Weights for Affine {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self {
            lin: part(m, path, "lin", shape),
            bias: part(m, path, "bias", &shape[1..]),
        }
    }
}

impl Affine {
    fn apply(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.lin).add_vector(&self.bias)
    }
}

/// Projections of one attention, each head normed.
#[derive(Weights)]
pub struct Attn {
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub out: Linear,
}

#[derive(Weights)]
pub struct Mlp {
    /// Value rows, then gate rows.
    #[shape(Hidden, Ffn * 2)]
    pub up: Linear,
    #[shape(Ffn, Hidden)]
    pub down: Linear,
}

impl Mlp {
    /// `value * silu(gate)`.
    fn apply(&self, x: &Tensor) -> Tensor {
        let both = x.matmul(&self.up);
        let gate = both.slice(2, Ffn, Ffn).act(Act::Silu);
        both.slice(2, 0u64, Ffn).mul(&gate).matmul(&self.down)
    }
}

/// A pre-norm attention and MLP block.
#[derive(Weights)]
pub struct Plain {
    #[shape(Hidden)]
    pub norm1: Norm,
    pub attn: Attn,
    #[shape(Hidden)]
    pub norm2: Norm,
    pub ff: Mlp,
}

/// A block that the timestep modulates.
#[derive(Weights)]
pub struct Block {
    #[flatten]
    pub plain: Plain,
    /// Shift, scale and gate twice, for each modality.
    #[shape(TEMB, Hidden * 18)]
    pub adaln: Affine,
}

#[derive(Weights)]
pub struct MiniMaxH3 {
    #[shape(PATCH, Hidden)]
    pub video_in: Affine,
    #[shape(AUDIO_IN, Hidden)]
    pub audio_in: Affine,
    #[shape(Embedding, Hidden)]
    pub text_in: Affine,
    #[shape(TIME, TIME_HIDDEN)]
    pub time_in: Affine,
    #[shape(TIME_HIDDEN, TEMB)]
    pub time_out: Affine,
    #[shape(Hidden)]
    pub refine_norm: Norm,
    #[shape(Hidden)]
    pub out_norm: Norm,
    /// Shift, then scale.
    #[shape(TEMB, Hidden * 2)]
    pub out_mod: Affine,
    #[shape(Hidden, PATCH)]
    pub video_out: Affine,
    #[shape(Hidden, AUDIO_IN)]
    pub audio_out: Affine,
}

/// Every weight. Paths name the blocks `blocks.i` and `refiner.i`.
pub fn declare(m: &Model, c: &Config) -> (MiniMaxH3, Vec<Block>, Vec<Plain>) {
    let w: MiniMaxH3 = tessera_trace::declare(m);
    let mut path = Vec::new();
    let blocks = declare_parts(m, &mut path, "blocks", c.layers as usize, &[]);
    let refiner = declare_parts(m, &mut path, "refiner", c.refiner as usize, &[]);
    (w, blocks, refiner)
}

/// The graph's inputs, one row per canvas.
pub struct Inputs {
    /// Noisy video latent patches, `[Seqs, Rows, patch]`.
    pub video: Tensor,
    /// Noisy audio latents, `[Seqs, AUDIO, audio_in]`.
    pub audio: Tensor,
    /// Text features, `[Seqs, Context, Embedding]`.
    pub text: Tensor,
    /// Timestep sinusoids per segment, `[Seqs, 3, TIME]`.
    pub time: Tensor,
    /// Cosines of each packed row's angles, `[Seqs, packed, turned]`.
    pub cos: Tensor,
    /// Sines of each packed row's angles.
    pub sin: Tensor,
}

fn inputs(m: &Model) -> Inputs {
    let table = || vec![Seqs.into(), packed(), TURNED.into()];
    let ports = [
        port(
            Role::Tokens,
            vec![Seqs.into(), Rows.into(), PATCH.into()],
            DType::F32,
        ),
        port(
            Role::Keys,
            vec![Seqs.into(), AUDIO.into(), AUDIO_IN.into()],
            DType::F32,
        ),
        port(
            Role::Keys,
            vec![Seqs.into(), Context.into(), Embedding.into()],
            DType::F32,
        ),
        port(
            Role::Keys,
            vec![Seqs.into(), (SEGMENTS as u64).into(), TIME.into()],
            DType::F32,
        ),
        port(Role::Keys, table(), DType::F32),
        port(Role::Keys, table(), DType::F32),
    ];
    let [video, audio, text, time, cos, sin] = m.entry(EntryKind::Forward, ports);
    Inputs {
        video,
        audio,
        text,
        time,
        cos,
        sin,
    }
}

/// Rows of the packed sequence.
fn packed() -> DimExpr {
    Context + Rows + AUDIO
}

/// Rows of each segment.
fn lens() -> [DimExpr; SEGMENTS] {
    [Context.into(), Rows.into(), AUDIO.into()]
}

/// The segments of a packed `[Seqs, packed, ..]` tensor.
fn cut(x: &Tensor) -> [Tensor; SEGMENTS] {
    let starts: [DimExpr; SEGMENTS] = [0u64.into(), Context.into(), Context + Rows];
    let at = |i: usize| x.slice(1, starts[i].clone(), lens()[i].clone());
    std::array::from_fn(at)
}

/// The inverse of `cut`.
fn pack([text, video, audio]: &[Tensor; SEGMENTS]) -> Tensor {
    join(&join(text, video), audio)
}

/// Modulation rows per segment, from one timestep row each.
struct Mods {
    /// `[Seqs, SEGMENTS, ..]`, a table row per segment.
    all: Tensor,
    hidden: u64,
    /// Which parameter group of the table each segment reads.
    tags: [u64; SEGMENTS],
}

impl Mods {
    /// Parameter `i` of segment `s`, spread over its rows.
    fn get(&self, s: usize, i: u64) -> Tensor {
        let at = (self.tags[s] * PARAMS + i) * self.hidden;
        let row = self.all.slice(1, s as u64, 1u64);
        row.slice(2, at, self.hidden).expand(1, lens()[s].clone())
    }

    /// `(1 + scale) * x + shift` for the set at `at`.
    fn apply(&self, x: &Tensor, at: u64) -> Tensor {
        let seg = |s: usize, x: &Tensor| {
            let scaled = x.mul(&self.get(s, at + 1)).add(x);
            scaled.add(&self.get(s, at))
        };
        let parts = cut(x);
        pack(&std::array::from_fn(|s| seg(s, &parts[s])))
    }

    /// `x + y * gate` for the set at `at`.
    fn gate(&self, x: &Tensor, y: &Tensor, at: u64) -> Tensor {
        let (xs, ys) = (cut(x), cut(y));
        let seg = |s: usize| xs[s].add(&ys[s].mul(&self.get(s, at + 2)));
        pack(&std::array::from_fn(seg))
    }
}

/// Rotates a head's first `n` channels by the row tables.
pub(super) fn turn(n: u64, head_dim: u64, x: &Tensor, [cos, sin]: &[Tensor; 2]) -> Tensor {
    let head = x.slice(3, 0u64, n);
    let (first, second) = (head.slice(3, 0u64, n / 2), head.slice(3, n / 2, n / 2));
    let rotated = second.scale(-1.0).concat(&first);
    let turned = head.mul(cos).add(&rotated.mul(sin));
    turned.concat(&x.slice(3, n, head_dim - n))
}

/// Cosines then sines of each position's angles.
pub fn rope_tables(c: &Config, positions: &[[f32; 3]]) -> [Vec<f32>; 2] {
    let f = c.rope_freqs as usize;
    let inverse: Vec<f32> = (0..f)
        .map(|k| 1.0 / c.theta.powf(k as f32 / f as f32))
        .collect();
    let mut angles: Vec<f32> = Vec::with_capacity(positions.len() * 2 * AXES * f);
    for p in positions {
        let row: Vec<f32> = (p.iter())
            .flat_map(|a| inverse.iter().map(move |i| a * i))
            .collect();
        angles.extend(row.iter().chain(&row));
    }
    [
        angles.iter().map(|a| a.cos()).collect(),
        angles.iter().map(|a| a.sin()).collect(),
    ]
}

/// Bidirectional attention over `rows`, RoPE on leading channels.
fn attend(
    m: &Model,
    c: &Config,
    a: &Attn,
    x: &Tensor,
    rows: DimExpr,
    rope: Option<&[Tensor; 2]>,
) -> Tensor {
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let side = |w: &Linear, norm: &Norm| {
        let y = x.matmul(w).reshape(heads.clone()).rms_norm(norm, c.qk_eps);
        rope.map_or(y.clone(), |tables| turn(c.turned(), c.head_dim, &y, tables))
    };
    let (q, k) = (side(&a.q, &a.q_norm), side(&a.k, &a.k_norm));
    let v = x.matmul(&a.v).reshape(heads.clone());
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let out = m.attend(Mask::Bidirectional, scale, [&q, &k, &v], None);
    let flat = vec![Seqs.into(), rows, Heads * HeadDim];
    out.reshape(flat).matmul(&a.out)
}

/// One block on the packed rows.
fn block(m: &Model, c: &Config, b: &Block, x: Tensor, t: &Tensor, rope: &[Tensor; 2]) -> Tensor {
    let all = b.adaln.apply(t);
    let mods = Mods {
        all,
        hidden: c.hidden,
        tags: TAGS,
    };
    let p = &b.plain;
    let n = mods.apply(&x.rms_norm(&p.norm1, c.eps), 0);
    let x = mods.gate(&x, &attend(m, c, &p.attn, &n, packed(), Some(rope)), 0);
    let n = mods.apply(&x.rms_norm(&p.norm2, c.eps), 3);
    mods.gate(&x, &p.ff.apply(&n), 3)
}

/// One refiner block on the text rows.
fn refine(m: &Model, c: &Config, p: &Plain, x: &Tensor) -> Tensor {
    let n = x.rms_norm(&p.norm1, c.eps);
    let x = x.add(&attend(m, c, &p.attn, &n, Context.into(), None));
    x.add(&p.ff.apply(&x.rms_norm(&p.norm2, c.eps)))
}

/// The predicted velocities of the video and audio rows.
pub fn forward(
    m: &Model,
    c: &Config,
    (w, blocks, refiner): &(MiniMaxH3, Vec<Block>, Vec<Plain>),
    x: &Inputs,
) -> [Tensor; 2] {
    let temb = w.time_out.apply(&w.time_in.apply(&x.time).act(Act::Silu));
    let t = temb.act(Act::Silu);
    let mut text = w.text_in.apply(&x.text);
    for p in refiner {
        text = m.composite(Composite::Layer, || [refine(m, c, p, &text)])[0].clone();
    }
    let text = text.rms_norm(&w.refine_norm, c.out_eps);
    let mut rows = pack(&[text, w.video_in.apply(&x.video), w.audio_in.apply(&x.audio)]);
    let shape = vec![Seqs.into(), packed(), 1u64.into(), TURNED.into()];
    let tables = [&x.cos, &x.sin].map(|t| t.reshape(shape.clone()).expand(2, Heads));
    for b in blocks {
        rows = m.composite(Composite::Layer, || [block(m, c, b, rows, &t, &tables)])[0].clone();
    }
    let out = Mods {
        all: w.out_mod.apply(&t),
        hidden: c.hidden,
        tags: [0; SEGMENTS],
    };
    let head = |s: usize, y: &Affine| {
        let n = cut(&rows)[s].rms_norm(&w.out_norm, c.out_eps);
        let shifted = n.mul(&out.get(s, 1)).add(&n).add(&out.get(s, 0));
        y.apply(&shifted)
    };
    [head(1, &w.video_out), head(2, &w.audio_out)]
}

/// One forward entry: latents, text, time and positions in.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let weights = declare(&m, c);
    let x = inputs(&m);
    let [video, audio] = forward(&m, c, &weights, &x);
    m.finish([(Role::Logits, &video), (Role::Logits, &audio)])
}
