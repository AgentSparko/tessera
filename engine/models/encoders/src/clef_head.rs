//! Clef-2 joint schema head, giving one logit for each option.

use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{layer_norm, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Linear, Mask, Model, Norm, Role,
    Scalar, Tensor, Vector, Weights, declare,
};

/// Fields of one record.
const FIELDS: DimName = DimName::named("Fields");
/// Allowed options over all fields of one record.
const OPTIONS: DimName = DimName::named("Options");
const WIDTH: DimName = DimName::named("Width");
const QKV: DimName = DimName::named("Qkv");
const ROUTING: DimName = DimName::named("Routing");
const TYPES: DimName = DimName::named("Types");
const FEATURES: DimName = DimName::named("Features");
const ONE: DimName = DimName::named("One");

/// Largest prior or joint logit scale, as a natural log.
const SCALE_CAP: f32 = 4.605_170_2;
/// LayerNorm epsilon of torch.
const EPS: f32 = 1e-5;
/// Zero-length guard of cosine similarity.
const COS_EPS: f32 = 1e-12;
/// Field kinds the head tells apart.
const KINDS: u64 = 3;

/// Head sizes from `joint_head_config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u64,
    pub width: u64,
    pub heads: u64,
    pub ffn: u64,
    pub layers: u64,
    pub routing: u64,
    pub max_rows: u64,
    pub max_fields: u64,
    pub max_options: u64,
}

impl Config {
    /// Reads the sizes, with launch bounds `[rows, fields, options]`.
    pub fn read(k: &mut Keys, [max_rows, max_fields, max_options]: [u64; 3]) -> Self {
        let at = At::top();
        let c = Self {
            hidden: k.read(&at, "hidden_size"),
            width: k.read(&at, "width"),
            heads: k.read(&at, "heads"),
            ffn: k.read(&at, "feedforward"),
            layers: k.read(&at, "layers"),
            routing: k.read(&at, "routing_layers"),
            max_rows,
            max_fields,
            max_options,
        };
        if c.heads == 0 || !c.width.is_multiple_of(c.heads) {
            k.misfit("heads", "heads must divide width");
        }
        c
    }

    /// The released 109M head.
    pub fn clef2(bounds: [u64; 3]) -> Self {
        Self {
            hidden: 2048,
            width: 1024,
            heads: 16,
            ffn: 4096,
            layers: 4,
            routing: 2,
            max_rows: bounds[0],
            max_fields: bounds[1],
            max_options: bounds[2],
        }
    }

    fn dims(&self) -> Vec<Dim> {
        vec![
            Dim::fixed(Seqs, 1),
            Dim::bounded(Rows, self.max_rows),
            Dim::bounded(FIELDS, self.max_fields),
            Dim::bounded(OPTIONS, self.max_options),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(WIDTH, self.width),
            Dim::fixed(QKV, self.width * 3),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.width / self.heads),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Layers, self.layers),
            Dim::fixed(ROUTING, self.routing),
            Dim::fixed(TYPES, KINDS),
            Dim::fixed(FEATURES, self.width * 4),
            Dim::fixed(ONE, 1),
        ]
    }
}

/// LayerNorm gain and bias of width `S0`.
#[derive(Weights)]
struct Ln {
    #[shape(S0)]
    gain: Norm,
    #[shape(S0)]
    bias: Vector,
}

/// Multi-head attention with fused input projection.
#[derive(Weights)]
struct Attn {
    #[shape(WIDTH, QKV)]
    qkv: Linear,
    #[shape(QKV)]
    qkv_bias: Vector,
    #[shape(WIDTH, WIDTH)]
    out: Linear,
    #[shape(WIDTH)]
    out_bias: Vector,
}

/// Two-layer GELU feed-forward.
#[derive(Weights)]
struct Ff {
    #[shape(WIDTH, Ffn)]
    up: Linear,
    #[shape(Ffn)]
    up_bias: Vector,
    #[shape(Ffn, WIDTH)]
    down: Linear,
    #[shape(WIDTH)]
    down_bias: Vector,
}

/// Options read the record's rows.
#[derive(Weights)]
struct Routing {
    #[shape(WIDTH)]
    query_norm: Ln,
    #[shape(WIDTH)]
    memory_norm: Ln,
    attn: Attn,
    #[shape(WIDTH)]
    ff_norm: Ln,
    ff: Ff,
}

/// Fields attend one another, then the record's rows.
#[derive(Weights)]
struct Layer {
    #[shape(WIDTH)]
    norm1: Ln,
    attn: Attn,
    #[shape(WIDTH)]
    norm2: Ln,
    cross: Attn,
    #[shape(WIDTH)]
    norm3: Ln,
    ff: Ff,
}

#[derive(Weights)]
struct Head {
    #[shape(Hidden)]
    hidden_norm: Ln,
    #[shape(Hidden, WIDTH)]
    memory: Linear,
    #[shape(Hidden, WIDTH)]
    question: Linear,
    #[shape(Hidden, WIDTH)]
    option_question: Linear,
    #[shape(Hidden, WIDTH)]
    global: Linear,
    #[shape(Hidden, WIDTH)]
    option_context: Linear,
    #[shape(Hidden, WIDTH)]
    option_lexical: Linear,
    #[shape(TYPES, WIDTH)]
    kinds: Embed,
    #[shape(ROUTING)]
    routing: Vec<Routing>,
    #[shape(WIDTH)]
    summary_norm: Ln,
    #[shape(Layers)]
    layers: Vec<Layer>,
    #[shape(WIDTH)]
    field_norm: Ln,
    #[shape(WIDTH)]
    option_norm: Ln,
    #[shape(FEATURES, WIDTH)]
    score_in: Linear,
    #[shape(WIDTH)]
    score_in_bias: Vector,
    #[shape(WIDTH, ONE)]
    score_out: Linear,
    #[shape(ONE)]
    score_out_bias: Vector,
    prior_scale: Scalar,
    joint_scale: Scalar,
    gate: Scalar,
}

fn norm(x: &Tensor, n: &Ln) -> Tensor {
    layer_norm(x, &n.gain, &n.bias, EPS)
}

/// Rows split into heads, as `[1, tokens, heads, head_dim]`.
fn heads(x: &Tensor, tokens: DimName) -> Tensor {
    let shape = [Seqs, tokens, Heads, HeadDim].map(DimExpr::from);
    x.reshape(shape.to_vec())
}

/// Attention of `x` rows over `of` rows, or over itself.
fn attend(
    m: &Model,
    c: &Config,
    a: &Attn,
    (x, of): (&Tensor, Option<(&Tensor, DimName)>),
    rows: DimName,
) -> Tensor {
    let proj = |t: &Tensor| t.matmul(&a.qkv).add_vector(&a.qkv_bias);
    let at = |t: &Tensor, i: u64| t.slice(1, i * c.width, c.width);
    let q = proj(x);
    let (kv, kv_rows) = match of {
        Some((t, rows)) => (proj(t), rows),
        None => (q.clone(), rows),
    };
    let scale = ((c.width / c.heads) as f32).powf(-0.5);
    let (q, k, v) = (
        heads(&at(&q, 0), rows),
        heads(&at(&kv, 1), kv_rows),
        heads(&at(&kv, 2), kv_rows),
    );
    let o = m.attend(Mask::Bidirectional, scale, [&q, &k, &v], None);
    let flat = o.reshape(vec![rows.into(), WIDTH.into()]);
    flat.matmul(&a.out).add_vector(&a.out_bias)
}

fn feed(f: &Ff, x: &Tensor) -> Tensor {
    let h = x.matmul(&f.up).add_vector(&f.up_bias).act(Act::Gelu);
    h.matmul(&f.down).add_vector(&f.down_bias)
}

/// Cosine similarity of matching rows. Gives one value per row.
fn cosine(a: &Tensor, b: &Tensor) -> Tensor {
    a.rms(COS_EPS).mul(&b.rms(COS_EPS)).mean(1)
}

/// Absolute value from two ReLUs.
fn abs(x: &Tensor) -> Tensor {
    x.act(Act::Relu).add(&x.scale(-1.0).act(Act::Relu))
}

/// `exp(min(s, cap))` for each of `like`'s elements.
fn scaled(like: &Tensor, s: &Scalar) -> Tensor {
    ones(like).mul_scalar(s).min(SCALE_CAP).act(Act::Exp)
}

fn ones(like: &Tensor) -> Tensor {
    like.scale(0.0).shift(1.0)
}

/// The head's graph, from record rows to option logits.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Head = declare(&m);
    let ports = [
        // Backbone rows.
        port(Role::Tokens, [Rows, Hidden], DType::F32),
        // Mean over each field's span.
        port(Role::Tokens, [FIELDS, Rows], DType::F32),
        // Mean over each option's span.
        port(Role::Tokens, [OPTIONS, Rows], DType::F32),
        // One-hot of the last row.
        port(Role::Tokens, [ONE, Rows], DType::F32),
        // Mean output embedding of each option.
        port(Role::Tokens, [OPTIONS, Hidden], DType::F32),
        // Each option's field.
        port(Role::Tokens, [OPTIONS], DType::U32),
        // Each field's kind.
        port(Role::Tokens, [FIELDS], DType::U32),
        // Zero for options of the field, else very negative.
        port(Role::Tokens, [FIELDS, OPTIONS], DType::F32),
    ];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let [rows, pool_f, pool_o, pool_g, lexical, owner, kinds, member]: [&Tensor; 8] =
        std::array::from_fn(|i| &ins[i]);
    let seen = norm(rows, &w.hidden_norm);
    let memory = seen.matmul(&w.memory);
    let flipped = seen.permute(&[1, 0]);
    let pooled = |pool: &Tensor| pool.matmul_rows(&flipped);
    let (asked, spans, last) = (pooled(pool_f), pooled(pool_o), pooled(pool_g));
    let mut options = spans
        .matmul(&w.option_context)
        .add(&lexical.matmul(&w.option_lexical))
        .add(&asked.matmul(&w.option_question).gather(owner));
    for l in &w.routing {
        let q = norm(&options, &l.query_norm);
        let mem = norm(&memory, &l.memory_norm);
        let read = attend(&m, c, &l.attn, (&q, Some((&mem, Rows))), OPTIONS);
        options = options.add(&read);
        options = options.add(&feed(&l.ff, &norm(&options, &l.ff_norm)));
    }
    let base = asked.matmul(&w.question);
    let weights = base
        .matmul_rows(&options)
        .scale((c.width as f32).powf(-0.5))
        .add(member)
        .softmax();
    let summary = weights.matmul_rows(&options.permute(&[1, 0]));
    let mut x = base
        .add(&norm(&summary, &w.summary_norm))
        .add(&last.matmul(&w.global).expand(0, FIELDS))
        .add(&m.embed(kinds, &w.kinds));
    for l in &w.layers {
        let n = norm(&x, &l.norm1);
        x = x.add(&attend(&m, c, &l.attn, (&n, None), FIELDS));
        let n = norm(&x, &l.norm2);
        x = x.add(&attend(
            &m,
            c,
            &l.cross,
            (&n, Some((&memory, Rows))),
            FIELDS,
        ));
        x = x.add(&feed(&l.ff, &norm(&x, &l.norm3)));
    }
    let field = norm(&x, &w.field_norm).gather(owner);
    let seen = norm(&options, &w.option_norm);
    let cos = cosine(&field, &seen);
    let features = field
        .concat(&seen)
        .concat(&field.mul(&seen))
        .concat(&abs(&field.add(&seen.scale(-1.0))));
    let hid = features
        .matmul(&w.score_in)
        .add_vector(&w.score_in_bias)
        .act(Act::Gelu);
    let residual = hid
        .matmul(&w.score_out)
        .add_vector(&w.score_out_bias)
        .reshape(vec![OPTIONS.into()]);
    let anchor = asked.add(&last.expand(0, FIELDS)).gather(owner);
    let prior = scaled(&cos, &w.prior_scale).mul(&cosine(lexical, &anchor));
    let joint = scaled(&cos, &w.joint_scale).mul(&cos).add(&residual);
    let gate = ones(&cos).mul_scalar(&w.gate).act(Act::Sigmoid);
    let logits = prior.add(&gate.mul(&joint));
    m.finish([(Role::Logits, &logits)])
}
