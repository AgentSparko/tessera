//! FLUX.3's flow transformer: blocks per token mode, then joint blocks.

use crate::flux2::{AXES, LATENT, Mods, TIME, glu, normed};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{declare_parts, join, part, port};
use tessera_trace::DimName::*;
use tessera_trace::hf::{HEADS, ROPE_THETA};
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Mask, Model, Norm,
    Role, Tensor, Weights,
};

/// Reference image rows.
pub const COND: DimName = DimName::named("Cond");

pub struct Config {
    pub hidden: u64,
    pub heads: u64,
    pub ffn: u64,
    /// Width of the text encoder's rows.
    pub text_dim: u64,
    /// The most text rows in one launch. They come first.
    pub text: u64,
    /// Blocks in each token mode's stack.
    pub modes: u64,
    pub single: u64,
    pub theta: f32,
    /// Channels each RoPE axis turns, in order.
    pub axes: [u64; AXES],
    pub eps: f32,
    pub max_seqs: u64,
    /// The most image rows in one launch.
    pub max_rows: u64,
    /// The most reference rows in one launch, or none.
    pub max_cond: u64,
}

impl Config {
    /// The transformer `k` describes, with the launch bounds.
    pub fn read(k: &mut Keys, max_seqs: u64, text: u64, max_rows: u64, max_cond: u64) -> Self {
        k.fixed("in_channels", json!(LATENT));
        k.fixed("cond_in_channels", json!(LATENT));
        k.fixed("timestep_channels", json!(TIME));
        k.fixed("flow_map", json!(true));
        let heads = k.read(&At::top(), HEADS);
        let head_dim: u64 = k.need(&["attention_head_dim"]);
        let hidden = heads * head_dim;
        let ratio: f32 = k.need(&["mlp_ratio"]);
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
            ffn: (hidden as f32 * ratio) as u64,
            text_dim: k.need(&["joint_attention_dim"]),
            text,
            modes: k.need(&["num_layers"]),
            single: k.need(&["num_single_layers"]),
            theta: k.read(&At::top(), ROPE_THETA),
            axes,
            eps: k.need(&["eps"]),
            max_seqs,
            max_rows,
            max_cond,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut dims = vec![
            Dim::bounded(Seqs, self.max_seqs),
            Dim::bounded(Rows, self.max_rows),
            Dim::bounded(Context, self.text),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.hidden / self.heads),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Embedding, self.text_dim),
        ];
        if self.max_cond > 0 {
            dims.push(Dim::bounded(COND, self.max_cond));
        }
        dims
    }

    /// Text, image and reference rows together.
    fn joint(&self) -> DimExpr {
        match self.max_cond {
            0 => Context + Rows,
            _ => Context + Rows + COND,
        }
    }
}

/// Attention and a gated MLP on one input.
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
    /// Gate rows, then up rows.
    #[shape(Hidden, Ffn * 2)]
    pub ff_in: Linear,
    #[shape(Ffn, Hidden)]
    pub ff_out: Linear,
}

#[derive(Weights)]
pub struct Flux3 {
    #[shape(TIME, Hidden)]
    pub time_in: Linear,
    #[shape(Hidden, Hidden)]
    pub time_out: Linear,
    /// The embedder of the timestep a step jumps to.
    #[shape(TIME, Hidden)]
    pub target_in: Linear,
    #[shape(Hidden, Hidden)]
    pub target_out: Linear,
    /// Shift, scale and gate for each mode's own blocks.
    #[shape(Hidden, Hidden * 3)]
    pub text_early: Linear,
    #[shape(Hidden, Hidden * 3)]
    pub image_early: Linear,
    /// The same for the joint blocks.
    #[shape(Hidden, Hidden * 3)]
    pub text_single: Linear,
    #[shape(Hidden, Hidden * 3)]
    pub image_single: Linear,
    #[shape(LATENT, Hidden)]
    pub image_in: Linear,
    #[shape(Embedding, Hidden)]
    pub text_in: Linear,
    /// Scale, then shift.
    #[shape(Hidden, Hidden * 2)]
    pub out_mod: Linear,
    #[shape(Hidden, LATENT)]
    pub out: Linear,
}

/// The reference image mode.
pub struct Reference {
    pub x_in: Linear,
    pub early: Linear,
    pub single: Linear,
    pub blocks: Vec<Block>,
}

/// Every weight. Stacks are `text`, `image`, `cond` and `single`.
pub struct Parts {
    pub w: Flux3,
    pub text: Vec<Block>,
    pub image: Vec<Block>,
    pub single: Vec<Block>,
    pub cond: Option<Reference>,
}

pub fn declare(m: &Model, c: &Config) -> Parts {
    let mut path = Vec::new();
    let mut blocks =
        |name: &str, n: u64| declare_parts::<Block>(m, &mut path, name, n as usize, &[]);
    let (text, image) = (blocks("text", c.modes), blocks("image", c.modes));
    let cond = (c.max_cond > 0).then(|| blocks("cond", c.modes));
    let single = blocks("single", c.single);
    let mut lin = |name: &str, shape: [DimExpr; 2]| part::<Linear>(m, &mut path, name, &shape);
    let cond = cond.map(|blocks| Reference {
        x_in: lin("cond_in", [LATENT.into(), Hidden.into()]),
        early: lin("cond_early", [Hidden.into(), Hidden * 3]),
        single: lin("cond_single", [Hidden.into(), Hidden * 3]),
        blocks,
    });
    Parts {
        w: tessera_trace::declare(m),
        text,
        image,
        single,
        cond,
    }
}

/// The graph's inputs, one row per canvas.
pub struct Inputs {
    /// Noisy latents, `[Seqs, Rows, LATENT]`.
    pub image: Tensor,
    /// Reference latents, `[Seqs, Cond, LATENT]`.
    pub cond: Option<Tensor>,
    /// Text features, `[Seqs, Context, Embedding]`.
    pub text: Tensor,
    /// Sinusoids of the step, zero and target, `[Seqs, TIME]`.
    pub time: [Tensor; 3],
    /// RoPE factors per head channel, `[Seqs, joint, HeadDim]`.
    pub cos: Tensor,
    pub sin: Tensor,
}

fn inputs(m: &Model, c: &Config) -> Inputs {
    let seqs = |rows: DimName, width: DimExpr| vec![Seqs.into(), rows.into(), width];
    let mut ports = vec![port(Role::Tokens, seqs(Rows, LATENT.into()), DType::F32)];
    if c.max_cond > 0 {
        ports.push(port(Role::Keys, seqs(COND, LATENT.into()), DType::F32));
    }
    ports.push(port(
        Role::Keys,
        seqs(Context, Embedding.into()),
        DType::F32,
    ));
    let time = || port(Role::Keys, vec![Seqs.into(), TIME.into()], DType::F32);
    ports.extend([time(), time(), time()]);
    let table = || {
        port(
            Role::Keys,
            vec![Seqs.into(), c.joint(), HeadDim.into()],
            DType::F32,
        )
    };
    ports.extend([table(), table()]);
    let mut all = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let image = all.next().expect("image");
    let cond = (c.max_cond > 0).then(|| all.next().expect("cond"));
    let mut next = || all.next().expect("port count");
    Inputs {
        image,
        cond,
        text: next(),
        time: [next(), next(), next()],
        cos: next(),
        sin: next(),
    }
}

/// RoPE factors for rows at `at`, shaped like the heads.
struct Rot {
    cos: Tensor,
    sin: Tensor,
}

impl Rot {
    fn new(x: &Inputs, at: impl Into<DimExpr>, rows: DimExpr) -> Self {
        let at = at.into();
        let shape = vec![Seqs.into(), rows.clone(), 1u64.into(), HeadDim.into()];
        let one = |t: &Tensor| {
            let rows = t.slice(1, at.clone(), rows.clone());
            rows.reshape(shape.clone()).expand(2, Heads)
        };
        Self {
            cos: one(&x.cos),
            sin: one(&x.sin),
        }
    }

    /// Each channel pair turns: `x * cos + swap(x) * sin`.
    fn turn(&self, x: &Tensor, rows: DimExpr, head_dim: u64) -> Tensor {
        let heads = vec![Seqs.into(), rows, Heads.into(), HeadDim.into()];
        let mut pairs = heads.clone();
        pairs.pop();
        pairs.extend([(head_dim / 2).into(), 2u64.into()]);
        let x = x.reshape(heads.clone());
        let pairs = x.reshape(pairs);
        let swapped = pairs
            .slice(4, 1u64, 1u64)
            .concat(&pairs.slice(4, 0u64, 1u64));
        let swapped = swapped.reshape(heads);
        x.mul(&self.cos).add(&swapped.mul(&self.sin))
    }
}

/// One token mode: its rows, its modulations and its stack.
struct Mode<'a> {
    rows: DimExpr,
    at: DimExpr,
    early: Tensor,
    single: Tensor,
    x: Tensor,
    blocks: &'a [Block],
}

impl<'a> Mode<'a> {
    fn new(
        rows: DimExpr,
        at: DimExpr,
        t: &Tensor,
        [early, single, x_in]: [&Linear; 3],
        (x, blocks): (&Tensor, &'a [Block]),
    ) -> Self {
        Self {
            rows,
            at,
            early: t.matmul(early),
            single: t.matmul(single),
            x: x.matmul(x_in),
            blocks,
        }
    }

    fn mods<'b>(&'b self, all: &'b Tensor, eps: f32) -> Mods<'b> {
        let rows = self.rows.clone();
        Mods { all, rows, eps }
    }
}

/// Attention and the MLP on `n`, summed.
fn parallel(m: &Model, c: &Config, b: &Block, n: &Tensor, (rot, rows): (&Rot, DimExpr)) -> Tensor {
    let head_dim = c.hidden / c.heads;
    let turn = |w: &Linear, norm: &Norm| {
        let y = normed(&n.matmul(w), norm, rows.clone(), c.eps);
        rot.turn(&y, rows.clone(), head_dim)
    };
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let v = n.matmul(&b.v).reshape(heads);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let a = m.attend(
        Mask::Bidirectional,
        scale,
        [&turn(&b.q, &b.q_norm), &turn(&b.k, &b.k_norm), &v],
        None,
    );
    let a = a.reshape(vec![Seqs.into(), rows, Hidden.into()]);
    let ff = glu(&n.matmul(&b.ff_in), c.ffn).matmul(&b.ff_out);
    a.matmul(&b.out).add(&ff)
}

/// One block on a single mode's rows.
fn mode_block(m: &Model, c: &Config, mode: &Mode, b: &Block, rot: &Rot) -> Tensor {
    let mods = mode.mods(&mode.early, c.eps);
    let n = mods.apply(&mode.x, 0, c.hidden);
    let y = parallel(m, c, b, &n, (rot, mode.rows.clone()));
    mode.x.add(&y.mul(&mods.part(2, c.hidden)))
}

/// One block on every mode's rows at once.
fn single(m: &Model, c: &Config, b: &Block, modes: &[Mode], xs: &Tensor, rot: &Rot) -> Tensor {
    let h = c.hidden;
    let rows_of = |md: &Mode, t: &Tensor| t.slice(1, md.at.clone(), md.rows.clone());
    let normed = modes.iter().map(|md| {
        let mods = md.mods(&md.single, c.eps);
        mods.apply(&rows_of(md, xs), 0, h)
    });
    let n = normed.reduce(|a, b| join(&a, &b)).expect("modes");
    let y = parallel(m, c, b, &n, (rot, c.joint()));
    let gated = modes.iter().map(|md| {
        let gate = md.mods(&md.single, c.eps).part(2, h);
        rows_of(md, xs).add(&rows_of(md, &y).mul(&gate))
    });
    gated.reduce(|a, b| join(&a, &b)).expect("modes")
}

/// The predicted velocity for each image row, `[Seqs, Rows, LATENT]`.
pub fn forward(m: &Model, c: &Config, p: &Parts, x: &Inputs) -> Tensor {
    let w = &p.w;
    let embed = |t: &Tensor, a: &Linear, b: &Linear| t.matmul(a).act(Act::Silu).matmul(b);
    let target = embed(&x.time[2], &w.target_in, &w.target_out);
    let at = |t: &Tensor| {
        embed(t, &w.time_in, &w.time_out)
            .add(&target)
            .act(Act::Silu)
    };
    let (image_t, zero_t) = (at(&x.time[0]), at(&x.time[1]));
    let text = [&w.text_early, &w.text_single, &w.text_in];
    let image = [&w.image_early, &w.image_single, &w.image_in];
    let mut modes = vec![
        Mode::new(
            Context.into(),
            0u64.into(),
            &zero_t,
            text,
            (&x.text, &p.text),
        ),
        Mode::new(
            Rows.into(),
            Context.into(),
            &image_t,
            image,
            (&x.image, &p.image),
        ),
    ];
    if let (Some(r), Some(cond)) = (&p.cond, &x.cond) {
        let refs = [&r.early, &r.single, &r.x_in];
        let at = Context + Rows;
        modes.push(Mode::new(COND.into(), at, &zero_t, refs, (cond, &r.blocks)));
    }
    for md in &mut modes {
        let rot = Rot::new(x, md.at.clone(), md.rows.clone());
        for b in md.blocks {
            [md.x] = m.composite(Composite::Layer, || [mode_block(m, c, md, b, &rot)]);
        }
    }
    let joint = Rot::new(x, 0u64, c.joint());
    let mut xs = modes
        .iter()
        .map(|md| md.x.clone())
        .reduce(|a, b| join(&a, &b))
        .expect("modes");
    for b in &p.single {
        [xs] = m.composite(Composite::Layer, || [single(m, c, b, &modes, &xs, &joint)]);
    }
    let image = xs.slice(1, Context, Rows);
    let om = image_t.matmul(&w.out_mod);
    let om = Mods {
        all: &om,
        rows: Rows.into(),
        eps: c.eps,
    };
    let n = image.center().rms(c.eps);
    let shifted = n
        .mul(&om.part(0, c.hidden))
        .add(&n)
        .add(&om.part(1, c.hidden));
    shifted.matmul(&w.out)
}

/// One forward entry: latents, text, times and RoPE factors in.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let weights = declare(&m, c);
    let velocity = forward(&m, c, &weights, &inputs(&m, c));
    m.finish([(Role::Logits, &velocity)])
}

/// RoPE `[cos, sin]` per row, pairs doubled, sines signed.
pub fn rope(axes: [u64; AXES], theta: f32, ids: &[[f32; AXES]]) -> [Vec<f32>; 2] {
    let mut out = [Vec::new(), Vec::new()];
    for row in ids {
        for (axis, &width) in axes.iter().enumerate() {
            for j in 0..width as usize / 2 {
                let turns = f64::from(theta).powf(-(2.0 * j as f64) / width as f64);
                let (sin, cos) = (f64::from(row[axis]) * turns).sin_cos();
                out[0].extend([cos as f32; 2]);
                out[1].extend([-sin as f32, sin as f32]);
            }
        }
    }
    out
}
