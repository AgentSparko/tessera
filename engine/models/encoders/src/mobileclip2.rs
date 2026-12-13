//! MobileCLIP2-B text tower and YOLOE RepRTA text adapter.

use tessera_models_core::shared::{Attend, Dense, Stack};
use tessera_trace::DimName::*;
use tessera_trace::tokens;
use tessera_trace::{
    Act, Dim, Embed, Graph, Linear, Mask, Model, Norm, Role, Tensor, Vector, Weights,
};

pub const VOCAB: u64 = 49_408;
pub const MAX_CONTEXT: u64 = 77;
pub const HIDDEN: u64 = 512;
pub const LAYERS: u64 = 12;
pub const HEADS: u64 = 8;
pub const HEAD_DIM: u64 = 64;
pub const FFN: u64 = 2048;
pub const EPS: f32 = 1e-5;
pub const SOT: u32 = 49_406;
pub const EOT: u32 = 49_407;

/// Released MobileCLIP2-B parameter count.
pub const PARAMETERS: u64 = 63_428_096;

pub struct Config {
    pub stack: Stack,
    pub eps: f32,
}

impl Config {
    /// MobileCLIP2-B text encoder sized to launch bounds.
    pub fn mobileclip2_b(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [VOCAB, HIDDEN, LAYERS, HEADS, HEAD_DIM, FFN];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            eps: EPS,
        }
    }

    /// Released MobileCLIP2-B config for up to 80 prompts.
    pub fn release() -> Self {
        Self::mobileclip2_b(80, MAX_CONTEXT)
    }

    /// Small config for fast interpreter and lowering checks.
    pub fn small() -> Self {
        Self {
            stack: Stack::small(16, 8, 32),
            eps: EPS,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.stack.dims(&[(Positions, self.stack.max_context)])
    }
}

/// LayerNorm gain and bias.
#[derive(Weights)]
pub struct LayerNorm {
    #[shape(S0)]
    pub weight: Norm,
    #[shape(S0)]
    pub bias: Vector,
}

/// Linear matrix and bias.
#[derive(Weights)]
pub struct Affine {
    #[shape(S0, S1)]
    pub weight: Linear,
    #[shape(S1)]
    pub bias: Vector,
}

impl Dense for Affine {
    fn apply(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.weight).add_vector(&self.bias)
    }
}

#[derive(Weights)]
pub struct Layer {
    #[shape(Hidden)]
    pub ln1: LayerNorm,
    #[shape(Hidden, Hidden)]
    pub q: Affine,
    #[shape(Hidden, Hidden)]
    pub k: Affine,
    #[shape(Hidden, Hidden)]
    pub v: Affine,
    #[shape(Hidden, Hidden)]
    pub o: Affine,
    #[shape(Hidden)]
    pub ln2: LayerNorm,
    #[shape(Hidden, Ffn)]
    pub fc1: Affine,
    #[shape(Ffn, Hidden)]
    pub fc2: Affine,
}

#[derive(Weights)]
pub struct MobileClip2 {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(Positions, Hidden)]
    pub pos: Embed,
    #[shape(Layers)]
    pub layers: Vec<Layer>,
    #[shape(Hidden)]
    pub norm: LayerNorm,
    #[shape(Hidden, Hidden)]
    pub proj: Linear,
}

fn layer_norm(x: &Tensor, n: &LayerNorm, eps: f32) -> Tensor {
    x.center().rms_norm(&n.weight, eps).add_vector(&n.bias)
}

fn attention(m: &Model, c: &Config, l: &Layer, h: &Tensor) -> Tensor {
    let lead = vec![Seqs.into(), Context.into()];
    let heads = Attend::new(&l.o, lead, [Heads.into(), Heads.into(), HeadDim.into()]);
    let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
    heads.apply(
        [&l.q, &l.k, &l.v],
        h,
        |t, _| t,
        |qkv| m.attend(Mask::Causal, scale, qkv, None),
    )
}

/// Projected token embeddings, `[Seqs, Context, Hidden]`.
pub fn forward(
    m: &Model,
    c: &Config,
    w: &MobileClip2,
    [tokens, positions]: [&Tensor; 2],
) -> Tensor {
    let mut x = m.embed(tokens, &w.embed).add(&m.embed(positions, &w.pos));
    for l in &w.layers {
        let h = layer_norm(&x, &l.ln1, c.eps);
        x = x.add(&attention(m, c, l, &h));
        let h = layer_norm(&x, &l.ln2, c.eps);
        x = x.add(&l.fc2.apply(&l.fc1.apply(&h).act(Act::Gelu)));
    }
    layer_norm(&x, &w.norm, c.eps).matmul(&w.proj)
}

/// Forward entry: tokens and positions in, projected states out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: MobileClip2 = tessera_trace::declare(&m);
    let [tokens, positions] = tokens(&m);
    let states = forward(&m, c, &w, [&tokens, &positions]);
    m.finish([(Role::Logits, &states)])
}

/// Normalizes `v` to unit L2 length in place.
pub fn l2_norm(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v {
            *x /= norm;
        }
    }
}

/// YOLOE `Residual(SwiGLUFFN)` text prompt adapter with L2 norm.
#[derive(Clone, Debug)]
pub struct RepRta {
    pub dim: usize,
    pub hidden: usize,
    pub w12_w: Vec<f32>,
    pub w12_b: Vec<f32>,
    pub w3_w: Vec<f32>,
    pub w3_b: Vec<f32>,
}

impl RepRta {
    /// Builds a validated `RepRta` from row-major linear weights.
    pub fn new(
        dim: usize,
        hidden: usize,
        w12_w: Vec<f32>,
        w12_b: Vec<f32>,
        w3_w: Vec<f32>,
        w3_b: Vec<f32>,
    ) -> Result<Self, String> {
        let want12 = 2 * hidden * dim;
        if w12_w.len() != want12 || w12_b.len() != 2 * hidden {
            return Err(format!("reprta w12 shape mismatch for {dim}->{hidden}"));
        }
        if w3_w.len() != dim * hidden || w3_b.len() != dim {
            return Err(format!("reprta w3 shape mismatch for {hidden}->{dim}"));
        }
        Ok(Self {
            dim,
            hidden,
            w12_w,
            w12_b,
            w3_w,
            w3_b,
        })
    }

    /// Projects one normalized text embedding through `Residual(SwiGLUFFN)`.
    pub fn apply(&self, embed: &[f32]) -> Vec<f32> {
        assert_eq!(embed.len(), self.dim);
        let mut x12 = vec![0.0f32; 2 * self.hidden];
        for (o, slot) in x12.iter_mut().enumerate() {
            let row = &self.w12_w[o * self.dim..(o + 1) * self.dim];
            let dot: f32 = row.iter().zip(embed).map(|(&w, &x)| w * x).sum();
            *slot = dot + self.w12_b[o];
        }
        let (x1, x2) = x12.split_at(self.hidden);
        let gate: Vec<f32> = x1
            .iter()
            .zip(x2)
            .map(|(&a, &b)| (a / (1.0 + (-a).exp())) * b)
            .collect();
        let mut out = vec![0.0f32; self.dim];
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.w3_w[o * self.hidden..(o + 1) * self.hidden];
            let dot: f32 = row.iter().zip(&gate).map(|(&w, &g)| w * g).sum();
            *slot = embed[o] + dot + self.w3_b[o];
        }
        l2_norm(&mut out);
        out
    }
}
