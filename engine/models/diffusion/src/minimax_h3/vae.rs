//! MiniMax-H3's ViT video decoder: latent voxels in, pixel patches out.

use super::Affine;
use std::f32::consts::PI;
use tessera_models_core::keys::Keys;
use tessera_models_core::shared::{declare_parts, join, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Mask, Model, Norm, Role,
    Tensor, Vector, Weights,
};

/// Channels of one latent voxel.
const LATENT: DimName = DimName::named("Latent");
/// Pixel values one token expands to.
const PIXELS: DimName = DimName::named("Pixels");
/// Learned tokens appended after the voxels.
const REGISTERS: DimName = DimName::named("Registers");
/// Channels at the start of each head the RoPE turns.
const TURNED: DimName = DimName::named("Turned");
/// RoPE axes: time, height, width.
const AXES: usize = 3;

pub struct Config {
    pub latent: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub layers: u64,
    pub registers: u64,
    pub ffn_mult: u64,
    /// Fraction of each head the RoPE turns.
    pub rope_ratio: f32,
    pub theta: f32,
    pub eps: f32,
    /// Pixels a token spans in each spatial axis.
    pub patch: u64,
    /// Frames a token spans.
    pub patch_t: u64,
    pub out: u64,
    pub max_seqs: u64,
    /// The most latent voxels in one launch.
    pub max_rows: u64,
}

/// The product of the list at `key`.
fn product(k: &mut Keys, key: &str) -> u64 {
    k.need::<Vec<u64>>(&[key]).iter().product()
}

impl Config {
    /// The decoder `k` describes, with up to `max_rows` voxels.
    pub fn read(k: &mut Keys, max_seqs: u64, max_rows: u64) -> Self {
        let head_dim: u64 = k.need(&["decoder_attention_head_dim"]);
        let rope_ratio: f32 = k.need(&["decoder_rope_dim_ratio"]);
        let turned = (head_dim as f32 * rope_ratio) as u64;
        if !turned.is_multiple_of(2 * AXES as u64) {
            k.misfit(
                "decoder_rope_dim_ratio",
                "each axis turns whole frequency pairs",
            );
        }
        Self {
            latent: k.need(&["latent_channels"]),
            heads: k.need(&["decoder_num_attention_heads"]),
            head_dim,
            layers: k.need(&["decoder_num_layers"]),
            registers: k.need(&["decoder_num_register_tokens"]),
            ffn_mult: k.need(&["decoder_ffn_mult"]),
            rope_ratio,
            theta: k.need(&["decoder_rope_theta"]),
            eps: k.need(&["decoder_norm_eps"]),
            patch: product(k, "spatial_downsample_factors"),
            patch_t: product(k, "temporal_downsample_factors"),
            out: k.need(&["out_channels"]),
            max_seqs,
            max_rows,
        }
    }

    fn hidden(&self) -> u64 {
        self.heads * self.head_dim
    }

    /// Channels at the start of each head the RoPE turns.
    pub fn turned(&self) -> u64 {
        (self.head_dim as f32 * self.rope_ratio) as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(Seqs, self.max_seqs),
            Dim::bounded(Rows, self.max_rows),
            Dim::fixed(Hidden, self.hidden()),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim),
            Dim::fixed(Ffn, self.hidden() * self.ffn_mult),
            Dim::fixed(LATENT, self.latent),
            Dim::fixed(PIXELS, self.out * self.patch_t * self.patch * self.patch),
            Dim::fixed(REGISTERS, self.registers),
            Dim::fixed(TURNED, self.turned()),
        ]
    }

    /// Rows after the voxels: the registers and one zero token.
    fn suffix(&self) -> u64 {
        self.registers + 1
    }
}

#[derive(Weights)]
pub struct Attn {
    #[shape(Hidden, Hidden)]
    pub q: Affine,
    #[shape(Hidden, Hidden)]
    pub k: Affine,
    #[shape(Hidden, Hidden)]
    pub v: Affine,
    #[shape(Hidden, Hidden)]
    pub out: Affine,
}

#[derive(Weights)]
pub struct Ff {
    /// Value rows, then gate rows.
    #[shape(Hidden, Ffn * 2)]
    pub up: Affine,
    #[shape(Ffn, Hidden)]
    pub down: Affine,
}

/// Pre-norm attention and MLP, each scaled per channel.
#[derive(Weights)]
pub struct Block {
    #[shape(Hidden)]
    pub norm1: Norm,
    pub attn: Attn,
    #[shape(Hidden)]
    pub scale1: Vector,
    #[shape(Hidden)]
    pub norm2: Norm,
    pub ff: Ff,
    #[shape(Hidden)]
    pub scale2: Vector,
}

#[derive(Weights)]
pub struct Decoder {
    #[shape(LATENT, LATENT)]
    pub post_quant: Affine,
    #[shape(LATENT, Hidden)]
    pub proj_in: Affine,
    #[shape(REGISTERS, Hidden)]
    pub registers: Embed,
    #[shape(Hidden)]
    pub norm_weight: Vector,
    #[shape(Hidden)]
    pub norm_bias: Vector,
    #[shape(Hidden, PIXELS)]
    pub proj_out: Affine,
}

/// Every weight. Paths name the blocks `blocks.i`.
pub fn declare(m: &Model, c: &Config) -> (Decoder, Vec<Block>) {
    let w: Decoder = tessera_trace::declare(m);
    let mut path = Vec::new();
    let blocks = declare_parts(m, &mut path, "blocks", c.layers as usize, &[]);
    (w, blocks)
}

/// The graph's inputs.
pub struct Inputs {
    /// Latent voxels in frame, row, column order, `[Seqs, Rows, latent]`.
    pub latents: Tensor,
    /// Cosines of each row's angles, `[Seqs, Rows + registers + 1, turned]`.
    pub cos: Tensor,
    /// Sines of each row's angles.
    pub sin: Tensor,
}

fn inputs(m: &Model, c: &Config) -> Inputs {
    let rows: DimExpr = Rows + c.suffix();
    let table = || vec![Seqs.into(), rows.clone(), TURNED.into()];
    let ports = [
        port(
            Role::Tokens,
            vec![Seqs.into(), Rows.into(), LATENT.into()],
            DType::F32,
        ),
        port(Role::Keys, table(), DType::F32),
        port(Role::Keys, table(), DType::F32),
    ];
    let [latents, cos, sin] = m.entry(EntryKind::Forward, ports);
    Inputs { latents, cos, sin }
}

/// RoPE cosines then sines per row of a voxel grid.
pub fn rope_tables(c: &Config, [t, h, w]: [usize; 3]) -> [Vec<f32>; 2] {
    let freqs = c.turned() as usize / (2 * AXES);
    let inv: Vec<f32> = (0..freqs)
        .map(|k| c.theta.powf(-(k as f32) / freqs as f32))
        .collect();
    let centre = |i: usize, n: usize| 2.0 * ((i as f32 + 0.5) / n as f32) - 1.0;
    let mut angles = Vec::new();
    for i in 0..t * h * w + c.suffix() as usize {
        let at = (i < t * h * w).then(|| [i / (h * w), i / w % h, i % w]);
        let pos = [0, 1, 2].map(|a| at.map_or(0.0, |p| centre(p[a], [t, h, w][a])));
        let row: Vec<f32> = pos
            .iter()
            .flat_map(|p| inv.iter().map(move |f| 2.0 * PI * p * f))
            .collect();
        angles.extend(row.iter().chain(&row).copied());
    }
    [
        angles.iter().map(|a| a.cos()).collect(),
        angles.iter().map(|a| a.sin()).collect(),
    ]
}

/// Rotates leading head channels with the row tables.
fn turn(c: &Config, x: &Tensor, [cos, sin]: &[Tensor; 2]) -> Tensor {
    let n = c.turned();
    let head = x.slice(3, 0u64, n);
    let (first, second) = (head.slice(3, 0u64, n / 2), head.slice(3, n / 2, n / 2));
    let rotated = second.scale(-1.0).concat(&first);
    let turned = head.mul(cos).add(&rotated.mul(sin));
    turned.concat(&x.slice(3, n, c.head_dim - n))
}

/// One block over every row.
fn block(m: &Model, c: &Config, b: &Block, x: Tensor, tables: &[Tensor; 2]) -> Tensor {
    let rows: DimExpr = Rows + c.suffix();
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let n = x.rms_norm(&b.norm1, c.eps);
    let side = |w: &Affine| w.apply(&n).reshape(heads.clone());
    let turned = |w: &Affine| turn(c, &side(w).rms(c.eps), tables);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let qkv = [&turned(&b.attn.q), &turned(&b.attn.k), &side(&b.attn.v)];
    let out = m.attend(Mask::Bidirectional, scale, qkv, None);
    let flat = vec![Seqs.into(), rows, Hidden.into()];
    let a = b.attn.out.apply(&out.reshape(flat));
    let x = x.add(&a.mul_vector(&b.scale1));
    let both = b.ff.up.apply(&x.rms_norm(&b.norm2, c.eps));
    let gate = both.slice(2, Ffn, Ffn).act(Act::Silu);
    let f = b.ff.down.apply(&both.slice(2, 0u64, Ffn).mul(&gate));
    x.add(&f.mul_vector(&b.scale2))
}

/// Pixel patches per voxel, as channel, frame, row, column.
pub fn forward(m: &Model, c: &Config, (w, blocks): &(Decoder, Vec<Block>), x: &Inputs) -> Tensor {
    let voxels = w.proj_in.apply(&w.post_quant.apply(&x.latents));
    let registers = (w.registers.stored())
        .reshape(vec![1u64.into(), REGISTERS.into(), Hidden.into()])
        .expand(0, Seqs);
    let zero = registers.slice(1, 0u64, 1u64).scale(0.0);
    let mut rows = join(&join(&voxels, &registers), &zero);
    let shape = vec![Seqs.into(), Rows + c.suffix(), 1u64.into(), TURNED.into()];
    let tables = [&x.cos, &x.sin].map(|t| t.reshape(shape.clone()).expand(2, Heads));
    for b in blocks {
        rows = m.composite(Composite::Layer, || [block(m, c, b, rows, &tables)])[0].clone();
    }
    let n = rows.center().rms(c.eps);
    let normed = n.mul_vector(&w.norm_weight).add_vector(&w.norm_bias);
    w.proj_out.apply(&normed).slice(1, 0u64, Rows)
}

/// One forward entry: latent voxels and RoPE tables in.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let weights = declare(&m, c);
    let x = inputs(&m, c);
    let pixels = forward(&m, c, &weights, &x);
    m.finish([(Role::Logits, &pixels)])
}
