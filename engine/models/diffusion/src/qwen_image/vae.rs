//! Qwen-Image 2.1's one frame VAE decoder, latent tokens to RGBA.

use crate::vae::{Affine, At, TAPS, shape};
use serde_json::{Value, json};
use tessera_models_core::keys::Keys;
use tessera_models_core::shared::port;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, EntryKind, Graph, Mask, Model, Norm, Role, Tensor, Vector,
};

/// Zero-length rows stay finite.
const EPS: f32 = 1e-12;

pub struct Config {
    /// Latent rows and columns, one token each.
    pub grid: [u64; 2],
    /// Latent channels per token.
    pub latent: u64,
    /// Output channels: RGB and alpha.
    pub out: u64,
    /// Channels from the first block out, as the decoder runs.
    pub widths: Vec<u64>,
    /// Residual blocks per up block.
    pub depth: u64,
    /// Whether each upsampling block pairs frames, as the decoder runs.
    pub paired: Vec<bool>,
    /// The latents' mean and spread per channel.
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub max_seqs: u64,
}

impl Config {
    /// The decoder `k` describes, for `grid` tokens and `max_seqs` pictures.
    pub fn read(k: &mut Keys, grid: [u64; 2], max_seqs: u64) -> Self {
        k.fixed("attn_scales", json!([]));
        k.fixed("is_residual", json!(true));
        k.fixed("patch_size", Value::Null);
        let latent: u64 = k.need(&["z_dim"]);
        let base: u64 = k.need(&["decoder_base_dim"]);
        let mult: Vec<u64> = k.need(&["dim_mult"]);
        let (mean, std): (Vec<f32>, Vec<f32>) =
            (k.need(&["latents_mean"]), k.need(&["latents_std"]));
        let mut paired: Vec<bool> = k.need(&["temperal_downsample"]);
        paired.reverse();
        paired.push(false);
        if mult.is_empty() || paired.len() != mult.len() {
            k.misfit(
                "dim_mult",
                "each width after the first needs a temperal flag",
            );
        }
        if [mean.len(), std.len()] != [latent as usize; 2] {
            k.misfit("latents_mean", "a mean and spread for each latent channel");
        }
        let top = mult.last().copied().unwrap_or(0);
        let widths = std::iter::once(top).chain(mult.iter().rev().copied());
        Self {
            grid,
            latent,
            out: k.need(&["out_channels"]),
            widths: widths.map(|m| base * m).collect(),
            depth: k.need::<u64>(&["num_res_blocks"]) + 1,
            paired,
            mean,
            std,
            max_seqs,
        }
    }

    /// Tokens, then pixels, on a side at each level.
    pub fn sides(&self) -> Vec<[u64; 2]> {
        let levels = self.paired.len();
        let at = |i: usize| self.grid.map(|g| g << i);
        (0..levels).map(at).collect()
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![Dim::bounded(Seqs, self.max_seqs)]
    }
}

pub struct Resnet {
    pub norm1: Norm,
    pub conv1: Affine,
    pub norm2: Norm,
    pub conv2: Affine,
    pub shortcut: Option<Affine>,
}

/// One block of residuals, then the upsampling step.
pub struct Up {
    pub resnets: Vec<Resnet>,
    pub upsample: Option<Affine>,
}

pub struct Decoder {
    pub mean: Vector,
    pub std: Vector,
    pub post_quant: Affine,
    pub conv_in: Affine,
    pub mid: [Resnet; 2],
    pub attn_norm: Norm,
    pub qkv: Affine,
    pub proj: Affine,
    pub ups: Vec<Up>,
    pub norm_out: Norm,
    pub conv_out: Affine,
}

impl At<'_> {
    fn residual(&self, [cin, cout]: [u64; 2]) -> Resnet {
        let gain = |name: &str, width| self.sub(&[name]).leaf("gamma", &[width]);
        Resnet {
            norm1: gain("norm1", cin),
            conv1: self.conv("conv1", 3, [cin, cout]),
            norm2: gain("norm2", cout),
            conv2: self.conv("conv2", 3, [cout, cout]),
            shortcut: (cin != cout).then(|| self.conv("conv_shortcut", 1, [cin, cout])),
        }
    }
}

pub fn declare(m: &Model, c: &Config) -> Decoder {
    let root = At {
        m,
        path: Vec::new(),
    };
    let d = root.sub(&["decoder"]);
    let top = c.widths[0];
    let last = *c.widths.last().expect("widths");
    let mid = |j: &str| d.sub(&["mid_block", "resnets", j]).residual([top, top]);
    let a = d.sub(&["mid_block", "attentions", "0"]);
    let mut ups = Vec::new();
    for (i, w) in c.widths.windows(2).enumerate() {
        let up = d.sub(&["up_blocks", &i.to_string()]);
        let resnets = (0..c.depth)
            .map(|j| {
                let channels = [if j == 0 { w[0] } else { w[1] }, w[1]];
                up.sub(&["resnets", &j.to_string()]).residual(channels)
            })
            .collect();
        let by = up.sub(&["upsampler", "resample"]);
        let upsample = (i + 2 < c.widths.len()).then(|| by.conv("1", 3, [w[1], w[1]]));
        ups.push(Up { resnets, upsample });
    }
    Decoder {
        mean: root.leaf("mean", &[c.latent]),
        std: root.leaf("std", &[c.latent]),
        post_quant: root.conv("post_quant_conv", 1, [c.latent, c.latent]),
        conv_in: d.conv("conv_in", 3, [c.latent, top]),
        mid: [mid("0"), mid("1")],
        attn_norm: a.sub(&["norm"]).leaf("gamma", &[top]),
        qkv: a.conv("to_qkv", 1, [top, 3 * top]),
        proj: a.conv("proj", 1, [top, top]),
        ups,
        norm_out: d.sub(&["norm_out"]).leaf("gamma", &[last]),
        conv_out: d.conv("conv_out", 3, [last, c.out]),
    }
}

impl Resnet {
    fn apply(&self, x: &Tensor, ids: &Tensor, [pixels, cin, cout]: [u64; 3]) -> Tensor {
        let h = x.rms_norm(&self.norm1, EPS).act(Act::Silu);
        let h = self.conv1.conv(&h, ids, [pixels, cin]);
        let h = h.rms_norm(&self.norm2, EPS).act(Act::Silu);
        let h = self.conv2.conv(&h, ids, [pixels, cout]);
        let x = self.shortcut.as_ref().map_or(x.clone(), |s| s.apply(x));
        x.add(&h)
    }
}

/// Each pixel twice as wide and twice as tall.
fn upsample(x: &Tensor, [h, w]: [u64; 2], width: u64) -> Tensor {
    let cells = x.reshape(shape(&[h, 1, w, 1, width]));
    let wide = cells.expand(2, 2u64).expand(4, 2u64);
    wide.reshape(shape(&[4 * h * w, width]))
}

fn spread(x: &Tensor, [h, w]: [u64; 2], [cin, cout]: [u64; 2], pair: bool) -> Tensor {
    let frames = if pair { 2 } else { 1 };
    let repeats = cout * frames * 4 / cin;
    let rep = x.reshape(shape(&[h * w, cin, 1])).expand(3, repeats);
    let cells = rep.reshape(shape(&[h * w, cout, frames, 4]));
    let kept = if pair {
        cells.slice(3, 1u64, 1u64)
    } else {
        cells
    };
    let blocks = kept
        .reshape(shape(&[h * w, cout, 4]))
        .permute(&[0, 1, 3, 2]);
    blocks
        .reshape(shape(&[h, w, 2, 2, cout]))
        .permute(&[0, 1, 3, 2, 4, 5])
}

/// `wide` plus the shortcut of `x`, as rows of pixels.
fn shortcut(wide: &Tensor, x: &Tensor, [h, w]: [u64; 2], io: [u64; 2], pair: bool) -> Tensor {
    let blocks = wide.reshape(shape(&[h, 2, w, 2, io[1]]));
    let sum = blocks.add(&spread(x, [h, w], io, pair));
    sum.reshape(shape(&[4 * h * w, io[1]]))
}

/// One head over every pixel, with a residual.
fn attend(m: &Model, c: &Config, d: &Decoder, x: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
    let h = x.rms_norm(&d.attn_norm, EPS);
    let qkv = d.qkv.apply(&h);
    let scale = 1.0 / (width as f32).sqrt();
    let o = if c.max_seqs == 1 {
        let flat = |i: u64| {
            qkv.slice(2, i * width, width)
                .reshape(vec![Seqs * pixels, width.into()])
        };
        let probs = flat(0).matmul_rows(&flat(1)).scale(scale).softmax();
        probs
            .matmul_rows(&flat(2).permute(&[1, 0]))
            .reshape(shape(&[pixels, width]))
    } else {
        let head = |i: u64| {
            qkv.slice(2, i * width, width)
                .reshape(shape(&[pixels, 1, width]))
        };
        m.attend(
            Mask::Bidirectional,
            scale,
            [&head(0), &head(1), &head(2)],
            None,
        )
        .reshape(shape(&[pixels, width]))
    };
    x.add(&d.proj.apply(&o))
}

/// RGBA in `[-1, 1]` per pixel, `[Seqs, pixels, out]`.
pub fn forward(m: &Model, c: &Config, d: &Decoder, tokens: &Tensor, ids: &[Tensor]) -> Tensor {
    let sides = c.sides();
    let top = c.widths[0];
    let x = tokens.mul_vector(&d.std).add_vector(&d.mean);
    let [h, w] = sides[0];
    let x = d
        .conv_in
        .conv(&d.post_quant.apply(&x), &ids[0], [h * w, c.latent]);
    let [mut x] = m.composite(Composite::Layer, || {
        let x = d.mid[0].apply(&x, &ids[0], [h * w, top, top]);
        let x = attend(m, c, d, &x, [h * w, top]);
        [d.mid[1].apply(&x, &ids[0], [h * w, top, top])]
    });
    let mut level = 0;
    for (up, io) in d.ups.iter().zip(c.widths.windows(2)) {
        let (side, [cin, cout]) = (sides[level], [io[0], io[1]]);
        let [rows] = m.composite(Composite::Layer, || {
            let mut y = x.clone();
            for (j, r) in up.resnets.iter().enumerate() {
                let from = if j == 0 { cin } else { cout };
                y = r.apply(&y, &ids[level], [side[0] * side[1], from, cout]);
            }
            let Some(conv) = &up.upsample else {
                return [y];
            };
            let wide = conv.conv(
                &upsample(&y, side, cout),
                &ids[level + 1],
                [4 * side[0] * side[1], cout],
            );
            [shortcut(&wide, &x, side, [cin, cout], c.paired[level])]
        });
        x = rows;
        level += usize::from(up.upsample.is_some());
    }
    let [h, w] = sides[level];
    let last = *c.widths.last().expect("widths");
    let x = x.rms_norm(&d.norm_out, EPS).act(Act::Silu);
    let x = d.conv_out.conv(&x, &ids[level], [h * w, last]);
    x.min(1.0).max(-1.0)
}

/// One entry: latent tokens and neighbour lists in, RGBA out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let d = declare(&m, c);
    let tokens = port(
        Role::Tokens,
        shape(&[c.grid[0] * c.grid[1], c.latent]),
        DType::F32,
    );
    let mut ports = vec![tokens];
    for [h, w] in c.sides() {
        let ids = vec![(h * w).into(), TAPS.into()];
        ports.push(port(Role::Keys, ids, DType::U32));
    }
    let entry = m.entry_many(EntryKind::Forward, &ports);
    let rgba = forward(&m, c, &d, &entry[0], &entry[1..]);
    m.finish([(Role::Logits, &rgba)])
}
