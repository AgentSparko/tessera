//! FLUX.2's VAE decoder: transformer latents to RGB.

use serde_json::json;
use tessera_models_core::keys::Keys;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, EntryKind, Graph, Linear, Mask, Model, PathSeg, Role,
    Tensor, Vector, Weights,
};

/// Channels per transformer token: 32 latent channels in 2x2 patches.
pub const TOKEN: u64 = 128;
const LATENT: u64 = 32;
const GROUPS: u64 = 32;
const EPS: f32 = 1e-6;
/// Neighbours a 3x3 convolution reads.
pub const TAPS: u64 = 9;
/// Up blocks the graph builds.
const LEVELS: usize = 4;

pub struct Config {
    /// Transformer tokens `[height, width]`. The latent is twice that.
    pub grid: [u64; 2],
    /// Channels from the deepest block out, as the decoder runs.
    pub widths: Vec<u64>,
    /// Resnets per up block.
    pub depth: u64,
    /// The batch norm's floor under the variance.
    pub bn_eps: f32,
    pub max_seqs: u64,
}

impl Config {
    /// The decoder `k` describes, for `[height, width]` tokens.
    pub fn read(k: &mut Keys, grid: [u64; 2], max_seqs: u64) -> Self {
        k.fixed("latent_channels", json!(LATENT));
        k.fixed("norm_num_groups", json!(GROUPS));
        k.fixed("patch_size", json!([2, 2]));
        k.fixed("act_fn", json!("silu"));
        k.fixed("out_channels", json!(3));
        k.fixed("mid_block_add_attention", json!(true));
        k.fixed("use_post_quant_conv", json!(true));
        let mut widths: Vec<u64> = k.need(&["block_out_channels"]);
        widths.reverse();
        if widths.len() != LEVELS || widths.iter().any(|w| !w.is_multiple_of(GROUPS)) {
            let why = format!("the graph takes {LEVELS} widths, each split in {GROUPS} groups");
            k.misfit("block_out_channels", why);
        }
        let types: Vec<String> = k.need(&["up_block_types"]);
        if types.len() != widths.len() || types.iter().any(|t| t != "UpDecoderBlock2D") {
            k.misfit(
                "up_block_types",
                "the graph takes one UpDecoderBlock2D per width",
            );
        }
        let layers: u64 = k.need(&["layers_per_block"]);
        Self {
            grid,
            widths,
            depth: layers + 1,
            bn_eps: k.need(&["batch_norm_eps"]),
            max_seqs,
        }
    }

    /// Pixels a side per transformer token.
    pub fn scale(&self) -> u64 {
        2 << (self.widths.len() - 1)
    }

    /// `[height, width]` pixels at each level, the latent first.
    pub fn sides(&self) -> Vec<[u64; 2]> {
        (0..self.widths.len() as u32)
            .map(|i| self.grid.map(|g| (2 * g) << i))
            .collect()
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![Dim::bounded(Seqs, self.max_seqs)]
    }
}

/// A matrix and its bias. 3x3 kernels read 9 pixels.
pub struct Affine {
    pub weight: Linear,
    pub bias: Vector,
}

pub struct GroupNorm {
    pub weight: Vector,
    pub bias: Vector,
}

pub struct Resnet<N = GroupNorm> {
    pub norm1: N,
    pub conv1: Affine,
    pub norm2: N,
    pub conv2: Affine,
    pub shortcut: Option<Affine>,
}

pub struct Attention {
    pub norm: GroupNorm,
    pub q: Affine,
    pub k: Affine,
    pub v: Affine,
    pub out: Affine,
}

pub struct Up {
    pub resnets: Vec<Resnet>,
    pub upsample: Option<Affine>,
}

pub struct Decoder {
    /// The latents' mean and spread per token channel.
    pub mean: Vector,
    pub std: Vector,
    pub post_quant: Affine,
    pub conv_in: Affine,
    pub mid: [Resnet; 2],
    pub attention: Attention,
    pub ups: Vec<Up>,
    pub norm_out: GroupNorm,
    pub conv_out: Affine,
}

/// Declares weights under one path, with diffusers' names.
pub(crate) struct At<'a> {
    pub(crate) m: &'a Model,
    pub(crate) path: Vec<PathSeg>,
}

impl At<'_> {
    pub(crate) fn sub(&self, parts: &[&str]) -> Self {
        let mut path = self.path.clone();
        for p in parts {
            path.push(match p.parse::<u32>() {
                Ok(i) => PathSeg::Index(i),
                Err(_) => PathSeg::Field((*p).into()),
            });
        }
        At { m: self.m, path }
    }

    pub(crate) fn leaf<W: Weights>(&self, name: &str, shape: &[u64]) -> W {
        let shape: Vec<DimExpr> = shape.iter().map(|&n| n.into()).collect();
        W::declare(self.m, &mut self.sub(&[name]).path, &shape)
    }

    /// A convolution `k` wide from `cin` to `cout` channels.
    pub(crate) fn conv(&self, name: &str, k: u64, [cin, cout]: [u64; 2]) -> Affine {
        let at = self.sub(&[name]);
        Affine {
            weight: at.leaf("weight", &[cin * k * k, cout]),
            bias: at.leaf("bias", &[cout]),
        }
    }

    fn norm(&self, name: &str, width: u64) -> GroupNorm {
        let at = self.sub(&[name]);
        GroupNorm {
            weight: at.leaf("weight", &[width]),
            bias: at.leaf("bias", &[width]),
        }
    }

    fn resnet(&self, [cin, cout]: [u64; 2]) -> Resnet {
        Resnet {
            norm1: self.norm("norm1", cin),
            conv1: self.conv("conv1", 3, [cin, cout]),
            norm2: self.norm("norm2", cout),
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
    let bn = root.sub(&["bn"]);
    let a = d.sub(&["mid_block", "attentions", "0"]);
    let dense = |name: &str| a.conv(name, 1, [top, top]);
    let mut ups = Vec::new();
    let mut cin = top;
    for (i, &cout) in c.widths.iter().enumerate() {
        let up = d.sub(&["up_blocks", &i.to_string()]);
        let resnets = (0..c.depth)
            .map(|j| {
                let channels = [if j == 0 { cin } else { cout }, cout];
                up.sub(&["resnets", &j.to_string()]).resnet(channels)
            })
            .collect();
        let last = i + 1 == c.widths.len();
        let upsample = (!last).then(|| up.sub(&["upsamplers", "0"]).conv("conv", 3, [cout, cout]));
        ups.push(Up { resnets, upsample });
        cin = cout;
    }
    let mid = |j: &str| d.sub(&["mid_block", "resnets", j]).resnet([top, top]);
    Decoder {
        mean: bn.leaf("running_mean", &[TOKEN]),
        std: bn.leaf("std", &[TOKEN]),
        post_quant: root.conv("post_quant_conv", 1, [LATENT, LATENT]),
        conv_in: d.conv("conv_in", 3, [LATENT, top]),
        mid: [mid("0"), mid("1")],
        attention: Attention {
            norm: a.norm("group_norm", top),
            q: dense("to_q"),
            k: dense("to_k"),
            v: dense("to_v"),
            out: a.sub(&["to_out"]).conv("0", 1, [top, top]),
        },
        ups,
        norm_out: d.norm("conv_norm_out", *c.widths.last().expect("widths")),
        conv_out: d.conv("conv_out", 3, [*c.widths.last().expect("widths"), 3]),
    }
}

pub(crate) fn shape(dims: &[u64]) -> Vec<DimExpr> {
    std::iter::once(Seqs.into())
        .chain(dims.iter().map(|&n| n.into()))
        .collect()
}

impl Affine {
    pub(crate) fn apply(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.weight).add_vector(&self.bias)
    }

    /// A 3x3 convolution: gather neighbours, then multiply.
    pub(crate) fn conv(&self, x: &Tensor, ids: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
        let near = x.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
        self.apply(&near.reshape(shape(&[pixels, TAPS * width])))
    }
}

impl GroupNorm {
    fn apply(&self, x: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
        let per = width / GROUPS;
        let split = x
            .reshape(shape(&[pixels, GROUPS, per]))
            .permute(&[0, 2, 1, 3]);
        let rows = split
            .reshape(shape(&[GROUPS, pixels * per]))
            .center()
            .rms(EPS);
        let back = rows
            .reshape(shape(&[GROUPS, pixels, per]))
            .permute(&[0, 2, 1, 3]);
        let x = back.reshape(shape(&[pixels, width]));
        x.mul_vector(&self.weight).add_vector(&self.bias)
    }
}

impl<N> Resnet<N> {
    pub(crate) fn apply_with(
        &self,
        x: &Tensor,
        ids: &Tensor,
        [pixels, cin, cout]: [u64; 3],
        norm: impl Fn(&N, &Tensor, [u64; 2]) -> Tensor,
    ) -> Tensor {
        let h = norm(&self.norm1, x, [pixels, cin]).act(Act::Silu);
        let h = self.conv1.conv(&h, ids, [pixels, cin]);
        let h = norm(&self.norm2, &h, [pixels, cout]).act(Act::Silu);
        let h = self.conv2.conv(&h, ids, [pixels, cout]);
        let x = self.shortcut.as_ref().map_or(x.clone(), |s| s.apply(x));
        x.add(&h)
    }
}

impl Resnet {
    fn apply(&self, x: &Tensor, ids: &Tensor, dims: [u64; 3]) -> Tensor {
        self.apply_with(x, ids, dims, GroupNorm::apply)
    }
}

impl Attention {
    /// One head over every pixel.
    fn apply(&self, m: &Model, x: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
        let h = self.norm.apply(x, [pixels, width]);
        let head = |a: &Affine| a.apply(&h).reshape(shape(&[pixels, 1, width]));
        let scale = 1.0 / (width as f32).sqrt();
        let o = m.attend(
            Mask::Bidirectional,
            scale,
            [&head(&self.q), &head(&self.k), &head(&self.v)],
            None,
        );
        x.add(&self.out.apply(&o.reshape(shape(&[pixels, width]))))
    }
}

/// Each pixel twice as wide and twice as tall.
fn upsample(x: &Tensor, [h, w, width]: [u64; 3]) -> Tensor {
    let cells = x.reshape(shape(&[h, 1, w, 1, width]));
    let wide = cells.expand(2, 2u64).expand(4, 2u64);
    wide.reshape(shape(&[4 * h * w, width]))
}

/// Tokens to latent pixels, twice as many on each axis.
fn unpatchify(x: &Tensor, [h, w]: [u64; 2]) -> Tensor {
    let cells = x
        .reshape(shape(&[h, w, LATENT, 2, 2]))
        .permute(&[0, 1, 2, 4, 5, 3]);
    let rows = cells.permute(&[0, 1, 3, 2, 4, 5]);
    rows.reshape(shape(&[4 * h * w, LATENT]))
}

/// RGB in `[-1, 1]` per pixel.
pub fn forward(m: &Model, c: &Config, d: &Decoder, tokens: &Tensor, ids: &[Tensor]) -> Tensor {
    let sides = c.sides();
    let x = tokens.mul_vector(&d.std).add_vector(&d.mean);
    let x = d.post_quant.apply(&unpatchify(&x, c.grid));
    let (mut size, mut level) = (sides[0], 0);
    let pixels = |s: [u64; 2]| s[0] * s[1];
    let top = c.widths[0];
    let x = d.conv_in.conv(&x, &ids[0], [pixels(size), LATENT]);
    let [mut x] = m.composite(Composite::Layer, || {
        let x = d.mid[0].apply(&x, &ids[0], [pixels(size), top, top]);
        let x = d.attention.apply(m, &x, [pixels(size), top]);
        [d.mid[1].apply(&x, &ids[0], [pixels(size), top, top])]
    });
    let mut cin = top;
    for (up, &cout) in d.ups.iter().zip(&c.widths) {
        [x] = m.composite(Composite::Layer, || {
            for (j, r) in up.resnets.iter().enumerate() {
                let from = if j == 0 { cin } else { cout };
                x = r.apply(&x, &ids[level], [pixels(size), from, cout]);
            }
            if let Some(conv) = &up.upsample {
                x = upsample(&x, [size[0], size[1], cout]);
                (size, level) = (size.map(|s| s * 2), level + 1);
                x = conv.conv(&x, &ids[level], [pixels(size), cout]);
            }
            [x]
        });
        cin = cout;
    }
    let x = d.norm_out.apply(&x, [pixels(size), cin]).act(Act::Silu);
    d.conv_out.conv(&x, &ids[level], [pixels(size), cin])
}

/// One entry: tokens and neighbour lists in, RGB out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let d = declare(&m, c);
    let mut ports = vec![tessera_models_core::shared::port(
        Role::Tokens,
        shape(&[c.grid[0] * c.grid[1], TOKEN]),
        DType::F32,
    )];
    for [h, w] in c.sides() {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    let entry: [Tensor; LEVELS + 1] =
        m.entry(EntryKind::Forward, ports.try_into().expect("four levels"));
    let rgb = forward(&m, c, &d, &entry[0], &entry[1..]);
    m.finish([(Role::Logits, &rgb)])
}

fn edge_pixel(slot: &mut [u32; 9], r: isize, c: isize, [h, w]: [isize; 2], pad: u32) {
    let mut k = 0;
    for dr in -1..=1 {
        let rr = r + dr;
        let row_ok = (0..h).contains(&rr);
        let row_base = rr * w;
        for dc in -1..=1 {
            let cc = c + dc;
            slot[k] = if row_ok && (0..w).contains(&cc) {
                (row_base + cc) as u32
            } else {
                pad
            };
            k += 1;
        }
    }
}

/// Each pixel's 3x3 neighbours, row-major. Past the edge reads zero.
pub fn neighbours([h, w]: [usize; 2]) -> Vec<u32> {
    let total = h * w;
    if total == 0 {
        return Vec::new();
    }
    let pad = total as u32;
    let mut ids = vec![0u32; total * TAPS as usize];
    let slots = ids.as_chunks_mut::<9>().0;
    let dims = [h as isize, w as isize];
    if h < 3 || w < 3 {
        for r in 0..h {
            for c in 0..w {
                edge_pixel(&mut slots[r * w + c], r as isize, c as isize, dims, pad);
            }
        }
        return ids;
    }
    for c in 0..w {
        edge_pixel(&mut slots[c], 0, c as isize, dims, pad);
        edge_pixel(
            &mut slots[(h - 1) * w + c],
            dims[0] - 1,
            c as isize,
            dims,
            pad,
        );
    }
    let w_u32 = w as u32;
    for r in 1..h - 1 {
        let row_slots = &mut slots[r * w..(r + 1) * w];
        edge_pixel(&mut row_slots[0], r as isize, 0, dims, pad);
        edge_pixel(&mut row_slots[w - 1], r as isize, dims[1] - 1, dims, pad);
        let mid_base = (r as u32) * w_u32;
        let (prev_base, next_base) = (mid_base - w_u32, mid_base + w_u32);
        for (idx, slot) in row_slots[1..w - 1].iter_mut().enumerate() {
            let c = (idx + 1) as u32;
            let (p, m, n) = (prev_base + c, mid_base + c, next_base + c);
            *slot = [p - 1, p, p + 1, m - 1, m, m + 1, n - 1, n, n + 1];
        }
    }
    ids
}
