//! MiniMax-H3's BigVGAN audio decoder: latent frames in, samples out.

use tessera_models_core::keys::Keys;
use tessera_models_core::shared::{join, port};
use tessera_trace::DimName::Seqs;
use tessera_trace::{
    Act, DType, Dim, DimExpr, EntryKind, Graph, Linear, Model, PathSeg, Role, Shape, Tensor,
    TensorType, Vector,
};

/// Taps of the anti-aliasing filters.
const TAPS: u64 = 12;
/// Rate of the alias-free activations.
const RATIO: u64 = 2;
/// Taps in each filter phase.
const PHASE: u64 = TAPS / RATIO;
/// Rows the upsampler repeats at each end.
const REPEAT: u64 = TAPS / RATIO - 1;
/// Rows cropped from each end.
const CROP: u64 = REPEAT * RATIO + (TAPS - RATIO) / 2;
/// Far below any weight row's mean square.
const EPS: f32 = 1e-12;

pub struct Config {
    /// Channels of one latent frame.
    pub latent: u64,
    /// Channels the latent expands to.
    pub width: u64,
    /// Channels after the first convolution, halved at each upsampling.
    pub channels: u64,
    pub rates: Vec<u64>,
    pub kernels: Vec<u64>,
    /// Each parallel block's kernel and its dilations.
    pub blocks: Vec<(u64, Vec<u64>)>,
    /// Latent frames per sequence.
    pub frames: u64,
    pub max_seqs: u64,
}

impl Config {
    /// The decoder `k` describes, for `frames` latent frames.
    pub fn read(k: &mut Keys, max_seqs: u64, frames: u64) -> Self {
        let rates: Vec<u64> = k.need(&["decoder_rates"]);
        let kernels: Vec<u64> = k.need(&["decoder_kernel_sizes"]);
        let sizes: Vec<u64> = k.need(&["resblock_kernel_sizes"]);
        let dilations: Vec<Vec<u64>> = k.need(&["resblock_dilation_sizes"]);
        let channels: u64 = k.need(&["decoder_dim"]);
        let pairs = || kernels.iter().zip(&rates);
        if rates.len() != kernels.len()
            || pairs().any(|(&w, &r)| w < r || w > 2 * r || (w - r) % 2 == 1)
        {
            k.misfit(
                "decoder_kernel_sizes",
                "each transposed kernel spans one or two strides and crops evenly",
            );
        }
        if sizes.len() != dilations.len() || sizes.iter().any(|n| n % 2 == 0) {
            k.misfit(
                "resblock_kernel_sizes",
                "an odd kernel per dilation list, so convolutions keep their length",
            );
        }
        if !channels.is_multiple_of(1 << rates.len()) {
            k.misfit("decoder_dim", "every upsampling halves the channels");
        }
        Self {
            latent: k.need(&["latent_channels"]),
            width: k.need(&["latent_dim"]),
            channels,
            rates,
            kernels,
            blocks: sizes.into_iter().zip(dilations).collect(),
            frames,
            max_seqs,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![Dim::bounded(Seqs, self.max_seqs)]
    }

    /// Samples one latent frame spans.
    pub fn hop(&self) -> u64 {
        self.rates.iter().product()
    }
}

/// A weight declared under its checkpoint name.
fn weight(m: &Model, name: &str, dims: &[u64]) -> Tensor {
    let step = |p: &str| {
        p.parse()
            .map_or_else(|_| PathSeg::Field(p.into()), PathSeg::Index)
    };
    let path: Vec<PathSeg> = name.split('.').map(step).collect();
    let dims: Vec<DimExpr> = dims.iter().map(|&n| n.into()).collect();
    m.weight(&path, TensorType::new(Shape(dims), DType::F32))
}

/// `[Seqs, rows, width]`.
fn rows(rows: u64, width: u64) -> Vec<DimExpr> {
    vec![Seqs.into(), rows.into(), width.into()]
}

/// `rows` zero rows shaped like `x`'s.
fn zeros(x: &Tensor, rows: u64) -> Tensor {
    x.slice(1, 0u64, 1u64).scale(0.0).expand(1, rows)
}

/// `x` with end rows repeated, then zero rows.
fn pad(x: &Tensor, len: u64, edge: [u64; 2], zero: [u64; 2]) -> Tensor {
    let mut out = x.clone();
    if edge[0] > 0 {
        out = join(&x.slice(1, 0u64, 1u64).expand(1, edge[0]), &out);
    }
    if edge[1] > 0 {
        out = join(&out, &x.slice(1, len - 1, 1u64).expand(1, edge[1]));
    }
    if zero[0] > 0 {
        out = join(&zeros(x, zero[0]), &out);
    }
    if zero[1] > 0 {
        out = join(&out, &zeros(x, zero[1]));
    }
    out
}

/// A weight-normed convolution, folded in the graph.
struct Conv {
    v: Linear,
    g: Vector,
    bias: Option<Vector>,
    inn: u64,
    taps: u64,
}

impl Conv {
    /// `name.weight_v` stored `[out, in, taps]` and `name.weight_g` `[out]`.
    fn declare(m: &Model, name: &str, [inn, out, taps]: [u64; 3], bias: bool) -> Self {
        let n = inn * taps;
        let unit = weight(m, &format!("{name}.weight_v"), &[out, n]).rms(EPS);
        let g = weight(m, &format!("{name}.weight_g"), &[out]);
        Self {
            v: Linear::of(unit),
            // `rms` leaves rows `sqrt(n)` long.
            g: Vector::of(g.scale(1.0 / (n as f32).sqrt())),
            bias: bias.then(|| Vector::of(weight(m, &format!("{name}.bias"), &[out]))),
            inn,
            taps,
        }
    }

    /// `x` of `len` rows, zero padded to keep its length.
    fn apply(&self, x: &Tensor, len: u64, dilation: u64) -> Tensor {
        let reach = dilation * (self.taps - 1);
        let padded = pad(x, len, [0, 0], [reach / 2, reach / 2]);
        let shifted = |j: u64| {
            let at = vec![Seqs.into(), len.into(), self.inn.into(), 1u64.into()];
            padded.slice(1, j * dilation, len).reshape(at)
        };
        // Taps vary fastest within each channel of `weight_v`.
        let mut cols = shifted(0);
        for j in 1..self.taps {
            cols = cols.concat(&shifted(j));
        }
        let y = (cols
            .reshape(rows(len, self.inn * self.taps))
            .matmul(&self.v))
        .mul_vector(&self.g);
        match &self.bias {
            Some(b) => y.add_vector(b),
            None => y,
        }
    }
}

/// A weight-normed transposed convolution of at most two strides.
struct Up {
    /// `[2 * rate * out, in]`: taps by phase, then output channel.
    v: Linear,
    g: Vector,
    bias: Vector,
    rate: u64,
    out: u64,
    crop: u64,
}

impl Up {
    /// `name.weight_v` stored `[in, out, kernel]` and `name.weight_g` `[in]`.
    fn declare(m: &Model, name: &str, [inn, out, kernel, rate]: [u64; 4]) -> Self {
        let n = out * kernel;
        let unit = weight(m, &format!("{name}.weight_v"), &[inn, n]).rms(EPS);
        let g = weight(m, &format!("{name}.weight_g"), &[inn]);
        let mut taps = unit.reshape(vec![inn.into(), out.into(), kernel.into()]);
        for _ in kernel..2 * rate {
            taps = taps.concat(&taps.slice(2, 0u64, 1u64).scale(0.0));
        }
        let by_tap = taps.permute(&[2, 1, 0]);
        Self {
            v: Linear::of(by_tap.reshape(vec![(2 * rate * out).into(), inn.into()])),
            g: Vector::of(g.scale(1.0 / (n as f32).sqrt())),
            bias: Vector::of(weight(m, &format!("{name}.bias"), &[out])),
            rate,
            out,
            crop: (kernel - rate) / 2,
        }
    }

    /// `x` of `len` rows, as `len * rate` rows.
    fn apply(&self, x: &Tensor, len: u64) -> Tensor {
        let (rate, out) = (self.rate, self.out);
        let both = x.mul_vector(&self.g).matmul(&self.v);
        let both = both.reshape(vec![
            Seqs.into(),
            len.into(),
            2u64.into(),
            (rate * out).into(),
        ]);
        let phase = |q: u64| both.slice(2, q, 1u64).reshape(rows(len, rate * out));
        // Phase `q` lands `q` input rows later.
        let (near, far) = (phase(0), phase(1));
        let gap = zeros(&near, 1);
        let whole = join(&near, &gap).add(&join(&gap, &far));
        let whole = whole.reshape(rows((len + 1) * rate, out));
        whole.slice(1, self.crop, len * rate).add_vector(&self.bias)
    }
}

/// The even or odd taps of a filter, `[1, PHASE]`.
fn phase(filter: &Tensor, odd: u64) -> Tensor {
    let pairs = filter.reshape(vec![PHASE.into(), RATIO.into()]);
    pairs.slice(1, odd, 1u64).permute(&[1, 0])
}

/// Each channel swept by `taps`.
fn sweep(x: &Tensor, taps: &Tensor, channels: u64) -> Tensor {
    x.conv_dynamic(&taps.expand(0, channels), 1)
}

/// Alias-free `SnakeBeta`: up, add `sin(a x)^2 / b`, down.
struct Snake {
    alpha: Vector,
    inverse_beta: Vector,
    up: Tensor,
    down: Tensor,
    channels: u64,
}

impl Snake {
    fn declare(m: &Model, name: &str, channels: u64) -> Self {
        let alpha = weight(m, &format!("{name}.act.alpha"), &[channels]);
        let beta = weight(m, &format!("{name}.act.beta"), &[channels]);
        Self {
            alpha: Vector::of(alpha.act(Act::Exp)),
            inverse_beta: Vector::of(beta.scale(-1.0).act(Act::Exp)),
            up: weight(m, &format!("{name}.upsample.filter"), &[TAPS]),
            down: weight(m, &format!("{name}.downsample.lowpass.filter"), &[TAPS]),
            channels,
        }
    }

    /// Twice the rows: each filter phase swept over padding.
    fn upsample(&self, x: &Tensor, len: u64) -> Tensor {
        let c = self.channels;
        let padded = pad(x, len, [REPEAT, REPEAT], [0, REPEAT]);
        // Symmetric filter: a phase reversed is the other phase.
        let [even, odd] = [0, 1].map(|s| sweep(&padded, &phase(&self.up, s), c));
        let rows_in = len + 3 * REPEAT;
        let both = odd.concat(&even).reshape(rows(RATIO * rows_in, c));
        both.scale(RATIO as f32).slice(1, CROP, RATIO * len)
    }

    /// Half the rows: every other filtered row.
    fn downsample(&self, x: &Tensor, len: u64) -> Tensor {
        let c = self.channels;
        let padded = pad(x, len, [PHASE - 1, PHASE], [0, 1]);
        let phases = padded.reshape(rows((len + TAPS) / RATIO, RATIO * c));
        let [even, odd] = [0, c].map(|at| phases.slice(2, at, c));
        let swept = |part: &Tensor, s| {
            sweep(part, &phase(&self.down, s), c).slice(1, PHASE - 1, len / RATIO)
        };
        swept(&even, 0).add(&swept(&odd, 1))
    }

    fn apply(&self, x: &Tensor, len: u64) -> Tensor {
        let up = self.upsample(x, len);
        let wave = up.mul_vector(&self.alpha).sin();
        let shaped = up.add(&wave.mul(&wave).mul_vector(&self.inverse_beta));
        self.downsample(&shaped, RATIO * len)
    }
}

/// A dilated and a plain convolution per dilation.
fn amp(
    m: &Model,
    name: &str,
    channels: u64,
    (kernel, dilations): &(u64, Vec<u64>),
    x: &Tensor,
    len: u64,
) -> Tensor {
    let mut x = x.clone();
    for (i, &d) in dilations.iter().enumerate() {
        let conv = |set: &str, i| {
            Conv::declare(
                m,
                &format!("{name}.{set}.{i}"),
                [channels, channels, *kernel],
                true,
            )
        };
        let snake = |at: usize| Snake::declare(m, &format!("{name}.activations.{at}"), channels);
        let y = conv("convs1", i).apply(&snake(2 * i).apply(&x, len), len, d);
        let y = conv("convs2", i).apply(&snake(2 * i + 1).apply(&y, len), len, 1);
        x = y.add(&x);
    }
    x
}

/// `[Seqs, frames, latent]` in, `[Seqs, frames * hop, 1]` out.
fn forward(m: &Model, c: &Config, latents: &Tensor) -> Tensor {
    let proj = Linear::of(weight(m, "dec_in_proj", &[c.width, c.latent]));
    let x =
        latents
            .matmul(&proj)
            .add_vector(&Vector::of(weight(m, "dec_in_proj.bias", &[c.width])));
    let first = Conv::declare(m, "decoder.conv_pre", [c.width, c.channels, 7], true);
    let (mut x, mut len) = (first.apply(&x, c.frames, 1), c.frames);
    for (i, (&rate, &kernel)) in c.rates.iter().zip(&c.kernels).enumerate() {
        let (inn, out) = (c.channels >> i, c.channels >> (i + 1));
        x = Up::declare(m, &format!("decoder.ups.{i}.0"), [inn, out, kernel, rate]).apply(&x, len);
        len *= rate;
        let mut sum: Option<Tensor> = None;
        for (j, block) in c.blocks.iter().enumerate() {
            let name = format!("decoder.resblocks.{}", i * c.blocks.len() + j);
            let y = amp(m, &name, out, block, &x, len);
            sum = Some(sum.map_or(y.clone(), |s| s.add(&y)));
        }
        x = sum
            .expect("a block per kernel")
            .scale(1.0 / c.blocks.len() as f32);
    }
    let last = c.channels >> c.rates.len();
    let x = Snake::declare(m, "decoder.activation_post", last).apply(&x, len);
    let wave = Conv::declare(m, "decoder.conv_post", [last, 1, 7], false).apply(&x, len, 1);
    wave.min(1.0).max(-1.0)
}

/// One forward entry: latent frames in, samples out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let ports = [port(Role::Tokens, rows(c.frames, c.latent), DType::F32)];
    let [latents] = m.entry(EntryKind::Forward, ports);
    let wave = forward(&m, c, &latents);
    m.finish([(Role::Logits, &wave)])
}
