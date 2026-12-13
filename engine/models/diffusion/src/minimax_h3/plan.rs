//! MiniMax-H3's request geometry: canvas, rows, positions, schedules and noise.

use std::f64::consts::PI;

/// The rate every video is made at.
const FPS: f64 = 24.0;
/// Audio latents each second spans.
const AUDIO_RATE: f64 = 40.0;
/// Rotary time of each latent frame in five.
const SPANS: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
/// Rotary units per span step.
const CLOCK: f64 = 5.0 / 3.0;
/// Scales the spatial rotary axes.
const GRID: f64 = 32.0;

/// The frames a request spans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clip {
    /// Pixel frames, `per * n + keep`.
    pub frames: usize,
    /// Latent `[frames, height, width]`.
    pub latent: [usize; 3],
    /// Audio latents each channel.
    pub audio: usize,
}

/// The canvas `[height, width]` for an aspect ratio.
pub fn canvas(
    aspect: [f64; 2],
    multiple: u64,
    short: u64,
    max_pixels: u64,
) -> Result<[u64; 2], String> {
    let ratio = aspect[0] / aspect[1];
    if !(aspect[0] > 0.0 && aspect[1] > 0.0 && (0.25..=4.0).contains(&ratio)) {
        return Err(format!("aspect ratios run from 1:4 to 4:1, got {ratio}"));
    }
    let short = short as f64;
    let (mut w, mut h) = if ratio >= 1.0 {
        (short * ratio, short)
    } else {
        (short, short / ratio)
    };
    if w * h > max_pixels as f64 {
        let scale = (max_pixels as f64 / (w * h)).sqrt();
        (w, h) = (w * scale, h * scale);
    }
    let snap = |v: f64| ((v / multiple as f64).round_ties_even() as u64).max(1) * multiple;
    Ok([snap(h), snap(w)])
}

impl Clip {
    /// `frames` rounded up to `per * n + keep`.
    pub fn new(
        frames: usize,
        [per, keep]: [usize; 2],
        [height, width]: [usize; 2],
        ratio: usize,
    ) -> Self {
        let mut frames = frames.max(1);
        while frames % per != keep {
            frames += 1;
        }
        let audio = (frames as f64 / FPS * AUDIO_RATE).round_ties_even() as usize;
        Self {
            frames,
            latent: [
                (frames - keep) / per * keep + 2,
                height / ratio,
                width / ratio,
            ],
            audio,
        }
    }

    /// Latent rows after `[pt, ph, pw]` patches.
    pub fn video_rows(&self, [pt, ph, pw]: [usize; 3]) -> usize {
        let [t, h, w] = self.latent;
        t / pt * (h / ph) * (w / pw)
    }
}

/// `n` values from `start`, the end excluded.
fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / n as f64;
    (0..n).map(|i| i as f64 * step + start).collect()
}

/// One spatial rotary axis, centred and scaled.
fn axis(len: usize, patch: usize, area: f64) -> Vec<f64> {
    let ratio = len as f64 / area;
    let left = (1.0 - ratio) / 2.0;
    linspace(left, left + ratio, len / patch)
        .iter()
        .map(|v| v * GRID)
        .collect()
}

/// Each packed row's `(t, h, w)`: text, video, audio.
pub fn positions(
    text: usize,
    clip: &Clip,
    [_, ph, pw]: [usize; 3],
    channels: usize,
) -> Vec<[f32; 3]> {
    let [frames, h, w] = clip.latent;
    let area = ((h * w) as f64).sqrt();
    let (rows, cols) = (axis(h, ph, area), axis(w, pw, area));
    let mut out: Vec<[f64; 3]> = (0..text).map(|i| [i as f64, 0.0, 0.0]).collect();
    let mut elapsed = 0.0;
    for f in 0..frames {
        let clock = text as f64 + elapsed;
        out.extend(
            rows.iter()
                .flat_map(|&y| cols.iter().map(move |&x| [clock, y, x])),
        );
        elapsed += CLOCK * SPANS[f % SPANS.len()];
    }
    let ends = [cols[0], cols[cols.len() - 1]];
    for c in 0..channels {
        let x = ends[c.min(1)];
        out.extend((0..clip.audio).map(|i| [text as f64 + i as f64, 0.0, x]));
    }
    out.iter().map(|p| p.map(|v| v as f32)).collect()
}

/// The sinusoids of `t` the timestep embedder reads, cosines first.
pub fn sinusoids(t: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let step = -(10_000f64.ln() as f32);
    let at: Vec<f32> = (0..half)
        .map(|i| t * (step * i as f32 / half as f32).exp())
        .collect();
    at.iter()
        .map(|a| a.cos())
        .chain(at.iter().map(|a| a.sin()))
        .collect()
}

/// `n` values of `torch.linspace(1, 0, n)`.
fn ramp(n: usize) -> Vec<f32> {
    let step = -1.0 / (n - 1) as f32;
    (0..n)
        .map(|i| {
            if i < n / 2 {
                1.0 + step * i as f32
            } else {
                -step * (n - i - 1) as f32
            }
        })
        .collect()
}

/// Shifted sigmas from one to zero.
pub fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let mut out: Vec<f32> = ramp(steps)
        .iter()
        .map(|b| shift * b / (1.0 + (shift - 1.0) * b))
        .collect();
    out.dedup();
    out
}

/// One Euler step of `x` along `v`.
pub fn step(x: &mut [f32], v: &[f32], sigma: f32, next: f32) {
    let ratio = next / sigma;
    // The reference recovers sigma from the timestep.
    let at = 1.0 - (1.0 - sigma);
    for (x, v) in x.iter_mut().zip(v) {
        *x = ratio * *x + (1.0 - ratio) * (*x + at * v);
    }
}

/// Standard normal values from a seed, by Box-Muller.
pub fn normals(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut uniform = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| ((-2.0 * uniform().ln()).sqrt() * (2.0 * PI * uniform()).cos()) as f32)
        .collect()
}

/// Where each packed value sits in latents `[channels][t][h][w]`.
fn order(
    channels: usize,
    [t, h, w]: [usize; 3],
    [pt, ph, pw]: [usize; 3],
) -> impl Iterator<Item = usize> {
    let rows = (0..t / pt)
        .flat_map(move |a| (0..h / ph).flat_map(move |b| (0..w / pw).map(move |c| [a, b, c])));
    rows.flat_map(move |[a, b, d]| {
        (0..channels).flat_map(move |c| {
            let cells = (0..pt)
                .flat_map(move |i| (0..ph).flat_map(move |j| (0..pw).map(move |k| [i, j, k])));
            cells.map(move |[i, j, k]| ((c * t + a * pt + i) * h + b * ph + j) * w + d * pw + k)
        })
    })
}

/// Rows of `channels * patch` values from latents `[channels][t][h][w]`.
pub fn patchify(latents: &[f32], channels: usize, grid: [usize; 3], patch: [usize; 3]) -> Vec<f32> {
    order(channels, grid, patch).map(|i| latents[i]).collect()
}

/// The inverse of `patchify`.
pub fn unpatchify(rows: &[f32], channels: usize, grid: [usize; 3], patch: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0.0; rows.len()];
    for (i, v) in order(channels, grid, patch).zip(rows) {
        out[i] = *v;
    }
    out
}
