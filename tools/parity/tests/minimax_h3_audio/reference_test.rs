//! A tiny decoder against the reference code, sample by sample.

use super::config;
use tessera_graph::{PathSeg, Weight, verify};
use tessera_interp::{Tensor, run};
use tessera_models::minimax_h3::audio::{Config, program};
use tessera_parity::plain::Ws;
use tessera_testkit::{Noise, weights_with};

const TINY: &str = r#"{
  "latent_channels": 3, "latent_dim": 6, "decoder_dim": 16,
  "decoder_rates": [2, 3], "decoder_kernel_sizes": [4, 5],
  "resblock_kernel_sizes": [3, 5], "resblock_dilation_sizes": [[1, 2], [1, 3]]
}"#;

/// Channels of time series, `[channel][time]`.
type Sig = Vec<Vec<f32>>;

/// `weight_v` rows rescaled to the length `weight_g` gives.
fn norm(ws: &Ws, name: &str, rows: usize) -> Vec<f32> {
    let (v, g) = (
        ws.floats(&format!("{name}.weight_v")),
        ws.floats(&format!("{name}.weight_g")),
    );
    let inner = v.len() / rows;
    let mut w = Vec::new();
    for r in 0..rows {
        let row = &v[r * inner..(r + 1) * inner];
        let len = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        w.extend(row.iter().map(|x| x * g[r] / len));
    }
    w
}

/// `Conv1d` with zero padding.
fn conv(x: &Sig, ws: &Ws, name: &str, out: usize, dilation: usize, pad: usize) -> Sig {
    let w = norm(ws, name, out);
    // `conv_post` is the one convolution without a bias.
    let bias = (name != "decoder.conv_post").then(|| ws.floats(&format!("{name}.bias")));
    let taps = w.len() / (out * x.len());
    (0..out)
        .map(|o| {
            (0..x[0].len())
                .map(|t| {
                    let mut sum = bias.map_or(0.0, |b: &[f32]| b[o]);
                    for (i, row) in x.iter().enumerate() {
                        for j in 0..taps {
                            let at = (t + j * dilation)
                                .checked_sub(pad)
                                .filter(|&a| a < row.len());
                            sum += at.map_or(0.0, |a| row[a] * w[(o * x.len() + i) * taps + j]);
                        }
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

/// `ConvTranspose1d`: each sample adds a scaled kernel.
fn transposed(x: &Sig, ws: &Ws, name: &str, out: usize, stride: usize, pad: usize) -> Sig {
    let w = norm(ws, name, x.len());
    let taps = w.len() / (x.len() * out);
    let bias = ws.floats(&format!("{name}.bias"));
    let len = x[0].len();
    let mut full = vec![vec![0.0; (len - 1) * stride + taps]; out];
    for (i, row) in x.iter().enumerate() {
        for (t, v) in row.iter().enumerate() {
            for o in 0..out {
                for j in 0..taps {
                    full[o][t * stride + j] += v * w[(i * out + o) * taps + j];
                }
            }
        }
    }
    let crop = |row: &Vec<f32>, o: usize| {
        row[pad..pad + len * stride]
            .iter()
            .map(|v| v + bias[o])
            .collect()
    };
    full.iter()
        .enumerate()
        .map(|(o, row)| crop(row, o))
        .collect()
}

fn replicate(row: &[f32], left: usize, right: usize) -> Vec<f32> {
    let edge = |v: f32, n| std::iter::repeat_n(v, n);
    let mut out: Vec<f32> = edge(row[0], left).collect();
    out.extend(row);
    out.extend(edge(row[row.len() - 1], right));
    out
}

/// `SnakeBeta` between 2x resamplers, written out.
fn activation(x: &Sig, ws: &Ws, name: &str) -> Sig {
    let (alpha, beta) = (
        ws.floats(&format!("{name}.act.alpha")),
        ws.floats(&format!("{name}.act.beta")),
    );
    let (up, down) = (
        ws.floats(&format!("{name}.upsample.filter")),
        ws.floats(&format!("{name}.downsample.lowpass.filter")),
    );
    x.iter()
        .enumerate()
        .map(|(c, row)| {
            // Transposed depthwise filter, stride 2, on the edge padded row.
            let padded = replicate(row, 5, 5);
            let mut full = vec![0.0; (padded.len() - 1) * 2 + 12];
            for (t, v) in padded.iter().enumerate() {
                for (j, f) in up.iter().enumerate() {
                    full[t * 2 + j] += v * f;
                }
            }
            let len = row.len() * 2;
            let wide = &full[15..15 + len];
            let snake: Vec<f32> = (wide.iter())
                .map(|v| {
                    let v = 2.0 * v;
                    v + (alpha[c].exp() * v).sin().powi(2) / (beta[c].exp() + 1e-9)
                })
                .collect();
            let padded = replicate(&snake, 5, 6);
            (0..len / 2)
                .map(|i| (0..12).map(|k| down[k] * padded[2 * i + k]).sum())
                .collect()
        })
        .collect()
}

fn add(a: &Sig, b: &Sig) -> Sig {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect())
        .collect()
}

/// The reference code over `latents`, `[channel][frame]`.
fn reference(ws: &Ws, c: &Config, latents: &Sig) -> Vec<f32> {
    let width = c.width as usize;
    let (w, b) = (ws.floats("dec_in_proj"), ws.floats("dec_in_proj.bias"));
    let proj = |t: usize| -> Vec<f32> {
        (0..width)
            .map(|o| {
                b[o] + (0..latents.len())
                    .map(|i| w[o * latents.len() + i] * latents[i][t])
                    .sum::<f32>()
            })
            .collect()
    };
    let columns: Vec<Vec<f32>> = (0..latents[0].len()).map(proj).collect();
    let x: Sig = (0..width)
        .map(|ch| columns.iter().map(|col| col[ch]).collect())
        .collect();
    let mut x = conv(&x, ws, "decoder.conv_pre", c.channels as usize, 1, 3);
    for (i, (&rate, &kernel)) in c.rates.iter().zip(&c.kernels).enumerate() {
        let out = (c.channels >> (i + 1)) as usize;
        x = transposed(
            &x,
            ws,
            &format!("decoder.ups.{i}.0"),
            out,
            rate as usize,
            ((kernel - rate) / 2) as usize,
        );
        let mut sum: Option<Sig> = None;
        for (j, (kernel, dilations)) in c.blocks.iter().enumerate() {
            let name = format!("decoder.resblocks.{}", i * c.blocks.len() + j);
            let mut y = x.clone();
            for (d, &dilation) in dilations.iter().enumerate() {
                let (dilation, kernel) = (dilation as usize, *kernel as usize);
                let first = activation(&y, ws, &format!("{name}.activations.{}", 2 * d));
                let first = conv(
                    &first,
                    ws,
                    &format!("{name}.convs1.{d}"),
                    out,
                    dilation,
                    (kernel * dilation - dilation) / 2,
                );
                let second = activation(&first, ws, &format!("{name}.activations.{}", 2 * d + 1));
                let second = conv(
                    &second,
                    ws,
                    &format!("{name}.convs2.{d}"),
                    out,
                    1,
                    (kernel - 1) / 2,
                );
                y = add(&second, &y);
            }
            sum = Some(sum.map_or(y.clone(), |s| add(&s, &y)));
        }
        let blocks = c.blocks.len() as f32;
        x = sum
            .unwrap()
            .iter()
            .map(|r| r.iter().map(|v| v / blocks).collect())
            .collect();
    }
    let x = activation(&x, ws, "decoder.activation_post");
    let wave = conv(&x, ws, "decoder.conv_post", 1, 1, 3);
    wave[0].iter().map(|v| v.clamp(-1.0, 1.0)).collect()
}

#[test]
fn tiny_matches_reference() {
    let frames = 3;
    let c = config(TINY, frames);
    let g = program(&c);
    verify(&g).unwrap();
    let spread = |w: &Weight| match w.path.last() {
        Some(PathSeg::Field(f)) if f == "weight_g" => (1.0, 0.3),
        Some(PathSeg::Field(f)) if f == "filter" => (0.1, 0.2),
        Some(PathSeg::Field(f)) if f == "bias" || f == "alpha" || f == "beta" => (0.0, 0.5),
        _ => (0.0, 1.0),
    };
    let mut noise = Noise(7);
    let mut weights = weights_with(&g, &mut noise, spread);
    // The checkpoint's filters are symmetric Kaiser windows.
    for (w, t) in g.weights.iter().zip(&mut weights) {
        if matches!(w.path.last(), Some(PathSeg::Field(f)) if f == "filter") {
            let mut taps = t.floats().unwrap().to_vec();
            for i in 0..6 {
                taps[11 - i] = taps[i];
            }
            *t = Tensor::f32(t.shape.clone(), taps);
        }
    }
    let latents = noise.tensor(vec![1, frames as usize, c.latent as usize]);
    let got = run(&g, &weights, 0, std::slice::from_ref(&latents)).unwrap();
    let rows = latents.floats().unwrap();
    let by_channel: Sig = (0..c.latent as usize)
        .map(|ch| {
            (0..frames as usize)
                .map(|t| rows[t * c.latent as usize + ch])
                .collect()
        })
        .collect();
    let want = reference(&Ws::new(&g, &weights), &c, &by_channel);
    let got = got[0].floats().unwrap();
    assert_eq!(got.len(), want.len());
    let worst = (got.iter().zip(&want))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
    // Some clamped samples and some not, or this says little.
    assert!(
        want.iter().any(|v| v.abs() == 1.0) && want.iter().any(|v| v.abs() < 0.9),
        "{scale}"
    );
    assert!(worst <= 1e-4 * scale.max(1.0), "{worst} against {scale}");
}
