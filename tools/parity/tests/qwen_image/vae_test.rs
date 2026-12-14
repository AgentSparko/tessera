//! The VAE against its formulas, then on devices.

use std::collections::HashMap;
use tessera_graph::{Graph, PathSeg, Weight};
use tessera_interp::{Tensor, run};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, View, lower};
use tessera_models::keys::{Keys, Offered};
use tessera_models::qwen_image::vae::{Config, program};
use tessera_parity::loaded;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights_with};
use tessera_trace::DimName::Seqs;

fn vae(mult: &str, flags: &str) -> String {
    format!(
        r#"{{"attn_scales": [], "decoder_base_dim": 2, "dim_mult": {mult},
  "is_residual": true, "latents_mean": [0.5, -0.25, 1.0, 0.0], "latents_std": [2.0, 1.5, 1.0, 3.0],
  "num_res_blocks": 1, "out_channels": 4, "patch_size": null, "temperal_downsample": {flags},
  "z_dim": 4}}"#
    )
}
const GRID: [usize; 2] = [2, 3];

fn config(mult: &str, flags: &str) -> Config {
    let offers = [Offered::parse("config.json", &vae(mult, flags)).unwrap()];
    let mut k = Keys::new(&offers);
    let c = Config::read(&mut k, GRID.map(|g| g as u64), 1);
    k.finish().unwrap();
    c
}

/// Each pixel's 3x3 neighbours, the pad row past the edge.
fn neighbours([h, w]: [usize; 2]) -> Tensor {
    let mut ids = Vec::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            for (dy, dx) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dy, dx))) {
                let (r, c) = (y + dy, x + dx);
                let inside = (0..h as isize).contains(&r) && (0..w as isize).contains(&c);
                ids.push(if inside {
                    (r * w as isize + c) as u32
                } else {
                    (h * w) as u32
                });
            }
        }
    }
    Tensor::u32(vec![h * w, 9], ids)
}

struct Net<'a>(HashMap<String, &'a [f32]>);

impl Net<'_> {
    fn get(&self, name: &str) -> &[f32] {
        self.0[name]
    }

    /// A `k` wide zero padded convolution, kernels `[out, tap, in]`.
    fn conv(&self, x: &[f32], [h, w]: [usize; 2], at: &str, k: usize) -> Vec<f32> {
        let (kernel, bias) = (
            self.get(&format!("{at}.weight")),
            self.get(&format!("{at}.bias")),
        );
        let (cout, cin) = (bias.len(), x.len() / (h * w));
        let reach = (k / 2) as isize;
        let mut out = Vec::new();
        for y in 0..h as isize {
            for xx in 0..w as isize {
                for o in 0..cout {
                    let mut sum = bias[o];
                    for (t, (dy, dx)) in (-reach..=reach)
                        .flat_map(|dy| (-reach..=reach).map(move |dx| (dy, dx)))
                        .enumerate()
                    {
                        let (r, c) = (y + dy, xx + dx);
                        if !(0..h as isize).contains(&r) || !(0..w as isize).contains(&c) {
                            continue;
                        }
                        let from = (r as usize * w + c as usize) * cin;
                        for i in 0..cin {
                            sum += kernel[(o * k * k + t) * cin + i] * x[from + i];
                        }
                    }
                    out.push(sum);
                }
            }
        }
        out
    }

    fn rms(&self, x: &[f32], at: &str) -> Vec<f32> {
        let gain = self.get(&format!("{at}.gamma"));
        let row = |r: &[f32]| {
            let scale = (r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32 + 1e-12).sqrt();
            r.iter()
                .zip(gain)
                .map(|(v, g)| v / scale * g)
                .collect::<Vec<_>>()
        };
        x.chunks(gain.len()).flat_map(row).collect()
    }

    fn residual(&self, x: &[f32], grid: [usize; 2], at: &str) -> Vec<f32> {
        let silu = |v: Vec<f32>| v.iter().map(|a| a / (1.0 + (-a).exp())).collect::<Vec<_>>();
        let h = silu(self.rms(x, &format!("{at}.norm1")));
        let h = self.conv(&h, grid, &format!("{at}.conv1"), 3);
        let h = silu(self.rms(&h, &format!("{at}.norm2")));
        let h = self.conv(&h, grid, &format!("{at}.conv2"), 3);
        let short = format!("{at}.conv_shortcut.weight");
        let x = if self.0.contains_key(&short) {
            self.conv(x, grid, &format!("{at}.conv_shortcut"), 1)
        } else {
            x.to_vec()
        };
        x.iter().zip(h).map(|(a, b)| a + b).collect()
    }

    fn attention(&self, x: &[f32], at: &str, width: usize) -> Vec<f32> {
        let rows = x.len() / width;
        let qkv = self.conv(
            &self.rms(x, &format!("{at}.norm")),
            [rows, 1],
            &format!("{at}.to_qkv"),
            1,
        );
        let part = |i: usize, r: usize| &qkv[r * 3 * width + i * width..][..width];
        let mut out = Vec::new();
        for q in 0..rows {
            let dot = |r: usize| {
                part(0, q)
                    .iter()
                    .zip(part(1, r))
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            };
            let score: Vec<f32> = (0..rows).map(|r| dot(r) / (width as f32).sqrt()).collect();
            let top = score.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<f32> = score.iter().map(|s| (s - top).exp()).collect();
            let sum: f32 = p.iter().sum();
            out.extend(
                (0..width).map(|d| (0..rows).map(|r| p[r] / sum * part(2, r)[d]).sum::<f32>()),
            );
        }
        let out = self.conv(&out, [rows, 1], &format!("{at}.proj"), 1);
        x.iter().zip(out).map(|(a, b)| a + b).collect()
    }
}

/// The published shortcut: repeat channels, block, keep the last frame.
fn shortcut(x: &[f32], [h, w]: [usize; 2], [cin, cout]: [usize; 2], pair: bool) -> Vec<f32> {
    let frames = if pair { 2 } else { 1 };
    let repeats = cout * frames * 4 / cin;
    let mut out = Vec::new();
    for y in 0..2 * h {
        for xx in 0..2 * w {
            for o in 0..cout {
                let block = (frames - 1) * 4 + (y % 2) * 2 + xx % 2;
                let from = (y / 2 * w + xx / 2) * cin + (o * frames * 4 + block) / repeats;
                out.push(x[from]);
            }
        }
    }
    out
}

/// Each pixel as a 2x2 block.
fn double(x: &[f32], [h, w]: [usize; 2], c: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for y in 0..2 * h {
        for p in 0..2 * w {
            out.extend_from_slice(&x[(y / 2 * w + p / 2) * c..][..c]);
        }
    }
    out
}

fn decode(net: &Net, c: &Config, tokens: &[f32]) -> Vec<f32> {
    let z = c.latent as usize;
    let grid = GRID;
    let (std, mean) = (net.get("std"), net.get("mean"));
    let scaled = tokens
        .chunks(z)
        .flat_map(|t| (0..z).map(|i| t[i] * std[i] + mean[i]));
    let x = net.conv(&scaled.collect::<Vec<_>>(), grid, "post_quant_conv", 1);
    let mut x = net.conv(&x, grid, "decoder.conv_in", 3);
    let top = c.widths[0] as usize;
    x = net.residual(&x, grid, "decoder.mid_block.resnets.0");
    x = net.attention(&x, "decoder.mid_block.attentions.0", top);
    x = net.residual(&x, grid, "decoder.mid_block.resnets.1");
    let mut side = grid;
    for (i, io) in c.widths.windows(2).enumerate() {
        let at = format!("decoder.up_blocks.{i}");
        let before = x.clone();
        for j in 0..c.depth {
            x = net.residual(&x, side, &format!("{at}.resnets.{j}"));
        }
        if i + 2 < c.widths.len() {
            let wide = double(&x, side, io[1] as usize);
            side = side.map(|s| 2 * s);
            x = net.conv(&wide, side, &format!("{at}.upsampler.resample.1"), 3);
            let dup = shortcut(
                &before,
                side.map(|s| s / 2),
                [io[0] as usize, io[1] as usize],
                c.paired[i],
            );
            x = x.iter().zip(dup).map(|(a, b)| a + b).collect();
        }
    }
    let x = net.rms(&x, "decoder.norm_out");
    let x: Vec<f32> = x.iter().map(|a| a / (1.0 + (-a).exp())).collect();
    let y = net.conv(&x, side, "decoder.conv_out", 3);
    y.iter().map(|v| v.clamp(-1.0, 1.0)).collect()
}

fn faux(g: &Graph, noise: &mut Noise) -> Vec<Tensor> {
    let spread = |w: &Weight| match PathSeg::dotted(&w.path) {
        n if n.ends_with("gamma") => (1.0, 0.2),
        n if n.ends_with("bias") => (0.0, 0.1),
        _ => (0.0, 0.25),
    };
    weights_with(g, noise, spread)
}

/// The vae inputs: noise latents, then each level's neighbour lists.
fn inputs(c: &Config, noise: &mut Noise) -> Vec<Tensor> {
    let n = GRID[0] * GRID[1] * c.latent as usize;
    let tokens = (0..n).map(|_| noise.draw()).collect();
    let mut all = vec![Tensor::f32(
        vec![1, GRID[0] * GRID[1], c.latent as usize],
        tokens,
    )];
    all.extend(c.sides().iter().map(|s| neighbours(s.map(|n| n as usize))));
    all
}

const SHAPES: [(&str, &str); 4] = [
    ("[1]", "[]"),
    ("[1, 2]", "[false]"),
    ("[1, 2]", "[true]"),
    ("[1, 2, 4, 8]", "[false, true, true]"),
];

#[test]
fn vae_matches_published() {
    for (mult, flags) in SHAPES {
        matches_published(&config(mult, flags), (mult, flags));
    }
}

fn matches_published(c: &Config, label: (&str, &str)) {
    let g = program(c);
    let mut noise = Noise(3);
    let weights = faux(&g, &mut noise);
    let named = g.weights.iter().zip(&weights);
    let named = named.map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap()));
    let all: HashMap<String, &[f32]> = named.collect();
    let feeds = inputs(c, &mut noise);
    let got = run(&g, &weights, 0, &feeds).unwrap();
    let want = decode(&Net(all), c, feeds[0].floats().unwrap());
    let got = got[0].floats().unwrap();
    let flat = got.iter().filter(|v| v.abs() < 0.999).count();
    assert!(flat * 2 > got.len(), "{label:?} saturates");
    assert!(max_abs_diff(got, &want) < 1e-3, "{label:?}");
}

#[test]
fn vae_runs_on_devices() {
    let c = config(SHAPES[3].0, SHAPES[3].1);
    let g = program(&c);
    let mut noise = Noise(5);
    let weights = faux(&g, &mut noise);
    let feeds = inputs(&c, &mut noise);
    let want = run(&g, &weights, 0, &feeds).unwrap();
    let want = want[0].floats().unwrap();
    for settings in runs() {
        let device = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Seqs, 1)], &device).unwrap();
        let mut runner = loaded(plan, &g, &weights, &settings);
        let views: Vec<View> = feeds.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let got = got.floats().unwrap();
        assert!(cosine_f32(got, want) > 0.9999, "{}", runner.device());
    }
}
