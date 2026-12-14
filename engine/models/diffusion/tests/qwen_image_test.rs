//! Qwen-Image 2.1's graph against the published block-causal formulas.

use std::collections::HashMap;
use tessera_graph::PathSeg;
use tessera_interp::{Tensor, run};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_diffusion::qwen_image::{Config, LATENT, TIME, program};
use tessera_testkit::{Noise, max_abs_diff, weights_with};

const EPS: f32 = 1e-6;
const REAL: &str = r#"{"_class_name": "QwenImage21Transformer2DModel", "attention_head_dim": 128,
  "axes_dims_rope": [16, 56, 56], "context_in_dim": 4096, "in_channels": 64,
  "num_attention_heads": 32, "num_layers": 32, "out_channels": 64, "patch_size": 1,
  "mlp_ratio": 3, "eps": 1e-06, "causal_condition": true}"#;
const TINY: &str = r#"{"attention_head_dim": 8, "axes_dims_rope": [2, 2, 4],
  "context_in_dim": 12, "in_channels": 64, "num_attention_heads": 2, "num_layers": 2,
  "out_channels": 64, "patch_size": 1, "mlp_ratio": 3, "eps": 1e-06, "causal_condition": true}"#;
const AXES: [usize; 3] = [2, 2, 4];
const HEADS: usize = 2;
const HEAD: usize = 8;
const HID: usize = HEADS * HEAD;
const TEXT_DIM: usize = 12;
const TEXT: usize = 3;
const GRID: [usize; 2] = [2, 3];
const ROWS: usize = GRID[0] * GRID[1];

fn read(json: &str, text: u64, rows: u64) -> Config {
    let offers = [Offered::parse("config.json", json).unwrap()];
    let mut k = Keys::new(&offers);
    let c = Config::read(&mut k, 1, text, rows);
    k.finish().unwrap();
    c
}

#[test]
fn real_size_matches() {
    let g = program(&read(REAL, 8, 16));
    let size = |s: &tessera_graph::Shape| s.elements(&g.dims).unwrap().as_const().unwrap();
    let params: u64 = g.weights.iter().map(|w| size(&w.ty.shape)).sum();
    assert_eq!(params * 2, 14_230_249_472);
}

fn lin(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let dot = |r: &[f32], c: &[f32]| r.iter().zip(c).map(|(a, b)| a * b).sum::<f32>();
    let rows = x.chunks(k);
    rows.flat_map(|r| w.chunks(k).map(move |c| dot(r, c)))
        .collect()
}

fn norm(x: &[f32], d: usize, center: bool, gain: Option<&[f32]>) -> Vec<f32> {
    let mut out = Vec::new();
    for r in x.chunks(d) {
        let mean = if center {
            r.iter().sum::<f32>() / d as f32
        } else {
            0.0
        };
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let s = (var + EPS).sqrt().recip();
        out.extend(
            r.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) * s * gain.map_or(1.0, |g| g[i])),
        );
    }
    out
}

fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| v / (1.0 + (-v).exp())).collect()
}

fn rope(x: &mut [f32], pos: &[[f32; 3]]) {
    for (row, p) in x.chunks_mut(HID).zip(pos) {
        for head in row.chunks_mut(HEAD) {
            let mut at = 0;
            for (a, d) in AXES.into_iter().enumerate() {
                for j in 0..d / 2 {
                    let angle = p[a] * 1e4f32.powf(-((2 * j) as f32) / d as f32);
                    let (s, c) = angle.sin_cos();
                    let (x0, x1) = (head[at + 2 * j], head[at + 2 * j + 1]);
                    head[at + 2 * j] = x0 * c - x1 * s;
                    head[at + 2 * j + 1] = x0 * s + x1 * c;
                }
                at += d;
            }
        }
    }
}

/// Rows read earlier rows. Image rows read each other.
fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let n = q.len() / HID;
    let mut out = vec![0.0; n * HID];
    for h in 0..HEADS {
        fn at(m: &[f32], i: usize, h: usize) -> &[f32] {
            &m[i * HID + h * HEAD..][..HEAD]
        }
        for i in 0..n {
            let seen: Vec<usize> = (0..n)
                .filter(|&j| i >= j || (i >= TEXT && j >= TEXT))
                .collect();
            let dot = |j: usize| {
                at(q, i, h)
                    .iter()
                    .zip(at(k, j, h))
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            };
            let score: Vec<f32> = seen
                .iter()
                .map(|&j| dot(j) / (HEAD as f32).sqrt())
                .collect();
            let top = score.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<f32> = score.iter().map(|s| (s - top).exp()).collect();
            let sum: f32 = p.iter().sum();
            for (&j, p) in seen.iter().zip(&p) {
                for d in 0..HEAD {
                    out[i * HID + h * HEAD + d] += p / sum * at(v, j, h)[d];
                }
            }
        }
    }
    out
}

struct Run<'a>(HashMap<String, &'a [f32]>);

impl Run<'_> {
    /// One published block over the whole joint sequence.
    fn block(&self, l: usize, x: &mut [f32], modulation: &[Vec<f32>; 2], pos: &[[f32; 3]]) {
        let w = |n: &str| self.0[&format!("layers.{l}.{n}")];
        let rows = x.len() / HID;
        // Text rows modulate from t = 0, image rows from t.
        let part = |i: usize, gate: bool| -> Vec<f32> {
            let pick = |r: usize| &modulation[usize::from(r >= TEXT)][i * HID..][..HID];
            (0..rows)
                .flat_map(|r| pick(r).iter().map(|v| if gate { v.tanh() } else { *v }))
                .collect()
        };
        let apply = |x: &[f32], at: usize| -> Vec<f32> {
            let n = norm(x, HID, true, None);
            n.iter()
                .zip(part(at, false))
                .map(|(a, s)| a * (1.0 + s))
                .collect()
        };
        let h = apply(x, 0);
        let head_norm = |t: Vec<f32>, name: &str| norm(&t, HEAD, false, Some(w(name)));
        let mut q = head_norm(lin(&h, w("q"), HID), "q_norm");
        let mut k = head_norm(lin(&h, w("k"), HID), "k_norm");
        let v = lin(&h, w("v"), HID);
        rope(&mut q, pos);
        rope(&mut k, pos);
        let a = lin(&attention(&q, &k, &v), w("out"), HID);
        for ((x, a), g) in x.iter_mut().zip(a).zip(part(1, true)) {
            *x += g * a;
        }
        let h = apply(x, 2);
        let gate = silu(&lin(&h, w("gate"), HID));
        let inner: Vec<f32> = gate
            .iter()
            .zip(lin(&h, w("up"), HID))
            .map(|(a, b)| a * b)
            .collect();
        let ff = lin(&inner, w("down"), inner.len() / rows);
        for ((x, f), g) in x.iter_mut().zip(ff).zip(part(3, true)) {
            *x += g * f;
        }
    }
}

fn sinusoid(t: f32) -> Vec<f32> {
    let half = TIME as usize / 2;
    let args = (0..half).map(|i| 1000.0 * t * (-(1e4f32).ln() * i as f32 / half as f32).exp());
    let args: Vec<f32> = args.collect();
    args.iter()
        .map(|a| a.cos())
        .chain(args.iter().map(|a| a.sin()))
        .collect()
}

#[test]
fn tiny_block_causal() {
    // The bound exceeds the rows this launch sends.
    let g = program(&read(TINY, TEXT as u64 + 2, ROWS as u64));
    let mut noise = Noise(7);
    let spread = |w: &tessera_graph::Weight| match PathSeg::dotted(&w.path) {
        n if n.ends_with("_norm") && !n.starts_with("text") => (1.0, 0.2),
        n if n.starts_with("text_norm") => (0.0, 0.2),
        _ => (0.0, 0.3),
    };
    let weights = weights_with(&g, &mut noise, spread);
    let by_name = g.weights.iter().zip(&weights);
    let by_name = by_name.map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap()));
    let w = Run(by_name.collect());
    let image: Vec<f32> = (0..ROWS * LATENT as usize).map(|_| noise.draw()).collect();
    let text: Vec<f32> = (0..TEXT * TEXT_DIM).map(|_| noise.draw()).collect();
    let (time, zero) = (sinusoid(0.37), sinusoid(0.0));
    // Frame, then height and width on grids centered on zero.
    let mut pos: Vec<[f32; 3]> = (0..TEXT).map(|i| [i as f32; 3]).collect();
    let centered = |n: usize, i: usize| i as f32 - (n - n / 2) as f32;
    for r in 0..GRID[0] {
        for c in 0..GRID[1] {
            pos.push([TEXT as f32, centered(GRID[0], r), centered(GRID[1], c)]);
        }
    }
    let temb = |s: &[f32]| {
        lin(
            &silu(&lin(s, w.0["time_in"], TIME as usize)),
            w.0["time_out"],
            HID,
        )
    };
    let modulation = |s: &[f32]| lin(&silu(&temb(s)), w.0["modulation"], HID);
    let mods = [modulation(&zero), modulation(&time)];
    let gain: Vec<f32> = w.0["text_norm"].iter().map(|g| g + 1.0).collect();
    let t = lin(
        &norm(&text, TEXT_DIM, false, Some(&gain)),
        w.0["text_in"],
        TEXT_DIM,
    );
    let t: Vec<f32> = t
        .iter()
        .map(|v| 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh()))
        .collect();
    let mut x = lin(&t, w.0["text_out"], HID);
    x.extend(lin(&image, w.0["image_in"], LATENT as usize));
    for l in 0..2 {
        w.block(l, &mut x, &mods, &pos);
    }
    let scale = lin(&silu(&temb(&time)), w.0["out_mod"], HID);
    let n = norm(&x[TEXT * HID..], HID, true, None);
    let n: Vec<f32> = n
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + scale[i % HID]))
        .collect();
    let want = lin(&n, w.0["out"], HID);

    // Positions are unsigned here. A shared shift keeps every gap.
    let ids = |a: usize| {
        Tensor::u32(
            vec![1, pos.len()],
            pos.iter().map(|p| (p[a] + 4.0) as u32).collect(),
        )
    };
    let floats = |shape: Vec<usize>, v: Vec<f32>| Tensor::f32(shape, v);
    let inputs = [
        floats(vec![1, ROWS, LATENT as usize], image),
        floats(vec![1, TEXT, TEXT_DIM], text),
        floats(vec![1, TIME as usize], time),
        floats(vec![1, TIME as usize], zero),
        ids(0),
        ids(1),
        ids(2),
    ];
    let got = run(&g, &weights, 0, &inputs).unwrap();
    let got = got[0].floats().unwrap();
    assert!(
        want.iter().any(|v| v.abs() > 0.05),
        "the check sees nothing"
    );
    assert!(max_abs_diff(got, &want) < 1e-3);

    // Cached text-KV entry + image-step entry must match full forward.
    let txt_ids = |a: usize| {
        Tensor::u32(
            vec![1, TEXT],
            pos[..TEXT].iter().map(|p| (p[a] + 4.0) as u32).collect(),
        )
    };
    let img_ids = |a: usize| {
        Tensor::u32(
            vec![1, ROWS],
            pos[TEXT..].iter().map(|p| (p[a] + 4.0) as u32).collect(),
        )
    };
    let kv = run(
        &g,
        &weights,
        1,
        &[
            inputs[1].clone(),
            inputs[3].clone(),
            txt_ids(0),
            txt_ids(1),
            txt_ids(2),
        ],
    )
    .unwrap();
    let layers = kv.len() / 2;
    let pack = |part: &[Tensor]| -> Tensor {
        let mut flat = Vec::new();
        for t in part {
            flat.extend_from_slice(t.floats().unwrap());
        }
        Tensor::f32(vec![layers, 1, TEXT, HID], flat)
    };
    let (k_text, v_text) = (pack(&kv[..layers]), pack(&kv[layers..]));
    let cached = run(
        &g,
        &weights,
        2,
        &[
            img_ids(0),
            img_ids(1),
            img_ids(2),
            k_text,
            v_text,
            inputs[0].clone(),
            inputs[2].clone(),
        ],
    )
    .unwrap();
    assert!(max_abs_diff(cached[0].floats().unwrap(), got) < 1e-5);
}
