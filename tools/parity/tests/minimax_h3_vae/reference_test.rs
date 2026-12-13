//! A tiny decoder against the checkpoint's reference code.

use super::config;
use std::f32::consts::PI;
use tessera_graph::{PathSeg, Weight, verify};
use tessera_interp::{Tensor, run};
use tessera_models::minimax_h3::vae::{Config, program, rope_tables};
use tessera_parity::plain::{Rows, Ws, gated, rotate_half, sdpa};
use tessera_testkit::{Noise, weights_with};

const TINY: &str = r#"{
  "out_channels": 2, "latent_channels": 4, "decoder_num_layers": 2,
  "spatial_downsample_factors": [2], "temporal_downsample_factors": [2],
  "decoder_num_attention_heads": 2, "decoder_attention_head_dim": 16,
  "decoder_num_register_tokens": 2, "decoder_ffn_mult": 2, "decoder_rope_theta": 100.0,
  "decoder_rope_dim_ratio": 0.75, "decoder_norm_eps": 1e-05
}"#;

/// Row `r` of the grid, or the origin.
fn position(r: usize, [t, h, w]: [usize; 3]) -> [f32; 3] {
    let at = [r / (h * w), r / w % h, r % w];
    let centre = |a: usize| 2.0 * ((at[a] as f32 + 0.5) / [t, h, w][a] as f32) - 1.0;
    if r < t * h * w {
        [0, 1, 2].map(centre)
    } else {
        [0.0; 3]
    }
}

/// Unnormalized-affine attention with RoPE on the leading channels.
fn attend(ws: &Ws, x: &[f32], name: &str, pos: &[[f32; 3]], c: &Config) -> Rows {
    let (h, d) = (c.heads as usize, c.head_dim as usize);
    let split = |what: &str, rope: bool| {
        let mut y = ws.lin(x, &format!("{name}.{what}"));
        for (i, head) in y.chunks_mut(d).enumerate().filter(|_| rope) {
            let ms = head.iter().map(|v| v * v).sum::<f32>() / d as f32;
            head.iter_mut().for_each(|v| *v /= (ms + c.eps).sqrt());
            let angle = |j: usize| {
                let (axis, k) = ((j % 6) / 2, (j % 6) % 2);
                2.0 * PI * pos[i / h][axis] * c.theta.powf(-(k as f32) / 2.0)
            };
            rotate_half(head, &(0..6).map(angle).collect::<Vec<_>>());
        }
        y
    };
    let (q, k, v) = (split("q", true), split("k", true), split("v", false));
    ws.lin(&sdpa(&q, &k, &v, [pos.len(), h, d]), &format!("{name}.out"))
}

/// The reference code, one row at a time.
fn reference(ws: &Ws, c: &Config, latents: &[f32], size: [usize; 3]) -> Rows {
    let dim = (c.heads * c.head_dim) as usize;
    let n: usize = size.iter().product();
    let mut x = ws.lin(&ws.lin(latents, "post_quant"), "proj_in");
    x.extend(ws.floats("registers"));
    x.extend(vec![0.0; dim]);
    let pos: Vec<[f32; 3]> = (0..n + 3).map(|r| position(r, size)).collect();
    let add = |x: &[f32], y: &[f32], scale: &str| -> Rows {
        let s = ws.floats(scale);
        (0..x.len()).map(|i| x[i] + y[i] * s[i % dim]).collect()
    };
    for b in 0..c.layers {
        let p = format!("blocks.{b}");
        let norm = |x: &[f32], which: &str| ws.norm(x, dim, &format!("{p}.{which}"), c.eps);
        let a = attend(ws, &norm(&x, "norm1"), &format!("{p}.attn"), &pos, c);
        x = add(&x, &a, &format!("{p}.scale1"));
        let both = ws.lin(&norm(&x, "norm2"), &format!("{p}.ff.up"));
        let mid = gated(&both, both.len() / (n + 3) / 2);
        x = add(
            &x,
            &ws.lin(&mid, &format!("{p}.ff.down")),
            &format!("{p}.scale2"),
        );
    }
    let (w, bias) = (ws.floats("norm_weight"), ws.floats("norm_bias"));
    let mut normed = Vec::new();
    for row in x.chunks(dim) {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / dim as f32;
        normed.extend((0..dim).map(|i| (row[i] - mean) / (var + c.eps).sqrt() * w[i] + bias[i]));
    }
    let pixels = ws.lin(&normed, "proj_out");
    pixels[..n * pixels.len() / (n + 3)].to_vec()
}

#[test]
fn tiny_matches_reference() {
    let size = [2, 2, 3];
    let n: usize = size.iter().product();
    let c = config(TINY, n as u64);
    let g = program(&c);
    verify(&g).unwrap();
    let scaled = |w: &Weight| match w.path.last() {
        Some(PathSeg::Field(f)) if f.contains("norm") || f.contains("scale") => (1.0, 0.3),
        _ => (0.0, 0.5),
    };
    let mut noise = Noise(11);
    let ws = weights_with(&g, &mut noise, scaled);
    let latents = noise.tensor(vec![1, n, c.latent as usize]);
    let rows = n + 1 + c.registers as usize;
    let [cos, sin] = rope_tables(&c, size).map(|t| Tensor::f32(vec![1, rows, 12], t));
    let got = run(&g, &ws, 0, &[latents.clone(), cos, sin]).unwrap();
    let want = reference(&Ws::new(&g, &ws), &c, latents.floats().unwrap(), size);
    let got = got[0].floats().unwrap();
    assert_eq!(got.len(), want.len());
    let worst = (got.iter().zip(&want))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(worst <= 1e-3 * scale.max(1.0), "{worst} against {scale}");
}
