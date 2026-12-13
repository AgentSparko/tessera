//! A tiny transformer against the checkpoint's reference code.

use super::config;
use tessera_graph::{Graph, PathSeg, Weight, verify};
use tessera_interp::{Tensor, run};
use tessera_models::minimax_h3::{Config, program, rope_tables};
use tessera_parity::plain::{Rows, Ws, gated, rotate_half, sdpa, silu};
use tessera_testkit::{Noise, weights_with};

const TINY: &str = r#"{
  "num_attention_heads": 2, "attention_head_dim": 16, "hidden_size": 8, "num_layers": 2,
  "num_refiner_layers": 1, "ffn_dim": 6, "in_channels": 1, "audio_in_channels": 3,
  "patch_size": [1, 2, 2], "text_dim": 5, "freq_dim": 256, "time_embed_hidden_dim": 6,
  "time_embed_dim": 4, "rope_freq_dim": 2, "rope_theta": 100.0, "norm_eps": 1e-05,
  "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05
}"#;

/// Unmasked attention, with RoPE when `pos` is given.
fn attend(ws: &Ws, x: &[f32], name: &str, pos: Option<&[[f32; 3]]>, c: &Config) -> Rows {
    let (h, d) = (c.heads as usize, c.head_dim as usize);
    let f = c.rope_freqs as usize;
    let split = |what: &str, normed: bool| {
        let mut y = ws.mat(x, &format!("{name}.{what}"));
        for (i, head) in y.chunks_mut(d).enumerate().filter(|_| normed) {
            head.copy_from_slice(&ws.norm(head, d, &format!("{name}.{what}_norm"), c.qk_eps));
            let Some(pos) = pos else { continue };
            let angle = |j: usize| pos[i / h][j / f] * c.theta.powf(-((j % f) as f32) / f as f32);
            rotate_half(head, &(0..3 * f).map(angle).collect::<Vec<_>>());
        }
        y
    };
    let (q, k, v) = (split("q", true), split("k", true), split("v", false));
    let out = sdpa(&q, &k, &v, [x.len() / c.hidden as usize, h, d]);
    ws.mat(&out, &format!("{name}.out"))
}

fn swiglu(ws: &Ws, x: &[f32], name: &str, c: &Config) -> Rows {
    let both = ws.mat(x, &format!("{name}.up"));
    ws.mat(&gated(&both, c.ffn as usize), &format!("{name}.down"))
}

fn sum(a: &[f32], b: &[f32]) -> Rows {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// The reference code, one row at a time.
fn reference(ws: &Ws, c: &Config, ins: &[Tensor], pos: &[[f32; 3]]) -> [Rows; 2] {
    let h = c.hidden as usize;
    let floats = |i: usize| ins[i].floats().unwrap();
    let (text, rows, audio) = (ins[2].shape[1], ins[0].shape[1], ins[1].shape[1]);
    let mut t = ws.lin(floats(3), "time_in");
    t.iter_mut().for_each(|v| *v = silu(*v));
    let t: Rows = ws.lin(&t, "time_out").into_iter().map(silu).collect();
    let mut x = ws.lin(floats(2), "text_in");
    for i in 0..c.refiner {
        let p = format!("refiner.{i}");
        let n = ws.norm(&x, h, &format!("{p}.norm1"), c.eps);
        x = sum(&x, &attend(ws, &n, &format!("{p}.attn"), None, c));
        let n = ws.norm(&x, h, &format!("{p}.norm2"), c.eps);
        x = sum(&x, &swiglu(ws, &n, &format!("{p}.ff"), c));
    }
    let mut x = ws.norm(&x, h, "refine_norm", c.out_eps);
    x.extend(ws.lin(floats(0), "video_in"));
    x.extend(ws.lin(floats(1), "audio_in"));
    // Modality tags: video 0, text 1, audio 2.
    let seg = |r: usize| (r >= text) as usize + (r >= text + rows) as usize;
    let tag = |r: usize| [1, 0, 2][seg(r)];
    let n = text + rows + audio;
    for b in 0..c.layers {
        let p = format!("blocks.{b}");
        let table = ws.lin(&t, &format!("{p}.adaln"));
        let param =
            |r: usize, i: usize, k: usize| table[seg(r) * 18 * h + (tag(r) * 6 + i) * h + k];
        let modulate = |x: &[f32], norm: &str, at: usize| {
            let y = ws.norm(x, h, &format!("{p}.{norm}"), c.eps);
            let cell =
                |i: usize| y[i] * (1.0 + param(i / h, at + 1, i % h)) + param(i / h, at, i % h);
            (0..n * h).map(cell).collect::<Rows>()
        };
        let gate = |x: &[f32], y: &[f32], at: usize| {
            (0..n * h)
                .map(|i| x[i] + param(i / h, at + 2, i % h) * y[i])
                .collect::<Rows>()
        };
        let a = attend(
            ws,
            &modulate(&x, "norm1", 0),
            &format!("{p}.attn"),
            Some(pos),
            c,
        );
        x = gate(&x, &a, 0);
        let f = swiglu(ws, &modulate(&x, "norm2", 3), &format!("{p}.ff"), c);
        x = gate(&x, &f, 3);
    }
    let out = ws.lin(&t, "out_mod");
    let head = |from: usize, count: usize, step: usize, name: &str| {
        let y = ws.norm(&x[from * h..(from + count) * h], h, "out_norm", c.out_eps);
        let row = &out[step * 2 * h..(step + 1) * 2 * h];
        let shifted: Rows = (0..count * h)
            .map(|i| y[i] * (1.0 + row[h + i % h]) + row[i % h])
            .collect();
        ws.lin(&shifted, name)
    };
    [
        head(text, rows, 1, "video_out"),
        head(text + rows, audio, 2, "audio_out"),
    ]
}

#[test]
fn tiny_matches_reference() {
    let c = config(TINY, 3, [4, 2]);
    let g = program(&c);
    verify(&g).unwrap();
    let norms = |w: &Weight| match w.path.last() {
        Some(PathSeg::Field(f)) if f.contains("norm") => (1.0, 0.3),
        _ => (0.0, 0.5),
    };
    let mut noise = Noise(7);
    let ws = weights_with(&g, &mut noise, norms);
    // The bounds, then fewer rows than the bounds.
    for (text, rows, audio) in [(3, 4, 2), (2, 3, 1)] {
        check(&c, &g, &ws, &mut noise, [text, rows, audio]);
    }
}

fn check(c: &Config, g: &Graph, ws: &[Tensor], noise: &mut Noise, [text, rows, audio]: [usize; 3]) {
    let mut inputs = vec![
        noise.tensor(vec![1, rows, c.patch as usize]),
        noise.tensor(vec![1, audio, c.audio_in as usize]),
        noise.tensor(vec![1, text, c.text_dim as usize]),
        noise.tensor(vec![1, 3, 256]),
    ];
    let at = |r: u32| {
        [
            (r % 3) as f32 * 0.7 + 0.25,
            r as f32 * 0.65,
            (r * 5 % 7) as f32 * 0.4,
        ]
    };
    let pos: Vec<[f32; 3]> = (0..(text + rows + audio) as u32).map(at).collect();
    let turned = c.turned() as usize;
    for table in rope_tables(c, &pos) {
        inputs.push(Tensor::f32(vec![1, pos.len(), turned], table));
    }
    let got = run(g, ws, 0, &inputs).unwrap();
    let want = reference(&Ws::new(g, ws), c, &inputs, &pos);
    for (got, want) in got.iter().zip(&want) {
        let got = got.floats().unwrap();
        assert_eq!(got.len(), want.len());
        let worst = (got.iter().zip(want))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let scale = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
        assert!(worst <= 1e-3 * scale.max(1.0), "{worst} against {scale}");
    }
}
