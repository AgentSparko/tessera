//! Rectangular FLUX.2 / FLUX.3 VAE transpose-equivariance and neighbour tests.

use tessera_interp::{Tensor, run};
use tessera_models_diffusion::vae::{Config, TAPS, TOKEN, neighbours, program};
use tessera_testkit::{Noise, max_abs_diff, weights_with};

fn flip_patch(src: &[f32], dst: &mut [f32]) {
    for ch in 0..32 {
        for (py, px) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            dst[(ch * 2 + px) * 2 + py] = src[(ch * 2 + py) * 2 + px];
        }
    }
}

fn flip_weight(name: &str, t: &Tensor) -> Tensor {
    let (f, s) = (t.floats().unwrap(), &t.shape);
    if matches!(name, "bn.running_mean" | "bn.std") {
        let mut out = vec![0.0; f.len()];
        flip_patch(f, &mut out);
        return Tensor::f32(s.clone(), out);
    }
    let skip = ["post_quant", "shortcut", "to_"]
        .iter()
        .any(|k| name.contains(k));
    if s.len() != 2 || !name.ends_with(".weight") || skip {
        return t.clone();
    }
    let (cout, cin, mut out) = (s[0], s[1] / 9, vec![0.0; f.len()]);
    for o in 0..cout {
        for (r, c) in (0..3).flat_map(|r| (0..3).map(move |c| (r, c))) {
            let (a, b) = ((o * 9 + r * 3 + c) * cin, (o * 9 + c * 3 + r) * cin);
            out[b..b + cin].copy_from_slice(&f[a..a + cin]);
        }
    }
    Tensor::f32(s.clone(), out)
}

#[test]
fn rectangular_neighbours() {
    for [h, w] in [[0, 0], [1, 5], [5, 1], [2, 4], [4, 2], [3, 5], [5, 3]] {
        let mut want = Vec::with_capacity(h * w * 9);
        for (r, c) in (0..h as isize).flat_map(|r| (0..w as isize).map(move |c| (r, c))) {
            for (dr, dc) in (-1..=1).flat_map(|dr| (-1..=1).map(move |dc| (dr, dc))) {
                let (rr, cc) = (r + dr, c + dc);
                let ok = (0..h as isize).contains(&rr) && (0..w as isize).contains(&cc);
                want.push(if ok {
                    (rr * w as isize + cc) as u32
                } else {
                    (h * w) as u32
                });
            }
        }
        assert_eq!(neighbours([h, w]), want, "{h}x{w}");
    }
}

/// Rectangular `[h, w]` decode is transpose-equivariant to `[w, h]`.
#[test]
fn rectangular_transpose_equivariance() {
    let (h, w) = (2usize, 3usize);
    let mk = |g| Config {
        grid: g,
        widths: vec![32; 4],
        depth: 1,
        bn_eps: 1e-4,
        max_seqs: 1,
    };
    let (c1, c2) = (mk([h as u64, w as u64]), mk([w as u64, h as u64]));
    let (g1, g2) = (program(&c1), program(&c2));
    let w1 = weights_with(&g1, &mut Noise(77), |_| (0.0, 0.05));
    let w2: Vec<_> = g1
        .weights
        .iter()
        .zip(&w1)
        .map(|(m, t)| flip_weight(&tessera_trace::PathSeg::dotted(&m.path), t))
        .collect();
    let mut rng = Noise(99);
    let x1: Vec<f32> = (0..h * w * TOKEN as usize)
        .map(|_| rng.draw() * 0.5)
        .collect();
    let mut x2 = vec![0.0; x1.len()];
    for (ty, tx) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
        flip_patch(
            &x1[(ty * w + tx) * 128..][..128],
            &mut x2[(tx * h + ty) * 128..][..128],
        );
    }
    let eval = |c: &Config, g: &tessera_trace::Graph, ws: &[Tensor], x: Vec<f32>| {
        let [gh, gw] = c.grid.map(|v| v as usize);
        let mut ins = vec![Tensor::f32(vec![1, gh * gw, TOKEN as usize], x)];
        ins.extend(c.sides().into_iter().map(|s| {
            let [sh, sw] = s.map(|v| v as usize);
            Tensor::u32(vec![sh * sw, TAPS as usize], neighbours([sh, sw]))
        }));
        run(g, ws, 0, &ins)
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };
    let (y1, y2) = (eval(&c1, &g1, &w1, x1), eval(&c2, &g2, &w2, x2));
    let [oh, ow] = c1.sides().last().unwrap().map(|v| v as usize);
    assert_eq!((y1.len(), y2.len()), (oh * ow * 3, ow * oh * 3));
    let mut y1_t = vec![0.0; y1.len()];
    for (r, c) in (0..oh).flat_map(|r| (0..ow).map(move |c| (r, c))) {
        y1_t[(c * oh + r) * 3..][..3].copy_from_slice(&y1[(r * ow + c) * 3..][..3]);
    }
    assert!(max_abs_diff(&y2, &y1_t) < 2e-5);
}
