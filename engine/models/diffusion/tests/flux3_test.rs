//! FLUX.3's graph against a plain reference and the released size.

use std::collections::HashMap;
use tessera_interp::{Tensor, run};
use tessera_models_diffusion::flux2::{LATENT, TIME};
use tessera_models_diffusion::flux3::{Config, program, rope};
use tessera_testkit::{Noise, max_abs_diff, weights_with};
use tessera_trace::PathSeg;

const AXES: [u64; 4] = [4, 4, 4, 4];

fn config(hidden: u64, heads: u64, ffn: u64, [modes, single]: [u64; 2]) -> Config {
    Config {
        hidden,
        heads,
        ffn,
        text_dim: 6,
        text: 5,
        modes,
        single,
        theta: 10_000.0,
        axes: AXES,
        eps: 1e-6,
        max_seqs: 1,
        max_rows: 6,
        max_cond: 3,
    }
}

/// The released transformer holds 5,548,681,984 weights.
#[test]
fn released_size() {
    let c = Config {
        text_dim: 20480,
        axes: [32; 4],
        ..config(3072, 24, 9216, [5, 28])
    };
    let g = program(&c);
    let size = |_| None;
    let mut total = 0;
    for w in &g.weights {
        let dims = w.ty.shape.0.iter();
        total += dims
            .map(|e| e.poly(&g.dims).unwrap().eval(&size).unwrap())
            .product::<u64>();
    }
    assert_eq!(total, 5_548_681_984);
}

#[test]
fn rope_turns_pairs() {
    let [cos, sin] = rope(AXES, 10_000.0, &[[1.5, 0.0, 0.0, 0.0]]);
    let (fast, slow) = (1.5f64, 0.015f64);
    let want = [fast.cos(), fast.cos(), slow.cos(), slow.cos()];
    assert!(max_abs_diff(&cos[..4], &want.map(|v| v as f32)) < 1e-6);
    let want = [-fast.sin(), fast.sin(), -slow.sin(), slow.sin()];
    assert!(max_abs_diff(&sin[..4], &want.map(|v| v as f32)) < 1e-6);
    assert_eq!(cos.len(), 16);
}

type Mat = Vec<Vec<f32>>;

struct Ref<'a> {
    w: HashMap<String, Tensor>,
    c: &'a Config,
    ids: &'a [[f32; 4]],
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn map(x: &Mat, f: impl Fn(f32) -> f32) -> Mat {
    x.iter()
        .map(|r| r.iter().map(|&v| f(v)).collect())
        .collect()
}

fn zip(a: &Mat, b: &Mat, f: impl Fn(f32, f32) -> f32) -> Mat {
    let row = |(a, b): (&Vec<f32>, &Vec<f32>)| a.iter().zip(b).map(|(&a, &b)| f(a, b)).collect();
    a.iter().zip(b).map(row).collect()
}

/// `f` of each value and its three modulation values.
fn each(x: &Mat, by: &[Vec<f32>; 3], f: impl Fn(f32, [f32; 3]) -> f32) -> Mat {
    let row = |r: &Vec<f32>| {
        let at = |i: usize| f(r[i], [by[0][i], by[1][i], by[2][i]]);
        (0..r.len()).map(at).collect()
    };
    x.iter().map(row).collect()
}

impl Ref<'_> {
    /// `x` times the transpose of the stored `[out, in]` weight.
    fn lin(&self, x: &Mat, name: &str) -> Mat {
        let w = &self.w[name];
        let (out, inn) = (w.shape[0], w.shape[1]);
        assert_eq!(inn, x[0].len(), "{name}");
        let w = w.floats().unwrap();
        let dot = |r: &Vec<f32>, o: usize| (0..inn).map(|i| r[i] * w[o * inn + i]).sum();
        x.iter()
            .map(|r| (0..out).map(|o| dot(r, o)).collect())
            .collect()
    }

    fn rms(&self, x: &[f32], w: Option<&[f32]>) -> Vec<f32> {
        let k = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + self.c.eps).sqrt();
        (0..x.len())
            .map(|i| x[i] * k * w.map_or(1.0, |w| w[i]))
            .collect()
    }

    fn norm(&self, x: &Mat) -> Mat {
        let centered = |r: &Vec<f32>| {
            let mean = r.iter().sum::<f32>() / r.len() as f32;
            self.rms(&r.iter().map(|v| v - mean).collect::<Vec<_>>(), None)
        };
        x.iter().map(centered).collect()
    }

    /// The timestep embedding, activated.
    fn embed(&self, t: &Mat, name: &str) -> Mat {
        let h = map(&self.lin(t, &format!("{name}_in")), silu);
        self.lin(&h, &format!("{name}_out"))
    }

    /// Shift, scale and gate rows from the activated `t`.
    fn modulation(&self, t: &Mat, name: &str) -> [Vec<f32>; 3] {
        let all = self.lin(t, name).remove(0);
        let h = self.c.hidden as usize;
        [0, 1, 2].map(|i| all[i * h..(i + 1) * h].to_vec())
    }

    fn rotate(&self, row: &[f32], ids: &[f32; 4]) -> Vec<f32> {
        let mut out = row.to_vec();
        let mut at = 0;
        for (axis, &width) in self.c.axes.iter().enumerate() {
            for j in 0..width as usize / 2 {
                let turns = f64::from(self.c.theta).powf(-(2.0 * j as f64) / width as f64);
                let (s, c) = (f64::from(ids[axis]) * turns).sin_cos();
                let (a, b) = (row[at + 2 * j], row[at + 2 * j + 1]);
                out[at + 2 * j] = a * c as f32 - b * s as f32;
                out[at + 2 * j + 1] = a * s as f32 + b * c as f32;
            }
            at += width as usize;
        }
        out
    }

    /// Attention plus MLP on rows `n` at `ids`.
    fn parallel(&self, n: &Mat, ids: &[[f32; 4]], p: &str) -> Mat {
        let hd = (self.c.hidden / self.c.heads) as usize;
        let qk = |name: &str| -> Mat {
            let y = self.lin(n, &format!("{p}.{name}"));
            let norm = self.w[&format!("{p}.{name}_norm")].floats().unwrap();
            let row = |(r, id): (&Vec<f32>, &[f32; 4])| {
                let heads = r.chunks(hd).map(|h| self.rms(h, Some(norm)));
                heads.flat_map(|h| self.rotate(&h, id)).collect()
            };
            y.iter().zip(ids).map(row).collect()
        };
        let (q, k, v) = (qk("q"), qk("k"), self.lin(n, &format!("{p}.v")));
        let mut a = vec![vec![0.0; v[0].len()]; n.len()];
        for h in 0..self.c.heads as usize {
            let at = h * hd..(h + 1) * hd;
            for i in 0..n.len() {
                let dot = |j: usize| at.clone().map(|d| q[i][d] * k[j][d]).sum::<f32>();
                let s: Vec<f32> = (0..n.len()).map(|j| dot(j) / (hd as f32).sqrt()).collect();
                let e: Vec<f32> = s.iter().map(|v| v.exp()).collect();
                let sum: f32 = e.iter().sum();
                for d in at.clone() {
                    a[i][d] = (0..n.len()).map(|j| e[j] / sum * v[j][d]).sum();
                }
            }
        }
        let ffn = self.c.ffn as usize;
        let up = self.lin(n, &format!("{p}.ff_in"));
        let glu = up
            .iter()
            .map(|r| (0..ffn).map(|i| silu(r[i]) * r[ffn + i]).collect())
            .collect();
        let ff = self.lin(&glu, &format!("{p}.ff_out"));
        zip(&self.lin(&a, &format!("{p}.out")), &ff, |a, b| a + b)
    }

    fn modulate(&self, x: &Mat, m: &[Vec<f32>; 3]) -> Mat {
        each(&self.norm(x), m, |n, [shift, scale, _]| {
            n * (1.0 + scale) + shift
        })
    }

    fn gate(&self, x: &Mat, y: &Mat, m: &[Vec<f32>; 3]) -> Mat {
        zip(x, &each(y, m, |y, [_, _, gate]| y * gate), |x, y| x + y)
    }

    /// Velocity rows from text, image and cond inputs.
    fn forward(&self, input: [Mat; 3], time: [Mat; 3]) -> Mat {
        let target = self.embed(&time[2], "target");
        let t = |m: &Mat| map(&zip(&self.embed(m, "time"), &target, |a, b| a + b), silu);
        let (image_t, zero_t) = (t(&time[0]), t(&time[1]));
        let rows = [0..3, 3..7, 7..9];
        let names = ["text", "image", "cond"];
        let temb = [&zero_t, &image_t, &zero_t];
        let mut xs: Vec<Mat> = (0..3)
            .map(|i| self.lin(&input[i], &format!("{}_in", names[i])))
            .collect();
        for i in 0..3 {
            let (m, ids) = (
                self.modulation(temb[i], &format!("{}_early", names[i])),
                &self.ids[rows[i].clone()],
            );
            for b in 0..self.c.modes {
                let n = self.modulate(&xs[i], &m);
                let y = self.parallel(&n, ids, &format!("{}.{b}", names[i]));
                xs[i] = self.gate(&xs[i], &y, &m);
            }
        }
        let mods: Vec<_> = (0..3)
            .map(|i| self.modulation(temb[i], &format!("{}_single", names[i])))
            .collect();
        let mut x: Mat = xs.concat();
        for b in 0..self.c.single {
            let part = |i: usize| x[rows[i].clone()].to_vec();
            let n: Mat = (0..3)
                .flat_map(|i| self.modulate(&part(i), &mods[i]))
                .collect();
            let y = self.parallel(&n, self.ids, &format!("single.{b}"));
            x = (0..3)
                .flat_map(|i| self.gate(&part(i), &y[rows[i].clone()].to_vec(), &mods[i]))
                .collect();
        }
        let om = self.lin(&image_t, "out_mod").remove(0);
        let h = self.c.hidden as usize;
        let scale_shift = [om[..h].to_vec(), om[h..].to_vec(), vec![0.0; h]];
        let n = self.norm(&x[rows[1].clone()].to_vec());
        let out = each(&n, &scale_shift, |n, [scale, shift, _]| {
            n * scale + n + shift
        });
        self.lin(&out, "out")
    }
}

fn tensor(m: &Mat) -> Tensor {
    Tensor::f32(vec![1, m.len(), m[0].len()], m.concat())
}

/// The graph's velocity matches a direct computation.
#[test]
fn matches_reference() {
    let c = config(32, 2, 12, [2, 2]);
    let g = program(&c);
    let mut noise = Noise(7);
    let stored = weights_with(&g, &mut noise, |_| (0.0, 0.3));
    let names = g.weights.iter().map(|w| PathSeg::dotted(&w.path));
    let w = names.zip(stored.iter().cloned()).collect();
    let mut mat = |rows: usize, width: usize| -> Mat {
        (0..rows)
            .map(|_| (0..width).map(|_| noise.draw()).collect())
            .collect()
    };
    let input = [mat(3, 6), mat(4, LATENT as usize), mat(2, LATENT as usize)];
    let time = [
        mat(1, TIME as usize),
        mat(1, TIME as usize),
        mat(1, TIME as usize),
    ];
    let ids: Vec<[f32; 4]> = (0..9)
        .map(|i| {
            [
                i as f32 * 0.5,
                (i % 3) as f32 * 0.5,
                (i / 3) as f32,
                -(i as f32),
            ]
        })
        .collect();
    let want = Ref {
        w,
        c: &c,
        ids: &ids,
    }
    .forward(
        [input[0].clone(), input[1].clone(), input[2].clone()],
        time.clone(),
    );
    let [cos, sin] = rope(c.axes, c.theta, &ids);
    let width = (c.hidden / c.heads) as usize;
    let table = |v| Tensor::f32(vec![1, 9, width], v);
    let inputs = [
        tensor(&input[1]),
        tensor(&input[2]),
        tensor(&input[0]),
        Tensor::f32(vec![1, TIME as usize], time[0].concat()),
        Tensor::f32(vec![1, TIME as usize], time[1].concat()),
        Tensor::f32(vec![1, TIME as usize], time[2].concat()),
        table(cos),
        table(sin),
    ];
    let got = run(&g, &stored, 0, &inputs).unwrap();
    let diff = max_abs_diff(got[0].floats().unwrap(), &want.concat());
    assert!(diff < 1e-3, "velocity off by {diff:e}");
}
