//! Plain float code that reference tests of traced graphs share.

use std::collections::HashMap;
use tessera_graph::{Graph, PathSeg};
use tessera_interp::Tensor;

/// Row-major floats.
pub type Rows = Vec<f32>;

/// A graph's weights by dotted path.
pub struct Ws<'a>(HashMap<String, &'a Tensor>);

impl<'a> Ws<'a> {
    pub fn new(g: &Graph, weights: &'a [Tensor]) -> Self {
        let named = g.weights.iter().zip(weights);
        Self(named.map(|(w, t)| (PathSeg::dotted(&w.path), t)).collect())
    }

    pub fn get(&self, name: &str) -> &Tensor {
        (self.0.get(name)).unwrap_or_else(|| panic!("no weight {name}"))
    }

    pub fn floats(&self, name: &str) -> &[f32] {
        self.get(name).floats().unwrap()
    }

    /// Rows of `x` through the matrix at `name`.
    pub fn mat(&self, x: &[f32], name: &str) -> Rows {
        self.dense(x, self.get(name), None)
    }

    /// As `mat`, with the matrix `name.lin` and bias `name.bias`.
    pub fn lin(&self, x: &[f32], name: &str) -> Rows {
        let bias = self
            .0
            .get(&format!("{name}.bias"))
            .map(|b| b.floats().unwrap());
        self.dense(x, self.get(&format!("{name}.lin")), bias)
    }

    fn dense(&self, x: &[f32], w: &Tensor, bias: Option<&[f32]>) -> Rows {
        let (n, k) = (w.shape[0], w.shape[1]);
        let w = w.floats().unwrap();
        let mut out = Vec::with_capacity(x.len() / k * n);
        for row in x.chunks(k) {
            for o in 0..n {
                let dot: f32 = (0..k).map(|i| row[i] * w[o * k + i]).sum();
                out.push(dot + bias.map_or(0.0, |b| b[o]));
            }
        }
        out
    }

    /// Root mean square norm of each row, gains at `name`.
    pub fn norm(&self, x: &[f32], width: usize, name: &str, eps: f32) -> Rows {
        let gain = self.floats(name);
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks(width) {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
            out.extend(row.iter().zip(gain).map(|(v, g)| v / (ms + eps).sqrt() * g));
        }
        out
    }
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Each row's first half times the silu of its second.
pub fn gated(x: &[f32], ffn: usize) -> Rows {
    let rows = x.chunks(2 * ffn);
    rows.flat_map(|r| (0..ffn).map(|i| r[i] * silu(r[ffn + i])))
        .collect()
}

/// Unmasked attention over `n` rows of `h` heads.
pub fn sdpa(q: &[f32], k: &[f32], v: &[f32], [n, h, d]: [usize; 3]) -> Rows {
    let mut out = vec![0.0; n * h * d];
    for head in 0..h {
        let at = |r: usize| (r * h + head) * d..(r * h + head + 1) * d;
        for i in 0..n {
            let score = |j: usize| {
                let dot: f32 = q[at(i)].iter().zip(&k[at(j)]).map(|(a, b)| a * b).sum();
                dot / (d as f32).sqrt()
            };
            let max = (0..n).map(score).fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = (0..n).map(|j| (score(j) - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            for (j, e) in exps.iter().enumerate() {
                for t in 0..d {
                    out[at(i).start + t] += e / total * v[at(j).start + t];
                }
            }
        }
    }
    out
}

/// Turns the first `2 * angles.len()` channels, `rotate_half` style.
pub fn rotate_half(head: &mut [f32], angles: &[f32]) {
    let half = angles.len();
    let old = head[..2 * half].to_vec();
    for (i, a) in angles.iter().enumerate() {
        let (sin, cos) = a.sin_cos();
        head[i] = old[i] * cos - old[half + i] * sin;
        head[half + i] = old[half + i] * cos + old[i] * sin;
    }
}
