//! Plain and routed products, by spec.

use crate::graphs::{Finish, linear_then, neighbours, routed, with_bf16_input};
use serde::Deserialize;
use tessera_graph::DimName::{Hidden, Rows, Seqs, TopK, Vocab};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_trace::{Act, Model};

/// The work after a plain product.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Then {
    Plain,
    /// The input plus the product.
    Residual,
    Tanh,
    /// Softplus, SiLU, sigmoid and exp, times the input.
    Bounded,
}

/// A `linear_then` graph over `Rows`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matmul {
    /// The `Seqs` bound ahead of `Rows`, if any.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_seqs: Option<u64>,
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
    pub then: Then,
}

/// The graph `spec` names.
pub fn matmul(spec: &Matmul) -> Graph {
    let finish: Finish = match spec.then {
        Then::Plain => |_, product| product,
        Then::Residual => |x, product| x.add(&product),
        Then::Tanh => |_, product| product.act(Act::Tanh),
        Then::Bounded => |x, product| {
            let bounded = product.act(Act::Softplus).act(Act::Silu).act(Act::Sigmoid);
            bounded.act(Act::Exp).mul(x)
        },
    };
    let mut dims = Vec::new();
    if let Some(seqs) = spec.max_seqs {
        dims.push(Dim::bounded(Seqs, seqs));
    }
    dims.push(Dim::bounded(Rows, spec.max_rows));
    linear_then(&dims, [spec.k, spec.n], finish)
}

/// A `routed` graph over `Seqs` and `Rows`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Routed {
    pub max_seqs: u64,
    pub max_rows: u64,
    pub experts: u64,
    pub width: u64,
    pub out: u64,
}

/// The graph `spec` names.
pub fn routed_spec(spec: &Routed) -> Graph {
    let dims = [
        Dim::bounded(Seqs, spec.max_seqs),
        Dim::bounded(Rows, spec.max_rows),
    ];
    routed(&dims, [spec.experts, spec.width, spec.out])
}

/// A `neighbours` graph over `Rows`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Near {
    pub max_rows: u64,
    pub pixels: u64,
    pub taps: u64,
    pub width: u64,
    /// Optional prefix pixels concatenated before `y`.
    #[serde(default)]
    pub pre_pixels: u64,
    /// The convolution input `y` arrives as bf16.
    pub bf16_y: bool,
}

/// The graph `spec` names.
pub fn near(spec: &Near) -> Graph {
    let dims = [Dim::bounded(Rows, spec.max_rows)];
    if spec.pre_pixels == 0 {
        let g = neighbours(&dims, [spec.pixels, spec.taps, spec.width]);
        return if spec.bf16_y {
            with_bf16_input(g, 1)
        } else {
            g
        };
    }
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Vocab, spec.pixels),
        Dim::fixed(TopK, spec.taps),
        Dim::fixed(Hidden, spec.width),
    ]);
    let ids = m
        .weight(
            &[PathSeg::Field("ids".into())],
            TensorType::new([Vocab, TopK], DType::F32),
        )
        .cast(DType::U32);
    let pre_p = Port {
        role: Role::Logits,
        ty: TensorType::new(
            vec![Rows.into(), spec.pre_pixels.into(), Hidden.into()],
            DType::F32,
        ),
    };
    let y_p = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Vocab, Hidden], DType::F32),
    };
    let [pre, y] = m.entry(EntryKind::Forward, [pre_p, y_p]);
    let pf = pre.reshape(vec![Rows.into(), DimExpr::Const(spec.pre_pixels) * Hidden]);
    let yf = y.reshape(vec![Rows.into(), DimExpr::from(Vocab) * Hidden]);
    let src = pf.concat(&yf).reshape(vec![
        Rows.into(),
        DimExpr::from(Vocab) + spec.pre_pixels,
        Hidden.into(),
    ]);
    let w = m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![Hidden.into(), TopK * Hidden], DType::F32),
    );
    let gathered = src.permute(&[1, 0, 2]).gather(&ids).permute(&[2, 0, 1, 3]);
    let flat = vec![Rows.into(), Vocab.into(), TopK * Hidden];
    let conv = gathered.reshape(flat).matmul_rows(&w);
    let g = m.finish([(Role::Logits, &conv)]);
    if spec.bf16_y {
        with_bf16_input(with_bf16_input(g, 0), 1)
    } else {
        g
    }
}
