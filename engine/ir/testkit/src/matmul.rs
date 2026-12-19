//! Plain and routed products, by spec.

use crate::graphs::{Finish, linear_then, neighbours, routed, with_bf16_input};
use serde::Deserialize;
use tessera_graph::DimName::{Ffn, Heads, Hidden, Rows, Seqs, TopK, Vocab};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_trace::{Act, Linear, Model, Weights};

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

/// A `k` to `n` product, then one post-op.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dense {
    pub k: u64,
    pub n: u64,
    /// The post-op code for `dense`.
    pub post: u32,
    pub max_rows: u64,
}

/// The graph `spec` names.
pub fn dense_spec(spec: &Dense) -> Graph {
    dense(spec.max_rows, spec.k, spec.n, spec.post)
}

/// Whether `dense` with `post` takes a second input.
fn two_inputs(post: u32) -> bool {
    matches!(post, 3 | 4 | 7..=10)
}

/// A `k` to `n` product, then post-op `post`.
pub fn dense(max_rows: u64, k: u64, n: u64, post: u32) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("w".into())],
        &[Hidden.into(), Ffn.into()],
    );
    let port = |d| Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, d], DType::F32),
    };
    if !two_inputs(post) {
        let [x] = m.entry(EntryKind::Forward, [port(Hidden)]);
        let prod = x.matmul(&w);
        let out = match post {
            0 => prod,
            1 => prod.act(Act::Tanh),
            2 => prod.act(Act::Sigmoid),
            5 => prod.scale(0.25).act(Act::Silu),
            6 => prod.scale(0.5).act(Act::Sigmoid).scale(2.0),
            _ => panic!("post-op {post} is not 0 to 10"),
        };
        return m.finish([(Role::Logits, &out)]);
    }
    let [x, other] = m.entry(EntryKind::Forward, [port(Hidden), port(Ffn)]);
    let prod = x.matmul(&w);
    let out = match post {
        3 => prod.act(Act::Sigmoid).mul(&other),
        4 => prod.act(Act::Tanh).mul(&other),
        7 => prod.act(Act::Silu).mul(&other),
        8 => other.add(&prod),
        9 => prod.mul(&other),
        _ => other.act(Act::Sigmoid).mul(&prod),
    };
    m.finish([(Role::Logits, &out)])
}

/// Row blocks, each times a slice of one stacked weight.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stacked {
    pub batches: u64,
    pub block_rows: u64,
    pub width: u64,
    /// The first row of the slice of each block.
    pub start: u64,
    pub len: u64,
    /// Input columns past the product depth, cut off first.
    pub extra_k: u64,
    /// The product reads each slice turned.
    pub turned: bool,
    /// The input has `Rows` ahead of the blocks.
    pub rows_first: bool,
    /// The output has `Rows` ahead of the blocks.
    pub out_rows_first: bool,
    pub max_rows: u64,
}

/// The graph `spec` names.
pub fn stacked(spec: &Stacked) -> Graph {
    let k = if spec.turned { spec.len } else { spec.width };
    let in_k = k + spec.extra_k;
    let rows = Dim::bounded(Rows, spec.max_rows);
    let (blocks, hidden) = (Dim::fixed(Heads, spec.batches), Dim::fixed(Hidden, in_k));
    let (dims, in_ty) = match spec.rows_first {
        true => (
            vec![rows, blocks, hidden],
            TensorType::new([Rows, Heads, Hidden], DType::F32),
        ),
        false => (
            vec![blocks, rows, hidden],
            TensorType::new([Heads, Rows, Hidden], DType::F32),
        ),
    };
    let m = Model::new(dims);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: in_ty,
        }],
    );
    let w = m.weight(
        &[PathSeg::Field("blocks".into())],
        TensorType::new(
            vec![
                DimExpr::from(spec.batches * spec.block_rows),
                DimExpr::from(spec.width),
            ],
            DType::F32,
        ),
    );
    let mut ready = w.reshape(vec![
        DimExpr::from(spec.batches),
        DimExpr::from(spec.block_rows),
        DimExpr::from(spec.width),
    ]);
    if spec.start > 0 || spec.len < spec.block_rows {
        ready = ready.slice(1, spec.start, spec.len);
    }
    if spec.turned {
        ready = ready.permute(&[0, 2, 1]);
    }
    let mut x = x;
    if spec.extra_k > 0 {
        x = x.slice(2, 0u64, k);
    }
    if spec.rows_first {
        x = x.permute(&[1, 0, 2]);
    }
    let mut out = x.matmul_rows(&ready);
    if spec.out_rows_first {
        out = out.permute(&[1, 0, 2]);
    }
    m.finish([(Role::Logits, &out)])
}
