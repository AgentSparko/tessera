//! Weight handles and the trait `#[derive(Weights)]` implements.

use crate::model::Model;
use crate::tensor::Tensor;
use tessera_graph::{DType, DimExpr, DimName, PathSeg, Shape, TensorType};

/// Declares weights under `path`, shaped by the field's `#[shape]`.
pub trait Weights: Sized {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self;
}

/// Declares a whole weight tree from the root.
pub fn declare<W: Weights>(m: &Model) -> W {
    W::declare(m, &mut Vec::new(), &[])
}

/// `count` items under `name`, each shaped by `shape(index)`.
pub fn each<T: Weights>(
    m: &Model,
    name: &str,
    count: DimName,
    shape: impl Fn(u32) -> Vec<DimExpr>,
) -> Vec<T> {
    let mut path = vec![PathSeg::Field(name.into())];
    (0..m.size(count) as u32)
        .map(|i| {
            path.push(PathSeg::Index(i));
            let item = T::declare(m, &mut path, &shape(i));
            path.pop();
            item
        })
        .collect()
}

/// `#[shape(In, Out)]`, stored `[Out, In]` as checkpoints do.
pub struct Linear(pub(crate) Tensor);

/// `#[shape(Width)]`.
pub struct Norm(pub(crate) Tensor);

/// `#[shape(Width)]`: added to rows.
pub struct Vector(pub(crate) Tensor);

/// `#[shape()]`: one value, for every element.
pub struct Scalar(pub(crate) Tensor);

/// `#[shape(Rows, Width)]`: a table read by index.
pub struct Embed(pub(crate) Tensor);

/// `#[shape(Width, Taps)]`: each channel's causal filter.
pub struct Taps(pub(crate) Tensor);

/// `#[shape(Count, In, Out)]`, stored `[Count, Out, In]`.
pub struct Linears(pub(crate) Tensor);

impl Linears {
    /// Output rows `start..start + len` of every matrix.
    pub fn rows(&self, start: impl Into<DimExpr>, len: impl Into<DimExpr>) -> Linears {
        Linears(self.0.slice(1, start, len))
    }
}

/// A field a model leaves out. It declares nothing.
impl Weights for () {
    fn declare(_: &Model, _: &mut Vec<PathSeg>, _: &[DimExpr]) -> Self {}
}

fn leaf(m: &Model, path: &[PathSeg], shape: Vec<DimExpr>, want: usize) -> Tensor {
    assert_eq!(
        shape.len(),
        want,
        "{path:?} needs {want} dimensions in #[shape]"
    );
    m.weight(path, TensorType::new(Shape(shape), DType::F32))
}

impl Linear {
    /// A matrix computed from weights, stored `[out, in]`.
    pub fn of(t: Tensor) -> Self {
        Linear(t)
    }

    /// The `[out, in]` matrix as stored.
    pub fn stored(&self) -> &Tensor {
        &self.0
    }
}

impl Norm {
    /// Norm gains a model computes from its weights.
    pub fn of(t: Tensor) -> Self {
        Norm(t)
    }

    /// The gains as stored.
    pub fn stored(&self) -> &Tensor {
        &self.0
    }
}

impl Vector {
    /// A row a model computes from its weights.
    pub fn of(t: Tensor) -> Self {
        Vector(t)
    }

    /// The row as stored.
    pub fn stored(&self) -> &Tensor {
        &self.0
    }
}

impl Embed {
    /// The `[rows, width]` table as stored.
    pub fn stored(&self) -> &Tensor {
        &self.0
    }
}

impl Weights for Linear {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let swapped = shape.iter().rev().cloned().collect();
        Linear(leaf(m, path, swapped, 2))
    }
}

impl Weights for Norm {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Norm(leaf(m, path, shape.to_vec(), 1))
    }
}

impl Weights for Vector {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Vector(leaf(m, path, shape.to_vec(), 1))
    }
}

impl Weights for Scalar {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Scalar(leaf(m, path, shape.to_vec(), 0))
    }
}

impl Weights for Linears {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let mut stored = shape.to_vec();
        stored.reverse();
        stored.rotate_right(1);
        Linears(leaf(m, path, stored, 3))
    }
}

impl Weights for Taps {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Taps(leaf(m, path, shape.to_vec(), 2))
    }
}

impl Weights for Embed {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Embed(leaf(m, path, shape.to_vec(), 2))
    }
}

/// Field `name` under `path`, declared with `shape`.
pub fn part<T: Weights>(m: &Model, path: &mut Vec<PathSeg>, name: &str, shape: &[DimExpr]) -> T {
    path.push(PathSeg::Field(name.into()));
    let value = T::declare(m, path, shape);
    path.pop();
    value
}

/// A matrix between two rotations.
pub struct Rotated {
    pub w: Linear,
    pub suh: Vector,
    pub svh: Vector,
}

impl Rotated {
    /// Declares root `suh`, `w`, and `svh` in that weight order.
    pub fn declare_turned(m: &Model, inp: impl Into<DimExpr>, out: impl Into<DimExpr>) -> Self {
        let (inp, out) = (inp.into(), out.into());
        let mut path = Vec::new();
        Self {
            suh: part(m, &mut path, "suh", std::slice::from_ref(&inp)),
            w: part(m, &mut path, "w", &[inp, out.clone()]),
            svh: part(m, &mut path, "svh", &[out]),
        }
    }
}

impl Weights for Rotated {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self {
            w: part(m, path, "w", shape),
            suh: part(m, path, "suh", &shape[..1]),
            svh: part(m, path, "svh", &shape[1..]),
        }
    }
}

/// Hyper-connection projection parameterized by `[in_dim, out_dim, scale_dim]`.
pub struct HyperWeights {
    pub fn_w: Linear,
    pub base: Vector,
    pub scale: Vector,
}

impl Weights for HyperWeights {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self {
            fn_w: part(m, path, "fn_w", &[shape[0].clone(), shape[1].clone()]),
            base: part(m, path, "base", &[shape[1].clone()]),
            scale: part(m, path, "scale", &[shape[2].clone()]),
        }
    }
}

/// Gate, up, and down projections for a gated MLP.
pub struct Gated<T = Linear> {
    pub gate: T,
    pub up: T,
    pub down: T,
}

impl<T: Weights> Gated<T> {
    /// Declares `gate` and `up` with `wide`, and `down` with `narrow`.
    pub fn declare_parts(
        m: &Model,
        path: &mut Vec<PathSeg>,
        wide: &[DimExpr],
        narrow: &[DimExpr],
    ) -> Self {
        Self {
            gate: part(m, path, "gate", wide),
            up: part(m, path, "up", wide),
            down: part(m, path, "down", narrow),
        }
    }
}

impl<T: Weights> Weights for Gated<T> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let [inp, inner]: [DimExpr; 2] = match shape {
            [] => [DimName::Hidden.into(), DimName::Ffn.into()],
            [inp, inner] => [inp.clone(), inner.clone()],
            _ => panic!("{path:?}: Gated expects empty shape or [in, inner]"),
        };
        Self::declare_parts(m, path, &[inp.clone(), inner.clone()], &[inner, inp])
    }
}
/// The first `#[shape]` entry is a fixed count, like `Layers`.
impl<T: Weights> Weights for Vec<T> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let Some((DimExpr::Dim(count), rest)) = shape.split_first() else {
            panic!("{path:?}: a Vec field needs #[shape(Count, ..)]");
        };
        (0..m.size(*count) as u32)
            .map(|i| {
                path.push(PathSeg::Index(i));
                let item = T::declare(m, path, rest);
                path.pop();
                item
            })
            .collect()
    }
}
