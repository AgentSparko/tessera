//! Builds graphs by running model descriptions.

// The derive names `::trace`, also inside this crate.
extern crate self as tessera_trace;

pub mod hf;
mod model;
mod ports;
mod tensor;
mod weights;

pub use model::{Kept, Model};
pub use ports::{
    FEW, listed, mask_port, pick, sparse_ports, sparse_ports_with, step_ports, step_ports_with,
    tokens,
};
pub use tensor::Tensor;
pub use tessera_graph::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, DualAttend, EntryKind, Graph,
    GroupIndex, Hca, Mask, Pairs, PathSeg, PoolKv, Port, Qsa, QsaMrope, Role, Shape, Size,
    SparseIndex, TensorType,
};
pub use tessera_trace_derive::Weights;
pub use weights::{
    Embed, Gated, HyperWeights, Linear, Linears, Norm, Rotated, Scalar, Taps, Vector, Weights,
    declare, each, part,
};

#[cfg(test)]
mod trace_test;
