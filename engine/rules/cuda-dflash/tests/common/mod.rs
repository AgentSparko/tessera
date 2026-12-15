//! Shape, port and weight helpers for DFlash graph tests.

use tessera_graph::{DType, DimExpr, PathSeg, TensorType};
use tessera_trace::{Model, Port, Role, Tensor};

pub fn de(d: &[u64]) -> Vec<DimExpr> {
    d.iter().map(|&x| x.into()).collect()
}

pub fn pt(d: &[u64], dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(de(d), dt),
    }
}

pub fn wt(m: &Model, k: &str, d: &[u64]) -> Tensor {
    let p = [PathSeg::Field(k.into())];
    m.weight(&p, TensorType::new(de(d), DType::F32))
}

pub fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(de(d))
}
