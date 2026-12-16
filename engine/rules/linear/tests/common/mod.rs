//! Shared graphs and inputs for the matmul tests.

use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_testkit::Noise;
pub use tessera_testkit::graphs::Finish;
use tessera_trace::{Dim, Graph};

/// `k` inputs to `n` outputs, over any number of rows.
pub fn linear(k: u64, n: u64) -> Graph {
    finished(k, n, |_, product| product)
}

/// The same, with stages after the matmul.
pub fn finished(k: u64, n: u64, finish: Finish) -> Graph {
    tessera_testkit::graphs::linear_then(&[Dim::bounded(Rows, 640)], [k, n], finish)
}

pub fn noise(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

/// Every weight form whose blocks fit rows of `k`.
pub fn forms(k: usize) -> Vec<&'static dyn tessera_lower::form::Load> {
    let fits = |f: &&dyn tessera_lower::form::Load| k.is_multiple_of(f.align());
    tessera_lower::form::LOADS
        .iter()
        .map(|e| e.value)
        .filter(fits)
        .filter(|f| f.dtype().is_float() && f.packs())
        // Screened weights load as their parts.
        .filter(|f| f.screen().is_none())
        .collect()
}
