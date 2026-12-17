//! CPU kernels for matmuls, convs, softmax, and views.

use std::sync::OnceLock;

mod attend;
mod batched;
mod dense;
#[cfg(test)]
mod dense_test;
mod dwconv;
mod elemwise;
mod gated_act;
mod hadamard;
mod near;
mod norm;
mod rope;
mod softmax;
mod trellis;
mod view;

/// Host hardware thread count, queried once.
pub(crate) fn host_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(16, |n| n.get()))
}
