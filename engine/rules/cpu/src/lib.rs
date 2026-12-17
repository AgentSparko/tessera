//! CPU kernels for matmuls, convs, softmax, and views.

mod attend;
mod batched;
mod dense;
#[cfg(test)]
mod dense_test;
mod dwconv;
mod hadamard;
mod near;
mod norm;
mod rope;
mod softmax;
mod trellis;
mod view;
