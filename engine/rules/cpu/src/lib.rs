//! CPU kernels for matmuls, convs, softmax, and views.

mod batched;
mod dense;
#[cfg(test)]
mod dense_test;
mod dwconv;
mod hadamard;
mod near;
mod norm;
mod softmax;
mod trellis;
mod view;
