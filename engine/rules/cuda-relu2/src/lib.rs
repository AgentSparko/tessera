//! CUDA MoE kernels: fused ReLU^2 trellis and grouped MXFP4.

pub(crate) use tessera_lower::plan_target;

#[cfg(test)]
mod bounds_test;
mod grouped_mx4;
mod grouped_mx4_prep;
mod picked_mx4;
mod relu2;
mod shared_relu2;
mod trellis_relu2;
