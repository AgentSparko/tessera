//! CUDA MoE kernels: fused ReLU^2 trellis and picked MXFP4.

pub(crate) use tessera_lower::plan_target;

#[cfg(test)]
mod bounds_test;
pub mod picked_group;
mod picked_mx4;
mod picked_mxfp4;
mod relu2;
mod shared_relu2;
mod trellis_relu2;
