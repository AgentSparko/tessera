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

/// Included text of the shared ReLU^2 helpers.
pub const RELU2_COMMON: (&str, &str) = ("relu2/common.cuh", include_str!("relu2/common.cuh"));
/// Included headers of the prefill kernel file.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] =
    &[("a8.cuh", tessera_cuda_trellis_a8::A8_CUH), RELU2_COMMON];
