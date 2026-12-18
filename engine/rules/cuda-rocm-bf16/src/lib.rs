//! CUDA and ROCm BF16 decode projection kernels.

pub(crate) use tessera_lower::plan_target;

mod kda_ab;

#[cfg(test)]
mod bounds_test;
