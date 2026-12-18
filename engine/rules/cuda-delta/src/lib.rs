//! CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels and rules.

#[cfg(test)]
mod bounds_test;
mod cuda_conv;
mod delta;
mod delta_hh;
mod delta_tree_wy;
mod fast_delta;
mod kit;

use tessera_device::module_text as kernel_text;
