//! Links every rule crate. Use `use rules as _;`.

use tessera_attention as _;
use tessera_cpu as _;
use tessera_cuda_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_dflash as _;
use tessera_cuda_ds41 as _;
use tessera_cuda_fitq as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_head as _;
use tessera_cuda_int8 as _;
use tessera_cuda_kernels as _;
use tessera_cuda_linear as _;
use tessera_cuda_mhc as _;
use tessera_cuda_relu2 as _;
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_qsa as _;
use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_fused as _;
use tessera_hca as _;
use tessera_intel_attention as _;
use tessera_intel_linear as _;
use tessera_intel_trellis as _;
use tessera_kernels as _;
use tessera_linear as _;
pub(crate) use tessera_lower::plan_target;
use tessera_metal_attention as _;
use tessera_metal_delta as _;
use tessera_metal_kernels as _;
use tessera_metal_linear as _;
use tessera_metal_trellis as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;
use tessera_tree_attn as _;
use tessera_tree_kda as _;

mod bf16_multi;
mod dwconv;
mod gdn_ab;
pub mod grouped;
mod kda_ab;
mod mxfp8_multi;
mod near_bf16;
mod picked_bf16;
mod q8_multi;
mod q8_pf;
mod resid_gate_norm;
mod resid_gate_small;
mod rocm_batched;

#[cfg(test)]
mod bounds_test;
