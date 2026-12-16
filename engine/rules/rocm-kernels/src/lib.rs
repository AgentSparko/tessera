//! ROCm kernel files and their rules.

mod argmax;
mod attn_res;
mod flash_mma;
mod fp8_g128;
mod gate;
mod lmhead;
mod near;
mod qsa;
mod route;
mod route_gemv;
mod ssm;
mod ssm_ssd;

use tessera_device::module_text as kernel_text;

tessera_kernel_registry::kernel_header!("rocm-kernels", "peaks.cuh");
