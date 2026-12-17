//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod gate_down;
mod gate_mm;
mod hc_mix;
mod hc_post;
mod hc_pre;
pub use hc_post::hc_norm_fold;
mod kfly_meld;
mod kit;
mod mhc;
mod mhc_post_rms;
mod mm_bf16_narrow;
mod norm_gate;
mod route;
mod shared_mlp;

pub use shared_mlp::{PLAIN_BODIES, SITU_BODIES};
mod topk;

use tessera_device::module_text as kernel_text;

tessera_kernel_registry::kernel_header!("cuda-kernels", "hc_mix/up_mix_q8.cuh");
