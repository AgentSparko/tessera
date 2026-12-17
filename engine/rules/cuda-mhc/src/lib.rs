//! CUDA multi-stream mHC and wide-residual lowering rules.

mod mhc;
mod mhc_post_rms;
mod wide_residual;

pub(crate) use tessera_device::{
    bf16_mask, flag_bf16, flag_bytes, form_bf16, kernel_file, module_text as kernel_text,
    with_cuda_define,
};
pub(crate) use tessera_kernels::mean::strip_reshapes;
pub(crate) use tessera_lower::plan_target;
