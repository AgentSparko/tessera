//! CUDA kernel files and their rules.

tessera_automod::dir!("src", private);
pub use hc_post::hc_norm_fold;

pub use shared_mlp::{PLAIN_BODIES, SITU_BODIES};

use tessera_cuda_mhc as _;
use tessera_device::module_text as kernel_text;

tessera_lower::kernel_header!("cuda-kernels", "hc_mix/up_mix_q8.cuh");
