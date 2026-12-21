//! ROCm kernel files and their rules.

tessera_automod::dir!("src", private);

use tessera_device::module_text as kernel_text;

tessera_kernel_registry::kernel_header!("rocm-kernels", "peaks.cuh");
