//! RDNA 3/3.5 ROCm linear matmul and MoE rules.

tessera_automod::dir!("src", private);

use tessera_device::cuda_prefixed;
use tessera_lower::Source;
use tessera_lower::form::Load as Stored;
pub(crate) use tessera_lower::plan_target;

pub(crate) fn rocm_source(
    base: &'static str,
    define: &str,
    min_blocks: Option<usize>,
    entry: &'static str,
) -> Source {
    Source::rocm(cuda_prefixed(base, min_blocks.map(|v| (define, v))), entry)
}

pub(crate) fn reduce_accepts<K>(_: &K, input: usize, form: &dyn Stored) -> bool {
    form.name() == if input == 1 { "u32" } else { "f32" }
}

pub(crate) const ROCMFPX_CUH: (&str, &str) = ("rocmfpx.cuh", include_str!("rocmfpx.cuh"));
