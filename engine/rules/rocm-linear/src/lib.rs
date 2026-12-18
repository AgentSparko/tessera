//! RDNA 3/3.5 ROCm linear matmul and MoE rules.

mod conv;
mod delta;
mod e4m3;
#[cfg(test)]
mod epi_test;
mod gemv;
mod mm;
mod moe;
mod moe_glu;
mod moe_shared;
#[cfg(test)]
mod moe_test;
mod picked_mxfp4;
#[cfg(test)]
mod picked_mxfp4_test;
#[cfg(test)]
mod rocm_test;
#[cfg(test)]
mod scan_test;
#[cfg(test)]
mod softcap_test;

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
