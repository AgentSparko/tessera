//! CUDA and ROCm dense, GEMV, stacked and grouped matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub mod grouped;
pub(crate) mod mm;
mod stacked;

pub use epi::{gemv_launch, gemv_load_for};
pub(crate) use epi::{io_defs, one_launch, trip};
pub use gemv::{gemv_epi, rocm_gemv_source};
pub use mm::mm_draft;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
pub(crate) use tessera_linear::plan_target;

/// Files that kernels here and in ROCm crates include.
pub const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
const WARPS: usize = 8;

const ROCMFPX: [&str; 3] = ["rocmfp4", "rocmfp4_fast", "rocmfp2"];

pub(crate) fn rocmfpx_idx(name: &str) -> Option<usize> {
    ROCMFPX.iter().position(|&n| n == name)
}

pub(crate) fn rocmfpx_code(
    f: &dyn tessera_lower::form::Load,
    d: &'static str,
) -> Option<(&'static str, usize)> {
    rocmfpx_idx(f.name()).map(|i| (d, i + 1))
}

pub(crate) fn rocmfpx_mm_name(is_i4: bool, sk: bool, f: &str, fb: &'static str) -> &'static str {
    const N: [[&str; 2]; 3] = [
        ["fast_mm_rocmfp4", "fast_mm_rocmfp4_sk"],
        ["fast_mm_rocmfp4_fast", "fast_mm_rocmfp4_fast_sk"],
        ["fast_mm_rocmfp2", "fast_mm_rocmfp2_sk"],
    ];
    if is_i4 {
        rocmfpx_idx(f).map_or(fb, |i| N[i][usize::from(sk)])
    } else {
        fb
    }
}
