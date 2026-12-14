//! Intel Xe2 linear matmul and GEMV lowering rules.

mod attend;
mod conv;
mod delta;
mod gemv;
mod mm;
mod mm_bf16_narrow;
mod picked_mxfp8;
mod qsa_keys;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

/// Builds launch args shared by `intel_gemv` and `intel_mm`.
pub(crate) fn linear_args(
    step: &tessera_lower::Step,
    mode: u32,
    [m, n, k]: [usize; 3],
) -> Vec<tessera_lower::Arg> {
    let pick = |on, idx| step.read(if on { idx } else { 0 });
    vec![
        step.read(0),
        step.read(1),
        pick(tessera_device::epilogue::has_other(mode), 2),
        pick(tessera_device::epilogue::has_bias2(mode), 3),
        step.out(),
        tessera_lower::Arg::count(m),
        tessera_lower::Arg::count(n),
        tessera_lower::Arg::count(k),
        tessera_lower::Arg::value(&mode),
    ]
}
