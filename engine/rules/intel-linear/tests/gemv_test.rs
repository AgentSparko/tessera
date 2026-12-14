//! Intel Xe2 GEMV and narrow-N BF16 checks.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::{
    gemv_epi_accepts, gemv_rowchunk_gate, mxfp4_off, mxfp8_v2_compile_gate, mxfp8_v2_cpu_gate,
    mxfp8_v2_gpu_parity, mxfp8_v2_kill_gate, mxfp8_v2_plan_gate, mxfp8_v2_probe_gate,
    narrow_bf16_checks, parity, xe2_gemv_dispatch,
};

#[test]
fn intel_xe2_gemv() {
    xe2_gemv_dispatch();
    mxfp4_off();
    gemv_epi_accepts();
    if testing::intel_requested() {
        testing::require_gpu();
        parity();
    }
}

#[test]
fn gemv_rowchunk_parity() {
    gemv_rowchunk_gate();
}

#[test]
fn narrow_bf16_suite() {
    narrow_bf16_checks();
}

/// The knob table puts MXFP8 GEMV on V2.
#[test]
fn mxfp8_v2_plan() {
    mxfp8_v2_plan_gate();
}

/// The kill switch must give back the knob-off plan.
#[test]
fn mxfp8_v2_kill_switch() {
    mxfp8_v2_kill_gate();
}

#[test]
fn mxfp8_v2_probe() {
    mxfp8_v2_probe_gate();
}

/// Each V2 schedule compiles within the limits.
#[test]
fn mxfp8_v2_compile() {
    mxfp8_v2_compile_gate();
}

/// Each host run stays row invariant.
#[test]
fn mxfp8_v2_cpu() {
    mxfp8_v2_cpu_gate();
}

/// Multi-row runs match the single-row run bit for bit.
#[test]
fn mxfp8_v2_gpu() {
    if testing::intel_requested() {
        testing::require_gpu();
        mxfp8_v2_gpu_parity();
    }
}
