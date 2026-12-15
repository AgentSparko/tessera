//! Intel Xe2 GEMV and narrow-N BF16 checks.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::picked;
use tessera_intel_linear::testutil::{
    gemv_epi_accepts, gemv_rowchunk_gate, mxfp4_off, mxfp8_v2_compile_gate, mxfp8_v2_cpu_gate,
    mxfp8_v2_gpu_parity, mxfp8_v2_kill_gate, mxfp8_v2_plan_gate, mxfp8_v2_probe_gate,
    narrow_bf16_checks, parity, picked_size_gate, xe2_gemv_dispatch,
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

/// Both picked kernels agree bit for bit on device.
#[test]
fn picked_gpu() {
    if testing::intel_requested() {
        testing::require_gpu();
        picked::picked_gpu_parity();
    }
}

/// Wide-M rows, bit-exact against the host walk.
#[test]
fn picked_parity_wide_m() {
    picked::parity_wide_m();
}

/// The Coop body at the same shape.
#[test]
fn picked_parity_coop() {
    picked::parity_coop();
}

/// The Split-K body at the same shape.
#[test]
fn picked_parity_split_k() {
    picked::parity_split_k();
}

/// A shallow row the wide-M body reaches.
#[test]
fn picked_parity_shallow() {
    picked::parity_shallow();
}

/// A deep matrix read at its second half.
#[test]
fn picked_parity_stride() {
    picked::parity_stride();
}

/// Offline compile for every picked source.
#[test]
fn picked_ocloc_gate() {
    picked::ocloc_gate();
}

/// Knob off keeps generic, on takes the GEMV.
#[test]
fn picked_plan_gate() {
    picked::plan_gate();
}

/// The `0xe223` entry ships the GEMV by default.
#[test]
fn picked_chip_default() {
    picked::chip_gate();
}

/// The picked schedule matches the dense GEMV.
#[test]
fn picked_schedule_gate() {
    picked::schedule_gate();
}

/// Each loaded buffer fills its plan byte span.
#[test]
fn picked_gpu_sizes() {
    picked_size_gate();
}
