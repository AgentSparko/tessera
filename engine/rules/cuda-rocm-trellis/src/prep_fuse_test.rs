use super::prep_fuse::{prep_fuse_cuda, prep_fuse_rocm};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::trellis::sm120;
use tessera_rule_cases::testing::trellis_graphs::{check_prep_fuse, fuse_test_graph};
use tessera_testkit::graphs::linear;

#[test]
fn prep_fuse_entries() {
    assert!(prep_fuse_cuda().contains("dtr_prep_fused("));
    assert!(prep_fuse_rocm().contains("dtr_prep_fused("));
}

/// The kernels of the `g` plan at `m` rows.
fn plan_kernels(g: &Graph, m: u64, knobs: &[&str]) -> String {
    let mut pins = Pins::all(named("trellis_k4_rot").unwrap());
    for vec in ["nw", "nb", "b1", "b2", "rt"] {
        pins = pins.pin(vec, BF16_FORM);
    }
    let mut dev = Device::default()
        .on(sm120("NVIDIA sm_120", 48, 273e9))
        .pinned(pins);
    for knob in knobs {
        dev.knobs.parse(knob).unwrap();
    }
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|s| (s.kernel.name(), &s.kernel))
        .collect();
    format!("{steps:?}")
}

#[test]
fn prep_knobs_reach_plan() {
    let norm = fuse_test_graph(1, 2048, 1024);
    let low_norm = ["trellis_turned:prep_norm_min_rows=1024"];
    assert!(plan_kernels(&norm, 768, &[]).contains("trellis_prep_ln"));
    assert!(!plan_kernels(&norm, 768, &low_norm).contains("trellis_prep_ln"));
    let narrow = linear(&[Dim::bounded(Rows, 256)], 512, 1024);
    let keep = [
        "trellis_turned:prefill_t128_down_groups=8",
        "trellis_mma:prefill_t128_down_groups=8",
    ];
    assert!(plan_kernels(&narrow, 256, &[]).contains("tile: 64"));
    assert!(plan_kernels(&narrow, 256, &keep).contains("tile: 128"));
}

#[test]
fn cuda_fuse_parity() {
    check_prep_fuse(
        &[
            (0, 512, 1024, 47, "trellis_prep_pair", false, false, false),
            (0, 512, 1024, 65, "trellis_prep_pair", false, false, false),
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, false, false),
            (1, 512, 1024, 65, "trellis_prep_f16", false, false, false),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (2, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (2, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, false, false),
            (5, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (5, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (6, 1024, 512, 65, "trellis_prep_silu", false, false, false),
            (6, 1024, 512, 192, "trellis_prep_silu", false, false, false),
        ],
        0.99999,
    );
    check_prep_fuse(
        &[
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, true, true),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, true, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, true, true),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, true, true),
            (5, 512, 512, 192, "trellis_prep_multi", false, true, true),
            (6, 1024, 512, 192, "trellis_prep_silu", false, true, true),
        ],
        0.9999,
    );
}
