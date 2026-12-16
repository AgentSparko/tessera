//! Lowering picked expert matmuls to the native Xe2 decode.

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_intel_trellis::PICKED_ENTRY;
use tessera_intel_trellis::testutil as tu;
use tessera_lower::form::{F32_FORM, Pins, named};
use tessera_lower::{Device, lower};
use tessera_rules as _;
use tessera_testkit::graphs::{picked_ffn, picked_trellis};

/// Plan with one whole-word book pinned: shape sets stripes.
fn plan_form(g: &Graph, form: &str) -> tessera_lower::Plan {
    let form = named(form).expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let dev = Device::default().on(tu::b70_preset()).pinned(pins);
    lower(g, 0, &[(Rows, 1)], &dev).expect("a plan")
}

fn plan(g: &Graph) -> tessera_lower::Plan {
    plan_form(g, "trellis_k3_pmcgx")
}

#[test]
fn picked_entry_name() {
    assert_eq!(PICKED_ENTRY, "intel_trellis_picked");
}

/// A thin grid lowers each projection to the K-split pair.
#[test]
fn picked_ffn_lowers_native() {
    for turned in [false, true] {
        let g = picked_ffn(1, [10, 10, 2560, 640], true, turned);
        tu::check_native_lowering(&plan(&g), turned);
    }
}

/// The thin grid launches one split and one reduce.
#[test]
fn picked_launch_matches_kernel() {
    for turned in [false, true] {
        let g = picked_ffn(1, [10, 10, 2560, 640], true, turned);
        tu::check_launch_shape(&plan(&g), turned);
    }
}

/// Decode picks eight of sixty-four rank experts.
#[test]
fn picked_wide_splits() {
    let g = picked_ffn(1, [64, 8, 512, 2048], true, false);
    tu::check_wide_split(&plan(&g));
}

/// One launch reads every pick's whole matrix.
#[test]
fn picked_load_charges() {
    let g = picked_ffn(1, [64, 8, 128, 2048], true, false);
    tu::check_load_charges(&plan(&g));
}

/// Thin decode shapes: `(label, picks, n, k, stripes)`.
const THIN_SHAPES: [(&str, u64, u64, u64, usize); 3] = [
    ("fn", 10, 640, 2560, 11),
    ("glm", 8, 2048, 4096, 4),
    ("qwen4", 8, 512, 2048, 16),
];

/// Occupancy and the weight budget both split thin shapes.
#[test]
fn picked_thin_shapes() {
    for (what, picks, n, k, stripes) in THIN_SHAPES {
        let g = picked_ffn(1, [64, picks, k, n], false, false);
        let p = plan_form(&g, "trellis_k4_pmcgx");
        tu::check_thin_shape(&p, what, picks, n, k, stripes);
    }
}

/// Qwen4's picked grids reach the 512-work-group target.
#[test]
fn picked_qwen4_grids() {
    // Gate/up: 2048 channels over 512 columns want 16 stripes.
    let up = plan_form(
        &picked_ffn(1, [64, 8, 2048, 512], false, false),
        "trellis_k4_pmcgx",
    );
    // Down: 512 channels over 2048 columns, four K blocks.
    let down = plan_form(
        &picked_ffn(1, [64, 8, 512, 2048], false, false),
        "trellis_k4_pmcgx",
    );
    tu::check_qwen4_grids(&up, &down);
}

/// `ocloc -device bmg` gate on the 16-stripe split.
#[test]
fn picked_qwen4_bmg() {
    let g = picked_ffn(1, [64, 8, 2048, 512], false, false);
    tu::check_qwen4_split_fits(&plan_form(&g, "trellis_k4_pmcgx"));
}

/// A thin grid splits K over `grid.y`.
#[test]
fn picked_split_launches_pair() {
    for turned in [false, true] {
        let g = picked_ffn(1, [8, 2, 2560, 128], true, turned);
        tu::check_split_pair(&plan(&g), turned);
    }
}

/// Another chip keeps the knob-off plan.
#[test]
fn picked_knob_off() {
    tu::check_knob_off(&picked_ffn(1, [10, 10, 2560, 640], true, false));
}

/// The `0xe223` preset ships the walk, knob 0 refuses it.
#[test]
fn picked_chip_default() {
    tu::check_chip_default(&picked_ffn(1, [10, 10, 2560, 640], true, false));
}

/// The kill switch must give back the knob-off plan.
#[test]
fn picked_kill_switch() {
    tu::check_kill_switch();
}

/// One plan, re-run with the switch set.
#[test]
fn picked_kill_probe() {
    tu::check_kill_probe(&picked_ffn(1, [10, 10, 2560, 640], true, false));
}

/// Thin grids split K on occupancy, capped at blocks.
#[test]
fn picked_thin_stripes() {
    for (n, k) in [(256u64, 512u64), (256, 2560), (512, 512), (512, 2560)] {
        let g = picked_ffn(1, [64, 1, k, n], false, false);
        tu::check_thin_stripes(&plan_form(&g, "trellis_k4_pmcgx"), n, k);
    }
}

/// A batched three-bit site: four tokens, ten experts.
fn fold_graph() -> Graph {
    picked_trellis([10, 4, 640, 2560], true, true, 0)
}

macro_rules! harness_test {
    ($name:ident => $check:path) => {
        #[test]
        fn $name() {
            $check();
        }
    };
}

harness_test!(picked_variant_fits => tu::picked_variant_fits);
harness_test!(picked_pair_codebook_bits => tu::picked_pair_codebook_bits);
harness_test!(picked_block_read_parity => tu::picked_block_read_parity);
harness_test!(picked_dead_early_out => tu::picked_dead_early_out);
harness_test!(fold_k3_bits => tu::fold_k3_bits);
harness_test!(fold_k3_narrow => tu::fold_k3_narrow);
harness_test!(fold_k3_fits => tu::fold_k3_fits);

/// Knob `0` keeps the one-row entries, step for step.
#[test]
fn fold_knob_off() {
    tu::check_fold_knob_off(&fold_graph());
}

/// Knob `1` claims the batched site for the fold.
#[test]
fn fold_knob_on() {
    tu::check_fold_knob_on(&fold_graph());
}

/// The kill switch must give back the knob-off plan.
#[test]
fn fold_kill_switch() {
    tu::check_fold_kill_switch();
}

/// Child probe, spawned once with the fold kill switch set.
#[test]
fn fold_kill_probe() {
    tu::check_fold_kill_probe(&fold_graph());
}
