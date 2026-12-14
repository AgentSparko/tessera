//! Bit parity for the picked walk and row path.

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_intel_trellis::testutil as tu;
use tessera_lower::form::{F32_FORM, Pins, named};
use tessera_lower::{Device, lower};
use tessera_rules as _;
use tessera_testkit::graphs::picked_ffn;

/// Plan with one whole-word book pinned: shape sets stripes.
fn plan(g: &Graph) -> tessera_lower::Plan {
    let form = named("trellis_k4_pmcgx").expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let dev = Device::default().on(tu::b70_preset()).pinned(pins);
    lower(g, 0, &[(Rows, 1)], &dev).expect("a plan")
}

macro_rules! picked_test {
    ($name:ident => $check:path) => {
        #[test]
        fn $name() {
            $check();
        }
    };
}

picked_test!(picked_variant_fits => tu::picked_variant_fits);
picked_test!(picked_pair_codebook_bits => tu::picked_pair_codebook_bits);
picked_test!(picked_block_read_parity => tu::picked_block_read_parity);
picked_test!(picked_dead_early_out => tu::picked_dead_early_out);

/// Thin grids split K on occupancy, capped at blocks.
#[test]
fn picked_thin_stripes() {
    for (n, k) in [(256u64, 512u64), (256, 2560), (512, 512), (512, 2560)] {
        let g = picked_ffn(1, [64, 1, k, n], false, false);
        tu::check_thin_stripes(&plan(&g), n, k);
    }
}
