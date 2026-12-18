//! JSON lowering cases under `tests/cases` for `tessera-metal-trellis`.

use tessera_kernels as _;
use tessera_metal_trellis as _;

#[test]
fn metal_trellis_cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(&dir, &["picked_trellis_metal", "trellis_metal"]);
}
