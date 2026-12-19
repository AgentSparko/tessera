//! JSON lowering cases under `tests/cases` for `tessera-metal-linear`.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

#[test]
fn metal_linear_cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(
        &dir,
        &[
            "block_metal",
            "fewrow_metal",
            "lanes_metal",
            "mm_metal",
            "moe_metal",
            "stacked_metal",
            "tensor_mm_metal",
            "tiled_metal",
        ],
    );
}
