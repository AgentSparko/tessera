//! Metal fused DFlash bridge and refine lowering rule.

mod kernel;

use self::kernel::MetalBridge;
use tessera_composites::dflash_bridge::match_metal;

pub(super) mod base {
    use super::{MetalBridge, match_metal};
    use tessera_lower::{Draft, T, Tree, plan_target};

    tessera_kernel_registry::kernel_base! {
        kernel "dflash_bridge_metal";
        abstract {}
        concrete {
            warps: MDB_WARPS = 4, knob 1..=8;
            rn_warps: MDB_RN_WARPS = 0, knob 1..=32, unset;
        }
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let (core, matched) = match_metal(tree, at)?;
        let tune = port.tune(&tree.knobs, &plan_target(tree, matched.rows_hint));
        if !core.check_bounds(&matched, tune.warps(), tune.rn_warps()) {
            return None;
        }
        Some(Ok(vec![Draft::new(
            MetalBridge::new(core, tune),
            matched.reads,
            matched.out_len,
        )]))
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps"]
    }
}

tessera_lower::kernel_module! {
    file = "dflash_bridge_metal.metal",
    base = base,
    rule = "metal_dflash_bridge",
}
