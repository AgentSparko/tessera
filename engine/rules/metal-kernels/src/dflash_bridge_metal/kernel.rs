//! Metal kernel wrapper for fused DFlash bridge steps.

use super::{PORT, base};
use tessera_composites::dflash_bridge::{BridgeCore, METAL_ENTRIES};
use tessera_graph::Order;
use tessera_lower::{GUESS, Kernel, Needs};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = METAL_ENTRIES[self.core.kind as usize],
    sizes = [self.core.dims[0], self.core.dims[1], self.core.dims[2], self.core.dims[3]],
    work = self.core.work_elems(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = self.core.accepts(input, form, true),
    emits = self.core.emits(form),
    needs = Needs::metal(
        self.core.threads(self.tune.warps(), self.tune.rn_warps()),
        self.core.smem_bytes(self.tune.warps(), self.tune.rn_warps()),
    ),
    source = PORT.source(self.tune, METAL_ENTRIES[self.core.kind as usize]),
    launches = self.core.launches(step, self.tune.warps(), self.tune.rn_warps()),
    load = self.core.load(self.tune.warps(), self.tune.rn_warps()),
    load_key = self.core.load_key(true, self.tune.warps(), self.tune.rn_warps()),
)]
pub(super) struct MetalBridge {
    core: BridgeCore,
    tune: base::Tune,
}

impl MetalBridge {
    pub(super) const fn new(core: BridgeCore, tune: base::Tune) -> Self {
        Self { core, tune }
    }
}
