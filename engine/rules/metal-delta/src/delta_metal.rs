//! Native Metal Gated DeltaNet kernels over ragged rows.

use tessera_attention::hand::{DeltaKernels, propose_delta as propose_hand_delta};
use tessera_lower::Backend;
use tessera_lower::{Draft, Source, T, Tree};

const DM_THREADS: usize = 128;
const DM_DEC_THREADS: usize = 256;
pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
pub(crate) const SOURCE: &str = concat!(
    include_str!("slot_chunk.metal"),
    include_str!("delta_metal.metal"),
);
/// Low default guess so Metal prefers native recurrence kernels.
pub(crate) const GUESS: f64 = 1.0e-13;

fn fixed(entry: &'static str) -> Source {
    Source::metal(SOURCE, entry)
}

static METAL_DELTA: DeltaKernels = DeltaKernels {
    name: "delta_metal_rows",
    source: fixed,
    lacks: LACKS,
    guess: GUESS,
    entries: ["dm_dec_128", "dm_delta_128", "dm_delta_64"],
    groups: [[DM_DEC_THREADS, 128], [DM_THREADS, 32]],
};

fn propose_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_hand_delta(&METAL_DELTA, tree, at)
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("delta_metal", propose_delta, why = why, lacks = LACKS);
