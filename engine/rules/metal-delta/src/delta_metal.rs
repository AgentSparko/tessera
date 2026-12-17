//! Native Metal Gated DeltaNet and causal conv1d over ragged rows.

use tessera_attention::hand::{
    ConvKernels, DeltaKernels, propose_conv as propose_hand_conv,
    propose_delta as propose_hand_delta,
};
use tessera_lower::Backend;
use tessera_lower::{Draft, Source, T, Tree};

const DM_THREADS: usize = 128;
const DM_DEC_THREADS: usize = 256;
const MAX_TAPS: usize = 16;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("slot_chunk.metal"),
    include_str!("delta_metal.metal"),
);
/// Low default guess so Metal prefers native recurrence kernels.
const GUESS: f64 = 1.0e-13;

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

fn conv_entry(taps: usize, dilation: usize) -> Option<&'static str> {
    let hist = (taps - 1) * dilation;
    match (taps, hist) {
        (_, 0) => None,
        (..=4, ..=4) => Some("cm_conv_t4"),
        (..=MAX_TAPS, ..=MAX_TAPS) => Some("cm_conv_rows"),
        _ => None,
    }
}

static METAL_CONV: ConvKernels = ConvKernels {
    name: "conv_metal_rows",
    source: fixed,
    lacks: LACKS,
    guess: GUESS,
    group_bytes: 64,
    entry: conv_entry,
    silu: true,
    bias_silu: false,
};

fn propose_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_hand_conv(&METAL_CONV, tree, at)
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("delta_metal", propose_delta, why = why, lacks = LACKS);
tessera_lower::rule!("conv_metal", propose_conv, why = why, lacks = LACKS);
