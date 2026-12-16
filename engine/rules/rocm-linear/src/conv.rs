//! Native ROCm wave32 causal conv1d rule with fused epilogues.

use crate::plan_target;
use tessera_attention::hand::{ConvKernels, propose_conv_with};
use tessera_device::{ROCM_LACKS, rocm_rule};
use tessera_lower::{Draft, GUESS, Source, T, Tree};

const KERNEL: &str = include_str!("conv.cu");

tessera_device::device_module!(pub(crate) rocm_conv_source = Rocm("rocm_conv.kernel", KERNEL));

tessera_kernel_registry::knob_table! {
    kernel "rocm_conv_rows";
    decode_max_rows = 16, knob 0..=64;
    warps, knob 1..=8, unset;
}

fn rocm_conv(entry: &'static str) -> Source {
    Source::rocm(rocm_conv_source(), entry)
}

fn conv_entry(taps: usize, dilation: usize) -> Option<&'static str> {
    match (taps, dilation) {
        (4, 1) => Some("rocm_conv_t4_d1"),
        (4, 3) => Some("rocm_conv_t4_d3"),
        _ => None,
    }
}

static ROCM_CONV: ConvKernels = ConvKernels {
    name: "rocm_conv_rows",
    source: rocm_conv,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: conv_entry,
    silu: true,
    bias_silu: true,
};

fn propose_rocm_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv_with(&ROCM_CONV, tree, at, |rows| {
        let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
        (tune.decode_max_rows(), tune.warps().map(|w| w * 32))
    })
}

rocm_rule!("rocm_conv1d", propose_rocm_conv);
