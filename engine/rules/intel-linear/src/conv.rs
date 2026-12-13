//! Intel Xe2 causal conv1d and depthwise conv2d rules.

use tessera_attention::hand::{ConvKernels, propose_conv};
use tessera_device::Backend;
use tessera_graph::Order;
use tessera_linear::{DwSpec, dwconv_spec};
use tessera_lower::{Draft, GUESS, Kernel, Needs, Shape, Source, T, Tree, load_key};

const KERNEL: &str = include_str!("conv.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const DW_THREADS: usize = 256;

static INTEL_CONV: ConvKernels = ConvKernels {
    name: "intel_conv_rows",
    source: |entry| Source::only(Backend::Intel, KERNEL, entry),
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: |taps, dilation| match (taps, dilation) {
        (4, 1) => Some("intel_conv_t4_d1"),
        (4, 3) => Some("intel_conv_t4_d3"),
        _ => None,
    },
    silu: true,
    bias_silu: false,
};

fn propose_intel_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv(&INTEL_CONV, tree, at)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_dwconv",
    sizes = [self.0.batch * self.0.pixels, self.0.channels, self.0.taps],
    work = self.0.total() * self.0.taps,
    accepts = self.0.accepts(input, form),
    emits = form.name() == self.0.out_form().name(),
    needs = Needs {
        lanes: 0,
        group_threads: DW_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    },
    order = Order::PerConfig,
    source = Source::only(Backend::Intel, KERNEL, "intel_dwconv"),
    launches = self.0.launches(step, DW_THREADS),
    shape = Shape::grid((self.0.total().div_ceil(DW_THREADS), 1), DW_THREADS),
    load = self.0.load(DW_THREADS),
    load_key = load_key(self.0.key()),
    unproven,
)]
struct IntelDwConv(DwSpec);

fn propose_intel_dwconv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (spec, reads) = dwconv_spec(tree, at)?;
    Some(vec![Draft::new(IntelDwConv(spec), reads, spec.total())])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_conv1d", propose_intel_conv);
tessera_device::device_rule!(INTEL_LACKS, "intel_dwconv", propose_intel_dwconv);
