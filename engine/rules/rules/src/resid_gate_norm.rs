//! Vectorized CUDA fused RMSNorm and residual gate prefill kernels.

use crate::resid_gate_small::{ChainSpec, RGN_LOCAL, finish_draft, match_rgn};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::{Draft, Kernel, Shape, Source, T, Tree, load_key};

const RGN_PF_SRC: &str = include_str!("resid_gate_norm.cu");
const RGN_PF_THREADS: usize = 512;
const RGN_PF_ELEMS: usize = RGN_PF_THREADS * 8;
const RGN_PF_SMEM: usize = 128;

pub(crate) const MIN_ROWS: usize = 9;
pub(crate) const MAX_WIDTH: usize = 2 * RGN_PF_ELEMS;

tessera_device::device_module!(
    rgn_pf_source,
    rgn_pf_source_with = Cuda("resid_gate_norm.kernel", RGN_PF_SRC, RGN_LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_resid_gate_norm" as ResidGateNormTune;
    min_rows = MIN_ROWS, knob 1..=64;
    max_rows = 0, knob 0..=65536;
    min_blocks, knob 1..=2, unset;
    fast_math = 1, knob 0..=1;
    stream = 1, knob 0..=1;
}

/// Validates prefill `(rows, width)` bounds and returns trip count.
pub(crate) fn check_bounds(
    rows: usize,
    width: usize,
    min_rows: usize,
    max_rows: usize,
) -> Option<usize> {
    if rows < min_rows
        || (max_rows != 0 && rows > max_rows)
        || width == 0
        || !width.is_multiple_of(8)
        || width > MAX_WIDTH
        || u32::try_from(rows).is_err()
    {
        return None;
    }
    rows.checked_mul(width)?.checked_mul(4)?;
    Some(width.div_ceil(RGN_PF_ELEMS))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec.name(),
    sizes = [self.spec.rows, self.spec.width],
    work = self.spec.work(),
    needs = needs(Backend::Cuda, RGN_PF_SMEM, RGN_PF_THREADS),
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = self.spec.emits(form),
    emits_at = self.spec.emits_at(output, form),
    source = cuda_rgn_source(self),
    launches = self.spec.launches(self.shape().expect("a grid"), step),
    shape = Shape::grid((self.spec.rows, 1), RGN_PF_THREADS),
    load = self.spec.load(
        RGN_PF_THREADS,
        RGN_PF_SMEM,
        RGN_PF_ELEMS,
        if self.spec.io_mode() == 1 { 56.0 } else { 64.0 },
    ),
    load_key = load_key((self.spec.key(), self.min_blocks, self.fast_math, self.stream)),
    unproven, pdl,
)]
struct CudaResidGateNorm {
    spec: ChainSpec,
    min_blocks: Option<usize>,
    fast_math: bool,
    stream: bool,
}

fn cuda_rgn_source(k: &CudaResidGateNorm) -> Source {
    let trips = k.spec.width.div_ceil(RGN_PF_ELEMS);
    let entry = match (trips, k.spec.flags & 0xFF, k.spec.io_mode()) {
        (1, 0xFF, 1) => "cuda_rgn_pf_t1_moe_bf16",
        (1, 0xF8, 1) => "cuda_rgn_pf_t1_post_bf16",
        (1, _, 0) => "cuda_rgn_pf_t1_gen_f32",
        (1, _, _) => "cuda_rgn_pf_t1_gen_mix",
        (_, 0xFF, 1) => "cuda_rgn_pf_t2_moe_bf16",
        (_, 0xF8, 1) => "cuda_rgn_pf_t2_post_bf16",
        (_, 0x7F, 1) => "cuda_rgn_pf_t2_moe_ns_bf16",
        (_, 0x78, 1) => "cuda_rgn_pf_t2_post_ns_bf16",
        (_, 0xFC, 1) => "cuda_rgn_pf_t2_add_bf16",
        (_, 0xFF, 0) => "cuda_rgn_pf_t2_moe_f32",
        (_, 0xF8, 0) => "cuda_rgn_pf_t2_post_f32",
        (_, 0x7F, 0) => "cuda_rgn_pf_t2_moe_ns_f32",
        (_, 0x78, 0) => "cuda_rgn_pf_t2_post_ns_f32",
        (_, 0xFC, 0) => "cuda_rgn_pf_t2_add_f32",
        (_, 0xFF, _) => "cuda_rgn_pf_t2_moe_mix",
        (_, 0xF8, _) => "cuda_rgn_pf_t2_post_mix",
        (_, 0x7F, _) => "cuda_rgn_pf_t2_moe_ns_mix",
        (_, 0x78, _) => "cuda_rgn_pf_t2_post_ns_mix",
        (_, 0xFC, _) => "cuda_rgn_pf_t2_add_mix",
        _ => "cuda_rgn_pf_t2_gen_mix",
    };
    let mut defs = vec![
        ("RGN_FAST_MATH", usize::from(k.fast_math)),
        ("RGN_STREAM", usize::from(k.stream)),
    ];
    if let Some(mb) = k.min_blocks
        && entry != "cuda_rgn_pf_t2_gen_mix"
    {
        defs.push(("RGN_PF_MIN_BLOCKS", mb));
    }
    rgn_pf_source_with(entry, defs)
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (len, rows, width, c) = match_rgn(tree, at)?;
    let tune = ResidGateNormTune::at(&tree.knobs, crate::plan_target(tree, rows));
    check_bounds(rows, width, tune.min_rows(), tune.max_rows())?;
    let (spec, reads) = ChainSpec::from_chain(tree, at, rows, width, &c)?;
    let kernel = CudaResidGateNorm {
        spec,
        min_blocks: tune.min_blocks(),
        fast_math: tune.fast_math() != 0,
        stream: tune.stream() != 0,
    };
    Some(finish_draft(kernel, reads, len, c.save_x))
}

cuda_rule!("cuda_resid_gate_norm", propose_cuda);
