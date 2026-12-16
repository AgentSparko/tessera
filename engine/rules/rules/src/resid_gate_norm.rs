//! Vectorized CUDA fused RMSNorm and residual gate prefill kernels.

use crate::resid_gate_small::{
    F_HAS_ADD, F_HAS_INNER, F_HAS_NEXT, F_HAS_POST, F_SAVE_X, RGN_LOCAL, chain_emits_at,
    chain_forms, chain_input_slots, chain_launches, chain_load, chain_name, chain_reads, flags_has,
    flags_io_mode, flags_norm_count, match_rgn, pack_flags,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Shape, Source, Step, T, Tree, load_key};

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
    name = cuda_rgn_name(self),
    sizes = [self.rows, self.width],
    work = self.rows * self.width * (8 + 2 * flags_norm_count(self.flags)),
    needs = needs(Backend::Cuda, RGN_PF_SMEM, RGN_PF_THREADS),
    order = Order::PerConfig,
    accepts = cuda_rgn_accepts,
    emits = cuda_rgn_emits,
    emits_at = cuda_rgn_emits_at,
    source = cuda_rgn_source(self),
    launches = cuda_rgn_launches,
    shape = Shape::grid((self.rows, 1), RGN_PF_THREADS),
    load = cuda_rgn_load,
    load_key = load_key((
        (
            self.rows,
            self.width,
            self.flags,
            self.min_blocks,
            self.fast_math,
            self.stream,
        ),
        (self.eps.map(f32::to_bits), self.forms.map(|f| f.name())),
    )),
    unproven, pdl,
)]
struct CudaResidGateNorm {
    rows: usize,
    width: usize,
    flags: u32,
    eps: [f32; 3],
    forms: [&'static dyn Stored; 9],
    min_blocks: Option<usize>,
    fast_math: bool,
    stream: bool,
}

fn cuda_rgn_name(k: &CudaResidGateNorm) -> &'static str {
    chain_name(
        flags_has(k.flags, F_HAS_INNER),
        flags_has(k.flags, F_HAS_ADD),
        flags_has(k.flags, F_HAS_POST),
        flags_has(k.flags, F_HAS_NEXT),
        flags_has(k.flags, F_SAVE_X),
    )
}

fn cuda_rgn_accepts(k: &CudaResidGateNorm, input: usize, form: &dyn Stored) -> bool {
    chain_input_slots(k.flags, &k.forms)
        .get(input)
        .is_some_and(|(s, _)| s.name() == form.name())
}

fn cuda_rgn_emits(k: &CudaResidGateNorm, form: &dyn Stored) -> bool {
    form.name() == k.forms[7].name()
}

fn cuda_rgn_emits_at(k: &CudaResidGateNorm, output: usize, form: &dyn Stored) -> bool {
    chain_emits_at(k.flags, &k.forms, output, form)
}

fn cuda_rgn_source(k: &CudaResidGateNorm) -> Source {
    let trips = k.width.div_ceil(RGN_PF_ELEMS);
    let entry = match (trips, k.flags & 0xFF, flags_io_mode(k.flags)) {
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

fn cuda_rgn_launches(k: &CudaResidGateNorm, step: &Step) -> Vec<Launch> {
    chain_launches(
        k.rows,
        k.width,
        k.flags,
        &k.eps,
        k.shape().expect("a grid"),
        step,
    )
}

fn cuda_rgn_load(k: &CudaResidGateNorm, _: usize) -> Option<Load> {
    let held = if flags_io_mode(k.flags) == 1 {
        56.0
    } else {
        64.0
    };
    chain_load(
        k.rows,
        k.width,
        k.flags,
        &k.forms,
        RGN_PF_THREADS,
        RGN_PF_SMEM,
        k.width.div_ceil(RGN_PF_ELEMS),
        held,
    )
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (len, rows, width, c) = match_rgn(tree, at)?;
    let tune = ResidGateNormTune::at(&tree.knobs, crate::plan_target(tree, rows));
    check_bounds(rows, width, tune.min_rows(), tune.max_rows())?;
    let forms = chain_forms(tree, at, &c);
    let flags = pack_flags(&c, forms)?;
    let reads = chain_reads(&c);
    let kernel = CudaResidGateNorm {
        rows,
        width,
        flags,
        eps: [c.eps_inner, c.eps_post, c.eps_next],
        forms,
        min_blocks: tune.min_blocks(),
        fast_math: tune.fast_math() != 0,
        stream: tune.stream() != 0,
    };
    let mut draft = Draft::new(kernel, reads, len);
    if let Some(x) = c.save_x {
        draft = draft.also(x, len);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_resid_gate_norm", propose_cuda);
