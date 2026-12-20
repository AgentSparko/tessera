//! Blackwell high-occupancy MXFP8 prefill prep and matmul rules.

mod multi;
mod swiglu;

#[cfg(test)]
pub(crate) use multi::check_multi_bounds;

use crate::bf16_n256;
use tessera_cuda_kernels::hc_norm_fold;
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, EPI_SIGMOID, has_bias2,
    has_other,
};
use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::{DType, Op, Order, Select, Stage};
use tessera_linear::io::{PrepSpec, epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::GatherRows;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

struct PrefillSite {
    mat: T,
    b: MatmulBase,
    ks: usize,
    inline_x: bool,
    has_siblings: bool,
    wide_min_rows: usize,
    planar_min_rows: usize,
    strip: [usize; 2],
    evict: Option<u32>,
    prep_blk: Option<u32>,
    mm_blk: Option<u32>,
    red_blk: Option<u32>,
    fold: bool,
    swiglu_prep: bool,
}

impl MmDims for PrefillSite {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pick_split_k(
    base: usize,
    min_base: usize,
    target: usize,
    chunks: usize,
    min_div: usize,
    max_ks: usize,
    m: usize,
    n: usize,
) -> usize {
    if base == 0 || base >= min_base || chunks < 4 {
        return 1;
    }
    let out_bytes = m.saturating_mul(n).saturating_mul(4).max(1);
    let by_l2 = (8 * 1024 * 1024) / out_bytes;
    let cap = (chunks / min_div).min(max_ks).min(by_l2).max(1);
    (target / base).clamp(1, cap)
}

fn pick_sk(m: usize, n: usize, k: usize, min_groups: usize, target: usize) -> usize {
    let base = m.div_ceil(128) * n.div_ceil(128);
    pick_split_k(base, min_groups, target, k / 128, 4, 8, m, n)
}

pub(crate) fn mm_prefill_launches(
    step: &Step,
    shape: Shape,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1)];
    if ks == 1 && mode != 0 {
        let pick = |ok, i| step.read(if ok { i } else { 0 });
        args.extend([pick(has_other(mode), 2), pick(has_bias2(mode), 3)]);
    }
    args.extend([step.out(), Arg::count(m), Arg::count(n), Arg::count(k)]);
    if ks > 1 {
        args.push(Arg::count(ks));
    } else if mode != 0 {
        args.push(Arg::value(&mode));
    }
    vec![Launch { args, shape }]
}

/// Split-K reduction kernel for prefill matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mxfp8 { "cuda_mm_mxfp8_reduce" } else { "cuda_mm_bf16_n256_reduce" },
    sizes = [self.m, self.n, self.ks],
    work = (self.m as f64) * (self.n as f64) * (self.ks as f64),
    accepts = if input == 0 { form.name() == "f32" } else { epi_accepts(self.mode, input, 1, self.o_bf16, form) },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        fp16_tile: !self.mxfp8,
        mxfp8_tile: self.mxfp8,
        ..needs(Backend::Cuda, 0, 256)
    },
    order = Order::PerConfig,
    source = split_red_source(self),
    launches = split_red_launches,
    shape = Shape::grid(((self.m * (self.n / 4)).div_ceil(256), 1), 256),
    load = split_red_load,
    load_key = load_key((self.mxfp8, self.m, self.n, self.ks, self.mode, self.y_bf16, self.o_bf16, self.min_blocks)),
    row_plan = self.mxfp8.then_some(tessera_lower::RowPlan { rows: self.m, align: 1, min_rows: 1, row_reads: if has_other(self.mode) && epilogue::per_out(self.mode) { 2 } else { 0 }, packed_reads: 1, packed_writes: 0, stream_reads: 0, stream_writes: 0 }),
    slice_rows = Some((tessera_lower::KernelRef::new(Self { m: rows, ks: (self.ks * self.m.div_ceil(rows)).min(self.max_ks), ..*self }), Vec::new())),
    unproven,
)]
struct CudaSplitReduce {
    mxfp8: bool,
    m: usize,
    n: usize,
    ks: usize,
    max_ks: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    min_blocks: Option<u32>,
}

fn split_red_source(r: &CudaSplitReduce) -> Source {
    let defs = io_defs(
        r.min_blocks.map(|v| ("CBF_RED_MIN_BLK", v as usize)),
        false,
        r.y_bf16,
        r.o_bf16,
    );
    let entry = match r.mode {
        0 => "cuda_bf16_red_plain",
        EPI_SIGMOID => "cuda_bf16_red_sig",
        _ => "cuda_bf16_red_epi",
    };
    bf16_n256::bf16_n256_source_with(entry, defs)
}

fn split_red_launches(r: &CudaSplitReduce, step: &Step) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let args = vec![
        step.read(0),
        pick(has_other(r.mode), 1),
        pick(has_bias2(r.mode), 2),
        step.out(),
        Arg::count(r.m),
        Arg::count(r.n),
        Arg::count(r.ks),
        Arg::value(&r.mode),
    ];
    vec![Launch {
        args,
        shape: r.shape().expect("a grid"),
    }]
}

fn split_red_load(r: &CudaSplitReduce, _: usize) -> Option<Load> {
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    push_epi_reads(&mut reads, r.mode, r.o_bf16, r.m, r.n);
    let groups = (r.m * (r.n / 4)).div_ceil(256);
    Some(Load {
        threads: groups * 256,
        group: 256,
        trips: r.ks as f64,
        reads,
        written: (y_elem * r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

pub fn split_red_draft(
    mxfp8: bool,
    m: usize,
    n: usize,
    ks: [usize; 2],
    epi: &Epi,
    partial_draft: usize,
    min_blocks: Option<u32>,
) -> Draft {
    let red = CudaSplitReduce {
        mxfp8,
        m,
        n,
        ks: ks[0],
        max_ks: ks[1],
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        min_blocks,
    };
    let reads = [Read::Draft(partial_draft)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    Draft::new(red, reads, m * n)
}

pub(crate) const SRC: &str = include_str!("../mxfp8_prefill.cu");
const SMEM_256: usize = 81_952;
const SMEM_256_K32: usize = 94_240;
pub(crate) const SMEM_128: usize = 37_936;
pub(crate) const SMEM_128_FLAT: usize = 41_120;
pub(crate) const SMEM_128_K32: usize = 46_128;
const MIN_ROWS_256: usize = 256;
const MIN_ROWS_128: usize = 128;
const MIN_GROUPS_256: usize = 48;
const MIN_GROUPS_128: usize = 48;
const TARGET_SK_GROUPS: usize = 96;

pub(crate) const fn is_k32(k: usize) -> bool {
    !k.is_multiple_of(256)
}

pub(crate) const fn is_k64(k: usize) -> bool {
    !k.is_multiple_of(256) && k.is_multiple_of(64)
}

pub(crate) const fn smem_128(k: usize) -> usize {
    if is_k32(k) && !is_k64(k) {
        SMEM_128_K32
    } else {
        SMEM_128
    }
}

const fn smem_256(k: usize) -> usize {
    if is_k32(k) { SMEM_256_K32 } else { SMEM_256 }
}

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = ((u32::MAX as usize / 33) * 32) & !255;

tessera_device::device_module!(
    pub(crate) mxfp8_prefill_source,
    pub(crate) mxfp8_prefill_source_with = Cuda(
        "mxfp8_prefill.kernel",
        SRC,
        crate::PREFILL_UTIL
    )
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_mm_mxfp8_prefill" as PrefillTune;
    evict, knob 0..=1, unset;
    min_rows_256 = MIN_ROWS_256, knob 64..=4096;
    min_rows_128 = MIN_ROWS_128, knob 16..=4096;
    wide_min_rows_128 = MIN_ROWS_128, knob 16..=4096;
    min_groups_256 = MIN_GROUPS_256, knob 1..=1024;
    min_groups_128 = MIN_GROUPS_128, knob 1..=1024;
    target_sk_groups = TARGET_SK_GROUPS, knob 1..=1024;
    inline_max_n = 0, knob 0..=4096;
    prep_min_blocks, knob 1..=8, unset;
    mm128_min_blocks, knob 1..=2, unset;
    red_min_blocks, knob 1..=8, unset;
    inline_max_n = 1024, chip "sm_121";
    min_rows_256 = 385, chip "sm_121";
    wide_min_rows_128 = 385, chip "sm_121";
    min_groups_128 = 192, chip "sm_120";
    target_sk_groups = 376, chip "sm_120";
    fold = 1, knob 0..=1;
    flat_prep = 0, knob 0..=2;
    swiglu_prep = 1, knob 0..=1;
    planar_min_rows = 32, knob 16..=4096;
}

pub struct PrefillKnobs {
    pub min_rows_128: usize,
    pub min_groups_128: usize,
    pub target_sk_groups: usize,
    pub evict: Option<u32>,
    pub prep_blk: Option<u32>,
    pub mm_blk: Option<u32>,
    pub red_blk: Option<u32>,
    pub flat_prep: u8,
}

pub fn prefill_knobs(tree: &Tree, rows: usize) -> PrefillKnobs {
    let t = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = PrefillTune::at(&tree.knobs, t);
    let opt = |v: Option<usize>| v.map(|x| x as u32);
    PrefillKnobs {
        min_rows_128: tune.min_rows_128(),
        min_groups_128: tune.min_groups_128(),
        target_sk_groups: tune.target_sk_groups(),
        evict: opt(tune.evict()),
        prep_blk: opt(tune.prep_min_blocks()),
        mm_blk: opt(tune.mm128_min_blocks()),
        red_blk: opt(tune.red_min_blocks()),
        flat_prep: tune.flat_prep() as u8,
    }
}

pub(crate) fn pre_len(m: usize, k: usize) -> usize {
    m.div_ceil(128) * (k.div_ceil(128) * 128) * 33
}

pub(crate) fn flat_prep_len(m: usize, k: usize) -> usize {
    m * (k / 4) + (m * (k / 32)).div_ceil(4)
}

pub(crate) fn flat_row_words(m: usize, k: usize) -> usize {
    m * (k / 4 + k / 128)
}

/// Multi-rank pre-gather row-interleaved MXFP8 prep descriptor.
#[derive(Clone, Copy)]
pub struct FlatGather {
    pub x_own: T,
    pub local_m: usize,
    pub start_words: usize,
    pub local_words: usize,
    pub total_words: usize,
}

/// Matches a rank-gathered activation whose readers all consume flat MXFP8.
pub fn flat_gather_info(
    tree: &Tree,
    x_all: T,
    m: usize,
    k: usize,
    x_bf16: bool,
) -> Option<FlatGather> {
    let (ranks, rank, _) = tree.overlap_info(1024, 1)?;
    if !k.is_multiple_of(512) || !m.is_multiple_of(ranks) || m < prefill_knobs(tree, m).min_rows_128
    {
        return None;
    }
    if tree.outputs.iter().any(|&(o, _)| o == x_all) {
        return None;
    }
    let xnode = tree.node(x_all);
    if xnode.term != Term::Stage(Stage::GatherRows) || xnode.args.len() != 1 {
        return None;
    }
    let x_own = xnode.args[0];
    if tree.node(x_own).form.name() != xnode.form.name()
        || tessera_device::form_bf16(tree.node(x_own).form) != Some(x_bf16)
    {
        return None;
    }
    let local_m = m / ranks;
    if local_m == 0
        || tree.node(x_own).shape.first() != Some(&local_m)
        || tree.elements(x_own) != local_m.checked_mul(k)?
        || check_bounds(local_m, 16, k, 1).is_none()
        || check_bounds(m, 16, k, 1).is_none()
    {
        return None;
    }
    let row_words = k / 4 + k / 128;
    let local_words = local_m.checked_mul(row_words)?;
    let total_words = m.checked_mul(row_words)?;
    u32::try_from(local_words).ok()?;
    let start_words = rank.checked_mul(local_words)?;
    let readers = tree.readers_of(x_all);
    if readers.is_empty() {
        return None;
    }
    let (mut mx8_cnt, mut mx8_forms): (usize, Option<(&str, &str)>) = (0, None);
    for u in readers {
        let n = tree.node(u);
        if n.term != Term::Op(Op::Matmul)
            || n.args.first() != Some(&x_all)
            || tree.compute_at(u) != Compute::Bf16
        {
            return None;
        }
        let &rhs = n.args.get(1)?;
        let rnode = tree.node(rhs);
        let is_mx8 = matches!(rnode.form.name(), "mxfp8" | "mxfp8p")
            && rnode
                .shape
                .first()
                .is_some_and(|&rn| rn >= 16 && rn.is_multiple_of(16));
        let is_mx4 = rnode.term == Term::Op(Op::Select(Select::Gather))
            && rnode.args.len() == 2
            && !tree
                .readers_of(u)
                .into_iter()
                .any(|v| matches!(tree.node(v).term, Term::Op(Op::Mix(_))))
            && rnode.args.first().is_some_and(|&w| {
                let wn = tree.node(w);
                matches!(wn.form.name(), "mxfp4" | "mxfp4p")
                    && wn.shape.len() == 3
                    && wn.shape[1].is_multiple_of(64)
                    && tree.elements(rnode.args[1]) >= wn.shape[0].saturating_mul(6)
            });
        if is_mx8 {
            let pair = (rnode.form.name(), n.form.name());
            if mx8_forms.is_some_and(|p| p != pair)
                || !matches!(pair.1, "bf16" | "f32")
                || tree.outputs.iter().any(|&(o, _)| o == u)
            {
                return None;
            }
            mx8_forms = Some(pair);
            mx8_cnt += 1;
        } else if !is_mx4 {
            return None;
        }
    }
    if mx8_cnt != 0 && !multi::MULTI_COUNTS.contains(&mx8_cnt) {
        return None;
    }
    Some(FlatGather {
        x_own,
        local_m,
        start_words,
        local_words,
        total_words,
    })
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn prep_grid(m: usize, k: usize, flat: bool) -> (usize, usize) {
    if flat {
        (k / 128, m.div_ceil(32))
    } else {
        (k.div_ceil(128), m.div_ceil(128) * 4)
    }
}

pub fn check_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m)
        && (16..=MAX_N).contains(&n)
        && (1..=MAX_K).contains(&k)
        && ks > 0
        && ks <= k.div_ceil(128)
        && n.is_multiple_of(16)
        && k.is_multiple_of(32);
    if !ok {
        return None;
    }
    let (mb128, out_elems) = (m.div_ceil(128), m.checked_mul(n)?);
    let kp = k.div_ceil(128).checked_mul(128)?;
    n.checked_mul((k / 32).checked_mul(33)?)?;
    let x_elems = mb128.checked_mul(128)?.checked_mul(kp)?;
    x_elems.checked_mul(4)?;
    (x_elems / 128).checked_mul(33)?.checked_mul(4)?;
    out_elems.checked_mul(ks)?.checked_mul(4)?;
    u16::try_from(mb128.checked_mul(4)?).ok()?;
    u32::try_from(n.div_ceil(128).checked_mul(mb128)?).ok()?;
    i32::try_from(n.div_ceil(128).checked_mul(ks)?).ok()?;
    i32::try_from((out_elems / 4).div_ceil(256)).ok()?;
    for v in [m, n, k, kp, ks, (k / 32) * 33] {
        u32::try_from(v).ok()?;
    }
    Some(())
}

/// Streaming MXFP8 activation quantizer (tiled, flat, or row-interleaved).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match self.flat { 3 => "cuda_mm_mxfp8_swiglu_prep", 2 => "cuda_mm_mxfp8_flat_row_prep", 1 => "cuda_mm_mxfp8_flat_prep", _ => "cuda_mm_mxfp8_prep" },
    sizes = [self.spec.m, self.spec.k],
    work = (self.spec.m as f64) * (self.spec.k as f64),
    accepts = x_accepts(self.spec.x_bf16, form),
    emits = if self.flat == 1 { u32_only(self, form) } else { f32_only(self, form) },
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, if matches!(self.flat, 1 | 2) { 0 } else { 128 }, 256)
    },
    order = Order::PerConfig,
    source = prep_source(&self.spec, self.flat),
    launches = prep_launches,
    shape = Shape::grid(prep_grid(self.spec.m, self.spec.k, matches!(self.flat, 1 | 2)), 256),
    load = prep_load,
    load_key = load_key((self.flat, self.limit, self.spec.load_key())),
    shared,
    row_plan = matches!(self.flat, 0 | 3).then_some(tessera_lower::RowPlan { rows: self.spec.m, align: 128, min_rows: 128, row_reads: if self.flat == 3 { 3 } else { 1 }, packed_reads: 0, packed_writes: 1, stream_reads: 0, stream_writes: 0 }),
    slice_rows = matches!(self.flat, 0 | 3).then(|| (tessera_lower::KernelRef::new(Self { spec: PrepSpec { m: rows, evict: if rows <= 512 { self.spec.evict.or(Some(0)) } else { self.spec.evict }, ..self.spec }, flat: self.flat, limit: self.limit }), vec![pre_len(rows, self.spec.k)])),
    unproven,
)]
pub(super) struct CudaMxfp8Prep {
    pub(super) spec: PrepSpec,
    pub(super) flat: u8,
    pub(super) limit: u32,
}

fn prep_source(p: &PrepSpec, flat: u8) -> Source {
    let defs = [
        p.evict.map(|v| ("CMX_EVICT", v as usize)),
        p.min_blocks.map(|v| ("CMX_PREP_MIN_BLK", v as usize)),
        (matches!(flat, 0 | 3) && is_k32(p.k)).then_some(("CMX_K32", 1)),
    ]
    .into_iter()
    .flatten();
    let entry = match flat {
        3 => "cuda_mxfp8_swiglu_prep",
        2 => "cuda_mxfp8_flat_row_prep",
        1 => "cuda_mxfp8_flat_prep",
        _ => "cuda_mxfp8_prep",
    };
    mxfp8_prefill_source_with(entry, io_defs(defs, p.x_bf16, false, false))
}

fn prep_launches(p: &CudaMxfp8Prep, step: &Step) -> Vec<Launch> {
    let shape = p.shape().expect("a grid");
    if p.flat == 3 {
        let lim = f32::from_bits(p.limit);
        let args = vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(p.spec.m),
            Arg::count(p.spec.k),
            Arg::value(&lim),
        ];
        return vec![Launch { args, shape }];
    }
    vec![Launch::plain(step, &[p.spec.m, p.spec.k], shape)]
}

fn prep_load(p: &CudaMxfp8Prep, _: usize) -> Option<Load> {
    let (gx, gy) = prep_grid(p.spec.m, p.spec.k, matches!(p.flat, 1 | 2));
    // Flat prep writes shared output to global memory.
    let written = match p.flat {
        2 => (4 * flat_row_words(p.spec.m, p.spec.k)) as f64,
        1 => (4 * flat_prep_len(p.spec.m, p.spec.k)) as f64,
        _ => 0.0,
    };
    let mut load = p.spec.load(gx * gy, written)?;
    if p.flat == 3
        && let Some(&first) = load.reads.first()
    {
        load.reads.push(first);
    }
    Some(load)
}

/// Blackwell MXFP8 prefill matmul (256x128 3-stage or 128x128 occ=2).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.big { "cuda_mm_mxfp8_256x128" } else if self.ks > 1 { "cuda_mm_mxfp8_128_sk" } else { "cuda_mm_mxfp8_128" },
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = match input { 0 if self.inline_x => x_accepts(self.x_bf16, form), 0 => form.name() == "f32", 1 => form.name() == if self.w_f32 { "f32" } else { self.form.name() }, _ => epi_accepts(self.mode, input, 2, self.o_bf16, form) },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs { mxfp8_tile: true, dynamic_shared: if self.big { smem_256(self.k) } else { 0 }, ..needs(Backend::Cuda, if self.big { 0 } else { smem_128(self.k) }, if self.big { 512 } else { 256 }) },
    order = Order::PerConfig,
    source = mm128_source(mm_entry(self), self.k, [self.inline_x && self.x_bf16, self.y_bf16, self.o_bf16, self.form.name() == "mxfp8p", false, self.big], self.min_blocks, self.inline_x.then_some(self.evict).flatten()),
    launches = mm_prefill_launches(step, self.shape().expect("a grid"), self.m, self.n, self.k, self.ks, self.mode),
    shape = Shape::grid((self.n.div_ceil(128) * self.ks, self.m.div_ceil(if self.big { 256 } else { 128 })), if self.big { 512 } else { 256 }),
    load = mm_load,
    load_key = load_key((self.big, self.m, self.n, self.k, self.ks, self.mode, [self.y_bf16, self.o_bf16, self.w_f32, self.inline_x, self.x_bf16], self.evict, self.form.name(), self.min_blocks)),
    row_plan = (!self.w_f32).then_some(tessera_lower::RowPlan { rows: self.m, align: if self.big { 256 } else { 128 }, min_rows: self.strip[0], row_reads: u16::from(self.inline_x) | if self.ks == 1 && has_other(self.mode) && epilogue::per_out(self.mode) { 4 } else { 0 }, packed_reads: u16::from(!self.inline_x), packed_writes: u16::from(self.ks > 1), stream_reads: 0, stream_writes: 0 }),
    slice_rows = { let ks = if self.ks > 1 { (self.ks * self.m.div_ceil(rows)).min(self.strip[1]) } else { 1 }; check_bounds(rows, self.n, self.k, ks).map(|()| (tessera_lower::KernelRef::new(Self { m: rows, ks, ..*self }), vec![ks * rows * self.n])) },
    unproven,
)]
pub struct CudaMxfp8Mm {
    pub big: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ks: usize,
    pub strip: [usize; 2],
    pub mode: u32,
    pub y_bf16: bool,
    pub o_bf16: bool,
    pub w_f32: bool,
    pub inline_x: bool,
    pub x_bf16: bool,
    pub evict: Option<u32>,
    pub form: &'static dyn Stored,
    pub min_blocks: Option<u32>,
}

pub(crate) fn mm128_source(
    entry: &'static str,
    k: usize,
    [x_bf16, y_bf16, o_bf16, planar, flat_row, big]: [bool; 6],
    min_blocks: Option<u32>,
    evict: Option<u32>,
) -> Source {
    let defs = [
        min_blocks.map(|v| ("CMX_128_MIN_BLK", v as usize)),
        is_k32(k).then_some(("CMX_K32", 1)),
        (!big && is_k64(k)).then_some(("CMX_K64", 1)),
        evict.map(|v| ("CMX_EVICT", v as usize)),
        planar.then_some(("CMX_PLANAR", 1)),
        flat_row.then_some(("CMX_FLAT_ROW", 1)),
    ];
    mxfp8_prefill_source_with(
        entry,
        io_defs(defs.into_iter().flatten(), x_bf16, y_bf16, o_bf16),
    )
}

fn mm_entry(k: &CudaMxfp8Mm) -> &'static str {
    let planar = k.form.name() == "mxfp8p";
    macro_rules! pick {
        ($s:literal) => {
            if planar {
                concat!("cuda_mxfp8p_", $s)
            } else {
                concat!("cuda_mxfp8_", $s)
            }
        };
    }
    match (k.big, k.inline_x, k.ks > 1, k.mode == 0) {
        (true, _, _, true) => pick!("256x128_plain"),
        (true, _, _, false) => pick!("256x128_epi"),
        (false, true, true, _) => pick!("128_in_sk"),
        (false, true, false, true) => pick!("128_in_plain"),
        (false, true, false, false) => pick!("128_in_epi"),
        (false, false, true, _) => pick!("128_sk"),
        (false, false, false, true) => pick!("128_plain"),
        (false, false, false, false) => pick!("128_epi"),
    }
}

pub(crate) fn prefill_base_load(
    groups: usize,
    group: usize,
    reads: Vec<f64>,
    (trips, written, held, loads): (f64, f64, f64, f64),
) -> Load {
    let mut load = Load {
        threads: groups * group,
        group,
        trips,
        reads,
        written,
        flight: 1024.0,
        ..Load::default()
    };
    (
        load.trip.fresh,
        load.trip.held,
        load.trip.loads,
        load.trip.width,
    ) = (1.0, held, loads, 16.0);
    load
}

pub(crate) fn y_bytes(ks: usize, bf16: bool) -> usize {
    if ks > 1 {
        4 * ks
    } else {
        4 >> usize::from(bf16)
    }
}

fn mm_load(k: &CudaMxfp8Mm, _: usize) -> Option<Load> {
    let (bm, group, shared) = if k.big {
        (256, 512, 4.0)
    } else {
        (128, 256, 0.0)
    };
    let groups = k.n.div_ceil(128) * k.ks * k.m.div_ceil(bm);
    let y_elem = y_bytes(k.ks, k.y_bf16);
    let x_read = if k.inline_x {
        ((if k.x_bf16 { 2 } else { 4 }) * k.m * k.k) as f64
    } else {
        (4 * pre_len(k.m, k.k)) as f64
    };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, x_read];
    // Model sw=8 weight-group re-reads across M-tile waves.
    let m_tiles = k.m.div_ceil(bm);
    if k.ks == 1 && m_tiles > 1 {
        let w_grp = k.form.bytes(k.n.min(1024) * k.k) as f64;
        reads.resize(reads.len() + k.n.div_ceil(1024) * (m_tiles / 2), w_grp);
    }
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let stats = (
        (k.k / 32) as f64 * 0.5 / k.ks as f64,
        (y_elem * k.m * k.n) as f64,
        112.0,
        10_240.0 / (group as f64 * 16.0),
    );
    let mut load = prefill_base_load(groups, group, reads, stats);
    load.group_bytes = (if k.big { smem_256(k.k) } else { smem_128(k.k) }) as f64;
    (load.trip.shared, load.trip.fp8_flops) = (shared, (2 * bm * 128 * 64 / group) as f64);
    Some(load)
}

fn pick_site(tree: &Tree, mat: T, big: bool) -> Option<PrefillSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    let planar = b.form.name() == "mxfp8p" && b.k.is_multiple_of(256);
    if b.x_mx8 || !(planar || b.form.name() == "mxfp8") || b.n < if big { 256 } else { 16 } {
        return None;
    }
    let tune = PrefillTune::at(
        &tree.knobs,
        Target {
            rows: b.m as u64,
            chip: &tree.chip,
        },
    );
    let (bm, min_rows, mg) = if big {
        (256, tune.min_rows_256(), tune.min_groups_256())
    } else {
        (128, tune.min_rows_128(), tune.min_groups_128())
    };
    let planar_min = tune.planar_min_rows();
    let min_rows = if !big && planar {
        min_rows.min(planar_min)
    } else {
        min_rows
    };
    if b.m < min_rows || (big && b.m.div_ceil(256) * b.n.div_ceil(128) < mg) {
        return None;
    }
    let ks = if big {
        1
    } else {
        pick_sk(b.m, b.n, b.k, mg, tune.target_sk_groups())
    };
    check_bounds(b.m, b.n, b.k, ks)?;
    let gm = if big || b.k >= 1024 {
        mg.div_ceil(b.n.div_ceil(128)) * bm
    } else {
        min_rows
    };
    let strip = [
        min_rows.max(if ks > 1 { 256 } else { gm }),
        (b.k / 512).min(8).max(ks),
    ];
    let has_siblings = tree.readers_of(b.x).into_iter().any(|u| {
        u != mat
            && tree.node(u).term == Term::Op(Op::Matmul)
            && tree.node(u).args.first() == Some(&b.x)
            && tree
                .node(u)
                .args
                .get(1)
                .is_some_and(|&w| tree.node(w).form.name() == b.form.name())
    });
    if tune.flat_prep() >= 2
        && has_siblings
        && flat_gather_info(tree, b.x, b.m, b.k, b.x_bf16).is_some()
    {
        return None;
    }
    let swiglu_prep = tune.swiglu_prep() == 1;
    let inline_x = !big
        && !is_k32(b.k)
        && b.k >= 512
        && b.n <= tune.inline_max_n()
        && !has_siblings
        && !(swiglu_prep && swiglu::has_swiglu(tree, b.x, b.m, b.k));
    let opt = |v: Option<usize>| v.map(|x| x as u32);
    Some(PrefillSite {
        mat,
        b,
        ks,
        inline_x,
        has_siblings,
        wide_min_rows: tune.wide_min_rows_128(),
        planar_min_rows: planar_min,
        strip,
        evict: opt(tune.evict()),
        prep_blk: opt(tune.prep_min_blocks()),
        mm_blk: (!big).then(|| opt(tune.mm128_min_blocks())).flatten(),
        red_blk: (ks > 1).then(|| opt(tune.red_min_blocks())).flatten(),
        fold: tune.fold() == 1,
        swiglu_prep,
    })
}

pub fn epi_supported(tree: &Tree, at: T, mat: T, epi: &Epi) -> bool {
    if epi.y_mx8 || epi.o_mx8 || epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return false;
    }
    epi.mode == 0
        || (tree.node(mat).form.name() == "f32"
            && tree.node(at).args.iter().all(|&a| {
                a == mat
                    || Some(a) == epi.other
                    || Some(a) == epi.bias2
                    || tree.node(a).form.name() == "f32"
            }))
}

fn make_prep_draft(x: T, spec: PrepSpec, flat: u8) -> Draft {
    let words = match flat {
        2 => flat_row_words(spec.m, spec.k),
        1 => flat_prep_len(spec.m, spec.k),
        _ => pre_len(spec.m, spec.k),
    };
    Draft::new(
        CudaMxfp8Prep {
            spec,
            flat,
            limit: 0,
        },
        [Read::Node(x)],
        words,
    )
}

pub fn prep_draft_for(
    x: T,
    m: usize,
    k: usize,
    x_bf16: bool,
    evict: Option<u32>,
    min_blocks: Option<u32>,
) -> Draft {
    let spec = PrepSpec {
        m,
        k,
        x_bf16,
        evict,
        min_blocks,
    };
    make_prep_draft(x, spec, 0)
}

pub fn flat_prep_draft_for(
    x: T,
    m: usize,
    k: usize,
    x_bf16: bool,
    evict: Option<u32>,
    min_blocks: Option<u32>,
) -> Draft {
    let spec = PrepSpec {
        m,
        k,
        x_bf16,
        evict,
        min_blocks,
    };
    make_prep_draft(x, spec, 1)
}

/// Shared `[local_flat_row_prep, gather_rows]` drafts replacing `x_all`.
pub fn flat_gather_drafts(
    fg: FlatGather,
    k: usize,
    x_bf16: bool,
    evict: Option<u32>,
    min_blocks: Option<u32>,
) -> [Draft; 2] {
    let spec = PrepSpec {
        m: fg.local_m,
        k,
        x_bf16,
        evict,
        min_blocks,
    };
    let prep = make_prep_draft(fg.x_own, spec, 2);
    let gather = GatherRows {
        len: fg.total_words,
        start: fg.start_words,
        wire: DType::F32,
        bf16: false,
    };
    [prep, Draft::new(gather, [Read::Draft(0)], fg.total_words)]
}

fn prep_draft(s: &PrefillSite) -> Draft {
    prep_draft_for(s.b.x, s.b.m, s.b.k, s.b.x_bf16, s.evict, s.prep_blk)
}

fn mm_kernel(s: &PrefillSite, big: bool, ks: usize, epi: Option<&Epi>) -> CudaMxfp8Mm {
    CudaMxfp8Mm {
        big,
        m: s.b.m,
        n: s.b.n,
        k: s.b.k,
        ks,
        strip: s.strip,
        mode: epi.map_or(0, |e| e.mode),
        y_bf16: epi.is_some_and(|e| e.y_bf16),
        o_bf16: epi.is_some_and(|e| e.o_bf16),
        w_f32: false,
        inline_x: !big && s.inline_x,
        x_bf16: s.b.x_bf16,
        evict: s.evict,
        form: s.b.form,
        min_blocks: s.mm_blk,
    }
}

/// Each prep as its own launch, or in the producer.
fn with_prep(tree: &Tree, s: &PrefillSite, rest: Vec<Draft>) -> Vec<Draft> {
    let dims = (s.b.m, s.b.k, pre_len(s.b.m, s.b.k));
    let fold = hc_norm_fold(tree, s.b.x, dims).filter(|_| s.fold);
    let swiglu = swiglu::swiglu_draft(tree, s).filter(|_| s.swiglu_prep);
    let firsts = [Some(prep_draft(s)), fold, swiglu].into_iter().flatten();
    let way = |(c, first)| {
        std::iter::once(first)
            .chain(rest.clone())
            .map(move |d: Draft| d.choice(c))
    };
    firsts.enumerate().flat_map(way).collect()
}

fn direct_draft(tree: &Tree, s: &PrefillSite, epi: &Epi, big: bool) -> Vec<Draft> {
    let inline = !big && s.inline_x;
    let x_read = if inline {
        Read::Node(s.b.x)
    } else {
        Read::Draft(0)
    };
    let reads = [x_read, Read::Node(s.b.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    let mm = Draft::new(mm_kernel(s, big, 1, Some(epi)), reads, s.b.m * s.b.n);
    if inline {
        vec![mm]
    } else {
        with_prep(tree, s, vec![mm])
    }
}

fn propose_256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, |tr, m| pick_site(tr, m, true))?;
    epi_supported(tree, at, site.mat, &epi).then(|| direct_draft(tree, &site, &epi, true))
}

fn propose_128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (s, epi) = match_mm_site(tree, at, |tr, m| pick_site(tr, m, false))?;
    if !epi_supported(tree, at, s.mat, &epi) {
        return None;
    }
    let code = epilogue::code(epi.mode);
    let mx8_epi = !epi.y_mx8
        && !epi.o_mx8
        && !has_bias2(epi.mode)
        && !(EPI_GELU_TANH..=EPI_BIAS_ADD).contains(&code)
        && code != EPI_BIAS_SILU;
    let planar_ok = s.b.form.name() == "mxfp8p" && s.b.m >= s.planar_min_rows;
    if !is_k32(s.b.k)
        && !planar_ok
        && s.b.k >= 1024
        && s.b.n > 512
        && s.b.m < s.wide_min_rows
        && !s.has_siblings
        && mx8_epi
    {
        return None;
    }
    if s.ks > 1 {
        let x_read = if s.inline_x {
            Read::Node(s.b.x)
        } else {
            Read::Draft(0)
        };
        let mm = Draft::new(
            mm_kernel(&s, false, s.ks, None),
            [x_read, Read::Node(s.b.w)],
            s.ks * s.b.m * s.b.n,
        );
        let pd = usize::from(!s.inline_x);
        let red = split_red_draft(true, s.b.m, s.b.n, [s.ks, s.strip[1]], &epi, pd, s.red_blk);
        return Some(if s.inline_x {
            vec![mm, red]
        } else {
            with_prep(tree, &s, vec![mm, red])
        });
    }
    Some(direct_draft(tree, &s, &epi, false))
}

cuda_rule!("cuda_mm_mxfp8_256x128", propose_256);
cuda_rule!("cuda_mm_mxfp8_128", propose_128);
