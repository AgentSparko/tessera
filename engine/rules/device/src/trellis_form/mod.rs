//! Shared trellis form predicates and grouped-tile host math.

mod dense;
pub mod io;

pub use dense::{Dense, MatmulSite, launch_args, match_matmul, match_matmul_with};

use io::BLOCK;
use std::fmt;
use std::marker::PhantomData;
use tessera_graph::{DimName, Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_launch};
use tessera_lower::{
    Arg, Compute, Kernel, Launch, Load, Needs, Shape, Share, Source, Step, T, Term, Tree, UNPROVEN,
};

/// Bytes of one `f32` or `bf16` element.
pub fn elem(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Whether `book` is the `q7x` quad codebook.
pub fn is_q7x(book: u32) -> bool {
    book == tessera_mem::trellis::Q7X_BOOK
}

/// Whether `(k2, book)` needs f16 tiles, not MXFP8.
pub fn is_k2_form(k2: u32, book: u32) -> bool {
    !is_q7x(book)
        && (book == 3 || book == tessera_mem::trellis::MUL1_F16_BOOK || !k2.is_multiple_of(2))
}

/// Whether every `(k2, book)` code runs on MXFP8 tiles.
pub fn mx8_codes(codes: &[(u32, u32)]) -> bool {
    codes.iter().all(|&(k2, book)| !is_k2_form(k2, book))
}

pub fn arg_bits(bits: u32, book: u32) -> u32 {
    if is_q7x(book) || is_k2_form(bits, book) {
        bits
    } else {
        bits / 2
    }
}

pub fn find_matmul(tree: &Tree, at: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return Some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_matmul(tree, arg, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

pub fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    let d = Dense::find_half(tree, at, BLOCK, true)?.ok()?;
    let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
    if tree.compute_at(mm) == Compute::Exact && is_k2_form(d.k2, d.book) {
        return None;
    }
    Some(d)
}

/// As `dense_pick`, also accepting CUDA `q7x` quad forms.
pub fn dense_pick_cuda(tree: &Tree, at: T) -> Option<Dense> {
    let d = Dense::find_cuda(tree, at, BLOCK, true)?.ok()?;
    let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
    if tree.compute_at(mm) == Compute::Exact && (is_k2_form(d.k2, d.book) || is_q7x(d.book)) {
        return None;
    }
    Some(d)
}

/// Upper bound on grouped expert tiles for `rows` routed picks.
pub fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    (rows / bm + count + 1).min(rows)
}

/// Element count of the `r2_pf_group` metadata buffer.
pub fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
}

/// Resolves global expert count from an optional EP share.
pub fn experts_from_share(share: Option<Share>, local: usize) -> usize {
    match share {
        Some(s) if s.axis == 0 => s.whole.max(local),
        Some(s) => s.outer_axis.map_or(local, |a| a[2].max(local)),
        None => local,
    }
}

/// Global expert count across EP ranks for weight `w`.
pub fn global_experts(tree: &Tree, w: T, local: usize) -> usize {
    experts_from_share(tree.share(w), local)
}

/// Active sequence count from plan `Segments`, defaulting to 1.
pub fn batch_seqs(tree: &Tree) -> usize {
    tree.size(DimName::Segments).unwrap_or(1) as usize
}

/// Whether the current plan is continuous-batched (`Segments > 1`).
pub fn is_batched(tree: &Tree) -> bool {
    batch_seqs(tree) > 1
}

/// True when expected rows per expert stays within `max_rpe`.
pub fn rpe_at_most(total_rows: usize, experts: usize, max_rpe: usize) -> bool {
    max_rpe > 0 && total_rows <= experts.saturating_mul(max_rpe)
}

/// Expected active tiles for uniform routing across `experts`.
pub fn exp_active_tiles(total_rows: usize, experts: usize, bm: usize) -> usize {
    if total_rows == 0 || experts == 0 || bm == 0 {
        return 0;
    }
    let e = experts as f64;
    let r = total_rows as f64;
    let occupied = e * (1.0 - (1.0 - 1.0 / e).powf(r));
    let occ_int = occupied.ceil().max(1.0) as usize;
    let per_exp = (r / occupied.max(1.0) / bm as f64).ceil().max(1.0) as usize;
    occ_int
        .saturating_mul(per_exp)
        .clamp(1, max_tiles(total_rows, experts, bm).max(1))
}

/// Inputs for MoE prefill `M_TILE` (`bm`) selection.
#[derive(Clone, Copy, Debug)]
struct PfBmInput {
    total_rows: usize,
    experts: usize,
    mx8: bool,
    batched: bool,
    bm_override: Option<usize>,
    bm16_max_rpe: usize,
    bm32_max_rpe: usize,
    batch_bm16_rpe: usize,
    batch_bm32_rpe: usize,
    bm16_user: bool,
    bm32_user: bool,
    bm_lim_f16: usize,
    mx8_f2: bool,
}

/// Picks prefill tile `bm` by expected rows per expert.
fn select_pf_bm(inp: PfBmInput) -> usize {
    if let Some(v) = inp.bm_override {
        return if v <= 16 {
            16
        } else if v <= 32 {
            32
        } else {
            64
        };
    }
    let lim16 = if inp.batched && !inp.bm16_user {
        inp.bm16_max_rpe.max(inp.batch_bm16_rpe)
    } else {
        inp.bm16_max_rpe
    };
    let lim32 = if inp.batched && !inp.bm32_user {
        inp.bm32_max_rpe.max(inp.batch_bm32_rpe)
    } else {
        inp.bm32_max_rpe
    };
    if rpe_at_most(inp.total_rows, inp.experts, lim16) {
        16
    } else if rpe_at_most(inp.total_rows, inp.experts, lim32)
        || inp.mx8_f2
        || (!inp.mx8 && rpe_at_most(inp.total_rows, inp.experts, inp.bm_lim_f16))
    {
        32
    } else {
        64
    }
}

/// Compact entry point for prefill `bm` selection.
pub fn pick_pf_bm(
    dims: [usize; 3],
    flags: [bool; 5],
    bm_override: Option<usize>,
    lims: [usize; 4],
) -> usize {
    select_pf_bm(PfBmInput {
        total_rows: dims[0],
        experts: dims[1],
        bm_lim_f16: dims[2],
        mx8: flags[0],
        batched: flags[1],
        bm16_user: flags[2],
        bm32_user: flags[3],
        mx8_f2: flags[4],
        bm_override,
        bm16_max_rpe: lims[0],
        bm32_max_rpe: lims[1],
        batch_bm16_rpe: lims[2],
        batch_bm32_rpe: lims[3],
    })
}

/// Returns `(slots, knob_sk)` capped for saturated batched decode.
pub fn batched_sk_cap(
    [ffn, total_rows, experts, max_slots, mats]: [usize; 5],
    [batched, user_sk]: [bool; 2],
    knob_sk: usize,
    [cta_lo, cta_hi]: [usize; 2],
) -> Option<(usize, usize)> {
    if user_sk || !batched || (cta_lo == 0 && cta_hi == 0) {
        return Some((max_slots, knob_sk));
    }
    let exp_slots = exp_active_tiles(total_rows, experts, 8);
    let exp_ctas = (ffn / BLOCK) * mats * exp_slots;
    if cta_hi > 0 && exp_ctas > cta_hi {
        None
    } else if cta_lo > 0 && exp_ctas > cta_lo {
        Some((exp_slots, if knob_sk > 0 { knob_sk.min(2) } else { 2 }))
    } else {
        Some((exp_slots, knob_sk))
    }
}

/// Scales `knob_sk` to fill `cta_target` expected CTAs.
pub fn cta_target_sk(
    [ffn, total_rows, experts, mats]: [usize; 4],
    knob_sk: usize,
    cta_target: usize,
    user_sk: bool,
) -> usize {
    if user_sk || knob_sk <= 1 || cta_target == 0 {
        return knob_sk;
    }
    let exp_slots = exp_active_tiles(total_rows, experts, 8);
    let exp_ctas = (ffn / BLOCK) * mats * exp_slots;
    if exp_ctas == 0 {
        knob_sk
    } else {
        cta_target.div_ceil(exp_ctas).clamp(1, knob_sk)
    }
}

/// Whether ungrouped picked trellis split-K should run.
pub fn allow_split_k(rows: usize, experts: usize, batched: bool, user_sk: bool) -> bool {
    user_sk || !batched || rows < experts.saturating_mul(2)
}

/// Backend hooks for split-K picked trellis reduce kernels.
pub trait PickedReduceBackend: Copy + fmt::Debug + Send + Sync + 'static {
    const NAME: &'static str;
    const FLIGHT: f64;
    const BF16_IO: bool;
    fn needs() -> Needs;
    fn accepts(site: &Coded, input: usize, form: &dyn Stored) -> bool;
    fn source(site: &Coded, min_blocks: Option<usize>) -> Source;
    fn load_key(site: &Coded, ks: usize) -> u64;
}

/// Sums split-K picked trellis partials and applies the epilogue.
#[derive(Clone, Copy, Debug)]
pub struct PickedReduce<B: PickedReduceBackend> {
    pub site: Coded,
    pub ks: usize,
    pub min_blocks: Option<usize>,
    _backend: PhantomData<B>,
}

impl<B: PickedReduceBackend> PickedReduce<B> {
    pub fn new(site: Coded, ks: usize, min_blocks: Option<usize>) -> Self {
        Self {
            site,
            ks,
            min_blocks,
            _backend: PhantomData,
        }
    }
}

impl<B: PickedReduceBackend> Kernel for PickedReduce<B> {
    fn name(&self) -> &'static str {
        B::NAME
    }

    fn sizes(&self) -> Vec<usize> {
        vec![self.site.rows, self.site.n, self.ks]
    }

    fn work(&self, _: usize) -> f64 {
        (self.site.rows * self.site.n * self.ks) as f64
    }

    fn guess(&self) -> f64 {
        UNPROVEN
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        B::accepts(&self.site, input, form)
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        self.site.emits(form)
    }

    fn needs(&self) -> Needs {
        B::needs()
    }

    fn order(&self) -> Order {
        Order::PerConfig
    }

    fn source(&self) -> Source {
        B::source(&self.site, self.min_blocks)
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let s = &self.site;
        let turned = usize::from(s.turned);
        let extra = usize::from(s.has_extra()) * (2 + turned);
        let mut args = vec![
            step.read(0),
            step.read(1),
            s.read_sv(step, 2),
            step.read(extra),
            step.out(),
        ];
        args.extend([s.rows, s.n, s.count, s.first, self.ks, turned].map(Arg::count));
        args.extend([Arg::value(&s.post), Arg::value(&s.cap)]);
        vec![Launch {
            args,
            shape: Shape::grid((s.n / BLOCK, s.rows), 32),
        }]
    }

    fn load(&self, _: usize) -> Option<Load> {
        let s = self.site;
        let out = s.rows * s.n;
        let y_bytes = elem(B::BF16_IO && s.y_bf16) * out;
        let o_bytes = elem(B::BF16_IO && s.o_bf16);
        let extra = match s.post {
            1 => Some(o_bytes * s.n),
            2 | 4 | 7 => Some(o_bytes * out),
            _ => None,
        };
        let sv = s.turned.then_some(4 * out);
        let reads = [Some(4 * out * self.ks), Some(4 * s.rows), sv, extra]
            .into_iter()
            .flatten()
            .map(|b| b as f64)
            .collect();
        Some(Load {
            threads: (s.n / BLOCK) * s.rows * 32,
            group: 32,
            trips: self.ks as f64,
            reads,
            written: y_bytes as f64,
            flight: B::FLIGHT,
            ..Load::default()
        })
    }

    fn load_key(&self) -> Option<u64> {
        Some(B::load_key(&self.site, self.ks))
    }
}

/// Backend hooks for routed expert tile-grouping kernels.
pub trait PickGroupBackend: Copy + fmt::Debug + Send + Sync + 'static {
    const NAME: &'static str;
    const THREADS: usize;
    const EMITS: &'static str;
    const GUESS: f64 = UNPROVEN;
    const SHARED: bool = false;
    const PDL: bool = false;

    fn sizes(rows: usize, count: usize, bm: usize) -> Vec<usize> {
        vec![rows, count, bm]
    }
    fn shape() -> Option<Shape> {
        None
    }
    fn needs() -> Needs;
    fn source() -> Source;
    fn load(rows: usize, count: usize, bm: usize) -> Option<Load>;
    fn load_key(_: usize, _: usize, _: usize, _: usize) -> Option<u64> {
        None
    }
}

/// Groups routed row indices by expert into work tiles.
#[derive(Clone, Copy, Debug)]
pub struct PickGroup<B: PickGroupBackend> {
    pub rows: usize,
    pub count: usize,
    pub first: usize,
    pub bm: usize,
    _backend: PhantomData<B>,
}

impl<B: PickGroupBackend> PickGroup<B> {
    pub fn new(rows: usize, count: usize, first: usize, bm: usize) -> Self {
        Self {
            rows,
            count,
            first,
            bm,
            _backend: PhantomData,
        }
    }
}

impl<B: PickGroupBackend> Kernel for PickGroup<B> {
    fn name(&self) -> &'static str {
        B::NAME
    }

    fn sizes(&self) -> Vec<usize> {
        B::sizes(self.rows, self.count, self.bm)
    }

    fn work(&self, _: usize) -> f64 {
        (self.rows + self.count) as f64
    }

    fn guess(&self) -> f64 {
        B::GUESS
    }

    fn accepts(&self, _: usize, form: &dyn Stored) -> bool {
        form.name() == "u32"
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == B::EMITS
    }

    fn needs(&self) -> Needs {
        B::needs()
    }

    fn order(&self) -> Order {
        Order::PerConfig
    }

    fn source(&self) -> Source {
        B::source()
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        group_launch(
            step,
            [self.rows, self.count, self.first, self.bm],
            B::THREADS,
        )
    }

    fn shape(&self) -> Option<Shape> {
        B::shape()
    }

    fn load(&self, _: usize) -> Option<Load> {
        B::load(self.rows, self.count, self.bm)
    }

    fn load_key(&self) -> Option<u64> {
        B::load_key(self.rows, self.count, self.first, self.bm)
    }

    fn shared(&self) -> bool {
        B::SHARED
    }

    fn pdl(&self) -> bool {
        B::PDL
    }
}
