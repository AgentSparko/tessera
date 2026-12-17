//! Single-CTA vectorized fused RMSNorm and residual gate for CUDA decode.

use tessera_composites::resid_gate::match_resid_gate;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key, sites,
};

pub(crate) const RGN_LOCAL: &[(&str, &str)] = &[(
    "resid_gate_common.cuh",
    include_str!("resid_gate_common.cuh"),
)];
const SRC: &str = include_str!("resid_gate_small.cu");
const THREADS: usize = 1024;
const BLOCK_ELEMS: usize = THREADS * 8;
const SMEM_BYTES: usize = 256;

pub(crate) const MAX_ROWS: usize = 8;
pub(crate) const MIN_WIDTH: usize = 2048;
pub(crate) const MAX_WIDTH: usize = 65_536;

pub(crate) const F_HAS_INNER: u32 = 1 << 0;
pub(crate) const F_INNER_W: u32 = 1 << 1;
pub(crate) const F_HAS_ADD: u32 = 1 << 2;
pub(crate) const F_HAS_POST: u32 = 1 << 3;
pub(crate) const F_POST_W: u32 = 1 << 4;
pub(crate) const F_HAS_NEXT: u32 = 1 << 5;
pub(crate) const F_NEXT_W: u32 = 1 << 6;
pub(crate) const F_SAVE_X: u32 = 1 << 7;

tessera_device::device_module!(
    rgn_small_source,
    rgn_small_source_with = Cuda("resid_gate_small.kernel", SRC, RGN_LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_resid_gate_small" as ResidGateSmallTune;
    max_rows = MAX_ROWS, knob 1..=64;
    fast_math = 1, knob 0..=1;
    wide_cache = 1, knob 0..=1;
}

/// Matched fused RMSNorm and residual gate chain.
pub(crate) struct Chain {
    pub(crate) a: T,
    pub(crate) b: Option<T>,
    pub(crate) resid: T,
    pub(crate) w_inner: Option<T>,
    pub(crate) w_post: Option<T>,
    pub(crate) gate: T,
    pub(crate) w_next: Option<T>,
    pub(crate) eps_inner: f32,
    pub(crate) eps_post: f32,
    pub(crate) eps_next: f32,
    pub(crate) has_inner: bool,
    pub(crate) has_post: bool,
    pub(crate) has_next: bool,
    pub(crate) save_x: Option<T>,
}

struct BranchMatch {
    a: T,
    b: Option<T>,
    w_inner: Option<T>,
    w_post: Option<T>,
    eps_inner: f32,
    eps_post: f32,
    has_inner: bool,
    has_post: bool,
}

impl BranchMatch {
    fn plain(a: T) -> Self {
        Self {
            a,
            b: None,
            w_inner: None,
            w_post: None,
            eps_inner: 0.0,
            eps_post: 0.0,
            has_inner: false,
            has_post: false,
        }
    }

    fn into_chain(
        self,
        resid: T,
        gate: T,
        w_next: Option<T>,
        eps_next: f32,
        has_next: bool,
        save_x: Option<T>,
    ) -> Chain {
        Chain {
            a: self.a,
            b: self.b,
            resid,
            w_inner: self.w_inner,
            w_post: self.w_post,
            gate,
            w_next,
            eps_inner: self.eps_inner,
            eps_post: self.eps_post,
            eps_next,
            has_inner: self.has_inner,
            has_post: self.has_post,
            has_next,
            save_x,
        }
    }
}

fn match_rms(tree: &Tree, t: T, len: usize, width: usize) -> Option<(T, Option<T>, f32)> {
    let site: sites::Stage = tree.site(t)?;
    let (eps, _) = site.rms()?;
    let same = tree.node(site.x).shape == tree.node(t).shape;
    (site.len == len && site.width == width && same)
        .then(|| (site.x, site.operand.map(|(o, _)| o), eps))
}

fn match_add(tree: &Tree, t: T, shape: &[usize]) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Add) || n.args.len() != 2 {
        return None;
    }
    let [u, v] = [n.args[0], n.args[1]];
    (tree.node(u).shape == shape && tree.node(v).shape == shape).then_some((u, v))
}

fn match_branch(tree: &Tree, branch: T, len: usize, width: usize) -> BranchMatch {
    if tree.root(branch) {
        return BranchMatch::plain(branch);
    }
    let Some((post_in, w_post, eps_post)) = match_rms(tree, branch, len, width) else {
        return BranchMatch::plain(branch);
    };
    let mut bm = BranchMatch {
        w_post,
        eps_post,
        has_post: true,
        ..BranchMatch::plain(post_in)
    };
    let shape = tree.node(post_in).shape.clone();
    if !tree.root(post_in)
        && let Some((u, v)) = match_add(tree, post_in, &shape)
    {
        for (normed, other) in [(v, u), (u, v)] {
            if !tree.root(normed)
                && let Some((inner_x, w_inner, eps_inner)) = match_rms(tree, normed, len, width)
            {
                return BranchMatch {
                    a: inner_x,
                    b: Some(other),
                    w_inner,
                    eps_inner,
                    has_inner: true,
                    ..bm
                };
            }
        }
        (bm.a, bm.b) = (u, Some(v));
    }
    bm
}

/// Matches a fused norm and residual gate chain at `at`.
pub(crate) fn match_chain(tree: &Tree, at: T) -> Option<(usize, usize, Chain)> {
    if let Some(site) = tree.site::<sites::Stage>(at)
        && let Some((eps_next, _)) = site.rms()
    {
        let (x, w_next, len, width) = (site.x, site.operand.map(|(o, _)| o), site.len, site.width);
        let [branch, resid, gate] = match_resid_gate(tree, x)?;
        if tree.elements(x) != len || tree.node(x).shape != tree.node(at).shape {
            return None;
        }
        let bm = match_branch(tree, branch, len, width);
        let save_x = tree.root(x).then_some(x);
        return Some((
            len,
            width,
            bm.into_chain(resid, gate, w_next, eps_next, true, save_x),
        ));
    }
    let [branch, resid, gate] = match_resid_gate(tree, at)?;
    let width = *tree.node(at).shape.last()?;
    let len = tree.elements(at);
    let bm = match_branch(tree, branch, len, width);
    bm.has_post.then(|| {
        (
            len,
            width,
            bm.into_chain(resid, gate, None, 0.0, false, None),
        )
    })
}

/// Returns the nine slot forms for a matched chain.
pub(crate) fn chain_forms(tree: &Tree, at: T, c: &Chain) -> [&'static dyn Stored; 9] {
    let f = |t: T| plain(tree.node(t).form);
    let opt_f = |o: Option<T>| o.map_or(F32_FORM, f);
    [
        f(c.a),
        opt_f(c.b),
        f(c.resid),
        opt_f(c.w_inner),
        opt_f(c.w_post),
        f(c.gate),
        opt_f(c.w_next),
        writable(tree.node(at).form),
        c.save_x.map_or(F32_FORM, |x| writable(tree.node(x).form)),
    ]
}

/// Returns the ordered input tensors read by a chain.
pub(crate) fn chain_reads(c: &Chain) -> Vec<T> {
    let mut reads = vec![c.a];
    if let Some(b) = c.b {
        reads.push(b);
    }
    reads.push(c.resid);
    if let Some(wi) = c.w_inner {
        reads.push(wi);
    }
    if let Some(wp) = c.w_post {
        reads.push(wp);
    }
    reads.push(c.gate);
    if let Some(wn) = c.w_next {
        reads.push(wn);
    }
    reads
}

/// Returns the canonical kernel name for a chain shape.
pub(crate) fn chain_name(
    has_inner: bool,
    has_add: bool,
    has_post: bool,
    has_next: bool,
    save_x: bool,
) -> &'static str {
    match (has_inner, has_add, has_post, has_next, save_x) {
        (true, true, true, true, true) => "cuda_norm_add_post_resid_gate_norm_save",
        (true, true, true, true, false) => "cuda_norm_add_post_resid_gate_norm",
        (false, true, true, true, true) => "cuda_add_post_resid_gate_norm_save",
        (false, true, true, true, false) => "cuda_add_post_resid_gate_norm",
        (false, false, true, true, true) => "cuda_post_resid_gate_norm_save",
        (false, false, true, true, false) => "cuda_post_resid_gate_norm",
        (false, false, false, true, true) => "cuda_resid_gate_norm_save",
        (false, false, false, true, false) => "cuda_resid_gate_norm",
        (true, true, true, false, _) => "cuda_norm_add_post_resid_gate",
        (false, true, true, false, _) => "cuda_add_post_resid_gate",
        _ => "cuda_post_resid_gate",
    }
}

/// Returns whether `(rows, width)` fits the single-CTA kernel.
pub(crate) fn check_bounds(rows: usize, width: usize, max_rows: usize) -> bool {
    rows > 0
        && rows <= max_rows
        && (MIN_WIDTH..=MAX_WIDTH).contains(&width)
        && width.is_multiple_of(8)
        && rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .is_some()
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

/// Shared kernel metadata for fused residual gate norm chains.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChainSpec {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) flags: u32,
    pub(crate) eps: [f32; 3],
    pub(crate) forms: [&'static dyn Stored; 9],
}

impl ChainSpec {
    pub(crate) fn from_chain(
        tree: &Tree,
        at: T,
        rows: usize,
        width: usize,
        c: &Chain,
    ) -> Option<(Self, Vec<T>)> {
        let forms = chain_forms(tree, at, c);
        let flags = pack_flags(c, forms)?;
        let spec = Self {
            rows,
            width,
            flags,
            eps: [c.eps_inner, c.eps_post, c.eps_next],
            forms,
        };
        Some((spec, chain_reads(c)))
    }

    pub(crate) fn io_mode(&self) -> u8 {
        flags_io_mode(self.flags)
    }

    pub(crate) fn work(&self) -> usize {
        self.rows * self.width * (8 + 2 * flags_norm_count(self.flags))
    }

    pub(crate) fn name(&self) -> &'static str {
        chain_name(
            flags_has(self.flags, F_HAS_INNER),
            flags_has(self.flags, F_HAS_ADD),
            flags_has(self.flags, F_HAS_POST),
            flags_has(self.flags, F_HAS_NEXT),
            flags_has(self.flags, F_SAVE_X),
        )
    }

    pub(crate) fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        chain_input_slots(self.flags, &self.forms)
            .get(input)
            .is_some_and(|(f, _)| f.name() == form.name())
    }

    pub(crate) fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == self.forms[7].name()
    }

    pub(crate) fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => form.name() == self.forms[7].name(),
            1 if flags_has(self.flags, F_HAS_NEXT) && flags_has(self.flags, F_SAVE_X) => {
                form.name() == self.forms[8].name()
            }
            _ => false,
        }
    }

    pub(crate) fn launches(&self, shape: Shape, step: &Step) -> Vec<Launch> {
        chain_launches(self.rows, self.width, self.flags, &self.eps, shape, step)
    }

    pub(crate) fn load(
        &self,
        threads: usize,
        smem_bytes: usize,
        block_elems: usize,
        held: f64,
    ) -> Option<Load> {
        chain_load(
            self.rows,
            self.width,
            self.flags,
            &self.forms,
            threads,
            smem_bytes,
            self.width.div_ceil(block_elems),
            held,
        )
    }

    pub(crate) fn key(&self) -> ((usize, usize, u32), [u32; 3], [&'static str; 9]) {
        (
            (self.rows, self.width, self.flags),
            self.eps.map(f32::to_bits),
            self.forms.map(|f| f.name()),
        )
    }
}

pub(crate) fn finish_draft<K: Kernel + 'static>(
    kernel: K,
    reads: Vec<T>,
    len: usize,
    save_x: Option<T>,
) -> Vec<Draft> {
    let mut draft = Draft::new(kernel, reads, len);
    if let Some(x) = save_x {
        draft = draft.also(x, len);
    }
    vec![draft]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec.name(),
    sizes = [self.spec.rows, self.spec.width],
    work = self.spec.work(),
    needs = needs(Backend::Cuda, SMEM_BYTES, THREADS),
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = self.spec.emits(form),
    emits_at = self.spec.emits_at(output, form),
    source = rgn_source(self),
    launches = self.spec.launches(self.shape().expect("a grid"), step),
    shape = Shape::grid((self.spec.rows, 1), THREADS),
    load = self.spec.load(
        THREADS,
        SMEM_BYTES,
        BLOCK_ELEMS,
        if self.spec.width > BLOCK_ELEMS { 64.0 } else { 56.0 },
    ),
    load_key = load_key((self.spec.key(), self.fast_math, self.wide_cache)),
    unproven, pdl,
)]
struct CudaResidGateSmall {
    spec: ChainSpec,
    fast_math: bool,
    wide_cache: bool,
}

pub(crate) fn flags_has(flags: u32, bit: u32) -> bool {
    (flags & bit) != 0
}

pub(crate) fn flags_norm_count(flags: u32) -> usize {
    usize::from(flags_has(flags, F_HAS_INNER))
        + usize::from(flags_has(flags, F_HAS_POST))
        + usize::from(flags_has(flags, F_HAS_NEXT))
}

pub(crate) fn flags_io_mode(flags: u32) -> u8 {
    if (flags >> 8) == 0 {
        return 0;
    }
    let act = (1u32 << 8)
        | (u32::from(flags_has(flags, F_HAS_ADD)) << 9)
        | (1u32 << 10)
        | (1u32 << 15)
        | (u32::from(flags_has(flags, F_HAS_NEXT) && flags_has(flags, F_SAVE_X)) << 16);
    let wt = (1u32 << 11) | (1u32 << 12) | (1u32 << 13) | (1u32 << 14);
    if (flags & act) == act && (flags & wt) == 0 {
        1
    } else {
        2
    }
}

pub(crate) fn chain_input_slots(
    flags: u32,
    forms: &[&'static dyn Stored; 9],
) -> Vec<(&'static dyn Stored, bool)> {
    let mut out = vec![(forms[0], true)];
    if flags_has(flags, F_HAS_ADD) {
        out.push((forms[1], true));
    }
    out.push((forms[2], true));
    if flags_has(flags, F_HAS_INNER) && flags_has(flags, F_INNER_W) {
        out.push((forms[3], false));
    }
    if flags_has(flags, F_HAS_POST) && flags_has(flags, F_POST_W) {
        out.push((forms[4], false));
    }
    out.push((forms[5], false));
    if flags_has(flags, F_HAS_NEXT) && flags_has(flags, F_NEXT_W) {
        out.push((forms[6], false));
    }
    out
}

pub(crate) fn chain_launches(
    rows: usize,
    width: usize,
    flags: u32,
    eps: &[f32; 3],
    shape: Shape,
    step: &Step,
) -> Vec<Launch> {
    let dummy = step.read(0);
    let mut idx = 0usize;
    let mut next_read = |present: bool| {
        if present {
            let r = step.read(idx);
            idx += 1;
            r
        } else {
            dummy.clone()
        }
    };
    let a = next_read(true);
    let b = next_read(flags_has(flags, F_HAS_ADD));
    let resid = next_read(true);
    let w_inner = next_read(flags_has(flags, F_HAS_INNER) && flags_has(flags, F_INNER_W));
    let w_post = next_read(flags_has(flags, F_HAS_POST) && flags_has(flags, F_POST_W));
    let gate = next_read(true);
    let w_next = next_read(flags_has(flags, F_HAS_NEXT) && flags_has(flags, F_NEXT_W));
    let save_x = flags_has(flags, F_HAS_NEXT) && flags_has(flags, F_SAVE_X);
    let out = step.out_at(0);
    let out_x = if save_x { step.out_at(1) } else { out.clone() };
    vec![Launch {
        args: vec![
            a,
            b,
            resid,
            w_inner,
            w_post,
            gate,
            w_next,
            out,
            out_x,
            Arg::count(rows),
            Arg::count(width),
            Arg::value(&flags),
            Arg::value(&eps[0]),
            Arg::value(&eps[1]),
            Arg::value(&eps[2]),
        ],
        shape,
    }]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chain_load(
    rows: usize,
    width: usize,
    flags: u32,
    forms: &[&'static dyn Stored; 9],
    threads: usize,
    smem_bytes: usize,
    trips: usize,
    held: f64,
) -> Option<Load> {
    let elems = rows * width;
    let slots = chain_input_slots(flags, forms);
    let reads: Vec<f64> = slots
        .iter()
        .map(|(f, is_row)| f.bytes(if *is_row { elems } else { width }) as f64)
        .collect();
    let save_x = flags_has(flags, F_HAS_NEXT) && flags_has(flags, F_SAVE_X);
    let written = forms[7].bytes(elems) as f64
        + if save_x {
            forms[8].bytes(elems) as f64
        } else {
            0.0
        };
    Some(Load {
        threads: rows * threads,
        group: threads,
        group_bytes: smem_bytes as f64,
        trips: trips as f64,
        trip: Ops {
            float: (14 + 6 * flags_norm_count(flags)) as f64,
            int: 6.0,
            special: 8.0,
            loads: reads.len() as f64,
            stores: if save_x { 2.0 } else { 1.0 },
            width: 16.0,
            fresh: 1.0,
            held,
            ..Ops::default()
        },
        flight: reads.len() as f64 * 8.0,
        reads,
        written,
    })
}

fn rgn_source(k: &CudaResidGateSmall) -> Source {
    let io_mode = k.spec.io_mode();
    let entry = if k.spec.width > BLOCK_ELEMS {
        if io_mode == 0 {
            "cuda_rgn_small_wide_f32"
        } else {
            "cuda_rgn_small_wide_mix"
        }
    } else {
        match (k.spec.flags & 0xFF, io_mode) {
            (0xFF, 1) => "cuda_rgn_small_t1_moe_bf16",
            (0xF8, 1) => "cuda_rgn_small_t1_post_bf16",
            (0x7F, 1) => "cuda_rgn_small_t1_moe_ns_bf16",
            (0x78, 1) => "cuda_rgn_small_t1_post_ns_bf16",
            (0xFC, 1) => "cuda_rgn_small_t1_add_bf16",
            (0xFF, 0) => "cuda_rgn_small_t1_moe_f32",
            (0xF8, 0) => "cuda_rgn_small_t1_post_f32",
            (_, 0) => "cuda_rgn_small_t1_gen_f32",
            _ => "cuda_rgn_small_t1_gen_mix",
        }
    };
    let wide_mode = match k.spec.flags & 0xFF {
        0xFF => 1,
        0xF8 => 2,
        0x7F => 3,
        0x78 => 4,
        0xFC => 5,
        _ => 0,
    };
    let wide_t2 = k.wide_cache
        && k.spec.width > BLOCK_ELEMS
        && k.spec.width <= 2 * BLOCK_ELEMS
        && (io_mode != 2 || wide_mode != 0);
    let defs = [
        ("RGN_FAST_MATH", usize::from(k.fast_math)),
        ("RGN_WIDE_T2", usize::from(wide_t2)),
        ("RGN_WIDE_IO", usize::from(io_mode)),
        ("RGN_WIDE_MODE", wide_mode),
    ];
    rgn_small_source_with(entry, defs)
}

pub(crate) fn pack_flags(c: &Chain, forms: [&'static dyn Stored; 9]) -> Option<u32> {
    debug_assert!(!c.has_inner || c.b.is_some());
    let bits = [
        (c.has_inner, F_HAS_INNER),
        (c.has_inner && c.w_inner.is_some(), F_INNER_W),
        (c.b.is_some(), F_HAS_ADD),
        (c.has_post, F_HAS_POST),
        (c.has_post && c.w_post.is_some(), F_POST_W),
        (c.has_next, F_HAS_NEXT),
        (c.has_next && c.w_next.is_some(), F_NEXT_W),
        (c.has_next && c.save_x.is_some(), F_SAVE_X),
    ];
    let mut flags = bits
        .into_iter()
        .fold(0u32, |acc, (on, bit)| if on { acc | bit } else { acc });
    for (i, fm) in forms.into_iter().enumerate() {
        if plain_bf16(fm)? {
            flags |= 1u32 << (8 + i);
        }
    }
    Some(flags)
}

/// Matches a valid residual gate norm chain.
pub(crate) fn match_rgn(tree: &Tree, at: T) -> Option<(usize, usize, usize, Chain)> {
    let (len, width, c) = match_chain(tree, at)?;
    if width == 0
        || len == 0
        || !len.is_multiple_of(width)
        || (!c.has_inner && !c.has_post && !c.has_next)
    {
        return None;
    }
    Some((len, len / width, width, c))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (len, rows, width, c) = match_rgn(tree, at)?;
    let tune = ResidGateSmallTune::at(&tree.knobs, crate::plan_target(tree, rows));
    check_bounds(rows, width, tune.max_rows()).then_some(())?;
    let (spec, reads) = ChainSpec::from_chain(tree, at, rows, width, &c)?;
    let kernel = CudaResidGateSmall {
        spec,
        fast_math: tune.fast_math() != 0,
        wide_cache: tune.wide_cache() != 0,
    };
    Some(finish_draft(kernel, reads, len, c.save_x))
}

cuda_rule!("cuda_resid_gate_small", propose);
