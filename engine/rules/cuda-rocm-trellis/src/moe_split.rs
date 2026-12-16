//! Split-K decode kernels and knob helpers for `picked_trellis`.

use super::moe::picked_needs;
use super::tune::PickedTune;
use super::{DTR_SMEM, arg_bits, elem, is_k2_form, is_q7x, trellis_source_with};
use crate::{Backend, f32_only, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS, x_accepts};
use tessera_linear::trellis_form::{allow_split_k, global_experts, is_batched};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Knobs, Launch, Load, Read, Shape, Source, Step, T, Tree};

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeKnobs {
    pub chunk: Option<u32>,
    pub min_blocks: Option<u32>,
    pub gen_min_blocks: Option<u32>,
    pub evict: Option<u32>,
    pub pf_min_blocks: Option<u32>,
}

impl DecodeKnobs {
    pub(crate) fn read(knobs: &Knobs, target: Target<'_>) -> Self {
        let tune = PickedTune::at(knobs, target);
        Self {
            chunk: tune.chunk().map(|v| v as u32),
            min_blocks: tune.min_blocks().map(|v| v as u32),
            gen_min_blocks: tune.gen_min_blocks().map(|v| v as u32),
            evict: tune.evict().map(|v| v as u32),
            pf_min_blocks: tune.pf_min_blocks().map(|v| v as u32),
        }
    }
    pub(crate) fn defs(
        self,
        p: PtrPick,
        bm: Option<usize>,
        spec_k2: bool,
    ) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        if let Some(bm) = bm {
            if let Some(mb) = self.pf_min_blocks {
                out.push((pf_blk(p.generic, bm, spec_k2).0, mb as usize));
            }
            return out;
        }
        self.push_plain(&mut out, p.generic);
        out
    }

    /// Appends the defines of an ungrouped entry.
    fn push_plain(self, out: &mut Vec<(&'static str, usize)>, generic: bool) {
        let mb = if generic {
            ("PTR_GEN_MIN_BLOCKS", self.gen_min_blocks)
        } else {
            ("PTR_K3_MIN_BLOCKS", self.min_blocks)
        };
        for (def, val) in [("PTR_CHUNK", self.chunk), ("PTR_EVICT", self.evict), mb] {
            if let Some(v) = val {
                out.push((def, v as usize));
            }
        }
    }

    /// The knobs of a split-K producer.
    fn for_split(self) -> Self {
        Self {
            pf_min_blocks: None,
            ..self
        }
    }
}

pub(crate) fn pf_blk(generic: bool, bm: usize, spec_k2: bool) -> (&'static str, u32) {
    if generic && !spec_k2 {
        ("DTR_GEN_BLK", 2)
    } else {
        match bm {
            8 => ("DTR_T1_BLK", 4),
            16 => ("DTR_T2_BLK", 3),
            _ => ("DTR_T4_BLK", 2),
        }
    }
}

const MAX_SPLIT_MIN_BLOCKS: u32 = 4;
pub fn wide_k2_def(codes: &[(u32, u32)]) -> Option<(&'static str, usize, usize)> {
    const WIDE: [((u32, u32), &str, usize); 3] = [
        ((12, 5), "TRELLIS_K6", 3072),
        ((10, 5), "TRELLIS_K5", 2560),
        ((9, 3), "TRELLIS_K4P5", 2304),
    ];
    WIDE.iter()
        .enumerate()
        .find(|(_, (c, ..))| codes.contains(c))
        .map(|(i, &(_, d, w))| (d, 2 - i, w))
}

/// A picked entry, and whether it is a `_gen` entry.
#[derive(Clone, Copy)]
pub(crate) struct PtrPick {
    pub(crate) entry: &'static str,
    pub(crate) generic: bool,
}

impl PtrPick {
    pub(crate) fn hand(entry: &'static str) -> Self {
        PtrPick {
            entry,
            generic: false,
        }
    }
    pub(crate) fn any(entry: &'static str) -> Self {
        PtrPick {
            entry,
            generic: true,
        }
    }
    /// The hand entry if there is one, else `any`.
    pub(crate) fn or_any(hand: Option<&'static str>, any: &'static str) -> Self {
        hand.map_or(Self::any(any), Self::hand)
    }
}

/// Uniform mcg/mul1/pmul1x k2/k3/k4 entry for `mma.cu`, if any.
macro_rules! book_k_entry {
    ([$($pfx:tt),*], $sfx:literal, $book:expr, $bits:expr) => {
        match ($book, $bits) {
            (0, 4) => Some(concat!($($pfx,)* "k2_mcg", $sfx)),
            (0, 6) => Some(concat!($($pfx,)* "k3_mcg", $sfx)),
            (0, 8) => Some(concat!($($pfx,)* "k4_mcg", $sfx)),
            (1, 4) => Some(concat!($($pfx,)* "k2_mul1", $sfx)),
            (1, 6) => Some(concat!($($pfx,)* "k3_mul1", $sfx)),
            (1, 8) => Some(concat!($($pfx,)* "k4_mul1", $sfx)),
            (4, 4) => Some(concat!($($pfx,)* "k2_pmul1x", $sfx)),
            (4, 6) => Some(concat!($($pfx,)* "k3_pmul1x", $sfx)),
            (4, 8) => Some(concat!($($pfx,)* "k4_pmul1x", $sfx)),
            (6, 3) => Some(concat!($($pfx,)* "k0p75_q7x", $sfx)),
            (6, 4) => Some(concat!($($pfx,)* "k1_q7x", $sfx)),
            (6, 5) => Some(concat!($($pfx,)* "k1p25_q7x", $sfx)),
            _ => None,
        }
    };
}
pub(crate) use book_k_entry;

/// One picked prefill entry and its BF16 variants.
macro_rules! pre_row {
    ($($part:tt),*) => {
        [
            concat!($($part),*),
            concat!($($part,)* "_ob"),
            concat!($($part,)* "_yb"),
            concat!($($part,)* "_yob"),
            concat!($($part,)* "_mwb"),
            concat!($($part,)* "_omwb"),
        ]
    };
}

/// Picked prefill entry rows in `prefill.cu` for `$nt` tile rows.
macro_rules! pre_rows {
    ($nt:literal, $k2:expr, $turned:expr, $book:expr, $bits:expr) => {
        match ($k2, $turned, $book, $bits) {
            (true, _, 3, 9) => pre_row!("ptr_pre", $nt, "_pmul_k9"),
            (true, _, 3, _) => pre_row!("ptr_pre", $nt, "_pmul_k2"),
            (true, _, 5, 12) => pre_row!("ptr_pre", $nt, "_m1f_k12"),
            (true, _, 5, 10) => pre_row!("ptr_pre", $nt, "_m1f_k10"),
            (true, _, 5, _) => pre_row!("ptr_pre", $nt, "_m1f_k2"),
            (true, _, 4, _) => pre_row!("ptr_pre", $nt, "_pmul1x_k2"),
            (true, _, 2, _) => pre_row!("ptr_pre", $nt, "_pmcgx_k2"),
            (true, _, 1, _) => pre_row!("ptr_pre", $nt, "_mul1_f16"),
            (true, _, 6, _) => pre_row!("ptr_pre", $nt, "_q7x_f16"),
            (true, _, _, _) => pre_row!("ptr_pre", $nt, "_mcg_f16"),
            (false, true, 0, 4) => pre_row!("ptr_pre", $nt, "_k2_mcg_t"),
            (false, true, 0, 6) => pre_row!("ptr_pre", $nt, "_k3_mcg_t"),
            (false, true, 0, 8) => pre_row!("ptr_pre", $nt, "_k4_mcg_t"),
            (false, true, 1, 4) => pre_row!("ptr_pre", $nt, "_k2_mul1_t"),
            (false, true, 1, 6) => pre_row!("ptr_pre", $nt, "_k3_mul1_t"),
            (false, true, 1, 8) => pre_row!("ptr_pre", $nt, "_k4_mul1_t"),
            (false, true, 4, 4) => pre_row!("ptr_pre", $nt, "_k2_pmul1x_t"),
            (false, true, 4, 6) => pre_row!("ptr_pre", $nt, "_k3_pmul1x_t"),
            (false, true, 4, 8) => pre_row!("ptr_pre", $nt, "_k4_pmul1x_t"),
            (false, true, 6, 3) => pre_row!("ptr_pre", $nt, "_k0p75_q7x_t"),
            (false, true, 6, 4) => pre_row!("ptr_pre", $nt, "_k1_q7x_t"),
            (false, true, 6, 5) => pre_row!("ptr_pre", $nt, "_k1p25_q7x_t"),
            (false, true, 2, 6) => pre_row!("ptr_pre", $nt, "_t"),
            (false, true, 2, 8) => pre_row!("ptr_pre", $nt, "_k4_t"),
            (false, true, 2, _) => pre_row!("ptr_pre", $nt, "_pmcgx_t"),
            (false, _, _, _) => pre_row!("ptr_pre", $nt, "_gen"),
        }
    };
}

/// Entry variants for picked trellis prefill.
pub(crate) fn pre_entry_row(
    bm: usize,
    k2: bool,
    turned: bool,
    book: u32,
    bits: u32,
) -> [&'static str; 6] {
    if bm == 128 {
        pre_rows!(16, k2, turned, book, bits)
    } else {
        pre_rows!(8, k2, turned, book, bits)
    }
}

/// Defines for one uniform-book entry in `mma.cu`.
pub(crate) fn single_book_only(
    defs: &mut Vec<(&'static str, usize)>,
    site: &Coded,
    bits: u32,
    book: u32,
) {
    if site.turned && matches!(book, 0 | 4) && matches!(bits, 4 | 6 | 8) {
        let k2 = bits as usize;
        defs.extend([
            ("MMA_ONLY_BOOK", book as usize),
            ("MMA_ONLY_K", k2 / 2),
            ("MMA_ONLY_K2", k2),
        ]);
    } else if site.turned && is_q7x(book) && matches!(bits, 3..=5) {
        defs.extend([
            ("MMA_ONLY_BOOK", book as usize),
            ("MMA_ONLY_K2", bits as usize),
        ]);
    }
}

fn split_entry_name(k: &PickedTrellisSplit) -> PtrPick {
    let book = if k.site.turned { k.book } else { u32::MAX };
    match (book, k.bits) {
        (2, 6) => PtrPick::hand("ptr_k3_pmcgx_sk_t"),
        (2, 8) => PtrPick::hand("ptr_k4_pmcgx_sk_t"),
        (2, _) => PtrPick::hand("ptr_pmcgx_sk_t"),
        (b, bits) => PtrPick::or_any(book_k_entry!(["ptr_"], "_sk", b, bits), "ptr_gen_sk"),
    }
}

fn split_source(k: &PickedTrellisSplit) -> Source {
    let p = split_entry_name(k);
    let mut defs = vec![("PTR_ONLY_SPLIT", 1)];
    k.dk.push_plain(&mut defs, p.generic);
    single_book_only(&mut defs, &k.site, k.bits, k.book);
    trellis_source_with(p.entry, io_defs(defs, k.site.x_bf16, false, false))
}

fn split_accepts(k: &PickedTrellisSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.site.x_bf16, form),
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        3 => k.site.turned && form.name() == "f32",
        _ => false,
    }
}

/// Fills per-K-block decode trip ops and occupancy bounds for `picked_trellis`.
pub(crate) fn apply_decode_trip(site: Coded, load: &mut Load) {
    let block_bytes = site.form.bytes(BLOCK * BLOCK) as f64 / THREADS as f64;
    load.group_bytes = DTR_SMEM as f64;
    load.flight = block_bytes;
    load.trip.fresh = 1.0;
    load.trip.loads = 1.0;
    load.trip.width = block_bytes;
    load.trip.decode = (BLOCK * BLOCK / THREADS) as f64;
    load.trip.float = (BLOCK * BLOCK / THREADS) as f64;
    load.trip.bf16_flops = (2 * BLOCK * BLOCK / THREADS) as f64;
    load.trip.shared = 1.0;
    load.trip.held = 64.0;
}

pub(super) fn split_load(k: &PickedTrellisSplit, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let x_bytes = elem(s.x_bf16) * (s.rows / s.repeat) * s.k;
    let mut reads = vec![
        s.form.bytes(out * s.k) as f64,
        x_bytes as f64,
        (4 * s.rows) as f64,
    ];
    if s.turned {
        reads.push((4 * s.rows * s.k) as f64);
    }
    let mut load = Load {
        threads: (s.n / BLOCK) * k.ks * s.rows * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK).div_ceil(k.ks) as f64,
        reads,
        written: (4 * out * k.ks) as f64,
        ..Load::default()
    };
    apply_decode_trip(s, &mut load);
    Some(load)
}

fn split_launches(k: &PickedTrellisSplit, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let shape = Shape::grid(((s.n / BLOCK) * k.ks, s.rows), THREADS);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        s.read_su(step, 3),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.k, s.count, s.repeat, s.first].map(Arg::count));
    args.extend([
        Arg::value(&arg_bits(k.bits, k.book)),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::count(k.ks),
    ]);
    crate::one_launch(args, shape)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_trellis_sk_t" } else { "picked_trellis_sk" }),
    sizes = [self.site.rows, self.site.n, self.site.k, self.ks],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = split_accepts,
    emits = f32_only,
    needs = picked_needs(false),
    order = Order::PerConfig,
    source = split_source(self),
    launches = split_launches,
    load = split_load,
    load_key = tessera_lower::load_key((
        [self.site.rows, self.site.n, self.site.k, self.site.count, self.site.repeat, self.ks],
        (self.site.turned, self.site.x_bf16, self.dk.evict, self.site.form.name()),
    )),
    unproven,
)]
/// Split-K partial producer for ungrouped picked trellis decode.
pub(super) struct PickedTrellisSplit {
    pub(super) site: Coded,
    pub(super) bits: u32,
    pub(super) book: u32,
    pub(super) ks: usize,
    pub(super) dk: DecodeKnobs,
}

fn reduce_source(k: &PickedTrellisReduce) -> Source {
    let mut defs = vec![("PTR_ONLY_REDUCE", 1)];
    if let Some(mb) = k.min_blocks {
        defs.push(("PTR_RED_MIN_BLOCKS", mb as usize));
    }
    let s = &k.site;
    trellis_source_with("ptr_split_reduce", io_defs(defs, false, s.y_bf16, s.o_bf16))
}

fn reduce_accepts(k: &PickedTrellisReduce, input: usize, form: &dyn Stored) -> bool {
    let s = &k.site;
    let ex_idx = 2 + usize::from(s.turned);
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        2 if s.turned => form.name() == "f32",
        i if i == ex_idx && s.has_extra() => x_accepts(s.o_bf16, form),
        _ => false,
    }
}

pub(super) fn reduce_load(k: &PickedTrellisReduce, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let y_bytes = elem(s.y_bf16) * out;
    let o_bytes = elem(s.o_bf16);
    let extra = match s.post {
        1 => Some(o_bytes * s.n),
        2 | 4 | 7 => Some(o_bytes * out),
        _ => None,
    };
    let sv = s.turned.then_some(4 * out);
    let reads = [Some(4 * out * k.ks), Some(4 * s.rows), sv, extra]
        .into_iter()
        .flatten()
        .map(|b| b as f64)
        .collect();
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: k.ks as f64,
        reads,
        written: y_bytes as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn reduce_launches(k: &PickedTrellisReduce, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let turned = usize::from(s.turned);
    let extra = usize::from(s.has_extra()) * (2 + turned);
    let mut args = vec![
        step.read(0),
        step.read(1),
        s.read_sv(step, 2),
        step.read(extra),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.count, s.first, k.ks, turned].map(Arg::count));
    args.extend([Arg::value(&s.post), Arg::value(&s.cap)]);
    crate::one_launch(args, Shape::grid((s.n / BLOCK, s.rows), 32))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_reduce",
    sizes = [self.site.rows, self.site.n, self.ks],
    work = self.site.rows * self.site.n * self.ks,
    accepts = reduce_accepts,
    emits = self.site.emits(form),
    needs = needs(Backend::Cuda, 0, 32),
    order = Order::PerConfig,
    source = reduce_source(self),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        [self.site.rows, self.site.n, self.ks],
        (self.site.turned, self.site.post, self.site.y_bf16, self.site.o_bf16),
    )),
    unproven,
)]
/// Sums split-K picked trellis partials and applies the picked epilogue.
pub(super) struct PickedTrellisReduce {
    pub(super) site: Coded,
    pub(super) ks: usize,
    pub(super) min_blocks: Option<u32>,
}

fn make_split(
    tune: &PickedTune<'_>,
    site: Coded,
    bits: u32,
    book: u32,
    dk: DecodeKnobs,
    reads: &[T],
    ks: usize,
) -> [Draft; 2] {
    let split = PickedTrellisSplit {
        site,
        bits,
        book,
        ks,
        dk: dk.for_split(),
    };
    let reduce = PickedTrellisReduce {
        site,
        ks,
        min_blocks: tune.reduce_min_blocks().map(|v| v as u32),
    };
    let mut split_reads = vec![
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        Read::Node(reads[2]),
    ];
    if site.turned {
        split_reads.push(Read::Node(reads[3]));
    }
    let mut red_reads = vec![Read::Draft(0), Read::Node(reads[2])];
    if site.turned {
        red_reads.push(Read::Node(reads[4]));
    }
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    [
        Draft::new(split, split_reads, site.rows * site.n * ks),
        Draft::new(reduce, red_reads, site.rows * site.n),
    ]
}

pub(crate) fn propose_split(
    tree: &Tree,
    site: Coded,
    bits: u32,
    book: u32,
    dk: DecodeKnobs,
    reads: &[T],
    base: Draft,
) -> Result<Option<Vec<Draft>>, String> {
    if is_k2_form(bits, book) {
        return Ok(None);
    }
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, site.rows));
    let ex = global_experts(tree, reads[1], site.count);
    if !allow_split_k(site.rows, ex, is_batched(tree), tune.split_k().is_some()) {
        return Ok(None);
    }
    let max_blks = tune.split_k_max_blocks();
    let base_blks = (site.n / BLOCK) * site.rows;
    if max_blks > 0 && base_blks > max_blks {
        return Ok(None);
    }
    let ibs = site.k / BLOCK;
    let probe = PickedTrellisSplit {
        site,
        bits,
        book,
        ks: 1,
        dk,
    };
    let (name, blocks) = if split_entry_name(&probe).generic {
        ("gen_min_blocks", dk.gen_min_blocks)
    } else {
        ("min_blocks", dk.min_blocks)
    };
    let big = blocks.filter(|&mb| mb > MAX_SPLIT_MIN_BLOCKS);
    if let Some(want_ks) = tune.split_k() {
        if want_ks > ibs {
            return Err(format!(
                "split_k={want_ks} (requires at most {ibs} K blocks)"
            ));
        }
        if want_ks <= 1 {
            return Ok(None);
        }
        if let Some(mb) = big {
            let most = MAX_SPLIT_MIN_BLOCKS;
            return Err(format!("{name}={mb} (split-K requires at most {most})"));
        }
        return Ok(Some(
            make_split(&tune, site, bits, book, dk, reads, want_ks).to_vec(),
        ));
    }
    // Split-K kernels cannot take a larger user block count.
    if ibs < 2 || big.is_some() {
        return Ok(None);
    }
    let mut choices = Vec::new();
    for ks in [2usize, 4, 8] {
        if ks <= ibs && ibs.is_multiple_of(ks) && base_blks * ks <= 1024 {
            choices.push(ks);
        }
    }
    if choices.is_empty() {
        return Ok(None);
    }
    let mut drafts = Vec::with_capacity(1 + 2 * choices.len());
    drafts.push(base.choice(0));
    for (i, ks) in choices.into_iter().enumerate() {
        let [s, r] = make_split(&tune, site, bits, book, dk, reads, ks);
        let way = i + 1;
        drafts.push(s.choice(way));
        drafts.push(r.choice(way));
    }
    Ok(Some(drafts))
}
