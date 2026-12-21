//! Picked trellis decode and split-K.

use crate::trellis_metal::{
    DEC_SMEM, GUESS, PickedTune, SK_SMEM, ScaleForm, fixed, lut_smem, picked_accepts,
    picked_scale_args,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::{parse_form_half, parse_mix_half};

const REDUCE_THREADS: usize = 32;
/// Split-K decode entries for books 0 to 4.
const SK_ENTRIES: [&str; 5] = book_row!("pick_sk");

/// Direct, split-K, and grouped fixed-width entries.
macro_rules! fixed_row {
    ($book:literal, $bits:literal) => {
        [
            concat!("tm_pick_", $book, "_", $bits, "_t"),
            concat!("tm_pick_sk_", $book, "_", $bits, "_t"),
            concat!("tm_pickgrp_", $book, "_", $bits, "_t"),
        ]
    };
}

/// Fixed-width entry for direct, split-K, or grouped decode.
pub(crate) fn fixed_pick(book: u32, bits: u32, kind: usize) -> Option<&'static str> {
    const SET: &[(u32, u32, [&str; 3])] = &[
        (1, 4, fixed_row!("mul1", "k2")),
        (1, 6, fixed_row!("mul1", "k3")),
        (1, 8, fixed_row!("mul1", "k4")),
        (2, 4, fixed_row!("pmcgx", "k2")),
        (2, 6, fixed_row!("pmcgx", "k3")),
        (2, 8, fixed_row!("pmcgx", "k4")),
        (3, 4, fixed_row!("pmul1xf16", "k2")),
        (3, 5, fixed_row!("pmul1xf16", "k2p5")),
        (3, 6, fixed_row!("pmul1xf16", "k3")),
        (3, 8, fixed_row!("pmul1xf16", "k4")),
    ];
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[kind])
}

/// Explains why `picked_trellis_metal` declined a trellis site.
pub(crate) fn why_picked(tree: &Tree, at: T) -> Option<String> {
    let (s, _) = Coded::find_capped(tree, at, BLOCK)?;
    let name = s.form.name();
    name.starts_with("trellis").then_some(())?;
    if s.any_bf16() {
        Some("bf16 picked input or output".into())
    } else if s.post > 8 {
        Some(format!("unsupported picked post {}", s.post))
    } else if parse_form_half(name).is_none() && parse_mix_half(name).is_none() {
        Some(format!("unsupported trellis form {name}"))
    } else {
        None
    }
}

/// Chooses the K-split factor for picked expert decode.
pub(crate) fn split_k_picked(tune: PickedTune<'_>, rows: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if let Some(s) = tune.dec_splits() {
        return s.min(ibs);
    }
    if k < tune.dec_split_min_k() {
        return 1;
    }
    let (base, goal, cap) = (
        (n / BLOCK) * rows,
        tune.dec_split_goal(),
        tune.dec_split_cap(),
    );
    if base >= goal {
        return 1;
    }
    let want = goal.div_ceil(base.max(1)).clamp(1, cap).min(ibs);
    (2..=ibs.min(cap))
        .filter(|d| ibs.is_multiple_of(*d))
        .min_by_key(|d| (d.abs_diff(want), *d < want))
        .unwrap_or(want)
}

/// Picked expert matmuls on Metal. Zero `bits` means mixed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_metal_t" } else { "picked_metal" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_accepts(&self.site, self.scales, input, form),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM + if self.site.turned { lut_smem(self.book) } else { 0 }),
    order = Order::PerConfig,
    source = fixed(picked_entry(self)),
    launches = picked_launches,
    load = picked_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.scales,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16),
    )),
)]
pub(crate) struct PickedTrellisMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) scales: [ScaleForm; 2],
}

fn picked_load(p: &PickedTrellisMetal, _: usize) -> Option<Load> {
    let mut load = p.site.load(BLOCK, THREADS);
    if p.site.turned {
        load.reads[3] = p.scales[0].bytes(p.site.rows * p.site.k);
        load.reads[4] = p.scales[1].bytes(p.site.rows * p.site.n);
    }
    Some(load)
}

fn picked_entry(p: &PickedTrellisMetal) -> &'static str {
    if p.site.turned {
        fixed_pick(p.book, p.bits, 0).unwrap_or(book_row!("pickmix")[p.book as usize])
    } else {
        "tm_picked_gen"
    }
}

fn picked_launches(p: &PickedTrellisMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((p.site.n / BLOCK, p.site.rows), THREADS);
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    if p.site.turned {
        args.push(Arg::value(&p.site.cap));
    }
    vec![Launch { args, shape }]
}

/// Split-K partial product for rotated picked experts on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("picked_metal_sk_t"),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = sk_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, SK_SMEM + lut_smem(self.book)),
    order = Order::PerConfig,
    source = fixed(fixed_pick(self.book, self.bits, 1).unwrap_or(SK_ENTRIES[self.book as usize])),
    launches = sk_launches,
    load = sk_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.book,
        self.su,
        self.site.form.name(),
    )),
)]
struct PickedTrellisSkMetal {
    site: Coded,
    bits: u32,
    book: u32,
    splits: usize,
    su: ScaleForm,
}

fn sk_accepts(k: &PickedTrellisSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        3 => k.su.matches(form),
        _ => false,
    }
}

fn sk_load(k: &PickedTrellisSkMetal, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let mut load = Load {
        threads: (s.n / BLOCK) * k.splits * s.rows * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK).div_ceil(k.splits) as f64,
        reads: vec![
            s.form.bytes(out * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * s.rows) as f64,
            k.su.bytes(s.rows * s.k),
        ],
        written: (4 * k.splits * out) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn sk_launches(k: &PickedTrellisSkMetal, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let shape = Shape::grid(((s.n / BLOCK) * k.splits, s.rows), THREADS);
    let mut args = vec![step.read(0), step.read(1), step.read(2), s.su_arg(step, 3)];
    args.push(step.out());
    args.extend([s.rows, s.n, s.k, s.count, s.repeat, s.first].map(Arg::count));
    let su = k.su.code();
    args.extend([Arg::value(&k.bits), Arg::count(k.splits), Arg::value(&su)]);
    vec![Launch { args, shape }]
}

/// Deterministic split-K reduction, Hadamard rotation and post-op for picked experts.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_reduce",
    sizes = [self.site.rows, self.site.n, self.splits, self.site.post as usize + 1],
    work = self.site.rows * self.site.n * self.splits,
    guess = GUESS,
    accepts = red_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(REDUCE_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_reduce"),
    launches = red_launches,
    load = red_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.splits,
        self.site.post,
        self.sv,
    )),
)]
struct MetalPickReduce {
    site: Coded,
    splits: usize,
    sv: ScaleForm,
}

fn red_accepts(r: &MetalPickReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == "u32",
        2 => r.sv.matches(form),
        _ => form.name() == "f32",
    }
}

fn red_load(r: &MetalPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![
        (4 * r.splits * out) as f64,
        (4 * s.rows) as f64,
        r.sv.bytes(out),
    ];
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * out) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &MetalPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let extra = step.read(if s.has_extra() { 3 } else { 0 });
    let mut args = vec![step.read(0), step.read(1), s.sv_arg(step, 2), extra];
    args.push(step.out());
    args.extend([s.rows, s.n, s.count, s.first, r.splits].map(Arg::count));
    args.push(Arg::value(&s.post));
    args.push(Arg::value(&s.cap));
    let sv = r.sv.code();
    args.push(Arg::value(&sv));
    let shape = Shape::grid((s.n / BLOCK, s.rows), REDUCE_THREADS);
    vec![Launch { args, shape }]
}

/// Split-K picked decode drafts: partial matmul followed by rotated reduction.
pub(crate) fn split_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    (bits, book): (u32, u32),
    splits: usize,
) -> Vec<Draft> {
    let sk = PickedTrellisSkMetal {
        site,
        bits,
        book,
        splits,
        su: scales[0],
    };
    let sk_reads = [0, 1, 2, 3].map(|i| Read::Node(reads[i]));
    let mut red_reads = vec![Read::Draft(0), Read::Node(reads[2]), Read::Node(reads[4])];
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    let red = MetalPickReduce {
        site,
        splits,
        sv: scales[1],
    };
    vec![
        Draft::new(sk, sk_reads, splits * site.rows * site.n),
        Draft::new(red, red_reads, site.rows * site.n),
    ]
}
