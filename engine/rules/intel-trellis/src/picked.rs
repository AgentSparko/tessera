//! Picked EXLR8 decode over gathered expert matrices.

use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

use crate::decode::{dense_flags, red_cost};
use crate::standalone::standalone_pre_eligible;
use crate::{
    BLOCK, INTEL_LACKS, PICKED_ENTRY, PICKED_SLM, PICKED_SPLIT_SLM, THREADS, parse_book,
    picked_fold_meta, picked_meta, prefill_half_ok,
};

tessera_lower::knob_table! {
    kernel "intel_trellis_picked" as PickedTune;
    // The generic trellis rules keep every plan while off.
    on = 0, knob 0..=1;
    // The picked walk ships on the `0xe223` chip entry.
    on = 1, chip "0xe223";
    k_stripes = 16, knob 1..=64;
    min_wgs = 512, knob 1..=512;
    group_bytes = 32768, knob 4096..=524288;
    tile_read = 1, knob 0..=1;
    // The two-path narrow stays while this is 0.
    narrow = 0, knob 0..=1;
    // The single-path narrow ships on the `0xe223` chip entry.
    narrow = 1, chip "0xe223";
    // The one-row entries stay while this is 0.
    fold = 0, knob 0..=1;
    // Same-expert rows share one walk on the `0xe223` chip entry.
    fold = 1, chip "0xe223";
}

/// Weight bytes one group reads per 128-channel block.
const PICKED_BLOCK_BYTES: usize = 8 * 16 * 4;

/// Runtime kill switch for the picked decode kernels.
pub(crate) const PICKED_KILL: &str = "TESSERA_DISABLE_TRELLIS_PICKED";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the picked decode kernels"
)]
fn picked_allowed() -> bool {
    std::env::var_os(PICKED_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// The `on` knob at the plan target.
fn picked_on(tree: &Tree, rows: usize) -> bool {
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    tune.on() == 1 && picked_allowed()
}

/// Runtime kill switch for the expert-bucketed multi-row fold.
pub(crate) const PICKED_FOLD_KILL: &str = "TESSERA_DISABLE_TRELLIS_PICKED_FOLD";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the picked fold"
)]
fn fold_allowed() -> bool {
    std::env::var_os(PICKED_FOLD_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// Rows one fold tile carries through its expert's weight stream.
const PICKED_FOLD_BM: usize = 4;

/// Group memory of one fold group: staged rows and ids.
fn picked_fold_slm(bm: usize) -> usize {
    bm * 128 * 4 + (4 * bm).next_multiple_of(32)
}

/// Tokens whose picks one site decodes, from the ids.
fn site_tokens(tree: &Tree, ids: T, picks: usize, repeat: usize) -> usize {
    match tree.node(ids).shape.as_slice() {
        [tokens, _] => *tokens,
        _ => picks / repeat.max(1),
    }
}

/// Rows of one fold tile, zero for the split walk.
fn picked_fold_rows(tune: &PickedTune, k2: u32, stripes: usize, tokens: usize) -> usize {
    // The fold copies the three-bit split walk: it needs stripes.
    let fits = k2 == 6 && stripes > 1 && tokens > 1;
    usize::from(tune.fold() != 0 && fold_allowed() && fits) * PICKED_FOLD_BM
}

/// Bytes one thread waits on at a time.
const PICKED_FLIGHT_TILES: f64 = 4.0;

/// Minimum stripes for deep grids over thin columns.
const PICKED_THIN_STRIPE_FLOOR: usize = 3;

/// Max column blocks considered thin for stripe floor.
const PICKED_THIN_COLS: usize = 8;

/// Minimum K-blocks before applying the stripe floor.
const PICKED_FLOOR_BLOCKS: usize = 16;

/// K-stripes for one picked decode: thin grids split K.
pub(crate) fn picked_stripes(
    tune: &PickedTune,
    k: usize,
    n: usize,
    repeat: usize,
    k2: u32,
) -> usize {
    // Every group keeps its weight stream inside `group_bytes`.

    // The count stays at or below the block count.

    // `min_wgs` is the occupancy target: 512 work-groups default.

    // `repeat` is the single-token pick count, shared by a verify.

    // Callers cap the grid axis with `picked_stripe_cap(rows)`.
    let base_rows = repeat.max(1);
    let blocks = (k >> 7).max(1);
    let groups = (n / BLOCK).max(1) * base_rows;
    // Blocks per stripe from the per-group weight budget.
    let per_block = PICKED_BLOCK_BYTES.saturating_mul(k2 as usize).max(1);
    let per_stripe = (tune.group_bytes() / per_block).max(1);
    // Occupancy of a thin grid, at most the block count.
    let occupancy = tune
        .min_wgs()
        .div_ceil(groups)
        .min(blocks)
        .min(tune.k_stripes());
    let budget = blocks.div_ceil(per_stripe).min(tune.k_stripes());
    // A thin grid is latency bound: occupancy sets the count.

    // Wider grids keep the weight budget a deep decode needs.
    let want = if base_rows <= 8 && groups < tune.min_wgs() {
        occupancy
    } else {
        occupancy.max(budget)
    };
    // Hold deep thin-column grids at the stripe floor.
    let thin =
        base_rows >= 8 && blocks >= PICKED_FLOOR_BLOCKS && (n / BLOCK).max(1) <= PICKED_THIN_COLS;
    let want = if thin {
        want.max(PICKED_THIN_STRIPE_FLOOR.min(blocks).min(tune.k_stripes()))
    } else {
        want
    };
    want.clamp(1, blocks)
}

/// One block read per tile for whole-word windows.
pub(crate) fn picked_read(tune: &PickedTune, k2: u32) -> usize {
    usize::from(tune.tile_read() != 0 && matches!(k2, 4 | 6 | 8))
}

/// Single-path narrow for the paired MCG book.
pub(crate) fn picked_narrow(tune: &PickedTune, book: u32) -> usize {
    usize::from(tune.narrow() != 0 && book == 2)
}

/// Bytes one thread waits on during a prefetch batch.
pub(crate) fn picked_flight(k2: u32) -> f64 {
    let words = if k2 > 4 { 2.0 } else { 1.0 };
    PICKED_FLIGHT_TILES * words * 4.0
}

/// One grid axis holds 65,535 rows: `picks * stripes`.
pub(crate) fn picked_stripe_cap(picks: usize) -> usize {
    (65535 / picks.max(1)).max(1)
}

/// Group needs shared by the three picked entries.
fn picked_wants(group_bytes: usize) -> Needs {
    Needs {
        group_bytes,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// One picked decode site and its reads.
struct Site {
    x: T,
    w: T,
    ids: T,
    turn: Option<[T; 2]>,
    picks: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    su_first: usize,
    sv_first: usize,
    repeat: usize,
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    narrow: usize,
    fold3: usize,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn site_at(tree: &Tree, at: T) -> Option<Site> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    // Off ships no draft from this rule.
    if !picked_on(tree, site.rows) {
        return None;
    }
    let other = if site.has_extra() {
        Some(reads[if site.turned { 5 } else { 3 }])
    } else {
        None
    };
    // Prefill shapes ride the XMX chain, decode rows stay here.
    if standalone_pre_eligible(tree, &site, other) {
        return None;
    }
    // Gated and capped post-ops stay generic.
    if site.post != 0 {
        return None;
    }
    let (k2, book) = parse_book(site.form.name())?;
    // The picked walk decodes the whole-word half-widths.

    // Any other width stays on the generic rules.
    if !prefill_half_ok(k2) {
        return None;
    }
    let turn = site.turned.then(|| [reads[3], reads[4]]);
    let target = tessera_lower::plan_target(tree, site.rows);
    let tune = PickedTune::at(&tree.knobs, target);
    let stripes =
        picked_stripes(&tune, site.k, site.n, site.repeat, k2).min(picked_stripe_cap(site.rows));
    let tokens = site_tokens(tree, reads[2], site.rows, site.repeat);
    Some(Site {
        x: reads[0],
        w: reads[1],
        ids: reads[2],
        turn,
        picks: site.rows,
        n: site.n,
        k: site.k,
        count: site.count,
        first: site.first,
        su_first: if site.turned { site.su_first } else { 0 },
        sv_first: if site.turned { site.sv_first } else { 0 },
        repeat: site.repeat,
        k2,
        book,
        stripes,
        tile_read: picked_read(&tune, k2),
        narrow: picked_narrow(&tune, book),
        fold3: picked_fold_rows(&tune, k2, stripes, tokens),
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        form: site.form,
    })
}

/// Picked trellis decode, one expert column block per group row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.picks, self.n, self.k],
    work = self.picks * self.n * self.k,
    guess = 1.0e-12,
    name = PICKED_ENTRY,
    accepts = picked_accepts,
    emits = picked_emits,
    needs = picked_needs(self),
    order = Order::PerConfig,
    source = picked_source(self),
    launches = picked_launches,
    shape = picked_shape(self),
    load = picked_load,
    load_key = load_key(((self.picks, self.n, self.k, self.count), (self.first, self.repeat, self.k2, self.book), (self.tile_read, self.narrow, self.turn.is_some(), self.x_bf16, self.y_bf16), self.form.name())),
)]
struct IntelPicked {
    picks: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    su_first: usize,
    sv_first: usize,
    repeat: usize,
    k2: u32,
    book: u32,
    tile_read: usize,
    narrow: usize,
    turn: Option<[T; 2]>,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn picked_source(k: &IntelPicked) -> Source {
    Source::only(
        Backend::Intel,
        picked_meta(k.k2, k.book, 1, k.tile_read, k.narrow).text,
        PICKED_ENTRY,
    )
}

fn picked_needs(_: &IntelPicked) -> Needs {
    picked_wants(PICKED_SLM)
}

fn picked_shape(k: &IntelPicked) -> Shape {
    Shape::grid((k.n / BLOCK, k.picks), THREADS)
}

fn picked_accepts(k: &IntelPicked, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        3 | 4 => form.name() == "f32",
        _ => false,
    }
}

fn picked_emits(k: &IntelPicked, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn picked_launches(k: &IntelPicked, step: &Step) -> Vec<Launch> {
    let turn = |i: usize, at: usize| {
        if k.turn.is_some() {
            Arg::at(step.reads[i], at)
        } else {
            step.read(0)
        }
    };
    let turned = vec![turn(3, k.su_first * k.k), turn(4, k.sv_first * k.n)];
    let counts = [k.picks, k.n, k.k, k.count, k.first, k.repeat];
    let flags = Arg::value(&dense_flags(k.x_bf16, k.y_bf16, k.turn.is_some()));
    vec![Launch {
        args: picked_args(step, turned, counts, flags),
        shape: picked_shape(k),
    }]
}

/// Launch args of the picked walks around the turn reads.
fn picked_args(step: &Step, turned: Vec<Arg>, counts: [usize; 6], flags: Arg) -> Vec<Arg> {
    let mut args = vec![step.read(0), step.read(1)];
    args.extend(turned);
    args.push(step.read(2));
    args.push(step.out());
    for count in counts {
        args.push(Arg::count(count));
    }
    args.push(flags);
    args
}

fn picked_load(k: &IntelPicked, _: usize) -> Option<Load> {
    let ye = if k.y_bf16 { 2.0 } else { 4.0 };
    let turn = if k.turn.is_some() {
        vec![k.k, k.n]
    } else {
        Vec::new()
    };
    let sizes = [k.picks, k.n, k.k, k.repeat, 1];
    Some(Load {
        written: ye * k.picks as f64 * k.n as f64,
        group_bytes: PICKED_SLM as f64,
        ..picked_cost(k.form, sizes, k.k2, k.x_bf16, &turn)
    })
}

/// Load of a picked walk over its turn read widths.
fn picked_cost(
    form: &dyn Stored,
    [picks, n, k, repeat, stripes]: [usize; 5],
    k2: u32,
    x_bf16: bool,
    turn: &[usize],
) -> Load {
    let xe = if x_bf16 { 2.0 } else { 4.0 };
    let mut reads = vec![
        form.bytes(picks * k * n) as f64,
        xe * (picks / repeat) as f64 * k as f64,
        (4 * picks) as f64,
    ];
    for &width in turn {
        reads.push((4 * picks * width) as f64);
    }
    Load {
        threads: (n / BLOCK) * picks * stripes * THREADS,
        group: THREADS,
        trips: (k / BLOCK / stripes) as f64,
        trip: picked_trip(),
        reads,
        // Four prefetched tiles stay outstanding while the batch decodes.
        flight: picked_flight(k2),
        ..Load::default()
    }
}

/// Per-thread work of one 128-channel block.
fn picked_trip() -> Ops {
    Ops {
        int: 6.0 * BLOCK as f64,
        float: BLOCK as f64,
        decode: BLOCK as f64,
        loads: 16.0,
        width: 4.0,
        fresh: 1.0,
        ..Ops::default()
    }
}

/// Picked trellis decode with K split across `grid.y` stripes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.picks, self.n, self.k],
    work = self.picks * self.n * self.k,
    guess = 1.0e-12,
    name = split_entry(self),
    accepts = split_accepts,
    emits = split_emits,
    needs = split_needs(self),
    order = Order::PerConfig,
    source = split_source(self),
    launches = split_launches,
    shape = split_shape(self),
    load = split_load,
    load_key = load_key(((self.picks, self.n, self.k, self.count), (self.first, self.repeat, self.k2, self.book), (self.stripes, self.tile_read, self.narrow, self.fold3, self.turn.is_some(), self.x_bf16), self.form.name())),
)]
struct IntelPickedSplit {
    picks: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    su_first: usize,
    repeat: usize,
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    narrow: usize,
    /// Rows of the fold tile, zero for the split walk.
    fold3: usize,
    turn: Option<T>,
    x_bf16: bool,
    form: &'static dyn Stored,
}

fn split_entry(k: &IntelPickedSplit) -> &'static str {
    if k.fold3 != 0 {
        return picked_fold_meta(k.k2, k.book, k.stripes, k.tile_read, k.fold3, k.narrow).entry;
    }
    picked_meta(k.k2, k.book, k.stripes, k.tile_read, k.narrow).split
}

fn split_source(k: &IntelPickedSplit) -> Source {
    if k.fold3 != 0 {
        let fold = picked_fold_meta(k.k2, k.book, k.stripes, k.tile_read, k.fold3, k.narrow);
        return Source::only(Backend::Intel, fold.text, fold.entry);
    }
    let spec = picked_meta(k.k2, k.book, k.stripes, k.tile_read, k.narrow);
    Source::only(Backend::Intel, spec.text, spec.split)
}

fn split_needs(k: &IntelPickedSplit) -> Needs {
    picked_wants(split_slm(k))
}

/// Group memory one split group stages, if folded.
fn split_slm(k: &IntelPickedSplit) -> usize {
    if k.fold3 == 0 {
        PICKED_SPLIT_SLM
    } else {
        picked_fold_slm(k.fold3)
    }
}

fn split_shape(k: &IntelPickedSplit) -> Shape {
    Shape::grid((k.n / BLOCK, k.picks * k.stripes), THREADS)
}

fn split_accepts(k: &IntelPickedSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        3 => form.name() == "f32",
        _ => false,
    }
}

fn split_emits(_: &IntelPickedSplit, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn split_launches(k: &IntelPickedSplit, step: &Step) -> Vec<Launch> {
    let su = if k.turn.is_some() {
        Arg::at(step.reads[3], k.su_first * k.k)
    } else {
        step.read(0)
    };
    let counts = [k.picks, k.n, k.k, k.count, k.first, k.repeat];
    let flags = Arg::value(&dense_flags(k.x_bf16, false, k.turn.is_some()));
    vec![Launch {
        args: picked_args(step, vec![su], counts, flags),
        shape: split_shape(k),
    }]
}

fn split_load(k: &IntelPickedSplit, _: usize) -> Option<Load> {
    let turn = if k.turn.is_some() {
        vec![k.k]
    } else {
        Vec::new()
    };
    let sizes = [k.picks, k.n, k.k, k.repeat, k.stripes];
    Some(Load {
        written: (4 * k.stripes * k.picks * k.n) as f64,
        group_bytes: split_slm(k) as f64,
        ..picked_cost(k.form, sizes, k.k2, k.x_bf16, &turn)
    })
}

/// Sums the picked stripes, then rotates and scales each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.picks, self.n],
    work = self.picks * self.n,
    guess = 1.0e-13,
    name = red_entry(self),
    accepts = red_accepts,
    emits = red_emits,
    needs = red_needs(self),
    order = Order::PerConfig,
    source = red_source(self),
    launches = red_launches,
    shape = red_shape(self),
    load = red_load,
    load_key = load_key(((self.picks, self.n, self.count, self.first, self.k2, self.book), (self.stripes, self.tile_read, self.narrow, self.turn.is_some(), self.y_bf16))),
)]
struct IntelPickedRed {
    picks: usize,
    n: usize,
    count: usize,
    first: usize,
    sv_first: usize,
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    narrow: usize,
    turn: Option<T>,
    y_bf16: bool,
}

fn red_entry(k: &IntelPickedRed) -> &'static str {
    picked_meta(k.k2, k.book, k.stripes, k.tile_read, k.narrow).red
}

fn red_source(k: &IntelPickedRed) -> Source {
    let spec = picked_meta(k.k2, k.book, k.stripes, k.tile_read, k.narrow);
    Source::only(Backend::Intel, spec.text, spec.red)
}

fn red_needs(_: &IntelPickedRed) -> Needs {
    picked_wants(PICKED_SLM)
}

fn red_shape(k: &IntelPickedRed) -> Shape {
    Shape::grid((k.n / BLOCK, k.picks), THREADS)
}

fn red_accepts(_: &IntelPickedRed, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == "f32",
        2 => form.name() == "u32",
        _ => false,
    }
}

fn red_emits(k: &IntelPickedRed, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn red_launches(k: &IntelPickedRed, step: &Step) -> Vec<Launch> {
    let sv = if k.turn.is_some() {
        Arg::at(step.reads[1], k.sv_first * k.n)
    } else {
        step.read(0)
    };
    vec![Launch {
        args: vec![
            step.read(0),
            sv,
            step.read(2),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&dense_flags(false, k.y_bf16, k.turn.is_some())),
        ],
        shape: red_shape(k),
    }]
}

fn red_load(k: &IntelPickedRed, _: usize) -> Option<Load> {
    Some(Load {
        threads: (k.n / BLOCK) * k.picks * THREADS,
        flight: 64.0,
        group_bytes: PICKED_SLM as f64,
        ..red_cost(k.stripes, k.picks * k.n, k.turn.is_some(), k.y_bf16)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = site_at(tree, at)?;
    let [suh, svh] = s.turn.unwrap_or([s.x, s.x]);
    let reads = vec![Read::Node(s.x), Read::Node(s.w), Read::Node(s.ids)];
    if s.stripes > 1 {
        let split = IntelPickedSplit {
            picks: s.picks,
            n: s.n,
            k: s.k,
            count: s.count,
            first: s.first,
            su_first: s.su_first,
            repeat: s.repeat,
            k2: s.k2,
            book: s.book,
            stripes: s.stripes,
            tile_read: s.tile_read,
            narrow: s.narrow,
            fold3: s.fold3,
            turn: s.turn.map(|[suh, _]| suh),
            x_bf16: s.x_bf16,
            form: s.form,
        };
        let red = IntelPickedRed {
            picks: s.picks,
            n: s.n,
            count: s.count,
            first: s.first,
            sv_first: s.sv_first,
            k2: s.k2,
            book: s.book,
            stripes: s.stripes,
            tile_read: s.tile_read,
            narrow: s.narrow,
            turn: s.turn.map(|[_, svh]| svh),
            y_bf16: s.y_bf16,
        };
        let mut split_reads = reads;
        if s.turn.is_some() {
            split_reads.push(Read::Node(suh));
        }
        return Some(vec![
            Draft::new(split, split_reads, s.stripes * s.picks * s.n),
            Draft::new(
                red,
                vec![Read::Draft(0), Read::Node(svh), Read::Node(s.ids)],
                s.picks * s.n,
            ),
        ]);
    }
    let kernel = IntelPicked {
        picks: s.picks,
        n: s.n,
        k: s.k,
        count: s.count,
        first: s.first,
        su_first: s.su_first,
        sv_first: s.sv_first,
        repeat: s.repeat,
        k2: s.k2,
        book: s.book,
        tile_read: s.tile_read,
        narrow: s.narrow,
        turn: s.turn,
        x_bf16: s.x_bf16,
        y_bf16: s.y_bf16,
        form: s.form,
    };
    let mut reads = reads;
    if let Some([suh, svh]) = s.turn {
        reads.push(Read::Node(suh));
        reads.push(Read::Node(svh));
    }
    Some(vec![Draft::new(kernel, reads, s.picks * s.n)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_trellis_picked", propose);
