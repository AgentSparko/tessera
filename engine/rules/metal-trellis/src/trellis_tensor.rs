//! Picked trellis prefill on Metal 4 tensor ops (`matmul2d`).

use crate::dense::{MetalTurnIn, TrellisTune};
use crate::trellis_metal::{
    GUESS, ScaleForm, fixed, group_draft, grouped_accepts, grouped_load, lut_smem,
    picked_scale_args,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};

/// Trellis sources plus the tensor-op kernels, compiled as MSL 4.0.
const SOURCE: &str = concat!(
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal"),
    "\n",
    include_str!("trellis_tensor.metal")
);
/// Rows of one tile, as `TM_TX_ROWS` in the kernel.
pub(crate) const ROWS: usize = 64;
/// Group memory for dense tensor-op prefill (weights/output union only).
pub(crate) const DENSE_SMEM: usize = 128 * 72 * 2;

pub(crate) const TX_THREADS: usize = THREADS;
/// Tensor-op picked entries by tile height and book.
const TX_ENTRIES: [[&str; 5]; 3] = [
    book_row!("picktx16"),
    book_row!("picktx32"),
    book_row!("picktx"),
];

macro_rules! fixed_tx_row {
    ($book:literal, $k:literal) => {
        [
            concat!("tm_picktx16_", $book, "_", $k, "_t"),
            concat!("tm_picktx32_", $book, "_", $k, "_t"),
            concat!("tm_picktx_", $book, "_", $k, "_t"),
        ]
    };
}

fn tx_fixed_entry(bm: usize, book: u32, bits: u32) -> Option<&'static str> {
    if book == 1 && bm != ROWS {
        return None;
    }
    const SET: &[(u32, u32, [&str; 3])] = &[
        (1, 4, fixed_tx_row!("mul1", "k2")),
        (1, 6, fixed_tx_row!("mul1", "k3")),
        (1, 8, fixed_tx_row!("mul1", "k4")),
        (3, 4, fixed_tx_row!("pmul1xf16", "k2")),
        (3, 6, fixed_tx_row!("pmul1xf16", "k3")),
        (3, 8, fixed_tx_row!("pmul1xf16", "k4")),
    ];
    let tier = match bm {
        16 => 0,
        32 => 1,
        64 => 2,
        _ => return None,
    };
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[tier])
}

fn tx_entry(bm: usize, book: u32, bits: u32) -> &'static str {
    if let Some(entry) = tx_fixed_entry(bm, book, bits) {
        return entry;
    }
    let tier = match bm {
        16 => 0,
        32 => 1,
        64 => 2,
        _ => panic!("unsupported tx bm {bm}"),
    };
    TX_ENTRIES[tier][book as usize]
}

/// Picked tile height (`16`, `32`, or `64`) from per-expert occupancy.
pub(crate) fn tier_bm(rows: usize, count: usize, bm32: usize, bm64: usize) -> usize {
    let per = |n: usize| count.saturating_mul(n);
    if rows > per(bm64) {
        ROWS
    } else if rows > per(bm32) {
        32
    } else {
        16
    }
}

/// Dense tensor-op tile rows, or 0 when off.
pub(crate) fn dense_tx_bm(m: usize, n: usize, tune: TrellisTune<'_>, a8: u32) -> usize {
    if m < tune.tx_min_rows() {
        return 0;
    }
    let (nb, goal) = (n / BLOCK, tune.tx_tile_goal());
    if a8 != 0 {
        tessera_metal_trellis_a8::tile_rows(a8)
    } else if m <= 16 || (m <= ROWS && nb * m.div_ceil(32) < goal) {
        16
    } else if m <= tune.pf32_max_rows() || (m <= ROWS && nb * m.div_ceil(ROWS) < goal) {
        32
    } else {
        ROWS
    }
}

/// `SOURCE` and the A8 kernels, as one library.
pub(crate) fn a8_text() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TEXT.get_or_init(|| [SOURCE, tessera_metal_trellis_a8::A8_METAL].join("\n"))
}

macro_rules! fixed_dense_row {
    ($book:literal, $k:literal) => {
        [
            concat!("tm_densetx16_", $book, "_", $k),
            concat!("tm_densetx32_", $book, "_", $k),
            concat!("tm_densetx_", $book, "_", $k),
        ]
    };
}

fn dense_fixed_entry(book: u32, bits: u32, row: usize) -> Option<&'static str> {
    const SET: &[(u32, u32, [&str; 3])] = &[
        (5, 12, fixed_dense_row!("mul1f16", "k6")),
        (2, 8, fixed_dense_row!("pmcgx", "k4")),
        (3, 4, fixed_dense_row!("pmul1xf16", "k2")),
        (3, 6, fixed_dense_row!("pmul1xf16", "k3")),
        (3, 8, fixed_dense_row!("pmul1xf16", "k4")),
    ];
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[row])
}

pub(crate) fn dense_source(book: u32, bits: u32, bm: usize, a8: u32) -> Source {
    const SET: [[&str; 6]; 3] = [
        names!(["tm_densetx16_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx32_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
    ];
    if a8 != 0 {
        return Source::metal(a8_text(), tessera_metal_trellis_a8::entry(a8));
    }
    let row = match bm {
        16 => 0,
        32 => 1,
        _ => 2,
    };
    if let Some(entry) = dense_fixed_entry(book, bits, row) {
        return source(entry);
    }
    let Some(&entry) = SET[row].get(book as usize) else {
        panic!("no dense tensor-op entry for trellis book {book}");
    };
    source(entry)
}

fn source(entry: &'static str) -> Source {
    Source::metal(SOURCE, entry)
}

/// Rotates each tile's rows once into half for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_turn_x",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = self.rows * self.k,
    guess = GUESS,
    accepts = turn_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_turn_x"),
    launches = turn_launches,
    load = turn_load,
    shared,
)]
struct PickTurn {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_first: usize,
    su: ScaleForm,
}

fn turn_accepts(t: &PickTurn, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        t.su.matches(form)
    } else {
        form.name() == "f32"
    }
}

fn turn_load(t: &PickTurn, _: usize) -> Option<Load> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    Some(Load {
        threads: (t.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![
            (4 * (t.rows / t.repeat) * t.k) as f64,
            (4 * (1 + 3 * tiles + t.rows)) as f64,
            t.su.bytes(t.count * t.k),
        ],
        written: (2 * tiles * t.bm * t.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_launches(t: &PickTurn, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_first * t.k),
        step.out(),
    ];
    for c in [t.rows, t.k, t.count, t.repeat, t.bm] {
        args.push(Arg::count(c));
    }
    let su = t.su.code();
    args.push(Arg::value(&su));
    let shape = Shape::grid((t.k / BLOCK, tiles), THREADS);
    vec![Launch { args, shape }]
}

/// Tensor-op matmul group memory.
pub(crate) fn tx_smem(a8: u32) -> usize {
    if a8 != 0 {
        tessera_metal_trellis_a8::SMEM
    } else {
        DENSE_SMEM
    }
}

/// Tensor-op matmul input bytes for tiles of `bm` rows.
pub(crate) fn tx_in_bytes(m: usize, k: usize, bm: usize, a8: u32) -> usize {
    if a8 != 0 {
        4 * tessera_metal_trellis_a8::prep_words(m, k, a8)
    } else {
        2 * m.next_multiple_of(bm) * k
    }
}

/// Tensor-op rows: padded half, or int8 and scales for `a8`.
pub(crate) fn tx_rows(turn_in: MetalTurnIn, reads: Vec<Read>, a8: u32) -> Draft {
    use tessera_metal_trellis_a8::{A8Prep, prep_words};
    let [m, k] = turn_in.shape;
    if a8 != 0 {
        let text = a8_text();
        let prep = A8Prep {
            m,
            k,
            mode: a8,
            text,
        };
        return Draft::new(prep, reads, prep_words(m, k, a8)).choice(1);
    }
    let padded = m.next_multiple_of(turn_in.pad);
    Draft::new(turn_in, reads, (padded * k) / 2).choice(1)
}

/// Hoisted rotation draft for grouped prefill tiles of height `bm`.
pub(crate) fn pick_turn_draft(site: Coded, su: ScaleForm, reads: &[Read], bm: usize) -> Draft {
    let tiles = max_tiles(site.rows, site.count, bm);
    let turn = PickTurn {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        bm,
        su_first: site.su_first,
        su,
    };
    // Rotated rows: two halves to each f32 element.
    Draft::new(
        turn,
        [reads[0], Read::Draft(0), reads[3]],
        tiles * bm * site.k / 2,
    )
}

/// Rotated PMCGX picked prefill, multiplied on tensor ops.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("picked_metal_tx_t"),
    // Timing keys take logarithms, so `post` counts from one.
    sizes = [
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.post as usize + 1,
        self.bm
    ],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = tessera_linear::f32_only,
    needs = tx_needs(self.bm, self.book),
    order = Order::PerConfig,
    source = source(tx_entry(self.bm, self.book, self.bits)),
    launches = tx_launches,
    load = tx_load,
)]
struct PickedTrellisTx {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    scales: [ScaleForm; 2],
    /// The read holding the rotated rows.
    turned_at: usize,
}

fn tx_accepts(p: &PickedTrellisTx, input: usize, form: &dyn Stored) -> bool {
    grouped_accepts(&p.site, p.scales, Some(p.turned_at), input, form)
}

fn tx_needs(bm: usize, book: u32) -> Needs {
    let lut = lut_smem(book);
    Needs {
        tensor_ops: true,
        ..Needs::metal(THREADS, DENSE_SMEM + bm * 4 + lut)
    }
}

fn tx_load(p: &PickedTrellisTx, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, p.bm, true);
    load.trip.tensor_flops = mma_flops(&p.site, p.bm, p.bm, &load);
    Some(load)
}

/// Matrix flops per thread and trip, over the multiplied rows.
pub(crate) fn mma_flops(s: &Coded, bm: usize, step: usize, load: &Load) -> f64 {
    // Rows spread evenly, each tail rounded to `step`.
    let count = s.count.max(1);
    let (q, extra) = (s.rows / count, s.rows % count);
    let padded = |per: usize| per / bm * bm + (per % bm).next_multiple_of(step);
    let rows = extra * padded(q + 1) + (count - extra) * padded(q);
    2.0 * (rows * s.n * s.k) as f64 / (load.threads as f64 * load.trips)
}

fn tx_launches(p: &PickedTrellisTx, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    args.push(Arg::value(&p.site.cap));
    args.push(step.read(p.turned_at));
    let shape = Shape::grid((p.site.n / BLOCK, tiles), THREADS);
    vec![Launch { args, shape }]
}

/// The tensor-op way: grouping, one rotation, then the multiply.
pub(crate) fn tensor_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[Read],
    (bits, book): (u32, u32),
    bm: usize,
) -> Vec<Draft> {
    // Tensor offsets within a tile are 32-bit signed.
    if i32::try_from(bm * site.k).is_err() {
        return Vec::new();
    }
    let group = group_draft(site.rows, site.count, site.first, bm, reads[2]);
    let mut tx_reads = reads.to_vec();
    tx_reads[2] = Read::Draft(0);
    tx_reads.push(Read::Draft(1));
    let tx = PickedTrellisTx {
        site,
        bits,
        book,
        bm,
        scales,
        turned_at: tx_reads.len() - 1,
    };
    vec![
        group.choice(1),
        pick_turn_draft(site, scales[0], reads, bm).choice(1),
        Draft::new(tx, tx_reads, site.rows * site.n).choice(1),
    ]
}
