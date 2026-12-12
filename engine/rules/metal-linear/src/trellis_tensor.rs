//! Picked trellis prefill on Metal 4 tensor ops (`matmul2d`).

use crate::trellis_metal::{
    BLOCK, GUESS, MetalPickGroup, THREADS as TURN_THREADS, fixed, max_pick_tiles,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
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
const THREADS: usize = 256;
/// Group memory for dense tensor-op prefill (weights/output union only).
pub(crate) const DENSE_SMEM: usize = 128 * 72 * 2;
/// Group memory: shared weights/output union plus row ids.
const SMEM: usize = DENSE_SMEM + ROWS * 4;

pub(crate) const TX_THREADS: usize = THREADS;
/// Tensor-op entries for books 0 to 4.
const TX_ENTRIES: [&str; 5] = book_row!("picktx");

pub(crate) fn dense_tx_bm(
    m: usize,
    n: usize,
    min_rows: usize,
    bm32_max: usize,
    goal: usize,
) -> usize {
    if m < min_rows {
        return 0;
    }
    let nb = n / BLOCK;
    if m <= 16 || (m <= ROWS && nb * m.div_ceil(32) < goal) {
        16
    } else if m <= bm32_max || (m <= ROWS && nb * m.div_ceil(ROWS) < goal) {
        32
    } else {
        ROWS
    }
}

pub(crate) fn dense_source(book: u32, bm: usize) -> Source {
    const SET: [[&str; 6]; 3] = [
        names!(["tm_densetx16_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx32_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
    ];
    let row = match bm {
        16 => 0,
        32 => 1,
        _ => 2,
    };
    source(SET[row][(book as usize).min(5)])
}

fn source(entry: &'static str) -> Source {
    Source::metal(SOURCE, entry)
}

fn f32_reads<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

/// Rotates each tile's rows once into half for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_turn_x",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = self.rows * self.k,
    guess = GUESS,
    accepts = f32_reads,
    emits = crate::f32_only,
    needs = Needs::metal(TURN_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_turn_x"),
    launches = turn_launches,
    load = turn_load,
)]
struct PickTurn {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_first: usize,
}

fn turn_load(t: &PickTurn, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(t.rows, t.count, t.bm);
    Some(Load {
        threads: (t.k / BLOCK) * tiles * TURN_THREADS,
        group: TURN_THREADS,
        trips: 1.0,
        reads: vec![
            (4 * (t.rows / t.repeat) * t.k) as f64,
            (4 * (1 + 3 * tiles + t.rows)) as f64,
            (4 * t.count * t.k) as f64,
        ],
        written: (2 * tiles * t.bm * t.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_launches(t: &PickTurn, step: &Step) -> Vec<Launch> {
    let tiles = max_pick_tiles(t.rows, t.count, t.bm);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_first * t.k),
        step.out(),
    ];
    for c in [t.rows, t.k, t.count, t.repeat, t.bm] {
        args.push(Arg::count(c));
    }
    let shape = Shape::grid((t.k / BLOCK, tiles), TURN_THREADS);
    vec![Launch { args, shape }]
}

/// Hoisted rotation draft for grouped prefill tiles of height `bm`.
pub(crate) fn pick_turn_draft(site: Coded, reads: &[Read], bm: usize) -> Draft {
    let tiles = max_pick_tiles(site.rows, site.count, bm);
    let turn = PickTurn {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        bm,
        su_first: site.su_first,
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
        self.site.post as usize + 1
    ],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = crate::f32_only,
    needs = tx_needs(),
    order = Order::PerConfig,
    source = source(TX_ENTRIES[self.book as usize]),
    launches = tx_launches,
    load = tx_load,
)]
struct PickedTrellisTx {
    site: Coded,
    bits: u32,
    book: u32,
    /// The read holding the rotated rows.
    turned_at: usize,
}

fn tx_accepts(p: &PickedTrellisTx, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        i if i == p.turned_at => form.name() == "f32",
        _ => p.site.accepts(input, form),
    }
}

fn tx_needs() -> Needs {
    Needs {
        tensor_ops: true,
        ..Needs::metal(THREADS, SMEM)
    }
}

fn tx_load(p: &PickedTrellisTx, _: usize) -> Option<Load> {
    let s = p.site;
    let tiles = max_pick_tiles(s.rows, s.count, ROWS);
    let active = s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(ROWS);
    let out = s.rows * s.n;
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        (2 * tiles * ROWS * s.k) as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
        (4 * active * s.n) as f64,
    ];
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 => reads.push((4 * out) as f64),
        _ => {}
    }
    let mut load = Load {
        threads: (s.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: 1024.0,
        group_bytes: SMEM as f64,
        ..Load::default()
    };
    load.trip.tensor_flops = mma_flops(&s, ROWS, ROWS, &load);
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
    let tiles = max_pick_tiles(p.site.rows, p.site.count, ROWS);
    let mut args = p.site.args(step, p.bits, p.book);
    args.push(step.read(p.turned_at));
    let shape = Shape::grid((p.site.n / BLOCK, tiles), THREADS);
    vec![Launch { args, shape }]
}

/// The tensor-op way: grouping, one rotation, then the multiply.
pub(crate) fn tensor_way(site: Coded, reads: &[Read], (bits, book): (u32, u32)) -> Vec<Draft> {
    // Tensor offsets within a tile are 32-bit signed.
    if i32::try_from(ROWS * site.k).is_err() {
        return Vec::new();
    }
    let group = MetalPickGroup {
        rows: site.rows,
        count: site.count,
        first: site.first,
        bm: ROWS,
    };
    let tiles = max_pick_tiles(site.rows, site.count, ROWS);
    let meta = 1 + 3 * tiles + site.rows;
    let mut tx_reads = reads.to_vec();
    tx_reads[2] = Read::Draft(0);
    tx_reads.push(Read::Draft(1));
    let tx = PickedTrellisTx {
        site,
        bits,
        book,
        turned_at: tx_reads.len() - 1,
    };
    vec![
        Draft::new(group, [reads[2]], meta).choice(1),
        pick_turn_draft(site, reads, ROWS).choice(1),
        Draft::new(tx, tx_reads, site.rows * site.n).choice(1),
    ]
}
