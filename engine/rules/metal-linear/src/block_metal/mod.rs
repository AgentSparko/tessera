//! Native Metal block-quantized matmul decode for small batches.

use tessera_graph::{Op, Order};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree};

const THREADS: usize = 128;
const TILE_ROWS: usize = 4;
const SMALL_N: usize = 2048;
const LUT_SMEM: usize = 256 * 2;
const MMA_SMEM: usize = (8 * 36 + 64 * 36) * 4;
const SPLIT_K_MIN_K: usize = 2048;
const SPLIT_K_MIN_BLOCKS: usize = 8;
const SPLIT_K_MAX_TILES: usize = 96;
const SPLIT_K_GOAL_TGS: usize = 512;
const SPLIT_K_MAX: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("block_metal.metal");
const GUESS: f64 = 1.0e-13;

tessera_registry::knob_table! {
    kernel "block_metal" as BlockKnobs;
    small_n = SMALL_N, knob 128..=8192;
    splits, knob 1..=32, unset;
    split_min_k = SPLIT_K_MIN_K, knob 256..=16384;
    min_kblocks = SPLIT_K_MIN_BLOCKS, knob 1..=64;
    max_ntiles = SPLIT_K_MAX_TILES, knob 1..=512;
    lo_max_ntiles = 16, knob 1..=512;
    goal_tgs = SPLIT_K_GOAL_TGS, knob 1..=2048;
    max_splits = SPLIT_K_MAX, knob 1..=32;
}

macro_rules! bm_entries {
    ($p:literal) => {
        [
            concat!($p, "_m1"),
            concat!($p, "_m2"),
            concat!($p, "_m3"),
            concat!($p, "_m4"),
            concat!($p, "_m5"),
            concat!($p, "_m6"),
            concat!($p, "_m7"),
            concat!($p, "_m8"),
        ]
    };
}

const ENTRIES: &[(&str, [&str; 8], Option<&str>)] = &[
    ("mxfp8", bm_entries!("bm_mxfp8"), None),
    ("q8_0", bm_entries!("bm_q8_0"), None),
    (
        "int4_g32",
        bm_entries!("bm_int4_g32"),
        Some("bm_int4_g32_m1_c2"),
    ),
    ("q4_0", bm_entries!("bm_q4_0"), Some("bm_q4_0_m1_c2")),
    ("fp8_g128", bm_entries!("bm_fp8_g128"), None),
];

fn block_elems(form: &str) -> usize {
    if form == "fp8_g128" { 128 } else { 32 }
}

fn lut_smem(form: &str) -> usize {
    if matches!(form, "fp8_g128" | "mxfp8") {
        LUT_SMEM
    } else {
        0
    }
}

fn uses_split_k(m: usize) -> bool {
    (5..=8).contains(&m)
}

fn uses_mma(form: &str, m: usize) -> bool {
    form != "mxfp8" && uses_split_k(m)
}

const MX_LO_SK: [&str; 4] = [
    "bm_mxfp8_m1_sk",
    "bm_mxfp8_m2_sk",
    "bm_mxfp8_m3_sk",
    "bm_mxfp8_m4_sk",
];

fn is_mx_lo(form: &str, m: usize) -> bool {
    form == "mxfp8" && (1..=4).contains(&m)
}

fn split_k(form: &str, m: usize, n: usize, k: usize, cfg: BlockKnobs<'_>) -> usize {
    let mx_lo = is_mx_lo(form, m);
    if !uses_split_k(m) && !mx_lo {
        return 1;
    }
    let blocks = (k / block_elems(form)).max(1);
    if let Some(forced) = cfg.splits() {
        return forced.min(blocks).max(1);
    }
    let n_tiles = n.div_ceil(if form == "mxfp8" { 16 } else { 32 });
    let max_ntiles = if mx_lo {
        cfg.lo_max_ntiles()
    } else {
        cfg.max_ntiles()
    };
    if k < cfg.split_min_k() || n_tiles > max_ntiles {
        return 1;
    }
    let max_by_k = blocks / cfg.min_kblocks();
    cfg.goal_tgs()
        .div_ceil(n_tiles)
        .min(cfg.max_splits())
        .min(max_by_k)
        .max(1)
}

fn cols_per_tg(form: &str, m: usize, n: usize, small_n: usize) -> usize {
    if uses_mma(form, m) {
        return 64;
    }
    match form {
        "int4_g32" | "q4_0" if m == 1 && n <= small_n => 8,
        "int4_g32" | "q4_0" if m == 1 => 32,
        _ => 16,
    }
}

fn row_tiles(m: usize) -> usize {
    if uses_split_k(m) {
        1
    } else {
        m.div_ceil(TILE_ROWS)
    }
}

fn entry(form: &str, m: usize, n: usize, small_n: usize) -> Option<&'static str> {
    let (_, names, small_m1) = ENTRIES.iter().find(|(name, _, _)| *name == form)?;
    if m == 1
        && n <= small_n
        && let Some(ent) = small_m1
    {
        return Some(ent);
    }
    let idx = if m <= 8 { m.checked_sub(1)? } else { 3 };
    Some(names[idx])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("block_metal"),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = if self.m <= 8 { GUESS } else { tessera_lower::GUESS },
    accepts = accepts,
    emits = crate::f32_only,
    needs = metal_needs(uses_mma(self.form.name(), self.m), lut_smem(self.form.name())),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = launches,
    load = load,
)]
struct BlockMetal {
    m: usize,
    n: usize,
    k: usize,
    splits: usize,
    cols: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "block_metal_reduce",
    sizes = [self.m, self.n, self.splits],
    work = self.m * self.n * self.splits,
    guess = GUESS,
    accepts = reduce_accepts,
    emits = crate::f32_only,
    needs = metal_needs(false, 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, "bm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
)]
struct BlockMetalReduce {
    m: usize,
    n: usize,
    splits: usize,
}

fn reduce_accepts(_: &BlockMetalReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

pub(crate) fn reduce_draft(m: usize, n: usize, splits: usize, read: Read) -> Draft {
    Draft::new(BlockMetalReduce { m, n, splits }, [read], m * n)
}

fn reduce_load(r: &BlockMetalReduce, _: usize) -> Option<Load> {
    let total = r.m * r.n;
    Some(Load {
        threads: total.div_ceil(4).div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: r.splits as f64,
        reads: vec![(4 * r.splits * total) as f64],
        written: (4 * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &BlockMetalReduce, step: &Step) -> Vec<Launch> {
    let total = r.m * r.n;
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(total),
            Arg::count(r.splits),
        ],
        shape: Shape::Grid {
            across: total.div_ceil(4).div_ceil(THREADS),
            down: 1,
            threads: THREADS,
        },
    }]
}

fn accepts(k: &BlockMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn metal_needs(mma: bool, lut: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: if mma { MMA_SMEM } else { 0 } + lut,
        group_threads: THREADS,
        tile: mma,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn load(b: &BlockMetal, _: usize) -> Option<Load> {
    let rtiles = row_tiles(b.m);
    let down = if b.splits > 1 { b.splits } else { rtiles };
    let groups = b.n.div_ceil(b.cols) * down;
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: b.k.div_ceil(256 * b.splits) as f64,
        // Weights streamed once per row tile plus activation reads.
        reads: vec![
            (b.form.bytes(b.n * b.k) * rtiles) as f64,
            (b.m * b.k * 4) as f64,
        ],
        written: (4 * b.splits * b.m * b.n) as f64,
        flight: 512.0,
        group_bytes: lut_smem(b.form.name()) as f64,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous 256-element stretches.
    l.trip.fresh = 1.0;
    if b.m > 8 && b.form.name() == "mxfp8" {
        let blks = 256 / block_elems(b.form.name());
        l.reads[1] *= b.n.div_ceil(b.cols) as f64;
        l.trip.float = (2 * TILE_ROWS * b.cols * 256 / THREADS) as f64;
        l.trip.decode = (4 * b.cols * 256 / THREADS) as f64;
        l.trip.shared = (b.cols * 256 / THREADS) as f64;
        l.trip.loads = (blks * (TILE_ROWS + b.cols / 4)) as f64;
        l.trip.held = 16.0;
    }
    Some(l)
}

fn launches(b: &BlockMetal, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(b.m),
        Arg::count(b.n),
        Arg::count(b.k),
    ];
    if uses_split_k(b.m) || b.splits > 1 {
        args.push(Arg::count(b.splits));
    }
    let down = if b.splits > 1 {
        b.splits
    } else {
        row_tiles(b.m)
    };
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: b.n.div_ceil(b.cols),
            down,
            threads: THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) || node.form.name() != "f32" {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    if tree.node(x).form.name() != "f32" {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let w_read = match &tree.node(w).term {
        Term::Op(Op::View(tessera_graph::View::Slice {
            axis: 0,
            start: tessera_graph::DimExpr::Const(0),
            ..
        })) => tree.node(w).args[0],
        _ => w,
    };
    let form = tree.node(w_read).form;
    if n == 0 || k == 0 || !k.is_multiple_of(block_elems(form.name())) {
        return None;
    }
    let m = tree.elements(x) / k;
    let cfg = BlockKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let small_n = cfg.small_n();
    let splits = split_k(form.name(), m, n, k, cfg);
    let ent = if is_mx_lo(form.name(), m) && splits > 1 {
        MX_LO_SK[m - 1]
    } else {
        entry(form.name(), m, n, small_n)?
    };
    let cols = cols_per_tg(form.name(), m, n, small_n);
    let d0 = Draft::new(
        BlockMetal {
            m,
            n,
            k,
            splits,
            cols,
            form,
            entry: ent,
        },
        [Read::Node(x), Read::Node(w_read)],
        splits * m * n,
    );
    if splits > 1 {
        Some(vec![
            d0,
            Draft::new(BlockMetalReduce { m, n, splits }, [Read::Draft(0)], m * n),
        ])
    } else {
        Some(vec![d0])
    }
}

tessera_lower::rule!("block_metal", propose, lacks = LACKS);
