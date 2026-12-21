//! Native Metal block-quantized matmul decode for small batches.

use tessera_graph::{Op, Order};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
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
const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("../mxfp4.metal"),
    include_str!("block_metal.metal")
);
const GUESS: f64 = 1.0e-13;

tessera_lower::knob_table! {
    kernel "block_metal" as BlockKnobs;
    small_n = SMALL_N, knob 128..=8192;
    splits, knob 1..=32, unset;
    split_min_k = SPLIT_K_MIN_K, knob 256..=16384;
    min_kblocks = SPLIT_K_MIN_BLOCKS, knob 1..=64;
    max_ntiles = SPLIT_K_MAX_TILES, knob 1..=2048;
    max_ntiles = 512, chip "applegpu_g17d";
    lo_max_ntiles = 16, knob 1..=2048;
    lo_max_ntiles = 512, chip "applegpu_g17d";
    goal_tgs = SPLIT_K_GOAL_TGS, knob 1..=4096;
    goal_tgs = 1024, chip "applegpu_g17d";
    max_splits = SPLIT_K_MAX, knob 1..=32;
    mx_small_n = 16384, knob 128..=65536;
    mx_cols = 4, knob 0..=4;
    mx_cols = 0, chip "applegpu_g17d";
}

macro_rules! bm_entries {
    ($p:literal) => {
        names!([$p] "_m1" "_m2" "_m3" "_m4" "_m5" "_m6" "_m7" "_m8")
    };
}

macro_rules! mx_table {
    ($p:literal) => {
        MxEntries {
            lo_c1: names!([$p] "_m1_c1" "_m2_c1" "_m3_c1" "_m4_c1"),
            lo_c2: names!([$p] "_m1_c2" "_m2_c2" "_m3_c2" "_m4_c2"),
            lo_c4: names!([$p] "_m1" "_m2" "_m3" "_m4"),
            sk_c1: names!([$p] "_m1_c1_sk" "_m2_c1_sk" "_m3_c1_sk" "_m4_c1_sk"),
            sk_c2: names!([$p] "_m1_c2_sk" "_m2_c2_sk" "_m3_c2_sk" "_m4_c2_sk"),
            sk_c4: names!([$p] "_m1_sk" "_m2_sk" "_m3_sk" "_m4_sk"),
            hi_c2: names!([$p] "_m5" "_m6" "_m7" "_m8"),
            hi_c4: names!([$p] "_m5_c4" "_m6_c4" "_m7_c4" "_m8_c4"),
        }
    };
}

struct MxEntries {
    lo_c1: [&'static str; 4],
    lo_c2: [&'static str; 4],
    lo_c4: [&'static str; 4],
    sk_c1: [&'static str; 4],
    sk_c2: [&'static str; 4],
    sk_c4: [&'static str; 4],
    hi_c2: [&'static str; 4],
    hi_c4: [&'static str; 4],
}

const MXFP8: MxEntries = mx_table!("bm_mxfp8");
const MXINT8: MxEntries = mx_table!("bm_mxint8");

const ENTRIES: &[(&str, [&str; 8], Option<&str>)] = &[
    ("mxfp4", bm_entries!("bm_mxfp4"), None),
    ("q8_0", bm_entries!("bm_q8_0"), None),
    (
        "int4_g32",
        bm_entries!("bm_int4_g32"),
        Some("bm_int4_g32_m1_c2"),
    ),
    ("q4_0", bm_entries!("bm_q4_0"), Some("bm_q4_0_m1_c2")),
    ("rocmfp4", bm_entries!("bm_rocmfp4"), None),
    ("rocmfp4_fast", bm_entries!("bm_rocmfp4_fast"), None),
    ("rocmfp2", bm_entries!("bm_rocmfp2"), None),
    ("fp8_g128", bm_entries!("bm_fp8_g128"), None),
];

fn is_mx8(form: &str) -> bool {
    matches!(form, "mxfp8" | "mxint8")
}

fn block_elems(form: &str) -> usize {
    if form == "fp8_g128" { 128 } else { 32 }
}

fn lut_smem(form: &str) -> usize {
    LUT_SMEM * usize::from(matches!(form, "fp8_g128" | "mxfp8"))
}

fn uses_split_k(m: usize) -> bool {
    (5..=8).contains(&m)
}

fn uses_mma(form: &str, m: usize) -> bool {
    uses_split_k(m) && !is_mx8(form)
}

fn is_mx_lo(form: &str, m: usize) -> bool {
    is_mx8(form) && (1..=4).contains(&m)
}

fn mx_nc(m: usize, n: usize, cfg: BlockKnobs<'_>) -> Option<usize> {
    let forced = cfg.mx_cols();
    if !matches!(forced, 0 | 1 | 2 | 4) {
        return None;
    }
    if m > 8 {
        return (forced == 0 || forced == 4).then_some(4);
    }
    if (5..=8).contains(&m) {
        return match forced {
            0 => Some(2),
            2 | 4 => Some(forced),
            _ => None,
        };
    }
    if forced != 0 {
        return Some(forced);
    }
    Some(if n <= cfg.mx_small_n() {
        if m == 1 { 1 } else { 2 }
    } else {
        4
    })
}

fn split_k(form: &str, m: usize, n: usize, k: usize, cols: usize, cfg: BlockKnobs<'_>) -> usize {
    let mx_lo = is_mx_lo(form, m);
    if !uses_split_k(m) && !mx_lo {
        return 1;
    }
    // A forced split holds even past the block count.
    if let Some(forced) = cfg.splits() {
        return forced;
    }
    let blocks = (k / block_elems(form)).max(1);
    let n_tiles = n.div_ceil(if is_mx8(form) { cols } else { 32 });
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

fn mx_entry(form: &str, m: usize, nc: usize, splits: usize) -> &'static str {
    let tbl = if form == "mxfp8" { &MXFP8 } else { &MXINT8 };
    if m > 8 {
        return tbl.lo_c4[3];
    }
    if m >= 5 {
        let i = m - 5;
        return if nc == 4 { tbl.hi_c4[i] } else { tbl.hi_c2[i] };
    }
    let i = m - 1;
    match (splits > 1, nc) {
        (true, 1) => tbl.sk_c1[i],
        (true, 2) => tbl.sk_c2[i],
        (true, _) => tbl.sk_c4[i],
        (false, 1) => tbl.lo_c1[i],
        (false, 2) => tbl.lo_c2[i],
        (false, _) => tbl.lo_c4[i],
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
    accepts = form.name() == if input == 1 { self.form.name() } else { "f32" },
    emits = tessera_linear::f32_only,
    needs = metal_needs(uses_mma(self.form.name(), self.m), lut_smem(self.form.name())),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((self.m, self.n, self.k, self.splits, self.cols, self.entry)),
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
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = metal_needs(false, 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, "bm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((self.m, self.n, self.splits, self.post, self.cap_bits)),
)]
struct BlockMetalReduce {
    m: usize,
    n: usize,
    splits: usize,
    post: u32,
    cap_bits: u32,
}

pub(crate) fn reduce_draft(m: usize, n: usize, splits: usize, read: Read) -> Draft {
    reduce_post_draft(m, n, splits, read, 0, 0.0)
}

pub(crate) fn reduce_post_draft(
    m: usize,
    n: usize,
    splits: usize,
    read: Read,
    post: u32,
    cap: f32,
) -> Draft {
    Draft::new(
        BlockMetalReduce {
            m,
            n,
            splits,
            post,
            cap_bits: cap.to_bits(),
        },
        [read],
        m * n,
    )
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
    let cap = f32::from_bits(r.cap_bits);
    let mut args = vec![step.read(0), step.out()];
    args.extend([total, r.splits].map(Arg::count));
    args.extend([Arg::value(&r.post), Arg::value(&cap)]);
    let shape = Shape::grid((total.div_ceil(4).div_ceil(THREADS), 1), THREADS);
    vec![Launch { args, shape }]
}

fn metal_needs(mma: bool, lut: usize) -> Needs {
    Needs {
        tile: mma,
        ..Needs::metal(THREADS, if mma { MMA_SMEM } else { 0 } + lut)
    }
}

fn load(b: &BlockMetal, _: usize) -> Option<Load> {
    let rtiles = row_tiles(b.m);
    let down = if b.splits > 1 { b.splits } else { rtiles };
    let groups = b.n.div_ceil(b.cols) * down;
    let mma = uses_mma(b.form.name(), b.m);
    let smem = if mma { MMA_SMEM } else { 0 } + lut_smem(b.form.name());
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
        group_bytes: smem as f64,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous 256-element stretches.
    l.trip.fresh = 1.0;
    if b.m > 8 && matches!(b.form.name(), "mxfp8" | "mxint8" | "mxfp4") {
        let blks = 256 / block_elems(b.form.name());
        l.reads[1] *= b.n.div_ceil(b.cols) as f64;
        l.trip.float = (2 * TILE_ROWS * b.cols * 256 / THREADS) as f64;
        l.trip.decode = (4 * b.cols * 256 / THREADS) as f64;
        if b.form.name() != "mxint8" {
            l.trip.shared = (b.cols * 256 / THREADS) as f64;
        }
        l.trip.loads = (blks * (TILE_ROWS + b.cols / 4)) as f64;
        l.trip.held = 16.0;
    }
    Some(l)
}

fn launches(b: &BlockMetal, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([b.m, b.n, b.k].map(Arg::count));
    if uses_split_k(b.m) || b.splits > 1 {
        args.push(Arg::count(b.splits));
    }
    let rtiles = row_tiles(b.m);
    let down = if b.splits > 1 { b.splits } else { rtiles };
    let shape = Shape::grid((b.n.div_ceil(b.cols), down), THREADS);
    vec![Launch { args, shape }]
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
    if m == 0 {
        return None;
    }
    let cfg = BlockKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let (cols, splits, ent) = if is_mx8(form.name()) {
        let nc = mx_nc(m, n, cfg)?;
        let cols = 4 * nc;
        let splits = split_k(form.name(), m, n, k, cols, cfg);
        (cols, splits, mx_entry(form.name(), m, nc, splits))
    } else {
        let cols = cols_per_tg(form.name(), m, n, cfg.small_n());
        let splits = split_k(form.name(), m, n, k, cols, cfg);
        (cols, splits, entry(form.name(), m, n, cfg.small_n())?)
    };
    let kernel = BlockMetal {
        m,
        n,
        k,
        splits,
        cols,
        form,
        entry: ent,
    };
    let reads = [Read::Node(x), Read::Node(w_read)];
    let mut drafts = vec![Draft::new(kernel, reads, splits * m * n)];
    if splits > 1 {
        drafts.push(reduce_draft(m, n, splits, Read::Draft(0)));
    }
    Some(drafts)
}

tessera_lower::rule!("block_metal", propose, lacks = LACKS);
