//! Native Metal simdgroup_matrix Lightning Indexer scoring kernel.

use tessera_attention::group_plan::{IndexerSizes as Sizes, find_indexer_site as find_site};
use tessera_graph::{DType, Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target, sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const THREADS: usize = 128;
const TINY_KEYS: usize = 2048;
const SMALL_ROWS: usize = 4;
const QT_MIN_ROWS: usize = 16;
const TREE_QT_MIN_ROWS: usize = 4;
const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("indexer_metal.metal")
);
/// Low default guess so Metal prefers native MMA indexer scoring.
const GUESS: f64 = 1.0e-12;

// Capped at IDX_MAX_TILE = 256 to match acc_s in indexer_metal.metal.
tessera_lower::knob_table! {
    kernel "indexer_metal";
    tile_keys, knob 32..=256, unset;
    tiny_keys = TINY_KEYS, knob 128..=8192;
    small_rows = SMALL_ROWS, knob 1..=32;
    qt_min_rows = QT_MIN_ROWS, knob 1..=u32::MAX as u64;
}

tessera_lower::knob_table! {
    kernel "tree_indexer_metal" as TreeTune;
    tile_keys, knob 32..=256, unset;
    tiny_keys = TINY_KEYS, knob 128..=8192;
    small_rows = SMALL_ROWS, knob 1..=32;
    qt_min_rows = TREE_QT_MIN_ROWS, knob 1..=u32::MAX as u64;
}

pub(crate) fn plain_fmt(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

pub(crate) fn k_fmt_idx(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        "fp8" => Some(3),
        _ => None,
    }
}

pub(crate) fn kept_params(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        let pages = context.div_ceil(page);
        Some((1, pages, page.trailing_zeros() as usize, page - 1))
    } else if layout.name() == "dense" {
        Some((0, context, 0, 0))
    } else if layout.name() == "ring" {
        Some((2, context, 0, 0))
    } else {
        None
    }
}

/// Query-tiled entry metadata: `(entry, smem, q_rows, bk)`.
const QT_128: [(&str, usize, usize, usize); 4] = [
    ("idx_qt_128_f32", 28_672, 32, 16),
    ("idx_qt_128_bf16", 28_672, 64, 32),
    ("idx_qt_128_f16", 28_672, 64, 32),
    ("idx_qt_128_fp8", 28_672, 64, 32),
];

fn pick_entry(dim: usize, k_form: &dyn Stored, qt: bool) -> Option<(&'static str, usize)> {
    let fi = k_fmt_idx(k_form)?;
    if qt {
        if dim <= 128 {
            return Some((QT_128[fi].0, QT_128[fi].1));
        }
        return None;
    }
    if dim <= 128 {
        const NAMES: [&str; 4] = ["idx_128_f32", "idx_128_bf16", "idx_128_f16", "idx_128_fp8"];
        return Some((NAMES[fi], 28_672));
    }
    if dim <= 256 {
        const NAMES: [&str; 4] = ["idx_256_f32", "idx_256_bf16", "idx_256_f16", "idx_256_fp8"];
        let smem = if fi == 0 { 29_696 } else { 27_648 };
        return Some((NAMES[fi], smem));
    }
    None
}

fn qt_block(s: &Sizes) -> (usize, usize) {
    let (_, _, q_rows, bk) = QT_128[k_fmt_idx(s.k_form).expect("verified k_form")];
    let h_stride = if s.heads <= 4 { 4 } else { 8 };
    (q_rows / h_stride, bk)
}

fn tile_keys(s: &Sizes, qt: bool, tune: Tune<'_>) -> usize {
    if let Some(forced) = tune.tile_keys() {
        return forced;
    }
    let tiny_keys = tune.tiny_keys();
    if qt {
        let (bq, _) = qt_block(s);
        return if s.out_keys() <= tiny_keys && s.rows.div_ceil(bq) <= 8 {
            64
        } else {
            256
        };
    }
    let small_rows = tune.small_rows();
    if s.rows == 1 && s.out_keys() <= tiny_keys {
        64
    } else if s.rows <= small_rows {
        128
    } else {
        256
    }
}

/// Proposes the Metal MMA indexer draft when the site fits.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sizes, reads) = find_site(tree, at)?;
    if !fits(&sizes) {
        return None;
    }
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, sizes.rows));
    let qt = sizes.heads <= 8 && sizes.dim <= 128 && sizes.rows >= tune.qt_min_rows();
    let tile = tile_keys(&sizes, qt, tune);
    Some(vec![Draft::new(
        IndexerMetal { sizes, tile, qt },
        reads,
        sizes.out_len(),
    )])
}

tessera_lower::rule!(
    "indexer_metal",
    propose,
    lacks = tessera_lower::Backend::Metal.others()
);

/// Whether `s` fits the native Metal MMA Lightning Indexer kernel.
fn fits(s: &Sizes) -> bool {
    s.rows > 0
        && s.out_keys() > 0
        && s.heads > 0
        && s.dim >= 8
        && s.dim.is_multiple_of(8)
        && pick_entry(s.dim, s.k_form, false).is_some()
        && plain_fmt(s.q_form).is_some()
        && plain_fmt(s.w_form).is_some()
        && plain_fmt(s.out_form).is_some()
        && (!s.ragged || kept_params(s.kept, s.context).is_some())
}

/// Native Metal simdgroup_matrix Lightning Indexer scoring kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "indexer_metal",
    order = Order::PerConfig,
    sizes = [self.sizes.rows, self.sizes.out_keys(), self.sizes.heads, self.sizes.dim],
    work = self.sizes.out_len() * self.sizes.heads * self.sizes.dim,
    guess = GUESS,
    needs = metal_needs(&self.sizes, self.qt),
    accepts = metal_accepts,
    emits = metal_emits,
    source = metal_source(&self.sizes, self.qt),
    launches = metal_launches,
    load = metal_load,
)]
struct IndexerMetal {
    sizes: Sizes,
    tile: usize,
    qt: bool,
}

fn metal_needs(s: &Sizes, qt: bool) -> Needs {
    let (_, smem) = pick_entry(s.dim, s.k_form, qt).expect("verified entry");
    Needs::metal(THREADS, smem)
}

fn metal_accepts(k: &IndexerMetal, input: usize, form: &dyn Stored) -> bool {
    k.sizes.accepts(input, form)
}

fn metal_emits(k: &IndexerMetal, form: &dyn Stored) -> bool {
    k.sizes.emits(form)
}

fn metal_source(s: &Sizes, qt: bool) -> Source {
    let (entry, _) = pick_entry(s.dim, s.k_form, qt).expect("verified entry");
    Source::metal(SOURCE, entry)
}

fn idx_load_model(
    rows: usize,
    out_keys: usize,
    heads: usize,
    dim: usize,
    tile: usize,
    qt_blk: Option<(usize, usize)>,
    forms: [&'static dyn Stored; 3],
) -> Load {
    let (down, trips) = match qt_blk {
        Some((bq, bk)) => (rows.div_ceil(bq), tile.div_ceil(bk) as f64),
        None => (rows, tile.div_ceil(64) as f64 * heads.div_ceil(8) as f64),
    };
    let [q_form, k_form, out_form] = forms;
    Load {
        threads: out_keys.div_ceil(tile) * down * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            k_form.bytes(down * out_keys * dim) as f64,
            q_form.bytes(rows * heads * dim) as f64,
        ],
        written: out_form.bytes(rows * out_keys) as f64,
        flight: 512.0,
        ..Load::default()
    }
}

fn metal_load(k: &IndexerMetal, _: usize) -> Option<Load> {
    let s = &k.sizes;
    let blk = k.qt.then(|| qt_block(s));
    Some(idx_load_model(
        s.rows,
        s.out_keys(),
        s.heads,
        s.dim,
        k.tile,
        blk,
        [s.q_form, s.k_form, s.out_form],
    ))
}

fn idx_launch(
    step: &Step,
    extra_bufs: [Arg; 3],
    keys: Extent,
    counts: [usize; 13],
    down: usize,
) -> Vec<Launch> {
    let [slots, positions, page_table] = extra_bufs;
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        slots,
        positions,
        page_table,
        step.out(),
        Arg::count(counts[0]),
        Arg::count(counts[1]),
        Arg::size(keys),
    ];
    args.extend(counts[2..].iter().map(|&c| Arg::count(c)));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: counts[1].div_ceil(counts[4]),
            down,
            threads: THREADS,
        },
    }]
}

fn metal_launches(k: &IndexerMetal, step: &Step) -> Vec<Launch> {
    let s = &k.sizes;
    let tk = k.tile;
    let down = if k.qt {
        s.rows.div_ceil(qt_block(s).0)
    } else {
        s.rows
    };
    let (kept_mode, kept_param, page_shift, page_mask) = if s.ragged {
        kept_params(s.kept, s.context).expect("verified layout")
    } else {
        (0, s.out_keys(), 0, 0)
    };
    let slots = if s.ragged { step.read(3) } else { step.read(0) };
    let positions = if s.ragged { step.read(4) } else { step.read(0) };
    let page_table = if s.ragged {
        step.kept_for(s.kept, true).unwrap_or_else(|| step.read(3))
    } else {
        step.read(0)
    };
    let q_fmt = plain_fmt(s.q_form).expect("verified q_form");
    let w_fmt = plain_fmt(s.w_form).expect("verified w_form");
    let out_fmt = plain_fmt(s.out_form).expect("verified out_form");
    let flags = kept_mode
        | (usize::from(s.ragged) << 2)
        | (usize::from(s.masked) << 3)
        | (q_fmt << 4)
        | (w_fmt << 6)
        | (out_fmt << 8);
    let past = s.out_keys().saturating_sub(s.queries);
    idx_launch(
        step,
        [slots, positions, page_table],
        s.keys,
        [
            s.rows,
            s.out_keys(),
            s.heads,
            s.dim,
            tk,
            kept_param,
            page_shift,
            page_mask,
            s.queries,
            past,
            s.window.0,
            s.window.1,
            flags,
        ],
        down,
    )
}

fn pick_tree_entry(dim: usize, k_form: &dyn Stored, qt: bool) -> Option<(&'static str, usize)> {
    let fi = k_fmt_idx(k_form)?;
    if qt {
        const NAMES: [&str; 4] = [
            "tidx_qt_128_f32",
            "tidx_qt_128_bf16",
            "tidx_qt_128_f16",
            "tidx_qt_128_fp8",
        ];
        return (dim <= 128).then_some((NAMES[fi], 28_672));
    }
    if dim <= 128 {
        const NAMES: [&str; 4] = [
            "tidx_128_f32",
            "tidx_128_bf16",
            "tidx_128_f16",
            "tidx_128_fp8",
        ];
        return Some((NAMES[fi], 28_672));
    }
    if dim <= 256 && fi != 0 {
        const NAMES: [&str; 3] = ["tidx_256_bf16", "tidx_256_f16", "tidx_256_fp8"];
        return Some((NAMES[fi - 1], 27_648));
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct TreeIdxSpec {
    rows: usize,
    out_keys: usize,
    keys: Extent,
    context: usize,
    heads: usize,
    dim: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    q_form: &'static dyn Stored,
    k_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl TreeIdxSpec {
    fn out_len(&self) -> usize {
        self.rows * self.out_keys
    }

    fn qt_block(&self) -> (usize, usize) {
        let (_, _, q_rows, bk) = QT_128[k_fmt_idx(self.k_form).expect("verified k_form")];
        (q_rows / if self.heads <= 4 { 4 } else { 8 }, bk)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tree_indexer_metal",
    order = Order::PerConfig,
    sizes = [self.spec.rows, self.spec.out_keys, self.spec.heads, self.spec.dim],
    work = self.spec.out_len() * self.spec.heads * self.spec.dim,
    guess = GUESS,
    needs = tidx_needs(&self.spec, self.qt),
    accepts = tidx_accepts,
    emits = form.name() == self.spec.out_form.name(),
    source = tidx_source(&self.spec, self.qt),
    launches = tidx_launches,
    load = tidx_load,
    load_key = tidx_key(self),
)]
struct TreeIndexerMetal {
    spec: TreeIdxSpec,
    tile: usize,
    qt: bool,
}

fn tidx_key(k: &TreeIndexerMetal) -> u64 {
    let s = &k.spec;
    load_key((
        (s.rows, s.out_keys, s.keys, s.context, s.heads, s.dim),
        (s.kept.name(), s.sparse, k.tile, k.qt),
        (
            s.q_form.name(),
            s.k_form.name(),
            s.w_form.name(),
            s.out_form.name(),
        ),
    ))
}

fn tidx_needs(s: &TreeIdxSpec, qt: bool) -> Needs {
    let (_, smem) = pick_tree_entry(s.dim, s.k_form, qt).expect("verified entry");
    Needs::metal(THREADS, smem)
}

fn tidx_source(s: &TreeIdxSpec, qt: bool) -> Source {
    let (entry, _) = pick_tree_entry(s.dim, s.k_form, qt).expect("verified entry");
    Source::metal(SOURCE, entry)
}

fn tidx_accepts(k: &TreeIndexerMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.spec.q_form.name(),
        1 => form.name() == k.spec.k_form.name(),
        2 => form.name() == k.spec.w_form.name(),
        3 | 4 => !form.narrow(),
        _ => false,
    }
}

fn tidx_load(k: &TreeIndexerMetal, _: usize) -> Option<Load> {
    let s = &k.spec;
    let blk = k.qt.then(|| s.qt_block());
    Some(idx_load_model(
        s.rows,
        s.out_keys,
        s.heads,
        s.dim,
        k.tile,
        blk,
        [s.q_form, s.k_form, s.out_form],
    ))
}

fn tidx_launches(k: &TreeIndexerMetal, step: &Step) -> Vec<Launch> {
    let s = &k.spec;
    let tk = k.tile;
    let down = if k.qt {
        s.rows.div_ceil(s.qt_block().0)
    } else {
        s.rows
    };
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(s.kept, s.context).expect("verified layout");
    let page_table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(3));
    let q_fmt = plain_fmt(s.q_form).expect("verified q_form");
    let w_fmt = plain_fmt(s.w_form).expect("verified w_form");
    let out_fmt = plain_fmt(s.out_form).expect("verified out_form");
    let flags =
        kept_mode | (1usize << 2) | (1usize << 3) | (q_fmt << 4) | (w_fmt << 6) | (out_fmt << 8);
    idx_launch(
        step,
        [step.read(3), step.read(4), page_table],
        s.keys,
        [
            s.rows, s.out_keys, s.heads, s.dim, tk, kept_param, page_shift, page_mask, 0, 0, 0, 0,
            flags,
        ],
        down,
    )
}

fn propose_tree(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::TreeCausal)) {
        return None;
    }
    let &[cur, tree_meta] = node.args.as_slice() else {
        return None;
    };
    let h: sites::Hits = tree.site(cur)?;
    let (rows, out_keys, heads, dim) = (h.rows, h.out_keys, h.heads, h.dim);
    let (q, by_head, k_append, ki, slots) = (h.q, h.by_head, h.keys, h.kept, h.slots);
    let (q_node, k_node) = (tree.node(q), tree.node(k_append));
    let meta_node = tree.node(tree_meta);
    let slots_node = tree.node(slots);
    if node.shape != [rows, out_keys]
        || meta_node.shape != [rows, 3]
        || [rows, out_keys, heads].contains(&0)
        || dim < 8
        || !dim.is_multiple_of(8)
        || tree.elements(slots) != rows
        || slots_node.form.dtype() != DType::U32
        || meta_node.form.dtype() != DType::U32
    {
        return None;
    }
    let (_, kept, context) = tree.kept_layout(ki)?;
    kept_params(kept, context)?;
    let (q_form, k_form, w_form, out_form) = (
        plain(q_node.form),
        plain(k_node.form),
        plain(tree.node(by_head).form),
        writable(node.form),
    );
    pick_tree_entry(dim, k_form, false)?;
    plain_fmt(q_form)?;
    plain_fmt(w_form)?;
    plain_fmt(out_form)?;
    let spec = TreeIdxSpec {
        rows,
        out_keys,
        keys: k_node.extents[1],
        context,
        heads,
        dim,
        kept,
        sparse: tree.is_sparse_kept(ki),
        q_form,
        k_form,
        w_form,
        out_form,
    };
    let tune = TreeTune::at(&tree.knobs, plan_target(tree, rows));
    let qt = heads <= 8 && dim <= 128 && rows >= tune.qt_min_rows();
    let tile = tune.tile_keys().unwrap_or_else(|| {
        let tiny = tune.tiny_keys();
        if qt {
            if out_keys <= tiny && rows.div_ceil(spec.qt_block().0) <= 8 {
                64
            } else {
                256
            }
        } else if rows == 1 && out_keys <= tiny {
            64
        } else if rows <= tune.small_rows() {
            128
        } else {
            256
        }
    });
    let reads = [q, k_append, by_head, slots, tree_meta];
    Some(vec![Draft::new(
        TreeIndexerMetal { spec, tile, qt },
        reads,
        spec.out_len(),
    )])
}

tessera_lower::rule!("tree_indexer_metal", propose_tree, lacks = LACKS);
