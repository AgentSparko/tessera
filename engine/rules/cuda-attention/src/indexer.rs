//! CUDA Lightning Indexer lowering rule and shared site checks.

use crate::{attend_entry, kept_stride, page_shift, plain_io, tune};
use tessera_lower::sites::TiledIndexer;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{DType, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree, load_key, sites,
};

const IDX_SM_WORDS: usize = 4608;
const IDX_MAX_HEADS: usize = 128;

fn idx_entry(
    kv: &str,
    qt: bool,
    fp8_q: bool,
    (heads, dim): (usize, usize),
) -> Option<&'static str> {
    match (kv, qt, fp8_q, heads) {
        ("fp8", false, true, _) if dim == 128 && heads <= 64 => Some("tessera_indexer_mx8"),
        ("fp8", false, _, _) => Some("tessera_indexer_fp8"),
        ("bf16", false, _, _) => Some("tessera_indexer_bf16"),
        ("f32", false, _, _) => Some("tessera_indexer_f32"),
        ("fp8", true, true, 4) => Some("tessera_indexer_qt4_mx8"),
        ("fp8", true, false, 4) => Some("tessera_indexer_qt4_fp8"),
        ("bf16", true, _, 4) => Some("tessera_indexer_qt4_bf16"),
        ("f32", true, _, 4) => Some("tessera_indexer_qt4_f32"),
        ("fp8", true, true, 8) => Some("tessera_indexer_qt8_mx8"),
        ("fp8", true, false, 8) => Some("tessera_indexer_qt8_fp8"),
        ("bf16", true, _, 8) => Some("tessera_indexer_qt8_bf16"),
        ("f32", true, _, 8) => Some("tessera_indexer_qt8_f32"),
        ("fp8", true, true, _) => Some("tessera_indexer_qt_mx8"),
        ("fp8", true, false, _) => Some("tessera_indexer_qt_fp8"),
        ("bf16", true, _, _) => Some("tessera_indexer_qt_bf16"),
        ("f32", true, _, _) => Some("tessera_indexer_qt_f32"),
        _ => None,
    }
}

/// CUDA Lightning Indexer over kept keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_indexer",
    sizes = [self.idx.rows, self.idx.out_keys, self.idx.heads, self.idx.dim],
    work = self.idx.work(),
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = idx_source(self),
    launches = idx_launches,
    load = idx_load,
    load_key = load_key((
        (self.idx.rows, self.idx.out_keys, self.idx.keys, self.idx.context, self.idx.kept.name()),
        (self.idx.heads, self.idx.dim, self.masked, self.qt, self.idx.tile_keys),
        (self.min_blocks, self.qt_min_blocks, self.idx.k_form.name(), self.entry),
        (self.idx.q_bf16, self.idx.y_bf16, self.idx.w_bf16, self.store_cs, self.swap_grid, self.skip_tail),
    )),
    unproven,
    pdl,
)]
struct FastIndexer {
    idx: TiledIndexer,
    masked: bool,
    qt: bool,
    min_blocks: Option<u32>,
    qt_min_blocks: Option<u32>,
    store_cs: bool,
    swap_grid: bool,
    skip_tail: bool,
    entry: &'static str,
}

impl FastIndexer {
    fn qt_rows(&self) -> usize {
        if self.qt {
            tune::idx_qt_rows(self.idx.heads)
        } else {
            1
        }
    }

    fn smem(&self) -> usize {
        if !self.qt {
            IDX_SM_WORDS * 8 + 128 * 4
        } else if self.idx.heads < 16 {
            match self.idx.k_form.name() {
                "bf16" => 2 * 64 * 128 * 2 + 528,
                "fp8" if self.entry.ends_with("_mx8") => 3 * 64 * 128 + 528,
                _ => 2 * 32 * 136 * 2 + 528,
            }
        } else {
            2 * 64 * 128 * 2 + 256 * 4 * 4 + 112
        }
    }

    fn threads(&self) -> usize {
        if self.qt { 256 } else { 128 }
    }
}

fn idx_source(k: &FastIndexer) -> Source {
    let (key, val) = if k.qt {
        ("IDX_QT_MIN_BLOCKS", k.qt_min_blocks)
    } else {
        ("IDX_MIN_BLOCKS", k.min_blocks)
    };
    let defs = val
        .map(|v| (key, v as usize))
        .into_iter()
        .chain(k.store_cs.then_some(("IDX_STORE_CS", 1)))
        .chain(k.swap_grid.then_some(("IDX_SWAP_GRID", 1)))
        .chain(k.skip_tail.then_some(("IDX_SKIP_TAIL", 1)));
    let io = io_defs(defs, k.idx.q_bf16, k.idx.y_bf16, k.idx.w_bf16);
    if k.qt && k.idx.heads < 16 {
        return crate::cuda_entry(k.entry, crate::small_indexer_source(), io);
    }
    attend_entry(k.entry, false, io)
}

fn idx_accepts(k: &FastIndexer, input: usize, form: &dyn Stored) -> bool {
    k.idx.accepts(input, form, |f| f.name() == "u32")
}

fn idx_emits(k: &FastIndexer, form: &dyn Stored) -> bool {
    k.idx.emits(form)
}

fn idx_needs(k: &FastIndexer) -> Needs {
    Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, k.smem(), k.threads())
    }
}

fn idx_load(k: &FastIndexer, _: usize) -> Option<Load> {
    let trips = k.idx.tile_keys.div_ceil(if k.qt { 32 } else { 64 }) as f64
        * k.idx.heads.div_ceil(16) as f64;
    let mut load = k.idx.load(k.qt, k.threads(), trips, 1024.0)?;
    if k.qt && k.idx.heads < 16 {
        let across = k.idx.out_keys.div_ceil(k.idx.tile_keys);
        let down = k.idx.rows.div_ceil(k.qt_rows());
        load.threads = across * down * k.threads();
        load.reads[0] = k.idx.k_form.bytes(down * k.idx.out_keys * k.idx.dim) as f64;
    }
    Some(load)
}

fn idx_launches(k: &FastIndexer, step: &Step) -> Vec<Launch> {
    let base = if k.qt && k.idx.heads < 16 {
        Shape::Grid {
            across: k.idx.out_keys.div_ceil(k.idx.tile_keys),
            down: k.idx.rows.div_ceil(k.qt_rows()),
            threads: k.threads(),
        }
    } else {
        k.idx.grid(k.qt, k.threads())
    };
    let shape = match base {
        Shape::Grid {
            across,
            down,
            threads,
        } if k.swap_grid => Shape::Grid {
            across: down,
            down: across,
            threads,
        },
        s => s,
    };
    vec![Launch {
        args: indexer_args(&k.idx, k.masked, step),
        shape,
    }]
}

/// Launch arguments shared by the tiled GPU indexer kernels.
pub fn indexer_args(idx: &TiledIndexer, masked: bool, step: &Step) -> Vec<Arg> {
    let table = step
        .kept_for(idx.kept, true)
        .unwrap_or_else(|| step.read(3));
    let mut args: Vec<Arg> = (0..5).map(|i| step.read(i)).chain([step.out()]).collect();
    args.extend([
        Arg::count(idx.rows),
        Arg::count(idx.out_keys),
        Arg::size(idx.keys),
    ]);
    args.extend(
        [
            idx.context,
            idx.heads,
            idx.dim,
            usize::from(masked),
            idx.tile_keys,
        ]
        .map(Arg::count),
    );
    args.extend([table, Arg::count(page_shift(idx.kept))]);
    args
}

/// A Lightning Indexer site, with its key tile still unset.
pub struct IndexerSite {
    pub idx: TiledIndexer,
    pub masked: bool,
    reads: [T; 5],
}

impl IndexerSite {
    /// One draft over the site, once `tile_keys` and `entry` pass.
    pub fn draft<K: Kernel + 'static>(
        &self,
        (tile_keys, qt): (usize, bool),
        entry: Option<&'static str>,
        make: impl FnOnce(TiledIndexer, &'static str) -> K,
    ) -> Result<Vec<Draft>, String> {
        let align = if qt { 32 } else { 16 };
        if tile_keys < align || !tile_keys.is_multiple_of(align) {
            return Err(format!(
                "tile_keys={tile_keys} (requires a multiple of {align})"
            ));
        }
        let Some(entry) = entry else {
            let kf = self.idx.k_form.name();
            return Err(format!("key form {kf} (supports fp8, bf16, f32)"));
        };
        let idx = TiledIndexer {
            tile_keys,
            ..self.idx
        };
        let out = idx.rows * idx.out_keys;
        Ok(vec![Draft::new(make(idx, entry), self.reads, out)])
    }
}

/// The tiled GPU indexer site at `at`, or its decline.
pub fn indexer_site(tree: &Tree, at: T) -> Option<Result<IndexerSite, String>> {
    let node = tree.node(at);
    let (masked_pos, cur) = match &node.term {
        Term::Stage(Stage::Causal) => (Some(node.args[1]), node.args[0]),
        Term::Op(Op::Matmul) => (None, at),
        _ => return None,
    };
    let s: sites::Hits = tree.site(cur)?;
    let (q_node, k_node) = (tree.node(s.q), tree.node(s.keys));
    let per_row = |t: T| tree.elements(t) == s.rows && tree.node(t).form.dtype() == DType::U32;
    if tree.elements(at) != s.rows * s.out_keys
        || !per_row(s.slots)
        || !masked_pos.is_none_or(per_row)
    {
        return None;
    }
    let (_, raw_ctx) = tree.kept_rows(s.kept)?;
    for (what, t) in [("output", at), ("query", s.q), ("head weight", s.by_head)] {
        if !plain_io(tree.node(t).form) {
            return Some(Err(format!(
                "{what} form {} (requires f32 or bf16)",
                tree.node(t).form.name()
            )));
        }
    }
    if q_node.extents[0].runtime() {
        return Some(Err("query rows are runtime-sized".into()));
    }
    if !(matches!(s.heads, 4 | 8)
        || ((16..=IDX_MAX_HEADS).contains(&s.heads) && s.heads.is_multiple_of(16)))
    {
        return Some(Err(format!(
            "heads={} (requires 4, 8, or n*16, max {IDX_MAX_HEADS})",
            s.heads
        )));
    }
    if s.dim < 16 || !s.dim.is_multiple_of(16) {
        return Some(Err(format!("dim={} (requires a multiple of 16)", s.dim)));
    }
    let Some((context, kept)) = kept_stride(tree.kept, raw_ctx) else {
        return Some(Err(format!(
            "kv layout {} is neither dense, ring, nor paged",
            tree.kept.name()
        )));
    };
    let keys = k_node.extents[1];
    let (masked, positions) = match masked_pos {
        Some(pos) => (true, pos),
        None if keys.runtime() => return Some(Err("runtime key count needs a causal mask".into())),
        None => (false, s.slots),
    };
    if s.rows.max(s.out_keys).max(context) > u32::MAX as usize {
        return Some(Err("indexer dimensions exceed u32".into()));
    }
    Some(Ok(IndexerSite {
        idx: TiledIndexer {
            rows: s.rows,
            out_keys: s.out_keys,
            keys,
            context,
            kept,
            heads: s.heads,
            dim: s.dim,
            tile_keys: 0,
            q_bf16: q_node.form.name() == "bf16",
            w_bf16: tree.node(s.by_head).form.name() == "bf16",
            y_bf16: tree.node(at).form.name() == "bf16",
            k_form: k_node.form,
        },
        masked,
        reads: [s.q, s.keys, s.by_head, s.slots, positions],
    }))
}

pub(crate) fn check_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site = match indexer_site(tree, at)? {
        Ok(site) => site,
        Err(e) => return Some(Err(e)),
    };
    let (rows, out_keys, heads, dim) = (
        site.idx.rows,
        site.idx.out_keys,
        site.idx.heads,
        site.idx.dim,
    );
    let kf = site.idx.k_form.name();
    if heads.max(64) * (dim / 2 + 2) > IDX_SM_WORDS {
        return Some(Err(format!(
            "heads={heads}, dim={dim} exceed shared memory"
        )));
    }
    let tune = tune::indexer(tree, rows);
    let min_qt = if kf == "bf16" {
        tune.qt_bf16_min_rows()
            .unwrap_or_else(|| tune.qt_min_rows())
    } else {
        tune.qt_min_rows()
    };
    let qt = dim == 128
        && ((heads == 32 && rows >= min_qt)
            || (matches!(heads, 4 | 8)
                && tune.qt_small_heads() != 0
                && rows >= tune.qt_small_min_rows()));
    let tk = tune
        .tile_keys()
        .unwrap_or_else(|| match (qt, rows <= tune.small_rows()) {
            (true, _) => tune.qt_tile_keys(|| tune::indexer_qt_tile(rows, out_keys, heads, tune)),
            (false, true) => tune.small_tile_keys(),
            (false, false) => tune.large_tile_keys(),
        });
    let entry = idx_entry(kf, qt, tune.fp8_q() != 0, (heads, dim));
    let swap_grid = !(qt && heads < 16) && if qt { rows.div_ceil(8) } else { rows } >= 4;
    let skip_tail = crate::indexer_topk::indexer_can_skip_tail(
        tree,
        at,
        out_keys,
        site.idx.y_bf16,
        site.idx.keys.runtime(),
    );
    let make = |idx: TiledIndexer, entry: &'static str| FastIndexer {
        idx,
        masked: site.masked,
        qt,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        qt_min_blocks: tune.qt_min_blocks().map(|v| v as u32),
        store_cs: tune.store_cs() != 0,
        swap_grid,
        skip_tail,
        entry,
    };
    Some(site.draft((tk, qt), entry, make))
}

cuda_rule!("fast_indexer", check = check_indexer);
