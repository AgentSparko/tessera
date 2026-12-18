//! CUDA and ROCm Lightning Indexer lowering rules.

use crate::{attend_entry, kept_stride, page_shift, plain_io, tune};
use tessera_attention::indexer::TiledIndexer;
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs, rocm_rule};
use tessera_graph::{DType, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree, load_key, sites,
};

const ROCM_KERNEL: &str = include_str!("rocm.cu");
const IDX_SM_WORDS: usize = 4608;
const IDX_MAX_HEADS: usize = 128;
const ROCM_SMALL_U16: usize = 11_008;
const ROCM_WIDE_U16: usize = 32_256;

tessera_device::device_module!(
    pub(crate) rocm_indexer_source = Rocm("indexer_rocm.kernel", ROCM_KERNEL)
);

fn rocm_qt_bq(heads: usize) -> usize {
    if heads < 16 { 64 / heads } else { 4 }
}

fn idx_entry(
    rocm: bool,
    kv: &str,
    qt: bool,
    fp8_q: bool,
    (heads, dim): (usize, usize),
    small: bool,
) -> Option<&'static str> {
    if !rocm {
        return match (kv, qt, fp8_q) {
            ("fp8", false, true) if dim == 128 && heads <= 64 => Some("tessera_indexer_mx8"),
            ("fp8", false, _) => Some("tessera_indexer_fp8"),
            ("bf16", false, _) => Some("tessera_indexer_bf16"),
            ("f32", false, _) => Some("tessera_indexer_f32"),
            ("fp8", true, true) => Some("tessera_indexer_qt_mx8"),
            ("fp8", true, false) => Some("tessera_indexer_qt_fp8"),
            ("bf16", true, _) => Some("tessera_indexer_qt_bf16"),
            ("f32", true, _) => Some("tessera_indexer_qt_f32"),
            _ => None,
        };
    }
    let f = ["fp8", "bf16", "f32"].iter().position(|&k| k == kv)?;
    let r = match (qt, heads, small) {
        (false, _, true) => 0,
        (false, _, false) => 1,
        (true, 4, _) => 2,
        (true, 8, _) => 3,
        (true, 16, _) => 4,
        (true, 32, _) => 5,
        _ => return None,
    };
    const S: [&str; 18] = [
        "rocm_idx_row_fp8",
        "rocm_idx_row_bf16",
        "rocm_idx_row_f32",
        "rocm_idx_wide_fp8",
        "rocm_idx_wide_bf16",
        "rocm_idx_wide_f32",
        "rocm_idx_qt4_fp8",
        "rocm_idx_qt4_bf16",
        "rocm_idx_qt4_f32",
        "rocm_idx_qt8_fp8",
        "rocm_idx_qt8_bf16",
        "rocm_idx_qt8_f32",
        "rocm_idx_qt16_fp8",
        "rocm_idx_qt16_bf16",
        "rocm_idx_qt16_f32",
        "rocm_idx_qt32_fp8",
        "rocm_idx_qt32_bf16",
        "rocm_idx_qt32_f32",
    ];
    Some(S[r * 3 + f])
}

/// CUDA and ROCm Lightning Indexer over kept keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_indexer" } else { "fast_indexer" },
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
        (self.rocm, self.idx.rows, self.idx.out_keys, self.idx.keys, self.idx.context, self.idx.kept.name()),
        (self.idx.heads, self.idx.dim, self.masked, self.qt, self.small, self.idx.tile_keys),
        (self.min_blocks, self.qt_min_blocks, self.idx.k_form.name(), self.entry),
        (self.idx.q_bf16, self.idx.y_bf16, self.idx.w_bf16, self.store_cs),
    )),
    unproven,
)]
struct FastIndexer {
    rocm: bool,
    idx: TiledIndexer,
    masked: bool,
    qt: bool,
    small: bool,
    min_blocks: Option<u32>,
    qt_min_blocks: Option<u32>,
    store_cs: bool,
    entry: &'static str,
}

impl FastIndexer {
    fn smem(&self) -> usize {
        match (self.rocm, self.qt, self.idx.heads > 16, self.small) {
            (false, true, _, _) => 2 * 64 * 128 * 2 + 256 * 4 * 4 + 112,
            (false, false, _, _) => IDX_SM_WORDS * 8 + 128 * 4,
            (true, true, true, _) => (128 + 32) * 136 * 2 + 128 * 4 + 288,
            (true, true, false, _) => (64 + 32) * 136 * 2 + 64 * 4 + 288,
            (true, false, _, true) => ROCM_SMALL_U16 * 2 + 128 * 4,
            (true, false, _, false) => ROCM_WIDE_U16 * 2 + 128 * 4,
        }
    }

    fn threads(&self) -> usize {
        if !self.rocm && self.qt { 256 } else { 128 }
    }

    fn blocks_y(&self) -> usize {
        let bq = if !self.qt {
            1
        } else if self.rocm {
            rocm_qt_bq(self.idx.heads)
        } else {
            8
        };
        self.idx.rows.div_ceil(bq)
    }
}

fn idx_source(k: &FastIndexer) -> Source {
    let (key, val) = match (k.rocm, k.qt) {
        (true, true) => ("ROCM_IDX_QT_WAVES", k.qt_min_blocks),
        (true, false) => ("ROCM_IDX_WAVES", k.min_blocks),
        (false, true) => ("IDX_QT_MIN_BLOCKS", k.qt_min_blocks),
        (false, false) => ("IDX_MIN_BLOCKS", k.min_blocks),
    };
    let defs = val
        .map(|v| (key, v as usize))
        .into_iter()
        .chain((!k.rocm && k.store_cs).then_some(("IDX_STORE_CS", 1)));
    let io = io_defs(defs, k.idx.q_bf16, k.idx.y_bf16, k.idx.w_bf16);
    if k.rocm {
        Source::rocm(cuda_prefixed(rocm_indexer_source(), io), k.entry)
    } else {
        attend_entry(k.entry, false, io)
    }
}

fn idx_accepts(k: &FastIndexer, input: usize, form: &dyn Stored) -> bool {
    k.idx.accepts(input, form, |f| f.name() == "u32")
}

fn idx_emits(k: &FastIndexer, form: &dyn Stored) -> bool {
    k.idx.emits(form)
}

fn idx_needs(k: &FastIndexer) -> Needs {
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    Needs {
        tile: k.rocm,
        fp16_tile: !k.rocm,
        ..needs(backend, k.smem(), k.threads())
    }
}

fn idx_load(k: &FastIndexer, _: usize) -> Option<Load> {
    let trips = k.idx.tile_keys.div_ceil(if k.qt { 32 } else { 64 }) as f64
        * k.idx.heads.div_ceil(16) as f64;
    if !k.rocm {
        return k.idx.load(k.qt, k.threads(), trips, 1024.0);
    }
    let (bx, by, grp) = (
        k.idx.out_keys.div_ceil(k.idx.tile_keys),
        k.blocks_y(),
        k.threads(),
    );
    let (q_e, y_e) = (
        if k.idx.q_bf16 { 2 } else { 4 },
        if k.idx.y_bf16 { 2 } else { 4 },
    );
    let mut load = Load {
        threads: bx * by * grp,
        group: grp,
        trips,
        reads: vec![
            k.idx.k_form.bytes(by * k.idx.out_keys * k.idx.dim) as f64,
            (q_e * k.idx.rows * k.idx.heads * k.idx.dim) as f64,
        ],
        written: (y_e * k.idx.rows * k.idx.out_keys) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.bf16_flops = (2 * 16 * 16 * k.idx.dim) as f64 / 32.0;
    Some(load)
}

fn idx_launches(k: &FastIndexer, step: &Step) -> Vec<Launch> {
    let shape = if k.rocm {
        Shape::Grid {
            across: k.idx.out_keys.div_ceil(k.idx.tile_keys),
            down: k.blocks_y(),
            threads: k.threads(),
        }
    } else {
        k.idx.grid(k.qt, k.threads())
    };
    let table = step
        .kept_for(k.idx.kept, true)
        .unwrap_or_else(|| step.read(3));
    let mut args: Vec<Arg> = (0..5).map(|i| step.read(i)).chain([step.out()]).collect();
    args.extend([
        Arg::count(k.idx.rows),
        Arg::count(k.idx.out_keys),
        Arg::size(k.idx.keys),
    ]);
    args.extend(
        [
            k.idx.context,
            k.idx.heads,
            k.idx.dim,
            usize::from(k.masked),
            k.idx.tile_keys,
        ]
        .map(Arg::count),
    );
    args.extend([table, Arg::count(page_shift(k.idx.kept))]);
    vec![Launch { args, shape }]
}

fn check_site(tree: &Tree, at: T, rocm: bool) -> Option<Result<Vec<Draft>, String>> {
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
    let (kf, rows, out_keys, heads, dim) = (k_node.form.name(), s.rows, s.out_keys, s.heads, s.dim);
    if rows.max(out_keys).max(context) > u32::MAX as usize {
        return Some(Err("indexer dimensions exceed u32".into()));
    }
    let (qt, small, tile_keys, min_blocks, qt_min_blocks, store_cs, entry) = if rocm {
        let tune = tune::rocm_indexer(tree, rows);
        let need_u16 = (heads.max(16) + 64) * (dim + 8);
        if rows < tune.min_rows() {
            return Some(Err(format!("rows={rows} < min_rows {}", tune.min_rows())));
        }
        if need_u16 > ROCM_WIDE_U16 {
            return Some(Err(format!("heads={heads}, dim={dim} exceed LDS")));
        }
        let small = need_u16 <= ROCM_SMALL_U16;
        let qt = dim == 128 && matches!(heads, 4 | 8 | 16 | 32) && rows >= tune.qt_min_rows();
        let tk = tune
            .tile_keys()
            .unwrap_or_else(|| match (qt, rows <= tune.small_rows()) {
                (true, _) => tune
                    .qt_tile_keys(|| tune::rocm_qt_tile(rows, out_keys, rocm_qt_bq(heads), tune)),
                (false, true) => tune.small_tile_keys(),
                (false, false) => tune.large_tile_keys(),
            });
        let (w, qw) = (
            tune.waves_per_eu().map(|v| v as u32),
            tune.qt_waves_per_eu().map(|v| v as u32),
        );
        (
            qt,
            small,
            tk,
            w,
            qw,
            false,
            idx_entry(true, kf, qt, false, (heads, dim), small),
        )
    } else {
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
        let qt = rows >= min_qt && heads == 32 && dim == 128;
        let tk = tune
            .tile_keys()
            .unwrap_or_else(|| match (qt, rows <= tune.small_rows()) {
                (true, _) => tune.qt_tile_keys(|| tune::indexer_qt_tile(rows, out_keys, tune)),
                (false, true) => tune.small_tile_keys(),
                (false, false) => tune.large_tile_keys(),
            });
        let (mb, qmb) = (
            tune.min_blocks().map(|v| v as u32),
            tune.qt_min_blocks().map(|v| v as u32),
        );
        (
            qt,
            false,
            tk,
            mb,
            qmb,
            tune.store_cs() != 0,
            idx_entry(false, kf, qt, tune.fp8_q() != 0, (heads, dim), false),
        )
    };
    let align = if qt { 32 } else { 16 };
    if tile_keys < align || !tile_keys.is_multiple_of(align) {
        return Some(Err(format!(
            "tile_keys={tile_keys} (requires a multiple of {align})"
        )));
    }
    let Some(entry) = entry else {
        return Some(Err(format!("key form {kf} (supports fp8, bf16, f32)")));
    };
    let kernel = FastIndexer {
        rocm,
        idx: TiledIndexer {
            rows,
            out_keys,
            keys,
            context,
            kept,
            heads,
            dim,
            tile_keys,
            q_bf16: q_node.form.name() == "bf16",
            w_bf16: tree.node(s.by_head).form.name() == "bf16",
            y_bf16: tree.node(at).form.name() == "bf16",
            k_form: k_node.form,
        },
        masked,
        qt,
        small,
        min_blocks,
        qt_min_blocks,
        store_cs,
        entry,
    };
    Some(Ok(vec![Draft::new(
        kernel,
        [s.q, s.keys, s.by_head, s.slots, positions],
        rows * out_keys,
    )]))
}

pub(crate) fn check_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_site(tree, at, false)
}
pub(crate) fn check_rocm_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_site(tree, at, true)
}

cuda_rule!("fast_indexer", check = check_indexer);
rocm_rule!("rocm_indexer", check = check_rocm_indexer);
