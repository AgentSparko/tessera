//! CUDA fused tree-masked DSA Lightning Indexer and standalone tree-causal mask.

use crate::common::{LOCAL, form_bf16, io_match, kept_stride, page_shift};
use tessera_codegen::kept::Layout;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{DType, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T,
    Term, Tree, sites,
};

const IDX_THREADS: usize = 128;
const QT_THREADS: usize = 256;
const IDX_SMEM: usize = 33_280;
const MX8_SMEM: usize = 17_664;
const QT_SMEM: usize = 24_688;
const IDX_MAX_Q: usize = 8_192;
const IDX_MAX_W: usize = 128;
const TC_WORDS: usize = 4_096;
const CAUSAL_THREADS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum IdxMode {
    Scalar,
    Bf16Tc,
    Mx8Fp8,
    QtMx8Fp8,
}

tessera_lower::knob_table! {
    kernel "cuda_tree_indexer" as TreeIdxTune;
    tile_keys, knob 64..=2048, dynamic;
    qt_tile_keys, knob 64..=2048, dynamic;
    qt_target_blocks = 64, knob 16..=4096;
    small_tile_blocks = 0, knob 0..=4096;
    small_tile_blocks = 192, chip "sm_121";
    min_blocks, knob 1..=5, unset;
    qt_min_blocks, knob 1..=4, unset;
    tc = 1, knob 0..=1;
    mx8 = 1, knob 0..=1;
    qt_mx8 = 1, knob 0..=1;
    qt_min_rows = 4, knob 1..=64;
    qt64_min_rows = 16, knob 1..=64;
    qt64_long_keys = 0, knob 0..=1_048_576;
    qt64_long_keys = 24_576, chip "sm_121";
}

tessera_device::device_module!(
    tree_idx_text = Cuda("tree_indexer.cu", include_str!("tree_indexer.cu"), LOCAL)
);

fn idx_entry(kf: &str, mode: IdxMode, heads: usize) -> Option<&'static str> {
    match (kf, mode, heads) {
        ("fp8", IdxMode::QtMx8Fp8, 16) => Some("tree_indexer_qt16_mx8_fp8"),
        ("fp8", IdxMode::QtMx8Fp8, 32) => Some("tree_indexer_qt32_mx8_fp8"),
        ("fp8", IdxMode::QtMx8Fp8, 64) => Some("tree_indexer_qt64_mx8_fp8"),
        ("fp8", IdxMode::Mx8Fp8, _) => Some("tree_indexer_mx8_fp8"),
        ("fp8", IdxMode::Bf16Tc, _) => Some("tree_indexer_tc_fp8"),
        ("bf16", IdxMode::Bf16Tc, _) => Some("tree_indexer_tc_bf16"),
        ("fp8", IdxMode::Scalar, _) => Some("tree_indexer_fp8"),
        ("bf16", IdxMode::Scalar, _) => Some("tree_indexer_bf16"),
        ("f32", IdxMode::Scalar, _) => Some("tree_indexer_f32"),
        _ => None,
    }
}

fn idx_source(entry: &'static str, mode: IdxMode, min_blocks: Option<usize>) -> Source {
    let macro_name = if mode == IdxMode::QtMx8Fp8 {
        "TREE_IDX_QT_MIN_BLOCKS"
    } else {
        "TREE_IDX_MIN_BLOCKS"
    };
    let text = tessera_device::cuda_prefixed(tree_idx_text(), min_blocks.map(|v| (macro_name, v)));
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

fn idx_needs(k: &CudaTreeIndexer) -> Needs {
    match k.mode {
        IdxMode::QtMx8Fp8 => Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, QT_SMEM, QT_THREADS)
        },
        IdxMode::Mx8Fp8 => Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, MX8_SMEM, IDX_THREADS)
        },
        IdxMode::Bf16Tc => Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, IDX_SMEM, IDX_THREADS)
        },
        IdxMode::Scalar => needs(Backend::Cuda, IDX_SMEM, IDX_THREADS),
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_indexer",
    sizes = [self.rows, self.out_keys, self.heads, self.dim],
    work = self.rows * self.out_keys * self.heads * self.dim,
    guess = GUESS * match self.mode {
        IdxMode::QtMx8Fp8 => 0.03,
        IdxMode::Mx8Fp8 => 0.05,
        IdxMode::Bf16Tc => 0.08,
        IdxMode::Scalar => 0.12,
    },
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = idx_source(self.entry, self.mode, self.min_blocks),
    launches = idx_launches,
    load = idx_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.out_keys, self.keys, self.context, self.kept.name()),
        (self.heads, self.dim, self.tile_keys, self.k_form.name(), self.mode, self.min_blocks),
        (self.q_bf16, self.w_bf16, self.y_bf16),
    )),
)]
struct CudaTreeIndexer {
    rows: usize,
    out_keys: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    heads: usize,
    dim: usize,
    tile_keys: usize,
    mode: IdxMode,
    min_blocks: Option<usize>,
    q_bf16: bool,
    w_bf16: bool,
    y_bf16: bool,
    k_form: &'static dyn Stored,
    entry: &'static str,
}

fn idx_accepts(k: &CudaTreeIndexer, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => form.name() == k.k_form.name(),
        2 => io_match(k.w_bf16, form),
        _ => !form.narrow(),
    }
}

fn idx_emits(k: &CudaTreeIndexer, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn idx_load(k: &CudaTreeIndexer, _: usize) -> Option<Load> {
    let bx = k.out_keys.div_ceil(k.tile_keys);
    let q_elem = if k.q_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * k.dim) as f64;
    let is_qt = k.mode == IdxMode::QtMx8Fp8;
    let down = if is_qt { k.rows.div_ceil(8) } else { k.rows };
    let group = if is_qt { QT_THREADS } else { IDX_THREADS };
    let k_bytes = k.k_form.bytes(down * k.out_keys * k.dim) as f64;
    let out_bytes = ((if k.y_bf16 { 2 } else { 4 }) * k.rows * k.out_keys) as f64;
    let (trips, flight) = match k.mode {
        IdxMode::QtMx8Fp8 => (
            k.tile_keys.div_ceil(64) as f64 * (k.heads / 16) as f64 * 0.5,
            2048.0,
        ),
        IdxMode::Mx8Fp8 => (
            k.tile_keys.div_ceil(64) as f64 * (k.heads / 16) as f64 * 0.5,
            1024.0,
        ),
        IdxMode::Bf16Tc => (
            k.tile_keys.div_ceil(64) as f64 * (k.heads / 16) as f64,
            1024.0,
        ),
        IdxMode::Scalar => (k.tile_keys.div_ceil(4) as f64 * k.heads as f64, 512.0),
    };
    Some(Load {
        threads: bx * down * group,
        group,
        trips,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        flight,
        ..Load::default()
    })
}

fn idx_launches(k: &CudaTreeIndexer, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(3));
    let args = vec![
        step.read(0),
        step.read(1),
        Arg::KeptHost(step.reads[1]),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.out_keys),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.dim),
        Arg::count(k.tile_keys),
        table,
        Arg::count(page_shift(k.kept)),
        Arg::count(usize::from(k.q_bf16)),
        Arg::count(usize::from(k.w_bf16)),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let is_qt = k.mode == IdxMode::QtMx8Fp8;
    let shape = Shape::Grid {
        across: k.out_keys.div_ceil(k.tile_keys),
        down: if is_qt { k.rows.div_ceil(8) } else { k.rows },
        threads: if is_qt { QT_THREADS } else { IDX_THREADS },
    };
    vec![Launch { args, shape }]
}

/// Matches Kimi-K3.1 DSA Lightning Indexer ending in `Stage::TreeCausal`.
fn check_tree_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Stage(Stage::TreeCausal) = &node.term else {
        return None;
    };
    let (cur, tree_meta) = (node.args[0], node.args[1]);
    let sites::Hits {
        rows,
        out_keys,
        heads,
        dim,
        q,
        by_head,
        keys: k_append,
        kept: ki,
        slots,
    } = tree.site(cur)?;
    let (q_node, k_node) = (tree.node(q), tree.node(k_append));
    if node.shape != [rows, out_keys]
        || tree.node(tree_meta).shape != [rows, 3]
        || heads == 0
        || heads > IDX_MAX_W
        || !heads.checked_mul(dim).is_some_and(|n| n <= IDX_MAX_Q)
        || tree.elements(slots) != rows
        || tree.node(slots).form.dtype() != DType::U32
        || tree.node(tree_meta).form.dtype() != DType::U32
    {
        return None;
    }
    let (_, layout, raw_ctx) = tree.kept_layout(ki)?;
    let (context, kept) = kept_stride(layout, raw_ctx)?;
    let kf = k_node.form.name();
    let scalar_entry = idx_entry(kf, IdxMode::Scalar, heads)?;
    let q_bf16 = form_bf16(q_node.form)?;
    let w_bf16 = form_bf16(tree.node(by_head).form)?;
    let y_bf16 = form_bf16(node.form)?;
    let tune = TreeIdxTune::at(
        &tree.knobs,
        Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    );
    let tc_stride = if dim.is_multiple_of(64) {
        dim / 2
    } else {
        dim / 2 + 2
    };
    let tc_ok = tune.tc() != 0
        && heads >= 16
        && heads.is_multiple_of(16)
        && dim >= 16
        && dim.is_multiple_of(16)
        && heads.checked_mul(tc_stride).is_some_and(|n| n <= TC_WORDS)
        && 64usize
            .checked_mul(tc_stride)
            .is_some_and(|n| n <= TC_WORDS);
    let tc_entry = tc_ok
        .then(|| idx_entry(kf, IdxMode::Bf16Tc, heads))
        .flatten();
    let mx8_ok = tune.tc() != 0
        && tune.mx8() != 0
        && dim == 128
        && (16..=64).contains(&heads)
        && heads.is_multiple_of(16);
    let mx8_entry = mx8_ok
        .then(|| idx_entry(kf, IdxMode::Mx8Fp8, heads))
        .flatten();
    let long_qt64 = tune.qt64_long_keys() > 0 && out_keys >= tune.qt64_long_keys();
    let qt_min_rows = if heads == 64 && !long_qt64 {
        tune.qt64_min_rows()
    } else {
        tune.qt_min_rows()
    };
    let qt_mx8_ok = mx8_ok && tune.qt_mx8() != 0 && rows >= qt_min_rows;
    let qt_mx8_entry = qt_mx8_ok
        .then(|| idx_entry(kf, IdxMode::QtMx8Fp8, heads))
        .flatten();
    let tile_keys = tune.tile_keys(|| {
        let small = (tc_entry.is_some() || mx8_entry.is_some())
            && rows.saturating_mul(out_keys.div_ceil(128)) < tune.small_tile_blocks();
        if out_keys <= 256 || small { 64 } else { 128 }
    });
    let qt_tile_keys = tune.qt_tile_keys(|| {
        let down = rows.div_ceil(8);
        let target_bx = tune.qt_target_blocks().div_ceil(down).max(1);
        let raw = out_keys / target_bx;
        let mut tile = 64usize;
        while tile * 2 <= raw && tile < 1024 {
            tile *= 2;
        }
        tile
    });
    let min_blocks = tune.min_blocks();
    let reads = [q, k_append, by_head, slots, tree_meta];
    let base = CudaTreeIndexer {
        rows,
        out_keys,
        keys: k_node.extents[1],
        context,
        kept,
        sparse: tree.is_sparse_kept(ki),
        heads,
        dim,
        tile_keys,
        mode: IdxMode::Scalar,
        min_blocks,
        q_bf16,
        w_bf16,
        y_bf16,
        k_form: k_node.form,
        entry: scalar_entry,
    };
    let mut drafts = Vec::with_capacity(4);
    if let Some(entry) = qt_mx8_entry {
        let qt_kernel = CudaTreeIndexer {
            tile_keys: qt_tile_keys,
            mode: IdxMode::QtMx8Fp8,
            min_blocks: tune.qt_min_blocks(),
            entry,
            ..base
        };
        drafts.push(Draft::new(qt_kernel, reads, rows * out_keys).choice(0));
    }
    if let Some(entry) = mx8_entry {
        let mx8_kernel = CudaTreeIndexer {
            mode: IdxMode::Mx8Fp8,
            entry,
            ..base
        };
        drafts.push(Draft::new(mx8_kernel, reads, rows * out_keys).choice(1));
    }
    if let Some(entry) = tc_entry {
        let tc_kernel = CudaTreeIndexer {
            mode: IdxMode::Bf16Tc,
            entry,
            ..base
        };
        drafts.push(Draft::new(tc_kernel, reads, rows * out_keys).choice(2));
    }
    drafts.push(Draft::new(base, reads, rows * out_keys).choice(3));
    Some(Ok(drafts))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_causal",
    sizes = [self.len, self.width],
    work = self.len,
    guess = GUESS * 0.25,
    accepts = causal_accepts,
    emits = causal_emits,
    needs = needs(Backend::Cuda, 0, CAUSAL_THREADS),
    order = Order::PerConfig,
    source = idx_source("tree_causal_mask", IdxMode::Scalar, None),
    launches = causal_launches,
)]
struct CudaTreeCausal {
    len: usize,
    width: usize,
    x_bf16: bool,
    y_bf16: bool,
}

fn causal_accepts(k: &CudaTreeCausal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        _ => !form.narrow(),
    }
}

fn causal_emits(k: &CudaTreeCausal, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn causal_launches(k: &CudaTreeCausal, step: &Step) -> Vec<Launch> {
    let blocks = k.len.div_ceil(CAUSAL_THREADS).clamp(1, 65_535);
    let len_u64 = k.len as u64;
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::value(&len_u64),
        Arg::count(k.width),
        Arg::count(usize::from(k.x_bf16)),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across: blocks,
        down: 1,
        threads: CAUSAL_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_tree_causal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Stage = tree.site(at)?;
    let (Stage::TreeCausal, Some(_)) = (&site.stage, site.operand) else {
        return None;
    };
    let x_bf16 = form_bf16(tree.node(site.x).form)?;
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let kernel = CudaTreeCausal {
        len: site.len,
        width: site.width,
        x_bf16,
        y_bf16,
    };
    Some(Ok(vec![Draft::new(kernel, site.reads(), site.len)]))
}

cuda_rule!("cuda_tree_indexer", check = check_tree_indexer);
cuda_rule!("cuda_tree_causal", check = check_tree_causal);
