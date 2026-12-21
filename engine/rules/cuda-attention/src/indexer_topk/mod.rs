//! Lossless reverse-order streaming MXFP8 Lightning Indexer + Top-K rule.

use crate::stage::{kept_stride, page_shift};
use crate::{LOCAL, io_match, plain_io};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{DType, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    plan_target, sites,
};

const KERNEL: &str = include_str!("indexer_topk.cu");
const IDXTK_SMEM: usize = 3 * 64 * 128 + 8 * 256 * 8 + 112;
const IDXTK_MIN_K: usize = 33;
const IDXTK_MAX_K: usize = 2048;

tessera_device::device_module!(pub(crate) idxtk_source = Cuda("indexer_topk.cu", KERNEL, LOCAL));

tessera_lower::knob_table! {
    kernel "fast_indexer_topk" as IdxTopkTune;
    min_rows = 32, knob 1..=65_536;
    min_blocks, knob 1..=8, unset;
}

/// Shared key-cache layout metadata for indexer kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdxCache {
    pub(crate) rows: usize,
    pub(crate) out_keys: usize,
    pub(crate) keys: Extent,
    pub(crate) context: usize,
    pub(crate) kept: &'static dyn Layout,
}

/// Fused lossless reverse-order streaming MXFP8 Lightning Indexer + Top-K.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_indexer_topk",
    sizes = [self.cache.rows, self.cache.out_keys, self.k],
    work = self.cache.rows * self.cache.out_keys * 32 * 128,
    accepts = idxtk_accepts,
    emits = form.name() == "u32",
    needs = idxtk_needs(),
    order = Order::PerConfig,
    source = idxtk_entry(self),
    launches = idxtk_launches,
    load = idxtk_load,
    load_key = tessera_lower::load_key((
        self.cache.rows,
        self.cache.out_keys,
        self.cache.keys,
        self.cache.context,
        self.cache.kept.name(),
        self.k,
        self.whole,
        self.min_blocks,
        self.x_bf16,
        self.o_bf16,
    )),
    unproven,
)]
struct FastIndexerTopk {
    cache: IdxCache,
    k: usize,
    whole: usize,
    min_blocks: Option<u32>,
    x_bf16: bool,
    o_bf16: bool,
}

fn idxtk_entry(k: &FastIndexerTopk) -> Source {
    let mb = k.min_blocks.map(|v| ("IDXTK_MIN_BLOCKS", v as usize));
    let defs = io_defs(mb, k.x_bf16, false, k.o_bf16);
    let text = tessera_device::cuda_prefixed(idxtk_source(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: "tessera_indexer_topk_mx8",
    }
}

fn idxtk_accepts(k: &FastIndexerTopk, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 => form.name() == "fp8",
        2 => io_match(k.o_bf16, form),
        _ => form.name() == "u32",
    }
}

fn idxtk_needs() -> Needs {
    Needs {
        fp16_tile: true,
        mxfp8_tile: true,
        ..needs(Backend::Cuda, IDXTK_SMEM, 256)
    }
}

fn idxtk_load(k: &FastIndexerTopk, _: usize) -> Option<Load> {
    let c = k.cache;
    let blocks = c.rows.div_ceil(8);
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * c.rows * 32 * 128) as f64;
    let k_bytes = (blocks * c.out_keys * 128) as f64;
    let out_bytes = (4 * c.rows * k.k) as f64;
    Some(Load {
        threads: blocks * 256,
        group: 256,
        trips: c.out_keys.div_ceil(32) as f64 * 2.0,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

pub(crate) fn idx_launch_args(
    step: &Step,
    c: IdxCache,
    extra_out: bool,
    tail: impl IntoIterator<Item = Arg>,
) -> Vec<Arg> {
    let shift = page_shift(c.kept);
    let table = step.kept_for(c.kept, true).unwrap_or_else(|| step.read(3));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
    ];
    if extra_out {
        args.push(step.out_at(1));
    }
    args.extend([
        Arg::count(c.rows),
        Arg::count(c.out_keys),
        Arg::size(c.keys),
        Arg::count(c.context),
    ]);
    args.extend(tail);
    args.extend([table, Arg::count(shift)]);
    args
}

fn idxtk_launches(k: &FastIndexerTopk, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.cache.rows.div_ceil(8),
        down: 1,
        threads: 256,
    };
    let args = idx_launch_args(step, k.cache, true, [Arg::count(k.k), Arg::count(k.whole)]);
    vec![Launch { args, shape }]
}

pub(crate) fn check_indexer_topk(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    if first != 0 || rows == 0 || !(IDXTK_MIN_K..=IDXTK_MAX_K).contains(&k) || width <= k {
        return None;
    }
    if tree.root(x)
        || tree.outputs.iter().any(|&(o, _)| o == x)
        || tree.readers_of(x).len() != 1
        || tree.node(x).form.name() != "f32"
    {
        return None;
    }
    let causal = tree.node(x);
    if causal.term != Term::Stage(Stage::Causal) {
        return None;
    }
    let (cur, positions) = (causal.args[0], causal.args[1]);
    let sites::Hits {
        rows: h_rows,
        out_keys,
        heads,
        dim,
        q,
        by_head,
        keys: k_append,
        kept: ki,
        slots,
    } = tree.site(cur)?;
    if h_rows != rows || out_keys != width || heads != 32 || dim != 128 {
        return None;
    }
    let per_row = |t: T| tree.elements(t) == rows && tree.node(t).form.dtype() == DType::U32;
    if tree.elements(x) != rows * out_keys || !per_row(slots) || !per_row(positions) {
        return None;
    }
    let (q_node, k_node) = (tree.node(q), tree.node(k_append));
    if k_node.form.name() != "fp8"
        || !plain_io(q_node.form)
        || !plain_io(tree.node(by_head).form)
        || q_node.extents[0].runtime()
        || crate::tune::indexer(tree, rows).fp8_q() == 0
    {
        return None;
    }
    let tune = IdxTopkTune::at(&tree.knobs, plan_target(tree, rows));
    if rows < tune.min_rows() {
        return None;
    }
    let (_, raw_ctx) = tree.kept_rows(ki)?;
    let (context, kept) = kept_stride(tree.kept, raw_ctx)?;
    let kernel = FastIndexerTopk {
        cache: IdxCache {
            rows,
            out_keys,
            keys: k_node.extents[1],
            context,
            kept,
        },
        k,
        whole,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        x_bf16: q_node.form.name() == "bf16",
        o_bf16: tree.node(by_head).form.name() == "bf16",
    };
    let reads = [q, k_append, by_head, slots, positions];
    // Two u64[k] ping-pong buffers per row (4*k f32 words).
    let scratch_words = rows.checked_mul(4)?.checked_mul(k)?;
    Some(Ok(vec![
        Draft::new(kernel, reads, rows * k).scratch(scratch_words),
    ]))
}

pub(crate) fn indexer_can_skip_tail(
    tree: &Tree,
    at: T,
    out_keys: usize,
    y_bf16: bool,
    keys_runtime: bool,
) -> bool {
    let readers = tree.readers_of(at);
    let min_w = if tree.chip == "sm_121" { 2048 } else { 16_384 };
    keys_runtime
        && !y_bf16
        && !tree.outputs.iter().any(|&(o, _)| o == at)
        && !readers.is_empty()
        && readers.iter().all(|&r| {
            tree.site::<sites::Top>(r).is_some_and(|top| {
                top.x == at
                    && top.first == 0
                    && top.width == out_keys
                    && (IDXTK_MIN_K..=IDXTK_MAX_K).contains(&top.k)
                    && top.width > top.k
                    && top.width >= min_w
            })
        })
}

cuda_rule!("fast_indexer_topk", check = check_indexer_topk);
