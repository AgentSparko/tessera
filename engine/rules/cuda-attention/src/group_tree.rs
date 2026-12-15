//! CUDA Tensor-Core tree-verify compressed group DSA indexer rule.

use super::group_index::{
    GI_LOCAL, batch_load, batch_needs, g_bytes, g_fmt_of, g_match, gi_source, gpool_needs,
};
use super::stage::{kept_stride, page_shift};
use super::{io_match, plain_io};
use tessera_attention::group_plan::{GroupPick, GroupPool, auto_batch, auto_tiles, tree_drafts};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, Keeping, Kernel, KernelRef, Launch, Load, Needs, Shape, Source, Step,
    Tree, sites,
};

const KERNEL_GT: &str = include_str!("group_tree.cu");
const POOL_THREADS: usize = 128;
const MAX_NODES: usize = u64::BITS as usize;
const MAX_DIM: usize = 128;

tessera_device::device_module!(gt_text = Cuda("group_tree.cu", KERNEL_GT, GI_LOCAL));

fn gt_source(entry: &'static str, def: Option<(&'static str, usize)>) -> Source {
    let text = tessera_device::cuda_prefixed(gt_text(), def);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

/// CUDA tree-verify pool step: no-op on peek, commits accepted chain.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_tree_pool",
    sizes = [self.p.seqs, self.p.rows.most(), self.p.dim],
    work = self.p.rows.most() * self.p.dim,
    accepts = tpool_accepts,
    emits = tpool_emits,
    needs = gpool_needs(),
    order = Order::PerConfig,
    source = gi_source("tessera_group_pool", self.min_blocks.map(|v| ("GI_POOL_MIN_BLOCKS", v as usize))),
    launches = tpool_launches,
    commit = tpool_commit,
    load = tpool_load,
    load_key = tessera_lower::load_key(((self.p.seqs, self.p.rows, self.p.context, self.p.max_groups, self.p.ratio, self.p.dim, self.p.rope, self.p.keeping as u8), (self.p.kept.name(), self.bf16_flags, self.g_fmt, self.min_blocks))),
    no_spare,
    unproven,
)]
struct FastTreePool {
    p: GroupPool,
    bf16_flags: u8,
    g_fmt: u8,
    min_blocks: Option<u32>,
}

fn tpool_emits(_: &FastTreePool, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn tpool_commit(k: &FastTreePool) -> Option<KernelRef> {
    let p = k.p;
    p.keeping.twin(|keeping| FastTreePool {
        p: GroupPool { keeping, ..p },
        ..*k
    })
}

fn tpool_accepts(k: &FastTreePool, input: usize, form: &dyn Stored) -> bool {
    let bf = |bit: u8| ((k.bf16_flags >> bit) & 1) != 0;
    match input {
        0 => io_match(bf(2), form),
        1 => io_match(bf(3), form),
        2 => io_match(bf(4), form),
        3 => io_match(bf(5), form),
        4 | 5 => form.name() == "u32",
        6 => g_match(k.g_fmt, form),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn tpool_load(k: &FastTreePool, _: usize) -> Option<Load> {
    Some(k.p.load(g_bytes(k.g_fmt), POOL_THREADS))
}

fn tpool_launches(k: &FastTreePool, step: &Step) -> Vec<Launch> {
    if k.p.keeping != Keeping::Commits {
        return Vec::new();
    }
    let p = &k.p;
    let bf = |bit: u8| usize::from(((k.bf16_flags >> bit) & 1) != 0);
    let tail = [
        Arg::count(p.context),
        Arg::count(page_shift(p.kept)),
        Arg::count(bf(2)),
        Arg::count(bf(3)),
        Arg::count(bf(4)),
        Arg::count(bf(5)),
        Arg::count(usize::from(k.g_fmt)),
        Arg::value(&p.eps),
        Arg::value(&p.theta),
    ];
    p.launches(step, &tail, POOL_THREADS)
}

/// CUDA tree-verify prefix/tree scorer and KV-mapped radix selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_tree_index",
    sizes = [self.p.rows, self.p.max_groups, self.p.heads, self.p.dim],
    work = self.p.rows * self.p.max_groups * self.p.heads * self.p.dim,
    accepts = tbatch_accepts,
    emits = tbatch_emits,
    needs = tbatch_needs(self),
    order = Order::PerConfig,
    source = gt_source(
        if self.mx8 { "tessera_group_tree_batch_mx8" } else { "tessera_group_tree_batch" },
        self.min_blocks.map(|v| ("GI_BATCH_MIN_BLOCKS", v as usize)),
    ),
    launches = tbatch_launches,
    load = tbatch_load,
    load_key = tessera_lower::load_key(((self.seqs, self.p.rows, self.p.max_groups, self.p.context, self.p.ratio, self.p.heads, self.p.dim, self.rope, self.p.tile_groups), (self.p.group_topk, self.p.cand_topk, self.p.kept.name(), self.bf16_flags, self.g_fmt, self.tc, self.mx8, self.min_blocks))),
    unproven,
)]
struct FastTreeBatch {
    p: GroupPick,
    seqs: usize,
    rope: usize,
    eps: f32,
    theta: f32,
    bf16_flags: u8,
    g_fmt: u8,
    tc: bool,
    mx8: bool,
    min_blocks: Option<u32>,
}

fn tbatch_needs(k: &FastTreeBatch) -> Needs {
    batch_needs(k.tc, k.mx8)
}

fn tbatch_emits(_: &FastTreeBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn tbatch_accepts(k: &FastTreeBatch, input: usize, form: &dyn Stored) -> bool {
    let bf = |bit: u8| ((k.bf16_flags >> bit) & 1) != 0;
    match input {
        0..=5 => io_match(bf(input as u8), form),
        6 => g_match(k.g_fmt, form),
        7 | 12 => form.name() == "f32",
        8..=11 => form.name() == "u32",
        _ => false,
    }
}

fn tbatch_load(k: &FastTreeBatch, _: usize) -> Option<Load> {
    batch_load(&k.p, k.tc, k.g_fmt)
}

fn tbatch_launches(k: &FastTreeBatch, step: &Step) -> Vec<Launch> {
    let p = &k.p;
    let table = step.kept_for(p.kept, true).unwrap_or_else(|| step.read(8));
    let score_bx = p.score_blocks(k.tc).max(1);
    let per_down = if k.tc { 8 } else { 1 };
    let score_threads = if k.tc { 256 } else { 128 };
    let score_mode = if k.tc { 0 } else { 1 };
    let mut out = Vec::new();
    let mut m0 = 0usize;
    while m0 < p.rows {
        let nm = (p.rows - m0).min(p.batch);
        let mk_args = |mode: usize| {
            let mut args: Vec<Arg> = (0..13).map(|i| step.read(i)).collect();
            args.extend([
                step.out(),
                table.clone(),
                Arg::count(mode),
                Arg::count(m0),
                Arg::count(nm),
                Arg::count(k.seqs),
                Arg::count(p.max_groups),
                Arg::count(p.ratio),
                Arg::count(p.heads),
                Arg::count(p.dim),
                Arg::count(k.rope),
                Arg::count(p.group_topk),
                Arg::count(p.cand_topk),
                Arg::count(p.tile_groups),
                Arg::count(p.context),
                Arg::count(page_shift(p.kept)),
                Arg::count(usize::from(k.bf16_flags)),
                Arg::count(usize::from(k.g_fmt)),
                Arg::value(&k.eps),
                Arg::value(&k.theta),
            ]);
            args
        };
        out.push(Launch {
            args: mk_args(score_mode),
            shape: Shape::Grid {
                across: score_bx,
                down: nm.div_ceil(per_down),
                threads: score_threads,
            },
        });
        out.push(Launch {
            args: mk_args(2),
            shape: Shape::Grid {
                across: nm,
                down: 1,
                threads: 128,
            },
        });
        out.push(Launch {
            args: mk_args(3),
            shape: Shape::Grid {
                across: nm,
                down: 1,
                threads: 256,
            },
        });
        m0 += nm;
    }
    out
}

/// Lowers tree-verify `Op::GroupIndex` to CUDA Tensor-Core kernels.
pub(crate) fn check_tree(
    tree: &Tree,
    site: &sites::GroupIndex,
) -> Option<Result<Vec<Draft>, String>> {
    let state @ ([_, gk], _) = site.state?;
    let tree_ids = site.tree?;
    if tree.keeping() == Keeping::Stores
        || site.rows.runtime()
        || site.rows.most() == 0
        || site.rows.most() > MAX_NODES
        || site.dim > MAX_DIM
    {
        return None;
    }
    for t in site.reads {
        if !plain_io(tree.node(t).form) {
            return None;
        }
    }
    let (_, raw_ctx) = tree.kept_rows(gk)?;
    let (context, kept) = kept_stride(tree.kept, raw_ctx)?;
    let rows = site.rows.most();
    let ratio = site.cfg.ratio as usize;
    let max_groups = (site.context / ratio).max(1);
    let mut bf16_flags = 0u8;
    for (i, t) in site.reads.into_iter().enumerate() {
        if tree.node(t).form.name() == "bf16" {
            bf16_flags |= 1u8 << i;
        }
    }
    let g_fmt = g_fmt_of(tree.group_cache_form(site.reads[0]));
    let tc = site.heads > 0
        && site.heads.is_multiple_of(16)
        && site.dim == 128
        && (128usize / ratio).is_multiple_of(8);
    let tune = super::group_index::Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let auto_rows = auto_batch(rows, max_groups, 8);
    let batch = rows.clamp(1, tune.score_batch(|| auto_rows));
    let auto_tg = auto_tiles(max_groups, batch, 8, 192);
    let tile_groups = tune.tile_groups(|| auto_tg).next_multiple_of(32).max(32);
    let pool = FastTreePool {
        p: GroupPool::of(site, tree.keeping(), context, kept),
        bf16_flags,
        g_fmt,
        min_blocks: tune.pool_min_blocks().map(|v| v as u32),
    };
    let sel = FastTreeBatch {
        p: GroupPick::of(site, &pool.p, batch, tile_groups),
        seqs: site.seqs,
        rope: site.cfg.rope as usize,
        eps: site.cfg.eps,
        theta: site.cfg.theta,
        bf16_flags,
        g_fmt,
        tc,
        mx8: tc && g_fmt == 2 && tune.mx8() != 0,
        min_blocks: tune.batch_min_blocks().map(|v| v as u32),
    };
    let scratch_len = batch * max_groups;
    Some(Ok(tree_drafts(
        site,
        state,
        tree_ids,
        pool,
        sel,
        scratch_len,
    )))
}
