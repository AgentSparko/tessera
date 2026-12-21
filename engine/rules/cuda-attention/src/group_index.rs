//! CUDA Tensor-Core compressed group DSA indexer rule.

use super::stage::{kept_stride, page_shift};
use super::{MLA_COMMON_CUH, io_match, plain_io};
use tessera_attention::group_plan::{
    GroupPick, GroupPool, ScoreGrid, auto_batch, auto_tiles, group_drafts,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, Kernel, KernelRef, Launch, Load, Needs, Source, Step, T, Tree, sites,
};

const KERNEL_GI: &str = include_str!("group_index.cu");
const GI_COMMON_CUH: &str = include_str!("group_index_common.cuh");
pub(crate) const GI_LOCAL: &[(&str, &str)] = &[
    ("mla_common.cuh", MLA_COMMON_CUH),
    ("group_index_common.cuh", GI_COMMON_CUH),
];
const THREADS: usize = 128;
pub(crate) const QT_SMEM: usize = 2 * 32 * 136 * 2 + 128;
pub(crate) const QT_MX8_SMEM: usize = 2 * 32 * 128 + 128;

tessera_lower::knob_table! {
    kernel "fast_group_index";
    score_batch, knob 1..=2048, dynamic;
    tile_groups, knob 32..=8192, dynamic;
    pool_min_blocks, knob 1..=12, unset;
    pool_min_blocks = 10, chip "sm_120";
    pool_min_blocks = 10, chip "sm_121";
    batch_min_blocks, knob 1..=6, unset;
    mx8 = 1, knob 0..=1;
}

tessera_device::device_module!(gi_text = Cuda("group_index.cu", KERNEL_GI, GI_LOCAL));

pub(crate) fn gi_source(entry: &'static str, def: Option<(&'static str, usize)>) -> Source {
    let text = tessera_device::cuda_prefixed(gi_text(), def);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn g_fmt_of(form: &dyn Stored) -> u8 {
    match form.name() {
        "fp8" => 2,
        "bf16" => 1,
        _ => 0,
    }
}

pub(crate) fn g_match(fmt: u8, form: &dyn Stored) -> bool {
    match fmt {
        2 => form.name() == "fp8",
        1 => form.name() == "bf16",
        _ => form.name() == "f32",
    }
}

pub(crate) fn g_bytes(fmt: u8) -> usize {
    match fmt {
        2 => 1,
        1 => 2,
        _ => 4,
    }
}

/// CUDA pooling launch updating per-slot raw state and group cache.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_pool",
    sizes = [self.p.seqs, self.p.rows.most(), self.p.dim],
    work = self.p.rows.most() * self.p.dim,
    accepts = gpool_accepts,
    emits = gpool_emits,
    needs = gpool_needs(),
    order = Order::PerConfig,
    source = gi_source("tessera_group_pool", self.min_blocks.map(|v| ("GI_POOL_MIN_BLOCKS", v as usize))),
    launches = gpool_launches,
    commit = gpool_commit,
    load = gpool_load,
    load_key = tessera_lower::load_key(((self.p.seqs, self.p.rows, self.p.context, self.p.max_groups, self.p.ratio, self.p.dim, self.p.rope, self.p.keeping as u8), (self.p.kept.name(), self.kv_bf16, self.kg_bf16, self.ape_bf16, self.kn_bf16, self.g_fmt, self.min_blocks))),
    unproven,
)]
struct FastGroupPool {
    p: GroupPool,
    kv_bf16: bool,
    kg_bf16: bool,
    ape_bf16: bool,
    kn_bf16: bool,
    g_fmt: u8,
    min_blocks: Option<u32>,
}

pub(crate) fn gpool_needs() -> Needs {
    needs(Backend::Cuda, 1024, 128)
}

fn gpool_emits(_: &FastGroupPool, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn gpool_commit(k: &FastGroupPool) -> Option<KernelRef> {
    let p = k.p;
    p.keeping.twin(|keeping| FastGroupPool {
        p: GroupPool { keeping, ..p },
        ..*k
    })
}

pub(super) fn pool_accepts(bf: [bool; 4], g_fmt: u8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=3 => io_match(bf[input], form),
        4 | 5 => form.name() == "u32",
        6 => g_match(g_fmt, form),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn gpool_accepts(k: &FastGroupPool, input: usize, form: &dyn Stored) -> bool {
    pool_accepts(
        [k.kv_bf16, k.kg_bf16, k.ape_bf16, k.kn_bf16],
        k.g_fmt,
        input,
        form,
    )
}

fn gpool_load(k: &FastGroupPool, _: usize) -> Option<Load> {
    Some(k.p.load(g_bytes(k.g_fmt), THREADS))
}

pub(super) fn pool_launches(p: &GroupPool, step: &Step, bf: [bool; 4], g_fmt: u8) -> Vec<Launch> {
    let tail = [
        Arg::count(p.context),
        Arg::count(page_shift(p.kept)),
        Arg::count(usize::from(bf[0])),
        Arg::count(usize::from(bf[1])),
        Arg::count(usize::from(bf[2])),
        Arg::count(usize::from(bf[3])),
        Arg::count(usize::from(g_fmt)),
        Arg::value(&p.eps),
        Arg::value(&p.theta),
    ];
    p.launches(step, &tail, THREADS)
}

fn gpool_launches(k: &FastGroupPool, step: &Step) -> Vec<Launch> {
    pool_launches(
        &k.p,
        step,
        [k.kv_bf16, k.kg_bf16, k.ape_bf16, k.kn_bf16],
        k.g_fmt,
    )
}

/// CUDA batched group scorer and radix top-k selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_index",
    sizes = [self.p.rows, self.p.max_groups, self.p.heads, self.p.dim],
    work = self.p.rows * self.p.max_groups * self.p.heads * self.p.dim,
    accepts = gbatch_accepts,
    emits = gbatch_emits,
    needs = gbatch_needs(self),
    order = Order::PerConfig,
    source = gi_source(
        if self.mx8 { "tessera_group_batch_mx8" } else { "tessera_group_batch" },
        self.min_blocks.map(|v| ("GI_BATCH_MIN_BLOCKS", v as usize)),
    ),
    launches = gbatch_launches,
    load = gbatch_load,
    load_key = tessera_lower::load_key(((self.p.rows, self.p.max_groups, self.p.context, self.p.ratio, self.p.heads, self.p.dim, self.p.tile_groups), (self.p.group_topk, self.p.cand_topk, self.p.kept.name(), self.q_bf16, self.hw_bf16, self.g_fmt, self.tc, self.mx8, self.min_blocks))),
    unproven,
)]
struct FastGroupBatch {
    p: GroupPick,
    q_bf16: bool,
    hw_bf16: bool,
    g_fmt: u8,
    tc: bool,
    mx8: bool,
    min_blocks: Option<u32>,
}

pub(crate) fn batch_needs(tc: bool, mx8: bool, fallback_smem: usize) -> Needs {
    let smem = if mx8 {
        QT_MX8_SMEM
    } else if tc {
        QT_SMEM
    } else {
        fallback_smem
    };
    Needs {
        fp16_tile: tc,
        ..needs(Backend::Cuda, smem, 256)
    }
}

fn gbatch_needs(k: &FastGroupBatch) -> Needs {
    batch_needs(k.tc, k.mx8, 1088)
}

fn gbatch_emits(_: &FastGroupBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn gbatch_accepts(k: &FastGroupBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => io_match(k.hw_bf16, form),
        2 => g_match(k.g_fmt, form),
        3 | 4 => form.name() == "u32",
        5 => form.name() == "f32",
        _ => false,
    }
}

pub(crate) fn batch_load(p: &GroupPick, tc: bool, g_fmt: u8) -> Option<Load> {
    let bx = p.score_blocks(tc);
    let by = if tc { p.rows.div_ceil(8) } else { p.rows };
    let group = if tc { 256 } else { 128 };
    let bytes = (by * p.max_groups * p.dim * g_bytes(g_fmt)) as f64;
    Some(Load {
        threads: bx.max(1) * by.max(1) * group,
        group,
        trips: if tc {
            p.tile_groups.div_ceil(32) as f64
        } else {
            8.0
        },
        reads: vec![bytes],
        written: (p.rows * p.cand_topk * 4) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn gbatch_load(k: &FastGroupBatch, _: usize) -> Option<Load> {
    batch_load(&k.p, k.tc, k.g_fmt)
}

fn gbatch_launches(k: &FastGroupBatch, step: &Step) -> Vec<Launch> {
    let p = &k.p;
    let tail = [
        Arg::count(p.context),
        Arg::count(page_shift(p.kept)),
        Arg::count(usize::from(k.q_bf16)),
        Arg::count(usize::from(k.hw_bf16)),
        Arg::count(usize::from(k.g_fmt)),
    ];
    let score = ScoreGrid {
        mode: if k.tc { 0 } else { 1 },
        per_down: if k.tc { 8 } else { 1 },
        threads: if k.tc { 256 } else { 128 },
    };
    p.launches(step, &tail, score, 256)
}

/// Shared host plan setup for linear and tree group-index rules.
pub(super) struct GroupSetup {
    pub(super) pool: GroupPool,
    pub(super) pick: GroupPick,
    pub(super) bf16_flags: u8,
    pub(super) g_fmt: u8,
    pub(super) tc: bool,
    pub(super) mx8: bool,
    pub(super) pool_min_blocks: Option<u32>,
    pub(super) batch_min_blocks: Option<u32>,
    pub(super) scratch_len: usize,
}

/// Validates IO forms, tunes tiling, and builds pool/pick geometry.
pub(super) fn group_setup(tree: &Tree, site: &sites::GroupIndex, gk: u32) -> Option<GroupSetup> {
    if site.rows.runtime() {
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
    if ratio == 0 || !site.dim.is_multiple_of(ratio) {
        return None;
    }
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
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let auto_rows = auto_batch(rows, max_groups, 8);
    let batch = rows.clamp(1, tune.score_batch(|| auto_rows));
    let auto_tg = auto_tiles(max_groups, batch, 8, 192);
    let tile_groups = tune.tile_groups(|| auto_tg).next_multiple_of(32).max(32);
    let pool = GroupPool::of(site, tree.keeping(), context, kept);
    let pick = GroupPick::of(site, &pool, batch, tile_groups);
    Some(GroupSetup {
        pool,
        pick,
        bf16_flags,
        g_fmt,
        tc,
        mx8: tc && g_fmt == 2 && tune.mx8() != 0,
        pool_min_blocks: tune.pool_min_blocks().map(|v| v as u32),
        batch_min_blocks: tune.batch_min_blocks().map(|v| v as u32),
        scratch_len: batch * max_groups,
    })
}

/// Lowers ragged `Op::GroupIndex` to Tensor-Core CUDA kernels.
fn check_group_index(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::GroupIndex = tree.site(at)?;
    if site.cfg.tree {
        return super::group_tree::check_tree(tree, &site);
    }
    let state @ ([_, gk], _) = site.state?;
    let s = group_setup(tree, &site, gk)?;
    let bf = |bit: u8| ((s.bf16_flags >> bit) & 1) != 0;
    let pool = FastGroupPool {
        p: s.pool,
        kv_bf16: bf(2),
        kg_bf16: bf(3),
        ape_bf16: bf(4),
        kn_bf16: bf(5),
        g_fmt: s.g_fmt,
        min_blocks: s.pool_min_blocks,
    };
    let sel = FastGroupBatch {
        p: s.pick,
        q_bf16: bf(0),
        hw_bf16: bf(1),
        g_fmt: s.g_fmt,
        tc: s.tc,
        mx8: s.mx8,
        min_blocks: s.batch_min_blocks,
    };
    Some(Ok(group_drafts(&site, state, pool, sel, s.scratch_len)))
}

cuda_rule!("fast_group_index", check = check_group_index);
