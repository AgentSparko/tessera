//! Native Metal compressed group DSA indexer rule.

use crate::indexer_metal::{k_fmt_idx, kept_params, plain_fmt};
use tessera_attention::group_plan::{
    GroupPick, GroupPool, ScoreGrid, auto_batch, auto_tiles, group_drafts,
};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Backend, Draft, Kernel, KernelRef, Launch, Load, Needs, Source, Step, T, Tree, load_key,
    plan_target, sites,
};

const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("group_index_metal.metal")
);
const LACKS: &[Backend] = Backend::Metal.others();
const POOL_THREADS: usize = 128;
const POOL_SMEM: usize = 1_024;
const BATCH_THREADS: usize = 256;
const MMA_SMEM: usize = 13_312;
const GEN_SMEM: usize = 1_152;
const GUESS: f64 = 1.0e-12;

tessera_kernel_registry::knob_table! {
    kernel "group_index_metal";
    score_batch, knob 1..=2048, dynamic;
    tile_groups, knob 32..=8192, dynamic;
}

fn g_bytes(fmt: usize) -> usize {
    match fmt {
        3 => 1,
        1 | 2 => 2,
        _ => 4,
    }
}

fn form_match(fmt: usize, form: &dyn Stored) -> bool {
    k_fmt_idx(form) == Some(fmt)
}

/// Parallel Metal group-key pooling kernel for compressed DSA indexing.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_group_pool",
    sizes = [self.p.seqs, self.p.rows.most(), self.p.dim],
    work = self.p.rows.most() * self.p.dim,
    guess = GUESS,
    accepts = pool_accepts,
    emits = f32_out,
    needs = Needs::metal(POOL_THREADS, POOL_SMEM),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "gi_pool_metal"),
    launches = pool_launches,
    commit = pool_commit,
    load = pool_load,
    load_key = load_key((
        (self.p.seqs, self.p.rows, self.p.context, self.p.max_groups, self.p.ratio, self.p.dim, self.p.rope, self.p.keeping as u8),
        (self.p.kept.name(), self.fmts),
    )),
)]
struct MetalGroupPool {
    p: GroupPool,
    /// `[kv, kg, ape, kn, grp]` format codes matching `KvFmt`.
    fmts: [usize; 5],
}

fn f32_out(_: &MetalGroupPool, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn pool_commit(k: &MetalGroupPool) -> Option<KernelRef> {
    let p = k.p;
    p.keeping.twin(|keeping| MetalGroupPool {
        p: GroupPool { keeping, ..p },
        ..*k
    })
}

fn pool_accepts(k: &MetalGroupPool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_match(k.fmts[0], form),
        1 => form_match(k.fmts[1], form),
        2 => form_match(k.fmts[2], form),
        3 => form_match(k.fmts[3], form),
        4 | 5 => form.name() == "u32",
        6 => form_match(k.fmts[4], form),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn pool_load(k: &MetalGroupPool, _: usize) -> Option<Load> {
    Some(k.p.load(g_bytes(k.fmts[4]), POOL_THREADS))
}

fn pool_launches(k: &MetalGroupPool, step: &Step) -> Vec<Launch> {
    let p = &k.p;
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(p.kept, p.context).expect("verified layout");
    let flags = kept_mode
        | (k.fmts[0] << 2)
        | (k.fmts[1] << 4)
        | (k.fmts[2] << 6)
        | (k.fmts[3] << 8)
        | (k.fmts[4] << 10);
    let tail = [
        Arg::count(kept_param),
        Arg::count(page_shift),
        Arg::count(page_mask),
        Arg::count(flags),
        Arg::value(&p.eps),
        Arg::value(&p.theta),
    ];
    p.launches(step, &tail, POOL_THREADS)
}

/// Metal batched group scorer and 4-pass radix top-k selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_group_index",
    sizes = [self.p.rows, self.p.max_groups, self.p.heads, self.p.dim],
    work = self.p.rows * self.p.max_groups * self.p.heads * self.p.dim,
    guess = GUESS,
    accepts = batch_accepts,
    emits = u32_out,
    needs = Needs::metal(BATCH_THREADS, if self.mma { MMA_SMEM } else { GEN_SMEM }),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "gi_batch_metal"),
    launches = batch_launches,
    load = batch_load,
    load_key = load_key((
        (self.p.rows, self.p.max_groups, self.p.context, self.p.ratio, self.p.heads, self.p.dim, self.p.tile_groups),
        (self.p.group_topk, self.p.cand_topk, self.p.kept.name(), self.fmts, self.mma, self.p.batch),
    )),
)]
struct MetalGroupBatch {
    p: GroupPick,
    /// `[q, hw, grp]` format codes matching `KvFmt`.
    fmts: [usize; 3],
    mma: bool,
}

fn u32_out(_: &MetalGroupBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn batch_accepts(k: &MetalGroupBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_match(k.fmts[0], form),
        1 => form_match(k.fmts[1], form),
        2 => form_match(k.fmts[2], form),
        3 | 4 => form.name() == "u32",
        5 => form.name() == "f32",
        _ => false,
    }
}

fn batch_load(k: &MetalGroupBatch, _: usize) -> Option<Load> {
    let p = &k.p;
    let bx = p.score_blocks(k.mma);
    let by = if k.mma { p.rows.div_ceil(2) } else { p.rows };
    let bytes = (by * p.max_groups * p.dim * g_bytes(k.fmts[2])) as f64;
    Some(Load {
        threads: bx.max(1) * by.max(1) * POOL_THREADS,
        group: POOL_THREADS,
        trips: if k.mma {
            p.tile_groups.div_ceil(16) as f64
        } else {
            p.heads as f64
        },
        reads: vec![bytes],
        written: (p.rows * p.cand_topk * 4) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn batch_launches(k: &MetalGroupBatch, step: &Step) -> Vec<Launch> {
    let p = &k.p;
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(p.kept, p.context).expect("verified layout");
    let flags = kept_mode | (k.fmts[0] << 2) | (k.fmts[1] << 4) | (k.fmts[2] << 6);
    let tail = [
        Arg::count(kept_param),
        Arg::count(page_shift),
        Arg::count(page_mask),
        Arg::count(flags),
    ];
    let score = ScoreGrid {
        mode: if k.mma { 0 } else { 1 },
        per_down: if k.mma { 2 } else { 1 },
        threads: POOL_THREADS,
    };
    p.launches(step, &tail, score, BATCH_THREADS)
}

/// Lowers ragged `Op::GroupIndex` to native Metal kernels.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::GroupIndex = tree.site(at)?;
    if site.cfg.tree {
        return None;
    }
    let state = site.state?;
    let ([_, gk], _) = state;
    if site.rows.runtime() {
        return None;
    }
    let [q, hw, kv, kg, ape, kn] = site.reads;
    let q_fmt = plain_fmt(plain(tree.node(q).form))?;
    let hw_fmt = plain_fmt(plain(tree.node(hw).form))?;
    let kv_fmt = plain_fmt(plain(tree.node(kv).form))?;
    let kg_fmt = plain_fmt(plain(tree.node(kg).form))?;
    let ape_fmt = plain_fmt(plain(tree.node(ape).form))?;
    let kn_fmt = plain_fmt(plain(tree.node(kn).form))?;
    let g_fmt = k_fmt_idx(tree.group_cache_form(q))?;
    let (kept, context) = tree.kept_layout(gk).map(|(_, l, c)| (l, c))?;
    kept_params(kept, context)?;
    let rows = site.rows.most();
    let ratio = site.cfg.ratio as usize;
    if ratio == 0 || !site.dim.is_multiple_of(ratio) {
        return None;
    }
    let max_groups = (site.context / ratio).max(1);
    let mma = site.heads > 0
        && site.heads.is_multiple_of(16)
        && site.dim == 128
        && (128usize / ratio).is_multiple_of(4);
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let auto_rows = auto_batch(rows, max_groups, 2);
    let batch = rows.clamp(1, tune.score_batch(|| auto_rows));
    let auto_tg = auto_tiles(max_groups, batch, 2, 160);
    let tile_groups = tune.tile_groups(|| auto_tg).next_multiple_of(32).max(32);
    let pool = MetalGroupPool {
        p: GroupPool::of(&site, tree.keeping(), context, kept),
        fmts: [kv_fmt, kg_fmt, ape_fmt, kn_fmt, g_fmt],
    };
    let sel = MetalGroupBatch {
        p: GroupPick::of(&site, &pool.p, batch, tile_groups),
        fmts: [q_fmt, hw_fmt, g_fmt],
        mma,
    };
    let scratch_len = batch * max_groups;
    Some(group_drafts(&site, state, pool, sel, scratch_len))
}

tessera_lower::rule!("group_index_metal", propose, lacks = LACKS);
