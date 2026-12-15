//! Portable tree-verify compressed group DSA indexer rules.

use tessera_attention::group_index::{pool_load, pool_source_of};
use tessera_attention::group_plan::{tree_drafts, zone_shape};
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Ops, Shape, Source, Step, T,
    Tree, ZoneKind, sites,
};

/// Max tree nodes (`u64` ancestor mask width).
const MAX_NODES: usize = u64::BITS as usize;
/// Maximum indexer head width supported in local staging.
const MAX_DIM: usize = 128;
/// Wide loads one pick thread moves per group.
const SCORE_VECTORS: f64 = 8.0;

/// Scores prefix and tree-local groups, emitting KV-indexed picks.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn tree_pick_rows(
    q: Buf<F32>,
    hw: Buf<F32>,
    kv: Buf<F32>,
    kg: Buf<F32>,
    ape: Buf<F32>,
    kn: Buf<F32>,
    #[form(g_form)] grp: Buf<Dyn>,
    raw_in: Buf<F32>,
    slots: Buf<U32>,
    rope_pos: Buf<U32>,
    kv_pos: Buf<U32>,
    parents: Buf<U32>,
    mut scores: BufMut<F32>,
    mut out: BufMut<U32>,
    seqs: u32,
    total_rows: u32,
    max_groups: u32,
    #[build] ratio: u32,
    #[build] heads: u32,
    #[build] dim: u32,
    #[build] rope: u32,
    #[build] group_topk: u32,
    #[build] cand_topk: u32,
    eps: f32,
    theta: f32,
    #[build] g_form: &'static dyn Stored,
) {
    let r = gid();
    if r >= total_rows {
        return;
    }
    let obase = r as u64 * cand_topk as u64;
    for i in 0..cand_topk {
        out[obase + i as u64] = 0xFFFF_FFFFu32;
    }
    let s = slots[r as u64];
    if s >= seqs {
        return;
    }
    let mut rev = [0u32; 64];
    let mut n_anc = 0u32;
    let mut cur = r;
    let mut done = 0u32;
    let mut valid = 1u32;
    for _walk in 0u32..64u32 {
        if done == 0u32 {
            rev[n_anc as usize] = cur;
            n_anc += 1u32;
            let pa = parents[cur as u64];
            if pa == 0xFFFF_FFFFu32 {
                done = 1u32;
            } else if pa < cur && slots[pa as u64] == s {
                cur = pa;
            } else {
                valid = 0u32;
                done = 1u32;
            }
        }
    }
    if valid == 0u32 || n_anc == 0u32 {
        return;
    }
    let root = rev[(n_anc - 1u32) as usize];
    let base = rope_pos[root as u64];
    let p = rope_pos[r as u64];
    let bg_raw = base / ratio;
    let base_g = if bg_raw < max_groups {
        bg_raw
    } else {
        max_groups
    };
    let cur_g = p / ratio;
    let complete = if cur_g < max_groups {
        cur_g
    } else {
        max_groups
    };
    let mut w = 0u32;
    if complete < group_topk {
        for gi in 0..(complete + 1u32) {
            let g = if gi < complete { gi } else { cur_g };
            for sub in 0..ratio {
                if w < cand_topk {
                    let t = g * ratio + sub;
                    let mut idx = 0xFFFF_FFFFu32;
                    if t < base {
                        idx = t;
                    } else if t <= p && (t - base) < n_anc {
                        let nd = rev[(n_anc - 1u32 - (t - base)) as usize];
                        idx = kv_pos[nd as u64];
                    }
                    out[obase + w as u64] = idx;
                    w += 1;
                }
            }
        }
        return;
    }
    let row_w = dim / ratio;
    let sc_base = r as u64 * max_groups as u64;
    let q_base = r as u64 * (heads * dim) as u64;
    let hw_base = r as u64 * heads as u64;
    for g in 0..base_g {
        let g_off = kept_row(s, g * ratio) as u64 * row_w as u64;
        let mut total = 0.0f32;
        for h in 0..heads {
            let qh = q_base + (h * dim) as u64;
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += q[qh + d as u64] * grp[g_off + d as u64];
            }
            if dot > 0.0 {
                total += hw[hw_base + h as u64] * dot;
            }
        }
        scores[sc_base + g as u64] = total;
    }
    let raw_slot = s as u64 * (ratio * 2 * dim) as u64;
    let start = dim - rope;
    let mut tmp = [0.0f32; 128];
    for g in base_g..complete {
        let mut sq = 0.0f32;
        for d in 0..dim {
            let mut mg = -1.0e38f32;
            for k in 0..ratio {
                let t = g * ratio + k;
                let mut kg_v = 0.0f32;
                if t < base {
                    kg_v = raw_in[raw_slot + (k * 2 * dim + dim + d) as u64];
                } else if (t - base) < n_anc {
                    let nd = rev[(n_anc - 1u32 - (t - base)) as usize];
                    kg_v = kg[nd as u64 * dim as u64 + d as u64];
                }
                let v = kg_v + ape[(k * dim + d) as u64];
                if v > mg {
                    mg = v;
                }
            }
            let mut sum_e = 0.0f32;
            let mut acc = 0.0f32;
            for k in 0..ratio {
                let t = g * ratio + k;
                let mut kv_v = 0.0f32;
                let mut kg_v = 0.0f32;
                if t < base {
                    let kb = raw_slot + (k * 2 * dim) as u64;
                    kv_v = raw_in[kb + d as u64];
                    kg_v = raw_in[kb + dim as u64 + d as u64];
                } else if (t - base) < n_anc {
                    let nd = rev[(n_anc - 1u32 - (t - base)) as usize];
                    kv_v = kv[nd as u64 * dim as u64 + d as u64];
                    kg_v = kg[nd as u64 * dim as u64 + d as u64];
                }
                let e = exp(kg_v + ape[(k * dim + d) as u64] - mg);
                sum_e += e;
                acc += e * kv_v;
            }
            let pooled = acc / sum_e;
            tmp[d as usize] = pooled;
            sq += pooled * pooled;
        }
        if eps >= 0.0f32 {
            let inv = rsqrt(sq / dim as f32 + eps);
            for d in 0..dim {
                tmp[d as usize] = tmp[d as usize] * inv * kn[d as u64];
            }
        }
        let pairs = rope / 2u32;
        let gpos = (g * ratio) as f32;
        for pr in 0..pairs {
            let i0 = start + 2u32 * pr;
            let i1 = i0 + 1u32;
            let ang = gpos * pow(theta, -((2u32 * pr) as f32) / rope as f32);
            let c = cos(ang);
            let sn = sin(ang);
            let x0 = tmp[i0 as usize];
            let x1 = tmp[i1 as usize];
            tmp[i0 as usize] = x0 * c - x1 * sn;
            tmp[i1 as usize] = x1 * c + x0 * sn;
        }
        let mut total = 0.0f32;
        for h in 0..heads {
            let qh = q_base + (h * dim) as u64;
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += q[qh + d as u64] * tmp[d as usize];
            }
            if dot > 0.0 {
                total += hw[hw_base + h as u64] * dot;
            }
        }
        scores[sc_base + g as u64] = total;
    }
    let take = if group_topk > 1 { group_topk - 1 } else { 0 };
    for ti in 0..(take + 1u32) {
        let mut sel_g = cur_g;
        if ti < take {
            let mut best_g = 0u32;
            let mut best_v = -1.0e38f32;
            let mut found = 0u32;
            for g in 0..complete {
                let v = scores[sc_base + g as u64];
                if found == 0 || v > best_v {
                    best_v = v;
                    best_g = g;
                    found = 1;
                }
            }
            scores[sc_base + best_g as u64] = -1.0e38f32;
            sel_g = best_g;
        }
        for sub in 0..ratio {
            if w < cand_topk {
                let t = sel_g * ratio + sub;
                let mut idx = 0xFFFF_FFFFu32;
                if t < base {
                    idx = t;
                } else if t <= p && (t - base) < n_anc {
                    let nd = rev[(n_anc - 1u32 - (t - base)) as usize];
                    idx = kv_pos[nd as u64];
                }
                out[obase + w as u64] = idx;
                w += 1;
            }
        }
    }
}

/// Tree-verify pool step: no-op on peek, commits accepted chain.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.rows.most(), (self.context / self.ratio).max(1), self.dim],
    work = self.rows.most() * self.dim,
    runs_on = self.zone,
    accepts = tpool_accepts,
    emits = tpool_emits,
    source = tpool_source(self),
    launches = tpool_launches,
    commit = tpool_commit,
    shape = Shape::Line(1),
    load = tpool_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.context, self.ratio, self.dim, self.rope, self.keeping as u8), (self.kept.name(), self.g_form.name()))),
    no_spare,
    unproven,
)]
struct TreePoolStep {
    zone: ZoneKind,
    keeping: Keeping,
    seqs: usize,
    rows: Extent,
    context: usize,
    ratio: usize,
    dim: usize,
    rope: usize,
    eps: f32,
    theta: f32,
    kept: &'static dyn Layout,
    g_form: &'static dyn Stored,
}

impl TreePoolStep {
    fn name(&self) -> &'static str {
        match self.zone {
            ZoneKind::Cpu => "cpu_group_tree_pool",
            _ => "group_tree_pool",
        }
    }
}

fn tpool_emits(_: &TreePoolStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn tpool_commit(k: &TreePoolStep) -> Option<KernelRef> {
    k.keeping.twin(|keeping| TreePoolStep { keeping, ..*k })
}

fn tpool_accepts(k: &TreePoolStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        4 | 5 => form.name() == "u32",
        6 => form.name() == k.g_form.name(),
        _ => form.name() == "f32",
    }
}

fn tpool_source(k: &TreePoolStep) -> Source {
    pool_source_of(true, (k.ratio, k.dim, k.rope), k.kept, k.g_form)
}

fn tpool_launches(k: &TreePoolStep, step: &Step) -> Vec<Launch> {
    if k.keeping != Keeping::Commits || k.seqs == 0 {
        return Vec::new();
    }
    let max_groups = k.context / k.ratio;
    let shape = zone_shape(k.zone, k.seqs);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(7),
        k.keeping.keep(step),
        step.read(6),
    ];
    args.extend(step.kept_for(k.kept, true));
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::count(max_groups),
        Arg::count(0),
        Arg::value(&k.eps),
        Arg::value(&k.theta),
    ]);
    args.extend(
        k.kept
            .values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch { args, shape }]
}

fn tpool_load(k: &TreePoolStep, _: usize) -> Option<Load> {
    pool_load(
        true,
        k.seqs,
        k.rows.most(),
        k.context,
        k.ratio,
        k.dim,
        k.g_form,
    )
}

/// Tree-verify group scoring and KV-mapped candidate selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.total_rows.most(), (self.context / self.ratio).max(1), self.heads, self.dim, self.cand_topk],
    work = self.total_rows.most() * self.heads * self.dim,
    runs_on = self.zone,
    accepts = tpick_accepts,
    emits = tpick_emits,
    source = tpick_source(self),
    launches = tpick_launches,
    shape = Shape::Line(1),
    load = tpick_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.context, self.ratio, self.heads, self.dim, self.rope), (self.group_topk, self.cand_topk, self.kept.name(), self.g_form.name()))),
    unproven,
)]
struct TreePickStep {
    zone: ZoneKind,
    seqs: usize,
    total_rows: Extent,
    context: usize,
    ratio: usize,
    heads: usize,
    dim: usize,
    rope: usize,
    group_topk: usize,
    cand_topk: usize,
    eps: f32,
    theta: f32,
    kept: &'static dyn Layout,
    g_form: &'static dyn Stored,
}

impl TreePickStep {
    fn name(&self) -> &'static str {
        match self.zone {
            ZoneKind::Cpu => "cpu_group_tree_pick",
            _ => "group_tree_pick",
        }
    }
}

fn tpick_emits(_: &TreePickStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn tpick_accepts(k: &TreePickStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        6 => form.name() == k.g_form.name(),
        8..=11 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

fn tpick_source(k: &TreePickStep) -> Source {
    let [r, h, d, rp, gt, ct] = [
        k.ratio as u32,
        k.heads as u32,
        k.dim as u32,
        k.rope as u32,
        k.group_topk as u32,
        k.cand_topk as u32,
    ];
    let body = kept::attach(tree_pick_rows_ir(r, h, d, rp, gt, ct, k.g_form), k.kept);
    let entry = format!(
        "plan_group_tree_pick_{}_{}_{}_{}_{}_{}_{}_{}",
        k.kept.name(),
        k.g_form.name(),
        r,
        h,
        d,
        rp,
        gt,
        ct,
    );
    Source::named(body, entry)
}

fn tpick_launches(k: &TreePickStep, step: &Step) -> Vec<Launch> {
    let total = k.total_rows.most();
    let max_groups = k.context / k.ratio;
    let shape = zone_shape(k.zone, total);
    let mut args: Vec<Arg> = (0..13).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.extend(step.kept_for(k.kept, true));
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::count(max_groups),
        Arg::value(&k.eps),
        Arg::value(&k.theta),
    ]);
    args.extend(
        k.kept
            .values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch { args, shape }]
}

fn tpick_load(k: &TreePickStep, _: usize) -> Option<Load> {
    let rows = k.total_rows.most().max(1);
    let max_groups = (k.context / k.ratio).max(1);
    let r = rows as f64;
    let dim = k.dim as f64;
    let groups = max_groups as f64;
    let g_bytes = k.g_form.bytes(2) as f64 / 2.0;
    let bytes = r * groups * dim * g_bytes;
    Some(Load {
        threads: rows,
        group: 256.min(rows),
        trips: groups,
        trip: Ops {
            loads: SCORE_VECTORS,
            stores: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![bytes, r * k.heads as f64 * dim * 4.0],
        written: r * groups * 4.0 + r * k.cand_topk as f64 * 4.0,
        flight: 16.0,
        ..Load::default()
    })
}

/// Proposes portable tree-verify group indexer drafts for `at`.
fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::GroupIndex = tree.site(at)?;
    if !site.cfg.tree || tree.keeping() == Keeping::Stores {
        return None;
    }
    let state @ ([_, gk], _) = site.state?;
    let tree_ids = site.tree?;
    if site.rows.most() == 0 || site.rows.most() > MAX_NODES || site.dim > MAX_DIM {
        return None;
    }
    let ratio = site.cfg.ratio as usize;
    let (_, kept, context) = tree.kept_layout(gk)?;
    let g_form = tree.group_cache_form(site.reads[0]);
    if g_form.name() == F32_FORM.name() && context == 0 {
        return None;
    }
    let max_groups = (context / ratio).max(1);
    let scores_len = site.rows.most() * max_groups;
    let pool = TreePoolStep {
        zone,
        keeping: tree.keeping(),
        seqs: site.seqs,
        rows: site.rows,
        context,
        ratio,
        dim: site.dim,
        rope: site.cfg.rope as usize,
        eps: site.cfg.eps,
        theta: site.cfg.theta,
        kept,
        g_form,
    };
    let pick = TreePickStep {
        zone,
        seqs: site.seqs,
        total_rows: site.rows,
        context,
        ratio,
        heads: site.heads,
        dim: site.dim,
        rope: site.cfg.rope as usize,
        group_topk: site.cfg.group_topk as usize,
        cand_topk: site.cfg.candidate_topk as usize,
        eps: site.cfg.eps,
        theta: site.cfg.theta,
        kept,
        g_form,
    };
    Some(tree_drafts(&site, state, tree_ids, pool, pick, scores_len))
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, tree, at)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, tree, at)
}

tessera_lower::rule!("cpu_group_tree_index", on_cpu);
tessera_lower::rule!("group_tree_index", on_gpu);
