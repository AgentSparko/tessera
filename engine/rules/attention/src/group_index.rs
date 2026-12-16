//! Portable compressed group DSA indexer for CPU and fallback GPUs.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Ops, Read, Shape, Source, Step,
    T, Tree, ZoneKind, sites, small,
};

/// Compressed group pooling for whole-sequence and ragged modes.
#[kernel]
fn pool_groups<const RAGGED: bool>(
    kv: Buf<F32>,
    kg: Buf<F32>,
    ape: Buf<F32>,
    kn: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    raw_in: Buf<F32>,
    mut raw_out: BufMut<F32>,
    #[form(g_form)] mut grp: BufMut<Dyn>,
    seqs: u32,
    rows: u32,
    max_groups: u32,
    copy_raw: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    #[build] rope: u32,
    eps: f32,
    theta: f32,
    #[build] g_form: &'static dyn Stored,
) {
    let idx = gid();
    let total = if RAGGED { seqs } else { seqs * max_groups };
    if idx >= total {
        return;
    }
    let start = dim - rope;
    let iters = if RAGGED { rows } else { 1u32 };
    let row_w = dim / ratio;
    let raw_elems = ratio * 2 * dim;
    let raw_slot = idx as u64 * raw_elems as u64;
    if RAGGED && copy_raw != 0 {
        for i in 0..raw_elems {
            raw_out[raw_slot + i as u64] = raw_in[raw_slot + i as u64];
        }
    }
    for r in 0..iters {
        let mut fire = !RAGGED;
        let mut g = if RAGGED { 0u32 } else { idx % max_groups };
        let mut dst = idx as u64 * dim as u64;
        // Only the last of repeated rows writes.
        let dup = r + 1u32 < rows
            && slots[(r + 1u32) as u64] == idx
            && positions[(r + 1u32) as u64] == positions[r as u64];
        if RAGGED && slots[r as u64] == idx && !dup {
            let p = positions[r as u64];
            let sub = p % ratio;
            let rbase = raw_slot + (sub * 2 * dim) as u64;
            let src = r as u64 * dim as u64;
            for d in 0..dim {
                raw_out[rbase + d as u64] = kv[src + d as u64];
                raw_out[rbase + (dim + d) as u64] = kg[src + d as u64];
            }
            g = p / ratio;
            if sub + 1 == ratio && g < max_groups {
                dst = kept_row(idx, g * ratio) as u64 * row_w as u64;
                fire = true;
            }
        }
        if fire {
            let s = if RAGGED { idx } else { idx / max_groups };
            let mut sq = 0.0f32;
            let mut inv = 1.0f32;
            let passes = if eps >= 0.0f32 { 2u32 } else { 1u32 };
            let gpos = (g * ratio) as f32;
            for pass in 0..passes {
                let write = pass + 1 == passes;
                let mut prev = 0.0f32;
                for d in 0..dim {
                    let mut mg = -1.0e38f32;
                    for k in 0..ratio {
                        let v = if RAGGED {
                            raw_out[raw_slot + (k * 2 * dim + dim + d) as u64]
                        } else {
                            kg[(s * rows + g * ratio + k) as u64 * dim as u64 + d as u64]
                        } + ape[(k * dim + d) as u64];
                        if v > mg {
                            mg = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    let mut acc = 0.0f32;
                    for k in 0..ratio {
                        let gk = if RAGGED {
                            raw_out[raw_slot + (k * 2 * dim + dim + d) as u64]
                        } else {
                            kg[(s * rows + g * ratio + k) as u64 * dim as u64 + d as u64]
                        };
                        let vk = if RAGGED {
                            raw_out[raw_slot + (k * 2 * dim + d) as u64]
                        } else {
                            kv[(s * rows + g * ratio + k) as u64 * dim as u64 + d as u64]
                        };
                        let e = exp(gk + ape[(k * dim + d) as u64] - mg);
                        sum_e += e;
                        acc += e * vk;
                    }
                    let pooled = acc / sum_e;
                    if !write {
                        sq += pooled * pooled;
                    } else {
                        let val = if eps >= 0.0f32 {
                            pooled * inv * kn[d as u64]
                        } else {
                            pooled
                        };
                        if d < start {
                            grp[dst + d as u64] = val;
                        } else if (d - start) % 2 == 0 {
                            prev = val;
                        } else {
                            let pr = (d - start) / 2;
                            let ang = gpos * pow(theta, -((2 * pr) as f32) / rope as f32);
                            let c = cos(ang);
                            let sn = sin(ang);
                            grp[dst + (d - 1) as u64] = prev * c - val * sn;
                            grp[dst + d as u64] = val * c + prev * sn;
                        }
                    }
                }
                if !write {
                    inv = rsqrt(sq / dim as f32 + eps);
                }
            }
        }
    }
}

/// Scores complete groups and selects top candidate token indices.
#[kernel]
fn pick_rows<const RAGGED: bool>(
    q: Buf<F32>,
    hw: Buf<F32>,
    #[form(g_form)] grp: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut scores: BufMut<F32>,
    mut out: BufMut<U32>,
    total_rows: u32,
    ctx: u32,
    max_groups: u32,
    #[build] ratio: u32,
    #[build] heads: u32,
    #[build] dim: u32,
    #[build] group_topk: u32,
    #[build] cand_topk: u32,
    #[build] g_form: &'static dyn Stored,
) {
    let r = gid();
    if r >= total_rows {
        return;
    }
    let s = if RAGGED { slots[r as u64] } else { r / ctx };
    let p = positions[r as u64];
    let cur_g = p / ratio;
    let complete = if cur_g < max_groups {
        cur_g
    } else {
        max_groups
    };
    let obase = r as u64 * cand_topk as u64;
    for i in 0..cand_topk {
        out[obase + i as u64] = 0xFFFF_FFFFu32;
    }
    let mut w = 0u32;
    if complete < group_topk {
        for g in 0..complete {
            for sub in 0..ratio {
                if w < cand_topk {
                    out[obase + w as u64] = g * ratio + sub;
                    w += 1;
                }
            }
        }
        for sub in 0..ratio {
            if w < cand_topk {
                out[obase + w as u64] = cur_g * ratio + sub;
                w += 1;
            }
        }
        return;
    }
    let row_w = dim / ratio;
    let sc_base = r as u64 * max_groups as u64;
    let q_base = r as u64 * (heads * dim) as u64;
    let hw_base = r as u64 * heads as u64;
    for g in 0..complete {
        let g_off = if RAGGED {
            kept_row(s, g * ratio) as u64 * row_w as u64
        } else {
            (s * max_groups + g) as u64 * dim as u64
        };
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
    let take = if group_topk > 1 { group_topk - 1 } else { 0 };
    for t in 0..take {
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
        for sub in 0..ratio {
            if w < cand_topk {
                out[obase + w as u64] = best_g * ratio + sub;
                w += 1;
            }
        }
    }
    for sub in 0..ratio {
        if w < cand_topk {
            out[obase + w as u64] = cur_g * ratio + sub;
            w += 1;
        }
    }
}

/// Group-key pooling step for compressed group indexing.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.rows.most(), (self.context / self.ratio).max(1), self.dim],
    work = self.rows.most() * self.dim,
    runs_on = self.zone,
    accepts = pool_accepts,
    emits = pool_emits,
    source = pool_source(self),
    launches = pool_launches,
    commit = pool_commit,
    shape = Shape::Line(1),
    load = pool_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.context, self.ratio, self.dim, self.rope, self.keeping as u8), (self.kept.name(), self.g_form.name()))),
    unproven,
)]
struct PoolStep {
    zone: ZoneKind,
    ragged: bool,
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

impl PoolStep {
    fn name(&self) -> &'static str {
        match (self.zone, self.ragged) {
            (ZoneKind::Cpu, true) => "cpu_group_pool_rows",
            (ZoneKind::Cpu, false) => "cpu_group_pool",
            (_, true) => "group_pool_rows",
            (_, false) => "group_pool",
        }
    }
}

/// Byte width of one `form` element.
fn form_bytes(form: &dyn Stored) -> f64 {
    form.bytes(2) as f64 / 2.0
}

fn pool_emits(_: &PoolStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn pool_commit(k: &PoolStep) -> Option<KernelRef> {
    k.keeping.twin(|keeping| PoolStep { keeping, ..*k })
}

fn pool_accepts(k: &PoolStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        4 | 5 => form.name() == "u32",
        6 => form.name() == k.g_form.name(),
        _ => form.name() == "f32",
    }
}

fn pool_source(k: &PoolStep) -> Source {
    let [r, d, rp] = [k.ratio as u32, k.dim as u32, k.rope as u32];
    let body = if k.ragged {
        kept::attach(pool_groups_ir::<true>(r, d, rp, k.g_form), k.kept)
    } else {
        kept::attach(pool_groups_ir::<false>(r, d, rp, k.g_form), k.kept)
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!(
        "plan_group_pool_{mode}_{}_{}_{}_{}_{}",
        k.kept.name(),
        k.g_form.name(),
        r,
        d,
        rp
    );
    Source::named(body, entry)
}

fn pool_launches(k: &PoolStep, step: &Step) -> Vec<Launch> {
    let max_groups = k.context / k.ratio;
    let total = if k.ragged {
        k.seqs
    } else {
        k.seqs * max_groups
    };
    if total == 0 {
        return Vec::new();
    }
    let shape = match k.zone {
        ZoneKind::Cpu => small(total),
        _ => Shape::Line(total),
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        if k.ragged { step.read(7) } else { step.out() },
        if k.ragged {
            k.keeping.keep(step)
        } else {
            step.out()
        },
        if k.ragged { step.read(6) } else { step.out() },
    ];
    args.extend(step.kept_for(k.kept, true));
    args.extend([
        Arg::count(k.seqs),
        if k.ragged {
            Arg::size(k.keeping.rows(k.rows))
        } else {
            Arg::count(k.context)
        },
        Arg::count(max_groups),
        Arg::count(usize::from(k.ragged && k.keeping == Keeping::Peeks)),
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

/// Wide loads one pool thread moves each row.
const ROW_VECTORS: f64 = 4.0;
/// Exponentials each pool row owes across its group.
const ROW_EXPONENTS: f64 = 2.0;

/// Pool traffic for one launch: one thread per group.
fn pool_load(k: &PoolStep, _: usize) -> Option<Load> {
    let max_groups = (k.context / k.ratio).max(1);
    let threads = if k.ragged {
        k.seqs
    } else {
        k.seqs * max_groups
    };
    if threads == 0 {
        return None;
    }
    let trips = if k.ragged { k.rows.most() } else { 1 };
    let fires = if k.ragged { trips.div_ceil(k.ratio) } else { 1 };
    let raw = (threads * trips * k.ratio * 2 * k.dim * 4) as f64;
    let kv = if k.ragged {
        trips as f64 * k.dim as f64 * 8.0
    } else {
        k.seqs as f64 * k.rows.most() as f64 * k.dim as f64 * 8.0
    };
    Some(Load {
        threads,
        group: 256.min(threads),
        trips: trips as f64,
        trip: Ops {
            loads: ROW_VECTORS,
            stores: ROW_VECTORS,
            special: ROW_EXPONENTS,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![kv, kv, raw],
        written: 2.0 * raw + threads as f64 * (fires * k.dim) as f64 * form_bytes(k.g_form),
        flight: 16.0,
        ..Load::default()
    })
}

/// Scoring and top-k selection step for compressed group indexing.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.total_rows.most(), (self.context / self.ratio).max(1), self.heads, self.dim, self.cand_topk],
    work = self.total_rows.most() * self.heads * self.dim,
    runs_on = self.zone,
    accepts = pick_accepts,
    emits = pick_emits,
    source = pick_source(self),
    launches = pick_launches,
    shape = Shape::Line(1),
    load = pick_load,
    load_key = tessera_lower::load_key(((self.total_rows, self.context, self.ratio, self.heads, self.dim), (self.group_topk, self.cand_topk, self.kept.name(), self.g_form.name()))),
    unproven,
)]
struct PickStep {
    zone: ZoneKind,
    ragged: bool,
    seqs: usize,
    total_rows: Extent,
    context: usize,
    ratio: usize,
    heads: usize,
    dim: usize,
    group_topk: usize,
    cand_topk: usize,
    kept: &'static dyn Layout,
    g_form: &'static dyn Stored,
}

impl PickStep {
    fn name(&self) -> &'static str {
        match (self.zone, self.ragged) {
            (ZoneKind::Cpu, true) => "cpu_group_pick_rows",
            (ZoneKind::Cpu, false) => "cpu_group_pick",
            (_, true) => "group_pick_rows",
            (_, false) => "group_pick",
        }
    }
}

fn pick_emits(_: &PickStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn pick_accepts(k: &PickStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == k.g_form.name(),
        3 | 4 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

fn pick_source(k: &PickStep) -> Source {
    let [r, h, d, gt, ct] = [
        k.ratio as u32,
        k.heads as u32,
        k.dim as u32,
        k.group_topk as u32,
        k.cand_topk as u32,
    ];
    let raw = if k.ragged {
        pick_rows_ir::<true>(r, h, d, gt, ct, k.g_form)
    } else {
        pick_rows_ir::<false>(r, h, d, gt, ct, F32_FORM)
    };
    let body = if k.ragged {
        kept::attach(raw, k.kept)
    } else {
        raw
    };
    let entry = format!(
        "plan_group_pick_{}_{}_{}_{}_{}_{}_{}",
        if k.ragged { k.kept.name() } else { "seq" },
        k.g_form.name(),
        r,
        h,
        d,
        gt,
        ct,
    );
    Source::named(body, entry)
}

fn pick_launches(k: &PickStep, step: &Step) -> Vec<Launch> {
    let total = k.total_rows.most();
    let max_groups = k.context / k.ratio;
    let shape = match k.zone {
        ZoneKind::Cpu => small(total),
        _ => Shape::Line(total),
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.out(),
    ];
    if k.ragged {
        args.extend(step.kept_for(k.kept, true));
    }
    args.extend([
        Arg::size(k.total_rows),
        Arg::count(k.context),
        Arg::count(max_groups),
    ]);
    if k.ragged {
        args.extend(
            k.kept
                .values(k.seqs, k.context)
                .into_iter()
                .map(|v| Arg::count(v as usize)),
        );
    }
    vec![Launch { args, shape }]
}

/// Wide loads one pick thread moves per group.
const SCORE_VECTORS: f64 = 8.0;

/// Pick traffic for one launch: one thread per row.
fn pick_load(k: &PickStep, _: usize) -> Option<Load> {
    let rows = k.total_rows.most().max(1);
    let max_groups = (k.context / k.ratio).max(1);
    let r = rows as f64;
    let dim = k.dim as f64;
    let groups = max_groups as f64;
    let bytes = r * groups * dim * form_bytes(k.g_form);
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

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::GroupIndex = tree.site(at)?;
    if site.cfg.tree {
        return None;
    }
    let ratio = site.cfg.ratio as usize;
    let total_rows = match site.state {
        Some(_) => site.rows,
        None => Extent::Fixed(site.seqs * site.rows.most()),
    };
    let [q, hw, kv, kg, ape, kn] = site.reads;
    let (ragged, context, kept, g_form) = match site.state {
        Some(([_, gk], _)) => {
            let (_, kept, context) = tree.kept_layout(gk)?;
            (true, context, kept, tree.group_cache_form(q))
        }
        None => (false, site.context, kept::DENSE, F32_FORM),
    };
    let max_groups = (context / ratio).max(1);
    let scores_len = total_rows.most() * max_groups;
    let keeping = if ragged {
        tree.keeping()
    } else {
        Keeping::Stores
    };
    let pool = PoolStep {
        zone,
        ragged,
        keeping,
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
    let pick = PickStep {
        zone,
        ragged,
        seqs: site.seqs,
        total_rows,
        context,
        ratio,
        heads: site.heads,
        dim: site.dim,
        group_topk: site.cfg.group_topk as usize,
        cand_topk: site.cfg.candidate_topk as usize,
        kept,
        g_form,
    };
    let base_reads = [
        Read::Node(kv),
        Read::Node(kg),
        Read::Node(ape),
        Read::Node(kn),
    ];
    match site.state {
        Some(([rk, gk], slots)) => {
            let mut pool_reads = base_reads.to_vec();
            pool_reads.extend([
                Read::Node(slots),
                Read::Node(site.positions),
                Read::Kept(gk),
                Read::Kept(rk),
            ]);
            let d0 = Draft::new(pool, pool_reads, scores_len);
            let d1 = Draft::new(
                pick,
                vec![
                    Read::Node(q),
                    Read::Node(hw),
                    Read::Kept(gk),
                    Read::Node(slots),
                    Read::Node(site.positions),
                    Read::Draft(0),
                ],
                site.out(),
            );
            Some(vec![d0, d1])
        }
        None => {
            let grp_len = site.seqs * max_groups * site.dim;
            let mut whole_reads = base_reads.to_vec();
            whole_reads.extend([Read::Node(site.positions), Read::Node(site.positions)]);
            let d0 = Draft::new(pool, whole_reads.clone(), grp_len);
            let d1 = Draft::new(PoolStep { seqs: 0, ..pool }, whole_reads, scores_len);
            let d2 = Draft::new(
                pick,
                vec![
                    Read::Node(q),
                    Read::Node(hw),
                    Read::Draft(0),
                    Read::Node(site.positions),
                    Read::Node(site.positions),
                    Read::Draft(1),
                ],
                site.out(),
            );
            Some(vec![d0, d1, d2])
        }
    }
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, tree, at)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, tree, at)
}

tessera_lower::rule!("cpu_group_index", on_cpu);
tessera_lower::rule!("group_index", on_gpu);
