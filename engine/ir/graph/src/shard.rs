//! Tensor parallel splits matmuls. Expert parallel splits sets.

mod coalesce;
#[cfg(test)]
mod coalesce_test;
mod ragged;
mod summed_k;

use coalesce::{
    attend_args, canon_ids, coalesce_moe_sums as coalesce_pass, group_misfit, group_overlap_misfit,
    overlap_misfit, route_grid_overlap, scale_fits,
};
use ragged::{
    axis_misfit, claimed_weights, fits_ep_weight, meets_min, only_gathers, outer_misfit, route_ep,
    route_overlap, same_axis0, split_coupled_tx, split_ep_scales, sum_weight_tx, try_ragged,
};
pub use summed_k::DEFAULT_MIN_GATHER_ELEMS;
use summed_k::{
    Tx, adopt_tx, count_uses, feeders, is_typed, leave_region, merge, overlay_add, retype_tx,
    settle_tx, split_summed_k,
};

use crate::infer::{TypeError, infer, keeps_zero, poly};
use crate::node::{Graph, Node, NodeId, Op, Row, Select, View};
use crate::numerics::Numerics;
use crate::parts::Parts;
use crate::stages::Stage;
use crate::types::{EpPart, Outer, Placement};
use crate::verify::{VerifyError, verify};

/// A split graph, and the splits it left out.
#[derive(Clone, Debug)]
pub struct Sharded {
    pub graph: Graph,
    pub whole: Vec<Whole>,
}

/// A weight a split would claim, kept whole, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Whole {
    pub weight: u32,
    pub why: String,
}

/// Splits residual-bound matmuls and gathered sets that `parts` divides.
pub fn shard(g: &Graph, parts: &Parts) -> Result<Sharded, VerifyError> {
    shard_aligned(g, parts, &|_, _, _, _| true)
}

/// Whether weight `w` shares `(w, shape, axis, count)` as bytes.
pub type Shares<'a> = dyn Fn(u32, &[usize], usize, usize) -> bool + 'a;

/// As `shard`. A split weight's form `shares` each part.
pub fn shard_aligned(g: &Graph, parts: &Parts, shares: &Shares) -> Result<Sharded, VerifyError> {
    shard_mode(g, parts, shares, false)
}

/// How routed experts split across ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeShard {
    /// Split experts across all ranks.
    #[default]
    Ep,
    /// Overlapping expert windows with `extra` shared experts per rank.
    EpBal(u32),
    /// Split inner width across all ranks.
    Tp,
    /// Split inner width by `tp`, experts by `ranks / tp`.
    Grid(u32),
    /// Split inner width by `tp`, overlapping experts with `extra` shared.
    GridBal(u32, u32),
}

impl From<bool> for MoeShard {
    fn from(moe_tp: bool) -> Self {
        if moe_tp { Self::Tp } else { Self::Ep }
    }
}

/// As `shard_aligned`, choosing how routed experts split.
pub fn shard_mode(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    shard_with(g, parts, shares, moe, DEFAULT_MIN_GATHER_ELEMS)
}

/// As `shard_mode`, with a custom `AllGather` element threshold.
pub fn shard_with(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
    min_gather: usize,
) -> Result<Sharded, VerifyError> {
    let moe = moe.into();
    let fit = &Fit {
        parts,
        shares,
        min_gather,
    };
    let mut out = g.clone();
    let mut fast = is_typed(&out);
    let mut base_clean =
        fast && crate::verify::check_routes(&out).is_ok() && misfit(&out, fit).is_none();
    let mut whole = Vec::new();
    let has_overlay = out.weights.iter().any(|w| {
        w.path
            .iter()
            .any(|seg| matches!(seg, crate::node::PathSeg::Field(s) if s == "overlay"))
    });
    let mut uses = count_uses(&out);
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        if !returns(&out, &uses, id) {
            continue;
        }
        let head_in = out.node(id).args[0];
        let Some((mut tx, split_res)) = split_tx(&mut out, &mut uses, id, has_overlay, fast) else {
            continue;
        };
        let moved = |n: NodeId| tx.moved(n);
        let (head_in, id) = (moved(head_in), moved(id));
        let res = settle_tx(&mut out, &mut tx, split_res, Some(head_in), fast);
        let w = Some(&mut whole);
        if adopt_tx(&mut out, &mut uses, tx, res, fit, 0, w, fast, base_clean) {
            fast = true;
            base_clean = true;
            at = id.0 as usize + 2;
        }
    }
    let moe_grid = match moe {
        MoeShard::Ep | MoeShard::EpBal(_) => None,
        MoeShard::Tp => Some(None),
        MoeShard::Grid(tp) if tp <= 1 => None,
        MoeShard::Grid(tp) if tp as usize == parts.ranks() => Some(None),
        MoeShard::Grid(tp) => Some(Some(tp)),
        MoeShard::GridBal(tp, _) if tp <= 1 => None,
        MoeShard::GridBal(tp, _) if tp as usize == parts.ranks() => Some(None),
        MoeShard::GridBal(tp, 0) => Some(Some(tp)),
        MoeShard::GridBal(_, _) => None,
    };
    if let Some(grid) = moe_grid {
        let mut at = 0;
        while at < out.nodes.len() {
            let id = NodeId(at as u32);
            at += 1;
            let try_one = |out: &mut Graph, uses: &mut Vec<u32>, eps: bool| {
                split_moe_tx(out, uses, id, fit, grid, eps, fast).is_some_and(|(mut tx, init)| {
                    let res = settle_tx(out, &mut tx, init, None, fast);
                    adopt_tx(out, uses, tx, res, fit, 256, None, fast, base_clean)
                })
            };
            if try_one(&mut out, &mut uses, true)
                || (grid.is_some() && try_one(&mut out, &mut uses, false))
            {
                fast = true;
                base_clean = true;
                at += 1;
            }
        }
    }
    if let MoeShard::GridBal(tp, extra) = moe
        && tp > 1
        && (tp as usize) < parts.ranks()
        && extra > 0
    {
        let bal = route_grid_overlap(&out, tp, extra, fit);
        if adopt(&mut out, bal, fit, 256, None) {
            (fast, base_clean) = (true, true);
        }
    }
    if let MoeShard::EpBal(extra) | MoeShard::GridBal(0 | 1, extra) = moe
        && extra > 0
    {
        let bal = route_overlap(&out, extra, fit);
        if adopt(&mut out, bal, fit, 0, None) {
            (fast, base_clean) = (true, true);
        }
    }
    let routed = settle(route_ep(&out, fit), &out, None);
    if adopt(&mut out, routed, fit, 0, Some(&mut whole)) {
        (fast, base_clean) = (true, true);
    }
    split_summed_k(&mut out, fit, fast, base_clean);
    gather(&mut out, fit, &mut whole);
    if let Ok(merged) = retype(&merge(&out))
        && crate::verify::check_routes(&merged).is_ok()
    {
        out = merged;
    }
    summed_k::gather_heavy(&mut out, fit, &mut whole);
    verify(&out)?;
    Ok(Sharded { graph: out, whole })
}

/// Coalesces paired MoE `AllReduce` sums on two ranks.
pub fn coalesce_moe_sums(g: &Graph, ranks: usize) -> Graph {
    retype(&coalesce_pass(g, ranks))
        .ok()
        .filter(|m| crate::verify::check_routes(m).is_ok())
        .unwrap_or_else(|| g.clone())
}

/// First entry output that lost replicated placement.
fn lost_rep_out(g: &Graph, was: &Graph) -> Option<usize> {
    (g.entries.iter().flat_map(|e| &e.outputs))
        .zip(was.entries.iter().flat_map(|e| &e.outputs))
        .find(|(now, prev)| {
            was.node(prev.node).ty.placement == Placement::Replicated
                && g.node(now.node).ty.placement != Placement::Replicated
        })
        .map(|(now, _)| now.node.0 as usize)
}

/// Drops splits causing type errors or non-replicated outputs.
fn settle(tried: Graph, was: &Graph, need_split: Option<NodeId>) -> Graph {
    let (first, mut tried) = (tried.clone(), tried);
    loop {
        let Some(at) = (match typed(&tried) {
            Ok(ref g) => {
                if let Some(head_in) = need_split
                    && g.node(head_in).ty.placement == Placement::Replicated
                {
                    return first;
                }
                lost_rep_out(g, was)
            }
            Err((at, _)) => Some(at),
        }) else {
            return tried;
        };
        let mut reverted = false;
        for w in feeders(&tried, at) {
            let whole = was.weights[w as usize].ty.placement;
            reverted |=
                std::mem::replace(&mut tried.weights[w as usize].ty.placement, whole) != whole;
        }
        if !reverted {
            return first;
        }
    }
}

/// Adopts `tried` into `out` when it types, with ragged fallback.
pub fn adopt_split(out: &mut Graph, tried: Graph, parts: &Parts, shares: &Shares) -> bool {
    let min_gather = DEFAULT_MIN_GATHER_ELEMS;
    let fit = Fit {
        parts,
        shares,
        min_gather,
    };
    adopt(out, tried, &fit, 0, None)
}

/// Takes `tried` if it types and fits `fit`.
fn adopt(
    out: &mut Graph,
    tried: Graph,
    fit: &Fit,
    min_part: usize,
    whole: Option<&mut Vec<Whole>>,
) -> bool {
    let claimed = claimed_weights(out, &tried);
    let why = match retype(&tried) {
        Ok(typed) if lost_rep_out(&typed, out).is_some() => {
            "split leaves non-replicated output".into()
        }
        Ok(typed) => match crate::verify::check_routes(&typed) {
            Err(e) => e.to_string(),
            Ok(()) => match misfit(&typed, fit) {
                None if meets_min(&typed, &claimed, fit.parts, min_part) => {
                    *out = typed;
                    return true;
                }
                err => {
                    if let Some(ragged) = try_ragged(&typed, &tried, &claimed, fit, min_part) {
                        *out = ragged;
                        return true;
                    }
                    err.unwrap_or_else(|| format!("split below minimum width {min_part}"))
                }
            },
        },
        Err(e) => e.to_string(),
    };
    let Some(whole) = whole else {
        return false;
    };
    for w in claimed {
        whole.push(Whole {
            weight: w as u32,
            why: why.clone(),
        });
    }
    false
}

/// The ranks' parts, form share check, and gather cutoff.
pub(crate) struct Fit<'a> {
    /// Per-rank partition weights.
    pub(crate) parts: &'a Parts,
    /// Checks whether a weight's byte layout splits cleanly.
    pub(crate) shares: &'a Shares<'a>,
    /// Minimum weight elements (`N * K`) to amortize `AllGather`.
    pub(crate) min_gather: usize,
}

/// Whether `id` is an overlay weight node.
pub(super) fn overlay_weight(g: &Graph, id: NodeId) -> bool {
    let Op::Weight(w) = g.node(id).op else {
        return false;
    };
    g.weights[w as usize]
        .path
        .iter()
        .any(|seg| matches!(seg, crate::node::PathSeg::Field(s) if s == "overlay"))
}

/// A matmul of a whole weight, read by an add.
pub(super) fn returns(g: &Graph, uses: &[u32], id: NodeId) -> bool {
    let node = g.node(id);
    node.op == Op::Matmul
        && whole_weight(g, node.args[1], 2)
        && !overlay_weight(g, node.args[1])
        && summed(g, uses, id)
}

/// Whether `id` is an RMS-normalized activation (optionally reshaped).
fn is_rms(g: &Graph, mut id: NodeId) -> bool {
    if let Op::View(View::Reshape(_)) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    matches!(
        &g.node(id).op,
        Op::Row(r) if r.0.last().is_some_and(|s| matches!(s, Stage::Rms { .. }))
    )
}

/// Whether `args` form `r + r * weight` for an RMS-normalized `r`.
fn gain_add(g: &Graph, args: &[NodeId]) -> bool {
    let [a, b] = args else {
        return false;
    };
    let scales = |base: NodeId, prod: NodeId| {
        let p = g.node(prod);
        is_rms(g, base)
            && matches!(&p.op, Op::Row(r) if r.0 == [Stage::Mul])
            && matches!(
                p.args.as_slice(),
                [x, w] if (*x == base && matches!(g.node(*w).op, Op::Weight(_)))
                    || (*w == base && matches!(g.node(*x).op, Op::Weight(_)))
            )
    };
    scales(*a, *b) || scales(*b, *a)
}

/// Whether a non-bias add reads `id` through post-ops.
fn summed(g: &Graph, uses: &[u32], id: NodeId) -> bool {
    let mut seen = Vec::new();
    summed_walk(g, uses, id, &mut seen)
}

fn summed_walk(g: &Graph, uses: &[u32], id: NodeId, seen: &mut Vec<NodeId>) -> bool {
    if seen.contains(&id) {
        return false;
    }
    seen.push(id);
    let mut rem = uses[id.0 as usize];
    for j in id.0 as usize + 1..g.nodes.len() {
        if rem == 0 {
            break;
        }
        let node = &g.nodes[j];
        let hits = node.args.iter().filter(|&&a| a == id).count() as u32;
        if hits == 0 {
            continue;
        }
        rem = rem.saturating_sub(hits);
        let reader = NodeId(j as u32);
        match &node.op {
            Op::Select(Select::Gather)
                if node.args[0] == id && summed_walk(g, uses, reader, seen) =>
            {
                return true;
            }
            Op::View(View::Reshape(_) | View::Expand { .. })
                if summed_walk(g, uses, reader, seen) =>
            {
                return true;
            }
            Op::Row(r) if r.0.contains(&Stage::Add) => {
                let non_res = gain_add(g, &node.args)
                    || overlay_add(g, &node.args)
                    || node
                        .args
                        .iter()
                        .any(|&a| matches!(g.node(a).op, Op::Weight(_)));
                if !non_res || summed_walk(g, uses, reader, seen) {
                    return true;
                }
            }
            Op::Row(r)
                if r.0.iter().all(|s| {
                    matches!(
                        s,
                        Stage::Scale(_)
                            | Stage::Mul
                            | Stage::Hadamard { .. }
                            | Stage::Rms { .. }
                            | Stage::RmsNorm { .. }
                            | Stage::L2Clip { .. }
                    )
                }) && summed_walk(g, uses, reader, seen) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Replicated weight of rank `rank` gathered by `id`.
fn gathered(g: &Graph, id: NodeId, rank: usize) -> Option<u32> {
    if g.node(id).op != Op::Select(Select::Gather) {
        return None;
    }
    let Op::Weight(w) = g.node(set_of(g, g.node(id).args[0])).op else {
        return None;
    };
    let ty = &g.weights[w as usize].ty;
    (ty.rank() == rank && ty.placement == Placement::Replicated).then_some(w)
}

/// The routed down matmul and node before any post-down norm.
fn down_matmul(g: &Graph, mut id: NodeId) -> Option<(NodeId, u32, Option<NodeId>)> {
    let mut sum_at = None;
    loop {
        let node = g.node(id);
        match &node.op {
            Op::Matmul => return gathered(g, node.args[1], 3).map(|w| (id, w, sum_at)),
            Op::Row(r)
                if r.0.iter().all(|s| {
                    matches!(s, Stage::Hadamard { .. } | Stage::Mul | Stage::Scale(_))
                        || keeps_zero(s)
                }) =>
            {
                if r.0
                    .iter()
                    .any(|s| !matches!(s, Stage::Hadamard { .. } | Stage::Mul | Stage::Scale(_)))
                {
                    sum_at = Some(node.args[0]);
                }
                id = node.args[0];
            }
            _ => return None,
        }
    }
}

/// Computes weight placements and sum target for `split_moe`.
fn collect_split_moe(
    g: &Graph,
    id: NodeId,
    fit: &Fit,
    grid: Option<u32>,
    ep: bool,
) -> Option<(Vec<(usize, Placement)>, NodeId)> {
    let parts = fit.parts;
    if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement != Placement::Replicated {
        return None;
    }
    let (down, down_w, sum_at) = down_matmul(g, g.node(id).args[0])?;
    let whole = poly(&g.dims, &g.weights[down_w as usize].ty.shape.0[2])
        .ok()?
        .as_const()? as usize;
    let split_ranks = match grid {
        Some(tp) => {
            let (ep, _, _) = parts.group(tp, 0)?;
            if ep <= 1 {
                return None;
            }
            tp as usize
        }
        None => parts.ranks(),
    };
    if split_ranks == 0 || whole / split_ranks < 256 {
        return None;
    }
    let place_moe = |axis: u32, outer: Outer| match grid {
        Some(tp) => Placement::Group {
            axis,
            tp,
            outer,
            groups: 0,
        },
        None => Placement::split(axis),
    };
    let down_ids = g.node(g.node(down).args[1]).args[1];
    let mut updates = Vec::new();
    let mut pending = vec![g.node(down).args[0]];
    let mut seen = vec![false; g.nodes.len()];
    let mut ep_roots = Vec::new();
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Matmul
            && let Some(w) = gathered(g, node.args[1], 3)
        {
            updates.push((w as usize, place_moe(1, Outer::Split)));
            ep_roots.push(node.args[0]);
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            let ok = same_axis0(g, w, down_w)
                && only_gathers(g, w, |id| g.node(id).args[1] == down_ids)
                && grid.is_none_or(|tp| fits_ep_weight(g, w, tp, fit));
            let outer = if ok { Outer::Split } else { Outer::Replicated };
            updates.push((w as usize, place_moe(1, outer)));
            continue;
        }
        pending.extend(node.args.iter().copied());
    }
    if ep && let Some(tp) = grid {
        let mut cur = sum_at.unwrap_or_else(|| g.node(id).args[0]);
        while cur != down {
            let node = g.node(cur);
            ep_roots.extend(node.args.iter().skip(1).copied());
            cur = node.args[0];
        }
        split_ep_scales(g, &mut updates, ep_roots, down_ids, down_w, tp, fit);
    }
    updates.push((down_w as usize, place_moe(2, Outer::Split)));
    Some((updates, sum_at.unwrap_or(id)))
}

type RetypeRes = Result<(), (usize, TypeError)>;

/// Splits wide routed experts along width in-place inside `tx`.
fn split_moe_tx(
    g: &mut Graph,
    uses: &mut Vec<u32>,
    id: NodeId,
    fit: &Fit,
    grid: Option<u32>,
    ep: bool,
    fast: bool,
) -> Option<(Tx, RetypeRes)> {
    let (updates, target) = collect_split_moe(g, id, fit, grid, ep)?;
    let mut tx = Tx::begin(g);
    for (w, p) in updates {
        tx.set_weight(g, w, p);
    }
    let sum = Node {
        op: Op::Row(Row(vec![Stage::AllReduce])),
        args: vec![target],
        ty: g.node(target).ty.clone(),
        numerics: Some(Numerics::default()),
    };
    tx.insert_after(g, uses, target, sum);
    let claimed = tx.claimed(g);
    let res = retype_tx(g, &claimed, &tx.inserted_pos, &mut tx.retype, fast);
    Some((tx, res))
}

/// Places rank-2 per-expert scale tables matched under `mixes`.
pub(super) fn shard_gathered_scales(
    g: &Graph,
    out: &mut Graph,
    mixes: &[(NodeId, NodeId, u32)],
    place: Placement,
    fit: &Fit,
) {
    // Bit 0: matched mix ids and dim. Bit 1: mismatched.
    let mut tag = vec![0u8; g.nodes.len()];
    for &(id, down, down_w) in mixes {
        let down_ids = g.node(g.node(down).args[1]).args[1];
        let (ids_rank, init_bad) = ragged::lead_match(g, g.node(id).args[0], down_ids);
        let (mut pending, mut seen) = (
            vec![(g.node(id).args[0], init_bad)],
            vec![0u8; g.nodes.len()],
        );
        while let Some((n, bad)) = pending.pop() {
            let bit = 1u8 << u8::from(bad);
            if seen[n.0 as usize] & bit != 0 {
                continue;
            }
            seen[n.0 as usize] |= bit;
            let node = g.node(n);
            if let Some(w) = gathered(g, n, 2) {
                let ok = !bad
                    && canon_ids(g, node.args[1]) == canon_ids(g, down_ids)
                    && same_axis0(g, w, down_w);
                tag[n.0 as usize] |= if ok { 1 } else { 2 };
            } else if !matches!(node.op, Op::Mix(_) | Op::Select(Select::Gather)) {
                for (pos, &arg) in node.args.iter().enumerate() {
                    pending.push((
                        arg,
                        bad || !ragged::preserves_lead(g, node, pos, arg, ids_rank),
                    ));
                }
            }
        }
    }
    let (users, is_out) = (ragged::node_users(g), ragged::entry_out_mask(g));
    let mut is_mix = vec![false; g.nodes.len()];
    for &(id, _, _) in mixes {
        is_mix[id.0 as usize] = true;
    }
    let in_cone = ragged::mix_cone(g, mixes.iter().map(|&(id, _, _)| g.node(id).args[0]));
    for (i, t) in tag.iter_mut().enumerate() {
        if *t == 1 {
            let gid = NodeId(i as u32);
            let r = g.node(g.node(gid).args[1]).ty.shape.0.len();
            if ragged::escapes_cone(g, &users, gid, r, &in_cone, &is_mix, &is_out) {
                *t = 2;
            }
        }
    }
    for (i, &t) in tag.iter().enumerate() {
        if t == 1
            && let Some(w) = gathered(g, NodeId(i as u32), 2)
            && only_gathers(g, w, |id| tag[id.0 as usize] == 1)
            && scale_fits(g, w, place, fit)
        {
            out.weights[w as usize].ty.placement = place;
        }
    }
}

/// Returned matmuls of shared or lone weights split, then gather.
fn gather(out: &mut Graph, fit: &Fit, whole: &mut Vec<Whole>) {
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = out.node(id);
        let returned = (out.entries.iter().flat_map(|e| &e.outputs)).any(|o| o.node == id);
        let weight = node.args.get(1).copied();
        let Some(weight) = weight.filter(|_| returned && node.op == Op::Matmul) else {
            continue;
        };
        if !whole_weight(out, weight, 2) {
            continue;
        }
        let Some(readers) = gather_readers(out, weight) else {
            continue;
        };
        let mut tried = out.clone();
        summed_k::place_gather(&mut tried, weight, fit);
        for &reader in readers.iter().rev() {
            let joined = Node {
                op: Op::Row(Row(vec![Stage::AllGather])),
                args: vec![reader],
                ty: tried.node(reader).ty.clone(),
                numerics: Some(Numerics::default()),
            };
            insert(&mut tried, reader, joined);
            leave_region(&mut tried, reader);
        }
        if adopt(out, tried, fit, 0, Some(whole)) {
            at += 1;
        }
    }
}

/// Returned matmul readers if every reader of `weight` matches.
fn gather_readers(g: &Graph, weight: NodeId) -> Option<Vec<NodeId>> {
    let w = &g.node(weight).op;
    let mut readers = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if !n.args.iter().any(|a| g.node(*a).op == *w) {
            continue;
        }
        let id = NodeId(i as u32);
        let returned = (g.entries.iter().flat_map(|e| &e.outputs)).any(|o| o.node == id);
        let ok = returned
            && n.op == Op::Matmul
            && n.args.len() >= 2
            && g.node(n.args[0]).op != *w
            && g.node(n.args[1]).op == *w;
        if !ok {
            return None;
        }
        readers.push(id);
    }
    (!readers.is_empty()).then_some(readers)
}

/// The node under any slices of `id`.
fn set_of(g: &Graph, mut id: NodeId) -> NodeId {
    while let Op::View(crate::node::View::Slice { .. }) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    id
}

/// A weight of `rank` that earlier splits left unclaimed.
fn whole_weight(g: &Graph, id: NodeId, rank: usize) -> bool {
    let Op::Weight(w) = g.node(id).op else {
        return false;
    };
    let ty = &g.weights[w as usize].ty;
    ty.rank() == rank && ty.placement == Placement::Replicated
}

/// Whether `id` sits on row ops directly above a matmul.
fn matmul_tail(g: &Graph, mut id: NodeId) -> bool {
    while let Op::Row(_) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    g.node(id).op == Op::Matmul
}

/// Whether `target` sits on row ops directly feeding `from`.
fn row_chain(g: &Graph, mut from: NodeId, target: NodeId) -> bool {
    loop {
        if from == target {
            return true;
        }
        let node = g.node(from);
        let Op::Row(_) = &node.op else {
            return false;
        };
        let Some(&prev) = node.args.first() else {
            return false;
        };
        from = prev;
    }
}

/// Collects column-split weights and row-summed weights for `split`.
fn collect_split(g: &Graph, id: NodeId, has_overlay: bool) -> Option<(Vec<usize>, Vec<u32>)> {
    let head_in = g.node(id).args[0];
    let mut pending = vec![head_in];
    let mut seen = vec![false; g.nodes.len()];
    let mut col_weights = Vec::new();
    let mut head_scales = Vec::new();
    let weight_idx = |nid: NodeId| match g.node(nid).op {
        Op::Weight(w) => w as usize,
        _ => unreachable!("checked by whole_weight"),
    };
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Matmul && whole_weight(g, node.args[1], 2) {
            col_weights.push(weight_idx(node.args[1]));
            continue;
        }
        // Weights read through views or vectors split with readers.
        if whole_weight(g, n, 2) || whole_weight(g, n, 1) {
            col_weights.push(weight_idx(n));
            continue;
        }
        if matches!(node.op, Op::Mix(_)) {
            continue;
        }
        if let Op::Hca(_) = node.op {
            // HCA splits q and sinks by heads, keys stay whole.
            pending.push(node.args[0]);
            col_weights.extend(whole_weight(g, node.args[8], 1).then(|| weight_idx(node.args[8])));
            continue;
        }
        // Keep shared relative bias projection whole while splitting heads.
        if attend_args(g, node, &mut pending) {
            continue;
        }
        if node.op == Op::Select(Select::Gather) {
            // 2D gather splits axis 0 to Routed, incompatible with matmul.
            if !whole_weight(g, node.args[0], 2) {
                pending.push(node.args[0]);
            }
            continue;
        }
        // Keep per-head norm weights replicated.
        if let Op::Row(r) = &node.op {
            pending.push(node.args[0]);
            let mut arg_at = 1usize;
            for s in &r.0 {
                let operand = s.facts().operand;
                if operand != crate::stages::Takes::Nothing {
                    if operand != crate::stages::Takes::RowWeight
                        && let Some(&arg) = node.args.get(arg_at)
                    {
                        if g.node(arg).ty.rank() != 1 || matmul_tail(g, node.args[0]) {
                            pending.push(arg);
                        } else if whole_weight(g, arg, 1) && row_chain(g, head_in, n) {
                            head_scales.push(weight_idx(arg));
                        }
                    }
                    arg_at += 1;
                }
            }
            continue;
        }
        pending.extend(node.args.iter().copied());
    }
    if col_weights.is_empty() {
        return None;
    }
    col_weights.extend(head_scales);
    let mut row_readers = vec![id];
    if has_overlay {
        for (i, node) in g.nodes.iter().enumerate() {
            let nid = NodeId(i as u32);
            if nid != id
                && node.op == Op::Matmul
                && seen[node.args[0].0 as usize]
                && whole_weight(g, node.args[1], 2)
                && !col_weights.contains(&weight_idx(node.args[1]))
                && overlay_weight(g, node.args[1])
            {
                row_readers.push(nid);
            }
        }
    }
    let mut weights: Vec<u32> = row_readers
        .into_iter()
        .filter_map(|t| match g.node(g.node(t).args[1]).op {
            Op::Weight(w) => Some(w),
            _ => None,
        })
        .collect();
    weights.sort_unstable();
    weights.dedup();
    Some((col_weights, weights))
}

/// Splits `id` over rows and feeders over columns in-place.
fn split_tx(
    g: &mut Graph,
    uses: &mut Vec<u32>,
    id: NodeId,
    has_overlay: bool,
    fast: bool,
) -> Option<(Tx, RetypeRes)> {
    let (col_weights, weights) = collect_split(g, id, has_overlay)?;
    let mut tx = Tx::begin(g);
    for w in col_weights {
        tx.set_weight(g, w, Placement::split(0));
    }
    for w in weights {
        sum_weight_tx(g, uses, &mut tx, w);
    }
    let res = split_coupled_tx(g, uses, &mut tx, fast);
    Some((tx, res))
}

/// Inserts an `AllReduce` directly after `at`.
pub(super) fn insert_sum(g: &mut Graph, at: NodeId, numerics: Option<Numerics>) {
    let sum = Node {
        op: Op::Row(Row(vec![Stage::AllReduce])),
        args: vec![at],
        ty: g.node(at).ty.clone(),
        numerics,
    };
    insert(g, at, sum);
}

/// Puts `node` at `new`. Later nodes move up by one.
pub(crate) fn open(g: &mut Graph, new: NodeId, node: Node) {
    let shift = |n: &mut NodeId| {
        if *n >= new {
            n.0 += 1;
        }
    };
    for n in &mut g.nodes[new.0 as usize..] {
        n.args.iter_mut().for_each(shift);
    }
    g.nodes.insert(new.0 as usize, node);
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| shift(&mut o.node));
    }
    for r in &mut g.regions {
        shift(&mut r.start);
        // The end is past the last, so it moves.
        shift(&mut r.end);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

/// Puts `node` after `at`. Reads of `at` move to it.
fn insert(g: &mut Graph, at: NodeId, node: Node) {
    let new = NodeId(at.0 + 1);
    open(g, new, node);
    let redirect = |n: &mut NodeId| {
        if *n == at {
            *n = new;
        }
    };
    for n in &mut g.nodes[new.0 as usize + 1..] {
        n.args.iter_mut().for_each(redirect);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| redirect(&mut o.node));
    }
    for r in &mut g.regions {
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(redirect);
    }
}

/// Retypes every op in order. Kept rows follow their appends.
pub(crate) fn retype(g: &Graph) -> Result<Graph, crate::infer::TypeError> {
    typed(g).map_err(|(_, e)| e)
}

/// `retype`, with the index of the op that failed.
fn typed(g: &Graph) -> Result<Graph, (usize, crate::infer::TypeError)> {
    let mut out = g.clone();
    for i in 0..out.nodes.len() {
        retype_node(&mut out, i).map_err(|e| (i, e))?;
    }
    Ok(out)
}

/// Retypes op `i` from its arguments' types.
pub(crate) fn retype_node(out: &mut Graph, i: usize) -> Result<(), crate::infer::TypeError> {
    if let Op::Append(k) = out.nodes[i].op {
        let rows = out.node(out.nodes[i].args[0]).ty.placement;
        out.kept[k as usize].placement = match rows {
            Placement::Split { axis, groups } => Placement::Split {
                axis: axis + 1,
                groups,
            },
            // Kept rows never follow a share of the rows.
            Placement::Owned { .. } => out.kept[k as usize].placement,
            p => p,
        };
    } else if let Op::Conv(c) = out.nodes[i].op
        && let Some(k) = c.state
    {
        out.kept[k as usize].placement = match out.node(out.nodes[i].args[0]).ty.placement {
            Placement::Split { axis: 1, groups } => Placement::Split { axis: 2, groups },
            Placement::Owned { .. } => out.kept[k as usize].placement,
            other => other,
        };
    } else if let Op::Delta(d) = out.nodes[i].op
        && let Some(k) = d.state
    {
        out.kept[k as usize].placement = out.node(out.nodes[i].args[2]).ty.placement;
    } else if let Op::Ssm(s) = out.nodes[i].op
        && let Some(k) = s.state
    {
        out.kept[k as usize].placement = out.node(out.nodes[i].args[0]).ty.placement;
    } else if let Op::GroupIndex(gi) = out.nodes[i].op
        && let (Some(rk), Some(gk)) = (gi.raw_state, gi.group_cache)
    {
        out.kept[rk as usize].placement = Placement::Replicated;
        out.kept[gk as usize].placement = Placement::Replicated;
    } else if let Op::Qsa(qsa) = out.nodes[i].op
        && let Some(bk) = qsa.block_cache
    {
        out.kept[bk as usize].placement = Placement::Replicated;
    } else if let Op::Hca(h) = out.nodes[i].op
        && let Some(k) = h.state
    {
        out.kept[k as usize].placement = Placement::Replicated;
    }
    let args: Vec<_> = out.nodes[i]
        .args
        .iter()
        .map(|a| &out.nodes[a.0 as usize].ty)
        .collect();
    out.nodes[i].ty = infer(out, &out.nodes[i].op, &args)?;
    Ok(())
}

/// Checks one node's placement against `fit`.
pub(crate) fn misfit_node(g: &Graph, n: &Node, fit: &Fit) -> Option<String> {
    match n.ty.placement {
        Placement::Split { axis, groups } => axis_misfit(g, n, axis, groups, fit.parts, fit.shares),
        Placement::Group {
            axis,
            tp,
            outer,
            groups,
        } => group_misfit(g, n, axis, tp, outer, groups, fit),
        Placement::GroupEp { tp, kind } => match kind {
            EpPart::Split => outer_misfit(g, n, tp, fit),
            EpPart::Overlap { extra } => group_overlap_misfit(g, n, tp, extra, fit),
            _ => None,
        },
        Placement::Overlap { extra } => overlap_misfit(g, n, extra, fit),
        _ => None,
    }
}

/// The first split `fit` cannot divide or share.
pub(crate) fn misfit(g: &Graph, fit: &Fit) -> Option<String> {
    g.nodes.iter().find_map(|n| misfit_node(g, n, fit))
}
