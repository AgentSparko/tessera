//! Balanced 2D GridBal MoE sharding helpers.

use super::coalesce::{canon_ids, checked_max_dim};
use super::ragged::{axis_misfit, insert_ep_reduces, only_gathers, outer_misfit, same_axis0};
use super::{Fit, down_matmul, gathered, open};
use tessera_graph::{
    DType, EpPart, Graph, Node, NodeId, Op, Outer, Parts, Placement, Select, TensorType, poly,
};

/// Validates a 2D group placement against `fit`.
pub(super) fn group_misfit(
    g: &Graph,
    n: &Node,
    axis: u32,
    tp: u32,
    outer: Outer,
    groups: u32,
    fit: &Fit,
) -> Option<String> {
    if fit.parts.group(tp, 0).is_none() {
        return Some(format!("group tp {tp} does not fit {:?}", fit.parts.0));
    }
    let tp_parts = Parts::even(tp as usize);
    if let Some(why) = axis_misfit(g, n, axis, groups, &tp_parts, fit.shares) {
        return Some(why);
    }
    match outer {
        Outer::Split => outer_misfit(g, n, tp, fit),
        Outer::Overlap { extra } => group_overlap_misfit(g, n, tp, extra, fit),
        _ => None,
    }
}

/// Validates an outer-EP overlap placement against `fit`.
pub(super) fn group_overlap_misfit(
    g: &Graph,
    n: &Node,
    tp: u32,
    extra: u32,
    fit: &Fit,
) -> Option<String> {
    let (ep, _, _) = fit.parts.group(tp, 0)?;
    let ep_parts = Parts::even(ep);
    let ep_fit = Fit {
        parts: &ep_parts,
        shares: fit.shares,
        min_gather: fit.min_gather,
    };
    super::coalesce::overlap_misfit(g, n, extra, &ep_fit)
}

/// Whether `w` fits outer-EP overlap for `(tp, extra)`.
fn fits_group_overlap(g: &Graph, w: u32, tp: u32, extra: u32, fit: &Fit) -> bool {
    let Some((ep, _, _)) = fit.parts.group(tp, 0) else {
        return false;
    };
    if ep < 2 {
        return false;
    }
    let shape = &g.weights[w as usize].ty.shape;
    let size = |d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize);
    let Some(sizes) = shape.0.iter().map(size).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let ep_parts = Parts::even(ep);
    (0..ep).all(|r| {
        ep_parts
            .overlap_part(sizes[0], extra, r)
            .is_some_and(|(f, c)| {
                (f == 0 || (fit.shares)(w, &sizes, 0, f)) && (fit.shares)(w, &sizes, 0, c)
            })
    })
}

struct GridCand {
    target: NodeId,
    ids: NodeId,
    experts: u32,
    updates: Vec<(usize, Placement)>,
    gathers: Vec<NodeId>,
}

/// Collects one eligible 2D TP x overlapping-EP MoE block.
fn collect_grid_cand(
    g: &Graph,
    id: NodeId,
    tp: u32,
    extra: u32,
    ep: usize,
    fit: &Fit,
) -> Option<GridCand> {
    if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement != Placement::Replicated {
        return None;
    }
    let (down, down_w, sum_at) = down_matmul(g, g.node(id).args[0])?;
    let whole_ffn = poly(&g.dims, &g.weights[down_w as usize].ty.shape.0[2])
        .ok()?
        .as_const()? as usize;
    if whole_ffn / (tp as usize) < 256 {
        return None;
    }
    let down_g = g.node(down).args[1];
    let down_ids = canon_ids(g, g.node(down_g).args[1]);
    let experts = poly(&g.dims, &g.weights[down_w as usize].ty.shape.0[0])
        .ok()?
        .as_const()
        .and_then(|v| usize::try_from(v).ok())
        .and_then(|e| {
            let (e32, r, e64) = (u32::try_from(e).ok()?, ep as u64, e as u64);
            let fits = e64.checked_mul(r).is_some_and(|v| v <= u32::MAX as u64)
                && e64
                    .checked_add(r.saturating_mul(3))
                    .is_some_and(|v| v <= u32::MAX as u64);
            fits.then(|| fit.parts.group_overlap(e, tp, extra, 0).map(|_| e32))
                .flatten()
        })?;
    let ids_ty = &g.node(down_ids).ty;
    let max_ids = ids_ty
        .shape
        .0
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(checked_max_dim(&g.dims, d)?))?;
    if ids_ty.placement != Placement::Replicated
        || ids_ty.dtype != DType::U32
        || max_ids > (u32::MAX - 256) as u64
    {
        return None;
    }
    let same_ids = |gid: NodeId| canon_ids(g, g.node(gid).args[1]) == down_ids;
    if !only_gathers(g, down_w, same_ids) {
        return None;
    }
    let place = |axis: u32, outer: Outer| Placement::Group {
        axis,
        tp,
        outer,
        groups: 0,
    };
    let mut updates = Vec::new();
    let mut gathers = vec![down_g];
    let mut ep_roots = Vec::new();
    let mut pending = vec![g.node(down).args[0]];
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Matmul
            && let Some(w) = gathered(g, node.args[1], 3)
        {
            if !same_ids(node.args[1]) || !same_axis0(g, w, down_w) || !only_gathers(g, w, same_ids)
            {
                return None;
            }
            updates.push((w as usize, place(1, Outer::Overlap { extra })));
            gathers.push(node.args[1]);
            ep_roots.push(node.args[0]);
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            let ok = same_ids(n)
                && same_axis0(g, w, down_w)
                && only_gathers(g, w, same_ids)
                && fits_group_overlap(g, w, tp, extra, fit);
            let outer = if ok {
                Outer::Overlap { extra }
            } else {
                Outer::Replicated
            };
            updates.push((w as usize, place(1, outer)));
            if same_ids(n) {
                gathers.push(n);
            }
            continue;
        }
        pending.extend(node.args.iter().copied());
    }
    if ep_roots.is_empty() {
        return None;
    }
    let mut cur = sum_at.unwrap_or_else(|| g.node(id).args[0]);
    while cur != down {
        let node = g.node(cur);
        ep_roots.extend(node.args.iter().skip(1).copied());
        cur = node.args[0];
    }
    split_ep_scales(
        g,
        &mut updates,
        Some(&mut gathers),
        ep_roots,
        down_w,
        Placement::GroupEp {
            tp,
            kind: EpPart::Overlap { extra },
        },
        same_ids,
        |w| fits_group_overlap(g, w, tp, extra, fit),
    );
    updates.push((down_w as usize, place(2, Outer::Overlap { extra })));
    Some(GridCand {
        target: sum_at.unwrap_or(id),
        ids: down_ids,
        experts,
        updates,
        gathers,
    })
}

/// Splits MoE into `tp` x overlapping-EP with balanced ids.
pub(super) fn route_grid_overlap(g: &Graph, tp: u32, extra: u32, fit: &Fit) -> Graph {
    let Some((ep, _, _)) = fit.parts.group(tp, 0) else {
        return g.clone();
    };
    if extra == 0 || ep < 2 {
        return g.clone();
    }
    let mut cands = Vec::new();
    let mut bad_ids = Vec::new();
    for i in 0..g.nodes.len() {
        let id = NodeId(i as u32);
        if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement != Placement::Replicated
        {
            continue;
        }
        match collect_grid_cand(g, id, tp, extra, ep, fit) {
            Some(c) => cands.push(c),
            None => {
                if let Some((down, _, _)) = down_matmul(g, g.node(id).args[0]) {
                    bad_ids.push(canon_ids(g, g.node(g.node(down).args[1]).args[1]));
                }
            }
        }
    }
    for c in &cands {
        if cands
            .iter()
            .any(|o| o.ids == c.ids && o.experts != c.experts)
        {
            bad_ids.push(c.ids);
        }
    }
    cands.retain(|c| !bad_ids.contains(&c.ids));
    if cands.is_empty() {
        return g.clone();
    }
    let mut out = g.clone();
    let mut bal_ids: Vec<(NodeId, u32, Vec<NodeId>)> = Vec::new();
    let mut reduce_targets = Vec::new();
    for c in cands {
        for (w, p) in c.updates {
            out.weights[w].ty.placement = p;
        }
        reduce_targets.push(c.target);
        if let Some(entry) = bal_ids.iter_mut().find(|(nid, _, _)| *nid == c.ids) {
            entry.2.extend(c.gathers);
        } else {
            bal_ids.push((c.ids, c.experts, c.gathers));
        }
    }
    let mut inserts: Vec<_> = bal_ids
        .into_iter()
        .map(|(ids, experts, mut gs)| {
            gs.sort_by_key(|n| n.0);
            gs.dedup();
            let at = gs.first().map_or(ids.0 + 1, |n| n.0);
            (NodeId(at), ids, experts, gs)
        })
        .collect();
    inserts.sort_by_key(|(at, _, _, _)| std::cmp::Reverse(at.0));
    let mut prior: Vec<u32> = Vec::new();
    for (new, ids_node, experts, gs) in inserts {
        let node = Node {
            op: Op::Select(Select::Balance { experts, extra, tp }),
            args: vec![ids_node],
            ty: TensorType {
                placement: Placement::GroupEp {
                    tp,
                    kind: EpPart::Routed,
                },
                ..out.node(ids_node).ty.clone()
            },
            numerics: None,
        };
        open(&mut out, new, node);
        out.regions
            .iter_mut()
            .filter(|r| r.end.0 == new.0 + 1 && r.start < new)
            .for_each(|r| r.end = new);
        reduce_targets
            .iter_mut()
            .filter(|m| **m >= new)
            .for_each(|m| m.0 += 1);
        let mut last_read = 0u32;
        for g_orig in gs {
            let bump = prior.iter().filter(|&&p| g_orig.0 >= p).count() as u32;
            let shifted = g_orig.0 + bump + u32::from(g_orig >= new);
            out.nodes[shifted as usize].args[1] = new;
            last_read = last_read.max(shifted);
        }
        prior.push(new.0);
        for r in &mut out.regions {
            if r.start <= new && new < r.end && last_read >= r.end.0 && !r.outputs.contains(&new) {
                r.outputs.push(new);
            }
        }
    }
    reduce_targets.sort_by_key(|m| m.0);
    reduce_targets.dedup();
    insert_ep_reduces(&mut out, reduce_targets);
    out
}

/// Collects shareable 2D expert scales across EP.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_ep_scales(
    g: &Graph,
    updates: &mut Vec<(usize, Placement)>,
    mut gathers: Option<&mut Vec<NodeId>>,
    mut pending: Vec<NodeId>,
    down_w: u32,
    place: Placement,
    same_ids: impl Fn(NodeId) -> bool,
    fits: impl Fn(u32) -> bool,
) {
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            let wi = w as usize;
            let unsplit = g.weights[wi].ty.placement == Placement::Replicated
                && !updates.iter().any(|&(u, _)| u == wi);
            if same_ids(n) {
                if unsplit
                    && same_axis0(g, w, down_w)
                    && only_gathers(g, w, &same_ids)
                    && fits(w)
                {
                    updates.push((wi, place));
                }
                if let Some(out) = gathers.as_deref_mut() {
                    out.push(n);
                }
            }
            continue;
        }
        let node = g.node(n);
        if !matches!(
            node.op,
            Op::Matmul | Op::Mix(_) | Op::Select(Select::Gather)
        ) {
            pending.extend(node.args.iter().copied());
        }
    }
}

/// Collects split 2D expert scales across outer EP.
pub(super) fn split_ep_scales_split(
    g: &Graph,
    updates: &mut Vec<(usize, Placement)>,
    roots: Vec<NodeId>,
    (down_ids, down_w, tp): (NodeId, u32, u32),
    fit: &Fit,
) {
    let place = Placement::GroupEp {
        tp,
        kind: EpPart::Split,
    };
    split_ep_scales(
        g,
        updates,
        None,
        roots,
        down_w,
        place,
        |id| g.node(id).args[1] == down_ids,
        |w| super::ragged::fits_ep_weight(g, w, tp, fit),
    );
}

