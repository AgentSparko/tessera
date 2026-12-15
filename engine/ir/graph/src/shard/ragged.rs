//! Ragged group sizing for uneven tensor-parallel splits.

use super::coalesce::{canon_ids, checked_max_dim};
use super::summed_k::{Tx, misfit_touched, refresh_regions, retype_tx};
use super::{
    Fit, Shares, down_matmul, gathered, insert, misfit, open, returns, retype,
    shard_gathered_scales, whole_weight,
};
use crate::dims::DimExpr;
use crate::infer::{TypeError, poly, same};
use crate::node::{Graph, Node, NodeId, Op, Row, Select};
use crate::numerics::Numerics;
use crate::parts::Parts;
use crate::stages::Stage;
use crate::types::{EpPart, Placement, TensorType};

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

/// Newly split weights between `out` and `tried`.
pub(crate) fn claimed_weights(out: &Graph, tried: &Graph) -> Vec<usize> {
    let mut claimed = Vec::new();
    for (w, (was, now)) in out.weights.iter().zip(&tried.weights).enumerate() {
        if was.ty.placement != now.ty.placement {
            claimed.push(w);
        }
    }
    claimed
}

/// Checks whether newly split weights meet `min_part` on every rank.
pub(crate) fn meets_min(g: &Graph, claimed: &[usize], parts: &Parts, min_part: usize) -> bool {
    if min_part == 0 {
        return true;
    }
    for &w in claimed {
        let ty = &g.weights[w].ty;
        let (axis, groups, split_parts) = match ty.placement {
            Placement::Split { axis, groups } => (axis as usize, groups, parts.clone()),
            Placement::Group {
                axis, tp, groups, ..
            } => (axis as usize, groups, Parts::even(tp as usize)),
            _ => continue,
        };
        let Some(whole) = poly(&g.dims, &ty.shape.0[axis])
            .ok()
            .and_then(|p| p.as_const())
        else {
            return false;
        };
        let Some(counts) = split_parts.split_counts(whole as usize, groups) else {
            return false;
        };
        if counts.iter().any(|&c| c < min_part) {
            return false;
        }
    }
    true
}

/// Smallest power-of-two block count `shares` accepts for weight `w`.
fn weight_align(w: u32, sizes: &[usize], axis: usize, shares: &Shares) -> usize {
    let whole = sizes[axis];
    for shift in 0..=8 {
        let a = 1usize << shift;
        if whole.is_multiple_of(a) && shares(w, sizes, axis, a) {
            return a;
        }
    }
    1
}

/// Divisors of `n` in descending order, down to `min_d`.
fn divisors_desc(n: usize, min_d: usize) -> Vec<usize> {
    let mut lo = Vec::new();
    let mut hi = Vec::new();
    let mut d = 1usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            if d >= min_d {
                lo.push(d);
            }
            let other = n / d;
            if other != d && other >= min_d {
                hi.push(other);
            }
        }
        d += 1;
    }
    lo.reverse();
    hi.extend(lo);
    hi
}

/// Computes candidate ragged group counts for `active` nodes.
fn ragged_cands(
    typed: &Graph,
    active_nodes: &[usize],
    claimed: &[usize],
    split_ranks: usize,
    fit: &Fit,
) -> Option<Vec<usize>> {
    let has_3d = claimed.iter().any(|&w| typed.weights[w].ty.rank() == 3);
    let is_gather = typed.nodes.iter().any(|n| {
        n.args
            .iter()
            .any(|a| active_nodes.contains(&(a.0 as usize)))
            && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllGather))
    });
    let mut base_g = 0usize;
    let mut pref_g = 0usize;
    for &i in active_nodes {
        let n = &typed.nodes[i];
        let axis = match n.ty.placement {
            Placement::Split { axis, .. } | Placement::Group { axis, .. } => axis as usize,
            _ => continue,
        };
        let whole = poly(&typed.dims, &n.ty.shape.0[axis]).ok()?.as_const()? as usize;
        let mut req = 1usize;
        if axis + 1 == n.ty.shape.0.len()
            && let Op::Row(r) = &n.op
        {
            for s in &r.0 {
                if let Stage::Hadamard { block } = *s {
                    req = lcm(req, block as usize);
                }
            }
        }
        let mut pref = req;
        if let Op::Weight(w) = n.op {
            let size = |d| poly(&typed.dims, d).ok()?.as_const().map(|s| s as usize);
            let sizes = n.ty.shape.0.iter().map(size).collect::<Option<Vec<_>>>()?;
            let wa = weight_align(w, &sizes, axis, fit.shares);
            req = lcm(req, wa);
            pref = req;
            if wa == 1 && !has_3d && sizes.len() == 2 {
                if is_gather && whole.is_multiple_of(32) && whole / 32 >= split_ranks {
                    pref = lcm(pref, 32);
                } else if whole.is_multiple_of(16)
                    && whole / 16 >= split_ranks * if is_gather { 8 } else { 16 }
                {
                    pref = lcm(pref, 16);
                }
            }
        }
        if req == 0 || !whole.is_multiple_of(req) {
            return None;
        }
        base_g = gcd(base_g, whole / req);
        if pref > 0 && whole.is_multiple_of(pref) {
            pref_g = gcd(pref_g, whole / pref);
        }
    }
    if base_g < split_ranks {
        return None;
    }
    let mut cands = Vec::new();
    if pref_g >= split_ranks && pref_g != base_g && pref_g <= u32::MAX as usize {
        cands.push(pref_g);
    }
    for g in divisors_desc(base_g, split_ranks) {
        if g <= u32::MAX as usize && !cands.contains(&g) {
            cands.push(g);
        }
    }
    Some(cands)
}

/// Tries ragged `groups` on `claimed` weights when exact split misfits.
pub(crate) fn try_ragged(
    typed: &Graph,
    tried: &Graph,
    claimed: &[usize],
    fit: &Fit,
    min_part: usize,
) -> Option<Graph> {
    if claimed.is_empty() || fit.parts.ranks() <= 1 {
        return None;
    }
    let mut active = vec![false; typed.nodes.len()];
    let mut active_nodes = Vec::new();
    let mut split_ranks = fit.parts.ranks();
    for (i, n) in typed.nodes.iter().enumerate() {
        let is_claimed = matches!(n.op, Op::Weight(w) if claimed.contains(&(w as usize)));
        let reads_active = n.args.iter().any(|a| active[a.0 as usize]);
        match n.ty.placement {
            Placement::Split { groups: 0, .. } if is_claimed || reads_active => {
                active[i] = true;
                active_nodes.push(i);
            }
            Placement::Group { tp, groups: 0, .. } if is_claimed || reads_active => {
                active[i] = true;
                active_nodes.push(i);
                split_ranks = tp as usize;
            }
            _ => {}
        }
    }
    let cands = ragged_cands(typed, &active_nodes, claimed, split_ranks, fit)?;
    for g_try in cands {
        let mut cand = tried.clone();
        for &w in claimed {
            match &mut cand.weights[w].ty.placement {
                Placement::Split { groups, .. } | Placement::Group { groups, .. } => {
                    *groups = g_try as u32;
                }
                _ => {}
            }
        }
        if let Ok(cand_typed) = retype(&cand)
            && misfit(&cand_typed, fit).is_none()
            && meets_min(&cand_typed, claimed, fit.parts, min_part)
        {
            return Some(cand_typed);
        }
    }
    None
}

/// In-place equivalent of `try_ragged` using `tx`'s retype log.
pub(super) fn try_ragged_tx(
    g: &mut Graph,
    tx: &mut Tx,
    claimed: &[usize],
    fit: &Fit,
    min_part: usize,
    fast: bool,
    base_clean: bool,
) -> bool {
    if claimed.is_empty() || fit.parts.ranks() <= 1 {
        return false;
    }
    let mut active_nodes = Vec::new();
    let mut split_ranks = fit.parts.ranks();
    for &(i, _) in &tx.retype.nodes {
        let n = &g.nodes[i];
        let is_claimed = matches!(n.op, Op::Weight(w) if claimed.contains(&(w as usize)));
        let reads_active = n
            .args
            .iter()
            .any(|a| active_nodes.contains(&(a.0 as usize)));
        match n.ty.placement {
            Placement::Split { groups: 0, .. } if is_claimed || reads_active => {
                active_nodes.push(i);
            }
            Placement::Group { tp, groups: 0, .. } if is_claimed || reads_active => {
                active_nodes.push(i);
                split_ranks = tp as usize;
            }
            _ => {}
        }
    }
    let Some(cands) = ragged_cands(g, &active_nodes, claimed, split_ranks, fit) else {
        return false;
    };
    for g_try in cands {
        tx.retype.restore(g);
        for &w in claimed {
            match &mut g.weights[w].ty.placement {
                Placement::Split { groups, .. } | Placement::Group { groups, .. } => {
                    *groups = g_try as u32;
                }
                _ => {}
            }
        }
        let no_misfit = |g: &Graph, touched: &[(usize, TensorType)]| {
            if base_clean {
                misfit_touched(g, touched, fit).is_none()
            } else {
                misfit(g, fit).is_none()
            }
        };
        if retype_tx(g, claimed, &tx.inserted_pos, &mut tx.retype, fast).is_ok()
            && no_misfit(g, &tx.retype.nodes)
            && meets_min(g, claimed, fit.parts, min_part)
        {
            return true;
        }
    }
    false
}

/// Splits 2D weight `w` on axis 1 inside `tx`.
pub(super) fn sum_weight_tx(g: &mut Graph, uses: &mut Vec<u32>, tx: &mut Tx, w: u32) {
    tx.set_weight(g, w as usize, Placement::split(1));
    let mut users: Vec<NodeId> = (0..g.nodes.len())
        .filter(|&i| {
            g.nodes[i].op == Op::Matmul
                && g.nodes[i]
                    .args
                    .get(1)
                    .is_some_and(|&a| g.node(a).op == Op::Weight(w))
        })
        .map(|i| NodeId(i as u32))
        .collect();
    users.reverse();
    for target in users {
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![target],
            ty: g.node(target).ty.clone(),
            numerics: Some(Numerics::default()),
        };
        tx.insert_after(g, uses, target, sum);
    }
}

/// Splits downstream coupled matmuls in-place, returning the retype result.
pub(super) fn split_coupled_tx(
    g: &mut Graph,
    uses: &mut Vec<u32>,
    tx: &mut Tx,
    fast: bool,
) -> Result<(), (usize, TypeError)> {
    loop {
        let claimed = tx.claimed(g);
        match retype_tx(g, &claimed, &tx.inserted_pos, &mut tx.retype, fast) {
            Ok(()) => return Ok(()),
            Err((at, err)) => {
                let nid = NodeId(at as u32);
                let ok = (returns(g, uses, nid) || low_rank_down(g, tx, nid)) && {
                    let x = g.node(g.node(nid).args[0]);
                    matches!(
                        x.ty.placement,
                        Placement::Split { axis, .. } if axis as usize + 1 == x.ty.rank()
                    )
                };
                if !ok {
                    return Err((at, err));
                }
                let Op::Weight(w) = g.node(g.node(nid).args[1]).op else {
                    return Err((at, err));
                };
                tx.retype.restore(g);
                sum_weight_tx(g, uses, tx, w);
            }
        }
    }
}

/// A whole down half whose up half is claimed.
fn low_rank_down(g: &Graph, tx: &Tx, nid: NodeId) -> bool {
    let node = g.node(nid);
    if node.op != Op::Matmul || !whole_weight(g, node.args[1], 2) {
        return false;
    }
    let claimed = tx.claimed(g);
    g.nodes.iter().any(|up| {
        up.op == Op::Matmul
            && up.args[0] == nid
            && matches!(g.node(up.args[1]).op, Op::Weight(w) if claimed.contains(&(w as usize)))
    })
}

/// Whether two weights share the same axis-0 length.
pub(super) fn same_axis0(g: &Graph, a: u32, b: u32) -> bool {
    let row = |w: u32| &g.weights[w as usize].ty.shape.0[0];
    same(&g.dims, row(a), row(b)).unwrap_or(false)
}

/// Whether every reader of weight `w` is a matching gather.
pub(super) fn only_gathers(g: &Graph, w: u32, ok: impl Fn(NodeId) -> bool) -> bool {
    let is_w = |a: NodeId| g.node(a).op == Op::Weight(w);
    if g.entries
        .iter()
        .flat_map(|e| &e.outputs)
        .any(|o| is_w(o.node))
    {
        return false;
    }
    g.nodes.iter().enumerate().all(|(j, n)| {
        !n.args.iter().any(|&a| is_w(a))
            || (n.op == Op::Select(Select::Gather) && is_w(n.args[0]) && ok(NodeId(j as u32)))
    })
}

/// Checks a 2D group's outer EP split on axis 0.
pub(super) fn outer_misfit(g: &Graph, n: &Node, tp: u32, fit: &Fit) -> Option<String> {
    let shape = &n.ty.shape;
    let whole = poly(&g.dims, &shape.0[0]).ok()?.as_const()? as usize;
    let Some(counts) = fit.parts.outer_counts(whole, tp) else {
        return Some(format!(
            "group outer axis 0 of {shape} does not fit tp {tp}"
        ));
    };
    let Op::Weight(w) = n.op else {
        return None;
    };
    let size = |d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize);
    let sizes = shape.0.iter().map(size).collect::<Option<Vec<_>>>()?;
    if counts.iter().any(|&c| !(fit.shares)(w, &sizes, 0, c)) {
        return Some(format!(
            "group outer axis 0 of {shape} over {:?} cuts its form's blocks",
            fit.parts.0
        ));
    }
    None
}

/// Whether weight `w` shares cleanly along outer EP for `tp`.
pub(super) fn fits_ep_weight(g: &Graph, w: u32, tp: u32, fit: &Fit) -> bool {
    let shape = &g.weights[w as usize].ty.shape;
    let size = |d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize);
    let Some(sizes) = shape.0.iter().map(size).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let Some(counts) = fit.parts.outer_counts(sizes[0], tp) else {
        return false;
    };
    counts.iter().all(|&c| (fit.shares)(w, &sizes, 0, c))
}

/// Collects shareable 2D expert scale weights split across outer EP.
pub(super) fn split_ep_scales(
    g: &Graph,
    updates: &mut Vec<(usize, Placement)>,
    roots: Vec<NodeId>,
    down_ids: NodeId,
    down_w: u32,
    tp: u32,
    fit: &Fit,
) {
    let mut pending = roots;
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            let wi = w as usize;
            let unsplit = g.weights[wi].ty.placement == Placement::Replicated
                && !updates.iter().any(|&(u, _)| u == wi);
            if g.node(n).args[1] == down_ids
                && unsplit
                && same_axis0(g, w, down_w)
                && only_gathers(g, w, |id| g.node(id).args[1] == down_ids)
                && fits_ep_weight(g, w, tp, fit)
            {
                updates.push((
                    wi,
                    Placement::GroupEp {
                        tp,
                        kind: EpPart::Split,
                    },
                ));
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

/// Checks one split `axis` of node `n` against `parts`.
pub(super) fn axis_misfit(
    g: &Graph,
    n: &Node,
    axis: u32,
    groups: u32,
    parts: &Parts,
    shares: &Shares,
) -> Option<String> {
    let shape = &n.ty.shape;
    let at = axis as usize;
    let whole = poly(&g.dims, &shape.0[at]).ok()?.as_const();
    let Some(counts) = whole.and_then(|s| parts.split_counts(s as usize, groups)) else {
        return Some(format!(
            "axis {axis} of {shape} does not divide by {:?}",
            parts.0
        ));
    };
    if at + 1 == shape.0.len()
        && let Op::Row(r) = &n.op
    {
        for s in &r.0 {
            if let Stage::Hadamard { block } = *s
                && counts.iter().any(|c| !c.is_multiple_of(block as usize))
            {
                return Some(format!("axis {axis} of {shape} cuts hadamard {block}"));
            }
        }
    }
    let Op::Weight(w) = n.op else {
        return None;
    };
    let size = |d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize);
    let sizes = shape.0.iter().map(size).collect::<Option<Vec<usize>>>()?;
    if counts.iter().any(|c| !shares(w, &sizes, at, *c)) {
        return Some(format!(
            "axis {axis} of {shape} over {:?} cuts its form's blocks",
            parts.0
        ));
    }
    None
}

/// Leading routing rank and whether `root` mismatches `ids` shape.
pub(super) fn lead_match(g: &Graph, root: NodeId, ids: NodeId) -> (usize, bool) {
    let (ids_sh, root_sh) = (&g.node(ids).ty.shape.0, &g.node(root).ty.shape.0);
    let r = ids_sh.len();
    let bad = root_sh.len() <= r
        || !(0..r).all(|k| same(&g.dims, &root_sh[k], &ids_sh[k]).unwrap_or(false));
    (r, bad)
}

/// Whether `node` maps leading `ids_rank` axes of `arg` 1-to-1.
pub(super) fn preserves_lead(g: &Graph, node: &Node, pos: usize, arg: NodeId, r: usize) -> bool {
    let (dst, src) = (&node.ty.shape.0, &g.node(arg).ty.shape.0);
    if dst.len() <= r
        || src.len() <= r
        || !(0..r).all(|k| same(&g.dims, &src[k], &dst[k]).unwrap_or(false))
    {
        return false;
    }
    match &node.op {
        Op::View(crate::node::View::Expand { axis, .. }) => {
            src.len() == dst.len() && *axis as usize >= r
        }
        Op::View(crate::node::View::Slice { axis, start, .. }) => {
            src.len() == dst.len()
                && (*axis as usize >= r
                    || same(&g.dims, start, &DimExpr::Const(0)).unwrap_or(false))
        }
        Op::View(crate::node::View::Permute(p)) => {
            src.len() == dst.len() && p.len() > r && (0..r).all(|k| p[k] == k as u32)
        }
        Op::View(crate::node::View::Reshape(_)) => true,
        Op::View(crate::node::View::Concat) | Op::Row(_) => src.len() == dst.len(),
        Op::Cast(to) => to.is_float() && src.len() == dst.len(),
        Op::Matmul => src.len() == dst.len() + usize::from(pos == 1),
        Op::Mean(axis) | Op::Max(axis) => src.len() == dst.len() + 1 && *axis as usize >= r,
        _ => false,
    }
}

/// Whether forward consumers of `start` escape `in_cone` or `is_mix`.
pub(super) fn escapes_cone(
    g: &Graph,
    users: &[Vec<usize>],
    start: NodeId,
    ids_rank: usize,
    in_cone: &[bool],
    is_mix: &[bool],
    is_out: &[bool],
) -> bool {
    let s = start.0 as usize;
    if is_out[s] {
        return true;
    }
    let (mut stack, mut seen) = (vec![s], vec![false; g.nodes.len()]);
    seen[s] = true;
    while let Some(u) = stack.pop() {
        let uid = NodeId(u as u32);
        for &v in &users[u] {
            let vn = &g.nodes[v];
            if is_mix[v] && vn.args.first() == Some(&uid) {
                continue;
            }
            let ok = vn
                .args
                .iter()
                .enumerate()
                .filter(|&(_, &a)| a == uid)
                .all(|(pos, _)| preserves_lead(g, vn, pos, uid, ids_rank));
            if is_out[v] || !in_cone[v] || !ok || vn.ty.placement != Placement::Replicated {
                return true;
            }
            if !std::mem::replace(&mut seen[v], true) {
                stack.push(v);
            }
        }
    }
    false
}

/// Forward user adjacency list for every node in `g`.
pub(super) fn node_users(g: &Graph) -> Vec<Vec<usize>> {
    let mut users = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            users[a.0 as usize].push(i);
        }
    }
    users
}

/// Entry output mask for every node in `g`.
pub(super) fn entry_out_mask(g: &Graph) -> Vec<bool> {
    let mut out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        out[o.node.0 as usize] = true;
    }
    out
}

fn crosses_ranks(op: &Op) -> bool {
    matches!(
        op,
        Op::Row(r) if r.0.iter().any(|s| matches!(
            s,
            Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows
        ))
    )
}

/// Backward-reachable cone from `roots`, stopping at `Op::Mix`.
pub(super) fn mix_cone(g: &Graph, roots: impl IntoIterator<Item = NodeId>) -> Vec<bool> {
    let (mut cone, mut stack) = (
        vec![false; g.nodes.len()],
        roots.into_iter().collect::<Vec<_>>(),
    );
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut cone[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if !matches!(node.op, Op::Mix(_) | Op::Select(Select::Gather)) && !crosses_ranks(&node.op) {
            stack.extend(node.args.iter().copied());
        }
    }
    cone
}

fn overlap_weight_of(g: &Graph, mut id: NodeId) -> Option<u32> {
    loop {
        match &g.node(id).op {
            Op::Weight(w) => return Some(*w),
            Op::View(crate::node::View::Slice { axis, .. }) if *axis != 0 => {
                id = g.node(id).args[0]
            }
            _ => return None,
        }
    }
}

fn only_overlap_gathers(g: &Graph, w: u32, ok: impl Fn(NodeId) -> bool) -> bool {
    let mut stack: Vec<NodeId> = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Weight(w))
        .map(|(i, _)| NodeId(i as u32))
        .collect();
    while let Some(cur) = stack.pop() {
        if g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == cur)
        {
            return false;
        }
        for (j, n) in g.nodes.iter().enumerate() {
            if !n.args.contains(&cur) {
                continue;
            }
            match &n.op {
                Op::Select(Select::Gather) if n.args[0] == cur && ok(NodeId(j as u32)) => {}
                Op::View(crate::node::View::Slice { axis, .. })
                    if *axis != 0 && n.args == [cur] =>
                {
                    stack.push(NodeId(j as u32));
                }
                _ => return false,
            }
        }
    }
    true
}

fn mix_overlap_weights(
    g: &Graph,
    id: NodeId,
    down_w: u32,
    down_ids: NodeId,
) -> Option<(Vec<u32>, Vec<NodeId>)> {
    let (ids_rank, init_bad) = lead_match(g, g.node(id).args[0], down_ids);
    let (mut weights, mut gathers) = (Vec::new(), Vec::new());
    let (mut pending, mut seen) = (
        vec![(g.node(id).args[0], init_bad)],
        vec![0u8; g.nodes.len()],
    );
    while let Some((n, reordered)) = pending.pop() {
        let bit = 1u8 << u8::from(reordered);
        if seen[n.0 as usize] & bit != 0 {
            continue;
        }
        seen[n.0 as usize] |= bit;
        let node = g.node(n);
        if node.ty.placement != Placement::Replicated {
            return None;
        }
        if node.op == Op::Select(Select::Gather) {
            if g.node(node.args[0]).ty.rank() == 3
                && let Some(w) = overlap_weight_of(g, node.args[0])
            {
                if reordered
                    || canon_ids(g, node.args[1]) != canon_ids(g, down_ids)
                    || g.weights[w as usize].ty.placement != Placement::Replicated
                    || !same_axis0(g, w, down_w)
                    || !only_overlap_gathers(g, w, |_| true)
                {
                    return None;
                }
                weights.push(w);
                gathers.push(n);
            }
        } else if !matches!(node.op, Op::Mix(_)) && !crosses_ranks(&node.op) {
            for (pos, &arg) in node.args.iter().enumerate() {
                pending.push((
                    arg,
                    reordered || !preserves_lead(g, node, pos, arg, ids_rank),
                ));
            }
        }
    }
    (!weights.is_empty()).then_some((weights, gathers))
}

fn mix_gather_ids(g: &Graph, id: NodeId, into: &mut Vec<NodeId>) {
    let (mut pending, mut seen) = (vec![g.node(id).args[0]], vec![false; g.nodes.len()]);
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Select(Select::Gather) {
            if g.node(node.args[0]).ty.rank() == 3 {
                into.push(canon_ids(g, node.args[1]));
            }
        } else if !matches!(node.op, Op::Mix(_)) && !crosses_ranks(&node.op) {
            pending.extend(node.args.iter().copied());
        }
    }
}

struct MixCand {
    mix: NodeId,
    down: NodeId,
    down_w: u32,
    ids: NodeId,
    experts: u32,
    weights: Vec<u32>,
    gathers: Vec<NodeId>,
}

fn prune_ep_cands(g: &Graph, cands: &mut Vec<MixCand>, bad_ids: Option<&mut Vec<NodeId>>) {
    let (users, is_out) = (node_users(g), entry_out_mask(g));
    let mut bad = bad_ids;
    loop {
        let before = cands.len();
        if let Some(ref mut bad_v) = bad {
            for c in cands.iter() {
                if cands
                    .iter()
                    .any(|o| o.ids == c.ids && o.experts != c.experts)
                {
                    bad_v.push(c.ids);
                }
            }
            cands.retain(|c| !bad_v.contains(&c.ids));
        }
        let (mut covered, mut is_mix) = (vec![false; g.nodes.len()], vec![false; g.nodes.len()]);
        for c in cands.iter() {
            is_mix[c.mix.0 as usize] = true;
            for &gid in &c.gathers {
                covered[gid.0 as usize] = true;
            }
        }
        let in_cone = mix_cone(g, cands.iter().map(|c| g.node(c.mix).args[0]));
        let mut drop_any = false;
        let ok_cand = |c: &MixCand| {
            let r = g.node(c.ids).ty.shape.0.len();
            c.weights
                .iter()
                .all(|&w| only_overlap_gathers(g, w, |gid| covered[gid.0 as usize]))
                && c.gathers
                    .iter()
                    .all(|&gid| !escapes_cone(g, &users, gid, r, &in_cone, &is_mix, &is_out))
        };
        if let Some(ref mut bad_v) = bad {
            for c in cands.iter() {
                if !ok_cand(c) {
                    bad_v.push(c.ids);
                    drop_any = true;
                }
            }
        } else {
            cands.retain(ok_cand);
        }
        if !drop_any && cands.len() == before {
            break;
        }
    }
}

pub(super) fn insert_ep_reduces(out: &mut Graph, mix_ids: Vec<NodeId>) {
    for id in mix_ids.into_iter().rev() {
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![id],
            ty: out.node(id).ty.clone(),
            numerics: Some(Numerics::default()),
        };
        insert(out, id, sum);
    }
    refresh_regions(out);
}

/// Splits eligible MoE sets into overlapping windows and balances ids.
pub(super) fn route_overlap(g: &Graph, extra: u32, fit: &Fit) -> Graph {
    let parts = fit.parts;
    if extra == 0 || parts.ranks() < 2 {
        return g.clone();
    }
    let (mut cands, mut bad_ids) = (Vec::new(), Vec::new());
    for i in 0..g.nodes.len() {
        let id = NodeId(i as u32);
        if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement == Placement::Partial {
            continue;
        }
        let Some((down, down_w, _)) = down_matmul(g, g.node(id).args[0]) else {
            continue;
        };
        let down_ids = canon_ids(g, g.node(g.node(down).args[1]).args[1]);
        let experts = poly(&g.dims, &g.weights[down_w as usize].ty.shape.0[0])
            .ok()
            .and_then(|p| p.as_const())
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|e| {
                let (e32, r, e64) = (u32::try_from(e).ok()?, parts.ranks() as u64, e as u64);
                let fits = e64.checked_mul(r).is_some_and(|v| v <= u32::MAX as u64)
                    && e64
                        .checked_add(r.saturating_mul(3))
                        .is_some_and(|v| v <= u32::MAX as u64);
                fits.then(|| parts.overlap_part(e, extra, 0).map(|_| e32))
                    .flatten()
            });
        let max_ids = g
            .node(down_ids)
            .ty
            .shape
            .0
            .iter()
            .try_fold(1u64, |acc, d| acc.checked_mul(checked_max_dim(&g.dims, d)?));
        let ok = experts.and_then(|e| {
            let ty = &g.node(down_ids).ty;
            let fits_ids = max_ids.is_some_and(|n| n <= (u32::MAX - 256) as u64);
            (ty.placement == Placement::Replicated
                && ty.dtype == crate::types::DType::U32
                && fits_ids)
                .then(|| mix_overlap_weights(g, id, down_w, down_ids).map(|(ws, gs)| (e, ws, gs)))
                .flatten()
        });
        match ok {
            Some((experts, weights, gathers)) => {
                cands.push(MixCand {
                    mix: id,
                    down,
                    down_w,
                    ids: down_ids,
                    experts,
                    weights,
                    gathers,
                });
            }
            None => mix_gather_ids(g, id, &mut bad_ids),
        }
    }
    prune_ep_cands(g, &mut cands, Some(&mut bad_ids));
    let mut out = g.clone();
    let (mut bal_ids, mut mixes) = (Vec::new(), Vec::new());
    for c in cands {
        for w in c.weights {
            out.weights[w as usize].ty.placement = Placement::Overlap { extra };
        }
        mixes.push((c.mix, c.down, c.down_w));
        if !bal_ids.iter().any(|&(nid, _)| nid == c.ids) {
            bal_ids.push((c.ids, c.experts));
        }
    }
    if mixes.is_empty() {
        return out;
    }
    shard_gathered_scales(g, &mut out, &mixes, Placement::Overlap { extra }, fit);
    let mut mix_ids: Vec<NodeId> = mixes.into_iter().map(|(id, _, _)| id).collect();
    let is_ov = |g: &Graph, j: usize, ids: NodeId| {
        let n = &g.nodes[j];
        n.op == Op::Select(Select::Gather)
            && n.args.get(1).is_some_and(|&a| canon_ids(g, a) == ids)
            && overlap_weight_of(g, n.args[0])
                .is_some_and(|w| g.weights[w as usize].ty.placement == Placement::Overlap { extra })
    };
    let mut inserts: Vec<_> = bal_ids
        .into_iter()
        .map(|(ids, experts)| {
            let at = (ids.0 as usize + 1..out.nodes.len())
                .find(|&j| is_ov(&out, j, ids))
                .map_or(ids.0 + 1, |j| j as u32);
            (NodeId(at), ids, experts)
        })
        .collect();
    inserts.sort_by_key(|&(at, _, _)| std::cmp::Reverse(at.0));
    for (new, ids_node, experts) in inserts {
        let (tp, placement) = (0, Placement::Routed);
        let op = Op::Select(Select::Balance { experts, extra, tp });
        let ty = TensorType {
            placement,
            ..out.node(ids_node).ty.clone()
        };
        let node = Node {
            op,
            args: vec![ids_node],
            ty,
            numerics: None,
        };
        open(&mut out, new, node);
        out.regions
            .iter_mut()
            .filter(|r| r.end.0 == new.0 + 1 && r.start < new)
            .for_each(|r| r.end = new);
        mix_ids
            .iter_mut()
            .filter(|m| **m >= new)
            .for_each(|m| m.0 += 1);
        let mut last_read = 0u32;
        for j in new.0 as usize + 1..out.nodes.len() {
            if is_ov(&out, j, ids_node) {
                out.nodes[j].args[1] = new;
                last_read = j as u32;
            }
        }
        for r in &mut out.regions {
            if r.start <= new && new < r.end && last_read >= r.end.0 && !r.outputs.contains(&new) {
                r.outputs.push(new);
            }
        }
    }
    insert_ep_reduces(&mut out, mix_ids);
    out
}

/// Splits eligible MoE sets on axis 0.
pub(super) fn route_ep(g: &Graph, fit: &Fit) -> Graph {
    let mut cands = Vec::new();
    for i in 0..g.nodes.len() {
        let id = NodeId(i as u32);
        if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement == Placement::Partial {
            continue;
        }
        let Some((down, down_w, _)) = down_matmul(g, g.node(id).args[0]) else {
            continue;
        };
        let down_ids = canon_ids(g, g.node(g.node(down).args[1]).args[1]);
        if let Some((weights, gathers)) = mix_overlap_weights(g, id, down_w, down_ids) {
            cands.push(MixCand {
                mix: id,
                down,
                down_w,
                ids: down_ids,
                experts: 0,
                weights,
                gathers,
            });
        }
    }
    prune_ep_cands(g, &mut cands, None);
    let mut out = g.clone();
    if cands.is_empty() {
        return out;
    }
    let mut mixes = Vec::new();
    for c in cands {
        for w in c.weights {
            out.weights[w as usize].ty.placement = Placement::split(0);
        }
        mixes.push((c.mix, c.down, c.down_w));
    }
    shard_gathered_scales(g, &mut out, &mixes, Placement::split(0), fit);
    insert_ep_reduces(&mut out, mixes.into_iter().map(|(id, _, _)| id).collect());
    out
}
