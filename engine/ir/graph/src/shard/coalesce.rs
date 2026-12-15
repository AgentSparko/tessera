//! Coalesces two independent MoE `AllReduce` sums into one.

use super::ragged::{axis_misfit, insert_ep_reduces, only_gathers, outer_misfit, same_axis0};
use super::{Fit, down_matmul, gathered, open};
use crate::dims::{Dim, DimExpr, Shape};
use crate::infer::{poly, same};
use crate::node::{Composite, Graph, Node, NodeId, Op, Region, Row, Select, View};
use crate::parts::Parts;
use crate::stages::Stage;
use crate::types::{DType, EpPart, Outer, Placement, TensorType};

fn product_expr(dims: &[DimExpr]) -> DimExpr {
    dims.iter()
        .cloned()
        .reduce(|a, b| a * b)
        .unwrap_or(DimExpr::Const(1))
}

fn is_live(g: &Graph, id: NodeId) -> bool {
    g.nodes.iter().any(|n| n.args.contains(&id))
        || g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == id)
        || g.regions.iter().flat_map(|r| &r.outputs).any(|&o| o == id)
}

fn is_sum(node: &Node) -> bool {
    node.op == Op::Row(Row(vec![Stage::AllReduce])) && node.args.len() == 1
}

fn blocks_hoist(node: &Node) -> bool {
    let f = node.op.facts();
    if f.appends || f.state.is_some() {
        return true;
    }
    match &node.op {
        Op::Row(r) => r.0.iter().any(|s| {
            matches!(
                s,
                Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows
            )
        }),
        _ => false,
    }
}

fn redirect(g: &mut Graph, from: NodeId, to: NodeId) {
    let sub = |n: &mut NodeId| {
        if *n == from {
            *n = to;
        }
    };
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(sub);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| sub(&mut o.node));
    }
    for r in &mut g.regions {
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(sub);
    }
}

/// Queues `Attend` inputs, leaving shared `rel_proj` whole.
pub(super) fn attend_args(g: &Graph, node: &Node, pending: &mut Vec<NodeId>) -> bool {
    let Op::Attend(a) = &node.op else {
        return false;
    };
    let Some(rel_i) = a.rel_bias_arg() else {
        return false;
    };
    for (i, &arg) in node.args.iter().enumerate() {
        let rel = g.node(arg);
        if i == rel_i && rel.op == Op::Matmul && super::whole_weight(g, rel.args[1], 2) {
            pending.push(rel.args[0]);
        } else {
            pending.push(arg);
        }
    }
    true
}

/// Inserts `node` at `at` inside every region that contains `at`.
fn insert_before(g: &mut Graph, at: NodeId, node: Node) {
    let shift = |n: &mut NodeId| {
        if *n >= at {
            n.0 += 1;
        }
    };
    for n in &mut g.nodes[at.0 as usize..] {
        n.args.iter_mut().for_each(shift);
    }
    g.nodes.insert(at.0 as usize, node);
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| shift(&mut o.node));
    }
    for r in &mut g.regions {
        if at < r.start {
            r.start.0 += 1;
            r.end.0 += 1;
        } else if at < r.end {
            r.end.0 += 1;
        }
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

fn contains(r: &Region, id: NodeId) -> bool {
    r.start <= id && id < r.end
}

fn wire_safe(wire: Option<DType>) -> bool {
    wire == Some(DType::F32)
}

fn remove_dead(g: &mut Graph, dead: NodeId) {
    debug_assert!(!is_live(g, dead));
    g.nodes.remove(dead.0 as usize);
    let shift = |n: &mut NodeId| {
        if *n > dead {
            n.0 -= 1;
        }
    };
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(shift);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| shift(&mut o.node));
    }
    for r in &mut g.regions {
        shift(&mut r.start);
        shift(&mut r.end);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

/// Hoists `pb`'s backward cone in `[ar_a..=pb]` ahead of `ar_a`.
fn hoist_cone(
    g: &mut Graph,
    pa: NodeId,
    pb: NodeId,
    ar_a: NodeId,
    ar_b: NodeId,
) -> Option<[NodeId; 4]> {
    if pb < ar_a {
        return Some([pa, pb, ar_a, ar_b]);
    }
    let lo = ar_a.0 as usize;
    let hi = pb.0 as usize;
    let span = hi - lo + 1;
    let mut in_cone = vec![false; span];
    let mut stack = vec![pb];
    while let Some(cur) = stack.pop() {
        if cur < ar_a || cur > pb {
            continue;
        }
        let idx = cur.0 as usize - lo;
        if in_cone[idx] {
            continue;
        }
        if cur == ar_a || blocks_hoist(g.node(cur)) {
            return None;
        }
        in_cone[idx] = true;
        for &arg in &g.node(cur).args {
            if arg >= ar_a && arg <= pb {
                stack.push(arg);
            }
        }
    }
    let mut order = Vec::with_capacity(span);
    for (i, &yes) in in_cone.iter().enumerate() {
        if yes {
            order.push(lo + i);
        }
    }
    for (i, &yes) in in_cone.iter().enumerate() {
        if !yes {
            order.push(lo + i);
        }
    }
    let mut remap = vec![0usize; span];
    for (new_off, &old_idx) in order.iter().enumerate() {
        remap[old_idx - lo] = lo + new_off;
    }
    let map_id = |id: NodeId| -> NodeId {
        let u = id.0 as usize;
        if u >= lo && u <= hi {
            NodeId(remap[u - lo] as u32)
        } else {
            id
        }
    };
    let moved: Vec<Node> = order.iter().map(|&idx| g.nodes[idx].clone()).collect();
    for (off, node) in moved.into_iter().enumerate() {
        g.nodes[lo + off] = node;
    }
    for n in &mut g.nodes {
        for a in &mut n.args {
            *a = map_id(*a);
        }
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            o.node = map_id(o.node);
        }
    }
    for r in &mut g.regions {
        for x in r.inputs.iter_mut().chain(&mut r.outputs) {
            *x = map_id(*x);
        }
    }
    Some([map_id(pa), map_id(pb), map_id(ar_a), map_id(ar_b)])
}

/// Coalesces two independent MoE `AllReduce` sums on two ranks.
pub(super) fn coalesce_moe_sums(g: &Graph, ranks: usize) -> Graph {
    if ranks != 2 {
        return g.clone();
    }
    let mut g = g.clone();
    for ri in 0..g.regions.len() {
        if g.regions[ri].kind != Composite::Moe {
            continue;
        }
        let (r_start, r_end) = (g.regions[ri].start, g.regions[ri].end);
        let sums: Vec<NodeId> = (r_start.0..r_end.0)
            .map(NodeId)
            .filter(|&id| is_sum(g.node(id)) && is_live(&g, id))
            .collect();
        if sums.len() != 2 {
            continue;
        }
        let [ar_a, ar_b] = [sums[0], sums[1]];
        let (pa, pb) = (g.node(ar_a).args[0], g.node(ar_b).args[0]);
        if pa == pb {
            continue;
        }
        let ta = g.node(pa).ty.clone();
        let tb = g.node(pb).ty.clone();
        let ar_numerics = g.node(ar_a).numerics;
        if ta.placement != Placement::Partial
            || tb.placement != Placement::Partial
            || ta.dtype != tb.dtype
            || ar_numerics != g.node(ar_b).numerics
            || !wire_safe(ar_numerics.and_then(|n| n.wire))
            || ta.rank() < 1
            || tb.rank() < 1
        {
            continue;
        }
        let lead = ta.rank().min(tb.rank()) - 1;
        if ta.shape.0[..lead] != tb.shape.0[..lead] {
            continue;
        }
        if g.regions
            .iter()
            .any(|reg| contains(reg, ar_a) != contains(reg, ar_b))
        {
            continue;
        }
        if pb >= ar_a
            && g.regions.iter().any(|reg| {
                (ar_a < reg.start && reg.start <= pb) || (ar_a < reg.end && reg.end <= pb)
            })
        {
            continue;
        }
        let Some([pa, pb, mut ar_a, mut ar_b]) = hoist_cone(&mut g, pa, pb, ar_a, ar_b) else {
            continue;
        };
        let ar_numerics = g.node(ar_a).numerics;
        let wa = product_expr(&ta.shape.0[lead..]);
        let wb = product_expr(&tb.shape.0[lead..]);
        let mut cursor = ar_a;
        let mut emit = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType, numerics| {
            let id = cursor;
            insert_before(
                g,
                id,
                Node {
                    op,
                    args,
                    ty,
                    numerics,
                },
            );
            cursor.0 += 1;
            ar_a.0 += 1;
            ar_b.0 += 1;
            id
        };

        let pa_flat = if ta.rank() > lead + 1 {
            let mut ty = ta.clone();
            let mut s = ta.shape.0[..lead].to_vec();
            s.push(wa.clone());
            ty.shape = Shape(s);
            let op = Op::View(View::Reshape(ty.shape.clone()));
            emit(&mut g, op, vec![pa], ty, None)
        } else {
            pa
        };
        let pb_flat = if tb.rank() > lead + 1 {
            let mut ty = tb.clone();
            let mut s = tb.shape.0[..lead].to_vec();
            s.push(wb.clone());
            ty.shape = Shape(s);
            let op = Op::View(View::Reshape(ty.shape.clone()));
            emit(&mut g, op, vec![pb], ty, None)
        } else {
            pb
        };

        let mut cat_ty = ta.clone();
        let mut cat_s = ta.shape.0[..lead].to_vec();
        cat_s.push(wa.clone() + wb.clone());
        cat_ty.shape = Shape(cat_s);
        let joined = emit(
            &mut g,
            Op::View(View::Concat),
            vec![pa_flat, pb_flat],
            cat_ty.clone(),
            None,
        );

        let mut sum_ty = cat_ty;
        sum_ty.placement = Placement::Replicated;
        let summed = emit(
            &mut g,
            Op::Row(Row(vec![Stage::AllReduce])),
            vec![joined],
            sum_ty,
            ar_numerics,
        );

        let mut slice_a_ty = ta.clone();
        slice_a_ty.placement = Placement::Replicated;
        let mut sa_s = ta.shape.0[..lead].to_vec();
        sa_s.push(wa.clone());
        slice_a_ty.shape = Shape(sa_s);
        let a_slice = emit(
            &mut g,
            Op::View(View::Slice {
                axis: lead as u32,
                start: DimExpr::Const(0),
                len: wa.clone(),
            }),
            vec![summed],
            slice_a_ty,
            None,
        );
        let a_out = if ta.rank() > lead + 1 {
            let mut ty = ta.clone();
            ty.placement = Placement::Replicated;
            let op = Op::View(View::Reshape(ta.shape.clone()));
            emit(&mut g, op, vec![a_slice], ty, None)
        } else {
            a_slice
        };

        let mut slice_b_ty = tb.clone();
        slice_b_ty.placement = Placement::Replicated;
        let mut sb_s = tb.shape.0[..lead].to_vec();
        sb_s.push(wb.clone());
        slice_b_ty.shape = Shape(sb_s);
        let b_slice = emit(
            &mut g,
            Op::View(View::Slice {
                axis: lead as u32,
                start: wa,
                len: wb,
            }),
            vec![summed],
            slice_b_ty,
            None,
        );
        let b_out = if tb.rank() > lead + 1 {
            let mut ty = tb.clone();
            ty.placement = Placement::Replicated;
            let op = Op::View(View::Reshape(tb.shape.clone()));
            emit(&mut g, op, vec![b_slice], ty, None)
        } else {
            b_slice
        };

        redirect(&mut g, ar_a, a_out);
        redirect(&mut g, ar_b, b_out);
        remove_dead(&mut g, ar_b);
        remove_dead(&mut g, ar_a);
        for r in 0..g.regions.len() {
            let (s, e) = (g.regions[r].start, g.regions[r].end);
            g.regions[r].inputs = g.reads(s, e);
        }
    }
    g
}

/// Strips identity reshapes from a routing-id node.
pub(super) fn canon_ids(g: &Graph, mut id: NodeId) -> NodeId {
    while let Op::View(View::Reshape(_)) = &g.node(id).op {
        let a = g.node(id).args[0];
        let (src, dst) = (&g.node(a).ty.shape.0, &g.node(id).ty.shape.0);
        if src.len() != dst.len()
            || !(0..src.len()).all(|k| same(&g.dims, &src[k], &dst[k]).unwrap_or(false))
        {
            break;
        }
        id = a;
    }
    id
}

/// Upper bound of `e` using checked arithmetic.
pub(super) fn checked_max_dim(dims: &[Dim], e: &DimExpr) -> Option<u64> {
    match e {
        DimExpr::Const(c) => Some(*c),
        DimExpr::Dim(name) => dims.iter().find(|d| d.name == *name).map(|d| d.size.max()),
        DimExpr::Add(a, b) => checked_max_dim(dims, a)?.checked_add(checked_max_dim(dims, b)?),
        DimExpr::Mul(a, b) => checked_max_dim(dims, a)?.checked_mul(checked_max_dim(dims, b)?),
    }
}

/// Validates an overlap-placed weight against `fit`.
pub(super) fn overlap_misfit(g: &Graph, n: &Node, extra: u32, fit: &Fit) -> Option<String> {
    let shape = &n.ty.shape;
    let whole = poly(&g.dims, &shape.0[0]).ok()?.as_const()? as usize;
    let ranks = fit.parts.ranks();
    let bad = || {
        format!(
            "overlap extra {extra} does not fit {whole} over {:?}",
            fit.parts.0
        )
    };
    if ranks < 2 {
        return Some(bad());
    }
    let wins: Option<Vec<_>> = (0..ranks)
        .map(|r| fit.parts.overlap_part(whole, extra, r))
        .collect();
    let Some(wins) = wins else { return Some(bad()) };
    let Op::Weight(w) = n.op else { return None };
    let sizes = shape
        .0
        .iter()
        .map(|d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize))
        .collect::<Option<Vec<_>>>()?;
    for (first, count) in wins {
        if !(fit.shares)(w, &sizes, 0, first) || !(fit.shares)(w, &sizes, 0, count) {
            return Some(format!(
                "overlap axis 0 of {shape} slice ({first}, {count}) cuts its form's blocks"
            ));
        }
    }
    None
}

/// Whether `fit` accepts sharding rank-2 scale weight `w` with `place`.
pub(super) fn scale_fits(g: &Graph, w: u32, place: Placement, fit: &Fit) -> bool {
    let Placement::Overlap { extra } = place else {
        return true;
    };
    let Some(sizes) = g.weights[w as usize]
        .ty
        .shape
        .0
        .iter()
        .map(|d| poly(&g.dims, d).ok()?.as_const().map(|v| v as usize))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    fit.parts.ranks() >= 2
        && (0..fit.parts.ranks()).all(|r| {
            fit.parts
                .overlap_part(sizes[0], extra, r)
                .is_some_and(|(f, c)| {
                    (f == 0 || (fit.shares)(w, &sizes, 0, f)) && (fit.shares)(w, &sizes, 0, c)
                })
        })
}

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
    let shape = &n.ty.shape;
    let whole = poly(&g.dims, &shape.0[0]).ok()?.as_const()? as usize;
    let (ep, _, _) = fit.parts.group(tp, 0)?;
    let ep_parts = Parts::even(ep);
    let bad = || {
        format!(
            "group overlap extra {extra} does not fit {whole} over {:?}",
            fit.parts.0
        )
    };
    if ep < 2 {
        return Some(bad());
    }
    let wins: Option<Vec<_>> = (0..ep)
        .map(|r| ep_parts.overlap_part(whole, extra, r))
        .collect();
    let Some(wins) = wins else { return Some(bad()) };
    let Op::Weight(w) = n.op else { return None };
    let sizes = shape
        .0
        .iter()
        .map(|d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize))
        .collect::<Option<Vec<_>>>()?;
    for (first, count) in wins {
        if !(fit.shares)(w, &sizes, 0, first) || !(fit.shares)(w, &sizes, 0, count) {
            return Some(format!(
                "group overlap axis 0 of {shape} slice ({first}, {count}) cuts its form's blocks"
            ));
        }
    }
    None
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
    let mut ep_seen = vec![false; g.nodes.len()];
    while let Some(n) = ep_roots.pop() {
        if std::mem::replace(&mut ep_seen[n.0 as usize], true) {
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            let wi = w as usize;
            let unsplit = g.weights[wi].ty.placement == Placement::Replicated
                && !updates.iter().any(|&(u, _)| u == wi);
            if same_ids(n) {
                if unsplit
                    && same_axis0(g, w, down_w)
                    && only_gathers(g, w, same_ids)
                    && fits_group_overlap(g, w, tp, extra, fit)
                {
                    updates.push((
                        wi,
                        Placement::GroupEp {
                            tp,
                            kind: EpPart::Overlap { extra },
                        },
                    ));
                }
                gathers.push(n);
            }
            continue;
        }
        let node = g.node(n);
        if !matches!(
            node.op,
            Op::Matmul | Op::Mix(_) | Op::Select(Select::Gather)
        ) {
            ep_roots.extend(node.args.iter().copied());
        }
    }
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
