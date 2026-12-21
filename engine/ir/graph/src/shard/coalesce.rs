//! Coalesces two independent MoE `AllReduce` sums into one.

use super::summed_k::is_boundary;
use super::{Fit, Whole, adopt, insert_sum, overlay_weight, whole_weight};
use crate::dims::{Dim, DimExpr, Shape};
use crate::infer::{poly, same};
use crate::node::{Composite, Graph, Node, NodeId, Op, Region, Role, Row, Select, View};
use crate::numerics::{Numerics, Order};
use crate::stages::Stage;
use crate::types::{DType, Placement, TensorType};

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

/// Queues `Attend` inputs, keeping shared KV, picks, and `rel_proj` whole.
pub(super) fn attend_args(g: &Graph, node: &Node, pending: &mut Vec<NodeId>) -> bool {
    let Op::Attend(a) = &node.op else {
        return false;
    };
    let (rel_i, pick_i) = (a.rel_bias_arg(), a.ids_arg());
    let kv_axis = if a.packed() { 1 } else { 2 };
    let shared_kv = node
        .args
        .get(1)
        .and_then(|&k| g.node(k).ty.shape.0.get(kv_axis))
        .and_then(|d| crate::infer::poly(&g.dims, d).ok())
        .and_then(|p| p.as_const())
        == Some(1);
    if rel_i.is_none() && pick_i.is_none() && !shared_kv {
        return false;
    }
    for (i, &arg) in node.args.iter().enumerate() {
        if Some(i) == pick_i || (shared_kv && matches!(i, 1 | 2)) {
            continue;
        }
        let rel = g.node(arg);
        if Some(i) == rel_i && rel.op == Op::Matmul && super::whole_weight(g, rel.args[1], 2) {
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

fn valid_inputs(g: &Graph) -> bool {
    let n = g.nodes.len();
    g.nodes
        .iter()
        .enumerate()
        .all(|(i, node)| node.args.iter().all(|a| (a.0 as usize) < i))
        && g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .all(|o| (o.node.0 as usize) < n)
        && g.regions.iter().all(|r| {
            r.start < r.end
                && (r.end.0 as usize) <= n
                && r.inputs
                    .iter()
                    .chain(&r.outputs)
                    .all(|x| (x.0 as usize) < n)
        })
}

fn output_roled(g: &Graph) -> Vec<bool> {
    let mut roled = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        if matches!(o.role, Role::Calib(_)) {
            continue;
        }
        let mut id = o.node.0 as usize;
        loop {
            roled[id] = true;
            let next = match &g.nodes[id].op {
                Op::View(View::Reshape(_)) => g.nodes[id].args.first(),
                Op::Row(r) if r.0.as_slice() == [Stage::AllGather] => g.nodes[id].args.first(),
                _ => None,
            };
            match next {
                Some(&arg) => id = arg.0 as usize,
                None => break,
            }
        }
    }
    roled
}

fn entry_needed(g: &Graph) -> Vec<Vec<bool>> {
    g.entries
        .iter()
        .map(|e| {
            let mut needed = vec![false; g.nodes.len()];
            let mut stack: Vec<NodeId> = e.outputs.iter().map(|o| o.node).collect();
            while let Some(id) = stack.pop() {
                let i = id.0 as usize;
                if needed[i] {
                    continue;
                }
                needed[i] = true;
                stack.extend(g.nodes[i].args.iter().copied());
            }
            needed
        })
        .collect()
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
    for reg in &g.regions {
        if reg.end <= ar_a || reg.start > pb {
            continue;
        }
        if reg.start <= ar_a && reg.end.0 > pb.0 {
            if reg.named.is_some() {
                return None;
            }
            continue;
        }
        if ar_a < reg.start && reg.end.0 <= pb.0 + 1 && reg.start < reg.end {
            let side = in_cone[reg.start.0 as usize - lo];
            if !(reg.start.0..reg.end.0).all(|u| in_cone[u as usize - lo] == side) {
                return None;
            }
            continue;
        }
        return None;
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
        let contained = ar_a < r.start && r.start < r.end && r.end.0 <= pb.0 + 1;
        for x in r.inputs.iter_mut().chain(&mut r.outputs) {
            *x = map_id(*x);
        }
        if contained {
            r.start = map_id(r.start);
            r.end = NodeId(map_id(NodeId(r.end.0 - 1)).0 + 1);
        }
    }
    Some([map_id(pa), map_id(pb), map_id(ar_a), map_id(ar_b)])
}

/// Coalesces two independent MoE `AllReduce` sums across ranks.
pub(super) fn coalesce_moe_sums(g: &Graph, ranks: usize) -> Option<Graph> {
    if ranks < 2 || !valid_inputs(g) {
        return None;
    }
    let mut g = g.clone();
    let mut changed = false;
    for ri in 0..g.regions.len() {
        if g.nodes.len() > u32::MAX as usize - 16 {
            break;
        }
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
        let roled = output_roled(&g);
        let needed = entry_needed(&g);
        if roled[ar_a.0 as usize]
            || roled[ar_b.0 as usize]
            || needed
                .iter()
                .any(|n| n[ar_a.0 as usize] != n[ar_b.0 as usize])
            || (!g.entries.is_empty() && !needed.iter().any(|n| n[ar_a.0 as usize]))
        {
            continue;
        }
        if g.regions.iter().any(|reg| {
            contains(reg, ar_a) != contains(reg, ar_b)
                || (reg.named.is_some() && contains(reg, ar_a))
        }) {
            continue;
        }
        let has_subregion = pb >= ar_a
            && g.regions.iter().any(|reg| {
                (ar_a < reg.start && reg.start <= pb) || (ar_a < reg.end && reg.end <= pb)
            });
        if has_subregion && ranks > 2 && ar_numerics.is_none_or(|n| n.order == Order::Fixed) {
            continue;
        }
        let wa = product_expr(&ta.shape.0[lead..]);
        let wb = product_expr(&tb.shape.0[lead..]);
        let cat_max = (|| {
            let lead_max = ta.shape.0[..lead]
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(checked_max_dim(&g.dims, d)?))?;
            let tail =
                checked_max_dim(&g.dims, &wa)?.checked_add(checked_max_dim(&g.dims, &wb)?)?;
            lead_max.checked_mul(tail)
        })();
        if cat_max.is_none_or(|n| n > u32::MAX as u64) {
            continue;
        }
        let Some([pa, pb, mut ar_a, mut ar_b]) = hoist_cone(&mut g, pa, pb, ar_a, ar_b) else {
            continue;
        };
        let ar_numerics = g.node(ar_a).numerics;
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
        changed = true;
    }
    changed.then_some(g)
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

/// Keeps the node after `id` outside regions ending there.
pub(super) fn leave_region(g: &mut Graph, id: NodeId, named_only: bool) {
    let (new, end) = (NodeId(id.0 + 1), NodeId(id.0 + 2));
    let can = |r: &crate::node::Region| {
        r.end == end
            && if named_only {
                r.named.is_some() && r.outputs.contains(&new)
            } else {
                r.outputs == [new]
            }
    };
    let stuck: Vec<_> = g
        .regions
        .iter()
        .filter(|r| r.end == end && !can(r))
        .map(|r| r.start)
        .collect();
    for r in &mut g.regions {
        if can(r) && !stuck.iter().any(|&s| r.start <= s) {
            r.outputs
                .iter_mut()
                .filter(|o| **o == new)
                .for_each(|o| *o = id);
            r.end = new;
        }
    }
}

/// Gather target: returned matmul or sole `Allow` user.
pub(super) fn gather_target(g: &Graph, id: NodeId) -> Option<NodeId> {
    let ret = |n| {
        g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == n)
    };
    if ret(id) {
        return Some(id);
    }
    let mut users = (id.0 as usize + 1..g.nodes.len()).filter(|&j| g.nodes[j].args.contains(&id));
    let only = NodeId(users.next().filter(|_| users.next().is_none())? as u32);
    let n = g.node(only);
    let ok = matches!(&n.op, Op::Row(r) if r.0 == [Stage::Allow]) && n.args[0] == id && ret(only);
    ok.then_some(only)
}

/// Replaces full-vocab `TopK(1)(AllGather(Split(1)))` with per-rank argmax gather.
pub(super) fn shard_argmax(out: &mut Graph, fit: &Fit) {
    let mut start = 0usize;
    while let Some(next) = shard_argmax_from(out, fit, start) {
        start = next;
    }
}

fn shard_argmax_from(out: &mut Graph, fit: &Fit, start: usize) -> Option<usize> {
    let nr = fit.parts.ranks() as u64;
    if nr <= 1
        || fit.parts.0.windows(2).any(|w| w[0] != w[1])
        || fit.parts.counts(nr as usize) != Some(vec![1; nr as usize])
    {
        return None;
    }
    let gather_op = Op::Row(Row(vec![Stage::AllGather]));
    let val = |d: &DimExpr| d.value(&out.dims, &|_| None);
    let mut found = None;
    for (i, n) in out.nodes.iter().enumerate().skip(start) {
        let (Op::Select(Select::TopK { k }), [gather_id]) = (&n.op, &n.args[..]) else {
            continue;
        };
        let gnode = out.node(*gather_id);
        let Some(local_id) = (gnode.op == gather_op).then(|| gnode.args[0]) else {
            continue;
        };
        let lnode = out.node(local_id);
        let (Placement::Split { axis: 1, groups }, 2) = (lnode.ty.placement, lnode.ty.rank())
        else {
            continue;
        };
        let cands_id = NodeId(i as u32);
        let (Some(vocab), Some(1)) = (val(&lnode.ty.shape.0[1]), val(k)) else {
            continue;
        };
        let in_reg = out
            .regions
            .iter()
            .any(|r| r.start <= cands_id && r.end > cands_id);
        let bad = fit
            .parts
            .split_counts(vocab as usize, groups)
            .is_none_or(|c| c.contains(&0));
        let take = |u: &Node| u.op == Op::Select(Select::Take) && u.args == [*gather_id, cands_id];
        if vocab <= (1u64 << 24) && !in_reg && !bad && !out.nodes.iter().any(take) {
            found = Some((local_id, cands_id, lnode.ty.shape.0[0].clone(), vocab));
            break;
        }
    }
    let (local_id, cands_id, n_expr, vocab) = found?;
    let (mut tried, pos, mut built) = (out.clone(), cands_id.0 as usize, Vec::with_capacity(17));
    let dummy = TensorType::new(Vec::<DimExpr>::new(), DType::F32);
    let mut push = |op: Op, args: Vec<NodeId>, reduces: bool| -> NodeId {
        let id = NodeId((pos + built.len()) as u32);
        let numerics = reduces.then(Numerics::default);
        built.push(Node {
            op,
            args,
            ty: dummy.clone(),
            numerics,
        });
        id
    };
    let (rk, rs) = (DimExpr::Const(nr), |s| Op::View(View::Reshape(s)));
    let topk = |k| Op::Select(Select::TopK { k });
    let slice1 = |s: u64| {
        Op::View(View::Slice {
            axis: 1,
            start: s.into(),
            len: 1u64.into(),
        })
    };
    let pair_in = Shape(vec![n_expr.clone(), rk.clone(), DimExpr::Const(1)]);
    let flat = Shape(vec![n_expr, rk.clone()]);
    let local_idx = push(topk(rk), vec![local_id], false);
    let raw_val = push(Op::Select(Select::Take), vec![local_id, local_idx], false);
    let local_idx_f = push(Op::Cast(DType::F32), vec![local_idx], false);
    let pad = {
        use Stage::*;
        vec![
            Shift(-((vocab - 1) as f32)),
            Max(0.0),
            Scale(-1e30),
            Scale(1e10),
        ]
    };
    let mask = push(Op::Row(Row(pad)), vec![local_idx_f], false);
    let local_val = push(Op::Row(Row(vec![Stage::Add])), vec![raw_val, mask], false);
    let val_3 = push(rs(pair_in.clone()), vec![local_val], false);
    let idx_3 = push(rs(pair_in), vec![local_idx_f], false);
    let both_3 = push(Op::View(View::Concat), vec![val_3, idx_3], false);
    let both = push(Op::View(View::Permute(vec![0, 2, 1])), vec![both_3], false);
    let gathered = push(Op::Row(Row(vec![Stage::AllGather])), vec![both], true);
    let all_val_3 = push(slice1(0), vec![gathered], false);
    let all_val = push(rs(flat.clone()), vec![all_val_3], false);
    let all_idx_3 = push(slice1(1), vec![gathered], false);
    let all_idx_f = push(rs(flat), vec![all_idx_3], false);
    let pick = push(topk(1u64.into()), vec![all_val], false);
    let global_idx_f = push(Op::Select(Select::Take), vec![all_idx_f, pick], false);
    let global_cands = push(Op::Cast(DType::U32), vec![global_idx_f], false);
    let shift = built.len() as u32;
    let old_cands = NodeId(cands_id.0 + shift);
    let remap = |n: &mut NodeId| {
        if n.0 >= pos as u32 {
            n.0 += shift;
        }
        if *n == old_cands {
            *n = global_cands;
        }
    };
    tried.nodes.splice(pos..pos, built);
    for n in &mut tried.nodes[pos + shift as usize..] {
        n.args.iter_mut().for_each(remap);
    }
    for o in tried.entries.iter_mut().flat_map(|e| &mut e.outputs) {
        remap(&mut o.node);
    }
    for r in &mut tried.regions {
        if r.start <= local_id && local_id < r.end && !r.outputs.contains(&local_id) {
            r.outputs.push(local_id);
        }
        if r.start.0 >= pos as u32 {
            r.start.0 += shift;
        }
        if r.end.0 > pos as u32 {
            r.end.0 += shift;
        }
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(remap);
    }
    let next = if super::adopt(out, tried, fit, 0, None) {
        pos + shift as usize + 1
    } else {
        pos + 1
    };
    Some(next)
}

/// K-shard sliced weights read by matmul and axis-0 slice.
pub(super) fn shard_sliced_k(out: &mut Graph, fit: &Fit, whole: &mut Vec<Whole>) {
    if fit.parts.ranks() <= 1 {
        return;
    }
    for wi in 0..out.weights.len() as u32 {
        let wop = Op::Weight(wi);
        let all = || (0..out.nodes.len() as u32).map(NodeId);
        let mut ids = all().filter(|&n| out.node(n).op == wop);
        let Some(id) = ids.next() else { continue };
        let c = |d| Some(poly(&out.dims, d).ok()?.as_const()? as usize);
        let s = &out.weights[wi as usize].ty.shape.0;
        let elems = s.iter().try_fold(1usize, |p, d| p.checked_mul(c(d)?));
        let skip = !whole_weight(out, id, 2) || overlay_weight(out, id) || is_boundary(out, id);
        if skip || ids.any(|n| is_boundary(out, n)) || elems.is_none_or(|e| e < fit.min_gather) {
            continue;
        }
        let (mut slices, mut mms) = (Vec::new(), Vec::new());
        for n in all() {
            let (op, args) = (&out.node(n).op, &out.node(n).args);
            let is_w = |a: NodeId| out.node(a).op == wop;
            let is_sl = matches!(op, Op::View(View::Slice { axis: 0, .. }));
            if is_sl && args.first().is_some_and(|&a| is_w(a)) && !is_boundary(out, n) {
                slices.push(n);
            } else if args.iter().any(|&a| is_w(a) || slices.contains(&a)) {
                let r = |a: NodeId| is_w(a) || slices.contains(&a);
                let ok = matches!(args.as_slice(), [x, w] if *op == Op::Matmul
                    && out.node(*x).ty.placement == Placement::Replicated && !r(*x) && r(*w));
                if !ok {
                    mms.clear();
                    break;
                }
                mms.push(n);
            }
        }
        if mms.iter().any(|&m| slices.contains(&out.node(m).args[1])) {
            let mut tried = out.clone();
            tried.weights[wi as usize].ty.placement = Placement::split(1);
            for &mm in mms.iter().rev() {
                insert_sum(&mut tried, mm, Some(Numerics::pinned(DType::F32)));
                leave_region(&mut tried, mm, false);
            }
            adopt(out, tried, fit, 0, Some(whole));
        }
    }
    whole.retain(|w| out.weights[w.weight as usize].ty.placement == Placement::Replicated);
}
