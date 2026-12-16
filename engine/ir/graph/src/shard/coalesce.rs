//! Coalesces two independent MoE `AllReduce` sums into one.

use super::Fit;
use crate::dims::{Dim, DimExpr, Shape};
use crate::infer::{poly, same};
use crate::node::{Composite, Graph, Node, NodeId, Op, Region, Row, View};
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

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn is_gather(node: &Node) -> bool {
    node.op == Op::Row(Row(vec![Stage::AllGather])) && node.args.len() == 1
}

/// Sole-use column-split weight feeding `id` through optional activation.
fn split_gather_weight(g: &Graph, id: NodeId) -> Option<(usize, Vec<usize>)> {
    let mm = match &g.node(id).op {
        Op::Matmul => id,
        Op::Row(r) if matches!(r.0.as_slice(), [Stage::Act(_)]) && g.node(id).args.len() == 1 => {
            let src = g.node(id).args[0];
            if g.node(src).op == Op::Matmul {
                src
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let w_node = g.node(mm).args[1];
    let Op::Weight(wi) = g.node(w_node).op else {
        return None;
    };
    let w = &g.weights[wi as usize];
    if !matches!(w.ty.placement, Placement::Split { axis: 0, .. }) || w.ty.rank() != 2 {
        return None;
    }
    let uses = g
        .nodes
        .iter()
        .filter(|n| n.args.iter().any(|&a| g.node(a).op == Op::Weight(wi)))
        .count();
    let exported = g
        .entries
        .iter()
        .flat_map(|e| &e.outputs)
        .any(|o| g.node(o.node).op == Op::Weight(wi));
    if uses != 1 || exported {
        return None;
    }
    let sizes =
        w.ty.shape
            .0
            .iter()
            .map(|d| poly(&g.dims, d).ok()?.as_const().map(|v| v as usize))
            .collect::<Option<Vec<_>>>()?;
    Some((wi as usize, sizes))
}

/// Finds a shared split-group count for `(pa, pb)`.
#[allow(clippy::too_many_arguments)]
fn pick_gather_groups(
    g: &Graph,
    fit: &Fit,
    pa: NodeId,
    pb: NodeId,
    wa: usize,
    wb: usize,
    ga: u32,
    gb: u32,
    g_dim: usize,
) -> Option<(u32, Option<(usize, usize)>)> {
    let (a_k, b_k) = (wa / g_dim, wb / g_dim);
    let matches_parts = |cg: u32| -> Option<Vec<usize>> {
        let cs = fit.parts.split_counts(g_dim, cg)?;
        if cs.contains(&0) {
            return None;
        }
        let ca = fit.parts.split_counts(wa, cg)?;
        let cb = fit.parts.split_counts(wb, cg)?;
        let ok = cs
            .iter()
            .zip(&ca)
            .zip(&cb)
            .all(|((&c, &a), &b)| a == c * a_k && b == c * b_k);
        ok.then_some(cs)
    };
    if ga == gb && matches_parts(ga).is_some() {
        return Some((ga, None));
    }
    let (w_a, sa) = split_gather_weight(g, pa)?;
    let (w_b, sb) = split_gather_weight(g, pb)?;
    if w_a == w_b {
        return None;
    }
    let mut cands = vec![0u32, ga, gb];
    if g_dim.is_multiple_of(32) {
        let g32 = g_dim / 32;
        if g32 >= fit.parts.ranks() && g32 <= u32::MAX as usize {
            cands.push(g32 as u32);
        }
    }
    let mut tried = Vec::new();
    for cg in cands {
        if tried.contains(&cg) {
            continue;
        }
        tried.push(cg);
        let Some(cs) = matches_parts(cg) else {
            continue;
        };
        let min_part = super::summed_k::MIN_GATHER_PART;
        let ok = cs.iter().all(|&c| {
            let (ca, cb) = (c * a_k, c * b_k);
            ca >= min_part
                && cb >= min_part
                && (fit.shares)(w_a as u32, &sa, 0, ca)
                && (fit.shares)(w_b as u32, &sb, 0, cb)
        });
        if ok {
            return Some((cg, Some((w_a, w_b))));
        }
    }
    None
}

fn is_exported_gather(g: &Graph, id: NodeId) -> bool {
    g.entries.iter().any(|e| {
        e.outputs.iter().any(|o| {
            let mut cur = o.node;
            loop {
                if cur == id {
                    return true;
                }
                if matches!(g.node(cur).op, Op::View(View::Reshape(_))) {
                    cur = g.node(cur).args[0];
                } else {
                    return false;
                }
            }
        })
    })
}

/// Coalesces sibling `AllGather` pairs sharing leading dims and region membership.
pub(super) fn coalesce_gathers(out: &mut Graph, fit: &Fit) {
    if fit.parts.ranks() <= 1 {
        return;
    }
    let mut i = 0usize;
    while i < out.nodes.len() {
        let ag_a = NodeId(i as u32);
        i += 1;
        if !is_gather(out.node(ag_a)) || !is_live(out, ag_a) || is_exported_gather(out, ag_a) {
            continue;
        }
        let pa = out.node(ag_a).args[0];
        let ta = out.node(pa).ty.clone();
        if ta.rank() < 2 || !ta.dtype.is_float() {
            continue;
        }
        let lead = ta.rank() - 1;
        let Placement::Split {
            axis: ax_a,
            groups: ga,
        } = ta.placement
        else {
            continue;
        };
        if ax_a as usize != lead {
            continue;
        }
        let Some(wa) = poly(&out.dims, &ta.shape.0[lead])
            .ok()
            .and_then(|p| p.as_const())
            .map(|v| v as usize)
        else {
            continue;
        };
        let ag_numerics = out.node(ag_a).numerics;
        for j in (ag_a.0 as usize + 1)..out.nodes.len() {
            let ag_b = NodeId(j as u32);
            if !is_gather(out.node(ag_b)) || !is_live(out, ag_b) || is_exported_gather(out, ag_b) {
                continue;
            }
            if out
                .regions
                .iter()
                .any(|reg| contains(reg, ag_a) != contains(reg, ag_b))
            {
                continue;
            }
            let pb = out.node(ag_b).args[0];
            if pb == pa {
                continue;
            }
            let tb = out.node(pb).ty.clone();
            let Placement::Split {
                axis: ax_b,
                groups: gb,
            } = tb.placement
            else {
                continue;
            };
            if ax_b as usize != lead
                || tb.rank() != ta.rank()
                || tb.dtype != ta.dtype
                || tb.shape.0[..lead] != ta.shape.0[..lead]
                || out.node(ag_b).numerics != ag_numerics
            {
                continue;
            }
            let Some(wb) = poly(&out.dims, &tb.shape.0[lead])
                .ok()
                .and_then(|p| p.as_const())
                .map(|v| v as usize)
            else {
                continue;
            };
            let g_dim = gcd_usize(wa, wb);
            let (a_k, b_k) = (wa / g_dim, wb / g_dim);
            if g_dim < fit.parts.ranks() || a_k + b_k > 32 {
                continue;
            }
            if pb >= ag_a
                && out.regions.iter().any(|reg| {
                    (ag_a < reg.start && reg.start <= pb) || (ag_a < reg.end && reg.end <= pb)
                })
            {
                continue;
            }
            let Some((cg, re_place)) = pick_gather_groups(out, fit, pa, pb, wa, wb, ga, gb, g_dim)
            else {
                continue;
            };
            let mut tried = out.clone();
            if let Some((w_a, w_b)) = re_place {
                let p = Placement::Split {
                    axis: 0,
                    groups: cg,
                };
                tried.weights[w_a].ty.placement = p;
                tried.weights[w_b].ty.placement = p;
            }
            let Some([pa, pb, mut ag_a, mut ag_b]) = hoist_cone(&mut tried, pa, pb, ag_a, ag_b)
            else {
                continue;
            };
            let mut cursor = ag_a;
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
                ag_a.0 += 1;
                ag_b.0 += 1;
                id
            };
            let split_lead = Placement::Split {
                axis: lead as u32,
                groups: cg,
            };
            let split_last = Placement::Split {
                axis: (lead + 1) as u32,
                groups: cg,
            };
            let shape3 = |d0: usize, d1: usize| {
                let mut s = ta.shape.0[..lead].to_vec();
                s.push(DimExpr::Const(d0 as u64));
                s.push(DimExpr::Const(d1 as u64));
                Shape(s)
            };
            let perm: Vec<u32> = (0..lead as u32)
                .chain([lead as u32 + 1, lead as u32])
                .collect();
            let a_3_sh = shape3(g_dim, a_k);
            let a_3 = emit(
                &mut tried,
                Op::View(View::Reshape(a_3_sh.clone())),
                vec![pa],
                TensorType {
                    shape: a_3_sh,
                    dtype: ta.dtype,
                    placement: split_lead,
                },
                None,
            );
            let b_3_sh = shape3(g_dim, b_k);
            let b_3 = emit(
                &mut tried,
                Op::View(View::Reshape(b_3_sh.clone())),
                vec![pb],
                TensorType {
                    shape: b_3_sh,
                    dtype: tb.dtype,
                    placement: split_lead,
                },
                None,
            );
            let both_3 = emit(
                &mut tried,
                Op::View(View::Concat),
                vec![a_3, b_3],
                TensorType {
                    shape: shape3(g_dim, a_k + b_k),
                    dtype: ta.dtype,
                    placement: split_lead,
                },
                None,
            );
            let both_sh = shape3(a_k + b_k, g_dim);
            let both = emit(
                &mut tried,
                Op::View(View::Permute(perm.clone())),
                vec![both_3],
                TensorType {
                    shape: both_sh.clone(),
                    dtype: ta.dtype,
                    placement: split_last,
                },
                None,
            );
            let gathered = emit(
                &mut tried,
                Op::Row(Row(vec![Stage::AllGather])),
                vec![both],
                TensorType {
                    shape: both_sh,
                    dtype: ta.dtype,
                    placement: Placement::Replicated,
                },
                ag_numerics,
            );
            let mut unpack = |start: usize, k: usize, full: &Shape| {
                let sl_sh = shape3(k, g_dim);
                let sl = emit(
                    &mut tried,
                    Op::View(View::Slice {
                        axis: lead as u32,
                        start: DimExpr::Const(start as u64),
                        len: DimExpr::Const(k as u64),
                    }),
                    vec![gathered],
                    TensorType {
                        shape: sl_sh,
                        dtype: ta.dtype,
                        placement: Placement::Replicated,
                    },
                    None,
                );
                let flat_src = if k > 1 {
                    emit(
                        &mut tried,
                        Op::View(View::Permute(perm.clone())),
                        vec![sl],
                        TensorType {
                            shape: shape3(g_dim, k),
                            dtype: ta.dtype,
                            placement: Placement::Replicated,
                        },
                        None,
                    )
                } else {
                    sl
                };
                emit(
                    &mut tried,
                    Op::View(View::Reshape(full.clone())),
                    vec![flat_src],
                    TensorType {
                        shape: full.clone(),
                        dtype: ta.dtype,
                        placement: Placement::Replicated,
                    },
                    None,
                )
            };
            let a_out = unpack(0, a_k, &ta.shape);
            let b_out = unpack(a_k, b_k, &tb.shape);
            redirect(&mut tried, ag_a, a_out);
            redirect(&mut tried, ag_b, b_out);
            remove_dead(&mut tried, ag_b);
            remove_dead(&mut tried, ag_a);
            for r in 0..tried.regions.len() {
                let (s, e) = (tried.regions[r].start, tried.regions[r].end);
                tried.regions[r].inputs = tried.reads(s, e);
            }
            if let Ok(typed) = super::retype(&tried)
                && crate::verify::check_routes(&typed).is_ok()
                && super::misfit(&typed, fit).is_none()
            {
                *out = typed;
                break;
            }
        }
    }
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
