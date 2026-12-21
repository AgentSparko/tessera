//! Sibling AllGather coalescing pass.

use super::Fit;
use super::coalesce::{contains, hoist_cone, insert_before, is_live, redirect, remove_dead};
use tessera_graph::{
    DimExpr, Graph, Node, NodeId, Op, Placement, Row, Shape, Stage, TensorType, View, poly,
};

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
                && tessera_graph::check_routes(&typed).is_ok()
                && super::misfit(&typed, fit).is_none()
            {
                *out = typed;
                break;
            }
        }
    }
}
