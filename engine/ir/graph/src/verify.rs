//! Whole-graph checks: references, order and recorded types.

use crate::dims::{Dim, DimExpr, Poly, Size};
use crate::infer::{ErrorKind, TypeError, elements, front, infer, need, poly, same_shape};
use crate::json::VERSION;
use crate::node::{Graph, Node, NodeId, Op, Select, View};
use crate::numerics::{Numerics, sums_ranks};
use crate::regions;
use crate::types::{DType, EpPart, Outer, Placement, TensorType};
use std::fmt;

/// A failed check, with the node it concerns.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub struct VerifyError {
    pub node: Option<u32>,
    pub error: TypeError,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(n) => write!(f, "node {n}: {}", self.error),
            None => write!(f, "graph: {}", self.error),
        }
    }
}

/// Checks every node against the typing rules.
pub fn verify(g: &Graph) -> Result<(), VerifyError> {
    let top = |error| VerifyError { node: None, error };
    need(g.version == VERSION, ErrorKind::Reference, || {
        format!("format version {} (want {VERSION})", g.version)
    })
    .map_err(top)?;
    for (i, d) in g.dims.iter().enumerate() {
        need(
            !g.dims[..i].iter().any(|o| o.name == d.name),
            ErrorKind::Reference,
            || format!("dimension {:?} declared twice", d.name),
        )
        .map_err(top)?;
    }
    for w in &g.weights {
        let fixed = elements(&g.dims, &w.ty.shape)
            .map_err(top)?
            .as_const()
            .is_some();
        need(fixed, ErrorKind::Shape, || {
            format!("weight {:?} uses a bounded dimension", w.path)
        })
        .map_err(top)?;
    }
    if !g.kept.is_empty() {
        let owners = owners(g);
        check_kept(g, &owners).map_err(top)?;
    }
    let ports = g
        .entries
        .iter()
        .flat_map(|e| e.inputs.iter().map(|p| &p.ty));
    for ty in g.weights.iter().map(|w| &w.ty).chain(&g.kept).chain(ports) {
        declared(&g.dims, ty).map_err(top)?;
    }
    for w in &g.weights {
        need(
            !matches!(
                w.ty.placement,
                Placement::GroupEp {
                    kind: EpPart::Routed | EpPart::Partial,
                    ..
                }
            ),
            ErrorKind::Placement,
            || format!("weight {:?} has routed group-ep placement", w.path),
        )
        .map_err(top)?;
    }
    let non_weights = g.kept.iter().chain(
        g.entries
            .iter()
            .flat_map(|e| e.inputs.iter().map(|p| &p.ty)),
    );
    for ty in non_weights {
        need(
            !matches!(
                ty.placement,
                Placement::GroupEp { .. }
                    | Placement::Group {
                        outer: Outer::Split | Outer::Overlap { .. } | Outer::Routed,
                        ..
                    }
            ),
            ErrorKind::Placement,
            || "entry inputs and kept slots cannot use outer-EP placement".into(),
        )
        .map_err(top)?;
    }
    let mut args = Vec::with_capacity(8);
    let mut routes: Vec<Option<Route>> = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let at = |error| VerifyError {
            node: Some(i as u32),
            error,
        };
        args.clear();
        for a in &n.args {
            need((a.0 as usize) < i, ErrorKind::Reference, || {
                format!("argument {} is not an earlier node", a.0)
            })
            .map_err(at)?;
            args.push(&g.nodes[a.0 as usize].ty);
        }
        let ty = infer(g, &n.op, &args).map_err(at)?;
        elements(&g.dims, &ty.shape).map_err(at)?;
        elements(&g.dims, &n.ty.shape).map_err(at)?;
        agree(&g.dims, &ty, &n.ty).map_err(at)?;
        numerics(&n.op, n.numerics.as_ref()).map_err(at)?;
        routes.push(check_route(g, i, n, &routes).map_err(at)?);
    }
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        need(
            (o.node.0 as usize) < g.nodes.len(),
            ErrorKind::Reference,
            || format!("output names missing node {}", o.node.0),
        )
        .map_err(top)?;
    }
    regions::check(g).map_err(top)
}

/// The entry whose inputs each node reads, if any.
fn owners(g: &Graph) -> Vec<Option<u32>> {
    let mut out: Vec<Option<u32>> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let own = match n.op {
            Op::Input { entry, .. } => Some(entry),
            _ => n
                .args
                .iter()
                .find_map(|a| out.get(a.0 as usize).copied().flatten()),
        };
        out.push(own);
    }
    out
}

type AppendKey = (Option<u32>, Option<NodeId>, Option<NodeId>);

#[derive(Clone, Default)]
struct KeptUse {
    first_append: Option<AppendKey>,
    more_appends: Vec<AppendKey>,
    first_state: Option<Option<u32>>,
    more_states: Vec<Option<u32>>,
    compact_owners: Vec<Option<u32>>,
    dup_append: bool,
    dup_state: bool,
}

fn record_key<T: Copy + PartialEq>(
    first: &mut Option<T>,
    more: &mut Vec<T>,
    dup: &mut bool,
    key: T,
) {
    match *first {
        None => *first = Some(key),
        Some(prev) if prev == key || more.contains(&key) => *dup = true,
        Some(_) => more.push(key),
    }
}

/// Checks all kept slots in one pass over nodes.
fn check_kept(g: &Graph, owners: &[Option<u32>]) -> Result<(), TypeError> {
    let mut uses = vec![KeptUse::default(); g.kept.len()];
    for (n, own) in g.nodes.iter().zip(owners) {
        if let Op::Append(idx) = n.op {
            if let Some(u) = uses.get_mut(idx as usize) {
                let key = (*own, n.args.get(1).copied(), n.args.get(2).copied());
                record_key(
                    &mut u.first_append,
                    &mut u.more_appends,
                    &mut u.dup_append,
                    key,
                );
            }
        } else if let Op::CacheComp(c) = n.op {
            if let Some(u) = uses.get_mut(c.kept as usize) {
                let key = (*own, n.args.get(1).copied(), n.args.get(2).copied());
                record_key(
                    &mut u.first_append,
                    &mut u.more_appends,
                    &mut u.dup_append,
                    key,
                );
            }
        } else if let Op::GroupIndex(gi) = n.op {
            if let Some(idx) = gi.group_cache
                && let Some(u) = uses.get_mut(idx as usize)
            {
                let key = (*own, n.args.get(6).copied(), n.args.get(7).copied());
                record_key(
                    &mut u.first_append,
                    &mut u.more_appends,
                    &mut u.dup_append,
                    key,
                );
            }
            if let Some(idx) = gi.raw_state
                && let Some(u) = uses.get_mut(idx as usize)
            {
                record_key(
                    &mut u.first_state,
                    &mut u.more_states,
                    &mut u.dup_state,
                    *own,
                );
            }
        } else if let Op::Qsa(qsa) = n.op {
            if let Some(idx) = qsa.block_cache
                && let Some(u) = uses.get_mut(idx as usize)
            {
                let key = (*own, n.args.get(3).copied(), n.args.get(4).copied());
                record_key(
                    &mut u.first_append,
                    &mut u.more_appends,
                    &mut u.dup_append,
                    key,
                );
            }
        } else if let Op::Compact(idx) = n.op {
            if let Some(u) = uses.get_mut(idx as usize) {
                u.compact_owners.push(*own);
            }
        } else if let Some(idx) = n.op.facts().state
            && let Some(u) = uses.get_mut(idx as usize)
        {
            record_key(
                &mut u.first_state,
                &mut u.more_states,
                &mut u.dup_state,
                *own,
            );
        }
    }
    for (i, (k, u)) in g.kept.iter().zip(&uses).enumerate() {
        need(!u.dup_append, ErrorKind::Reference, || {
            format!("kept rows {i} are appended to twice")
        })?;
        need(!u.dup_state, ErrorKind::Reference, || {
            format!("kept state {i} is updated twice")
        })?;
        let compacted = !u.compact_owners.is_empty();
        need(
            (u.first_append.is_none() && !compacted) || u.first_state.is_none(),
            ErrorKind::Reference,
            || format!("kept {i} mixes appends and state"),
        )?;
        let same_entry = u.compact_owners.iter().any(|c| {
            u.first_append.is_some_and(|a| a.0 == *c) || u.more_appends.iter().any(|a| a.0 == *c)
        });
        need(!same_entry, ErrorKind::Reference, || {
            format!("kept rows {i} cannot be appended and compacted in one entry")
        })?;
        if u.first_state.is_some() {
            let fixed = k.shape.0.len() >= 2 && fixed_tail(&g.dims, &k.shape.0[1..])?;
            need(fixed, ErrorKind::Shape, || {
                format!("kept state {} must have fixed tail", k.shape)
            })?;
            continue;
        }
        let grows = match k.shape.0.get(1) {
            Some(DimExpr::Dim(name)) => g.dims.iter().find(|d| d.name == *name),
            _ => None,
        };
        let bounded = grows.is_some_and(|d| matches!(d.size, Size::Bounded(_)));
        need(bounded, ErrorKind::Shape, || {
            format!("kept rows {} need a bounded second axis", k.shape)
        })?;
    }
    Ok(())
}

fn fixed_tail(dims: &[Dim], tail: &[DimExpr]) -> Result<bool, TypeError> {
    let mut acc = Poly::constant(1);
    for e in tail {
        acc = acc.product(&poly(dims, e)?);
    }
    Ok(acc.as_const().is_some())
}

fn numerics(op: &Op, n: Option<&Numerics>) -> Result<(), TypeError> {
    need(n.is_some() == op.reduces(), ErrorKind::Numerics, || {
        let want = if op.reduces() { "needs" } else { "takes no" };
        format!("{op:?} {want} numerics")
    })?;
    let acc = n.map(|n| n.accumulate);
    need(
        acc.is_none_or(|a| matches!(a, DType::F32 | DType::Bf16 | DType::F16)),
        ErrorKind::Numerics,
        || format!("accumulator {acc:?} is not F32, Bf16 or F16"),
    )?;
    let Some(Numerics {
        accumulate,
        wire: Some(wire),
        ..
    }) = n.copied()
    else {
        return Ok(());
    };
    need(sums_ranks(op), ErrorKind::Numerics, || {
        format!("{op:?} sums on one rank but has a wire dtype")
    })?;
    let carried = matches!(wire, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
        && wire.bytes() <= accumulate.bytes();
    need(carried, ErrorKind::Numerics, || {
        format!("wire {wire:?} must be F32, Bf16, F16 or Fp8 and no wider than {accumulate:?}")
    })
}

fn split_axis(
    dims: &[Dim],
    t: &TensorType,
    axis: u32,
    groups: u32,
    kind: &str,
) -> Result<(), TypeError> {
    need((axis as usize) < t.rank(), ErrorKind::Placement, || {
        format!("{kind} axis {axis} is outside {}", t.shape)
    })?;
    if groups > 0
        && let Some(whole) = crate::infer::poly(dims, &t.shape.0[axis as usize])?.as_const()
    {
        need(
            whole.is_multiple_of(u64::from(groups)),
            ErrorKind::Placement,
            || {
                format!(
                    "{kind} axis {axis} of {} does not divide by {groups}",
                    t.shape
                )
            },
        )?;
    }
    Ok(())
}

fn declared(dims: &[Dim], t: &TensorType) -> Result<(), TypeError> {
    elements(dims, &t.shape)?;
    match t.placement {
        Placement::Split { axis, groups } => split_axis(dims, t, axis, groups, "split")?,
        Placement::Group {
            axis,
            tp,
            outer,
            groups,
        } => {
            need(tp > 1, ErrorKind::Placement, || {
                format!("group tp {tp} must exceed 1")
            })?;
            split_axis(dims, t, axis, groups, "group")?;
            need(!outer.is_table() || axis > 0, ErrorKind::Placement, || {
                "2D group split needs inner axis > 0".into()
            })?;
            if let Outer::Overlap { extra } = outer {
                need(extra > 0, ErrorKind::Placement, || {
                    "group overlap extra must exceed 0".into()
                })?;
            }
        }
        Placement::GroupEp { tp, kind } => {
            need(tp > 1, ErrorKind::Placement, || {
                format!("group tp {tp} must exceed 1")
            })?;
            if let EpPart::Overlap { extra } = kind {
                need(extra > 0, ErrorKind::Placement, || {
                    "group overlap extra must exceed 0".into()
                })?;
            }
            if kind.is_table() {
                split_axis(dims, t, 0, 0, "group-ep")?;
            }
        }
        Placement::Overlap { extra } => {
            need(extra > 0, ErrorKind::Placement, || {
                "overlap extra must exceed 0".into()
            })?;
            split_axis(dims, t, 0, 0, "overlap")?;
        }
        Placement::Owned { axis } => split_axis(dims, t, axis, 0, "owned")?,
        _ => {}
    }
    Ok(())
}

fn agree(dims: &[Dim], inferred: &TensorType, recorded: &TensorType) -> Result<(), TypeError> {
    let shape_ok =
        inferred.shape == recorded.shape || same_shape(dims, &inferred.shape, &recorded.shape)?;
    need(shape_ok, ErrorKind::Shape, || {
        format!(
            "recorded {} but the op gives {}",
            recorded.shape, inferred.shape
        )
    })?;
    need(inferred.dtype == recorded.dtype, ErrorKind::DType, || {
        format!(
            "recorded {:?} but the op gives {:?}",
            recorded.dtype, inferred.dtype
        )
    })?;
    need(
        inferred.placement == recorded.placement,
        ErrorKind::Placement,
        || {
            format!(
                "recorded {:?} but the op gives {:?}",
                recorded.placement, inferred.placement
            )
        },
    )
}

fn ep_routed(p: Placement) -> bool {
    matches!(
        p,
        Placement::GroupEp {
            kind: EpPart::Routed | EpPart::Partial,
            ..
        } | Placement::Group {
            outer: Outer::Routed,
            ..
        }
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Route {
    ids: NodeId,
    rows0: u64,
    ids_rank: usize,
    extra: u32,
}

pub fn check_routes(g: &Graph) -> Result<(), VerifyError> {
    let mut routes: Vec<Option<Route>> = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let at = |error| VerifyError {
            node: Some(i as u32),
            error,
        };
        routes.push(check_route(g, i, n, &routes).map_err(at)?);
    }
    Ok(())
}

/// Checks outer-EP routing compatibility for node `n`.
fn check_route(
    g: &Graph,
    idx: usize,
    n: &Node,
    routes: &[Option<Route>],
) -> Result<Option<Route>, TypeError> {
    let mut found = None;
    for a in &n.args {
        if let Some(r) = routes[a.0 as usize] {
            if let Some(prev) = found {
                need(prev == r, ErrorKind::Placement, || {
                    "operands use mismatched outer EP routing".into()
                })?;
            } else {
                found = Some(r);
            }
            if matches!(n.op, Op::Row(_)) {
                let aty = &g.node(*a).ty;
                let ok = aty.rank() == n.ty.rank()
                    && aty.rank() > r.ids_rank
                    && same_shape(
                        &g.dims,
                        &front(&aty.shape, r.ids_rank),
                        &front(&n.ty.shape, r.ids_rank),
                    )?;
                need(ok, ErrorKind::Placement, || {
                    "row broadcast misaligns outer EP routing".into()
                })?;
            }
        }
    }
    if n.op == Op::Matmul {
        let ok_x =
            routes[n.args[0].0 as usize].is_none_or(|r| g.node(n.args[0]).ty.rank() > r.ids_rank);
        let ok_w = routes[n.args[1].0 as usize]
            .is_none_or(|r| g.node(n.args[1]).ty.rank() >= r.ids_rank + 2);
        need(ok_x && ok_w, ErrorKind::Placement, || {
            "matmul misaligns outer EP routing".into()
        })?;
    }
    if !ep_routed(n.ty.placement) {
        return Ok(None);
    }
    if let Op::Select(Select::Balance { experts, extra, tp }) = n.op
        && tp > 1
    {
        return Ok(Some(Route {
            ids: NodeId(idx as u32),
            rows0: u64::from(experts),
            ids_rank: n.ty.rank(),
            extra,
        }));
    }
    let table_extra = if n.op == Op::Select(Select::Gather) {
        match g.node(n.args[0]).ty.placement {
            Placement::GroupEp { kind, .. } => kind.table_extra(),
            Placement::Group { outer, .. } => outer.table_extra(),
            _ => None,
        }
    } else {
        None
    };
    if let Some(extra) = table_extra {
        let rows0 = poly(&g.dims, &g.node(n.args[0]).ty.shape.0[0])?
            .as_const()
            .ok_or_else(|| ErrorKind::Placement.err("outer EP gather needs constant table rows"))?;
        let ids_rank = g.node(n.args[1]).ty.rank();
        let route = Route {
            ids: n.args[1],
            rows0,
            ids_rank,
            extra,
        };
        if let Some(prev) = found {
            need(prev == route, ErrorKind::Placement, || {
                "operands use mismatched outer EP routing".into()
            })?;
        }
        return Ok(Some(route));
    }
    let route =
        found.ok_or_else(|| ErrorKind::Placement.err("outer EP value has no gather source"))?;
    if let Op::View(v) = &n.op {
        let aty = &g.node(n.args[0]).ty;
        let ok = match v {
            View::Reshape(s) => {
                s.0.len() >= route.ids_rank
                    && same_shape(
                        &g.dims,
                        &front(&aty.shape, route.ids_rank),
                        &front(s, route.ids_rank),
                    )?
            }
            View::Slice { axis, .. } | View::Expand { axis, .. } => {
                (*axis as usize) >= route.ids_rank
            }
            View::Permute(p) => (0..route.ids_rank).all(|i| p.get(i) == Some(&(i as u32))),
            View::Concat => aty.rank() > route.ids_rank,
        };
        need(ok, ErrorKind::Placement, || {
            "view cannot transform outer EP routed axes".into()
        })?;
    }
    Ok(Some(route))
}
