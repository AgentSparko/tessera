//! Row ownership: each rank keeps its share of summed rows.

use crate::dims::{DimExpr, DimName};
use crate::infer::TypeError;
use crate::node::{Composite, Graph, Node, NodeId, Op, Region, Role, Row, Select, View};
use crate::numerics::Numerics;
use crate::shard::{open, retype_node};
use crate::stages::Stage;
use crate::types::{DType, Placement};
use crate::verify::{VerifyError, verify};

fn gather_op() -> Op {
    Op::Row(Row(vec![Stage::GatherRows]))
}

fn own_op() -> Op {
    Op::Row(Row(vec![Stage::OwnRows]))
}

fn owned(g: &Graph, id: NodeId) -> bool {
    g.node(id).ty.placement == Placement::Owned { axis: 0 }
}

/// Whether `id` is visible at `use_at` without region leak.
fn visible(g: &Graph, id: NodeId, use_at: u32) -> bool {
    !g.regions
        .iter()
        .any(|r| r.start <= id && id < r.end && use_at >= r.end.0 && !r.outputs.contains(&id))
}

/// Whether gathered rows require exact f32 or u32 wire precision.
fn exact_wire(g: &Graph, mut id: NodeId) -> bool {
    let ty = &g.node(id).ty;
    if ty.dtype == DType::U32 || ty.shape.0.last() == Some(&DimExpr::Dim(DimName::TopK)) {
        return true;
    }
    loop {
        let node = g.node(id);
        match &node.op {
            _ if node.numerics.is_some_and(|n| n.wire == Some(DType::F32)) => return true,
            Op::Select(Select::Take) => return true,
            Op::Row(_) | Op::View(_) if !node.args.is_empty() => id = node.args[0],
            _ => return false,
        }
    }
}

/// Inserts a row op at `at`, before ending regions.
fn open_row(g: &mut Graph, op: Op, from: NodeId, at: usize, numerics: Option<Numerics>) -> NodeId {
    let node = Node {
        op,
        args: vec![from],
        ty: g.node(from).ty.clone(),
        numerics,
    };
    let new = NodeId(at as u32);
    open(g, new, node);
    // A node at a region's old end lies past it.
    for r in &mut g.regions {
        if r.end.0 == new.0 + 1 && r.start < new {
            r.end = new;
        }
    }
    new
}

/// Reuses a visible `op(from)` before `before`, else inserts at `at`.
fn row_node(
    g: &mut Graph,
    op: Op,
    from: NodeId,
    at: usize,
    before: usize,
    use_at: u32,
    numerics: Option<Numerics>,
) -> (NodeId, bool) {
    let found = g.nodes[..before]
        .iter()
        .enumerate()
        .position(|(i, n)| n.op == op && n.args == [from] && visible(g, NodeId(i as u32), use_at));
    match found {
        Some(i) => (NodeId(i as u32), false),
        None => (open_row(g, op, from, at, numerics), true),
    }
}

/// Reuses a visible gather of `from`, else inserts one.
fn gathered(
    g: &mut Graph,
    from: NodeId,
    at: usize,
    before: usize,
    use_at: u32,
    wire: Option<DType>,
) -> (NodeId, bool) {
    let wire = if exact_wire(g, from) {
        Some(DType::F32)
    } else {
        wire
    };
    let num = Some(Numerics {
        wire,
        ..Numerics::default()
    });
    row_node(g, gather_op(), from, at, before, use_at, num)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttnOwn {
    None,
    /// Replicated weights on replicated rows (tree-mask attention).
    Replicate,
    /// Replicated weights on row-owned slices.
    Owned,
}

/// Whether `r` can unshard weights or own attention rows.
fn attn_own(g: &Graph, r: &Region) -> AttnOwn {
    if r.kind != Composite::Attention {
        return AttnOwn::None;
    }
    let (mut has_attend, mut tree) = (false, false);
    for i in r.start.0 as usize..r.end.0 as usize {
        match &g.nodes[i].op {
            Op::Attend(a) => {
                if !a.ragged {
                    return AttnOwn::None;
                }
                tree |= a.tree;
                has_attend = true;
            }
            Op::DualAttend(d) if d.ragged => has_attend = true,
            Op::Compact(_) => return AttnOwn::None,
            Op::Append(k) => {
                if g.kept[*k as usize].placement != Placement::Replicated {
                    return AttnOwn::None;
                }
            }
            Op::CacheComp(c) => {
                if g.kept[c.kept as usize].placement != Placement::Replicated {
                    return AttnOwn::None;
                }
            }
            Op::GroupIndex(gi) if gi.raw_state.is_some() => {
                let rk = gi.raw_state.expect("checked") as usize;
                let gk = gi.group_cache.expect("checked") as usize;
                if g.kept[rk].placement != Placement::Replicated
                    || g.kept[gk].placement != Placement::Replicated
                {
                    return AttnOwn::None;
                }
            }
            op if op.facts().state.is_some() => {
                let k = op.facts().state.expect("checked") as usize;
                if g.kept[k].placement != Placement::Replicated {
                    return AttnOwn::None;
                }
            }
            Op::Qsa(qsa) if qsa.block_cache.is_some() => {
                let bk = qsa.block_cache.expect("checked") as usize;
                if g.kept[bk].placement != Placement::Replicated {
                    return AttnOwn::None;
                }
            }
            _ => {}
        }
    }
    if !has_attend {
        AttnOwn::None
    } else if tree {
        AttnOwn::Replicate
    } else {
        AttnOwn::Owned
    }
}

/// Removes dropped pass-through nodes and remaps ids.
fn compact(g: &mut Graph, drop: &[bool], keep: &mut Vec<bool>) {
    let mut map = vec![NodeId(0); g.nodes.len()];
    let mut kept = Vec::with_capacity(g.nodes.len());
    for (i, node) in g.nodes.iter().enumerate() {
        if drop[i] {
            map[i] = map[node.args[0].0 as usize];
            continue;
        }
        let mut copy = node.clone();
        for a in &mut copy.args {
            *a = map[a.0 as usize];
        }
        map[i] = NodeId(kept.len() as u32);
        kept.push(copy);
    }
    g.nodes = kept;
    for e in &mut g.entries {
        for o in &mut e.outputs {
            o.node = map[o.node.0 as usize];
        }
    }
    let mut regions = Vec::with_capacity(g.regions.len());
    let mut flags = Vec::with_capacity(keep.len());
    for (mut r, flag) in std::mem::take(&mut g.regions)
        .into_iter()
        .zip(std::mem::take(keep))
    {
        let span = r.start.0 as usize..r.end.0 as usize;
        let first = span.clone().find(|&i| !drop[i]);
        let last = span.rev().find(|&i| !drop[i]);
        let (Some(first), Some(last)) = (first, last) else {
            continue;
        };
        r.start = map[first];
        r.end = NodeId(map[last].0 + 1);
        for o in &mut r.outputs {
            *o = map[o.0 as usize];
        }
        r.inputs = g.reads(r.start, r.end);
        regions.push(r);
        flags.push(flag);
    }
    g.regions = regions;
    *keep = flags;
}

/// Weight index under `id` through any views.
fn weight_of(g: &Graph, mut id: NodeId) -> Option<u32> {
    loop {
        match g.node(id).op {
            Op::Weight(w) => return Some(w),
            Op::View(crate::node::View::Concat) => return None,
            Op::View(_) => id = g.node(id).args[0],
            _ => return None,
        }
    }
}

/// Replicates weights in row-ownable attention regions and drops their sums.
fn unshard_attn(g: &mut Graph) -> Vec<bool> {
    let modes: Vec<AttnOwn> = g.regions.iter().map(|r| attn_own(g, r)).collect();
    if !modes.contains(&AttnOwn::Owned) {
        return vec![false; g.regions.len()];
    }
    let mut eligible: Vec<bool> = modes.iter().map(|&m| m != AttnOwn::None).collect();
    let sum = Op::Row(Row(vec![Stage::AllReduce]));
    let join = Op::Row(Row(vec![Stage::AllGather]));
    loop {
        let mut in_attn = vec![false; g.nodes.len()];
        for (ri, r) in g.regions.iter().enumerate() {
            if eligible[ri] {
                for flag in &mut in_attn[r.start.0 as usize..r.end.0 as usize] {
                    *flag = true;
                }
            }
        }
        let mut outside = vec![false; g.weights.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            if in_attn[i] {
                continue;
            }
            for &a in &n.args {
                if let Some(w) = weight_of(g, a) {
                    outside[w as usize] = true;
                }
            }
        }
        let mut changed = false;
        let drop_cand: Vec<bool> = (0..g.nodes.len())
            .map(|i| in_attn[i] && (g.nodes[i].op == sum || g.nodes[i].op == join))
            .collect();
        let spans: Vec<Option<(usize, usize)>> = g
            .regions
            .iter()
            .map(|r| {
                let sp = r.start.0 as usize..r.end.0 as usize;
                sp.clone()
                    .find(|&i| !drop_cand[i])
                    .zip(sp.rev().find(|&i| !drop_cand[i]))
            })
            .collect();
        for a in 0..spans.len() {
            let Some(sa) = spans[a] else { continue };
            for (b, &sb) in spans.iter().enumerate().skip(a + 1) {
                if sb != Some(sa) {
                    continue;
                }
                for (ri, r) in g.regions.iter().enumerate() {
                    let hit = |k: usize| r.start < g.regions[k].end && g.regions[k].start < r.end;
                    if eligible[ri] && (hit(a) || hit(b)) {
                        eligible[ri] = false;
                        changed = true;
                    }
                }
            }
        }
        for r2 in &g.regions {
            let span = r2.start.0 as usize..r2.end.0 as usize;
            if !span.clone().any(|i| !drop_cand[i]) {
                continue;
            }
            for &o in &r2.outputs {
                let mut src = o;
                while drop_cand[src.0 as usize] {
                    src = g.node(src).args[0];
                }
                if src < r2.start || src >= r2.end {
                    for (ri, r) in g.regions.iter().enumerate() {
                        if eligible[ri] && r.start <= o && o < r.end {
                            eligible[ri] = false;
                            changed = true;
                        }
                    }
                }
            }
        }
        for (ri, r) in g.regions.iter().enumerate() {
            if !eligible[ri] {
                continue;
            }
            if r.outputs
                .iter()
                .any(|&o| g.node(o).ty.placement != Placement::Replicated)
            {
                eligible[ri] = false;
                changed = true;
                continue;
            }
            'region: for i in r.start.0 as usize..r.end.0 as usize {
                if matches!(g.nodes[i].op, Op::Input { .. })
                    && g.nodes[i].ty.placement != Placement::Replicated
                {
                    eligible[ri] = false;
                    changed = true;
                    break 'region;
                }
                for &a in &g.nodes[i].args {
                    if let Some(w) = weight_of(g, a) {
                        if g.weights[w as usize].ty.placement != Placement::Replicated
                            && outside[w as usize]
                        {
                            eligible[ri] = false;
                            changed = true;
                            break 'region;
                        }
                    } else if (a < r.start || a >= r.end)
                        && g.node(a).ty.placement != Placement::Replicated
                    {
                        eligible[ri] = false;
                        changed = true;
                        break 'region;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut owned_attn: Vec<bool> = eligible
        .iter()
        .zip(&modes)
        .map(|(&ok, &m)| ok && m == AttnOwn::Owned)
        .collect();
    if !owned_attn.iter().any(|&ok| ok) {
        return owned_attn;
    }
    let mut drop = vec![false; g.nodes.len()];
    let mut dropped = false;
    for (ri, r) in g.regions.iter().enumerate() {
        if !eligible[ri] {
            continue;
        }
        let span = r.start.0 as usize..r.end.0 as usize;
        for (node, flag) in g.nodes[span.clone()].iter().zip(&mut drop[span]) {
            if node.op == sum || node.op == join {
                *flag = true;
                dropped = true;
            }
            for &a in &node.args {
                if let Some(w) = weight_of(g, a) {
                    g.weights[w as usize].ty.placement = Placement::Replicated;
                }
            }
        }
    }
    if dropped {
        compact(g, &drop, &mut owned_attn);
    }
    owned_attn
}

/// Whether a region's ops split their rows among ranks.
fn splits(ri: usize, r: &Region, owned_attn: &[bool]) -> bool {
    matches!(r.kind, Composite::Moe | Composite::Mlp)
        || (r.kind == Composite::Attention && !owned_attn[ri])
}

/// Router cone feeding `Select::TopK` when all router matmuls are replicated.
fn moe_router_cone(g: &Graph, r: &Region) -> Option<Vec<bool>> {
    if r.kind != Composite::Moe {
        return None;
    }
    let (start, end) = (r.start.0 as usize, r.end.0 as usize);
    let mut cone = vec![false; end - start];
    for i in (start..end).rev() {
        let is_top = matches!(g.nodes[i].op, Op::Select(Select::TopK { .. }));
        if !is_top && !cone[i - start] {
            continue;
        }
        cone[i - start] = true;
        for &a in &g.nodes[i].args {
            let ai = a.0 as usize;
            if ai >= start && ai < end {
                cone[ai - start] = true;
            }
        }
    }
    let mut has_own_mm = false;
    for i in start..end {
        if !cone[i - start] || g.nodes[i].op != Op::Matmul {
            continue;
        }
        if g.node(g.nodes[i].args[1]).ty.placement != Placement::Replicated {
            return None;
        }
        has_own_mm |= owned(g, g.nodes[i].args[0]);
    }
    has_own_mm.then_some(cone)
}

/// Slices replicated `[Rows, 1]` masks for `cone`.
fn own_router_masks(g: &mut Graph, at: usize, ri: usize, row_dim: &DimExpr, cone: &[bool]) -> bool {
    let (start, end) = (g.regions[ri].start.0 as usize, g.regions[ri].end.0 as usize);
    let mut is_own = vec![false; end - start];
    for i in start..end {
        is_own[i - start] = g.nodes[i].op == own_op()
            || g.nodes[i].args.iter().any(|&a| {
                let ai = a.0 as usize;
                if ai < start {
                    owned(g, a) || g.node(a).op == own_op()
                } else {
                    ai < end && is_own[ai - start]
                }
            });
    }
    let is_mask = |g: &Graph, id: NodeId| {
        let (n, ty) = (g.node(id), &g.node(id).ty);
        n.op != own_op()
            && ty.placement == Placement::Replicated
            && ty.dtype.is_float()
            && ty.rank() >= 2
            && &ty.shape.0[0] == row_dim
            && ty.shape.0.last() == Some(&DimExpr::Const(1))
            && weight_of(g, id).is_none()
    };
    for i in start..end {
        if !cone[i - start] || g.nodes[i].op == own_op() {
            continue;
        }
        for &a in &g.nodes[i].args {
            let ai = a.0 as usize;
            if !is_mask(g, a) || (ai >= start && ai < end && is_own[ai - start]) {
                continue;
            }
            let ins = if ai < start { at } else { ai + 1 };
            let (sliced, new) = row_node(g, own_op(), a, ins, ins, at as u32, None);
            let add = usize::from(new);
            let (ns, ne) = (start + usize::from(new && ins <= start), end + add);
            for (k, &in_cone) in cone.iter().enumerate() {
                let pos = ns + k + usize::from(new && ins > start && start + k >= ins);
                if in_cone && pos < ne && pos != sliced.0 as usize {
                    for x in &mut g.nodes[pos].args {
                        if *x == a {
                            *x = sliced;
                        }
                    }
                }
            }
            g.regions[ri].inputs = g.reads(NodeId(ns as u32), NodeId(ne as u32));
            return new || sliced != a;
        }
    }
    false
}

/// Gathers owned inputs of split regions starting at `at`.
fn enter_regions(g: &mut Graph, at: usize, wire: Option<DType>, owned_attn: &[bool]) -> bool {
    let (mut found, mut router_ri) = (None, None);
    for (ri, r) in g.regions.iter().enumerate() {
        if r.start.0 as usize != at || !splits(ri, r, owned_attn) {
            continue;
        }
        let (start, end) = (r.start.0 as usize, r.end.0 as usize);
        let cone = moe_router_cone(g, r);
        for &i in r.inputs.iter().filter(|&&i| owned(g, i)) {
            if let Some(c) = cone.as_ref() {
                if (start..end).any(|u| !c[u - start] && g.nodes[u].args.contains(&i)) {
                    found = Some((i, Some(c.clone())));
                    break;
                }
                router_ri.get_or_insert_with(|| (ri, g.node(i).ty.shape.0[0].clone(), c.clone()));
                continue;
            }
            found = Some((i, None));
            break;
        }
        if found.is_some() {
            break;
        }
    }
    let Some((from, cone)) = found else {
        if let Some((ri, row_dim, cone)) = router_ri {
            return own_router_masks(g, at, ri, &row_dim, &cone);
        }
        return false;
    };
    let (whole, new) = gathered(g, from, at, at, at as u32, wire);
    let first = at + usize::from(new);
    for ri in 0..g.regions.len() {
        if g.regions[ri].start.0 as usize != first || !splits(ri, &g.regions[ri], owned_attn) {
            continue;
        }
        let end = g.regions[ri].end.0 as usize;
        let skip = (g.regions[ri].kind == Composite::Moe)
            .then_some(cone.as_deref())
            .flatten();
        for (k, n) in g.nodes[first..end].iter_mut().enumerate() {
            if skip.is_some_and(|c| c[k]) {
                continue;
            }
            n.args
                .iter_mut()
                .filter(|a| **a == from)
                .for_each(|a| *a = whole);
        }
        g.regions[ri].inputs = g.reads(NodeId(first as u32), NodeId(end as u32));
    }
    true
}

/// Inserts `Stage::OwnRows` at `at` and rewrites later reads.
fn insert_own(g: &mut Graph, at: usize, from: NodeId) {
    let new = open_row(g, own_op(), from, at, None);
    for n in &mut g.nodes[at + 1..] {
        n.args
            .iter_mut()
            .filter(|a| **a == from)
            .for_each(|a| *a = new);
    }
    for ri in 0..g.regions.len() {
        let (start, end) = (g.regions[ri].start, g.regions[ri].end);
        if end.0 as usize > at {
            g.regions[ri].inputs = g.reads(start, end);
        }
    }
}

/// Slices a replicated row input before owned attention.
fn enter_owned_attn(g: &mut Graph, at: usize, owned_attn: &[bool]) -> bool {
    let mut found = None;
    for (ri, r) in g.regions.iter().enumerate() {
        if r.start.0 as usize != at || !owned_attn[ri] {
            continue;
        }
        if r.inputs.iter().any(|&i| owned(g, i)) {
            continue;
        }
        if let Some(&from) = r.inputs.iter().find(|&&i| {
            let ty = &g.node(i).ty;
            ty.placement == Placement::Replicated
                && ty.dtype.is_float()
                && ty.rank() == 2
                && weight_of(g, i).is_none()
                && !matches!(
                    ty.shape.0[0],
                    DimExpr::Const(_) | DimExpr::Dim(DimName::Picks)
                )
        }) {
            found = Some(from);
            break;
        }
    }
    let Some(from) = found else {
        return false;
    };
    insert_own(g, at, from);
    true
}

/// Sums over rows scatter. Readers of all rows gather.
pub fn own_rows(g: &Graph) -> Result<Graph, VerifyError> {
    own_rows_with(g, false, false, 0)
}

/// Row ownership with replicated-cache attention run on owned rows.
pub fn own_rows_attn(g: &Graph) -> Result<Graph, VerifyError> {
    own_rows_attn_with(g, 0)
}

/// Row ownership with attention and optional small-weight unsharding.
pub fn own_rows_attn_with(g: &Graph, cap: usize) -> Result<Graph, VerifyError> {
    own_rows_with(g, true, true, cap).or_else(|e| {
        let o = own_rows_with(g, false, true, cap)?;
        let hit = o
            .weights
            .iter()
            .zip(&g.weights)
            .any(|(a, b)| a.ty.placement != b.ty.placement);
        if hit { Ok(o) } else { Err(e) }
    })
}

/// Whether node `at` sits inside a row-owned attention region.
fn in_owned_attn(g: &Graph, at: usize, owned_attn: &[bool]) -> bool {
    let at = at as u32;
    g.regions
        .iter()
        .enumerate()
        .any(|(ri, r)| owned_attn[ri] && r.start.0 <= at && at < r.end.0)
}

/// Replicates gathered column-sharded matmuls and drops gathers.
fn unshard_ple_matmuls(g: &mut Graph, owned_attn: &mut Vec<bool>, cap: usize) {
    let mut from_ple = vec![false; g.nodes.len()];
    let mut readers = vec![Vec::new(); g.nodes.len()];
    let mut w_nodes = vec![Vec::new(); g.weights.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            readers[a.0 as usize].push(i);
        }
        if let Some(w) = weight_of(g, NodeId(i as u32)) {
            w_nodes[w as usize].push(i);
        }
        if let Op::Input { entry, port } = n.op {
            let p = &g.entries[entry as usize].inputs[port as usize];
            from_ple[i] = p.role == Role::Ple
                && n.ty.placement == Placement::Replicated
                && n.ty.dtype.is_float()
                && n.ty.rank() == 2;
        } else if matches!(n.op, Op::View(_)) {
            from_ple[i] = n.args.first().is_some_and(|a| from_ple[a.0 as usize]);
        }
    }
    let join = Op::Row(Row(vec![Stage::AllGather]));
    let mut is_out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        is_out[o.node.0 as usize] = true;
    }
    let (mut drop, mut dropped) = (vec![false; g.nodes.len()], false);
    let rep = Placement::Replicated;
    let dim = |a: usize, d: &DimExpr| a.checked_mul(d.value(&g.dims, &|_| None)? as usize);
    for (w, wns) in w_nodes.iter().enumerate() {
        let wt = &g.weights[w];
        if wt.ty.placement != Placement::split(0) || wns.is_empty() {
            continue;
        }
        let head = matches!(wt.path.as_slice(), [crate::PathSeg::Field(f)] if f == "head");
        let elems = wt.ty.shape.0.iter().try_fold(1, dim);
        let small = cap > 0 && !head && elems.is_some_and(|e| e <= cap);
        let (mut gathers, mut ok) = (Vec::new(), true);
        'w: for &wn in wns {
            for &u in &readers[wn] {
                if weight_of(g, NodeId(u as u32)) == Some(w as u32) {
                    continue;
                }
                let n = &g.nodes[u];
                let ok_mm = n.op == Op::Matmul && n.args[1].0 as usize == wn && !is_out[u];
                let rs = &readers[u];
                let ok_x = ok_mm
                    && (from_ple[n.args[0].0 as usize]
                        || (small && g.node(n.args[0]).ty.placement == rep));
                if !ok_x || rs.len() != 1 || g.nodes[rs[0]].op != join {
                    ok = false;
                    break 'w;
                }
                gathers.push(rs[0]);
            }
        }
        if ok && !gathers.is_empty() {
            g.weights[w].ty.placement = Placement::Replicated;
            wns.iter()
                .for_each(|&wn| g.nodes[wn].ty.placement = Placement::Replicated);
            gathers.into_iter().for_each(|ag| drop[ag] = true);
            dropped = true;
        }
    }
    if dropped {
        compact(g, &drop, owned_attn);
    }
}

/// Slices `Role::Ple` inputs after `ReduceScatter` when weights replicate.
fn own_ple_inputs(g: &mut Graph) {
    let Some(first_rs) = g
        .nodes
        .iter()
        .position(|n| matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::ReduceScatter)))
    else {
        return;
    };
    let mut i = 0;
    while i < g.nodes.len() {
        let Op::Input { entry, port } = g.nodes[i].op else {
            i += 1;
            continue;
        };
        let is_ple = g
            .entries
            .get(entry as usize)
            .and_then(|e| e.inputs.get(port as usize))
            .is_some_and(|p| p.role == Role::Ple);
        let ty = &g.nodes[i].ty;
        if !is_ple
            || ty.placement != Placement::Replicated
            || !ty.dtype.is_float()
            || ty.rank() != 2
            || matches!(
                ty.shape.0[0],
                DimExpr::Const(_) | DimExpr::Dim(DimName::Picks)
            )
        {
            i += 1;
            continue;
        }
        let id = NodeId(i as u32);
        let first_use = g
            .nodes
            .iter()
            .enumerate()
            .skip(i + 1)
            .find(|(_, n)| n.args.contains(&id))
            .map(|(u, _)| u);
        if !first_use.is_some_and(|u| u > first_rs) {
            i += 1;
            continue;
        }
        let mut from_ple = vec![false; g.nodes.len()];
        from_ple[i] = true;
        let mut ok = true;
        for (u, n) in g.nodes.iter().enumerate().skip(i + 1) {
            if matches!(n.op, Op::View(_)) && from_ple[n.args[0].0 as usize] {
                from_ple[u] = true;
            } else if n.op == Op::Matmul
                && from_ple[n.args[0].0 as usize]
                && g.node(n.args[1]).ty.placement != Placement::Replicated
            {
                ok = false;
                break;
            }
        }
        if !ok {
            i += 1;
            continue;
        }
        insert_own(g, i + 1, id);
        i += 2;
    }
}

/// Whether `id` can be row-owned before its first owned attention.
fn can_own_embed(g: &Graph, owned_attn: &[bool], is_out: &[bool], i: usize) -> bool {
    let n = &g.nodes[i];
    let is_tok = n.op == Op::Select(Select::Gather)
        && n.args.len() == 2
        && matches!(g.node(n.args[1]).op, Op::Input { entry, port } if g
            .entries
            .get(entry as usize)
            .and_then(|e| e.inputs.get(port as usize))
            .is_some_and(|p| p.role == Role::Tokens));
    let ty = &n.ty;
    if !is_tok
        || is_out[i]
        || ty.placement != Placement::Replicated
        || !ty.dtype.is_float()
        || ty.rank() != 2
        || matches!(
            ty.shape.0[0],
            DimExpr::Const(_) | DimExpr::Dim(DimName::Picks)
        )
    {
        return false;
    }
    let first_owned = g
        .regions
        .iter()
        .enumerate()
        .filter(|&(ri, r)| r.start.0 as usize > i && owned_attn[ri])
        .map(|(_, r)| r.start.0 as usize)
        .min();
    let Some(first_owned) = first_owned else {
        return false;
    };
    let first_split = g
        .regions
        .iter()
        .enumerate()
        .filter(|&(ri, r)| r.start.0 as usize > i && splits(ri, r, owned_attn))
        .map(|(_, r)| r.start.0 as usize)
        .min()
        .unwrap_or(g.nodes.len());
    if first_owned >= first_split {
        return false;
    }
    let row_dim = &ty.shape.0[0];
    let mut live = vec![false; first_owned];
    live[i] = true;
    for u in (i + 1)..first_owned {
        let un = &g.nodes[u];
        if !un
            .args
            .iter()
            .any(|a| (a.0 as usize) < first_owned && live[a.0 as usize])
        {
            continue;
        }
        let cross = matches!(&un.op, Op::Row(r) if r.0.iter().any(|s| matches!(
            s,
            Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows
        )));
        let bad_mm = un.op == Op::Matmul
            && (!live[un.args[0].0 as usize]
                || g.node(un.args[1]).ty.placement != Placement::Replicated);
        if is_out[u]
            || !un.ty.dtype.is_float()
            || un.ty.shape.0.first() != Some(row_dim)
            || cross
            || bad_mm
            || !matches!(un.op, Op::View(_) | Op::Row(_) | Op::Matmul)
        {
            return false;
        }
        live[u] = true;
    }
    g.regions.iter().enumerate().any(|(ri, r)| {
        owned_attn[ri]
            && r.start.0 as usize == first_owned
            && r.inputs
                .iter()
                .any(|a| (a.0 as usize) < first_owned && live[a.0 as usize])
    })
}

/// Slices token-embedding gathers feeding row-owned first attention.
fn own_embed_outputs(g: &mut Graph, owned_attn: &[bool]) {
    if !owned_attn.iter().any(|&ok| ok) {
        return;
    }
    let mut is_out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        is_out[o.node.0 as usize] = true;
    }
    let mut i = 0;
    while i < g.nodes.len() {
        if !can_own_embed(g, owned_attn, &is_out, i) {
            i += 1;
            continue;
        }
        insert_own(g, i + 1, NodeId(i as u32));
        is_out.insert(i + 1, false);
        i += 2;
    }
}

fn own_rows_with(g: &Graph, attn: bool, ple: bool, cap: usize) -> Result<Graph, VerifyError> {
    let mut out = g.clone();
    let mut wire = None;
    for n in &out.nodes {
        if let Op::Row(r) = &n.op
            && r.0.contains(&Stage::AllReduce)
        {
            wire = wire.or(n.numerics.and_then(|num| num.wire));
        }
    }
    let mut owned_attn = if attn {
        unshard_attn(&mut out)
    } else {
        vec![false; out.regions.len()]
    };
    if ple {
        unshard_ple_matmuls(&mut out, &mut owned_attn, cap);
    }
    for n in &mut out.nodes {
        if let Op::Row(r) = &mut n.op
            && n.ty.rank() >= 2
            && n.ty.shape.0[0] != DimExpr::Dim(DimName::Picks)
        {
            for s in r.0.iter_mut().filter(|s| **s == Stage::AllReduce) {
                *s = Stage::ReduceScatter;
            }
        }
    }
    own_ple_inputs(&mut out);
    own_embed_outputs(&mut out, &owned_attn);
    let mut at = 0;
    while at < out.nodes.len() {
        if enter_regions(&mut out, at, wire, &owned_attn)
            || enter_owned_attn(&mut out, at, &owned_attn)
        {
            continue;
        }
        let retyped = retype_node(&mut out, at);
        let owned_u32 = out.nodes[at].ty.dtype == DType::U32
            && (matches!(out.nodes[at].op, Op::SparseIndex(s) if s.ragged)
                || matches!(out.nodes[at].op, Op::Select(Select::TopK { .. }))
                || matches!(out.nodes[at].op, Op::View(View::Slice { axis, .. }) if axis > 0));
        let bad_own = retyped.is_ok()
            && !in_owned_attn(&out, at, &owned_attn)
            && ((owned(&out, NodeId(at as u32))
                && !out.nodes[at].ty.dtype.is_float()
                && !owned_u32)
                || matches!(out.nodes[at].ty.placement, Placement::Owned { axis } if axis != 0));
        if retyped.is_ok() && !bad_own {
            at += 1;
            continue;
        }
        let args = out.nodes[at].args.clone();
        let Some(from) = args.into_iter().find(|a| owned(&out, *a)) else {
            return Err(failed(
                at,
                retyped.expect_err("non-float owned needs owned arg"),
            ));
        };
        if let Some((ri, ins)) = out
            .regions
            .iter()
            .enumerate()
            .filter(|(_, r)| r.named.is_some() && r.start.0 as usize <= at && at < r.end.0 as usize)
            .min_by_key(|(_, r)| r.start.0)
            .map(|(ri, r)| (ri, r.start.0 as usize))
        {
            let r = &out.regions[ri];
            let ext = if (from.0 as usize) < ins {
                Some(from)
            } else {
                out.reads(r.start, r.end)
                    .into_iter()
                    .find(|&id| owned(&out, id))
            };
            if let Some(ext) = ext {
                let (whole, new) = gathered(&mut out, ext, ins, ins, ins as u32, wire);
                let (ns, ne) = (out.regions[ri].start, out.regions[ri].end);
                for n in &mut out.nodes[ns.0 as usize..ne.0 as usize] {
                    n.args
                        .iter_mut()
                        .filter(|a| **a == ext)
                        .for_each(|a| *a = whole);
                }
                out.regions[ri].inputs = out.reads(ns, ne);
                at = if new { ins } else { ns.0 as usize };
                continue;
            }
        }
        let (whole, new) = gathered(&mut out, from, at, at, at as u32, wire);
        let reader = at + usize::from(new);
        let args = &mut out.nodes[reader].args;
        args.iter_mut()
            .filter(|a| **a == from)
            .for_each(|a| *a = whole);
    }
    for e in 0..out.entries.len() {
        for o in 0..out.entries[e].outputs.len() {
            let from = out.entries[e].outputs[o].node;
            if !owned(&out, from) {
                continue;
            }
            let calib = matches!(out.entries[e].outputs[o].role, Role::Calib(_));
            let at = if calib {
                from.0 as usize + 1
            } else {
                out.regions
                    .iter()
                    .filter(|r| r.start <= from && from < r.end)
                    .map(|r| r.end.0 as usize)
                    .max()
                    .unwrap_or(from.0 as usize + 1)
            };
            // Calib outputs are exempt from region leak checks.
            let use_at = if calib { 0 } else { u32::MAX };
            let all = out.nodes.len();
            let (whole, new) = gathered(&mut out, from, at, all, use_at, wire);
            if new {
                retype_node(&mut out, whole.0 as usize).map_err(|e| failed(whole.0 as usize, e))?;
            }
            out.entries[e].outputs[o].node = whole;
        }
    }
    for r in 0..out.regions.len() {
        let (start, end) = (out.regions[r].start, out.regions[r].end);
        out.regions[r].inputs = out.reads(start, end);
    }
    verify(&out)?;
    Ok(out)
}

fn failed(at: usize, error: TypeError) -> VerifyError {
    VerifyError {
        node: Some(at as u32),
        error,
    }
}
