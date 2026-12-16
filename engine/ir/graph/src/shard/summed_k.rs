//! K-sharding, column-gathered sharding, and incremental transactional retyping.

use super::ragged::{meets_min, try_ragged_tx};
use super::{
    Fit, Whole, adopt, insert, insert_sum, misfit, misfit_node, overlay_weight, retype_node,
    whole_weight,
};
use crate::infer::{TypeError, infer, poly};
use crate::node::{Graph, Node, NodeId, Op, PathSeg, Row};
use crate::numerics::Numerics;
use crate::stages::Stage;
use crate::types::{Placement, TensorType};

/// Retype edits recorded during one incremental pass.
#[derive(Default)]
pub(super) struct RetypeUndo {
    pub(super) nodes: Vec<(usize, TensorType)>,
    pub(super) kept: Vec<(usize, Placement)>,
}

impl RetypeUndo {
    /// Restores modified node types and kept placements.
    pub(super) fn restore(&mut self, g: &mut Graph) {
        for (i, ty) in self.nodes.drain(..).rev() {
            g.nodes[i].ty = ty;
        }
        for (k, p) in self.kept.drain(..).rev() {
            g.kept[k].placement = p;
        }
    }
}

/// Candidate split transaction: weight edits, insertions, and retype log.
pub(super) struct Tx {
    pub(super) weights: Vec<(usize, Placement)>,
    pub(super) inserted_at: Vec<NodeId>,
    pub(super) inserted_pos: Vec<usize>,
    pub(super) retype: RetypeUndo,
    pub(super) orig_out_rep: Vec<bool>,
}

impl Tx {
    pub(super) fn begin(g: &Graph) -> Self {
        let orig_out_rep = g
            .entries
            .iter()
            .flat_map(|e| &e.outputs)
            .map(|o| g.node(o.node).ty.placement == Placement::Replicated)
            .collect();
        Self {
            weights: Vec::new(),
            inserted_at: Vec::new(),
            inserted_pos: Vec::new(),
            retype: RetypeUndo::default(),
            orig_out_rep,
        }
    }

    /// Changes weight `w`'s placement, saving its original placement once.
    pub(super) fn set_weight(&mut self, g: &mut Graph, w: usize, placement: Placement) {
        if g.weights[w].ty.placement == placement {
            return;
        }
        if !self.weights.iter().any(|&(idx, _)| idx == w) {
            self.weights.push((w, g.weights[w].ty.placement));
        }
        g.weights[w].ty.placement = placement;
    }

    /// Original placement of `w` before this transaction.
    pub(super) fn orig_weight(&self, g: &Graph, w: usize) -> Placement {
        self.weights
            .iter()
            .find(|&&(idx, _)| idx == w)
            .map_or(g.weights[w].ty.placement, |&(_, p)| p)
    }

    /// Weights whose placement currently differs from before this transaction.
    pub(super) fn claimed(&self, g: &Graph) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .weights
            .iter()
            .filter_map(|&(w, orig)| (g.weights[w].ty.placement != orig).then_some(w))
            .collect();
        out.sort_unstable();
        out
    }

    /// Inserts `node` after `at`, updating `uses` and undo log.
    pub(super) fn insert_after(
        &mut self,
        g: &mut Graph,
        uses: &mut Vec<u32>,
        at: NodeId,
        node: Node,
    ) {
        let new = at.0 as usize + 1;
        super::insert(g, at, node);
        let old = uses[at.0 as usize];
        uses[at.0 as usize] = 1;
        uses.insert(new, old);
        for p in &mut self.inserted_pos {
            if *p >= new {
                *p += 1;
            }
        }
        self.inserted_at.push(at);
        self.inserted_pos.push(new);
    }

    /// Where node `n` from before this transaction sits now.
    pub(super) fn moved(&self, n: NodeId) -> NodeId {
        let mut pos = self.inserted_pos.clone();
        pos.sort_unstable();
        let mut at = n.0 as usize;
        for p in pos {
            if p <= at {
                at += 1;
            }
        }
        NodeId(at as u32)
    }

    /// First entry output that lost replicated placement.
    pub(super) fn lost_rep_out(&self, g: &Graph) -> Option<usize> {
        g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .zip(&self.orig_out_rep)
            .find(|(now, was_rep)| {
                **was_rep && g.node(now.node).ty.placement != Placement::Replicated
            })
            .map(|(now, _)| now.node.0 as usize)
    }

    /// Rolls back retype edits, node insertions, and weight edits.
    pub(super) fn rollback(mut self, g: &mut Graph, uses: &mut Vec<u32>) {
        self.retype.restore(g);
        for at in self.inserted_at.into_iter().rev() {
            undo_insert(g, uses, at);
        }
        for (w, orig) in self.weights.into_iter().rev() {
            g.weights[w].ty.placement = orig;
        }
    }
}

/// Exact inverse of `super::insert` and its `uses` update.
fn undo_insert(g: &mut Graph, uses: &mut Vec<u32>, at: NodeId) {
    let new = NodeId(at.0 + 1);
    let restored = uses.remove(new.0 as usize);
    uses[at.0 as usize] = restored;
    g.nodes.remove(new.0 as usize);
    let unshift = |n: &mut NodeId| {
        if *n == new {
            *n = at;
        } else if *n > new {
            n.0 -= 1;
        }
    };
    for n in &mut g.nodes[new.0 as usize..] {
        n.args.iter_mut().for_each(unshift);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| unshift(&mut o.node));
    }
    for r in &mut g.regions {
        if r.start > new {
            r.start.0 -= 1;
        }
        if r.end > new {
            r.end.0 -= 1;
        }
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(unshift);
    }
}

/// In-place equivalent of `super::settle` on an already-retyped `tx`.
pub(super) fn settle_tx(
    g: &mut Graph,
    tx: &mut Tx,
    initial: Result<(), (usize, TypeError)>,
    need_split: Option<NodeId>,
    fast: bool,
) -> Result<(), TypeError> {
    let first_weights: Vec<(usize, Placement)> = tx
        .weights
        .iter()
        .map(|&(w, _)| (w, g.weights[w].ty.placement))
        .collect();
    let restore_first = |g: &mut Graph, tx: &mut Tx| -> Result<(), TypeError> {
        tx.retype.restore(g);
        for &(w, p) in &first_weights {
            g.weights[w].ty.placement = p;
        }
        let claimed = tx.claimed(g);
        retype_tx(g, &claimed, &tx.inserted_pos, &mut tx.retype, fast).map_err(|(_, e)| e)
    };
    let mut cur = initial;
    loop {
        let fail_at = match cur {
            Ok(()) => {
                if let Some(head_in) = need_split
                    && g.node(head_in).ty.placement == Placement::Replicated
                {
                    return restore_first(g, tx);
                }
                match tx.lost_rep_out(g) {
                    Some(at) => at,
                    None => return Ok(()),
                }
            }
            Err((at, _)) => at,
        };
        let mut reverted = false;
        for w in feeders(g, fail_at) {
            let orig = tx.orig_weight(g, w as usize);
            reverted |= std::mem::replace(&mut g.weights[w as usize].ty.placement, orig) != orig;
        }
        if !reverted {
            return restore_first(g, tx);
        }
        tx.retype.restore(g);
        let claimed = tx.claimed(g);
        cur = retype_tx(g, &claimed, &tx.inserted_pos, &mut tx.retype, fast);
    }
}

/// Commits `tx` if it fits `fit`, else rolls back.
#[allow(clippy::too_many_arguments)]
pub(super) fn adopt_tx(
    g: &mut Graph,
    uses: &mut Vec<u32>,
    mut tx: Tx,
    res: Result<(), TypeError>,
    fit: &Fit,
    min_part: usize,
    whole: Option<&mut Vec<Whole>>,
    fast: bool,
    base_clean: bool,
) -> bool {
    let claimed = tx.claimed(g);
    let route_ok = |g: &Graph, touched: &[(usize, TensorType)]| -> Result<(), String> {
        let is_ep = |p: Placement| matches!(p, Placement::Group { .. } | Placement::GroupEp { .. });
        let need_check = !base_clean
            || touched
                .iter()
                .any(|(i, old)| is_ep(g.nodes[*i].ty.placement) || is_ep(old.placement));
        if need_check {
            crate::verify::check_routes(g).map_err(|e| e.to_string())
        } else {
            Ok(())
        }
    };
    let check_misfit = |g: &Graph, touched: &[(usize, TensorType)]| {
        if base_clean {
            misfit_touched(g, touched, fit)
        } else {
            misfit(g, fit)
        }
    };
    let why = match res {
        Ok(()) if tx.lost_rep_out(g).is_some() => "split leaves non-replicated output".into(),
        Ok(()) => match route_ok(g, &tx.retype.nodes) {
            Err(e) => e,
            Ok(()) => match check_misfit(g, &tx.retype.nodes) {
                None if meets_min(g, &claimed, fit.parts, min_part) => {
                    return true;
                }
                err => {
                    if try_ragged_tx(g, &mut tx, &claimed, fit, min_part, fast, base_clean) {
                        return true;
                    }
                    err.unwrap_or_else(|| format!("split below minimum width {min_part}"))
                }
            },
        },
        Err(e) => e.to_string(),
    };
    tx.rollback(g, uses);
    if let Some(whole) = whole {
        for w in claimed {
            whole.push(Whole {
                weight: w as u32,
                why: why.clone(),
            });
        }
    }
    false
}

/// Counts node argument references to every node in `g`.
pub(super) fn count_uses(g: &Graph) -> Vec<u32> {
    let mut uses = vec![0u32; g.nodes.len()];
    for n in &g.nodes {
        for &a in &n.args {
            uses[a.0 as usize] += 1;
        }
    }
    uses
}

/// Marks every entry or region output node in `g`.
pub(super) fn boundary_flags(g: &Graph) -> Vec<bool> {
    let mut flags = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        flags[o.node.0 as usize] = true;
    }
    for &o in g.regions.iter().flat_map(|r| &r.outputs) {
        flags[o.0 as usize] = true;
    }
    flags
}

/// Whether `g` already matches `infer` on every node.
pub(super) fn is_typed(g: &Graph) -> bool {
    let mut kept: Vec<Placement> = g.kept.iter().map(|k| k.placement).collect();
    let mut args = Vec::with_capacity(8);
    for (i, n) in g.nodes.iter().enumerate() {
        if let Some((k, p)) = kept_update(g, i)
            && kept[k] != p
        {
            return false;
        }
        if let Op::GroupIndex(gi) = n.op
            && let (Some(rk), Some(gk)) = (gi.raw_state, gi.group_cache)
            && (kept[rk as usize] != Placement::Replicated
                || kept[gk as usize] != Placement::Replicated)
        {
            return false;
        }
        if let Op::Qsa(qsa) = n.op
            && let Some(bk) = qsa.block_cache
            && kept[bk as usize] != Placement::Replicated
        {
            return false;
        }
        args.clear();
        for a in &n.args {
            if a.0 as usize >= i {
                return false;
            }
            args.push(&g.nodes[a.0 as usize].ty);
        }
        match infer(g, &n.op, &args) {
            Ok(ty) if ty == n.ty => {}
            _ => return false,
        }
        if let Some((k, p)) = kept_update(g, i) {
            kept[k] = p;
        }
    }
    true
}

fn kept_update(g: &Graph, i: usize) -> Option<(usize, Placement)> {
    match g.nodes[i].op {
        Op::Append(k) => {
            let rows = g.node(g.nodes[i].args[0]).ty.placement;
            let p = match rows {
                Placement::Split { axis, groups } => Placement::Split {
                    axis: axis + 1,
                    groups,
                },
                Placement::Owned { .. } => g.kept[k as usize].placement,
                other => other,
            };
            Some((k as usize, p))
        }
        Op::Conv(c) => c.state.map(|k| {
            let p = match g.node(g.nodes[i].args[0]).ty.placement {
                Placement::Split { axis: 1, groups } => Placement::Split { axis: 2, groups },
                Placement::Owned { .. } => g.kept[k as usize].placement,
                other => other,
            };
            (k as usize, p)
        }),
        Op::Delta(d) => d
            .state
            .map(|k| (k as usize, g.node(g.nodes[i].args[2]).ty.placement)),
        Op::Ssm(s) => s
            .state
            .map(|k| (k as usize, g.node(g.nodes[i].args[0]).ty.placement)),
        _ => None,
    }
}

fn op_kept_indices(op: &Op) -> [Option<usize>; 2] {
    match op {
        Op::Append(k) => [Some(*k as usize), None],
        Op::Conv(c) => [c.state.map(|k| k as usize), None],
        Op::Delta(d) => [d.state.map(|k| k as usize), None],
        Op::Ssm(s) => [s.state.map(|k| k as usize), None],
        Op::GroupIndex(gi) => [
            gi.raw_state.map(|k| k as usize),
            gi.group_cache.map(|k| k as usize),
        ],
        Op::Qsa(qsa) => [qsa.block_cache.map(|k| k as usize), None],
        _ => [None, None],
    }
}

fn op_reads_dirty_kept(op: &Op, dirty_kept: &[bool]) -> bool {
    op_kept_indices(op)
        .into_iter()
        .flatten()
        .any(|k| dirty_kept.get(k).copied().unwrap_or(false))
}

/// Retypes incrementally when `fast`, else retypes every node.
pub(super) fn retype_tx(
    g: &mut Graph,
    changed_weights: &[usize],
    inserted_pos: &[usize],
    undo: &mut RetypeUndo,
    fast: bool,
) -> Result<(), (usize, TypeError)> {
    if fast {
        return retype_dirty(g, changed_weights, inserted_pos, undo);
    }
    debug_assert!(undo.nodes.is_empty() && undo.kept.is_empty());
    for i in 0..g.nodes.len() {
        let old_ty = g.nodes[i].ty.clone();
        let kept_slots = op_kept_indices(&g.nodes[i].op);
        let old_kept: [Option<(usize, Placement)>; 2] =
            kept_slots.map(|slot| slot.map(|k| (k, g.kept[k].placement)));
        let res = retype_node(g, i);
        for (k, prev) in old_kept.into_iter().flatten() {
            if g.kept[k].placement != prev && !undo.kept.iter().any(|&(idx, _)| idx == k) {
                undo.kept.push((k, prev));
            }
        }
        if let Err(e) = res {
            return Err((i, e));
        }
        undo.nodes.push((i, old_ty));
    }
    Ok(())
}

/// Retypes only nodes reachable from `changed_weights` or `inserted_pos`.
fn retype_dirty(
    g: &mut Graph,
    changed_weights: &[usize],
    inserted_pos: &[usize],
    undo: &mut RetypeUndo,
) -> Result<(), (usize, TypeError)> {
    debug_assert!(undo.nodes.is_empty() && undo.kept.is_empty());
    let n = g.nodes.len();
    if changed_weights.is_empty() && inserted_pos.is_empty() {
        return Ok(());
    }
    let mut dirty_node = vec![false; n];
    let mut min_start = n;
    for &pos in inserted_pos {
        dirty_node[pos] = true;
        min_start = min_start.min(pos);
    }
    if !changed_weights.is_empty() {
        let mask = (changed_weights.len() > 16).then(|| {
            let mut m = vec![false; g.weights.len()];
            for &w in changed_weights {
                m[w] = true;
            }
            m
        });
        for (i, node) in g.nodes.iter().enumerate() {
            if let Op::Weight(w) = node.op {
                let hit = match &mask {
                    Some(m) => m[w as usize],
                    None => changed_weights.contains(&(w as usize)),
                };
                if hit {
                    dirty_node[i] = true;
                    min_start = min_start.min(i);
                }
            }
        }
    }
    if min_start >= n {
        return Ok(());
    }
    let mut dirty_kept = vec![false; g.kept.len()];
    for i in min_start..n {
        let is_seed = dirty_node[i];
        let is_inserted = inserted_pos.contains(&i);
        let needs = is_seed
            || op_reads_dirty_kept(&g.nodes[i].op, &dirty_kept)
            || g.nodes[i].args.iter().any(|a| dirty_node[a.0 as usize]);
        if !needs {
            continue;
        }
        let old_ty = g.nodes[i].ty.clone();
        let kept_slots = op_kept_indices(&g.nodes[i].op);
        let old_kept: [Option<(usize, Placement)>; 2] =
            kept_slots.map(|slot| slot.map(|k| (k, g.kept[k].placement)));
        let res = retype_node(g, i);
        for (k, prev) in old_kept.into_iter().flatten() {
            if g.kept[k].placement != prev {
                if !undo.kept.iter().any(|&(idx, _)| idx == k) {
                    undo.kept.push((k, prev));
                }
                dirty_kept[k] = true;
            }
        }
        if let Err(e) = res {
            return Err((i, e));
        }
        let changed = g.nodes[i].ty != old_ty;
        undo.nodes.push((i, old_ty));
        dirty_node[i] = is_inserted || changed;
    }
    Ok(())
}

/// Checks `fit` only on nodes touched by `retype_dirty`.
pub(super) fn misfit_touched(
    g: &Graph,
    touched: &[(usize, TensorType)],
    fit: &Fit,
) -> Option<String> {
    for &(i, _) in touched {
        if let Some(why) = misfit_node(g, &g.nodes[i], fit) {
            return Some(why);
        }
    }
    None
}

/// Default weight elements (`N * K`) to amortize `AllGather`.
pub const DEFAULT_MIN_GATHER_ELEMS: usize = 3_500_000;
/// Minimum input width (`K`) for column-sharding a replicated matmul.
const MIN_GATHER_K: usize = 1024;
/// Minimum per-rank output width (`N_r`) for column-sharding a replicated matmul.
pub(super) const MIN_GATHER_PART: usize = 64;

/// Whether `id` is an entry or region output.
pub(super) fn is_boundary(g: &Graph, id: NodeId) -> bool {
    g.entries
        .iter()
        .flat_map(|e| &e.outputs)
        .any(|o| o.node == id)
        || g.regions.iter().flat_map(|r| &r.outputs).any(|&o| o == id)
}

/// Whether only `reader` reads `id`, excluding boundaries.
fn lone_use_fast(g: &Graph, uses: &[u32], boundary: &[bool], id: NodeId, reader: NodeId) -> bool {
    if boundary[id.0 as usize] {
        return false;
    }
    let in_reader = g.node(reader).args.iter().filter(|&&a| a == id).count() as u32;
    uses[id.0 as usize] == in_reader
}

/// Whether `id` is a sum read only by `reader`.
fn lone_sum_fast(g: &Graph, uses: &[u32], boundary: &[bool], id: NodeId, reader: NodeId) -> bool {
    g.node(id).op == Op::Row(Row(vec![Stage::AllReduce]))
        && lone_use_fast(g, uses, boundary, id, reader)
}

type SumBranch = (NodeId, Option<(NodeId, usize)>, NodeId);

/// Partial operand inside `id`, walking linear replicated ops.
fn sum_branch_fast(
    g: &Graph,
    uses: &[u32],
    boundary: &[bool],
    id: NodeId,
    reader: NodeId,
) -> Option<SumBranch> {
    if lone_sum_fast(g, uses, boundary, id, reader) {
        return Some((g.node(id).args[0], None, id));
    }
    let (mut cur, mut parent) = (id, reader);
    while lone_use_fast(g, uses, boundary, cur, parent) {
        let node = g.node(cur);
        let [x, y] = node.args[..] else {
            return None;
        };
        let (next, slot) = match &node.op {
            Op::Row(r)
                if r.0 == [Stage::Mul] && g.node(y).ty.placement == Placement::Replicated =>
            {
                (x, 0)
            }
            Op::Row(r)
                if r.0 == [Stage::Mul] && g.node(x).ty.placement == Placement::Replicated =>
            {
                (y, 1)
            }
            Op::Matmul if g.node(y).ty.placement == Placement::Replicated => (x, 0),
            _ => return None,
        };
        if lone_sum_fast(g, uses, boundary, next, cur) {
            return Some((g.node(next).args[0], Some((cur, slot)), next));
        }
        (parent, cur) = (cur, next);
    }
    None
}

/// Keeps the node after `id` outside regions ending there.
pub(super) fn leave_region(g: &mut Graph, id: NodeId) {
    let new = NodeId(id.0 + 1);
    let end = NodeId(new.0 + 1);
    let stuck: Vec<_> = g
        .regions
        .iter()
        .filter(|r| r.end == end && r.outputs != [new])
        .map(|r| r.start)
        .collect();
    for r in &mut g.regions {
        if r.outputs == [new] && r.end == end && !stuck.iter().any(|&s| r.start <= s) {
            r.outputs = vec![id];
            r.end = new;
        }
    }
}

/// Two sums an add reads become one, after any region.
pub(super) fn merge(g: &Graph) -> Graph {
    let mut g = g.clone();
    let mut uses = count_uses(&g);
    let mut boundary = boundary_flags(&g);
    let (add, mut merged, mut at) = (Op::Row(Row(vec![Stage::Add])), false, 0);
    while at < g.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let [a, b] = g.node(id).args[..] else {
            continue;
        };
        if g.node(id).op != add || a == b {
            continue;
        }
        let (Some((pa, ma, ara)), Some((pb, mb, arb))) = (
            sum_branch_fast(&g, &uses, &boundary, a, id),
            sum_branch_fast(&g, &uses, &boundary, b, id),
        ) else {
            continue;
        };
        let numerics = g.node(ara).numerics;
        if numerics != g.node(arb).numerics {
            continue;
        }
        let rewire = |g: &mut Graph,
                      uses: &mut [u32],
                      orig: NodeId,
                      p: NodeId,
                      m: Option<(NodeId, usize)>,
                      ar: NodeId| match m {
            Some((op, slot)) => {
                let prev = g.nodes[op.0 as usize].args[slot];
                uses[prev.0 as usize] -= 1;
                uses[p.0 as usize] += 1;
                g.nodes[op.0 as usize].args[slot] = p;
                orig
            }
            None => {
                uses[ar.0 as usize] -= 1;
                uses[p.0 as usize] += 1;
                p
            }
        };
        let arg_a = rewire(&mut g, &mut uses, a, pa, ma, ara);
        let arg_b = rewire(&mut g, &mut uses, b, pb, mb, arb);
        g.nodes[at - 1].args = vec![arg_a, arg_b];
        insert_sum(&mut g, id, numerics);
        let new = id.0 as usize + 1;
        let old_u = uses[id.0 as usize];
        uses[id.0 as usize] = 1;
        uses.insert(new, old_u);
        let was_b = boundary[id.0 as usize];
        boundary[id.0 as usize] = false;
        boundary.insert(new, was_b);
        leave_region(&mut g, id);
        if g.regions.iter().any(|r| r.outputs.contains(&id)) {
            boundary[id.0 as usize] = true;
            let new_id = NodeId(new as u32);
            boundary[new] = is_boundary(&g, new_id);
        }
        merged = true;
        at += 1;
    }
    if merged {
        refresh_regions(&mut g);
    }
    g
}

/// Refreshes every region's input list after rewiring.
pub(super) fn refresh_regions(g: &mut Graph) {
    for r in 0..g.regions.len() {
        let (s, e) = (g.regions[r].start, g.regions[r].end);
        g.regions[r].inputs = g.reads(s, e);
    }
}

/// Whether weight `wi` is read once and not exported.
fn sole_weight(g: &Graph, wi: u32) -> bool {
    let uses = g
        .nodes
        .iter()
        .filter(|n| n.args.iter().any(|&arg| g.node(arg).op == Op::Weight(wi)))
        .count();
    let exported = g
        .nodes
        .iter()
        .enumerate()
        .any(|(i, n)| n.op == Op::Weight(wi) && is_boundary(g, NodeId(i as u32)));
    uses == 1 && !exported
}

/// Whether `a` and `b` belong to the exact same regions.
fn same_regions(g: &Graph, a: NodeId, b: NodeId) -> bool {
    g.regions.iter().all(|r| {
        let in_a = r.start <= a && a < r.end;
        let in_b = r.start <= b && b < r.end;
        in_a == in_b
    })
}

/// Sole unary activation reader of `id`, if any.
fn sole_unary_act(g: &Graph, id: NodeId) -> Option<NodeId> {
    if is_boundary(g, id) {
        return None;
    }
    let mut hit = None;
    for (i, n) in g.nodes.iter().enumerate() {
        if !n.args.contains(&id) {
            continue;
        }
        if hit.is_some() {
            return None;
        }
        hit = Some(NodeId(i as u32));
    }
    let u = hit?;
    if !same_regions(g, id, u) {
        return None;
    }
    match &g.node(u).op {
        Op::Row(r) if matches!(r.0.as_slice(), [Stage::Act(_)]) && g.node(u).args == [id] => {
            Some(u)
        }
        _ => None,
    }
}

/// K-shards replicated matmuls added into an existing `AllReduce`.
pub(super) fn split_summed_k(out: &mut Graph, fit: &Fit, mut fast: bool, mut base_clean: bool) {
    if fit.parts.ranks() <= 1 {
        return;
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    let mut uses = count_uses(out);
    let mut boundary = boundary_flags(out);
    let mut w_uses = vec![0u32; out.weights.len()];
    let mut w_exported = vec![false; out.weights.len()];
    for (i, n) in out.nodes.iter().enumerate() {
        if let Op::Weight(w) = n.op
            && boundary[i]
        {
            w_exported[w as usize] = true;
        }
        for (idx, &arg) in n.args.iter().enumerate() {
            if let Op::Weight(w) = out.node(arg).op
                && n.args[..idx]
                    .iter()
                    .all(|&prev| out.node(prev).op != Op::Weight(w))
            {
                w_uses[w as usize] += 1;
            }
        }
    }
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = out.node(id);
        let [a, b] = node.args[..] else {
            continue;
        };
        if node.op != add || a == b {
            continue;
        }
        let pick = match (
            sum_branch_fast(out, &uses, &boundary, a, id),
            sum_branch_fast(out, &uses, &boundary, b, id),
        ) {
            (None, Some((_, _, ar))) => Some((a, ar)),
            (Some((_, _, ar)), None) => Some((b, ar)),
            _ => None,
        };
        let Some((mm, ar)) = pick else {
            continue;
        };
        let mnode = out.node(mm);
        if mnode.op != Op::Matmul
            || !lone_use_fast(out, &uses, &boundary, mm, id)
            || out.node(mnode.args[0]).ty.placement != Placement::Replicated
            || !whole_weight(out, mnode.args[1], 2)
            || overlay_weight(out, mnode.args[1])
        {
            continue;
        }
        let Op::Weight(wi) = out.node(mnode.args[1]).op else {
            continue;
        };
        if w_uses[wi as usize] != 1 || w_exported[wi as usize] {
            continue;
        }
        let numerics = out.node(ar).numerics;
        let mut tx = Tx::begin(out);
        tx.set_weight(out, wi as usize, Placement::split(1));
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![mm],
            ty: out.node(mm).ty.clone(),
            numerics,
        };
        tx.insert_after(out, &mut uses, mm, sum);
        let res = retype_tx(out, &[wi as usize], &tx.inserted_pos, &mut tx.retype, fast)
            .map_err(|(_, e)| e);
        if adopt_tx(out, &mut uses, tx, res, fit, 0, None, fast, base_clean) {
            fast = true;
            base_clean = true;
            let new = mm.0 as usize + 1;
            let was_b = boundary[mm.0 as usize];
            boundary[mm.0 as usize] = false;
            boundary.insert(new, was_b);
            at += 1;
        }
    }
}

/// Whether `target` reaches an entry output through reshapes only.
fn reaches_entry_out(g: &Graph, target: NodeId) -> bool {
    g.entries.iter().flat_map(|e| &e.outputs).any(|o| {
        let mut cur = o.node;
        loop {
            if cur == target {
                return true;
            }
            match &g.node(cur).op {
                Op::View(crate::node::View::Reshape(_)) => cur = g.node(cur).args[0],
                _ => return false,
            }
        }
    })
}

/// Whether `mm` feeds a fusible bias or rotation.
fn feeds_fused_tail(g: &Graph, mm: NodeId) -> bool {
    g.nodes.iter().any(|n| {
        let Op::Row(r) = &n.op else {
            return false;
        };
        if n.args.first() != Some(&mm) {
            return false;
        }
        (matches!(r.0.first(), Some(Stage::Add))
            && n.args.get(1).is_some_and(|&b| g.node(b).ty.rank() == 1))
            || r.0.iter().any(|s| matches!(s, Stage::Hadamard { .. }))
    })
}

/// Splits axis 0, preferring 32-element groups accepted by fit.
pub(super) fn place_gather(g: &mut Graph, weight: NodeId, fit: &Fit) {
    let Op::Weight(wi) = g.node(weight).op else {
        return;
    };
    let sizes = g.weights[wi as usize]
        .ty
        .shape
        .0
        .iter()
        .map(|d| poly(&g.dims, d).ok()?.as_const().map(|v| v as usize))
        .collect::<Option<Vec<_>>>();
    let Some(sizes) = sizes else {
        place(g, weight, 0);
        return;
    };
    let n = sizes[0];
    let ranks = fit.parts.ranks();
    if n.is_multiple_of(32)
        && !fit
            .parts
            .split_counts(n, 0)
            .is_some_and(|cs| cs.iter().all(|c| c.is_multiple_of(32)))
    {
        let g32 = n / 32;
        if g32 >= ranks
            && g32 <= u32::MAX as usize
            && fit
                .parts
                .split_counts(n, g32 as u32)
                .is_some_and(|cs| cs.iter().all(|&c| c > 0 && (fit.shares)(wi, &sizes, 0, c)))
        {
            g.weights[wi as usize].ty.placement = Placement::Split {
                axis: 0,
                groups: g32 as u32,
            };
            return;
        }
    }
    place(g, weight, 0);
}

fn place(g: &mut Graph, weight: NodeId, axis: u32) {
    let Op::Weight(w) = g.node(weight).op else {
        unreachable!("checked by whole_weight")
    };
    g.weights[w as usize].ty.placement = Placement::split(axis);
}

/// Column-shards large remaining replicated matmuls with `AllGather`.
pub(super) fn gather_heavy(out: &mut Graph, fit: &Fit, whole: &mut Vec<Whole>) {
    if fit.parts.ranks() <= 1 {
        return;
    }
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = out.node(id);
        if node.op != Op::Matmul
            || node.ty.placement != Placement::Replicated
            || out.node(node.args[0]).ty.placement != Placement::Replicated
            || !whole_weight(out, node.args[1], 2)
            || overlay_weight(out, node.args[1])
        {
            continue;
        }
        let w = node.args[1];
        let Op::Weight(wi) = out.node(w).op else {
            continue;
        };
        if !sole_weight(out, wi)
            || matches!(
                out.weights[wi as usize].path.as_slice(),
                [PathSeg::Field(f)] if f == "head"
            )
        {
            continue;
        }
        let shape = &out.weights[wi as usize].ty.shape.0;
        let (Some(n), Some(k)) = (
            poly(&out.dims, &shape[0]).ok().and_then(|p| p.as_const()),
            poly(&out.dims, &shape[1]).ok().and_then(|p| p.as_const()),
        ) else {
            continue;
        };
        let (n, k) = (n as usize, k as usize);
        if k < MIN_GATHER_K || n.checked_mul(k).is_none_or(|e| e < fit.min_gather) {
            continue;
        }
        let gather_at = sole_unary_act(out, id).unwrap_or(id);
        if reaches_entry_out(out, gather_at) || (gather_at == id && feeds_fused_tail(out, id)) {
            continue;
        }
        let mut tried = out.clone();
        place_gather(&mut tried, w, fit);
        let joined = Node {
            op: Op::Row(Row(vec![Stage::AllGather])),
            args: vec![gather_at],
            ty: tried.node(gather_at).ty.clone(),
            numerics: Some(Numerics::default()),
        };
        insert(&mut tried, gather_at, joined);
        if adopt(out, tried, fit, MIN_GATHER_PART, None) && gather_at == id {
            at += 1;
        }
    }
    whole.retain(|w| out.weights[w.weight as usize].ty.placement == Placement::Replicated);
}

/// The weights `at` reads, through any ops.
pub(super) fn feeders(g: &Graph, at: usize) -> Vec<u32> {
    let mut found = Vec::new();
    let mut pending = vec![NodeId(at as u32)];
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        match g.node(n).op {
            Op::Weight(w) => found.push(w),
            _ => pending.extend(g.node(n).args.iter().copied()),
        }
    }
    found
}

/// Whether `args` add an overlay matmul branch.
pub(super) fn overlay_add(g: &Graph, args: &[NodeId]) -> bool {
    args.iter().any(|&a| {
        let n = g.node(a);
        n.op == Op::Matmul && n.args.get(1).is_some_and(|&w| overlay_weight(g, w))
    })
}
