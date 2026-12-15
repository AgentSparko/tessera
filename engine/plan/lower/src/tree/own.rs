//! Owned rows, rotated weights, kept state, ring size.

use crate::Extent;
use crate::Share;
use crate::form::{BF16_FORM, F32_FORM, Load, writable};
use crate::select::Home;
use crate::tree::{Node, RING_CHUNK, T, Term, Tree};
use crate::{Error, Size, Unsupported};
use std::collections::HashMap;
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{
    DimExpr, DimName, EpPart, Graph, Mask, NodeId, Op, Outer, Parts, Placement, Select, Stage, View,
};
use tessera_mem::form::{MLA_LATENT, MLA_ROPE, MLA_WIDTH};

/// Ring capacity and window size for sliding-window kept `index`.
pub(super) fn ring_read_back(op: &Op, pos: usize) -> Option<usize> {
    match op {
        Op::Attend(a) if a.ragged && !a.picked && matches!(pos, 1 | 2) => match a.mask {
            Mask::Back(back) => Some(back as usize),
            _ => None,
        },
        Op::Hca(h) if h.state.is_some() && pos == 1 => Some(h.window.saturating_sub(1) as usize),
        Op::DualAttend(d) if d.ragged && pos == 1 => Some(d.window.saturating_sub(1) as usize),
        _ => None,
    }
}

pub(crate) fn sliding_ring_window(g: &Graph, index: u32, cap: usize) -> Option<(usize, usize)> {
    let k = g.kept.get(index as usize)?;
    let DimExpr::Dim(axis) = k.shape.0.get(1)? else {
        return None;
    };
    let context = g.dims.iter().find(|d| d.name == *axis)?.size.max() as usize;
    let appends: Vec<NodeId> = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Append(index))
        .map(|(i, _)| NodeId(i as u32))
        .collect();
    if appends.is_empty() {
        return None;
    }
    let mut max_back: Option<usize> = None;
    for n in &g.nodes {
        for (pos, a) in n.args.iter().enumerate() {
            if appends.contains(a) {
                let b = ring_read_back(&n.op, pos)?;
                max_back = Some(max_back.map_or(b, |m| m.max(b)));
            }
        }
    }
    let window = max_back? + 1;
    let rows_max = g
        .dims
        .iter()
        .find(|d| d.name == DimName::Rows)
        .map_or(cap, |d| d.size.max() as usize);
    let raw = window + rows_max.min(cap);
    let ring = if rows_max < 64 {
        raw
    } else {
        raw.next_multiple_of(64)
    };
    (ring < context).then_some((ring, window))
}

/// Ring capacity for sliding-window kept `index`, if smaller than context.
pub fn sliding_ring(g: &Graph, index: u32) -> Option<usize> {
    sliding_ring_window(g, index, RING_CHUNK).map(|(ring, _)| ring)
}

/// Max tokens written past a boundary before sliding rings wrap.
pub fn sliding_ring_slack(g: &Graph) -> usize {
    let mut slack = usize::MAX;
    for i in 0..g.kept.len() as u32 {
        if let Some((ring, window)) = sliding_ring_window(g, i, RING_CHUNK) {
            slack = slack.min(ring.saturating_sub(window));
        }
    }
    slack
}

/// Restricts split or group axes of `extents` to this rank.
pub(crate) fn split_extents(
    n: &tessera_graph::Node,
    extents: &mut [Extent],
    parts: &Parts,
    rank: u32,
) -> Result<Option<Share>, Error> {
    if parts.ranks() <= 1 {
        return Ok(None);
    }
    /// Narrows fixed axis `a` to the part `part` picks.
    fn take(
        extents: &mut [Extent],
        a: usize,
        part: impl FnOnce(usize) -> Option<(usize, usize)>,
    ) -> Option<[usize; 3]> {
        let whole = extents[a].most();
        let fixed = extents[a] == Extent::Fixed(whole);
        let (first, count) = part(whole).filter(|_| fixed)?;
        extents[a] = Extent::Fixed(count);
        Some([first, count, whole])
    }
    fn share(axis: u32, [first, count, whole]: [usize; 3], extents: &[Extent]) -> Share {
        let inner = extents[axis as usize + 1..]
            .iter()
            .map(Extent::most)
            .product();
        Share {
            axis,
            first,
            count,
            whole,
            inner,
            outer_axis: None,
        }
    }
    let bad = |ax| {
        Error::from(Size::Split {
            axis: ax,
            shape: n.ty.shape.clone(),
            parts: parts.clone(),
        })
    };
    let r = rank as usize;
    let fits = |&(f, c): &(usize, usize)| u32::try_from(f).is_ok() && u32::try_from(c).is_ok();
    let outer = |extents: &mut [Extent], tp| {
        take(extents, 0, |w| parts.group_outer(w, tp, r).filter(fits)).ok_or_else(|| bad(0))
    };
    let got = match n.ty.placement {
        Placement::Split { axis, groups } => {
            let a = axis as usize;
            let got = take(extents, a, |w| parts.split_part(w, groups, r)).ok_or_else(|| bad(a))?;
            share(axis, got, extents)
        }
        Placement::Overlap { extra } => {
            let got =
                take(extents, 0, |w| parts.overlap_part(w, extra, r)).ok_or_else(|| bad(0))?;
            share(0, got, extents)
        }
        Placement::Group {
            axis,
            tp,
            outer: side,
            groups,
        } => {
            let a = axis as usize;
            let (_, tp_rank, _) = parts.group(tp, r).ok_or_else(|| bad(a))?;
            let even = Parts::even(tp as usize);
            let got = take(extents, a, |w| even.split_part(w, groups, tp_rank));
            let got = got.ok_or_else(|| bad(a))?;
            let outer_axis = match side == Outer::Split {
                true => Some(outer(extents, tp)?),
                false => None,
            };
            Share {
                outer_axis,
                ..share(axis, got, extents)
            }
        }
        Placement::GroupEp {
            tp,
            kind: EpPart::Split,
        } => share(0, outer(extents, tp)?, extents),
        _ => return Ok(None),
    };
    Ok(Some(got))
}

/// Restricts the owned axis of `extents` to this rank's share.
pub(crate) fn own_extents(
    n: &tessera_graph::Node,
    extents: &mut [Extent],
    parts: &Parts,
    rank: u32,
) -> Result<(), Error> {
    let Placement::Owned { axis } = n.ty.placement else {
        return Ok(());
    };
    if parts.ranks() <= 1 {
        return Ok(());
    }
    let a = axis as usize;
    let whole = extents[a].most();
    let fixed = extents[a] == Extent::Fixed(whole);
    let (_, count) = parts.rows(whole, rank as usize);
    if !fixed || count == 0 {
        return Err(Size::Split {
            axis: a,
            shape: n.ty.shape.clone(),
            parts: parts.clone(),
        }
        .into());
    }
    extents[a] = Extent::Fixed(count);
    Ok(())
}

/// Slices `slot` on axis 0, pushing through rank-1 row gathers.
pub(crate) fn slice_axis0(
    tree: &mut Tree<'_>,
    slot: T,
    first: usize,
    count: usize,
    sliced: &mut HashMap<(T, usize, usize), T>,
) -> T {
    let key = (slot, first, count);
    if let Some(&t) = sliced.get(&key) {
        return t;
    }
    let src = tree.node(slot).clone();
    let whole = src.shape[0];
    let mut extents = src.extents;
    extents[0] = Extent::Fixed(count);
    let shape = extents.iter().map(Extent::most).collect();
    let (term, args) = if src.term == Term::Op(Op::Select(Select::Gather))
        && tree.node(src.args[1]).shape.first() == Some(&whole)
    {
        let cut_ids = slice_axis0(tree, src.args[1], first, count, sliced);
        (src.term, vec![src.args[0], cut_ids])
    } else {
        let view = View::Slice {
            axis: 0,
            start: DimExpr::Const(first as u64),
            len: DimExpr::Const(count as u64),
        };
        (Term::Op(Op::View(view)), vec![slot])
    };
    let node = Node::new(term, args, (shape, extents), src.form, src.from);
    let t = tree.add(node, None);
    sliced.insert(key, t);
    t
}

/// Slices replicated args matching an owned arg's leading axis.
pub(crate) fn slice_owned_args(
    tree: &mut Tree<'_>,
    g: &Graph,
    n: &tessera_graph::Node,
    args: &mut [T],
    sliced: &mut HashMap<(T, usize, usize), T>,
) {
    if tree.parts.ranks() <= 1 {
        return;
    }
    let owned = n
        .args
        .iter()
        .find(|a| g.node(**a).ty.placement == Placement::Owned { axis: 0 });
    let Some(owned) = owned else {
        return;
    };
    let lead = &g.node(*owned).ty.shape.0[0];
    for (a, slot) in n.args.iter().zip(args.iter_mut()) {
        let ty = &g.node(*a).ty;
        if ty.placement != Placement::Replicated || ty.shape.0.first() != Some(lead) {
            continue;
        }
        let whole = tree.node(*slot).shape[0];
        let (first, count) = tree.parts.rows(whole, tree.rank as usize);
        if count == whole && first == 0 {
            continue;
        }
        *slot = slice_axis0(tree, *slot, first, count, sliced);
    }
}

/// Slices a replicated matmul input to match a K-split weight.
pub(crate) fn slice_matmul_k(
    tree: &mut Tree<'_>,
    g: &Graph,
    n: &tessera_graph::Node,
    args: &mut [T],
) {
    if tree.parts.ranks() <= 1 || n.op != Op::Matmul || args.len() < 2 {
        return;
    }
    let (x_ty, w_ty) = (&g.node(n.args[0]).ty, &g.node(n.args[1]).ty);
    let Placement::Split { axis: 1, groups } = w_ty.placement else {
        return;
    };
    if x_ty.placement != Placement::Replicated || w_ty.rank() != 2 {
        return;
    }
    let whole = tree.node(args[0]).shape.last().copied().unwrap_or(0);
    let Some((first, count)) = tree.parts.split_part(whole, groups, tree.rank as usize) else {
        return;
    };
    if count != whole {
        args[0] = slice_last(tree, args[0], first, count);
    }
}

/// Slices a replicated slot bias to this rank's heads.
pub(crate) fn slice_bias_heads(
    tree: &mut Tree<'_>,
    g: &Graph,
    n: &tessera_graph::Node,
    args: &mut [T],
) {
    let Op::Attend(a) = &n.op else {
        return;
    };
    let Some(at) = a.slot_bias_arg().filter(|_| tree.parts.ranks() > 1) else {
        return;
    };
    let Placement::Split { groups, .. } = g.node(n.args[1]).ty.placement else {
        return;
    };
    if g.node(n.args[at]).ty.placement != Placement::Replicated {
        return;
    }
    let whole = tree.node(args[at]).shape.last().copied().unwrap_or(0);
    let Some((first, count)) = tree.parts.split_part(whole, groups, tree.rank as usize) else {
        return;
    };
    if count != whole {
        args[at] = slice_last(tree, args[at], first, count);
    }
}

/// Slices `t`'s last axis to `count` entries from `first`.
fn slice_last(tree: &mut Tree<'_>, t: T, first: usize, count: usize) -> T {
    let x = tree.node(t).clone();
    let last = x.shape.len() - 1;
    let mut extents = x.extents;
    extents[last] = Extent::Fixed(count);
    let shape = extents.iter().map(Extent::most).collect();
    let view = View::Slice {
        axis: last as u32,
        start: DimExpr::Const(first as u64),
        len: DimExpr::Const(count as u64),
    };
    let node = Node::new(
        Term::Op(Op::View(view)),
        vec![t],
        (shape, extents),
        x.form,
        x.from,
    );
    tree.add(node, None)
}

/// Sparse KV and dense index kept row widths.
pub fn kept_row_widths(g: &Graph) -> (usize, usize) {
    let (sparse, rings) = kept_flags(g, RING_CHUNK);
    let dim_max = |expr: &DimExpr| {
        expr.value(&g.dims, &|name| {
            g.dims.iter().find(|d| d.name == name).map(|d| d.size.max())
        })
        .unwrap_or(0) as usize
    };
    let (mut kv_w, mut idx_w) = (0usize, 0usize);
    for ((k, is_sparse), ring) in g.kept.iter().zip(sparse).zip(rings) {
        if ring.is_some() || k.shape.0.len() < 2 || !matches!(k.shape.0[1], DimExpr::Dim(_)) {
            continue;
        }
        let width: usize = k.shape.0[2..].iter().map(dim_max).product();
        if is_sparse {
            kv_w = kv_w.saturating_add(width);
        } else {
            idx_w = idx_w.saturating_add(width);
        }
    }
    (kv_w, idx_w)
}

/// Precomputes sparse-kept flags and sliding-ring capacities in one graph pass.
pub(crate) fn kept_flags(g: &Graph, cap: usize) -> (Vec<bool>, Vec<Option<usize>>) {
    let n_kept = g.kept.len();
    if n_kept == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut append_of: Vec<Option<u32>> = vec![None; g.nodes.len()];
    let mut kept_of: Vec<Option<u32>> = vec![None; g.nodes.len()];
    let mut sparse_found = vec![false; n_kept];
    let mut sparse_bad = vec![false; n_kept];
    let mut ring_max: Vec<Option<usize>> = vec![None; n_kept];
    let mut ring_bad = vec![false; n_kept];
    for (i, n) in g.nodes.iter().enumerate() {
        if let Op::Append(k) = n.op {
            append_of[i] = Some(k);
            kept_of[i] = Some(k);
        }
        for (pos, a) in n.args.iter().enumerate() {
            if let Some(k) = kept_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                match &n.op {
                    Op::View(_) => kept_of[i] = Some(k),
                    Op::Attend(att) if att.picked => sparse_found[k as usize] = true,
                    _ => sparse_bad[k as usize] = true,
                }
            }
            if let Some(k) = append_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                if let Some(b) = ring_read_back(&n.op, pos) {
                    ring_max[k as usize] = Some(ring_max[k as usize].map_or(b, |m| m.max(b)));
                } else {
                    ring_bad[k as usize] = true;
                }
            }
        }
    }
    let sparse_kept = sparse_found
        .into_iter()
        .zip(sparse_bad)
        .map(|(f, b)| f && !b)
        .collect();
    let rows_max = g
        .dims
        .iter()
        .find(|d| d.name == DimName::Rows)
        .map_or(cap, |d| d.size.max() as usize);
    let chunk = rows_max.min(cap);
    let kept_rings = (0..n_kept)
        .map(|index| {
            if ring_bad[index] {
                return None;
            }
            let back = ring_max[index]?;
            let DimExpr::Dim(axis) = g.kept[index].shape.0.get(1)? else {
                return None;
            };
            let context = g.dims.iter().find(|d| d.name == *axis)?.size.max() as usize;
            let raw = back + 1 + chunk;
            let ring = if rows_max < 64 {
                raw
            } else {
                raw.next_multiple_of(64)
            };
            (ring < context).then_some(ring)
        })
        .collect();
    (sparse_kept, kept_rings)
}

impl<'a> Tree<'a> {
    /// Indexes kept appends, sparsity, and sliding-window rings.
    pub(crate) fn index_kept(&mut self) {
        let n_kept = self.g.kept.len();
        let mut kept_appends = vec![None; n_kept];
        for (idx, n) in self.nodes.iter().enumerate() {
            let k = match &n.term {
                Term::Op(Op::Append(k)) => Some(*k),
                Term::Op(Op::CacheComp(c)) => Some(c.kept),
                Term::Op(Op::GroupIndex(gi)) => gi.group_cache,
                Term::Op(Op::Qsa(qsa)) => qsa.block_cache,
                _ => None,
            };
            if let Some(k) = k
                && let Some(slot @ None) = kept_appends.get_mut(k as usize)
            {
                *slot = Some(T(idx as u32));
            }
        }
        // Standalone compact entries may touch kept caches with no Append.
        for (idx, n) in self.nodes.iter().enumerate() {
            if let Term::Op(Op::Compact(k)) = &n.term
                && let Some(slot @ None) = kept_appends.get_mut(*k as usize)
            {
                *slot = Some(T(idx as u32));
            }
        }
        self.kept_appends = kept_appends;
        (self.sparse_kept, self.kept_rings) =
            kept_flags(self.g, crate::ring_chunk_cap(&self.knobs));
    }

    /// A screened weight's leaves: BF16 rows, then INT4 records.
    pub(super) fn screened(
        &mut self,
        weight: u32,
        (shape, extents): (&[usize], &[Extent]),
        share: Option<Share>,
        screen: &'static dyn Load,
        from: NodeId,
    ) -> Result<T, Unsupported> {
        if share.is_some() {
            return Err(Unsupported::Turned {
                node: from.0 as usize,
            });
        }
        let leaf = |part: u8, f: &'static dyn Load| {
            let dims = (shape.to_vec(), extents.to_vec());
            Node::new(
                Term::Leaf(Home::Part(weight, part)),
                Vec::new(),
                dims,
                f,
                from,
            )
        };
        let rows = self.add(leaf(0, BF16_FORM), None);
        let records = self.add(leaf(1, screen), None);
        self.screens.push((rows, records));
        Ok(rows)
    }

    /// A rotated 2-D weight's leaves: codes, `suh` and `svh`.
    pub(super) fn turned(
        &mut self,
        weight: u32,
        (shape, extents): (&[usize], &[Extent]),
        share: Option<Share>,
        form: &'static dyn Load,
        codes: &'static dyn Load,
        from: NodeId,
    ) -> Result<[T; 3], Unsupported> {
        let (&[rows, cols], &[e_rows, e_cols]) = (shape, extents) else {
            return Err(Unsupported::TurnedRank {
                node: from.0 as usize,
                form: form.name(),
                rank: shape.len(),
            });
        };
        let leaf = |part: u8, dims, f: &'static dyn Load| {
            let term = Term::Leaf(Home::Part(weight, part));
            Node::new(term, Vec::new(), dims, f, from)
        };
        let along = |axis: u32| {
            let cut = |s: Share| Share {
                axis: 0,
                inner: 1,
                ..s
            };
            share.filter(|s| s.axis == axis).map(cut)
        };
        Ok([
            self.add(
                leaf(0, (vec![rows, cols], vec![e_rows, e_cols]), codes),
                share,
            ),
            self.add(leaf(1, (vec![cols], vec![e_cols]), F32_FORM), along(1)),
            self.add(leaf(2, (vec![rows], vec![e_rows]), F32_FORM), along(0)),
        ])
    }

    /// `x` through a rotated matmul: scale, turn, codes, turn, scale.
    pub(super) fn turn(
        &mut self,
        x: T,
        [codes, suh, svh]: [T; 3],
        (shape, extents): (&[usize], &[Extent]),
        out_form: &'static dyn Load,
        from: NodeId,
    ) -> T {
        let (rows, wide) = (self.node(x).shape.clone(), self.node(x).extents.clone());
        let turn = Stage::Hadamard { block: 128 };
        let mut step = |term: Term, args: Vec<T>, out: bool, form: &'static dyn Load| {
            let (shape, extents) = match out {
                true => (shape.to_vec(), extents.to_vec()),
                false => (rows.clone(), wide.clone()),
            };
            self.add(Node::new(term, args, (shape, extents), form, from), None)
        };
        let f32 = F32_FORM;
        let scaled = step(Term::Stage(Stage::Mul), vec![x, suh], false, f32);
        let turned = step(Term::Stage(turn.clone()), vec![scaled], false, f32);
        let product = step(Term::Op(Op::Matmul), vec![turned, codes], true, f32);
        let back = step(Term::Stage(turn), vec![product], true, f32);
        step(Term::Stage(Stage::Mul), vec![back, svh], true, out_form)
    }

    /// Whether `t` closes a rotated matmul chain.
    pub(super) fn closes_turn(&self, t: T) -> bool {
        let n = self.node(t);
        if n.term != Term::Stage(Stage::Mul) {
            return false;
        }
        let Some(&back) = n.args.first() else {
            return false;
        };
        let b = self.node(back);
        if !matches!(b.term, Term::Stage(Stage::Hadamard { .. })) {
            return false;
        }
        let Some(&prod) = b.args.first() else {
            return false;
        };
        self.node(prod).term == Term::Op(Op::Matmul)
    }

    /// The node appending to kept `index`, and rows per slot.
    pub fn kept_rows(&self, index: u32) -> Option<(T, usize)> {
        let t = (*self.kept_appends.get(index as usize)?)?;
        let DimExpr::Dim(axis) = &self.g.kept[index as usize].shape.0[1] else {
            return None;
        };
        // A slot holds the axis's bound, whatever this launch sees.
        let most = self.g.dims.iter().find(|d| d.name == *axis);
        Some((t, most.map_or(0, |d| d.size.max() as usize)))
    }

    /// Append node, layout, and rows per slot for kept `index`.
    pub fn kept_layout(&self, index: u32) -> Option<(T, &'static dyn Layout, usize)> {
        let (t, context) = self.kept_rows(index)?;
        match self.kept_rings.get(index as usize).copied().flatten() {
            Some(ring) => Some((t, kept::RING, ring)),
            None => Some((t, self.kept, context)),
        }
    }

    /// Storage form for `Op::Compact` on kept cache `index`.
    pub fn kept_row_form(&self, index: u32) -> &'static dyn Load {
        if let Some((t, _)) = self.kept_rows(index) {
            let n = self.node(t);
            match n.term {
                Term::Op(Op::Append(_)) => return n.form,
                Term::Op(Op::GroupIndex(_)) => return self.group_cache_form(n.args[0]),
                Term::Op(Op::Qsa(_)) => {
                    let bf = self.node(n.args[1]).form.name() != "f32";
                    return [F32_FORM, BF16_FORM][usize::from(bf)];
                }
                _ => {}
            }
        }
        self.kept_forms
            .get(index as usize)
            .copied()
            .unwrap_or(self.kept_form)
    }

    /// Storage form for `GroupIndex`'s compressed group cache.
    pub fn group_cache_form(&self, q: T) -> &'static dyn Load {
        match self.kept_form.name() {
            "fp8" | "int4" | "nvfp4" => crate::form::FP8_FORM,
            "bf16" => crate::form::BF16_FORM,
            _ if self.node(q).form.name() == "bf16" => crate::form::BF16_FORM,
            _ => F32_FORM,
        }
    }

    /// True if kept `index` feeds only picked attention.
    pub fn is_sparse_kept(&self, index: u32) -> bool {
        self.sparse_kept
            .get(index as usize)
            .copied()
            .unwrap_or(false)
    }

    /// True if any kept tensor is sparse-read.
    pub fn has_sparse_kept(&self) -> bool {
        self.sparse_kept.iter().any(|&s| s)
    }

    /// Fixed shape of kept state `index`, split for this rank.
    pub fn fixed_kept(&self, index: u32) -> Option<Vec<usize>> {
        let k = self.g.kept.get(index as usize)?;
        let size = |name| {
            self.size(name).or_else(|| {
                self.g
                    .dims
                    .iter()
                    .find(|d| d.name == name)
                    .map(|d| d.size.max())
            })
        };
        let mut shape: Vec<usize> = k
            .shape
            .0
            .iter()
            .map(|e| e.value(&self.g.dims, &size).map(|n| n as usize))
            .collect::<Option<_>>()?;
        if let Placement::Split { axis, groups } = k.placement
            && self.parts.ranks() > 1
        {
            let a = axis as usize;
            shape[a] = self.split_part(shape[a], groups)?.1;
        }
        Some(shape)
    }

    /// Appends a 128-wide Walsh-Hadamard transform on `t`.
    pub(crate) fn add_hadamard(&mut self, t: T, from: NodeId) -> T {
        let src = self.node(t);
        let dims = (src.shape.clone(), src.extents.clone());
        let form = writable(src.form);
        let term = Term::Stage(Stage::Hadamard { block: 128 });
        self.add(Node::new(term, vec![t], dims, form, from), None)
    }

    /// Rotates the 512-dim latent prefix of a 576-dim tensor.
    pub(crate) fn rotate_mla(&mut self, t: T, from: NodeId) -> T {
        let src = self.node(t).clone();
        let last = src.shape.len() - 1;
        let form = writable(src.form);
        let mut slice = |start: usize, len: usize| {
            let mut shape = src.shape.clone();
            let mut extents = src.extents.clone();
            shape[last] = len;
            extents[last] = Extent::Fixed(len);
            let view = View::Slice {
                axis: last as u32,
                start: DimExpr::Const(start as u64),
                len: DimExpr::Const(len as u64),
            };
            self.add(
                Node::new(
                    Term::Op(Op::View(view)),
                    vec![t],
                    (shape, extents),
                    form,
                    from,
                ),
                None,
            )
        };
        let lat = slice(0, MLA_LATENT);
        let rope = slice(MLA_LATENT, MLA_ROPE);
        let rot = self.add_hadamard(lat, from);
        self.add(
            Node::new(
                Term::Op(Op::View(View::Concat)),
                vec![rot, rope],
                (src.shape, src.extents),
                form,
                from,
            ),
            None,
        )
    }
}

/// Precomputed INT4 MLA/GQA caches and Hadamard rotation sites.
#[derive(Default)]
pub(crate) struct MlaInt4Plan {
    pub mla_kept: Vec<u16>,
    pub has_mla_kept: bool,
    pub gqa_kept: Vec<u16>,
    pub has_gqa_32: bool,
    pub has_gqa_16: bool,
    pub has_gqa_rot: bool,
    pub rot_arg0: Vec<bool>,
    pub rot_prefix_arg0: Vec<bool>,
    pub rot_out: Vec<bool>,
    pub rot_prefix_out: Vec<bool>,
}

/// Finds MLA/GQA caches and Hadamard sites for INT4 KV.
pub(crate) fn mla_int4_plan(
    g: &Graph,
    sizes: &[(DimName, u64)],
    entry: usize,
    needed: &[bool],
) -> MlaInt4Plan {
    let n_kept = g.kept.len();
    let n_nodes = g.nodes.len();
    if n_kept == 0 {
        return MlaInt4Plan::default();
    }
    let dim_val = |expr: &DimExpr| {
        let size = |name| {
            sizes
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| *v)
                .or_else(|| g.dims.iter().find(|d| d.name == name).map(|d| d.size.max()))
        };
        expr.value(&g.dims, &size).map(|v| v as usize)
    };
    let last_dim = |idx: usize| g.nodes[idx].ty.shape.0.last().and_then(dim_val);
    let mla_dim = |b| dim_val(b).filter(|&w| w == MLA_WIDTH || w == MLA_LATENT);
    let shape_w: Vec<u16> = g
        .kept
        .iter()
        .map(|k| match k.shape.0.as_slice() {
            [_, _, a, b] if dim_val(a) == Some(1) => mla_dim(b).unwrap_or(0) as u16,
            _ => 0,
        })
        .collect();
    let gqa_w: Vec<u16> = g
        .kept
        .iter()
        .map(|k| match k.shape.0.as_slice() {
            [_, _, _, b] | [_, _, b] => {
                dim_val(b).filter(|&w| w > 0 && w % 16 == 0).unwrap_or(0) as u16
            }
            _ => 0,
        })
        .collect();
    let mut kept_of: Vec<Option<u32>> = vec![None; n_nodes];
    let mut found = vec![false; n_kept];
    let mut gqa_found = vec![false; n_kept];
    let mut bad = vec![false; n_kept];
    let mut no_rot = vec![false; n_kept];
    for (i, n) in g.nodes.iter().enumerate() {
        if let Op::Append(k) | Op::CacheComp(tessera_graph::CacheComp { kept: k, .. }) = n.op {
            kept_of[i] = Some(k);
        }
        for (pos, a) in n.args.iter().enumerate() {
            if let Some(k) = kept_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                let ku = k as usize;
                match &n.op {
                    Op::View(_) => kept_of[i] = Some(k),
                    Op::Attend(att) if att.ragged && n.args.len() >= 3 && matches!(pos, 1 | 2) => {
                        if n.args[1] == n.args[2] {
                            found[ku] = true
                        } else {
                            gqa_found[ku] = true
                        }
                    }
                    Op::DualAttend(d) if d.ragged && matches!(pos, 1 | 2) => {
                        gqa_found[ku] = true;
                        no_rot[ku] = true;
                    }
                    Op::SparseIndex(s) if s.ragged && pos == 2 => {
                        gqa_found[ku] = true;
                        no_rot[ku] = true;
                    }
                    _ => bad[ku] = true,
                }
            }
        }
    }
    let mla_kept: Vec<u16> = (0..n_kept)
        .map(|k| if found[k] && !bad[k] { shape_w[k] } else { 0 })
        .collect();
    let gqa_kept: Vec<u16> = (0..n_kept)
        .map(|k| {
            if gqa_found[k] && !found[k] && !bad[k] {
                gqa_w[k]
            } else {
                0
            }
        })
        .collect();
    let width_of = |k: u32| mla_kept.get(k as usize).copied().unwrap_or(0) as usize;
    let has_mla_kept = mla_kept.iter().any(|&w| w != 0);
    let (has_gqa_32, has_gqa_16) = (
        gqa_kept.iter().any(|&w| w != 0 && w.is_multiple_of(32)),
        gqa_kept.iter().any(|&w| w != 0),
    );
    let mut gqa_rot: Vec<bool> = gqa_kept
        .iter()
        .enumerate()
        .map(|(k, &w)| !no_rot[k] && w >= 128 && w.is_multiple_of(128))
        .collect();
    for (i, n) in g.nodes.iter().enumerate() {
        let Op::Attend(att) = &n.op else {
            continue;
        };
        if !att.ragged || n.args.len() < 3 || n.args[1] == n.args[2] {
            continue;
        }
        if let Some(kk) = kept_of[n.args[1].0 as usize]
            && gqa_rot[kk as usize]
            && last_dim(n.args[0].0 as usize) != Some(gqa_kept[kk as usize] as usize)
        {
            gqa_rot[kk as usize] = false;
        }
        if let Some(vk) = kept_of[n.args[2].0 as usize]
            && gqa_rot[vk as usize]
            && last_dim(i) != Some(gqa_kept[vk as usize] as usize)
        {
            gqa_rot[vk as usize] = false;
        }
    }
    let has_gqa_rot = gqa_rot.iter().any(|&b| b);
    if !has_mla_kept && !has_gqa_rot {
        return MlaInt4Plan {
            gqa_kept,
            has_gqa_32,
            has_gqa_16,
            ..MlaInt4Plan::default()
        };
    }
    let mut readers = vec![0usize; n_nodes];
    let mut is_out = vec![false; n_nodes];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (i, n) in g.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        for a in &n.args {
            let u = a.0 as usize;
            readers[u] += 1;
            users[u].push(i);
        }
    }
    for o in &g.entries[entry].outputs {
        let u = o.node.0 as usize;
        is_out[u] = true;
        readers[u] += 1;
    }
    let is_mla_concat = |idx: usize| {
        let node = &g.nodes[idx];
        node.op == Op::View(View::Concat)
            && node.args.len() == 2
            && last_dim(node.args[0].0 as usize) == Some(MLA_LATENT)
            && last_dim(node.args[1].0 as usize) == Some(MLA_ROPE)
            && readers[idx] == 1
    };
    let mut rot_arg0 = vec![false; n_nodes];
    let mut rot_prefix_arg0 = vec![false; n_nodes];
    let mut rot_out = vec![false; n_nodes];
    let mut rot_prefix_out = vec![false; n_nodes];
    let att_width = |n: &tessera_graph::Node| match &n.op {
        Op::Attend(a) if a.ragged && n.args.len() >= 3 && n.args[1] == n.args[2] => {
            kept_of[n.args[1].0 as usize].map_or(0, width_of)
        }
        _ => 0,
    };
    for (i, n) in g.nodes.iter().enumerate().filter(|&(i, _)| needed[i]) {
        match (&n.op, att_width(n)) {
            (Op::Append(k), _) if width_of(*k) == MLA_LATENT => rot_arg0[i] = true,
            (Op::Append(k), _) if width_of(*k) == MLA_WIDTH => {
                let raw = n.args[0].0 as usize;
                let cat = match &g.nodes[raw].op {
                    Op::View(View::Reshape(_)) if readers[raw] == 1 => {
                        g.nodes[raw].args[0].0 as usize
                    }
                    _ => raw,
                };
                if is_mla_concat(cat) {
                    rot_arg0[cat] = true;
                } else {
                    rot_prefix_arg0[i] = true;
                }
            }
            (_, MLA_LATENT) => {
                rot_arg0[i] = true;
                rot_out[i] = true;
            }
            (_, MLA_WIDTH) => {
                let q = n.args[0].0 as usize;
                if is_mla_concat(q) {
                    let q_lat = g.nodes[q].args[0].0 as usize;
                    let swap = matches!(
                        &g.nodes[q_lat].op,
                        Op::View(View::Permute(order)) if order[..] == [1, 0, 2]
                    );
                    if swap && readers[q_lat] == 1 {
                        rot_arg0[q_lat] = true;
                    } else {
                        rot_arg0[q] = true;
                    }
                } else {
                    rot_prefix_arg0[i] = true;
                }
                let slices_only =
                    !is_out[i] && !users[i].is_empty() && users[i].iter().all(|&r| {
                        let rn = &g.nodes[r];
                        rn.args.len() == 1
                            && rn.args[0].0 as usize == i
                            && matches!(
                                &rn.op,
                                Op::View(View::Slice { axis: 2, start, len })
                                    if dim_val(start) == Some(0) && dim_val(len) == Some(MLA_LATENT)
                            )
                    });
                if slices_only {
                    for &r in &users[i] {
                        rot_out[r] = true;
                    }
                } else {
                    rot_prefix_out[i] = true;
                }
            }
            (Op::Append(k), _) if gqa_rot[*k as usize] => rot_arg0[i] = true,
            (Op::Attend(a), 0) if a.ragged && n.args.len() >= 3 && n.args[1] != n.args[2] => {
                if let Some(kk) = kept_of[n.args[1].0 as usize]
                    && gqa_rot[kk as usize]
                {
                    let q = n.args[0].0 as usize;
                    if !is_out[q] && readers[q] == 1 && !rot_out[q] {
                        rot_out[q] = true;
                    } else {
                        rot_arg0[i] = true;
                    }
                }
                if let Some(vk) = kept_of[n.args[2].0 as usize]
                    && gqa_rot[vk as usize]
                {
                    rot_out[i] = true;
                }
            }
            _ => {}
        }
    }
    MlaInt4Plan {
        mla_kept,
        has_mla_kept,
        gqa_kept,
        has_gqa_32,
        has_gqa_16,
        has_gqa_rot,
        rot_arg0,
        rot_prefix_arg0,
        rot_out,
        rot_prefix_out,
    }
}
