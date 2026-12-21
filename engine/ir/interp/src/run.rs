//! Walks the graph in order, binding dimensions from the inputs.

use crate::cpu::{self, concat, expand, permute, slice};
use crate::qsa;
use crate::sizes::Sizes;
use crate::tensor::Error;
use std::borrow::Cow;
use tessera_graph::{
    DType, EpPart, Graph, Lower, Node, NodeId, Numerics, Op, Outer, Parts, PathSeg, Placement, Row,
    Select, Shape, Stage, View,
};
use tessera_mem::Tensor;

/// Weights in graph order, found by path and shaped here.
pub fn bind(g: &Graph, find: impl Fn(&[PathSeg]) -> Option<Tensor>) -> Result<Vec<Tensor>, Error> {
    let sizes = Sizes::new(g);
    g.weights
        .iter()
        .map(|w| {
            let shape = sizes.shape(&w.ty.shape)?;
            let missing = || Error::Mismatch(format!("no weight at {:?}", w.path));
            let data = find(&w.path).ok_or_else(missing)?;
            let want: usize = shape.iter().product();
            if data.len() != want || data.dtype() != w.ty.dtype {
                let got = (data.len(), data.dtype());
                let msg = format!("{:?}: got {got:?}, want {want} {:?}", w.path, w.ty.dtype);
                return Err(Error::Mismatch(msg));
            }
            Ok(data.reshaped(shape))
        })
        .collect()
}

/// Kept rows, held between launches, per rank.
#[derive(Clone, Debug, Default)]
pub struct Store {
    ranks: Vec<Held>,
}

/// One rank's kept rows.
#[derive(Clone, Debug, Default)]
pub(crate) struct Held {
    kept: Vec<Option<Tensor>>,
    /// Which slot and position each kept tensor has had written.
    written: Vec<Vec<bool>>,
}

impl Store {
    /// Positions kept tensor `i` has room for in each slot.
    pub fn len(&self, i: usize) -> usize {
        let kept = self.ranks.first().and_then(|h| h.kept.get(i));
        kept.and_then(Option::as_ref).map_or(0, |t| t.shape[1])
    }

    /// Rank `r`'s kept rows.
    fn rank(&mut self, r: usize) -> &mut Held {
        if self.ranks.len() <= r {
            self.ranks.resize(r + 1, Held::default());
        }
        &mut self.ranks[r]
    }
}

impl Held {
    /// Writes rows by slot and position. Returns `ctx` rows each.
    pub(crate) fn append(
        &mut self,
        i: usize,
        [rows, slots, positions]: [&Tensor; 3],
        seqs: usize,
        ctx: usize,
    ) -> Result<Tensor, Error> {
        self.kept.resize(self.kept.len().max(i + 1), None);
        self.written.resize(self.kept.len(), Vec::new());
        let (slots, positions) = (slots.indices()?, positions.indices()?);
        let dtype = rows.dtype();
        let width: usize = rows.shape[1..].iter().product();
        let row_bytes = width * dtype.bytes();
        let new = rows.bytes();
        let old = self.kept[i].as_ref();
        let had = old.map_or(0, |t| t.shape[1]);
        let len = had.max(ctx);
        // Rows stay where they were. The store only grows.
        let mut all = vec![0u8; seqs * len * row_bytes];
        let mut written = vec![false; seqs * len];
        if let Some(old) = old.filter(|_| had > 0) {
            let old_bytes = old.bytes();
            for s in 0..seqs {
                written[s * len..][..had].copy_from_slice(&self.written[i][s * had..][..had]);
                let from = &old_bytes[s * had * row_bytes..][..had * row_bytes];
                all[s * len * row_bytes..][..from.len()].copy_from_slice(from);
            }
        }
        let ok = slots.len() == positions.len()
            && slots.len().checked_mul(row_bytes) == Some(new.len());
        if !ok {
            return Err(Error::Mismatch("append row data does not match its indices".into()));
        }
        for (r, (&s, &p)) in slots.iter().zip(&positions).enumerate() {
            if s >= seqs || p >= len {
                let msg = format!("row {r} at slot {s}, position {p} is outside the kept rows");
                return Err(Error::Mismatch(msg));
            }
            let row = &new[r * row_bytes..][..row_bytes];
            all[(s * len + p) * row_bytes..][..row_bytes].copy_from_slice(row);
            written[s * len + p] = true;
        }
        // Rows read their slot's earlier positions.
        for (r, (&s, &p)) in slots.iter().zip(&positions).enumerate() {
            if let Some(gap) = (0..p).find(|&q| !written[s * len + q]) {
                let msg = format!("row {r} at slot {s} reads unwritten position {gap}");
                return Err(Error::Mismatch(msg));
            }
        }
        self.written[i] = written;
        let mut shape = vec![seqs, len];
        shape.extend_from_slice(&rows.shape[1..]);
        let grown = Tensor::from_bytes(shape, dtype, &all);
        self.kept[i] = Some(grown.clone());
        if len == ctx {
            return Ok(grown);
        }
        let mut seen = Vec::with_capacity(seqs * ctx * row_bytes);
        for s in 0..seqs {
            seen.extend_from_slice(&grown.bytes()[s * len * row_bytes..][..ctx * row_bytes]);
        }
        let mut shape = vec![seqs, ctx];
        shape.extend_from_slice(&rows.shape[1..]);
        Ok(Tensor::from_bytes(shape, dtype, &seen))
    }

    /// Reads and updates a kept row buffer growing along `Context`.
    fn state_rows<R>(
        &mut self,
        i: usize,
        [seqs, ctx, width]: [usize; 3],
        f: impl FnOnce(usize, &mut [f32]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.kept.resize(self.kept.len().max(i + 1), None);
        let len = self.kept[i].as_ref().map_or(0, |t| t.shape[1]).max(ctx);
        let mut buf = grow_rows(self.kept[i].as_ref(), seqs, len, width)?;
        let out = f(len, &mut buf)?;
        self.kept[i] = Some(Tensor::f32(vec![seqs, len, width], buf));
        Ok(out)
    }

    /// Reads and updates a fixed per-slot state tensor.
    fn state<R>(
        &mut self,
        i: usize,
        shape: Vec<usize>,
        f: impl FnOnce(&mut [f32]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.kept.resize(self.kept.len().max(i + 1), None);
        let mut buf = load_fixed(&self.kept[i], &shape)?;
        let out = f(&mut buf)?;
        self.kept[i] = Some(Tensor::f32(shape, buf));
        Ok(out)
    }

    /// Reads and updates two kept float tensors together.
    fn state_pair<R>(
        &mut self,
        i0: usize,
        shape0: Vec<usize>,
        i1: usize,
        shape1: Vec<usize>,
        f: impl FnOnce(&mut [f32], &mut [f32]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.kept.resize(self.kept.len().max(i0.max(i1) + 1), None);
        let mut b0 = load_fixed(&self.kept[i0], &shape0)?;
        let mut b1 = load_fixed(&self.kept[i1], &shape1)?;
        let out = f(&mut b0, &mut b1)?;
        self.kept[i0] = Some(Tensor::f32(shape0, b0));
        self.kept[i1] = Some(Tensor::f32(shape1, b1));
        Ok(out)
    }
}

fn load_fixed(slot: &Option<Tensor>, sh: &[usize]) -> Result<Vec<f32>, Error> {
    match slot.as_ref() {
        Some(old) if old.shape == sh => Ok(old.floats()?.to_vec()),
        _ => Ok(vec![0.0f32; sh.iter().product()]),
    }
}

fn grow_rows(
    old: Option<&Tensor>,
    seqs: usize,
    len: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    let mut buf = vec![0.0f32; seqs * len * width];
    if let Some(old) = old {
        let had = old.shape[1];
        if had > 0 && width > 0 {
            for (s, from) in old.floats()?.chunks(had * width).enumerate() {
                buf[s * len * width..][..from.len()].copy_from_slice(from);
            }
        }
    }
    Ok(buf)
}

/// Runs `entry` with nothing kept from earlier launches.
pub fn run(
    g: &Graph,
    weights: &[Tensor],
    entry: usize,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, Error> {
    run_kept(g, weights, &mut Store::default(), entry, inputs)
}

/// Runs `entry` and returns its outputs in order.
pub fn run_kept(
    g: &Graph,
    weights: &[Tensor],
    store: &mut Store,
    entry: usize,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, Error> {
    run_on(g, weights, store, entry, inputs, &Parts::even(1))
}

/// Runs `entry` on `ranks` equal ranks in lockstep.
pub fn run_ranks(
    g: &Graph,
    weights: &[Tensor],
    entry: usize,
    inputs: &[Tensor],
    ranks: usize,
) -> Result<Vec<Tensor>, Error> {
    run_parts(g, weights, entry, inputs, &Parts::even(ranks))
}

/// Runs `entry` on ranks weighted by `parts`, in lockstep.
pub fn run_parts(
    g: &Graph,
    weights: &[Tensor],
    entry: usize,
    inputs: &[Tensor],
    parts: &Parts,
) -> Result<Vec<Tensor>, Error> {
    let mut store = Store::default();
    run_on(g, weights, &mut store, entry, inputs, parts)
}

/// Rank `r`'s shape of kept tensor `idx`.
fn kept_split(
    g: &Graph,
    idx: usize,
    sizes: &Sizes,
    parts: &Parts,
    r: usize,
) -> Result<Vec<usize>, Error> {
    let mut shape = sizes.shape(&g.kept[idx].shape)?;
    if let Placement::Split { axis, groups } = g.kept[idx].placement {
        shape[axis as usize] = part(parts, axis, groups, shape[axis as usize], r)?.1;
    }
    Ok(shape)
}

/// Runs a kept-state op on rank `r`.
#[allow(clippy::too_many_arguments)]
fn state_op(
    g: &Graph,
    sizes: &Sizes,
    parts: &Parts,
    store: &mut Store,
    outs: &[Tensor],
    r: usize,
    n: &Node,
    state: Option<u32>,
    body: impl FnOnce((usize, &mut [f32])) -> Result<Tensor, Error>,
) -> Result<Tensor, Error> {
    if r > 0 && n.ty.placement == Placement::Replicated {
        return Ok(outs[0].clone());
    }
    let idx = state.expect("checked") as usize;
    let shape = kept_split(g, idx, sizes, parts, r)?;
    let seqs = shape[0];
    store.rank(r).state(idx, shape, |s| body((seqs, s)))
}

/// Rank `r`'s part of a `whole` axis.
pub(crate) fn part(
    parts: &Parts,
    axis: u32,
    groups: u32,
    whole: usize,
    r: usize,
) -> Result<(usize, usize), Error> {
    parts.split_part(whole, groups, r).ok_or_else(|| {
        let msg = format!("axis {axis} of {whole} does not divide by {:?}", parts.0);
        Error::Mismatch(msg)
    })
}

/// A weight as f32. A bf16 weight widens here.
fn weight(w: &Tensor) -> Result<Tensor, Error> {
    match w.dtype() {
        DType::Bf16 => Ok(Tensor::f32(w.shape.clone(), w.view().to_f32()?)),
        _ => Ok(w.clone()),
    }
}

/// Rank `r`'s group `(ep, tp_rank, ep_rank)` in `parts`.
pub(crate) fn group_of(parts: &Parts, tp: u32, r: usize) -> Result<(usize, usize, usize), Error> {
    parts.group(tp, r).ok_or_else(|| {
        let msg = format!("group tp {tp} does not fit {:?}", parts.0);
        Error::Mismatch(msg)
    })
}

/// Rank `r`'s part of a weight. Whole ones are borrowed.
fn share<'w>(
    w: &'w Tensor,
    placement: Placement,
    r: usize,
    parts: &Parts,
) -> Result<Cow<'w, Tensor>, Error> {
    if parts.ranks() <= 1 {
        return Ok(Cow::Borrowed(w));
    }
    match placement {
        Placement::Split { axis, groups } => {
            let (first, count) = part(parts, axis, groups, w.shape[axis as usize], r)?;
            Ok(Cow::Owned(slice(w, axis as usize, first, count)))
        }
        Placement::Group {
            axis,
            tp,
            outer,
            groups,
        } => {
            let (_, tp_rank, _) = group_of(parts, tp, r)?;
            let cur = match outer {
                Outer::Split => {
                    let (f, n) = crate::balance::group_outer(parts, w.shape[0], tp, r)?;
                    Cow::Owned(slice(w, 0, f, n))
                }
                Outer::Overlap { extra } => {
                    let (f, n) = crate::balance::group_overlap(parts, w.shape[0], tp, extra, r)?;
                    Cow::Owned(slice(w, 0, f, n))
                }
                _ => Cow::Borrowed(w),
            };
            let (f, n) = part(&Parts::even(tp as usize), axis, groups, cur.shape[axis as usize], tp_rank)?;
            Ok(Cow::Owned(slice(&cur, axis as usize, f, n)))
        }
        Placement::GroupEp { tp, kind } => {
            let (f, n) = match kind {
                EpPart::Split => crate::balance::group_outer(parts, w.shape[0], tp, r)?,
                EpPart::Overlap { extra } => crate::balance::group_overlap(parts, w.shape[0], tp, extra, r)?,
                _ => return Ok(Cow::Borrowed(w)),
            };
            Ok(Cow::Owned(slice(w, 0, f, n)))
        }
        Placement::Overlap { extra } => {
            let (f, n) = crate::balance::overlap_part(parts, w.shape[0], extra, r)?;
            Ok(Cow::Owned(slice(w, 0, f, n)))
        }
        _ => Ok(Cow::Borrowed(w)),
    }
}

/// Sums parts in rank order, each rounded to any wire.
fn all_reduce(num: &Numerics, parts: &[Tensor]) -> Result<Tensor, Error> {
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    let wire = num.wire.unwrap_or(DType::F32);
    let mut sum: Option<Tensor> = None;
    for p in parts {
        let p = match wire {
            DType::F32 => p.clone(),
            _ => Tensor::f32(
                p.shape.clone(),
                p.floats()?.iter().map(|&x| wire.round(x)).collect(),
            ),
        };
        sum = Some(match sum {
            None => p,
            Some(s) => cpu::stage(num, &Stage::Add, &s, Some(&p), (0, 0))?,
        });
    }
    sum.ok_or_else(|| Error::Mismatch("a sum over no ranks".into()))
}

/// Each rank's own rows of a whole `sum`.
fn scatter(sum: &Tensor, parts: &Parts) -> Vec<Tensor> {
    let rows = |r| parts.rows(sum.shape[0], r);
    (0..parts.ranks())
        .map(|r| slice(sum, 0, rows(r).0, rows(r).1))
        .collect()
}

/// The ranks' own rows joined on the leading axis.
fn gather_rows(parts: &[Tensor]) -> Result<Tensor, Error> {
    let mut shape = parts[0].shape.clone();
    shape[0] = parts.iter().map(|p| p.shape[0]).sum();
    let dtype = parts[0].dtype();
    let mut all = Vec::new();
    for p in parts {
        all.extend_from_slice(p.bytes());
    }
    Ok(Tensor::from_bytes(shape, dtype, &all))
}

/// `args`, with whole ones cut to rank `r`'s rows.
fn slice_k<'a>(
    x_ty: &tessera_graph::TensorType,
    w_ty: &tessera_graph::TensorType,
    x: &'a Tensor,
    parts: &Parts,
    r: usize,
) -> Cow<'a, Tensor> {
    if let (Placement::Replicated, Placement::Split { axis: 1, groups }) =
        (x_ty.placement, w_ty.placement)
        && w_ty.rank() == 2
        && let Some((s, c)) = parts.split_part(*x.shape.last().expect("rank"), groups, r)
    {
        return Cow::Owned(slice(x, x.shape.len() - 1, s, c));
    }
    Cow::Borrowed(x)
}

fn own_args<'a>(
    g: &Graph,
    n: &Node,
    args: Vec<&'a Tensor>,
    parts: &Parts,
    r: usize,
) -> Vec<Cow<'a, Tensor>> {
    let ty = |a: &NodeId| &g.node(*a).ty;
    let own = n.args.iter().find_map(|a| match ty(a).placement {
        Placement::Owned { axis } => Some((ty(a), axis as usize)),
        _ => None,
    });
    let mut out = Vec::with_capacity(args.len());
    for (at, (a, t)) in n.args.iter().zip(args).enumerate() {
        if at == 0 && n.op == Op::Matmul && n.args.len() >= 2 {
            let k = slice_k(ty(a), ty(&n.args[1]), t, parts, r);
            if matches!(k, Cow::Owned(_)) {
                out.push(k);
                continue;
            }
        }
        let ok = own.is_some_and(|(o, ax)| {
            (ax == 0 || (matches!(n.op, Op::Row(_)) && o.rank() == ty(a).rank() + ax))
                && ty(a).placement == Placement::Replicated
                && ty(a).shape.0.first() == Some(&o.shape.0[ax])
        });
        let range = ok.then(|| parts.rows(t.shape[0], r));
        out.push(range.map_or(Cow::Borrowed(t), |(f, c)| Cow::Owned(slice(t, 0, f, c))));
    }
    out
}

/// The parts joined on their last axis, in rank order.
fn all_gather(parts: &[Tensor]) -> Result<Tensor, Error> {
    let mut whole = parts[0].clone();
    for p in &parts[1..] {
        whole = concat(&whole, p)?;
    }
    Ok(whole)
}

/// Where a row's sum or gather lies, if any.
fn joins(row: &Row) -> Option<usize> {
    (row.0.iter()).position(|s| s.facts().lower == Lower::Crossing)
}

fn run_on(
    g: &Graph,
    weights: &[Tensor],
    store: &mut Store,
    entry: usize,
    inputs: &[Tensor],
    parts: &Parts,
) -> Result<Vec<Tensor>, Error> {
    let ranks = parts.ranks();
    let e = (g.entries.get(entry)).ok_or_else(|| Error::Mismatch(format!("no entry {entry}")))?;
    if inputs.len() != e.inputs.len() || weights.len() != g.weights.len() {
        return Err(Error::Mismatch("wrong number of inputs or weights".into()));
    }
    let mut sizes = Sizes::new(g);
    for (port, t) in e.inputs.iter().zip(inputs) {
        sizes.learn(&port.ty.shape, &t.shape)?;
        if t.dtype() != port.ty.dtype || !t.filled() {
            return Err(Error::Mismatch(format!(
                "{:?} port wants {:?} filling {:?}",
                port.role, port.ty.dtype, t.shape
            )));
        }
    }
    let needed = reachable(g, e.outputs.iter().map(|o| o.node));
    // The kept rows reach the furthest position this launch writes.
    for n in g
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, _)| needed[*i])
        .map(|(_, n)| n)
    {
        if let Op::Append(i) = n.op
            && let Op::Input { port, .. } = g.node(n.args[2]).op
        {
            let furthest = inputs[port as usize].indices()?.iter().max().copied();
            let total = [furthest.map_or(0, |p| p + 1)];
            sizes.learn(&Shape(vec![g.kept[i as usize].shape.0[1].clone()]), &total)?;
        }
    }
    let mut shares = Vec::with_capacity(ranks);
    for r in 0..ranks {
        let mut own = Vec::with_capacity(weights.len());
        for (w, t) in g.weights.iter().zip(weights) {
            own.push(share(t, w.ty.placement, r, parts)?);
        }
        shares.push(own);
    }
    let ctx = |r: usize, share: (usize, usize)| Context {
        sizes: &sizes,
        entry,
        inputs,
        weights: &shares[r],
        share,
    };
    let picked = picked(g, &needed, e.outputs.iter().map(|o| o.node));
    let order = order(g, &needed, &picked);
    // A value lives until its last reader has run.
    let mut last = vec![usize::MAX; g.nodes.len()];
    for (step, &i) in order.iter().enumerate() {
        for a in reads(g, &picked, &g.nodes[i]) {
            last[a.0 as usize] = step;
        }
    }
    for o in &e.outputs {
        last[o.node.0 as usize] = usize::MAX;
    }
    let mut values: Vec<Vec<Option<Tensor>>> = vec![vec![None; g.nodes.len()]; ranks];
    for (step, &i) in order.iter().enumerate() {
        let n = &g.nodes[i];
        let num = n.numerics.unwrap_or_default();
        // Each rank holds its part of a split axis.
        let whole = sizes.shape(&n.ty.shape)?;
        let mut wants = vec![whole.clone(); ranks];
        if let Placement::Split { axis, groups } = n.ty.placement {
            for (r, want) in wants.iter_mut().enumerate() {
                want[axis as usize] = part(parts, axis, groups, whole[axis as usize], r)?.1;
            }
        }
        crate::balance::group_wants(n.ty.placement, parts, &whole, &mut wants)?;
        if let Placement::Owned { axis } = n.ty.placement {
            for (r, want) in wants.iter_mut().enumerate() {
                want[axis as usize] = parts.rows(whole[axis as usize], r).1;
            }
        }
        let mut outs: Vec<Tensor> = Vec::with_capacity(ranks);
        for (r, held) in values.iter().enumerate() {
            let value = |a: &NodeId| held[a.0 as usize].as_ref().expect("args come first");
            if let [x, w] = n.args[..]
                && picked[w.0 as usize]
            {
                let gather = g.node(w);
                let table = [value(&gather.args[0]), value(&gather.args[1])];
                let first = first_row(g, gather, &sizes, parts, r)?;
                let x_cow = slice_k(&g.node(x).ty, &gather.ty, value(&x), parts, r);
                outs.push(cpu::matmul_picked(&num, &x_cow, table, first)?);
                continue;
            }
            let args: Vec<&Tensor> = n.args.iter().map(value).collect();
            let args = own_args(g, n, args, parts, r);
            let args: Vec<&Tensor> = args.iter().map(|a| &**a).collect();
            let (first, whole_col) = split_range(g, n, &sizes, parts, r)?;
            outs.push(match &n.op {
                Op::View(View::Reshape(_)) => args[0].reshaped(wants[r].clone()),
                // Whole kept rows are the same on every rank.
                Op::Append(_) if r > 0 && n.ty.placement == Placement::Replicated => {
                    outs[0].clone()
                }
                Op::Append(i) => {
                    let kept = &g.kept[*i as usize].shape.0;
                    let (seqs, ctx) = (sizes.expr(&kept[0])?, sizes.expr(&kept[1])?);
                    let rows = [args[0], args[1], args[2]];
                    store.rank(r).append(*i as usize, rows, seqs, ctx)?
                }
                Op::Compact(i)
                    if r > 0 && g.kept[*i as usize].placement == Placement::Replicated =>
                {
                    outs[0].clone()
                }
                Op::Compact(i) => {
                    let seqs = sizes.expr(&g.kept[*i as usize].shape.0[0])?;
                    let h = store.rank(r);
                    let a = [args[0], args[1], args[2]];
                    crate::cpu_tree_attn::compact_slot(
                        &mut h.kept,
                        &mut h.written,
                        *i as usize,
                        a,
                        seqs,
                    )?
                }
                Op::Conv(c) if c.state.is_some() => {
                    state_op(g, &sizes, parts, store, &outs, r, n, c.state, |s| {
                        crate::cpu_tree::run_conv(*c, &args, s.0, s.1)
                    })?
                }
                Op::Delta(d) if d.state.is_some() => {
                    state_op(g, &sizes, parts, store, &outs, r, n, d.state, |s| {
                        crate::cpu_tree::run_delta(&num, d, &args, s.0, s.1)
                    })?
                }
                Op::Ssm(s) if s.state.is_some() => {
                    let a = [
                        args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                    ];
                    state_op(g, &sizes, parts, store, &outs, r, n, s.state, |st| {
                        crate::ssm::ssm_rows(&num, a, st.0, st.1)
                    })?
                }
                Op::Hca(h) if h.state.is_some() => {
                    state_op(g, &sizes, parts, store, &outs, r, n, h.state, |s| {
                        crate::hca::hca_rows(*h, &args, s.1)
                    })?
                }
                Op::PoolKv(p) if p.state.is_some() => {
                    let a = [args[0], args[1], args[2], args[3], args[4]];
                    state_op(g, &sizes, parts, store, &outs, r, n, p.state, |s| {
                        crate::sparse::pool_kv_rows(*p, a, s.1)
                    })?
                }
                Op::CacheComp(c) => {
                    if r > 0 && n.ty.placement == Placement::Replicated {
                        outs[0].clone()
                    } else {
                        let sh = sizes.shape(&g.kept[c.kept as usize].shape)?;
                        let a = [args[0], args[1], args[2]];
                        store.rank(r).state_rows(
                            c.kept as usize,
                            [sh[0], sh[1], sh[2]],
                            |ctx, buf| crate::sparse::cache_comp_rows(*c, a, sh[0], ctx, buf),
                        )?
                    }
                }
                Op::GroupIndex(gi) if gi.raw_state.is_some() => {
                    if r > 0 && n.ty.placement == Placement::Replicated {
                        outs[0].clone()
                    } else {
                        let (ri, gi_idx) = (
                            gi.raw_state.expect("checked") as usize,
                            gi.group_cache.expect("checked") as usize,
                        );
                        let (rs, gs) = (
                            sizes.shape(&g.kept[ri].shape)?,
                            sizes.shape(&g.kept[gi_idx].shape)?,
                        );
                        let (seqs, ctx) = (gs[0], gs[1]);
                        store.rank(r).state_pair(ri, rs, gi_idx, gs, |r_s, g_c| {
                            if gi.tree {
                                let a = [
                                    args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                                    args[7], args[8], args[9],
                                ];
                                crate::group_index::group_index_tree(*gi, a, seqs, ctx, r_s, g_c)
                            } else {
                                let a = [
                                    args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                                    args[7],
                                ];
                                crate::group_index::group_index_rows(*gi, a, seqs, ctx, r_s, g_c)
                            }
                        })?
                    }
                }
                Op::Qsa(q) if q.block_cache.is_some() => {
                    if r > 0 && n.ty.placement == Placement::Replicated {
                        outs[0].clone()
                    } else if let Op::Append(ki) = g.node(n.args[1]).op
                        && g.node(n.args[1]).args[1..3] == n.args[3..5]
                        && matches!(g.node(n.args[2]).op, Op::Weight(_))
                        && let Some(k_arg) = store
                            .rank(r)
                            .kept
                            .get(ki as usize)
                            .and_then(Option::as_ref)
                            .cloned()
                    {
                        let mr_full = match q.mrope_arg() {
                            Some(mi_arg) => match g.node(n.args[mi_arg]).op {
                                Op::Append(mi)
                                    if g.node(n.args[mi_arg]).args[1..3] == n.args[3..5] =>
                                {
                                    store
                                        .rank(r)
                                        .kept
                                        .get(mi as usize)
                                        .and_then(Option::as_ref)
                                        .cloned()
                                }
                                _ => Some(args[mi_arg].clone()),
                            },
                            None => None,
                        };
                        let mr_ok = mr_full
                            .as_ref()
                            .is_none_or(|m| m.shape[1] == k_arg.shape[1]);
                        if mr_ok {
                            let idx = q.block_cache.expect("checked") as usize;
                            let s = sizes.shape(&g.kept[idx].shape)?;
                            let (a, ids) = ([args[0], &k_arg, args[2]], [args[3], args[4]]);
                            let cap = s[1].max(k_arg.shape[1]);
                            store.rank(r).state_rows(idx, [s[0], cap, s[2]], |c, bk| {
                                qsa::qsa_rows_cached(q, a, ids, mr_full.as_ref(), c, bk)
                            })?
                        } else {
                            ctx(r, (first, whole_col)).eval(&num, &n.op, &args)?
                        }
                    } else {
                        ctx(r, (first, whole_col)).eval(&num, &n.op, &args)?
                    }
                }
                Op::Select(Select::TopK { .. }) => {
                    let k = *wants[r].last().expect("verified rank");
                    cpu::top_k(args[0], k, first, whole_col)?
                }
                Op::Select(Select::Balance { experts, extra, tp }) => {
                    crate::balance::balance(args[0], *experts as usize, *extra, *tp, parts, r)?
                }
                Op::Row(row) if joins(row).is_some() => {
                    let at = joins(row).expect("found");
                    ctx(r, (first, whole_col)).stages(&num, &row.0[..at], &args)?
                }
                op => ctx(r, (first, whole_col)).eval(&num, op, &args)?,
            });
        }
        if let Op::Row(row) = &n.op
            && let Some(at) = joins(row)
        {
            let sums = match row.0[at] {
                Stage::AllReduce => vec![all_reduce(&num, &outs)?; ranks],
                Stage::ReduceScatter => scatter(&all_reduce(&num, &outs)?, parts),
                Stage::GatherRows => vec![gather_rows(&outs)?; ranks],
                Stage::OwnRows => scatter(&outs[0], parts),
                _ => vec![all_gather(&outs)?; ranks],
            };
            let rest = &row.0[at + 1..];
            // Stages past the sum are operand-free.
            outs = (0..ranks)
                .map(|r| ctx(r, (0, 0)).stages(&num, rest, &[&sums[r]]))
                .collect::<Result<_, _>>()?;
        }
        for (r, out) in outs.into_iter().enumerate() {
            if out.shape != wants[r] || out.dtype() != n.ty.dtype {
                let msg = format!(
                    "node {i} {:?} gave {:?}, graph says {:?}",
                    n.op, out.shape, wants[r]
                );
                return Err(Error::Mismatch(msg));
            }
            values[r][i] = Some(out);
        }
        for a in reads(g, &picked, n).filter(|a| last[a.0 as usize] == step) {
            for held in &mut values {
                held[a.0 as usize] = None;
            }
        }
    }
    let mut outputs = Vec::with_capacity(e.outputs.len());
    for o in &e.outputs {
        let at = o.node.0 as usize;
        let first = values[0][at].clone().expect("outputs are needed");
        if values[1..].iter().any(|v| v[at].as_ref() != Some(&first)) {
            return Err(Error::Mismatch(format!("ranks disagree on node {at}")));
        }
        outputs.push(first);
    }
    Ok(outputs)
}

/// The first table row a gather holds on rank `r`.
fn first_row(g: &Graph, n: &Node, sizes: &Sizes, parts: &Parts, r: usize) -> Result<usize, Error> {
    crate::balance::first_row(g, n, parts, r, |t| Ok(sizes.shape(&t.ty.shape)?[0]))
}

/// Global `(first, whole)` for a split select op.
fn split_range(
    g: &Graph,
    n: &Node,
    sizes: &Sizes,
    parts: &Parts,
    r: usize,
) -> Result<(usize, usize), Error> {
    let has_share = matches!(&n.op, Op::Select(Select::TopK { .. } | Select::Take))
        || matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::Allow));
    if has_share && let Some(x) = n.args.first().map(|a| g.node(*a)) {
        let last = x.ty.rank().saturating_sub(1) as u32;
        let whole = *sizes.shape(&x.ty.shape)?.last().unwrap_or(&0);
        if let Placement::Split { axis, groups } = x.ty.placement
            && axis == last
        {
            let (first, _) = part(parts, last, groups, whole, r)?;
            return Ok((first, whole));
        }
        return Ok((0, whole));
    }
    Ok((first_row(g, n, sizes, parts, r)?, 0))
}

/// Run order: a leaf waits for its first reader.
fn order(g: &Graph, needed: &[bool], picked: &[bool]) -> Vec<usize> {
    let leaf = |i: usize| g.nodes[i].args.is_empty();
    let (mut out, mut placed) = (Vec::new(), vec![false; g.nodes.len()]);
    for (i, n) in g.nodes.iter().enumerate() {
        // A picked gather runs inside its consuming matmul.
        if !needed[i] || picked[i] || leaf(i) {
            continue;
        }
        for a in reads(g, picked, n).map(|a| a.0 as usize) {
            if leaf(a) && !placed[a] {
                placed[a] = true;
                out.push(a);
            }
        }
        out.push(i);
    }
    // An unread leaf is an output.
    for i in 0..g.nodes.len() {
        if needed[i] && leaf(i) && !placed[i] {
            out.push(i);
        }
    }
    out
}

/// Gathers that only matmuls read, as their weights.
fn picked(g: &Graph, needed: &[bool], outputs: impl Iterator<Item = NodeId>) -> Vec<bool> {
    let gather = |n: &Node| matches!(n.op, Op::Select(Select::Gather));
    let mut picked: Vec<bool> = g.nodes.iter().map(gather).collect();
    for o in outputs {
        picked[o.0 as usize] = false;
    }
    for n in g
        .nodes
        .iter()
        .zip(needed)
        .filter(|(_, k)| **k)
        .map(|(n, _)| n)
    {
        for (at, a) in n.args.iter().enumerate() {
            if !(matches!(n.op, Op::Matmul) && at == 1) {
                picked[a.0 as usize] = false;
            }
        }
    }
    picked
}

/// The values `n` reads: a picked gather's own arguments too.
fn reads<'a>(g: &'a Graph, picked: &'a [bool], n: &'a Node) -> impl Iterator<Item = NodeId> + 'a {
    let inner = |a: &NodeId| match picked[a.0 as usize] {
        true => g.node(*a).args.clone(),
        false => Vec::new(),
    };
    n.args
        .iter()
        .flat_map(move |a| std::iter::once(*a).chain(inner(a)))
}

/// Which nodes the outputs depend on.
fn reachable(g: &Graph, outputs: impl Iterator<Item = NodeId>) -> Vec<bool> {
    let mut needed = vec![false; g.nodes.len()];
    for o in outputs {
        needed[o.0 as usize] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if needed[i] {
            for a in &g.nodes[i].args {
                needed[a.0 as usize] = true;
            }
        }
    }
    needed
}

struct Context<'a> {
    sizes: &'a Sizes<'a>,
    entry: usize,
    inputs: &'a [Tensor],
    weights: &'a [Cow<'a, Tensor>],
    /// This rank's `(first, whole)` share on a split axis.
    share: (usize, usize),
}

impl Context<'_> {
    fn eval(&self, num: &Numerics, op: &Op, args: &[&Tensor]) -> Result<Tensor, Error> {
        match op {
            Op::Input { entry, port } if *entry as usize == self.entry => {
                Ok(self.inputs[*port as usize].clone())
            }
            Op::Input { .. } => Err(Error::Unsupported("another entry's input".into())),
            Op::Weight(i) => weight(&self.weights[*i as usize]),
            Op::Matmul => cpu::matmul(num, args[0], args[1]),
            Op::Attend(a) if a.packed() => {
                cpu::attend_packed(num, a, [args[0], args[1], args[2]], args[3])
            }
            Op::Attend(a) if a.tree => crate::cpu_tree_attn::eval_attend(num, a, args),
            Op::Attend(a) if a.ragged => {
                let keys = a.ids_arg().map(|i| args[i]);
                let extra = [a.sinks_arg(), a.rel_bias_arg(), a.slot_bias_arg()]
                    .map(|i| i.map(|i| args[i]));
                cpu::attend_rows(
                    num,
                    a,
                    [args[0], args[1], args[2]],
                    [args[3], args[4]],
                    keys,
                    extra,
                )
            }
            Op::Attend(a) => {
                let keys = a.ids_arg().map(|i| args[i]);
                let extra = [a.sinks_arg(), a.rel_bias_arg(), a.slot_bias_arg()]
                    .map(|i| i.map(|i| args[i]));
                cpu::attend(num, a, [args[0], args[1], args[2]], keys, extra)
            }
            Op::Conv(c) => cpu::conv(args[0], args[1], c.dilation as usize),
            Op::Delta(d) => {
                crate::cpu_tree::delta(num, d, [args[0], args[1], args[2], args[3], args[4]])
            }
            Op::Ssm(_) => crate::ssm::ssm(num, [args[0], args[1], args[2], args[3], args[4]]),
            Op::GroupIndex(gi) => crate::group_index::group_index(
                *gi,
                [
                    args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                ],
            ),
            Op::Hca(h) => crate::hca::hca(*h, args),
            Op::PoolKv(p) => crate::sparse::pool_kv(*p, [args[0], args[1], args[2]]),
            Op::SparseIndex(s) => crate::sparse::sparse_index(*s, args),
            Op::DualAttend(d) => crate::sparse::dual_attend(*d, args),
            Op::CacheComp(_) => lacks("kept rows outside a launch"),
            Op::Qsa(q) if q.ragged => {
                let mrope = q.mrope_arg().map(|i| args[i]);
                qsa::qsa_rows(q, [args[0], args[1], args[2]], [args[3], args[4]], mrope)
            }
            Op::Qsa(q) => {
                let mrope = q.mrope_arg().map(|i| args[i]);
                qsa::qsa(q, [args[0], args[1], args[2]], mrope)
            }
            Op::Mask(mask) => cpu::masked(*mask, args[0]),
            Op::Row(row) => self.stages(num, &row.0, args),
            Op::Select(Select::Gather) => cpu::gather(args[0], args[1], self.share.0),
            Op::Select(Select::Take) => cpu::take(args[0], args[1], self.share.0),
            Op::Select(Select::TopK { k }) => {
                let width = args[0].rows().1;
                cpu::top_k(args[0], self.sizes.expr(k)?, 0, width)
            }
            Op::Select(Select::Balance { .. }) => Ok(args[0].clone()),
            Op::Append(_) | Op::Compact(_) => lacks("kept rows outside a launch"),
            Op::View(View::Concat) => concat(args[0], args[1]),
            Op::View(v) => self.view(v, args[0]),
            Op::Cast(dtype) => Ok(args[0].cast(*dtype)?),
            Op::Mean(axis) => cpu::mean(num, args[0], *axis as usize, None),
            Op::Max(axis) => crate::cpu_tree::max_axis(args[0], *axis as usize),
            Op::Mix(axis) => cpu::mean(num, args[0], *axis as usize, Some(args[1])),
        }
    }

    /// `stages` over `args[0]`, operands from the rest in order.
    fn stages(&self, num: &Numerics, stages: &[Stage], args: &[&Tensor]) -> Result<Tensor, Error> {
        let mut x = args[0].clone();
        let mut rest = args[1..].iter();
        for s in stages {
            let operand = (s.operands() == 1).then(|| *rest.next().expect("verified"));
            x = cpu::stage(num, s, &x, operand, self.share)?;
        }
        Ok(x)
    }

    fn view(&self, v: &View, x: &Tensor) -> Result<Tensor, Error> {
        match v {
            View::Reshape(s) => Ok(x.reshaped(self.sizes.shape(s)?)),
            View::Slice { axis, start, len } => {
                let (start, len) = (self.sizes.expr(start)?, self.sizes.expr(len)?);
                Ok(slice(x, *axis as usize, start, len))
            }
            View::Permute(order) => Ok(permute(x, order)),
            View::Expand { axis, to } => Ok(expand(x, *axis as usize, self.sizes.expr(to)?)),
            View::Concat => lacks("concat with one argument"),
        }
    }
}

/// Ops that trace and verify but do not run yet.
fn lacks(what: &str) -> Result<Tensor, Error> {
    Err(Error::Unsupported(what.into()))
}
