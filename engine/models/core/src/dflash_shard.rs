//! Tensor-parallel sharding for DFlash, DFlash2 and KFly drafters.

use tessera_graph::{
    DType, DimExpr, Graph, Node, NodeId, Numerics, Op, Parts, PathSeg, Placement, Row as GraphRow,
    Select, Shape, Sharded, Shares, Stage, TensorType, VerifyError, View, adopt_split as fit_split,
    shard_mode, verify,
};

pub fn insert_stage(g: &mut Graph, at: NodeId, stage: Stage) {
    let new = NodeId(at.0 + 1);
    let remap = |n: &mut NodeId| {
        n.0 += u32::from(*n >= new);
        if *n == at {
            *n = new;
        }
    };
    g.nodes[new.0 as usize..]
        .iter_mut()
        .for_each(|n| n.args.iter_mut().for_each(remap));
    let ty = g.node(at).ty.clone();
    let op = Op::Row(GraphRow(vec![stage]));
    let node = Node {
        op,
        args: vec![at],
        ty,
        numerics: Some(Numerics::default()),
    };
    g.nodes.insert(new.0 as usize, node);
    g.entries
        .iter_mut()
        .flat_map(|e| &mut e.outputs)
        .for_each(|o| remap(&mut o.node));
    for r in &mut g.regions {
        r.start.0 += u32::from(r.start >= new);
        r.end.0 += u32::from(r.end >= new);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(remap);
    }
}

pub fn split_weight(g: &mut Graph, node: NodeId, axis: u32) -> bool {
    let Op::Weight(w) = g.node(node).op else {
        return false;
    };
    let ty = &mut g.weights[w as usize].ty;
    if ty.rank() != 2 || ty.placement != Placement::Replicated {
        return false;
    }
    ty.placement = Placement::split(axis);
    true
}

fn ensure_split_weight(g: &mut Graph, node: NodeId, axis: u32) -> bool {
    let Op::Weight(w) = g.node(node).op else {
        return false;
    };
    let ty = &mut g.weights[w as usize].ty;
    if ty.rank() != 2 {
        return false;
    }
    if ty.placement == Placement::Replicated {
        ty.placement = Placement::split(axis);
    }
    ty.placement == Placement::split(axis)
}

fn split_vector(g: &mut Graph, node: NodeId) -> bool {
    let Op::Weight(w) = g.node(node).op else {
        return false;
    };
    let wt = &mut g.weights[w as usize];
    let scale = matches!(
        wt.path.last(),
        Some(PathSeg::Field(f)) if f == "suh" || f == "svh"
    );
    if !scale || wt.ty.rank() != 1 {
        return false;
    }
    if wt.ty.placement == Placement::Replicated {
        wt.ty.placement = Placement::split(0);
    }
    wt.ty.placement == Placement::split(0)
}

/// Splits trailing `svh` after `hadamard` and returns it.
fn rotated_out(g: &mut Graph, id: NodeId) -> NodeId {
    let mut cur = id;
    for _ in 0..2 {
        let mut readers = (0..g.nodes.len())
            .map(|k| NodeId(k as u32))
            .filter(|n| g.node(*n).args.contains(&cur));
        let (Some(next), None) = (readers.next(), readers.next()) else {
            break;
        };
        let n = g.node(next);
        match &n.op {
            Op::Row(r) if r.0.iter().all(|s| matches!(s, Stage::Hadamard { .. })) => {
                cur = next;
            }
            Op::Row(r) if r.0 == [Stage::Mul] && n.args.len() == 2 => {
                let other = if n.args[0] == cur {
                    n.args[1]
                } else {
                    n.args[0]
                };
                if split_vector(g, other) {
                    cur = next;
                }
                break;
            }
            _ => break,
        }
    }
    cur
}

/// Field name and rotated flag for a linear weight.
fn linear_role(path: &[PathSeg]) -> Option<(&str, bool)> {
    match path {
        [.., PathSeg::Field(role), PathSeg::Field(leaf)] if leaf == "w" => {
            Some((role.as_str(), true))
        }
        [.., PathSeg::Field(role)] => Some((role.as_str(), false)),
        _ => None,
    }
}

pub fn adopt_split(out: &mut Graph, g: Graph, parts: &Parts, shares: &Shares) -> bool {
    let mut next = out.clone();
    if !fit_split(&mut next, g, parts, shares) || verify(&next).is_err() {
        return false;
    }
    *out = next;
    true
}

/// Replaces full-logits top-k with per-rank top-k and small gather.
pub fn shard_topk(out: &mut Graph, parts: &Parts, shares: &Shares) {
    let mut start = 0usize;
    while let Some(next) = shard_topk_from(out, parts, shares, start) {
        start = next;
    }
}

fn shard_topk_from(out: &mut Graph, parts: &Parts, shares: &Shares, start: usize) -> Option<usize> {
    let nr = parts.ranks() as u64;
    if nr <= 1 || parts.0.windows(2).any(|w| w[0] != w[1]) {
        return None;
    }
    let gather_op = Op::Row(GraphRow(vec![Stage::AllGather]));
    let mut found = None;
    for (i, n) in out.nodes.iter().enumerate().skip(start) {
        let Op::Select(Select::TopK { k }) = &n.op else {
            continue;
        };
        let [gather_id] = n.args[..] else {
            continue;
        };
        let gnode = out.node(gather_id);
        if gnode.op != gather_op {
            continue;
        }
        let local_id = gnode.args[0];
        let lnode = out.node(local_id);
        let Placement::Split { axis: 1, groups } = lnode.ty.placement else {
            continue;
        };
        if lnode.ty.rank() != 2 {
            continue;
        }
        let cands_id = NodeId(i as u32);
        if out
            .regions
            .iter()
            .any(|r| r.start <= cands_id && r.end > cands_id)
        {
            continue;
        }
        let val = |d: &DimExpr| d.value(&out.dims, &|_| None);
        let n_expr = lnode.ty.shape.0[0].clone();
        let Some(vocab) = val(&lnode.ty.shape.0[1]) else {
            continue;
        };
        let Some(k_val) = val(k) else {
            continue;
        };
        let even = parts.counts((nr * k_val) as usize) == Some(vec![k_val as usize; nr as usize]);
        let counts = parts.split_counts(vocab as usize, groups);
        if !even
            || vocab > (1u64 << 24)
            || k_val == 0
            || counts.is_none_or(|c| c.iter().any(|&v| v < k_val as usize))
        {
            continue;
        }
        let unary_id = out.nodes.iter().enumerate().find_map(|(j, u)| {
            (u.op == Op::Select(Select::Take) && u.args == [gather_id, cands_id])
                .then_some(NodeId(j as u32))
        });
        found = Some((
            local_id, gather_id, cands_id, unary_id, n_expr, k_val, vocab,
        ));
        break;
    }
    let (local_id, gather_id, cands_id, unary_id, n_expr, k_val, vocab) = found?;
    let mut tried = out.clone();
    let pos = cands_id.0 as usize;
    let mut built: Vec<Node> = Vec::with_capacity(16);
    let dummy = TensorType::new(Vec::<DimExpr>::new(), DType::F32);
    let mut push = |op: Op, args: Vec<NodeId>, reduces: bool| -> NodeId {
        let id = NodeId((pos + built.len()) as u32);
        built.push(Node {
            op,
            args,
            ty: dummy.clone(),
            numerics: reduces.then(Numerics::default),
        });
        id
    };
    let rk = DimExpr::Const(nr * k_val);
    let pair_in = Shape(vec![n_expr.clone(), rk.clone(), DimExpr::Const(1)]);
    let flat = Shape(vec![n_expr, rk.clone()]);
    let local_idx = push(Op::Select(Select::TopK { k: rk }), vec![local_id], false);
    let raw_val = push(Op::Select(Select::Take), vec![local_id, local_idx], false);
    let local_idx_f = push(Op::Cast(DType::F32), vec![local_idx], false);
    let pad = push(
        Op::Row(GraphRow(vec![
            Stage::Shift(-((vocab - 1) as f32)),
            Stage::Max(0.0),
            Stage::Min(1.0),
            Stage::Scale(-1e30),
            Stage::Scale(1e10),
        ])),
        vec![local_idx_f],
        false,
    );
    let local_val = push(
        Op::Row(GraphRow(vec![Stage::Add])),
        vec![raw_val, pad],
        false,
    );
    let val_3 = push(
        Op::View(View::Reshape(pair_in.clone())),
        vec![local_val],
        false,
    );
    let idx_3 = push(Op::View(View::Reshape(pair_in)), vec![local_idx_f], false);
    let both_3 = push(Op::View(View::Concat), vec![val_3, idx_3], false);
    let both = push(Op::View(View::Permute(vec![0, 2, 1])), vec![both_3], false);
    let gathered = push(Op::Row(GraphRow(vec![Stage::AllGather])), vec![both], true);
    let all_val_3 = push(
        Op::View(View::Slice {
            axis: 1,
            start: 0u64.into(),
            len: 1u64.into(),
        }),
        vec![gathered],
        false,
    );
    let all_val = push(
        Op::View(View::Reshape(flat.clone())),
        vec![all_val_3],
        false,
    );
    let all_idx_3 = push(
        Op::View(View::Slice {
            axis: 1,
            start: 1u64.into(),
            len: 1u64.into(),
        }),
        vec![gathered],
        false,
    );
    let all_idx_f = push(Op::View(View::Reshape(flat)), vec![all_idx_3], false);
    let pick = push(
        Op::Select(Select::TopK {
            k: DimExpr::Const(k_val),
        }),
        vec![all_val],
        false,
    );
    let bits = (vocab as f32).to_bits();
    let pad_id = f32::from_bits(if bits & 0xffff == 0 {
        bits
    } else {
        (bits & !0xffff) + 0x1_0000
    });
    let first_idx = push(
        Op::View(View::Slice {
            axis: 1,
            start: 0u64.into(),
            len: 1u64.into(),
        }),
        vec![all_idx_f],
        false,
    );
    let pad_col = push(
        Op::Row(GraphRow(vec![Stage::Scale(0.0), Stage::Shift(pad_id)])),
        vec![first_idx],
        false,
    );
    let idx_ext = push(Op::View(View::Concat), vec![all_idx_f, pad_col], false);
    let global_idx_f = push(Op::Select(Select::Take), vec![idx_ext, pick], false);
    let global_cands = push(Op::Cast(DType::U32), vec![global_idx_f], false);
    let new_unary = unary_id.map(|_| push(Op::Select(Select::Take), vec![all_val, pick], false));
    let shift = built.len() as u32;
    let old_cands = NodeId(cands_id.0 + shift);
    let old_unary = unary_id.map(|u| NodeId(u.0 + shift));
    let remap = |n: &mut NodeId| {
        if n.0 >= pos as u32 {
            n.0 += shift;
        }
        if *n == old_cands {
            *n = global_cands;
        } else if let (Some(ou), Some(nu)) = (old_unary, new_unary)
            && *n == ou
        {
            *n = nu;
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
        if r.end == NodeId(gather_id.0 + 1) && r.outputs.contains(&gather_id) {
            r.end = gather_id;
            for o in &mut r.outputs {
                if *o == gather_id {
                    *o = local_id;
                }
            }
        }
        if r.start.0 >= pos as u32 {
            r.start.0 += shift;
        }
        if r.end.0 >= pos as u32 {
            r.end.0 += shift;
        }
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(remap);
    }
    let next = if adopt_split(out, tried, parts, shares) {
        pos + shift as usize + 1
    } else {
        pos + 1
    };
    Some(next)
}

/// Inserts `stage` after `at`, remapping only `TopK` and `Take` readers.
fn insert_stage_topk(g: &mut Graph, at: NodeId, stage: Stage) {
    let new = NodeId(at.0 + 1);
    let shift = |n: &mut NodeId| {
        n.0 += u32::from(*n >= new);
    };
    let remap = |n: &mut NodeId| {
        shift(n);
        if *n == at {
            *n = new;
        }
    };
    for n in &mut g.nodes[new.0 as usize..] {
        if matches!(n.op, Op::Select(Select::TopK { .. } | Select::Take)) {
            n.args.iter_mut().for_each(remap);
        } else {
            n.args.iter_mut().for_each(shift);
        }
    }
    let ty = g.node(at).ty.clone();
    let op = Op::Row(GraphRow(vec![stage]));
    let node = Node {
        op,
        args: vec![at],
        ty,
        numerics: Some(Numerics::default()),
    };
    g.nodes.insert(new.0 as usize, node);
    g.entries
        .iter_mut()
        .flat_map(|e| &mut e.outputs)
        .for_each(|o| shift(&mut o.node));
    for r in &mut g.regions {
        r.start.0 += u32::from(r.start >= new);
        r.end.0 += u32::from(r.end >= new);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

/// Nodes transitively reachable from `seed` indices.
fn reachable(g: &Graph, seed: impl Fn(usize, &Node) -> bool) -> Vec<bool> {
    let mut seen = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        if seed(i, n) || n.args.iter().any(|a| seen[a.0 as usize]) {
            seen[i] = true;
        }
    }
    seen
}

/// Shards shortlist Markov head with batched gather and reduce.
fn split_shortlist_markov(tried: &mut Graph, w2_gathers: &[NodeId], from_head: &[bool]) -> bool {
    let from_gather = reachable(tried, |i, _| w2_gathers.contains(&NodeId(i as u32)));
    let logits_outs: Vec<NodeId> = tried
        .entries
        .iter()
        .flat_map(|e| &e.outputs)
        .filter(|o| o.role == tessera_graph::Role::Logits)
        .map(|o| o.node)
        .collect();
    let mut actions: Vec<(NodeId, u8)> = Vec::new();
    for &g in w2_gathers {
        actions.push((g, 0));
    }
    for n in &tried.nodes {
        if let Op::Select(Select::TopK { .. }) = n.op
            && let Some(&src) = n.args.first()
            && from_head[src.0 as usize]
            && !from_gather[src.0 as usize]
            && !logits_outs.contains(&src)
        {
            actions.push((src, 1));
        }
    }
    for lo in logits_outs {
        actions.push((lo, 2));
    }
    if actions.len() <= w2_gathers.len() {
        return false;
    }
    actions.sort_unstable_by_key(|&(id, _)| std::cmp::Reverse(id.0));
    actions.dedup_by_key(|a| a.0);
    for (id, kind) in actions {
        match kind {
            0 => insert_stage(tried, id, Stage::AllReduce),
            1 => insert_stage_topk(tried, id, Stage::AllGather),
            _ => insert_stage(tried, id, Stage::AllGather),
        }
    }
    true
}

/// Splits vocab-sharded `head` + `markov_head.markov_w2` together for DSpark.
fn split_markov_head(tried: &mut Graph, head_w: NodeId) -> bool {
    let Some(w2_idx) = tried.weights.iter().position(|wt| {
        matches!(
            wt.path.as_slice(),
            [PathSeg::Field(a), PathSeg::Field(b)] if a == "markov_head" && b == "markov_w2"
        )
    }) else {
        return false;
    };
    if !split_weight(tried, head_w, 0) {
        return false;
    }
    let w2_ty = &mut tried.weights[w2_idx].ty;
    if w2_ty.rank() != 2 || w2_ty.placement != Placement::Replicated {
        return false;
    }
    w2_ty.placement = Placement::split(0);
    let Op::Weight(head_u32) = tried.node(head_w).op else {
        return false;
    };
    let from_head = reachable(tried, |_, n| n.op == Op::Weight(head_u32));
    let w2_u32 = w2_idx as u32;
    let w2_gathers: Vec<NodeId> = tried
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            (n.op == Op::Select(Select::Gather) && tried.node(n.args[0]).op == Op::Weight(w2_u32))
                .then_some(NodeId(i as u32))
        })
        .collect();
    if !w2_gathers.is_empty() {
        return split_shortlist_markov(tried, &w2_gathers, &from_head);
    }
    let mut ats: Vec<NodeId> = tried
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Select(Select::TopK { .. }) => {
                n.args.first().copied().filter(|a| from_head[a.0 as usize])
            }
            _ => None,
        })
        .collect();
    if ats.is_empty() {
        return false;
    }
    let has_out_topk = ats.iter().any(|&at| {
        tried
            .entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == at)
    });
    if has_out_topk {
        ats.extend(
            tried
                .entries
                .iter()
                .flat_map(|e| &e.outputs)
                .filter(|o| o.role == tessera_graph::Role::Logits)
                .map(|o| o.node),
        );
    }
    ats.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    ats.dedup();
    for at in ats {
        let is_out = tried
            .entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == at);
        if has_out_topk && !is_out {
            insert_stage_topk(tried, at, Stage::AllGather);
        } else {
            insert_stage(tried, at, Stage::AllGather);
        }
    }
    true
}

/// Row-score matmuls fed by gathers of head rows.
fn row_scores(g: &Graph, readers: &[NodeId]) -> Option<Vec<NodeId>> {
    let mut out = Vec::with_capacity(readers.len());
    for &r in readers {
        if g.node(r).op != Op::Select(Select::Gather) {
            return None;
        }
        let mut cur = r;
        let at = (0..6).find_map(|_| {
            let mut next = (0..g.nodes.len())
                .map(|k| NodeId(k as u32))
                .filter(|n| g.node(*n).args.contains(&cur));
            let (Some(n), None) = (next.next(), next.next()) else {
                return Some(None);
            };
            let node = g.node(n);
            if node.op == Op::Matmul {
                return Some((node.args.get(1) == Some(&cur)).then_some(n));
            }
            cur = n;
            None
        })??;
        out.push(at);
    }
    out.sort_unstable();
    Some(out)
}

/// Small bridge projections replicated to avoid costly `AllReduce`s.
fn is_small_bridge_weight(path: &[PathSeg]) -> bool {
    match path {
        [PathSeg::Field(a), PathSeg::Field(b)] => {
            a == "bridge" && matches!(b.as_str(), "gate" | "gate_bias" | "pred_gate" | "prev")
        }
        [.., PathSeg::Field(leaf)] => leaf == "bridge_write",
        _ => false,
    }
}

/// Shards a DFlash/DFlash2/KFly graph across ranks in `parts`.
pub fn shard(g: &Graph, parts: &Parts, shares: &Shares) -> Result<Sharded, VerifyError> {
    let filtered = |w: u32, shape: &[usize], axis: usize, count: usize| {
        !is_small_bridge_weight(&g.weights[w as usize].path) && shares(w, shape, axis, count)
    };
    let mut sharded = shard_mode(g, parts, &filtered, false)?;
    let out = &mut sharded.graph;
    // Shard `fc` (AllGather) and conv-wrapped `o`/`down` (AllReduce).
    let mut i = 0;
    while i < out.nodes.len() {
        let id = NodeId(i as u32);
        i += 1;
        let node = out.node(id);
        let Some(&w_node) = (node.op == Op::Matmul).then(|| &node.args[1]) else {
            continue;
        };
        let Op::Weight(w) = out.node(w_node).op else {
            continue;
        };
        let wt = &out.weights[w as usize];
        if wt.ty.placement != Placement::Replicated {
            continue;
        }
        let mut tried = out.clone();
        let Some((role, rotated)) = linear_role(&wt.path) else {
            continue;
        };
        let top_level = wt.path.len() == if rotated { 2 } else { 1 };
        match role {
            "fc" | "head" if top_level => {
                let others: Vec<NodeId> = (0..out.nodes.len())
                    .filter(|&k| k + 1 != i)
                    .map(|k| NodeId(k as u32))
                    .filter(|&k| {
                        out.node(k)
                            .args
                            .iter()
                            .any(|a| out.node(*a).op == Op::Weight(w))
                    })
                    .collect();
                let (mut other_mm, mut other_rest) = (Vec::new(), Vec::new());
                for &k in &others {
                    let n = out.node(k);
                    if matches!(role, "fc" | "head")
                        && n.op == Op::Matmul
                        && n.args
                            .get(1)
                            .is_some_and(|a| out.node(*a).op == Op::Weight(w))
                    {
                        other_mm.push(k);
                    } else {
                        other_rest.push(k);
                    }
                }
                // Gathered head rows give partial row scores.
                let sums = match role {
                    "head" => row_scores(out, &other_rest),
                    _ => other_rest.is_empty().then(Vec::new),
                };
                let Some(sums) = sums else {
                    continue;
                };
                if !sums.is_empty() {
                    if !split_weight(&mut tried, w_node, 0) {
                        continue;
                    }
                    let mut mms = vec![id];
                    mms.extend(other_mm);
                    mms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                    let mut all_ops: Vec<(NodeId, bool)> = sums
                        .into_iter()
                        .map(|s| (s, true))
                        .chain(mms.into_iter().map(|m| (m, false)))
                        .collect();
                    all_ops.sort_unstable_by_key(|&(a, _)| std::cmp::Reverse(a.0));
                    for (at, is_sum) in all_ops {
                        if is_sum {
                            insert_stage(&mut tried, at, Stage::AllReduce);
                        } else {
                            let target = if rotated {
                                rotated_out(&mut tried, at)
                            } else {
                                at
                            };
                            insert_stage(&mut tried, target, Stage::AllGather);
                        }
                    }
                } else if role == "head" && !rotated && split_markov_head(&mut tried, w_node) {
                    // Markov steps gather vocab logits before each top-k.
                } else {
                    if !split_weight(&mut tried, w_node, 0) {
                        continue;
                    }
                    let mut mms = vec![id];
                    mms.extend(other_mm);
                    mms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                    for m in mms {
                        let at = if rotated {
                            rotated_out(&mut tried, m)
                        } else {
                            m
                        };
                        insert_stage(&mut tried, at, Stage::AllGather);
                    }
                }
            }
            "kernel_projection" => {
                let others: Vec<NodeId> = (0..out.nodes.len())
                    .filter(|&k| k + 1 != i)
                    .map(|k| NodeId(k as u32))
                    .filter(|&k| {
                        out.node(k)
                            .args
                            .iter()
                            .any(|a| out.node(*a).op == Op::Weight(w))
                    })
                    .collect();
                let mut mms = vec![id];
                let mut ok = true;
                for &k in &others {
                    let n = out.node(k);
                    if n.op == Op::Matmul
                        && n.args
                            .get(1)
                            .is_some_and(|a| out.node(*a).op == Op::Weight(w))
                    {
                        mms.push(k);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok || !split_weight(&mut tried, w_node, 0) {
                    continue;
                }
                mms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                for m in mms {
                    let at = if rotated {
                        rotated_out(&mut tried, m)
                    } else {
                        m
                    };
                    insert_stage(&mut tried, at, Stage::AllGather);
                }
            }
            "o" | "down" => {
                let mut mms: Vec<NodeId> = (0..out.nodes.len())
                    .map(|k| NodeId(k as u32))
                    .filter(|&k| {
                        let n = out.node(k);
                        n.op == Op::Matmul
                            && n.args
                                .get(1)
                                .is_some_and(|a| out.node(*a).op == Op::Weight(w))
                    })
                    .collect();
                let mut stack: Vec<NodeId> = mms.iter().map(|&k| out.node(k).args[0]).collect();
                let mut seen = vec![false; out.nodes.len()];
                while let Some(cur) = stack.pop() {
                    if std::mem::replace(&mut seen[cur.0 as usize], true) {
                        continue;
                    }
                    let n = out.node(cur);
                    if (n.op == Op::Matmul && ensure_split_weight(&mut tried, n.args[1], 0))
                        || ensure_split_weight(&mut tried, cur, 0)
                        || split_vector(&mut tried, cur)
                    {
                        continue;
                    }
                    stack.extend_from_slice(&n.args);
                }
                split_weight(&mut tried, w_node, 1);
                mms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                for m in mms {
                    insert_stage(&mut tried, m, Stage::AllReduce);
                }
            }
            _ => continue,
        }
        adopt_split(out, tried, parts, shares);
    }
    shard_topk(out, parts, shares);
    verify(out)?;
    sharded.whole.retain(|w| {
        let wt = &sharded.graph.weights[w.weight as usize];
        wt.ty.placement == Placement::Replicated && !is_small_bridge_weight(&wt.path)
    });
    Ok(sharded)
}
