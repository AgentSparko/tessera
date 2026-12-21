//! Orders ops so the fewest temporary elements are live.

use crate::assign::{CopyKernel, Packing, assign, scratch_bytes};
use crate::selected::{Home, Op, Selected, Val, Value};
use crate::pack_shape;
use crate::schedule::OpMeta;
use crate::strip::{StripOp, StripVal, build_strip_plan};
use std::collections::VecDeque;

/// A value's length when it lives in temporaries, else 0.
fn temp_len(v: &Value) -> usize {
    if v.home == Home::Temp { v.len } else { 0 }
}

fn distinct_base<'a>(s: &'a Selected, reads: &'a [Val]) -> impl Iterator<Item = Val> + 'a {
    reads.iter().enumerate().filter_map(move |(k, &r)| {
        let b = s.base_val(r);
        (!reads[..k].iter().any(|&p| s.base_val(p) == b)).then_some(b)
    })
}

/// Runs the ready op that grows live memory least.
pub fn schedule(s: &Selected) -> Vec<usize> {
    order(s, None)
}

/// Runs ready ops in concurrent waves with low growth.
pub fn schedule_waves(s: &Selected, copy: CopyKernel) -> Vec<usize> {
    order(s, Some(copy))
}

fn link(after: &mut [Vec<usize>], waiting: &mut [usize], from: usize, to: usize) {
    if from != to && !after[from].contains(&to) {
        after[from].push(to);
        waiting[to] += 1;
    }
}

/// Marks directly joined, non-shrinking collectives eligible for priority.
fn direct_joins(
    s: &Selected,
    after: &[Vec<usize>],
    before: &[Vec<usize>],
    waiting: &[usize],
    is_comm: &[bool],
    depth: &[u32],
    comms: &[usize],
) -> Vec<bool> {
    let n = after.len();
    let mut latest = vec![0u32; n];
    for (pos, &c) in comms.iter().enumerate() {
        latest[c] = pos as u32 + 1;
    }
    let mut indeg = waiting.to_vec();
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let lu = latest[u];
        for &v in &after[u] {
            latest[v] = latest[v].max(lu);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    let temp = |v: Val| temp_len(&s.values[v.0 as usize]);
    let shrinks_temp = |c: usize| {
        let op = &s.ops[c];
        let reads: usize = distinct_base(s, &op.reads).map(temp).sum();
        let b0 = s.base_val(op.write);
        let writes = temp(b0)
            + distinct_base(s, &op.also)
                .filter(|&b| b != b0)
                .map(temp)
                .sum::<usize>();
        reads > writes
    };
    comms
        .iter()
        .enumerate()
        .map(|(pos, &c)| {
            if shrinks_temp(c) {
                return false;
            }
            let tag = pos as u32 + 1;
            let op = &s.ops[c];
            after[c].iter().any(|&v| {
                !is_comm[v]
                    && latest[v] == tag
                    && before[v]
                        .iter()
                        .all(|&u| u == c || depth[u] + u32::from(is_comm[u]) <= depth[c])
                    && writes_to(s, op, &s.ops[v])
            })
        })
        .collect()
}

fn writes_to(s: &Selected, from: &Op, to: &Op) -> bool {
    std::iter::once(from.write)
        .chain(from.also.iter().copied())
        .any(|w| to.reads.iter().any(|r| s.base_val(*r) == s.base_val(w)))
}

/// Maps each op to its earliest allowed canonical collective.
fn earliest_allowed(
    before: &[Vec<usize>],
    is_comm: &[bool],
    comms: &[usize],
    allowed: &[bool],
) -> Vec<u32> {
    let mut earliest = vec![u32::MAX; before.len()];
    let mut stack = Vec::new();
    for (pos, &c) in comms.iter().enumerate() {
        let tag = pos as u32;
        if !allowed[pos] || earliest[c] != u32::MAX {
            continue;
        }
        earliest[c] = tag;
        stack.push(c);
        while let Some(u) = stack.pop() {
            for &p in &before[u] {
                if !is_comm[p] && earliest[p] == u32::MAX {
                    earliest[p] = tag;
                    stack.push(p);
                }
            }
        }
    }
    earliest
}

fn packed_scratch(s: &Selected, order: &[usize], waves: Option<CopyKernel>) -> usize {
    match waves {
        Some(copy) => {
            let how = Packing {
                waves: true,
                ..Packing::default()
            };
            assign(s, order, how, copy).scratch()
        }
        None => scratch_bytes(s, order),
    }
}

/// Marks ops exclusive to `s.early_outputs`.
fn early_ops(s: &Selected, before: &[Vec<usize>], is_comm: &[bool]) -> Vec<bool> {
    let n = s.ops.len();
    if s.early_outputs.is_empty() {
        return vec![false; n];
    }
    let is_early_val = |v: Val| {
        let b = s.base_val(v);
        s.early_outputs.iter().any(|&e| s.base_val(e) == b)
    };
    let mut non_early = vec![false; n];
    let mut stack = Vec::new();
    for (i, op) in s.ops.iter().enumerate() {
        let writes_non_early_out = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .any(|v| {
                let b = s.base_val(v);
                matches!(s.values[b.0 as usize].home, Home::Kept { .. })
                    || (!is_early_val(b) && s.outputs.iter().any(|&(o, _)| s.base_val(o) == b))
            });
        if is_comm[i] || writes_non_early_out {
            non_early[i] = true;
            stack.push(i);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &before[u] {
            if !non_early[p] {
                non_early[p] = true;
                stack.push(p);
            }
        }
    }
    let mut early = vec![false; n];
    for (i, op) in s.ops.iter().enumerate() {
        if !non_early[i]
            && std::iter::once(op.write)
                .chain(op.also.iter().copied())
                .any(is_early_val)
        {
            early[i] = true;
            stack.push(i);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &before[u] {
            if !non_early[p] && !early[p] {
                early[p] = true;
                stack.push(p);
            }
        }
    }
    early
}

fn op_meta(s: &Selected) -> OpMeta {
    let val_len = s.values.iter().map(|v| temp_len(v) as isize).collect();
    OpMeta::build(
        val_len,
        s.ops.len(),
        |i, reads, writes, comm_w| {
            let op = &s.ops[i];
            reads.extend(distinct_base(s, &op.reads).map(|v| v.0));
            let b0 = s.base_val(op.write).0;
            writes.push(b0);
            for b in distinct_base(s, &op.also) {
                if b.0 != b0 {
                    writes.push(b.0);
                }
            }
            comm_w.push(op.write.0);
            comm_w.extend(op.also.iter().map(|v| v.0));
        },
        s.outputs.iter().map(|&(v, _)| s.base_val(v).0),
    )
}

fn order(s: &Selected, waves: Option<CopyKernel>) -> Vec<usize> {
    // Track RAW, WAR, and WAW edges for shared kept buffers.
    let mut last_writer = vec![None::<usize>; s.values.len()];
    let mut readers_since = vec![Vec::<usize>::new(); s.values.len()];
    let mut after: Vec<Vec<usize>> = vec![Vec::new(); s.ops.len()];
    let mut waiting = vec![0usize; s.ops.len()];
    for (i, op) in s.ops.iter().enumerate() {
        for v in distinct_base(s, &op.reads) {
            if let Some(w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, w, i);
            }
            readers_since[v.0 as usize].push(i);
        }
        let mut writes: Vec<Val> = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .collect();
        if op.rule.contains("kv_compact") {
            for &r in &op.reads {
                let base = s.base_val(r);
                if matches!(s.values[base.0 as usize].home, Home::Kept { .. }) {
                    writes.push(base);
                }
            }
        }
        for v in writes {
            let v = s.base_val(v);
            if let Some(prev_w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, prev_w, i);
            }
            for prev_r in readers_since[v.0 as usize].drain(..) {
                if prev_r != i {
                    link(&mut after, &mut waiting, prev_r, i);
                }
            }
            last_writer[v.0 as usize] = Some(i);
        }
    }
    let mut next_strip = vec![usize::MAX; s.ops.len()];
    for &(from, to) in &s.strip_edges {
        link(&mut after, &mut waiting, from, to);
        next_strip[from] = if to == from + 1 { to } else { next_strip[from] };
    }
    let is_comm: Vec<bool> = s.ops.iter().map(|op| op.kernel.crosses()).collect();
    // Order crossing ops canonically by depth and covered graph node.
    let mut depth = vec![0u32; s.ops.len()];
    for (u, next) in after.iter().enumerate() {
        let d = depth[u] + u32::from(is_comm[u]);
        for &v in next {
            depth[v] = depth[v].max(d);
        }
    }
    let mut comms: Vec<usize> = (0..s.ops.len()).filter(|&i| is_comm[i]).collect();
    comms.sort_by_key(|&i| (depth[i], s.ops[i].covers.iter().copied().min(), i));
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); s.ops.len()];
    for (u, next) in after.iter().enumerate() {
        for &v in next {
            before[v].push(u);
        }
    }
    let early = early_ops(s, &before, &is_comm);
    let mut allowed = direct_joins(s, &after, &before, &waiting, &is_comm, &depth, &comms);
    for w in comms.windows(2) {
        link(&mut after, &mut waiting, w[0], w[1]);
    }
    let weight_only: Vec<bool> =
        s.ops
            .iter()
            .map(|op| {
                !op.reads.is_empty()
                    && op.reads.iter().all(|v| {
                        matches!(s.values[s.base_val(*v).0 as usize].home, Home::Weight(_))
                    })
            })
            .collect();
    let meta = op_meta(s);
    let greedy = |earliest: Option<&[u32]>| {
        let (a, w, c, e) = (&after, &waiting, &is_comm, &early);
        meta.greedy_order(waves.is_some(), a, w, c, e, &weight_only, &next_strip, earliest)
    };
    let base = greedy(None);
    if !allowed.iter().any(|&ok| ok) {
        return base;
    }
    let run = |al: &[bool]| greedy(Some(&earliest_allowed(&before, &is_comm, &comms, al)));
    let base_scratch = packed_scratch(s, &base, waves);
    let cand = run(&allowed);
    if packed_scratch(s, &cand, waves) <= base_scratch {
        return cand;
    }
    // Accept clean collective ranges without assuming prefix monotonicity.
    let active: Vec<usize> = allowed
        .iter()
        .enumerate()
        .filter_map(|(pos, &ok)| ok.then_some(pos))
        .collect();
    if active.len() <= 1 {
        return base;
    }
    if active.len() <= 8 {
        for &drop in active.iter().rev() {
            allowed[drop] = false;
            let ord = run(&allowed);
            if packed_scratch(s, &ord, waves) <= base_scratch {
                return ord;
            }
            allowed[drop] = true;
        }
    }
    let mut keep = vec![false; comms.len()];
    let mut best = base;
    let mid = active.len() / 2;
    let mut queue = VecDeque::from([(0, mid), (mid, active.len())]);
    while let Some((lo, hi)) = queue.pop_front() {
        if lo >= hi {
            continue;
        }
        for &pos in &active[lo..hi] {
            keep[pos] = true;
        }
        let ord = run(&keep);
        if packed_scratch(s, &ord, waves) <= base_scratch {
            best = ord;
        } else {
            for &pos in &active[lo..hi] {
                keep[pos] = false;
            }
            if hi - lo > 1 {
                let mid = (lo + hi) / 2;
                queue.push_back((lo, mid));
                queue.push_back((mid, hi));
            }
        }
    }
    best
}

/// The most temporary elements alive at once under `order`.
pub fn peak(s: &Selected, order: &[usize]) -> usize {
    op_meta(s).peak(order)
}

/// Splits L2-spilling row-independent clusters into L2-resident strips.
pub fn strip_l2(s: &mut Selected, budget: usize) {
    let vals: Vec<_> = s
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let fl = [
                v.home == Home::Temp,
                matches!(v.home, Home::Temp | Home::Input(_)),
                matches!(v.home, Home::Kept { .. }),
                s.outputs.iter().any(|&(o, _)| o.0 as usize == i),
            ];
            StripVal::from_form(v.form, v.len, v.bytes, fl)
        })
        .collect();
    let ops: Vec<_> = s
        .ops
        .iter()
        .map(|o| {
            let rs = o.reads.iter().map(|v| v.0 as usize).collect();
            let ws = std::iter::once(o.write)
                .chain(o.also.iter().copied())
                .map(|v| v.0 as usize)
                .collect();
            StripOp::from_kernel(&*o.kernel, o.zone, o.counters, rs, ws)
        })
        .collect();
    let Some(plan) = build_strip_plan(&ops, &vals, budget) else {
        return;
    };
    let orig = std::mem::take(&mut s.ops);
    let alloc = |of: usize, len: usize, skip: Option<usize>| {
        let home = skip.map_or(Home::Temp, |sk| Home::Slice(Val(of as u32), sk));
        let (mut v, (dims, shape)) = (s.values[of], pack_shape(&[len], len));
        (v.len, v.home, v.dims, v.shape, v.bytes) = (len, home, dims, shape, None);
        s.values.push(v);
        Val(s.values.len() as u32 - 1)
    };
    let build = |o: &Op, kernel, reads, mut also: Vec<Val>| Op {
        kernel,
        reads,
        write: also.remove(0),
        also,
        ..o.clone()
    };
    s.strip_interior = plan.interior().to_vec();
    (s.ops, s.strip_edges) = plan.expand(
        vals.len(),
        &orig,
        Clone::clone,
        |o, r| o.kernel.slice_rows(r).expect("slice"),
        |v| Val(v as u32),
        alloc,
        build,
    );
}
