//! L2-resident row-strip region discovery over a lowered op graph.

use crate::kernel::{Kernel, RowPlan, pick_strip_rows};
use tessera_codegen::form::Load as Form;

/// Compact op view for strip-region discovery.
pub(crate) struct StripOp<'a> {
    pub zone: u32,
    pub plan: Option<RowPlan>,
    pub kernel: Option<&'a dyn Kernel>,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}

impl<'a> StripOp<'a> {
    pub fn from_kernel(
        k: &'a dyn Kernel,
        zone: u32,
        counters: usize,
        reads: Vec<usize>,
        writes: Vec<usize>,
    ) -> Self {
        let ok = !k.crosses() && !k.overwrites() && k.commit().is_none() && counters == 0;
        let plan = ok.then(|| k.row_plan()).flatten();
        Self {
            zone,
            plan,
            kernel: plan.map(|_| k),
            reads,
            writes,
        }
    }
}

/// Compact value view for strip-region discovery.
pub(crate) struct StripVal {
    pub bytes: usize,
    pub len: usize,
    pub temp: bool,
    pub sliceable: bool,
    pub mutable: bool,
    pub output: bool,
    pub plain: bool,
    pub elem_bytes: usize,
    pub form: Option<&'static dyn Form>,
}

impl StripVal {
    pub fn from_form(
        form: &'static dyn Form,
        len: usize,
        bytes: Option<usize>,
        flags: [bool; 4],
    ) -> Self {
        let [temp, sliceable, mutable, output] = flags;
        let plain = matches!(form.name(), "f32" | "bf16" | "u32");
        Self {
            bytes: bytes.unwrap_or_else(|| form.bytes(len)),
            len,
            temp,
            sliceable,
            mutable,
            output,
            plain,
            elem_bytes: if plain { form.offset(1) } else { 0 },
            form: Some(form),
        }
    }
}

/// One validated row-strip region to expand into L2-resident strips.
pub(crate) struct StripRegion {
    pub ops: Vec<usize>,
    pub insert_at: usize,
    pub rows: usize,
    pub strip_rows: usize,
    pub internal_vals: Vec<usize>,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

/// Finds disjoint, convex row-strip regions whose internal temps spill `budget`.
pub(crate) fn find_strip_regions(
    ops: &[StripOp<'_>],
    vals: &[StripVal],
    budget: usize,
) -> Vec<StripRegion> {
    if budget == 0 || ops.is_empty() {
        return Vec::new();
    }
    let mut writer = vec![None::<usize>; vals.len()];
    let mut multi_w = vec![false; vals.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); vals.len()];
    for (i, op) in ops.iter().enumerate() {
        for &r in &op.reads {
            if !readers[r].contains(&i) {
                readers[r].push(i);
            }
        }
        for &w in &op.writes {
            if writer[w].is_some() {
                multi_w[w] = true;
            } else {
                writer[w] = Some(i);
            }
        }
    }
    let elig: Vec<bool> = ops
        .iter()
        .map(|op| {
            op.plan.is_some()
                && op.reads.len() <= 16
                && op.writes.len() <= 16
                && op.reads.iter().all(|&r| !vals[r].mutable && !multi_w[r])
                && op
                    .writes
                    .iter()
                    .all(|&w| vals[w].temp && !vals[w].mutable && !multi_w[w])
        })
        .collect();
    let is_packed_w = |v: usize| -> bool {
        writer[v].is_some_and(|w| {
            ops[w].plan.is_some_and(|rp| {
                ops[w]
                    .writes
                    .iter()
                    .enumerate()
                    .any(|(k, &u)| u == v && k < 16 && (rp.packed_writes & (1 << k)) != 0)
            })
        })
    };
    let mut seeds: Vec<usize> = (0..vals.len())
        .filter(|&v| {
            vals[v].temp
                && !vals[v].output
                && !multi_w[v]
                && vals[v].bytes >= budget / 2
                && writer[v].is_some_and(|w| elig[w])
                && !is_packed_w(v)
                && !readers[v].is_empty()
                && readers[v].iter().all(|&r| elig[r])
        })
        .collect();
    seeds.sort_by(|&a, &b| vals[b].bytes.cmp(&vals[a].bytes).then_with(|| a.cmp(&b)));

    let mut used = vec![false; ops.len()];
    let mut group: Vec<usize> = (0..ops.len()).collect();
    let mut members: Vec<Vec<usize>> = (0..ops.len()).map(|i| vec![i]).collect();
    let mut out = Vec::new();
    for sv in seeds {
        let Some(w0) = writer[sv] else { continue };
        if used[w0] || readers[sv].iter().any(|&r| used[r]) {
            continue;
        }
        let zone = ops[w0].zone;
        let mut in_reg = vec![false; ops.len()];
        in_reg[w0] = true;
        for &r in &readers[sv] {
            in_reg[r] = true;
        }
        if !grow_region(
            ops,
            vals,
            &writer,
            &multi_w,
            &readers,
            &elig,
            &used,
            zone,
            &mut in_reg,
        ) {
            continue;
        }
        if let Some(reg) = validate_region(ops, vals, &readers, &in_reg, budget)
            && acyclic_contract(ops, &readers, &group, &members, &reg.ops)
        {
            let g = reg.ops[0];
            for &o in &reg.ops {
                used[o] = true;
                group[o] = g;
            }
            members[g] = reg.ops.clone();
            out.push(reg);
        }
    }
    out
}

fn acyclic_contract(
    ops: &[StripOp<'_>],
    readers: &[Vec<usize>],
    group: &[usize],
    members: &[Vec<usize>],
    cand: &[usize],
) -> bool {
    let mut in_cand = vec![false; ops.len()];
    for &o in cand {
        in_cand[o] = true;
    }
    let mut seen_g = vec![false; ops.len()];
    let mut stack = Vec::new();
    for &o in cand {
        for &w in &ops[o].writes {
            for &r in &readers[w] {
                if !in_cand[r] {
                    let g = group[r];
                    if !seen_g[g] {
                        seen_g[g] = true;
                        stack.push(g);
                    }
                }
            }
        }
    }
    while let Some(g) = stack.pop() {
        for &u in &members[g] {
            for &w in &ops[u].writes {
                for &r in &readers[w] {
                    if in_cand[r] {
                        return false;
                    }
                    let rg = group[r];
                    if !seen_g[rg] {
                        seen_g[rg] = true;
                        stack.push(rg);
                    }
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn grow_region(
    ops: &[StripOp<'_>],
    vals: &[StripVal],
    writer: &[Option<usize>],
    multi_w: &[bool],
    readers: &[Vec<usize>],
    elig: &[bool],
    used: &[bool],
    zone: u32,
    in_reg: &mut [bool],
) -> bool {
    let can_add = |i: usize| elig[i] && !used[i] && ops[i].zone == zone;
    loop {
        let mut changed = false;
        for i in 0..ops.len() {
            if !in_reg[i] {
                continue;
            }
            if !can_add(i) {
                return false;
            }
            let rp = ops[i].plan.expect("eligible");
            for (k, &u) in ops[i].writes.iter().enumerate() {
                if (rp.packed_writes & (1 << k)) != 0 {
                    if !vals[u].temp || vals[u].output || multi_w[u] || readers[u].is_empty() {
                        return false;
                    }
                    for &r in &readers[u] {
                        if !can_add(r) {
                            return false;
                        }
                        if !in_reg[r] {
                            in_reg[r] = true;
                            changed = true;
                        }
                    }
                }
            }
            for (k, &u) in ops[i].reads.iter().enumerate() {
                if (rp.packed_reads & (1 << k)) != 0 {
                    let Some(w) = writer[u] else {
                        return false;
                    };
                    if !can_add(w) {
                        return false;
                    }
                    if !in_reg[w] {
                        in_reg[w] = true;
                        changed = true;
                    }
                }
            }
        }
        // Convexity: pull intermediate ops between marked ops.
        let lo = in_reg.iter().position(|&b| b).unwrap_or(ops.len());
        let hi = in_reg.iter().rposition(|&b| b).unwrap_or(0);
        if lo < hi {
            let mut from = vec![false; ops.len()];
            let mut to = vec![false; ops.len()];
            for i in lo..=hi {
                from[i] = in_reg[i]
                    || ops[i]
                        .reads
                        .iter()
                        .any(|&u| writer[u].is_some_and(|w| w >= lo && from[w]));
            }
            for i in (lo..=hi).rev() {
                to[i] = in_reg[i]
                    || ops[i]
                        .writes
                        .iter()
                        .any(|&u| readers[u].iter().any(|&r| r <= hi && to[r]));
            }
            for i in lo..=hi {
                if !in_reg[i] && from[i] && to[i] {
                    if !can_add(i) {
                        return false;
                    }
                    in_reg[i] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            return true;
        }
    }
}

fn validate_region(
    ops: &[StripOp<'_>],
    vals: &[StripVal],
    readers: &[Vec<usize>],
    in_reg: &[bool],
    budget: usize,
) -> Option<StripRegion> {
    let reg_ops: Vec<usize> = (0..ops.len()).filter(|&i| in_reg[i]).collect();
    if reg_ops.len() < 2 {
        return None;
    }
    let insert_at = *reg_ops.last()?;
    let rows = reg_ops
        .iter()
        .filter_map(|&i| ops[i].plan.filter(|p| p.rows > 0).map(|p| p.rows))
        .min()?;
    let (mut align, mut min_rows) = (1usize, 1usize);
    for &i in &reg_ops {
        let rp = ops[i].plan?;
        let mult = if rp.rows == 0 {
            1
        } else if rp.rows.is_multiple_of(rows) {
            rp.rows / rows
        } else {
            return None;
        };
        if rp.align == 0 {
            return None;
        }
        align = lcm(align, rp.align / gcd(rp.align, mult));
        min_rows = min_rows.max(rp.min_rows.div_ceil(mult));
    }

    let mut is_internal = vec![false; vals.len()];
    let mut is_packed = vec![false; vals.len()];
    let mut in_written = vec![false; vals.len()];
    for &i in &reg_ops {
        let rp = ops[i].plan?;
        for (k, &u) in ops[i].writes.iter().enumerate() {
            in_written[u] = true;
            let packed = (rp.packed_writes & (1 << k)) != 0;
            if packed {
                is_packed[u] = true;
            }
            let all_in =
                !vals[u].output && !readers[u].is_empty() && readers[u].iter().all(|&r| in_reg[r]);
            if all_in {
                is_internal[u] = true;
            } else {
                if packed {
                    return None;
                }
                if readers[u].iter().any(|&r| !in_reg[r] && r <= insert_at) {
                    return None;
                }
            }
        }
    }

    let mut internal_vals = Vec::new();
    for v in 0..vals.len() {
        if is_internal[v] {
            if !is_packed[v] && (!vals[v].plain || !vals[v].len.is_multiple_of(rows)) {
                return None;
            }
            internal_vals.push(v);
        }
    }
    // Validate read/write semantics, collect weights, and fold offset alignment.
    let mut start_align = align;
    let mut op_weights = Vec::with_capacity(reg_ops.len());
    let mut op_whole: Vec<Vec<usize>> = Vec::with_capacity(reg_ops.len());
    let mut op_mults = Vec::with_capacity(reg_ops.len());
    let mut total_w = 0usize;
    let mut seen_w = vec![false; vals.len()];
    let mut has_in_read = vec![false; vals.len()];
    let mut last_in = vec![0usize; vals.len()];
    for (pos, &i) in reg_ops.iter().enumerate() {
        let rp = ops[i].plan?;
        op_mults.push(if rp.rows == 0 { 1 } else { rp.rows / rows });
        let (mut op_w, mut whole) = (0usize, Vec::new());
        for (k, &u) in ops[i].reads.iter().enumerate() {
            let packed = (rp.packed_reads & (1 << k)) != 0;
            let row = (rp.row_reads & (1 << k)) != 0;
            if is_internal[u] {
                if is_packed[u] != packed || is_packed[u] == row {
                    return None;
                }
                has_in_read[u] = true;
                last_in[u] = pos;
            } else if packed {
                return None;
            } else if row {
                if !vals[u].sliceable || !vals[u].plain || !vals[u].len.is_multiple_of(rows) {
                    return None;
                }
                let rb = (vals[u].len / rows).checked_mul(vals[u].elem_bytes)?;
                if rb == 0 {
                    return None;
                }
                start_align = lcm(start_align, 16 / gcd(16, rb));
                if in_written[u] {
                    has_in_read[u] = true;
                    last_in[u] = pos;
                }
            } else {
                if in_written[u] {
                    return None;
                }
                if !whole.contains(&u) {
                    whole.push(u);
                    op_w = op_w.saturating_add(vals[u].bytes);
                }
                if !seen_w[u] {
                    seen_w[u] = true;
                    total_w = total_w.saturating_add(vals[u].bytes);
                }
            }
        }
        for &u in &ops[i].writes {
            if !is_internal[u] {
                if !vals[u].sliceable || !vals[u].plain || !vals[u].len.is_multiple_of(rows) {
                    return None;
                }
                let rb = (vals[u].len / rows).checked_mul(vals[u].elem_bytes)?;
                if rb == 0 {
                    return None;
                }
                start_align = lcm(start_align, 16 / gcd(16, rb));
            }
        }
        op_weights.push(op_w);
        op_whole.push(whole);
    }
    // Skip regions whose weights exceed L2.
    if total_w >= budget {
        return None;
    }

    // Peak L2 residency: live temps, weights, and cached boundary slices.
    let peak_at = |s: usize| -> Option<usize> {
        let mut packed_bytes = vec![None::<usize>; vals.len()];
        if s < rows {
            for (pos, &i) in reg_ops.iter().enumerate() {
                let rp = ops[i].plan?;
                if let Some(k) = ops[i].kernel {
                    let (_, plens) = k.slice_rows(s * op_mults[pos])?;
                    for (w_idx, &u) in ops[i].writes.iter().enumerate() {
                        if (rp.packed_writes & (1 << w_idx)) != 0 {
                            let plen = *plens.get(w_idx)?;
                            let b = vals[u].form.map_or(plen, |f| f.bytes(plen));
                            packed_bytes[u] = Some(b);
                        }
                    }
                }
            }
        }
        let val_bytes = |u: usize| -> usize {
            packed_bytes[u]
                .unwrap_or_else(|| (vals[u].bytes as u128 * s as u128 / rows as u128) as usize)
        };
        let (mut peak, mut live) = (0usize, 0usize);
        for (pos, &i) in reg_ops.iter().enumerate() {
            let rp = ops[i].plan?;
            let mut op_ext = 0usize;
            let mut seen_ext = Vec::new();
            for (k, &u) in ops[i].reads.iter().enumerate() {
                let row = (rp.row_reads & (1 << k)) != 0;
                let stream = (rp.stream_reads & (1 << k)) != 0;
                if !has_in_read[u]
                    && row
                    && !stream
                    && !op_whole[pos].contains(&u)
                    && !seen_ext.contains(&u)
                {
                    seen_ext.push(u);
                    op_ext = op_ext.saturating_add(val_bytes(u));
                }
            }
            for (k, &u) in ops[i].writes.iter().enumerate() {
                let stream = (rp.stream_writes & (1 << k)) != 0;
                if has_in_read[u] {
                    if !ops[i].reads.contains(&u) && !ops[i].writes[..k].contains(&u) {
                        live = live.saturating_add(val_bytes(u));
                    }
                } else if !stream && !ops[i].reads.contains(&u) && !ops[i].writes[..k].contains(&u)
                {
                    op_ext = op_ext.saturating_add(val_bytes(u));
                }
            }
            peak = peak.max(live.saturating_add(op_weights[pos]).saturating_add(op_ext));
            for (k, &u) in ops[i].reads.iter().enumerate() {
                if has_in_read[u] && last_in[u] == pos && !ops[i].reads[..k].contains(&u) {
                    live = live.saturating_sub(val_bytes(u));
                }
            }
        }
        Some(peak)
    };

    let strip_rows = pick_strip_rows(rows, start_align, align, min_rows, budget, peak_at)?;
    Some(StripRegion {
        ops: reg_ops,
        insert_at,
        rows,
        strip_rows,
        internal_vals,
    })
}

/// How one stripped read or write maps to a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StripValRef {
    Keep(usize),
    Slice {
        of: usize,
        skip: usize,
        len: usize,
    },
    Internal {
        orig: usize,
        packed: bool,
        len: usize,
    },
}

/// One expanded strip op instruction.
pub(crate) struct StripStep {
    pub orig_op: usize,
    pub rows: usize,
    pub reads: Vec<StripValRef>,
    pub writes: Vec<StripValRef>,
}

/// One op in the rewritten schedule.
pub(crate) enum StripEmit {
    Orig(usize),
    Step { strip: usize, step: StripStep },
}

/// Full rewrite plan for all L2-strip regions.
pub(crate) struct StripPlan {
    pub(crate) emits: Vec<StripEmit>,
    pub(crate) edges: Vec<(usize, usize)>,
    pub(crate) interior: Vec<bool>,
    #[cfg(test)]
    pub(crate) regions: Vec<Vec<Vec<StripStep>>>,
}

impl StripPlan {
    /// Marks ops strictly inside a strip region.
    pub fn interior(&self) -> &[bool] {
        &self.interior
    }

    /// Expands this plan into concrete ops and value allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn expand<O, V: Copy>(
        self,
        orig_vals: usize,
        orig: &[O],
        mut clone_op: impl FnMut(&O) -> O,
        mut slice_op: impl FnMut(&O, usize) -> (crate::kernel::KernelRef, Vec<usize>),
        mut keep_val: impl FnMut(usize) -> V,
        mut alloc_val: impl FnMut(usize, usize, Option<usize>) -> V,
        mut build_op: impl FnMut(&O, crate::kernel::KernelRef, Vec<V>, Vec<V>) -> O,
    ) -> (Vec<O>, Vec<(usize, usize)>) {
        let mut out = Vec::with_capacity(self.emits.len());
        let (mut cur, mut imap) = (usize::MAX, vec![None; orig_vals]);
        for e in self.emits {
            match e {
                StripEmit::Orig(i) => out.push(clone_op(&orig[i])),
                StripEmit::Step { strip, step } => {
                    if strip != cur {
                        (cur, imap) = (strip, vec![None; orig_vals]);
                    }
                    let o = &orig[step.orig_op];
                    let (kernel, plens) = slice_op(o, step.rows);
                    let mut map = |list: &[StripValRef], wr: bool| -> Vec<V> {
                        list.iter()
                            .enumerate()
                            .map(|(k, &r)| match r {
                                StripValRef::Keep(v) => keep_val(v),
                                StripValRef::Internal { orig, .. } if !wr => {
                                    imap[orig].expect("internal")
                                }
                                StripValRef::Internal { orig, packed, len } => {
                                    let v =
                                        alloc_val(orig, if packed { plens[k] } else { len }, None);
                                    imap[orig] = Some(v);
                                    v
                                }
                                StripValRef::Slice { of, skip, len } => {
                                    alloc_val(of, len, Some(skip))
                                }
                            })
                            .collect()
                    };
                    let reads = map(&step.reads, false);
                    let writes = map(&step.writes, true);
                    out.push(build_op(o, kernel, reads, writes));
                }
            }
        }
        (out, self.edges)
    }
}

/// Discovers L2-strip regions and builds their expanded strip schedules.
pub(crate) fn build_strip_plan(
    ops: &[StripOp<'_>],
    vals: &[StripVal],
    budget: usize,
) -> Option<StripPlan> {
    let regions = find_strip_regions(ops, vals, budget);
    if regions.is_empty() {
        return None;
    }
    let mut removed = vec![false; ops.len()];
    let mut at_slot = vec![None; ops.len()];
    let mut expanded = Vec::with_capacity(regions.len());
    for (ri, r) in regions.iter().enumerate() {
        for &o in &r.ops {
            removed[o] = true;
        }
        at_slot[r.insert_at] = Some(ri);
        let mut is_int = vec![false; vals.len()];
        for &v in &r.internal_vals {
            is_int[v] = true;
        }
        let mut strips = Vec::new();
        let mut start = 0usize;
        while start < r.rows {
            let cnt = (r.rows - start).min(r.strip_rows);
            let mut steps = Vec::with_capacity(r.ops.len());
            for &oi in &r.ops {
                let op = &ops[oi];
                let rp = op.plan.expect("plan");
                let mult = if rp.rows == 0 { 1 } else { rp.rows / r.rows };
                let reads = op
                    .reads
                    .iter()
                    .enumerate()
                    .map(|(k, &rv)| {
                        let packed = (rp.packed_reads & (1 << k)) != 0;
                        let row = (rp.row_reads & (1 << k)) != 0;
                        if is_int[rv] {
                            StripValRef::Internal {
                                orig: rv,
                                packed,
                                len: 0,
                            }
                        } else if row && !packed {
                            let stride = vals[rv].len / r.rows;
                            StripValRef::Slice {
                                of: rv,
                                skip: stride * start,
                                len: stride * cnt,
                            }
                        } else {
                            StripValRef::Keep(rv)
                        }
                    })
                    .collect();
                let writes = op
                    .writes
                    .iter()
                    .enumerate()
                    .map(|(k, &wv)| {
                        let packed = (rp.packed_writes & (1 << k)) != 0;
                        if is_int[wv] {
                            let len = if packed {
                                0
                            } else {
                                (vals[wv].len / r.rows) * cnt
                            };
                            StripValRef::Internal {
                                orig: wv,
                                packed,
                                len,
                            }
                        } else {
                            let stride = vals[wv].len / r.rows;
                            StripValRef::Slice {
                                of: wv,
                                skip: stride * start,
                                len: stride * cnt,
                            }
                        }
                    })
                    .collect();
                steps.push(StripStep {
                    orig_op: oi,
                    rows: cnt * mult,
                    reads,
                    writes,
                });
            }
            strips.push(steps);
            start += cnt;
        }
        expanded.push(strips);
    }
    let mut orig_end = vec![0usize; ops.len()];
    let mut reg_first = vec![0usize; regions.len()];
    let mut chain_edges = Vec::new();
    let (mut emits, mut interior, mut strip_id) = (
        Vec::with_capacity(ops.len() * 2),
        Vec::with_capacity(ops.len() * 2),
        0,
    );
    for i in 0..ops.len() {
        if !removed[i] {
            orig_end[i] = emits.len();
            emits.push(StripEmit::Orig(i));
            interior.push(false);
        } else if let Some(ri) = at_slot[i] {
            reg_first[ri] = emits.len();
            let mut prev: Option<usize> = None;
            for steps in &expanded[ri] {
                for st in steps {
                    let cur = emits.len();
                    if let Some(p) = prev {
                        chain_edges.push((p, cur));
                    }
                    emits.push(StripEmit::Step {
                        strip: strip_id,
                        step: StripStep {
                            orig_op: st.orig_op,
                            rows: st.rows,
                            reads: st.reads.clone(),
                            writes: st.writes.clone(),
                        },
                    });
                    interior.push(prev.is_some());
                    prev = Some(cur);
                }
                strip_id += 1;
            }
            let last = prev.expect("non-empty region");
            for &o in &regions[ri].ops {
                orig_end[o] = last;
            }
        }
    }
    let mut writer = vec![None::<usize>; vals.len()];
    for (i, op) in ops.iter().enumerate() {
        for &w in &op.writes {
            writer[w] = Some(i);
        }
    }
    let mut edges = Vec::with_capacity(chain_edges.len());
    for (ri, r) in regions.iter().enumerate() {
        let mut in_r = vec![false; ops.len()];
        for &o in &r.ops {
            in_r[o] = true;
        }
        let first = reg_first[ri];
        for &o in &r.ops {
            for &rv in &ops[o].reads {
                if let Some(w) = writer[rv]
                    && !in_r[w]
                {
                    let e = (orig_end[w], first);
                    if !edges.contains(&e) {
                        edges.push(e);
                    }
                }
            }
        }
    }
    edges.extend(chain_edges);
    Some(StripPlan {
        emits,
        edges,
        interior,
        #[cfg(test)]
        regions: expanded,
    })
}
