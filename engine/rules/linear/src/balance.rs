//! Deterministic 1D chain balancer for overlapping EP windows.

use tessera_codegen::ir::{BinOp, Body, Expr, Param, Stmt, Ty};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Select};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
};

/// Maximum runtime row-axis scalars bound in a single kernel launch.
const MAX_ROW_AXES: usize = 16;

tessera_lower::knob_table! {
    kernel "balance_ids" as Tune;
    // Row ceiling for unique-expert decode weighting.
    decode_rows = 72, knob 0..=4096;
}

/// Balances active expert picks across overlapping EP windows.
#[kernel]
fn balance_ids(
    ids: Buf<U32>,
    mut out: BufMut<U32>,
    rows_fixed: u32,
    k_width: u32,
    out_cap: u32,
    decode_rows: u32,
    count: u32,
    rank: u32,
    #[build] experts: u32,
    #[build] ranks: u32,
    #[build] threads: u32,
) {
    let mut rows64 = rows_fixed as u64;
    let total = if k_width == 0u32 {
        0u32
    } else if rows64 <= (out_cap as u64) / (k_width as u64) {
        (rows64 * (k_width as u64)) as u32
    } else {
        out_cap
    };
    let l = lid();
    let mut weight = atomic_shared(experts);
    let mut fixed = atomic_shared(ranks);
    let mut ov = atomic_shared(ranks);
    let mut quota = shared::<u32>(ranks);

    for e in (l..experts).by(threads) {
        weight[e] = 0u32;
    }
    for r in (l..ranks).by(threads) {
        fixed[r] = 0u32;
        ov[r] = 0u32;
    }
    barrier();

    for i in (l..total).by(threads) {
        let e = ids[i as u64];
        if e < experts {
            weight.add(e, 1u32);
        }
    }
    barrier();

    let span = experts - count;
    let denom = ranks - 1u32;
    let clamp = rows64 <= (decode_rows as u64);
    for e in (l..experts).by(threads) {
        let raw = weight[e];
        if raw > 0u32 {
            let w = if clamp { 1u32 } else { raw };
            if clamp {
                weight[e] = 1u32;
            }
            for r in 0..ranks {
                let f_lo = if r == 0u32 {
                    0u32
                } else {
                    (r - 1u32) * span / denom + count
                };
                let f_hi = if r + 1u32 == ranks {
                    experts
                } else {
                    (r + 1u32) * span / denom
                };
                if e >= f_lo && e < f_hi {
                    fixed.add(r, w);
                }
                if r + 1u32 < ranks {
                    let o_lo = (r + 1u32) * span / denom;
                    let o_hi = r * span / denom + count;
                    if e >= o_lo && e < o_hi {
                        ov.add(r, w);
                    }
                }
            }
        }
    }
    barrier();

    if l == 0u32 {
        let mut lo = 0u32;
        let mut hi = 0u32;
        for r in 0..ranks {
            let fsum = fixed[r];
            if fsum > lo {
                lo = fsum;
            }
            hi += fsum;
            if r + 1u32 < ranks {
                hi += ov[r];
            }
        }

        for _it in 0..32u32 {
            if lo < hi {
                let mid = lo + (hi - lo) / 2u32;
                let mut carry = 0u32;
                let mut ok = 1u32;
                for r in 0..ranks {
                    let base = fixed[r] + carry;
                    if base > mid {
                        ok = 0u32;
                    } else if r + 1u32 < ranks {
                        let room = mid - base;
                        let o = ov[r];
                        let take = if o < room { o } else { room };
                        carry = o - take;
                    }
                }
                if ok != 0u32 {
                    hi = mid;
                } else {
                    lo = mid + 1u32;
                }
            }
        }

        let cap = lo;
        let mut carry = 0u32;
        for r in 0..denom {
            let base = fixed[r] + carry;
            let room = if cap > base { cap - base } else { 0u32 };
            let o = ov[r];
            let take = if o < room { o } else { room };
            quota[r] = take;
            carry = o - take;
        }

        if rank > 0u32 {
            let r = rank - 1u32;
            let o_lo = rank * span / denom;
            let o_hi = r * span / denom + count;
            let q = quota[r];
            let mut used = 0u32;
            for e in o_lo..o_hi {
                let w = weight[e];
                let mut kept = 0u32;
                if w > 0u32 {
                    if used + w / 2u32 < q {
                        used += w;
                    } else {
                        kept = 1u32;
                    }
                }
                weight[e] = kept;
            }
        }
        if rank < denom {
            let o_lo = (rank + 1u32) * span / denom;
            let o_hi = rank * span / denom + count;
            let q = quota[rank];
            let mut used = 0u32;
            for e in o_lo..o_hi {
                let w = weight[e];
                let mut kept = 0u32;
                if w > 0u32 {
                    if used + w / 2u32 < q {
                        used += w;
                        kept = 1u32;
                    }
                }
                weight[e] = kept;
            }
        }
    }
    barrier();

    let win_lo = if rank == 0u32 {
        0u32
    } else {
        rank * span / denom
    };
    let win_hi = if rank == denom {
        experts
    } else {
        rank * span / denom + count
    };
    for i in (l..total).by(threads) {
        let e = ids[i as u64];
        out[i as u64] = if e >= win_lo && e < win_hi && weight[e] != 0u32 {
            e
        } else {
            0xFFFF_FFFFu32
        };
    }
    for i in (total + l..out_cap).by(threads) {
        out[i as u64] = 0xFFFF_FFFFu32;
    }
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = if self.wide { "balance_ids_wide" } else { "balance_ids" },
    source = bal_source,
    launches = bal_launches,
    accepts = bal_accepts,
    emits = bal_emits,
    work = self.total + self.experts,
    needs = bal_needs(self),
    load = bal_load,
)]
struct BalanceIds {
    total: usize,
    rows_fixed: usize,
    row_extents: Vec<Extent>,
    k_ext: Extent,
    decode_rows: usize,
    count: usize,
    rank: usize,
    experts: usize,
    ranks: usize,
    threads: u32,
    wide: bool,
}

fn bal_accepts(_: &BalanceIds, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn bal_emits(_: &BalanceIds, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn append_row_axes(body: &mut Body, var: &str, count: usize) {
    if count == 0 {
        return;
    }
    let pos = body
        .stmts
        .iter()
        .position(|s| matches!(s, Stmt::Let { name, .. } if name == var))
        .expect("rows accumulator");
    let max32 = Expr::cast(Ty::U64, Expr::lit(i64::from(u32::MAX)));
    let zero64 = Expr::cast(Ty::U64, Expr::lit(0));
    let mut extra = Vec::with_capacity(count);
    for i in 0..count {
        let name = format!("rx_{i}");
        body.params.push(Param::Scalar {
            name: name.clone(),
            ty: Ty::U32,
        });
        let rx = Expr::var(&name);
        let rx64 = Expr::cast(Ty::U64, rx.clone());
        let acc = Expr::var(var);
        let fits = Expr::bin(
            BinOp::Le,
            acc.clone(),
            Expr::bin(BinOp::Div, max32.clone(), rx64.clone()),
        );
        let prod = Expr::bin(BinOp::Mul, acc.clone(), rx64);
        let nz = Expr::select(fits, prod, max32.clone());
        extra.push(Stmt::If {
            cond: Expr::bin(BinOp::Eq, rx, Expr::lit(0)),
            then: vec![Stmt::Assign {
                target: acc.clone(),
                op: None,
                value: zero64.clone(),
            }],
            els: vec![Stmt::Assign {
                target: acc,
                op: None,
                value: nz,
            }],
        });
    }
    body.stmts.splice(pos + 1..pos + 1, extra);
}

fn bal_source(k: &BalanceIds) -> Source {
    if k.wide {
        let axes = k.row_extents.len().min(MAX_ROW_AXES);
        let mut body = balance_ids_wide_ir(k.experts as u32, k.ranks as u32);
        append_row_axes(&mut body, "n_rows", axes);
        Source::named(
            body,
            format!("plan_balance_ids_wide_e{}_r{}_a{axes}", k.experts, k.ranks),
        )
    } else {
        let axes = k.row_extents.len();
        let mut body = balance_ids_ir(k.experts as u32, k.ranks as u32, k.threads);
        append_row_axes(&mut body, "rows64", axes);
        Source::named(
            body,
            format!(
                "plan_balance_ids_e{}_r{}_t{}_a{axes}",
                k.experts, k.ranks, k.threads
            ),
        )
    }
}

fn bal_launches(k: &BalanceIds, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: 1,
        down: 1,
        threads: k.threads as usize,
    };
    let make = |phase: Option<usize>, exts: &[Extent], pad: usize| {
        let mut args = vec![step.read(0), step.out()];
        if k.wide {
            args.push(step.out_at(1));
        }
        args.extend([
            Arg::count(k.rows_fixed),
            Arg::size(k.k_ext),
            Arg::count(k.total),
            Arg::count(k.decode_rows),
            Arg::count(k.count),
            Arg::count(k.rank),
        ]);
        if let Some(p) = phase {
            args.push(Arg::count(p));
        }
        args.extend(exts.iter().copied().map(Arg::size));
        args.extend((0..pad).map(|_| Arg::count(1)));
        Launch { args, shape }
    };
    if !k.wide {
        return vec![make(None, &k.row_extents, 0)];
    }
    if k.row_extents.len() <= MAX_ROW_AXES {
        return vec![make(Some(3), &k.row_extents, 0)];
    }
    let chunks: Vec<&[Extent]> = k.row_extents.chunks(MAX_ROW_AXES).collect();
    chunks
        .iter()
        .enumerate()
        .map(|(i, chunk)| {
            let phase = if i == 0 {
                0
            } else if i + 1 == chunks.len() {
                2
            } else {
                1
            };
            make(Some(phase), chunk, MAX_ROW_AXES - chunk.len())
        })
        .collect()
}

fn bal_needs(k: &BalanceIds) -> Needs {
    if k.wide {
        return Needs::default();
    }
    let align16 = |n: usize| (n * 4).next_multiple_of(16);
    Needs {
        group_bytes: align16(k.experts) + 3 * align16(k.ranks),
        group_threads: k.threads as usize,
        ..Needs::default()
    }
}

fn bal_load(k: &BalanceIds, _: usize) -> Option<Load> {
    let bytes = (k.total * 4) as f64;
    let work = ((k.experts + 3 * k.ranks) * 4) as f64;
    if k.wide {
        let penalty = (bytes + work) * 1024.0 + 1e9;
        return Some(Load {
            threads: 1,
            group: 1,
            trips: (k.total + k.experts).max(1) as f64,
            reads: vec![penalty],
            written: penalty,
            flight: 1.0,
            ..Load::default()
        });
    }
    Some(Load {
        threads: k.threads as usize,
        group: k.threads as usize,
        trips: (k.total.div_ceil(k.threads as usize) + k.experts).max(1) as f64,
        reads: vec![bytes],
        written: bytes,
        flight: 4.0,
        group_bytes: work,
        ..Load::default()
    })
}

pub fn split_row_extents(exts: &[Extent]) -> (usize, Vec<Extent>) {
    let mut rt = Vec::new();
    let mut fixed = 1usize;
    for &e in exts {
        if e.runtime() {
            rt.push(e);
        } else if e.most() == 0 {
            fixed = 0;
        } else if fixed != 0 {
            fixed = fixed.saturating_mul(e.most()).min(u32::MAX as usize);
        }
    }
    (fixed, rt)
}

fn build_draft(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Select(Select::Balance { experts, extra, tp })) = node.term else {
        return None;
    };
    let experts = experts as usize;
    let (ranks, rank, count) = tree.overlap_info(experts, extra, tp)?;
    let ids = node.args[0];
    let total = tree.elements(ids);
    let (rows_fixed, row_extents) =
        split_row_extents(&node.extents[..node.extents.len().saturating_sub(1)]);
    if !wide && row_extents.len() > MAX_ROW_AXES {
        return None;
    }
    let threads = if wide { 1u32 } else { 256u32 };
    let extra_slot = usize::from(wide && row_extents.len() > MAX_ROW_AXES);
    let work_len = experts
        .checked_add(ranks.checked_mul(3)?)?
        .checked_add(extra_slot)?;
    if total > (u32::MAX - threads) as usize
        || u32::try_from(count).is_err()
        || u32::try_from(work_len).is_err()
        || (ranks as u64)
            .checked_mul(experts as u64)
            .is_none_or(|v| v > u32::MAX as u64)
    {
        return None;
    }
    let k = *node.shape.last().unwrap_or(&1);
    let rows = total / k.max(1);
    let target = crate::plan_target(tree, rows);
    let decode_rows = Tune::at(&tree.knobs, target).decode_rows();
    let k_ext = node.extents.last().copied().unwrap_or(Extent::Fixed(1));
    let kern = BalanceIds {
        total,
        rows_fixed,
        row_extents,
        k_ext,
        decode_rows,
        count,
        rank,
        experts,
        ranks,
        threads,
        wide,
    };
    let draft = Draft::new(kern, [ids], total);
    Some(vec![if wide { draft.scratch(work_len) } else { draft }])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    build_draft(tree, at, false)
}

fn propose_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    build_draft(tree, at, true)
}

/// Scratch-backed 1-thread fallback when expert tables exceed group memory.
#[kernel]
fn balance_ids_wide(
    ids: Buf<U32>,
    mut out: BufMut<U32>,
    mut work: BufMut<U32>,
    rows_fixed: u32,
    k_width: u32,
    out_cap: u32,
    decode_rows: u32,
    count: u32,
    rank: u32,
    phase: u32,
    #[build] experts: u32,
    #[build] ranks: u32,
) {
    let acc_at = (experts + 3u32 * ranks) as u64;
    let mut init_rows = rows_fixed as u64;
    if phase == 1u32 || phase == 2u32 {
        init_rows = work[acc_at] as u64;
    }
    let mut n_rows = init_rows;
    if phase < 2u32 {
        work[acc_at] = n_rows as u32;
        return;
    }
    let f_base = experts as u64;
    let o_base = (experts + ranks) as u64;
    let q_base = (experts + 2u32 * ranks) as u64;
    for e in 0..experts {
        work[e as u64] = 0u32;
    }
    let cap64 = out_cap as u64;
    let kw64 = k_width as u64;
    let total = if kw64 == 0u64 {
        0u32
    } else if n_rows <= cap64 / kw64 {
        (n_rows * kw64) as u32
    } else {
        out_cap
    };
    for i in 0..total {
        let e = ids[i as u64];
        if e < experts {
            work[e as u64] = work[e as u64] + 1u32;
        }
    }
    if n_rows <= (decode_rows as u64) {
        for e in 0..experts {
            if work[e as u64] > 0u32 {
                work[e as u64] = 1u32;
            }
        }
    }
    let span = experts - count;
    let denom = ranks - 1u32;
    let mut lo = 0u32;
    let mut hi = 0u32;
    for r in 0..ranks {
        let f_lo = if r == 0u32 {
            0u32
        } else {
            (r - 1u32) * span / denom + count
        };
        let f_hi = if r + 1u32 == ranks {
            experts
        } else {
            (r + 1u32) * span / denom
        };
        let mut fsum = 0u32;
        for e in f_lo..f_hi {
            fsum += work[e as u64];
        }
        work[f_base + r as u64] = fsum;
        if fsum > lo {
            lo = fsum;
        }
        hi += fsum;
        if r + 1u32 < ranks {
            let o_lo = (r + 1u32) * span / denom;
            let o_hi = r * span / denom + count;
            let mut osum = 0u32;
            for e in o_lo..o_hi {
                osum += work[e as u64];
            }
            work[o_base + r as u64] = osum;
            hi += osum;
        }
    }
    for _it in 0..32u32 {
        if lo < hi {
            let mid = lo + (hi - lo) / 2u32;
            let mut carry = 0u32;
            let mut ok = 1u32;
            for r in 0..ranks {
                let base = work[f_base + r as u64] + carry;
                if base > mid {
                    ok = 0u32;
                } else if r + 1u32 < ranks {
                    let o = work[o_base + r as u64];
                    let take = if o < mid - base { o } else { mid - base };
                    carry = o - take;
                }
            }
            if ok != 0u32 {
                hi = mid;
            } else {
                lo = mid + 1u32;
            }
        }
    }
    let mut carry = 0u32;
    for r in 0..denom {
        let base = work[f_base + r as u64] + carry;
        let room = if lo > base { lo - base } else { 0u32 };
        let o = work[o_base + r as u64];
        let take = if o < room { o } else { room };
        work[q_base + r as u64] = take;
        carry = o - take;
    }
    let mut prev_hi = 0u32;
    for r in 0..denom {
        let o_lo = (r + 1u32) * span / denom;
        let o_hi = r * span / denom + count;
        let keep_f = if r == rank { 1u32 } else { 0u32 };
        for e in prev_hi..o_lo {
            work[e as u64] = keep_f;
        }
        let q = work[q_base + r as u64];
        let mut used = 0u32;
        for e in o_lo..o_hi {
            let w = work[e as u64];
            let mut kept = 0u32;
            if w > 0u32 {
                if used + w / 2u32 < q {
                    used += w;
                    if r == rank {
                        kept = 1u32;
                    }
                } else if r + 1u32 == rank {
                    kept = 1u32;
                }
            }
            work[e as u64] = kept;
        }
        prev_hi = o_hi;
    }
    let keep_last = if rank == denom { 1u32 } else { 0u32 };
    for e in prev_hi..experts {
        work[e as u64] = keep_last;
    }
    for i in 0..total {
        let e = ids[i as u64];
        out[i as u64] = if e < experts && work[e as u64] != 0u32 {
            e
        } else {
            0xFFFF_FFFFu32
        };
    }
    for i in total..out_cap {
        out[i as u64] = 0xFFFF_FFFFu32;
    }
}

tessera_lower::rule!("balance_ids", propose);
tessera_lower::rule!("balance_ids_wide", propose_wide);
