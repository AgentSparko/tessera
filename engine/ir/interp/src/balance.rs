//! Deterministic 1D chain load balancer for overlapping EP windows.

use crate::run::part;
use crate::tensor::Error;
use tessera_graph::{EpPart, Graph, Node, Op, Outer, Parts, Placement, Select};
use tessera_mem::Tensor;

/// Rank `r`'s outer EP slice `(first, count)`, or an error.
pub(crate) fn group_outer(
    parts: &Parts,
    whole: usize,
    tp: u32,
    r: usize,
) -> Result<(usize, usize), Error> {
    parts
        .group_outer(whole, tp, r)
        .ok_or_else(|| Error::Mismatch(format!("bad group tp {tp} for {whole}")))
}

/// Rank `r`'s outer EP overlap slice `(first, count)`.
pub(crate) fn group_overlap(
    parts: &Parts,
    whole: usize,
    tp: u32,
    extra: u32,
    r: usize,
) -> Result<(usize, usize), Error> {
    parts
        .group_overlap(whole, tp, extra, r)
        .ok_or_else(|| Error::Mismatch(format!("bad group overlap ({tp}, {extra}) for {whole}")))
}

/// Restricts `wants` for each rank under a group placement.
pub(crate) fn group_wants(
    placement: Placement,
    parts: &Parts,
    whole: &[usize],
    wants: &mut [Vec<usize>],
) -> Result<(), Error> {
    if parts.ranks() <= 1 {
        return Ok(());
    }
    match placement {
        Placement::Overlap { extra } => {
            for (r, want) in wants.iter_mut().enumerate() {
                want[0] = overlap_part(parts, whole[0], extra, r)?.1;
            }
        }
        Placement::Group {
            axis,
            tp,
            outer,
            groups,
        } => {
            for (r, want) in wants.iter_mut().enumerate() {
                let (_, tp_rank, _) = crate::run::group_of(parts, tp, r)?;
                match outer {
                    Outer::Split => want[0] = group_outer(parts, whole[0], tp, r)?.1,
                    Outer::Overlap { extra } => {
                        want[0] = group_overlap(parts, whole[0], tp, extra, r)?.1;
                    }
                    _ => {}
                }
                let tp_p = Parts::even(tp as usize);
                want[axis as usize] = part(&tp_p, axis, groups, whole[axis as usize], tp_rank)?.1;
            }
        }
        Placement::GroupEp {
            tp,
            kind: EpPart::Split,
        } => {
            for (r, want) in wants.iter_mut().enumerate() {
                want[0] = group_outer(parts, whole[0], tp, r)?.1;
            }
        }
        Placement::GroupEp {
            tp,
            kind: EpPart::Overlap { extra },
        } => {
            for (r, want) in wants.iter_mut().enumerate() {
                want[0] = group_overlap(parts, whole[0], tp, extra, r)?.1;
            }
        }
        _ => {}
    }
    Ok(())
}

/// The first table row a gather holds on rank `r`.
pub(crate) fn first_row(
    g: &Graph,
    n: &Node,
    parts: &Parts,
    r: usize,
    rows0: impl FnOnce(&Node) -> Result<usize, Error>,
) -> Result<usize, Error> {
    if parts.ranks() <= 1 {
        return Ok(0);
    }
    let Some(t) = n.args.first().map(|a| g.node(*a)) else {
        return Ok(0);
    };
    if !matches!(n.op, Op::Select(Select::Gather)) {
        return Ok(0);
    }
    match t.ty.placement {
        Placement::Split { axis: 0, groups } => Ok(part(parts, 0, groups, rows0(t)?, r)?.0),
        Placement::Overlap { extra } => Ok(overlap_part(parts, rows0(t)?, extra, r)?.0),
        Placement::Group {
            tp,
            outer: Outer::Split,
            ..
        }
        | Placement::GroupEp {
            tp,
            kind: EpPart::Split,
        } => Ok(group_outer(parts, rows0(t)?, tp, r)?.0),
        Placement::Group {
            tp,
            outer: Outer::Overlap { extra },
            ..
        }
        | Placement::GroupEp {
            tp,
            kind: EpPart::Overlap { extra },
        } => Ok(group_overlap(parts, rows0(t)?, tp, extra, r)?.0),
        _ => Ok(0),
    }
}

/// Rank `r`'s overlap slice `(first, count)`, or a mismatch error.
pub(crate) fn overlap_part(
    parts: &Parts,
    whole: usize,
    extra: u32,
    r: usize,
) -> Result<(usize, usize), Error> {
    parts
        .overlap_part(whole, extra, r)
        .ok_or_else(|| Error::Mismatch(format!("bad overlap {extra} for {whole}")))
}

/// Row ceiling for unique-expert decode weighting.
const DECODE_ROWS: usize = 72;

/// Masks `ids` so one rank or group owns each expert.
pub(crate) fn balance(
    ids: &Tensor,
    experts: usize,
    extra: u32,
    tp: u32,
    parts: &Parts,
    rank: usize,
) -> Result<Tensor, Error> {
    let ep_parts;
    let (parts, rank) = if tp > 1 {
        let (ep, _, ep_rank) = crate::run::group_of(parts, tp, rank)?;
        ep_parts = Parts::even(ep);
        (&ep_parts, ep_rank)
    } else {
        (parts, rank)
    };
    let ranks = parts.ranks();
    let (_, count) = parts
        .overlap_part(experts, extra, rank)
        .ok_or_else(|| Error::Mismatch(format!("bad overlap {extra} for {experts}")))?;
    let span = experts - count;
    let first = |r: usize| r * span / (ranks - 1);
    let raw = ids.indices()?;
    let k = *ids.shape.last().unwrap_or(&1);
    let rows = raw.len() / k.max(1);
    let count_rows = rows > DECODE_ROWS;

    let mut weight = vec![0u32; experts];
    for &e in &raw {
        if e < experts {
            weight[e] = if count_rows { weight[e] + 1 } else { 1 };
        }
    }

    let mut fixed = vec![0u32; ranks];
    let mut ov = vec![0u32; ranks - 1];
    for r in 0..ranks {
        let lo = if r == 0 { 0 } else { first(r - 1) + count };
        let hi = if r + 1 == ranks {
            experts
        } else {
            first(r + 1)
        };
        fixed[r] = weight[lo..hi].iter().sum();
        if r + 1 < ranks {
            ov[r] = weight[first(r + 1)..first(r) + count].iter().sum();
        }
    }

    let mut lo = fixed.iter().copied().max().unwrap_or(0);
    let mut hi: u32 = fixed.iter().sum::<u32>() + ov.iter().sum::<u32>();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut carry = 0u32;
        let mut ok = true;
        for r in 0..ranks {
            let base = fixed[r] + carry;
            if base > mid {
                ok = false;
                break;
            }
            if r + 1 < ranks {
                let take = ov[r].min(mid - base);
                carry = ov[r] - take;
            }
        }
        if ok {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo;

    let mut quota = vec![0u32; ranks - 1];
    let mut carry = 0u32;
    for r in 0..ranks - 1 {
        let room = cap.saturating_sub(fixed[r] + carry);
        let take = ov[r].min(room);
        quota[r] = take;
        carry = ov[r] - take;
    }

    let mut keep = vec![false; experts];
    let lo_fix = if rank == 0 {
        0
    } else {
        first(rank - 1) + count
    };
    let hi_fix = if rank + 1 == ranks {
        experts
    } else {
        first(rank + 1)
    };
    for slot in &mut keep[lo_fix..hi_fix] {
        *slot = true;
    }
    for (r, &q) in quota.iter().enumerate() {
        let mut used = 0u32;
        for e in first(r + 1)..first(r) + count {
            let w = weight[e];
            if w == 0 {
                continue;
            }
            let owner = if used + w / 2 < q {
                used += w;
                r
            } else {
                r + 1
            };
            if owner == rank {
                keep[e] = true;
            }
        }
    }

    let out: Vec<u32> = raw
        .iter()
        .map(|&e| {
            if e < experts && keep[e] {
                e as u32
            } else {
                u32::MAX
            }
        })
        .collect();
    Ok(Tensor::u32(ids.shape.clone(), out))
}
