//! Per-op typing rules: shapes, dtypes and placements.

mod attend;
mod rows;

use crate::dims::{Dim, DimExpr, DimName, Poly, Shape};
use crate::node::{Graph, GroupIndex, Op, Qsa, View};
use crate::select;
use crate::types::{DType, EpPart, Outer, Placement, TensorType};
use attend::{
    attend, cache_comp, dual_attend, hca, heads_fit, pool_kv, sparse_index, ssm, ssm_rows,
};
pub use rows::keeps_zero;
use rows::{max_axis, mean, mix, row, shift};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Arity,
    /// A bad op parameter, like an infinite constant.
    Value,
    Reference,
    Shape,
    DType,
    Placement,
    Numerics,
    Region,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{kind:?} error: {message}")]
pub struct TypeError {
    pub kind: ErrorKind,
    pub message: String,
}

impl ErrorKind {
    pub(crate) fn err(self, message: impl Into<String>) -> TypeError {
        TypeError {
            kind: self,
            message: message.into(),
        }
    }
}

/// A side operand must hold `dtype` and `placement`.
pub(crate) fn side(
    what: &str,
    t: &TensorType,
    dtype: DType,
    placement: Placement,
) -> Result<(), TypeError> {
    need(t.dtype == dtype, ErrorKind::DType, || {
        format!("{what} are {:?}, want {dtype:?}", t.dtype)
    })?;
    need(t.placement == placement, ErrorKind::Placement, || {
        format!("{what} are {:?}, want {placement:?}", t.placement)
    })
}

pub(crate) fn need(
    ok: bool,
    kind: ErrorKind,
    message: impl FnOnce() -> String,
) -> Result<(), TypeError> {
    if ok {
        return Ok(());
    }
    Err(kind.err(message()))
}

fn undeclared(name: DimName) -> TypeError {
    ErrorKind::Reference.err(format!("undeclared dimension {name:?}"))
}

pub fn poly(dims: &[Dim], e: &DimExpr) -> Result<Poly, TypeError> {
    let p = e.poly(dims).map_err(undeclared)?;
    need(!p.overflow(), ErrorKind::Shape, || {
        "shape polynomial overflow".into()
    })?;
    Ok(p)
}

pub(crate) fn elements(dims: &[Dim], s: &Shape) -> Result<Poly, TypeError> {
    let p = s.elements(dims).map_err(undeclared)?;
    need(!p.overflow(), ErrorKind::Shape, || {
        "shape polynomial overflow".into()
    })?;
    Ok(p)
}

pub fn same(dims: &[Dim], a: &DimExpr, b: &DimExpr) -> Result<bool, TypeError> {
    Ok(poly(dims, a)? == poly(dims, b)?)
}

pub(crate) fn same_shape(dims: &[Dim], a: &Shape, b: &Shape) -> Result<bool, TypeError> {
    if a.rank() != b.rank() {
        return Ok(false);
    }
    for (x, y) in a.0.iter().zip(&b.0) {
        if !same(dims, x, y)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The first `n` axes.
pub(crate) fn front(s: &Shape, n: usize) -> Shape {
    Shape(s.0[..n].to_vec())
}

pub(crate) fn finite(x: f32, what: &str) -> Result<(), TypeError> {
    need(x.is_finite(), ErrorKind::Value, || format!("{what} is {x}"))
}

/// The type `op` gives `args`, or why they don't fit.
pub fn infer(g: &Graph, op: &Op, args: &[&TensorType]) -> Result<TensorType, TypeError> {
    let want = op.facts().args;
    need(args.len() == want, ErrorKind::Arity, || {
        format!("{op:?} takes {want} arguments, got {}", args.len())
    })?;
    let missing = || ErrorKind::Reference.err(format!("{op:?} names nothing in the graph"));
    match op {
        Op::Input { entry, port } => g
            .entries
            .get(*entry as usize)
            .and_then(|e| e.inputs.get(*port as usize))
            .map(|p| p.ty.clone())
            .ok_or_else(missing),
        Op::Weight(i) => g
            .weights
            .get(*i as usize)
            .map(|w| w.ty.clone())
            .ok_or_else(missing),
        Op::Matmul => matmul(&g.dims, args[0], args[1]),
        Op::Conv(c) => {
            need(c.dilation >= 1, ErrorKind::Value, || {
                format!("conv dilation is {}", c.dilation)
            })?;
            need(
                !c.tree || (c.state.is_some() && c.dilation == 1),
                ErrorKind::Value,
                || "tree conv requires kept state and dilation 1".into(),
            )?;
            match c.state {
                Some(i) => {
                    let kept = g.kept.get(i as usize).ok_or_else(missing)?;
                    conv_rows(&g.dims, kept, c.dilation, c.tree, args)
                }
                None => conv(&g.dims, args[0], args[1]),
            }
        }
        Op::Attend(a) => {
            finite(a.scale, "attention scale")?;
            need(!a.ragged || a.mask.causal(), ErrorKind::Value, || {
                format!("ragged attention is causal only, got {:?}", a.mask)
            })?;
            let tree_ok = a.ragged && a.mask.causal() && !a.packed() && !a.rel_bias && !a.slot_bias;
            need(!a.tree || tree_ok, ErrorKind::Value, || {
                "tree attention needs causal ragged without rel_bias or slot_bias".into()
            })?;
            let pack_ok = !a.ragged && !a.picked && !a.sinks && !a.rel_bias && !a.slot_bias;
            need(!a.packed() || pack_ok, ErrorKind::Value, || {
                "packed attention rejects ragged, picked, sinks, rel_bias or slot_bias".into()
            })?;
            attend(&g.dims, a, args)
        }
        Op::Delta(d) => {
            finite(d.scale, "delta rule scale")?;
            need(d.householder >= 1, ErrorKind::Value, || {
                format!("delta householder is {}", d.householder)
            })?;
            need(!d.tree || d.state.is_some(), ErrorKind::Value, || {
                "tree delta requires kept state".into()
            })?;
            let kept = match d.state {
                Some(i) => Some(g.kept.get(i as usize).ok_or_else(missing)?),
                None => None,
            };
            delta(&g.dims, kept, d.tree, d.householder, args)
        }
        Op::Ssm(s) => match s.state {
            Some(i) => {
                let kept = g.kept.get(i as usize).ok_or_else(missing)?;
                ssm_rows(&g.dims, kept, args)
            }
            None => ssm(&g.dims, args),
        },
        Op::GroupIndex(gi) => group_index(g, *gi, args),
        Op::Hca(h) => hca(g, *h, args),
        Op::PoolKv(p) => pool_kv(g, *p, args),
        Op::CacheComp(c) => cache_comp(g, *c, args),
        Op::SparseIndex(s) => sparse_index(g, *s, args),
        Op::DualAttend(d) => dual_attend(g, *d, args),
        Op::Qsa(q) => qsa(g, q, args),
        Op::Row(r) => row(&g.dims, &r.0, args),
        Op::Mask(_) => select::mask(args[0]),
        Op::Append(i) => {
            let kept = g.kept.get(*i as usize).ok_or_else(missing)?;
            append(&g.dims, kept, args)
        }
        Op::Compact(i) => {
            let kept = g.kept.get(*i as usize).ok_or_else(missing)?;
            compact_kept(&g.dims, kept, args)
        }
        Op::Select(s) => select::select(&g.dims, s, args),
        Op::View(View::Concat) => select::concat(&g.dims, args[0], args[1]),
        Op::View(v) => select::view(&g.dims, v, args[0]),
        Op::Mean(axis) => mean(*axis, args[0]),
        Op::Max(axis) => max_axis(*axis, args[0]),
        Op::Mix(axis) => mix(&g.dims, *axis, args[0], args[1]),
        Op::Cast(dtype) => {
            // Rounding each rank's share is not rounding the sum.
            need(
                args[0].placement != Placement::Partial
                    && !matches!(
                        args[0].placement,
                        Placement::GroupEp {
                            kind: EpPart::Split | EpPart::Overlap { .. } | EpPart::Partial,
                            ..
                        } | Placement::Group {
                            outer: Outer::Split | Outer::Overlap { .. },
                            ..
                        } | Placement::Overlap { .. }
                    ),
                ErrorKind::Placement,
                || format!("cannot cast {:?}", args[0].placement),
            )?;
            // No kernel or interp path casts other types yet.
            let plain = |d| matches!(d, DType::F32 | DType::I32 | DType::U32);
            need(
                plain(args[0].dtype) && plain(*dtype),
                ErrorKind::DType,
                || format!("no cast from {:?} to {dtype:?}", args[0].dtype),
            )?;
            Ok(TensorType {
                dtype: *dtype,
                ..args[0].clone()
            })
        }
    }
}

fn matmul(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<TensorType, TypeError> {
    use Placement::*;
    // The batch axes of `x` lead those of `w`.
    let lead = w.rank().saturating_sub(2);
    let own = x.rank().saturating_sub(1).min(lead);
    let fits = w.rank() >= 2
        && x.rank() >= 1
        && same_shape(dims, &front(&x.shape, own), &front(&w.shape, own))?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "matmul takes x [.., K] and w [.., N, K], got {} and {}",
            x.shape, w.shape
        )
    })?;
    let k = x.shape.0.last().expect("rank checked");
    need(
        same(dims, k, &w.shape.0[lead + 1])?,
        ErrorKind::Shape,
        || format!("matmul K differs: x {} and w {}", x.shape, w.shape),
    )?;
    need(
        x.dtype.is_float() && x.dtype == w.dtype,
        ErrorKind::DType,
        || {
            format!(
                "matmul needs matching floats, got {:?} and {:?}",
                x.dtype, w.dtype
            )
        },
    )?;
    let last = x.rank() as u32 - 1;
    let n = lead as u32;
    let out_last = (lead + x.rank() - 1 - own) as u32;
    let placement = match (x.placement, w.placement) {
        (Replicated, Replicated) => Replicated,
        // Zero rows stay zero, so routed rows stay routed.
        (Replicated | Routed, Routed) | (Routed, Replicated) => Routed,
        (Replicated, Split { axis, groups }) if axis == n => Split {
            axis: out_last,
            groups,
        },
        (Split { axis, groups }, Replicated) if (n..last).contains(&axis) => Split { axis, groups },
        (Partial, Replicated) => Partial,
        // A whole weight serves any share of the rows.
        (Owned { axis }, Replicated) if axis < last && ((axis as usize) >= own || axis == 0) => {
            let out_axis = if (axis as usize) < own {
                axis
            } else {
                (lead + axis as usize - own) as u32
            };
            Owned { axis: out_axis }
        }
        (
            Split { axis, groups: gx },
            Split {
                axis: k,
                groups: gw,
            },
        ) if axis == last && k == n + 1 && gx == gw => Partial,
        (Replicated, Split { axis: 1, .. }) if lead == 0 => Partial,
        // Both split or owned along one shared batch axis.
        (
            Split { axis, groups: gx },
            Split {
                axis: k,
                groups: gw,
            },
        ) if axis == k && (axis as usize) < own && gx == gw => Split { axis, groups: gx },
        (Owned { axis }, Owned { axis: k }) if axis == k && (axis as usize) < own => Owned { axis },
        // Subgroup-split weights keep the group split on output.
        (
            Replicated,
            Group {
                axis,
                tp,
                outer,
                groups,
            },
        ) if axis == n && !outer.is_table() => Group {
            axis: out_last,
            tp,
            outer,
            groups,
        },
        (
            GroupEp {
                tp: t1,
                kind: EpPart::Routed,
            },
            Group {
                axis,
                tp: t2,
                outer: Outer::Routed,
                groups,
            },
        ) if axis == n && t1 == t2 => Group {
            axis: out_last,
            tp: t2,
            outer: Outer::Routed,
            groups,
        },
        (
            Group {
                axis,
                tp,
                outer: o1,
                groups: g1,
            },
            Group {
                axis: k,
                tp: t2,
                outer: o2,
                groups: g2,
            },
        ) if axis == last
            && k == n + 1
            && tp == t2
            && g1 == g2
            && !o1.is_table()
            && !o2.is_table() =>
        {
            if o1 == Outer::Routed && o2 == Outer::Routed {
                GroupEp {
                    tp,
                    kind: EpPart::Partial,
                }
            } else {
                Partial
            }
        }
        (xp, wp) => {
            return Err(
                ErrorKind::Placement.err(format!("matmul cannot combine x {xp:?} with w {wp:?}"))
            );
        }
    };
    let mut shape = w.shape.0[..lead].to_vec();
    shape.extend_from_slice(&x.shape.0[own..x.rank() - 1]);
    shape.push(w.shape.0[lead].clone());
    Ok(TensorType {
        shape: Shape(shape),
        dtype: x.dtype,
        placement,
    })
}

/// Known `heads` must divide by `base`. Returns the base.
pub(crate) fn groups(
    dims: &[Dim],
    heads: &DimExpr,
    base: &DimExpr,
    of: &str,
    over: &str,
) -> Result<Option<u64>, TypeError> {
    let base = poly(dims, base)?.as_const();
    if let (Some(h), Some(b)) = (poly(dims, heads)?.as_const(), base) {
        need(b != 0 && h % b == 0, ErrorKind::Shape, || {
            format!("{h} {of} heads do not group over {b} {over} heads")
        })?;
    }
    Ok(base)
}

/// Rows `[Seqs, Context, C]` through taps `[C, K]`.
fn conv(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<TensorType, TypeError> {
    let fits = x.rank() == 3 && taps_fit(dims, x, w)?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "conv takes x [Seqs, Context, C] and w [C, K] or [Seqs, Context, C, K], got {} and {}",
            x.shape, w.shape
        )
    })?;
    conv_types(x, w)?;
    Ok(x.clone())
}

/// Ragged `[Rows, C]` through taps `[C, K]` with kept state.
fn conv_rows(
    dims: &[Dim],
    kept: &TensorType,
    dilation: u32,
    tree: bool,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (x, w, slots, positions) = (a[0], a[1], a[2], a[3]);
    let taps = match w.shape.0.last() {
        Some(k) => poly(dims, k)?.as_const(),
        None => None,
    };
    let hist = kept
        .shape
        .0
        .get(1)
        .and_then(|e| poly(dims, e).ok()?.as_const());
    let want = taps
        .and_then(|k| k.checked_sub(1))
        .map(|k| k * u64::from(dilation));
    let fits = x.rank() == 2
        && kept.rank() == 3
        && taps_fit(dims, x, w)?
        && same(dims, &x.shape.0[1], &kept.shape.0[2])?
        && want.is_some_and(|n| n > 0 && hist == Some(n));
    need(fits, ErrorKind::Shape, || {
        format!(
            "ragged conv takes x [Rows, C], w [C, K] or [Rows, C, K] and state [Seqs, (K-1)*d, C], got {}, {}, {}",
            x.shape, w.shape, kept.shape
        )
    })?;
    conv_types(x, w)?;
    let want_kept = match x.placement {
        Placement::Split { axis: 1, groups } => Placement::Split { axis: 2, groups },
        other => other,
    };
    side("conv state", kept, DType::F32, want_kept)?;
    row_ids(dims, &x.shape, slots, positions)?;
    if tree {
        need(
            matches!(x.dtype, DType::F32 | DType::Bf16),
            ErrorKind::DType,
            || format!("tree conv requires f32 or bf16, got {:?}", x.dtype),
        )?;
        need(w.rank() == 2, ErrorKind::Shape, || {
            format!("tree conv requires static [C, K] taps, got {}", w.shape)
        })?;
        need(want.is_some_and(|n| n <= 8), ErrorKind::Value, || {
            format!("tree conv history exceeds 8, got {want:?}")
        })?;
        tree_ids(dims, &x.shape, "conv", [slots, positions, a[4]])?;
    }
    Ok(x.clone())
}

/// Whether `w` is `[C, K]` or per-row taps.
fn taps_fit(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<bool, TypeError> {
    let Some(c) = x.shape.0.last() else {
        return Ok(false);
    };
    match w.rank() == 2 {
        true => same(dims, c, &w.shape.0[0]),
        false => {
            Ok(w.rank() == x.rank() + 1 && same_shape(dims, &front(&w.shape, x.rank()), &x.shape)?)
        }
    }
}

fn conv_types(x: &TensorType, w: &TensorType) -> Result<(), TypeError> {
    need(
        x.dtype.is_float() && x.dtype == w.dtype,
        ErrorKind::DType,
        || {
            format!(
                "conv needs matching floats, got {:?} and {:?}",
                x.dtype, w.dtype
            )
        },
    )?;
    let last = x.rank() as u32 - 1;
    let w_axis = if w.rank() == 2 { 0 } else { last };
    let ok = (x.placement == Placement::Replicated && w.placement == Placement::Replicated)
        || matches!(
            (x.placement, w.placement),
            (
                Placement::Split {
                    axis: xa,
                    groups: xg
                },
                Placement::Split {
                    axis: wa,
                    groups: wg
                }
            ) if xa == last && wa == w_axis && xg == wg
        );
    need(ok, ErrorKind::Placement, || {
        format!(
            "conv takes whole or channel-split tensors, got {:?} and {:?}",
            x.placement, w.placement
        )
    })
}

/// Block-compressed sparse attention indexer.
fn qsa(g: &Graph, op: &Qsa, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let dims = &g.dims;
    need(op.compress >= 1, ErrorKind::Value, || {
        format!("qsa compress is {}", op.compress)
    })?;
    need(
        op.budget >= op.compress && op.budget.is_multiple_of(op.compress),
        ErrorKind::Value,
        || format!("qsa budget {} must divide by {}", op.budget, op.compress),
    )?;
    need(op.rotary.is_multiple_of(2), ErrorKind::Value, || {
        format!("qsa rotary {} must be even", op.rotary)
    })?;
    need(
        op.theta.is_finite() && op.theta > 0.0,
        ErrorKind::Value,
        || format!("qsa rope base is {}", op.theta),
    )?;
    need(
        op.eps.is_finite() && op.eps >= 0.0,
        ErrorKind::Value,
        || format!("qsa norm epsilon is {}", op.eps),
    )?;
    let (qi, kr, kn) = (a[0], a[1], a[2]);
    let lead = if op.ragged {
        let fits = qi.rank() == 3
            && kr.rank() == 3
            && kn.rank() == 1
            && same(dims, &qi.shape.0[2], &kr.shape.0[2])?
            && same(dims, &qi.shape.0[2], &kn.shape.0[0])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "ragged qsa takes q [Rows, H, D], k [Seqs, Context, D], norm [D], got {}, {}, {}",
                qi.shape, kr.shape, kn.shape
            )
        })?;
        row_ids(dims, &qi.shape, a[3], a[4])?;
        1
    } else {
        let fits = qi.rank() == 4
            && kr.rank() == 3
            && kn.rank() == 1
            && same_shape(dims, &front(&qi.shape, 2), &front(&kr.shape, 2))?
            && same(dims, &qi.shape.0[3], &kr.shape.0[2])?
            && same(dims, &qi.shape.0[3], &kn.shape.0[0])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "qsa takes q [Seqs, Context, H, D], k [Seqs, Context, D], norm [D], got {}, {}, {}",
                qi.shape, kr.shape, kn.shape
            )
        })?;
        2
    };
    if let Some(dim) = poly(dims, &kn.shape.0[0])?.as_const() {
        need(u64::from(op.rotary) <= dim, ErrorKind::Value, || {
            format!("qsa rotary {} exceeds head dim {dim}", op.rotary)
        })?;
    }
    need(
        qi.dtype.is_float() && qi.dtype == kr.dtype && kr.dtype == kn.dtype,
        ErrorKind::DType,
        || "qsa needs matching floats".into(),
    )?;
    let whole = [qi, kr, kn]
        .iter()
        .all(|t| t.placement == Placement::Replicated);
    need(whole, ErrorKind::Placement, || {
        format!(
            "qsa takes whole tensors, got {:?}, {:?}, {:?}",
            qi.placement, kr.placement, kn.placement
        )
    })?;
    if let Some(mr) = op.mrope {
        let sum: u64 = mr.sections.iter().map(|&n| u64::from(n)).sum();
        need(sum * 2 == u64::from(op.rotary), ErrorKind::Value, || {
            format!(
                "qsa mrope sections {:?} do not cover rotary {}",
                mr.sections, op.rotary
            )
        })?;
        let coords = a[op.mrope_arg().expect("mrope present")];
        let need_axes = if mr.sections[2] > 0 {
            3
        } else if mr.sections[1] > 0 {
            2
        } else {
            1
        };
        let axes = coords
            .shape
            .0
            .last()
            .map(|e| poly(dims, e))
            .transpose()?
            .and_then(|n| n.as_const());
        let fits = coords.rank() == 3
            && same_shape(dims, &front(&kr.shape, 2), &front(&coords.shape, 2))?
            && axes.is_some_and(|n| n >= need_axes);
        need(fits, ErrorKind::Shape, || {
            format!(
                "qsa mrope {} does not match keys {}",
                coords.shape, kr.shape
            )
        })?;
        need(coords.dtype.is_int(), ErrorKind::DType, || {
            format!("qsa mrope must be integers, got {:?}", coords.dtype)
        })?;
        need(
            coords.placement == Placement::Replicated,
            ErrorKind::Placement,
            || format!("qsa mrope must be whole, got {:?}", coords.placement),
        )?;
    }
    if let Some(bk_i) = op.block_cache {
        need(op.ragged, ErrorKind::Shape, || {
            "qsa block_cache requires ragged mode".into()
        })?;
        let bk = g.kept.get(bk_i as usize).ok_or_else(|| TypeError {
            kind: ErrorKind::Reference,
            message: "qsa block_cache index out of range".into(),
        })?;
        let scaled = DimExpr::Mul(
            Box::new(bk.shape.0.get(2).cloned().unwrap_or(DimExpr::Const(0))),
            Box::new(DimExpr::Const(u64::from(op.compress))),
        );
        let cache_ok = bk.rank() == 3
            && bk.dtype == DType::F32
            && bk.placement == Placement::Replicated
            && same_shape(dims, &front(&bk.shape, 2), &front(&kr.shape, 2))?
            && same(dims, &scaled, &kn.shape.0[0])?;
        need(cache_ok, ErrorKind::Shape, || {
            format!(
                "qsa block_cache requires [Seqs, Context, D / compress], got {}",
                bk.shape
            )
        })?;
    }
    let mut shape = qi.shape.0[..lead].to_vec();
    shape.push(DimExpr::Const(op.picks()));
    Ok(TensorType {
        shape: Shape(shape),
        dtype: DType::U32,
        placement: Placement::Replicated,
    })
}

/// One integer key list per query, over `lead` axes.
pub(crate) fn key_lists(
    dims: &[Dim],
    ids: &TensorType,
    q: &TensorType,
    lead: usize,
) -> Result<(), TypeError> {
    let fits = ids.rank() == lead + 1
        && same_shape(dims, &front(&ids.shape, lead), &front(&q.shape, lead))?;
    need(fits, ErrorKind::Shape, || {
        format!("key lists {} do not match queries {}", ids.shape, q.shape)
    })?;
    need(ids.dtype.is_int(), ErrorKind::DType, || {
        format!("key lists must be integers, got {:?}", ids.dtype)
    })?;
    let placed = match q.placement {
        Placement::Owned { axis: 0 } => {
            matches!(
                ids.placement,
                Placement::Replicated | Placement::Owned { axis: 0 }
            )
        }
        _ => ids.placement == Placement::Replicated,
    };
    need(placed, ErrorKind::Placement, || {
        format!(
            "key lists {:?} do not match queries {:?}",
            ids.placement, q.placement
        )
    })
}

/// Queries' type with the values' width.
pub(crate) fn valued(q: &TensorType, v: &TensorType) -> TensorType {
    let mut out = q.clone();
    let width = v.shape.0.last().expect("rank checked").clone();
    *out.shape.0.last_mut().expect("rank checked") = width;
    out
}

/// `slots` and `positions`: one integer each per row of `rows`.
fn row_id(dims: &[Dim], rows: &Shape, what: &str, t: &TensorType) -> Result<(), TypeError> {
    let fits = t.rank() == 1 && same(dims, &t.shape.0[0], &rows.0[0])?;
    need(fits, ErrorKind::Shape, || {
        format!("{what} {} do not match rows {rows}", t.shape)
    })?;
    need(t.dtype.is_int(), ErrorKind::DType, || {
        format!("{what} must be integers, got {:?}", t.dtype)
    })?;
    Ok(())
}

pub(crate) fn row_ids(
    dims: &[Dim],
    rows: &Shape,
    slots: &TensorType,
    positions: &TensorType,
) -> Result<(), TypeError> {
    row_id(dims, rows, "slots", slots)?;
    row_id(dims, rows, "positions", positions)
}

fn tree_ids(dims: &[Dim], rows: &Shape, op: &str, ids: [&TensorType; 3]) -> Result<(), TypeError> {
    row_id(dims, rows, "parents", ids[2])?;
    for (name, t) in ["slots", "positions", "parents"].into_iter().zip(ids) {
        need(t.dtype == DType::U32, ErrorKind::DType, || {
            format!("tree {op} {name} must be u32, got {:?}", t.dtype)
        })?;
        need(
            t.placement == Placement::Replicated,
            ErrorKind::Placement,
            || format!("tree {op} {name} must be replicated, got {:?}", t.placement),
        )?;
    }
    Ok(())
}

fn dim_max(dims: &[Dim], expr: &DimExpr) -> Option<u64> {
    match expr {
        DimExpr::Const(n) => Some(*n),
        DimExpr::Dim(name) => dims.iter().find(|d| d.name == *name).map(|d| match d.size {
            crate::Size::Fixed(n) | crate::Size::Bounded(n) => n,
        }),
        DimExpr::Mul(a, b) => dim_max(dims, a)?.checked_mul(dim_max(dims, b)?),
        DimExpr::Add(a, b) => dim_max(dims, a)?.checked_add(dim_max(dims, b)?),
    }
}
/// Rows go to kept `[Seqs, Context, ..]` by slot and position.
fn append(dims: &[Dim], kept: &TensorType, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (rows, slots, positions) = (a[0], a[1], a[2]);
    let rest = |t: &TensorType, skip| Shape(t.shape.0.iter().skip(skip).cloned().collect());
    let fits = kept.rank() >= 2
        && rows.rank() + 1 == kept.rank()
        && same_shape(dims, &rest(kept, 2), &rest(rows, 1))?;
    need(fits, ErrorKind::Shape, || {
        format!("rows {} cannot join kept {}", rows.shape, kept.shape)
    })?;
    row_ids(dims, &rows.shape, slots, positions)?;
    need(rows.dtype == kept.dtype, ErrorKind::DType, || {
        format!("rows are {:?}, kept rows {:?}", rows.dtype, kept.dtype)
    })?;
    // Kept rows have one more leading axis than new rows.
    need(
        kept.placement == shift(rows.placement, 1)
            && !matches!(
                rows.placement,
                Placement::Partial | Placement::Routed | Placement::Owned { .. }
            ),
        ErrorKind::Placement,
        || {
            let (r, k) = (rows.placement, kept.placement);
            format!("{r:?} rows cannot join {k:?} kept rows")
        },
    )?;
    Ok(kept.clone())
}

/// Compacts kept `[Seqs, Context, ..]` rows from `src_pos` to `dst_pos`.
fn compact_kept(
    dims: &[Dim],
    kept: &TensorType,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (slots, src_pos, dst_pos) = (a[0], a[1], a[2]);
    need(kept.rank() >= 2, ErrorKind::Shape, || {
        format!("compact kept {} needs rank >= 2", kept.shape)
    })?;
    row_ids(dims, &slots.shape, slots, src_pos)?;
    row_ids(dims, &slots.shape, slots, dst_pos)?;
    for (what, t) in [
        ("compact slots", slots),
        ("compact src_pos", src_pos),
        ("compact dst_pos", dst_pos),
    ] {
        side(what, t, DType::U32, Placement::Replicated)?;
    }
    Ok(dst_pos.clone())
}

/// Validates a compressed group indexer in forward or ragged mode.
fn group_index(g: &Graph, gi: GroupIndex, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    finite(gi.theta, "group index rope theta")?;
    finite(gi.eps, "group index norm eps")?;
    let valid = gi.ratio > 0
        && gi.group_topk > 0
        && gi.candidate_topk > 0
        && gi.rope.is_multiple_of(2)
        && gi.raw_state.is_some() == gi.group_cache.is_some()
        && (!gi.tree || gi.raw_state.is_some());
    need(valid, ErrorKind::Shape, || {
        "group index requires positive ratio, topk, even rope, and paired kept caches".into()
    })?;
    let (q, hw, kv, kg, ape, kn) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let ragged = gi.raw_state.is_some();
    let lead = if ragged { 1 } else { 2 };
    let fits = q.rank() == lead + 2
        && hw.rank() == lead + 1
        && kv.rank() == lead + 1
        && kg.rank() == lead + 1
        && ape.rank() == 2
        && kn.rank() == 1
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&hw.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&kv.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&kg.shape, lead))?
        && same(&g.dims, &q.shape.0[lead], &hw.shape.0[lead])?
        && same(&g.dims, &q.shape.0[lead + 1], &kv.shape.0[lead])?
        && same(&g.dims, &q.shape.0[lead + 1], &kg.shape.0[lead])?
        && same(&g.dims, &ape.shape.0[0], &DimExpr::Const(gi.ratio as u64))?
        && same(&g.dims, &ape.shape.0[1], &kv.shape.0[lead])?
        && same(&g.dims, &kn.shape.0[0], &kv.shape.0[lead])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "group index shapes mismatch: q={}, hw={}, kv={}, kg={}, ape={}, kn={}",
            q.shape, hw.shape, kv.shape, kg.shape, ape.shape, kn.shape
        )
    })?;
    let floats = [q, hw, kv, kg, ape, kn]
        .iter()
        .all(|t| t.dtype.is_float() && t.placement == Placement::Replicated);
    need(floats, ErrorKind::DType, || {
        "group index requires replicated float inputs".into()
    })?;
    if ragged {
        let raw_i = gi.raw_state.expect("checked") as usize;
        let grp_i = gi.group_cache.expect("checked") as usize;
        let miss = || TypeError {
            kind: ErrorKind::Reference,
            message: "group index kept cache index out of range".into(),
        };
        let raw = g.kept.get(raw_i).ok_or_else(miss)?;
        let grp = g.kept.get(grp_i).ok_or_else(miss)?;
        let cache_ok = raw.rank() == 3
            && grp.rank() == 3
            && raw.dtype == DType::F32
            && grp.dtype == DType::F32
            && raw.placement == Placement::Replicated
            && grp.placement == Placement::Replicated
            && same(&g.dims, &raw.shape.0[0], &grp.shape.0[0])?
            && same(&g.dims, &raw.shape.0[1], &DimExpr::Const(gi.ratio as u64))?;
        need(cache_ok, ErrorKind::Shape, || {
            format!(
                "group index caches require [Seqs, R, 2*D] and [Seqs, Context, D/R], got {} and {}",
                raw.shape, grp.shape
            )
        })?;
        row_ids(&g.dims, &kv.shape, a[6], a[7])?;
        if gi.tree {
            row_id(&g.dims, &kv.shape, "kv_positions", a[8])?;
            side(
                "group index kv_positions",
                a[8],
                DType::U32,
                Placement::Replicated,
            )?;
            tree_ids(&g.dims, &kv.shape, "group index", [a[6], a[7], a[9]])?;
        }
    } else {
        let pos = a[6];
        let ok = pos.dtype == DType::U32
            && pos.placement == Placement::Replicated
            && same_shape(&g.dims, &pos.shape, &front(&q.shape, lead))?;
        need(ok, ErrorKind::Shape, || {
            format!("group index positions {} must match query lead", pos.shape)
        })?;
    }
    let mut out = front(&q.shape, lead).0;
    out.push(DimExpr::Const(gi.candidate_topk as u64));
    Ok(TensorType {
        shape: Shape(out),
        dtype: DType::U32,
        placement: Placement::Replicated,
    })
}

/// Delta rule typing for both full-sequence and ragged kept-state forms.
fn delta(
    dims: &[Dim],
    kept: Option<&TensorType>,
    tree: bool,
    hh: u32,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (q, k, v, ex) = (a[0], a[1], a[2], usize::from(hh > 1));
    let lead = if kept.is_some() { 2 } else { 3 };
    let (qs, ks, vs) = (&q.shape.0, &k.shape.0, &v.shape.0);
    let h = DimExpr::Const(hh as u64);
    let fits = q.rank() == lead + 1
        && k.rank() == lead + 1 + ex
        && v.rank() == lead + 1 + ex
        && same_shape(dims, &front(&q.shape, lead), &front(&k.shape, lead))?
        && same(dims, &ks[lead + ex], &qs[lead])?
        && same_shape(dims, &front(&q.shape, lead - 1), &front(&v.shape, lead - 1))?
        && (hh == 1 || (same(dims, &ks[lead], &h)? && same(dims, &vs[lead], &h)?));
    need(fits, ErrorKind::Shape, || {
        format!("delta(hh={hh}): {}, {}, {}", q.shape, k.shape, v.shape)
    })?;
    let mut out = v.clone();
    out.shape.0.truncate(lead);
    out.shape.0.push(vs[lead + ex].clone());
    if let Some(st) = kept {
        let ss = &st.shape.0;
        let ok = st.rank() == 4
            && same(dims, &ss[1], &out.shape.0[1])?
            && same(dims, &ss[2], &qs[2])?
            && same(dims, &ss[3], &out.shape.0[2])?;
        need(ok, ErrorKind::Shape, || format!("delta state {}", st.shape))?;
        groups(dims, &out.shape.0[1], &qs[1], "value", "key")?;
        let dt_ok = q.dtype.is_float()
            && q.dtype == k.dtype
            && k.dtype == v.dtype
            && st.dtype == DType::F32;
        need(dt_ok, ErrorKind::DType, || {
            "ragged delta float/f32 state".into()
        })?;
        let p = [v.placement, q.placement, k.placement, st.placement];
        let sp = matches!(v.placement, Placement::Split { axis: 1, groups } if p == [Placement::Split { axis: 1, groups }; 4]);
        let pl_ok = p == [Placement::Replicated; 4] || sp;
        need(pl_ok, ErrorKind::Placement, || {
            format!("delta placement {p:?}")
        })?;
        row_ids(dims, &out.shape, a[5], a[6])?;
        if tree {
            let t_ok = matches!(q.dtype, DType::F32 | DType::Bf16);
            need(t_ok, ErrorKind::DType, || {
                format!("tree delta {:?}", q.dtype)
            })?;
            tree_ids(dims, &out.shape, "delta", [a[5], a[6], a[7]])?;
            let k_ok = dim_max(dims, &qs[2]).is_some_and(|n| n <= 128);
            need(k_ok, ErrorKind::Value, || format!("tree key dim {}", qs[2]))?;
        }
    } else {
        heads_fit(dims, [v, q, k], 2, 2, false)?;
    }
    let (base, decay, rate) = (front(&v.shape, lead), a[3], a[4]);
    let mut vec_decay = base.0.clone();
    vec_decay.push(qs[lead].clone());
    let d_ok = same_shape(dims, &decay.shape, &base)?
        || (hh == 1 && same_shape(dims, &decay.shape, &Shape(vec_decay))?);
    need(d_ok, ErrorKind::Shape, || {
        format!("decay {} vs {}", decay.shape, v.shape)
    })?;
    side("gates", decay, v.dtype, v.placement)?;
    let want = front(&v.shape, lead + ex);
    need(
        same_shape(dims, &rate.shape, &want)?,
        ErrorKind::Shape,
        || format!("gates {} vs {}", rate.shape, v.shape),
    )?;
    side("gates", rate, v.dtype, v.placement)?;
    Ok(out)
}
