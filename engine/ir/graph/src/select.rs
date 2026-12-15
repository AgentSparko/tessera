//! Typing rules for picks by index and for masks.

use crate::dims::{Dim, DimExpr, Poly, Shape};
use crate::infer::{ErrorKind, TypeError, elements, front, need, poly, same, same_shape};
use crate::node::{Select, View};
use crate::types::{DType, EpPart, Outer, Placement, TensorType};

pub(crate) fn select(
    dims: &[Dim],
    s: &Select,
    args: &[&TensorType],
) -> Result<TensorType, TypeError> {
    match s {
        Select::Gather => gather(args[0], args[1]),
        Select::Take => take(dims, args[0], args[1]),
        Select::TopK { k } => top_k(dims, k, args[0]),
        Select::Balance { experts, extra, tp } => balance(*experts, *extra, *tp, args[0]),
    }
}

/// Whether each rank holds the last `axes` axes whole.
fn whole(t: &TensorType, axes: usize) -> bool {
    match t.placement {
        Placement::Replicated => true,
        Placement::Split { axis, .. }
        | Placement::Owned { axis }
        | Placement::Group {
            axis,
            outer: Outer::Replicated,
            ..
        } => (axis as usize) + axes < t.rank(),
        Placement::Overlap { .. } => axes < t.rank(),
        Placement::Partial
        | Placement::Routed
        | Placement::Group { .. }
        | Placement::GroupEp { .. } => false,
    }
}

fn floats(t: &TensorType, what: &str) -> Result<(), TypeError> {
    need(t.dtype.is_float(), ErrorKind::DType, || {
        format!("{what} reads floats, got {:?}", t.dtype)
    })
}

fn gather(table: &TensorType, ids: &TensorType) -> Result<TensorType, TypeError> {
    use Placement::*;
    need(table.rank() >= 2, ErrorKind::Shape, || {
        format!("gather reads rows of a table, got {}", table.shape)
    })?;
    need(ids.dtype.is_int(), ErrorKind::DType, || {
        format!("gather indices must be integers, got {:?}", ids.dtype)
    })?;
    let lead = ids.rank() as u32;
    let placement = match (table.placement, ids.placement) {
        (Replicated, Replicated) => Replicated,
        (Replicated, Routed) => Routed,
        (Overlap { .. }, Routed) => Routed,
        // Ranks without the row hold zeros.
        (Split { axis: 0, .. }, Replicated) => Routed,
        (Split { axis, groups }, Replicated) => Split {
            axis: axis - 1 + lead,
            groups,
        },
        (
            Group {
                axis,
                tp,
                outer: Outer::Split,
                groups,
            },
            Replicated,
        ) if axis > 0 => Group {
            axis: axis - 1 + lead,
            tp,
            outer: Outer::Routed,
            groups,
        },
        (
            Group {
                axis,
                tp,
                outer: Outer::Replicated,
                groups,
            },
            Replicated,
        ) if axis > 0 => Group {
            axis: axis - 1 + lead,
            tp,
            outer: Outer::Replicated,
            groups,
        },
        (
            Group {
                axis,
                tp,
                outer: Outer::Overlap { .. } | Outer::Replicated,
                groups,
            },
            GroupEp {
                tp: t2,
                kind: EpPart::Routed,
            },
        ) if axis > 0 && tp == t2 => Group {
            axis: axis - 1 + lead,
            tp,
            outer: Outer::Routed,
            groups,
        },
        (
            GroupEp {
                tp,
                kind: EpPart::Split,
            },
            Replicated,
        ) => GroupEp {
            tp,
            kind: EpPart::Routed,
        },
        (
            GroupEp {
                tp,
                kind: EpPart::Overlap { .. },
            },
            GroupEp {
                tp: t2,
                kind: EpPart::Routed,
            },
        ) if tp == t2 => GroupEp {
            tp,
            kind: EpPart::Routed,
        },
        (
            Replicated,
            GroupEp {
                tp,
                kind: EpPart::Routed,
            },
        ) => GroupEp {
            tp,
            kind: EpPart::Routed,
        },
        _ => {
            return Err(ErrorKind::Placement.err(format!(
                "gather cannot combine {:?} with {:?}",
                table.placement, ids.placement
            )));
        }
    };
    let mut shape = ids.shape.0.clone();
    shape.extend(table.shape.0[1..].iter().cloned());
    Ok(TensorType {
        shape: Shape(shape),
        dtype: table.dtype,
        placement,
    })
}

fn take(dims: &[Dim], x: &TensorType, ids: &TensorType) -> Result<TensorType, TypeError> {
    let lead = x.rank().saturating_sub(1);
    let fits = x.rank() >= 1
        && x.rank() == ids.rank()
        && same_shape(dims, &front(&x.shape, lead), &front(&ids.shape, lead))?;
    need(fits, ErrorKind::Shape, || {
        format!("indices {} do not match rows of {}", ids.shape, x.shape)
    })?;
    need(ids.dtype.is_int(), ErrorKind::DType, || {
        format!("take indices must be integers, got {:?}", ids.dtype)
    })?;
    let last_split = matches!(
        (x.placement, ids.placement),
        (
            Placement::Split { axis: ax, .. },
            Placement::Split { axis: ai, .. }
        ) if ax == lead as u32 && ai == lead as u32
    );
    need(
        (matches!(x.placement, Placement::Replicated | Placement::Split { .. })
            && ids.placement == x.placement)
            || last_split,
        ErrorKind::Placement,
        || format!("take cannot read {:?} at {:?}", x.placement, ids.placement),
    )?;
    Ok(TensorType {
        shape: ids.shape.clone(),
        dtype: x.dtype,
        placement: ids.placement,
    })
}

fn top_k(dims: &[Dim], k: &DimExpr, x: &TensorType) -> Result<TensorType, TypeError> {
    need(x.rank() >= 1, ErrorKind::Shape, || {
        "top-k needs rank 1 or more".into()
    })?;
    floats(x, "top-k")?;
    let fixed = poly(dims, k)?.as_const().is_some_and(|k| k > 0);
    need(fixed, ErrorKind::Shape, || {
        format!("top-k needs a fixed positive count, got {k}")
    })?;
    need(
        matches!(x.placement, Placement::Replicated | Placement::Split { .. })
            || matches!(x.placement, Placement::Owned { axis } if (axis as usize) + 1 < x.rank()),
        ErrorKind::Placement,
        || format!("top-k cannot read {:?}", x.placement),
    )?;
    let mut shape = x.shape.0.clone();
    *shape.last_mut().expect("rank checked") = k.clone();
    let last = x.rank() as u32 - 1;
    let placement = match x.placement {
        Placement::Split { axis, .. } if axis == last => Placement::split(axis),
        other => other,
    };
    Ok(TensorType {
        shape: Shape(shape),
        dtype: DType::U32,
        placement,
    })
}

fn balance(experts: u32, extra: u32, tp: u32, ids: &TensorType) -> Result<TensorType, TypeError> {
    need(
        experts > 0 && extra > 0 && tp != 1,
        ErrorKind::Shape,
        || format!("balance needs positive experts/extra and tp!=1, got {experts}, {extra}, {tp}"),
    )?;
    need(ids.dtype.is_int(), ErrorKind::DType, || {
        format!("balance indices must be integers, got {:?}", ids.dtype)
    })?;
    need(
        ids.placement == Placement::Replicated,
        ErrorKind::Placement,
        || "balance indices must be replicated".into(),
    )?;
    let placement = if tp > 1 {
        Placement::GroupEp {
            tp,
            kind: EpPart::Routed,
        }
    } else {
        Placement::Routed
    };
    Ok(TensorType {
        shape: ids.shape.clone(),
        dtype: ids.dtype,
        placement,
    })
}

pub(crate) fn mask(x: &TensorType) -> Result<TensorType, TypeError> {
    need(x.rank() >= 2, ErrorKind::Shape, || {
        format!("a mask takes [.., Queries, Keys], got {}", x.shape)
    })?;
    floats(x, "a mask")?;
    need(whole(x, 2), ErrorKind::Placement, || {
        format!("a mask needs whole score rows, got {:?}", x.placement)
    })?;
    Ok(x.clone())
}

/// The output axis with the same elements before it.
fn moved_axis(dims: &[Dim], from: &Shape, to: &Shape, axis: u32) -> Result<Option<u32>, TypeError> {
    let before = elements(dims, &Shape(from.0[..axis as usize].to_vec()))?;
    let one = Poly::constant(1);
    let mut prefix = one.clone();
    for (b, e) in to.0.iter().enumerate() {
        let size = poly(dims, e)?;
        if prefix == before && size != one {
            return Ok(Some(b as u32));
        }
        prefix = prefix.product(&size);
    }
    Ok(None)
}

pub(crate) fn view(dims: &[Dim], v: &View, x: &TensorType) -> Result<TensorType, TypeError> {
    need(
        !matches!(
            x.placement,
            Placement::GroupEp { kind, .. } if kind.is_table()
        ) && (!matches!(
            x.placement,
            Placement::Group { outer, .. } if outer.is_table()
        ) || matches!(v, View::Slice { axis, .. } if *axis != 0)),
        ErrorKind::Placement,
        || format!("view cannot transform outer-split table {:?}", x.placement),
    )?;
    let mut out = x.clone();
    match v {
        View::Reshape(s) => {
            need(
                elements(dims, &x.shape)? == elements(dims, s)?,
                ErrorKind::Shape,
                || format!("reshape {} to {s} changes the element count", x.shape),
            )?;
            if let Placement::Split { axis, groups } = x.placement {
                let to = moved_axis(dims, &x.shape, s, axis)?;
                need(to.is_some(), ErrorKind::Placement, || {
                    format!("reshape {} to {s} breaks split axis {axis}", x.shape)
                })?;
                out.placement = Placement::Split {
                    axis: to.expect("checked"),
                    groups,
                };
            } else if let Placement::Owned { axis } = x.placement {
                let to = moved_axis(dims, &x.shape, s, axis)?;
                let kept = match to {
                    Some(b) => same(dims, &x.shape.0[axis as usize], &s.0[b as usize])?,
                    None => false,
                };
                need(kept, ErrorKind::Placement, || {
                    format!("reshape {} to {s} breaks owned axis {axis}", x.shape)
                })?;
                out.placement = Placement::Owned {
                    axis: to.expect("checked"),
                };
            } else if let Placement::Group {
                axis,
                tp,
                outer,
                groups,
            } = x.placement
            {
                let to = moved_axis(dims, &x.shape, s, axis)?;
                need(to.is_some(), ErrorKind::Placement, || {
                    format!("reshape {} to {s} breaks group axis {axis}", x.shape)
                })?;
                out.placement = Placement::Group {
                    axis: to.expect("checked"),
                    tp,
                    outer,
                    groups,
                };
            } else if matches!(x.placement, Placement::Overlap { .. }) {
                let kept =
                    !x.shape.0.is_empty() && !s.0.is_empty() && same(dims, &x.shape.0[0], &s.0[0])?;
                need(kept, ErrorKind::Placement, || {
                    format!("reshape {} to {s} breaks overlap axis 0", x.shape)
                })?;
            }
            out.shape = s.clone();
        }
        View::Slice { axis, start, len } => {
            let a = *axis as usize;
            need(a < x.rank(), ErrorKind::Shape, || {
                format!("no axis {a} in {}", x.shape)
            })?;
            let end = poly(dims, start)?.sum(&poly(dims, len)?);
            let size = poly(dims, &x.shape.0[a])?;
            let max_of = |e: &DimExpr| {
                e.value(dims, &|name| {
                    dims.iter().find(|d| d.name == name).map(|d| d.size.max())
                })
            };
            let fits = match (end.as_const(), size.as_const()) {
                (Some(e), Some(s)) => e <= s,
                (None, Some(s)) => max_of(start)
                    .zip(max_of(len))
                    .is_some_and(|(st, ln)| st.saturating_add(ln) <= s),
                _ => size.covers(&end),
            };
            need(fits, ErrorKind::Shape, || {
                format!("slice {start}+{len} runs past axis {a} of {}", x.shape)
            })?;
            need(
                !matches!(
                    x.placement,
                    Placement::Split { axis: p, .. }
                        | Placement::Owned { axis: p }
                        | Placement::Group { axis: p, .. } if p == *axis
                ) && !matches!(
                    x.placement,
                    Placement::Group { outer, .. } if outer.is_table() && *axis == 0
                ) && !matches!(x.placement, Placement::Overlap { .. } if *axis == 0),
                ErrorKind::Placement,
                || "slice along a split or owned axis".into(),
            )?;
            out.shape.0[a] = len.clone();
        }
        View::Expand { axis, to } => {
            let a = *axis as usize;
            let one = a < x.rank() && poly(dims, &x.shape.0[a])? == Poly::constant(1);
            need(one, ErrorKind::Shape, || {
                format!("axis {a} of {} is not size one", x.shape)
            })?;
            need(
                x.placement != Placement::Owned { axis: *axis },
                ErrorKind::Placement,
                || "expand along an owned axis".into(),
            )?;
            poly(dims, to)?;
            out.shape.0[a] = to.clone();
        }
        View::Concat => unreachable!("concat takes two arguments"),
        View::Permute(perm) => {
            let mut seen: Vec<u32> = perm.clone();
            seen.sort();
            need(
                seen.iter().copied().eq(0..x.rank() as u32),
                ErrorKind::Shape,
                || format!("{perm:?} does not permute {}", x.shape),
            )?;
            out.shape = Shape(
                perm.iter()
                    .map(|&i| x.shape.0[i as usize].clone())
                    .collect(),
            );
            if let Placement::Split { axis, groups } = x.placement {
                let to = perm.iter().position(|&i| i == axis).expect("checked");
                out.placement = Placement::Split {
                    axis: to as u32,
                    groups,
                };
            } else if let Placement::Owned { axis } = x.placement {
                let to = perm.iter().position(|&i| i == axis).expect("checked");
                out.placement = Placement::Owned { axis: to as u32 };
            } else if let Placement::Group {
                axis,
                tp,
                outer,
                groups,
            } = x.placement
            {
                let to = perm.iter().position(|&i| i == axis).expect("checked");
                out.placement = Placement::Group {
                    axis: to as u32,
                    tp,
                    outer,
                    groups,
                };
            } else if matches!(x.placement, Placement::Overlap { .. }) {
                need(perm.first() == Some(&0), ErrorKind::Placement, || {
                    format!("permute {perm:?} moves overlap axis 0")
                })?;
            }
        }
    }
    Ok(out)
}

pub(crate) fn concat(
    dims: &[Dim],
    a: &TensorType,
    b: &TensorType,
) -> Result<TensorType, TypeError> {
    let lead = a.rank().saturating_sub(1);
    let fits = a.rank() >= 1
        && a.rank() == b.rank()
        && same_shape(dims, &front(&a.shape, lead), &front(&b.shape, lead))?;
    need(fits, ErrorKind::Shape, || {
        format!("{} and {} differ before the last axis", a.shape, b.shape)
    })?;
    need(a.dtype == b.dtype, ErrorKind::DType, || {
        format!("concat mixes {:?} and {:?}", a.dtype, b.dtype)
    })?;
    need(
        !matches!(
            a.placement,
            Placement::GroupEp { kind, .. } if kind.is_table()
        ) && !matches!(
            a.placement,
            Placement::Group { outer, .. } if outer.is_table()
        ),
        ErrorKind::Placement,
        || "concat cannot join outer-split tables".into(),
    )?;
    let on_last = matches!(
        a.placement,
        Placement::Split { axis, .. }
            | Placement::Owned { axis }
            | Placement::Group { axis, .. } if axis == lead as u32
    ) || (lead == 0
        && (matches!(a.placement, Placement::Overlap { .. })
            || matches!(a.placement, Placement::Group { outer, .. } if outer.is_table())));
    need(
        a.placement == b.placement && !on_last,
        ErrorKind::Placement,
        || format!("concat cannot join {:?} and {:?}", a.placement, b.placement),
    )?;
    let mut out = a.clone();
    out.shape.0[lead] = a.shape.0[lead].clone() + b.shape.0[lead].clone();
    Ok(out)
}
