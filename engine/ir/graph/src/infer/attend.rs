//! Typing rules for attention and its optional arguments.

use crate::dims::{Dim, DimExpr, Shape};
use crate::infer::{
    ErrorKind, TypeError, finite, front, groups, key_lists, need, poly, row_ids, same, same_shape,
    side, valued,
};
use crate::node::{Attend, CacheComp, DualAttend, Graph, Hca, PoolKv, SparseIndex};
use crate::types::{DType, Placement, TensorType};

/// Keys match values, heads group, split by query head.
pub(crate) fn heads_fit(
    dims: &[Dim],
    [q, k, v]: [&TensorType; 3],
    q_heads: usize,
    kv_axis: usize,
    ragged: bool,
) -> Result<(), TypeError> {
    // Values may be narrower than keys, as in MLA.
    need(
        same_shape(
            dims,
            &front(&k.shape, kv_axis + 1),
            &front(&v.shape, kv_axis + 1),
        )?,
        ErrorKind::Shape,
        || format!("keys {} and values {} differ", k.shape, v.shape),
    )?;
    let kv_heads = groups(
        dims,
        &q.shape.0[q_heads],
        &k.shape.0[kv_axis],
        "query",
        "key",
    )?;
    need(
        q.dtype.is_float() && q.dtype == k.dtype && k.dtype == v.dtype,
        ErrorKind::DType,
        || "attention needs one float dtype".into(),
    )?;
    let p = [q.placement, k.placement, v.placement];
    let split = matches!(
        p,
        [
            Placement::Split {
                axis: aq,
                groups: gq
            },
            Placement::Split {
                axis: ak,
                groups: gk
            },
            Placement::Split {
                axis: av,
                groups: gv
            },
        ] if aq == q_heads as u32
            && ak == kv_axis as u32
            && av == kv_axis as u32
            && gq == gk
            && gk == gv
    );
    // One key head serves query heads split any way.
    let shared = kv_heads == Some(1)
        && p[1..] == [Placement::Replicated; 2]
        && matches!(p[0], Placement::Split { axis, .. } if axis == q_heads as u32);
    // Replicated caches serve owned query rows directly.
    let owned = ragged
        && p == [
            Placement::Owned { axis: 0 },
            Placement::Replicated,
            Placement::Replicated,
        ];
    need(
        p == [Placement::Replicated; 3] || split || shared || owned,
        ErrorKind::Placement,
        || format!("attention needs whole or head-split tensors, got {p:?}"),
    )
}

pub(crate) fn attend(
    dims: &[Dim],
    op: &Attend,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (q, k, v) = (a[0], a[1], a[2]);
    let (q_heads, kv_axis) = if op.packed() {
        need(
            a[..3].iter().all(|t| t.rank() == 3),
            ErrorKind::Shape,
            || "packed attention takes [Rows, Heads, HeadDim] tensors".into(),
        )?;
        for axis in [0, 2] {
            need(
                same(dims, &q.shape.0[axis], &k.shape.0[axis])?,
                ErrorKind::Shape,
                || {
                    format!(
                        "queries {} and keys {} differ on axis {axis}",
                        q.shape, k.shape
                    )
                },
            )?;
        }
        let b = a[3];
        let b_fit = b.rank() == 2
            && same(dims, &b.shape.0[0], &q.shape.0[0])?
            && poly(dims, &b.shape.0[1])?.as_const() == Some(2);
        need(b_fit, ErrorKind::Shape, || {
            format!("bounds {} must be [Rows, 2] for {}", b.shape, q.shape)
        })?;
        need(b.dtype.is_int(), ErrorKind::DType, || {
            format!("bounds must be integers, got {:?}", b.dtype)
        })?;
        need(
            b.placement == Placement::Replicated,
            ErrorKind::Placement,
            || "bounds must be replicated".into(),
        )?;
        (1, 1)
    } else if op.ragged {
        need(
            q.rank() == 3 && k.rank() == 4 && v.rank() == 4,
            ErrorKind::Shape,
            || "ragged attention takes [Rows, Heads, HeadDim] queries over kept rows".into(),
        )?;
        need(
            same(dims, &q.shape.0[2], &k.shape.0[3])?,
            ErrorKind::Shape,
            || {
                format!(
                    "queries {} and keys {} differ in head width",
                    q.shape, k.shape
                )
            },
        )?;
        row_ids(dims, &q.shape, a[3], a[4])?;
        (1, 2)
    } else {
        need(
            a[..3].iter().all(|t| t.rank() == 4),
            ErrorKind::Shape,
            || "attention takes [Seqs, Context, Heads, HeadDim] tensors".into(),
        )?;
        for axis in [0, 3] {
            need(
                same(dims, &q.shape.0[axis], &k.shape.0[axis])?,
                ErrorKind::Shape,
                || {
                    format!(
                        "queries {} and keys {} differ on axis {axis}",
                        q.shape, k.shape
                    )
                },
            )?;
        }
        (2, 2)
    };
    heads_fit(dims, [q, k, v], q_heads, kv_axis, op.ragged)?;
    if let Some(i) = op.ids_arg() {
        key_lists(dims, a[i], q, q_heads)?;
    }
    if let Some(i) = op.sinks_arg() {
        let s = a[i];
        if s.rank() == 1 {
            let ok = same(dims, &s.shape.0[0], &q.shape.0[q_heads])?;
            need(ok, ErrorKind::Shape, || {
                format!("sinks {} vs {}", s.shape, q.shape)
            })?;
            let want = match q.placement {
                Placement::Split { axis, groups } if axis == q_heads as u32 => {
                    Placement::Split { axis: 0, groups }
                }
                _ => Placement::Replicated,
            };
            need(s.placement == want, ErrorKind::Placement, || {
                format!("sinks {:?} want {want:?}", s.placement)
            })?;
            let d_ok = s.dtype.is_float() && s.dtype == q.dtype;
            need(d_ok, ErrorKind::DType, || "sink dtype mismatch".into())?;
        } else {
            per_head(dims, "sinks", s, q, q_heads + 1)?;
        }
    }
    if let Some(i) = op.rel_bias_arg() {
        per_head(dims, "relative bias", a[i], q, q_heads + 2)?;
    }
    if let Some(i) = op.tree_meta_arg() {
        let m = a[i];
        let fits = m.rank() == 2
            && same(dims, &m.shape.0[0], &q.shape.0[0])?
            && poly(dims, &m.shape.0[1])?.as_const() == Some(3);
        need(fits, ErrorKind::Shape, || {
            format!("tree_meta {} must be [Rows, 3] for {}", m.shape, q.shape)
        })?;
        crate::infer::side(
            "tree_meta",
            m,
            crate::types::DType::U32,
            Placement::Replicated,
        )?;
    }
    if let Some(i) = op.slot_bias_arg() {
        let b = a[i];
        let fits = b.rank() == 3 && same_shape(dims, &b.shape, &front(&k.shape, 3))?;
        need(fits, ErrorKind::Shape, || {
            format!("slot_bias {} must match key lead {}", b.shape, k.shape)
        })?;
        // Whole bias serves split heads. Lowering cuts each share.
        let split = matches!(k.placement, Placement::Split { axis, .. } if axis == kv_axis as u32);
        let want = if split && b.placement == Placement::Replicated {
            Placement::Replicated
        } else {
            k.placement
        };
        side("slot_bias", b, DType::F32, want)?;
    }
    Ok(valued(q, v))
}

/// `t` leads with each query row and head.
fn per_head(
    dims: &[Dim],
    what: &str,
    t: &TensorType,
    q: &TensorType,
    rank: usize,
) -> Result<(), TypeError> {
    let lead = q.rank() - 1;
    let fits =
        t.rank() == rank && same_shape(dims, &front(&t.shape, lead), &front(&q.shape, lead))?;
    need(fits, ErrorKind::Shape, || {
        format!("{what} {} vs {}", t.shape, q.shape)
    })?;
    let d_ok = t.dtype.is_float() && t.dtype == q.dtype;
    need(d_ok, ErrorKind::DType, || format!("{what} dtype mismatch"))?;
    need(t.placement == q.placement, ErrorKind::Placement, || {
        format!("{what} {:?} want {:?}", t.placement, q.placement)
    })
}

/// Selective state-space recurrence over whole sequences.
pub(crate) fn ssm(dims: &[Dim], a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (x, b, c) = (a[0], a[1], a[2]);
    let fits = [x, b, c].iter().all(|t| t.rank() == 4)
        && same_shape(dims, &b.shape, &c.shape)?
        && same_shape(dims, &front(&x.shape, 2), &front(&b.shape, 2))?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "ssm takes [Seqs, Context, Heads, Dim] and [.., Groups, State], got {}, {}, {}",
            x.shape, b.shape, c.shape
        )
    })?;
    heads_fit(dims, [x, b, c], 2, 2, false)?;
    ssm_gates(dims, x, [a[3], a[4]], 3)?;
    Ok(x.clone())
}

/// Ragged selective state-space recurrence with kept per-slot state.
pub(crate) fn ssm_rows(
    dims: &[Dim],
    kept: &TensorType,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (x, b, c) = (a[0], a[1], a[2]);
    let fits = [x, b, c].iter().all(|t| t.rank() == 3)
        && kept.rank() == 4
        && same_shape(dims, &b.shape, &c.shape)?
        && same(dims, &x.shape.0[0], &b.shape.0[0])?
        && same(dims, &kept.shape.0[1], &x.shape.0[1])?
        && same(dims, &kept.shape.0[2], &b.shape.0[2])?
        && same(dims, &kept.shape.0[3], &x.shape.0[2])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "ragged ssm takes [Rows, H, P], [Rows, G, N] and [Seqs, H, N, P], got {}, {}, {}, {}",
            x.shape, b.shape, c.shape, kept.shape
        )
    })?;
    let base = groups(dims, &x.shape.0[1], &b.shape.0[1], "ssm", "group")?;
    need(
        x.dtype.is_float() && x.dtype == b.dtype && b.dtype == c.dtype && kept.dtype == DType::F32,
        ErrorKind::DType,
        || "ragged ssm needs matching floats and f32 state".into(),
    )?;
    let p = [x.placement, b.placement, c.placement, kept.placement];
    let split = matches!(
        x.placement,
        Placement::Split { axis: 1, groups } if p == [Placement::Split { axis: 1, groups }; 4]
    );
    let shared = base == Some(1)
        && matches!(x.placement, Placement::Split { axis: 1, .. })
        && kept.placement == x.placement
        && b.placement == Placement::Replicated
        && c.placement == Placement::Replicated;
    need(
        p == [Placement::Replicated; 4] || split || shared,
        ErrorKind::Placement,
        || format!("ragged ssm needs whole or head-split tensors, got {p:?}"),
    )?;
    ssm_gates(dims, x, [a[3], a[4]], 2)?;
    row_ids(dims, &x.shape, a[5], a[6])?;
    Ok(x.clone())
}

fn ssm_gates(
    dims: &[Dim],
    x: &TensorType,
    gates: [&TensorType; 2],
    lead: usize,
) -> Result<(), TypeError> {
    let base = front(&x.shape, lead);
    for gate in gates {
        need(
            same_shape(dims, &gate.shape, &base)?,
            ErrorKind::Shape,
            || format!("ssm gate {} does not match {}", gate.shape, x.shape),
        )?;
        side("ssm gates", gate, x.dtype, x.placement)?;
    }
    Ok(())
}

pub(crate) fn hca(g: &Graph, h: Hca, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    finite(h.scale, "hca scale")?;
    finite(h.eps, "hca norm eps")?;
    let valid = h.ratio > 0 && h.window > 0 && h.rope.is_multiple_of(2);
    need(valid, ErrorKind::Shape, || {
        "hca requires positive ratio, window, and even rope".into()
    })?;
    let (q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks) =
        (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    let ragged = h.state.is_some();
    let lead = if ragged { 1 } else { 2 };
    let (head_ax, dim_ax) = (lead, lead + 1);
    let rope_half = DimExpr::Const((h.rope / 2) as u64);
    let fits = q.rank() == lead + 2
        && swa.rank() == 4
        && c_kv.rank() == lead + 1
        && c_sc.rank() == lead + 1
        && ape.rank() == 2
        && norm.rank() == 1
        && cos.rank() == 2
        && sin.rank() == 2
        && sinks.rank() == 1
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&c_kv.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&c_sc.shape, lead))?
        && same(&g.dims, &swa.shape.0[2], &DimExpr::Const(1))?
        && same(&g.dims, &swa.shape.0[3], &q.shape.0[dim_ax])?
        && same(&g.dims, &c_kv.shape.0[lead], &q.shape.0[dim_ax])?
        && same(&g.dims, &c_sc.shape.0[lead], &q.shape.0[dim_ax])?
        && same(&g.dims, &ape.shape.0[0], &DimExpr::Const(h.ratio as u64))?
        && same(&g.dims, &ape.shape.0[1], &q.shape.0[dim_ax])?
        && same(&g.dims, &norm.shape.0[0], &q.shape.0[dim_ax])?
        && same_shape(&g.dims, &cos.shape, &sin.shape)?
        && same(&g.dims, &cos.shape.0[1], &rope_half)?
        && same(&g.dims, &sinks.shape.0[0], &q.shape.0[head_ax])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "hca shapes mismatch: q={}, swa={}, c_kv={}, c_sc={}, ape={}, norm={}, sinks={}",
            q.shape, swa.shape, c_kv.shape, c_sc.shape, ape.shape, norm.shape, sinks.shape
        )
    })?;
    let head_dim = poly(&g.dims, &q.shape.0[dim_ax])?.as_const();
    need(
        head_dim.is_some_and(|d| u64::from(h.rope) <= d),
        ErrorKind::Shape,
        || format!("hca rope {} exceeds head_dim {}", h.rope, q.shape.0[dim_ax]),
    )?;
    if !ragged {
        need(
            same_shape(&g.dims, &front(&q.shape, 2), &front(&swa.shape, 2))?,
            ErrorKind::Shape,
            || format!("hca swa lead {} != q lead {}", swa.shape, q.shape),
        )?;
    }
    let floats = [q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks]
        .iter()
        .all(|t| t.dtype.is_float());
    need(floats, ErrorKind::DType, || {
        "hca requires float inputs".into()
    })?;
    let expected_sinks = match q.placement {
        Placement::Replicated => Placement::Replicated,
        Placement::Split { axis, groups } if axis == head_ax as u32 => {
            Placement::Split { axis: 0, groups }
        }
        other => {
            return Err(TypeError {
                kind: ErrorKind::Placement,
                message: format!("hca q placement {other:?} unsupported"),
            });
        }
    };
    let repl_ok = [swa, c_kv, c_sc, ape, norm, cos, sin]
        .iter()
        .all(|t| t.placement == Placement::Replicated);
    need(
        repl_ok && sinks.placement == expected_sinks,
        ErrorKind::Placement,
        || {
            format!(
                "hca placement mismatch: q={:?}, sinks={:?}",
                q.placement, sinks.placement
            )
        },
    )?;
    let max_blocks = if let Some(idx) = h.state {
        let st = g.kept.get(idx as usize).ok_or_else(|| TypeError {
            kind: ErrorKind::Reference,
            message: "hca kept state index out of range".into(),
        })?;
        let min_rows = 2 * u64::from(h.ratio);
        need(st.rank() == 3, ErrorKind::Shape, || {
            format!(
                "hca kept state requires [Seqs, >={min_rows}, HeadDim], got {}",
                st.shape
            )
        })?;
        let st_rows = poly(&g.dims, &st.shape.0[1])?.as_const();
        let state_ok = st.dtype == DType::F32
            && st.placement == Placement::Replicated
            && same(&g.dims, &st.shape.0[0], &swa.shape.0[0])?
            && st_rows.is_some_and(|r| r >= min_rows)
            && same(&g.dims, &st.shape.0[2], &q.shape.0[dim_ax])?;
        need(state_ok, ErrorKind::Shape, || {
            format!(
                "hca kept state requires [Seqs, >={min_rows}, HeadDim], got {}",
                st.shape
            )
        })?;
        row_ids(&g.dims, &c_kv.shape, a[9], a[10])?;
        st_rows.expect("checked") - min_rows
    } else {
        let max_ctx = q.shape.0[1]
            .value(&g.dims, &|n| {
                g.dims.iter().find(|d| d.name == n).map(|d| d.size.max())
            })
            .unwrap_or(0);
        max_ctx / u64::from(h.ratio)
    };
    if h.rope > 0 && max_blocks > 0 {
        let need_pos = (max_blocks - 1) * u64::from(h.ratio) + 1;
        let cos_ok = poly(&g.dims, &cos.shape.0[0])?
            .as_const()
            .is_some_and(|n| n >= need_pos)
            || (!ragged && same(&g.dims, &cos.shape.0[0], &q.shape.0[1])?);
        need(cos_ok, ErrorKind::Shape, || {
            format!(
                "hca rope table {} needs at least {need_pos} rows",
                cos.shape.0[0]
            )
        })?;
    }
    Ok(q.clone())
}

fn scaled_dim(d: &DimExpr, ratio: u32) -> DimExpr {
    DimExpr::Mul(
        Box::new(d.clone()),
        Box::new(DimExpr::Const(u64::from(ratio))),
    )
}

/// Validates softmax-gated KV pooling in forward or ragged mode.
pub(crate) fn pool_kv(g: &Graph, p: PoolKv, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    finite(p.eps, "pool_kv norm eps")?;
    need(p.ratio > 0, ErrorKind::Value, || {
        "pool_kv ratio must be positive".into()
    })?;
    let (kv, gate, norm) = (a[0], a[1], a[2]);
    let lead = if p.state.is_some() { 1 } else { 2 };
    let fits = kv.rank() == lead + 1
        && same_shape(&g.dims, &kv.shape, &gate.shape)?
        && norm.rank() == 1
        && same(&g.dims, &norm.shape.0[0], &kv.shape.0[lead])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "pool_kv shapes mismatch: kv={}, gate={}, norm={}",
            kv.shape, gate.shape, norm.shape
        )
    })?;
    need(
        [kv, gate, norm]
            .iter()
            .all(|t| t.dtype.is_float() && t.placement == Placement::Replicated),
        ErrorKind::DType,
        || "pool_kv requires replicated float inputs".into(),
    )?;
    if let Some(idx) = p.state {
        let st = g
            .kept
            .get(idx as usize)
            .ok_or_else(|| ErrorKind::Reference.err("pool_kv kept state index out of range"))?;
        let ok = st.rank() == 3
            && st.dtype == DType::F32
            && st.placement == Placement::Replicated
            && same(
                &g.dims,
                &st.shape.0[1],
                &DimExpr::Const(2 * u64::from(p.ratio)),
            )?
            && same(&g.dims, &st.shape.0[2], &kv.shape.0[lead])?;
        need(ok, ErrorKind::Shape, || {
            format!("pool_kv state {} invalid", st.shape)
        })?;
        row_ids(&g.dims, &kv.shape, a[3], a[4])?;
    }
    Ok(kv.clone())
}

/// Validates conditional compressed-row writes into a paged kept cache.
pub(crate) fn cache_comp(
    g: &Graph,
    c: CacheComp,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    need(c.ratio > 0, ErrorKind::Value, || {
        "cache_comp ratio must be positive".into()
    })?;
    let kept = g
        .kept
        .get(c.kept as usize)
        .ok_or_else(|| ErrorKind::Reference.err("cache_comp kept index out of range"))?;
    let (rows, slots, pos) = (a[0], a[1], a[2]);
    let fits = rows.rank() == 2
        && kept.rank() == 3
        && same(
            &g.dims,
            &scaled_dim(&kept.shape.0[2], c.ratio),
            &rows.shape.0[1],
        )?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "cache_comp rows {} do not fit kept {}",
            rows.shape, kept.shape
        )
    })?;
    row_ids(&g.dims, &rows.shape, slots, pos)?;
    need(
        rows.dtype == kept.dtype
            && rows.dtype.is_float()
            && rows.placement == Placement::Replicated
            && kept.placement == Placement::Replicated,
        ErrorKind::DType,
        || "cache_comp requires replicated matching float types".into(),
    )?;
    Ok(kept.clone())
}

/// Validates the sparse ReLU MQA indexer with optional candidate blocks.
pub(crate) fn sparse_index(
    g: &Graph,
    s: SparseIndex,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let cfg_ok =
        s.ratio > 0 && s.topk > 0 && ((s.cand_topk == 0 && !s.has_cand) || s.block_size > 0);
    need(cfg_ok, ErrorKind::Value, || {
        "invalid sparse_index parameters".into()
    })?;
    let (q, w, k) = (a[0], a[1], a[2]);
    let lead = if s.ragged { 1 } else { 2 };
    let k_dim_ok = k.rank() == 3
        && if s.ragged {
            same(
                &g.dims,
                &scaled_dim(&k.shape.0[2], s.ratio),
                &q.shape.0[lead + 1],
            )?
        } else {
            same_shape(&g.dims, &front(&k.shape, 2), &front(&q.shape, 2))?
                && same(&g.dims, &k.shape.0[2], &q.shape.0[lead + 1])?
        };
    let fits = q.rank() == lead + 2
        && w.rank() == lead + 1
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&w.shape, lead))?
        && same(&g.dims, &q.shape.0[lead], &w.shape.0[lead])?
        && k_dim_ok;
    need(fits, ErrorKind::Shape, || {
        format!(
            "sparse_index shapes mismatch: q={}, w={}, k={}",
            q.shape, w.shape, k.shape
        )
    })?;
    let want = if s.ragged && q.placement == (Placement::Owned { axis: 0 }) {
        Placement::Owned { axis: 0 }
    } else {
        Placement::Replicated
    };
    need(
        [q, w]
            .iter()
            .all(|t| t.dtype.is_float() && t.placement == want)
            && k.dtype.is_float()
            && k.placement == Placement::Replicated,
        ErrorKind::DType,
        || "sparse_index requires replicated or owned float inputs".into(),
    )?;
    if s.has_cand {
        let cand = a[3];
        let ok = cand.rank() == lead + 1
            && same_shape(&g.dims, &front(&cand.shape, lead), &front(&q.shape, lead))?;
        need(ok, ErrorKind::Shape, || {
            format!("sparse_index cand {} mismatch", cand.shape)
        })?;
        side("sparse_index cand", cand, DType::U32, want)?;
    }
    if s.ragged {
        let base = 3 + usize::from(s.has_cand);
        row_ids(&g.dims, &q.shape, a[base], a[base + 1])?;
    }
    let mut out = front(&q.shape, lead).0;
    out.push(DimExpr::Const(s.out_len()));
    Ok(TensorType {
        shape: Shape(out),
        dtype: DType::U32,
        placement: want,
    })
}

/// Validates shared-softmax attention over SWA keys, picked keys, sinks.
pub(crate) fn dual_attend(
    g: &Graph,
    d: DualAttend,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    finite(d.scale, "dual_attend scale")?;
    need(d.window > 0 && d.ratio > 0, ErrorKind::Value, || {
        "dual_attend requires positive window and ratio".into()
    })?;
    let (q, swa, comp, ids, sinks) = (a[0], a[1], a[2], a[3], a[4]);
    let lead = if d.ragged { 1 } else { 2 };
    let (head_ax, dim_ax) = (lead, lead + 1);
    let comp_ok = comp.rank() == 3
        && if d.ragged {
            same(&g.dims, &swa.shape.0[0], &comp.shape.0[0])?
                && same(&g.dims, &swa.shape.0[1], &comp.shape.0[1])?
                && same(
                    &g.dims,
                    &scaled_dim(&comp.shape.0[2], d.ratio),
                    &q.shape.0[dim_ax],
                )?
        } else {
            same_shape(&g.dims, &front(&comp.shape, 2), &front(&q.shape, 2))?
                && same(&g.dims, &comp.shape.0[2], &q.shape.0[dim_ax])?
        };
    let fits = q.rank() == lead + 2
        && swa.rank() == 4
        && sinks.rank() == 1
        && same(&g.dims, &swa.shape.0[2], &DimExpr::Const(1))?
        && same(&g.dims, &swa.shape.0[3], &q.shape.0[dim_ax])?
        && same(&g.dims, &sinks.shape.0[0], &q.shape.0[head_ax])?
        && (d.ragged || same_shape(&g.dims, &front(&swa.shape, 2), &front(&q.shape, 2))?)
        && comp_ok;
    need(fits, ErrorKind::Shape, || {
        format!(
            "dual_attend mismatch: q={}, swa={}, comp={}, sinks={}",
            q.shape, swa.shape, comp.shape, sinks.shape
        )
    })?;
    key_lists(&g.dims, ids, q, lead)?;
    need(
        [q, swa, comp, sinks].iter().all(|t| t.dtype.is_float()),
        ErrorKind::DType,
        || "dual_attend requires float inputs".into(),
    )?;
    let want_sinks = match q.placement {
        Placement::Replicated => Placement::Replicated,
        Placement::Split { axis, groups } if axis == head_ax as u32 => {
            Placement::Split { axis: 0, groups }
        }
        other => {
            return Err(ErrorKind::Placement.err(format!("dual_attend q {other:?} unsupported")));
        }
    };
    need(
        swa.placement == Placement::Replicated
            && comp.placement == Placement::Replicated
            && sinks.placement == want_sinks,
        ErrorKind::Placement,
        || {
            format!(
                "dual_attend placement mismatch: q={:?}, sinks={:?}",
                q.placement, sinks.placement
            )
        },
    )?;
    if d.ragged {
        row_ids(&g.dims, &q.shape, a[5], a[6])?;
    }
    Ok(q.clone())
}
