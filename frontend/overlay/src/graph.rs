//! Graph-level low-rank and spectral overlays on matmul weights.

use std::collections::HashMap;
use tessera_engine::graph::{
    DType, DimExpr, ErrorKind, Graph, Node, NodeId, Numerics, Op, PathSeg, Placement, Row, Shape,
    Stage, TensorType, TypeError, VerifyError, Weight, infer, verify,
};

/// One graph-level low-rank or spectral overlay on a matmul weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GraphOverlay {
    /// LoRA branch `y + scale * B(A x)`.
    LowRank { weight: u32, rank: u32, scale: f32 },
    /// Spectral branch on matmul output or input side.
    Spectral {
        weight: u32,
        rank: u32,
        alpha: f32,
        right: bool,
    },
}

#[derive(Clone, Copy)]
struct Planned {
    spec: GraphOverlay,
    first: u32,
    second: u32,
}

fn push_node(
    out: &mut Graph,
    op: Op,
    args: Vec<NodeId>,
    numerics: Option<Numerics>,
) -> Result<NodeId, VerifyError> {
    let arg_tys: Vec<TensorType> = args
        .iter()
        .map(|a| out.nodes[a.0 as usize].ty.clone())
        .collect();
    let refs: Vec<&TensorType> = arg_tys.iter().collect();
    let ty = infer(out, &op, &refs).map_err(|error| VerifyError {
        node: Some(out.nodes.len() as u32),
        error,
    })?;
    let id = NodeId(out.nodes.len() as u32);
    out.nodes.push(Node {
        op,
        args,
        ty,
        numerics,
    });
    Ok(id)
}

/// Appends `base + coeff * second(first(input))` onto `out`.
fn push_branch(
    out: &mut Graph,
    base: NodeId,
    input: NodeId,
    weights: [u32; 2],
    coeff: f32,
    numerics: Option<Numerics>,
) -> Result<NodeId, VerifyError> {
    let w1 = push_node(out, Op::Weight(weights[0]), Vec::new(), None)?;
    let mid = push_node(out, Op::Matmul, vec![input, w1], numerics)?;
    let w2 = push_node(out, Op::Weight(weights[1]), Vec::new(), None)?;
    let delta = push_node(out, Op::Matmul, vec![mid, w2], numerics)?;
    let row = Op::Row(Row(vec![Stage::Scale(coeff), Stage::Add]));
    push_node(out, row, vec![delta, base], None)
}

/// A graph-level error of `kind`.
fn top(kind: ErrorKind, message: String) -> VerifyError {
    let error = TypeError { kind, message };
    VerifyError { node: None, error }
}

/// Fixed `[N, K]` dimensions of a 2D weight in `g`.
fn weight_dims(g: &Graph, weight: u32) -> Result<[u64; 2], VerifyError> {
    use ErrorKind::{Reference, Shape};
    let w = g
        .weights
        .get(weight as usize)
        .ok_or_else(|| top(Reference, format!("overlay weight {weight} missing")))?;
    if w.ty.shape.rank() != 2 {
        return Err(top(Shape, format!("overlay weight {weight} is not 2D")));
    }
    let size = |axis: usize, name: &str| {
        let p = w.ty.shape.0[axis].poly(&g.dims);
        let p = p.map_err(|d| top(Reference, format!("undeclared dimension {d:?}")))?;
        p.as_const()
            .ok_or_else(|| top(Shape, format!("weight {weight} {name} not constant")))
    };
    Ok([size(0, "N")?, size(1, "K")?])
}

/// Appends one overlay weight entry to `out.weights`.
fn push_weight(out: &mut Graph, base: &[PathSeg], slot: u32, field: &str, dims: [u64; 2]) -> u32 {
    let mut path = base.to_vec();
    path.push(PathSeg::Field("overlay".into()));
    path.push(PathSeg::Index(slot));
    path.push(PathSeg::Field(field.into()));
    let id = out.weights.len() as u32;
    out.weights.push(Weight {
        path,
        ty: TensorType {
            shape: Shape(vec![DimExpr::Const(dims[0]), DimExpr::Const(dims[1])]),
            dtype: DType::F32,
            placement: Placement::Replicated,
        },
    });
    id
}

/// Rewrites `g` to apply `overlays` on matmuls reading targeted weights.
pub fn apply_overlays(g: &Graph, overlays: &[GraphOverlay]) -> Result<Graph, VerifyError> {
    if overlays.is_empty() {
        return Ok(g.clone());
    }
    let mut out = Graph {
        version: g.version,
        dims: g.dims.clone(),
        weights: g.weights.clone(),
        kept: g.kept.clone(),
        nodes: Vec::with_capacity(g.nodes.len() + overlays.len() * 5),
        regions: g.regions.clone(),
        entries: g.entries.clone(),
    };

    let mut by_weight: HashMap<u32, Vec<Planned>> = HashMap::new();
    for &spec in overlays {
        let (w, rank, coeff, names, d1, d2) = match spec {
            GraphOverlay::LowRank {
                weight,
                rank,
                scale,
            } => {
                let [n, k] = weight_dims(g, weight)?;
                (
                    weight,
                    rank,
                    scale,
                    ["a", "b"],
                    [u64::from(rank), k],
                    [n, u64::from(rank)],
                )
            }
            GraphOverlay::Spectral {
                weight,
                rank,
                alpha,
                right,
            } => {
                let [n, k] = weight_dims(g, weight)?;
                let d = if right { k } else { n };
                (
                    weight,
                    rank,
                    alpha,
                    ["qt", "q"],
                    [u64::from(rank), d],
                    [d, u64::from(rank)],
                )
            }
        };
        if rank == 0 {
            return Err(top(ErrorKind::Value, "overlay rank is 0".into()));
        }
        if !coeff.is_finite() {
            let message = format!("overlay scale {coeff} is not finite");
            return Err(top(ErrorKind::Value, message));
        }
        let slot = by_weight.get(&w).map_or(0, Vec::len) as u32;
        let base_path = g.weights[w as usize].path.clone();
        let first = push_weight(&mut out, &base_path, slot, names[0], d1);
        let second = push_weight(&mut out, &base_path, slot, names[1], d2);
        by_weight.entry(w).or_default().push(Planned {
            spec,
            first,
            second,
        });
    }

    let weight_of: Vec<Option<u32>> = g
        .nodes
        .iter()
        .map(|n| match n.op {
            Op::Weight(w) => Some(w),
            _ => None,
        })
        .collect();
    let mut map = vec![NodeId(0); g.nodes.len()];
    let mut first_of = vec![NodeId(0); g.nodes.len()];
    let mut last_of = vec![NodeId(0); g.nodes.len()];

    for (i, n) in g.nodes.iter().enumerate() {
        let start = NodeId(out.nodes.len() as u32);
        let mut args: Vec<NodeId> = n.args.iter().map(|a| map[a.0 as usize]).collect();
        let target = (n.op == Op::Matmul)
            .then(|| weight_of[n.args[1].0 as usize])
            .flatten()
            .and_then(|w| by_weight.get(&w));
        if let Some(list) = target {
            let mut x = args[0];
            for p in list {
                if let GraphOverlay::Spectral {
                    alpha, right: true, ..
                } = p.spec
                {
                    let ws = [p.first, p.second];
                    x = push_branch(&mut out, x, x, ws, alpha, n.numerics)?;
                }
            }
            args[0] = x;
            let mut y = push_node(&mut out, Op::Matmul, args, n.numerics)?;
            for p in list {
                let ws = [p.first, p.second];
                match p.spec {
                    GraphOverlay::LowRank { scale, .. } => {
                        y = push_branch(&mut out, y, x, ws, scale, n.numerics)?;
                    }
                    GraphOverlay::Spectral {
                        alpha,
                        right: false,
                        ..
                    } => {
                        y = push_branch(&mut out, y, y, ws, alpha, n.numerics)?;
                    }
                    GraphOverlay::Spectral { right: true, .. } => {}
                }
            }
            map[i] = y;
        } else {
            map[i] = push_node(&mut out, n.op.clone(), args, n.numerics)?;
        }
        first_of[i] = start;
        last_of[i] = NodeId(out.nodes.len() as u32);
    }

    for entry in &mut out.entries {
        for o in &mut entry.outputs {
            o.node = map[o.node.0 as usize];
        }
    }
    let regions = std::mem::take(&mut out.regions);
    for mut r in regions {
        r.start = first_of[r.start.0 as usize];
        r.end = last_of[r.end.0 as usize - 1];
        for o in &mut r.outputs {
            *o = map[o.0 as usize];
        }
        r.inputs = out.reads(r.start, r.end);
        out.regions.push(r);
    }
    verify(&out)?;
    Ok(out)
}
