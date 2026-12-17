//! Picked expert graphs with explicit ids.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Numerics, Op, Output, PathSeg, Port,
    Role, Row, Select, Shape, Stage, TensorType, View, Weight, infer,
};
use tessera_trace::{Linears, Model, Weights};

/// Appends a two-input logits forward entry.
pub fn push_picked_entry(g: &mut Graph, x: Port, ids: Port, out: NodeId) {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![x, ids],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
}

/// Appends `op` over `args`, typed by the rules.
pub fn push_typed(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    let ty = infer(g, &op, &tys).expect("typed node");
    let numerics = op.reduces().then(Numerics::default);
    let id = push_node(g, op, args.to_vec(), ty);
    g.nodes[id.0 as usize].numerics = numerics;
    id
}

/// Picked expert matmuls over ids, gated and rotated or plain.
pub fn picked_ffn(
    max_rows: u64,
    [experts, top_k, hidden, ffn]: [u64; 4],
    gated: bool,
    turned: bool,
) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Experts, experts),
        Dim::fixed(TopK, top_k),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(Ffn, ffn),
    ]);
    let w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let ids_ty = TensorType::new([Rows, TopK], DType::U32);
    let pick_ty = TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32);
    let out_ty = TensorType::new([Rows, TopK, Ffn], DType::F32);
    let su_ty = TensorType::new([Rows, TopK, Hidden], DType::F32);
    let input = |port| Op::Input { entry: 0, port };
    let x_in = push_node(&mut g, input(0), vec![], x_ty.clone());
    let scale = Op::Row(Row(vec![Stage::Scale(1.0)]));
    let x = push_node(&mut g, scale, vec![x_in], x_ty.clone());
    let ids = push_node(&mut g, input(1), vec![], ids_ty.clone());
    // A rotated pick needs one x row per expert slot.
    let x_exp = if turned {
        let (rows, one) = (DimExpr::from(Rows), DimExpr::Const(1));
        let (hidden_d, top) = (DimExpr::from(Hidden), DimExpr::Const(top_k));
        let flat = push_node(
            &mut g,
            Op::View(View::Reshape(Shape(vec![
                rows.clone(),
                one.clone(),
                hidden_d.clone(),
            ]))),
            vec![x],
            TensorType::new(
                vec![rows.clone(), one.clone(), hidden_d.clone()],
                DType::F32,
            ),
        );
        push_node(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: top.clone(),
            }),
            vec![flat],
            TensorType::new(
                vec![rows.clone(), top.clone(), hidden_d.clone()],
                DType::F32,
            ),
        )
    } else {
        x
    };
    let project = |g: &mut Graph, name: &str| {
        let idx = g.weights.len() as u32;
        let path = vec![PathSeg::Field(name.into())];
        let ty = w_ty.clone();
        g.weights.push(Weight { path, ty });
        let w = push_node(g, Op::Weight(idx), vec![], w_ty.clone());
        let gather = || Op::Select(Select::Gather);
        let pick = push_node(g, gather(), vec![w, ids], pick_ty.clone());
        if !turned {
            return push_node(g, Op::Matmul, vec![x_exp, pick], out_ty.clone());
        }
        let side = |g: &mut Graph, name: String, shape: Shape, out: TensorType| {
            let idx = g.weights.len() as u32;
            let path = vec![PathSeg::Field(name)];
            let ty = TensorType::new(shape, DType::F32);
            g.weights.push(Weight {
                path,
                ty: ty.clone(),
            });
            let w = push_node(g, Op::Weight(idx), vec![], ty);
            push_node(g, gather(), vec![w, ids], out)
        };
        let su = side(
            g,
            format!("{name}_su"),
            Shape(vec![Experts.into(), Hidden.into()]),
            su_ty.clone(),
        );
        let sv = side(
            g,
            format!("{name}_sv"),
            Shape(vec![Experts.into(), Ffn.into()]),
            out_ty.clone(),
        );
        let mul = || Op::Row(Row(vec![Stage::Mul]));
        let turn = || Op::Row(Row(vec![Stage::Hadamard { block: 128 }]));
        let xs = push_node(g, mul(), vec![x_exp, su], su_ty.clone());
        let xr = push_node(g, turn(), vec![xs], su_ty.clone());
        let mm = push_node(g, Op::Matmul, vec![xr, pick], out_ty.clone());
        let yr = push_node(g, turn(), vec![mm], out_ty.clone());
        push_node(g, mul(), vec![yr, sv], out_ty.clone())
    };
    let mut out = project(&mut g, "gate");
    if gated {
        let up = project(&mut g, "up");
        let silu = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
        let act = push_node(&mut g, silu, vec![out], out_ty.clone());
        out = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![act, up],
            out_ty,
        );
    }
    push_picked_entry(
        &mut g,
        Port {
            role: Role::Tokens,
            ty: x_ty,
        },
        Port {
            role: Role::Picks,
            ty: ids_ty,
        },
        out,
    );
    g
}

/// The work around picked expert rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickKind {
    /// One picked projection.
    Plain,
    /// SiLU of a gate projection times an up projection.
    Gated,
    /// One down projection per pick, mixed by gate weights.
    Mix,
}

/// Picked expert projections from `k` inputs to `n` outputs.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PickedRows {
    pub kind: PickKind,
    pub experts: u64,
    pub top_k: u64,
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
}

/// The graph `spec` names, traced through `Model::pick`.
pub fn picked_rows(spec: &PickedRows) -> Graph {
    let mix = spec.kind == PickKind::Mix;
    let (inner, outer) = if mix { (Ffn, Hidden) } else { (Hidden, Ffn) };
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Experts, spec.experts),
        Dim::fixed(TopK, spec.top_k),
        Dim::fixed(inner, spec.k),
        Dim::fixed(outer, spec.n),
    ]);
    let w_shape = [Experts.into(), inner.into(), outer.into()];
    let first = if mix { "down" } else { "gate" };
    let declare =
        |name: &str| Linears::declare(&m, &mut vec![PathSeg::Field(name.into())], &w_shape);
    let wg = declare(first);
    let wu = (spec.kind == PickKind::Gated).then(|| declare("up"));
    let port = |role, ty| Port { role, ty };
    let x_ty = if mix {
        TensorType::new([Rows, TopK, Ffn], DType::F32)
    } else {
        TensorType::new([Rows, Hidden], DType::F32)
    };
    let mut ports = vec![
        port(Role::Tokens, x_ty),
        port(Role::Picks, TensorType::new([Rows, TopK], DType::U32)),
    ];
    if mix {
        ports.push(port(
            Role::Tokens,
            TensorType::new([Rows, TopK], DType::F32),
        ));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let gates = mix.then(|| ins[2].scale(1.0));
    let first = x.matmul_rows(&m.pick(&wg, &ins[1]));
    let out = match (wu, gates) {
        (Some(up), None) => first
            .act(Act::Silu)
            .mul(&x.matmul_rows(&m.pick(&up, &ins[1]))),
        (None, Some(gates)) => first.mix(1, &gates),
        (None, None) => first,
        (Some(_), Some(_)) => panic!("a gated mix"),
    };
    m.finish([(Role::Logits, &out)])
}
