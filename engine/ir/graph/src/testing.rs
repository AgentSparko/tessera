//! Graph builders that tests share.

use crate::*;
use DimName::*;

/// Appends `op` on `args`, typed by `infer`.
pub fn push(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let ty = attempt(g, op.clone(), args).unwrap();
    let op_reduces = op.reduces();
    g.nodes.push(Node {
        op,
        args: args.to_vec(),
        ty,
        numerics: op_reduces.then(Numerics::default),
    });
    NodeId(g.nodes.len() as u32 - 1)
}

/// The type `infer` gives `op` on `args`.
pub(crate) fn attempt(g: &Graph, op: Op, args: &[NodeId]) -> Result<TensorType, TypeError> {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    infer(g, &op, &tys)
}

/// Appends weight `name` and its node.
pub(crate) fn weight(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty,
    });
    push(g, Op::Weight(g.weights.len() as u32 - 1), &[])
}

/// Embed, norm, MLP and residual, with chosen weight placements.
pub(crate) fn mlp_with(up_at: Placement, down_at: Placement) -> (Graph, [NodeId; 5]) {
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, 8),
        Dim::fixed(Ffn, 32),
        Dim::fixed(Vocab, 16),
    ];
    let mut g = Graph::new(dims);
    let tokens = TensorType::new([Rows], DType::U32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: tokens,
        }],
        outputs: vec![],
    });
    let t = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let e = weight(
        &mut g,
        "embed",
        TensorType::new([Vocab, Hidden], DType::F32),
    );
    let n = weight(&mut g, "norm", TensorType::new([Hidden], DType::F32));
    let up_ty = TensorType::new([Ffn, Hidden], DType::F32).placed(up_at);
    let up = weight(&mut g, "up", up_ty);
    let down_ty = TensorType::new([Hidden, Ffn], DType::F32).placed(down_at);
    let down = weight(&mut g, "down", down_ty);
    let x = push(&mut g, Op::Select(Select::Gather), &[e, t]);
    let norm = Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-5 }]));
    let h = push(&mut g, norm, &[x, n]);
    let u = push(&mut g, Op::Matmul, &[h, up]);
    let a = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::GeluTanh)])), &[u]);
    let d = push(&mut g, Op::Matmul, &[a, down]);
    (g, [t, x, h, u, d])
}

/// `mlp_with` on whole weights, plus the residual output.
pub fn mlp() -> Graph {
    let (mut g, [_, x, _, _, d]) = mlp_with(Placement::Replicated, Placement::Replicated);
    let y = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, d]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: y,
    });
    g
}
