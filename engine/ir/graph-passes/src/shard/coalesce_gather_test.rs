use crate::shard::{MoeShard, shard_with};
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Port, Region, Role, Row, Stage, TensorType, View, Weight,
};

#[test]
fn gathers_coalesce() {
    let build = |w0_n: u64, w1_n: u64, act_first: bool, kind: Composite| {
        let mut g = Graph {
            version: tessera_graph::VERSION,
            dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 7168)],
            weights: vec![],
            kept: vec![],
            nodes: vec![Node {
                op: Op::Input { entry: 0, port: 0 },
                args: vec![],
                ty: TensorType::new([Rows, Hidden], DType::F32),
                numerics: None,
            }],
            entries: vec![],
            regions: vec![],
        };
        let mut add_w = |i: u32, n: u64| {
            let ty = TensorType::new(vec![DimExpr::Const(n), DimExpr::Const(7168)], DType::F32);
            g.weights.push(Weight { path: vec![PathSeg::Index(i)], ty: ty.clone() });
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node { op: Op::Weight(i), args: vec![], ty, numerics: None });
            id
        };
        let (w0, w1, x, start) = (add_w(0, w0_n), add_w(1, w1_n), NodeId(0), NodeId(3));
        let mut push = |op: Op, args: Vec<NodeId>, cols: u64| {
            let id = NodeId(g.nodes.len() as u32);
            let numerics = op.reduces().then(Numerics::default);
            g.nodes.push(Node { op, args, ty: TensorType::new(vec![DimExpr::Dim(Rows), DimExpr::Const(cols)], DType::F32), numerics });
            id
        };
        let m0 = push(Op::Matmul, vec![x, w0], w0_n);
        let a0 = if act_first { push(Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])), vec![m0], w0_n) } else { m0 };
        let m1 = push(Op::Matmul, vec![x, w1], w1_n);
        let out = push(Op::View(View::Concat), vec![a0, m1], w0_n + w1_n);
        let end = NodeId(g.nodes.len() as u32);
        let reads = g.reads(start, end);
        g.regions.push(Region::new(kind, [start, end], reads, vec![out]));
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port { role: Role::Logits, ty: TensorType::new([Rows, Hidden], DType::F32) }],
            outputs: vec![Output { role: Role::Logits, node: out }],
        });
        g
    };
    let count_ag = |gr: &Graph| gr.nodes.iter().filter(|n| n.op == Op::Row(Row(vec![Stage::AllGather]))).count();
    let shares_32 = |_: u32, _: &[usize], _: usize, c: usize| c.is_multiple_of(32);
    for ranks in [4usize, 6] {
        let parts = Parts::even(ranks);
        for (w0, w1, act, kind) in [(896, 3584, true, Composite::Moe), (1536, 576, false, Composite::Attention)] {
            let s = shard_with(&build(w0, w1, act, kind), &parts, &shares_32, MoeShard::Ep, 3_500_000).unwrap();
            assert_eq!(count_ag(&s.graph), 1);
        }
        // Exported sibling AllGathers keep separate entry outputs.
        let mut exp = build(1536, 576, false, Composite::Attention);
        let (n0, n1) = (NodeId(3), NodeId(4));
        exp.regions[0].outputs = vec![n0, n1];
        exp.entries[0].outputs = vec![
            Output { role: Role::Logits, node: n0 },
            Output { role: Role::Logits, node: n1 },
        ];
        let s_exp = shard_with(&exp, &parts, &shares_32, MoeShard::Ep, 3_500_000).unwrap();
        assert_eq!(count_ag(&s_exp.graph), 2);
    }
}
