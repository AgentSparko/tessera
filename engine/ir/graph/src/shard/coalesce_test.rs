use crate::dims::{Dim, DimName::*};
use crate::node::{
    Act, Composite, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Region, Role, Row,
    Select, Weight,
};
use crate::parts::Parts;
use crate::shard::{coalesce_moe_sums, shard};
use crate::stages::Stage;
use crate::types::{DType, TensorType};
use crate::verify_test::push;

/// A `[Rows, Hidden]` input, then one node per weight.
fn graph(dims: Vec<Dim>, weights: Vec<Weight>) -> Graph {
    let mut g = Graph::new(dims);
    g.weights = weights;
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
        outputs: vec![],
    });
    push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    for w in 0..g.weights.len() as u32 {
        push(&mut g, Op::Weight(w), &[]);
    }
    g
}

#[test]
fn moe_coalesces_sums() {
    let dims = vec![
        Dim::fixed(Rows, 2),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 4),
    ];
    let shapes = [[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]];
    let weight = |(i, sh): (usize, [_; 2])| Weight {
        path: vec![PathSeg::Index(i as u32)],
        ty: TensorType::new(sh, DType::F32),
    };
    let mut g = graph(dims, shapes.into_iter().enumerate().map(weight).collect());
    let row = |s| Op::Row(Row(vec![s]));
    let x = NodeId(0);
    let start = NodeId(g.nodes.len() as u32);
    let mut branches = Vec::new();
    for [uw, dw] in [[NodeId(1), NodeId(2)], [NodeId(3), NodeId(4)]] {
        let m = push(&mut g, Op::Matmul, &[x, uw]);
        let u = push(&mut g, row(Stage::Act(Act::Relu)), &[m]);
        let d = push(&mut g, Op::Matmul, &[u, dw]);
        branches.push(push(&mut g, row(Stage::Rms { eps: 1e-6 }), &[d]));
    }
    let out = push(&mut g, row(Stage::Add), &branches);
    let end = NodeId(g.nodes.len() as u32);
    g.regions.push(Region {
        kind: Composite::Moe,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![out],
        named: None,
    });
    let res = push(&mut g, row(Stage::Add), &[x, out]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: res,
    });
    let s = shard(&g, &Parts::even(2)).unwrap();
    let count = |gr: &Graph| {
        gr.nodes
            .iter()
            .filter(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])))
            .count()
    };
    assert_eq!(count(&s.graph), 2);
    // Unresolved wire is declined until pinned.
    assert_eq!(count(&coalesce_moe_sums(&s.graph, 2)), 2);
    let wired = s.graph.wired(DType::F32);
    assert_eq!(count(&coalesce_moe_sums(&wired, 1)), 2);
    assert_eq!(count(&coalesce_moe_sums(&wired, 2)), 1);
    assert_eq!(count(&coalesce_moe_sums(&wired, 3)), 1);
    assert_eq!(count(&coalesce_moe_sums(&wired, 4)), 1);
}

#[test]
fn shard_argmax_rewrites_head() {
    let dims = vec![
        Dim::fixed(Rows, 3),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Vocab, 16),
    ];
    let head = Weight {
        path: vec![PathSeg::Field("head".into())],
        ty: TensorType::new([Vocab, Hidden], DType::F32),
    };
    let mut g = graph(dims, vec![head]);
    let logits = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
    let top = Op::Select(Select::TopK { k: 1u64.into() });
    let tokens = push(&mut g, top, &[logits]);
    for (role, node) in [(Role::Logits, logits), (Role::Tokens, tokens)] {
        g.entries[0].outputs.push(Output { role, node });
    }
    let s = shard(&g, &Parts::even(4)).unwrap().graph;
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let logits_n = s.node(s.entries[0].outputs[0].node);
    assert_eq!(logits_n.op, ag);
    assert_eq!(logits_n.ty.shape.0, vec![Rows.into(), Vocab.into()]);
    let tok_id = s.entries[0].outputs[1].node;
    let mut small_ag = 0usize;
    let mut full_ag = 0usize;
    let mut stack = vec![tok_id];
    let mut seen = vec![false; s.nodes.len()];
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id.0 as usize], true) {
            continue;
        }
        let n = s.node(id);
        if n.op == ag {
            let dims: Vec<_> =
                n.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&s.dims, &|_| None))
                    .collect();
            if dims == [Some(3), Some(2), Some(4)] {
                small_ag += 1;
            } else {
                full_ag += 1;
            }
        }
        stack.extend(n.args.iter().copied());
    }
    assert_eq!((small_ag, full_ag), (1, 0));
}
