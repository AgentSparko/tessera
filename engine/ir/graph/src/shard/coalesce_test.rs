use crate::dims::{Dim, DimExpr, DimName::*};
use crate::node::{
    Act, Composite, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Region, Role,
    Row, Select, Weight,
};
use crate::numerics::Numerics;
use crate::parts::Parts;
use crate::shard::{coalesce_moe_sums, shard};
use crate::stages::Stage;
use crate::types::{DType, TensorType};

#[test]
fn moe_coalesces_sums() {
    let mut g = Graph {
        version: crate::VERSION,
        dims: vec![
            Dim::fixed(Rows, 2),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Ffn, 4),
        ],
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
    for (i, sh) in [[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]]
        .into_iter()
        .enumerate()
    {
        let ty = TensorType::new(sh, DType::F32);
        g.weights.push(Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty: ty.clone(),
        });
        g.nodes.push(Node {
            op: Op::Weight(i as u32),
            args: vec![],
            ty,
            numerics: None,
        });
    }
    let push = |g: &mut Graph, op: Op, args: &[NodeId], sh: [crate::dims::DimName; 2]| {
        let id = NodeId(g.nodes.len() as u32);
        let numerics = op.reduces().then(Numerics::default);
        g.nodes.push(Node {
            op,
            args: args.to_vec(),
            ty: TensorType::new(sh, DType::F32),
            numerics,
        });
        id
    };
    let x = NodeId(0);
    let start = NodeId(g.nodes.len() as u32);
    let mut branches = Vec::new();
    for [uw, dw] in [[NodeId(1), NodeId(2)], [NodeId(3), NodeId(4)]] {
        let m = push(&mut g, Op::Matmul, &[x, uw], [Rows, Ffn]);
        let u = push(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Relu)])),
            &[m],
            [Rows, Ffn],
        );
        let d = push(&mut g, Op::Matmul, &[u, dw], [Rows, Hidden]);
        branches.push(push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            &[d],
            [Rows, Hidden],
        ));
    }
    let out = push(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        &branches,
        [Rows, Hidden],
    );
    let end = NodeId(g.nodes.len() as u32);
    g.regions.push(Region {
        kind: Composite::Moe,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![out],
        named: None,
    });
    let res = push(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        &[x, out],
        [Rows, Hidden],
    );
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: res,
        }],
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
    assert_eq!(count(&coalesce_moe_sums(&wired, 2)), 1);
    assert_eq!(count(&coalesce_moe_sums(&wired, 4)), 2);
}

#[test]
fn shard_argmax_rewrites_head() {
    let head_ty = TensorType::new([Vocab, Hidden], DType::F32);
    let mut g = Graph {
        version: crate::VERSION,
        dims: vec![
            Dim::fixed(Rows, 3),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Vocab, 16),
        ],
        weights: vec![Weight {
            path: vec![PathSeg::Field("head".into())],
            ty: head_ty.clone(),
        }],
        kept: vec![],
        nodes: vec![
            Node {
                op: Op::Input { entry: 0, port: 0 },
                args: vec![],
                ty: TensorType::new([Rows, Hidden], DType::F32),
                numerics: None,
            },
            Node {
                op: Op::Weight(0),
                args: vec![],
                ty: head_ty,
                numerics: None,
            },
            Node {
                op: Op::Matmul,
                args: vec![NodeId(0), NodeId(1)],
                ty: TensorType::new([Rows, Vocab], DType::F32),
                numerics: Some(Numerics::default()),
            },
            Node {
                op: Op::Select(Select::TopK { k: 1u64.into() }),
                args: vec![NodeId(2)],
                ty: TensorType::new(vec![DimExpr::Dim(Rows), DimExpr::Const(1)], DType::U32),
                numerics: None,
            },
        ],
        entries: vec![],
        regions: vec![],
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
        outputs: vec![
            Output {
                role: Role::Logits,
                node: NodeId(2),
            },
            Output {
                role: Role::Tokens,
                node: NodeId(3),
            },
        ],
    });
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
