use crate::dims::{Dim, DimName::*};
use crate::node::{
    Act, Composite, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Region, Role,
    Row, Weight,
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
fn gathers_coalesce_tp4_tp6() {
    use crate::dims::DimExpr;
    use crate::shard::{MoeShard, shard_with};
    // Graph matching Kimi MoE and MLA sibling projections.
    let build = |w0_n: u64, w1_n: u64, act_first: bool, kind: Composite| {
        let mut g = Graph {
            version: crate::VERSION,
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
        let add_w = |g: &mut Graph, i: u32, n: u64, k: u64| {
            let ty = TensorType::new(vec![DimExpr::Const(n), DimExpr::Const(k)], DType::F32);
            g.weights.push(Weight {
                path: vec![PathSeg::Index(i)],
                ty: ty.clone(),
            });
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op: Op::Weight(i),
                args: vec![],
                ty,
                numerics: None,
            });
            id
        };
        let w0 = add_w(&mut g, 0, w0_n, 7168);
        let w1 = add_w(&mut g, 1, w1_n, 7168);
        let x = NodeId(0);
        let start = NodeId(g.nodes.len() as u32);
        let push = |g: &mut Graph, op: Op, args: Vec<NodeId>, cols: u64| {
            let id = NodeId(g.nodes.len() as u32);
            let numerics = op.reduces().then(Numerics::default);
            g.nodes.push(Node {
                op,
                args,
                ty: TensorType::new(vec![DimExpr::Dim(Rows), DimExpr::Const(cols)], DType::F32),
                numerics,
            });
            id
        };
        let m0 = push(&mut g, Op::Matmul, vec![x, w0], w0_n);
        let a0 = if act_first {
            push(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
                vec![m0],
                w0_n,
            )
        } else {
            m0
        };
        let m1 = push(&mut g, Op::Matmul, vec![x, w1], w1_n);
        // Consumer uses both after gathering (concat -> replicated output).
        let out = push(
            &mut g,
            Op::View(crate::node::View::Concat),
            vec![a0, m1],
            w0_n + w1_n,
        );
        let end = NodeId(g.nodes.len() as u32);
        g.regions.push(Region {
            kind,
            start,
            end,
            inputs: g.reads(start, end),
            outputs: vec![out],
            named: None,
        });
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Logits,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
            outputs: vec![Output {
                role: Role::Logits,
                node: out,
            }],
        });
        g
    };
    let count_ag = |gr: &Graph| {
        gr.nodes
            .iter()
            .filter(|n| n.op == Op::Row(Row(vec![Stage::AllGather])))
            .count()
    };
    let shares_32 = |_: u32, _: &[usize], _: usize, c: usize| c.is_multiple_of(32);
    for ranks in [4usize, 6] {
        let parts = Parts::even(ranks);
        // MoE: router (896) + down_proj (3584)
        let moe = build(896, 3584, true, Composite::Moe);
        let s_moe = shard_with(&moe, &parts, &shares_32, MoeShard::Ep, 3_500_000).unwrap();
        assert_eq!(
            count_ag(&s_moe.graph),
            1,
            "MoE TP={ranks} should coalesce to 1 AG"
        );
        // MLA: q_a (1536) + kv_a (576)
        let mla = build(1536, 576, false, Composite::Attention);
        let s_mla = shard_with(&mla, &parts, &shares_32, MoeShard::Ep, 3_500_000).unwrap();
        assert_eq!(
            count_ag(&s_mla.graph),
            1,
            "MLA TP={ranks} should coalesce to 1 AG"
        );
        // Exported sibling gathers stay uncoalesced to keep output pins.
        let mut exp = build(1536, 576, false, Composite::Attention);
        let (m0, m1) = (NodeId(3), NodeId(4));
        exp.nodes.pop();
        exp.regions[0].end = NodeId(exp.nodes.len() as u32);
        exp.regions[0].outputs = vec![m0, m1];
        exp.entries[0].outputs = vec![
            Output {
                role: Role::Logits,
                node: m0,
            },
            Output {
                role: Role::Logits,
                node: m1,
            },
        ];
        let s_exp = shard_with(&exp, &parts, &shares_32, MoeShard::Ep, 3_500_000).unwrap();
        assert_eq!(count_ag(&s_exp.graph), 2, "exported AGs must not coalesce");
    }
}
