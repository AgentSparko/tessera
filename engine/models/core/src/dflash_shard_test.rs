use super::dflash_shard::{adopt_split, insert_stage, shard, shard_topk, split_weight};
use tessera_graph::{
    Composite, DType::F32, Dim, DimName::Rows, Node, NodeId, Op, Parts, PathSeg::Field, Placement,
    Region, Row as GRow, Stage, TensorType as TT, verify,
};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role};

fn allow_all(_: u32, _: &[usize], _: usize, _: usize) -> bool {
    true
}

#[test]
fn shard_topk_tail() {
    let ty = |r| TT::new(vec![r, 64u64.into()], F32);
    let port = || {
        [Port {
            role: Role::Logits,
            ty: ty(Rows.into()),
        }]
    };
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let [x] = m.entry(Forward, port());
    let w = m.weight(&[Field("head".into())], ty(157_184u64.into()));
    let mut g = m.finish([(Role::Tokens, &x.matmul(&Linear::of(w)).top_k(1u64))]);
    let mm = NodeId(g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32);
    let (end, topk) = (
        NodeId(g.nodes.len() as u32),
        NodeId(g.nodes.len() as u32 - 1),
    );
    let inputs = g.reads(mm, end);
    g.regions.push(Region {
        kind: Composite::Model,
        start: mm,
        end,
        inputs,
        outputs: vec![topk],
        named: None,
    });
    verify(&g).unwrap();
    let (parts, mut tried) = (Parts::even(4), g.clone());
    assert!(split_weight(&mut tried, g.node(mm).args[1], 0));
    insert_stage(&mut tried, mm, Stage::AllGather);
    assert!(adopt_split(&mut g, tried, &parts, &allow_all));
    shard_topk(&mut g, &parts, &allow_all);
    verify(&g).unwrap();
    let is_ag = |n: &&Node| n.op == Op::Row(GRow(vec![Stage::AllGather]));
    let ag: Vec<_> = g.nodes.iter().filter(is_ag).collect();
    let d = |i: usize| ag[1].ty.shape.0[i].value(&g.dims, &|_| None);
    assert_eq!((ag.len(), d(1), d(2)), (2, Some(2), Some(4)));
    let m2 = Model::new(vec![Dim::bounded(Rows, 8)]);
    let [x2] = m2.entry(Forward, port());
    let kw = Linear::of(m2.weight(&[Field("kernel_projection".into())], ty(16u64.into())));
    let g2 = m2.finish([(Role::Logits, &x2.matmul(&kw).add(&x2.matmul(&kw)))]);
    let sg = shard(&g2, &parts, &allow_all).unwrap().graph;
    assert!(matches!(
        sg.weights[0].ty.placement,
        Placement::Split { axis: 0, .. }
    ));
    assert_eq!(sg.nodes.iter().filter(is_ag).count(), 2);
}
