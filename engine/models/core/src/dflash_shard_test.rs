use super::dflash_shard::{adopt_split, insert_stage, shard_topk, split_weight};
use tessera_graph::{
    Composite, DType::F32, Dim, DimName::Rows, NodeId, Op, Parts, PathSeg::Field, Region,
    Row as GRow, Stage, TensorType as TT, verify,
};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role};

fn allow_all(_: u32, _: &[usize], _: usize, _: usize) -> bool {
    true
}

#[test]
fn shard_topk_tail() {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let x_ty = TT::new(vec![Rows.into(), 64u64.into()], F32);
    let [x] = m.entry(
        Forward,
        [Port {
            role: Role::Logits,
            ty: x_ty,
        }],
    );
    let w_ty = TT::new(vec![157_184u64.into(), 64u64.into()], F32);
    let w = m.weight(&[Field("head".into())], w_ty);
    let mut g = m.finish([(Role::Tokens, &x.matmul(&Linear::of(w)).top_k(1u64))]);
    let mm = NodeId(g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32);
    let end = NodeId(g.nodes.len() as u32);
    let topk = NodeId(end.0 - 1);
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
    let parts = Parts::even(4);
    let mut tried = g.clone();
    assert!(split_weight(&mut tried, g.node(mm).args[1], 0));
    insert_stage(&mut tried, mm, Stage::AllGather);
    assert!(adopt_split(&mut g, tried, &parts, &allow_all));
    shard_topk(&mut g, &parts, &allow_all);
    verify(&g).unwrap();
    let ag: Vec<_> = g
        .nodes
        .iter()
        .filter(|n| n.op == Op::Row(GRow(vec![Stage::AllGather])))
        .collect();
    let d = |i: usize| ag[1].ty.shape.0[i].value(&g.dims, &|_| None);
    assert_eq!((ag.len(), d(1), d(2)), (2, Some(2), Some(4)));
}
