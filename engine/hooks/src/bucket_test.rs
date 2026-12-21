use super::{context_bucket, row_bucket};

#[test]
fn buckets_round_up() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
    for n in 1..=9 {
        assert_eq!(row_bucket(n), n);
    }
    // 32 slots of MTP-2 verify plan 96 rows, not 128.
    let rows = [
        0, 10, 12, 13, 64, 65, 96, 97, 250, 257, 2049, 3073, 5391, 6145,
    ];
    let want = [
        1, 12, 12, 16, 64, 96, 96, 128, 256, 512, 3072, 4096, 6144, 8192,
    ];
    for (n, want) in rows.into_iter().zip(want) {
        assert_eq!(row_bucket(n), want, "{n}");
    }
}

fn sharded_branch(seg: tessera_graph::PathSeg) -> tessera_graph::Graph {
    use tessera_graph::{Act, DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, Parts, PathSeg, Port, Role, Row, Stage, TensorType, Weight};
    use tessera_graph_passes::{MoeShard, shard_with};
    let act = TensorType::new([DimName::Rows, DimName::Hidden], DType::F32);
    let wt = TensorType::new([DimName::Hidden, DimName::Hidden], DType::F32);
    let mut g = Graph::new(vec![
        Dim::bounded(DimName::Rows, 8),
        Dim::fixed(DimName::Hidden, 1024),
    ]);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: act.clone(),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(9),
        }],
    });
    g.weights = [PathSeg::Index(0), PathSeg::Index(1), seg]
        .into_iter()
        .map(|p| Weight {
            path: vec![p],
            ty: wt.clone(),
        })
        .collect();
    let row = |s| Op::Row(Row(vec![s]));
    let mut push = |op: Op, a: &[u32]| {
        let id = g.nodes.len() as u32;
        let ty = if matches!(op, Op::Weight(_)) {
            wt.clone()
        } else {
            act.clone()
        };
        g.nodes.push(Node {
            numerics: op.reduces().then(Numerics::default),
            ty,
            args: a.iter().copied().map(NodeId).collect(),
            op,
        });
        id
    };
    let (x, w0, w1, w2) = (
        push(Op::Input { entry: 0, port: 0 }, &[]),
        push(Op::Weight(0), &[]),
        push(Op::Weight(1), &[]),
        push(Op::Weight(2), &[]),
    );
    let h = push(Op::Matmul, &[x, w0]);
    let a = push(row(Stage::Act(Act::Silu)), &[h]);
    let d = push(Op::Matmul, &[a, w1]);
    let r = push(row(Stage::Add), &[x, d]);
    let q = push(Op::Matmul, &[x, w2]);
    let _ = push(row(Stage::Add), &[r, q]);
    shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp, 0)
        .unwrap()
        .graph
}

#[test]
fn own_unshard_opt_in() {
    use tessera_graph::{Op, PathSeg, Placement, Row, Stage};
    use tessera_graph_passes::{own_rows_attn, own_rows_attn_with};
    let mut knobs = tessera_lower::Knobs::default();
    assert_eq!(super::own_unshard_elems(&knobs), 0);
    knobs.parse("shard:own_unshard_elems=1048576").unwrap();
    let cap = super::own_unshard_elems(&knobs);
    assert_eq!(cap, 1_048_576);
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let body = sharded_branch(PathSeg::Index(2));
    assert_eq!(body.weights[2].ty.placement, Placement::split(0));
    assert!(body.nodes.iter().any(|n| n.op == ag));
    let off = own_rows_attn(&body).unwrap();
    assert_eq!(off.weights[2].ty.placement, Placement::split(0));
    assert!(off.nodes.iter().any(|n| n.op == ag));
    let below = own_rows_attn_with(&body, cap - 1).unwrap();
    assert_eq!(below.weights[2].ty.placement, Placement::split(0));
    let ok = own_rows_attn_with(&body, cap).unwrap();
    assert_eq!(ok.weights[2].ty.placement, Placement::Replicated);
    assert!(ok.nodes.iter().all(|n| n.op != ag));
    let mut head = body;
    head.weights[2].path = vec![PathSeg::Field("head".into())];
    assert_eq!(head.weights[2].ty.placement, Placement::split(0));
    let hd = own_rows_attn_with(&head, usize::MAX).unwrap();
    assert_eq!(hd.weights[2].ty.placement, Placement::split(0));
}

#[test]
#[rustfmt::skip]
fn yoco_split_buckets() {
    let f = |n, p, c| super::yoco_tail_split(n, 0, p, c);
    let c = (16384, 2413, 64);
    for (n, p, w) in [(1420,0,64),(4972,0,2924),(4972,2048,64),(7997,0,3901),(7997,4096,64),(8700,0,2556),(8700,6144,64),(16384,0,4096),(16384,12288,64),(33129,16384,2413),(43238,32768,2413),(43238,40825,64),(48700,32768,3644),(48700,45056,64)] { assert_eq!(f(n, p, c), w); }
    assert_eq!(f(43238, 32768, (16384, 0, 64)), 64);
}
