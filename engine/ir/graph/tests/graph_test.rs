use tessera_graph::DimName::{Context, Hidden, Rows, Seqs};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, Parts,
    PathSeg, Port, Role, Row, Shape, Stage, TensorType, Weight, infer,
};

fn push(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    let ty = infer(g, &op, &tys).unwrap();
    let numerics = op.reduces().then(Numerics::default);
    g.nodes.push(Node {
        op,
        args: args.to_vec(),
        ty,
        numerics,
    });
    NodeId(g.nodes.len() as u32 - 1)
}

#[test]
fn verify_kept_and_shapes() {
    use tessera_graph::{Conv, ErrorKind, verify};
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
        Dim::fixed(Hidden, 4),
    ]);
    let row = TensorType::new([Rows, Hidden], DType::F32);
    let idx = TensorType::new([Rows], DType::U32);
    let kv = TensorType::new([Seqs, Context, Hidden], DType::F32);
    let st = TensorType::new(
        vec![DimExpr::Dim(Seqs), DimExpr::Const(3), DimExpr::Dim(Hidden)],
        DType::F32,
    );
    let port = |role, ty| Port { role, ty };
    for _ in 0..2 {
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![
                port(Role::Tokens, row.clone()),
                port(Role::Slots, idx.clone()),
                port(Role::Positions, idx.clone()),
            ],
            outputs: vec![],
        });
    }
    g.weights.push(Weight {
        path: vec![PathSeg::Field("w".into())],
        ty: TensorType::new([Hidden, Hidden], DType::F32),
    });
    g.kept = vec![kv, st];
    let x0 = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let s0 = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let p0 = push(&mut g, Op::Input { entry: 0, port: 2 }, &[]);
    let x1 = push(&mut g, Op::Input { entry: 1, port: 0 }, &[]);
    let s1 = push(&mut g, Op::Input { entry: 1, port: 1 }, &[]);
    let p1 = push(&mut g, Op::Input { entry: 1, port: 2 }, &[]);
    let w = push(&mut g, Op::Weight(0), &[]);
    push(&mut g, Op::Append(0), &[x0, s0, p0]);
    push(&mut g, Op::Append(0), &[x1, s1, p1]);
    let conv = Op::Conv(Conv {
        dilation: 1,
        state: Some(1),
        tree: false,
    });
    let c0 = push(&mut g, conv.clone(), &[x0, w, s0, p0]);
    push(&mut g, conv.clone(), &[x1, w, s1, p1]);
    g.nodes[c0.0 as usize].ty.shape =
        Shape(vec![Rows.into(), DimExpr::Const(2) + DimExpr::Const(2)]);
    verify(&g).unwrap();
    let mut dup_app = g.clone();
    push(&mut dup_app, Op::Append(0), &[x0, s0, p0]);
    assert_eq!(
        verify(&dup_app).unwrap_err().error.kind,
        ErrorKind::Reference
    );
    let mut dup_st = g.clone();
    push(&mut dup_st, conv, &[x0, w, s0, p0]);
    assert_eq!(
        verify(&dup_st).unwrap_err().error.kind,
        ErrorKind::Reference
    );
    let mut mixed = g.clone();
    mixed.kept[0] = mixed.kept[1].clone();
    let mix_conv = Op::Conv(Conv {
        dilation: 1,
        state: Some(0),
        tree: false,
    });
    push(&mut mixed, mix_conv, &[x0, w, s0, p0]);
    assert_eq!(verify(&mixed).unwrap_err().error.kind, ErrorKind::Reference);
}

#[test]
fn matmul_weights_gather() {
    use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK, Vocab};
    use tessera_graph::{
        DType, Dim, Graph, Node, NodeId, Op, PathSeg, Row, Select, Stage, TensorType, Weight,
    };

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Vocab, 32),
        Dim::fixed(Experts, 4),
        Dim::fixed(TopK, 2),
        Dim::fixed(Hidden, 64),
        Dim::fixed(Ffn, 64),
    ]);
    let emb_ty = TensorType::new([Vocab, Hidden], DType::F32);
    let lin_ty = TensorType::new([Hidden, Hidden], DType::F32);
    let exp_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    for (name, ty) in [
        ("embed", emb_ty.clone()),
        ("tied", emb_ty.clone()),
        ("dense", lin_ty.clone()),
        ("expert", exp_ty.clone()),
    ] {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty,
        });
    }
    let mut add = |op: Op, args: Vec<NodeId>, ty: TensorType| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    };
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let toks = add(
        Op::Input { entry: 0, port: 0 },
        vec![],
        TensorType::new([Rows], DType::U32),
    );
    let ids = add(
        Op::Input { entry: 0, port: 1 },
        vec![],
        TensorType::new([Rows, TopK], DType::U32),
    );
    let w_emb = add(Op::Weight(0), vec![], emb_ty.clone());
    let w_tied = add(Op::Weight(1), vec![], emb_ty);
    let w_dense = add(Op::Weight(2), vec![], lin_ty);
    let w_exp = add(Op::Weight(3), vec![], exp_ty);
    let e0 = add(Op::Select(Select::Gather), vec![w_emb, toks], x_ty.clone());
    let e1 = add(Op::Select(Select::Gather), vec![w_tied, toks], x_ty.clone());
    let x = add(Op::Row(Row(vec![Stage::Add])), vec![e0, e1], x_ty.clone());
    let h = add(Op::Matmul, vec![x, w_dense], x_ty);
    let pick_ty = TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32);
    let picked = add(Op::Select(Select::Gather), vec![w_exp, ids], pick_ty);
    add(
        Op::Matmul,
        vec![h, picked],
        TensorType::new([Rows, TopK, Ffn], DType::F32),
    );
    add(
        Op::Matmul,
        vec![h, w_tied],
        TensorType::new([Rows, Vocab], DType::F32),
    );
    assert_eq!(g.matmul_weights(), vec![false, false, true, true]);
}

#[test]
fn cached_ops_keep() {
    use tessera_graph::{GroupIndex, Qsa};

    let qsa = |block_cache| {
        Op::Qsa(Qsa {
            compress: 4,
            budget: 16,
            rotary: 8,
            theta: 1e4,
            eps: 1e-6,
            ragged: true,
            mrope: None,
            block_cache,
        })
    };
    assert!(!qsa(None).keeps() && !qsa(None).stateful());
    assert!(qsa(Some(0)).keeps() && qsa(Some(0)).stateful() && !qsa(Some(0)).recurrent());

    let gi = |raw_state, group_cache| {
        Op::GroupIndex(GroupIndex {
            ratio: 4,
            rope: 8,
            theta: 1e4,
            eps: 1e-6,
            group_topk: 4,
            candidate_topk: 16,
            raw_state,
            group_cache,
            tree: false,
        })
    };
    assert!(!gi(None, None).keeps() && !gi(None, None).stateful());
    assert!(
        gi(None, Some(1)).keeps() && gi(None, Some(1)).stateful() && !gi(None, Some(1)).recurrent()
    );
    assert!(gi(Some(0), Some(1)).keeps() && gi(Some(0), Some(1)).recurrent());
}

#[test]
fn overlap_part_windows() {
    let (p4, p6) = (Parts::even(4), Parts::even(6));
    assert_eq!(p4.overlap_part(16, 2, 1), Some((3, 6)));
    for bad in [
        p4.overlap_part(16, 3, 0),
        p6.overlap_part(896, 107, 0),
        p6.overlap_part(13, 1, 0),
        p6.overlap_part(0, 1, 0),
        Parts(vec![2, 1]).overlap_part(12, 1, 0),
    ] {
        assert!(bad.is_none());
    }
    for (whole, extra, want) in [(896, 16, 166), (896, 24, 174), (896, 106, 256), (14, 1, 4)] {
        let ws: Vec<_> = (0..6)
            .map(|r| p6.overlap_part(whole, extra, r).unwrap())
            .collect();
        assert_eq!((ws[0].0, ws[5].0 + ws[5].1), (0, whole));
        assert!(ws.iter().all(|&(_, c)| c == want));
        assert!(
            ws.windows(2)
                .all(|w| w[0].0 + w[0].1 >= w[1].0 + extra as usize)
        );
        assert!(ws.windows(3).all(|w| w[2].0 >= w[0].0 + w[0].1));
    }
}

#[test]
fn overlap_balance_after_route() {
    use tessera_graph::DimName::{Experts, Ffn, TopK};
    use tessera_graph::{MoeShard, Select, shard_mode};

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 16),
        Dim::fixed(Experts, 16),
        Dim::fixed(TopK, 2),
        Dim::fixed(Ffn, 8),
    ]);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("down".into())],
        ty: TensorType::new([Experts, Hidden, Ffn], DType::F32),
    });
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, TopK, Ffn], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Experts], DType::F32),
            },
        ],
        outputs: Vec::new(),
    });
    let h = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let scores = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let w_down = push(&mut g, Op::Weight(0), &[]);
    let ids = push(
        &mut g,
        Op::Select(Select::TopK { k: TopK.into() }),
        &[scores],
    );
    let picked = push(&mut g, Op::Select(Select::Take), &[scores, ids]);
    let unit = push(&mut g, Op::Row(Row(vec![Stage::UnitSum])), &[picked]);
    let scaled = push(&mut g, Op::Row(Row(vec![Stage::Scale(2.5)])), &[unit]);
    let w_pick = push(&mut g, Op::Select(Select::Gather), &[w_down, ids]);
    let out_exp = push(&mut g, Op::Matmul, &[h, w_pick]);
    let mixed = push(&mut g, Op::Mix(1), &[out_exp, scaled]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: mixed,
    });

    let sharded = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::EpBal(2)).unwrap();
    let at = |f: &dyn Fn(&Op) -> bool| sharded.graph.nodes.iter().position(|n| f(&n.op));
    let scale_pos = at(&|op| *op == Op::Row(Row(vec![Stage::Scale(2.5)]))).expect("scale node");
    let bal_pos = at(&|op| matches!(op, Op::Select(Select::Balance { .. }))).expect("balance node");
    let gather_pos = at(&|op| *op == Op::Select(Select::Gather)).expect("gather node");
    assert!(
        scale_pos < bal_pos && bal_pos < gather_pos,
        "expected scale ({scale_pos}) < balance ({bal_pos}) < gather ({gather_pos})"
    );
}

#[test]
fn own_ple_unshards() {
    use tessera_graph::{MoeShard, Placement, own_rows, own_rows_attn, shard_with};
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let wt = TensorType::new([Hidden, Hidden], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 1024)]);
    let p = |role| Port {
        role,
        ty: ty.clone(),
    };
    let inputs = vec![p(Role::Tokens), p(Role::Ple)];
    let outputs = vec![Output {
        role: Role::Logits,
        node: NodeId(10),
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    let w = |i| Weight {
        path: vec![PathSeg::Index(i)],
        ty: wt.clone(),
    };
    g.weights = (0..3).map(w).collect();
    let rw = |s| Op::Row(Row(vec![s]));
    let nd = |(op, a): (Op, &[u32])| Node {
        numerics: op.reduces().then(Numerics::default),
        ty: if matches!(op, Op::Weight(_)) {
            wt.clone()
        } else {
            ty.clone()
        },
        args: a.iter().copied().map(NodeId).collect(),
        op,
    };
    let ops: [(Op, &[u32]); 11] = [
        (Op::Input { entry: 0, port: 0 }, &[]),
        (Op::Input { entry: 0, port: 1 }, &[]),
        (Op::Weight(0), &[]),
        (Op::Weight(1), &[]),
        (Op::Weight(2), &[]),
        (Op::Matmul, &[0, 2]),
        (rw(Stage::Act(Act::Silu)), &[5]),
        (Op::Matmul, &[6, 3]),
        (rw(Stage::Add), &[0, 7]),
        (Op::Matmul, &[1, 4]),
        (rw(Stage::Add), &[8, 9]),
    ];
    g.nodes = ops.into_iter().map(nd).collect();
    let s = shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp, 0).unwrap();
    let (s, ag, ow) = (s.graph, rw(Stage::AllGather), rw(Stage::OwnRows));
    let (sp, oa) = (Placement::split(0), own_rows_attn(&s).unwrap());
    let has = |x: &Graph, o: &Op| x.nodes.iter().any(|k| k.op == *o);
    let pw = |x: &Graph| x.weights[2].ty.placement;
    assert!(pw(&s) == sp && pw(&own_rows(&s).unwrap()) == sp && pw(&oa) == Placement::Replicated);
    assert!(has(&s, &ag) && !has(&oa, &ag) && has(&oa, &ow));
}
