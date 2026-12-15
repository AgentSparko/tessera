use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{
    Act, Attend, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, HALF_ROWS, Mask, Node,
    NodeId, Numerics, Op, Output, Parts, PathSeg, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight, shard, split_batch, trim,
};

#[test]
fn splits_sharded_step() {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 16),
        Dim::bounded(Context, 32),
        Dim::fixed(Hidden, 16),
        Dim::fixed(Heads, 2),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
    ]);
    let w_ty = TensorType::new([Hidden, Hidden], DType::F32);
    for name in ["wq", "wk", "wv", "wo"] {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: w_ty.clone(),
        });
    }
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    g.kept.push(kept_ty.clone());
    g.kept.push(kept_ty.clone());
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
        outputs: Vec::new(),
    });
    let add = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType, num: bool| {
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: num.then(Numerics::default),
        });
        NodeId(g.nodes.len() as u32 - 1)
    };
    let rh = TensorType::new([Rows, Hidden], DType::F32);
    let x = add(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        rh.clone(),
        false,
    );
    let slots = add(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        TensorType::new([Rows], DType::U32),
        false,
    );
    let pos = add(
        &mut g,
        Op::Input { entry: 0, port: 2 },
        vec![],
        TensorType::new([Rows], DType::U32),
        false,
    );
    let r_start = NodeId(g.nodes.len() as u32);
    let wq = add(&mut g, Op::Weight(0), vec![], w_ty.clone(), false);
    let wk = add(&mut g, Op::Weight(1), vec![], w_ty.clone(), false);
    let wv = add(&mut g, Op::Weight(2), vec![], w_ty.clone(), false);
    let wo = add(&mut g, Op::Weight(3), vec![], w_ty, false);
    let q = add(&mut g, Op::Matmul, vec![x, wq], rh.clone(), true);
    let k = add(&mut g, Op::Matmul, vec![x, wk], rh.clone(), true);
    let v = add(&mut g, Op::Matmul, vec![x, wv], rh.clone(), true);
    let qh_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let kh_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let qh = add(
        &mut g,
        Op::View(View::Reshape(Shape::from([Rows, Heads, HeadDim]))),
        vec![q],
        qh_ty.clone(),
        false,
    );
    let kh = add(
        &mut g,
        Op::View(View::Reshape(Shape::from([Rows, KvHeads, HeadDim]))),
        vec![k],
        kh_ty.clone(),
        false,
    );
    let vh = add(
        &mut g,
        Op::View(View::Reshape(Shape::from([Rows, KvHeads, HeadDim]))),
        vec![v],
        kh_ty,
        false,
    );
    let ka = add(
        &mut g,
        Op::Append(0),
        vec![kh, slots, pos],
        kept_ty.clone(),
        false,
    );
    let va = add(&mut g, Op::Append(1), vec![vh, slots, pos], kept_ty, false);
    let att = add(
        &mut g,
        Op::Attend(Attend {
            mask: Mask::Causal,
            scale: 0.25,
            picked: false,
            ragged: true,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        }),
        vec![qh, ka, va, slots, pos],
        qh_ty,
        true,
    );
    let flat = add(
        &mut g,
        Op::View(View::Reshape(Shape::from([Rows, Hidden]))),
        vec![att],
        rh.clone(),
        false,
    );
    let proj = add(&mut g, Op::Matmul, vec![flat, wo], rh.clone(), true);
    let out = add(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![x, proj],
        rh.clone(),
        false,
    );
    let r_end = NodeId(g.nodes.len() as u32);
    let act = add(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![out],
        rh,
        false,
    );
    g.regions.push(Region {
        kind: Composite::Attention,
        start: r_start,
        end: r_end,
        inputs: g.reads(r_start, r_end),
        outputs: vec![out],
        named: None,
    });
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: act,
    });
    let base = trim(&g, 0).expect("trim");
    let sharded = shard(&base, &Parts::even(2)).expect("shard").graph;
    let split = split_batch(&sharded, 0).expect("split_batch");
    assert!(split.dims.iter().any(|d| d.name == HALF_ROWS));
    let ars = split
        .nodes
        .iter()
        .filter(|n| matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count();
    assert_eq!(ars, 2);
    assert_eq!(
        split.nodes.iter().filter(|n| n.op == Op::Append(0)).count(),
        2
    );
    assert_eq!(
        split
            .regions
            .iter()
            .filter(|r| r.kind == Composite::Attention)
            .count(),
        2
    );
    assert_eq!(
        split.entries[0].inputs[0].ty.shape.0[0],
        DimExpr::Const(2) * DimExpr::Dim(HALF_ROWS)
    );
}

#[test]
fn verify_kept_and_shapes() {
    use tessera_graph::{Conv, ErrorKind, infer, verify};
    let push = |g: &mut Graph, op: Op, args: &[NodeId]| -> NodeId {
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
    };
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
    let mut add = |op: Op, args: Vec<NodeId>, ty: TensorType| {
        let num = op.reduces();
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: num.then(Numerics::default),
        });
        NodeId(g.nodes.len() as u32 - 1)
    };
    let h = add(
        Op::Input { entry: 0, port: 0 },
        vec![],
        TensorType::new([Rows, TopK, Ffn], DType::F32),
    );
    let scores = add(
        Op::Input { entry: 0, port: 1 },
        vec![],
        TensorType::new([Rows, Experts], DType::F32),
    );
    let w_down = add(
        Op::Weight(0),
        vec![],
        TensorType::new([Experts, Hidden, Ffn], DType::F32),
    );
    let ids = add(
        Op::Select(Select::TopK { k: TopK.into() }),
        vec![scores],
        TensorType::new([Rows, TopK], DType::U32),
    );
    let picked = add(
        Op::Select(Select::Take),
        vec![scores, ids],
        TensorType::new([Rows, TopK], DType::F32),
    );
    let unit = add(
        Op::Row(Row(vec![Stage::UnitSum])),
        vec![picked],
        TensorType::new([Rows, TopK], DType::F32),
    );
    let scaled = add(
        Op::Row(Row(vec![Stage::Scale(2.5)])),
        vec![unit],
        TensorType::new([Rows, TopK], DType::F32),
    );
    let w_pick = add(
        Op::Select(Select::Gather),
        vec![w_down, ids],
        TensorType::new([Rows, TopK, Hidden, Ffn], DType::F32),
    );
    let out_exp = add(
        Op::Matmul,
        vec![h, w_pick],
        TensorType::new([Rows, TopK, Hidden], DType::F32),
    );
    let mixed = add(
        Op::Mix(1),
        vec![out_exp, scaled],
        TensorType::new([Rows, Hidden], DType::F32),
    );
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: mixed,
    });

    let sharded = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::EpBal(2)).unwrap();
    let scale_pos = sharded
        .graph
        .nodes
        .iter()
        .position(|n| n.op == Op::Row(Row(vec![Stage::Scale(2.5)])))
        .expect("scale node");
    let bal_pos = sharded
        .graph
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Select(Select::Balance { .. })))
        .expect("balance node");
    let gather_pos = sharded
        .graph
        .nodes
        .iter()
        .position(|n| n.op == Op::Select(Select::Gather))
        .expect("gather node");
    assert!(
        scale_pos < bal_pos && bal_pos < gather_pos,
        "expected scale ({scale_pos}) < balance ({bal_pos}) < gather ({gather_pos})"
    );
}

#[test]
fn grid_bal_ling_even() {
    use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
    use tessera_graph::{
        EpPart, ErrorKind, MoeShard, Outer, Placement, Select, Shape, View, shard_mode, verify,
    };
    let p4 = Parts::even(4);
    assert_eq!(p4.group_overlap(512, 2, 64, 0), Some((0, 320)));
    assert_eq!(p4.group_overlap(512, 2, 64, 1), Some((0, 320)));
    assert_eq!(p4.group_overlap(512, 2, 64, 2), Some((192, 320)));
    assert_eq!(p4.group_overlap(512, 2, 64, 3), Some((192, 320)));

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 4096),
        Dim::fixed(Ffn, 1280),
        Dim::fixed(Experts, 512),
        Dim::fixed(TopK, 8),
    ]);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, TopK], DType::U32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, TopK], DType::F32),
            },
        ],
        outputs: Vec::new(),
    });
    let mut add = |op: Op, args, ty: TensorType| {
        let id = NodeId(g.nodes.len() as u32);
        let numerics = op.reduces().then(Numerics::default);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics,
        });
        id
    };
    let x = add(
        Op::Input { entry: 0, port: 0 },
        vec![],
        TensorType::new([Rows, Hidden], DType::F32),
    );
    let ids = add(
        Op::Input { entry: 0, port: 1 },
        vec![],
        TensorType::new([Rows, TopK], DType::U32),
    );
    let rw = add(
        Op::Input { entry: 0, port: 2 },
        vec![],
        TensorType::new([Rows, TopK], DType::F32),
    );
    for (name, ty) in [
        ("gate", TensorType::new([Experts, Ffn, Hidden], DType::F32)),
        ("down", TensorType::new([Experts, Hidden, Ffn], DType::F32)),
        ("gate_su", TensorType::new([Experts, Hidden], DType::F32)),
        ("gate_sv", TensorType::new([Experts, Ffn], DType::F32)),
    ] {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty,
        });
    }
    let wg = add(Op::Weight(0), vec![], g.weights[0].ty.clone());
    let wd = add(Op::Weight(1), vec![], g.weights[1].ty.clone());
    let su = add(Op::Weight(2), vec![], g.weights[2].ty.clone());
    let sv = add(Op::Weight(3), vec![], g.weights[3].ty.clone());
    let xr_sh = vec![DimExpr::Dim(Rows), DimExpr::Const(1), DimExpr::Dim(Hidden)];
    let xr = add(
        Op::View(View::Reshape(Shape::from(xr_sh.clone()))),
        vec![x],
        TensorType::new(xr_sh, DType::F32),
    );
    let xe = add(
        Op::View(View::Expand {
            axis: 1,
            to: DimExpr::Dim(TopK),
        }),
        vec![xr],
        TensorType::new([Rows, TopK, Hidden], DType::F32),
    );
    let su_g = add(
        Op::Select(Select::Gather),
        vec![su, ids],
        TensorType::new([Rows, TopK, Hidden], DType::F32),
    );
    let xs = add(
        Op::Row(Row(vec![Stage::Mul, Stage::Hadamard { block: 128 }])),
        vec![xe, su_g],
        TensorType::new([Rows, TopK, Hidden], DType::F32),
    );
    let wg_g = add(
        Op::Select(Select::Gather),
        vec![wg, ids],
        TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32),
    );
    let h0 = add(
        Op::Matmul,
        vec![xs, wg_g],
        TensorType::new([Rows, TopK, Ffn], DType::F32),
    );
    let sv_g = add(
        Op::Select(Select::Gather),
        vec![sv, ids],
        TensorType::new([Rows, TopK, Ffn], DType::F32),
    );
    let h = add(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }, Stage::Mul])),
        vec![h0, sv_g],
        TensorType::new([Rows, TopK, Ffn], DType::F32),
    );
    let wd_g = add(
        Op::Select(Select::Gather),
        vec![wd, ids],
        TensorType::new([Rows, TopK, Hidden, Ffn], DType::F32),
    );
    let y = add(
        Op::Matmul,
        vec![h, wd_g],
        TensorType::new([Rows, TopK, Hidden], DType::F32),
    );
    let mixed = add(
        Op::Mix(1),
        vec![y, rw],
        TensorType::new([Rows, Hidden], DType::F32),
    );
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: mixed,
    });

    let trellis =
        |_: u32, _: &[usize], axis: usize, count: usize| axis == 0 || count.is_multiple_of(128);
    let tp = shard_mode(&g, &p4, &trellis, MoeShard::Tp).unwrap().graph;
    assert_eq!(
        tp.weights[0].ty.placement,
        Placement::Split {
            axis: 1,
            groups: 10
        }
    );
    assert_eq!(p4.split_counts(1280, 10), Some(vec![256, 384, 256, 384]));

    let gb = shard_mode(&g, &p4, &trellis, MoeShard::GridBal(2, 64))
        .unwrap()
        .graph;
    verify(&gb).unwrap();
    let gp = |axis| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Overlap { extra: 64 },
        groups: 0,
    };
    assert_eq!(gb.weights[0].ty.placement, gp(1));
    assert_eq!(gb.weights[1].ty.placement, gp(2));
    assert_eq!(
        gb.weights[2].ty.placement,
        Placement::GroupEp {
            tp: 2,
            kind: EpPart::Overlap { extra: 64 }
        }
    );
    assert_eq!(gb.weights[3].ty.placement, gp(1));
    assert!(gb.nodes.iter().any(|n| n.op
        == Op::Select(Select::Balance {
            experts: 512,
            extra: 64,
            tp: 2
        })));
    let per_rank: Vec<usize> = (0..4)
        .map(|r| {
            let (_, e_cnt) = p4.group_overlap(512, 2, 64, r).unwrap();
            let (_, tp_r, _) = p4.group(2, r).unwrap();
            let (_, ffn_cnt) = Parts::even(2).split_part(1280, 0, tp_r).unwrap();
            e_cnt * ffn_cnt * 4096
        })
        .collect();
    assert_eq!(per_rank, vec![320 * 640 * 4096; 4]);

    for bad_extra in [128, 32] {
        let mut bad = gb.clone();
        for n in &mut bad.nodes {
            if let Op::Select(Select::Balance { extra, .. }) = &mut n.op {
                *extra = bad_extra;
            }
        }
        let err = verify(&bad).unwrap_err();
        assert_eq!(err.error.kind, ErrorKind::Placement);
    }
    for (w, place) in [
        (
            0usize,
            Placement::Group {
                axis: 1,
                tp: 2,
                outer: Outer::Overlap { extra: 32 },
                groups: 0,
            },
        ),
        (
            2usize,
            Placement::GroupEp {
                tp: 2,
                kind: EpPart::Overlap { extra: 32 },
            },
        ),
    ] {
        let mut bad = gb.clone();
        bad.weights[w].ty.placement = place;
        for n in &mut bad.nodes {
            if n.op == Op::Weight(w as u32) {
                n.ty.placement = place;
            }
        }
        let err = verify(&bad).unwrap_err();
        assert_eq!(err.error.kind, ErrorKind::Placement);
    }
}
