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
    use std::cell::RefCell;
    use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK, Vocab};
    use tessera_graph::{
        DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Row, Select, Shape, Stage,
        TensorType, View, Weight,
    };

    let (c, rd, hd) = (DimExpr::Const, DimExpr::from(Rows), DimExpr::from(Hidden));
    let g = RefCell::new(Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Vocab, 32),
        Dim::fixed(Experts, 4),
        Dim::fixed(TopK, 2),
        Dim::fixed(Hidden, 64),
        Dim::fixed(Ffn, 64),
    ]));
    let push = |op, args, s: &[DimExpr]| {
        let mut g = g.borrow_mut();
        let id = NodeId(g.nodes.len() as u32);
        let ty = TensorType::new(s.to_vec(), DType::F32);
        let n = Node {
            op,
            args,
            ty,
            numerics: None,
        };
        g.nodes.push(n);
        id
    };
    let wt = |s: &[DimExpr]| {
        let ty = TensorType::new(s.to_vec(), DType::F32);
        let i = g.borrow().weights.len() as u32;
        let path = vec![PathSeg::Field(format!("w{i}"))];
        g.borrow_mut().weights.push(Weight { path, ty });
        push(Op::Weight(i), vec![], s)
    };
    let xs = [rd.clone(), hd.clone()];
    let inp = |p, s: &[DimExpr]| push(Op::Input { entry: 0, port: p }, vec![], s);
    let gat = |a, b| push(Op::Select(Select::Gather), vec![a, b], &xs);
    let mm = |a, b| push(Op::Matmul, vec![a, b], &xs);
    let add = |a, b| push(Op::Row(Row(vec![Stage::Add])), vec![a, b], &xs);
    let rs = |a, s: &[DimExpr]| push(Op::View(View::Reshape(Shape(s.to_vec()))), vec![a], s);
    let sl = |a, axis, len, s: &[DimExpr]| {
        let v = View::Slice {
            axis,
            start: c(0),
            len: c(len),
        };
        push(Op::View(v), vec![a], s)
    };
    let (toks, ids) = (inp(0, &xs), inp(1, &xs));
    let [w0, w1] = [0, 1].map(|_| wt(&[Vocab.into(), hd.clone()]));
    let w2 = wt(&[hd.clone(), hd.clone()]);
    let w3 = wt(&[Experts.into(), Ffn.into(), hd.clone()]);
    let x = add(gat(w0, toks), gat(w1, toks));
    let h = mm(x, w2);
    let _ = (mm(h, gat(w3, ids)), mm(h, w1));
    let (s2, s3) = ([c(8), hd.clone()], [c(2), c(4), hd.clone()]);
    let wv = || wt(&s2);
    let r0 = rs(wv(), &[c(2), c(4), c(64)]);
    mm(h, r0);
    mm(h, sl(rs(wv(), &s3), 1, 2, &[c(2), c(2), hd.clone()]));
    mm(h, sl(wv(), 0, 4, &[c(4), hd.clone()]));
    mm(h, sl(wv(), 1, 32, &[c(8), c(32)]));
    mm(h, rs(wv(), &[c(16), c(32)]));
    let ra = rs(wv(), &s3);
    add(ra, ra);
    mm(rs(wv(), &s3), r0);
    rs(wv(), &s3);
    mm(h, rs(wt(std::slice::from_ref(&hd)), &[c(1), hd.clone()]));
    let wm = wv();
    let _ = (mm(h, wm), mm(h, sl(wm, 0, 4, &[c(4), hd])));
    let ok = [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1].map(|b| b == 1);
    let dir = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].map(|b| b == 1);
    let g = g.into_inner();
    assert_eq!(g.matmul_weights(), ok);
    assert_eq!(g.direct_matmul_weights(), dir);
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

#[test]
fn own_moe_router_local() {
    use tessera_graph::DimName::{Experts, Ffn, TopK};
    use tessera_graph::{Composite, Placement, Region, Select, View, own_rows};
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 64),
        Dim::fixed(Experts, 8),
        Dim::fixed(TopK, 2),
        Dim::fixed(Ffn, 32),
    ]);
    let t_x = TensorType::new([Rows, Hidden], DType::F32);
    let t_m = TensorType::new(vec![DimExpr::Dim(Rows), DimExpr::Const(1)], DType::F32);
    let t_hh = TensorType::new([Hidden, Hidden], DType::F32);
    let t_rw = TensorType::new([Experts, Hidden], DType::F32);
    let t_e = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let t_d = TensorType::new([Experts, Hidden, Ffn], DType::F32);
    g.weights = [t_rw, t_e, t_d, t_hh.clone(), t_hh]
        .into_iter()
        .enumerate()
        .map(|(i, ty)| Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty,
        })
        .collect();
    g.weights[1].ty.placement = Placement::split(1);
    g.weights[2].ty.placement = Placement::split(2);
    g.weights[3].ty.placement = Placement::split(0);
    g.weights[4].ty.placement = Placement::split(1);
    let add = |g: &mut Graph, op: Op, args: &[NodeId], ty: TensorType, num: Option<Numerics>| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args: args.to_vec(),
            ty,
            numerics: num,
        });
        id
    };
    let x0 = add(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        &[],
        t_x.clone(),
        None,
    );
    let mk = add(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        &[],
        t_m.clone(),
        None,
    );
    let rw = push(&mut g, Op::Weight(0), &[]);
    let ew = push(&mut g, Op::Weight(1), &[]);
    let dw = push(&mut g, Op::Weight(2), &[]);
    let w0 = push(&mut g, Op::Weight(3), &[]);
    let w1 = push(&mut g, Op::Weight(4), &[]);
    let h = push(&mut g, Op::Matmul, &[x0, w0]);
    let p = push(&mut g, Op::Matmul, &[h, w1]);
    let x_ar = add(
        &mut g,
        Op::Row(Row(vec![Stage::AllReduce])),
        &[p],
        t_x.clone(),
        Some(Numerics {
            wire: Some(DType::Fp8),
            ..Numerics::default()
        }),
    );
    let moe_start = NodeId(g.nodes.len() as u32);
    let raw = push(&mut g, Op::Matmul, &[x_ar, rw]);
    let me = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: Experts.into(),
        }),
        &[mk],
    );
    let sc = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[raw, me]);
    let ids = push(&mut g, Op::Select(Select::TopK { k: TopK.into() }), &[sc]);
    let pk = push(&mut g, Op::Select(Select::Take), &[sc, ids]);
    let gt = push(&mut g, Op::Row(Row(vec![Stage::UnitSum])), &[pk]);
    let xr = push(
        &mut g,
        Op::View(View::Reshape(
            vec![DimExpr::Dim(Rows), DimExpr::Const(1), DimExpr::Dim(Hidden)].into(),
        )),
        &[x_ar],
    );
    let x_ex = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: TopK.into(),
        }),
        &[xr],
    );
    let wu = push(&mut g, Op::Select(Select::Gather), &[ew, ids]);
    let wd = push(&mut g, Op::Select(Select::Gather), &[dw, ids]);
    let up = push(&mut g, Op::Matmul, &[x_ex, wu]);
    let dn = push(&mut g, Op::Matmul, &[up, wd]);
    let mix_start = NodeId(g.nodes.len() as u32);
    let out = push(&mut g, Op::Mix(1), &[dn, gt]);
    let moe_end = NodeId(g.nodes.len() as u32);
    let mut mix_r = Region {
        kind: Composite::Named,
        start: mix_start,
        end: moe_end,
        inputs: g.reads(mix_start, moe_end),
        outputs: vec![out],
        named: None,
    };
    tessera_graph::name_region(
        &g,
        &mut mix_r,
        "mix_test",
        &[("x", dn), ("gates", gt)],
        &["mix"],
        &[],
        &[],
    )
    .unwrap();
    let want_body = mix_r.named.as_ref().unwrap().body;
    g.regions.push(mix_r);
    g.regions.push(Region {
        kind: Composite::Moe,
        start: moe_start,
        end: moe_end,
        inputs: g.reads(moe_start, moe_end),
        outputs: vec![out],
        named: None,
    });
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![port(t_x), port(t_m)],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    let ow = own_rows(&g).unwrap();
    let owned = Placement::Owned { axis: 0 };
    let gr = Op::Row(Row(vec![Stage::GatherRows]));
    let r = ow
        .regions
        .iter()
        .find(|r| r.kind == Composite::Moe)
        .unwrap();
    assert!(
        ow.nodes
            .iter()
            .any(|n| matches!(n.op, Op::Select(Select::TopK { .. })) && n.ty.placement == owned)
    );
    assert!(
        ow.nodes
            .iter()
            .any(|n| n.op == Op::Select(Select::Take) && n.ty.placement == owned)
    );
    assert!(
        ow.nodes
            .iter()
            .any(|n| n.op == Op::Row(Row(vec![Stage::OwnRows])))
    );
    assert!(ow.nodes[..r.start.0 as usize].iter().any(|n| n.op == gr));
    let mix_out = ow.regions.iter().find(|r| r.named.is_some()).unwrap();
    assert_eq!(tessera_graph::body_hash(&ow, mix_out), want_body);
    assert!(ow.nodes.iter().filter(|n| n.op == gr).all(|n| {
        let exact = n.ty.dtype == DType::U32 || n.ty.shape.0.last() == Some(&DimExpr::Dim(TopK));
        !exact || n.numerics.and_then(|u| u.wire) == Some(DType::F32)
    }));
}

#[test]
fn weight_align_beyond_256() {
    use std::sync::Mutex;
    use tessera_graph::DimName::Ffn;
    use tessera_graph::{Placement, shard_aligned};
    let ty = |shape: [tessera_graph::DimName; 2]| TensorType::new(shape, DType::F32);
    for (ffn, align) in [(2560usize, 512usize), (5120, 1024)] {
        let mut g = Graph::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Hidden, 512),
            Dim::fixed(Ffn, ffn as u64),
        ]);
        g.weights.push(Weight {
            path: vec![PathSeg::Index(0)],
            ty: ty([Ffn, Hidden]),
        });
        g.weights.push(Weight {
            path: vec![PathSeg::Index(1)],
            ty: ty([Hidden, Ffn]),
        });
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Tokens,
                ty: ty([Rows, Hidden]),
            }],
            outputs: vec![],
        });
        let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
        let w1 = push(&mut g, Op::Weight(0), &[]);
        let w2 = push(&mut g, Op::Weight(1), &[]);
        let up = push(&mut g, Op::Matmul, &[x, w1]);
        let inner = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[up]);
        let down = push(&mut g, Op::Matmul, &[inner, w2]);
        let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
        g.entries[0].outputs.push(Output {
            role: Role::Logits,
            node: out,
        });
        let seen = Mutex::new(Vec::new());
        let shares = |_: u32, _: &[usize], _: usize, c: usize| {
            seen.lock().unwrap().push(c);
            c.is_multiple_of(align)
        };
        let parts = Parts::even(2);
        let s = shard_aligned(&g, &parts, &shares).unwrap();
        let want = [
            Placement::Split { axis: 0, groups: 5 },
            Placement::Split { axis: 1, groups: 5 },
        ];
        let got: Vec<_> = s.graph.weights.iter().map(|w| w.ty.placement).collect();
        assert_eq!(got, want, "ffn {ffn}");
        let seen = seen.into_inner().unwrap();
        assert!(seen.contains(&align), "ffn {ffn} probes {seen:?}");
        for bad in [5, 10, 20, 40, 80, 160, 320, 640] {
            assert!(!seen.contains(&bad), "fallback count {bad} seen");
        }
        let mut per_rank: Vec<usize> = (0..2)
            .map(|r| parts.split_part(ffn, 5, r).unwrap().1)
            .collect();
        per_rank.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(per_rank, [3 * align, 2 * align], "ffn {ffn}");
        assert!(per_rank.iter().all(|c| c.is_multiple_of(align)));
    }
}
