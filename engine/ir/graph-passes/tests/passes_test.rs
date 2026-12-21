use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::testing::push;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, Parts,
    PathSeg, Port, Role, Row, Stage, TensorType, Weight,
};

#[test]
fn overlap_balance_after_route() {
    use tessera_graph::DimName::{Experts, Ffn, TopK};
    use tessera_graph::Select;
    use tessera_graph_passes::{MoeShard, shard_mode};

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
    use tessera_graph::Placement;
    use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_with};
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
    use tessera_graph::{Composite, Placement, Region, Select, View};
    use tessera_graph_passes::own_rows;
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
    use tessera_graph::Placement;
    use tessera_graph_passes::shard_aligned;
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

#[test]
fn gather_heavy_threshold() {
    use tessera_graph::DimName::Ffn;
    use tessera_graph::Placement::{Replicated, Split};
    use tessera_graph_passes::{DEFAULT_MIN_GATHER_ELEMS, MoeShard, shard_mode, shard_with};

    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, 6144),
        Dim::fixed(Ffn, 576),
    ]);
    let w_ty = TensorType::new([Ffn, Hidden], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("kv_a".into())],
        ty: w_ty.clone(),
    });
    g.nodes = vec![
        Node {
            op: Op::Input { entry: 0, port: 0 },
            args: vec![],
            ty: TensorType::new([Rows, Hidden], DType::F32),
            numerics: None,
        },
        Node {
            op: Op::Weight(0),
            args: vec![],
            ty: w_ty,
            numerics: None,
        },
        Node {
            op: Op::Matmul,
            args: vec![NodeId(0), NodeId(1)],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: Some(Numerics::default()),
        },
        Node {
            op: Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            args: vec![NodeId(2)],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: Some(Numerics::default()),
        },
    ];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
        outputs: vec![Output {
            node: NodeId(3),
            role: Role::Logits,
        }],
    });
    let (parts, all) = (Parts::even(4), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let base = shard_mode(&g, &parts, &all, MoeShard::Tp).unwrap();
    let def = shard_with(&g, &parts, &all, MoeShard::Tp, DEFAULT_MIN_GATHER_ELEMS).unwrap();
    assert_eq!(
        (DEFAULT_MIN_GATHER_ELEMS, &def.graph, &def.whole),
        (3_500_000, &base.graph, &base.whole)
    );
    for cut in [1_000_000, 3_500_000, 3_538_944] {
        let s = shard_with(&g, &parts, &all, MoeShard::Tp, cut).unwrap();
        assert_eq!((&s.graph, &s.whole), (&base.graph, &base.whole));
        assert_eq!(
            s.graph.weights[0].ty.placement,
            Split {
                axis: 0,
                groups: 18
            }
        );
        assert_eq!(s.graph.nodes.iter().filter(|n| n.op == ag).count(), 1);
    }
    let rep = shard_with(&g, &parts, &all, MoeShard::Tp, 4_000_000).unwrap();
    assert_eq!(rep.graph.weights[0].ty.placement, Replicated);
    assert_eq!(rep.graph.nodes.iter().filter(|n| n.op == ag).count(), 0);
}

/// Sharding leaves an inserted sum outside a named composite.
#[test]
fn named_leaves_sum() {
    use tessera_graph::{Composite, Region, body_hash, name_region};
    use tessera_graph_passes::shard;

    let mut g = tessera_graph::testing::mlp();
    let (start, end) = (NodeId(7), NodeId(10));
    let mut r = Region {
        kind: Composite::Mlp,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![NodeId(9)],
        named: None,
    };
    let ports = [("h", 6), ("up", 3), ("down", 4)].map(|(p, n)| (p, NodeId(n)));
    name_region(&g, &mut r, "probe", &ports, &["y"], &[], &[]).expect("a named region");
    let want = r.named.as_ref().unwrap().body;
    g.regions.push(r);
    let s = shard(&g, &Parts::even(2)).unwrap().graph;
    assert_eq!(body_hash(&s, &s.regions[0]), want);
    assert_eq!(
        s.node(s.regions[0].end).op,
        Op::Row(Row(vec![Stage::AllReduce]))
    );
}

#[test]
fn grid_bal() {
    use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
    use tessera_graph::{EpPart, ErrorKind, Outer, Placement, Select, Shape, verify};
    use tessera_graph_passes::{MoeShard, shard_mode};
    let p4 = Parts::even(4);
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 4096),
        Dim::fixed(Ffn, 1280),
        Dim::fixed(Experts, 512),
        Dim::fixed(TopK, 8),
    ]);
    let ft = |sh: Shape| TensorType::new(sh, DType::F32);
    let ins = [
        ft([Rows, TopK, Hidden].into()),
        TensorType::new([Rows, TopK], DType::U32),
        ft([Rows, TopK].into()),
    ];
    let ports = ins
        .into_iter()
        .map(|ty| Port {
            role: Role::Tokens,
            ty,
        })
        .collect();
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ports,
        outputs: Vec::new(),
    });
    for (name, sh) in [
        ("gate", Shape::from([Experts, Ffn, Hidden])),
        ("down", Shape::from([Experts, Hidden, Ffn])),
        ("gate_su", Shape::from([Experts, Hidden])),
        ("gate_sv", Shape::from([Experts, Ffn])),
    ] {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: ft(sh),
        });
    }
    let [x, ids, rw] = [0, 1, 2].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let [wg, wd, su, sv] = [0, 1, 2, 3].map(|w| push(&mut g, Op::Weight(w), &[]));
    let [su_g, wg_g, sv_g, wd_g] =
        [su, wg, sv, wd].map(|w| push(&mut g, Op::Select(Select::Gather), &[w, ids]));
    let xs = push(&mut g, Op::Row(Row(vec![Stage::Mul])), &[x, su_g]);
    let h0 = push(&mut g, Op::Matmul, &[xs, wg_g]);
    let h = push(&mut g, Op::Row(Row(vec![Stage::Mul])), &[h0, sv_g]);
    let y = push(&mut g, Op::Matmul, &[h, wd_g]);
    let mixed = push(&mut g, Op::Mix(1), &[y, rw]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: mixed,
    });

    let tr = |_: u32, _: &[usize], ax: usize, n: usize| ax == 0 || n.is_multiple_of(128);
    let gb = shard_mode(&g, &p4, &tr, MoeShard::GridBal(2, 64))
        .unwrap()
        .graph;
    verify(&gb).unwrap();
    let gp = |axis, extra| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Overlap { extra },
        groups: 0,
    };
    let ep = |extra| Placement::GroupEp {
        tp: 2,
        kind: EpPart::Overlap { extra },
    };
    assert_eq!(
        [0, 1, 2, 3].map(|i| gb.weights[i].ty.placement),
        [gp(1, 64), gp(2, 64), ep(64), gp(1, 64)]
    );
    let bal = Select::Balance {
        experts: 512,
        extra: 64,
        tp: 2,
    };
    assert!(gb.nodes.iter().any(|n| n.op == Op::Select(bal.clone())));
    for (w, pl) in [
        (None, gp(1, 32)),
        (Some(0usize), gp(1, 32)),
        (Some(2), ep(32)),
    ] {
        let mut bad = gb.clone();
        if let Some(w) = w {
            bad.weights[w].ty.placement = pl;
        }
        for n in &mut bad.nodes {
            match (w, &mut n.op) {
                (Some(w), Op::Weight(id)) if *id == w as u32 => n.ty.placement = pl,
                (None, Op::Select(Select::Balance { extra, .. })) => *extra = 32,
                _ => {}
            }
        }
        assert_eq!(verify(&bad).unwrap_err().error.kind, ErrorKind::Placement);
    }
}
