use tessera_graph::testing::push;
use tessera_graph::*;
use crate::*;
use DimName::*;
use Placement::*;

/// Input `x`, then weights of these shapes.
fn graph(w: &[[DimName; 2]]) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 6),
    ]);
    let ty = |shape: [DimName; 2]| TensorType::new(shape, DType::F32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty([Rows, Hidden]),
        }],
        outputs: vec![],
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty([Rows, Hidden]),
        numerics: None,
    });
    for (i, shape) in w.iter().enumerate() {
        g.weights.push(Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty: ty(*shape),
        });
        g.nodes.push(Node {
            op: Op::Weight(i as u32),
            args: vec![],
            ty: ty(*shape),
            numerics: None,
        });
    }
    g
}

fn finish(g: &mut Graph, out: NodeId) {
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    verify(g).unwrap();
}

/// `x + act(x w1) w2`, with `mid` between the matmuls.
fn mlp(mid: Stage) -> Graph {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = push(&mut g, Op::Row(Row(vec![mid])), &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
    finish(&mut g, out);
    g
}

fn placements(g: &Graph) -> Vec<Placement> {
    g.weights.iter().map(|w| w.ty.placement).collect()
}

#[test]
fn mlp_splits_and_sums() {
    let g = shard(&mlp(Stage::Act(Act::Silu)), &Parts::even(2))
        .unwrap()
        .graph;
    assert_eq!(placements(&g), [Placement::split(0), Placement::split(1)]);
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    assert_eq!(g.nodes.iter().filter(|n| n.op == ar).count(), 1);
    // Partial down, then whole sum and add.
    assert_eq!(
        (g.nodes[5].ty.placement, g.nodes[6].ty.placement),
        (Partial, Replicated)
    );
    let out = g.entries[0].outputs[0].node;
    assert_eq!((out, g.node(out).ty.placement), (NodeId(7), Replicated));
}

#[test]
fn whole_rows_stay_whole() {
    // A norm between them needs whole rows, so nothing splits.
    let g = shard(&mlp(Stage::Rms { eps: 1e-6 }), &Parts::even(2)).unwrap();
    assert_eq!(
        (placements(&g.graph), g.graph.nodes.len()),
        (vec![Replicated; 2], 7)
    );
    assert_eq!(g.whole.iter().map(|w| w.weight).collect::<Vec<_>>(), [0, 1]);
}

#[test]
fn ragged_splits_uneven_parts() {
    // Six columns split raggedly over [3, 1].
    let g = shard(&mlp(Stage::Act(Act::Silu)), &Parts(vec![3, 1])).unwrap();
    let want = [Split { axis: 0, groups: 6 }, Split { axis: 1, groups: 6 }];
    assert_eq!(placements(&g.graph), want);
    assert_eq!(Parts(vec![3, 1]).split_counts(6, 6), Some(vec![4, 2]));
}

#[test]
fn ragged_small_whole() {
    // Six columns cannot fit blocks of four on two ranks.
    let four = |w, _: &[usize], _, count| w == 0 || count % 4 == 0;
    let g = shard_aligned(&mlp(Stage::Act(Act::Silu)), &Parts::even(2), &four).unwrap();
    assert_eq!(placements(&g.graph), [Replicated, Replicated]);
    assert!(g.whole[0].why.contains("cuts its form"), "{:?}", g.whole);
}

#[test]
fn cut_runs_split_ragged() {
    // Blocks of two split six columns into [2, 4].
    let even = |w, _: &[usize], _, count| w == 0 || count % 2 == 0;
    let g = shard_aligned(&mlp(Stage::Act(Act::Silu)), &Parts::even(2), &even).unwrap();
    let want = [Split { axis: 0, groups: 3 }, Split { axis: 1, groups: 3 }];
    assert_eq!(placements(&g.graph), want);
    assert_eq!(Parts::even(2).split_counts(6, 3), Some(vec![2, 4]));
}

#[test]
fn gather_leaves_region() {
    let mut g = graph(&[[Ffn, Hidden]]);
    let out = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
    g.regions.push(Region {
        kind: Composite::Model,
        start: out,
        end: NodeId(out.0 + 1),
        inputs: vec![NodeId(0), NodeId(1)],
        outputs: vec![out],
        named: None,
    });
    finish(&mut g, out);
    let g = shard(&g, &Parts::even(2)).unwrap().graph;
    let gather = NodeId(out.0 + 1);
    assert_eq!(placements(&g), [Placement::split(0)]);
    assert_eq!(g.node(gather).op, Op::Row(Row(vec![Stage::AllGather])));
    assert_eq!(g.entries[0].outputs[0].node, gather);
    assert_eq!(
        (g.regions[0].end, &g.regions[0].outputs),
        (gather, &vec![out])
    );
}

#[test]
fn gathered_residual_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    g.dims.push(Dim::bounded(Picks, 4));
    g.entries[0].inputs.push(Port {
        role: Role::Picks,
        ty: TensorType::new([Picks], DType::U32),
    });
    let ids = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = row(&mut g, vec![Stage::Act(Act::Silu)], &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let x_pick = push(&mut g, Op::Select(Select::Gather), &[x, ids]);
    let d_pick = push(&mut g, Op::Select(Select::Gather), &[down, ids]);
    let out = row(&mut g, vec![Stage::Add], &[x_pick, d_pick]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(
        s.whole.is_empty() && placements(&s.graph) == [Placement::split(0), Placement::split(1)]
    );
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    assert_eq!(s.graph.nodes.iter().filter(|n| n.op == ar).count(), 1);
}

/// Two `mlp` layers with a norm between them.
fn two_layers() -> Graph {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]]);
    let mut x = NodeId(0);
    for layer in 0..2 {
        let [w1, w2] = [1, 2].map(|w| NodeId(layer * 2 + w));
        let normed = row(&mut g, vec![Stage::Rms { eps: 1e-6 }], &[x]);
        let up = push(&mut g, Op::Matmul, &[normed, w1]);
        let inner = row(&mut g, vec![Stage::Act(Act::Silu)], &[up]);
        let down = push(&mut g, Op::Matmul, &[inner, w2]);
        x = row(&mut g, vec![Stage::Add], &[x, down]);
    }
    finish(&mut g, x);
    g
}

#[test]
fn owned_rows_gather_late() {
    let g = own_rows(&shard(&two_layers(), &Parts::even(2)).unwrap().graph).unwrap();
    let count = |s: Stage| {
        let op = Op::Row(Row(vec![s]));
        g.nodes.iter().filter(|n| n.op == op).count()
    };
    // One before the second split matmul, one for the output.
    assert_eq!(
        (
            count(Stage::AllReduce),
            count(Stage::ReduceScatter),
            count(Stage::GatherRows)
        ),
        (0, 2, 2)
    );
    // The second layer's norm and add run on owned rows.
    let owned = g
        .nodes
        .iter()
        .filter(|n| matches!(n.ty.placement, Owned { .. }))
        .count();
    assert_eq!(
        (owned, g.node(g.entries[0].outputs[0].node).ty.placement),
        (5, Replicated)
    );
}

#[test]
fn owned_rows_mean_mix() {
    let shape = Shape(vec![Rows.into(), 2u64.into(), 2u64.into()]);
    let check = |with_mix: bool| {
        let mut g = two_layers();
        let out = g.entries[0].outputs[0].node;
        let reshaped = push(&mut g, Op::View(View::Reshape(shape.clone())), &[out]);
        let (op, node) = if with_mix {
            let slice = View::Slice {
                axis: 1,
                start: 0u64.into(),
                len: 2u64.into(),
            };
            let w = push(&mut g, Op::View(slice), &[out]);
            (Op::Mix(1), push(&mut g, Op::Mix(1), &[reshaped, w]))
        } else {
            (Op::Mean(1), push(&mut g, Op::Mean(1), &[reshaped]))
        };
        g.entries[0].outputs[0].node = node;
        let owned = own_rows(&shard(&g, &Parts::even(2)).unwrap().graph).unwrap();
        let found = owned.nodes.iter().find(|n| n.op == op).expect("op node");
        assert_eq!(found.ty.placement, Owned { axis: 0 });
    };
    check(false);
    check(true);
}

fn row(g: &mut Graph, stages: Vec<Stage>, args: &[NodeId]) -> NodeId {
    push(g, Op::Row(Row(stages)), args)
}

#[test]
fn post_norm_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let nw = vec_w(&mut g, Hidden);
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = row(&mut g, vec![Stage::Act(Act::Relu)], &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let turn = row(&mut g, vec![Stage::Hadamard { block: 4 }], &[down]);
    let norm = row(&mut g, vec![Stage::RmsNorm { eps: 1e-12 }], &[turn, nw]);
    let out = row(&mut g, vec![Stage::Add], &[x, norm]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty());
    assert_eq!(
        placements(&s.graph),
        [Placement::split(0), Placement::split(1), Replicated]
    );
    let at = |st: Stage| {
        let op = Op::Row(Row(vec![st]));
        s.graph.nodes.iter().position(|n| n.op == op).unwrap()
    };
    assert!(at(Stage::AllReduce) < at(Stage::Hadamard { block: 4 }));
}

/// Routed MoE with post-down rotation and expert RMS norm.
fn routed_norm() -> Graph {
    let mut g = graph(&[]);
    g.dims.extend([Dim::fixed(Experts, 4), Dim::fixed(TopK, 2)]);
    let mut w = |shape: Vec<DimExpr>| {
        let id = g.weights.len() as u32;
        g.weights.push(Weight {
            path: vec![PathSeg::Index(id)],
            ty: TensorType::new(Shape(shape), DType::F32),
        });
        push(&mut g, Op::Weight(id), &[])
    };
    let router = w(vec![Experts.into(), Hidden.into()]);
    let up = w(vec![Experts.into(), Ffn.into(), Hidden.into()]);
    let dn = w(vec![Experts.into(), Hidden.into(), Ffn.into()]);
    let su = w(vec![Experts.into(), Hidden.into()]);
    let sc = w(vec![Experts.into(), Hidden.into()]);
    let x = NodeId(0);
    let logits = push(&mut g, Op::Matmul, &[x, router]);
    let ids = push(
        &mut g,
        Op::Select(Select::TopK { k: TopK.into() }),
        &[logits],
    );
    let gates = push(&mut g, Op::Select(Select::Take), &[logits, ids]);
    let [wu, wd, wsu, ws] =
        [up, dn, su, sc].map(|n| push(&mut g, Op::Select(Select::Gather), &[n, ids]));
    let xk = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            Hidden.into(),
        ]))),
        &[x],
    );
    let mut h = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: TopK.into(),
        }),
        &[xk],
    );
    h = row(&mut g, vec![Stage::Mul], &[h, wsu]);
    h = row(&mut g, vec![Stage::Hadamard { block: 4 }], &[h]);
    h = push(&mut g, Op::Matmul, &[h, wu]);
    h = row(&mut g, vec![Stage::Act(Act::Relu)], &[h]);
    h = push(&mut g, Op::Matmul, &[h, wd]);
    h = row(
        &mut g,
        vec![Stage::Hadamard { block: 4 }, Stage::Rms { eps: 1e-12 }],
        &[h],
    );
    h = row(&mut g, vec![Stage::Mul], &[h, ws]);
    let mixed = push(&mut g, Op::Mix(1), &[h, gates]);
    let out = row(&mut g, vec![Stage::Add], &[x, mixed]);
    finish(&mut g, out);
    g
}

#[test]
fn routed_norm_shards() {
    let g = routed_norm();
    let (p0, p1, p2) = (
        Placement::split(0),
        Placement::split(1),
        Placement::split(2),
    );
    let ep = [Replicated, p0, p0, p0, p0];
    let tp = [Replicated, p1, p2, Replicated, Replicated];
    for (ffn, moe, want) in [
        (6, MoeShard::Ep, ep),
        (6, MoeShard::Tp, ep),
        (512, MoeShard::Tp, tp),
    ] {
        let mut h = g.clone();
        *h.dims.iter_mut().find(|d| d.name == Ffn).unwrap() = Dim::fixed(Ffn, ffn);
        let s = shard_mode(&h, &Parts::even(2), &|_, _, _, _| true, moe).unwrap();
        assert!(s.whole.is_empty() && placements(&s.graph) == want);
        let at = |f: fn(&Node) -> bool| s.graph.nodes.iter().position(f).unwrap();
        let sum = at(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])));
        let norm = at(|n| matches!(&n.op, Op::Row(r) if r.0.len() == 2));
        assert_eq!(ffn == 512, sum < norm);
        if ffn == 512 {
            let owned = own_rows(&s.graph).unwrap();
            let rs = Op::Row(Row(vec![Stage::ReduceScatter]));
            assert!(owned.nodes.iter().any(|n| n.op == rs && n.ty.rank() == 3));
            let mix = owned.nodes.iter().find(|n| n.op == Op::Mix(1)).unwrap();
            assert_eq!(mix.ty.placement, Owned { axis: 0 });
        }
    }
    let mut rag = g;
    *rag.dims.iter_mut().find(|d| d.name == Experts).unwrap() = Dim::fixed(Experts, 14);
    let s6 = shard_mode(&rag, &Parts::even(6), &|_, _, _, _| true, MoeShard::Ep).unwrap();
    let r0 = Split {
        axis: 0,
        groups: 14,
    };
    assert_eq!(placements(&s6.graph), [Replicated, r0, r0, r0, r0]);
}

fn vec_w(g: &mut Graph, d: DimName) -> NodeId {
    let i = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![PathSeg::Index(i)],
        ty: TensorType::new([d], DType::F32),
    });
    push(g, Op::Weight(i), &[])
}

#[test]
fn zero_norm_not_summed() {
    let mut g = graph(&[[Hidden, Hidden], [Ffn, Hidden]]);
    let [x, w0, w1] = [NodeId(0), NodeId(1), NodeId(2)];
    let gain = vec_w(&mut g, Ffn);
    let prev = push(&mut g, Op::Matmul, &[x, w0]);
    let mut v = push(&mut g, Op::Matmul, &[prev, w1]);
    for _ in 0..24 {
        let rms = row(&mut g, vec![Stage::Rms { eps: 1e-6 }], &[v]);
        let scaled = row(&mut g, vec![Stage::Mul], &[rms, gain]);
        v = row(&mut g, vec![Stage::Add], &[rms, scaled]);
    }
    finish(&mut g, v);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty() && placements(&s.graph) == [Replicated; 3]);
}

#[test]
fn non_norm_gain_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    let [x, up, dn] = [NodeId(0), NodeId(1), NodeId(2)];
    let gain = vec_w(&mut g, Hidden);
    let u = push(&mut g, Op::Matmul, &[x, up]);
    let u = row(&mut g, vec![Stage::Act(Act::Silu)], &[u]);
    let d = push(&mut g, Op::Matmul, &[u, dn]);
    let scaled = row(&mut g, vec![Stage::Mul], &[d, gain]);
    let out = row(&mut g, vec![Stage::Add], &[d, scaled]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty());
    assert_eq!(
        placements(&s.graph),
        [Placement::split(0), Placement::split(1), Replicated]
    );
}

#[test]
fn rotated_input_scale_splits() {
    let mut g = graph(&[[Hidden, Hidden], [Hidden, Hidden]]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let (su, sv) = (vec_w(&mut g, Hidden), vec_w(&mut g, Hidden));
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let up = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[up]);
    let up = row(&mut g, vec![Stage::Mul], &[up, sv]);
    let up = row(&mut g, vec![Stage::Act(Act::Relu)], &[up]);
    let shape = Shape(vec![Rows.into(), Hidden.into()]);
    let up = push(&mut g, Op::View(View::Reshape(shape)), &[up]);
    let dn = row(&mut g, vec![Stage::Mul], &[up, su]);
    let dn = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[dn]);
    let dn = push(&mut g, Op::Matmul, &[dn, w2]);
    let dn = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[dn]);
    let out = row(&mut g, vec![Stage::Add], &[x, dn]);
    finish(&mut g, out);
    let (s, p0) = (shard(&g, &Parts::even(2)).unwrap(), Placement::split(0));
    assert!(s.whole.is_empty() && placements(&s.graph) == [p0, Placement::split(1), p0, p0]);
}

#[test]
fn coupled_feeders_split() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn], [Hidden, Ffn]]);
    let [x, up, dn0, dn1] = [NodeId(0), NodeId(1), NodeId(2), NodeId(3)];
    let bias = vec_w(&mut g, Ffn);
    let m0 = push(&mut g, Op::Matmul, &[x, up]);
    let h0 = row(&mut g, vec![Stage::Add], &[m0, bias]);
    let d0 = push(&mut g, Op::Matmul, &[h0, dn0]);
    let x1 = row(&mut g, vec![Stage::Add], &[x, d0]);
    let m1 = push(&mut g, Op::Matmul, &[x1, up]);
    let h1 = row(&mut g, vec![Stage::Add], &[m1, bias]);
    let d1 = push(&mut g, Op::Matmul, &[h1, dn1]);
    let x2 = row(&mut g, vec![Stage::Add], &[x1, d1]);
    let d2 = push(&mut g, Op::Matmul, &[h1, dn1]);
    let out = row(&mut g, vec![Stage::Add], &[x2, d2]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(3)).unwrap();
    let ps = placements(&s.graph);
    assert!(s.whole.is_empty() && ps.iter().all(|p| matches!(p, Split { .. })));
}

#[test]
fn summed_k_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn], [Hidden, Hidden]]);
    (g.dims[1], g.dims[2]) = (Dim::fixed(Hidden, 14), Dim::fixed(Ffn, 12));
    let [x, w0, w1, w2] = [NodeId(0), NodeId(1), NodeId(2), NodeId(3)];
    let u = push(&mut g, Op::Matmul, &[x, w0]);
    let u = row(&mut g, vec![Stage::Act(Act::Silu)], &[u]);
    let sh = push(&mut g, Op::Matmul, &[u, w1]);
    let r = row(&mut g, vec![Stage::Rms { eps: 1e-6 }], &[x]);
    let p = push(&mut g, Op::Matmul, &[r, w2]);
    let add = row(&mut g, vec![Stage::Add], &[p, sh]);
    finish(&mut g, add);
    let even = |_: u32, _: &[usize], _: usize, c: usize| c.is_multiple_of(2);
    let s = shard_aligned(&g, &Parts::even(6), &even).unwrap();
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    let out = s.graph.entries[0].outputs[0].node;
    let sums = s.graph.nodes.iter().enumerate().filter(|&(i, n)| {
        let id = NodeId(i as u32);
        n.op == ar && (id == out || s.graph.nodes.iter().any(|u| u.args.contains(&id)))
    });
    assert!(sums.count() == 1 && placements(&s.graph)[2] == Split { axis: 1, groups: 7 });
}

#[test]
fn low_rank_sum_order() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]]);
    let h = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
    let low = push(&mut g, Op::Matmul, &[h, NodeId(2)]);
    let delta = push(&mut g, Op::Matmul, &[low, NodeId(3)]);
    let bent = row(&mut g, vec![Stage::Act(Act::Relu)], &[delta]);
    let mixed = row(&mut g, vec![Stage::Add], &[h, bent]);
    let o = push(&mut g, Op::Matmul, &[mixed, NodeId(4)]);
    let out = row(&mut g, vec![Stage::Add], &[NodeId(0), o]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    let (p0, p1) = (Placement::split(0), Placement::split(1));
    assert_eq!(placements(&s.graph), [p0, p1, p0, p1], "{:?}", s.whole);
}

#[test]
fn gather_heavy_threshold() {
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
