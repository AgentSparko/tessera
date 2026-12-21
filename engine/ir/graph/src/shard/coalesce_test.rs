use crate::verify_test::push;
use crate::*;
use DimName::*;

/// A `[Rows, Hidden]` input, then one node per weight.
fn graph(dims: Vec<Dim>, weights: Vec<Weight>) -> Graph {
    let mut g = Graph::new(dims);
    g.weights = weights;
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(Placement::Replicated, DType::F32)],
        outputs: vec![],
    });
    push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    for w in 0..g.weights.len() as u32 {
        push(&mut g, Op::Weight(w), &[]);
    }
    g
}

#[test]
fn moe_coalesces_sums() {
    let dims = vec![
        Dim::fixed(Rows, 2),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 4),
    ];
    let shapes = [[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]];
    let weight = |(i, sh): (usize, [_; 2])| Weight {
        path: vec![PathSeg::Index(i as u32)],
        ty: TensorType::new(sh, DType::F32),
    };
    let mut g = graph(dims, shapes.into_iter().enumerate().map(weight).collect());
    let row = |s| Op::Row(Row(vec![s]));
    let x = NodeId(0);
    let start = NodeId(g.nodes.len() as u32);
    let mut branches = Vec::new();
    for [uw, dw] in [[NodeId(1), NodeId(2)], [NodeId(3), NodeId(4)]] {
        let m = push(&mut g, Op::Matmul, &[x, uw]);
        let u = push(&mut g, row(Stage::Act(Act::Relu)), &[m]);
        let d = push(&mut g, Op::Matmul, &[u, dw]);
        branches.push(push(&mut g, row(Stage::Rms { eps: 1e-6 }), &[d]));
    }
    let merged = push(&mut g, row(Stage::Add), &branches);
    let end = NodeId(g.nodes.len() as u32);
    let inputs = g.reads(start, end);
    let reg = Region::new(Composite::Moe, [start, end], inputs, vec![merged]);
    g.regions.push(reg);
    let res = push(&mut g, row(Stage::Add), &[x, merged]);
    g.entries[0].outputs.push(out(res.0));
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert_eq!(ar_count(&s.graph), 2);
    // Unresolved wire is declined until pinned.
    assert_eq!(ar_count(&coalesce_moe_sums(&s.graph, 2)), 2);
    let wired = s.graph.wired(DType::F32);
    assert_eq!(ar_count(&coalesce_moe_sums(&wired, 1)), 2);
    for ranks in [2, 3, 4] {
        assert_eq!(ar_count(&coalesce_moe_sums(&wired, ranks)), 1);
    }
}

#[test]
fn shard_argmax_rewrites_head() {
    let dims = vec![
        Dim::fixed(Rows, 3),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Vocab, 16),
    ];
    let head = Weight {
        path: vec![PathSeg::Field("head".into())],
        ty: TensorType::new([Vocab, Hidden], DType::F32),
    };
    let mut g = graph(dims, vec![head]);
    let logits = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
    let top = Op::Select(Select::TopK { k: 1u64.into() });
    let tokens = push(&mut g, top, &[logits]);
    for (role, node) in [(Role::Logits, logits), (Role::Tokens, tokens)] {
        g.entries[0].outputs.push(Output { role, node });
    }
    let s = shard(&g, &Parts::even(4)).unwrap().graph;
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let logits_n = s.node(s.entries[0].outputs[0].node);
    assert_eq!(logits_n.op, ag);
    assert_eq!(logits_n.ty.shape.0, vec![Rows.into(), Vocab.into()]);
    let tok_id = s.entries[0].outputs[1].node;
    let val = |d: &DimExpr| d.value(&s.dims, &|_| None);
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
            let dims: Vec<_> = n.ty.shape.0.iter().map(val).collect();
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

type Num = Option<Numerics>;

fn ar_count(g: &Graph) -> usize {
    let sum = Op::Row(Row(vec![Stage::AllReduce]));
    g.nodes.iter().filter(|n| n.op == sum).count()
}

fn tensor_ty(place: Placement, dtype: DType) -> TensorType {
    TensorType::new([Rows, Hidden], dtype).placed(place)
}

fn shaped(op: Op, args: &[u32], dtype: DType, place: Placement, numerics: Num) -> Node {
    Node {
        op,
        args: args.iter().copied().map(NodeId).collect(),
        ty: tensor_ty(place, dtype),
        numerics,
    }
}

fn node(op: Op, args: &[u32], place: Placement, numerics: Num) -> Node {
    shaped(op, args, DType::F32, place, numerics)
}

fn out(node: u32) -> Output {
    Output {
        role: Role::Logits,
        node: NodeId(node),
    }
}

fn port(place: Placement, dtype: DType) -> Port {
    Port {
        role: Role::Logits,
        ty: tensor_ty(place, dtype),
    }
}

fn region(kind: Composite, start: u32, end: u32, ins: &[u32], outs: &[u32]) -> Region {
    let ids = |v: &[u32]| v.iter().copied().map(NodeId).collect();
    Region::new(kind, [NodeId(start), NodeId(end)], ids(ins), ids(outs))
}

fn named(g: &Graph, reg: &mut Region, label: &str) -> u64 {
    let names = ["a", "b", "c"];
    let p = &reg.inputs;
    let ports: Vec<_> = p.iter().zip(names).map(|(&id, n)| (n, id)).collect();
    let outs = &names[..reg.outputs.len()];
    name_region(g, reg, label, &ports, outs, &[], &[]).unwrap();
    reg.named.as_ref().unwrap().body
}

fn entry_of(inputs: Vec<Port>, node: u32) -> Entry {
    Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![out(node)],
    }
}

fn sized_graph(nodes: Vec<Node>, rows: Dim, cols: u64, dtype: DType) -> Graph {
    let p = port(Placement::Partial, dtype);
    let last = nodes.len() as u32 - 1;
    let mut g = Graph::new(vec![rows, Dim::fixed(Hidden, cols)]);
    g.nodes = nodes;
    g.entries.push(entry_of(vec![p.clone(), p], last));
    g
}

fn pair_graph(rows: u64, cols: u64, dtype: DType) -> Graph {
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let num = Some(Numerics::default());
    let sum = || Op::Row(Row(vec![Stage::AllReduce]));
    let nodes = vec![
        shaped(Op::Input { entry: 0, port: 0 }, &[], dtype, part, None),
        shaped(Op::Input { entry: 0, port: 1 }, &[], dtype, part, None),
        shaped(sum(), &[0], dtype, rep, num),
        shaped(sum(), &[1], dtype, rep, num),
        shaped(Op::Row(Row(vec![Stage::Add])), &[2, 3], dtype, rep, None),
    ];
    let mut g = sized_graph(nodes, Dim::fixed(Rows, rows), cols, dtype);
    g.regions.push(region(Composite::Moe, 2, 5, &[0, 1], &[4]));
    g
}

fn hoist_graph(rows: Dim, cols: u64) -> Graph {
    let row = |s| Op::Row(Row(vec![s]));
    let num = Some(Numerics::default());
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], part, None),
        node(row(Stage::AllReduce), &[0], rep, num),
        node(Op::Input { entry: 0, port: 1 }, &[], part, None),
        node(row(Stage::Scale(0.5)), &[1], rep, None),
        node(row(Stage::Scale(0.5)), &[2], part, None),
        node(row(Stage::Scale(0.25)), &[4], part, None),
        node(row(Stage::Scale(2.0)), &[1], rep, None),
        node(row(Stage::AllReduce), &[5], rep, num),
        node(row(Stage::Add), &[3, 7], rep, None),
        node(row(Stage::Add), &[8, 6], rep, None),
    ];
    let mut g = sized_graph(nodes, rows, cols, DType::F32);
    g.regions.push(region(Composite::Moe, 1, 10, &[0], &[9]));
    g
}

#[test]
fn moe_subregion_hoist() {
    let named_cases = [
        (3, 4, 1, 3, "disjoint_mix", 8, 9),
        (4, 6, 2, 5, "in_cone_mix", 2, 4),
    ];
    for (s, e, i, o, label, ms, me) in named_cases {
        let mut g = hoist_graph(Dim::fixed(Rows, 2), 4);
        let mut reg = region(Composite::Named, s, e, &[i], &[o]);
        let body = named(&g, &mut reg, label);
        g.regions.push(reg);
        verify(&g).unwrap();
        let w = g.wired(DType::F32);
        let c = coalesce_moe_sums(&w, 2);
        assert_eq!((ar_count(&w), ar_count(&c)), (2, 1), "{label}");
        verify(&c).unwrap();
        let reg = c.regions.iter().find(|r| r.named.is_some()).unwrap();
        assert_eq!(reg.named.as_ref().unwrap().name, label);
        assert_eq!((reg.start, reg.end), (NodeId(ms), NodeId(me)));
        assert_eq!(body_hash(&c, reg), body, "{label}");
    }
    // Mixed and crossing sub-regions are declined.
    for reg in [
        region(Composite::Mlp, 2, 4, &[1], &[2, 3]),
        region(Composite::Mlp, 4, 7, &[2, 1], &[5, 6]),
    ] {
        let mut g = hoist_graph(Dim::fixed(Rows, 2), 4);
        g.regions.push(reg);
        verify(&g).unwrap();
        let c = coalesce_moe_sums(&g.wired(DType::F32), 2);
        assert_eq!(ar_count(&c), 2);
        verify(&c).unwrap();
    }
    // Enclosing named regions are declined with their body intact.
    let mut outer = hoist_graph(Dim::fixed(Rows, 2), 4);
    let mut reg = region(Composite::Named, 1, 8, &[0], &[3, 7, 6]);
    let outer_body = named(&outer, &mut reg, "outer_mix");
    outer.regions.push(reg);
    let mut pair = pair_graph(2, 4, DType::F32);
    pair.regions[0] = region(Composite::Moe, 2, 4, &[0, 1], &[2, 3]);
    let mut reg = region(Composite::Named, 2, 5, &[0, 1], &[4]);
    let pair_body = named(&pair, &mut reg, "enclosing_mix");
    pair.regions.push(reg);
    for (g, body) in [(outer, outer_body), (pair, pair_body)] {
        verify(&g).unwrap();
        let c = coalesce_moe_sums(&g.wired(DType::F32), 2);
        assert_eq!(ar_count(&c), 2);
        verify(&c).unwrap();
        let reg = c.regions.iter().find(|r| r.named.is_some()).unwrap();
        assert_eq!(body_hash(&c, reg), body);
    }
}

#[test]
fn subregion_order_guard() {
    let shapes = [
        (Dim::fixed(Rows, 1), 4096),
        (Dim::fixed(Rows, 32), 4096),
        (Dim::bounded(Rows, 32), 2048),
    ];
    for (rows, cols) in shapes {
        for ranks in [2, 3, 4] {
            for order in [Order::Fixed, Order::PerConfig] {
                if ranks < 4 && order == Order::PerConfig {
                    continue;
                }
                let want = 1 + usize::from(ranks > 2 && order == Order::Fixed);
                let mut g = hoist_graph(rows, cols);
                let mut reg = region(Composite::Named, 3, 4, &[1], &[3]);
                let body = named(&g, &mut reg, "disjoint_mix");
                g.regions.push(reg);
                for num in g.nodes.iter_mut().filter_map(|n| n.numerics.as_mut()) {
                    num.order = order;
                }
                verify(&g).unwrap();
                let w = g.wired(DType::F32);
                let c = coalesce_moe_sums(&w, ranks);
                assert_eq!(ar_count(&c), want, "{rows:?} {cols} {ranks} {order:?}");
                verify(&c).unwrap();
                if want == 1 {
                    let reg = c.regions.iter().find(|r| r.named.is_some()).unwrap();
                    assert_eq!(body_hash(&c, reg), body);
                } else {
                    assert_eq!(c, w);
                }
            }
        }
    }
}

#[test]
fn narrow_wire_crossovers() {
    let cases = [
        (1, 4096, DType::F32, DType::Bf16, 4),
        (1, 4096, DType::F32, DType::F16, 4),
        (2, 4096, DType::Bf16, DType::Bf16, 4),
        (64, 4096, DType::F32, DType::Bf16, 2),
        (64, 4096, DType::F32, DType::F16, 2),
    ];
    for (rows, cols, dtype, wire, ranks) in cases {
        let g = pair_graph(rows, cols, dtype).wired(wire);
        verify(&g).unwrap();
        let c = coalesce_moe_sums(&g, ranks);
        assert_eq!(ar_count(&c), 2, "{rows} {cols} {dtype:?} {wire:?} {ranks}");
        verify(&c).unwrap();
    }
}

#[test]
fn element_count_guard() {
    for (rows, want) in [(1048576, 2), (1048575, 1)] {
        let g = pair_graph(rows, 2048, DType::F32).wired(DType::F32);
        verify(&g).unwrap();
        let c = coalesce_moe_sums(&g, 2);
        assert_eq!(ar_count(&c), want, "{rows}");
        verify(&c).unwrap();
    }
}

fn reshape_pair_graph() -> Graph {
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let num = Some(Numerics::default());
    let reshape = Op::View(View::Reshape(Shape::from([Rows, Hidden])));
    let nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], part, None),
        node(Op::Input { entry: 0, port: 1 }, &[], part, None),
        node(Op::Row(Row(vec![Stage::AllReduce])), &[0], rep, num),
        node(Op::Row(Row(vec![Stage::AllReduce])), &[1], rep, num),
        node(reshape, &[2], rep, None),
        node(Op::Row(Row(vec![Stage::Scale(0.5)])), &[3], rep, None),
    ];
    let mut g = sized_graph(nodes, Dim::fixed(Rows, 2), 4, DType::F32);
    g.entries[0].outputs = vec![out(4), out(5)];
    g.regions
        .push(region(Composite::Moe, 2, 5, &[0, 1], &[4, 3]));
    g
}

#[test]
fn output_role_guard() {
    let mut direct = pair_graph(2, 4, DType::F32);
    direct.entries[0].outputs = vec![out(2), out(3)];
    direct.regions[0].outputs = vec![NodeId(2), NodeId(3)];
    for g in [direct, reshape_pair_graph()] {
        let w = g.wired(DType::F32);
        verify(&w).unwrap();
        let c = coalesce_moe_sums(&w, 2);
        assert_eq!((ar_count(&c), c == w), (2, true));
        verify(&c).unwrap();
    }
}

fn m2_graph(asym: bool) -> Graph {
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let num = Some(Numerics::default());
    let scale = |a| node(Op::Row(Row(vec![Stage::Scale(0.5)])), &[a], rep, None);
    let src = if asym {
        shaped(Op::Weight(0), &[], DType::F32, part, None)
    } else {
        node(Op::Input { entry: 0, port: 0 }, &[], part, None)
    };
    let entry = u32::from(!asym);
    let second = node(Op::Input { entry, port: 0 }, &[], part, None);
    let ar = |a| node(Op::Row(Row(vec![Stage::AllReduce])), &[a], rep, num);
    let (tail, sc_a) = if asym {
        (node(Op::Row(Row(vec![Stage::Add])), &[2, 3], rep, None), 2)
    } else {
        (scale(2), 3)
    };
    let nodes = vec![src, second, ar(0), ar(1), tail, scale(sc_a)];
    let inputs = vec![port(part, DType::F32)];
    let entries = vec![
        entry_of(inputs.clone(), 4),
        entry_of(if asym { vec![] } else { inputs }, 5),
    ];
    let mut g = Graph::new(vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)]);
    g.nodes = nodes;
    g.entries = entries;
    if asym {
        g.weights.push(Weight {
            path: vec![PathSeg::Index(0)],
            ty: tensor_ty(part, DType::F32),
        });
    }
    g.regions
        .push(region(Composite::Moe, 2, 6, &[0, 1], &[4, 5]));
    g
}

#[test]
fn entry_reachability_guard() {
    for g in [m2_graph(false), m2_graph(true)] {
        let w = g.wired(DType::F32);
        verify(&w).unwrap();
        let c = coalesce_moe_sums(&w, 2);
        assert_eq!(ar_count(&c), 2);
        assert_eq!(c, w);
        verify(&c).unwrap();
    }
}

#[test]
fn malformed_inputs_untouched() {
    let base = || pair_graph(2, 4, DType::F32);
    let mut bads = Vec::new();
    let mut bad = base();
    bad.regions[0].end = NodeId(6);
    bads.push(bad);
    let mut bad = base();
    bad.regions.push(region(Composite::Mlp, 0, 1, &[], &[0]));
    bad.regions[1].end = NodeId(u32::MAX);
    bads.push(bad);
    for arg in [5, 2] {
        let mut bad = base();
        bad.nodes[2].args[0] = NodeId(arg);
        bads.push(bad);
    }
    for bad in bads {
        let w = bad.wired(DType::F32);
        assert_eq!(coalesce_moe_sums(&w, 2), w);
    }
}

#[test]
fn shard_sliced_k() {
    let sh = |ax: Option<u32>, mg| {
        let d = [(Rows, 8), (Hidden, 4), (Vocab, 16)].map(|(n, v)| Dim::fixed(n, v));
        let ty = TensorType::new([Vocab, Hidden], DType::F32);
        let mut g = graph(d.into(), vec![Weight { path: vec![], ty }]);
        let y = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
        if let Some(axis) = ax {
            let (start, len) = (0u64.into(), (8u64 >> axis).into());
            let op = Op::View(View::Slice { axis, start, len });
            let s = push(&mut g, op, &[NodeId(1)]);
            push(&mut g, Op::Matmul, &[NodeId(0), s]);
        }
        g.entries[0].outputs.push(out(y.0));
        let p = Parts::even(2);
        let r = shard_with(&g, &p, &|_, _, _, _| true, MoeShard::Ep, mg);
        r.unwrap().graph
    };
    let (s, a) = (sh(Some(0), 1), Op::Row(Row(vec![Stage::AllReduce])));
    let p = Some(Numerics::pinned(DType::F32));
    assert_eq!(s.weights[0].ty.placement, Placement::split(1));
    let ok = |n: &&Node| n.op == a && n.numerics == p;
    assert_eq!(s.nodes.iter().filter(ok).count(), 2);
    let pl = |ax, mg| sh(ax, mg).weights[0].ty.placement;
    let (r, s0) = (Placement::Replicated, Placement::split(0));
    assert_eq!([pl(None, 1), pl(Some(1), 1), pl(Some(0), 999)], [s0, r, r]);
}
