use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, verify,
};
use tessera_graph_passes::{MoeShard, shard_with};
use tessera_interp::{Tensor, run, run_parts};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Site, ZoneKind, lower};
use tessera_rules as _;
use tessera_run::{Loopback, testing::host};
use tessera_trace::{Linear, Model};

fn node(op: Op, args: &[u32], sh: &[DimExpr], pl: Placement, num: Option<Numerics>) -> Node {
    let ty = TensorType {
        shape: Shape(sh.to_vec()),
        dtype: DType::F32,
        placement: pl,
    };
    Node {
        op,
        args: args.iter().copied().map(NodeId).collect(),
        ty,
        numerics: num,
    }
}
fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}
fn fill(sh: &[usize], sd: f32) -> Tensor {
    let v = (0..sh.iter().product())
        .map(|i| (i as f32 * 0.19 + sd).sin() * 0.25)
        .collect();
    Tensor::f32(sh.to_vec(), v)
}

fn moe_graph(nodes: Vec<Node>, outs: &[u32], end: u32) -> Graph {
    let inputs = [port(nodes[0].ty.clone()), port(nodes[1].ty.clone())].into();
    let outputs: Vec<_> = outs
        .iter()
        .map(|&i| Output {
            role: Role::Logits,
            node: NodeId(i),
        })
        .collect();
    let reg_out = outs.iter().copied().map(NodeId).collect();
    Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs,
        }],
        regions: vec![Region::new(
            Composite::Moe,
            [NodeId(2), NodeId(end)],
            vec![NodeId(0), NodeId(1)],
            reg_out,
        )],
    }
    .wired(DType::F32)
}

fn lower_all(g: &Graph, ranks: usize, pins: Pins) -> Vec<tessera_lower::Plan> {
    let dev = Device::guess(&host())
        .pinned(pins)
        .zoned(Cluster::mesh(ranks, ZoneKind::Cpu))
        .ranked((0..ranks as u32).collect());
    (0..ranks as u32)
        .map(|r| lower(g, 0, &[], &dev.clone().as_rank(r)).unwrap())
        .collect()
}

fn eval_lb(plans: &[tessera_lower::Plan], ws: &[Tensor], ins: &[Tensor]) -> Vec<Vec<f32>> {
    let mut lb = Loopback::open(plans, &host()).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| lb.load(i as u32, w.view()).unwrap());
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    lb.run(&views)
        .unwrap()
        .into_iter()
        .map(|t| t.view().to_f32().unwrap())
        .collect()
}
fn ag_count(g: &Graph) -> usize {
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    g.nodes.iter().filter(|n| n.op == ag).count()
}
fn align32(_: u32, _: &[usize], _: usize, n: usize) -> bool {
    n.is_multiple_of(32)
}
fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(u, v)| (u - v).abs() < tol)
}

#[test]
fn router_pin_loopback() {
    let sh_a = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_b = [DimExpr::Dim(Rows), DimExpr::Const(2), DimExpr::Const(2)];
    let sum = || Op::Row(Row(vec![Stage::AllReduce]));
    let (num, part, rep) = (
        Some(Numerics::default()),
        Placement::Partial,
        Placement::Replicated,
    );
    let g = moe_graph(
        vec![
            node(Op::Input { entry: 0, port: 0 }, &[], &sh_a, part, None),
            node(Op::Input { entry: 0, port: 1 }, &[], &sh_b, part, None),
            node(sum(), &[0], &sh_a, rep, num),
            node(sum(), &[1], &sh_b, rep, num),
            node(
                Op::View(View::Reshape(Shape(sh_a.to_vec()))),
                &[3],
                &sh_a,
                rep,
                None,
            ),
            node(Op::Row(Row(vec![Stage::Add])), &[2, 4], &sh_a, rep, None),
        ],
        &[5],
        6,
    );
    let ins = [
        Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]),
        Tensor::f32(vec![2, 2, 2], vec![-1.0; 8]),
    ];
    for (ranks, want) in [(2usize, 1.0 / 256.0), (4, 1.0 / 128.0)] {
        let c = tessera_graph_passes::coalesce_moe_sums(&g, ranks);
        verify(&c).unwrap();
        let pins = || {
            Pins::all(F32_FORM)
                .activations(F32_FORM)
                .outputs(F32_FORM)
                .site(Site::Router, BF16_FORM)
        };
        let a = eval_lb(&lower_all(&g, ranks, pins()), &[], &ins);
        let b = eval_lb(&lower_all(&c, ranks, pins()), &[], &ins);
        assert!(a[0] == b[0] && b[0] == vec![want; 8]);
    }
}

#[test]
fn output_role_preserved_loopback() {
    let sh = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let (part, rep, num) = (
        Placement::Partial,
        Placement::Replicated,
        Some(Numerics::default()),
    );
    let ar_op = Op::Row(Row(vec![Stage::AllReduce]));
    let g = moe_graph(
        vec![
            node(Op::Input { entry: 0, port: 0 }, &[], &sh, part, None),
            node(Op::Input { entry: 0, port: 1 }, &[], &sh, part, None),
            node(ar_op.clone(), &[0], &sh, rep, num),
            node(ar_op.clone(), &[1], &sh, rep, num),
            node(
                Op::View(View::Reshape(Shape(sh.to_vec()))),
                &[3],
                &sh,
                rep,
                None,
            ),
        ],
        &[2, 4],
        5,
    );
    verify(&g).unwrap();
    let c = tessera_graph_passes::coalesce_moe_sums(&g, 2);
    verify(&c).unwrap();
    let ar = |gr: &Graph| gr.nodes.iter().filter(|n| n.op == ar_op).count();
    assert_eq!((ar(&g), ar(&c)), (2, 2));
    let x = Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]);
    let plans = lower_all(
        &c,
        2,
        Pins::all(F32_FORM).activations(BF16_FORM).outputs(F32_FORM),
    );
    let outs = eval_lb(&plans, &[], &[x.clone(), x]);
    let want = (2.0_f32 + 2.0 / 512.0).to_bits();
    assert!(outs.len() == 2 && outs.iter().all(|o| o.iter().all(|v| v.to_bits() == want)));
}

#[test]
fn summed_k_loopback() {
    let m = Model::new(vec![
        Dim::fixed(Rows, 2),
        Dim::fixed(Hidden, 14),
        Dim::fixed(Ffn, 12),
    ]);
    let wt = |i, s: [tessera_graph::DimName; 2]| {
        Linear::of(m.weight(&[PathSeg::Index(i)], TensorType::new(s, DType::F32)))
    };
    let [inp] = m.entry(
        EntryKind::Forward,
        [port(TensorType::new([Rows, Hidden], DType::F32))],
    );
    let a = inp
        .matmul(&wt(0, [Ffn, Hidden]))
        .act(Act::Silu)
        .matmul(&wt(1, [Hidden, Ffn]));
    let b = inp.rms(1e-6).matmul(&wt(2, [Hidden, Hidden]));
    let g = m.finish([(Role::Logits, &b.add(&a))]);
    let align = |_: u32, _: &[usize], _: usize, c: usize| c.is_multiple_of(2);
    let sh = tessera_graph_passes::shard_aligned(&g, &Parts::even(6), &align)
        .unwrap()
        .graph
        .wired(DType::F32);
    assert_eq!(
        sh.weights[2].ty.placement,
        Placement::Split { axis: 1, groups: 7 }
    );
    let ws = [
        fill(&[12, 14], 1.0),
        fill(&[14, 12], 2.0),
        fill(&[14, 14], 3.0),
    ];
    let x = fill(&[2, 14], 0.5);
    let ref_out = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    let plans = lower_all(
        &sh,
        6,
        Pins::all(F32_FORM).activations(F32_FORM).outputs(F32_FORM),
    );
    let got = eval_lb(&plans, &ws, &[x]);
    assert!(close(&got[0], ref_out[0].floats().unwrap(), 1e-5));
}

#[test]
fn exported_gather_pin() {
    let (m, c) = (Model::new(vec![Dim::fixed(Rows, 2)]), DimExpr::Const);
    let wt = |k: &str, n| {
        Linear::of(m.weight(
            &[PathSeg::Field(k.into())],
            TensorType::new(vec![c(n), c(1024)], DType::F32),
        ))
    };
    let [x] = m.entry(
        EntryKind::Forward,
        [port(TensorType::new(
            vec![Rows.into(), c(1024)],
            DType::F32,
        ))],
    );
    let (a, b) = (x.matmul(&wt("a", 1536)), x.matmul(&wt("b", 576)));
    let g = m.finish([(Role::Logits, &a), (Role::Logits, &b)]);
    let sh = shard_with(&g, &Parts::even(4), &align32, MoeShard::Ep, 3_500_000)
        .unwrap()
        .graph;
    assert_eq!(ag_count(&sh), 2);
    let plans = lower_all(
        &sh,
        4,
        Pins::all(F32_FORM).activations(BF16_FORM).outputs(F32_FORM),
    );
    for p in &plans {
        let ags: Vec<_> = p.steps.iter().filter(|s| s.kernel.crosses()).collect();
        assert!(p.outputs.len() == 2 && p.outputs.iter().all(|o| o.slot.form.name() == "f32"));
        assert!(
            ags.len() == 2
                && ags
                    .iter()
                    .all(|s| s.reads[0].form.name() == "f32" && s.write.form.name() == "f32")
        );
    }
    let mut xv = vec![0.0f32; 2048];
    (xv[0], xv[1], xv[1024], xv[1025]) = (1.0, 1.0 / 512.0, 1.0, 3.0 / 512.0);
    let mk_w = |n| {
        let mut d = vec![0.0f32; n * 1024];
        (0..n).for_each(|r| (d[r * 1024], d[r * 1024 + 1]) = (1.0, 1.0));
        Tensor::f32(vec![n, 1024], d)
    };
    let (ws, x) = ([mk_w(1536), mk_w(576)], Tensor::f32(vec![2, 1024], xv));
    let want = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    for (g_o, w_o) in eval_lb(&plans, &ws, &[x]).iter().zip(&want) {
        assert!(close(g_o, w_o.floats().unwrap(), 1e-6));
    }
}

#[test]
fn gather_coalesce_parity() {
    let x = fill(&[2, 1024], 0.3);
    for (w0, w1, act, kind) in [
        (896u64, 3584u64, true, Composite::Moe),
        (1536, 576, false, Composite::Attention),
    ] {
        let m = Model::new(vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 1024)]);
        let ty2 = |r| TensorType::new(vec![r, Hidden.into()], DType::F32);
        let wt = |i, n| Linear::of(m.weight(&[PathSeg::Index(i)], ty2(DimExpr::Const(n))));
        let [inp] = m.entry(EntryKind::Forward, [port(ty2(Rows.into()))]);
        let [out] = m.composite(kind, || {
            let m0 = inp.matmul(&wt(0, w0));
            let a0 = if act { m0.act(Act::Sigmoid) } else { m0 };
            [a0.concat(&inp.matmul(&wt(1, w1)))]
        });
        let g = m.finish([(Role::Logits, &out)]);
        let ws = [
            fill(&[w0 as usize, 1024], 1.1),
            fill(&[w1 as usize, 1024], 2.3),
        ];
        let want = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
        let wf = want[0].floats().unwrap();
        for ranks in [4usize, 6] {
            let parts = Parts::even(ranks);
            let sh = shard_with(&g, &parts, &align32, MoeShard::Ep, 500_000).unwrap();
            assert_eq!(ag_count(&sh.graph), 1);
            let got = run_parts(&sh.graph, &ws, 0, std::slice::from_ref(&x), &parts).unwrap();
            let gf = got[0].floats().unwrap();
            assert!(gf.len() == wf.len() && gf.iter().zip(wf).all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }
}
