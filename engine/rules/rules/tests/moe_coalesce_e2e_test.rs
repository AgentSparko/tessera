use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, MoeShard, Node,
    NodeId, Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, coalesce_moe_sums, shard_aligned, shard_with, verify,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Plan, Site, ZoneKind, lower};
use tessera_rules as _;
use tessera_run::{Loopback, testing::host};
use tessera_trace::{Linear, Model};

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn node(op: Op, args: &[u32], sh: &[DimExpr], p: Placement, n: Option<Numerics>) -> Node {
    let ty = TensorType {
        shape: Shape(sh.to_vec()),
        dtype: DType::F32,
        placement: p,
    };
    Node {
        op,
        args: args.iter().copied().map(NodeId).collect(),
        ty,
        numerics: n,
    }
}

fn lower_all(g: &Graph, ranks: u32, cluster: Cluster, pins: Pins) -> Vec<Plan> {
    let dev = Device::guess(&host())
        .pinned(pins)
        .zoned(cluster)
        .ranked((0..ranks).collect());
    (0..ranks)
        .map(|r| lower(g, 0, &[], &dev.clone().as_rank(r)).unwrap())
        .collect()
}

fn eval_lb(plans: &[Plan], ws: &[Tensor], xs: &[Tensor]) -> Vec<Vec<f32>> {
    let mut lb = Loopback::open(plans, &host()).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| lb.load(i as u32, w.view()).unwrap());
    let views: Vec<_> = xs.iter().map(Tensor::view).collect();
    lb.run(&views)
        .unwrap()
        .into_iter()
        .map(|o| o.view().to_f32().unwrap())
        .collect()
}

fn assert_close(got: &[f32], want: &Tensor, eps: f32) {
    assert!(
        got.iter()
            .zip(want.floats().unwrap())
            .all(|(a, b)| (a - b).abs() < eps)
    );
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
    let reshape = Op::View(View::Reshape(Shape(sh_a.to_vec())));
    let nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], &sh_a, part, None),
        node(Op::Input { entry: 0, port: 1 }, &[], &sh_b, part, None),
        node(sum(), &[0], &sh_a, rep, num),
        node(sum(), &[1], &sh_b, rep, num),
        node(reshape, &[3], &sh_a, rep, None),
        node(Op::Row(Row(vec![Stage::Add])), &[2, 4], &sh_a, rep, None),
    ];
    let inputs = [0, 1].map(|i| port(nodes[i].ty.clone())).to_vec();
    let out = Output {
        role: Role::Logits,
        node: NodeId(5),
    };
    let entry = Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![out],
    };
    let reg = Region::new(
        Composite::Moe,
        [NodeId(2), NodeId(6)],
        vec![NodeId(0), NodeId(1)],
        vec![NodeId(5)],
    );
    let g = Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes,
        entries: vec![entry],
        regions: vec![reg],
    }
    .wired(DType::F32);
    let c = coalesce_moe_sums(&g, 2);
    verify(&c).unwrap();
    let pins = Pins::all(F32_FORM)
        .activations(F32_FORM)
        .outputs(F32_FORM)
        .site(Site::Router, BF16_FORM);
    let xs = [
        Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]),
        Tensor::f32(vec![2, 2, 2], vec![-1.0; 8]),
    ];
    let cl = Cluster::two("a", "b");
    let a = &eval_lb(&lower_all(&g, 2, cl.clone(), pins.clone()), &[], &xs)[0];
    let b = &eval_lb(&lower_all(&c, 2, cl, pins), &[], &xs)[0];
    assert_eq!(a, b);
    assert_eq!(*b, vec![1.0 / 256.0; 8]);
}

#[test]
fn summed_k_loopback() {
    let m = Model::new(vec![
        Dim::fixed(Rows, 2),
        Dim::fixed(Hidden, 14),
        Dim::fixed(Ffn, 12),
    ]);
    let [x] = m.entry(
        EntryKind::Forward,
        [port(TensorType::new([Rows, Hidden], DType::F32))],
    );
    let mut i = 0u32;
    let [w0, w1, w2] = [[Ffn, Hidden], [Hidden, Ffn], [Hidden, Hidden]].map(|s| {
        let w = Linear::of(m.weight(&[PathSeg::Index(i)], TensorType::new(s, DType::F32)));
        i += 1;
        w
    });
    let out = x
        .rms(1e-6)
        .matmul(&w2)
        .add(&x.matmul(&w0).act(Act::Silu).matmul(&w1));
    let g = m.finish([(Role::Logits, &out)]);
    let sh = shard_aligned(&g, &Parts::even(6), &|_, _, _, c| c.is_multiple_of(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    assert_eq!(
        sh.weights[2].ty.placement,
        Placement::Split { axis: 1, groups: 7 }
    );
    let fill = |sh: &[usize], s: f32| {
        let d = (0..sh.iter().product())
            .map(|k| (k as f32 * 0.19 + s).sin() * 0.25)
            .collect();
        Tensor::f32(sh.to_vec(), d)
    };
    let ws = [(12, 14, 1.0), (14, 12, 2.0), (14, 14, 3.0)].map(|(a, b, s)| fill(&[a, b], s));
    let x = fill(&[2, 14], 0.5);
    let want = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    let pins = Pins::all(F32_FORM).activations(F32_FORM).outputs(F32_FORM);
    let plans = lower_all(&sh, 6, Cluster::mesh(6, ZoneKind::Cpu), pins);
    assert_close(&eval_lb(&plans, &ws, &[x])[0], &want[0], 1e-5);
}

#[test]
fn exported_gather_pin() {
    let (m, c) = (Model::new(vec![Dim::fixed(Rows, 2)]), DimExpr::Const);
    let wt = |k: &str, n| {
        let ty = TensorType::new(vec![c(n), c(1024)], DType::F32);
        Linear::of(m.weight(&[PathSeg::Field(k.into())], ty))
    };
    let x_ty = TensorType::new(vec![Rows.into(), c(1024)], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [port(x_ty)]);
    let (a, b) = (x.matmul(&wt("a", 1536)), x.matmul(&wt("b", 576)));
    let g = m.finish([(Role::Logits, &a), (Role::Logits, &b)]);
    let sh = shard_with(
        &g,
        &Parts::even(4),
        &|_, _, _, n| n.is_multiple_of(32),
        MoeShard::Ep,
        3_500_000,
    )
    .unwrap()
    .graph;
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    assert_eq!(sh.nodes.iter().filter(|n| n.op == ag).count(), 2);
    let pins = Pins::all(F32_FORM).activations(BF16_FORM).outputs(F32_FORM);
    let plans = lower_all(&sh, 4, Cluster::mesh(4, ZoneKind::Cpu), pins);
    for p in &plans {
        assert!(p.outputs.len() == 2 && p.outputs.iter().all(|o| o.slot.form.name() == "f32"));
        let ags: Vec<_> = p.steps.iter().filter(|s| s.kernel.crosses()).collect();
        assert_eq!(ags.len(), 2);
        assert!(
            ags.iter()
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
        assert_close(g_o, w_o, 1e-6);
    }
}
