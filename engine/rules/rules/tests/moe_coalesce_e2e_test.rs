use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight, verify,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Site, ZoneKind, lower};
use tessera_rules as _;
use tessera_run::{Loopback, testing::host};

fn node(
    op: Op,
    args: &[u32],
    shape: &[DimExpr],
    placement: Placement,
    numerics: Option<Numerics>,
) -> Node {
    Node {
        op,
        args: args.iter().copied().map(NodeId).collect(),
        ty: TensorType {
            shape: Shape(shape.to_vec()),
            dtype: DType::F32,
            placement,
        },
        numerics,
    }
}

fn router_pin_graph() -> Graph {
    let sh_a = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_b = [DimExpr::Dim(Rows), DimExpr::Const(2), DimExpr::Const(2)];
    let sum = || Op::Row(Row(vec![Stage::AllReduce]));
    let num = Some(Numerics::default());
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let reshape = Op::View(View::Reshape(Shape(sh_a.to_vec())));
    let nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], &sh_a, part, None),
        node(Op::Input { entry: 0, port: 1 }, &[], &sh_b, part, None),
        node(sum(), &[0], &sh_a, rep, num),
        node(sum(), &[1], &sh_b, rep, num),
        node(reshape, &[3], &sh_a, rep, None),
        node(Op::Row(Row(vec![Stage::Add])), &[2, 4], &sh_a, rep, None),
    ];
    let inputs = [nodes[0].ty.clone(), nodes[1].ty.clone()]
        .into_iter()
        .map(|ty| Port {
            role: Role::Logits,
            ty,
        })
        .collect();
    Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(5),
            }],
        }],
        regions: vec![Region::new(
            Composite::Moe,
            [NodeId(2), NodeId(6)],
            vec![NodeId(0), NodeId(1)],
            vec![NodeId(5)],
        )],
    }
}

#[test]
fn router_pin_loopback() {
    let g = router_pin_graph().wired(DType::F32);
    let c = tessera_graph_passes::coalesce_moe_sums(&g, 2);
    verify(&c).unwrap();
    let settings = host();
    let pins = Pins::all(F32_FORM)
        .activations(F32_FORM)
        .outputs(F32_FORM)
        .site(Site::Router, BF16_FORM);
    let dev = Device::guess(&settings)
        .pinned(pins)
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1]);
    let x = Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]);
    let y = Tensor::f32(vec![2, 2, 2], vec![-1.0; 8]);
    let eval = |gr: &Graph| {
        let plans = [0, 1].map(|r| lower(gr, 0, &[], &dev.clone().as_rank(r)).unwrap());
        let mut lb = Loopback::open(&plans, &settings).unwrap();
        lb.run(&[x.view(), y.view()]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap()
    };
    let a = eval(&g);
    let b = eval(&c);
    assert_eq!(a, b);
    assert_eq!(b, vec![1.0 / 256.0; 8]);

    let c4 = tessera_graph_passes::coalesce_moe_sums(&g, 4);
    verify(&c4).unwrap();
    let dev4 = Device::guess(&settings)
        .pinned(
            Pins::all(F32_FORM)
                .activations(F32_FORM)
                .outputs(F32_FORM)
                .site(Site::Router, BF16_FORM),
        )
        .zoned(Cluster::mesh(4, ZoneKind::Cpu))
        .ranked(vec![0, 1, 2, 3]);
    let eval4 = |gr: &Graph| {
        let plans: Vec<_> = (0..4)
            .map(|r| lower(gr, 0, &[], &dev4.clone().as_rank(r)).unwrap())
            .collect();
        let mut lb = Loopback::open(&plans, &settings).unwrap();
        lb.run(&[x.view(), y.view()]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap()
    };
    let a4 = eval4(&g);
    let b4 = eval4(&c4);
    assert_eq!(a4, b4);
    assert_eq!(b4, vec![1.0 / 128.0; 8]);
}

#[test]
fn output_role_preserved_loopback() {
    let sh = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let num = Some(Numerics::default());
    let nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], &sh, part, None),
        node(Op::Input { entry: 0, port: 1 }, &[], &sh, part, None),
        node(Op::Row(Row(vec![Stage::AllReduce])), &[0], &sh, rep, num),
        node(Op::Row(Row(vec![Stage::AllReduce])), &[1], &sh, rep, num),
        node(
            Op::View(View::Reshape(Shape(sh.to_vec()))),
            &[3],
            &sh,
            rep,
            None,
        ),
    ];
    let inputs = (0..2)
        .map(|_| Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32).placed(part),
        })
        .collect();
    let g = Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs: vec![
                Output {
                    role: Role::Logits,
                    node: NodeId(2),
                },
                Output {
                    role: Role::Logits,
                    node: NodeId(4),
                },
            ],
        }],
        regions: vec![Region::new(
            Composite::Moe,
            [NodeId(2), NodeId(5)],
            vec![NodeId(0), NodeId(1)],
            vec![NodeId(2), NodeId(4)],
        )],
    };
    let g = g.wired(DType::F32);
    verify(&g).unwrap();
    let ar = |gr: &Graph| {
        gr.nodes
            .iter()
            .filter(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])))
            .count()
    };
    let c = tessera_graph_passes::coalesce_moe_sums(&g, 2);
    assert_eq!((ar(&g), ar(&c)), (2, 2));
    verify(&c).unwrap();

    let settings = host();
    let pins = Pins::all(F32_FORM).activations(BF16_FORM).outputs(F32_FORM);
    let dev = Device::guess(&settings)
        .pinned(pins)
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1]);
    let x = Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]);
    let plans = [0, 1].map(|r| lower(&c, 0, &[], &dev.clone().as_rank(r)).unwrap());
    let mut lb = Loopback::open(&plans, &settings).unwrap();
    let outs = lb.run(&[x.view(), x.view()]).unwrap();
    let want = (2.0_f32 + 2.0 / 512.0).to_bits();
    assert_eq!(outs.len(), 2);
    for out in outs {
        let bits: Vec<u32> = out
            .view()
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, vec![want; 8]);
    }
}

#[test]
fn summed_k_loopback() {
    let sh_h = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_f = [DimExpr::Dim(Rows), DimExpr::Dim(Ffn)];
    let w_ty = |s: [tessera_graph::DimName; 2]| TensorType::new(s, DType::F32);
    let shapes = [[Ffn, Hidden], [Hidden, Ffn], [Hidden, Hidden]];
    let weights = shapes
        .into_iter()
        .enumerate()
        .map(|(i, s)| Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty: w_ty(s),
        })
        .collect();
    let rep = Placement::Replicated;
    let num = Some(Numerics::default());
    let mut nodes = vec![node(Op::Input { entry: 0, port: 0 }, &[], &sh_h, rep, None)];
    for (i, s) in shapes.into_iter().enumerate() {
        nodes.push(Node {
            op: Op::Weight(i as u32),
            args: vec![],
            ty: w_ty(s),
            numerics: None,
        });
    }
    let ops = [
        (Op::Matmul, &[0, 1][..], &sh_f[..], num),
        (Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[4], &sh_f, None),
        (Op::Matmul, &[5, 2], &sh_h, num),
        (
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            &[0],
            &sh_h,
            num,
        ),
        (Op::Matmul, &[7, 3], &sh_h, num),
        (Op::Row(Row(vec![Stage::Add])), &[8, 6], &sh_h, None),
    ];
    nodes.extend(
        ops.into_iter()
            .map(|(op, a, sh, n)| node(op, a, sh, rep, n)),
    );
    let g = Graph {
        version: tessera_graph::VERSION,
        dims: vec![
            Dim::fixed(Rows, 2),
            Dim::fixed(Hidden, 14),
            Dim::fixed(Ffn, 12),
        ],
        weights,
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Logits,
                ty: w_ty([Rows, Hidden]),
            }],
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(9),
            }],
        }],
        regions: vec![],
    };
    let align = |_: u32, _: &[usize], _: usize, c: usize| c.is_multiple_of(2);
    let sh = tessera_graph_passes::shard_aligned(&g, &Parts::even(6), &align)
        .unwrap()
        .graph
        .wired(DType::F32);
    assert_eq!(
        sh.weights[2].ty.placement,
        Placement::Split { axis: 1, groups: 7 }
    );
    let fill = |shape: &[usize], seed: f32| {
        let data = (0..shape.iter().product())
            .map(|i| (i as f32 * 0.19 + seed).sin() * 0.25)
            .collect();
        Tensor::f32(shape.to_vec(), data)
    };
    let ws = vec![
        fill(&[12, 14], 1.0),
        fill(&[14, 12], 2.0),
        fill(&[14, 14], 3.0),
    ];
    let x = fill(&[2, 14], 0.5);
    let ref_out = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    let settings = host();
    let dev = Device::guess(&settings)
        .pinned(Pins::all(F32_FORM).activations(F32_FORM).outputs(F32_FORM))
        .zoned(Cluster::mesh(6, ZoneKind::Cpu))
        .ranked((0..6).collect());
    let plans: Vec<_> = (0..6)
        .map(|r| lower(&sh, 0, &[], &dev.clone().as_rank(r)).unwrap())
        .collect();
    let mut lb = Loopback::open(&plans, &settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        lb.load(i as u32, w.view()).unwrap();
    }
    let got = lb.run(&[x.view()]).unwrap()[0].view().to_f32().unwrap();
    assert!(
        got.iter()
            .zip(ref_out[0].floats().unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
}
