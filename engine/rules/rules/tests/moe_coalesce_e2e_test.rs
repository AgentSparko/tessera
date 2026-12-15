use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight, coalesce_moe_sums, shard_aligned, verify,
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
    let c = coalesce_moe_sums(&g, 2);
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
    let sh = shard_aligned(&g, &Parts::even(6), &align)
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

#[test]
#[rustfmt::skip]
fn ling_sm121_dispatch() {
    use tessera_rule_cases::testing::trellis::{grid, low, moe_dev, moe_graph, moe_spec, sm120};
    let mut gb10 = sm120("NVIDIA GB10", 48, 273e9); gb10.arch = "sm_121".into(); let dev = moe_dev(&gb10, tessera_lower::Compute::Bf16, "trellis_k4_mul1", true);
    let (mut ovr, mut tgt, mut pmr, mut ppe, mut mpe) = (dev.clone(), dev.clone(), dev.clone(), dev.clone(), dev.clone());
    ovr.knobs.set("picked_trellis_decode:fc1_split_k", 4).unwrap(); tgt.knobs.set("picked_trellis_decode:fc1_sk_target", 384).unwrap(); pmr.knobs.set("picked_trellis:pre_min_rows", 4096).unwrap(); ppe.knobs.set("picked_trellis:pre_min_rows_per_expert", 8).unwrap(); mpe.knobs.set("picked_trellis_moe_prefill:min_rows_per_expert", 1).unwrap();
    let (pf, dec) = (|p: &tessera_lower::Plan| p.steps.iter().any(|s| s.rule == "picked_trellis_moe_prefill"), |p: &tessera_lower::Plan| p.steps.iter().any(|s| s.rule == "picked_trellis_decode"));
    for (ffn, want_sk) in [(384usize, [8usize, 3, 2, 1, 1]), (640, [5, 2, 1, 1, 1])] { let g = moe_graph(moe_spec([512, 8, 4096, ffn], [true, true], None, true), None);
        for (m, sk) in [1u64, 3, 8, 16, 32].into_iter().zip(want_sk) { let (pd, pt) = (low(&g, m, &dev), low(&g, m, &tgt)); assert!(dec(&pd) && !pf(&pd) && grid(&pd, "picked_trellis_dec_fc1").1 >= (ffn / 128) * 2 * 6 && grid(&pt, "picked_trellis_dec_fc1").1 == (ffn / 128) * 2 * sk); } assert_eq!((grid(&low(&g, 16, &ovr), "picked_trellis_dec_fc1").1, grid(&low(&g, 16, &dev), "picked_trellis_dec_fc1").1), ((ffn / 128) * 2 * 4, (ffn / 128) * 2 * if ffn > 384 { 6 } else { 8 }));
        for m in [33u64, 40, 64, 127] { let p = low(&g, m, &dev); assert!(!pf(&p) && !dec(&p)); } assert!(pf(&low(&g, 128, &dev)) && !dec(&low(&g, 128, &dev)) && low(&g, 128, &dev).steps.iter().any(|s| s.kernel.name() == "picked_trellis_group" && s.kernel.sizes()[2] == 16)); for d in [&pmr, &ppe] { assert!(!pf(&low(&g, 128, d)) && pf(&low(&g, 512, d))); } assert!(!pf(&low(&g, 63, &mpe)) && pf(&low(&g, 64, &mpe))); } }
