//! Parity tests for native SIMD `cpu_gated_act`.

use tessera_cpu as _;
use tessera_graph::{DimName::*, EntryKind::Forward, Role::Logits, *};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick};
use tessera_testkit::max_abs_diff;

#[test]
fn gated_act_parity() {
    let mut cfg = tessera_run_device::testing::host();
    cfg.backend = Pick::Cpu;
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let v0: Vec<f32> = (0..1387).map(|i| i as f32 * 0.01 - 6.0).collect();
    let v1: Vec<f32> = (0..1387).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let ins = [Tensor::f32(vec![19, 73], v0), Tensor::f32(vec![19, 73], v1)];
    let feeds = [ins[0].view(), ins[1].view()];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 32), Dim::fixed(Hidden, 73)]);
    let (numerics, a, b, h, node) = (None, NodeId(0), NodeId(1), NodeId(2), NodeId(3));
    let mk = |op, args| Node {
        op,
        args,
        ty: ty.clone(),
        numerics,
    };
    g.nodes.extend([
        mk(Op::Input { entry: 0, port: 0 }, vec![]),
        mk(Op::Input { entry: 0, port: 1 }, vec![]),
        mk(Op::Row(Row(vec![Stage::Act(Act::GeluTanh)])), vec![a]),
        mk(Op::Row(Row(vec![Stage::Mul])), vec![h, b]),
    ]);
    let p = Port { role: Logits, ty };
    let out = Output { role: Logits, node };
    g.entries.push(Entry {
        kind: Forward,
        inputs: vec![p.clone(), p],
        outputs: vec![out],
    });
    for act in [Act::GeluTanh, Act::Silu] {
        g.nodes[2].op = Op::Row(Row(vec![Stage::Act(act)]));
        let want = tessera_interp::run(&g, &[], 0, &ins).unwrap();
        let plan = tessera_lower::lower(&g, 0, &[(Rows, 19)], &Device::guess(&cfg)).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "cpu_gated_act"));
        let r0 = tessera_run::open(plan.clone(), &cfg).unwrap();
        let r1 = tessera_run_device::testing::lockstep(plan, &cfg).unwrap();
        for mut r in [r0, r1] {
            let got = r.run(&feeds).unwrap().remove(0);
            assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
        }
    }
}
