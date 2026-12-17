//! Parity tests for native `cpu_elemwise`.

use tessera_cpu as _;
use tessera_graph::{DimName::*, EntryKind::Forward, Role::Logits, *};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick};
use tessera_testkit::max_abs_diff;

#[test]
fn elemwise_parity() {
    let mut cfg = tessera_run_device::testing::host();
    cfg.backend = Pick::Cpu;
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let st = TensorType::new(Vec::<DimExpr>::new(), DType::F32);
    let mk = |f: fn(usize) -> f32| Tensor::f32(vec![19, 73], (0..1387).map(f).collect());
    let t0 = mk(|i| i as f32 * 0.01 - 5.0);
    let t1 = mk(|i| (i % 13) as f32 * 0.2 - 1.0);
    let ins = [t0, t1, Tensor::f32(vec![], vec![0.375])];
    let feeds = [ins[0].view(), ins[1].view(), ins[2].view()];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 32), Dim::fixed(Hidden, 73)]);
    let (a, b, s, r) = (NodeId(0), NodeId(1), NodeId(2), |x| Op::Row(Row(vec![x])));
    let mut add = |op, args, ty| {
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        })
    };
    add(Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    add(Op::Input { entry: 0, port: 1 }, vec![], ty.clone());
    add(Op::Input { entry: 0, port: 2 }, vec![], st.clone());
    add(r(Stage::Add), vec![a, b], ty.clone());
    add(r(Stage::Add), vec![a, b], ty.clone());
    add(r(Stage::Mul), vec![NodeId(4), s], ty.clone());
    add(r(Stage::Scale(0.5)), vec![a], ty.clone());
    let p = |ty| Port { role: Logits, ty };
    let o = |node| Output { role: Logits, node };
    let inputs = vec![p(ty.clone()), p(ty), p(st)];
    let outputs = vec![o(NodeId(3)), o(NodeId(5)), o(NodeId(6))];
    g.entries.push(Entry {
        kind: Forward,
        inputs,
        outputs,
    });
    let want = tessera_interp::run(&g, &[], 0, &ins).unwrap();
    let plan = tessera_lower::lower(&g, 0, &[(Rows, 19)], &Device::guess(&cfg)).unwrap();
    assert_eq!(plan.steps.len(), 3);
    assert!(plan.steps.iter().all(|x| x.rule == "cpu_elemwise"));
    let mut r0 = tessera_run::open(plan.clone(), &cfg).unwrap();
    let mut r1 = tessera_run_device::testing::lockstep(plan, &cfg).unwrap();
    for r in [&mut r0, &mut r1] {
        for (got, w) in r.run(&feeds).unwrap().iter().zip(&want) {
            assert!(max_abs_diff(got.floats().unwrap(), w.floats().unwrap()) < 1e-5);
        }
    }
}
