//! CPU SIMD Hadamard and scaled Hadamard parity tests.

use tessera_cpu as _;
use tessera_graph::{
    DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Op, Output, PathSeg, Port, Role,
    Row, Stage, TensorType, Weight,
};
use tessera_lower::{Device, Pick, Settings};
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, fill, max_abs_diff, weights};

fn make_graph(mode: u32, width: u64) -> Graph {
    let ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(width)], DType::F32);
    let st = TensorType::new(vec![DimExpr::Const(width)], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8)]);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("s".into())],
        ty: st.clone(),
    });
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    let s = push_node(&mut g, Op::Weight(0), vec![], st);
    let had = |g: &mut Graph, n| {
        push_node(
            g,
            Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
            vec![n],
            ty.clone(),
        )
    };
    let mul =
        |g: &mut Graph, a, b| push_node(g, Op::Row(Row(vec![Stage::Mul])), vec![a, b], ty.clone());
    let out = match mode {
        0 => had(&mut g, x),
        1 => {
            let scaled = mul(&mut g, x, s);
            had(&mut g, scaled)
        }
        _ => {
            let h = had(&mut g, x);
            mul(&mut g, h, s)
        }
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: ty.clone(),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

#[test]
fn cpu_hadamard_parity() {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let sizes = [(Rows, 5)];
    for (mode, rule) in [
        (0, "cpu_hadamard"),
        (1, "cpu_hadamard_scale"),
        (2, "cpu_hadamard_scale"),
    ] {
        let g = make_graph(mode, 256);
        let mut noise = Noise(41 + u64::from(mode));
        let stored = weights(&g, &mut noise);
        let input = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
        let want = tessera_interp::run(&g, &stored, 0, std::slice::from_ref(&input)).unwrap();
        let plan = tessera_lower::lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == rule), "mode={mode}");
        for mut runner in [
            tessera_run::open(plan.clone(), &settings).unwrap(),
            tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
        ] {
            for (at, w) in stored.iter().enumerate() {
                runner.load(at as u32, w.view()).unwrap();
            }
            let got = runner.run(&[input.view()]).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-5, "mode={mode}: off by {off:e}");
        }
    }
}
