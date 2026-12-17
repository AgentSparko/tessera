//! Parity tests for native SIMD `cpu_rms_norm`, `cpu_add_rms_norm`, and `cpu_rope`.

use tessera_cpu as _;

use tessera_graph::{
    Dim,
    DimName::{Rows, Seqs},
};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick, Settings};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn check_graph(g: &tessera_graph::Graph, sizes: &[(tessera_graph::DimName, u64)], rule: &str) {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let mut noise = Noise(73);
    let stored = weights(g, &mut noise);
    let inputs: Vec<Tensor> = g.entries[0]
        .inputs
        .iter()
        .map(|p| tessera_testkit::fill(g, &p.ty, sizes, &mut noise).unwrap())
        .collect();
    let want = tessera_interp::run(g, &stored, 0, &inputs).unwrap();
    let device = Device::guess(&settings);
    let plan = tessera_lower::lower(g, 0, sizes, &device).unwrap();
    assert!(
        plan.steps.iter().any(|s| s.rule == rule),
        "expected {rule}, got {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let runners = [
        tessera_run::open(plan.clone(), &settings).unwrap(),
        tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
    ];
    for mut runner in runners {
        for (at, w) in stored.iter().enumerate() {
            runner.load(at as u32, w.view()).unwrap();
        }
        let got = runner.run(&feeds).unwrap();
        for (a, b) in got.iter().zip(&want) {
            let off = max_abs_diff(a.floats().unwrap(), b.floats().unwrap());
            assert!(off < 1e-4, "{rule}: off by {off:e}");
        }
    }
}

#[test]
fn norm_rope_parity() {
    for width in [17u64, 64, 256] {
        let g = tessera_testkit::graphs::residual_norm(&[Dim::bounded(Rows, 16)], width);
        check_graph(&g, &[(Rows, 13)], "cpu_add_rms_norm");
    }
    for width in [64u64, 256] {
        let g_part = tessera_testkit::graphs::partial_rope(
            &[Dim::bounded(Seqs, 4), Dim::bounded(Rows, 32)],
            width,
        );
        check_graph(&g_part, &[(Seqs, 2), (Rows, 17)], "cpu_rope");
    }
}
