//! Parity tests for GEMM-tiled CPU FlashAttention.

use tessera_cpu as _;

use tessera_graph::{
    Dim,
    DimName::{Context, Rows, Seqs},
};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick, Settings};
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn attend_tiled_parity() {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    for ([heads, kv_heads, width], sizes) in [
        ([4u64, 1, 256], [(Seqs, 1u64), (Rows, 29), (Context, 45)]),
        ([4, 2, 48], [(Seqs, 2), (Rows, 17), (Context, 37)]),
        ([4, 4, 64], [(Seqs, 1), (Rows, 70), (Context, 70)]),
    ] {
        let bounded = [
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 128),
            Dim::bounded(Context, 128),
        ];
        let g = tessera_testkit::graphs::attention(&bounded, [heads, kv_heads, width]);
        let mut noise = Noise(41);
        let stored = weights(&g, &mut noise);
        let inputs: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| tessera_testkit::fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = tessera_interp::run(&g, &stored, 0, &inputs).unwrap();
        let device = Device::guess(&settings);
        let plan = tessera_lower::lower(&g, 0, &sizes, &device).unwrap();
        assert!(
            plan.steps.iter().any(|s| s.rule == "cpu_attend_tiled"),
            "expected cpu_attend_tiled, got {:?}",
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
                assert!(
                    off < 1e-4,
                    "h={heads} kv={kv_heads} w={width}: off by {off:e}"
                );
            }
        }
    }
}
