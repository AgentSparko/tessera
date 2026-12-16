//! Vector-decay KDA delta rule parity and shape checks.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{noise, rows, run_step};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Device, Pick, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff, unit_keys};

fn check_parity(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{label}: non-finite output"
    );
    assert!(
        want.iter().all(|x| x.is_finite()),
        "{label}: non-finite ref"
    );
    let off = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    eprintln!(
        "PARITY {label}: n={} max_abs={off:.3e} cos={cos:.9}",
        got.len()
    );
    assert!(off < 1e-4, "{label}: off by {off:e}");
    assert!(cos > 0.999999, "{label}: cos {cos}");
}

/// Whole and ragged KDA vector decay match the interpreter.
#[test]
fn delta_kda_matches_interp() {
    let g = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 32,
        max_rows: None,
        heads: 4,
        kv_heads: 2,
        dk: 16,
        dv: 8,
        decay: graphs::Decay::Vector,
        taps: 0,
    });
    let mut draws = Noise(17);
    let inputs = [
        unit_keys(vec![2, 24, 2, 16], 16, &mut draws),
        unit_keys(vec![2, 24, 2, 16], 16, &mut draws),
        noise(vec![2, 24, 4, 8], &mut draws),
        Tensor::f32(
            vec![2, 24, 4, 16],
            (0..2 * 24 * 4 * 16).map(|_| -draws.draw().abs()).collect(),
        ),
        Tensor::f32(
            vec![2, 24, 4],
            (0..2 * 24 * 4)
                .map(|_| (draws.draw() + 1.0) / 2.0)
                .collect(),
        ),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap();
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for settings in runs().into_iter().chain([native.clone()]) {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 24)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.iter().all(|n| n.ends_with("delta")), "{names:?}");
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        let got = runner.run(&views).unwrap().remove(0);
        check_parity(
            got.floats().unwrap(),
            want[0].floats().unwrap(),
            &format!("whole {:?}", settings.backend),
        );
    }

    // Ragged kept state across prefill and decode batches.
    let rg = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 32,
        max_rows: Some(32),
        heads: 4,
        kv_heads: 2,
        dk: 16,
        dv: 8,
        decay: graphs::Decay::Vector,
        taps: 0,
    });
    let launches: [&[(u32, u32, u32)]; 2] = [&[(0, 0, 12), (1, 0, 7)], &[(0, 12, 1), (1, 7, 2)]];
    for settings in runs().into_iter().chain([native]) {
        let (mut store, mut runner) = (Store::default(), None);
        for batch in launches {
            let (slots, positions) = rows(batch);
            let n = slots.len();
            let step_inputs = [
                unit_keys(vec![n, 2, 16], 16, &mut draws),
                unit_keys(vec![n, 2, 16], 16, &mut draws),
                noise(vec![n, 4, 8], &mut draws),
                Tensor::f32(
                    vec![n, 4, 16],
                    (0..n * 4 * 16).map(|_| -draws.draw().abs()).collect(),
                ),
                Tensor::f32(
                    vec![n, 4],
                    (0..n * 4).map(|_| (draws.draw() + 1.0) / 2.0).collect(),
                ),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want = run_kept(&rg, &[], &mut store, 0, &step_inputs).unwrap();
            let device = Device::guess(&settings);
            let plan = lower(&rg, 0, &[(Seqs, 2), (Rows, n as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.iter().any(|n| n.ends_with("delta_rows")), "{names:?}");
            let got = run_step(&mut runner, plan, &settings, &step_inputs);
            check_parity(
                got.floats().unwrap(),
                want[0].floats().unwrap(),
                &format!("ragged {batch:?} {:?}", settings.backend),
            );
        }
    }
}

/// Scalar ragged delta lowers without fallback at decode and prefill.
#[test]
fn delta_scalar_lowering() {
    let g = tessera_testkit::graphs::ragged_delta(8, [48, 16, 128, 128], 2048);
    let dev = Device::guess(&Settings {
        backend: Pick::Gpu(tessera_lower::Backend::Cuda),
        ..host()
    });
    for rows in [1u64, 2048] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, ["delta_rows"]);
    }
}
