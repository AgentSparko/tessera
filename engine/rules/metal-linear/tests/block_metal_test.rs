//! Verifies native Metal block-quantized decode against CPU reference.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Backend, Device, Pins, Plan, Settings, Shape, Source, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff};

/// `k` inputs to `n` outputs, at most `max_rows` rows.
fn linear(max_rows: u64, k: u64, n: u64) -> Graph {
    graphs::linear(&[Dim::bounded(Rows, max_rows)], k, n)
}

/// Runs `plan` against the CPU on `form`-rounded weights.
fn matches_cpu(
    settings: &Settings,
    plan: Plan,
    g: &Graph,
    weights: &[Tensor],
    x: Tensor,
    case: &str,
) {
    let want = run(g, weights, 0, std::slice::from_ref(&x)).unwrap();
    let got = run_floats(plan, settings, weights, &[x]);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert!(got.iter().all(|v| v.is_finite()), "non-finite {case}");
    assert!(want.iter().all(|v| v.is_finite()));
    let off = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    assert!(off < 2e-3 && cos > 0.99999, "{case}: off={off:e} cos={cos}");
}

/// Seed, forms, `(k, n)` shapes, rows, and `block_metal` knobs.
type Run<'a> = (
    u64,
    &'a [&'a str],
    &'a [(u64, u64)],
    &'a [usize],
    &'a [&'a str],
);

fn check_runs(split: bool, runs: &[Run]) {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    for &(seed, forms, cases, rows, knobs) in runs {
        let mut draws = Noise(seed);
        for &(k, n) in cases {
            let g = linear(16, k, n);
            let w = draws.tensor(vec![n as usize, k as usize]);
            for &name in forms {
                let form = named(name).unwrap();
                let weights = [rounded(form, &w)];
                for &m in rows {
                    let x = draws.tensor(vec![m, k as usize]);
                    let device = Device::guess(&settings)
                        .favoring("block_metal")
                        .pinned(Pins::all(form));
                    let specs: Vec<_> = knobs.iter().map(|k| format!("block_metal:{k}")).collect();
                    let device = tuned(&device, &specs);
                    let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
                    let mut expected = vec![form.suffixed("block_metal")];
                    if split {
                        expected.push("block_metal_reduce");
                    }
                    assert_eq!(names(&plan), expected, "m={m} {name} {k}x{n} {knobs:?}");
                    let case = format!("{name} {m}x{k}->{n} {knobs:?}");
                    matches_cpu(&settings, plan, &g, &weights, x, &case);
                }
            }
        }
    }
}

const G32: &[&str] = &[
    "mxfp8",
    "mxint8",
    "mxfp4",
    "q8_0",
    "int4_g32",
    "q4_0",
    "rocmfp4",
    "rocmfp4_fast",
    "rocmfp2",
];
const FP8: &[&str] = &["fp8_g128"];
const INT4: &[&str] = &["int4_g32"];
const ROWS: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 9];

#[test]
fn block_metal_matches() {
    check_runs(
        false,
        &[
            (
                77,
                G32,
                &[(32, 7), (96, 17), (512, 96), (64, 2112), (128, 3200)],
                ROWS,
                &[],
            ),
            (
                313,
                FP8,
                &[(128, 7), (256, 17), (512, 96), (128, 3200), (1024, 577)],
                ROWS,
                &[],
            ),
            (271, INT4, &[(256, 1025)], &[1], &["small_n=512"]),
            (272, INT4, &[(2080, 577)], &[5], &["splits=1"]),
        ],
    );
}

#[test]
fn split_k_matches() {
    // Odd nblk, non-multiple-of-32 N, and drafter split-K geometry.
    check_runs(
        true,
        &[
            (131, G32, &[(2080, 577), (2304, 576)], &[5, 6, 7, 8], &[]),
            (
                137,
                &["mxfp8", "mxint8"],
                &[(2080, 128), (2048, 67)],
                &[1, 4],
                &[],
            ),
            (
                139,
                &["mxfp8", "mxint8"],
                &[(2080, 241)],
                &[1, 4, 8],
                &["mx_cols=4"],
            ),
            (
                141,
                &["mxfp8", "mxint8"],
                &[(2080, 128)],
                &[1, 2, 4],
                &["mx_cols=2"],
            ),
            (353, FP8, &[(2176, 577), (2560, 576)], &[5, 6, 7, 8], &[]),
            (389, FP8, &[(512, 577)], &[5, 8], &["splits=3"]),
            (273, INT4, &[(2080, 577)], &[5], &["splits=4"]),
        ],
    );
}

#[test]
fn split_k_select() {
    let cases = [
        (1u64, 576u64, 2304u64, 1usize),
        (4, 576, 2304, 1),
        (9, 576, 2304, 1),
        (8, 576, 2016, 1),
        (5, 576, 2048, 8),
        (8, 576, 2304, 8),
        (8, 2304, 4096, 8),
        (8, 2304, 6912, 8),
        (8, 3072, 2304, 6),
        (8, 4096, 2304, 1),
        (8, 6912, 2304, 1),
    ];
    let dev = metal_dev("apple9", &[]);
    for (m, n, k, want_splits) in cases {
        let plan = lower(&linear(16, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let mut want = vec!["block_metal_int4_g32"];
        if want_splits > 1 {
            want.push("block_metal_reduce");
            assert_eq!(
                first_launch(m, n, k, "apple9", &[]).2,
                want_splits,
                "{m}x{n}x{k}"
            );
        }
        assert_eq!(names(&plan), want, "{m}x{n}x{k}");
    }
    for fname in ["rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let dev = Device::guess(&host())
            .on(asked("metal", "apple9"))
            .favoring("block_metal")
            .pinned(Pins::all(named(fname).unwrap()));
        for m in [1u64, 4, 8] {
            let plan = lower(&linear(16, 512, 1024), 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(names(&plan)[0], format!("block_metal_{fname}"));
        }
    }
}

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let dev = Device::guess(&host()).on(asked("metal", arch));
    tuned(
        &dev.favoring("block_metal")
            .pinned(Pins::all(named("int4_g32").unwrap())),
        specs,
    )
}

fn first_launch(
    m: u64,
    n: u64,
    k: u64,
    arch: &str,
    specs: &[&str],
) -> (&'static str, usize, usize) {
    let plan = lower(&linear(16, k, n), 0, &[(Rows, m)], &metal_dev(arch, specs)).unwrap();
    let step = &plan.steps[0];
    let entry = match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed metal source"),
    };
    let (across, down, _) = grid(step);
    (entry, across, down)
}

#[test]
fn knobs_override_schedule() {
    // small_n toggles m=1 int4_g32 entry and cols per threadgroup.
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &[]),
        ("bm_int4_g32_m1_c2", 128, 1)
    );
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &["block_metal:small_n=512"]),
        ("bm_int4_g32_m1", 32, 1)
    );
    // Direct splits, then the auto split-K thresholds.
    for (n, k, spec, want) in [
        (576, 2304, "splits=4", 4),
        (576, 2304, "splits=1", 1),
        (576, 1024, "split_min_k=1024", 4),
        (576, 2304, "max_splits=3", 3),
        (576, 2304, "goal_tgs=36", 2),
        (576, 2304, "min_kblocks=24", 3),
        (4096, 2304, "max_ntiles=128", 4),
    ] {
        let spec = format!("block_metal:{spec}");
        assert_eq!(first_launch(8, n, k, "apple9", &[&spec]).2, want, "{spec}");
    }
}

#[test]
fn knobs_scoped_rows_chip() {
    let specs = &[
        "block_metal:splits=3,rows=8,chip=apple9",
        "block_metal:small_n=512,rows=1,chip=apple9",
    ];
    assert_eq!(first_launch(8, 576, 2304, "apple9", specs).2, 3);
    assert_eq!(first_launch(8, 576, 2304, "apple8", specs).2, 8);
    assert_eq!(first_launch(6, 576, 2304, "apple9", specs).2, 8);
    let m1_entry = |arch| first_launch(1, 1024, 256, arch, specs).0;
    assert_eq!(m1_entry("apple9"), "bm_int4_g32_m1");
    assert_eq!(m1_entry("apple8"), "bm_int4_g32_m1_c2");
    let g = tessera_testkit::freeze_local_rows(linear(32, 2304, 576), 8);
    for (spec, want) in [
        ("block_metal:splits=3,rows=16,chip=apple9", 3),
        ("block_metal:splits=3,rows=8,chip=apple9", 8),
    ] {
        let plan = lower(&g, 0, &[(Rows, 16)], &metal_dev("apple9", &[spec])).unwrap();
        assert_eq!(grid(&plan.steps[0]).1, want, "{spec}");
    }
}

#[test]
fn fp8_g128_schedule() {
    let form = named("fp8_g128").unwrap();
    let dev = |specs: &[&str]| metal_dev("apple9", specs).pinned(Pins::all(form));
    assert!(lower(&linear(16, 64, 128), 0, &[(Rows, 4)], &dev(&[])).is_err());
    let split4 = dev(&["block_metal:splits=4"]);
    // A forced split holds past the one block.
    let forced = lower(&linear(16, 128, 576), 0, &[(Rows, 8)], &split4).unwrap();
    assert_eq!(
        names(&forced),
        ["block_metal_fp8_g128", "block_metal_reduce"]
    );
    assert_eq!(grid(&forced.steps[0]).1, 4);
    let auto = lower(&linear(16, 2048, 576), 0, &[(Rows, 8)], &dev(&[])).unwrap();
    assert_eq!(names(&auto), ["block_metal_fp8_g128", "block_metal_reduce"]);
    assert!(matches!(
        auto.steps[0].kernel.launches(&auto.steps[0])[0].shape,
        Shape::Grid { down: 2, .. }
    ));
}

#[test]
fn mx8_chip_schedule() {
    let form = named("mxfp8").unwrap();
    let launch = |m, n, k, arch, specs: &[&str]| {
        let dev = metal_dev(arch, specs).pinned(Pins::all(form));
        let plan = lower(&linear(16, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("fixed source");
        };
        let (across, down, _) = grid(&plan.steps[0]);
        (entry, across, down)
    };
    // Non-g17d preserves legacy NC=4 and lo_max_ntiles=16 defaults.
    assert_eq!(
        launch(1, 3072, 12288, "apple9", &[]),
        ("bm_mxfp8_m1", 192, 1)
    );
    assert_eq!(
        launch(1, 256, 2048, "apple9", &[]),
        ("bm_mxfp8_m1_sk", 16, 8)
    );
    assert_eq!(launch(1, 512, 2048, "apple9", &[]), ("bm_mxfp8_m1", 32, 1));
    assert_eq!(
        launch(8, 3072, 12288, "apple9", &[]),
        ("bm_mxfp8_m8_c4", 192, 1)
    );
    // applegpu_g17d enables auto NC and wider split-K thresholds.
    assert_eq!(
        launch(1, 3072, 12288, "applegpu_g17d", &[]),
        ("bm_mxfp8_m1_c1", 768, 1)
    );
    assert_eq!(
        launch(8, 3072, 12288, "applegpu_g17d", &[]),
        ("bm_mxfp8_m8", 384, 3)
    );
    // Unsupported mx_cols values are rejected.
    for (m, spec) in [(1, "block_metal:mx_cols=3"), (8, "block_metal:mx_cols=1")] {
        let dev = metal_dev("applegpu_g17d", &[spec]).pinned(Pins::all(form));
        let plan = lower(&linear(16, 2048, 256), 0, &[(Rows, m)], &dev);
        assert!(!matches!(plan, Ok(p) if names(&p)[0] == "block_metal_mxfp8"));
    }
}

#[test]
fn mx8_batch_invariance() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(409);
    let (k, n) = (2048u64, 577u64);
    let g = linear(16, k, n);
    let w = draws.tensor(vec![n as usize, k as usize]);
    let x8 = draws.tensor(vec![8, k as usize]);
    let x1 = Tensor::f32(
        vec![1, k as usize],
        x8.floats().unwrap()[..k as usize].to_vec(),
    );
    for name in ["mxfp8", "mxint8"] {
        let form = named(name).unwrap();
        let weights = [rounded(form, &w)];
        let dev = Device::guess(&settings)
            .favoring("block_metal")
            .pinned(Pins::all(form));
        let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let r1 = run_floats(p1, &settings, &weights, std::slice::from_ref(&x1));
        for m in [4usize, 8] {
            let xm = Tensor::f32(
                vec![m, k as usize],
                x8.floats().unwrap()[..m * k as usize].to_vec(),
            );
            let pm = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            let rm = run_floats(pm, &settings, &weights, &[xm]);
            let off = max_abs_diff(r1.floats().unwrap(), &rm.floats().unwrap()[..n as usize]);
            assert!(off < 1e-4, "{name} m={m} row0 diff={off:e}");
        }
    }
}
