//! Small-batch Metal GEMV tests across all regimes.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Platform, Shape, Step, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::head_rows;
use tessera_run_device::testing::{emulations as runs, host};
use tessera_testkit::graphs::{Finish, linear_then};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

fn finished(k: u64, n: u64, finish: Finish) -> Graph {
    linear_then(&[Dim::bounded(Rows, 640)], [k, n], finish)
}

fn linear(k: u64, n: u64) -> Graph {
    finished(k, n, |_, product| product)
}

/// The first `lanes_metal` step.
fn lanes_step(plan: &Plan) -> Option<&Step> {
    let mut steps = plan.steps.iter();
    steps.find(|s| s.kernel.name().starts_with("lanes_metal"))
}

/// The threads of the first `lanes_metal` step.
fn lanes_threads(plan: &Plan) -> Option<usize> {
    lanes_step(plan).map(|s| s.kernel.needs().group_threads)
}

/// A device on `on` that favors `lanes_metal` with bf16 weights.
fn favoring_on(on: Platform) -> Device {
    Device::guess(&host())
        .on(on)
        .favoring("lanes_metal")
        .pinned(Pins::all(BF16_FORM))
}

/// An M4 Pro that favors `lanes_metal` with bf16 weights.
fn apple() -> Device {
    favoring_on(m4_pro(false))
}

/// `g` with `specs` matches the CPU on each run.
fn parity(
    g: &Graph,
    form: &'static dyn Load,
    weights: &[Tensor],
    x: &[Tensor],
    specs: &[&str],
    expect: Option<(usize, bool)>,
) {
    let want = run(g, weights, 0, x).unwrap();
    let rows = x[0].shape[0];
    for settings in runs() {
        let device = Device::guess(&settings)
            .favoring("lanes_metal")
            .pinned(Pins::all(form));
        let knobs: Vec<_> = specs.iter().map(|s| format!("lanes_metal:{s}")).collect();
        let device = tuned(&device, &knobs);
        let plan = lower(g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let names = names(&plan);
        let case = format!("{specs:?} {rows} rows {} on {settings:?}", form.name());
        if settings.gpu().is_none() || settings.gpu() == Some(Backend::Metal) {
            assert_eq!(names, [form.suffixed("lanes_metal")], "{case}");
            if let Some((threads, native)) = expect {
                assert_eq!(lanes_threads(&plan), Some(threads), "{case}");
                let entry = plan.steps[0].kernel.source().entry().to_string();
                let bf16 = form.name() == BF16_FORM.name() && device.platform.limits.msl_bfloat;
                let native = native && bf16 && settings.gpu().is_some();
                assert_eq!(entry.starts_with("lm_mrow"), native, "{case}: {entry}");
            }
        } else {
            assert!(
                !names.iter().any(|n| n.starts_with("lanes_metal")),
                "{case}"
            );
        }
        let got = run_floats(plan, &settings, weights, x);
        let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
        assert!(got.iter().chain(want).all(|v| v.is_finite()), "{case}");
        let off = max_abs_diff(got, want);
        assert!(off < 5e-3, "{case}: off {off:e}");
    }
}

#[test]
fn lanes_metal_matches_cpu() {
    let mut draws = Noise(71);
    // Small-K, small-N and wide-N shapes (pair, non-pair, unaligned).
    let shapes = [
        (64, 2304),
        (16, 19),
        (512, 24),
        (512, 128),
        (512, 384),
        (256, 516),
        (260, 515),
    ];
    for (k, n) in shapes {
        let g = linear(k, n);
        let w = draws.tensor(vec![n as usize, k as usize]);
        for form in [BF16_FORM, F32_FORM] {
            let weights = [rounded(form, &w)];
            let x_full = [draws.tensor(vec![8, k as usize])];
            for rows in [1usize, 4, 8] {
                parity(&g, form, &weights, &head_rows(&x_full, rows), &[], None);
            }
        }
    }
}

#[test]
fn lanes_metal_fuses_after() {
    let mut draws = Noise(89);
    let tanh_finish: Finish = |_x, product| product.act(Act::Tanh);
    let add_finish: Finish = |x, product| x.add(&product);
    let mul_finish: Finish = |x, product| x.mul(&product);
    let cases: [(u64, u64, Finish); 4] = [
        (64, 128, tanh_finish),
        (256, 256, add_finish),
        (256, 520, tanh_finish),
        (768, 768, mul_finish),
    ];
    for (k, n, fin) in cases {
        let g = finished(k, n, fin);
        let w = draws.tensor(vec![n as usize, k as usize]);
        let weights = [rounded(BF16_FORM, &w)];
        let x_full = [draws.tensor(vec![9, k as usize])];
        let settings = host();
        let device = Device::guess(&settings)
            .favoring("lanes_metal")
            .pinned(Pins::all(BF16_FORM));
        for rows in [1usize, 4, 7, 8, 9] {
            let x = head_rows(&x_full, rows);
            let want = run(&g, &weights, 0, &x).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            assert_eq!(names(&plan), ["lanes_metal_bf16"]);
            let got = run_floats(plan, &settings, &weights, &x);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-3, "fused {rows}x{k}->{n}: off {off:e}");
        }
    }
}

#[test]
fn metal_picks_lanes_metal() {
    let apple = Device::guess(&host())
        .on(m4_pro(false))
        .pinned(Pins::all(BF16_FORM));
    let shapes = [
        (64, 2304),
        (2304, 24),
        (4608, 64),
        (2304, 128),
        (2304, 384),
        (2304, 1024),
        (3072, 2304),
        (2304, 3072),
        (2304, 201024),
    ];
    let mut missed = Vec::new();
    for rows in [1u64, 4, 7, 8, 16] {
        for (k, n) in shapes {
            let g = linear(k, n);
            let names = names(&lower(&g, 0, &[(Rows, rows)], &apple).unwrap());
            // From eight rows wide products may take the few-row kernel.
            let few = rows >= 8 && n >= 1024 && names == ["fewrow_metal_bf16"];
            if names != ["lanes_metal_bf16"] && !few {
                missed.push((rows, k, n, names));
            }
        }
    }
    let fused = finished(2304, 3072, |_x, product| product.act(Act::Tanh));
    for rows in [1u64, 4, 8] {
        let names = names(&lower(&fused, 0, &[(Rows, rows)], &apple).unwrap());
        let few = rows >= 8 && names == ["fewrow_metal_bf16"];
        if names != ["lanes_metal_bf16"] && !few {
            missed.push((rows, 2304, 3072, names));
        }
    }
    assert!(missed.is_empty(), "missed: {missed:?}");
    let mut ultra_p = m5_max();
    ultra_p.units = 80;
    ultra_p.bandwidth = 1228e9;
    let ultra = Device::guess(&host())
        .on(ultra_p.clone())
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for (k, n) in [
        (3072, 24),
        (3072, 72),
        (3072, 256),
        (3072, 512),
        (3072, 768),
        (3072, 1024),
        (3072, 1536),
        (3072, 3072),
        (3072, 6144),
        (3072, 262144),
    ] {
        let p = lower(&linear(k, n), 0, &[(Rows, 1)], &ultra).unwrap();
        assert_eq!(names(&p), ["lanes_metal_bf16"], "m5 ultra 1x{k}->{n}");
    }
    let pm = lower(&dense(3072, 768, 9), 0, &[(Rows, 1)], &ultra).unwrap();
    assert_eq!(names(&pm), ["lanes_metal_bf16"], "m5 ultra mul 1x3072->768");

    ultra_p.arch = "applegpu_g17d".into();
    ultra_p.name = "Apple M5 Ultra".into();
    ultra_p.limits.msl_bfloat = true;
    let ultra_bf16 = Device::guess(&host())
        .on(ultra_p)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    let mut fell = Vec::new();
    for rows in [1u64, 4] {
        for (k, n) in [
            (3072, 24),
            (3072, 72),
            (3072, 256),
            (3072, 512),
            (3072, 768),
            (3072, 1024),
            (3072, 1536),
            (3072, 3072),
            (3072, 9216),
            (3072, 262144),
        ] {
            let p = lower(&linear(k, n), 0, &[(Rows, rows)], &ultra_bf16).unwrap();
            let got = names(&p);
            let e = p.steps[0].kernel.source().entry().to_string();
            if got != ["lanes_metal_bf16"] || !e.starts_with("lm_") {
                fell.push((rows, k, n, got, e));
            }
        }
    }
    assert!(fell.is_empty(), "m5 ultra native fell back: {fell:?}");
    for (n, want) in [(768, "lm_sn1"), (1024, "lm_m1_2c"), (1536, "lm_m1_2c")] {
        let p = lower(&linear(3072, n), 0, &[(Rows, 1)], &ultra_bf16).unwrap();
        assert_eq!(p.steps[0].kernel.source().entry(), want, "1x3072->{n}");
    }
    let pm = lower(&dense(3072, 768, 9), 0, &[(Rows, 1)], &ultra_bf16).unwrap();
    assert_eq!(names(&pm), ["lanes_metal_bf16"], "m5 ultra bf16 mul");
    assert!(
        pm.steps[0].kernel.source().entry().starts_with("lm_"),
        "m5 ultra bf16 mul fell back"
    );
}

#[test]
fn multi_row_exact() {
    let mut draws = Noise(97);
    let settings = host();
    let device = Device::guess(&settings)
        .favoring("lanes_metal")
        .pinned(Pins::all(BF16_FORM));
    for (k, n) in [(64, 32), (256, 128), (256, 520), (260, 515)] {
        let g = linear(k, n);
        let w = draws.tensor(vec![n as usize, k as usize]);
        let weights = [rounded(BF16_FORM, &w)];
        let x16 = [draws.tensor(vec![16, k as usize])];
        let row0 = |rows: usize| {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "lanes_metal_bf16");
            let out = run_floats(plan, &settings, &weights, &head_rows(&x16, rows));
            let bits = out.floats().unwrap()[..n as usize].iter();
            bits.map(|v| v.to_bits()).collect::<Vec<u32>>()
        };
        let bits1 = row0(1);
        for rows in [4usize, 7, 8, 9, 16] {
            assert_eq!(
                row0(rows),
                bits1,
                "m={rows} row 0 diverged from m=1 on {k}->{n}"
            );
        }
    }
}

#[test]
fn rejects_overflowing_k() {
    for k in [1u64 << 32, (u32::MAX as u64) - 3] {
        let plan = lower(&linear(k, 1), 0, &[(Rows, 2)], &apple()).unwrap();
        assert_eq!(lanes_threads(&plan), None, "lanes_metal accepted k={k}");
    }
}

#[test]
fn knobs_override_schedule() {
    let base_dev = apple();
    let g_wide = linear(2304, 3072);
    let at = |g: &Graph, rows: u64, dev: &Device| lower(g, 0, &[(Rows, rows)], dev).unwrap();
    // wide_simds overrides m=1 WideN threadgroup size (default 2*32=64 -> 4*32=128).
    assert_eq!(lanes_threads(&at(&g_wide, 1, &base_dev)), Some(64));
    let knobs = ["wide_simds=4", "mrow_simds=8", "max_rows=12"].map(|s| format!("lanes_metal:{s}"));
    let knobbed = tuned(&base_dev, &knobs);
    let p_wide = at(&g_wide, 1, &knobbed);
    assert_eq!(lanes_threads(&p_wide), Some(128));
    let s_wide = lanes_step(&p_wide).unwrap();
    let across = 3072usize.div_ceil(16);
    let grid = |across| Shape::grid((across, 1), 128);
    assert_eq!(s_wide.kernel.launches(s_wide)[0].shape, grid(across));
    // mrow_simds overrides m>1 WideN threadgroup size (default 4*32=128 -> 8*32=256).
    assert_eq!(lanes_threads(&at(&g_wide, 4, &knobbed)), Some(256));
    // Under Bf16, max_rows=12 admits m=10 above the default 8.
    let bf16 = |dev: &Device| dev.clone().with_compute(Compute::Bf16);
    let lanes_at = |dev: &Device| lanes_threads(&at(&g_wide, 10, &bf16(dev))).is_some();
    assert!(!lanes_at(&base_dev), "default Bf16 cap should reject m=10");
    assert!(lanes_at(&knobbed), "max_rows=12 should accept m=10");
    // small_k and small_n shift regime thresholds.
    let regime = ["small_k=256", "small_n=1024"].map(|s| format!("lanes_metal:{s}"));
    let regime_dev = tuned(&base_dev, &regime);
    let p_sk = at(&linear(256, 1024), 1, &regime_dev);
    assert_eq!(lanes_threads(&p_sk), Some(128), "small_k=256");
    let p_sn = at(&linear(512, 1024), 1, &regime_dev);
    assert_eq!(lanes_threads(&p_sn), Some(128), "small_n=1024");
    let s_sn = lanes_step(&p_sn).unwrap();
    assert_eq!(s_sn.kernel.launches(s_sn)[0].shape, grid(1024));
}

#[test]
fn knobs_scoped_rows_chip() {
    let knobs = [
        "lanes_metal:wide_simds=8,rows=1,chip=apple9",
        "lanes_metal:mrow_simds=8,rows=4,chip=apple9",
        "lanes_metal:max_rows=20,rows=18..20,chip=apple9",
    ];
    let g = linear(2304, 3072);
    let step_threads = |arch: &str, rows: u64| {
        let dev = tuned(&favoring_on(mock_platform("metal", arch, arch)), &knobs);
        lanes_threads(&lower(&g, 0, &[(Rows, rows)], &dev).unwrap())
    };
    // Matching (rows, chip) applies the scoped knob.
    assert_eq!(step_threads("apple9", 1), Some(256));
    assert_eq!(step_threads("apple9", 4), Some(256));
    assert_eq!(step_threads("apple9", 18), Some(128));
    // Non-matching chip falls back to defaults.
    assert_eq!(step_threads("apple8", 1), Some(64));
    assert_eq!(step_threads("apple8", 4), Some(128));
    assert_eq!(step_threads("apple8", 18), None);
    // Non-matching rows falls back to defaults.
    assert_eq!(step_threads("apple9", 2), Some(128));
    assert_eq!(step_threads("apple9", 17), None);
}

#[test]
fn knobs_tuned_parity() {
    let mut draws = Noise(137);
    type Case = (usize, u64, u64, &'static [&'static str], usize, bool);
    let cases: &[Case] = &[
        // Tuned single-row WideN with wide_simds=8 and non-multiple N tail.
        (1, 256, 771, &["wide_simds=8", "m1_cols=4"], 256, false),
        (1, 256, 771, &["wide_simds=4", "m1_cols=2"], 128, false),
        // wide_single=1 and native m=3 with odd N tail.
        (1, 256, 771, &["wide_single=1", "wide_simds=4"], 128, false),
        (3, 256, 771, &["mrow_simds=4"], 128, true),
        (4, 256, 771, &["mrow_simds=4"], 128, true),
        (5, 256, 771, &["mrow_simds=4"], 128, true),
        (6, 256, 771, &["mrow_simds=4"], 128, true),
        // Newly eligible m=18 with mrow_simds=8 and odd N tail.
        (18, 256, 771, &["max_rows=20", "mrow_simds=8"], 256, false),
        // Tuned small_n shifts n=771 into SmallN mode.
        (1, 256, 771, &["small_n=1024"], 128, false),
        // Tuned small_k shifts k=256 into SmallK mode.
        (2, 256, 131, &["small_k=256"], 128, false),
    ];
    for &(rows, k, n, specs, threads, native) in cases {
        let g = linear(k, n);
        let w = draws.tensor(vec![n as usize, k as usize]);
        let x = [draws.tensor(vec![rows, k as usize])];
        for form in [BF16_FORM, F32_FORM] {
            let weights = [rounded(form, &w)];
            parity(&g, form, &weights, &x, specs, Some((threads, native)));
        }
    }
}

#[test]
fn cap_follows_matmul() {
    let rules_at = |global, inner| {
        let dev = Device::guess(&host()).with(&layered("lanes_metal", global, inner));
        let g = layer_then_sigmoid(640, 64, 64);
        rules(&lower(&g, 0, &[(Rows, 10)], &dev).unwrap())
    };
    let exact_mm = rules_at(Compute::Bf16, Compute::Exact);
    assert_eq!(exact_mm, ["lanes_metal"], "Exact matmul, Bf16 tail");
    let bf16_mm = rules_at(Compute::Exact, Compute::Bf16);
    assert!(!bf16_mm.contains(&"lanes_metal"), "Bf16 matmul, Exact tail");
    // Plan Rows (16) wins over local rows (2).
    let g = tessera_testkit::freeze_local_rows(linear(256, 771), 2);
    for (spec, want) in [
        ("lanes_metal:max_rows=1,rows=16,chip=apple9", false),
        ("lanes_metal:max_rows=1,rows=2,chip=apple9", true),
    ] {
        let d = tuned(
            &favoring_on(mock_platform("metal", "apple9", "apple9")),
            &[spec],
        );
        let steps = lower(&g, 0, &[(Rows, 16)], &d).unwrap().steps;
        assert_eq!(
            steps.iter().any(|s| s.rule == "lanes_metal"),
            want,
            "{spec}"
        );
    }
}

#[test]
fn rules_lack_other_backends() {
    for r in tessera_lower::rule::rules() {
        if r.module.starts_with("tessera_metal_linear::") {
            assert_eq!(r.propose.lacks(), Backend::Metal.others(), "{}", r.name);
        }
    }
}
