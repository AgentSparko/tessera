//! Where the Metal bf16 matmuls take dense prefill.

mod common;

use common::*;
use tessera_graph::DimName::{self, Ffn, Hidden, Rows};
use tessera_graph::{Act, Composite};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Shape, Weight, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Weights};

const RULE: &str = "tiled_metal";

/// Dense prefill products as rows, outputs and inputs.
const PREFILL: [(u64, u64, u64); 4] = [
    (2048, 3072, 2304),
    (1472, 3072, 2304),
    (2048, 2304, 3072),
    (2048, 1024, 2304),
];

fn device(on: Platform) -> Device {
    Device::guess(&host())
        .on(on)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16)
}

fn plan(on: Platform, (m, n, k): (u64, u64, u64)) -> Plan {
    lower(&dense(k, n, 0), 0, &[(Rows, m)], &device(on)).unwrap()
}

#[test]
fn prefill_wins_unfavored() {
    for shape in PREFILL {
        let plan = plan(m4_pro(true), shape);
        assert_eq!(rules(&plan), [RULE], "{shape:?}");
        assert_eq!(plan.steps[0].kernel.name(), "tiled_metal_bf16");
    }
}

#[test]
fn post_ops_win_unfavored() {
    let dev = device(m4_pro(true));
    for post in 1..=4 {
        let p = lower(&dense(2304, 1024, post), 0, &[(Rows, 2048)], &dev).unwrap();
        assert_eq!(rules(&p), [RULE], "post={post}");
        let want = if post >= 3 {
            "tiled_metal_bf16_64x64_gate"
        } else {
            "tiled_metal_bf16_64x64"
        };
        assert_eq!(entries(&p), [want], "post={post}");
    }
    let rev = lower(&dense(64, 64, 10), 0, &[(Rows, 64)], &dev.favoring(RULE)).unwrap();
    assert!(
        !entries(&rev).iter().any(|e| e.ends_with("_gate")),
        "sigmoid(other) * mm must not fuse as mm-gated: {:?}",
        entries(&rev)
    );
}

#[test]
fn launch_covers_tiles() {
    let plan = plan(m4_pro(true), (1472, 1000, 2304));
    let step = &plan.steps[0];
    assert_eq!(step.rule, RULE);
    assert_eq!(entries(&plan), ["tiled_metal_bf16_64x64"]);
    let launch = step.kernel.launches(step).remove(0);
    let counts: Vec<_> = launch.args[3..].iter().map(|a| a.u32()).collect();
    assert_eq!(counts, [Some(1472), Some(1000), Some(2304), Some(0)]);
    let Shape::Grid {
        across,
        down,
        threads,
    } = launch.shape
    else {
        panic!("a grid launch");
    };
    assert_eq!((across, down, threads), (23 * 16, 1, 128));
    assert_eq!(step.kernel.needs().group_bytes, 10_240);
}

#[test]
fn tile_variants() {
    let cases = [
        ((8, 1024, 256), 0u32, "tiled_bf16_8x64", 10_240),
        ((8, 1024, 256), 3, "tiled_bf16_8x64_gate", 10_240),
        ((64, 32, 64), 0, "tiled_metal_bf16_32x32", 6_144),
        ((512, 96, 64), 0, "tiled_metal_bf16_64x32", 10_240),
        ((64, 128, 64), 0, "tiled_metal_bf16", 8_192),
        ((1024, 1024, 64), 0, "tiled_metal_bf16_64x64", 12_288),
        ((64, 32, 64), 3, "tiled_metal_bf16_32x32_gate", 6_144),
        ((512, 96, 64), 4, "tiled_metal_bf16_64x32_gate", 10_240),
        ((64, 128, 64), 4, "tiled_metal_bf16_gate", 8_192),
        ((1024, 1024, 64), 3, "tiled_metal_bf16_64x64_gate", 12_288),
    ];
    let dev = device(m4_pro(true)).favoring(RULE);
    for ((m, n, k), post, want, want_bytes) in cases {
        let g = dense(k, n, post);
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(rules(&p), [RULE], "{m}x{n}x{k} post={post}");
        assert_eq!(entries(&p), [want], "{m}x{n}x{k} post={post}");
        let load = p.steps[0].kernel.load(0).unwrap();
        assert_eq!(load.trip.width, 16.0, "{want}");
        assert_eq!(
            (load.trip.loads * load.trip.width) as usize * load.group,
            want_bytes,
            "{want}"
        );
        if post >= 3 {
            assert_eq!(
                load.reads.last().copied(),
                Some((4 * m * n) as f64),
                "{want}: other read bytes"
            );
        }
    }
}

#[test]
fn exact_skips_bf16() {
    let exact = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Exact)
        .favoring(RULE);
    let plain = lower(&dense(64, 64, 0), 0, &[(Rows, 64)], &exact).unwrap();
    assert!(!rules(&plain).contains(&RULE), "all-exact matmul");
    let recipe = layered(RULE, Compute::Bf16, Compute::Exact);
    let scoped = Device::guess(&host()).on(m4_pro(true)).with(&recipe);
    let p = lower(&layer_then_sigmoid(4096, 64, 64), 0, &[(Rows, 64)], &scoped).unwrap();
    assert!(
        !rules(&p).contains(&RULE),
        "layer.0 Exact matmul with tail Bf16 sigmoid must skip bf16: {:?}",
        rules(&p)
    );
}

#[test]
fn other_backends_skip() {
    for (backend, arch) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let plan = plan(platform(backend, arch, arch), PREFILL[0]);
        assert!(!rules(&plan).contains(&RULE), "{backend}");
    }
    let mut old_msl = m4_pro(true);
    old_msl.limits.msl_bfloat = false;
    let fallback = plan(old_msl, PREFILL[0]);
    assert!(!rules(&fallback).contains(&RULE), "needs MSL 3.1 bfloat");
}

#[test]
fn few_rows_skip() {
    for rows in [1, 2, 3, 4, 6] {
        let plan = plan(m4_pro(true), (rows, 3072, 2304));
        assert!(!rules(&plan).contains(&RULE), "{rows} rows");
    }
    for shape in [(3, 32768, 2304), (8, 384, 2304), (8, 3072, 128)] {
        let plan = plan(m4_pro(true), shape);
        assert!(!rules(&plan).contains(&RULE), "{shape:?}");
    }
    let odd = plan(m4_pro(true), (2048, 3072, 2300));
    assert!(!rules(&odd).contains(&RULE));
    let least = plan(m4_pro(true), (32, 3072, 2304));
    let mut favored = device(m4_pro(true)).favoring(RULE);
    favored = favored.requiring_favored(true);
    let forced = lower(&dense(2304, 3072, 0), 0, &[(Rows, 32)], &favored);
    assert!(forced.is_ok(), "32 rows match: {:?}", rules(&least));
}

#[test]
fn small_m_wins_unfavored() {
    let shapes = [
        (7, 3072, 2304),
        (8, 3072, 2304),
        (7, 2304, 3072),
        (8, 2304, 3072),
        (4, 201024, 2304),
        (5, 32768, 2304),
        (7, 201024, 2304),
        (8, 201024, 2304),
        (12, 3072, 2304),
        (15, 2304, 3072),
    ];
    for shape in shapes {
        let p = plan(m4_pro(true), shape);
        assert_eq!(rules(&p), [RULE], "{shape:?}");
        assert_eq!(entries(&p), ["tiled_bf16_8x64"], "{shape:?}");
    }
    let mid = plan(m4_pro(true), (33, 3072, 2304));
    assert_eq!(rules(&mid), [RULE]);
    assert_eq!(entries(&mid), ["tiled_metal_bf16"]);
}

/// The rule takes `want_entry` and matches the CPU.
fn matches_cpu(
    settings: &Settings,
    g: &Graph,
    form: &'static dyn Stored,
    weights: &[Tensor],
    inputs: &[Tensor],
    want_entry: &str,
    case: &str,
) {
    let compute = match form.name() == BF16_FORM.name() {
        true => Compute::Bf16,
        false => Compute::Exact,
    };
    let want = run(g, weights, 0, inputs).unwrap();
    let dev = Device::guess(settings)
        .favoring(RULE)
        .pinned(Pins::all(form))
        .with_compute(compute);
    let plan = lower(g, 0, &[(Rows, inputs[0].shape[0] as u64)], &dev).unwrap();
    if dev.platform.backend == "metal" && dev.platform.limits.msl_bfloat {
        assert_eq!(rules(&plan), [RULE], "{case}");
        assert_eq!(entries(&plan), [want_entry], "{case}");
    }
    let got = run_floats(plan, settings, weights, inputs);
    assert_cos(
        got.floats().unwrap(),
        want[0].floats().unwrap(),
        0.9995,
        case,
    );
}

fn check_metal_cases(seed: u64, form: &'static dyn Stored, cases: &[(u64, u64, u64, u32, &str)]) {
    let Some(settings) = gpu() else {
        return;
    };
    let mut draws = Noise(seed);
    for &(m, n, k, post, want_entry) in cases {
        let g = dense(k, n, post);
        let weights = [rounded(
            form,
            &noise(vec![n as usize, k as usize], &mut draws),
        )];
        let mut inputs = vec![noise(vec![m as usize, k as usize], &mut draws)];
        if post >= 3 {
            inputs.push(noise(vec![m as usize, n as usize], &mut draws));
        }
        let case = format!("{m}x{n}x{k} post={post}");
        matches_cpu(&settings, &g, form, &weights, &inputs, want_entry, &case);
    }
}

#[test]
fn thin_variants_unfavored() {
    let f32_dev = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    let bf16_dev = device(m4_pro(true));
    for (dev, form, cases) in [
        (
            &f32_dev,
            F32_FORM as &'static dyn Stored,
            [
                (1u64, "thin_metal_f32_n1"),
                (2, "thin_metal_f32_n2"),
                (5, "thin_metal_f32_n5"),
                (8, "thin_metal_f32_n8"),
            ],
        ),
        (
            &bf16_dev,
            BF16_FORM as &'static dyn Stored,
            [
                (1u64, "thin_metal_bf16_n1"),
                (3, "thin_metal_bf16_n3"),
                (5, "thin_metal_bf16_n5"),
                (8, "thin_metal_bf16_n8"),
            ],
        ),
    ] {
        for (n, want) in cases {
            let p = lower(&dense(2304, n, 0), 0, &[(Rows, 2048)], dev).unwrap();
            assert_eq!(rules(&p), [RULE], "{want}");
            assert_eq!(entries(&p), [want], "{want}");
            let load = p.steps[0].kernel.load(0).unwrap();
            let wb = (n as usize) * form.bytes(4);
            let want_bytes = if wb > 64 { 16 } else { 64 } + wb;
            assert_eq!(
                (load.trip.loads * load.trip.width).round() as usize,
                want_bytes,
                "{want}"
            );
        }
    }
    let gated = lower(&dense(2304, 4, 2), 0, &[(Rows, 64)], &bf16_dev).unwrap();
    assert!(
        gated.steps.len() > 1,
        "thin_metal must not fuse post-ops: {:?}",
        rules(&gated)
    );
    let narrow_m = lower(&dense(2304, 1, 0), 0, &[(Rows, 15)], &f32_dev).unwrap();
    assert!(!rules(&narrow_m).contains(&RULE), "m < 16 skips thin");
    let wide_f32 = lower(&dense(2304, 9, 0), 0, &[(Rows, 2048)], &f32_dev).unwrap();
    assert!(!rules(&wide_f32).contains(&RULE), "f32 n > 8 skips thin");
    let wide_bf16 = lower(&dense(2304, 9, 0), 0, &[(Rows, 2048)], &bf16_dev).unwrap();
    assert_eq!(entries(&wide_bf16), ["tiled_metal_bf16_32x32"]);
}

#[test]
fn metal_tiled_matches_cpu() {
    check_metal_cases(
        97,
        BF16_FORM,
        &[
            (4, 8192, 256, 0, "tiled_bf16_8x64"),
            (8, 1024, 256, 0, "tiled_bf16_8x64"),
            (7, 1030, 264, 0, "tiled_bf16_8x64"),
            (15, 1031, 280, 0, "tiled_bf16_8x64"),
            (16, 1024, 256, 0, "tiled_metal_bf16"),
            (64, 32, 64, 0, "tiled_metal_bf16_32x32"),
            (512, 96, 64, 0, "tiled_metal_bf16_64x32"),
            (64, 128, 64, 0, "tiled_metal_bf16"),
            (512, 512, 64, 0, "tiled_metal_bf16_64x64"),
            (37, 100, 40, 0, "tiled_metal_bf16"),
            (95, 70, 72, 0, "tiled_metal_bf16"),
            (8, 1024, 256, 1, "tiled_bf16_8x64"),
            (8, 1024, 256, 2, "tiled_bf16_8x64"),
            (8, 1024, 256, 3, "tiled_bf16_8x64_gate"),
            (8, 1024, 256, 4, "tiled_bf16_8x64_gate"),
            (7, 1030, 264, 1, "tiled_bf16_8x64"),
            (7, 1030, 264, 3, "tiled_bf16_8x64_gate"),
            (9, 1027, 264, 4, "tiled_bf16_8x64_gate"),
            (64, 32, 64, 1, "tiled_metal_bf16_32x32"),
            (512, 96, 64, 2, "tiled_metal_bf16_64x32"),
            (64, 128, 64, 1, "tiled_metal_bf16"),
            (512, 512, 64, 2, "tiled_metal_bf16_64x64"),
            (64, 32, 64, 3, "tiled_metal_bf16_32x32_gate"),
            (512, 96, 64, 4, "tiled_metal_bf16_64x32_gate"),
            (64, 128, 64, 4, "tiled_metal_bf16_gate"),
            (512, 512, 64, 3, "tiled_metal_bf16_64x64_gate"),
            (37, 67, 40, 1, "tiled_metal_bf16"),
            (37, 67, 40, 3, "tiled_metal_bf16_gate"),
            (35, 35, 40, 4, "tiled_metal_bf16_gate"),
        ],
    );
}

#[test]
fn metal_thin_matches_cpu() {
    check_metal_cases(
        173,
        F32_FORM,
        &[
            (24, 8, 1024, 0, "thin_metal_f32_n8"),
            (67, 1, 132, 0, "thin_metal_f32_n1"),
            (64, 5, 256, 0, "thin_metal_f32_n5"),
            (128, 8, 1024, 0, "thin_metal_f32_n8"),
            (37, 2, 132, 0, "thin_metal_f32_n2"),
            (1030, 8, 256, 0, "thin_metal_f32_n8"),
        ],
    );
    check_metal_cases(
        273,
        BF16_FORM,
        &[
            (67, 1, 132, 0, "thin_metal_bf16_n1"),
            (64, 3, 256, 0, "thin_metal_bf16_n3"),
            (37, 5, 132, 0, "thin_metal_bf16_n5"),
            (1030, 8, 256, 0, "thin_metal_bf16_n8"),
        ],
    );
}

#[derive(Weights)]
struct GatePair {
    #[shape(Hidden, Ffn)]
    wf: Linear,
    #[shape(Hidden, Ffn)]
    wg: Linear,
}

fn gate2_graph(k: u64, n: u64, sliced: bool, scoped_gain: bool) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let slots = DimName::named("Slots");
    let mut dims = vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)];
    if sliced {
        dims.push(Dim::fixed(slots, 2));
    }
    let m = Model::new(dims);
    let w: GatePair = tessera_trace::declare(&m);
    let tg = TensorType::new([Rows, Hidden], DType::F32);
    let (g_in, h, msg) = if sliced {
        let ts = TensorType::new([Rows, slots, Ffn], DType::F32);
        let [g_in, hs, ms] = m.entry(
            EntryKind::Forward,
            [logits(tg), logits(ts.clone()), logits(ts)],
        );
        let h = hs.slice(1, 1u64, 1u64).reshape([Rows, Ffn]);
        let msg = ms.slice(1, 0u64, 1u64).reshape([Rows, Ffn]);
        (g_in, h, msg)
    } else {
        let th = TensorType::new([Rows, Ffn], DType::F32);
        let [g_in, h, msg] = m.entry(
            EntryKind::Forward,
            [logits(tg), logits(th.clone()), logits(th)],
        );
        (g_in, h, msg)
    };
    let fg = g_in.matmul(&w.wf).act(Act::Tanh);
    let mg = if scoped_gain {
        let [mm] = m.composite(Composite::Layer, || [g_in.matmul(&w.wg)]);
        mm.act(Act::Tanh)
    } else {
        g_in.matmul(&w.wg).act(Act::Tanh)
    };
    let out = h.add(&h.mul(&fg).scale(-1.0)).add(&msg.mul(&mg));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn gate2_wins_unfavored() {
    let plain = gate2_graph(64, 2304, false, false);
    for (rows_n, want, smem, tile) in [
        (2048u64, "tiled_metal_gate2_32x64", 12_800usize, true),
        (1472, "tiled_metal_gate2_32x64", 12_800, true),
        (1, "tiled_metal_gate2_small_m1", 512, false),
        (4, "tiled_metal_gate2_small_m4", 2048, false),
        (5, "tiled_metal_gate2_small_m8", 4096, false),
        (8, "tiled_metal_gate2_small_m8", 4096, false),
    ] {
        let p = lower(&plain, 0, &[(Rows, rows_n)], &device(m4_pro(true))).unwrap();
        assert_eq!(rules(&p), [RULE], "gate2 rows={rows_n}");
        assert_eq!(entries(&p), [want], "rows={rows_n}");
        let step = &p.steps[0];
        assert_eq!(step.kernel.needs().group_bytes, smem);
        assert_eq!(step.kernel.needs().tile, tile);
        assert_eq!(step.kernel.work(0), (4 * rows_n * 2304 * 64) as f64);
        if tile {
            let load = step.kernel.load(0).unwrap();
            assert_eq!(load.trip.width, 16.0);
            assert_eq!(
                (load.trip.loads * load.trip.width) as usize * load.group,
                12_288
            );
        }
    }
    let p9 = lower(&plain, 0, &[(Rows, 9)], &device(m4_pro(true))).unwrap();
    assert!(
        !entries(&p9)
            .iter()
            .any(|e| e.starts_with("tiled_metal_gate2"))
    );
    for (rows_n, n, want) in [
        (2048u64, 256u64, "tiled_metal_gate2_32x64"),
        (4, 2304, "tiled_metal_gate2_small_m4"),
        (8, 2304, "tiled_metal_gate2_small_m8"),
    ] {
        let sliced = gate2_graph(64, n, true, false);
        let p = lower(&sliced, 0, &[(Rows, rows_n)], &device(m4_pro(true))).unwrap();
        assert_eq!(rules(&p), [RULE], "sliced gate2 rows={rows_n}");
        assert_eq!(entries(&p), [want]);
        let launch = p.steps[0].kernel.launches(&p.steps[0]).remove(0);
        let counts: Vec<_> = launch.args[6..].iter().map(|a| a.u32()).collect();
        let (r, w) = (rows_n as u32, n as u32);
        assert_eq!(counts, [r, w, 64, w, 2 * w, 0, 2 * w].map(Some));
    }
    let scoped_graph = gate2_graph(64, 256, false, true);
    let recipe = layered(RULE, Compute::Bf16, Compute::Exact);
    let dev = Device::guess(&host()).on(m4_pro(true)).with(&recipe);
    for (rows_n, banned) in [
        (64u64, "tiled_metal_gate2_32x64"),
        (4, "tiled_metal_gate2_small_m4"),
    ] {
        let sp = lower(&scoped_graph, 0, &[(Rows, rows_n)], &dev).unwrap();
        assert!(
            !entries(&sp).contains(&banned),
            "Exact must skip gate2: {:?}",
            entries(&sp)
        );
    }
}

#[test]
fn metal_gate2_matches_cpu() {
    let Some(settings) = gpu() else {
        return;
    };
    let mut draws = Noise(211);
    for (rows, n, k, sliced) in [
        (64u64, 2304u64, 64u64, false),
        (37, 67, 40, false),
        (64, 128, 64, true),
        (37, 67, 40, true),
        (1, 2304, 64, false),
        (3, 31, 8, false),
        (4, 2304, 64, true),
        (5, 67, 40, false),
        (8, 67, 160, true),
    ] {
        let g = gate2_graph(k, n, sliced, false);
        let mut weights = Vec::new();
        for _ in 0..2 {
            weights.push(rounded(
                BF16_FORM,
                &noise(vec![n as usize, k as usize], &mut draws),
            ));
        }
        let gv = noise(vec![rows as usize, k as usize], &mut draws);
        let s_shape = match sliced {
            true => vec![rows as usize, 2, n as usize],
            false => vec![rows as usize, n as usize],
        };
        let inputs = [
            gv,
            noise(s_shape.clone(), &mut draws),
            noise(s_shape, &mut draws),
        ];
        let want_entry = match rows {
            1 => "tiled_metal_gate2_small_m1",
            2..=4 => "tiled_metal_gate2_small_m4",
            5..=8 => "tiled_metal_gate2_small_m8",
            _ => "tiled_metal_gate2_32x64",
        };
        let case = format!("gate2 {rows}x{n}x{k} sliced={sliced}");
        matches_cpu(
            &settings, &g, BF16_FORM, &weights, &inputs, want_entry, &case,
        );
    }
}

#[test]
fn cat_wins_unfavored() {
    let plain = concat_k(4096, [64, 64, 64], 1, None, None);
    let p = lower(&plain, 0, &[(Rows, 2048)], &device(m4_pro(true))).unwrap();
    assert_eq!(rules(&p), [RULE]);
    assert_eq!(entries(&p), ["tiled_metal_cat_32x64"]);
    assert_eq!(p.steps[0].kernel.work(0), (2048 * 64 * 128) as f64);
    assert_eq!(p.steps[0].kernel.load(0).unwrap().trip.width, 16.0);
    let wide = concat_k(4096, [2304, 2304, 256], 1, None, Some(Act::Tanh));
    let pw = lower(&wide, 0, &[(Rows, 2048)], &device(m4_pro(true))).unwrap();
    assert_eq!(rules(&pw), [RULE]);
    assert_eq!(entries(&pw), ["tiled_metal_cat_64x64"]);
    let rms = concat_k(4096, [2304, 2304, 64], 1, Some(1e-6), None);
    let pr_small = lower(&rms, 0, &[(Rows, 256)], &device(m4_pro(true))).unwrap();
    assert!(!entries(&pr_small).contains(&"tiled_metal_cat_rms"));
    assert!(entries(&pr_small).contains(&"tiled_metal_bf16"));
    for rows_n in [512u64, 2048, 4096] {
        let pr = lower(&rms, 0, &[(Rows, rows_n)], &device(m4_pro(true))).unwrap();
        assert_eq!(rules(&pr), [RULE], "cat_rms rows={rows_n}");
        assert_eq!(entries(&pr), ["tiled_metal_cat_rms"], "rows={rows_n}");
        assert_eq!(pr.steps[0].kernel.needs().group_bytes, 7_936);
    }
    let sliced = concat_k(4096, [2304, 2304, 64], 2, Some(1e-6), None);
    let ps = lower(&sliced, 0, &[(Rows, 2048)], &device(m4_pro(true))).unwrap();
    assert_eq!(rules(&ps), [RULE], "sliced cat_rms peels slices");
    assert_eq!(entries(&ps), ["tiled_metal_cat_rms"]);
    let launch = ps.steps[0].kernel.launches(&ps.steps[0]).remove(0);
    let tail: Vec<_> = launch.args[10..].iter().map(|a| a.u32()).collect();
    assert_eq!(tail, [Some(0), Some(4608), Some(2304), Some(4608)]);
    let wide_rms = concat_k(4096, [2304, 2304, 256], 1, Some(1e-6), None);
    let pwr = lower(&wide_rms, 0, &[(Rows, 2048)], &device(m4_pro(true))).unwrap();
    assert!(!entries(&pwr).contains(&"tiled_metal_cat_rms"));
    assert!(entries(&pwr).contains(&"tiled_metal_bf16_64x64"));
}

#[test]
fn metal_cat_matches_cpu() {
    let Some(settings) = gpu() else {
        return;
    };
    let mut draws = Noise(251);
    let cases = [
        (64usize, 64u64, 64u64, 64u64, false, false, None, "32x64"),
        (37, 51, 64, 40, false, false, Some(Act::Tanh), "32x64"),
        (512, 512, 64, 64, false, false, Some(Act::Sigmoid), "64x64"),
        (512, 64, 64, 64, true, false, None, "rms"),
        (517, 51, 64, 40, true, false, Some(Act::Tanh), "rms"),
        (512, 64, 64, 64, true, true, None, "rms"),
        (517, 51, 64, 40, true, true, None, "rms"),
    ];
    for (rows, n, ka, kb, with_rms, sliced, act, tail) in cases {
        let g = concat_k(
            4096,
            [ka, kb, n],
            1 + u64::from(sliced),
            with_rms.then_some(1e-6),
            act,
        );
        let weights = [rounded(
            BF16_FORM,
            &noise(vec![n as usize, (ka + kb) as usize], &mut draws),
        )];
        let mut inputs = Vec::new();
        for k in [ka as usize, kb as usize] {
            let shape = if sliced {
                vec![rows, 2, k]
            } else {
                vec![rows, k]
            };
            inputs.push(noise(shape, &mut draws));
        }
        let want_entry = format!("tiled_metal_cat_{tail}");
        let case = format!("{want_entry} {rows}x{n}");
        matches_cpu(
            &settings,
            &g,
            BF16_FORM,
            &weights,
            &inputs,
            &want_entry,
            &case,
        );
    }
}

#[test]
fn cat_rms_finite() {
    let g = concat_k(4096, [64, 64, 64], 1, Some(1e-6), None);
    let Some(settings) = gpu() else {
        return;
    };
    let dev = Device::guess(&settings)
        .favoring(RULE)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    let p = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    if dev.platform.backend == "metal" && dev.platform.limits.msl_bfloat {
        assert_eq!(entries(&p), ["tiled_metal_cat_rms"]);
    }
    let av = Tensor::f32(vec![512, 64], vec![2.0f32.powi(32); 512 * 64]);
    let bv = Tensor::f32(vec![512, 64], vec![0.0f32; 512 * 64]);
    let wv = [Tensor::f32(vec![64, 128], vec![2.0f32.powi(92); 64 * 128])];
    let inputs = [av, bv];
    let want = run(&g, &wv, 0, &inputs).unwrap();
    let got = run_floats(p, &settings, &wv, &inputs);
    let got_f = got.floats().unwrap();
    let want_f = want[0].floats().unwrap();
    assert!(got_f.iter().all(|v| v.is_finite()), "cat_rms overflowed");
    for (g_v, w_v) in got_f.iter().zip(want_f) {
        let rel = (g_v - w_v).abs() / w_v.abs().max(1.0);
        assert!(rel < 1e-2, "got={g_v} want={w_v} rel={rel}");
    }
}

#[test]
fn tensor_mm_matches_cpu() {
    let Some(settings) = metal() else {
        return;
    };
    if !Device::guess(&settings).platform.limits.tensor_ops {
        return;
    }
    let mut draws = Noise(0x7e50_1234);
    let mut half = |shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| draws.draw() * 0.5).collect())
    };
    let cases = [
        (64usize, 128usize, 64usize, 0u32, "tmm_bf16_32x64"),
        (512, 1024, 256, 0, "tmm_bf16_64x128"),
        (512, 1024, 256, 1, "tmm_bf16_64x128"),
        (512, 1024, 256, 2, "tmm_bf16_64x128"),
        (512, 1024, 256, 3, "tmm_bf16_64x128_gate"),
        (512, 1024, 256, 4, "tmm_bf16_64x128_gate"),
        (512, 256, 256, 5, "tmm_bf16_32x64"),
        (67, 100, 72, 0, "tmm_bf16_32x64"),
        (95, 70, 80, 5, "tmm_bf16_32x64"),
        (129, 260, 136, 3, "tmm_bf16_32x64_gate"),
        (1024, 1024, 256, 0, "tmm_bf16_64x128"),
        (1024, 256, 512, 5, "tmm_bf16_32x64"),
        (64, 32, 128, 6, "tmm_bf16_32x64"),
        (512, 1024, 256, 7, "tmm_bf16_64x128_gate"),
        (512, 1024, 256, 8, "tmm_bf16_64x128_gate"),
        (129, 260, 136, 9, "tmm_bf16_32x64_gate"),
    ];
    for (m, n, k, post, want_entry) in cases {
        let g = dense(k as u64, n as u64, post);
        let dev = Device::guess(&settings)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16)
            .favoring("tensor_mm_metal");
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let case = format!("{m}x{n}x{k} post={post}");
        assert_eq!(entries(&plan), ["tmm_cast_bf16", want_entry], "{case}");
        let w_packed = BF16_FORM.pack(half(vec![n, k]).floats().unwrap());
        let w_ref = Tensor::f32(vec![n, k], BF16_FORM.unpack_all(&w_packed));
        let mut ins = vec![half(vec![m, k])];
        if two_inputs(post) {
            ins.push(half(vec![m, n]));
        }
        let want = run(&g, &[w_ref], 0, &ins).unwrap();
        let got = run_on(
            plan,
            &settings,
            &[Weight::Packed(BF16_FORM, w_packed)],
            &ins,
        );
        let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
        assert_cos(got, want, 0.9999, &case);
        let max_err = max_abs_diff(got, want);
        let peak = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_err <= 0.03 * peak,
            "{case} max_err={max_err} peak={peak}"
        );
    }
}
