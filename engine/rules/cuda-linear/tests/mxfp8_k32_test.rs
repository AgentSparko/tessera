//! Lowering, parity, edge-case, and benchmark tests for `mxfp8_k32`.

mod common;

use common::{act_in, assert_close, gpu_out, rand_tensor, with_knobs};
use tessera_cuda_linear as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Settings, explain, lower};
use tessera_rule_cases::testing::{
    cuda::cuda_asked, cuda::cuda_runner, cuda::ref_out, cuda::step_entry, cuda::step_text,
};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_platform(arch: &str, name: &str) -> Platform {
    cuda_asked(arch, name, 48 * 1024, 273e9, false)
}

fn row_dims(batch: Option<u64>, tail: &[DimExpr]) -> Vec<DimExpr> {
    let mut d = vec![DimExpr::from(Rows)];
    if let Some(b) = batch {
        d.push(b.into());
    }
    d.extend_from_slice(tail);
    d
}

fn port(d: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(d, dtype),
    }
}
fn f32_port(d: Vec<DimExpr>) -> Port {
    port(d, DType::F32)
}

fn hc_up_graph_batch(
    hc: u64,
    h: u64,
    k: u64,
    expose_mix_w: bool,
    batch: Option<u64>,
    dtype: DType,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let up = Linear::of(m.weight(
        &[PathSeg::Field("up".into())],
        TensorType::new(vec![(hc * h).into(), k.into()], dtype),
    ));
    let [down, hn] = m.entry(
        EntryKind::Forward,
        [
            port(row_dims(batch, &[k.into()]), dtype),
            port(row_dims(batch, &[(hc * h).into()]), dtype),
        ],
    );
    let mut exposed = None;
    let mut body = || {
        let gate = down.matmul(&up);
        let mix_w = gate.act(Act::Sigmoid);
        let gated = hn.mul(&mix_w);
        let streams = gated.reshape(row_dims(batch, &[hc.into(), h.into()]));
        let out = streams.mean(if batch.is_some() { 2 } else { 1 });
        exposed = Some(mix_w.clone());
        let taps = vec![
            ("gate", gate),
            ("mix_w", mix_w),
            ("gated", gated),
            ("streams", streams),
        ];
        ([out], Vec::new(), taps)
    };
    if expose_mix_w {
        let ([out], ..) = body();
        return m.finish([(Role::Logits, &out), (Role::Logits, &exposed.unwrap())]);
    }
    let ports = [("down", &down), ("up", up.stored()), ("x", &hn)];
    let [out] = m.tapped("hc_up_mix", &ports, ["mix"], body);
    m.finish([(Role::Logits, &out)])
}

fn hc_up_graph(hc: u64, h: u64, k: u64, expose_mix_w: bool, batch: Option<u64>) -> Graph {
    hc_up_graph_batch(hc, h, k, expose_mix_w, batch, DType::F32)
}

fn mm_graph(n: u64, k: u64, batch: Option<u64>) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let [x] = m.entry(EntryKind::Forward, [f32_port(row_dims(batch, &[k.into()]))]);
    m.finish([(Role::Logits, &x.matmul(&w))])
}

fn cuda_live() -> Option<(Settings, bool)> {
    cuda_runner()
        .filter(|(_, gpu)| gpu.fp16_tile().is_some())
        .map(|(set, gpu)| (set, gpu.bf16_tile().is_some()))
}

/// Checks `rule` against the interpreter on random inputs.
fn check_k32(
    s: &Settings,
    g: &Graph,
    (w_key, rule): (&str, &str),
    (m, rows, widths): (usize, usize, &[usize]),
    (compute, act_bf16, seed): (Compute, bool, u64),
    [multi_tol, bf16_tol]: [f32; 2],
    (form, knobs, entry): (&str, &[&str], Option<&str>),
) {
    let (mx8, act): (_, &'static dyn Stored) = (
        named(form).unwrap(),
        if act_bf16 { BF16_FORM } else { F32_FORM },
    );
    let mut rng = Noise(seed);
    let lead = g.entries[0].inputs[0].ty.shape.0.len() - 1;
    let ins: Vec<_> = widths
        .iter()
        .map(|&w| {
            rand_tensor(
                &mut rng,
                [vec![m], vec![2; lead - 1], vec![w]].concat(),
                0.5,
                act,
            )
        })
        .collect();
    let w_t = rand_tensor(&mut rng, vec![rows, widths[0]], 0.25, mx8);
    let (tol, cos) = match (m >= 2 && compute == Compute::Bf16, act_bf16) {
        (true, _) => (multi_tol, 0.995),
        (false, true) => (bf16_tol, 0.999),
        _ => (1e-4, 0.999999),
    };
    let label = format!("{rule} {form} m={m} rows={rows} {widths:?} {compute:?} bf16={act_bf16}");
    let dev = with_knobs(
        Device::guess(s)
            .pinned(Pins::all(act).pin(w_key, mx8))
            .with_compute(compute)
            .favoring(rule),
        "mxfp8_k32",
        knobs,
    );
    let plan = lower(g, 0, &[(Rows, m as u64)], &dev).expect("lower k32");
    assert_eq!(
        plan.steps.len(),
        1,
        "expected single step for {label}, got {:?}\n{:#?}",
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>(),
        explain(g, 0, &[(Rows, m as u64)], &dev).unwrap()
    );
    assert_eq!(plan.steps[0].rule, rule, "wrong rule for {label}");
    if let Some(e) = entry {
        assert_eq!(step_entry(&plan.steps[0]), e, "entry for {label}");
    }
    let want = ref_out(g, std::slice::from_ref(&w_t), &ins);
    let got = gpu_out(plan, s, &[&w_t], &ins);
    assert_close(&want, &got, cos, tol, &label);
}

#[test]
fn mxfp8_k32_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_platform("sm_121", "NVIDIA GB10");
    let cases = [
        (gb10.clone(), true),
        (cuda_platform("sm_70", "Tesla V100"), true),
        (cuda_platform("sm_61", "NVIDIA GTX 1080 Ti"), false),
    ];
    let (g_hc, g_mm) = (
        hc_up_graph(4, 64, 320, false, None),
        mm_graph(256, 320, None),
    );
    let has_early = |st: &tessera_lower::Step| {
        assert!(st.kernel.pdl());
        let ls = st.kernel.launches(st);
        matches!(ls[0].args.last(), Some(tessera_lower::Arg::Value(b)) if u32::from_ne_bytes(b[..4].try_into().unwrap()) & 64 != 0)
    };
    let mk_dev = |p: &Platform, pins: &Pins, c| {
        Device::guess(&settings)
            .on(p.clone())
            .pinned(pins.clone())
            .with_compute(c)
    };
    for form in ["mxfp8", "mxint8"] {
        let wf = named(form).expect("mx8 form");
        for act in [F32_FORM, BF16_FORM] {
            let pins = Pins::all(act).pin("up", wf).pin("w", wf);
            for compute in [Compute::Exact, Compute::Bf16] {
                for (plat, hit) in &cases {
                    let dev = mk_dev(plat, &pins, compute);
                    for m in [1u64, 3, 64] {
                        for (g, rule) in [
                            (&g_hc, "cuda_hc_up_mix_mxfp8"),
                            (&g_mm, "cuda_mm_mxfp8_k32"),
                        ] {
                            let dev = if form == "mxint8"
                                && plat.arch == "sm_70"
                                && rule == "cuda_mm_mxfp8_k32"
                                && m == 64
                                && compute == Compute::Bf16
                            {
                                dev.clone().favoring(rule)
                            } else {
                                dev.clone()
                            };
                            let p = lower(g, 0, &[(Rows, m)], &dev);
                            if *hit {
                                let p = p.expect(rule);
                                let got = (p.steps.len(), p.steps[0].rule);
                                assert_eq!(
                                    (p.steps.len(), p.steps[0].rule),
                                    (1, rule),
                                    "{form} {act:?} {compute:?} m={m} {rule} got {got:?}"
                                );
                                assert!(has_early(&p.steps[0]));
                            } else if let Ok(p) = p {
                                assert!(p.steps.iter().all(|s| s.rule != rule));
                            }
                        }
                    }
                }
            }
        }
    }
    for arch in ["sm_75", "sm_70", "sm_80", "sm_121"] {
        let plat = cuda_platform(arch, arch);
        let bf16 = matches!(arch, "sm_80" | "sm_121");
        let want = if bf16 {
            "mk_hc4_bf16_tc"
        } else {
            "mk_hc4_m16_tc"
        };
        for form in ["mxfp8", "mxint8"] {
            let pins = Pins::all(F32_FORM).pin("up", named(form).unwrap());
            let dev = mk_dev(&plat, &pins, Compute::Bf16);
            for m in [8u64, 16] {
                let p = lower(&g_hc, 0, &[(Rows, m)], &dev).expect("lower hc4");
                let st = &p.steps[0];
                assert_eq!(st.rule, "cuda_hc_up_mix_mxfp8", "{arch} {form} m={m}");
                assert_eq!(step_entry(st), want, "{arch} {form} m={m}");
                assert_eq!(st.kernel.needs().bf16_tile, bf16, "{arch} {form} m={m}");
            }
        }
    }
    let (g_wide, g_hc2) = (
        mm_graph(6144, 320, None),
        hc_up_graph(2, 256, 320, false, None),
    );
    for arch in ["sm_121", "sm_120"] {
        let plat = cuda_platform(arch, "GB10");
        for (g, m, knobs, entry, fp8_smem, i8_smem) in [
            (
                &g_hc,
                16,
                &["a16_max_m=0"][..],
                "mk_hc4_m16_tc",
                13_984,
                14_720,
            ),
            (
                &g_hc,
                32,
                &["a16_max_m=0"][..],
                "mk_hc4_m32_tc",
                18_208,
                17_024,
            ),
            (
                &g_hc,
                64,
                &["hc4_n16_max_m=64"][..],
                "mk_hc4_m64_tc",
                26_656,
                21_632,
            ),
            (&g_hc, 16, &[][..], "mk_hc4_bf16_tc", 38_208, 38_208),
            (&g_hc2, 16, &[][..], "mk_hc_m16", 11_232, 6_048),
            (&g_hc2, 17, &[][..], "mk_hc_tc", 44_928, 24_192),
            (
                &g_mm,
                16,
                &["mm_m16_min_ctas=1"][..],
                "mk_mm_m16",
                8_032,
                6_048,
            ),
            (
                &g_hc,
                64,
                &["hc4_n16_max_m=32"][..],
                "mk_hc4_tc",
                37_632,
                38_144,
            ),
            (&g_hc, 65, &[][..], "mk_hc4_128_tc", 46_336, 47_360),
            (
                &g_wide,
                24,
                &["mm_tc_min_ctas=32"][..],
                "mk_mm_tc",
                37_632,
                38_144,
            ),
            (
                &g_wide,
                65,
                &["mm_128_min_ctas=0"][..],
                "mk_mm128_tc",
                46_336,
                47_360,
            ),
        ] {
            let mut plans = [None, None];
            for (i, form) in ["mxfp8", "mxint8"].into_iter().enumerate() {
                let pins = Pins::all(F32_FORM)
                    .pin("up", named(form).unwrap())
                    .pin("w", named(form).unwrap());
                let dev = with_knobs(mk_dev(&plat, &pins, Compute::Bf16), "mxfp8_k32", knobs);
                plans[i] = Some(
                    lower(g, 0, &[(Rows, m)], &dev)
                        .expect(entry)
                        .steps
                        .remove(0),
                );
            }
            let [Some(s_fp8), Some(s_i8)] = plans else {
                unreachable!()
            };
            assert_eq!([step_entry(&s_fp8), step_entry(&s_i8)], [entry, entry]);
            assert!(step_text(&s_i8).contains("#define W_I8 1"));
            assert!(!step_text(&s_fp8).contains("#define W_I8"));
            assert_ne!(s_fp8.kernel.load_key(), s_i8.kernel.load_key());
            assert_eq!(s_fp8.kernel.needs().group_bytes, fp8_smem);
            assert_eq!(s_i8.kernel.needs().group_bytes, i8_smem);
            assert_eq!(s_i8.kernel.load(0).unwrap().group_bytes, i8_smem as f64);
            if entry != "mk_hc4_bf16_tc" {
                assert!(s_fp8.kernel.load(0).unwrap().trip.fp8_flops > 0.0);
                assert_eq!(s_i8.kernel.load(0).unwrap().trip.fp8_flops, 0.0);
                assert!(s_i8.kernel.load(0).unwrap().trip.bf16_flops > 0.0);
            }
        }
    }
    let dev = mk_dev(
        &gb10,
        &Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8),
        Compute::Bf16,
    );
    // Multi-consumer mix_w must not fuse.
    let p_exp = lower(&hc_up_graph(4, 64, 320, true, None), 0, &[(Rows, 3)], &dev).unwrap();
    assert!(p_exp.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));
    // K % 256 == 0 skips mm_k32, but fuses hc_up_mix.
    let g_mm256 = mm_graph(2560, 256, None);
    let (g_hc256, g_hc512) = (
        hc_up_graph(4, 2048, 256, false, None),
        hc_up_graph(4, 64, 512, false, None),
    );
    for m in [1u64, 3, 64] {
        let p_mm = lower(&g_mm256, 0, &[(Rows, m)], &dev).expect("lower mm256");
        assert!(p_mm.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
        for g in [&g_hc256, &g_hc512] {
            let p = lower(g, 0, &[(Rows, m)], &dev).expect("lower hc k256");
            assert_eq!(p.steps[0].rule, "cuda_hc_up_mix_mxfp8");
        }
    }
    // Non-weighed Entry inputs never lower to mxfp8 k32 rules.
    let m1 = Model::new(vec![Dim::bounded(Rows, 64)]);
    let [d, hn, up] = m1.entry(
        EntryKind::Forward,
        [
            f32_port(vec![Rows.into(), 320.into()]),
            f32_port(vec![Rows.into(), 256.into()]),
            f32_port(vec![256.into(), 320.into()]),
        ],
    );
    let mm = d.matmul(&Linear::of(up));
    let o1 = hn
        .mul(&mm.act(Act::Sigmoid))
        .reshape(vec![Rows.into(), 4.into(), 64.into()])
        .mean(1);
    let g_in = m1.finish([(Role::Logits, &o1), (Role::Logits, &mm)]);
    let p_in = lower(&g_in, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(
        p_in.steps
            .iter()
            .all(|s| !matches!(s.rule, "cuda_hc_up_mix_mxfp8" | "cuda_mm_mxfp8_k32"))
    );
}

#[test]
fn mxfp8_k32_edges() {
    let Some((s, _)) = cuda_live() else { return };
    let (mx8, g) = (named("mxfp8").expect("mxfp8 form"), mm_graph(32, 96, None));
    let pins = Pins::all(F32_FORM).pin("w", mx8);
    for (m, compute) in [
        (1usize, Compute::Exact),
        (32, Compute::Bf16),
        (129, Compute::Bf16),
    ] {
        let dev = Device::guess(&s)
            .pinned(pins.clone())
            .with_compute(compute)
            .favoring("cuda_mm_mxfp8_k32");
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower edge");
        assert_eq!(plan.steps[0].rule, "cuda_mm_mxfp8_k32");
        let x_big = Tensor::f32(vec![m, 96], vec![131072.0f32; m * 96]);
        let w_unit = Tensor::f32(vec![32, 96], mx8.roundtrip(&vec![0.5f32; 32 * 96]));
        let mut runner = open(plan, &s).expect("open edge");
        runner.load(0, w_unit.view()).expect("load w");
        let out_big = runner.run(&[x_big.view()]).unwrap().remove(0);
        let vals = out_big.floats().unwrap();
        let want = 96.0 * 131072.0 * 0.5;
        assert!(vals.iter().all(|v| v.is_finite()) && (vals[0] - want).abs() / want < 0.05);
        let mut x_nan_v = vec![1.0f32; m * 96];
        x_nan_v[7] = f32::NAN;
        let out_nan = runner
            .run(&[Tensor::f32(vec![m, 96], x_nan_v).view()])
            .unwrap()
            .remove(0);
        let nv = out_nan.floats().unwrap();
        assert!(nv[0].is_nan() && (m == 1 || nv[32].is_finite()));
    }
}

#[test]
fn hc_up_mxfp8_parity() {
    let Some((s, bf16_tile)) = cuda_live() else {
        return;
    };
    for &(m, hc, h, k, compute, bf16) in &[
        (1, 2, 64, 32, Compute::Exact, false),
        (1, 3, 64, 96, Compute::Exact, false),
        (1, 4, 256, 256, Compute::Exact, false),
        (1, 4, 256, 256, Compute::Bf16, true),
        (1, 4, 2048, 256, Compute::Bf16, true),
        (1, 4, 256, 320, Compute::Exact, false),
        (1, 4, 256, 320, Compute::Bf16, true),
        (3, 4, 256, 320, Compute::Bf16, true),
        (2, 3, 64, 96, Compute::Exact, false),
        (3, 4, 256, 256, Compute::Bf16, true),
        (4, 4, 48, 96, Compute::Exact, false),
        (4, 4, 2048, 256, Compute::Bf16, true),
        (8, 4, 64, 160, Compute::Bf16, false),
        (12, 4, 48, 320, Compute::Bf16, true),
        (16, 4, 2048, 256, Compute::Bf16, true),
        (17, 4, 48, 320, Compute::Bf16, true),
        (32, 4, 64, 288, Compute::Bf16, false),
        (64, 4, 64, 320, Compute::Bf16, true),
        (64, 4, 2048, 256, Compute::Bf16, true),
        (65, 4, 64, 320, Compute::Bf16, true),
        (129, 4, 64, 320, Compute::Bf16, true),
        (129, 4, 16, 384, Compute::Bf16, false),
        (256, 4, 128, 320, Compute::Bf16, true),
        (1, 4, 64, 512, Compute::Exact, false),
        (65, 4, 128, 256, Compute::Bf16, true),
        (33, 2, 64, 640, Compute::Bf16, true),
        (19, 4, 32, 32, Compute::Exact, false),
    ] {
        let (g, hn) = (hc_up_graph(hc, h, k, false, None), (hc * h) as usize);
        let c = (compute, bf16, 100 + m as u64 + k);
        let rule = ("up", "cuda_hc_up_mix_mxfp8");
        check_k32(
            &s,
            &g,
            rule,
            (m, hn, &[k as usize, hn]),
            c,
            [0.05, 0.02],
            ("mxfp8", &[], None),
        );
    }
    let a16_entry = if bf16_tile {
        "mk_hc4_bf16_tc"
    } else {
        "mk_hc4_m16_tc"
    };
    for (m, knobs, entry) in [
        (1, &[][..], "mk_hc_m1"),
        (4, &[][..], "mk_hc_m4"),
        (8, &[][..], a16_entry),
        (16, &[][..], a16_entry),
        (16, &["a16_max_m=0"][..], "mk_hc4_m16_tc"),
        (32, &["a16_max_m=0"][..], "mk_hc4_m32_tc"),
        (48, &["hc4_n16_max_m=64"][..], "mk_hc4_m64_tc"),
        (64, &["hc4_n16_max_m=32"][..], "mk_hc4_tc"),
        (65, &[][..], "mk_hc4_128_tc"),
    ] {
        let g = hc_up_graph(4, 64, 320, false, None);
        let c = (Compute::Bf16, true, 300 + m as u64);
        let rule = ("up", "cuda_hc_up_mix_mxfp8");
        check_k32(
            &s,
            &g,
            rule,
            (m, 256, &[320, 256]),
            c,
            [0.05, 0.02],
            ("mxint8", knobs, Some(entry)),
        );
    }
    let paired = hc_up_graph(4, 64, 320, false, Some(2));
    let c = (Compute::Bf16, true, 7);
    let rule = ("up", "cuda_hc_up_mix_mxfp8");
    check_k32(
        &s,
        &paired,
        rule,
        (3, 256, &[320, 256]),
        c,
        [0.05, 0.02],
        ("mxfp8", &[], None),
    );
    check_hc4_tc_rounding(&s);
    if bf16_tile {
        check_hc_bf16_rows(&s);
    }
}

fn run_hc_case(
    s: &Settings,
    (h, k, m, bf16): (usize, usize, usize, bool),
    (w, x, hn): (&[f32], &[f32], &[f32]),
    want: &str,
) -> Vec<f32> {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let (act, dt) = (
        [F32_FORM, BF16_FORM][bf16 as usize],
        [DType::F32, DType::Bf16][bf16 as usize],
    );
    let g = hc_up_graph_batch(4, h as u64, k as u64, false, None, dt);
    let dev = Device::guess(s)
        .pinned(Pins::all(act).pin("up", mx8))
        .with_compute(Compute::Bf16);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower hc");
    let st = &plan.steps[0];
    assert_eq!(st.rule, "cuda_hc_up_mix_mxfp8");
    if !want.is_empty() {
        assert_eq!(step_entry(st), want, "m={m}");
        let fl = st.kernel.launches(st)[0]
            .args
            .last()
            .and_then(|a| a.u32())
            .unwrap();
        assert_eq!((fl & 1) != 0, bf16, "FLAG_X_BF16");
    }
    let mut r = open(plan, s).expect("open hc");
    r.load(0, Tensor::f32(vec![4 * h, k], mx8.roundtrip(w)).view())
        .unwrap();
    let (a, b) = (
        act_in(vec![m, k], x, bf16),
        act_in(vec![m, 4 * h], hn, bf16),
    );
    r.run(&[a.view(), b.view()]).unwrap()[0]
        .view()
        .to_f32()
        .unwrap()
}

/// Checks BF16 activations stay unrounded up to 32 rows.
fn check_hc_bf16_rows(s: &Settings) {
    let (h, k) = (64usize, 2048usize);
    let wave =
        |n, f: f32, a: f32| -> Vec<f32> { (0..n).map(|i| a * (i as f32 * f).sin()).collect() };
    let (w, down, hn) = (
        wave(4 * h * k, 0.37, 0.05),
        wave(k, 1.13, 1.0),
        wave(4 * h, 0.71, 1.0),
    );
    let m33 = if Device::guess(s).name.contains("GB10") {
        "mk_hc4_tc"
    } else {
        "mk_hc4_m64_tc"
    };
    let run = |m, b, e| run_hc_case(s, (h, k, m, b), (&w, &down.repeat(m), &hn.repeat(m)), e);
    for bf16 in [true, false] {
        let one = run(1, bf16, "mk_hc_m1");
        assert!(one.iter().all(|v| v.is_finite()));
        for m in [5usize, 8, 16, 32] {
            let got = run(m, bf16, "mk_hc4_bf16_tc");
            let off = got
                .chunks(h)
                .map(|r| max_abs_diff(r, &one))
                .fold(0.0f32, f32::max);
            assert!(
                got.iter().all(|v| v.is_finite()) && off <= 1e-5,
                "bf16={bf16} m={m} off={off:e}"
            );
        }
        let _ = run(33, bf16, m33);
    }
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (mut w_max, mut x_max) = (vec![0.0; 64 * 32], vec![0.0; 5 * 32]);
    (0..64).for_each(|r| w_max[r * 32] = 0.25 * 2.0f32.powi(-126));
    x_max[0] = f32::MAX;
    let mut w_can = vec![0.0; 64 * 64];
    for r in 0..64 {
        w_can[r * 64..r * 64 + 32].fill(1.0);
        w_can[r * 64 + 32..r * 64 + 64].fill(-1.0);
    }
    let (k_uf, mut w_uf, mut x_uf) = (32768usize, vec![0.0; 64 * 32768], vec![0.0; 5 * 32768]);
    for b in 0..k_uf / 32 {
        x_uf[b * 32] = 1.5 * 2.0f32.powi(-126);
        for r in 0..64 {
            w_uf[r * k_uf + b * 32] = 2.0f32.powi(111);
            w_uf[r * k_uf + b * 32 + 1] = 240.0 * 2.0f32.powi(120);
        }
    }
    let dot_uf = (k_uf / 32) as f32 * 1.5 * 2.0f32.powi(-15);
    let ones = vec![1.0f32; 5 * 64];
    for (k, bf16, x, w, want, tol, tag) in [
        (32, false, x_max, w_max, sig(1.0), 1e-2, "f32_max"),
        (
            64,
            false,
            vec![2.0f32.powi(120); 5 * 64],
            w_can,
            0.5,
            1e-4,
            "cancel",
        ),
        (k_uf, true, x_uf, w_uf, sig(dot_uf), 1e-3, "underflow"),
    ] {
        let out = run_hc_case(s, (16, k, 5, bf16), (&w, &x, &ones), "mk_hc4_bf16_tc");
        assert!(
            out.iter().all(|v| v.is_finite()) && (out[0] - want).abs() < tol,
            "{tag}: {}",
            out[0]
        );
    }
}

fn check_hc4_tc_rounding(s: &Settings) {
    let (h, k) = (64usize, 32usize);
    let down: Vec<f32> = (0..k)
        .map(|i| [1.0, -0.5, 0.0078125, 0.25][i % 4])
        .collect();
    let up: Vec<f32> = (0..4 * h * k)
        .map(|i| [1.0, -0.5, 0.25, 0.5, -1.0][(i * 7 + 3) % 5])
        .collect();
    let hn: Vec<f32> = (0..4 * h).map(|i| 8.0 + ((i % 7) as f32) * 1.25).collect();
    let run = |m| {
        run_hc_case(
            s,
            (h, k, m, true),
            (&up, &down.repeat(m), &hn.repeat(m)),
            "",
        )
    };
    let ref_m1 = run(1);
    for m in [7usize, 16, 17, 32, 48, 64, 65] {
        let got = run(m);
        for row in 0..m {
            let diff = max_abs_diff(&ref_m1, &got[row * h..(row + 1) * h]);
            assert!(diff <= 1e-4, "hc4 rounding drift m={m} row={row}: {diff:e}");
        }
    }
}

#[test]
fn mm_mxfp8_k32_parity() {
    if let Some((settings, _)) = cuda_live() {
        let cases = [
            (1, 256, 320, Compute::Exact, false),
            (1, 256, 320, Compute::Bf16, true),
            (1, 64, 544, Compute::Exact, false),
            (1, 64, 800, Compute::Bf16, true),
            (3, 256, 320, Compute::Bf16, true),
            (4, 48, 96, Compute::Exact, false),
            (4, 64, 736, Compute::Bf16, true),
            (4, 64, 800, Compute::Exact, false),
            (8, 64, 160, Compute::Bf16, false),
            (8, 64, 800, Compute::Bf16, true),
            (12, 48, 320, Compute::Bf16, true),
            (17, 48, 320, Compute::Bf16, true),
            (64, 128, 320, Compute::Bf16, true),
            (129, 128, 320, Compute::Bf16, true),
            (129, 64, 640, Compute::Bf16, false),
            (256, 256, 320, Compute::Bf16, true),
            (19, 16, 32, Compute::Exact, false),
        ];
        for (m, n, k, comp, bf16) in cases {
            let (g, d) = (mm_graph(n, k, None), (m, n as usize, &[k as usize][..]));
            check_k32(
                &settings,
                &g,
                ("w", "cuda_mm_mxfp8_k32"),
                d,
                (comp, bf16, 200 + m as u64 + k),
                [0.25, 0.05],
                ("mxfp8", &[], None),
            );
        }
        for (m, knobs, entry) in [
            (1, &[][..], "mk_mm_m1"),
            (4, &[][..], "mk_mm_m4"),
            (64, &[][..], "mk_mm_tc"),
            (129, &["mm_128_min_ctas=0"][..], "mk_mm128_tc"),
        ] {
            let g = mm_graph(6144, 320, None);
            check_k32(
                &settings,
                &g,
                ("w", "cuda_mm_mxfp8_k32"),
                (m, 6144, &[320]),
                (Compute::Bf16, true, 400 + m as u64),
                [0.25, 0.05],
                ("mxint8", knobs, Some(entry)),
            );
        }
    }
}

#[test]
fn mxfp8_k32_knobs_scope() {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let base = Device::default()
        .on(cuda_platform("sm_121", "NVIDIA GB10"))
        .pinned(Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8))
        .with_compute(Compute::Bf16);
    let (g_hc, g_mm) = (
        hc_up_graph(4, 64, 320, false, None),
        mm_graph(256, 320, None),
    );
    let step = |g, r, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap().steps.remove(0);
    let tuned = with_knobs(
        base.clone(),
        "mxfp8_k32",
        &["str_min=4", "m16_min=6", "tc_min=1", "n16_min=6"],
    );
    for g in [&g_hc, &g_mm] {
        let (s0, s1) = (step(g, 1, &base), step(g, 1, &tuned));
        for (s, vals) in [(&s0, [8, 2, 2, 5]), (&s1, [4, 6, 1, 6])] {
            let txt = step_text(s);
            for (k, v) in ["MK_STR_MIN", "MK_M16_MIN", "MK_TC_MIN", "MK_N16_MIN"]
                .into_iter()
                .zip(vals)
            {
                assert!(txt.contains(&format!("#define {k} {v}")));
            }
        }
        assert_ne!(s0.kernel.load_key(), s1.kernel.load_key());
    }
    assert_eq!(
        [16u64, 32, 64].map(|r| step_entry(&step(&g_hc, r, &base))),
        ["mk_hc4_bf16_tc", "mk_hc4_bf16_tc", "mk_hc4_tc"]
    );
    let dev_no_a16 = with_knobs(base.clone(), "mxfp8_k32", &["a16_max_m=0"]);
    assert_eq!(
        [16u64, 32, 64].map(|r| step_entry(&step(&g_hc, r, &dev_no_a16))),
        ["mk_hc4_m16_tc", "mk_hc4_m32_tc", "mk_hc4_tc"]
    );
    let dev_no_n16 = with_knobs(
        base.clone(),
        "mxfp8_k32",
        &["a16_max_m=0", "hc4_n16_max_m=0"],
    );
    assert_eq!(
        [16u64, 32, 64].map(|r| step_entry(&step(&g_hc, r, &dev_no_n16))),
        ["mk_hc4_tc", "mk_hc4_tc", "mk_hc4_tc"]
    );
    let dev_n16_64 = with_knobs(base.clone(), "mxfp8_k32", &["hc4_n16_max_m=64"]);
    assert_eq!(step_entry(&step(&g_hc, 64, &dev_n16_64)), "mk_hc4_m64_tc");
    let g_mm_wide = mm_graph(6144, 320, None);
    assert_eq!(
        [8u64, 24, 65].map(|r| step_entry(&step(&g_mm_wide, r, &base))),
        ["mk_mm_m16", "mk_mm_tc", "mk_mm128_tc"]
    );
    assert_eq!(step_entry(&step(&g_mm, 65, &base)), "mk_mm_tc");
    let base_mm128 = with_knobs(base.clone(), "mxfp8_k32", &["mm_128_min_ctas=0"]);
    let dev_lo = with_knobs(base_mm128.clone(), "mxfp8_k32", &["m128_min_rows=33"]);
    let dev_hi = with_knobs(base_mm128.clone(), "mxfp8_k32", &["m128_min_rows=128"]);
    for (g, e64, e65_hi, e128) in [
        (&g_hc, "mk_hc4_tc", "mk_hc4_tc", "mk_hc4_128_tc"),
        (&g_mm, "mk_mm_tc", "mk_mm_tc", "mk_mm128_tc"),
    ] {
        let (s64, s65) = (step(g, 64, &base_mm128), step(g, 65, &base_mm128));
        let (s64_lo, s65_hi) = (step(g, 64, &dev_lo), step(g, 65, &dev_hi));
        assert_eq!(
            [&s64, &s65, &s64_lo, &s65_hi].map(step_entry),
            [e64, e128, e128, e65_hi]
        );
        assert_ne!(s64.kernel.load_key(), s64_lo.kernel.load_key());
        assert_ne!(s65.kernel.load_key(), s65_hi.kernel.load_key());
    }
    let (d_hc, d_mm) = (
        hc_up_graph(4, 64, 320, false, Some(2)),
        mm_graph(256, 320, Some(2)),
    );
    let dev_sc = with_knobs(
        base_mm128,
        "mxfp8_k32",
        &["str_min=4,rows=1..16", "m128_min_rows=33,rows=1..20"],
    );
    for (g, e64, e128) in [
        (&d_hc, "mk_hc4_tc", "mk_hc4_128_tc"),
        (&d_mm, "mk_mm_tc", "mk_mm128_tc"),
    ] {
        assert!(step_text(&step(g, 16, &dev_sc)).contains("#define MK_STR_MIN 4"));
        assert!(step_text(&step(g, 17, &dev_sc)).contains("#define MK_STR_MIN 8"));
        assert_eq!(
            [20, 21].map(|r| step_entry(&step(g, r, &dev_sc))),
            [e128, e64]
        );
    }
}
