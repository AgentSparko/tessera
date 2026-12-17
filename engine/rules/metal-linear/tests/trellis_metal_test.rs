//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::trellis::entries;
use tessera_rule_cases::testing::{
    any_gpu, assert_cos, codes, logits, m4_pro, m5_max, mock_platform, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::picked_trellis;
use tessera_trace::{
    Act, DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const PICKED_RULE: &str = "picked_trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

#[derive(Weights)]
struct DenseWeights {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Hidden)]
    su: Vector,
    #[shape(Ffn)]
    sv: Vector,
}

/// 0/4 plain, 1..3/5..7 rotated modes with epilogue checks.
fn dense_graph_shape(mode: u8, inp: usize, out: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, inp as u64),
        Dim::fixed(Ffn, out as u64),
    ]);
    let w: DenseWeights = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    if mode == 0 || mode == 4 {
        let mm = x.matmul(&w.w);
        let y = if mode == 4 { mm.add_vector(&w.sv) } else { mm };
        return m.finish([(Role::Logits, &y)]);
    }
    let src = if mode == 8 {
        x.act(Act::GeluTanh).mul(&x)
    } else {
        x.clone()
    };
    let turned = src
        .mul_vector(&w.su)
        .hadamard(128)
        .matmul(&w.w)
        .hadamard(128);
    let y = match mode {
        1 | 8 => turned.mul_vector(&w.sv),
        3 => turned.add_vector(&w.sv),
        5 => turned.mul_vector(&w.sv).add_vector(&w.sv).act(Act::Gelu),
        6 => turned.mul_vector(&w.sv).act(Act::GeluTanh),
        7 => turned.mul_vector(&w.sv).add(&x),
        _ => turned,
    };
    m.finish([(Role::Logits, &y)])
}

fn dense_graph(mode: u8) -> Graph {
    dense_graph_shape(mode, INP, OUT)
}

/// Random `k2`-half-bit codes for `OUT` by `inp`, packed.
fn pack_codes(inp: usize, k2: usize, draws: &mut Noise) -> Vec<u8> {
    packed(inp, OUT, INPUT_SIDE, &codes(OUT * inp * k2 / 16, draws))
}

/// Packed codes in a form, then `su` and `sv`.
type Coded<'a> = (&'static dyn Load, &'a [u8], &'a Tensor, &'a Tensor);

/// The outputs of `plan` and of the CPU on `x`.
fn outputs(settings: &Settings, plan: Plan, g: &Graph, c: Coded, x: Tensor) -> (Tensor, Tensor) {
    let (form, raw, su, sv) = c;
    let w_f32 = Tensor::f32(vec![OUT, x.shape[1]], form.unpack_all(raw));
    let x = [x];
    let mut want = run(g, &[w_f32, su.clone(), sv.clone()], 0, &x).unwrap();
    let weights = [
        Weight::Packed(form, raw.to_vec()),
        Weight::Floats(su.clone()),
        Weight::Floats(sv.clone()),
    ];
    (run_on(plan, settings, &weights, &x), want.remove(0))
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = any_gpu() else {
        return;
    };
    let mut draws = Noise(71);
    let su = draws.tensor(vec![INP]);
    let sv = draws.tensor(vec![OUT]);
    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("trellis_k2_pmcgx", 4, 1, &[1, 2, 3, 5, 8, 12, 24, 64, 80]),
        ("trellis_k3_pmcgx", 6, 1, &[1, 2, 4, 7, 8, 24, 40, 80]),
        ("trellis_k4_pmcgx", 8, 2, &[1, 3, 8, 12, 40, 64, 80]),
        ("trellis_k2_pmul1x", 4, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x", 6, 1, &[1, 4, 40, 80]),
        ("trellis_k4_pmul1x", 8, 0, &[1, 12, 40, 64]),
        ("trellis_k3", 6, 0, &[1, 6, 12, 40, 64]),
        ("trellis_k4", 8, 1, &[1, 8, 64, 80]),
        ("trellis_k2_mul1", 4, 1, &[1, 4, 24, 64]),
        ("trellis_k3_mul1", 6, 1, &[1, 4, 8, 24, 40, 80]),
        ("trellis_k2_pmul1x_f16", 4, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x_f16", 6, 2, &[2, 12, 80]),
        ("trellis_k4_pmul1x_f16", 8, 0, &[1, 8, 40, 64]),
        ("trellis_k1p5_pmul1x_f16", 3, 1, &[1, 4, 24, 64]),
        ("trellis_k2p5_pmcgx", 5, 1, &[1, 4, 24, 64]),
        ("trellis_k2p5_pmul1x_f16", 5, 2, &[1, 5, 12, 40, 80]),
        ("trellis_k4p5_pmul1x_f16", 9, 1, &[1, 3, 8, 24, 64, 80]),
        ("trellis_k4_mul1_f16", 8, 1, &[1, 4, 24, 64]),
        ("trellis_k5_mul1_f16", 10, 1, &[1, 3, 8, 12, 40, 80]),
        ("trellis_k6_mul1_f16", 12, 1, &[1, 2, 5, 8, 12, 24, 64, 80]),
        ("trellis_k6_mul1_f16", 12, 0, &[1, 4, 40, 64]),
        ("trellis_k4_pmcgx", 8, 3, &[1, 4, 12, 40]),
        ("trellis_k4_pmcgx", 8, 5, &[1, 4, 12, 40]),
        ("trellis_k3_mul1", 6, 6, &[1, 4, 40]),
        ("trellis_k4_pmul1x", 8, 4, &[1, 4, 40]),
    ];
    for &(form_name, bits, mode, row_counts) in cases {
        let g = dense_graph(mode);
        let form = named(form_name).unwrap();
        let raw = pack_codes(INP, bits, &mut draws);
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));
        for &rows in row_counts {
            let x = draws.tensor(vec![rows, INP]);
            let want_tx = rows >= 9 && mode <= 2 && dev.platform.limits.tensor_ops;
            let run_dev = if want_tx {
                dev.clone()
                    .without(form.suffixed("trellis_turned"))
                    .without(form.suffixed("trellis_metal"))
            } else {
                dev.clone()
            };
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &run_dev).unwrap();
            if dev.platform.backend == "metal" {
                let got = entries(&plan, |r| r == RULE);
                assert!(!got.is_empty(), "{form_name} mode={mode} m={rows}");
                if mode != 2 {
                    assert!(
                        plan.steps.iter().all(|s| s.rule != "map"),
                        "{form_name} mode={mode} m={rows} unfused map"
                    );
                }
                if rows <= 8 {
                    assert_eq!(got[0], "tm_turn_in_swiz");
                } else if rows > 16 || want_tx {
                    assert_eq!(got[0], "tm_turn_in_pf");
                }
                assert!(!want_tx || got[1].starts_with("tm_densetx"), "{got:?}");
            }
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            let lbl = format!("{form_name} mode={mode} m={rows}");
            assert_cos(got, want, 0.999, &lbl);
            // Cosine misses a wrong overall scale.
            let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
            let ratio = norm(got) / norm(want);
            assert!((ratio - 1.0).abs() < 1e-2, "{lbl}: norm ratio {ratio}");
        }
    }
}

fn metal_dev(arch: &str, rule: &str, specs: &[&str]) -> Device {
    let dev = Device::guess(&host()).on(mock_platform("metal", arch, &format!("Apple {arch}")));
    tuned(
        &dev.favoring(rule)
            .pinned(Pins::default().pin("w", named("trellis_k3_pmcgx").unwrap())),
        specs,
    )
}

/// Dense entries for `g` on apple9 with `specs`.
fn dense_at(g: &Graph, rows: u64, specs: &[&str]) -> Vec<&'static str> {
    let dev = metal_dev("apple9", RULE, specs);
    entries(&lower(g, 0, &[(Rows, rows)], &dev).unwrap(), |r| r == RULE)
}

fn dense_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == "trellis_reduce")
        .map_or(1, |s| s.kernel.sizes()[2])
}

#[test]
fn dense_takes_tensor_ops() {
    let g = dense_graph_shape(1, 2048, 2048);
    for (tx, form, want) in [
        (true, "trellis_k4", "tm_densetx_mcg"),
        (true, "trellis_k3_pmcgx", "tm_densetx_pmcgx"),
        (true, "trellis_k2_mul1", "tm_densetx_mul1"),
        (true, "trellis_k4_pmul1x", "tm_densetx_pmul1x"),
        (true, "trellis_k3_pmul1x_f16", "tm_densetx_pmul1xf16"),
        (true, "trellis_k6_mul1_f16", "tm_densetx_mul1f16"),
        (false, "trellis_k4", "tm_mcg_k4_pf64"),
        (false, "trellis_k2p5_pmul1x_f16", "tm_pmul1xf16_k2p5_pf64"),
        (false, "trellis_k6_mul1_f16", "tm_m1f_any_pf64"),
    ] {
        let mut d = Device::guess(&host()).on(if tx { m5_max() } else { m4_pro(false) });
        d = d
            .favoring(RULE)
            .pinned(Pins::default().pin("w", named(form).unwrap()));
        let p = lower(&g, 0, &[(Rows, 128)], &d).unwrap();
        let want_entries: Vec<&str> = if tx {
            vec!["tm_turn_in_pf", want]
        } else {
            vec!["tm_turn_in_pf", want, "tm_reduce"]
        };
        assert_eq!(entries(&p, |r| r == RULE), want_entries, "{form}");
        assert_eq!(p.steps.iter().any(|s| s.kernel.needs().tensor_ops), tx);
    }
    let g4k = dense_graph_shape(1, 4096, 4096);
    let f6 = named("trellis_k6_mul1_f16").unwrap();
    let pf = "tm_turn_in_pf";
    let (t16, t32) = ("tm_densetx16_mul1f16", "tm_densetx32_mul1f16");
    let tx_cases: &[(u64, &str, &[&str])] = &[
        (12, "", &[pf, t16]),
        (32, "", &[pf, t16]),
        (48, "", &[pf, t32]),
        (32, "trellis_metal:tx_tile_goal=1", &[pf, t32]),
        (
            12,
            "trellis_metal:tx_min_rows=64",
            &["tm_m1f_any_pf16", "tm_reduce"],
        ),
    ];
    for &(rows, spec, want) in tx_cases {
        let mut d = Device::guess(&host()).on(m5_max()).favoring(RULE);
        d = d.pinned(Pins::default().pin("w", f6));
        if !spec.is_empty() {
            d.knobs.parse(spec).unwrap();
        }
        let p = lower(&g4k, 0, &[(Rows, rows)], &d).unwrap();
        assert_eq!(entries(&p, |r| r == RULE), want);
    }
}

#[test]
fn knobs_override_dense_schedule() {
    // split_cap=16 lifts auto split-K cap from 8 to 16.
    let g_sk = dense_graph_shape(1, 2048, 128);
    let splits = |specs: &[&str]| {
        let dev = metal_dev("apple9", RULE, specs);
        dense_splits(&lower(&g_sk, 0, &[(Rows, 1)], &dev).unwrap())
    };
    let goal = "trellis_metal:split_goal=128";
    assert_eq!(splits(&[goal]), 8);
    assert_eq!(splits(&[goal, "trellis_metal:split_cap=16"]), 16);
    // mid_rows=24 keeps pf16 at m=24 across rotated and unscaled modes.
    for mode in [1u8, 2] {
        let g = dense_graph(mode);
        let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
        assert_eq!(dense_at(&g, 24, &[]), pf32);
        let mid = dense_at(&g, 24, &["trellis_metal:mid_rows=24"]);
        assert_eq!(mid, ["tm_pmcgx_k3_pf16"]);
        // pf32_max_rows=64 keeps pf32 at m=48 instead of pf64.
        assert_eq!(dense_at(&g, 48, &[]), ["tm_turn_in_pf", "tm_pmcgx_k3_pf64"]);
        assert_eq!(dense_at(&g, 48, &["trellis_metal:pf32_max_rows=64"]), pf32);
    }
    // Residual add at m=1 must not fuse as bias.
    let g_res = dense_graph_shape(7, OUT, OUT);
    let dev = metal_dev("apple9", RULE, &[]);
    let plan = lower(&g_res, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "map"));
}

#[test]
fn knobs_override_picked_schedule() {
    let g = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let pick = |rows: u64, specs: &[&str]| {
        let dev = metal_dev("apple9", PICKED_RULE, specs);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        entries(&plan, |r| r == PICKED_RULE)
    };
    let turned = |k| ["tm_pick_group", "tm_pick_turn_x", k];
    let p = "picked_trellis_metal";
    assert_eq!(pick(4, &[]), ["tm_pickmix_pmcgx_t"]);
    let g4 = format!("{p}:group_min_rows=4");
    assert_eq!(pick(4, &[&g4]), ["tm_pick_group", "tm_pickgrp_pmcgx_t"]);
    let pf16 = [
        g4.as_str(),
        "picked_trellis_metal:pf_min_rows=8",
        "picked_trellis_metal:pf_density=1",
    ];
    assert_eq!(pick(4, &pf16), turned("tm_pickmix_pf16_pmcgx_t"));
    assert_eq!(pick(100, &[]), turned("tm_pickmix_pf32_pmcgx_t"));
    let bm32 = format!("{p}:pf_bm32_per_expert=32");
    let bm64 = format!("{p}:pf_bm64_per_expert=20");
    assert_eq!(pick(100, &[&bm32]), turned("tm_pickmix_pf16_pmcgx_t"));
    assert_eq!(pick(100, &[&bm64]), turned("tm_pickmix_pf64_pmcgx_t"));
}

#[test]
fn knobs_scoped_rows_chip() {
    let g_dense = dense_graph(1);
    let k_dense = [
        "trellis_metal:mid_rows=24,rows=24,chip=apple9",
        "trellis_metal:pf32_max_rows=64,rows=48,chip=apple9",
    ];
    let dense_on = |arch: &str, rows: u64| {
        let dev = metal_dev(arch, RULE, &k_dense);
        entries(&lower(&g_dense, 0, &[(Rows, rows)], &dev).unwrap(), |r| {
            r == RULE
        })
    };
    let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
    assert_eq!(dense_on("apple9", 24), ["tm_pmcgx_k3_pf16"]);
    assert_eq!(dense_on("apple8", 24), pf32);
    assert_eq!(dense_on("apple9", 20), pf32);
    assert_eq!(dense_on("apple9", 48), pf32);
    assert_eq!(dense_on("apple8", 48), [pf32[0], "tm_pmcgx_k3_pf64"]);
    let g_pick = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let pick_at = |arch: &str, rows: u64, spec: &str| {
        let dev = metal_dev(arch, PICKED_RULE, &[spec]);
        let plan = lower(&g_pick, 0, &[(Rows, rows)], &dev).unwrap();
        entries(&plan, |r| r == PICKED_RULE)
    };
    let k_pick = "picked_trellis_metal:group_min_rows=4,rows=4,chip=apple9";
    let grp = ["tm_pick_group", "tm_pickgrp_pmcgx_t"];
    assert_eq!(pick_at("apple9", 4, k_pick), grp);
    assert_eq!(pick_at("apple8", 4, k_pick), ["tm_pickmix_pmcgx_t"]);
    assert_eq!(pick_at("apple9", 5, k_pick), ["tm_pickmix_pmcgx_t"]);
    // Expert-row count (8) must not match plan Rows (4).
    let k_local = "picked_trellis_metal:group_min_rows=4,rows=8,chip=apple9";
    assert_eq!(pick_at("apple9", 4, k_local), ["tm_pickmix_pmcgx_t"]);
    // Both dense paths scope by plan Rows (48 vs 24).
    let s48 = "trellis_metal:mid_rows=24,rows=48,chip=apple9";
    let s24 = "trellis_metal:mid_rows=24,rows=24,chip=apple9";
    for (label, mode) in [("rotated", 1), ("unscaled", 3)] {
        let g = tessera_testkit::freeze_local_rows(dense_graph(mode), 24);
        for (spec, want) in [(s48, &["tm_pmcgx_k3_pf16"][..]), (s24, &pf32[..])] {
            let plan = lower(&g, 0, &[(Rows, 48)], &metal_dev("apple9", RULE, &[spec])).unwrap();
            assert!(
                plan.steps.iter().all(|s| s.rule != "hadamard"),
                "{label} {spec}"
            );
            assert_eq!(entries(&plan, |r| r == RULE), want, "{label} {spec}");
        }
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = any_gpu() else {
        return;
    };
    if Device::guess(&settings).platform.backend != "metal" {
        return;
    }
    let mut draws = Noise(193);
    // Dense tuned cases: mid_rows, pf32_max_rows, split_cap, uneven mul1, epilogue split-K.
    let (sw, pf, red) = ("tm_turn_in_swiz", "tm_turn_in_pf", "tm_reduce");
    let bf = named("bf16").unwrap();
    // An empty `expect` runs native bf16 inputs and outputs.
    let mut check =
        |form_name: &str, mode: u8, rows: usize, inp: usize, specs: &[&str], expect: &[&str]| {
            let (form, bf16) = (named(form_name).unwrap(), expect.is_empty());
            let k2 = tessera_mem::trellis::parse_form_half(form_name).unwrap().0 as usize;
            let g = dense_graph_shape(mode, inp, OUT);
            let raw = pack_codes(inp, k2, &mut draws);
            let (su, sv, x) = (
                draws.tensor(vec![inp]),
                draws.tensor(vec![OUT]),
                draws.tensor(vec![rows, inp]),
            );
            let mut pins = Pins::default().pin("w", form);
            if bf16 {
                pins = pins.activations(bf).outputs(bf);
            }
            let dev = Device::guess(&settings).favoring(RULE).pinned(pins);
            let knobs: Vec<_> = specs.iter().map(|spec| format!("{RULE}:{spec}")).collect();
            let dev = tuned(&dev, &knobs);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if !bf16 {
                assert_eq!(entries(&plan, |r| r == RULE), expect);
            }
            let fused = |s: &str| s != "map" && (!bf16 || s != "hadamard");
            assert!(plan.steps.iter().all(|s| fused(s.rule)));
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            assert!(want.iter().all(|v| v.is_finite()));
            let min = if bf16 { 0.998 } else { 0.999 };
            assert_cos(got, want, min, &format!("{form_name} {specs:?} m={rows}"));
        };
    let (p3, m3) = ("trellis_k3_pmcgx", "trellis_k3_mul1");
    let mid = ["mid_rows=24", "tx_min_rows=128"];
    let k64 = ["pf32_max_rows=64", "tx_min_rows=128"];
    let t32 = ["pf32_max_rows=64", "tx_tile_goal=1"];
    let sk = ["split_goal=128", "split_cap=16"];
    check(p3, 1, 24, INP, &mid, &["tm_pmcgx_k3_pf16"]);
    check(p3, 1, 40, INP, &k64, &[pf, "tm_pmcgx_k3_pf32"]);
    if Device::guess(&settings).platform.limits.tensor_ops {
        check(p3, 1, 40, INP, &t32, &[pf, "tm_densetx32_pmcgx"]);
    }
    check(p3, 1, 1, 2048, &sk, &[sw, "tm_pmcgx_k3_d1", red]);
    check(m3, 1, 1, 640, &["splits=3"], &[sw, "tm_mul1_k3_d1", red]);
    check(p3, 5, 1, 512, &["splits=2"], &[sw, "tm_pmcgx_k3_d1", red]);
    check(p3, 1, 16, 512, &[], &["tm_pmcgx_k3_pf16", red]);
    check(
        p3,
        8,
        40,
        INP,
        &k64,
        &["tm_turn_in_geglu", "tm_pmcgx_k3_pf32"],
    );
    // Native bf16 inputs and outputs across decode and prefill.
    let f4 = "trellis_k4_mul1";
    for (mode, rows) in [(1, 1), (1, 12), (1, 64), (5, 64), (8, 64)] {
        check(f4, mode, rows, INP, &[], &[]);
    }
    check(f4, 1, 1, 512, &["splits=2"], &[]);
    // Fused GeGLU ROT_OUT chain parity on pf64.
    #[derive(Weights)]
    struct SquareW {
        #[shape(Hidden, Hidden)]
        w: Linear,
        #[shape(Hidden)]
        s: Vector,
    }
    let mc = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, OUT as u64),
    ]);
    let cw: SquareW = tessera_trace::declare(&mc);
    let ty = logits(TensorType::new([Rows, Hidden], DType::F32));
    let [cx, cup] = mc.entry(EntryKind::Forward, [ty.clone(), ty]);
    let r = |t: tessera_trace::Tensor| {
        t.mul_vector(&cw.s)
            .hadamard(128)
            .matmul(&cw.w)
            .hadamard(128)
            .mul_vector(&cw.s)
    };
    let (cg, p4) = (
        mc.finish([(Role::Logits, &r(r(cx).act(Act::GeluTanh).mul(&cup)))]),
        named("trellis_k4_pmul1x_f16").unwrap(),
    );
    let (gw, cs) = (pack_codes(OUT, 8, &mut draws), draws.tensor(vec![OUT]));
    let ins = [draws.tensor(vec![64, OUT]), draws.tensor(vec![64, OUT])];
    let cdev = Device::guess(&settings)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", p4));
    let kn =
        ["pf_tile_goal=1", "pf_split_goal=1", "tx_min_rows=4096"].map(|k| format!("{RULE}:{k}"));
    let cplan = lower(&cg, 0, &[(Rows, 64)], &tuned(&cdev, &kn)).unwrap();
    assert!(entries(&cplan, |r| r == RULE).contains(&"tm_pmul1xf16_k4_pf64_geglu"));
    let wc = [Tensor::f32(vec![OUT, OUT], p4.unpack_all(&gw)), cs.clone()];
    let wg = [Weight::Packed(p4, gw), Weight::Floats(cs)];
    let want = run(&cg, &wc, 0, &ins).unwrap().remove(0);
    let got = run_on(cplan, &settings, &wg, &ins);
    assert_cos(
        got.floats().unwrap(),
        want.floats().unwrap(),
        0.999,
        "geglu chain pf64",
    );
}
