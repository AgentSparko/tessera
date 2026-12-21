//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::trellis::entries;
use tessera_rule_cases::testing::{
    any_gpu, assert_cos, codes, logits, mock_platform, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{TurnPost, TurnedLinear, turned_linear};
use tessera_trace::{
    Act, DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

use TurnPost::*;
/// Dense posts, in the order the tests number them.
const POSTS: [TurnPost; 9] = [
    Plain, Signs, Bare, Shift, PlainBias, Gelu, GeluTanh, Residual, Geglu,
];

fn dense_graph_shape(mode: u8, inp: usize, out: usize) -> Graph {
    let (k, n) = (inp as u64, out as u64);
    turned_linear(&TurnedLinear {
        k,
        n,
        max_rows: 128,
        post: POSTS[mode as usize],
    })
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
                    let fallback = got.iter().any(|e| e.contains("_any_"));
                    assert_eq!(got[0] == "tm_turn_in_swiz", fallback, "{got:?}");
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

fn dense_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == "trellis_reduce")
        .map_or(1, |s| s.kernel.sizes()[2])
}

#[test]
fn knobs_override_dense_schedule() {
    // split_cap=16 lifts auto split-K cap from 12 to 16.
    let g_sk = dense_graph_shape(1, 6144, 128);
    let splits = |specs: &[&str]| {
        let dev = metal_dev("apple9", RULE, specs);
        dense_splits(&lower(&g_sk, 0, &[(Rows, 1)], &dev).unwrap())
    };
    let goal = "trellis_metal:split_goal=128";
    assert_eq!(splits(&[goal]), 12);
    assert_eq!(splits(&[goal, "trellis_metal:split_cap=16"]), 16);
    assert_eq!(splits(&[goal, "trellis_metal:split_min_blocks=8"]), 6);
    // Residual add at m=1 must not fuse as bias.
    let g_res = dense_graph_shape(7, OUT, OUT);
    let dev = metal_dev("apple9", RULE, &[]);
    let plan = lower(&g_res, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "map"));
    // Dense tx split-K activates on g17d, not g17s.
    let g_tx = dense_graph_shape(1, 2048, 4096);
    let pins = Pins::default().pin("w", named("trellis_k4_pmcgx").unwrap());
    for (arch, want_sk) in [("applegpu_g17d", true), ("applegpu_g17s", false)] {
        let mut p = mock_platform("metal", arch, arch);
        p.limits.tensor_ops = true;
        let plan = lower(
            &g_tx,
            0,
            &[(Rows, 16)],
            &Device::guess(&host())
                .on(p)
                .favoring(RULE)
                .pinned(pins.clone()),
        )
        .unwrap();
        assert_eq!(entries(&plan, |r| r == RULE)[1], "tm_densetx16_pmcgx_k4");
        assert_eq!(dense_splits(&plan) > 1, want_sk);
    }
}

#[test]
fn knobs_scoped_rows_chip() {
    let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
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
    let (p3, m3, p4) = ("trellis_k3_pmcgx", "trellis_k3_mul1", "trellis_k4_pmcgx");
    let mid = ["mid_rows=24", "tx_min_rows=128"];
    let k64 = ["pf32_max_rows=64", "tx_min_rows=128"];
    let t32 = ["pf32_max_rows=64", "tx_tile_goal=1"];
    let sk = ["split_goal=128", "split_cap=16"];
    let tsk = ["tx_split_goal=16"];
    check(p3, 1, 24, INP, &mid, &["tm_pmcgx_k3_pf16"]);
    check(p3, 1, 40, INP, &k64, &[pf, "tm_pmcgx_k3_pf32"]);
    if Device::guess(&settings).platform.limits.tensor_ops {
        check(p3, 1, 40, INP, &t32, &[pf, "tm_densetx32_pmcgx"]);
        check(p4, 1, 32, 1024, &tsk, &[pf, "tm_densetx16_pmcgx_k4", red]);
    }
    let no_in = ["splits=2", "inline_in=0"];
    check(p3, 1, 1, 2048, &sk, &["tm_pmcgx_k3_d1", red]);
    check(p3, 1, 1, 2048, &no_in, &[sw, "tm_gen_any_d1", red]);
    check(m3, 1, 1, 640, &["splits=3"], &["tm_mul1_k3_d1", red]);
    check(p3, 5, 1, 512, &["splits=2"], &["tm_pmcgx_k3_d1", red]);
    check(p3, 1, 16, 512, &[], &["tm_pmcgx_k3_pf16", red]);
    let geglu = ["tm_turn_in_geglu", "tm_pmcgx_k3_pf32"];
    check(p3, 8, 40, INP, &k64, &geglu);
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
    let cg = mc.finish([(Role::Logits, &r(r(cx).act(Act::GeluTanh).mul(&cup)))]);
    let p4 = named("trellis_k4_pmul1x_f16").unwrap();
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
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    assert_cos(got, want, 0.999, "geglu chain pf64");
}
