//! CUDA selection and parity: `pmul1x`, `pmul1x-f16`, half widths.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Composite, Dim, NodeId, Op, Region};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Weight, named};
use tessera_lower::{Compute, Device, Pick, Pins, Platform, Recipe, Settings, Source};
use tessera_mem::trellis::{Codebook, INPUT_SIDE, form_for_half, parse_form_half};
use tessera_rule_cases::testing::trellis::{
    MoeSpec, PickedCase, assert_close, assert_declined, bf16_dev, cuda_texts, entries, first_out,
    layer_scope, live_cuda, low, make_dense_weight, moe_graph, pinned, probe_platform, ref_matmul,
    rms_pair, run_dense_check, sm120,
};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{linear, picked_trellis, turned};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const DIMS: [usize; 4] = [8, 4, 256, 256];
const OUT: usize = DIMS[3];

fn cuda_sm120() -> Platform {
    sm120("cuda sm_120", 188, 1792e9)
}
const FORCE_FP16: &str = "#define DTR_FORCE_FP16 1";
fn check_cuda_select(
    g: &tessera_graph::Graph,
    fnames: &[&str],
    rows: u64,
    rule: &str,
    prefix: &str,
    need_fp16: bool,
) {
    for fname in fnames {
        let prefix = match (*fname, prefix) {
            ("trellis_k4p5_pmul1x_f16", "ptr_k2_gen") => "ptr_k4p5_gen",
            ("trellis_k4p5_pmul1x_f16", "dtr_k2_gen") => "dtr_k4p5_gen",
            _ => prefix,
        };
        let texts = cuda_texts(&low(g, rows, &pinned(&cuda_sm120(), Compute::Bf16, fname)));
        let hit = texts
            .iter()
            .find(|(r, e, _)| *r == rule && e.starts_with(prefix));
        let (_, _, text) =
            hit.unwrap_or_else(|| panic!("{fname} rows={rows} missed {rule} {prefix}"));
        assert_eq!(
            text.contains(FORCE_FP16),
            need_fp16,
            "{fname} rows={rows} DTR_FORCE_FP16"
        );
    }
}
/// Exact `fnames` plans decline `rules` and `prefix` entries.
fn check_declined(
    plat: &Platform,
    g: &tessera_graph::Graph,
    fnames: &[&str],
    (rows, rules, prefix): (u64, &[&str], &str),
) {
    for fname in fnames {
        let plan = low(g, rows, &pinned(plat, Compute::Exact, fname));
        assert_declined(&format!("{fname} rows={rows}"), &plan, rules, prefix);
    }
}
#[test]
fn dense_pmul1x_cuda_select() {
    let g = linear(&[Dim::bounded(Rows, 64)], 1024, 256);
    let fnames: Vec<_> = "trellis_k1p5_pmul1x_f16 trellis_k2_pmul1x_f16 trellis_k2p5_pmul1x_f16 \
        trellis_k3_pmul1x_f16 trellis_k4_pmul1x_f16 trellis_k4p5_pmul1x_f16 trellis_k1p5_pmcgx \
        trellis_k2p5_pmcgx trellis_k1p5_pmul1x trellis_k2p5_pmul1x"
        .split_whitespace()
        .collect();
    check_cuda_select(&g, &fnames, 4, "trellis_mma", "dtr_k2_gen", false);
    check_cuda_select(&g, &fnames, 32, "trellis_mma", "dtr_pre_pm", true);
    check_cuda_select(&g, &fnames, 32, "trellis_mma", "dtr_reduce_epi", true);
    let whole = ["trellis_k3_pmul1x", "trellis_k4_pmul1x", "trellis_k4_pmcgx"];
    check_cuda_select(&g, &whole, 32, "trellis_mma", "dtr_pre_gen4_k", false);
    check_cuda_select(&g, &whole, 32, "trellis_mma", "dtr_reduce_epi", false);
    let (tg, pm) = (turned(&[Dim::bounded(Rows, 64)]), ["trellis_k4_pmcgx"]);
    check_cuda_select(&tg, &pm, 4, "trellis_mma", "dtr_k4_pmcgx_t1", false);
    check_cuda_select(&tg, &pm, 16, "trellis_mma", "dtr_k4_pmcgx_t2", false);
    for rows in [4, 32] {
        check_declined(&cuda_sm120(), &g, &fnames, (rows, &["trellis_mma"], "dtr_"));
    }
}
#[test]
fn picked_pmul1x_cuda_select() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let fnames: Vec<_> = "trellis_k1p5_pmul1x_f16 trellis_k2_pmul1x_f16 trellis_k2p5_pmul1x_f16 \
        trellis_k3_pmul1x_f16 trellis_k4_pmul1x_f16 trellis_k4p5_pmul1x_f16 \
        trellis_mix_pmul1x_f16 trellis_k1p5_pmcgx trellis_k2p5_pmcgx"
        .split_whitespace()
        .collect();
    check_cuda_select(&g, &fnames, 1, "picked_trellis", "ptr_k2_gen", false);
    check_cuda_select(&g, &fnames, 128, "picked_trellis", "ptr_pf", false);
    check_cuda_select(&g, &fnames, 512, "picked_trellis_prefill", "ptr_pre", true);
    let rules = ["picked_trellis", "picked_trellis_prefill"];
    for m in [1u64, 37, 512] {
        let k2p5 = ["trellis_k2p5_pmul1x_f16"];
        check_declined(&cuda_sm120(), &g, &k2p5, (m, &rules, "ptr_"));
    }
}
#[test]
fn half_width_codegen_parity() {
    let g = linear(&[Dim::bounded(Rows, 16)], 128, 128);
    let targets: Vec<_> = runs()
        .into_iter()
        .filter(|s| s.gpu() != Some(Backend::Cuda) || probe_platform(s).is_some())
        .collect();
    let mut draws = Noise(17);
    let x = Tensor::f32(vec![4, 128], (0..4 * 128).map(|_| draws.draw()).collect());
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for (k2, book) in [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
        (9, Codebook::Pmul1xF16),
    ] {
        let form = form_for_half(k2, book).unwrap();
        let mut s = 13u32 + k2 * 31;
        let (load, w_f32, weight) = make_dense_weight([128, 128], k2, book, 1, || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (s >> 16) as u8
        });
        let want = ref_matmul(x.floats().unwrap(), &w_f32, [4, 128, 128]);
        assert!(want.iter().all(|v| v.is_finite()));
        for target in targets.iter().chain([&native]) {
            let mut dev = Device::guess(target)
                .with_compute(Compute::Exact)
                .pinned(Pins::default().pin("w", load));
            // Keep coded weights on host instead of widening.
            if dev.platform.backend == Platform::HOST {
                dev.platform.host_memory = 0;
            }
            let plan = low(&g, 4, &dev);
            assert_eq!(plan.weights[0].slot.form.name(), form.name());
            let mut runner = open(plan, target).unwrap();
            runner.load_weight(0, &weight).unwrap();
            let got = runner.run(&[x.view()]).unwrap();
            let limits = if target.gpu() == Some(Backend::Cuda) {
                (2e-2, 0.9999)
            } else {
                (1e-4, 0.999999)
            };
            assert_close(form.name(), got[0].floats().unwrap(), &want, limits);
        }
    }
}
#[test]
fn dense_pmul1x_exact_overflow() {
    let Some((target, _)) = live_cuda() else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], 128, 128);
    let mut draws = Noise(0xE1AC_7001);
    for (k2, book) in [(3u32, Codebook::Pmul1xF16), (5, Codebook::Pmcgx)] {
        let (load, w_f32, weight) =
            make_dense_weight([128, 128], k2, book, 1, || draws.word() as u8);
        for m in [4usize, 32] {
            let mut x_data: Vec<f32> = (0..m * 128).map(|_| draws.draw()).collect();
            x_data[0] = 65536.0;
            let cfg = (Compute::Exact, false, 2e-1, 0.999999);
            run_dense_check(
                &target,
                &g,
                (load, &weight, &w_f32),
                x_data,
                [m, 128, 128],
                cfg,
            );
        }
    }
}
#[test]
fn dense_pmul1x_cuda_parity() {
    let Some((target, _)) = live_cuda() else {
        return;
    };
    let k_dim = 1024usize;
    let g = linear(&[Dim::bounded(Rows, 64)], k_dim as u64, OUT as u64);
    let mut draws = Noise(0x5A17_004B);
    for (book, ks) in [
        (Codebook::Pmul1xF16, &[3u32, 4, 5, 6, 8, 9][..]),
        (Codebook::Pmcgx, &[3, 5, 8]),
        (Codebook::Pmul1x, &[3, 4, 5, 8]),
    ] {
        for &k2 in ks {
            let (load, w_f32, weight) =
                make_dense_weight([k_dim, OUT], k2, book, 1, || draws.word() as u8);
            for m in [4usize, 32, 37] {
                let x_data: Vec<f32> = (0..m * k_dim).map(|_| draws.draw() * 0.5).collect();
                let fp8 =
                    matches!(book, Codebook::Pmul1x | Codebook::Pmcgx) && k2 % 2 == 0 && m > 4;
                let (max_off, min_cos) = if fp8 { (2.0, 0.998) } else { (1e-1, 0.9999) };
                run_dense_check(
                    &target,
                    &g,
                    (load, &weight, &w_f32),
                    x_data,
                    [m, k_dim, OUT],
                    (Compute::Bf16, true, max_off, min_cos),
                );
            }
        }
    }
}
#[test]
fn picked_pmul1x_cuda_parity() {
    let Some((target, _)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xC0DA_4B01);
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    let fnames = "trellis_k1p5_pmul1x_f16 trellis_k2_pmul1x_f16 trellis_k2p5_pmul1x_f16 \
        trellis_k4_pmul1x_f16 trellis_k4p5_pmul1x_f16 trellis_k4_mul1_f16 trellis_k5_mul1_f16 \
        trellis_k6_mul1_f16 trellis_k1p5_pmcgx trellis_k2p5_pmcgx trellis_mix_pmul1x_f16";
    for fname in fnames.split_whitespace() {
        let widths = fname.contains("_mix_").then_some(&mix_w[..]);
        let case = PickedCase {
            widths,
            ..PickedCase::plain(DIMS, fname)
        };
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        for m in [4usize, 37] {
            let inputs = case.inputs(m, None, &mut rng);
            let wf = fix.want(&g, &inputs);
            let dev = Device::guess(&target)
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().pin("w", fix.form));
            let plan = low(&g, m as u64, &dev);
            assert!(
                plan.steps.iter().any(|s| s.rule == "picked_trellis"),
                "{fname} m={m}"
            );
            assert_close(fname, &fix.run(plan, &target, &inputs), &wf, (5e-2, 0.9999));
        }
    }
}
fn check_picked_prefill(bm: u64) {
    let Some((target, platform)) = live_cuda() else {
        return;
    };
    if platform.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(0xC0DA_4B02 + bm);
    let m = 73usize;
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    // FP8 activations: E4M3 whole widths run on MXFP8 tiles.
    let (f16, fp8) = ((5e-2, 0.9999), (0.15, 0.998));
    let fnames = "trellis_k1p5_pmul1x_f16 trellis_k4_pmul1x_f16 trellis_k4p5_pmul1x_f16 \
        trellis_k4_mul1_f16 trellis_k5_mul1_f16 trellis_k6_mul1_f16 trellis_k2p5_pmcgx \
        trellis_mix_pmul1x_f16 trellis_k1p5_pmul1x trellis_k4_pmul1x trellis_mix_pmul1x";
    for fname in fnames.split_whitespace() {
        let widths = fname.contains("_mix_").then_some(&mix_w[..]);
        let limits = if matches!(fname, "trellis_k4_pmul1x" | "trellis_mix_pmul1x") {
            fp8
        } else {
            f16
        };
        let case = PickedCase {
            widths,
            ..PickedCase::plain(DIMS, fname)
        };
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        let inputs = case.inputs(m, None, &mut rng);
        let wf = fix.want(&g, &inputs);
        let pins = Pins::default().pin("w", fix.form);
        let dev = bf16_dev(&platform, pins, &[("picked_trellis:pre_bm", bm)])
            .favoring("picked_trellis_prefill")
            .requiring_favored(true);
        let plan = low(&g, m as u64, &dev);
        assert!(
            plan.steps
                .iter()
                .any(|s| s.rule == "picked_trellis_prefill"),
            "{fname} bm={bm} m={m}"
        );
        assert_close(fname, &fix.run(plan, &target, &inputs), &wf, limits);
    }
}
#[test]
fn picked_prefill_parity() {
    for bm in [64, 128] {
        check_picked_prefill(bm);
    }
}
#[test]
fn rotated_scoped_exact_declined() {
    let mut g = turned(&[Dim::bounded(Rows, 64)]);
    let i = g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32;
    let (a, b) = (NodeId(i), NodeId(i + 1));
    let reads = g.reads(a, b);
    g.regions
        .push(Region::new(Composite::Layer, [a, b], reads, vec![a]));
    let cuda = cuda_sm120();
    let recipe = Recipe {
        compute: Compute::Bf16,
        scoped: vec![layer_scope(Compute::Exact)],
        pins: Pins::default().pin("w", named("trellis_k2p5_pmul1x_f16").unwrap()),
        favor: Some("trellis_mma".into()),
        ..Recipe::default()
    };
    let dev = Device::default().on(cuda).with(&recipe);
    for m in [4u64, 32] {
        let tag = format!("scoped exact rotated m={m}");
        assert_declined(&tag, &low(&g, m, &dev), &["trellis_mma"], "dtr_");
    }
}
#[test]
fn picked_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let mx8_form = named("trellis_k3_pmcgx").unwrap();
    let f16_form = named("trellis_k2p5_pmul1x_f16").unwrap();
    let single = picked_trellis([8, 4, 128, 128], true, true, 0);
    let entries_of = |g: &tessera_graph::Graph, pins: Pins| {
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16);
        let dev = dev.pinned(pins).favoring("picked_trellis_prefill");
        entries(&low(g, 512, &dev.requiring_favored(true)), |_| true)
    };
    let e_mx8 = entries_of(&single, Pins::default().pin("w", mx8_form));
    let e_f16 = entries_of(&single, Pins::default().pin("w", f16_form));
    assert!(e_mx8.contains(&"ptr_prep"), "{e_mx8:?}");
    assert!(e_f16.contains(&"ptr_prep_f16"), "{e_f16:?}");
    assert!(!e_f16.contains(&"ptr_prep"), "{e_f16:?}");
    let fused = moe_graph(MoeSpec::plain(8, 4), None);
    let pins = |gate| {
        Pins::default()
            .pin("w", mx8_form)
            .pin("w.gate", gate)
            .pin("w.down", mx8_form)
    };
    let (mx8_fused, mix_fused) = (
        entries_of(&fused, pins(mx8_form)),
        entries_of(&fused, pins(f16_form)),
    );
    assert!(mx8_fused.contains(&"ptr_prep2"), "{mx8_fused:?}");
    assert!(mix_fused.contains(&"ptr_prep2_f16"), "{mix_fused:?}");
    assert!(
        !mix_fused
            .iter()
            .any(|&e| matches!(e, "ptr_prep2" | "ptr_pre8_t" | "ptr_pre16_t")),
        "{mix_fused:?}"
    );
    assert_eq!(
        mix_fused
            .iter()
            .filter(|e| e.ends_with("_k2") || e.ends_with("_f16"))
            .count(),
        4,
        "{mix_fused:?}"
    );
}
#[test]
fn dense_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let (mx8_form, f16_form) = (
        named("trellis_k3_pmcgx").unwrap(),
        named("trellis_k2p5_pmul1x_f16").unwrap(),
    );
    let (plain, rms_mm) = (linear(&[Dim::bounded(Rows, 64)], 256, 256), rms_pair());
    let entries = |g: &tessera_graph::Graph, pins: Pins| -> Vec<(&'static str, bool)> {
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        let texts = cuda_texts(&low(g, 48, &dev));
        texts
            .into_iter()
            .map(|(_, e, t)| (e, t.contains(FORCE_FP16)))
            .collect()
    };
    for (base, graph, mx, half, fused) in [
        ("dtr_prep", &plain, mx8_form, f16_form, false),
        (
            "dtr_prep_fused",
            &rms_mm,
            named("trellis_k3_pmcgx_rot").unwrap(),
            named("trellis_k2p5_pmul1x_f16_rot").unwrap(),
            true,
        ),
    ] {
        let pins = |f| {
            let p = Pins::default().pin("w", f);
            if fused { p.pin("w2", f) } else { p }
        };
        let old = entries(graph, pins(mx));
        let new = entries(graph, pins(half));
        assert!(old.contains(&(base, false)), "{old:?}");
        let fp16 = format!("{base}_f16");
        assert!(new.contains(&(fp16.as_str(), true)), "{new:?}");
        assert!(new.iter().all(|&(e, _)| e != base), "{new:?}");
    }
}
#[test]
fn mul1_f16_cuda() {
    let forms = ["k4", "k5", "k6"].map(|k| format!("trellis_{k}_mul1_f16"));
    let g_big = linear(&[Dim::bounded(Rows, 4096)], 2048, 2048);
    let picked = picked_trellis([8, 2, 256, 256], true, true, 0);
    let plat = sm120("cuda sm_120", 48, 273e9);
    for fname in &forms {
        let (k2, _) = parse_form_half(fname).unwrap();
        let dev = pinned(&plat, Compute::Bf16, fname);
        let fixed = |g, rows| cuda_texts(&low(g, rows, &dev));
        for (rows, want) in [(1, "dtr_m1f1"), (8, "dtr_m1f1"), (16, "dtr_m1f2")] {
            let got = fixed(&g_big, rows);
            assert!(
                got.iter().any(|(_, e, _)| *e == want),
                "{fname} {rows}: {got:?}"
            );
        }
        let got = fixed(&g_big, 2048);
        let (_, _, text) = got
            .iter()
            .find(|(_, e, _)| e.starts_with("dtr_pre_m1f_16"))
            .unwrap();
        let k2_def = format!("#define PRE_ONLY_K2 {k2}");
        assert!(
            text.contains(FORCE_FP16) && text.contains(&k2_def),
            "{fname}"
        );
        let want_ptr = match k2 {
            10 => "ptr_k5_gen",
            12 => "ptr_k6_gen",
            _ => "ptr_k2_gen",
        };
        let ptr_entries = fixed(&picked, 4);
        assert!(
            ptr_entries.iter().any(|(_, e, _)| *e == want_ptr),
            "{fname}: expected {want_ptr}, got {ptr_entries:?}"
        );
    }
    let Some((target, _)) = live_cuda() else {
        return;
    };
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    let mut rng = Noise(0x4D31_F160);
    let (g, tg) = (
        linear(&[Dim::bounded(Rows, 256)], 512, 256),
        turned(&[Dim::bounded(Rows, 256)]),
    );
    for fname in &forms {
        let (k2, _) = parse_form_half(fname).unwrap();
        for side in [1, INPUT_SIDE] {
            let (load, w_f32, weight) =
                make_dense_weight([512, 256], k2, Codebook::Mul1F16, side, || rng.word() as u8);
            for m in [1usize, 4, 8, 13, 37, 130] {
                let xs: Vec<f32> = (0..m * 512).map(|_| rng.draw() * 0.5).collect();
                let cfg = (Compute::Bf16, true, 0.2, 0.99999);
                run_dense_check(&target, &g, (load, &weight, &w_f32), xs, [m, 512, 256], cfg);
            }
        }
    }
    let sign = |n: usize, r: &mut Noise| {
        let vals = (0..n)
            .map(|_| r.draw().signum() * (0.5 + r.draw().abs()))
            .collect();
        Weight::Floats(Tensor::f32(vec![n], vals))
    };
    let turned_cases: &[(u32, Codebook, &[usize])] = &[
        (8, Codebook::Mul1F16, &[4, 37]),
        (10, Codebook::Mul1F16, &[4, 37]),
        (12, Codebook::Mul1F16, &[4, 9, 12, 16, 37]),
        (8, Codebook::Mcg, &[1, 4, 12]),
        (8, Codebook::Pmcgx, &[1, 4, 12]),
        (4, Codebook::Q7x, &[1, 4, 37, 130]),
    ];
    for &(tk2, tbook, ms) in turned_cases {
        let (load, _, weight) =
            make_dense_weight([512, 128], tk2, tbook, INPUT_SIDE, || rng.word() as u8);
        let ws = [sign(512, &mut rng), weight, sign(128, &mut rng)];
        let run_t = |s: &Settings, x: &Tensor| {
            let dev = Device::guess(s)
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().pin("w", load));
            let mut r = open(low(&tg, x.shape[0] as u64, &dev), s).unwrap();
            for (i, w) in (0u32..).zip(&ws) {
                r.load_weight(i, w).unwrap();
            }
            first_out(&mut *r, std::slice::from_ref(x))
        };
        for &m in ms {
            let x = Tensor::f32(vec![m, 512], (0..m * 512).map(|_| rng.draw()).collect());
            let (got, want) = (run_t(&target, &x), run_t(&native, &x));
            let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let (rel, cos) = (max_abs_diff(&got, &want) / top, cosine_f32(&got, &want));
            let (max_rel, min_cos) = if tbook == Codebook::Q7x && m > 16 {
                (0.05, 0.998)
            } else {
                (4e-3, 0.99999)
            };
            assert!(
                rel < max_rel && cos > min_cos,
                "k2={tk2} turned {tbook:?} m={m}: rel={rel} cos={cos}"
            );
        }
    }
    // Dense q7x numerical parity across mma_tile and dtr_kloop.
    for (k4, side) in [(3u32, 1u32), (4, INPUT_SIDE), (5, 1)] {
        let (load, w_f32, weight) =
            make_dense_weight([512, 256], k4, Codebook::Q7x, side, || rng.word() as u8);
        let dev = Device::guess(&target)
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", load));
        for m in [1usize, 4, 12, 37, 130] {
            let pfx = if m <= 16 { "dtr_q7x_" } else { "dtr_pre_gen" };
            let es = entries(&low(&g, m as u64, &dev), |r| r == "trellis_mma");
            assert!(
                es.iter().any(|e| e.starts_with(pfx)),
                "{} m={m}",
                load.name()
            );
            let xs: Vec<f32> = (0..m * 512).map(|_| rng.draw() * 0.5).collect();
            let cfg = (Compute::Bf16, true, 1.5, 0.998);
            run_dense_check(&target, &g, (load, &weight, &w_f32), xs, [m, 512, 256], cfg);
        }
    }
}
#[test]
fn dense_f16_mx8_knob() {
    let cuda = cuda_sm120();
    let plain = linear(&[Dim::bounded(Rows, 128)], 1024, 256);
    let plan_with = |g: &tessera_graph::Graph, rows: u64, pins: Pins, on: bool| {
        let mx8 = [("trellis_mma:mx8_f16", 1), ("trellis_turned:mx8_f16", 1)];
        low(g, rows, &bf16_dev(&cuda, pins, if on { &mx8 } else { &[] }))
    };
    let check_form = |fname: &str, rows: u64, on: bool, mx8: bool, smem: usize| {
        let pins = Pins::default().pin("w", named(fname).unwrap());
        let p = plan_with(&plain, rows, pins, on);
        let tag = format!("{fname} rows={rows} on={on}");
        let prep = if mx8 { "dtr_prep" } else { "dtr_prep_f16" };
        let hit = |(_, e, t): &(_, &str, String)| *e == prep && t.contains(FORCE_FP16) != mx8;
        assert!(cuda_texts(&p).iter().any(hit), "{tag} missed {prep}");
        let is_pre = |s: &&tessera_lower::Step| {
            s.rule == "trellis_mma"
                && matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry.starts_with("dtr_pre_"))
        };
        let pre = p.steps.iter().find(is_pre);
        let pre = pre.unwrap_or_else(|| panic!("{tag} missed dtr_pre_"));
        let Source::Fixed { text, .. } = pre.kernel.source() else {
            unreachable!()
        };
        let got = (
            text[Backend::Cuda].contains(FORCE_FP16),
            pre.kernel.needs().group_bytes,
        );
        assert_eq!(got, (!mx8, smem), "{tag}");
    };
    // Opt-in mx8_f16=1 moves k1p5..k4 pmul1x_f16 and mul1_f16 to MXFP8.
    let (p, m) = ("pmul1x_f16", "mul1_f16");
    let rows_a = &[(64, 20_736), (128, 34_832)][..];
    let rows_b = &[(32, 33_280), (64, 20_736), (128, 34_832)][..];
    for (k, book, on, smems) in [
        ("k1p5", p, false, &[(32, 24_576), (64, 38_912)][..]),
        ("k2", p, false, &[(64, 40_960), (128, 40_960)]),
        ("k6", m, false, &[(64, 28_672), (128, 45_056)]),
        (
            "k1p5",
            p,
            true,
            &[(32, 20_736), (64, 23_552), (128, 40_960)],
        ),
        ("k2", p, true, &[(32, 20_736), (64, 25_600), (128, 43_008)]),
        ("k3", p, true, &[(64, 20_736)]),
        ("k4", p, true, rows_a),
        ("k2p5", p, true, rows_a),
        ("k4p5", p, true, rows_b),
        ("k2", m, true, &[(64, 25_600)]),
        ("k3", m, true, &[(64, 20_736)]),
        ("k4", m, true, rows_a),
        ("k5", m, true, rows_b),
        ("k6", m, true, rows_b),
    ] {
        for &(rows, smem) in smems {
            check_form(&format!("trellis_{k}_{book}"), rows, on, on, smem);
        }
    }
    // Non-split tile=64 stages weights in SMEM.
    let mut sm121 = sm120("cuda sm_121", 48, 273e9);
    sm121.arch = "sm_121".into();
    let check_smem = |plat: &Platform, f: &str, d: [u64; 3], want: &str, bytes| {
        let g = linear(&[Dim::bounded(Rows, 2048)], d[2], d[1]);
        let pins = Pins::default().pin("w", named(f).unwrap());
        let p = low(&g, d[0], &bf16_dev(plat, pins, &[]));
        let pre = p
            .steps
            .iter()
            .find(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want));
        assert_eq!(pre.unwrap().kernel.needs().group_bytes, bytes, "{f} {d:?}");
    };
    let (k3, k4) = ("trellis_k3_mul1", "trellis_k4_mul1");
    check_smem(&cuda, k3, [512, 512, 512], "dtr_pre_gen8_k6_b1", 20_736);
    check_smem(&sm121, k3, [2048, 512, 6144], "dtr_pre_gen12_k6_b1", 26_128);
    check_smem(&sm121, k4, [2048, 512, 6144], "dtr_pre_gen12_k8_b1", 26_128);
    check_smem(&sm121, k3, [64, 4608, 6144], "dtr_pre_gen8_k6_b1s", 20_736);
    check_smem(&sm121, k4, [64, 4608, 6144], "dtr_pre_gen8_k8_b1s", 20_736);
    let d16 = [2048, 4608, 6144];
    check_smem(&sm121, k4, d16, "dtr_pre_gen16_k8_b1", 34_832);
    // Fused RmsNorm + paired rotated matmuls also switch to MXFP8 dtr_prep_fused.
    let rms_mm = rms_pair();
    let rot = named("trellis_k1p5_pmul1x_f16_rot").unwrap();
    let fused_pins = Pins::default().pin("w", rot).pin("w2", rot);
    for (on, want) in [(false, "dtr_prep_fused_f16"), (true, "dtr_prep_fused")] {
        let texts = cuda_texts(&plan_with(&rms_mm, 48, fused_pins.clone(), on));
        assert!(
            texts
                .iter()
                .any(|(_, e, t)| *e == want && t.contains(FORCE_FP16) != on)
        );
    }
    let Some((target, platform)) = live_cuda() else {
        return;
    };
    if platform.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(0x40A8_F160);
    let cases: &[(u32, Codebook, &[usize])] = &[
        (3, Codebook::Pmul1xF16, &[32, 37]),
        (4, Codebook::Pmul1xF16, &[32, 37]),
        (5, Codebook::Pmul1xF16, &[32, 37, 128]),
        (6, Codebook::Pmul1xF16, &[32, 37, 128]),
        (8, Codebook::Pmul1xF16, &[32, 37, 128]),
        (9, Codebook::Pmul1xF16, &[32, 37, 64, 128, 137]),
        (4, Codebook::Mul1F16, &[32, 64]),
        (6, Codebook::Mul1F16, &[32, 64, 128]),
        (8, Codebook::Mul1F16, &[32, 64, 128]),
        (10, Codebook::Mul1F16, &[32, 64, 137]),
        (12, Codebook::Mul1F16, &[32, 64, 128, 137]),
    ];
    let run_live = |plan, w: &Weight, x: &Tensor, tag, want: &[f32]| {
        let mut runner = open(plan, &target).unwrap();
        runner.load_weight(0, w).unwrap();
        assert_close(
            tag,
            &first_out(&mut *runner, std::slice::from_ref(x)),
            want,
            (2.0, 0.995),
        );
    };
    let wide_plain = linear(&[Dim::bounded(Rows, 256)], 1024, OUT as u64);
    for &(k2, book, ms) in cases {
        let (load, w_f32, weight) =
            make_dense_weight([1024, OUT], k2, book, 1, || rng.word() as u8);
        let dev = bf16_dev(
            &platform,
            Pins::default().pin("w", load),
            &[("trellis_mma:mx8_f16", 1)],
        );
        for &m in ms {
            let x_data: Vec<f32> = (0..m * 1024).map(|_| rng.draw() * 0.5).collect();
            let want = ref_matmul(&x_data, &w_f32, [m, 1024, OUT]);
            let plan = low(&wide_plain, m as u64, &dev);
            assert!(
                cuda_texts(&plan)
                    .iter()
                    .any(|(_, e, t)| *e == "dtr_prep" && !t.contains(FORCE_FP16)),
                "live k2={k2} {book:?} m={m}"
            );
            run_live(
                plan,
                &weight,
                &Tensor::f32(vec![m, 1024], x_data),
                load.name(),
                &want,
            );
        }
    }
    let nt8 = linear(&[Dim::bounded(Rows, 512)], 512, OUT as u64);
    let x_data: Vec<f32> = (0..512 * 512).map(|_| rng.draw() * 0.5).collect();
    let x = Tensor::f32(vec![512, 512], x_data.clone());
    for (k2, want_e) in [(6u32, "dtr_pre_gen8_k6_b1"), (8, "dtr_pre_gen8_k8_b1")] {
        let (load, w_f32, w) =
            make_dense_weight([512, OUT], k2, Codebook::Mul1, INPUT_SIDE, || {
                rng.word() as u8
            });
        let dev = bf16_dev(
            &platform,
            Pins::default().pin("w", load),
            &[("trellis_mma:prefill_tile", 64)],
        );
        let plan = low(&nt8, 512, &dev);
        assert!(plan.steps.iter().any(|s| {
            matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want_e)
                && s.kernel.needs().group_bytes == 20_736
        }));
        run_live(
            plan,
            &w,
            &x,
            load.name(),
            &ref_matmul(&x_data, &w_f32, [512, 512, OUT]),
        );
    }
}
