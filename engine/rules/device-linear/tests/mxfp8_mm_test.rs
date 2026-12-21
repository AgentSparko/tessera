//! Lowering and CUDA parity tests for small-batch MXFP8 matmul.
mod common;
use common::{
    cases, cuda_bf16, cuda_platform, device_run, draw, find_multi, fixed_meta, floats_weight,
    multi_graph, parity, same, tuned, with_rms_x,
};
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Op, Port, Role, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Arg, Compute, Device, Pins, Plan, Platform, Settings, Site, Source, lower};
use tessera_rule_cases::testing::cuda::cuda_plat;
use tessera_testkit::graphs::{linear, push_node, with_bf16_x, with_epi};
use tessera_testkit::{Noise, cosine_f32, x_pair, x_pair_of};
const R8: &str = "tessera_mm_mxfp8_r8";
const R8_SK: &str = "tessera_mm_mxfp8_r8_sk";
const R16: &str = "tessera_mm_mxfp8_r16";
const R16_SK: &str = "tessera_mm_mxfp8_r16_sk";
const R32: &str = "tessera_mm_mxfp8_r32";
const R64: &str = "tessera_mm_mxfp8_r64_dbuf";
const R64_MX8: &str = "tessera_mm_mxfp8_r64_mx8";
const R64_MX8_SK: &str = "tessera_mm_mxfp8_r64_mx8_sk";
const K256: &str = "tessera_mm_mxfp8_r64_mx8_k256";
const K256_SK: &str = "tessera_mm_mxfp8_r64_mx8_k256_sk";
const MX8: &str = "tessera_mm_mxfp8_mx8";
const MX8_SK: &str = "tessera_mm_mxfp8_mx8_sk";
const GEMV: &str = "tessera_gemv_mxfp8";
const PREP: &str = "tessera_mm_mxfp8_prep";
const R8_SK_WIDE: &str = "tessera_mm_mxfp8_r8_sk:wide";
const R16_SK_WIDE: &str = "tessera_mm_mxfp8_r16_sk:wide";
fn mxfp8_graph(rows: &[Dim], k: u64, n: u64, mode: u8, x_bf16: bool) -> Graph {
    let g = linear(rows, k, n);
    with_epi(if x_bf16 { with_bf16_x(g) } else { g }, mode)
}
/// The sigmoid gate with an RMS-normed gate input.
fn rms_gate_graph(rows: &[Dim], k: u64, n: u64) -> Graph {
    let mut g = linear(rows, k, n);
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let port = g.entries[0].inputs.len() as u32;
    let row = |s| Op::Row(Row(vec![s]));
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let rhs = push_node(&mut g, Op::Input { entry: 0, port }, vec![], ty.clone());
    let rms = push_node(&mut g, row(Stage::Rms { eps: 1e-6 }), vec![rhs], ty.clone());
    let act = push_node(&mut g, row(Stage::Act(Act::Sigmoid)), vec![mat], ty.clone());
    g.entries[0].outputs[0].node = push_node(&mut g, row(Stage::Mul), vec![act, rms], ty);
    g
}
fn mx_pins(y_bf16: bool) -> Pins {
    let p = Pins::all(named("mxfp8").unwrap());
    if y_bf16 {
        p.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM)
    } else {
        p
    }
}
fn mx_dev(plat: &Platform, y_bf16: bool) -> Device {
    Device::default().on(plat.clone()).pinned(mx_pins(y_bf16))
}
/// `m`, `n`, `k`, mode, BF16 x and BF16 y.
type Shape = (u64, u64, u64, u8, bool, bool);
/// Cosine against `g` on fresh mxfp8 weights and inputs.
fn mx_cos(set: &Settings, plan: Plan, g: &Graph, s: Shape, rng: &mut Noise) -> f32 {
    let (m, n, k, mode, x_bf16, y_bf16) = s;
    let ins = epi_ins(m, n, k, mode, x_bf16, rng);
    let (form, shape) = (named("mxfp8").unwrap(), vec![n as usize, k as usize]);
    let w = floats_weight(form, shape, 0.5, rng);
    parity(set, plan, g, &[w], &ins, y_bf16).0
}
/// The activation, then the epilogue input `mode` reads.
fn epi_ins(m: u64, n: u64, k: u64, mode: u8, xb: bool, rng: &mut Noise) -> Vec<(Tensor, Tensor)> {
    let mut ins = vec![x_pair(m as usize, k as usize, xb, rng)];
    let rhs = if mode == 2 {
        vec![n as usize]
    } else {
        vec![m as usize, n as usize]
    };
    if mode != 0 {
        ins.push(same(rhs, 0.5, rng));
    }
    ins
}
#[test]
fn mxfp8_small_batch_smem() {
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let mut cuda = cuda_plat("sm_121", 48, 273e9, 0);
    cuda.row.as_mut().unwrap().mxfp8_tile = None;
    let dev = Device::default().on(cuda).pinned(Pins::all(form));
    let (sm, sm256) = (2 * 16 * 140 * 4, 2 * 16 * 72 * 4);
    for (k, n, m, want, smem) in cases![
        (1024, 4096, 8, R8, sm); (2048, 576, 8, R8_SK, sm + 16); (1024, 4096, 16, R16, sm);
        (2048, 576, 16, R16_SK, sm + 16); (768, 4096, 8, R8, sm256);
        (768, 256, 8, R8_SK, sm256 + 16)
    ] {
        let p = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let k = &p.steps[0].kernel;
        assert_eq!((k.source().entry(), k.needs().group_bytes), (want, smem));
    }
    let dev_i8 = dev.clone().pinned(Pins::all(named("mxint8").unwrap()));
    for (n, want, smem) in [
        (2048u64, "tessera_mm_mxfp8_r8_m2", sm256),
        (768, "tessera_mm_mxfp8_r8_m2_sk", sm256 + 16),
    ] {
        let g = multi_graph(&rows, 768, &[n, n], None, false);
        let p = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
        let pi = lower(&g, 0, &[(Rows, 8)], &dev_i8).unwrap();
        let (st, si) = (find_multi(&p).unwrap(), find_multi(&pi).unwrap());
        let (k, ki) = (&st.kernel, &si.kernel);
        assert_eq!((k.source().entry(), k.needs().group_bytes), (want, smem));
        assert!(k.load_key() != ki.load_key() && fixed_meta(si).1.contains("W_I8 1"));
    }
}
#[test]
fn cuda_mxfp8_mm_parity() {
    let Some((settings, platform)) = cuda_platform().filter(|(_, p)| p.fp16_tile().is_some())
    else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut rng = Noise(0xC0DA_8F08);
    let has_mx8 = platform.mxfp8_tile().is_some();
    let r64 = format!("tessera_mm_mxfp8_r64{}", if has_mx8 { "_dbuf" } else { "" });
    let (r64_sk, r64_sk_wide) = (format!("{r64}_sk"), format!("{r64}_sk:wide"));
    let (r64, r64_sk, r64_sk_wide) = (r64.as_str(), r64_sk.as_str(), r64_sk_wide.as_str());
    for (k, n, m, mode, x_bf16, y_bf16, want_spec) in cases![
        (1024, 4096, 5, 0, false, false, R8); (1024, 4096, 8, 1, true, true, R8);
        (1024, 4096, 8, 3, true, false, R8); (2048, 576, 4, 0, false, false, R8_SK);
        (1024, 4096, 13, 0, false, false, R16); (1024, 4096, 16, 1, true, true, R16);
        (2048, 576, 11, 0, true, true, R16_SK); (6144, 576, 4, 0, true, true, R8_SK);
        (256, 2048, 1, 0, false, false, GEMV); (768, 2048, 1, 0, false, false, GEMV);
        (2304, 3072, 1, 0, true, false, GEMV); (2304, 3072, 1, 0, false, true, GEMV);
        (256, 2048, 4, 0, false, false, R8); (2304, 512, 4, 0, false, false, R8_SK);
        (2304, 3072, 8, 1, true, true, R8); (2304, 512, 12, 0, true, true, R16_SK);
        (2304, 3072, 24, 0, false, false, R32); (4608, 64, 48, 0, true, false, r64_sk);
        (768, 10240, 48, 0, true, true, r64); (768, 10240, 37, 1, false, false, r64);
        (2304, 10256, 32, 0, false, false, R32); (2304, 3072, 129, 0, false, false, PREP);
        (768, 512, 129, 0, true, true, PREP); (2304, 3072, 8, 0, true, false, R8_SK_WIDE);
        (3072, 2304, 16, 0, true, false, R16_SK_WIDE);
        (2304, 3072, 32, 0, true, false, r64_sk_wide);
        (4608, 64, 48, 0, true, false, R16_SK_WIDE); (4608, 64, 32, 0, true, true, R16_SK_WIDE);
        (4608, 64, 37, 1, false, false, R16_SK_WIDE)
    ] {
        if !has_mx8 && want_spec == PREP {
            continue;
        }
        let (want_entry, wide) = match want_spec.strip_suffix(":wide") {
            Some(e) => (e, true),
            None => (want_spec, false),
        };
        let base_g = mxfp8_graph(&rows, k, n, mode, false);
        let g = mxfp8_graph(&rows, k, n, mode, x_bf16);
        let fallback = !has_mx8 && want_entry.starts_with("tessera_mm_mxfp8_r64");
        let rule = match (want_entry, wide, fallback) {
            (GEMV, ..) => "fast_gemv",
            (PREP, ..) => "fast_mm_mx8",
            (_, true, true) => "fast_mm_mxfp8_wide_fallback",
            (_, true, false) => "fast_mm_mxfp8_wide",
            (_, false, true) => "fast_mm_r64_fallback",
            (_, false, false) => "fast_mm",
        };
        let dev = mx_dev(&platform, y_bf16).favoring(rule);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let tag = format!("mxfp8 {m}x{n}x{k} mode={mode} x_bf16={x_bf16} y_bf16={y_bf16}");
        assert_eq!(plan.steps[0].kernel.source().entry(), want_entry, "{tag}");
        let s = (m, n, k, mode, x_bf16, y_bf16);
        let cos = mx_cos(&settings, plan, &base_g, s, &mut rng);
        assert!(cos >= 0.995, "{tag}: cos={cos}");
    }
}
#[test]
fn cuda_w8a16_bf16_range() {
    let Some((settings, platform)) = cuda_bf16() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").unwrap();
    let mut rng = Noise(0xA16);
    let (m, n, k) = (8u64, 512u64, 512u64);
    let w = floats_weight(form, vec![n as usize, k as usize], 0.5, &mut rng);
    // Isolated 1e-10 row catches FP16 underflow, +-1e5 catch FP16 overflow.
    let mut xv = draw((m * k) as usize, 0.5, &mut rng);
    xv[2 * k as usize..3 * k as usize].fill(0.0);
    (xv[0], xv[k as usize + 17], xv[2 * k as usize + 3]) = (1e5, -1e5, 1e-10);
    let base_g = mxfp8_graph(&rows, k, n, 0, false);
    let w8a16 = "fast_mm_mxfp8:w8a16_rows=32";
    let mk_dev = |rule| tuned(mx_dev(&platform, false).favoring(rule), &[w8a16]);
    let dev = mk_dev("fast_mm");
    for x_bf16 in [true, false] {
        let g = mxfp8_graph(&rows, k, n, 0, x_bf16);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(fixed_meta(&plan.steps[0]).1.contains("MM_MX_W8A16"));
        let (xr, xg) = x_pair_of(vec![m as usize, k as usize], xv.clone(), x_bf16);
        let want = run(&base_g, std::slice::from_ref(&w.0), 0, &[xr]).unwrap();
        let got = device_run(&settings, plan, &[&w.1], &[&xg]);
        let (gv, wv) = (got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(gv.iter().all(|v| v.is_finite()) && cosine_f32(gv, wv) >= 0.99999);
        for r in 0..3 {
            let (s, e) = (r * n as usize, (r + 1) * n as usize);
            assert!(cosine_f32(&gv[s..e], &wv[s..e]) >= 0.9999);
            if r == 2 {
                let mx = wv[s..e].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let err = gv[s..e]
                    .iter()
                    .zip(&wv[s..e])
                    .fold(0.0f32, |a, (&x, &y)| a.max((x - y).abs()));
                assert!(mx > 0.0 && err <= 1e-2 * mx, "tiny row err={err} mx={mx}");
            }
        }
    }
    for (sm, sn, sk, want) in [
        (16u64, 128u64, 768u64, "tessera_mm_mxfp8_r16_sk"),
        (32, 128, 768, "tessera_mm_mxfp8_r32_sk"),
    ] {
        let bg = mxfp8_graph(&rows, sk, sn, 0, false);
        let plan = lower(&mxfp8_graph(&rows, sk, sn, 0, true), 0, &[(Rows, sm)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), want);
        assert!(fixed_meta(&plan.steps[0]).1.contains("MM_MX_W8A16"));
        assert!(mx_cos(&settings, plan, &bg, (sm, sn, sk, 0, true, false), &mut rng) >= 0.9999);
    }
    let mg = multi_graph(&rows, 768, &[768, 768], None, false);
    let mplan = lower(&mg, 0, &[(Rows, 8)], &mk_dev("fast_mm_multi")).unwrap();
    let ms = find_multi(&mplan).unwrap();
    assert_eq!(ms.kernel.source().entry(), "tessera_mm_mxfp8_r8_m2_sk");
    assert!(fixed_meta(ms).1.contains("MM_MX_W8A16"));
    let ws = [(); 2].map(|_| floats_weight(form, vec![768, 768], 0.5, &mut rng));
    let ins = [same(vec![8, 768], 0.5, &mut rng)];
    let (cos, _) = parity(&settings, mplan, &mg, &ws, &ins, false);
    assert!(cos >= 0.9999);
}
#[test]
fn cuda_mxfp8_mx8_k2304() {
    let Some((settings, platform)) = cuda_bf16() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let form = named("mxfp8").unwrap();
    let mut rng = Noise(0x2304_8F08);
    // Blackwell MXFP8 split-K (ks=3) & odd-M X_MXFP8 path with K=2304.
    if platform.arch.starts_with("sm_12") {
        for (m, n, k, use_x_mx8) in [(129u64, 2048u64, 2304u64, false), (129, 3072, 2304, true)] {
            let mut g = linear(&rows, k, n);
            let mut pins = Pins::all(form);
            if use_x_mx8 {
                g = with_rms_x(g, 1e-6);
                pins = pins.site(Site::Norm, form);
            }
            let dev = Device::default().on(platform.clone()).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let mx8 = names.iter().any(|n| n.starts_with("fast_mm_mxfp8_mx8"));
            assert!(mx8, "expected mx8 kernel, got {names:?}");
            let cos = mx_cos(&settings, plan, &g, (m, n, k, 0, false, false), &mut rng);
            assert!(cos >= 0.995, "{m}x{n}x{k} x_mx8={use_x_mx8}: cos={cos}");
        }
        // Vectorized mx8 epilogue parity (direct and split-K reduce).
        const RED: &str = "tessera_mm_reduce_mx8";
        for (m, n, k, mode, y_bf16, o_mx8, want_epi) in cases![
            (1024u64, 1024u64, 2304u64, 1u8, true, false, MX8);
            (1024, 1024, 2304, 2, true, false, MX8); (1024, 1024, 2304, 3, false, false, MX8);
            (1024, 1024, 2304, 9, true, true, MX8);
            (129, 512, 2304, 9, true, true, RED)
        ] {
            let g = if o_mx8 {
                assert_eq!(mode, 9, "rms_gate_graph builds a sigmoid gate");
                rms_gate_graph(&rows, k, n)
            } else {
                mxfp8_graph(&rows, k, n, mode, false)
            };
            let mut pins = mx_pins(y_bf16);
            if o_mx8 {
                pins = pins.site(Site::Norm, form);
            }
            let dev = Device::default()
                .on(platform.clone())
                .pinned(pins)
                .favoring("fast_mm_mx8");
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let epi_step = (plan.steps.iter())
                .find(|s| s.kernel.source().entry() == want_epi)
                .expect(want_epi);
            if o_mx8 {
                let Source::Fixed { text, .. } = epi_step.kernel.source() else {
                    unreachable!();
                };
                let o_mx8 = text.0.iter().any(|src| src.contains("#define O_MXFP8"));
                assert!(o_mx8, "expected O_MXFP8 define in {want_epi}");
            }
            let ls = epi_step.kernel.launches(epi_step);
            let mode_arg = Arg::value(&(mode as u32));
            assert!(ls[0].args.contains(&mode_arg), "mode={mode} {want_epi}");
            let s = (m, n, k, mode, false, y_bf16);
            let cos = mx_cos(&settings, plan, &g, s, &mut rng);
            assert!(cos >= 0.995, "{m}x{n}x{k} mode={mode} y_bf16={y_bf16}");
        }
        // Native 64x64 k=2304 direct and wide split-K parity.
        const R64_R: &str = "fast_mm_mx8_r64";
        const R64_W: &str = "fast_mm_mx8_r64_wide";
        for &(m, n, k, mode, x_bf16, y_bf16, rule, want_entry) in &[
            (32u64, 3072u64, 2304u64, 0u8, false, false, R64_R, K256),
            (48, 3072, 2304, 0, true, false, R64_W, K256_SK),
            (37, 2048, 2304, 1, false, true, R64_R, K256),
            (48, 512, 2304, 9, true, true, R64_W, K256_SK),
            (32, 2560, 3072, 0, false, false, R64_W, K256_SK),
        ] {
            let base_g = mxfp8_graph(&rows, k, n, mode, false);
            let g = mxfp8_graph(&rows, k, n, mode, x_bf16);
            let dev = mx_dev(&platform, y_bf16)
                .with_compute(Compute::Bf16)
                .favoring(rule);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let hit = (plan.steps.iter()).any(|s| s.kernel.source().entry() == want_entry);
            assert!(hit, "{want_entry} {m}x{n}x{k} {rule}: {names:?}");
            let s = (m, n, k, mode, x_bf16, y_bf16);
            let cos = mx_cos(&settings, plan, &base_g, s, &mut rng);
            assert!(cos >= 0.995, "{m}x{n}x{k} {mode} x={x_bf16} y={y_bf16}");
        }
    }
}
#[test]
fn cuda_mxfp8_multi_k2304() {
    let rows = [Dim::bounded(Rows, 64)];
    let (m, n, k) = (8u64, 512u64, 2304u64);
    let g = multi_graph(&rows, k, &[n; 3], None, false);
    let form = named("mxfp8").unwrap();
    let mut cuda = cuda_plat("sm_120", 170, 1792e9, 0);
    cuda.row.as_mut().unwrap().mxfp8_tile = None;
    for y_bf16 in [false, true] {
        let dev = mx_dev(&cuda, y_bf16);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = find_multi(&plan).unwrap();
        assert_eq!(step.kernel.source().entry(), "tessera_mm_mxfp8_r8_m3_sk");
        assert!(!plan.steps.iter().any(|s| s.kernel.name() == "narrow"));
    }
    let Some((settings, platform)) = cuda_platform().filter(|(_, p)| p.fp16_tile().is_some())
    else {
        return;
    };
    let k256_m3_sk = "tessera_mm_mxfp8_r64_mx8_k256_m3_sk";
    let wide_case = (32, Some("fast_mm_multi_mx8_wide"), Some(k256_m3_sk));
    let live_cases: &[(u64, Option<&str>, Option<&str>)] = if platform.arch.starts_with("sm_12") {
        &[(m, None, None), wide_case]
    } else {
        &[(m, None, None)]
    };
    let mut rng = Noise(0x2304_335B);
    let weights: Vec<_> = (0..3)
        .map(|_| floats_weight(form, vec![n as usize, k as usize], 0.5, &mut rng))
        .collect();
    for &(cm, favor, want_entry) in live_cases {
        for y_bf16 in [false, true] {
            let mut live_dev = mx_dev(&platform, y_bf16);
            if let Some(rule) = favor {
                live_dev = live_dev.with_compute(Compute::Bf16).favoring(rule);
            }
            let live_plan = lower(&g, 0, &[(Rows, cm)], &live_dev).unwrap();
            let multi_step = find_multi(&live_plan).unwrap();
            assert!(!y_bf16 || !live_plan.steps.iter().any(|s| s.kernel.name() == "narrow"));
            if let Some(exp) = want_entry {
                assert_eq!(multi_step.kernel.source().entry(), exp);
            }
            let ins = [same(vec![cm as usize, k as usize], 0.5, &mut rng)];
            let (cos, _) = parity(&settings, live_plan, &g, &weights, &ins, y_bf16);
            assert!(cos >= 0.995, "multi m={cm} y_bf16={y_bf16}: cos={cos}");
        }
    }
}
#[test]
fn mxfp8_wide_sm_split() {
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let spark = cuda_plat("sm_121", 48, 273e9, 99 * 1024);
    let rtx5090 = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let pick = |dev: &Device, g: &Graph, m: u64| -> (String, usize) {
        let plan = lower(g, 0, &[(Rows, m)], dev).expect("lowers");
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() != "fast_mm_mxfp8_prep")
            .expect("matmul step");
        let grid = match step.kernel.shape() {
            Some(tessera_lower::Shape::Grid { across, down, .. }) => across * down,
            _ => 0,
        };
        (step.kernel.source().entry().to_string(), grid)
    };
    let prefill_rows = [Dim::bounded(Rows, 2048)];
    for (rows, m, n, k, spark_want, wide_want) in [
        (&rows, 8, 3072, 2304, (R8, 192), (R8_SK, 576)),
        (&rows, 8, 2304, 3072, (R8, 144), (R8_SK, 576)),
        (&rows, 8, 1024, 2304, (R8_SK, 192), (R8_SK, 576)),
        (&rows, 16, 3072, 2304, (R16, 192), (R16_SK, 576)),
        (&rows, 16, 2304, 3072, (R16, 144), (R16_SK, 576)),
        (&rows, 32, 3072, 2304, (K256, 48), (K256_SK, 144)),
        (&rows, 32, 201024, 2304, (K256, 3141), (K256, 3141)),
        (&rows, 48, 65536, 8192, (R64_MX8, 1024), (R64_MX8, 1024)),
        (&rows, 64, 65536, 8192, (R64_MX8, 1024), (R64_MX8, 1024)),
        (&rows, 64, 8192, 8192, (R64_MX8, 128), (R64_MX8, 128)),
        (&rows, 32, 2560, 3072, (R64_MX8, 40), (K256_SK, 160)),
        (&rows, 32, 2048, 3072, (R64_MX8, 32), (R64_MX8_SK, 192)),
        (&rows, 32, 3072, 2048, (R64_MX8, 48), (R64_MX8_SK, 192)),
        (&rows, 48, 64, 4608, (R16_SK, 108), (R16_SK, 108)),
        (&prefill_rows, 2048, 384, 2304, (MX8, 48), (MX8_SK, 144)),
    ] {
        for (plat, want, tag) in [
            (&spark, spark_want, "spark"),
            (&rtx5090, wide_want, "rtx5090"),
        ] {
            let dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::all(form))
                .with_compute(Compute::Bf16);
            let (entry, grid) = pick(&dev, &linear(rows, k, n), m);
            assert_eq!((entry.as_str(), grid), want, "{tag} m={m} n={n} k={k}");
        }
    }
    let mut bf16_pins = Pins::all(form);
    (bf16_pins.activations, bf16_pins.outputs) = (BF16_FORM, BF16_FORM);
    let spark_bf16 = Device::default()
        .on(spark.clone())
        .pinned(bf16_pins)
        .with_compute(Compute::Bf16);
    for (m, n, k, want) in [
        (16, 65536, 8192, R16),
        (24, 65536, 8192, R64_MX8),
        (32, 65536, 8192, R64_MX8),
        (32, 32768, 8192, R64_MX8),
    ] {
        let (entry, _) = pick(&spark_bf16, &with_bf16_x(linear(&rows, k, n)), m);
        assert_eq!(entry, want, "spark bf16 m={m} n={n}");
    }
    let g = with_epi(linear(&rows, 256, 16_384), 8);
    let dev = Device::default().on(rtx5090).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 48)], &dev.favoring("fast_mm")).unwrap();
    let mm = plan.steps.iter().find(|s| s.kernel.source().entry() == R64);
    let r64 = mm.expect("r64 step");
    assert!(r64.reads.len() < 4, "r64 has no bias pointer");
}
#[test]
fn mxfp8_multi_siblings() {
    let rows = [Dim::bounded(Rows, 64)];
    let (m, k) = (8u64, 2304u64);
    let form = named("mxfp8").expect("mxfp8 form");
    let cuda = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let dev = Device::default().on(cuda.clone()).pinned(Pins::all(form));
    let dev_mx8 = Device::default()
        .on(cuda.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16)
        .favoring("fast_mm_multi_mx8");
    let build = |k, ns: &[u64], early, silu| multi_graph(&rows, k, ns, early, silu);
    // Four siblings fuse the two closest preceding projections.
    let g4 = build(k, &[256, 512, 640, 1024], None, false);
    let p4 = lower(&g4, 0, &[(Rows, m)], &dev).unwrap();
    let s4 = find_multi(&p4).unwrap();
    assert_eq!(s4.kernel.sizes(), vec![8, 512 + 640 + 1024, 2304]);
    // Pre-quantized mx8 multi picks the two closest siblings.
    let g4_mx8 = build(2560, &[256, 512, 640, 1024], None, false);
    let p4_mx8 = lower(&g4_mx8, 0, &[(Rows, 16)], &dev_mx8).expect("lowers mx8 4 siblings");
    let names: Vec<_> = p4_mx8.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"fast_mm_mxfp8_prep"), "{names:?}");
    let s4_mx8 = find_multi(&p4_mx8).expect("mx8-4");
    assert_eq!(s4_mx8.kernel.sizes(), vec![16, 512 + 640 + 1024, 2560]);
    let m3 = "tessera_mm_mxfp8_r64_mx8_m3";
    assert_eq!(s4_mx8.kernel.source().entry(), m3);
    // Odd chunk splits select k256 multi and static smem.
    assert_eq!(s4_mx8.kernel.needs().group_bytes, 0);
    assert_eq!(s4_mx8.kernel.needs().dynamic_shared, 50_688);
    for &(mk, ns, want_entry, want_static) in &[
        (2304u64, &[256u64, 512, 640, 1024][..], "m3", 0usize),
        (2560, &[768, 768], "m2_sk", 16),
    ] {
        let gm = build(mk, ns, None, false);
        let pm = lower(&gm, 0, &[(Rows, 16)], &dev_mx8).expect("lowers mx8 k256 multi");
        let sm = find_multi(&pm).unwrap();
        let want_entry = format!("tessera_mm_mxfp8_r64_mx8_k256_{want_entry}");
        assert_eq!(sm.kernel.source().entry(), want_entry);
        assert_eq!(sm.kernel.needs().group_bytes, want_static);
        assert_eq!(sm.kernel.needs().dynamic_shared, 35_328);
    }
    let early = build(k, &[1024, 768, 1280], Some(1), false);
    let pe = lower(&early, 0, &[(Rows, m)], &dev).unwrap();
    let pe_multi = find_multi(&pe).unwrap();
    assert_eq!(pe_multi.kernel.sizes(), vec![8, 1024 + 1280, 2304]);
    let fused = build(k, &[1024, 1280], None, true);
    assert!(find_multi(&lower(&fused, 0, &[(Rows, m)], &dev).unwrap()).is_none());
}

fn check_planar(
    ctx: &(Settings, Platform),
    g: &Graph,
    (m, yb, bf, rule): (u64, bool, u8, Option<&str>),
    ws: &[&Tensor],
    x: &Tensor,
) {
    if (m > 32 || bf > 0) && ctx.1.mxfp8_tile().is_none() {
        return;
    }
    let go = |nm| {
        let mut p = Pins::all(named(nm).unwrap());
        if bf == 2 {
            p = p.site(Site::Norm, named("mxfp8").unwrap());
        }
        if yb {
            p = p.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let d = Device::default().on(ctx.1.clone()).pinned(p);
        let d = if bf > 0 {
            d.with_compute(Compute::Bf16)
        } else {
            d
        };
        let d = rule.map_or(d.clone(), |r| d.favoring(r));
        let plan = lower(g, 0, &[(Rows, m)], &d).unwrap();
        let st = find_multi(&plan).unwrap_or_else(|| {
            plan.steps
                .iter()
                .find(|s| s.kernel.name() != "fast_mm_mxfp8_prep")
                .unwrap()
        });
        let e = st.kernel.source().entry().to_string();
        let mut r = tessera_run::open(plan, &ctx.0).unwrap();
        ws.iter()
            .enumerate()
            .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
        (e, r.run(&[x.view()]).unwrap())
    };
    let ((we, want), (e, got)) = (go("mxfp8"), go("mxfp8p"));
    assert_eq!(e, we.replace("mxfp8_", "mxfp8p_"), "m={m}");
    got.iter()
        .zip(&want)
        .for_each(|(a, b)| assert_eq!(a.bytes(), b.bytes(), "m={m} {e}"));
}

#[test]
fn planar_mm_bits() {
    let rows = [Dim::bounded(Rows, 2048)];
    let (sp, rx) = (
        cuda_plat("sm_121", 48, 273e9, 99 * 1024),
        cuda_plat("sm_120", 170, 1792e9, 99 * 1024),
    );
    for (p, m, n, k, rule, sfx) in cases![
        (&sp, 40u64, 5120u64, 8192u64, None, "r64_mx8");
        (&sp, 40, 32768, 1280, None, "r64_mx8_k256");
        (&sp, 24, 8192, 1280, None, "r64_mx8_k256");
        (&sp, 33, 272, 256, Some("fast_mm_mx8_r64"), "r64_mx8_k256");
        (&rx, 32, 2048, 3072, None, "r64_mx8_sk");
        (&rx, 32, 2560, 3072, None, "r64_mx8_k256_sk");
        (&rx, 33, 272, 1024, Some("fast_mm_mx8_r64_wide"), "r64_mx8_k256_sk");
        (&rx, 32, 256, 1280, Some("fast_mm_mx8_r64_wide"), "r64_mx8_k256_sk");
        (&rx, 40, 2560, 5120, Some("fast_mm_mx8_r64_wide"), "r64_mx8_k256_sk");
        (&sp, 129, 2048, 2048, Some("fast_mm_mx8"), "mx8");
        (&rx, 129, 512, 2048, Some("fast_mm_mx8"), "mx8_sk")
    ] {
        let mut d = Device::default()
            .on(p.clone())
            .pinned(Pins::all(named("mxfp8p").unwrap()));
        d = d.with_compute(Compute::Bf16);
        if let Some(r) = rule {
            d = d.favoring(r);
        }
        let pl = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &d).unwrap();
        let st = pl
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("fast_mm_mxfp8_mx8"));
        assert_eq!(
            st.unwrap().kernel.source().entry(),
            format!("tessera_mm_mxfp8p_{sfx}")
        );
    }
    let Some(ctx) = cuda_platform() else { return };
    let mut rng = Noise(0x0BAD_F8F8);
    for (k, n, m, xb, yb, bf, rule) in cases![
        (2048, 4096, 2, false, false, 0u8, "fast_mm"); (8192, 256, 2, true, true, 0, "fast_mm");
        (2048, 4096, 13, false, false, 0, "fast_mm"); (2048, 576, 11, true, true, 0, "fast_mm");
        (2048, 3072, 24, false, false, 0, "fast_mm"); (4096, 2048, 8, true, false, 0, "fast_mm_mxfp8_wide");
        (2048, 2048, 48, true, true, 0, "fast_mm"); (8192, 256, 40, false, false, 0, "fast_mm");
        (8192, 5120, 40, true, true, 1, "fast_mm_mx8_r64");
        (1280, 512, 24, true, true, 1, "fast_mm_mx8_r64");
        (256, 272, 33, false, false, 1, "fast_mm_mx8_r64");
        (768, 272, 48, true, false, 1, "fast_mm_mx8_r64");
        (1280, 256, 32, true, true, 1, "fast_mm_mx8_r64");
        (1280, 256, 32, true, true, 1, "fast_mm_mx8_r64_wide");
        (1024, 272, 33, true, true, 1, "fast_mm_mx8_r64_wide");
        (3072, 272, 48, false, true, 1, "fast_mm_mx8_r64_wide");
        (3072, 2048, 32, false, false, 1, "fast_mm_mx8_r64_wide");
        (3072, 2560, 32, true, false, 1, "fast_mm_mx8_r64_wide"); (5120, 2560, 40, true, true, 1, "fast_mm_mx8_r64_wide");
        (2048, 2048, 129, true, true, 1, "fast_mm_mx8");
        (2048, 512, 129, false, false, 1, "fast_mm_mx8");
        (2048, 2048, 129, false, false, 2, "fast_mm_mx8")
    ] {
        let (ms, ns, ks) = (m as usize, n as usize, k as usize);
        let g = linear(&rows, k, n);
        let g = match (bf == 2, xb) {
            (true, _) => with_rms_x(g, 1e-6),
            (_, true) => with_bf16_x(g),
            _ => g,
        };
        let x = x_pair_of(vec![ms, ks], draw(ms * ks, 0.5, &mut rng), xb && bf != 2).1;
        let w = Tensor::f32(vec![ns, ks], draw(ns * ks, 0.5, &mut rng));
        check_planar(&ctx, &g, (m, yb, bf, Some(rule)), &[&w], &x);
    }
}

#[test]
fn planar_multi_bits() {
    let Some(ctx) = cuda_platform() else { return };
    let (mr, mut rng) = ([Dim::bounded(Rows, 64)], Noise(0x0BAD_3333));
    for (m, n, k) in cases![(2, 2048, 2048); (8, 512, 4096); (16, 1024, 2048); (40, 512, 2048)] {
        let (ms, ns, ks) = (m as usize, n as usize, k as usize);
        let g = multi_graph(&mr, k, &[n; 3], None, false);
        let ws = [0, 1, 2].map(|_| Tensor::f32(vec![ns, ks], draw(ns * ks, 0.5, &mut rng)));
        let x = Tensor::f32(vec![ms, ks], draw(ms * ks, 0.5, &mut rng));
        check_planar(&ctx, &g, (m, false, 0, None), &[&ws[0], &ws[1], &ws[2]], &x);
    }
}
