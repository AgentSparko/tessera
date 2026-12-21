//! Lowering and CUDA parity tests for fast_gemv_mxfp8 tunable decode knobs.
mod common;
use common::{cases, cuda_bf16, cuda_platform as live_cuda, device_run};
use common::{fixed_meta, packed_weight, parity, tuned};
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Plan, Platform, Settings, Shape, Weight, lower};
use tessera_rule_cases::testing::cuda::cuda_plat;
use tessera_run::overrides::{Overrides, Pending, entry as override_entry};
use tessera_testkit::graphs::{linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, max_abs_diff, x_pair, x_pair_of};
fn mxfp8_dev(p: Platform) -> Device {
    let pin = Pins::default().pin("w", named("mxfp8").unwrap());
    Device::default().on(p).pinned(pin)
}
fn cuda_platform() -> Platform {
    let mut p = cuda_plat("sm_121", 48, 273e9, 99 * 1024);
    p.row.as_mut().unwrap().mxfp8_tile = None;
    p.name = "NVIDIA GB10".into();
    p
}
fn gemv_step(g: &Graph, dev: &Device, entry: &str, shape: Option<Shape>) -> String {
    let step = &lower(g, 0, &[(Rows, 1)], dev).unwrap().steps[0];
    let (e, pre) = fixed_meta(step);
    assert_eq!((step.kernel.name(), e), ("fast_gemv_mxfp8", entry));
    assert_eq!(step.kernel.shape(), shape);
    pre.to_owned()
}
#[test]
fn mxfp8_knobs_lower() {
    let mut dev = mxfp8_dev(cuda_platform());
    let g_wide = linear(&[Dim::bounded(Rows, 64)], 2304, 3072);
    let grid = |a, t| Some(Shape::grid((a, 1), t));
    let p_def = gemv_step(&g_wide, &dev, "tessera_gemv_mxfp8", grid(3072 / 8, 256));
    let no_def = |n| !p_def.contains(&format!("GEMV_MXFP8_{n}"));
    assert!(no_def("WARPS") && no_def("PREFETCH") && no_def("UNROLL"));
    assert!(p_def.contains("#define GEMV_MXFP8_LOAD 1"));
    let sp = "warps=4 narrow_max_n=1024 narrow_warps=2 prefetch=0 load_hint=1 unroll=4";
    for s in sp.split(' ').chain(["min_blocks=4"]) {
        dev.knobs.parse(&format!("fast_gemv_mxfp8:{s}")).unwrap();
    }
    let w4 = "tessera_gemv_mxfp8_w4_f32_f32";
    let w2 = "tessera_gemv_mxfp8_w2_f32_f32";
    let pw = gemv_step(&g_wide, &dev, w4, grid(3072 / 4, 128));
    for kv in ["WARPS 4", "PREFETCH 0", "LOAD 1", "UNROLL 4", "BLK 4"] {
        assert!(pw.contains(&format!("#define GEMV_MXFP8_{kv}")));
    }
    let gn = linear(&[Dim::bounded(Rows, 64)], 2304, 384);
    assert!(gemv_step(&gn, &dev, w2, grid(384 / 2, 64)).contains("#define GEMV_MXFP8_WARPS 2"));
    let mut dev8 = mxfp8_dev(cuda_platform());
    dev8.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let p8 = gemv_step(&g_wide, &dev8, "tessera_gemv_mxfp8", grid(3072 / 8, 256));
    assert!(!p8.contains("GEMV_MXFP8_WARPS"));
    let names = |g, r, d| -> Vec<&'static str> {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        p.steps.iter().map(|s| s.kernel.name()).collect()
    };
    let g_kv = linear(&[Dim::bounded(Rows, 64)], 8192, 256);
    assert_eq!(names(&g_kv, 1, &dev8)[0], "fast_gemv_mxfp8");
    let g_pre = linear(&[Dim::bounded(Rows, 2048)], 2304, 3072);
    assert!(!names(&g_pre, 2048, &dev).contains(&"fast_gemv_mxfp8"));
    let mut sm120 = cuda_plat("sm_120", 188, 1792e9, 99 * 1024);
    sm120.row.as_mut().unwrap().mxfp8_tile = None;
    let mut bdev = Device::default().on(sm120).pinned(Pins::all(BF16_FORM));
    let entry = |d: &Device| {
        let p = lower(&g_kv, 0, &[(Rows, 1)], d).unwrap();
        fixed_meta(&p.steps[0]).0.to_owned()
    };
    assert_eq!(entry(&bdev), "tessera_gemv_bf16_narrow");
    bdev.knobs.parse("fast_gemv_bf16:narrow_max_n=64").unwrap();
    assert_eq!(entry(&bdev), "tessera_gemv_bf16");
}
fn plan_of(
    plat: &Platform,
    form: &'static dyn Stored,
    knobs: &[impl AsRef<str>],
    (k, n, m, xb, yb, epi, favor): (u64, u64, u64, bool, bool, bool, bool),
) -> (Graph, Plan) {
    let p = Pins::default().pin("w", form);
    let p = if yb { p.outputs(BF16_FORM) } else { p };
    let d = Device::default().on(plat.clone()).pinned(p);
    let d = tuned(if favor { d.favoring("fast_gemv") } else { d }, knobs);
    let base = linear(&[Dim::bounded(Rows, 64)], k, n);
    let (mut ref_g, mut g) = (base.clone(), if xb { with_bf16_x(base) } else { base });
    if epi {
        let act = |x| with_stage(x, Stage::Act(Act::Silu), None);
        (ref_g, g) = (act(ref_g), act(g));
    }
    (ref_g, lower(&g, 0, &[(Rows, m)], &d).unwrap())
}
#[test]
fn gemv_override_abi_isolation() {
    let plat = cuda_platform();
    let root = tessera_testkit::scratch(&format!("gemv-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let ov: Overrides<String> = Overrides::new(root.clone(), Backend::Cuda);
    let okey = |p: &Plan| override_entry(&p.steps[0].kernel.source()).to_owned();
    let scan = |k: &str| {
        matches!(
            ov.scan(k, false, || "".into()),
            Some(Pending::Compile { .. })
        )
    };
    let mk = |f, ks: &[&str], k, xb, yb| plan_of(&plat, f, ks, (k, 256, 1, xb, yb, false, true)).1;
    let io = cases![(false, false, "f32_f32"); (false, true, "f32_bf16"); (true, false, "bf16_f32"); (true, true, "bf16_bf16")];
    for (fname, legacy, def) in [
        ("mxfp8", "tessera_gemv_mxfp8", "GEMV_MXFP8"),
        ("int4_g32", "tessera_gemv_int4", "GEMV_INT4"),
    ] {
        let form = named(fname).unwrap();
        let (rule, pre) = (format!("fast_gemv_{fname}"), format!("{legacy}_w4"));
        std::fs::write(ov.path(legacy), "// legacy").unwrap();
        std::fs::write(ov.path(&format!("{pre}_f32_f32")), "// w4").unwrap();
        let (w8, w4) = (format!("{rule}:warps=8"), format!("{rule}:warps=4"));
        let k8 = okey(&mk(form, &[&w8], 1024, false, false));
        assert!(k8 == legacy && scan(&k8));
        for (xb, yb, tag) in io {
            let plan = mk(form, &[&w4], 1024, xb, yb);
            let (key, pre_s) = (okey(&plan), fixed_meta(&plan.steps[0]).1);
            assert!(pre_s.contains(&format!("#define {def}_WARPS 4")));
            let ok = key == format!("{pre}_{tag}") && ov.path(&key) != ov.path(legacy);
            assert!(ok && scan(&key) == (!xb && !yb));
        }
    }
    // Non-1024 INT4 launches isolate from legacy k%1024 overrides.
    let int4 = named("int4_g32").unwrap();
    let p0 = ov.path("tessera_gemv_int4");
    let p1 = ov.path("tessera_gemv_int4_w4_f32_f32");
    std::fs::write(ov.path("tessera_gemv_int4_k256_w8_f32_f32"), "// k256").unwrap();
    for (w, (xb, yb, tag)) in io.map(|t| (8u64, t)).into_iter().chain([(4, io[0])]) {
        let sp = format!("fast_gemv_int4_g32:warps={w}");
        let key = okey(&mk(int4, &[&sp], 2560, xb, yb));
        assert_eq!(key, format!("tessera_gemv_int4_k256_w{w}_{tag}"));
        assert!(ov.path(&key) != p0 && ov.path(&key) != p1 && scan(&key) == (w == 8 && !xb && !yb));
    }
    let _ = std::fs::remove_dir_all(&root);
}
fn check_parity(
    (set, plat): (&Settings, &Platform),
    form: &'static dyn Stored,
    knobs: &[impl AsRef<str>],
    (k, n, m, xb, yb): (u64, u64, u64, bool, bool),
    rng: &mut Noise,
) -> (&'static str, String) {
    let (base, plan) = plan_of(
        plat,
        form,
        knobs,
        (k, n, m, xb, yb, false, !knobs.is_empty()),
    );
    let nm = plan.steps[0].kernel.name();
    let ent = match plan.steps[0].kernel.source() {
        tessera_lower::Source::Fixed { entry, .. } => entry.to_owned(),
        _ => String::new(),
    };
    let w = packed_weight(form, vec![n as usize, k as usize], rng);
    let x = x_pair(m as usize, k as usize, xb, rng);
    let (cos, diff) = parity(set, plan, &base, &[w], &[x], yb);
    assert!(
        cos > 0.9995 && diff < 0.1,
        "{nm} {k}x{n} m={m}: {cos} {diff}"
    );
    (nm, ent)
}
#[test]
fn mxfp8_knobs_parity() {
    let Some((set, plat)) = cuda_bf16() else {
        return;
    };
    let (mxfp8, planar, mut rng) = (
        named("mxfp8").unwrap(),
        named("mxfp8p").unwrap(),
        Noise(0x5EED_F808),
    );
    let ks = ["warps", "prefetch", "load_hint", "unroll"];
    for (k, n, xb, yb, w, pf, lh, u) in cases![
        (2304u64, 384u64, false, false, 1u64, 0u64, 1u64, 2u64);
        (2304, 384, true, false, 2, 0, 2, 4); (2304, 1024, true, true, 4, 0, 1, 1);
        (3072, 1024, false, false, 8, 1, 2, 8); (1792, 512, true, false, 16, 0, 0, 4);
        (768, 256, false, true, 1, 1, 1, 8); (256, 128, true, true, 4, 0, 2, 2);
        (1024, 256, false, true, 4, 0, 1, 4); (128, 37, false, false, 4, 1, 2, 4);
        (384, 37, true, false, 1, 0, 1, 2); (896, 37, false, true, 2, 1, 0, 4);
        (2688, 257, true, true, 8, 1, 2, 4); (512, 256, true, false, 8, 1, 0, 4)
    ] {
        let vs = [w, pf, lh, u];
        let sp = [0, 1, 2, 3].map(|i| format!("fast_gemv_mxfp8:{}={}", ks[i], vs[i]));
        let g = check_parity((&set, &plat), mxfp8, &sp, (k, n, 1, xb, yb), &mut rng);
        assert_eq!(g.0, "fast_gemv_mxfp8");
        if k.is_multiple_of(256) {
            let (nm, ent) = check_parity((&set, &plat), planar, &sp, (k, n, 1, xb, yb), &mut rng);
            assert!(nm == "fast_gemv_mxfp8" && ent.starts_with("tessera_gemv_mxfp8p"));
        }
    }
}
#[test]
fn mxfp8p_knobs_parity() {
    let Some((set, plat)) = cuda_bf16() else {
        return;
    };
    let (planar, mut rng) = (named("mxfp8p").unwrap(), Noise(0x504C_414E));
    let run = |(k, xb, yb, epi, pf, lh): (u64, bool, bool, bool, u64, u64), rng: &mut Noise| {
        let kv = |a, v| format!("fast_gemv_mxfp8:{a}={v}");
        let sp = [kv("prefetch", pf), kv("load_hint", lh)];
        let (ref_g, plan) = plan_of(&plat, planar, &sp, (k, 128, 1, xb, yb, epi, true));
        let (ent, pre) = fixed_meta(&plan.steps[0]);
        let has = |a, v| pre.contains(&format!("#define GEMV_MXFP8_{a} {v}"));
        let ok_k = plan.steps[0].kernel.name() == "fast_gemv_mxfp8";
        assert!(ok_k && ent.starts_with("tessera_gemv_mxfp8p"));
        assert!(pre.contains("#define GEMV_PLANAR 1") && has("PREFETCH", pf) && has("LOAD", lh));
        let w = packed_weight(planar, vec![128, k as usize], rng);
        let x = x_pair(1, k as usize, xb, rng);
        let (cos, diff) = parity(&set, plan, &ref_g, &[w], &[x], yb);
        assert!(cos > 0.9995 && diff < 0.1, "{k} {xb} {yb} {epi} {pf} {lh}");
    };
    // mxfp8p align is 256. Odd multiples cover the tail.
    for k in [256u64, 512, 768, 1024, 1280, 1536, 2048] {
        for (bf16, epi) in [(false, false), (false, true), (true, false), (true, true)] {
            for (pf, lh) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] {
                run((k, bf16, bf16, epi, pf, lh), &mut rng);
            }
        }
    }
    run((768, true, false, true, 1, 2), &mut rng);
    run((768, false, true, true, 1, 2), &mut rng);
    // Planar GEMV stays finite at extreme scales.
    let (wv, xv, want) = (2f32.powi(-96), 2f32.powi(125), 2f32.powi(29));
    for col in [0usize, 512] {
        let (mut wr, mut xf) = (vec![0.0f32; 32 * 768], vec![0.0f32; 768]);
        (wr[col], xf[col]) = (wv, xv);
        let wt = Weight::Packed(planar, planar.pack(&wr));
        for xb in [false, true] {
            let sp = (768, 32, 1, xb, false, false, true);
            let (_, plan) = plan_of(&plat, planar, &["fast_gemv_mxfp8:warps=8"], sp);
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8");
            let xi = x_pair_of(vec![1, 768], xf.clone(), xb).1;
            let v = device_run(&set, plan, &[&wt], &[&xi])[0].floats().unwrap()[0];
            assert!(v.is_finite() && (v - want).abs() / want < 1e-5);
        }
    }
}
#[test]
fn int4_warps_parity() {
    let (int4, plat) = (named("int4_g32").unwrap(), cuda_platform());
    let w4 = ["fast_gemv_int4_g32:warps=4"];
    for k in [256u64, 512, 768, 1280] {
        let (_, p) = plan_of(&plat, int4, &w4, (k, 256, 1, false, false, false, true));
        assert_eq!(p.steps[0].kernel.name(), "fast_gemv_int4_g32");
    }
    let Some((set, gpu)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x1474_0A19);
    for (k, w, yb) in cases![
        (1024u64, 1u64, false); (1024, 4, false); (1024, 4, true); (1024, 8, false);
        (1024, 16, false); (256, 8, false); (512, 8, false); (768, 4, true); (1280, 8, false);
        (1536, 8, false); (1792, 4, false)
    ] {
        let sp = [format!("fast_gemv_int4_g32:warps={w}")];
        let (nm, ent) = check_parity((&set, &gpu), int4, &sp, (k, 256, 1, false, yb), &mut rng);
        let io = if yb { "f32_bf16" } else { "f32_f32" };
        let want = match (k.is_multiple_of(1024), w) {
            (false, _) => format!("tessera_gemv_int4_k256_w{w}_{io}"),
            (true, 8) => "tessera_gemv_int4".into(),
            _ => format!("tessera_gemv_int4_w{w}_{io}"),
        };
        assert_eq!((nm, ent.as_str()), ("fast_gemv_int4_g32", want.as_str()));
    }
    // Preserve F32/BF16 range across full chunks and tails.
    let sub_f16 = f32::from_bits(0x3300_0000);
    for (k, xb) in cases![(1024usize, false); (256, false); (1280, true); (2560, false)] {
        let mut w_raw = vec![0x88u8; 32 * (k / 32) * 18];
        for (i, c) in w_raw.as_chunks_mut::<18>().0.iter_mut().enumerate() {
            c[..2].copy_from_slice(&0x3000u16.to_le_bytes());
            if i % (k / 32) == 0 || i % (k / 32) == (k / 32) - 1 {
                c[2] = 0x8C;
            }
        }
        let ref_w = [Tensor::f32(vec![32, k], int4.unpack_all(&w_raw))];
        let ref_g = linear(&[Dim::bounded(Rows, 64)], k as u64, 32);
        for val in [131072.0f32, sub_f16, 1.0e38] {
            let sp = (k as u64, 32, 1, xb, false, false, true);
            let (_, plan) = plan_of(&gpu, int4, &[""; 0], sp);
            let mut xf = vec![0.0f32; k];
            (xf[0], xf[k - 32]) = (val, val);
            let (rx, xi) = x_pair_of(vec![1, k], xf, xb);
            let want = run(&ref_g, &ref_w, 0, &[rx]).unwrap();
            let got = device_run(&set, plan, &[&Weight::Packed(int4, w_raw.clone())], &[&xi]);
            let (gf, wf) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            let fin = gf.iter().all(|v| v.is_finite() && *v != 0.0);
            assert!(fin && max_abs_diff(gf, wf) / wf[0].abs() < 1e-6);
        }
    }
}
#[test]
fn rocmfpx_cuda_parity() {
    let Some((set, plat)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x524F_434D);
    for fname in ["rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let f = named(fname).unwrap();
        for (k, n, m, bf) in cases![
            (1024, 256, 1, false); (512, 256, 1, true); (1024, 256, 4, false);
            (1024, 256, 16, true); (2048, 256, 64, false)
        ] {
            let (nm, _) = check_parity((&set, &plat), f, &[""; 0], (k, n, m, bf, bf), &mut rng);
            assert!(nm.contains(fname), "{fname} m={m}: {nm}");
        }
    }
}
