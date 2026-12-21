//! CPU lowering and ABI verification for `cuda_mxfp8_decode` and `cuda_mxfp8_decode_narrow`.

mod common;

use common::{
    Epi, act_in, assert_close, avoids, cuda_gb10, gpu_out, lin_graph, prefix_def, rand_tensor,
    with_knobs,
};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Platform, Settings, Shape, lower};
use tessera_rule_cases::testing::{
    cuda::cuda_settings, cuda::cuda_sized, cuda::ref_out, cuda::step_entry, cuda::step_text, names,
};
use tessera_testkit::Noise;

fn mxfp8_dev(gb10: &Platform, bf16: bool, form: &str) -> Device {
    let f = if bf16 { BF16_FORM } else { F32_FORM };
    let p = Pins::default().pin("w", named(form).unwrap());
    Device::default()
        .on(gb10.clone())
        .pinned(p.activations(f).outputs(f))
}

fn linear_graph(n: u64, k: u64, bf16: bool, epi: Epi) -> Graph {
    lin_graph(2048, n, k, if bf16 { DType::Bf16 } else { DType::F32 }, epi)
}

fn run_plan(dev: &Device, m: u64, n: u64, k: u64, bf16: bool, epi: Epi) -> tessera_lower::Plan {
    lower(&linear_graph(n, k, bf16, epi), 0, &[(Rows, m)], dev).unwrap()
}
fn plain(d: &Device, m: u64, n: u64, k: u64, b: bool) -> tessera_lower::Plan {
    run_plan(d, m, n, k, b, Epi::Plain)
}
fn kname(p: &tessera_lower::Plan) -> &'static str {
    p.steps[0].kernel.name()
}

#[test]
fn mxfp8_decode_wins_gb10() {
    let gb10 = cuda_gb10("sm_121a");
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));
    let wide = [
        [1, 24576, 512],
        [2, 2048, 8192],
        [3, 2048, 8192],
        [4, 2048, 8192],
        [4, 8192, 2048],
        [4, 8192, 8192],
        [4, 65536, 8192],
    ];
    let narrow = [
        [2, 256, 8192],
        [3, 256, 8192],
        [4, 256, 8192],
        [4, 256, 4096],
        [4, 256, 2048],
        [4, 128, 8192],
    ];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16, "mxfp8");
        let d120 = mxfp8_dev(&sm120, bf16, "mxfp8");
        for [n, k] in [
            [2048, 8192],
            [8192, 2048],
            [8192, 8192],
            [7168, 3584],
            [18432, 1536],
        ] {
            assert!(kname(&plain(&dev, 1, n, k, bf16)) == "fast_gemv_mxfp8");
            assert!(kname(&plain(&d120, 1, n, k, bf16)) == "fast_gemv_mxfp8");
        }
        let s = &plain(&d120, 1, 24576, 512, bf16).steps[0];
        assert_eq!(
            (s.kernel.name(), step_entry(s)),
            ("cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m1")
        );
        for [m, n, k] in wide {
            let p = plain(&dev, m, n, k, bf16);
            let (s, l) = (&p.steps[0], p.steps[0].kernel.launches(&p.steps[0]));
            let ok = (p.steps.len(), s.kernel.name(), l.len(), l[0].args.len());
            assert_eq!(ok, (1, "cuda_mxfp8_decode", 1, 7));
            assert!(step_entry(s) == format!("cuda_mxfp8_dec_wide_m{m}"));
            let want_s = Some(Shape::grid((n as usize / 4, 1), 128));
            assert_eq!(s.kernel.shape(), want_s);
        }
        for [m, n, k] in narrow {
            let p = plain(&dev, m, n, k, bf16);
            let (w, s) = (if k >= 4096 { 8 } else { 4 }, &p.steps[0]);
            assert!(p.steps.len() == 1 && s.kernel.name() == "cuda_mxfp8_decode_narrow");
            assert!(step_entry(s) == format!("cuda_mxfp8_dec_nar{w}_m{m}"));
            assert_eq!(s.kernel.shape(), Some(Shape::grid((n as usize, 1), w * 32)));
        }
    }
    for bf16 in [true, false] {
        let d = mxfp8_dev(&gb10, bf16, "mxfp8");
        let p2 = run_plan(&d, 2, 7168, 3584, bf16, Epi::Add);
        assert_eq!((p2.steps.len(), kname(&p2)), (1, "cuda_mxfp8_decode"));
        assert_eq!(
            step_text(&p2.steps[0]).contains("#define MXD_MID_BF16 1"),
            bf16
        );
        let p1 = run_plan(&d, 1, 7168, 3584, bf16, Epi::Add);
        assert!(kname(&p1) == "fast_gemv_mxfp8" && avoids(&p1, "lanes_mxfp8"));
    }
}

#[test]
fn mxfp8_decode_keeps_rules() {
    let dev = mxfp8_dev(&cuda_gb10("sm_121a"), false, "mxfp8");
    let nm = |p: &tessera_lower::Plan| p.steps[0].kernel.name();
    let rf = |d: &Device, m, n, k, e| run_plan(d, m, n, k, false, e);
    let no_d = |p: &tessera_lower::Plan| avoids(p, "cuda_mxfp8_decode");
    assert_eq!(
        nm(&rf(&dev, 1, 64, 8192, Epi::Plain)),
        "cuda_gemv_mxfp8_narrow"
    );
    assert!(no_d(&rf(&dev, 1, 256, 8192, Epi::Plain)));
    assert_eq!(
        nm(&rf(&dev, 1, 8192, 8192, Epi::Relu2)),
        "fast_gemv_mxfp8_relu2"
    );
    assert!(no_d(&rf(&dev, 256, 2048, 8192, Epi::Plain)));
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));
    let (mut dk1, mut dk4, mut dn) = (mxfp8_dev(&sm120, false, "mxfp8"), dev.clone(), dev.clone());
    dk1.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    dk4.knobs.parse("fast_mm_mxfp8_sk:splits=4").unwrap();
    dn.knobs.parse("mxfp8_narrow:max_narrow_n=64").unwrap();
    assert_eq!(nm(&rf(&dk1, 1, 2048, 8192, Epi::Plain)), "fast_gemv_mxfp8");
    assert!(no_d(&rf(&dk4, 4, 2048, 8192, Epi::Plain)));
    // M=1 narrow opt-out uses decode and Add->Rms stays fused.
    assert_eq!(nm(&rf(&dn, 1, 256, 512, Epi::Plain)), "cuda_mxfp8_decode");
    let p_rms = rf(&dev, 1, 1024, 3584, Epi::AddRms);
    assert_eq!(nm(&p_rms), "fast_gemv_mxfp8");
    assert!(names(&p_rms).iter().any(|s| s.contains("add_rms")));
}

#[test]
fn decode_rejects_bf16_mid() {
    let (gb10, mx8) = (cuda_gb10("sm_121a"), named("mxfp8").unwrap());
    let pin = |a, o| Pins::default().pin("w", mx8).activations(a).outputs(o);
    let base = Device::default().on(gb10);
    for (n, rule) in [
        (2048u64, "cuda_mxfp8_decode"),
        (256, "cuda_mxfp8_decode_narrow"),
    ] {
        let mk = |a, o| base.clone().pinned(pin(a, o)).favoring(rule);
        let p_mid = run_plan(&mk(BF16_FORM, F32_FORM), 2, n, 8192, true, Epi::Relu2);
        assert!(p_mid.steps.len() > 1, "n={n} got {:?}", names(&p_mid));
        let p_add = run_plan(&mk(BF16_FORM, F32_FORM), 2, n, 8192, true, Epi::Add);
        assert_eq!((p_add.steps.len(), p_add.steps[0].kernel.name()), (1, rule));
        assert!(step_text(&p_add.steps[0]).contains("#define MXD_MID_BF16 1"));
        let p_f32 = run_plan(&mk(F32_FORM, BF16_FORM), 2, n, 8192, false, Epi::Relu2);
        assert_eq!((p_f32.steps.len(), p_f32.steps[0].kernel.name()), (1, rule));
    }
}

type Case = (usize, usize, usize, u8);

fn dec_entry(m: usize, kind: u8) -> String {
    let k = ["wide", "nar4", "nar8"][usize::from(kind)];
    format!("cuda_mxfp8_dec_{k}_m{m}")
}

fn cuda_run_case(
    (s, bf16): (&Settings, bool),
    c: Case,
    w: &Tensor,
    x: &[f32],
    r: Option<&[f32]>,
    (form, extra): (&str, &[&str]),
) -> Vec<f32> {
    let ((rows, n, k, kind), mx8) = (c, named(form).unwrap());
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let entry = dec_entry(rows, kind);
    let rule = ["cuda_mxfp8_decode", "cuda_mxfp8_decode_narrow"][usize::from(kind != 0)];
    let pins = Pins::default().pin("w", mx8).activations(act).outputs(act);
    let mut dev = Device::guess(s).pinned(pins).favoring(rule);
    let kvs: &[&str] = match kind {
        0 => &["narrow_max_n=0", "narrow8_max_n=0"],
        2 => &["narrow8_max_n=512", "narrow8_min_k=4096"],
        _ => &["narrow_max_n=512", "narrow_min_k=2048", "narrow8_max_n=0"],
    };
    dev = with_knobs(dev, "cuda_mxfp8_decode", &["max_rows=4"]);
    dev = with_knobs(dev, "cuda_mxfp8_decode", kvs);
    dev = with_knobs(dev, "cuda_mxfp8_decode", extra);
    let epi = if r.is_some() { Epi::Add } else { Epi::Plain };
    let plan = run_plan(&dev, rows as u64, n as u64, k as u64, bf16, epi);
    let tag = ["mxfp8_", "mxfp8p_"][usize::from(form == "mxfp8p")];
    let want = entry.replacen("mxfp8_", tag, 1);
    assert_eq!(
        (plan.steps.len(), step_entry(&plan.steps[0])),
        (1, want.as_str())
    );
    assert_eq!(
        step_text(&plan.steps[0]).contains("#define W_I8 1"),
        form == "mxint8"
    );
    if let Some(ev) = extra.iter().find_map(|kv| kv.strip_prefix("evict=")) {
        let got_ev = prefix_def(step_text(&plan.steps[0]), "MXD_EVICT");
        assert_eq!(got_ev.as_deref(), Some(ev));
    }
    let mut ins = vec![act_in(vec![rows, k], x, bf16)];
    if let Some(rv) = r {
        ins.push(act_in(vec![rows, n], rv, bf16));
    }
    gpu_out(plan, s, &[w], &ins)
}

#[test]
fn mxfp8_decode_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    let cases = [
        1usize, 1024, 2048, 0, 0, 1, 1024, 256, 0, 0, 1, 1024, 512, 0, 0, 1, 1024, 768, 0, 0, 1,
        1025, 768, 0, 0, 1, 1024, 1536, 0, 0, 1, 7168, 3584, 0, 0, 2, 7168, 3584, 0, 1, 2, 1024,
        1280, 0, 0, 4, 1024, 1280, 0, 0, 3, 1024, 2048, 0, 0, 4, 1024, 2048, 0, 0, 2, 256, 2304, 1,
        0, 3, 256, 2048, 1, 0, 4, 256, 2048, 1, 0, 2, 256, 4096, 2, 0, 3, 256, 4096, 2, 0, 4, 256,
        4352, 2, 0, 2, 1024, 1536, 0, 1, 1, 1025, 576, 0, 0, 2, 1025, 608, 0, 0, 4, 1025, 896, 0,
        1,
    ];
    let tail_i8 = [
        1usize, 1025, 576, 0, 0, 2, 1025, 608, 0, 0, 4, 1025, 896, 0, 1, 2, 256, 2080, 1, 0,
    ];
    for (wf, list) in [("mxfp8", &cases[..]), ("mxint8", &tail_i8[..])] {
        let form = named(wf).unwrap();
        for bf16 in [false, true] {
            let act = if bf16 { BF16_FORM } else { F32_FORM };
            for v in list.chunks(5) {
                let (c, add) = ((v[0], v[1], v[2], v[3] as u8), v[4] != 0);
                let (rows, n, k, kind) = c;
                let mut rng = Noise(9000 + (rows + n + k + usize::from(add)) as u64);
                let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, form);
                let x_r: Vec<_> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
                let r_r = add.then(|| (0..rows * n).map(|_| rng.draw() * 0.5).collect::<Vec<_>>());
                let mut ins = vec![Tensor::f32(vec![rows, k], act.roundtrip(&x_r))];
                if let Some(rv) = &r_r {
                    ins.push(Tensor::f32(vec![rows, n], act.roundtrip(rv)));
                }
                let g = linear_graph(
                    n as u64,
                    k as u64,
                    false,
                    if add { Epi::Add } else { Epi::Plain },
                );
                let exp = ref_out(&g, std::slice::from_ref(&w_t), &ins);
                let got = cuda_run_case((&s, bf16), c, &w_t, &x_r, r_r.as_deref(), (wf, &[]));
                let (tol, tag) = (
                    if bf16 { 0.2 } else { 1e-3 },
                    format!("{wf} {} {add} {bf16}", dec_entry(rows, kind)),
                );
                // Planar layout produces matching values (lane grouping differs).
                if wf == "mxfp8" && k.is_multiple_of(256) {
                    let planar =
                        cuda_run_case((&s, bf16), c, &w_t, &x_r, r_r.as_deref(), ("mxfp8p", &[]));
                    assert_close(&exp, &planar, 0.9999, tol, &format!("{tag} planar"));
                }
                assert_close(&exp, &got, 0.9999, tol, &tag);
            }
        }
    }
}

#[test]
fn mxfp8p_sm120_defaults() {
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));
    let ev = |p: &tessera_lower::Plan| prefix_def(step_text(&p.steps[0]), "MXD_EVICT");
    let kn = |d: &Device, m, n, k, b| kname(&plain(d, m, n, k, b));
    let (dec, nar, gemv) = (
        "cuda_mxfp8_decode",
        "cuda_mxfp8_decode_narrow",
        "fast_gemv_mxfp8",
    );
    for bf16 in [false, true] {
        let d = mxfp8_dev(&sm120, bf16, "mxfp8p");
        for k in [512u64, 1024, 2048, 4096, 8192] {
            let p = plain(&d, 1, 2048, k, bf16);
            let s = &p.steps[0];
            assert_eq!(
                (p.steps.len(), s.kernel.name(), step_entry(s)),
                (1, dec, "cuda_mxfp8p_dec_wide_m1"),
                "k={k} bf16={bf16}"
            );
            assert_eq!(ev(&p).as_deref(), Some("2"));
        }
        for m in 2..=4u64 {
            let (p, pn) = (
                plain(&d, m, 8192, 2048, bf16),
                plain(&d, m, 256, 8192, bf16),
            );
            let (w, n) = (step_entry(&p.steps[0]), step_entry(&pn.steps[0]));
            assert_eq!(
                (kname(&p), w),
                (dec, format!("cuda_mxfp8p_dec_wide_m{m}").as_str())
            );
            assert!(kname(&pn) == nar && n.starts_with("cuda_mxfp8p_dec_nar"));
            assert_eq!(
                (ev(&p).as_deref(), ev(&pn).as_deref()),
                (Some("2"), Some("2"))
            );
        }
    }
    let d = mxfp8_dev(&sm120, true, "mxfp8p");
    let kd = |kv: &[&str]| with_knobs(d.clone(), dec, kv);
    assert_eq!(kn(&d, 3, 8192, 2048, true), dec);
    assert_ne!(kn(&kd(&["max_rows=2"]), 3, 8192, 2048, true), dec);
    let rep = tessera_lower::explain(
        &linear_graph(2048, 2048, true, Epi::Plain),
        0,
        &[(Rows, 1)],
        &d,
    )
    .unwrap();
    for (nm, val) in [("max_rows", 4usize), ("evict", 2usize)] {
        let hit = rep.knobs.iter().any(|k| {
            k.chosen && k.kernel == dec && k.name == nm && k.value == Some(val) && k.from != "unset"
        });
        assert!(hit, "explain missing {nm}={val}: {:?}", rep.knobs);
    }
    for (kv, want) in [("evict=1", "1"), ("evict=0", "0")] {
        assert_eq!(
            ev(&plain(&kd(&[kv]), 1, 2048, 2048, true)).as_deref(),
            Some(want)
        );
    }
    assert_eq!(
        kn(&with_knobs(d, gemv, &["warps=8"]), 1, 2048, 2048, true),
        gemv
    );
    for arch in ["sm_121", "sm_121a"] {
        for b in [false, true] {
            assert_eq!(
                kn(&mxfp8_dev(&cuda_gb10(arch), b, "mxfp8p"), 1, 2048, 2048, b),
                gemv
            );
        }
    }
    let dn = mxfp8_dev(&sm120, true, "mxfp8");
    for k in [1024u64, 2048, 4096, 8192] {
        assert_eq!(kn(&dn, 1, 2048, k, true), gemv);
    }
    for m in [3u64, 4] {
        assert_ne!(kn(&dn, m, 2048, 2048, true), dec);
    }
}

fn planar_decode_parity_slice(s: &Settings, bf16: bool, evict: u64) {
    let (ev, mx8) = (format!("evict={evict}"), named("mxfp8p").unwrap());
    let (act, tol) = if bf16 {
        (BF16_FORM, 0.2)
    } else {
        (F32_FORM, 1e-3)
    };
    let specs: [(u8, usize, &[&str]); 3] = [
        (0, 128, &[]),
        (1, 256, &["narrow_min_k=256"]),
        (2, 256, &["narrow_min_k=256", "narrow8_min_k=256"]),
    ];
    for (kind, n, base_extra) in specs {
        let extra: Vec<_> = base_extra.iter().copied().chain([ev.as_str()]).collect();
        for m in (1 + usize::from(kind != 0))..=4 {
            for k in [256usize, 512, 768, 1024, 2048, 3584] {
                let mut rng = Noise(7000 + (m * 1000 + k + evict as usize * 7) as u64);
                let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
                let x_r: Vec<_> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
                let g = linear_graph(n as u64, k as u64, false, Epi::Plain);
                let x_t = [Tensor::f32(vec![m, k], act.roundtrip(&x_r))];
                let exp = ref_out(&g, std::slice::from_ref(&w_t), &x_t);
                let c = (m, n, k, kind);
                let got = cuda_run_case((s, bf16), c, &w_t, &x_r, None, ("mxfp8p", &extra));
                let tag = format!("k{kind} m={m} k={k} b={bf16} e={evict}");
                assert_close(&exp, &got, 0.9999, tol, &tag);
            }
        }
    }
}
macro_rules! dec_parity {
    ($($name:ident: $b:expr, $e:expr;)*) => {$(
        #[test]
        fn $name() {
            if let Some(s) = cuda_settings() { planar_decode_parity_slice(&s, $b, $e); }
        }
    )*};
}
dec_parity!(
    mxfp8p_decode_parity_f32_ev0: false, 0;
    mxfp8p_decode_parity_f32_ev1: false, 1;
    mxfp8p_decode_parity_f32_ev2: false, 2;
    mxfp8p_decode_parity_bf16_ev0: true, 0;
    mxfp8p_decode_parity_bf16_ev1: true, 1;
    mxfp8p_decode_parity_bf16_ev2: true, 2;
);

#[test]
fn decode_knobs() {
    let base = mxfp8_dev(&cuda_gb10("sm_121a"), true, "mxfp8");
    let run = |m, n, k, fav, kvs: &[&str]| {
        let mut d = with_knobs(base.clone(), "cuda_mxfp8_decode", kvs);
        if fav {
            d = d.favoring("cuda_mxfp8_decode");
        }
        run_plan(&d, m, n, k, true, Epi::Plain)
    };
    let hdr = |p: &tessera_lower::Plan| step_text(&p.steps[0]).split("// High").next().unwrap();
    let p0 = run(1, 2048, 8192, true, &[]);
    assert!(!hdr(&p0).contains("MXD_EVICT") && !hdr(&p0).contains("MXD_WIDE_"));
    let mut keys = Vec::new();
    let (w1, w2) = ("wide_m1_min_blocks=12", "wide_mn_min_blocks=7");
    let k_ev = ["evict=0", w1];
    let k_w8 = ["wide_warps=8", w1];
    let k_ww2 = ["wide_warps=8", w2];
    for (m, n, k, kvs, ds) in [
        (1, 2048, 8192, &k_ev[..], "EVICT 0,WIDE_M1_BLK 12"),
        (1, 2048, 8192, &k_w8, "WIDE_WARPS 8,WIDE_M1_BLK 6"),
        (2, 2048, 8192, &[w2], "WIDE_MN_BLK 7"),
        (2, 2048, 8192, &k_ww2, "WIDE_MN_BLK 3"),
        (2, 256, 2048, &["nar4_min_blocks=8"], "NAR4_BLK 8"),
        (2, 256, 8192, &["nar8_min_blocks=4"], "NAR8_BLK 4"),
    ] {
        let p = run(m, n, k, m == 1, kvs);
        for d in ds.split(',') {
            assert!(hdr(&p).contains(&format!("#define MXD_{d}")));
        }
        keys.push((p.steps[0].kernel.load_key(), p.steps[0].kernel.shape()));
    }
    assert_ne!(p0.steps[0].kernel.load_key(), keys[0].0);
    assert_eq!(keys[1].1, Some(Shape::grid((256, 1), 256)));
    for (k, kv) in [(8192, "narrow_max_n=0"), (2048, "narrow_min_k=8192")] {
        let p = run(2, 256, k, true, &[kv]);
        assert_eq!(p.steps[0].kernel.name(), "cuda_mxfp8_decode");
    }
    let sm120 = mxfp8_dev(&cuda_gb10("sm_120"), true, "mxfp8");
    for (m, n, k, want) in [
        (2, 256, 8192, "cuda_mxfp8_dec_nar8_m2"),
        (2, 8192, 2048, "cuda_mxfp8_dec_wide_m2"),
        (3, 256, 8192, "tessera_mm_mxfp8_r8_sk"),
        (3, 8192, 2048, "tessera_mm_mxfp8_r8"),
        (4, 256, 8192, "tessera_mm_mxfp8_r8_sk"),
        (4, 8192, 2048, "tessera_mm_mxfp8_r8"),
    ] {
        let p = run_plan(&sm120, m, n, k, true, Epi::Plain);
        assert_eq!(step_entry(&p.steps[0]), want);
    }
    let sm120_m4 = with_knobs(sm120, "cuda_mxfp8_decode", &["max_rows=4"]);
    assert_eq!(
        step_entry(&run_plan(&sm120_m4, 4, 8192, 2048, true, Epi::Plain).steps[0]),
        "cuda_mxfp8_dec_wide_m4"
    );
    let sm121 = mxfp8_dev(&cuda_gb10("sm_121"), true, "mxfp8");
    for (m, n, k, want) in [
        (3, 4096, 2048, "cuda_mxfp8_dec_wide_m3"),
        (3, 4096, 5120, "cuda_mxfp8_dec_nar4_m3"),
        (3, 4096, 6144, "cuda_mxfp8_dec_nar8_m3"),
        (4, 4096, 5120, "cuda_mxfp8_dec_nar4_m4"),
        (4, 4096, 6144, "cuda_mxfp8_dec_nar8_m4"),
    ] {
        let p = run_plan(&sm121, m, n, k, true, Epi::Plain);
        assert_eq!(step_entry(&p.steps[0]), want);
        assert!(hdr(&p).contains("#define MXD_EVICT 1"));
    }
    let mxi8 = mxfp8_dev(&cuda_gb10("sm_121"), true, "mxint8");
    let p_sg = run_plan(&mxi8, 3, 2560, 4096, true, Epi::SiluMul);
    assert!(p_sg.steps.len() == 1 && step_entry(&p_sg.steps[0]) == "cuda_mxfp8_dec_nar4_m3");
    assert!(hdr(&p_sg).contains("#define MXD_MID_BF16 1"));
    assert!(hdr(&p_sg).contains("#define MXD_ACT_BF16 1"));
    let g = linear_graph(2048, 8192, true, Epi::Plain);
    let rep = tessera_lower::explain(&g, 0, &[(Rows, 1)], &base).unwrap();
    assert!(rep.knobs.iter().any(|k| k.kernel == "cuda_mxfp8_decode"));
}

#[test]
fn mxfp8_decode_scale_finite() {
    let (mx8, wv, xv) = (named("mxfp8").unwrap(), 2f32.powi(-96), 2f32.powi(125));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(mx8.roundtrip(&[wv; 32])[0], wv);
    assert_eq!(mx8.roundtrip(&[1.0; 32])[0], 1.0);
    assert_eq!(named("mxint8").unwrap().roundtrip(&[1.0; 32])[0], 1.0);
    let Some(s) = cuda_settings() else { return };
    for c in [
        (1, 1024, 2048, 0u8),
        (2, 1024, 2048, 0),
        (2, 256, 2048, 1),
        (2, 256, 4096, 2),
    ] {
        let (rows, n, k, kind) = c;
        let e = dec_entry(rows, kind);
        let (mut wr, mut xr) = (vec![0.0; n * k], vec![0.0; rows * k]);
        wr[0] = wv;
        (0..rows).for_each(|r| xr[r * k] = xv);
        let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&wr));
        for bf16 in [false, true] {
            let got = cuda_run_case((&s, bf16), c, &w_t, &xr, None, ("mxfp8", &[]));
            (0..rows).for_each(|r| assert_eq!(got[r * n], 2f32.powi(29), "{e} bf16={bf16}"));
        }
    }
    // BF16 intermediate rounds dot before residual add (exact cancellation).
    let (n, k, eps) = (1024, 512, 2.0f32.powi(-9));
    let (mut wr, mut xr, mut rr) = (vec![0.0; n * k], vec![0.0; 2 * k], vec![0.0; 2 * n]);
    (wr[0], wr[32], xr[0], xr[32], rr[0]) = (1.0, eps, 1.0, 1.0, -1.0);
    let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&wr));
    let run = |b| cuda_run_case((&s, b), (2, n, k, 0), &w_t, &xr, Some(&rr), ("mxfp8", &[]))[0];
    assert_eq!((run(true), run(false)), (0.0, eps));
    // Ascending tail FMA keeps [-A,0,A,A] finite.
    let (a, c_tail) = (2.0f32.powi(127), (1, 1024, 768, 0u8));
    for wf in ["mxfp8", "mxint8"] {
        let (mut wr, mut xr) = (vec![0.0; 1024 * 768], vec![0.0; 768]);
        wr[..768].fill(1.0);
        xr[512..516].copy_from_slice(&[-a, 0.0, a, a]);
        let w_t = Tensor::f32(vec![1024, 768], named(wf).unwrap().roundtrip(&wr));
        for bf16 in [false, true] {
            let got = cuda_run_case((&s, bf16), c_tail, &w_t, &xr, None, (wf, &[]));
            assert_eq!(got[0], a, "{wf} bf16={bf16}");
        }
    }
}

#[test]
fn decode_k32_tail_lowering() {
    let gb10 = cuda_gb10("sm_121a");
    for name in ["mxfp8", "mxint8"] {
        let form = named(name).unwrap();
        let pins = Pins::default()
            .pin("w", form)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let dev = Device::default().on(gb10.clone()).pinned(pins);
        for (m, n, k) in [(1u64, 7168u64, 576u64), (2, 7168, 608), (4, 7168, 896)] {
            let p = run_plan(
                &dev.clone().favoring("cuda_mxfp8_decode"),
                m,
                n,
                k,
                true,
                Epi::Plain,
            );
            assert_eq!(p.steps.len(), 1);
            assert_eq!(p.steps[0].kernel.name(), "cuda_mxfp8_decode");
            assert_eq!(step_entry(&p.steps[0]), format!("cuda_mxfp8_dec_wide_m{m}"));
            assert!(!step_text(&p.steps[0]).contains("#define MXD_NO_T256"));
            assert_eq!(
                step_text(&p.steps[0]).contains("#define W_I8 1"),
                name == "mxint8"
            );
        }
    }
}
