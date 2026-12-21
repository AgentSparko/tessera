//! Lowering and CUDA parity tests for int8 group matmuls.

use std::slice::from_ref;
use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{DType, Dim, DimName::Rows, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{ActDtype, BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Settings, Source, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::linear, max_abs_diff};

fn graph(k: usize, n: usize, bf16: bool) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 4096)], k as u64, n as u64);
    if bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        for u in &mut g.nodes {
            if matches!(u.op, Op::Input { port: 0, .. }) {
                u.ty.dtype = DType::Bf16;
            }
        }
    }
    g
}

fn served(n: &str, g: usize, r: usize, k: usize) -> bool {
    (r <= 8 && k.is_multiple_of(g)) || (r > 8 && n != "int8_g128" && k.is_multiple_of(g))
}

fn check(set: &Settings, rng: &mut Noise, k: usize, n: usize, name: &str, g: usize, a8: bool) {
    let form = named(name).unwrap();
    let wv: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.05).collect();
    let w = Tensor::f32(vec![n, k], form.roundtrip(&wv));
    let cases: &[(usize, bool)] = if a8 {
        &[
            (24, false),
            (48, true),
            (64, true),
            (130, true),
            (140, false),
        ]
    } else {
        &[
            (1, false),
            (3, true),
            (8, false),
            (12, true),
            (24, false),
            (48, true),
            (64, true),
            (70, false),
            (130, true),
        ]
    };
    for &(r, bf16) in cases {
        let xr: Vec<f32> = (0..r * k).map(|_| rng.draw()).collect();
        let x = Tensor::f32(vec![r, k], BF16_FORM.roundtrip(&xr));
        let want = run(&graph(k, n, false), from_ref(&w), 0, from_ref(&x)).unwrap();
        let mut pins = Pins::default().pin("w", form);
        if a8 {
            pins.act_dtypes.dense = ActDtype::Int8;
        }
        if bf16 {
            pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::guess(set).pinned(pins);
        let plan = lower(&graph(k, n, bf16), 0, &[(Rows, r as u64)], &dev).unwrap();
        let hit = plan.steps.iter().any(|s| s.rule == "cuda_int8_g");
        let ours = served(name, g, r, k);
        let narrow = ours && r <= 8 && n < 16 * dev.platform.units as usize;
        assert!(hit == ours || narrow, "{name} r={r}");
        if a8 {
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "cuda_int8_g_prep_a8")
            );
        }
        let xin = match bf16 {
            true => Tensor::from_bytes(vec![r, k], DType::Bf16, &BF16_FORM.pack(&xr)),
            false => x,
        };
        let mut rr = tessera_run::open(plan, set).unwrap();
        rr.load(0, w.view()).unwrap();
        let got = rr
            .run(&[xin.view()])
            .unwrap()
            .remove(0)
            .view()
            .to_f32()
            .unwrap();
        let ref_v = want[0].floats().unwrap();
        let diff = max_abs_diff(ref_v, &got);
        let limit = if a8 {
            0.12
        } else {
            [2e-3, 0.05][bf16 as usize]
        };
        assert!(diff <= limit, "{name} a8={a8} r={r} diff={diff:.4}");
    }
}

#[test]
fn int8_g_parity() {
    let forms = ["int8_g16", "q8_0", "int8_g64", "int8_g128"];
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 << 10, 99 << 10);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121a".into(), "NVIDIA GB10".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    for (fi, name) in forms.into_iter().enumerate() {
        let pins = Pins::default().pin("w", named(name).unwrap());
        let dev = Device::default().on(plat.clone()).pinned(pins);
        for r in [1u64, 3, 5, 8, 64, 2048] {
            let p = lower(&graph(2048, 512, false), 0, &[(Rows, r)], &dev).unwrap();
            let hit = p.steps.iter().any(|s| s.rule == "cuda_int8_g");
            let ok = served(name, 16 << fi, r as usize, 2048);
            assert_eq!(hit, ok, "{name} r={r}");
        }
    }
    let mut p121 = plat.clone();
    p121.arch = "sm_121".into();
    let q8_dev = |cs: Option<u64>| {
        let pins = Pins::default().pin("w", named("q8_0").unwrap());
        let mut dev = Device::default().on(p121.clone()).pinned(pins);
        if let Some(v) = cs {
            dev.knobs.set("cuda_int8_g:small_stream", v).unwrap();
        }
        dev
    };
    for (k, cs, want) in [
        (2048usize, None, Some("#define I8G_SM_CS 2")),
        (896, None, Some("#define I8G_SM_CS 1")),
        (736, None, None),
        (2048, Some(0), None),
    ] {
        let p = lower(&graph(k, 512, false), 0, &[(Rows, 12)], &q8_dev(cs)).unwrap();
        let step = p.steps.iter().find(|s| s.rule == "cuda_int8_g").unwrap();
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        let src = text.0[Backend::Cuda as usize];
        match want {
            Some(def) => assert!(src.contains(def), "k={k} cs={cs:?}"),
            None => assert!(
                !src.contains("#define I8G_SM_CS 1") && !src.contains("#define I8G_SM_CS 2"),
                "k={k} cs={cs:?}"
            ),
        }
    }
    for (r, n, entry, def) in [
        (
            1u64,
            3072usize,
            "tessera_i8g_mv_r1",
            "#define I8G_MV_STREAM 1",
        ),
        (7, 3072, "tessera_i8g_sm16", "#define I8G_SM_WARPS 2"),
        (7, 7168, "tessera_i8g_sm16", "#define I8G_SM_WARPS 4"),
        (48, 7168, "tessera_i8g_sm48", "#define I8G_SW 8"),
        (64, 7168, "tessera_i8g_sm64", "#define I8G_SM_HALF_X 1"),
        (64, 3072, "tessera_i8g_sm64_sk", "#define I8G_SM_CS 2"),
        (512, 3072, "tessera_i8g_mm", "#define I8G_SW 4"),
    ] {
        let p = lower(&graph(3072, n, false), 0, &[(Rows, r)], &q8_dev(None)).unwrap();
        let step = p.steps.iter().find(|s| s.rule == "cuda_int8_g").unwrap();
        let Source::Fixed {
            entry: got, text, ..
        } = step.kernel.source()
        else {
            panic!("expected fixed source");
        };
        let src = text.0[Backend::Cuda as usize];
        assert_eq!(got, entry, "r={r} n={n}");
        assert!(src.contains(def), "r={r} n={n} missing {def}");
    }
    check_a8_lower(&p121);
    let cuda = |s: &Settings| picked() == Some(Backend::Cuda) && s.gpu() == Some(Backend::Cuda);
    let Some(set) = runs().into_iter().find(cuda) else {
        return;
    };
    let mut rng = Noise(0);
    for (k, n) in [(2048, 3072), (1152, 132)] {
        for (fi, name) in forms.into_iter().enumerate() {
            check(&set, &mut rng, k, n, name, 16 << fi, false);
        }
    }
    check(&set, &mut rng, 736, 704, "q8_0", 32, false);
    check(&set, &mut rng, 2432, 7168, "q8_0", 32, false);
    for (name, g, k, n) in [
        ("q8_0", 32, 2048, 3072),
        ("q8_0", 32, 736, 704),
        ("q8_0", 32, 2432, 7168),
        ("int8_g64", 64, 2048, 3072),
        ("int8_g64", 64, 1152, 132),
    ] {
        check(&set, &mut rng, k, n, name, g, true);
    }
}

fn check_a8_lower(plat: &Platform) {
    let pin = |name: &str| {
        let mut p = Pins::default()
            .pin("w", named(name).unwrap())
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        p.act_dtypes.dense = ActDtype::Int8;
        p
    };
    for (name, r, want) in [
        ("q8_0", 12u64, false),
        ("q8_0", 24, true),
        ("q8_0", 512, true),
        ("int8_g64", 64, true),
        ("int8_g16", 512, false),
        ("int8_g128", 512, false),
    ] {
        let dev = Device::default().on(plat.clone()).pinned(pin(name));
        let p = lower(&graph(2048, 512, true), 0, &[(Rows, r)], &dev).unwrap();
        assert_eq!(
            p.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_int8_g_prep_a8"),
            want,
            "{name} r={r}"
        );
        if want {
            let step = p
                .steps
                .iter()
                .find(|s| s.kernel.name() == "cuda_int8_g")
                .unwrap();
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!()
            };
            assert!(text.0[Backend::Cuda as usize].contains("#define I8G_A8 1"));
        }
    }
    let mut g = graph(2048, 512, true);
    g.weights.push(g.weights[0].clone());
    let mut w1 = g
        .nodes
        .iter()
        .find(|u| matches!(u.op, Op::Weight(_)))
        .unwrap()
        .clone();
    w1.op = Op::Weight(1);
    let w1_id = tessera_graph::NodeId(g.nodes.len() as u32);
    g.nodes.push(w1);
    let mut mm1 = g
        .nodes
        .iter()
        .find(|u| matches!(u.op, Op::Matmul))
        .unwrap()
        .clone();
    mm1.args[1] = w1_id;
    let mm1_id = tessera_graph::NodeId(g.nodes.len() as u32);
    g.nodes.push(mm1);
    let mut out1 = g.entries[0].outputs[0].clone();
    out1.node = mm1_id;
    g.entries[0].outputs.push(out1);
    let dev = Device::default().on(plat.clone()).pinned(pin("q8_0"));
    let p = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    let count = |n| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    assert_eq!((count("cuda_int8_g_prep_a8"), count("cuda_int8_g")), (1, 2));
}
