//! ROCm epilogue and BF16 WMMA selection and parity tests.

use crate::rocm_test::{
    add_weight, cases, check_epi_gpu, check_trellis_case, fixed_rocm, gpu_env, rdna3_platform,
    row_stage, run_close,
};
use tessera_gpukit::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, Op, Stage};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Settings, Shape, explain, lower};
use tessera_testkit::graphs::{linear, push_node, with_bf16_x, with_epi, with_stage};

/// `k`, `n`, `m`, activation, gated, and first kernel.
type Case = (u64, u64, u64, Act, bool, &'static str);

/// `act(x w^T)`, times another input when `mul`.
fn epi_graph(k: u64, n: u64, act: Act, mul: bool) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let g = with_stage(linear(&rows, k, n), Stage::Act(act), None);
    if !mul {
        return g;
    }
    let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    with_stage(g, Stage::Mul, Some(ty))
}

fn bf16_pins() -> Pins {
    Pins::default().pin("w", BF16_FORM)
}

fn rdna3_dev() -> Device {
    Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(bf16_pins())
}

fn first_kernel(g: &Graph, m: u64, dev: &Device) -> String {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    plan.steps[0].kernel.name().to_string()
}

/// Checks that a fused ROCm kernel comes first.
fn check_select(dev: &Device, (k, n, m, act, mul, want): Case) -> Graph {
    let g = epi_graph(k, n, act, mul);
    let plan = lower(&g, 0, &[(Rows, m)], dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names[0].starts_with(want),
        "k={k} n={n} m={m}: want {want}, got {names:?}"
    );
    assert!(
        names
            .iter()
            .all(|s| !s.starts_with("tiled") && !s.starts_with("map"))
    );
    g
}

#[test]
fn rocm_epi_selection() {
    let dev = rdna3_dev();
    for case in [
        // Attention gate: sigmoid(x w^T) * other.
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 3072, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        // Router: sigmoid(x w^T) at m=1, m=4, and prefill.
        (2304, 128, 1, Act::Sigmoid, false, "rocm_gemv_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        // SwiGLU gated projection: silu(x w^T) * other.
        (2048, 512, 1, Act::Silu, true, "rocm_gemv_bf16"),
        // Cross-pass gates: tanh and tanh(x w^T) * other.
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        check_select(&dev, case);
    }
}

#[test]
fn rocm_bf16_decode_grid() {
    let mut dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want, acc) in cases![
        (2304u64, 1024u64, 1u64, "rocm_gemv_bf16_r4", 80usize);
        (3072, 2304, 1, "rocm_gemv_bf16_r4", 80); (2304, 3072, 1, "rocm_gemv_bf16_r4", 80);
        (2304, 201024, 1, "rocm_gemv_bf16_r4", 80); (2304, 128, 1, "rocm_gemv_bf16_narrow", 128);
        (3072, 2304, 4, "rocm_mm_bf16_mv4_w8r4", 160); (2304, 3072, 4, "rocm_mm_bf16_mv4_w8r4", 160);
        (2304, 1024, 4, "rocm_mm_bf16_mv4_w8r4", 160); (2304, 201024, 4, "rocm_mm_bf16_mv4_w8r4", 160);
        (3072, 2304, 8, "rocm_mm_bf16_r16", 36); (2304, 201024, 8, "rocm_mm_bf16_r16", 3141);
        (3072, 2304, 32, "rocm_mm_bf16_r32", 36); (2304, 201024, 32, "rocm_mm_bf16_r32", 3141);
        (2304, 3072, 64, "rocm_mm_bf16_r64", 48); (2304, 3072, 256, "rocm_mm_bf16_r64x128_db", 24);
        (3072, 2304, 916, "rocm_mm_bf16_r128", 18); (2304, 3072, 2048, "rocm_mm_bf16_r128", 24);
        (2048, 8192, 2048, "rocm_mm_bf16_r128x256", 32)
    ] {
        let p = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let k0 = &p.steps[0].kernel;
        let Some(Shape::Grid { across, .. }) = k0.shape() else {
            panic!("not a grid")
        };
        assert_eq!((fixed_rocm(k0.source()).0, across), (want, acc));
    }
    for (k, n, m, knob, val, want) in cases![
        (2048, 2048, 768, "rocm_mm:r128_min_m", 1024, "rocm_mm_bf16_r64x128_db");
        (2048, 512, 768, "rocm_mm:db64_min_k", 0, "rocm_mm_bf16_r64x128");
        (2048, 256, 768, "rocm_mm:sk_target", 96, "rocm_mm_bf16_r64_sk")
    ] {
        dev.knobs.set(knob, val).unwrap();
        let p = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(fixed_rocm(p.steps[0].kernel.source()).0, want);
    }
}

#[test]
fn rocm_epi_gpu_parity() {
    let Some(mut env) = gpu_env(0xE110_516A) else {
        return;
    };
    let platform = env.platform.clone();
    let dev = Device::default().on(platform.clone()).pinned(bf16_pins());
    for case in [
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (264, 1025, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (512, 2305, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 128, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (256, 512, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv"),
        (2048, 512, 1, Act::Silu, true, "rocm_gemv_bf16"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        let g = check_select(&dev, case);
        let (k, n, m, _, mul, _) = case;
        check_epi_gpu(&g, bf16_pins(), [m, k, n], mul, 1.0, 0.99999, &mut env);
    }
    if platform.arch.starts_with("gfx11") || platform.arch.starts_with("gfx12") {
        let mxfp8 = Pins::all(named("mxfp8").unwrap());
        let dev_mx = Device::default().on(platform.clone()).pinned(mxfp8.clone());
        for (k, n, mul) in cases![
            (2048u64, 128u64, true); (1056, 300, true); (1024, 512, false); (1024, 4096, true)
        ] {
            let g = check_select(&dev_mx, (k, n, 1, Act::Sigmoid, mul, "rocm_gemv_mxfp8"));
            check_epi_gpu(&g, mxfp8.clone(), [1, k, n], mul, 1.0, 0.999, &mut env);
        }
    }
}

#[test]
fn rocm_bf16_wmma_selection() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in cases![
        (48u64, 128u64, 16u64, "rocm_mm_bf16"); (2304, 128, 16, "rocm_mm_bf16_sk");
        (2304, 3072, 16, "rocm_mm_bf16"); (2304, 3072, 64, "rocm_mm_bf16");
        (2304, 3072, 256, "rocm_mm_bf16"); (2304, 201024, 128, "rocm_mm_bf16");
        (2560, 6144, 1, "rocm_gemv_bf16"); (6144, 2560, 4, "rocm_mm_bf16_mv");
        (6144, 2560, 8, "rocm_mm_bf16_sk")
    ] {
        let got = first_kernel(&linear(&rows, k, n), m, &dev);
        assert_eq!(got, want, "k={k} n={n} m={m}");
    }
    let int4 = tessera_lower::form::named("int4_g32").unwrap();
    let int4_dev = dev.pinned(Pins::default().pin("w", int4));
    for (k, n, m, want_entry) in cases![
        (2304u64, 2304u64, 1u64, "rocm_g12_int4_r4"); (2304, 2304, 8, "rocm_mm_int4_r16_sk");
        (2304, 3072, 32, "rocm_mm_int4_r32_sk"); (2304, 200058, 32, "rocm_mm_int4_r32")
    ] {
        let g = match m {
            1 => epi_graph(k, n, Act::Sigmoid, true),
            _ => linear(&rows, k, n),
        };
        let plan = lower(&g, 0, &[(Rows, m)], &int4_dev).unwrap();
        let entry = fixed_rocm(plan.steps[0].kernel.source()).0;
        assert_eq!(entry, want_entry, "int4 k={k} n={n} m={m}");
    }
}

#[test]
fn rocm_bf16_wmma_parity() {
    let Some(mut env) = gpu_env(0xBF16_77AA) else {
        return;
    };
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(bf16_pins());
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, scale, gated) in cases![
        (40u64, 100u64, 8u64, 1.0f32, false); (2304, 128, 8, 1.0, false);
        (3072, 2304, 8, 1.0, true); (48, 100, 16, 1.0, false); (2304, 128, 16, 1.0, false);
        (3072, 2304, 32, 1.0, false); (256, 300, 47, 1.0, false); (2304, 128, 64, 1.0, false);
        (512, 512, 192, 1.0, false); (256, 512, 128, 1.0e5, false); (256, 512, 64, 1.0, true);
        (256, 512, 192, 1.0, true); (144, 1024, 300, 1.0, false); (144, 3072, 1536, 1.0, true);
        (2048, 4, 64, 1.0, false); (2048, 4, 64, 1.0, true)
    ] {
        let g = if gated {
            epi_graph(k, n, Act::Sigmoid, true)
        } else {
            linear(&rows, k, n)
        };
        let got = first_kernel(&g, m, &dev);
        assert!(got.starts_with("rocm_mm_bf16"), "k={k} n={n} m={m}: {got}");
        check_epi_gpu(&g, bf16_pins(), [m, k, n], gated, scale, 0.99995, &mut env);
    }
    let wide = linear(&rows, 512, 512);
    let mut wide_dev = dev;
    wide_dev.knobs.set("rocm_mm:wide_n_min", 512).unwrap();
    wide_dev.knobs.set("rocm_mm:nt_min_elems", 1024).unwrap();
    let plan = lower(&wide, 0, &[(Rows, 1024)], &wide_dev).unwrap();
    let entry = fixed_rocm(plan.steps[0].kernel.source()).0;
    assert_eq!(entry, "rocm_mm_bf16_r128x256");
    let x = env.draws.tensor(vec![1024, 512]);
    let w = (0..512 * 512).map(|_| env.draws.draw() * 0.5).collect();
    let w = tessera_interp::Tensor::f32(vec![512, 512], w);
    let want =
        tessera_interp::run(&wide, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
    let mut run = tessera_run::open(plan, &env.settings).unwrap();
    run.load(0, w.view()).unwrap();
    run_close(&mut *run, &[x], &want[0], [0.99995, f32::INFINITY], entry);
}

pub(crate) fn rdna4_platform() -> Platform {
    let mut p = rdna3_platform();
    (p.arch, p.name) = ("gfx1201".into(), "AMD Radeon AI PRO R9700".into());
    (p.units, p.bandwidth, p.integrated, p.memory) = (64, 644.1e9, false, 32 << 30);
    p
}

#[test]
fn rocm_rdna4_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna4 = rdna4_platform();
    assert_eq!(rdna4.lower().tile(), Some([16, 16, 16]));
    let dev_of = |p: &Platform, f| {
        Device::default()
            .on(p.clone())
            .pinned(Pins::all(named(f).unwrap()))
    };
    for (fname, k, n) in cases![
        ("bf16", 1152u64, 4304u64); ("bf16", 4304, 1152); ("f32", 2304, 32); ("f32", 128, 160);
        ("int4_g32", 1024, 512); ("int4_g32", 512, 2048); ("q4_0", 512, 256); ("mxfp8", 1024, 512);
        ("q8_0", 1024, 512); ("rocmfp4", 512, 256); ("rocmfp4_fast", 512, 256);
        ("rocmfp2", 512, 256)
    ] {
        let (dev, g) = (dev_of(&rdna4, fname), linear(&rows, k, n));
        for m in [1u64, 16, 64, 256] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(plan.steps.iter().any(|s| s.kernel.name().contains("rocm_")));
        }
    }
    for plat in [rdna4.clone(), rdna3_platform()] {
        for (fname, k, n, want) in cases![
            ("int4_g32", 4096u64, 128u64, "rocm_g12_int4_narrow");
            ("int4_g32", 5120, 2048, "rocm_g12_int4_r2");
            ("int4_g32", 5120, 12288, "rocm_g12_int4_r4");
            ("int4_g32", 17408, 5120, "rocm_g12_int4"); ("q4_0", 4096, 2048, "rocm_g12_q40_r2");
            ("mxfp8", 4096, 128, "rocm_g12_mxfp8_narrow");
            ("mxfp8", 5120, 2048, "rocm_g12_mxfp8_r2"); ("mxfp8", 4096, 4096, "rocm_g12_mxfp8_r4");
            ("mxfp8", 17408, 5120, "rocm_g12_mxfp8"); ("q8_0", 4096, 128, "rocm_g12_q80_narrow");
            ("q8_0", 5120, 2048, "rocm_g12_q80_r2"); ("q8_0", 4096, 4096, "rocm_g12_q80_r4");
            ("q8_0", 17408, 5120, "rocm_g12_q80");
            ("rocmfp4", 4096, 128, "rocm_g12_rocmfp4_narrow");
            ("rocmfp4", 5120, 2048, "rocm_g12_rocmfp4_r2");
            ("rocmfp4", 5120, 12288, "rocm_g12_rocmfp4_r4");
            ("rocmfp4", 17408, 5120, "rocm_g12_rocmfp4");
            ("rocmfp4_fast", 4096, 2048, "rocm_g12_rocmfp4_fast_r2");
            ("rocmfp2", 4096, 128, "rocm_g12_rocmfp2_narrow");
            ("rocmfp2", 5120, 12288, "rocm_g12_rocmfp2_r4")
        ] {
            let plan = lower(&linear(&rows, k, n), 0, &[(Rows, 1)], &dev_of(&plat, fname)).unwrap();
            let k0 = &plan.steps[0].kernel;
            assert_eq!(fixed_rocm(k0.source()).0, want, "{fname} {k}x{n}");
            let t = k0.load(0).expect("gemv load").trip;
            assert_eq!((t.special, t.loads, t.shared > 0.0), (0.0, 1.0, true));
            assert!(fname != "mxfp8" || t.e4m3 > 0.0);
        }
    }
    let dev_mx = dev_of(&rdna4, "mxfp8");
    for (k, n) in [(2048, 128), (4096, 4096)] {
        check_select(&dev_mx, (k, n, 1, Act::Sigmoid, true, "rocm_gemv_mxfp8"));
    }
    let mut g_bf = with_bf16_x(linear(&rows, 512, 256));
    g_bf.nodes
        .iter_mut()
        .filter(|n| !matches!(n.op, Op::Weight(_)))
        .for_each(|n| n.ty.dtype = DType::Bf16);
    let why = explain(&g_bf, 0, &[(Rows, 1)], &dev_mx).unwrap().format(10);
    assert!(why.contains("rocm_gemv_g12") && why.contains("requires f32 io and leaf weight"));
    let (dev_i4, dev_r3) = (
        dev_of(&rdna4, "int4_g32"),
        dev_of(&rdna3_platform(), "int4_g32"),
    );
    let p_iu8 = lower(&linear(&rows, 512, 2048), 0, &[(Rows, 256)], &dev_i4).unwrap();
    assert_eq!(p_iu8.steps[0].kernel.name(), "rocm_quant_q8");
    assert!(
        fixed_rocm(p_iu8.steps[1].kernel.source())
            .0
            .starts_with("rocm_mm_int4_iu8_")
    );
    let p_r3 = lower(&linear(&rows, 512, 2048), 0, &[(Rows, 256)], &dev_r3).unwrap();
    assert_ne!(p_r3.steps[0].kernel.name(), "rocm_quant_q8");

    let load_i4 = |d| {
        let l = lower(&linear(&rows, 160, 2048), 0, &[(Rows, 64)], d).unwrap();
        let l = l.steps[0].kernel.load(0).unwrap();
        (l.trips, l.group_bytes)
    };
    assert_eq!(
        (load_i4(&dev_i4), load_i4(&dev_r3)),
        ((3.0, 16_384.0), (5.0, 16_384.0))
    );

    let devs = [dev_mx, dev_of(&rdna3_platform(), "mxfp8")];
    for (m, n, wants) in cases![
        (16u64, 4096u64, [(11_520usize, 4.0), (10_240, 4.0)]);
        (16, 8192, [(11_520, 16.0), (10_240, 16.0)]); (64, 512, [(18_432, 2.0), (16_384, 2.0)]);
        (64, 2048, [(18_432, 16.0), (16_384, 16.0)]); (256, 4096, [(27_648, 16.0), (24_576, 16.0)])
    ] {
        let g = linear(&rows, 1024, n);
        for (d, (gb, tr)) in devs.iter().zip(wants) {
            let k = &lower(&g, 0, &[(Rows, m)], d).unwrap().steps[0].kernel;
            let l = k.load(0).unwrap();
            assert_eq!(
                (k.needs().group_bytes, l.group_bytes as usize, l.trips),
                (gb, gb, tr)
            );
        }
    }
}

fn plan_entries(g: &Graph, m: u64, dev: &Device) -> Vec<&'static str> {
    let p = lower(g, 0, &[(Rows, m)], dev).unwrap();
    p.steps
        .iter()
        .map(|s| fixed_rocm(s.kernel.source()).0)
        .collect()
}

#[test]
fn rocm_mul1_trellis_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna = rdna3_platform();
    let dev_of = |b, sfx| {
        let f = named(&format!("trellis_k{b}{sfx}_rot")).unwrap();
        Device::default().on(rdna.clone()).pinned(Pins::all(f))
    };
    for sfx in ["_mul1", "_pmcgx"] {
        for (b, k, n, m, suf) in cases![
            (4, 512, 512, 1, "k4{s}_v1s"); (4, 3712, 2688, 1, "k4{s}_v1s");
            (4, 512, 512, 3, "k4{s}_v3s"); (4, 512, 512, 4, "k4{s}_n1s");
            (4, 512, 512, 8, "k4{s}_n2s"); (4, 512, 512, 16, "k4{s}_t1s");
            (4, 512, 512, 24, "k4{s}_t2"); (3, 512, 512, 1, "k3{s}_v1s");
            (2, 512, 512, 4, "k2{s}_n1s"); (3, 512, 512, 24, "gen2");
            (4, 256, 512, 64, "pre_k4{s}_t4"); (4, 512, 512, 64, "pre_k4{s}_t4s");
            (4, 256, 4096, 256, "pre_k4{s}_t8"); (4, 256, 2560, 512, "pre_k4{s}_t8");
            (3, 256, 2560, 512, "pre_k3{s}_t8"); (2, 256, 2560, 512, "pre_k2{s}_t8")
        ] {
            let want = format!("rocm_dtr_{}", suf.replace("{s}", sfx));
            let got = plan_entries(&linear(&rows, k, n), m, &dev_of(b, sfx));
            assert!(got.contains(&want.as_str()), "k{b}{sfx} m={m} {got:?}");
        }
        let mut rdna4 = rdna.clone();
        rdna4.arch = "gfx1201".into();
        let dev4 = Device::default()
            .on(rdna4)
            .pinned(Pins::all(named(&format!("trellis_k4{sfx}_rot")).unwrap()));
        let want16 = format!("rocm_dtr_pre_k4{sfx}_t16");
        assert!(plan_entries(&linear(&rows, 256, 2560), 512, &dev4).contains(&want16.as_str()));
        let mut g_ch = with_stage(linear(&rows, 256, 512), Stage::Act(Act::Relu), None);
        let r = g_ch.entries[0].outputs[0].node;
        let ty = g_ch.nodes[r.0 as usize].ty.clone();
        let sq = row_stage(&mut g_ch, Stage::Mul, vec![r, r], ty.clone());
        let w2 = add_weight(&mut g_ch, "w2", vec![512.into(), 512.into()]);
        g_ch.entries[0].outputs[0].node = push_node(&mut g_ch, Op::Matmul, vec![sq, w2], ty);
        let want = format!("rocm_dtr_pre_k4{sfx}_t4r");
        assert!(plan_entries(&g_ch, 256, &dev_of(4, sfx)).contains(&want.as_str()));
    }
}

#[test]
fn rocm_mul1_trellis_parity() {
    let Some(mut env) = gpu_env(99) else {
        return;
    };
    for sfx in ["_mul1", "_pmcgx", "_pmul1x_f16"] {
        for (b, dims, m) in cases![
            ("4", [512, 512], 1); ("4", [3712, 256], 1); ("4", [3712, 256], 4);
            ("4", [512, 512], 3); ("4", [512, 512], 8); ("4", [512, 512], 16);
            ("4", [512, 512], 24); ("4", [1024, 512], 64); ("4", [256, 1280], 130);
            ("4", [256, 2560], 512); ("3", [512, 512], 1); ("3", [512, 512], 4);
            ("3", [256, 2560], 512); ("2", [512, 512], 1); ("2", [512, 512], 8);
            ("2", [256, 2560], 512)
        ] {
            check_trellis_case((b, sfx, true, 1), dims, m, &mut env);
        }
    }
}

#[test]
fn rocm_f16_parity() {
    let f16 = Pins::default().pin("w", F16_FORM);
    let dev = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(f16.clone());
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in cases![
        (1024, 3072, 1, "rocm_mm_f16_r16"); (96, 96, 4, "rocm_mm_f16_r16");
        (192, 192, 32, "rocm_mm_f16_r32"); (96, 96, 64, "rocm_mm_f16_r64");
        (384, 2048, 128, "rocm_mm_f16_r64x128"); (1024, 4096, 128, "rocm_mm_f16_r64x128_db");
        (1024, 1024, 1024, "rocm_mm_f16_r128")
    ] {
        let p = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let s0 = &p.steps[0].kernel;
        assert_eq!(
            (s0.name(), fixed_rocm(s0.source()).0, p.steps.len()),
            ("rocm_mm_f16", want, 1)
        );
    }
    let Some(mut env) = gpu_env(77) else { return };
    for (k, n, m, act) in cases![
        (1024, 256, 1, None); (1024, 1024, 4, Some(Act::Gelu)); (192, 192, 32, None);
        (96, 96, 64, None); (384, 384, 128, Some(Act::Silu)); (1024, 256, 128, None)
    ] {
        let g = match act {
            Some(Act::Gelu) => with_epi(linear(&rows, k, n), 16 | 7),
            Some(a) => with_stage(linear(&rows, k, n), Stage::Act(a), None),
            None => linear(&rows, k, n),
        };
        check_epi_gpu(&g, f16.clone(), [m, k, n], false, 1.0, 0.99995, &mut env);
    }
}

#[test]
fn rocm_bf16_io_parity() {
    let rows = [Dim::bounded(Rows, 2048)];
    let (rdna, tr, tr_p, q8) = (
        rdna3_platform(),
        named("trellis_k4_rot").unwrap(),
        named("trellis_k4").unwrap(),
        named("q8_0").unwrap(),
    );
    let base = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let mut env = gpu_env(91);
    for (kind, k, n, m, mode, b_bf) in cases![
        (0u8, 128u64, 144u64, 137u64, 1u8, true); (0, 128, 128, 384, 2, true);
        (0, 1024, 256, 70, 0, true); (0, 128, 64, 3, 2, true); (0, 1024, 64, 16, 2, true);
        (0, 256, 3, 12, 1, true); (1, 512, 512, 1, 0, true); (1, 1024, 256, 4, 0, true);
        (1, 512, 512, 8, 0, true); (1, 512, 512, 16, 0, true); (1, 512, 512, 24, 0, true);
        (1, 1024, 256, 64, 0, true); (1, 1024, 256, 64, 4, true); (1, 1024, 256, 64, 4, false);
        (1, 1024, 256, 64, 2, true); (1, 1024, 256, 64, 2, false); (1, 256, 512, 130, 4, true);
        (1, 256, 512, 512, 2, true); (1, 2048, 256, 768, 3, true);
        // Decode epilogues: ks=1/split, rot/plain, bf16/f32.
        (1, 128, 256, 1, 5, true); (1, 1024, 256, 1, 4, true); (1, 1024, 256, 1, 2, true);
        (1, 1024, 256, 1, 2, false); (1, 1024, 256, 4, 6, true); (1, 512, 512, 8, 7, true);
        (1, 512, 512, 16, 8, true); (1, 512, 512, 24, 9, true); (2, 1024, 256, 1, 2, false);
        (2, 128, 256, 4, 10, false); (2, 512, 512, 8, 11, false); (3, 1024, 256, 1, 5, false);
        (4, 256, 1024, 256, 0, true); (4, 160, 131, 70, 2, true)
    ] {
        let (tr_on, bf_io, other) = (
            kind > 0 && kind < 4,
            kind != 2 && kind != 3,
            matches!(mode, 2 | 6..=8 | 10 | 11),
        );
        let mut g = linear(&rows, k, n);
        if bf_io {
            g = with_bf16_x(g);
        }
        let mut mty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
        if mode == 3 {
            let (x, w) = (g.nodes[2].args[0], g.nodes[2].args[1]);
            let mut ty = g.nodes[x.0 as usize].ty.clone();
            ty.dtype = DType::F32;
            g.nodes.truncate(2);
            let kd = vec![ty.shape.0[1].clone()];
            let nw = add_weight(&mut g, "nw", kd.clone());
            let nb = add_weight(&mut g, "nb", kd);
            let c = row_stage(&mut g, Stage::Center, vec![x], ty.clone());
            let rms = Stage::RmsNorm { eps: 1e-6 };
            let r = row_stage(&mut g, rms, vec![c, nw], ty.clone());
            let ln = row_stage(&mut g, Stage::Add, vec![r, nb], ty);
            g.entries[0].outputs[0].node = push_node(&mut g, Op::Matmul, vec![ln, w], mty);
            g = with_epi(g, 16 | 2);
        } else if mode > 0 {
            if matches!(mode, 1 | 2 | 4 | 5) {
                g = with_epi(g, 16 | 2);
            }
            if let Some(i) = [1, 4, 7, 8, 9, 11].iter().position(|&v| v == mode) {
                use Act::{Gelu, GeluTanh, Sigmoid, Silu, Tanh};
                let act = Stage::Act([Gelu, GeluTanh, Silu, Sigmoid, Silu, Tanh][i]);
                g = with_stage(g, act, None);
            }
            if other {
                mty.dtype = if bf_io { DType::Bf16 } else { DType::F32 };
                let st = [Stage::Mul, Stage::Add][usize::from(matches!(mode, 2 | 6))].clone();
                g = with_stage(g, st, Some(mty));
            }
        }
        let wf = [BF16_FORM, tr, tr, tr_p, q8][kind as usize];
        let b_f = [F32_FORM, BF16_FORM][usize::from(b_bf)];
        let pins = if bf_io { base.clone() } else { Pins::default() }
            .pin("w", wf)
            .pin("bias", b_f);
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let ms = fixed_rocm(plan.steps[0].kernel.source()).1;
        let os = fixed_rocm(plan.steps.last().unwrap().kernel.source()).1;
        let p = if tr_on { "" } else { "ROCM_MM_" };
        let want_o = bf_io && (other || (tr_on && matches!(mode, 3..=5) && b_bf));
        assert_eq!(ms.contains(&format!("#define {p}X_BF16 1")), bf_io);
        assert_eq!(os.contains(&format!("#define {p}Y_BF16 1")), bf_io);
        assert_eq!(os.contains(&format!("#define {p}O_BF16 1")), want_o);
        assert!(mode != 3 || plan.steps[0].kernel.name() == "rocm_trellis_prep_ln");
        let dtr = os
            .lines()
            .take(10)
            .any(|l| l.starts_with("#define DTR_EPI "));
        assert!(!(tr_on && m < 33) || (plan.steps.len() == 1 && dtr == (mode > 0)));
        if let Some(env) = env.as_mut() {
            check_epi_gpu(&g, pins, [m, k, n], other, 1.0, 0.999, env);
        }
    }
}
