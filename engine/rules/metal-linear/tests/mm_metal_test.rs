//! Verifies native Metal simdgroup_matrix prefill matmul across supported forms.

mod common;

use common::*;
use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{Act, DType, Dim, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Backend, Device, Limits, Pins, Platform, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Vector, Weights};

/// Step-entry matmul with optional epilogue mode 0..=5 and scaled inputs.
fn vocab_in(max_rows: u64, k: u64, n: u64, epi: u8, act_in: bool) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, n),
    ]);
    let port = |d| Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, d], DType::F32),
    };
    let (x, r) = if epi == 4 {
        let [x, r] = model.entry(EntryKind::Step, [port(Hidden), port(Vocab)]);
        if act_in {
            (x.scale(1.0), Some(r.scale(1.0)))
        } else {
            (x, Some(r))
        }
    } else {
        let x = model.entry(EntryKind::Step, [port(Hidden)])[0].clone();
        (if act_in { x.scale(1.0) } else { x }, None)
    };
    let mut pw = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&model, &mut pw, &[Hidden.into(), Vocab.into()]);
    let mut out = x.matmul(&w);
    if matches!(epi, 1..=3) {
        let mut pb = vec![PathSeg::Field("b".into())];
        out = out.add_vector(&Vector::declare(&model, &mut pb, &[Vocab.into()]));
    }
    out = match epi {
        2 => out.act(Act::Gelu),
        3 => out.act(Act::GeluTanh),
        4 => out.add(r.as_ref().unwrap()),
        5 => out.act(Act::Silu),
        6 => {
            let r = out.act(Act::Relu);
            r.mul(&r)
        }
        7 => {
            let c = out.scale(7.0f32.recip()).act(Act::Tanh).scale(7.0);
            let r = c.act(Act::Relu);
            r.mul(&r)
        }
        _ => out,
    };
    model.finish([(Role::Logits, &out)])
}

fn vocab(max_rows: u64, k: u64, n: u64, epi: u8) -> Graph {
    vocab_in(max_rows, k, n, epi, false)
}

/// Weights pinned to the form named `name`.
fn pins(name: &str) -> Pins {
    Pins {
        weights: named(name).unwrap(),
        ..Default::default()
    }
}

#[test]
fn mm_metal_matches() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(97);
    let forms = [
        ("f16", false, 64usize, 5e-2f32),
        ("bf16", false, 32, 0.1),
        ("fp8", false, 32, 0.4),
        ("mxfp8", true, 9, 0.4),
        ("mxfp4", true, 9, 0.5),
        ("q8_0", true, 9, 0.1),
        ("int4_g32", true, 9, 0.5),
        ("q4_0", true, 9, 0.5),
        ("rocmfp4", true, 9, 0.5),
        ("rocmfp4_fast", true, 9, 0.5),
        ("rocmfp2", true, 9, 1.0),
    ];
    let shapes = [
        (11usize, 19usize, 32usize),
        (16, 128, 64),
        (32, 64, 64),
        (37, 131, 96),
        (71, 73, 37),
        (131, 1409, 96),
    ];
    let fill = |s: Vec<usize>, d: &mut Noise| {
        Tensor::f32(
            s.clone(),
            (0..s.iter().product()).map(|_| d.draw() * 0.5).collect(),
        )
    };
    let xw = |m, n, k, d: &mut Noise| ([fill(vec![m, k], d)], [fill(vec![n, k], d)]);
    let check = |g: &Graph, m: usize, p: Pins, ws: &[Tensor], xs: &[Tensor]| {
        let d1 = Device::guess(&settings)
            .favoring("mm_metal")
            .pinned(p.clone());
        let p1 = lower(g, 0, &[(Rows, m as u64)], &d1).unwrap();
        assert!(
            names(&p1).contains(&"mm_metal") && p1.steps.iter().all(|s| s.rule != "map"),
            "m={m} steps={:?}",
            p1.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
        );
        let got = run_floats(p1, &settings, ws, xs);
        let d0 = Device::guess(&settings).without("mm_metal").pinned(p);
        let base = run_floats(
            lower(g, 0, &[(Rows, m as u64)], &d0).unwrap(),
            &settings,
            ws,
            xs,
        );
        assert!(
            max_abs_diff(got.floats().unwrap(), base.floats().unwrap()) < 5e-4,
            "m={m}"
        );
        got
    };
    let has_tx = Device::guess(&settings).platform.limits.tensor_ops;
    let check_tx =
        |g: &Graph, m: usize, fname: &str, w_t: &[Tensor], x_t: &[Tensor], got: &Tensor| {
            let d_tx = Device::guess(&settings)
                .pinned(pins(fname))
                .with_compute(tessera_lower::Compute::Bf16);
            let p_tx = lower(g, 0, &[(Rows, m as u64)], &d_tx).unwrap();
            let entries: Vec<_> = p_tx
                .steps
                .iter()
                .map(|s| s.kernel.source().entry().to_string())
                .collect();
            let tx = run_floats(p_tx, &settings, w_t, x_t);
            assert!(max_abs_diff(tx.floats().unwrap(), got.floats().unwrap()) < 5e-2);
            entries
        };
    for &(m, n, k) in &shapes {
        let g = vocab(m as u64, k as u64, n as u64, 0);
        let (x_t, w_t) = xw(m, n, k, &mut draws);
        let want = run(&g, &w_t, 0, &x_t).unwrap();
        for &(fname, block, min_m, tol) in &forms {
            if m < min_m || (block && !k.is_multiple_of(32)) {
                continue;
            }
            let got = check(&g, m, pins(fname), &w_t, &x_t);
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < tol, "{fname} {m}x{n}x{k}: diff={diff} tol={tol}");
            if has_tx && fname != "bf16" && m >= 9 && k.is_multiple_of(32) {
                let entries = check_tx(&g, m, fname, &w_t, &x_t, &got);
                let pref = if m <= 16 {
                    "mm_tx16_"
                } else if m >= 64 && n >= 128 {
                    "mm_tx64_"
                } else {
                    "mm_tx32_"
                };
                assert!(
                    entries[0].starts_with(pref),
                    "{fname} {m}x{n}x{k}: {}",
                    entries[0]
                );
            }
        }
    }
    if has_tx {
        for (m, n, k, want) in [
            (12usize, 131usize, 2048usize, "mm_tx16_mxfp8"),
            (24, 128, 2048, "mm_tx32_mxfp8"),
        ] {
            let g = vocab(m as u64, k as u64, n as u64, 0);
            let (x_t, w_t) = xw(m, n, k, &mut draws);
            let got = check(&g, m, pins("mxfp8"), &w_t, &x_t);
            assert_eq!(
                check_tx(&g, m, "mxfp8", &w_t, &x_t, &got),
                [want, "bm_reduce"]
            );
        }
        for (fname, m, n, k, want_tmm) in [
            ("mxfp8", 2048usize, 512usize, 1024usize, "tmm_bf16_64x64"),
            ("mxfp4", 2048, 512, 1024, "tmm_bf16_64x64"),
            ("fp8", 2048, 512, 1024, "tmm_bf16_64x64"),
            ("mxfp8", 2065, 576, 2048, "tmm_bf16_64x64"),
            ("mxfp8", 2065, 64, 1024, "tmm_bf16_32x64"),
        ] {
            let g = vocab(m as u64, k as u64, n as u64, 0);
            let (x_t, w_t) = xw(m, n, k, &mut draws);
            let got = check(&g, m, pins(fname), &w_t, &x_t);
            let entries = check_tx(&g, m, fname, &w_t, &x_t, &got);
            assert_eq!(
                entries,
                [
                    "tmm_cast_bf16".into(),
                    format!("mm_dequant_{fname}_bf16"),
                    want_tmm.into(),
                ]
            );
        }
    }
    let w_pin = |f: &str| Pins::default().pin("w", named(f).unwrap());
    for (m, n, k, p) in [
        (64, 64, 64, pins("bf16")),
        (37, 73, 37, w_pin("bf16")),
        (16, 64, 64, w_pin("int4_g32")),
        (16, 64, 64, w_pin("mxfp4")),
    ] {
        for epi in 1u8..=7 {
            if epi >= 6 && p.weights.name() == "int4_g32" {
                continue;
            }
            let g = vocab(m as u64, k as u64, n as u64, epi);
            let mut xs = vec![fill(vec![m, k], &mut draws)];
            if epi == 4 {
                xs.push(fill(vec![m, n], &mut draws));
            }
            let mut ws = vec![fill(vec![n, k], &mut draws)];
            if matches!(epi, 1..=3) {
                ws.push(fill(vec![n], &mut draws));
            }
            check(&g, m, p.clone(), &ws, &xs);
        }
    }
    let (f16, bf16) = (named("f16").unwrap(), named("bf16").unwrap());
    let (p_x, p_bf) = (w_pin("f16").activations(f16), w_pin("bf16"));
    let (p_xy, p_bx) = (p_x.clone().outputs(f16), p_bf.clone().activations(bf16));
    let (p_by, bxy) = (p_bf.clone().outputs(bf16), p_bx.clone().outputs(bf16));
    let io_cases = [
        (false, 0u8, [71usize, 73, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 1, [64, 64, 37], true, &p_xy, "mm64_f16_xy16_tail"),
        (false, 4, [64, 64, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 5, [64, 64, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 0, [64, 64, 64], true, &p_x, "mm64_f16_x16"),
        (false, 0, [64, 64, 64], false, &p_xy, "mm64_f16_y16"),
        (true, 0, [64, 64, 64], false, &p_bf, "mm64_bf16_h16"),
        (true, 0, [71, 73, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 1, [64, 64, 37], true, &bxy, "mm64_bf16_h16_xybf_tail"),
        (true, 4, [64, 64, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 5, [64, 64, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 0, [64, 64, 64], true, &p_bx, "mm64_bf16_h16_xbf"),
        (true, 0, [64, 64, 64], false, &p_by, "mm64_bf16_h16_ybf"),
    ];
    for (bf, epi, [m, n, k], act, p_io, want_e) in io_cases {
        let g = vocab_in(m as u64, k as u64, n as u64, epi, act);
        let dev = if bf {
            Device::guess(&settings).with_compute(tessera_lower::Compute::Bf16)
        } else {
            Device::guess(&settings).favoring("mm_metal")
        }
        .pinned(p_io.clone());
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let Some(mm) = plan.steps.iter().find(|s| s.rule == "mm_metal") else {
            assert!(bf);
            continue;
        };
        assert_eq!(mm.kernel.source().entry(), want_e);
        let (mut xs, mut ws) = (
            vec![fill(vec![m, k], &mut draws)],
            vec![fill(vec![n, k], &mut draws)],
        );
        if epi == 4 {
            xs.push(fill(vec![m, n], &mut draws));
        } else if epi == 1 {
            ws.push(fill(vec![n], &mut draws));
        }
        let want = run(&g, &ws, 0, &xs).unwrap();
        let got = run_floats(plan, &settings, &ws, &xs);
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 6e-2);
    }
    // A NaN with a full payload stays NaN in bf16.
    let g = vocab(64, 64, 64, 4);
    let dev = Device::guess(&settings).with_compute(tessera_lower::Compute::Bf16);
    let plan = lower(&g, 0, &[(Rows, 64)], &dev.pinned(p_by)).unwrap();
    if plan.steps[0].kernel.source().entry() == "mm64_bf16_h16_ybf" {
        let mut r = vec![0.5f32; 64 * 64];
        r[0] = f32::from_bits(0x7FFF_FFFF);
        let xs = [fill(vec![64, 64], &mut draws), Tensor::f32(vec![64, 64], r)];
        let got = run_floats(plan, &settings, &[fill(vec![64, 64], &mut draws)], &xs);
        assert!(got.floats().unwrap()[0].is_nan());
    }
}

#[test]
fn small_tile_select() {
    let g = vocab(64, 2304, 1024, 0);
    let m4 = m4_pro(false);
    // BF16 wins exact mode and yields under Bf16 compute.
    let dev_f32 = Device::guess(&host()).on(m4.clone()).pinned(pins("bf16"));
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_f32).unwrap().steps[0].rule,
        "mm_metal"
    );
    let mut bf_plat = Platform {
        limits: Limits {
            msl_bfloat: true,
            ..Limits::assumed()
        },
        ..m4
    };
    let dev_bf = |p: Platform| {
        Device::guess(&host())
            .on(p)
            .pinned(pins("bf16"))
            .with_compute(tessera_lower::Compute::Bf16)
    };
    let s_m4 = &lower(&g, 0, &[(Rows, 64)], &dev_bf(bf_plat.clone()))
        .unwrap()
        .steps[0];
    assert_eq!(s_m4.rule, "tiled_metal");
    bf_plat.arch = "applegpu_g14".into();
    let s_m2 = &lower(&g, 0, &[(Rows, 64)], &dev_bf(bf_plat)).unwrap().steps[0];
    assert_eq!(s_m2.kernel.source().entry(), "mm64_bf16_h16");
    // Metal 4 tensor_ops selection under Compute::Bf16, fallback under Exact.
    let mut tx_p = m5_max();
    tx_p.limits.msl_bfloat = true;
    let g2 = vocab(2048, 2048, 2048, 0);
    for (m, want) in [
        (12u64, "mm_tx16_mxfp8"),
        (24, "mm_tx32_mxfp8"),
        (256, "mm_tx64_mxfp8"),
        (2048, "tmm_cast_bf16"),
    ] {
        let d = Device::guess(&host())
            .on(tx_p.clone())
            .pinned(pins("mxfp8"))
            .with_compute(tessera_lower::Compute::Bf16);
        let p = lower(&g2, 0, &[(Rows, m)], &d).unwrap();
        assert_eq!(p.steps[0].kernel.source().entry(), want, "m={m}");
        assert!(p.steps[0].kernel.needs().tensor_ops, "m={m}");
        if m == 2048 {
            assert_eq!(p.steps[1].kernel.source().entry(), "mm_dequant_mxfp8_bf16");
            assert_eq!(p.steps[2].kernel.source().entry(), "tmm_bf16_64x128");
        }
    }
    let d_ex = Device::guess(&host())
        .on(tx_p.clone())
        .pinned(pins("mxfp8"));
    assert_eq!(
        lower(&g2, 0, &[(Rows, 256)], &d_ex).unwrap().steps[0]
            .kernel
            .source()
            .entry(),
        "mm64_mxfp8"
    );
    // Clamped ReLU^2 fuses on Metal dense rules.
    let g_cap = vocab(2048, 2048, 2048, 7);
    let d_mx4 = Device::guess(&host())
        .on(tx_p.clone())
        .pinned(pins("mxfp4"))
        .with_compute(tessera_lower::Compute::Bf16);
    for (m, want) in [
        (12u64, "mm_tx16_mxfp4"),
        (32, "mm_tx32_mxfp4"),
        (2048, "tmm_cast_bf16"),
    ] {
        let p = lower(&g_cap, 0, &[(Rows, m)], &d_mx4).unwrap();
        assert!(
            p.steps.iter().all(|s| s.rule != "map"),
            "m={m} steps={:?}",
            names(&p)
        );
        assert_eq!(p.steps[0].kernel.source().entry(), want, "m={m}");
    }
    let d_bf = Device::guess(&host())
        .on(tx_p)
        .pinned(pins("bf16"))
        .with_compute(tessera_lower::Compute::Bf16);
    for m in [8u64, 64] {
        let p = lower(&g_cap, 0, &[(Rows, m)], &d_bf).unwrap();
        assert!(
            p.steps.iter().all(|s| s.rule != "map"),
            "bf16 m={m} steps={:?}",
            names(&p)
        );
        if m == 64 {
            assert!(p.steps.iter().any(|s| s.rule == "tensor_mm_metal"));
        }
    }
}

#[test]
fn tmm_shared_cast_tiles() {
    let mut tx_p = m5_max();
    tx_p.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(tx_p)
        .pinned(pins("bf16"))
        .with_compute(tessera_lower::Compute::Bf16);
    // Sibling BF16 projections sharing `x` reuse one `tmm_cast_bf16` step.
    let model = Model::new(vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(Vocab, 1536),
    ]);
    let port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let x = model.entry(EntryKind::Step, [port])[0].clone();
    let w0 = Linear::declare(
        &model,
        &mut vec![PathSeg::Field("w0".into())],
        &[Hidden.into(), Vocab.into()],
    );
    let w1 = Linear::declare(
        &model,
        &mut vec![PathSeg::Field("w1".into())],
        &[Hidden.into(), Vocab.into()],
    );
    let out = x.matmul(&w0).add(&x.matmul(&w1));
    let g = model.finish([(Role::Logits, &out)]);
    let plan = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    let casts: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.kernel.source().entry() == "tmm_cast_bf16")
        .collect();
    assert_eq!(casts.len(), 1);
    assert_eq!(casts[0].kernel.load(0).unwrap().threads, 256 * 128);
    let tmms: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.rule == "tensor_mm_metal" && s.kernel.source().entry() != "tmm_cast_bf16")
        .collect();
    assert_eq!(tmms.len(), 2);
    assert!(tmms.iter().all(|s| s.reads[0] == casts[0].write));
    assert!(
        tmms.iter()
            .all(|s| s.kernel.source().entry() == "tmm_bf16_64x64")
    );
    // Tile selection covers 64x128, 64x64, and 32x64 tiers.
    for (m, n, k, favor, want) in [
        (2048u64, 1536u64, 64u64, false, "tmm_bf16_64x128"),
        (1024, 1024, 256, false, "tmm_bf16_64x64"),
        (2048, 768, 256, true, "tmm_bf16_64x64"),
        (512, 1536, 256, true, "tmm_bf16_64x64"),
        (512, 256, 256, true, "tmm_bf16_32x64"),
    ] {
        let g = vocab(m, k, n, 0);
        let d = if favor {
            dev.clone().favoring("tensor_mm_metal")
        } else {
            dev.clone()
        };
        let p = lower(&g, 0, &[(Rows, m)], &d).unwrap();
        assert_eq!(p.steps[1].kernel.source().entry(), want, "{m}x{n}");
    }
}
