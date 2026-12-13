//! Verifies native Metal simdgroup_matrix prefill matmul across supported forms.

mod common;

use common::*;
use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{Act, DType, Dim, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pins, Platform, Shape, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Vector, Weights};

/// Step-entry matmul with optional epilogue mode 0..=5.
fn vocab(max_rows: u64, k: u64, n: u64, epi: u8) -> Graph {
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
        (x, Some(r))
    } else {
        (
            model.entry(EntryKind::Step, [port(Hidden)])[0].clone(),
            None,
        )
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
        _ => out,
    };
    model.finish([(Role::Logits, &out)])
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
    let Some(settings) = metal() else { return };
    let mut draws = Noise(97);
    let forms = [
        ("f16", false, 64usize, 5e-2f32),
        ("bf16", false, 32, 0.1),
        ("fp8", false, 32, 0.4),
        ("mxfp8", true, 9, 0.4),
        ("q8_0", true, 9, 0.1),
        ("int4_g32", true, 9, 0.5),
        ("q4_0", true, 9, 0.5),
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
        let (x_t, w_t) = (
            [fill(vec![m, k], &mut draws)],
            [fill(vec![n, k], &mut draws)],
        );
        let want = run(&g, &w_t, 0, &x_t).unwrap();
        for &(fname, block, min_m, tol) in &forms {
            if m < min_m || (block && !k.is_multiple_of(32)) {
                continue;
            }
            let got = check(&g, m, pins(fname), &w_t, &x_t);
            assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < tol);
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
            let (x_t, w_t) = (
                [fill(vec![m, k], &mut draws)],
                [fill(vec![n, k], &mut draws)],
            );
            let got = check(&g, m, pins("mxfp8"), &w_t, &x_t);
            assert_eq!(
                check_tx(&g, m, "mxfp8", &w_t, &x_t, &got),
                [want, "bm_reduce"]
            );
        }
        for (fname, m, n, k, want_tmm) in [
            ("mxfp8", 2048usize, 512usize, 1024usize, "tmm_bf16_64x128"),
            ("fp8", 2048, 512, 1024, "tmm_bf16_64x128"),
            ("mxfp8", 2065, 576, 2048, "tmm_bf16_64x128"),
            ("mxfp8", 2065, 64, 1024, "tmm_bf16_32x64"),
        ] {
            let g = vocab(m as u64, k as u64, n as u64, 0);
            let (x_t, w_t) = (
                [fill(vec![m, k], &mut draws)],
                [fill(vec![n, k], &mut draws)],
            );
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
    ] {
        for epi in 1u8..=5 {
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
}

#[test]
fn small_tile_select() {
    let g = vocab(64, 2304, 1024, 0);
    let m4 = m4_pro(false);
    let cases = [
        ("int4_g32", 9u64, "mm16_int4_g32", 32usize, 6_912usize),
        ("int4_g32", 16, "mm16_int4_g32", 32, 6_912),
        ("mxfp8", 12, "mm16_mxfp8", 32, 6_912),
        ("q8_0", 15, "mm16_q8_0", 32, 6_912),
        ("q4_0", 16, "mm16_q4_0", 32, 6_912),
        ("int4_g32", 17, "mm32_int4_g32", 16, 13_824),
        ("int4_g32", 33, "mm64_int4_g32", 16, 18_432),
        ("bf16", 32, "mm32_bf16", 16, 7_680),
        ("bf16", 33, "mm64_bf16", 16, 10_240),
    ];
    for (fname, m, want_entry, want_across, want_smem) in cases {
        let dev = Device::guess(&host())
            .on(m4.clone())
            .favoring("mm_metal")
            .pinned(pins(fname));
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = &p.steps[0];
        assert_eq!(step.rule, "mm_metal", "{fname} m={m}");
        assert_eq!(step.kernel.source().entry(), want_entry, "{fname} m={m}");
        assert_eq!(step.kernel.needs().group_bytes, want_smem, "{fname} m={m}");
        let launch = step.kernel.launches(step).remove(0);
        let Shape::Grid { across, .. } = launch.shape else {
            panic!("grid launch");
        };
        assert_eq!(across, want_across, "{fname} m={m}");
    }
    // BF16 wins exact mode and yields under Bf16 compute.
    let dev_f32 = Device::guess(&host()).on(m4.clone()).pinned(pins("bf16"));
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_f32).unwrap().steps[0].rule,
        "mm_metal"
    );
    let dev_bf16 = Device::guess(&host())
        .on(Platform {
            limits: Limits {
                msl_bfloat: true,
                ..Limits::assumed()
            },
            ..m4
        })
        .pinned(pins("bf16"))
        .with_compute(tessera_lower::Compute::Bf16);
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_bf16).unwrap().steps[0].rule,
        "tiled_metal"
    );
    // Metal 4 tensor_ops selection under Compute::Bf16, fallback under Exact.
    let mut tx_p = common::m5_max();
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
    let d_ex = Device::guess(&host()).on(tx_p).pinned(pins("mxfp8"));
    assert_eq!(
        lower(&g2, 0, &[(Rows, 256)], &d_ex).unwrap().steps[0]
            .kernel
            .source()
            .entry(),
        "mm64_mxfp8"
    );
}
