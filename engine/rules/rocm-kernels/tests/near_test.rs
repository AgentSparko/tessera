//! Selection and live ROCm parity for `rocm_mm_f16_near` and `rocm_mm_bf16_near`.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Graph, Op, PathSeg, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F16_FORM, Load as Stored, Weight};
use tessera_lower::{Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{Near, near, push_node};

fn near_graph(
    batch: u64,
    pixels: u64,
    pre_pixels: u64,
    width: u64,
    taps: u64,
    with_bias: bool,
) -> Graph {
    let mut g = near(&Near {
        max_rows: batch,
        pixels,
        taps,
        width,
        pre_pixels,
        bf16_y: false,
    });
    if !with_bias {
        return g;
    }
    let mat = g.entries[0].outputs.last().unwrap().node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let b_ty = TensorType::new(vec![ty.shape.0.last().unwrap().clone()], DType::F32);
    let w_id = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("b".into())],
        ty: b_ty.clone(),
    });
    let b = push_node(&mut g, Op::Weight(w_id), Vec::new(), b_ty);
    let out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, b], ty);
    g.entries[0].outputs.last_mut().unwrap().node = out;
    g
}

fn lcg(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.8
        })
        .collect()
}

#[test]
fn rocm_near_selection() {
    let plat = Platform::preset("rocm", "gfx1151").unwrap();
    for (form, pfx, rule) in [
        (F16_FORM, "rocm_near_f16", "rocm_mm_f16_near"),
        (BF16_FORM, "rocm_near_bf16", "rocm_mm_bf16_near"),
    ] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().pin("w", form));
        for (batch, pixels, pre, width, taps, suf) in [
            (1u64, 4u64, 6u64, 96u64, 7u64, "r16"),
            (2, 16, 6, 192, 7, "r32"),
            (1, 64, 0, 96, 7, "r64"),
            (8, 256, 6, 96, 7, "r64x128"),
            (8, 256, 0, 256, 9, "r64x128"),
            (8, 512, 6, 1024, 2, "r128"),
            (1, 25, 0, 16, 9, "r32"),
            (1, 25, 0, 3, 9, "r32"),
        ] {
            let mut g = near_graph(batch, pixels, pre, width, taps, true);
            if width <= 16 {
                let out = g.entries[0].outputs.last().unwrap().node;
                let ty = g.nodes[out.0 as usize].ty.clone();
                let act = push_node(
                    &mut g,
                    Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                    vec![out],
                    ty,
                );
                g.entries[0].outputs.last_mut().unwrap().node = act;
            }
            let plan = lower(&g, 0, &[(Rows, batch)], &dev).unwrap();
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == rule)
                .expect("near step");
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("fixed source");
            };
            assert_eq!(entry, format!("{pfx}_{suf}"));
            assert!(
                plan.steps.iter().all(|s| s.kernel.name() != "map"),
                "bias epilogue was not fused into {rule}: {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn rocm_near_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let probe_g = near_graph(1, 4, 0, 32, 2, false);
    let probe_dev = Device::guess(&settings).pinned(Pins::default().pin("w", F16_FORM));
    let plat = open(
        lower(&probe_g, 0, &[(Rows, 1)], &probe_dev).unwrap(),
        &settings,
    )
    .unwrap()
    .platform();

    let mut seed = 0x5EED_4EAF_1234_5678u64;
    let cases: &[(&'static dyn Stored, [u64; 5], bool, bool)] = &[
        (F16_FORM, [1, 4, 6, 96, 7], true, false),
        (F16_FORM, [2, 16, 6, 96, 7], true, false),
        (F16_FORM, [2, 32, 0, 64, 3], false, false),
        (F16_FORM, [8, 256, 6, 96, 7], true, false),
        (F16_FORM, [8, 512, 6, 128, 2], true, false),
        (BF16_FORM, [2, 16, 4, 64, 3], true, false),
        (F16_FORM, [1, 25, 0, 16, 9], true, true),
        (F16_FORM, [1, 25, 0, 3, 9], true, true),
        (BF16_FORM, [1, 25, 0, 16, 9], true, true),
    ];
    for &(form, [batch, pixels, pre, width, taps], with_bias, with_silu) in cases {
        let mut g = near_graph(batch, pixels, pre, width, taps, with_bias);
        if with_silu {
            let out = g.entries[0].outputs.last().unwrap().node;
            let ty = g.nodes[out.0 as usize].ty.clone();
            let act = push_node(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                vec![out],
                ty,
            );
            g.entries[0].outputs.last_mut().unwrap().node = act;
        }
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, batch)], &dev).unwrap();
        let want_rule = if form.name() == "f16" {
            "rocm_mm_f16_near"
        } else {
            "rocm_mm_bf16_near"
        };
        assert!(plan.steps.iter().any(|s| s.kernel.name() == want_rule));
        assert!(
            plan.steps.iter().all(|s| s.kernel.name() != "map"),
            "epilogue was not fused: {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );
        let mut runner = open(plan, &settings).unwrap();
        let in_p = (pre + pixels) as i32;
        let ids_f32: Vec<f32> = (0..pixels as i32)
            .flat_map(|p| {
                (0..taps as i32).map(move |t| {
                    let pos = pre as i32 + p - (taps as i32 - 1 - t);
                    if pos < 0 || pos >= in_p {
                        (in_p + 5) as f32
                    } else {
                        pos as f32
                    }
                })
            })
            .collect();
        let ids_w = Tensor::f32(vec![pixels as usize, taps as usize], ids_f32);
        let k = (width * taps) as usize;
        let w_f32 = lcg(width as usize * k, &mut seed);
        let w_packed = form.pack(&w_f32);
        let w_ref = Tensor::f32(vec![width as usize, k], form.unpack_all(&w_packed));
        let b_t = Tensor::f32(vec![width as usize], lcg(width as usize, &mut seed));
        let mut weights = vec![ids_w, w_ref];
        if with_bias {
            weights.push(b_t);
        }
        for (i, t) in weights.iter().enumerate() {
            if i == 1 {
                runner
                    .load_weight(1, &Weight::Packed(form, w_packed.clone()))
                    .unwrap();
            } else {
                runner.load(i as u32, t.view()).unwrap();
            }
        }
        let x_in = Tensor::f32(
            vec![batch as usize, pixels as usize, width as usize],
            lcg((batch * pixels * width) as usize, &mut seed),
        );
        let ins = if pre > 0 {
            vec![
                Tensor::f32(
                    vec![batch as usize, pre as usize, width as usize],
                    lcg((batch * pre * width) as usize, &mut seed),
                ),
                x_in,
            ]
        } else {
            vec![x_in.clone(), x_in]
        };
        let want = run(&g, &weights, 0, &ins).unwrap().pop().unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().pop().unwrap();
        let (gv, wv) = (got.floats().unwrap(), want.floats().unwrap());
        let (mut dot, mut ng, mut nw, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in gv.iter().zip(wv) {
            assert!(a.is_finite());
            dot += f64::from(a) * f64::from(b);
            ng += f64::from(a) * f64::from(a);
            nw += f64::from(b) * f64::from(b);
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-12);
        let min_cos = if form.name() == "f16" {
            0.99995
        } else {
            0.9995
        };
        assert!(cos >= min_cos, "cos={cos:.8} max_abs={max_abs:.6}");
    }
}
