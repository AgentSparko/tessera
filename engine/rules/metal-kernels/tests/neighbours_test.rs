//! Parity tests for Metal 3x3 neighbours MMA kernel.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::Dim;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, DType, Graph, Op, PathSeg, Port, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, Load as Stored, Weight};
use tessera_lower::{Backend, Device, Pins, Platform, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{Near, near, push_node};
use tessera_testkit::{Noise, graphs, max_abs_diff};

#[test]
fn neighbours_metal_matches_cpu() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal)) else {
        return;
    };
    let mut noise = Noise(131);
    let cases: [(usize, usize, usize, &'static dyn Stored, f32); 6] = [
        (37, 64, 2, F32_FORM, 1e-3),
        (19, 12, 2, F32_FORM, 1e-3),
        (40, 32, 3, BF16_FORM, 2e-1),
        (25, 20, 2, BF16_FORM, 2e-1),
        (32, 64, 2, FP8_FORM, 1.5),
        (11, 3, 2, F32_FORM, 1e-3),
    ];
    for (pixels, width, seqs, w_form, tol) in cases {
        let g = graphs::neighbours(&[Dim::bounded(Seqs, 4)], [pixels as u64, 9, width as u64]);
        let ids = Tensor::f32(
            vec![pixels, 9],
            (0..pixels * 9)
                .map(|i| ((i / 9 + i % 9) % (pixels + 2)) as f32)
                .collect(),
        );
        let w = Tensor::f32(
            vec![width, 9 * width],
            (0..width * 9 * width).map(|_| noise.draw()).collect(),
        );
        let x = Tensor::f32(
            vec![seqs, pixels, width],
            (0..seqs * pixels * width).map(|_| noise.draw()).collect(),
        );
        let weights = [ids.clone(), w.clone()];
        let want = run(&g, &weights, 0, &[x.clone(), x.clone()]).unwrap();
        let pins = if w_form.name() == "f32" {
            Pins::default()
        } else {
            Pins::default().pin("w", w_form)
        };
        let dev = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Seqs, seqs as u64)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"neighbours_metal"),
            "p={pixels} w={width} {}: {names:?}",
            w_form.name()
        );
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, ids.view()).unwrap();
        runner.load(1, w.view()).unwrap();
        let got = runner.run(&[x.view(), x.view()]).unwrap();
        let diff = max_abs_diff(got[1].floats().unwrap(), want[1].floats().unwrap());
        assert!(
            diff < tol,
            "p={pixels} w={width} {}: diff={diff}",
            w_form.name()
        );
    }
}

#[derive(Clone, Copy)]
enum NearEpi {
    None,
    Add,
    Bias(bool),
    BiasAdd(bool),
    BiasSilu,
    BiasSiluAdd,
}

struct NearCase {
    form: &'static dyn Stored,
    batch: u64,
    pixels: u64,
    pre: u64,
    width: u64,
    taps: u64,
    epi: NearEpi,
    rule: &'static str,
    tol: f32,
}

fn attach_epilogue(mut g: Graph, epi: NearEpi) -> Graph {
    let mat = g.entries[0].outputs.last().unwrap().node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let add_b = |g: &mut Graph, x| {
        let b_ty = TensorType::new(vec![ty.shape.0.last().unwrap().clone()], DType::F32);
        let id = g.weights.len() as u32;
        g.weights.push(tessera_graph::Weight {
            path: vec![PathSeg::Field("b".into())],
            ty: b_ty.clone(),
        });
        let b = push_node(g, Op::Weight(id), Vec::new(), b_ty);
        push_node(g, Op::Row(Row(vec![Stage::Add])), vec![x, b], ty.clone())
    };
    let add_r = |g: &mut Graph, x| {
        let port = g.entries[0].inputs.len() as u32;
        let role = g.entries[0].inputs[0].role;
        g.entries[0].inputs.push(Port {
            role,
            ty: ty.clone(),
        });
        let r = push_node(g, Op::Input { entry: 0, port }, Vec::new(), ty.clone());
        push_node(g, Op::Row(Row(vec![Stage::Add])), vec![x, r], ty.clone())
    };
    g.entries[0].outputs.last_mut().unwrap().node = match epi {
        NearEpi::None => mat,
        NearEpi::Add => add_r(&mut g, mat),
        NearEpi::Bias(_) => add_b(&mut g, mat),
        NearEpi::BiasAdd(_) => {
            let biased = add_b(&mut g, mat);
            add_r(&mut g, biased)
        }
        NearEpi::BiasSilu => {
            let biased = add_b(&mut g, mat);
            push_node(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                vec![biased],
                ty,
            )
        }
        NearEpi::BiasSiluAdd => {
            let biased = add_b(&mut g, mat);
            let act = push_node(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                vec![biased],
                ty.clone(),
            );
            add_r(&mut g, act)
        }
    };
    g
}

fn build_near(batch: u64, pixels: u64, pre: u64, width: u64, taps: u64, epi: NearEpi) -> Graph {
    let base = near(&Near {
        max_rows: batch,
        pixels,
        taps,
        width,
        pre_pixels: pre,
        bf16_y: false,
    });
    attach_epilogue(base, epi)
}

fn draw_vec(noise: &mut Noise, n: usize) -> Vec<f32> {
    (0..n).map(|_| noise.draw() * 0.4).collect()
}

fn causal_near_ids(pixels: usize, pre: usize, taps: usize) -> Tensor {
    let limit = (pre + pixels) as i32;
    let mut vals = Vec::with_capacity(pixels * taps);
    for p in 0..pixels as i32 {
        for t in 0..taps as i32 {
            let idx = pre as i32 + p - (taps as i32 - 1 - t);
            vals.push(if (0..limit).contains(&idx) {
                idx as f32
            } else {
                (limit + 3) as f32
            });
        }
    }
    Tensor::f32(vec![pixels, taps], vals)
}

#[test]
fn near_metal_selection() {
    let plat = Platform::preset("metal", "applegpu_g15s").unwrap();
    let specs: [(&'static dyn Stored, [u64; 5], &str, &str); 7] = [
        (
            F16_FORM,
            [1, 4, 6, 96, 7],
            "near_metal_f16",
            "near32x32_f16",
        ),
        (
            F16_FORM,
            [8, 32, 6, 96, 7],
            "near_metal_f16",
            "near64x32_f16",
        ),
        (
            F16_FORM,
            [8, 128, 6, 192, 7],
            "near_metal_f16",
            "near32x64_f16",
        ),
        (F32_FORM, [1, 16, 4, 64, 3], "near_metal", "near32x32_f32"),
        (F32_FORM, [4, 32, 4, 64, 3], "near_metal", "near64x32_f32"),
        (BF16_FORM, [1, 16, 4, 64, 3], "near_metal", "near32x32_bf16"),
        (BF16_FORM, [4, 32, 4, 64, 3], "near_metal", "near64x32_bf16"),
    ];
    for (form, [batch, pixels, pre, width, taps], rule, want_entry) in specs {
        let g = build_near(batch, pixels, pre, width, taps, NearEpi::Bias(false));
        let pins = if form.name() == "f32" {
            Pins::default()
        } else {
            Pins::default().pin("w", form)
        };
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, batch)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == rule)
            .unwrap_or_else(|| panic!("missing {rule} for {want_entry}: {names:?}"));
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source for {rule}");
        };
        assert_eq!(entry, want_entry);
        assert!(!names.contains(&"map"), "unfused bias: {names:?}");
        assert!(!names.contains(&"join"), "unpeeled concat: {names:?}");
    }
}

#[test]
fn near_metal_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal)) else {
        return;
    };
    let mut noise = Noise(977);
    let f16 = |dims: [u64; 5], epi, tol| NearCase {
        form: F16_FORM,
        batch: dims[0],
        pixels: dims[1],
        pre: dims[2],
        width: dims[3],
        taps: dims[4],
        epi,
        rule: "near_metal_f16",
        tol,
    };
    let full = |form, dims: [u64; 5], epi, tol| NearCase {
        form,
        batch: dims[0],
        pixels: dims[1],
        pre: dims[2],
        width: dims[3],
        taps: dims[4],
        epi,
        rule: "near_metal",
        tol,
    };
    let suite = [
        f16([1, 4, 6, 96, 7], NearEpi::Bias(false), 2e-2),
        f16([1, 37, 2, 64, 3], NearEpi::None, 2e-2),
        f16([2, 37, 6, 96, 7], NearEpi::Bias(true), 2e-2),
        f16([8, 128, 6, 192, 7], NearEpi::Bias(false), 3e-2),
        f16([2, 32, 0, 64, 2], NearEpi::Add, 2e-2),
        f16([2, 67, 4, 192, 3], NearEpi::BiasAdd(false), 2e-2),
        f16([1, 17, 3, 96, 2], NearEpi::BiasAdd(true), 2e-2),
        full(F32_FORM, [1, 19, 4, 64, 3], NearEpi::Bias(false), 1e-3),
        full(F32_FORM, [4, 25, 0, 64, 3], NearEpi::BiasAdd(false), 1e-3),
        full(BF16_FORM, [2, 35, 4, 64, 3], NearEpi::Bias(true), 2e-3),
        f16([1, 25, 0, 3, 9], NearEpi::BiasSilu, 2e-2),
        f16([1, 25, 0, 16, 9], NearEpi::BiasSiluAdd, 2e-2),
        f16([1, 16, 0, 85, 9], NearEpi::BiasSilu, 4e-2),
        full(F32_FORM, [1, 25, 0, 16, 9], NearEpi::BiasSilu, 1e-3),
    ];
    for c in suite {
        let g = build_near(c.batch, c.pixels, c.pre, c.width, c.taps, c.epi);
        let mut pins = Pins::default();
        if c.form.name() != "f32" {
            pins = pins.pin("w", c.form);
        }
        let bias_bf16 = matches!(c.epi, NearEpi::Bias(true) | NearEpi::BiasAdd(true));
        if bias_bf16 {
            pins = pins.pin("b", BF16_FORM);
        }
        let dev = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, c.batch)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&c.rule), "missing {}: {names:?}", c.rule);
        assert!(!names.contains(&"map"), "unfused epilogue: {names:?}");

        let (b, p, pr, w_dim, tp) = (
            c.batch as usize,
            c.pixels as usize,
            c.pre as usize,
            c.width as usize,
            c.taps as usize,
        );
        let k = w_dim * tp;
        let w_packed = c.form.pack(&draw_vec(&mut noise, w_dim * k));
        let mut weights = vec![
            causal_near_ids(p, pr, tp),
            Tensor::f32(vec![w_dim, k], c.form.unpack_all(&w_packed)),
        ];
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, weights[0].view()).unwrap();
        if c.form.name() == "f32" {
            runner.load(1, weights[1].view()).unwrap();
        } else {
            runner
                .load_weight(1, &Weight::Packed(c.form, w_packed))
                .unwrap();
        }
        if matches!(
            c.epi,
            NearEpi::Bias(_) | NearEpi::BiasAdd(_) | NearEpi::BiasSilu | NearEpi::BiasSiluAdd
        ) {
            let b_form: &'static dyn Stored = if bias_bf16 { BF16_FORM } else { F32_FORM };
            let bp = b_form.pack(&draw_vec(&mut noise, w_dim));
            weights.push(Tensor::f32(vec![w_dim], b_form.unpack_all(&bp)));
            if bias_bf16 {
                runner.load_weight(2, &Weight::Packed(b_form, bp)).unwrap();
            } else {
                runner.load(2, weights[2].view()).unwrap();
            }
        }

        let x_body = Tensor::f32(vec![b, p, w_dim], draw_vec(&mut noise, b * p * w_dim));
        let mut ins = if pr > 0 {
            vec![
                Tensor::f32(vec![b, pr, w_dim], draw_vec(&mut noise, b * pr * w_dim)),
                x_body,
            ]
        } else {
            vec![x_body.clone(), x_body]
        };
        if matches!(
            c.epi,
            NearEpi::Add | NearEpi::BiasAdd(_) | NearEpi::BiasSiluAdd
        ) {
            ins.push(Tensor::f32(
                vec![b, p, w_dim],
                draw_vec(&mut noise, b * p * w_dim),
            ));
        }

        let want = run(&g, &weights, 0, &ins).unwrap().pop().unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().pop().unwrap();
        let (gv, wv) = (got.floats().unwrap(), want.floats().unwrap());
        assert!(gv.iter().all(|v| v.is_finite()));
        let diff = max_abs_diff(gv, wv);
        assert!(
            diff < c.tol,
            "{} {b}x{p} w={w_dim} diff={diff:.5} >= {}",
            c.rule,
            c.tol
        );
    }
}

#[test]
fn metal_yolo_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal)) else {
        return;
    };
    let mut noise = Noise(733);
    // Half-precision activation I/O near conv with Bias + SiLU.
    let g = build_near(1, 25, 0, 16, 9, NearEpi::BiasSilu);
    let pins = Pins::default()
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .pin("w", F16_FORM)
        .pin("b", F16_FORM);
    let dev = Device::guess(&settings).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"near_metal_f16"), "{names:?}");
    assert!(!names.contains(&"map"), "unfused bias+silu: {names:?}");
    let wp = F16_FORM.pack(&draw_vec(&mut noise, 16 * 144));
    let bp = F16_FORM.pack(&draw_vec(&mut noise, 16));
    let weights = vec![
        causal_near_ids(25, 0, 9),
        Tensor::f32(vec![16, 144], F16_FORM.unpack_all(&wp)),
        Tensor::f32(vec![16], F16_FORM.unpack_all(&bp)),
    ];
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, weights[0].view()).unwrap();
    runner
        .load_weight(1, &Weight::Packed(F16_FORM, wp))
        .unwrap();
    runner
        .load_weight(2, &Weight::Packed(F16_FORM, bp))
        .unwrap();
    let x = Tensor::f32(vec![1, 25, 16], draw_vec(&mut noise, 25 * 16));
    let want = run(&g, &weights, 0, &[x.clone(), x.clone()])
        .unwrap()
        .pop()
        .unwrap();
    let got = runner.run(&[x.view(), x.view()]).unwrap().pop().unwrap();
    let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
    assert!(diff < 5e-2, "half IO near diff={diff:.5}");
}
