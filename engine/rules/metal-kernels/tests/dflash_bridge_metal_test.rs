//! Metal lowering, launch-drop, and GPU parity for fused DFlash bridge.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels::{BRIDGE_ENTRIES as ENTRIES, BRIDGE_RULE as RULE};

use tessera_graph::DimName::{Hidden, Vocab};
use tessera_graph::{Act, Bf16, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{self as tl, Backend, Compute, Device, Pins, Plan, Platform, lower};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role, Tensor, Vector};

fn make_port(dims: &[u64], dt: DType) -> Port {
    let exprs: Vec<DimExpr> = dims.iter().map(|&n| n.into()).collect();
    Port {
        role: Role::Tokens,
        ty: TensorType::new(exprs, dt),
    }
}

fn make_weight(model: &Model, name: &str, dims: &[u64], dt: DType) -> Tensor {
    model.weight(&[PathSeg::Field(name.into())], make_port(dims, dt).ty)
}

fn shape_to(x: &Tensor, dims: &[u64]) -> Tensor {
    let exprs: Vec<DimExpr> = dims.iter().map(|&n| DimExpr::from(n)).collect();
    x.reshape(exprs)
}

fn cat_axis1(a: &Tensor, b: &Tensor) -> Tensor {
    let flip = |t: &Tensor| t.permute(&[0, 2, 1]);
    flip(&flip(a).concat(&flip(b)))
}

fn slice_blk(x: &Tensor, p: u64, b: u64, w: u64, start: u64) -> Tensor {
    shape_to(
        &shape_to(x, &[p, b, w]).slice(1, start, b - 1),
        &[p * (b - 1), w],
    )
}

fn tile_tail(x: &Tensor, p: u64, b: u64, k: u64, w: u64) -> Tensor {
    shape_to(&slice_blk(x, p, b, w, 1), &[p * (b - 1), 1, w]).expand(1, k)
}

fn sig_gate(a: &Tensor, b: &Tensor, bias: &Vector, v: &Tensor) -> Tensor {
    a.add(b).add_vector(bias).act(Act::Sigmoid).mul(v)
}

fn to_bf16(shape: Vec<usize>, vals: &[f32]) -> IT {
    let raw: Vec<u8> = vals
        .iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect();
    IT::from_bytes(shape, DType::Bf16, &raw)
}

fn as_f32(t: &IT) -> IT {
    if t.dtype() == DType::Bf16 {
        IT::f32(t.shape.to_vec(), t.view().to_f32().unwrap())
    } else {
        t.clone()
    }
}

fn build_case(kind: usize, dt: DType) -> Graph {
    let (p, b, k, w, h, v) = (2u64, 4u64, 4u64, 16u64, 32u64, 12u64);
    let (pb, pn) = (p * b, p * (b - 1));
    let hid = if matches!(kind, 1 | 4 | 6 | 8) { h } else { w };
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, hid)]);
    let ef = EntryKind::Forward;
    let out = match kind {
        0 => {
            let [pr, tok] = m.entry(ef, [make_port(&[pb, w], dt), make_port(&[pb], DType::U32)]);
            let cb = make_weight(&m, "cb", &[v, w], dt);
            let a0 = shape_to(&cb.gather(&tok), &[p, b, w]).slice(1, 0u64, 1u64);
            let tail = shape_to(&pr.rms(1e-5), &[p, b, w]).slice(1, 1u64, b - 1);
            cat_axis1(&a0.scale(0.5), &tail)
        }
        1 => {
            let [x] = m.entry(ef, [make_port(&[pb, h], dt)]);
            x.mul(&x.rms(1e-5)).mean(1)
        }
        2 => {
            let pp = make_port(&[pb, w], dt);
            let [q, s, vv] = m.entry(ef, [pp.clone(), pp.clone(), pp]);
            let bi = Vector::of(make_weight(&m, "bias", &[w], dt));
            sig_gate(
                &slice_blk(&q, p, b, w, 1),
                &slice_blk(&s, p, b, w, 0),
                &bi,
                &slice_blk(&vv, p, b, w, 0),
            )
        }
        3 => {
            let pk = make_port(&[pn, k, w], dt);
            let [q, s, vv] = m.entry(ef, [make_port(&[pb, w], dt), pk.clone(), pk]);
            let bi = Vector::of(make_weight(&m, "bias", &[w], dt));
            sig_gate(&tile_tail(&q, p, b, k, w), &s, &bi, &vv)
        }
        4 => {
            let [raw, rm, dl] = m.entry(
                ef,
                [
                    make_port(&[pb, h], dt),
                    make_port(&[pb, 1], dt),
                    make_port(&[pn, h], dt),
                ],
            );
            let r3 = shape_to(&raw, &[p, b, h]);
            let rt = slice_blk(&rm, p, b, 1, 1).expand(1, h);
            let t = shape_to(&r3.slice(1, 1u64, b - 1), &[pn, h]).add(&rt.mul(&dl));
            cat_axis1(&r3.slice(1, 0u64, 1u64), &shape_to(&t, &[p, b - 1, h]))
        }
        5 => {
            let [bt, ca] = m.entry(
                ef,
                [
                    make_port(&[pb], DType::U32),
                    make_port(&[pn * k], DType::U32),
                ],
            );
            let cb = make_weight(&m, "cb", &[v, w], dt);
            let a0 = shape_to(&cb.gather(&bt), &[p, b, w]).slice(1, 0u64, 1u64);
            let rh = shape_to(&cb.gather(&ca), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
            let j = cat_axis1(&shape_to(&a0.expand(1, k), &[p, 1, k * w]), &rh);
            shape_to(&j, &[pn, k, w]).scale(0.75)
        }
        6 => {
            let [raw, rm, dl] = m.entry(
                ef,
                [
                    make_port(&[pb, h], dt),
                    make_port(&[pb, 1], dt),
                    make_port(&[pn, k, h], dt),
                ],
            );
            let nw = Norm::of(make_weight(&m, "nw", &[h], dt));
            let rt = tile_tail(&rm, p, b, k, 1).expand(2, h);
            tile_tail(&raw, p, b, k, h)
                .add(&rt.mul(&dl))
                .rms_norm(&nw, 1e-5)
        }
        7 => {
            let pk = make_port(&[pn, k, w], dt);
            let [x, y] = m.entry(ef, [pk.clone(), pk]);
            x.matmul_rows(&y)
        }
        _ => {
            let [x, ca] = m.entry(
                ef,
                [make_port(&[pn, k, h], dt), make_port(&[pn * k], DType::U32)],
            );
            let hd = make_weight(&m, "head", &[v, h], dt);
            x.matmul_rows(&shape_to(&hd.gather(&ca), &[pn, k, h]))
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn run_plan(plan: Plan, wts: &[IT], ins: &[IT], cfg: &tessera_lower::Settings) -> Vec<f32> {
    let mut runner = tessera_run::open(plan, cfg).unwrap();
    for (i, w) in wts.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = ins.iter().map(IT::view).collect();
    runner.run(&views).unwrap()[0].view().to_f32().unwrap()
}

fn metal_dev(pins: Pins) -> Device {
    Device::default()
        .on(Platform::preset("metal", "applegpu_g15s").unwrap())
        .pinned(pins)
        .with_compute(Compute::Bf16)
        .without("batched_metal")
}

/// Verifies Metal bridge entries, launch drop, and quantized heads.
#[test]
fn dflash_bridge_metal() {
    assert!(
        tl::module::faults()
            .iter()
            .all(|f| !f.contains("dflash_bridge_metal"))
    );
    assert_eq!(tl::knob_faults(), Vec::<String>::new());
    assert_eq!(
        tl::module::bare_bounds(
            include_str!("../src/dflash_bridge_metal.metal"),
            Backend::Metal
        ),
        0
    );
    let mut metals = tessera_run_device::testing::runs();
    metals.retain(|s| s.gpu() == Some(Backend::Metal));
    let mut rng = Noise(13579);
    let mut draw = |shape: &[usize], dt: DType| {
        let vals: Vec<f32> = (0..shape.iter().product())
            .map(|_| rng.draw() * 0.5)
            .collect();
        if dt == DType::Bf16 {
            to_bf16(shape.to_vec(), &vals)
        } else {
            IT::f32(shape.to_vec(), vals)
        }
    };
    let tok = IT::u32(vec![8], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let mut cand_v: Vec<u32> = (0..24).map(|i| i % 12).collect();
    cand_v[3] = 77;
    let cand = IT::u32(vec![24], cand_v);
    for (dt, form, tol) in [
        (DType::F32, F32_FORM as &'static dyn Load, 1e-4f32),
        (DType::Bf16, BF16_FORM, 6e-2f32),
    ] {
        let pins = Pins::all(form).activations(form).outputs(form);
        let data = [
            (
                vec![draw(&[12, 16], dt)],
                vec![draw(&[8, 16], dt), tok.clone()],
            ),
            (vec![], vec![draw(&[8, 32], dt)]),
            (
                vec![draw(&[16], dt)],
                vec![draw(&[8, 16], dt), draw(&[8, 16], dt), draw(&[8, 16], dt)],
            ),
            (
                vec![draw(&[16], dt)],
                vec![
                    draw(&[8, 16], dt),
                    draw(&[6, 4, 16], dt),
                    draw(&[6, 4, 16], dt),
                ],
            ),
            (
                vec![],
                vec![draw(&[8, 32], dt), draw(&[8, 1], dt), draw(&[6, 32], dt)],
            ),
            (vec![draw(&[12, 16], dt)], vec![tok.clone(), cand.clone()]),
            (
                vec![draw(&[32], dt)],
                vec![draw(&[8, 32], dt), draw(&[8, 1], dt), draw(&[6, 4, 32], dt)],
            ),
            (vec![], vec![draw(&[6, 4, 16], dt), draw(&[6, 4, 16], dt)]),
            (
                vec![draw(&[12, 32], dt)],
                vec![draw(&[6, 4, 32], dt), cand.clone()],
            ),
        ];
        for (idx, (wts, ins)) in data.into_iter().enumerate() {
            let g = build_case(idx, dt);
            let pl = lower(&g, 0, &[], &metal_dev(pins.clone())).unwrap();
            assert!(
                pl.steps
                    .iter()
                    .any(|s| s.rule == RULE && s.kernel.name() == ENTRIES[idx])
            );
            let fw: Vec<IT> = wts.iter().map(as_f32).collect();
            let fi: Vec<IT> = ins.iter().map(as_f32).collect();
            let want = run(&build_case(idx, DType::F32), &fw, 0, &fi).unwrap();
            for cfg in &metals {
                let d = Device::guess(cfg)
                    .pinned(pins.clone())
                    .with_compute(Compute::Bf16)
                    .without("batched_metal");
                let got = run_plan(lower(&g, 0, &[], &d).unwrap(), &wts, &ins, cfg);
                assert!(
                    got.iter().all(|v| v.is_finite())
                        && max_abs_diff(&got, want[0].floats().unwrap()) <= tol
                );
            }
        }
    }
    let (i4, fp8) = (named("int4_g32").unwrap(), named("fp8_g128").unwrap());
    for (qform, h) in [(i4, 96u64), (fp8, 128u64)] {
        let (pn, k, v) = (4u64, 4u64, 16u64);
        let mut cv: Vec<u32> = (0..(pn * k) as u32).map(|i| i % v as u32).collect();
        cv[3] = v as u32 + 55;
        let cd = IT::u32(vec![(pn * k) as usize], cv);
        let rw: Vec<f32> = (0..(v * h) as usize).map(|_| rng.draw() * 0.5).collect();
        let rx: Vec<f32> = (0..(pn * k * h) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let make_g = |dt| {
            let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
            let [x, c] = m.entry(
                EntryKind::Forward,
                [make_port(&[pn, k, h], dt), make_port(&[pn * k], DType::U32)],
            );
            let hd = make_weight(&m, "head", &[v, h], dt);
            m.finish([(
                Role::Logits,
                &x.matmul_rows(&shape_to(&hd.gather(&c), &[pn, k, h])),
            )])
        };
        let ws = vec![v as usize, h as usize];
        let xs = vec![pn as usize, k as usize, h as usize];
        let want = run(
            &make_g(DType::F32),
            &[IT::f32(ws.clone(), qform.roundtrip(&rw))],
            0,
            &[IT::f32(xs.clone(), rx.clone()), cd.clone()],
        )
        .unwrap();
        let (wi, xf, xbf) = (
            IT::f32(ws, rw),
            IT::f32(xs.clone(), rx.clone()),
            to_bf16(xs, &rx),
        );
        for (dt, form, tol) in [
            (DType::F32, F32_FORM as &'static dyn Load, 1e-4f32),
            (DType::Bf16, BF16_FORM, 8e-2f32),
        ] {
            let p = Pins::all(form)
                .activations(form)
                .outputs(form)
                .pin("head", qform);
            let cg = make_g(dt);
            let pl = lower(&cg, 0, &[], &metal_dev(p.clone())).unwrap();
            assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, ENTRIES[8]));
            for cfg in &metals {
                let d = Device::guess(cfg)
                    .pinned(p.clone())
                    .with_compute(Compute::Bf16);
                let xi = if dt == DType::Bf16 {
                    xbf.clone()
                } else {
                    xf.clone()
                };
                let got = run_plan(
                    lower(&cg, 0, &[], &d).unwrap(),
                    std::slice::from_ref(&wi),
                    &[xi, cd.clone()],
                    cfg,
                );
                assert!(
                    got.iter().all(|v| v.is_finite())
                        && max_abs_diff(&got, want[0].floats().unwrap()) <= tol
                );
            }
        }
    }
    // Verify max rn_warps on GPU.
    let mut r_rn = Noise(24680);
    let mut draw_f32 = |shape: &[usize]| {
        let vals: Vec<f32> = (0..shape.iter().product())
            .map(|_| r_rn.draw() * 0.5)
            .collect();
        IT::f32(shape.to_vec(), vals)
    };
    for cfg in &metals {
        let mut d = Device::guess(cfg)
            .pinned(Pins::all(F32_FORM).activations(F32_FORM).outputs(F32_FORM))
            .with_compute(Compute::Bf16)
            .without("batched_metal");
        d.knobs.parse("dflash_bridge_metal:rn_warps=32").unwrap();
        let g6 = build_case(6, DType::F32);
        let wts = vec![draw_f32(&[32])];
        let ins = vec![draw_f32(&[8, 32]), draw_f32(&[8, 1]), draw_f32(&[6, 4, 32])];
        let want = run(&g6, &wts, 0, &ins).unwrap();
        let got = run_plan(lower(&g6, 0, &[], &d).unwrap(), &wts, &ins, cfg);
        assert!(
            got.iter().all(|v| v.is_finite())
                && max_abs_diff(&got, want[0].floats().unwrap()) <= 1e-4
        );
    }
}
