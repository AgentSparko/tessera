//! Plan-row knob scoping for `bf16_multi` SwiGLU and `gdn_ab`.

use tessera_rule_cases::testing::cuda::cuda_host;
use tessera_rule_cases::testing::scope;
use tessera_rules as _;

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Entry, EntryKind, Graph, Op, PathSeg, Port, Role, Row, Select, Stage, TensorType,
    View, Weight as GraphWeight,
};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, Weight};
use tessera_lower::{Compute, Device, Pins, Shape, Source, lower};
use tessera_testkit::graphs::{GdnAb, Swiglu, gdn_ab, linear, push_node, swiglu};
use tessera_testkit::{Noise, max_abs_diff};

#[test]
fn rules_knob_scope() {
    let devs = |arch| {
        let b = Device::default().on(cuda_host(arch, "NVIDIA GB10", 99 * 1024, true, None));
        let p = Pins::all(BF16_FORM).outputs(F32_FORM);
        (
            b.clone().pinned(p.clone()),
            b.pinned(p.activations(BF16_FORM)),
        )
    };
    let ((m, g), (m1, g1)) = (devs("sm_121a"), devs("sm_121"));
    let s = Swiglu {
        k: 2048,
        n: 512,
        max_rows: 16,
        flip: false,
    };
    scope::gt(swiglu(&s), &m, "cuda_bf16_multi:warps=1", [32, 64]);
    let gab = GdnAb {
        k: 2048,
        n: 32,
        max_rows: 16,
    };
    scope::gt(gdn_ab(&gab), &g, "cuda_gdn_ab:warps=8", [256, 128]);
    let pg = lower(&gdn_ab(&gab), 0, &[(Rows, 1)], &g1).unwrap();
    let kg = &pg
        .steps
        .iter()
        .find(|x| x.kernel.name() == "cuda_gdn_ab")
        .unwrap()
        .kernel;
    assert_eq!(kg.shape(), Some(Shape::grid((64, 1), 256)));
    let chk = |gr: &tessera_graph::Graph, r, d: &Device| {
        let p = lower(gr, 0, &[(Rows, r)], &d.clone().favoring("cuda_bf16_multi")).unwrap();
        let k = &p
            .steps
            .iter()
            .find(|x| x.rule == "cuda_bf16_multi")
            .unwrap()
            .kernel;
        let Shape::Grid { threads, .. } = k.shape().unwrap() else {
            unreachable!()
        };
        let Source::Fixed { text, .. } = k.source() else {
            unreachable!()
        };
        (threads, text[Backend::Cuda].contains("BM_UNROLL2 1"))
    };
    let (l2, l6) = (
        linear(&[Dim::bounded(Rows, 16)], 2048, 512),
        linear(&[Dim::bounded(Rows, 16)], 6144, 512),
    );
    assert_eq!(
        (chk(&l2, 4, &m1), chk(&l6, 4, &m1), chk(&l6, 8, &m1)),
        ((128, false), (256, true), (128, false))
    );
    let sw = swiglu(&Swiglu { k: 6144, ..s });
    assert_eq!((chk(&sw, 8, &m1).0, chk(&sw, 8, &g1).0), (128, 256));
}

#[test]
fn yolo_rule_picks() {
    use tessera_interp::Tensor;
    // 1x1 conv with Bias + SiLU on sm_75 and Intel Xe2.
    let mut g1 = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let mat = g1.entries[0].outputs[0].node;
    let ty = g1.nodes[mat.0 as usize].ty.clone();
    let b_ty = TensorType::new(vec![64u64.into()], DType::F32);
    g1.weights.push(GraphWeight {
        path: vec![PathSeg::Field("b".into())],
        ty: b_ty.clone(),
    });
    let wid = g1.weights.len() as u32 - 1;
    let b = push_node(&mut g1, Op::Weight(wid), vec![], b_ty);
    let add = push_node(
        &mut g1,
        Op::Row(Row(vec![Stage::Add])),
        vec![mat, b],
        ty.clone(),
    );
    let silu = Stage::Act(Act::Silu);
    let row = |s| Op::Row(Row(vec![s]));
    g1.entries[0].outputs[0].node = push_node(&mut g1, row(silu.clone()), vec![add], ty);

    let d75 = Device::default()
        .on(Platform::preset("cuda", "sm_75").unwrap())
        .pinned(Pins::default().pin("w", F16_FORM));
    let p75 = lower(&g1, 0, &[(Rows, 64)], &d75).unwrap();
    assert!(p75.steps.iter().any(|s| s.kernel.name() == "fast_mm_f16"));
    assert!(p75.steps.iter().all(|s| s.kernel.name() != "map"));

    let dxe = Device::default()
        .on(Platform::preset("intel", "0xe223").unwrap())
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", BF16_FORM));
    let pxe = lower(&g1, 0, &[(Rows, 64)], &dxe).unwrap();
    assert!(pxe.steps.iter().all(|s| s.kernel.name() != "map"));

    // Depthwise 3x3 conv selection and live parity.
    let f = |d: &[tessera_graph::DimExpr]| TensorType::new(d.to_vec(), DType::F32);
    let mut dw = Graph::new(vec![Dim::bounded(Rows, 2)]);
    let [r, p, t, c]: [tessera_graph::DimExpr; 4] = [Rows.into(), 25.into(), 9.into(), 64.into()];
    let xt = f(&[r.clone(), p.clone(), c.clone()]);
    let it = TensorType::new(vec![p.clone(), t.clone()], DType::U32);
    let (wt, bt) = (f(&[t.clone(), c.clone()]), f(std::slice::from_ref(&c)));
    let gw = |k: &str, ty| GraphWeight {
        path: vec![PathSeg::Field(k.into())],
        ty,
    };
    dw.weights
        .extend([gw("w", wt.clone()), gw("b", bt.clone())]);
    let xi = push_node(&mut dw, Op::Input { entry: 0, port: 0 }, vec![], xt.clone());
    let idn = push_node(&mut dw, Op::Input { entry: 0, port: 1 }, vec![], it.clone());
    let wn = push_node(&mut dw, Op::Weight(0), vec![], wt);
    let bn = push_node(&mut dw, Op::Weight(1), vec![], bt);
    let p1 = push_node(
        &mut dw,
        Op::View(View::Permute(vec![1, 0, 2])),
        vec![xi],
        f(&[p.clone(), r.clone(), c.clone()]),
    );
    let ga = push_node(
        &mut dw,
        Op::Select(Select::Gather),
        vec![p1, idn],
        f(&[p.clone(), t.clone(), r.clone(), c.clone()]),
    );
    let p2t = f(&[r, p, t, c]);
    let p2 = push_node(
        &mut dw,
        Op::View(View::Permute(vec![2, 0, 1, 3])),
        vec![ga],
        p2t.clone(),
    );
    let ml = push_node(&mut dw, row(Stage::Mul), vec![p2, wn], p2t);
    let mn = push_node(&mut dw, Op::Mean(2), vec![ml], xt.clone());
    let sc = push_node(&mut dw, row(Stage::Scale(9.0)), vec![mn], xt.clone());
    let ad = push_node(&mut dw, row(Stage::Add), vec![sc, bn], xt.clone());
    let act = push_node(&mut dw, row(silu), vec![ad], xt.clone());
    let ri = push_node(&mut dw, Op::Input { entry: 0, port: 2 }, vec![], xt.clone());
    let out = push_node(&mut dw, row(Stage::Add), vec![act, ri], xt.clone());
    let pt = |role, ty| Port { role, ty };
    dw.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            pt(Role::Logits, xt.clone()),
            pt(Role::Tokens, it),
            pt(Role::Logits, xt),
        ],
        outputs: vec![tessera_graph::Output {
            role: Role::Logits,
            node: out,
        }],
    });

    for (be, arch, want) in [
        ("cuda", "sm_75", "fast_dwconv_cuda"),
        ("rocm", "gfx1151", "rocm_dwconv"),
        ("metal", "applegpu_g15s", "dwconv_metal"),
        ("intel", "0xe223", "intel_dwconv"),
    ] {
        let dev = Device::default().on(Platform::preset(be, arch).unwrap());
        let p = lower(&dw, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(
            p.steps.iter().any(|s| s.kernel.name() == want),
            "missing {want}"
        );
    }

    let mut noise = Noise(811);
    let mut draw = |n| (0..n).map(|_| noise.draw() * 0.35).collect::<Vec<_>>();
    let x = Tensor::f32(vec![1, 25, 64], draw(25 * 64));
    let resid = Tensor::f32(vec![1, 25, 64], draw(25 * 64));
    let id_v: Vec<u32> = (0..225)
        .map(|i| if i == 0 { u32::MAX } else { (i % 25) as u32 })
        .collect();
    let ids = Tensor::u32(vec![25, 9], id_v);
    let mut run_live = |s: &tessera_lower::Settings,
                        rule,
                        act,
                        form: &'static dyn tessera_lower::form::Load,
                        lock: bool,
                        tol| {
        let mut pins = Pins::default().activations(act).outputs(act);
        if form.name() != "f32" {
            pins = pins.pin("w", form);
            if !lock {
                pins = pins.pin("b", form);
            }
        }
        let p = lower(&dw, 0, &[(Rows, 1)], &Device::guess(s).pinned(pins)).unwrap();
        assert!(
            p.steps
                .iter()
                .any(|st| st.rule == rule || st.kernel.name() == rule),
            "missing {rule}"
        );
        let bf = if lock { F32_FORM } else { form };
        let (wp, bp) = (form.pack(&draw(9 * 64)), bf.pack(&draw(64)));
        let ws = [
            Tensor::f32(vec![9, 64], form.unpack_all(&wp)),
            Tensor::f32(vec![64], bf.unpack_all(&bp)),
        ];
        let ins = [x.clone(), ids.clone(), resid.clone()];
        let want = tessera_interp::run(&dw, &ws, 0, &ins)
            .unwrap()
            .pop()
            .unwrap();
        let mut runners = vec![tessera_run::open(p.clone(), s).unwrap()];
        if lock {
            runners.push(tessera_run_device::testing::lockstep(p, s).unwrap());
        }
        for mut r in runners {
            for (i, (w, pk, f)) in [(0, (&ws[0], &wp, form)), (1, (&ws[1], &bp, bf))] {
                if f.name() == "f32" {
                    r.load(i, w.view()).unwrap();
                } else {
                    r.load_weight(i, &Weight::Packed(f, pk.clone())).unwrap();
                }
            }
            let got = r
                .run(&[x.view(), ids.view(), resid.view()])
                .unwrap()
                .pop()
                .unwrap();
            assert!(max_abs_diff(got.floats().unwrap(), want.floats().unwrap()) < tol);
        }
    };
    let cpu = tessera_lower::Settings {
        backend: tessera_lower::Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    for (form, tol) in [(F32_FORM, 1e-4), (F16_FORM, 2e-2)] {
        run_live(&cpu, "cpu_dwconv", F32_FORM, form, true, tol);
    }
    let find = |be| {
        tessera_run_device::testing::runs()
            .into_iter()
            .find(|s| s.gpu() == Some(be))
    };
    for (be, rule) in [
        (Backend::Metal, "dwconv_metal"),
        (Backend::Cuda, "fast_dwconv_cuda"),
        (Backend::Rocm, "rocm_dwconv"),
    ] {
        if let Some(s) = find(be) {
            run_live(&s, rule, F32_FORM, F32_FORM, false, 1e-3);
            run_live(&s, rule, BF16_FORM, F16_FORM, false, 5e-2);
        }
    }
    if let Some(s) = find(Backend::Cuda) {
        let d = Device::guess(&s).pinned(Pins::default().pin("w", F16_FORM));
        let p = lower(&g1, 0, &[(Rows, 64)], &d).unwrap();
        assert!(p.steps.iter().any(|st| st.kernel.name() == "fast_mm_f16"));
        assert!(p.steps.iter().all(|st| st.kernel.name() != "map"));
        let wp = F16_FORM.pack(&draw(64 * 64));
        let ws = [
            Tensor::f32(vec![64, 64], F16_FORM.unpack_all(&wp)),
            Tensor::f32(vec![64], draw(64)),
        ];
        let gx = Tensor::f32(vec![64, 64], draw(64 * 64));
        let want = tessera_interp::run(&g1, &ws, 0, std::slice::from_ref(&gx))
            .unwrap()
            .pop()
            .unwrap();
        let mut r = tessera_run::open(p, &s).unwrap();
        r.load_weight(0, &Weight::Packed(F16_FORM, wp)).unwrap();
        r.load(1, ws[1].view()).unwrap();
        let got = r.run(&[gx.view()]).unwrap().pop().unwrap();
        assert!(max_abs_diff(got.floats().unwrap(), want.floats().unwrap()) < 3e-2);
    }
}
