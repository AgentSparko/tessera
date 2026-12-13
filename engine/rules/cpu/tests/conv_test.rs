//! CPU JIT and lockstep near and 1x1 conv parity tests.

use tessera_cpu as _;
use tessera_graph::{Act, DType, Dim, DimName::Rows, Graph, Op, PathSeg, Port, Row, Stage};
use tessera_graph::{TensorType, Weight as GraphWeight};
use tessera_interp::Tensor;
use tessera_lower::form::{F16_FORM, F32_FORM, Load as Stored, Weight};
use tessera_lower::{Device, Pick, Pins, Settings, lower};
use tessera_testkit::graphs::{Near, linear, near, push_node};
use tessera_testkit::{Noise, max_abs_diff};

fn draw(noise: &mut Noise, n: usize) -> Vec<f32> {
    (0..n).map(|_| noise.draw() * 0.35).collect()
}

fn add_epi(mut g: Graph, act: Act, resid: bool) -> Graph {
    let mat = g.entries[0].outputs.last().unwrap().node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let bt = TensorType::new(vec![ty.shape.0.last().unwrap().clone()], DType::F32);
    let wid = g.weights.len() as u32;
    g.weights.push(GraphWeight {
        path: vec![PathSeg::Field("b".into())],
        ty: bt.clone(),
    });
    let b = push_node(&mut g, Op::Weight(wid), vec![], bt);
    let add = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![mat, b],
        ty.clone(),
    );
    let mut out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(act)])),
        vec![add],
        ty.clone(),
    );
    if resid {
        let port = g.entries[0].inputs.len() as u32;
        let role = g.entries[0].inputs[0].role;
        g.entries[0].inputs.push(Port {
            role,
            ty: ty.clone(),
        });
        let r = push_node(&mut g, Op::Input { entry: 0, port }, vec![], ty.clone());
        out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![out, r], ty);
    }
    g.entries[0].outputs.last_mut().unwrap().node = out;
    g
}

fn verify(
    g: &Graph,
    rows: u64,
    wi: usize,
    form: &'static dyn Stored,
    ws: &[Tensor],
    ins: &[Tensor],
    tol: f32,
) {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let pins = if form.name() == "f32" {
        Pins::default()
    } else {
        Pins::default().pin("w", form)
    };
    let plan = lower(
        g,
        0,
        &[(Rows, rows)],
        &Device::guess(&settings).pinned(pins),
    )
    .unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "cpu_near_tiled"));
    let want = tessera_interp::run(g, ws, 0, ins).unwrap().pop().unwrap();
    let feeds: Vec<_> = ins.iter().map(Tensor::view).collect();
    let packed = (form.name() != "f32").then(|| form.pack(ws[wi].floats().unwrap()));
    for mut r in [
        tessera_run::open(plan.clone(), &settings).unwrap(),
        tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
    ] {
        for (at, w) in ws.iter().enumerate() {
            if at == wi
                && let Some(ref p) = packed
            {
                r.load_weight(at as u32, &Weight::Packed(form, p.clone()))
                    .unwrap();
            } else {
                r.load(at as u32, w.view()).unwrap();
            }
        }
        let got = r.run(&feeds).unwrap().pop().unwrap();
        let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(off < tol, "cpu_near_tiled {}: off={off:e}", form.name());
    }
}

#[test]
fn cpu_conv_parity() {
    let mut noise = Noise(421);
    for (w, resid, form, tol) in [
        (3usize, false, F32_FORM, 1e-4f32),
        (16, true, F16_FORM, 2e-2),
    ] {
        let spec = Near {
            max_rows: 4,
            pixels: 16,
            taps: 9,
            width: w as u64,
            pre_pixels: 0,
            bf16_y: false,
        };
        let g = add_epi(near(&spec), Act::Silu, resid);
        let id_v = (0..144)
            .map(|i| if i == 0 { 20.0 } else { (i % 16) as f32 })
            .collect();
        let wp = form.pack(&draw(&mut noise, w * 9 * w));
        let ws = vec![
            Tensor::f32(vec![16, 9], id_v),
            Tensor::f32(vec![w, 9 * w], form.unpack_all(&wp)),
            Tensor::f32(vec![w], draw(&mut noise, w)),
        ];
        let x = Tensor::f32(vec![2, 16, w], draw(&mut noise, 2 * 16 * w));
        let mut ins = vec![x.clone(), x];
        if resid {
            ins.push(Tensor::f32(vec![2, 16, w], draw(&mut noise, 2 * 16 * w)));
        }
        verify(&g, 2, 1, form, &ws, &ins, tol);
    }
    let g1 = add_epi(linear(&[Dim::bounded(Rows, 32)], 32, 16), Act::Silu, false);
    let ws1 = vec![
        Tensor::f32(vec![16, 32], draw(&mut noise, 512)),
        Tensor::f32(vec![16], draw(&mut noise, 16)),
    ];
    let in1 = vec![Tensor::f32(vec![19, 32], draw(&mut noise, 608))];
    verify(&g1, 19, 0, F32_FORM, &ws1, &in1, 1e-4);

    // Narrow N=8 pass and Bias + Sigmoid fusion (one2one_cv3.*.2).
    let g8 = add_epi(linear(&[Dim::bounded(Rows, 32)], 32, 8), Act::Silu, false);
    let ws8 = vec![
        Tensor::f32(vec![8, 32], draw(&mut noise, 256)),
        Tensor::f32(vec![8], draw(&mut noise, 8)),
    ];
    verify(&g8, 19, 0, F32_FORM, &ws8, &in1, 1e-4);

    let gsig = add_epi(
        linear(&[Dim::bounded(Rows, 32)], 32, 80),
        Act::Sigmoid,
        false,
    );
    let ws_sig = vec![
        Tensor::f32(vec![80, 32], draw(&mut noise, 80 * 32)),
        Tensor::f32(vec![80], draw(&mut noise, 80)),
    ];
    verify(&gsig, 19, 0, F32_FORM, &ws_sig, &in1, 1e-4);

    // Zero-copy K-blocked near (cin=64, k=576) and dense (k=512, m=300 > ROW_TILE).
    let spec64 = Near {
        max_rows: 4,
        pixels: 16,
        taps: 9,
        width: 64,
        pre_pixels: 0,
        bf16_y: false,
    };
    let g64 = add_epi(near(&spec64), Act::Silu, false);
    let id64 = (0..144)
        .map(|i| if i % 17 == 0 { 20.0 } else { (i % 16) as f32 })
        .collect();
    let ws64 = vec![
        Tensor::f32(vec![16, 9], id64),
        Tensor::f32(vec![64, 576], draw(&mut noise, 64 * 576)),
        Tensor::f32(vec![64], draw(&mut noise, 64)),
    ];
    let x64 = Tensor::f32(vec![2, 16, 64], draw(&mut noise, 2 * 16 * 64));
    verify(&g64, 2, 1, F32_FORM, &ws64, &[x64.clone(), x64], 2e-4);

    let gd = add_epi(
        linear(&[Dim::bounded(Rows, 320)], 512, 48),
        Act::Silu,
        false,
    );
    let wsd = vec![
        Tensor::f32(vec![48, 512], draw(&mut noise, 48 * 512)),
        Tensor::f32(vec![48], draw(&mut noise, 48)),
    ];
    let ind = vec![Tensor::f32(vec![300, 512], draw(&mut noise, 300 * 512))];
    verify(&gd, 300, 0, F32_FORM, &wsd, &ind, 2e-4);
}

#[test]
fn cpu_ops_parity() {
    use tessera_graph::{DimExpr, Entry, EntryKind, Output, Role, View};
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let dev = Device::guess(&settings);
    let mut noise = Noise(913);
    let run_both = |g: &Graph,
                    sizes: &[(tessera_graph::DimName, u64)],
                    rule: &str,
                    ins: &[Tensor],
                    tol: f32| {
        let plan = lower(g, 0, sizes, &dev).unwrap();
        assert!(
            plan.steps.iter().any(|s| s.rule == rule),
            "missing {rule}: {:?}",
            plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
        );
        let want = tessera_interp::run(g, &[], 0, ins).unwrap().pop().unwrap();
        let feeds: Vec<_> = ins.iter().map(Tensor::view).collect();
        for mut r in [
            tessera_run::open(plan.clone(), &settings).unwrap(),
            tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
        ] {
            let got = r.run(&feeds).unwrap().pop().unwrap();
            let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(off < tol, "{rule}: off={off:e}");
        }
    };

    let wrap = |g: &mut Graph, ins: Vec<TensorType>, node| {
        let inputs = ins
            .into_iter()
            .map(|ty| Port {
                role: Role::Logits,
                ty,
            })
            .collect();
        let outputs = vec![Output {
            role: Role::Logits,
            node,
        }];
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs,
        });
    };

    // Softmax [37, 400] with wide dynamic range.
    let f = |d: &[DimExpr]| TensorType::new(d.to_vec(), DType::F32);
    let mut gsm = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let xt = f(&[Rows.into(), 400u64.into()]);
    let xi = push_node(
        &mut gsm,
        Op::Input { entry: 0, port: 0 },
        vec![],
        xt.clone(),
    );
    let out = push_node(
        &mut gsm,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![xi],
        xt.clone(),
    );
    wrap(&mut gsm, vec![xt], out);
    let sm_in = Tensor::f32(
        vec![37, 400],
        (0..37 * 400)
            .map(|i| {
                if i % 97 == 0 {
                    -200.0
                } else {
                    noise.draw() * 6.0
                }
            })
            .collect(),
    );
    run_both(&gsm, &[(Rows, 37)], "cpu_softmax", &[sm_in], 1e-5);

    // Batched matmul [2, 48, 32] @ [2, 40, 32]^T.
    let mut gbm = Graph::new(vec![Dim::bounded(Rows, 4)]);
    let xbt = f(&[Rows.into(), 48u64.into(), 32u64.into()]);
    let wbt = f(&[Rows.into(), 40u64.into(), 32u64.into()]);
    let obt = f(&[Rows.into(), 48u64.into(), 40u64.into()]);
    let xb = push_node(
        &mut gbm,
        Op::Input { entry: 0, port: 0 },
        vec![],
        xbt.clone(),
    );
    let wb = push_node(
        &mut gbm,
        Op::Input { entry: 0, port: 1 },
        vec![],
        wbt.clone(),
    );
    let ob = push_node(&mut gbm, Op::Matmul, vec![xb, wb], obt);
    wrap(&mut gbm, vec![xbt, wbt], ob);
    let bm_x = Tensor::f32(vec![2, 48, 32], draw(&mut noise, 2 * 48 * 32));
    let bm_w = Tensor::f32(vec![2, 40, 32], draw(&mut noise, 2 * 40 * 32));
    run_both(&gbm, &[(Rows, 2)], "cpu_batched", &[bm_x, bm_w], 1e-4);

    // Concat (cpu_join) + Slice + Permute (cpu_strided).
    let mut gv = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let at = f(&[Rows.into(), 16u64.into()]);
    let bt = f(&[Rows.into(), 24u64.into()]);
    let ct = f(&[Rows.into(), 40u64.into()]);
    let ai = push_node(&mut gv, Op::Input { entry: 0, port: 0 }, vec![], at.clone());
    let bi = push_node(&mut gv, Op::Input { entry: 0, port: 1 }, vec![], bt.clone());
    let cat = push_node(&mut gv, Op::View(View::Concat), vec![ai, bi], ct);
    let slice = View::Slice {
        axis: 1,
        start: 8u64.into(),
        len: 24u64.into(),
    };
    let sl = push_node(&mut gv, Op::View(slice), vec![cat], bt.clone());
    let pm = push_node(
        &mut gv,
        Op::View(View::Permute(vec![1, 0])),
        vec![sl],
        f(&[24u64.into(), Rows.into()]),
    );
    wrap(&mut gv, vec![at, bt], pm);
    let va = Tensor::f32(vec![37, 16], draw(&mut noise, 37 * 16));
    let vb = Tensor::f32(vec![37, 24], draw(&mut noise, 37 * 24));
    run_both(&gv, &[(Rows, 37)], "cpu_view", &[va, vb], 1e-6);
}
