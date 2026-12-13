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

fn add_epi(mut g: Graph, resid: bool) -> Graph {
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
    let silu = Stage::Act(Act::Silu);
    let mut out = push_node(&mut g, Op::Row(Row(vec![silu])), vec![add], ty.clone());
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
        let g = add_epi(near(&spec), resid);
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
    let g1 = add_epi(linear(&[Dim::bounded(Rows, 32)], 32, 16), false);
    let ws1 = vec![
        Tensor::f32(vec![16, 32], draw(&mut noise, 512)),
        Tensor::f32(vec![16], draw(&mut noise, 16)),
    ];
    let in1 = vec![Tensor::f32(vec![19, 32], draw(&mut noise, 608))];
    verify(&g1, 19, 0, F32_FORM, &ws1, &in1, 1e-4);
}
