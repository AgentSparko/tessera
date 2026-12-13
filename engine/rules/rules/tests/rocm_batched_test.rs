//! Selection and live ROCm parity for `rocm_batched`.

use tessera_rules as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Entry, EntryKind, Graph, Op, Output, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32};

fn batched_ir(b: u64, n: u64, k: u64) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 512)]);
    let xt = TensorType::new(vec![b.into(), Rows.into(), k.into()], DType::F32);
    let wt = TensorType::new(vec![b.into(), n.into(), k.into()], DType::F32);
    let yt = TensorType::new(vec![b.into(), Rows.into(), n.into()], DType::F32);
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], xt.clone());
    let w = push_node(&mut g, Op::Input { entry: 0, port: 1 }, vec![], wt.clone());
    let y = push_node(&mut g, Op::Matmul, vec![x, w], yt);
    let pt = |ty| Port {
        role: Role::Logits,
        ty,
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![pt(xt), pt(wt)],
        outputs: vec![Output {
            role: Role::Logits,
            node: y,
        }],
    });
    g
}

#[test]
fn rocm_batched_selection() {
    let plat = Platform::preset("rocm", "gfx1151").unwrap();
    let g = batched_ir(2, 128, 400);
    for (act, want_entry) in [
        (None, "rocm_batched_f32_r32"),
        (Some(F16_FORM), "rocm_batched_f16_r64"),
        (Some(BF16_FORM), "rocm_batched_bf16_r64"),
    ] {
        let pins = act.map_or_else(Pins::default, |f| Pins::default().activations(f).outputs(f));
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, 400)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "rocm_batched")
            .expect("rocm_batched step");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("fixed source");
        };
        assert_eq!(entry, want_entry);
    }
}

#[test]
fn rocm_batched_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let probe = batched_ir(2, 32, 32);
    let plat = open(
        lower(&probe, 0, &[(Rows, 32)], &Device::guess(&settings)).unwrap(),
        &settings,
    )
    .unwrap()
    .platform();
    let mut rng = Noise(0xB47C_4ED0);
    let mut fill = |n| (0..n).map(|_| rng.draw() * 0.4).collect::<Vec<_>>();
    for &(form, b, m, n, k) in &[
        (F32_FORM, 2u64, 400u64, 400u64, 64u64),
        (F32_FORM, 2, 400, 128, 400),
        (F16_FORM, 2, 400, 400, 64),
        (F16_FORM, 2, 400, 128, 400),
        (BF16_FORM, 2, 32, 64, 50),
    ] {
        let g = batched_ir(b, n, k);
        let pins = if form.name() == "f32" {
            Pins::default()
        } else {
            Pins::default().activations(form).outputs(form)
        };
        let plan = lower(
            &g,
            0,
            &[(Rows, m)],
            &Device::default().on(plat.clone()).pinned(pins),
        )
        .unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == "rocm_batched"));
        let mut runner = open(plan, &settings).unwrap();
        let x = Tensor::f32(
            vec![b as usize, m as usize, k as usize],
            fill((b * m * k) as usize),
        );
        let w = Tensor::f32(
            vec![b as usize, n as usize, k as usize],
            fill((b * n * k) as usize),
        );
        let want = run(&g, &[], 0, &[x.clone(), w.clone()])
            .unwrap()
            .pop()
            .unwrap();
        let got = runner.run(&[x.view(), w.view()]).unwrap().pop().unwrap();
        let min_cos = if form.name() == "f32" { 0.99999 } else { 0.999 };
        assert!(cosine_f32(got.floats().unwrap(), want.floats().unwrap()) >= min_cos);
    }
}
