//! Selection and GPU parity tests for the ROCm router GEMV.

use tessera_attention as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, PathSeg, Port, Role, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

fn rdna35_plat() -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "gfx1151".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 << 10,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 64 << 30,
    })
}

fn rocm_settings() -> Option<tessera_lower::Settings> {
    (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
}

#[test]
fn rocm_route_gemv_parity() {
    let dev = Device::default()
        .on(rdna35_plat())
        .pinned(Pins::all(BF16_FORM));
    let gpu = rocm_settings();
    let mut rng = Noise(91);
    for (rows, experts, hidden, top_k, swi_n) in [
        (1usize, 256usize, 2048usize, 8usize, 128usize),
        (4, 256, 2048, 8, 128),
        (1, 128, 1024, 4, 0),
    ] {
        let scaled = swi_n > 0;
        let m = Model::new(vec![
            Dim::fixed(Rows, rows as u64),
            Dim::fixed(Hidden, hidden as u64),
            Dim::fixed(Experts, experts as u64),
            Dim::fixed(TopK, top_k as u64),
        ]);
        let [h] = m.entry(
            EntryKind::Step,
            [Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
        );
        let decl = |name: &str, out: DimExpr| {
            Linear::declare(
                &m,
                &mut vec![PathSeg::Field(name.into())],
                &[Hidden.into(), out],
            )
        };
        let router = decl("router", Experts.into());
        let scale = scaled.then(|| decl("scale", 1u64.into()));
        let swi_w = scaled.then(|| {
            let n = DimExpr::Const(swi_n as u64);
            (decl("sg", n.clone()), decl("su", n))
        });
        let (scores, sr) = (h.matmul(&router), scale.as_ref().map(|s| h.matmul(s)));
        let swi = swi_w
            .as_ref()
            .map(|(sg, su)| h.matmul(sg).act(Act::Silu).mul(&h.matmul(su)));
        let probs = scores.softmax();
        let ids = probs.top_k(TopK);
        let gates = probs.take(&ids).unit_sum();
        let rg = match (sr, swi) {
            (Some(s), Some(sw)) => {
                let g_out = s.expand(1, TopK).mul(&gates);
                m.finish([
                    (Role::Logits, &gates),
                    (Role::Tokens, &ids),
                    (Role::Logits, &g_out),
                    (Role::Logits, &sw),
                ])
            }
            _ => m.finish([(Role::Logits, &gates), (Role::Tokens, &ids)]),
        };
        let plan = lower(&rg, 0, &[], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            plan.steps[0].kernel.name(),
            "rocm_route_gemv",
            "names={names:?}"
        );
        assert!(!names.contains(&"rocm_gemv_bf16"), "names={names:?}");
        assert!(!names.contains(&"rocm_bf16_swiglu"), "names={names:?}");
        let Some(settings) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::guess(settings).pinned(Pins::all(BF16_FORM));
        let lp = lower(&rg, 0, &[], &live_dev).unwrap();
        assert_eq!(lp.steps[0].kernel.name(), "rocm_route_gemv");
        assert!(
            !lp.steps
                .iter()
                .any(|s| s.kernel.name() == "rocm_bf16_swiglu")
        );
        let mut runner = open(lp, settings).unwrap();
        let mut load = |id: u32, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            let b = BF16_FORM.pack(&(0..n).map(|_| rng.draw() * 0.4).collect::<Vec<_>>());
            runner
                .load_weight(id, &Weight::Packed(BF16_FORM, b.clone()))
                .unwrap();
            Tensor::f32(shape, BF16_FORM.unpack_all(&b))
        };
        let mut w_refs = vec![load(0, vec![experts, hidden])];
        if scaled {
            w_refs.push(load(1, vec![1, hidden]));
            w_refs.push(load(2, vec![swi_n, hidden]));
            w_refs.push(load(3, vec![swi_n, hidden]));
        }
        let x = Tensor::f32(
            vec![rows, hidden],
            (0..rows * hidden).map(|_| rng.draw() * 0.4).collect(),
        );
        let want = tessera_interp::run(&rg, &w_refs, 0, std::slice::from_ref(&x)).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        assert_eq!(
            got[1].view().to_u32().unwrap(),
            want[1].view().to_u32().unwrap()
        );
        assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
        if scaled {
            assert!(max_abs_diff(got[2].floats().unwrap(), want[2].floats().unwrap()) < 1e-4);
            assert!(max_abs_diff(got[3].floats().unwrap(), want[3].floats().unwrap()) < 1e-4);
        }
    }
}
