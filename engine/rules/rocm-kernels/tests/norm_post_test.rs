//! Unit selection and live ROCm parity for fused post-norm kernels.

use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Knobs, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, Norm};

fn draw(shape: Vec<usize>, bf16: bool, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 1.5).collect();
    let vals = if bf16 {
        BF16_FORM.unpack_all(&BF16_FORM.pack(&raw))
    } else {
        raw
    };
    Tensor::f32(shape, vals)
}

fn build_graph(mode: u8, width: u64) -> tessera_graph::Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Hidden, width)]);
    let w = Norm::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new([Hidden], DType::F32),
    ));
    let eps = 1e-6;
    if mode == 1 {
        let [x] = m.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
        );
        let y = x.scale((width as f32).powf(-0.5)).rms_norm(&w, eps);
        return m.finish([(Role::Logits, &y)]);
    }
    let [x, res] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
        ],
    );
    let sum = res.add(&x.rms_norm(&w, eps));
    let out = if mode == 3 {
        let sc = m.weight(
            &[PathSeg::Field("sc".into())],
            TensorType::new(Vec::<DimExpr>::new(), DType::F32),
        );
        sum.mul(&sc)
    } else {
        sum
    };
    m.finish([(Role::Logits, &out)])
}

fn check_case(mode: u8, rows: u64, width: u64, bf16: bool, rng: &mut Noise) {
    let g = build_graph(mode, width);
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu().is_some())
        .expect("a ROCm run");
    let sizes = [(Rows, rows)];
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut dev = Device::guess(&settings).on(platform);
    if bf16 {
        dev = dev.with_compute(Compute::Bf16).pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
    }
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let want = match mode {
        1 => "rocm_scale_norm",
        2 => "rocm_norm_add",
        _ => "rocm_norm_add_scale",
    };
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&want),
        "mode={mode} expected {want} in {names:?}"
    );

    let mut off = Knobs::default();
    off.parse("rocm_norm_post:enable=0").unwrap();
    let mut dev_off = dev.clone();
    dev_off.set_knobs(&off);
    let plan_off = lower(&g, 0, &sizes, &dev_off).unwrap();
    assert!(
        plan_off.steps.iter().all(|s| s.kernel.name() != want),
        "enable=0 should bypass {want}"
    );

    let (r, w) = (rows as usize, width as usize);
    let mut weights = vec![draw(vec![w], bf16, rng)];
    let mut inputs = vec![draw(vec![r, w], bf16, rng)];
    if mode >= 2 {
        inputs.push(draw(vec![r, w], bf16, rng));
    }
    if mode == 3 {
        weights.push(Tensor::f32(vec![], vec![0.875]));
    }
    let mut runner = open(plan, &settings).unwrap();
    for (i, wt) in weights.iter().enumerate() {
        runner.load(i as u32, wt.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let refs = run(&g, &weights, 0, &inputs).unwrap().remove(0);
    let (got, refs) = (got.floats().unwrap(), refs.floats().unwrap());
    let (cos, diff) = (cosine_f32(got, refs), max_abs_diff(got, refs));
    let tol = if bf16 { 5e-2 } else { 2e-4 };
    assert!(
        cos > 0.9999 && diff < tol,
        "mode={mode} rows={rows} width={width} bf16={bf16}: cos={cos:.6} diff={diff:.6}"
    );
}

#[test]
fn rocm_norm_post_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let mut rng = Noise(0x5eed_9057);
    for mode in [1, 2, 3] {
        check_case(mode, 16, 512, true, &mut rng);
        check_case(mode, 300, 512, true, &mut rng);
        check_case(mode, 300, 1536, true, &mut rng);
        check_case(mode, 300, 512, false, &mut rng);
    }
}
