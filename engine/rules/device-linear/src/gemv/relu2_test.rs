use super::relu2::NAME;
use tessera_gpukit::backend::Backend;
use tessera_graph::{Act, Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear_then, with_bf16_x};
use tessera_testkit::{cosine_f32, max_abs_diff};

#[test]
fn rocm_clamped_relu2() {
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let dev = Device::guess(&s);
    if dev.platform.limits.lanes != 32 {
        return;
    }
    let g = linear_then(&[Dim::bounded(Rows, 2)], [3072, 1025], |_, v| {
        let t = v.scale(0.0625).act(Act::Tanh).scale(16.0).act(Act::Relu);
        t.mul(&t)
    });
    let mut w = vec![0.0; 3072 * 1025];
    let mut sums = [0.0; 1025];
    for (i, row) in w.as_chunks_mut::<3072>().0.iter_mut().enumerate() {
        row[0] = (i % 129) as f32 * 0.5 - 16.0;
        row[256] = if i == 0 { 16.0 } else { 0.046875 };
        row[768] = if i == 1 { 512.0 } else { 0.0 };
        sums[i] = row.iter().sum();
    }
    let w = Tensor::f32(vec![1025, 3072], w);
    for (form, g) in [(F32_FORM, g.clone()), (BF16_FORM, with_bf16_x(g))] {
        let x = Tensor::from_bytes(vec![1, 3072], form.dtype(), &form.pack(&[1.0; 3072]));
        let pins = Pins::all(BF16_FORM).activations(form).outputs(form);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev.clone().pinned(pins)).unwrap();
        assert_eq!((plan.steps.len(), plan.steps[0].kernel.name()), (1, NAME));
        let mut runner = tessera_run::open(plan, &s).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap()[0].view().to_f32().unwrap();
        let mut want = form.roundtrip(&sums);
        for v in &mut want {
            *v = (16.0 * (*v / 16.0).clamp(0.0, 8.0).tanh()).powi(2);
        }
        let want = form.roundtrip(&want);
        let (diff, cos) = (max_abs_diff(&got, &want), cosine_f32(&got, &want));
        println!("{} max_abs={diff} cos={cos}", form.name());
        assert!(diff < 1e-4 && cos > 0.99999);
    }
}
