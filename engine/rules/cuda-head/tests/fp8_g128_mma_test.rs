//! Overflow guard and decline checks for `cuda_fp8_g128_mma`.

use std::slice::from_ref;
use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pins, Platform, form, form::BF16_FORM as BF16, lower};
use tessera_mem::{block::FP8_G128, form::Form};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::linear};

#[test]
fn fp8_mma_guards() {
    let f = form::named("fp8_g128").unwrap();
    let pf = Pins::default().pin("w", f);
    let g = linear(&[Dim::bounded(Rows, 16)], 512, 64);
    for (arch, m) in [("sm_121", 2), ("sm_120", 2), ("sm_90", 4), ("sm_70", 8)] {
        let p = Platform::preset("cuda", arch).unwrap();
        let d = Device::default().on(p).pinned(pf.clone());
        let steps = lower(&g, 0, &[(Rows, m)], &d).unwrap().steps;
        assert!(steps.iter().all(|s| s.kernel.name() != "cuda_fp8_g128_mma"));
    }
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mut rng = Noise(9128);
    for (m, n, k, bf16, spike, wide) in [
        (3, 67, 512, true, false, false),
        (4, 67, 512, false, false, false),
        (9, 67, 512, false, true, false),
        (5, 17, 1024, true, false, false),
        (16, 67, 1536, true, false, false),
        (24, 67, 1024, true, false, false),
        (48, 67, 1024, true, false, false),
        (80, 67, 1024, false, true, false),
        (3, 67, 512, true, false, true),
        (8, 257, 1536, true, true, true),
        (9, 67, 512, false, true, true),
        (16, 257, 1536, true, false, true),
    ] {
        let mut x: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.2).collect();
        if spike {
            for v in x.iter_mut().step_by(128) {
                *v = 9e4;
            }
        }
        let w: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.1).collect();
        let packed = FP8_G128.pack(&w);
        let xt = Tensor::f32(vec![m, k], x);
        let wref = Tensor::f32(vec![n, k], FP8_G128.unpack_all(&packed));
        let g2 = linear(&[Dim::bounded(Rows, 96)], k as u64, n as u64);
        let want = tessera_interp::run(&g2, from_ref(&wref), 0, from_ref(&xt)).unwrap();
        let p = if bf16 {
            pf.clone().activations(BF16)
        } else {
            pf.clone()
        };
        let mut dev = Device::guess(&s).pinned(p);
        if wide {
            dev.knobs.set("cuda_fp8_g128_mma:wide_min_rows", 1).unwrap();
            dev.knobs.set("cuda_fp8_g128_mma:wide_min_ctas", 0).unwrap();
        }
        let plan = lower(&g2, 0, &[(Rows, m as u64)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_fp8_g128_mma")
        );
        let mut r = open(plan, &s).unwrap();
        r.load_weight(0, &form::Weight::Packed(f, packed)).unwrap();
        let got = r.run(&[xt.view()]).unwrap()[0].view().to_f32().unwrap();
        let tol = if bf16 { 2e-2 } else { 2e-3 };
        let ok = |(a, b): (&f32, &f32)| a.is_finite() && (a - b).abs() <= tol * b.abs().max(1.0);
        assert!(got.iter().zip(want[0].floats().unwrap()).all(ok));
    }
}
