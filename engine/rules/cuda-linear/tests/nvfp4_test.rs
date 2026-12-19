//! Packed NVFP4 group and row tails.
mod common;

use common::{act_in, assert_close, cuda_gb10, cuda_settings_strict, gpu_out, rand_tensor};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{opt_bf16_x, ref_out};
use tessera_testkit::{Noise, graphs::linear};

#[test]
fn packed_rows() {
    let nv = named("nvfp4").unwrap();
    let device = Device::default().on(cuda_gb10("sm_121"));
    let live = cuda_settings_strict();
    let mut rng = Noise(349);
    let (n, k) = (257, 528);
    let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
    let reference = linear(&[Dim::bounded(Rows, 129)], k as u64, n as u64);
    for bf in [false, true] {
        let g = opt_bf16_x(reference.clone(), bf);
        let mut pins = Pins::default().pin("w", nv);
        if bf {
            pins = pins.outputs(BF16_FORM);
        }
        let d = device.clone().pinned(pins).favoring("cuda_nvfp4_mm");
        for m in [1, 2, 3, 4, 5, 16, 33, 129] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_mm");
            if let Some(set) = &live {
                let vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
                let xs = [act_in(vec![m, k], &vals, bf)];
                let rounded = if bf { BF16_FORM.roundtrip(&vals) } else { vals };
                let f32_input = act_in(vec![m, k], &rounded, false);
                let want = ref_out(&reference, std::slice::from_ref(&w), &[f32_input]);
                let got = gpu_out(plan, set, &[&w], &xs);
                assert_close(&want, &got, 0.9999, if bf { 0.025 } else { 1e-4 }, "nvfp4");
            }
        }
    }
}
