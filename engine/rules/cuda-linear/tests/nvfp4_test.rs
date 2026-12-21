//! Packed NVFP4 group and row tails.
mod common;

use common::{act_in, assert_close, cuda_gb10, cuda_settings_strict, gpu_out, rand_tensor};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{opt_bf16_x, ref_out};
use tessera_testkit::{Noise, graphs::linear};

#[test]
fn packed_rows() {
    exercise(257, 528, None, "cuda_nvfp4_mm");
    exercise(267, 576, Some(0.002), "cuda_nvfp4_pack");
}

#[test]
fn calibration_requires_opt_in() {
    let mut pins = Pins::default().pin("w", named("nvfp4").unwrap());
    let device = Device::default()
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    for (arch, k, scale, enable) in [
        ("sm_121", 64, 0.1, false),
        ("sm_121", 64, 0.0, true),
        ("sm_121", 64, f32::NAN, true),
        ("sm_121", 48, 0.1, true),
        ("sm_90", 64, 0.1, true),
    ] {
        let g = linear(&[Dim::bounded(Rows, 4)], k, 16);
        std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), scale);
        let mut d = device.clone().on(cuda_gb10(arch)).pinned(pins.clone());
        if enable {
            d.knobs.parse("nvfp4:a4=1").unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_mm");
    }
}

fn live_cuda(a4: bool) -> Option<tessera_lower::Settings> {
    cuda_settings_strict().filter(|set| {
        let p = tessera_run::sizer::platform(set);
        let cuda = tessera_gpukit::backend::Backend::Cuda;
        assert!(p.backend == cuda.name() || !tessera_gpukit::testing::gpu_required(cuda));
        p.backend == cuda.name()
            && p.bf16_tile().is_some()
            && (!a4 || matches!(p.arch.as_str(), "sm_120" | "sm_121" | "sm_120a" | "sm_121a"))
    })
}

fn exercise(n: usize, k: usize, scale: Option<f32>, first: &str) {
    let nv = named("nvfp4").unwrap();
    let device = Device::default().on(cuda_gb10("sm_121"));
    let live = live_cuda(scale.is_some());
    let mut rng = Noise(349);
    let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
    let reference = linear(&[Dim::bounded(Rows, 129)], k as u64, n as u64);
    for bf in [false, true] {
        let g = opt_bf16_x(reference.clone(), bf);
        let mut pins = Pins::default().pin("w", nv);
        if bf {
            pins = pins.outputs(BF16_FORM);
        }
        if let Some(v) = scale {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), v);
        }
        let mut d = device.clone().pinned(pins).favoring("cuda_nvfp4_mm");
        d.knobs.parse("nvfp4:a4=1").unwrap();
        let exact = lower(&g, 0, &[(Rows, 16)], &d).unwrap();
        assert_eq!(exact.steps[0].kernel.name(), "cuda_nvfp4_mm");
        if scale.is_some() {
            d = d.with_compute(Compute::Bf16);
        }
        for m in [1, 2, 3, 4, 5, 7, 16, 33, 129] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), first);
            if let Some(set) = &live {
                let mut vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
                vals[..16].fill(0.0);
                let xs = [act_in(vec![m, k], &vals, bf)];
                let mut x = if bf { BF16_FORM.roundtrip(&vals) } else { vals };
                if let Some(v) = scale {
                    let blocks = named("nvfp4_g16").unwrap();
                    x.iter_mut().for_each(|a| *a /= v);
                    x = blocks.roundtrip(&x);
                    x.iter_mut().for_each(|a| *a *= v);
                }
                let f32_input = act_in(vec![m, k], &x, false);
                let want = ref_out(&reference, std::slice::from_ref(&w), &[f32_input]);
                let got = gpu_out(plan, set, &[&w], &xs);
                assert_close(&want, &got, 0.9999, if bf { 0.025 } else { 1e-4 }, "nvfp4");
            }
        }
    }
}

#[test]
fn grouped_projections() {
    use common::{pin_projs, proj_graph};
    use tessera_lower::form::F32_FORM;
    let nv = named("nvfp4").unwrap();
    let mut rng = Noise(79);
    let live = live_cuda(true);
    let mut device = Device::default()
        .on(cuda_gb10("sm_121"))
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    device.knobs.parse("nvfp4:a4=1").unwrap();
    for (ns, scales, siblings) in [
        (&[256, 64, 64, 256][..], &[0.; 4][..], 3),
        (&[256, 256], &[0.002, 0.002], 1),
        (&[256, 256], &[0.002, 0.003], 0),
        (&[255, 256], &[0., 0.], 0),
    ] {
        let g = proj_graph(ns, 256, 0);
        let mut pins = pin_projs(ns.len(), F32_FORM, nv);
        for (i, &v) in scales.iter().enumerate() {
            if v > 0. {
                std::sync::Arc::make_mut(&mut pins.input_scales).insert(format!("proj_{i}"), v);
            }
        }
        let base = device.clone().pinned(pins);
        let multi = common::with_knobs(base.clone(), "nvfp4", &["multi=1"]);
        let weights: Vec<_> = ns
            .iter()
            .map(|&n| rand_tensor(&mut rng, vec![n as usize, 256], 0.125, nv))
            .collect();
        for m in [1, 4, 16, 33] {
            let at = [(Rows, m)];
            let p = lower(&g, 0, &at, &multi).unwrap();
            let mm = p
                .steps
                .iter()
                .filter(|s| s.kernel.name() == "cuda_nvfp4_mm");
            assert_eq!(mm.clone().count(), ns.len() - siblings);
            assert_eq!(mm.map(|s| s.also.len()).sum::<usize>(), siblings);
            if let Some(set) = &live {
                let input = [rand_tensor(&mut rng, vec![m as usize, 256], 1.0, F32_FORM)];
                let ws: Vec<_> = weights.iter().collect();
                let a = gpu_out(lower(&g, 0, &at, &base).unwrap(), set, &ws, &input);
                assert_eq!(gpu_out(p, set, &ws, &input), a);
            }
        }
    }
}
