//! Fused CUDA iHC pre-mix/head-mix and RMSNorm lowering and parity checks.

use tessera_cuda_kernels as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{DimName::Rows, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cache, Device, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::graphs::{hc_pre_cases, hc_pre_norm, hc_pre_padded};
use tessera_testkit::{cosine_f32, max_abs_diff};

#[test]
fn hc_pre_lowers() {
    fn ks(g: &Graph, dev: &Device) -> Vec<String> {
        let st = lower(g, 0, &[], dev).unwrap().steps;
        st.iter().map(|s| s.kernel.name().into()).collect()
    }
    for chip in ["sm_120", "sm_121"] {
        let p = Platform::preset("cuda", chip).unwrap();
        let df = Device::guess(&Settings::default()).on(p.clone());
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
        let db = Device::guess(&Settings::default()).pinned(pins).on(p);
        for dev in [&df, &db] {
            for (r, d) in [(1, 3072), (6, 3072), (64, 3072), (4, 5120)] {
                let g0 = hc_pre_norm(r, 4, d, false, false, false);
                let g1 = hc_pre_norm(r, 4, d, true, false, false);
                assert_eq!(ks(&g0, dev), ["cuda_hc_pre_norm"]);
                assert_eq!(ks(&g1, dev), ["cuda_hc_head_norm"]);
            }
        }
        for c in [6usize, 80] {
            let g = hc_pre_norm(4, c as u64, 256, false, false, false);
            let st = lower(&g, 0, &[], &df).unwrap().steps;
            assert_eq!(st.len(), 1);
            assert_eq!(st[0].kernel.name(), "cuda_hc_pre_norm");
            assert_eq!(st[0].kernel.needs().group_bytes, (8 + c) * 4);
        }
        for g in [
            hc_pre_norm(4, 4, 256, false, true, false),
            hc_pre_norm(4, 4, 30, false, false, false),
            hc_pre_norm(1, 20_000, 16, false, false, false),
        ] {
            assert!(ks(&g, &df).iter().all(|k| k != "cuda_hc_pre_norm"));
        }
    }
}

#[test]
fn hc_pre_parity() {
    let Some(s) = cuda_settings() else { return };
    for (bf16, form, mad, cos) in [
        (false, F32_FORM, 2e-4, 0.999999),
        (true, BF16_FORM, 3e-2, 0.9998),
    ] {
        let dev = Device::guess(&s).pinned(Pins::all(form).activations(form));
        for (g, ins, refs) in hc_pre_cases(bf16) {
            let plan = lower(&g, 0, &[], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = open(plan, &s).unwrap().run(&vs).unwrap();
            for (gt, wt) in got.iter().zip(run(&g, &[], 0, &refs).unwrap()) {
                let (gv, wv) = (gt.view().to_f32().unwrap(), wt.floats().unwrap());
                assert!(gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 0.1));
                assert!(max_abs_diff(&gv, wv) <= mad && cosine_f32(&gv, wv) >= cos);
            }
        }
    }
    let dev = Device::guess(&s).pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let (g, mut cache) = (
        hc_pre_norm(8, 4, 3072, false, false, true),
        Cache::default(),
    );
    let plan = cache
        .upto(&g, 0, &[(Rows, 8)], &[Rows], &dev)
        .unwrap()
        .0
        .clone();
    assert_eq!(plan.steps.len(), 1);
    let mut rt = open(plan, &s).unwrap();
    for active in [1usize, 5] {
        let (sf, pad) = hc_pre_padded(active, 8, 3072);
        let pv: Vec<_> = pad.iter().map(Tensor::view).collect();
        rt.bind(Rows, active as u32);
        for (gt, wt) in rt
            .run(&pv)
            .unwrap()
            .iter()
            .zip(&run(&g, &[], 0, &sf).unwrap())
        {
            let (gv, wv) = (gt.view().to_f32().unwrap(), wt.floats().unwrap());
            assert!(max_abs_diff(&gv[..wv.len()], wv) <= 3e-2, "active={active}");
        }
    }
}
