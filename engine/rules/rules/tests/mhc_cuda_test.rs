//! Fused 4-stream mHC lowering and parity checks.

use tessera_gpukit::platform::Platform;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::graphs::{mhc_block, mhc_cases, mhc_pre};
use tessera_testkit::{cosine_f32, max_abs_diff};

fn kernels(g: &Graph, dev: &Device) -> Vec<String> {
    let plan = lower(g, 0, &[], dev).unwrap();
    plan.steps.iter().map(|s| s.kernel.name().into()).collect()
}

#[test]
fn mhc_block_lowers() {
    let p = Platform::preset("cuda", "sm_121").unwrap();
    let df = Device::guess(&Settings::default()).on(p.clone());
    let db = Device::guess(&Settings::default())
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM))
        .on(p);
    let want = [
        "cuda_mhc_scale_bias",
        "cuda_mhc_pre_norm",
        "cuda_mhc_post_mix",
    ];
    for dev in [&df, &db] {
        for (r, d) in [
            (1, 2560),
            (33, 4096),
            (4, 5120),
            (12288, 4096),
            (32768, 4096),
        ] {
            let ks = kernels(&mhc_block(r, d, 20), dev);
            assert!(
                ks.len() == 3 && want.iter().all(|k| ks.iter().any(|x| x == k)),
                "r={r} d={d} got={ks:?}"
            );
        }
    }
    for s24 in [false, true] {
        assert_eq!(
            kernels(&mhc_pre(8, 256, s24, false, false), &df),
            ["cuda_mhc_pre_mix"]
        );
        assert_eq!(
            kernels(&mhc_pre(8, 256, s24, true, false), &df),
            ["cuda_mhc_pre_norm"]
        );
    }
    let sh = kernels(&mhc_pre(8, 256, true, true, true), &df);
    assert!(
        sh.iter().any(|k| k == "cuda_mhc_pre_mix") && sh.iter().all(|k| k != "cuda_mhc_pre_norm")
    );
    assert!(
        lower(&mhc_pre(4, 30, true, true, false), 0, &[], &df)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != "cuda_mhc")
    );
    let d75 = Device::guess(&Settings::default()).on(Platform::preset("cuda", "sm_75").unwrap());
    assert!(
        lower(&mhc_block(4, 64, 4), 0, &[], &d75)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != "cuda_mhc")
    );
}

#[test]
fn mhc_cuda_parity() {
    let Some(s) = cuda_settings() else {
        return;
    };
    for (bf16, form, mad, cos) in [
        (false, F32_FORM, 2e-4, 0.999999),
        (true, BF16_FORM, 3e-2, 0.9998),
    ] {
        let dev = Device::guess(&s).pinned(Pins::all(form).activations(form));
        for (g, xs) in mhc_cases(bf16) {
            let xf: Vec<_> = xs
                .iter()
                .map(|t| Tensor::f32(t.shape.to_vec(), t.view().to_f32().unwrap()))
                .collect();
            let vs: Vec<_> = xf.iter().map(Tensor::view).collect();
            let got = open(lower(&g, 0, &[], &dev).unwrap(), &s)
                .unwrap()
                .run(&vs)
                .unwrap();
            for (gt, wt) in got.iter().zip(run(&g, &[], 0, &xf).unwrap()) {
                let (gv, wv) = (gt.view().to_f32().unwrap(), wt.floats().unwrap());
                assert!(
                    gv.iter().all(|v| v.is_finite())
                        && max_abs_diff(&gv, wv) <= mad
                        && cosine_f32(&gv, wv) >= cos
                );
            }
        }
    }
}
