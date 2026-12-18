//! Lowering and CUDA parity tests for MXFP4 MoE rules.

use tessera_cuda_ds41 as _;
use tessera_cuda_relu2 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

mod moe;

use moe::{MoeParity, check_moe_parity, clamped_ffn, moe_down_graph, with_bias_out};
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins, named};
use tessera_lower::{Compute, Device, Weight, lower};
use tessera_rule_cases::testing::cuda::{mx_dev, pack_wt};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::picked_ffn;
use tessera_testkit::{Noise, cosine_f32};

#[test]
fn ds41_mx4_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let plain = picked_ffn(256, [8, 4, 576, 576], false, false);
    let clamped = clamped_ffn(256, [8, 4, 576, 576], 10.0);
    let g1 = mx_dev("sm_121", mx4, Compute::Bf16);
    for (g, rows, want) in [
        (&plain, 16u64, "ds41_mx4_gemm_bm64_bf16"),
        (&plain, 128, "ds41_mx4_gemm_bf16"),
        (&clamped, 16, "ds41_mx4_gu_bm64_bf16"),
        (&clamped, 128, "ds41_mx4_gu_bf16"),
    ] {
        let plan = lower(g, 0, &[(Rows, rows)], &g1).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "ds41_mx4_quant")
        );
        let last = plan.steps.last().unwrap();
        assert_eq!(last.rule, "cuda_grouped_mx4", "rows={rows}");
        assert_eq!(last.kernel.source().entry(), want, "rows={rows}");
    }
    let p_lo = lower(&clamped, 0, &[(Rows, 4)], &g1).unwrap();
    assert!(!p_lo.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    let p_ex = lower(
        &clamped,
        0,
        &[(Rows, 16)],
        &mx_dev("sm_121", mx4, Compute::Exact),
    )
    .unwrap();
    assert!(!p_ex.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    let p_90 = lower(
        &clamped,
        0,
        &[(Rows, 16)],
        &mx_dev("sm_90", mx4, Compute::Bf16),
    )
    .unwrap();
    assert!(!p_90.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
}

#[test]
fn ds41_mx4_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = picked_ffn(80, [8, 4, 576, 576], false, false);
    let probe = lower(&g0, 0, &[(Rows, 16)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    if plat.mxfp8_tile().is_none() {
        return;
    }
    let mx4 = named("mxfp4").unwrap();
    let (rows, exps, topk, k, n) = (75usize, 8usize, 4usize, 576usize, 576usize);
    let mut rng = Noise(0x4141_4D58);
    let x_raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
    let x_bf = Tensor::f32(vec![rows, k], BF16_FORM.roundtrip(&x_raw));
    let counts = [0usize, 1, 63, 64, 65, 107, 0, 0];
    let raw_ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    let mut mixed = vec![0u32; raw_ids.len()];
    for (i, &id) in raw_ids.iter().enumerate() {
        mixed[(i * 73) % raw_ids.len()] = id;
    }
    let ids = Tensor::u32(vec![rows, topk], mixed);
    let (wg_r, wg) = pack_wt(mx4, vec![exps, n, k], &mut rng);
    let (wu_r, wu) = pack_wt(mx4, vec![exps, n, k], &mut rng);
    for (g, fused) in [
        (picked_ffn(80, [8, 4, 576, 576], false, false), false),
        (picked_ffn(80, [8, 4, 576, 576], true, false), true),
        (clamped_ffn(80, [8, 4, 576, 576], 10.0), true),
    ] {
        let (ref_w, dev_w): (Vec<Tensor>, Vec<&Weight>) = if fused {
            (vec![wg_r.clone(), wu_r.clone()], vec![&wg, &wu])
        } else {
            (vec![wg_r.clone()], vec![&wg])
        };
        let want = run(&g, &ref_w, 0, &[x_bf.clone(), ids.clone()]).unwrap();
        for bm in [64u32, 128] {
            let mut dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM))
                .with_compute(Compute::Bf16);
            dev.knobs
                .parse(&format!("cuda_grouped_mx4:bm={bm}"))
                .unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps.last().unwrap().rule, "cuda_grouped_mx4");
            let mut exe = open(plan, &settings).unwrap();
            for (i, w) in dev_w.iter().enumerate() {
                exe.load_weight(i as u32, w).unwrap();
            }
            let got = exe.run(&[x_bf.view(), ids.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.999, "mx4 fused={fused} bm={bm} cos={cos}");
        }
    }
}

#[test]
fn ds41_pmx4_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_lo = moe_down_graph(640, [32, 6, 512, 576], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let has = |r, k| {
        lower(&g_lo, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == k)
    };
    assert!(has(1, "ds41_pmx4_gu") && has(1, "ds41_pmx4_dmix"));
    assert!(has(5, "ds41_pmx4_grp") && has(5, "ds41_pmx4_dgrp"));
    let has_e =
        |p: &tessera_lower::Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let p64 = lower(&g_lo, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(
        p64.steps
            .iter()
            .filter(|s| s.kernel.name() == "ds41_mx4_quant")
            .count(),
        1
    );
    assert!(has_e(&p64, "ds41_mx4_gu_q_bm64") && has_e(&p64, "ds41_mx4_dmres_sq_bf16"));
    let p640 = lower(&g_lo, 0, &[(Rows, 640)], &dev).unwrap();
    assert!(has_e(&p640, "ds41_mx4_guq_bn96") && has_e(&p640, "ds41_mx4_dmres_sq_bf16"));
    let p_add = lower(&with_bias_out(g_lo.clone(), 512), 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(p_add.steps.last().unwrap().kernel.name(), "ds41_mx4_dmix");
    assert_eq!(p_add.steps.len(), p64.steps.len());
    let g_real = moe_down_graph(384, [384, 6, 5120, 576], 10.0);
    let has_r = |r, k| {
        lower(&g_real, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == k)
    };
    assert!(
        has_r(1, "ds41_pmx4_dmix")
            && has_r(5, "ds41_pmx4_dgrp")
            && has_r(96, "ds41_pmx4_dgrp_tc")
            && has_r(384, "ds41_mx4_dmix")
    );
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let p0 = lower(
        &moe_down_graph(16, [8, 4, 128, 128], 10.0),
        0,
        &[(Rows, 2)],
        &Device::guess(&s),
    )
    .unwrap();
    let plat = open(p0, &s).unwrap().platform();
    let mut rng = Noise(0x504D_5834);
    #[rustfmt::skip]
    let cases = [(1usize, 16u64, 6u64, 512u64, 576u64, 10.0f32, true), (1, 16, 6, 1024, 576, 10.0, false),
        (5, 16, 6, 512, 576, 10.0, true), (5, 8, 6, 1024, 576, 0.0, false),
        (1, 16, 6, 1024, 576, 10.0, true), (5, 8, 6, 1024, 576, 10.0, true),
        (64, 16, 6, 512, 576, 10.0, true), (64, 16, 6, 512, 576, 10.0, false),
        (192, 16, 6, 512, 576, 10.0, true), (192, 16, 6, 512, 576, 10.0, false)];
    for (rows, ex, tk, hid, ffn, lim, bf16) in cases {
        let add_b = rows >= 64;
        let g = {
            let base = moe_down_graph(256, [ex, tk, hid, ffn], lim);
            if add_b {
                with_bias_out(base, hid)
            } else {
                base
            }
        };
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(mx4).activations(io).outputs(io));
        if rows >= 64 {
            if plat.mxfp8_tile().is_none() {
                continue;
            }
            d = d.with_compute(Compute::Bf16);
        }
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        let want_rule = if rows >= 64 {
            "cuda_grouped_mx4"
        } else {
            "cuda_ds41_pmx4"
        };
        assert!(plan.steps.iter().any(|st| st.rule == want_rule));
        let min_cos = if rows >= 64 || bf16 { 0.998 } else { 0.99999 };
        let cfg = MoeParity {
            dims: [rows, ex as usize, tk as usize, hid as usize, ffn as usize],
            bf16,
            add_b,
            hot: false,
            min_cos,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("rows={rows} bf16={bf16}"),
        );
    }
}
