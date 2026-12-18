//! Lowering and CUDA parity tests for BN=256 grouped MXFP4 dmix.

use tessera_cuda_ds41 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

mod common;

use common::{MoeParity, check_moe_parity, moe_down_graph, with_bias_out};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::rows as platform_rows;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, NodeId, Op, Row, Stage, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Limits, LowerPlatform, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

fn sm121_dev(form: &'static dyn Load, out: &'static dyn Load) -> Device {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    (p.limits.lanes, p.limits.group_bytes, p.limits.compiler) = (32, 48 * 1024, true);
    p.limits.dynamic_group_bytes = 99 * 1024;
    p.row = platform_rows().into_iter().find(|r| r.mxfp8_tile.is_some());
    Device::default()
        .on(p)
        .pinned(Pins::all(form).activations(BF16_FORM).outputs(out))
        .with_compute(Compute::Bf16)
}

#[test]
fn dmix_bn256_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_wide = moe_down_graph(320, [16, 6, 2048, 576], 10.0);
    let mut dev = sm121_dev(mx4, F32_FORM);
    let has_e =
        |p: &tessera_lower::Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    // Default sm_121 enables resident down_proj (<=2048 rows) and BM=128 guq_bn96.
    let p64_r = lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap();
    assert!(has_e(&p64_r, "ds41_mx4_dmres_sq_f32"));
    let p320_r = lower(&g_wide, 0, &[(Rows, 320)], &dev).unwrap();
    assert!(has_e(&p320_r, "ds41_mx4_guq_bn96") && has_e(&p320_r, "ds41_mx4_dmres_sq_f32"));
    let p2560_r = lower(&g_wide, 0, &[(Rows, 2560)], &dev).unwrap();
    assert!(has_e(&p2560_r, "ds41_mx4_dm256_sq_f32"));
    dev.knobs.parse("cuda_grouped_mx4:dmix_res=0").unwrap();
    let p64 = lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap();
    assert!(has_e(&p64, "ds41_mx4_dmix_sq_bm64_f32"));
    let p256 = lower(&g_wide, 0, &[(Rows, 256)], &dev).unwrap();
    assert!(has_e(&p256, "ds41_mx4_dm256_sq_f32"));
    let mut dev_bn128 = dev.clone();
    dev_bn128
        .knobs
        .parse("cuda_grouped_mx4:dmix_bn256=0")
        .unwrap();
    let p64_b = lower(&g_wide, 0, &[(Rows, 64)], &dev_bn128).unwrap();
    assert!(has_e(&p64_b, "ds41_mx4_dmix_sq_bm64_f32"));
    let p256_b = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn128).unwrap();
    assert!(has_e(&p256_b, "ds41_mx4_dmix_sq_f32"));

    let mut dev_bn96 = sm121_dev(mx4, BF16_FORM);
    dev_bn96.knobs.parse("cuda_grouped_mx4:dmix_res=0").unwrap();
    let p_bn96 = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap();
    let st_bn96 = p_bn96
        .steps
        .iter()
        .find(|st| st.kernel.source().entry() == "ds41_mx4_guq_bn96")
        .expect("missing ds41_mx4_guq_bn96");
    assert_eq!(st_bn96.kernel.needs().dynamic_shared, 77_568);
    dev_bn96.knobs.parse("cuda_grouped_mx4:gu_bn96=0").unwrap();
    assert!(has_e(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap(),
        "ds41_mx4_gu_q"
    ));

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
    let cplat = open(p0, &s).unwrap().platform();
    if cplat.mxfp8_tile().is_none() {
        return;
    }
    let mut rng = Noise(0xE012_2560);
    for (rows, hid, bf16, evict, add_b, bn256) in [
        (64usize, 512u64, false, 2, false, 2),
        (64, 512, true, 2, true, 2),
        (192, 512, false, 2, true, 2),
        (192, 512, true, 0, false, 2),
        (96, 2048, false, 2, true, 2),
        (64, 512, true, 2, true, 0),
        (192, 512, true, 2, true, 0),
        (192, 512, true, 1, true, 0),
    ] {
        let mut g = moe_down_graph(256, [16, 6, hid, 576], 10.0);
        if add_b {
            g = with_bias_out(g, hid);
        }
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(cplat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(io).outputs(io));
        d.knobs.parse("cuda_grouped_mx4:dmix_res=0").unwrap();
        d.knobs
            .parse(&format!("cuda_grouped_mx4:dmix_bn256={bn256}"))
            .unwrap();
        d.knobs
            .parse(&format!("cuda_grouped_mx4:dmix_evict={evict}"))
            .unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        let want_pfx = if bn256 != 0 {
            "ds41_mx4_dm256_"
        } else {
            "ds41_mx4_dmix_"
        };
        assert!(
            plan.steps
                .iter()
                .any(|st| st.kernel.source().entry().starts_with(want_pfx)),
            "rows={rows} hid={hid} bn256={bn256}"
        );
        let cfg = MoeParity {
            dims: [rows, 16, 6, hid as usize, 576],
            bf16,
            add_b,
            hot: false,
            min_cos: 0.998,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("rows={rows} hid={hid} bf16={bf16} evict={evict}"),
        );
    }
    for (rows, hid, bf16) in [(192usize, 512u64, true), (251, 640, false)] {
        let g = moe_down_graph(256, [16, 6, hid, 576], 10.0);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(cplat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(io).outputs(io));
        d.knobs.parse("cuda_grouped_mx4:dmix_res=0").unwrap();
        d.knobs.parse("cuda_grouped_mx4:bm=128").unwrap();
        d.knobs.parse("cuda_grouped_mx4:gu_bn96=1").unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        assert!(has_e(&plan, "ds41_mx4_guq_bn96"));
        let cfg = MoeParity {
            dims: [rows, 16, 6, hid as usize, 576],
            bf16,
            add_b: false,
            hot: false,
            min_cos: 0.998,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("gu_bn96 rows={rows} hid={hid}"),
        );
    }
}

#[test]
fn moe_residual_bf16() {
    use tessera_graph::{Composite, Region};
    use tessera_lower::Site;

    let mx4 = named("mxfp4").unwrap();
    let mut g = with_bias_out(moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
    let add = g.entries[0].outputs[0].node;
    let ty = TensorType::new(vec![Rows.into(), 512u64.into()], DType::F32);
    let out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![add],
        ty,
    );
    g.entries[0].outputs[0].node = out;
    g.regions.push(Region {
        kind: Composite::Moe,
        named: None,
        start: NodeId(0),
        end: NodeId(add.0 + 1),
        inputs: vec![],
        outputs: vec![add],
    });
    let check = |res| {
        let mut dev = sm121_dev(mx4, F32_FORM);
        dev.knobs.parse("cuda_grouped_mx4:dmix_res=0").unwrap();
        dev.pins = Pins::all(mx4)
            .activations(BF16_FORM)
            .outputs(F32_FORM)
            .site(Site::Router, F32_FORM)
            .site(Site::Residual, res);
        let plan = lower(&g, 0, &[(Rows, 256)], &dev).unwrap();
        plan.steps
            .iter()
            .find(|s| s.kernel.source().entry().starts_with("ds41_mx4_dmix_"))
            .unwrap()
            .kernel
            .source()
            .entry()
            .to_string()
    };
    assert_eq!(check(BF16_FORM), "ds41_mx4_dmix_sq_bf16");
    assert_eq!(check(F32_FORM), "ds41_mx4_dmix_sq_f32");
}

#[test]
fn moe_tc_res_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mx4 = named("mxfp4").unwrap();
    let p0 = lower(
        &moe_down_graph(16, [8, 4, 128, 128], 10.0),
        0,
        &[(Rows, 2)],
        &Device::guess(&s),
    )
    .unwrap();
    let cplat = open(p0, &s).unwrap().platform();
    if cplat.mxfp8_tile().is_none() {
        return;
    }
    let mut rng = Noise(0xE016_7C01);
    // Test pmx4 TC (nr<=8 and nr>8) plus dmres and gu_q_bm256.
    for (rows, ex, hid, bf16, hot, want_gu, want_dn) in [
        (
            6usize,
            16usize,
            512usize,
            true,
            false,
            "ds41_pmx4_grp_tc",
            "ds41_pmx4_dgrp_tc",
        ),
        (
            6,
            16,
            1024,
            false,
            false,
            "ds41_pmx4_grp_tc",
            "ds41_pmx4_dgrp_tc",
        ),
        (
            12,
            16,
            512,
            true,
            true,
            "ds41_pmx4_grp_tc",
            "ds41_pmx4_dgrp_tc",
        ),
        (
            12,
            16,
            512,
            false,
            true,
            "ds41_pmx4_grp_tc",
            "ds41_pmx4_dgrp_tc",
        ),
        (
            64,
            16,
            512,
            true,
            false,
            "ds41_mx4_gu_q_bm64",
            "ds41_mx4_dmres_sq_bf16",
        ),
        (
            320,
            16,
            512,
            true,
            false,
            "ds41_mx4_guq_bm256",
            "ds41_mx4_dmres_sq_bf16",
        ),
        (
            320,
            16,
            512,
            false,
            false,
            "ds41_mx4_guq_bm256",
            "ds41_mx4_dmres_sq_f32",
        ),
    ] {
        let (tk, ffn) = (6usize, 576usize);
        let g = moe_down_graph(320, [ex as u64, tk as u64, hid as u64, ffn as u64], 10.0);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(cplat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(io).outputs(io));
        d.knobs.parse("cuda_ds41_pmx4:tc=1").unwrap();
        d.knobs.parse("cuda_ds41_pmx4:gu_tc=1").unwrap();
        d.knobs.parse("cuda_ds41_pmx4:gu_max_rpe=6").unwrap();
        d.knobs.parse("cuda_ds41_pmx4:dmix_max_rpe=6").unwrap();
        d.knobs.parse("cuda_grouped_mx4:min_rpe=6").unwrap();
        d.knobs.parse("cuda_grouped_mx4:dmix_res=1").unwrap();
        d.knobs.parse("cuda_grouped_mx4:bm128_rpe=49").unwrap();
        d.knobs.parse("cuda_grouped_mx4:bm256_rpe=112").unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|st| st.kernel.source().entry() == want_gu),
            "missing {want_gu} for rows={rows}"
        );
        assert!(
            plan.steps
                .iter()
                .any(|st| st.kernel.source().entry() == want_dn),
            "missing {want_dn} for rows={rows}"
        );
        let cfg = MoeParity {
            dims: [rows, ex, tk, hid, ffn],
            bf16,
            add_b: false,
            hot,
            min_cos: 0.998,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("rows={rows} bf16={bf16} hot={hot}"),
        );
    }
}
