//! Lowering and CUDA parity tests for grouped MXFP4 dmix.

use tessera_cuda_ds41 as _;
use tessera_cuda_linear as _;
use tessera_cuda_relu2 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

mod moe;

use moe::{MoeParity, check_moe_parity, moe_down_graph, with_bias_out};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::rows as platform_rows;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, NodeId, Op, Row, Stage, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Limits, LowerPlatform, Plan, lower};
use tessera_rule_cases::testing::cuda::pack_wt;
use tessera_run::{Run, open};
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

fn with_knobs(mut d: Device, ks: &[&str]) -> Device {
    for k in ks {
        d.knobs.parse(k).unwrap();
    }
    d
}

fn cuda_dev(p: &LowerPlatform, pins: Pins, ks: &[&str]) -> Device {
    let d = Device::default()
        .on(p.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    with_knobs(d, ks)
}

fn io_pins(mx4: &'static dyn Load, bf16: bool) -> Pins {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    Pins::all(mx4).activations(io).outputs(io)
}

fn has_entry(p: &Plan, e: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.source().entry() == e)
}

fn count_entry(p: &Plan, e: &str) -> usize {
    p.steps
        .iter()
        .filter(|s| s.kernel.source().entry() == e)
        .count()
}

fn with_cuda(f: impl FnOnce(LowerPlatform, &dyn Fn(Plan) -> Box<dyn Run>)) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = moe_down_graph(16, [8, 4, 128, 128], 10.0);
    let p0 = lower(&g, 0, &[(Rows, 2)], &Device::guess(&s)).unwrap();
    let cplat = open(p0, &s).unwrap().platform();
    if cplat.mxfp8_tile().is_some() {
        f(cplat.into(), &|p| open(p, &s).unwrap());
    }
}

#[test]
fn dmix_bn256_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_wide = moe_down_graph(320, [16, 6, 2048, 576], 10.0);
    let mut dev = sm121_dev(mx4, F32_FORM);
    // Default sm_121 enables resident down_proj (<=2048 rows) and BM=128 guq_bn96.
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap(),
        "ds41_mx4_dmres_sq_f32"
    ));
    let p320_r = lower(&g_wide, 0, &[(Rows, 320)], &dev).unwrap();
    assert!(has_entry(&p320_r, "ds41_mx4_guq_bn96") && has_entry(&p320_r, "ds41_mx4_dmres_sq_f32"));
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 2560)], &dev).unwrap(),
        "ds41_mx4_dm256_sq_f32"
    ));
    dev = with_knobs(dev, &["cuda_grouped_mx4:dmix_res=0"]);
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap(),
        "ds41_mx4_dmix_sq_bm64_f32"
    ));
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev).unwrap(),
        "ds41_mx4_dm256_sq_f32"
    ));
    let dev_b = with_knobs(dev, &["cuda_grouped_mx4:dmix_bn256=0"]);
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev_b).unwrap(),
        "ds41_mx4_dmix_sq_bm64_f32"
    ));
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev_b).unwrap(),
        "ds41_mx4_dmix_sq_f32"
    ));

    let mut dev_bn96 = with_knobs(sm121_dev(mx4, BF16_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
    let p_bn96 = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap();
    let st_bn96 = p_bn96
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96")
        .unwrap();
    assert_eq!(st_bn96.kernel.needs().dynamic_shared, 77_568);
    dev_bn96 = with_knobs(dev_bn96, &["cuda_grouped_mx4:gu_bn96=2"]);
    let p_s3 = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap();
    let st_s3 = p_s3
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96s3")
        .unwrap();
    assert_eq!(st_s3.kernel.needs().dynamic_shared, 97_536);
    assert!(has_entry(
        &lower(
            &moe_down_graph(256, [16, 6, 640, 576], 10.0),
            0,
            &[(Rows, 256)],
            &dev_bn96
        )
        .unwrap(),
        "ds41_mx4_guq_bn96"
    ));
    dev_bn96 = with_knobs(dev_bn96, &["cuda_grouped_mx4:gu_bn96=0"]);
    assert!(has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap(),
        "ds41_mx4_gu_q"
    ));

    with_cuda(|cplat, run_plan| {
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
            let kb = format!("cuda_grouped_mx4:dmix_bn256={bn256}");
            let ke = format!("cuda_grouped_mx4:dmix_evict={evict}");
            let d = cuda_dev(
                &cplat,
                io_pins(mx4, bf16),
                &["cuda_grouped_mx4:dmix_res=0", &kb, &ke],
            );
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
            let pfx = if bn256 != 0 {
                "ds41_mx4_dm256_"
            } else {
                "ds41_mx4_dmix_"
            };
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.source().entry().starts_with(pfx))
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
                run_plan(plan),
                mx4,
                &mut rng,
                cfg,
                &format!("r={rows} h={hid} e={evict}"),
            );
        }
        for (rows, hid, bf16, mode) in [
            (192usize, 512u64, true, 1),
            (251, 640, false, 1),
            (192, 512, true, 2),
            (251, 1024, false, 2),
        ] {
            let g = moe_down_graph(256, [16, 6, hid, 576], 10.0);
            let km = format!("cuda_grouped_mx4:gu_bn96={mode}");
            let d = cuda_dev(
                &cplat,
                io_pins(mx4, bf16),
                &[
                    "cuda_grouped_mx4:dmix_res=0",
                    "cuda_grouped_mx4:bm=128",
                    &km,
                ],
            );
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
            let want = if mode == 2 {
                "ds41_mx4_guq_bn96s3"
            } else {
                "ds41_mx4_guq_bn96"
            };
            assert!(has_entry(&plan, want));
            let cfg = MoeParity {
                dims: [rows, 16, 6, hid as usize, 576],
                bf16,
                add_b: false,
                hot: false,
                min_cos: 0.998,
            };
            check_moe_parity(
                &g,
                run_plan(plan),
                mx4,
                &mut rng,
                cfg,
                &format!("bn96 r={rows} h={hid}"),
            );
        }
    });
}

#[test]
fn moe_residual_bf16() {
    use tessera_graph::{Composite, Region};
    use tessera_lower::Site;
    let mx4 = named("mxfp4").unwrap();
    let mut g = with_bias_out(moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
    let add = g.entries[0].outputs[0].node;
    let ty = TensorType::new(vec![Rows.into(), 512u64.into()], DType::F32);
    g.entries[0].outputs[0].node = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![add],
        ty,
    );
    g.regions.push(Region {
        kind: Composite::Moe,
        named: None,
        start: NodeId(0),
        end: NodeId(add.0 + 1),
        inputs: vec![],
        outputs: vec![add],
    });
    let check = |res| {
        let mut dev = with_knobs(sm121_dev(mx4, F32_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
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
    let mx4 = named("mxfp4").unwrap();
    let ks = [
        "cuda_ds41_pmx4:tc=1",
        "cuda_ds41_pmx4:gu_tc=1",
        "cuda_ds41_pmx4:gu_max_rpe=6",
        "cuda_ds41_pmx4:dmix_max_rpe=6",
        "cuda_grouped_mx4:min_rpe=6",
        "cuda_grouped_mx4:dmix_res=1",
        "cuda_grouped_mx4:bm128_rpe=49",
        "cuda_grouped_mx4:bm256_rpe=112",
    ];
    let (pm_g, pm_d) = ("ds41_pmx4_grp_tc", "ds41_pmx4_dgrp_tc");
    let (res_b, res_f) = ("ds41_mx4_dmres_sq_bf16", "ds41_mx4_dmres_sq_f32");
    with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xE016_7C01);
        // Test pmx4 TC (nr<=8 and nr>8) plus dmres and gu_q_bm256.
        for (rows, hid, bf16, hot, w_gu, w_dn) in [
            (6usize, 512usize, true, false, pm_g, pm_d),
            (6, 1024, false, false, pm_g, pm_d),
            (12, 512, true, true, pm_g, pm_d),
            (12, 512, false, true, pm_g, pm_d),
            (64, 512, true, false, "ds41_mx4_gu_q_bm64", res_b),
            (320, 512, true, false, "ds41_mx4_guq_bm256", res_b),
            (320, 512, false, false, "ds41_mx4_guq_bm256", res_f),
        ] {
            let g = moe_down_graph(320, [16, 6, hid as u64, 576], 10.0);
            let d = cuda_dev(&cplat, io_pins(mx4, bf16), &ks);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
            assert!(has_entry(&plan, w_gu), "missing {w_gu} for rows={rows}");
            assert!(has_entry(&plan, w_dn), "missing {w_dn} for rows={rows}");
            let cfg = MoeParity {
                dims: [rows, 16, 6, hid, 576],
                bf16,
                add_b: false,
                hot,
                min_cos: 0.998,
            };
            check_moe_parity(
                &g,
                run_plan(plan),
                mx4,
                &mut rng,
                cfg,
                &format!("r={rows} b={bf16} h={hot}"),
            );
        }
    });
}

#[test]
fn share_prep_parity() {
    use tessera_graph::{PathSeg, Weight as GWeight};
    use tessera_interp::{Tensor, run};
    use tessera_lower::Source;
    use tessera_testkit::cosine_f32;
    let (mx4, mx8) = (named("mxfp4").unwrap(), named("mxfp8").unwrap());
    let mut g = moe_down_graph(512, [16, 6, 512, 576], 10.0);
    let x = g
        .nodes
        .iter()
        .find_map(|n| (n.op == Op::Matmul).then(|| n.args[0]))
        .unwrap();
    let mut prev = g.entries[0].outputs[0].node;
    let ty = TensorType::new(vec![Rows.into(), 512u64.into()], DType::F32);
    for name in ["ws0", "ws1"] {
        let wi = g.weights.len() as u32;
        let wty = TensorType::new(vec![512u64.into(), 512u64.into()], DType::F32);
        g.weights.push(GWeight {
            path: vec![PathSeg::Field(name.into())],
            ty: wty.clone(),
        });
        let w = push_node(&mut g, Op::Weight(wi), vec![], wty);
        let mm = push_node(&mut g, Op::Matmul, vec![x, w], ty.clone());
        prev = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![prev, mm],
            ty.clone(),
        );
    }
    g.entries[0].outputs[0].node = prev;
    let pins = io_pins(mx4, true).pin("ws0", mx8).pin("ws1", mx8);
    let pf_ks = [
        "cuda_mm_mxfp8_prefill:min_rows_128=128",
        "cuda_mm_mxfp8_prefill:wide_min_rows_128=128",
        "cuda_mm_mxfp8_prefill:min_groups_128=1",
    ];
    let d = with_knobs(sm121_dev(mx4, BF16_FORM).pinned(pins.clone()), &pf_ks);
    let p_off = lower(&g, 0, &[(Rows, 256)], &d).unwrap();
    assert_eq!(
        (
            count_entry(&p_off, "cuda_mxfp8_prep"),
            count_entry(&p_off, "ds41_mx4_quant_bf16")
        ),
        (1, 1)
    );
    let d_on = with_knobs(d, &["cuda_grouped_mx4:share_prep=1"]);
    let p_on = lower(&g, 0, &[(Rows, 251)], &d_on).unwrap();
    assert_eq!(
        (
            count_entry(&p_on, "cuda_mxfp8_prep"),
            count_entry(&p_on, "ds41_mx4_quant_bf16")
        ),
        (1, 0)
    );
    let gu = p_on
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96")
        .unwrap();
    assert!(
        matches!(gu.kernel.source(), Source::Fixed { text, .. } if text[Backend::Cuda].contains("DS41_MX4_TILED_X 1"))
    );
    with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xF004_1234);
        for (rows, bm, bn96) in [
            (251usize, 128u32, 1u32),
            (256, 128, 1),
            (251, 128, 2),
            (256, 128, 2),
            (251, 128, 0),
            (251, 64, 0),
            (320, 256, 0),
        ] {
            let kb = format!("cuda_grouped_mx4:bm={bm}");
            let kg = format!("cuda_grouped_mx4:gu_bn96={bn96}");
            let dc = with_knobs(
                cuda_dev(&cplat, pins.clone(), &pf_ks),
                &["cuda_grouped_mx4:share_prep=1", &kb, &kg],
            );
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dc).unwrap();
            assert_eq!(
                (
                    count_entry(&plan, "cuda_mxfp8_prep"),
                    count_entry(&plan, "ds41_mx4_quant_bf16")
                ),
                (1, 0)
            );
            if bm == 128 {
                let want_gu = match bn96 {
                    2 => "ds41_mx4_guq_bn96s3",
                    1 => "ds41_mx4_guq_bn96",
                    _ => "ds41_mx4_gu_q",
                };
                assert_eq!(count_entry(&plan, want_gu), 1);
            }
            let mut exe = run_plan(plan);
            let (wg_r, wg) = pack_wt(mx4, vec![16, 576, 512], &mut rng);
            let (wu_r, wu) = pack_wt(mx4, vec![16, 576, 512], &mut rng);
            let (wd_r, wd) = pack_wt(mx4, vec![16, 512, 576], &mut rng);
            let (s0_r, s0) = pack_wt(mx8, vec![512, 512], &mut rng);
            let (s1_r, s1) = pack_wt(mx8, vec![512, 512], &mut rng);
            for (i, w) in [&wg, &wu, &wd, &s0, &s1].into_iter().enumerate() {
                exe.load_weight(i as u32, w).unwrap();
            }
            let xr: Vec<f32> = (0..rows * 512).map(|_| rng.draw() * 0.5).collect();
            let ins = vec![
                Tensor::f32(vec![rows, 512], BF16_FORM.roundtrip(&xr)),
                Tensor::u32(
                    vec![rows, 6],
                    (0..rows * 6).map(|i| ((i * 7 + 3) % 16) as u32).collect(),
                ),
                Tensor::f32(
                    vec![rows, 6],
                    (0..rows * 6).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect(),
                ),
            ];
            let want = run(&g, &[wg_r, wu_r, wd_r, s0_r, s1_r], 0, &ins).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = exe.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.998, "share_prep rows={rows} bm={bm} cos={cos}");
        }
    });
}

#[test]
fn dmix_inplace_parity() {
    let mx4 = named("mxfp4").unwrap();
    let make_g = |share: bool| {
        let mut g = with_bias_out(moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
        let add = g.entries[0].outputs[0].node;
        let (mix, b_in) = (
            g.nodes[add.0 as usize].args[0],
            g.nodes[add.0 as usize].args[1],
        );
        let ty = TensorType::new(vec![Rows.into(), 512u64.into()], DType::F32);
        let b_tmp = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Silu)])),
            vec![b_in],
            ty.clone(),
        );
        let out = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![mix, b_tmp],
            ty.clone(),
        );
        g.entries[0].outputs[0].node = if share {
            push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![out, b_tmp], ty)
        } else {
            out
        };
        g
    };
    let find_dm = |p: &Plan| {
        p.steps
            .iter()
            .find(|s| s.kernel.source().entry().starts_with("ds41_mx4_dm"))
            .unwrap()
            .clone()
    };
    let g_leaf = with_bias_out(moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
    let (g_tmp, g_sh) = (make_g(false), make_g(true));
    let d_cp = with_knobs(sm121_dev(mx4, BF16_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
    let p_cp = lower(&g_tmp, 0, &[(Rows, 256)], &d_cp).unwrap();
    let s_cp = find_dm(&p_cp);
    assert!(!s_cp.kernel.overwrites() && s_cp.kernel.launches(&s_cp).len() == 2);
    let d = with_knobs(d_cp, &["cuda_grouped_mx4:fuse_add=2"]);
    let p_ip = lower(&g_tmp, 0, &[(Rows, 256)], &d).unwrap();
    let s_ip = find_dm(&p_ip);
    assert!(
        p_ip.steps.len() == p_cp.steps.len()
            && s_ip.kernel.overwrites()
            && s_ip.kernel.launches(&s_ip).len() == 1
            && s_ip.write == s_ip.reads[0]
    );
    assert!(
        !find_dm(&lower(&g_leaf, 0, &[(Rows, 256)], &d).unwrap())
            .kernel
            .overwrites()
    );
    assert!(
        !find_dm(&lower(&g_sh, 0, &[(Rows, 256)], &d).unwrap())
            .kernel
            .overwrites()
    );
    let d_f32 = with_knobs(
        sm121_dev(mx4, F32_FORM),
        &["cuda_grouped_mx4:dmix_res=0", "cuda_grouped_mx4:fuse_add=2"],
    );
    assert!(
        !find_dm(&lower(&g_tmp, 0, &[(Rows, 256)], &d_f32).unwrap())
            .kernel
            .overwrites()
    );
    with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xF007_55AA);
        for res in [0u32, 1, 2] {
            let kr = format!("cuda_grouped_mx4:dmix_res={res}");
            let dc = cuda_dev(
                &cplat,
                io_pins(mx4, true),
                &["cuda_grouped_mx4:fuse_add=2", &kr],
            );
            let plan = lower(&g_tmp, 0, &[(Rows, 256)], &dc).unwrap();
            assert!(find_dm(&plan).kernel.overwrites());
            let cfg = MoeParity {
                dims: [256, 16, 6, 512, 576],
                bf16: true,
                add_b: true,
                hot: false,
                min_cos: 0.998,
            };
            check_moe_parity(
                &g_tmp,
                run_plan(plan),
                mx4,
                &mut rng,
                cfg,
                &format!("inplace res={res}"),
            );
        }
    });
}

#[test]
fn dmix_res2_parity() {
    let (mx4, k2) = (named("mxfp4").unwrap(), "cuda_grouped_mx4:dmix_res=2");
    let d2 = with_knobs(sm121_dev(mx4, BF16_FORM), &[k2]);
    let chk = |g, d, e| assert!(has_entry(&lower(&g, 0, &[(Rows, 256)], d).unwrap(), e));
    let mg = |r, ex, h, f| moe_down_graph(r, [ex, 6, h, f], 10.0);
    let g = mg(512, 16, 2048, 576);
    let pl = lower(&g, 0, &[(Rows, 256)], &d2).unwrap();
    let st = pl
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_dmr256_sq")
        .unwrap();
    assert_eq!(
        (
            st.kernel.needs().dynamic_shared,
            st.kernel.needs().group_threads
        ),
        (96_768, 512)
    );
    let dr = with_knobs(d2.clone(), &["cuda_grouped_mx4:routed_ffn=0"]);
    let df = with_knobs(sm121_dev(mx4, F32_FORM), &[k2]);
    chk(g.clone(), &dr, "ds41_mx4_dmr256_bf16");
    chk(g, &df, "ds41_mx4_dmres_sq_f32");
    chk(mg(512, 16, 384, 576), &d2, "ds41_mx4_dmres_sq_bf16");
    let pk = lower(&mg(512, 16, 256, 640), 0, &[(Rows, 256)], &d2).unwrap();
    assert!(!has_entry(&pk, "ds41_mx4_dmr256_sq") && !has_entry(&pk, "ds41_mx4_dmres_sq_bf16"));
    with_cuda(|cp, run_p| {
        let (mut rng, pins) = (Noise(0xD256_5120), io_pins(mx4, true));
        for (r, h, f, add_b, hot, rt, gn, ent) in [
            (400, 256, 256, false, true, 1, 2, "ds41_mx4_dmr256_sq"),
            (96, 512, 576, true, false, 1, 1, "ds41_mx4_dmr256_sq"),
            (64, 256, 576, false, true, 0, 1, "ds41_mx4_dmr256_bf16"),
        ] {
            let mut gx = mg(r, 8, h, f);
            if add_b {
                gx = with_bias_out(gx, h);
            }
            let kr = format!("cuda_grouped_mx4:routed_ffn={rt}");
            let kg = format!("cuda_grouped_mx4:dmix_gn={gn}");
            let dc = cuda_dev(&cp, pins.clone(), &[k2, &kr, &kg]);
            let plan = lower(&gx, 0, &[(Rows, r)], &dc).unwrap();
            assert!(has_entry(&plan, ent));
            let dims = [r as usize, 8, 6, h as usize, f as usize];
            let c = MoeParity {
                dims,
                bf16: true,
                add_b,
                hot,
                min_cos: 0.998,
            };
            check_moe_parity(
                &gx,
                run_p(plan),
                mx4,
                &mut rng,
                c,
                &format!("r={r} rt={rt}"),
            );
        }
    });
}
