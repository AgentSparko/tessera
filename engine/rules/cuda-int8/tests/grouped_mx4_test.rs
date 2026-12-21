//! Lowering and CUDA parity tests for grouped MXFP4 MoE.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, NodeId, Op, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Backend, Compute, Device, Plan, Weight, lower};
use tessera_rule_cases::testing::{cuda, mx4};
use tessera_run::open;
use tessera_testkit::graphs::{picked_ffn, push_node};
use tessera_testkit::{Noise, cosine_f32};

fn sm121_dev(form: &'static dyn Load, out: &'static dyn Load) -> Device {
    cuda::mx_dev("sm_121", form, Compute::Bf16)
        .pinned(Pins::all(form).activations(BF16_FORM).outputs(out))
}

fn moe_cfg(dims: [usize; 5], bf16: bool, add_b: bool, hot: bool) -> mx4::MoeParity {
    mx4::MoeParity {
        dims,
        bf16,
        add_b,
        hot,
        min_cos: 0.998,
    }
}

#[test]
fn ds41_mx4_cuda_parity() {
    let Some((plat, settings)) = mx4::cuda_env() else {
        return;
    };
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
    let (wg_r, wg) = cuda::pack_wt(mx4, vec![exps, n, k], &mut rng);
    let (wu_r, wu) = cuda::pack_wt(mx4, vec![exps, n, k], &mut rng);
    for (g, fused) in [
        (picked_ffn(80, [8, 4, 576, 576], false, false), false),
        (picked_ffn(80, [8, 4, 576, 576], true, false), true),
        (mx4::clamped_ffn(80, [8, 4, 576, 576], 10.0), true),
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
fn dmix_bn256_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_wide = mx4::moe_down_graph(320, [16, 6, 2048, 576], 10.0);
    let mut dev = sm121_dev(mx4, F32_FORM);
    // Default sm_121 enables resident down_proj (<=2048 rows) and BM=128 guq_bn96.
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap(),
        "ds41_mx4_dmres_sq_f32"
    ));
    let p320_r = lower(&g_wide, 0, &[(Rows, 320)], &dev).unwrap();
    assert!(
        mx4::has_entry(&p320_r, "ds41_mx4_guq_bn96")
            && mx4::has_entry(&p320_r, "ds41_mx4_dmres_sq_f32")
    );
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 2560)], &dev).unwrap(),
        "ds41_mx4_dm256_sq_f32"
    ));
    dev = mx4::with_knobs(dev, &["cuda_grouped_mx4:dmix_res=0"]);
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap(),
        "ds41_mx4_dmix_sq_bm64_f32"
    ));
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev).unwrap(),
        "ds41_mx4_dm256_sq_f32"
    ));
    let dev_b = mx4::with_knobs(dev, &["cuda_grouped_mx4:dmix_bn256=0"]);
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 64)], &dev_b).unwrap(),
        "ds41_mx4_dmix_sq_bm64_f32"
    ));
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev_b).unwrap(),
        "ds41_mx4_dmix_sq_f32"
    ));

    mx4::with_cuda(|cplat, run_plan| {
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
            let mut g = mx4::moe_down_graph(256, [16, 6, hid, 576], 10.0);
            if add_b {
                g = mx4::with_bias_out(g, hid);
            }
            let kb = format!("cuda_grouped_mx4:dmix_bn256={bn256}");
            let ke = format!("cuda_grouped_mx4:dmix_evict={evict}");
            let d = mx4::mx4_dev(
                &cplat,
                mx4::io_pins(mx4, bf16),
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
            let cfg = moe_cfg([rows, 16, 6, hid as usize, 576], bf16, add_b, false);
            mx4::check_moe_parity(
                &g,
                run_plan(plan),
                mx4,
                &mut rng,
                cfg,
                &format!("r={rows} h={hid} e={evict}"),
            );
        }
    });
}

#[test]
fn gu_bn96_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_wide = mx4::moe_down_graph(320, [16, 6, 2048, 576], 10.0);
    let mut dev_bn96 = mx4::with_knobs(sm121_dev(mx4, BF16_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
    let p_bn96 = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap();
    let st_bn96 = p_bn96
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96")
        .unwrap();
    assert_eq!(st_bn96.kernel.needs().dynamic_shared, 77_568);
    dev_bn96 = mx4::with_knobs(dev_bn96, &["cuda_grouped_mx4:gu_bn96=2"]);
    let p_s3 = lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap();
    let st_s3 = p_s3
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96s3")
        .unwrap();
    assert_eq!(st_s3.kernel.needs().dynamic_shared, 97_536);
    assert!(mx4::has_entry(
        &lower(
            &mx4::moe_down_graph(256, [16, 6, 640, 576], 10.0),
            0,
            &[(Rows, 256)],
            &dev_bn96
        )
        .unwrap(),
        "ds41_mx4_guq_bn96"
    ));
    dev_bn96 = mx4::with_knobs(dev_bn96, &["cuda_grouped_mx4:gu_bn96=0"]);
    assert!(mx4::has_entry(
        &lower(&g_wide, 0, &[(Rows, 256)], &dev_bn96).unwrap(),
        "ds41_mx4_gu_q"
    ));

    mx4::with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xE012_2561);
        for (rows, hid, bf16, mode) in [
            (192usize, 512u64, true, 1),
            (251, 640, false, 1),
            (192, 512, true, 2),
            (251, 1024, false, 2),
        ] {
            let g = mx4::moe_down_graph(256, [16, 6, hid, 576], 10.0);
            let km = format!("cuda_grouped_mx4:gu_bn96={mode}");
            let d = mx4::mx4_dev(
                &cplat,
                mx4::io_pins(mx4, bf16),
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
            assert!(mx4::has_entry(&plan, want));
            let cfg = moe_cfg([rows, 16, 6, hid as usize, 576], bf16, false, false);
            mx4::check_moe_parity(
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
    let mut g = mx4::with_bias_out(mx4::moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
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
        let mut dev = mx4::with_knobs(sm121_dev(mx4, F32_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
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
fn share_prep_parity() {
    use tessera_graph::{PathSeg, Weight as GWeight};
    use tessera_lower::Source;
    let (mx4, mx8) = (named("mxfp4").unwrap(), named("mxfp8").unwrap());
    let mut g = mx4::moe_down_graph(512, [16, 6, 512, 576], 10.0);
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
    let pins = mx4::io_pins(mx4, true).pin("ws0", mx8).pin("ws1", mx8);
    let pf_ks = [
        "cuda_mm_mxfp8_prefill:min_rows_128=128",
        "cuda_mm_mxfp8_prefill:wide_min_rows_128=128",
        "cuda_mm_mxfp8_prefill:min_groups_128=1",
    ];
    let d = mx4::with_knobs(sm121_dev(mx4, BF16_FORM).pinned(pins.clone()), &pf_ks);
    let p_off = lower(&g, 0, &[(Rows, 256)], &d).unwrap();
    assert_eq!(
        (
            mx4::count_entry(&p_off, "cuda_mxfp8_prep"),
            mx4::count_entry(&p_off, "ds41_mx4_quant_bf16")
        ),
        (1, 1)
    );
    let d_on = mx4::with_knobs(d, &["cuda_grouped_mx4:share_prep=1"]);
    let p_on = lower(&g, 0, &[(Rows, 251)], &d_on).unwrap();
    assert_eq!(
        (
            mx4::count_entry(&p_on, "cuda_mxfp8_prep"),
            mx4::count_entry(&p_on, "ds41_mx4_quant_bf16")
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
    let build_flat_g = |k: usize, ns: usize| {
        let mut fg = mx4::moe_down_graph(512, [16, 6, k as u64, 576], 10.0);
        let fx = fg
            .nodes
            .iter()
            .find_map(|n| (n.op == Op::Matmul).then(|| n.args[0]))
            .unwrap();
        let mut outs = vec![fg.entries[0].outputs[0].node];
        let sty = TensorType::new(vec![Rows.into(), (ns as u64).into()], DType::F32);
        let mut mms = Vec::with_capacity(2);
        for name in ["ws0", "ws1"] {
            let wi = fg.weights.len() as u32;
            let wty = TensorType::new(vec![(ns as u64).into(), (k as u64).into()], DType::F32);
            fg.weights.push(GWeight {
                path: vec![PathSeg::Field(name.into())],
                ty: wty.clone(),
            });
            let w = push_node(&mut fg, Op::Weight(wi), vec![], wty);
            mms.push(push_node(&mut fg, Op::Matmul, vec![fx, w], sty.clone()));
        }
        for mm in mms {
            let s = Op::Row(Row(vec![Stage::Scale(0.75)]));
            outs.push(push_node(&mut fg, s, vec![mm], sty.clone()));
        }
        fg.entries[0].outputs = outs
            .into_iter()
            .map(|node| tessera_graph::Output {
                role: tessera_graph::Role::Logits,
                node,
            })
            .collect();
        fg
    };
    let mx8p = named("mxfp8p").unwrap();
    let pins_p = mx4::io_pins(mx4, true).pin("ws0", mx8p).pin("ws1", mx8p);
    let flat_ks = [
        "cuda_mm_mxfp8_prefill:flat_prep=1",
        "cuda_grouped_mx4:share_prep=0",
        "cuda_grouped_mx4:gu_bn96=2",
    ];
    for (rows, k, ns, p, want) in [
        (
            256usize,
            512usize,
            512usize,
            &pins,
            "cuda_mxfp8_128_m2_flat",
        ),
        (251, 512, 144, &pins, "cuda_mxfp8_128_m2_flat"),
        (251, 768, 144, &pins, "cuda_mxfp8_128_m2_flat"),
        (251, 512, 144, &pins_p, "cuda_mxfp8p_128_m2_flat"),
    ] {
        let d_flat = mx4::with_knobs(
            mx4::with_knobs(sm121_dev(mx4, BF16_FORM).pinned(p.clone()), &pf_ks),
            &flat_ks,
        );
        let plan = lower(&build_flat_g(k, ns), 0, &[(Rows, rows as u64)], &d_flat).unwrap();
        assert_eq!(mx4::count_entry(&plan, "cuda_mxfp8_flat_prep"), 1);
        assert_eq!(mx4::count_entry(&plan, "ds41_mx4_quant_bf16"), 0);
        assert_eq!(mx4::count_entry(&plan, want), 1);
    }
    mx4::with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xF004_1234);
        let mut check_case = |graph: &tessera_graph::Graph,
                              plan,
                              rows: usize,
                              k: usize,
                              ns: usize,
                              sf: &'static dyn tessera_lower::form::Load,
                              all: bool,
                              tag: &str| {
            let mut exe = run_plan(plan);
            let (wg_r, wg) = cuda::pack_wt(mx4, vec![16, 576, k], &mut rng);
            let (wu_r, wu) = cuda::pack_wt(mx4, vec![16, 576, k], &mut rng);
            let (wd_r, wd) = cuda::pack_wt(mx4, vec![16, k, 576], &mut rng);
            let (s0_r, s0) = cuda::pack_wt(sf, vec![ns, k], &mut rng);
            let (s1_r, s1) = cuda::pack_wt(sf, vec![ns, k], &mut rng);
            for (i, w) in [&wg, &wu, &wd, &s0, &s1].into_iter().enumerate() {
                exe.load_weight(i as u32, w).unwrap();
            }
            let xr: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
            let ins = vec![
                Tensor::f32(vec![rows, k], BF16_FORM.roundtrip(&xr)),
                Tensor::u32(
                    vec![rows, 6],
                    (0..rows * 6).map(|i| ((i * 7 + 3) % 16) as u32).collect(),
                ),
                Tensor::f32(
                    vec![rows, 6],
                    (0..rows * 6).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect(),
                ),
            ];
            let wants = run(graph, &[wg_r, wu_r, wd_r, s0_r, s1_r], 0, &ins).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let gots = exe.run(&views).unwrap();
            let limit = if all { wants.len() } else { 1 };
            for (oi, (w, got)) in wants.iter().zip(&gots).take(limit).enumerate() {
                let cos = cosine_f32(got.floats().unwrap(), w.floats().unwrap());
                assert!(cos > 0.998, "{tag} out={oi} cos={cos}");
            }
        };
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
            let dc = mx4::with_knobs(
                mx4::mx4_dev(&cplat, pins.clone(), &pf_ks),
                &["cuda_grouped_mx4:share_prep=1", &kb, &kg],
            );
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dc).unwrap();
            assert_eq!(
                (
                    mx4::count_entry(&plan, "cuda_mxfp8_prep"),
                    mx4::count_entry(&plan, "ds41_mx4_quant_bf16")
                ),
                (1, 0)
            );
            if bm == 128 {
                let want_gu = match bn96 {
                    2 => "ds41_mx4_guq_bn96s3",
                    1 => "ds41_mx4_guq_bn96",
                    _ => "ds41_mx4_gu_q",
                };
                assert_eq!(mx4::count_entry(&plan, want_gu), 1);
            }
            let tag = format!("share_prep rows={rows} bm={bm}");
            check_case(&g, plan, rows, 512, 512, mx8, false, &tag);
        }
        // Flat prep parity: aligned, tail, and planar mxfp8p.
        for (rows, k, ns, sf, p, want) in [
            (
                256usize,
                512usize,
                512usize,
                mx8,
                &pins,
                "cuda_mxfp8_128_m2_flat",
            ),
            (251, 512, 144, mx8, &pins, "cuda_mxfp8_128_m2_flat"),
            (251, 768, 144, mx8, &pins, "cuda_mxfp8_128_m2_flat"),
            (251, 512, 144, mx8p, &pins_p, "cuda_mxfp8p_128_m2_flat"),
        ] {
            let fg = build_flat_g(k, ns);
            let dc = mx4::with_knobs(mx4::mx4_dev(&cplat, p.clone(), &pf_ks), &flat_ks);
            let plan = lower(&fg, 0, &[(Rows, rows as u64)], &dc).unwrap();
            assert_eq!(mx4::count_entry(&plan, "cuda_mxfp8_flat_prep"), 1);
            assert_eq!(mx4::count_entry(&plan, "ds41_mx4_quant_bf16"), 0);
            assert_eq!(mx4::count_entry(&plan, want), 1);
            let tag = format!("flat_prep rows={rows} k={k} ns={ns} {}", sf.name());
            check_case(&fg, plan, rows, k, ns, sf, true, &tag);
        }
    });
}

#[test]
fn dmix_inplace_parity() {
    let mx4 = named("mxfp4").unwrap();
    let make_g = |share: bool| {
        let mut g = mx4::with_bias_out(mx4::moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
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
    let g_leaf = mx4::with_bias_out(mx4::moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
    let (g_tmp, g_sh) = (make_g(false), make_g(true));
    let d_cp = mx4::with_knobs(sm121_dev(mx4, BF16_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
    let p_cp = lower(&g_tmp, 0, &[(Rows, 256)], &d_cp).unwrap();
    let s_cp = find_dm(&p_cp);
    assert!(!s_cp.kernel.overwrites() && s_cp.kernel.launches(&s_cp).len() == 2);
    let d = mx4::with_knobs(d_cp, &["cuda_grouped_mx4:fuse_add=2"]);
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
    let d_f32 = mx4::with_knobs(
        sm121_dev(mx4, F32_FORM),
        &["cuda_grouped_mx4:dmix_res=0", "cuda_grouped_mx4:fuse_add=2"],
    );
    assert!(
        !find_dm(&lower(&g_tmp, 0, &[(Rows, 256)], &d_f32).unwrap())
            .kernel
            .overwrites()
    );
    mx4::with_cuda(|cplat, run_plan| {
        let mut rng = Noise(0xF007_55AA);
        for res in [0u32, 1, 2, 3] {
            let kr = format!("cuda_grouped_mx4:dmix_res={res}");
            let dc = mx4::mx4_dev(
                &cplat,
                mx4::io_pins(mx4, true),
                &["cuda_grouped_mx4:fuse_add=2", &kr],
            );
            let plan = lower(&g_tmp, 0, &[(Rows, 256)], &dc).unwrap();
            assert!(find_dm(&plan).kernel.overwrites());
            let cfg = moe_cfg([256, 16, 6, 512, 576], true, true, false);
            mx4::check_moe_parity(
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
    let (mx4, k2, k3) = (
        named("mxfp4").unwrap(),
        "cuda_grouped_mx4:dmix_res=2",
        "cuda_grouped_mx4:dmix_res=3",
    );
    let d2 = mx4::with_knobs(sm121_dev(mx4, BF16_FORM), &[k2]);
    let d3 = mx4::with_knobs(sm121_dev(mx4, BF16_FORM), &[k3]);
    let chk = |g, d, e| assert!(mx4::has_entry(&lower(&g, 0, &[(Rows, 256)], d).unwrap(), e));
    let mg = |r, ex, h, f| mx4::moe_down_graph(r, [ex, 6, h, f], 10.0);
    let g = mg(512, 16, 2048, 576);
    for (d, ent, want) in [
        (&d2, "ds41_mx4_dmr256_sq", (97_024usize, 512usize)),
        (&d3, "ds41_mx4_dmr128_sq", (49_408, 256)),
    ] {
        let pl = lower(&g, 0, &[(Rows, 256)], d).unwrap();
        let st = pl
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == ent)
            .unwrap();
        assert_eq!(
            (
                st.kernel.needs().dynamic_shared,
                st.kernel.needs().group_threads
            ),
            want
        );
    }
    let dr = mx4::with_knobs(d2.clone(), &["cuda_grouped_mx4:routed_ffn=0"]);
    let dr3 = mx4::with_knobs(d3.clone(), &["cuda_grouped_mx4:routed_ffn=0"]);
    let df = mx4::with_knobs(sm121_dev(mx4, F32_FORM), &[k2]);
    let df3 = mx4::with_knobs(sm121_dev(mx4, F32_FORM), &[k3]);
    chk(g.clone(), &dr, "ds41_mx4_dmr256_bf16");
    chk(g.clone(), &dr3, "ds41_mx4_dmr128_bf16");
    chk(g.clone(), &df, "ds41_mx4_dmres_sq_f32");
    chk(g, &df3, "ds41_mx4_dmres_sq_f32");
    chk(mg(512, 16, 384, 576), &d2, "ds41_mx4_dmres_sq_bf16");
    chk(mg(512, 16, 384, 576), &d3, "ds41_mx4_dmr128_sq");
    let pk = lower(&mg(512, 16, 256, 640), 0, &[(Rows, 256)], &d2).unwrap();
    assert!(
        !mx4::has_entry(&pk, "ds41_mx4_dmr256_sq")
            && !mx4::has_entry(&pk, "ds41_mx4_dmres_sq_bf16")
    );
    let d120 = cuda::mx_dev("sm_120", named("mxfp4p").unwrap(), Compute::Bf16)
        .pinned(mx4::io_pins(named("mxfp4p").unwrap(), true));
    let d120_dmr = mx4::with_knobs(d120.clone(), &["cuda_grouped_mx4:dmix_hq=0"]);
    let g384 = mg(16_384, 384, 5120, 576);
    let is_bm64 = |r| {
        let p = lower(&g384, 0, &[(Rows, r)], &d120_dmr).unwrap();
        let dm = p
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == "ds41_mx4_dmr256p_sq")
            .unwrap();
        matches!(dm.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains("DS41_MX4_DMR_BM 64"))
    };
    assert!(is_bm64(2048) && !is_bm64(4096) && !is_bm64(8192) && !is_bm64(16_384));
    let d120_np = cuda::mx_dev("sm_120", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true));
    assert!(mx4::has_entry(
        &lower(&g384, 0, &[(Rows, 2048)], &d120_np).unwrap(),
        "ds41_mx4_dmix_sq_bf16"
    ));
    let pre_len = |d: &Device| {
        lower(&mg(512, 16, 2048, 576), 0, &[(Rows, 256)], d)
            .unwrap()
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == "ds41_mx4_sort_prefix")
            .unwrap()
            .write
            .len
    };
    let d0 = mx4::with_knobs(sm121_dev(mx4, BF16_FORM), &["cuda_grouped_mx4:dmix_res=0"]);
    assert!(pre_len(&d0) < pre_len(&d2));
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins) = (Noise(0xD256_5120), mx4::io_pins(mx4, true));
        #[rustfmt::skip]
        let cases = [
            (2, 800, 256, 256, false, true, 1, 2, 0, 64, "ds41_mx4_dmr256_sq"),
            (2, 96, 512, 576, true, false, 1, 1, 1, 64, "ds41_mx4_dmr256_sq"),
            (2, 800, 512, 576, true, true, 1, 40, 2, 128, "ds41_mx4_dmr256_sq"),
            (2, 64, 256, 576, false, true, 0, 1, 1, 64, "ds41_mx4_dmr256_bf16"),
            (3, 800, 384, 256, false, true, 1, 4, 0, 64, "ds41_mx4_dmr128_sq"),
            (3, 96, 512, 576, true, false, 1, 2, 1, 64, "ds41_mx4_dmr128_sq"),
            (3, 800, 512, 576, true, true, 1, 40, 2, 128, "ds41_mx4_dmr128_sq"),
            (3, 64, 256, 576, false, true, 0, 3, 1, 64, "ds41_mx4_dmr128_bf16"),
        ];
        for (res, r, h, f, add_b, hot, rt, gn, ev, bm, ent) in cases {
            let mut gx = mg(r, 8, h, f);
            if add_b {
                gx = mx4::with_bias_out(gx, h);
            }
            let kms = format!("cuda_grouped_mx4:dmix_res={res}");
            let kr = format!("cuda_grouped_mx4:routed_ffn={rt}");
            let kg = format!("cuda_grouped_mx4:dmix_gn={gn}");
            let ke = format!("cuda_grouped_mx4:dmix_evict={ev}");
            let kb = format!("cuda_grouped_mx4:bm={bm}");
            let dc = mx4::mx4_dev(&cp, pins.clone(), &[&kms, &kr, &kg, &ke, &kb]);
            let plan = lower(&gx, 0, &[(Rows, r)], &dc).unwrap();
            let st = plan
                .steps
                .iter()
                .find(|s| s.kernel.source().entry() == ent)
                .unwrap();
            let got_bm64 = matches!(st.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains("DS41_MX4_DMR_BM 64"));
            assert_eq!(got_bm64, bm == 64, "bm mismatch {ent} r={r}");
            let c = moe_cfg([r as usize, 8, 6, h as usize, f as usize], true, add_b, hot);
            mx4::check_moe_parity(
                &gx,
                run_p(plan),
                mx4,
                &mut rng,
                c,
                &format!("res={res} r={r} rt={rt} ev={ev} bm={bm}"),
            );
        }
    });
}

#[test]
fn flat_gather_parity() {
    use tessera_lower::{Cluster, ZoneKind, kernels::GatherRows};
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let (mx8, mx8p) = (named("mxfp8").unwrap(), named("mxfp8p").unwrap());
    let mut pins_p = mx4::io_pins(mx4, true).pin("ws0", mx8p).pin("ws1", mx8p);
    pins_p
        .named
        .extend(["gate", "up", "wd"].map(|k| (k.into(), mx4p)));
    let pins_m = mx4::io_pins(mx4, true).pin("ws0", mx8).pin("ws1", mx8);
    let base_ks = [
        "cuda_mm_mxfp8_prefill:min_rows_128=128",
        "cuda_mm_mxfp8_prefill:wide_min_rows_128=128",
        "cuda_mm_mxfp8_prefill:min_groups_128=1",
        "cuda_grouped_mx4:share_prep=0",
        "cuda_grouped_mx4:gu_bn96=2",
    ];
    let (rows, k, ns, ranks) = (512usize, 512usize, 512usize, 4usize);
    let mk_dev = |dev: Device, p: &tessera_lower::Pins, fp: u8| {
        let mut c = Cluster::mesh(4, ZoneKind::Gpu);
        c.links
            .iter_mut()
            .for_each(|l| (l.latency, l.rate) = (5e-6, 2.4e10));
        let fpk = format!("cuda_mm_mxfp8_prefill:flat_prep={fp}");
        let mut ks: Vec<&str> = base_ks.to_vec();
        ks.push(&fpk);
        mx4::with_knobs(dev.zoned(c).pinned(p.clone()).ranked(vec![0, 1, 2, 3]), &ks)
    };
    let (row_words, fg) = (k / 4 + k / 128, mx4::flat_gather_graph(k, ns, false));
    let cnt = |p: &Plan, e| mx4::count_entry(p, e);
    for (p, w_mm, w_gu) in [
        (&pins_m, "cuda_mxfp8_128_m2_flat", "ds41_mx4_guq_bn96s3"),
        (&pins_p, "cuda_mxfp8p_128_m2_flat", "ds41_mx4_guq_bn96p"),
    ] {
        let base2 = mk_dev(sm121_dev(mx4, BF16_FORM), p, 2);
        let base1 = mk_dev(sm121_dev(mx4, BF16_FORM), p, 1);
        for rk in 0..ranks as u32 {
            let p2 = lower(&fg, 0, &[(Rows, rows as u64)], &base2.clone().as_rank(rk)).unwrap();
            let es = [
                "cuda_mxfp8_flat_row_prep",
                "cuda_mxfp8_flat_prep",
                "ds41_mx4_quant_bf16",
                w_mm,
                w_gu,
            ];
            assert_eq!(es.map(|e| cnt(&p2, e)), [1, 0, 0, 1, 1]);
            let grs: Vec<_> = p2
                .steps
                .iter()
                .filter(|s| s.kernel.name() == GatherRows::NAME)
                .collect();
            let flat: Vec<_> = grs
                .iter()
                .filter(|s| s.write.len == rows * row_words)
                .collect();
            assert_eq!((grs.len(), flat.len()), (2, 1));
            assert_eq!(
                flat[0].kernel.sizes(),
                vec![(rk as usize) * (rows / ranks) * row_words]
            );
            assert_eq!(flat[0].kernel.work(0), (rows * row_words) as f64);
            assert_eq!(flat[0].kernel.crossing().unwrap().len, rows * row_words);
        }
        let p1 = lower(&fg, 0, &[(Rows, rows as u64)], &base1.as_rank(0)).unwrap();
        assert_eq!(
            [
                "cuda_mxfp8_flat_row_prep",
                "cuda_mxfp8_flat_prep",
                w_mm,
                w_gu
            ]
            .map(|e| cnt(&p1, e)),
            [0, 1, 1, 1]
        );
    }
    let d_ex = mk_dev(
        sm121_dev(mx4, BF16_FORM),
        &pins_m.clone().pin("extra", BF16_FORM),
        2,
    );
    let p_ex = lower(
        &mx4::flat_gather_graph(k, ns, true),
        0,
        &[(Rows, rows as u64)],
        &d_ex,
    )
    .unwrap();
    let ex_grs: Vec<_> = p_ex
        .steps
        .iter()
        .filter(|s| s.kernel.name() == GatherRows::NAME)
        .collect();
    assert_eq!(
        (
            cnt(&p_ex, "cuda_mxfp8_flat_row_prep"),
            ex_grs.len(),
            ex_grs
                .iter()
                .filter(|s| s.write.len == rows * row_words)
                .count()
        ),
        (0, 2, 0)
    );
    // Standalone dmix skips flat-row pre-gather.
    let d_dm = mx4::with_knobs(
        mk_dev(sm121_dev(mx4, BF16_FORM), &mx4::io_pins(mx4, true), 2),
        &[
            "cuda_grouped_mx4:dmix_res=0",
            "cuda_grouped_mx4:dmix_bn256=2",
        ],
    );
    let p_dm = lower(&mx4::dmix_gather_graph(k), 0, &[(Rows, rows as u64)], &d_dm).unwrap();
    assert_eq!(cnt(&p_dm, "cuda_mxfp8_flat_row_prep"), 0);
    let Some((cplat, settings)) = mx4::cuda_env().filter(|(p, _)| p.mxfp8_tile().is_some()) else {
        return;
    };
    for (p, m4, m8, tag) in [(&pins_m, mx4, mx8, "std"), (&pins_p, mx4p, mx8p, "planar")] {
        let mut rng = Noise(0x5353_4D58);
        let pack_m4 = |s: [usize; 3], rng: &mut Noise| {
            let raw: Vec<f32> = (0..s.iter().product::<usize>())
                .map(|_| rng.draw() * 0.25)
                .collect();
            (
                Tensor::f32(s.into(), mx4.unpack_all(&mx4.pack(&raw))),
                Weight::Packed(m4, m4.pack_shape(&s, &raw)),
            )
        };
        let [(wg_r, wg), (wu_r, wu), (wd_r, wd)] =
            [[8, 576, k], [8, 576, k], [8, k, 576]].map(|s| pack_m4(s, &mut rng));
        let [(s0_r, s0), (s1_r, s1)] =
            [[ns, k], [ns, k]].map(|s| cuda::pack_wt(m8, s.into(), &mut rng));
        let xr: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let ins = vec![
            Tensor::f32(vec![rows, k], BF16_FORM.roundtrip(&xr)),
            Tensor::u32(
                vec![rows, 1],
                (0..rows).map(|i| ((i * 7 + 3) % 8) as u32).collect(),
            ),
            Tensor::f32(
                vec![rows, 1],
                (0..rows).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect(),
            ),
        ];
        let wants = run(&fg, &[wg_r, wu_r, wd_r, s0_r, s1_r], 0, &ins).unwrap();
        let run_fp = |fp: u8| {
            let base = mk_dev(
                Device::default()
                    .on(cplat.clone())
                    .with_compute(Compute::Bf16),
                p,
                fp,
            );
            let plans: Vec<Plan> = (0..ranks as u32)
                .map(|rk| lower(&fg, 0, &[(Rows, rows as u64)], &base.clone().as_rank(rk)).unwrap())
                .collect();
            let mut lb = tessera_run::Loopback::open(&plans, &settings).unwrap();
            for (i, w) in [&wg, &wu, &wd, &s0, &s1].into_iter().enumerate() {
                lb.load_weight(i as u32, w).unwrap();
            }
            lb.run(&ins.iter().map(Tensor::view).collect::<Vec<_>>())
                .unwrap()
        };
        let (got1, got2) = (run_fp(1), run_fp(2));
        for (oi, ((w, g1), g2)) in wants.iter().zip(&got1).zip(&got2).enumerate() {
            assert_eq!(
                g2.bytes(),
                g1.bytes(),
                "flat_gather {tag} fp2 vs fp1 bitwise out={oi}"
            );
            let (wf, gf) = (w.floats().unwrap(), g2.floats().unwrap());
            let cos = cosine_f32(gf, wf);
            let max_abs = gf
                .iter()
                .zip(wf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "flat_gather {tag} out={oi}: fp2==fp1 bitwise=exact cos={cos:.6} max_abs={max_abs:.6}"
            );
            assert!(cos > 0.998, "flat_gather {tag} out={oi} cos={cos}");
        }
    }
}

#[test]
#[rustfmt::skip]
fn planar_guq_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let d120 = cuda::mx_dev("sm_120", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, true));
    let d121 = sm121_dev(mx4p, BF16_FORM);
    let g = mx4::moe_down_graph(16_384, [384, 6, 5120, 576], 10.0);
    let lo = |d: &Device, r| lower(&g, 0, &[(Rows, r)], d).unwrap();
    let has_def = |p: &Plan, def: &str| p.steps.iter().any(|s| matches!(s.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains(def)));
    let gu_cfg = |p: &Plan| {
        let s = p.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_guq_bn96p").unwrap();
        let m64 = matches!(s.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains("DS41_MX4_GU_BM 64"));
        let n = s.kernel.needs();
        (m64, n.group_threads, n.dynamic_shared)
    };
    let want = |m| if m { (true, 256, 43_520) } else { (false, 384, 91_136) };
    let (d_off, d_64) = (mx4::with_knobs(d120.clone(), &["cuda_grouped_mx4:gu_bm64_rpe=0"]), mx4::with_knobs(d120.clone(), &["cuda_grouped_mx4:bm=64"]));
    assert!(mx4::has_entry(&lo(&d120, 3072), "ds41_mx4_dmhq64p_sq") && !has_def(&lo(&d120, 3072), "DS41_MX4_DMHQ_SPLIT 1"));
    let p_6k = lo(&d120, 6144);
    assert!(gu_cfg(&p_6k) == want(false) && mx4::has_entry(&p_6k, "ds41_mx4_dmhq64p_sq") && has_def(&p_6k, "DS41_MX4_DMHQ_SPLIT 1"));
    let (p_8k, p_16k) = (lo(&d120, 8192), lo(&d120, 16_384));
    assert!(mx4::has_entry(&p_8k, "ds41_mx4_dmr256p_sq") && has_def(&p_8k, "#define DS41_MX4_DMIX_GN 5"));
    assert!(mx4::has_entry(&p_16k, "ds41_mx4_dmr256p_sq") && !has_def(&p_16k, "#define DS41_MX4_DMIX_GN 5"));
    let d_wd = mx4::with_knobs(cuda::mx_dev("sm_120", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true).pin("wd", mx4p)), &["cuda_grouped_mx4:routed_ffn=0"]);
    assert!(mx4::has_entry(&lo(&d_wd, 3072), "ds41_mx4_dmhq64p_bf16") && has_def(&lo(&d_wd, 6144), "DS41_MX4_DMHQ_SPLIT 1"));
    let d_res2 = mx4::with_knobs(d_wd.clone(), &["cuda_grouped_mx4:dmix_res=2"]);
    let lo_h = |d: &Device, h: u64| lower(&mx4::moe_down_graph(40, [8, 6, h, 576], 10.0), 0, &[(Rows, 40)], d);
    let no_dmr = |d: &Device, h: u64| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lo_h(d, h).map(|p| !mx4::has_entry(&p, "ds41_mx4_dmr256p_bf16") && !mx4::has_entry(&p, "ds41_mx4_dmhq64p_bf16"))
        }))
        .unwrap_or(Ok(true))
        .unwrap_or(true)
    };
    for h in [384u64, 640] {
        assert!(mx4::has_entry(&lo_h(&d_wd, h).unwrap(), "ds41_mx4_dmhq64p_bf16"), "default h={h}");
        assert!(no_dmr(&d_res2, h), "dmix_res=2 h={h} must not lower to a 256-wide dmr");
    }
    assert!(mx4::has_entry(&lo_h(&d_res2, 512).unwrap(), "ds41_mx4_dmr256p_bf16"), "dmix_res=2 h=512 lowers to dmr256p");
    for (d, r, m64) in [(&d120, 3072, true), (&d120, 4096, true), (&d120, 8192, false), (&d120, 16_384, false), (&d121, 3072, true), (&d121, 8192, false), (&d_off, 3072, false), (&d_64, 16_384, true)] {
        assert_eq!(gu_cfg(&lo(d, r)), want(m64));
    }
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins) = (Noise(0x9664_1280), mx4::io_pins(mx4p, true));
        for (r, h, lim, hot, ab, rpe, m64) in [(40u64, 512u64, 10.0f32, true, false, 4096u32, true), (193, 1024, 0.0, false, true, 4096, true), (251, 512, 10.0, true, true, 0, false), (193, 1024, 0.0, false, false, 0, false)] {
            let b = mx4::moe_down_graph(r, [8, 6, h, 576], lim);
            let gx = if ab { mx4::with_bias_out(b, h) } else { b };
            let kr = format!("cuda_grouped_mx4:gu_bm64_rpe={rpe}");
            let plan = lower(&gx, 0, &[(Rows, r)], &mx4::mx4_dev(&cp, pins.clone(), &[&kr])).unwrap();
            assert_eq!(gu_cfg(&plan), want(m64));
            assert_eq!(mx4::has_entry(&plan, "ds41_mx4_dmhq64p_sq"), r * 6 <= 8 * 96);
            mx4::check_moe_parity(&gx, run_p(plan), mx4, &mut rng, moe_cfg([r as usize, 8, 6, h as usize, 576], true, ab, hot), &format!("pgu r={r} m64={m64}"));
        }
        let pins_wd = mx4::io_pins(mx4, true).pin("wd", mx4p);
        for (r, h, hot, ab, rt, bm, gn, ev, ent) in [(40u64, 512u64, true, false, 1u32, 64u32, 0u32, 0u32, "ds41_mx4_dmhq64p_sq"), (120, 1024, false, true, 1, 64, 2, 0, "ds41_mx4_dmhq64p_sq"), (120, 1024, true, true, 1, 128, 0, 2, "ds41_mx4_dmhq64p_sq"), (40, 512, true, false, 0, 64, 0, 0, "ds41_mx4_dmhq64p_bf16"), (120, 1024, false, true, 0, 128, 2, 2, "ds41_mx4_dmhq64p_bf16")] {
            let b = mx4::moe_down_graph(r, [8, 6, h, 576], 10.0);
            let gx = if ab { mx4::with_bias_out(b, h) } else { b };
            let ks = [format!("cuda_grouped_mx4:routed_ffn={rt}"), format!("cuda_grouped_mx4:bm={bm}"), format!("cuda_grouped_mx4:dmix_gn={gn}"), format!("cuda_grouped_mx4:dmix_evict={ev}")];
            let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
            let p_use = if rt == 0 { pins_wd.clone() } else { pins.clone() };
            let plan = lower(&gx, 0, &[(Rows, r)], &mx4::mx4_dev(&cp, p_use, &refs)).unwrap();
            assert!(mx4::has_entry(&plan, ent), "dmhq entry {ent}");
            assert_eq!(has_def(&plan, "DS41_MX4_DMHQ_SPLIT 1"), bm == 128);
            mx4::check_moe_parity(&gx, run_p(plan), mx4, &mut rng, moe_cfg([r as usize, 8, 6, h as usize, 576], true, ab, hot), &format!("hq {ent} r={r} bm={bm}"));
        }
    });
}
