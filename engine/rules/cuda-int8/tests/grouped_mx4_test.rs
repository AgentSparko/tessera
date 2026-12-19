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
        (&d2, "ds41_mx4_dmr256_sq", (96_768usize, 512usize)),
        (&d3, "ds41_mx4_dmr128_sq", (49_152, 256)),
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
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins) = (Noise(0xD256_5120), mx4::io_pins(mx4, true));
        for (res, r, h, f, add_b, hot, rt, gn, ent) in [
            (2, 400, 256, 256, false, true, 1, 2, "ds41_mx4_dmr256_sq"),
            (2, 96, 512, 576, true, false, 1, 1, "ds41_mx4_dmr256_sq"),
            (2, 64, 256, 576, false, true, 0, 1, "ds41_mx4_dmr256_bf16"),
            (3, 400, 384, 256, false, true, 1, 4, "ds41_mx4_dmr128_sq"),
            (3, 96, 512, 576, true, false, 1, 2, "ds41_mx4_dmr128_sq"),
            (3, 64, 256, 576, false, true, 0, 3, "ds41_mx4_dmr128_bf16"),
        ] {
            let mut gx = mg(r, 8, h, f);
            if add_b {
                gx = mx4::with_bias_out(gx, h);
            }
            let kms = format!("cuda_grouped_mx4:dmix_res={res}");
            let kr = format!("cuda_grouped_mx4:routed_ffn={rt}");
            let kg = format!("cuda_grouped_mx4:dmix_gn={gn}");
            let dc = mx4::mx4_dev(&cp, pins.clone(), &[&kms, &kr, &kg]);
            let plan = lower(&gx, 0, &[(Rows, r)], &dc).unwrap();
            assert!(mx4::has_entry(&plan, ent));
            let c = moe_cfg([r as usize, 8, 6, h as usize, f as usize], true, add_b, hot);
            mx4::check_moe_parity(
                &gx,
                run_p(plan),
                mx4,
                &mut rng,
                c,
                &format!("res={res} r={r} rt={rt}"),
            );
        }
    });
}
