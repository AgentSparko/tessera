//! Lowering and CUDA parity tests for MXFP4 MoE rules.

use tessera_cuda_ds41 as _;
use tessera_cuda_relu2 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

mod moe;

use moe::{
    MoeParity, attach_down_mix, check_moe_parity, clamped_ffn, moe_down_graph, with_bias_out,
};
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Graph, NodeId, Op, PathSeg, Row, Select, Stage, Weight as GWeight};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Weight, lower};
use tessera_rule_cases::testing::cuda::{mx_dev, pack_wt};
use tessera_rule_cases::testing::trellis::{scope_node, scoped_recipe};
use tessera_rule_cases::testing::{gpu_runs, run_on};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{picked_ffn, push_node};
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

fn relu2_ffn(max_rows: u64, dims: [u64; 4], clamp: f32) -> Graph {
    let mut g = picked_ffn(max_rows, dims, false, false);
    let up = g.entries[0].outputs[0].node;
    let ty = g.nodes[up.0 as usize].ty.clone();
    let act_in = if clamp > 0.0 {
        let s0 = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp.recip())])),
            vec![up],
            ty.clone(),
        );
        let th = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Tanh)])),
            vec![s0],
            ty.clone(),
        );
        push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp)])),
            vec![th],
            ty.clone(),
        )
    } else {
        up
    };
    let r = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Relu)])),
        vec![act_in],
        ty.clone(),
    );
    let sq = push_node(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![r, r], ty);
    g.entries[0].outputs[0].node = sq;
    g
}

fn moe_relu2_graph(max_rows: u64, dims: [u64; 4], clamp: f32) -> Graph {
    attach_down_mix(relu2_ffn(max_rows, dims, clamp), dims)
}

#[test]
fn ds41_mx4_relu2_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let g = moe_relu2_graph(2048, [512, 10, 768, 4096], 16.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let has_e =
        |p: &tessera_lower::Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let p = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert_eq!(
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == "ds41_mx4_quant")
            .count(),
        1
    );
    assert!(has_e(&p, "ds41_mx4_r2q_bm64") && has_e(&p, "ds41_mx4_dmix_sq_bm64_bf16"));
    assert_eq!(p.steps.iter().filter(|s| s.rule == "map").count(), 1);
    let dev_f32 = dev
        .clone()
        .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(F32_FORM));
    let pf32 = lower(&g, 0, &[(Rows, 2048)], &dev_f32).unwrap();
    assert!(has_e(&pf32, "ds41_mx4_r2q_bm64") && has_e(&pf32, "ds41_mx4_dmix_sq_bm64_f32"));
    let mut d256 = dev_f32;
    d256.knobs.parse("cuda_grouped_mx4:dmix_bn256=2").unwrap();
    let p256 = lower(&g, 0, &[(Rows, 2048)], &d256).unwrap();
    assert!(has_e(&p256, "ds41_mx4_r2q_bm64") && has_e(&p256, "ds41_mx4_dm256_sqm64_f32"));
    let gs = relu2_ffn(2048, [512, 10, 768, 4096], 16.0);
    let ps = lower(&gs, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(has_e(&ps, "ds41_mx4_r2_bm64_bf16") || has_e(&ps, "ds41_mx4_r2_bm64_f32"));
    let p_ex = lower(
        &g,
        0,
        &[(Rows, 2048)],
        &mx_dev("sm_121", mx4, Compute::Exact),
    )
    .unwrap();
    assert!(!p_ex.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    let p_90 = lower(&g, 0, &[(Rows, 2048)], &mx_dev("sm_90", mx4, Compute::Bf16)).unwrap();
    assert!(!p_90.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
}

#[test]
fn relu2_exact_down() {
    let mut g = moe_relu2_graph(256, [8, 2, 512, 576], 16.0);
    let mix = g.entries[0].outputs[0].node;
    let down = g.nodes[mix.0 as usize].args[0];
    scope_node(&mut g, down);
    let mx4 = named("mxfp4").unwrap();
    let pins = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
    for compute in [Compute::Bf16, Compute::Exact] {
        let dev = mx_dev("sm_121", mx4, Compute::Bf16).with(&scoped_recipe(pins.clone(), compute));
        let plan = lower(&g, 0, &[(Rows, 127)], &dev).unwrap();
        let fused = plan
            .steps
            .iter()
            .any(|s| s.kernel.source().entry().starts_with("ds41_mx4_r2q"));
        assert_eq!(fused, compute == Compute::Bf16);
    }
}

#[test]
fn relu2_single_round() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let mut g = moe_relu2_graph(256, [8, 2, 512, 576], 16.0);
    let probe = lower(&g, 0, &[(Rows, 2)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    if plat.mxfp8_tile().is_none() {
        return;
    }
    let mx4 = named("mxfp4").unwrap();
    let mut rng = Noise(0x523251);
    let weights =
        [[8, 576, 512], [8, 512, 576]].map(|shape| pack_wt(mx4, shape.to_vec(), &mut rng).1);
    let rows = 127;
    let x: Vec<_> = (0..rows * 512).map(|_| rng.draw() * 0.5).collect();
    let inputs = [
        Tensor::f32(vec![rows, 512], BF16_FORM.roundtrip(&x)),
        Tensor::u32(
            vec![rows, 2],
            (0..rows * 2).map(|i| (i % 8) as u32).collect(),
        ),
        Tensor::f32(vec![rows, 2], [1.0, 0.0].repeat(rows)),
    ];
    let mut tap = g.entries[0].outputs[0].clone();
    tap.node =
        tessera_graph::NodeId(g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32);
    for bm in [64, 128] {
        let mut dev = Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM));
        dev.knobs
            .parse(&format!("cuda_grouped_mx4:bm={bm}"))
            .unwrap();
        let mut eval = |tapped: bool| {
            if tapped {
                g.entries[0].outputs.push(tap.clone());
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if tapped {
                g.entries[0].outputs.pop();
            }
            let has = |prefix: &str| {
                plan.steps
                    .iter()
                    .any(|s| s.kernel.source().entry().starts_with(prefix))
            };
            assert_eq!(has("ds41_mx4_r2q"), !tapped);
            assert_eq!(has("ds41_mx4_gemm"), tapped);
            run_on(plan, &settings, &weights, &inputs)
        };
        let reference = eval(true);
        let fused = eval(false);
        let error =
            tessera_testkit::max_abs_diff(reference.floats().unwrap(), fused.floats().unwrap());
        assert_eq!(error, 0.0, "bm={bm}");
    }
}

fn check_sparse(g: &Graph, exe: Box<dyn Run>, mx4: &'static dyn Load, bf16: bool) {
    let c = MoeParity {
        dims: [4, 8, 4, 256, 1024],
        bf16,
        add_b: false,
        hot: false,
        min_cos: if bf16 { 0.998 } else { 0.99999 },
    };
    moe::check_mix(g, exe, mx4, &mut Noise(7123), c, "sparse", true)
}

fn relu2_moe(ex: u64, tk: u64, hid: u64, ffn: u64) -> Graph {
    let mut g = moe_down_graph(128, [ex, tk, hid, ffn], 0.0);
    let (mix, down) = (g.nodes.pop().unwrap(), g.nodes.pop().unwrap());
    let ty = g.nodes[down.args[0].0 as usize].ty.clone();
    let relu = Op::Row(Row(vec![Stage::Act(Act::Relu)]));
    let r = push_node(&mut g, relu, vec![down.args[0]], ty.clone());
    let sq = push_node(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![r, r], ty);
    let d = push_node(&mut g, down.op, vec![sq, down.args[1]], down.ty);
    g.entries[0].outputs[0].node = push_node(&mut g, mix.op, vec![d, mix.args[1]], mix.ty);
    g
}

#[test]
fn ds41_pmx4_zskip_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let last_of = |g, r, d| lower(g, 0, &[(Rows, r)], d).unwrap().steps.pop().unwrap();
    let with_k = |base: &Device, ks: &[(&str, u64)]| {
        let mut d = base.clone();
        for &(k, v) in ks {
            d.knobs.set(k, v).unwrap();
        }
        d
    };
    let g_m5 = relu2_moe(128, 10, 768, 4096);
    assert_eq!(last_of(&g_m5, 1, &dev).kernel.name(), "ds41_pmx4_dmix");
    assert_eq!(last_of(&g_m5, 4, &dev).kernel.name(), "ds41_pmx4_dgrp");
    let on = with_k(&dev, &[("cuda_ds41_pmx4:zskip", 1)]);
    let chk = |rows, want, mr, d: &Device| {
        let mut st = lower(&g_m5, 0, &[(Rows, rows)], d).unwrap().steps;
        let (r, z) = (st.pop().unwrap(), st.pop().unwrap());
        let got_r = (r.kernel.name(), r.launches()[0].args[3].u32());
        assert_eq!(got_r, ("ds41_pmx4_zskip_red", Some(mr)));
        assert_eq!((z.kernel.name(), z.launches().len()), (want, 1));
        assert!(matches!(z.launches()[0].args[1], tessera_lower::Arg::Mx4Kn(s) if s == z.reads[1]));
        z
    };
    let s1 = chk(1, "ds41_pmx4_dmix_zskip", 40, &on);
    chk(4, "ds41_pmx4_dgrp_zskip", 40, &on);
    chk(31, "ds41_pmx4_dgrp_zskip", 40, &on);
    chk(32, "ds41_pmx4_dgrp_zskip", 10, &on);
    let ungrp = with_k(
        &on,
        &[
            ("cuda_ds41_pmx4:dmix_grp", 0),
            ("cuda_ds41_pmx4:down_mix_max_rows", 32),
        ],
    );
    chk(32, "ds41_pmx4_dmix_zskip", 40, &ungrp);
    let ks4 = with_k(&on, &[("cuda_ds41_pmx4:zskip_ks", 4)]);
    chk(31, "ds41_pmx4_dgrp_zskip", 40, &ks4);
    chk(32, "ds41_pmx4_dgrp_zskip", 10, &ks4);
    let m84 = &[
        ("cuda_ds41_pmx4:zskip_ks,rows=1..3", 8),
        ("cuda_ds41_pmx4:zskip_ks,rows=4..32", 4),
    ];
    let (g84, u84) = (with_k(&on, m84), with_k(&ungrp, m84));
    chk(1, "ds41_pmx4_dmix_zskip", 80, &g84);
    chk(2, "ds41_pmx4_dgrp_zskip", 40, &g84);
    chk(32, "ds41_pmx4_dgrp_zskip", 10, &g84);
    chk(3, "ds41_pmx4_dmix_zskip", 80, &u84);
    chk(4, "ds41_pmx4_dmix_zskip", 40, &u84);
    chk(32, "ds41_pmx4_dmix_zskip", 40, &u84);
    let f32_d = on
        .clone()
        .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(F32_FORM));
    chk(4, "ds41_pmx4_dgrp_zskip", 40, &f32_d);
    assert!(
        matches!(s1.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains("ds41_pmx4_zskip_red") && !text[Backend::Cuda].contains("pmx4_zskip_red8"))
    );
    let mut g2 = g_m5.clone();
    let m1 = g_m5.entries[0].outputs[0].node;
    let a = |n: NodeId| &g_m5.nodes[n.0 as usize].args;
    let t = |n: NodeId| g_m5.nodes[n.0 as usize].ty.clone();
    let (d1, gates) = (a(m1)[0], a(m1)[1]);
    let (sq, pd1) = (a(d1)[0], a(d1)[1]);
    let (wd1, ids) = (a(pd1)[0], a(pd1)[1]);
    let wi = g2.weights.len() as u32;
    g2.weights.push(GWeight {
        path: vec![PathSeg::Field("wd2".into())],
        ty: t(wd1),
    });
    let wd2 = push_node(&mut g2, Op::Weight(wi), vec![], t(wd1));
    let pd2 = push_node(&mut g2, Op::Select(Select::Gather), vec![wd2, ids], t(pd1));
    let d2 = push_node(&mut g2, Op::Matmul, vec![sq, pd2], t(d1));
    let m2 = push_node(&mut g2, Op::Mix(1), vec![d2, gates], t(m1));
    let add = Op::Row(Row(vec![Stage::Add]));
    g2.entries[0].outputs[0].node = push_node(&mut g2, add, vec![m1, m2], t(m1));
    let cnt = |d: &Device| {
        let s = lower(&g2, 0, &[(Rows, 1)], d).unwrap().steps;
        let n = |k| s.iter().filter(|x| x.kernel.name() == k).count();
        (n("ds41_pmx4_dmix_zskip"), n("ds41_pmx4_dmix"))
    };
    assert_eq!(cnt(&on), (2, 0));
    let cap1 = with_k(&on, &[("cuda_ds41_pmx4:zskip_max_layers", 1)]);
    assert_eq!(cnt(&cap1), (1, 1));
    let g_pre = relu2_moe(8, 4, 768, 4096);
    let g_swi = moe_down_graph(16, [32, 6, 768, 4096], 10.0);
    assert_eq!(last_of(&g_pre, 64, &on).kernel.name(), "ds41_mx4_dmix");
    assert_eq!(last_of(&g_swi, 1, &on).kernel.name(), "ds41_pmx4_dmix");
}

#[test]
fn ds41_pmx4_zskip_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g = relu2_moe(8, 4, 256, 1024);
    let gpu = runs().into_iter().find(|s| {
        s.gpu() == Some(Backend::Cuda)
            && tessera_run::sizer::platform(s).backend == Backend::Cuda.name()
    });
    for io in [F32_FORM, BF16_FORM] {
        for (grp, ks) in [(0, 1), (0, 4), (0, 8), (1, 4)] {
            let mut d = mx_dev("sm_121", mx4, Compute::Bf16)
                .pinned(Pins::all(mx4).activations(io).outputs(io));
            if let Some(s) = &gpu {
                d.platform = Device::guess(s).platform;
            }
            d.knobs.set("cuda_ds41_pmx4:zskip", 1).unwrap();
            d.knobs.set("cuda_ds41_pmx4:zskip_ks", ks).unwrap();
            d.knobs.set("cuda_ds41_pmx4:dmix_grp", grp).unwrap();
            let plan = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
            let want = ["ds41_pmx4_dmix_zskip", "ds41_pmx4_dgrp_zskip"][grp as usize];
            assert_eq!(plan.steps[plan.steps.len() - 2].kernel.name(), want);
            if let Some(s) = &gpu {
                check_sparse(
                    &g,
                    open(plan, s).unwrap(),
                    mx4,
                    io.name() == BF16_FORM.name(),
                );
            }
        }
    }
}

#[test]
fn ds41_mxfp4p_parity() {
    use tessera_mem::block::MXFP4;
    use tessera_mem::form::Form;
    use tessera_mem::mxfp4p::{MXFP4P, expert_bytes, repack_tensor, unpack_expert};
    let (ex, rows, cols) = (4usize, 6usize, 64usize);
    let raw: Vec<u8> = (0..ex * expert_bytes(rows, cols))
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let planar = repack_tensor(&raw, [ex, rows, cols]);
    let eb = expert_bytes(rows, cols);
    for e in 0..ex {
        assert_eq!(
            unpack_expert(&planar[e * eb..(e + 1) * eb], rows, cols),
            raw[e * eb..(e + 1) * eb]
        );
    }
    let cut_raw = MXFP4.share(&raw, [ex, rows, cols], [2, 3]).unwrap();
    let cut_p = MXFP4P.share(&planar, [ex, rows, cols], [2, 3]).unwrap();
    assert_eq!(cut_p, repack_tensor(&cut_raw, [ex, 3, cols]));
    assert!(
        MXFP4P
            .share(&planar[..eb], [1, rows, cols], [0, 3])
            .is_none()
    );
    assert!(!MXFP4P.packs() && MXFP4P.offset(0) == 0);
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack(&planar, 0)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack_all(&planar)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.offset(32)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.pack(&[0.0; 32])).is_err());

    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let mk_pins = |io| {
        let mut p = Pins::all(mx4).activations(io).outputs(io);
        p.named.extend([("gate".into(), mx4p), ("up".into(), mx4p)]);
        p
    };
    let g_lo = moe_down_graph(640, [32, 6, 512, 576], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16).pinned(mk_pins(BF16_FORM));
    let has_e = |r, e| {
        lower(&g_lo, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.source().entry() == e)
    };
    assert!(has_e(1, "ds41_pmx4_gu") && has_e(5, "ds41_pmx4_grp"));
    assert!(has_e(640, "ds41_mx4_guq_bn96p") && has_e(640, "ds41_mx4_dmres_sq_bf16"));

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
    let mut rng = Noise(0x4D58_3450);
    for (r, ne, hid, lim, bf16, hot) in [
        (1usize, 16u64, 512u64, 10.0f32, true, false),
        (1, 16, 1024, 10.0, false, false),
        (5, 16, 512, 10.0, true, false),
        (5, 8, 1024, 0.0, false, false),
        (64, 16, 512, 10.0, true, false),
        (192, 16, 512, 10.0, true, false),
        (192, 16, 512, 0.0, true, true),
    ] {
        if r >= 64 && plat.mxfp8_tile().is_none() {
            continue;
        }
        let g = moe_down_graph(256, [ne, 6, hid, 576], lim);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default().on(plat.clone()).pinned(mk_pins(io));
        if r >= 64 {
            d = d.with_compute(Compute::Bf16);
        }
        let plan = lower(&g, 0, &[(Rows, r as u64)], &d).unwrap();
        let entry = if r >= 64 {
            "ds41_mx4_guq_bn96p"
        } else if r >= 5 {
            "ds41_pmx4_grp"
        } else {
            "ds41_pmx4_gu"
        };
        assert!(
            plan.steps
                .iter()
                .any(|st| st.kernel.source().entry() == entry)
        );
        let cfg = MoeParity {
            dims: [r, ne as usize, 6, hid as usize, 576],
            bf16,
            add_b: false,
            hot,
            min_cos: if r >= 64 || bf16 { 0.998 } else { 0.99999 },
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("p r={r}"),
        );
    }
}
