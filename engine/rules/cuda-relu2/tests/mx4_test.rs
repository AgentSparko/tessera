//! Lowering and CUDA parity tests for picked MXFP4 MoE rules.

use tessera_cuda_ds41 as _;
use tessera_cuda_int8 as _;
use tessera_cuda_relu2 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::Backend;
use tessera_graph::{
    Act, DType, Dim,
    DimName::{Experts, Ffn, Hidden, Rows, TopK},
    Entry, EntryKind, Graph, NodeId, Op, Order, Output, PathSeg, Port, Role, Row, Select, Stage,
    TensorType, Weight as GWeight,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Plan, Shape, Weight, lower};
use tessera_rule_cases::testing::{
    cuda::{mx_dev, pack_wt},
    gpu_runs,
    mx4::{
        MoeParity, attach_down_mix, check_mix, check_moe_parity, clamped_ffn, cuda_env, has_entry,
        io_pins, moe_down_graph, mx4_dev, with_bias_out, with_cuda,
    },
    run_on,
    trellis::{scope_node, scoped_recipe},
};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{picked_ffn, push_node, push_relu2};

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
fn ds41_pmx4_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_lo = moe_down_graph(640, [32, 6, 512, 576], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let has_k = |g: &Graph, r, k| {
        lower(g, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == k)
    };
    assert!(has_k(&g_lo, 1, "ds41_pmx4_gu") && has_k(&g_lo, 1, "ds41_pmx4_dmix"));
    assert!(has_k(&g_lo, 5, "ds41_pmx4_grp") && has_k(&g_lo, 5, "ds41_pmx4_dgrp"));
    let p64 = lower(&g_lo, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(
        p64.steps
            .iter()
            .filter(|s| s.kernel.name() == "ds41_mx4_quant")
            .count(),
        1
    );
    assert!(has_entry(&p64, "ds41_mx4_gu_q_bm64") && has_entry(&p64, "ds41_mx4_dmres_sq_bf16"));
    let p640 = lower(&g_lo, 0, &[(Rows, 640)], &dev).unwrap();
    assert!(has_entry(&p640, "ds41_mx4_guq_bn96") && has_entry(&p640, "ds41_mx4_dmres_sq_bf16"));
    let p_add = lower(&with_bias_out(g_lo.clone(), 512), 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(p_add.steps.last().unwrap().kernel.name(), "ds41_mx4_dmix");
    assert_eq!(p_add.steps.len(), p64.steps.len());
    let g_real = moe_down_graph(384, [384, 6, 5120, 576], 10.0);
    assert!(
        has_k(&g_real, 1, "ds41_pmx4_dmix")
            && has_k(&g_real, 5, "ds41_pmx4_dgrp")
            && has_k(&g_real, 96, "ds41_pmx4_dgrp")
            && has_k(&g_real, 384, "ds41_mx4_dmix")
    );
    let mut dev_tc = dev.clone();
    dev_tc.knobs.parse("cuda_ds41_pmx4:tc=1").unwrap();
    assert!(
        lower(&g_real, 0, &[(Rows, 96)], &dev_tc)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == "ds41_pmx4_dgrp_tc")
    );
    let Some((plat, s)) = cuda_env() else {
        return;
    };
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
    let row = |g: &mut Graph, st, a| push_node(g, Op::Row(Row(vec![st])), vec![a], ty.clone());
    let mut act_in = up;
    if clamp > 0.0 {
        let s0 = row(&mut g, Stage::Scale(clamp.recip()), up);
        let th = row(&mut g, Stage::Act(Act::Tanh), s0);
        act_in = row(&mut g, Stage::Scale(clamp), th);
    }
    g.entries[0].outputs[0].node = push_relu2(&mut g, act_in, ty);
    g
}

fn moe_relu2_graph(max_rows: u64, dims: [u64; 4], clamp: f32) -> Graph {
    attach_down_mix(relu2_ffn(max_rows, dims, clamp), dims)
}

#[test]
fn ds41_mx4_relu2_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let has_e = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let dev_f32 = dev
        .clone()
        .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(F32_FORM));
    let mut d256 = dev_f32.clone();
    d256.knobs.parse("cuda_grouped_mx4:dmix_bn256=2").unwrap();
    for ffn in [2048u64, 4096] {
        let g = moe_relu2_graph(2048, [512, 10, 768, ffn], 16.0);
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
        let pf32 = lower(&g, 0, &[(Rows, 2048)], &dev_f32).unwrap();
        assert!(has_e(&pf32, "ds41_mx4_r2q_bm64") && has_e(&pf32, "ds41_mx4_dmix_sq_bm64_f32"));
        let p256 = lower(&g, 0, &[(Rows, 2048)], &d256).unwrap();
        assert!(has_e(&p256, "ds41_mx4_r2q_bm64") && has_e(&p256, "ds41_mx4_dm256_sqm64_f32"));
    }
    let g = moe_relu2_graph(2048, [512, 10, 768, 4096], 16.0);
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
    check_mix(g, exe, mx4, &mut Noise(7123), c, "sparse", true)
}

fn relu2_moe(ex: u64, tk: u64, hid: u64, ffn: u64) -> Graph {
    let mut g = moe_down_graph(128, [ex, tk, hid, ffn], 0.0);
    let (mix, down) = (g.nodes.pop().unwrap(), g.nodes.pop().unwrap());
    let ty = g.nodes[down.args[0].0 as usize].ty.clone();
    let sq = push_relu2(&mut g, down.args[0], ty);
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
    let red_mr = |step: &tessera_lower::Step| {
        let a = &step.launches()[0].args;
        Some(a[8].u32()? * a[11].u32()?)
    };
    let chk = |rows, want, mr, d: &Device| {
        let mut st = lower(&g_m5, 0, &[(Rows, rows)], d).unwrap().steps;
        let (r, z) = (st.pop().unwrap(), st.pop().unwrap());
        let r_src = r.kernel.source();
        let got_r = (r.kernel.name(), r_src.entry(), red_mr(&r));
        assert_eq!(
            got_r,
            ("ds41_pmx4_zskip_red", "ds41_pmx4_zskip_red_w4", Some(mr))
        );
        assert_eq!((z.kernel.name(), z.launches().len()), (want, 1));
        assert_eq!(z.kernel.source().entry(), format!("{want}_w4"));
        assert!(matches!(
            z.launches()[0].shape,
            Shape::Grid { threads: 128, .. }
        ));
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
    let g_tp2 = relu2_moe(128, 10, 768, 2048);
    for (r, want, mr, d) in [
        (1, "ds41_pmx4_dmix_zskip_w4", 80, &g84),
        (4, "ds41_pmx4_dgrp_zskip_w4", 40, &g84),
    ] {
        let p = lower(&g_tp2, 0, &[(Rows, r)], d).unwrap();
        assert!(
            has_entry(&p, want)
                && has_entry(&p, "ds41_pmx4_zskip_red_w4")
                && red_mr(p.steps.last().unwrap()) == Some(mr)
        );
    }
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
    let p_pre = lower(&g_pre, 0, &[(Rows, 64)], &on).unwrap();
    assert_eq!(p_pre.steps.last().unwrap().kernel.name(), "ds41_mx4_dmix");
    assert_eq!(p_pre.steps.last().unwrap().kernel.order(), Order::Any);
    let g_r2 = moe_relu2_graph(256, [8, 2, 512, 576], 16.0);
    let p_r2 = lower(&g_r2, 0, &[(Rows, 64)], &on).unwrap();
    assert_eq!(
        p_r2.steps
            .iter()
            .find(|s| s.kernel.source().entry() == "ds41_mx4_r2q_bm64")
            .unwrap()
            .kernel
            .order(),
        Order::PerConfig
    );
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

fn relu2_down_only(ffn: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Experts, 8),
        Dim::fixed(TopK, 4),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Ffn, ffn),
    ]);
    let (x_ty, ids_ty, g_ty, w_ty) = (
        TensorType::new([Rows, TopK, Ffn], DType::F32),
        TensorType::new([Rows, TopK], DType::U32),
        TensorType::new([Rows, TopK], DType::F32),
        TensorType::new([Experts, Hidden, Ffn], DType::F32),
    );
    let [x, ids, gates] = [(0, x_ty.clone()), (1, ids_ty.clone()), (2, g_ty.clone())]
        .map(|(p, t)| push_node(&mut g, Op::Input { entry: 0, port: p }, vec![], t));
    g.weights.push(GWeight {
        path: vec![PathSeg::Field("wd".into())],
        ty: w_ty.clone(),
    });
    let wd = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    let sq = push_relu2(&mut g, x, x_ty.clone());
    let pd_ty = TensorType::new([Rows, TopK, Hidden, Ffn], DType::F32);
    let dn_ty = TensorType::new([Rows, TopK, Hidden], DType::F32);
    let out_ty = TensorType::new([Rows, Hidden], DType::F32);
    let pd = push_node(&mut g, Op::Select(Select::Gather), vec![wd, ids], pd_ty);
    let dn = push_node(&mut g, Op::Matmul, vec![sq, pd], dn_ty);
    let out = push_node(&mut g, Op::Mix(1), vec![dn, gates], out_ty);
    let inputs = [x_ty, ids_ty, g_ty].map(|ty| Port {
        role: Role::Tokens,
        ty,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: inputs.to_vec(),
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn pack_zskip_blks(k_blks: usize, blks: &[u32]) -> (Vec<u8>, Vec<f32>) {
    let (mut w, mut x) = (
        vec![0u8; 8 * 256 * k_blks * 17],
        vec![0.0; 16 * k_blks * 32],
    );
    for &spec in blks {
        let (kb, sc) = ((spec >> 24) as usize, ((spec >> 16) & 0xFF) as u8);
        let pay = [(spec & 0xFF) as u8, ((spec >> 8) & 0xFF) as u8];
        for i in 0..4 {
            if ((pay[i / 2] >> ((i & 1) * 4)) & 0xF) != 0 {
                x[kb * 32 + i] = 1.0;
            }
        }
        for col in 0..256 {
            let b = (col * k_blks + kb) * 17;
            (w[b], w[b + 1], w[b + 2]) = (sc, pay[0], pay[1]);
        }
    }
    (w, x)
}

#[test]
fn zskip_overflow_parity() {
    let mx4 = named("mxfp4").unwrap();
    let gpu = runs().into_iter().find(|s| {
        s.gpu() == Some(Backend::Cuda)
            && tessera_run::sizer::platform(s).backend == Backend::Cuda.name()
    });
    let mut base_d = mx_dev("sm_121", mx4, Compute::Bf16)
        .pinned(Pins::all(mx4).activations(F32_FORM).outputs(F32_FORM));
    if let Some(s) = &gpu {
        base_d.platform = Device::guess(s).platform;
    }
    base_d.knobs.set("cuda_ds41_pmx4:zskip", 1).unwrap();
    let eval = |s, p, w, x: Vec<f32>, k: usize, nz: usize, gv: f32| {
        let (mut ids, mut gates) = (vec![1u32; 16], vec![0.0f32; 16]);
        ids[..nz].fill(0);
        gates[0] = gv;
        let ins = [
            Tensor::f32(vec![4, 4, k], x),
            Tensor::u32(vec![4, 4], ids),
            Tensor::f32(vec![4, 4], gates),
        ];
        run_on(p, s, &[Weight::Packed(mx4, w)], &ins)
            .floats()
            .unwrap()
            .to_vec()
    };
    let (g_can, g_gate) = (relu2_down_only(1024), relu2_down_only(2048));
    // Packed block spec: (kb<<24)|(scale<<16)|(byte1<<8)|byte0.
    let c1: &[u32] = &[0x00FE_000A, 0x04FE_0002, 0x05FE_0002, 0x06FE_000A];
    let c2: &[u32] = &[
        0x00FE_000A,
        0x08FE_0002,
        0x0CFE_0002,
        0x10FE_000A,
        0x14FE_000A,
        0x18FE_0002,
    ];
    for &(grp, ks, want, blks) in &[
        (0u64, 1u64, "ds41_pmx4_dmix_zskip_w4", &[0x00FE_00A2][..]),
        (1, 4, "ds41_pmx4_dgrp_zskip_w4", c1),
        (0, 8, "ds41_pmx4_dmix_zskip_w4", c2),
    ] {
        let mut d = base_d.clone();
        d.knobs.set("cuda_ds41_pmx4:dmix_grp", grp).unwrap();
        d.knobs.set("cuda_ds41_pmx4:zskip_ks", ks).unwrap();
        let plan = lower(&g_can, 0, &[(Rows, 4)], &d).unwrap();
        assert!(has_entry(&plan, want) && has_entry(&plan, "ds41_pmx4_zskip_red_w4"));
        let Some(s) = &gpu else { continue };
        let (mut w, mut x) = pack_zskip_blks(32, blks);
        if grp == 0 && ks == 1 {
            (0..256).for_each(|c| w[c * 32 * 17 + 5] = 0xA2);
            x[..10].fill(1.0);
        }
        let out = eval(s, plan, w, x, 1024, 1, 1.0);
        assert!(out[..256].iter().all(|v| v.is_finite() && *v == 0.0));
    }
    // Gate, reduction, BF16-round, and true-inf overflow checks.
    let m0: &[u32] = &[0x00FE_0002, 0x04E4_222E];
    let m1: &[u32] = &[
        0x00FE_0002,
        0x04E4_222E,
        0x10FE_0002,
        0x14E4_222E,
        0x20FE_000A,
    ];
    let mb: &[u32] = &[0x00FE_0002, 0x01F6_000A, 0x02FE_0002, 0x04E5_222E];
    for (out_f, gv, blks, want_bits) in [
        (F32_FORM, 2.0, m0, f32::MAX.to_bits()),
        (F32_FORM, 1.0, m1, 0x7efffffe),
        (BF16_FORM, 1.0, mb, 0x7f7f0000),
        (F32_FORM, 2.0, &[0x00FE_0002][..], f32::INFINITY.to_bits()),
        (BF16_FORM, 2.0, &[0x00FE_0002][..], f32::INFINITY.to_bits()),
    ] {
        for (grp, want) in [
            (0u64, "ds41_pmx4_dmix_zskip_w4"),
            (1, "ds41_pmx4_dgrp_zskip_w4"),
        ] {
            let mut d = base_d
                .clone()
                .pinned(Pins::all(mx4).activations(F32_FORM).outputs(out_f));
            d.knobs.set("cuda_ds41_pmx4:dmix_grp", grp).unwrap();
            d.knobs.set("cuda_ds41_pmx4:zskip_ks", 4).unwrap();
            let plan = lower(&g_gate, 0, &[(Rows, 4)], &d).unwrap();
            assert!(has_entry(&plan, want) && has_entry(&plan, "ds41_pmx4_zskip_red_w4"));
            let Some(s) = &gpu else { continue };
            let (w, x) = pack_zskip_blks(64, blks);
            let out = eval(s, plan, w, x, 2048, 1, gv);
            assert!(out[..256].iter().all(|v| v.to_bits() == want_bits));
        }
    }
    let mut d_ord = base_d.clone();
    d_ord.knobs.set("cuda_ds41_pmx4:dmix_grp", 1).unwrap();
    assert!(has_entry(
        &lower(&g_can, 0, &[(Rows, 4)], &d_ord).unwrap(),
        "ds41_pmx4_dgrp_zskip_w4"
    ));
    let Some(s) = &gpu else { return };
    let (w_ord, _) = pack_zskip_blks(32, &[0x007F_2A02]);
    for peer_k1 in [false, true] {
        let mut x = vec![0.0f32; 16 * 1024];
        (x[0], x[2], x[3]) = (8192.0, 8192.0, 1.0);
        if peer_k1 {
            x[1025] = 1.0;
        }
        let plan = lower(&g_can, 0, &[(Rows, 4)], &d_ord).unwrap();
        assert_eq!(
            eval(s, plan, w_ord.clone(), x, 1024, 4, 1.0)[0].to_bits(),
            1.0f32.to_bits()
        );
    }
}

#[test]
fn ds41_mxfp4p_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let mk_pins = |io, down_p: bool| {
        let mut p = Pins::all(mx4).activations(io).outputs(io);
        p.named.extend([("gate".into(), mx4p), ("up".into(), mx4p)]);
        if down_p {
            p.named.push(("wd".into(), mx4p));
        }
        p
    };
    let g_lo = moe_down_graph(640, [32, 6, 512, 576], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16).pinned(mk_pins(BF16_FORM, false));
    let has_e = |d: &Device, g: &Graph, r, e| has_entry(&lower(g, 0, &[(Rows, r)], d).unwrap(), e);
    assert!(has_e(&dev, &g_lo, 1, "ds41_pmx4_gu") && has_e(&dev, &g_lo, 5, "ds41_pmx4_grp"));
    assert!(
        has_e(&dev, &g_lo, 640, "ds41_mx4_guq_bn96p")
            && has_e(&dev, &g_lo, 640, "ds41_mx4_dmres_sq_bf16")
    );
    let dev_d = mx_dev("sm_121", mx4, Compute::Bf16).pinned(mk_pins(BF16_FORM, true));
    let g_add = with_bias_out(g_lo.clone(), 512);
    let mut dev_d3 = dev_d.clone();
    dev_d3.knobs.parse("cuda_grouped_mx4:dmix_res=3").unwrap();
    assert!(
        has_e(&dev_d, &g_lo, 1, "ds41_pmx4_dmix")
            && has_e(&dev_d, &g_lo, 5, "ds41_pmx4_dgrp")
            && has_e(&dev_d, &g_lo, 24, "ds41_pmx4_dgrp")
            && has_e(&dev_d, &g_lo, 640, "ds41_mx4_dmr256p_sq")
            && has_e(&dev_d, &g_add, 64, "ds41_mx4_dmr256p_sq")
            && has_e(&dev_d3, &g_lo, 640, "ds41_mx4_dmr128p_sq")
            && has_e(&dev_d3, &g_add, 64, "ds41_mx4_dmr128p_sq")
    );
    let p_bn128 = lower(&g_lo, 0, &[(Rows, 5)], &dev_d).unwrap();
    let d_bn128 = p_bn128.steps.last().unwrap();
    assert_eq!(d_bn128.launches()[1].shape, Shape::grid((4, 30), 256));
    let mut dev_bn64 = dev_d.clone();
    dev_bn64.knobs.parse("cuda_ds41_pmx4:dgrp_bn128=0").unwrap();
    let p_bn64 = lower(&g_lo, 0, &[(Rows, 5)], &dev_bn64).unwrap();
    let d_bn64 = p_bn64.steps.last().unwrap();
    assert_eq!(d_bn64.launches()[1].shape, Shape::grid((8, 30), 128));
    let mut p_d3u = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
    p_d3u.named.push(("wd".into(), mx4p));
    let mut dev_d3u = mx_dev("sm_121", mx4, Compute::Bf16).pinned(p_d3u);
    dev_d3u.knobs.parse("cuda_grouped_mx4:dmix_res=3").unwrap();
    dev_d3u
        .knobs
        .parse("cuda_grouped_mx4:routed_ffn=0")
        .unwrap();
    assert!(has_e(&dev_d3u, &g_add, 64, "ds41_mx4_dmr128p_bf16"));

    let Some((plat, s)) = cuda_env() else {
        return;
    };
    let mut rng = Noise(0x4D58_3450);
    #[rustfmt::skip]
    let cases = [
        (1usize, 16u64, 512u64, 10.0f32, true, false, false, false, 0u8),
        (1, 16, 1024, 10.0, false, false, false, false, 0),
        (5, 16, 512, 10.0, true, false, false, false, 0),
        (5, 8, 1024, 0.0, false, false, false, false, 0),
        (64, 16, 512, 10.0, true, false, false, false, 0),
        (192, 16, 512, 10.0, true, false, false, false, 0),
        (192, 16, 512, 0.0, true, true, false, false, 0),
        (1, 16, 512, 10.0, true, false, true, false, 0),
        (1, 16, 1024, 10.0, false, false, true, false, 0),
        (5, 16, 512, 10.0, true, false, true, false, 0),
        (5, 8, 1024, 0.0, false, false, true, false, 0),
        (5, 8, 544, 10.0, true, false, true, false, 0),
        (5, 8, 544, 0.0, false, false, true, false, 0),
        (24, 32, 512, 10.0, true, false, true, false, 0),
        (64, 16, 512, 10.0, true, false, true, true, 0),
        (192, 16, 512, 0.0, true, true, true, false, 0),
        (64, 16, 512, 10.0, true, false, true, true, 3),
        (192, 16, 512, 0.0, true, true, true, false, 3),
    ];
    for (r, ne, hid, lim, bf16, hot, down_p, add_b, res) in cases {
        if r >= 24 && plat.mxfp8_tile().is_none() {
            continue;
        }
        let base = moe_down_graph(256, [ne, 6, hid, 576], lim);
        let g = if add_b {
            with_bias_out(base, hid)
        } else {
            base
        };
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(plat.clone())
            .pinned(mk_pins(io, down_p));
        if r >= 24 {
            d = d.with_compute(Compute::Bf16);
        }
        if r == 24 {
            d.knobs.parse("cuda_ds41_pmx4:tc=1").unwrap();
        }
        if res == 3 {
            d.knobs.parse("cuda_grouped_mx4:dmix_res=3").unwrap();
            d.knobs.parse("cuda_grouped_mx4:dmix_gn=4").unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, r as u64)], &d).unwrap();
        let entry = match (r, down_p, res) {
            (64.., true, 3) => "ds41_mx4_dmr128p_sq",
            (64.., true, _) => "ds41_mx4_dmr256p_sq",
            (64.., false, _) => "ds41_mx4_guq_bn96p",
            (24, true, _) => "ds41_pmx4_dgrp_tc",
            (5.., true, _) => "ds41_pmx4_dgrp",
            (5.., false, _) => "ds41_pmx4_grp",
            (_, true, _) => "ds41_pmx4_dmix",
            (_, false, _) => "ds41_pmx4_gu",
        };
        assert!(has_entry(&plan, entry), "missing {entry} r={r} dp={down_p}");
        let cfg = MoeParity {
            dims: [r, ne as usize, 6, hid as usize, 576],
            bf16,
            add_b,
            hot,
            min_cos: if r >= 24 || bf16 { 0.998 } else { 0.99999 },
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("p r={r} dp={down_p} res={res}"),
        );
    }
    if plat.mxfp8_tile().is_some() {
        let g = with_bias_out(moe_down_graph(256, [16, 6, 512, 576], 10.0), 512);
        let mut p = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
        p.named.push(("wd".into(), mx4p));
        let mut d = Device::default()
            .on(plat)
            .with_compute(Compute::Bf16)
            .pinned(p);
        d.knobs.parse("cuda_grouped_mx4:dmix_res=3").unwrap();
        d.knobs.parse("cuda_grouped_mx4:dmix_gn=4").unwrap();
        d.knobs.parse("cuda_grouped_mx4:routed_ffn=0").unwrap();
        let plan = lower(&g, 0, &[(Rows, 64)], &d).unwrap();
        assert!(has_entry(&plan, "ds41_mx4_dmr128p_bf16"));
        let cfg = MoeParity {
            dims: [64, 16, 6, 512, 576],
            bf16: true,
            add_b: true,
            hot: false,
            min_cos: 0.998,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            "dmr128p_bf16",
        );
    }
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
            let d = mx4_dev(&cplat, io_pins(mx4, bf16), &ks);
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
fn wide_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let g = moe_relu2_graph(4096, [512, 10, 768, 4096], 16.0);
    let base = mx_dev("sm_121", mx4, Compute::Bf16);
    let plan = |graph: &Graph, mut d: Device, rows, wide| {
        d.knobs.set("cuda_grouped_mx4:w4a8_wide", wide).unwrap();
        d.knobs.set("cuda_grouped_mx4:min_rpe", 0).unwrap();
        lower(graph, 0, &[(Rows, rows)], &d).unwrap()
    };
    let entries = |p: Plan| {
        p.steps
            .iter()
            .map(|s| s.kernel.source().entry().to_string())
            .collect::<Vec<_>>()
    };
    for rows in [1, 4, 32, 128, 255] {
        let run = |w| entries(plan(&g, base.clone(), rows, w));
        assert_eq!(run(3), run(0));
    }
    for (arch, comp) in [("sm_90", Compute::Bf16), ("sm_121", Compute::Exact)] {
        let p = plan(&g, mx_dev(arch, mx4, comp), 2048, 3);
        assert!(!p.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    }
    for (rows, bm, up, down, sm, dm, tiles) in [
        (256, 64, "r2w256_m64", "dm384sq", 66_368, 90_944, 2),
        (2048, 64, "r2w256_m64", "dm384sq", 66_368, 90_944, 2),
        (4096, 128, "r2w256_m128", "dm256ks", 83_520, 83_520, 3),
    ] {
        for wide in 1..=3 {
            let io = if wide == 2 { F32_FORM } else { BF16_FORM };
            let d = base
                .clone()
                .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(io));
            let p = plan(&g, d, rows, wide);
            let check = |name: &str, bytes, across, on| {
                let entry = format!("ds41_mx4_{name}");
                let step = p.steps.iter().find(|s| s.kernel.source().entry() == entry);
                assert_eq!(step.is_some(), on, "{entry} rows={rows} wide={wide}");
                if let Some(s) = step {
                    assert_eq!(s.kernel.needs().dynamic_shared, bytes);
                    let y = 512 + (rows as usize * 10).div_ceil(bm);
                    assert_eq!(
                        s.launches().last().unwrap().shape,
                        Shape::grid((across, y), 512)
                    );
                }
            };
            check(up, sm, 16, wide & 1 != 0);
            check(&format!("{down}_{}", io.name()), dm, tiles, wide & 2 != 0);
        }
    }
    let mut single = base.clone();
    single.knobs.set("cuda_grouped_mx4:routed_ffn", 0).unwrap();
    let p = entries(plan(&g, single, 2048, 3));
    assert!(p.iter().any(|s| s == "ds41_mx4_dm384_bf16"));
    let tail = moe_relu2_graph(256, [8, 2, 576, 576], 16.0);
    assert_eq!(
        entries(plan(&tail, base.clone(), 256, 0)),
        entries(plan(&tail, base, 256, 3))
    );
}

#[test]
fn wide_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let mx4 = named("mxfp4").unwrap();
    let rows = 257;
    let g = moe_relu2_graph(rows as u64, [8, 2, 768, 512], 16.0);
    let probe = lower(&g, 0, &[(Rows, 2)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 90_944 {
        return;
    }
    let mut rng = Noise(0x4018);
    let weights = [[8, 512, 768], [8, 768, 512]].map(|s| pack_wt(mx4, s.to_vec(), &mut rng).1);
    let mut x: Vec<_> = (0..rows * 768).map(|_| rng.draw() * 0.5).collect();
    x[..768].fill(0.0);
    let inputs = [
        Tensor::f32(vec![rows, 768], BF16_FORM.roundtrip(&x)),
        Tensor::u32(
            vec![rows, 2],
            (0..rows).flat_map(|i| [0, (i % 7 + 1) as u32]).collect(),
        ),
        Tensor::f32(vec![rows, 2], [1.0, 0.25].repeat(rows)),
    ];
    for (bm, io) in [(64, BF16_FORM), (128, F32_FORM)] {
        let mut d = Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(io));
        d.knobs.set("cuda_grouped_mx4:bm", bm).unwrap();
        d.knobs.set("cuda_grouped_mx4:dmix_res", 0).unwrap();
        let eval = |dev: &Device, enabled| {
            let p = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
            let has = |name: &str| {
                p.steps
                    .iter()
                    .any(|s| s.kernel.source().entry().starts_with(name))
            };
            assert_eq!(has("ds41_mx4_r2w"), enabled);
            assert_eq!(has("ds41_mx4_dm384"), enabled && bm == 64);
            assert_eq!(has("ds41_mx4_dm256ks"), enabled && bm == 128);
            run_on(p, &settings, &weights, &inputs)
        };
        let reference = eval(&d, false);
        d.knobs.set("cuda_grouped_mx4:w4a8_wide", 3).unwrap();
        let result = eval(&d, true);
        assert_eq!(
            tessera_testkit::max_abs_diff(reference.floats().unwrap(), result.floats().unwrap()),
            0.0
        );
    }
}
