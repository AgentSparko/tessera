//! Lowering and CUDA parity tests for BN=256 grouped MXFP4 dmix.

use tessera_cuda_ds41 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::rows as platform_rows;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Graph, NodeId, Op, PathSeg, Port, Role, Row, Select, Stage, TensorType,
    Weight as GWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Limits, LowerPlatform, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{picked_ffn, push_node};
use tessera_testkit::{Noise, cosine_f32};

fn sm121_dev(form: &'static dyn Load, out: &'static dyn Load) -> Device {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    (p.limits.lanes, p.limits.group_bytes, p.limits.compiler) = (32, 48 * 1024, true);
    p.row = platform_rows().into_iter().find(|r| r.mxfp8_tile.is_some());
    Device::default()
        .on(p)
        .pinned(Pins::all(form).activations(BF16_FORM).outputs(out))
        .with_compute(Compute::Bf16)
}

fn clamped_moe_down(max_rows: u64, [ex, tk, hid, ffn]: [u64; 4], lim: f32) -> Graph {
    let mut g = picked_ffn(max_rows, [ex, tk, hid, ffn], true, false);
    let mul = g.entries[0].outputs[0].node;
    let silu = g.nodes[mul.0 as usize].args[0];
    let up = g.nodes[mul.0 as usize].args[1];
    let gate = g.nodes[silu.0 as usize].args[0];
    let ty = g.nodes[gate.0 as usize].ty.clone();
    let gmin = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Min(lim)])),
        vec![gate],
        ty.clone(),
    );
    let gsilu = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![gmin],
        ty.clone(),
    );
    let umin = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Min(lim)])),
        vec![up],
        ty.clone(),
    );
    let umax = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Max(-lim)])),
        vec![umin],
        ty.clone(),
    );
    let mid = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![gsilu, umax],
        ty,
    );
    let ids_node = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { port: 1, .. }))
        .unwrap();
    let wi = g.weights.len() as u32;
    let wd_sh = vec![ex.into(), hid.into(), ffn.into()];
    g.weights.push(GWeight {
        path: vec![PathSeg::Field("wd".into())],
        ty: TensorType::new(wd_sh.clone(), DType::F32),
    });
    let wd = push_node(
        &mut g,
        Op::Weight(wi),
        vec![],
        TensorType::new(wd_sh, DType::F32),
    );
    let gp = g.entries[0].inputs.len() as u32;
    let g_ty = TensorType::new(vec![Rows.into(), tk.into()], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Tokens,
        ty: g_ty.clone(),
    });
    let gates = push_node(&mut g, Op::Input { entry: 0, port: gp }, vec![], g_ty);
    let pd = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![wd, NodeId(ids_node as u32)],
        TensorType::new(
            vec![Rows.into(), tk.into(), hid.into(), ffn.into()],
            DType::F32,
        ),
    );
    let down = push_node(
        &mut g,
        Op::Matmul,
        vec![mid, pd],
        TensorType::new(vec![Rows.into(), tk.into(), hid.into()], DType::F32),
    );
    let out = push_node(
        &mut g,
        Op::Mix(1),
        vec![down, gates],
        TensorType::new(vec![Rows.into(), hid.into()], DType::F32),
    );
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn dmix_bn256_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_wide = clamped_moe_down(320, [16, 6, 2048, 576], 10.0);
    let mut dev = sm121_dev(mx4, F32_FORM);
    let has_e =
        |p: &tessera_lower::Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    // Default sm_121 enables resident down_proj (<=2048 rows) and BM=128 gu_q.
    let p64_r = lower(&g_wide, 0, &[(Rows, 64)], &dev).unwrap();
    assert!(has_e(&p64_r, "ds41_mx4_dmres_sq_f32"));
    let p320_r = lower(&g_wide, 0, &[(Rows, 320)], &dev).unwrap();
    assert!(has_e(&p320_r, "ds41_mx4_gu_q") && has_e(&p320_r, "ds41_mx4_dmres_sq_f32"));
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

    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let p0 = lower(
        &clamped_moe_down(16, [8, 4, 128, 128], 10.0),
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
        let mut g = clamped_moe_down(256, [16, 6, hid, 576], 10.0);
        if add_b {
            let bp = g.entries[0].inputs.len() as u32;
            let ty = TensorType::new(vec![Rows.into(), hid.into()], DType::F32);
            g.entries[0].inputs.push(Port {
                role: Role::Tokens,
                ty: ty.clone(),
            });
            let b = push_node(&mut g, Op::Input { entry: 0, port: bp }, vec![], ty.clone());
            let prev = g.entries[0].outputs[0].node;
            g.entries[0].outputs[0].node =
                push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![prev, b], ty);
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
        let (ex, tk, ffn) = (16usize, 6usize, 576usize);
        let mut mk_w = |sh: Vec<usize>| {
            let raw: Vec<f32> = (0..sh.iter().product())
                .map(|_| rng.draw() * 0.25)
                .collect();
            let b = mx4.pack(&raw);
            (Tensor::f32(sh, mx4.unpack_all(&b)), Weight::Packed(mx4, b))
        };
        let (wg_r, wg) = mk_w(vec![ex, ffn, hid as usize]);
        let (wu_r, wu) = mk_w(vec![ex, ffn, hid as usize]);
        let (wd_r, wd) = mk_w(vec![ex, hid as usize, ffn]);
        let xr: Vec<f32> = (0..rows * hid as usize).map(|_| rng.draw() * 0.5).collect();
        let xt = Tensor::f32(
            vec![rows, hid as usize],
            if bf16 { BF16_FORM.roundtrip(&xr) } else { xr },
        );
        let it = Tensor::u32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| ((i * 7 + 3) as u32) % ex as u32)
                .collect(),
        );
        let gt = Tensor::f32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| 0.1 + 0.05 * (i % 5) as f32)
                .collect(),
        );
        let mut ins = vec![xt, it, gt];
        if add_b {
            let br: Vec<f32> = (0..rows * hid as usize).map(|_| rng.draw() * 0.3).collect();
            ins.push(Tensor::f32(
                vec![rows, hid as usize],
                if bf16 { BF16_FORM.roundtrip(&br) } else { br },
            ));
        }
        let want = run(&g, &[wg_r, wu_r, wd_r], 0, &ins).unwrap();
        let mut exe = open(plan, &s).unwrap();
        for (i, w) in [&wg, &wu, &wd].into_iter().enumerate() {
            exe.load_weight(i as u32, w).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos > 0.998,
            "rows={rows} hid={hid} bf16={bf16} evict={evict} cos={cos}"
        );
    }
}

#[test]
fn moe_residual_bf16() {
    use tessera_graph::{Composite, Region};
    use tessera_lower::Site;

    let mx4 = named("mxfp4").unwrap();
    let mut g = clamped_moe_down(256, [16, 6, 512, 576], 10.0);
    let bp = g.entries[0].inputs.len() as u32;
    let ty = TensorType::new(vec![Rows.into(), 512u64.into()], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Tokens,
        ty: ty.clone(),
    });
    let b = push_node(&mut g, Op::Input { entry: 0, port: bp }, vec![], ty.clone());
    let mix = g.entries[0].outputs[0].node;
    let add = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![mix, b],
        ty.clone(),
    );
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
        &clamped_moe_down(16, [8, 4, 128, 128], 10.0),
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
        let g = clamped_moe_down(320, [ex as u64, tk as u64, hid as u64, ffn as u64], 10.0);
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
        let mut mk_w = |sh: Vec<usize>| {
            let raw: Vec<f32> = (0..sh.iter().product())
                .map(|_| rng.draw() * 0.25)
                .collect();
            let b = mx4.pack(&raw);
            (Tensor::f32(sh, mx4.unpack_all(&b)), Weight::Packed(mx4, b))
        };
        let (wg_r, wg) = mk_w(vec![ex, ffn, hid]);
        let (wu_r, wu) = mk_w(vec![ex, ffn, hid]);
        let (wd_r, wd) = mk_w(vec![ex, hid, ffn]);
        let xr: Vec<f32> = (0..rows * hid).map(|_| rng.draw() * 0.5).collect();
        let xt = Tensor::f32(
            vec![rows, hid],
            if bf16 { BF16_FORM.roundtrip(&xr) } else { xr },
        );
        let it = Tensor::u32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| {
                    if hot {
                        (i % 4) as u32
                    } else {
                        ((i * 7 + 3) % ex) as u32
                    }
                })
                .collect(),
        );
        let gt = Tensor::f32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| 0.1 + 0.05 * (i % 5) as f32)
                .collect(),
        );
        let ins = vec![xt, it, gt];
        let want = run(&g, &[wg_r, wu_r, wd_r], 0, &ins).unwrap();
        let mut exe = open(plan, &s).unwrap();
        for (i, w) in [&wg, &wu, &wd].into_iter().enumerate() {
            exe.load_weight(i as u32, w).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos > 0.998, "rows={rows} bf16={bf16} hot={hot} cos={cos}");
    }
}
