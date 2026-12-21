//! CUDA picked trellis selection and parity tests.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, NodeId, Op, PathSeg, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Weight, explain};
use tessera_rule_cases::testing::trellis::{
    MoeSpec, PickedCase, PickedFix, entries, entry_of, first_out, gpu_platform, live_cuda, low,
    moe_dev, moe_graph, pack_form, pinned, scope_node, scoped_recipe, sm120,
};
use tessera_rule_cases::testing::trellis_graphs::picked_softcap_graph;
use tessera_run::open;
use tessera_testkit::graphs::{picked_trellis, push_node};
use tessera_testkit::{Noise, Scratch, cosine_f32, max_abs_diff};

const DIMS: [usize; 4] = [8, 4, 256, 256];

fn cuda_platform() -> Platform {
    sm120("NVIDIA sm_120", 188, 1792e9)
}
fn picked_plan(
    platform: &Platform,
    compute: Compute,
    g: &Graph,
    fix: &PickedFix,
    shape: (u64, bool, Option<&str>),
) -> Plan {
    let (m, bf16_out, want_entry) = shape;
    let mut pins = Pins::default().pin("w", fix.form);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default()
        .on(platform.clone())
        .with_compute(compute)
        .pinned(pins);
    let plan = low(g, m, &dev);
    if let Some(want) = want_entry {
        let entry = last_picked(&plan);
        assert_eq!(entry, want, "{} m={m} bf16={bf16_out}", fix.form.name());
    }
    plan
}
fn last_picked(plan: &Plan) -> &'static str {
    entry_of(
        plan.steps
            .iter()
            .rfind(|s| s.rule.starts_with("picked_trellis"))
            .unwrap(),
    )
}
#[test]
fn cuda_picked_trellis_selection() {
    let cuda = cuda_platform();
    let cases = [
        ("trellis_mix_pmcgx", 1u8, 0u32, "ptr_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", 0, 1, "ptr_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", 1, 2, "ptr_pmcgx_sk_t"),
        ("trellis_k2_pmcgx", 1, 0, "ptr_pmcgx_sk_t"),
        ("trellis_k3_pmcgx", 1, 0, "ptr_k3_pmcgx_sk_t"),
        ("trellis_k4_pmcgx", 1, 0, "ptr_k4_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", 2, 0, "ptr_gen_sk"),
        ("trellis_mix", 1, 0, "ptr_gen_sk"),
        ("trellis_mix_mul1", 1, 0, "ptr_gen_sk"),
        ("trellis_k2", 1, 0, "ptr_k2_mcg_sk"),
        ("trellis_k3", 1, 0, "ptr_k3_mcg_sk"),
        ("trellis_k4", 1, 0, "ptr_k4_mcg_sk"),
        ("trellis_k4", 2, 0, "ptr_gen_sk"),
        ("trellis_k4_pmul1x", 1, 0, "ptr_k4_pmul1x_sk"),
    ];
    for (fname, flags, post, want_entry) in cases {
        let (turned, repeat) = (flags != 2, flags != 0);
        let g = picked_trellis([128, 8, 2304, 1152], turned, repeat, post);
        let dev = pinned(&cuda, Compute::Exact, fname);
        let step = low(&g, 1, &dev)
            .steps
            .into_iter()
            .find(|s| s.rule == "picked_trellis");
        assert_eq!(
            entry_of(&step.unwrap()),
            want_entry,
            "{fname} {turned} {post}"
        );
        let r = explain(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname}: {}", r.format(10));
    }
}
#[test]
fn cuda_picked_softcap_selection() {
    let cuda = cuda_platform();
    let dev = pinned(&cuda, Compute::Bf16, "trellis_mix_pmcgx");
    for (post, cap) in [(3u32, 25.0f32), (4u32, 4.0f32), (5u32, 0.0f32)] {
        let g = picked_softcap_graph([128, 8, 2304, 1152], true, post, cap);
        for (m, want_entry) in [
            (1u64, "ptr_split_reduce"),
            (8, "ptr_pf1_pmcgx_t"),
            (64, "ptr_pf2_pmcgx_t"),
            (256, "ptr_pf4_pmcgx_t"),
            (512, "ptr_pre8_pmcgx_t"),
            (2048, "ptr_pre16_pmcgx_t"),
        ] {
            let plan = low(&g, m, &dev);
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(!names.iter().any(|nm| nm.starts_with("map")), "unfused map");
            assert_eq!(last_picked(&plan), want_entry, "post={post} m={m}");
            assert!(!explain(&g, 0, &[(Rows, m)], &dev).unwrap().has_fallbacks());
        }
    }
}
#[test]
fn cuda_picked_prefill_selection() {
    let (cuda, k4p) = (cuda_platform(), "trellis_k4_pmul1x");
    let cases = [
        ("trellis_mix_pmcgx", true, 512u64, true, "ptr_pre8_pmcgx_t"),
        ("trellis_mix_pmcgx", true, 2048, true, "ptr_pre16_pmcgx_t"),
        ("trellis_mix_pmcgx", true, 2048, false, "ptr_pf4_pmcgx_t"),
        ("trellis_k3_pmcgx", true, 512, true, "ptr_pre8_t"),
        ("trellis_k4_pmcgx", true, 2048, true, "ptr_pre16_k4_t"),
        ("trellis_mix_pmcgx", false, 512, true, "ptr_pre8_gen"),
        ("trellis_mix", true, 2048, true, "ptr_pre16_gen"),
        (k4p, true, 2048, true, "ptr_pre16_k4_pmul1x_t"),
        ("trellis_k2", true, 512, true, "ptr_pre8_k2_mcg_t"),
        ("trellis_k3", true, 512, true, "ptr_pre8_k3_mcg_t"),
        ("trellis_k4", true, 2048, true, "ptr_pre16_k4_mcg_t"),
        ("trellis_k4", false, 512, true, "ptr_pre8_gen"),
        ("trellis_k2", true, 2048, false, "ptr_pf4_k2_mcg"),
        ("trellis_k3", true, 2048, false, "ptr_pf4_k3_mcg"),
        ("trellis_k4", true, 2048, false, "ptr_pf4_k4_mcg"),
        (k4p, true, 2048, false, "ptr_pf4_k4_pmul1x"),
    ];
    for (fname, turned, m, bf16, last) in cases {
        let compute = if bf16 { Compute::Bf16 } else { Compute::Exact };
        let want: Vec<&str> = if bf16 {
            vec!["ptr_group", "ptr_prep", last]
        } else {
            vec!["ptr_group", last]
        };
        let g = picked_trellis([128, 8, 2304, 1152], turned, true, 0);
        let dev = pinned(&cuda, compute, fname);
        let plan = low(&g, m, &dev);
        let got = entries(&plan, |rule| rule.starts_with("picked_trellis"));
        assert_eq!(got, want, "{fname} turned={turned} m={m} {compute:?}");
        let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
    }
}
#[test]
fn cuda_prefill_sm_fallback() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    for arch in ["sm_80", "sm_89"] {
        let ids = ["cuda", arch, &format!("NVIDIA {arch}")];
        let plat = gpu_platform(ids, 188, 1792e9, [48 * 1024, 99 * 1024], false);
        let dev = pinned(&plat, Compute::Bf16, "trellis_mix_pmcgx");
        let plan = low(&g, 2048, &dev);
        let got = entries(&plan, |rule| rule.starts_with("picked_trellis"));
        assert_eq!(got, vec!["ptr_group", "ptr_pf4_pmcgx_t"], "arch={arch}");
    }
}
#[test]
fn cuda_prefill_exact_override() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_softcap_graph([128, 8, 2304, 1152], true, 3, 25.0);
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    scope_node(&mut g, NodeId(mm_idx as u32));
    let recipe = scoped_recipe(Pins::default().pin("w", form), Compute::Exact);
    let dev = Device::default().on(cuda).with(&recipe);
    let plan = low(&g, 2048, &dev);
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_prefill"),
        "per-Matmul Exact override inside Bf16 graph must skip picked_trellis_prefill"
    );
}
fn moe_mix_graph(experts: usize, top_k: usize, mix_axis: u32, bf16_x: bool, bf16_w: bool) -> Graph {
    let spec = MoeSpec {
        bf16_io: bf16_x,
        bf16_w,
        mix_axis: Some(mix_axis),
        axis_shapes: true,
        ..MoeSpec::plain(experts, top_k)
    };
    moe_graph(spec, None)
}
#[test]
fn cuda_prefill_mix_axis0() {
    let cuda = cuda_platform();
    let dev = moe_dev(&cuda, Compute::Bf16, "trellis_mix_pmcgx", false);
    let plan = low(&moe_mix_graph(8, 4, 0, false, false), 512, &dev);
    let last_rule = plan.steps.last().unwrap().rule;
    assert_ne!(last_rule, "picked_trellis_prefill");
    assert_ne!(last_rule, "picked_trellis_moe_prefill");
    let dev_pf = dev.favoring("picked_trellis_prefill");
    // Positive Mix(1) fuses down+Mix and reports Order::Any.
    let plan1 = low(&moe_mix_graph(8, 4, 1, false, false), 512, &dev_pf);
    assert_eq!(plan1.steps.last().unwrap().rule, "picked_trellis_prefill");
    assert_eq!(
        plan1.steps.last().unwrap().kernel.order(),
        tessera_graph::Order::Any
    );
    use tessera_graph::Order::{Any, PerConfig};
    let orders: Vec<_> = plan1
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
        .map(|s| s.kernel.order())
        .collect();
    assert_eq!(orders, vec![PerConfig, PerConfig, Any]);
    let dev_bf = moe_dev(&cuda, Compute::Bf16, "trellis_mix_pmcgx", true);
    let dev_bf = dev_bf.favoring("picked_trellis_prefill");
    for bf_w in [false, true] {
        let g = moe_mix_graph(8, 4, 1, true, bf_w);
        let p = low(&g, 512, &dev_bf);
        assert_eq!(p.steps.last().unwrap().rule, "picked_trellis_prefill");
        assert!(
            p.steps
                .iter()
                .any(|s| s.rule == "picked_trellis_prefill" && s.kernel.order() == Any)
        );
        assert!(entries(&p, |_| true).iter().any(|e| e.ends_with("_mwb")));
    }
    // GPU 512-term F32 accum and parent-override isolation check.
    let Some((mut settings, platform)) = live_cuda() else {
        return;
    };
    if platform.row.as_ref().is_none_or(|r| r.mxfp8_tile.is_none()) {
        return;
    }
    let dir = Scratch::new("trellis-r2-iso");
    for p in ["prep", "prep2", "prep_f16", "prep2_f16"]
        .into_iter()
        .chain(["pre8_t", "pre16_t", "pre8_pmcgx_t", "pre16_pmcgx_t"])
        .chain(["pre8_k4_t", "pre16_k4_t", "pre8_gen", "pre16_gen"])
    {
        for (ext, body) in [("cu", "INVALID;"), ("launch.toml", "threads = 999999\n")] {
            std::fs::write(dir.join(format!("ptr_{p}.{ext}")), body).unwrap();
        }
    }
    settings.kernels = Some(dir.to_path_buf());
    let (experts, m, form_k3) = (4usize, 2usize, named("trellis_k3_pmcgx").unwrap());
    let mut rng = Noise(0xF32A_CC51);
    let ws: Vec<Vec<u8>> = (0..3)
        .map(|_| pack_form([experts, 128, 128], "trellis_k3_pmcgx", None, 1, &mut rng))
        .collect();
    let ones = Tensor::f32(vec![experts, 128], vec![1.0; experts * 128]);
    let ref_w: Vec<Tensor> = ws
        .iter()
        .flat_map(|w| {
            [
                Tensor::f32(vec![experts, 128, 128], form_k3.unpack_all(w)),
                ones.clone(),
                ones.clone(),
            ]
        })
        .collect();
    let x_vals: Vec<f32> = (0..m * 128)
        .map(|i| 0.5 + 0.005 * (i % 128) as f32)
        .collect();
    let x_in = Tensor::f32(vec![m, 128], x_vals);
    let dev_gpu = moe_dev(&platform, Compute::Bf16, "trellis_k3_pmcgx", true);
    let dev_gpu = dev_gpu.favoring("picked_trellis_prefill");
    let run_mix = |top_k: usize| -> Vec<f32> {
        let plan = low(
            &moe_mix_graph(experts, top_k, 1, true, true),
            m as u64,
            &dev_gpu,
        );
        let entries = entries(&plan, |_| true);
        for pat in ["ptr_prep2_bf16", "_yb", "_ob", "_mwb", "ptr_cast_bf16"] {
            assert!(
                entries.iter().any(|e| e.ends_with(pat)),
                "{pat} in {entries:?}"
            );
        }
        assert!(!plan.steps.iter().any(|s| s.rule == "mean"), "{entries:?}");
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner
                .load_weight((i * 3) as u32, &Weight::Packed(form_k3, w.clone()))
                .unwrap();
            runner.load((i * 3 + 1) as u32, ones.view()).unwrap();
            runner.load((i * 3 + 2) as u32, ones.view()).unwrap();
        }
        let inputs = [
            x_in.clone(),
            Tensor::u32(vec![m, top_k], vec![0u32; m * top_k]),
            Tensor::f32(vec![m, top_k], vec![1.0 / top_k as f32; m * top_k]),
        ];
        first_out(&mut *runner, &inputs)
    };
    let (got_64, got_512) = (run_mix(64), run_mix(512));
    let peak = got_64.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        peak > 0.25
            && cosine_f32(&got_512, &got_64) >= 0.9999
            && max_abs_diff(&got_512, &got_64) < 0.015 * peak
    );
    let want = run(
        &moe_mix_graph(experts, 2, 1, true, true),
        &ref_w,
        0,
        &[
            x_in,
            Tensor::u32(vec![m, 2], vec![0u32; m * 2]),
            Tensor::f32(vec![m, 2], vec![0.5; m * 2]),
        ],
    )
    .unwrap();
    let want_v = want[0].floats().unwrap();
    let ratio = (got_512.iter().map(|v| v * v).sum::<f32>()
        / want_v.iter().map(|v| v * v).sum::<f32>())
    .sqrt();
    assert!(cosine_f32(&got_512, want_v) >= 0.999 && (0.92..=1.08).contains(&ratio));
}
#[test]
fn cuda_picked_trellis_parity() {
    let mut rng = Noise(0xC0DA_91C3);
    let (cpu_cuda, pf1_dims) = (cuda_platform(), [16, DIMS[1], DIMS[2], DIMS[3]]);
    let q7x_cases = [
        ("trellis_k0p75_q7x", 3usize, 1u8, 0u32, 1u32, 1u64),
        ("trellis_k1_q7x", 4, 0, 1, 2, 4),
        ("trellis_k1_q7x", 4, 1, 0, 1, 64),
        ("trellis_k1p25_q7x", 5, 1, 0, 2, 64),
    ];
    let q7x_fix: Vec<_> = q7x_cases
        .iter()
        .map(|&(fname, k4, f, post, side, m)| {
            let c = PickedCase {
                dims: DIMS,
                fname,
                widths: None,
                side,
                turned: (f & 2) == 0,
                repeat: (f & 1) != 0 || (f & 2) != 0,
                post,
            };
            let (g, fix) = (c.graph(), c.fixture(&mut rng));
            let Weight::Packed(_, ref raw) = fix.packed else {
                panic!("packed")
            };
            assert_eq!(raw.len(), 16 + DIMS[0] * DIMS[2] * DIMS[3] * k4 / 32);
            let p = picked_plan(&cpu_cuda, Compute::Bf16, &g, &fix, (m, false, None));
            assert!(last_picked(&p).contains("q7x"), "{fname} m={m}");
            (c, g, fix, m)
        })
        .collect();
    let pf1_q = PickedCase::plain(pf1_dims, "trellis_k1_q7x");
    let fix_q = pf1_q.fixture(&mut rng);
    picked_plan(
        &cpu_cuda,
        Compute::Bf16,
        &pf1_q.graph(),
        &fix_q,
        (8, false, Some("ptr_pf1_k1_q7x")),
    );
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    type Shape<'a> = (u64, bool, Option<&'a str>);
    let run_gpu = |compute, g: &Graph, fix: &PickedFix, inputs: &[Tensor], shape: Shape<'_>| {
        fix.run(
            picked_plan(&platform, compute, g, fix, shape),
            &settings,
            inputs,
        )
    };
    let check = |case: PickedCase<'_>, g: &Graph, m: u64, entry, rng: &mut Noise| {
        let fix = case.fixture(rng);
        let inputs = case.inputs(m as usize, None, rng);
        let want = fix.want(g, &inputs);
        let got = run_gpu(Compute::Exact, g, &fix, &inputs, (m, false, entry));
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        let (fname, post) = (case.fname, case.post);
        let tag = format!(
            "{fname} turned={} post={post} side={} m={m}",
            case.turned, case.side
        );
        assert!(cos >= 0.9999, "{tag}: cos={cos} max_abs={diff}");
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(Compute::Exact, g, &fix, &inputs, (m, true, entry));
            let cos_bf = cosine_f32(&got_bf, &BF16_FORM.roundtrip(&want));
            assert!(cos_bf >= 0.9999, "{tag} bf16: cos={cos_bf}");
        }
    };
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let cases = [
        ("trellis_k2_pmcgx", 1u8, 0u32, 1u32, 1u64),
        ("trellis_k3_pmcgx", 0, 1, 2, 4),
        ("trellis_k4_pmcgx", 1, 2, 1, 1),
        ("trellis_mix_pmcgx", 5, 0, 1, 1),
        ("trellis_mix_pmcgx", 4, 1, 2, 4),
        ("trellis_mix_pmcgx", 5, 2, 1, 4),
        ("trellis_mix_pmcgx", 6, 0, 1, 2),
        ("trellis_mix", 5, 0, 1, 1),
        ("trellis_mix_mul1", 5, 0, 2, 2),
        ("trellis_mix_pmcgx", 5, 0, 1, 64),
        ("trellis_mix_pmcgx", 4, 2, 2, 72),
        ("trellis_k2_pmul1x", 1, 0, 1, 1),
        ("trellis_k3_pmul1x", 0, 1, 2, 4),
        ("trellis_k2", 1, 0, 1, 1),
        ("trellis_k3", 0, 1, 2, 4),
        ("trellis_k4", 1, 0, 2, 64),
        ("trellis_k4_pmul1x", 1, 0, 2, 64),
        ("trellis_mix_pmul1x", 5, 0, 1, 64),
    ];
    // flags: bit0=repeat, bit1=not-turned, bit2=mix_w
    for (fname, f, post, side, m) in cases {
        let case = PickedCase {
            dims: DIMS,
            fname,
            widths: ((f & 4) != 0).then_some(&mix_w[..]),
            side,
            turned: (f & 2) == 0,
            repeat: (f & 1) != 0 || (f & 2) != 0,
            post,
        };
        check(case, &case.graph(), m, None, &mut rng);
    }
    // q7x requires Compute::Bf16. Assert direct q7x kernel dispatch.
    for (case, g, fix, m) in &q7x_fix {
        let inputs = case.inputs(*m as usize, None, &mut rng);
        let plan = picked_plan(&platform, Compute::Bf16, g, fix, (*m, false, None));
        let entry = last_picked(&plan);
        assert!(
            entry.contains("q7x"),
            "{} m={m} dispatched {entry}",
            case.fname
        );
        let got = fix.run(plan, &settings, &inputs);
        assert!(
            cosine_f32(&got, &fix.want(g, &inputs)) >= 0.995,
            "{} m={m}",
            case.fname
        );
    }
    let base = PickedCase {
        widths: Some(&mix_w[..]),
        ..PickedCase::plain(DIMS, "trellis_mix_pmcgx")
    };
    let fix = base.fixture(&mut rng);
    for (post, cap, m, compute, min_cos) in [
        (3u32, 25.0f32, 1u64, Compute::Exact, 0.9999f32),
        (3, 15.0, 64, Compute::Exact, 0.9999),
        (3, 15.0, 64, Compute::Bf16, 0.995),
        (3, 15.0, 200, Compute::Bf16, 0.995),
        (4, 4.0, 1, Compute::Exact, 0.9999),
        (4, 6.5, 4, Compute::Exact, 0.9999),
        (4, 5.0, 8, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Bf16, 0.995),
        (4, 4.0, 205, Compute::Bf16, 0.995),
    ] {
        let g = picked_softcap_graph(DIMS.map(|d| d as u64), true, post, cap);
        let inputs = PickedCase { post, ..base }.inputs(m as usize, None, &mut rng);
        let want = fix.want(&g, &inputs);
        let got = run_gpu(compute, &g, &fix, &inputs, (m, false, None));
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        assert!(
            cos >= min_cos,
            "softcap post={post} cap={cap} m={m} compute={compute:?}: cos={cos} max_abs={diff}"
        );
    }
    let mix16 = [2u32, 3, 4, 3, 2, 4, 3, 4, 3, 2, 4, 2, 3, 4, 2, 3];
    let m16 = Some(&mix16[..]);
    let pf1_cases = [
        ("trellis_mix_pmcgx", m16, true, 0u32, "ptr_pf1_pmcgx_t"),
        ("trellis_mix_pmcgx", m16, false, 2, "ptr_pf1_pmcgx_t"),
        ("trellis_mix_pmcgx", m16, true, 4, "ptr_pf1_pmcgx_t"),
        ("trellis_k3_pmcgx", None, true, 0, "ptr_pf1_t"),
        ("trellis_k4_pmcgx", None, true, 0, "ptr_pf1_k4_t"),
        ("trellis_mix", m16, true, 0, "ptr_pf1_gen"),
        ("trellis_k2", None, true, 0, "ptr_pf1_k2_mcg"),
        ("trellis_k3", None, true, 0, "ptr_pf1_k3_mcg"),
        ("trellis_k4", None, true, 0, "ptr_pf1_k4_mcg"),
        ("trellis_k2_pmul1x", None, true, 0, "ptr_pf1_k2_pmul1x"),
        ("trellis_k4_pmul1x", None, true, 0, "ptr_pf1_k4_pmul1x"),
    ];
    for (fname, widths, repeat, post, want_entry) in pf1_cases {
        let case = PickedCase {
            widths,
            repeat,
            post,
            ..PickedCase::plain(pf1_dims, fname)
        };
        let g = if post == 4 {
            picked_softcap_graph(pf1_dims.map(|d| d as u64), repeat, 4, 5.0)
        } else {
            case.graph()
        };
        check(case, &g, 8, Some(want_entry), &mut rng);
    }
    let (g_pf1, in_pf1) = (pf1_q.graph(), pf1_q.inputs(8, None, &mut rng));
    let plan_pf1 = picked_plan(
        &platform,
        Compute::Bf16,
        &g_pf1,
        &fix_q,
        (8, false, Some("ptr_pf1_k1_q7x")),
    );
    let got_pf1 = fix_q.run(plan_pf1, &settings, &in_pf1);
    assert!(
        cosine_f32(&got_pf1, &fix_q.want(&g_pf1, &in_pf1)) >= 0.995,
        "ptr_pf1_k1_q7x"
    );
}
#[test]
fn cuda_picked_group_shared() {
    let (cuda, form) = (cuda_platform(), named("trellis_mix_pmcgx").unwrap());
    let mut g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let out0 = g.entries[0].outputs[0].node;
    let ty = g.nodes[out0.0 as usize].ty.clone();
    let w0 = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("2".into()));
        g.weights.push(w);
    }
    let (orig_len, mut remap) = (g.nodes.len(), vec![NodeId(0); g.nodes.len()]);
    for i in 0..orig_len {
        let n = g.nodes[i].clone();
        remap[i] = match n.op {
            Op::Input { .. } => NodeId(i as u32),
            op => {
                let op = match op {
                    Op::Weight(k) => Op::Weight(k + w0),
                    o => o,
                };
                let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
                push_node(&mut g, op, args, n.ty)
            }
        };
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    let pair = vec![out0, remap[out0.0 as usize]];
    g.entries[0].outputs[0].node = push_node(&mut g, add, pair, ty);
    let dev = Device::default()
        .on(cuda)
        .pinned(Pins::default().pin("w", form).pin("w.2", form));
    let plan = low(&g, 8, &dev);
    let (mut g_n, mut p_n) = (0, 0);
    for s in &plan.steps {
        g_n += usize::from(s.kernel.name() == "picked_trellis_group");
        p_n += usize::from(s.rule == "picked_trellis");
    }
    assert_eq!((g_n, p_n - g_n), (1, 2));
}
