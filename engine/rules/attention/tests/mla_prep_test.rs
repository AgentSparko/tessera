//! Parity tests for fused MLA Q and KV prep.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{close, dev, kept_feeds, noise, run_step, run_step_w};
use std::slice::from_ref;
use tessera_codegen::form::INT4_512_FORM;
use tessera_graph::DimName::{Context, Heads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Graph, Node, NodeId, Op, Order, Output, Row, Stage, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::module::LANES;
use tessera_lower::{Device, Pins, Plan, Site, Slot, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, lockstep, runs};
use tessera_testkit::{Noise, graphs};
use tessera_trace::{EntryKind, Mask, Model, Norm, Pairs, PathSeg, Port, Role, Weights};

/// Single MLA KV-prep + scatter followed by ragged attention readback.
fn kv_graph(latent: u64, rope: u64, pairs: Option<Pairs>) -> Graph {
    let m = graphs::MlaKv {
        seqs: 4,
        max_rows: 64,
        context: 64,
        heads: 2,
        latent,
        rope,
        pairs: pairs.unwrap_or(Pairs::Adjacent),
    };
    if pairs.is_some() {
        graphs::mla_kv(&m)
    } else {
        graphs::mla_kv_nope(&m)
    }
}

#[test]
fn kv_scatter_matches() {
    use Pairs::{Adjacent, Halves};
    let mut draws = Noise(71);
    let layouts: [&'static dyn Layout; 4] = [
        kept::DENSE,
        kept::INTERLEAVED,
        kept::named("paged").unwrap(),
        &kept::PAGED16,
    ];
    let launches: [&[(u32, u32, u32)]; 4] = [
        &[(0, 0, 1)],
        &[(0, 1, 8), (1, 0, 5), (2, 0, 7)],
        &[(0, 9, 1), (1, 5, 1), (3, 0, 3)],
        &[(0, 10, 4)],
    ];
    let cases = [
        (32u64, 16u64, Some(Adjacent), F32_FORM, 1e-4f32, false),
        (32, 16, Some(Halves), F32_FORM, 1e-4, true),
        (16, 6, Some(Adjacent), F32_FORM, 1e-4, false),
        (32, 16, Some(Adjacent), BF16_FORM, 2e-2, false),
        (32, 16, Some(Adjacent), FP8_FORM, 0.25, false),
        (512, 64, Some(Adjacent), F32_FORM, 1e-4, false),
        (512, 64, Some(Adjacent), INT4_FORM, 0.45, false),
        (1152, 16, Some(Adjacent), F32_FORM, 1e-4, false),
        (32, 16, None, F32_FORM, 1e-4, false),
        (32, 16, None, F32_FORM, 1e-4, true),
        (16, 6, None, F32_FORM, 1e-4, false),
        (512, 64, None, BF16_FORM, 2e-2, false),
        (512, 64, None, FP8_FORM, 0.25, false),
        (512, 64, None, INT4_FORM, 0.45, false),
    ];
    for (lat, rope, pairs, form, tol, force_plain) in cases {
        let g = kv_graph(lat, rope, pairs);
        let w = noise(vec![lat as usize], &mut draws);
        let pins = match form.name() {
            "f32" => Pins::default(),
            _ => Pins::default().activations(BF16_FORM).kept(form),
        };
        for &layout in &layouts {
            let (nm, dp) = (
                layout.name(),
                layout.name() != "dense" && layout.name() != "paged",
            );
            let wide_skip = if form.name() == "int4" {
                dp
            } else if pairs.is_none() {
                (lat > 32 && nm != "dense") || dp
            } else {
                lat > 32 && nm != "dense"
            };
            if (rope == 6 && nm != "dense" && nm != "paged16") || wide_skip {
                continue;
            }
            for settings in runs() {
                let (mut store, mut runner) = (Store::default(), None);
                for spec in launches {
                    let width = (lat + rope) as usize;
                    let (mut inputs, sizes) =
                        kept_feeds(spec, &[&[2, width], &[width]], &mut draws);
                    if spec == launches[3] {
                        // Filler rows repeat the last row with other values.
                        let last = inputs.len() - 1;
                        inputs[last] = Tensor::u32(vec![4], vec![10, 11, 11, 11]);
                    }
                    let want =
                        run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    if force_plain {
                        device = device.without("mla_kv_scatter");
                    }
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    let expect = if force_plain || rope == 6 {
                        "mla_kv_scatter_plain"
                    } else {
                        "mla_kv_scatter"
                    };
                    assert!(names.contains(&expect), "{names:?}");
                    assert!(!names.contains(&"scatter"), "{names:?}");
                    if form.name() != "int4" {
                        assert!(
                            !names.contains(&"join") && !names.contains(&"strided"),
                            "{names:?}"
                        );
                    }
                    if pairs.is_none() {
                        let s = plan
                            .steps
                            .iter()
                            .find(|s| s.kernel.name() == expect)
                            .unwrap();
                        let tessera_lower::Source::Made(b) = s.kernel.source() else {
                            panic!()
                        };
                        let tag = if form.name() == "int4" {
                            "_n_wht_"
                        } else {
                            "_n_"
                        };
                        assert!(b.entry.contains(tag), "{}", b.entry);
                    }
                    assert!(plan.kept.iter().all(|k| k.1.form == form));
                    let got = run_step_w(&mut runner, plan, &settings, Some(&w), &inputs);
                    close(
                        &got,
                        &want[0],
                        tol,
                        &format!("{expect} {} {layout:?} {pairs:?}", form.name()),
                    );
                }
            }
        }
    }
}

/// Whole-sequence partial RoPE, either trailing or leading rotary slice.
fn partial_q(heads: u64, nope: u64, rope: u64, rope_first: bool, pairs: Pairs) -> Graph {
    let (seqs, context) = (4, 32);
    graphs::partial_q(&graphs::PartialQ {
        seqs,
        context,
        heads,
        nope,
        rope,
        rope_first,
        pairs,
    })
}

#[test]
fn join_rope_matches() {
    let mut draws = Noise(83);
    for (rope_first, pairs, rope) in [
        (false, Pairs::Adjacent, 16u64),
        (true, Pairs::Halves, 16),
        (true, Pairs::Adjacent, 6),
    ] {
        let g = partial_q(4, 24, rope, rope_first, pairs);
        let (seqs, ctx) = (2usize, 5usize);
        let inputs = [
            noise(vec![seqs, ctx, 4, (24 + rope) as usize], &mut draws),
            Tensor::u32(
                vec![seqs, ctx],
                (0..(seqs * ctx) as u32).map(|i| i % ctx as u32).collect(),
            ),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        for settings in runs() {
            let device = Device::guess(&settings);
            let plan = lower(
                &g,
                0,
                &[(Seqs, seqs as u64), (Context, ctx as u64)],
                &device,
            )
            .unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["join_rope"], "rope_first={rope_first} rope={rope}");
            let tessera_lower::Source::Made(body) = plan.steps[0].kernel.source() else {
                panic!("expected Made source");
            };
            let flags: usize = body.entry.split('_').nth(3).unwrap().parse().unwrap();
            assert_eq!((flags & 16) != 0, rope >= 8, "{}", body.entry);
            let got = run_step(&mut None, plan, &settings, &inputs);
            close(
                &got,
                &want[0],
                1e-4,
                &format!("partial rope_first={rope_first}"),
            );
        }
    }
}

/// NoPE 512-wide MLA KV-prep graph with optional pre-norm producer.
fn kv_nope_graph(norm_width: u64, with_producer: bool) -> Graph {
    let c = DimExpr::Const;
    let p = |role, ty| Port { role, ty };
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 64),
        Dim::bounded(Context, 64),
        Dim::fixed(Heads, 2),
    ]);
    let w = Norm::declare(
        &m,
        &mut vec![PathSeg::Field("kv_norm".into())],
        &[c(norm_width)],
    );
    let kv_shape = if norm_width == 512 {
        vec![Rows.into(), c(512)]
    } else {
        vec![Rows.into(), c(512 / norm_width), c(norm_width)]
    };
    let ports = [
        p(
            Role::Tokens,
            TensorType::new(vec![Rows.into(), Heads.into(), c(512)], DType::F32),
        ),
        p(Role::Tokens, TensorType::new(kv_shape, DType::F32)),
        p(Role::Slots, TensorType::new([Rows], DType::U32)),
        p(Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    let [q, kv, slots, positions] = m.entry(EntryKind::Step, ports);
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), Context.into(), c(1), c(512)],
        DType::F32,
    ));
    let kv = if with_producer { kv.scale(1.0) } else { kv };
    let row = kv
        .rms_norm(&w, 1e-5)
        .reshape(vec![Rows.into(), c(1), c(512)]);
    let by = [&slots, &positions];
    let k = row.append(&kept, by);
    let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k, &k], by, None);
    m.finish([(Role::Logits, &out)])
}

/// Inserts an output Hadamard before `Append` as a root.
fn with_shared_hadamard(mut g: Graph) -> Graph {
    let is_app = |n: &Node| matches!(n.op, Op::Append(_));
    let pos = g.nodes.iter().position(is_app).unwrap();
    let src = g.nodes[pos].args[0];
    let had = Node {
        op: Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        args: vec![src],
        ty: g.nodes[src.0 as usize].ty.clone(),
        numerics: None,
    };
    g.nodes.insert(pos, had);
    let bump = |id: &mut NodeId| id.0 += u32::from(id.0 as usize >= pos);
    for node in &mut g.nodes[pos + 1..] {
        node.args.iter_mut().for_each(bump);
    }
    let outs = &mut g.entries[0].outputs;
    outs.iter_mut().for_each(|o| bump(&mut o.node));
    let id = NodeId(pos as u32);
    g.nodes[pos + 1].args[0] = id;
    outs.push(Output {
        role: Role::Logits,
        node: id,
    });
    g
}

fn step_names(plan: &Plan) -> Vec<&str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn made_body(plan: &Plan, name: &str) -> (String, String) {
    let step = plan.steps.iter().find(|s| s.kernel.name() == name).unwrap();
    let tessera_lower::Source::Made(b) = step.kernel.source() else {
        panic!()
    };
    let text = b.text().body;
    (b.entry, text)
}

fn lane_norm_dev(device: &Device) -> Device {
    let mut base = device.clone().without("mla_kv_scatter").without("rms_norm");
    base.knobs.set("lane_norm:block_min", 1024).unwrap();
    base
}

fn assert_lane_norm(plan: &Plan, tag: &str) {
    let names = step_names(plan);
    assert!(
        names.contains(&"lane_norm") && !names.contains(&"block_norm"),
        "{tag}: {names:?}"
    );
}

fn run_row(mut r: Box<dyn Run>, w: &Tensor, feed: &[Tensor], slot: Slot) -> (Tensor, Vec<u8>) {
    r.load(0, w.view()).unwrap();
    let views: Vec<_> = feed.iter().map(Tensor::view).collect();
    let out = r.run(&views).unwrap().remove(0);
    (out, r.held().bytes(slot).unwrap()[..288].to_vec())
}

#[test]
fn int4_512_scatter_matches() {
    let mut draws = Noise(97);
    let (g, w) = (kv_nope_graph(512, false), noise(vec![512], &mut draws));
    let layouts: [&'static dyn Layout; 3] =
        [kept::DENSE, kept::named("paged").unwrap(), &kept::PAGED16];
    let launches: [&[(u32, u32, u32)]; 4] = [
        &[(0, 0, 1)],
        &[(0, 1, 8), (1, 0, 5), (2, 0, 7)],
        &[(0, 9, 1), (1, 5, 1), (3, 0, 3)],
        &[(0, 10, 4)],
    ];
    for act in [BF16_FORM, F32_FORM] {
        let pins = Pins::default().activations(act).kept(INT4_FORM);
        for &layout in &layouts {
            for settings in runs() {
                let (mut store, mut fused_r, mut base_r) = (Store::default(), None, None);
                for spec in launches {
                    let (mut inputs, sizes) = kept_feeds(spec, &[&[2, 512], &[512]], &mut draws);
                    if spec == launches[3] {
                        *inputs.last_mut().unwrap() = Tensor::u32(vec![4], vec![10, 11, 11, 11]);
                    }
                    let want = run_kept(&g, from_ref(&w), &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let base_plan = lower(&g, 0, &sizes, &lane_norm_dev(&device)).unwrap();
                    let (names, base_names) = (step_names(&plan), step_names(&base_plan));
                    assert!(names.contains(&"mla_kv_scatter"), "{names:?}");
                    let bad = |n: &&str| matches!(*n, "scatter" | "lane_norm" | "block_norm");
                    assert!(!names.iter().any(bad), "{names:?}");
                    let had = |ns: &[&str]| ns.iter().filter(|&&n| n == "hadamard").count();
                    assert!(base_names.contains(&"scatter"), "{base_names:?}");
                    assert_eq!(had(&names) + 1, had(&base_names), "{names:?}");
                    let entry = made_body(&plan, "mla_kv_scatter").0;
                    let is_bf16 = act.name() == "bf16";
                    let pfx = if is_bf16 {
                        "plan_mla_kv_i4_512_wht_rn_rh_"
                    } else {
                        "plan_mla_kv_i4_512_wht_"
                    };
                    assert!(
                        entry.starts_with(pfx)
                            && (is_bf16 || (!entry.contains("_rn") && !entry.contains("_rh"))),
                        "{entry}"
                    );
                    assert!(plan.kept.iter().all(|k| k.1.form == INT4_512_FORM));
                    let fused_slot = plan.kept[0].1;
                    let got = run_step_w(&mut fused_r, plan, &settings, Some(&w), &inputs);
                    let label = format!("int4_512 {} {}", act.name(), layout.name());
                    close(&got, &want[0], 0.45, &format!("{label} vs interp"));
                    if device.platform.limits.lanes == LANES {
                        assert_lane_norm(&base_plan, &label);
                        let base_slot = base_plan.kept[0].1;
                        let base = run_step_w(&mut base_r, base_plan, &settings, Some(&w), &inputs);
                        close(&got, &base, 1e-4, &format!("{label} vs unfused"));
                        assert_eq!(
                            fused_r.as_ref().unwrap().held().bytes(fused_slot).unwrap(),
                            base_r.as_ref().unwrap().held().bytes(base_slot).unwrap(),
                            "{label} kept bytes vs unfused"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn int4_512_bf16_thresholds() {
    let (g_in, g_bf16) = (kv_nope_graph(512, false), kv_nope_graph(512, true));
    let sizes = [(Seqs, 4u64), (Rows, 1u64), (Context, 1u64)];
    let mk_in = |kv: Vec<f32>| {
        [
            Tensor::f32(vec![1, 2, 512], vec![1.0; 1024]),
            Tensor::f32(vec![1, 512], kv),
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![0]),
        ]
    };
    let mk_w = |a: f32, b: f32| {
        let mut v = vec![0.0f32; 512];
        (v[0], v[1]) = (a, b);
        Tensor::f32(vec![512], v)
    };
    let mk_nu = |tail: f32| {
        let mut v = vec![tail; 512];
        v[..4].fill(1.0);
        mk_in(v)
    };
    let (ones, w_wht, w_nowht, w_one) = (
        mk_in(vec![1.0; 512]),
        mk_w(2.125, 1.875),
        mk_w(2.0, 0.1251),
        Tensor::f32(vec![512], vec![1.0; 512]),
    );
    let (nu_wht, nu_no) = (mk_nu(103.0 / 8192.0), mk_nu(247.0 / 65536.0));
    let (w_nu_wht, w_nu_no) = (mk_w(1.203125, 1.0625), mk_w(1.6875, 217.0 / 2048.0));
    let (w_pnan, w_nnan) = (
        mk_w(f32::from_bits(0x7fff_ffff), 1.0),
        mk_w(f32::from_bits(0xffff_ffff), 1.0),
    );
    let (t0, t1) = (f32::from_bits(0x3f80_8000), f32::from_bits(0x3f81_8000));
    let (mut kv_spec, mut kv_nan) = (vec![0.0f32; 512], vec![1.0f32; 512]);
    kv_spec[..6].copy_from_slice(&[0.0, -0.0, t0, t1, -t0, -t1]);
    kv_nan[0] = f32::NAN;
    let (spec_in, nan_in) = (mk_in(kv_spec), mk_in(kv_nan));
    let (bf16, bf16_all) = (
        Pins::default().activations(BF16_FORM),
        Pins::all(BF16_FORM).activations(BF16_FORM),
    );
    let (all_runs, host_only) = (runs(), [host()]);
    let check = |g: &Graph, w: &Tensor, feed: &[Tensor], pins: &Pins, sfx: &str, finite: bool| {
        let want = format!("plan_mla_kv_i4_512_{sfx}");
        let list = if finite { &all_runs[..] } else { &host_only };
        for s in list {
            let dev = Device::guess(s).pinned(pins.clone());
            let plan = lower(g, 0, &sizes, &dev).unwrap();
            assert_eq!(made_body(&plan, "mla_kv_scatter").0, want, "{sfx}");
            if dev.platform.limits.lanes != LANES {
                continue;
            }
            let base_plan = lower(g, 0, &sizes, &lane_norm_dev(&dev)).unwrap();
            assert_lane_norm(&base_plan, sfx);
            let (fs, bs) = (plan.kept[0].1, base_plan.kept[0].1);
            let cmp = |fr, br, tag: &str| {
                let ((got, fb), (base, bb)) = (run_row(fr, w, feed, fs), run_row(br, w, feed, bs));
                if finite {
                    close(&got, &base, 1e-4, tag);
                }
                assert_eq!(fb, bb, "{tag}: packed row differs");
            };
            if !finite {
                let fl = lockstep(plan.clone(), s).unwrap();
                let bl = lockstep(base_plan.clone(), s).unwrap();
                cmp(fl, bl, &format!("{sfx} lockstep"));
            }
            cmp(open(plan, s).unwrap(), open(base_plan, s).unwrap(), sfx);
        }
    };
    let (p_wht, p_no) = (bf16.clone().kept(INT4_FORM), bf16.kept(INT4_512_FORM));
    let p_bwht = bf16_all.clone().kept(INT4_FORM);
    let p_f32n = bf16_all.clone().site(Site::Norm, F32_FORM).kept(INT4_FORM);
    let p_bno = bf16_all.kept(INT4_512_FORM);
    let s_bwht = "wht_rn_rh_dense_bf16_bf16";
    for (g, w, feed, p, sfx) in [
        (&g_in, &w_wht, &ones, &p_wht, "wht_rn_rh_dense_f32_f32"),
        (&g_bf16, &w_wht, &ones, &p_bwht, s_bwht),
        (&g_bf16, &w_wht, &ones, &p_f32n, "wht_dense_bf16_bf16"),
        (&g_in, &w_nowht, &ones, &p_no, "rn_dense_f32_f32"),
        (&g_bf16, &w_nowht, &ones, &p_bno, "rn_dense_bf16_bf16"),
        (&g_bf16, &w_nu_wht, &nu_wht, &p_bwht, s_bwht),
        (&g_bf16, &w_nu_no, &nu_no, &p_bno, "rn_dense_bf16_bf16"),
    ] {
        check(g, w, feed, p, sfx, true);
    }
    for (w, feed, finite) in [
        (&w_one, &spec_in, true),
        (&w_one, &nan_in, false),
        (&w_pnan, &ones, false),
        (&w_nnan, &ones, false),
    ] {
        check(&g_in, w, feed, &p_wht, "wht_rn_rh_dense_f32_f32", finite);
        check(&g_in, w, feed, &p_no, "rn_dense_f32_f32", finite);
    }
}

#[test]
fn int4_512_scatter_guards() {
    let mut draws = Noise(109);
    let (g, g_bf16) = (kv_nope_graph(512, false), kv_nope_graph(512, true));
    let (w, pins) = (
        noise(vec![512], &mut draws),
        Pins::default().kept(INT4_512_FORM),
    );
    let (inputs, sizes) = kept_feeds(&[(0, 0, 5), (1, 0, 3)], &[&[2, 512], &[512]], &mut draws);
    let want = run_kept(&g, from_ref(&w), &mut Store::default(), 0, &inputs).unwrap();
    for settings in runs() {
        let device = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(&g, 0, &sizes, &device).unwrap();
        let names = step_names(&plan);
        assert!(names.contains(&"mla_kv_scatter"), "{names:?}");
        let bad = |n: &&str| matches!(*n, "scatter" | "hadamard" | "lane_norm" | "block_norm");
        assert!(!names.iter().any(bad), "{names:?}");
        let ord = |s: &tessera_lower::Step| s.kernel.name() == "mla_kv_scatter";
        assert_eq!(
            plan.steps.iter().find(|s| ord(s)).unwrap().kernel.order(),
            Order::PerConfig
        );
        assert_eq!(plan.order(), Order::PerConfig);
        let entry = made_body(&plan, "mla_kv_scatter").0;
        assert!(
            entry.starts_with("plan_mla_kv_i4_512_") && !entry.contains("_wht_"),
            "{entry}"
        );
        let got = run_step_w(&mut None, plan, &settings, Some(&w), &inputs);
        close(&got, &want[0], 0.45, "int4_512 no-wht vs interp");
        if device.platform.limits.lanes == LANES {
            let base_plan = lower(&g, 0, &sizes, &lane_norm_dev(&device)).unwrap();
            assert_lane_norm(&base_plan, "no-wht");
            let base = run_step_w(&mut None, base_plan, &settings, Some(&w), &inputs);
            close(&got, &base, 1e-4, "int4_512 no-wht vs unfused");
        }
    }

    let h = |p: Pins| Device::guess(&host()).pinned(p);
    let mut scalar = h(Pins::default().kept(INT4_512_FORM));
    scalar.platform.limits.lanes = 1;
    let check_fb = |tag, graph: &Graph, device: &Device| {
        let plan = lower(graph, 0, &sizes, device).unwrap();
        let names = step_names(&plan);
        let fused = |n: &&str| matches!(*n, "mla_kv_scatter" | "mla_kv_scatter_plain");
        assert!(
            !names.iter().any(fused) && names.contains(&"scatter"),
            "{tag}: {names:?}"
        );
    };
    let d_i4 = h(Pins::default().kept(INT4_FORM));
    let d_fp8 = h(Pins::default().activations(FP8_FORM).kept(INT4_FORM));
    let d_f16 = h(Pins::default().activations(F16_FORM).kept(INT4_512_FORM));
    check_fb("norm256", &kv_nope_graph(256, false), &d_i4);
    check_fb("shared_had", &with_shared_hadamard(g.clone()), &h(pins));
    check_fb("scalar", &g, &scalar);
    check_fb("fp8", &g, &d_fp8);
    check_fb("f16", &g, &d_f16);

    // CUDA codegen on sm_120/sm_121 uses 512/288 strides and BF16 rounding.
    let bf16 = Pins::all(BF16_FORM).activations(BF16_FORM);
    let (p_bwht, p_bno) = (bf16.clone().kept(INT4_FORM), bf16.kept(INT4_512_FORM));
    let p_f32 = Pins::default().activations(F32_FORM).kept(INT4_FORM);
    let cuda_cases = [
        (&g_bf16, &p_bwht, "wht_rn_rh_dense_bf16_bf16", true),
        (&g_bf16, &p_bno, "rn_dense_bf16_bf16", true),
        (&g, &p_f32, "wht_dense_f32_f32", false),
    ];
    for arch in ["sm_120", "sm_121"] {
        for (graph, pins, sfx, want_round) in cuda_cases {
            let d = dev("cuda", arch, 0, 0.0).pinned(pins.clone());
            let (entry, text) = made_body(&lower(graph, 0, &sizes, &d).unwrap(), "mla_kv_scatter");
            assert_eq!(entry, format!("plan_mla_kv_i4_512_{sfx}"), "{arch}");
            let line = |p| {
                text.lines()
                    .find(|l| l.trim_start().starts_with(p))
                    .unwrap()
            };
            let (in_at, dst) = (line("u64 in_at ="), line("u64 dst_row ="));
            assert!(
                in_at.contains("* (u64)512") && dst.contains("* (u64)288"),
                "{in_at} / {dst}"
            );
            assert!(
                !text.contains("576") && !text.contains("416"),
                "{arch}:\n{text}"
            );
            assert_eq!(text.contains("f_bf16_pair("), want_round, "{arch} {sfx}");
        }
    }
}
