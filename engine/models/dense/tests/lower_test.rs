//! Model graph trimming and rule-fusion lowering checks.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Dim, Mask, Op, Parts, Role, TensorType};
use tessera_graph_passes::shard_mode;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, INT4_FORM, NVFP4_FORM, named};
use tessera_lower::{
    Backend, Cluster, Device, Limits, Pins, Plan, Platform, Recipe, Settings, lower,
};
use tessera_models_core::Stack;
use tessera_models_core::shared::Swiglu;
use tessera_models_dense::decoder::{Config, Moe, stepper};
use tessera_models_dense::qwen4_exp::{self, Ple, RotatedMoe};
use tessera_models_dense::qwen35::Recurrent;
use tessera_models_moe::{mla, nemotron_h};
use tessera_rules as _;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, weights};
use tessera_trace::DimName::Picks;
use tessera_trace::{EntryKind, Model, Norm, Port};
fn step_feeds(rows: &[(u32, u32, u32)]) -> Vec<Tensor> {
    let n = rows.len();
    vec![
        Tensor::u32(vec![n], rows.iter().map(|r| r.1).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.2).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.0).collect()),
    ]
}
fn count(plan: &Plan, name: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.kernel.name() == name)
        .count()
}
fn assert_qkv(p: &Plan, w: &str) {
    let n = p
        .steps
        .iter()
        .filter(|s| s.kernel.name() == w && s.also.len() == 2);
    assert_eq!((n.count(), count(p, "qkv_rope_scatter")), (1, 1), "{w}");
}
/// Bars every `add_rms_norm` kernel variant from `d`.
fn without_add_norm(mut d: Device) -> Device {
    for p in ["block", "lane"] {
        for a in ["add", "add3"] {
            for n in ["norm", "rms"] {
                for s in ["_save", ""] {
                    d = d.without(format!("{p}_{a}_{n}{s}"));
                }
            }
        }
    }
    d
}
/// Checks fused vs unfused launch counts on MLA.
fn check_launch_drop(cfg: &mla::Config, rows: u64, device: &Device) {
    let g = mla::stepper::<mla::RotatedMoe>(cfg);
    let sizes = [(Seqs, cfg.stack.max_seqs), (Rows, rows), (Context, 64)];
    let fused = lower(&g, 0, &sizes, device).unwrap();
    let bare = device
        .clone()
        .without("mla_kv_scatter")
        .without("mla_kv_scatter_plain")
        .without("join_rope");
    let unfused = lower(&g, 0, &sizes, &bare).unwrap();
    let layers = cfg.stack.layers as usize;
    let indexing = (0..cfg.stack.layers).filter(|&l| cfg.indexes(l)).count();
    let idx_joins = indexing
        * if cfg.index.is_some_and(|i| 64 > i.keep) {
            2
        } else {
            1
        };
    assert_eq!(count(&fused, "mla_kv_scatter"), layers);
    assert_eq!(count(&fused, "join_rope"), layers + idx_joins);
    assert_eq!(
        (count(&fused, "rope_adjacent"), count(&fused, "join")),
        (0, 0)
    );
    let min_drop = layers * if rows == 1 { 7 } else { 8 };
    assert!(
        unfused.steps.len() >= fused.steps.len() + min_drop,
        "rows={rows}"
    );
}
/// Trimmed steps return the whole graph's rows at their picks.
#[test]
fn trim_keeps_picks() {
    let graphs = [
        stepper::<Norm, Swiglu>(&Config::qwen3_small()),
        stepper::<(), Moe>(&Config::granite_small()),
        mla::stepper::<mla::Moe>(&mla::Config::deepseek_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
    ];
    let launches = [
        (vec![(1, 5, 0), (1, 7, 1), (0, 9, 0)], vec![1, 2]),
        (vec![(0, 4, 1), (1, 3, 2)], vec![0, 1]),
    ];
    for g in graphs {
        let trimmed = tessera_graph::trim(&g, 0).unwrap();
        let picked =
            |n: &tessera_graph::Node| n.op == Op::Matmul && n.ty.shape.0[0] == Picks.into();
        assert!(trimmed.nodes.iter().any(picked));
        let weights = weights(&g, &mut Noise(3));
        let (mut whole, mut cut) = (Store::default(), Store::default());
        for (rows, picks) in &launches {
            let mut feeds = step_feeds(rows);
            let want = run_kept(&g, &weights, &mut whole, 0, &feeds).unwrap();
            feeds.push(Tensor::u32(vec![picks.len()], picks.clone()));
            let got = run_kept(&trimmed, &weights, &mut cut, 0, &feeds).unwrap();
            let (want, got) = (want[1].floats().unwrap(), got[1].floats().unwrap());
            let width = got.len() / picks.len();
            for (at, p) in picks.iter().enumerate() {
                let p = *p as usize;
                assert_eq!(got[at * width..][..width], want[p * width..][..width]);
            }
        }
    }
    let tiny = qwen4_exp::Config::tiny();
    let c = qwen4_exp::Config {
        stack: Stack::sized([256, 128, 2, 2, 64, 128], 2, 16),
        rotary: 16,
        hc_rank: 32,
        shared_ffn: 128,
        linear: Recurrent {
            key_dim: 32,
            value_dim: 32,
            ..tiny.linear
        },
        ple: tiny.ple.map(|p| Ple { dim: 128, ..p }),
        ..tiny
    };
    assert!(
        !tessera_graph::trim(&qwen4_exp::stepper::<RotatedMoe>(&c), 0)
            .unwrap()
            .nodes
            .is_empty()
    );
}
/// GLM-5.3 lowers its indexer to one fused kernel without gather.
#[test]
fn mla_indexer_fused() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 512;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let sizes = [(Seqs, 4), (Rows, 4), (Context, 512)];
    for settings in runs() {
        let device = Device::guess(&settings);
        let fused = lower(&g, 0, &sizes, &device).unwrap();
        let names: Vec<&str> = fused.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            (names.contains(&"indexer_warp") || names.contains(&"indexer_metal"))
                && !names.contains(&"kept_gather"),
            "{names:?}"
        );
        let bare = device
            .without("indexer_warp")
            .without("indexer_metal")
            .without("indexer");
        let unfused = lower(&g, 0, &sizes, &bare).unwrap();
        assert!(fused.steps.len() < unfused.steps.len() && fused.scratch() < unfused.scratch());
    }
    let whole = mla::program::<mla::RotatedMoe>(&cfg);
    let plan = lower(
        &whole,
        0,
        &[(Seqs, 1), (Context, 8)],
        &Device::guess(&Settings::default()),
    )
    .unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| matches!(s.kernel.name(), "indexer_warp" | "indexer_metal"))
    );
    let indexing = (0..cfg.stack.layers).filter(|&l| cfg.indexes(l)).count();
    let ropes: usize = g
        .nodes
        .iter()
        .map(|n| match &n.op {
            Op::Row(row) => row
                .0
                .iter()
                .filter(|s| matches!(s, tessera_graph::Stage::Rope { .. }))
                .count(),
            _ => 0,
        })
        .sum();
    assert_eq!(ropes, 2 * cfg.stack.layers as usize + 2 * indexing);
}
#[test]
fn mla_prep_launch_reduction() {
    let mut small = mla::Config::glm53_small();
    small.stack.max_context = 64;
    let fwd = mla::program::<mla::RotatedMoe>(&small);
    let idx = (0..small.stack.layers)
        .filter(|&l| small.indexes(l))
        .count();
    for settings in runs() {
        let dev = Device::guess(&settings);
        check_launch_drop(&small, 1, &dev);
        check_launch_drop(&small, 8, &dev);
        let plan = lower(&fwd, 0, &[(Seqs, 1), (Context, 8)], &dev).unwrap();
        assert_eq!(
            count(&plan, "join_rope"),
            small.stack.layers as usize + 2 * idx
        );
    }
    let (full, dev) = (mla::Config::glm53(4, 512), Device::guess(&host()));
    check_launch_drop(&full, 1, &dev);
    check_launch_drop(&full, 8, &dev);
}
#[test]
fn mla_stacked_permute() {
    let cfg = mla::Config::glm53(4, 512);
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut platform = Platform::assumed(Limits::assumed());
    (platform.units, platform.bandwidth) = (48, 273e9);
    let row = platform.row.as_mut().unwrap();
    (row.fp16_tile, row.bf16_tile) = (Some([16, 8, 16]), Some([16, 8, 16]));
    let base = Device::default().pinned(Pins::all(BF16_FORM)).on(platform);
    let sizes = [(Seqs, 4), (Rows, 8), (Context, 64)];
    let dev = base
        .clone()
        .without("stacked_wide_bf16")
        .without("stacked_lanes_bf16")
        .without("batched");
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let bare = lower(
        &g,
        0,
        &sizes,
        &base
            .without("fast_stacked_wide")
            .without("fast_stacked_lanes"),
    )
    .unwrap();
    let layers = cfg.stack.layers as usize;
    assert_eq!(
        (
            count(&plan, "fast_stacked_wide"),
            count(&plan, "fast_stacked_lanes")
        ),
        (layers, layers)
    );
    assert!(count(&bare, "strided") >= count(&plan, "strided") + layers * 3);
}
/// Fused `add_rms_norm` reduces steps and traffic on GLM-5.3 and Qwen3.
#[test]
fn glm53_qwen3_fuse() {
    let gpu = Platform {
        backend: "cuda".into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    };
    let check = |g: &tessera_graph::Graph, ctx: u64, dev: &Device, want: usize| -> Plan {
        let sizes = [(Seqs, 1), (Rows, 1), (Context, ctx)];
        let fused = lower(g, 0, &sizes, dev).unwrap();
        let unfused = lower(g, 0, &sizes, &without_add_norm(dev.clone())).unwrap();
        let norms = fused
            .steps
            .iter()
            .filter(|s| s.rule == "add_rms_norm")
            .count();
        assert_eq!(norms, want);
        assert_eq!(unfused.steps.len() - fused.steps.len(), want);
        assert!(dev.cost(&fused).bytes < dev.cost(&unfused).bytes);
        fused
    };
    let mxfp8_pins = [
        "embed",
        "head",
        "*.norm",
        "*.q_norm",
        "*.kv_norm",
        "*.k_norm",
        "*.k_bias",
        "*.mlp_norm.*",
        "norm",
        "*.router",
        "*.router_bias",
        "*.weights",
    ]
    .into_iter()
    .fold(Pins::all(named("mxfp8").unwrap()), |p, k| {
        p.pin(k, BF16_FORM)
    });
    let glm = mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53(1, 2048));
    let fused = check(
        &glm,
        2048,
        &Device::default().on(gpu.clone()).pinned(mxfp8_pins),
        156,
    );
    assert_eq!(
        fused
            .steps
            .iter()
            .filter(|s| s.kernel.name().contains("add3"))
            .count(),
        75
    );
    let bf16 = Pins::all(BF16_FORM);
    let tp_dev = Device::default()
        .on(gpu)
        .zoned(Cluster::two("gpu0", "gpu1"))
        .ranked(vec![0, 1])
        .pinned(bf16.clone());
    let tp2 = |g: &tessera_graph::Graph| {
        shard_mode(g, &Parts::even(2), &bf16.shares(g), false)
            .unwrap()
            .graph
            .wired(DType::F32)
    };
    let mut glm6_cfg = mla::Config::glm53(1, 512);
    glm6_cfg.stack.layers = 6;
    check(
        &tp2(&mla::stepper::<mla::RotatedMoe>(&glm6_cfg)),
        512,
        &tp_dev,
        12,
    );
    check(
        &tp2(&stepper::<Norm, Swiglu>(&Config::qwen3(1, 256))),
        256,
        &tp_dev,
        56,
    );
}
/// Kernel names of the steps that start in region `label`.
fn kernels_at<'a>(plan: &'a Plan, labels: &[String], label: &str) -> Vec<&'a str> {
    plan.steps
        .iter()
        .filter(|s| labels[s.covers[0].0 as usize] == label)
        .map(|s| s.kernel.name())
        .collect()
}
/// Scoped bars, picks, spot pins, spot wires, and explain variants.
#[test]
fn scoped_rules_stay() {
    let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let labels = tessera_lower::labels(&g);
    let device = Device::guess(&Settings::default());
    let lowered = |rows: u64, text: &str| {
        let r: Recipe = serde_json::from_str(text).unwrap();
        lower(
            &g,
            0,
            &[(Seqs, 4), (Rows, rows), (Context, 64)],
            &device.clone().with(&r),
        )
        .unwrap()
    };
    let base = lowered(1, "{}");
    let kernel = kernels_at(&base, &labels, "layer.0.attention")
        .into_iter()
        .find(|k| k.contains("attend"))
        .unwrap();
    let barred = lowered(
        1,
        &format!(r#"{{"scoped":[{{"at":"layer.0.attention","barred":["{kernel}"]}}]}}"#),
    );
    assert!(!kernels_at(&barred, &labels, "layer.0.attention").contains(&kernel));
    assert!(kernels_at(&barred, &labels, "layer.1.attention").contains(&kernel));

    let chosen = kernels_at(&lowered(64, "{}"), &labels, "layer.0.mlp").join("\",\"");
    let pick = kernels_at(
        &lowered(64, &format!(r#"{{"barred":["{chosen}"]}}"#)),
        &labels,
        "layer.0.mlp",
    )[0]
    .to_string();
    let plan = lowered(
        64,
        &format!(r#"{{"scoped":[{{"at":"layer.0.mlp","pick":"{pick}"}}]}}"#),
    );
    assert!(kernels_at(&plan, &labels, "layer.0.mlp").contains(&pick.as_str()));
    assert!(!kernels_at(&plan, &labels, "layer.1.mlp").contains(&pick.as_str()));

    let mut c3 = Config::qwen3_small();
    c3.stack.layers = 3;
    let r: Recipe =
        serde_json::from_str(r#"{"pins":{"spots":[{"at":"layer.0,2.attention","kept":"bf16"}]}}"#)
            .unwrap();
    let p3 = lower(
        &stepper::<Norm, Swiglu>(&c3),
        0,
        &[(Seqs, 4), (Rows, 1), (Context, 64)],
        &device.clone().with(&r),
    )
    .unwrap();
    let forms: Vec<&str> = p3.kept.iter().map(|(_, s)| s.form.name()).collect();
    assert_eq!(forms, ["bf16", "bf16", "f32", "f32", "bf16", "bf16"]);
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM).pin("*.norm*", tessera_lower::form::F32_FORM),
        dtype: parse_dtypes(&["layer.0@norm=bf16"]),
        ..Default::default()
    };
    recipe.settle();
    let l0 = recipe.pins.at("layer.0.attention");
    assert_eq!(
        l0.site_form(tessera_lower::Site::Norm).map(|f| f.name()),
        Some("bf16")
    );
    let path = [
        tessera_graph::PathSeg::Field("layer".into()),
        tessera_graph::PathSeg::Field("norm".into()),
    ];
    assert_eq!(l0.form(&path).name(), "f32");
    let pins = Pins::all(BF16_FORM);
    let tp = shard_mode(&g, &Parts::even(2), &pins.shares(&g), false)
        .unwrap()
        .graph;
    let wires: tessera_lower::Wires =
        serde_json::from_str(r#"{"spots":[["layer.0.*","Bf16"]]}"#).unwrap();
    let pinned = wires.pin(tp);
    let plabels = tessera_lower::labels(&pinned);
    let seen: Vec<_> = pinned
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| tessera_graph::sums_ranks(&n.op))
        .map(|(at, n)| {
            (
                plabels[at].starts_with("layer.0."),
                n.numerics.and_then(|m| m.wire),
            )
        })
        .collect();
    assert!(seen.iter().any(|s| s.0));
    for (first, wire) in seen {
        assert_eq!(wire, first.then_some(DType::Bf16));
    }

    let report =
        tessera_lower::explain(&g, 0, &[(Seqs, 4), (Rows, 64), (Context, 64)], &device).unwrap();
    assert!(!report.variants.is_empty());
    for v in &report.variants {
        assert!(
            v.ways.len() > 1 && v.ways.iter().any(|w| w.1 == v.chosen),
            "{v:?}"
        );
    }
}

fn qwen3_2048() -> tessera_graph::Graph {
    let mut c = Config::qwen3_small();
    c.stack = Stack::sized(
        [c.stack.vocab, 2048, 1, 16, 128, 2048],
        c.stack.max_seqs,
        c.stack.max_context,
    );
    c.kv_heads = 4;
    stepper::<Norm, Swiglu>(&c)
}

fn sm121_plat() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(limits)
    }
}

fn parse_dtypes(list: &[&str]) -> Vec<tessera_lower::Dtype> {
    list.iter()
        .map(|s| tessera_lower::Dtype::parse(s).unwrap())
        .collect()
}

#[test]
fn bf16_edges_stay() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context, cfg.stack.ffn) = (1, 256, 256);
    cfg.index.as_mut().unwrap().keep = 128;
    let g_mla = mla::stepper::<mla::RotatedMoe>(&cfg);
    let g_qwen = qwen3_2048();

    let f = |n: &str| named(n).unwrap();
    let dtypes = parse_dtypes(&[
        "@activation=bf16",
        "@residual=f32",
        "@router=f32",
        "@logits=f32",
        "@softmax=f32",
    ]);
    let mut r_mla = Recipe {
        pins: Pins::all(BF16_FORM)
            .pin("*q_a", f("mxfp8"))
            .pin("*kv_a", f("mxfp8"))
            .pin("*dense*.down", f("mxfp8"))
            .pin("*q_b", f("int4_g32"))
            .pin("*.o", f("int4_g32"))
            .pin("*moe*.gate", f("trellis_k3_pmcgx"))
            .pin("*moe*.up", f("trellis_k2_mul1"))
            .pin("*moe*.down", f("trellis_k3_pmcgx"))
            .pin("*shared*", f("trellis_k4_rot"))
            .pin("*norm*", tessera_lower::form::F32_FORM)
            .kept(BF16_FORM),
        dtype: dtypes.clone(),
        ..Default::default()
    };
    let mut r_qwen = Recipe {
        pins: Pins::all(BF16_FORM)
            .pin("*norm*", tessera_lower::form::F32_FORM)
            .kept(BF16_FORM),
        dtype: dtypes,
        ..Default::default()
    };
    r_mla.settle();
    r_qwen.settle();

    let gpu = Platform {
        backend: "cuda".into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    };
    let mut rocm = Platform::default();
    (rocm.backend, rocm.arch, rocm.units) = ("rocm".into(), "gfx1151".into(), 40);
    (rocm.limits.lanes, rocm.limits.group_bytes) = (32, 64 << 10);
    for (tag, p, g, recipe, rows, qkv) in [
        ("glm53 m=1", &gpu, &g_mla, &r_mla, 1u64, ""),
        ("glm53 m=64", &gpu, &g_mla, &r_mla, 64, ""),
        ("qwen3 m=1", &gpu, &g_qwen, &r_qwen, 1, "cuda_bf16_multi"),
        ("qwen3 m=64", &gpu, &g_qwen, &r_qwen, 64, ""),
        ("rocm m=1", &rocm, &g_qwen, &r_qwen, 1, "rocm_bf16_multi"),
        ("rocm m=8", &rocm, &g_qwen, &r_qwen, 8, "rocm_bf16_multi"),
    ] {
        let dev = Device::stored(p.clone(), &Settings::default())
            .unwrap()
            .with(recipe);
        let plan = lower(g, 0, &[(Seqs, 1), (Rows, rows), (Context, 256)], &dev).unwrap();
        assert_eq!(count(&plan, "widen") + count(&plan, "narrow"), 0, "{tag}");
        if !qkv.is_empty() {
            assert_qkv(&plan, qkv);
        }
    }
}

#[test]
fn sum_wire_aliases() {
    for name in ["f16", "fp16", "fp8", "f8"] {
        assert!(
            tessera_lower::Dtype::parse(&format!("@sum={name}")).is_ok(),
            "{name}"
        );
    }
}

#[test]
fn mxfp8_edges_stay() {
    assert!(tessera_lower::Dtype::parse("@norm=mxfp8").is_ok());
    assert!(tessera_lower::Dtype::parse("@kept=mxfp8").is_err());

    let g_qwen = qwen3_2048();
    let pins = Pins::all(named("mxfp8").unwrap())
        .pin("embed", BF16_FORM)
        .pin("head", BF16_FORM)
        .pin("*norm*", tessera_lower::form::F32_FORM)
        .kept(BF16_FORM);
    let mut recipe = Recipe {
        pins: pins.clone(),
        dtype: parse_dtypes(&[
            "@activation=bf16",
            "@norm=mxfp8",
            "tail@norm=bf16",
            "@residual=f32",
            "@router=f32",
            "@logits=f32",
            "@softmax=f32",
        ]),
        ..Default::default()
    };
    recipe.settle();

    let mut sm121 = sm121_plat();
    let r = sm121.row.as_mut().unwrap();
    (r.fp16_tile, r.bf16_tile, r.mxfp8_tile) =
        (Some([16, 8, 16]), Some([16, 8, 16]), Some([16, 8, 32]));
    let s = Settings::default();
    let dev = Device::stored(sm121.clone(), &s).unwrap().with(&recipe);
    let plan = lower(&g_qwen, 0, &[(Seqs, 1), (Rows, 128), (Context, 256)], &dev).unwrap();
    assert!(count(&plan, "fast_norm_mxfp8") > 0 && count(&plan, "fast_mm_mxfp8_prep") <= 2);
    let d = Device::guess(&s).on(sm121).pinned(pins.default_native());
    for (rows, want) in [(1, "cuda_gemv_mxfp8_multi"), (8, "fast_mm_mxfp8_multi")] {
        let p = lower(&g_qwen, 0, &[(Seqs, 1), (Rows, rows), (Context, 256)], &d).unwrap();
        assert_qkv(&p, want);
    }
}

#[test]
fn mla_int4_runs() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack = Stack::sized([256, 256, 2, 16, 32, 64], 2, 16);
    (
        cfg.q_latent,
        cfg.latent,
        cfg.nope,
        cfg.rope,
        cfg.dense_ffn,
        cfg.dense_layers,
    ) = (64, 512, 32, 64, 128, 2);
    cfg.index = Some(mla::Index {
        heads: 4,
        dim: 128,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    let g = mla::stepper::<mla::Moe>(&cfg);
    let pins = Pins::default().activations(BF16_FORM).kept(INT4_FORM);
    let sizes = [(Seqs, 2), (Rows, 2), (Context, 16)];

    // GQA lowers aligned heads to int4_g32 / nvfp4_g16 and rejects others.
    let g_gqa = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    for (kv, want, bad_d) in [(INT4_FORM, "int4_g32", 16u64), (NVFP4_FORM, "nvfp4_g16", 8)] {
        let p = Pins::default().activations(BF16_FORM).kept(kv);
        let plan = lower(&g_gqa, 0, &sizes, &Device::default().pinned(p.clone())).unwrap();
        assert!(!plan.kept.is_empty() && plan.kept.iter().all(|(_, s)| s.form.name() == want));
        let mut bad = Config::qwen3_small();
        bad.stack.head_dim = bad_d;
        assert!(
            lower(
                &stepper::<Norm, Swiglu>(&bad),
                0,
                &sizes,
                &Device::default().pinned(p)
            )
            .is_err()
        );
    }

    // CUDA GB10 lowers INT4 MLA and keeps indexers FP8.
    let mut sm121 = sm121_plat();
    let row = sm121.row.as_mut().unwrap();
    (row.fp16_tile, row.bf16_tile) = (Some([16, 8, 16]), Some([16, 8, 16]));
    let cuda_dev = Device::stored(sm121, &Settings::default())
        .unwrap()
        .pinned(pins.clone());
    let cuda_plan = lower(&g, 0, &sizes, &cuda_dev).unwrap();
    let kv_kept: Vec<_> = cuda_plan
        .kept
        .iter()
        .filter(|(_, s)| s.form.name() == "int4")
        .collect();
    assert_eq!(kv_kept.len(), 2);
    assert_eq!(
        cuda_plan
            .kept
            .iter()
            .filter(|(_, s)| s.form.name() == "fp8")
            .count(),
        2
    );
    assert!(kv_kept.iter().all(|(_, s)| s.bytes() == 2 * 16 * 416));
    assert_eq!(
        (
            count(&cuda_plan, "mla_kv_scatter"),
            count(&cuda_plan, "fast_mla_attend")
        ),
        (2, 2)
    );
    let mla_entries: Vec<_> = cuda_plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "fast_mla_attend")
        .map(|s| match s.kernel.source() {
            tessera_lower::Source::Fixed { entry, .. } => entry,
            _ => "",
        })
        .collect();
    assert_eq!(
        mla_entries,
        ["tessera_mla_attend_512_int4", "tessera_mla_attend_512_int4"]
    );

    // Run on CPU (32 and 64 lanes) and Metal.
    let w = weights(&g, &mut Noise(19));
    let launches = [vec![(0, 1, 0), (1, 2, 0)], vec![(0, 3, 1), (1, 4, 1)]];
    let mut cpu_logits: Vec<Vec<f32>> = Vec::new();
    let wide = Settings {
        host_lanes: 64,
        ..host()
    };
    for settings in runs().into_iter().chain([wide]) {
        let mut store = Store::default();
        let plan = lower(
            &g,
            0,
            &sizes,
            &Device::guess(&settings).pinned(pins.clone()),
        )
        .unwrap();
        assert_eq!(count(&plan, "mla_kv_scatter"), 2);
        if let Some(b) = settings.gpu() {
            let mla = match b {
                Backend::Metal => "mla_metal",
                Backend::Cuda => "fast_mla_attend",
                Backend::Rocm | Backend::Intel => panic!("no MLA kernel for {b:?}"),
            };
            assert_eq!(count(&plan, mla), 2, "{b:?}");
        }
        let mut runner = tessera_run::open(plan, &settings).unwrap();
        for (i, t) in w.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        for (si, step) in launches.iter().enumerate() {
            let feeds = step_feeds(step);
            let want = run_kept(&g, &w, &mut store, 0, &feeds).unwrap();
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();
            let (g_l, w_l) = (got[1].floats().unwrap(), want[1].floats().unwrap());
            let cos = tessera_testkit::cosine_f32(g_l, w_l);
            assert!(cos > 0.96, "{:?} step {si}: cosine={cos}", settings.backend);
            if settings.gpu().is_none() && settings.host_lanes != 64 {
                cpu_logits.push(g_l.to_vec());
            } else if let Some(ref_l) = cpu_logits.get(si) {
                let peak = ref_l.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let gpu_diff = tessera_testkit::max_abs_diff(g_l, ref_l);
                assert!(
                    gpu_diff / peak.max(1.0) < 0.05,
                    "{} step {si}",
                    runner.device()
                );
            }
        }
    }
}

#[test]
fn masked_topk_plans() {
    use tessera_lower::{Cache, Site, Wants};
    use {DType::*, EntryKind::Step, Role::*};
    let (all, sz, rw) = (Wants::ALL, &[(Rows, 4)], |g: &_, r| Wants::role(g, 0, r));
    let mk = || Model::new(vec![Dim::bounded(Rows, 8)]);
    let ty = |d, k: u64| TensorType::new(vec![Rows.into(), k.into()], d);
    let p = |role, d, k| Port { role, ty: ty(d, k) };
    let af = |q: &Plan| (q.steps[0].rule, q.steps[0].write.form.name());
    let of = |q: &Plan| q.outputs.last().unwrap().slot.form.name();
    let d = |pins: Pins| Device::guess(&host()).pinned(pins);
    let pl = |f| d(Pins::default().site(Site::Logits, f));
    let (dl, do_) = (pl(BF16_FORM), d(Pins::default().outputs(BF16_FORM)));
    let ag = |n: u64, tk: bool, sh: bool| {
        let m = mk();
        let [x, b] = m.entry(Step, [p(Tokens, F32, n), p(Allowed, U32, n.div_ceil(32))]);
        let k = x.allow(&b);
        let i = k.top_k(1u64);
        let o = [(Keys, &i), (Logits, &k), (Tokens, &k)];
        m.finish_many(&o[usize::from(!tk)..2 + usize::from(sh)])
    };
    for (tk, sh) in [(true, false), (false, false), (false, true), (true, true)] {
        let (g, mut c) = (ag(16, tk, sh), Cache::default());
        let (k, dev) = (usize::from(tk), if sh { &do_ } else { &dl });
        for w in [all, rw(&g, Logits)] {
            let q = c.wanting(&g, 0, w, sz, &[], dev).unwrap().0;
            assert_eq!((af(q), of(q)), (("allow", ["bf16", "f32"][k]), "bf16"));
            let same = w != all || !sh || q.outputs[k].slot.buffer == q.outputs[k + 1].slot.buffer;
            assert!(w != all || (count(q, "narrow") == k && same));
        }
    }
    let (dm, m, mut cm) = (pl(named("mxfp8").unwrap()), mk(), Cache::default());
    assert!(lower(&ag(17, true, false), 0, sz, &dm).is_err());
    let s = m.entry(Step, [p(Tokens, F32, 32)])[0].mask(Mask::Causal);
    let r = s.reshape(vec![Rows * 2u64, 16u64.into()]);
    let lo = r.reshape(vec![Rows.into(), 32u64.into()]);
    let mid = m.finish([(Keys, &s.top_k(1u64)), (Logits, &lo)]);
    let mut mo = |w| of(cm.wanting(&mid, 0, w, sz, &[], &dm).unwrap().0);
    assert_eq!((mo(all), mo(rw(&mid, Logits))), ("mxfp8", "mxfp8"));
    let (m, mut ca) = (mk(), Cache::default());
    let da = d(Pins::default().activations(BF16_FORM));
    let ins = [p(Tokens, F32, 16), p(Allowed, U32, 1), p(Positions, U32, 8)];
    let [x, b, i] = m.entry(Step, ins);
    let k = x.allow(&b);
    let (t, s) = (k.take(&i), k.slice(1, 0u64, 8u64));
    let g = m.finish([(Keys, &t.top_k(1u64)), (Tokens, &s.top_k(1u64))]);
    let mut aw = |r| af(ca.wanting(&g, 0, rw(&g, r), sz, &[], &da).unwrap().0);
    assert_eq!((aw(Keys), aw(Tokens)), (("allow", "f32"), ("allow", "f32")));
}

#[test]
fn qwen4_route_gemv() {
    let mut c = qwen4_exp::Config::qwen4_35b_a3b(1, 2048);
    (c.stack.layers, c.layers) = (2, c.layers[..2].to_vec());
    let g = qwen4_exp::stepper::<RotatedMoe>(&c);
    let mut plat = Platform::default();
    (plat.backend, plat.arch, plat.units) = ("rocm".into(), "gfx1151".into(), 40);
    (plat.limits.lanes, plat.limits.group_bytes) = (32, 64 << 10);
    let (tf, f32f) = (named("trellis_k4_pmcgx").unwrap(), named("f32").unwrap());
    let mut pins = Pins::all(BF16_FORM);
    for k in ["*.moe.gate", "*.moe.up", "*.moe.down"] {
        pins = pins.pin(k, tf);
    }
    for k in ["*_su", "*_sv", "*signs*"] {
        pins = pins.pin(k, f32f);
    }
    let dev = Device::guess(&Settings::default()).on(plat).pinned(pins);
    let p = lower(&g, 0, &[(Seqs, 1), (Rows, 1), (Context, 2048)], &dev).unwrap();
    let n = |k| count(&p, k);
    assert_eq!(
        [
            n("rocm_route_gemv"),
            n("rocm_moe_route"),
            n("lane_softmax"),
            n("rocm_bf16_swiglu"),
            n("rocm_picked_mix_shared_trellis_k4_pmcgx"),
            n("rocm_picked_trellis_mix_t_trellis_k4_pmcgx"),
            n("rocm_bf16_multi_narrow")
        ],
        [2, 0, 0, 0, 2, 0, 4]
    );
}

#[test]
fn nemotron_rocm_conv_norm() {
    let mut c = nemotron_h::Config::nemotron3_5_transcribe(4, 256);
    (c.stack.layers, c.blocks) = (1, vec![nemotron_h::BlockKind::Mamba]);
    let g = nemotron_h::stepper(&c);
    let mut plat = Platform::default();
    (plat.backend, plat.arch, plat.units) = ("rocm".into(), "gfx1151".into(), 40);
    (plat.limits.lanes, plat.limits.group_bytes) = (32, 64 << 10);
    let dev = Device::guess(&Settings::default()).on(plat).pinned(Pins {
        weights: BF16_FORM,
        ..Pins::default()
    });
    for rows in [1u64, 4] {
        let p = lower(&g, 0, &[(Seqs, 4), (Rows, rows), (Context, 256)], &dev).unwrap();
        assert_eq!(count(&p, "conv_silu_tri_rocm_bf16"), 1, "rows={rows}");
        assert_eq!(count(&p, "rocm_ssm_gate_norm"), 1, "rows={rows}");
    }
}
