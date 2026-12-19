//! Unit tests for preserving BF16 KV on drafter recipes.

use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_engine::{Dtype, Pins, Recipe, keep_bf16_kept};
use tessera_rules as _;

#[test]
fn keep_bf16_kept_guards() {
    let mut recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![
            Dtype::parse("@kept=fp8").unwrap(),
            Dtype::parse("*@kept=int4").unwrap(),
        ],
        ..Recipe::default()
    };
    recipe.settle();
    assert_eq!(recipe.pins.kept.name(), FP8_FORM.name());
    keep_bf16_kept(&mut recipe);
    assert_eq!(recipe.pins.kept.name(), BF16_FORM.name());
    let bf16 = |f: &dyn tessera_engine::form::Load| f.name() == BF16_FORM.name();
    assert!(recipe.pins.spots.iter().all(|s| s.kept.is_none_or(bf16)));
    let mut f32_recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![Dtype::parse("@kept=f32").unwrap()],
        ..Recipe::default()
    };
    f32_recipe.settle();
    keep_bf16_kept(&mut f32_recipe);
    assert_eq!(f32_recipe.pins.kept.name(), F32_FORM.name());
}

#[test]
fn split_kept_multi_step() {
    use std::collections::HashSet;
    use tessera_engine::drama3::{Config, tower_stepper, tts_stepper};
    use tessera_engine::shared::PlainExperts;
    use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
    use tessera_lower::{Device, lower};
    let cfg = Config::small();
    let dev = Device::default();
    let sizes = [(Seqs, 2), (Rows, 1), (Context, 16), (Segments, 1)];
    // Single-step graph packs kept tensors into one arena.
    let single = lower(&tts_stepper::<PlainExperts>(&cfg), 0, &sizes, &dev).unwrap();
    let single_bufs: HashSet<u32> = single.kept.iter().map(|(_, s)| s.buffer).collect();
    assert!(single.kept.len() > 1);
    assert_eq!(single_bufs.len(), 1);
    // Multi-step graph gives each kept tensor its own buffer.
    let tower = tower_stepper(&cfg.tower, 2, 16);
    for entry in [0, 1] {
        let plan = lower(&tower, entry, &sizes, &dev).unwrap();
        let bufs: HashSet<u32> = plan.kept.iter().map(|(_, s)| s.buffer).collect();
        assert!(plan.kept.len() > 1);
        assert_eq!(bufs.len(), plan.kept.len());
        assert!(plan.kept.iter().all(|(_, s)| s.offset == 0));
    }
}

/// Lowers a vision tower under its shipped native-exact recipe.
fn native_exact(
    g: &tessera_engine::Graph,
    probe: &[(tessera_engine::DimName, u64)],
    at: &[(tessera_engine::DimName, u64)],
    gpus: &[(&str, &str, &str)],
) -> Vec<(String, Vec<tessera_lower::Step>, Option<&'static str>)> {
    use tessera_engine::{Compute, Site};
    use tessera_engine_hooks::resolve_activations;
    use tessera_gpukit::Platform;
    use tessera_lower::{Device, lower};
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM)
            .native_activations()
            .site(Site::Residual, BF16_FORM),
        dtype: vec![Dtype::new(":operand", "f32").unwrap()],
        ..Recipe::default()
    };
    recipe.settle();
    let mut plans = Vec::new();
    for &(be, arch, kernel) in gpus {
        let dev = Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe);
        let resolved = resolve_activations(&dev, g, 0, probe).unwrap();
        let pins = &resolved.pins;
        assert_eq!(pins.activations.name(), BF16_FORM.name(), "{be} {arch}");
        assert_eq!(resolved.compute, Compute::Exact, "{be} {arch}");
        let residual = pins.site_form(Site::Residual).map(|f| f.name());
        assert_eq!(residual, Some(BF16_FORM.name()), "{be} {arch}");
        let plan = lower(g, 0, at, &resolved).unwrap();
        let packed = plan.steps.into_iter().filter(|s| s.kernel.name() == kernel);
        let logits = pins.site_form(Site::Logits).map(|f| f.name());
        plans.push((format!("{be} {arch}"), packed.collect(), logits));
    }
    let host = Device::default().with(&recipe);
    let f32_devs = [("cuda", "sm_75"), ("metal", "applegpu_g15s")].map(|(be, arch)| {
        Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe)
    });
    for dev in f32_devs.iter().chain([&host]) {
        let got = resolve_activations(dev, g, 0, probe).unwrap();
        assert_eq!(got.pins.activations.name(), F32_FORM.name());
        assert!(got.pins.site_form(Site::Residual).is_none());
    }
    plans
}

#[test]
fn vision_native_exact() {
    use tessera_engine::Linear;
    use tessera_engine::nemotron_parse::{Config, MERGED, VisionConfig, vision_program};
    let vcfg = VisionConfig {
        depth: 2,
        ..Config::nemotron_parse_vision(3200)
    };
    let g = vision_program::<Linear>(&vcfg);
    let probe = [(MERGED, vcfg.max_merged)];
    let gpus = [
        ("cuda", "sm_121", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ];
    for (name, packed, _) in native_exact(&g, &probe, &probe, &gpus) {
        assert_eq!(packed.len(), vcfg.depth as usize, "{name}");
        for s in packed {
            assert_eq!(s.reads[0], s.reads[1], "{name}");
            assert_eq!(s.reads[1], s.reads[2], "{name}");
        }
    }
}

#[test]
fn glm53_vision_native_exact() {
    use tessera_engine::Linear;
    use tessera_engine::glm53_vision::{Config, MERGED, vision_program};
    let vcfg = Config::glm53(8000);
    let g = vision_program::<Linear>(&vcfg);
    let gpus = [
        ("cuda", "sm_121", "flash_packed_cuda"),
        ("cuda", "sm_120", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ];
    let probe = [(MERGED, vcfg.max_merged)];
    for (name, packed, logits) in native_exact(&g, &probe, &[(MERGED, 1369)], &gpus) {
        assert_eq!(packed.len(), vcfg.depth as usize, "{name}");
        assert_eq!(logits, Some(F32_FORM.name()), "{name}");
    }
}

#[test]
fn bounded_rejects_int4() {
    use tessera_engine::form::INT4_FORM;
    use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, Pick, Settings};
    let (g, _) = tessera_engine::testing::toy_decoder(1, 256, 5);
    let recipe = Recipe {
        pins: Pins::default().kept(INT4_FORM),
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let cfg = BoundedKvConfig {
        mode: BoundedKvMode::Merge,
        sinks: 64,
        merged: 64,
        window: 64,
        slack: 64,
        ..BoundedKvConfig::default()
    };
    let err = Engine::open_bounded(g, 256, &recipe, &settings, cfg)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("float kept cache"), "{err}");
}

#[test]
fn mistral5_unembed_topk_lp() {
    use tessera_engine::testing::{host_settings, open_target};
    use tessera_engine_hooks::{Hooks, top1_lp};
    use tessera_interp::{Tensor, run};
    use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper};
    use tessera_testkit::{Noise, weights};

    let mut cfg = Config::mistral5_small();
    cfg.stack.ffn = 512;
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let g = stepper::<Moe>(&cfg);
    let tws = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &tws, cfg.stack.max_context as usize, &host_settings());
    assert_eq!(engine.draft_vocab_cap(), Some(cfg.stack.vocab as usize));
    let hid = cfg.stack.hidden as usize;
    let h_vals: Vec<f32> = (0..hid).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let full = run(&g, &tws, 1, &[Tensor::f32(vec![1, hid], h_vals.clone())]).unwrap();
    let full_logits = full[1].floats().unwrap();
    for limit in [32usize, 8] {
        let slice = &full_logits[..limit];
        let mut sorted = slice.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let want_id = slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let k = if limit >= 16 { 16 } else { limit };
        let want_lp = top1_lp(sorted.first().copied(), sorted[..k].iter().copied());
        let (ids_no, lp_no) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), false)
            .unwrap();
        assert_eq!(ids_no, [want_id], "limit={limit} no_lp");
        assert!(lp_no.is_none());
        let (ids_lp, lp) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), true)
            .unwrap();
        assert_eq!(ids_lp, [want_id], "limit={limit} with_lp");
        let got_lp = lp.unwrap()[0];
        assert!(
            (got_lp - want_lp).abs() < 1e-4,
            "limit={limit}: got={got_lp} want={want_lp}"
        );
    }
}
