use crate::mtp::headless_rules;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::repack::Streamed;
use tessera_bundle_core::testing::{St, rule_slices};
use tessera_bundle_moe::family::mla::config;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::form::named;
use tessera_engine::mla::{Moe, RotatedMoe};
use tessera_engine::{PathSeg, Weight, mtp_model};

const GLM_CONFIG: &str = r#"{
  "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 78,
  "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
  "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32,
  "intermediate_size": 128, "moe_intermediate_size": 128,
  "n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 3,
  "routed_scaling_factor": 2.5, "rope_parameters": {"rope_theta": 8000000},
  "rms_norm_eps": 1e-5, "index_n_heads": 2, "index_head_dim": 32,
  "index_topk": 4, "index_topk_freq": 4
}"#;

struct MockOffer(Vec<Slice>);

impl Offer for MockOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let s = self.0.iter().find(|s| s.name == name).unwrap();
        Ok(vec![0.0; s.elements()])
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        let s = self.0.iter().find(|s| s.name == name).unwrap();
        let Stored::Form(f) = s.stored else {
            return Err(Error::Format(name.into()));
        };
        Ok(vec![0u8; f.bytes(s.elements())])
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        name.contains(".experts.").then(|| vec![2, 3])
    }
}

fn mock_slices(
    g: &tessera_engine::Graph,
    rules: &[tessera_bundle_core::names::Rule],
    st: Stored,
) -> Vec<Slice> {
    let bare = ["bias", "biases", ".su", ".sv", "signs_in", "signs_out"];
    rule_slices(g, rules, st, |stem| bare.iter().any(|b| stem.ends_with(b)))
}

/// Checks MTP load diagnostics for absent layer and missing codes.
fn check_missing_mtp() {
    let dir = tessera_testkit::Scratch::new("mtp-diag");
    let load_err = |d: &std::path::Path| {
        let ov = tessera_bundle_core::Overrides::default();
        crate::mtp::load(d, ([1, 8], tessera_engine::Steps::Plain), &[], &ov, None)
            .err()
            .unwrap()
            .to_string()
    };
    std::fs::write(dir.join("config.json"), GLM_CONFIG).unwrap();
    St::default()
        .zeros("embed_tokens.weight", "F32", &[64, 128])
        .zeros("norm.weight", "F32", &[128])
        .zeros("lm_head.weight", "F32", &[64, 128])
        .write(&dir.join("dense/exlr8-vocab.safetensors"));
    let absent = load_err(&dir);
    let dstr = dir.display().to_string();
    for want in [
        "MTP layer 78",
        &dstr,
        "model.layers.78.eh_proj.weight",
        "Drop --mtp",
    ] {
        assert!(absent.contains(want), "{absent}");
    }
    // Present MTP dense shard and expert index, missing expert codes.
    let target = config(GLM_CONFIG, 1, 8).unwrap();
    let g = mtp_model::headless_stepper::<Moe>(&mtp_model::config(&target, false));
    let r = headless_rules(78, false, false, true);
    let mut dense = St::default();
    for s in mock_slices(&g, &r, Stored::F32) {
        let Some(l) = s.name.strip_prefix("model.layers.78.") else {
            continue;
        };
        if !l.starts_with("mlp.experts.") && !l.starts_with("mlp.shared_experts.") {
            dense.zeros(&s.name, "F32", &s.shape);
        }
    }
    dense.write(&dir.join("dense/exlr8-dense.safetensors"));
    St::default()
        .zeros("signs.in", "I8", &[128])
        .zeros("k3.gate.svh", "F16", &[2, 128])
        .write(&dir.join("experts/exlr8-layer-078.index.safetensors"));
    let err = load_err(&dir);
    for want in [
        "MTP layer 78",
        &dstr,
        "moe.gate (expected model.layers.78.mlp.experts.{}.gate_proj): in no slice",
        "experts/exlr8-layer-078.index.safetensors has no experts/exlr8-layer-078.k3.safetensors",
        "Drop --mtp",
    ] {
        assert!(err.contains(want), "{err}");
    }
}

#[test]
fn mtp_names_resolve() {
    let target = config(GLM_CONFIG, 1, 8).unwrap();
    let layer = target.stack.layers;
    for (rot, idx) in [(true, true), (false, false)] {
        let mc = mtp_model::config(&target, idx);
        let g = match rot {
            true => mtp_model::headless_stepper::<RotatedMoe>(&mc),
            false => mtp_model::headless_stepper::<Moe>(&mc),
        };
        let r = headless_rules(layer, idx, rot, true);
        let slices = mock_slices(&g, &r, Stored::F32);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        assert_eq!(
            tessera_bundle_core::names::has_rotated_experts(&slices),
            rot
        );
        if rot {
            for exp in [
                "model.layers.78.eh_proj.weight",
                "model.layers.78.enorm.weight",
                "model.layers.78.hnorm.weight",
                "model.layers.78.shared_head.norm.weight",
                "model.layers.78.self_attn.indexer.wq_b.weight",
                "model.layers.78.mlp.experts.gate.weight",
            ] {
                assert!(slices.iter().any(|s| s.name == exp), "{exp}");
            }
        }
    }
    check_missing_mtp();
    check_qwen4_mtp();
    check_ling_mtp();
    check_mistral5_mtp();
}

fn check_ling_mtp() {
    use tessera_engine::{bailing, bailing_mtp};
    let target = bailing::Config::small();
    let layer = target.base.stack.layers;
    let mc = bailing_mtp::config(&target);
    for rot in [false, true] {
        let g = match rot {
            true => bailing_mtp::headless_stepper::<bailing::RotatedMoe>(&mc),
            false => bailing_mtp::headless_stepper::<bailing::Moe>(&mc),
        };
        let r = tessera_bundle_moe::family::bailing::mtp_rules(layer, rot);
        let slices = mock_slices(&g, &r, Stored::BF16);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        for exp in [
            "model.word_embeddings.weight",
            "model.layers.4.eh_proj.weight",
            "model.layers.4.final_layernorm.weight",
            "model.layers.4.attention.g_proj.weight",
            "model.layers.4.attention.dense.weight",
            "model.layers.4.mlp.gate.expert_bias",
        ] {
            assert!(slices.iter().any(|s| s.name == exp), "{exp}");
        }
    }
}

fn check_qwen4_mtp() {
    use tessera_engine::qwen4_exp as q4;
    let mut moe_cfg = q4::mtp_config(&q4::Config::moe_tiny());
    (moe_cfg.stack.hidden, moe_cfg.stack.ffn, moe_cfg.shared_ffn) = (256, 256, 256);
    for (rot, plural, lm) in [
        (false, false, "model.language_model"),
        (true, true, "model"),
    ] {
        let g = match rot {
            true => q4::mtp_stepper::<q4::RotatedMoe>(&moe_cfg),
            false => q4::mtp_stepper::<q4::Moe>(&moe_cfg),
        };
        let r = tessera_bundle_dense::family::qwen4_exp::mtp_rules(&moe_cfg, rot, lm, plural);
        let slices = mock_slices(&g, &r, Stored::BF16);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        if !rot {
            // One stacked tensor per expert set, like the release checkpoint.
            let flat: Vec<_> = r
                .iter()
                .map(|(p, s)| (p.clone(), s.replace(".{}.", ".")))
                .collect();
            let off = MockOffer(mock_slices(&g, &flat, Stored::BF16));
            let pins = crate::mtp::qwen4_mtp_pins(&g, &off, &[&r]).unwrap();
            assert!(!pins.mixed.is_empty(), "MTP pins keep mixed widths");
            let f = |p: &[&str]| {
                let segs: Vec<_> = p.iter().map(|s| PathSeg::Field((*s).into())).collect();
                pins.form(&segs).name()
            };
            assert_eq!(
                (f(&["embed"]), f(&["moe", "router"]), f(&["fc_hidden"])),
                ("bf16", "bf16", "mxfp8")
            );
            assert_eq!((f(&["moe", "up"]), f(&["moe", "down"])), ("mxfp8", "mxfp8"));
            let fc = [PathSeg::Field("fc_hidden".into())];
            let fc_at = g.weights.iter().position(|w| w.path == fc).unwrap() as u32;
            let s = Streamed {
                graph: g,
                offer: Box::new(off),
                rules: r,
                pins,
            };
            let mut got = None;
            tessera_bundle_core::Weights::Streamed(Box::new(s))
                .each_share(
                    |at| (at == fc_at).then_some(tessera_engine::WeightShare::axis(0, 0, 32)),
                    |at, w| -> Result<(), Error> {
                        if at == fc_at
                            && let Weight::Packed(f, b) = w
                        {
                            got = Some((f.name(), b.len()));
                        }
                        Ok(())
                    },
                )
                .unwrap();
            let rows = 32 * named("mxfp8").unwrap().bytes(256);
            assert_eq!(got, Some(("mxfp8", rows)));
        }
    }
    let mut dense_cfg = q4::mtp_config(&q4::Config::tiny());
    (dense_cfg.experts, dense_cfg.top_k) = (0, 0);
    let dg = q4::mtp_stepper::<q4::DenseMlp>(&dense_cfg);
    let dr = tessera_bundle_dense::family::qwen4_exp::mtp_rules(&dense_cfg, false, "model", false);
    let ds = mock_slices(&dg, &dr, Stored::BF16);
    assert_eq!(resolve(&dg, &ds, &[&dr]).unwrap().len(), dg.weights.len());
}

fn check_mistral5_mtp() {
    use tessera_engine::mistral5 as m5;
    let mut mc = m5::mtp_config(&m5::Config::mistral5_small());
    (mc.stack.hidden, mc.routed_hidden, mc.shared_ffn) = (256, 128, 256);
    let g = m5::mtp_stepper::<m5::Moe>(&mc);
    let r = tessera_bundle_moe::family::mistral5::mtp_rules(&mc, false, true, &[]);
    let sl = mock_slices(&g, &r, Stored::BF16);
    let pins = crate::mtp::mistral5_mtp_pins(&g, &MockOffer(sl), &[&r]).unwrap();
    let f = |p: &str| {
        let s: Vec<_> = p.split('.').map(|k| PathSeg::Field(k.into())).collect();
        pins.form(&s).name()
    };
    let q = ["eh_proj", "mqa.wq", "moe.shared.w1"];
    let k = [
        "embed",
        "moe.router",
        "moe.down_proj",
        "moe.up_proj",
        "indexer.wk",
    ];
    assert!(q.iter().all(|p| f(p) == "mxfp8") && k.iter().all(|p| f(p) == "bf16"));
}

#[test]
fn dfly_needs_kv_layers() {
    let dir = tessera_testkit::Scratch::new("dfly-detect");
    St::default()
        .zeros("model.dfly_layers.final_norm.weight", "F32", &[4])
        .write(&dir.join("exlr8-dfly.safetensors"));
    let ov = tessera_bundle_core::Overrides::default();
    let detect = |json: &str| {
        std::fs::write(dir.join("config.json"), json).unwrap();
        crate::hy4_dfly::is_dfly(&dir, &ov, None).unwrap()
    };
    assert!(!detect(r#"{"dfly_num_hidden_layers": 3}"#));
    assert!(detect(
        r#"{"dfly_num_hidden_layers": 1, "dfly_target_kv_layers": [7]}"#
    ));
    let mut c = tessera_engine::hy4::dfly::DflyConfig::small();
    (c.layers, c.hidden, c.v_head, c.target_kv_layers) = (1, 256, 64, vec![7]);
    let g = tessera_engine::hy4::dfly::stepper(&c);
    let r = crate::hy4_dfly::rules(1, c.post_proj_norm);
    let mut sl = rule_slices(&g, &r, Stored::BF16, |s| s.ends_with("sinks"));
    let p = |s: &[Slice], h| crate::hy4_dfly::draft_pins(&g, &MockOffer(s.to_vec()), 1, &[&r], h);
    let f = |s: &str| PathSeg::Field(s.into());
    let ls = |n| [f("layers"), PathSeg::Index(0), f(n)];
    let (hd, o, sk) = ([f("head")], ls("o"), ls("sinks"));
    for (k, w) in [
        (None, "mxfp8"),
        (Some("native"), "bf16"),
        (Some("int4_g32"), "int4_g32"),
    ] {
        let q = p(&sl, k).unwrap();
        let got = [q.form(&hd).name(), q.form(&o).name(), q.form(&sk).name()];
        assert_eq!(got, [w, "mxfp8", "f32"]);
    }
    let hi = sl.iter().position(|s| s.name == "lm_head.weight").unwrap();
    sl[hi].stored = Stored::Form(named("mxfp8").unwrap());
    let nat = p(&sl, Some("native")).unwrap();
    assert!(p(&sl, Some("int4_g32")).is_err() && nat.form(&hd).name() == "mxfp8");
}
