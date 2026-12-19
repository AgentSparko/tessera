use super::mistral5::{mtp_rules, parse_config, parse_mtp_config, rules_with};
use std::collections::{HashMap, HashSet};
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::testing::{FloatOffer, shape_of, slice, stem_name};
use tessera_checkpoint::Stored;
use tessera_engine::PathSeg;
use tessera_engine::mistral5::{
    BiasSpace, Config, Moe, RotatedMoe, mtp_config, mtp_stepper, mtp_stepper_host_embed, stepper,
};

const NANO_JSON: &str = r#"{
  "dim": 3072, "vocab_size": 262144, "n_heads": 16, "n_kv_heads": 1, "head_dim": 256,
  "hidden_dim": 12288, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": null}},
  "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048, "norm_eps": 1e-6},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "router_bias_space": "score"},
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
}"#;

const FLASH_JSON: &str = r#"{
  "dim": 5632, "vocab_size": 262144, "n_heads": 32, "n_kv_heads": 1, "head_dim": 256,
  "hidden_dim": 22528, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": -20.0}},
  "dsa": {"n_heads": 8, "head_dim": 128, "topk": 2048, "norm_eps": 1e-6},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536, "shortcut_moe_pos1": true, "router_bias_space": "logit"},
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
}"#;

#[test]
fn parse_nano_flash() {
    assert_eq!(spot(NANO_JSON).unwrap().name, "mistral5");
    assert_eq!(spot(FLASH_JSON).unwrap().name, "mistral5");
    let nano = parse_config(NANO_JSON, [2, 512]).unwrap();
    let want_n = Config::nano(2, 512);
    assert_eq!(nano.blocks, want_n.blocks);
    assert_eq!(nano.bias_space, BiasSpace::Score);
    assert_eq!(nano.gdp.decay_lower, None);
    assert_eq!((nano.index.raw_heads, nano.index.heads), (4, 4));
    assert_eq!(nano.stack.layers, 40);

    let flash = parse_config(FLASH_JSON, [4, 1024]).unwrap();
    let want_f = Config::flash(4, 1024);
    assert_eq!(flash.blocks, want_f.blocks);
    assert_eq!(flash.bias_space, BiasSpace::Logit);
    assert_eq!(flash.gdp.decay_lower, Some(-20.0));
    assert_eq!((flash.index.raw_heads, flash.index.heads), (8, 8));
    assert_eq!(flash.stack.layers, 52);
}

#[test]
fn rules_cover_graphs() {
    let c = Config::mistral5_small();
    for (rotated, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let rules = rules_with(&c, rotated, "tok_embeddings", &HashSet::new());
        let mapped: HashSet<String> = rules.iter().map(|(k, _)| k.clone()).collect();
        for w in &g.weights {
            let p = PathSeg::dotted(&w.path);
            assert!(
                mapped.contains(&p),
                "missing rule for {p} rotated={rotated}"
            );
        }
        assert_eq!(mapped.len(), g.weights.len(), "rotated={rotated}");
    }
    let r = rules_with(&c, false, "mm_embeddings.tok_embeddings", &HashSet::new());
    let has = |k, v| r.iter().any(|(a, b)| a == k && b == v);
    assert!(has("embed", "mm_embeddings.tok_embeddings"));
    assert!(has("layers.0.dense.w1", "layers.1.ffn.ffn.w1"));
    assert!(has("layers.2.moe.router", "layers.3.gate"));
    assert!(has("layers.2.moe.up", "layers.3.experts.{}.w1"));

    for (json, shortcut) in [(NANO_JSON, true), (FLASH_JSON, false)] {
        let mut p: serde_json::Value = serde_json::from_str(json).unwrap();
        p["mtp"] = serde_json::json!({"n_layers":1,"shortcut_moe":shortcut,"dsa":p["dsa"]});
        let mc = parse_mtp_config(&p.to_string(), [1, 64]).unwrap();
        assert_eq!(mc.shortcut_moe, shortcut);
    }
    for (shortcut_moe, rotated, host_emb) in [
        (true, false, false),
        (true, true, true),
        (false, false, false),
        (false, true, false),
    ] {
        let mut mc = mtp_config(&c);
        mc.shortcut_moe = shortcut_moe;
        let g = match (rotated, host_emb) {
            (true, true) => mtp_stepper_host_embed::<RotatedMoe>(&mc),
            (true, false) => mtp_stepper::<RotatedMoe>(&mc),
            (false, true) => mtp_stepper_host_embed::<Moe>(&mc),
            (false, false) => mtp_stepper::<Moe>(&mc),
        };
        let r = mtp_rules(&mc, rotated, !host_emb, &[]);
        let mapped: HashSet<String> = r.iter().map(|(k, _)| k.clone()).collect();
        for w in &g.weights {
            let p = PathSeg::dotted(&w.path);
            assert!(mapped.contains(&p), "missing mtp rule {p}");
        }
        assert_eq!(mapped.len(), g.weights.len());
    }
}

#[test]
fn resolve_mistral_tensors() {
    let c = Config::mistral5_small();
    let g = stepper::<Moe>(&c);
    let rules = rules_with(&c, false, "tok_embeddings", &HashSet::new());
    let rmap: HashMap<_, _> = rules.iter().cloned().collect();
    let (mut slices, mut floats) = (Vec::new(), HashMap::new());
    for w in &g.weights {
        let (p, shape) = (PathSeg::dotted(&w.path), shape_of(&g, &w.ty.shape));
        let stem = &rmap[&p];
        if let Some((pre, post)) = stem.split_once("{}") {
            let (sub, n) = (&shape[1..], shape[1..].iter().product());
            for e in 0..shape[0] {
                let name = format!("{pre}{e}{post}.weight");
                slices.push(slice(&name, sub, Stored::F32));
                floats.insert(name, vec![0.25; n]);
            }
            continue;
        }
        let bare = [
            "read_logit",
            "write_logit",
            "retention_logit",
            "A_log",
            "dt_bias",
            "router_biases",
            ".bias",
        ]
        .iter()
        .any(|s| stem.ends_with(s));
        let name = stem_name(stem, bare);
        let s_shape = if stem.ends_with("_conv1d") {
            vec![shape[0], 1, shape[1]]
        } else {
            shape.clone()
        };
        slices.push(slice(&name, s_shape, Stored::F32));
        floats.insert(name, vec![0.5; shape.iter().product()]);
    }
    let offer = FloatOffer { slices, floats };
    tessera_bundle_core::pins(&g, &offer, c.stack.layers, &[&rules]).unwrap();
    let (loaded, _) =
        tessera_bundle_core::pull_shared(&g, &offer, c.stack.layers, &[&rules], &|_| None).unwrap();
    assert_eq!(loaded.len(), g.weights.len());
}

#[test]
fn pruned_flash() {
    let mut p: serde_json::Value = serde_json::from_str(FLASH_JSON).unwrap();
    p["mxfp4_pruned_experts"] = serde_json::json!({
        "format":"ml5_mxfp4_pruned_v1","blocks":{"3":[[512,2560]],"9":[[512,1792]]}
    });
    let json = p.to_string();
    let c = parse_config(&json, [1, 64]).unwrap();
    assert_eq!(mtp_config(&c).blocks[0].routed_ffn, None);
    let g = stepper::<RotatedMoe>(&c);
    let rules = rules_with(&c, false, "tok_embeddings", &HashSet::new());
    for (id, layer, width) in [(3, 5, 2560), (9, 16, 1792), (24, 42, 7168)] {
        let up = format!("layers.{id}.moe.up");
        assert!(rules.contains(&(up.clone(), format!("layers.{layer}.experts.{{}}.w1"))));
        let w = g
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == up)
            .unwrap();
        assert_eq!(shape_of(&g, &w.ty.shape), [512, width, 1536]);
    }
    for bad in ["[256,128],[256,256]", "[511,1792]", "[512,1793]", "[512,0]"] {
        assert!(parse_config(&json.replace("[512,1792]", bad), [1, 64]).is_err());
    }
    assert!(parse_config(&json.replace("pruned_v1", "pruned_v2"), [1, 64]).is_err());
}
