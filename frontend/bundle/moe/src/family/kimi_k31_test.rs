use super::kimi_k31::{KimiOffer, host_embed, parse_config, ple, rules_with};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use tessera_bundle_core::arch::{Ask, mlp_shared_layers, spot};
use tessera_bundle_core::testing::{FloatOffer, ScaledOffer, St, shape_of, slice, stem_name};
use tessera_bundle_core::{Overrides, Weights};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::form::BF16_FORM;
use tessera_engine::kimi_k31::{Config, Mixing, Moe, RotatedMoe, stepper, stepper_host_embed};
use tessera_engine::{PathSeg, PleStore};

const SAMPLE_VLM: &str = r#"{"architectures":["KimiK31ForConditionalGeneration"],"model_type":"kimi_k31","text_config":{"architectures":["KimiLinearForCausalLM"],"model_type":"kimi_linear","vocab_size":163840,"hidden_size":7168,"num_hidden_layers":93,"num_attention_heads":96,"v_head_dim":128,"intermediate_size":33792,"moe_intermediate_size":3072,"first_k_dense_replace":1,"num_shared_experts":2,"routed_expert_hidden_size":3584,"num_experts":896,"num_experts_per_token":16,"routed_scaling_factor":1.0,"q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"attn_res_block_size":12,"activation_situ_beta":4.0,"activation_situ_linear_beta":25.0,"rms_norm_eps":1e-5,"dsa_config":{"index_num_heads":32,"index_head_dim":128,"index_topk":2048},"linear_attn_config":{"full_attn_layers":[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,93],"short_conv_kernel_size":4,"gate_lower_bound":-5.0}}}"#;
#[test]
fn spot_and_parse() {
    assert_eq!(spot(SAMPLE_VLM).unwrap().name, "kimi_k31");
    let g = parse_config(SAMPLE_VLM, [4, 1024]).unwrap();
    let w = Config::kimi_k31(4, 1024);
    let k = |c: &Config| {
        let s = &c.stack;
        (
            s.vocab,
            s.hidden,
            s.layers,
            c.dense_ffn,
            c.shared_ffn,
            c.routed_hidden,
            c.experts,
            c.top_k,
            c.attn_res_block,
        )
    };
    assert_eq!(
        (k(&g), &g.layers, g.layers[3], g.layers[92]),
        (k(&w), &w.layers, Mixing::Mla, Mixing::Mla)
    );
}
#[test]
fn rules_cover_graphs() {
    let c = Config::kimi_k31_small();
    for (rotated, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let rules = rules_with(&c, rotated, "language_model.model", &HashSet::new());
        let mapped: HashSet<String> = rules.into_iter().map(|(k, _)| k).collect();
        assert!(
            g.weights
                .iter()
                .all(|w| mapped.contains(&PathSeg::dotted(&w.path)))
        );
        assert_eq!(mapped.len(), g.weights.len(), "rotated={rotated}");
    }
    let plain = rules_with(&c, true, "model", &HashSet::from([1usize]));
    let has = |k, v| plain.iter().any(|(a, b)| a == k && b == v);
    assert!(has("head", "lm_head"));
    assert!(has(
        "layers.1.moe.shared.gate",
        "model.layers.1.mlp.shared_experts.gate_proj"
    ));
    assert!(has(
        "layers.2.moe.shared.gate",
        "model.layers.2.block_sparse_moe.shared_experts.gate_proj"
    ));
    let (mut tc, ep) = (c, [PathSeg::Field("embed".into())]);
    tc.stack.taps = vec![1, 4];
    for (tg, host) in [
        (stepper::<Moe>(&tc), false),
        (stepper_host_embed::<Moe>(&tc), true),
        (stepper_host_embed::<RotatedMoe>(&tc), true),
    ] {
        let (has_e, e) = (tg.weights.iter().any(|w| w.path == ep), &tg.entries[0]);
        let w = tg.node(e.outputs[2].node).ty.shape.0[1].value(&tg.dims, &|_| None);
        let want = (if host { 4 } else { 3 }, !host, 3, Some(256));
        assert_eq!((e.inputs.len(), has_e, e.outputs.len(), w), want);
    }
}
fn mock_offer(
    c: &Config,
    g: &tessera_engine::Graph,
    want_mlp: &HashSet<usize>,
    padded_a: &[f32],
    unpadded_a: &[f32],
) -> KimiOffer {
    let heads = c.stack.heads as usize;
    let rule_map: HashMap<_, _> = rules_with(c, false, "language_model.model", want_mlp)
        .into_iter()
        .collect();
    let (mut slices, mut floats) = (Vec::new(), HashMap::new());
    for w in &g.weights {
        let (p, shape) = (PathSeg::dotted(&w.path), shape_of(g, &w.ty.shape));
        let stem = &rule_map[&p];
        if let Some((pre, post)) = stem.split_once("{}") {
            let (sub, n) = (&shape[1..], shape[1..].iter().product());
            for e in 0..shape[0] {
                let name = format!("{pre}{e}{post}.weight");
                slices.push(slice(&name, sub, Stored::F32));
                floats.insert(name, vec![0.25; n]);
            }
            continue;
        }
        let raw = ["A_log", "dt_bias", "e_score_correction_bias", "k_norm.bias"]
            .iter()
            .any(|s| stem.ends_with(s));
        let name = stem_name(stem, raw);
        let (s_shape, data) = match p.as_str() {
            "layers.0.kda.a_log" => (vec![heads * 2], padded_a.to_vec()),
            "layers.1.kda.a_log" => (vec![heads], unpadded_a.to_vec()),
            _ => (shape.clone(), vec![0.5; shape.iter().product()]),
        };
        slices.push(slice(&name, s_shape, Stored::F32));
        floats.insert(name, data);
    }
    KimiOffer::new(Box::new(FloatOffer { slices, floats }), heads)
}
#[test]
fn resolve_padded_mixed() {
    let c = Config::kimi_k31_small();
    let heads = c.stack.heads as usize;
    let g = stepper::<Moe>(&c);
    let want_mlp = HashSet::from([1usize]);
    let padded_a: Vec<f32> = (0..heads * 2)
        .map(|i| if i < heads { i as f32 + 1.5 } else { 99.0 })
        .collect();
    let unpadded_a: Vec<f32> = (0..heads).map(|i| -(i as f32 + 1.0)).collect();
    let offer = mock_offer(&c, &g, &want_mlp, &padded_a, &unpadded_a);
    assert!(
        offer
            .filed("language_model.model.layers.0.self_attn.A_log")
            .is_none()
    );
    let got_mlp = mlp_shared_layers(&offer.slices(), "language_model.model");
    assert_eq!(got_mlp, want_mlp);
    let rules = rules_with(&c, false, "language_model.model", &got_mlp);
    tessera_bundle_core::pins(&g, &offer, c.stack.layers, &[&rules]).unwrap();
    let (loaded, _) =
        tessera_bundle_core::pull_shared(&g, &offer, c.stack.layers, &[&rules], &|_| None).unwrap();
    let to_f32 = |wt: tessera_engine::Weight| match wt {
        tessera_engine::Weight::Floats(t) => t.floats().unwrap().to_vec(),
        tessera_engine::Weight::Packed(_, b) => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        tessera_engine::Weight::Filed(_, _) => panic!("unexpected filed weight"),
    };
    let by_path: HashMap<_, _> = g
        .weights
        .iter()
        .zip(loaded)
        .map(|(w, wt)| (PathSeg::dotted(&w.path), to_f32(wt)))
        .collect();
    assert_eq!(by_path["layers.0.kda.a_log"], padded_a[..heads]);
    assert_eq!(by_path["layers.1.kda.a_log"], unpadded_a);
    let (p, q) = ("x.0.self_attn.A_log", "x.1.self_attn.A_log");
    let sl = |n: &str, s: &[usize]| slice(n, s, Stored::F32);
    let v = vec![sl(p, &[heads * 2]), sl(q, &[heads]), sl("w", &[1])];
    let sc = [(p, 0.9), (q, 0.25), ("w", 0.5)];
    let o = KimiOffer::new(Box::new(ScaledOffer::named(v, &sc)), heads);
    let g = |n: &str| o.input_scale(n);
    let want = [None, Some(0.25), Some(0.5), None];
    assert_eq!([g(p), g(q), g("w"), g("missing")], want);
}
const FLAT_1L: &str = r#"{"architectures":["KimiLinearForCausalLM"],"model_type":"kimi_linear","vocab_size":4,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"v_head_dim":4,"intermediate_size":8,"moe_intermediate_size":8,"first_k_dense_replace":1,"routed_expert_hidden_size":8,"num_experts":2,"num_experts_per_token":1,"q_lora_rank":4,"kv_lora_rank":4,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"linear_attn_config":{"full_attn_layers":[],"short_conv_kernel_size":4,"gate_lower_bound":-5.0}}"#;
fn write_exlr8_flat(dir: &std::path::Path, vals: &[f32]) {
    let c = parse_config(FLAT_1L, [1, 8]).unwrap();
    let g = stepper::<Moe>(&c);
    let rmap: HashMap<_, _> = rules_with(&c, false, "model", &HashSet::new())
        .into_iter()
        .collect();
    let (mut vocab, mut dense) = (St::default(), St::default());
    let hf = r#"{"embed_tokens":"model.embed_tokens","norm.weight":"model.norm.weight","lm_head":"lm_head"}"#;
    vocab.meta(json!({"format": "exlr8-v4", "hf_names": hf}));
    dense.meta(json!({"format": "exlr8-v4"}));
    for w in &g.weights {
        let (p, sh) = (PathSeg::dotted(&w.path), shape_of(&g, &w.ty.shape));
        let stem = &rmap[&p];
        let name = stem_name(stem, stem.ends_with("A_log") || stem.ends_with("dt_bias"));
        if p == "embed" {
            vocab.raw("embed_tokens.weight", "BF16", &sh, &BF16_FORM.pack(vals));
        } else if let Some(rest) = name.strip_prefix("model.layers.0.") {
            dense.zeros(rest, "F32", &sh);
        } else {
            vocab.zeros(name.strip_prefix("model.").unwrap_or(&name), "F32", &sh);
        }
    }
    vocab.write(&dir.join("dense/exlr8-vocab.safetensors"));
    dense.write(&dir.join("dense/exlr8-dense-000.safetensors"));
}

#[test]
fn host_embed_table() {
    let vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    let dir = tessera_testkit::Scratch::new("kimi-ple-exlr8");
    write_exlr8_flat(&dir, &vals);
    let arch = spot(FLAT_1L).unwrap();
    let (mut ov, step_fn, ple_fn) = (Overrides::default(), arch.step.unwrap(), arch.ple.unwrap());
    let ep = [PathSeg::Field("embed".into())];
    let has_e = |g: &tessera_engine::Graph| g.weights.iter().any(|w| w.path == ep);
    let ask = Ask::plain(&dir, [1, 8], &ov, FLAT_1L);
    let (gh, wh, _) = step_fn(arch, &ask).unwrap();
    let base_offer = tessera_bundle_core::offer(&dir, None).unwrap();
    assert_eq!(wh.offer().unwrap().max_readers(), base_offer.max_readers());
    let mut store = PleStore::open(ple_fn(&ask, &wh).unwrap().unwrap()).unwrap();
    let row = store.fill_tokens(&[2], 1).unwrap();
    assert!(gh.entries[0].inputs.len() == 4 && !has_e(&gh));
    assert_eq!(row.floats().unwrap(), &vals[16..24]);
    ov.device_embed();
    let ask_d = Ask::plain(&dir, [1, 8], &ov, FLAT_1L);
    let (gd, wd, _) = step_fn(arch, &ask_d).unwrap();
    let no_ple = ple_fn(&ask_d, &wd).unwrap().is_none();
    assert!(gd.entries[0].inputs.len() == 3 && has_e(&gd) && no_ple);
    let (def_ov, empty, bf) = (
        Overrides::default(),
        Weights::Held(Vec::new()),
        BF16_FORM.pack(&vals),
    );
    let (vlm, ew) = (
        SAMPLE_VLM.replace("163840", "4").replace("7168", "8"),
        "model.embed_tokens.weight",
    );
    let no_ple = |tag: &str, json: &str, st: St| {
        let d = tessera_testkit::Scratch::new(tag);
        st.write(&d.join("model.safetensors"));
        let a = Ask::plain(&d, [1, 8], &def_ov, json);
        assert!(ple(&a, &empty).unwrap().is_none());
    };
    let (mut mix, mut fp8, mut bare) = (St::default(), St::default(), St::default());
    mix.zeros("language_model.model.embed_tokens.weight", "F16", &[4, 8])
        .f32(ew, &[4, 8], &vals);
    fp8.raw(ew, "BF16", &[4, 8], &bf);
    fp8.raw(
        "model.embed_tokens.weight_packed",
        "F8_E4M3",
        &[4, 8],
        &[0; 32],
    );
    fp8.f32("model.embed_tokens.weight_scale", &[4, 1], &[1.0; 4]);
    bare.f32("model.embed_tokens", &[4, 8], &vals);
    bare.raw(ew, "BF16", &[4, 8], &bf);
    no_ple("kimi-ple-mixed", &vlm, mix);
    no_ple("kimi-ple-fp8", FLAT_1L, fp8);
    no_ple("kimi-ple-bare", FLAT_1L, bare);
    let (c, off) = (
        parse_config(FLAT_1L, [1, 8]).unwrap(),
        tessera_bundle_core::offer(&dir, None).unwrap(),
    );
    let (sl, u) = (off.slices(), [("embed".into(), "x".into())]);
    let h = host_embed(&dir, &u, &c, off.as_ref(), &sl);
    assert!(h.unwrap().is_none());
}
