use crate::dflash::{
    MeldedOffer, Overlay, draft_pins, extra_rules, has_norms, melded_config_json, open_melded,
    shared_rules,
};
use tessera_bundle_core::names;
use tessera_bundle_core::testing::{ScaledOffer as SO, St, pin_form, slice as slf};
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::F16;
use tessera_engine::block::{INT2_G32, INT4_G32};
use tessera_engine::dflash::{
    Config, DraftQuant, TargetSpec, default_layers, stepper, stepper_rotated,
};
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::trellis::{Codebook, form_for};
use tessera_engine::{Norm, PathSeg};

struct Mock(Vec<Slice>);

impl Offer for Mock {
    fn slices(&self) -> Vec<Slice> {
        self.0.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Err(Error::Format(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Err(Error::Format(name.into()))
    }
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        Ok(format!("{name}:{axis}:{}:{}", range.0, range.1).into_bytes())
    }
}
fn sl(name: impl Into<String>, shape: &[usize]) -> Slice {
    slf(name, shape, Stored::BF16)
}
fn target(vocab: u64, hidden: u64) -> TargetSpec {
    TargetSpec {
        vocab,
        hidden,
        layers: 8,
        tied: false,
    }
}
fn draft_slices(layers: usize) -> Vec<Slice> {
    let mut out = vec![
        sl("fc.weight", &[64, 128]),
        sl("hidden_norm.weight", &[64]),
        sl("norm.weight", &[64]),
    ];
    let groups: &[(&[usize], &str)] = &[
        (&[64], "input_layernorm post_attention_layernorm"),
        (&[16], "self_attn.q_norm self_attn.k_norm"),
        (&[64, 64], "self_attn.q_proj self_attn.o_proj"),
        (&[32, 64], "self_attn.k_proj self_attn.v_proj"),
        (&[128, 64], "mlp.gate_proj mlp.up_proj"),
        (&[64, 128], "mlp.down_proj"),
    ];
    for i in 0..layers {
        for (shape, stems) in groups {
            for s in stems.split(' ') {
                out.push(sl(format!("layers.{i}.{s}.weight"), shape));
            }
        }
    }
    out
}
fn read_cfg(json: &str, target: &TargetSpec) -> Config {
    let offer = Offered::parse("config.json", json).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let cfg = Config::read(&mut keys, target, 1, 64);
    keys.finish().unwrap();
    cfg
}
fn bridge_slices() -> Vec<Slice> {
    let mut d = draft_slices(2);
    let extra: &[(&str, &[usize])] = &[
        ("codebook", &[256, 32]),
        ("gate.weight", &[16, 32]),
        ("gate.bias", &[16]),
        ("predecessor_gate.weight", &[16, 32]),
        ("prev.weight", &[16, 32]),
        ("early_read_weights", &[1, 32, 64]),
        ("read_weight", &[32, 64]),
        ("feature_write_weights", &[2, 64, 16]),
    ];
    for &(tail, shape) in extra {
        d.push(sl(format!("selected_prefix_bridge.{tail}"), shape));
    }
    d
}
#[test]
fn config_and_names() {
    assert_eq!(default_layers(36, 5), vec![1, 9, 17, 25, 33]);
    let target = target(256, 64);
    let json = r#"{"block_size":16,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"mask_token_id":99,"target_layer_ids":[1,5]}}"#;
    let cfg = read_cfg(json, &target);
    assert_eq!((cfg.block_size, cfg.mask_token), (16, 99));
    assert_eq!((cfg.tap_layers(), cfg.tap_width()), (vec![2, 6], 128));
    let draft = draft_slices(2);
    assert!(has_norms(&draft));
    let tgt = vec![
        sl("model.embed_tokens.weight", &[256, 64]),
        sl("lm_head.weight", &[256, 64]),
        sl("model.norm.weight", &[64]),
    ];
    let (a, b) = (Mock(draft), Mock(tgt.clone()));
    let graph = stepper::<Norm>(&cfg);
    let claims = names::resolve(&graph, &Overlay::new(&a, &b).slices(), &[]).unwrap();
    assert_eq!(claims.len(), graph.weights.len());
    assert_eq!(claims[0].name, "model.embed_tokens.weight");
    assert_eq!(claims.last().unwrap().name, "lm_head.weight");
    let json2 = r#"{"block_size":8,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":2,"rms_norm_eps":1e-5,"rope_parameters":{"rope_theta":1e6},"is_causal":false,"use_sliding_window":true,"sliding_window":2048,"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":99,"selector_rank":16,"selector_top_k":4,"target_layer_ids":[1,5]}}"#;
    let cfg2 = read_cfg(json2, &target);
    assert!(!cfg2.causal && cfg2.sliding_window == Some(2048));
    let mut d2 = draft_slices(2);
    for i in 0..2 {
        for kind in ["attention_conv", "mlp_conv"] {
            d2.push(sl(format!("layers.{i}.{kind}.base_kernel"), &[2, 2, 64]));
            d2.push(sl(
                format!("layers.{i}.{kind}.kernel_projection.weight"),
                &[16, 64],
            ));
        }
    }
    d2.push(sl("candidate_selector.hidden_projection.weight", &[16, 64]));
    d2.push(sl("candidate_selector.predecessor_codebook", &[256, 16]));
    d2.push(sl("candidate_selector.successor_codebook", &[256, 16]));
    let g2 = stepper::<Norm>(&cfg2);
    let extra = extra_rules(&cfg2, &d2);
    let (a2, b2) = (Mock(d2), Mock(tgt.clone()));
    let claims2 = names::resolve(&g2, &Overlay::new(&a2, &b2).slices(), &[&extra]).unwrap();
    assert_eq!(claims2.len(), g2.weights.len());
    let json3 = r#"{"block_size":16,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"draft_block_causal":true,"mask_token_id":99,"target_layer_ids":[1,5],"selected_prefix_code_bridge":{"code_size":32,"rank":16,"eps":1e-6},"selected_prefix_last_write_refine":{"head_topk":4}}}"#;
    let cfg3 = read_cfg(json3, &target);
    assert!(cfg3.causal && cfg3.bridge.is_some());
    let d3 = bridge_slices();
    let g3 = stepper::<Norm>(&cfg3);
    let extra3 = extra_rules(&cfg3, &d3);
    let (a3, b3) = (Mock(d3), Mock(tgt));
    let ov3 = Overlay::new(&a3, &b3);
    let claims3 = names::resolve(&g3, &ov3.slices(), &[&extra3]).unwrap();
    assert_eq!(claims3.len(), g3.weights.len());
    assert_eq!(
        ov3.packed_axis("fc.weight", 0, (0, 32)).unwrap(),
        b"fc.weight:0:0:32"
    );
    assert_eq!(
        ov3.packed_axis("lm_head.weight", 0, (64, 64)).unwrap(),
        b"lm_head.weight:0:64:64"
    );
    let json4 = r#"{"architectures":["DSparkDraftModel"],"block_size":8,"draft_vocab_size":256,"hidden_size":64,"intermediate_size":128,"layer_types":["sliding_attention","sliding_attention"],"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":2,"rms_norm_eps":1e-12,"rope_theta":1e6,"sliding_window":32768,"tie_word_embeddings":false,"use_sliding_window":true,"dflash_config":{"confidence_head_with_markov":true,"enable_confidence_head":true,"markov_head_type":"vanilla","markov_rank":32,"mask_token_id":4,"projector_type":"dspark","target_layer_ids":[1,5]}}"#;
    let cfg4 = read_cfg(json4, &target);
    assert!(cfg4.sample_from_anchor && cfg4.draft_len() == 8 && cfg4.causal);
    assert_eq!(cfg4.tap_layers(), vec![2, 6]);
    assert_eq!(cfg4.sliding_window, Some(32768));
    let mut d4 = draft_slices(2);
    d4.push(sl("markov_head.markov_w1.weight", &[256, 32]));
    d4.push(sl("markov_head.markov_w2.weight", &[256, 32]));
    d4.push(sl("confidence_head.proj.weight", &[1, 96]));
    d4.push(sl("confidence_head.proj.bias", &[1]));
    let ergo_tgt = vec![
        slf("tok_embeddings.weight", [256, 64], Stored::F32),
        slf("output.weight", [256, 64], Stored::F32),
    ];
    let g4 = stepper::<Norm>(&cfg4);
    let (a4, b4) = (Mock(d4.clone()), Mock(ergo_tgt));
    let ov4 = Overlay::new(&a4, &b4);
    let mut rules4 = extra_rules(&cfg4, &d4);
    rules4.extend(shared_rules(&ov4.slices()));
    let claims4 = names::resolve(&g4, &ov4.slices(), &[&rules4]).unwrap();
    assert_eq!(claims4.len(), g4.weights.len());
    assert_eq!(claims4[0].name, "tok_embeddings.weight");
    assert_eq!(shared_rules(&[sl("model.word_embeddings.weight", &[256, 64])]), vec![("embed".into(), "model.word_embeddings".into())]);
    let dp4 = |h| draft_pins(&g4, &ov4, 2, &[&rules4], DraftQuant::MxFp8, h);
    let (pins4, q4_p) = (dp4(None).unwrap(), dp4(Some("q4_0")).unwrap());
    assert!(dp4(Some("int4_g32")).is_err() && pin_form(&g4, &q4_p, "head") == Some("q4_0"));
    let m = "markov_head.markov_w1 markov_head.markov_w2 confidence_head.proj confidence_head.bias";
    for dot in m.split(' ') {
        let pair = (pin_form(&g4, &pins4, dot), pin_form(&g4, &q4_p, dot));
        assert_eq!(pair, (Some("bf16"), Some("bf16")), "{dot}");
    }
    let bad_j = r#"{"block_size":8,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":1,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"markov_head_type":"rnn","markov_rank":16,"mask_token_id":4,"target_layer_ids":[1]}}"#;
    let bad = Offered::parse("bad.json", bad_j).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&bad));
    let _ = Config::read(&mut keys, &target, 1, 64);
    assert!(keys.finish().is_err());
}
fn mxfp8_slices() -> (Vec<Slice>, Vec<Slice>) {
    let mut draft = vec![
        sl("fc.weight", &[512, 1024]),
        sl("hidden_norm.weight", &[512]),
        sl("norm.weight", &[512]),
        sl("candidate_selector.hidden_projection.weight", &[16, 512]),
        sl("candidate_selector.predecessor_codebook", &[64, 16]),
        sl("candidate_selector.successor_codebook", &[64, 16]),
    ];
    for (sh, stems) in [
        (&[512usize][..], "input_layernorm post_attention_layernorm"),
        (&[128], "self_attn.q_norm self_attn.k_norm"),
        (&[512, 512], "self_attn.q_proj self_attn.o_proj"),
        (&[256, 512], "self_attn.k_proj self_attn.v_proj"),
        (&[1024, 512], "mlp.gate_proj mlp.up_proj"),
        (&[512, 1024], "mlp.down_proj"),
        (&[32, 512], "attention_conv.kernel_projection"),
        (&[32, 512], "mlp_conv.kernel_projection"),
    ] {
        draft.extend(
            stems
                .split(' ')
                .map(|s| sl(format!("layers.0.{s}.weight"), sh)),
        );
    }
    for s in ["attention_conv", "mlp_conv"] {
        draft.push(sl(format!("layers.0.{s}.base_kernel"), &[2, 2, 512]));
    }
    let tgt = vec![
        sl("model.embed_tokens.weight", &[64, 512]),
        sl("lm_head.weight", &[64, 512]),
    ];
    (draft, tgt)
}
fn check_mxfp8_quant() {
    let json = r#"{"block_size":8,"hidden_size":512,"intermediate_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"num_hidden_layers":1,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"block_size":8,"conv_group_size":64,"conv_kernel_size":2,"mask_token_id":0,"selector_rank":16,"selector_top_k":4,"target_layer_ids":[1,5]}}"#;
    let cfg = read_cfg(json, &target(64, 512));
    let (draft, tgt) = mxfp8_slices();
    let g = stepper::<Norm>(&cfg);
    let extra = extra_rules(&cfg, &draft);
    let (a, b) = (Mock(draft), Mock(tgt));
    let ov = Overlay::new(&a, &b);
    let h = |o: &dyn Offer, q, d| draft_pins(&g, o, 1, &[&extra], q, d);
    let pins = h(&ov, DraftQuant::MxFp8, None).unwrap();
    let layer_mx = "layers.0.q layers.0.k layers.0.v layers.0.o layers.0.mlp.gate layers.0.mlp.up layers.0.mlp.down layers.0.attention_conv.kernel_projection layers.0.mlp_conv.kernel_projection";
    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        let want = match dot.as_str() {
            "head" => "int4_g32",
            s if layer_mx.split(' ').any(|x| x == s) => "mxfp8",
            _ => "bf16",
        };
        assert_eq!(pins.form(&w.path).name(), want, "weight {dot}");
    }
    let bf = h(&ov, DraftQuant::Bf16, None).unwrap();
    assert!(g.weights.iter().all(|w| bf.form(&w.path).name() == "bf16"));
    for (q, fc, l0) in [
        (DraftQuant::MxFp8All, "mxfp8", "mxfp8"),
        (DraftQuant::Int4, "bf16", "int4_g32"),
        (DraftQuant::Int4All, "int4_g32", "int4_g32"),
    ] {
        let got = h(&ov, q, None).unwrap();
        let pf = |n| pin_form(&g, &got, n);
        let got5 = [pf("fc"), pf("candidate_selector.hidden_projection"), pf("layers.0.q"), pf("layers.0.attention_conv.kernel_projection"), pf("candidate_selector.predecessor_codebook")];
        assert_eq!(got5, [Some(fc), Some(fc), Some(l0), Some(l0), Some("bf16")]);
    }
    use DraftQuant::{Bf16, MxFp8};
    let (d2, mut t2) = mxfp8_slices();
    for (q, src, ask, want, l0) in [
        (MxFp8, "bf16", Some("native"), Some("bf16"), "mxfp8"),
        (Bf16, "bf16", Some("int4_g32"), Some("int4_g32"), "bf16"),
        (MxFp8, "bf16", Some("mxfp8"), Some("mxfp8"), "mxfp8"),
        (MxFp8, "bf16", Some("ec_mxfp8"), Some("ec_mxfp8"), "mxfp8"),
        (MxFp8, "bf16", Some("bogus"), None, "mxfp8"),
        (MxFp8, "bf16", Some("int4"), None, "mxfp8"),
        (MxFp8, "fp8_g128", None, Some("int4_g32"), "mxfp8"),
        (MxFp8, "fp8_g128", Some("native"), Some("fp8_g128"), "mxfp8"),
        (MxFp8, "mxfp8", Some("int4_g32"), None, "mxfp8"),
        (MxFp8, "mxfp8", Some("native"), Some("mxfp8"), "mxfp8"),
        (MxFp8, "mxfp8", Some("mxfp8"), Some("mxfp8"), "mxfp8"),
        (MxFp8, "mxfp8", Some("ec_mxfp8"), Some("ec_mxfp8"), "mxfp8"),
    ] {
        t2[1].stored = Stored::Form(tessera_engine::form::named(src).unwrap());
        let (a2, b2) = (Mock(d2.clone()), Mock(t2.clone()));
        let got = h(&Overlay::new(&a2, &b2), q, ask).ok();
        assert_eq!(got.as_ref().and_then(|p| pin_form(&g, p, "head")), want);
        assert!(got.is_none_or(|p| pin_form(&g, &p, "layers.0.q") == Some(l0)));
    }
}
#[test]
fn mxfp8_quant() {
    check_mxfp8_quant();
}
fn rotated_slices() -> Vec<Slice> {
    let k3 = Stored::Form(form_for(3, Codebook::Pmcgx).unwrap());
    let k2 = Stored::Form(form_for(2, Codebook::Pmcgx).unwrap());
    let i4 = Stored::Form(&INT4_G32);
    let i2 = Stored::Form(&INT2_G32);
    let bf = Stored::BF16;
    let (akp, chp) = (
        "layers.0.attention_conv.kernel_projection.weight",
        "candidate_selector.hidden_projection.weight",
    );
    let mut out: Vec<Slice> = [
        ("hidden_norm.weight", &[512usize][..], bf),
        ("norm.weight", &[512], bf),
        ("layers.0.input_layernorm.weight", &[512], bf),
        ("layers.0.post_attention_layernorm.weight", &[512], bf),
        ("layers.0.self_attn.q_norm.weight", &[128], bf),
        ("layers.0.self_attn.k_norm.weight", &[128], bf),
        ("layers.0.attention_conv.base_kernel", &[2, 2, 512], bf),
        (akp, &[32, 512], bf),
        ("layers.0.mlp_conv.base_kernel", &[2, 2, 512], bf),
        ("layers.0.mlp_conv.kernel_projection.weight", &[32, 512], bf),
        ("tiered_head.proj.weight", &[256, 512], bf),
        ("tiered_head.hi.weight", &[256, 128], i4),
        ("tiered_head.lo.weight", &[256, 128], i2),
        (chp, &[64, 512], bf),
        ("candidate_selector.pred_u.weight", &[256, 32], i4),
        ("candidate_selector.pred_v.weight", &[64, 32], bf),
        ("candidate_selector.succ_u.weight", &[256, 32], i4),
        ("candidate_selector.succ_v.weight", &[64, 32], bf),
    ]
    .into_iter()
    .map(|(n, s, st)| slf(n, s, st))
    .collect();
    for (stem, shape, st) in [
        ("fc", &[512usize, 1024][..], k3),
        ("layers.0.self_attn.q_proj", &[512, 512], k3),
        ("layers.0.self_attn.k_proj", &[256, 512], k3),
        ("layers.0.self_attn.v_proj", &[256, 512], k3),
        ("layers.0.self_attn.o_proj", &[512, 512], k3),
        ("layers.0.mlp.gate_proj", &[1024, 512], k2),
        ("layers.0.mlp.up_proj", &[1024, 512], k2),
        ("layers.0.mlp.down_proj", &[512, 1024], k3),
    ] {
        out.push(slf(format!("{stem}.codes"), shape, st));
        out.push(slf(format!("{stem}.suh"), [shape[1]], Stored::F16));
        out.push(slf(format!("{stem}.svh"), [shape[0]], Stored::F16));
    }
    out
}
fn check_rotated_pins(cfg: &Config) {
    let draft = rotated_slices();
    let tgt = vec![
        sl("model.embed_tokens.weight", &[256, 512]),
        sl("lm_head.weight", &[256, 512]),
    ];
    let g = stepper_rotated::<Norm>(cfg);
    let extra = extra_rules(cfg, &draft);
    let (a, b) = (Mock(draft), Mock(tgt));
    let ov = Overlay::new(&a, &b);
    let dp = |h| draft_pins(&g, &ov, cfg.stack.layers, &[&extra], DraftQuant::MxFp8, h);
    let pins = dp(None).unwrap();
    assert!(dp(Some("native")).is_ok() && dp(Some("int4_g32")).is_err());
    let f = |dot: &str| pin_form(&g, &pins, dot);
    assert_eq!(f("head"), None);
    for (dot, want) in [
        ("tiered_head.hi", "int4_g32"),
        ("tiered_head.lo", "int2_g32"),
        ("candidate_selector.pred_u", "int4_g32"),
        ("candidate_selector.succ_u", "int4_g32"),
        ("fc.w", "trellis_k3_pmcgx"),
        ("layers.0.mlp.gate.w", "trellis_k2_pmcgx"),
        ("layers.0.mlp.down.w", "trellis_k3_pmcgx"),
    ] {
        assert_eq!(f(dot), Some(want), "weight {dot}");
    }
}
#[test]
fn rotated_pins() {
    let target = target(256, 512);
    let json = r#"{"block_size":8,"hidden_size":512,"intermediate_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"num_hidden_layers":1,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"block_size":8,"conv_group_size":64,"conv_kernel_size":2,"mask_token_id":0,"selector_rank":64,"selector_top_k":4,"selector_svd_rank":32,"shared_tap_gauge":true,"tiered_head":{"hi_dim":128,"lo_dim":128},"target_layer_ids":[1,5]}}"#;
    let cfg = read_cfg(json, &target);
    assert!(cfg.shared_tap_gauge && cfg.tap_layers() == vec![1002, 1006]);
    check_rotated_pins(&cfg);
}

#[test]
fn sliding_context_cap() {
    assert_eq!(crate::dflash::draft_context(1_048_576, Some(2048)), 65_536);
    assert_eq!(crate::dflash::draft_context(4096, Some(2048)), 4096);
    assert_eq!(crate::dflash::draft_context(1_048_576, None), 1_048_576);
}

#[test]
fn melded_offer_and_rules() {
    let dir = tessera_testkit::Scratch::new("melded");
    let path = dir.join("dflash2-melded.safetensors");
    let mut st = St::default();
    st.meta(serde_json::json!({
        "format": "gr8-ink2-dflash2-melded-v1",
        "target_layer_ids": "[1,5,8]",
        "valid_vocab": "200"
    }));
    for (name, r, c) in [
        ("fc.weight", 64, 192),
        ("candidate_selector.hidden_projection.weight", 32, 64),
        ("candidate_selector.predecessor_codebook", 200, 32),
        ("candidate_selector.successor_codebook", 200, 32),
        ("layers.0.self_attn.q_proj.weight", 64, 64),
        ("layers.0.self_attn.k_proj.weight", 32, 64),
        ("layers.0.self_attn.v_proj.weight", 32, 64),
        ("layers.0.self_attn.o_proj.weight", 64, 64),
        ("layers.0.mlp.gate_proj.weight", 128, 64),
        ("layers.0.mlp.up_proj.weight", 128, 64),
        ("layers.0.mlp.down_proj.weight", 64, 128),
        ("layers.0.attention_conv.kernel_projection.weight", 16, 64),
        ("layers.0.mlp_conv.kernel_projection.weight", 16, 64),
    ] {
        let qs: Vec<u8> = (0..r * (c / 2))
            .map(|i| ((i & 0x0F) | (((i * 3) & 0x0F) << 4)) as u8)
            .collect();
        let sc: Vec<u8> = (0..r * (c / 32))
            .flat_map(|i| F16::from(0.125f32 * ((i % 4) + 1) as f32).0.to_le_bytes())
            .collect();
        st.raw(&format!("{name}.qs"), "U8", &[r, c / 2], &qs);
        st.raw(&format!("{name}.sc"), "F16", &[r, c / 32], &sc);
    }
    for (name, shape) in [
        ("hidden_norm.weight", &[64usize][..]),
        ("norm.weight", &[64]),
        ("layers.0.input_layernorm.weight", &[64]),
        ("layers.0.post_attention_layernorm.weight", &[64]),
        ("layers.0.self_attn.q_norm.weight", &[16]),
        ("layers.0.self_attn.k_norm.weight", &[16]),
        ("layers.0.attention_conv.base_kernel", &[2, 2, 64]),
        ("layers.0.mlp_conv.base_kernel", &[2, 2, 64]),
    ] {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| 0.5f32 + i as f32 * 0.01).collect();
        st.f32(name, shape, &vals);
    }
    st.write(&path);

    let f_direct = open_melded(&path).unwrap().expect("direct");
    let f_dir = open_melded(&dir).unwrap().expect("dir");
    let target = target(256, 64);
    let json = melded_config_json(&f_direct, &target, true).unwrap();
    let melded = MeldedOffer::new(f_dir).unwrap();
    let ms = melded.slices();
    let fc_full = melded.packed("fc.weight").unwrap();
    let f1 = melded.packed_axis("fc.weight", 0, (4, 8)).unwrap();
    let f2 = melded.packed_axis("fc.weight", 1, (32, 64)).unwrap();
    assert_eq!(f1, fc_full[4 * 108..12 * 108]);
    assert_eq!(&f2[0..36], &fc_full[18..54]);
    assert!(melded.raw_span("fc.weight").unwrap().is_none());
    assert_eq!(melded.raw_span("norm.weight").unwrap().unwrap().shape, [64]);

    let tgt = Mock(vec![
        sl("model.llm.embed.weight", &[256, 64]),
        sl("model.llm.embed_norm.weight", &[64]),
        sl("model.llm.norm.weight", &[64]),
        sl("model.llm.unembed.weight", &[256, 64]),
        sl("model.visual.backbone.embeddings.class_embedding", &[64]),
    ]);
    let ov = Overlay::new(&melded, &tgt);
    let ovs = ov.slices();
    let no_v = |s: &Slice| s.name == "model.llm.norm.weight" || s.name.contains("visual");
    assert!(!ovs.iter().any(no_v));

    let offered = Offered::value("melded", json);
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let cfg = Config::read(&mut keys, &target, 1, 64);
    keys.finish().unwrap();
    assert!(cfg.embed_norm && cfg.softcap_after_correction && cfg.valid_vocab == Some(200));
    assert_eq!(cfg.tap_layers(), vec![2, 6, 9]);
    let g = stepper::<Norm>(&cfg);
    let mut rules = extra_rules(&cfg, &ms);
    rules.extend(shared_rules(&ovs));
    let pins = draft_pins(&g, &ov, cfg.stack.layers, &[&rules], cfg.quant, None).unwrap();
    let form = |dot: &str| pin_form(&g, &pins, dot);
    for (dot, want) in [
        ("embed", "bf16"),
        ("embed_norm", "bf16"),
        ("head", "q4_0"),
        ("fc", "int4_g32"),
        ("layers.0.q", "int4_g32"),
        ("candidate_selector.predecessor_codebook", "bf16"),
    ] {
        assert_eq!(form(dot), Some(want), "{dot}");
    }
}

#[test]
fn melded_bad_conv() {
    let dir = tessera_testkit::Scratch::new("melded-zero");
    let path = dir.join("drafter/dflash2-melded.safetensors");
    let mut st = St::default();
    st.meta(serde_json::json!({ "format": "gr8-ink2-dflash2-melded-v1" }));
    for (n, sh) in [
        ("norm.weight", &[4usize][..]),
        ("layers.0.input_layernorm.weight", &[4]),
        ("layers.0.self_attn.q_norm.weight", &[2]),
        ("layers.0.self_attn.q_proj.weight", &[4, 1]),
        ("layers.0.self_attn.k_proj.weight", &[2, 1]),
        ("layers.0.mlp.gate_proj.weight", &[2, 1]),
        ("layers.0.attention_conv.base_kernel", &[1, 2, 1]),
        ("layers.0.attention_conv.kernel_projection.weight", &[1, 1]),
    ] {
        st.zeros(n, "F32", sh);
    }
    st.write(&path);
    assert!(open_melded(&dir).unwrap().is_some());
    let file = open_melded(&path).unwrap().unwrap();
    let err = melded_config_json(&file, &target(8, 4), false).unwrap_err();
    assert!(err.to_string().contains("attention_conv"), "got: {err}");
}

#[test]
fn kfly_baked_dir() {
    let d = tessera_testkit::Scratch::new("baked");
    let (m, b) = (d.join("m"), d.join("m/drafter"));
    assert!(crate::dflash::resolve_baked_dir(&m, &m) == m);
    assert!(crate::dflash::resolve_baked_dir(&m, &d) == *d);
    for rel in ["dense/exlr8-vocab.safetensors", "config.json"] {
        let p = b.join(rel);
        let _ = std::fs::remove_dir_all(&b);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "{}").unwrap();
        assert_eq!(crate::dflash::resolve_baked_dir(&m, &m), b);
    }
    let ext = d.join("ext/drafter");
    std::fs::create_dir_all(&ext).unwrap();
    std::fs::write(ext.join("config.json"), "{}").unwrap();
    assert_eq!(crate::dflash::resolve_baked_dir(&m, &d.join("ext")), ext);
}

#[test]
fn qwen4_mixes() {
    let d = tessera_testkit::Scratch::new("mixes");
    let mixes = |text: &str| {
        std::fs::write(d.join("config.json"), text).unwrap();
        crate::dflash::target_mixes(&d, &Default::default()).unwrap()
    };
    let q4 = r#"{"model_type":"qwen4_exp","vocab_size":32,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,"num_experts":2,"num_experts_per_tok":1,"hc_count":3,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention"],"partial_rotary_factor":0.5,"rope_theta":10000.0,"rms_norm_eps":1e-6,"eos_token_id":15,"tie_word_embeddings":false}"#;
    assert!(mixes(q4) && mixes(&q4.replace(r#""hc_count":3,"#, r#""hc_count":1,"#)));
    assert!(!mixes(r#"{"hc_count":4}"#));
}

fn check_host_embed() {
    use tessera_bundle_core::{Overrides, offer};
    use tessera_engine::{PleStore, form::BF16_FORM};
    let vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    let (bf, ov) = (BF16_FORM.pack(&vals), Overrides::default());
    let he = crate::dflash_ple::host_embed;
    let cfg = Config::toy(&target(4, 8), 7, 3, 1, 32);
    let tied = Config {
        tied: true,
        ..cfg.clone()
    };
    let dir = tessera_testkit::Scratch::new("dflash-ple-exlr8");
    let hf = r#"{"embed_tokens":"language_model.model.embed_tokens","lm_head":"lm_head"}"#;
    let mut v = St::default();
    v.meta(serde_json::json!({"format": "exlr8-v4", "hf_names": hf}));
    v.raw("embed_tokens.weight", "BF16", &[4, 8], &bf);
    v.zeros("lm_head.weight", "F32", &[4, 8]);
    v.write(&dir.join("dense/exlr8-vocab.safetensors"));
    let t_off = offer(&dir, None).unwrap();
    let d_off = Mock(vec![sl("fc.weight", &[8, 16])]);
    let comb = Overlay::new(&d_off, t_off.as_ref());
    let rules = shared_rules(&comb.slices());
    let mut s0 = PleStore::open(he(&cfg, &ov, &[], &comb, &rules).unwrap().unwrap()).unwrap();
    assert_eq!(
        s0.fill_tokens(&[2], 1).unwrap().floats().unwrap(),
        &vals[16..24]
    );
    let (mut no_h, u) = (Overrides::default(), [("embed".into(), "x".into())]);
    no_h.device_embed();
    assert!(he(&cfg, &no_h, &[], &comb, &rules).unwrap().is_none());
    assert!(he(&cfg, &ov, &u, &comb, &rules).unwrap().is_none());
    assert!(he(&tied, &ov, &[], &comb, &rules).unwrap().is_none());
    let ew = "model.embed_tokens.weight";
    let none = |f: &dyn Offer| {
        let o = Overlay::new(&d_off, f);
        assert!(he(&cfg, &ov, &[], &o, &[]).unwrap().is_none());
    };
    none(&Mock(vec![sl(ew, &[4, 8])]));
    for (tag, k) in [("df-f16", 0), ("df-fp8", 1), ("df-amb", 2)] {
        let (d, mut s) = (tessera_testkit::Scratch::new(tag), St::default());
        if k == 0 {
            s.zeros(ew, "F16", &[4, 8]);
        } else if k == 1 {
            let pk = "model.embed_tokens.weight_packed";
            let sc = "model.embed_tokens.weight_scale";
            s.raw(ew, "BF16", &[4, 8], &bf);
            s.raw(pk, "F8_E4M3", &[4, 8], &[0; 32]);
            s.f32(sc, &[4, 1], &[1.0; 4]);
        } else {
            s.f32("model.embed_tokens", &[4, 8], &vals);
            s.raw(ew, "BF16", &[4, 8], &bf);
        }
        s.write(&d.join("m.safetensors"));
        none(offer(&d, None).unwrap().as_ref());
    }
    let ddir = tessera_testkit::Scratch::new("dflash-ple-own");
    let own_v: Vec<f32> = (0..32).map(|i| 10.0 + i as f32 * 0.25).collect();
    let (mp, tmp) = (ddir.join("m.safetensors"), ddir.join("tmp.safetensors"));
    St::default()
        .f32("embed_tokens.weight", &[4, 8], &own_v)
        .write(&mp);
    let own_off = offer(&ddir, None).unwrap();
    let oc = Overlay::new(own_off.as_ref(), t_off.as_ref());
    let mut own_s = PleStore::open(he(&cfg, &ov, &[], &oc, &[]).unwrap().unwrap()).unwrap();
    // Atomic rename keeps pinned inode reading own_v.
    std::fs::write(&tmp, vec![0xFFu8; 512]).unwrap();
    std::fs::rename(&tmp, &mp).unwrap();
    assert_eq!(
        own_s.fill_tokens(&[1], 1).unwrap().floats().unwrap(),
        &own_v[8..16]
    );
}

#[test]
fn host_embed_resolution() {
    check_host_embed();
}
#[test]
fn overlay_scales() {
    let (e, em, lm) = ("early_read_weights", "embed", "lm_head");
    let v = format!("{e}.0");
    let ps = [("q", 0.25), (&v, 0.9)];
    let p = SO::named(vec![sl(e, &[2, 4, 8]), sl("q", &[8, 8])], &ps);
    let fs = [(em, 0.5), (lm, 0.8), (&v, 0.9)];
    let f = SO::named(vec![sl(em, &[8, 4]), sl(lm, &[8, 4])], &fs);
    let o = Overlay::with_d2t(&p, &f, Some(&[0, 2, 4, 6]));
    let g = |n: &str| o.input_scale(n);
    assert_eq!([g(&v), g("q"), g("missing")], [None, Some(0.25), None]);
    assert_eq!([g(em), g(lm)], [Some(0.5), None]);
}
