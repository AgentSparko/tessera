use super::ds41::{
    Ds41Offer, is_ds41_1214_segment, mlp_shared_layers, parse_config, resolve_guard, rules_with,
};
use super::ds41_vision::vision_rules;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use tessera_bundle_core::arch::{parse_keys, spot};
use tessera_bundle_core::names::{has_rotated_experts, resolve};
use tessera_bundle_core::testing::{FloatOffer, ScaledOffer, slice};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ds41::vision::{VisionConfig, vision_program};
use tessera_engine::ds41::{Config, Moe, RotatedMoe, stepper};
use tessera_engine::{Linear, PathSeg, PleConfig, PleRowFormat, PleShard, PleStore, PleTable, Row};

const SAMPLE_CFG: &str = concat!(
    r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","image_token_id":129264,"#,
    r#""text_config":{"vocab_size":129280,"hidden_size":5120,"moe_intermediate_size":2304,"#,
    r#""num_hidden_layers":40,"num_attention_heads":64,"head_dim":512,"qk_rope_head_dim":64,"#,
    r#""q_lora_rank":1280,"o_lora_rank":1024,"o_groups":8,"swiglu_limit":10.0,"rms_norm_eps":1e-20,"#,
    r#""rope_theta":10000,"compress_rope_theta":160000,"rope_scaling":{"rope_type":"yarn","factor":16,"#,
    r#""beta_fast":32,"beta_slow":1,"original_max_position_embeddings":65536},"n_routed_experts":384,"#,
    r#""n_shared_experts":1,"num_experts_per_tok":6,"norm_topk_prob":true,"routed_scaling_factor":1.5,"#,
    r#""sliding_window":128,"compress_ratios":[0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,"#,
    r#"1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],"kv_source_layer_ids":[2,8,14,20],"#,
    r#""index_source_layer_ids":[2,8,14,20,24,28,32,36],"index_n_heads":32,"index_head_dim":128,"#,
    r#""index_topk":512,"candidate_source_layer_id":20,"candidate_topk_blocks":2048,"candidate_block_size":8,"#,
    r#""hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"engram_layer_ids":[1,14],"#,
    r#""engram_num_embeddings":[384006168,384016682],"engram_max_ngram_size":4,"engram_vocab_size":16000000,"#,
    r#""engram_n_heads":8,"engram_head_dim":256,"engram_pad_token_id":2,"engram_compressed_vocab_size":99092},"#,
    r#""vision_config":{"model_type":"deepseek_v41_vision","num_hidden_layers":32,"hidden_size":1024,"#,
    r#""num_attention_heads":16,"intermediate_size":2816,"patch_size":14,"rope_theta":10000,"#,
    r#""downsample_ratio":3,"max_image_tokens":1024,"min_pixels":295936,"max_wh_ratio":null}}"#,
);

fn vis_slices() -> Vec<Slice> {
    let sl = |n: &str, s: &[usize]| Slice {
        name: n.into(),
        shape: s.to_vec(),
        stored: Stored::BF16,
    };
    let mut out = vec![
        sl("vision.patch_embed.proj.weight", &[1024, 588]),
        sl("vision.patch_embed.proj.bias", &[1024]),
        sl("vision.norm.weight", &[1024]),
        sl("aligner.w1.weight", &[5120, 9216]),
        sl("aligner.w1.bias", &[5120]),
        sl("aligner.w2.weight", &[5120, 5120]),
        sl("aligner.w2.bias", &[5120]),
        sl("image_start", &[5120]),
        sl("image_end", &[5120]),
        sl("image_newline", &[5120]),
    ];
    for l in 0..32 {
        for (k, s) in [
            ("norm1.weight", &[1024][..]),
            ("attn.wqkv.weight", &[3072, 1024]),
            ("attn.wqkv.bias", &[3072]),
            ("attn.wo.weight", &[1024, 1024]),
            ("attn.wo.bias", &[1024]),
            ("norm2.weight", &[1024]),
            ("mlp.w1.weight", &[5632, 1024]),
            ("mlp.w2.weight", &[1024, 2816]),
        ] {
            out.push(sl(&format!("vision.blocks.{l}.{k}"), s));
        }
    }
    out
}
#[test]
fn ds41_rules_match() {
    assert_eq!(spot(SAMPLE_CFG).unwrap().name, "ds41");
    let cfg = parse_config(SAMPLE_CFG, [2, 128]).unwrap();
    assert_eq!(cfg.stack.layers, 40);
    assert_eq!(cfg.engram.as_ref().unwrap().layers, vec![1, 14]);
    let sm = Config::ds41_small();
    let mut mm = sm.clone();
    mm.multimodal = true;
    for (c, rot, g) in [
        (&sm, false, stepper::<Moe>(&sm)),
        (&sm, true, stepper::<RotatedMoe>(&sm)),
        (&mm, false, stepper::<Moe>(&mm)),
        (&mm, true, stepper::<RotatedMoe>(&mm)),
    ] {
        let mut exp: Vec<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        let mut got: Vec<String> = rules_with(c, rot, &HashSet::new())
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        exp.sort();
        got.sort();
        assert_eq!(got, exp);
    }
    let sl = |n: &str| Slice {
        name: n.into(),
        shape: vec![1],
        stored: Stored::F32,
    };
    let ex_slices = vec![
        sl("layers.0.mlp.experts.signs_in"),
        sl("layers.0.mlp.shared_experts.gate_proj.weight"),
        sl("layers.1.ffn.shared_experts.w1.weight"),
    ];
    assert!(has_rotated_experts(&ex_slices));
    let mlp_shared = mlp_shared_layers(&ex_slices);
    assert_eq!(mlp_shared, HashSet::from([0]));
    let ex_rules: HashMap<String, String> =
        rules_with(&sm, true, &mlp_shared).into_iter().collect();
    for (k, v) in [
        ("layers.0.ffn.signs_in", "layers.0.mlp.experts.signs_in"),
        ("layers.0.ffn.signs_out", "layers.0.mlp.experts.signs_out"),
        ("layers.0.ffn.gate", "layers.0.mlp.experts.gate"),
        ("layers.0.ffn.gate_su", "layers.0.mlp.experts.gate.su"),
        ("layers.0.ffn.gate_sv", "layers.0.mlp.experts.gate.sv"),
        ("layers.0.ffn.up", "layers.0.mlp.experts.up"),
        ("layers.0.ffn.up_su", "layers.0.mlp.experts.up.su"),
        ("layers.0.ffn.up_sv", "layers.0.mlp.experts.up.sv"),
        ("layers.0.ffn.down", "layers.0.mlp.experts.down"),
        ("layers.0.ffn.down_su", "layers.0.mlp.experts.down.su"),
        ("layers.0.ffn.down_sv", "layers.0.mlp.experts.down.sv"),
        (
            "layers.0.ffn.shared.gate",
            "layers.0.mlp.shared_experts.gate_proj",
        ),
        (
            "layers.0.ffn.shared.up",
            "layers.0.mlp.shared_experts.up_proj",
        ),
        (
            "layers.0.ffn.shared.down",
            "layers.0.mlp.shared_experts.down_proj",
        ),
        ("layers.1.ffn.shared.gate", "layers.1.ffn.shared_experts.w1"),
        ("layers.1.ffn.shared.up", "layers.1.ffn.shared_experts.w3"),
        ("layers.1.ffn.shared.down", "layers.1.ffn.shared_experts.w2"),
    ] {
        assert_eq!(ex_rules.get(k).map(String::as_str), Some(v), "key={k}");
    }
    let mock = FloatOffer {
        slices: vec![],
        floats: HashMap::new(),
    };
    let offer = Ds41Offer::with_rope(Box::new(mock), &sm);
    assert_eq!(offer.floats("__ds41.yarn_cos").unwrap().len(), 64);
    assert_eq!(
        offer
            .packed_rows("__ds41.yarn_cos_r2", (1, 1))
            .unwrap()
            .len(),
        16
    );
}
#[test]
fn ds41_vision_check() {
    let vcfg = parse_keys(SAMPLE_CFG, |k| VisionConfig::read(k, 0))
        .unwrap()
        .unwrap();
    assert!(
        tessera_engine::registries::find(&tessera_bundle_core::VISION_LOADERS, "ds41").is_some()
    );
    assert_eq!(vcfg, VisionConfig::ds41_flash(1024));
    let g_rel = vision_program::<Linear>(&vcfg);
    let claims = resolve(&g_rel, &vis_slices(), &[&vision_rules(32)]).unwrap();
    assert_eq!(
        (claims.len(), claims[0].name.as_str()),
        (263, "vision.patch_embed.proj.weight")
    );
}
#[test]
fn engram_dead_token() {
    let dir = tessera_testkit::Scratch::new("ds41-dead-ple");
    let path = dir.join("ple.bin");
    let data: Vec<u8> = (0..31usize)
        .flat_map(|r| (r as f32).to_le_bytes())
        .collect();
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&data)
        .unwrap();
    let mut map: Vec<i32> = (0..16).collect();
    map[9] = -1;
    let tbl = PleTable {
        shards: vec![PleShard::new(path, 0, 31)],
        format: PleRowFormat::F32,
        multipliers: vec![3, 5, 7],
        offsets: vec![0, 0],
        vocab_sizes: vec![31, 31],
        token_map: Some(map),
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    let cfg = PleConfig {
        tables: vec![tbl],
        pad_token: 2,
        stop_at_eos: false,
        row_dim: 1,
        cache_rows: 64,
    };
    let mut store = PleStore::open(cfg).unwrap();
    let rows: Vec<Row> = [4u32, 9, 5, 6, 7]
        .iter()
        .enumerate()
        .map(|(p, &t)| Row {
            slot: 0,
            position: p as u32,
            token: t,
        })
        .collect();
    let got = store.fill(&rows, 5).unwrap().floats().unwrap().to_vec();
    let h = |a: i64, b: i64, c: i64| {
        let m2 = (a * 3) ^ (b * 5);
        [
            m2.rem_euclid(31) as f32,
            (m2 ^ (c * 7)).rem_euclid(31) as f32,
        ]
    };
    let want: Vec<f32> = [h(4, 2, 2), h(2, 2, 2), h(5, 2, 2), h(6, 5, 2), h(7, 6, 5)]
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(got, want);
}
#[test]
fn ds41_guard_check() {
    for yes in [
        "DeepSeek-V4.1-Flash-1214",
        "models--kindlingai--DeepSeek-V4.1-Flash-1214",
        "ds41-1214-calib",
    ] {
        assert!(is_ds41_1214_segment(yes), "{yes}");
    }
    for no in [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4.1-Flash-1017",
        "DeepSeek-V4.1-Flash-12140",
        "DeepSeek-V4.1-Flash-1017-step-1214",
        "DeepSeek-experiment-1214",
        "notds41-1214",
        "run-1214",
        "user1214",
        "1214",
    ] {
        assert!(!is_ds41_1214_segment(no), "{no}");
    }
    let mut cfg = parse_config(SAMPLE_CFG, [2, 128]).unwrap();
    let p1214 = Path::new("/cache/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/abc");
    let plain = Path::new("/models/DeepSeek-V4.1-Flash");
    let rg = |d, o, e| resolve_guard(&cfg, d, o, 0, e);
    assert!(rg(p1214, None, None).unwrap().is_some() && rg(plain, None, None).unwrap().is_none());
    for ok in [
        "org/ds41-1214",
        "https://huggingface.co/kindlingai/DeepSeek-V4.1-Flash-1214?ref=main",
        "https://host/org/ds41-1214/resolve/main/model.safetensors",
    ] {
        assert!(rg(plain, Some(ok), None).unwrap().is_some(), "{ok}");
    }
    for fp in ["/srv/run-1214/model", "/srv/1214/a/b/c/other"] {
        assert!(rg(Path::new(fp), None, None).unwrap().is_none(), "{fp}");
    }
    for fp in [
        "https://host:1214/models/other",
        "/models/other (1214 shards)",
        "/srv/ds41-1214/a/b/c/other",
        "/srv/ds41-1214 (old)/a/b/c/other",
        "/srv/ds41-1214/resolve/main/DeepSeek-V4.1-Flash-1017",
    ] {
        assert!(rg(plain, Some(fp), None).unwrap().is_none(), "{fp}");
    }
    assert!(rg(p1214, None, Some("0")).unwrap().is_none());
    assert!(rg(plain, None, Some("1")).unwrap().is_some());
    assert!(rg(p1214, None, Some("auto")).unwrap().is_some());
    assert!(rg(plain, None, Some("bogus")).is_err());
    let sm = Config::ds41_small();
    assert!(resolve_guard(&sm, plain, None, 0, Some("bogus")).is_err());
    assert!(
        resolve_guard(&sm, p1214, None, 0, Some("1"))
            .unwrap()
            .is_none()
    );

    cfg.non_bos_guard = rg(p1214, None, None).unwrap();
    let g = stepper::<RotatedMoe>(&cfg);
    let mut exp: Vec<_> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
    let mut got: Vec<_> = rules_with(&cfg, true, &HashSet::new())
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    exp.sort();
    got.sort();
    assert_eq!(got, exp);
    let (pc, me) = ("__ds41.plain_cos", "model.embed.weight");
    let sc = [(pc, 0.9), (me, 0.5)];
    let s = ScaledOffer::named(vec![slice(me, [2, 2], Stored::F32)], &sc);
    let offer = Ds41Offer::with_rope(Box::new(s), &cfg);
    let l15 = offer.floats("__ds41.router_guard.15").unwrap();
    assert_eq!(l15.len(), 384);
    assert!(l15[355] < -1e8 && l15[0] == 0.0 && offer.floats("__ds41.router_guard.36").is_err());
    let g = |n: &str| offer.input_scale(n);
    assert_eq!([g(pc), g(me), g("missing")], [None, Some(0.5), None]);
}
