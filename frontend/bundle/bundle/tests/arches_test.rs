use tessera_bundle::names::rules;
use tessera_bundle_core::{AUDIO_LOADERS, VISION_LOADERS};
use tessera_chat::{DIALECTS, FORMATS, RENDERERS};
use tessera_engine::registries::find;

/// Every family name, grouped by registering crate.
const DENSE: &str = "qwen2 qwen3 qwen3_moe llama granite granitemoe gemma4 qwen35 qwen3_asr qwen4_exp drama3 muse_glimmer";
const MOE: &str = "mla kimi_k31 mistral5 ernie55 glm53f hy4 inkling2 ergo ds41";
const FACADE: &str = "eg2 flux2 flux3 minimax_h3 minimax_h3_audio minimax_h3_vae nemotron3_diarization nemotron_asr_stream nemotron_parse qwen3_vl qwen_image qwen_image_vae silero_vad vae";
const TOWERS: [&str; 6] = [
    "ds41",
    "qwen35",
    "glm53",
    "hy4",
    "inkling2",
    "nemotron_parse",
];

#[test]
fn families_register() {
    let known = tessera_bundle::architectures();
    for name in [DENSE, MOE, FACADE]
        .into_iter()
        .flat_map(str::split_whitespace)
    {
        assert!(known.iter().any(|k| k.name == name), "{name}");
    }
    for kind in TOWERS {
        assert!(find(&VISION_LOADERS, kind).is_some(), "{kind}");
    }
    let mut audio: Vec<_> = AUDIO_LOADERS.iter().map(|l| l.keys[0]).collect();
    audio.sort_unstable();
    assert_eq!(audio, ["nemotron_transcribe", "qwen3_asr"]);
    let img_in = tessera_overlay::mapped_targets("lora_unet_img_in");
    assert_eq!(img_in[0].0, "x_embedder.weight");
    assert!(rules(include_str!("../names/qwen3_vl.json")).unwrap().len() >= 40);
    let renderers: Vec<_> = RENDERERS.iter().map(|r| r.keys[0]).collect();
    assert!(RENDERERS.iter().all(|r| r.keys[0] == r.name()));
    assert_eq!(renderers, ["kimi_k3", "mistral5"]);
    let mut formats: Vec<_> = FORMATS.iter().map(|f| f.name).collect();
    formats.sort_unstable();
    let want: Vec<_> =
        "deepseek deepseek_v41 gemma4 glm53 granite hy4 inkling2 kimi_k31 mistral5 muse_glimmer qwen3 qwen35 smollm2"
            .split_whitespace()
            .collect();
    assert_eq!(formats, want);
    let mut dialects: Vec<_> = DIALECTS.iter().map(|d| d.name).collect();
    dialects.sort_unstable();
    assert_eq!(dialects, ["glm53", "hy4", "qwen4"]);
}

#[test]
fn mistral5_mtp_diag() {
    let dir = tessera_testkit::Scratch::new("mistral5-params-mtp");
    let json = r#"{"dim":256,"vocab_size":64,"n_heads":4,"n_kv_heads":1,"head_dim":64,"hidden_dim":512,"hybrid_layer_pattern":"M-M*EME","gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":16,"v_head_dim":8},"dsa":{"n_heads":4,"head_dim":32,"topk":4},"moe":{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":256,"expert_latent_dim":128},"residual":{"wide_residual":{"num_residuals":3}},"mtp":{"n_layers":1,"shortcut_moe":true,"dsa":{"n_heads":4,"head_dim":32,"topk":4}}}"#;
    std::fs::write(dir.join("params.json"), json).unwrap();
    tessera_bundle_core::testing::St::default()
        .zeros("tok_embeddings.weight", "F32", &[64, 256])
        .write(&dir.join("consolidated.safetensors"));
    let ov = tessera_bundle_core::Overrides::default();
    assert!(!tessera_bundle::hy4_dfly::is_dfly(&dir, &ov, None).unwrap());
    assert!(!tessera_bundle::ds41_dspark::is_dspark(&dir, &ov, None).unwrap());
    let err = tessera_bundle::mtp::load(
        &dir,
        ([1, 16], tessera_engine::Steps::Plain),
        &[],
        &ov,
        None,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("Mistral 5 MTP") && err.contains("mtp_linear.weight"));
}
