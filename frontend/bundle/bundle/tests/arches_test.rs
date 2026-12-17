use tessera_bundle::names::rules;
use tessera_bundle_core::{AUDIO_LOADERS, VISION_LOADERS};
use tessera_chat::{DIALECTS, FORMATS, RENDERERS};
use tessera_engine::registries::find;

/// Every family name, grouped by registering crate.
const DENSE: [&str; 11] = [
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "llama",
    "granite",
    "granitemoe",
    "gemma4",
    "qwen35",
    "qwen3_asr",
    "qwen4_exp",
    "drama3",
];
const MOE: [&str; 7] = [
    "mla", "kimi_k31", "ernie55", "glm53f", "hy4", "inkling2", "ergo",
];
const FACADE: [&str; 14] = [
    "eg2",
    "flux2",
    "flux3",
    "minimax_h3",
    "minimax_h3_audio",
    "minimax_h3_vae",
    "nemotron3_diarization",
    "nemotron_asr_stream",
    "nemotron_parse",
    "qwen3_vl",
    "qwen_image",
    "qwen_image_vae",
    "silero_vad",
    "vae",
];
const TOWERS: [&str; 5] = ["qwen35", "glm53", "hy4", "inkling2", "nemotron_parse"];

#[test]
fn families_register() {
    let known = tessera_bundle::architectures();
    for name in DENSE.iter().chain(&MOE).chain(&FACADE) {
        assert!(known.iter().any(|k| k.name == *name), "{name}");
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
    let renderers: Vec<_> = RENDERERS.iter().map(|r| r.name()).collect();
    assert_eq!(renderers, ["kimi_k3"]);
    let mut formats: Vec<_> = FORMATS.iter().map(|f| f.name).collect();
    formats.sort_unstable();
    let want = [
        "deepseek", "gemma4", "glm53", "granite", "hy4", "inkling2", "kimi_k31", "qwen3", "qwen35",
        "smollm2",
    ];
    assert_eq!(formats, want);
    let mut dialects: Vec<_> = DIALECTS.iter().map(|d| d.name).collect();
    dialects.sort_unstable();
    assert_eq!(dialects, ["glm53", "hy4", "qwen4"]);
}
