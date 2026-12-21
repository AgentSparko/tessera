//! Qwen3-TTS 12Hz checkpoint rules and Dual-AR runner.

tessera_automod::dir!("src/family/qwen3_tts", private);

pub use prompt::{PromptInputs, VoicePrompt};
pub use runner::{Qwen3TtsMeta, Qwen3TtsRunner};
pub use sample::Q3Sampling;

use std::error::Error;
use tessera_bundle_core::arch::{parse_keys, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_engine::qwen3_tts::{CodePredictorConfig, Config};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const LAYER_MAP: &str = "\
    ln1=input_layernorm ln2=post_attention_layernorm \
    q=self_attn.q_proj k=self_attn.k_proj v=self_attn.v_proj o=self_attn.o_proj \
    q_norm=self_attn.q_norm k_norm=self_attn.k_norm \
    mlp.gate=mlp.gate_proj mlp.up=mlp.up_proj mlp.down=mlp.down_proj";

/// Parses Qwen3-TTS `config.json` with `[max_seqs, max_context]` bounds.
pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Weight-mapping rules for the 28-layer Qwen3-TTS Talker backbone.
pub(crate) fn talker_rules(layers: u64) -> Vec<Rule> {
    let mut rules = vec![
        ("norm".into(), "talker.model.norm".into()),
        ("head".into(), "talker.codec_head".into()),
    ];
    for i in 0..layers {
        push_rules(
            &mut rules,
            &format!("layers.{i}"),
            &format!("talker.model.layers.{i}"),
            LAYER_MAP,
        );
    }
    rules
}

/// Weight-mapping rules for the 5-layer Qwen3-TTS Code Predictor.
pub(crate) fn code_predictor_rules(cfg: &CodePredictorConfig) -> Vec<Rule> {
    let mut rules = vec![("norm".into(), "talker.code_predictor.model.norm".into())];
    for g in 0..cfg.groups {
        rules.push((
            format!("lm_heads.{g}"),
            format!("talker.code_predictor.lm_head.{g}"),
        ));
    }
    for g in 0..cfg.groups.saturating_sub(1) {
        rules.push((
            format!("cp_embs.{g}"),
            format!("talker.code_predictor.model.codec_embedding.{g}"),
        ));
    }
    if cfg.needs_proj() {
        rules.push((
            "proj.weight".into(),
            "talker.code_predictor.small_to_mtp_projection".into(),
        ));
        rules.push((
            "proj.bias".into(),
            "talker.code_predictor.small_to_mtp_projection.bias".into(),
        ));
    }
    for i in 0..cfg.layers {
        push_rules(
            &mut rules,
            &format!("layers.{i}"),
            &format!("talker.code_predictor.model.layers.{i}"),
            LAYER_MAP,
        );
    }
    rules
}
