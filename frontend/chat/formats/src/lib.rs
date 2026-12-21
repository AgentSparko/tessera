//! Built-in reply formats and dialects, one per model family.

mod mistral5;
#[cfg(test)]
mod mistral5_test;

tessera_chat::renderer!("mistral5", &mistral5::Mistral5);

tessera_chat::reply_format!("deepseek", 90, include_str!("../deepseek.json"));
tessera_chat::reply_format!("deepseek_v41", 20, include_str!("../deepseek_v41.json"));
tessera_chat::reply_format!("gemma4", 100, include_str!("../gemma4.json"));
tessera_chat::reply_format!("glm53", 30, include_str!("../glm53.json"));
tessera_chat::reply_format!("granite", 110, include_str!("../granite.json"));
tessera_chat::reply_format!("hy4", 40, include_str!("../hy4.json"));
tessera_chat::reply_format!("inkling2", 120, include_str!("../inkling2.json"));
tessera_chat::reply_format!("mistral5", 60, include_str!("../mistral5.json"));
tessera_chat::reply_format!("muse_glimmer", 10, include_str!("../muse_glimmer.json"));
tessera_chat::reply_format!("qwen3", 130, include_str!("../qwen3.json"));
tessera_chat::reply_format!("qwen35", 70, include_str!("../qwen35.json"));
tessera_chat::reply_format!("smollm2", 80, include_str!("../smollm2.json"));

tessera_chat::dialect!("hy4", tag_suffix: Some(":opensource"));
tessera_chat::dialect!(
    "glm53",
    prompt_prefix: Some("[gMASK]<sop>"),
    effort_header: Some("<|system|>Reasoning Effort: "),
);
tessera_chat::dialect!(
    "qwen4",
    data_tokenizers: &["Qwen4Tokenizer"],
    data_types: &[
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
    ],
    data_classes: &[
        "Qwen4ForConditionalGeneration",
        "Qwen4ForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ],
);
