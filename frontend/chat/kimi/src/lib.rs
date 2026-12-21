//! Kimi K3 chat: native XTML renderer and reply format.

mod kimi;
#[cfg(test)]
mod kimi_test;

use minijinja::Error;
use serde_json::Value;
use tessera_chat::{EffortStyle, Marks, Message, RenderOptions, Renderer, Signs};

/// How Kimi K3 reads `reasoning_effort` and `enable_thinking`.
const EFFORT: EffortStyle = EffortStyle::Off {
    medium: false,
    max: None,
};

/// The Kimi K3 XTML chat format.
struct KimiK3;

fn is_kimi_k3(signs: &Signs<'_>) -> bool {
    let Some(map) = signs.added.and_then(Value::as_object) else {
        return false;
    };
    let has_tokens = kimi::TOKENS.iter().all(|want| {
        map.values().any(|tok| {
            tok.as_str() == Some(*want) || tok.get("content").and_then(Value::as_str) == Some(*want)
        })
    });
    if !has_tokens {
        return false;
    }
    let auto_kimi = signs
        .auto_map
        .and_then(|m| m.get("AutoTokenizer"))
        .is_some_and(|v| v.to_string().contains("tokenization_kimi"));
    let class = signs.class;
    auto_kimi || class == Some("TikTokenTokenizer") || signs.dir.join("encoding_k3.py").is_file()
}

impl Renderer for KimiK3 {
    fn name(&self) -> &'static str {
        "kimi_k3"
    }

    fn detect(&self, signs: &Signs<'_>) -> bool {
        is_kimi_k3(signs)
    }

    fn render(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        marks: Option<&Marks>,
    ) -> Result<String, Error> {
        kimi::render(messages, options, EFFORT, marks)
    }

    fn mentions(&self, text: &str) -> bool {
        kimi::MARKERS.contains(text)
    }

    fn image_order(&self, messages: &[Message]) -> Vec<usize> {
        kimi::image_order(messages)
    }

    fn end_token(&self) -> &'static str {
        kimi::END_OF_MSG
    }

    fn edges(&self) -> bool {
        true
    }
}

tessera_chat::renderer!("kimi_k3", &KimiK3);
tessera_chat::reply_format!("kimi_k31", 50, include_str!("../kimi_k31.json"));
