//! Tokenization helpers for KV evaluation.

use std::path::Path;

pub(crate) type Failure = Box<dyn std::error::Error + Send + Sync>;

pub(crate) fn detect_bos(
    model: &Path,
    tok: &tessera_tokenize::hf::Hf,
    no_bos: bool,
) -> Option<u32> {
    if no_bos {
        return None;
    }
    let raw = std::fs::read_to_string(model.join("tokenizer_config.json")).ok()?;
    let doc: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let bos = doc.get("bos_token")?;
    let text = bos
        .as_str()
        .or_else(|| bos.get("content").and_then(|v| v.as_str()))?;
    tok.id(text)
}

pub(crate) fn prepend_bos(mut ids: Vec<u32>, bos: Option<u32>) -> Vec<u32> {
    if let Some(id) = bos
        && ids.first().copied() != Some(id)
    {
        ids.insert(0, id);
    }
    ids
}
