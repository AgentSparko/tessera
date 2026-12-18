//! Files that mark an exlr8 release directory.

use std::path::Path;

/// The `dense/` layout's vocabulary file. Its presence marks the layout.
pub const EXLR8_VOCAB: &str = "dense/exlr8-vocab";

/// Every tensor outside the routed experts, by HF name.
pub const EXLR8_WHOLE: &str = "model-nonexperts";

/// A layer's index file: side data for every width.
pub fn exlr8_index_file(layer: usize) -> String {
    format!("experts/exlr8-layer-{layer:03}.index")
}

/// Whether any `dense/<opt>/exlr8-vocab.safetensors` exists locally.
fn has_override_vocab(dir: &Path) -> bool {
    std::fs::read_dir(dir.join("dense"))
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().join("exlr8-vocab.safetensors").is_file())
}

/// Whether `dir` holds an exlr8 release directory.
pub fn is_exlr8_release(dir: &Path) -> bool {
    let file = |stem: &str| dir.join(format!("{stem}.safetensors")).is_file();
    file(EXLR8_VOCAB)
        || has_override_vocab(dir)
        || file("exlr8-vocab")
        || (file(EXLR8_WHOLE) && file(&exlr8_index_file(0)))
}
