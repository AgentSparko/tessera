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

/// Whether `dir` holds any `exlr8-dense-NNN.safetensors` layer shards.
fn has_dense_in(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".safetensors"))
                .and_then(|s| s.strip_prefix("exlr8-dense-"))
                .is_some_and(|n| !n.contains('-') && n.parse::<usize>().is_ok())
        })
}

/// Whether any `dense/exlr8-dense-NNN.safetensors` (or override) exists locally.
fn has_dense_shards(dir: &Path) -> bool {
    let dense = dir.join("dense");
    has_dense_in(&dense)
        || std::fs::read_dir(&dense)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.path().is_dir() && has_dense_in(&e.path()))
}

/// Whether `dir` holds an exlr8 release directory.
pub fn is_exlr8_release(dir: &Path) -> bool {
    let file = |stem: &str| dir.join(format!("{stem}.safetensors")).is_file();
    file(EXLR8_VOCAB)
        || has_override_vocab(dir)
        || has_dense_shards(dir)
        || file("exlr8-vocab")
        || (file(EXLR8_WHOLE) && file(&exlr8_index_file(0)))
}
