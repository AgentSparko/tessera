//! Model families, each registered with `arch!`.

pub(crate) mod audio_codec;
pub mod clef_head;
pub mod encoder;
pub mod flux2;
pub mod flux3;
pub mod minimax_h3;
pub mod minimax_h3_audio;
pub mod minimax_h3_vae;
pub mod mobileclip2;
#[cfg(test)]
mod mobileclip2_test;
pub mod modded_dac;
pub mod nemotron_asr_stream;
pub mod nemotron_diar;
pub mod nemotron_parse;
pub mod qwen3_tts_codec;
pub(crate) mod qwen3_vl;
pub mod qwen_image;
pub mod qwen_image_vae;
pub mod silero_vad;
#[cfg(test)]
mod silero_vad_test;
pub mod tagger;
pub mod vae;
pub mod yolo26;

pub mod mla {
    pub use tessera_bundle_moe::family::mla::{config, release, rules};
}

pub mod qwen35 {
    pub use tessera_bundle_dense::family::qwen35::{config, open};
}

/// Streams `dir/transformer` weights for `family` under optional `manifest`.
pub(super) fn stream_transformer(
    dir: &std::path::Path,
    graph: tessera_engine::Graph,
    family: &str,
    manifest: Option<&str>,
) -> Result<
    (
        tessera_engine::Graph,
        tessera_bundle_core::Weights,
        tessera_engine::Pins,
    ),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), manifest)?;
    let rules = tessera_bundle_core::names::repo(family).unwrap_or_default();
    tessera_bundle_core::streamed(graph, offer, 0, rules)
}
