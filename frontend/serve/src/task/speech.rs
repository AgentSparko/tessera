//! Text-to-speech synthesis from a Drama-3 speech model.

use super::{Flag, Load};
use std::path::PathBuf;
use tessera_engine::Settings;

const FLAGS: &[Flag] = &[
    Flag::text("--manifest", "<name>"),
    Flag::text("--voc-strides", "<n,...>"),
    Flag::text("--codec-path", "<path>"),
];

super::serve_entry!("speech" {
    flags: FLAGS,
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let codec = load.given("--codec-path").map(PathBuf::from);
    let tessera_speech::Loaded { tokens, speech } = tessera_speech::open(
        &o.model,
        load.given("--manifest"),
        codec.as_deref(),
        load.given("--voc-strides"),
        o.slots,
        o.max_model_len,
        &settings,
    )?;
    load.fill(tokens, |m| m.speech = Some(speech));
    Ok(())
}
