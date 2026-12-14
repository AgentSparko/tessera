//! Streaming and offline automatic speech recognition.

use super::{Entry, Flag, Load, Pick};
use tessera_engine::Settings;

/// Encoder frames the streaming ASR holds for an offline clip.
pub(super) const FRAMES: u64 = 1024;

const FLAGS: &[Flag] = &[
    Flag::text("--manifest", "<name>"),
    Flag::text("--vad", "<path-or-hf-id>"),
    Flag::text("--diarizer", "<path-or-hf-id>"),
    Flag::text("--diarizer-manifest", "<name>"),
];

super::entry!(Entry {
    task: "transcribe",
    pick: Pick::Plain,
    flags: FLAGS,
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let extras = tessera_realtime::Extras {
        manifest: load.given("--manifest"),
        max_batch: None,
        vad: load.given("--vad"),
        diarizer: load.given("--diarizer"),
        diarizer_manifest: load.given("--diarizer-manifest"),
    };
    let tessera_realtime::Opened {
        tokens,
        asr,
        diarize,
    } = tessera_realtime::open(&o.model, extras, &o.config, &settings, &o.progress, FRAMES)?;
    load.fill(tokens, |m| {
        m.stream_asr = Some(asr);
        m.diarize = diarize;
    });
    Ok(())
}
