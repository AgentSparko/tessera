//! Standalone speaker diarization via `nvidia/Nemotron-3-Diarization`.

use super::{Entry, Flag, Load, Pick};
use std::sync::Arc;
use tessera_engine::Settings;
use tessera_tasks::detect::Detector;

const FLAGS: &[Flag] = &[Flag::text("--manifest", "<name>")];
const DETECT_FLAGS: &[Flag] = &[
    Flag::count("--image-size", "<px>"),
    Flag::text("--weight-dtype", "<form>"),
];

super::entry!(Entry {
    task: "diarize",
    pick: Pick::Plain,
    flags: FLAGS,
    open,
});

super::entry!(Entry {
    task: "detect",
    pick: Pick::Plain,
    flags: DETECT_FLAGS,
    open: open_detect,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let tessera_realtime::OpenedDiarize { tokens, diarize } = tessera_realtime::open_diarize(
        &o.model,
        load.given("--manifest"),
        &o.config,
        &settings,
        &o.progress,
    )?;
    load.fill(tokens, |m| m.diarize = Some(diarize));
    Ok(())
}

fn open_detect(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let image_size = load.count("--image-size", 640);
    let weight_dtype = load.given("--weight-dtype");
    let recipe = o.lower.clone().unwrap_or_default();
    let detector = Arc::new(Detector::open(
        &o.model,
        image_size,
        weight_dtype,
        &recipe,
        &settings,
        &o.progress,
    )?);
    load.fill(detector.clone(), |m| m.detect = Some(detector));
    Ok(())
}
