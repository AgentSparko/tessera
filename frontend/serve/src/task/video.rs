//! MiniMax-H3 clips from a diffusers repository.

use super::{Entry, Flag, Load, Pick};
use std::sync::Arc;
use tessera_engine::Settings;

super::entry!(Entry {
    task: "video",
    pick: Pick::Class("MiniMaxH3ModularPipeline"),
    flags: &[Flag::text("--manifest", "<name>")],
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let (dir, config, progress) = (o.model.clone(), o.config.clone(), o.progress.clone());
    let lower = super::forward_lower(load);
    let clips =
        tessera_video::open(dir, settings, (config, lower), progress).map_err(|e| e.to_string())?;
    let clips = Arc::new(clips);
    load.fill(clips.clone(), |m| m.video = Some(clips));
    Ok(())
}
