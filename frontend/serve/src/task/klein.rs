//! FLUX klein pictures from a diffusers repository.

use super::{Entry, Flag, Load, Pick};
use std::path::PathBuf;
use tessera_engine::Settings;
use tessera_tasks::Worker;
use tessera_tasks::klein::Klein;

const FLAGS: &[Flag] = &[
    Flag::count("--image-size", "<px>"),
    Flag::text("--script", "<file.js>"),
];

super::entry!(Entry {
    task: "image",
    pick: Pick::Class("Flux2KleinPipeline"),
    flags: FLAGS,
    open,
});

super::entry!(Entry {
    task: "image",
    pick: Pick::Class("Flux3DistilledModularPipeline"),
    flags: FLAGS,
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let largest = load.count("--image-size", 512);
    let (dir, config, progress) = (o.model.clone(), o.config.clone(), o.progress.clone());
    let script = load.given("--script").map(PathBuf::from);
    let loras = o.overlay_config()?.overlays;
    let klein = Worker::<Klein>::open(dir, settings, largest, config, loras, script, progress);
    load.picture(klein.map_err(|e| e.to_string())?);
    Ok(())
}
