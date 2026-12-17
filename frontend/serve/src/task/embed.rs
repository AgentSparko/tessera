//! Text vectors from an embedding model.

use super::{Entry, Flag, Load, Pick};
use std::sync::Arc;
use tessera_engine::Settings;
use tessera_tasks::Threaded;
use tessera_tasks::api::Embed;

super::entry!(Entry {
    task: "embed",
    pick: Pick::Plain,
    flags: &[Flag::text("--manifest", "<name>")],
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let lower = super::forward_lower(load);
    let e = Threaded::open_lower(
        o.model.clone(),
        settings,
        o.config.clone(),
        lower,
        o.progress.clone(),
    );
    let e = Arc::new(e.map_err(|e| e.to_string())?);
    load.fill(e.clone(), |m| m.embed = Some(e as Arc<dyn Embed>));
    Ok(())
}
