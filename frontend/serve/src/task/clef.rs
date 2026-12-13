//! Clef-2, which decides every question of a request together.

use super::{Entry, Load, Pick};
use std::sync::Arc;
use tessera_engine::Settings;
use tessera_tasks::api::Decide;
use tessera_tasks::{Clef, Worker};

super::entry!(Entry {
    task: "decide",
    pick: Pick::Plain,
    flags: &[],
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let dir = o.model.clone();
    let clef = Worker::<Clef>::open(dir, settings, o.config.clone(), o.progress.clone());
    let clef = Arc::new(clef.map_err(|e| e.to_string())?);
    load.fill(clef.clone(), |m| m.decide = Some(clef as Arc<dyn Decide>));
    Ok(())
}
