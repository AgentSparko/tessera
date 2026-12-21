//! Text vectors from an embedding model.

use super::{Flag, Load};
use std::sync::Arc;
use tessera_engine::Settings;
use tessera_tasks::Threaded;
use tessera_tasks::api::Embed;

super::serve_entry!("embed" {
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
    load.fill(e.clone(), |m| {
        if let Some(info) = e.info()
            && info.max_tokens > 0
        {
            m.info.context = info.max_tokens;
        }
        m.embed = Some(e as Arc<dyn Embed>);
    });
    Ok(())
}
