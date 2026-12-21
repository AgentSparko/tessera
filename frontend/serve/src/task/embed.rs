//! Text vectors from an embedding model.

use super::{Flag, Load};
use std::sync::Arc;
use tessera_bundle::family::encoder::{self, Shape};
use tessera_engine::Settings;
use tessera_tasks::Threaded;
use tessera_tasks::api::Embed;

super::serve_entry!("embed" {
    flags: &[Flag::text("--manifest", "<name>")],
    open,
});

/// Merges CLI token and row bounds onto `base`.
pub(crate) fn embed_shape(
    base: Shape,
    max_len: Option<usize>,
    max_rows: Option<usize>,
) -> Shape {
    let max_tokens = match (max_len, max_rows) {
        (Some(len), _) => len,
        (None, Some(rows)) => base.max_tokens.min(rows),
        (None, None) => base.max_tokens,
    };
    let rows = match max_rows {
        Some(rows) => rows,
        None if base.rows <= base.max_tokens => max_tokens,
        None => base.rows.max(max_tokens),
    };
    Shape {
        max_tokens,
        seqs: base.seqs,
        rows,
    }
}

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let mut config = o.config.clone();
    let max_len = o.max_model_len_explicit.then_some(o.max_model_len);
    if max_len.is_some() || o.max_batch_rows.is_some() {
        let base = match config.embed_shape() {
            Some(shape) => shape,
            None => encoder::default_shape(&o.model, &config).map_err(|e| e.to_string())?,
        };
        config.set_embed_shape(embed_shape(base, max_len, o.max_batch_rows));
    }
    let lower = super::forward_lower(load);
    let e = Threaded::open_lower(
        o.model.clone(),
        settings,
        config,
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
