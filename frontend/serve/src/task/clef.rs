//! Clef-2, which decides every question of a request together.

use super::{Entry, Flag, Load, Pick};
use std::sync::Arc;
use tessera_engine::{Compute, Recipe, Settings, lower_recipe};
use tessera_tasks::api::Decide;
use tessera_tasks::{ClefLoad, ClefWorker};

super::entry!(Entry {
    task: "decide",
    pick: Pick::Plain,
    flags: &[
        Flag::text("--manifest", "<name>"),
        Flag::text("--weight-dtype", "<form>"),
    ],
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let dir = o.model.clone();
    let (lower, kept, kv) = (o.lower.clone(), o.lower_kept, o.kv_dtype.clone());
    let (dtypes, knobs, favored) = (o.dtypes.clone(), o.knobs(), o.require_favored);
    let gpu = settings.gpu().is_some();
    let cfg = ClefLoad {
        manifest: load.given("--manifest").map(str::to_owned),
        weight_dtype: load.given("--weight-dtype").map(str::to_owned),
        slots: Some(o.slots),
        batch_rows: o.max_batch_rows,
        recipe: Box::new(move |pins| {
            let base = lower.or_else(|| {
                gpu.then(|| Recipe {
                    compute: Compute::Bf16,
                    ..Recipe::default()
                })
            });
            lower_recipe(
                base.as_ref(),
                Some(pins),
                kept,
                kv.as_deref(),
                None,
                favored,
                &dtypes,
                knobs.clone(),
            )
        }),
    };
    let clef = ClefWorker::open(dir, settings, o.config.clone(), cfg, o.progress.clone());
    let clef = Arc::new(clef.map_err(|e| e.to_string())?);
    load.fill(clef.clone(), |m| m.decide = Some(clef as Arc<dyn Decide>));
    Ok(())
}
