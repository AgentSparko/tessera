//! `fetch`: download a recipe and its weights.

use crate::source::{Source, Stop};
use std::path::PathBuf;
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Shown, Sink, Task};

/// Download a model and print where it is.
#[derive(Task)]
#[task(example = "download the {kind} model")]
pub struct Fetch {}

impl Run<Source> for Fetch {
    fn run(self, source: Source, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut paths: Vec<(String, PathBuf)> = Vec::new();
        let v2_recipe = source.resolve_v2(&[])?;
        if let Some(recipe) = v2_recipe.as_ref().or(source.recipe.as_ref()) {
            paths.push(("recipe".into(), recipe.dir.clone()));
            let (cache, token) = (source.cache.as_deref(), source.token.as_deref());
            let progress = &source.progress;
            let weights = match source.resolve_weights(Some(recipe), &[])? {
                Some(dir) => dir,
                None => recipe.weights(cache, token, progress)?,
            };
            paths.push(("weights".into(), weights));
            for (flag, dir) in recipe.extras(cache, token, progress)? {
                paths.push((flag.trim_start_matches('-').into(), dir));
            }
        } else if let Some(dir) = &source.fetched {
            paths.push(("weights".into(), dir.clone()));
        } else {
            return Err(Stop::Usage.into());
        }
        if !sink.show(Shown::Paths(&paths)) {
            for (key, dir) in &paths {
                sink.text(&format!("{key} {}\n", dir.display()));
            }
        }
        Ok(())
    }
}

crate::task::cli_entry!("fetch": Fetch, crate::task::OnSource, false);
