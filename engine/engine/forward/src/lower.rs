//! Lowering choices and diagnostics for forward-only pipelines.

use crate::Model;
use std::path::Path;
use tessera_engine_settings::note;
use tessera_engine_settings::progress::{Progress, Unit};
use tessera_graph::Graph;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, Recipe, Settings};

/// Lowering choices and diagnostics for forward-only pipelines.
#[derive(Clone, Default)]
pub struct Lower {
    pub recipe: Recipe,
    pub manifest: Option<String>,
    pub explain: bool,
    pub require_fast: bool,
}

impl Lower {
    /// Combines lowering choices with stage checkpoint `pins`.
    pub fn stage(&self, pins: Pins) -> Recipe {
        let mut recipe = self.recipe.clone();
        let mut merged = pins.override_floats(recipe.pins.clone());
        for (pat, form) in &recipe.pins.named {
            merged = merged.pin(pat, *form);
        }
        recipe.pins = merged.default_native();
        recipe.settle();
        recipe
    }

    /// Combines choices with BF16-defaulting stage `pins` and compute.
    pub fn stage_bf16(&self, pins: Pins) -> Recipe {
        let mut recipe = self.stage(pins);
        let default_act = recipe.pins.is_native();
        if default_act {
            recipe.pins = recipe.pins.activations(BF16_FORM);
        }
        let exact = recipe
            .scoped
            .iter()
            .rev()
            .find(|s| s.at == "*" && s.compute.is_some())
            .is_some_and(|s| s.compute == Some(Compute::Exact));
        if default_act && !exact && recipe.compute == Compute::Exact {
            recipe.compute = Compute::Bf16;
        }
        recipe
    }

    /// Selects a diffusers component manifest when present.
    pub fn manifest_for(&self, sub: &Path, peer: &Path, primary: bool) -> Option<&str> {
        let name = self.manifest.as_deref()?;
        if sub.join("manifests").is_dir() || (primary && !peer.join("manifests").is_dir()) {
            return Some(name);
        }
        None
    }

    /// Selects a manifest for `dir/transformer` or `dir/text_encoder`.
    pub fn diffusers_manifest(&self, dir: &Path, primary: bool) -> Option<&str> {
        let (tf, te) = (dir.join("transformer"), dir.join("text_encoder"));
        match primary {
            true => self.manifest_for(&tf, &te, true),
            false => self.manifest_for(&te, &tf, false),
        }
    }

    /// Compiles `graph` under staged `pins` and runs diagnostics.
    pub fn open(
        &self,
        label: &str,
        graph: Graph,
        pins: Pins,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Model, String> {
        let recipe = self.stage(pins);
        let compiling = progress.step("compile", Unit::Items, None);
        let mut model = Model::open(graph, &recipe, settings).map_err(|e| e.to_string())?;
        compiling.finish();
        self.check(label, &mut model, progress)?;
        Ok(model)
    }

    /// Reports lowering diagnostics and checks `--require-fast-path`.
    pub fn check(&self, label: &str, model: &mut Model, progress: &Progress) -> Result<(), String> {
        let checking = tessera_run::check::active();
        if tessera_run::sizer::counting() || !(self.explain || self.require_fast || checking) {
            return Ok(());
        }
        let report = match model.explain_max() {
            Ok(Some((report, _))) => report,
            Ok(None) => return Ok(()),
            Err(e) if checking => return Err(format!("offline lowering failed ({label}): {e}")),
            Err(e) => {
                note!(progress, "warning: {label} lowering report failed: {e}");
                return Ok(());
            }
        };
        if let Some(text) = report.notice(self.explain, "--explain-lowering") {
            progress.note(&format!("{label}: {text}"));
        }
        if self.require_fast && report.has_fallbacks() {
            return Err("lowering fell off fast path and --require-fast-path is set".into());
        }
        Ok(())
    }
}
