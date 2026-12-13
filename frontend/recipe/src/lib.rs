//! A recipe: weights, lowering choices and serve flags.

mod build;
mod catalog;
#[cfg(test)]
mod catalog_test;
mod dense;
#[cfg(test)]
mod dense_test;
mod hub;
#[cfg(test)]
mod hub_test;
pub mod kindling;
#[cfg(test)]
mod kindling_test;
#[cfg(test)]
mod lib_test;
mod loader;
#[cfg(test)]
mod loader_test;
mod manifest;
pub mod profile;
#[cfg(test)]
mod profile_test;
mod source;
#[cfg(test)]
mod source_test;
mod tuned;
#[cfg(test)]
mod tuned_test;

pub use catalog::{Catalog, Miss, Pick};
pub use hub::{Files, check_hf, fetch as fetch_hf, fetch_as, safe_path, search_hf};
pub use profile::{Filter, Host, Profile, Resolved, Selection};
pub use source::Source;
pub use tessera_engine::progress;
pub use tuned::tuned_toml;

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tessera_engine::progress::Progress;

/// Errors that stop a recipe from opening.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(PathBuf, std::io::Error),
    #[error("{0}: {1}")]
    Toml(PathBuf, Box<toml::de::Error>),
    #[error("{0}: {1}")]
    Source(String, &'static str),
    #[error("{0}: {1}")]
    Command(String, String),
    #[error("{0}: {1}")]
    Http(String, String),
    #[error("model catalog: {0}")]
    Catalog(String),
    #[error("kindling recipes: {0}")]
    Kindling(String),
    #[error("recipe profile: {0}")]
    Profile(String),
    #[error("tuned recipe: {0}")]
    Tuned(String),
    #[error("recipe draft: {0}")]
    Draft(String),
    #[error("weights need exactly one of path or hf")]
    Weights,
    #[error("no cache directory: set TESSERA_RECIPES")]
    NoCache,
}

/// Where a recipe's weights come from.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    /// A local directory, relative to the recipe.
    pub path: Option<PathBuf>,
    /// `owner/name@commit` on Hugging Face.
    pub hf: Option<String>,
    /// One weight file inside the repository or directory.
    pub file: Option<String>,
    /// More `owner/name@commit` repositories, each passed to serve
    /// as `--<name> <dir>`.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
    /// The expert width an exlr8 release is fetched at.
    pub width: Option<u32>,
}

/// Drafter-specific lowering overrides under `[draft]`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    /// Drafter lowering choices. `None` inherits target defaults.
    pub lower: Option<tessera_engine::Recipe>,
}

/// One `recipe.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub name: String,
    /// A short summary, for a reader that picks a model.
    pub about: Option<String>,
    pub weights: Weights,
    /// Weight-name rules, relative to the recipe.
    pub names: Option<PathBuf>,
    /// Lowering choices. `None` keeps the model's own.
    pub lower: Option<tessera_engine::Recipe>,
    /// Drafter-specific lowering choices under `[draft.lower]`.
    pub draft: Option<Draft>,
    /// A wasm module of lowering rules, relative to the recipe.
    pub module: Option<PathBuf>,
    /// A step script, relative to the recipe.
    pub script: Option<PathBuf>,
    /// Serve flags by name, with `_` for `-`.
    #[serde(default)]
    pub serve: toml::Table,
    /// Config values by file, relative to the weights.
    #[serde(default)]
    pub config: toml::Table,
    /// Optional default profile name when none is chosen explicitly.
    #[serde(default)]
    pub default_profile: Option<String>,
    /// Named profile overrides keyed by profile name.
    #[serde(default)]
    pub profile: BTreeMap<String, Profile>,
    /// The profile applied to produce this resolved recipe, if any.
    #[serde(skip)]
    pub active_profile: Option<String>,
    /// The directory the recipe was read from.
    #[serde(skip)]
    pub dir: PathBuf,
    /// Whether `[lower.pins]` names `kept`.
    #[serde(skip)]
    pub(crate) names_kept: bool,
    /// Whether this recipe came from a remote source.
    #[serde(skip)]
    pub(crate) remote: bool,
}

impl Recipe {
    /// Reads `source`, cloned into `cache` when remote.
    pub fn open(source: &str, cache: Option<&Path>) -> Result<Self, Error> {
        let parsed = Source::parse(source)?;
        let remote = matches!(parsed, Source::Git { .. });
        let dir = parsed.resolve(cache)?;
        let mut recipe = Self::read(&dir)?;
        recipe.remote = remote;
        if remote {
            check_remote(&recipe, source)?;
        }
        Ok(recipe)
    }

    /// Reads `recipe.toml` in `dir`, or a `.toml` file.
    pub fn read(dir: &Path) -> Result<Self, Error> {
        let is_file = dir.is_file()
            || (!dir.exists() && dir.extension().and_then(|e| e.to_str()) == Some("toml"));
        let path = match is_file {
            true => dir.to_path_buf(),
            false => dir.join("recipe.toml"),
        };
        let text = std::fs::read_to_string(&path).map_err(io(&path))?;
        Self::parse(&text, &path)
    }

    /// `text` as the recipe file at `path`.
    pub fn parse(text: &str, path: &Path) -> Result<Self, Error> {
        let bad = |e| Error::Toml(path.into(), Box::new(e));
        let mut recipe: Recipe = toml::from_str(text).map_err(bad)?;
        let table: toml::Table = toml::from_str(text).map_err(bad)?;
        let pins = table.get("lower").and_then(|l| l.get("pins"));
        recipe.names_kept = pins.is_some_and(|p| p.get("kept").is_some());
        check_draft_lower(recipe.draft.as_ref().and_then(|d| d.lower.as_ref()))?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
        recipe.dir = parent.unwrap_or_else(|| Path::new(".")).to_path_buf();
        Ok(recipe)
    }

    /// The kept (KV cache) form the recipe names.
    pub fn kept(&self) -> Option<&'static dyn tessera_engine::form::Load> {
        let lower = self
            .lower
            .as_ref()
            .filter(|l| self.names_kept && !l.pins.is_native_kept())?;
        Some(lower.pins.kept)
    }

    /// The weight-name rules file, if the recipe has one.
    pub fn names(&self) -> Option<PathBuf> {
        self.names.as_ref().map(|n| self.dir.join(n))
    }

    /// The rules module, if the recipe has one.
    pub fn module(&self) -> Option<PathBuf> {
        self.module.as_ref().map(|m| self.dir.join(m))
    }

    /// The step script, if the recipe has one.
    pub fn script(&self) -> Option<PathBuf> {
        self.script.as_ref().map(|s| self.dir.join(s))
    }

    /// The module's bytes, built first if it is a crate.
    pub fn module_bytes(&self, cache: Option<&Path>) -> Result<Option<Vec<u8>>, Error> {
        let Some(path) = self.module() else {
            return Ok(None);
        };
        let file = match path.join("Cargo.toml").is_file() {
            true if self.remote => {
                return Err(Error::Source(
                    self.name.clone(),
                    "remote recipe cannot build a crate: clone and pass a local folder",
                ));
            }
            true => build::module(&path, cache.ok_or(Error::NoCache)?)?,
            false => path,
        };
        Ok(Some(std::fs::read(&file).map_err(io(&file))?))
    }

    /// The weights directory, fetched into `cache` when remote.
    pub fn weights(
        &self,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
    ) -> Result<PathBuf, Error> {
        self.weights_as(Files::Whole, cache, token, progress)
    }

    /// As `weights`, holding `files` of a remote repository.
    pub fn weights_as(
        &self,
        files: Files,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
    ) -> Result<PathBuf, Error> {
        if let Some(file) = &self.weights.file
            && (file.is_empty() || !safe_path(file))
        {
            return Err(Error::Source(file.into(), "unsafe weight file path"));
        }
        let dir = match (&self.weights.path, &self.weights.hf) {
            (Some(path), None) => self.dir.join(path),
            (None, Some(hf)) => {
                let manifest = self.serve.get("manifest").and_then(toml::Value::as_str);
                hub::snapshot(
                    hf,
                    cache.ok_or(Error::NoCache)?,
                    token,
                    progress,
                    self.weights.width,
                    manifest,
                    self.weights.file.as_deref(),
                    self.drafts(),
                    files,
                )?
            }
            _ => return Err(Error::Weights),
        };
        Ok(match &self.weights.file {
            Some(file) => dir.join(file),
            None => dir,
        })
    }

    /// Each extra repository, fetched into `cache`, as a serve flag.
    pub fn extras(
        &self,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
    ) -> Result<Vec<(String, PathBuf)>, Error> {
        self.extras_as(Files::Whole, cache, token, progress)
    }

    /// As `extras`, holding `files` of each repository.
    pub fn extras_as(
        &self,
        files: Files,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
    ) -> Result<Vec<(String, PathBuf)>, Error> {
        let mut flags = Vec::new();
        for (name, spec) in &self.weights.extra {
            if self.serve_sets(name) {
                continue;
            }
            let cache = cache.ok_or(Error::NoCache)?;
            // Extras are fetched whole, drafter included.
            let dir = hub::snapshot(spec, cache, token, progress, None, None, None, true, files)?;
            flags.push((format!("--{}", name.replace('_', "-")), dir));
        }
        Ok(flags)
    }

    /// Whether serve uses the bundled drafter, in any profile.
    pub fn drafts(&self) -> bool {
        let auto =
            |serve: &toml::Table| serve.get("draft").and_then(toml::Value::as_str) == Some("auto");
        auto(&self.serve) || self.profile.values().any(|p| auto(&p.serve))
    }

    /// Whether a `[serve]` flag replaces the extra.
    fn serve_sets(&self, extra: &str) -> bool {
        let key = extra.replace('-', "_");
        self.profile.is_empty()
            && self
                .serve
                .iter()
                .any(|(k, v)| k.replace('-', "_") == key && *v != toml::Value::Boolean(false))
    }

    /// `[config]` as JSON tables, by file.
    pub fn overrides(&self) -> serde_json::Map<String, serde_json::Value> {
        match serde_json::to_value(&self.config) {
            Ok(serde_json::Value::Object(files)) => files,
            _ => serde_json::Map::new(),
        }
    }

    /// Applies named profile `name`, returning a flat resolved [`Recipe`].
    pub fn apply_profile(&self, name: &str) -> Result<Recipe, Error> {
        Ok(profile::resolve(self, Some(name), None)?.recipe)
    }

    /// Resolves the effective recipe for a profile name or [`Host`].
    pub fn resolve_profile(
        &self,
        explicit: Option<&str>,
        host: Option<&Host>,
    ) -> Result<Resolved, Error> {
        profile::resolve(self, explicit, host)
    }

    /// Renders this recipe as standalone valid TOML.
    pub fn effective_toml(&self) -> Result<String, Error> {
        profile::effective_toml(self)
    }

    /// `[serve]` as `--flag` and value. `true` gives a bare flag.
    pub fn flags(&self) -> Vec<(String, Option<String>)> {
        let mut flags = Vec::new();
        for (key, value) in &self.serve {
            let flag = format!("--{}", key.replace('_', "-"));
            match value {
                toml::Value::Boolean(false) => {}
                toml::Value::Boolean(true) => flags.push((flag, None)),
                toml::Value::String(s) => flags.push((flag, Some(s.clone()))),
                toml::Value::Array(items) => {
                    for item in items {
                        let text = match item {
                            toml::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        flags.push((flag.clone(), Some(text)));
                    }
                }
                other => flags.push((flag, Some(other.to_string()))),
            }
        }
        flags
    }
}

/// Rejects `spec:*` knobs under `[draft.lower]`.
pub(crate) fn check_draft_lower(lower: Option<&tessera_engine::Recipe>) -> Result<(), Error> {
    let Some(lower) = lower else {
        return Ok(());
    };
    for (spot, _) in Vec::<(String, u64)>::from(lower.shape.clone()) {
        if spot.starts_with("spec:") {
            return Err(Error::Draft(format!(
                "[draft.lower] cannot set `{spot}`: put spec:* knobs in [lower]"
            )));
        }
    }
    Ok(())
}

const REMOTE_DENY: &[&str] = &["trust_chat_template", "tune", "host", "script"];
const UNSAFE_SERVE: &str = "remote recipe cannot set trust_chat_template, tune, host, or script";

/// Rejects scripts and unsafe `[serve]` flags in remote recipes.
pub(crate) fn check_remote(recipe: &Recipe, source: &str) -> Result<(), Error> {
    let denied = |table: &toml::Table| {
        for key in table.keys() {
            let norm = key.replace('-', "_");
            if REMOTE_DENY.contains(&norm.as_str()) {
                return true;
            }
        }
        false
    };
    let has_script = recipe.script.is_some() || recipe.profile.values().any(|p| p.script.is_some());
    if has_script || denied(&recipe.serve) || recipe.profile.values().any(|p| denied(&p.serve)) {
        return Err(Error::Source(source.into(), UNSAFE_SERVE));
    }
    Ok(())
}

/// Tags an IO failure with its path.
fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |e| Error::Io(path.to_path_buf(), e)
}

/// Whether `text` is a full 40-digit commit hash.
fn pinned(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|b| b.is_ascii_hexdigit())
}
