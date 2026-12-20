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
mod live;
#[cfg(test)]
mod live_test;
mod loader;
#[cfg(test)]
mod loader_test;
mod magnet;
#[cfg(test)]
mod magnet_test;
mod manifest;
pub mod profile;
#[cfg(test)]
mod profile_test;
#[cfg(test)]
mod resolve_test;
mod source;
#[cfg(test)]
mod source_test;
mod tuned;
#[cfg(test)]
mod tuned_test;
pub mod v2;

pub use catalog::{Catalog, Miss, Pick};
pub use hub::{Files, check_hf, fetch as fetch_hf, fetch_as, safe_path, search_hf};
pub use loader::release_requests;
pub use profile::{Filter, Host, Profile, Resolved, Selection};

/// Embedded schema v2 JavaScript resolver executed by QuickJS.
pub(crate) const RESOLVE_JS: &str = include_str!("resolve.js");
pub use source::Source;
pub use tessera_engine::progress;
pub use tuned::tuned_toml;

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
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
    #[error("recipe v2: {0}")]
    V2(String),
    #[error("weights need path, hf, or magnet (not path with remote sources)")]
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
    /// Peer-to-peer magnet URI for the weights.
    #[serde(default)]
    pub magnet: Option<String>,
    /// Optional revision label for peer-to-peer weights.
    #[serde(default)]
    pub revision: Option<String>,
    /// One weight file inside the repository or directory.
    pub file: Option<String>,
    /// More `owner/name@commit` repositories, each passed to serve
    /// as `--<name> <dir>`.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
    /// Companion peer-to-peer magnet URIs, keyed by extra name.
    #[serde(default)]
    pub extra_magnets: BTreeMap<String, String>,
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
            || (!dir.exists()
                && dir
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("toml")));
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
        match path.join("Cargo.toml").is_file() {
            true if self.remote => Err(Error::Source(
                self.name.clone(),
                "remote recipe cannot build a crate: clone and pass a local folder",
            )),
            true => Ok(Some(build::module(&path, cache.ok_or(Error::NoCache)?)?)),
            false => Ok(Some(std::fs::read(&path).map_err(io(&path))?)),
        }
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
        self.weights_with_settings(files, cache, token, progress, None)
    }

    /// Resolves weights using `settings` or global frontend settings.
    pub(crate) fn weights_with_settings(
        &self,
        files: Files,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
        settings: Option<&tessera_engine::Settings>,
    ) -> Result<PathBuf, Error> {
        if let Some(file) = &self.weights.file
            && (file.is_empty() || !safe_path(file))
        {
            return Err(Error::Source(file.into(), "unsafe weight file path"));
        }
        let dir = match (&self.weights.path, &self.weights.hf, &self.weights.magnet) {
            (Some(path), None, None) => self.dir.join(path),
            (None, hf, magnet) if hf.is_some() || magnet.is_some() => {
                let loaded;
                let active = match settings {
                    Some(s) => s,
                    None => {
                        loaded = tessera_frontend_settings::read();
                        &loaded
                    }
                };
                let manifest = self.serve.get("manifest").and_then(toml::Value::as_str);
                magnet::snapshot_remote(
                    &self.name,
                    hf.as_deref(),
                    magnet.as_deref(),
                    self.weights.revision.as_deref(),
                    cache,
                    token,
                    progress,
                    self.weights.width,
                    manifest,
                    self.weights.file.as_deref(),
                    self.drafts(),
                    files,
                    active,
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
        self.extras_with_settings(files, cache, token, progress, None)
    }

    /// Fetches companion extras using `settings` or global frontend settings.
    pub(crate) fn extras_with_settings(
        &self,
        files: Files,
        cache: Option<&Path>,
        token: Option<&str>,
        progress: &Progress,
        settings: Option<&tessera_engine::Settings>,
    ) -> Result<Vec<(String, PathBuf)>, Error> {
        let mut names = BTreeSet::new();
        names.extend(self.weights.extra.keys().map(String::as_str));
        names.extend(self.weights.extra_magnets.keys().map(String::as_str));
        let mut flags = Vec::new();
        for name in names {
            if self.serve_sets(name) {
                continue;
            }
            let loaded;
            let active = match settings {
                Some(s) => s,
                None => {
                    loaded = tessera_frontend_settings::read();
                    &loaded
                }
            };
            // Extras are fetched whole, drafter included.
            let manifest = self.companion_manifest(name);
            let hf = self.weights.extra.get(name).map(String::as_str);
            let magnet = self.weights.extra_magnets.get(name).map(String::as_str);
            let dir = magnet::snapshot_remote(
                name, hf, magnet, None, cache, token, progress, None, manifest, None, true, files,
                active,
            )?;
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

/// Safe `[serve]` flags allowed unconditionally in remote recipes.
pub const REMOTE_ALLOW: &[&str] = &[
    "allow_weight_streaming",
    "attic",
    "bounded_kv",
    "bounded_kv_bias_scale",
    "bounded_kv_prefix",
    "classes",
    "default_reasoning_effort",
    "default_thinking_budget",
    "diarizer_manifest",
    "draft_head_dtype",
    "draft_shape",
    "dtype",
    "explain_lowering",
    "guided",
    "head_dtype",
    "image_size",
    "kv_cache_tokens",
    "kv_dtype",
    "kv_keep",
    "kv_system_after",
    "layers",
    "loop_guard",
    "manifest",
    "max_batch_rows",
    "max_connections",
    "max_model_len",
    "moe",
    "mtp",
    "no_host_embed",
    "parts",
    "prefix_marks",
    "priority",
    "read_threads",
    "reads",
    "reject_unknown_fields",
    "require_fast_path",
    "require_favored",
    "reuse_prefix",
    "sampling_defaults",
    "served_model_name",
    "shape",
    "slots",
    "spec_adaptive",
    "spec_len",
    "stage_weights",
    "sum_wire",
    "sums",
    "swap_quantum",
    "task",
    "voc_strides",
    "weight_dtype",
];

/// `[serve]` flags allowed in remote recipes with restricted values.
pub const REMOTE_CHECKED: &[&str] = &[
    "asr_batch",
    "asr_manifest",
    "asr_priority",
    "draft",
    "kv_store",
    "live_tts_ahead_ms",
    "tts_context",
    "tts_manifest",
    "tts_slots",
    "vision_path",
];

/// Companion weight flags allowed in remote `[weights.extra]`.
pub const REMOTE_EXTRA: &[&str] = &[
    "asr",
    "clip",
    "codec_path",
    "dense_overlay",
    "diarizer",
    "draft",
    "tts",
    "vad",
    "vision_path",
];

const UNSAFE_SERVE: &str =
    "remote recipe sets disallowed script, [serve], or [weights.extra] option";

/// Allows only `false` or `"auto"` for remote `--draft`.
fn safe_draft(value: &toml::Value) -> bool {
    matches!(value, toml::Value::Boolean(false)) || value.as_str() == Some("auto")
}

/// Allows only keyword modes for remote `--vision-path`.
fn safe_vision(value: &toml::Value) -> bool {
    match value {
        toml::Value::Boolean(false) => true,
        toml::Value::String(s) => matches!(s.as_str(), "auto" | "off" | "none"),
        _ => false,
    }
}

/// Allows only disabled or RAM-only `--kv-store` specs.
fn safe_kv_store(value: &toml::Value) -> bool {
    let ok = |s: &str| {
        !s.trim_start().starts_with('@')
            && tessera_engine::kv::KvConfig::parse(s).is_ok_and(|cfg| {
                cfg.tiers
                    .iter()
                    .all(|t| matches!(t.store, tessera_engine::kv::StoreKind::Ram { .. }))
            })
    };
    match value {
        toml::Value::Boolean(false) => true,
        toml::Value::String(s) => ok(s),
        toml::Value::Array(items) => items.iter().all(|v| v.as_str().is_some_and(ok)),
        _ => false,
    }
}

/// Whether one `[serve]` entry is safe for remote recipes.
pub(crate) fn safe_serve_entry(key: &str, value: &toml::Value) -> bool {
    let norm = key.replace('-', "_");
    match norm.as_str() {
        "draft" => safe_draft(value),
        "vision_path" => safe_vision(value),
        "kv_store" => safe_kv_store(value),
        other => live::knob(other, value).unwrap_or_else(|| REMOTE_ALLOW.contains(&other)),
    }
}

/// Whether `[weights.extra]` keys and repositories are safe remotely.
pub(crate) fn safe_extras(extra: &BTreeMap<String, String>) -> bool {
    extra
        .iter()
        .all(|(k, spec)| REMOTE_EXTRA.contains(&k.replace('-', "_").as_str()) && live::pin(spec))
}

/// Whether `[weights.extra_magnets]` keys and magnet URIs are safe remotely.
pub(crate) fn safe_extra_magnets(extra_magnets: &BTreeMap<String, String>) -> bool {
    extra_magnets.iter().all(|(k, uri)| {
        REMOTE_EXTRA.contains(&k.replace('-', "_").as_str()) && uri.starts_with("magnet:?")
    })
}

/// Rejects disallowed scripts, serve, config, or extra weights remotely.
pub(crate) fn check_remote(recipe: &Recipe, source: &str) -> Result<(), Error> {
    let allowed = |table: &toml::Table| table.iter().all(|(k, v)| safe_serve_entry(k, v));
    let safe_cfg = |table: &toml::Table| table.keys().all(|k| safe_path(k));
    let has_script = recipe.script.is_some() || recipe.profile.values().any(|p| p.script.is_some());
    let extras_ok = safe_extras(&recipe.weights.extra)
        && safe_extra_magnets(&recipe.weights.extra_magnets)
        && recipe.profile.values().all(|p| {
            p.weights
                .as_ref()
                .is_none_or(|w| safe_extras(&w.extra) && safe_extra_magnets(&w.extra_magnets))
        });
    if has_script
        || !extras_ok
        || !safe_cfg(&recipe.config)
        || !recipe.profile.values().all(|p| safe_cfg(&p.config))
        || !allowed(&recipe.serve)
        || !recipe.profile.values().all(|p| allowed(&p.serve))
    {
        return Err(Error::Source(source.into(), UNSAFE_SERVE));
    }
    live::check(recipe).map_err(|why| Error::Source(source.into(), why))?;
    for (name, prof) in &recipe.profile {
        let flat = profile::apply(recipe, name, prof)?;
        live::check(&flat).map_err(|why| Error::Source(source.into(), why))?;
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
