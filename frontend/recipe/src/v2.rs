//! Schema v2 model definitions, overlay documents, and QuickJS resolution.

use crate::profile::json_to_toml;
use crate::{Error, Recipe, Source, io};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tessera_script::{Limits, Script};

const UNSAFE_OVERLAY: &str = "remote overlay sets disallowed local path, extra, or serve option";

/// Machine hardware passed to the v2 resolver.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Machine {
    pub backend: String,
    pub device_arch: String,
    pub device: String,
    pub nodes: u32,
    pub fabric: Option<String>,
    pub shares_host_memory: bool,
    pub device_memory_bytes: u64,
    pub host_memory_bytes: u64,
    pub room_bytes: u64,
    pub host_room_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_bytes: Option<u64>,
    pub tesserax: Option<String>,
}

/// Derived machine step and class from `classifyMachine`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Classified {
    pub ram_step: u64,
    pub class: String,
}

/// Input to `syntheticMachine` in `resolve.js`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Synthetic {
    pub backend: String,
    pub device_arch: String,
    pub memory_gib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shares_host_memory: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tesserax: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_bytes: Option<u64>,
}

/// Optional user overrides fed to the v2 resolver.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Ask {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_context: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_below_floor: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: BTreeMap<String, String>,
}

impl Ask {
    /// Whether no override fields are set.
    pub fn is_empty(&self) -> bool {
        self.variant.is_none()
            && self.slots.is_none()
            && self.kv_dtype.is_none()
            && self.min_context.is_none()
            && self.allow_below_floor.is_none()
            && self.components.is_empty()
    }
}

/// One parsed schema v2 overlay document.
#[derive(Clone, Debug)]
pub struct OverlayDoc {
    pub doc: Value,
    pub remote: bool,
}

/// A loaded v2 model definition and its base overlays.
#[derive(Clone, Debug)]
pub struct Bundle {
    pub model: Value,
    pub overlays: Vec<OverlayDoc>,
    pub dir: PathBuf,
    pub remote: bool,
    pub source: String,
    /// Optional selector overrides from `kindling:<model>[:<backend>][:<N>x]`.
    pub spec_backend: Option<String>,
    pub spec_count: Option<u64>,
}

impl Bundle {
    /// Model id declared in the definition.
    pub fn model_id(&self) -> Option<&str> {
        self.model.get("model")?.get("id")?.as_str()
    }
}

/// Result of resolving a v2 [`Bundle`] for a [`Machine`].
#[derive(Clone, Debug)]
pub struct Output {
    pub raw: Value,
    pub recipe: Option<Recipe>,
}

fn call_js<I: Serialize, O: for<'de> Deserialize<'de>>(name: &str, input: &I) -> Result<O, Error> {
    let mut script = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default())
        .map_err(|e| Error::V2(e.to_string()))?;
    let input = serde_json::to_value(input).map_err(|e| Error::V2(e.to_string()))?;
    let out = script
        .call(name, &input, &mut [])
        .map_err(|e| Error::V2(e.to_string()))?;
    serde_json::from_value(out).map_err(|e| Error::V2(e.to_string()))
}

/// Computes `ram_step` and `class` via `resolve.js`.
pub fn classify(machine: &Machine) -> Result<Classified, Error> {
    call_js("classifyMachine", machine)
}

/// Builds a [`Machine`] from a backend and memory size.
pub fn synthetic_machine(spec: &Synthetic) -> Result<Machine, Error> {
    call_js("syntheticMachine", spec)
}

/// Opens a local `model.json` file or directory if present.
pub fn open_local(path: &Path) -> Result<Option<Bundle>, Error> {
    let is_json = path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let (model_path, dir) = if is_json {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        (path.to_path_buf(), dir.to_path_buf())
    } else if path.is_dir()
        && !path.join("recipe.toml").is_file()
        && path.join("model.json").is_file()
    {
        (path.join("model.json"), path.to_path_buf())
    } else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&model_path).map_err(io(&model_path))?;
    let model: Value = serde_json::from_str(&text)
        .map_err(|e| Error::V2(format!("{}: {e}", model_path.display())))?;
    if model.get("kind").and_then(Value::as_str) != Some("model") {
        return Ok(None);
    }
    let mut overlays = Vec::new();
    let ov_path = dir.join("overlays.json");
    if ov_path.is_file() {
        let ov_spec = ov_path.display().to_string();
        overlays.push(load_overlay(&ov_spec, None, None)?);
    }
    Ok(Some(Bundle {
        model,
        overlays,
        dir,
        remote: false,
        source: path.display().to_string(),
        spec_backend: None,
        spec_count: None,
    }))
}

/// Loads an overlay document from file, directory, or git.
pub fn load_overlay(
    spec: &str,
    model_id: Option<&str>,
    cache: Option<&Path>,
) -> Result<OverlayDoc, Error> {
    let local_file =
        !spec.starts_with("git+") && !spec.contains("://") && Path::new(spec).is_file();
    let (file_path, remote) = if local_file {
        (PathBuf::from(spec), false)
    } else {
        let parsed = Source::parse(spec)?;
        let remote = matches!(parsed, Source::Git { .. });
        let dir = parsed.resolve(cache)?;
        (pick_overlay_file(&dir, model_id, spec)?, remote)
    };
    let text = std::fs::read_to_string(&file_path).map_err(io(&file_path))?;
    let mut doc: Value =
        serde_json::from_str(&text).map_err(|e| Error::V2(format!("{spec}: {e}")))?;
    if doc.get("kind").and_then(Value::as_str) != Some("overlays") {
        return Err(Error::V2(format!("{spec}: expected kind \"overlays\"")));
    }
    if remote {
        check_overlay(&doc, spec)?;
    }
    if let Value::Object(map) = &mut doc {
        map.insert("_label".into(), Value::String(spec.to_string()));
    }
    Ok(OverlayDoc { doc, remote })
}

/// Finds `overlays.json` inside a directory or git checkout.
fn pick_overlay_file(dir: &Path, model_id: Option<&str>, spec: &str) -> Result<PathBuf, Error> {
    let root = dir.join("overlays.json");
    if root.is_file() {
        return Ok(root);
    }
    if let Some(id) = model_id
        && crate::safe_path(id)
    {
        let nested = dir.join(id).join("overlays.json");
        if nested.is_file() {
            return Ok(nested);
        }
    }
    Err(Error::V2(format!(
        "{spec}: overlays.json missing in {}",
        dir.display()
    )))
}

/// Resolves `bundle` plus `extra` overlays for `machine` and `ask`.
pub fn resolve(
    bundle: &Bundle,
    extra: &[OverlayDoc],
    machine: &Machine,
    ask: &Ask,
) -> Result<Output, Error> {
    let mut overlays = Vec::with_capacity(bundle.overlays.len() + extra.len());
    let mut has_local = !bundle.remote;
    for ov in bundle.overlays.iter().chain(extra.iter()) {
        if !ov.remote {
            has_local = true;
        }
        overlays.push(ov.doc.clone());
    }
    let mut script = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default())
        .map_err(|e| Error::V2(e.to_string()))?;
    let input = json!({
        "model": bundle.model,
        "overlays": overlays,
        "machine": machine,
        "ask": ask,
    });
    let raw = script
        .call("resolve", &input, &mut [])
        .map_err(|e| Error::V2(e.to_string()))?;
    let recipe = match raw.get("chosen").and_then(|c| c.get("recipe")) {
        Some(val) if val.is_object() => {
            let r = recipe_from_json(val, &bundle.dir, bundle.remote)?;
            if !has_local {
                crate::kindling::check_standalone(&r, &bundle.source)?;
            }
            Some(r)
        }
        _ => None,
    };
    Ok(Output { raw, recipe })
}

/// Converts a flat v2 recipe JSON object into [`Recipe`].
fn recipe_from_json(value: &Value, dir: &Path, remote: bool) -> Result<Recipe, Error> {
    let toml_val =
        json_to_toml(value).ok_or_else(|| Error::V2("resolved recipe is empty".into()))?;
    let text = toml::to_string(&toml_val).map_err(|e| Error::V2(e.to_string()))?;
    let mut recipe = Recipe::parse(&text, &dir.join("recipe.toml"))?;
    recipe.remote = remote;
    Ok(recipe)
}

/// Unwraps the chosen [`Recipe`] or returns an actionable error.
pub fn require_recipe(out: &Output, model: &str, ask: &Ask) -> Result<Recipe, Error> {
    if let Some(recipe) = &out.recipe {
        return Ok(recipe.clone());
    }
    Err(no_fit_error(&out.raw, model, ask))
}

fn no_fit_error(raw: &Value, model: &str, ask: &Ask) -> Error {
    let class = raw["machine"]["class"].as_str().unwrap_or("unknown");
    let notes = raw["notes"].as_array();
    let matches_ask = |note: &Value| {
        ask.variant
            .as_deref()
            .is_none_or(|wanted| note["variant"].as_str().is_none_or(|v| v == wanted))
    };
    if let Some(notes) = notes {
        for note in notes {
            if !matches_ask(note) {
                continue;
            }
            match note["kind"].as_str() {
                Some("asked_variant_unavailable") => {
                    let v = note["variant"]
                        .as_str()
                        .or(ask.variant.as_deref())
                        .unwrap_or("?");
                    return Error::Kindling(format!(
                        "{model}: variant `{v}` is unavailable on {class}"
                    ));
                }
                Some("unknown_kv_dtype_in_ask") => {
                    let kv = note["kv_dtype"].as_str().unwrap_or("?");
                    return Error::Kindling(format!("{model}: unknown kv_dtype `{kv}`"));
                }
                Some("asked_kv_below_min_kv") => {
                    let kv = note["kv_dtype"].as_str().unwrap_or("?");
                    let min = note["min_kv"].as_str().unwrap_or("?");
                    return Error::Kindling(format!(
                        "{model}: kv_dtype `{kv}` is below min_kv `{min}`"
                    ));
                }
                Some("invalid_slots_in_ask") => {
                    let s = &note["slots"];
                    let max = &note["max_slots"];
                    return Error::Kindling(format!("{model}: invalid slots {s} (max {max})"));
                }
                Some(
                    "asked_slots_below_floor" | "asked_point_below_floor" | "asked_kv_below_floor",
                ) => {
                    return Error::Kindling(format!(
                        "{model}: asked settings fall below the context floor on {class}"
                    ));
                }
                _ => {}
            }
        }
        for note in notes {
            if !matches_ask(note) {
                continue;
            }
            if note["kind"].as_str() == Some("upgrade_tesserax") {
                let gate = note["min_tesserax"].as_str().unwrap_or("newer");
                let have = note["have"].as_str().unwrap_or("unknown");
                return Error::Kindling(format!(
                    "{model} needs tesserax {gate} and this is tesserax {have}: upgrade tesserax"
                ));
            }
        }
        for note in notes {
            if !matches_ask(note) {
                continue;
            }
            if note["kind"].as_str() == Some("missing_multinode_size") {
                let nodes = note["nodes"].as_u64().unwrap_or(0);
                return Error::Kindling(format!(
                    "{model}: no measured per-rank size for {nodes}x on {class}"
                ));
            }
        }
    }
    let room = raw["machine"]["room_bytes"].as_f64().unwrap_or(0.0) / 1e9;
    Error::Kindling(format!("{model} does not fit {class} ({room:.1} GB room)"))
}

/// Validates a remote overlay document against standalone safety rules.
pub(crate) fn check_overlay(doc: &Value, source: &str) -> Result<(), Error> {
    let Some(backends) = doc.get("overlays").and_then(Value::as_object) else {
        return Ok(());
    };
    for node in backends.values() {
        check_node(node, source)?;
    }
    Ok(())
}

fn check_node(node: &Value, source: &str) -> Result<(), Error> {
    let Some(map) = node.as_object() else {
        return Ok(());
    };
    check_patch(map, source)?;
    if let Some(scoped) = map.get("scoped").and_then(Value::as_array) {
        for item in scoped {
            if let Some(sm) = item.as_object() {
                check_patch(sm, source)?;
            }
        }
    }
    if let Some(children) = map.get("overlays").and_then(Value::as_object) {
        for child in children.values() {
            check_node(child, source)?;
        }
    }
    Ok(())
}

fn check_patch(map: &Map<String, Value>, source: &str) -> Result<(), Error> {
    if map.contains_key("script") || map.contains_key("module") || map.contains_key("names") {
        return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
    }
    if let Some(weights) = map.get("weights").and_then(Value::as_object) {
        if weights.get("path").is_some_and(|v| !v.is_null()) {
            return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
        }
        if let Some(hf) = weights.get("hf")
            && !hf.is_null()
            && !hf.as_str().is_some_and(crate::live::pin)
        {
            return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
        }
        if let Some(file) = weights.get("file")
            && !file.is_null()
            && !file
                .as_str()
                .is_some_and(|s| !s.is_empty() && crate::safe_path(s))
        {
            return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
        }
        if let Some(magnet) = weights.get("magnet")
            && !magnet.is_null()
            && !magnet.as_str().is_some_and(|s| s.starts_with("magnet:?"))
        {
            return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
        }
        if let Some(revision) = weights.get("revision")
            && !revision.is_null()
            && revision.as_str().is_none()
        {
            return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
        }
        if let Some(extra) = weights.get("extra").and_then(Value::as_object) {
            let mut parsed = BTreeMap::new();
            for (k, v) in extra {
                if v.is_null() {
                    continue;
                }
                let Some(s) = v.as_str() else {
                    return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
                };
                parsed.insert(k.clone(), s.to_string());
            }
            if !crate::safe_extras(&parsed) {
                return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
            }
        }
        if let Some(extra_magnets) = weights.get("extra_magnets").and_then(Value::as_object) {
            let mut parsed = BTreeMap::new();
            for (k, v) in extra_magnets {
                if v.is_null() {
                    continue;
                }
                let Some(s) = v.as_str() else {
                    return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
                };
                parsed.insert(k.clone(), s.to_string());
            }
            if !crate::safe_extra_magnets(&parsed) {
                return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
            }
        }
    }
    if let Some(serve) = map.get("serve").and_then(Value::as_object) {
        for (k, v) in serve {
            if v.is_null() {
                continue;
            }
            let Some(tv) = json_to_toml(v) else {
                return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
            };
            if !crate::safe_serve_entry(k, &tv) {
                return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
            }
        }
    }
    if let Some(comps) = map.get("components").and_then(Value::as_object) {
        for rungs in comps.values().filter_map(Value::as_object) {
            for rung in rungs.values().filter_map(Value::as_object) {
                check_patch(rung, source)?;
            }
        }
    }
    Ok(())
}
