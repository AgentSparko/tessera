//! Schema v2 model definitions, overlay documents, and QuickJS resolution.

use crate::profile::json_to_toml;
use crate::{Error, Recipe, Source, io};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use tessera_script::{Limits, Script};

const UNSAFE_OVERLAY: &str = "remote overlay sets disallowed local path, extra, or serve option";
const PATCH_KEYS: &[&str] = &["weights", "lower", "draft", "serve", "config"];

/// Device architectures whose GPU shares host memory (mirrors `resolve.js`).
const UNIFIED_ARCHES: &[&str] = &["sm_121", "gfx1151"];

/// Whether `backend` and `arch` share host memory by default.
pub fn shares_host_memory(backend: &str, arch: &str) -> bool {
    matches!(backend, "metal" | "host") || UNIFIED_ARCHES.contains(&arch)
}

thread_local! {
    static VM: RefCell<Option<Script>> = const { RefCell::new(None) };
}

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
    let input = serde_json::to_value(input).map_err(|e| Error::V2(e.to_string()))?;
    let out = VM.with(|cell| {
        let mut slot = cell.borrow_mut();
        let script = match slot.as_mut() {
            Some(s) => s,
            None => {
                let loaded = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default())
                    .map_err(|e| Error::V2(e.to_string()))?;
                slot.insert(loaded)
            }
        };
        match script.call(name, &input, &mut []) {
            Ok(v) => Ok(v),
            Err(e) => {
                *slot = None;
                Err(Error::V2(e.to_string()))
            }
        }
    })?;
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

/// Whether `path` is a JSON file declaring `"kind": "model"`.
pub fn is_model_file(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v.get("kind")?.as_str().map(|k| k == "model"))
        .unwrap_or(false)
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

/// Opens a local or `git+` schema v2 model bundle.
pub fn open_source(source: &str, cache: Option<&Path>) -> Result<Option<Bundle>, Error> {
    if !source.starts_with("git+") && !source.contains("://") {
        return open_local(Path::new(source));
    }
    let parsed = Source::parse(source)?;
    let remote = matches!(parsed, Source::Git { .. });
    let dir = parsed.resolve(cache)?;
    let Some(mut bundle) = open_local(&dir)? else {
        return Ok(None);
    };
    if remote {
        bundle.remote = true;
        bundle.source = source.to_string();
        check_model(&bundle.model, source)?;
        for ov in &mut bundle.overlays {
            ov.remote = true;
            check_overlay(&ov.doc, source)?;
        }
    }
    Ok(Some(bundle))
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
    if bundle.remote {
        check_model(&bundle.model, &bundle.source)?;
    }
    let mut overlays = Vec::with_capacity(bundle.overlays.len() + extra.len());
    let mut has_local = !bundle.remote;
    let mut has_remote = bundle.remote;
    for ov in bundle.overlays.iter().chain(extra.iter()) {
        if ov.remote {
            check_overlay(&ov.doc, &bundle.source)?;
            has_remote = true;
        } else {
            has_local = true;
        }
        overlays.push(ov.doc.clone());
    }
    let input = json!({
        "model": bundle.model,
        "overlays": overlays,
        "machine": machine,
        "ask": ask,
    });
    let raw: Value = call_js("resolve", &input)?;
    let recipe = match raw.get("chosen").and_then(|c| c.get("recipe")) {
        Some(val) if val.is_object() => {
            let r = recipe_from_json(val, &bundle.dir, bundle.remote)?;
            if !has_local {
                crate::kindling::check_standalone(&r, &bundle.source)?;
            } else if has_remote {
                check_remote_resolved(bundle, extra, &raw)?;
            }
            Some(r)
        }
        _ => None,
    };
    Ok(Output { raw, recipe })
}

fn merge_value(dst: &mut Value, patch: &Value) {
    let (Some(dm), Some(pm)) = (dst.as_object_mut(), patch.as_object()) else {
        *dst = patch.clone();
        return;
    };
    for (k, v) in pm {
        if v.is_null() {
            dm.remove(k);
        } else if v.is_object()
            && let Some(cur) = dm.get_mut(k)
            && cur.is_object()
        {
            merge_value(cur, v);
        } else {
            dm.insert(k.clone(), v.clone());
        }
    }
}

fn apply_remote_patch(recipe: &mut Map<String, Value>, patch: &Value) {
    for &key in PATCH_KEYS {
        let Some(val) = patch.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        if let Some(cur) = recipe.get_mut(key) {
            merge_value(cur, val);
        } else {
            recipe.insert(key.into(), val.clone());
        }
    }
}

fn find_model_layer<'a>(model: &'a Value, path: &str) -> Option<&'a Value> {
    if path == "base" {
        return model.get("base");
    }
    if let Some(name) = path.strip_prefix("variants/") {
        return model
            .get("variants")?
            .as_array()?
            .iter()
            .find(|v| v.get("name").and_then(Value::as_str) == Some(name));
    }
    let (comp, rung) = path.strip_prefix("components/")?.split_once('/')?;
    model
        .get("components")?
        .as_array()?
        .iter()
        .find(|c| c.get("name").and_then(Value::as_str) == Some(comp))?
        .get("ladder")?
        .as_array()?
        .iter()
        .find(|r| r.get("name").and_then(Value::as_str) == Some(rung))
}

fn find_overlay_layer<'a>(doc: &'a Value, path: &str) -> Option<&'a Value> {
    let mut parts = path.split('/');
    let mut cur = doc.get("overlays")?.get(parts.next()?)?;
    for seg in parts {
        if let Some(idx) = seg
            .strip_prefix("scoped[")
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|s| s.parse::<usize>().ok())
        {
            cur = cur.get("scoped")?.as_array()?.get(idx)?;
        } else {
            cur = cur.get("overlays")?.get(seg)?;
        }
    }
    Some(cur)
}

fn check_remote_resolved(bundle: &Bundle, extra: &[OverlayDoc], raw: &Value) -> Result<(), Error> {
    let chosen = &raw["chosen"];
    let Some(layers) = chosen.get("layers").and_then(Value::as_array) else {
        return Ok(());
    };
    let remote_ovs: Vec<(String, &Value)> = bundle
        .overlays
        .iter()
        .chain(extra.iter())
        .enumerate()
        .filter(|(_, ov)| ov.remote)
        .map(|(i, ov)| {
            let label = ov
                .doc
                .get("_label")
                .or_else(|| ov.doc.get("source"))
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| {
                    if i == 0 {
                        "overlays".into()
                    } else {
                        format!("overlays[{i}]")
                    }
                });
            (label, &ov.doc)
        })
        .collect();
    let mut merged = Map::new();
    let id = bundle.model_id().unwrap_or(&bundle.source);
    merged.insert("name".into(), Value::String(id.into()));
    merged.insert("weights".into(), json!({}));
    let mut any = false;
    for layer in layers {
        let (Some(doc), Some(path)) = (layer["doc"].as_str(), layer["path"].as_str()) else {
            continue;
        };
        if doc == "model" {
            if bundle.remote
                && let Some(patch) = find_model_layer(&bundle.model, path)
            {
                apply_remote_patch(&mut merged, patch);
                any = true;
            }
            continue;
        }
        for (label, ov_doc) in &remote_ovs {
            if label == doc
                && let Some(patch) = find_overlay_layer(ov_doc, path)
            {
                apply_remote_patch(&mut merged, patch);
                if let Some(comps) = patch.get("components").and_then(Value::as_object)
                    && let Some(sel) = chosen.get("components").and_then(Value::as_object)
                {
                    for (cname, cval) in sel {
                        if let Some(rung) = cval.get("rung").and_then(Value::as_str)
                            && let Some(rp) = comps.get(cname).and_then(|m| m.get(rung))
                        {
                            apply_remote_patch(&mut merged, rp);
                        }
                    }
                }
                any = true;
            }
        }
    }
    if any {
        let r = recipe_from_json(&Value::Object(merged), &bundle.dir, true)?;
        crate::kindling::check_standalone(&r, &bundle.source)?;
    }
    Ok(())
}

/// Converts a flat v2 recipe JSON object into [`Recipe`].
fn recipe_from_json(value: &Value, dir: &Path, remote: bool) -> Result<Recipe, Error> {
    let names_kept = value
        .get("lower")
        .and_then(|l| l.get("pins"))
        .and_then(|p| p.get("kept"))
        .is_some_and(|v| !v.is_null());
    let toml_val =
        json_to_toml(value).ok_or_else(|| Error::V2("resolved recipe is empty".into()))?;
    let mut recipe: Recipe = toml_val
        .try_into()
        .map_err(|e: toml::de::Error| Error::Toml(dir.join("recipe.toml"), Box::new(e)))?;
    recipe.names_kept = names_kept;
    crate::check_draft_lower(recipe.draft.as_ref().and_then(|d| d.lower.as_ref()))?;
    recipe.dir = match dir.as_os_str().is_empty() {
        true => PathBuf::from("."),
        false => dir.to_path_buf(),
    };
    recipe.remote = remote;
    Ok(recipe)
}

/// Unwraps the chosen [`Recipe`] or returns an actionable error.
pub fn require_recipe(out: &Output, model: &str, ask: &Ask) -> Result<Recipe, Error> {
    if let Some(recipe) = &out.recipe {
        if !ask.components.is_empty()
            && let Some(err) = component_ask_error(&out.raw, model)
        {
            return Err(err);
        }
        return Ok(recipe.clone());
    }
    Err(no_fit_error(&out.raw, model, ask))
}

fn component_ask_error(raw: &Value, model: &str) -> Option<Error> {
    let chosen_var = raw["chosen"]["variant"].as_str()?;
    let class = raw["machine"]["class"].as_str().unwrap_or("unknown");
    for note in raw["notes"].as_array()? {
        if note["variant"].as_str() != Some(chosen_var) {
            continue;
        }
        let c = note["component"].as_str().unwrap_or("?");
        match note["kind"].as_str() {
            Some("unknown_component_in_ask") => {
                return Some(Error::Kindling(format!("{model}: unknown component `{c}`")));
            }
            Some("unknown_component_rung_in_ask") => {
                let r = note["rung"].as_str().unwrap_or("?");
                return Some(Error::Kindling(format!(
                    "{model}: component `{c}` has no rung `{r}`"
                )));
            }
            Some("required_component_cannot_be_none") => {
                return Some(Error::Kindling(format!(
                    "{model}: component `{c}` is required and cannot be `none`"
                )));
            }
            Some("asked_component_does_not_fit") => {
                let r = note["rung"].as_str().unwrap_or("?");
                return Some(Error::Kindling(format!(
                    "{model}: component `{c}={r}` does not fit on {class}"
                )));
            }
            _ => {}
        }
    }
    None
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
            if note["kind"].as_str() == Some("upgrade_tesserax") {
                let gate = note["min_tesserax"].as_str().unwrap_or("newer");
                let have = note["have"]
                    .as_str()
                    .or_else(|| raw["machine"]["tesserax"].as_str())
                    .unwrap_or("unknown");
                return Error::Kindling(format!(
                    "{model} needs tesserax {gate} and this is tesserax {have}: upgrade tesserax"
                ));
            }
        }
        let variant_hit_overlay_gap = ask.variant.is_none()
            || notes.iter().any(|n| {
                matches_ask(n)
                    && matches!(
                        n["kind"].as_str(),
                        Some("missing_multinode_size" | "missing_size")
                    )
            });
        if variant_hit_overlay_gap
            && let Some(note) = notes
                .iter()
                .find(|n| n["kind"].as_str() == Some("overlay_skipped_tesserax"))
        {
            let gate = note["min_tesserax"].as_str().unwrap_or("newer");
            let have = raw["machine"]["tesserax"].as_str().unwrap_or("unknown");
            let path = note["path"].as_str().unwrap_or("overlay");
            return Error::Kindling(format!(
                "{model} needs tesserax {gate} for {path} on {class} and this is tesserax {have}: upgrade tesserax"
            ));
        }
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

fn check_keys(val: &Value, source: &str) -> Result<(), Error> {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(k.as_str(), "__proto__" | "constructor" | "prototype") {
                    return Err(Error::Source(source.into(), UNSAFE_OVERLAY));
                }
                check_keys(v, source)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                check_keys(item, source)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Validates a remote v2 model document against standalone safety rules.
pub(crate) fn check_model(doc: &Value, source: &str) -> Result<(), Error> {
    check_keys(doc, source)?;
    let fail = || Error::Source(source.into(), UNSAFE_OVERLAY);
    if let Some(base) = doc.get("base")
        && !base.is_null()
    {
        check_patch(base.as_object().ok_or_else(fail)?, source)?;
    }
    if let Some(variants) = doc.get("variants").and_then(Value::as_array) {
        for variant in variants {
            if let Some(map) = variant.as_object() {
                check_patch(map, source)?;
            }
        }
    }
    if let Some(comps) = doc.get("components").and_then(Value::as_array) {
        for comp in comps {
            if let Some(ladder) = comp.get("ladder").and_then(Value::as_array) {
                for rung in ladder {
                    if let Some(map) = rung.as_object() {
                        check_patch(map, source)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validates a remote overlay document against standalone safety rules.
pub(crate) fn check_overlay(doc: &Value, source: &str) -> Result<(), Error> {
    check_keys(doc, source)?;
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

fn check_config(val: &Value, source: &str) -> Result<(), Error> {
    let fail = || Error::Source(source.into(), UNSAFE_OVERLAY);
    let cfg = val.as_object().ok_or_else(fail)?;
    if !cfg.keys().all(|k| crate::safe_path(k)) {
        return Err(fail());
    }
    Ok(())
}

fn check_draft(val: &Value, source: &str) -> Result<(), Error> {
    let fail = || Error::Source(source.into(), UNSAFE_OVERLAY);
    let draft = val.as_object().ok_or_else(fail)?;
    if !draft.keys().all(|k| k == "lower") {
        return Err(fail());
    }
    if let Some(lower) = draft.get("lower")
        && !lower.is_null()
    {
        if !lower.is_object() {
            return Err(fail());
        }
        let tv = json_to_toml(lower).ok_or_else(fail)?;
        let parsed: tessera_engine::Recipe = tv.try_into().map_err(|_| fail())?;
        crate::check_draft_lower(Some(&parsed)).map_err(|_| fail())?;
    }
    Ok(())
}

fn check_weights(val: &Value, source: &str) -> Result<(), Error> {
    let fail = || Error::Source(source.into(), UNSAFE_OVERLAY);
    let weights = val.as_object().ok_or_else(fail)?;
    if weights.get("path").is_some_and(|v| !v.is_null()) {
        return Err(fail());
    }
    if let Some(hf) = weights.get("hf")
        && !hf.is_null()
        && !hf.as_str().is_some_and(crate::live::pin)
    {
        return Err(fail());
    }
    if let Some(file) = weights.get("file")
        && !file.is_null()
        && !file
            .as_str()
            .is_some_and(|s| !s.is_empty() && crate::safe_path(s))
    {
        return Err(fail());
    }
    if let Some(magnet) = weights.get("magnet")
        && !magnet.is_null()
        && !magnet.as_str().is_some_and(|s| s.starts_with("magnet:?"))
    {
        return Err(fail());
    }
    if let Some(revision) = weights.get("revision")
        && !revision.is_null()
        && revision.as_str().is_none()
    {
        return Err(fail());
    }
    for (key, check) in [
        (
            "extra",
            crate::safe_extras as fn(&BTreeMap<String, String>) -> bool,
        ),
        ("extra_magnets", crate::safe_extra_magnets),
    ] {
        let Some(raw) = weights.get(key) else {
            continue;
        };
        if raw.is_null() {
            continue;
        }
        let map = raw.as_object().ok_or_else(fail)?;
        let mut parsed = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (k, v) in map {
            if v.is_null() {
                continue;
            }
            if !seen.insert(k.replace('-', "_")) {
                return Err(fail());
            }
            let s = v.as_str().ok_or_else(fail)?;
            parsed.insert(k.clone(), s.to_string());
        }
        if !check(&parsed) {
            return Err(fail());
        }
    }
    Ok(())
}

fn check_patch(map: &Map<String, Value>, source: &str) -> Result<(), Error> {
    let fail = || Error::Source(source.into(), UNSAFE_OVERLAY);
    if map.contains_key("script") || map.contains_key("module") || map.contains_key("names") {
        return Err(fail());
    }
    if let Some(weights) = map.get("weights")
        && !weights.is_null()
    {
        check_weights(weights, source)?;
    }
    if let Some(serve) = map.get("serve")
        && !serve.is_null()
    {
        let mut seen = BTreeSet::new();
        for (k, v) in serve.as_object().ok_or_else(fail)? {
            if v.is_null() {
                continue;
            }
            if !seen.insert(k.replace('-', "_")) {
                return Err(fail());
            }
            let tv = json_to_toml(v).ok_or_else(fail)?;
            if !crate::safe_serve_entry(k, &tv) {
                return Err(fail());
            }
        }
    }
    if let Some(config) = map.get("config")
        && !config.is_null()
    {
        check_config(config, source)?;
    }
    if let Some(draft) = map.get("draft")
        && !draft.is_null()
    {
        check_draft(draft, source)?;
    }
    if let Some(comps) = map.get("components")
        && !comps.is_null()
    {
        for rungs in comps.as_object().ok_or_else(fail)?.values() {
            if rungs.is_null() {
                continue;
            }
            for rung in rungs.as_object().ok_or_else(fail)?.values() {
                if rung.is_null() {
                    continue;
                }
                check_patch(rung.as_object().ok_or_else(fail)?, source)?;
            }
        }
    }
    Ok(())
}
