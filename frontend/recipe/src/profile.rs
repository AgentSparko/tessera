//! Named recipe profiles, hardware filters, and effective config rendering.

use crate::{Error, Recipe, Weights};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

const GIB: f64 = (1u64 << 30) as f64;

/// Machine facts checked against a profile's [`Filter`].
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Host {
    pub backend: String,
    pub arch: String,
    pub device: String,
    pub gpus: u32,
    pub vram_bytes: u64,
    pub host_bytes: u64,
    pub integrated: bool,
}

impl Host {
    /// Device VRAM per GPU in GiB.
    pub fn vram_gib(&self) -> f64 {
        self.vram_bytes as f64 / GIB
    }

    /// Total host RAM in GiB.
    pub fn host_gib(&self) -> f64 {
        self.host_bytes as f64 / GIB
    }
}

/// Hardware filter deciding whether a profile fits a host.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Filter {
    /// Required backend name, e.g. `"cuda"`, `"rocm"`, `"metal"`, `"host"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// Architecture glob pattern, e.g. `"sm_120*"`, `"sm_121"`, `"apple9"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Device name glob pattern, e.g. `"*PRO 6000*"`, `"*GB10*"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// Exact required GPU/rank count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    /// Minimum required GPU/rank count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gpus: Option<u32>,
    /// Maximum allowed GPU/rank count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gpus: Option<u32>,
    /// Minimum per-GPU VRAM in GiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_vram_gib: Option<f64>,
    /// Maximum per-GPU VRAM in GiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vram_gib: Option<f64>,
    /// Minimum total host RAM in GiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_host_gib: Option<f64>,
    /// Whether the device must share host memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrated: Option<bool>,
}

impl Filter {
    /// Lists every predicate `host` fails. Empty means match.
    pub fn mismatches(&self, host: &Host) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(want) = &self.backend
            && !host.backend.eq_ignore_ascii_case(want)
        {
            out.push(format!("backend: need {want}, got {}", host.backend));
        }
        if let Some(want) = &self.arch
            && !glob_match(want, &host.arch)
        {
            out.push(format!("arch: need {want}, got {}", host.arch));
        }
        if let Some(want) = &self.device
            && !glob_match(want, &host.device)
        {
            out.push(format!("device: need {want}, got {}", host.device));
        }
        if let Some(want) = self.gpus
            && host.gpus != want
        {
            out.push(format!("gpus: need {want}, got {}", host.gpus));
        }
        if let Some(want) = self.min_gpus
            && host.gpus < want
        {
            out.push(format!("min_gpus: need >= {want}, got {}", host.gpus));
        }
        if let Some(want) = self.max_gpus
            && host.gpus > want
        {
            out.push(format!("max_gpus: need <= {want}, got {}", host.gpus));
        }
        if let Some(want) = self.min_vram_gib {
            let got = host.vram_gib();
            if got + 1e-6 < want {
                out.push(format!("min_vram_gib: need >= {want:.1}, got {got:.1}"));
            }
        }
        if let Some(want) = self.max_vram_gib {
            let got = host.vram_gib();
            if got - 1e-6 > want {
                out.push(format!("max_vram_gib: need <= {want:.1}, got {got:.1}"));
            }
        }
        if let Some(want) = self.min_host_gib {
            let got = host.host_gib();
            if got + 1e-6 < want {
                out.push(format!("min_host_gib: need >= {want:.1}, got {got:.1}"));
            }
        }
        if let Some(want) = self.integrated
            && host.integrated != want
        {
            out.push(format!("integrated: need {want}, got {}", host.integrated));
        }
        out
    }

    /// Whether `host` satisfies every field in `self`.
    pub fn matches(&self, host: &Host) -> bool {
        self.mismatches(host).is_empty()
    }

    /// Tie-breaking rank: constrained fields, GPU target, minimum VRAM MiB.
    pub fn specificity(&self) -> (usize, u32, u64) {
        let count = usize::from(self.backend.is_some())
            + usize::from(self.arch.is_some())
            + usize::from(self.device.is_some())
            + usize::from(self.gpus.is_some())
            + usize::from(self.min_gpus.is_some())
            + usize::from(self.max_gpus.is_some())
            + usize::from(self.min_vram_gib.is_some())
            + usize::from(self.max_vram_gib.is_some())
            + usize::from(self.min_host_gib.is_some())
            + usize::from(self.integrated.is_some());
        let gpus = self.gpus.or(self.min_gpus).unwrap_or(0);
        let vram_mib = self
            .min_vram_gib
            .map(|g| (g.max(0.0) * 1024.0).round() as u64)
            .unwrap_or(0);
        (count, gpus, vram_mib)
    }

    /// True when no predicate is set.
    pub fn is_empty(&self) -> bool {
        self.specificity().0 == 0
    }
}

/// Optional weight fields overridden by a profile.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WeightsOverride {
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub hf: Option<String>,
    #[serde(default)]
    pub magnet: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
    #[serde(default)]
    pub extra_magnets: BTreeMap<String, String>,
    #[serde(default)]
    pub width: Option<u32>,
}

/// Optional `[draft]` fields overridden by a profile.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProfileDraft {
    /// Partial `[draft.lower]` override merged onto base `[draft.lower]`.
    #[serde(default)]
    pub lower: Option<toml::Table>,
}

/// One named override block under `[profile.<name>]`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Short summary for this profile.
    #[serde(default)]
    pub about: Option<String>,
    /// Hardware filter deciding whether this profile fits a host.
    #[serde(default)]
    pub filter: Option<Filter>,
    /// Optional weight overrides.
    #[serde(default)]
    pub weights: Option<WeightsOverride>,
    /// Replacement weight-name rules file.
    #[serde(default)]
    pub names: Option<PathBuf>,
    /// Replacement wasm module path.
    #[serde(default)]
    pub module: Option<PathBuf>,
    /// Replacement step script path.
    #[serde(default)]
    pub script: Option<PathBuf>,
    /// Partial `[lower]` override merged onto base `[lower]`.
    #[serde(default)]
    pub lower: Option<toml::Table>,
    /// Partial `[draft]` override merged onto base `[draft]`.
    #[serde(default)]
    pub draft: Option<ProfileDraft>,
    /// `[serve]` overrides merged key-wise onto base `[serve]`.
    #[serde(default)]
    pub serve: toml::Table,
    /// Serve flag keys to remove from base `[serve]`.
    #[serde(default)]
    pub unset: Vec<String>,
    /// `[config]` overrides deep-merged onto base `[config]`.
    #[serde(default)]
    pub config: toml::Table,
}

/// How the active profile was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// Base recipe used directly.
    Base,
    /// Selected explicitly via `--profile <name>`.
    Explicit,
    /// Matched automatically by profile `filter`.
    Auto,
    /// Selected via `default_profile`.
    Default,
}

/// Effective resolved recipe plus profile selection metadata.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub recipe: Recipe,
    pub profile: Option<String>,
    pub selection: Selection,
    pub filter: Option<Filter>,
    pub mismatches: Vec<String>,
}

/// Case-insensitive wildcard matcher supporting `*`.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<u8> = pattern
        .as_bytes()
        .iter()
        .map(u8::to_ascii_lowercase)
        .collect();
    let t: Vec<u8> = text.as_bytes().iter().map(u8::to_ascii_lowercase).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Applies `profile` overrides onto `base`, returning a flat resolved [`Recipe`].
pub(crate) fn apply(base: &Recipe, name: &str, prof: &Profile) -> Result<Recipe, Error> {
    let mut out = base.clone();
    out.active_profile = Some(name.to_string());
    out.profile.clear();
    out.default_profile = None;

    if let Some(about) = &prof.about {
        out.about = Some(about.clone());
    }
    if let Some(names) = &prof.names {
        out.names = Some(names.clone());
    }
    if let Some(module) = &prof.module {
        out.module = Some(module.clone());
    }
    if let Some(script) = &prof.script {
        out.script = Some(script.clone());
    }
    if let Some(w) = &prof.weights {
        merge_weights(&mut out.weights, w);
    }
    if let Some(overlay) = &prof.lower {
        out.lower = Some(merge_lower(out.lower.as_ref(), overlay, name)?);
        if overlay.get("pins").and_then(|p| p.get("kept")).is_some() {
            out.names_kept = true;
        }
    }
    if let Some(overlay) = prof.draft.as_ref().and_then(|d| d.lower.as_ref()) {
        let base_dl = out.draft.as_ref().and_then(|d| d.lower.as_ref());
        let merged = merge_lower(base_dl, overlay, name)?;
        crate::check_draft_lower(Some(&merged))?;
        out.draft.get_or_insert_default().lower = Some(merged);
    }
    for key in &prof.unset {
        let normalized = key.replace('-', "_");
        out.serve.remove(key);
        out.serve.remove(&normalized);
    }
    for (k, v) in &prof.serve {
        out.serve.insert(k.clone(), v.clone());
    }
    merge_toml_table(&mut out.config, &prof.config);
    Ok(out)
}

/// Resolves which profile applies for optional explicit name and [`Host`].
pub(crate) fn resolve(
    recipe: &Recipe,
    explicit: Option<&str>,
    host: Option<&Host>,
) -> Result<Resolved, Error> {
    if let Some(name) = explicit {
        let prof = lookup(recipe, name)?;
        let resolved = apply(recipe, name, prof)?;
        let mismatches = match (&prof.filter, host) {
            (Some(f), Some(h)) => f.mismatches(h),
            _ => Vec::new(),
        };
        return Ok(Resolved {
            recipe: resolved,
            profile: Some(name.to_string()),
            selection: Selection::Explicit,
            filter: prof.filter.clone(),
            mismatches,
        });
    }
    if recipe.profile.is_empty() {
        return Ok(Resolved {
            recipe: recipe.clone(),
            profile: None,
            selection: Selection::Base,
            filter: None,
            mismatches: Vec::new(),
        });
    }
    let has_filters = recipe
        .profile
        .values()
        .any(|p| p.filter.as_ref().is_some_and(|f| !f.is_empty()));
    if let Some(h) = host
        && has_filters
    {
        let mut matched: Vec<(&str, &Profile, (usize, u32, u64))> = Vec::new();
        for (name, prof) in &recipe.profile {
            let Some(f) = prof.filter.as_ref().filter(|f| !f.is_empty()) else {
                continue;
            };
            if f.matches(h) {
                matched.push((name.as_str(), prof, f.specificity()));
            }
        }
        if !matched.is_empty() {
            let best_rank = matched.iter().map(|m| m.2).max().unwrap();
            let winners: Vec<_> = matched.into_iter().filter(|m| m.2 == best_rank).collect();
            if winners.len() > 1 {
                let names: Vec<&str> = winners.into_iter().map(|m| m.0).collect();
                return Err(Error::Profile(format!(
                    "multiple profiles match this machine ({}): pass --profile <name>",
                    names.join(", ")
                )));
            }
            let (name, prof, _) = winners[0];
            return Ok(Resolved {
                recipe: apply(recipe, name, prof)?,
                profile: Some(name.to_string()),
                selection: Selection::Auto,
                filter: prof.filter.clone(),
                mismatches: Vec::new(),
            });
        }
        if let Some(def) = &recipe.default_profile {
            let prof = lookup(recipe, def)?;
            let mismatches = prof
                .filter
                .as_ref()
                .map(|f| f.mismatches(h))
                .unwrap_or_default();
            return Ok(Resolved {
                recipe: apply(recipe, def, prof)?,
                profile: Some(def.clone()),
                selection: Selection::Default,
                filter: prof.filter.clone(),
                mismatches,
            });
        }
        let mut reasons = Vec::new();
        for (name, prof) in &recipe.profile {
            let why = prof
                .filter
                .as_ref()
                .map(|f| f.mismatches(h).join("; "))
                .unwrap_or_else(|| "no filter".into());
            reasons.push(format!("{name} ({why})"));
        }
        return Err(Error::Profile(format!(
            "no profile in {} matches this machine: {}; pass --profile <name> to override",
            recipe.name,
            reasons.join(", ")
        )));
    }
    if let Some(def) = &recipe.default_profile {
        let prof = lookup(recipe, def)?;
        return Ok(Resolved {
            recipe: apply(recipe, def, prof)?,
            profile: Some(def.clone()),
            selection: Selection::Default,
            filter: prof.filter.clone(),
            mismatches: Vec::new(),
        });
    }
    Ok(Resolved {
        recipe: recipe.clone(),
        profile: None,
        selection: Selection::Base,
        filter: None,
        mismatches: Vec::new(),
    })
}

fn lookup<'a>(recipe: &'a Recipe, name: &str) -> Result<&'a Profile, Error> {
    if let Some(prof) = recipe.profile.get(name) {
        return Ok(prof);
    }
    if recipe.profile.is_empty() {
        return Err(Error::Profile(format!(
            "unknown profile {name:?} in {}",
            recipe.name
        )));
    }
    let avail: Vec<&str> = recipe.profile.keys().map(String::as_str).collect();
    Err(Error::Profile(format!(
        "unknown profile {name:?} in {}: available profiles are {}",
        recipe.name,
        avail.join(", ")
    )))
}

fn merge_weights(base: &mut Weights, over: &WeightsOverride) {
    if over.path.is_some() {
        base.path = over.path.clone();
        if over.hf.is_none() {
            base.hf = None;
        }
        if over.magnet.is_none() {
            base.magnet = None;
        }
    }
    if over.hf.is_some() {
        base.hf = over.hf.clone();
        if over.path.is_none() {
            base.path = None;
        }
    }
    if over.magnet.is_some() {
        base.magnet = over.magnet.clone();
        if over.path.is_none() {
            base.path = None;
        }
    }
    if over.revision.is_some() {
        base.revision = over.revision.clone();
    }
    if over.file.is_some() {
        base.file = over.file.clone();
    }
    if over.width.is_some() {
        base.width = over.width;
    }
    for (k, v) in &over.extra {
        base.extra.insert(k.clone(), v.clone());
    }
    for (k, v) in &over.extra_magnets {
        base.extra_magnets.insert(k.clone(), v.clone());
    }
}

fn merge_lower(
    base: Option<&tessera_engine::Recipe>,
    overlay: &toml::Table,
    name: &str,
) -> Result<tessera_engine::Recipe, Error> {
    let mut base_json = serde_json::to_value(base.cloned().unwrap_or_default())
        .map_err(|e| Error::Profile(format!("profile {name}: {e}")))?;
    let over_json = serde_json::to_value(overlay)
        .map_err(|e| Error::Profile(format!("profile {name}: {e}")))?;
    merge_json(&mut base_json, &over_json);
    serde_json::from_value(base_json)
        .map_err(|e| Error::Profile(format!("profile {name} [lower]: {e}")))
}

fn merge_json(base: &mut serde_json::Value, over: &serde_json::Value) {
    match (base, over) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                if let Some(existing) = b.get_mut(k) {
                    merge_json(existing, v);
                } else {
                    b.insert(k.clone(), v.clone());
                }
            }
        }
        (slot, val) => *slot = val.clone(),
    }
}

fn merge_toml_table(base: &mut toml::Table, over: &toml::Table) {
    for (k, v) in over {
        match (base.get_mut(k), v) {
            (Some(toml::Value::Table(bt)), toml::Value::Table(ot)) => merge_toml_table(bt, ot),
            _ => {
                base.insert(k.clone(), v.clone());
            }
        }
    }
}

/// Renders a resolved [`Recipe`] as standalone valid TOML.
pub(crate) fn effective_toml(recipe: &Recipe) -> Result<String, Error> {
    let mut root = toml::Table::new();
    root.insert("name".into(), toml::Value::String(recipe.name.clone()));
    if let Some(about) = &recipe.about {
        root.insert("about".into(), toml::Value::String(about.clone()));
    }
    if let Some(names) = &recipe.names {
        root.insert(
            "names".into(),
            toml::Value::String(names.display().to_string()),
        );
    }
    if let Some(module) = &recipe.module {
        root.insert(
            "module".into(),
            toml::Value::String(module.display().to_string()),
        );
    }
    if let Some(script) = &recipe.script {
        root.insert(
            "script".into(),
            toml::Value::String(script.display().to_string()),
        );
    }
    let mut weights = toml::Table::new();
    if let Some(path) = &recipe.weights.path {
        weights.insert(
            "path".into(),
            toml::Value::String(path.display().to_string()),
        );
    }
    if let Some(hf) = &recipe.weights.hf {
        weights.insert("hf".into(), toml::Value::String(hf.clone()));
    }
    if let Some(magnet) = &recipe.weights.magnet {
        weights.insert("magnet".into(), toml::Value::String(magnet.clone()));
    }
    if let Some(revision) = &recipe.weights.revision {
        weights.insert("revision".into(), toml::Value::String(revision.clone()));
    }
    if let Some(file) = &recipe.weights.file {
        weights.insert("file".into(), toml::Value::String(file.clone()));
    }
    if let Some(width) = recipe.weights.width {
        weights.insert("width".into(), toml::Value::Integer(width as i64));
    }
    if !recipe.weights.extra.is_empty() {
        let mut extra = toml::Table::new();
        for (k, v) in &recipe.weights.extra {
            extra.insert(k.clone(), toml::Value::String(v.clone()));
        }
        weights.insert("extra".into(), toml::Value::Table(extra));
    }
    if !recipe.weights.extra_magnets.is_empty() {
        let mut extra_magnets = toml::Table::new();
        for (k, v) in &recipe.weights.extra_magnets {
            extra_magnets.insert(k.clone(), toml::Value::String(v.clone()));
        }
        weights.insert("extra_magnets".into(), toml::Value::Table(extra_magnets));
    }
    root.insert("weights".into(), toml::Value::Table(weights));
    if let Some(lower) = &recipe.lower {
        let diff = lower_diff(lower)?;
        if !diff.is_empty() {
            root.insert("lower".into(), toml::Value::Table(diff));
        }
    }
    if let Some(draft_lower) = recipe.draft.as_ref().and_then(|d| d.lower.as_ref()) {
        let mut draft = toml::Table::new();
        draft.insert("lower".into(), toml::Value::Table(lower_diff(draft_lower)?));
        root.insert("draft".into(), toml::Value::Table(draft));
    }
    if !recipe.serve.is_empty() {
        root.insert("serve".into(), toml::Value::Table(recipe.serve.clone()));
    }
    if !recipe.config.is_empty() {
        root.insert("config".into(), toml::Value::Table(recipe.config.clone()));
    }
    toml::to_string_pretty(&root).map_err(|e| Error::Profile(e.to_string()))
}

/// Only emits `[lower]` entries that differ from `tessera_engine::Recipe::default()`.
fn lower_diff(lower: &tessera_engine::Recipe) -> Result<toml::Table, Error> {
    let cur = serde_json::to_value(lower).map_err(|e| Error::Profile(e.to_string()))?;
    let def = serde_json::to_value(tessera_engine::Recipe::default())
        .map_err(|e| Error::Profile(e.to_string()))?;
    let mut out = toml::Table::new();
    if let (serde_json::Value::Object(cm), serde_json::Value::Object(dm)) = (cur, def) {
        for (k, v) in cm {
            if dm.get(&k) == Some(&v) {
                continue;
            }
            if let Some(tv) = json_to_toml(&v) {
                out.insert(k, tv);
            }
        }
    }
    Ok(out)
}

pub(crate) fn json_to_toml(v: &serde_json::Value) -> Option<toml::Value> {
    match v {
        serde_json::Value::Null => None,
        serde_json::Value::Bool(b) => Some(toml::Value::Boolean(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(toml::Value::Integer(i))
            } else {
                n.as_f64().map(toml::Value::Float)
            }
        }
        serde_json::Value::String(s) => Some(toml::Value::String(s.clone())),
        serde_json::Value::Array(items) => Some(toml::Value::Array(
            items.iter().filter_map(json_to_toml).collect(),
        )),
        serde_json::Value::Object(map) => {
            let mut tbl = toml::Table::new();
            for (k, val) in map {
                if let Some(tv) = json_to_toml(val) {
                    tbl.insert(k.clone(), tv);
                }
            }
            Some(toml::Value::Table(tbl))
        }
    }
}
