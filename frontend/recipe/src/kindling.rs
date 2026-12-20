//! Recipes from the kindlingai/recipes repository.

use crate::catalog::{Needs, fetch};
use crate::{Error, Recipe, io};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Where the repository's files are served.
const RAW: &str = "https://raw.githubusercontent.com/kindlingai/recipes";

const NO_MODEL: &str = "name a model: kindling:<model>[:<backend>][:<N>x][@<ref>]";
const SELECTORS: &str = "give at most one backend and one <N>x count";
const BAD_REF: &str = "a ref holds letters, digits and . _ - /";
const NOT_ALONE: &str =
    "this recipe needs files beside recipe.toml: clone the repository and pass the folder";

/// `<model>[:<backend>][:<N>x][@<ref>]`.
#[derive(Debug, PartialEq)]
pub struct Spec {
    pub model: String,
    pub backend: Option<String>,
    pub count: Option<u64>,
    pub reference: String,
}

/// The machine a recipe must fit.
pub struct Machine<'a> {
    pub backend: &'a str,
    pub arch: &'a str,
    /// This build's release. `None` skips version gates.
    pub version: Option<&'a str>,
    /// Bytes that weights can fill.
    pub bytes: u64,
}

/// The repository's `index.json`.
#[derive(Debug, Deserialize)]
pub struct Index {
    recipes: Vec<Entry>,
}

/// One recipe folder.
#[derive(Debug, Deserialize)]
pub struct Entry {
    pub path: String,
    model: String,
    count: u64,
    status: String,
    kindling: Kindling,
}

#[derive(Debug, Deserialize)]
struct Kindling {
    tessera: Option<Tessera>,
}

#[derive(Debug, Deserialize)]
struct Tessera {
    backend: String,
    arch: Option<String>,
    auto_select: Option<bool>,
    #[serde(flatten)]
    needs: Needs,
}

impl Spec {
    /// Reads `text`, the value after `kindling:`.
    pub fn parse(text: &str) -> Result<Spec, Error> {
        let bad = |why| Error::Source(format!("kindling:{text}"), why);
        let (head, reference) = text.split_once('@').unwrap_or((text, "main"));
        let allowed = |b: u8| b.is_ascii_alphanumeric() || b"._-/".contains(&b);
        if reference.is_empty() || !reference.bytes().all(allowed) || !crate::safe_path(reference) {
            return Err(bad(BAD_REF));
        }
        let mut parts = head.split(':');
        let Some(model) = parts.next().filter(|m| !m.is_empty()) else {
            return Err(bad(NO_MODEL));
        };
        let mut spec = Spec {
            model: model.to_ascii_lowercase(),
            backend: None,
            count: None,
            reference: reference.into(),
        };
        for part in parts {
            let count = part.strip_suffix('x').and_then(|n| n.parse::<u64>().ok());
            let fresh = match count.filter(|n| *n >= 1) {
                Some(n) => spec.count.replace(n).is_none(),
                None => !part.is_empty() && spec.backend.replace(part.into()).is_none(),
            };
            if !fresh {
                return Err(bad(SELECTORS));
            }
        }
        Ok(spec)
    }
}

impl Index {
    /// Reads index `text`.
    pub fn parse(text: &str) -> Result<Index, Error> {
        serde_json::from_str(text).map_err(|e| Error::Kindling(e.to_string()))
    }

    /// The largest recipe for `spec` that fits `machine`.
    pub fn pick(&self, spec: &Spec, machine: &Machine) -> Result<&Entry, Error> {
        let (model, count) = (&spec.model, spec.count.unwrap_or(1));
        let backend = spec.backend.as_deref().unwrap_or(machine.backend);
        let mut models = BTreeSet::new();
        let mut choices = BTreeSet::new();
        let mut matched = Vec::new();
        for entry in &self.recipes {
            let Some(tessera) = &entry.kindling.tessera else {
                continue;
            };
            models.insert(entry.model.as_str());
            let arch = if tessera.backend == "host"
                && (machine.backend != "host" || machine.arch == "cpu" || machine.arch.is_empty())
            {
                std::env::consts::ARCH
            } else {
                machine.arch
            };
            if !entry.model.eq_ignore_ascii_case(model)
                || entry.status == "retired"
                || tessera.auto_select == Some(false)
                || tessera
                    .arch
                    .as_deref()
                    .is_some_and(|want| !crate::profile::glob_match(want, arch))
            {
                continue;
            }
            choices.insert(match entry.count {
                1 => format!("kindling:{}:{}", entry.model, tessera.backend),
                n => format!("kindling:{}:{}:{n}x", entry.model, tessera.backend),
            });
            if tessera.backend == backend && entry.count == count {
                matched.push((entry, &tessera.needs));
            }
        }
        let fail = |text: String| Err(Error::Kindling(text));
        if choices.is_empty() {
            let models = Vec::from_iter(models).join(", ");
            return fail(format!(
                "no tessera recipe for {model}: models are {models}"
            ));
        }
        if matched.is_empty() {
            let choices = Vec::from_iter(choices).join(", ");
            return fail(format!(
                "no {model} recipe for {backend} at {count}x: try {choices}"
            ));
        }
        let mut least: Option<u64> = None;
        let mut best: Option<(&Entry, &Needs)> = None;
        let mut tie = None;
        for (entry, needs) in matched {
            if needs.bytes > machine.bytes {
                least = Some(least.map_or(needs.bytes, |l| l.min(needs.bytes)));
                continue;
            }
            match best {
                Some((_, top)) if needs.bytes < top.bytes => {}
                Some((_, top)) if needs.bytes == top.bytes => tie = Some(entry),
                _ => (best, tie) = (Some((entry, needs)), None),
            }
        }
        match (best, tie, least) {
            (Some((a, _)), Some(b), _) => fail(format!(
                "{} and {} need the same memory: pass one folder to --recipe",
                a.path, b.path
            )),
            // An old build asks to upgrade, never falls back.
            (Some((entry, needs)), None, _) => match machine.version {
                Some(version) if !needs.runs_on(version) => fail(format!(
                    "{} needs tesserax {} and this is tesserax {version}: upgrade tesserax",
                    entry.path, needs.tesserax
                )),
                _ => Ok(entry),
            },
            (None, _, Some(need)) => fail(format!(
                "{model} needs {:.1} GB and this machine has {:.1} GB",
                need as f64 / 1e9,
                machine.bytes as f64 / 1e9
            )),
            (None, _, None) => unreachable!("a matched recipe either fits or is too large"),
        }
    }
}

/// Rejects local-file hooks and unsafe serve keys in `recipe`.
pub(crate) fn check_standalone(recipe: &Recipe, source: &str) -> Result<(), Error> {
    let has_local = recipe.names.is_some()
        || recipe.module.is_some()
        || recipe.script.is_some()
        || recipe.weights.path.is_some()
        || recipe.profile.values().any(|p| {
            p.names.is_some()
                || p.module.is_some()
                || p.script.is_some()
                || p.weights.as_ref().is_some_and(|w| w.path.is_some())
        });
    if has_local {
        return Err(Error::Source(source.into(), NOT_ALONE));
    }
    crate::check_remote(recipe, source)
}

/// Loads a v2 model bundle from `index.v2.json` when present.
pub fn load_v2(text: &str, cache: Option<&Path>) -> Result<Option<crate::v2::Bundle>, Error> {
    let spec = Spec::parse(text)?;
    let cache = cache.ok_or(Error::NoCache)?;
    let Ok(index_text) = file(&spec.reference, "index.v2.json", cache) else {
        return Ok(None);
    };
    let index: serde_json::Value = match serde_json::from_str(&index_text) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let Some(model) = index
        .get("models")
        .and_then(|m| m.get(&spec.model))
        .filter(|v| v.is_object())
        .cloned()
    else {
        return Ok(None);
    };
    let source = format!("kindling:{text}");
    let mut overlays = Vec::new();
    if let Ok(ov_text) = file(&spec.reference, "overlays.v2.json", cache)
        && let Ok(ov_index) = serde_json::from_str::<serde_json::Value>(&ov_text)
        && let Some(mut ov) = ov_index
            .get("overlays")
            .and_then(|o| o.get(&spec.model))
            .filter(|v| v.is_object())
            .cloned()
    {
        crate::v2::check_overlay(&ov, &source)?;
        if let serde_json::Value::Object(map) = &mut ov {
            map.insert(
                "_label".into(),
                serde_json::Value::String("official".into()),
            );
        }
        overlays.push(crate::v2::OverlayDoc {
            doc: ov,
            remote: true,
        });
    }
    Ok(Some(crate::v2::Bundle {
        model,
        overlays,
        dir: kept(&spec.reference, &spec.model, cache),
        remote: true,
        source,
        spec_backend: spec.backend,
        spec_count: spec.count,
    }))
}

/// The v1 recipe `text` names for `machine`, kept in `cache`.
pub fn open_v1(text: &str, machine: &Machine, cache: Option<&Path>) -> Result<Recipe, Error> {
    let spec = Spec::parse(text)?;
    let cache = cache.ok_or(Error::NoCache)?;
    let index = Index::parse(&file(&spec.reference, "index.json", cache)?)?;
    let entry = index.pick(&spec, machine)?;
    if !crate::safe_path(&entry.path) {
        return Err(Error::Kindling(format!("{}: unsafe path", entry.path)));
    }
    let name = format!("{}/recipe.toml", entry.path);
    let text_at = file(&spec.reference, &name, cache)?;
    let mut recipe = Recipe::parse(&text_at, &kept(&spec.reference, &name, cache))?;
    recipe.remote = true;
    check_standalone(&recipe, &format!("kindling:{text}"))?;
    Ok(recipe)
}

/// The recipe `text` names for `machine`, kept in `cache`.
pub fn open(text: &str, machine: &Machine, cache: Option<&Path>) -> Result<Recipe, Error> {
    if let Some(bundle) = load_v2(text, cache)? {
        let backend = bundle
            .spec_backend
            .as_deref()
            .unwrap_or(machine.backend)
            .to_string();
        let nodes = bundle.spec_count.unwrap_or(1) as u32;
        let shares = matches!(backend.as_str(), "metal" | "host");
        let v2_machine = crate::v2::Machine {
            backend,
            device_arch: machine.arch.to_string(),
            device: String::new(),
            nodes,
            fabric: None,
            shares_host_memory: shares,
            device_memory_bytes: machine.bytes,
            host_memory_bytes: machine.bytes,
            room_bytes: machine.bytes,
            host_room_bytes: machine.bytes,
            reserve_bytes: None,
            tesserax: machine.version.map(String::from),
        };
        let ask = crate::v2::Ask::default();
        let out = crate::v2::resolve(&bundle, &[], &v2_machine, &ask)?;
        let id = bundle.model_id().unwrap_or(text);
        return crate::v2::require_recipe(&out, id, &ask);
    }
    open_v1(text, machine, cache)
}

/// Where file `path` at `reference` is kept.
fn kept(reference: &str, path: &str, cache: &Path) -> PathBuf {
    cache.join("kindling").join(reference).join(path)
}

/// File `path` at `reference`, else its kept copy.
fn file(reference: &str, path: &str, cache: &Path) -> Result<String, Error> {
    let kept = kept(reference, path, cache);
    // A commit never changes.
    if crate::pinned(reference)
        && let Ok(text) = std::fs::read_to_string(&kept)
    {
        return Ok(text);
    }
    match fetch(&format!("{RAW}/{reference}/{path}")) {
        Ok(text) => {
            if let Some(dir) = kept.parent() {
                std::fs::create_dir_all(dir).map_err(io(dir))?;
            }
            std::fs::write(&kept, &text).map_err(io(&kept))?;
            Ok(text)
        }
        Err(e) => match std::fs::read_to_string(&kept) {
            Ok(text) => {
                eprintln!("tesserax: {e}: using the kept copy");
                Ok(text)
            }
            Err(_) => Err(e),
        },
    }
}
