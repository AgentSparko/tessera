//! Recipes from the kindlingai/recipes repository.

use crate::catalog::{Needs, fetch, fetch_optional};
use crate::{Error, Recipe};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Where the repository's files are served.
const RAW: &str = "https://raw.githubusercontent.com/kindlingai/recipes";
const GIB: u64 = 1 << 30;
const CACHE_TTL: Duration = Duration::from_secs(300);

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
    /// Installed host RAM in bytes, if known.
    pub host_bytes: Option<u64>,
    /// Available host RAM in bytes, if known.
    pub host_free_bytes: Option<u64>,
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

fn parse_v2_entry(
    text: &str,
    source: &str,
    file: &str,
    field: &str,
    model: &str,
) -> Result<Option<serde_json::Value>, Error> {
    let doc: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::V2(format!("{source}: {file}: {e}")))?;
    let map = doc
        .get(field)
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| Error::V2(format!("{source}: {file}: {field} is not object")))?;
    let Some(entry) = map.get(model) else {
        return Ok(None);
    };
    if !entry.is_object() {
        return Err(Error::V2(format!("{source}: {file}: entry is not object")));
    }
    Ok(Some(entry.clone()))
}

/// Loads a v2 model bundle from `index.v2.json` when present.
pub fn load_v2(text: &str, cache: Option<&Path>) -> Result<Option<crate::v2::Bundle>, Error> {
    let spec = Spec::parse(text)?;
    let cache = cache.ok_or(Error::NoCache)?;
    let source = format!("kindling:{text}");
    let Some(Some(model)) = fetch_cached(
        &spec.reference,
        "index.v2.json",
        cache,
        CACHE_TTL,
        fetch_optional,
        |t| {
            let entry = parse_v2_entry(t, &source, "index.v2.json", "models", &spec.model)?;
            if let Some(m) = &entry {
                crate::v2::check_model(m, &source)?;
            }
            Ok(entry)
        },
    )?
    else {
        return Ok(None);
    };
    let mut overlays = Vec::new();
    if let Some(Some(mut ov)) = fetch_cached(
        &spec.reference,
        "overlays.v2.json",
        cache,
        CACHE_TTL,
        fetch_optional,
        |t| {
            let entry = parse_v2_entry(t, &source, "overlays.v2.json", "overlays", &spec.model)?;
            if let Some(ov) = &entry {
                if ov.get("kind").and_then(serde_json::Value::as_str) != Some("overlays") {
                    return Err(Error::V2(format!(
                        "{source}: overlays.v2.json: expected kind \"overlays\""
                    )));
                }
                crate::v2::check_overlay(ov, &source)?;
            }
            Ok(entry)
        },
    )? {
        if let serde_json::Value::Object(m) = &mut ov {
            m.insert(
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
    let index = file(&spec.reference, "index.json", cache, Index::parse)?;
    let entry = index.pick(&spec, machine)?;
    if !crate::safe_path(&entry.path) {
        return Err(Error::Kindling(format!("{}: unsafe path", entry.path)));
    }
    let name = format!("{}/recipe.toml", entry.path);
    let path = kept(&spec.reference, &name, cache);
    let mut recipe = file(&spec.reference, &name, cache, |t| Recipe::parse(t, &path))?;
    recipe.remote = true;
    check_standalone(&recipe, &format!("kindling:{text}"))?;
    Ok(recipe)
}

/// Builds a v2 machine from `machine` and optional bundle selectors.
pub(crate) fn v2_machine(machine: &Machine, bundle: &crate::v2::Bundle) -> crate::v2::Machine {
    let switched = bundle
        .spec_backend
        .as_deref()
        .is_some_and(|b| b != machine.backend);
    let backend = bundle
        .spec_backend
        .as_deref()
        .unwrap_or(machine.backend)
        .to_string();
    let device_arch = if switched { "" } else { machine.arch };
    let nodes = bundle.spec_count.unwrap_or(1) as u32;
    let shares =
        matches!(backend.as_str(), "metal" | "host") || matches!(device_arch, "sm_121" | "gfx1151");
    let (host_memory_bytes, host_room_bytes) = if shares {
        (
            machine.host_bytes.unwrap_or(machine.bytes),
            machine.host_free_bytes.unwrap_or(machine.bytes),
        )
    } else {
        let total = machine
            .host_bytes
            .unwrap_or_else(|| (64 * GIB).max(machine.bytes.saturating_mul(2)));
        let room = machine
            .host_free_bytes
            .unwrap_or_else(|| total.saturating_sub((2 * GIB).min(total / 20)));
        (total, room)
    };
    crate::v2::Machine {
        backend,
        device_arch: device_arch.to_string(),
        device: String::new(),
        nodes,
        fabric: None,
        shares_host_memory: shares,
        device_memory_bytes: machine.bytes,
        host_memory_bytes,
        room_bytes: machine.bytes,
        host_room_bytes,
        reserve_bytes: None,
        tesserax: machine.version.map(String::from),
    }
}

/// The recipe `text` names for `machine`, kept in `cache`.
pub fn open(text: &str, machine: &Machine, cache: Option<&Path>) -> Result<Recipe, Error> {
    if let Some(bundle) = load_v2(text, cache)? {
        let v2_machine = v2_machine(machine, &bundle);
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

/// Returns kept text when pinned or within `ttl`.
fn fresh_cached(kept: &Path, reference: &str, ttl: Duration) -> Option<String> {
    if crate::pinned(reference) {
        return std::fs::read_to_string(kept).ok();
    }
    if ttl.is_zero() {
        return None;
    }
    let modified = std::fs::metadata(kept).ok()?.modified().ok()?;
    if modified.elapsed().ok().is_some_and(|age| age < ttl) {
        return std::fs::read_to_string(kept).ok();
    }
    None
}

/// Writes `text` atomically into `kept`, tolerating read-only caches.
fn write_cache(kept: &Path, text: &str) {
    use std::io::Write as _;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = kept.parent() else {
        return;
    };
    if let Err(e) = std::fs::create_dir_all(dir) {
        eprintln!("tesserax: cannot cache {}: {e}", kept.display());
        return;
    }
    let name = kept.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let pid = std::process::id();
    let mut created = None;
    for _ in 0..16 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{name}.{pid}.{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => {
                created = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                eprintln!("tesserax: cannot cache {}: {e}", kept.display());
                return;
            }
        }
    }
    let Some((tmp, mut file)) = created else {
        eprintln!(
            "tesserax: cannot cache {}: temp file collision",
            kept.display()
        );
        return;
    };
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, kept)) {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("tesserax: cannot cache {}: {e}", kept.display());
    }
}

/// Reads `path` from cache or `get`, validating before caching.
pub(crate) fn fetch_cached<T>(
    reference: &str,
    path: &str,
    cache: &Path,
    ttl: Duration,
    get: impl FnOnce(&str) -> Result<Option<String>, Error>,
    parse: impl FnOnce(&str) -> Result<T, Error>,
) -> Result<Option<T>, Error> {
    let kept = kept(reference, path, cache);
    if let Some(text) = fresh_cached(&kept, reference, ttl) {
        return parse(&text).map(Some);
    }
    match get(&format!("{RAW}/{reference}/{path}"))? {
        Some(text) => {
            let parsed = parse(&text)?;
            write_cache(&kept, &text);
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

/// Reads and parses `path` at `reference`, caching valid responses.
fn file<T>(
    reference: &str,
    path: &str,
    cache: &Path,
    parse: impl FnOnce(&str) -> Result<T, Error>,
) -> Result<T, Error> {
    let url_get = |url: &str| fetch(url).map(Some);
    match fetch_cached(reference, path, cache, CACHE_TTL, url_get, parse)? {
        Some(parsed) => Ok(parsed),
        None => Err(Error::Http(
            format!("{RAW}/{reference}/{path}"),
            "404".into(),
        )),
    }
}
