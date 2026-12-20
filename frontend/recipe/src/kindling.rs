//! Recipes from the kindlingai/recipes repository.

use crate::catalog::fetch_optional;
use crate::{Error, Recipe};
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

fn parse_v2_map(
    text: &str,
    source: &str,
    file: &str,
    field: &str,
) -> Result<serde_json::Map<String, serde_json::Value>, Error> {
    let doc: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::V2(format!("{source}: {file}: {e}")))?;
    doc.get(field)
        .and_then(serde_json::Value::as_object)
        .cloned()
        .ok_or_else(|| Error::V2(format!("{source}: {file}: {field} is not object")))
}

fn parse_v2_entry(
    text: &str,
    source: &str,
    file: &str,
    field: &str,
    model: &str,
) -> Result<Option<serde_json::Value>, Error> {
    let map = parse_v2_map(text, source, file, field)?;
    let Some(entry) = map.get(model) else {
        return Ok(None);
    };
    if !entry.is_object() {
        return Err(Error::V2(format!("{source}: {file}: entry is not object")));
    }
    Ok(Some(entry.clone()))
}

enum ModelLookup {
    Found(serde_json::Value),
    Missing(Vec<String>),
}

/// Loads a v2 model bundle from `index.v2.json`.
pub fn load_v2(text: &str, cache: Option<&Path>) -> Result<crate::v2::Bundle, Error> {
    let spec = Spec::parse(text)?;
    let cache = cache.ok_or(Error::NoCache)?;
    let source = format!("kindling:{text}");
    let Some(lookup) = fetch_cached(
        &spec.reference,
        "index.v2.json",
        cache,
        CACHE_TTL,
        fetch_optional,
        |t| {
            let map = parse_v2_map(t, &source, "index.v2.json", "models")?;
            if let Some(entry) = map.get(&spec.model) {
                if !entry.is_object() {
                    return Err(Error::V2(format!(
                        "{source}: index.v2.json: entry is not object"
                    )));
                }
                crate::v2::check_model(entry, &source)?;
                return Ok(ModelLookup::Found(entry.clone()));
            }
            let models: BTreeSet<String> = map
                .iter()
                .filter(|(_, v)| {
                    v.get("available").and_then(serde_json::Value::as_bool) != Some(false)
                })
                .map(|(k, _)| k.clone())
                .collect();
            Ok(ModelLookup::Missing(models.into_iter().collect()))
        },
    )?
    else {
        return Err(Error::Http(
            format!("{RAW}/{}/index.v2.json", spec.reference),
            "404".into(),
        ));
    };
    let model = match lookup {
        ModelLookup::Found(m) => m,
        ModelLookup::Missing(models) => {
            return Err(Error::Kindling(format!(
                "no recipe for {}: models are {}",
                spec.model,
                models.join(", ")
            )));
        }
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
    Ok(crate::v2::Bundle {
        model,
        overlays,
        dir: kept(&spec.reference, &spec.model, cache),
        remote: true,
        source,
        spec_backend: spec.backend,
        spec_count: spec.count,
    })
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
    let shares = crate::v2::shares_host_memory(&backend, device_arch);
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
    let bundle = load_v2(text, cache)?;
    let v2_machine = v2_machine(machine, &bundle);
    let ask = crate::v2::Ask::default();
    let out = crate::v2::resolve(&bundle, &[], &v2_machine, &ask)?;
    let id = bundle.model_id().unwrap_or(text);
    crate::v2::require_recipe(&out, id, &ask)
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

/// Reads `path` from cache or `get`, falling back offline.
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
    match get(&format!("{RAW}/{reference}/{path}")) {
        Ok(Some(text)) => {
            let parsed = parse(&text)?;
            write_cache(&kept, &text);
            Ok(Some(parsed))
        }
        Ok(None) => Ok(None),
        Err(err) => match std::fs::read_to_string(&kept) {
            Ok(text) => parse(&text).map(Some),
            Err(_) => Err(err),
        },
    }
}
