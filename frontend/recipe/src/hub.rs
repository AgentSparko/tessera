//! Model files from Hugging Face, kept by repository and commit.

use crate::dense;
use crate::manifest::{self, Pick};
use crate::{Error, io, pinned};
use serde::Deserialize;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tessera_engine::note;
use tessera_engine::progress::{Progress, Step, Unit};
use tessera_exlr8::Manifest;
use tessera_frontend_settings::{HUB, resolve};

/// File endings a model directory needs. Other files stay remote.
const KEEP: [&str; 5] = [".json", ".safetensors", ".jinja", ".txt", ".model"];

/// PyTorch weights, kept only when a repository has no safetensors.
const PICKLED: [&str; 3] = [".pt", ".bin", ".ts"];

#[derive(Deserialize)]
struct Info {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
}

/// The token and progress each request uses.
#[derive(Clone, Copy)]
pub(crate) struct Get<'a> {
    pub token: Option<&'a str>,
    pub(crate) progress: &'a Progress,
    /// The repository step that file bytes add to.
    pub whole: Option<&'a Step>,
}

/// The file that marks an exlr8 release.
pub(crate) const EXLR8: &str = "dense/exlr8-vocab.safetensors";

/// The file prefix that marks an exlr8 release with manifests.
pub(crate) const MANIFESTS: &str = "manifests/exlr8-manifest-";

/// The expert width fetched when a recipe names none.
const WIDTH: u32 = 3;

/// Tries without progress before a download fails.
pub(crate) const TRIES: u32 = 8;

/// How long a read waits before the download resumes.
const STALL: Duration = Duration::from_secs(60);

/// How often a download checks its speed.
const WINDOW: Duration = Duration::from_secs(20);

/// Bytes a connection must bring in each `WINDOW`.
const FLOOR: u64 = 8 << 20;

/// Files fetched at once.
const LANES: usize = 4;

/// `owner/name[@revision]`. A loose revision is pinned and printed.
pub fn fetch(
    spec: &str,
    cache: &Path,
    token: Option<&str>,
    progress: &Progress,
    (files, manifest): (Files, Option<&str>),
) -> Result<PathBuf, Error> {
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    let loader = tessera_frontend_settings::read().model_loader;
    if let Some(loader) = loader
        && !pinned(revision)
    {
        return crate::loader::snapshot(
            &loader,
            (repo, revision),
            None,
            manifest,
            None,
            (files, true),
            progress,
        );
    }
    let pinned = match pinned(revision) {
        true => format!("{repo}@{revision}"),
        false => {
            let pinned = format!("{repo}@{}", lookup(repo, revision, token)?.sha);
            note!(progress, "tesserax: model {pinned}");
            pinned
        }
    };
    snapshot(
        &pinned, cache, token, progress, None, manifest, None, true, files,
    )
}

/// Whether `owner/name[@revision]` exists with safetensors files.
pub fn check_hf(spec: &str, token: Option<&str>) -> Result<(), Error> {
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    lookup(repo, revision, token).map(|_| ())
}

#[derive(Deserialize)]
struct Found {
    id: String,
}

/// The top owner's shortest repository that matches `words`.
pub fn search_hf(words: &str, token: Option<&str>) -> Result<Option<String>, Error> {
    let api = format!("https://{HUB}/api/models");
    let mut request = AGENT.get(&api).query("search", words);
    for (key, value) in [("sort", "downloads"), ("direction", "-1"), ("limit", "20")] {
        request = request.query(key, value);
    }
    request = request.query("filter", "safetensors");
    if let Some(t) = token {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    let response = request.call().map_err(http(&api))?;
    let found: Vec<Found> = response
        .into_json()
        .map_err(|e| Error::Http(api.clone(), e.to_string()))?;
    fn owner(id: &str) -> &str {
        id.split('/').next().unwrap_or_default()
    }
    let Some(lead) = found.first().map(|f| owner(&f.id)) else {
        return Ok(None);
    };
    let mut best: Option<&str> = None;
    for f in &found {
        if owner(&f.id) == lead && best.is_none_or(|b| f.id.len() < b.len()) {
            best = Some(&f.id);
        }
    }
    Ok(best.map(String::from))
}

/// Whether `names` holds a safetensors or PyTorch weight file.
pub(crate) fn has_weights(names: &[&str]) -> bool {
    names
        .iter()
        .any(|n| n.ends_with(".safetensors") || PICKLED.iter().any(|ext| n.ends_with(ext)))
}

/// The repository's files at `revision`.
fn lookup(repo: &str, revision: &str, token: Option<&str>) -> Result<Info, Error> {
    let api = format!("https://{HUB}/api/models/{repo}/revision/{revision}?blobs=true");
    let response = get(&api, token).map_err(|e| match *e {
        ureq::Error::Status(401 | 404, _) => {
            let why = "not found, or gated: set HF_TOKEN";
            Error::Http(repo.into(), why.into())
        }
        ureq::Error::Transport(_) if refused(&e) => Error::Http(repo.into(), e.to_string()),
        ureq::Error::Transport(_) => Error::Http(repo.into(), "no network".into()),
        other => http(&api)(other),
    })?;
    let info: Info = response
        .into_json()
        .map_err(|e| Error::Http(repo.into(), e.to_string()))?;
    let names: Vec<&str> = info.siblings.iter().map(|s| s.rfilename.as_str()).collect();
    if !has_weights(&names) {
        return Err(Error::Source(repo.into(), "no weight files"));
    }
    Ok(info)
}

/// Whether this CPU refused HTTPS, not a network fault.
pub(crate) fn refused(e: &ureq::Error) -> bool {
    let cause = std::error::Error::source(e);
    let kind = cause.and_then(|c| c.downcast_ref::<std::io::Error>());
    kind.is_some_and(|c| c.kind() == std::io::ErrorKind::Unsupported)
}

fn get(url: &str, token: Option<&str>) -> Result<ureq::Response, Box<ureq::Error>> {
    get_from(url, token, 0)
}

/// `url` from byte `from` on. A stalled read times out.
fn get_from(url: &str, token: Option<&str>, from: u64) -> Result<ureq::Response, Box<ureq::Error>> {
    let range = (from > 0).then(|| format!("bytes={from}-"));
    get_range(url, token, range.as_deref())
}

/// Shared HTTP client reusing TLS roots and keep-alive pools.
static AGENT: LazyLock<ureq::Agent> =
    LazyLock::new(|| tessera_http::client::builder().timeout_read(STALL).build());

/// `url`, or a `range` of its bytes, timing out stalls.
pub(crate) fn get_range(
    url: &str,
    token: Option<&str>,
    range: Option<&str>,
) -> Result<ureq::Response, Box<ureq::Error>> {
    let mut request = AGENT.get(url);
    if let Some(t) = token {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    if let Some(range) = range {
        request = request.set("Range", range);
    }
    request.call().map_err(Box::new)
}

/// The bytes of repository files in a snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Files {
    #[default]
    Whole,
    /// Large safetensors files hold only headers, then zeros.
    Headers,
}

/// Safetensors files at least this large keep only their header.
const LARGE: u64 = 16 << 20;

/// Whether `files` skips bulk bytes for `name`.
pub(crate) fn header_only(files: Files, name: &str, size: u64) -> bool {
    files == Files::Headers
        && (name.ends_with(".safetensors") || name.ends_with(".bin") || name.ends_with(".pack"))
        && size >= LARGE
}

/// Sparse zero-filled placeholder of `size` bytes at `path`.
fn make_sparse(path: &Path, size: u64) -> Result<(), Error> {
    make_parent(path)?;
    let part = part_of(path);
    let file = std::fs::File::create(&part).map_err(io(&part))?;
    file.set_len(size).map_err(io(&part))?;
    std::fs::rename(&part, path).map_err(io(path))
}

/// Header-only files keep tensors up to this size.
const SMALL: u64 = 1 << 16;

/// Small tensors' spans in `header`, joined over short gaps.
pub(crate) fn small_spans(header: &[u8]) -> Vec<(u64, u64)> {
    #[derive(Clone, Copy)]
    enum Kind {
        U64,
        Pair,
        Entry,
    }
    enum Value {
        Skip,
        U64(u64),
        Pair(u64, u64),
    }
    struct Scan(Kind);
    impl<'de> DeserializeSeed<'de> for Scan {
        type Value = Value;
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
            d.deserialize_any(self)
        }
    }
    impl<'de> Visitor<'de> for Scan {
        type Value = Value;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a safetensors header value")
        }
        fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
            Ok(match self.0 {
                Kind::U64 => Value::U64(v),
                _ => Value::Skip,
            })
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            if !matches!(self.0, Kind::Pair) {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                return Ok(Value::Skip);
            }
            let mut pair = [0u64; 2];
            let mut n = 0usize;
            while let Some(v) = seq.next_element_seed(Scan(Kind::U64))? {
                if let Value::U64(x) = v {
                    if n < 2 {
                        pair[n] = x;
                    }
                    n += 1;
                }
            }
            Ok(match n {
                2 => Value::Pair(pair[0], pair[1]),
                _ => Value::Skip,
            })
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            if !matches!(self.0, Kind::Entry) {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                return Ok(Value::Skip);
            }
            let mut span = Value::Skip;
            while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                if k == "data_offsets" {
                    span = map.next_value_seed(Scan(Kind::Pair))?;
                } else {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
            Ok(span)
        }
        fn visit_unit<E>(self) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_none<E>(self) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_str<E>(self, _: &str) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_bool<E>(self, _: bool) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_i64<E>(self, _: i64) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_f64<E>(self, _: f64) -> Result<Value, E> {
            Ok(Value::Skip)
        }
    }

    struct Table(Vec<(u64, u64)>);
    impl<'de> Deserialize<'de> for Table {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Table;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a safetensors header map")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut spans = Vec::new();
                    while map.next_key::<IgnoredAny>()?.is_some() {
                        if let Value::Pair(from, to) = map.next_value_seed(Scan(Kind::Entry))?
                            && to >= from
                            && to - from <= SMALL
                        {
                            spans.push((from, to));
                        }
                    }
                    Ok(Table(spans))
                }
            }
            d.deserialize_map(V)
        }
    }

    let spans = serde_json::from_slice::<Table>(header)
        .map(|t| t.0)
        .unwrap_or_default();
    dense::join(spans, SMALL)
}

/// Whether `name` belongs to a repository's own drafter.
pub(crate) fn drafter(name: &str) -> bool {
    name.starts_with("drafter/") || name == "dflash2-melded.safetensors"
}

/// Whether `names` is an exlr8 release.
pub(crate) fn is_exlr8(names: &[String]) -> bool {
    names
        .iter()
        .any(|n| n == EXLR8 || n.starts_with(MANIFESTS) || dense::is_layer_shard(n))
}

/// Files to fetch, leaving out the drafter unless `draft`.
pub(crate) fn choose<'a>(
    names: &'a [String],
    width: Option<u32>,
    picked: Option<&str>,
    read: &Manifest,
    (folders, draft): (Option<&[String]>, bool),
) -> Vec<&'a str> {
    let mut want = match is_exlr8(names) {
        true => exlr8_files(names, width.unwrap_or(WIDTH), picked, read),
        false => {
            let mut files = wanted(names, folders);
            if folders.is_some()
                && let Some(m) = picked
            {
                let keep = format!("{MANIFESTS}{m}.safetensors");
                files.retain(|name| {
                    let Some((_, rest)) = name.split_once('/') else {
                        return true;
                    };
                    !(rest.starts_with(MANIFESTS) && rest.ends_with(".safetensors") && rest != keep)
                });
            }
            files
        }
    };
    if !draft {
        want.retain(|name| !drafter(name));
    }
    want
}

/// Selects manifest and repository files for a snapshot.
pub(crate) fn select_files<'a>(
    repo: &str,
    names: &'a [String],
    dir: &Path,
    (width, manifest, file, draft): (Option<u32>, Option<&str>, Option<&str>, bool),
    fetch_index: impl FnOnce(&str) -> Result<(), Error>,
    load_manifest: impl FnOnce(&str) -> Result<Manifest, Error>,
) -> Result<(Manifest, Vec<&'a str>), Error> {
    if let Some(target) = file {
        return Ok((Manifest::default(), wanted_file(names, target)?));
    }
    let folders = match index(names) {
        Some(idx) => {
            fetch_index(idx)?;
            Some(components(&dir.join(idx))?)
        }
        None => None,
    };
    let exlr8 = is_exlr8(names);
    let picked = match (exlr8, manifest) {
        (false, _) => None,
        (true, Some(name)) => Some(name),
        (true, None) => sole_manifest(names),
    };
    let read = match picked {
        Some(name) => load_manifest(name)?,
        None => Manifest::default(),
    };
    if exlr8 {
        dense::validate_overrides(names, read.dense_overrides())
            .map_err(|e| Error::Http(repo.into(), e))?;
        dense::validate_ple(names, read.ple_overrides())
            .map_err(|e| Error::Http(repo.into(), e))?;
    }
    let want = choose(
        names,
        width,
        picked.or(manifest),
        &read,
        (folders.as_deref(), draft),
    );
    Ok((read, want))
}

/// Holds an exclusive lock on `dir/.lock`.
pub(crate) fn lock_dir(dir: &Path) -> Result<Option<std::fs::File>, Error> {
    std::fs::create_dir_all(dir).map_err(io(dir))?;
    let path = dir.join(".lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(io(&path))?;
    match file.try_lock() {
        Ok(()) => return Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => {
            eprintln!("tesserax: waiting for {}", path.display());
        }
        Err(std::fs::TryLockError::Error(e)) => {
            eprintln!("tesserax: lock {}: {e}", path.display());
            return Ok(None);
        }
    }
    loop {
        match file.lock() {
            Ok(()) => return Ok(Some(file)),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                eprintln!("tesserax: lock {}: {e}", path.display());
                return Ok(None);
            }
        }
    }
}

/// `owner/name@commit`, downloaded into `cache` per width, manifest, or file.
#[allow(clippy::too_many_arguments)]
pub(crate) fn snapshot(
    spec: &str,
    cache: &Path,
    token: Option<&str>,
    progress: &Progress,
    width: Option<u32>,
    manifest: Option<&str>,
    file: Option<&str>,
    draft: bool,
    files: Files,
) -> Result<PathBuf, Error> {
    let refuse = || Error::Source(spec.into(), "hf weights are owner/name@<commit>");
    let (repo, commit) = spec.split_once('@').ok_or_else(refuse)?;
    if !pinned(commit) {
        return Err(refuse());
    }
    if let Some(name) = manifest
        && (name.is_empty() || name.contains('/') || !safe_path(name))
    {
        return Err(Error::Source(spec.into(), "unsafe manifest name"));
    }
    if let Some(target) = file
        && (target.is_empty() || !safe_path(target))
    {
        return Err(Error::Source(spec.into(), "unsafe weight file path"));
    }
    let loader = tessera_frontend_settings::read().model_loader;
    if let Some(loader) = loader {
        return crate::loader::snapshot(
            &loader,
            (repo, commit),
            width,
            manifest,
            file,
            (files, draft),
            progress,
        );
    }
    let marker = match (file, manifest, width) {
        (Some(target), _, _) => file_marker(target),
        (None, Some(name), _) => format!(".complete.{name}"),
        (None, None, Some(k)) => format!(".complete.k{k}"),
        (None, None, None) => ".complete".into(),
    };
    // A full snapshot serves a draftless request too.
    let skips = !draft && file.is_none();
    let partial = format!("{marker}.nodraft");
    let have = |dir: &Path| dir.join(&marker).is_file() || (skips && dir.join(&partial).is_file());
    let dir = cache.join("hf").join(repo).join(commit);
    if have(&dir) {
        return Ok(dir);
    }
    // Apart, so header files never pass as whole.
    let dir = match files {
        Files::Whole => dir,
        Files::Headers => cache
            .join(tessera_exlr8::HEADERS_DIR)
            .join(repo)
            .join(commit),
    };
    let done = dir.join(if skips { &partial } else { &marker });
    if have(&dir) {
        return Ok(dir);
    }
    let _lock = lock_dir(&dir)?;
    if have(&dir) {
        return Ok(dir);
    }
    let info = lookup(repo, commit, token)?;
    let mut sizes = BTreeMap::new();
    let mut names = Vec::new();
    for sibling in info.siblings {
        sizes.insert(sibling.rfilename.clone(), sibling.size);
        names.push(sibling.rfilename);
    }
    let get = Get {
        token,
        progress,
        whole: None,
    };
    let (read, mut want) = select_files(
        repo,
        &names,
        &dir,
        (width, manifest, file, draft),
        |idx| fetch_file(repo, commit, idx, &dir, get, None),
        |name| read_manifest((repo, commit, name), (&names, &sizes), (&dir, files), get),
    )?;
    let widths = read.dense();
    if !want.iter().all(|name| safe_path(name)) {
        return Err(Error::Source(spec.into(), "unsafe file path in repository"));
    }
    // A manifest's shards, or partial ones, take only tensor spans.
    let mut shards = Vec::new();
    for name in &want {
        let ranged = !widths.is_empty() || dense::partial(&dir.join(name));
        if let (true, Some(size)) = (dense::is_layer_shard(name) && ranged, sizes[*name]) {
            shards.push((*name, size));
        }
    }
    let shards = match files {
        Files::Whole => shards,
        Files::Headers => Vec::new(),
    };
    let plans = dense::plan((repo, commit), &shards, &dir, widths, token)?;
    want.retain(|name| !shards.iter().any(|(n, _)| n == name));
    let mut left = 0;
    for plan in &plans {
        left += plan.missing.iter().map(|(a, b)| b - a).sum::<u64>();
    }
    for name in &want {
        let size = sizes.get(*name).copied().flatten().unwrap_or(0);
        if !dir.join(name).is_file() && !header_only(files, name, size) {
            left += size.saturating_sub(held(&part_of(&dir.join(name))));
        }
    }
    let whole = progress.step(format!("download {repo}"), Unit::Bytes, Some(left));
    let inner = whole.progress();
    let get = Get {
        token,
        progress: &inner,
        whole: Some(&whole),
    };
    let sized: Vec<_> = want.iter().map(|n| (*n, sizes[*n])).collect();
    fetch_all((repo, commit), &sized, (&dir, files), get)?;
    dense::fill((repo, commit), &plans, &dir, get)?;
    whole.finish();
    std::fs::write(&done, b"").map_err(io(&done))?;
    Ok(dir)
}

/// Each of `names` into `dir`, `LANES` at a time.
fn fetch_all(
    (repo, commit): (&str, &str),
    names: &[(&str, Option<u64>)],
    (dir, files): (&Path, Files),
    get: Get,
) -> Result<(), Error> {
    let one = |name: &str, size: Option<u64>| match size {
        Some(size) if header_only(files, name, size) && !dir.join(name).is_file() => {
            let path = dir.join(name);
            if name.ends_with(".bin") || name.ends_with(".pack") {
                make_sparse(&path, size)
            } else {
                let url = resolve(repo, commit, name);
                manifest::fetch_header(&url, &path, get.token, size)
            }
        }
        _ => fetch_file(repo, commit, name, dir, get, size),
    };
    in_lanes(names, |&(name, size)| one(name, size))
}

/// `each` over `items`, `LANES` at a time, stopping on errors.
pub(crate) fn in_lanes<T: Sync>(
    items: &[T],
    each: impl Fn(&T) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    let next = AtomicUsize::new(0);
    let lane = || {
        while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
            if let Err(e) = each(item) {
                next.store(items.len(), Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let lanes: Vec<_> = (0..LANES).map(|_| s.spawn(lane)).collect();
        let mut result = Ok(());
        for handle in lanes {
            let done = handle.join().expect("a fetch lane panicked");
            result = result.and(done);
        }
        result
    })
}

/// The index file naming a diffusers repository's component folders.
pub(crate) fn index(names: &[String]) -> Option<&'static str> {
    let held = |file: &str| names.iter().any(|n| n == file);
    ["model_index.json", "modular_model_index.json"]
        .into_iter()
        .find(|file| held(file))
}

/// Diffusers component folders that an index names.
pub(crate) fn components(index: &Path) -> Result<Vec<String>, Error> {
    let text = std::fs::read_to_string(index).map_err(io(index))?;
    let map: BTreeMap<String, serde_json::Value> = serde_json::from_str(&text)
        .map_err(|e| Error::Http(index.display().to_string(), e.to_string()))?;
    let mut folders = Vec::new();
    for (key, value) in map {
        match value.as_array().map(Vec::as_slice) {
            Some([_, _]) => folders.push(key),
            // A modular index keeps the folder in its spec.
            Some([_, _, spec]) => {
                let folder = spec["subfolder"].as_str().filter(|f| !f.is_empty());
                folders.extend(folder.map(str::to_string));
            }
            _ => {}
        }
    }
    Ok(folders)
}

/// Files to fetch for a single named weight file.
pub(crate) fn wanted_file<'a>(names: &'a [String], target: &str) -> Result<Vec<&'a str>, Error> {
    if !names.iter().any(|n| n == target) {
        return Err(Error::Source(
            target.into(),
            "weight file not found in repository",
        ));
    }
    let mut out = Vec::new();
    for name in names {
        let root_json = !name.contains('/') && name.ends_with(".json");
        if name == target || root_json {
            out.push(name.as_str());
        }
    }
    Ok(out)
}

/// Marker filename for a single-file repository snapshot.
fn file_marker(target: &str) -> String {
    let mut out = String::from(".complete.file-");
    for c in target.chars() {
        let keep = c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
        out.push(if keep { c } else { '_' });
    }
    out
}

/// Files to fetch. With `folders`, root weights stay remote.
pub(crate) fn wanted<'a>(names: &'a [String], folders: Option<&[String]>) -> Vec<&'a str> {
    let ends = |name: &str, kinds: &[&str]| kinds.iter().any(|k| name.ends_with(k));
    let safe = names.iter().any(|n| n.ends_with(".safetensors"));
    let mut out = Vec::new();
    for name in names {
        if !(ends(name, &KEEP) || (!safe && ends(name, &PICKLED))) {
            continue;
        }
        let keep = match (name.split_once('/'), folders) {
            (None, None) => true,
            (None, Some(_)) => ends(name, &[".json"]),
            (Some((top, _)), Some(folders)) => folders.iter().any(|f| f == top),
            (Some(("tokenizer-compat", "tokenizer.json" | "chat_template.jinja")), None) => true,
            (Some(_), None) => false,
        };
        if keep {
            out.push(name.as_str());
        }
    }
    out
}

/// Sole manifest name in `names`, when unique.
pub(crate) fn sole_manifest(names: &[String]) -> Option<&str> {
    let mut found: Option<&str> = None;
    for name in names {
        let Some(rest) = name.strip_prefix(MANIFESTS) else {
            continue;
        };
        let Some(stem) = rest
            .strip_suffix(".json")
            .or_else(|| rest.strip_suffix(".safetensors"))
            .filter(|s| !s.is_empty() && !s.contains('/') && safe_path(s))
        else {
            continue;
        };
        match found {
            None => found = Some(stem),
            Some(prev) if prev == stem => {}
            Some(_) => return None,
        }
    }
    found
}

/// Fetches one exlr8 manifest and reads its widths.
pub(crate) fn read_manifest(
    (repo, commit, name): (&str, &str, &str),
    (names, sizes): (&[String], &BTreeMap<String, Option<u64>>),
    (dir, files): (&Path, Files),
    get: Get,
) -> Result<Manifest, Error> {
    let (label, text) = match manifest::pick_manifest(repo, name, names)? {
        Pick::Json(file) => {
            let size = sizes.get(&file).copied().flatten();
            fetch_file(repo, commit, &file, dir, get, size)?;
            let path = dir.join(&file);
            let text = std::fs::read_to_string(&path).map_err(io(&path))?;
            (path.display().to_string(), text)
        }
        Pick::Safe(file) => {
            let path = dir.join(&file);
            let size = sizes.get(&file).copied().flatten();
            let header = if path.is_file() {
                manifest::read_header(&path)?
            } else if let Some(sz) = size.filter(|&sz| header_only(files, &file, sz)) {
                let url = resolve(repo, commit, &file);
                manifest::fetch_header(&url, &path, get.token, sz)?;
                manifest::read_header(&path)?
            } else {
                let url = resolve(repo, commit, &file);
                manifest::remote_header(&url, get.token, size)?.1
            };
            let label = path.display().to_string();
            let text =
                manifest::safe_manifest(&header).map_err(|e| Error::Http(label.clone(), e))?;
            (label, text)
        }
    };
    Manifest::parse(&text).map_err(|e| Error::Http(label, e))
}

/// An exlr8 release's files, filtered by width or manifest.
pub(crate) fn exlr8_files<'a>(
    names: &'a [String],
    width: u32,
    manifest: Option<&str>,
    read: &Manifest,
) -> Vec<&'a str> {
    let picked = manifest.map(|m| format!("exlr8-manifest-{m}.safetensors"));
    let keep_dense = dense::selected_files(names, read.dense_overrides());
    let keep_ple = dense::selected_ple(names, read.ple_overrides());
    let mut out = Vec::new();
    for name in names {
        let keep = match name.split_once('/') {
            None => KEEP.iter().any(|k| name.ends_with(k)),
            Some(("tokenizer-compat", "tokenizer.json" | "chat_template.jinja")) => true,
            Some(("codec", "exlr8-codec.safetensors")) => true,
            Some(("dense", _)) => keep_dense.contains(name.as_str()),
            Some(("manifests", file)) => match &picked {
                Some(want) => file.ends_with(".json") || file == want,
                None => file.ends_with(".json") || file.ends_with(".safetensors"),
            },
            Some(("engram", file)) => file.ends_with(".bin") || file.ends_with(".json"),
            Some(("ple", _)) => keep_ple.contains(name.as_str()),
            Some(("drafter", file)) => {
                file.ends_with(".pack") || file.ends_with(".json") || file.ends_with(".safetensors")
            }
            Some(("experts", _)) => read.reads_expert(name, width),
            Some(_) => false,
        };
        if keep {
            out.push(name.as_str());
        }
    }
    out
}

/// A relative path that stays inside its directory.
pub fn safe_path(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.ends_with('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.chars().any(char::is_control)
        && name
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != "..")
}

/// One repository file into `dir`, unless it is there.
fn fetch_file(
    repo: &str,
    commit: &str,
    name: &str,
    dir: &Path,
    get: Get,
    size: Option<u64>,
) -> Result<(), Error> {
    let path = dir.join(name);
    if path.is_file() {
        return Ok(());
    }
    make_parent(&path)?;
    download(repo, commit, name, &path, get, size)
}

pub(crate) fn make_parent(path: &Path) -> Result<(), Error> {
    match path.parent() {
        Some(parent) => std::fs::create_dir_all(parent).map_err(io(parent)),
        None => Ok(()),
    }
}

/// `name` from `repo` at `revision`, saved as `path`.
pub fn fetch_as(
    repo: &str,
    revision: &str,
    name: &str,
    path: &Path,
    token: Option<&str>,
    progress: &Progress,
) -> Result<(), Error> {
    make_parent(path)?;
    let get = Get {
        token,
        progress,
        whole: None,
    };
    download(repo, revision, name, path, get, None)
}

pub(crate) fn part_of(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    PathBuf::from(part)
}

/// Streams `name` to `path` through a `.part` file.
fn download(
    repo: &str,
    revision: &str,
    name: &str,
    path: &Path,
    get: Get,
    size: Option<u64>,
) -> Result<(), Error> {
    let url = resolve(repo, revision, name);
    let part = part_of(path);
    let file = get
        .progress
        .step(format!("{repo}/{name}"), Unit::Bytes, size);
    file.set(held(&part));
    // Tries since the file last grew.
    let mut tries = 1;
    loop {
        let before = held(&part);
        let Err(e) = resume(&url, &part, get, &file) else {
            break;
        };
        if held(&part) > before {
            tries = 0;
        } else if tries == TRIES {
            return Err(e);
        }
        note!(get.progress, "tesserax: {e}: resuming");
        std::thread::sleep(Duration::from_secs(tries.into()));
        tries += 1;
    }
    std::fs::rename(&part, path).map_err(io(path))?;
    file.finish();
    Ok(())
}

fn held(part: &Path) -> u64 {
    std::fs::metadata(part).map_or(0, |m| m.len())
}

/// Adds the rest of `url` to `part`, counting into `file`.
fn resume(url: &str, part: &Path, get: Get, file: &Step) -> Result<(), Error> {
    let have = held(part);
    let response = match get_from(url, get.token, have) {
        Err(e) if matches!(*e, ureq::Error::Status(416, _)) => return Ok(()),
        other => other.map_err(|e| http(url)(*e))?,
    };
    let mut out = match response.status() {
        206 => std::fs::OpenOptions::new().append(true).open(part),
        _ => std::fs::File::create(part),
    }
    .map_err(io(part))?;
    if response.status() != 206 {
        file.set(0);
    }
    let mut reader = response.into_reader();
    let mut buf = vec![0; 1 << 16];
    let (mut since, mut brought) = (Instant::now(), 0);
    loop {
        let n = reader.read(&mut buf).map_err(io(part))?;
        if n == 0 {
            return Ok(());
        }
        out.write_all(&buf[..n]).map_err(io(part))?;
        file.add(n as u64);
        if let Some(whole) = get.whole {
            whole.add(n as u64);
        }
        brought += n as u64;
        if since.elapsed() >= WINDOW {
            if brought < FLOOR {
                return Err(Error::Http(url.into(), "slow connection".into()));
            }
            (since, brought) = (Instant::now(), 0);
        }
    }
}

pub(crate) fn http(url: &str) -> impl FnOnce(ureq::Error) -> Error + '_ {
    move |e| Error::Http(url.into(), e.to_string())
}
