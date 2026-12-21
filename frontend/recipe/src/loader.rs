//! Hub weights through a local model-loader, read in place.

use crate::dense;
use crate::hub::{Files, header_only, select_files};
use crate::magnet::find_entry_by_magnet;
use crate::manifest::{self, Pick};
use crate::{Error, io, pinned, safe_path};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::BuildHasher;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tessera_engine::ModelLoader;
use tessera_engine::note;
use tessera_engine::progress::{Progress, Unit};
use tessera_exlr8::Manifest;

/// The expert width fetched when a recipe names none.
const WIDTH: u32 = 3;

/// Seconds each long poll waits.
const WAIT: u64 = 60;

/// Seconds a placed request lives without renewal.
const TTL: u64 = 300;

/// Interval between lease renewals.
#[cfg(not(test))]
const RENEW: Duration = Duration::from_secs(60);
#[cfg(test)]
const RENEW: Duration = Duration::from_millis(15);

/// How long the saved state may lag a ready answer.
const LAG: Duration = Duration::from_secs(5);

/// Polls of one error at unchanged bytes before failing.
const STUCK: u32 = 10;

/// The priority of tesserax requests.
const PRIORITY: i32 = 10;

/// The first request, before the file list is known.
const FIRST: [&str; 2] = ["*.json", "manifests/*.json"];

#[cfg(windows)]
mod owner;

/// The local request API.
#[derive(Clone)]
pub(crate) struct Client {
    addr: String,
    token: Option<String>,
    #[cfg(windows)]
    owner: Option<(u32, u64)>,
}

/// One answer: status code and body.
type Answer = (u16, Vec<u8>);

impl Client {
    /// A client for `loader`. TCP needs a token.
    pub(crate) fn new(loader: &ModelLoader) -> Result<Self, Error> {
        if !loader.addr.starts_with("unix:") && loader.token.is_none() {
            let why = "a TCP local API needs MODEL_LOADER_LOCAL_TOKEN";
            return Err(Error::Http(loader.addr.clone(), why.into()));
        }
        let (addr, token) = (loader.addr.clone(), loader.token.clone());
        Ok(Client {
            addr,
            token,
            #[cfg(windows)]
            owner: loader.owner,
        })
    }

    fn fail(&self, why: impl std::fmt::Display) -> Error {
        Error::Http(format!("model-loader at {}", self.addr), why.to_string())
    }

    /// One HTTP/1.0 exchange. The server closes after the body.
    fn call(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        wait: u64,
    ) -> Result<Answer, Error> {
        let timeout = Some(Duration::from_secs(wait + 30));
        let mut head = format!("{method} {path} HTTP/1.0\r\nHost: localhost\r\n");
        if let Some(token) = &self.token {
            head.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        let body = body.unwrap_or_default();
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        let send = |s: &mut dyn Exchange| -> std::io::Result<Vec<u8>> {
            let mut raw = Vec::new();
            s.write_all(head.as_bytes())?;
            s.write_all(body)?;
            s.read_to_end(&mut raw).map(|_| raw)
        };
        let sent = match self.addr.strip_prefix("unix:") {
            #[cfg(unix)]
            Some(path) => UnixStream::connect(path).and_then(|mut s| {
                s.set_read_timeout(timeout)?;
                send(&mut s)
            }),
            #[cfg(not(unix))]
            Some(_) => Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "unix: addresses need a Unix host; set MODEL_LOADER=host:port and MODEL_LOADER_LOCAL_TOKEN",
            )),
            None => {
                let host = self.addr.trim_start_matches("http://");
                std::net::TcpStream::connect(host).and_then(|mut s| {
                    #[cfg(windows)]
                    if let Some(expected) = self.owner {
                        owner::verify(&s, expected)?;
                    }
                    s.set_read_timeout(timeout)?;
                    send(&mut s)
                })
            }
        };
        let hint = "is it running? MODEL_LOADER names its local API";
        let raw = sent.map_err(|e| self.fail(format!("{e} ({hint})")))?;
        let answer = parse(&raw).ok_or_else(|| self.fail("bad HTTP answer"))?;
        if answer.0 == 401 {
            let why = match self.token {
                Some(_) => "401: MODEL_LOADER_LOCAL_TOKEN is wrong",
                None => "401: it wants MODEL_LOADER_LOCAL_TOKEN",
            };
            return Err(self.fail(why));
        }
        Ok(answer)
    }

    /// `GET /catalog`.
    pub(crate) fn catalog(&self) -> Result<Vec<Entry>, Error> {
        let (code, body) = self.call("GET", "/catalog", None, 0)?;
        #[derive(Deserialize)]
        struct List {
            models: Vec<Entry>,
        }
        match (code, serde_json::from_slice::<List>(&body)) {
            (200, Ok(list)) => Ok(list.models),
            _ => Err(self.fail(format!("GET /catalog: HTTP {code}: {}", text(&body)))),
        }
    }

    /// `PUT /requests/{name}?ttl=`.
    pub(crate) fn put(&self, name: &str, ask: &Ask) -> Result<Status, Error> {
        let body = serde_json::to_vec(ask).map_err(|e| self.fail(e))?;
        let path = format!("/requests/{name}?ttl={TTL}s");
        let (code, body) = self.call("PUT", &path, Some(&body), 0)?;
        self.status(code, &body, &[200])
    }

    /// `DELETE /requests/{name}`.
    pub(crate) fn delete(&self, name: &str) -> Result<(), Error> {
        let (code, body) = self.call("DELETE", &format!("/requests/{name}"), None, 0)?;
        match code {
            200 | 204 | 404 => Ok(()),
            _ => Err(self.fail(format!(
                "DELETE /requests/{name}: HTTP {code}: {}",
                text(&body)
            ))),
        }
    }

    /// `GET /requests/{name}?wait=`, until ready, invalid or the wait ends.
    pub(crate) fn wait(&self, name: &str, secs: u64) -> Result<Status, Error> {
        let path = format!("/requests/{name}?wait={secs}s");
        let (code, body) = self.call("GET", &path, None, secs)?;
        self.status(code, &body, &[200, 422, 504])
    }

    fn status(&self, code: u16, body: &[u8], ok: &[u16]) -> Result<Status, Error> {
        match serde_json::from_slice::<Status>(body) {
            Ok(st) if ok.contains(&code) => Ok(st),
            _ => Err(self.fail(format!("HTTP {code}: {}", text(body)))),
        }
    }
}

/// A unix or TCP stream.
trait Exchange: Read + Write {}
impl<T: Read + Write> Exchange for T {}

/// The status code and body of a close-delimited answer.
fn parse(raw: &[u8]) -> Option<Answer> {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&raw[..end]).ok()?;
    let code = head.split(' ').nth(1)?.parse().ok()?;
    let mut body = &raw[end + 4..];
    for line in head.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key.eq_ignore_ascii_case("content-length") {
            let len: usize = value.trim().parse().ok()?;
            body = body.get(..len)?;
        }
    }
    Some((code, body.to_vec()))
}

fn text(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    text.trim().chars().take(500).collect()
}

/// One catalog model.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Entry {
    pub name: String,
    #[serde(default)]
    pub revision: String,
    #[serde(default)]
    pub source: Origin,
}

/// Where a catalog model comes from.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct Origin {
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub magnet: String,
}

/// A request body.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Ask {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub include: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ranges: Vec<Ranges>,
    pub priority: i32,
}

/// Byte ranges of one file.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Ranges {
    pub path: String,
    pub ranges: Vec<Span>,
}

/// One byte range.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Span {
    pub offset: u64,
    pub length: u64,
}

/// A request's status.
#[derive(Debug, Deserialize)]
pub(crate) struct Status {
    pub state: String,
    #[serde(default)]
    pub revision: String,
    #[serde(default)]
    pub bytes_total: u64,
    #[serde(default)]
    pub bytes_done: u64,
    #[serde(default)]
    pub error: String,
}

/// The catalog name and revision of `repo` at `revision`.
pub(crate) fn find_entry(
    entries: &[Entry],
    (repo, revision): (&str, &str),
    named: Option<&str>,
) -> Result<(String, Option<String>), Error> {
    let hub = |e: &Entry| {
        (e.source.kind.is_empty() || e.source.kind == "huggingface")
            && !e.source.repo.is_empty()
            && e.source.repo.eq_ignore_ascii_case(repo)
    };
    let mut hits: Vec<&Entry> = entries.iter().filter(|e| hub(e)).collect();
    if hits.is_empty() {
        // MODEL_LOADER_MODEL names it, as gr8 does.
        hits = entries
            .iter()
            .filter(|e| Some(e.name.as_str()) == named)
            .collect();
    }
    let rev_opt = |e: &Entry| (!e.revision.is_empty()).then(|| e.revision.clone());
    if let Some(hit) = hits.iter().find(|e| e.revision == revision) {
        return Ok((hit.name.clone(), rev_opt(hit)));
    }
    let names: BTreeSet<&str> = hits.iter().map(|e| e.name.as_str()).collect();
    let revisions: Vec<&str> = hits.iter().map(|e| e.revision.as_str()).collect();
    let fail = |why: String| Err(Error::Http(format!("model-loader catalog, {repo}"), why));
    match (names.len(), revisions.len()) {
        (0, _) => fail("no entry: add one to its catalog.yaml".into()),
        (1, 1) if pinned(revision) => Ok((hits[0].name.clone(), rev_opt(hits[0]))),
        _ => fail(format!(
            "no entry at {revision}, it has {}: pin the recipe to the catalog's \
             revision, or set the catalog entry's revision to {revision}",
            revisions.join(", ")
        )),
    }
}

/// A request name per catalog model and weight selection.
pub(crate) fn request_name(
    model: &str,
    width: Option<u32>,
    manifest: Option<&str>,
    file: Option<&str>,
    (files, draft): (Files, bool),
) -> String {
    let mut pick = match (file, manifest) {
        (Some(target), _) => format!("file-{target}"),
        (None, Some(manifest)) => manifest.to_string(),
        (None, None) => format!("k{}", width.unwrap_or(WIDTH)),
    };
    if !draft && file.is_none() {
        pick.push_str("-nodraft");
    }
    // Sizing must not replace a running model's weight request.
    let mut name = String::from(match files {
        Files::Whole => "tessera-",
        Files::Headers => "tessera.size-",
    });
    for c in format!("{model}-{pick}").chars() {
        let keep = c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
        name.push(if keep { c } else { '_' });
    }
    name.chars().take(128).collect()
}

/// One manifest file in the store.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct File {
    pub path: String,
    pub size: u64,
    #[serde(default)]
    pub segment_size: u64,
}

#[derive(Debug, Deserialize)]
struct Listing {
    #[serde(default)]
    commit: String,
    files: Vec<File>,
}

/// The store state of one file.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct Held {
    pub path: String,
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub whole_failed: bool,
    #[serde(default)]
    pub held: Option<Vec<(u64, u64)>>,
    #[serde(default)]
    pub segments_done: Vec<bool>,
}

#[derive(Debug, Deserialize)]
struct State {
    #[serde(default)]
    files: Option<Vec<Held>>,
}

/// The read side of one revision in the store.
pub(crate) struct Store {
    root: PathBuf,
    model: String,
    revision: String,
}

impl Store {
    pub(crate) fn new(root: &Path, model: &str, revision: &str) -> Result<Self, Error> {
        let ok = |s: &str| {
            !s.is_empty() && safe_path(s) && !s.split('/').any(|p| p.is_empty() || p == ".")
        };
        if !ok(model) || !ok(revision) {
            let why = "a catalog name or revision leaves the store";
            return Err(Error::Http(format!("{model}@{revision}"), why.into()));
        }
        let (root, model, revision) = (root.to_path_buf(), model.into(), revision.into());
        Ok(Store {
            root,
            model,
            revision,
        })
    }

    /// The revision's files, by manifest path.
    pub(crate) fn dir(&self) -> PathBuf {
        self.root
            .join("models")
            .join(&self.model)
            .join(&self.revision)
    }

    fn json(&self, kind: &str) -> PathBuf {
        let name = format!("{}.json", self.revision);
        self.root.join(kind).join(&self.model).join(name)
    }

    /// The manifest's commit and files, or `None` before one exists.
    fn listing(&self) -> Option<Listing> {
        let text = std::fs::read(self.json("manifests")).ok()?;
        serde_json::from_slice(&text).ok()
    }

    fn held(&self) -> BTreeMap<String, Held> {
        let text = std::fs::read(self.json("state")).unwrap_or_default();
        let state = serde_json::from_slice::<State>(&text).ok();
        let files = state.and_then(|s| s.files).unwrap_or_default();
        files.into_iter().map(|f| (f.path.clone(), f)).collect()
    }

    /// The pieces not held verified: whole `files`, then ranged paths.
    pub(crate) fn missing(
        &self,
        files: &BTreeSet<String>,
        ranges: &BTreeMap<String, Vec<(u64, u64)>>,
    ) -> Vec<String> {
        let Some(listing) = self.listing() else {
            return vec!["no manifest yet".into()];
        };
        let man: BTreeMap<&str, &File> =
            listing.files.iter().map(|f| (f.path.as_str(), f)).collect();
        let held = self.held();
        let mut out = Vec::new();
        for path in files {
            let whole = held
                .get(path)
                .is_some_and(|h| h.complete && !h.whole_failed);
            if !man.contains_key(path.as_str()) || !whole {
                out.push(path.clone());
            }
        }
        for (path, spans) in ranges {
            let ok = man
                .get(path.as_str())
                .is_some_and(|f| verified(f, held.get(path), spans));
            if !ok {
                out.push(path.clone());
            }
        }
        out
    }

    /// `missing`, read again while the saved state lags.
    fn settled(
        &self,
        files: &BTreeSet<String>,
        ranges: &BTreeMap<String, Vec<(u64, u64)>>,
    ) -> Vec<String> {
        let end = Instant::now() + LAG;
        loop {
            let bad = self.missing(files, ranges);
            if bad.is_empty() || Instant::now() >= end {
                return bad;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

/// Whether every `[a, b)` of `spans` is held verified.
pub(crate) fn verified(file: &File, held: Option<&Held>, spans: &[(u64, u64)]) -> bool {
    let Some(held) = held.filter(|h| !h.whole_failed) else {
        return false;
    };
    if held.complete {
        return true;
    }
    if file.segment_size == 0 {
        return false;
    }
    let count = file.size.div_ceil(file.segment_size);
    let runs = runs(held, count);
    // Every segment held, not complete: wait for its whole check.
    if runs == [(0, count)] {
        return false;
    }
    for &(a, b) in spans {
        if b <= a || b > file.size {
            return false;
        }
        let (first, last) = (a / file.segment_size, (b - 1) / file.segment_size);
        let at = runs.partition_point(|r| r.0 <= first);
        if at == 0 || last >= runs[at - 1].1 {
            return false;
        }
    }
    true
}

/// Held segments as sorted, joined half-open runs.
pub(crate) fn runs(held: &Held, count: u64) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut add = |lo: u64, hi: u64| match out.last_mut() {
        Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
        _ => out.push((lo, hi)),
    };
    match &held.held {
        Some(list) => {
            let mut list = list.clone();
            list.sort_unstable();
            for (lo, hi) in list {
                let hi = hi.min(count);
                if lo < hi {
                    add(lo, hi);
                }
            }
        }
        None => {
            for (i, done) in (0u64..count).zip(&held.segments_done) {
                if *done {
                    add(i, i + 1);
                }
            }
        }
    }
    out
}

/// One revision's request, grown as the plan is learned.
struct Job<'a> {
    client: Client,
    progress: &'a Progress,
    name: String,
    model: String,
    revision: Option<String>,
    include: BTreeSet<String>,
    ranges: BTreeMap<String, Vec<(u64, u64)>>,
    placed: bool,
    kept: bool,
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        if self.placed && !self.kept {
            let _ = self.client.delete(&self.name);
        }
    }
}

struct Lease {
    client: Client,
    name: String,
    ask: Ask,
}

struct Leases {
    active: Mutex<BTreeMap<(String, String), Lease>>,
    wake: Condvar,
    io: Mutex<()>,
    started: AtomicBool,
}

static LEASES: OnceLock<Leases> = OnceLock::new();

fn leases() -> &'static Leases {
    LEASES.get_or_init(|| Leases {
        active: Mutex::new(BTreeMap::new()),
        wake: Condvar::new(),
        io: Mutex::new(()),
        started: AtomicBool::new(false),
    })
}

fn keep_lease(client: Client, name: String, ask: Ask) {
    let state = leases();
    let key = (client.addr.clone(), name.clone());
    let lease = Lease { client, name, ask };
    state
        .active
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, lease);
    if !state.started.swap(true, Ordering::AcqRel) {
        let _ = std::thread::Builder::new()
            .name("model-loader-lease".into())
            .spawn(move || renew_loop(state));
    }
}

fn renew_loop(state: &'static Leases) {
    let mut guard = state.active.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let (next, _) = state
            .wake
            .wait_timeout(guard, RENEW)
            .unwrap_or_else(|e| e.into_inner());
        guard = next;
        if guard.is_empty() {
            continue;
        }
        drop(guard);
        renew_once(state);
        guard = state.active.lock().unwrap_or_else(|e| e.into_inner());
    }
}

fn renew_once(state: &Leases) {
    let _io = state.io.lock().unwrap_or_else(|e| e.into_inner());
    let items: Vec<(Client, String, Ask)> = {
        let active = state.active.lock().unwrap_or_else(|e| e.into_inner());
        active
            .values()
            .map(|l| (l.client.clone(), l.name.clone(), l.ask.clone()))
            .collect()
    };
    for (client, name, ask) in items {
        let _ = client.put(&name, &ask);
    }
}

/// Releases every model-loader request held by this process.
pub fn release_requests() {
    let Some(state) = LEASES.get() else {
        return;
    };
    let _io = state.io.lock().unwrap_or_else(|e| e.into_inner());
    let items: Vec<Lease> = {
        let mut active = state.active.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *active).into_values().collect()
    };
    for lease in items {
        let _ = lease.client.delete(&lease.name);
    }
}

fn process_tag() -> &'static str {
    static TAG: OnceLock<String> = OnceLock::new();
    TAG.get_or_init(|| {
        let id = RandomState::new().hash_one(std::process::id()) as u32;
        format!("{id:08x}")
    })
}

fn scoped_name(base: &str) -> String {
    let tag = process_tag();
    let head: String = base.chars().take(128 - tag.len() - 1).collect();
    format!("{head}-{tag}")
}

impl Job<'_> {
    fn body(&self) -> Ask {
        let mut ranges = Vec::new();
        for (path, spans) in &self.ranges {
            let spans = dense::join(spans.clone(), 0);
            let spans = spans.iter().map(|&(a, b)| Span {
                offset: a,
                length: b - a,
            });
            ranges.push(Ranges {
                path: path.clone(),
                ranges: spans.collect(),
            });
        }
        Ask {
            model: self.model.clone(),
            revision: self.revision.clone(),
            include: self.include.iter().cloned().collect(),
            ranges,
            priority: PRIORITY,
        }
    }

    /// Puts the request and waits until it is held.
    fn ask(&mut self, what: &str) -> Result<Status, Error> {
        let body = self.body();
        let mut st = self.client.put(&self.name, &body)?;
        let mut renewed = Instant::now();
        self.placed = true;
        let label = format!("model-loader {}: {what}", self.model);
        let step = self.progress.step(label, Unit::Bytes, Some(st.bytes_total));
        let mut stuck = 0;
        while st.state != "ready" && st.state != "invalid" && stuck < STUCK {
            step.set_total(st.bytes_total);
            step.set(st.bytes_done);
            if !st.error.is_empty() && stuck == 0 {
                note!(
                    self.progress,
                    "tesserax: model-loader {}: {}",
                    self.model,
                    st.error
                );
            }
            let seen = (st.error.clone(), st.bytes_done);
            if renewed.elapsed() >= RENEW {
                st = self.client.put(&self.name, &body)?;
                renewed = Instant::now();
                if st.state == "ready" || st.state == "invalid" {
                    break;
                }
            }
            st = self.client.wait(&self.name, WAIT)?;
            // A new error or new bytes restarts the count.
            let same = !st.error.is_empty() && (st.error.clone(), st.bytes_done) == seen;
            stuck = if same { stuck + 1 } else { 0 };
        }
        step.finish();
        let why = match st.state.as_str() {
            "ready" => {
                self.revision = Some(st.revision.clone());
                return Ok(st);
            }
            "invalid" => "is invalid".to_string(),
            _ => format!("is stuck after {STUCK} polls"),
        };
        let why = format!("request {} {why}: {}", self.name, st.error);
        Err(Error::Http(format!("model-loader {}", self.model), why))
    }
}

/// How a model-loader snapshot locates its catalog entry.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Target<'a> {
    /// Hugging Face `repo` and `revision`, with optional peer-to-peer `magnet` fallback.
    Hub {
        repo: &'a str,
        revision: &'a str,
        magnet: Option<&'a str>,
        magnet_revision: Option<&'a str>,
        p2p: bool,
    },
    /// Peer-to-peer-only `magnet` URI with optional catalog `revision`.
    Magnet {
        magnet: &'a str,
        revision: Option<&'a str>,
    },
}

/// The recipe files of `repo` at `revision`, held by `loader`.
pub(crate) fn snapshot(
    loader: &ModelLoader,
    (repo, revision): (&str, &str),
    width: Option<u32>,
    manifest: Option<&str>,
    file: Option<&str>,
    (files, draft): (Files, bool),
    progress: &Progress,
) -> Result<PathBuf, Error> {
    snapshot_target(
        loader,
        Target::Hub {
            repo,
            revision,
            magnet: None,
            magnet_revision: None,
            p2p: false,
        },
        width,
        manifest,
        file,
        (files, draft),
        progress,
    )
}

/// The recipe files of `target`, held by `loader`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn snapshot_target(
    loader: &ModelLoader,
    target: Target<'_>,
    width: Option<u32>,
    manifest: Option<&str>,
    file: Option<&str>,
    (files, draft): (Files, bool),
    progress: &Progress,
) -> Result<PathBuf, Error> {
    let client = Client::new(loader)?;
    let catalog = client.catalog()?;
    let (model, ask_rev, label, expected_commit) = match target {
        Target::Hub {
            repo,
            revision,
            magnet,
            magnet_revision,
            p2p,
        } => match find_entry(&catalog, (repo, revision), loader.model.as_deref()) {
            Ok((model, ask_rev)) => (
                model,
                ask_rev,
                repo.to_string(),
                pinned(revision).then_some(revision),
            ),
            Err(hub_err) => match magnet.filter(|_| p2p) {
                Some(uri) => {
                    let rev = magnet_revision.or((!revision.is_empty()).then_some(revision));
                    let (model, ask_rev) =
                        find_entry_by_magnet(&catalog, uri, rev, loader.model.as_deref())
                            .map_err(|_| hub_err)?;
                    (model, ask_rev, repo.to_string(), None)
                }
                None => return Err(hub_err),
            },
        },
        Target::Magnet { magnet, revision } => {
            let (model, ask_rev) =
                find_entry_by_magnet(&catalog, magnet, revision, loader.model.as_deref())?;
            let label = model.clone();
            (model, ask_rev, label, None)
        }
    };
    let mut job = Job {
        client,
        progress,
        name: scoped_name(&request_name(&model, width, manifest, file, (files, draft))),
        model: model.clone(),
        revision: ask_rev,
        include: FIRST.iter().map(|s| s.to_string()).collect(),
        ranges: BTreeMap::new(),
        placed: false,
        kept: false,
    };
    let st = job.ask("the file list")?;
    let store = Store::new(&loader.store, &model, &st.revision)?;
    let where_ = || format!("model-loader {model}@{}", st.revision);
    let none = "ready, but the store has no manifest: is MODEL_LOADER_STORE its store?";
    let listing = store
        .listing()
        .ok_or_else(|| Error::Http(where_(), none.into()))?;
    if let Some(pin) = expected_commit
        && !listing.commit.is_empty()
        && listing.commit != pin
    {
        let why = format!("it is commit {}, the recipe pins {pin}", listing.commit);
        return Err(Error::Http(where_(), why));
    }
    let names: Vec<String> = listing.files.iter().map(|f| f.path.clone()).collect();
    let sizes: BTreeMap<&str, u64> = listing
        .files
        .iter()
        .map(|f| (f.path.as_str(), f.size))
        .collect();
    let dir = store.dir();
    let (read, want) = select_files(
        &label,
        &names,
        &dir,
        (width, manifest, file, draft),
        |_| Ok(()),
        |name| read_manifest(&mut job, (&label, name), (&names, &sizes), &dir),
    )?;
    if !want.iter().all(|name| safe_path(name)) {
        return Err(Error::Source(label, "unsafe file path in repository"));
    }
    let widths = read.dense();
    let mut shards = Vec::new();
    let mut whole = BTreeSet::new();
    for name in want {
        let size = sizes[name];
        if header_only(files, name, size) {
            if name.ends_with(".safetensors") {
                shards.push((name.to_string(), size));
            } else {
                // One segment creates a full-length sparse bin or pack.
                job.ranges.insert(name.to_string(), vec![(0, 1)]);
            }
        } else if files == Files::Whole && dense::is_layer_shard(name) && !widths.is_empty() {
            shards.push((name.to_string(), size));
        } else {
            whole.insert(name.to_string());
        }
    }
    let heads = headers(&mut job, &shards, &dir)?;
    for ((name, size), head) in shards.into_iter().zip(heads) {
        let spans = match files {
            Files::Headers => manifest::small_ranges(&name, &head, size)?,
            Files::Whole => {
                dense::spans(&head, size, widths).map_err(|e| Error::Http(name.clone(), e))?
            }
        };
        job.ranges.entry(name).or_default().extend(spans);
    }
    job.include.extend(whole.iter().cloned());
    job.ask("the recipe's weights")?;
    let bad = store.settled(&whole, &job.ranges);
    if !bad.is_empty() {
        let why = format!("ready, but the store does not hold {}", bad.join(", "));
        return Err(Error::Http(where_(), why));
    }
    job.kept = true;
    keep_lease(job.client.clone(), job.name.clone(), job.body());
    Ok(dir)
}

/// The safetensors headers of `files`, through two requests.
fn headers(job: &mut Job, files: &[(String, u64)], dir: &Path) -> Result<Vec<Vec<u8>>, Error> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    for (name, _) in files {
        job.ranges.entry(name.clone()).or_default().push((0, 8));
    }
    job.ask("header sizes")?;
    for (name, size) in files {
        let path = dir.join(name);
        let mut len = [0u8; 8];
        let mut file = std::fs::File::open(&path).map_err(io(&path))?;
        file.read_exact(&mut len).map_err(io(&path))?;
        let len = u64::from_le_bytes(len);
        manifest::check_header_len(name, len, Some(*size))?;
        let end = len + 8;
        job.ranges.entry(name.clone()).or_default().push((0, end));
    }
    job.ask("headers")?;
    let mut out = Vec::new();
    for (name, _) in files {
        out.push(manifest::read_header(&dir.join(name))?);
    }
    Ok(out)
}

/// Fetches one exlr8 manifest through `job` and reads it.
fn read_manifest(
    job: &mut Job,
    (repo, name): (&str, &str),
    (names, sizes): (&[String], &BTreeMap<&str, u64>),
    dir: &Path,
) -> Result<Manifest, Error> {
    let (label, text) = match manifest::pick_manifest(repo, name, names)? {
        Pick::Json(file) => {
            let path = dir.join(&file);
            let text = std::fs::read_to_string(&path).map_err(io(&path))?;
            (path.display().to_string(), text)
        }
        Pick::Safe(file) => {
            let path = dir.join(&file);
            let size = sizes[file.as_str()];
            let header = headers(job, &[(file, size)], dir)?.remove(0);
            let label = path.display().to_string();
            let text =
                manifest::safe_manifest(&header).map_err(|e| Error::Http(label.clone(), e))?;
            (label, text)
        }
    };
    Manifest::parse(&text).map_err(|e| Error::Http(label, e))
}
