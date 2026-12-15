//! Host-owned tune files: resume journal and atomic recipe save.

use crate::source::Stop;
use serde_json::{Map, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Journal files the host owns. Scripts never name paths.
#[derive(Clone, Debug, Default)]
pub(crate) struct JournalPaths {
    pub journal: Option<PathBuf>,
    pub resume: Option<PathBuf>,
}

impl JournalPaths {
    pub(crate) fn parse(extra: &Map<String, Value>) -> Self {
        let path = |k: &str| {
            Some(PathBuf::from(
                extra.get(k)?.as_str().filter(|s| !s.is_empty())?,
            ))
        };
        let resume = path("resume");
        let journal = path("journal").or_else(|| resume.clone());
        Self { journal, resume }
    }

    /// Reads `--arg journal|resume`, refusing aliases and foreign files.
    pub(crate) fn of(extra: &Map<String, Value>, output: Option<&Path>) -> Result<Self, Stop> {
        let out = Self::parse(extra);
        let fail = |p: &Path, why: &str| Err(Stop::Failed(format!("{} {why}", p.display())));
        for p in [&out.journal, &out.resume].into_iter().flatten() {
            if output.is_some_and(|o| same_file(p, o)) {
                return fail(p, "is the --output");
            }
        }
        let fresh = match (&out.journal, &out.resume) {
            (Some(j), Some(r)) => !same_file(j, r),
            (Some(_), None) => true,
            _ => false,
        };
        if let Some(j) = &out.journal
            && fresh
            && std::fs::metadata(j).is_ok_and(|m| m.len() > 0)
        {
            return fail(j, "exists: resume it or pick a new journal");
        }
        Ok(out)
    }
}

/// `path` made absolute, through any symlinked parent.
fn resolved(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let dir = abs.parent().and_then(|d| d.canonicalize().ok());
    match (dir, abs.file_name()) {
        (Some(dir), Some(name)) => dir.join(name).canonicalize().unwrap_or(dir.join(name)),
        _ => abs,
    }
}

/// Same path, or one inode reached two ways.
fn same_file(a: &Path, b: &Path) -> bool {
    if resolved(a) == resolved(b) {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return x.dev() == y.dev() && x.ino() == y.ino();
        }
    }
    false
}

/// SHA-256 hex digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = bytes.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((bytes.len() as u64) * 8).to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, &b) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(b);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut k] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = k
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (k, g, f, e) = (g, f, e, d.wrapping_add(t1));
            (d, c, b, a) = (c, b, a, t1.wrapping_add(t2));
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, k]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Parses journal text into records and good prefix bytes.
fn parse_text(path: &Path, text: &str) -> Result<(Vec<Value>, usize), String> {
    let (mut out, mut good) = (Vec::new(), 0);
    for (n, line) in text.split_inclusive('\n').enumerate() {
        if !line.ends_with('\n') {
            break;
        }
        good += line.len();
        if line.trim().is_empty() {
            continue;
        }
        let rec = serde_json::from_str(line)
            .map_err(|e| format!("{}:{}: corrupt journal line: {e}", path.display(), n + 1))?;
        out.push(rec);
    }
    let headed = out.first().is_some_and(|r: &Value| r["kind"] == "header");
    if !headed && (good < text.len() || !out.is_empty()) {
        return Err(format!("{}: not a tune journal", path.display()));
    }
    Ok((out, good))
}

/// Reads the resume journal under a shared lock.
pub(crate) fn journal_read(paths: &JournalPaths) -> Result<Value, String> {
    let path = paths.resume.as_deref().ok_or("no resume journal")?;
    let io = |e: std::io::Error| format!("resume journal {}: {e}", path.display());
    let mut f = std::fs::File::open(path).map_err(io)?;
    f.lock_shared().map_err(io)?;
    let mut text = String::new();
    f.read_to_string(&mut text).map_err(io)?;
    let (records, good) = parse_text(path, &text)?;
    let torn = good < text.len();
    let digest = sha256_hex(&text.as_bytes()[..good]);
    Ok(serde_json::json!({
        "records": records, "torn": torn, "bytes": good, "digest": digest,
    }))
}

/// Locks, verifies digest, and commits validated records.
pub(crate) fn journal_commit(paths: &JournalPaths, args: &Value) -> Result<Value, String> {
    let path = paths.resume.as_deref().ok_or("no resume journal")?;
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    let copy = paths.journal.as_deref().filter(|j| !same_file(j, path));
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(copy.is_none());
    let mut f = opts.open(path).map_err(io)?;
    f.lock().map_err(io)?;
    let mut text = String::new();
    f.read_to_string(&mut text).map_err(io)?;
    let (records, good) = parse_text(path, &text)?;
    let want = |k: &str| args.get(k).and_then(Value::as_u64);
    let want_dig = args.get("digest").and_then(Value::as_str);
    let dig = sha256_hex(&text.as_bytes()[..good]);
    if want("records") != Some(records.len() as u64)
        || want("bytes") != Some(good as u64)
        || want_dig != Some(dig.as_str())
    {
        return Err(format!("{}: changed since it was checked", path.display()));
    }
    if let Some(j) = copy {
        write_fresh(j, &text[..good])?;
    } else if good < text.len() {
        f.set_len(good as u64)
            .and_then(|()| f.sync_all())
            .map_err(io)?;
    }
    Ok(Value::Null)
}

/// Appends `rec` to the journal as one JSON line.
pub(crate) fn journal_append(paths: &JournalPaths, rec: &Value) -> Result<Value, String> {
    let path = paths.journal.as_deref().ok_or("needs --arg journal")?;
    let line = format!("{rec}\n");
    if rec.get("kind").and_then(Value::as_str) == Some("header") {
        write_fresh(path, &line)?;
    } else {
        append_text(path, &line)?;
    }
    Ok(Value::Null)
}

fn write_fresh(path: &Path, text: &str) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)
        .map_err(io)?;
    f.lock().map_err(io)?;
    if f.metadata().map_err(io)?.len() > 0 {
        return Err(format!(
            "{} exists: resume it or pick a new journal",
            path.display()
        ));
    }
    f.write_all(text.as_bytes())
        .and_then(|()| f.sync_data())
        .map_err(io)
}

fn append_text(path: &Path, text: &str) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(io)?;
    f.lock().map_err(io)?;
    f.write_all(text.as_bytes())
        .and_then(|()| f.sync_data())
        .map_err(io)
}

/// Durably writes `text` through a renamed unique temp file.
pub(crate) fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    use std::hash::BuildHasher;
    let name = path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?;
    let pid = std::process::id();
    let nonce = std::collections::hash_map::RandomState::new().hash_one(pid);
    let mut tmp_name = name.to_os_string();
    tmp_name.push(format!(".{pid}.{nonce:x}.tmp"));
    let tmp = path.with_file_name(tmp_name);
    let mut f = std::fs::File::create_new(&tmp)?;
    let res = (|| {
        if let Ok(meta) = std::fs::metadata(path) {
            f.set_permissions(meta.permissions())?;
        }
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return res;
    }
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
    std::fs::File::open(dir.unwrap_or(Path::new(".")))?.sync_all()
}

/// Read timeout for status calls outside an apply wait.
const STATUS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Read timeout for one measurement.
pub(super) const MEASURE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3600);

/// In-process backend backed by a loaded `--tune` model slot.
pub(super) struct LocalBackend(pub(super) tessera_routes::Slot);

impl LocalBackend {
    fn tuner(&self) -> Result<&dyn tessera_tasks::api::Tune, String> {
        crate::task::model(&self.0)
            .tune
            .as_deref()
            .ok_or_else(|| "model was not loaded with --tune".into())
    }
}

impl super::Backend for LocalBackend {
    fn schema(&self) -> Result<Value, String> {
        Ok(self.tuner()?.schema())
    }

    fn recipe(&self) -> Result<Value, String> {
        Ok(self.tuner()?.recipe())
    }

    fn explain(&self, ask: &Value) -> Result<Value, String> {
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.explain(&bytes)
    }

    fn apply(&self, ask: &Value) -> Result<Value, String> {
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.apply(&bytes)
    }

    fn measure(&self, ask: &Value) -> Result<Value, String> {
        let m = crate::task::model(&self.0);
        let generator = m
            .generator
            .as_deref()
            .ok_or("loaded model does not generate")?;
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.measure(&bytes, m.tokens.as_ref(), generator)
    }
}

/// Remote HTTP backend talking to `tesserax serve --tune`.
pub(super) struct RemoteBackend {
    base: String,
    api_key: Option<String>,
    agent: ureq::Agent,
    deadline: std::cell::Cell<Option<std::time::Instant>>,
}

impl RemoteBackend {
    pub(super) fn new(url: &str) -> Self {
        let base = url
            .trim_end_matches('/')
            .trim_end_matches("/v1")
            .to_string();
        let agent = tessera_http::client::builder()
            .timeout_connect(std::time::Duration::from_secs(15))
            .build();
        Self {
            base,
            api_key: None,
            agent,
            deadline: std::cell::Cell::new(None),
        }
    }

    pub(super) fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key.filter(|k| !k.is_empty());
        self
    }

    fn auth(&self, req: ureq::Request) -> ureq::Request {
        match &self.api_key {
            Some(key) => req.set("Authorization", &format!("Bearer {key}")),
            None => req,
        }
    }

    /// Time left before the apply deadline, else `fallback`.
    fn left(&self, fallback: std::time::Duration) -> std::time::Duration {
        let left = |d: std::time::Instant| d.saturating_duration_since(std::time::Instant::now());
        self.deadline
            .get()
            .map_or(fallback, left)
            .max(std::time::Duration::from_millis(1))
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let req = self.auth(self.agent.get(&url).timeout(self.left(STATUS_TIMEOUT)));
        read_http(req.call())
    }

    pub(super) fn post(
        &self,
        path: &str,
        body: &Value,
        limit: std::time::Duration,
    ) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let req = self.auth(self.agent.post(&url).timeout(limit));
        read_http(req.send_json(body.clone()))
    }
}

fn read_http(resp: Result<ureq::Response, ureq::Error>) -> Result<Value, String> {
    match resp {
        Ok(ok) => ok.into_json::<Value>().map_err(|e| e.to_string()),
        Err(ureq::Error::Status(code, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            if let Ok(val) = serde_json::from_str::<Value>(&text)
                && let Some(msg) = val.pointer("/error/message").and_then(Value::as_str)
            {
                return Err(format!("HTTP {code}: {msg}"));
            }
            Err(format!("HTTP {code}: {text}"))
        }
        Err(ureq::Error::Transport(e)) => Err(e.to_string()),
    }
}

impl super::Backend for RemoteBackend {
    fn schema(&self) -> Result<Value, String> {
        self.get("/tune/schema")
    }

    fn recipe(&self) -> Result<Value, String> {
        self.get("/tune/recipe")
    }

    fn explain(&self, ask: &Value) -> Result<Value, String> {
        self.post("/tune/explain", ask, self.left(STATUS_TIMEOUT))
    }

    fn apply(&self, ask: &Value) -> Result<Value, String> {
        let out = self.post("/tune/apply", ask, self.left(STATUS_TIMEOUT));
        // A lost reply leaves the reload outcome unknown.
        out.map_err(|e| {
            if e.starts_with("HTTP ") {
                e
            } else {
                format!("reload did not settle: {e}")
            }
        })
    }

    fn measure(&self, ask: &Value) -> Result<Value, String> {
        self.post("/tune/measure", ask, self.left(MEASURE_TIMEOUT))
    }

    fn bound(&self, deadline: Option<std::time::Instant>) {
        self.deadline.set(deadline);
    }
}
