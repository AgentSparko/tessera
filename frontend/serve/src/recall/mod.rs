//! Disk-backed episodic recall and `--bounded-kv` spec parsing.

mod bm25;
#[cfg(test)]
mod recall_test;
mod store;

use bm25::{Bm25Index, Scope, dot_unit, fuse_gated, tokenize};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Mutex;
use store::{RecallStore, chunk_text, content_hash};
use tessera_chat::Message;
use tessera_engine::progress::Progress;
use tessera_engine::{BoundedKvConfig, BoundedKvMode, note};

/// Optional callback producing a unit-normalized dense embedding for text.
pub(crate) type EmbedFn = Box<dyn Fn(&str) -> Option<Vec<f32>> + Send + Sync>;

const RECALL_HEAD: &str = "[Recalled Excerpts]";
const RECALL_TAIL: &str = "[End Recalled Excerpts]";

/// Configuration for disk-backed episodic recall.
#[derive(Clone, Debug)]
pub(crate) struct RecallConfig {
    pub store_dir: PathBuf,
    pub lru_bytes: usize,
    pub embed_model: Option<PathBuf>,
    pub window_chars: usize,
    pub window_turns: usize,
    pub top_k: usize,
    pub max_chars: usize,
    pub min_bm25: f32,
    pub min_cos: f32,
}

impl RecallConfig {
    /// Default cold-disk configuration rooted at `store_dir`.
    pub fn cold(store_dir: PathBuf) -> Self {
        Self {
            store_dir,
            lru_bytes: 0,
            embed_model: None,
            window_chars: 2048,
            window_turns: 4,
            top_k: 6,
            max_chars: 2800,
            min_bm25: 1.8,
            min_cos: 0.35,
        }
    }
}

/// Parses `--bounded-kv` CLI or recipe values (`merge[:S,M,W,H]`).
pub(crate) fn parse_bounded_spec(spec: &str) -> Result<Option<BoundedKvConfig>, String> {
    let raw = spec.trim();
    if matches!(raw, "" | "off" | "none" | "full") {
        return Ok(None);
    }
    let (mode_s, dims_s) = match raw.split_once(':') {
        Some((m, d)) => (m.trim(), Some(d.trim())),
        None => (raw, None),
    };
    let mode = match mode_s {
        "merge" => BoundedKvMode::Merge,
        "streaming" | "stream" => BoundedKvMode::Streaming,
        other => {
            return Err(format!(
                "unknown --bounded-kv mode `{other}` (use merge, streaming, or off)"
            ));
        }
    };
    let mut cfg = BoundedKvConfig {
        mode,
        weight_penalty: 0.0,
        ..BoundedKvConfig::default()
    };
    if mode == BoundedKvMode::Streaming && dims_s.is_none() {
        cfg.merged = 0;
        cfg.window = 1536;
    }
    if let Some(dims) = dims_s {
        let vals: Vec<usize> = dims
            .split(',')
            .map(|p| {
                p.trim()
                    .parse::<usize>()
                    .map_err(|_| format!("bad --bounded-kv integer `{p}`"))
            })
            .collect::<Result<_, _>>()?;
        match vals.as_slice() {
            [s, m, w, h] => {
                (cfg.sinks, cfg.merged, cfg.window, cfg.slack) = (*s, *m, *w, *h);
            }
            _ => {
                return Err("--bounded-kv budget expects S,M,W,H (multiples of 64)".into());
            }
        }
    }
    cfg.validate()?;
    Ok(Some(cfg))
}

struct RecallInner {
    store: RecallStore,
    bm25: Bm25Index,
    // TODO: persist f16 vectors in sidecar to avoid reopen re-embed.
    vecs: Vec<Vec<f32>>,
    embedder: Option<EmbedFn>,
}

/// Thread-safe disk-backed episodic recall store.
pub(crate) struct DiskRecall {
    cfg: RecallConfig,
    inner: Mutex<RecallInner>,
}

impl DiskRecall {
    /// Opens the disk store with an optional dense embedder callback.
    pub fn open(
        cfg: RecallConfig,
        embedder: Option<EmbedFn>,
        progress: &Progress,
    ) -> Result<Self, String> {
        let (store, existing) = RecallStore::open(&cfg.store_dir, cfg.lru_bytes)
            .map_err(|e| format!("recall store {}: {e}", cfg.store_dir.display()))?;
        let mut bm25 = Bm25Index::default();
        let mut vecs = Vec::new();
        for (idx, session, turn, text) in &existing {
            bm25.add(*idx, *session, *turn, text);
            if let Some(emb) = embedder.as_ref() {
                vecs.push(emb(text).unwrap_or_default());
            }
        }
        let st = store.stats();
        let emb_name = embedder.as_ref().map_or("bm25-only", |_| "hybrid");
        note!(
            progress,
            "disk recall: {} ({} records, {} B disk, lru {} B, {emb_name})",
            store.path().display(),
            st.records,
            st.disk_bytes,
            cfg.lru_bytes
        );
        Ok(Self {
            cfg,
            inner: Mutex::new(RecallInner {
                store,
                bm25,
                vecs,
                embedder,
            }),
        })
    }

    /// Indexes overflow history and injects recalled excerpts into chat.
    pub fn augment_messages(&self, messages: &mut [Message]) {
        let Some(last_u) = messages.iter().rposition(|m| m.role == "user") else {
            return;
        };
        let query = match messages[last_u].content.as_deref() {
            Some(s) if !s.trim().is_empty() => strip_recall(s).into_owned(),
            _ => return,
        };
        let cutoff = last_u.saturating_sub(self.cfg.window_turns);
        if cutoff == 0 && query.len() > self.cfg.window_chars {
            if let Cow::Owned(aug) = self.augment_prompt(&query) {
                messages[last_u].content = Some(aug);
            }
            return;
        }
        let session = session_of_messages(messages);
        let mut inner = self.inner.lock().expect("recall lock");
        for (turn, msg) in messages.iter().enumerate().take(cutoff) {
            if msg.role == "system" {
                continue;
            }
            let Some(text) = msg.content.as_deref() else {
                continue;
            };
            let clean = strip_recall(text);
            inner.index_text(session, turn as u32, clean.as_ref());
        }
        if query.len() > self.cfg.window_chars {
            let split_at = find_split(&query, self.cfg.window_chars);
            let (prefix, tail) = query.split_at(split_at);
            if !prefix.trim().is_empty() {
                inner.index_text(session, last_u as u32, prefix);
                let head_doc = inner.bm25.first_doc(session, last_u as u32);
                let scope = Scope {
                    session,
                    exclude_turns: Some((cutoff as u32, last_u as u32)),
                    max_doc: Some(inner.store.len()),
                };
                let hits = inner.recall_with_fallback(&self.cfg, prefix, tail, scope, head_doc);
                if let Some((block, n, pread_ms)) = hits {
                    inner.log_recall(n, pread_ms);
                    messages[last_u].content = Some(format!(
                        "{}\n\n{block}\n\n{}",
                        prefix.trim_end(),
                        tail.trim_start()
                    ));
                }
                return;
            }
        }
        if inner.store.len() == 0 {
            return;
        }
        let scope = Scope {
            session,
            exclude_turns: Some((cutoff as u32, u32::MAX)),
            max_doc: None,
        };
        let hits = inner.recall(&self.cfg, &query, scope);
        if let Some((block, n, pread_ms)) = hits {
            inner.log_recall(n, pread_ms);
            messages[last_u].content = Some(format!("{block}\n\n{query}"));
        }
    }

    /// Indexes overflow prefix of a long prompt and injects excerpts.
    pub fn augment_prompt<'a>(&self, prompt: &'a str) -> Cow<'a, str> {
        if prompt.len() <= self.cfg.window_chars {
            return Cow::Borrowed(prompt);
        }
        let split_at = find_split(prompt, self.cfg.window_chars);
        let (prefix, tail) = prompt.split_at(split_at);
        if prefix.trim().is_empty() {
            return Cow::Borrowed(prompt);
        }
        let session = session_of_prompt(prefix);
        let mut inner = self.inner.lock().expect("recall lock");
        inner.index_text(session, 0, prefix);
        let head_doc = inner.bm25.first_doc(session, 0);
        let scope = Scope {
            session,
            exclude_turns: None,
            max_doc: Some(inner.store.len()),
        };
        let hits = inner.recall_with_fallback(&self.cfg, prefix, tail, scope, head_doc);
        if let Some((block, n, pread_ms)) = hits {
            inner.log_recall(n, pread_ms);
            return Cow::Owned(format!(
                "{}\n\n{block}\n\n{}",
                prefix.trim_end(),
                tail.trim_start()
            ));
        }
        Cow::Borrowed(prompt)
    }

    /// Snapshot of disk and RAM index telemetry.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> store::RecallStats {
        let inner = self.inner.lock().expect("recall lock");
        let mut st = inner.store.stats();
        st.ram_index_bytes += inner.bm25.ram_bytes();
        st
    }
}

impl RecallInner {
    fn index_text(&mut self, session: u64, turn: u32, text: &str) {
        for chunk in chunk_text(text, 120) {
            if let Ok(Some(idx)) = self.store.append(session, turn, &chunk) {
                self.bm25.add(idx, session, turn, &chunk);
                if let Some(emb) = self.embedder.as_ref() {
                    let v = emb(&chunk).unwrap_or_default();
                    if idx >= self.vecs.len() {
                        self.vecs.resize(idx + 1, Vec::new());
                    }
                    self.vecs[idx] = v;
                }
            }
        }
    }

    fn log_recall(&self, n: usize, pread_ms: f64) {
        let st = self.store.stats();
        let ram = st.ram_index_bytes + self.bm25.ram_bytes();
        eprintln!(
            "disk recall: indexed={} ({} B, ram {} B, lru {} B, reads {}) recalled={n} pread={pread_ms:.2}ms",
            st.records, st.disk_bytes, ram, st.lru_bytes, st.disk_reads
        );
    }

    fn recall_with_fallback(
        &mut self,
        cfg: &RecallConfig,
        prefix: &str,
        tail: &str,
        scope: Scope,
        head_doc: Option<usize>,
    ) -> Option<(String, usize, f64)> {
        let tail_q = extract_query(tail);
        let head_q = extract_head(prefix);
        if has_head_cue(tail_q) {
            if !head_q.is_empty()
                && head_q != tail_q
                && let Some(hit) = self.recall_inner(cfg, head_q, scope, head_doc)
            {
                return Some(hit);
            }
            return self.recall(cfg, tail_q, scope);
        }
        if let Some(hit) = self.recall(cfg, tail_q, scope) {
            return Some(hit);
        }
        if tokenize(tail_q).len() <= 4 && !head_q.is_empty() && head_q != tail_q {
            return self.recall_inner(cfg, head_q, scope, head_doc);
        }
        None
    }

    fn recall(
        &mut self,
        cfg: &RecallConfig,
        query: &str,
        scope: Scope,
    ) -> Option<(String, usize, f64)> {
        self.recall_inner(cfg, query, scope, None)
    }

    fn recall_inner(
        &mut self,
        cfg: &RecallConfig,
        query: &str,
        scope: Scope,
        require_other: Option<usize>,
    ) -> Option<(String, usize, f64)> {
        let bm = self.bm25.score_expanded(query, scope, cfg.min_bm25);
        let dense = self.dense_scores(query, scope);
        let picked = fuse_gated(&bm, &dense, cfg.min_bm25, cfg.min_cos, cfg.top_k);
        if picked.is_empty() {
            return None;
        }
        if let Some(h) = require_other
            && !picked.iter().any(|&d| d != h)
        {
            return None;
        }
        let mut chosen: Vec<(usize, String)> = Vec::new();
        let mut chars = 0usize;
        let mut pread_ms = 0.0f64;
        for idx in picked {
            let Ok((text, ms)) = self.store.read_text(idx) else {
                continue;
            };
            pread_ms += ms;
            if !chosen.is_empty() && chars + text.len() > cfg.max_chars {
                break;
            }
            chars += text.len();
            chosen.push((idx, text));
        }
        if chosen.is_empty() {
            return None;
        }
        chosen.sort_by_key(|(idx, _)| *idx);
        let count = chosen.len();
        let mut out = String::from(RECALL_HEAD);
        for (_, text) in chosen {
            out.push_str("\n- ");
            out.push_str(&text);
        }
        out.push('\n');
        out.push_str(RECALL_TAIL);
        Some((out, count, pread_ms))
    }

    fn dense_scores(&mut self, query: &str, scope: Scope) -> Vec<(usize, f32)> {
        let Some(emb) = self.embedder.as_ref() else {
            return Vec::new();
        };
        let Some(qv) = emb(query) else {
            return Vec::new();
        };
        let mut out: Vec<(usize, f32)> = self
            .vecs
            .iter()
            .enumerate()
            .filter(|(d, v)| {
                !v.is_empty() && scope.allows(*d, self.bm25.session(*d), self.bm25.turn(*d))
            })
            .map(|(d, v)| (d, dot_unit(&qv, v)))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }
}

impl tessera_tasks::api::Recall for DiskRecall {
    fn augment_messages(&self, messages: &mut [Message]) {
        DiskRecall::augment_messages(self, messages);
    }

    fn augment_prompt<'a>(&self, prompt: &'a str) -> Cow<'a, str> {
        DiskRecall::augment_prompt(self, prompt)
    }
}

fn strip_recall(text: &str) -> Cow<'_, str> {
    let Some(start) = text.find(RECALL_HEAD) else {
        return Cow::Borrowed(text);
    };
    let Some(rel_end) = text[start..].find(RECALL_TAIL) else {
        return Cow::Borrowed(text);
    };
    let end = start + rel_end + RECALL_TAIL.len();
    let before = text[..start].trim_end();
    let after = text[end..].trim_start();
    match (before.is_empty(), after.is_empty()) {
        (true, _) => Cow::Borrowed(after),
        (_, true) => Cow::Borrowed(before),
        (false, false) => Cow::Owned(format!("{before}\n\n{after}")),
    }
}

fn session_of_messages(messages: &[Message]) -> u64 {
    let mut key = String::new();
    if let Some(sys) = messages
        .iter()
        .find(|m| m.role == "system")
        .and_then(|m| m.content.as_deref())
    {
        key.push_str(sys.trim());
        key.push('\0');
    }
    if let Some(first_u) = messages
        .iter()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_deref())
    {
        key.push_str(strip_recall(first_u).trim());
    }
    content_hash(&key)
}

fn session_of_prompt(prefix: &str) -> u64 {
    content_hash(prefix.trim())
}

fn find_split(prompt: &str, window_chars: usize) -> usize {
    let target = prompt.len().saturating_sub(window_chars);
    let mut at = target;
    while at < prompt.len() && !prompt.is_char_boundary(at) {
        at += 1;
    }
    if let Some(rel) = prompt[..at].rfind("\n\n") {
        return rel + 2;
    }
    if let Some(rel) = prompt[..at].rfind('\n') {
        return rel + 1;
    }
    at
}

fn extract_query(tail: &str) -> &str {
    let trimmed = tail.trim();
    if let Some(pos) = trimmed.rfind("\n\n") {
        let last = trimmed[pos + 2..].trim();
        if last.len() >= 8 {
            return last;
        }
    }
    trimmed
}

fn extract_head(prefix: &str) -> &str {
    let trimmed = prefix.trim_start();
    let mut end = trimmed.len().min(512);
    while end < trimmed.len() && !trimmed.is_char_boundary(end) {
        end += 1;
    }
    let slice = &trimmed[..end];
    if let Some(pos) = slice.find("\n\n")
        && pos >= 16
    {
        return slice[..pos].trim();
    }
    slice.trim()
}

fn has_head_cue(query: &str) -> bool {
    let low = query.to_ascii_lowercase();
    const CUES: &[&str] = &[
        "at the very beginning",
        "at the beginning",
        "requested earlier",
        "stated above",
        "initial prompt",
        "earlier question",
        "task above",
    ];
    CUES.iter().any(|c| low.contains(c))
}
