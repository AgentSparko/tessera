//! Disk-backed episodic recall.

mod bm25;
#[cfg(test)]
mod bm25_test;
mod chunk;
#[cfg(test)]
mod chunk_test;
#[cfg(test)]
mod recall_test;
mod store;

use crate::task::{Load, phase};
use bm25::{Bm25Index, Scope, dot_unit, fuse_gated, tokenize};
use chunk::chunk_text;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use store::{RecallStore, content_hash};
use tessera_bundle::Overrides;
use tessera_chat::Message;
use tessera_engine::progress::Progress;
use tessera_engine::{Settings, note};
use tessera_tasks::api::{Embed, Recall};
use tessera_tasks::embed::Threaded;

/// Optional callback producing a unit-normalized dense embedding for text.
type EmbedFn = Box<dyn Fn(&str) -> Option<Vec<f32>> + Send + Sync>;

const RECALL_HEAD: &str = "[Recalled Excerpts]";
const RECALL_TAIL: &str = "[End Recalled Excerpts]";

/// Configuration for disk-backed episodic recall.
#[derive(Clone, Debug)]
struct RecallConfig {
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

struct RecallInner {
    store: RecallStore,
    bm25: Bm25Index,
    /// Records that declare each name.
    defs: HashMap<String, Vec<usize>>,
    vecs: Vec<Vec<f32>>,
    embedder: Option<EmbedFn>,
}

/// Thread-safe disk-backed episodic recall store.
struct DiskRecall {
    cfg: RecallConfig,
    inner: Mutex<RecallInner>,
}

/// Opens disk-backed episodic recall when `--recall-store` is set.
pub(crate) fn open(load: &Load, settings: &Settings) -> Result<Option<Arc<dyn Recall>>, String> {
    let Some(dir) = load.given("--recall-store") else {
        let needs = [
            "--recall-embed",
            "--recall-lru-mb",
            "--recall-top-k",
            "--recall-max-chars",
        ];
        return match needs.into_iter().find(|f| load.on(f)) {
            Some(flag) => Err(format!("{flag} requires --recall-store")),
            None => Ok(None),
        };
    };
    if load.options.ranks.follows() {
        return Ok(None);
    }
    let mut cfg = RecallConfig::cold(dir.into());
    cfg.lru_bytes = load.count("--recall-lru-mb", 0).saturating_mul(1 << 20);
    cfg.top_k = load.count("--recall-top-k", cfg.top_k);
    cfg.max_chars = load.count("--recall-max-chars", cfg.max_chars);
    cfg.embed_model = load.given("--recall-embed").map(Into::into);
    let recall = phase(&load.options.progress, "disk recall", |p| {
        let mut embedder: Option<EmbedFn> = None;
        if let Some(dir) = &cfg.embed_model {
            let opened = Threaded::open(
                dir.clone(),
                settings.clone(),
                Overrides::default(),
                p.clone(),
            );
            let model = opened.map_err(|e| format!("recall embedder {}: {e}", dir.display()))?;
            embedder = Some(Box::new(move |text: &str| {
                model.embed(&[text.to_string()]).ok()?.vectors.pop()
            }));
        }
        DiskRecall::open(cfg, embedder, p)
    })?;
    Ok(Some(Arc::new(recall) as Arc<dyn Recall>))
}

impl DiskRecall {
    /// Opens the disk store with an optional dense embedder callback.
    pub fn open(
        cfg: RecallConfig,
        embedder: Option<EmbedFn>,
        progress: &Progress,
    ) -> Result<Self, String> {
        let error = |e| format!("recall store {}: {e}", cfg.store_dir.display());
        let store = RecallStore::open(&cfg.store_dir, cfg.lru_bytes).map_err(error)?;
        let emb_name = embedder.as_ref().map_or("bm25-only", |_| "hybrid");
        let mut inner = RecallInner {
            store,
            bm25: Bm25Index::default(),
            defs: HashMap::new(),
            vecs: Vec::new(),
            embedder,
        };
        while let Some(rec) = inner.store.next_record().map_err(error)? {
            inner.add(inner.store.len() - 1, rec.chain, rec.turn, &rec.text);
        }
        let st = inner.store.stats();
        note!(
            progress,
            "disk recall: {} ({} records, {} B disk, lru {} B, {emb_name})",
            inner.store.path().display(),
            st.records,
            st.disk_bytes,
            cfg.lru_bytes
        );
        Ok(Self {
            cfg,
            inner: Mutex::new(inner),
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
        if cutoff == 0 {
            if let Cow::Owned(aug) = self.augment_prompt(&query) {
                messages[last_u].content = Some(aug);
            }
            return;
        }
        let chains = message_chains(messages);
        let mut inner = self.inner.lock().expect("recall lock");
        for (turn, msg) in messages.iter().enumerate().take(cutoff) {
            if msg.role == "system" {
                continue;
            }
            let Some(text) = msg.content.as_deref() else {
                continue;
            };
            let clean = strip_recall(text);
            inner.index_text(chains[turn], turn as u32, clean.as_ref());
        }
        if query.len() > self.cfg.window_chars {
            let split_at = find_split(&query, self.cfg.window_chars);
            let (prefix, tail) = query.split_at(split_at);
            if !prefix.trim().is_empty() {
                inner.index_text(chains[last_u], last_u as u32, prefix);
                let head_doc = inner.bm25.first_doc(chains[last_u], last_u as u32);
                let scope = Scope {
                    chains: &chains,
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
            chains: &chains,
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
        let chains = [content_hash(prefix)];
        let mut inner = self.inner.lock().expect("recall lock");
        inner.index_text(chains[0], 0, prefix);
        let head_doc = inner.bm25.first_doc(chains[0], 0);
        let scope = Scope {
            chains: &chains,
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
    fn index_text(&mut self, chain: u64, turn: u32, text: &str) {
        for chunk in chunk_text(text, 120) {
            match self.store.append(chain, turn, &chunk) {
                Ok(Some(idx)) => self.add(idx, chain, turn, &chunk),
                Ok(None) => {}
                Err(e) => {
                    eprintln!("disk recall: append failed: {e}");
                    break;
                }
            }
        }
    }

    fn add(&mut self, idx: usize, chain: u64, turn: u32, text: &str) {
        self.bm25.add(idx, chain, turn, text);
        for name in chunk::defs(text) {
            let docs = self.defs.entry(name.to_string()).or_default();
            if !docs.contains(&idx) {
                docs.push(idx);
            }
        }
        if let Some(emb) = self.embedder.as_ref() {
            let v = emb(text).unwrap_or_default();
            if idx >= self.vecs.len() {
                self.vecs.resize(idx + 1, Vec::new());
            }
            self.vecs[idx] = v;
        }
    }

    /// The sole eligible record that declares each used name.
    fn dependencies(&self, chosen: &[(usize, String)], scope: Scope) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for (_, text) in chosen {
            for name in chunk::refs(text) {
                let Some(docs) = self.defs.get(name) else {
                    continue;
                };
                let mut live = docs
                    .iter()
                    .copied()
                    .filter(|&d| scope.allows(d, self.bm25.chain(d), self.bm25.turn(d)));
                let (Some(dep), None) = (live.next(), live.next()) else {
                    continue;
                };
                if !out.contains(&dep) && !chosen.iter().any(|(d, _)| *d == dep) {
                    out.push(dep);
                }
            }
        }
        out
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
            let size = text.chars().count();
            if size > cfg.max_chars - chars {
                continue;
            }
            chars += size;
            chosen.push((idx, text));
        }
        if chosen.is_empty() {
            return None;
        }
        for dep in self
            .dependencies(&chosen, scope)
            .into_iter()
            .take(cfg.top_k - chosen.len())
        {
            let Ok((text, ms)) = self.store.read_text(dep) else {
                continue;
            };
            pread_ms += ms;
            let size = text.chars().count();
            if size > cfg.max_chars - chars {
                continue;
            }
            chars += size;
            chosen.push((dep, text));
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
                !v.is_empty() && scope.allows(*d, self.bm25.chain(*d), self.bm25.turn(*d))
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

/// Hash of each message with all before it.
fn message_chains(messages: &[Message]) -> Vec<u64> {
    let mut at = 0u64;
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let text = msg.content.as_deref().map(strip_recall).unwrap_or_default();
        at = content_hash(&format!("{at:x}\0{}\0{text}", msg.role));
        out.push(at);
    }
    out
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
