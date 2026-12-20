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
#[cfg(test)]
mod store_test;

use crate::task::{Flag, Load, phase};
use bm25::{
    Bm25Index, Scope, centered_cos, centroid_denom, dot_unit, fuse_gated_mmr, is_followup_only,
    normalize_l2, split_sub_queries, tokenize, unit_centroid,
};
use chunk::chunk_text;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use store::{RecallStore, VecStore, content_hash};
use tessera_bundle::Overrides;
use tessera_chat::{Message, MessagePart};
use tessera_engine::progress::Progress;
use tessera_engine::{DenseScorer, Settings, note};
use tessera_tasks::api::{Embed, Recall};
use tessera_tasks::embed::Threaded;

/// Raw and centroid-centered dense rankings with scoped centroid.
struct DenseRanking {
    raw: Vec<(usize, f32)>,
    centered: Vec<(usize, f32)>,
    centroid: Option<Vec<f32>>,
}

/// Optional callback producing a unit-normalized dense embedding for text.
type EmbedFn = Box<dyn Fn(&str) -> Option<Vec<f32>> + Send + Sync>;

const RECALL_HEAD: &str = "[Recalled Excerpts]";
const RECALL_TAIL: &str = "[End Recalled Excerpts]";

/// Storage residency tier for episodic recall records and dense scoring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RecallTier {
    #[default]
    Nvme,
    Sysmem,
    Gpu,
}

impl RecallTier {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "nvme" | "disk" => Ok(Self::Nvme),
            "sysmem" | "ram" | "memory" => Ok(Self::Sysmem),
            "gpu" | "vram" => Ok(Self::Gpu),
            _ => Err("--recall-tier expects nvme, sysmem or gpu".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Sysmem => "sysmem",
            Self::Gpu => "gpu",
        }
    }
}

pub(crate) const TIER: Flag = Flag {
    check: |v| RecallTier::parse(v).is_ok(),
    ..Flag::text("--recall-tier", "<nvme|sysmem|gpu>")
};

/// Configuration for episodic recall storage and retrieval.
#[derive(Clone, Debug)]
struct RecallConfig {
    pub store_dir: Option<PathBuf>,
    pub tier: RecallTier,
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
    /// Default cold-NVMe configuration rooted at `store_dir`.
    pub fn cold(store_dir: PathBuf) -> Self {
        Self {
            store_dir: Some(store_dir),
            tier: RecallTier::Nvme,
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

    /// Pure sysmem configuration without disk storage.
    pub fn sysmem() -> Self {
        Self {
            store_dir: None,
            tier: RecallTier::Sysmem,
            lru_bytes: usize::MAX,
            ..Self::cold(PathBuf::new())
        }
    }
}

struct RecallInner {
    store: RecallStore,
    vec_store: Option<VecStore>,
    bm25: Bm25Index,
    /// Records that declare each name.
    defs: HashMap<String, Vec<usize>>,
    vecs: Vec<Vec<f32>>,
    embedder: Option<EmbedFn>,
    gpu_settings: Option<Settings>,
    scorer: Option<DenseScorer>,
}

/// Thread-safe episodic recall store across NVMe, sysmem, or GPU tiers.
struct DiskRecall {
    cfg: RecallConfig,
    inner: Mutex<RecallInner>,
}

/// Opens episodic recall when `--recall-store` or `--recall-tier` is set.
pub(crate) fn open(load: &Load, settings: &Settings) -> Result<Option<Arc<dyn Recall>>, String> {
    let raw_store = load.given("--recall-store");
    let raw_tier = load.given("--recall-tier");
    if raw_store.is_none() && raw_tier.is_none() {
        let needs = [
            "--recall-embed",
            "--recall-lru-mb",
            "--recall-top-k",
            "--recall-max-chars",
        ];
        return match needs.into_iter().find(|f| load.on(f)) {
            Some(flag) => Err(format!("{flag} requires --recall-store or --recall-tier")),
            None => Ok(None),
        };
    }
    let store_mem = raw_store.is_some_and(|s| matches!(s.trim(), "memory" | "sysmem" | "ram"));
    let tier = match raw_tier {
        Some(t) => RecallTier::parse(t)?,
        None if store_mem => RecallTier::Sysmem,
        None => RecallTier::Nvme,
    };
    let store_dir = match raw_store {
        Some(_) if store_mem => None,
        Some(dir) => Some(PathBuf::from(dir)),
        None => None,
    };
    if tier == RecallTier::Nvme && store_dir.is_none() {
        return Err("--recall-tier nvme requires --recall-store <dir>".into());
    }
    let embed_model = load.given("--recall-embed").map(PathBuf::from);
    if tier == RecallTier::Gpu && embed_model.is_none() {
        return Err("--recall-tier gpu requires --recall-embed <dir>".into());
    }
    if load.options.ranks.follows() {
        return Ok(None);
    }
    let mut cfg = match store_dir {
        Some(dir) => RecallConfig::cold(dir),
        None => RecallConfig::sysmem(),
    };
    cfg.tier = tier;
    cfg.lru_bytes = if tier == RecallTier::Nvme {
        load.count("--recall-lru-mb", 0).saturating_mul(1 << 20)
    } else {
        usize::MAX
    };
    cfg.top_k = load.count("--recall-top-k", cfg.top_k);
    cfg.max_chars = load.count("--recall-max-chars", cfg.max_chars);
    cfg.embed_model = embed_model;
    let gpu_settings = (tier == RecallTier::Gpu).then(|| settings.clone());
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
        DiskRecall::open_with_settings(cfg, embedder, gpu_settings, p)
    })?;
    Ok(Some(Arc::new(recall) as Arc<dyn Recall>))
}

impl DiskRecall {
    /// Opens recall with an optional dense embedder callback.
    #[cfg(test)]
    pub fn open(
        cfg: RecallConfig,
        embedder: Option<EmbedFn>,
        progress: &Progress,
    ) -> Result<Self, String> {
        Self::open_with_settings(cfg, embedder, None, progress)
    }

    pub fn open_with_settings(
        cfg: RecallConfig,
        embedder: Option<EmbedFn>,
        gpu_settings: Option<Settings>,
        progress: &Progress,
    ) -> Result<Self, String> {
        let (store, vec_store, mut cached_vecs) = match &cfg.store_dir {
            Some(dir) => {
                let error = |e| format!("recall store {}: {e}", dir.display());
                let store = RecallStore::open(dir, cfg.lru_bytes).map_err(error)?;
                let (vs, map) = if embedder.is_some() {
                    let (vs, map) = VecStore::open(dir).map_err(error)?;
                    (Some(vs), map)
                } else {
                    (None, HashMap::new())
                };
                (store, vs, map)
            }
            None => (RecallStore::in_memory(), None, HashMap::new()),
        };
        let emb_name = embedder.as_ref().map_or("bm25-only", |_| "hybrid");
        let mut inner = RecallInner {
            store,
            vec_store,
            bm25: Bm25Index::default(),
            defs: HashMap::new(),
            vecs: Vec::new(),
            embedder,
            gpu_settings,
            scorer: None,
        };
        while let Some(rec) = inner
            .store
            .next_record()
            .map_err(|e| format!("recall store: {e}"))?
        {
            let idx = inner.store.len() - 1;
            let cached = cached_vecs.remove(&idx);
            inner.add_with_vec(idx, rec.chain, rec.turn, &rec.text, cached);
        }
        let st = inner.store.stats();
        let loc = inner
            .store
            .path()
            .map_or_else(|| "sysmem".to_string(), |p| p.display().to_string());
        note!(
            progress,
            "recall ({}): {loc} ({} records, {} B disk, {emb_name})",
            cfg.tier.name(),
            st.records,
            st.disk_bytes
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
        let query = match messages[last_u].joined_text() {
            Some(s) if !s.trim().is_empty() => strip_recall(&s).into_owned(),
            _ => return,
        };
        let chains = message_chains(messages);
        let cutoff = last_u.saturating_sub(self.cfg.window_turns);
        if cutoff == 0 {
            if let Some((split_at, block)) = self.overflow_recall(&query) {
                inject_recall(&mut messages[last_u], &query, &block, Some(split_at));
                return;
            }
            if let Some(block) = self.system_recall(messages, &chains, last_u, &query) {
                inject_recall(&mut messages[last_u], &query, &block, None);
            }
            return;
        }
        let mut inner = self.inner.lock().expect("recall lock");
        for (turn, msg) in messages.iter().enumerate().take(cutoff) {
            let Some(text) = msg.joined_text() else {
                continue;
            };
            if is_sys_role(&msg.role) && !is_sys_overflow(&text, self.cfg.window_chars) {
                continue;
            }
            let clean = strip_recall(&text);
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
                    inject_recall(&mut messages[last_u], &query, &block, Some(split_at));
                }
                return;
            }
        }
        if inner.store.len() == 0 || is_followup_only(&query) {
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
            inject_recall(&mut messages[last_u], &query, &block, None);
        }
    }

    fn system_recall(
        &self,
        messages: &[Message],
        chains: &[u64],
        last_u: usize,
        query: &str,
    ) -> Option<String> {
        if is_followup_only(query) {
            return None;
        }
        let mut inner = self.inner.lock().expect("recall lock");
        let mut indexed = false;
        for (turn, msg) in messages.iter().enumerate().take(last_u) {
            if !is_sys_role(&msg.role) {
                continue;
            }
            let Some(text) = msg.joined_text() else {
                continue;
            };
            if !is_sys_overflow(&text, self.cfg.window_chars) {
                continue;
            }
            let clean = strip_recall(&text);
            inner.index_text(chains[turn], turn as u32, clean.as_ref());
            indexed = true;
        }
        if !indexed {
            return None;
        }
        let scope = Scope {
            chains,
            exclude_turns: Some((last_u as u32, u32::MAX)),
            max_doc: None,
        };
        let (block, n, pread_ms) = inner.recall(&self.cfg, query, scope)?;
        inner.log_recall(n, pread_ms);
        Some(block)
    }

    fn overflow_recall(&self, prompt: &str) -> Option<(usize, String)> {
        if prompt.len() <= self.cfg.window_chars {
            return None;
        }
        let split_at = find_split(prompt, self.cfg.window_chars);
        let (prefix, tail) = prompt.split_at(split_at);
        if prefix.trim().is_empty() {
            return None;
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
        let (block, n, pread_ms) =
            inner.recall_with_fallback(&self.cfg, prefix, tail, scope, head_doc)?;
        inner.log_recall(n, pread_ms);
        Some((split_at, block))
    }

    /// Indexes overflow prefix of a long prompt and injects excerpts.
    pub fn augment_prompt<'a>(&self, prompt: &'a str) -> Cow<'a, str> {
        let Some((split_at, block)) = self.overflow_recall(prompt) else {
            return Cow::Borrowed(prompt);
        };
        let (prefix, tail) = prompt.split_at(split_at);
        Cow::Owned(format!(
            "{}\n\n{block}\n\n{}",
            prefix.trim_end(),
            tail.trim_start()
        ))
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
        self.add_with_vec(idx, chain, turn, text, None);
    }

    fn add_with_vec(
        &mut self,
        idx: usize,
        chain: u64,
        turn: u32,
        text: &str,
        cached: Option<Vec<f32>>,
    ) {
        self.bm25.add(idx, chain, turn, text);
        for name in chunk::defs(text) {
            let docs = self.defs.entry(name.to_string()).or_default();
            if !docs.contains(&idx) {
                docs.push(idx);
            }
        }
        if let Some(emb) = self.embedder.as_ref() {
            let (v, from_cache) = match cached {
                Some(v) if !v.is_empty() => (v, true),
                _ => (
                    emb(text).map(|raw| normalize_l2(&raw)).unwrap_or_default(),
                    false,
                ),
            };
            if idx >= self.vecs.len() {
                self.vecs.resize(idx + 1, Vec::new());
            }
            if !from_cache
                && !v.is_empty()
                && let Some(vs) = self.vec_store.as_mut()
                && let Err(e) = vs.append(idx, &v)
            {
                eprintln!("disk recall: vec persist failed: {e}");
            }
            if !v.is_empty()
                && let Some(st) = self.gpu_settings.as_ref()
            {
                if self.scorer.is_none() {
                    self.scorer = DenseScorer::open(v.len(), st).ok();
                }
                if let Some(sc) = self.scorer.as_mut() {
                    sc.set(idx, &v);
                }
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
        let picked = fuse_gated_mmr(
            &bm,
            &dense.raw,
            &dense.centered,
            &self.vecs,
            dense.centroid.as_deref(),
            cfg.min_bm25,
            cfg.min_cos,
            cfg.top_k,
        );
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
            let trimmed = text.trim();
            if chosen.iter().any(|(_, prev)| prev.contains(trimmed)) {
                continue;
            }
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
        if require_other.is_none() && chosen.len() < cfg.top_k {
            let seeds: Vec<usize> = chosen.iter().take(2).map(|&(idx, _)| idx).collect();
            let mut cont = Vec::new();
            for seed in seeds {
                for nbr in self.bm25.adjacent_continuations(seed, scope) {
                    if !cont.contains(&nbr) && !chosen.iter().any(|(d, _)| *d == nbr) {
                        cont.push(nbr);
                    }
                }
            }
            for nbr in cont.into_iter().take(cfg.top_k - chosen.len()) {
                let Ok((text, ms)) = self.store.read_text(nbr) else {
                    continue;
                };
                pread_ms += ms;
                let size = text.chars().count();
                if size > cfg.max_chars - chars {
                    continue;
                }
                chars += size;
                chosen.push((nbr, text));
            }
        }
        chosen.sort_by_key(|(idx, _)| *idx);
        let count = chosen.len();
        let mut out = String::from(RECALL_HEAD);
        for (_, text) in chosen {
            out.push_str("\n- ");
            out.push_str(&chunk::sanitize_recalled_unicode(&text));
        }
        out.push('\n');
        out.push_str(RECALL_TAIL);
        Some((out, count, pread_ms))
    }

    fn dense_scores(&mut self, query: &str, scope: Scope) -> DenseRanking {
        const HUB_BETA: f32 = 0.95;
        let empty = || DenseRanking {
            raw: Vec::new(),
            centered: Vec::new(),
            centroid: None,
        };
        let Some(emb) = self.embedder.as_ref() else {
            return empty();
        };
        let qvecs: Vec<Vec<f32>> = split_sub_queries(query)
            .into_iter()
            .filter_map(|sub| emb(sub).map(|raw| normalize_l2(&raw)))
            .filter(|v| !v.is_empty())
            .collect();
        if qvecs.is_empty() {
            return empty();
        }
        let scoped_docs = (0..self.vecs.len())
            .filter(|&d| scope.allows(d, self.bm25.chain(d), self.bm25.turn(d)));
        let centroid = unit_centroid(&self.vecs, scoped_docs);
        let q_stats: Vec<(f32, f32)> = qvecs
            .iter()
            .map(|qv| {
                if let Some(c) = centroid.as_deref()
                    && c.len() == qv.len()
                {
                    let h = dot_unit(qv, c).clamp(-1.0, 1.0);
                    (h, centroid_denom(h, HUB_BETA))
                } else {
                    (0.0, 1.0)
                }
            })
            .collect();

        let mut raw_out: Vec<(usize, f32)> = Vec::new();
        let mut ctr_out: Vec<(usize, f32)> = Vec::new();

        if let Some(sc) = self.scorer.as_mut()
            && let Ok((scores, count)) = sc.score(&qvecs)
            && count > 0
        {
            for d in 0..count {
                let Some(v) = self.vecs.get(d).filter(|v| !v.is_empty()) else {
                    continue;
                };
                if !scope.allows(d, self.bm25.chain(d), self.bm25.turn(d)) {
                    continue;
                }
                let best_raw = (0..qvecs.len())
                    .map(|qi| scores[qi * count + d])
                    .fold(f32::NEG_INFINITY, f32::max);
                if best_raw.is_finite() {
                    raw_out.push((d, best_raw));
                }
                if let Some(c) = centroid.as_deref()
                    && c.len() == v.len()
                {
                    let hd = dot_unit(v, c).clamp(-1.0, 1.0);
                    let dd = centroid_denom(hd, HUB_BETA);
                    let best_ctr = (0..qvecs.len())
                        .map(|qi| {
                            let (hq, dq) = q_stats[qi];
                            centered_cos(scores[qi * count + d], hq, dq, hd, dd, HUB_BETA)
                        })
                        .fold(f32::NEG_INFINITY, f32::max);
                    if best_ctr.is_finite() {
                        ctr_out.push((d, best_ctr));
                    }
                }
            }
            raw_out.sort_by(|a, b| b.1.total_cmp(&a.1));
            ctr_out.sort_by(|a, b| b.1.total_cmp(&a.1));
            return DenseRanking {
                raw: raw_out,
                centered: ctr_out,
                centroid,
            };
        }

        for (d, v) in self.vecs.iter().enumerate() {
            if v.is_empty() || !scope.allows(d, self.bm25.chain(d), self.bm25.turn(d)) {
                continue;
            }
            let mut best_raw = f32::NEG_INFINITY;
            let mut best_ctr = f32::NEG_INFINITY;
            let doc_ctr = centroid.as_deref().filter(|c| c.len() == v.len()).map(|c| {
                let hd = dot_unit(v, c).clamp(-1.0, 1.0);
                (hd, centroid_denom(hd, HUB_BETA))
            });
            for (qi, qv) in qvecs.iter().enumerate() {
                if qv.len() != v.len() {
                    continue;
                }
                let raw = dot_unit(qv, v);
                best_raw = best_raw.max(raw);
                if let Some((hd, dd)) = doc_ctr {
                    let (hq, dq) = q_stats[qi];
                    best_ctr = best_ctr.max(centered_cos(raw, hq, dq, hd, dd, HUB_BETA));
                }
            }
            if best_raw.is_finite() {
                raw_out.push((d, best_raw));
            }
            if best_ctr.is_finite() {
                ctr_out.push((d, best_ctr));
            }
        }
        raw_out.sort_by(|a, b| b.1.total_cmp(&a.1));
        ctr_out.sort_by(|a, b| b.1.total_cmp(&a.1));
        DenseRanking {
            raw: raw_out,
            centered: ctr_out,
            centroid,
        }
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

fn is_sys_role(role: &str) -> bool {
    role == "system" || role == "developer"
}

fn is_sys_overflow(text: &str, window_chars: usize) -> bool {
    text.len() > window_chars || chunk::has_tool_block(text)
}

fn strip_think(text: &str) -> Cow<'_, str> {
    if !text.contains("<think>") {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(s) = rest.find("<think>") {
        out.push_str(&rest[..s]);
        let after = &rest[s + "<think>".len()..];
        let Some(e) = after.find("</think>") else {
            out.push_str(&rest[s..]);
            rest = "";
            break;
        };
        rest = &after[e + "</think>".len()..];
    }
    out.push_str(rest);
    Cow::Owned(out.trim().to_string())
}

fn strip_recall(text: &str) -> Cow<'_, str> {
    let text = strip_think(text);
    let Some(start) = text.find(RECALL_HEAD) else {
        return text;
    };
    let Some(rel_end) = text[start..].find(RECALL_TAIL) else {
        return text;
    };
    let end = start + rel_end + RECALL_TAIL.len();
    let before = text[..start].trim_end();
    let after = text[end..].trim_start();
    match (before.is_empty(), after.is_empty()) {
        (true, _) => Cow::Owned(after.to_string()),
        (_, true) => Cow::Owned(before.to_string()),
        (false, false) => Cow::Owned(format!("{before}\n\n{after}")),
    }
}

/// Hash of each message with all before it.
fn message_chains(messages: &[Message]) -> Vec<u64> {
    let mut at = 0u64;
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let joined = msg.joined_text();
        let text = joined.as_deref().map(strip_recall).unwrap_or_default();
        at = content_hash(&format!("{at:x}\0{}\0{text}", msg.role));
        out.push(at);
    }
    out
}

/// Inserts a recalled `block` into `msg`, preserving content parts.
fn inject_recall(msg: &mut Message, query: &str, block: &str, split_at: Option<usize>) {
    let Some(parts) = &mut msg.parts else {
        msg.content = Some(match split_at {
            Some(at) => {
                let (prefix, tail) = query.split_at(at);
                format!("{}\n\n{block}\n\n{}", prefix.trim_end(), tail.trim_start())
            }
            None => format!("{block}\n\n{query}"),
        });
        return;
    };
    for p in parts.iter_mut() {
        if let MessagePart::Text { text } = p
            && let Cow::Owned(clean) = strip_recall(text)
        {
            *text = clean;
        }
    }
    if let Some(at) = split_at {
        let mut seen = 0;
        for p in parts.iter_mut() {
            let MessagePart::Text { text } = p else {
                continue;
            };
            let end = seen + text.len();
            if at <= end {
                let local = at - seen;
                let (prefix, tail) = text.split_at(local);
                *text = format!("{}\n\n{block}\n\n{}", prefix.trim_end(), tail.trim_start());
                return;
            }
            seen = end;
        }
    }
    for p in parts.iter_mut() {
        if let MessagePart::Text { text } = p {
            *text = format!("{block}\n\n{text}");
            return;
        }
    }
    parts.insert(
        0,
        MessagePart::Text {
            text: format!("{block}\n\n"),
        },
    );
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
