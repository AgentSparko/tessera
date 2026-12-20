//! Okapi BM25 index, dense cosine scoring, and gated RRF.

use std::collections::{HashMap, HashSet};

const STOPWORDS: &[&str] = &[
    "about", "after", "again", "all", "also", "and", "any", "are", "because", "been", "before",
    "being", "between", "both", "but", "can", "could", "did", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "her", "here", "hers",
    "him", "his", "how", "into", "its", "just", "more", "most", "not", "now", "off", "once",
    "only", "other", "our", "out", "over", "own", "same", "she", "should", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "too", "under", "until", "very", "was", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your",
];

#[inline]
fn is_stop(tok: &str) -> bool {
    tok.len() <= 7 && STOPWORDS.binary_search(&tok).is_ok()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{3040}'..='\u{30FF}'
            | '\u{AC00}'..='\u{D7AF}'
    )
}

fn push_camel_parts(raw: &str, dst: &mut Vec<String>) {
    let bytes = raw.as_bytes();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let cur = bytes[i];
        let next = bytes.get(i + 1).copied();
        let split = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && cur.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase()));
        if split {
            let part = raw[start..i].to_ascii_lowercase();
            if part.len() >= 2 && !is_stop(&part) {
                dst.push(part);
            }
            start = i;
        }
    }
    if start > 0 {
        let tail = raw[start..].to_ascii_lowercase();
        if tail.len() >= 2 && !is_stop(&tail) {
            dst.push(tail);
        }
    }
}

fn flush_cjk(run: &mut Vec<char>, dst: &mut Vec<String>) {
    if run.len() == 1 {
        dst.push(run[0].to_string());
    } else if run.len() >= 2 {
        for pair in run.windows(2) {
            let mut s = String::with_capacity(6);
            s.push(pair[0]);
            s.push(pair[1]);
            dst.push(s);
        }
    }
    run.clear();
}

fn emit_ascii_token(raw: &str, dst: &mut Vec<String>) {
    let trimmed = raw.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        return;
    }
    if trimmed.len() >= 2 {
        let low = trimmed.to_ascii_lowercase();
        if !is_stop(&low) {
            dst.push(low);
        }
    }
    if trimmed.contains(['_', '-']) {
        for part in trimmed.split(['_', '-']) {
            if part.len() >= 2 {
                let low = part.to_ascii_lowercase();
                if !is_stop(&low) {
                    dst.push(low);
                }
            }
            push_camel_parts(part, dst);
        }
    } else {
        push_camel_parts(trimmed, dst);
    }
}

/// Tokenizes text with Unicode normalization, identifier splitting, and CJK bigrams.
pub(super) fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len()
                && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            if i > start {
                emit_ascii_token(&text[start..i], &mut out);
            }
        }
        return out;
    }
    let mut cur = String::new();
    let mut cjk = Vec::new();
    let flush = |buf: &mut String, dst: &mut Vec<String>| {
        let trimmed = buf.trim_matches(|c| c == '_' || c == '-');
        if !trimmed.is_empty() {
            let whole = trimmed.to_lowercase();
            if whole.chars().count() >= 2 && !is_stop(&whole) {
                dst.push(whole.clone());
            }
            if trimmed.is_ascii() {
                if trimmed.contains(['_', '-']) {
                    for part in trimmed.split(['_', '-']) {
                        let low = part.to_ascii_lowercase();
                        if low.len() >= 2 && !is_stop(&low) {
                            dst.push(low);
                        }
                        push_camel_parts(part, dst);
                    }
                } else {
                    push_camel_parts(trimmed, dst);
                }
            }
        }
        buf.clear();
    };
    for raw in text.chars() {
        let lig = match raw {
            '\u{FB00}' => Some("ff"),
            '\u{FB01}' => Some("fi"),
            '\u{FB02}' => Some("fl"),
            '\u{FB03}' => Some("ffi"),
            '\u{FB04}' => Some("ffl"),
            _ => None,
        };
        if let Some(s) = lig {
            flush_cjk(&mut cjk, &mut out);
            cur.push_str(s);
            continue;
        }
        if matches!(raw, '\u{00AD}' | '\u{200B}'..='\u{200D}' | '\u{FEFF}') {
            continue;
        }
        let ch = match raw {
            '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(raw as u32 - 0xFEE0).unwrap_or(raw),
            other => other,
        };
        if is_cjk(ch) {
            flush(&mut cur, &mut out);
            cjk.push(ch);
        } else if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            flush_cjk(&mut cjk, &mut out);
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
            flush_cjk(&mut cjk, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    flush_cjk(&mut cjk, &mut out);
    out
}

/// Splits an inline parenthesized enumeration when >= 3 appear.
fn split_inline_enumerated(line: &str) -> Option<Vec<&str>> {
    let bytes = line.as_bytes();
    let mut offsets = Vec::new();
    let mut expected = b'1';
    let mut i = 0usize;
    while i + 3 < bytes.len() && expected <= b'9' {
        let boundary = i == 0
            || bytes[i - 1].is_ascii_whitespace()
            || matches!(bytes[i - 1], b':' | b';' | b',' | b'.');
        if boundary
            && bytes[i] == b'('
            && bytes[i + 1] == expected
            && bytes[i + 2] == b')'
            && bytes[i + 3].is_ascii_whitespace()
        {
            offsets.push(i);
            expected += 1;
            i += 4;
        } else {
            i += 1;
        }
    }
    if offsets.len() < 3 {
        return None;
    }
    Some(
        offsets
            .iter()
            .enumerate()
            .map(|(k, &start)| {
                let end = offsets.get(k + 1).copied().unwrap_or(line.len());
                line[start..end].trim()
            })
            .collect(),
    )
}

/// Splits a multi-question prompt into distinct sub-queries.
pub(super) fn split_sub_queries(query: &str) -> Vec<&str> {
    let mut out = vec![query];
    let whole = query.trim();
    for seg in query.split(['?', '\n']) {
        if let Some(clauses) = split_inline_enumerated(seg) {
            for cl in clauses {
                if cl.len() >= 8 && cl != whole && !out.contains(&cl) {
                    out.push(cl);
                    if out.len() >= 6 {
                        return out;
                    }
                }
            }
            continue;
        }
        let s = seg.trim();
        if s.len() >= 8 && s != whole && !out.contains(&s) {
            out.push(s);
            if out.len() >= 6 {
                break;
            }
        }
    }
    out
}

/// True for short conversational acknowledgements.
pub(super) fn is_followup_only(query: &str) -> bool {
    let clean = query
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .to_ascii_lowercase();
    matches!(
        clean.as_str(),
        "" | "ok"
            | "okay"
            | "yes"
            | "no"
            | "sure"
            | "thanks"
            | "thank you"
            | "got it"
            | "sounds good"
            | "continue"
            | "go on"
            | "keep going"
    )
}

/// True when `query` asks about an earlier or superseded value.
pub(super) fn asks_history(query: &str) -> bool {
    let low = query.to_ascii_lowercase();
    [
        "originally",
        "previous",
        "before",
        "first ",
        "old ",
        "last year",
        "used to",
        "initial ",
        "earlier ",
    ]
    .iter()
    .any(|cue| low.contains(cue))
}

fn subject_key(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            continue;
        }
        if let Some((lhs, _)) = trimmed.split_once('=').or_else(|| trimmed.split_once(':')) {
            let words = tokenize(lhs);
            if !words.is_empty() && words.len() <= 5 {
                return Some(words.join(" "));
            }
        }
    }
    None
}

fn looks_question(text: &str) -> bool {
    let t = text.trim();
    t.ends_with('?') && !t.contains('.') && !t.contains('\n')
}

/// Retrieval eligibility filter for the request history and live window.
#[derive(Clone, Copy, Default)]
pub(super) struct Scope<'a> {
    /// Hash of each message with all before it.
    pub chains: &'a [u64],
    pub exclude_turns: Option<(u32, u32)>,
    pub max_doc: Option<usize>,
}

impl Scope<'_> {
    /// Whether a record at `turn` came from this request's history.
    pub fn owns(self, chain: u64, turn: u32) -> bool {
        self.chains.get(turn as usize) == Some(&chain)
    }

    /// Checks whether `doc_idx` is eligible under this scope.
    pub fn allows(self, doc_idx: usize, chain: u64, turn: u32) -> bool {
        if !self.owns(chain, turn) {
            return false;
        }
        if self.max_doc.is_some_and(|lim| doc_idx >= lim) {
            return false;
        }
        !self
            .exclude_turns
            .is_some_and(|(lo, hi)| turn >= lo && turn < hi)
    }
}

/// Compact in-RAM Okapi BM25 inverted index.
#[derive(Default)]
pub(super) struct Bm25Index {
    postings: HashMap<String, Vec<(u32, u32)>>,
    doc_terms: Vec<Vec<String>>,
    doc_len: Vec<u32>,
    doc_chain: Vec<u64>,
    doc_turn: Vec<u32>,
    is_question: Vec<bool>,
    subject_latest: HashMap<(u64, String), usize>,
    supersedes: Vec<Option<usize>>,
    superseded_by: Vec<Option<usize>>,
}

impl Bm25Index {
    /// Indexes one record at `doc_idx`, `chain`, and `turn`.
    pub fn add(&mut self, doc_idx: usize, chain: u64, turn: u32, text: &str) {
        if doc_idx >= self.doc_len.len() {
            self.doc_terms.resize_with(doc_idx + 1, Vec::new);
            self.doc_len.resize(doc_idx + 1, 0);
            self.doc_chain.resize(doc_idx + 1, 0);
            self.doc_turn.resize(doc_idx + 1, 0);
            self.is_question.resize(doc_idx + 1, false);
            self.supersedes.resize(doc_idx + 1, None);
            self.superseded_by.resize(doc_idx + 1, None);
        }
        let toks = tokenize(text);
        let len = toks.len() as u32;
        self.doc_len[doc_idx] = len;
        self.doc_chain[doc_idx] = chain;
        self.doc_turn[doc_idx] = turn;
        self.is_question[doc_idx] = looks_question(text);
        if let Some(key) = subject_key(text)
            && let Some(prev) = self.subject_latest.insert((chain, key), doc_idx)
            && prev != doc_idx
        {
            self.supersedes[doc_idx] = Some(prev);
            self.superseded_by[prev] = Some(doc_idx);
        }
        let mut counts: HashMap<String, u32> = HashMap::new();
        for tok in toks {
            *counts.entry(tok).or_insert(0) += 1;
        }
        let mut terms = Vec::with_capacity(counts.len());
        for (term, tf) in counts {
            terms.push(term.clone());
            self.postings
                .entry(term)
                .or_default()
                .push((doc_idx as u32, tf));
        }
        self.doc_terms[doc_idx] = terms;
    }

    /// Earliest doc index recorded for `(chain, turn)`.
    pub fn first_doc(&self, chain: u64, turn: u32) -> Option<usize> {
        self.doc_chain
            .iter()
            .zip(&self.doc_turn)
            .position(|(&c, &t)| c == chain && t == turn)
    }

    /// Chain hash recorded for `doc_idx`.
    pub fn chain(&self, doc_idx: usize) -> u64 {
        self.doc_chain.get(doc_idx).copied().unwrap_or(0)
    }

    /// Turn number recorded for `doc_idx`.
    pub fn turn(&self, doc_idx: usize) -> u32 {
        self.doc_turn.get(doc_idx).copied().unwrap_or(u32::MAX)
    }

    /// Approximate bytes used by inverted postings and metadata.
    pub fn ram_bytes(&self) -> usize {
        let post: usize = self
            .postings
            .iter()
            .map(|(k, v)| k.len() + v.len() * 8 + 32)
            .sum();
        let dt: usize = self
            .doc_terms
            .iter()
            .map(|v| v.iter().map(|s| s.len() + 24).sum::<usize>() + 24)
            .sum();
        post + dt + self.doc_len.len() * 17
    }

    /// Scores `scope` records with 1-hop rare-term, supersede-chain, and continuity expansion.
    pub fn score_expanded(&self, query: &str, scope: Scope, min_bm25: f32) -> Vec<(usize, f32)> {
        let history = asks_history(query);
        let base = self.score(query, scope);
        let seeds: Vec<(usize, f32)> = base
            .iter()
            .copied()
            .filter(|&(_, s)| s >= min_bm25)
            .take(2)
            .collect();
        if seeds.is_empty() {
            return base;
        }
        let (n_s, _) = self.owned_stats(scope);
        if n_s < 2 {
            return base;
        }
        let n = n_s as f32;
        let orig: HashSet<String> = tokenize(query).into_iter().collect();
        let mut seen_exp: HashSet<&str> = HashSet::new();
        let mut cands: Vec<(&str, f32)> = Vec::new();
        for &(d, _) in &seeds {
            for term in &self.doc_terms[d] {
                if orig.contains(term) || !seen_exp.insert(term.as_str()) {
                    continue;
                }
                let Some(list) = self.postings.get(term) else {
                    continue;
                };
                let df = list
                    .iter()
                    .filter(|&&(doc, _)| self.owned(scope, doc as usize))
                    .count();
                if (2..=12).contains(&df) {
                    let df_f = df as f32;
                    let idf = ((n - df_f + 0.5) / (df_f + 0.5) + 1.0).ln();
                    cands.push((term.as_str(), idf));
                }
            }
        }
        let mut merged: HashMap<usize, f32> = base.into_iter().collect();
        if !cands.is_empty() {
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let exp_terms: Vec<String> = cands.into_iter().take(8).map(|(t, _)| t.into()).collect();
            let exp = self.apply_weights(self.score_terms(&exp_terms, scope), scope, history);
            for (d, s) in exp {
                let ws = s * 0.55;
                merged
                    .entry(d)
                    .and_modify(|cur| *cur = cur.max(ws))
                    .or_insert(ws);
            }
        }
        // Follow bidirectional supersede links for top-2 primary seeds.
        for &(seed, seed_score) in &seeds {
            for linked in [self.supersedes[seed], self.superseded_by[seed]]
                .into_iter()
                .flatten()
            {
                if scope.allows(linked, self.doc_chain[linked], self.doc_turn[linked]) {
                    let boost = seed_score * 0.65;
                    merged
                        .entry(linked)
                        .and_modify(|cur| *cur = cur.max(boost))
                        .or_insert(boost);
                }
            }
        }
        let mut out: Vec<(usize, f32)> = merged.into_iter().collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        out
    }

    /// Adjacent same-turn records sharing lexical continuity with `seed`.
    pub fn adjacent_continuations(&self, seed: usize, scope: Scope) -> Vec<usize> {
        let mut out = Vec::new();
        let Some(seed_terms) = self.doc_terms.get(seed) else {
            return out;
        };
        let seed_set: HashSet<&str> = seed_terms.iter().map(String::as_str).collect();
        for nbr in [seed.wrapping_sub(1), seed + 1] {
            if nbr >= self.doc_len.len()
                || self.doc_chain[nbr] != self.doc_chain[seed]
                || self.doc_turn[nbr] != self.doc_turn[seed]
                || !scope.allows(nbr, self.doc_chain[nbr], self.doc_turn[nbr])
            {
                continue;
            }
            let shared = self.doc_terms[nbr]
                .iter()
                .filter(|t| seed_set.contains(t.as_str()))
                .count();
            if shared >= 2 {
                out.push(nbr);
            }
        }
        out
    }

    /// Scores eligible records by Okapi BM25 with history-aware recency tie-breaking.
    pub fn score(&self, query: &str, scope: Scope) -> Vec<(usize, f32)> {
        if self.doc_len.is_empty() {
            return Vec::new();
        }
        let history = asks_history(query);
        let sub_queries = split_sub_queries(query);
        let mut best: HashMap<usize, f32> = HashMap::new();
        for sub in sub_queries {
            let mut terms = tokenize(sub);
            terms.sort();
            terms.dedup();
            for (d, s) in self.score_terms(&terms, scope) {
                best.entry(d)
                    .and_modify(|cur| *cur = cur.max(s))
                    .or_insert(s);
            }
        }
        self.apply_weights(best.into_iter().collect(), scope, history)
    }

    fn apply_weights(
        &self,
        raw: Vec<(usize, f32)>,
        scope: Scope,
        history: bool,
    ) -> Vec<(usize, f32)> {
        let (mut max_t, mut min_d, mut max_d) = (0u32, usize::MAX, 0usize);
        for d in 0..self.doc_len.len() {
            if scope.allows(d, self.doc_chain[d], self.doc_turn[d]) {
                max_t = max_t.max(self.doc_turn[d]);
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
        }
        let span = max_d.saturating_sub(min_d);
        let mut scored: Vec<(usize, f32)> = raw
            .into_iter()
            .map(|(d, mut s)| {
                if self.is_question[d] {
                    s *= 0.5;
                }
                let rec = if history {
                    1.0
                } else {
                    let frac = if max_t > 0 {
                        self.doc_turn[d] as f32 / max_t as f32
                    } else if span > 0 {
                        d.saturating_sub(min_d) as f32 / span as f32
                    } else {
                        0.0
                    };
                    1.0 + 0.20 * frac
                };
                (d, s * rec)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        scored
    }

    fn owned(&self, scope: Scope, doc: usize) -> bool {
        scope.owns(self.doc_chain[doc], self.doc_turn[doc])
    }

    fn owned_stats(&self, scope: Scope) -> (usize, usize) {
        let (mut n_s, mut len_s) = (0usize, 0usize);
        for (doc, &dl) in self.doc_len.iter().enumerate() {
            if self.owned(scope, doc) {
                n_s += 1;
                len_s += dl as usize;
            }
        }
        (n_s, len_s)
    }

    fn score_terms(&self, q_terms: &[String], scope: Scope) -> Vec<(usize, f32)> {
        let (n_s, len_s) = self.owned_stats(scope);
        if n_s == 0 {
            return Vec::new();
        }
        let n = n_s as f32;
        let avg_dl = (len_s as f32 / n).max(1.0);
        let (k1, b) = (1.5f32, 0.50f32);
        let mut scores = vec![0.0f32; self.doc_len.len()];
        let mut touched: Vec<u32> = Vec::with_capacity(self.doc_len.len().min(256));
        for term in q_terms {
            let Some(list) = self.postings.get(term) else {
                continue;
            };
            let df = list
                .iter()
                .filter(|&&(d, _)| self.owned(scope, d as usize))
                .count() as f32;
            if df == 0.0 {
                continue;
            }
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            let rare_code = is_opaque_code(term) && df / n <= 0.08;
            let weight = if rare_code { idf * 2.0 } else { idf };
            for &(doc_u32, tf_u32) in list {
                let d = doc_u32 as usize;
                if !scope.allows(d, self.doc_chain[d], self.doc_turn[d]) {
                    continue;
                }
                let tf = tf_u32 as f32;
                let dl = self.doc_len[d] as f32;
                let num = tf * (k1 + 1.0);
                let den = tf + k1 * (1.0 - b + b * (dl / avg_dl));
                if scores[d] == 0.0 {
                    touched.push(doc_u32);
                }
                scores[d] += weight * (num / den);
            }
        }
        touched
            .into_iter()
            .map(|d| (d as usize, scores[d as usize]))
            .collect()
    }
}

/// L2-normalizes a dense embedding, returning empty when degenerate.
pub(super) fn normalize_l2(v: &[f32]) -> Vec<f32> {
    let norm = dot_unit(v, v).sqrt();
    if !norm.is_finite() || norm <= 1e-8 {
        return Vec::new();
    }
    let inv = norm.recip();
    v.iter().map(|&x| x * inv).collect()
}

/// Cosine similarity between two unit-length dense embeddings.
pub(super) fn dot_unit(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut s = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        for t in 0..8 {
            s[t] += xa[t] * xb[t];
        }
    }
    let mut sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        sum += xa * xb;
    }
    sum
}

/// Unit-normalized centroid over scoped embeddings (`>= 4` vectors).
pub(super) fn unit_centroid(
    vecs: &[Vec<f32>],
    docs: impl IntoIterator<Item = usize>,
) -> Option<Vec<f32>> {
    let mut sum: Vec<f32> = Vec::new();
    let mut count = 0usize;
    for d in docs {
        let Some(v) = vecs.get(d).filter(|v| !v.is_empty()) else {
            continue;
        };
        if sum.is_empty() {
            sum.resize(v.len(), 0.0);
        }
        if v.len() == sum.len() {
            for (acc, &x) in sum.iter_mut().zip(v.iter()) {
                *acc += x;
            }
            count += 1;
        }
    }
    if count < 4 {
        return None;
    }
    let unit = normalize_l2(&sum);
    (!unit.is_empty()).then_some(unit)
}

/// Centroid-projection denominator for hubness removal.
#[inline]
pub(super) fn centroid_denom(h: f32, beta: f32) -> f32 {
    (1.0 - beta * h * h).max(1e-4).sqrt()
}

/// Cosine similarity after soft corpus-centroid removal.
#[inline]
pub(super) fn centered_cos(raw: f32, h_a: f32, d_a: f32, h_b: f32, d_b: f32, beta: f32) -> f32 {
    ((raw - beta * h_a * h_b) / (d_a * d_b)).clamp(-1.0, 1.0)
}

/// Fuses BM25 and dual-channel dense rankings with document-centered MMR.
#[allow(clippy::too_many_arguments)]
pub(super) fn fuse_gated_mmr(
    bm25: &[(usize, f32)],
    dense_raw: &[(usize, f32)],
    dense_centered: &[(usize, f32)],
    vecs: &[Vec<f32>],
    centroid: Option<&[f32]>,
    min_bm25: f32,
    min_cos: f32,
    top_k: usize,
) -> Vec<usize> {
    if top_k == 0 {
        return Vec::new();
    }
    let pool = top_k.saturating_mul(4).max(16);
    let bm_ok: Vec<usize> = bm25
        .iter()
        .filter(|&&(_, s)| s >= min_bm25)
        .take(pool)
        .map(|&(d, _)| d)
        .collect();
    let dn_ok: Vec<usize> = dense_raw
        .iter()
        .filter(|&&(_, s)| s >= min_cos)
        .take(pool)
        .map(|&(d, _)| d)
        .collect();
    let ctr_ok: Vec<usize> = dense_centered
        .iter()
        .filter(|&&(_, s)| s >= min_cos)
        .take(pool)
        .map(|&(d, _)| d)
        .collect();
    if bm_ok.is_empty() && dn_ok.is_empty() && ctr_ok.is_empty() {
        return Vec::new();
    }
    let rrf_k = 24.0f32;
    let mut rrf: HashMap<usize, f32> = HashMap::new();
    for (rank, &d) in bm_ok.iter().enumerate() {
        *rrf.entry(d).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f32);
    }
    for (rank, &d) in dn_ok.iter().enumerate() {
        *rrf.entry(d).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f32);
    }
    for (rank, &d) in ctr_ok.iter().enumerate() {
        *rrf.entry(d).or_insert(0.0) += 0.75 / (rrf_k + (rank + 1) as f32);
    }
    let mut ranked: Vec<(usize, f32)> = rrf.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    let has_dense = !dn_ok.is_empty() || !ctr_ok.is_empty();
    let mut out = Vec::with_capacity(top_k.min(ranked.len()));
    if !has_dense || ranked.len() <= 1 {
        if let Some(&d) = bm_ok.first() {
            out.push(d);
        }
        for (d, _) in ranked {
            if out.len() >= top_k {
                break;
            }
            if !out.contains(&d) {
                out.push(d);
            }
        }
        return out;
    }

    let top_score = ranked[0].1.max(1e-6);
    let lambda = if top_k >= 8 { 0.85f32 } else { 0.78f32 };
    let mmr_beta = 0.90f32;
    let cand_stats: Vec<Option<(&[f32], f32, f32)>> = ranked
        .iter()
        .map(|&(doc, _)| {
            let v = vecs.get(doc).filter(|v| !v.is_empty())?;
            let (h, denom) = if let Some(c) = centroid
                && c.len() == v.len()
            {
                let h = dot_unit(v, c).clamp(-1.0, 1.0);
                (h, centroid_denom(h, mmr_beta))
            } else {
                (0.0, 1.0)
            };
            Some((v.as_slice(), h, denom))
        })
        .collect();
    let mut used = vec![false; ranked.len()];
    let mut cand_max_sim = vec![0.0f32; ranked.len()];
    let update_sim = |pick: usize, used: &[bool], max_sim: &mut [f32]| {
        let Some((sv, hs, ds)) = cand_stats[pick] else {
            return;
        };
        let sid = ranked[pick].0;
        let use_ctr = centroid.is_some_and(|c| c.len() == sv.len());
        for (idx, &(doc, _)) in ranked.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let Some((v, hc, dc)) = cand_stats[idx] else {
                continue;
            };
            if v.len() != sv.len() {
                continue;
            }
            let raw = dot_unit(v, sv).clamp(0.0, 1.0);
            let mut sim = if use_ctr {
                centered_cos(raw, hc, dc, hs, ds, mmr_beta).max(0.0)
            } else {
                raw
            };
            if raw < 0.94 && doc.abs_diff(sid) == 1 {
                sim *= 0.55;
            }
            if sim > max_sim[idx] {
                max_sim[idx] = sim;
            }
        }
    };
    // Seed rank-1 from each active modality.
    let mut initial = Vec::with_capacity(2);
    if let Some(&d) = bm_ok.first() {
        initial.push(d);
    }
    if let Some(&d) = dn_ok.first().or_else(|| ctr_ok.first())
        && !initial.contains(&d)
    {
        initial.push(d);
    }
    if initial.is_empty() {
        initial.push(ranked[0].0);
    }
    for doc in initial {
        if let Some(idx) = ranked.iter().position(|&(d, _)| d == doc)
            && !used[idx]
            && out.len() < top_k
        {
            used[idx] = true;
            out.push(doc);
            update_sim(idx, &used, &mut cand_max_sim);
        }
    }
    while out.len() < top_k {
        let mut best: Option<(usize, f32)> = None;
        for (idx, &(_, score)) in ranked.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let rel = (score / top_score).clamp(0.0, 1.0);
            let mmr = lambda * rel - (1.0 - lambda) * cand_max_sim[idx];
            if best.is_none_or(|(_, b)| mmr > b) {
                best = Some((idx, mmr));
            }
        }
        let Some((pick, best_mmr)) = best else {
            break;
        };
        // Prune low-gain tail distractors on large recall budgets.
        if top_k >= 8 && out.len() >= 6 && best_mmr < 0.47 {
            break;
        }
        used[pick] = true;
        out.push(ranked[pick].0);
        update_sim(pick, &used, &mut cand_max_sim);
    }
    out
}

fn is_opaque_code(term: &str) -> bool {
    if term.len() < 4 || !term.is_ascii() {
        return false;
    }
    let has_alpha = term.bytes().any(|b| b.is_ascii_alphabetic());
    let has_digit = term.bytes().any(|b| b.is_ascii_digit());
    (has_alpha && has_digit) || (term.contains('-') && term.len() >= 5 && has_alpha)
}
