//! Finished answers' rows, kept for follow-up prompts to reuse.

use crate::Error;
use tessera_kv::{
    EVICT_COLD, EVICT_PINNED, Move, Oldest, PageCopy, Pool, Prefixes, RunId, Spot, Stats, Tag,
};

fn text_key(tokens: &[u32]) -> Vec<u128> {
    tokens.iter().copied().map(u128::from).collect()
}

fn tail_text(tail: Vec<u128>) -> Option<Vec<u32>> {
    tail.into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .ok()
}

pub(crate) const TAG: Tag = Tag(0);

tessera_engine_settings::declare_registry!(KV = "kv");
tessera_engine_settings::declare_metric!(SIZE in KV = Gauge "vllm:kv_cache_size_tokens", "Rows in the kept-row pool.");
tessera_engine_settings::declare_metric!(ACTIVE in KV = Gauge "vllm:kv_active_tokens", "Rows in pages live answers hold.");
tessera_engine_settings::declare_metric!(WORST in KV = Gauge "tessera:kv_worst_tokens", "Rows live answers may grow to.");
tessera_engine_settings::declare_metric!(LIVE in KV = Gauge "tessera:kv_live_runs", "Answers that hold kept rows.");
tessera_engine_settings::declare_metric!(RETAINED in KV = Gauge "tessera:kv_kept_runs", "Finished answers whose rows stay.");
tessera_engine_settings::declare_metric!(HITS in KV = Counter "tessera:kv_hits_total", "Prompts that started on kept rows.");
tessera_engine_settings::declare_metric!(MISSES in KV = Counter "tessera:kv_misses_total", "Prompts that started with no rows.");

/// The kept rows' pool statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub pool: Stats,
    /// Admitted prompts that started on kept rows.
    pub hits: u64,
    /// Admitted prompts that started with no rows.
    pub misses: u64,
}

pub(crate) type Grown = (Vec<(u32, usize)>, Vec<(RunId, PageCopy)>);

/// Near-end split offset for stateful prefix checkpoints.
pub const EXACT_TAIL_SPLIT: usize = 64;
/// Minimum prompt length that triggers a near-end split checkpoint.
pub const EXACT_SPLIT_MIN_PROMPT: usize = 512;

/// Long prompt ends take this host ID or the next.
pub(crate) const PROMPT_END: u32 = 4;
/// Bucket landmarks take host IDs from here up.
pub(crate) const FIRST_BUCKET: u32 = 6;

/// Result of adopting an exact-tail or checkpointed slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExactAdopt {
    pub slot: u32,
    pub source_slot: u32,
    pub skip: usize,
    pub restored: Option<u32>,
    pub snaps: Vec<(usize, u32)>,
}

impl ExactAdopt {
    /// Adopts `slot` at `skip` with no snapshot restore or checkpoints.
    pub fn plain(slot: u32, skip: usize) -> Self {
        Self {
            slot,
            source_slot: slot,
            skip,
            restored: None,
            snaps: Vec::new(),
        }
    }
}

/// Tracks per-slot recurrent snapshots without clobbering an adopted ID.
#[derive(Clone, Debug, Default)]
pub struct SnapTrack {
    pub(crate) snaps: Vec<(usize, u32)>,
    pinned: Option<u32>,
    next_chunk: u32,
}

impl SnapTrack {
    /// Seeds tracking with inherited checkpoints and the restored ID.
    pub fn adopted(snaps: Vec<(usize, u32)>, restored: Option<u32>) -> Self {
        Self {
            snaps,
            pinned: restored,
            next_chunk: 0,
        }
    }

    /// Snapshot ID for a rolling prefill chunk boundary.
    pub fn chunk_id(&mut self) -> u32 {
        match self.pinned {
            Some(0) => 1,
            Some(1) => 0,
            _ => {
                let id = self.next_chunk;
                self.next_chunk ^= 1;
                id
            }
        }
    }

    /// Snapshot ID for a near-end split boundary.
    pub fn tail_id(&mut self) -> u32 {
        if self.pinned != Some(2) {
            2
        } else {
            self.chunk_id()
        }
    }

    /// Snapshot ID for the prompt-end boundary.
    pub fn prompt_id(&mut self) -> u32 {
        if self.pinned != Some(3) {
            3
        } else {
            self.chunk_id()
        }
    }

    pub(crate) fn landmark_bucket(pos: usize) -> usize {
        if pos < 4096 {
            0
        } else if pos < 16384 {
            pos / 4096
        } else if pos < 65536 {
            2 + pos / 8192
        } else {
            6 + pos / 16384
        }
    }

    pub(crate) fn next_landmark(&self) -> u32 {
        let bs = self.snaps.iter().filter(|&&(_, id)| id >= FIRST_BUCKET);
        if bs.clone().count() >= 4
            && let Some(&(_, id)) = bs
                .filter(|&&(_, id)| self.pinned != Some(id))
                .min_by_key(|&&(p, id)| (p, id))
        {
            return id;
        }
        let next = self
            .snaps
            .iter()
            .filter_map(|&(_, id)| (id >= FIRST_BUCKET).then_some(id + 1))
            .max()
            .unwrap_or(FIRST_BUCKET);
        if self.pinned == Some(next) {
            next + 1
        } else {
            next
        }
    }

    /// The older free host ID for a long prompt end.
    fn prompt_landmark(&self) -> u32 {
        let at = |id| self.snaps.iter().find(|&&(_, s)| s == id).map(|&(p, _)| p);
        let (a, b) = (PROMPT_END, PROMPT_END + 1);
        match self.pinned {
            Some(id) if id == a => b,
            Some(id) if id == b => a,
            _ if at(a) <= at(b) => a,
            _ => b,
        }
    }

    /// Picks a snapshot ID for `end` within `prompt_len`.
    pub fn pick_id(&mut self, end: usize, prompt_len: usize) -> u32 {
        let is_tail = if prompt_len >= EXACT_SPLIT_MIN_PROMPT {
            prompt_len.saturating_sub(end) == EXACT_TAIL_SPLIT
        } else {
            prompt_len.saturating_sub(end) == 1
        };
        if end >= prompt_len {
            if prompt_len >= 4096 {
                self.prompt_landmark()
            } else {
                self.prompt_id()
            }
        } else if is_tail {
            self.tail_id()
        } else {
            let bucket = Self::landmark_bucket(end);
            if bucket > 0
                && !self
                    .snaps
                    .iter()
                    .any(|&(p, id)| id >= FIRST_BUCKET && Self::landmark_bucket(p) == bucket)
            {
                self.next_landmark()
            } else {
                self.chunk_id()
            }
        }
    }

    /// Records a saved checkpoint, replacing any prior entry for `id`.
    pub fn record(&mut self, pos: usize, id: u32) {
        self.snaps.retain(|&(_, s)| s != id);
        self.snaps.push((pos, id));
    }

    /// Consumes all tracked `(position, snap_id)` checkpoints.
    pub fn into_snaps(self) -> Vec<(usize, u32)> {
        self.snaps
    }
}

/// Retained exact-tail run with optional boundary checkpoints.
pub(crate) struct ExactSlot {
    pub(crate) run: RunId,
    tail: Vec<u128>,
    pub(crate) snaps: Vec<(usize, u32)>,
    pub(crate) kept_at: u64,
}

/// Longest prefix within `limit` plus `drop` tokens. Tail wins ties.
fn match_exact(
    entry: &ExactSlot,
    prompt: &[u128],
    limit: usize,
    drop: usize,
) -> Option<(usize, Option<u32>)> {
    let mut best: Option<(usize, Option<u32>)> = None;
    let len = entry.tail.len().saturating_sub(drop);
    if len > 0 && len <= limit && prompt.starts_with(&entry.tail) {
        best = Some((len, None));
    }
    for &(p, id) in &entry.snaps {
        if p <= limit
            && p + drop <= entry.tail.len()
            && prompt.starts_with(&entry.tail[..p + drop])
            && best.is_none_or(|(b, bs)| (p, false) > (b, bs.is_none()))
        {
            best = Some((p, Some(id)));
        }
    }
    best
}

/// Dense: each slot is one page of `context` rows.
pub struct Kept {
    pub(crate) pool: Pool,
    pub(crate) index: Prefixes,
    pub(crate) context: usize,
    /// Rows per page when paged, zero when dense.
    pub(crate) page: usize,
    /// Each slot's live run.
    pub(crate) runs: Vec<Option<RunId>>,
    /// Retained exact-tail runs pinned to their physical slots.
    pub(crate) exact: Vec<Option<ExactSlot>>,
    /// Max tokens past a prompt boundary before sliding rings wrap.
    pub(crate) ring_slack: usize,
    /// Paged: the free slots.
    pub(crate) free: Vec<u32>,
    /// Paged: the pages each slot's lane names.
    pub(crate) laned: Option<Vec<usize>>,
    /// Paged: slots share fewer physical pages than full capacity.
    pub(crate) shared: bool,
    /// Last exact tail a miss or cut dropped, under marks.
    evicted: Option<(u32, Vec<u32>)>,
    holds_evicted: bool,
    /// Slots whose exact tails were taken, for `take_gone`.
    pub(crate) gone: Vec<u32>,
    /// Uncopied COW forks kept across failed tiered grows.
    pub(crate) pending_copies: Vec<(RunId, PageCopy)>,
    /// Source pages held in `lanes` until `pending_copies` run.
    pub(crate) pending_deferred: Vec<u32>,
    hits: u64,
    misses: u64,
}

impl Kept {
    pub fn new(slots: usize, context: usize) -> Self {
        Self {
            pool: Pool::new(slots, context, Box::new(Oldest::default())),
            index: Prefixes::new(0),
            context,
            page: 0,
            runs: vec![None; slots],
            exact: (0..slots).map(|_| None).collect(),
            ring_slack: usize::MAX,
            free: Vec::new(),
            laned: None,
            shared: false,
            evicted: None,
            holds_evicted: false,
            gone: Vec::new(),
            pending_copies: Vec::new(),
            pending_deferred: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Sets the sliding-window rewind slack for prompt-boundary reuse.
    pub fn with_slack(mut self, slack: usize) -> Self {
        self.ring_slack = slack;
        self
    }

    /// Slots share whole and partial pages of `page` rows.
    pub fn paged(slots: usize, context: usize, pages: usize, page: usize) -> Self {
        Self {
            pool: Pool::new(pages, page, Box::new(Oldest::default())),
            index: Prefixes::new(1),
            page,
            free: (0..slots as u32).rev().collect(),
            laned: Some(vec![0; slots]),
            shared: pages < slots * context.div_ceil(page),
            ..Self::new(slots, context)
        }
    }

    /// Physical pages currently backing the pool.
    pub fn pool_pages(&self) -> usize {
        self.pool.pages_total()
    }

    /// Whether no live or retained runs exist.
    pub fn is_idle(&self) -> bool {
        let s = self.pool.stats();
        s.live_runs == 0 && s.kept_runs == 0
    }

    /// Expands physical pool without moving live pages.
    pub fn expand(&mut self, new_pages: usize) {
        self.pool.expand(new_pages);
        let full = self.runs.len() * self.context.div_ceil(self.pool.page_size());
        self.shared = self.pool.pages_total() < full;
    }

    /// Shrinks an idle physical pool down to `new_pages`.
    pub fn shrink(&mut self, new_pages: usize) -> bool {
        if !self.pool.shrink(new_pages) {
            return false;
        }
        let full = self.runs.len() * self.context.div_ceil(self.pool.page_size());
        self.shared = self.pool.pages_total() < full;
        true
    }

    /// Current and grown pool sizes that fit `need`.
    pub fn grow_target(&self, need: usize, max: usize, percent: usize) -> Option<(usize, usize)> {
        let cur = self.pool_pages();
        if cur >= max || need <= cur {
            return None;
        }
        Some((cur, (cur * percent / 100).max(need).min(max)))
    }

    /// Whether an idle pool exceeds `percent` of `min`.
    pub fn oversized(&self, min: usize, percent: usize) -> bool {
        min != 0 && self.pool_pages() * 100 > min * percent && self.is_idle()
    }

    /// Pages needed to admit `prompt_len` when pool is short.
    pub fn grow_needed_for_admit(&self, prompt_len: usize) -> Option<usize> {
        if self.laned.is_none() || self.free.is_empty() {
            return None;
        }
        let page = self.pool.page_size();
        let need_rows = match self.shared {
            true => prompt_len.max(1).min(self.context),
            false => self.context,
        };
        let need_pages = need_rows.div_ceil(page);
        let shortfall = (self.pool.promised() + need_pages).saturating_sub(self.pool.spare());
        (shortfall > 0).then(|| self.pool.pages_total() + shortfall)
    }

    /// New pool rows `prompt` adds beyond any live shared prefix.
    pub fn admit_need(&mut self, prompt: &[u32], limit: usize, drop: usize) -> usize {
        self.admit_key_need(&text_key(prompt), limit, drop)
    }

    pub(crate) fn admit_key_need(&mut self, prompt: &[u128], limit: usize, drop: usize) -> usize {
        if self.laned.is_none() {
            return 0;
        }
        let shared = if limit > 0
            && let Some((run, found)) = self.index.find(&self.pool, TAG, prompt, limit)
            && !self.pool.is_retained(run)
        {
            found.saturating_sub(drop)
        } else {
            0
        };
        prompt.len().saturating_sub(shared)
    }

    /// A slot for `prompt`, and at most `limit` kept rows.
    pub fn admit(&mut self, prompt: &[u32], limit: usize) -> Option<(u32, usize)> {
        self.admit_drop(&text_key(prompt), limit, 0)
    }

    /// Like `admit_exact`, reporting snapshot ID and inherited checkpoints.
    pub fn admit_exact_snap(&mut self, prompt: &[u32], limit: usize) -> Option<ExactAdopt> {
        self.admit_exact_drop(&text_key(prompt), limit, 0)
    }

    /// Exact or index admit, dropping `drop` rows for shifted MTP.
    pub fn admit_any(
        &mut self,
        prompt: &[u32],
        limit: usize,
        mode: (bool, usize),
    ) -> Option<ExactAdopt> {
        self.admit_key(&text_key(prompt), limit, mode)
    }

    pub(crate) fn admit_key(
        &mut self,
        prompt: &[u128],
        limit: usize,
        (exact, drop): (bool, usize),
    ) -> Option<ExactAdopt> {
        match exact {
            true => self.admit_exact_drop(prompt, limit, drop),
            false => self
                .admit_drop(prompt, limit, drop)
                .map(|(slot, skip)| ExactAdopt::plain(slot, skip)),
        }
    }

    fn admit_exact_drop(
        &mut self,
        prompt: &[u128],
        limit: usize,
        drop: usize,
    ) -> Option<ExactAdopt> {
        let worst = self.context;
        if self.laned.is_none() {
            while let Some((s, skip, restored)) = self.best_exact_dense(prompt, limit, drop) {
                // Under marks, a free page beats cutting a tail short.
                let cut = self.holds_evicted && {
                    let tail = self.exact[s].as_ref().expect("matched exact slot");
                    tail.tail.len().saturating_sub(drop + skip) > skip
                };
                if cut && self.pool.has_free() {
                    break;
                }
                let entry = self.take_tail(s as u32).expect("matched exact slot");
                if let Ok(adopted) = self.pool.adopt(entry.run, skip, worst) {
                    let slot = self.pool.pages(adopted).ok()?[0];
                    self.runs[slot as usize] = Some(adopted);
                    self.count(skip);
                    let snaps = entry
                        .snaps
                        .into_iter()
                        .filter(|&(p, _)| p <= skip)
                        .collect();
                    // Marks may keep the cut tail for its owner.
                    if cut {
                        self.evicted = tail_text(entry.tail).map(|t| (slot, t));
                    }
                    return Some(ExactAdopt {
                        slot,
                        source_slot: slot,
                        skip,
                        restored,
                        snaps,
                    });
                }
            }
            let run = self.pool.reserve(TAG, 1, worst).ok()?;
            let slot = self.pool.pages(run).ok()?[0];
            self.evict(slot);
            self.runs[slot as usize] = Some(run);
            self.count(0);
            return Some(ExactAdopt {
                slot,
                source_slot: slot,
                skip: 0,
                restored: None,
                snaps: Vec::new(),
            });
        }
        if self.free.is_empty() {
            return None;
        }
        let need = match self.shared {
            true => prompt.len().max(1).min(worst),
            false => worst,
        };
        while let Some((idx, skip, restored)) = self.best_exact_paged(prompt, limit, drop) {
            let src = self.free[idx];
            let (src_run, src_len) = {
                let e = self.exact[src as usize]
                    .as_ref()
                    .expect("matched exact slot");
                (e.run, e.tail.len().saturating_sub(drop))
            };
            // Sliding rings are slot-addressed and not copied by restore_state.
            if skip > 0
                && skip < src_len
                && self.ring_slack == usize::MAX
                && restored.is_some_and(|id| id >= PROMPT_END)
                && let Some(dst_idx) = self.pick_fork_slot(idx, src_len)
            {
                let dst = self.free[dst_idx];
                if let Ok(forked) = self.pool.fork(src_run, skip, need) {
                    if let Some(old) = self.exact[dst as usize].take() {
                        let _ = self.pool.release(old.run);
                    }
                    self.free.remove(dst_idx);
                    self.runs[dst as usize] = Some(forked);
                    if let Some(laned) = &mut self.laned {
                        laned[dst as usize] = 0;
                    }
                    self.count(skip);
                    return Some(ExactAdopt {
                        slot: dst,
                        source_slot: src,
                        skip,
                        restored,
                        snaps: Vec::new(),
                    });
                }
            }
            let run = self.exact[src as usize]
                .as_ref()
                .expect("matched exact slot")
                .run;
            match self.pool.adopt(run, skip, need) {
                Ok(adopted) => {
                    let entry = self.take_tail(src).expect("matched exact slot");
                    self.free.remove(idx);
                    self.runs[src as usize] = Some(adopted);
                    if let Some(laned) = &mut self.laned {
                        laned[src as usize] = 0;
                    }
                    self.count(skip);
                    let snaps = entry
                        .snaps
                        .into_iter()
                        .filter(|&(p, _)| p <= skip)
                        .collect();
                    return Some(ExactAdopt {
                        slot: src,
                        source_slot: src,
                        skip,
                        restored,
                        snaps,
                    });
                }
                Err(tessera_kv::Error::NoRoom(_)) => return None,
                Err(_) => {
                    self.take_tail(src);
                }
            }
        }
        let idx = self.pick_miss_slot();
        let slot = self.free[idx];
        self.evict(slot);
        let run = self.pool.reserve(TAG, 0, need).ok()?;
        self.free.remove(idx);
        self.runs[slot as usize] = Some(run);
        if let Some(laned) = &mut self.laned {
            laned[slot as usize] = 0;
        }
        self.count(0);
        Some(ExactAdopt {
            slot,
            source_slot: slot,
            skip: 0,
            restored: None,
            snaps: Vec::new(),
        })
    }

    pub(crate) fn best_exact_dense(
        &self,
        prompt: &[u128],
        limit: usize,
        drop: usize,
    ) -> Option<(usize, usize, Option<u32>)> {
        let mut best: Option<(usize, usize, Option<u32>)> = None;
        for (s, entry) in self.exact.iter().enumerate() {
            let Some((len, restored)) = entry
                .as_ref()
                .and_then(|e| match_exact(e, prompt, limit, drop))
            else {
                continue;
            };
            if best.is_none_or(|(_, b, br)| (len, restored.is_none()) > (b, br.is_none())) {
                best = Some((s, len, restored));
            }
        }
        best
    }

    pub(crate) fn best_exact_paged(
        &self,
        prompt: &[u128],
        limit: usize,
        drop: usize,
    ) -> Option<(usize, usize, Option<u32>)> {
        let mut best: Option<(usize, usize, Option<u32>)> = None;
        for (idx, &slot) in self.free.iter().enumerate() {
            let Some((len, restored)) = self.exact[slot as usize]
                .as_ref()
                .and_then(|e| match_exact(e, prompt, limit, drop))
            else {
                continue;
            };
            if best.is_none_or(|(_, b, br)| (len, restored.is_none()) >= (b, br.is_none())) {
                best = Some((idx, len, restored));
            }
        }
        best
    }

    /// Picks a spare free slot for non-destructive prefix forking.
    fn pick_fork_slot(&self, exclude_idx: usize, src_len: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, &s) in self.free.iter().enumerate() {
            if i == exclude_idx {
                continue;
            }
            let len = self.exact[s as usize].as_ref().map_or(0, |e| e.tail.len());
            if len == 0 {
                return Some(i);
            }
            if len < src_len && best.is_none_or(|(_, bl)| len < bl) {
                best = Some((i, len));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Drops `slot`'s exact tail, keeping its tokens for `take_evicted`.
    pub(crate) fn evict(&mut self, slot: u32) {
        if let Some(old) = self.take_tail(slot) {
            let _ = self.pool.release(old.run);
            self.evicted = self
                .holds_evicted
                .then(|| tail_text(old.tail).map(|t| (slot, t)))
                .flatten();
        }
    }

    /// Keeps each evicted tail's tokens for `take_evicted`.
    pub fn hold_evicted(&mut self) {
        self.holds_evicted = true;
    }

    /// Slot and tokens of the last dropped tail.
    pub fn take_evicted(&mut self) -> Option<(u32, Vec<u32>)> {
        self.evicted.take()
    }

    /// Prefers an unused slot over a warm exact tail.
    pub(crate) fn pick_miss_slot(&self) -> usize {
        for idx in (0..self.free.len()).rev() {
            if self.exact[self.free[idx] as usize].is_none() {
                return idx;
            }
        }
        0
    }

    fn admit_drop(&mut self, prompt: &[u128], limit: usize, drop: usize) -> Option<(u32, usize)> {
        let hit = self.index.find(&self.pool, TAG, prompt, limit);
        let worst = self.context;
        let Some(laned) = &mut self.laned else {
            let adopted = hit.and_then(|(run, found)| {
                let skip = found.saturating_sub(drop);
                let run = self.pool.adopt(run, skip, worst).ok()?;
                Some((run, skip))
            });
            let (run, skip) = match adopted {
                Some(found) => found,
                None => (self.pool.reserve(TAG, 1, worst).ok()?, 0),
            };
            let slot = self.pool.pages(run).ok()?[0];
            self.runs[slot as usize] = Some(run);
            self.count(skip);
            return Some((slot, skip));
        };
        let slot = *self.free.last()?;
        let need = match self.shared {
            true => prompt.len().max(1).min(worst),
            false => worst,
        };
        let forked = hit.and_then(|(run, found)| {
            let skip = found.saturating_sub(drop);
            if skip == 0 {
                return None;
            }
            if let Ok(r) = self.pool.fork(run, skip, need) {
                return Some((r, skip));
            }
            if !skip.is_multiple_of(self.page) {
                if let Ok(r) = self.pool.adopt(run, skip, need) {
                    return Some((r, skip));
                }
                let whole = (skip / self.page) * self.page;
                if whole > 0
                    && let Ok(r) = self.pool.fork(run, whole, need)
                {
                    return Some((r, whole));
                }
            }
            None
        });
        let (run, skip) = match forked {
            Some(found) => found,
            None => (self.pool.reserve(TAG, 0, need).ok()?, 0),
        };
        self.free.pop();
        self.runs[slot as usize] = Some(run);
        laned[slot as usize] = 0;
        self.count(skip);
        Some((slot, skip))
    }

    pub(crate) fn count(&mut self, skip: usize) {
        match skip {
            0 => (self.misses += 1, MISSES.add(1)),
            _ => (self.hits += 1, HITS.add(1)),
        };
    }

    /// Sets the pool's gauges.
    pub fn publish(&self) {
        let stats = self.pool.stats();
        SIZE.set(stats.size as u64);
        ACTIVE.set(stats.active as u64);
        WORST.set(stats.worst as u64);
        LIVE.set(stats.live_runs as u64);
        RETAINED.set(stats.kept_runs as u64);
    }

    pub fn totals(&self) -> Totals {
        Totals {
            pool: self.pool.stats(),
            hits: self.hits,
            misses: self.misses,
        }
    }

    /// Paged: grows each slot in `rows` once.
    #[cfg(test)]
    pub fn grow_rows(
        &mut self,
        rows: &[crate::Row],
        lanes: &mut crate::lanes::Lanes,
    ) -> Result<Vec<(usize, PageCopy, Option<bool>)>, Error> {
        self.grow_rows_tiered(rows, lanes, &mut |_, _| Ok(false))
    }

    /// Paged: grows each slot in `rows` and calls `on_set`.
    pub fn grow_rows_with(
        &mut self,
        rows: &[crate::Row],
        mut on_set: impl FnMut(u32, &[u32]),
    ) -> Result<Vec<PageCopy>, Error> {
        let (grown, copies) = self.grow_peaks(rows)?;
        for (slot, _) in grown {
            if let Some(pages) = self.pages(slot) {
                on_set(slot, pages);
            }
        }
        Ok(copies.into_iter().map(|(_, c)| c).collect())
    }

    /// Grows each slot once, returning old lengths and copies.
    pub(crate) fn grow_peaks(&mut self, rows: &[crate::Row]) -> Result<Grown, Error> {
        if self.laned.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut peaks: Vec<(u32, usize)> = Vec::new();
        for r in rows {
            let need = r.position as usize + 1;
            if let Some((_, best)) = peaks.last_mut().filter(|(s, _)| *s == r.slot) {
                *best = (*best).max(need);
            } else if let Some((_, best)) = peaks.iter_mut().find(|(s, _)| *s == r.slot) {
                *best = (*best).max(need);
            } else {
                peaks.push((r.slot, need));
            }
        }
        let mut asks = Vec::with_capacity(peaks.len());
        for &(slot, need) in &peaks {
            let run = self
                .runs
                .get(slot as usize)
                .and_then(|r| *r)
                .ok_or(Error::RowPlace)?;
            asks.push((run, need));
        }
        self.pool.widen_all(&asks)?;
        let mut grown_slots = Vec::new();
        let mut copies = Vec::new();
        for ((slot, need), (run, _)) in peaks.into_iter().zip(asks) {
            let prev = self.laned.as_ref().map_or(0, |l| l[slot as usize]);
            let (changed, slot_copies) = self.grow(slot, need)?;
            if changed.is_some() {
                grown_slots.push((slot, prev));
            }
            copies.extend(slot_copies.into_iter().map(|c| (run, c)));
        }
        Ok((grown_slots, copies))
    }

    /// Paged: grows slots for `rows`, returning COW page copies.
    pub fn grow_rows_tiered(
        &mut self,
        rows: &[crate::Row],
        lanes: &mut crate::lanes::Lanes,
        move_pages: &mut impl FnMut(Move, &[(u32, u32)]) -> Result<bool, Error>,
    ) -> Result<Vec<(usize, PageCopy, Option<bool>)>, Error> {
        let page = lanes.page;
        if !lanes.tiered() {
            let copies = self.grow_rows_with(rows, |slot, pages| lanes.set(slot, pages))?;
            return Ok(copies.into_iter().map(|c| (page, c, None)).collect());
        }
        let (grown_slots, copies, mut deferred) = self.prepare_tiered_copies(rows, lanes)?;
        let mut alloc_pages = Vec::new();
        for &(slot, prev) in &grown_slots {
            if let Some(pages) = self.pages(slot) {
                alloc_pages.extend_from_slice(&pages[prev.min(pages.len())..]);
            }
        }
        for &(_, c) in &copies {
            if !alloc_pages.contains(&c.to) {
                alloc_pages.push(c.to);
            }
        }
        let mut write_pages = Vec::new();
        let mut priority = self.page_priorities(lanes);
        let mut pin = |p: u32| {
            if !write_pages.contains(&p) {
                write_pages.push(p);
            }
            if let Some(pr) = priority.get_mut(p as usize) {
                *pr = EVICT_PINNED;
            }
        };
        for r in rows {
            if let Some(pages) = self.pages(r.slot)
                && let Some(&p) = pages.get(r.position as usize / page)
            {
                pin(p);
            }
        }
        for &(_, c) in &copies {
            pin(c.from);
            pin(c.to);
        }
        let moved = match lanes.ensure_vram(&alloc_pages, &write_pages, &priority, move_pages) {
            Ok(moved) => moved,
            Err(err) => {
                self.unwind_tiered(&grown_slots, copies, deferred);
                return Err(err);
            }
        };
        let mut out = Vec::with_capacity(copies.len() * 2);
        if !copies.is_empty() {
            for &(_, c) in &copies {
                let from = lanes.vram_page(c.from).ok_or(Error::RowPlace)?;
                let to = lanes.vram_page(c.to).ok_or(Error::RowPlace)?;
                let phys = PageCopy {
                    from,
                    to,
                    rows: c.rows,
                };
                if lanes.split() {
                    out.push((page, phys, Some(true)));
                    out.push((page, c, Some(false)));
                } else {
                    out.push((page, phys, None));
                }
            }
            deferred.retain(|&p| self.pool.live_holders(p) == 0);
            lanes.release_freed(&deferred);
        }
        let slots: Vec<u32> = match moved || !copies.is_empty() {
            true => (0..self.runs.len() as u32).collect(),
            false => grown_slots.into_iter().map(|(s, _)| s).collect(),
        };
        for slot in slots {
            if let Some(pages) = self.pages(slot) {
                lanes.set(slot, pages);
            }
        }
        Ok(out)
    }

    /// Classifies each pool page for `TIER_HOST` eviction priority.
    fn page_priorities(&self, lanes: &crate::lanes::Lanes) -> Vec<u8> {
        let mut priority = vec![EVICT_COLD; lanes.pages()];
        let live = self.runs.iter().filter(|r| r.is_some()).count();
        for slot in 0..self.runs.len() {
            let Some(pages) = self.pages(slot as u32) else {
                continue;
            };
            let len = pages.len();
            for (at, &p) in pages.iter().enumerate() {
                let holders = self.pool.live_holders(p);
                let cls = lanes.class(Spot { at, len, holders }, live);
                if let Some(pr) = priority.get_mut(p as usize) {
                    *pr = (*pr).max(cls);
                }
            }
        }
        priority
    }

    /// Whether `slot` can grow to `rows` without exceeding pool room.
    pub fn can_grow(&self, slot: u32, rows: usize) -> bool {
        if self.laned.is_none() {
            return true;
        }
        let Some(run) = self.runs.get(slot as usize).and_then(|r| *r) else {
            return false;
        };
        self.pool.can_widen(run, rows)
    }

    /// Paged: the slot's pages if changed, and COW copies.
    pub fn grow(
        &mut self,
        slot: u32,
        rows: usize,
    ) -> Result<(Option<&[u32]>, Vec<PageCopy>), Error> {
        let Some(lanes) = &mut self.laned else {
            return Ok((None, Vec::new()));
        };
        let run = self.runs[slot as usize].ok_or(Error::RowPlace)?;
        self.pool.widen(run, rows)?;
        let copies = self.pool.grow(run, rows)?;
        let pages = self.pool.pages(run)?;
        let laned = &mut lanes[slot as usize];
        let more = pages.len() != *laned || !copies.is_empty();
        *laned = pages.len();
        Ok((more.then_some(pages), copies))
    }

    /// Physical pages currently assigned to `slot`, if paged.
    pub fn pages(&self, slot: u32) -> Option<&[u32]> {
        self.laned.as_ref()?;
        let run = self.runs[slot as usize]?;
        self.pool.pages(run).ok()
    }

    fn retain_slot(&mut self, slot: u32, rows: usize) -> Option<RunId> {
        let run = self.runs[slot as usize].take()?;
        self.exact[slot as usize] = None;
        if self.laned.is_some() {
            self.free.push(slot);
        }
        let uncopied = self.pending_copies.iter().any(|&(r, _)| r == run);
        let grown = !uncopied && rows > 0 && self.pool.grow(run, rows).is_ok_and(|c| c.is_empty());
        if grown && self.pool.retain(run).is_ok() {
            return Some(run);
        }
        let _ = self.pool.release(run);
        None
    }

    /// Keeps a slot's rows under their tokens.
    pub fn finish(&mut self, slot: u32, history: Vec<u32>) {
        self.finish_key(slot, text_key(&history));
    }

    /// Keeps rows under an in-memory match key.
    pub fn finish_key(&mut self, slot: u32, history: Vec<u128>) {
        let rows = history.len();
        if let Some(run) = self.retain_slot(slot, rows) {
            self.index.keep(run, history, rows);
        }
    }

    /// Keeps exact rows and checkpoints under an in-memory match key.
    pub fn finish_exact_key(
        &mut self,
        slot: u32,
        history: Vec<u128>,
        snaps: Vec<(usize, u32)>,
        (drop, written): (usize, usize),
    ) {
        let (rows, mut snaps) = (history.len().saturating_sub(drop), snaps);
        let peak = written.max(rows);
        snaps.retain(|&(p, _)| p > 0 && p < rows && peak.saturating_sub(p) <= self.ring_slack);
        if let Some(run) = self.retain_slot(slot, rows) {
            let kept_at = self.next_stamp();
            self.exact[slot as usize] = Some(ExactSlot {
                run,
                tail: history,
                snaps,
                kept_at,
            });
        }
    }
}
