//! Per-drafter multi-slot online TTT fast-weight state and sync.

use super::*;

struct CachedDraft {
    anchor: u32,
    valid_steps: usize,
    ids: Vec<u32>,
    vals: Vec<f32>,
}

/// Selected output positions for a TTT shortlist launch.
#[derive(Clone, Copy, Debug)]
pub struct TttOrder {
    pub base: Option<usize>,
    pub ids: usize,
    pub vals: usize,
    pub conf: Option<usize>,
    pub k: usize,
}

/// Per-drafter online TTT fast-weight state across all slots.
pub struct TttState {
    cfg: TttCfg,
    out: Option<TttOutputs>,
    has_markov: bool,
    slots: Vec<TttSlot>,
    last_jobs: Vec<(u32, u32)>,
    last_cands: Vec<Option<CachedDraft>>,
    pending_sync: Vec<(u32, TttDelta)>,
}

impl TttState {
    /// Builds disabled or per-slot TTT state for `slot_count` lanes.
    pub fn new(cfg: TttCfg, out: Option<TttOutputs>, has_markov: bool, slot_count: usize) -> Self {
        if out.is_none() || !cfg.on() {
            return Self {
                cfg: TttCfg::OFF,
                out: None,
                has_markov,
                slots: Vec::new(),
                last_jobs: Vec::new(),
                last_cands: Vec::new(),
                pending_sync: Vec::new(),
            };
        }
        Self {
            cfg,
            out,
            has_markov,
            slots: (0..slot_count).map(|_| TttSlot::new(cfg)).collect(),
            last_jobs: Vec::with_capacity(slot_count),
            last_cands: (0..slot_count).map(|_| None).collect(),
            pending_sync: Vec::new(),
        }
    }

    /// Whether online TTT fast-weight reranking is active.
    pub fn active(&self) -> bool {
        self.out.is_some()
    }

    /// Deterministic `(lr_bits, every)` tag for TP startup agreement.
    pub fn mode_tag(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        if self.active() {
            out[..4].copy_from_slice(&self.cfg.lr.to_bits().to_le_bytes());
            out[4..].copy_from_slice(&(self.cfg.every as u32).to_le_bytes());
        }
        out
    }

    /// Clears cached shortlists for `slots` after non-TTT or skip launches.
    pub fn clear_cached(&mut self, slots: impl IntoIterator<Item = u32>) {
        if !self.active() {
            return;
        }
        for slot in slots {
            if let Some(c) = self.last_cands.get_mut(slot as usize) {
                *c = None;
            }
        }
    }

    /// Output bitmask for shortlist, optional Markov tokens, and confidence.
    pub fn wants_bits(&self) -> Option<u32> {
        self.out.map(|o| o.wants_bits(self.has_markov))
    }

    /// Output positions `(base, ids, vals, conf, k)` in launch outputs.
    pub fn output_order(&self) -> Option<TttOrder> {
        let out = self.out?;
        let bits = out.wants_bits(self.has_markov);
        let pos = |idx: usize| (bits & ((1u32 << idx.min(31)) - 1)).count_ones() as usize;
        Some(TttOrder {
            base: self.has_markov.then_some(out.base_out).flatten().map(pos),
            ids: pos(out.ids_out),
            vals: pos(out.vals_out),
            conf: out.conf_out.map(pos),
            k: out.k,
        })
    }

    /// Records `(slot, anchor)` order for the launch just submitted.
    pub fn record_jobs(&mut self, jobs: impl Iterator<Item = (u32, u32)>) {
        if !self.active() {
            return;
        }
        self.last_jobs.clear();
        self.last_jobs.extend(jobs);
    }

    /// Resets fast weights and cached candidates for `slot`.
    pub fn reset_slot(&mut self, slot: u32) {
        let idx = slot as usize;
        if let Some(st) = self.slots.get_mut(idx) {
            st.reset();
        }
        if let Some(c) = self.last_cands.get_mut(idx) {
            *c = None;
        }
        self.pending_sync.retain(|&(s, _)| s != slot);
    }

    /// Resets fast weights, caches, and queued deltas across all slots.
    pub fn reset_all(&mut self) {
        for st in &mut self.slots {
            st.reset();
        }
        for c in &mut self.last_cands {
            *c = None;
        }
        self.last_jobs.clear();
        self.pending_sync.clear();
    }

    fn rerank_one(
        &mut self,
        (slot, anchor): (u32, u32),
        (n, k): (usize, usize),
        (c_ids, c_vals): (&[u32], &[f32]),
        base_ids: Option<&[u32]>,
        conf: Option<&[f32]>,
    ) -> DraftOut {
        let idx = slot as usize;
        let vocab = self.out.map_or(u32::MAX, |o| o.vocab);
        let (picked, adapted_lp) = self
            .slots
            .get(idx)
            .map(|st| {
                st.rerank_block(
                    anchor,
                    (n, k),
                    (c_ids, c_vals),
                    base_ids,
                    (vocab, self.has_markov),
                )
            })
            .unwrap_or_else(|| {
                (
                    (0..n)
                        .map(|s| base_ids.map_or(c_ids[s * k], |b| b[s]))
                        .collect(),
                    vec![f32::NAN; n],
                )
            });
        let valid_steps = picked.len();
        if let Some(cell) = self.last_cands.get_mut(idx) {
            *cell = Some(CachedDraft {
                anchor,
                valid_steps,
                ids: c_ids.to_vec(),
                vals: c_vals.to_vec(),
            });
        }
        let lp = conf.map(|p| {
            p[..valid_steps]
                .iter()
                .enumerate()
                .map(|(step, &v)| {
                    let base_tok = base_ids.map_or(c_ids[step * k], |b| b[step]);
                    if picked[step] == base_tok {
                        v.clamp(1e-6, 1.0).ln()
                    } else {
                        adapted_lp[step]
                    }
                })
                .collect()
        });
        (picked, lp)
    }

    /// Reranks batched top-K candidates with each slot's fast weights.
    pub fn rerank_batch(
        &mut self,
        (n, k): (usize, usize),
        (ids, vals): (&[u32], &[f32]),
        base_ids: Option<&[u32]>,
        conf: Option<&[f32]>,
        count: usize,
    ) -> Vec<DraftOut> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let job = self.last_jobs.get(i).copied().unwrap_or((0, 0));
            let (lo, hi) = (i * n * k, (i + 1) * n * k);
            let b_slice = base_ids.map(|b| &b[i * n..(i + 1) * n]);
            let c_slice = conf.map(|p| &p[i * n..(i + 1) * n]);
            out.push(self.rerank_one(job, (n, k), (&ids[lo..hi], &vals[lo..hi]), b_slice, c_slice));
        }
        out
    }

    /// Reranks greedy slots in a mixed Gumbel-Max logits batch.
    pub fn rerank_mixed(
        &mut self,
        out: &mut [DraftOut],
        logits: &[f32],
        base_ids: Option<&[u32]>,
        conf: Option<&[f32]>,
        n: usize,
        is_gumbel: impl Iterator<Item = bool>,
    ) {
        let Some(meta) = self.out else {
            return;
        };
        let count = out.len();
        let vocab = meta.vocab as usize;
        if count == 0 || n == 0 || vocab == 0 || logits.len() < count * n * vocab {
            return;
        }
        let k = meta.k;
        for (i, gumbel) in is_gumbel.enumerate().take(count) {
            let job = self.last_jobs.get(i).copied().unwrap_or((0, 0));
            if gumbel {
                self.clear_cached([job.0]);
                continue;
            }
            let mut c_ids = Vec::with_capacity(n * k);
            let mut c_vals = Vec::with_capacity(n * k);
            for step in 0..n {
                let row0 = (i * n + step) * vocab;
                let (mut r_ids, mut r_vals) = extract_top_raw(&logits[row0..row0 + vocab], k);
                r_ids.resize(k, meta.vocab);
                r_vals.resize(k, f32::NEG_INFINITY);
                c_ids.extend_from_slice(&r_ids);
                c_vals.extend_from_slice(&r_vals);
            }
            let b_slice = base_ids.map(|b| &b[i * n..(i + 1) * n]);
            let c_slice = conf.map(|p| &p[i * n..(i + 1) * n]);
            out[i] = self.rerank_one(job, (n, k), (&c_ids, &c_vals), b_slice, c_slice);
        }
    }

    /// Buffers verify supervision for `slot`. Returns whether flush triggers.
    pub fn observe(
        &mut self,
        slot: u32,
        anchor: Option<u32>,
        committed: &[u32],
        draft_k: usize,
        target_logits: Option<(&[f32], usize)>,
    ) -> bool {
        let Some(out) = self.out else {
            return false;
        };
        let idx = slot as usize;
        let Some(cached) = self.last_cands.get_mut(idx).and_then(Option::take) else {
            return false;
        };
        if let Some(want) = anchor
            && cached.anchor != want
        {
            return false;
        }
        let k = out.k;
        let max_steps = committed
            .len()
            .min(draft_k)
            .min(cached.valid_steps)
            .min(cached.ids.len() / k);
        if max_steps == 0 {
            return false;
        }
        let mut samples = Vec::with_capacity(max_steps);
        for step in 0..max_steps {
            let prev = if step == 0 {
                cached.anchor
            } else {
                committed[step - 1]
            };
            let base = step * k;
            let (t_ids, t_probs) = match target_logits {
                Some((logits, vocab)) if vocab > 0 && (step + 1) * vocab <= logits.len() => {
                    extract_top(&logits[step * vocab..(step + 1) * vocab], TTT_TOP_K)
                }
                _ => (vec![committed[step]], vec![1.0]),
            };
            let mut d_ids = Vec::with_capacity(k);
            let mut d_vals = Vec::with_capacity(k);
            for (&id, &val) in cached.ids[base..base + k]
                .iter()
                .zip(&cached.vals[base..base + k])
            {
                if id < out.vocab && val.is_finite() {
                    d_ids.push(id);
                    d_vals.push(val);
                }
            }
            samples.push(TttSample {
                prev,
                draft_ids: d_ids,
                draft_logits: d_vals,
                target_ids: t_ids,
                target_probs: t_probs,
            });
        }
        self.slots
            .get_mut(idx)
            .is_some_and(|st| st.observe_round(samples))
    }

    /// Applies local micro-update on `slot` in single-rank mode.
    pub fn flush_local(&mut self, slot: u32) {
        if let Some(st) = self.slots.get_mut(slot as usize) {
            let d = st.compute_delta();
            st.apply_synced(&d);
        }
    }

    /// Computes, applies, and encodes solo rank-0 sync bytes.
    pub fn flush_lead(&mut self, slot: u32) -> Vec<u8> {
        let d = self
            .slots
            .get_mut(slot as usize)
            .map_or_else(TttDelta::default, TttSlot::compute_delta);
        let mut out = Vec::new();
        push_u32(&mut out, TTT_SYNC_TAG);
        push_u32(&mut out, slot);
        d.encode(&mut out);
        if let Some(st) = self.slots.get_mut(slot as usize) {
            st.apply_synced(&d);
        }
        out
    }

    /// Decodes and applies solo sync bytes sent by rank 0.
    pub fn apply_solo(&mut self, mut bytes: &[u8]) -> bool {
        if take_u32(&mut bytes) != Some(TTT_SYNC_TAG) {
            return false;
        }
        let Some(slot) = take_u32(&mut bytes) else {
            return false;
        };
        if (slot as usize) >= self.slots.len() {
            return false;
        }
        let Some(d) = TttDelta::decode(&mut bytes) else {
            return false;
        };
        if !bytes.is_empty() {
            return false;
        }
        self.slots[slot as usize].apply_synced(&d);
        true
    }

    /// Observes one batched slot and queues rank-0 delta when due.
    pub fn observe_batch(
        &mut self,
        slot: u32,
        anchor: u32,
        committed: &[u32],
        draft_k: usize,
        logits: Option<(&[f32], usize)>,
        rank: Option<u32>,
    ) {
        if !self.active()
            || draft_k == 0
            || !self.observe(slot, Some(anchor), committed, draft_k, logits)
        {
            return;
        }
        match rank {
            None => self.flush_local(slot),
            Some(0) => {
                let d = self
                    .slots
                    .get_mut(slot as usize)
                    .map_or_else(TttDelta::default, TttSlot::compute_delta);
                self.pending_sync.push((slot, d));
            }
            Some(_) => {}
        }
    }

    /// Takes encoded rank-0 batch deltas for the round wire.
    pub fn take_wire(&mut self) -> Vec<u8> {
        let deltas = std::mem::take(&mut self.pending_sync);
        if deltas.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        push_u32(&mut out, deltas.len() as u32);
        for (slot, d) in deltas {
            push_u32(&mut out, slot);
            d.encode(&mut out);
        }
        out
    }

    /// Applies encoded batch deltas from rank 0 across all ranks.
    pub fn apply_wire(&mut self, mut bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let Some(n) = take_u32(&mut bytes) else {
            return;
        };
        let cap = self.slots.len();
        if n as usize > cap {
            return;
        }
        let mut parsed = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let Some(slot) = take_u32(&mut bytes) else {
                return;
            };
            if (slot as usize) >= self.slots.len() {
                return;
            }
            let Some(d) = TttDelta::decode(&mut bytes) else {
                return;
            };
            parsed.push((slot, d));
        }
        if !bytes.is_empty() {
            return;
        }
        for (slot, d) in parsed {
            self.slots[slot as usize].apply_synced(&d);
        }
    }

    /// Aggregate resident bytes across slots and `slot` update count.
    pub fn stats(&self, slot: u32) -> (usize, u64) {
        let mut bytes: usize = self.slots.iter().map(TttSlot::memory_bytes).sum();
        for c in self.last_cands.iter().flatten() {
            bytes += (c.ids.capacity() + c.vals.capacity()) * 4;
        }
        for (_, d) in &self.pending_sync {
            bytes += d.bias.capacity() * 8
                + d.pairs.capacity() * 12
                + (d.left.capacity() + d.right.capacity()) * (4 + TTT_RANK * 4);
        }
        let updates = self.slots.get(slot as usize).map_or(0, |s| s.updates);
        (bytes, updates)
    }
}
