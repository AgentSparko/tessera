//! Knobs the scheduler reads each step, scoped by decoding answers.

use super::{Batch, Picked, Policy, Seq};
use crate::kept::{Kept, SnapTrack};
use crate::ranks::{Buckets, bucket_ranks, graph_row_cap};
use crate::sample::Target as SampleTarget;
use crate::{Engine, Error, Event, Reason, Row, TokenLogprob};
use tessera_engine_hooks::sample::{PromptLpPlan, prompt_lp_chunk};
use tessera_engine_hooks::{
    EXACT_SPLIT_MIN_PROMPT, EXACT_TAIL_SPLIT, Hooks, StateOp, snap_need, state_ops_fit,
    yoco_tail_split,
};
use tessera_lower::Device;
use tessera_lower::module::Target;
use tessera_run::run::stage_bytes;
use tessera_run::sizer;

tessera_lower::knob_table! {
    kernel "batch" as BatchKnobs;
    // Each step's row budget. Decodes always run, as with `Fair`.
    rows = tessera_engine_settings::FAST_MAX_ROWS, knob 1..=usize::MAX as u64;
    // Prompt rows beside decodes. Reads keep `batch:rows` chunks.
    prefill_rows, knob 1..=65_536, unset;
    // Steps feeding answers alone after each prompt chunk.
    decode_steps = 0, knob 0..=usize::MAX as u64;
    // Extra percent of `rows` folded to absorb a tail.
    tail_fold = 25, knob 0..=100;
    // Bucket padding rows allowed per folded row.
    tail_fold_pad = 4, knob 0..=usize::MAX as u64;
    // One rank pads 257-2048 prompt rows to 128-row steps.
    fine_rows = 0, knob 0..=1;
    // Maximum speculative verification rows across active slots.
    verify_rows = 0, knob 0..=usize::MAX as u64;
    // Minimum prefill row count probed for weight staging.
    probe_rows = 0, knob 0..=usize::MAX as u64;
    // Device memory MiB reserved for co-resident drafters at peak.
    reserve_mib = 0, knob 0..=usize::MAX as u64;
    // Portion of `reserve_mib` already resident in host RAM.
    held_mib = 0, knob 0..=usize::MAX as u64;
    // 1 orders prompts by virtual finish, 0 by `active`.
    order = 1, knob 0..=1;
    // Host MiB cap for F32 logits in one prompt-logprobs chunk.
    prompt_lp_mib = tessera_engine_hooks::sample::DEFAULT_PROMPT_LP_MIB, knob 1..=usize::MAX as u64;
    fine_rows = 1, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "kv" as KvKnobs;
    // Pool growth, then idle pool size, as percents.
    grow_percent = 200, knob 101..=1_000;
    keep_percent = 200, knob 100..=1_000;
    // Host MiB snapshots keep free. Unset: min(8 GiB, total/4).
    snap_floor_mib, knob 0..=usize::MAX as u64, dynamic;
    // Max rows per launch a sliding KV ring reserves.
    ring_chunk = tessera_lower::RING_CHUNK, knob 64..=65_536;
}

impl Batch<'_> {
    /// Uploads one weight into the underlying engine.
    pub fn load_weight(&mut self, at: u32, w: &crate::Weight) -> Result<(), Error> {
        self.engine.load_weight(at, w)
    }

    /// Waits for every rank to be ready before stepping.
    pub fn ready(&mut self) -> Result<(), Error> {
        self.engine.ready()
    }
}

/// Device snapshot id the sink band keeps.
const BAND_SNAP: u32 = 3;

impl Engine {
    fn target(&self, decoding: usize) -> Target<'_> {
        Target {
            rows: decoding as u64,
            chip: &self.device.platform.arch,
        }
    }

    /// As `chunk`, while `decoding` answers decode.
    pub(crate) fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        let target = self.target(decoding);
        let mut rows = asked.unwrap_or_else(|| BatchKnobs::at(&self.device.knobs, target).rows());
        if self.ring_chunk > 0 {
            rows = rows.min(self.ring_chunk);
        }
        rows.min(self.context).max(1)
    }

    /// The runtime `kernel:name` while `decoding` answers decode.
    pub fn knob(&self, kernel: &str, name: &str, decoding: usize) -> Option<usize> {
        tessera_speculate::served_knob(&self.device.knobs, kernel, name, &self.target(decoding))
    }

    /// Whether `spec:exact_sampled` is on: only kept picks draw.
    pub(crate) fn exact_sampled(&self) -> bool {
        self.knob("spec", "exact_sampled", 0).is_some_and(|v| v > 0)
    }

    /// A `batch` knob read by the count of decoding answers.
    pub(super) fn batch_by<T: 'static>(
        &self,
        read: fn(BatchKnobs<'_>) -> T,
    ) -> Box<dyn Fn(usize) -> T> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        Box::new(move |decoding| {
            let rows = decoding as u64;
            read(BatchKnobs::at(&knobs, Target { rows, chip: &chip }))
        })
    }

    /// `policy` wrapped in `Order` by `batch:order`.
    pub(super) fn ordered(&self, policy: Box<dyn Policy>) -> Box<dyn Policy> {
        Box::new(Order::new(policy, self.batch_by(|k| k.order() > 0)))
    }

    /// Idle pool size threshold as a percent of minimum pages.
    pub(super) fn keep_percent(&self) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(0)).keep_percent()
    }

    /// Launch row buckets for this engine's graph.
    pub(crate) fn row_bucket_ctx(&self) -> Buckets {
        let cap = graph_row_cap(&self.graph, self.slots, self.context, self.ring_chunk);
        buckets(&self.device, cap)
    }

    /// Padded row count this engine launches for `rows`.
    pub fn launch_bucket(&self, rows: usize) -> usize {
        self.row_bucket_ctx().rows(rows)
    }

    /// Upper bound on rows a folded prefill step launches.
    pub(super) fn fold_cap(&self) -> usize {
        let b = self.row_bucket_ctx();
        let fast = b.prompt(tessera_engine_settings::FAST_MAX_ROWS);
        self.context.min(fast).min(b.cap)
    }

    /// As `knob` without decoding answers, checking `spec` chip entries.
    pub fn knob_reader(&self) -> impl Fn(&str, &str) -> Option<usize> + Send + use<> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        move |kernel, name| {
            let target = Target {
                rows: 0,
                chip: &chip,
            };
            tessera_speculate::served_knob(&knobs, kernel, name, &target)
        }
    }
}

/// Answers among `seqs` that feed one decode row next step.
fn decoding(seqs: &[Seq]) -> usize {
    let one = |s: &&Seq| !s.prefilling() && s.pending() > 0;
    seqs.iter().filter(one).count()
}

impl Batch<'_> {
    /// Retires queued, paused, or active answers whose caller disconnected.
    pub(super) fn drop_cancelled(&mut self) -> Result<(), Error> {
        self.waiting.retain(|(req, _)| !req.is_cancelled());
        self.paused.retain(|seq| !seq.request.is_cancelled());
        for i in (0..self.active.len()).rev() {
            if self.active[i].live.is_none() && self.active[i].request.is_cancelled() {
                self.finish(i)?;
            }
        }
        Ok(())
    }

    /// Ends each answer whose next row lies past the context.
    pub(super) fn fit(&mut self) -> Result<bool, Error> {
        let (context, before, mut i) = (self.engine.context, self.active.len(), 0);
        while i < self.active.len() {
            if self.active[i].fed + self.active[i].pending() <= context {
                i += 1;
            } else {
                (self.active[i].sink)(Event::Done(Reason::Context));
                self.finish(i)?;
            }
        }
        Ok(self.active.len() < before)
    }

    /// Answers that feed one decode row next step.
    pub(super) fn decoding(&self) -> usize {
        decoding(&self.active)
    }

    /// The most rows one step feeds.
    pub fn budget(&mut self, rows: usize) {
        self.budget = Some(rows);
    }

    /// The row budget, and its `prefill_rows` cap for `Fair`.
    pub(super) fn rows(&self) -> (usize, usize) {
        let decoding = self.decoding();
        let rows = match self.budget {
            Some(rows) => rows,
            None => self.engine.chunk_at(None, decoding),
        };
        let cap = match decoding {
            0 => None,
            _ => BatchKnobs::at(&self.engine.device.knobs, self.engine.target(decoding))
                .prefill_rows(),
        };
        (rows, cap.map_or(rows, |cap| rows.min(decoding + cap)))
    }

    /// Ages every admitted answer by `rows` launched rows.
    pub(super) fn age(&mut self, rows: usize) {
        for s in self.active.iter_mut().chain(&mut self.paused) {
            s.waited = s.waited.saturating_add(rows as u64);
        }
    }

    /// Tells the policy which answers a launch of `rows` fed.
    pub(super) fn launched(&mut self, owners: &[(usize, bool)], rows: usize) {
        self.age(rows);
        let at: Vec<usize> = owners.iter().map(|&(at, _)| at).collect();
        self.policy.fed(&self.active, &at);
    }

    /// Host MiB cap for one prompt-logprobs chunk.
    pub(super) fn prompt_lp_mib(&self) -> usize {
        let target = self.engine.target(self.decoding());
        BatchKnobs::at(&self.engine.device.knobs, target).prompt_lp_mib()
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(super) fn grow_percent(&self) -> usize {
        let target = self.engine.target(self.decoding());
        KvKnobs::at(&self.engine.device.knobs, target).grow_percent()
    }

    pub(super) fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let (max, percent) = (self.engine.max_pool_pages(), self.grow_percent());
        let grow = |k: &Kept| k.grow_target(min_pages, max, percent);
        let Some((cur, target)) = self.kept.as_ref().and_then(grow) else {
            return Ok(false);
        };
        let got = self.engine.sync_kv_pool(target)?;
        if let Some(kept) = &mut self.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    pub(super) fn best_effort_grow(&mut self, min_pages: usize) -> Result<(), Error> {
        match self.grow_kv_pool(min_pages) {
            Ok(_) => Ok(()),
            Err(e) if crate::kv_pool::capacity_err(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub(super) fn maybe_shrink_kv_pool(&mut self) -> Result<(), Error> {
        let (keep, min) = (self.engine.keep_percent(), self.engine.min_pool_pages());
        if self.busy()
            || !self.reading.is_empty()
            || !self.kept.as_ref().is_some_and(|k| k.oversized(min, keep))
        {
            return Ok(());
        }
        match self.engine.sync_kv_pool(min) {
            Ok(got) if got == min => {
                if let Some(kept) = &mut self.kept {
                    kept.shrink(min);
                }
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) if crate::kv_pool::capacity_err(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Target position before prompt end for reuse or YOCO.
    fn exact_target(&self, seq: &Seq, fed: usize) -> Option<usize> {
        let bounded = self.engine.bounded_plan().is_some();
        if bounded || seq.prompt_len < 2 {
            return None;
        }
        let yoco = if self.decoding() == 0 {
            self.engine.yoco_tail()
        } else {
            0
        };
        let exact = usize::from(self.exact_reuse()) * EXACT_TAIL_SPLIT;
        if exact == 0 && yoco == 0 {
            return None;
        }
        let chunk = self.rows().1.saturating_sub(self.decoding()).max(1);
        let split = yoco_tail_split(seq.prompt_len, seq.start_pos, fed, (chunk, yoco, exact));
        if split == 0 {
            return None;
        }
        let off = if split > exact || seq.prompt_len >= EXACT_SPLIT_MIN_PROMPT {
            split
        } else {
            1
        };
        let target = seq.prompt_len.saturating_sub(off);
        (fed < target).then_some(target)
    }

    /// Rows `seq` feeds from `fed` until its next cut.
    pub(super) fn cut_limit_at(&self, seq: &Seq, fed: usize) -> usize {
        let mut end = seq.fed + seq.pending();
        if let Some(t) = self.exact_target(seq, fed) {
            end = end.min(t);
        }
        if (self.exact_reuse() || self.reuse_exact)
            && let Some(&b) = self.coalesce_cuts[seq.slot as usize]
                .iter()
                .filter(|&&b| b > fed)
                .min()
        {
            end = end.min(b);
        }
        let mark = seq.marks.iter().rev().find(|&&b| b > fed).copied();
        let limit = mark.map_or(end, |b| end.min(b)).saturating_sub(fed);
        if fed == seq.fed
            && let Some(cap) = self.engine.bounded_chunk_cap(seq.slot)
        {
            return limit.min(cap);
        }
        limit
    }

    /// Folded row count absorbing `need` past `budget`, when worthwhile.
    pub(crate) fn fold_take(&self, budget: usize, used: usize, need: usize) -> Option<usize> {
        self.fold_scored(budget, used, need, false)
    }

    /// As `fold_take`, sizing every row as picked when `scored`.
    pub(crate) fn fold_scored(
        &self,
        budget: usize,
        used: usize,
        need: usize,
        scored: bool,
    ) -> Option<usize> {
        let (next, max_rows) = (used.saturating_add(need), self.engine.fold_cap());
        let target = self.engine.target(self.decoding());
        let k = BatchKnobs::at(&self.engine.device.knobs, target);
        let cap = budget.saturating_add(budget.saturating_mul(k.tail_fold()) / 100);
        let b = self.engine.row_bucket_ctx();
        let size = |n| if scored { b.rows(n) } else { b.prompt(n) };
        let bucket = (next > budget && next <= cap.min(max_rows)).then(|| size(next))?;
        let pad = bucket.saturating_sub(size(budget));
        let r = k.tail_fold_pad();
        let fits = r == 0 || (next - budget).saturating_mul(r) >= pad;
        (bucket <= max_rows && fits).then_some(next)
    }

    /// Raises a pure-prefill `budget` to absorb a tail chunk.
    pub(super) fn fold_budget(&self, budget: usize) -> usize {
        let (mut used, mut pre) = (0usize, self.active.iter().filter(|s| s.prefilling()));
        while self.decoding() == 0
            && let Some(seq) = pre.next()
        {
            if used.saturating_add(seq.pending()) <= budget {
                used += seq.pending();
            } else if pre.next().is_none() {
                return self
                    .fold_take(budget, used, self.cut_limit_at(seq, seq.fed))
                    .unwrap_or(budget);
            } else {
                break;
            }
        }
        budget
    }

    /// Trims rows before exact-tail splits and coalesce cuts.
    pub(super) fn split_exact_tail(&self, rows: &mut Vec<Row>) {
        let exact = self.exact_reuse();
        let yoco = self.engine.yoco_tail() > 0 && self.decoding() == 0;
        if !exact && !self.reuse_exact && !yoco {
            return;
        }
        for seq in &self.active {
            let cut = self.exact_target(seq, seq.fed);
            let cuts = &self.coalesce_cuts[seq.slot as usize];
            tessera_engine_hooks::trim_slot_rows(rows, seq.slot, seq.fed, cut, cuts);
        }
    }

    /// Hints the next host-PLE chunk during single-sequence prefill.
    pub(super) fn hint_ple(&mut self, at: usize, fed_now: usize, budget: usize) {
        let seq = &self.active[at];
        let rem = self.cut_limit_at(seq, seq.fed + fed_now);
        if rem == 0 {
            return;
        }
        let take = self.fold_take(budget, 0, rem).unwrap_or(rem.min(budget));
        let next: Vec<Row> = (fed_now..fed_now + take)
            .filter_map(|i| seq.row(i))
            .collect();
        if !next.is_empty() {
            self.engine.hint_next_ple(next);
        }
    }

    /// Whether `rows` can skip trailing sliding-window layers via `Wants::EARLY`.
    pub(super) fn can_yoco_early(&self, rows: &[Row], owners: &[(usize, bool)]) -> bool {
        let tail = self.engine.yoco_tail();
        if tail == 0 || self.engine.bounded_plan().is_some() {
            return false;
        }
        owners.iter().all(|&(at, _)| {
            let seq = &self.active[at];
            let n = rows.iter().filter(|r| r.slot == seq.slot).count();
            let end = seq.fed + n;
            let hits = |bs: &[usize]| bs.iter().any(|&b| b >= end && b < end + tail);
            seq.pending().saturating_sub(n) >= tail
                && !hits(&seq.marks)
                && !hits(&self.coalesce_cuts[seq.slot as usize])
        })
    }

    /// Saves a recurrent checkpoint for `active[idx]` at its current `fed`.
    pub(super) fn save_seq_snap(&mut self, idx: usize) -> Result<(), Error> {
        if !self.exact_reuse() {
            return Ok(());
        }
        let s = &self.active[idx];
        let (slot, fed, prompt_len) = (s.slot, s.fed, s.prompt_len);
        let band = self.engine.bounded_plan().map(|p| p.config.fixed());
        // Compaction changes rows past the band.
        if fed == 0 || fed > prompt_len || band.is_some_and(|f| fed > f) {
            return Ok(());
        }
        let forced = tessera_engine_hooks::take_cut(&mut self.coalesce_cuts[slot as usize], fed)
            && !self.waiting.is_empty();
        let id = match band {
            Some(f) if fed == f => BAND_SNAP,
            _ => self.active[idx]
                .snaps
                .pick_or_force(fed, prompt_len, forced),
        };
        let saved = if forced {
            self.engine.copy_state(slot, id, true).unwrap_or(false)
        } else {
            self.engine.copy_state(slot, id, true)?
        };
        if saved {
            self.active[idx].snaps.record(fed, id);
        }
        if saved && band == Some(fed) {
            // Pinned, later snapshots leave the band's id alone.
            let snaps = std::mem::take(&mut self.active[idx].snaps).into_snaps();
            self.active[idx].snaps = SnapTrack::adopted(snaps, Some(id));
        }
        Ok(())
    }

    /// Releases a slot and retains reusable rows.
    pub(super) fn release_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mut snaps: Vec<(usize, u32)>,
        (written, visual): (usize, Option<&tessera_engine_hooks::VisualPrompt>),
    ) {
        self.coalesce_cuts[slot as usize].clear();
        self.engine.set_slot_visual(slot, None);
        self.engine.reset_slot(slot);
        let exact = self.exact_reuse();
        let text_end = super::visual_cut(visual, history.len());
        let matched = visual.filter(|_| self.engine.rank().is_none());
        if matched.is_none() {
            history.truncate(text_end);
        }
        if exact && history.len() < written {
            history.clear();
            snaps.clear();
        }
        let mut stale = false;
        if let Some(fixed) = self.engine.bounded_plan().map(|p| p.config.fixed()) {
            if visual.is_some() {
                history.clear();
                snaps.clear();
            } else if self.engine.stateful() && written > fixed {
                snaps.retain(|&(p, _)| p <= fixed);
                stale = true;
            }
            history.truncate(fixed);
        }
        if !self.engine.stateful() {
            let spill_end = text_end.min(history.len());
            self.engine
                .spill_kv(self.kept.as_ref(), slot, &history[..spill_end], true);
        }
        if let Some(kept) = &mut self.kept {
            if !exact && self.engine.stateful() {
                history.clear();
            }
            let mut key = tessera_engine_hooks::match_key(&history, matched).unwrap_or_default();
            // State is past the band: only snapshots match.
            if stale && !key.is_empty() {
                key.push(u128::MAX);
            }
            if exact {
                kept.finish_exact_key(slot, key, snaps, (0, written));
            } else {
                kept.finish_key(slot, key);
            }
        } else {
            self.free.push(slot);
        }
        let e = &mut *self.engine;
        match self.kept.as_mut() {
            Some(k) => k.release(e, slot, |e, n| e.snap_room(n), Engine::clear_state_snaps),
            None => e.clear_state_snaps(slot, &[]),
        }
    }
}

impl Engine {
    pub(crate) fn is_lead(&self) -> bool {
        self.control.as_ref().is_some_and(|c| c.rank() == 0)
    }

    fn queue_op(&mut self, q: bool, op: StateOp) {
        if let (true, true, Some(ops)) = (q, self.is_lead(), &mut self.pending_state_ops) {
            ops.push(op);
        }
    }

    pub(crate) fn state_copy(&mut self, s: u32, id: u32, sv: bool, q: bool) -> Result<bool, Error> {
        if !sv {
            return self.state_load(s, s, id, q);
        }
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let need = snap_need(id, self.slots);
        if need > 0 && !self.snap_room(need) {
            return Ok(false);
        }
        let ok = self.runner.copy_state(s, id, true)?;
        self.queue_op(ok && q, StateOp::Save(s, id));
        Ok(ok)
    }

    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    pub fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.state_copy(slot, snap, save, true)
    }

    /// Whether `n` more host state snapshots fit above the floor.
    pub fn snap_room(&self, n: usize) -> bool {
        let snap = stage_bytes(self.kept_source()) as u64;
        // Ranks judge memory apart and could diverge: no floor there.
        let ranked = self.control.as_ref().is_some_and(|c| c.ranks() > 1);
        if snap == 0 || ranked || self.device.ranks() > 1 {
            return true;
        }
        // Host-wide available memory, device buffers too on unified memory.
        let [total, free] = sizer::host();
        let quarter = || (8 << 30).min(total / 4) as usize >> 20;
        let floor = KvKnobs::at(&self.device.knobs, self.target(0)).snap_floor_mib(quarter);
        let need = (floor as u64).saturating_mul(1 << 20);
        total == 0 || free >= need.saturating_add((n as u64).saturating_mul(snap))
    }

    pub(crate) fn state_load(&mut self, d: u32, s: u32, id: u32, q: bool) -> Result<bool, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || d as usize >= self.slots || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let ok = self.runner.restore_state(d, s, id)?;
        self.queue_op(ok && q, StateOp::Restore(d, s, id));
        Ok(ok)
    }

    /// Restores `src`'s `snap` recurrent kept state into `dst`.
    pub fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        self.state_load(dst, src, snap, true)
    }

    pub(crate) fn clear_state_at(&mut self, slot: u32, keep: &[u32], queue: bool) {
        if self.pending_state_ops.is_some() && (slot as usize) < self.slots {
            self.runner.clear_state_snaps(slot, keep);
            self.queue_op(queue, StateOp::Clear(slot, keep.to_vec()));
        }
    }

    /// Drops `slot`'s host-backed landmark snapshots but `keep`.
    pub fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        self.clear_state_at(slot, keep, true);
    }

    pub(crate) fn seed_ple_at(&mut self, slot: u32, prefix: &[u32], queue: bool) {
        if self.pending_state_ops.is_some()
            && (slot as usize) < self.slots
            && let Some(p) = &mut self.ple
        {
            p.seed(slot, prefix);
            self.queue_op(queue, StateOp::SeedPle(slot, prefix.to_vec()));
        }
    }

    /// Seeds `slot`'s PLE token history with an adopted `prefix`.
    pub fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        self.seed_ple_at(slot, prefix, true);
    }

    pub(crate) fn require_synced(&self) -> Result<(), Error> {
        let ok = self.pending_state_ops.as_ref().is_some_and(Vec::is_empty);
        ok.then_some(()).ok_or(Error::Wire)
    }
    pub(crate) fn check_state_ops(&mut self, ops: &[StateOp]) -> Result<(), Error> {
        use tessera_run::run::STATE_SNAPS as N;
        let snap = ops
            .iter()
            .any(|o| matches!(o, StateOp::Save(..) | StateOp::Restore(..)));
        if snap && state_ops_fit::<N>(ops, self.slots, None) {
            self.ensure_kept_plan()?;
        }
        let check = |d, s, id| self.runner.has_state_snap(d, s, id);
        let has = (snap && stage_bytes(self.runner.plan()) > 0)
            .then_some(&check as &dyn Fn(u32, u32, u32) -> bool);
        let in_ctx = ops.iter().all(|o| match o {
            StateOp::HintPle(_, p, t) => (*p as usize)
                .checked_add(t.len())
                .is_some_and(|e| e <= self.context),
            _ => true,
        });
        (in_ctx && state_ops_fit::<N>(ops, self.slots, has))
            .then_some(())
            .ok_or(Error::RowPlace)
    }
    pub(crate) fn replay_state_ops(&mut self, ops: &[StateOp]) -> Result<(), Error> {
        self.check_state_ops(ops)?;
        for op in ops {
            let ok = match op {
                StateOp::Save(s, id) => self.runner.copy_state(*s, *id, true)?,
                StateOp::Restore(d, s, id) => self.runner.restore_state(*d, *s, *id)?,
                StateOp::Clear(s, k) => (self.runner.clear_state_snaps(*s, k), true).1,
                StateOp::SeedPle(s, p) => (self.seed_ple_at(*s, p, false), true).1,
                StateOp::HintPle(s, p0, toks) => {
                    let rows = toks
                        .iter()
                        .enumerate()
                        .map(|(i, &token)| Row {
                            slot: *s,
                            token,
                            position: *p0 + i as u32,
                        })
                        .collect();
                    self.hint_next_ple_at(rows, false);
                    true
                }
            };
            ok.then_some(()).ok_or(Error::RowPlace)?;
        }
        Ok(())
    }
}

/// Decodes first, then prompts contiguously within the budget.
pub struct Fair;

impl Policy for Fair {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let mut rows: Vec<Row> = seqs
            .iter()
            .filter(|s| !s.prefilling())
            .filter_map(|s| s.row(0))
            .collect();
        for s in seqs.iter().filter(|s| s.prefilling()) {
            let room = budget.saturating_sub(rows.len());
            if room == 0 {
                break;
            }
            for i in 0..room.min(s.pending()) {
                if let Some(row) = s.row(i) {
                    rows.push(row);
                }
            }
        }
        rows
    }
}

/// Feeds answers alone for `batch:decode_steps` steps after mixed ones.
pub struct Hold {
    inner: Box<dyn Policy>,
    /// Held steps by the count of decoding answers.
    steps: Box<dyn Fn(usize) -> usize>,
    /// Answer-only steps left.
    held: usize,
}

impl Hold {
    pub fn new(inner: Box<dyn Policy>, steps: Box<dyn Fn(usize) -> usize>) -> Self {
        Self {
            inner,
            steps,
            held: 0,
        }
    }

    /// Ends the hold unless an answer row can feed.
    pub(crate) fn release(&mut self, feeds: bool) {
        if !feeds {
            self.held = 0;
        }
    }

    /// Whether a step with these rows offers answers alone.
    pub(crate) fn holds(&self, bulk: bool, answers: bool) -> bool {
        self.held > 0 && bulk && answers
    }

    /// Counts a launch of `bulk` prompt and `answers` answer owners.
    pub(crate) fn launched(&mut self, bulk: usize, answers: usize, decoding: usize) {
        self.held = match (bulk, answers) {
            (_, 0) => 0,
            (0, _) => self.held.saturating_sub(1),
            _ => (self.steps)(decoding),
        };
    }
}

impl Policy for Hold {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let ready = |s: &&Seq| !s.bulk() && s.pending() > 0;
        if self.holds(seqs.iter().any(|s| s.bulk()), seqs.iter().any(ready)) {
            let offered: Vec<&Seq> = seqs.iter().copied().filter(ready).collect();
            let rows = self.inner.pick(&offered, budget);
            if !rows.is_empty() {
                return rows;
            }
        }
        self.inner.pick(seqs, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        let feeds = |s: &Seq| !s.bulk() && s.pending() > 0 && s.fed + s.pending() <= context;
        self.release(seqs.iter().any(feeds));
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        let bulk = owners.iter().filter(|&&at| seqs[at].bulk()).count();
        self.launched(bulk, owners.len() - bulk, decoding(seqs));
        self.inner.fed(seqs, owners);
    }
}

/// Offers prompts by virtual finish: rows left minus rows waited.
pub struct Order {
    inner: Box<dyn Policy>,
    /// Whether to sort, by the count of decoding answers.
    on: Box<dyn Fn(usize) -> bool>,
    /// That choice for this step, made at its first pick.
    now: Option<bool>,
}

impl Order {
    pub fn new(inner: Box<dyn Policy>, on: Box<dyn Fn(usize) -> bool>) -> Self {
        Self {
            inner,
            on,
            now: None,
        }
    }
}

impl Policy for Order {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let decoding = || seqs.iter().filter(|s| !s.prefilling() && s.pending() > 0);
        // Even a held first pick fixes the step's choice.
        let on = *self
            .now
            .get_or_insert_with(|| (self.on)(decoding().count()));
        let two = seqs.iter().filter(|s| s.bulk()).nth(1).is_some();
        if !on || !two || decoding().count() >= budget {
            return self.inner.pick(seqs, budget);
        }
        // Prompts trade places by finish, others keep theirs.
        let mut bulk: Vec<&Seq> = seqs.iter().copied().filter(|s| s.bulk()).collect();
        let left = |s: &&Seq| s.refeed.saturating_sub(s.fed) as i128;
        bulk.sort_unstable_by_key(|s| (left(s) - i128::from(s.waited), s.slot));
        let mut next = bulk.into_iter();
        let mut offered = Vec::with_capacity(seqs.len());
        for &s in seqs {
            offered.push(match s.bulk() {
                true => next.next().expect("a prompt for each place"),
                false => s,
            });
        }
        self.inner.pick(&offered, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        self.now = None;
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        self.inner.fed(seqs, owners);
    }
}

impl Seq {
    /// Whether several prompt or replayed history rows wait.
    fn bulk(&self) -> bool {
        self.refeed.saturating_sub(self.fed) > 1
    }
}

impl Batch<'_> {
    /// Feeds each admitted read's rows, then sends its scores.
    pub(super) fn read(&mut self) -> Result<bool, Error> {
        let ran = !self.reading.is_empty();
        let (budget, _) = self.rows();
        'reads: while let Some(mut seq) = self.reading.pop() {
            let mut scores = Vec::with_capacity(seq.request.reads.len());
            while seq.pending() > 0 {
                if seq.request.is_cancelled() {
                    self.retire(seq)?;
                    continue 'reads;
                }
                let need = seq.pending();
                let scored = seq.request.reads.len() > scores.len();
                let n = self
                    .fold_scored(budget, 0, need, scored)
                    .unwrap_or(need.min(budget));
                let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
                let (mut picks, mut ids) = (Vec::new(), Vec::new());
                for r in &seq.request.reads[scores.len()..] {
                    let at = r.row as usize - seq.fed;
                    if at >= n {
                        break;
                    }
                    picks.push(at as u32);
                    ids.push(r.ids.clone());
                }
                let step = self.page(&rows).and_then(|()| match picks.is_empty() {
                    true => self.engine.fill(&rows).map(|()| Vec::new()),
                    false => self.engine.scores(&rows, &picks, &ids),
                });
                match step {
                    Ok(got) => scores.extend(got),
                    Err(e) => {
                        if let Some(ev) = Event::over_budget(&e, true) {
                            (seq.sink)(ev);
                            self.retire_failed(seq)?;
                            continue 'reads;
                        }
                        return Err(e);
                    }
                }
                seq.history.extend(seq.pending.drain(..n));
                seq.fed += n;
                self.age(n);
            }
            (seq.sink)(Event::Scores(scores));
            (seq.sink)(Event::Done(Reason::Stop));
            self.retire(seq)?;
        }
        Ok(ran)
    }

    /// Runs one bounded prompt-logprobs chunk for an active prompt.
    pub(super) fn score_prompt(&mut self) -> Result<bool, Error> {
        let Some(at) = self.active.iter().position(Seq::scoring_prompt) else {
            return Ok(false);
        };
        let (budget, _) = self.rows();
        let vocab = self.engine.vocab.ok_or(Error::Scores)?;
        let cap = prompt_lp_chunk(vocab, budget, self.prompt_lp_mib());
        let top_n = self.active[at].request.prompt_logprobs.unwrap_or(0);
        let seq = &self.active[at];
        let need = seq.prompt_len - seq.fed;
        let n = need.min(cap).min(seq.pending());
        let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
        match self.page(&rows) {
            Ok(()) => {}
            Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => return Ok(true),
            Err(e) => return self.fail_over_budget(&rows, e),
        }
        let n = rows.len();
        let s = &self.active[at];
        let (fed0, sent0) = (s.fed, s.prompt_lp_sent);
        let plan = PromptLpPlan::of(fed0, n, s.prompt_len, s.request.max_tokens, sent0);
        if plan.pick_n == 0 || (plan.is_last && !plan.need_gen && plan.scored() == 0) {
            let mut seq = self.active.swap_remove(at);
            (seq.sink)(Event::Done(Reason::Length));
            self.retire(seq)?;
            return Ok(true);
        }
        let picks = plan.picks();
        if picks.is_empty() {
            if let Err(e) = self.engine.fill(&rows) {
                return self.fail_over_budget(&rows, e);
            }
            self.launched(&[(at, false)], n);
            self.active[at].advance(n, SampleTarget::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let (mut logits, vocab) = match self.engine.logits_for(&rows, &picks) {
            Ok(out) => out,
            Err(e) => return self.fail_over_budget(&rows, e),
        };
        self.launched(&[(at, plan.is_last)], n);
        let mut emit_ok = true;
        let scored_n = plan.scored();
        if scored_n > 0 {
            let mut targets = Vec::with_capacity(scored_n);
            for i in plan.skip..plan.score_n {
                targets.push(self.active[at].pending[i + 1]);
            }
            let slice = &logits[..scored_n * vocab];
            let scored: Vec<TokenLogprob> = TokenLogprob::score_rows(&targets, slice, vocab, top_n)
                .into_iter()
                .flatten()
                .collect();
            emit_ok = (self.active[at].sink)(Event::PromptLogprobs(scored));
            self.active[at].prompt_lp_sent = sent0.max(fed0 + plan.score_n);
        }
        if !emit_ok || (plan.is_last && !plan.need_gen) {
            let mut seq = self.active.swap_remove(at);
            seq.history.extend(seq.pending.drain(..n));
            seq.fed += n;
            let reason = if emit_ok {
                Reason::Length
            } else {
                Reason::Stop
            };
            (seq.sink)(Event::Done(reason));
            self.retire(seq)?;
            return Ok(true);
        }
        if !plan.is_last {
            self.active[at].advance(n, SampleTarget::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let allowed = self.allowed(&[(at, true)]);
        let seq = &mut self.active[at];
        let row = &mut logits[scored_n * vocab..(scored_n + 1) * vocab];
        let mask = allowed.as_ref().map(|a| &a[0]);
        let w = seq.sampler.weights(row, mask, &seq.edits);
        let u = seq.sampler.unit();
        let lp = seq
            .request
            .logprobs
            .map(|k| TokenLogprob::drawn(&w, u, row, k));
        let mut picked = Picked::Drawn(vec![w], vec![u], vec![lp]);
        let gen_lp = picked.take_lp(0);
        if let Some(reason) = seq.advance(n, picked.target(0), gen_lp) {
            (seq.sink)(Event::Done(reason));
            self.save_points(at, false)?;
            self.finish(at)?;
        } else {
            self.save_points(at, true)?;
        }
        Ok(true)
    }
}

/// Launch row buckets for `device` up to `cap` rows.
pub(crate) fn buckets(device: &Device, cap: usize) -> Buckets {
    let chip = &device.platform.arch;
    let k = BatchKnobs::at(&device.knobs, Target { rows: 0, chip });
    let fine = device.ranks() <= 1 && k.fine_rows() == 1;
    Buckets {
        ranks: bucket_ranks(device),
        cap,
        fine,
    }
}
