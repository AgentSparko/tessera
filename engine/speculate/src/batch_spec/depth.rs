//! Load-aware MTP draft depth for batched rounds.

use super::mode::Mode;
use super::{BatchMtp, DraftJob, SpecLen};
use crate::spec_len::SpecStats;
use std::time::Instant;
use tessera_speculate_core::spec_len::{ProbeHold, StepTiming, batch_cap, is_single_timing_tag};

/// A round's start, paused count, and target cold-event count.
pub(crate) type Mark = (Instant, usize, u64);

impl BatchMtp<'_> {
    pub(crate) fn batch_cap(&self, streams: usize) -> usize {
        batch_cap(self.draft.batch_depth, streams)
    }

    /// Hash of anchors, drafts, and accept counts so far.
    pub fn digest(&self) -> u32 {
        self.core.hash
    }

    /// Sets spare KV rows kept before admitting another request.
    pub fn with_admit_headroom(mut self, rows: usize) -> Self {
        self.core.set_headroom(rows);
        self
    }

    /// Whether the policy picks depths and keeps unused position rates.
    pub(crate) fn load_on(&self) -> bool {
        self.draft.load.as_ref().is_some_and(|l| l.on())
    }

    /// Marks the start of a verify round.
    pub(crate) fn mark(&self) -> Mark {
        let paused = self.draft.paused_active.len() + self.draft.paused_prefill.len();
        (
            Instant::now(),
            paused,
            self.core.target.runner().cold_events(),
        )
    }

    /// Per-slot draft caps for `jobs`, bounded by each slot's room.
    pub(crate) fn depths_for(&mut self, jobs: &[DraftJob]) -> (Vec<usize>, ProbeHold) {
        let avails: Vec<usize> = jobs.iter().map(|j| j.avail).collect();
        if jobs.len() == 1 && self.cfg.spec_len.is_adaptive() {
            return (avails, ProbeHold::None);
        }
        let Some(load) = &mut self.draft.load else {
            return (avails, ProbeHold::None);
        };
        let slots: Vec<u32> = jobs.iter().map(|j| j.slot).collect();
        let specs: Vec<&SpecLen> = jobs
            .iter()
            .map(|j| &self.active[j.active_idx].spec)
            .collect();
        load.pick_hetero(&slots, &specs, &avails, self.draft.drafter.has_head())
    }

    /// Times split verify and draft phases for rank broadcast.
    pub(crate) fn time_split_round(
        &mut self,
        (_, paused, _): Mark,
        (verify_ms, verify_rows, streams, peek, verify_cold): (f64, usize, usize, bool, bool),
        depths: &[usize],
        kept_any: bool,
        draft_ms: Option<f64>,
    ) {
        let next_peek = self.exact() || (self.core.target.stateful() && kept_any);
        let clean = draft_ms.filter(|_| !self.core.target.stateful() || peek == next_peek);
        if streams == 1 && self.cfg.spec_len.is_adaptive() {
            if self.mark().1 == paused && crate::is_lead(&*self.core.target) {
                let steps = depths.first().copied().unwrap_or(0);
                let norm = clean.map_or(0.0, |dms| self.cfg.spec_len.norm_draft_ms(steps, dms));
                self.cfg.pending_timing = if !verify_cold {
                    Some(StepTiming::pack_single(
                        steps > 0 && clean.is_some(),
                        verify_rows,
                        0,
                        1,
                        verify_ms,
                        norm,
                    ))
                } else if steps > 0 && clean.is_some() {
                    StepTiming::pack_draft(norm)
                } else {
                    None
                };
            }
            return;
        }
        if self.mark().1 == paused
            && streams > 0
            && !verify_cold
            && let Some(load) = self.draft.load.as_mut().filter(|l| l.on())
        {
            load.time_split(streams, verify_rows, verify_ms, depths, clean);
        }
    }

    /// Runs batched MTP drafting for `jobs`, returning ms and depths.
    pub(crate) fn draft_surviving(
        &mut self,
        jobs: &[DraftJob],
        raw_taps: &mut tessera_engine_hooks::TapsBuf,
        rows_len: usize,
        survivors: usize,
        depths: &[usize],
        hold: ProbeHold,
    ) -> Result<(f64, Vec<usize>, bool), tessera_engine_hooks::Error> {
        if self.draft.dual.is_some() && self.draft.mode.tail(survivors + self.prefilling.len()) {
            let read = self.read_dual_d_taps(raw_taps, rows_len);
            let d_all = tessera_speculate_core::follow::sync_adopt(self.core.target, read)?;
            let peer = self.draft.peer();
            for job in jobs {
                let seq = &mut self.active[job.active_idx];
                peer.push_rows(
                    &mut seq.d.d_tail,
                    &d_all,
                    job.tap_row_off,
                    job.committed.len(),
                );
            }
        }
        let d0 = Instant::now();
        let cap = self.draft.drafter.context();
        let (mut executed, mut kept) = (
            Vec::with_capacity(jobs.len()),
            Vec::with_capacity(jobs.len()),
        );
        for r in tessera_speculate_core::guided::chunk_ranges(
            jobs.iter().map(|j| j.committed.len()),
            cap,
        ) {
            let chunk = self.apply_batch_mtp(
                &jobs[r.clone()],
                raw_taps,
                &depths[r],
                hold,
                (false, survivors),
                |j| (j.active_idx, j.job()),
            );
            let (ex, kp) = tessera_speculate_core::follow::sync_adopt(self.core.target, chunk)?;
            executed.extend(ex);
            kept.extend(kp);
        }
        let dms = d0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_draft_ms(dms);
        }
        if let Some(load) = self.draft.load.as_mut().filter(|l| l.on()) {
            let slots: Vec<u32> = jobs.iter().map(|j| j.slot).collect();
            load.record_kept(&slots, &kept);
        }
        Ok((dms, executed, kept.iter().any(|&d| d > 0)))
    }

    /// The round time rank 0 sends, DFlash first.
    pub(crate) fn take_round_ms(&mut self) -> Option<(u32, f64)> {
        let dual = (self.draft.dual.as_mut()).and_then(|p| p.pending_timing.take());
        dual.or_else(|| self.cfg.pending_timing.take())
            .or_else(|| self.draft.load.as_mut()?.take())
    }

    /// Adds a sent round time to DFlash or depth costs.
    pub(crate) fn fold_round_ms(&mut self, timing: Option<(u32, f64)>) {
        if let (Some(peer), Some((rows, ms))) = (self.draft.dual.as_mut(), timing) {
            peer.adaptive.observe_step(rows as usize, ms);
        }
        if let Some((tag, ms)) = timing
            && self.draft.dual.is_none()
            && self.cfg.spec_len.is_adaptive()
            && (is_single_timing_tag(tag) || StepTiming::is_draft_tag(tag))
        {
            let (changed, _) = self.draft.single_timing.apply_tagged(tag, ms);
            if changed {
                self.cfg.spec_len.sync_timing(&self.draft.single_timing);
                for item in &mut self.active {
                    item.spec.sync_timing(&self.draft.single_timing);
                }
            }
            return;
        }
        if let (Some(load), Some(sent)) = (self.draft.load.as_mut(), timing) {
            load.observe(sent);
        }
    }
}
