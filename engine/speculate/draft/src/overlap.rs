//! Side-stream context KV overlap for solo DFlash speculative decoding.

use crate::launch::{agree_draft_prep, agree_runner_prep, pack_tap_jobs_at};
use crate::speculate::{D2dCopy, DraftCore, Drafter, TapJob, VARY};
use tessera_engine_hooks::{Error, Hooks, TapsIn, context_bucket};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_run::Error as RunError;
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_speculate_core::dfly::fill_d2d;

/// Launches between unified-memory pressure checks.
pub(crate) const PRESSURE_CHECK_STEPS: u32 = 64;

impl DraftCore {
    /// Checks unified host memory periodically and evicts caches across ranks.
    pub(crate) fn maybe_trim_pressure(&mut self) -> Result<(), Error> {
        self.pressure_steps = self.pressure_steps.wrapping_add(1);
        if !self.pressure_steps.is_multiple_of(PRESSURE_CHECK_STEPS) {
            return Ok(());
        }
        match self
            .runner
            .check_memory_pressure(self.plans.len(), self.plans.total_steps())?
        {
            tessera_run::CacheTrim::None => {}
            tessera_run::CacheTrim::Partial => {
                if self.plans.trim_to(
                    tessera_run::PRESSURE_KEEP_PLANS,
                    tessera_run::PRESSURE_KEEP_STEPS,
                ) > 0
                {
                    tessera_run::trim_heap();
                }
            }
            tessera_run::CacheTrim::Full => {
                self.plans.clear();
                tessera_run::trim_heap();
            }
        }
        Ok(())
    }
}

/// Prepared Entry-2 (`ctx_pre`) launch awaiting target's tap-ready event.
#[derive(Clone, Copy)]
pub(crate) struct OverlapPrep {
    tap_slot: Slot,
    n_steps: usize,
    n_rows: usize,
}

/// Async side-lane state for one `Drafter`.
#[derive(Default)]
pub(crate) struct OverlapState {
    prep: Option<OverlapPrep>,
    launched: bool,
    pending_done: bool,
}

impl Drafter {
    /// Retained no-op hook for overlap sum grid ownership.
    pub fn set_dedicated_sum(&mut self, _dedicated: bool) {}

    /// Whether this drafter graph includes the Entry-2 `ctx_pre` pass.
    pub fn has_ctx_pre(&self) -> bool {
        self.core.graph.entries.len() >= 3
    }

    /// Whether this drafter can overlap `ctx_pre` on a side lane.
    pub fn supports_overlap(&self) -> bool {
        self.has_ctx_pre()
            && self.core.runner.supports_overlap()
            && self.comm.is_none()
            && self.core.runner.plan().ranks <= 1
            && !self.ttt.active()
            && !self.beam.enabled()
    }

    /// Waits on lane 0 for any in-flight overlapped `ctx_pre` work.
    pub fn drain_overlap(&mut self) -> Result<(), Error> {
        self.overlap.prep = None;
        self.overlap.launched = false;
        if self.overlap.pending_done {
            self.overlap.pending_done = false;
            self.core.runner.wait_lane(0, OVERLAP_EV_DONE)?;
        }
        Ok(())
    }

    /// Returns whether the last armed overlap launched.
    pub fn take_overlap_launched(&mut self) -> bool {
        self.overlap.prep = None;
        std::mem::take(&mut self.overlap.launched)
    }

    /// Maximum verify rows accepted by overlapped Entry-2 `ctx_pre`.
    pub fn overlap_rows(&self) -> usize {
        self.block.max(self.draft_k + 1)
    }

    pub(crate) fn ctx_pre_sizes(&self, end: usize) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_rows(self.overlap_rows(), end)
    }

    pub(crate) fn ctx_pre_sizes_at(
        &self,
        rows: usize,
        ctx_bucket: u64,
    ) -> Vec<(tessera_graph::DimName, u64)> {
        let c = &self.core;
        let mut s = vec![
            (Seqs, c.slots as u64),
            (Rows, rows as u64),
            (Context, ctx_bucket),
            (Segments, 1),
        ];
        if c.graph.dims.iter().any(|d| d.name == Picks) {
            s.push((Picks, 1));
        }
        s
    }

    pub(crate) fn ctx_pre_sizes_rows(
        &self,
        rows: usize,
        end: usize,
    ) -> Vec<(tessera_graph::DimName, u64)> {
        self.ctx_pre_sizes_at(rows, context_bucket(end, self.core.context))
    }

    /// Collects Entry-2 (`ctx_pre`) warm items across prefill & deep-context buckets.
    pub(crate) fn push_ctx_pre_items(
        &self,
        buckets: &[usize],
        items: &mut Vec<crate::warm::WarmItem>,
    ) {
        if !self.has_ctx_pre() || self.ttt.active() {
            return;
        }
        let top = buckets.first().copied().unwrap_or(self.block);
        for &filled in buckets {
            let deep = filled == self.block || (filled == top && filled >= 1024);
            for c in crate::warm::warm_contexts(
                filled.saturating_add(self.block),
                self.core.context,
                deep,
            ) {
                items.push((2, Wants::NONE, self.ctx_pre_sizes_at(filled, c)));
            }
        }
    }

    /// Ingests intermediate prefill taps via Entry-2 when available.
    pub fn ingest_prefill_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        self.ingest_prefill_taps_with(None, slot, anchor, start, ctx_pos, taps)
    }

    /// Ingests intermediate prefill taps, voting on prep when ranked.
    pub fn ingest_prefill_taps_synced(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        self.ingest_prefill_taps_with(Some(target), slot, anchor, start, ctx_pos, taps)
    }

    fn ingest_prefill_taps_with(
        &mut self,
        mut target: Option<&mut dyn Hooks>,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
    ) -> Result<(), Error> {
        if !self.has_ctx_pre() || self.ttt.active() {
            let wants = self.draft_wants();
            let job = TapJob {
                slot,
                anchor,
                start,
                ctx_pos,
                taps,
                gumbel: None,
            };
            let packed = self.pack_taps_batch(&[job], wants);
            let packed = agree_draft_prep(&mut target, &mut *self.core.runner, packed)?;
            if let Some(t) = target.filter(|t| t.rank().is_some()) {
                let mut sync = |c| t.sync_min(c);
                self.exec_taps_batch(packed, Some(&mut sync))?;
            } else {
                self.exec_taps_batch(packed, None)?;
            }
            return Ok(());
        }
        let prep = (|| -> Result<_, Error> {
            self.drain_overlap()?;
            let n_new = start.checked_sub(ctx_pos).ok_or(Error::RowPlace)?;
            if n_new == 0 {
                return Err(Error::Rows);
            }
            if slot as usize >= self.core.slots || start + self.block > self.core.context {
                return Err(Error::RowPlace);
            }
            let max_rows = self.core.context.max(self.core.slots * self.block);
            if n_new > max_rows {
                return Err(Error::RowPlace);
            }
            let filled = Self::tap_bucket(self.block, n_new, max_rows);
            let job = TapJob {
                slot,
                anchor,
                start,
                ctx_pos,
                taps,
                gumbel: None,
            };
            let (tap_tensor, d2d) = pack_tap_jobs_at(&[job], filled, self.tap_width(), 0)?;
            let mut kv_pos: Vec<u32> = (ctx_pos..start).map(|p| p as u32).collect();
            kv_pos.resize(filled, (start - 1) as u32);
            let kv_slots = vec![slot; filled];
            let feeds = [
                tap_tensor,
                Some(Tensor::u32(vec![filled], kv_pos)),
                Some(Tensor::u32(vec![filled], kv_slots)),
            ];
            let sizes = self.ctx_pre_sizes_rows(filled, start + self.block);
            Ok((feeds, d2d, sizes, n_new))
        })();
        let (feeds, d2d, sizes, n_new) =
            agree_draft_prep(&mut target, &mut *self.core.runner, prep)?;
        if let Some(t) = target.filter(|t| t.rank().is_some()) {
            let mut sync = |c| t.sync_min(c);
            self.core.exec_entry_with(
                Some(&mut sync),
                2,
                &feeds,
                &d2d,
                &sizes,
                Wants::NONE,
                true,
            )?;
        } else {
            self.core
                .exec_entry_with(None, 2, &feeds, &d2d, &sizes, Wants::NONE, true)?;
        }
        self.last_entry = 2;
        self.last_wants = Wants::NONE;
        self.tap_rows += n_new as u64;
        self.max_tap_end = self.max_tap_end.max(start);
        Ok(())
    }

    /// Collects overlap warm items across deep contexts and wants.
    pub(crate) fn push_overlap_warm_items(
        &self,
        wants_list: &[Wants],
        items: &mut Vec<crate::warm::WarmItem>,
    ) {
        let cap = self.overlap_rows();
        if !self.supports_overlap() || cap > self.core.context {
            return;
        }
        let end = cap.saturating_add(self.block).min(self.core.context);
        let contexts = crate::warm::warm_contexts(end, self.core.context, true);
        for &ctx in &contexts {
            items.push((2, Wants::NONE, self.ctx_pre_sizes_at(cap, ctx)));
            for &wants in wants_list {
                let q_sizes = vec![
                    (Seqs, self.core.slots as u64),
                    (Context, ctx),
                    (Segments, 1),
                    (Picks, 1),
                ];
                items.push((1, wants, q_sizes));
            }
        }
    }

    /// Prepares Entry-2 (`ctx_pre`) inputs before target verify launches.
    pub fn prepare_ctx_pre(
        &mut self,
        slot: u32,
        d_start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        let cap = self.overlap_rows();
        if !self.supports_overlap()
            || n_rows == 0
            || n_rows > cap
            || slot as usize >= self.core.slots
            || d_start + cap > self.core.context
        {
            return Ok(false);
        }
        self.drain_overlap()?;
        let end = d_start + cap;
        self.core.ensure_solo_pool(end)?;
        let sizes = self.ctx_pre_sizes(end);
        let (plan, bound) = self.core.plans.wanting_shared(
            &self.core.graph,
            2,
            Wants::NONE,
            &sizes,
            &VARY,
            &self.core.device,
        )?;
        let (inputs, n_steps, table) = (plan.inputs.clone(), plan.steps.len(), plan.table);
        match self.core.runner.replan_shared(plan) {
            Ok(()) => {}
            Err(RunError::OverBudget { .. }) => return Ok(false),
            Err(e) => return Err(e.into()),
        }
        if let (Some(table), Some(lanes)) = (table, self.core.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.core
                    .runner
                    .held_mut()
                    .upload_at(table, offset, &bytes)?;
            }
        }
        self.core.runner.bind_all(&bound);
        if inputs.len() != 3 {
            return Err(RunError::InputCount.into());
        }
        let mut kv_pos = Vec::with_capacity(cap);
        kv_pos.extend((d_start..d_start + n_rows).map(|p| p as u32));
        kv_pos.resize(cap, (d_start + n_rows - 1) as u32);
        let kv_slots = vec![slot; cap];
        self.core
            .runner
            .write(inputs[1], Tensor::u32(vec![cap], kv_pos).view())?;
        self.core
            .runner
            .write(inputs[2], Tensor::u32(vec![cap], kv_slots).view())?;
        self.overlap.prep = Some(OverlapPrep {
            tap_slot: inputs[0],
            n_steps,
            n_rows,
        });
        Ok(true)
    }

    /// Queues the prepared `ctx_pre` pass on `OVERLAP_LANE`.
    pub fn queue_ctx_pre(&mut self, tap_addr: u64) -> Result<(), Error> {
        let Some(prep) = self.overlap.prep.take() else {
            return Ok(());
        };
        let cap = self.overlap_rows();
        let plain4 = prep.tap_slot.form.block() == 1 && prep.tap_slot.form.bytes(1) == 4;
        if !plain4 || cap * self.tap_width() > prep.tap_slot.len {
            return Err(RunError::InputShape(0).into());
        }
        let copy = D2dCopy {
            input: 0,
            src: tap_addr,
            dst_row: 0,
            rows: prep.n_rows,
            pad_to: cap,
            width: self.tap_width(),
        };
        self.core.runner.set_lane(OVERLAP_LANE);
        let res = (|| -> Result<(), Error> {
            self.core.runner.wait_lane(OVERLAP_LANE, OVERLAP_EV_TAPS)?;
            fill_d2d(&mut *self.core.runner, prep.tap_slot, copy)?;
            self.core.runner.queue(0..prep.n_steps)?;
            self.core
                .runner
                .record_lane(OVERLAP_LANE, OVERLAP_EV_DONE)?;
            Ok(())
        })();
        self.core.runner.set_lane(0);
        res?;
        self.overlap.launched = true;
        self.overlap.pending_done = true;
        Ok(())
    }

    /// Runs Entry 1 after context KV is cached.
    pub fn run_cached_query(
        &mut self,
        slot: u32,
        anchor: u32,
        d_start: usize,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let prep = (|| -> Result<_, Error> {
            if slot as usize >= self.core.slots || d_start + self.block > self.core.context {
                return Err(Error::RowPlace);
            }
            let mut block_tokens = Vec::with_capacity(self.block);
            block_tokens.push(anchor);
            block_tokens.extend(std::iter::repeat_n(self.mask_token, self.block - 1));
            let end_p = (d_start + self.block - 1) as u32;
            let block_pos: Vec<u32> = (d_start..d_start + self.block).map(|p| p as u32).collect();
            let block_slots = vec![slot; self.block];
            let attend_pos: Vec<u32> = if self.causal {
                block_pos.clone()
            } else {
                vec![end_p; self.block]
            };
            let ple = self
                .ple
                .fill(self.comm.as_mut(), &block_tokens, self.block)?;
            self.drain_overlap()?;
            let anchors = self.d2t.anchors(std::iter::once(anchor))?;
            let mut feeds = Vec::with_capacity(8);
            feeds.extend([
                Some(Tensor::u32(vec![self.block], block_tokens)),
                Some(Tensor::u32(vec![self.block], block_pos.clone())),
                Some(Tensor::u32(vec![self.block], block_slots.clone())),
                Some(Tensor::u32(vec![self.block], attend_pos)),
                Some(Tensor::u32(vec![self.block], block_pos)),
                Some(Tensor::u32(vec![self.block], block_slots)),
            ]);
            if let Some(p) = ple {
                feeds.push(Some(p));
            }
            if let Some(a) = anchors {
                feeds.push(Some(a));
            }
            let sizes = [
                (Seqs, self.core.slots as u64),
                (
                    Context,
                    context_bucket(d_start + self.block, self.core.context),
                ),
                (Segments, 1),
                (Picks, 1),
            ];
            Ok((feeds, sizes))
        })();
        let (feeds, sizes) = agree_runner_prep(&mut *self.core.runner, prep)?;
        let slots = self
            .core
            .exec_entry_with(None, 1, &feeds, &[], &sizes, wants, true)?;
        self.last_entry = 1;
        self.last_wants = wants;
        Ok(slots)
    }

    pub fn run_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
            gumbel: None,
        };
        self.run_taps_batch(&[job], wants)
    }

    pub fn run_taps_batch(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let packed = self.pack_taps_batch(jobs, wants);
        let packed = agree_runner_prep(&mut *self.core.runner, packed)?;
        self.exec_taps_batch(packed, None)
    }
}
