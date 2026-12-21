//! Multi-slot continuous-batching DFlash decoder.
use super::round::{
    At, Host, Launched, Packed, Prefill, Res, Round, RoundDraft, RoundEnd, Slot, SlotDraft,
};
use super::{
    DualCfg, admit_kept_queue, alloc_batch_drafts, dual_shrink_pool, dual_with_growth,
    finish_admit_grow, initial_dflash_base, run_dflash_chunks, run_prefill_taps, taps_slice,
};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore, Verified, notify_kept};
use crate::spec_len::{
    BatchSkip, CostModel, DraftAction, SkipEvent, SpecLen, SpecStats, StepTiming,
};
use crate::suffix::SuffixState;
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, GumbelKey, Hooks, Request, Row, SlotSnaps, TapsBuf, VerifyOut,
    VerifyRows,
};
use tessera_speculate_core::dflash_ttt::TttState;
use tessera_speculate_core::follow::{replay_admit_any, sync_adopt};
use tessera_speculate_core::guided::GuidedSeq;
use tessera_speculate_draft::Drafter;
use tessera_speculate_tree::{SpecTree, TreeConfig};
mod guided;
#[cfg(test)]
mod guided_test;
mod tree;
use guided::{DFlashTaps, spill_stages};
/// DFlash state of one prefilling prompt.
pub struct DFlashPre {
    d_base: usize,
    sampler: Option<Sampler>,
    guided: Option<GuidedSeq>,
    emitted: usize,
    cancelled: bool,
}
fn is_sampled_final(s: &Prefill<DFlashPre>) -> bool {
    (!s.request.fast_greedy() || s.d.guided.is_some()) && s.rem() == 1
}
/// DFlash state of one decoding answer.
pub struct DFlashSlot {
    last_lp: Option<Vec<f32>>,
    d_base: usize,
    skip: BatchSkip,
    peak_rows: usize,
    pending_tree: Option<SpecTree>,
}
type DFlashSeq = Slot<DFlashSlot>;
pub struct DFlashJob {
    active_idx: usize,
    slot: u32,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
    use_pending: bool,
    gumbel: Option<GumbelKey>,
}
/// DFlash drafter and its batch state.
pub struct DFlash<'a> {
    drafter: &'a mut Drafter,
    timing: StepTiming,
    draft_ctx: usize,
    block: usize,
    overlap: bool,
    overlapped: bool,
    chain_cfg: [usize; 3],
    snaps: SlotSnaps,
    slot_floor: Vec<usize>,
    tree: Option<TreeConfig>,
}
/// Multi-slot continuous-batching DFlash decoder.
pub type BatchDFlash<'a> = Round<'a, DFlash<'a>>;
impl<'a> Round<'a, DFlash<'a>> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self.cfg.tune_spec_len(&knob);
        self.draft.overlap = knob("spec", "dflash_overlap").unwrap_or(1) != 0;
        self.draft.chain_cfg = [
            knob("spec", "draft_chain").unwrap_or(1).clamp(1, 3),
            knob("spec", "chain_conf").unwrap_or(50).min(100),
            usize::from(knob("spec", "chain_refill").unwrap_or(0) != 0),
        ];
        self.draft.timing = *self.cfg.spec_len.timing();
        self.draft.tree = TreeConfig::from_knobs(&knob);
        self
    }
    /// Swaps live knobs in place without dropping batch state.
    pub fn apply_knobs(&mut self, knobs: &tessera_lower::Knobs, chunk: Option<usize>) {
        self.core.apply_knobs(knobs, chunk);
        let k = |name| self.core.target.knob("spec", name);
        self.draft.overlap = k("dflash_overlap").unwrap_or(1) != 0;
        self.draft.chain_cfg = [
            k("draft_chain").unwrap_or(1).clamp(1, 3),
            k("chain_conf").unwrap_or(50).min(100),
            usize::from(k("chain_refill").unwrap_or(0) != 0),
        ];
        let mut next = self
            .cfg
            .boot_spec
            .tuned(&|k, n| self.core.target.knob(k, n));
        next.sync_timing(&self.draft.timing);
        if next != self.cfg.spec_len {
            self.cfg.apply_spec_len(next);
            self.cfg.spec_sync = true;
        }
        self.draft.tree = TreeConfig::from_knobs(|k, n| self.core.target.knob(k, n));
    }
    fn save_prefill_snap(&mut self, slot: u32, end: usize, n: usize) -> Result<(), Error> {
        let res = self
            .draft
            .snaps
            .save(self.exact_reuse(), self.core.target, slot, (end, n));
        sync_adopt(self.core.target, res)
    }
    /// Whether a prompt chunk ending at `end` feeds the drafter.
    fn ingests(&self, s: &Prefill<DFlashPre>, end: usize) -> bool {
        !self.core.draft_off
            && s.request.max_tokens > 1
            && end > s.d.d_base
            && end - s.d.d_base + self.draft.block <= self.draft.draft_ctx
    }
    fn free_slot(&mut self, slot: u32, history: Vec<u32>, peak: usize) {
        self.draft.drafter.drop_stage(slot);
        self.draft.drafter.ttt.reset_slot(slot);
        let snaps = self.draft.snaps.take(slot);
        let exact = self.exact_reuse().then_some((snaps, 0, peak));
        self.core
            .retire(slot, if self.reuse { history } else { Vec::new() }, exact);
        if let Some(kept) = self.core.kept.as_mut() {
            kept.set_exact_floor(slot, self.draft.slot_floor[slot as usize]);
        }
    }
    fn trim_suffix_drafts(&mut self) -> bool {
        self.active
            .iter_mut()
            .fold(false, |t, s| t | s.seq.suffix.trim(&mut s.seq.drafts))
    }
    fn try_bypass(
        &mut self,
        idx: usize,
        (slim, fits): (usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (off, commit): (usize, usize),
    ) -> Result<bool, Error> {
        let it = &mut self.active[idx];
        let args = (&it.seq.history[..], it.seq.anchor, slim, fits);
        let span = (off, commit, self.cfg.tap_width);
        let byp = it.seq.suffix.try_batch_bypass(
            &mut it.d.skip,
            &it.spec,
            args,
            raw_taps,
            cached_host,
            self.draft.drafter.runner_mut(),
            self.core.target.runner(),
            span,
        )?;
        self.draft.drafter.note_stage(it.d.skip.take_stats());
        let hit = byp.is_some();
        if let Some(d) = byp {
            (it.seq.drafts, it.d.last_lp, it.d.pending_tree) = (d, None, None);
            self.draft.drafter.ttt.clear_cached([it.seq.slot]);
        }
        Ok(hit)
    }
    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        dual_with_growth(&mut self.core, &mut (), |core, _| match &mut core.kept {
            Some(kept) => core.target.grow_kept(kept, rows),
            None => Ok(()),
        })
    }
    fn activate_prefill(
        &mut self,
        mut act: ActiveSeq,
        seq_d_base: usize,
        (tap_start, tap_row_off, commit): (usize, usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let (n, block, draft_ctx) = (act.start, self.draft.block, self.draft.draft_ctx);
        self.save_prefill_snap(act.slot, n, n)?;
        let bcap = self
            .core
            .target
            .bounded_chunk_cap(act.slot)
            .unwrap_or(usize::MAX);
        let avail = act.room(self.core.max_ctx).min(bcap.saturating_sub(1));
        let mut d_base = seq_d_base.min(tap_start);
        if n - d_base + block > draft_ctx {
            d_base = tap_start;
        }
        let can_spec = bcap > 1
            && act
                .guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(self.core.target, !act.request.fast_greedy()));
        let active_idx = self.active.len();
        let (slot, anchor, gumbel) = (act.slot, act.anchor, act.sampler.gumbel_key(0));
        let drafter = &mut *self.draft.drafter;
        drafter.ttt.reset_slot(slot);
        let suf_cfg = self
            .core
            .suffix
            .when(act.guided.is_none() && act.request.min_tokens == 0);
        act.suffix = SuffixState::new(suf_cfg, &act.history);
        let mut rates = self.cfg.adaptive.new_slot();
        rates.scan(self.cfg.adaptive.tokens(), &[anchor]);
        let mut skip = BatchSkip::new(slot, tap_start - d_base, drafter.stage_cap());
        let fits = !self.core.draft_off && tap_start < n && n - d_base + block <= draft_ctx;
        if !can_spec {
            skip.state.step(SkipEvent::Hold);
            if fits && commit > 0 {
                let buf = skip.buffer_taps(
                    drafter.runner_mut(),
                    self.core.target.runner(),
                    raw_taps,
                    cached_host,
                    (tap_row_off, commit, self.cfg.tap_width),
                );
                sync_adopt(self.core.target, buf)?;
                drafter.note_stage(skip.take_stats());
            }
        }
        self.active.push(Slot {
            seq: act,
            spec: self.cfg.spec_len.fresh(),
            rates,
            d: DFlashSlot {
                last_lp: None,
                d_base,
                skip,
                peak_rows: n,
                pending_tree: None,
            },
        });
        if !can_spec {
            return Ok(None);
        }
        let fits_all = fits && avail > 0;
        let slim = self
            .core
            .suffix_room(&self.active[active_idx].seq, self.active.len());
        let byp = self.try_bypass(
            active_idx,
            (slim, fits_all),
            raw_taps,
            cached_host,
            (tap_row_off, commit),
        );
        match sync_adopt(self.core.target, byp) {
            Ok(true) => return Ok(None),
            Ok(false) => {}
            Err(e) => {
                self.active.pop();
                return Err(e);
            }
        }
        Ok(fits_all.then_some(DFlashJob {
            active_idx,
            slot,
            d_old: tap_start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off,
            commit,
            avail,
            use_pending: false,
            gumbel,
        }))
    }
    fn warm_ple(&mut self, finished: Option<&[bool]>) {
        if !self.core.target.has_ple() {
            return;
        }
        let mut rows = Vec::with_capacity(self.active.len() * 4);
        for (i, item) in self.active.iter().enumerate() {
            if finished.is_some_and(|f| f[i]) {
                continue;
            }
            let (slot, start, anchor) = (item.seq.slot, item.seq.start, item.seq.anchor);
            rows.push(Row {
                slot,
                position: start as u32,
                token: anchor,
            });
            let room = item.seq.room(self.core.max_ctx);
            for (k, &token) in item.seq.drafts.iter().take(room).enumerate() {
                rows.push(Row {
                    slot,
                    position: (start + 1 + k) as u32,
                    token,
                });
            }
        }
        if !rows.is_empty() {
            self.core.target.warm_ple(rows);
        }
    }
    fn run_draft_jobs(
        &mut self,
        jobs: Vec<DFlashJob>,
        raw_taps: &TapsBuf,
        mut cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<f64, Error> {
        self.draft.overlapped = false;
        if jobs.is_empty() {
            self.draft.drafter.drain_overlap()?;
            self.warm_ple(finished);
            return Ok(0.0);
        }
        self.warm_ple(finished);
        if let Some(ms) = self.try_draft_tree(&jobs, raw_taps, &mut cached_host, finished)? {
            return Ok(ms);
        }
        let t0 = Instant::now();
        let (tap_w, drafter) = (self.cfg.tap_width, &mut *self.draft.drafter);
        let mut raw = if jobs.iter().all(|j| j.d_old == j.d_new) {
            let res = (|| {
                let gumbels: Vec<_> = jobs.iter().map(|j| j.gumbel).collect();
                let wants = drafter.draft_wants_for_keys(&gumbels);
                let q_jobs: Vec<_> = jobs.iter().map(|j| (j.slot, j.anchor, j.d_new)).collect();
                let outs = drafter.run_cached_batch_coupled(&q_jobs, &gumbels, wants)?;
                drafter.read_draft_coupled(&outs, &gumbels)
            })();
            sync_adopt(self.core.target, res)?
        } else {
            let raw_dev = matches!(raw_taps, TapsBuf::Device { .. });
            let all_dev = jobs.iter().all(|j| {
                if j.use_pending {
                    self.active[j.active_idx].d.skip.staged.is_device()
                } else {
                    raw_dev
                }
            });
            let mut stage_err = None;
            if !all_dev {
                for job in &jobs {
                    let it = &mut self.active[job.active_idx];
                    if job.use_pending && it.d.skip.staged.is_device() {
                        if let Err(e) = it.d.skip.staged.drain_host(drafter.runner_mut(), tap_w) {
                            stage_err = Some(e);
                            break;
                        }
                        drafter.note_stage(it.d.skip.take_stats());
                    }
                }
            }
            let need_host = !all_dev && jobs.iter().any(|j| !j.use_pending);
            let host = match stage_err {
                Some(e) => Err(Error::from(e)),
                None => BatchSkip::host_taps(
                    need_host,
                    raw_taps,
                    cached_host,
                    self.core.target.runner(),
                ),
            };
            let host = sync_adopt(self.core.target, host)?;
            let mut taps = DFlashTaps {
                host,
                active: &mut self.active,
                raw: raw_taps,
                tap_w,
                target: self.core.target,
            };
            let dims = (self.draft.draft_ctx, self.draft.block);
            run_dflash_chunks(drafter, dims, &jobs, &mut taps)?
        };
        for job in &jobs {
            self.active[job.active_idx]
                .d
                .skip
                .finish_flush(drafter.runner_mut(), job.d_new);
        }
        self.chain_draft_blocks(&jobs, &mut raw)?;
        self.assign_drafts(&jobs, raw, finished);
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_draft_ms(draft_ms);
        }
        let dead = finished.map_or(0, |f| f.iter().filter(|&&b| b).count());
        let live = self.active.len().saturating_sub(dead);
        for job in &jobs {
            let slim = self
                .core
                .suffix_room(&self.active[job.active_idx].seq, live);
            let it = &mut self.active[job.active_idx];
            let s = &mut it.seq;
            s.suffix.stitch(
                (&s.history, &[s.anchor]),
                &mut s.drafts,
                (&it.spec, it.d.last_lp.as_deref(), slim),
            );
        }
        self.warm_ple(finished);
        Ok(draft_ms)
    }
    fn assign_drafts(
        &mut self,
        jobs: &[DFlashJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        if !self.cfg.spec_len.is_adaptive() {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let item = &mut self.active[job.active_idx];
                let k = item
                    .spec
                    .choose(lp.as_deref(), drafts.len().min(job.avail), drafts.len());
                drafts.truncate(k);
                (item.seq.drafts, item.d.last_lp) = (drafts, lp);
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        jobs.iter().for_each(|j| in_jobs[j.active_idx] = true);
        let (mut fixed_rows, mut fixed_slots, mut fixed_exp) = (0usize, 0usize, 0.0f64);
        for (idx, item) in self.active.iter().enumerate() {
            if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                continue;
            }
            let k = item.seq.drafts.len().min(item.seq.room(self.core.max_ctx));
            (fixed_rows, fixed_slots) = (fixed_rows + 1 + k, fixed_slots + 1);
            fixed_exp += self.cfg.adaptive.expected_slot(&item.rates, k).max(1.0);
        }
        if jobs.len() == 1 && fixed_slots == 0 {
            let (job, (mut drafts, lp)) = jobs.iter().zip(raw).next().unwrap();
            let item = &mut self.active[job.active_idx];
            let k = item.spec.choose_for(
                item.d.skip.state.step(SkipEvent::Throttle(false)),
                lp.as_deref(),
                drafts.len().min(job.avail),
                drafts.len(),
            );
            drafts.truncate(k);
            (item.seq.drafts, item.d.last_lp) = (drafts, lp);
            return;
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (d, lp))| {
                let it = &self.active[job.active_idx];
                (&it.rates, &it.spec, d.len().min(job.avail), lp.as_deref())
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.cfg.adaptive,
            (fixed_rows, fixed_slots, fixed_exp),
            &items,
        );
        for ((job, (mut drafts, lp)), mut k) in jobs.iter().zip(raw).zip(ks) {
            let item = &mut self.active[job.active_idx];
            if item.d.skip.state.action() == DraftAction::Probe && k == 0 {
                k = item.spec.probe_floor(drafts.len().min(job.avail));
            }
            item.d.skip.state.step(SkipEvent::Throttle(k == 0));
            drafts.truncate(k);
            (item.seq.drafts, item.d.last_lp) = (drafts, lp);
        }
    }
}
impl<'a> SlotDraft<'a> for DFlash<'a> {
    type Pre = DFlashPre;
    type Slot = DFlashSlot;
    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn fast(p: &Prefill<DFlashPre>) -> bool {
        p.request.fast_greedy() && p.d.guided.is_none()
    }
    fn spec_len(&mut self, spec_len: SpecLen) -> SpecLen {
        let spec_len = spec_len.with_block_draft();
        self.timing = *spec_len.timing();
        spec_len
    }
    fn ttt(&mut self) -> Option<&mut TttState> {
        Some(&mut self.drafter.ttt)
    }
    fn chain(&mut self) -> Option<&mut [usize; 3]> {
        Some(&mut self.chain_cfg)
    }
    fn grow_pool(r: &mut Round<'a, Self>, min_pages: usize, required: bool) -> Res<bool> {
        finish_admit_grow(&mut r.core, &mut (), min_pages, required)
    }
    fn shrink_pool(r: &mut Round<'a, Self>) -> Res<()> {
        dual_shrink_pool(&mut r.core, &mut ())
    }
    fn admit_local(r: &mut Round<'a, Self>, busy: bool) -> Res<Vec<Admitted>> {
        admit_kept_queue(&mut r.core, &mut (), busy, r.reuse)
    }
    fn admit(r: &mut Round<'a, Self>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        r.admit_each(admitted, follower)
    }
    fn prefill(r: &mut Round<'a, Self>) -> Res<usize> {
        if r.prefilling
            .iter()
            .any(|s| s.request.prompt_logprobs.is_some())
        {
            return r.prefill_prompt_lp();
        }
        if r.prefilling.iter().any(is_sampled_final) {
            return r.prefill_sampled_finals();
        }
        r.prefill_round()
    }
    fn verify(r: &mut Round<'a, Self>) -> Res<()> {
        if r.active.iter().any(|s| s.seq.guided.is_some()) {
            r.clear_pending_trees();
            return r.verify_and_draft_guided();
        }
        if r.active.len() == 1 && r.active[0].d.pending_tree.is_some() {
            return r.verify_tree_solo();
        }
        r.clear_pending_trees();
        r.verify_round()
    }
    fn retire(r: &mut Round<'a, Self>, s: DFlashSeq) {
        r.free_slot(s.seq.slot, s.seq.history, s.d.peak_rows);
    }
    fn retire_prefill(r: &mut Round<'a, Self>, p: Prefill<DFlashPre>) {
        r.retire_cancelled(p);
    }
    fn abort(r: &mut Round<'a, Self>) {
        r.draft.overlapped = false;
        let _ = r.draft.drafter.drain_overlap();
        for item in &r.active {
            r.draft.drafter.drop_stage(item.seq.slot);
        }
        for item in &r.prefilling {
            r.draft.drafter.drop_stage(item.slot);
        }
    }
    fn sync_spec(r: &mut Round<'a, Self>, spec: SpecLen) {
        r.draft.timing = *spec.timing();
        for item in &mut r.active {
            item.spec.sync_timing(&r.draft.timing);
        }
        r.cfg.apply_spec_len(spec);
    }
    fn timing(r: &mut Round<'a, Self>, timing: Option<(u32, f64)>) {
        let Some((tag, ms)) = timing else {
            return;
        };
        if let Some((rows, step_ms, dm, any_draft)) = StepTiming::unpack_batch(tag, ms) {
            if let Some(dm) = dm {
                r.cfg.adaptive.observe_draft_jump(dm);
            }
            r.cfg.adaptive.observe_step_for(rows, step_ms, any_draft);
            return;
        }
        let (changed, step) = r.draft.timing.apply_tagged(tag, ms);
        if changed {
            r.cfg.spec_len.sync_timing(&r.draft.timing);
            for item in &mut r.active {
                item.spec.sync_timing(&r.draft.timing);
            }
        }
        if let Some(dm) = r.draft.timing.draft_ms() {
            r.cfg.adaptive.observe_draft_jump(dm);
        }
        if let Some((rows, step_ms)) = step {
            r.cfg.adaptive.observe_step_for(rows, step_ms, true);
        } else if let Some(rows) = StepTiming::unpack_verify_only(tag) {
            r.cfg.adaptive.observe_step_for(rows, ms, false);
        }
    }
}
impl<'a> RoundDraft<'a> for DFlash<'a> {
    type Drafter = &'a mut Drafter;
    type Job = DFlashJob;
    fn open(
        target: &'a mut dyn Hooks,
        drafter: &'a mut Drafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        let local = match target.tap_width() {
            None => Err(Error::Taps),
            Some(w)
                if w != drafter.tap_width()
                    || !drafter.d2t_ready()
                    || drafter.paged_unmanaged() =>
            {
                Err(Error::Rows)
            }
            Some(_) => Ok(()),
        };
        let shape = tessera_speculate_core::follow::pool_shape(
            [0; 7],
            tessera_speculate_draft::dflash_sig(drafter),
        );
        super::check_ranked_pool(target, &(), shape, local)?;
        tessera_speculate_draft::check_dflash_d2t(target, drafter)?;
        drafter.ttt.reset_all();
        let (draft_ctx, block, slots) = (drafter.context(), drafter.block(), drafter.slots());
        let (core, mut cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            slots,
            None,
            drafter.draft_k(),
            CostModel::dflash(),
        )?;
        crate::spec_loop::drop_all_stages(drafter);
        let sl = cfg.spec_len.clone().with_block_draft();
        cfg.set_spec_len(sl);
        let draft = Self {
            drafter,
            timing: StepTiming::default(),
            draft_ctx,
            block,
            overlap: true,
            overlapped: false,
            chain_cfg: [1, 50, 0],
            snaps: SlotSnaps::new(slots),
            slot_floor: vec![0; slots],
            tree: None,
        };
        Ok((core, cfg, draft))
    }
    fn tail_split(r: &Round<'a, Self>) -> usize {
        if r.core.target.state_period() > 0 {
            return 0;
        }
        usize::from(r.exact_reuse()) * EXACT_TAIL_SPLIT
    }
    fn grow(r: &mut Round<'a, Self>, rows: &[Row]) -> Res<()> {
        r.ensure_pages(rows)
    }
    fn launch(
        r: &mut Round<'a, Self>,
        rows: &[Row],
        packed: &[Packed<DFlashPre>],
    ) -> Res<Option<Launched>> {
        let need_taps = packed.iter().any(|s| {
            let end = s.pos0 + s.len;
            end == s.seq.request.tokens.len() || r.ingests(&s.seq, end)
        });
        if !need_taps {
            let tail = r.core.target.yoco_tail();
            let early = tail > 0
                && packed.iter().all(|s| {
                    let end = s.pos0 + s.len;
                    s.seq.request.tokens.len().saturating_sub(end) >= tail
                });
            if early {
                for s in packed {
                    let floor = s.pos0 + s.len + tail.saturating_sub(1);
                    let entry = &mut r.draft.slot_floor[s.seq.slot as usize];
                    *entry = (*entry).max(floor);
                }
                r.core.target.fill_early_local(rows)?;
            } else {
                r.core.target.fill_local(rows)?;
            }
            return Ok(None);
        }
        let (ids, taps) =
            run_prefill_taps(r.core.target, rows, packed, |s| s.request.tokens.len())?;
        Ok(Some((ids, taps, None)))
    }
    fn sampler(r: &Round<'a, Self>, request: &Request) -> Sampler {
        Sampler::of(request)
            .with_gumbel(r.core.gumbel_coupled)
            .with_draft_temp_cap(r.core.draft_temp_cap())
            .with_residual(r.core.residual_verify)
    }
    fn feed(r: &mut Round<'a, Self>, s: &Packed<DFlashPre>, taps: Option<&mut TapsBuf>) -> Res<()> {
        let (n, end, seq) = (s.seq.request.tokens.len(), s.pos0 + s.len, &s.seq);
        let tail = r.core.target.yoco_tail();
        if tail == 0 || n.saturating_sub(end) < tail || taps.is_some() {
            r.save_prefill_snap(seq.slot, end, n)?;
        }
        let Some(raw_taps) = taps.filter(|_| r.ingests(seq, end)) else {
            return Ok(());
        };
        let start = s.pos0.max(seq.d.d_base);
        let taps_in = taps_slice(
            raw_taps,
            s.off + start - s.pos0,
            end - start,
            r.cfg.tap_width,
        );
        let tok = seq.request.tokens[end];
        let (d_end, d_start) = (end - seq.d.d_base, start - seq.d.d_base);
        let ranked = r.core.target.rank().is_some();
        loop {
            let res = r.draft.drafter.ingest_prefill_taps_synced(
                r.core.target,
                seq.slot,
                tok,
                d_end,
                d_start,
                taps_in,
            );
            let code = match &res {
                Ok(()) => 2usize,
                Err(Error::Run(r)) if r.is_oom() => 1,
                Err(_) => 0,
            };
            let vote = if ranked {
                r.core.target.sync_min(code)?
            } else {
                code
            };
            match vote {
                2 => return Ok(()),
                1 => {
                    let sp = spill_stages(&mut r.active, r.draft.drafter, r.cfg.tap_width);
                    let spilled = sync_adopt(r.core.target, sp)?;
                    let any = if ranked {
                        r.core.target.sync_min(usize::from(!spilled))? == 0
                    } else {
                        spilled
                    };
                    if !any {
                        return Err(res.err().unwrap_or(Error::RowPlace));
                    }
                }
                _ => return Err(res.err().unwrap_or(Error::RowPlace)),
            }
        }
    }
    fn activate(
        r: &mut Round<'a, Self>,
        act: ActiveSeq,
        pre: DFlashPre,
        (pos0, off, len): At,
        taps: &TapsBuf,
        host: &mut Host,
    ) -> Res<Option<DFlashJob>> {
        let tap_start = pos0.max(pre.d_base);
        let at = (
            tap_start,
            off + tap_start - pos0,
            (pos0 + len).saturating_sub(tap_start),
        );
        r.activate_prefill(act, pre.d_base, at, taps, host)
    }
    fn prep_overlap(r: &mut Round<'a, Self>, spans: &[(usize, usize)]) -> Res<bool> {
        if !r.draft.overlap
            || r.core.draft_off
            || !r.draft.drafter.supports_overlap()
            || r.active.is_empty()
        {
            return Ok(false);
        }
        let mut prep_spans = Vec::with_capacity(r.active.len());
        for (item, &(_, k)) in r.active.iter().zip(spans) {
            let n_rows = 1 + k;
            let Some(d_start) = item.seq.start.checked_sub(item.d.d_base) else {
                return Ok(false);
            };
            if item.d.skip.d_ctx_pos != d_start
                || !item.d.skip.staged.is_empty()
                || d_start + n_rows + r.draft.block > r.draft.draft_ctx
            {
                return Ok(false);
            }
            prep_spans.push((item.seq.slot, d_start, n_rows));
        }
        r.draft.drafter.prepare_ctx_pre_batch(&prep_spans)
    }
    fn on_taps(draft: &mut Self, addr: u64, elem_bytes: usize) -> Res<()> {
        draft.drafter.queue_ctx_pre(addr, elem_bytes)
    }
    fn after_verify_step(draft: &mut Self) {
        draft.overlapped = draft.drafter.take_overlap_launched();
    }
    fn draft_cold(r: &Round<'a, Self>) -> u64 {
        r.draft.drafter.cold_events()
    }
    fn trim(r: &mut Round<'a, Self>) -> bool {
        r.trim_suffix_drafts()
    }
    fn draft(
        r: &mut Round<'a, Self>,
        jobs: Vec<DFlashJob>,
        taps: &mut TapsBuf,
        host: Host,
    ) -> Res<()> {
        r.run_draft_jobs(jobs, taps, host, None).map(drop)
    }
    fn free(r: &mut Round<'a, Self>, slot: u32, history: Vec<u32>, peak: usize) {
        r.free_slot(slot, history, peak);
    }
    fn drop_slot(r: &mut Round<'a, Self>, slot: u32) {
        r.draft.drafter.drop_stage(slot);
        r.draft.drafter.ttt.reset_slot(slot);
        let _ = r.draft.snaps.take(slot);
        r.core.retire(slot, Vec::new(), None);
    }
    fn admit_one(
        r: &mut Round<'a, Self>,
        item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<DFlashPre>>> {
        let Admitted {
            slot,
            adopt: told,
            mut request,
            mut sink,
            guided: has_guide,
            ..
        } = item;
        let limit = if r.core.target.has_slot_visual(slot) || request.prompt_logprobs.is_some() {
            0
        } else {
            usize::from(r.reuse) * request.tokens.len().saturating_sub(1)
        };
        let exact = r.exact_reuse();
        if follower && r.core.target.rank().is_none() {
            r.core.grow_target_kv(request.tokens.len())?;
        }
        let adopt = replay_admit_any(
            r.core.kept.as_mut(),
            &mut *r.core.target,
            (slot, &request.tokens, limit, told),
            (follower, exact),
        )?;
        let tokens = &request.tokens;
        r.draft.slot_floor[slot as usize] = if adopt.skip == 0 {
            0
        } else {
            r.draft.slot_floor[adopt.source_slot as usize]
        };
        let skip = match r.core.restore_store(slot, &tokens[..limit], adopt.skip) {
            Ok(s) => s,
            Err(err) => {
                if follower {
                    r.core.drop_follower(slot);
                }
                return Err(err);
            }
        };
        if skip == 0 {
            r.core.target.reset_bounded(slot);
        }
        let adopted = r
            .draft
            .snaps
            .adopt(&mut *r.core.target, slot, adopt, &tokens[..skip]);
        if let Err(err) = sync_adopt(&mut *r.core.target, adopted) {
            let _ = r.draft.snaps.take(slot);
            if follower {
                r.core.drop_follower(slot);
            }
            return Err(err);
        }
        notify_kept(&mut sink, skip);
        let (guided, sampler, emitted, cancelled, early) = match crate::guided_wire::sync_admit(
            r.core.target,
            has_guide,
            &mut request,
            &mut sink,
            r.core.max_ctx,
        ) {
            Ok(g) => g,
            Err(err) => {
                let _ = r.draft.snaps.take(slot);
                if follower {
                    r.core.drop_follower(slot);
                }
                return Err(err);
            }
        };
        if early.is_some() || (r.core.target.rank().is_none() && cancelled) {
            return Ok(None);
        }
        let sampler = sampler
            .with_gumbel(r.core.gumbel_coupled)
            .with_draft_temp_cap(r.core.draft_temp_cap())
            .with_residual(r.core.residual_verify);
        let (block, ctx, chunk) = (r.draft.block, r.draft.draft_ctx, r.core.prefill_chunk);
        let window = r.draft.drafter.sliding_window();
        let d_base =
            skip + initial_dflash_base(request.tokens.len() - skip, block, ctx, chunk, window);
        let d = DFlashPre {
            d_base,
            sampler: guided.is_some().then_some(sampler),
            guided,
            emitted,
            cancelled,
        };
        Ok(Some(Prefill {
            slot,
            request,
            sink,
            pos: skip,
            start_pos: skip,
            prompt_lp_sent: 0,
            d,
        }))
    }
    fn observe<'s>(d: &'s DFlashSlot, spec: &SpecLen) -> (bool, Option<&'s [f32]>) {
        let lp = d.last_lp.as_deref();
        (lp.is_some() || spec.allow_zero(), lp)
    }
    fn verified(s: &mut DFlashSeq, v: &Verified) {
        s.d.peak_rows = s.d.peak_rows.max(v.old_start + 1 + v.k);
    }
    fn after_verify(
        r: &mut Round<'a, Self>,
        (i, v, df_k): (usize, &Verified, usize),
        out: &mut VerifyOut,
        taps: &TapsBuf,
        host: &mut Host,
    ) -> Res<Option<DFlashJob>> {
        let (item, ttt) = (&r.active[i], &mut r.draft.drafter.ttt);
        if ttt.active() && df_k > 0 {
            let h = &item.seq.history;
            let mut post = h[h.len() - v.accepted..].to_vec();
            post.push(item.seq.anchor);
            let vl = match out.rows(v.off, !item.seq.request.fast_greedy()) {
                VerifyRows::Logits(l, v) => Some((&*l, v)),
                _ => None,
            };
            let rank = r.core.target.rank();
            ttt.observe_batch(item.seq.slot, v.old_anchor, &post, df_k, vl, rank);
        } else if ttt.active() {
            ttt.clear_cached([item.seq.slot]);
        }
        let at = if r.draft.overlapped {
            let d_new = r.active[i].seq.start - r.active[i].d.d_base;
            if d_new + r.draft.block <= r.draft.draft_ctx {
                r.active[i].d.skip.d_ctx_pos = d_new;
                (r.active[i].seq.start, v.off, 0)
            } else {
                r.draft.drafter.drain_overlap()?;
                (v.old_start, v.off, 1 + v.accepted)
            }
        } else {
            (v.old_start, v.off, 1 + v.accepted)
        };
        r.queue_draft_job(i, at, (df_k, v.accepted.min(df_k)), taps, host)
    }
    fn finish(r: &mut Round<'a, Self>, end: RoundEnd<'_, DFlashJob>) -> Res<()> {
        let RoundEnd {
            rows,
            verify_ms,
            verify_cold,
            jobs,
            taps,
            host,
            finished,
            ..
        } = end;
        let (s_count, block) = (r.active.len(), r.draft.block);
        let (adaptive, any_fin) = (r.cfg.spec_len.is_adaptive(), finished.iter().any(|&f| f));
        let (any_draft, max_f) = (
            !jobs.is_empty(),
            jobs.iter().map(|j| j.d_new - j.d_old).max().unwrap_or(0),
        );
        let steady_all = jobs.len() == s_count && !any_fin && max_f <= block * r.draft.chain_cfg[0];
        let d_cold0 = (
            r.draft.drafter.cold_events(),
            r.core.target.runner().cold_events(),
        );
        let draft_ms = r.run_draft_jobs(jobs, taps, host, Some(finished))?;
        let draft_cold = (
            r.draft.drafter.cold_events(),
            r.core.target.runner().cold_events(),
        ) != d_cold0;
        if (adaptive || r.core.suffix.on()) && !any_fin && crate::is_lead(&*r.core.target) {
            r.cfg.pending_timing = if s_count == 1 {
                if !verify_cold {
                    Some(StepTiming::pack_single(
                        any_draft && !draft_cold,
                        rows,
                        max_f,
                        block,
                        verify_ms,
                        draft_ms,
                    ))
                } else if any_draft && !draft_cold && max_f <= block {
                    StepTiming::pack_draft(draft_ms)
                } else {
                    None
                }
            } else if adaptive && (!any_draft || steady_all) && !verify_cold && !draft_cold {
                Some(StepTiming::pack_batch(any_draft, rows, verify_ms, draft_ms))
            } else {
                None
            };
        }
        Ok(())
    }
}
