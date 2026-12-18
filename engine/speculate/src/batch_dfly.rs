//! Multi-slot continuous-batching Hy4 DFly2 speculative decoder.

use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Hooks, Request, Row, SlotSnaps, TapsBuf, VerifyOut,
};
use tessera_lower::Wants;
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_core::follow::{replay_admit_any, sync_adopt};

use crate::batch_dual::round::{
    At, Host, Launched, Packed, Prefill, Res, Round, RoundDraft, RoundEnd, Slot, SlotDraft,
};
use crate::batch_dual::{
    DualCfg, admit_kept_queue, dual_ensure_pages, dual_ensure_slot_pages, dual_shrink_pool,
    finish_admit_grow, run_prefill_taps, taps_slice,
};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore, Verified, notify_kept};
use crate::{CostModel, DflyDrafter, SpecLen, SpecStats, dfly_ring_slack};
use std::time::Instant;

tessera_engine_settings::declare_registry!(DFLY_METRICS = "dfly");
tessera_engine_settings::declare_metric!(DFLY_ROUNDS in DFLY_METRICS = Counter "tessera:dfly_rounds_total", "DFly2 verify rounds.");
tessera_engine_settings::declare_metric!(DFLY_DRAFTED in DFLY_METRICS = Counter "tessera:dfly_drafted_total", "DFly2 draft tokens proposed.");
tessera_engine_settings::declare_metric!(DFLY_ACCEPTED in DFLY_METRICS = Counter "tessera:dfly_accepted_total", "DFly2 draft tokens accepted.");
tessera_engine_settings::declare_metric!(DFLY_EMITTED in DFLY_METRICS = Counter "tessera:dfly_emitted_total", "DFly2 tokens emitted (accepted + bonus).");

pub struct DflyJob {
    active_idx: usize,
    slot: u32,
    ctx_start: u32,
    ctx_len: usize,
    tap_row_off: usize,
    anchor_row: usize,
    anchor_pos: u32,
    mrope_delta: i32,
    bonus_tok: u32,
    avail: usize,
}

/// Hy4 DFly2 drafter of a batch.
pub struct Dfly<'a> {
    drafter: &'a mut DflyDrafter,
    snaps: SlotSnaps,
    /// End of the rows each slot fed to the drafter.
    fed: Vec<usize>,
    /// End of the drafter ring rows each slot wrote.
    peak: Vec<usize>,
    /// Whether drafter rows follow kept rows on reuse.
    follows: bool,
}

/// Batched multi-slot Hy4 DFly2 speculative decoder.
pub type BatchDfly<'a> = Round<'a, Dfly<'a>>;

impl Dfly<'_> {
    fn step(
        &mut self,
        target: &mut dyn Hooks,
        seqs: &[DflySeq<'_>],
        wants: Wants,
    ) -> Res<Vec<Vec<u32>>> {
        let out = self.drafter.step_batch_synced(target, seqs, wants, true)?;
        let (block, context) = (self.drafter.draft_k() + 1, self.drafter.context());
        for s in seqs {
            let slot = s.slot as usize;
            self.fed[slot] = s.ctx_start as usize + s.ctx_len;
            let end = (s.anchor_pos as usize + block).min(context);
            self.peak[slot] = self.peak[slot].max(end);
        }
        Ok(out)
    }

    fn exact(r: &BatchDfly<'_>) -> bool {
        r.reuse && r.core.target.exact_tail_reusable()
    }

    fn save_snap(r: &mut BatchDfly<'_>, slot: u32, (end, n): (usize, usize)) -> Res<()> {
        let on = Self::exact(r);
        let res = r.draft.snaps.save(on, r.core.target, slot, (end, n));
        sync_adopt(r.core.target, res)
    }

    /// Feeds the kept verify rows. Drafts at most `avail` tokens.
    fn job(r: &BatchDfly<'_>, (i, v): (usize, &Verified), avail: usize) -> Option<DflyJob> {
        let item = &r.active[i];
        let anchor_pos = v.old_start + v.keep_n;
        if r.draft.fed[item.seq.slot as usize] != v.old_start
            || anchor_pos + r.draft.drafter.draft_k() >= r.core.max_ctx
        {
            return None;
        }
        Some(DflyJob {
            active_idx: i,
            slot: item.seq.slot,
            ctx_start: v.old_start as u32,
            ctx_len: v.keep_n,
            tap_row_off: v.off,
            anchor_row: v.keep_n - 1,
            anchor_pos: anchor_pos as u32,
            mrope_delta: item.d,
            bonus_tok: item.seq.anchor,
            avail,
        })
    }

    /// Keeps rows and snaps up to the drafter's fed end.
    fn free_slot(r: &mut BatchDfly<'_>, slot: u32, mut history: Vec<u32>) {
        let (len, fed) = (history.len(), r.draft.fed[slot as usize]);
        assert!(fed <= len, "drafter fed {fed} rows past history {len}");
        let written = r.draft.peak[slot as usize].max(len);
        // Exact state is at the tail end. Lag keeps none.
        let keep = match Self::exact(r) {
            true if fed == len => len,
            true => 0,
            false => fed,
        };
        history.truncate(keep);
        let mut snaps = r.draft.snaps.take(slot);
        snaps.retain(|&(p, _)| p <= keep);
        let exact = Self::exact(r).then_some((snaps, 0, written));
        let history = if r.reuse { history } else { Vec::new() };
        r.core.retire(slot, history, exact);
    }

    fn try_slot_pages(
        r: &mut BatchDfly<'_>,
        slot: u32,
        anchor_pos: usize,
        live_taps: Option<(&mut TapsBuf, usize)>,
    ) -> Result<bool, Error> {
        let need = anchor_pos + r.draft.drafter.draft_k() + 1;
        if need > r.core.max_ctx {
            return Ok(false);
        }
        if r.draft.drafter.lanes().is_none() {
            return Ok(true);
        }
        match dual_ensure_slot_pages(&mut r.core, r.draft.drafter, slot, need, live_taps) {
            Ok(()) => Ok(true),
            Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)) => {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }
}

impl<'a> SlotDraft<'a> for Dfly<'a> {
    /// M-RoPE position delta of the prompt.
    type Pre = i32;
    type Slot = i32;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn reuses(&self) -> bool {
        self.follows
    }
    fn fast(p: &Prefill<i32>) -> bool {
        p.request.fast_greedy()
    }

    fn grow_pool(r: &mut BatchDfly<'a>, min_pages: usize, required: bool) -> Res<bool> {
        finish_admit_grow(&mut r.core, r.draft.drafter, min_pages, required)
    }

    fn shrink_pool(r: &mut BatchDfly<'a>) -> Res<()> {
        dual_shrink_pool(&mut r.core, r.draft.drafter)
    }

    fn admit_local(r: &mut BatchDfly<'a>, busy: bool) -> Res<Vec<Admitted>> {
        admit_kept_queue(&mut r.core, r.draft.drafter, busy, r.reuse)
    }

    fn admit(r: &mut BatchDfly<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        r.admit_each(admitted, follower)
    }

    fn verify(r: &mut BatchDfly<'a>) -> Res<()> {
        r.verify_round()
    }

    fn prefill(r: &mut BatchDfly<'a>) -> Res<usize> {
        if r.prefilling
            .iter()
            .any(|s| s.request.prompt_logprobs.is_some())
        {
            return r.prefill_prompt_lp();
        }
        r.prefill_round()
    }

    fn retire(r: &mut BatchDfly<'a>, s: Slot<i32>) {
        Self::free_slot(r, s.seq.slot, s.seq.history);
    }

    fn retire_prefill(r: &mut BatchDfly<'a>, p: Prefill<i32>) {
        r.retire_cancelled(p);
    }
}

impl<'a> RoundDraft<'a> for Dfly<'a> {
    type Drafter = &'a mut DflyDrafter;
    type Job = DflyJob;

    fn open(
        target: &'a mut dyn Hooks,
        drafter: &'a mut DflyDrafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        let local = if drafter.draft_k() > target.exact_tail_slack() {
            Err(Error::Stateful)
        } else {
            let tap_ok = match target.tap_width() {
                None => Err(Error::Taps),
                Some(w) if w != drafter.tap_width() => Err(Error::Rows),
                Some(_) => Ok(()),
            };
            tap_ok.and_then(|()| {
                let no_tier = target.lanes().is_none_or(|l| !l.tiered())
                    && drafter.lanes().is_none_or(|l| !l.tiered());
                let ok = no_tier
                    && match (target.lanes(), drafter.lanes()) {
                        (Some(tl), Some(dl)) => tl.page == dl.page && dl.pages() >= tl.pages(),
                        (None, Some(dl)) => !dl.shared(),
                        _ => true,
                    };
                ok.then_some(()).ok_or(Error::Rows)
            })
        };
        let ring = dfly_ring_slack(drafter);
        let slack = target.exact_tail_slack().min(ring);
        let peer = [
            drafter.slots(),
            drafter.context(),
            drafter.draft_k(),
            ring,
            drafter.mask_token() as usize,
            drafter.kv_width(),
            drafter.tap_width(),
        ];
        let shape = tessera_speculate_core::follow::pool_shape(peer, [0; 11]);
        crate::batch_dual::check_ranked_pool(target, drafter, shape, local)?;
        // Exact reuse needs slack for one block past the tail.
        let tail = match target.exact_tail_reusable() {
            true => drafter.draft_k() < slack,
            false => ring == usize::MAX,
        };
        // In-place ring reuse keeps each slot fixed.
        let in_place = target.exact_tail_reusable() && slack < usize::MAX;
        let follows = (target.lanes().is_none() || drafter.lanes().is_some() || in_place) && tail;
        let (mut core, cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            drafter.slots(),
            Some(drafter.context()),
            drafter.draft_k(),
            CostModel::mtp(),
        )?;
        core.cap_slack(slack);
        let slots = drafter.slots();
        let draft = Self {
            drafter,
            snaps: SlotSnaps::new(slots),
            fed: vec![0; slots],
            peak: vec![0; slots],
            follows,
        };
        Ok((core, cfg, draft))
    }

    fn tail_split(r: &BatchDfly<'a>) -> usize {
        usize::from(Self::exact(r)) * EXACT_TAIL_SPLIT
    }

    fn grow(r: &mut BatchDfly<'a>, rows: &[Row]) -> Res<()> {
        dual_ensure_pages(&mut r.core, r.draft.drafter, rows)
    }

    fn launch(
        r: &mut BatchDfly<'a>,
        rows: &[Row],
        packed: &[Packed<i32>],
    ) -> Res<Option<Launched>> {
        let finals = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len());
        // Sampled, logprob, or thinking-limited finals pick on the host.
        let host = finals.clone().any(|s| !s.seq.request.fast_greedy());
        if host {
            let picks: Vec<u32> = finals.map(|s| (s.off + s.len - 1) as u32).collect();
            let (logits, vocab, taps) = r.core.target.logits_local(rows, &picks, true, false)?;
            let taps = taps.expect("taps were asked for");
            return Ok(Some((Vec::new(), taps, Some((logits, vocab)))));
        }
        let (ids, taps) =
            run_prefill_taps(r.core.target, rows, packed, |s| s.request.tokens.len())?;
        Ok(Some((ids, taps, None)))
    }

    fn sampler(_r: &BatchDfly<'a>, request: &Request) -> Sampler {
        Sampler::of(request)
    }

    fn feed(r: &mut BatchDfly<'a>, s: &Packed<i32>, taps: Option<&mut TapsBuf>) -> Res<()> {
        let Some(taps) = taps else {
            return Ok(());
        };
        let end = s.pos0 + s.len;
        Self::save_snap(r, s.seq.slot, (end, s.seq.request.tokens.len()))?;
        let slot = s.seq.slot as usize;
        if r.draft.fed[slot] == s.pos0 && s.seq.request.tokens.len() <= r.core.max_ctx && s.len > 0
        {
            let tap_w = r.cfg.tap_width;
            if Self::try_slot_pages(r, s.seq.slot, end, Some((taps, tap_w)))? {
                let seq = DflySeq {
                    slot: s.seq.slot,
                    ctx_start: s.pos0 as u32,
                    ctx_len: s.len,
                    taps: taps_slice(taps, s.off, s.len, tap_w),
                    anchor_row: s.len - 1,
                    anchor_pos: end as u32,
                    mrope_delta: s.seq.d,
                    bonus_tok: r.draft.drafter.mask_token(),
                };
                r.draft.step(r.core.target, &[seq], Wants::NONE)?;
            }
        }
        Ok(())
    }

    fn activate(
        r: &mut BatchDfly<'a>,
        act: ActiveSeq,
        mdelta: i32,
        (pos0, off, len): At,
        _taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        Self::save_snap(r, act.slot, (act.start, act.start))?;
        let draft_k = r.draft.drafter.draft_k();
        let avail = act.room(r.core.max_ctx).min(draft_k);
        let spec = r.cfg.spec_len.fresh();
        let mut rates = r.cfg.adaptive.new_slot();
        rates.scan(r.cfg.adaptive.tokens(), &[act.anchor]);
        let active_idx = r.active.len();
        let job = (avail > 0
            && r.draft.fed[act.slot as usize] == pos0
            && act.start + draft_k < r.core.max_ctx)
            .then_some(DflyJob {
                active_idx,
                slot: act.slot,
                ctx_start: pos0 as u32,
                ctx_len: len,
                tap_row_off: off,
                anchor_row: len - 1,
                anchor_pos: act.start as u32,
                mrope_delta: mdelta,
                bonus_tok: act.anchor,
                avail,
            });
        r.active.push(Slot {
            seq: act,
            spec,
            rates,
            d: mdelta,
        });
        Ok(job)
    }

    fn draft(
        r: &mut BatchDfly<'a>,
        jobs: Vec<DflyJob>,
        taps: &mut TapsBuf,
        _host: Host,
    ) -> Res<()> {
        let tap_w = r.cfg.tap_width;
        let mut run = Vec::with_capacity(jobs.len());
        for job in jobs {
            if Self::try_slot_pages(r, job.slot, job.anchor_pos as usize, Some((taps, tap_w)))? {
                run.push(job);
            }
        }
        if run.is_empty() {
            return Ok(());
        }
        let (wants, cap, mut at) = (r.draft.drafter.draft_wants(), r.draft.drafter.context(), 0);
        while at < run.len() {
            let (mut end, mut sum) = (at, 0usize);
            while end < run.len() && (end == at || sum + run[end].ctx_len <= cap) {
                sum += run[end].ctx_len;
                end += 1;
            }
            let slice = &run[at..end];
            let seqs: Vec<DflySeq<'_>> = slice
                .iter()
                .map(|job| DflySeq {
                    slot: job.slot,
                    ctx_start: job.ctx_start,
                    ctx_len: job.ctx_len,
                    taps: taps_slice(taps, job.tap_row_off, job.ctx_len, tap_w),
                    anchor_row: job.anchor_row,
                    anchor_pos: job.anchor_pos,
                    mrope_delta: job.mrope_delta,
                    bonus_tok: job.bonus_tok,
                })
                .collect();
            let t0 = Instant::now();
            let res = r.draft.step(r.core.target, &seqs, wants);
            let batched = sync_adopt(r.core.target, res)?;
            if crate::is_lead(&*r.core.target) {
                SpecStats::record_draft_ms(t0.elapsed().as_secs_f64() * 1e3);
            }
            for (job, mut drafts) in slice.iter().zip(batched) {
                let item = &mut r.active[job.active_idx];
                let k = item.spec.choose(None, job.avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
            }
            at = end;
        }
        Ok(())
    }
    fn free(r: &mut BatchDfly<'a>, slot: u32, history: Vec<u32>, _peak: usize) {
        Self::free_slot(r, slot, history);
    }

    fn drop_slot(r: &mut BatchDfly<'a>, slot: u32) {
        r.draft.fed[slot as usize] = 0;
        r.draft.peak[slot as usize] = 0;
        let _ = r.draft.snaps.take(slot);
        r.core.retire(slot, Vec::new(), None);
    }

    fn admit_one(
        r: &mut BatchDfly<'a>,
        mut item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<i32>>> {
        let tokens = &item.request.tokens;
        let adopt = std::mem::take(&mut item.adopt);
        let exact = Self::exact(r);
        let ok = r.reuse
            && !r.core.target.has_slot_visual(item.slot)
            && item.request.prompt_logprobs.is_none();
        let limit = usize::from(ok) * tokens.len().saturating_sub(1);
        let adopt = replay_admit_any(
            r.core.kept.as_mut(),
            &mut *r.core.target,
            (item.slot, tokens, limit, adopt),
            (follower, exact),
        )?;
        // The store keeps target rows only.
        let skip = match (r.core).restore_store(item.slot, &tokens[..adopt.skip], adopt.skip) {
            Ok(s) => s,
            Err(err) => {
                if follower {
                    r.core.drop_follower(item.slot);
                }
                return Err(err);
            }
        };
        let adopted = (r.draft.snaps).adopt(r.core.target, item.slot, adopt, &tokens[..skip]);
        if let Err(err) = sync_adopt(&mut *r.core.target, adopted) {
            let _ = r.draft.snaps.take(item.slot);
            if follower {
                r.core.drop_follower(item.slot);
            }
            return Err(err);
        }
        r.draft.fed[item.slot as usize] = skip;
        r.draft.peak[item.slot as usize] = skip;
        notify_kept(&mut item.sink, skip);
        let d = item.mrope_delta;
        Ok(Some(Prefill {
            slot: item.slot,
            request: item.request,
            sink: item.sink,
            pos: skip,
            start_pos: skip,
            prompt_lp_sent: 0,
            d,
        }))
    }

    fn observe<'s>(_d: &'s i32, _spec: &SpecLen) -> (bool, Option<&'s [f32]>) {
        (true, None)
    }

    fn verified(_s: &mut Slot<i32>, v: &Verified) {
        DFLY_ROUNDS.add(1);
        DFLY_DRAFTED.add(v.k as u64);
        DFLY_ACCEPTED.add(v.accepted as u64);
        DFLY_EMITTED.add((v.accepted + 1) as u64);
    }

    fn after_verify(
        r: &mut BatchDfly<'a>,
        (i, v, _): (usize, &Verified, usize),
        _out: &mut VerifyOut,
        _taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        let (draft_k, item) = (r.draft.drafter.draft_k(), &r.active[i]);
        let avail = item.seq.room(r.core.max_ctx).min(draft_k);
        if avail == 0 && !r.reuse {
            return Ok(None);
        }
        Ok(Self::job(r, (i, v), avail))
    }

    fn ended(r: &BatchDfly<'a>, v: (usize, &Verified)) -> Res<Option<DflyJob>> {
        Ok(Self::job(r, v, 0).filter(|_| r.reuse))
    }

    fn finish(r: &mut BatchDfly<'a>, end: RoundEnd<'_, DflyJob>) -> Res<()> {
        let steady = end.jobs.len() == r.active.len() && !end.finished.iter().any(|&f| f);
        if !end.jobs.is_empty() {
            Self::draft(r, end.jobs, end.taps, end.host)?;
        }
        if r.cfg.spec_len.is_adaptive() && steady && crate::is_lead(&*r.core.target) {
            let ms = end.started.elapsed().as_secs_f64() * 1e3;
            r.cfg.pending_timing = Some((end.rows as u32, ms));
        }
        Ok(())
    }
}
