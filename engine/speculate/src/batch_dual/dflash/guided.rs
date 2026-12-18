//! Guided prefill, fast-forwarding verify, and DFlash tap sync.

use super::{DFlash, DFlashJob, DFlashPre, is_sampled_final};
use crate::batch_dual::observe_verified;
use crate::batch_dual::round::{Prefill, Round, RoundEnd};
use crate::batch_spec::guided::{
    long_queue_rows, run_guided_head, settle_batch, settle_guided_anchor, sync_batch_plan,
};
use crate::batch_spec::{ActiveSeq, KeepRule};
use crate::guided_wire::{PrefillOut, sync_head, sync_prefill};
use crate::spec_len::{SkipEvent, SpecStats};
use crate::spec_loop::{fnv_u32, span};
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Error, TapsBuf, TokenLogprob};
use tessera_lower::Wants;

impl<'a> Round<'a, DFlash<'a>> {
    /// Finishes final-row prefills for sampled or guided requests.
    pub(super) fn prefill_sampled_finals(&mut self) -> Result<usize, Error> {
        let (mut ready, rest): (Vec<_>, Vec<_>) =
            self.prefilling.drain(..).partition(is_sampled_final);
        self.prefilling = rest.into();
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        ready
            .iter()
            .for_each(|s| span(&mut rows, s.slot, s.pos, [s.request.tokens[s.pos]]));
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        self.ensure_pages(&rows)?;
        let any_guided = ready.iter().any(|s| s.d.guided.is_some());
        let (lead, ranked) = (
            crate::is_lead(&*self.core.target),
            self.core.target.rank().is_some(),
        );
        let head = if any_guided {
            let lead_head = if lead {
                let words = self.core.target.words();
                let rules: Vec<_> = ready
                    .iter()
                    .map(|s| {
                        s.d.guided
                            .as_ref()
                            .map_or_else(|| (Allowed::Any, Vec::new()), |g| g.greedy_next(words))
                    })
                    .collect();
                let dev_greedy = ready.iter().all(|s| s.request.fast_greedy())
                    && rules.iter().all(|r| self.core.target.on_device(r));
                dev_greedy
                    .then(|| self.core.target.head_of(&rules))
                    .transpose()?
            } else {
                None
            };
            if ranked {
                sync_head(self.core.target, lead_head)?
            } else {
                lead_head
            }
        } else {
            None
        };
        let dev_greedy = head.is_some();
        let (ids, mut logits, vocab, raw_taps) = if let Some(head) = head {
            let (ids, t) = self
                .core
                .target
                .launch_local(&rows, &picks, head, true, false)?;
            (ids, Vec::new(), 0, t.expect("taps"))
        } else {
            let (l, v, t) = self.core.target.logits_local(&rows, &picks, true, false)?;
            (Vec::new(), l, v, t.expect("taps"))
        };
        let (mut jobs, mut cached_host) = (Vec::with_capacity(ready.len()), None);
        if !lead && any_guided {
            let mut wire = sync_prefill(self.core.target, &[])?
                .ok_or(Error::Wire)?
                .into_iter();
            for (i, mut seq) in ready.into_iter().enumerate() {
                let (pos0, tap_start) = (seq.pos, seq.pos.max(seq.d.d_base));
                let at = (tap_start, i, usize::from(tap_start == pos0));
                let mut sampler = self.prefill_sampler(&mut seq);
                if let Some(mut guided) = seq.d.guided.take() {
                    let o = wire.next().ok_or(Error::Wire)?;
                    fnv_u32(&mut self.core.hash, o.anchor);
                    sampler.set_cursor(o.cursor);
                    sampler.saw(&[o.anchor]);
                    sampler.saw(&o.queue);
                    guided.set_remote(o.queue, o.can_spec);
                    let (n, d_base) = (seq.request.tokens.len(), seq.d.d_base);
                    let history = seq.request.tokens.clone();
                    let mut act = ActiveSeq::fresh(
                        seq.slot,
                        seq.request,
                        seq.sink,
                        history,
                        (n, o.anchor),
                        sampler,
                    );
                    (act.emitted, act.guided) = (o.emitted, Some(guided));
                    if o.done {
                        let len = act.history.len();
                        self.free_slot(act.slot, act.history, len);
                    } else {
                        jobs.extend(self.activate_prefill(
                            act,
                            d_base,
                            at,
                            &raw_taps,
                            &mut cached_host,
                        )?);
                    }
                } else {
                    let anchor = if dev_greedy {
                        (ids[i], None)
                    } else {
                        sampler.draw_lp(
                            &mut logits[i * vocab..(i + 1) * vocab],
                            None,
                            &[],
                            seq.request.logprobs,
                        )
                    };
                    if let Some((act, pre)) = self.accept(seq, sampler, anchor) {
                        jobs.extend(self.activate_prefill(
                            act,
                            pre.d_base,
                            at,
                            &raw_taps,
                            &mut cached_host,
                        )?);
                    }
                }
            }
            if wire.next().is_some() {
                return Err(Error::Wire);
            }
            self.run_draft_jobs(jobs, &raw_taps, cached_host, None)?;
            return Ok(rows.len());
        }
        let mut ready_acts = Vec::with_capacity(ready.len());
        let mut wire = Vec::new();
        for (i, mut seq) in ready.into_iter().enumerate() {
            let (pos0, tap_start) = (seq.pos, seq.pos.max(seq.d.d_base));
            let at = (tap_start, i, usize::from(tap_start == pos0));
            let mut sampler = self.prefill_sampler(&mut seq);
            let anchor = if dev_greedy {
                (ids[i], None)
            } else if let Some(g) = &seq.d.guided {
                let next = g.next();
                sampler.draw_lp_held(
                    &mut logits[i * vocab..(i + 1) * vocab],
                    Some(&next.0),
                    &next.1,
                    (&seq.request.stop, g.min_left()),
                    seq.request.logprobs,
                )
            } else {
                sampler.draw_lp(
                    &mut logits[i * vocab..(i + 1) * vocab],
                    None,
                    &[],
                    seq.request.logprobs,
                )
            };
            if seq.d.guided.is_some() {
                let (act, d_base, ended, out) = self.settle_guided_prefill(seq, sampler, anchor);
                if ranked {
                    wire.push(out);
                }
                ready_acts.push((act, d_base, at, ended));
            } else if let Some((act, pre)) = self.accept(seq, sampler, anchor) {
                ready_acts.push((act, pre.d_base, at, false));
            }
        }
        if any_guided && ranked {
            let _ = sync_prefill(self.core.target, &wire)?;
        }
        for (act, d_base, at, ended) in ready_acts {
            if ended {
                let len = act.history.len();
                self.free_slot(act.slot, act.history, len);
            } else {
                jobs.extend(self.activate_prefill(act, d_base, at, &raw_taps, &mut cached_host)?);
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, cached_host, None)?;
        Ok(rows.len())
    }

    fn prefill_sampler(&self, seq: &mut Prefill<DFlashPre>) -> Sampler {
        seq.d.sampler.take().unwrap_or_else(|| {
            Sampler::of(&seq.request)
                .with_gumbel(self.core.gumbel_coupled)
                .with_draft_temp_cap(self.core.draft_temp_cap())
        })
    }

    fn settle_guided_prefill(
        &mut self,
        mut seq: Prefill<DFlashPre>,
        mut sampler: Sampler,
        anchor_lp: (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, usize, bool, PrefillOut) {
        let mut guided = seq.d.guided.take().expect("guided prefill");
        let (anchor, n) = (anchor_lp.0, seq.request.tokens.len());
        let (mut emitted, mut cancelled) = (seq.d.emitted, seq.d.cancelled);
        let done = settle_guided_anchor(
            &mut guided,
            &seq.request,
            (&mut seq.sink, &mut sampler),
            anchor_lp,
            (&mut emitted, &mut cancelled),
            (n, self.core.max_ctx, &mut self.core.hash),
        );
        let can_spec = guided.can_speculate(self.core.target, !seq.request.fast_greedy());
        let out = PrefillOut {
            anchor,
            emitted,
            done: done.is_some(),
            can_spec,
            queue: guided.queue().to_vec(),
            cursor: sampler.cursor(),
        };
        let ended = done.is_some() || (self.core.target.rank().is_none() && cancelled);
        let history = seq.request.tokens.clone();
        let mut act = ActiveSeq::fresh(
            seq.slot,
            seq.request,
            seq.sink,
            history,
            (n, anchor),
            sampler,
        );
        (act.emitted, act.cancelled, act.guided) = (emitted, cancelled, Some(guided));
        (act, seq.d.d_base, ended, out)
    }

    fn sync_d_base(&mut self, idx: usize, old_start: usize) -> (usize, bool) {
        let (block, draft_ctx) = (self.draft.block, self.draft.draft_ctx);
        let item = &mut self.active[idx];
        let synced = old_start >= item.d.d_base
            && item.d.skip.d_ctx_pos + item.d.skip.staged.rows(self.cfg.tap_width)
                == old_start - item.d.d_base;
        if !synced || item.seq.start - item.d.d_base + block > draft_ctx {
            item.d.d_base = old_start;
            item.d.skip.rebase(self.draft.drafter.runner_mut());
        }
        let d_new = item.seq.start - item.d.d_base;
        (d_new, d_new + block <= draft_ctx)
    }

    pub(super) fn queue_draft_job(
        &mut self,
        idx: usize,
        (old_start, off, commit): (usize, usize, usize),
        (spec_n, spec_acc): (usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let bcap = self
            .core
            .target
            .bounded_chunk_cap(self.active[idx].seq.slot)
            .unwrap_or(usize::MAX);
        let avail = self.active[idx]
            .seq
            .room(self.core.max_ctx)
            .min(bcap.saturating_sub(1));
        if bcap <= 1 {
            self.stage_skipped_taps(idx, old_start, raw_taps, cached_host, (off, commit))?;
            return Ok(None);
        }
        let item = &mut self.active[idx];
        let verified = SkipEvent::Verified(&item.spec, avail, spec_n, spec_acc);
        item.d.skip.state.step(verified);
        let (d_new, fits) = self.sync_d_base(idx, old_start);
        let fits = fits && !self.core.draft_off;
        let slim = self
            .core
            .suffix_room(&self.active[idx].seq, self.active.len());
        if self.try_bypass(idx, (slim, fits), raw_taps, cached_host, (off, commit))? {
            return Ok(None);
        }
        let item = &mut self.active[idx];
        let staged = item.d.skip.stage_next(
            &item.spec,
            avail,
            (old_start - item.d.d_base, fits),
            raw_taps,
            cached_host,
            self.draft.drafter.runner_mut(),
            self.core.target.runner(),
            (off, commit, self.cfg.tap_width),
        )?;
        self.draft.drafter.note_stage(item.d.skip.take_stats());
        let Some((d_old, use_pending)) = staged else {
            if fits && avail > 0 && crate::is_lead(&*self.core.target) {
                SpecStats::record_skip();
            }
            item.seq.drafts.clear();
            item.d.last_lp = None;
            return Ok(None);
        };
        Ok(Some(DFlashJob {
            active_idx: idx,
            slot: item.seq.slot,
            d_old,
            d_new,
            anchor: item.seq.anchor,
            tap_row_off: off,
            commit,
            avail,
            use_pending,
            gumbel: item.seq.sampler.gumbel_key(0),
        }))
    }

    fn stage_skipped_taps(
        &mut self,
        idx: usize,
        old_start: usize,
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (off, commit): (usize, usize),
    ) -> Result<(), Error> {
        let (_, fits) = self.sync_d_base(idx, old_start);
        let item = &mut self.active[idx];
        item.d.skip.state.step(SkipEvent::Hold);
        if !self.core.draft_off && fits && commit > 0 {
            item.d.skip.staged.push_slice(
                self.draft.drafter.runner_mut(),
                self.core.target.runner(),
                raw_taps,
                cached_host,
                (off, commit, self.cfg.tap_width),
            )?;
            self.draft.drafter.note_stage(item.d.skip.take_stats());
        } else {
            item.d.skip.staged.release(self.draft.drafter.runner_mut());
        }
        item.seq.drafts.clear();
        item.d.last_lp = None;
        Ok(())
    }

    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error> {
        let Some((i, rows, take_n)) = self.active.iter().enumerate().find_map(|(i, s)| {
            let cap = q_cap.min(
                self.core
                    .target
                    .bounded_chunk_cap(s.seq.slot)
                    .unwrap_or(usize::MAX),
            );
            long_queue_rows(&s.seq, cap).map(|(r, n)| (i, r, n))
        }) else {
            return Ok(false);
        };
        let s = &self.active[i].seq;
        let (slot, old_start, old_anchor) = (s.slot, s.start, s.anchor);
        self.ensure_pages(&rows)?;
        let taps = self.core.target.step_taps_only(&rows)?;
        let item = &mut self.active[i];
        let chunk = item.seq.guided.as_mut().expect("queue").drain_front(take_n);
        (item.seq.start, item.seq.anchor) = (old_start + take_n, chunk[take_n - 1]);
        item.seq.history.push(old_anchor);
        item.seq.history.extend_from_slice(&chunk[..take_n - 1]);
        item.d.peak_rows = item.d.peak_rows.max(item.seq.start);
        item.rates.scan(self.cfg.adaptive.tokens(), &chunk);
        let end = item.seq.start;
        self.save_prefill_snap(slot, end, end)?;
        self.draft.drafter.ttt.clear_cached([slot]);
        self.stage_skipped_taps(i, old_start, &taps, &mut None, (0, take_n))?;
        Ok(true)
    }

    /// Extends Pass-1 drafts via batched Entry-1 cached-KV chaining.
    pub(super) fn chain_draft_blocks(
        &mut self,
        jobs: &[DFlashJob],
        raw: &mut [(Vec<u32>, Option<Vec<f32>>)],
    ) -> Result<(), Error> {
        let [chain, conf_pct, refill_flag] = self.draft.chain_cfg;
        let drafter = &mut *self.draft.drafter;
        if chain <= 1 || !drafter.has_cached() || drafter.ttt_enabled() || jobs.is_empty() {
            return Ok(());
        }
        let (block, draft_ctx) = (self.draft.block, self.draft.draft_ctx);
        let max_k = self.cfg.spec_len.max_k().min(drafter.draft_k() * chain);
        let thresh = (conf_pct as f32 / 100.0).clamp(0.0, 1.0);
        let refill = refill_flag != 0;
        for _pass in 1..chain {
            let mut flags = vec![0u8; jobs.len()];
            for (idx, (job, (toks, lp))) in jobs.iter().zip(raw.iter()).enumerate() {
                let len = toks.len();
                let room = job.avail.min(max_k);
                let fits = job.gumbel.is_none()
                    && len > 0
                    && len < room
                    && job.d_new + len + block <= draft_ctx;
                if !fits {
                    continue;
                }
                let ok = if thresh <= 0.0 {
                    true
                } else if let Some(lps) = lp {
                    let sum: f32 = lps.iter().copied().sum();
                    sum.is_finite() && sum.exp() >= thresh
                } else {
                    false
                };
                if ok {
                    flags[idx] = 1;
                }
            }
            let agreed = drafter.agree_chain_flags(&flags)?;
            let picks: Vec<usize> = agreed
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f != 0).then_some(i))
                .collect();
            if picks.is_empty() {
                break;
            }
            if refill {
                let mut ref_seeds: Vec<Vec<u32>> = Vec::with_capacity(picks.len());
                for &i in &picks {
                    let toks = &raw[i].0;
                    let take = toks.len().min(block);
                    ref_seeds.push(toks[toks.len() - take..].to_vec());
                }
                let ref_blocks: Vec<(u32, usize, &[u32])> = picks
                    .iter()
                    .zip(&ref_seeds)
                    .map(|(&i, seed)| {
                        let start = jobs[i].d_new + raw[i].0.len() - seed.len() + 1;
                        (jobs[i].slot, start, seed.as_slice())
                    })
                    .collect();
                let _ = drafter.run_cached_blocks(&ref_blocks, Wants::NONE, &[])?;
            }
            let seeds: Vec<[u32; 1]> = picks
                .iter()
                .map(|&i| [*raw[i].0.last().expect("non-empty")])
                .collect();
            let blocks: Vec<(u32, usize, &[u32])> = picks
                .iter()
                .zip(&seeds)
                .map(|(&i, seed)| {
                    (
                        jobs[i].slot,
                        jobs[i].d_new + raw[i].0.len(),
                        seed.as_slice(),
                    )
                })
                .collect();
            let wants = drafter.cached_wants_for(false, true);
            let gumbels = vec![None; picks.len()];
            let ext = drafter.run_cached_blocks(&blocks, wants, &gumbels)?;
            for (&i, (more_toks, more_lp)) in picks.iter().zip(ext) {
                let room = jobs[i].avail.min(max_k);
                let take = more_toks.len().min(room.saturating_sub(raw[i].0.len()));
                raw[i].0.extend_from_slice(&more_toks[..take]);
                if let (Some(dst), Some(src)) = (&mut raw[i].1, more_lp) {
                    dst.extend_from_slice(&src[..take.min(src.len())]);
                } else {
                    raw[i].1 = None;
                }
            }
        }
        Ok(())
    }

    /// Runs verify and draft for batches with guided slots.
    pub(super) fn verify_and_draft_guided(&mut self) -> Result<(), Error> {
        let max_ctx = self.core.max_ctx;
        let ring_cap = self
            .core
            .target
            .knob("kv", "ring_chunk")
            .unwrap_or(tessera_lower::RING_CHUNK);
        let cap = self.core.prefill_chunk.min(ring_cap).min(max_ctx);
        let q_cap = (cap / self.active.len().max(1)).saturating_sub(1).max(1);
        if self.drain_long_queue(q_cap)? || self.active.is_empty() {
            return Ok(());
        }
        for s in &mut self.active {
            if let Some(bcap) = self.core.target.bounded_chunk_cap(s.seq.slot) {
                s.seq.drafts.truncate(bcap.saturating_sub(1));
            }
        }
        let (batch, head) = sync_batch_plan(self.core.target, &self.active, max_ctx, |s| &s.seq)?;
        self.ensure_pages(&batch.rows)?;
        let (s_count, any_spec) = (
            self.active.len(),
            batch.plans.iter().any(|p| p.plan.has_spec()),
        );
        let bounded = self.core.target.bounded_c_max().is_some();
        let peek = self.exact_reuse() || ((self.core.target.stateful() || bounded) && any_spec);
        let t0 = Instant::now();
        let mut run = run_guided_head(self.core.target, &batch, head, peek)?;
        let (ranked, rank) = (self.core.target.rank().is_some(), self.core.target.rank());
        let rule = KeepRule::taken(ranked);
        let settled = settle_batch(
            self.core.target,
            &batch,
            &mut run,
            &mut self.active,
            (max_ctx, true, &mut self.core.hash),
            rule,
            |s| &mut s.seq,
        )?;
        let (mut jobs, mut finished) = (Vec::with_capacity(s_count), vec![false; s_count]);
        let (mut keep, mut cached_host) = (vec![false; batch.rows.len()], None);
        for (i, (gv, (v, can_spec))) in batch.plans.iter().zip(settled).enumerate() {
            let item = &mut self.active[i];
            let (off, k, old_start, old_anchor) = (v.off, v.k, v.old_start, v.old_anchor);
            let (fin, commit, committed) = (v.fin, 1 + v.accepted, &v.committed);
            v.mark(&mut keep);
            let tally = (gv.plan.spec_count(), gv.plan.spec_accepted(v.accepted));
            let lp = item.d.last_lp.as_deref();
            let observe = lp.is_some() || item.spec.allow_zero();
            let trackers = (&mut item.seq, &mut item.rates, &mut item.spec);
            let (df_k, df_acc) = observe_verified(
                &mut self.cfg.adaptive,
                trackers,
                tally,
                (observe, lp),
                committed,
            );
            item.d.peak_rows = item.d.peak_rows.max(old_start + 1 + k);
            let slot = item.seq.slot;
            if fin {
                finished[i] = true;
                continue;
            }
            if self.draft.drafter.ttt.active() {
                if df_k > 0 && !gv.plan.forced.iter().any(|&f| f) {
                    self.draft
                        .drafter
                        .ttt
                        .observe_batch(slot, old_anchor, committed, df_k, None, rank);
                } else {
                    self.draft.drafter.ttt.clear_cached([slot]);
                }
            }
            if !can_spec {
                self.stage_skipped_taps(
                    i,
                    old_start,
                    &run.raw_taps,
                    &mut cached_host,
                    (off, commit),
                )?;
            } else {
                jobs.extend(self.queue_draft_job(
                    i,
                    (old_start, off, commit),
                    (df_k, df_acc),
                    &run.raw_taps,
                    &mut cached_host,
                )?);
            }
        }
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
        if any_spec && crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        self.end_round(RoundEnd {
            rows: batch.rows.len(),
            started: t0,
            verify_ms,
            jobs,
            taps: &run.raw_taps,
            host: cached_host,
            finished: &finished,
        })
    }
}
