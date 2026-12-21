//! Single-active-slot tree-mask verification inside `BatchDFlash`.

use super::{DFlash, DFlashJob, DFlashTaps};
use crate::batch_dual::round::{Round, RoundEnd};
use crate::batch_dual::{ChunkTaps, observe_verified};
use crate::batch_spec::{KeepRule, commit_of};
use crate::spec_len::{BatchSkip, SpecStats};
use crate::spec_loop::span;
use std::time::Instant;
use tessera_engine_hooks::{Error, Pick, TapsBuf, VerifyOut};
use tessera_speculate_tree::{
    TreeConfig, align_tree_budget, build_lattice_tree, verify_greedy, verify_sampled,
};

impl<'a> Round<'a, DFlash<'a>> {
    /// Clears pending speculative trees across active slots.
    pub(super) fn clear_pending_trees(&mut self) {
        for s in &mut self.active {
            s.d.pending_tree = None;
        }
    }

    /// Runs solo tree drafting when eligible, else clears pending trees.
    pub(super) fn try_draft_tree(
        &mut self,
        jobs: &[DFlashJob],
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<Option<f64>, Error> {
        let dead = finished.map_or(0, |f| f.iter().filter(|&&b| b).count());
        let live = self.active.len().saturating_sub(dead);
        if let Some(tcfg) = self.can_tree_draft(jobs, live) {
            return Ok(Some(self.draft_tree_solo(
                &jobs[0],
                tcfg,
                raw_taps,
                cached_host.take(),
                finished,
            )?));
        }
        for job in jobs {
            self.active[job.active_idx].d.pending_tree = None;
        }
        Ok(None)
    }

    /// Returns tree config when one unguided slot can tree-draft.
    fn can_tree_draft(&self, jobs: &[DFlashJob], live: usize) -> Option<TreeConfig> {
        let tcfg = self.draft.tree?;
        if tcfg.budget < 2
            || live != 1
            || jobs.len() != 1
            || !self.core.target.has_tree_verify()
            || !self.draft.drafter.has_lattice()
        {
            return None;
        }
        let item = &self.active[jobs[0].active_idx];
        if item.seq.guided.is_some() || item.seq.request.min_tokens != 0 {
            return None;
        }
        Some(tcfg)
    }

    /// Runs one lattice draft and attaches a `SpecTree`.
    fn draft_tree_solo(
        &mut self,
        job: &DFlashJob,
        tcfg: TreeConfig,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<f64, Error> {
        let t0 = Instant::now();
        let (tap_w, drafter) = (self.cfg.tap_width, &mut *self.draft.drafter);
        let raw_dev = matches!(raw_taps, TapsBuf::Device { .. });
        let all_dev = if job.use_pending {
            self.active[job.active_idx].d.skip.staged.is_device()
        } else {
            raw_dev
        };
        if !all_dev && job.use_pending {
            let it = &mut self.active[job.active_idx];
            if it.d.skip.staged.is_device() {
                it.d.skip.staged.drain_host(drafter.runner_mut(), tap_w)?;
                drafter.note_stage(it.d.skip.take_stats());
            }
        }
        let need_host = !all_dev && !job.use_pending;
        let host = BatchSkip::host_taps(need_host, raw_taps, cached_host, self.core.target.runner())?;
        let mut taps = DFlashTaps {
            host,
            active: &mut self.active,
            raw: raw_taps,
            tap_w,
            target: self.core.target,
        };
        let wants = drafter.draft_wants_beam(job.gumbel.is_none());
        let outs = loop {
            let tj = taps.tap_job(job);
            match drafter.run_taps_batch(&[tj], wants) {
                Ok(o) => break o,
                Err(e) => {
                    if !taps.retry(drafter, std::slice::from_ref(job))? {
                        return Err(e);
                    }
                }
            }
        };
        let lattice = drafter.read_draft_lattice(&outs)?;
        let linear = drafter.read_draft_coupled(&outs, &[job.gumbel])?;
        let draft_k = drafter.draft_k();
        self.active[job.active_idx]
            .d
            .skip
            .finish_flush(drafter.runner_mut(), job.d_new);
        self.assign_drafts(std::slice::from_ref(job), linear, finished);
        let max_tree = if self.core.target.stateful() { 32 } else { 64 };
        let cap = self
            .core
            .max_ctx
            .saturating_sub(self.active[job.active_idx].seq.start)
            .min(self.core.prefill_chunk)
            .min(max_tree);
        if let Some((k, cands, scores)) = lattice
            && cap >= 2
        {
            let budget = align_tree_budget(tcfg.budget, cap);
            let depth_n = job.avail.min(draft_k).min(tcfg.max_depth);
            if budget >= 2 && depth_n > 0 {
                let cfg = TreeConfig {
                    budget,
                    max_depth: depth_n,
                    ..tcfg
                };
                let tree =
                    build_lattice_tree(job.anchor, k, &cands, &scores, depth_n, job.gumbel, &cfg)
                        .map_err(|_| Error::Rows)?;
                if tree.len() > 1 {
                    let it = &mut self.active[job.active_idx];
                    it.d.pending_tree = Some(tree);
                    it.d.last_lp = None;
                    it.seq.suffix.reset_round();
                    self.draft.drafter.ttt.clear_cached([job.slot]);
                } else {
                    self.active[job.active_idx].d.pending_tree = None;
                }
            }
        }
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_draft_ms(draft_ms);
        }
        Ok(draft_ms)
    }

    /// Runs tree-mask verification for the single active unguided slot.
    pub(super) fn verify_tree_solo(&mut self) -> Result<(), Error> {
        let Some(tree) = self.active[0].d.pending_tree.take() else {
            return self.verify_round();
        };
        let n_nodes = tree.len();
        let (slot, start, room, sampling) = {
            let s = &self.active[0].seq;
            (
                s.slot,
                s.start,
                s.room(self.core.max_ctx),
                !s.request.fast_greedy(),
            )
        };
        let max_nodes = if self.core.target.stateful() { 32 } else { 64 };
        let cap = self
            .core
            .prefill_chunk
            .min(self.core.max_ctx)
            .min(max_nodes);
        let mut tree_rows = Vec::with_capacity(n_nodes);
        let mut local_err = None;
        let vote =
            if n_nodes <= 1 || room == 0 || start + n_nodes > self.core.max_ctx || n_nodes > cap {
                1usize
            } else {
                span(&mut tree_rows, slot, start, tree.tokens().iter().copied());
                // Reserve locally without nested pool-growth collectives before the vote.
                let res = match &mut self.core.kept {
                    Some(kept) => self.core.target.grow_kept(kept, &tree_rows),
                    None => Ok(()),
                };
                match res {
                    Ok(()) => 2,
                    Err(Error::Kept(
                        tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull,
                    )) => 1,
                    Err(e) => {
                        local_err = Some(e);
                        0
                    }
                }
            };
        match self.core.target.sync_min(vote)? {
            0 => return Err(local_err.unwrap_or(Error::RowPlace)),
            1 => return self.verify_round(),
            _ => {}
        }
        let rope_pos: Vec<u32> = tree
            .depths()
            .iter()
            .map(|&d| (start + usize::from(d)) as u32)
            .collect();
        let meta = tree.meta_u32(start as u32);
        let pick = if sampling { Pick::Host } else { Pick::Top };
        let picks = vec![pick; n_nodes];
        let started = Instant::now();
        let cold0 = self.core.target.runner().cold_events();
        let (vout, raw_taps) = self
            .core
            .target
            .step_tree_verify(&tree_rows, &rope_pos, &meta, &picks)?;
        let verify_cold = self.core.target.runner().cold_events() != cold0;
        let (tv, step_lps) = if sampling {
            let VerifyOut::Logits(mut logits, vocab) = vout else {
                return Err(Error::Scores);
            };
            let item = &mut self.active[0];
            let sv = verify_sampled(
                &tree,
                &mut logits,
                vocab,
                &mut item.seq.sampler,
                &[],
                0,
                item.seq.request.logprobs,
            )
            .map_err(|_| Error::Rows)?;
            (sv.verify, sv.logprobs)
        } else {
            let VerifyOut::Ids(ids) = vout else {
                return Err(Error::Scores);
            };
            let tv = verify_greedy(&tree, &ids, 0).map_err(|_| Error::Rows)?;
            (tv, Vec::new())
        };
        let mut sel_taps = raw_taps.select_rows(
            self.core.target.runner(),
            &tv.accepted_indices,
            self.cfg.tap_width,
        )?;
        let mut keep = vec![false; n_nodes];
        for &i in &tv.accepted_indices {
            keep[i] = true;
        }
        self.core.target.commit_rows(&keep)?;
        let moves = tree
            .compact_moves(&tv.accepted_indices, start)
            .map_err(|_| Error::Rows)?;
        if !moves.is_empty() {
            let slots = vec![slot; moves.len()];
            let src: Vec<u32> = moves.iter().map(|&(s, _)| s as u32).collect();
            let dst: Vec<u32> = moves.iter().map(|&(_, d)| d as u32).collect();
            self.core.target.compact_kv(&slots, &src, &dst)?;
        }
        let verify_ms = started.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        let spec_n = tree.max_depth();
        let spec_acc = tv.accepted_tokens.len();
        let ranked = self.core.target.rank().is_some();
        let exact = self.exact_reuse();
        let committed = commit_of(
            &tv.accepted_tokens,
            (spec_acc, tv.bonus),
            &mut self.core.hash,
        );
        let item = &mut self.active[0];
        let v = item.seq.settle(
            (0, spec_n),
            ((spec_acc, tv.bonus, step_lps), committed),
            ((spec_n, spec_acc), None),
            (self.core.max_ctx, KeepRule::block(ranked, exact)),
        );
        item.d.peak_rows = item.d.peak_rows.max(v.old_start + n_nodes);
        let trackers = (&mut item.seq, &mut item.rates, &mut item.spec);
        observe_verified(
            &mut self.cfg.adaptive,
            trackers,
            (spec_n, spec_acc),
            (false, None),
            &v.committed,
        );
        let finished = [v.fin];
        let mut host = None;
        let mut jobs = Vec::with_capacity(1);
        if !v.fin {
            let at = (v.old_start, 0, 1 + v.accepted);
            jobs.extend(self.queue_draft_job(0, at, (spec_n, spec_acc), &sel_taps, &mut host)?);
        }
        self.end_round(RoundEnd {
            rows: n_nodes,
            started,
            verify_ms,
            verify_cold,
            jobs,
            taps: &mut sel_taps,
            host,
            finished: &finished,
        })
    }
}
