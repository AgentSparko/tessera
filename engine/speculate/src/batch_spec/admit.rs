//! Whether a batch takes one more request.

use super::{Admitted, BatchMtp, PrefillPhase, PrefillSeq, SeqMode, notify_kept};
use crate::batch_dual::grow_admit_pool;
use tessera_engine_hooks::{CoalesceCfg, CoalesceLeader, Error, Kept, pick_waiting};
pub(crate) use tessera_speculate_core::admit::{Admit, Ask, Headroom};
use tessera_speculate_core::follow::{replay_mtp_admit, sync_adopt};
use tessera_speculate_core::mode::Mode;

impl BatchMtp<'_> {
    /// Admits waiting requests, coalescing shared cold prefixes.
    pub(crate) fn admit_coalesced(&mut self) -> Result<Vec<Admitted>, Error> {
        if self.active.iter().any(|s| s.seq.cancelled) || self.has_paused() || self.has_sliced() {
            return Ok(Vec::new());
        }
        self.draft.evicted.clear();
        let mut out: Vec<Admitted> = Vec::new();
        let (reuse, exact) = (self.can_reuse(), self.exact());
        let t = &*self.core.target;
        let (paged, st) = (t.lanes().is_some(), t.stateful());
        let on =
            reuse && paged && self.draft.dual.is_none() && t.rank().is_none() && (!st || exact);
        let (mut start, mut pregrow) = (0, true);
        while start < self.core.waiting.len() {
            let busy = !self.active.is_empty() || !self.prefilling.is_empty() || !out.is_empty();
            let mut ls = Vec::new();
            let tgt = &self.core.target;
            for s in &self.prefilling {
                if on
                    && matches!(s.d.phase, PrefillPhase::Fresh | PrefillPhase::Sliced(_))
                    && !tgt.has_slot_visual(s.slot)
                {
                    let (t, sn) = (&s.request.tokens, Some(self.draft.snaps.track(s.slot)));
                    let d = (t.len(), s.pos, s.d.mtp_valid);
                    ls.push(CoalesceLeader::of(s.slot, t, d, sn));
                }
            }
            for a in &out {
                if on && a.request.visual.is_none() {
                    let (t, k) = (&a.request.tokens, a.adopt.skip);
                    ls.push(CoalesceLeader::of(a.slot, t, (t.len(), k, k), None));
                }
            }
            for s in &self.active {
                let a = &s.seq;
                if on && !matches!(s.d.mode, SeqMode::Solo(_)) && !tgt.has_slot_visual(a.slot) {
                    let d = (a.request.tokens.len(), a.start, s.d.mtp_valid);
                    let sn = Some(self.draft.snaps.track(a.slot));
                    ls.push(CoalesceLeader::of(a.slot, &a.history, d, sn).fixed());
                }
            }
            let cfg = CoalesceCfg::mtp(on, exact, st)
                .with_pregrow(pregrow)
                .with_visual_reuse(self.core.visual_reuse);
            let (c, cuts) = (&mut self.core, &mut self.draft.coalesce_cuts);
            let q = (c.kept.as_mut(), &mut c.free, &c.waiting, start);
            let mut ok = |pool, ex| !paged || c.admit.admit(Ask::of(pool, busy, ex));
            let (picked, need) = pick_waiting(q, &ls, cuts, cfg, reuse, &mut ok);
            let Some((idx, ad, _)) = picked else {
                if need > 0 && pregrow && out.is_empty() {
                    grow_admit_pool(&mut self.core, self.draft.drafter, need, !busy)?;
                    pregrow = false;
                    continue;
                }
                break;
            };
            if self.draft.marks.is_some()
                && let Some(ev) = self.core.kept.as_mut().and_then(Kept::take_evicted)
            {
                self.draft.evicted.push(ev);
            }
            self.draft.coalesce_cuts[ad.slot as usize].clear();
            out.push(self.core.pop_admitted(idx, ad.slot, ad));
            (start, pregrow) = (idx, true);
        }
        Ok(out)
    }

    /// Starts prefill for `admitted`. Retires all on error.
    pub(super) fn admit_all(
        &mut self,
        admitted: Vec<Admitted>,
        follower: bool,
    ) -> Result<(), Error> {
        if let Err(e) = self.join() {
            for r in admitted.into_iter().filter(|_| !follower) {
                self.core.retire(r.slot, Vec::new(), None);
            }
            return Err(e);
        }
        let solo_admit = self.draft.dual.is_some()
            && !self.can_batch_dflash()
            && self.draft.mode.solo(self.flight(), admitted.len());
        let (can_reuse, exact) = (self.can_reuse(), self.exact());
        let mut evicted = std::mem::take(&mut self.draft.evicted);
        let mut pending = admitted.into_iter();
        // Early answers retire after every restore reads its source.
        let mut done = Vec::new();
        while let Some(mut item) = pending.next() {
            let reuse = can_reuse
                && !self.core.target.has_slot_visual(item.slot)
                && item.request.prompt_logprobs.is_none();
            let mut owned = !follower;
            let res =
                if (item.guided || item.request.guide.is_some() || item.request.min_tokens > 0)
                    && self.draft.dual.is_some()
                {
                    Err(Error::Guided)
                } else {
                    replay_mtp_admit(
                        self.core.kept.as_mut(),
                        self.core.target,
                        (item.slot, &item.request.tokens, item.adopt.skip),
                        (follower, reuse, exact),
                    )
                    .and_then(|r| {
                        if let Some(r) = r {
                            item.adopt = r;
                        }
                        owned = true;
                        let (t, mut ad) = (&item.request.tokens, std::mem::take(&mut item.adopt));
                        let ev = evicted
                            .iter()
                            .position(|(s, _)| *s == item.slot)
                            .map(|i| evicted.swap_remove(i));
                        self.load_mark(item.slot, t, reuse, ev, &mut ad)?;
                        let s = self.restore_store_mtp(item.slot, t, ad.skip, reuse)?;
                        let r = (self.draft.snaps).adopt(self.core.target, item.slot, ad, &t[..s]);
                        sync_adopt(self.core.target, r).map(|()| s)
                    })
                };
            let skip = match res {
                Ok(s) => s,
                Err(e) => {
                    let _ = self.draft.snaps.take(item.slot);
                    done.into_iter()
                        .for_each(|s| self.core.drop_admit(s, follower));
                    if owned {
                        self.core.drop_admit(item.slot, follower);
                    }
                    for r in pending.filter(|_| !follower) {
                        self.core.retire(r.slot, Vec::new(), None);
                    }
                    return Err(e);
                }
            };
            notify_kept(&mut item.sink, skip);
            let (guided, sampler, emitted, cancelled, early) = match crate::guided_wire::sync_admit(
                self.core.target,
                item.guided,
                &mut item.request,
                &mut item.sink,
                self.core.max_ctx,
            ) {
                Ok(g) => g,
                Err(e) => {
                    let _ = self.draft.snaps.take(item.slot);
                    done.into_iter()
                        .for_each(|s| self.core.drop_admit(s, follower));
                    self.core.drop_admit(item.slot, follower);
                    for r in pending.filter(|_| !follower) {
                        self.core.retire(r.slot, Vec::new(), None);
                    }
                    return Err(e);
                }
            };
            if early.is_some() || (self.core.target.rank().is_none() && cancelled) {
                done.push(item.slot);
                continue;
            }
            let n = item.request.tokens.len();
            let item_solo = solo_admit && guided.is_none();
            let win = item_solo
                .then(|| self.draft.dual.as_ref()?.dflash.sliding_window())
                .flatten();
            let drop_before = if item_solo {
                win.map_or(skip, |w| n.saturating_sub(w).max(skip))
            } else if self.can_batch_dflash() {
                skip + self.initial_df_base(n.saturating_sub(skip))
            } else {
                skip
            };
            let marks = self.plan_marks(item.slot, &item.request.tokens, skip, &item.request);
            let mut seq = PrefillSeq::fresh(
                item.slot,
                item.request,
                item.sink,
                (skip, drop_before),
                if item_solo {
                    PrefillPhase::SoloDual
                } else {
                    PrefillPhase::Fresh
                },
            );
            seq.d.marks = marks;
            seq.d.sampler = guided.is_some().then_some(sampler);
            seq.d.guided = guided;
            seq.d.emitted = emitted;
            seq.d.cancelled = cancelled;
            self.prefilling.push_back(seq);
        }
        for slot in done {
            self.retire_slot(slot, Vec::new(), 0);
        }
        Ok(())
    }
}
