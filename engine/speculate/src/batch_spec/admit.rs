//! Whether a batch takes one more request.

use super::{Admitted, BatchMtp, PrefillPhase, SeqMode};
use tessera_engine_hooks::{CoalesceCfg, CoalesceLeader, pick_waiting};
pub(crate) use tessera_speculate_core::admit::{Admit, Ask, Headroom};

impl BatchMtp<'_> {
    /// Admits waiting requests, coalescing shared cold prefixes.
    pub(crate) fn admit_coalesced(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.seq.cancelled) || self.has_paused() || self.has_sliced() {
            return Vec::new();
        }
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
                if need > 0 && pregrow {
                    let _ = self.grow_kv_pool(need, false);
                    pregrow = false;
                    continue;
                }
                break;
            };
            self.draft.coalesce_cuts[ad.slot as usize].clear();
            out.push(self.core.pop_admitted(idx, ad.slot, ad));
            (start, pregrow) = (idx, true);
        }
        out
    }
}
