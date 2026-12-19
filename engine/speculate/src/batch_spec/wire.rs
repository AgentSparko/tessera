//! Wire codec and rank loop for batched speculative rounds.

use super::tuned::{policy_of, policy_set};
use super::{Admitted, retire_from};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::spec_len::SpecLen;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Event, Reason, Request, Sink, queue_request};
use tessera_speculate_core::dflash_ttt::TttState;
use tessera_speculate_core::follow::decode_told;
pub(super) use tessera_speculate_core::follow::{bad_markers, clamp_ranked_req};
pub(crate) use tessera_speculate_core::follow::{
    check_grow_agree, check_step_agree, encode_grow, visual_delta,
};
use tessera_speculate_core::pool::{WireMsg, decode_msg, encode_round};

impl<'a, D: SlotDraft<'a>> Round<'a, D> {
    /// Retains finished slots for reuse. Gives whether reuse is on.
    pub fn reuse(&mut self) -> bool {
        if !self.draft.reuses() {
            return false;
        }
        let slots = self.core.target.slots().min(self.draft.slots());
        self.reuse = self.core.reuse(slots);
        self.reuse
    }

    /// Sets the maximum prompt rows per prefill step.
    pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
        self.core.prefill_chunk = rows.max(1);
        self
    }

    /// Queues an answer. Unfit requests finish at once.
    pub fn submit(&mut self, mut request: Request, mut sink: Sink) {
        if bad_markers(&request) {
            let _ = sink(Event::Done(Reason::Guide));
            return;
        }
        if self.core.target.rank().is_some() {
            clamp_ranked_req(&mut request);
        }
        queue_request(&mut self.core.waiting, self.core.max_ctx, request, sink);
        let counts = self.counts();
        self.core.load.set(counts, 0);
    }

    /// Whether any answer is waiting, prefilling, decoding, or paused.
    pub fn busy(&self) -> bool {
        self.counts() != (0, 0)
    }

    fn counts(&self) -> (usize, usize) {
        let running = self.active.len() + self.prefilling.len();
        (running, self.core.waiting.len() + self.draft.parked())
    }

    /// Applies the timing, TTT deltas and cancels of one round.
    fn apply_round(&mut self, timing: Option<(u32, f64)>, ttt: &[u8], cancelled: &[u32]) {
        D::timing(self, timing);
        if let Some(t) = self.draft.ttt() {
            t.apply_wire(ttt);
        }
        for s in retire_from(&mut self.active, cancelled, |s| s.seq.slot) {
            D::retire(self, s);
        }
        while let Some(i) = self
            .prefilling
            .iter()
            .position(|p| cancelled.contains(&p.slot))
        {
            let p = self.prefilling.remove(i).expect("prefill seq");
            D::retire_prefill(self, p);
        }
    }

    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        let res = self.exec_round(admitted, follower);
        if res.is_err() {
            D::abort(self);
        }
        res
    }

    /// Starts or flushes dynamic profiling on the target engine.
    pub fn settle(&mut self) -> Result<(), Error> {
        self.core.target.settle()
    }

    fn step_admit_valid(&self, admitted: &[Admitted], cancelled: &[u32]) -> bool {
        let slots = self.core.target.slots().min(self.draft.slots());
        if cancelled.iter().any(|&s| (s as usize) >= slots) {
            return false;
        }
        let mut seen = vec![false; slots];
        for s in &self.active {
            if !cancelled.contains(&s.seq.slot) && (s.seq.slot as usize) < slots {
                seen[s.seq.slot as usize] = true;
            }
        }
        for p in &self.prefilling {
            if !cancelled.contains(&p.slot) && (p.slot as usize) < slots {
                seen[p.slot as usize] = true;
            }
        }
        for a in admitted {
            let idx = a.slot as usize;
            if idx >= slots
                || seen[idx]
                || a.request.tokens.is_empty()
                || a.request.tokens.len() > self.core.max_ctx
                || a.adopt.skip >= a.request.tokens.len()
            {
                return false;
            }
            seen[idx] = true;
        }
        true
    }

    fn shrink_idle(&mut self) -> Result<(), Error> {
        if !self.active.is_empty() || !self.prefilling.is_empty() || self.draft.parked() > 0 {
            return Ok(());
        }
        D::shrink_pool(self)
    }

    /// Runs one round: admit, prefill, verify, and draft.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.core.target.settle()?;
        self.core.waiting.retain(|(req, _)| !req.is_cancelled());
        if self.core.target.rank().is_none() {
            D::drop_parked(self);
        }
        if self.counts() == (0, 0) {
            self.core.load.set((0, 0), 0);
            return Ok(false);
        }
        let ranked = self.core.target.rank().is_some();
        let canon = if ranked && self.cfg.spec_sync {
            let mut w = Writer(Vec::new());
            self.cfg.spec_len.encode(&mut w);
            Some(SpecLen::decode(&mut Reader(&w.0)).ok_or(Error::Wire)?)
        } else {
            None
        };
        let act = self
            .active
            .iter()
            .filter(|s| s.seq.cancelled || s.seq.request.is_cancelled())
            .map(|s| s.seq.slot);
        let pre = self
            .prefilling
            .iter()
            .filter(|p| D::prefill_cancelled(p))
            .map(|p| p.slot);
        let cancelled: Vec<u32> = act.chain(pre).collect();
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let admitted = match cancelled.is_empty() {
            true => D::admit_local(self, busy)?,
            false => Vec::new(),
        };
        let timing = D::take_timing(self);
        let ttt = self.draft.ttt().map_or_else(Vec::new, TttState::take_wire);
        self.cfg.spec_sync = false;
        let spec = canon.map(|c| (c, self.cfg.adaptive.tokens().clone()));
        let (hash, policy) = (self.core.hash, policy_of(self));
        for a in &admitted {
            self.core
                .target
                .set_slot_visual(a.slot, a.request.visual.clone());
        }
        if ranked {
            let msg = encode_round(
                hash,
                &cancelled,
                &admitted,
                timing,
                policy,
                &ttt,
                spec.as_ref().map(|(s, t)| (s, t)),
            );
            let sent = self
                .core
                .target
                .told(&msg)
                .and_then(|_| check_step_agree(&mut *self.core.target, true, self.reuse));
            if let Err(err) = sent {
                for a in admitted {
                    self.core.retire(a.slot, Vec::new(), None);
                }
                return Err(err);
            }
        }
        if let Some((canon, tokens)) = spec {
            self.cfg.adaptive.set_tokens(tokens);
            D::sync_spec(self, canon);
        }
        self.apply_round(timing, &ttt, &cancelled);
        self.core.load.set(self.counts(), admitted.len());
        let res = self.run_round(admitted, false);
        self.core.load.set(self.counts(), 0);
        res?;
        self.shrink_idle()?;
        self.core.target.settle()?;
        Ok(true)
    }

    /// Follower rank loop executing rank 0's batched rounds.
    pub fn follow(&mut self) -> Result<(), Error> {
        loop {
            let target = &mut self.core.target;
            let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            let Some(told) = target.told(&mine)? else {
                return Ok(());
            };
            let msg = match decode_told(&told, decode_msg) {
                Ok(Some(msg)) => msg,
                Ok(None) => return Ok(()),
                Err(err) => {
                    let _ = target.sync_min(0)?;
                    return Err(err);
                }
            };
            match msg {
                WireMsg::Grow {
                    need,
                    pct,
                    required,
                } => {
                    check_grow_agree(&mut *self.core.target, required)?;
                    self.core.pool[0] = pct;
                    D::grow_pool(self, need, required)?;
                }
                WireMsg::Step(step) => {
                    let (want_hash, cancelled, admitted, timing, policy, ttt, spec) = *step;
                    if !self.step_admit_valid(&admitted, &cancelled) {
                        let _ = self.core.target.sync_min(0)?;
                        return Err(Error::Wire);
                    }
                    check_step_agree(
                        &mut *self.core.target,
                        want_hash == self.core.hash,
                        self.reuse,
                    )?;
                    policy_set(policy, self);
                    if let Some((sl, tokens)) = spec {
                        self.cfg.adaptive.set_tokens(tokens);
                        D::sync_spec(self, sl);
                    }
                    self.apply_round(timing, &ttt, &cancelled);
                    self.run_round(admitted, true)?;
                    self.shrink_idle()?;
                }
            }
        }
    }
}
