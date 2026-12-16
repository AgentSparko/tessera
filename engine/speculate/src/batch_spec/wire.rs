//! Wire codec and rank loop for batched speculative rounds.

use super::tuned::Policy;
use super::{Admitted, retire_from};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::solo::decode_told;
use crate::spec_len::SpecLen;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Kept, Request, Sink, queue_request};
use tessera_models::dflash_ttt::TttState;
use tessera_run::Error as RunError;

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
    pub fn submit(&mut self, request: Request, sink: Sink) {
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

    /// Resizes target and peer pools, rolling back on failure.
    fn try_resize_pool(&mut self, want: usize, cur: usize, run: bool) -> Result<bool, Error> {
        let (tr, pr) = if run {
            let tr = self.core.target.resize_kv_pool(want);
            let pr = tr
                .as_ref()
                .ok()
                .filter(|&&g| g == want)
                .map(|_| self.draft.resize_peer(want));
            (Some(tr), pr)
        } else {
            (None, None)
        };
        let ok = !run
            || pr
                .as_ref()
                .is_some_and(|r| r.as_ref().is_ok_and(|&g| g >= want));
        if self.core.target.sync_min(usize::from(ok))? > 0 {
            return Ok(true);
        }
        if run && cur > 0 {
            if tr.is_some_and(|r| r.is_ok_and(|g| g != cur)) {
                let _ = self.core.target.resize_kv_pool(cur);
            }
            if let Some(Ok(g)) = pr
                && g != cur
            {
                let _ = self.draft.resize_peer(cur);
            }
        }
        Ok(false)
    }

    fn sync_pool(
        &mut self,
        want: usize,
        before: usize,
        follower: bool,
        admitted: &[Admitted],
    ) -> Result<(), Error> {
        if want == 0 || self.core.target.rank().is_none() {
            return Ok(());
        }
        let cur = usize::from(follower) * self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        if self.try_resize_pool(want, cur, follower && want > cur)? {
            if follower
                && want > cur
                && let Some(kept) = &mut self.core.kept
            {
                kept.expand(want);
            }
            return Ok(());
        }
        if !follower {
            for a in admitted {
                self.core.retire(a.slot, Vec::new(), None);
            }
            if before > 0 && self.core.kept.as_mut().is_some_and(|k| k.shrink(before)) {
                let _ = self.core.target.resize_kv_pool(before);
                let _ = self.draft.resize_peer(before);
            }
        }
        Err(Error::Kept(tessera_kv::Error::NoRoom(want)))
    }

    fn shrink_idle(&mut self) -> Result<(), Error> {
        let idle = self.active.is_empty() && self.prefilling.is_empty() && self.draft.parked() == 0;
        if self.core.target.lanes().is_none() || !idle {
            return Ok(());
        }
        let (min, cap) = (self.core.target.min_pool_pages(), u32::MAX as usize);
        let floor = cap - self.core.target.sync_min(cap.saturating_sub(min))?;
        let keep = self.core.pool[1];
        let want = self.core.waiting.is_empty()
            && self
                .core
                .kept
                .as_ref()
                .is_some_and(|k| k.oversized(floor, keep));
        if self.core.target.sync_min(usize::from(want))? == 0 {
            return Ok(());
        }
        let cur = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        if self.try_resize_pool(floor, cur, true)?
            && let Some(kept) = &mut self.core.kept
        {
            kept.shrink(floor);
        }
        Ok(())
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
        let before = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        let admitted = if cancelled.is_empty() {
            D::admit_local(self, busy)
        } else {
            Vec::new()
        };
        let after = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        let sync_pool = usize::from(after > before) * after;
        let timing = D::take_timing(self);
        let ttt = self.draft.ttt().map_or_else(Vec::new, TttState::take_wire);
        let spec = std::mem::take(&mut self.cfg.spec_sync).then(|| self.cfg.spec_len.clone());
        let (hash, policy) = (self.core.hash, Policy::of(self));
        let target = &mut self.core.target;
        admitted
            .iter()
            .for_each(|a| target.set_slot_visual(a.slot, a.request.visual.clone()));
        if target.rank().is_some() {
            let meta = (timing, policy, &ttt[..], spec.as_ref());
            let msg = encode_round((hash, sync_pool), (&cancelled, &admitted), meta);
            let _ = target.told(&msg)?;
        }
        self.sync_pool(sync_pool, before, false, &admitted)?;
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
            let Some(((want_hash, sync_pool), cancelled, admitted, timing, policy, ttt, spec)) =
                decode_told(&told, decode_round)?
            else {
                return Ok(());
            };
            if want_hash != self.core.hash {
                return Err(RunError::OutputsDisagree.into());
            }
            policy.set(self);
            if let Some(sl) = spec {
                D::sync_spec(self, sl);
            }
            self.sync_pool(sync_pool, 0, true, &[])?;
            self.apply_round(timing, &ttt, &cancelled);
            self.run_round(admitted, true)?;
            self.shrink_idle()?;
        }
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub(crate) type RoundMeta<'a> = (Option<(u32, f64)>, Policy, &'a [u8], Option<&'a SpecLen>);

pub(crate) fn encode_round(
    (hash, sync_pool): (u32, usize),
    (cancelled, admitted): (&[u32], &[Admitted]),
    (timing, policy, ttt, spec): RoundMeta<'_>,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG).u32(hash).u32(sync_pool as u32);
    w.u32s(cancelled).u32(admitted.len() as u32);
    for a in admitted {
        let g = u32::from(a.guided);
        w.u32(a.slot).u32(a.adopt.skip as u32).u32(g);
        a.request.encode(&mut w);
    }
    match timing {
        Some((rows, ms)) => w.u32(1).u32(rows).f64(ms),
        None => w.u32(0),
    };
    policy.encode(&mut w);
    if !ttt.is_empty() || spec.is_some() {
        w.bytes(ttt);
    }
    if let Some(s) = spec {
        s.encode(&mut w);
    }
    w.0
}

pub(crate) type DecodedRound = (
    (u32, usize),
    Vec<u32>,
    Vec<Admitted>,
    Option<(u32, f64)>,
    Policy,
    Vec<u8>,
    Option<SpecLen>,
);

pub(crate) fn decode_round(bytes: &[u8]) -> Option<DecodedRound> {
    let mut r = Reader(bytes);
    if r.u32()? != BATCH_STEP_TAG {
        return None;
    }
    let (hash, sync_pool, cancelled, n) =
        (r.u32()?, r.u32()? as usize, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n);
    for _ in 0..n {
        let (slot, skip, guided) = (r.u32()?, r.u32()? as usize, r.u32()? != 0);
        let (adopt, request) = (ExactAdopt::plain(slot, skip), Request::decode(&mut r)?);
        admitted.push(Admitted {
            slot,
            adopt,
            request,
            sink: None,
            guided,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(&mut r)?;
    let ttt = match r.0.is_empty() {
        true => Vec::new(),
        false => r.bytes()?.to_vec(),
    };
    let spec = match r.0.is_empty() {
        true => None,
        false => Some(SpecLen::decode(&mut r)?),
    };
    r.0.is_empty().then_some((
        (hash, sync_pool),
        cancelled,
        admitted,
        timing,
        policy,
        ttt,
        spec,
    ))
}
