//! Wire codec and rank loop for batched speculative rounds.

use super::tuned::Policy;
use super::{Admitted, retire_from};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::solo::decode_told;
use crate::spec_len::SpecLen;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Request, Sink, queue_request};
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

    /// Runs one round: admit, prefill, verify, and draft.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.core.target.settle()?;
        if self.counts() == (0, 0) {
            self.core.load.set((0, 0), 0);
            return Ok(false);
        }
        let cancelled = self.active.iter().filter(|s| s.seq.cancelled);
        let cancelled: Vec<u32> = cancelled.map(|s| s.seq.slot).collect();
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let admitted = match cancelled.is_empty() {
            true => D::admit_local(self, busy),
            false => Vec::new(),
        };
        let timing = D::take_timing(self);
        let ttt = self.draft.ttt().map_or_else(Vec::new, TttState::take_wire);
        let spec = std::mem::take(&mut self.cfg.spec_sync).then(|| self.cfg.spec_len.clone());
        let (hash, policy) = (self.core.hash, Policy::of(self));
        let target = &mut self.core.target;
        for a in &admitted {
            target.set_slot_visual(a.slot, a.request.visual.clone());
        }
        if target.rank().is_some() {
            let msg = encode_round(
                hash,
                &cancelled,
                &admitted,
                timing,
                policy,
                &ttt,
                spec.as_ref(),
            );
            let _ = target.told(&msg)?;
        }
        self.apply_round(timing, &ttt, &cancelled);
        let counts = self.counts();
        self.core.load.set(counts, admitted.len());
        let res = self.run_round(admitted, false);
        let counts = self.counts();
        self.core.load.set(counts, 0);
        res?;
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
            let Some((want_hash, cancelled, admitted, timing, policy, ttt, spec)) =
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
            self.apply_round(timing, &ttt, &cancelled);
            self.run_round(admitted, true)?;
        }
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub(crate) fn encode_round(
    hash: u32,
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Option<(u32, f64)>,
    policy: Policy,
    ttt: &[u8],
    spec: Option<&SpecLen>,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot).u32(a.adopt.skip as u32);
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
    u32,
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
    let (hash, cancelled, n) = (r.u32()?, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n);
    for _ in 0..n {
        let (slot, skip, request) = (r.u32()?, r.u32()? as usize, Request::decode(&mut r)?);
        admitted.push(Admitted {
            slot,
            adopt: ExactAdopt::plain(slot, skip),
            request,
            sink: None,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(&mut r)?;
    let ttt = if r.0.is_empty() {
        Vec::new()
    } else {
        r.bytes()?.to_vec()
    };
    let spec = if r.0.is_empty() {
        None
    } else {
        Some(SpecLen::decode(&mut r)?)
    };
    r.0.is_empty()
        .then_some((hash, cancelled, admitted, timing, policy, ttt, spec))
}
