//! The post-step of one verified slot in a batch.

use super::ActiveSeq;
use crate::spec_len::SpecStats;
use crate::spec_loop::fnv_u32;
use tessera_engine_hooks::sample::{Target, accept};
use tessera_engine_hooks::{Event, Reason, TokenLogprob, VerifyOut, VerifyRows};
use tessera_speculate_core::guided::{EmitCtx, GuidedVerify, finish_guided_step};

/// How a decoder keeps verified tokens at the end.
#[derive(Clone, Copy)]
pub struct KeepRule {
    pub ranked: bool,
    /// History tokens past kept rows: 1 for MTP, else 0.
    pub offset: usize,
    /// Count sent tokens, not taken ones: exact reuse.
    pub sent: bool,
}

impl KeepRule {
    /// MTP history holds the anchor.
    pub fn mtp(ranked: bool, exact: bool) -> Self {
        Self {
            offset: 1,
            ..Self::block(ranked, exact)
        }
    }
    /// DFlash and DFly. Exact reuse keeps sent tokens.
    pub fn block(ranked: bool, exact: bool) -> Self {
        Self {
            ranked,
            offset: 0,
            sent: exact && !ranked,
        }
    }
}

/// One slot after verify and emit.
pub struct Verified {
    pub off: usize,
    pub k: usize,
    pub old_start: usize,
    pub old_anchor: u32,
    pub accepted: usize,
    pub committed: Vec<u32>,
    pub fin: bool,
    /// Verify rows to keep, from `off`.
    pub keep_n: usize,
}

impl Verified {
    /// Marks the kept verify rows in `keep`.
    pub fn mark(&self, keep: &mut [bool]) {
        keep[self.off..self.off + self.keep_n].fill(true);
    }
}

/// Accepted count, bonus token and logprobs of one slot.
pub(crate) type Decoded = (usize, u32, Vec<Option<TokenLogprob>>);

/// Hashes the round and returns the committed tokens.
pub(crate) fn commit_of(
    tokens: &[u32],
    (accepted, bonus): (usize, u32),
    hash: &mut u32,
) -> Vec<u32> {
    for &d in tokens {
        fnv_u32(hash, d);
    }
    fnv_u32(hash, accepted as u32);
    fnv_u32(hash, bonus);
    let mut committed = Vec::with_capacity(1 + accepted);
    committed.extend_from_slice(&tokens[..accepted]);
    committed.push(bonus);
    committed
}

impl ActiveSeq {
    /// Verifies the rows of `out` for one unguided slot.
    pub fn verified(
        &mut self,
        (off, k): (usize, usize),
        out: &mut VerifyOut,
        (max_ctx, hash): (usize, &mut u32),
        rule: KeepRule,
    ) -> Verified {
        let dec = match out.rows(off, !self.request.fast_greedy()) {
            VerifyRows::Ids(ids) => {
                let (a, b) = accept(&self.drafts[..k], Target::Ids(&ids[..1 + k]));
                (a, b, Vec::new())
            }
            VerifyRows::Drawn(drawn) => {
                let drawn: Option<Vec<_>> = drawn[..=k].iter().copied().collect();
                let rows = drawn.expect("each verify row draws");
                let (a, b) = if self.sampler.residual {
                    // The same uniforms the host verify draws.
                    let units: Vec<f32> = (0..=k).map(|_| self.sampler.unit()).collect();
                    accept(&self.drafts[..k], Target::Held(&rows, &units))
                } else {
                    // Rows drew plain's picks. Each emitted token takes a uniform.
                    let ids: Vec<u32> = rows.iter().map(|r| r.id).collect();
                    let held = accept(&self.drafts[..k], Target::Ids(&ids));
                    (0..=held.0).for_each(|_| _ = self.sampler.unit());
                    held
                };
                (a, b, Vec::new())
            }
            VerifyRows::Logits(logits, vocab) => self.sampler.verify_lps(
                &self.drafts[..k],
                &mut logits[..(1 + k) * vocab],
                vocab,
                &[],
                0,
                self.request.logprobs,
            ),
        };
        let committed = commit_of(&self.drafts[..k], (dec.0, dec.1), hash);
        let spec = (k, dec.0);
        self.settle((off, k), (dec, committed), (spec, None), (max_ctx, rule))
    }

    /// Emits `committed`, then keeps history and rows by `rule`.
    pub(crate) fn settle(
        &mut self,
        (off, k): (usize, usize),
        ((accepted, bonus, lps), committed): (Decoded, Vec<u32>),
        ((spec_n, spec_acc), gv): ((usize, usize), Option<&GuidedVerify>),
        (max_ctx, rule): (usize, KeepRule),
    ) -> Verified {
        let (old_start, old_anchor, prev) = (self.start, self.anchor, self.emitted);
        (self.start, self.anchor) = (old_start + committed.len(), bonus);
        self.drafts.clear();
        if spec_n > 0
            && !self.cancelled
            && let Some(cb) = &mut self.sink
        {
            let (drafter, suffix) = self.suffix.split_counts(spec_n, spec_acc);
            SpecStats::record_source_metrics(drafter, suffix);
            if !SpecStats::emit(spec_n, spec_acc, cb) {
                self.cancelled = true;
                let _ = cb(Event::Done(Reason::Stop));
            }
        }
        let (done, sent) = match (gv, &mut self.guided) {
            (Some(gv), Some(g)) => {
                let mut ctx = EmitCtx {
                    request: &self.request,
                    emitted: &mut self.emitted,
                    cancelled: &mut self.cancelled,
                    sink: &mut self.sink,
                    sampler: &mut self.sampler,
                };
                let start = self.start;
                finish_guided_step(g, gv, accepted, bonus, lps, start, max_ctx, &mut ctx)
            }
            _ => self.commit_lps(&committed, &lps, max_ctx),
        };
        let fin = done.is_some() || (!rule.ranked && self.cancelled);
        let made = gv.map_or(0, |g| g.fixed)
            + match rule.sent {
                true => sent,
                false => self.emitted - prev,
            };
        let n = match fin {
            true => made.min(accepted + rule.offset),
            false => accepted + rule.offset,
        };
        if rule.offset == 0 {
            self.history.push(old_anchor);
        }
        self.history.extend_from_slice(&committed[..n]);
        Verified {
            off,
            k,
            old_start,
            old_anchor,
            accepted,
            committed,
            fin,
            keep_n: 1 + n - rule.offset,
        }
    }
}
