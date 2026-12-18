//! Follower row replay for speculative batches.

use crate::adaptive::ModeTokens;
use crate::guided::GuidedSeq;
use crate::spec_len::SpecStats;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::sample::{Sampler, take_lp};
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Event, ExactAdopt, Hooks, Kept, Lanes, Reason, Request, Row,
    SlotSnaps, TapsBuf, TokenLogprob, TokenSeq, match_key, prompt_tail_split, release_snaps,
};

/// Frees a follower kept row and its snapshots.
fn drop_follower_row(kept: &mut Kept, target: &mut dyn Hooks, slot: u32) -> Error {
    kept.finish(slot, Vec::new());
    tessera_engine_hooks::release_snaps(target, Some(kept), slot);
    Error::RowPlace
}

/// Replays rank-0 MTP admission on followers and syncs ranks.
pub fn replay_mtp_admit(
    mut kept: Option<&mut Kept>,
    target: &mut dyn Hooks,
    (slot, tokens, skip): (u32, &[u32], usize),
    (follower, reuse, exact): (bool, bool, bool),
) -> Result<Option<ExactAdopt>, Error> {
    let (mut ok, mut out) = (true, None);
    if follower {
        if let Some(k) = kept.as_deref_mut() {
            match k.admit_mtp(tokens, reuse, exact) {
                Some(r) if r.slot == slot && r.skip == skip => out = Some(r),
                Some(r) => {
                    drop_follower_row(k, target, r.slot);
                    ok = false;
                }
                None => ok = false,
            }
        } else if skip != 0 {
            ok = false;
        }
    }
    match target.sync_min(usize::from(ok)) {
        Ok(v) if v > 0 => Ok(out),
        res => {
            if let (Some(r), Some(k)) = (out, kept) {
                drop_follower_row(k, target, r.slot);
            }
            Err(res.err().unwrap_or(Error::RowPlace))
        }
    }
}

/// Replays rank-0 `admit_any` admission on followers and syncs ranks.
pub fn replay_admit_any(
    mut kept: Option<&mut Kept>,
    target: &mut dyn Hooks,
    (slot, tokens, limit, told): (u32, &[u32], usize, ExactAdopt),
    (follower, exact): (bool, bool),
) -> Result<ExactAdopt, Error> {
    let told_skip = told.skip;
    let (mut ok, mut out, mut owned) = (true, told, false);
    if follower {
        if let Some(k) = kept.as_deref_mut() {
            match k.admit_any(tokens, limit, (exact, 0)) {
                Some(r) if (r.slot, r.skip) == (slot, told_skip) => (out, owned) = (r, true),
                Some(r) => {
                    drop_follower_row(k, target, r.slot);
                    ok = false;
                }
                None => ok = false,
            }
        } else if told_skip != 0 {
            ok = false;
        }
    }
    if target.rank().is_some() {
        match target.sync_min(usize::from(ok)) {
            Ok(v) if v > 0 => {}
            res => {
                if owned && let Some(k) = kept {
                    drop_follower_row(k, target, out.slot);
                }
                return Err(res.err().unwrap_or(Error::RowPlace));
            }
        }
    } else if !ok {
        return Err(Error::RowPlace);
    }
    Ok(out)
}

/// Agrees on a rank-local restore or adopt result across ranks.
pub fn sync_adopt<T, E: Into<Error>>(
    target: &mut dyn Hooks,
    res: Result<T, E>,
) -> Result<T, Error> {
    let res = res.map_err(Into::into);
    if target.rank().is_none() {
        return res;
    }
    let ok = target.sync_min(usize::from(res.is_ok()))? > 0;
    match (ok, res) {
        (true, Ok(v)) => Ok(v),
        (_, Err(e)) => Err(e),
        (false, Ok(_)) => Err(Error::RowPlace),
    }
}

/// Copies live device taps to host before a pool replan.
pub fn preserve_taps(
    target: &mut dyn Hooks,
    live: &mut Option<(&mut TapsBuf, usize)>,
) -> Result<(), Error> {
    let Some((taps, width)) = live.as_mut() else {
        return Ok(());
    };
    let saved: Result<Option<Vec<f32>>, Error> = match &**taps {
        TapsBuf::Device { .. } => {
            let raw = std::mem::replace(*taps, TapsBuf::Host(Vec::new()));
            raw.into_host(target.runner(), *width)
                .map(Some)
                .map_err(Error::from)
        }
        TapsBuf::Host(_) => Ok(None),
    };
    if let Some(host) = sync_adopt(target, saved)? {
        **taps = TapsBuf::Host(host);
    }
    Ok(())
}

/// Agrees on device taps, copying mixed ranks to host.
pub fn agree_taps(target: &mut dyn Hooks, taps: &mut TapsBuf, width: usize) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let is_dev = matches!(taps, TapsBuf::Device { .. });
    if target.sync_min(usize::from(is_dev))? > 0 {
        return Ok(());
    }
    preserve_taps(target, &mut Some((taps, width)))
}

fn agree_prep_with<T, E: Into<Error>>(
    res: Result<T, E>,
    agree: impl FnOnce(Result<(), tessera_run::Error>) -> Result<(), tessera_run::Error>,
) -> Result<T, Error> {
    let res = res.map_err(Into::into);
    let vote = match &res {
        Ok(_) => Ok(()),
        Err(Error::Run(tessera_run::Error::OverBudget { planned, budget })) => {
            Err(tessera_run::Error::OverBudget {
                planned: *planned,
                budget: *budget,
            })
        }
        Err(_) => Err(tessera_run::Error::RankOrder),
    };
    match agree(vote) {
        Ok(()) => res,
        Err(e @ tessera_run::Error::OverBudget { .. }) => match res {
            Err(local_err @ Error::Run(tessera_run::Error::OverBudget { .. })) => Err(local_err),
            _ => Err(e.into()),
        },
        Err(e) => match res {
            Err(local_err)
                if !matches!(local_err, Error::Run(tessera_run::Error::OverBudget { .. })) =>
            {
                Err(local_err)
            }
            _ => Err(e.into()),
        },
    }
}

/// Agrees on a rank-local result over `runner`'s sum transport.
pub fn agree_runner_prep<T, E: Into<Error>>(
    runner: &mut dyn tessera_run::Run,
    res: Result<T, E>,
) -> Result<T, Error> {
    agree_prep_with(res, |vote| runner.agree_prep(vote))
}

/// Agrees on a rank-local result over `target`'s sum transport.
pub fn agree_target_prep<T, E: Into<Error>>(
    target: &mut dyn Hooks,
    res: Result<T, E>,
) -> Result<T, Error> {
    agree_prep_with(res, |vote| target.agree_sums_prep(vote))
}

/// Whether request think markers have an invalid wire length.
pub fn bad_markers(req: &Request) -> bool {
    let bad = |s: TokenSeq| !(1..=4).contains(&s.len);
    req.think.is_some_and(|t| bad(t.open) || bad(t.close))
        || req.think_phase.is_some_and(|p| bad(p.open) || bad(p.close))
}

/// Clamps ranked wire-encoded request counts to `u32::MAX`.
pub fn clamp_ranked_req(req: &mut Request) {
    req.max_tokens = req.max_tokens.min(u32::MAX as usize);
    req.min_tokens = req.min_tokens.min(u32::MAX as usize);
    req.logprobs = req.logprobs.map(|n| n.min(u32::MAX as usize));
    req.sampling.top_k = req.sampling.top_k.min(u32::MAX as usize);
}

/// Validates target taps, depth, and tail slack for solo pairing.
pub fn check_solo_pair(
    target: &dyn Hooks,
    width: usize,
    depth: Option<usize>,
    slack_need: Option<usize>,
    dual: bool,
) -> Result<(), Error> {
    if depth == Some(0) {
        return Err(Error::Rows);
    }
    let got = if dual {
        target.draft_taps()?
    } else {
        target.tap_width().ok_or(Error::Taps)?
    };
    if slack_need.is_some_and(|need| need > target.exact_tail_slack()) {
        return Err(Error::Stateful);
    }
    if got != width {
        return Err(Error::Rows);
    }
    Ok(())
}

/// Compact signature of paged KV lane geometry.
pub fn lanes_sig(lanes: Option<&Lanes>) -> [usize; 6] {
    match lanes {
        None => [0; 6],
        Some(l) => [
            1 | (usize::from(l.split()) << 1) | (usize::from(l.tiered()) << 2),
            l.page,
            l.pages(),
            l.kv_pages(),
            l.host_pages(),
            l.tier_limit(),
        ],
    }
}

fn sync_eq_u32(target: &mut dyn Hooks, v: u32) -> Result<bool, Error> {
    let lo = target.sync_min(v as usize)? as u32;
    let hi = u32::MAX - target.sync_min((u32::MAX - v) as usize)? as u32;
    Ok(lo == v && hi == v)
}

/// Checks whether all ranks agree on `val` over `control`.
pub fn sync_eq(target: &mut dyn Hooks, val: usize) -> Result<bool, Error> {
    let v = val as u64;
    let lo = sync_eq_u32(target, v as u32)?;
    let hi = sync_eq_u32(target, (v >> 32) as u32)?;
    Ok(lo && hi)
}

/// Checks whether all ranks agree on `bytes` over sums transport.
pub fn sync_bytes_eq(target: &mut dyn Hooks, bytes: &[u8]) -> Result<bool, Error> {
    target.agree_sums_bytes(bytes)
}

/// Agrees on device taps over `target`'s sum transport.
pub fn agree_taps_runner(
    target: &mut dyn Hooks,
    taps: &mut TapsBuf,
    width: usize,
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let local = match taps {
        TapsBuf::Device { .. } => Ok(()),
        TapsBuf::Host(_) => Err(tessera_run::Error::OverBudget {
            planned: 0,
            budget: 0,
        }),
    };
    match target.agree_sums_prep(local) {
        Ok(()) => Ok(()),
        Err(tessera_run::Error::OverBudget { .. }) => {
            let saved = match &*taps {
                TapsBuf::Device { .. } => {
                    let raw = std::mem::replace(taps, TapsBuf::Host(Vec::new()));
                    raw.into_host(target.runner(), width)
                        .map(Some)
                        .map_err(Error::from)
                }
                TapsBuf::Host(_) => Ok(None),
            };
            if let Some(host) = agree_target_prep(target, saved)? {
                *taps = TapsBuf::Host(host);
            }
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

/// Initial FNV-1a seed for cross-rank determinism digests.
pub const FNV_SEED: u32 = 2166136261;

/// Mixes `v` into an FNV-1a digest `h`.
pub fn fnv_u32(h: &mut u32, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ b as u32).wrapping_mul(16777619);
    }
}

/// Appends rows for `tokens` at positions from `start`.
pub fn span(rows: &mut Vec<Row>, slot: u32, start: usize, tokens: impl IntoIterator<Item = u32>) {
    for (i, token) in tokens.into_iter().enumerate() {
        rows.push(Row {
            slot,
            token,
            position: (start + i) as u32,
        });
    }
}

/// Mapped context limit for slot zero on fixed-pool paged targets.
pub fn solo_max_ctx(target: &dyn Hooks) -> usize {
    let ctx = target.context();
    if target.bounded_chunk_cap(0).is_some() {
        return ctx;
    }
    target
        .lanes()
        .filter(|l| (target.slots() > 1 && l.shared()) || l.split() || l.tiered())
        .map_or(ctx, |l| ctx.min(l.kv_pages() * l.page))
}

/// Whether a target's paged KV uses tiers or split pools.
pub fn solo_target_unmanaged(target: &dyn Hooks) -> bool {
    target.lanes().is_some_and(|l| l.tiered() || l.split())
}

/// Whether a single-rank target or drafter uses unmanaged KV.
pub fn solo_local_bad(target: &dyn Hooks, draft_bad: bool) -> bool {
    target.rank().is_none() && (draft_bad || solo_target_unmanaged(target))
}
/// Maps slot zero for a shared paged pool.
pub fn solo_cap(target: &mut dyn Hooks) -> usize {
    let ctx = target.context();
    let bounded = target.bounded_chunk_cap(0).is_some();
    match target.lanes_mut() {
        Some(lanes) if lanes.shared() => {
            let mapped = lanes.map_solo();
            if bounded { ctx } else { ctx.min(mapped) }
        }
        Some(lanes) if !bounded => ctx.min(lanes.pages() * lanes.page),
        _ => ctx,
    }
}

/// Decodes rank 0's bytes. Empty bytes dismiss and give None.
pub fn decode_told<T>(
    told: &[u8],
    decode: impl FnOnce(&[u8]) -> Option<T>,
) -> Result<Option<T>, Error> {
    if told.is_empty() {
        return Ok(None);
    }
    decode(told).ok_or(Error::Wire).map(Some)
}

/// Slot zero's finished rows and checkpoints for the next prompt.
pub struct SoloKept {
    kept: Kept,
    snaps: SlotSnaps,
    exact: bool,
    /// Rows the answer starts on.
    pub skip: usize,
    /// Tokens of slot zero's rows.
    fed: Vec<u32>,
    /// One past the furthest written row.
    peak: usize,
    /// Minimum snapshot-free rewind position.
    floor: usize,
}

impl SoloKept {
    pub fn new(target: &dyn Hooks) -> Self {
        let slack = target.exact_tail_slack();
        Self {
            kept: Kept::new(1, target.context()).with_slack(slack),
            snaps: SlotSnaps::new(1),
            exact: target.exact_tail_reusable(),
            skip: 0,
            fed: Vec::new(),
            peak: 0,
            floor: 0,
        }
    }

    /// Adopts the kept rows `request` starts with. Gives their count.
    pub fn admit(&mut self, target: &mut dyn Hooks, request: &Request) -> Result<usize, Error> {
        let tokens = &request.tokens;
        let limit = usize::from(request.visual.is_none() && request.prompt_logprobs.is_none())
            * tokens.len().saturating_sub(1);
        let adopt = self.kept.admit_any(tokens, limit, (self.exact, 0));
        let adopt = adopt.ok_or(Error::RowPlace)?;
        (self.skip, self.peak) = (adopt.skip, 0);
        if adopt.skip == 0 {
            self.floor = 0;
        }
        self.fed.clear();
        let adopted = self.snaps.adopt(target, 0, adopt, &tokens[..self.skip]);
        if adopted.is_err() {
            self.retire(target, false);
        }
        adopted.map(|_| self.skip)
    }

    /// Stateful split offset for `n` prompt rows.
    pub fn split(&self, n: usize) -> usize {
        prompt_tail_split(n, self.skip, usize::from(self.exact) * EXACT_TAIL_SPLIT)
    }

    /// Checkpoints slot zero after `end` of `n` prompt rows.
    pub fn save(&mut self, target: &mut dyn Hooks, end: usize, n: usize) -> Result<(), Error> {
        self.snaps.save(self.exact, target, 0, (end, n))
    }

    /// Raises the minimum snapshot-free rewind position.
    pub fn raise_floor(&mut self, floor: usize) {
        self.floor = self.floor.max(floor);
    }

    /// Notes fed tokens and the furthest written row.
    pub fn feed(&mut self, tokens: impl IntoIterator<Item = u32>, peak: usize) {
        self.fed.extend(tokens);
        self.peak = self.peak.max(peak);
    }

    /// Keeps the fed rows, or none after a failed answer.
    pub fn retire(&mut self, target: &mut dyn Hooks, ok: bool) {
        let mut history = std::mem::take(&mut self.fed);
        history.truncate(usize::from(ok) * history.len());
        let cut = target.slot_visual_cut(0, history.len());
        let snaps = self.snaps.take(0);
        if self.exact {
            history.truncate(usize::from(cut >= history.len()) * cut);
            let key = match_key(&history, None).expect("text key");
            self.kept.finish_exact_key(0, key, snaps, (0, self.peak));
            self.kept.set_exact_floor(0, self.floor);
        } else {
            history.truncate(cut);
            self.kept.finish(0, history);
        }
        release_snaps(target, Some(&mut self.kept), 0);
    }
}

/// Mutable loop state carried across solo prefill and decode rounds.
pub struct LoopState {
    pub stats: SpecStats,
    pub sim_emitted: usize,
    pub stopped: bool,
    pub hash: u32,
    pub sampler: Sampler,
}

impl LoopState {
    /// Takes `id`, and moves the thinking limit past it.
    pub fn take(
        &mut self,
        request: &Request,
        (id, lp): (u32, Option<TokenLogprob>),
        lead: bool,
        emit: &mut dyn FnMut(Event) -> bool,
    ) -> Option<Reason> {
        self.sampler.saw(&[id]);
        let counts = (&mut self.stats.emitted, &mut self.stopped);
        take_lp(request, &mut self.sim_emitted, counts, id, lp, lead, emit)
    }

    /// Mixes one verify round into the cross-rank hash.
    pub fn mix_round(&mut self, start: usize, block: &[u32], (acc, bonus): (usize, u32)) {
        let head = [start as u32, block.len() as u32];
        let tail = [acc as u32, bonus, self.sim_emitted as u32];
        for v in head.into_iter().chain(block.iter().copied()).chain(tail) {
            fnv_u32(&mut self.hash, v);
        }
    }

    /// Returns the live stats while the lead runs, else `discard`.
    pub fn sink<'a>(&'a mut self, lead: bool, discard: &'a mut SpecStats) -> &'a mut SpecStats {
        if lead && !self.stopped {
            &mut self.stats
        } else {
            discard
        }
    }

    /// Checks caller cancellation, records kept prefix, and syncs across ranks.
    pub fn cancelled_at(
        &mut self,
        target: &mut dyn Hooks,
        request: &Request,
        kept: Option<&mut SoloKept>,
        fed: &[u32],
        (lead, ranked): (bool, bool),
    ) -> Result<bool, Error> {
        if lead && request.is_cancelled() {
            self.stopped = true;
        }
        let stop = if ranked {
            target.sync(self.stopped, self.hash)?
        } else {
            self.stopped
        };
        if stop && let Some(k) = kept {
            k.feed(fed.iter().copied(), fed.len());
        }
        Ok(stop)
    }
}

/// Takes answer token `id`, and moves the guide past it.
pub fn take_one(
    guided: &mut Option<GuidedSeq>,
    request: &Request,
    st: &mut LoopState,
    (id, lp): (u32, Option<TokenLogprob>),
    lead: bool,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Option<Reason> {
    let Some(g) = guided else {
        return st.take(request, (id, lp), lead, emit);
    };
    g.take_one(id, lp, request.logprobs, |tok, tlp| {
        st.take(request, (tok, tlp), lead, emit)
    })
}

/// Agrees target geometry, lanes, and PLE before solo runs.
pub fn agree_solo_target(target: &mut dyn Hooks) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let bad = solo_target_unmanaged(target);
    let (_, hi) = target.agree_sums_range(u64::from(bad))?;
    if hi != 0 {
        return Err(Error::Rows);
    }
    let l = target.lanes();
    let cap = l.map_or(target.context(), |l| {
        target.context().min(l.pages() * l.page)
    });
    let max_ctx = solo_max_ctx(target);
    let (dt_tag, dt_val) = match target.draft_taps() {
        Ok(w) => (0u64, w as u64),
        Err(Error::Stateful) => (1, 0),
        Err(Error::Taps) => (2, 0),
        Err(_) => (3, 0),
    };
    let flags = u64::from(target.has_ple())
        | (u64::from(target.has_tree_verify()) << 1)
        | (u64::from(target.stateful()) << 2)
        | (u64::from(target.exact_tail_reusable()) << 3)
        | (u64::from(l.is_some_and(Lanes::shared)) << 4)
        | (u64::from(target.tap_width().is_some()) << 5)
        | (u64::from(target.draft_vocab_cap().is_some()) << 6)
        | (u64::from(target.vocab_width().is_some()) << 7)
        | (dt_tag << 8);
    let mut w = Writer(Vec::with_capacity(152));
    w.u64(flags)
        .u64(target.context() as u64)
        .u64(target.slots() as u64)
        .u64(target.exact_tail_slack() as u64)
        .u64(target.min_pool_pages() as u64)
        .u64(target.max_pool_pages() as u64)
        .u64(cap as u64)
        .u64(max_ctx as u64)
        .u64(target.tap_width().unwrap_or(0) as u64)
        .u64(dt_val)
        .u64(target.draft_vocab_cap().unwrap_or(0) as u64)
        .u64(target.vocab_width().unwrap_or(0) as u64);
    for v in lanes_sig(l) {
        w.u64(v as u64);
    }
    if !target.agree_sums_bytes(&w.0)? {
        return Err(Error::Rows);
    }
    Ok(())
}

/// Agrees a solo draft proposal payload across ranks on sums.
pub fn agree_solo_proposal(
    target: &mut dyn Hooks,
    kind: u32,
    tokens: &[u32],
    parents: &[i32],
    probs: &[f32],
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let cap = 16 + (tokens.len() + parents.len() + probs.len()) * 4;
    let mut w = Writer(Vec::with_capacity(cap));
    w.u32(kind).u32s(tokens).u32(parents.len() as u32);
    for &p in parents {
        w.u32(p as u32);
    }
    w.u32(probs.len() as u32);
    for &p in probs {
        w.u32(p.to_bits());
    }
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees a boolean flag across ranks on sums.
pub fn agree_sums_flag(target: &mut dyn Hooks, cond: bool) -> Result<bool, Error> {
    let (lo, hi) = target.agree_sums_range(u64::from(cond))?;
    if lo != hi {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(cond)
}

/// Agrees a `u32` slice across ranks on sums.
pub fn agree_sums_u32s(target: &mut dyn Hooks, vals: &[u32]) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::with_capacity(4 + vals.len() * 4));
    w.u32s(vals);
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees solo verify results across ranks on sums.
pub fn agree_solo_verify(
    target: &mut dyn Hooks,
    accepted: u32,
    bonus: u32,
    posterior: &[u32],
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::with_capacity(12 + posterior.len() * 4));
    w.u32(accepted).u32(bonus).u32s(posterior);
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees tree verify results across ranks on sums.
pub fn agree_tree_verify(
    target: &mut dyn Hooks,
    bonus: u32,
    indices: &[usize],
    tokens: &[u32],
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::with_capacity(12 + (indices.len() + tokens.len()) * 4));
    w.u32(bonus).u32(indices.len() as u32);
    for &idx in indices {
        w.u32(idx as u32);
    }
    w.u32s(tokens);
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees per-slot batch draft tokens across ranks on sums.
pub fn agree_batch_drafts<'a>(
    target: &mut dyn Hooks,
    drafts: impl IntoIterator<Item = &'a [u32]>,
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::new());
    for d in drafts {
        w.u32s(d);
    }
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees per-slot draft tokens and model/suffix splits on sums.
pub fn agree_slot_drafts<'a>(
    target: &mut dyn Hooks,
    slots: impl IntoIterator<Item = (&'a [u32], (usize, usize))>,
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::new());
    for (d, (mk, sk)) in slots {
        w.u32s(d).u32(mk as u32).u32(sk as u32);
    }
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Compact target signature for ranked batch pool preflight.
pub(crate) fn target_sig(target: &dyn Hooks) -> [usize; 9] {
    let (moe, vcap, vocab) = (
        target.moe_shape(),
        target.draft_vocab_cap(),
        target.vocab_width(),
    );
    let flags = usize::from(target.stateful())
        | (usize::from(target.exact_tail_reusable()) << 1)
        | (usize::from(target.tap_width().is_some()) << 2)
        | (usize::from(moe.is_some()) << 3)
        | (usize::from(vcap.is_some()) << 4)
        | (usize::from(target.has_ple()) << 5)
        | (usize::from(target.has_tree_verify()) << 6)
        | (usize::from(vocab.is_some()) << 7);
    [
        target.slots(),
        target.context(),
        target.exact_tail_slack(),
        flags,
        target.tap_width().unwrap_or(0),
        moe.map_or(0, |m| m.0),
        moe.map_or(0, |m| m.1),
        vcap.unwrap_or(0),
        vocab.unwrap_or(0),
    ]
}

/// Whether `err` is a retryable capacity/budget failure during pool growth.
pub(crate) fn capacity_err(err: &Error) -> bool {
    matches!(
        err,
        Error::Kept(tessera_kv::Error::NoRoom(_))
            | Error::Run(
                tessera_run::Error::OverBudget { .. } | tessera_run::Error::Streaming { .. }
            )
    )
}

/// Maps a non-capacity error or yields `RankOrder`.
pub(crate) fn fatal_of(res: Result<usize, Error>) -> Error {
    match res {
        Err(e) if !capacity_err(&e) => e,
        _ => Error::Run(tessera_run::Error::RankOrder),
    }
}

/// Encodes `ModeTokens` deterministically onto a wire buffer.
pub(crate) fn encode_mode_tokens(tokens: &ModeTokens, w: &mut Writer) {
    w.u32s(&tokens.tool_open).u32s(&tokens.tool_close);
    let mut bt: Vec<(u32, &str)> = tokens
        .backticks
        .iter()
        .map(|(&id, s)| (id, s.as_str()))
        .collect();
    bt.sort_unstable_by_key(|&(id, _)| id);
    w.u64(bt.len() as u64);
    for (id, s) in bt {
        w.u32(id).bytes(s.as_bytes());
    }
}

/// Decodes `ModeTokens` from a wire reader.
pub(crate) fn decode_mode_tokens(r: &mut Reader) -> Option<ModeTokens> {
    let tool_open = r.u32s()?;
    let tool_close = r.u32s()?;
    let n = usize::try_from(r.u64()?).ok()?;
    let mut backticks = std::collections::HashMap::with_capacity(n.min(256));
    for _ in 0..n {
        let id = r.u32()?;
        let s = std::str::from_utf8(r.bytes()?).ok()?.to_owned();
        backticks.insert(id, s);
    }
    Some(ModeTokens {
        backticks,
        tool_open,
        tool_close,
    })
}

/// Joins peer and DFlash shape signatures into one array.
pub fn pool_shape(peer: [usize; 7], dflash: [usize; 11]) -> [usize; 18] {
    [
        peer[0], peer[1], peer[2], peer[3], peer[4], peer[5], peer[6], dflash[0], dflash[1],
        dflash[2], dflash[3], dflash[4], dflash[5], dflash[6], dflash[7], dflash[8], dflash[9],
        dflash[10],
    ]
}

/// Agrees solo batch verify outputs across ranks on sums.
pub fn agree_solo_step(
    target: &mut dyn Hooks,
    hash: u32,
    (accepted, keep_n, fin): (usize, usize, bool),
    committed: &[u32],
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::with_capacity(20 + committed.len() * 4));
    w.u32(hash)
        .u32(accepted as u32)
        .u32(keep_n as u32)
        .u32(u32::from(fin))
        .u32s(committed);
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Agrees dual batch verify results and routing on sums.
pub fn agree_dual_round(
    target: &mut dyn Hooks,
    hash: u32,
    finished: &[bool],
    df: &[([usize; 4], u32, &[u32])],
    flush: &[usize],
    mtp: &[([usize; 5], &[u32])],
) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::new());
    w.u32(hash).u32(finished.len() as u32);
    for &f in finished {
        w.u32(u32::from(f));
    }
    w.u32(df.len() as u32);
    for &(dims, anchor, toks) in df {
        for d in dims {
            w.u32(d as u32);
        }
        w.u32(anchor).u32s(toks);
    }
    w.u32(flush.len() as u32);
    for &idx in flush {
        w.u32(idx as u32);
    }
    w.u32(mtp.len() as u32);
    for &(dims, toks) in mtp {
        for d in dims {
            w.u32(d as u32);
        }
        w.u32s(toks);
    }
    if !target.agree_sums_bytes(&w.0)? {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    Ok(())
}

/// Wire tag identifying a collective admission KV growth message.
pub(crate) const BATCH_GROW_TAG: u32 = 3;

/// Encodes a collective admission KV growth message.
pub fn encode_grow(need: usize, pct: usize, required: bool) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_GROW_TAG)
        .u32(need as u32)
        .u32(pct as u32)
        .u32(u32::from(required));
    w.0
}

/// Decodes the body of a `BATCH_GROW_TAG` message.
pub(crate) fn decode_grow(r: &mut Reader<'_>) -> Option<(usize, usize, bool)> {
    let (need, pct) = (r.u32()? as usize, r.u32()? as usize);
    let required = match r.u32()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    r.0.is_empty().then_some((need, pct, required))
}

/// Checks ranks agree on a grow wire flag.
pub fn check_grow_agree(target: &mut dyn Hooks, required: bool) -> Result<(), Error> {
    let v = 1 + usize::from(required);
    let lo = target.sync_min(v)?;
    if lo == 0 {
        return Err(Error::Wire);
    }
    let hi = 5 - target.sync_min(5 - v)?;
    if lo != hi {
        return Err(Error::Wire);
    }
    Ok(())
}

/// Checks all ranks agree on round hash and reuse state.
pub fn check_step_agree(target: &mut dyn Hooks, hash_ok: bool, reuse: bool) -> Result<(), Error> {
    let v = if hash_ok { 4 + usize::from(reuse) } else { 3 };
    let lo = target.sync_min(v)?;
    if lo == 0 {
        return Err(Error::Wire);
    }
    let hi = 5 - target.sync_min(5 - v)?;
    if lo < 3 {
        return Err(Error::Wire);
    }
    if lo == 3 {
        return Err(tessera_run::Error::OutputsDisagree.into());
    }
    if lo != hi {
        return Err(Error::Rows);
    }
    Ok(())
}

/// Computes initial mRoPE delta at prompt end for visual inputs.
pub fn visual_delta(req: &Request) -> i32 {
    let p_len = req.tokens.len() as u32;
    req.visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
}

/// Observes one solo verify round and broadcasts rank-0 delta.
pub fn ttt_observe_solo(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    t: &mut dyn Hooks,
    slot: u32,
    anchor: Option<u32>,
    post: &[u32],
    draft_k: usize,
    vl: Option<(&[f32], usize)>,
) -> Result<(), Error> {
    if !ttt.active() || draft_k == 0 || !ttt.observe(slot, anchor, post, draft_k, vl) {
        return Ok(());
    }
    let ok = match t.rank() {
        None => {
            ttt.flush_local(slot);
            return Ok(());
        }
        Some(0) => {
            let wire = ttt.flush_lead(slot);
            let _ = t.told(&wire)?;
            true
        }
        Some(_) => {
            let mine = t.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            t.told(&mine)?.is_some_and(|told| ttt.apply_solo(&told))
        }
    };
    agree_target_prep(
        t,
        ok.then_some(()).ok_or(tessera_run::Error::OutputsDisagree),
    )
}
