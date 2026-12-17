//! Follower row replay for speculative batches.

use crate::guided::GuidedSeq;
use crate::spec_len::SpecStats;
use tessera_engine_hooks::sample::{Sampler, take_lp};
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Event, ExactAdopt, Hooks, Kept, Reason, Request, Row, SlotSnaps,
    TokenLogprob, match_key, prompt_tail_split, release_snaps,
};

/// Frees a follower kept row and its snapshots.
pub fn drop_follower_row(kept: &mut Kept, target: &mut dyn Hooks, slot: u32) -> Error {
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
    if follower && let Some(k) = kept.as_deref_mut() {
        match k.admit_mtp(tokens, reuse, exact) {
            Some(r) if r.slot == slot && r.skip == skip => out = Some(r),
            Some(r) => {
                drop_follower_row(k, target, r.slot);
                ok = false;
            }
            None => ok = false,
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
