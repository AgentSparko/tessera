//! Many answers in flight, one step feeding them all.

use crate::guide::{Edit, settle};
use crate::kept::{ExactAdopt, Kept, SnapTrack, Totals};
use crate::lanes::Lanes;
use crate::ranks::ParkedProfile;
use crate::sample::{Sampler, Target, Weights, accept, take};
use crate::{
    Allowed, Engine, Error, Event, Hooks, Reason, Request, Row, Sink, TokenLogprob, VisualPrompt,
    ends, launch_of,
};
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_forward::Live;
use tessera_engine_hooks::{CoalesceCfg, CoalesceCuts, CoalesceLeader, pick_waiting};
use tessera_engine_settings::progress::Progress;
use tessera_graph::Role;
use tessera_lower::{PEEK, Wants};

mod budget;
mod live;
mod marks;
mod runtime;
mod warm;

pub use live::LiveId;
pub(crate) use runtime::buckets;
pub use runtime::{Fair, Hold};
use tessera_engine_forward::probe::sample_at;
pub(crate) use tessera_engine_forward::recipe::ring_chunk;

use tessera_engine_settings::metrics::{
    LoadGauge, MADE, PREEMPTIONS, PROMPT, PROMPT_CACHED, QUEUE_WAIT,
};
use warm::{HeadCheck, WarmEntry};

/// An answer in flight, in its slot.
pub struct Seq {
    pub slot: u32,
    request: Request,
    sink: Sink,
    /// Tokens fed: the prompt, then each answer token.
    fed: usize,
    /// Prompt tokens already cached when this sequence was admitted.
    start_pos: usize,
    /// Prompt length in tokens, before any generated tokens.
    prompt_len: usize,
    /// End of the prompt or of history replayed after pauses.
    refeed: usize,
    waited: u64,
    /// Saved recurrent state checkpoints for this slot.
    snaps: SnapTrack,
    /// The tokens of the fed rows.
    history: Vec<u32>,
    /// Tokens to feed: the prompt, then picked and forced tokens.
    pending: VecDeque<u32>,
    made: usize,
    /// Choices for the next pick.
    next: Allowed,
    /// Changes to the next pick's logits.
    edits: Vec<Edit>,
    /// Per-sequence token sampler.
    sampler: Sampler,
    /// Prompt boundaries to save, last first.
    marks: Vec<usize>,
    /// Prompt logprob positions already emitted.
    prompt_lp_sent: usize,
    /// The live sequence this answer extends.
    live: Option<LiveId>,
}

impl Seq {
    /// An answer in `slot` with `skip` prompt tokens fed.
    fn new(slot: u32, request: Request, sink: Sink, skip: usize, snaps: SnapTrack) -> Self {
        let n = request.tokens.len();
        Seq {
            slot,
            pending: request.tokens[skip..].iter().copied().collect(),
            history: request.tokens[..skip].to_vec(),
            prompt_len: n,
            refeed: n,
            waited: 0,
            snaps,
            sampler: Sampler::of(&request),
            request,
            sink,
            fed: skip,
            start_pos: skip,
            made: 0,
            next: Allowed::Any,
            edits: Vec::new(),
            marks: Vec::new(),
            prompt_lp_sent: 0,
            live: None,
        }
    }

    /// The row feeding pending token `i`.
    pub fn row(&self, i: usize) -> Option<Row> {
        Some(Row {
            slot: self.slot,
            token: *self.pending.get(i)?,
            position: (self.fed + i) as u32,
        })
    }

    /// Tokens still to feed.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Whether more than one token waits, as with a prompt.
    pub fn prefilling(&self) -> bool {
        self.pending.len() > 1
    }

    /// Whether this sequence still needs prompt logprob scoring.
    pub(super) fn scoring_prompt(&self) -> bool {
        self.request.prompt_logprobs.is_some() && self.fed < self.prompt_len && self.made == 0
    }

    /// Counts `n` tokens fed. `target` gives the token after them.
    fn advance(&mut self, n: usize, target: Target, lp: Option<TokenLogprob>) -> Option<Reason> {
        self.history.extend(self.pending.drain(..n));
        self.fed += n;
        if !self.pending.is_empty() {
            return None;
        }
        let (_, id) = accept(&[], target);
        if let Some(guide) = &mut self.request.guide
            && guide.accept(id).is_err()
        {
            return Some(Reason::Guide);
        }
        if let Some(reason) = self.take(id, lp) {
            return Some(reason);
        }
        self.pending.push_back(id);
        self.settle()
    }

    /// Takes an answer token and sends it.
    fn take(&mut self, id: u32, lp: Option<TokenLogprob>) -> Option<Reason> {
        let mut lp = lp;
        self.sampler.saw(&[id]);
        take(&self.request, &mut self.made, id, || {
            MADE.add(1);
            if let Some(entry) = lp.take()
                && !(self.sink)(Event::Logprob(entry))
            {
                return false;
            }
            (self.sink)(Event::Token(id))
        })
    }

    /// Adds forced and single-choice tokens, then reads the next set.
    fn settle(&mut self) -> Option<Reason> {
        let mut guide = self.request.guide.take()?;
        let logprobs = self.request.logprobs;
        let out = settle(&mut *guide, |id| {
            let lp = logprobs.map(|top_n| TokenLogprob::forced(id, top_n));
            let reason = self.take(id, lp);
            if reason.is_none() {
                self.pending.push_back(id);
            }
            reason
        });
        self.request.guide = Some(guide);
        match out {
            Ok((next, edits)) => {
                (self.next, self.edits) = (next, edits);
                None
            }
            Err(reason) => Some(reason),
        }
    }
}

/// Result of launching one batch step.
enum StepOut {
    Filled(bool),
    Picked(Picked),
}

/// One launch's result for each pick.
enum Picked {
    Ids(Vec<u32>),
    Drawn(Vec<Weights>, Vec<f32>, Vec<Option<TokenLogprob>>),
}

impl Picked {
    /// The target of pick `k`.
    fn target(&self, k: usize) -> Target<'_> {
        match self {
            Picked::Ids(ids) => Target::Ids(&ids[k..=k]),
            Picked::Drawn(rows, units, _) => Target::Drawn(&rows[k..=k], &units[k..=k]),
        }
    }

    /// Takes the logprob of pick `k`, if sampled with logprobs.
    fn take_lp(&mut self, k: usize) -> Option<TokenLogprob> {
        match self {
            Picked::Ids(_) => None,
            Picked::Drawn(_, _, lps) => lps.get_mut(k).and_then(Option::take),
        }
    }
}

/// Which rows the next step feeds, within a row budget.
pub trait Policy {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row>;

    /// The answer to pause when the shared pool fills.
    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        seqs.len().checked_sub(1)
    }

    /// Starts a step, before waiting answers join.
    fn turn(&mut self, _seqs: &[Seq], _context: usize) {}

    /// After a launch fed rows of each `seqs[at]`.
    fn fed(&mut self, _seqs: &[Seq], _owners: &[usize]) {}
}

/// Prefix length before the first visual span.
pub(crate) fn visual_cut(visual: Option<&VisualPrompt>, len: usize) -> usize {
    match visual {
        None => len,
        Some(v) => v.first_span_pos().min(len),
    }
}

impl Engine {
    /// Device bytes the runner holds now.
    pub fn bytes(&self) -> u64 {
        self.runner.held().total()
    }

    /// Bytes the device reports. Zero when it reports none.
    pub fn memory(&self) -> u64 {
        self.runner.platform().memory
    }

    /// Whether finished slots can adopt an exact tail in place.
    pub fn exact_tail_reusable(&self) -> bool {
        self.stateful
    }
}

/// Answers a batch gave up when its engine closed.
#[derive(Default)]
pub struct Parked {
    waiting: VecDeque<(Request, (Sink, Instant))>,
    paused: VecDeque<Seq>,
    profile: Option<ParkedProfile>,
    load: LoadGauge,
}

/// Many answers over one engine, a step at a time.
pub struct Batch<'a> {
    engine: &'a mut Engine,
    policy: Box<dyn Policy>,
    waiting: VecDeque<(Request, (Sink, Instant))>,
    /// Active answers paused when the shared pool filled.
    paused: VecDeque<Seq>,
    active: Vec<Seq>,
    /// Admitted reads, run before the next step.
    reading: Vec<Seq>,
    free: Vec<u32>,
    /// Set when finished answers keep their rows.
    kept: Option<Kept>,
    /// Set when `reuse()` explicitly enabled prefix caching.
    reuse_exact: bool,
    /// The most rows one step feeds, when asked.
    budget: Option<usize>,
    /// Waiting answers stay waiting.
    closed: bool,
    /// Saved prompt prefixes, when asked.
    marks: Option<marks::Marks>,
    /// Coalesced prefix cut targets per slot, ascending.
    coalesce_cuts: CoalesceCuts,
    /// Live sequences by slot.
    live: Vec<Option<Live>>,
    load: LoadGauge,
}

impl Engine {
    /// Rows one prefill step feeds: `asked`, else the default.
    pub fn chunk(&self, asked: Option<usize>) -> usize {
        self.chunk_at(asked, 0)
    }

    pub(crate) fn wants_full(&self) -> Wants {
        match self.taps.is_some() {
            true => Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]),
            false => Wants::role(&self.graph, self.full, Role::Tokens),
        }
    }

    /// Where kernel compiles report while plans build.
    pub fn building(&mut self, progress: Progress) {
        self.runner.base_mut().building = progress;
    }

    /// Collects plan specs warmed for one bucket.
    fn warm_specs(
        &self,
        rows: usize,
        prefill: bool,
        context: usize,
        entries: &mut Vec<WarmEntry>,
        checks: &mut Vec<HeadCheck>,
    ) {
        let b = self.row_bucket_ctx();
        let mut push = |sample: &[Row], picks: &[u32], wants: Wants, peek: bool| -> usize {
            let (mut sizes, [filled, _]) = launch_of(sample, picks, self.slots, self.context, b);
            let peek = self.stateful && peek;
            if peek {
                sizes.push((PEEK, 1));
            }
            let idx = entries.len();
            entries.push(WarmEntry {
                sizes,
                filled,
                wants,
                peek,
            });
            idx
        };
        let (sample, picks) = sample_at(rows, prefill, self.slots, self.context, context);
        let wants = self.wants_full();
        let wants_idx = push(&sample, &picks, wants, false);
        if !prefill {
            let logits_wants = match self.taps.is_some() {
                true => Wants::roles(&self.graph, self.full, &[Role::Logits, Role::Taps]),
                false => Wants::role(&self.graph, self.full, Role::Logits),
            };
            push(&sample, &picks, logits_wants, false);
            if self.slots > 1 && rows > 1 && rows <= 9 {
                let (solo, solo_picks) = sample_at(rows, false, 1, self.context, context);
                push(&solo, &solo_picks, wants, false);
                push(&solo, &solo_picks, logits_wants, false);
            }
            let period = usize::from(self.recurrent) * self.zigzag_ratio;
            if period > 1 && rows == period {
                let (tail, tail_picks) = sample_at(rows, true, 1, self.context, context);
                push(&tail, &tail_picks, wants, false);
            }
            if self.taps.is_some() {
                let peek = self.stateful;
                if peek {
                    push(&sample, &picks, wants, true);
                    push(&sample, &picks, logits_wants, true);
                }
                let per_slot = self.warm_per_slot();
                let mut segs = 1usize;
                while rows > segs && segs < self.slots {
                    if rows <= self.launch_bucket(segs.saturating_mul(per_slot)) {
                        let (seg_rows, seg_picks) =
                            sample_at(rows, false, segs, self.context, context);
                        push(&seg_rows, &seg_picks, wants, peek);
                        push(&seg_rows, &seg_picks, logits_wants, peek);
                    }
                    segs = segs.saturating_mul(2);
                }
            }
        }
        if prefill && sample.len() > 1 {
            let headless = self.fill_wants();
            let headless_idx = push(&sample, &[], headless, false);
            if self.taps.is_some() {
                let taps = Wants::role(&self.graph, self.full, Role::Taps);
                push(&sample, &[], taps, false);
            }
            if self.yoco_tail > 0 {
                push(&sample, &[], Wants::EARLY, false);
            }
            checks.push(HeadCheck {
                wants_idx,
                headless_idx,
                key: self.head_pref_key(&sample, &picks, headless, wants),
            });
        }
    }
}

impl<'a> Batch<'a> {
    pub fn new(engine: &'a mut Engine, policy: Box<dyn Policy>) -> Self {
        let slots = engine.slots;
        let free = (0..slots as u32).rev().collect();
        let shared = engine.lanes.as_ref().is_some_and(Lanes::shared)
            || engine.min_pool_pages() < engine.max_pool_pages();
        if let Some(lanes) = &mut engine.lanes {
            lanes.reset();
        }
        let cuts = CoalesceCuts::new(engine.slots, engine.knob_reader());
        let policy = Box::new(Hold::new(
            engine.ordered(policy),
            engine.batch_by(|k| k.decode_steps()),
        ));
        let mut batch = Self {
            engine,
            policy,
            waiting: VecDeque::new(),
            paused: VecDeque::new(),
            active: Vec::new(),
            reading: Vec::new(),
            free,
            kept: None,
            reuse_exact: false,
            budget: None,
            closed: false,
            marks: None,
            coalesce_cuts: cuts,
            live: (0..slots).map(|_| None).collect(),
            load: LoadGauge::default(),
        };
        if shared {
            batch.init_kept();
        }
        batch
    }

    /// As `new`, with the answers another batch parked.
    pub fn resumed(engine: &'a mut Engine, policy: Box<dyn Policy>, mut parked: Parked) -> Self {
        if let Some(profile) = parked.profile.take() {
            engine.resume_profile(profile);
        }
        let mut batch = Self::new(engine, policy);
        batch.waiting = std::mem::take(&mut parked.waiting);
        batch.paused = std::mem::take(&mut parked.paused);
        batch.load = std::mem::take(&mut parked.load);
        batch
    }

    /// Pauses every answer. Gives them up with the queue.
    pub fn park(mut self) -> Result<Parked, Error> {
        if self.live.iter().any(Option::is_some) {
            return Err(Error::Live("live sequences stay in their batch"));
        }
        let profile = self.engine.park_profile()?;
        while let Some(seq) = self.active.pop() {
            self.pause(seq);
        }
        self.load
            .set((0, self.waiting.len() + self.paused.len()), 0);
        Ok(Parked {
            waiting: self.waiting,
            paused: self.paused,
            profile,
            load: self.load,
        })
    }

    /// Whether waiting answers may start.
    pub fn admitting(&mut self, on: bool) {
        self.closed = !on;
    }

    /// Answers that hold a slot or lost one.
    pub fn running(&self) -> usize {
        self.active.len() + self.paused.len()
    }

    /// Device bytes the engine holds now.
    pub fn bytes(&self) -> u64 {
        self.engine.bytes()
    }

    fn init_kept(&mut self) {
        let (slots, context) = (self.engine.slots, self.engine.context);
        let context = self
            .engine
            .bounded_c_max()
            .map_or(context, |c| c.min(context));
        let kept = match &self.engine.lanes {
            Some(lanes) => Kept::paged(slots, context, lanes.pages(), lanes.page),
            None => Kept::new(slots, context),
        };
        self.kept = Some(kept.with_slack(self.engine.ring_slack));
    }

    fn exact_reuse(&self) -> bool {
        self.reuse_exact && self.engine.exact_tail_reusable()
    }

    /// Finished answers keep rows. Set it before any step.
    pub fn reuse(&mut self) {
        self.reuse_exact = true;
        if self.kept.is_none() {
            self.init_kept();
        }
    }

    /// The kept rows' totals. None without `reuse`.
    pub fn totals(&self) -> Option<Totals> {
        self.kept.as_ref().map(Kept::totals)
    }

    /// Queues an answer. An unfit prompt ends at once.
    pub fn submit(&mut self, request: Request, mut sink: Sink) {
        if request.is_cancelled() {
            return;
        }
        let long = request.tokens.len() > self.engine.context;
        let rows = request.reads.iter().map(|r| r.row);
        let past = rows.clone().any(|r| r as usize >= request.tokens.len());
        let sorted = rows.clone().zip(rows.skip(1)).all(|(a, b)| a < b);
        if request.tokens.is_empty() || long || past || !sorted {
            sink(Event::Done(Reason::Context));
            return;
        }
        if request.max_tokens == 0 && request.reads.is_empty() && request.prompt_logprobs.is_none()
        {
            sink(Event::Done(Reason::Length));
            return;
        }
        self.waiting.push_back((request, (sink, Instant::now())));
        self.publish_load();
    }

    /// Whether any answer is queued or in flight.
    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.paused.is_empty() || !self.active.is_empty()
    }

    /// Picks the next waiting request, coalescing shared cold prefixes.
    fn place_coalesced(&mut self) -> Result<Option<(usize, ExactAdopt, usize)>, Error> {
        let (exact, st) = (self.exact_reuse(), self.engine.stateful());
        let on = !self.waiting.is_empty()
            && self.engine.rank().is_none_or(|r| r == 0)
            && self.engine.bounded_plan().is_none()
            && (exact || (!st && self.reuse_exact));
        for pregrow in [true, false] {
            let mut ls = Vec::new();
            for s in self.active.iter() {
                if on && s.request.visual.is_none() && s.request.reads.is_empty() {
                    let d = (s.prompt_len, s.fed, s.fed);
                    let l = CoalesceLeader::of(s.slot, &s.request.tokens, d, Some(&s.snaps));
                    ls.push(if s.pending() > 0 { l } else { l.fixed() });
                }
            }
            let cfg = CoalesceCfg::batch(on, exact, st)
                .with_pregrow(pregrow)
                .with_visual_reuse(self.engine.rank().is_none());
            let q = (self.kept.as_mut(), &mut self.free, &self.waiting, 0);
            let cuts = &mut self.coalesce_cuts;
            let (r, need) = pick_waiting(q, &ls, cuts, cfg, !st || exact, |_, _| true);
            if r.is_some() || need == 0 || !pregrow {
                return Ok(r);
            }
            self.best_effort_grow(need)?;
        }
        Ok(None)
    }

    /// Restores adopted slot state and pages, then seeds PLE history.
    fn adopt(&mut self, ad: &ExactAdopt, tokens: &[u32], text_end: usize) -> Result<usize, Error> {
        let text = &tokens[..text_end];
        let res = (|| {
            self.engine.clear_state_snaps(ad.slot, &ad.keep());
            let (skip, restored) = self.load_mark(ad.slot, text, (ad.skip, ad.restored))?;
            if let Some(id) = restored
                && !self.engine.restore_state(ad.slot, ad.source_slot, id)?
            {
                return Err(Error::RowPlace);
            }
            let skip = if self.engine.stateful() {
                skip
            } else {
                self.engine
                    .restore_kv(self.kept.as_mut(), ad.slot, text, skip, true)?
            };
            if skip > 0 {
                self.engine.seed_ple(ad.slot, &tokens[..skip]);
            }
            self.engine.rewind_bounded(ad.slot, skip);
            Ok(skip)
        })();
        if res.is_err() {
            self.release_slot(ad.slot, Vec::new(), Vec::new(), (0, None));
        }
        res
    }

    /// Resumes paused answers, then admits waiting ones.
    fn admit(&mut self) -> Result<(), Error> {
        while let Some(front) = self.paused.front() {
            let tokens: Vec<u32> = front.pending.iter().copied().collect();
            let has_vis = front.request.visual.is_some();
            let prompt_lp = front.request.prompt_logprobs.is_some();
            if let Some(need) = self
                .kept
                .as_ref()
                .and_then(|k| k.grow_needed_for_admit(tokens.len()))
            {
                self.best_effort_grow(need)?;
            }
            let exact = self.exact_reuse();
            let limit = match (self.engine.stateful() && !exact) || has_vis || prompt_lp {
                true => 0,
                false => tokens.len().saturating_sub(1),
            };
            let placed = match &mut self.kept {
                Some(kept) if exact => kept.admit_exact_snap(&tokens, limit),
                Some(kept) => kept
                    .admit(&tokens, limit)
                    .map(|(s, k)| ExactAdopt::plain(s, k)),
                None => self.free.pop().map(|s| ExactAdopt::plain(s, 0)),
            };
            let Some(ad) = placed else {
                return Ok(());
            };
            let skip = self.adopt(&ad, &tokens[..limit], limit)?;
            let mut seq = self.paused.pop_front().expect("a paused answer");
            seq.slot = ad.slot;
            seq.snaps = SnapTrack::adopted(ad.snaps, ad.restored);
            seq.history = tokens[..skip].to_vec();
            seq.pending = tokens[skip..].iter().copied().collect();
            seq.fed = skip;
            seq.start_pos = skip;
            seq.marks = self.plan_marks(&tokens, skip, &seq.request);
            self.coalesce_cuts[ad.slot as usize].clear();
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            self.active.push(seq);
        }
        if self.closed {
            return Ok(());
        }
        while let Some((idx, ad, limit)) = self.place_coalesced()? {
            self.coalesce_cuts[ad.slot as usize].clear();
            let (request, (sink, enqueued)) = self.waiting.remove(idx).expect("a waiting answer");
            let text_end = visual_cut(request.visual.as_ref(), limit);
            let skip = self.adopt(&ad, &request.tokens[..limit], text_end)?;
            if let Some(msg) =
                self.check_admit_budget(request.tokens.len(), request.tokens.len() - skip)?
            {
                let mut sink = sink;
                sink(Event::Error {
                    message: msg,
                    retryable: !self.active.is_empty(),
                });
                let snaps = SnapTrack::adopted(ad.snaps, ad.restored).into_snaps();
                self.release_slot(
                    ad.slot,
                    request.tokens[..skip].to_vec(),
                    snaps,
                    (skip, request.visual.as_ref()),
                );
                self.maybe_shrink_kv_pool()?;
                continue;
            }
            let marks = self.plan_marks(&request.tokens, skip, &request);
            PROMPT.add(request.tokens.len() as u64);
            if skip > 0 {
                PROMPT_CACHED.add(skip as u64);
            }
            QUEUE_WAIT.observe(enqueued.elapsed().as_micros() as u64);
            let snaps = SnapTrack::adopted(ad.snaps, ad.restored);
            let mut seq = Seq::new(ad.slot, request, sink, skip, snaps);
            seq.marks = marks;
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            if skip > 0 {
                (seq.sink)(Event::Kept(skip));
            }
            if !seq.request.reads.is_empty() {
                self.reading.push(seq);
                continue;
            }
            match seq.settle() {
                Some(reason) => {
                    (seq.sink)(Event::Done(reason));
                    self.retire(seq)?;
                }
                None => {
                    seq.prompt_len = seq.fed + seq.pending.len();
                    self.active.push(seq);
                }
            }
        }
        self.publish_load();
        Ok(())
    }

    /// Each pick's answer, and whether that answer keeps the pick.
    fn owners(&self, rows: &[Row], ends: &[u32]) -> Vec<(usize, bool)> {
        let mut out = Vec::with_capacity(ends.len());
        for &end in ends {
            let slot = rows[end as usize].slot;
            let at = self.active.iter().position(|s| s.slot == slot);
            let at = at.expect("an active slot");
            let mine = rows.iter().filter(|r| r.slot == slot).count();
            out.push((at, mine == self.active[at].pending.len()));
        }
        out
    }

    /// Each pick's allowed set, if any kept pick is limited.
    pub(super) fn allowed(&self, owners: &[(usize, bool)]) -> Option<Vec<Allowed>> {
        let mut out = vec![Allowed::Any; owners.len()];
        let mut limited = false;
        let words = self.engine.words();
        for (k, &(at, keep)) in owners.iter().enumerate() {
            let seq = &self.active[at];
            let hold = seq.made < seq.request.min_tokens && !seq.request.stop.is_empty();
            let think = keep
                .then(|| seq.sampler.narrow(Some(&seq.next), words))
                .flatten();
            if keep && (hold || think.is_some() || seq.next != Allowed::Any) {
                let next = think.unwrap_or_else(|| seq.next.clone());
                out[k] = match hold {
                    true => next.ban(&seq.request.stop, words),
                    false => next,
                };
                limited = true;
            }
        }
        limited.then_some(out)
    }

    /// Gives each fed slot the pages its rows need.
    fn page(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.kept.is_none() || self.engine.lanes.is_none() {
            return Ok(());
        }
        let rows = self.frame_rows(rows);
        while let Some(kept) = &mut self.kept {
            match self.engine.grow_kept(kept, &rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = kept.pool_pages();
                    let max = self.engine.max_pool_pages();
                    let target = (cur * self.grow_percent() / 100).max(cur + extra).min(max);
                    if cur >= max || !self.grow_kv_pool(target)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn finish(&mut self, i: usize) -> Result<(), Error> {
        let seq = self.active.swap_remove(i);
        self.retire(seq)
    }

    /// Pauses the policy's victim to free shared pages.
    fn preempt(&mut self) -> bool {
        if self.active.len() <= 1 {
            return false;
        }
        let Some(at) = self.paused_victim() else {
            return false;
        };
        let seq = self.active.remove(at);
        self.pause(seq);
        PREEMPTIONS.add(1);
        true
    }

    /// Queues an answer to feed again from its first token.
    fn pause(&mut self, mut seq: Seq) {
        let mut all = std::mem::take(&mut seq.history);
        let written = all.len();
        let kept_tokens = all.clone();
        all.extend(seq.pending.drain(..));
        let snaps = std::mem::take(&mut seq.snaps).into_snaps();
        self.release_slot(
            seq.slot,
            kept_tokens,
            snaps,
            (written, seq.request.visual.as_ref()),
        );
        seq.pending = all.into();
        (seq.fed, seq.refeed) = (0, seq.refeed.max(written));
        self.paused.push_front(seq);
    }

    /// Frees an answer's slot, or keeps its rows.
    fn retire(&mut self, seq: Seq) -> Result<(), Error> {
        if seq.live.is_some() {
            self.live_back(seq);
            return Ok(());
        }
        let written = seq.history.len();
        self.release_slot(
            seq.slot,
            seq.history,
            seq.snaps.into_snaps(),
            (written, seq.request.visual.as_ref()),
        );
        self.maybe_shrink_kv_pool()
    }

    /// Publishes current active and waiting request gauges.
    fn publish_load(&mut self) {
        let w = self.waiting.len() + self.paused.len();
        self.load
            .set((self.active.len() + self.reading.len(), w), 0);
    }

    /// Starts or flushes dynamic profiling on the engine.
    pub fn settle(&mut self) -> Result<(), Error> {
        self.engine.settle()
    }

    /// One step of the policy's rows. False when nothing ran.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.engine.settle()?;
        let ran = self.turn();
        self.publish_load();
        if let Some(kept) = &self.kept {
            kept.publish();
        }
        self.engine.settle()?;
        ran
    }

    /// Runs the device launch for `rows` without mutating sequence positions.
    fn launch_rows(
        &mut self,
        rows: &[Row],
        ends: &[u32],
        owners: &[(usize, bool)],
        budget: usize,
        sampling: bool,
    ) -> Result<StepOut, Error> {
        // Every pick is dropped, so skip the head.
        if owners.iter().all(|&(_, keep)| !keep) {
            if self.engine.has_ple() && owners.len() == 1 {
                self.hint_ple(owners[0].0, rows.len(), budget);
            }
            let early = self.can_yoco_early(rows, owners);
            match early {
                true => self.engine.fill_early(rows)?,
                false => self.engine.fill(rows)?,
            }
            return Ok(StepOut::Filled(early));
        }
        let edited = owners
            .iter()
            .any(|&(at, keep)| keep && !self.active[at].edits.is_empty());
        // Edits the device head cannot hold go to the host.
        let fits = owners
            .iter()
            .all(|&(at, keep)| !keep || self.engine.edits_fit(self.active[at].edits.len()));
        let need_lp = owners
            .iter()
            .any(|&(at, keep)| keep && self.active[at].request.logprobs.is_some());
        let picked = match (
            sampling || need_lp || (edited && !fits),
            edited,
            self.allowed(owners),
        ) {
            (true, false, None) if !need_lp && self.engine.can_sample_rows() => {
                let mut params = Vec::with_capacity(owners.len());
                let exact = self.engine.exact_sampled();
                for &(at, keep) in owners {
                    let sampler = &mut self.active[at].sampler;
                    params.push(if keep || !exact {
                        sampler.device_row()
                    } else {
                        sampler.ahead_row_temp(0, sampler.active_temp())
                    });
                }
                Picked::Ids(self.engine.last_sampled(rows, &params)?)
            }
            (true, _, allowed) => {
                let (mut logits, vocab) = self.engine.last_logits(rows)?;
                let mut weights = Vec::with_capacity(ends.len());
                let mut units = Vec::with_capacity(ends.len());
                let mut lps = Vec::with_capacity(ends.len());
                let exact = self.engine.exact_sampled();
                for (k, &(at, keep)) in owners.iter().enumerate() {
                    let seq = &mut self.active[at];
                    let row = &mut logits[k * vocab..(k + 1) * vocab];
                    let edits: &[Edit] = if keep { &seq.edits } else { &[] };
                    let mask = allowed.as_ref().map(|a| &a[k]);
                    let w = seq.sampler.weights(row, mask, edits);
                    let u = match keep || !exact {
                        true => seq.sampler.unit(),
                        false => seq.sampler.unit_at(0),
                    };
                    let lp = (seq.request.logprobs)
                        .filter(|_| keep)
                        .map(|top_n| TokenLogprob::drawn(&w, u, row, top_n));
                    weights.push(w);
                    units.push(u);
                    lps.push(lp);
                }
                Picked::Drawn(weights, units, lps)
            }
            (false, true, allowed) => {
                let allowed = allowed.unwrap_or_else(|| vec![Allowed::Any; ends.len()]);
                let mut edits: Vec<&[Edit]> = Vec::with_capacity(ends.len());
                for &(at, keep) in owners {
                    edits.push(if keep { &self.active[at].edits } else { &[] });
                }
                Picked::Ids(self.engine.last_edited(rows, &allowed, &edits)?)
            }
            (false, false, Some(allowed)) => Picked::Ids(self.engine.last_guided(rows, &allowed)?),
            (false, false, None) => Picked::Ids(self.engine.last(rows)?),
        };
        Ok(StepOut::Picked(picked))
    }

    fn turn(&mut self) -> Result<bool, Error> {
        self.drop_cancelled()?;
        self.policy.turn(&self.active, self.engine.context);
        self.admit()?;
        let mut read = self.read()?;
        while self.fit()? {
            self.admit()?;
            read |= self.read()?;
        }
        let scored = self.score_prompt()?;
        let (budget, mixed) = self.rows();
        let rows = loop {
            let seqs: Vec<&Seq> = self.active.iter().filter(|s| !s.scoring_prompt()).collect();
            let mut rows = self.policy.pick(&seqs, self.fold_budget(mixed));
            self.trim_rows(&mut rows);
            if rows.is_empty() {
                return Ok(read || scored);
            }
            match self.page(&rows) {
                Ok(()) => break rows,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => continue,
                Err(e) => return self.fail_over_budget(&rows, e),
            }
        };
        let ends = ends(&rows);
        let owners = self.owners(&rows, &ends);
        let sampling = self.active.iter().any(|s| !s.request.sampling.greedy());
        let launched = match self.launch_rows(&rows, &ends, &owners, budget, sampling) {
            Ok(out) => out,
            Err(e) => return self.fail_over_budget(&rows, e),
        };
        let mut picked = match launched {
            StepOut::Filled(early) => {
                self.launched(&owners, rows.len());
                let exact = self.engine.exact_sampled();
                for &(at, _) in &owners {
                    // Exact sampling: only kept picks take a uniform.
                    let seq = &mut self.active[at];
                    if sampling && !exact {
                        seq.sampler.unit();
                    }
                    let n = rows.iter().filter(|r| r.slot == seq.slot).count();
                    seq.advance(n, Target::Ids(&[]), None);
                }
                for &(at, _) in &owners {
                    self.save_points(at, !early)?;
                }
                return Ok(true);
            }
            StepOut::Picked(p) => p,
        };
        self.launched(&owners, rows.len());
        // Advance every slot before optional checkpoint saves.
        let (mut done, mut save, mut warm) = (Vec::new(), Vec::new(), Vec::new());
        let has_ple = self.engine.has_ple();
        for (i, seq) in self.active.iter_mut().enumerate() {
            let n = rows.iter().filter(|r| r.slot == seq.slot).count();
            let Some(k) = ends.iter().position(|e| rows[*e as usize].slot == seq.slot) else {
                continue;
            };
            let at_prefill = seq.fed + n <= seq.prompt_len;
            let lp = picked.take_lp(k);
            if let Some(reason) = seq.advance(n, picked.target(k), lp) {
                (seq.sink)(Event::Done(reason));
                done.push(i);
            } else {
                if has_ple && !seq.prefilling() {
                    warm.extend(seq.row(0));
                }
                save.push((i, at_prefill));
            }
        }
        if !warm.is_empty() {
            self.engine.warm_ple(warm);
        }
        let mut err = None;
        for (i, at_prefill) in save {
            err = err.or_else(|| self.save_points(i, at_prefill).err());
        }
        for i in done.into_iter().rev() {
            err = err.or_else(|| self.save_points(i, false).err());
            if let Err(e) = self.finish(i) {
                err.get_or_insert(e);
            }
        }
        err.map_or(Ok(true), Err)
    }
}
