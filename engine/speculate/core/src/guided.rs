//! Speculative grammar fast-forwarding and guided batch verify helpers.

use tessera_engine_hooks::guide::{Rules, settle};
use tessera_engine_hooks::sample::{Sampler, emit_token, send_done};
use tessera_engine_hooks::{
    Allowed, Event, Guide, Hooks, Reason, Request, Row, Sink, TokenLogprob,
};

/// Upper bound on speculative tokens plus fast-forwarded forced spans.
pub const MAX_FF_BLOCK: usize = 16;

use tessera_engine_hooks::sample::plan::WalkPlan;

fn ban_rule(mut rules: Rules, stop: &[u32], min_left: usize, words: Option<usize>) -> Rules {
    if min_left > 0 && !stop.is_empty() {
        rules.0 = rules.0.ban(stop, words);
    }
    rules
}

/// Walks `drafts` across a guide fork, splicing forced spans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk_ff(
    guide: &dyn Guide,
    first: Rules,
    drafts: &[u32],
    max_block: usize,
    stop: &[u32],
    min_left: usize,
    ban_words: Option<Option<usize>>,
    fits: impl Fn(&Rules) -> bool,
) -> WalkPlan {
    let mut tokens = Vec::new();
    let mut forced = Vec::new();
    let mut rules = vec![first];
    if max_block == 0 || drafts.is_empty() {
        return WalkPlan {
            tokens,
            forced,
            rules,
        };
    }
    let open = rules[0].0.allows(drafts[0]);
    let Some(mut fork) = guide.fork().filter(|_| open) else {
        return WalkPlan {
            tokens,
            forced,
            rules,
        };
    };
    let mut di = 0usize;
    while di < drafts.len() {
        let d = drafts[di];
        if tokens.len() >= max_block || !rules[rules.len() - 1].0.allows(d) {
            break;
        }
        if fork.accept(d).is_err() {
            break;
        }
        if tokens.len() >= min_left && stop.contains(&d) {
            tokens.push(d);
            forced.push(false);
            rules.push((Allowed::Any, Vec::new()));
            break;
        }
        let room = max_block - tokens.len() - 1;
        let mut span = Vec::new();
        let settled = settle(&mut *fork, |id| {
            if tokens.len() + 1 + span.len() >= min_left && stop.contains(&id) {
                return Some(Reason::Stop);
            }
            if span.len() >= room {
                return Some(Reason::Length);
            }
            span.push(id);
            None
        });
        match settled {
            Ok(raw_next) => {
                let left = min_left.saturating_sub(tokens.len() + 1 + span.len());
                let next = match ban_words {
                    Some(w) => ban_rule(raw_next, stop, left, w),
                    None => raw_next,
                };
                if !fits(&next) {
                    break;
                }
                let matched = drafts[di + 1..].starts_with(&span);
                let skip = span.len();
                tokens.push(d);
                forced.push(false);
                for f in span {
                    tokens.push(f);
                    forced.push(true);
                    rules.push((Allowed::Any, Vec::new()));
                }
                rules.push(next);
                if !matched {
                    break;
                }
                di += 1 + skip;
            }
            Err(Reason::Stop) => {
                tokens.push(d);
                forced.push(false);
                for f in span {
                    tokens.push(f);
                    forced.push(true);
                    rules.push((Allowed::Any, Vec::new()));
                }
                rules.push((Allowed::Any, Vec::new()));
                break;
            }
            _ => break,
        }
    }
    WalkPlan {
        tokens,
        forced,
        rules,
    }
}

/// Guided state and queued forced tokens for one sequence.
pub struct GuidedSeq {
    guide: Option<Box<dyn Guide>>,
    stop: Vec<u32>,
    min_left: usize,
    forks: bool,
    remote: bool,
    queue: Vec<u32>,
    next: Rules,
}

impl GuidedSeq {
    /// Extracts the guide and optional `min_tokens` hold from `request`.
    pub fn of(request: &mut Request) -> Option<Self> {
        let guide = request.guide.take();
        let hold = request.min_tokens > 0 && !request.stop.is_empty();
        if guide.is_none() && !hold {
            return None;
        }
        let forks = guide.as_ref().is_none_or(|g| g.fork().is_some());
        let stop = if hold {
            request.stop.clone()
        } else {
            Vec::new()
        };
        Some(Self {
            guide,
            stop,
            min_left: if hold { request.min_tokens } else { 0 },
            forks,
            remote: false,
            queue: Vec::new(),
            next: (Allowed::Any, Vec::new()),
        })
    }

    /// Creates a follower mirror controlled by rank 0.
    pub fn remote() -> Self {
        Self {
            guide: None,
            stop: Vec::new(),
            min_left: 0,
            forks: false,
            remote: true,
            queue: Vec::new(),
            next: (Allowed::Any, Vec::new()),
        }
    }

    /// Updates a follower mirror's forced queue and speculate flag.
    pub fn set_remote(&mut self, queue: Vec<u32>, can_spec: bool) {
        self.queue = queue;
        self.forks = can_spec;
    }

    /// Forced tokens queued for the next verify pass.
    pub fn queue(&self) -> &[u32] {
        &self.queue
    }

    /// Takes queued forced tokens, leaving the queue empty.
    pub fn take_queue(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.queue)
    }

    /// Drains `n` leading forced tokens from the queue.
    pub fn drain_front(&mut self, n: usize) -> Vec<u32> {
        self.queue.drain(..n).collect()
    }

    /// Raw guide rules for the pick immediately following `queue`.
    pub fn next(&self) -> &Rules {
        &self.next
    }

    /// Rules with `min_tokens` stop ban applied for greedy picks.
    pub fn greedy_next(&self, words: Option<usize>) -> Rules {
        ban_rule(self.next.clone(), &self.stop, self.min_left, words)
    }

    /// Remaining `min_tokens` hold count after queued forced tokens.
    pub fn min_left(&self) -> usize {
        self.min_left
    }

    /// Whether the guide can speculate drafts on `target` now.
    pub fn can_speculate(&self, target: &dyn Hooks, host_logits: bool) -> bool {
        if self.remote {
            return self.forks && self.queue.is_empty();
        }
        self.queue.is_empty()
            && self.forks
            && (host_logits || target.on_device(&self.greedy_next(target.words())))
    }

    /// Drains forced tokens into `queue`, then refreshes `next`.
    pub fn settle(
        &mut self,
        logprobs: Option<usize>,
        mut take_tok: impl FnMut(u32, Option<TokenLogprob>) -> Option<Reason>,
    ) -> Option<Reason> {
        let raw = if let Some(g) = &mut self.guide {
            let queue = &mut self.queue;
            let min_left = &mut self.min_left;
            let out = settle(&mut **g, |id| {
                let lp = logprobs.map(|n| TokenLogprob::forced(id, n));
                let reason = take_tok(id, lp);
                if reason.is_none() {
                    queue.push(id);
                    *min_left = min_left.saturating_sub(1);
                }
                reason
            });
            match out {
                Ok(next) => next,
                Err(reason) => return Some(reason),
            }
        } else {
            (Allowed::Any, Vec::new())
        };
        self.next = raw;
        None
    }

    /// Accepts `id`, emits it, and settles any forced followers.
    pub fn take_one(
        &mut self,
        id: u32,
        lp: Option<TokenLogprob>,
        logprobs: Option<usize>,
        mut take_tok: impl FnMut(u32, Option<TokenLogprob>) -> Option<Reason>,
    ) -> Option<Reason> {
        if let Some(g) = &mut self.guide
            && g.accept(id).is_err()
        {
            return Some(Reason::Guide);
        }
        self.min_left = self.min_left.saturating_sub(1);
        take_tok(id, lp).or_else(|| self.settle(logprobs, take_tok))
    }

    /// Builds the verify plan from queued tokens or `drafts`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        target: &dyn Hooks,
        drafts: Option<&[u32]>,
        max_block: usize,
        stop: &[u32],
        min_left: usize,
        ban_stop: bool,
        host_logits: bool,
    ) -> WalkPlan {
        let words = target.words();
        let first = if ban_stop {
            self.greedy_next(words)
        } else {
            self.next.clone()
        };
        if !self.queue.is_empty() {
            return WalkPlan::fixed(self.queue.clone(), first);
        }
        let Some(drafts) = drafts else {
            return WalkPlan::empty(first);
        };
        if let Some(g) = &self.guide {
            return walk_ff(
                &**g,
                first,
                drafts,
                max_block,
                stop,
                min_left,
                ban_stop.then_some(words),
                |r| host_logits || target.on_device(r),
            );
        }
        let mut tokens = Vec::new();
        let mut rules = vec![first];
        for &d in drafts.iter().take(max_block) {
            if !rules[rules.len() - 1].0.allows(d) {
                break;
            }
            if tokens.len() >= min_left && stop.contains(&d) {
                tokens.push(d);
                rules.push((Allowed::Any, Vec::new()));
                break;
            }
            let raw = (Allowed::Any, Vec::new());
            let next = if ban_stop {
                ban_rule(
                    raw,
                    &self.stop,
                    min_left.saturating_sub(tokens.len() + 1),
                    words,
                )
            } else {
                raw
            };
            if !host_logits && !target.on_device(&next) {
                break;
            }
            tokens.push(d);
            rules.push(next);
        }
        let n = tokens.len();
        WalkPlan {
            tokens,
            forced: vec![false; n],
            rules,
        }
    }

    /// Commits accepted plan tokens and `bonus`, draining fast-forwarded runs.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_accepted(
        &mut self,
        plan: &WalkPlan,
        fixed: usize,
        accepted: usize,
        bonus: u32,
        mut lps: Vec<Option<TokenLogprob>>,
        logprobs: Option<usize>,
        mut take_tok: impl FnMut(u32, Option<TokenLogprob>) -> Option<Reason>,
    ) -> Option<Reason> {
        self.queue.clear();
        let mut lp_idx = 0usize;
        let mut ff_pos = 0usize;
        for i in fixed..accepted {
            if plan.forced[i] {
                debug_assert_eq!(self.queue.get(ff_pos).copied(), Some(plan.tokens[i]));
                ff_pos += 1;
                continue;
            }
            if ff_pos > 0 {
                self.queue.drain(..ff_pos);
                ff_pos = 0;
            }
            let lp = lps.get_mut(lp_idx).and_then(Option::take);
            lp_idx += 1;
            if let Some(reason) = self.take_one(plan.tokens[i], lp, logprobs, &mut take_tok) {
                return Some(reason);
            }
        }
        if ff_pos > 0 {
            self.queue.drain(..ff_pos);
        }
        let bonus_lp = lps.get_mut(lp_idx).and_then(Option::take);
        self.take_one(bonus, bonus_lp, logprobs, take_tok)
    }
}

/// Mutable sink, counter, and sampler state for batched emission.
pub struct EmitCtx<'a> {
    pub request: &'a Request,
    pub emitted: &'a mut usize,
    pub cancelled: &'a mut bool,
    pub sink: &'a mut Option<Sink>,
    pub sampler: &'a mut Sampler,
}

impl EmitCtx<'_> {
    /// Emits one token without sending `Event::Done`.
    pub fn emit_one(
        &mut self,
        sent: &mut usize,
        id: u32,
        lp: Option<TokenLogprob>,
    ) -> Option<Reason> {
        self.sampler.saw(&[id]);
        let out = (&mut *self.cancelled, &mut *self.sink);
        emit_token(self.request, self.emitted, out, sent, id, lp)
    }

    /// Sends `Event::Done(reason)` when active and uncancelled.
    pub fn finish(&mut self, done: Option<Reason>) {
        send_done(done, *self.cancelled, self.sink);
    }
}

/// Settles initial forced tokens before prompt prefill begins.
pub(crate) fn settle_admitted(
    request: &mut Request,
    sink: &mut Option<Sink>,
    max_ctx: usize,
) -> (Option<GuidedSeq>, Sampler, usize, bool, Option<Reason>) {
    let mut sampler = Sampler::of(request);
    let Some(mut guided) = GuidedSeq::of(request) else {
        return (None, sampler, 0, false, None);
    };
    let (mut emitted, mut cancelled, mut sent) = (0usize, false, 0usize);
    let done = {
        let mut ctx = EmitCtx {
            request,
            emitted: &mut emitted,
            cancelled: &mut cancelled,
            sink,
            sampler: &mut sampler,
        };
        let done = guided.settle(request.logprobs, |id, lp| ctx.emit_one(&mut sent, id, lp));
        if done.is_some() {
            ctx.finish(done);
        }
        done
    };
    if done.is_some() {
        return (Some(guided), sampler, emitted, cancelled, done);
    }
    let forced = guided.take_queue();
    if request.tokens.len() + forced.len() > max_ctx {
        let reason = Some(Reason::Context);
        if !cancelled && let Some(cb) = sink {
            let _ = cb(Event::Done(Reason::Context));
        }
        return (Some(guided), sampler, emitted, cancelled, reason);
    }
    request.tokens.extend(forced);
    (Some(guided), sampler, emitted, cancelled, None)
}

/// Per-sequence verify plan and prior forced-queue length.
pub struct GuidedVerify {
    pub plan: WalkPlan,
    pub fixed: usize,
}

/// Packed verify batch for guided and mixed active slots.
pub struct GuidedBatch {
    pub plans: Vec<GuidedVerify>,
    pub rows: Vec<Row>,
    pub spans: Vec<(usize, usize)>,
    pub pick_rows: Vec<u32>,
    pub pick_rules: Vec<Rules>,
    pub pick_counts: Vec<usize>,
}

/// One active slot's inputs to `pack_guided_batch`.
pub struct GuidedSlot<'a> {
    pub slot: u32,
    pub start: usize,
    pub anchor: u32,
    pub drafts: &'a [u32],
    pub room: usize,
    pub stop: &'a [u32],
    pub min_left: usize,
    pub ban_stop: bool,
    pub host_logits: bool,
    pub guided: Option<&'a GuidedSeq>,
}

/// Builds a `GuidedBatch` from slot cursors and verify plans.
pub(crate) fn batch_from_plans(
    slots: &[(u32, usize, u32)],
    plans: Vec<GuidedVerify>,
) -> GuidedBatch {
    let mut rows = Vec::new();
    let mut spans = Vec::with_capacity(slots.len());
    let mut pick_rows = Vec::new();
    let mut pick_rules = Vec::new();
    let mut pick_counts = Vec::with_capacity(slots.len());
    for (&(slot, start, anchor), gv) in slots.iter().zip(&plans) {
        let off = rows.len();
        let k = gv.plan.tokens.len();
        spans.push((off, k));
        for (idx, token) in [anchor]
            .into_iter()
            .chain(gv.plan.tokens.iter().copied())
            .enumerate()
        {
            rows.push(Row {
                slot,
                token,
                position: (start + idx) as u32,
            });
        }
        let (pr, prules) = gv.plan.pick_rows(off);
        pick_counts.push(pr.len());
        pick_rows.extend(pr);
        pick_rules.extend(prules);
    }
    GuidedBatch {
        plans,
        rows,
        spans,
        pick_rows,
        pick_rules,
        pick_counts,
    }
}

/// Packs guided and unguided active slots into one verify batch.
pub fn pack_guided_batch(target: &dyn Hooks, slots: &[GuidedSlot<'_>]) -> GuidedBatch {
    let mut plans = Vec::with_capacity(slots.len());
    let mut cursors = Vec::with_capacity(slots.len());
    for s in slots {
        let gv = match s.guided {
            Some(g) => {
                let fixed = g.queue().len();
                let max_block = s.room.min(MAX_FF_BLOCK);
                let drafts = (!s.drafts.is_empty()).then_some(s.drafts);
                let plan = g.plan(
                    target,
                    drafts,
                    max_block,
                    s.stop,
                    s.min_left,
                    s.ban_stop,
                    s.host_logits,
                );
                GuidedVerify { plan, fixed }
            }
            None => {
                let k = s.drafts.len().min(s.room);
                GuidedVerify {
                    plan: WalkPlan::unguided(s.drafts[..k].to_vec()),
                    fixed: 0,
                }
            }
        };
        cursors.push((s.slot, s.start, s.anchor));
        plans.push(gv);
    }
    batch_from_plans(&cursors, plans)
}

/// Splits lengths into contiguous ranges summing within `cap`.
pub fn chunk_ranges(
    lens: impl ExactSizeIterator<Item = usize>,
    cap: usize,
) -> Vec<std::ops::Range<usize>> {
    let items: Vec<usize> = lens.collect();
    let (mut out, mut at) = (Vec::new(), 0usize);
    while at < items.len() {
        let (mut end, mut sum) = (at, 0usize);
        while end < items.len() && (end == at || sum + items[end] <= cap) {
            sum += items[end];
            end += 1;
        }
        out.push(at..end);
        at = end;
    }
    out
}

/// Applies accepted tokens for a guided slot and checks context.
#[allow(clippy::too_many_arguments)]
pub fn finish_guided_step(
    guided: &mut GuidedSeq,
    gv: &GuidedVerify,
    accepted: usize,
    bonus: u32,
    lps: Vec<Option<TokenLogprob>>,
    start: usize,
    max_ctx: usize,
    ctx: &mut EmitCtx<'_>,
) -> (Option<Reason>, usize) {
    let mut sent = 0usize;
    let done = guided.apply_accepted(
        &gv.plan,
        gv.fixed,
        accepted,
        bonus,
        lps,
        ctx.request.logprobs,
        |id, lp| ctx.emit_one(&mut sent, id, lp),
    );
    let done =
        done.or_else(|| (start + guided.queue().len() >= max_ctx).then_some(Reason::Context));
    ctx.finish(done);
    (done, sent)
}
