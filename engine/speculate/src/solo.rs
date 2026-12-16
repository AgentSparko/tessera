//! Solo SPMD speculative loop and its request wire.

use crate::batch_spec::guided::pick_guided_anchor;
use crate::guided_wire::{
    PrefillOut, VerifyOutRow, solo_plan, sync_admit_raw, sync_one, sync_outcomes, sync_prefill,
};
use crate::spec_len::SpecStats;
use crate::spec_loop::verify_tree_round;
use std::time::Instant;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::lanes::{Lanes, decode_patches, encode_patches};
use tessera_engine_hooks::sample::{
    DEFAULT_PROMPT_LP_MIB, PromptLpPlan, Sampler, Sampling, Target, accept, prompt_lp_chunk,
    take_lp,
};
use tessera_engine_hooks::{
    Error, Event, GumbelKey, Head, Hooks, Reason, Request, Row, TapsBuf, TokenLogprob,
};
use tessera_speculate_core::guided::{GuidedSeq, MAX_FF_BLOCK};
use tessera_speculate_tree::{MAX_TREE_NODES, SpecTree, TreeConfig};

/// Wire tag identifying an SPMD speculative request header.
const SPEC_REQ_TAG: u32 = 1;
/// Wire tag identifying an SPMD Gumbel-coupled request header.
const SPEC_REQ_GUMBEL_TAG: u32 = 2;
/// Wire tag identifying an SPMD speculative request header with `draft_temp_cap`.
const SPEC_REQ_CAP_TAG: u32 = 3;
/// Wire tag for an SPMD speculative request with tree config.
const SPEC_REQ_TREE_TAG: u32 = 4;
/// Wire tag for an SPMD guided speculative request header.
const SPEC_REQ_GUIDED_TAG: u32 = 5;

/// Rounds between cross-rank FNV-1a determinism and stop checks.
const SYNC_EVERY: usize = 64;

/// Initial FNV-1a seed for cross-rank determinism digests.
pub(crate) const FNV_SEED: u32 = 2166136261;

/// Mixes `v` into an FNV-1a digest `h`.
pub(crate) fn fnv_u32(h: &mut u32, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ b as u32).wrapping_mul(16777619);
    }
}

/// Appends rows for `tokens` at positions from `start`.
pub(crate) fn span(
    rows: &mut Vec<Row>,
    slot: u32,
    start: usize,
    tokens: impl IntoIterator<Item = u32>,
) {
    for (i, token) in tokens.into_iter().enumerate() {
        rows.push(Row {
            slot,
            token,
            position: (start + i) as u32,
        });
    }
}

/// Speculative request with chunk limit, coupling, cap, and tree config.
pub(crate) struct SpecReq {
    pub(crate) request: Request,
    pub(crate) chunk: Option<usize>,
    pub(crate) gumbel: bool,
    pub(crate) draft_temp_cap: Option<f32>,
    pub(crate) tree: Option<TreeConfig>,
    pub(crate) guided: bool,
}

/// Mapped context limit for slot zero on fixed-pool paged targets.
pub(crate) fn solo_max_ctx(target: &dyn Hooks) -> usize {
    let ctx = target.context();
    target
        .lanes()
        .filter(|l| (target.slots() > 1 && l.shared()) || l.split() || l.tiered())
        .map_or(ctx, |l| ctx.min(l.kv_pages() * l.page))
}

/// Maps slot zero for a shared paged pool.
fn solo_cap(target: &mut dyn Hooks) -> usize {
    let ctx = target.context();
    match target.lanes_mut() {
        Some(lanes) if lanes.shared() => ctx.min(lanes.map_solo()),
        Some(lanes) => ctx.min(lanes.pages() * lanes.page),
        None => ctx,
    }
}

/// Validates a request and broadcasts its header once to followers.
pub(crate) fn start_req(
    target: &mut dyn Hooks,
    spec_req: &mut SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    extra: impl FnOnce(&mut Writer),
) -> Result<bool, Error> {
    spec_req.request.sampling = spec_req.request.sampling.seeded();
    spec_req.guided = spec_req.request.is_guided();
    let request = &spec_req.request;
    let cap = solo_cap(target);
    if request.tokens.is_empty() || request.tokens.len() > cap {
        let _ = emit(Event::Done(Reason::Context));
        return Ok(false);
    }
    if request.max_tokens == 0 && request.prompt_logprobs.is_none() {
        let _ = emit(Event::Done(Reason::Length));
        return Ok(false);
    }
    target.set_slot_visual(0, request.visual.clone());
    if target.rank() == Some(0) {
        let patches = target.lanes().map(Lanes::pending).unwrap_or_default();
        let mut w = Writer(Vec::new());
        if spec_req.guided {
            let flags =
                u32::from(spec_req.gumbel) | (u32::from(spec_req.draft_temp_cap.is_some()) << 1);
            w.u32(SPEC_REQ_GUIDED_TAG)
                .u32(spec_req.chunk.unwrap_or(0) as u32)
                .u32(flags)
                .u32(spec_req.draft_temp_cap.unwrap_or(0.0).to_bits());
        } else if let Some(tree) = spec_req.tree {
            let flags = u32::from(spec_req.gumbel)
                | (u32::from(spec_req.draft_temp_cap.is_some()) << 1)
                | (u32::from(tree.cost_prune) << 2);
            w.u32(SPEC_REQ_TREE_TAG)
                .u32(spec_req.chunk.unwrap_or(0) as u32)
                .u32(flags)
                .u32(spec_req.draft_temp_cap.unwrap_or(0.0).to_bits())
                .u32(tree.budget as u32)
                .u32(tree.max_width as u32)
                .u32(tree.max_depth as u32)
                .u32(tree.temp.to_bits())
                .u32(tree.gumbel_tau.to_bits())
                .u32(tree.gumbel_mix.to_bits())
                .u32(tree.min_prob.to_bits());
        } else if let Some(cap) = spec_req.draft_temp_cap {
            w.u32(SPEC_REQ_CAP_TAG)
                .u32(spec_req.chunk.unwrap_or(0) as u32)
                .u32(u32::from(spec_req.gumbel))
                .u32(cap.to_bits());
        } else {
            let tag = if spec_req.gumbel {
                SPEC_REQ_GUMBEL_TAG
            } else {
                SPEC_REQ_TAG
            };
            w.u32(tag).u32(spec_req.chunk.unwrap_or(0) as u32);
        }
        request.encode(&mut w);
        encode_patches(&mut w, &patches);
        extra(&mut w);
        target.told(&w.0)?;
    }
    Ok(true)
}

type DecodedReq<T> = (SpecReq, Vec<(u32, Vec<u32>)>, T);

fn decode_req<T>(
    bytes: &[u8],
    extra: impl FnOnce(&mut Reader) -> Option<T>,
) -> Option<DecodedReq<T>> {
    let mut r = Reader(bytes);
    let tag = r.u32()?;
    let (chunk, gumbel, draft_temp_cap, tree, guided) = match tag {
        SPEC_REQ_TAG => (r.u32()? as usize, false, None, None, false),
        SPEC_REQ_GUMBEL_TAG => (r.u32()? as usize, true, None, None, false),
        SPEC_REQ_CAP_TAG => {
            let chunk = r.u32()? as usize;
            let gumbel = r.u32()? != 0;
            let cap = f32::from_bits(r.u32()?);
            if !cap.is_finite() || cap < 0.0 {
                return None;
            }
            (chunk, gumbel, Some(cap), None, false)
        }
        SPEC_REQ_TREE_TAG => {
            let chunk = r.u32()? as usize;
            let flags = r.u32()?;
            let gumbel = (flags & 1) != 0;
            let raw_cap = f32::from_bits(r.u32()?);
            let cap = if (flags & 2) != 0 {
                if !raw_cap.is_finite() || raw_cap < 0.0 {
                    return None;
                }
                Some(raw_cap)
            } else {
                None
            };
            let budget = r.u32()? as usize;
            let max_width = r.u32()? as usize;
            let max_depth = r.u32()? as usize;
            let temp = f32::from_bits(r.u32()?);
            let gumbel_tau = f32::from_bits(r.u32()?);
            let gumbel_mix = f32::from_bits(r.u32()?);
            let min_prob = f32::from_bits(r.u32()?);
            let cost_prune = (flags & 4) != 0;
            if budget <= 1
                || !temp.is_finite()
                || !gumbel_tau.is_finite()
                || !gumbel_mix.is_finite()
                || !min_prob.is_finite()
            {
                return None;
            }
            let cfg = TreeConfig {
                budget: budget.min(MAX_TREE_NODES),
                max_width: max_width.max(1),
                max_depth,
                temp,
                gumbel_tau,
                gumbel_mix: gumbel_mix.clamp(0.0, 1.0),
                min_prob: min_prob.clamp(0.0, 1.0),
                cost_prune,
            };
            (chunk, gumbel, cap, Some(cfg), false)
        }
        SPEC_REQ_GUIDED_TAG => {
            let (chunk, flags, raw_cap) = (r.u32()? as usize, r.u32()?, f32::from_bits(r.u32()?));
            let cap = if (flags & 2) != 0 {
                if !raw_cap.is_finite() || raw_cap < 0.0 {
                    return None;
                }
                Some(raw_cap)
            } else {
                None
            };
            (chunk, (flags & 1) != 0, cap, None, true)
        }
        _ => return None,
    };
    let request = Request::decode(&mut r)?;
    let patches = decode_patches(&mut r)?;
    let policy = extra(&mut r)?;
    let req = SpecReq {
        request,
        chunk: (chunk > 0).then_some(chunk),
        gumbel,
        draft_temp_cap,
        tree,
        guided,
    };
    r.is_empty().then_some((req, patches, policy))
}

/// Decodes rank 0's bytes. Empty bytes dismiss and give None.
pub(crate) fn decode_told<T>(
    told: &[u8],
    decode: impl FnOnce(&[u8]) -> Option<T>,
) -> Result<Option<T>, Error> {
    if told.is_empty() {
        return Ok(None);
    }
    decode(told).ok_or(Error::Wire).map(Some)
}

/// Shared follower outer loop receiving SPMD speculative requests.
pub(crate) fn follow_loop<T>(
    target: &mut dyn Hooks,
    mut decode: impl FnMut(&mut Reader) -> Option<T>,
    mut run: impl FnMut(&mut dyn Hooks, SpecReq, T) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = target.told(&mine)? else {
            return Ok(());
        };
        let decoded = decode_told(&told, |b| decode_req(b, &mut decode))?;
        let Some((req, patches, policy)) = decoded else {
            return Ok(());
        };
        if let Some(lanes) = target.lanes_mut()
            && !patches.is_empty()
        {
            lanes.apply(&patches);
        }
        let res = run(target, req, policy);
        target.clear_slot_visual_local(0);
        res?;
    }
}

struct LoopState {
    stats: SpecStats,
    sim_emitted: usize,
    stopped: bool,
    hash: u32,
    sampler: Sampler,
}

impl LoopState {
    /// Takes `id`, and moves the thinking limit past it.
    fn take(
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
}

/// Draft start, anchor and remaining tokens.
type DraftMeta = (usize, u32, usize);
/// Verify start, spec counts, commit rows and verify ms.
type AdvMeta = (usize, (usize, usize), usize, f64);

/// Prompt tail and first anchor after prefill.
pub(crate) struct Prefilled<'p> {
    /// Start row of the last prefill step.
    pub(crate) pos: usize,
    pub(crate) prompt: &'p [u32],
    pub(crate) anchor: u32,
    pub(crate) taps: TapsBuf,
}

/// Solo drafter proposal: none, linear chain, or speculative tree.
pub(crate) enum DraftProposal {
    None,
    Linear(Vec<u32>),
    Tree(SpecTree),
}

/// Drafter driven by the solo speculative loop.
pub(crate) trait SoloDraft {
    /// Draft state for one request.
    type State;

    /// Takes one prefill chunk and its taps.
    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error>;

    /// Makes the draft state after the first anchor.
    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<Self::State, Error>;

    /// Drafts tokens after the anchor, or `None` for no draft.
    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        state: &mut Self::State,
        meta: DraftMeta,
        gkey: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error>;

    /// Proposes a linear chain or speculative tree after the anchor.
    fn draft_proposal(
        &mut self,
        target: &mut dyn Hooks,
        state: &mut Self::State,
        meta: DraftMeta,
        gkey: Option<GumbelKey>,
    ) -> Result<DraftProposal, Error> {
        Ok(match self.draft(target, state, meta, gkey)? {
            Some(v) => DraftProposal::Linear(v),
            None => DraftProposal::None,
        })
    }

    /// Takes the verified tokens and their taps.
    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        state: &mut Self::State,
        meta: AdvMeta,
        verified: (&[u32], TapsBuf),
        stats: &mut SpecStats,
        logits: Option<(&[f32], usize)>,
    ) -> Result<(), Error>;

    /// Arms tap overlap for the next verify step.
    fn prep_overlap(
        &mut self,
        _state: &Self::State,
        _start: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }

    /// Takes the tap address when verify taps are ready.
    fn on_taps(&mut self, _addr: u64) -> Result<(), Error> {
        Ok(())
    }

    /// Splits verified counts into drafter and suffix parts.
    fn split_spec(
        &self,
        _state: &Self::State,
        spec_n: usize,
        spec_acc: usize,
    ) -> ((usize, usize), (usize, usize)) {
        ((spec_n, spec_acc), (0, 0))
    }
}

/// Shared SPMD speculative decode loop for one sequence.
pub(crate) fn run_solo<D: SoloDraft>(
    target: &mut dyn Hooks,
    drafter: &mut D,
    spec_req: SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let ranked = target.rank().is_some();
    let lead = crate::is_lead(target);
    let mut request = spec_req.request;
    let mut st = LoopState {
        stats: SpecStats::default(),
        sim_emitted: 0,
        stopped: false,
        hash: FNV_SEED,
        sampler: Sampler::of(&request)
            .with_gumbel(spec_req.gumbel)
            .with_draft_temp_cap(spec_req.draft_temp_cap),
    };
    let sampling = !request.fast_greedy();
    let mut prompt = std::mem::take(&mut request.tokens);
    let mut guided = if lead {
        GuidedSeq::of(&mut request)
    } else if spec_req.guided {
        Some(GuidedSeq::remote())
    } else {
        None
    };
    let done = 'run: {
        if let Some(g) = &mut guided {
            if lead {
                let reason = g.settle(request.logprobs, |id, lp| {
                    st.take(&request, (id, lp), lead, emit)
                });
                let forced = if reason.is_some() {
                    Vec::new()
                } else {
                    g.take_queue()
                };
                if ranked {
                    let _ =
                        sync_admit_raw(target, Some((reason.is_some(), st.sim_emitted, &forced)))?;
                }
                if let Some(reason) = reason {
                    break 'run Some(reason);
                }
                prompt.extend(forced);
            } else {
                let (early, emitted, forced) = sync_admit_raw(target, None)?.ok_or(Error::Wire)?;
                if early {
                    break 'run Some(Reason::Stop);
                }
                st.sim_emitted = emitted;
                st.sampler.saw(&forced);
                prompt.extend(forced);
            }
        }
        let cap = target.lanes().map_or(target.context(), |l| {
            target.context().min(l.pages() * l.page)
        });
        if prompt.len() > cap {
            break 'run Some(Reason::Context);
        }
        let n = prompt.len();
        let raw_step = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS);
        let step = match request.prompt_logprobs {
            Some(_) => {
                let vocab = target.vocab().ok_or(Error::Scores)?;
                let mib = target
                    .knob("batch", "prompt_lp_mib")
                    .unwrap_or(DEFAULT_PROMPT_LP_MIB);
                prompt_lp_chunk(vocab, raw_step, mib).min(n).max(1)
            }
            None => raw_step.min(n).max(1),
        };
        let need_taps = request.max_tokens.saturating_sub(st.sim_emitted) > 1;
        let mut pos = 0usize;
        let (id, lp, taps) = if let Some(top_n) = request.prompt_logprobs {
            loop {
                let len = step.min(n - pos);
                let mut rows = Vec::with_capacity(len);
                span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
                let rem = request.max_tokens.saturating_sub(st.sim_emitted);
                let plan = PromptLpPlan::of(pos, len, n, rem, 0);
                if plan.pick_n == 0 {
                    break 'run Some(Reason::Length);
                }
                let picks = plan.picks();
                let (mut logits, vocab, taps) =
                    target.logits_local(&rows, &picks, need_taps, false)?;
                if lead && plan.scored() > 0 && !st.stopped {
                    let targets = &prompt[pos + 1..pos + 1 + plan.score_n];
                    let slice = &logits[..plan.scored() * vocab];
                    let scored: Vec<TokenLogprob> =
                        TokenLogprob::score_rows(targets, slice, vocab, top_n)
                            .into_iter()
                            .flatten()
                            .collect();
                    if !emit(Event::PromptLogprobs(scored)) {
                        st.stopped = true;
                        if !ranked {
                            return Ok(st.stats);
                        }
                    }
                }
                if !plan.is_last {
                    if need_taps {
                        drafter.on_chunk(target, pos, &prompt, len, taps.expect("taps"))?;
                    }
                    pos += len;
                    continue;
                }
                if !plan.need_gen {
                    break 'run Some(Reason::Length);
                }
                let row = &mut logits[plan.scored() * vocab..(plan.scored() + 1) * vocab];
                let (id, lp) = match &guided {
                    Some(_) if !lead => (0, None),
                    Some(g) if request.fast_greedy() => {
                        let next = g.greedy_next(target.words());
                        let mut s = Sampler::new(Sampling::default());
                        (s.draw_row(row, Some(&next.0), &next.1), None)
                    }
                    Some(g) => {
                        let n = g.next();
                        let h = (&request.stop[..], g.min_left());
                        st.sampler
                            .draw_lp_held(row, Some(&n.0), &n.1, h, request.logprobs)
                    }
                    None => {
                        let h = (
                            &request.stop[..],
                            request.min_tokens.saturating_sub(st.sim_emitted),
                        );
                        st.sampler.draw_lp_held(row, None, &[], h, request.logprobs)
                    }
                };
                break (id, lp, taps);
            }
        } else {
            let end = match guided.is_some() || sampling {
                true => n - 1,
                false => (n - 1) / step * step,
            };
            while pos < end {
                let len = step.min(end - pos);
                let mut rows = Vec::with_capacity(len);
                span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
                if need_taps {
                    let taps = target.step_taps_only(&rows)?;
                    drafter.on_chunk(target, pos, &prompt, len, taps)?;
                } else {
                    target.fill_local(&rows)?;
                }
                pos += len;
            }
            let mut last_rows = Vec::with_capacity(n - pos);
            span(&mut last_rows, 0, pos, prompt[pos..].iter().copied());
            if let Some(g) = &guided {
                pick_guided_anchor(target, &last_rows, &request, g, &mut st.sampler, need_taps)?
            } else if sampling {
                let (mut logits, _, taps) =
                    target.logits_local(&last_rows, &[0], need_taps, false)?;
                let min_left = request.min_tokens.saturating_sub(st.sim_emitted);
                let (id, lp) = st.sampler.draw_lp_held(
                    &mut logits,
                    None,
                    &[],
                    (&request.stop, min_left),
                    request.logprobs,
                );
                (id, lp, taps)
            } else {
                let last = [last_rows.len() as u32 - 1];
                let (ids, taps) =
                    target.launch_local(&last_rows, &last, Head::Full(None), need_taps, false)?;
                (ids[0], None, taps)
            }
        };
        let mut anchor = if let Some(g) = &mut guided {
            if lead {
                fnv_u32(&mut st.hash, id);
                let reason = take_one(&mut guided, &request, &mut st, (id, lp), lead, emit);
                if ranked {
                    let g = guided.as_ref().expect("guided seq");
                    let out = PrefillOut {
                        anchor: id,
                        emitted: st.sim_emitted,
                        done: reason.is_some(),
                        can_spec: g.can_speculate(target, sampling),
                        queue: g.queue().to_vec(),
                        cursor: st.sampler.cursor(),
                    };
                    let _ = sync_one(target, Some(out), sync_prefill)?;
                }
                if let Some(reason) = reason {
                    break 'run Some(reason);
                }
                id
            } else {
                let o = sync_one(target, None, sync_prefill)?.ok_or(Error::Wire)?;
                fnv_u32(&mut st.hash, o.anchor);
                st.sim_emitted = o.emitted;
                st.sampler.set_cursor(o.cursor);
                st.sampler.saw(&[o.anchor]);
                st.sampler.saw(&o.queue);
                g.set_remote(o.queue, o.can_spec);
                if o.done {
                    break 'run Some(Reason::Stop);
                }
                o.anchor
            }
        } else {
            fnv_u32(&mut st.hash, id);
            if let Some(reason) = take_one(&mut guided, &request, &mut st, (id, lp), lead, emit) {
                break 'run Some(reason);
            }
            id
        };
        if !ranked && st.stopped {
            return Ok(st.stats);
        }
        let taps = taps.expect("taps when more tokens follow");
        let at = Prefilled {
            pos,
            prompt: &prompt,
            anchor,
            taps,
        };
        let mut state = drafter.init(target, at)?;
        let mut start = n;
        let mut round = 0usize;
        let max_ctx = solo_max_ctx(target);
        let q_cap = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(tessera_lower::RING_CHUNK)
            .min(max_ctx)
            .saturating_sub(1)
            .max(1);
        while st.sim_emitted < request.max_tokens {
            let fixed = guided.as_ref().map_or(0, |g| g.queue().len());
            if start + fixed >= max_ctx {
                break 'run Some(Reason::Context);
            }
            let remaining = request.max_tokens - st.sim_emitted;
            if let Some(g) = &mut guided
                && g.queue().len() > q_cap
            {
                if remaining > 1 {
                    let _ = drafter.draft(target, &mut state, (start, anchor, 0), None)?;
                }
                let take_n = q_cap.min(g.queue().len() - 1).max(1);
                let chunk = g.drain_front(take_n);
                let mut rows = Vec::with_capacity(take_n);
                span(
                    &mut rows,
                    0,
                    start,
                    [anchor]
                        .into_iter()
                        .chain(chunk[..take_n - 1].iter().copied()),
                );
                if remaining > 1 {
                    let taps = target.step_taps_only(&rows)?;
                    let mut discard = SpecStats::default();
                    let meta = (start, (0, 0), take_n, 0.0);
                    let verified = (&chunk[..], taps);
                    drafter.advance(target, &mut state, meta, verified, &mut discard, None)?;
                } else {
                    target.fill_local(&rows)?;
                }
                start += take_n;
                anchor = chunk[take_n - 1];
                continue;
            }
            let speculate = guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(target, sampling));
            let draft_rem = if speculate {
                remaining
            } else if remaining > 1 {
                0
            } else {
                1
            };
            let gkey = st.sampler.gumbel_key(0);
            let proposal =
                drafter.draft_proposal(target, &mut state, (start, anchor, draft_rem), gkey)?;
            if let DraftProposal::Tree(ref tree) = proposal
                && target.has_tree_verify()
                && guided.is_none()
                && request.min_tokens == 0
            {
                let need_taps = remaining > 1;
                let tr = verify_tree_round(
                    target,
                    tree,
                    start,
                    sampling,
                    &request,
                    &mut st.sampler,
                    need_taps,
                )?;
                if lead && !st.stopped && tr.spec_n > 0 {
                    SpecStats::record_verify_ms(tr.verify_ms);
                    SpecStats::record_tree_nodes(tree.len().saturating_sub(1));
                    st.stopped = !st.stats.record_emit(tr.spec_n, tr.spec_acc, emit);
                }
                for v in [start as u32, tree.len() as u32] {
                    fnv_u32(&mut st.hash, v);
                }
                for &tok in tree.tokens() {
                    fnv_u32(&mut st.hash, tok);
                }
                for v in [tr.spec_acc as u32, tr.bonus] {
                    fnv_u32(&mut st.hash, v);
                }
                let mut step_lps = tr.step_lps;
                let mut ended = None;
                for (idx, &id) in tr.posterior.iter().enumerate() {
                    let lp = step_lps.get_mut(idx).and_then(Option::take);
                    ended = st.take(&request, (id, lp), lead, emit);
                    if ended.is_some() {
                        break;
                    }
                }
                fnv_u32(&mut st.hash, st.sim_emitted as u32);
                round += 1;
                if ended.is_some() {
                    break 'run ended;
                }
                if !ranked && st.stopped {
                    return Ok(st.stats);
                }
                if ranked && round.is_multiple_of(SYNC_EVERY) && target.sync(st.stopped, st.hash)? {
                    return Ok(st.stats);
                }
                let commit = tr.posterior.len();
                let mut discard = SpecStats::default();
                if let Some(kept) = tr.taps {
                    let s = if lead && !st.stopped {
                        &mut st.stats
                    } else {
                        &mut discard
                    };
                    let meta = (start, (tr.spec_n, tr.spec_acc), commit, tr.verify_ms);
                    drafter.advance(target, &mut state, meta, (&tr.posterior, kept), s, None)?;
                }
                start += commit;
                anchor = tr.bonus;
                continue;
            }
            let drafts = match proposal {
                DraftProposal::Linear(v) => Some(v),
                DraftProposal::None | DraftProposal::Tree(_) => None,
            };
            let unguided_cap = remaining
                .saturating_sub(1)
                .min(max_ctx.saturating_sub(start + 1));
            let max_block = unguided_cap.min(MAX_FF_BLOCK);
            let min_left = request.min_tokens.saturating_sub(st.sim_emitted);
            let ban_stop = request.think.is_none();
            let (plan, guided_head) = solo_plan(
                target,
                guided.as_ref(),
                drafts.as_deref(),
                (unguided_cap, max_block, min_left),
                (&request.stop, ban_stop, sampling),
            )?;
            let block = &plan.tokens;
            let has_spec = plan.has_spec();
            let need_taps = remaining > 1;
            let mut verify = Vec::with_capacity(block.len() + 1);
            span(
                &mut verify,
                0,
                start,
                [anchor].into_iter().chain(block.iter().copied()),
            );
            let (pick_rows, pick_rules) = plan.pick_rows(0);
            let armed = need_taps
                && target.runner().supports_overlap()
                && (sampling || has_spec || guided.is_none())
                && drafter.prep_overlap(&state, start, verify.len())?;
            let mut cb = |addr| drafter.on_taps(addr);
            let tcb = armed.then_some(&mut cb as tessera_engine_hooks::TapCb<'_>);
            let verify_t0 = Instant::now();
            let (v, pr, nt) = (&verify, &pick_rows, need_taps);
            let (mut accepted, mut bonus, mut posterior, block_taps, mut step_lps, v_logits) =
                if sampling {
                    let (mut logits, vocab, taps) =
                        target.logits_local_on_taps(v, pr, (nt, has_spec), tcb)?;
                    if guided.is_some() && !lead {
                        (0, 0, Vec::new(), taps, Vec::new(), Some((logits, vocab)))
                    } else {
                        let (acc, bonus, lps) = match guided.is_some() {
                            true => st.sampler.verify_plan_lps(
                                &plan,
                                fixed,
                                (&request.stop, min_left),
                                &mut logits,
                                vocab,
                                request.logprobs,
                            ),
                            false => {
                                let lp = request.logprobs;
                                st.sampler.verify_lps(block, &mut logits, vocab, &[], 0, lp)
                            }
                        };
                        let post = block[..acc].iter().copied().chain([bonus]).collect();
                        (acc, bonus, post, taps, lps, Some((logits, vocab)))
                    }
                } else if !has_spec {
                    let (id, taps) = if guided.is_some() {
                        if let Some(head) = guided_head {
                            let (ids, taps) = target.launch_local(v, pr, head, nt, false)?;
                            (ids[0], taps)
                        } else {
                            let (mut logits, _, taps) = target.logits_local(v, pr, nt, false)?;
                            let id = if lead {
                                Sampler::new(Sampling::default()).draw_row(
                                    &mut logits,
                                    Some(&pick_rules[0].0),
                                    &pick_rules[0].1,
                                )
                            } else {
                                0
                            };
                            (id, taps)
                        }
                    } else {
                        let (ids, taps) = target.launch_local_on_taps(
                            v,
                            pr,
                            Head::Full(None),
                            (nt, false),
                            tcb,
                        )?;
                        (ids[0], taps)
                    };
                    let post = block.iter().copied().chain([id]).collect();
                    (block.len(), id, post, taps, Vec::new(), None)
                } else {
                    let all: Vec<u32> = (0..v.len() as u32).collect();
                    let head = match guided_head {
                        Some(h) => h,
                        None => target.head_of(&plan.rules)?,
                    };
                    let (mut post, taps) =
                        target.launch_local_on_taps(v, &all, head, (nt, true), tcb)?;
                    plan.apply_forced(&mut post);
                    let (acc, bonus) = accept(block, Target::Ids(&post));
                    (acc, bonus, post, taps, Vec::new(), None)
                };
            let ended = if let Some(g) = &mut guided {
                if lead {
                    let ended = g.apply_accepted(
                        &plan,
                        fixed,
                        accepted,
                        bonus,
                        step_lps,
                        request.logprobs,
                        |id, lp| st.take(&request, (id, lp), lead, emit),
                    );
                    if ranked {
                        let out = VerifyOutRow {
                            accepted,
                            bonus,
                            emitted: st.sim_emitted,
                            fin: ended.is_some(),
                            keep_n: 0,
                            can_spec: g.can_speculate(target, sampling),
                            queue: g.queue().to_vec(),
                            cursor: st.sampler.cursor(),
                        };
                        let _ = sync_one(target, Some(out), sync_outcomes)?;
                    }
                    ended
                } else {
                    let o = sync_one(target, None, sync_outcomes)?.ok_or(Error::Wire)?;
                    if o.accepted < fixed || o.accepted > block.len() {
                        return Err(Error::Wire);
                    }
                    (accepted, bonus) = (o.accepted, o.bonus);
                    posterior = block[..accepted].iter().copied().chain([bonus]).collect();
                    st.sim_emitted = o.emitted;
                    st.sampler.set_cursor(o.cursor);
                    st.sampler.saw(&block[fixed..accepted]);
                    st.sampler.saw(&[bonus]);
                    st.sampler.saw(&o.queue);
                    g.set_remote(o.queue, o.can_spec);
                    o.fin.then_some(Reason::Stop)
                }
            } else {
                let mut ended = None;
                for (idx, id) in block[..accepted].iter().copied().chain([bonus]).enumerate() {
                    let lp = step_lps.get_mut(idx).and_then(Option::take);
                    ended = st.take(&request, (id, lp), lead, emit);
                    if ended.is_some() {
                        break;
                    }
                }
                ended
            };
            if has_spec {
                target.commit(accepted + 1)?;
            }
            let verify_ms = verify_t0.elapsed().as_secs_f64() * 1e3;
            let (spec_n, spec_acc) = (plan.spec_count(), plan.spec_accepted(accepted));
            if lead && !st.stopped && spec_n > 0 {
                SpecStats::record_verify_ms(verify_ms);
                let (drafter_counts, suffix_counts) = drafter.split_spec(&state, spec_n, spec_acc);
                SpecStats::record_source_metrics(drafter_counts, suffix_counts);
                st.stopped = !st.stats.record_emit(spec_n, spec_acc, emit);
            }
            for v in [start as u32, block.len() as u32] {
                fnv_u32(&mut st.hash, v);
            }
            for &d in block {
                fnv_u32(&mut st.hash, d);
            }
            for v in [accepted as u32, bonus] {
                fnv_u32(&mut st.hash, v);
            }
            fnv_u32(&mut st.hash, st.sim_emitted as u32);
            round += 1;
            if ended.is_some() {
                break 'run ended;
            }
            if !ranked && st.stopped {
                return Ok(st.stats);
            }
            if ranked && round.is_multiple_of(SYNC_EVERY) && target.sync(st.stopped, st.hash)? {
                return Ok(st.stats);
            }
            let mut discard = SpecStats::default();
            if let Some(taps) = block_taps {
                let s = if lead && !st.stopped {
                    &mut st.stats
                } else {
                    &mut discard
                };
                let vl = v_logits.as_ref().map(|(l, v)| (l.as_slice(), *v));
                let meta = (start, (spec_n, spec_acc), 1 + accepted, verify_ms);
                drafter.advance(target, &mut state, meta, (&posterior, taps), s, vl)?;
            }
            start += 1 + accepted;
            anchor = bonus;
        }
        None
    };
    if lead && !st.stopped {
        let _ = emit(Event::Done(done.unwrap_or(Reason::Length)));
    }
    target.sync(st.stopped, st.hash)?;
    Ok(st.stats)
}

/// Takes answer token `id`, and moves the guide past it.
fn take_one(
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
