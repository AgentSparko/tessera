//! Solo SPMD speculative loop and its request wire.

use crate::guided_wire::{
    PrefillOut, VerifyOutRow, pick_guided_anchor, solo_plan, sync_admit_raw, sync_one,
    sync_outcomes, sync_prefill,
};
use crate::spec_len::SpecStats;
use crate::spec_loop::verify_tree_round;
use std::time::Instant;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::lanes::{Lanes, decode_patches, encode_patches};
use tessera_engine_hooks::sample::{
    DEFAULT_PROMPT_LP_MIB, PromptLpPlan, Sampler, Sampling, Target, accept, prompt_lp_chunk,
};
use tessera_engine_hooks::{
    Error, Event, GumbelKey, Head, Hooks, Reason, Request, TapsBuf, TokenLogprob, prefill_len,
    split_len,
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

pub(crate) use tessera_speculate_core::follow::{
    FNV_SEED, LoopState, SoloKept, agree_solo_proposal, agree_solo_verify, agree_sums_u32s,
    agree_target_prep, bad_markers, check_solo_pair, clamp_ranked_req, decode_told, fnv_u32,
    solo_cap, solo_local_bad, solo_max_ctx, solo_target_unmanaged, span, take_one,
};
/// Speculative request with chunk limit, coupling, cap, and tree config.
pub(crate) struct SpecReq {
    pub(crate) request: Request,
    pub(crate) chunk: Option<usize>,
    pub(crate) gumbel: bool,
    pub(crate) draft_temp_cap: Option<f32>,
    pub(crate) tree: Option<TreeConfig>,
    pub(crate) guided: bool,
}

/// Validates a request and broadcasts its header once to followers.
pub(crate) fn start_req(
    target: &mut dyn Hooks,
    spec_req: &mut SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    extra: impl FnOnce(&mut Writer),
) -> Result<bool, Error> {
    if target.rank().is_none_or(|r| r == 0) && spec_req.request.is_cancelled() {
        return Ok(false);
    }
    if bad_markers(&spec_req.request) {
        let _ = emit(Event::Done(Reason::Guide));
        return Ok(false);
    }
    spec_req.request.sampling = spec_req.request.sampling.seeded();
    spec_req.guided = spec_req.request.is_guided();
    if target.rank().is_some() {
        clamp_ranked_req(&mut spec_req.request);
    }
    spec_req.chunk = spec_req.chunk.map(|c| c.clamp(1, u32::MAX as usize));
    spec_req.draft_temp_cap = spec_req
        .draft_temp_cap
        .filter(|c| c.is_finite() && *c >= 0.0);
    spec_req.tree = spec_req
        .tree
        .filter(|t| {
            t.budget > 1
                && t.temp.is_finite()
                && t.gumbel_tau.is_finite()
                && t.gumbel_mix.is_finite()
                && t.min_prob.is_finite()
        })
        .map(|mut t| {
            t.budget = t.budget.min(MAX_TREE_NODES);
            t.max_width = t.max_width.clamp(1, u32::MAX as usize);
            t.max_depth = t.max_depth.min(u32::MAX as usize);
            t.gumbel_mix = t.gumbel_mix.clamp(0.0, 1.0);
            t.min_prob = t.min_prob.clamp(0.0, 1.0);
            t
        });
    let request = &spec_req.request;
    if solo_local_bad(target, false) {
        return Err(Error::Rows);
    }
    if !solo_target_unmanaged(target) {
        let cap = solo_cap(target);
        if request.tokens.is_empty() || request.tokens.len() > cap {
            let _ = emit(Event::Done(Reason::Context));
            return Ok(false);
        }
        if request.max_tokens == 0 && request.prompt_logprobs.is_none() {
            let _ = emit(Event::Done(Reason::Length));
            return Ok(false);
        }
    }
    target.set_slot_visual(0, request.visual.clone());
    if target.rank() == Some(0) {
        let patches = target.lanes().map(Lanes::pending).unwrap_or_default();
        let (chunk, gumbel, cap) = (
            spec_req.chunk.unwrap_or(0) as u32,
            u32::from(spec_req.gumbel),
            spec_req.draft_temp_cap,
        );
        let (flags, cb) = (
            gumbel | (u32::from(cap.is_some()) << 1),
            cap.unwrap_or(0.0).to_bits(),
        );
        let mut w = Writer(Vec::new());
        if spec_req.guided {
            w.u32(SPEC_REQ_GUIDED_TAG).u32(chunk).u32(flags).u32(cb);
        } else if let Some(t) = spec_req.tree {
            let tf = flags | (u32::from(t.cost_prune) << 2);
            w.u32(SPEC_REQ_TREE_TAG).u32(chunk).u32(tf).u32(cb);
            for v in [t.budget as u32, t.max_width as u32, t.max_depth as u32] {
                w.u32(v);
            }
            for f in [t.temp, t.gumbel_tau, t.gumbel_mix, t.min_prob] {
                w.u32(f.to_bits());
            }
        } else if cap.is_some() {
            w.u32(SPEC_REQ_CAP_TAG).u32(chunk).u32(gumbel).u32(cb);
        } else {
            let tag = [SPEC_REQ_TAG, SPEC_REQ_GUMBEL_TAG][gumbel as usize];
            w.u32(tag).u32(chunk);
        }
        request.encode(&mut w);
        encode_patches(&mut w, &patches);
        extra(&mut w);
        target.told(&w.0)?;
    }
    Ok(true)
}

type DecodedReq<T> = (SpecReq, Vec<(u32, Vec<u32>)>, T);

fn decode_cap(raw: f32) -> Option<f32> {
    (raw.is_finite() && raw >= 0.0).then_some(raw)
}

fn decode_head(r: &mut Reader) -> Option<(usize, u32, Option<f32>)> {
    let (chunk, flags, raw) = (r.u32()? as usize, r.u32()?, f32::from_bits(r.u32()?));
    let cap = match (flags & 2) != 0 {
        true => Some(decode_cap(raw)?),
        false => None,
    };
    Some((chunk, flags, cap))
}

fn decode_req<T>(
    bytes: &[u8],
    extra: impl FnOnce(&mut Reader) -> Option<T>,
) -> Option<DecodedReq<T>> {
    let mut r = Reader(bytes);
    let tag = r.u32()?;
    let (chunk, gumbel, draft_temp_cap, tree, guided) = match tag {
        SPEC_REQ_TAG | SPEC_REQ_GUMBEL_TAG => (
            r.u32()? as usize,
            tag == SPEC_REQ_GUMBEL_TAG,
            None,
            None,
            false,
        ),
        SPEC_REQ_CAP_TAG => {
            let (chunk, gumbel, cap) = (
                r.u32()? as usize,
                r.u32()? != 0,
                decode_cap(f32::from_bits(r.u32()?))?,
            );
            (chunk, gumbel, Some(cap), None, false)
        }
        SPEC_REQ_TREE_TAG => {
            let (chunk, flags, cap) = decode_head(&mut r)?;
            let (b, w, d) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
            let f = [r.u32()?, r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if b <= 1 || !f.into_iter().all(f32::is_finite) {
                return None;
            }
            let cfg = TreeConfig {
                budget: b.min(MAX_TREE_NODES),
                max_width: w.max(1),
                max_depth: d,
                temp: f[0],
                gumbel_tau: f[1],
                gumbel_mix: f[2].clamp(0.0, 1.0),
                min_prob: f[3].clamp(0.0, 1.0),
                cost_prune: (flags & 4) != 0,
            };
            (chunk, (flags & 1) != 0, cap, Some(cfg), false)
        }
        SPEC_REQ_GUIDED_TAG => {
            let (chunk, flags, cap) = decode_head(&mut r)?;
            (chunk, (flags & 1) != 0, cap, None, true)
        }
        _ => return None,
    };
    let (request, patches, policy) = (
        Request::decode(&mut r)?,
        decode_patches(&mut r)?,
        extra(&mut r)?,
    );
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
        if !solo_target_unmanaged(target)
            && let Some(lanes) = target.lanes_mut()
            && !patches.is_empty()
        {
            lanes.apply(&patches);
        }
        let res = run(target, req, policy);
        target.clear_slot_visual_local(0);
        res?;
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

    /// Slot zero's kept rows, when prefix reuse is on.
    fn kept(&mut self) -> Option<&mut SoloKept> {
        None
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
        let cap = if target.bounded_chunk_cap(0).is_some() {
            target.context()
        } else {
            target.lanes().map_or(target.context(), |l| {
                target.context().min(l.pages() * l.page)
            })
        };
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
        let (mut pos, split) = drafter.kept().map_or((0, 0), |k| (k.skip, k.split(n)));
        if pos == 0 {
            target.reset_bounded(0);
        }
        let (id, lp, taps) = if let Some(top_n) = request.prompt_logprobs {
            loop {
                let bcap = target.bounded_chunk_cap(0).unwrap_or(usize::MAX);
                let len = split_len(n, pos, step.min(bcap).min(n - pos), split);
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
                        let res = drafter.on_chunk(target, pos, &prompt, len, taps.expect("taps"));
                        agree_target_prep(target, res)?;
                    }
                    pos += len;
                    if let Some(k) = drafter.kept() {
                        k.save(target, pos, n)?;
                    }
                    if st.cancelled_at(
                        target,
                        &request,
                        drafter.kept(),
                        &prompt[..pos],
                        (lead, ranked),
                    )? {
                        return Ok(st.stats);
                    }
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
            let greedy = guided.is_none() && !sampling;
            loop {
                let bcap = target.bounded_chunk_cap(0).unwrap_or(usize::MAX);
                let take = prefill_len(n, pos, step, greedy).min(bcap);
                let len = split_len(n, pos, take, split);
                if pos + len == n {
                    break;
                }
                let mut rows = Vec::with_capacity(len);
                span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
                let tail = target.yoco_tail();
                let mut early = false;
                if need_taps {
                    let taps = target.step_taps_only(&rows)?;
                    let res = drafter.on_chunk(target, pos, &prompt, len, taps);
                    agree_target_prep(target, res)?;
                } else if tail > 0 && n.saturating_sub(pos + len) >= tail {
                    target.fill_early_local(&rows)?;
                    early = true;
                } else {
                    target.fill_local(&rows)?;
                }
                pos += len;
                if let Some(k) = drafter.kept() {
                    if early {
                        k.raise_floor(pos + tail.saturating_sub(1));
                    } else {
                        k.save(target, pos, n)?;
                    }
                }
                if st.cancelled_at(
                    target,
                    &request,
                    drafter.kept(),
                    &prompt[..pos],
                    (lead, ranked),
                )? {
                    return Ok(st.stats);
                }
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
        if let Some(k) = drafter.kept() {
            k.feed(prompt.iter().copied(), n);
        }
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
            agree_sums_u32s(target, &[id])?;
            fnv_u32(&mut st.hash, id);
            if let Some(reason) = take_one(&mut guided, &request, &mut st, (id, lp), lead, emit) {
                break 'run Some(reason);
            }
            id
        };
        if !ranked && st.stopped {
            return Ok(st.stats);
        }
        let max_ctx = solo_max_ctx(target);
        let fixed = guided.as_ref().map_or(0, |g| g.queue().len());
        if let Some(k) = drafter.kept().filter(|_| n + fixed < max_ctx) {
            k.save(target, n, n)?;
        }
        let taps = taps.expect("taps when more tokens follow");
        let at = Prefilled {
            pos,
            prompt: &prompt,
            anchor,
            taps,
        };
        let init = drafter.init(target, at);
        let mut state = agree_target_prep(target, init)?;
        let mut start = n;
        let mut round = 0usize;
        let ring_cap = target
            .knob("kv", "ring_chunk")
            .unwrap_or(tessera_lower::RING_CHUNK);
        let q_cap = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(ring_cap)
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
                    let res = drafter.draft(target, &mut state, (start, anchor, 0), None);
                    let _ = agree_target_prep(target, res)?;
                }
                let bcap = target.bounded_chunk_cap(0).unwrap_or(usize::MAX);
                let take_n = q_cap.min(bcap).min(g.queue().len() - 1).max(1);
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
                    let res =
                        drafter.advance(target, &mut state, meta, verified, &mut discard, None);
                    agree_target_prep(target, res)?;
                } else {
                    target.fill_local(&rows)?;
                }
                if let Some(k) = drafter.kept() {
                    k.feed(rows.iter().map(|r| r.token), start + take_n);
                }
                start += take_n;
                anchor = chunk[take_n - 1];
                continue;
            }
            let bcap = target.bounded_chunk_cap(0).unwrap_or(usize::MAX);
            let speculate = bcap > 1
                && guided
                    .as_ref()
                    .is_none_or(|g| g.can_speculate(target, sampling));
            let draft_rem = if speculate {
                remaining.min(bcap)
            } else if remaining > 1 {
                0
            } else {
                1
            };
            let gkey = st.sampler.gumbel_key(0);
            let prop = drafter.draft_proposal(target, &mut state, (start, anchor, draft_rem), gkey);
            let proposal = agree_target_prep(target, prop)?;
            match &proposal {
                DraftProposal::None => agree_solo_proposal(target, 0, &[], &[], &[])?,
                DraftProposal::Linear(v) => agree_solo_proposal(target, 1, v, &[], &[])?,
                DraftProposal::Tree(t) => {
                    agree_solo_proposal(target, 2, t.tokens(), t.parents(), t.edge_prob())?;
                }
            }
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
                    let res =
                        drafter.advance(target, &mut state, meta, (&tr.posterior, kept), s, None);
                    agree_target_prep(target, res)?;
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
                .min(max_ctx.saturating_sub(start + 1))
                .min(bcap.saturating_sub(1));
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
                && target.rank().is_none()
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
                    if let Some(r) = st.take(&request, (id, lp), lead, emit) {
                        ended = Some(r);
                        break;
                    }
                }
                ended
            };
            agree_solo_verify(target, accepted as u32, bonus, &posterior)?;
            if has_spec {
                target.commit(accepted + 1)?;
            }
            if let Some(k) = drafter.kept() {
                let fed = verify[..=accepted].iter().map(|r| r.token);
                k.feed(fed, start + verify.len());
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
                let res = drafter.advance(target, &mut state, meta, (&posterior, taps), s, vl);
                agree_target_prep(target, res)?;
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
