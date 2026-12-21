//! Cross-rank sync wire for guided speculative decoding.

use crate::follow::{fnv_u32, sync_adopt};
use crate::guided::{
    EmitCtx, GuidedBatch, GuidedSeq, GuidedVerify, batch_from_plans, settle_admitted,
};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::sample::{Sampler, Sampling, Target, accept};
use tessera_engine_hooks::{
    Allowed, Error, Head, Hooks, Reason, Request, Row, Sink, TapsBuf, TokenLogprob, decode_head,
    encode_head,
};

const ADMIT_TAG: u32 = 10;
const HEAD_TAG: u32 = 11;
const PREFILL_TAG: u32 = 12;
const BATCH_TAG: u32 = 13;
const OUTCOME_TAG: u32 = 14;
const PLAN_TAG: u32 = 15;

fn is_lead(target: &dyn Hooks) -> bool {
    target.rank().is_none_or(|r| r == 0)
}

/// Guided prefill outcome sent from rank 0 to followers.
pub struct PrefillOut {
    pub anchor: u32,
    pub emitted: usize,
    pub done: bool,
    pub can_spec: bool,
    pub queue: Vec<u32>,
    pub cursor: (u64, u64),
}

/// Guided verify outcome sent from rank 0 to followers.
pub struct VerifyOutRow {
    pub accepted: usize,
    pub bonus: u32,
    pub emitted: usize,
    pub fin: bool,
    pub keep_n: usize,
    pub can_spec: bool,
    pub queue: Vec<u32>,
    pub cursor: (u64, u64),
}

fn told_step(
    target: &mut dyn Hooks,
    encode: impl FnOnce() -> Vec<u8>,
) -> Result<Option<Vec<u8>>, Error> {
    match target.rank() {
        None => Ok(None),
        Some(0) => {
            let msg = encode();
            let _ = target.told(&msg)?;
            Ok(None)
        }
        Some(_) => {
            let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            let Some(told) = target.told(&mine)? else {
                return Err(Error::Wire);
            };
            if told.is_empty() {
                return Err(Error::Wire);
            }
            Ok(Some(told))
        }
    }
}

fn encode_cursor(w: &mut Writer, (state, pos): (u64, u64)) {
    w.u32(state as u32)
        .u32((state >> 32) as u32)
        .u32(pos as u32)
        .u32((pos >> 32) as u32);
}

fn decode_cursor(r: &mut Reader) -> Option<(u64, u64)> {
    let (s0, s1) = (u64::from(r.u32()?), u64::from(r.u32()?));
    let (p0, p1) = (u64::from(r.u32()?), u64::from(r.u32()?));
    Some((s0 | (s1 << 32), p0 | (p1 << 32)))
}

/// Reads record count bounded by remaining payload bytes.
fn wire_count(r: &mut Reader, min_record_bytes: usize) -> Result<usize, Error> {
    let count = r.u32().ok_or(Error::Wire)? as usize;
    if count > r.0.len() / min_record_bytes {
        return Err(Error::Wire);
    }
    Ok(count)
}

fn encode_opt_head(w: &mut Writer, head: Option<&Head>) {
    match head {
        Some(h) => {
            w.u32(1);
            encode_head(w, h);
        }
        None => {
            w.u32(0);
        }
    }
}

fn decode_opt_head(r: &mut Reader) -> Option<Option<Head>> {
    match r.u32()? {
        0 => Some(None),
        1 => decode_head(r).map(Some),
        _ => None,
    }
}

fn pack_bools(w: &mut Writer, bits: &[bool]) {
    let mut words = vec![0u32; bits.len().div_ceil(32)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            words[i / 32] |= 1 << (i % 32);
        }
    }
    w.u32s(&words);
}

fn unpack_bools(r: &mut Reader, len: usize) -> Option<Vec<bool>> {
    let words = r.u32s()?;
    if words.len() != len.div_ceil(32) {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(((words[i / 32] >> (i % 32)) & 1) != 0);
    }
    Some(out)
}

/// Syncs initial guided admission settlement across ranks.
pub fn sync_admit_raw(
    target: &mut dyn Hooks,
    lead: Option<(bool, usize, &[u32])>,
) -> Result<Option<(bool, usize, Vec<u32>)>, Error> {
    let Some(bytes) = told_step(target, || {
        let (early, emitted, forced) = lead.expect("lead admit payload");
        let mut w = Writer(Vec::new());
        w.u32(ADMIT_TAG)
            .u32(u32::from(early))
            .u32(emitted as u32)
            .u32s(forced);
        w.0
    })?
    else {
        return Ok(None);
    };
    let mut r = Reader(&bytes);
    if r.u32() != Some(ADMIT_TAG) {
        return Err(Error::Wire);
    }
    let (Some(early), Some(emitted), Some(forced)) = (r.u32(), r.u32(), r.u32s()) else {
        return Err(Error::Wire);
    };
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    Ok(Some((early != 0, emitted as usize, forced)))
}

/// Settled guide, sampler, counts, and optional early stop.
pub type AdmittedGuide = (Option<GuidedSeq>, Sampler, usize, bool, Option<Reason>);

/// Settles admitted guided request on lead and mirrors on followers.
pub fn sync_admit(
    target: &mut dyn Hooks,
    guided: bool,
    request: &mut Request,
    sink: &mut Option<Sink>,
    max_ctx: usize,
) -> Result<AdmittedGuide, Error> {
    if !guided {
        return Ok((None, Sampler::of(request), 0, false, None));
    }
    if target.rank().is_none() {
        return Ok(settle_admitted(request, sink, max_ctx));
    }
    if target.rank() == Some(0) {
        let orig = request.tokens.len();
        let res = settle_admitted(request, sink, max_ctx);
        let early = res.4.is_some();
        let forced = if early {
            &[][..]
        } else {
            &request.tokens[orig..]
        };
        sync_admit_raw(target, Some((early, res.2, forced)))?;
        return Ok(res);
    }
    let (early, emitted, forced) = sync_admit_raw(target, None)?.ok_or(Error::Wire)?;
    let mut sampler = Sampler::of(request);
    if early {
        return Ok((
            Some(GuidedSeq::remote()),
            sampler,
            emitted,
            false,
            Some(Reason::Stop),
        ));
    }
    sampler.saw(&forced);
    request.tokens.extend(forced);
    Ok((Some(GuidedSeq::remote()), sampler, emitted, false, None))
}

/// Broadcasts optional device head from rank 0 to followers.
pub fn sync_head(target: &mut dyn Hooks, head: Option<Head>) -> Result<Option<Head>, Error> {
    let Some(bytes) = told_step(target, || {
        let mut w = Writer(Vec::new());
        w.u32(HEAD_TAG);
        encode_opt_head(&mut w, head.as_ref());
        w.0
    })?
    else {
        return Ok(head);
    };
    let mut r = Reader(&bytes);
    if r.u32() != Some(HEAD_TAG) {
        return Err(Error::Wire);
    }
    let Some(decoded) = decode_opt_head(&mut r) else {
        return Err(Error::Wire);
    };
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    Ok(decoded)
}

/// Broadcasts guided prefill outcomes from rank 0 to followers.
pub fn sync_prefill(
    target: &mut dyn Hooks,
    outs: &[PrefillOut],
) -> Result<Option<Vec<PrefillOut>>, Error> {
    let Some(bytes) = told_step(target, || {
        let mut w = Writer(Vec::new());
        w.u32(PREFILL_TAG).u32(outs.len() as u32);
        for o in outs {
            let flags = u32::from(o.done) | (u32::from(o.can_spec) << 1);
            w.u32(o.anchor).u32(o.emitted as u32).u32(flags);
            encode_cursor(&mut w, o.cursor);
            w.u32s(&o.queue);
        }
        w.0
    })?
    else {
        return Ok(None);
    };
    let mut r = Reader(&bytes);
    if r.u32() != Some(PREFILL_TAG) {
        return Err(Error::Wire);
    }
    let count = wire_count(&mut r, 32)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let (anchor, emitted, flags) = (
            r.u32().ok_or(Error::Wire)?,
            r.u32().ok_or(Error::Wire)? as usize,
            r.u32().ok_or(Error::Wire)?,
        );
        let cursor = decode_cursor(&mut r).ok_or(Error::Wire)?;
        let queue = r.u32s().ok_or(Error::Wire)?;
        out.push(PrefillOut {
            anchor,
            emitted,
            done: (flags & 1) != 0,
            can_spec: (flags & 2) != 0,
            queue,
            cursor,
        });
    }
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    Ok(Some(out))
}

/// Broadcasts packed guided verify plans and head from rank 0.
pub fn sync_batch(
    target: &mut dyn Hooks,
    slots: &[(u32, usize, u32)],
    lead: Option<(GuidedBatch, Option<Head>)>,
) -> Result<(GuidedBatch, Option<Head>), Error> {
    if let Some((batch, head)) = lead {
        let _ = told_step(target, || {
            let mut w = Writer(Vec::new());
            w.u32(BATCH_TAG).u32(batch.plans.len() as u32);
            for gv in &batch.plans {
                w.u32(gv.fixed as u32).u32s(&gv.plan.tokens);
                pack_bools(&mut w, &gv.plan.forced);
            }
            encode_opt_head(&mut w, head.as_ref());
            w.0
        })?;
        return Ok((batch, head));
    }
    let bytes = told_step(target, Vec::new)?.ok_or(Error::Wire)?;
    let mut r = Reader(&bytes);
    if r.u32() != Some(BATCH_TAG) {
        return Err(Error::Wire);
    }
    let count = r.u32().ok_or(Error::Wire)? as usize;
    if count != slots.len() {
        return Err(Error::Wire);
    }
    let mut plans = Vec::with_capacity(count);
    for _ in 0..count {
        let fixed = r.u32().ok_or(Error::Wire)? as usize;
        let tokens = r.u32s().ok_or(Error::Wire)?;
        let forced = unpack_bools(&mut r, tokens.len()).ok_or(Error::Wire)?;
        let rules = vec![(Allowed::Any, Vec::new()); tokens.len() + 1];
        plans.push(GuidedVerify {
            plan: WalkPlan {
                tokens,
                forced,
                rules,
            },
            fixed,
        });
    }
    let head = decode_opt_head(&mut r).ok_or(Error::Wire)?;
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    Ok((batch_from_plans(slots, plans), head))
}

/// Broadcasts guided verify outcomes from rank 0 to followers.
pub fn sync_outcomes(
    target: &mut dyn Hooks,
    outs: &[VerifyOutRow],
) -> Result<Option<Vec<VerifyOutRow>>, Error> {
    let Some(bytes) = told_step(target, || {
        let mut w = Writer(Vec::new());
        w.u32(OUTCOME_TAG).u32(outs.len() as u32);
        for o in outs {
            let flags = u32::from(o.fin) | (u32::from(o.can_spec) << 1);
            w.u32(o.accepted as u32)
                .u32(o.bonus)
                .u32(o.emitted as u32)
                .u32(o.keep_n as u32)
                .u32(flags);
            encode_cursor(&mut w, o.cursor);
            w.u32s(&o.queue);
        }
        w.0
    })?
    else {
        return Ok(None);
    };
    let mut r = Reader(&bytes);
    if r.u32() != Some(OUTCOME_TAG) {
        return Err(Error::Wire);
    }
    let count = wire_count(&mut r, 40)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let accepted = r.u32().ok_or(Error::Wire)? as usize;
        let bonus = r.u32().ok_or(Error::Wire)?;
        let emitted = r.u32().ok_or(Error::Wire)? as usize;
        let keep_n = r.u32().ok_or(Error::Wire)? as usize;
        let flags = r.u32().ok_or(Error::Wire)?;
        let cursor = decode_cursor(&mut r).ok_or(Error::Wire)?;
        let queue = r.u32s().ok_or(Error::Wire)?;
        out.push(VerifyOutRow {
            accepted,
            bonus,
            emitted,
            fin: (flags & 1) != 0,
            keep_n,
            can_spec: (flags & 2) != 0,
            queue,
            cursor,
        });
    }
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    Ok(Some(out))
}

/// Broadcasts one solo verify plan and head from rank 0.
fn sync_plan(
    target: &mut dyn Hooks,
    lead: Option<(WalkPlan, Option<Head>)>,
) -> Result<(WalkPlan, Option<Head>), Error> {
    if let Some((plan, head)) = lead {
        let _ = told_step(target, || {
            let mut w = Writer(Vec::new());
            w.u32(PLAN_TAG).u32s(&plan.tokens);
            pack_bools(&mut w, &plan.forced);
            encode_opt_head(&mut w, head.as_ref());
            w.0
        })?;
        return Ok((plan, head));
    }
    let bytes = told_step(target, Vec::new)?.ok_or(Error::Wire)?;
    let mut r = Reader(&bytes);
    if r.u32() != Some(PLAN_TAG) {
        return Err(Error::Wire);
    }
    let tokens = r.u32s().ok_or(Error::Wire)?;
    let forced = unpack_bools(&mut r, tokens.len()).ok_or(Error::Wire)?;
    let head = decode_opt_head(&mut r).ok_or(Error::Wire)?;
    if !r.is_empty() {
        return Err(Error::Wire);
    }
    let rules = vec![(Allowed::Any, Vec::new()); tokens.len() + 1];
    Ok((
        WalkPlan {
            tokens,
            forced,
            rules,
        },
        head,
    ))
}

type SyncMany<T> = fn(&mut dyn Hooks, &[T]) -> Result<Option<Vec<T>>, Error>;

/// Syncs one solo outcome between rank 0 and followers.
pub fn sync_one<T>(
    target: &mut dyn Hooks,
    lead_out: Option<T>,
    sync: SyncMany<T>,
) -> Result<Option<T>, Error> {
    if let Some(out) = lead_out {
        if target.rank().is_some() {
            let _ = sync(target, std::slice::from_ref(&out))?;
        }
        return Ok(None);
    }
    let mut outs = sync(target, &[])?.ok_or(Error::Wire)?;
    if outs.len() != 1 {
        return Err(Error::Wire);
    }
    Ok(outs.pop())
}

/// Builds a solo guided verify plan and optional device head.
#[allow(clippy::too_many_arguments)]
pub fn solo_plan(
    target: &mut dyn Hooks,
    guided: Option<&GuidedSeq>,
    drafts: Option<&[u32]>,
    (unguided_cap, max_block, min_left): (usize, usize, usize),
    (stop, ban_stop, sampling): (&[u32], bool, bool),
) -> Result<(WalkPlan, Option<Head>), Error> {
    let lead = is_lead(target);
    match guided {
        Some(g) if lead => {
            let plan = g.plan(
                &*target, drafts, max_block, stop, min_left, ban_stop, sampling,
            );
            let head = if sampling {
                Ok(None)
            } else if !plan.has_spec() {
                let (_, prules) = plan.pick_rows(0);
                target
                    .on_device(&prules[0])
                    .then(|| target.head_of(&prules[..1]))
                    .transpose()
            } else {
                target.head_of(&plan.rules).map(Some)
            };
            let head = sync_adopt(target, head)?;
            if target.rank().is_some() {
                sync_plan(target, Some((plan, head)))
            } else {
                Ok((plan, head))
            }
        }
        Some(_) => {
            sync_adopt(target, Ok::<_, Error>(()))?;
            sync_plan(target, None)
        }
        None => {
            let mut d = drafts.map(ToOwned::to_owned).unwrap_or_default();
            d.truncate(unguided_cap);
            Ok((WalkPlan::unguided(d), None))
        }
    }
}

/// Picks one guided prefill anchor across ranks, returning taps.
pub fn pick_guided_anchor(
    target: &mut dyn Hooks,
    rows: &[Row],
    request: &Request,
    guided: &GuidedSeq,
    sampler: &mut Sampler,
    need_taps: bool,
) -> Result<(u32, Option<TokenLogprob>, Option<TapsBuf>), Error> {
    let lead = is_lead(target);
    let head = if lead && request.fast_greedy() {
        let next = guided.greedy_next(target.words());
        target
            .on_device(&next)
            .then(|| target.head_of(&[next]))
            .transpose()
    } else {
        Ok(None)
    };
    let head = sync_adopt(target, head)?;
    let head = sync_head(target, head)?;
    let last = [rows.len() as u32 - 1];
    if let Some(head) = head {
        let launched = target.launch_local(rows, &last, head, need_taps, false);
        let (ids, taps) = sync_adopt(target, launched)?;
        return Ok((ids[0], None, taps));
    }
    let res = target.logits_local(rows, &last, need_taps, false);
    let (mut logits, _, taps) = sync_adopt(target, res)?;
    if !lead {
        return Ok((0, None, taps));
    }
    if request.fast_greedy() {
        let next = guided.greedy_next(target.words());
        let id = Sampler::new(Sampling::default()).draw_row(&mut logits, Some(&next.0), &next.1);
        return Ok((id, None, taps));
    }
    let next = guided.next();
    let (id, lp) = sampler.draw_lp_held(
        &mut logits,
        Some(&next.0),
        &next.1,
        (&request.stop, guided.min_left()),
        request.logprobs,
    );
    Ok((id, lp, taps))
}

/// Emits prefill anchor through `guided` and settles forced followers.
pub fn settle_guided_anchor(
    guided: &mut GuidedSeq,
    request: &Request,
    (sink, sampler): (&mut Option<Sink>, &mut Sampler),
    (anchor, anchor_lp): (u32, Option<TokenLogprob>),
    (emitted, cancelled): (&mut usize, &mut bool),
    (n, max_ctx, hash): (usize, usize, &mut u32),
) -> Option<Reason> {
    fnv_u32(hash, anchor);
    let mut sent = 0usize;
    let mut ctx = EmitCtx {
        request,
        emitted,
        cancelled,
        sink,
        sampler,
    };
    let done = guided
        .take_one(anchor, anchor_lp, request.logprobs, |id, lp| {
            ctx.emit_one(&mut sent, id, lp)
        })
        .or_else(|| (n + guided.queue().len() >= max_ctx).then_some(Reason::Context));
    ctx.finish(done);
    done
}

/// Target verify outputs for a guided batch round.
pub struct GuidedRun {
    full_diag: bool,
    dev_greedy: bool,
    picked_ids: Vec<u32>,
    picked_logits: Vec<f32>,
    vocab: usize,
    pub raw_taps: TapsBuf,
    p_off: usize,
}

impl GuidedRun {
    /// Decodes accepted count, bonus token, and logprobs for one slot.
    pub fn decode_slot(
        &mut self,
        gv: &GuidedVerify,
        (off, k): (usize, usize),
        p_cnt: usize,
        sampler: &mut Sampler,
        (req, is_guided, emitted): (&Request, bool, usize),
    ) -> (usize, u32, Vec<Option<TokenLogprob>>) {
        let p_off = self.p_off;
        self.p_off += p_cnt;
        if self.full_diag {
            let mut post = self.picked_ids[off..off + k + 1].to_vec();
            gv.plan.apply_forced(&mut post);
            let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
            (a, b, Vec::new())
        } else if self.dev_greedy {
            let post = gv.plan.expand_ids(&self.picked_ids[p_off..p_off + p_cnt]);
            let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
            (a, b, Vec::new())
        } else {
            let vocab = self.vocab;
            let slice = &mut self.picked_logits[p_off * vocab..(p_off + p_cnt) * vocab];
            if is_guided {
                let min_left = req.min_tokens.saturating_sub(emitted);
                sampler.verify_plan_lps(
                    &gv.plan,
                    gv.fixed,
                    (&req.stop[..], min_left),
                    slice,
                    vocab,
                    req.logprobs,
                )
            } else {
                sampler.verify_lps(&gv.plan.tokens, slice, vocab, &[], 0, req.logprobs)
            }
        }
    }
}

/// Builds the device head when every pick fits on device.
pub fn batch_head(
    target: &dyn Hooks,
    batch: &GuidedBatch,
    all_greedy: bool,
) -> Result<Option<Head>, Error> {
    if !all_greedy || !batch.pick_rules.iter().all(|r| target.on_device(r)) {
        return Ok(None);
    }
    if batch.plans.iter().any(|p| p.plan.has_spec()) {
        let all: Vec<_> = batch
            .plans
            .iter()
            .flat_map(|p| p.plan.rules.clone())
            .collect();
        Ok(Some(target.head_of(&all)?))
    } else {
        Ok(Some(target.head_of(&batch.pick_rules)?))
    }
}

/// Runs target launch or logits for a synced guided batch.
pub fn run_guided_head(
    target: &mut dyn Hooks,
    batch: &GuidedBatch,
    head: Option<Head>,
    peek: bool,
) -> Result<GuidedRun, Error> {
    let any_spec = batch.plans.iter().any(|p| p.plan.has_spec());
    let dev_greedy = head.is_some();
    let full_diag = dev_greedy && any_spec;
    let launched = if let Some(head) = head {
        let all_picks: Vec<u32>;
        let picks = if full_diag {
            all_picks = (0..batch.rows.len() as u32).collect();
            &all_picks[..]
        } else {
            &batch.pick_rows[..]
        };
        target
            .launch_local(&batch.rows, picks, head, true, peek)
            .map(|(ids, taps)| (ids, Vec::new(), 0, taps.expect("taps requested")))
    } else {
        target
            .logits_local(&batch.rows, &batch.pick_rows, true, peek)
            .map(|(logits, vocab, taps)| (Vec::new(), logits, vocab, taps.expect("taps requested")))
    };
    let (picked_ids, picked_logits, vocab, raw_taps) = sync_adopt(target, launched)?;
    Ok(GuidedRun {
        full_diag,
        dev_greedy,
        picked_ids,
        picked_logits,
        vocab,
        raw_taps,
        p_off: 0,
    })
}

#[cfg(test)]
mod wire_test;
