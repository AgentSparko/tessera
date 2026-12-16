//! Cross-rank sync wire for guided speculative decoding.

use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::{
    Allowed, Error, Head, Hooks, Reason, Request, Sink, decode_head, encode_head,
};
use tessera_speculate_core::guided::{
    GuidedBatch, GuidedSeq, GuidedVerify, batch_from_plans, settle_admitted,
};

const ADMIT_TAG: u32 = 10;
const HEAD_TAG: u32 = 11;
const PREFILL_TAG: u32 = 12;
const BATCH_TAG: u32 = 13;
const OUTCOME_TAG: u32 = 14;
const PLAN_TAG: u32 = 15;

/// Guided prefill outcome sent from rank 0 to followers.
pub(crate) struct PrefillOut {
    pub anchor: u32,
    pub emitted: usize,
    pub done: bool,
    pub can_spec: bool,
    pub queue: Vec<u32>,
    pub cursor: (u64, u64),
}

/// Guided verify outcome sent from rank 0 to followers.
pub(crate) struct VerifyOutRow {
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
pub(crate) fn sync_admit_raw(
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
pub(crate) type AdmittedGuide = (Option<GuidedSeq>, Sampler, usize, bool, Option<Reason>);

/// Settles admitted guided request on lead and mirrors on followers.
pub(crate) fn sync_admit(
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
pub(crate) fn sync_head(target: &mut dyn Hooks, head: Option<Head>) -> Result<Option<Head>, Error> {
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
pub(crate) fn sync_prefill(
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
    let count = r.u32().ok_or(Error::Wire)? as usize;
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
pub(crate) fn sync_batch(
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
pub(crate) fn sync_outcomes(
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
    let count = r.u32().ok_or(Error::Wire)? as usize;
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
pub(crate) fn sync_plan(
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
pub(crate) fn sync_one<T>(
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
pub(crate) fn solo_plan(
    target: &mut dyn Hooks,
    guided: Option<&GuidedSeq>,
    drafts: Option<&[u32]>,
    (unguided_cap, max_block, min_left): (usize, usize, usize),
    (stop, ban_stop, sampling): (&[u32], bool, bool),
) -> Result<(WalkPlan, Option<Head>), Error> {
    let lead = crate::is_lead(target);
    match guided {
        Some(g) if lead => {
            let plan = g.plan(
                &*target, drafts, max_block, stop, min_left, ban_stop, sampling,
            );
            let head = if sampling {
                None
            } else if !plan.has_spec() {
                let (_, prules) = plan.pick_rows(0);
                target
                    .on_device(&prules[0])
                    .then(|| target.head_of(&prules[..1]))
                    .transpose()?
            } else {
                Some(target.head_of(&plan.rules)?)
            };
            if target.rank().is_some() {
                sync_plan(target, Some((plan, head)))
            } else {
                Ok((plan, head))
            }
        }
        Some(_) => sync_plan(target, None),
        None => {
            let mut d = drafts.map(ToOwned::to_owned).unwrap_or_default();
            d.truncate(unguided_cap);
            Ok((WalkPlan::unguided(d), None))
        }
    }
}
