use super::interleave::{Cooldown, Interleave};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore};
use crate::dual::DualSelector;
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine_hooks::{Error, ExactAdopt, Hooks, Kept, Lanes, Row, TapsBuf};
use tessera_lower::Writer;
use tessera_speculate_core::adaptive::{BatchAdaptive, SlotRates};
pub(crate) use tessera_speculate_core::adaptive::{alloc_batch_drafts, init_adaptive, taps_slice};
use tessera_speculate_core::follow::{pool_shape, sync_bytes_eq};
pub use tessera_speculate_core::pool::{KeptPeer, check_ranked_pool};
use tessera_speculate_core::pool::{
    dual_grow_pool, dual_max_pages, dual_shrink_pool_raw, peer_pages_if_resizable, resizable_pages,
    sync_flag,
};
use tessera_speculate_draft::{MtpDrafter, check_dflash_d2t, dflash_sig};

pub(crate) fn dual_max_pool_pages(core: &BatchCore<'_>, peer: &impl KeptPeer) -> usize {
    dual_max_pages(&*core.target, peer)
}

fn check_dual_selector(target: &mut dyn Hooks, selector: &DualSelector) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::new());
    selector.encode(&mut w);
    sync_bytes_eq(target, &w.0)?
        .then_some(())
        .ok_or(Error::Rows)
}

pub(crate) fn check_mtp_pool(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    depth: usize,
    dual: Option<&super::DualPeer<'_>>,
    local: Result<(), Error>,
) -> Result<(), Error> {
    let bad = dual.is_some_and(|p| !p.dflash.d2t_ready());
    let local = local.and_then(|()| (!bad).then_some(()).ok_or(Error::Rows));
    let d = dual.map_or([0; 11], |p| dflash_sig(p.dflash));
    let flags = usize::from(drafter.has_head())
        | (usize::from(drafter.has_ple()) << 1)
        | (usize::from(drafter.conf_k().is_some()) << 2);
    let peer = [
        drafter.slots(),
        drafter.context(),
        depth,
        flags,
        drafter.hidden(),
        drafter.unembed_width(),
        drafter.conf_k().unwrap_or(0),
    ];
    let shape = pool_shape(peer, d);
    check_ranked_pool(target, drafter, shape, local)?;
    if let Some(p) = dual {
        check_dflash_d2t(target, p.dflash)?;
        check_dual_selector(target, &p.selector)?;
    }
    Ok(())
}

pub fn dual_grow_kv_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    min_pages: usize,
    sync: bool,
) -> Result<bool, Error> {
    let cfg = (min_pages, core.pool[0]);
    dual_grow_pool(&mut *core.target, &mut core.kept, peer, cfg, sync)
}

/// Broadcasts admission KV growth before entering collective resize.
pub fn grow_admit_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    need: usize,
    required: bool,
) -> Result<bool, Error> {
    if core.target.rank().is_none() {
        return finish_admit_grow(core, peer, need, required);
    }
    let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
    let need = need.min(u32::MAX as usize);
    if cur == 0 || need <= cur {
        return Ok(false);
    }
    let pct = core.pool[0].min(u32::MAX as usize);
    if !required {
        let can = resizable_pages(core.target.lanes()).is_some()
            && peer_pages_if_resizable(peer).is_some();
        let max = dual_max_pool_pages(core, peer);
        if !can
            || core
                .kept
                .as_ref()
                .and_then(|k| k.grow_target(need, max, pct))
                .is_none()
        {
            return Ok(false);
        }
    }
    core.pool[0] = pct;
    let msg = crate::batch_spec::wire::encode_grow(need, pct, required);
    let _ = core.target.told(&msg)?;
    crate::batch_spec::wire::check_grow_agree(&mut *core.target, required)?;
    finish_admit_grow(core, peer, need, required)
}

/// Runs collective admission growth and errors if required capacity failed.
pub fn finish_admit_grow(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    need: usize,
    required: bool,
) -> Result<bool, Error> {
    let grew = dual_grow_kv_pool(core, peer, need, true)?;
    if required {
        let ranked = core.target.rank().is_some();
        let short = core.kept.as_ref().is_some_and(|k| k.pool_pages() < need);
        if !sync_flag(&mut *core.target, ranked, !short)? {
            let gap = need
                .saturating_sub(core.kept.as_ref().map_or(0, Kept::pool_pages))
                .max(1);
            return Err(Error::Kept(tessera_kv::Error::NoRoom(gap)));
        }
    }
    Ok(grew)
}

/// Shrinks an idle target and paged peer pool in lockstep.
pub fn dual_shrink_pool(core: &mut BatchCore<'_>, peer: &mut impl KeptPeer) -> Result<(), Error> {
    let (pct, idle) = (core.pool[1], core.waiting.is_empty());
    dual_shrink_pool_raw(&mut *core.target, &mut core.kept, peer, pct, idle)
}

pub(crate) fn dual_with_growth<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    dual_with_growth_taps(core, peer, None, grow)
}

fn dual_with_growth_taps<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    mut live_taps: Option<(&mut TapsBuf, usize)>,
    mut grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    let ranked = core.target.rank().is_some();
    loop {
        let res = grow(core, peer);
        if !ranked {
            match res {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                    let target = core.grown(cur).max(cur + extra);
                    tessera_speculate_core::follow::preserve_taps(core.target, &mut live_taps)?;
                    if !dual_grow_kv_pool(core, peer, target, true)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
            continue;
        }
        let (status, need, err) = match res {
            Ok(()) => (4usize, 0u32, None),
            Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                match cur
                    .checked_add(extra.max(1))
                    .and_then(|n| u32::try_from(n).ok())
                {
                    Some(n) => (3, n, None),
                    None => (2, 0, None),
                }
            }
            Err(Error::Kept(tessera_kv::Error::TierFull)) => (1, 0, None),
            Err(e) => (0, 0, Some(e)),
        };
        match core.target.sync_min(status)? {
            4 => return Ok(()),
            0 => return Err(err.unwrap_or(Error::RowPlace)),
            1 => return Err(Error::Kept(tessera_kv::Error::TierFull)),
            2 => return Err(Error::Kept(tessera_kv::Error::NoRoom(1))),
            _ => {
                let inv = core.target.sync_min((u32::MAX - need) as usize)? as u32;
                let min_pages = (u32::MAX - inv) as usize;
                tessera_speculate_core::follow::preserve_taps(core.target, &mut live_taps)?;
                if !dual_grow_kv_pool(core, peer, min_pages, true)? {
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(1)));
                }
            }
        }
    }
}

type KeptCopySnapshot = (
    Option<tessera_engine_hooks::KeptGrowSnapshot>,
    Option<tessera_engine_hooks::LanesSnapshot>,
    Option<tessera_engine_hooks::LanesSnapshot>,
);

fn restore_kept_snapshot(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    (kept, target, peer_lanes): KeptCopySnapshot,
) {
    if let (Some(snapshot), Some(kept)) = (kept, core.kept.as_mut()) {
        kept.restore_grow(snapshot);
    }
    if let (Some(snapshot), Some(lanes)) = (target, core.target.lanes_mut()) {
        lanes.restore(snapshot);
    }
    if let (Some(snapshot), Some(lanes)) = (peer_lanes, peer.peer_lanes_mut()) {
        lanes.restore(snapshot);
    }
}

fn sync_kept_copies(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    live_taps: Option<(&mut TapsBuf, usize)>,
    mut grow: impl FnMut(
        &mut Kept,
        &mut Lanes,
        Option<&mut Lanes>,
    ) -> Result<Vec<tessera_kv::PageCopy>, Error>,
) -> Result<(), Error> {
    let mut rollback = None;
    let res = dual_with_growth_taps(core, peer, live_taps, |core, peer| {
        rollback = Some((
            core.kept.as_ref().map(Kept::grow_snapshot),
            core.target.lanes().map(Lanes::snapshot),
            peer.peer_lanes().map(Lanes::snapshot),
        ));
        let res: Result<(), Error> = (|| {
            let (Some(kept), Some(page)) =
                (&mut core.kept, core.target.lanes().map(|l| l.page))
            else {
                return Ok(());
            };
            let copies = grow(
                kept,
                core.target.lanes_mut().expect("target lanes"),
                peer.peer_lanes_mut(),
            )?;
            if !copies.is_empty() {
                core.target.copy_kept_pages(page, &copies, None)?;
                if peer.peer_lanes().is_some() {
                    peer.peer_copy_pages(page, &copies)?;
                }
            }
            Ok(())
        })();
        if res.is_err()
            && let Some(snapshot) = rollback.take()
        {
            restore_kept_snapshot(core, peer, snapshot);
        }
        res
    });
    if res.is_err()
        && let Some(snapshot) = rollback
    {
        restore_kept_snapshot(core, peer, snapshot);
    }
    res
}

pub(crate) fn dual_ensure_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    rows: &[Row],
) -> Result<(), Error> {
    sync_kept_copies(core, peer, None, |kept, tl, mut dl| {
        kept.grow_rows_with(rows, |s, p| {
            tl.set(s, p);
            if let Some(d) = dl.as_deref_mut() {
                d.set(s, p);
            }
        })
    })
}

pub(crate) fn dual_ensure_slot_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    slot: u32,
    need: usize,
    live_taps: Option<(&mut TapsBuf, usize)>,
) -> Result<(), Error> {
    sync_kept_copies(core, peer, live_taps, |kept, tl, dl| {
        let (changed, copies) = kept.grow(slot, need)?;
        if let Some(p) = changed {
            tl.set(slot, p);
            if let Some(d) = dl {
                d.set(slot, p);
            }
        }
        Ok(copies)
    })
}

pub(crate) fn admit_dual_queue<T: Default>(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    already_busy: bool,
    reuse: bool,
    mut try_admit: impl FnMut(&mut Kept, &[u32], usize) -> Option<(u32, T)>,
) -> Result<Vec<(Admitted, T)>, Error> {
    let mut out = Vec::new();
    let c_max = core.target.bounded_c_max();
    while let Some(raw_len) = core.waiting.front().map(|(r, _)| r.tokens.len()) {
        let front_len = c_max.map_or(raw_len, |c| raw_len.min(c));
        if out.is_empty()
            && let Some(need) = core
                .kept
                .as_ref()
                .and_then(|k| k.grow_needed_for_admit(front_len))
        {
            grow_admit_pool(core, peer, need, !already_busy)?;
        }
        let (busy, gated) = (
            already_busy || !out.is_empty(),
            core.target.lanes().is_some() && c_max.is_none(),
        );
        let limit_of = |r: &tessera_engine_hooks::Request| {
            let ok = reuse && r.visual.is_none() && r.prompt_logprobs.is_none();
            usize::from(ok) * r.tokens.len().saturating_sub(1)
        };
        let extra = match (&mut core.kept, core.waiting.front()) {
            (Some(k), Some((req, _))) => {
                let toks = &req.tokens[..front_len];
                k.admit_need(toks, limit_of(req).min(front_len), 0)
            }
            _ => front_len,
        };
        let Some((slot, meta)) = core.admit_front((gated, busy, extra), |kept, req| {
            try_admit(kept, &req.tokens, limit_of(req))
        }) else {
            break;
        };
        out.push((core.pop_admitted(0, slot, ExactAdopt::plain(slot, 0)), meta));
    }
    Ok(out)
}

/// Admits waiting requests with their kept adopts.
pub(crate) fn admit_kept_queue(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    busy: bool,
    reuse: bool,
) -> Result<Vec<Admitted>, Error> {
    let exact = reuse && core.target.exact_tail_reusable();
    let rows = admit_dual_queue(core, peer, busy, reuse, |kept, tokens, limit| {
        kept.admit_any(tokens, limit, (exact, 0))
            .map(|a| (a.slot, a))
    })?;
    let mut out = Vec::with_capacity(rows.len());
    for (item, adopt) in rows {
        out.push(Admitted { adopt, ..item });
    }
    Ok(out)
}

/// Feeds one verified round to the draft trackers.
pub(crate) fn observe_verified(
    adaptive: &mut BatchAdaptive,
    (seq, rates, spec): (&mut ActiveSeq, &mut SlotRates, &mut SpecLen),
    (n, acc): (usize, usize),
    (observe_spec, last_lp): (bool, Option<&[f32]>),
    committed: &[u32],
) -> (usize, usize) {
    let (dk, da) = if n > 0 {
        seq.suffix.observe(n, acc)
    } else {
        seq.suffix.reset_round();
        (0, 0)
    };
    if dk > 0 {
        adaptive.observe(rates, dk, da);
        if observe_spec {
            spec.observe(dk, da, last_lp);
        }
    }
    rates.scan(adaptive.tokens(), committed);
    (dk, da)
}

pub struct DualCfg {
    pub spec_len: SpecLen,
    pub(crate) boot_spec: SpecLen,
    pub(crate) spec_sync: bool,
    pub adaptive: BatchAdaptive,
    pub(crate) moe: Option<(usize, usize)>,
    pub pending_timing: Option<(u32, f64)>,
    pub tap_width: usize,
    pub interleave: Box<dyn Interleave>,
}

impl DualCfg {
    pub fn open(
        target: &mut dyn Hooks,
        drafter_taps: usize,
        drafter_slots: usize,
        drafter_ctx: Option<usize>,
        max_k: usize,
        cost: CostModel,
    ) -> Result<(BatchCore<'_>, Self), Error> {
        let tap_width = target.tap_width().ok_or(Error::Taps)?;
        if tap_width != drafter_taps {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter_slots);
        let max_ctx = drafter_ctx.map_or(target.context(), |c| target.context().min(c));
        let spec_len = SpecLen::fixed(max_k).with_cost(cost);
        let mut cfg = Self::of(spec_len, target.moe_shape());
        cfg.tap_width = tap_width;
        Ok((BatchCore::new(target, slots, max_ctx, true), cfg))
    }

    pub(crate) fn of(spec_len: SpecLen, moe: Option<(usize, usize)>) -> Self {
        let adaptive = init_adaptive(&spec_len, moe);
        Self {
            boot_spec: spec_len.clone(),
            spec_len,
            spec_sync: true,
            adaptive,
            moe,
            pending_timing: None,
            tap_width: 0,
            interleave: Box::new(Cooldown::default()),
        }
    }

    pub fn set_spec_len(&mut self, spec_len: SpecLen) {
        self.boot_spec = spec_len.clone();
        self.apply_spec_len(spec_len);
        self.spec_sync = true;
    }

    /// Re-derives `spec_len` from the boot policy, keeping learned timing.
    pub(crate) fn tune_spec_len(&mut self, knob: &dyn Fn(&str, &str) -> Option<usize>) {
        let timing = *self.spec_len.timing();
        let mut next = self.boot_spec.tuned(knob);
        next.sync_timing(&timing);
        self.apply_spec_len(next);
        self.spec_sync = true;
    }

    pub(crate) fn apply_spec_len(&mut self, spec_len: SpecLen) {
        let tokens = self.adaptive.tokens().clone();
        self.adaptive = init_adaptive(&spec_len, self.moe);
        self.adaptive.set_tokens(tokens);
        self.spec_len = spec_len;
    }
}
