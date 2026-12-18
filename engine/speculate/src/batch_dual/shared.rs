use super::interleave::{Cooldown, Interleave};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore};
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine_hooks::{Error, ExactAdopt, Hooks, Kept, Lanes, Row, TapsBuf, TapsIn};
use tessera_speculate_core::adaptive::{BatchAdaptive, SlotRates};
use tessera_speculate_draft::{DflyDrafter, MtpDrafter};

/// Paged drafter peer synchronized with target kept KV growth.
pub trait KeptPeer {
    fn peer_lanes(&self) -> Option<&Lanes>;
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes>;
    fn peer_max_pages(&self) -> usize;
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error>;
    fn peer_copy_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error>;
}

macro_rules! impl_kept_peer {
    ($ty:ty) => {
        impl crate::batch_dual::KeptPeer for $ty {
            fn peer_lanes(&self) -> Option<&Lanes> {
                self.lanes()
            }
            fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
                self.lanes_mut()
            }
            fn peer_max_pages(&self) -> usize {
                self.max_pool_pages()
            }
            fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
                self.resize_kv_pool(target)
            }
            fn peer_copy_pages(
                &mut self,
                page: usize,
                copies: &[tessera_kv::PageCopy],
            ) -> Result<(), Error> {
                self.copy_kept_pages(page, copies).map(|_| ())
            }
        }
    };
}

impl_kept_peer!(MtpDrafter);
impl_kept_peer!(DflyDrafter);

impl KeptPeer for () {
    fn peer_lanes(&self) -> Option<&Lanes> {
        None
    }
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
        None
    }
    fn peer_max_pages(&self) -> usize {
        usize::MAX
    }
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
        Ok(target)
    }
    fn peer_copy_pages(
        &mut self,
        _page: usize,
        _copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        Ok(())
    }
}

pub(crate) fn dual_max_pool_pages(core: &BatchCore<'_>, peer: &impl KeptPeer) -> usize {
    let base = core.target.max_pool_pages();
    peer.peer_lanes()
        .map_or(base, |_| base.min(peer.peer_max_pages()))
}

pub(crate) fn dual_grow_kv_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    min_pages: usize,
    sync: bool,
) -> Result<bool, Error> {
    let local_max = dual_max_pool_pages(core, peer);
    let max = if sync {
        core.target.sync_min(local_max)?
    } else {
        local_max
    };
    let pct = core.pool[0];
    let Some((cur, target)) = core
        .kept
        .as_ref()
        .and_then(|k| k.grow_target(min_pages, max, pct))
    else {
        return Ok(false);
    };
    let t_res = core.target.resize_kv_pool(target);
    let p_res = match &t_res {
        Ok(got) if *got == target && peer.peer_lanes().is_some() => Some(peer.peer_resize(*got)),
        _ => None,
    };
    let ok = t_res.as_ref().is_ok_and(|&g| g == target)
        && p_res
            .as_ref()
            .is_none_or(|r| r.as_ref().is_ok_and(|&g| g >= target));
    let agreed = if sync {
        core.target.sync_min(usize::from(ok))? > 0
    } else {
        ok
    };
    if agreed {
        if let Some(kept) = &mut core.kept {
            kept.expand(target);
        }
        return Ok(target > cur);
    }
    if t_res.as_ref().is_ok_and(|&g| g != cur) && cur > 0 {
        let _ = core.target.resize_kv_pool(cur);
    }
    if let Some(Ok(g)) = &p_res
        && *g != cur
        && cur > 0
    {
        let _ = peer.peer_resize(cur);
    }
    if !sync || core.target.rank().is_none() {
        t_res?;
        if let Some(r) = p_res {
            r?;
        }
    }
    Ok(false)
}

pub(crate) fn dual_with_growth<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    mut grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        match grow(core, peer) {
            Ok(()) => return Ok(()),
            Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                let target = core.grown(cur).max(cur + extra);
                if !dual_grow_kv_pool(core, peer, target, true)? {
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                }
            }
            Err(e) => return Err(e),
        }
    }
}

fn sync_kept_copies(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    mut grow: impl FnMut(
        &mut Kept,
        &mut Lanes,
        Option<&mut Lanes>,
    ) -> Result<Vec<tessera_kv::PageCopy>, Error>,
) -> Result<(), Error> {
    dual_with_growth(core, peer, |core, peer| {
        let (Some(kept), Some(page)) = (&mut core.kept, core.target.lanes().map(|l| l.page)) else {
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
    })
}

pub(crate) fn dual_ensure_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    rows: &[Row],
) -> Result<(), Error> {
    sync_kept_copies(core, peer, |kept, tl, mut dl| {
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
) -> Result<(), Error> {
    sync_kept_copies(core, peer, |kept, tl, dl| {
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

pub(crate) fn taps_slice(buf: &TapsBuf, row_off: usize, rows: usize, width: usize) -> TapsIn<'_> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * width * 4) as u64,
            rows,
            stride: 0,
        },
        TapsBuf::Host(v) => TapsIn::Host(&v[row_off * width..(row_off + rows) * width]),
    }
}

pub(crate) fn init_adaptive(sl: &SpecLen, moe: Option<(usize, usize)>) -> BatchAdaptive {
    let c = &sl.cost;
    BatchAdaptive::new(sl.max_k(), (c.base_ms, c.per_row_ms, c.draft_round_ms), moe)
}

pub(crate) fn admit_dual_queue<T: Default>(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    already_busy: bool,
    reuse: bool,
    mut try_admit: impl FnMut(&mut Kept, &[u32], usize) -> Option<(u32, T)>,
) -> Vec<(Admitted, T)> {
    let mut out = Vec::new();
    let c_max = core.target.bounded_c_max();
    while let Some(raw_len) = core.waiting.front().map(|(r, _)| r.tokens.len()) {
        let front_len = c_max.map_or(raw_len, |c| raw_len.min(c));
        if let Some(need) = core
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(front_len))
        {
            let _ = dual_grow_kv_pool(core, peer, need, false);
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
    out
}

/// Admits waiting requests with their kept adopts.
pub(crate) fn admit_kept_queue(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    busy: bool,
    reuse: bool,
) -> Vec<Admitted> {
    let exact = reuse && core.target.exact_tail_reusable();
    let rows = admit_dual_queue(core, peer, busy, reuse, |kept, tokens, limit| {
        kept.admit_any(tokens, limit, (exact, 0))
            .map(|a| (a.slot, a))
    });
    let mut out = Vec::with_capacity(rows.len());
    for (item, adopt) in rows {
        out.push(Admitted { adopt, ..item });
    }
    out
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
            spec_sync: false,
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
    }

    /// Re-derives `spec_len` from the boot policy, keeping learned timing.
    pub(crate) fn tune_spec_len(&mut self, knob: &dyn Fn(&str, &str) -> Option<usize>) {
        let timing = *self.spec_len.timing();
        let mut next = self.boot_spec.tuned(knob);
        next.sync_timing(&timing);
        self.apply_spec_len(next);
    }

    pub(crate) fn apply_spec_len(&mut self, spec_len: SpecLen) {
        let tokens = self.adaptive.tokens().clone();
        self.adaptive = init_adaptive(&spec_len, self.moe);
        self.adaptive.set_tokens(tokens);
        self.spec_len = spec_len;
    }
}
