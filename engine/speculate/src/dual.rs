//! Online dual-drafter selection combining DFlash and native MTP.

use crate::solo::{
    Prefilled, SoloDraft, SpecReq, run_solo, solo_local_bad, solo_max_ctx, solo_target_unmanaged,
};
use crate::spec_len::{CostModel, SpecLen, SpecStats};
use crate::spec_loop::spec_entry;
pub(crate) use tessera_engine_hooks::split_taps;
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, TapsBuf, TapsIn};
pub use tessera_speculate_core::dual_selector::DualSelector;
use tessera_speculate_core::follow::sync_adopt;
pub(crate) use tessera_speculate_draft::dual_state::{DualState, DualStep};
use tessera_speculate_draft::{Drafter, MtpDrafter, SoloPool};

/// Dual-drafter speculative decoding combining DFlash and native MTP.
pub struct DualSpeculate<'a> {
    target: &'a mut dyn Hooks,
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    depth: usize,
    selector: DualSelector,
    prefill_chunk: Option<usize>,
}

impl<'a> DualSpeculate<'a> {
    /// Pairs a dual-tapped target engine with DFlash and MTP drafters.
    pub fn new(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        mtp: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if target.rank().is_none() {
            let w = dflash.tap_width() + mtp.hidden();
            let need = depth.max(dflash.draft_k());
            crate::solo::check_solo_pair(target, w, Some(depth), Some(need), true)?;
            if solo_local_bad(target, dflash.paged_unmanaged() || mtp.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let d_len = SpecLen::fixed(dflash.draft_k()).with_cost(CostModel::dual_dflash());
        let m_len = SpecLen::fixed(depth)
            .with_cost(CostModel::dual_mtp())
            .with_mtp_seeds();
        crate::spec_loop::drop_all_stages(dflash);
        Ok(Self {
            target,
            dflash,
            mtp,
            depth,
            selector: DualSelector::new(d_len, m_len),
            prefill_chunk: None,
        })
    }

    /// Replaces the online drafter selector configuration.
    pub fn with_selector(mut self, selector: DualSelector) -> Self {
        self.selector = selector;
        self
    }
}

spec_entry!(
    DualSpeculate<'a>,
    DualSelector,
    selector,
    |s, target, req, sel, emit| run_dual_req(target, s.dflash, s.mtp, s.depth, req, sel, emit)
);

fn run_dual_req(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    mtp: &mut MtpDrafter,
    depth: usize,
    req: SpecReq,
    selector: DualSelector,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (d_width, m_width) = (dflash.tap_width(), mtp.hidden());
    let win = dflash.sliding_window();
    let (lim, bad_t) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let mapped = dflash.agree_solo_cfg(target, lim, bad_t)?;
    let m_max_ctx = mtp.map_solo_cap(target, mapped, bad_t, depth)?;
    let need = depth.max(dflash.draft_k());
    crate::solo::check_solo_pair(target, d_width + m_width, Some(depth), Some(need), true)?;
    let mut solo = DualSolo {
        block: dflash.block(),
        d_width,
        m_width,
        total: d_width + m_width,
        max_ctx: mapped,
        m_max_ctx,
        d_ctx: dflash.context(),
        drop_before: win.map_or(0, |w| req.request.tokens.len().saturating_sub(w)),
        depth,
        selector: Some(selector),
        dflash,
        mtp,
        d_pool: None,
        m_pool: None,
    };
    solo.dflash.ttt.reset_slot(0);
    let res = run_solo(target, &mut solo, req, emit);
    solo.dflash.ttt.reset_slot(0);
    res
}

struct DualSolo<'a> {
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    selector: Option<DualSelector>,
    block: usize,
    d_width: usize,
    m_width: usize,
    total: usize,
    max_ctx: usize,
    m_max_ctx: usize,
    d_ctx: usize,
    drop_before: usize,
    depth: usize,
    d_pool: Option<SoloPool>,
    m_pool: Option<SoloPool>,
}

impl DualSolo<'_> {
    fn ensure_dflash(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(&mut self.d_pool, target, self.dflash, &mut self.d_ctx, need)
    }

    fn ensure_mtp(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(
            &mut self.m_pool,
            target,
            self.mtp,
            &mut self.m_max_ctx,
            need,
        )
    }
}

impl SoloDraft for DualSolo<'_> {
    type State = DualState;

    fn set_max_ctx(&mut self, max_ctx: usize) {
        self.max_ctx = self.max_ctx.min(max_ctx);
        self.m_max_ctx = self.m_max_ctx.min(max_ctx);
    }

    fn init_pool(&mut self, _target: &mut dyn Hooks, target_max_ctx: usize) -> Result<(), Error> {
        self.set_max_ctx(target_max_ctx);
        let d_pool = SoloPool::bind_drafter(self.dflash);
        let m_pool = SoloPool::bind_drafter(self.mtp);
        self.d_ctx = self.d_ctx.min(d_pool.max_ctx);
        self.m_max_ctx = self.m_max_ctx.min(m_pool.max_ctx);
        self.d_pool = Some(d_pool);
        self.m_pool = Some(m_pool);
        Ok(())
    }

    fn set_managed_pool(&mut self, managed: bool) {
        self.dflash.set_managed_pool(managed);
        self.mtp.set_managed_pool(managed);
    }

    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let (block, d_width, m_width, total) = (self.block, self.d_width, self.m_width, self.total);
        let drop_before = self.drop_before;
        let raw = taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, len, d_width, m_width);
        let end = pos + len;
        let d_need = (prompt.len() - drop_before) + block;
        if end > drop_before && d_need <= self.d_ctx && self.ensure_dflash(target, d_need)? {
            let skip = drop_before.saturating_sub(pos);
            let (d_end, d_pos) = (end - drop_before, pos + skip - drop_before);
            let (in_t, w) = (
                TapsIn::Host(&d_taps[skip * d_width..]),
                self.dflash.draft_wants(),
            );
            self.dflash
                .run_taps_synced(target, 0, prompt[end], d_end, d_pos, in_t, w)?;
        }
        if prompt.len() <= self.m_max_ctx && self.ensure_mtp(target, prompt.len())? {
            let shifted = &prompt[pos + 1..end + 1];
            let wants = self.mtp.wants();
            self.mtp.run_taps(
                target,
                (0, pos as u32),
                shifted,
                TapsIn::Host(&m_taps),
                wants,
                true,
            )?;
        }
        Ok(())
    }

    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DualState, Error> {
        let (pos, prompt, anchor) = (at.pos, at.prompt, at.anchor);
        let (d_width, m_width, total) = (self.d_width, self.m_width, self.total);
        let drop_before = self.drop_before;
        let selector = self.selector.take().expect("init runs once per request");
        let len = prompt.len() - pos;
        let raw = at.taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_all, m_taps) = split_taps(&raw, len, d_width, m_width);
        let skip = drop_before.saturating_sub(pos);
        let (d_pending, d_ctx_pos) = (d_all[skip * d_width..].to_vec(), pos + skip - drop_before);
        let m_tokens: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
        Ok(DualState::new(
            selector,
            (drop_before, d_ctx_pos, d_pending),
            (pos as u32, m_tokens, m_taps),
        ))
    }

    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (start, anchor, remaining): (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let room = remaining
            .saturating_sub(1)
            .min(self.max_ctx.saturating_sub(start + 1));
        if room == 0 {
            return Ok(None);
        }
        let d_need = (start - self.drop_before) + self.block;
        let can_dflash = start + self.block <= self.max_ctx
            && d_need <= self.d_ctx
            && self.ensure_dflash(target, d_need)?;
        let mut m_room = room.min(self.m_max_ctx.saturating_sub(start + 1));
        let mut can_mtp = m_room > 0;
        if can_mtp && !self.ensure_mtp(target, start + self.depth.min(m_room))? {
            m_room = room.min(self.m_max_ctx.saturating_sub(start + 1));
            can_mtp = m_room > 0 && self.ensure_mtp(target, start + self.depth.min(m_room))?;
        }
        if !can_dflash && !can_mtp {
            return Ok(None);
        }
        let step = DualStep {
            slot: 0,
            start,
            anchor,
            room,
            depth: self.depth.min(m_room),
            max_ctx: self.max_ctx,
            d_ctx: self.d_ctx,
            can_mtp,
            chunk: usize::MAX,
        };
        let (drafts, _) = st.draft(target, &mut *self.dflash, &mut *self.mtp, step)?;
        Ok(Some(drafts))
    }

    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (_, (spec_n, spec_acc), commit, _): (usize, (usize, usize), usize, f64),
        (posterior, block_taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let (dflash, d_width, m_width) = (&mut *self.dflash, self.d_width, self.m_width);
        let total = self.total;
        let raw = block_taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, commit, d_width, m_width);
        if !st.selector.use_mtp() {
            crate::spec_loop::ttt_observe_solo(
                &mut dflash.ttt,
                target,
                0,
                None,
                &posterior[..commit],
                spec_n,
                None,
            )?;
        } else {
            dflash.ttt.clear_cached([0]);
        }
        st.observe(
            spec_n,
            spec_acc,
            &posterior[..commit],
            &d_taps,
            &m_taps,
            Some(stats),
        );
        Ok(())
    }
}
