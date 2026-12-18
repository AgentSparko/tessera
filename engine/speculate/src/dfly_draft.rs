//! Hy4-flash DFly2 speculative decoding over a tapped target.

use crate::SpecStats;
use crate::solo::{Prefilled, SoloDraft, SpecReq, run_solo};
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::spec_entry;
use std::time::Instant;
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, TapsBuf};
use tessera_graph::Role;
use tessera_lower::Wants;
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_core::follow::{
    check_solo_pair, solo_local_bad, solo_max_ctx, solo_target_unmanaged,
};
use tessera_speculate_draft::{DflyDrafter, SoloPool};

/// Built-in Hy4-flash DFly2 speculative decoding over a tapped target.
pub struct DflySpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut DflyDrafter,
    spec_len: SpecLen,
    prefill_chunk: Option<usize>,
}

impl<'a> DflySpeculate<'a> {
    /// Pairs a tapped Hy4-flash target with its built-in DFly2 drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut DflyDrafter) -> Result<Self, Error> {
        if target.rank().is_none() {
            check_solo_pair(
                target,
                drafter.tap_width(),
                None,
                Some(drafter.draft_k()),
                false,
            )?;
            if solo_local_bad(target, drafter.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let spec_len = SpecLen::fixed(drafter.draft_k()).with_cost(CostModel::mtp());
        Ok(Self {
            target,
            drafter,
            spec_len,
            prefill_chunk: None,
        })
    }
}

/// Max tokens past a boundary before the drafter ring wraps.
pub fn dfly_ring_slack(drafter: &DflyDrafter) -> usize {
    tessera_lower::sliding_ring_slack(&drafter.core.graph)
}

spec_entry!(DflySpeculate<'a>, SpecLen, spec_len => with_spec_len, |s, target, req, spec, emit| run_dfly(target, s.drafter, req, spec, emit));

struct DflyState {
    pending_start: u32,
    pending_len: usize,
    pending_taps: TapsBuf,
    mrope_delta: i32,
    spec: SpecLen,
}

struct DflySolo<'a> {
    d: &'a mut DflyDrafter,
    max_ctx: usize,
    mrope_delta: i32,
    wants: Wants,
    spec: Option<SpecLen>,
    pool: Option<SoloPool>,
}

impl DflySolo<'_> {
    fn ensure_draft(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(&mut self.pool, target, self.d, &mut self.max_ctx, need)
    }
}

fn run_dfly(
    target: &mut dyn Hooks,
    drafter: &mut DflyDrafter,
    req: SpecReq,
    spec: SpecLen,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (lim, bad) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let max_ctx = drafter.map_solo_cap(target, lim, bad)?;
    check_solo_pair(
        target,
        drafter.tap_width(),
        None,
        Some(drafter.draft_k()),
        false,
    )?;
    let p_len = req.request.tokens.len() as u32;
    let visual = target.take_slot_visual_local(0);
    let mrope_delta = visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32);
    target.set_slot_visual_local(0, visual);
    let wants = Wants::roles(&drafter.core.graph, 0, &[Role::Tokens]);
    let mut solo = DflySolo {
        d: drafter,
        max_ctx,
        mrope_delta,
        wants,
        spec: Some(spec),
        pool: None,
    };
    run_solo(target, &mut solo, req, emit)
}

impl SoloDraft for DflySolo<'_> {
    type State = DflyState;

    fn set_max_ctx(&mut self, max_ctx: usize) {
        self.max_ctx = self.max_ctx.min(max_ctx);
    }

    fn init_pool(&mut self, _t: &mut dyn Hooks, target_max_ctx: usize) -> Result<(), Error> {
        self.set_max_ctx(target_max_ctx);
        let pool = SoloPool::bind_drafter(self.d);
        self.max_ctx = self.max_ctx.min(pool.max_ctx);
        self.pool = Some(pool);
        Ok(())
    }

    fn set_managed_pool(&mut self, managed: bool) {
        self.d.set_managed_pool(managed);
    }

    fn on_chunk(
        &mut self,
        t: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let end = pos + len;
        let need = end + self.d.draft_k() + 1;
        if prompt.len() <= self.max_ctx
            && len > 0
            && need <= self.max_ctx
            && self.ensure_draft(t, need)?
        {
            let d = &mut *self.d;
            let seq = DflySeq {
                slot: 0,
                ctx_start: pos as u32,
                ctx_len: len,
                taps: taps.as_in(),
                anchor_row: len - 1,
                anchor_pos: end as u32,
                mrope_delta: self.mrope_delta,
                bonus_tok: d.mask_token,
            };
            d.step_batch_synced(t, &[seq], Wants::NONE, true)?;
        }
        Ok(())
    }

    fn init(&mut self, _: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DflyState, Error> {
        Ok(DflyState {
            pending_start: at.pos as u32,
            pending_len: at.prompt.len() - at.pos,
            pending_taps: at.taps,
            mrope_delta: self.mrope_delta,
            spec: self.spec.take().expect("init runs once per request"),
        })
    }

    fn draft(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DflyState,
        (start, bonus_tok, rem): (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let need = start + self.d.draft_k() + 1;
        if rem == 0 {
            let end = (st.pending_start as usize + st.pending_len).max(need);
            if st.pending_len > 0 && end <= self.max_ctx && self.ensure_draft(t, end)? {
                let d = &mut *self.d;
                let seq = DflySeq {
                    slot: 0,
                    ctx_start: st.pending_start,
                    ctx_len: st.pending_len,
                    taps: st.pending_taps.as_in(),
                    anchor_row: st.pending_len - 1,
                    anchor_pos: start as u32,
                    mrope_delta: st.mrope_delta,
                    bonus_tok: d.mask_token,
                };
                d.step_batch_synced(t, &[seq], Wants::NONE, true)?;
            }
            return Ok(None);
        }
        let max_ctx = self.max_ctx;
        let avail = self
            .d
            .draft_k()
            .min(st.spec.max_k())
            .min(rem.saturating_sub(1))
            .min(max_ctx.saturating_sub(start + 1));
        if avail == 0 || need > max_ctx || !self.ensure_draft(t, need)? {
            return Ok(None);
        }
        let d = &mut *self.d;
        let seq = DflySeq {
            slot: 0,
            ctx_start: st.pending_start,
            ctx_len: st.pending_len,
            taps: st.pending_taps.as_in(),
            anchor_row: st.pending_len - 1,
            anchor_pos: start as u32,
            mrope_delta: st.mrope_delta,
            bonus_tok,
        };
        let t0 = Instant::now();
        let mut ids = d
            .step_batch_synced(t, &[seq], self.wants, true)?
            .pop()
            .unwrap_or_default();
        if crate::is_lead(t) {
            SpecStats::record_draft_ms(t0.elapsed().as_secs_f64() * 1e3);
        }
        ids.truncate(avail);
        Ok(Some(ids))
    }

    fn advance(
        &mut self,
        _: &mut dyn Hooks,
        st: &mut DflyState,
        (start, _, commit, _): (usize, (usize, usize), usize, f64),
        (_, taps): (&[u32], TapsBuf),
        _: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        st.pending_start = start as u32;
        st.pending_len = commit;
        st.pending_taps = taps;
        Ok(())
    }
}
