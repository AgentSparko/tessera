//! Shared per-sequence state for dual DFlash and MTP decoding.

use crate::{Drafter, MtpDrafter, draft_mtp, flush_mtp};
use std::time::Instant;
use tessera_engine_hooks::{Error, Hooks, TapsBuf, TapsIn, read_dev_cols, split_taps};
use tessera_speculate_core::dual_selector::DualSelector;
use tessera_speculate_core::follow::{
    agree_solo_proposal, agree_sums_flag, agree_sums_u32s, agree_target_prep, sync_adopt,
};
use tessera_speculate_core::is_lead;
use tessera_speculate_core::spec_len::SpecStats;

fn run_dflash(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    slot: u32,
    anchor: u32,
    start: usize,
    ctx_pos: usize,
    pending: &[f32],
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let d_slot = if dflash.slots() > 1 { slot } else { 0 };
    let wants = dflash.draft_wants();
    let outputs = dflash.run_taps_synced(
        target,
        d_slot,
        anchor,
        start,
        ctx_pos,
        TapsIn::Host(pending),
        wants,
    )?;
    let read = dflash.read_draft(&outputs);
    agree_target_prep(target, read)
}

/// Step limits and position for one dual-drafter round.
pub struct DualStep {
    pub slot: u32,
    pub start: usize,
    pub anchor: u32,
    pub room: usize,
    pub depth: usize,
    pub max_ctx: usize,
    pub d_ctx: usize,
    pub can_mtp: bool,
    pub chunk: usize,
}

/// Shared per-sequence state for dual DFlash and MTP decoding.
pub struct DualState {
    pub selector: DualSelector,
    /// Target position mapped to DFlash KV position zero.
    pub d_base: usize,
    pub d_ctx_pos: usize,
    pub d_pending: Vec<f32>,
    /// Next target position not yet written into MTP KV.
    pub m_start: u32,
    pub m_tokens: Vec<u32>,
    pub m_taps: Vec<f32>,
    pub round_mtp: bool,
    pub last_lp: Option<Vec<f32>>,
    pub last_mtp_d1: Option<u32>,
    pub switched: bool,
}

impl DualState {
    pub fn new(
        mut selector: DualSelector,
        (d_base, d_ctx_pos, d_pending): (usize, usize, Vec<f32>),
        (m_start, m_tokens, m_taps): (u32, Vec<u32>, Vec<f32>),
    ) -> Self {
        if let Some(&anchor) = m_tokens.last() {
            selector.scan_tokens(&[anchor]);
        }
        Self {
            selector,
            d_base,
            d_ctx_pos,
            d_pending,
            m_start,
            m_tokens,
            m_taps,
            round_mtp: false,
            last_lp: None,
            last_mtp_d1: None,
            switched: false,
        }
    }

    fn take_mtp(&mut self, start: usize) -> (u32, Vec<u32>, Vec<f32>) {
        let ms = self.m_start;
        self.m_start = start as u32;
        (
            ms,
            std::mem::take(&mut self.m_tokens),
            std::mem::take(&mut self.m_taps),
        )
    }

    fn step_dflash(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        slot: u32,
        anchor: u32,
        d_start: usize,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let out = run_dflash(
            target,
            dflash,
            slot,
            anchor,
            d_start,
            self.d_ctx_pos,
            &self.d_pending,
        )?;
        self.d_ctx_pos = d_start;
        self.d_pending.clear();
        Ok(out)
    }

    /// Proposes next drafts and returns any updated MTP cache watermark.
    pub fn draft(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        self.draft_live(target, dflash, mtp, step, None)
    }

    /// Proposes drafts, keeping `live` device taps on GPU when possible.
    pub fn draft_live(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
        live: Option<(TapsBuf, usize)>,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        let t0 = Instant::now();
        let out = self.draft_live_step(target, dflash, mtp, step, live)?;
        if is_lead(target) {
            SpecStats::record_draft_ms(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    fn draft_live_step(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
        live: Option<(TapsBuf, usize)>,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        let block = dflash.block();
        let d_start = step.start - self.d_base;
        let can_dflash = step.start + block <= step.max_ctx && d_start + block <= step.d_ctx;
        let (use_mtp, switched) = if step.can_mtp {
            self.selector.decide_next(can_dflash)
        } else {
            (false, self.selector.set_use_mtp(false))
        };
        let use_mtp = agree_sums_flag(target, use_mtp)?;
        self.round_mtp = use_mtp;
        self.switched = switched;
        self.last_mtp_d1 = None;
        let (d_w, m_w) = (dflash.tap_width(), mtp.hidden());
        let total = d_w + m_w;
        let is_dev = matches!(live, Some((TapsBuf::Device { .. }, _)));
        let all_dev = if live.is_some() && target.rank().is_some() {
            target.sync_min(usize::from(is_dev))? == 1
        } else {
            is_dev
        };
        if !use_mtp {
            let mut mtp_valid = None;
            let probe_mtp =
                agree_sums_flag(target, step.can_mtp && self.selector.should_probe_mtp())?;
            let live_dev = match live {
                Some((TapsBuf::Device { slot, addr, .. }, commit))
                    if all_dev && self.d_pending.is_empty() =>
                {
                    Some((slot, addr, commit))
                }
                Some((taps, commit)) => {
                    let raw = taps.into_host(target.runner(), total).map_err(Error::from);
                    let raw = sync_adopt(target, raw)?;
                    let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                    self.d_pending.extend_from_slice(&dt);
                    self.m_taps.extend_from_slice(&mt);
                    None
                }
                None => None,
            };
            let (mut drafts, lp) = match live_dev {
                Some((slot, addr, commit)) => {
                    let wants = dflash.draft_wants();
                    let inp = TapsIn::Device {
                        addr,
                        rows: commit,
                        stride: total,
                    };
                    let d_slot = if dflash.slots() > 1 { step.slot } else { 0 };
                    let out = dflash.run_taps_synced(
                        target,
                        d_slot,
                        step.anchor,
                        d_start,
                        self.d_ctx_pos,
                        inp,
                        wants,
                    );
                    let out = sync_adopt(target, out)?;
                    self.d_ctx_pos = d_start;
                    let mt = read_dev_cols(target.runner(), slot, commit, total, d_w, m_w);
                    let mt = sync_adopt(target, mt)?;
                    self.m_taps.extend_from_slice(&mt);
                    let rd = dflash.read_draft(&out);
                    sync_adopt(target, rd)?
                }
                None => {
                    let sd = self.step_dflash(target, dflash, step.slot, step.anchor, d_start);
                    sync_adopt(target, sd)?
                }
            };
            if probe_mtp {
                let (ms, toks, taps) = self.take_mtp(step.start);
                let fl = flush_mtp(
                    target,
                    mtp,
                    (step.slot, ms),
                    (&toks, &taps),
                    step.chunk,
                    true,
                );
                self.last_mtp_d1 = sync_adopt(target, fl)?;
                agree_sums_u32s(target, self.last_mtp_d1.as_slice())?;
                mtp_valid = Some(ms as usize + toks.len());
            }
            let k = self.selector.dflash.choose(
                lp.as_deref(),
                drafts.len().min(step.room),
                drafts.len(),
            );
            self.last_lp = lp;
            drafts.truncate(k);
            return Ok((drafts, mtp_valid));
        }
        let live_mtp = match live {
            Some((taps @ TapsBuf::Device { slot, .. }, commit))
                if all_dev
                    && self.m_taps.is_empty()
                    && self.m_tokens.len() == commit
                    && commit <= step.chunk =>
            {
                let dt = read_dev_cols(target.runner(), slot, commit, total, 0, d_w);
                let dt = sync_adopt(target, dt)?;
                self.d_pending.extend_from_slice(&dt);
                Some(taps)
            }
            Some((taps, commit)) => {
                let raw = taps.into_host(target.runner(), total).map_err(Error::from);
                let raw = sync_adopt(target, raw)?;
                let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                self.d_pending.extend_from_slice(&dt);
                self.m_taps.extend_from_slice(&mt);
                None
            }
            None => None,
        };
        if agree_sums_flag(target, self.selector.should_probe(can_dflash))? {
            let sd = self.step_dflash(target, dflash, step.slot, step.anchor, d_start);
            let (probe, lp) = sync_adopt(target, sd)?;
            agree_solo_proposal(target, 3, &probe, &[], lp.as_deref().unwrap_or(&[]))?;
            self.selector.start_probe(probe, lp);
        }
        let (ms, toks, taps) = self.take_mtp(step.start);
        let avail = step.depth.min(self.selector.mtp.max_k()).min(step.room);
        if let Some(dev_taps) = live_mtp {
            let dm = draft_mtp(
                target,
                mtp,
                &self.selector.mtp,
                step.slot,
                ms,
                &toks,
                &dev_taps,
                Some((d_w, total)),
                step.start,
                avail,
                None,
            );
            let (drafts, lp) = sync_adopt(target, dm)?;
            self.last_lp = lp;
            return Ok((drafts, Some(step.start)));
        }
        let split = toks.len().saturating_sub(step.chunk);
        if split > 0 {
            let fl = flush_mtp(
                target,
                mtp,
                (step.slot, ms),
                (&toks[..split], &taps[..split * m_w]),
                step.chunk,
                false,
            );
            sync_adopt(target, fl)?;
        }
        let tail_taps = TapsBuf::Host(taps[split * m_w..].to_vec());
        let dm = draft_mtp(
            target,
            mtp,
            &self.selector.mtp,
            step.slot,
            ms + split as u32,
            &toks[split..],
            &tail_taps,
            None,
            step.start,
            avail,
            None,
        );
        let (drafts, lp) = sync_adopt(target, dm)?;
        self.last_lp = lp;
        Ok((drafts, Some(step.start)))
    }

    /// Records verified tokens without copying taps to host yet.
    pub fn observe_tokens(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        stats: Option<&mut SpecStats>,
    ) {
        if let Some(stats) = stats {
            if self.switched {
                stats.switches += 1;
            }
            if self.round_mtp {
                stats.mtp_steps += 1;
            } else {
                stats.dflash_steps += 1;
            }
        }
        if drafted > 0 {
            if self.round_mtp {
                self.selector
                    .observe_mtp(drafted, accepted, self.last_lp.as_deref(), committed);
            } else {
                self.selector.observe_dflash(
                    drafted,
                    accepted,
                    self.last_lp.as_deref(),
                    self.last_mtp_d1,
                    committed[0],
                );
            }
        } else {
            self.selector.feed_probe(committed);
        }
        self.selector.scan_tokens(committed);
        self.m_tokens.extend_from_slice(committed);
    }

    /// Records verified tokens and queues committed taps for next round.
    pub fn observe(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        d_taps: &[f32],
        m_taps: &[f32],
        stats: Option<&mut SpecStats>,
    ) {
        self.observe_tokens(drafted, accepted, committed, stats);
        self.d_pending.extend_from_slice(d_taps);
        self.m_taps.extend_from_slice(m_taps);
    }
}
