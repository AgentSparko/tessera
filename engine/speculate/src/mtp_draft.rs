//! Native MTP speculative decoding over a target and MTP drafter.

use crate::SpecStats;
use crate::draft_vocab::DraftVocabState;
use crate::solo::{Prefilled, SoloDraft, SpecReq, run_solo};
use crate::spec_len::{CostModel, DFlashTiming, SpecLen};
use crate::spec_loop::spec_entry;
use crate::suffix::{MtpPolicy, SuffixCfg, SuffixState};
use std::time::Instant;
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, TapsBuf};
use tessera_lower::Wants;
use tessera_speculate_core::follow::{
    check_solo_pair, solo_local_bad, solo_max_ctx, solo_target_unmanaged,
};
use tessera_speculate_draft::{MtpDrafter, SoloPool, draft_mtp, split_tail_prefill, warm_solo_ple};

/// Native MTP speculative decoding over a target and MTP pair.
pub struct MtpSpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut MtpDrafter,
    depth: usize,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
}

impl<'a> MtpSpeculate<'a> {
    /// Pairs a tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if target.rank().is_none() {
            check_solo_pair(target, drafter.hidden(), Some(depth), None, false)?;
            if solo_local_bad(target, drafter.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let spec = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            target,
            drafter,
            depth,
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
                draft_off: false,
                residual: true,
            },
            prefill_chunk: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.policy.spec = self.policy.spec.tuned(&knob);
        self.policy.suffix = SuffixCfg::from_knob(&knob);
        self.policy.draft_off = knob("spec", "draft_mode").unwrap_or(0) == 1;
        self.policy.residual = knob("spec", "exact_sampled").unwrap_or(0) == 0;
        self
    }
}

spec_entry!(
    MtpSpeculate<'a>,
    MtpPolicy,
    policy,
    |s, target, req, pol, emit| run_mtp_req(
        target,
        s.drafter,
        s.depth,
        &mut s.policy.spec,
        req,
        pol,
        emit
    )
);

fn run_mtp_req(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    depth: usize,
    policy_spec: &mut SpecLen,
    mut req: SpecReq,
    policy: MtpPolicy,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let scfg = policy
        .suffix
        .when(!req.guided && req.request.min_tokens == 0);
    let (lim, bad) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let max_ctx = drafter.map_solo_cap(target, lim, bad, depth)?;
    check_solo_pair(target, drafter.hidden(), Some(depth), None, false)?;
    let timing = DFlashTiming::new(target.rank(), req.guided, policy_spec);
    let mut solo = MtpSolo {
        hidden: drafter.hidden(),
        max_ctx,
        drafter,
        depth,
        spec: Some(policy.spec),
        scfg,
        draft_off: policy.draft_off,
        timing,
        target_cold: target.runner().cold_events(),
        pool: None,
    };
    req.residual = policy.residual;
    let stats = run_solo(target, &mut solo, req, emit)?;
    solo.timing.finish(policy_spec);
    Ok(stats)
}

struct MtpSolo<'a> {
    drafter: &'a mut MtpDrafter,
    depth: usize,
    hidden: usize,
    max_ctx: usize,
    spec: Option<SpecLen>,
    scfg: SuffixCfg,
    draft_off: bool,
    timing: DFlashTiming,
    target_cold: u64,
    pool: Option<SoloPool>,
}

impl MtpSolo<'_> {
    fn ensure_draft(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(
            &mut self.pool,
            target,
            self.drafter,
            &mut self.max_ctx,
            need,
        )
    }

    fn draft_step(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        (start, anchor, remaining): (usize, u32, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        let depth = self.depth;
        let MtpState {
            pstart,
            ptoks,
            ptaps,
            spec,
            last_lp,
            vocab,
            hist,
            suffix,
            ..
        } = st;
        let flush = |d: &mut MtpDrafter, t: &mut dyn Hooks| {
            d.run_taps(t, (0, *pstart), ptoks, ptaps.as_in(), Wants::NONE, true)
        };
        if self.draft_off {
            *last_lp = None;
            let room = remaining
                .saturating_sub(1)
                .min(self.max_ctx.saturating_sub(start + 1));
            let slim = room.min(target.exact_tail_slack());
            if remaining > 0
                && let Some(drafts) = suffix.peek_direct(hist, slim)
            {
                suffix.set_direct(drafts.len());
                warm_solo_ple(target, 0, start, anchor, &drafts);
                return Ok(Some(drafts));
            }
            return Ok(None);
        }
        if remaining == 0 {
            let end = *pstart as usize + ptoks.len();
            if !ptoks.is_empty() && end <= self.max_ctx && self.ensure_draft(target, end)? {
                flush(&mut *self.drafter, target)?;
            }
            *last_lp = None;
            return Ok(None);
        }
        let room = remaining
            .saturating_sub(1)
            .min(self.max_ctx.saturating_sub(start + 1));
        let mut avail = depth.min(spec.max_k()).min(room);
        if avail == 0 {
            return Ok(None);
        }
        let slim = room.min(target.exact_tail_slack());
        if let Some(drafts) = suffix.peek_direct(hist, slim) {
            let end = *pstart as usize + ptoks.len();
            if !ptoks.is_empty() && end <= self.max_ctx && self.ensure_draft(target, end)? {
                flush(&mut *self.drafter, target)?;
            }
            suffix.set_direct(drafts.len());
            *last_lp = None;
            warm_solo_ple(target, 0, start, anchor, &drafts);
            return Ok(Some(drafts));
        }
        let need = (*pstart as usize + ptoks.len()).max(start + avail);
        if !self.ensure_draft(target, need)? {
            let room = remaining
                .saturating_sub(1)
                .min(self.max_ctx.saturating_sub(start + 1));
            avail = depth.min(spec.max_k()).min(room);
            let retry = (*pstart as usize + ptoks.len()).max(start + avail);
            if avail == 0 || !self.ensure_draft(target, retry)? {
                return Ok(None);
            }
        }
        let d_cold0 = (self.drafter.cold_events(), target.runner().cold_events());
        let t0 = Instant::now();
        let (mut drafts, lp) = draft_mtp(
            target,
            &mut *self.drafter,
            spec,
            0,
            *pstart,
            ptoks,
            ptaps,
            None,
            start,
            avail,
            vocab.limit(),
        )?;
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let d_cold = (self.drafter.cold_events(), target.runner().cold_events()) != d_cold0;
        if crate::is_lead(target) {
            SpecStats::record_draft_ms(draft_ms);
        }
        let mtp_n = drafts.len();
        if !d_cold {
            self.timing.observe_draft_steps(spec, mtp_n, draft_ms);
        }
        if suffix.extend(hist, &mut drafts, slim) {
            warm_solo_ple(target, 0, start, anchor, &drafts);
        }
        *last_lp = lp;
        Ok(Some(drafts))
    }
}

struct MtpState {
    pstart: u32,
    ptoks: Vec<u32>,
    ptaps: TapsBuf,
    spec: SpecLen,
    last_lp: Option<Vec<f32>>,
    vocab: DraftVocabState,
    hist: Vec<u32>,
    suffix: SuffixState,
    rounds: usize,
}

impl SoloDraft for MtpSolo<'_> {
    type State = MtpState;

    fn split_spec(
        &self,
        st: &MtpState,
        spec_n: usize,
        spec_acc: usize,
    ) -> ((usize, usize), (usize, usize)) {
        st.suffix.split_counts(spec_n, spec_acc)
    }

    fn set_max_ctx(&mut self, max_ctx: usize) {
        self.max_ctx = self.max_ctx.min(max_ctx);
    }

    fn init_pool(&mut self, _target: &mut dyn Hooks, target_max_ctx: usize) -> Result<(), Error> {
        self.set_max_ctx(target_max_ctx);
        let pool = SoloPool::bind_drafter(self.drafter);
        self.max_ctx = self.max_ctx.min(pool.max_ctx);
        self.pool = Some(pool);
        Ok(())
    }

    fn set_managed_pool(&mut self, managed: bool) {
        self.drafter.set_managed_pool(managed);
    }

    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        if !self.draft_off
            && prompt.len() <= self.max_ctx
            && self.ensure_draft(target, prompt.len())?
        {
            let t = &prompt[pos + 1..pos + len + 1];
            let d = &mut *self.drafter;
            d.run_taps(target, (0, pos as u32), t, taps.as_in(), Wants::NONE, true)?;
        }
        Ok(())
    }

    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<MtpState, Error> {
        let (pos, prompt, anchor) = (at.pos, at.prompt, at.anchor);
        let hidden = self.hidden;
        let spec = self.spec.take().expect("init runs once per request");
        let mut hist = prompt.to_vec();
        hist.push(anchor);
        let suffix = SuffixState::new(self.scfg, &hist);
        let mut vocab = DraftVocabState::new(prompt, target.draft_vocab_cap());
        vocab.observe(&[anchor]);
        let can_init = !self.draft_off
            && prompt.len() <= self.max_ctx
            && self.ensure_draft(target, prompt.len())?;
        let (pstart, ptoks, ptaps) = if !can_init {
            (pos as u32, Vec::new(), TapsBuf::Host(Vec::new()))
        } else {
            let pend: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
            split_tail_prefill(target, &mut *self.drafter, 0, pos, pend, at.taps, hidden)?
        };
        self.target_cold = target.runner().cold_events();
        Ok(MtpState {
            pstart,
            ptoks,
            ptaps,
            spec,
            last_lp: None,
            vocab,
            hist,
            suffix,
            rounds: 0,
        })
    }

    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        meta: (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let out = self.draft_step(target, st, meta)?;
        self.target_cold = target.runner().cold_events();
        Ok(out)
    }

    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        (start, (spec_n, spec_acc), commit, verify_ms): (usize, (usize, usize), usize, f64),
        (posterior, mut taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let t_cold = target.runner().cold_events();
        let verify_cold = t_cold != self.target_cold;
        self.target_cold = t_cold;
        st.rounds += 1;
        if spec_n > 0 {
            let (mk, ma) = st.suffix.observe(spec_n, spec_acc);
            let lp = (mk > 0).then_some(st.last_lp.as_deref()).flatten();
            st.spec.observe(mk, ma, lp);
            stats.mtp_steps += usize::from(mk > 0);
        }
        if !verify_cold {
            self.timing
                .observe_verify(&mut st.spec, 1 + spec_n, verify_ms);
        }
        self.timing.sync_rank(target, &mut st.spec, st.rounds)?;
        st.hist.extend_from_slice(&posterior[..commit]);
        st.vocab.observe(&posterior[..commit]);
        if self.draft_off {
            return Ok(());
        }
        st.pstart = start as u32;
        st.ptoks = posterior[..commit].to_vec();
        taps.keep_rows(commit, self.hidden);
        st.ptaps = taps;
        Ok(())
    }
}
