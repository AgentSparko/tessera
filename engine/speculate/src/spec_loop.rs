//! Shared SPMD speculative entry macro and re-exports.

use crate::solo::{
    DraftProposal, Prefilled, SoloDraft, SoloKept, SpecReq, run_solo, solo_max_ctx,
    solo_target_unmanaged,
};
pub(crate) use crate::solo::{FNV_SEED, fnv_u32, span};
use crate::spec_len::SpecStats;
use crate::spec_len::{DFlashState, DFlashTiming, SkipEvent, SpecLen};
use crate::suffix::{DFlashSuffix, MtpPolicy};
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Error, Event, GumbelKey, Hooks, Pick, Request, TapsBuf, TokenLogprob, VerifyOut,
};
use tessera_lower::Slot;
pub(crate) use tessera_speculate_core::follow::ttt_observe_solo;
use tessera_speculate_core::follow::{agree_taps_runner, agree_target_prep};
use tessera_speculate_draft::{Drafter, SoloPool, warm_solo_ple};
use tessera_speculate_tree::{
    LogitsDraft, MarkovStep, SpecTree, TreeConfig, build_logits_at, build_markov_at, verify_greedy,
    verify_sampled,
};

macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)? $(, gumbel = $gumbel:ident $(, draft_temp_cap = $cap:ident $(, tree = $tree:ident)?)?)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn $setter(mut self, $field: $policy) -> Self {
                    self.$field = $field;
                    self
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                let $this = self;
                $crate::solo::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool =
                            &mut |_| true;
                        tessera_speculate_core::follow::agree_solo_target($target)?;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: tessera_engine_hooks::Request,
                emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
            ) -> Result<$crate::SpecStats, tessera_engine_hooks::Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                #[allow(unused_mut, unused_assignments)]
                let mut gumbel = false;
                #[allow(unused_mut, unused_assignments)]
                let mut draft_temp_cap = None;
                #[allow(unused_mut, unused_assignments)]
                let mut tree = None;
                $(
                    gumbel = $this.$gumbel;
                    $(
                        draft_temp_cap = $this.$cap;
                        $(tree = $this.$tree;)?
                    )?
                )?
                let mut $req = $crate::solo::SpecReq {
                    guided: request.is_guided(),
                    request,
                    chunk: $this.prefill_chunk,
                    gumbel,
                    draft_temp_cap,
                    tree,
                };
                $this.target.settle()?;
                if !$crate::solo::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let _guard = tessera_engine_settings::metrics::enter_request(
                    $req.request.tokens.len(),
                    $crate::is_lead($this.target),
                );
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = tessera_speculate_core::follow::agree_solo_target($target)
                    .and_then(|()| $body);
                $target.clear_slot_visual_local(0);
                if stats.is_ok() || $target.rank().is_none() {
                    $target.settle()?;
                }
                stats
            }
        }
    };
}
pub(crate) use spec_entry;

/// Request context for DFlash skip-drafting, suffix matching, and timing.
struct DFlashCtx<'a> {
    dr: &'a mut Drafter,
    pol: Option<MtpPolicy>,
    dims: [usize; 6],
    overlap: bool,
    draft_off: bool,
    tree: Option<TreeConfig>,
    timing: DFlashTiming,
    last_anchor: Option<u32>,
    kept: Option<&'a mut SoloKept>,
    pool: Option<SoloPool>,
}

impl<'a> DFlashCtx<'a> {
    fn ensure_draft(&mut self, t: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(&mut self.pool, t, self.dr, &mut self.dims[3], need)
    }

    fn new(
        t: &dyn Hooks,
        dr: &'a mut Drafter,
        policy: &SpecLen,
        req: &SpecReq,
        (pol, overlap, mapped): (MtpPolicy, bool, usize),
        kept: Option<&'a mut SoloKept>,
    ) -> Self {
        let skip = kept.as_ref().map_or(0, |k| k.skip);
        let drop = dr.sliding_window().map_or(skip, |w| {
            req.request.tokens.len().saturating_sub(w).max(skip)
        });
        let max_rows = req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(mapped);
        let dims = [
            dr.block(),
            dr.tap_width(),
            mapped,
            dr.context(),
            drop,
            max_rows,
        ];
        let tree = req.tree.filter(|c| {
            c.budget > 1
                && t.has_tree_verify()
                && (dr.has_lattice() || dr.has_logits())
                && !req.guided
                && req.request.min_tokens == 0
        });
        let draft_off = pol.draft_off;
        Self {
            dr,
            pol: Some(pol),
            dims,
            overlap,
            draft_off,
            tree,
            timing: DFlashTiming::new(t.rank(), req.guided, policy),
            last_anchor: None,
            kept,
            pool: None,
        }
    }

    fn flush_once(
        t: &mut dyn Hooks,
        dr: &mut Drafter,
        st: &mut DFlashState,
        tap_w: usize,
        (anchor, d_start): (u32, usize),
        w: tessera_lower::Wants,
    ) -> Result<(Vec<Slot>, usize), Error> {
        let ctx_pos = st.taps.ctx_pos();
        let pf = st
            .taps
            .prepare_flush(dr.runner_mut(), t.runner(), tap_w, d_start);
        let flushed = agree_target_prep(t, pf)?;
        dr.note_stage(st.taps.take_stats());
        let taps_in = agree_target_prep(t, st.taps.flush_in(tap_w))?;
        let first = agree_target_prep(t, dr.run_taps(0, anchor, d_start, ctx_pos, taps_in, w));
        let out = match first {
            Ok(out) => out,
            Err(Error::Run(r))
                if r.is_oom()
                    && t.agree_sums_range(u64::from(st.taps.is_device_staged()))?.0 > 0 =>
            {
                let sp = st.taps.spill_host(dr.runner_mut(), tap_w);
                agree_target_prep(t, sp)?;
                dr.note_stage(st.taps.take_stats());
                let host_in = agree_target_prep(t, st.taps.flush_in(tap_w))?;
                agree_target_prep(t, dr.run_taps(0, anchor, d_start, ctx_pos, host_in, w))?
            }
            Err(e) => return Err(e),
        };
        st.taps.finish_flush(dr.runner_mut(), d_start);
        Ok((out, flushed))
    }

    fn prepare_step(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (fits, rem, room): (bool, usize, usize),
        (gkey_none, allow): (bool, bool),
    ) -> Result<Option<usize>, Error> {
        let [_, tap_w, ..] = self.dims;
        let dr = &mut *self.dr;
        let max_k = if gkey_none {
            dr.max_draft_k(false).min(st.state.spec.max_k())
        } else {
            dr.draft_k()
        };
        let avail = max_k.min(room);
        let pd = st
            .state
            .prepare_draft(dr.runner_mut(), t.runner(), tap_w, fits, rem, avail);
        let ready = agree_target_prep(t, pd)?;
        dr.note_stage(st.state.taps.take_stats());
        if ready.is_none() || !allow {
            if ready.is_none() && fits && rem > 1 && avail > 0 && crate::is_lead(t) {
                SpecStats::record_skip();
            }
            agree_target_prep(t, dr.drain_overlap())?;
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(None);
        }
        Ok(Some(avail))
    }

    fn note_draft(&self, t: &dyn Hooks, st: &mut DFlashSuffix, t0: Instant, flushed: usize) {
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(t) {
            SpecStats::record_draft_ms(draft_ms);
        }
        if flushed <= self.dims[0] {
            self.timing.observe_draft(&mut st.state.spec, draft_ms);
        }
    }
}

impl SoloDraft for DFlashCtx<'_> {
    type State = DFlashSuffix;

    fn prep_overlap(
        &mut self,
        t: &mut dyn Hooks,
        st: &DFlashSuffix,
        start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if self.draft_off || !self.overlap || self.tree.is_some() {
            return Ok(false);
        }
        let [_, _, _, d_ctx, drop, _] = self.dims;
        let Some(d_start) = start.checked_sub(drop) else {
            return Ok(false);
        };
        let cap = self.dr.overlap_rows();
        if st.state.taps.ctx_pos() != d_start
            || n_rows == 0
            || n_rows > cap
            || d_start + cap > d_ctx
            || !self.ensure_draft(t, d_start + cap)?
        {
            return Ok(false);
        }
        self.dr.prepare_ctx_pre(0, d_start, n_rows)
    }

    fn set_max_ctx(&mut self, max_ctx: usize) {
        self.dims[2] = self.dims[2].min(max_ctx);
        self.dims[5] = self.dims[5].min(max_ctx);
    }

    fn init_pool(&mut self, _t: &mut dyn Hooks, target_max_ctx: usize) -> Result<(), Error> {
        self.set_max_ctx(target_max_ctx);
        let pool = SoloPool::bind_drafter(self.dr);
        self.dims[3] = self.dims[3].min(pool.max_ctx);
        self.pool = Some(pool);
        Ok(())
    }

    fn set_managed_pool(&mut self, managed: bool) {
        self.dr.set_managed_pool(managed);
    }

    fn on_taps(&mut self, addr: u64) -> Result<(), Error> {
        self.dr.queue_ctx_pre(addr)
    }

    fn split_spec(
        &self,
        st: &DFlashSuffix,
        spec_n: usize,
        spec_acc: usize,
    ) -> ((usize, usize), (usize, usize)) {
        st.suffix.split_counts(spec_n, spec_acc)
    }

    fn kept(&mut self) -> Option<&mut SoloKept> {
        self.kept.as_deref_mut()
    }

    fn on_chunk(
        &mut self,
        t: &mut dyn Hooks,
        pos: usize,
        p: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        if self.draft_off {
            return Ok(());
        }
        let [block, tap_w, _, d_ctx, drop, _] = self.dims;
        let end = pos + len;
        let need = (p.len() - drop) + block;
        if end > drop && need <= d_ctx && self.ensure_draft(t, need)? {
            let skip = drop.saturating_sub(pos);
            let res = self.dr.ingest_prefill_taps(
                0,
                p[end],
                end - drop,
                pos + skip - drop,
                taps.as_in_from(skip, tap_w),
            );
            agree_target_prep(t, res)?;
        }
        Ok(())
    }

    fn init(&mut self, t: &mut dyn Hooks, mut at: Prefilled<'_>) -> Result<DFlashSuffix, Error> {
        agree_taps_runner(t, &mut at.taps, self.dims[1])?;
        let (pos, pol) = (at.pos, self.pol.take().expect("init runs once per request"));
        let skip = self.dims[4].saturating_sub(pos);
        Ok(DFlashSuffix::new(
            pos + skip - self.dims[4],
            skip,
            at.taps,
            pol,
            at.prompt,
            at.anchor,
            self.dr.stage_cap(),
        ))
    }

    fn draft(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (start, anchor, rem): (usize, u32, usize),
        gkey: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let [block, tap_w, max_ctx, d_ctx, drop, max_rows] = self.dims;
        let (d_start, w) = (start - drop, self.dr.draft_wants_beam(gkey.is_none()));
        let mut fits = !self.draft_off && start + block <= max_ctx && d_start + block <= d_ctx;
        if fits && !self.ensure_draft(t, d_start + block)? {
            fits = false;
        }
        let dr = &mut *self.dr;
        if rem == 0 {
            if d_start > st.state.taps.ctx_pos() && fits {
                let w0 = dr.draft_wants();
                let _ = Self::flush_once(t, dr, &mut st.state, tap_w, (anchor, d_start), w0)?;
            } else {
                agree_target_prep(t, dr.drain_overlap())?;
                if !fits {
                    st.state.taps.clear(dr.runner_mut());
                }
            }
            st.state.last_lp = None;
            st.state.skip.step(SkipEvent::Hold);
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(None);
        }
        let room = rem.saturating_sub(1).min(max_ctx.saturating_sub(start + 1));
        let slim = room
            .min(t.exact_tail_slack())
            .min(max_rows.saturating_sub(1));
        let byp = st.try_bypass(dr.runner_mut(), t.runner(), tap_w, fits, rem, slim);
        let bypassed = agree_target_prep(t, byp)?;
        dr.note_stage(st.state.taps.take_stats());
        if let Some(ref drafts) = bypassed {
            agree_target_prep(t, dr.drain_overlap())?;
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            warm_solo_ple(t, 0, start, anchor, drafts);
            return Ok(bypassed);
        }
        let Some(avail) = self.prepare_step(t, st, (fits, rem, room), (gkey.is_none(), true))?
        else {
            return Ok(None);
        };
        warm_solo_ple(t, 0, start, anchor, &[]);
        let dr = &mut *self.dr;
        let t0 = Instant::now();
        let (out, flushed) = if d_start == st.state.taps.ctx_pos() {
            (
                agree_target_prep(t, dr.run_cached_query(0, anchor, d_start, w))?,
                0,
            )
        } else {
            Self::flush_once(t, dr, &mut st.state, tap_w, (anchor, d_start), w)?
        };
        let read = dr.read_draft_coupled(&out, &[gkey]);
        let (mut drafts, mut lp) = agree_target_prep(t, read)?.pop().expect("one draft");
        if dr.beam_enabled() && gkey.is_none() {
            let top1 = agree_target_prep(t, dr.read_beam_top1(&out))?;
            let beam_need = d_start + block + 1;
            if beam_need <= self.dims[3] && self.ensure_draft(t, beam_need)? {
                let exp = self.dr.beam_expand(
                    None,
                    0,
                    d_start,
                    anchor,
                    &drafts,
                    lp.as_deref(),
                    &top1,
                    avail,
                );
                let tree = agree_target_prep(t, exp)?;
                (drafts, lp) = (tree.best_linear, tree.best_lps);
            }
        }
        self.note_draft(t, st, t0, flushed);
        let picked = st.finish_draft(drafts, lp, avail, slim);
        warm_solo_ple(t, 0, start, anchor, picked.as_deref().unwrap_or(&[]));
        if picked.is_none() {
            self.dr.ttt.clear_cached([0]);
            self.last_anchor = None;
        } else {
            self.last_anchor = Some(anchor);
        }
        Ok(picked)
    }

    fn draft_proposal(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (start, anchor, rem): (usize, u32, usize),
        gkey: Option<GumbelKey>,
    ) -> Result<DraftProposal, Error> {
        let Some(tcfg) = self.tree else {
            return Ok(match self.draft(t, st, (start, anchor, rem), gkey)? {
                Some(v) => DraftProposal::Linear(v),
                None => DraftProposal::None,
            });
        };
        if rem == 0 {
            let _ = self.draft(t, st, (start, anchor, 0), gkey)?;
            return Ok(DraftProposal::None);
        }
        let [block, tap_w, max_ctx, d_ctx, drop, max_rows] = self.dims;
        let (d_start, w) = (start - drop, self.dr.draft_wants_tree());
        let mut fits = !self.draft_off && start + block <= max_ctx && d_start + block <= d_ctx;
        if fits && !self.ensure_draft(t, d_start + block)? {
            fits = false;
        }
        let dr = &mut *self.dr;
        let room = rem.saturating_sub(1).min(max_ctx.saturating_sub(start + 1));
        let slim = room
            .min(t.exact_tail_slack())
            .min(max_rows.saturating_sub(1));
        let byp = st.try_bypass(dr.runner_mut(), t.runner(), tap_w, fits, rem, slim);
        let bypassed = agree_target_prep(t, byp)?;
        dr.note_stage(st.state.taps.take_stats());
        if let Some(v) = bypassed {
            agree_target_prep(t, dr.drain_overlap())?;
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(DraftProposal::Linear(v));
        }
        let budget = tcfg.budget.min(max_ctx.saturating_sub(start)).min(max_rows);
        let Some(avail) =
            self.prepare_step(t, st, (fits, rem, room), (gkey.is_none(), budget >= 2))?
        else {
            return Ok(DraftProposal::None);
        };
        let dr = &mut *self.dr;
        let t0 = Instant::now();
        let (out, flushed) = if d_start == st.state.taps.ctx_pos() {
            (
                agree_target_prep(t, dr.run_cached_query(0, anchor, d_start, w))?,
                0,
            )
        } else {
            Self::flush_once(t, dr, &mut st.state, tap_w, (anchor, d_start), w)?
        };
        let depth_n = avail.min(dr.draft_k()).min(tcfg.max_depth);
        let cfg = TreeConfig {
            budget,
            max_depth: depth_n,
            ..tcfg
        };
        let tree = if dr.has_lattice() {
            let lat = dr.read_draft_lattice(&out);
            let Some((k, cands, scores)) = agree_target_prep(t, lat)? else {
                dr.ttt.clear_cached([0]);
                self.last_anchor = None;
                return Ok(DraftProposal::None);
            };
            self.note_draft(t, st, t0, flushed);
            let steps: Vec<MarkovStep> = (0..depth_n)
                .map(|d| {
                    let c_row = &cands[d * k..(d + 1) * k];
                    let candidates = c_row.iter().map(|&id| (id, 0.0)).collect();
                    let transitions = (0..k)
                        .map(|p| scores[(d * k + p) * k..(d * k + p + 1) * k].to_vec())
                        .collect();
                    MarkovStep {
                        candidates,
                        is_logits: true,
                        conf: None,
                        transitions: Some(transitions),
                        backbone: None,
                    }
                })
                .collect();
            let draft_ms = st.state.spec.draft_ms(depth_n);
            let cost = |m| st.state.spec.verify_ms(m) + draft_ms;
            let cost_fn: Option<&dyn Fn(usize) -> f64> = cfg.cost_prune.then_some(&cost);
            build_markov_at(anchor, &steps, gkey, &cfg, cost_fn)
        } else {
            let raw = dr.read_draft_logits(&out);
            let Some((vocab, logits, conf, backbone)) = agree_target_prep(t, raw)? else {
                dr.ttt.clear_cached([0]);
                self.last_anchor = None;
                return Ok(DraftProposal::None);
            };
            let backbone_only = dr.has_markov();
            self.note_draft(t, st, t0, flushed);
            let draft = LogitsDraft {
                logits: &logits,
                vocab,
                conf: conf.as_deref(),
                backbone: backbone.as_deref(),
                d2t: self.dr.d2t_table(),
                backbone_only,
            };
            let draft_ms = st.state.spec.draft_ms(depth_n);
            let cost = |m| st.state.spec.verify_ms(m) + draft_ms;
            let cost_fn: Option<&dyn Fn(usize) -> f64> = cfg.cost_prune.then_some(&cost);
            build_logits_at(anchor, &draft, gkey, &cfg, cost_fn)
        };
        st.state.last_lp = None;
        st.suffix.reset_round();
        if tree.len() <= 1 {
            self.dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(DraftProposal::None);
        }
        self.last_anchor = Some(anchor);
        Ok(DraftProposal::Tree(tree))
    }

    fn advance(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (start, (sn, sa), commit, v_ms): (usize, (usize, usize), usize, f64),
        (post, mut taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        vl: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let dr = &mut *self.dr;
        let [block, tap_w, max_ctx, d_ctx, drop, _] = self.dims;
        agree_taps_runner(t, &mut taps, tap_w)?;
        let (anchor, df_k) = (self.last_anchor.take(), st.suffix.draft_k(sn));
        let slice = &post[..commit.min(post.len())];
        ttt_observe_solo(&mut dr.ttt, t, 0, anchor, slice, df_k, vl)?;
        let next = start + commit;
        let max_k = dr.max_draft_k(false).min(st.state.spec.max_k());
        let avail = max_k.min(max_ctx.saturating_sub(next + 1));
        let fits = !self.draft_off
            && next + block <= max_ctx
            && next.saturating_sub(drop) + block <= d_ctx;
        let block_taps = if dr.take_overlap_launched() {
            let d_end = next.saturating_sub(drop);
            dr.tap_rows += commit as u64;
            dr.max_tap_end = dr.max_tap_end.max(d_end);
            Err(d_end)
        } else {
            Ok(taps)
        };
        st.advance(
            t,
            dr.runner_mut(),
            &self.timing,
            (tap_w, avail, fits),
            (sn, sa, commit, v_ms),
            post,
            block_taps,
            stats,
        )?;
        dr.note_stage(st.state.taps.take_stats());
        Ok(())
    }
}

pub(crate) fn drop_all_stages(dr: &mut Drafter) {
    for slot in 0..dr.slots() as u32 {
        dr.drop_stage(slot);
    }
}

pub(crate) fn run_dflash_req(
    target: &mut dyn Hooks,
    drafter: &mut Drafter,
    policy: &mut SpecLen,
    req: SpecReq,
    (mut pol, overlap): (MtpPolicy, bool),
    mut kept: Option<&mut SoloKept>,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (lim, bad) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let mapped = drafter.agree_solo_cfg(target, lim, bad)?;
    crate::solo::check_solo_pair(target, drafter.tap_width(), None, None, false)?;
    pol.suffix = pol.suffix.when(!req.guided && req.request.min_tokens == 0);
    drop_all_stages(drafter);
    let _ = drafter.drain_overlap();
    drafter.ttt.reset_slot(0);
    if let Some(k) = kept.as_deref_mut()
        && k.admit(target, &req.request)? > 0
    {
        let _ = emit(Event::Kept(k.skip));
    }
    let mut ctx = DFlashCtx::new(target, drafter, policy, &req, (pol, overlap, mapped), kept);
    let res = run_solo(target, &mut ctx, req, emit);
    if let Some(k) = ctx.kept.take() {
        k.retire(target, res.is_ok());
    }
    let timing = ctx.timing;
    let _ = drafter.drain_overlap();
    drop_all_stages(drafter);
    drafter.ttt.reset_slot(0);
    let stats = res?;
    timing.finish(policy);
    Ok(stats)
}

/// Output of one tree-mask verification and KV compaction round.
pub(crate) struct TreeRound {
    pub(crate) posterior: Vec<u32>,
    pub(crate) spec_n: usize,
    pub(crate) spec_acc: usize,
    pub(crate) bonus: u32,
    pub(crate) step_lps: Vec<Option<TokenLogprob>>,
    pub(crate) taps: Option<TapsBuf>,
    pub(crate) verify_ms: f64,
}

/// Runs tree-mask verification, exact selection, and snapshot KV compaction.
pub(crate) fn verify_tree_round(
    target: &mut dyn Hooks,
    tree: &SpecTree,
    start: usize,
    sampling: bool,
    request: &Request,
    sampler: &mut Sampler,
    need_taps: bool,
) -> Result<TreeRound, Error> {
    let n = tree.len();
    let mut rows = Vec::with_capacity(n);
    span(&mut rows, 0, start, tree.tokens().iter().copied());
    let rope: Vec<u32> = tree
        .depths()
        .iter()
        .map(|&d| (start + usize::from(d)) as u32)
        .collect();
    let picks = vec![if sampling { Pick::Host } else { Pick::Top }; n];
    let t0 = Instant::now();
    let (vout, raw_taps) =
        target.step_tree_verify(&rows, &rope, &tree.meta_u32(start as u32), &picks)?;
    let (tv, step_lps) = if sampling {
        let VerifyOut::Logits(mut logits, vocab) = vout else {
            return Err(Error::Scores);
        };
        let sv = verify_sampled(tree, &mut logits, vocab, sampler, &[], 0, request.logprobs)
            .map_err(|_| Error::Rows)?;
        (sv.verify, sv.logprobs)
    } else {
        let VerifyOut::Ids(ids) = vout else {
            return Err(Error::Scores);
        };
        (
            verify_greedy(tree, &ids, 0).map_err(|_| Error::Rows)?,
            Vec::new(),
        )
    };
    tessera_speculate_core::follow::agree_tree_verify(
        target,
        tv.bonus,
        &tv.accepted_indices,
        &tv.accepted_tokens,
    )?;
    let moves = tree
        .compact_moves(&tv.accepted_indices, start)
        .map_err(|_| Error::Rows)?;
    // Gather accepted taps before commit or compact_kv replans device slots.
    let taps = if need_taps {
        let tap_w = target.tap_width().ok_or(Error::Taps)?;
        let sel = raw_taps.select_rows(target.runner(), &tv.accepted_indices, tap_w);
        Some(tessera_speculate_core::follow::sync_adopt(target, sel)?)
    } else {
        None
    };
    let mut keep = vec![false; n];
    for &idx in &tv.accepted_indices {
        keep[idx] = true;
    }
    target.commit_rows(&keep)?;
    if !moves.is_empty() {
        let src: Vec<u32> = moves.iter().map(|&(s, _)| s as u32).collect();
        let dst: Vec<u32> = moves.iter().map(|&(_, d)| d as u32).collect();
        target.compact_kv(&vec![0u32; moves.len()], &src, &dst)?;
    }
    let (spec_n, spec_acc, bonus) = (tree.max_depth(), tv.accepted_tokens.len(), tv.bonus);
    let posterior = tv.accepted_tokens.into_iter().chain([bonus]).collect();
    Ok(TreeRound {
        posterior,
        spec_n,
        spec_acc,
        bonus,
        step_lps,
        taps,
        verify_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
