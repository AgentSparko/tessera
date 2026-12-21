//! Thin `Drafter` runtime glue for two-pass cached-KV beam expansion.

use crate::launch::agree_draft_prep;
use crate::speculate::{DraftOut, Drafter, VARY};
use tessera_engine_hooks::gumbel::{GumbelKey, conf_lps};
use tessera_engine_hooks::{Error, Hooks, context_bucket};
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_kv::PageCopy;
use tessera_lower::{Slot, Wants};
use tessera_speculate_core::dflash_beam::{
    BatchGeom, BeamFork, BeamTree, build_tree, cached_sizes, decode_draft, decode_forks,
    encode_draft, encode_forks, pack_cached_inputs, plan_batch_pages, plan_pass2,
};

fn floats(r: &mut dyn tessera_run::Run, s: Slot) -> Result<Vec<f32>, Error> {
    Ok(r.read(s)?
        .floats()
        .map_err(tessera_run::Error::from)?
        .to_vec())
}

fn exchange_beam(
    c: &mut dyn tessera_engine_comm::Transport,
    msg: &[u8],
) -> Result<Vec<Vec<u8>>, Error> {
    match c.exchange(msg) {
        Ok(vs) => Ok(vs),
        Err(e @ tessera_engine_comm::Error::Fit(_)) => {
            let _ = c.exchange(&[]);
            Err(tessera_run::Error::from(e).into())
        }
        Err(e) => Err(tessera_run::Error::from(e).into()),
    }
}

impl Drafter {
    /// Whether two-pass cached-KV beam-tree drafting is active.
    pub fn beam_enabled(&self) -> bool {
        self.beam.enabled()
    }

    /// Whether this drafter graph includes an Entry-1 cached-KV pass.
    pub fn has_cached(&self) -> bool {
        self.beam.has_cached
    }

    /// Entry-1 output wants matching `draft_wants_for`.
    pub fn cached_wants_for(&self, any_gumbel: bool, any_greedy: bool) -> Wants {
        let g = &self.core.graph;
        if self.selector_k.is_some() {
            Wants::roles(g, 1, &[Role::Candidates, Role::Taps])
        } else if any_gumbel && self.has_logits {
            let mut roles = Vec::with_capacity(3);
            if any_greedy || self.has_markov {
                roles.push(Role::Tokens);
            }
            if self.has_conf {
                roles.push(Role::Taps);
            }
            roles.push(Role::Logits);
            Wants::roles(g, 1, &roles)
        } else if self.has_conf {
            Wants::roles(g, 1, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(g, 1, Role::Tokens)
        }
    }

    /// Warms Entry-1 cached-KV plans for batched multi-block chaining.
    pub fn warm_chain(&mut self, max_picks: usize, with_refill: bool) -> Result<(), Error> {
        if !self.beam.has_cached {
            return Ok(());
        }
        let wants = self.cached_wants_for(false, true);
        let cap = max_picks.min(self.core.slots).max(1);
        let ctx = context_bucket(self.block * 4, self.core.context);
        let mut picks_list = Vec::new();
        let mut p = 1usize;
        while p < cap {
            picks_list.push(p);
            p = p.saturating_mul(2);
        }
        picks_list.push(cap);
        for picks in picks_list {
            let s = cached_sizes(self.core.slots, ctx, picks);
            let c = &mut self.core;
            let (plan, _) = c.plans.wanting(&c.graph, 1, wants, &s, &VARY, &c.device)?;
            c.runner.replan(plan)?;
            if with_refill {
                let (rp, _) = c
                    .plans
                    .wanting(&c.graph, 1, Wants::NONE, &s, &VARY, &c.device)?;
                c.runner.replan(rp)?;
            }
        }
        Ok(())
    }

    /// Synchronizes rank 0's chained-slot selection flags across TP ranks.
    pub fn agree_chain_flags(&mut self, flags: &[u8]) -> Result<Vec<u8>, Error> {
        let Some(c) = self.comm.as_mut() else {
            return Ok(flags.to_vec());
        };
        let msg = if c.rank() == 0 { flags } else { &[] };
        let vs = c.exchange(msg).map_err(tessera_run::Error::from)?;
        let got = vs.first().ok_or(Error::Rows)?;
        if got.len() != flags.len() {
            return Err(Error::Rows);
        }
        Ok(got.clone())
    }

    /// Runs Entry 1 (cached-KV) over `(slot, start, seed)` blocks.
    pub fn run_cached_blocks(
        &mut self,
        blocks: &[(u32, usize, &[u32])],
        wants: Wants,
        gumbels: &[Option<GumbelKey>],
    ) -> Result<Vec<DraftOut>, Error> {
        if blocks.is_empty() || blocks.len() > self.core.slots || !self.beam.has_cached {
            return Err(Error::Rows);
        }
        self.drain_overlap()?;
        let (picks, block, total) = (blocks.len(), self.block, blocks.len() * self.block);
        let (mut toks, mut pos, mut slots, mut attend) = (
            Vec::with_capacity(total),
            Vec::with_capacity(total),
            Vec::with_capacity(total),
            Vec::with_capacity(total),
        );
        let mut max_end = 0usize;
        for &(slot, start, seed) in blocks {
            if slot as usize >= self.core.slots || start + block > self.core.context {
                return Err(Error::RowPlace);
            }
            max_end = max_end.max(start + block);
            let keep = seed.len().min(block);
            toks.extend_from_slice(&seed[..keep]);
            toks.extend(std::iter::repeat_n(self.mask_token, block - keep));
            let end_p = (start + block - 1) as u32;
            for p in start..start + block {
                let pu = p as u32;
                pos.push(pu);
                slots.push(slot);
                attend.push(if self.causal { pu } else { end_p });
            }
        }
        let ple = self.ple.fill(self.comm.as_mut(), &toks, total)?;
        let anchors = self.d2t.anchors(toks.chunks_exact(block).map(|c| c[0]))?;
        let t = |v| Some(Tensor::u32(vec![total], v));
        let mut feeds = Vec::with_capacity(8);
        feeds.extend([
            t(toks),
            t(pos.clone()),
            t(slots.clone()),
            Some(self.attend_bound_tensor(attend)),
            t(pos),
            t(slots),
        ]);
        let zeros = (gumbels.len() != picks).then(|| vec![None; picks]);
        let keys = zeros.as_deref().unwrap_or(gumbels);
        self.push_tail_feeds(&mut feeds, ple, anchors, (1, wants), keys);
        let ctx = context_bucket(max_end, self.core.context);
        let sizes = cached_sizes(self.core.slots, ctx, picks);
        let out = self
            .core
            .exec_entry_with(None, 1, &feeds, &[], &sizes, wants, true)?;
        self.last_entry = 1;
        self.last_wants = wants;
        if wants == Wants::NONE {
            return Ok(Vec::new());
        }
        self.read_draft_coupled(&out, gumbels)
    }

    /// `(pass2_launches, batched_multi_fork_launches, chain_extensions)`.
    pub fn beam_stats(&self) -> (u64, u64, u64) {
        self.beam.stats()
    }

    pub(crate) fn beam_mode_tag(&self) -> [u8; 8] {
        let cap = self.core.lanes.as_ref().map_or(0u8, |l| {
            let ok = !l.shared() && !l.tiered() && l.pages() >= l.tier_limit();
            if ok { l.page.min(255) as u8 } else { 0 }
        });
        self.beam.mode_tag(cap)
    }

    pub(crate) fn cached_wants(&self) -> Wants {
        let g = &self.core.graph;
        Wants::roles(
            g,
            1,
            if self.has_conf {
                &[Role::Tokens, Role::Taps]
            } else {
                &[Role::Tokens]
            },
        )
    }

    pub(crate) fn push_cached_warm_items(&self, items: &mut Vec<crate::warm::WarmItem>) {
        if !self.beam_enabled() {
            return;
        }
        let wants = self.cached_wants();
        let max_p = self.beam.cfg.width.min(self.core.slots).max(1);
        for ctx in crate::warm::warm_contexts(self.block * 2, self.core.context, true) {
            for picks in 1..=max_p {
                items.push((1, wants, cached_sizes(self.core.slots, ctx, picks).to_vec()));
            }
        }
    }

    pub(crate) fn slot_in(
        &self,
        entry: usize,
        wants: Wants,
        outputs: &[Slot],
        pick: impl Fn(usize, Role) -> bool,
    ) -> Option<Slot> {
        let outs = &self.core.graph.entries.get(entry)?.outputs;
        let active = outs.iter().enumerate().filter(|&(i, _)| wants.has(i));
        active
            .zip(outputs)
            .find(|((i, o), _)| pick(*i, o.role))
            .map(|(_, &s)| s)
    }

    pub fn read_beam_top1(&mut self, outputs: &[Slot]) -> Result<Vec<(u32, f32)>, Error> {
        let Some(out) = self.beam.out else {
            return Ok(Vec::new());
        };
        let at = |idx| self.slot_in(0, self.last_wants, outputs, |i, _| i == idx);
        let (Some(id_s), Some(val_s)) = (at(out.ids_out), at(out.vals_out)) else {
            return Ok(Vec::new());
        };
        let (mut ids, vals) = (
            self.core.runner.ids(id_s)?,
            floats(&mut *self.core.runner, val_s)?,
        );
        self.d2t.remap(&mut ids)?;
        Ok(out.parse_top1(&ids, &vals))
    }

    fn exec_batched(
        &mut self,
        target: &mut Option<&mut dyn Hooks>,
        base_slot: u32,
        base_start: usize,
        forks: &[BeamFork],
    ) -> Result<Option<Vec<DraftOut>>, Error> {
        let bp = self.core.lanes.as_ref().and_then(|l| {
            let pool = (l.tier_limit(), l.page, l.shared() || l.tiered(), l.pages());
            plan_batch_pages(
                BatchGeom::from_pool((base_slot, self.core.slots, base_start, self.block), pool),
                forks,
            )
        });
        let (mut ok, page) = (bp.is_some(), self.core.lanes.as_ref().map_or(0, |l| l.page));
        if let Some(bp) = &bp
            && !bp.copies.is_empty()
        {
            let cs: Vec<_> = bp
                .copies
                .iter()
                .map(|&(from, to, rows)| PageCopy { from, to, rows })
                .collect();
            ok = match self.core.runner.copy_kept_pages(page, &cs, None) {
                Ok(v) => v,
                Err(_) if self.comm.is_some() => false,
                Err(e) => return Err(e.into()),
            };
        }
        if let Some(c) = self.comm.as_mut() {
            let vs = c
                .exchange(&[u8::from(ok)])
                .map_err(tessera_run::Error::from)?;
            ok = vs.iter().all(|v| v == &[1]);
        }
        if !ok {
            return Ok(None);
        }
        let bp = bp.expect("agreed");
        let l = self.core.lanes.as_mut().expect("lanes");
        bp.slot_pages.iter().for_each(|(s, ps)| l.set(*s, ps));
        let slots: Vec<u32> = (0..forks.len() as u32).collect();
        let res = self.exec_cached(target, &slots, base_start, forks);
        let l = self.core.lanes.as_mut().expect("lanes");
        bp.restore.iter().for_each(|(s, ps)| l.set(*s, ps));
        res.map(Some)
    }

    fn exec_cached(
        &mut self,
        target: &mut Option<&mut dyn Hooks>,
        slots: &[u32],
        base_start: usize,
        forks: &[BeamFork],
    ) -> Result<Vec<DraftOut>, Error> {
        let dims = (
            self.block,
            self.mask_token,
            self.core.slots,
            self.core.effective_ctx(),
        );
        let (picks, wants, n) = (forks.len(), self.cached_wants(), self.draft_k);
        let prep = (|| -> Result<_, Error> {
            let inp = pack_cached_inputs(slots, base_start, forks, dims).ok_or(Error::RowPlace)?;
            let total = inp.toks.len();
            let ple = self.ple.fill(self.comm.as_mut(), &inp.toks, total)?;
            let anchors = self
                .d2t
                .anchors(inp.toks.chunks_exact(self.block).map(|c| c[0]))?;
            let t = |v| Some(Tensor::u32(vec![total], v));
            let (p, s) = (inp.pos, inp.slots);
            let mut feeds = Vec::with_capacity(9);
            feeds.extend([
                t(inp.toks),
                t(p.clone()),
                t(s.clone()),
                Some(self.attend_bound_tensor(p.clone())),
                t(p),
                t(s),
            ]);
            if let Some(pl) = ple {
                feeds.push(Some(pl));
            }
            if let Some(a) = anchors {
                feeds.push(Some(a));
            }
            if self.gumbel_port {
                feeds.push(Some(Tensor::u32(vec![picks, 8], vec![0u32; picks * 8])));
            }
            let sizes = cached_sizes(dims.2, context_bucket(inp.max_end, dims.3), picks);
            Ok((feeds, sizes))
        })();
        let (feeds, sizes) = agree_draft_prep(target, &mut *self.core.runner, prep)?;
        let out = if let Some(t) = target.as_deref_mut().filter(|t| t.rank().is_some()) {
            let mut sync = |c| t.sync_min(c);
            self.core
                .exec_entry_with(Some(&mut sync), 1, &feeds, &[], &sizes, wants, true)?
        } else {
            self.core
                .exec_entry_with(None, 1, &feeds, &[], &sizes, wants, true)?
        };
        self.beam.note_launch(picks);
        let read_res = (|| -> Result<_, Error> {
            let role = |r| self.slot_in(1, wants, &out, |_, o| o == r);
            let mut ids = self
                .core
                .runner
                .ids(role(Role::Tokens).ok_or(Error::Rows)?)?;
            self.d2t.remap(&mut ids)?;
            let probs = role(Role::Taps)
                .map(|s| floats(&mut *self.core.runner, s))
                .transpose()?;
            let want = picks.checked_mul(n).ok_or(Error::Rows)?;
            if ids.len() < want || probs.as_ref().is_some_and(|p| p.len() < want) {
                return Err(Error::Rows);
            }
            Ok((ids, probs))
        })();
        let (ids, probs) = agree_draft_prep(target, &mut *self.core.runner, read_res)?;
        Ok((0..picks)
            .map(|i| {
                (
                    ids[i * n..(i + 1) * n].to_vec(),
                    conf_lps(probs.as_deref(), i, n),
                )
            })
            .collect())
    }

    /// Runs Pass-2 cached-KV expansion and builds the causal `BeamTree`.
    #[allow(clippy::too_many_arguments)]
    pub fn beam_expand(
        &mut self,
        mut target: Option<&mut dyn Hooks>,
        slot: u32,
        d_start: usize,
        anchor: u32,
        p1_ids: &[u32],
        p1_lps: Option<&[f32]>,
        p1_top1: &[(u32, f32)],
        avail: usize,
    ) -> Result<BeamTree, Error> {
        let mut plan = plan_pass2(self.beam.cfg, p1_ids, p1_lps, p1_top1, self.draft_k, avail);
        let cap = self.core.beam_ctx();
        plan.forks
            .retain(|f| d_start + f.pos_offset + self.block <= cap);
        if self.beam_enabled()
            && let Some(c) = self.comm.as_deref_mut()
        {
            let msg = if c.rank() == 0 {
                encode_forks(&plan.forks)
            } else {
                Vec::new()
            };
            let vs = exchange_beam(c, &msg)?;
            plan.forks = vs
                .first()
                .and_then(|b| decode_forks(b))
                .ok_or(Error::Rows)?;
        }
        if plan.forks.is_empty() || !self.beam_enabled() {
            return Ok(build_tree(anchor, p1_ids, p1_lps, &plan, &[], avail));
        }
        let p2_out = match self.exec_batched(&mut target, slot, d_start, &plan.forks)? {
            Some(out) => out,
            None => {
                let mut out = Vec::with_capacity(plan.forks.len());
                for f in &plan.forks {
                    out.push(
                        self.exec_cached(&mut target, &[slot], d_start, std::slice::from_ref(f))?
                            .pop()
                            .expect("one"),
                    );
                }
                out
            }
        };
        let mut tree = build_tree(anchor, p1_ids, p1_lps, &plan, &p2_out, avail);
        if let Some(c) = self.comm.as_deref_mut() {
            let msg = if c.rank() == 0 {
                encode_draft(&tree.best_linear, tree.best_lps.as_deref())
            } else {
                Vec::new()
            };
            let vs = exchange_beam(c, &msg)?;
            (tree.best_linear, tree.best_lps) = vs
                .first()
                .and_then(|b| decode_draft(b))
                .ok_or(Error::Rows)?;
        }
        if tree.best_linear.len() > self.draft_k {
            self.beam.note_chain();
        }
        Ok(tree)
    }
}
