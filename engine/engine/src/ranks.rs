//! An engine as one rank of several.

use crate::kept::Kept;
use crate::{Asks, Engine, Error, Head, Hooks, Place, Row, VisualPrompt};
use tessera_engine_comm::{Backed, HostPool, Transport};
use tessera_engine_hooks as hooks;
use tessera_graph::{Bf16, DType, DimName, Graph, Op, PathSeg, Size, Stage};
use tessera_kv::{DiskKv, DiskMsg, KvConfig, StoreStats, decode_msg};
use tessera_lower::{Recipe, Settings, Wants};
use tessera_run::{Profile, Ranks, Run};

use tessera_engine_forward::variants;

use crate::kv_pool::{decode_visual, encode_visual};
pub use variants::ParkedProfile;
pub(crate) use variants::{
    Buckets, ProfileCarry, ProfileMode, Variant, bucket_ranks, build_owned, build_split,
    graph_row_cap, has_owned_causal, order_free, pick_graph, pool_aligned, row_bucket_capped,
    zigzag_order, zigzag_pool_ratio,
};
use variants::{decode_profile_mode, encode_periodic_on, merge_ranks, single_rank};

impl Engine {
    /// Opens the rank `sums` names. Launches cross on `control`.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        at: (&Recipe, &Settings),
        place: Place,
        sums: T,
        control: Box<dyn Transport>,
    ) -> Result<Self, Error> {
        Self::open_ranked_with(graph, context, at, place, sums, control, None)
    }

    /// As `open_ranked`, with each rank bounding its own KV heads.
    pub fn open_ranked_bounded<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        at: (&Recipe, &Settings),
        place: Place,
        sums: T,
        control: Box<dyn Transport>,
        bounded: crate::BoundedKvConfig,
    ) -> Result<Self, Error> {
        Self::open_ranked_with(graph, context, at, place, sums, control, Some(bounded))
    }

    fn open_ranked_with<T: Transport + 'static>(
        mut graph: Graph,
        context: usize,
        (recipe, settings): (&Recipe, &Settings),
        mut place: Place,
        sums: T,
        control: Box<dyn Transport>,
        bounded: Option<crate::BoundedKvConfig>,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref(), &recipe.pins);
        let plan = crate::bounded::rewrite(&mut graph, bounded.as_ref())?;
        let run = |plan| hooks::open_rank(plan, settings, sums, grid);
        let mut engine =
            Self::placed_with(graph, context, recipe, settings, Some(&place), plan, run)?;
        engine.control = Some(control);
        engine.check_bounded_layout()?;
        Ok(engine)
    }

    /// Waits for every rank to finish loading.
    pub fn ready(&mut self) -> Result<(), Error> {
        crate::trim_heap();
        self.check_control()?;
        if let Some(control) = self.control.as_mut() {
            let fp = guard_fingerprint(&self.graph);
            let parts = control.exchange(&fp).map_err(tessera_run::Error::from)?;
            if parts.iter().any(|p| p.as_slice() != fp) {
                return Err(tessera_run::Error::fatal(
                    "router guard configuration differs across ranks",
                    tessera_run::Error::Inconsistent,
                )
                .into());
            }
        }
        if self.owned_sync.is_some() {
            return self.sync_owned_attn();
        }
        Ok(())
    }

    /// Runs rank 0's launches until it dismisses the ranks.
    pub fn follow(&mut self) -> Result<(), Error> {
        self.heed().map(drop)
    }

    /// As `follow`. Gives back the ask of a tune.
    pub fn heed(&mut self) -> Result<Option<Vec<u8>>, Error> {
        if self.control.is_none() {
            return Ok(None);
        }
        loop {
            let held = self.held.take();
            let told = match self.heard(&held.map_or(Vec::new(), |(_, p)| p.to_bytes()))? {
                Heard::Launch(told) => told,
                Heard::Tune(ask) => return Ok(Some(ask)),
            };
            if let Some(d) = decode_msg(&told) {
                let _ = self.disk_exec(d, false)?;
                continue;
            }
            if told.is_empty() {
                return Ok(None);
            }
            let prep = (|| -> Result<_, Error> {
                self.require_synced()?;
                let t = hooks::decode_launch(&told).ok_or(Error::Wire)?;
                self.check_launch(&t.rows, &t.picks, &t.head)?;
                self.check_state_ops(&t.state_ops)?;
                if let (Some(lanes), false) = (&mut self.lanes, t.patches.is_empty()) {
                    lanes.apply(&t.patches);
                }
                if !t.copies.is_empty() {
                    self.ensure_kept_plan()?;
                    for &(page, copy, sparse) in &t.copies {
                        if !self.runner.copy_kept_pages(page, &[copy], sparse)? {
                            return Err(Error::RowPlace);
                        }
                    }
                }
                self.replay_state_ops(&t.state_ops)?;
                self.follow_bounded(&t.rows)?;
                Ok(t)
            })();
            let t = match prep {
                Ok(t) => t,
                Err(e) => {
                    if let Some(b) = &mut self.bounded {
                        b.active_frame_pos.clear();
                    }
                    return self.agree_prep(Err(e));
                }
            };
            if let Err(e) = self.run(&t.rows, &t.picks, t.head, t.wants) {
                if let Some(b) = &mut self.bounded {
                    b.active_frame_pos.clear();
                }
                return Err(e);
            }
            self.commit_bounded(&t.rows);
            self.report();
        }
    }

    /// Ends each other rank's `follow`.
    pub fn dismiss(&mut self) -> Result<(), Error> {
        self.flush_state_ops()?;
        self.told(&[]).map(|_| ())
    }

    /// Rank 0 hands `ask` to each other rank's `heed`.
    pub fn tune_ranks(&mut self, ask: &[u8]) -> Result<(), Error> {
        if !self.is_lead() {
            return Ok(());
        }
        self.flush_state_ops()?;
        let mut tagged = TUNE.to_le_bytes().to_vec();
        tagged.extend_from_slice(ask);
        self.round(&tagged).map(drop)
    }

    /// Replays queued state ops before a control transition.
    fn flush_state_ops(&mut self) -> Result<(), Error> {
        if !self.is_lead() {
            return Ok(());
        }
        let ops = self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if !ops.is_empty() {
            self.round(&hooks::encode_state_frame(STATE_OPS, ops))?;
            self.pending_state_ops = Some(Vec::new());
        }
        Ok(())
    }

    /// Checks rows, entry, picks, and head before launching.
    pub(crate) fn check_launch(&self, r: &[Row], p: &[u32], h: &Head) -> Result<(), Error> {
        self.check_rows(r)?;
        self.entry(h)?;
        hooks::check_launch_head(r.len(), p, h, self.words, self.edit_cap)
    }

    /// Every rank's verdict on a tune. The first refusal wins.
    pub fn agree(&mut self, mine: Result<(), String>) -> Result<Result<(), String>, Error> {
        self.check_control()?;
        let Some(control) = self.control.as_mut() else {
            return Ok(mine);
        };
        let rank = control.rank();
        let said = mine.err().map(|e| format!("rank {rank}: {e}"));
        let said = said.map_or_else(Vec::new, String::into_bytes);
        let parts = control.exchange(&said).map_err(tessera_run::Error::from)?;
        Ok(match parts.into_iter().find(|p| !p.is_empty()) {
            Some(refused) => Err(String::from_utf8_lossy(&refused).into_owned()),
            None => Ok(()),
        })
    }

    /// Hands `mine` to every rank. Gives each rank's bytes.
    pub fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        self.check_control()?;
        let Some(control) = self.control.as_mut() else {
            return Ok(vec![mine.to_vec()]);
        };
        Ok(control.exchange(mine).map_err(tessera_run::Error::from)?)
    }

    /// Whether every rank reports ok.
    pub(crate) fn all_ok(&mut self, ok: bool) -> Result<bool, Error> {
        let parts = self.exchange(&[u8::from(ok)])?;
        Ok(parts.iter().all(|p| p.first().copied() == Some(1)))
    }

    /// Sets the minimum row count for split-batch overlap.
    pub fn set_split_rows(&mut self, rows: usize) {
        if let Some((_, min)) = &mut self.split {
            *min = rows;
        }
        if let Some((_, min)) = &mut self.split_owned {
            *min = rows;
        }
    }

    /// Sets the minimum row count for row ownership across ranks.
    pub fn set_own_rows(&mut self, rows: usize) {
        if let Some((_, min)) = &mut self.owned {
            *min = rows;
        }
    }

    /// Sets or clears visual embeddings for `slot` across ranks.
    pub fn set_slot_visual(&mut self, slot: u32, mut visual: Option<VisualPrompt>) {
        if visual.is_none() && !self.has_slot_visual(slot) {
            return;
        }
        if self.is_lead() {
            if let Some(vis) = &mut visual {
                for x in &mut vis.embeddings {
                    *x = f32::from(Bf16::from(*x));
                }
            }
            if self.round(&encode_visual(slot, visual.as_ref())).is_err() {
                return;
            }
        }
        self.set_slot_visual_local(slot, visual);
    }

    /// Rank 0's launch bytes of one round. None without ranks.
    pub(crate) fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        let Some(control) = &self.control else {
            return Ok(None);
        };
        // Other ranks act on profile tags here. Empty bytes dismiss.
        if control.rank() == 0 {
            let mut tagged = Vec::with_capacity(mine.len() + 4);
            if !mine.is_empty() {
                tagged.extend_from_slice(&LAUNCH.to_le_bytes());
                tagged.extend_from_slice(mine);
            }
            return self.round(&tagged).map(Some);
        }
        match self.heard(mine)? {
            Heard::Launch(told) => Ok(Some(told)),
            // Tunes go through `heed`.
            Heard::Tune(_) => Err(Error::Wire),
        }
    }

    /// Rounds until rank 0 sends a launch or a tune.
    fn heard(&mut self, mine: &[u8]) -> Result<Heard, Error> {
        let mut mine = mine.to_vec();
        loop {
            let told = self.round(&mine)?;
            if told.is_empty() {
                return Ok(Heard::Launch(told));
            }
            let (tag, rest) = told.split_first_chunk::<4>().ok_or(Error::Wire)?;
            match u32::from_le_bytes(*tag) {
                LAUNCH if !rest.is_empty() => return Ok(Heard::Launch(rest.to_vec())),
                TUNE => return Ok(Heard::Tune(rest.to_vec())),
                SET_VISUAL => {
                    if let Some((slot, vis)) = decode_visual(rest) {
                        self.set_slot_visual_local(slot, vis);
                    }
                }
                BOUNDED_OPS => self.apply_bounded(rest)?,
                RESIZE_KV => self.apply_kv_resize(rest)?,
                KV_MOVES => self.apply_kv_moves(rest)?,
                STATE_OPS => {
                    self.replay_state_ops(&hooks::decode_state_frame(rest).ok_or(Error::Wire)?)?
                }
                tag @ (PROFILE_ON | PROFILE_OFF) => self.profile_ranked(tag == PROFILE_ON, rest),
                _ => return Err(Error::Wire),
            }
            mine = self
                .held
                .take()
                .map_or_else(Vec::new, |(_, p)| p.to_bytes());
        }
    }

    /// One exchange. Rank 0 prints its held profile.
    pub(crate) fn round(&mut self, mine: &[u8]) -> Result<Vec<u8>, Error> {
        self.check_control()?;
        self.sync_owned_attn()?;
        let Some(control) = &mut self.control else {
            return Ok(Vec::new());
        };
        let mut parts = crate::owned::exchange_or_abort(&mut **control, mine)
            .inspect_err(|_| self.control_broken = true)?;
        if control.rank() == 0 {
            self.gather(parts[1..].iter().map(|p| Profile::from_bytes(p)));
        }
        Ok(parts.swap_remove(0))
    }

    /// Prints rank 0's held profile with the other ranks'.
    pub(crate) fn gather(&mut self, others: impl Iterator<Item = Option<Profile>>) {
        let Some((launches, own)) = self.held.take() else {
            return;
        };
        let profiles = std::iter::once(Some(own)).chain(others).collect();
        let now = Ranks { launches, profiles };
        let carry = if self.asks.is_some() {
            &mut self.carry.dynamic
        } else {
            &mut self.carry.periodic
        };
        let ranks = merge_ranks(carry.take(), Some(now)).expect("some");
        if self.carry.carrying {
            *carry = Some(ranks);
            return;
        }
        match &mut self.profiled {
            Some(sink) => sink(ranks.clone()),
            None => eprintln!("profile of {} launches:\n{ranks}", ranks.launches),
        }
        self.ranks = Some(ranks);
    }

    /// Profiles while `asks` hold, and hands each profile to `sink`.
    pub fn profile_into(&mut self, asks: Asks, sink: Box<dyn FnMut(Ranks) + Send>) {
        self.asks = Some(asks);
        self.profiled = Some(sink);
        self.held = None;
        self.carry.periodic = None;
        self.carry.sync_periodic = false;
    }

    /// Seconds per kernel and phase since the last take.
    pub fn take_profile(&mut self) -> Option<Profile> {
        self.runner.take_profile()
    }

    /// Gives finished ranks to the sink, else prints them.
    fn hand_ranks(&mut self, ranks: Ranks) {
        variants::emit_ranks(&mut self.profiled, self.control.is_none(), &ranks);
        if self.control.is_some() {
            self.ranks = Some(ranks);
        }
    }

    /// Hands on the profile once every so many launches.
    pub(crate) fn report(&mut self) {
        let Some(mode) = &mut self.profile else {
            return;
        };
        let launches = match mode {
            ProfileMode::Dynamic(launches) => {
                *launches += 1;
                return;
            }
            ProfileMode::Periodic { every, done, since } => {
                *done += 1;
                *since += 1;
                if *done < *every || self.asks.is_some() {
                    return;
                }
                *done = 0;
                std::mem::take(since)
            }
        };
        let Some(profile) = self.take_profile() else {
            return;
        };
        match self.control {
            Some(_) => self.held = Some((launches, profile)),
            None => {
                let now = Some(single_rank(launches, profile));
                if let Some(ranks) = merge_ranks(self.carry.periodic.take(), now) {
                    self.hand_ranks(ranks);
                }
            }
        }
    }

    /// Starts or stops profiling. Stopping holds the profile.
    fn profile_ranked(&mut self, on: bool, payload: &[u8]) {
        let next = decode_profile_mode(payload);
        if (on && ProfileMode::same_on(self.profile, next)) || (!on && self.profile.is_none()) {
            return;
        }
        let keep = self
            .profile
            .take()
            .filter(|_| !on)
            .and_then(|m| m.keep_on_stop(self.asks.is_some()));
        if let Some(launches) = keep {
            self.held = self.take_profile().map(|p| (launches, p));
        } else {
            self.held = None;
            let _ = self.take_profile();
        }
        self.runner.profiling(on);
        self.profile = on.then_some(next);
    }

    fn switch_profile(&mut self, on: bool) -> Result<(), Error> {
        let tag = if on { PROFILE_ON } else { PROFILE_OFF }.to_le_bytes();
        let pending = if !on && self.asks.is_none() {
            self.held.take()
        } else {
            None
        };
        self.profile_ranked(on, &[]);
        if self.control.is_none() {
            if !on {
                let now = self.held.take().map(|(l, p)| single_rank(l, p));
                let carry = if self.asks.is_some() {
                    &mut self.carry.dynamic
                } else {
                    &mut self.carry.periodic
                };
                if let Some(ranks) = merge_ranks(carry.take(), now) {
                    if self.carry.carrying {
                        *carry = Some(ranks);
                    } else {
                        self.hand_ranks(ranks);
                    }
                }
            }
            return Ok(());
        }
        // Other ranks send their profiles one round after the tag.
        let held = self.held.take();
        self.held = pending;
        let carrying = self.carry.carrying;
        if self.held.is_some() {
            self.carry.carrying = false;
        }
        let r1 = self.round(&tag);
        self.carry.carrying = carrying;
        r1?;
        if !on {
            self.held = held;
            self.round(&tag)?;
            if !self.carry.carrying
                && self.asks.is_some()
                && let Some(ranks) = self.carry.dynamic.take()
            {
                self.hand_ranks(ranks);
            }
        }
        Ok(())
    }

    /// Profiles while requests ask. Stopping prints the profile.
    pub fn settle(&mut self) -> Result<(), Error> {
        let Some(asks) = &self.asks else {
            return Ok(());
        };
        let (on, epoch) = asks.state();
        let lead = self.control.as_ref().is_none_or(|c| c.rank() == 0);
        if !lead {
            return Ok(());
        }
        if !on && self.profile.is_none() {
            if let Some(ranks) = self.carry.dynamic.take() {
                self.hand_ranks(ranks);
            }
            return Ok(());
        }
        let dynamic = matches!(self.profile, Some(ProfileMode::Dynamic(_)));
        if on && dynamic {
            if self.carry.epoch == epoch {
                return Ok(());
            }
            self.switch_profile(false)?;
        }
        if on {
            if self.carry.epoch != epoch
                && let Some(ranks) = self.carry.dynamic.take()
            {
                self.hand_ranks(ranks);
            }
            self.carry.epoch = epoch;
        }
        self.switch_profile(on)
    }

    /// Saves or flushes active profile data before eviction or reload.
    pub fn park_profile(&mut self) -> Result<Option<ParkedProfile>, Error> {
        let lead = self.control.as_ref().is_none_or(|c| c.rank() == 0);
        let (wanted, epoch) = self.asks.as_ref().map_or((false, 0), Asks::state);
        let save_periodic = match (self.asks.is_none(), self.profile) {
            (true, Some(ProfileMode::Periodic { every, .. })) => Some(every),
            _ => None,
        };
        let was_periodic = matches!(self.profile, Some(ProfileMode::Periodic { .. }));
        let ended = self.asks.is_some() && (!wanted || self.carry.epoch != epoch);
        self.carry.sync_periodic = false;
        if lead && self.profile.is_some() {
            self.carry.carrying = !ended || was_periodic;
            let res = self.switch_profile(false);
            self.carry.carrying = false;
            res?;
        }
        if lead
            && ended
            && let Some(ranks) = self.carry.dynamic.take()
        {
            self.hand_ranks(ranks);
        }
        let periodic = save_periodic.map(|every| (every, self.carry.periodic.take()));
        let (carried, asks, sink) = (
            self.carry.dynamic.take(),
            self.asks.clone(),
            self.profiled.take(),
        );
        if carried.is_none() && periodic.is_none() && asks.is_none() && sink.is_none() {
            return Ok(None);
        }
        Ok(Some(ParkedProfile {
            carried,
            epoch: self.carry.epoch,
            periodic,
            asks,
            sink,
        }))
    }

    /// Restores profile state preserved across eviction or reload.
    pub fn resume_profile(&mut self, mut parked: ParkedProfile) {
        if self.asks.is_none() {
            self.asks = parked.asks.take();
        }
        if self.profiled.is_none() {
            self.profiled = parked.sink.take();
        }
        if self.asks.is_none()
            && let Some((every, carried)) = parked.periodic.take()
        {
            if self.profile.is_none() || carried.is_some() {
                let merged = merge_ranks(self.carry.periodic.take(), carried);
                let done = merged.as_ref().map_or(0, |r| r.launches);
                self.runner.profiling(true);
                self.profile = Some(ProfileMode::Periodic {
                    every,
                    done,
                    since: 0,
                });
                self.carry.periodic = merged;
                self.carry.sync_periodic = self.control.is_some();
            }
        } else {
            parked.periodic = None;
        }
        if self.asks.is_some() && parked.carried.is_some() {
            self.carry.epoch = parked.epoch;
            self.carry.dynamic = merge_ranks(self.carry.dynamic.take(), parked.carried.take());
        } else {
            parked.carried = None;
        }
    }

    /// The last profiles rank 0 gathered, one per rank.
    pub fn ranks(&self) -> Option<&Ranks> {
        self.ranks.as_ref()
    }

    /// Rank 0 tells the others its launch and changed table.
    pub(super) fn announce(
        &mut self,
        r: &[Row],
        p: &[u32],
        h: &Head,
        w: Wants,
    ) -> Result<(), Error> {
        if !self.is_lead() {
            return Ok(());
        }
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        self.flush_bounded()?;
        if self.carry.sync_periodic {
            self.carry.sync_periodic = false;
            if let Some(ProfileMode::Periodic { every, done, .. }) = self.profile {
                self.round(&encode_periodic_on(PROFILE_ON, every, done))?;
            }
        }
        let patch = self.lanes.as_ref().map(|l| l.pending()).unwrap_or_default();
        let o = self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        self.told(&hooks::encode_launch(
            r,
            p,
            h,
            w,
            &patch,
            &self.pending_copies,
            o,
        ))?;
        self.pending_copies.clear();
        self.pending_state_ops = Some(Vec::new());
        Ok(())
    }

    /// Default paged KV layout for disk caching.
    pub fn paged_layout() -> &'static dyn tessera_lower::kept::Layout {
        tessera_lower::kept::named("paged").expect("paged layout")
    }

    /// Whether this engine runs on unified host/device memory.
    pub fn integrated(&self) -> bool {
        self.runner.platform().integrated
    }

    /// Number of ranks participating in this engine.
    pub fn rank_count(&self) -> usize {
        self.runner.plan().ranks as usize
    }

    /// `(kv_vram_tokens, host_tokens, active_tokens)` when `TIER_HOST` is active.
    pub fn host_tier_info(&self) -> Option<(usize, usize, usize)> {
        let l = self.lanes.as_ref().filter(|l| l.tiered())?;
        Some((
            l.kv_pages() * l.page,
            l.host_pages() * l.page,
            l.pages() * l.page,
        ))
    }

    /// Extracts any active or stashed host KV pool.
    pub fn take_host_kv(&mut self) -> Option<tessera_run::SavedKv> {
        self.runner.take_host_kv()
    }

    /// Runs `attach` with `saved` stashed, recovering it on error.
    pub fn with_host_kv<T, E>(
        &mut self,
        saved: &mut Option<tessera_run::SavedKv>,
        attach: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        self.runner.stash_host_kv(saved.take());
        let res = attach(self);
        if res.is_err() {
            *saved = self.runner.take_host_kv();
        } else {
            self.runner.stash_host_kv(None);
        }
        res
    }

    /// Opens the host KV pool one box's ranks share.
    fn open_host_pool(&mut self, pages: usize, page: usize) -> Result<bool, Error> {
        let open = |runner: &mut Box<dyn Run>, by| match pages {
            0 => {
                runner.stash_host_kv(None);
                Ok(HostPool::None)
            }
            _ => runner.open_host_kv(pages, page, by),
        };
        self.check_control()?;
        if self.control.as_ref().is_none_or(|c| c.ranks() <= 1) {
            return Ok(open(&mut self.runner, Backed::Own)? != HostPool::None);
        }
        let share = self.host_pool_replicated(page);
        let control = self.control.as_mut().expect("ranked control");
        // Every rank joins both rounds, even after a failed open.
        let lead = control.rank() == 0;
        let mut opened = match (lead, share) {
            (true, true) => open(&mut self.runner, Backed::Lead),
            (true, false) => open(&mut self.runner, Backed::Own),
            (false, _) => Ok(HostPool::None),
        };
        let offer = match &opened {
            Ok(HostPool::Shared(offer)) if share => offer.as_bytes(),
            _ => &[],
        };
        let parts = control.exchange(offer).map_err(tessera_run::Error::from)?;
        if !lead {
            let offer = parts.first().and_then(|p| std::str::from_utf8(p).ok());
            let by = offer
                .filter(|o| share && !o.is_empty())
                .map_or(Backed::Own, Backed::Follow);
            opened = open(&mut self.runner, by);
        }
        // Wait for follower ranks to finish pinning and verify agreement.
        let ready = self.all_ok(opened.as_ref().is_ok_and(|p| *p != HostPool::None))?;
        opened?;
        Ok(ready)
    }

    /// Host pages of any pool `cfg` shares across ranks.
    pub fn pool_pages(&self, cfg: &KvConfig) -> Option<usize> {
        let lanes = self
            .lanes
            .as_ref()
            .filter(|_| !cfg.disabled && !self.stateful)?;
        let [tier] = &cfg.tiers[..] else {
            return None;
        };
        let tessera_kv::StoreKind::Ram { bytes } = tier.store else {
            return None;
        };
        let (split, page) = (lanes.split(), lanes.page);
        let plan = self.kept_source();
        let page_bytes: usize = plan
            .kept
            .iter()
            .zip(&plan.kept_info)
            .filter(|(_, i)| (!split || i.sparse) && i.context > 1 && i.page_rows as usize == page)
            .map(|((_, slot), info)| slot.form.bytes(page * info.width as usize))
            .sum();
        let max_host = bytes.checked_div(page_bytes as u64).unwrap_or(0) as usize;
        let host_pages = lanes.tier_limit().min(max_host);
        let grows = split || lanes.tier_cap(host_pages) > lanes.kv_pages();
        grows.then_some(host_pages)
    }

    /// Attaches a tiered KV store from `cfg`.
    pub fn set_kv_store(&mut self, cfg: &KvConfig) -> Result<(), Error> {
        if cfg.disabled || cfg.tiers.is_empty() {
            self.runner.stash_host_kv(None);
            self.disk = None;
            return Ok(());
        }
        if self.stateful {
            return Err(Error::Stateful);
        }
        let page = self.lanes.as_ref().map(|l| l.page).ok_or(Error::RowPlace)?;
        self.ensure_kept_plan()?;
        if let Some(host_pages) = self.pool_pages(cfg)
            && self.open_host_pool(host_pages, page)?
        {
            let lanes = self.lanes.as_mut().expect("lanes");
            lanes.enable_tier(host_pages, Box::new(tessera_kv::Aged::default()));
            self.disk = None;
            return Ok(());
        }
        self.runner.stash_host_kv(None);
        let (r, n) = (self.runner.plan().rank, self.runner.plan().ranks);
        let meta = self.runner.kept_page_meta(page).ok_or(Error::RowPlace)?;
        let d = DiskKv::open_config(cfg, r, n, page, &meta).ok_or(Error::RowPlace)?;
        let mut d = d.map_err(Error::Store)?;
        let mut recipe = self.device.recipe();
        recipe.sums = self.sums.clone();
        use tessera_engine_hooks::recipe_key::recipe_words;
        d.reseed(recipe_words(&recipe, &self.graph).as_deref());
        self.disk = Some(d);
        Ok(())
    }

    /// Disk KV cache stats, if a store is attached.
    pub fn kv_store_stats(&self) -> Option<StoreStats> {
        self.disk.as_ref().map(DiskKv::stats)
    }

    /// Runs a disk cache op locally, broadcasting when `lead`.
    pub(crate) fn disk_exec(&mut self, msg: DiskMsg, lead: bool) -> Result<usize, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if msg.is_empty() || self.disk.is_none() {
            return Ok(0);
        }
        if matches!(msg, DiskMsg::Save(_) | DiskMsg::Load(_)) {
            self.ensure_kept_plan()?;
        }
        if lead && self.is_lead() {
            let _ = self.told(&msg.encode())?;
        }
        let (disk, run) = (self.disk.as_mut().expect("disk"), &mut self.runner);
        let (mine, sync) = disk.exec(&msg, Error::Store, |up, p, g, b| {
            let ok = if up {
                run.upload_kept_pages(p, g, b)?
            } else {
                run.download_kept_pages(p, g, b)?
            };
            ok.then_some(()).ok_or(Error::RowPlace)
        })?;
        if !sync {
            return Ok(0);
        }
        self.sync_min(mine as usize)
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    pub(crate) fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        let Some(d) = self.disk.as_ref() else {
            return Ok(skip);
        };
        let (page, (vram, keys)) = (d.page, d.missing_keys(tokens, skip));
        let hit = self.disk_exec(DiskMsg::Prefix(keys.clone()), lead)?;
        let Some(kept) = kept.filter(|_| hit > 0) else {
            return Ok(skip);
        };
        if kept.grow(slot, (vram + hit) * page).is_err() {
            return Ok(skip);
        }
        let Some(pages) = kept.pages(slot).map(<[u32]>::to_vec) else {
            return Ok(skip);
        };
        let pairs = DiskKv::load_pairs_slice(&pages, keys, vram, hit);
        let loaded = self.disk_exec(DiskMsg::Load(pairs), lead)?;
        if let Some(lanes) = &mut self.lanes {
            lanes.set(slot, &pages);
        }
        Ok((vram + loaded) * page)
    }

    /// Exchanges the minimum of `value` across all ranks.
    pub(crate) fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.check_control()?;
        let mine = value as u32;
        if self.control.is_none() {
            return Ok(value);
        }
        let parts = self.exchange(&mine.to_le_bytes())?;
        let f = |p: Vec<u8>| p.try_into().ok().map(u32::from_le_bytes);
        Ok(parts.into_iter().filter_map(f).fold(mine, u32::min) as usize)
    }

    /// Agrees preparation outcomes across ranks on the sum transport.
    pub(crate) fn agree_prep<T>(&mut self, res: Result<T, Error>) -> Result<T, Error> {
        let local = match &res {
            Ok(_) => Ok(()),
            Err(Error::Run(tessera_run::Error::OverBudget { planned, budget })) => {
                Err(tessera_run::Error::OverBudget {
                    planned: *planned,
                    budget: *budget,
                })
            }
            Err(Error::Run(r)) if r.is_oom() => Err(tessera_run::Error::OverBudget {
                planned: 0,
                budget: 0,
            }),
            Err(_) => Err(tessera_run::Error::RankOrder),
        };
        match self.runner.agree_prep(local) {
            Ok(()) => res,
            Err(e @ tessera_run::Error::OverBudget { .. }) => match res {
                Err(Error::Run(r)) if r.is_oom() => Err(Error::Run(r)),
                _ => Err(Error::Run(e)),
            },
            Err(e) => match res {
                Err(local_err) if !matches!(&local_err, Error::Run(r) if r.is_oom()) => {
                    Err(local_err)
                }
                _ => Err(Error::Run(e)),
            },
        }
    }

    /// Loads `count` KV pages past `vram` into `pages`.
    pub(crate) fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        if self.disk.is_none() {
            return Ok(0);
        }
        self.ensure_kept_plan()?;
        let (disk, run) = (self.disk.as_mut().expect("disk"), &mut self.runner);
        disk.load_pages_for(pages, tokens, vram, count, Error::Store, |p, g, b| {
            run.upload_kept_pages(p, g, b)?
                .then_some(())
                .ok_or(Error::RowPlace)
        })
    }
}

/// Tags on rank 0's control messages.
const LAUNCH: u32 = 0;
const PROFILE_ON: u32 = 1;
const PROFILE_OFF: u32 = 2;
pub(crate) const SET_VISUAL: u32 = 3;
const TUNE: u32 = 4;
pub(crate) const RESIZE_KV: u32 = 5;
const STATE_OPS: u32 = 6;
pub(crate) const BOUNDED_OPS: u32 = 7;
pub(crate) const KV_MOVES: u32 = 8;

/// One word from rank 0 to another rank.
enum Heard {
    /// Launch or disk bytes. Empty: dismissed.
    Launch(Vec<u8>),
    /// The ask of a recipe change.
    Tune(Vec<u8>),
}

/// Fingerprints router-guard table digest, weights, and BOS shifts.
fn guard_fingerprint(g: &Graph) -> [u8; 8] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let tag = DimName::named("Ds41GuardHash");
    for d in &g.dims {
        if d.name == tag
            && let Size::Fixed(v) = d.size
        {
            mix(&[2]);
            mix(&v.to_le_bytes());
        }
    }
    let mut has_guard = false;
    for w in &g.weights {
        if matches!(w.path.last(), Some(PathSeg::Field(f)) if f == "router_guard") {
            has_guard = true;
            mix(PathSeg::dotted(&w.path).as_bytes());
            mix(&[0xff]);
        }
    }
    if has_guard {
        mix(&[1]);
        for n in &g.nodes {
            if let Op::Row(r) = &n.op
                && let [Stage::Shift(s)] = r.0.as_slice()
                && let Some(&a) = n.args.first()
                && g.node(a).op == Op::Cast(DType::F32)
                && g.node(a)
                    .args
                    .first()
                    .is_some_and(|&src| !g.node(src).ty.dtype.is_float())
            {
                mix(&s.to_bits().to_le_bytes());
            }
        }
    }
    h.to_le_bytes()
}
