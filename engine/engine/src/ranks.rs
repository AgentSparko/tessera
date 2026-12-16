//! An engine as one rank of several.

use crate::kept::Kept;
use crate::{Asks, Engine, Error, Head, Place, Row, VisualPrompt, VisualSpan};
use tessera_engine_comm::{Backed, HostPool, Reader, Transport, Writer};
use tessera_engine_hooks as hooks;
use tessera_graph::{Bf16, Graph};
use tessera_kv::{DiskKv, DiskMsg, KvConfig, StoreStats, decode_msg};
use tessera_lower::{Recipe, Settings, Wants};
use tessera_run::{Profile, Ranks, Run};

mod variants;

pub use variants::ParkedProfile;
#[cfg(test)]
pub(crate) use variants::row_bucket_for;
pub(crate) use variants::{
    ProfileCarry, ProfileMode, Variant, Variants, bucket_ranks, build_owned, build_split,
    graph_row_cap, order_free, pick_graph, row_bucket_capped, zigzag_order,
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
        bounded: hooks::BoundedKvConfig,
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
        bounded: Option<hooks::BoundedKvConfig>,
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
        if self.owned_sync.is_some() {
            return self.sync_owned_attn();
        }
        if let Some(control) = self.control.as_mut() {
            control.exchange(&[1]).map_err(tessera_run::Error::from)?;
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
            self.run(&t.rows, &t.picks, t.head, t.wants)?;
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
        let Some(control) = self.control.as_mut() else {
            return Ok(vec![mine.to_vec()]);
        };
        Ok(control.exchange(mine).map_err(tessera_run::Error::from)?)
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
        let had = self
            .slot_visual
            .get(slot as usize)
            .is_some_and(Option::is_some);
        if visual.is_none() && !had {
            return;
        }
        let lead = self.control.as_ref().is_some_and(|c| c.rank() == 0);
        if lead {
            if let Some(vis) = &mut visual {
                for x in &mut vis.embeddings {
                    *x = f32::from(Bf16::from(*x));
                }
            }
            let msg = encode_visual(slot, visual.as_ref());
            let _ = self.round(&msg);
        }
        if let Some(cell) = self.slot_visual.get_mut(slot as usize) {
            *cell = visual;
        }
    }

    /// Sets or clears visual embeddings for `slot` locally without broadcast.
    pub(crate) fn set_slot_visual_local(&mut self, slot: u32, visual: Option<VisualPrompt>) {
        if let Some(cell) = self.slot_visual.get_mut(slot as usize) {
            *cell = visual;
        }
    }

    /// Removes and returns visual embeddings for `slot` locally without broadcast.
    pub(crate) fn take_slot_visual_local(&mut self, slot: u32) -> Option<VisualPrompt> {
        self.slot_visual
            .get_mut(slot as usize)
            .and_then(Option::take)
    }

    /// Clears visual embeddings for `slot` locally without broadcast.
    pub(crate) fn clear_slot_visual_local(&mut self, slot: u32) {
        self.set_slot_visual_local(slot, None);
    }

    /// Whether `slot` currently holds a visual prompt.
    pub(crate) fn has_slot_visual(&self, slot: u32) -> bool {
        self.slot_visual
            .get(slot as usize)
            .is_some_and(Option::is_some)
    }

    /// Prefix length before `slot`'s first visual span, bounded by `len`.
    pub(crate) fn slot_visual_cut(&self, slot: u32, len: usize) -> usize {
        match self.slot_visual.get(slot as usize).and_then(Option::as_ref) {
            None => len,
            Some(v) => v.first_span_pos().min(len),
        }
    }

    fn apply_visual(&mut self, bytes: &[u8]) {
        if let Some((slot, vis)) = decode_visual(bytes)
            && let Some(cell) = self.slot_visual.get_mut(slot as usize)
        {
            *cell = vis;
        }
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
                SET_VISUAL => self.apply_visual(rest),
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
        self.sync_owned_attn()?;
        let Some(control) = &mut self.control else {
            return Ok(Vec::new());
        };
        let mut parts = control.exchange(mine).map_err(tessera_run::Error::from)?;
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
        let ok = u8::from(opened.as_ref().is_ok_and(|p| *p != HostPool::None));
        let ready = control.exchange(&[ok]).map_err(tessera_run::Error::from)?;
        opened?;
        Ok(ready.iter().all(|p| p.first().copied() == Some(1)))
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
        let plan = self
            .kept_plan
            .as_ref()
            .filter(|_| self.runner.plan().kept.is_empty())
            .unwrap_or_else(|| self.runner.plan());
        let page_bytes: usize = plan
            .kept
            .iter()
            .zip(&plan.kept_info)
            .filter(|(_, i)| (!split || i.sparse) && i.context > 1 && i.page_rows as usize == page)
            .map(|((_, slot), info)| slot.form.bytes(page * info.width as usize))
            .sum();
        let max_host = match page_bytes {
            0 => 0,
            _ => (bytes / page_bytes as u64) as usize,
        };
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
        if lead && self.control.as_ref().is_some_and(|c| c.rank() == 0) {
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
        let Some(c) = self.control.as_mut().filter(|_| sync) else {
            return Ok(if sync { mine as usize } else { 0 });
        };
        let parts = c
            .exchange(&mine.to_le_bytes())
            .map_err(tessera_run::Error::from)?;
        let f = |p: Vec<u8>| p.try_into().ok().map(u32::from_le_bytes);
        Ok(parts.into_iter().filter_map(f).fold(mine, u32::min) as usize)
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

    /// Spills full pages of `slot` to the KV store.
    pub(crate) fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) {
        if history.is_empty() {
            return;
        }
        let (Some(d), Some(kept)) = (&self.disk, kept) else {
            return;
        };
        if let Some(pages) = kept.pages(slot) {
            let pairs = d.spill_pairs(pages, history);
            let _ = self.disk_exec(DiskMsg::Save(pairs), lead);
        }
    }

    /// Exchanges the minimum of `value` across all ranks.
    pub(crate) fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        let mine = value as u32;
        let Some(c) = self.control.as_mut() else {
            return Ok(value);
        };
        let parts = c
            .exchange(&mine.to_le_bytes())
            .map_err(tessera_run::Error::from)?;
        let f = |p: Vec<u8>| p.try_into().ok().map(u32::from_le_bytes);
        Ok(parts.into_iter().filter_map(f).fold(mine, u32::min) as usize)
    }

    /// Local KV store prefix match past `skip`: `(vram_pages, hit_pages)`.
    pub(crate) fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)> {
        self.disk
            .as_ref()
            .map(|d| d.prefix_local(tokens, skip, false))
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
        let Some(disk) = self.disk.as_mut() else {
            return Ok(0);
        };
        let run = &mut self.runner;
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
const SET_VISUAL: u32 = 3;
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

/// Encodes a `SET_VISUAL` control message with BF16 embeddings.
pub(crate) fn encode_visual(slot: u32, visual: Option<&VisualPrompt>) -> Vec<u8> {
    let Some(v) = visual else {
        let mut w = Writer(Vec::with_capacity(12));
        w.u32(SET_VISUAL).u32(slot).u32(0);
        return w.0;
    };
    let cap = 20 + v.spans.len() * 24 + v.embeddings.len() * 2;
    let mut w = Writer(Vec::with_capacity(cap));
    w.u32(SET_VISUAL)
        .u32(slot)
        .u32(1)
        .u32(v.hidden as u32)
        .u32(v.spans.len() as u32);
    for s in &v.spans {
        w.u32(s.pos)
            .u32(s.len)
            .u32(s.embed_off)
            .u32(s.grid_h)
            .u32(s.grid_w)
            .u32(s.row_stride);
    }
    w.u32(v.embeddings.len() as u32);
    for &x in &v.embeddings {
        w.raw(&Bf16::from(x).0.to_le_bytes());
    }
    w.0
}

/// Decodes a `SET_VISUAL` payload past its tag.
pub(crate) fn decode_visual(bytes: &[u8]) -> Option<(u32, Option<VisualPrompt>)> {
    let mut r = Reader(bytes);
    let slot = r.u32()?;
    if r.u32()? == 0 {
        return Some((slot, None));
    }
    let hidden = r.u32()? as usize;
    let n_spans = r.u32()? as usize;
    let mut spans = Vec::with_capacity(n_spans);
    for _ in 0..n_spans {
        spans.push(VisualSpan {
            pos: r.u32()?,
            len: r.u32()?,
            embed_off: r.u32()?,
            grid_h: r.u32()?,
            grid_w: r.u32()?,
            row_stride: r.u32()?,
        });
    }
    let n_emb = r.u32()? as usize;
    let raw = r.take(n_emb.checked_mul(2)?)?;
    let mut embeddings = Vec::with_capacity(n_emb);
    for pair in raw.as_chunks::<2>().0 {
        embeddings.push(f32::from(Bf16(u16::from_le_bytes(*pair))));
    }
    Some((
        slot,
        Some(VisualPrompt {
            embeddings,
            hidden,
            spans,
        }),
    ))
}
