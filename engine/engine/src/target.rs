//! The engine as a speculative decoder's target.

use crate::kept::Kept;
use crate::lanes::Lanes;
use crate::sample::Sampler;
use crate::{Allowed, Edit, Engine, Error, Head, Hooks, Row, launch_of};
use tessera_engine_comm::Transport;
pub(crate) use tessera_engine_hooks::unembed_meta;
use tessera_engine_hooks::{Pick, TapsBuf, TapsSlice, VerifyOut, copy_pad_rows, top1_lp};
use tessera_graph::{DimName, Role};
use tessera_interp::Tensor;
use tessera_lower::{COMMIT, Slot, Step, Wants};
use tessera_run::{Error as RunError, Held, Profile, Run};

/// State recorded from a stateful verify awaiting commit.
pub(crate) struct Verified {
    pub(crate) rows: usize,
    pub(crate) filled: usize,
    pub(crate) solo: bool,
    pub(crate) stale: bool,
    pub(crate) slots_port: Option<usize>,
    pub(crate) slots: Vec<u32>,
}

/// Plan availability and preference bits exchanged across ranks.
const CAN_OFF: u8 = 1;
const CAN_ON: u8 = 2;
const PREF_ON: u8 = 4;

/// Fast-path consensus votes when cached preference avoids double lowering.
const FAST_OFF: u8 = 1;
const FAST_ON: u8 = 2;
const NEED_BOTH: u8 = 3;

/// Coordinates `(headless, with_head)` plan selection across ranks before launch.
pub(crate) fn decide_plan(
    control: Option<&mut (dyn Transport + '_)>,
    off: Result<usize, Error>,
    on: Result<usize, Error>,
) -> Result<bool, Error> {
    let (vote, err) = match (off, on) {
        (Ok(h), Ok(w)) => (CAN_OFF | CAN_ON | if h > w { PREF_ON } else { 0 }, None),
        (Ok(_), Err(e @ Error::Lower(_))) => (CAN_OFF, Some(e)),
        (Err(e @ Error::Lower(_)), Ok(_)) => (CAN_ON, Some(e)),
        (Err(Error::Lower(_)), Err(e)) | (Err(e), _) | (_, Err(e)) => (0, Some(e)),
    };
    let votes = match control {
        Some(c) => byte_votes(c, vote)?,
        None => vec![vote],
    };
    let all = |bit| !votes.is_empty() && votes.iter().all(|v| v & bit != 0);
    match (all(CAN_OFF), all(CAN_ON)) {
        (true, true) => Ok(votes.iter().any(|v| v & PREF_ON != 0)),
        (false, true) => Ok(true),
        (true, false) => Ok(false),
        (false, false) => Err(err.unwrap_or_else(|| RunError::OutputsDisagree.into())),
    }
}

/// Each rank's one-byte vote, empty when any rank sent more.
fn byte_votes(c: &mut (dyn Transport + '_), vote: u8) -> Result<Vec<u8>, Error> {
    let parts = c.exchange(&[vote]).map_err(RunError::from)?;
    let one = |p: &Vec<u8>| (p.len() == 1).then(|| p[0]);
    Ok(parts
        .iter()
        .map(one)
        .collect::<Option<_>>()
        .unwrap_or_default())
}

/// True when every buffer touched by `steps` is queue-safe.
pub(crate) fn can_queue_commit(steps: &[Step], held: &Held) -> bool {
    !steps.iter().any(|s| {
        s.kernel.crosses()
            || s.reads
                .iter()
                .chain(std::iter::once(&s.write))
                .chain(s.also.iter())
                .chain(s.table.iter())
                .chain(s.index_table.iter())
                .any(|&slot| !held.get(slot).backing().queue_safe())
    })
}

/// Checks tap slot size and device f32 fit.
pub(crate) fn tap_fits(slot: Slot, rows: usize, width: usize) -> Result<(usize, bool), Error> {
    let need = rows.checked_mul(width).ok_or(Error::Rows)?;
    let bytes = need.checked_mul(4).ok_or(Error::Rows)?;
    (slot.len >= need)
        .then_some((need, slot.form.name() == "f32" && slot.bytes() >= bytes))
        .ok_or(Error::Rows)
}

impl Engine {
    fn submit_commit(&mut self, rows: usize, promote: bool) -> Result<(), Error> {
        let plan = self.runner.plan();
        let can_promote =
            promote && !plan.promote().is_empty() && plan.promote().len() == plan.commit().len();
        let steps = match can_promote {
            true => plan.promote(),
            false => plan.commit(),
        };
        if steps.is_empty() {
            return Ok(());
        }
        let can_queue = can_queue_commit(&plan.steps[steps.clone()], self.runner.held());
        self.runner.bind(COMMIT, rows as u32);
        match can_queue {
            true => self.runner.queue(steps)?,
            false => self.runner.submit(steps)?,
        }
        Ok(())
    }

    /// Masks rejected and padded slots, binding `COMMIT` to `v.filled`.
    fn commit_masked(&mut self, v: &Verified, keep: impl Fn(usize) -> bool) -> Result<(), Error> {
        if self.runner.plan().commit().is_empty() {
            return Ok(());
        }
        self.runner.check_ready()?;
        let buf = self.runner.plan().inputs[v.slots_port.ok_or(Error::RowPlace)?];
        let slot = |i| match i < v.rows && keep(i) {
            true => v.slots[i],
            false => u32::MAX,
        };
        let bytes: Vec<u8> = (0..v.filled).flat_map(|i| slot(i).to_le_bytes()).collect();
        self.runner.held_mut().upload_at(buf, 0, &bytes)?;
        self.submit_commit(v.filled, false)
    }

    /// Stores state after the last verify's first `rows` rows.
    pub fn commit(&mut self, rows: usize) -> Result<(), Error> {
        self.require_synced()?;
        if let Some(vrows) = self.bounded_verify.take()
            && let Some(b) = &mut self.bounded
        {
            b.commit_chunk(&vrows[..rows.min(vrows.len())]);
        }
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        (!v.stale).then_some(()).ok_or(Error::Wire)?;
        let res = match v.solo && rows == v.rows {
            true => self.submit_commit(rows, true),
            false => self.commit_masked(&v, |i| i < rows),
        };
        self.agree_prep(res)
    }

    /// Stores state for each verified row where `keep[i]` is true.
    pub fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        self.require_synced()?;
        if let Some(vrows) = self.bounded_verify.take()
            && let Some(b) = &mut self.bounded
        {
            b.commit_masked(&vrows, keep);
        }
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        (!v.stale).then_some(()).ok_or(Error::Wire)?;
        if keep.len() != v.rows {
            return Err(Error::Rows);
        }
        if !keep.iter().any(|&k| k) {
            return Ok(());
        }
        let res = match v.solo && keep.iter().all(|&k| k) {
            true => self.submit_commit(v.rows, true),
            false => self.commit_masked(&v, |i| keep[i]),
        };
        self.agree_prep(res)
    }

    pub(crate) fn fill_wants(&self) -> Wants {
        let g = &self.graph;
        self.taps
            .map_or(Wants::NONE, |_| Wants::role(g, self.full, Role::Taps))
    }

    pub(crate) fn head_pref_key(
        &self,
        rows: &[Row],
        picks: &[u32],
        headless: Wants,
        with_head: Wants,
    ) -> (usize, usize, usize, Wants, Wants, u64) {
        let b = self.row_bucket_ctx();
        (
            b.prompt(rows.len()),
            b.fill(rows.len(), picks.len()),
            b.rows(picks.len()),
            headless,
            with_head,
            self.device.generation(),
        )
    }

    /// Whether all ranks should run `with_head` instead of `headless`.
    pub(crate) fn prefer_head(
        &mut self,
        rows: &[Row],
        last: &[u32],
        headless: Wants,
        with_head: Wants,
        sync: bool,
    ) -> Result<bool, Error> {
        (!sync || !self.control_broken)
            .then_some(())
            .ok_or(Error::Wire)?;
        let key = self.head_pref_key(rows, last, headless, with_head);
        let (mut off, mut on, fast) = match self.head_pref.get(&key).copied() {
            Some(false) => {
                let r = self.steps(rows, &[], headless);
                let v = if r.is_ok() { FAST_OFF } else { NEED_BOTH };
                (Some(r), None, v)
            }
            Some(true) => {
                let r = self.steps(rows, last, with_head);
                let v = if r.is_ok() { FAST_ON } else { NEED_BOTH };
                (None, Some(r), v)
            }
            None => (None, None, NEED_BOTH),
        };
        let agreed = match self.control.as_mut().filter(|_| sync) {
            Some(c) => {
                let vs = byte_votes(c.as_mut(), fast)?;
                let all = |want| !vs.is_empty() && vs.iter().all(|&v| v == want);
                (all(FAST_OFF) || all(FAST_ON)).then(|| all(FAST_ON))
            }
            None => (fast != NEED_BOTH).then_some(fast == FAST_ON),
        };
        if let Some(pref) = agreed {
            return Ok(pref);
        }
        // Probe both plans before voting across ranks.
        let off = off
            .take()
            .unwrap_or_else(|| self.steps(rows, &[], headless));
        let on = on
            .take()
            .unwrap_or_else(|| self.steps(rows, last, with_head));
        let ctl = self.control.as_mut().filter(|_| sync).map(|c| c.as_mut());
        let pref = decide_plan(ctl, off, on)?;
        self.head_pref.insert(key, pref);
        Ok(pref)
    }

    /// Local launch picking the last row with taps.
    pub(crate) fn step_taps_last(&mut self, rows: &[Row]) -> Result<(u32, TapsBuf), Error> {
        self.check_rows(rows)?;
        let last = [rows.len() as u32 - 1];
        let (ids, taps) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
        Ok((ids[0], taps.expect("taps were asked for")))
    }

    /// Wraps a tap output slot locally without a rank vote.
    pub(crate) fn taps_buf_local(
        &mut self,
        slot: Slot,
        rows: usize,
        width: usize,
    ) -> Result<TapsBuf, Error> {
        let (need, dev_ok) = tap_fits(slot, rows, width)?;
        if dev_ok && let Some(addr) = self.runner.address(slot) {
            return Ok(TapsBuf::Device { slot, addr, rows });
        }
        self.read_floats(slot, need).map(TapsBuf::Host)
    }
    /// Wraps a tap output slot on device or host.
    pub(crate) fn taps_buf(
        &mut self,
        slot: Slot,
        rows: usize,
        width: usize,
    ) -> Result<TapsBuf, Error> {
        let res = self.taps_buf_local(slot, rows, width);
        self.agree_prep(res)
    }

    /// Restores the last kept-buffer plan when unembed is active.
    pub(crate) fn ensure_kept_plan(&mut self) -> Result<(), Error> {
        if self.runner.plan().kept.is_empty()
            && let Some(plan) = &self.kept_plan
        {
            self.runner.replan(plan)?;
        }
        Ok(())
    }

    fn finish_unembed(
        &mut self,
        rows: usize,
        filled: usize,
        out_slot: Slot,
        logits_slot: Option<Slot>,
        top_k: Option<usize>,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let out = (|| -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
            self.runner.submit(self.runner.plan().forward())?;
            if let Some(k) = top_k {
                let cands = self.runner.ids(out_slot)?;
                let raw = self.runner.read(logits_slot.ok_or(Error::Taps)?)?;
                let vals = raw.floats().map_err(RunError::from)?;
                if cands.len() < rows * k || vals.len() < rows * k {
                    return Err(Error::Rows);
                }
                let mut ids = Vec::with_capacity(rows);
                let mut lps = Vec::with_capacity(rows);
                for r in 0..rows {
                    let row = &vals[r * k..(r + 1) * k];
                    ids.push(cands[r * k]);
                    lps.push(top1_lp(row.first().copied(), row.iter().copied()));
                }
                return Ok((ids, Some(lps)));
            }
            let mut ids = self.runner.ids(out_slot)?;
            if ids.len() < rows {
                return Err(Error::Rows);
            }
            ids.truncate(rows);
            let lps = if let Some(slot) = logits_slot {
                let row_v = slot.len / filled;
                let mut out = Vec::with_capacity(rows);
                let backing = self.runner.held().get(slot).backing();
                if let Some(mapped) = backing.mapped() {
                    let base = slot.start();
                    for (r, &id) in ids.iter().enumerate() {
                        let lo = base + r * row_v * 4;
                        let (chunks, _) = mapped[lo..lo + row_v * 4].as_chunks::<4>();
                        let best = chunks.get(id as usize).map(|b| f32::from_le_bytes(*b));
                        out.push(top1_lp(best, chunks.iter().map(|b| f32::from_le_bytes(*b))));
                    }
                } else {
                    let raw = self.runner.read(slot)?;
                    let floats = raw.floats().map_err(RunError::from)?;
                    for (r, &id) in ids.iter().enumerate() {
                        let row = &floats[r * row_v..(r + 1) * row_v];
                        out.push(top1_lp(row.get(id as usize).copied(), row.iter().copied()));
                    }
                }
                Some(out)
            } else {
                None
            };
            Ok((ids, lps))
        })();
        self.agree_prep(out)
    }

    /// Routed `(experts, top_k)` for MoE targets, if any.
    pub fn moe_shape(&self) -> Option<(usize, usize)> {
        let mut experts = None;
        let mut top_k = None;
        for d in &self.graph.dims {
            if d.name == DimName::Experts {
                experts = Some(d.size.max() as usize);
            } else if d.name == DimName::TopK {
                top_k = Some(d.size.max() as usize);
            }
        }
        Some((experts?, top_k?))
    }
    /// Runs `rows` on this rank without control broadcast.
    pub(crate) fn run_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        peek: bool,
    ) -> Result<Vec<Slot>, Error> {
        match self.run_sliced(rows, picks, head, wants, peek, 1, None)? {
            tessera_run::SliceOut::Done(out) => Ok(out),
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        }
    }

    fn can_slice_taps(&mut self, rows: &[Row], wants: Wants, slices: usize) -> bool {
        let (sizes, _) = launch_of(rows, &[], self.slots, self.context, self.row_bucket_ctx());
        let dyn_dims = [DimName::Context, DimName::Segments];
        self.plans
            .wanting(
                &self.graph,
                self.full,
                wants,
                &sizes,
                &dyn_dims,
                &self.device,
            )
            .is_ok_and(|(p, _)| tessera_run::slice::can_plan(p, slices))
    }
}

impl Hooks for Engine {
    fn context(&self) -> usize {
        self.context
    }
    fn slots(&self) -> usize {
        self.slots
    }
    fn words(&self) -> Option<usize> {
        self.words
    }
    fn edits_fit(&self, n: usize) -> bool {
        Engine::edits_fit(self, n)
    }
    fn stateful(&self) -> bool {
        self.stateful
    }
    fn exact_tail_reusable(&self) -> bool {
        Engine::exact_tail_reusable(self)
    }
    fn exact_tail_slack(&self) -> usize {
        self.ring_slack
    }

    fn state_period(&self) -> usize {
        usize::from(self.recurrent) * self.zigzag_ratio
    }

    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.require_synced()?;
        self.state_copy(slot, snap, save, false)
    }
    fn restore_state(&mut self, dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error> {
        self.require_synced()?;
        self.state_load(dst_slot, src_slot, snap, false)
    }
    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        match self.require_synced() {
            Ok(()) => self.clear_state_at(slot, keep, false),
            Err(_) => self.pending_state_ops = None,
        }
    }
    fn snap_room(&self, n: usize) -> bool {
        Engine::snap_room(self, n)
    }
    fn marks_fit(&mut self) -> bool {
        Engine::marks_fit(self)
    }
    fn marks_grain(&self) -> usize {
        Engine::marks_grain(self)
    }
    fn mark_size(&mut self, upto: usize) -> Option<usize> {
        Engine::mark_size(self, upto)
    }
    fn copy_mark(
        &mut self,
        slot: u32,
        upto: usize,
        bytes: &mut [u8],
        save: bool,
    ) -> Result<bool, Error> {
        self.require_synced()?;
        Engine::copy_mark(self, slot, upto, bytes, save)
    }
    fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        match self.require_synced() {
            Ok(()) => self.seed_ple_at(slot, prefix, false),
            Err(_) => self.pending_state_ops = None,
        }
    }

    fn tap_width(&self) -> Option<usize> {
        self.taps
    }
    fn draft_taps(&self) -> Result<usize, Error> {
        if self.recurrent || (self.ring_chunk > 0 && self.ring_slack == 0) {
            return Err(Error::Stateful);
        }
        self.taps.ok_or(Error::Taps)
    }
    fn draft_vocab_cap(&self) -> Option<usize> {
        self.draft_vocab_cap
    }
    fn vocab_width(&self) -> Option<usize> {
        self.vocab
    }
    fn fill_ple_tokens(&mut self, tokens: &[u32], filled: usize) -> Result<Option<Tensor>, Error> {
        let Some(ple) = &mut self.ple else {
            return Ok(None);
        };
        Ok(Some(ple.fill_tokens(tokens, filled)?))
    }
    fn pick_hidden_ext(
        &mut self,
        h_addr: Option<u64>,
        h_host: Option<&[f32]>,
        rows: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let p = self.plan_unembed(rows, vocab_limit, want_lp)?;
        let prep = p.replan.and_then(|()| {
            if let Some(addr) = h_addr {
                copy_pad_rows(
                    &mut *self.runner,
                    p.in_slot,
                    addr,
                    (0, rows, p.filled, p.width),
                )?;
            } else if let Some(floats) = h_host {
                if floats.len() != rows * p.width {
                    return Err(Error::Rows);
                }
                let mut buf = Vec::with_capacity(p.filled * p.width);
                buf.extend_from_slice(floats);
                let last = &floats[(rows - 1) * p.width..];
                for _ in rows..p.filled {
                    buf.extend_from_slice(last);
                }
                let tensor = Tensor::f32(vec![p.filled, p.width], buf);
                self.runner.write(p.in_slot, tensor.view())?;
            } else {
                return Err(Error::Rows);
            }
            Ok(())
        });
        self.agree_prep(prep)?;
        self.finish_unembed(rows, p.filled, p.out_slot, p.logits_slot, p.top_k)
    }
    fn pick_hidden_rows(
        &mut self,
        addrs: &[u64],
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let rows = addrs.len();
        if rows == 1 {
            return self.pick_hidden_ext(Some(addrs[0]), None, 1, vocab_limit, want_lp);
        }
        let p = self.plan_unembed(rows, vocab_limit, want_lp)?;
        let prep = p.replan.and_then(|()| {
            for (i, &addr) in addrs.iter().enumerate() {
                let pad_to = if i + 1 == rows { p.filled } else { i + 1 };
                copy_pad_rows(&mut *self.runner, p.in_slot, addr, (i, 1, pad_to, p.width))?;
            }
            Ok(())
        });
        self.agree_prep(prep)?;
        self.finish_unembed(rows, p.filled, p.out_slot, p.logits_slot, p.top_k)
    }
    fn moe_shape(&self) -> Option<(usize, usize)> {
        Engine::moe_shape(self)
    }
    fn knob(&self, kernel: &str, name: &str) -> Option<usize> {
        self.knob_reader()(kernel, name)
    }
    fn set_knobs(&mut self, knobs: &tessera_lower::Knobs) {
        Engine::set_knobs(self, knobs);
    }
    fn rank(&self) -> Option<u32> {
        self.control.as_ref().map(|c| c.rank())
    }
    fn lanes(&self) -> Option<&Lanes> {
        self.lanes.as_ref()
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }
    fn min_pool_pages(&self) -> usize {
        self.min_pool_pages
    }
    fn max_pool_pages(&self) -> usize {
        self.max_pool_pages
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::resize_kv_pool(self, target_pages)
    }
    fn runner(&self) -> &dyn Run {
        self.runner.as_ref()
    }
    fn agree_sums_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        Ok(self.runner.agree_range(v)?)
    }
    fn agree_sums_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        Ok(self.runner.agree_bytes(bytes)?)
    }
    fn agree_sums_prep(
        &mut self,
        res: Result<(), tessera_run::Error>,
    ) -> Result<(), tessera_run::Error> {
        self.runner.agree_prep(res)
    }
    fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error> {
        self.require_synced()?;
        Ok(self.runner.copy_from(dst, offset, src, bytes)?)
    }
    fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        Engine::edited(self, allowed, edits)
    }

    fn settle(&mut self) -> Result<(), Error> {
        Engine::settle(self)
    }
    fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        self.require_synced()?;
        Engine::told(self, mine)
    }
    fn set_slot_visual(&mut self, slot: u32, visual: Option<crate::VisualPrompt>) {
        Engine::set_slot_visual(self, slot, visual);
    }
    fn set_slot_visual_local(&mut self, slot: u32, visual: Option<crate::VisualPrompt>) {
        if let Some(cell) = self.slot_visual.get_mut(slot as usize) {
            *cell = visual;
        }
    }
    fn take_slot_visual_local(&mut self, slot: u32) -> Option<crate::VisualPrompt> {
        self.slot_visual
            .get_mut(slot as usize)
            .and_then(Option::take)
    }
    fn clear_slot_visual_local(&mut self, slot: u32) {
        self.set_slot_visual_local(slot, None);
    }
    fn has_slot_visual(&self, slot: u32) -> bool {
        self.slot_visual
            .get(slot as usize)
            .is_some_and(Option::is_some)
    }
    fn slot_visual_cut(&self, slot: u32, len: usize) -> usize {
        let visual = self.slot_visual.get(slot as usize).and_then(Option::as_ref);
        crate::schedule::visual_cut(visual, len)
    }
    fn take_held(&mut self) -> Option<Profile> {
        self.held.take().map(|(_, p)| p)
    }

    fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error> {
        self.check_control()?;
        self.require_synced()?;
        let Some(control) = &mut self.control else {
            return Ok(stopped);
        };
        let lead = control.rank() == 0;
        let mut mine = Vec::with_capacity(5);
        mine.push(u8::from(lead && stopped));
        mine.extend_from_slice(&hash.to_le_bytes());
        if !lead && let Some((_, p)) = self.held.take() {
            mine.extend_from_slice(&p.to_bytes());
        }
        let parts = control.exchange(&mine).map_err(RunError::from)?;
        let first = parts
            .first()
            .filter(|p| p.len() >= 5)
            .ok_or(RunError::OutputsDisagree)?;
        let (stop, want) = (first[0] != 0, &first[1..5]);
        if parts[1..].iter().any(|p| p.get(1..5) != Some(want)) {
            return Err(RunError::OutputsDisagree.into());
        }
        if lead {
            self.gather(parts[1..].iter().map(|p| Profile::from_bytes(&p[5..])));
        }
        Ok(stop)
    }

    fn commit(&mut self, rows: usize) -> Result<(), Error> {
        Engine::commit(self, rows)
    }

    fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        Engine::commit_rows(self, keep)
    }

    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        self.require_synced()?;
        self.grow_kept_at(kept, rows, false)
    }

    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        self.require_synced()?;
        self.ensure_kept_plan()?;
        self.runner
            .copy_kept_pages(page, copies, sparse)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::restore_kv(self, kept, slot, tokens, skip, lead)
    }

    fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) {
        if history.is_empty() {
            return;
        }
        let (Some(d), Some(kept)) = (&self.disk, kept) else {
            return;
        };
        if let Some(pages) = kept.pages(slot) {
            let pairs = d.spill_pairs(pages, history);
            let _ = self.disk_exec(tessera_kv::DiskMsg::Save(pairs), lead);
        }
    }
    fn has_ple(&self) -> bool {
        Engine::has_ple(self)
    }
    fn hint_next_ple(&mut self, rows: Vec<Row>) {
        self.hint_next_ple_at(rows, false);
    }
    fn warm_ple(&mut self, rows: Vec<Row>) {
        Engine::warm_ple(self, rows)
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::sync_min(self, value)
    }
    fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)> {
        self.disk
            .as_ref()
            .map(|d| d.prefix_local(tokens, skip, false))
    }
    fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::load_kv_pages(self, pages, tokens, vram, count)
    }

    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.require_synced()?;
        self.check_rows(rows)?;
        let (headless, with_head) = (self.fill_wants(), self.wants_full());
        let last = [rows.len() as u32 - 1];
        if self.prefer_head(rows, &last, headless, with_head, true)? {
            return self
                .launch_local(rows, &last, Head::Full(None), self.taps.is_some(), false)
                .map(|_| ());
        }
        self.bounded_local_begin(rows, false)?;
        self.run_local(rows, &[], Head::Full(None), headless, false)?;
        self.bounded_local_end(rows, false);
        self.report();
        Ok(())
    }

    fn yoco_tail(&self) -> usize {
        self.yoco_tail
    }

    fn fill_early_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.yoco_tail == 0 || self.bounded.is_some() {
            return self.fill_local(rows);
        }
        self.fill_early_local_impl(rows)
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        match self.start_slice(rows, 1)? {
            TapsSlice::Done(buf) => Ok(buf),
            TapsSlice::Pending(_) => unreachable!("single slice never suspends"),
        }
    }

    fn start_slice(&mut self, rows: &[Row], slices: usize) -> Result<TapsSlice, Error> {
        self.require_synced()?;
        self.check_rows(rows)?;
        let width = self.taps.ok_or(Error::Taps)?;
        let wants = Wants::role(&self.graph, self.full, Role::Taps);
        let both = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let last = [rows.len() as u32 - 1];
        let slices = if self.control.is_some() || self.bounded.is_some() {
            1
        } else {
            slices
        };
        let use_slice = slices > 1 && self.can_slice_taps(rows, wants, slices);
        if !use_slice && self.prefer_head(rows, &last, wants, both, true)? {
            let (_, buf) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
            return Ok(TapsSlice::Done(buf.expect("taps were asked for")));
        }
        let s = if use_slice { slices } else { 1 };
        self.bounded_local_begin(rows, false)?;
        match self.run_sliced(rows, &[], Head::Full(None), wants, false, s, None)? {
            tessera_run::SliceOut::Done(outputs) => {
                self.bounded_local_end(rows, false);
                let buf = self.taps_buf(outputs[0], rows.len(), width)?;
                self.report();
                Ok(TapsSlice::Done(buf))
            }
            tessera_run::SliceOut::Pending(mut state) => {
                state.set_epoch(self.pool_gen);
                Ok(TapsSlice::Pending(state))
            }
        }
    }

    fn resume_slice(
        &mut self,
        state: &mut tessera_run::SlicedPlan,
        rows: usize,
        finish: bool,
    ) -> Result<Option<TapsBuf>, Error> {
        self.require_synced()?;
        if state.epoch() != self.pool_gen {
            return Err(Error::Run(tessera_run::Error::Sizing));
        }
        let width = self.taps.ok_or(Error::Taps)?;
        let prep = (|| -> Result<Option<Vec<Slot>>, Error> {
            self.runner.replan(state.plan())?;
            self.upload_tables((state.plan().table, state.plan().index_table))?;
            Ok(tessera_run::slice::next_slice(
                &mut *self.runner,
                state,
                finish,
            )?)
        })();
        let Some(outputs) = self.agree_prep(prep)? else {
            return Ok(None);
        };
        let buf = self.taps_buf(outputs[0], rows, width)?;
        self.report();
        Ok(Some(buf))
    }

    fn clear_slice(&mut self) {
        self.runner.clear_stash();
    }
    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.verify_picks(rows, picks, None)
    }

    fn verify_rows_on_taps(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
        on_taps: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.verify_picks(rows, picks, on_taps)
    }

    fn vocab(&self) -> Option<usize> {
        self.vocab
    }

    fn has_tree_verify(&self) -> bool {
        Engine::has_tree_verify(self)
    }
    fn step_tree_verify(
        &mut self,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let (out, taps) = Engine::step_tree_verify(self, rows, rope_pos, tree_meta, picks, true)?;
        Ok((out, taps.expect("taps were asked for")))
    }
    fn compact_kv(&mut self, slots: &[u32], src_pos: &[u32], dst_pos: &[u32]) -> Result<(), Error> {
        Engine::compact_kv(self, slots, src_pos, dst_pos)
    }

    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
    ) -> Result<(u32, TapsBuf), Error> {
        self.prefill_pick_with(rows, sampler)
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.logits_with(rows, picks, taps, peek, None)
    }

    fn bounded_chunk_cap(&self, slot: u32) -> Option<usize> {
        Engine::bounded_chunk_cap(self, slot)
    }

    fn bounded_c_max(&self) -> Option<usize> {
        Engine::bounded_c_max(self)
    }

    fn reset_bounded(&mut self, slot: u32) {
        Engine::reset_slot(self, slot);
    }

    fn logits_local_on_taps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (taps, peek): (bool, bool),
        cb: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.logits_with(rows, picks, taps, peek, cb)
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.launch_with(rows, picks, head, taps, peek, None)
    }

    fn launch_local_on_taps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        (taps, peek): (bool, bool),
        cb: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.launch_with(rows, picks, head, taps, peek, cb)
    }
}
